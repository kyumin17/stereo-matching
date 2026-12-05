"""Levenberg-Marquardt optimizer for ``PiecewiseAffineWarp``.

The total loss (photometric + smoothness (1st/2nd order) + fold + src anchor + epipolar + vertical) is written as a
weighted least-squares problem  1/2 * ||r(theta)||^2  around the current estimate (IRLS: the
robust photometric / Huber weights are frozen for one iteration). Because the residual weights
are chosen so that  J^T r == grad(loss), a Gauss-Newton step on r is a descent step on the
original loss. The Jacobian is computed with forward-mode autodiff (``torch.func.jvp`` +
``vmap``), one column per free parameter, which is cheap here since there are only tens to a
few hundred parameters. Discrete parts (which triangle covers a pixel, the valid mask) are
frozen within an iteration.

Each iteration solves  (J^T J + lambda * diag(J^T J)) delta = -J^T r  and accepts the step only if
the true loss decreases (otherwise lambda grows and the step is retried).
"""

from __future__ import annotations

import time

import torch
from torch.func import jvp, vmap

from epipolar import sampson_distance
from piecewise_affine import _barycentric, displacement_gradient, rasterize_triangles, triangle_flipped


def bilinear_sample(img: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Bilinear sampling of img (C, H, W) at pixel coords x, y (P,), border padding. Returns (C, P).

    Same values as ``grid_sample(..., padding_mode="border", align_corners=True)`` but written with
    gathers so that forward-mode autodiff works (grid_sample has no forward-AD rule).
    """
    C, H, W = img.shape
    x = x.clamp(0, W - 1)
    y = y.clamp(0, H - 1)
    x0 = x.detach().floor().clamp(0, W - 2)
    y0 = y.detach().floor().clamp(0, H - 2)
    fx, fy = x - x0, y - y0
    i00 = (y0 * W + x0).long()
    flat = img.reshape(C, -1)
    a, b = flat[:, i00], flat[:, i00 + 1]
    c, d = flat[:, i00 + W], flat[:, i00 + W + 1]
    return a * (1 - fx) * (1 - fy) + b * fx * (1 - fy) + c * (1 - fx) * fy + d * fx * fy


class ParamPacking:
    """Maps the free (unmasked) entries of offset / src_offset to a flat vector theta."""

    def __init__(self, model, include_src: bool):
        dev = model.offset.device
        self.off_idx = model.mask.flatten().nonzero().flatten()
        self.src_idx = (model.src_mask.flatten().nonzero().flatten() if (model.learn_src and include_src)
                        else torch.zeros(0, dtype=torch.long, device=dev))
        self.k_off, self.k_src = len(self.off_idx), len(self.src_idx)
        n2 = model.offset.numel()
        # one-hot scatter matrices (2N x k): linear, so forward-mode AD is trivial
        self.P_off = torch.zeros(n2, self.k_off, device=dev)
        self.P_off[self.off_idx, torch.arange(self.k_off, device=dev)] = 1
        self.P_src = torch.zeros(n2, self.k_src, device=dev)
        self.P_src[self.src_idx, torch.arange(self.k_src, device=dev)] = 1

    @property
    def n(self) -> int:
        return self.k_off + self.k_src

    def get(self, model) -> torch.Tensor:
        return torch.cat([model.offset.detach().flatten()[self.off_idx],
                          model.src_offset.detach().flatten()[self.src_idx]])

    @torch.no_grad()
    def set(self, model, theta: torch.Tensor) -> None:
        model.offset.view(-1)[self.off_idx] = theta[: self.k_off]
        model.src_offset.view(-1)[self.src_idx] = theta[self.k_off:]

    def unpack(self, model, theta: torch.Tensor):
        """theta -> (src (N,2), dst (N,2)), differentiable in theta."""
        N = model.src_init.shape[0]
        off_base = model.offset.detach().flatten().clone()
        off_base[self.off_idx] = 0
        off = (off_base + self.P_off @ theta[: self.k_off]).view(N, 2)
        if model.learn_src:
            so_base = model.src_offset.detach().flatten().clone()
            so_base[self.src_idx] = 0
            so = (so_base + self.P_src @ theta[self.k_off:]).view(N, 2)
            src = model.src_init + so * model.src_mask
        else:
            src = model.src_init
        return src, src + off * model.mask


def _tri_ratio(model, pts):
    v = pts[model.tris]
    _, den = _barycentric(v[:, 0], v[:, 0], v[:, 1], v[:, 2])
    return den * model.src_orient / model.src_area2


def build_residual_fn(model, pack: ParamPacking, theta0: torch.Tensor, left: torch.Tensor, right: torch.Tensor,
                      args):
    """Residual function r(theta) linearized around theta0 (frozen raster / mask / IRLS weights)."""
    H, W = model.height, model.width
    C = left.shape[1]
    with torch.no_grad():
        src0, dst0 = pack.unpack(model, theta0)
        ra = {}
        if model.allow_flip:
            disp = dst0 - src0
            depth = {"disparity": -disp[:, 0], "neg-disparity": disp[:, 0]}.get(model.depth_order, disp.norm(dim=-1))
            ra = dict(depth=depth, skip=triangle_flipped(src0, dst0, model.tris))
        tri_idx = rasterize_triangles(dst0, model.tris, H, W, **ra)
        pix_ids = (tri_idx >= 0).nonzero().flatten()
        vid = model.tris[tri_idx[pix_ids]]
        pix = model.pix[pix_ids]
    L_img = left[0]
    R_val = right[0].reshape(C, -1)[:, pix_ids]

    def coords_of(src, dst):
        d, s = dst[vid], src[vid]
        lam, _ = _barycentric(pix, d[:, 0], d[:, 1], d[:, 2])
        return (lam[..., None] * s).sum(1)

    def photo_raw(src, dst):
        c = coords_of(src, dst)
        return bilinear_sample(L_img, c[:, 0], c[:, 1]) - R_val  # (C, P)

    with torch.no_grad():
        c0 = coords_of(src0, dst0)
        inside = ((c0[:, 0] >= 0) & (c0[:, 0] <= W - 1) & (c0[:, 1] >= 0) & (c0[:, 1] <= H - 1)).float()
        r0 = photo_raw(src0, dst0)
        if args.loss == "charbonnier":
            w = 1.0 / torch.sqrt(r0 * r0 + 1e-6)
        elif args.loss == "l2":
            w = torch.full_like(r0, 2.0)
        else:  # l1
            w = 1.0 / r0.abs().clamp(min=1e-3)
        sq_photo = (inside[None] / (C * inside.sum().clamp(min=1.0)) * w).sqrt()  # (C, P)

        E = model.edges.shape[0]
        sq_smooth = (2 * args.w_smooth / E) ** 0.5
        T = model.tris.shape[0]
        sq_fold = (2 * args.w_fold / T) ** 0.5
        N = model.src_init.shape[0]
        sq_anchor = (2 * args.w_src_anchor / N) ** 0.5 / model.edge_len.mean()
        use_epi = args.w_epi > 0 and model.F_n is not None and bool(model.interior.any())
        if use_epi:
            Fm = model.F.detach()
            I = model.interior
            d0 = sampson_distance(Fm, src0[I], dst0[I])
            w_h = torch.where(d0 <= args.epi_delta, torch.ones_like(d0), args.epi_delta / d0)  # Huber IRLS
            sq_epi = (args.w_epi / int(I.sum()) * w_h).sqrt()
        sq_ew = model.edge_w.sqrt()[:, None]
        use_s2 = args.w_smooth2 > 0 and model.tri_adj.shape[0] > 0
        if use_s2:
            sq_s2 = (2 * args.w_smooth2 / model.tri_adj.shape[0]) ** 0.5 * model.adj_w.sqrt()[:, None]
        use_vert = args.w_vert > 0 and bool(model.interior.any())
        if use_vert:
            Iv = model.interior
            sq_vert = (2 * args.w_vert / int(Iv.sum())) ** 0.5

    def residuals(theta):
        src, dst = pack.unpack(model, theta)
        parts = [(photo_raw(src, dst) * sq_photo).flatten()]
        disp = dst - src
        dd = (disp[model.edges[:, 0]] - disp[model.edges[:, 1]]) / model.edge_len[:, None]
        parts.append((dd * sq_ew).flatten() * sq_smooth)
        if use_s2:
            G = displacement_gradient(src, dst, model.tris)
            dG = (G[model.tri_adj[:, 0]] - G[model.tri_adj[:, 1]]).reshape(-1, 4)
            parts.append((dG * sq_s2).flatten())
        if not model.allow_flip:
            parts.append(torch.relu(0.1 - _tri_ratio(model, dst)) * sq_fold)
        if model.learn_src:
            parts.append(torch.relu(0.1 - _tri_ratio(model, src)) * sq_fold)
            if args.w_src_anchor > 0:
                parts.append((src - model.src_init).flatten() * sq_anchor)
        if use_epi:
            parts.append(sampson_distance(Fm, src[I], dst[I]).to(theta.dtype) * sq_epi.to(theta.dtype))
        if use_vert:
            d = (dst - src)[Iv]
            parts.append(d[:, 1] / torch.sqrt(d.pow(2).sum(-1) + args.vert_eps ** 2) * sq_vert)
        return torch.cat(parts)

    return residuals


def jacobian_t(f, theta: torch.Tensor, chunk: int = 16) -> torch.Tensor:
    """J^T (n, R) of f at theta via forward-mode AD, ``chunk`` columns at a time."""
    n = theta.numel()
    eye = torch.eye(n, dtype=theta.dtype, device=theta.device)
    col = lambda v: jvp(f, (theta,), (v,))[1]  # noqa: E731
    return torch.cat([vmap(col)(eye[i: i + chunk]) for i in range(0, n, chunk)], 0)


class LevenbergMarquardt:
    def __init__(self, lam: float = 1e-3, max_tries: int = 6, chunk: int = 16):
        self.lam = lam
        self.max_tries = max_tries
        self.chunk = chunk
        self.t_jac = 0.0
        self.t_eval = 0.0

    def step(self, model, pack: ParamPacking, left_b, right_b, args, loss_fn) -> dict:
        """One LM iteration. ``loss_fn(model) -> float`` is the true objective (used to accept steps)."""
        theta0 = pack.get(model)
        t = time.perf_counter()
        f = build_residual_fn(model, pack, theta0, left_b, right_b, args)
        r0 = f(theta0)
        Jt = jacobian_t(f, theta0, self.chunk)
        Hm = (Jt @ Jt.T).double()
        g = (Jt @ r0).double()
        self.t_jac += time.perf_counter() - t

        t = time.perf_counter()
        loss0 = loss_fn(model)
        diag = Hm.diagonal().clamp(min=1e-12)
        accepted, loss1 = False, loss0
        for _ in range(self.max_tries):
            A = Hm + torch.diag(self.lam * diag) + 1e-12 * torch.eye(len(g), dtype=Hm.dtype, device=Hm.device)
            delta = torch.linalg.solve(A, -g).to(theta0.dtype)
            pack.set(model, theta0 + delta)
            model.project_()
            loss1 = loss_fn(model)
            if loss1 < loss0:
                self.lam = max(self.lam / 3, 1e-7)
                accepted = True
                break
            self.lam = min(self.lam * 4, 1e7)
        if not accepted:
            pack.set(model, theta0)
            loss1 = loss0
        self.t_eval += time.perf_counter() - t
        return dict(loss0=loss0, loss1=loss1, accepted=accepted, lam=self.lam,
                    grad_norm=float(g.norm()), step_norm=float(delta.norm()) if accepted else 0.0)
