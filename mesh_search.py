"""Exhaustive disparity search for the control points of a mesh (rectified stereo).

Instead of descending the photometric loss from a starting point (which gets stuck in local minima),
every control point evaluates every integer disparity 0..D-1, and neighbouring points are coupled by a
truncated smoothness term. The resulting MRF on the mesh graph is solved with min-sum loopy belief
propagation:

    E(d) = sum_v U_v(d_v) + sum_(i,j) lam * w_ij * min(max(|d_i - d_j| - delta_ij, 0), tau)

delta_ij = slope * |src_i - src_j| is a dead zone: neighbours on a slanted plane legitimately differ by up
to slope px of disparity per px of distance, and are not penalized for it (a plain truncated-linear term
flattens slanted floors / tables).

1. cost_volume:  C(d, y, x) = matching cost of Left (x, y) <-> Right (x - d, y)   (census or ZNCC)
2. vertex_unary: U_v(d) = barycentric-weighted mean of C(d, .) over the triangles around v
                 (fronto-parallel approximation inside each triangle; the continuous refinement in
                 train.py fixes the slant afterwards)
3. mesh_bp:      min-sum BP; a truncated-linear message is computed in O(D) with two cummin passes
4. sub-pixel:    parabola through the belief around its minimum
"""

from __future__ import annotations

import math
import warnings

import torch
import torch.nn.functional as F

from piecewise_affine import _barycentric, rasterize_triangles


def _gray(img: torch.Tensor) -> torch.Tensor:
    """(1, 3, H, W) -> (1, 1, H, W)."""
    w = torch.tensor([0.299, 0.587, 0.114], device=img.device, dtype=img.dtype).view(1, 3, 1, 1)
    return (img * w).sum(1, keepdim=True)


def _census(g: torch.Tensor, r: int) -> torch.Tensor:
    """(1, 1, H, W) -> (K, H, W) bool, K = (2r+1)^2 - 1: neighbour brighter than the centre."""
    k = 2 * r + 1
    patches = F.unfold(F.pad(g, (r, r, r, r), mode="replicate"), k)[0]  # (k*k, H*W)
    centre = patches[k * k // 2]
    bits = torch.cat([patches[: k * k // 2], patches[k * k // 2 + 1:]], 0) > centre
    return bits.view(-1, *g.shape[-2:])


def _pack_bits(bits: torch.Tensor) -> torch.Tensor:
    """(K, H, W) bool, K <= 62 -> (H, W) int64 with bit k = bits[k]."""
    w = (torch.ones(bits.shape[0], dtype=torch.int64, device=bits.device) << torch.arange(
        bits.shape[0], device=bits.device))
    return (bits.long() * w[:, None, None]).sum(0)


def _popcount64(x: torch.Tensor) -> torch.Tensor:
    """Number of set bits of each (non-negative, < 2^62) int64."""
    x = x - ((x >> 1) & 0x5555555555555555)
    x = (x & 0x3333333333333333) + ((x >> 2) & 0x3333333333333333)
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0F
    return (x * 0x0101010101010101) >> 56 & 0xFF


def _local_stats(g: torch.Tensor, r: int):
    k = 2 * r + 1
    mean = F.avg_pool2d(F.pad(g, (r, r, r, r), mode="replicate"), k, stride=1)
    sq = F.avg_pool2d(F.pad(g * g, (r, r, r, r), mode="replicate"), k, stride=1)
    return mean, (sq - mean * mean).clamp(min=1e-6).sqrt()


@torch.no_grad()
def cost_volume(left: torch.Tensor, right: torch.Tensor, num_disp: int, kind: str = "census",
                radius: int = 2) -> torch.Tensor:
    """(D, H, W) matching cost in [0, 1] of Left (x, y) vs Right (x - d, y) for d = 0..D-1.

    census: Hamming distance of (2r+1)^2 census codes / bits.  zncc: (1 - ZNCC) / 2 over a (2r+1)^2 window.
    Pixels whose match falls outside the Right image get the volume's median cost (no evidence either way).
    """
    gl, gr = _gray(left), _gray(right)
    _, _, H, W = gl.shape
    C = torch.empty(num_disp, H, W, device=left.device)
    if kind == "census":
        cl, cr = _census(gl, radius), _census(gr, radius)
        nb = cl.shape[0]
        if nb <= 62:  # pack the bits into one int64 per pixel: all disparities at once, popcount by bit tricks
            ql, qr = _pack_bits(cl), _pack_bits(cr)  # (H, W) int64
            qr_pad = torch.cat([qr.new_zeros(H, num_disp - 1), qr], 1)  # (H, W + D - 1), Right shifted by d
            shifted = qr_pad.unfold(1, W, 1).flip(1).permute(1, 0, 2)  # (D, H, W): shifted[d, y, x] = qr[y, x - d]
            C.copy_(_popcount64(ql[None] ^ shifted).float() / nb)
        else:
            for d in range(num_disp):
                C[d, :, d:] = (cl[:, :, d:] ^ cr[:, :, : W - d]).sum(0).float() / nb
    elif kind == "zncc":
        k = 2 * radius + 1
        ml, sl = _local_stats(gl, radius)
        mr, sr = _local_stats(gr, radius)
        for d in range(num_disp):
            prod = torch.zeros_like(gl)
            prod[..., d:] = gl[..., d:] * gr[..., : W - d]
            e = F.avg_pool2d(F.pad(prod, (radius, radius, radius, radius), mode="replicate"), k, stride=1)
            zn = (e[..., d:] - ml[..., d:] * mr[..., : W - d]) / (sl[..., d:] * sr[..., : W - d])
            C[d, :, d:] = ((1 - zn.clamp(-1, 1)) / 2)[0, 0]
    else:
        raise ValueError(kind)
    outside = torch.arange(W, device=C.device)[None, None] < torch.arange(num_disp, device=C.device)[:, None, None]
    outside = outside.expand(-1, H, -1)  # (D, H, W): match x - d falls left of the Right image
    fill = C[:, ::7, ::7][~outside[:, ::7, ::7]].median()  # median of a subsample of the in-image costs
    return C.masked_fill_(outside, fill)


@torch.no_grad()
def vertex_unary(C: torch.Tensor, src: torch.Tensor, tris: torch.Tensor) -> torch.Tensor:
    """(V, D) barycentric-weighted mean cost of each vertex's one-ring pixels at each disparity."""
    D, H, W = C.shape
    V = src.shape[0]
    tri = rasterize_triangles(src, tris, H, W)  # (H*W,)
    pix_ids = (tri >= 0).nonzero().flatten()
    ys, xs = pix_ids // W, pix_ids % W
    pix = torch.stack([xs, ys], -1).to(src.dtype)
    vid = tris[tri[pix_ids]]  # (P, 3)
    s = src[vid]
    lam, _ = _barycentric(pix, s[:, 0], s[:, 1], s[:, 2])
    lam = lam.clamp(min=0)
    A = torch.sparse_coo_tensor(
        torch.stack([vid.flatten(), torch.arange(len(pix_ids), device=src.device).repeat_interleave(3)]),
        lam.flatten().float(), (V, len(pix_ids)), check_invariants=False).coalesce()
    Cp = C.reshape(D, -1)[:, pix_ids].T.contiguous()  # (P, D)
    U = torch.sparse.mm(A, Cp)
    wsum = torch.sparse.sum(A, 1).to_dense()
    U = U / wsum.clamp(min=1e-6)[:, None]
    U[wsum < 1e-6] = U[wsum >= 1e-6].mean()  # vertices without pixels (degenerate triangles): uninformative
    return U


def _window_min(h: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """g(d') = min_{|d - d'| <= delta} h(d), delta (M,) integer per row."""
    out = h.clone()
    for r in torch.unique(delta).tolist():
        if r <= 0:
            continue
        rows = (delta == r).nonzero().flatten()
        out[rows] = -F.max_pool1d(-h[rows][:, None], 2 * r + 1, stride=1, padding=r)[:, 0]
    return out


def _window_min_sorted(h: torch.Tensor, groups: list[tuple[int, int, int]]) -> torch.Tensor:
    """Same as _window_min for rows already sorted by delta: groups = [(start, end, delta)] contiguous
    slices, computed once before the BP loop (no GPU->CPU sync, no gather/scatter per iteration)."""
    out = h.clone()
    for a, b, r in groups:
        out[a:b] = -F.max_pool1d(-h[a:b, None], 2 * r + 1, stride=1, padding=r)[:, 0]
    return out


def _truncated_linear_min(h: torch.Tensor, c: torch.Tensor, tau: float) -> torch.Tensor:
    """m(d') = min_d h(d) + c * min(|d - d'|, tau)  for every row of h (M, D), c (M,)."""
    D = h.shape[1]
    k = torch.arange(D, device=h.device, dtype=h.dtype)
    ck = c[:, None] * k[None]
    fwd = torch.cummin(h - ck, 1).values + ck  # min over d <= d'
    bwd = torch.flip(torch.cummin(torch.flip(h + ck, [1]), 1).values, [1]) - ck  # min over d >= d'
    lin = torch.minimum(fwd, bwd)
    return torch.minimum(lin, h.min(1, keepdim=True).values + c[:, None] * tau)


@torch.no_grad()
def mesh_bp(U: torch.Tensor, edges: torch.Tensor, w: torch.Tensor, lam: float, tau: float, iters: int = 30,
            damping: float = 0.5, delta: torch.Tensor | None = None):
    """Min-sum loopy BP on the mesh graph. Returns (belief (V, D), integer labels (V,)).

    delta: (E,) integer dead zone per edge (no penalty for |d_i - d_j| <= delta)."""
    V, D = U.shape
    src = torch.cat([edges[:, 0], edges[:, 1]])  # directed messages src -> dst
    dst = torch.cat([edges[:, 1], edges[:, 0]])
    E = edges.shape[0]
    rev = torch.cat([torch.arange(E, 2 * E), torch.arange(0, E)]).to(U.device)  # index of the opposite message
    c = (lam * torch.cat([w, w])).to(U.dtype)
    groups = None
    if delta is not None:
        # sort the directed messages by their dead zone once, so every delta is one contiguous slice
        dz = torch.cat([delta, delta]).to(U.device)
        order = torch.argsort(dz, stable=True)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(len(order), device=U.device)
        src, dst, c, dz = src[order], dst[order], c[order], dz[order]
        rev = inv[rev[order]]
        vals, counts = torch.unique_consecutive(dz, return_counts=True)
        ends = torch.cumsum(counts, 0)
        groups = [(int(e - n), int(e), int(r)) for r, n, e in zip(vals.tolist(), counts.tolist(), ends.tolist())
                  if r > 0]
    msg = torch.zeros(2 * E, D, device=U.device, dtype=U.dtype)
    for _ in range(iters):
        belief = U.index_add(0, dst, msg)
        h = belief[src] - msg[rev]  # exclude what dst sent to src
        if groups:
            h = _window_min_sorted(h, groups)  # dead zone = min over the window, then the truncated-linear penalty
        new = _truncated_linear_min(h, c, tau)
        new = new - new.min(1, keepdim=True).values
        msg = damping * msg + (1 - damping) * new
    belief = U.index_add(0, dst, msg)
    return belief, belief.argmin(1)


def subpixel(belief: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Parabola fit through the belief at labels - 1, labels, labels + 1."""
    D = belief.shape[1]
    l = labels.clamp(1, D - 2)
    b0 = belief.gather(1, (l - 1)[:, None])[:, 0]
    b1 = belief.gather(1, l[:, None])[:, 0]
    b2 = belief.gather(1, (l + 1)[:, None])[:, 0]
    den = b0 - 2 * b1 + b2
    off = torch.where(den > 1e-9, 0.5 * (b0 - b2) / den, torch.zeros_like(den)).clamp(-0.5, 0.5)
    inner = (labels > 0) & (labels < D - 1)
    return labels.to(belief.dtype) + torch.where(inner, off, torch.zeros_like(off))


@torch.no_grad()
def search_disparity(left: torch.Tensor, right: torch.Tensor, src: torch.Tensor, tris: torch.Tensor,
                     edges: torch.Tensor, edge_w: torch.Tensor | None = None, num_disp: int | None = None,
                     cost: str = "census", radius: int = 2, lam: float = 0.05, tau: float = 2.0,
                     iters: int = 30, slope: float = 0.0) -> tuple[torch.Tensor, dict]:
    """Disparity (V,) of every control point by exhaustive search + BP on the mesh. dst = (x - d, y)."""
    _, _, H, W = left.shape
    D = num_disp or int(math.ceil(W / 4 / 16) * 16)
    C = cost_volume(left, right, D, cost, radius)
    U = vertex_unary(C, src, tris)
    w = torch.ones(edges.shape[0], device=U.device) if edge_w is None else edge_w.to(U.device)
    delta = None
    if slope > 0:
        elen = (src[edges[:, 0]] - src[edges[:, 1]]).norm(dim=-1)
        delta = (slope * elen).round().long()
    belief, labels = mesh_bp(U, edges, w, lam, tau, iters, delta=delta)
    d = subpixel(belief, labels)
    wta = U.argmin(1)
    info = dict(num_disp=D, changed_by_bp=float((labels != wta).float().mean()))
    return d, info


def _pixel_barycentrics(src: torch.Tensor, tris: torch.Tensor, H: int, W: int):
    """Pixels covered by the src mesh: (pix_ids (P,), vertex ids (P, 3), barycentric weights (P, 3))."""
    tri = rasterize_triangles(src, tris, H, W)
    pix_ids = (tri >= 0).nonzero().flatten()
    pix = torch.stack([pix_ids % W, pix_ids // W], -1).to(src.dtype)
    vid = tris[tri[pix_ids]]
    s = src[vid]
    lam, _ = _barycentric(pix, s[:, 0], s[:, 1], s[:, 2])
    return pix_ids, vid, lam.clamp(min=0)


def _triangle_gradient_op(src: torch.Tensor, tris: torch.Tensor) -> torch.Tensor:
    """(T, 2, 2) M^-1 with M = [e1; e2] (edge vectors as rows): grad d of the triangle's plane = M^-1 [d1 - d0, d2 - d0]."""
    p = src[tris]
    M = torch.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], 1)  # (T, 2, 2)
    det = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
    det = torch.where(det >= 0, det.clamp(min=1.0), det.clamp(max=-1.0))
    inv = torch.stack([torch.stack([M[:, 1, 1], -M[:, 0, 1]], -1),
                       torch.stack([-M[:, 1, 0], M[:, 0, 0]], -1)], 1) / det[:, None, None]
    return inv


@torch.no_grad()
def refine_census(left: torch.Tensor, right: torch.Tensor, src: torch.Tensor, tris: torch.Tensor,
                  d_init: torch.Tensor, num_disp: int | None = None, radius: int = 2, agg: int = 1,
                  iters: int = 300, lr: float = 0.1, w_smooth: float = 0.1, eps: float = 0.01,
                  edge_k: float = 1.0, edge_min: float = 0.1, verbose: bool = True) -> tuple[torch.Tensor, dict]:
    """Continuous refinement of the vertex disparities d (V,) on the census cost volume (same criterion as the
    exhaustive search, instead of the photometric loss).

    data   = mean over covered pixels of C(d(x, y), y, x), d(x, y) = barycentric interpolation of the vertex d
             (a slanted plane per triangle), C linearly interpolated between integer disparities -> differentiable
    smooth = mean over triangle pairs sharing an edge of w * charbonnier(|grad d_s - grad d_t|, eps)
             (second order: zero for one plane, so slanted surfaces are free; robust, and edge-aware w lets
             the surface bend at image edges)
    agg:   box filter radius applied to C over (x, y) first (smoother, less noisy data term; 0 = off).
    The cost slope only reaches +-1 px, so this polishes a good start (search) rather than finding one.
    Returns (d (V,), info{data_before, data_after, ...}).
    """
    from piecewise_affine import segment_colour_jump, triangle_adjacency

    warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
    _, _, H, W = left.shape
    D = num_disp or int(math.ceil(W / 4 / 16) * 16)
    with torch.no_grad():
        C = cost_volume(left, right, D, "census", radius)
        if agg > 0:
            k = 2 * agg + 1
            C = F.avg_pool2d(F.pad(C[None], (agg, agg, agg, agg), mode="replicate"), k, stride=1)[0]
        pix_ids, vid, lam = _pixel_barycentrics(src, tris, H, W)
        Cp = C.reshape(D, -1)[:, pix_ids].T.contiguous()  # (P, D)
        P, V, T = len(pix_ids), src.shape[0], tris.shape[0]
        rows = torch.arange(P, device=src.device)
        dev = src.device
        # every linear map of d is a fixed sparse matrix (much cheaper backward than indexing)
        A = torch.sparse_coo_tensor(torch.stack([rows.repeat_interleave(3), vid.flatten()]), lam.flatten().float(),
                                    (P, V), check_invariants=False).coalesce().to_sparse_csr()  # d -> pixel d
        Minv = _triangle_gradient_op(src, tris)  # grad_k = Minv[k, 0] (d1 - d0) + Minv[k, 1] (d2 - d0)
        coef = torch.stack([-(Minv[:, :, 0] + Minv[:, :, 1]), Minv[:, :, 0], Minv[:, :, 1]], -1)  # (T, 2, 3)
        g_rows = (torch.arange(T, device=dev)[:, None, None] * 2 + torch.arange(2, device=dev)[None, :, None])
        Gm = torch.sparse_coo_tensor(torch.stack([g_rows.expand(T, 2, 3).flatten(),
                                                  tris[:, None, :].expand(T, 2, 3).flatten()]),
                                     coef.flatten().float(), (2 * T, V), check_invariants=False).coalesce()
        adj = triangle_adjacency(tris)
        Q = adj.shape[0]
        q = torch.arange(Q, device=dev)
        S_idx = torch.stack([torch.cat([2 * q, 2 * q + 1, 2 * q, 2 * q + 1]),
                             torch.cat([2 * adj[:, 0], 2 * adj[:, 0] + 1, 2 * adj[:, 1], 2 * adj[:, 1] + 1])])
        S_val = torch.cat([torch.ones(2 * Q, device=dev), -torch.ones(2 * Q, device=dev)])
        S = torch.sparse_coo_tensor(S_idx, S_val, (2 * Q, 2 * T), check_invariants=False).coalesce()
        B = torch.sparse.mm(S, Gm).coalesce().to_sparse_csr()  # d -> (grad_s - grad_t) per triangle pair
        c = src[tris].mean(1)
        ja = segment_colour_jump(left, c[adj[:, 0]], c[adj[:, 1]])
        w = torch.exp(-ja / (edge_k * ja.median().clamp(min=1e-3))).clamp(min=edge_min) if edge_k > 0 \
            else torch.ones_like(ja)

        At, Bt = A.t().to_sparse_csr(), B.t().to_sparse_csr()

    # energy and its gradient written out by hand (no autograd: the loop is a few sparse mat-vecs)
    def energy(d, grad: bool):
        dp = (A @ d[:, None])[:, 0]
        inside = (dp >= 0) & (dp <= D - 1 - 1e-4)
        dp = dp.clamp(0, D - 1 - 1e-4)
        d0 = dp.floor().long()
        a = dp - d0
        c0, c1 = Cp[rows, d0], Cp[rows, d0 + 1]
        ld = ((1 - a) * c0 + a * c1).mean()
        diff = (B @ d[:, None]).view(-1, 2)
        r = torch.sqrt(diff.pow(2).sum(-1) + eps * eps)
        ls = (w * (r - eps)).mean()
        if not grad:
            return ld, ls, None
        g_pix = (c1 - c0) * inside / P
        g_diff = (w / r)[:, None] * diff / diff.shape[0]
        g = (At @ g_pix[:, None])[:, 0] + w_smooth * (Bt @ g_diff.reshape(-1, 1))[:, 0]
        return ld, ls, g

    d = d_init.detach().clone().float()
    opt = torch.optim.Adam([d], lr=lr, fused=d.is_cuda)
    data0, smooth0, _ = (x.item() if x is not None else None for x in energy(d, False))
    for it in range(iters):
        _, _, d.grad = energy(d, True)
        opt.step()
        d.clamp_(0, D - 1)
    data1, smooth1, _ = (x.item() if x is not None else None for x in energy(d, False))
    moved = (d - d_init).abs()
    info = dict(num_disp=D, data_before=data0, data_after=data1, smooth_before=smooth0, smooth_after=smooth1,
                mean_move=moved.mean().item(), max_move=moved.max().item())
    if verbose:
        print(f"census refinement: data {data0:.4f} -> {data1:.4f}, smooth {smooth0:.4f} -> {smooth1:.4f}, "
              f"vertex d moved {info['mean_move']:.2f}px on average (max {info['max_move']:.1f})")
    return d, info


def _triangle_planes(src: torch.Tensor, tris: torch.Tensor, d: torch.Tensor) -> torch.Tensor:
    """(T, 3) plane (a, b, c) of every triangle: d(x, y) = a x + b y + c through its 3 vertex disparities."""
    Minv = _triangle_gradient_op(src, tris).to(d.dtype)
    dv = d[tris]  # (T, 3)
    g = (Minv @ torch.stack([dv[:, 1] - dv[:, 0], dv[:, 2] - dv[:, 0]], -1)[..., None])[..., 0]  # (T, 2)
    p0 = src[tris[:, 0]].to(d.dtype)
    return torch.cat([g, (dv[:, 0] - (g * p0).sum(-1))[:, None]], -1)


@torch.no_grad()
def cut_stretched(left: torch.Tensor, right: torch.Tensor, src: torch.Tensor, tris: torch.Tensor, d: torch.Tensor,
                  num_disp: int | None = None, thresh: float = 3.0, radius: int = 2, agg: int = 2,
                  beta: float = 0.0) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Cut the triangles stretched across a depth edge and re-assign their pixels.

    A triangle whose vertex disparities span more than ``thresh`` px straddles a depth discontinuity: linear
    interpolation inside it draws a slanted "rubber sheet" between the foreground and the background. Every
    pixel inside such a triangle instead picks one of the candidate surfaces next to it:
        - the plane of every non-stretched triangle sharing a vertex with it (foreground / background side),
        - a fronto-parallel plane at each of its 3 vertex disparities (fallback if no neighbour is valid),
    the one with the lowest box-aggregated (radius ``agg``) census cost at that pixel, plus ``beta`` times the
    mean absolute colour difference between the pixel and the candidate's surface (mean colour of the
    triangle / colour at the vertex).

    Returns (disp (H, W) dense Left disparity, NaN outside the mesh; cut (T,) bool; info).
    """
    _, _, H, W = left.shape
    dev = src.device
    D = num_disp or int(math.ceil(W / 4 / 16) * 16)
    d = d.to(dev).float()
    T, V = tris.shape[0], src.shape[0]

    tri = rasterize_triangles(src, tris, H, W)  # (H*W,)
    pix_ids = (tri >= 0).nonzero().flatten()
    t_of = tri[pix_ids]
    pix = torch.stack([pix_ids % W, pix_ids // W], -1).float()
    planes = _triangle_planes(src.float(), tris, d)  # (T, 3)
    disp = torch.full((H * W,), float("nan"), device=dev)
    disp[pix_ids] = (planes[t_of, :2] * pix).sum(-1) + planes[t_of, 2]

    dv = d[tris]
    cut = (dv.max(1).values - dv.min(1).values) > thresh
    info = dict(cut_triangles=int(cut.sum()), cut_fraction=float(cut.float().mean()), cut_pixels=0)
    if not cut.any():
        return disp.view(H, W), cut, info

    # candidate surfaces: all triangle planes, then one fronto-parallel plane per vertex
    fronto = torch.stack([torch.zeros_like(d), torch.zeros_like(d), d], -1)  # (V, 3)
    all_planes = torch.cat([planes, fronto], 0)  # (T + V, 3)
    img = left[0].reshape(3, -1)
    tri_col = torch.zeros(T, 3, device=dev).index_add_(0, t_of, img[:, pix_ids].T)
    tri_col /= torch.bincount(t_of, minlength=T).clamp(min=1)[:, None].float()
    vx = src[:, 0].round().long().clamp(0, W - 1)
    vy = src[:, 1].round().long().clamp(0, H - 1)
    blur = F.avg_pool2d(F.pad(left, (2, 2, 2, 2), mode="replicate"), 5, stride=1)[0]
    vert_col = blur[:, vy, vx].T  # (V, 3)
    all_col = torch.cat([tri_col, vert_col], 0)

    # vertex -> incident triangles, padded table (V, maxdeg), -1 = none
    vt = tris.flatten()
    tt = torch.arange(T, device=dev).repeat_interleave(3)
    order = torch.argsort(vt, stable=True)
    vt, tt = vt[order], tt[order]
    deg = torch.bincount(vt, minlength=V)
    start = torch.cumsum(deg, 0) - deg
    slot = torch.arange(len(vt), device=dev) - start[vt]
    table = torch.full((V, int(deg.max())), -1, dtype=torch.long, device=dev)
    table[vt, slot] = tt

    cut_ids = cut.nonzero().flatten()
    cand = table[tris[cut_ids]].reshape(len(cut_ids), -1)  # (Tc, 3 * maxdeg) neighbouring triangles
    ok = cand >= 0
    ok &= ~cut[cand.clamp(min=0)]  # only surfaces that are not themselves stretched
    cand = torch.cat([cand, T + tris[cut_ids]], 1)  # + fronto-parallel planes of the 3 own vertices
    ok = torch.cat([ok, torch.ones(len(cut_ids), 3, dtype=torch.bool, device=dev)], 1)
    slot_of_cut = torch.full((T,), -1, dtype=torch.long, device=dev)
    slot_of_cut[cut_ids] = torch.arange(len(cut_ids), device=dev)

    C = cost_volume(left, right, D, "census", radius)
    if agg > 0:
        k = 2 * agg + 1
        C = F.avg_pool2d(F.pad(C[None], (agg, agg, agg, agg), mode="replicate"), k, stride=1)[0]
    Cf = C.reshape(D, -1)

    sel = cut[t_of]
    p_ids, p_xy = pix_ids[sel], pix[sel]
    s = slot_of_cut[t_of[sel]]
    pc, pok = cand[s], ok[s]  # (Pc, K)
    pl = all_planes[pc]  # (Pc, K, 3)
    dk = (pl[..., :2] * p_xy[:, None]).sum(-1) + pl[..., 2]  # (Pc, K) candidate disparity at the pixel
    pok &= (dk >= 0) & (dk <= D - 1)
    dc = dk.clamp(0, D - 1 - 1e-4)
    d0 = dc.floor().long()
    a = dc - d0
    cost = (1 - a) * Cf[d0, p_ids[:, None]] + a * Cf[d0 + 1, p_ids[:, None]]
    if beta > 0:
        cost = cost + beta * (img[:, p_ids].T[:, None] - all_col[pc]).abs().mean(-1)
    cost = torch.where(pok, cost, torch.full_like(cost, float("inf")))
    best = cost.argmin(1)
    has = pok.any(1)
    disp[p_ids[has]] = dk[has, best[has]]
    info["cut_pixels"] = int(has.sum())
    return disp.view(H, W), cut, info
