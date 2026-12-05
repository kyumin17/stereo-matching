"""Differentiable piecewise affine warp (Left -> Right) driven by control points.

- Control points are placed on a uniform grid over the Left image (``src``).
- Each control point has a learnable destination position in the Right frame (``dst``).
- The grid is split into triangles (2 per cell). Each triangle is mapped affinely
  from its src vertices to its dst vertices.
- Rendering (forward warp): for every pixel of the Right frame, find the dst
  triangle that contains it, compute barycentric coordinates w.r.t. the dst
  vertices, map them back to the Left image via the src vertices, and sample the
  Left image there (bilinear, ``grid_sample``).

Gradients flow from the pixel loss to the dst coordinates through the
barycentric coordinates. Triangle membership itself is discrete and computed
under ``no_grad``.

Occlusion (``allow_flip``): a dst triangle whose orientation is flipped w.r.t. its src
triangle means that part of the Left image folded behind something else, i.e. it is
occluded in the Right view. Flipped triangles are not rendered. Where several
non-flipped triangles overlap (around a fold), a z-buffer keeps the closest one, using a
per-vertex depth (by default the disparity ``src.x - dst.x``: larger = closer).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from epipolar import huber, normalization_matrix, project_rank2, sampson_distance


def make_grid_points(height: int, width: int, rows: int, cols: int) -> torch.Tensor:
    """Uniform control points covering the whole image, pixel coords (x, y). Shape (rows, cols, 2)."""
    ys = torch.linspace(0, height - 1, rows)
    xs = torch.linspace(0, width - 1, cols)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1)


def make_triangles(rows: int, cols: int) -> torch.Tensor:
    """Split each grid cell into two triangles. Returns (T, 3) vertex indices into a flattened grid."""
    tris = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            i00 = r * cols + c
            i01 = i00 + 1
            i10 = i00 + cols
            i11 = i10 + 1
            tris.append((i00, i01, i11))
            tris.append((i00, i11, i10))
    return torch.tensor(tris, dtype=torch.long)


def _barycentric(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, eps: float = 1e-8):
    """Barycentric coordinates of points p w.r.t. triangles (a, b, c). All tensors broadcast, last dim = 2."""
    v0 = b - a
    v1 = c - a
    v2 = p - a
    den = v0[..., 0] * v1[..., 1] - v1[..., 0] * v0[..., 1]
    den_safe = torch.where(den.abs() < eps, torch.full_like(den, eps), den)
    l1 = (v2[..., 0] * v1[..., 1] - v1[..., 0] * v2[..., 1]) / den_safe
    l2 = (v0[..., 0] * v2[..., 1] - v2[..., 0] * v0[..., 1]) / den_safe
    l0 = 1.0 - l1 - l2
    return torch.stack([l0, l1, l2], dim=-1), den


def triangle_flipped(from_pts: torch.Tensor, to_pts: torch.Tensor, tris: torch.Tensor) -> torch.Tensor:
    """(T,) bool: triangles whose orientation at ``to_pts`` is opposite to (or degenerate vs.) ``from_pts``."""
    a, b = from_pts[tris], to_pts[tris]
    _, den_a = _barycentric(a[:, 0], a[:, 0], a[:, 1], a[:, 2])
    _, den_b = _barycentric(b[:, 0], b[:, 0], b[:, 1], b[:, 2])
    return (den_a * den_b) <= 0


@torch.no_grad()
def rasterize_triangles(
    verts: torch.Tensor,
    tris: torch.Tensor,
    height: int,
    width: int,
    depth: torch.Tensor | None = None,
    skip: torch.Tensor | None = None,
) -> torch.Tensor:
    """For each pixel, the index of the triangle containing it (-1 if none). Returns (H*W,) long.

    Only the pixels inside each triangle's bounding box are tested, so the cost is
    proportional to the total bounding-box area (~2x the image area for a regular mesh)
    instead of (#pixels x #triangles). Fully vectorized, no Python loop over triangles.

    depth: optional (N,) per-vertex depth (larger = closer). It is interpolated inside each
           triangle and, where triangles overlap, the closest one wins (z-buffer).
    skip:  optional (T,) bool, triangles that are not rendered (e.g. flipped = occluded).
    Remaining ties (e.g. a pixel on a shared edge) go to the lowest triangle index.
    """
    device = verts.device
    T = tris.shape[0]
    tv = verts[tris]  # (T, 3, 2)

    # integer pixel bounding box of each triangle, clipped to the image
    lo = tv.amin(1).ceil().long()
    hi = tv.amax(1).floor().long()
    x0 = lo[:, 0].clamp(min=0)
    y0 = lo[:, 1].clamp(min=0)
    x1 = hi[:, 0].clamp(max=width - 1)
    y1 = hi[:, 1].clamp(max=height - 1)
    bw = (x1 - x0 + 1).clamp(min=0)
    bh = (y1 - y0 + 1).clamp(min=0)
    counts = bw * bh  # candidate pixels per triangle

    tri_idx = torch.full((height * width,), T, dtype=torch.long, device=device)
    total = int(counts.sum())
    if total == 0:
        return tri_idx.fill_(-1)

    # enumerate all (triangle, pixel) candidate pairs
    cand_tri = torch.repeat_interleave(torch.arange(T, device=device), counts)  # (N,)
    starts = torch.cumsum(counts, 0) - counts
    local = torch.arange(total, device=device) - starts[cand_tri]
    w = bw[cand_tri]
    px = x0[cand_tri] + local % w
    py = y0[cand_tri] + local // w

    p = torch.stack([px, py], dim=-1).to(verts.dtype)
    t = tv[cand_tri]  # (N, 3, 2)
    lam, den = _barycentric(p, t[:, 0], t[:, 1], t[:, 2])
    inside = (lam >= -1e-5).all(-1) & (den.abs() > 1e-6)
    if skip is not None:
        inside &= ~skip[cand_tri]

    pix_id = (py * width + px)[inside]
    cand_tri = cand_tri[inside]
    if depth is not None:
        z = (lam[inside] * depth[tris[cand_tri]].to(lam.dtype)).sum(-1)
        zbuf = torch.full((height * width,), float("-inf"), dtype=z.dtype, device=device)
        zbuf.scatter_reduce_(0, pix_id, z, reduce="amax", include_self=True)
        front = z >= zbuf[pix_id] - 1e-4
        pix_id, cand_tri = pix_id[front], cand_tri[front]
    tri_idx.scatter_reduce_(0, pix_id, cand_tri, reduce="amin", include_self=True)
    tri_idx[tri_idx == T] = -1
    return tri_idx


@torch.no_grad()
def warp_by_mesh(
    img: torch.Tensor,
    from_pts: torch.Tensor,
    to_pts: torch.Tensor,
    tris: torch.Tensor,
    depth: torch.Tensor | None = None,
    skip: torch.Tensor | None = None,
):
    """Piecewise affine warp of ``img`` whose mesh vertices sit at ``from_pts`` so they land on ``to_pts``.

    img: (B, C, H, W); from_pts, to_pts: (N, 2) pixel coords; tris: (T, 3).
    depth / skip: see ``rasterize_triangles`` (z-buffer and occluded triangles).
    Returns (warped (B, C, H, W), valid mask (B, 1, H, W)). Not differentiable (used for outputs).
    """
    B, _, H, W = img.shape
    tri_idx = rasterize_triangles(to_pts, tris, H, W, depth=depth, skip=skip)
    valid = tri_idx >= 0
    vid = tris[tri_idx.clamp(min=0)]
    ys, xs = torch.meshgrid(
        torch.arange(H, device=img.device, dtype=to_pts.dtype),
        torch.arange(W, device=img.device, dtype=to_pts.dtype),
        indexing="ij",
    )
    pix = torch.stack([xs, ys], dim=-1).reshape(-1, 2)
    d = to_pts[vid]
    lam, _ = _barycentric(pix, d[:, 0], d[:, 1], d[:, 2])
    coords = (lam[..., None] * from_pts[vid]).sum(1)
    valid &= (coords[:, 0] >= 0) & (coords[:, 0] <= W - 1) & (coords[:, 1] >= 0) & (coords[:, 1] <= H - 1)
    gx = coords[:, 0] / (W - 1) * 2 - 1
    gy = coords[:, 1] / (H - 1) * 2 - 1
    grid = torch.stack([gx, gy], dim=-1).reshape(1, H, W, 2).expand(B, -1, -1, -1).to(img.dtype)
    warped = torch.nn.functional.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=True)
    mask = valid.reshape(1, 1, H, W).expand(B, -1, -1, -1).to(img.dtype)
    return warped, mask


def mesh_edges(tris: torch.Tensor) -> torch.Tensor:
    """Unique undirected edges (E, 2) of a triangle mesh."""
    e = torch.cat([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], 0)
    e = torch.sort(e, dim=1).values
    return torch.unique(e, dim=0)


class PiecewiseAffineWarp(nn.Module):
    """Learnable control-point mesh. ``dst = src + offset * constraint_mask``.

    src_points: (N, 2) initial control points on the Left image, pixel coords (x, y).
    learn_src:  if True, the control-point positions on the Left image are learnable too:
                ``src = src_init + src_offset * src_mask``. The per-point displacement (dx, dy) =
                ``offset`` is kept as its own parameter, so moving a src point by delta also moves its
                dst point by delta (``dst = src + offset``). The gradient w.r.t. src therefore measures
                how the loss changes when a control point is relocated while keeping its (dx, dy).
                Border points may only slide along their border (corners fixed) so the Left image
                stays fully covered by the mesh.
    tris:       (T, 3) triangle vertex indices.
    init_dst:   optional (N, 2) initial positions in the Right frame (default: identity).

    boundary (applies to points lying on the image border):
        "slide" - border points may only slide along the border, corners fixed (full coverage is kept)
        "fixed" - border points do not move
        "free"  - border points move freely (uncovered pixels are masked out of the loss)
    horizontal_only: if True, only x coordinates are optimized (rectified stereo).
    allow_flip: if True, dst triangles may flip; a flipped triangle is treated as occluded (not rendered)
                and overlapping triangles are resolved with a z-buffer on ``vertex_depth()``.
    depth_order: per-vertex depth for the z-buffer (larger = closer):
        "disparity"     - src.x - dst.x   (Left -> Right stereo: closer objects shift left)
        "neg-disparity" - dst.x - src.x   (if the image pair is swapped)
        "magnitude"     - |dst - src|     (non-rectified: the larger motion is in front)
    """

    def __init__(
        self,
        height: int,
        width: int,
        src_points: torch.Tensor,
        tris: torch.Tensor,
        boundary: str = "slide",
        horizontal_only: bool = False,
        init_dst: torch.Tensor | None = None,
        learn_src: bool = False,
        allow_flip: bool = False,
        depth_order: str = "disparity",
    ):
        super().__init__()
        self.height, self.width = height, width
        self.learn_src = learn_src
        self.allow_flip = allow_flip
        if depth_order not in ("disparity", "neg-disparity", "magnitude"):
            raise ValueError(f"unknown depth_order: {depth_order}")
        self.depth_order = depth_order
        src = src_points.float().reshape(-1, 2)
        N = src.shape[0]
        self.register_buffer("src_init", src)  # (N, 2) initial control points on the Left image
        self.register_buffer("tris", tris.long())
        self.register_buffer("edges", mesh_edges(self.tris))

        mask = torch.ones(N, 2)
        on_left = src[:, 0] <= 0.5
        on_right = src[:, 0] >= width - 1.5
        on_top = src[:, 1] <= 0.5
        on_bottom = src[:, 1] >= height - 1.5
        if boundary in ("slide", "fixed"):
            mask[on_left | on_right, 0] = 0
            mask[on_top | on_bottom, 1] = 0
            if boundary == "fixed":
                mask[on_left | on_right | on_top | on_bottom] = 0
        elif boundary != "free":
            raise ValueError(f"unknown boundary mode: {boundary}")
        if horizontal_only:
            mask[:, 1] = 0
        self.register_buffer("mask", mask)
        # points not on the image border: only these correspond to real scene points (epipolar constraint)
        self.register_buffer("interior", ~(on_left | on_right | on_top | on_bottom))
        self.F_n = None  # fundamental matrix in normalized coords (set_fundamental)

        init = torch.zeros(N, 2) if init_dst is None else (init_dst.float().reshape(-1, 2) - src)
        self.offset = nn.Parameter(init * mask)

        # src points: border points slide along their border, corners stay fixed
        src_mask = torch.zeros(N, 2) if (not learn_src or boundary == "fixed") else torch.ones(N, 2)
        src_mask[on_left | on_right, 0] = 0
        src_mask[on_top | on_bottom, 1] = 0
        self.register_buffer("src_mask", src_mask)
        self.src_offset = nn.Parameter(torch.zeros(N, 2), requires_grad=learn_src)

        tv = src[self.tris]
        _, den = _barycentric(tv[:, 0], tv[:, 0], tv[:, 1], tv[:, 2])
        self.register_buffer("src_orient", torch.sign(den))  # orientation of each source triangle
        self.register_buffer("src_area2", den.abs().clamp(min=1e-3))  # 2x source triangle area
        el = (src[self.edges[:, 0]] - src[self.edges[:, 1]]).norm(dim=-1).clamp(min=1e-3)
        self.register_buffer("edge_len", el)

        ys, xs = torch.meshgrid(
            torch.arange(height, dtype=torch.float32), torch.arange(width, dtype=torch.float32), indexing="ij"
        )
        self.register_buffer("pix", torch.stack([xs, ys], dim=-1).reshape(-1, 2), persistent=False)

    @classmethod
    def from_grid(cls, height: int, width: int, rows: int, cols: int, **kw) -> "PiecewiseAffineWarp":
        """Uniform rows x cols grid of control points (the original behaviour)."""
        assert rows >= 2 and cols >= 2
        src = make_grid_points(height, width, rows, cols).reshape(-1, 2)
        return cls(height, width, src, make_triangles(rows, cols), **kw)

    @property
    def src(self) -> torch.Tensor:
        """Current control points on the Left image."""
        if not self.learn_src:
            return self.src_init
        return self.src_init + self.src_offset * self.src_mask

    @property
    def dst(self) -> torch.Tensor:
        return self.src + self.offset * self.mask

    # ---------------- epipolar geometry ----------------
    def set_fundamental(self, F_pix: torch.Tensor, learn: bool = False) -> None:
        """Set the fundamental matrix (pixel coords, Left -> Right). ``learn``: optimize it jointly.

        Stored as F_n in Hartley-normalized coordinates (F_pix = T^T F_n T) for good conditioning.
        """
        T = normalization_matrix(self.height, self.width)
        F_n = torch.linalg.inv(T).T @ F_pix.double().cpu() @ torch.linalg.inv(T)
        F_n = project_rank2(F_n).float().to(self.offset.device)
        for name in ("F_n", "F_T"):  # drop a previous value (plain attribute, buffer or parameter)
            self._buffers.pop(name, None)
            self._parameters.pop(name, None)
            self.__dict__.pop(name, None)
        self.register_buffer("F_T", T.float().to(self.offset.device))
        if learn:
            self.F_n = nn.Parameter(F_n)
        else:
            self.register_buffer("F_n", F_n)

    @property
    def F(self) -> torch.Tensor | None:
        """Fundamental matrix in pixel coords (float64)."""
        if self.F_n is None:
            return None
        T = self.F_T.double()
        return T.T @ self.F_n.double() @ T

    def epipolar_error(self) -> torch.Tensor:
        """(N_interior,) Sampson distance (px) of each interior control point (src -> dst)."""
        idx = self.interior
        return sampson_distance(self.F, self.src[idx], self.dst[idx])

    def epipolar_loss(self, delta: float = 1.0) -> torch.Tensor:
        """Robust (Huber, px) Sampson distance of the interior control points to the shared F."""
        if self.F_n is None or not bool(self.interior.any()):
            return self.offset.new_zeros(())
        return huber(self.epipolar_error(), delta).mean().to(self.offset.dtype)

    @torch.no_grad()
    def project_(self) -> None:
        """Keep src inside the Left image and F rank-2 / unit norm (call after each optimizer step)."""
        if isinstance(self.F_n, nn.Parameter):
            self.F_n.copy_(project_rank2(self.F_n.double()).to(self.F_n.dtype))
        if not self.learn_src:
            return
        s = self.src_init + self.src_offset * self.src_mask
        lo = torch.zeros(2, device=s.device)
        hi = torch.tensor([self.width - 1.0, self.height - 1.0], device=s.device)
        self.src_offset.copy_((torch.maximum(torch.minimum(s, hi), lo) - self.src_init) * self.src_mask)

    def vertex_depth(self) -> torch.Tensor:
        """(N,) per-vertex depth used for the z-buffer (larger = closer)."""
        disp = (self.dst - self.src).detach()
        if self.depth_order == "disparity":
            return -disp[:, 0]
        if self.depth_order == "neg-disparity":
            return disp[:, 0]
        return disp.norm(dim=-1)

    def flipped(self) -> torch.Tensor:
        """(T,) bool: dst triangles flipped w.r.t. src (= occluded in the Right view)."""
        return triangle_flipped(self.src.detach(), self.dst.detach(), self.tris)

    def raster_args(self) -> dict:
        """depth / skip arguments for rasterize_triangles / warp_by_mesh (empty if flips are not allowed)."""
        if not self.allow_flip:
            return {}
        return dict(depth=self.vertex_depth(), skip=self.flipped())

    @torch.no_grad()
    def occlusion_left(self) -> torch.Tensor:
        """(H, W) bool: Left pixels that are not visible in the Right view.

        A Left pixel is occluded if its triangle is flipped, or if it lands on a Right pixel that is
        rendered from a different place of the Left image (it lost the z-buffer).
        """
        H, W = self.height, self.width
        src, dst = self.src.detach(), self.dst.detach()
        tri_l = rasterize_triangles(src, self.tris, H, W)
        ok = tri_l >= 0
        vid = self.tris[tri_l.clamp(min=0)]
        s = src[vid]
        lam, _ = _barycentric(self.pix, s[:, 0], s[:, 1], s[:, 2])
        fwd = (lam[..., None] * dst[vid]).sum(1)  # Left pixel -> Right position
        back, valid = self.dense_source_coords()  # Right pixel -> Left position
        grid = torch.stack([fwd[:, 0] / (W - 1) * 2 - 1, fwd[:, 1] / (H - 1) * 2 - 1], -1).reshape(1, H, W, 2)
        bk = torch.cat([back.detach(), valid[..., None].to(back.dtype)], -1).permute(2, 0, 1)[None]
        smp = F.grid_sample(bk, grid, mode="nearest", padding_mode="zeros", align_corners=True)[0]
        smp = smp.permute(1, 2, 0).reshape(-1, 3)
        lost = (smp[:, 2] < 0.5) | ((smp[:, :2] - self.pix).norm(dim=-1) > 1.5)
        occ = ok & (self.flipped()[tri_l.clamp(min=0)] | lost)
        return occ.reshape(H, W)

    def dense_source_coords(self):
        """For every Right-frame pixel, the Left-image coordinate it samples from.

        Returns (coords (H, W, 2) in pixel units, valid (H, W) bool).
        """
        H, W = self.height, self.width
        dst = self.dst
        src = self.src
        tri_idx = rasterize_triangles(dst.detach(), self.tris, H, W, **self.raster_args())
        valid = tri_idx >= 0
        safe_idx = tri_idx.clamp(min=0)

        vid = self.tris[safe_idx]  # (P, 3)
        d = dst[vid]  # (P, 3, 2)  -- carries grad (offset, and src if learn_src)
        s = src[vid]  # (P, 3, 2)  -- carries grad if learn_src
        lam, _ = _barycentric(self.pix, d[:, 0], d[:, 1], d[:, 2])  # (P, 3)
        coords = (lam[..., None] * s).sum(1)  # (P, 2)

        in_img = (
            (coords[:, 0] >= 0) & (coords[:, 0] <= W - 1) & (coords[:, 1] >= 0) & (coords[:, 1] <= H - 1)
        )
        valid = valid & in_img.detach()
        return coords.reshape(H, W, 2), valid.reshape(H, W)

    def forward(self, left: torch.Tensor):
        """Warp Left image (B, C, H, W) into the Right frame. Returns (warped, valid mask (B,1,H,W))."""
        H, W = self.height, self.width
        coords, valid = self.dense_source_coords()
        gx = coords[..., 0] / (W - 1) * 2 - 1
        gy = coords[..., 1] / (H - 1) * 2 - 1
        grid = torch.stack([gx, gy], dim=-1)[None].expand(left.shape[0], -1, -1, -1)
        warped = F.grid_sample(left, grid, mode="bilinear", padding_mode="border", align_corners=True)
        mask = valid[None, None].to(left.dtype).expand(left.shape[0], 1, -1, -1)
        return warped, mask

    # ---------------- regularizers ----------------
    def smoothness_loss(self) -> torch.Tensor:
        """Mean squared gradient of the displacement field along mesh edges.

        Each edge contributes (|disp_i - disp_j| / |src_i - src_j|)^2, i.e. a finite-difference
        gradient (dimensionless). This makes the penalty independent of mesh density, so a sparse
        feature mesh with long edges is not over-constrained compared to a dense grid.
        """
        disp = self.dst - self.src
        dd = disp[self.edges[:, 0]] - disp[self.edges[:, 1]]
        return (dd.pow(2).sum(-1) / self.edge_len.pow(2)).mean()

    def _tri_ratio(self, pts: torch.Tensor) -> torch.Tensor:
        """Signed area of each triangle of ``pts`` relative to the initial source triangle."""
        v = pts[self.tris]
        _, den = _barycentric(v[:, 0], v[:, 0], v[:, 1], v[:, 2])
        return den * self.src_orient / self.src_area2

    def fold_loss(self, min_ratio: float = 0.1) -> torch.Tensor:
        """Penalize triangles that collapse or flip (signed area below ``min_ratio`` of the initial source area).

        Applied to the dst mesh (unless flips are allowed, i.e. occlusion), and also to the src mesh
        when src points are learnable.
        """
        loss = self.offset.new_zeros(())
        if not self.allow_flip:
            loss = loss + F.relu(min_ratio - self._tri_ratio(self.dst)).pow(2).mean()
        if self.learn_src:
            loss = loss + F.relu(min_ratio - self._tri_ratio(self.src)).pow(2).mean()
        return loss

    def src_anchor_loss(self) -> torch.Tensor:
        """Mean squared drift of src points from their initial positions, relative to the local edge length."""
        if not self.learn_src:
            return self.offset.new_zeros(())
        drift = (self.src - self.src_init).pow(2).sum(-1)
        return (drift / self.edge_len.mean().pow(2)).mean()
