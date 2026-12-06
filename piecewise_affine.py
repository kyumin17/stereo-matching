"""Triangle mesh tools: building a grid mesh, rasterization with a z-buffer, and the piecewise affine image warp.

warp_by_mesh finds, for every pixel of the output, the triangle that covers it at its new position, and maps the pixel
back to the source image through the barycentric coordinates (an affine map per triangle). Triangles that are turned
over are left out by the caller (``triangle_flipped``); overlaps are resolved with a per-vertex depth.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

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
    tol = 1e-2  # px: rounding must not blank the border rows / columns (padding_mode covers the overshoot)
    valid &= (coords[:, 0] >= -tol) & (coords[:, 0] <= W - 1 + tol)
    valid &= (coords[:, 1] >= -tol) & (coords[:, 1] <= H - 1 + tol)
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


def triangle_adjacency(tris: torch.Tensor) -> torch.Tensor:
    """(P, 2) pairs of triangles sharing an edge."""
    T = tris.shape[0]
    e = torch.cat([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], 0)
    e = torch.sort(e, dim=1).values
    t = torch.arange(T, device=tris.device).repeat(3)
    key = e[:, 0] * (int(tris.max()) + 1) + e[:, 1]
    order = torch.argsort(key)
    key, t = key[order], t[order]
    same = key[1:] == key[:-1]  # an interior edge appears exactly twice
    return torch.stack([t[:-1][same], t[1:][same]], 1)


@torch.no_grad()
def segment_colour_jump(img: torch.Tensor, p: torch.Tensor, q: torch.Tensor, samples: int = 9,
                        trim: float = 0.2) -> torch.Tensor:
    """Largest colour jump between consecutive samples along each segment p -> q (S,).

    Large when the segment crosses an image edge (a likely depth discontinuity). The ends (``trim`` of
    the length on each side) are skipped: feature points sit on corners, so the endpoints always
    touch strong edges. img: (1, C, H, W) in [0, 1].
    """
    _, C, H, W = img.shape
    t = torch.linspace(trim, 1 - trim, samples, device=p.device)
    pts = p[:, None] + t[None, :, None] * (q - p)[:, None]  # (S, K, 2)
    g = torch.stack([pts[..., 0] / (W - 1) * 2 - 1, pts[..., 1] / (H - 1) * 2 - 1], -1)
    col = F.grid_sample(img, g[None].to(img.dtype), mode="bilinear", padding_mode="border",
                        align_corners=True)[0]  # (C, S, K)
    return (col[:, :, 1:] - col[:, :, :-1]).abs().mean(0).amax(-1)
