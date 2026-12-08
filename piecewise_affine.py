"""Which triangle of a mesh covers each pixel (the matching needs the pixels of every region)."""

from __future__ import annotations

import torch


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


@torch.no_grad()
def rasterize_triangles(
    verts: torch.Tensor,
    tris: torch.Tensor,
    height: int,
    width: int,
) -> torch.Tensor:
    """For each pixel, the index of the triangle containing it (-1 if none). Returns (H*W,) long.

    Only the pixels inside each triangle's bounding box are tested, so the cost is
    proportional to the total bounding-box area (~2x the image area for a regular mesh)
    instead of (#pixels x #triangles). Fully vectorized, no Python loop over triangles.

    Ties (e.g. a pixel on a shared edge) go to the lowest triangle index.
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

    pix_id = (py * width + px)[inside]
    cand_tri = cand_tri[inside]
    tri_idx.scatter_reduce_(0, pix_id, cand_tri, reduce="amin", include_self=True)
    tri_idx[tri_idx == T] = -1
    return tri_idx
