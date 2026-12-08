"""Stereo matching on a triangle mesh that can tear at depth edges.

With one disparity per mesh vertex, foreground and background would always be connected by stretched triangles. Here the
unknown is one disparity per region (a group of triangles), and the mesh is connected afterwards:

1. canny_mesh.build_canny_mesh: triangles that never cross an image edge, each with its region
2. search_regions: E(d) = sum_r U_r(d_r) + sum_(r,s) lam * w_rs * min(max(|d_r - d_s| - delta_rs, 0), tau), solved
   with belief propagation (mesh_search.py). U_r(d) = mean census cost over the pixels of region r (the costs of
   two regions never mix), w_rs = colour similarity * length of the common boundary
3. refine_planes: every region becomes a slanted plane d(x, y) = c + a (x - cx) + b (y - cy), polished on the same
   census cost, with a truncated penalty on the step between two planes along their common boundary
4. weld: around every mesh vertex, regions whose disparities are within ``weld`` px share the vertex (at their mean
   disparity); the others get their own copy of it, i.e. the mesh is torn there
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F

from canny_mesh import build_canny_mesh
from mesh_search import cost_volume, mesh_bp, subpixel
from piecewise_affine import rasterize_triangles


class Mesh(NamedTuple):
    """Triangle mesh over an image with a disparity per vertex: image (x, y) <-> other image (x - d, y)
    (x + d if the mesh lies on the Right image)."""

    src: torch.Tensor  # (V, 2) vertex positions; the copies of a torn vertex have the same position
    tris: torch.Tensor  # (T, 3)
    d: torch.Tensor  # (V,)
    gaps: torch.Tensor  # (G, 3) triangles across the tears: no area in src, they open up in other views


def region_edges(tris: torch.Tensor, region: torch.Tensor, src: torch.Tensor):
    """Mesh edges between two regions, as directed half edges of their two triangles.

    Returns (ta, tb (E,) triangles on either side, ia, ib (E, 2) corner numbers of the edge's end points (u, v) in ta
    and tb, length (E,)). u -> v follows the winding of ta.
    """
    T = tris.shape[0]
    dev = tris.device
    c0 = torch.tensor([0, 1, 2], device=dev).repeat_interleave(T)  # corner k -> k + 1 of every triangle
    c1 = (c0 + 1) % 3
    t = torch.arange(T, device=dev).repeat(3)
    u, v = tris[t, c0], tris[t, c1]
    key = torch.minimum(u, v) * (int(tris.max()) + 1) + torch.maximum(u, v)
    order = torch.argsort(key, stable=True)
    key = key[order]
    i = (key[1:] == key[:-1]).nonzero().flatten()
    a, b = order[i], order[i + 1]
    keep = region[t[a]] != region[t[b]]
    a, b = a[keep], b[keep]
    length = (src[u[a]] - src[v[a]]).norm(dim=-1)
    ib = torch.stack([c0[b], c1[b]], 1)
    same = (u[a] == u[b])[:, None]  # normally tb runs along the edge the other way round
    return t[a], t[b], torch.stack([c0[a], c1[a]], 1), torch.where(same, ib, ib.flip(1)), length


class Regions(NamedTuple):
    """The R regions of a mesh, their pixels and the graph of touching regions."""

    pix: torch.Tensor  # (P,) pixel index y * W + x
    reg: torch.Tensor  # (P,) region of each pixel
    n: torch.Tensor  # (R,) number of pixels
    centre: torch.Tensor  # (R, 2) mean pixel position
    edges: torch.Tensor  # (E, 2) touching regions
    w: torch.Tensor  # (E,) colour similarity (0.1 .. 1)
    border: torch.Tensor  # (E,) length of the common boundary / mean over the edges
    seam_edge: torch.Tensor  # (Q,) boundary segment -> edge
    seam_pts: torch.Tensor  # (Q, 2, 2) end points of the segment
    seam_len: torch.Tensor  # (Q,) its share of the edge's boundary (sums to 1 per edge)


def build_regions(ref: torch.Tensor, src: torch.Tensor, tris: torch.Tensor, region: torch.Tensor) -> Regions:
    _, _, H, W = ref.shape
    dev = ref.device
    R = int(region.max()) + 1
    tri = rasterize_triangles(src.double(), tris, H, W)
    pix = (tri >= 0).nonzero().flatten()
    reg = region[tri[pix]]
    n = torch.bincount(reg, minlength=R).float()
    mean = lambda val: torch.zeros(R, val.shape[1], device=dev).index_add_(0, reg, val) / n.clamp(min=1)[:, None]  # noqa: E731
    colour = mean(ref[0].reshape(3, -1).T[pix])
    centre = mean(torch.stack([pix % W, pix // W], -1).float())

    ta, tb, ia, _, length = region_edges(tris, region, src)
    ra, rb = region[ta], region[tb]
    uniq, inv = torch.unique(torch.minimum(ra, rb) * R + torch.maximum(ra, rb), return_inverse=True)
    edges = torch.stack([uniq // R, uniq % R], 1)
    border = torch.zeros(len(uniq), device=dev).index_add_(0, inv, length.float())
    jump = (colour[edges[:, 0]] - colour[edges[:, 1]]).abs().mean(1)
    w = torch.exp(-jump / jump.median().clamp(min=1e-3)).clamp(min=0.1)
    pts = torch.stack([src[tris[ta, ia[:, 0]]], src[tris[ta, ia[:, 1]]]], 1).float()
    return Regions(pix, reg, n, centre, edges, w, border / border.mean(), inv, pts,
                   length.float() / border[inv].clamp(min=1e-6))


@torch.no_grad()
def search_regions(C: torch.Tensor, rg: Regions, lam: float = 0.2, tau: float = 2.0, slope: float = 0.2,
                   iters: int = 30) -> torch.Tensor:
    """(R,) disparity of every region from the cost volume C (D, H, W).
    lam, tau, slope: as in mesh_search (delta = slope * centre distance)."""
    D, R = C.shape[0], len(rg.n)
    C = C.reshape(D, -1)
    U = torch.zeros(D, R, device=C.device)
    for k in range(D):
        U[k].index_add_(0, rg.reg, C[k, rg.pix])
    U = (U / rg.n.clamp(min=1)).T.contiguous()
    U[rg.n == 0] = U[rg.n > 0].mean()  # slivers without a pixel: no evidence
    i, j = rg.edges.unbind(1)
    delta = (slope * (rg.centre[i] - rg.centre[j]).norm(dim=-1)).round().long()
    belief, labels = mesh_bp(U, rg.edges, rg.w * rg.border.clamp(max=3.0), lam, tau, iters, delta=delta)
    return subpixel(belief, labels)


def fit_slopes(d: torch.Tensor, rg: Regions, max_slope: float = 0.8) -> torch.Tensor:
    """(R, 2) slope (a, b) of each region from the disparities d (R,) of its neighbours: weighted least squares of
    d_s - d_r = (a, b) . (centre_s - centre_r), leaving out neighbours across a depth edge."""
    i, j = torch.cat([rg.edges, rg.edges.flip(1)]).unbind(1)
    e = rg.centre[j] - rg.centre[i]
    dd = d[j] - d[i]
    dist = e.norm(dim=-1).clamp(min=1.0)
    w = (rg.w * rg.border).repeat(2) * (dd.abs() <= max_slope * dist) * (rg.n[j] > 0) / dist
    R = len(d)
    A = torch.zeros(R, 2, 2, device=d.device).index_add_(0, i, w[:, None, None] * e[:, :, None] * e[:, None, :])
    y = torch.zeros(R, 2, device=d.device).index_add_(0, i, w[:, None] * e * dd[:, None])
    ridge = 0.1 * A.diagonal(dim1=1, dim2=2).sum(-1).clamp(min=1.0)  # weak evidence -> towards fronto-parallel
    A = A + ridge[:, None, None] * torch.eye(2, device=d.device)
    return torch.linalg.solve(A, y).clamp(-max_slope, max_slope)


@torch.no_grad()
def refine_planes(C: torch.Tensor, rg: Regions, d: torch.Tensor, iters: int = 50, lr: float = 0.1,
                  seam: float = 0.1, tau: float = 2.0, max_slope: float = 0.8, agg: int = 1) -> torch.Tensor:
    """Slanted plane (c, a, b) of every region (R, 3), starting from its disparity d: d(p) = c + (a, b) . (p - centre).

    Minimizes  sum_r mean_(p in r) C(d_r(p), p)  +  seam * sum_(r,s) w_rs * border_rs * mean_(q on the common boundary)
    min(|d_r(q) - d_s(q)|, tau).  C is box filtered with radius ``agg`` and linear between integer disparities. Beyond
    tau the penalty is constant, so it does not pull foreground and background together.
    The initial slope is the one fitted to the neighbours, or 0 where that matches the images better.
    """
    D, H, W = C.shape
    if agg > 0:
        C = F.avg_pool2d(F.pad(C[None], (agg,) * 4, mode="replicate"), 2 * agg + 1, stride=1)[0]
    C = C.reshape(D, -1)
    R, n = len(d), rg.n.clamp(min=1)
    off = torch.stack([rg.pix % W, rg.pix // W], -1).float() - rg.centre[rg.reg]  # (P, 2)
    size = n.sqrt()  # the slopes are optimized as a * size, i.e. in px of disparity like c
    i, j = rg.edges[rg.seam_edge].unbind(1)
    off_i, off_j = rg.seam_pts - rg.centre[i][:, None], rg.seam_pts - rg.centre[j][:, None]  # (Q, 2, 2)
    ws = seam * ((rg.w * rg.border)[rg.seam_edge] * rg.seam_len)[:, None] / 2  # two end points per segment
    sum_to = lambda idx, val: torch.bincount(idx, weights=val, minlength=R).float()  # noqa: E731

    def lookup(c, g):
        dp = c[rg.reg] + (g[rg.reg] * off).sum(-1)
        inside = (dp >= 0) & (dp <= D - 1 - 1e-3)
        dp = dp.clamp(0, D - 1 - 1e-3)
        k = dp.long()
        c0, c1 = C[k, rg.pix], C[k + 1, rg.pix]
        return c0 + (dp - k) * (c1 - c0), (c1 - c0) * inside

    d = d.float()
    g0 = fit_slopes(d, rg, max_slope)
    better = sum_to(rg.reg, lookup(d, g0)[0]) < sum_to(rg.reg, lookup(d, torch.zeros_like(g0))[0])
    x = torch.cat([d[:, None], g0 * better[:, None] * size[:, None]], 1)
    opt = torch.optim.Adam([x], lr=lr)
    for it in range(iters):
        opt.param_groups[0]["lr"] = lr * (1 - 0.9 * it / iters)
        c, g = x[:, 0], x[:, 1:] / size[:, None]
        slope_cost = lookup(c, g)[1]
        step = c[i, None] + (off_i * g[i][:, None]).sum(-1) - c[j, None] - (off_j * g[j][:, None]).sum(-1)  # (Q, 2)
        gs = ws * step / torch.sqrt(step * step + 1e-4) * (step.abs() < tau)
        grad = [sum_to(rg.reg, slope_cost) / n + sum_to(i, gs.sum(1)) - sum_to(j, gs.sum(1))]
        for k in range(2):
            grad.append((sum_to(rg.reg, slope_cost * off[:, k]) / n + sum_to(i, (gs * off_i[:, :, k]).sum(1))
                         - sum_to(j, (gs * off_j[:, :, k]).sum(1))) / size)
        x.grad = torch.stack(grad, 1)
        opt.step()
        x[:, 0].clamp_(0, D - 1)
        lim = (max_slope * size)[:, None]
        x[:, 1:] = torch.maximum(torch.minimum(x[:, 1:], lim), -lim)
    return torch.cat([x[:, :1], x[:, 1:] / size[:, None]], 1)


@torch.no_grad()
def weld_mesh(src: torch.Tensor, tris: torch.Tensor, region: torch.Tensor, corner_d: torch.Tensor, weld: float) -> Mesh:
    """Join the regions into a mesh, torn where they disagree.

    corner_d: (T, 3) disparity that each triangle's region assigns to its corners (equal for the triangles of one
    region around a vertex). Around a vertex the disparities are sorted and split wherever the gap exceeds ``weld``.
    """
    V, R = src.shape[0], int(region.max()) + 1
    key = (tris * R + region[:, None]).flatten()  # (vertex, region) pairs
    pairs, inv = torch.unique(key, return_inverse=True)
    dp = torch.zeros(len(pairs), dtype=corner_d.dtype, device=src.device)
    dp[inv] = corner_d.flatten()
    vert = pairs // R
    order = torch.argsort(dp, stable=True)
    order = order[torch.argsort(vert[order], stable=True)]  # by vertex, then by disparity
    vs, ds = vert[order], dp[order]
    new = torch.ones(len(order), dtype=torch.bool, device=src.device)
    new[1:] = (vs[1:] != vs[:-1]) | (ds[1:] - ds[:-1] > weld)
    group = torch.cumsum(new.long(), 0) - 1
    G = int(group[-1]) + 1
    cnt = torch.bincount(group, minlength=G).to(ds.dtype)
    d = torch.zeros(G, dtype=ds.dtype, device=src.device).index_add_(0, group, ds) / cnt
    group_of_pair = torch.empty_like(group)
    group_of_pair[order] = group
    tris2 = group_of_pair[inv].view(-1, 3)

    ta, tb, ia, ib, _ = region_edges(tris, region, src)
    u1, v1 = tris2[ta, ia[:, 0]], tris2[ta, ia[:, 1]]
    u2, v2 = tris2[tb, ib[:, 0]], tris2[tb, ib[:, 1]]
    gaps = torch.cat([torch.stack([v1, u1, u2], 1)[u1 != u2], torch.stack([v1, u2, v2], 1)[v1 != v2]])
    return Mesh(src[vs[new]], tris2, d, gaps)


def match_mesh(ref: torch.Tensor, other: torch.Tensor, ndisp: int, area: float, canny: tuple[float, float],
               simplify: float, weld: float, refine_iters: int, seam: float) -> Mesh:
    """Mesh on ``ref``, matched to ``other``: ref (x, y) <-> other (x - d, y)."""
    src, tris, region = build_canny_mesh(ref, area, *canny, simplify)
    src, tris, region = src.to(ref.device), tris.to(ref.device), region.to(ref.device)
    rg = build_regions(ref, src, tris, region)
    C = cost_volume(ref, other, ndisp)
    d = search_regions(C, rg)
    if refine_iters > 0:
        pl = refine_planes(C, rg, d, refine_iters, seam=seam)[region]  # (T, 3)
        corner_d = pl[:, :1] + ((src[tris] - rg.centre[region][:, None]) * pl[:, None, 1:]).sum(-1)
        corner_d = corner_d.clamp(min=0)
    else:
        corner_d = d[region][:, None].expand(-1, 3)
    return weld_mesh(src, tris, region, corner_d, weld)


def match_stereo(left: torch.Tensor, right: torch.Tensor, ndisp: int, area: float = 300.0,
                 canny: tuple[float, float] = (50.0, 150.0), simplify: float = 1.0, weld: float = 1.0,
                 refine_iters: int = 50, seam: float = 0.1) -> tuple[Mesh, Mesh]:
    """(Left mesh, Right mesh). The Right image is matched mirrored, so that its matches are at x - d as well.
    refine_iters = 0: no slanted planes, one disparity per region."""
    args = (ndisp, area, canny, simplify, weld, refine_iters, seam)
    mesh_l = match_mesh(left, right, *args)
    mesh_r = match_mesh(right.flip(-1), left.flip(-1), *args)
    return mesh_l, mesh_r._replace(src=torch.stack([left.shape[-1] - 1 - mesh_r.src[:, 0], mesh_r.src[:, 1]], -1))
