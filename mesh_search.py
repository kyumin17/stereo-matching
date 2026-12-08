"""Matching cost and discrete disparity search on a graph (rectified stereo).

Every node (a region of the mesh, see region_stereo.py) evaluates every integer disparity 0..D-1, and neighbouring
nodes are coupled by a truncated smoothness term. The resulting MRF is solved with min-sum loopy belief propagation:

    E(d) = sum_v U_v(d_v) + sum_(i,j) lam * w_ij * min(max(|d_i - d_j| - delta_ij, 0), tau)

delta_ij is a dead zone, proportional to the distance of the nodes: neighbours on a slanted plane legitimately differ
in disparity, and are not penalized for it (a plain truncated-linear term flattens slanted floors / tables).

1. cost_volume: C(d, y, x) = matching cost of Left (x, y) <-> Right (x - d, y)   (census)
2. mesh_bp:     min-sum BP; a truncated-linear message is computed in O(D) with two cummin passes
3. subpixel:    parabola through the belief around its minimum
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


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
    """(K, H, W) bool, K <= 30 -> (H, W) int32 with bit k = bits[k]."""
    out = torch.zeros(bits.shape[1:], dtype=torch.int32, device=bits.device)
    for k, b in enumerate(bits):
        out |= b.int() << k
    return out


def _popcount32_(x: torch.Tensor) -> torch.Tensor:
    """Number of set bits of each (non-negative, < 2^30) int32. Overwrites x."""
    x -= (x >> 1) & 0x55555555
    x = (x & 0x33333333).add_((x >> 2).bitwise_and_(0x33333333))
    x += x >> 4
    x &= 0x0F0F0F0F
    x *= 0x01010101
    return x.bitwise_right_shift_(24)


@torch.no_grad()
def cost_volume(left: torch.Tensor, right: torch.Tensor, num_disp: int, radius: int = 2) -> torch.Tensor:
    """(D, H, W) matching cost in [0, 1] of Left (x, y) vs Right (x - d, y) for d = 0..D-1.

    The cost is the Hamming distance of the (2r+1)^2 census codes / number of bits.
    Pixels whose match falls outside the Right image get the volume's median cost (no evidence either way).
    """
    gl, gr = _gray(left), _gray(right)
    _, _, H, W = gl.shape
    C = torch.empty(num_disp, H, W, device=left.device)
    cl, cr = _census(gl, radius), _census(gr, radius)
    nb = cl.shape[0]
    packed = nb <= 30
    if packed:  # one int32 per pixel, popcount by bit tricks
        ql, qr = _pack_bits(cl), _pack_bits(cr)
    for d in range(min(num_disp, W)):  # one disparity at a time: the working set stays in the CPU cache
        if packed:
            ham = _popcount32_(ql[:, d:] ^ qr[:, : W - d])
        else:
            ham = (cl[:, :, d:] ^ cr[:, :, : W - d]).sum(0)
        C[d, :, d:] = ham.float().div_(nb)
    outside = torch.arange(W, device=C.device)[None, None] < torch.arange(num_disp, device=C.device)[:, None, None]
    outside = outside.expand(-1, H, -1)  # (D, H, W): match x - d falls left of the Right image
    fill = C[:, ::7, ::7][~outside[:, ::7, ::7]].median()  # median of a subsample of the in-image costs
    return C.masked_fill_(outside, fill)


def _window_min_sorted(h: torch.Tensor, groups: list[tuple[int, int, int]]) -> torch.Tensor:
    """g(d') = min_{|d - d'| <= delta} h(d) for rows sorted by delta: groups = [(start, end, delta)] contiguous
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
    """Min-sum loopy BP on the graph. Returns (belief (V, D), integer labels (V,)).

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
