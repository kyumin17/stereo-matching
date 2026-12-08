"""Matching cost and discrete disparity search on a graph (rectified stereo).

Every node (a region of the mesh, see region_stereo.py) evaluates every integer disparity 0..D-1, and neighbouring
nodes are coupled by a truncated smoothness term. The resulting MRF is solved with min-sum loopy belief propagation:

    E(d) = sum_v U_v(d_v) + sum_(i,j) lam * w_ij * min(max(|d_i - d_j| - delta_ij, 0), tau)

delta_ij is a dead zone, proportional to the distance of the nodes: neighbours on a slanted plane legitimately differ
in disparity, and are not penalized for it (a plain truncated-linear term flattens slanted floors / tables).

1. region_costs: U_v(d) = matching cost (census) of region v at disparity d
2. mesh_bp: min-sum BP
3. subpixel: parabola through the belief around its minimum

1 and 2 are in mesh_search.cpp, compiled on first use.
"""

from __future__ import annotations

import ctypes
import functools
import os

import numpy as np
import torch

from utils import load_cpp

THREADS = max((os.cpu_count() or 1) // 2, 1)  # per call; region_stereo.py matches two images at the same time


@functools.cache
def _lib() -> ctypes.CDLL:
    lib = load_cpp("mesh_search")
    f32, f64, i32, u32 = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
                          for t in (np.float32, np.float64, np.int32, np.uint32))
    n, x = ctypes.c_int32, ctypes.c_float
    lib.census.argtypes = [f32, n, n, n, u32]
    lib.census.restype = None
    lib.median_cost.argtypes = [u32, u32, n, n, n, n]
    lib.median_cost.restype = x
    lib.region_costs.argtypes = [u32, u32, n, n, f64, f32, i32, n, n, n, x, x, x, n, f32]
    lib.region_costs.restype = None
    lib.belief_propagation.argtypes = [f32, i32, f32, i32, n, n, n, x, x, n, n, f32]
    lib.belief_propagation.restype = None
    return lib


def census(img: torch.Tensor) -> np.ndarray:
    """(H, W) uint32 code of every pixel of img (1, 3, H, W): which of its 24 neighbours (5 x 5) are brighter."""
    H, W = img.shape[-2:]
    r, g, b = img[0].numpy()
    codes = np.empty((H, W), np.uint32)
    _lib().census(np.ascontiguousarray(0.299 * r + 0.587 * g + 0.114 * b, np.float32), H, W, THREADS, codes)
    return codes


def median_cost(left: np.ndarray, right: np.ndarray, num_disp: int) -> float:
    """Median cost of left (x, y) vs right (x - d, y) over all pixels and disparities: the cost of a random match."""
    return _lib().median_cost(left, right, *left.shape, num_disp, THREADS)


def region_costs(ref: np.ndarray, other: np.ndarray, corners: np.ndarray, area: np.ndarray, region: np.ndarray,
                 num_disp: int, outside: float, scale: float = 2.0, ring: float = 0.25) -> np.ndarray:
    """(R, D) cost of every region: ref (x, y) vs other (x - d, y), d = 0..D-1. ref, other (H, W): census codes.

    Every triangle compares the bounding box around it, enlarged ``scale`` times: the pixels in the original box have
    weight 1, the others ``ring``. The cost of a region is the mean of its triangles, weighted by their area.
    The cost of a pixel is the Hamming distance of the codes / 24, in [0, 1], or ``outside`` if its match falls outside
    the other image (the median cost: no evidence either way).
    corners (T, 3, 2), area (T,), region (T,): of the triangles.
    """
    R = int(region.max()) + 1
    U = np.empty((R, num_disp), np.float32)
    _lib().region_costs(ref, other, *ref.shape, corners.astype(np.float64), area, region, len(region), R, num_disp,
                        scale, ring, outside, THREADS, U)
    return U


def mesh_bp(U: np.ndarray, edges: np.ndarray, weight: np.ndarray, delta: np.ndarray, tau: float, iters: int = 5,
            damping: float = 0.5) -> np.ndarray:
    """Min-sum loopy BP on the graph. Returns the belief (V, D): low = likely.

    weight: (E,) lam * w_ij. delta: (E,) integer dead zone per edge (no penalty for |d_i - d_j| <= delta).
    In every iteration, all nodes send a message to their neighbours at the same time:
    m_ij(d') = min_d h(d) + weight_ij * min(max(|d - d'| - delta_ij, 0), tau), h = belief of i without m_ji."""
    V, D = U.shape
    belief = np.empty((V, D), np.float32)
    _lib().belief_propagation(U, edges, weight.astype(np.float32), delta, V, len(edges), D, tau, damping, iters,
                              THREADS, belief)
    return belief


def subpixel(belief: np.ndarray) -> np.ndarray:
    """(V,) disparity with the lowest belief, refined with a parabola through it and its neighbours."""
    D, v, label = belief.shape[1], np.arange(len(belief)), belief.argmin(1)
    l = label.clip(1, D - 2)
    b0, b1, b2 = belief[v, l - 1], belief[v, l], belief[v, l + 1]
    den = b0 - 2 * b1 + b2
    ok = (den > 1e-9) & (label == l)
    return label + np.where(ok, 0.5 * (b0 - b2) / np.where(ok, den, 1), 0).clip(-0.5, 0.5)
