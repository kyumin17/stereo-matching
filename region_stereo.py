"""Stereo matching on a triangle mesh that can tear at depth edges.

With one disparity per mesh vertex, foreground and background would always be connected by stretched triangles. Here the
unknown is one disparity per region (a group of triangles), and the mesh is connected afterwards:

1. canny_mesh.build_canny_mesh: triangles that never cross an image edge, each with its region
2. search_regions: E(d) = sum_r U_r(d_r) + sum_(r,s) lam * w_rs * min(max(|d_r - d_s| - delta_rs, 0), tau), solved
   with belief propagation (mesh_search.py). U_r(d) = mean census cost over boxes around the triangles of
   region r (they reach into the neighbouring regions, with a small weight),
   w_rs = colour similarity * length of the common boundary
3. weld: around every mesh vertex, regions whose disparities are within ``weld`` px share the vertex (at their mean
   disparity); the others get their own copy of it, i.e. the mesh is torn there

Both images are matched, at 1 / ``shrink`` of their size and at the same time. The graph of the regions and step 3 are
in region_stereo.cpp, compiled on first use.
"""

from __future__ import annotations

import ctypes
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from canny_mesh import build_canny_mesh
from mesh_search import census, median_cost, mesh_bp, region_costs, subpixel
from utils import load_cpp


@functools.cache
def _lib() -> ctypes.CDLL:
    lib = load_cpp("region_stereo")
    f32, i32 = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in (np.float32, np.int32))
    n, x = ctypes.c_int32, ctypes.c_float
    lib.find_seams.argtypes = [i32, i32, n, n, i32]
    lib.find_seams.restype = n
    lib.region_graph.argtypes = [f32, i32, i32, n, n, i32, n, f32, n, n, f32, f32, i32, f32, f32]
    lib.region_graph.restype = n
    lib.weld.argtypes = [f32, i32, i32, n, n, i32, n, f32, x, f32, f32, i32, i32, ctypes.POINTER(n)]
    lib.weld.restype = n
    return lib


class Mesh(NamedTuple):
    """Triangle mesh over an image with a disparity per vertex: image (x, y) <-> other image (x - d, y)
    (x + d if the mesh lies on the Right image)."""

    src: torch.Tensor  # (V, 2) vertex positions; the copies of a torn vertex have the same position
    tris: torch.Tensor  # (T, 3)
    d: torch.Tensor  # (V,)
    gaps: torch.Tensor  # (G, 3) triangles across the tears: no area in src, they open up in other views


class Regions(NamedTuple):
    """The triangles of a mesh, its R regions and the graph of touching regions."""

    src: np.ndarray  # (V, 2) vertices
    tris: np.ndarray  # (T, 3)
    region: np.ndarray  # (T,) region of each triangle
    area: np.ndarray  # (T,) of the triangles
    seams: np.ndarray  # (S, 4) mesh edges between two regions, see find_seams in region_stereo.cpp
    centre: np.ndarray  # (R, 2) centre of gravity
    edges: np.ndarray  # (E, 2) touching regions
    w: np.ndarray  # (E,) colour similarity (0.1 .. 1)
    border: np.ndarray  # (E,) length of the common boundary / mean over the edges


def build_regions(img: torch.Tensor, src: np.ndarray, tris: np.ndarray, region: np.ndarray) -> Regions:
    """img (1, 3, H, W); src (V, 2) float32, tris (T, 3), region (T,) int32: from build_canny_mesh."""
    H, W = img.shape[-2:]
    T, R = len(tris), int(region.max()) + 1
    seams = np.empty((3 * T // 2 + 1, 4), np.int32)
    seams = seams[:_lib().find_seams(tris, region, T, len(src), seams)]
    S = len(seams)
    area, centre, edges = np.empty(T, np.float32), np.empty((R, 2), np.float32), np.empty((S, 2), np.int32)
    w, border = np.empty(S, np.float32), np.empty(S, np.float32)
    E = _lib().region_graph(src, tris, region, T, R, seams, S, img[0].contiguous().numpy(), H, W, area, centre, edges,
                            w, border)
    return Regions(src, tris, region, area, seams, centre, edges[:E], w[:E], border[:E])


def search_regions(ref: np.ndarray, other: np.ndarray, rg: Regions, ndisp: int, outside: float, lam: float = 0.2,
                   tau: float = 2.0, slope: float = 0.2, iters: int = 5) -> np.ndarray:
    """(R,) disparity of every region, in 0..ndisp-1. ref, other, outside: see mesh_search.region_costs.
    lam, tau, slope: as in mesh_search (delta = slope * centre distance)."""
    U = region_costs(ref, other, rg.src[rg.tris], rg.area, rg.region, ndisp, outside)
    i, j = rg.edges.T
    delta = np.rint(slope * np.linalg.norm(rg.centre[i] - rg.centre[j], axis=1)).astype(np.int32)
    return subpixel(mesh_bp(U, rg.edges, lam * rg.w * np.minimum(rg.border, 3.0), delta, tau, iters))


def weld_mesh(rg: Regions, disp: np.ndarray, weld: float) -> Mesh:
    """Join the regions into a mesh, torn where they disagree.

    disp: (R,) disparity of every region. Around a vertex the disparities of its regions are sorted and split wherever
    the gap exceeds ``weld``.
    """
    T, S, n_gaps = len(rg.tris), len(rg.seams), ctypes.c_int32()
    src, d, tris = np.empty((3 * T, 2), np.float32), np.empty(3 * T, np.float32), np.empty((T, 3), np.int32)
    gaps = np.empty((2 * S, 3), np.int32)
    G = _lib().weld(rg.src, rg.tris, rg.region, T, len(rg.src), rg.seams, S, disp.astype(np.float32), weld, src, d,
                    tris, gaps, ctypes.byref(n_gaps))
    return Mesh(*(torch.from_numpy(x) for x in (src[:G], tris, d[:G], gaps[:n_gaps.value])))


def match_mesh(img: torch.Tensor, ref: np.ndarray, other: np.ndarray, ndisp: int, outside: float, area: float,
               canny: tuple[float, float], simplify: float, weld: float) -> Mesh:
    """Mesh on ``img``, matched to another image: (x, y) <-> other (x - d, y). ref, other: census codes of both."""
    rg = build_regions(img, *build_canny_mesh(img, area, *canny, simplify))
    return weld_mesh(rg, search_regions(ref, other, rg, ndisp, outside).clip(min=0), weld)


@functools.cache
def _pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(2)


def match_stereo(left: torch.Tensor, right: torch.Tensor, ndisp: int, area: float = 300.0,
                 canny: tuple[float, float] = (50.0, 150.0), simplify: float = 1.0, weld: float = 1.0,
                 shrink: int = 2) -> tuple[Mesh, Mesh]:
    """(Left mesh, Right mesh) of two images (1, 3, H, W) in [0, 1].

    The images are matched at 1 / ``shrink`` of their size; the meshes, ndisp, area and weld refer to the original size,
    simplify to the reduced one. The Right image is matched mirrored, so that its matches are at x - d as well.
    """
    H, W = left.shape[-2:]
    if shrink > 1:
        left, right = F.avg_pool2d(left, shrink), F.avg_pool2d(right, shrink)
    h, w = left.shape[-2:]
    ndisp = -(-ndisp // shrink)
    # the mirrored codes are not those of the mirrored images, but they differ in the same bits
    codes = census(left), census(right)
    flipped = [np.ascontiguousarray(c[:, ::-1]) for c in codes]
    args = (ndisp, median_cost(*codes, ndisp), area / shrink ** 2, canny, simplify, weld / shrink)
    jobs = [_pool().submit(match_mesh, left, *codes, *args),
            _pool().submit(match_mesh, right.flip(-1), *flipped[::-1], *args)]
    mesh_l, mesh_r = (j.result() for j in jobs)
    mesh_r.src[:, 0] = w - 1 - mesh_r.src[:, 0]

    for mesh in (mesh_l, mesh_r):  # to the original size; the borders of the mesh stay on the borders of the image
        mesh.d.mul_(shrink)
        for k, (small, full) in enumerate(((w, W), (h, H))):
            x = mesh.src[:, k]
            at_start, at_end = x <= 0, x >= small - 1
            x.mul_(shrink).add_((shrink - 1) / 2)
            x[at_start] = 0
            x[at_end] = full - 1
    return mesh_l, mesh_r
