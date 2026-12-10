"""Stereo matching on a triangle mesh that can tear at depth edges.

With one disparity per mesh vertex, foreground and background would always be connected by stretched triangles. Here the
unknown is one disparity per region (a group of triangles), and the mesh is connected afterwards:

1. canny_mesh.build_canny_mesh: triangles that never cross an image edge, each with its region
2. search_regions: E(d) = sum_r U_r(d_r) + sum_(r,s) lam * w_rs * min(max(|d_r - d_s| - delta_rs, 0), tau), solved
   with belief propagation (mesh_search.py). U_r(d) = mean census cost over boxes around the triangles of
   region r (they reach into the neighbouring regions, with a small weight),
   w_rs = colour similarity * length of the common boundary
3. correct_regions: regions that the mesh of the other image contradicts (occluded or wrong) get the disparity of the
   background next to them
4. weld: around every mesh vertex, regions whose disparities are within ``weld`` px share the vertex (at their mean
   disparity); the others get their own copy of it, i.e. the mesh is torn there

With move = "point" the unknown is one disparity per mesh vertex instead: the triangles around a vertex are stretched
together when it moves (piecewise affine). U_v(d) = mean census cost over a square around
vertex v, with larger weights close to it; the neighbours are the vertices connected by an edge. The steps 1 and 3 are
the same, with vertices in place of the regions. Instead of step 4, vertices on image edges move to the closer side if
their costs allow it (raise_contours): the object keeps its contour, and the background is stretched. Those that still
stand out from their contour are placed on a plane through their neighbours (fit_contours).
Finally the mesh is torn along the image edges with a large depth jump (tear).

With move = "split" the points on image edges are split before the matching instead of after it: every side of the edge
has its own copy (split_mesh). A point only compares the pixels of the triangles it is connected to, i.e. nothing beyond
the edge. Its neighbours are the connected points and, with the small weight ``link``, the other copies at the same place:
they stay together at edges that are just texture, and the truncated penalty lets them part at depth edges. Step 3 is the same, and step 4 joins the copies whose disparities are
within ``weld`` again (join_mesh). No disparity is extrapolated.

Both images are matched, at 1 / ``shrink`` of their size and at the same time. The graph of the regions and the steps 3
and 4 are in region_stereo.cpp, compiled on first use.
"""

from __future__ import annotations

import ctypes
import functools
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
import torch

from canny_mesh import build_canny_mesh
from mesh_tracker import MeshTracker
from mesh_search import connected_costs, median_cost, mesh_bp, reduce_census, region_costs, subpixel
from utils import load_cpp


@functools.cache
def _lib() -> ctypes.CDLL:
    lib = load_cpp("region_stereo")
    f32, i32, u8 = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in (np.float32, np.int32, np.uint8))
    n, x = ctypes.c_int32, ctypes.c_float
    lib.find_seams.argtypes = [i32, i32, n, n, i32]
    lib.find_seams.restype = n
    lib.region_graph.argtypes = [f32, i32, i32, n, n, i32, n, u8, n, n, f32, f32, i32, f32, f32]
    lib.region_graph.restype = n
    lib.point_graph.argtypes = [f32, i32, n, n, u8, n, n, i32, f32]
    lib.point_graph.restype = n
    lib.region_map.argtypes = [f32, i32, ctypes.c_void_p, n, n, n, i32, ctypes.c_void_p]
    lib.region_map.restype = None
    lib.correct_regions.argtypes = [i32, f32, n, i32, f32, n, n, i32, n, f32, n, x, x, f32, u8]
    lib.correct_regions.restype = None
    lib.raise_contours.argtypes = [u8, i32, n, f32, n, n, x, x, n, f32]
    lib.raise_contours.restype = None
    lib.fit_contours.argtypes = [f32, n, i32, n, i32, n, u8, f32, n, n, x, x, n, f32]
    lib.fit_contours.restype = None
    lib.split_points.argtypes = [i32, n, n, i32, n, i32, i32, i32, ctypes.POINTER(n)]
    lib.split_points.restype = n
    lib.join_points.argtypes = [f32, n, i32, n, i32, n, i32, n, f32, x, f32, f32, i32, i32, ctypes.POINTER(n), i32]
    lib.join_points.restype = n
    lib.tear.argtypes = [f32, n, i32, n, f32, i32, n, x, x, x, n, f32, f32, i32, i32, ctypes.POINTER(n)]
    lib.tear.restype = n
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
    # (S, 3) [points, split] the triangles at the tears as they were before: they close the tears with stretched background
    sheets: torch.Tensor = torch.empty((0, 3), dtype=torch.int32)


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


class Points(NamedTuple):
    """The vertices of a mesh and its edges."""

    src: np.ndarray  # (V, 2) vertices
    tris: np.ndarray  # (T, 3)
    edges: np.ndarray  # (E, 2)
    w: np.ndarray  # (E,) colour similarity (0.1 .. 1)
    lines: np.ndarray  # (K, 2) segments along the image edges


class Split(NamedTuple):
    """A mesh whose points on image edges have a copy for every side."""

    src: np.ndarray  # (N, 2) the copies
    tris: np.ndarray  # (T, 3)
    edges: np.ndarray  # (E, 2) connected copies
    w: np.ndarray  # (E,) colour similarity (0.1 .. 1)
    origin: np.ndarray  # (N,) the point each of them is a copy of
    whole: tuple[np.ndarray, np.ndarray]  # src (V, 2) and tris (T, 3) before
    seams: np.ndarray  # (S, 4) inner edges of the mesh before, see find_seams in region_stereo.cpp


def build_regions(img: np.ndarray, src: np.ndarray, tris: np.ndarray, region: np.ndarray) -> Regions:
    """img (H, W, 3) uint8; src (V, 2) float32, tris (T, 3), region (T,) int32: from build_canny_mesh."""
    H, W, _ = img.shape
    T, R = len(tris), int(region.max()) + 1
    seams = np.empty((3 * T // 2 + 1, 4), np.int32)
    seams = seams[:_lib().find_seams(tris, region, T, len(src), seams)]
    S = len(seams)
    area, centre, edges = np.empty(T, np.float32), np.empty((R, 2), np.float32), np.empty((S, 2), np.int32)
    w, border = np.empty(S, np.float32), np.empty(S, np.float32)
    E = _lib().region_graph(src, tris, region, T, R, seams, S, img, H, W, area, centre, edges, w, border)
    return Regions(src, tris, region, area, seams, centre, edges[:E], w[:E], border[:E])


def build_points(img: np.ndarray, src: np.ndarray, tris: np.ndarray, lines: np.ndarray) -> Points:
    """See build_regions."""
    T = len(tris)
    edges, w = np.empty((3 * T, 2), np.int32), np.empty(3 * T, np.float32)
    E = _lib().point_graph(src, tris, T, len(src), img, *img.shape[:2], edges, w)
    return Points(src, tris, edges[:E], w[:E], lines)


def split_mesh(img: np.ndarray, src: np.ndarray, tris: np.ndarray, lines: np.ndarray) -> Split:
    """See build_regions."""
    split, origin, n_seams = np.empty_like(tris), np.empty(tris.size, np.int32), ctypes.c_int32()
    seams = np.empty((3 * len(tris) // 2 + 1, 4), np.int32)
    origin = origin[:_lib().split_points(tris, len(tris), len(src), lines, len(lines), split, origin, seams,
                                         ctypes.byref(n_seams))]
    pts = build_points(img, src[origin], split, lines)
    return Split(*pts[:4], origin, (src, tris), seams[:n_seams.value])


def search_regions(ref: np.ndarray, other: np.ndarray, rg: Regions, ndisp: int, outside: float, lam: float = 0.2,
                   tau: float = 2.0, slope: float = 0.2, iters: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """((R,) disparity of every region, in 0..ndisp-1, (R, ndisp) its costs).
    ref, other, outside: see mesh_search.region_costs.
    lam, tau, slope: as in mesh_search (delta = slope * centre distance)."""
    U = region_costs(ref, other, rg.src[rg.tris], rg.area, rg.region, ndisp, outside)
    return search(U, rg.centre, rg.edges, lam * rg.w * np.minimum(rg.border, 3.0), tau, slope, iters), U


def search_points(ref: np.ndarray, other: np.ndarray, pts: Points, ndisp: int, outside: float, window: float,
                  lam: float = 0.2, tau: float = 2.0, slope: float = 0.2,
                  iters: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """((V,) disparity of every vertex, (V, ndisp) its costs). See search_regions.
    window: side of the square around a vertex (px). Pixels in the inner square of half this size have weight 1, the
    others 0.25."""
    V, r = len(pts.src), window / 4
    squares = pts.src[:, None] + np.array([[-r, -r], [r, r], [r, r]], np.float32)  # region_costs doubles their size
    U = region_costs(ref, other, squares, np.ones(V, np.float32), np.arange(V, dtype=np.int32), ndisp, outside)
    return search(U, pts.src, pts.edges, lam * pts.w, tau, slope, iters), U


def copy_pairs(origin: np.ndarray) -> np.ndarray:
    """(P, 2) all pairs of copies of the same point. origin (N,): see Split."""
    order = np.argsort(origin, kind="stable").astype(np.int32)
    point, pairs = origin[order], [np.empty((0, 2), np.int32)]
    for k in range(1, len(order)):
        same = point[k:] == point[:-k]
        if not same.any():
            break
        pairs.append(np.column_stack([order[:-k][same], order[k:][same]]))
    return np.concatenate(pairs)


def search_split(ref: np.ndarray, other: np.ndarray, sp: Split, triangle: np.ndarray, ndisp: int, outside: float,
                 window: float, link: float, lam: float = 0.2, tau: float = 2.0, slope: float = 0.2,
                 iters: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """((N,) disparity of every copy, (N, ndisp) its costs). See search_points.
    triangle (H, W): number of the triangle of each pixel.
    link: weight between the copies of a point, compared to 0.1 .. 1 between connected points (0 = independent)."""
    U = connected_costs(ref, other, sp.src, sp.origin, sp.tris, triangle, ndisp, outside, window)
    edges, w = sp.edges, sp.w
    if link > 0:
        pairs = copy_pairs(sp.origin)
        edges, w = np.concatenate([edges, pairs]), np.concatenate([w, np.full(len(pairs), link, np.float32)])
    return search(U, sp.src, edges, lam * w, tau, slope, iters), U


def search(U: np.ndarray, position: np.ndarray, edges: np.ndarray, weight: np.ndarray, tau: float, slope: float,
           iters: int) -> np.ndarray:
    """Disparity of every node of the graph. U: costs, position (N, 2): where the nodes are (px)."""
    i, j = edges.T
    delta = np.rint(slope * np.linalg.norm(position[i] - position[j], axis=1)).astype(np.int32)
    return subpixel(mesh_bp(U, edges, weight, delta, tau, iters)).clip(min=0).astype(np.float32)


def weld_mesh(rg: Regions, disp: np.ndarray, weld: float) -> Mesh:
    """Join the regions into a mesh, torn where they disagree.

    disp: (R,) disparity of every region. Around a vertex the disparities of its regions are sorted and split wherever
    the gap exceeds ``weld``.
    """
    T, S, n_gaps = len(rg.tris), len(rg.seams), ctypes.c_int32()
    src, d, tris = np.empty((3 * T, 2), np.float32), np.empty(3 * T, np.float32), np.empty((T, 3), np.int32)
    gaps = np.empty((2 * S, 3), np.int32)
    G = _lib().weld(rg.src, rg.tris, rg.region, T, len(rg.src), rg.seams, S, disp, weld, src, d,
                    tris, gaps, ctypes.byref(n_gaps))
    return Mesh(*(torch.from_numpy(x) for x in (src[:G], tris, d[:G], gaps[:n_gaps.value])))


def tear_mesh(pts: Points, disp: np.ndarray, high: float) -> Mesh:
    """Mesh of the points, torn along the image edges where the background is ``high`` px or more behind the object, or
    half as much next to such a place (0 = connected everywhere). disp: (V,) disparity of every point."""
    src, tris, _, _, lines = pts
    if high <= 0:
        return Mesh(*(torch.from_numpy(x) for x in (src, tris, disp, np.empty((0, 3), np.int32))))
    V, T, n_gaps = len(src), len(tris), ctypes.c_int32()
    out_src, d = np.empty((V + 3 * T, 2), np.float32), np.empty(V + 3 * T, np.float32)
    out_tris, gaps = np.empty((T, 3), np.int32), np.empty((3 * T + 2, 3), np.int32)
    G = _lib().tear(src, V, tris, T, disp, lines, len(lines), high, high / 2, 2.0, 2, out_src, d, out_tris, gaps,
                    ctypes.byref(n_gaps))
    return Mesh(*(torch.from_numpy(x) for x in (out_src[:G], out_tris, d[:G], gaps[:n_gaps.value],
                                              tris[(out_tris != tris).any(1)])))


def join_mesh(sp: Split, disp: np.ndarray, weld: float) -> Mesh:
    """Mesh of the copies; those of one point whose disparities are within ``weld`` are joined. disp: (N,)."""
    src, tris = sp.whole
    V, T, N, n_gaps = len(src), len(tris), len(disp), ctypes.c_int32()
    out_src, d, front = np.empty((N, 2), np.float32), np.empty(N, np.float32), np.empty(V, np.int32)
    out_tris, gaps = np.empty((T, 3), np.int32), np.empty((3 * T + 2, 3), np.int32)
    G = _lib().join_points(src, V, sp.tris, T, sp.origin, N, sp.seams, len(sp.seams), disp, weld, out_src, d, out_tris, gaps,
                           ctypes.byref(n_gaps), front)
    closed = front[tris]  # every point at the disparity of the object
    return Mesh(*(torch.from_numpy(x) for x in (out_src[:G], out_tris, d[:G], gaps[:n_gaps.value],
                                              closed[(closed != out_tris).any(1)])))


class Match(NamedTuple):
    """The regions or points of one image, matched to the other one."""

    graph: Regions | Points | Split
    disp: np.ndarray  # (R,) or (V,)
    U: np.ndarray  # (R, D) or (V, D) costs
    map: np.ndarray  # (H, W) region of each pixel, or the closest corner of its triangle


def match_image(img: np.ndarray, ref: np.ndarray, other: np.ndarray, ndisp: int, outside: float, area: float,
                canny: tuple[float, float], simplify: float, move: str, window: float,
                link: float, tracker: MeshTracker | None = None) -> Match:
    """Regions or points of ``img``, matched to another image: (x, y) <-> other (x - d, y).
    ref, other: census codes of both. tracker: takes the mesh over from the last frame instead of building it anew."""
    src, tris, region, lines = (tracker or build_canny_mesh)(img, area, *canny, simplify, group=move == "region")
    closest = np.empty(ref.shape, np.int32)
    if move == "point":
        pts = build_points(img, src, tris, lines)
        _lib().region_map(src, tris, None, len(tris), *ref.shape, closest, None)
        return Match(pts, *search_points(ref, other, pts, ndisp, outside, window), closest)
    if move == "split":
        sp = split_mesh(img, src, tris, lines)
        triangle = np.empty(ref.shape, np.int32)
        _lib().region_map(sp.src, sp.tris, None, len(tris), *ref.shape, closest, triangle.ctypes.data)
        return Match(sp, *search_split(ref, other, sp, triangle, ndisp, outside, window, link), closest)
    rg = build_regions(img, src, tris, region)
    _lib().region_map(src, tris, region.ctypes.data, len(tris), *ref.shape, closest, None)
    return Match(rg, *search_regions(ref, other, rg, ndisp, outside), closest)


def finish_mesh(a: Match, b: Match, weld: float, tear: float, check: bool, tolerance: float = 1.5,
                margin: float = 0.1) -> Mesh:
    """Mesh of ``a``, after correcting the regions or points that ``b`` (the mirrored other image) contradicts.
    tolerance, margin: see correct_regions in region_stereo.cpp."""
    disp, agrees = a.disp, np.ones(len(a.disp), np.uint8)
    if check:
        disp = np.empty_like(a.disp)
        _lib().correct_regions(a.map, a.disp, len(a.disp), b.map, b.disp, *a.map.shape, a.graph.edges,
                               len(a.graph.edges), a.U, a.U.shape[1], tolerance, margin, disp, agrees)
    if isinstance(a.graph, Points):
        disp = disp.copy()  # the other image still needs a.disp
        src, tris, edges, _, lines = a.graph
        H, W = a.map.shape
        inner = lines[((src[lines] > 0) & (src[lines] < (W - 1, H - 1))).all((1, 2))]  # without the image border
        contour = np.zeros(len(src), np.uint8)
        contour[inner] = 1
        _lib().raise_contours(contour, edges, len(edges), a.U, *a.U.shape, 1.0, 0.035, 3, disp)
        _lib().fit_contours(src, len(src), inner, len(inner), edges, len(edges), agrees, a.U, a.U.shape[1],
                            3, 2.0, 0.1, 5, disp)
        return tear_mesh(a.graph, disp, tear)
    if isinstance(a.graph, Split):
        return join_mesh(a.graph, disp, weld)
    return weld_mesh(a.graph, disp, weld)


@functools.cache
def _pool() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(2)


def match_stereo(left: np.ndarray, right: np.ndarray, ndisp: int, area: float = 300.0,
                 canny: tuple[float, float] = (50.0, 150.0), simplify: float = 1.0, weld: float = 1.0,
                 shrink: int = 3, check: bool = True, move: str = "region",
                 window: float = 32.0, tear: float = 8.0, link: float = 0.1,
                 trackers: tuple[MeshTracker, MeshTracker] | None = None) -> tuple[Mesh, Mesh]:
    """(Left mesh, Right mesh) of two images (H, W, 3) uint8.

    The images are matched at 1 / ``shrink`` of their size; the meshes, ndisp, area, weld, window and tear refer to
    the original size, simplify to the reduced one. The Right image is matched mirrored, so that its matches are at
    x - d as well.
    check: compare the two results and correct the regions or points that disagree (correct_regions).
    move: "region" = every region gets a disparity, and the mesh is torn between them where they differ by more than
          ``weld``; "point" = every vertex gets a disparity, and the mesh is torn along image edges where
          the background is ``tear`` px or more behind the object (0 = never); "split" = every side of an image edge
          gets its own disparity at the vertices, and they are joined where they differ by at most ``weld``. See above.
    window: side of the square that is compared around a vertex, for "point" and "split".
    link: how strongly the sides of an image edge are kept together, for "split" (see search_split).
    trackers: (Left, Right) for consecutive frames of a video: the meshes follow those of the last call (mesh_tracker.py).
    """
    H, W, _ = left.shape
    (left, code_l), (right, code_r) = _pool().map(reduce_census, (left, right), (shrink, shrink))
    h, w, _ = left.shape
    ndisp = -(-ndisp // shrink)
    # the mirrored codes are not those of the mirrored images, but they differ in the same bits
    codes = code_l, code_r
    flipped = [np.ascontiguousarray(c[:, ::-1]) for c in codes]
    args = (ndisp, median_cost(*codes, ndisp), area / shrink ** 2, canny, simplify, move,
            window / shrink, link)
    track_l, track_r = trackers or (None, None)
    jobs = [_pool().submit(match_image, left, *codes, *args, track_l),
            _pool().submit(match_image, np.ascontiguousarray(right[:, ::-1]), *flipped[::-1], *args, track_r)]
    a, b = (j.result() for j in jobs)
    jobs = [_pool().submit(finish_mesh, *pair, weld / shrink, tear / shrink, check) for pair in ((a, b), (b, a))]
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
