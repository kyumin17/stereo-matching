"""Triangle mesh whose edges follow the edges of an image.

Construction:
  1. Canny edges of the (slightly blurred) colour image.
  2. Trace them into chains between junctions and end points, simplify each chain (Douglas-Peucker, ``simplify`` px)
     and split segments longer than ``spacing`` px. Loose pieces shorter than MIN_LEN pixels are dropped.
  3. Further points on a hexagonal grid where there are no edges, and along the image border.
  4. Constrained Delaunay triangulation (``triangle``) with the segments as constraints: no triangle crosses an edge.
  5. Group the triangles into regions of about ``area`` px that do not cross the segments either. Image edges are
     often open, so they do not divide the image into regions by themselves.

Steps 2, 3 and 5 are in canny_mesh.cpp, which is compiled on first use (needs g++ or clang++).
"""

from __future__ import annotations

import ctypes
import functools

import cv2
import numpy as np
import triangle

from utils import load_cpp

BLUR = 1.0  # sigma (px) before the edge detection
MIN_LEN = 8


@functools.cache
def _lib() -> ctypes.CDLL:
    lib = load_cpp("canny_mesh")
    u8, i32, f64 = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in (np.uint8, np.int32, np.float64))
    n, x = ctypes.c_int32, ctypes.c_double
    lib.mesh_points.argtypes = [u8, n, n, x, x, n, x, f64, i32, ctypes.POINTER(n)]
    lib.mesh_points.restype = n
    lib.group_triangles.argtypes = [f64, n, i32, i32, n, i32, n, u8, n, n, x, i32]
    lib.group_triangles.restype = n
    return lib


def build_canny_mesh(img: np.ndarray, area: float = 300.0, low: float = 50.0, high: float = 150.0,
                     simplify: float = 1.0, spacing: float = 16.0, group: bool = True) -> tuple[np.ndarray, ...]:
    """Mesh over img (H, W, 3) uint8.

    Returns (src (V, 2) float32 pixel coords (x, y), tris (T, 3) int32, region (T,) int32: the region of each triangle,
    lines (K, 2) int32: the segments along the image edges, as pairs of vertices; one of them can be on the image
    border).

    area: size of a region (px); low, high: Canny thresholds; simplify: tolerance of the simplified edges (px);
    spacing: longest segment along an edge, and distance of the points where there are no edges (px).
    group: False = leave out step 5, every triangle is its own region.
    """
    H, W, _ = img.shape
    edges = cv2.Canny(cv2.GaussianBlur(img, (0, 0), BLUR), low, high)

    size = int(2 * cv2.countNonZero(edges) + 2 * H * W / spacing ** 2 + 4 * (H + W) / spacing + 64)
    V, S, n_seg = np.empty((size, 2), np.float64), np.empty((size, 2), np.int32), ctypes.c_int32()
    n_pts = _lib().mesh_points(edges, H, W, simplify, spacing, MIN_LEN, spacing, V, S, ctypes.byref(n_seg))

    out = triangle.triangulate(dict(vertices=V[:n_pts], segments=S[:n_seg.value]), "pn" if group else "p")  # n: with neighbours
    V = np.ascontiguousarray(out["vertices"], np.float64)
    tris, segments = (np.ascontiguousarray(out[k], np.int32) for k in ("triangles", "segments"))
    region = np.arange(len(tris), dtype=np.int32)
    if group:
        neighbours = np.ascontiguousarray(out["neighbors"], np.int32)
        _lib().group_triangles(V, len(V), tris, neighbours, len(tris), segments, len(segments), img, H, W, area, region)

    # drop degenerate triangles
    a, b, c = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    keep = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) > 1e-6
    tris = tris[keep]
    region = np.unique(region[keep], return_inverse=True)[1].reshape(-1) if group else region[:len(tris)]
    border = ((V <= 0) | (V >= (W - 1, H - 1))).any(1)  # it consists of segments, too
    lines = segments[~border[segments].all(1)]
    return V.astype(np.float32), tris, region.astype(np.int32), lines
