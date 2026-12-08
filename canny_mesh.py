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
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import torch
import triangle

BLUR = 1.0  # sigma (px) before the edge detection
MIN_LEN = 8


@functools.cache
def _lib() -> ctypes.CDLL:
    """canny_mesh.cpp as a shared library next to it, (re)compiled if it is missing or older than the source."""
    source = os.path.splitext(os.path.abspath(__file__))[0] + ".cpp"
    lib_path = os.path.splitext(source)[0] + (".dll" if os.name == "nt" else f".{sys.platform}.so")
    if not os.path.exists(lib_path) or os.path.getmtime(lib_path) < os.path.getmtime(source):
        cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            raise RuntimeError("canny_mesh.cpp needs a C++17 compiler: install g++ or clang++ (Windows: MinGW-w64), "
                               "or set CXX to its path")
        tmp = f"{lib_path}.{os.getpid()}.tmp"  # so that processes started together do not load a half written file
        flags = ["-static"] if os.name == "nt" else ["-fPIC"]  # Windows: no dependency on the MinGW DLLs
        res = subprocess.run([cxx, "-std=c++17", "-O3", "-shared", *flags, source, "-o", tmp],
                             capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"could not compile {source} with {cxx}:\n{res.stderr}")
        os.replace(tmp, lib_path)
    lib = ctypes.CDLL(lib_path)
    u8, i32, f64 = (np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS") for t in (np.uint8, np.int32, np.float64))
    n, x = ctypes.c_int32, ctypes.c_double
    lib.mesh_points.argtypes = [u8, n, n, x, x, n, x, f64, i32, ctypes.POINTER(n)]
    lib.mesh_points.restype = n
    lib.group_triangles.argtypes = [f64, n, i32, i32, n, i32, n, u8, n, n, x, i32]
    lib.group_triangles.restype = n
    return lib


def build_canny_mesh(img: torch.Tensor, area: float = 300.0, low: float = 50.0, high: float = 150.0,
                     simplify: float = 1.0, spacing: float = 16.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mesh over img (1, 3, H, W) in [0, 1].

    Returns (src (V, 2) float32 pixel coords (x, y), tris (T, 3) long, region (T,) long: the region of each triangle).

    area: size of a region (px); low, high: Canny thresholds; simplify: tolerance of the simplified edges (px);
    spacing: longest segment along an edge, and distance of the points where there are no edges (px).
    """
    _, _, H, W = img.shape
    rgb = cv2.convertScaleAbs(cv2.merge(list(img[0].detach().cpu().float().numpy())), alpha=255)
    edges = cv2.Canny(cv2.GaussianBlur(rgb, (0, 0), BLUR), low, high)

    size = int(2 * cv2.countNonZero(edges) + 2 * H * W / spacing ** 2 + 4 * (H + W) / spacing + 64)
    V, S, n_seg = np.empty((size, 2), np.float64), np.empty((size, 2), np.int32), ctypes.c_int32()
    n_pts = _lib().mesh_points(edges, H, W, simplify, spacing, MIN_LEN, spacing, V, S, ctypes.byref(n_seg))

    out = triangle.triangulate(dict(vertices=V[:n_pts], segments=S[:n_seg.value]), "pn")  # n: with neighbours
    V = np.ascontiguousarray(out["vertices"], np.float64)
    tris, neighbours, segments = (np.ascontiguousarray(out[k], np.int32)
                                  for k in ("triangles", "neighbors", "segments"))
    region = np.empty(len(tris), np.int32)
    _lib().group_triangles(V, len(V), tris, neighbours, len(tris), segments, len(segments), rgb, H, W, area, region)

    # drop degenerate triangles
    a, b, c = V[tris[:, 0]], V[tris[:, 1]], V[tris[:, 2]]
    keep = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) > 1e-6
    tris, region = tris[keep], np.unique(region[keep], return_inverse=True)[1].reshape(-1)
    print(f"canny mesh: {region.max() + 1} regions, {len(V)} vertices, {len(tris)} triangles")
    return (torch.from_numpy(V.astype(np.float32)), torch.from_numpy(tris.astype(np.int64)),
            torch.from_numpy(region.astype(np.int64)))
