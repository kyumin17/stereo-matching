"""Carry the mesh of canny_mesh over the frames of a video instead of building it anew for every frame.

Built anew, a few changed Canny pixels move where the chains are cut and which points Douglas-Peucker keeps, and the
whole mesh changes from frame to frame. Here the points and constraint segments of the last frame are taken over, and
only the triangles are computed again (constrained Delaunay, as in build_canny_mesh). Where nothing moved, the input of
the triangulation is the same, and so are the triangles.

Per frame:
  1. Move the points with dense optical flow (DIS), forwards and backwards; a point whose round trip misses its start
     by more than FB_MAX px is lost. Points on the image border stay where they are.
  2. Snap the points on image edges to the new Canny edges: along the normal of their segments, to the closest edge
     pixel whose gradient has the direction of that normal (not along the edge: the points would slide together).
     End points and junctions have no normal; they take the closest edge pixel within SNAP_ANY px.
     Free points (no edge) are not snapped.
  3. Drop the segments that no longer lie on an edge, split those that bend or got too long, merge the ends of those
     that got too short. Drop points that left the image, edge points that have no segment left, lost free points,
     and free points too close to a segment or to another point.
  4. Add the edges that no segment covers yet, traced like in build_canny_mesh; their ends join close points.
  5. Fill the holes with points of the hexagonal grid, and triangulate.
  6. Build the mesh anew (keyframe) on the first frame, every ``every`` frames, when more than ``max_lost`` of the
     points are lost, or when the segments cover less than ``min_coverage`` of the edges they covered at the keyframe.

All lengths are in pixels of the image the tracker gets (the reduced one in region_stereo).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree

from canny_mesh import BLUR, canny_edges, edge_points, on_border, triangulate

FB_MAX = 1.5  # forward-backward error (px) above which a point is lost
SNAP = 2.5  # how far an edge point looks for its edge along its normal (px)
SNAP_ANY = 1.5  # the same, in any direction, for end points and junctions
ANGLE = np.cos(np.radians(30))  # largest angle between the gradient of an edge pixel and the normal of a segment
OFF_EDGE = 1.5  # mean distance (px) from the edges above which a segment is dropped
BEND = 2.5  # largest distance (px) from the edges before a segment is split
SHORT = 2.0  # segments shorter than this (px) are merged into one point
COVER = 2  # an edge pixel counts as covered within this distance (px) of a segment
JOIN = 2.0  # the ends of new edges join existing points within this distance (px)
FREE_GAP = 0.4  # free points closer to a segment than this * spacing are dropped
CLOSE = 0.3  # free points closer to another point than this * spacing are dropped
HOLE = 0.8  # grid points this * spacing away from all points and segments fill a hole


@dataclass
class State:
    gray: np.ndarray  # (H, W) uint8 last frame
    V: np.ndarray  # (N, 2) float64 points
    S: np.ndarray  # (K, 2) int32 constraint segments, the image border included
    coverage: float  # of the edges by the segments, at the keyframe
    age: int  # frames since the keyframe


class MeshTracker:
    """Drop-in for build_canny_mesh on consecutive frames of one camera: ``tracker(img, area, low, high, simplify,
    spacing, group)``. ``info`` describes the last frame."""

    def __init__(self, every: int = 30, max_lost: float = 0.2, min_coverage: float = 0.8):
        self.every, self.max_lost, self.min_coverage = every, max_lost, min_coverage
        self.state: State | None = None
        self.info: dict = {}
        self.flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)

    def __call__(self, img: np.ndarray, area: float = 300.0, low: float = 50.0, high: float = 150.0,
                 simplify: float = 1.0, spacing: float = 16.0, group: bool = True) -> tuple[np.ndarray, ...]:
        self.info = {}
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        edges = canny_edges(img, low, high)
        s = self.state
        reason = ("first" if s is None else "size" if s.gray.shape != gray.shape
                  else "every" if s.age + 1 >= self.every else None)
        if reason is None:
            V, S, reason = self.track(s, gray, edges, spacing, simplify)
        if reason is not None:
            V, S = edge_points(edges, simplify, spacing)
        src, tris, region, lines, V, S = triangulate(img, V, S, area, group)
        if reason is not None:
            coverage, age = covered(edges, V, lines), 0
        else:
            coverage, age = s.coverage, s.age + 1
        self.state = State(gray, V, S, coverage, age)
        self.info.update(key=reason, points=len(V))
        return src, tris, region, lines

    def track(self, s: State, gray: np.ndarray, edges: np.ndarray, spacing: float, simplify: float):
        """Steps 1-5: (points, segments, None), or (None, None, why) if the mesh should be built anew."""
        H, W = gray.shape
        V, S = s.V.copy(), s.S
        border = on_border(V, H, W)
        inner = ~border[S].all(1)
        on_edge = np.zeros(len(V), bool)
        on_edge[S[inner]] = True
        on_edge &= ~border

        # 1. optical flow, checked backwards
        fw = self.flow.calc(s.gray, gray, None)
        bw = self.flow.calc(gray, s.gray, None)
        move = ~border
        p = V[move]
        q = p + sample(fw, p)
        err = np.linalg.norm(q + sample(bw, q) - p, axis=1)
        V[move] = q
        lost = np.zeros(len(V), bool)
        lost[move] = err > FB_MAX
        self.info = dict(lost=float(lost[move].mean()) if move.any() else 0.0, flow_err=float(np.median(err)))
        if self.info["lost"] > self.max_lost:
            return None, None, "lost"

        # 2. snap the edge points
        blur = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), BLUR)
        g = np.stack([cv2.Sobel(blur, cv2.CV_32F, 1, 0), cv2.Sobel(blur, cv2.CV_32F, 0, 1)], -1)
        g /= np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-3)
        normal, straight = vertex_normals(V, S[inner])
        snapped = np.zeros(len(V), bool)
        along = np.flatnonzero(on_edge & straight)
        found, at = search_normal(edges, g, V[along], normal[along], SNAP)
        V[along[found]], snapped[along[found]] = at[found], True
        corner = np.flatnonzero(on_edge & ~straight)
        found, at = search_near(edges, V[corner])
        V[corner[found]], snapped[corner[found]] = at[found], True
        self.info["snapped"] = float(snapped[on_edge].mean()) if on_edge.any() else 1.0

        # 3. segments
        alive = border | ((V >= 1) & (V <= (W - 2, H - 2))).all(1)
        dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
        seg = S[inner]
        a, b = V[seg[:, 0]], V[seg[:, 1]]
        t = np.linspace(0, 1, 7)[1:-1, None, None]
        off = lookup(dist, a + t * (b - a))  # (5, K)
        keep = alive[seg].all(1) & snapped[seg].any(1) & (off.mean(0) <= OFF_EDGE)
        length = np.linalg.norm(b - a, axis=1)
        split = keep & ((off.max(0) > BEND) | (length > 1.5 * spacing))
        added = np.zeros((0, 2))
        new_segs = [seg[keep & ~split]]
        if split.any():  # at the middle, snapped along the normal of the segment if there is an edge
            i = np.flatnonzero(split)
            mid = (a[i] + b[i]) / 2
            d = (b[i] - a[i]) / np.maximum(length[i, None], 1e-9)
            found, at = search_normal(edges, g, mid, np.stack([-d[:, 1], d[:, 0]], 1), SNAP)
            ok = found | (off[:, i].max(0) <= BEND)  # too long but straight: the middle is fine as it is
            mid[found] = at[found]
            m = len(V) + np.arange(ok.sum())
            added = mid[ok]
            new_segs += [np.stack([seg[i[ok], 0], m], 1), np.stack([m, seg[i[ok], 1]], 1)]
        n_old, V = len(V), np.concatenate([V, added])
        n = len(V)
        border = np.concatenate([border, np.zeros(len(added), bool)])
        alive = np.concatenate([alive, np.ones(len(added), bool)])
        lost = np.concatenate([lost, np.zeros(len(added), bool)])
        seg = np.concatenate(new_segs).astype(np.int32)

        short = np.linalg.norm(V[seg[:, 1]] - V[seg[:, 0]], axis=1) < SHORT
        rep = merge(n, seg[short], border)  # the ends of short segments become one point
        seg = unique_segments(rep[seg])

        on_edge = np.zeros(n, bool)
        on_edge[seg] = True
        on_edge &= ~border
        was_edge = np.zeros(n, bool)
        was_edge[S[inner].ravel()] = True
        was_edge[n_old:] = True
        free = ~border & ~was_edge  # edge points without segments are dropped
        keep_pt = border | on_edge | (free & alive & ~lost)

        # 4. edges that no segment covers yet
        mask = draw(seg, V, (H, W), 2 * COVER + 1)
        n_edges = max(cv2.countNonZero(edges), 1)
        self.info["coverage"] = cv2.countNonZero(edges & mask) / n_edges / max(s.coverage, 1e-9)
        if self.info["coverage"] < self.min_coverage:
            return None, None, "coverage"
        Vn, Sn = edge_points(edges & ~mask, simplify, spacing)
        Sn = Sn[~on_border(Vn, H, W)[Sn].all(1)]
        used = np.unique(Sn)
        anchors = np.flatnonzero(keep_pt & ~free)
        index = np.full(len(Vn), -1)
        if len(anchors) and len(used):
            d, k = cKDTree(V[anchors]).query(Vn[used], distance_upper_bound=JOIN)
            hit = np.isfinite(d)
            index[used[hit]] = anchors[k[hit]]
            used = used[~hit]
        index[used] = n + np.arange(len(used))
        V = np.concatenate([V, Vn[used]])
        keep_pt = np.concatenate([keep_pt, np.ones(len(used), bool)])
        free = np.concatenate([free, np.zeros(len(used), bool)])
        border = np.concatenate([border, np.zeros(len(used), bool)])
        seg = unique_segments(np.concatenate([seg, index[Sn]]))
        self.info["new"] = len(used)

        # points that ended up on the same pixel (the triangulation would leave one of them out)
        idx = np.flatnonzero(keep_pt & ~free)
        pairs = idx[np.array(sorted(cKDTree(V[idx]).query_pairs(0.5)), int).reshape(-1, 2)]
        rep = merge(len(V), pairs, border)
        keep_pt &= rep == np.arange(len(V))
        seg = unique_segments(rep[seg])

        # 5. free points: not too close to segments or to each other; fill the holes
        lines = draw(seg, V, (H, W), 1)
        gap = lookup(cv2.distanceTransform(255 - lines, cv2.DIST_L2, 3), V)
        keep_pt &= ~free | (gap >= FREE_GAP * spacing)
        idx = np.flatnonzero(keep_pt)
        for i, j in sorted(cKDTree(V[idx]).query_pairs(CLOSE * spacing)):
            i, j = idx[i], idx[j]
            if keep_pt[i] and keep_pt[j] and (free[i] or free[j]):
                keep_pt[j if free[j] else i] = False
        taken = lines.copy()
        xy = np.rint(V[keep_pt]).astype(int)
        taken[xy[:, 1].clip(0, H - 1), xy[:, 0].clip(0, W - 1)] = 255
        grid = hex_grid(H, W, spacing)
        grid = grid[lookup(cv2.distanceTransform(255 - taken, cv2.DIST_L2, 3), grid) > HOLE * spacing]
        self.info["filled"] = len(grid)

        # border segments as they were, then the inner ones; renumber the points that stay
        seg = np.concatenate([S[~inner], seg])
        keep_pt[seg.ravel()] = True  # (cannot drop a point of a segment)
        new = np.full(len(V), -1)
        new[keep_pt] = np.arange(keep_pt.sum())
        V = np.concatenate([V[keep_pt], grid])
        return V, new[seg].astype(np.int32), None


def merge(n: int, pairs: np.ndarray, border: np.ndarray) -> np.ndarray:
    """(n,) the point that each of n points becomes when the pairs are merged; a border point stays, two border points
    are not merged."""
    rep = np.arange(n)

    def root(i):
        while rep[i] != i:
            i = rep[i]
        return i

    for i, j in pairs:
        i, j = root(i), root(j)
        if i == j or (border[i] and border[j]):
            continue
        if border[j]:
            i, j = j, i
        rep[j] = i
    return np.array([root(i) for i in range(n)], dtype=np.int64)


def unique_segments(seg: np.ndarray) -> np.ndarray:
    seg = np.sort(seg.reshape(-1, 2), 1)
    return np.unique(seg[seg[:, 0] != seg[:, 1]], axis=0).astype(np.int32)


def sample(field: np.ndarray, p: np.ndarray) -> np.ndarray:
    """field (H, W, C) at the points p (N, 2), bilinear."""
    if not len(p):
        return np.zeros((0, field.shape[-1]), np.float64)
    m = p.astype(np.float32)
    return cv2.remap(field, m[None, :, 0], m[None, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def lookup(img: np.ndarray, p: np.ndarray) -> np.ndarray:
    """img (H, W) at the pixels closest to p (..., 2)."""
    H, W = img.shape
    return img[np.rint(p[..., 1]).astype(int).clip(0, H - 1), np.rint(p[..., 0]).astype(int).clip(0, W - 1)]


def vertex_normals(V: np.ndarray, seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normal (N, 2) of each point from its segments, and whether it has one: exactly two segments, not at a sharp
    corner. The sign of a normal does not matter: they are averaged as n n^T."""
    d = V[seg[:, 1]] - V[seg[:, 0]]
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    T, deg = np.zeros((len(V), 3)), np.zeros(len(V), int)
    for k in (0, 1):
        np.add.at(T, seg[:, k], np.stack([n[:, 0] ** 2, n[:, 0] * n[:, 1], n[:, 1] ** 2], 1))
        np.add.at(deg, seg[:, k], 1)
    angle = 0.5 * np.arctan2(2 * T[:, 1], T[:, 0] - T[:, 2])
    coherence = np.hypot(T[:, 0] - T[:, 2], 2 * T[:, 1]) / np.maximum(T[:, 0] + T[:, 2], 1e-9)
    return np.stack([np.cos(angle), np.sin(angle)], 1), (deg == 2) & (coherence > 0.5)


def search_normal(edges: np.ndarray, g: np.ndarray, p: np.ndarray, n: np.ndarray, reach: float):
    """The closest edge pixel to each point p (N, 2) on the line along its normal n (N, 2), within ``reach`` px, whose
    gradient g (H, W, 2, unit length) is within ANGLE of n. Returns (found (N,), position (N, 2))."""
    steps = np.arange(0.5, reach + 1e-9, 0.5)
    t = np.concatenate([[0.0], np.stack([-steps, steps], 1).ravel()])
    return _first(edges, p[:, None] + t[None, :, None] * n[:, None], g, n)


def search_near(edges: np.ndarray, p: np.ndarray):
    """The closest edge pixel to each point p (N, 2) within SNAP_ANY px."""
    r = int(SNAP_ANY)
    off = np.array([(x, y) for y in range(-r, r + 1) for x in range(-r, r + 1) if np.hypot(x, y) <= SNAP_ANY], float)
    off = off[np.argsort(np.hypot(off[:, 0], off[:, 1]), kind="stable")]
    return _first(edges, np.rint(p)[:, None] + off[None], None, None)


def _first(edges, pos, g, n):
    H, W = edges.shape
    if not len(pos):
        return np.zeros(0, bool), np.zeros((0, 2))
    xi, yi = np.rint(pos[..., 0]).astype(int), np.rint(pos[..., 1]).astype(int)
    inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
    xc, yc = xi.clip(0, W - 1), yi.clip(0, H - 1)
    ok = inside & (edges[yc, xc] > 0)
    if g is not None:
        ok &= np.abs((g[yc, xc] * n[:, None]).sum(-1)) >= ANGLE
    k = ok.argmax(1)
    r = np.arange(len(pos))
    return ok.any(1), np.stack([xi[r, k], yi[r, k]], 1).astype(np.float64)


def draw(seg: np.ndarray, V: np.ndarray, shape: tuple[int, int], thickness: int) -> np.ndarray:
    """(H, W) uint8, 255 on the segments."""
    mask = np.zeros(shape, np.uint8)
    if len(seg):
        cv2.polylines(mask, list(np.rint(V[seg]).astype(np.int32)), False, 255, thickness)
    return mask


def covered(edges: np.ndarray, V: np.ndarray, lines: np.ndarray) -> float:
    """Part of the edge pixels within COVER px of a segment."""
    mask = draw(lines, V, edges.shape, 2 * COVER + 1)
    return cv2.countNonZero(edges & mask) / max(cv2.countNonZero(edges), 1)


def hex_grid(H: int, W: int, spacing: float) -> np.ndarray:
    """The points of free_points in canny_mesh.cpp, before checking their distance to the edges."""
    h = spacing * np.sqrt(3) / 2
    pts = []
    for row, y in enumerate(np.arange(h, H - 1 - h / 2, h)):
        x = np.arange(spacing * (1.0 if row % 2 else 0.5), W - 1 - 0.3 * spacing, spacing)
        pts.append(np.stack([x, np.full_like(x, y)], 1))
    return np.concatenate(pts) if pts else np.zeros((0, 2))
