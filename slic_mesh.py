"""Triangle mesh whose edges follow SLIC superpixel boundaries.

Every triangle lies inside a single superpixel, so mesh edges run along colour edges, where depth
discontinuities usually are. Neighbouring superpixels still share the vertices on their common
boundary (no tearing).

Construction:
  1. SLIC on the Left image -> label map.
  2. Boundary edges on the pixel-corner lattice ((H+1) x (W+1) nodes): lattice edges separating two
     labels, plus the image border.
  3. Trace them into chains between junctions (nodes where >= 3 boundaries meet, image corners).
     Each chain is traced once, so the two superpixels on either side share its vertices.
  4. Simplify each chain (Douglas-Peucker, ``simplify`` px) and split segments longer than
     ``max_edge`` px.
  5. Constrained Delaunay triangulation (``triangle``) with the chain segments as constraints:
     no triangle crosses a superpixel boundary.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def slic_labels(img: torch.Tensor, n_segments: int, compactness: float = 10.0) -> np.ndarray:
    """(H, W) int label map of SLIC superpixels of img (1, 3, H, W) in [0, 1]."""
    from skimage.segmentation import slic

    arr = img[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy().astype(np.float64)
    return slic(arr, n_segments=n_segments, compactness=compactness, start_label=0, enforce_connectivity=True)


def _boundary_graph(labels: np.ndarray) -> dict[int, list[int]]:
    """Adjacency of the pixel-corner lattice restricted to boundary edges. Node id = y * (W + 1) + x."""
    H, W = labels.shape
    W1 = W + 1
    adj: dict[int, list[int]] = {}

    def add(a, b):
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)

    # horizontal lattice edges (y, x) - (y, x + 1): between pixel rows y - 1 and y
    hb = np.zeros((H + 1, W), bool)
    hb[0] = hb[H] = True
    hb[1:H] = labels[:-1] != labels[1:]
    for y, x in zip(*np.nonzero(hb)):
        add(y * W1 + x, y * W1 + x + 1)
    # vertical lattice edges (y, x) - (y + 1, x): between pixel columns x - 1 and x
    vb = np.zeros((H, W + 1), bool)
    vb[:, 0] = vb[:, W] = True
    vb[:, 1:W] = labels[:, :-1] != labels[:, 1:]
    for y, x in zip(*np.nonzero(vb)):
        add(y * W1 + x, (y + 1) * W1 + x)
    return adj


def _trace_chains(adj: dict[int, list[int]], corners: set[int]) -> list[tuple[list[int], bool]]:
    """Split the boundary graph into chains between junctions. Returns [(node list, closed)]."""
    junction = {n for n, nb in adj.items() if len(nb) != 2} | (corners & adj.keys())
    visited: set[tuple[int, int]] = set()
    chains = []

    def walk(start, nxt):
        chain = [start, nxt]
        visited.add((min(start, nxt), max(start, nxt)))
        prev, cur = start, nxt
        while cur not in junction and cur != start:
            a, b = adj[cur]
            n = b if a == prev else a
            visited.add((min(cur, n), max(cur, n)))
            chain.append(n)
            prev, cur = cur, n
        return chain

    for j in junction:
        for n in adj[j]:
            if (min(j, n), max(j, n)) not in visited:
                chains.append((walk(j, n), False))
    # closed loops without any junction (an island inside one superpixel)
    for n0, nb in adj.items():
        for n in nb:
            if (min(n0, n), max(n0, n)) not in visited:
                junction.add(n0)
                c = walk(n0, n)
                chains.append((c, True))
    return chains


def _crossing_segments(V: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Indices of segments that cross / touch another segment anywhere except at a shared endpoint
    (or that have zero length / duplicate another segment)."""
    from scipy.spatial import cKDTree

    p, q = V[S[:, 0]], V[S[:, 1]]
    n = len(S)
    bad = np.zeros(n, bool)
    bad |= np.linalg.norm(q - p, axis=1) < 1e-9
    key = np.sort(S, 1)
    _, first, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
    dup = np.ones(n, bool); dup[first] = False
    bad |= dup
    # candidate pairs: segments whose midpoints are closer than the sum of their half lengths
    mid = (p + q) / 2
    half = np.linalg.norm(q - p, axis=1) / 2
    pairs = cKDTree(mid).query_pairs(2 * half.max() + 1e-6, output_type="ndarray")
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        close = np.linalg.norm(mid[i] - mid[j], axis=1) <= half[i] + half[j] + 1e-6
        i, j = i[close], j[close]
        shared = ((S[i, :, None] == S[j, None, :]).any((1, 2)))
        i, j = i[~shared], j[~shared]

        def orient(a, b, c):
            return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])

        def on_seg(a, b, c):  # c collinear with a-b and inside its box
            return ((np.minimum(a[:, 0], b[:, 0]) - 1e-9 <= c[:, 0]) & (c[:, 0] <= np.maximum(a[:, 0], b[:, 0]) + 1e-9)
                    & (np.minimum(a[:, 1], b[:, 1]) - 1e-9 <= c[:, 1]) & (c[:, 1] <= np.maximum(a[:, 1], b[:, 1]) + 1e-9))

        a, b, c, d = p[i], q[i], p[j], q[j]
        o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
        eps = 1e-9
        proper = (o1 * o2 < -eps) & (o3 * o4 < -eps)
        touch = ((np.abs(o1) <= eps) & on_seg(a, b, c)) | ((np.abs(o2) <= eps) & on_seg(a, b, d)) \
            | ((np.abs(o3) <= eps) & on_seg(c, d, a)) | ((np.abs(o4) <= eps) & on_seg(c, d, b))
        hit = proper | touch
        bad[i[hit]] = True
        bad[j[hit]] = True
    return np.nonzero(bad)[0]


def _triangle_regions(tris: np.ndarray, segments: np.ndarray, n_verts: int) -> np.ndarray:
    """(T,) int64: connected components of the triangles, where ``segments`` (constraint edges) separate neighbours."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    T = len(tris)
    edge_key = lambda e: np.sort(e, 1).astype(np.int64) @ np.array([n_verts, 1])  # noqa: E731
    key = edge_key(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]))
    t = np.tile(np.arange(T), 3)
    free = ~np.isin(key, edge_key(segments))
    key, t = key[free], t[free]
    order = np.argsort(key, kind="stable")
    key, t = key[order], t[order]
    i = np.nonzero(key[1:] == key[:-1])[0]
    adj = coo_matrix((np.ones(len(i)), (t[i], t[i + 1])), shape=(T, T))
    return connected_components(adj, directed=False)[1].astype(np.int64)


def build_slic_mesh(left: torch.Tensor, n_segments: int = 300, compactness: float = 10.0, simplify: float = 3.0,
                    max_edge: float | None = None, with_regions: bool = False):
    """SLIC-aligned triangle mesh over the Left image.

    Returns (src (N, 2) float32 tensor of pixel coords (x, y), tris (T, 3) long tensor, SLIC labels (H, W),
    info dict).
    with_regions: also return region (T,) long tensor, the region of each triangle: the mesh cut along the (simplified)
    superpixel boundaries falls apart into these pieces.
    max_edge: longest allowed boundary segment in px (default: 1.25 * typical superpixel size).
    """
    import cv2
    import triangle

    _, _, H, W = left.shape
    labels = slic_labels(left, n_segments, compactness)
    if max_edge is None:
        max_edge = 1.25 * math.sqrt(H * W / max(n_segments, 1))
    W1 = W + 1
    corners = {0, W, H * W1, H * W1 + W}
    chains = _trace_chains(_boundary_graph(labels), corners)

    # lattice (x in [0, W], y in [0, H]) -> pixel coords [0, W-1] x [0, H-1] (border points land on the border)
    sx, sy = (W - 1) / W, (H - 1) / H
    node_xy = lambda n: (n % W1 * sx, n // W1 * sy)  # noqa: E731

    prepared = []
    for nodes, closed in chains:
        if closed and len(nodes) > 1 and nodes[-1] == nodes[0]:
            nodes = nodes[:-1]
        prepared.append((nodes, closed, np.array([node_xy(n) for n in nodes], np.float32)))

    def kept_indices(nodes, closed, pts, eps):
        if eps <= 0:
            return list(range(len(nodes)))
        keep = cv2.approxPolyDP(pts.reshape(-1, 1, 2), eps, closed).reshape(-1, 2)
        idx = {int(np.argmin(np.abs(pts - k).sum(1))) for k in keep}  # approxPolyDP keeps input points
        if not closed:
            idx |= {0, len(nodes) - 1}
        elif len(idx) < 3:  # tiny island: keep a triangle of it
            idx = {0, len(nodes) // 3, 2 * len(nodes) // 3}
        return sorted(idx)

    def assemble(eps_per_chain):
        verts: list[tuple[float, float]] = []
        node_vid: dict[int, int] = {}
        segs, seg_chain = [], []

        def vid_of_node(n):
            if n not in node_vid:
                node_vid[n] = len(verts)
                verts.append(node_xy(n))
            return node_vid[n]

        for ci, ((nodes, closed, pts), eps) in enumerate(zip(prepared, eps_per_chain)):
            ids = [vid_of_node(nodes[i]) for i in kept_indices(nodes, closed, pts, eps)]
            if closed:
                ids.append(ids[0])
            for a, b in zip(ids[:-1], ids[1:]):  # split long segments
                pa, pb = np.array(verts[a]), np.array(verts[b])
                k = int(math.ceil(np.linalg.norm(pb - pa) / max_edge))
                prev = a
                for t in range(1, k):
                    verts.append(tuple(pa + (pb - pa) * t / k))
                    segs.append((prev, len(verts) - 1)); seg_chain.append(ci)
                    prev = len(verts) - 1
                segs.append((prev, b)); seg_chain.append(ci)
        return np.array(verts, np.float64), np.array(segs, np.int64), np.array(seg_chain)

    # simplified chains may cross each other (each chain is simplified on its own), and triangle can crash on
    # crossing constraints: re-simplify the offending chains with a smaller tolerance until nothing crosses
    eps = [float(simplify)] * len(prepared)
    for _ in range(8):
        V, S, SC = assemble(eps)
        bad = _crossing_segments(V, S)
        if len(bad) == 0:
            break
        for ci in set(SC[bad].tolist()):
            eps[ci] = eps[ci] / 2 if eps[ci] > 0.25 else 0.0
    else:
        raise RuntimeError("slic mesh: could not remove crossing boundary segments")
    n_reduced = sum(e < simplify for e in eps)

    out = triangle.triangulate(dict(vertices=V, segments=S.astype(np.int32)), "p")
    V2 = out["vertices"]
    tris = out["triangles"]
    if len(V2) != len(V):
        print(f"slic mesh: triangulation added {len(V2) - len(V)} vertices")
    # drop degenerate triangles
    a, b, c = V2[tris[:, 0]], V2[tris[:, 1]], V2[tris[:, 2]]
    area2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    tris = tris[area2 > 1e-6]
    info = dict(n_segments=int(labels.max() + 1), num_vertices=int(len(V2)), num_triangles=int(len(tris)),
                max_edge=float(max_edge), simplify=float(simplify), chains_less_simplified=int(n_reduced))
    print(f"slic mesh: {info['n_segments']} superpixels, {info['num_vertices']} vertices, "
          f"{info['num_triangles']} triangles")
    res = (torch.from_numpy(V2.astype(np.float32)), torch.from_numpy(tris.astype(np.int64)), labels, info)
    if with_regions:
        res += (torch.from_numpy(_triangle_regions(tris, out["segments"], len(V2))),)
    return res


def lk_init_dst(left: torch.Tensor, right: torch.Tensor, src: torch.Tensor, tris: torch.Tensor,
                fb_thresh: float = 1.0) -> torch.Tensor:
    """Initial dst by LK tracking of every vertex; failed vertices take the median of tracked neighbours."""
    from features import _neighbours, _to_gray_u8, track_lk

    pts = src.numpy().astype(np.float32)
    dst, ok = track_lk(_to_gray_u8(left), _to_gray_u8(right), pts, fb_thresh)
    disp = np.where(ok[:, None], dst - pts, np.nan)
    nb = _neighbours(len(pts), tris.numpy())
    glob = np.nanmedian(disp, 0) if ok.any() else np.zeros(2)
    for _ in range(len(pts)):
        todo = np.nonzero(np.isnan(disp[:, 0]))[0]
        if len(todo) == 0:
            break
        changed = False
        for i in todo:
            v = [disp[j] for j in nb[i] if not np.isnan(disp[j, 0])]
            if v:
                disp[i] = np.median(v, 0)
                changed = True
        if not changed:
            disp[np.isnan(disp[:, 0])] = glob
            break
    print(f"slic mesh: LK tracked {int(ok.sum())}/{len(pts)} vertices")
    return torch.from_numpy((pts + disp).astype(np.float32))
