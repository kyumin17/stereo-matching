"""Feature-based control-point initialization.

1. Detect corner features on the Left image (Shi-Tomasi, ``cv2.goodFeaturesToTrack``).
   ``min_distance`` spreads them out so the mesh has no tiny triangles.
2. Add points evenly spaced along the image border (including the 4 corners) so the
   mesh always covers the whole image.
3. Triangulate all points with Delaunay.
4. (optional) Track each feature into the Right image with pyramidal Lucas-Kanade to get an
   initial destination. Bad tracks (failed / forward-backward inconsistent, and optionally outliers
   against their mesh neighbours) and border points take the median displacement of their good neighbours.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def _to_gray_u8(img: torch.Tensor) -> np.ndarray:
    """(1, 3, H, W) float [0, 1] -> (H, W) uint8 grayscale."""
    import cv2

    arr = (img[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)


def detect_features(
    gray: np.ndarray, num_features: int, min_distance: float, quality: float, blur: float = 1.0
) -> np.ndarray:
    """Shi-Tomasi corners with sub-pixel refinement.

    ``blur``: Gaussian pre-smoothing (sigma, px) before detection. Suppresses false corners on
    anti-aliased / jagged edges, which makes a low ``quality`` threshold usable so that weak
    corners (e.g. between two faces of similar brightness) are still found.
    """
    import cv2

    g = cv2.GaussianBlur(gray, (0, 0), blur) if blur > 0 else gray
    pts = cv2.goodFeaturesToTrack(
        g, maxCorners=num_features, qualityLevel=quality, minDistance=min_distance, blockSize=7
    )
    if pts is None:
        return np.zeros((0, 2), np.float32)
    pts = pts.astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    pts = cv2.cornerSubPix(g, pts, (5, 5), (-1, -1), crit).reshape(-1, 2)

    # refinement can pull two detections onto the same corner -> re-enforce min_distance.
    # goodFeaturesToTrack returns points sorted by strength, so the stronger one is kept.
    keep = []
    for i, p in enumerate(pts):
        if all(np.hypot(*(p - pts[j])) >= min_distance for j in keep):
            keep.append(i)
    return pts[keep]


def border_points(height: int, width: int, spacing: float) -> np.ndarray:
    """Points along the 4 image edges (corners included), roughly ``spacing`` px apart."""
    nx = max(2, int(round((width - 1) / spacing)) + 1)
    ny = max(2, int(round((height - 1) / spacing)) + 1)
    xs = np.linspace(0, width - 1, nx)
    ys = np.linspace(0, height - 1, ny)
    pts = [(x, 0) for x in xs] + [(x, height - 1) for x in xs]
    pts += [(0, y) for y in ys[1:-1]] + [(width - 1, y) for y in ys[1:-1]]
    return np.array(pts, np.float32)


def delaunay(points: np.ndarray, min_area: float = 1e-3) -> np.ndarray:
    """Delaunay triangulation (T, 3), dropping degenerate triangles."""
    from matplotlib.tri import Triangulation

    tris = Triangulation(points[:, 0], points[:, 1]).triangles.astype(np.int64)
    a, b, c = points[tris[:, 0]], points[tris[:, 1]], points[tris[:, 2]]
    area2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))
    return tris[area2 > 2 * min_area]


def _neighbours(n: int, tris: np.ndarray) -> list[set[int]]:
    nb = [set() for _ in range(n)]
    for t in tris:
        for i in range(3):
            for j in range(3):
                if i != j:
                    nb[t[i]].add(int(t[j]))
    return nb


def track_lk(gl: np.ndarray, gr: np.ndarray, pts: np.ndarray, fb_thresh: float, win: int = 21, levels: int = 4):
    """Pyramidal LK Left->Right with a forward-backward check. Returns (dst (N,2), ok (N,) bool)."""
    import cv2

    if len(pts) == 0:
        return pts.copy(), np.zeros(0, bool)
    p0 = pts.reshape(-1, 1, 2).astype(np.float32)
    lk = dict(winSize=(win, win), maxLevel=levels,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(gl, gr, p0, None, **lk)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gr, gl, p1, None, **lk)
    fb = np.linalg.norm((p0b - p0).reshape(-1, 2), axis=1)
    ok = (st1.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb < fb_thresh)
    return p1.reshape(-1, 2), ok


def build_feature_mesh(
    left: torch.Tensor,
    right: torch.Tensor,
    num_features: int = 300,
    min_distance: float | None = None,
    quality: float = 0.001,
    feature_blur: float = 1.0,
    border_spacing: float | None = None,
    track: bool = True,
    fb_thresh: float = 1.0,
    outlier_thresh: float = 0.0,
    verbose: bool = True,
):
    """Returns (src (N,2) tensor, tris (T,3) tensor, init_dst (N,2) tensor or None, info dict)."""
    try:
        import cv2  # noqa: F401
    except ImportError as e:
        raise ImportError("feature init needs OpenCV: pip install opencv-python") from e

    _, _, H, W = left.shape
    cell = math.sqrt(H * W / max(num_features, 1))
    if min_distance is None:
        min_distance = 0.5 * cell
    if border_spacing is None:
        border_spacing = 2.0 * cell

    gl = _to_gray_u8(left)
    feats = detect_features(gl, num_features, min_distance, quality, feature_blur)
    # keep features away from the border so they don't form slivers with border points
    m = 0.5 * min_distance
    keep = (feats[:, 0] > m) & (feats[:, 0] < W - 1 - m) & (feats[:, 1] > m) & (feats[:, 1] < H - 1 - m)
    feats = feats[keep]
    bpts = border_points(H, W, border_spacing)
    pts = np.concatenate([feats, bpts], 0)
    nf = len(feats)
    tris = delaunay(pts)

    info = dict(num_features=nf, num_border=len(bpts), num_triangles=len(tris),
                min_distance=float(min_distance), border_spacing=float(border_spacing))
    init_dst = None

    if track:
        gr = _to_gray_u8(right)
        dst_f, ok = track_lk(gl, gr, feats, fb_thresh)
        disp = np.zeros_like(pts)
        good = np.zeros(len(pts), bool)
        disp[:nf] = dst_f - feats
        good[:nf] = ok
        n_tracked = int(ok.sum())

        nb = _neighbours(len(pts), tris)
        # optional outlier rejection: compare each tracked feature to the median of its good neighbours.
        # Off by default: on rotating / multi-depth objects, neighbouring corners legitimately move
        # very differently and would be rejected. The forward-backward check above is usually enough.
        outliers = 0
        cand = good.copy()
        for i in (np.where(cand)[0] if outlier_thresh > 0 else []):
            ngood = [j for j in nb[i] if cand[j]]
            if len(ngood) >= 2:
                med = np.median(disp[ngood], axis=0)
                if np.linalg.norm(disp[i] - med) > outlier_thresh:
                    good[i] = False
                    outliers += 1

        # fill bad features and border points from good neighbours (iterate so the fill propagates)
        global_med = np.median(disp[good], axis=0) if good.any() else np.zeros(2, np.float32)
        filled = good.copy()
        for _ in range(len(pts)):
            todo = np.where(~filled)[0]
            if len(todo) == 0:
                break
            progressed = False
            for i in todo:
                src_nb = [j for j in nb[i] if filled[j]]
                if src_nb:
                    disp[i] = np.median(disp[src_nb], axis=0)
                    filled[i] = True
                    progressed = True
            if not progressed:
                disp[~filled] = global_med
                break

        init_dst = torch.from_numpy(pts + disp)
        info.update(tracked=n_tracked, outliers=outliers, used=int(good.sum()),
                    median_disp=[float(v) for v in global_med])

    if verbose:
        msg = (f"features: {nf} (+{len(bpts)} border), triangles: {len(tris)}, "
               f"min_distance={min_distance:.1f}px")
        if track:
            msg += (f", LK tracked {info['tracked']}/{nf}, outliers {info['outliers']}, "
                    f"median disp=({info['median_disp'][0]:.2f}, {info['median_disp'][1]:.2f})")
        print(msg)

    return torch.from_numpy(pts), torch.from_numpy(tris), init_dst, info
