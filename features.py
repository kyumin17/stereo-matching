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
    # (same greedy rule as before, but only the few pairs closer than min_distance are visited)
    from scipy.spatial import cKDTree

    close = cKDTree(pts).query_pairs(min_distance - 1e-9, output_type="ndarray")  # pairs i < j
    alive = np.ones(len(pts), bool)
    if len(close):
        close = close[np.lexsort((close[:, 0], close[:, 1]))]  # by the weaker point j, then i
        for i, j in close:
            if alive[i]:  # j is dropped only by a stronger point that was itself kept
                alive[j] = False
    return pts[alive]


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


# ---------------- SGBM initialization ----------------
def sgbm_disparity(left: torch.Tensor, right: torch.Tensor, num_disp: int | None = None) -> np.ndarray:
    """Dense Left-view disparity (H, W) from OpenCV SGBM (3-way), holes filled.

    Left (x, y) <-> Right (x - d, y). Invalid pixels (occlusions, no texture, failed uniqueness) are
    filled per row with the smaller of the nearest valid values to the left and right: holes are
    mostly occlusions, which belong to the background (smaller disparity).
    """
    import cv2

    _, _, H, W = left.shape
    to_u8 = lambda t: (t[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)  # noqa: E731
    nd = num_disp or int(math.ceil(W / 4 / 16) * 16)
    nd = int(math.ceil(nd / 16) * 16)
    bs = 5
    sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=bs, P1=8 * 3 * bs * bs,
                                 P2=32 * 3 * bs * bs, disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=100,
                                 speckleRange=2, preFilterCap=63, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    d = sgbm.compute(to_u8(left), to_u8(right)).astype(np.float32) / 16.0
    valid = d >= 0
    d[~valid] = np.nan
    out = d.copy()
    xs = np.arange(W)
    for y in range(H):
        ok = valid[y]
        if not ok.any():
            continue
        idx = np.nonzero(ok)[0]
        # nearest valid to the left / right of every pixel
        li = np.searchsorted(idx, xs, side="right") - 1
        ri = np.searchsorted(idx, xs, side="left")
        lv = np.where(li >= 0, d[y, idx[li.clip(0)]], np.inf)
        rv = np.where(ri < len(idx), d[y, idx[ri.clip(max=len(idx) - 1)]], np.inf)
        out[y, ~ok] = np.minimum(lv, rv)[~ok]
    rows_bad = ~np.isfinite(out)
    if rows_bad.any():  # rows with no valid pixel at all
        out[rows_bad] = np.nanmedian(d) if valid.any() else 0.0
    return out, valid


def init_dst_from_disparity(src: torch.Tensor, disp: np.ndarray, valid: np.ndarray, radius: int = 4) -> torch.Tensor:
    """dst = (x - d, y) per control point, d = median of the valid disparities in a (2r+1)^2 window
    (the filled map if the window has none)."""
    H, W = disp.shape
    pts = src.detach().reshape(-1, 2).cpu().numpy()
    out = np.empty(len(pts), np.float32)
    for i, (x, y) in enumerate(pts):
        xi, yi = int(round(min(max(x, 0), W - 1))), int(round(min(max(y, 0), H - 1)))
        ys, xs = slice(max(yi - radius, 0), yi + radius + 1), slice(max(xi - radius, 0), xi + radius + 1)
        win, ok = disp[ys, xs], valid[ys, xs]
        out[i] = np.median(win[ok]) if ok.any() else np.median(win)
    dst = src.detach().reshape(-1, 2).clone().float().cpu()
    dst[:, 0] -= torch.from_numpy(out)
    return dst
