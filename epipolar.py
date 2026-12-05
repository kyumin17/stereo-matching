"""Epipolar geometry: fundamental-matrix estimation and the Sampson distance.

Two views of the same rigid scene, whatever the camera poses, satisfy  x'^T F x = 0  for every
correspondence (x in Left, x' in Right) with one shared rank-2 matrix F. The Sampson distance is
the first-order approximation of the (pixel) distance of a correspondence to that constraint.
"""

from __future__ import annotations

import math

import numpy as np
import torch


def normalization_matrix(height: int, width: int) -> torch.Tensor:
    """Hartley-style normalization: centre the image and scale it to roughly [-1, 1]."""
    s = 2.0 / max(height, width)
    return torch.tensor([[s, 0, -s * (width - 1) / 2], [0, s, -s * (height - 1) / 2], [0, 0, 1]],
                        dtype=torch.float64)


def project_rank2(F: torch.Tensor) -> torch.Tensor:
    """Closest rank-2 matrix with unit Frobenius norm."""
    U, S, Vh = torch.linalg.svd(F)
    S = torch.stack([S[0], S[1], torch.zeros_like(S[2])])
    F2 = U @ torch.diag(S) @ Vh
    return F2 / F2.norm()


def sampson_distance(F: torch.Tensor, x: torch.Tensor, xp: torch.Tensor) -> torch.Tensor:
    """Sampson distance (pixels) of correspondences x (N,2) -> xp (N,2) under F (3x3, pixel coords)."""
    dt = torch.float64
    F = F.to(dt)
    xh = torch.cat([x.to(dt), torch.ones_like(x[:, :1], dtype=dt)], 1)  # (N, 3)
    xph = torch.cat([xp.to(dt), torch.ones_like(xp[:, :1], dtype=dt)], 1)
    Fx = xh @ F.T  # (N, 3)  epipolar lines in Right
    Ftxp = xph @ F  # (N, 3) epipolar lines in Left
    num = (xph * Fx).sum(1).pow(2)
    den = Fx[:, 0] ** 2 + Fx[:, 1] ** 2 + Ftxp[:, 0] ** 2 + Ftxp[:, 1] ** 2
    return torch.sqrt(num / den.clamp(min=1e-18) + 1e-12)


def huber(d: torch.Tensor, delta: float) -> torch.Tensor:
    a = d.abs()
    return torch.where(a <= delta, 0.5 * a * a, delta * (a - 0.5 * delta))


def estimate_fundamental(
    left: torch.Tensor,
    right: torch.Tensor,
    num_features: int = 2000,
    quality: float = 1e-4,
    fb_thresh: float = 1.0,
    ransac_thresh: float = 1.0,
    verbose: bool = True,
):
    """Estimate F (Left -> Right, pixel coords) from dense LK tracks + RANSAC.

    Returns (F (3,3) float64 tensor or None, info dict). None if there are too few inliers.
    ``info['degenerate']`` is True when a single homography explains (almost) all inliers, i.e. the
    scene is (close to) planar or the camera only rotated: then F is not well determined.
    """
    import cv2

    from features import _to_gray_u8, detect_features, track_lk

    _, _, H, W = left.shape
    gl, gr = _to_gray_u8(left), _to_gray_u8(right)
    min_dist = max(3.0, 0.5 * math.sqrt(H * W / num_features))
    p0 = detect_features(gl, num_features, min_dist, quality, blur=1.0)
    p1, ok = track_lk(gl, gr, p0, fb_thresh)
    p0, p1 = p0[ok], p1[ok]
    info = dict(tracked=int(len(p0)))
    if len(p0) < 8:
        if verbose:
            print(f"epipolar: only {len(p0)} tracks, F not estimated")
        return None, info

    Fm, inl = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, ransac_thresh, 0.999, 10000)
    if Fm is None or Fm.shape != (3, 3):
        if verbose:
            print("epipolar: findFundamentalMat failed")
        return None, info
    inl = inl.reshape(-1).astype(bool)
    _, hinl = cv2.findHomography(p0, p1, cv2.RANSAC, ransac_thresh)
    n_h = int(hinl.sum()) if hinl is not None else 0
    F = torch.from_numpy(Fm).double()
    F = F / F.norm()
    d = sampson_distance(F, torch.from_numpy(p0[inl]), torch.from_numpy(p1[inl]))
    info.update(inliers=int(inl.sum()), homography_inliers=n_h,
                degenerate=bool(n_h >= 0.9 * inl.sum()),
                inlier_median_px=float(d.median()), F=F.tolist())
    if verbose:
        msg = (f"epipolar: F from {info['inliers']}/{len(p0)} RANSAC inliers "
               f"(median Sampson {info['inlier_median_px']:.3f}px), homography inliers {n_h}")
        if info["degenerate"]:
            msg += "  [WARNING: near-planar scene / pure rotation, F poorly determined]"
        print(msg)
    return F, info


def save_epipolar_plot(right: torch.Tensor, F: torch.Tensor, src: torch.Tensor, dst: torch.Tensor,
                       use: torch.Tensor, path: str, max_lines: int = 60) -> None:
    """Right image with the epipolar line of each (interior) src point and its dst, coloured by Sampson error."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = right[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    H, W = arr.shape[:2]
    s, d = src.detach().cpu()[use.cpu()], dst.detach().cpu()[use.cpu()]
    if len(s) > max_lines:
        s, d = s[:: math.ceil(len(s) / max_lines)], d[:: math.ceil(len(s) / max_lines)]
    F = F.detach().cpu()
    err = sampson_distance(F, s, d).numpy()
    lines = torch.cat([s.double(), torch.ones(len(s), 1, dtype=torch.float64)], 1) @ F.double().T
    cmap = plt.get_cmap("RdYlGn_r")
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(arr)
    for (a, b, c), p, e in zip(lines.numpy(), d.numpy(), err):
        col = cmap(min(e / 3.0, 1.0))  # green = 0px, red >= 3px
        if abs(b) > abs(a):
            xs = np.array([0, W - 1]); ys = -(a * xs + c) / b
        else:
            ys = np.array([0, H - 1]); xs = -(b * ys + c) / a
        ax.plot(xs, ys, color=col, linewidth=0.5, alpha=0.7)
        ax.plot(p[0], p[1], "o", color=col, markersize=3)
    ax.set_xlim(0, W - 1)
    ax.set_ylim(H - 1, 0)
    ax.axis("off")
    fig.savefig(path)
    plt.close(fig)
