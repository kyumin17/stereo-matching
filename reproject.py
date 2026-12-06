"""Lift a stereo result to 3D and render it from another viewpoint (Middlebury calib.txt).

Every Left pixel is back-projected with its disparity, neighbouring pixels are joined into small triangles
(not across depth edges, so nothing is stretched between foreground and background), and the surface is
rendered into the new camera with a z-buffer. Pixels the Left camera never saw stay black.

Examples:
    python reproject.py results/g120_cut/ArtL --view right             # the real Right camera (+ error vs right.png)
    python reproject.py results/g120_cut/ArtL --pos 80 0 0             # camera moved 80 mm to the right
    python reproject.py results/g120_cut/ArtL --orbit 10 -5 --ply      # turn around the scene centre, save the points

World frame = Left camera: x right, y down, z forward, in mm. A camera is (K, R, C): x ~ K R (X - C).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from eval_middlebury import left_to_right_map
from middlebury import disparity_to_depth, read_calib
from piecewise_affine import _barycentric, rasterize_triangles
from utils import load_image, save_image


def scaled_intrinsics(K: np.ndarray, sx: float, sy: float) -> torch.Tensor:
    """Intrinsics after resizing the image by (sx, sy); pixel centres are at integer coordinates."""
    K = torch.tensor(K, dtype=torch.float64)
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K


def rotation(yaw: float, pitch: float, roll: float = 0.0) -> torch.Tensor:
    """World -> camera rotation (degrees): yaw > 0 looks right, pitch > 0 looks up, roll > 0 tilts clockwise."""
    y, p, r = np.deg2rad([yaw, pitch, roll])
    Ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return torch.from_numpy((Ry @ Rx @ Rz).T.copy())  # columns of Ry Rx Rz = camera axes in the world


def left_disparity(result: dict, H: int, W: int) -> torch.Tensor:
    """(H, W) Left disparity: the per-pixel one of --cut-stretched if saved, else interpolated in the mesh."""
    if result.get("disp_left") is not None:
        return result["disp_left"].double()
    fwd, ok = left_to_right_map(result["src"].double(), result["dst"].double(), result["tris"], H, W)
    d = torch.arange(W, dtype=torch.float64)[None, :] - fwd[..., 0]
    return torch.where(ok, d, torch.full_like(d, float("nan")))


def backproject(depth: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """(H, W) depth -> (H, W, 3) points in the camera frame."""
    H, W = depth.shape
    ys, xs = torch.meshgrid(torch.arange(H, dtype=depth.dtype), torch.arange(W, dtype=depth.dtype), indexing="ij")
    return torch.stack([(xs - K[0, 2]) / K[0, 0] * depth, (ys - K[1, 2]) / K[1, 1] * depth, depth], -1)


def pixel_triangles(disp: torch.Tensor, valid: torch.Tensor, max_jump: float) -> torch.Tensor:
    """(T, 3) pixel indices: two triangles per 2x2 block, dropping those that cross a depth edge
    (disparity range > max_jump px) or touch an invalid pixel."""
    H, W = disp.shape
    i = torch.arange(H * W).view(H, W)
    a, b, c, d = i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]
    tris = torch.cat([torch.stack([a, b, c], -1).view(-1, 3), torch.stack([a, c, d], -1).view(-1, 3)])
    dv = disp.flatten()[tris]
    keep = valid.flatten()[tris].all(1) & (dv.amax(1) - dv.amin(1) <= max_jump)
    return tris[keep]


@torch.no_grad()
def render_view(img: torch.Tensor, points: torch.Tensor, tris: torch.Tensor, K: torch.Tensor, R: torch.Tensor,
                C: torch.Tensor, near: float = 1.0):
    """Render the textured surface into camera (K, R, C), same image size as ``img`` (1, 3, H, W).

    points: (H, W, 3) world position of every ``img`` pixel. Returns (image, mask (1, 1, H, W), depth (H, W)).
    """
    _, _, H, W = img.shape
    cam = (points.reshape(-1, 3) - C) @ R.T
    tris = tris[(cam[:, 2][tris] > near).all(1)]
    z = torch.where(cam[:, 2] > near, cam[:, 2], torch.ones_like(cam[:, 2]))  # others are not in any triangle
    proj = cam @ K.T
    uv = proj[:, :2] / z[:, None]

    p = uv[tris]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    back = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0] <= 0  # seen from behind
    tris = tris[~back]

    # 1/z is linear on the screen, so it is the exact z-buffer value; scaled to ~1 for the rasterizer's tolerance
    inv = 1.0 / z
    scale = 1.0 / inv[tris].median() if len(tris) else 1.0
    tri = rasterize_triangles(uv, tris, H, W, depth=inv * scale * 100)
    out = torch.zeros(H * W, 3, dtype=torch.float64)  # source x, source y, depth
    hit = (tri >= 0).nonzero().flatten()
    vid = tris[tri[hit]]
    q = uv[vid]
    pix = torch.stack([hit % W, hit // W], -1).to(uv.dtype)
    lam, _ = _barycentric(pix, q[:, 0], q[:, 1], q[:, 2])
    w = lam * inv[vid]  # perspective-correct weights
    iz = w.sum(1)
    w = w / iz[:, None]
    out[hit, 0] = (w * (vid % W)).sum(1)
    out[hit, 1] = (w * (vid // W)).sum(1)
    out[hit, 2] = 1.0 / iz

    grid = torch.stack([out[:, 0] / (W - 1) * 2 - 1, out[:, 1] / (H - 1) * 2 - 1], -1).view(1, H, W, 2)
    mask = (tri >= 0).view(1, 1, H, W).to(img.dtype)
    warped = F.grid_sample(img, grid.to(img.dtype), mode="bilinear", padding_mode="border", align_corners=True)
    depth = torch.where(tri >= 0, out[:, 2], torch.full_like(out[:, 2], float("nan"))).view(H, W)
    return warped * mask, mask, depth


def save_ply(points: torch.Tensor, colors: torch.Tensor, path: str) -> None:
    """Coloured point cloud, points (N, 3) and colors (N, 3) in [0, 1]."""
    v = np.empty(len(points), dtype=[("p", "<f4", 3), ("c", "u1", 3)])
    v["p"] = points.numpy()
    v["c"] = (colors.clamp(0, 1) * 255).round().byte().numpy()
    with open(path, "wb") as f:
        f.write((f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n").encode())
        f.write(v.tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("result_dir", help="train.py output folder (result.pt, left.png)")
    p.add_argument("--calib", default=None, help="calib.txt (default: next to the Left image used by train.py)")
    p.add_argument("--view", choices=["left", "right"], default="left",
                   help="camera to start from; --pos / --rot / --orbit are applied on top of it")
    p.add_argument("--pos", type=float, nargs=3, default=[0, 0, 0], metavar=("X", "Y", "Z"),
                   help="camera translation in mm (x right, y down, z forward)")
    p.add_argument("--rot", type=float, nargs=3, default=[0, 0, 0], metavar=("YAW", "PITCH", "ROLL"),
                   help="camera rotation in place, degrees (yaw > 0 looks right, pitch > 0 looks up)")
    p.add_argument("--orbit", type=float, nargs=2, default=None, metavar=("YAW", "PITCH"),
                   help="turn the camera around the scene centre (median depth on the Left optical axis), degrees; "
                        "replaces --rot")
    p.add_argument("--max-jump", type=float, default=1.0,
                   help="neighbouring pixels whose disparities differ by more than this (px) are not connected")
    p.add_argument("--ply", action="store_true", help="also save the coloured point cloud (points.ply)")
    p.add_argument("--out", default=None, help="output image (default: <result_dir>/reproject.png)")
    args = p.parse_args()

    result = torch.load(os.path.join(args.result_dir, "result.pt"), map_location="cpu", weights_only=False)
    left = load_image(os.path.join(args.result_dir, "left.png"))
    _, _, H, W = left.shape
    calib_path = args.calib or os.path.join(os.path.dirname(result["args"]["left"].replace("\\", "/")), "calib.txt")
    if not os.path.exists(calib_path):
        p.error(f"{calib_path} not found, give --calib")
    calib = read_calib(calib_path)
    sx, sy = W / calib["width"], H / calib["height"]
    K0, K1 = scaled_intrinsics(calib["cam0"], sx, sy), scaled_intrinsics(calib["cam1"], sx, sy)

    disp = left_disparity(result, H, W)
    depth = disparity_to_depth(disp, calib, sx)
    valid = torch.isfinite(depth) & (depth > 0)
    points = backproject(depth, K0)
    tris = pixel_triangles(disp, valid, args.max_jump)

    K = K1 if args.view == "right" else K0
    C = torch.tensor([float(calib["baseline"]) if args.view == "right" else 0.0, 0.0, 0.0], dtype=torch.float64)
    C = C + torch.tensor(args.pos, dtype=torch.float64)
    R = rotation(*args.rot)
    if args.orbit is not None:
        centre = torch.tensor([0.0, 0.0, depth[valid].median().item()], dtype=torch.float64)
        R = rotation(*args.orbit)
        C = centre + R.T @ (C - centre)

    image, mask, _ = render_view(left, points, tris, K, R, C)
    out = args.out or os.path.join(args.result_dir, "reproject.png")
    save_image(image, out)
    z = depth[valid]
    print(f"depth {z.min():.0f} .. {z.max():.0f} mm (median {z.median():.0f}), camera at "
          f"({C[0]:.1f}, {C[1]:.1f}, {C[2]:.1f}) mm, {mask.mean() * 100:.1f}% of the view covered -> {out}")
    if args.view == "right" and args.orbit is None and not any(args.pos) and not any(args.rot):
        right = load_image(os.path.join(args.result_dir, "right.png"))
        err = ((image - right).abs().mean(1, keepdim=True) * mask).sum() / mask.sum()
        print(f"mean |reprojected - right| on covered pixels: {err:.4f}")
    if args.ply:
        ply = os.path.join(args.result_dir, "points.ply")
        save_ply(points[valid], left[0].permute(1, 2, 0)[valid], ply)
        print(f"{int(valid.sum())} points -> {ply}")


if __name__ == "__main__":
    main()
