"""Middlebury 2014 stereo loader.

Supports both layouts:
  * MiddEval3 (e.g. MiddEval3/trainingQ/Adirondack): im0.png, im1.png, disp0GT.pfm, mask0nocc.png, calib.txt
  * 2014 full scenes (e.g. Adirondack-perfect):       im0.png, im1.png, im1E.png, im1L.png,
                                                      disp0.pfm, disp1.pfm, calib.txt

Conventions (rectified pair, im0 = Left, im1 = Right):
    Left (x, y)  <->  Right (x - disp0(x, y), y)
    Right (x, y) <->  Left  (x + disp1(x, y), y)
    depth Z = baseline * f / (d + doffs)    (baseline in mm, f in px)
Unknown disparities are stored as NaN.

Download (quarter resolution, ~45 MB, GT for the 15 training scenes):
    python middlebury.py download --what Q --dest data/middlebury
    python middlebury.py download --what Adirondack-perfect --dest data/middlebury   # one full 2014 scene
"""

from __future__ import annotations

import argparse
import os
import re
import urllib.request
import zipfile

import numpy as np
import torch

from utils import load_image

MIDDEVAL3_URL = "https://vision.middlebury.edu/stereo/submit3/zip/{}.zip"
SCENES2014_URL = "https://vision.middlebury.edu/stereo/data/scenes2014/zip/{}.zip"


# ---------------- file formats ----------------
def read_pfm(path: str) -> np.ndarray:
    """Read a PFM file as float32 (H, W) or (H, W, 3), top row first. Middlebury stores unknown as inf."""
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").strip()
        if header not in ("Pf", "PF"):
            raise ValueError(f"{path}: not a PFM file (header {header!r})")
        dims = f.readline().decode("ascii")
        while dims.startswith("#"):
            dims = f.readline().decode("ascii")
        w, h = map(int, dims.split())
        scale = float(f.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, dtype=endian + "f4")
    shape = (h, w, 3) if header == "PF" else (h, w)
    return np.flipud(data.reshape(shape)).astype(np.float32)  # PFM rows go bottom -> top


def read_calib(path: str) -> dict:
    """Parse calib.txt: cam0/cam1 as 3x3 arrays, the other entries as numbers."""
    calib = {}
    with open(path) as f:
        for line in f:
            if "=" not in line:
                continue
            k, v = (s.strip() for s in line.split("=", 1))
            if v.startswith("["):
                rows = [list(map(float, r.split())) for r in v.strip("[]").split(";")]
                calib[k] = np.array(rows, dtype=np.float64)
            else:
                calib[k] = float(v) if re.search(r"[.eE]", v) else int(v)
    return calib


# ---------------- loading ----------------
def _resize_disp(disp: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Nearest-neighbour resample of a disparity map (no mixing across depth edges / unknowns), values scaled by the x factor."""
    h, w = disp.shape
    if (h, w) == (out_h, out_w):
        return disp
    sx, sy = out_w / w, out_h / h
    xs = np.clip(np.round((np.arange(out_w) + 0.5) / sx - 0.5).astype(int), 0, w - 1)
    ys = np.clip(np.round((np.arange(out_h) + 0.5) / sy - 0.5).astype(int), 0, h - 1)
    return disp[ys[:, None], xs[None, :]] * sx


def _resize_mask(mask: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    h, w = mask.shape
    xs = np.clip(np.round((np.arange(out_w) + 0.5) * w / out_w - 0.5).astype(int), 0, w - 1)
    ys = np.clip(np.round((np.arange(out_h) + 0.5) * h / out_h - 0.5).astype(int), 0, h - 1)
    return mask[ys[:, None], xs[None, :]]


def lr_nocc_mask(disp0: np.ndarray, disp1: np.ndarray, thresh: float = 1.0) -> np.ndarray:
    """Left pixels that are visible in the Right view, from a left-right consistency check of the GT."""
    h, w = disp0.shape
    xs = np.arange(w)[None, :] - np.nan_to_num(disp0, nan=1e9)
    xr = np.round(xs).astype(np.int64)
    inside = (xr >= 0) & (xr < w)
    d1 = disp1[np.arange(h)[:, None], np.clip(xr, 0, w - 1)]
    return inside & np.isfinite(disp0) & (np.abs(np.nan_to_num(d1, nan=1e9) - disp0) <= thresh)


def load_scene(scene_dir: str, max_side: int | None = None, right: str = "im1.png") -> dict:
    """Load one Middlebury scene, resized exactly like train.py (``utils.load_image``).

    right: Right image file, e.g. "im1E.png" (different exposure) or "im1L.png" (different lighting)
           in the 2014 full scenes.
    Returns dict with
        left, right   (1, 3, H, W) float tensors in [0, 1]
        disp0         (H, W) float tensor, Left-view GT disparity (NaN = unknown)
        disp1         (H, W) or None, Right-view GT disparity
        nocc0         (H, W) bool, Left pixels with GT that are visible in the Right view
        calib         dict from calib.txt (unscaled), scale = resized width / original width
        name, left_path, right_path
    """
    left_path = os.path.join(scene_dir, "im0.png")
    right_path = os.path.join(scene_dir, right)
    left = load_image(left_path, max_side)
    right_img = load_image(right_path, max_side)
    _, _, H, W = left.shape

    def disp(names):
        for n in names:
            p = os.path.join(scene_dir, n)
            if os.path.exists(p):
                d = read_pfm(p)
                d[~np.isfinite(d)] = np.nan
                return d
        return None

    d0 = disp(["disp0GT.pfm", "disp0.pfm"])
    if d0 is None:
        raise FileNotFoundError(f"{scene_dir}: no disp0GT.pfm / disp0.pfm (test scenes have no GT)")
    d1 = disp(["disp1GT.pfm", "disp1.pfm"])
    h0, w0 = d0.shape

    mask_path = os.path.join(scene_dir, "mask0nocc.png")
    if os.path.exists(mask_path):
        from PIL import Image

        nocc = np.asarray(Image.open(mask_path)) == 255  # 255 visible, 128 occluded, 0 no GT
    elif d1 is not None:
        nocc = lr_nocc_mask(d0, d1)
    else:
        nocc = np.isfinite(d0)

    d0r = _resize_disp(d0, H, W)
    d1r = None if d1 is None else _resize_disp(d1, H, W)
    noccr = _resize_mask(nocc, H, W) & np.isfinite(d0r)
    return dict(
        name=os.path.basename(os.path.normpath(scene_dir)),
        left=left,
        right=right_img,
        disp0=torch.from_numpy(np.ascontiguousarray(d0r)),
        disp1=None if d1r is None else torch.from_numpy(np.ascontiguousarray(d1r)),
        nocc0=torch.from_numpy(np.ascontiguousarray(noccr)),
        calib=read_calib(os.path.join(scene_dir, "calib.txt")),
        scale=W / w0,
        left_path=left_path,
        right_path=right_path,
    )


def disparity_to_depth(disp: torch.Tensor, calib: dict, scale: float = 1.0) -> torch.Tensor:
    """Depth (mm) from a (possibly resized) disparity map: Z = baseline * f / (d + doffs)."""
    f = calib["cam0"][0, 0] * scale
    return calib["baseline"] * f / (disp + calib["doffs"] * scale)


def list_scenes(root: str) -> list[str]:
    """Scene directories (containing im0.png and a disp0 GT) under ``root``, sorted."""
    out = []
    for dirpath, _, files in os.walk(root):
        if "im0.png" in files and ({"disp0GT.pfm", "disp0.pfm"} & set(files)):
            out.append(dirpath)
    return sorted(out)


# ---------------- download ----------------
def download(what: str, dest: str) -> None:
    """what: Q / H / F (MiddEval3 data + training GT at that resolution) or a 2014 scene like 'Adirondack-perfect'."""
    os.makedirs(dest, exist_ok=True)
    if what in ("Q", "H", "F"):
        urls = [MIDDEVAL3_URL.format(f"MiddEval3-data-{what}"), MIDDEVAL3_URL.format(f"MiddEval3-GT0-{what}")]
    else:
        urls = [SCENES2014_URL.format(what)]
    for url in urls:
        zpath = os.path.join(dest, os.path.basename(url))
        print(f"downloading {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})  # server 403s the default urllib UA
        with urllib.request.urlopen(req) as r, open(zpath, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(dest)
        os.remove(zpath)
    print(f"extracted to {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--what", default="Q", help="Q / H / F (MiddEval3) or a 2014 scene name, e.g. Adirondack-perfect")
    d.add_argument("--dest", default="data/middlebury")
    i = sub.add_parser("info", help="print what load_scene sees for every scene under a folder")
    i.add_argument("root")
    i.add_argument("--max-side", type=int, default=None)
    args = p.parse_args()
    if args.cmd == "download":
        download(args.what, args.dest)
    else:
        for s in list_scenes(args.root):
            sc = load_scene(s, args.max_side)
            d0 = sc["disp0"]
            ok = torch.isfinite(d0)
            print(f"{sc['name']:24s} {tuple(sc['left'].shape[-2:])}  scale={sc['scale']:.3f}  "
                  f"disp0 [{d0[ok].min():.1f}, {d0[ok].max():.1f}]  GT {ok.float().mean() * 100:.0f}%  "
                  f"nocc {sc['nocc0'].float().mean() * 100:.0f}%  disp1={'yes' if sc['disp1'] is not None else 'no'}  "
                  f"dyavg={sc['calib'].get('dyavg', '?')}")


if __name__ == "__main__":
    main()
