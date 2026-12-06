"""Middlebury 2005 / 2006 loader: rectified scenes with 7 equally spaced views.

Layout (e.g. scenes2005/HalfSize/Art): view0.png .. view6.png, disp1.png, disp5.png, dmin.txt
    view1 = Left, view5 = Right, and view2..4 are real photos taken in between (ground truth for view synthesis).

Conventions:
    Left (x, y)  <->  Right (x - disp0(x, y), y)
    Right (x, y) <->  Left  (x + disp1(x, y), y)
    depth Z = baseline * f / (d + doffs)    (baseline in mm, f in px)
Unknown disparities are stored as NaN.

Download (half size, ~100 MB):
    python middlebury.py download --what 2005 2006 --dest data/middlebury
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

MULTIVIEW_URL = "https://vision.middlebury.edu/stereo/data/scenes{}/{}Size/zip-7views/"

# 2005 / 2006 scenes: the same rig for all of them (from the dataset pages), in full-size pixels / mm
MULTIVIEW_HEIGHT, MULTIVIEW_FOCAL, MULTIVIEW_BASELINE = 1110, 3740.0, 160.0
MULTIVIEW_LEFT, MULTIVIEW_RIGHT = 1, 5  # the views with a disparity map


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


def multiview_calib(scene_dir: str) -> dict:
    """calib.txt-like dict of a 2005 / 2006 scene (cam0 = view1, cam1 = view5), at the stored resolution.

    The focal length, baseline and dmin (= doffs) are given by the dataset, the principal point is not: it is put
    at the image centre, half way between the two cameras, like the calib.txt of MiddEval3's ArtL (= Art).
    The scenes without GT have no dmin.txt either: doffs and cx are NaN there (no metric depth).
    """
    from PIL import Image

    with Image.open(os.path.join(scene_dir, f"view{MULTIVIEW_LEFT}.png")) as im:
        w, h = im.size
    factor = round(MULTIVIEW_HEIGHT / h)  # 1 / 2 / 3 = Full / Half / Third size
    if factor not in (1, 2, 3) or abs(h * factor - MULTIVIEW_HEIGHT) >= factor:
        raise ValueError(f"{scene_dir}: unexpected image height {h} (resized images?)")
    doffs = float("nan")
    dmin_path = os.path.join(scene_dir, "dmin.txt")
    if os.path.exists(dmin_path):
        with open(dmin_path) as f:
            doffs = float(f.read()) / factor  # dmin is in full-size pixels at every resolution
    fl, cx0, cy = MULTIVIEW_FOCAL / factor, (w - 1 - doffs) / 2, (h - 1) / 2
    return dict(
        cam0=np.array([[fl, 0, cx0], [0, fl, cy], [0, 0, 1]]),
        cam1=np.array([[fl, 0, cx0 + doffs], [0, fl, cy], [0, 0, 1]]),
        doffs=doffs, baseline=MULTIVIEW_BASELINE, width=w, height=h,
        ndisp=-(-256 // factor),  # disparities are stored in 8 bits at full-size scale
        factor=factor,
    )


def load_multiview_scene(scene_dir: str, max_side: int | None = None) -> dict:
    """Load one 2005 / 2006 scene. Returns dict with
        left, right   (1, 3, H, W) float tensors in [0, 1], view1 and view5
        disp0, disp1  (H, W) float tensors, GT disparity of Left and Right (NaN = unknown)
        nocc0         (H, W) bool, Left pixels with GT that are visible in the Right view
        calib         dict from multiview_calib (unscaled), scale = resized width / original width
        name, left_path, right_path
        views         (7, 3, H, W) float tensor in [0, 1], view0 .. view6
        view_t        (7,) position of each view on the Left -> Right baseline: -0.25, 0, 0.25, 0.5, 0.75, 1, 1.25
    Left pixel (x, y) appears at (x - t * disp0(x, y), y) in the view at t. In 3D that camera sits at
    x = t * baseline, with principal point cx = cam0.cx + t * doffs (see multiview_camera).
    disp0, disp1 and nocc0 are None for Computer, Drumsticks and Dwarves (GT withheld); their views can still
    be synthesized with the pixel relation above, but not through 3D.
    """
    from PIL import Image

    paths = [os.path.join(scene_dir, f"view{k}.png") for k in range(7)]
    views = torch.cat([load_image(p, max_side) for p in paths])
    _, _, H, W = views.shape
    calib = multiview_calib(scene_dir)

    def disp(k):
        p = os.path.join(scene_dir, f"disp{k}.png")
        if not os.path.exists(p):
            return None
        d = np.asarray(Image.open(p).convert("L"), dtype=np.float32)
        return np.where(d > 0, d / calib["factor"], np.nan).astype(np.float32)  # 0 = unknown

    d0, d1 = disp(MULTIVIEW_LEFT), disp(MULTIVIEW_RIGHT)
    d0r = d1r = noccr = None
    if d0 is not None and d1 is not None:
        d0r, d1r = _resize_disp(d0, H, W), _resize_disp(d1, H, W)
        noccr = torch.from_numpy(_resize_mask(lr_nocc_mask(d0, d1), H, W) & np.isfinite(d0r))
        d0r, d1r = torch.from_numpy(d0r), torch.from_numpy(d1r)
    k = torch.arange(7, dtype=torch.float32)
    return dict(
        name=os.path.basename(os.path.normpath(scene_dir)),
        left=views[MULTIVIEW_LEFT:MULTIVIEW_LEFT + 1],
        right=views[MULTIVIEW_RIGHT:MULTIVIEW_RIGHT + 1],
        views=views,
        view_t=(k - MULTIVIEW_LEFT) / (MULTIVIEW_RIGHT - MULTIVIEW_LEFT),
        disp0=d0r,
        disp1=d1r,
        nocc0=noccr,
        calib=calib,
        scale=W / calib["width"],
        left_path=paths[MULTIVIEW_LEFT],
        right_path=paths[MULTIVIEW_RIGHT],
    )


def multiview_camera(calib: dict, t: float) -> tuple[np.ndarray, np.ndarray]:
    """(K (3, 3), camera centre (3,) in mm) of the view at ``t`` on the baseline (0 = Left, 1 = Right), unscaled."""
    K = (1 - t) * calib["cam0"] + t * calib["cam1"]
    return K, np.array([t * calib["baseline"], 0.0, 0.0])


def list_scenes(root: str) -> list[str]:
    """Scene directories with GT disparity under ``root``, sorted."""
    need = {f"view{k}.png" for k in range(7)} | {"disp1.png", "disp5.png"}
    return sorted(d for d, _, files in os.walk(root) if need <= set(files))


# ---------------- download ----------------
def _open_url(url: str):
    return urllib.request.urlopen(  # server 403s the default urllib UA
        urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}))


def _download_zip(url: str, dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    zpath = os.path.join(dest, os.path.basename(url))
    print(f"downloading {url}")
    with _open_url(url) as r, open(zpath, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    os.remove(zpath)


def download(year: str, dest: str, size: str = "Half") -> None:
    """All 7-view scenes of ``year`` (2005 / 2006) at ``size`` = Full / Half / Third; existing ones are skipped."""
    dest = os.path.join(dest, f"scenes{year}", f"{size}Size")
    index = MULTIVIEW_URL.format(year, size)
    with _open_url(index) as r:
        names = sorted(set(re.findall(r"(\w+)-7views\.zip", r.read().decode())))
    if not names:
        raise RuntimeError(f"no scenes found at {index}")
    for n in names:
        if not os.path.exists(os.path.join(dest, n, "view6.png")):
            _download_zip(f"{index}{n}-7views.zip", dest)
    print(f"extracted to {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--what", nargs="+", choices=["2005", "2006"], default=["2005", "2006"])
    d.add_argument("--size", choices=["Full", "Half", "Third"], default="Half")
    d.add_argument("--dest", default="data/middlebury")
    i = sub.add_parser("info", help="print what load_multiview_scene sees for every scene under a folder")
    i.add_argument("root")
    i.add_argument("--max-side", type=int, default=None)
    args = p.parse_args()
    if args.cmd == "download":
        for year in args.what:
            download(year, args.dest, args.size)
    else:
        for s in list_scenes(args.root):
            sc = load_multiview_scene(s, args.max_side)
            d0 = sc["disp0"]
            ok = torch.isfinite(d0)
            print(f"{sc['name']:12s} {tuple(sc['left'].shape[-2:])}  scale={sc['scale']:.3f}  "
                  f"disp0 [{d0[ok].min():.1f}, {d0[ok].max():.1f}]  GT {ok.float().mean() * 100:.0f}%  "
                  f"nocc {sc['nocc0'].float().mean() * 100:.0f}%")


if __name__ == "__main__":
    main()
