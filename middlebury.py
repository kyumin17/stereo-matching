"""Middlebury stereo loader (2014 and 2005 / 2006).

Supported layouts:
  * MiddEval3 (e.g. MiddEval3/trainingQ/Adirondack): im0.png, im1.png, disp0GT.pfm, mask0nocc.png, calib.txt
  * 2014 full scenes (e.g. Adirondack-perfect):       im0.png, im1.png, im1E.png, im1L.png,
                                                      disp0.pfm, disp1.pfm, calib.txt
  * 2005 / 2006 multi-view scenes (e.g. scenes2005/HalfSize/Art): view0.png .. view6.png, disp1.png, disp5.png, dmin.txt
    7 equally spaced rectified views. view1 = Left, view5 = Right, and view2..4 are real photos taken in between
    (ground truth for view synthesis), see load_multiview_scene.

Conventions (rectified pair, im0 = Left, im1 = Right):
    Left (x, y)  <->  Right (x - disp0(x, y), y)
    Right (x, y) <->  Left  (x + disp1(x, y), y)
    depth Z = baseline * f / (d + doffs)    (baseline in mm, f in px)
Unknown disparities are stored as NaN.

Download (quarter resolution, ~45 MB, GT for the 15 training scenes):
    python middlebury.py download --what Q --dest data/middlebury
    python middlebury.py download --what Adirondack-perfect --dest data/middlebury   # one full 2014 scene
    python middlebury.py download --what 2005 2006 --dest data/middlebury            # 7-view scenes, half size, ~100 MB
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
MULTIVIEW_URL = "https://vision.middlebury.edu/stereo/data/scenes{}/{}Size/zip-7views/"

# 2005 / 2006 scenes: the same rig for all of them (from the dataset pages), in full-size pixels / mm
MULTIVIEW_HEIGHT, MULTIVIEW_FOCAL, MULTIVIEW_BASELINE = 1110, 3740.0, 160.0
MULTIVIEW_LEFT, MULTIVIEW_RIGHT = 1, 5  # the views with a disparity map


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
    2005 / 2006 multi-view scenes are passed on to load_multiview_scene (``right`` is ignored).
    Returns dict with
        left, right   (1, 3, H, W) float tensors in [0, 1]
        disp0         (H, W) float tensor, Left-view GT disparity (NaN = unknown)
        disp1         (H, W) or None, Right-view GT disparity
        nocc0         (H, W) bool, Left pixels with GT that are visible in the Right view
        calib         dict from calib.txt (unscaled), scale = resized width / original width
        name, left_path, right_path
    """
    if is_multiview(scene_dir):
        scene = load_multiview_scene(scene_dir, max_side)
        if scene["disp0"] is None:
            raise FileNotFoundError(f"{scene_dir}: no disp1.png (GT withheld), use load_multiview_scene")
        return scene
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


def is_multiview(scene_dir: str) -> bool:
    return os.path.exists(os.path.join(scene_dir, f"view{MULTIVIEW_LEFT}.png"))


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
    """Load one 2005 / 2006 scene. Same dict as load_scene (left = view1, right = view5), plus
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


def disparity_to_depth(disp: torch.Tensor, calib: dict, scale: float = 1.0) -> torch.Tensor:
    """Depth (mm) from a (possibly resized) disparity map: Z = baseline * f / (d + doffs)."""
    f = calib["cam0"][0, 0] * scale
    return calib["baseline"] * f / (disp + calib["doffs"] * scale)


def list_scenes(root: str) -> list[str]:
    """Scene directories (2014 / MiddEval3 or 2005 / 2006 multi-view) with GT under ``root``, sorted."""
    out = []
    for dirpath, _, files in os.walk(root):
        if "im0.png" in files and ({"disp0GT.pfm", "disp0.pfm"} & set(files)):
            out.append(dirpath)
        elif {"view1.png", "view5.png", "disp1.png", "disp5.png"} <= set(files):
            out.append(dirpath)
    return sorted(out)


def list_multiview_scenes(root: str) -> list[str]:
    """2005 / 2006 scene directories under ``root``, sorted, including the three without GT disparity."""
    return sorted(d for d, _, files in os.walk(root) if {f"view{k}.png" for k in range(7)} <= set(files))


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


def download(what: str, dest: str, size: str = "Half") -> None:
    """what: Q / H / F (MiddEval3 data + training GT at that resolution), a 2014 scene like 'Adirondack-perfect',
    or 2005 / 2006 (all 7-view scenes of that year at ``size`` = Full / Half / Third; existing ones are skipped)."""
    if what in ("2005", "2006"):
        dest = os.path.join(dest, f"scenes{what}", f"{size}Size")
        index = MULTIVIEW_URL.format(what, size)
        with _open_url(index) as r:
            names = sorted(set(re.findall(r"(\w+)-7views\.zip", r.read().decode())))
        if not names:
            raise RuntimeError(f"no scenes found at {index}")
        for n in names:
            if not os.path.exists(os.path.join(dest, n, "view6.png")):
                _download_zip(f"{index}{n}-7views.zip", dest)
    elif what in ("Q", "H", "F"):
        for part in ("data", "GT0"):
            _download_zip(MIDDEVAL3_URL.format(f"MiddEval3-{part}-{what}"), dest)
    else:
        _download_zip(SCENES2014_URL.format(what), dest)
    print(f"extracted to {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--what", nargs="+", default=["Q"],
                   help="Q / H / F (MiddEval3), a 2014 scene name, e.g. Adirondack-perfect, or 2005 / 2006 (7-view scenes)")
    d.add_argument("--size", choices=["Full", "Half", "Third"], default="Half", help="[2005 / 2006] resolution")
    d.add_argument("--dest", default="data/middlebury")
    i = sub.add_parser("info", help="print what load_scene sees for every scene under a folder")
    i.add_argument("root")
    i.add_argument("--max-side", type=int, default=None)
    args = p.parse_args()
    if args.cmd == "download":
        for what in args.what:
            download(what, args.dest, args.size)
    else:
        for s in list_scenes(args.root):
            sc = load_scene(s, args.max_side)
            d0 = sc["disp0"]
            ok = torch.isfinite(d0)
            print(f"{sc['name']:24s} {tuple(sc['left'].shape[-2:])}  scale={sc['scale']:.3f}  "
                  f"disp0 [{d0[ok].min():.1f}, {d0[ok].max():.1f}]  GT {ok.float().mean() * 100:.0f}%  "
                  f"nocc {sc['nocc0'].float().mean() * 100:.0f}%  disp1={'yes' if sc['disp1'] is not None else 'no'}  "
                  f"dyavg={sc['calib'].get('dyavg', '?')}"
                  + (f"  views={len(sc['views'])}" if "views" in sc else ""))


if __name__ == "__main__":
    main()
