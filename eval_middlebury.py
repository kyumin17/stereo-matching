"""Evaluate train.py results against Middlebury 2014 ground truth (optionally running train.py first).

Examples:
    # train + evaluate one scene (everything after -- goes to train.py)
    python eval_middlebury.py --scene data/middlebury/MiddEval3/trainingQ/Teddy --out results/mb --train \
        -- --init grid --learn-src --epochs 20

    # all training scenes, evaluate existing results only (results/mb/<scene>/result.pt)
    python eval_middlebury.py --root data/middlebury/MiddEval3/trainingQ --out results/mb

Predicted disparities (pixels at the evaluated resolution):
    left view  d0(x) = x - map(x).x    map = piecewise affine Left -> Right through the (learned) mesh
               (or result.pt's disp_left, written by train.py --cut-stretched)
    right view d1(x) = right_to_left_coords(x).x - x        (only if the scene has disp1, i.e. 2014 full scenes)
    vertical   dy(x) = map(x).y - y                          (GT is 0 for a rectified pair)
Metrics: EPE (mean |d - d_gt|), RMSE, bad-t (% of pixels with error > t px), on all GT pixels ("all")
and on pixels visible in both views ("nocc"); also the error at the interior control points.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from middlebury import list_scenes, load_scene  # noqa: E402
from piecewise_affine import _barycentric, rasterize_triangles  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


@torch.no_grad()
def left_to_right_map(src: torch.Tensor, dst: torch.Tensor, tris: torch.Tensor, H: int, W: int):
    """For every Left pixel, its position in the Right frame through the src -> dst mesh. (H, W, 2), valid (H, W)."""
    ys, xs = torch.meshgrid(torch.arange(H, dtype=src.dtype), torch.arange(W, dtype=src.dtype), indexing="ij")
    pix = torch.stack([xs, ys], -1).reshape(-1, 2)
    tri = rasterize_triangles(src, tris, H, W)
    valid = tri >= 0
    vid = tris[tri.clamp(min=0)]
    s = src[vid]
    lam, _ = _barycentric(pix, s[:, 0], s[:, 1], s[:, 2])
    fwd = (lam[..., None] * dst[vid]).sum(1)
    return fwd.reshape(H, W, 2), valid.reshape(H, W)


def error_stats(err: torch.Tensor, mask: torch.Tensor, thresholds) -> dict:
    e = err[mask].abs().double()
    if e.numel() == 0:
        return dict(n=0)
    out = dict(n=int(e.numel()), epe=e.mean().item(), rmse=e.pow(2).mean().sqrt().item(), median=e.median().item())
    for t in thresholds:
        out[f"bad{t:g}"] = (e > t).double().mean().item() * 100
    return out


def colorize(d: torch.Tensor, vmin: float, vmax: float, cmap: str = "turbo") -> np.ndarray:
    """(H, W) map -> uint8 RGB; NaN -> black."""
    a = ((d - vmin) / max(vmax - vmin, 1e-6)).clamp(0, 1).numpy()
    rgb = (plt.get_cmap(cmap)(a)[..., :3] * 255).astype(np.uint8)
    rgb[~np.isfinite(d.numpy())] = 0
    return rgb


def save_rgb(rgb: np.ndarray, path: str) -> None:
    from PIL import Image

    Image.fromarray(rgb).save(path)


def evaluate(result: dict, scene: dict, thresholds, out_dir: str | None = None, save_err: bool = True) -> dict:
    """Metrics of one scene; with ``out_dir`` also saves disp_gt / disp_pred (and disp_err if ``save_err``) images."""
    gt0 = scene["disp0"].double()
    H, W = gt0.shape
    src, dst, tris = result["src"].double(), result["dst"].double(), result["tris"]
    coords = result["right_to_left_coords"]
    if tuple(coords.shape[:2]) != (H, W):
        raise ValueError(f"result is {tuple(coords.shape[:2])} but GT is {(H, W)}: use the same --max-side")

    fwd, ok = left_to_right_map(src, dst, tris, H, W)
    xs = torch.arange(W, dtype=torch.float64)[None, :].expand(H, W)
    ys = torch.arange(H, dtype=torch.float64)[:, None].expand(H, W)
    d0 = torch.where(ok, xs - fwd[..., 0], torch.full_like(gt0, float("nan")))
    if result.get("disp_left") is not None:  # train.py --cut-stretched: per-pixel disparity at depth edges
        d0 = result["disp_left"].double()
        ok = torch.isfinite(d0)
    dy0 = fwd[..., 1] - ys

    has_gt = torch.isfinite(gt0)
    m_all = has_gt & ok
    m_nocc = scene["nocc0"] & ok
    err0 = d0 - gt0
    res = dict(
        scene=scene["name"],
        size=[W, H],
        scale=scene["scale"],
        coverage=(m_all.sum() / has_gt.sum().clamp(min=1)).item(),
        left_all=error_stats(err0, m_all, thresholds),
        left_nocc=error_stats(err0, m_nocc, thresholds),
        vertical_nocc=error_stats(dy0, m_nocc, thresholds),
    )

    # right view, dense (the map train.py renders with)
    if scene["disp1"] is not None:
        gt1 = scene["disp1"].double()
        valid1 = result["valid"].bool()
        d1 = torch.where(valid1, coords[..., 0].double() - xs, torch.full_like(gt1, float("nan")))
        res["right_all"] = error_stats(d1 - gt1, torch.isfinite(gt1) & valid1, thresholds)

    # control points (interior only: border points are not scene points)
    inner = result.get("interior")
    inner = torch.ones(len(src), dtype=torch.bool) if inner is None else inner.bool()
    p = src[inner]
    px = p[:, 0].round().long().clamp(0, W - 1)
    py = p[:, 1].round().long().clamp(0, H - 1)
    g = gt0[py, px]
    cp_err = (p[:, 0] - dst[inner, 0]) - g
    res["control_points"] = error_stats(cp_err, torch.isfinite(g), thresholds)

    if out_dir is not None:
        ok_gt = gt0[has_gt]
        lo, hi = ok_gt.min().item(), ok_gt.max().item()
        save_rgb(colorize(gt0, lo, hi), os.path.join(out_dir, "disp_gt.png"))
        save_rgb(colorize(d0, lo, hi), os.path.join(out_dir, "disp_pred.png"))
    if out_dir is not None and save_err:
        e = err0.abs().clone()
        e[~m_all] = float("nan")
        rgb = colorize(e, 0.0, max(thresholds), "magma")
        rgb[(has_gt & ~scene["nocc0"]).numpy() & m_all.numpy()] //= 2  # occluded pixels dimmed
        save_rgb(rgb, os.path.join(out_dir, "disp_err.png"))
    return res


def run_train(scene: dict, out_dir: str, max_side, train_args: list[str]) -> None:
    cmd = [sys.executable, os.path.join(HERE, "train.py"), "--left", scene["left_path"],
           "--right", scene["right_path"], "--out", out_dir]
    if max_side is not None:
        cmd += ["--max-side", str(max_side)]
    cmd += train_args
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)


def metrics_text(r: dict, result: dict) -> str:
    """Human-readable metrics of one scene (metrics.txt)."""
    keys = ["n", "epe", "rmse", "median"] + [k for k in r["left_nocc"] if k.startswith("bad")]
    lines = [f"scene      {r['scene']}", f"size       {r['size'][0]}x{r['size'][1]}  (scale {r['scale']:.3f})",
             f"coverage   {r['coverage'] * 100:.1f}%"]
    if result.get("train_time") is not None:
        lines.append(f"train time {result['train_time']:.1f} s")
    a = result.get("args", {})
    if a:
        lines.append("train args " + " ".join(f"{k}={v}" for k, v in a.items()
                                               if k not in ("left", "right", "out")))
    lines += ["", "errors in px; bad-t = % of pixels with error > t", "",
              f"{'':16s}" + "".join(f"{k:>10s}" for k in keys)]
    for name, label in [("left_nocc", "disp nocc"), ("left_all", "disp all"), ("vertical_nocc", "|dy| nocc"),
                        ("control_points", "control pts"), ("right_all", "disp right")]:
        st = r.get(name)
        if not st or not st.get("n"):
            continue
        lines.append(f"{label:16s}" + "".join(f"{st[k]:10d}" if k == "n" else f"{st[k]:10.3f}" for k in keys))
    e = result.get("epipolar_error")
    if e is not None and len(e):
        lines.append(f"\nepipolar error of control points: median {e.median().item():.3f}px  "
                     f"mean {e.mean().item():.3f}px")
    return "\n".join(lines) + "\n"


def fmt(s: dict, key: str = "epe") -> str:
    return "     -" if not s or s.get("n", 0) == 0 else f"{s[key]:6.2f}"


def main():
    argv = sys.argv[1:]
    train_args = []
    if "--" in argv:
        i = argv.index("--")
        argv, train_args = argv[:i], argv[i + 1:]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--scene", nargs="+", help="scene folder(s)")
    g.add_argument("--root", help="evaluate every scene with GT under this folder")
    p.add_argument("--out", default="results/middlebury", help="results go to <out>/<scene>/")
    p.add_argument("--right", default="im1.png", help="Right image file (im1E.png / im1L.png in 2014 full scenes)")
    p.add_argument("--max-side", type=int, default=None,
                   help="resize (must match train.py; taken from result.pt when evaluating existing results)")
    p.add_argument("--train", action="store_true", help="run train.py first (arguments after -- are passed on)")
    p.add_argument("--calib-ndisp", action="store_true",
                   help="pass the scene's disparity range (calib.txt ndisp, scaled to the evaluated size) to train.py "
                        "as --search-ndisp / --sgbm-ndisp (unless given after --)")
    p.add_argument("--save-full", action="store_true",
                   help="also save disp_err.png and metrics.json, and pass --save-full to train.py")
    p.add_argument("--thresholds", type=float, nargs="+", default=[0.5, 1.0, 2.0, 4.0], help="bad-t thresholds (px)")
    args = p.parse_args(argv)

    scenes = args.scene if args.scene else list_scenes(args.root)
    if not scenes:
        sys.exit("no scenes with ground truth found")
    all_res = []
    for sdir in scenes:
        name = os.path.basename(os.path.normpath(sdir))
        out_dir = os.path.join(args.out, name)
        rpath = os.path.join(out_dir, "result.pt")
        max_side = args.max_side
        if args.train:
            extra = ["--save-full"] if args.save_full and "--save-full" not in train_args else []
            if args.calib_ndisp:
                sc0 = load_scene(sdir, max_side, args.right)
                nd = int(np.ceil(sc0["calib"]["ndisp"] * sc0["scale"]))
                for flag in ("--search-ndisp", "--sgbm-ndisp"):
                    if flag not in train_args:
                        extra += [flag, str(nd)]
            run_train(load_scene(sdir, max_side, args.right), out_dir, max_side, train_args + extra)
        if not os.path.exists(rpath):
            print(f"[skip] {name}: no {rpath} (use --train)")
            continue
        result = torch.load(rpath, map_location="cpu", weights_only=False)
        if max_side is None:
            max_side = result.get("args", {}).get("max_side")
        scene = load_scene(sdir, max_side, args.right)
        res = evaluate(result, scene, args.thresholds, out_dir, save_err=args.save_full)
        with open(os.path.join(out_dir, "metrics.txt"), "w") as f:
            f.write(metrics_text(res, result))
        if args.save_full:
            with open(os.path.join(out_dir, "metrics.json"), "w") as f:
                json.dump(res, f, indent=2)
        all_res.append(res)

    if not all_res:
        return
    lines = []

    def out(line=""):
        print(line)
        lines.append(line.lstrip("\n"))

    bad = f"bad{args.thresholds[min(2, len(args.thresholds) - 1)]:g}"
    out(f"\n{'scene':16s} {'size':>9s}  {'EPE nocc':>8s} {bad + ' nocc':>11s} {'EPE all':>8s} "
          f"{'|dy| nocc':>9s} {'EPE ctrl':>8s} {'EPE R':>6s}  coverage")
    for r in all_res:
        out(f"{r['scene']:16s} {r['size'][0]:4d}x{r['size'][1]:<4d}  {fmt(r['left_nocc']):>8s} "
              f"{fmt(r['left_nocc'], bad):>10s}% {fmt(r['left_all']):>8s} {fmt(r['vertical_nocc']):>9s} "
              f"{fmt(r['control_points']):>8s} {fmt(r.get('right_all', {})):>6s}  {r['coverage'] * 100:5.1f}%")
    if len(all_res) > 1:
        mean = lambda k, s="epe": np.mean([r[k][s] for r in all_res if r[k].get("n")])  # noqa: E731
        out(f"{'mean':16s} {'':9s}  {mean('left_nocc'):8.2f} {mean('left_nocc', bad):10.2f}% "
              f"{mean('left_all'):8.2f} {mean('vertical_nocc'):9.2f} {mean('control_points'):8.2f}")
        if args.save_full:
            with open(os.path.join(args.out, "summary.json"), "w") as f:
                json.dump(all_res, f, indent=2)
    out("(errors in pixels at the evaluated resolution; per-scene metrics.txt in <out>/<scene>/)")
    if len(all_res) > 1:
        with open(os.path.join(args.out, "summary.txt"), "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
