"""Synthesize other views of a stereo pair with the triangle mesh, and compare them with the ground-truth images.

Datasets (recognized by their folder layout):
  * Middlebury 2005 / 2006: view1 = Left, view5 = Right, view2..4 = real photos on the line in between
  * NeuralPassthrough synthetic: two headset cameras, targets = the two eyes, 93 mm behind them

Examples:
    python eval_views.py --scene data/middlebury/scenes2005/HalfSize/Art --out results/views
    python eval_views.py --root data/middlebury/scenes2005/HalfSize --out results/views --views 3
    python eval_views.py --scene data/neural_passthrough/synthetic/dancestudio/seed000 --out results/npt --fill near

1. Match Left -> Right on a mesh, and Right -> Left on a second mesh laid over the Right image (it sees the background
   hidden from the Left camera).
   The mesh edges follow the image edges; every region (group of triangles) has one disparity, and the meshes are torn
   at depth edges (region_stereo.py).
2. Lift the vertices of each mesh to 3D and project them into the target camera.
3. Every triangle keeps its 3 vertices and brings its piece of the image along, affinely deformed by where they land.
   Flipped triangles are dropped; overlaps are resolved by a z-buffer.
4. The input camera closer to the target is the main source (Left if equally far). Pixels it does not cover are taken
   from the other one; what neither covers stays black.
5. --fill (optional): the remaining holes are covered with triangles that bridge the tears of the main mesh. Their depth
   is a slanted sheet between foreground and background, so the content can be misplaced.
Steps 2-5 run on the GPU with OpenGL (gl_render.py).

Saved per scene and target view (view3, eye000, ...): <view>.png (result), <view>_gt.png, <view>_absdiff.png (x4) and
<view>_source.png (gray = Left, orange = Right, blue = --fill, black = none); metrics.json per scene, summary.txt for the whole run.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from gl_render import FILL, LEFT, NONE, RIGHT, MeshRenderer, wait
from middlebury import list_scenes, load_multiview_scene, multiview_camera
from neural_passthrough import is_sequence, list_sequences, load_frame
from mesh_tracker import MeshTracker
from region_stereo import match_stereo
from utils import gaussian_blur, save_image, to_bytes


NAME_W = 30  # width of the scene column


# ---------------- rendering ----------------
def scaled_intrinsics(K: np.ndarray, sx: float, sy: float) -> torch.Tensor:
    """Intrinsics after resizing the image by (sx, sy); pixel centres are at integer coordinates."""
    K = torch.tensor(K, dtype=torch.float64)
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K


def scene_cameras(scene: dict, target: dict) -> list:
    """[(K, centre)] of Left, Right and the target camera, at the resolution of the loaded images."""
    calib = scene["calib"]
    sx, sy = scene["scale"], scene["left"].shape[-2] / calib["height"]
    cams = [multiview_camera(calib, 0.0), multiview_camera(calib, 1.0), (target["K"], target["centre"])]
    return [(scaled_intrinsics(K, sx, sy), torch.as_tensor(c, dtype=torch.float64)) for K, c in cams]


def make_renderer(scene: dict, images: tuple, meshes: tuple, cut: float = 2.0) -> MeshRenderer:
    """The images ((H, W, 3) uint8) and meshes of a scene on the GPU, for ``draw_view`` and ``synthesize``.
    cut: see MeshRenderer."""
    cams = scene_cameras(scene, scene["targets"][0])[:2]
    return MeshRenderer(images, meshes, cams, scene["calib"]["baseline"],
                        scene["calib"]["doffs"] * scene["scale"], cut)


def draw_view(renderer: MeshRenderer, scene: dict, target: dict, fill: str = "none", wire: bool = False) -> None:
    """Draw the view of ``target`` = dict(K (3, 3) at the original resolution, centre (3,) in mm, Left camera frame). The
    cameras are parallel (no rotation), the centre can be anywhere, not only on the baseline.

    fill: what to do with the pixels that neither mesh covers: "none" = black; "right" = the gap triangles of the
          main mesh with their texture from Right (from Left where they leave the Right image); "near" = the same,
          but starting with the image whose camera is closer to the target.
    wire: also draw the edges of the visible triangles (source WIRE_LEFT / WIRE_RIGHT in renderer.read).
    """
    (_, c_l), (_, c_r), (K, c) = scene_cameras(scene, target)
    dist_l, dist_r = (c - c_l).norm(), (c - c_r).norm()
    fill_images = {"none": [], "right": [1, 0], "near": [0, 1] if dist_l < dist_r else [1, 0]}[fill]
    renderer.draw(K, c, int(dist_r < dist_l), fill_images)
    if wire:  # the edges of the triangles, see MeshRenderer.draw_wire
        renderer.draw_wire(K, c, int(dist_r < dist_l))


def synthesize(renderer: MeshRenderer, scene: dict, target: dict, fill: str = "none"):
    """``draw_view``, copied back from the GPU.

    Returns (image, from_left, from_right, filled, outside), bool masks (H, W). The first three are disjoint.
    outside: pixels that look past the border of both input images (not even a stretched triangle gets there).
    """
    draw_view(renderer, scene, target, fill)
    image, source = renderer.read()
    return image, source == LEFT, source == RIGHT, source == FILL, source == NONE


# ---------------- metrics ----------------
def ssim_map(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """(H, W) SSIM averaged over channels, 11x11 Gaussian window (sigma 1.5), images in [0, 1]."""
    g = lambda x: gaussian_blur(x, 1.5)  # noqa: E731
    ma, mb = g(a), g(b)
    va, vb, cov = g(a * a) - ma * ma, g(b * b) - mb * mb, g(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2)))[0].mean(0)


def view_metrics(img: torch.Tensor, gt: torch.Tensor, from_l: torch.Tensor, from_r: torch.Tensor,
                 filled: torch.Tensor, outside: torch.Tensor) -> dict:
    """PSNR / SSIM over the whole image (black counts as an error), over the pixels within the field of view of the
    input images (_in, holes still count) and over the covered pixels only (_cov)."""
    mse = (img - gt).pow(2)[0].mean(0)
    ssim = ssim_map(img, gt)
    cov = from_l | from_r | filled
    psnr = lambda m: -10 * np.log10(max(mse[m].mean().item(), 1e-10)) if bool(m.any()) else float("nan")  # noqa: E731
    return dict(psnr=psnr(torch.ones_like(cov)), ssim=ssim.mean().item(), psnr_in=psnr(~outside),
                psnr_cov=psnr(cov),
                ssim_cov=ssim[cov].mean().item(), psnr_left=psnr(from_l), psnr_right=psnr(from_r),
                psnr_fill=psnr(filled),
                left=from_l.float().mean().item(), right=from_r.float().mean().item(),
                fill=filled.float().mean().item(),
                black=(~cov).float().mean().item(), outside=outside.float().mean().item())


# ---------------- datasets ----------------
def load_targets(path: str, views: list[int], frames: list[int], max_side: int | None):
    """Scenes (dict with left, right, calib, scale, name, targets) of one dataset folder, loaded one by one."""
    if is_sequence(path):
        for f in frames:
            yield load_frame(path, f, max_side)
        return
    scene = load_multiview_scene(path, max_side)
    scene["targets"] = []
    for k in views:
        K, c = multiview_camera(scene["calib"], scene["view_t"][k].item())
        scene["targets"].append(dict(name=f"view{k}", image=scene["views"][k:k + 1], K=K, centre=c))
    yield scene


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--scene", nargs="+", help="Middlebury 2005 / 2006 scene or NeuralPassthrough sequence folder(s)")
    g.add_argument("--root", help="every such scene (with GT) / sequence under this folder")
    p.add_argument("--out", default="results/views", help="results go to <out>/<scene>/")
    p.add_argument("--views", type=int, nargs="+", default=[2, 3, 4], choices=range(7),
                   help="[Middlebury] views to synthesize")
    p.add_argument("--frames", type=int, nargs="+", default=[0], help="[NeuralPassthrough] frames of each sequence (0..29)")
    p.add_argument("--move", choices=["region", "point", "split"], default="region",
                   help="what gets a disparity: region = groups of triangles, the mesh tears between them; point = the "
                        "mesh vertices, the triangles around them are stretched, and the mesh tears only at large depth "
                        "jumps (--tear); split = like point, but the vertices on image edges are split before the matching "
                        "and only compare their own side (joined again within --weld)")
    p.add_argument("--window", type=float, default=32.0,
                   help="[--move point, split] side of the square compared around a vertex (px)")
    p.add_argument("--tear", type=float, default=8.0,
                   help="[--move point] tear the mesh along an image edge if the background is this far behind the object "
                        "(px of disparity; 0 = never)")
    p.add_argument("--link", type=float, default=0.1,
                   help="[--move split] how strongly the sides of an image edge are kept at the same disparity "
                        "(0 = independent)")
    p.add_argument("--area", type=float, default=300.0, help="size of a region (px); every region has one disparity")
    p.add_argument("--canny", type=float, nargs=2, default=[50.0, 150.0], metavar=("LOW", "HIGH"),
                   help="thresholds of the edge detection; lower = more edges")
    p.add_argument("--simplify", type=float, default=1.0,
                   help="tolerance of the simplified edges (px of the reduced images, see --shrink)")
    p.add_argument("--weld", type=float, default=1.0,
                   help="[--move region, split] neighbouring regions, or the two sides of an image edge, are connected if "
                        "their disparities differ by less than this (px)")
    p.add_argument("--shrink", type=int, default=3,
                   help="match the images at 1 / this of their size (1 = original size); the colours always come from the "
                        "original images")
    p.add_argument("--no-check", action="store_true",
                   help="do not correct the regions where the matches of the two images disagree")
    p.add_argument("--cut", type=float, default=2.0,
                   help="width (px) of the background next to a tear that is replaced by the other image if possible: it "
                        "often contains a seam of the object (0 = off)")
    p.add_argument("--fill", nargs="?", choices=["none", "right", "near"], default="none", const="right",
                   help="cover the remaining holes with triangles across the tears, textured from the Right image "
                        "(right, = --fill alone) or from the image closer to the synthesized view (near); "
                        "none = leave them black")
    p.add_argument("--ndisp", type=int, default=None, help="disparity range 0..N-1 at the loaded size (default: calib ndisp)")
    p.add_argument("--max-side", type=int, default=None, help="resize the images")
    p.add_argument("--track", type=int, nargs="?", default=0, const=30, metavar="EVERY",
                   help="[NeuralPassthrough] take the mesh of each camera over from the last of --frames instead of "
                        "building it anew (mesh_tracker.py); build it anew every EVERY frames (default 30). Give the "
                        "frames in order, e.g. --frames $(seq 0 29)")
    args = p.parse_args()

    dirs = args.scene or list_scenes(args.root) + list_sequences(args.root)
    if not dirs:
        sys.exit("no Middlebury 2005 / 2006 scenes or NeuralPassthrough sequences found")
    rows = []
    trackers = {}
    for d, scene in ((d, s) for d in dirs for s in load_targets(d, args.views, args.frames, args.max_side)):
        if not np.isfinite(scene["calib"]["doffs"]):
            print(f"[skip] {scene['name']}: no dmin.txt, cannot be lifted to 3D")
            continue
        out = os.path.join(args.out, scene["name"])
        os.makedirs(out, exist_ok=True)
        images = to_bytes(scene["left"]), to_bytes(scene["right"])  # what a camera delivers
        t0 = time.perf_counter()
        ndisp = args.ndisp or int(np.ceil(scene["calib"]["ndisp"] * scene["scale"]))
        meshes = match_stereo(*images, ndisp=ndisp, area=args.area, canny=tuple(args.canny), simplify=args.simplify,
                              weld=args.weld, shrink=args.shrink, check=not args.no_check, move=args.move,
                              window=args.window, tear=args.tear, link=args.link,
                              trackers=trackers.setdefault(d, (MeshTracker(args.track), MeshTracker(args.track)))
                              if args.track and is_sequence(d) else None)
        t_match = time.perf_counter() - t0
        t0 = time.perf_counter()
        renderer = make_renderer(scene, images, meshes, args.cut)
        for target in scene["targets"]:
            draw_view(renderer, scene, target, args.fill)
        wait()
        t_draw = time.perf_counter() - t0  # up to the finished views on the GPU
        res = {}
        for target in scene["targets"]:
            name, gt = target["name"], target["image"]
            img, fl, fr, ff, fo = synthesize(renderer, scene, target, args.fill)
            res[name] = view_metrics(img, gt, fl, fr, ff, fo)
            source = fl[None] * torch.tensor([0.6, 0.6, 0.6])[:, None, None] \
                + fr[None] * torch.tensor([1.0, 0.55, 0.1])[:, None, None] \
                + ff[None] * torch.tensor([0.2, 0.5, 1.0])[:, None, None]
            for suffix, im in (("", img), ("_gt", gt), ("_absdiff", (img - gt).abs().mean(1, keepdim=True) * 4),
                               ("_source", source)):
                save_image(im, os.path.join(out, f"{name}{suffix}.png"))
            rows.append((scene["name"], name, res[name]))
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(dict(args=vars(args), match_time=t_match, draw_time=t_draw, views=res,
                           track=[t.info for t in trackers.get(d, ())]), f, indent=2)
        mode = ""
        if d in trackers:
            mode = "  " + "/".join(f"{t.info['key']}" if t.info.get("key") else "track" for t in trackers[d])
        print(f"{scene['name']:{NAME_W}s} matched in {t_match * 1e3:.0f} ms, drawn in {t_draw * 1e3:.0f} ms{mode}  "
              + "  ".join(f"{k}: {m['psnr_cov']:.2f} dB" for k, m in res.items()), flush=True)
    if not rows:
        return

    cols = ["psnr", "ssim", "psnr_in", "psnr_cov", "ssim_cov", "psnr_left", "psnr_right", "psnr_fill", "left", "right",
            "fill", "black", "outside"]

    def line(name, k, m):
        return f"{name:{NAME_W}s} {k:>6s}" + "".join(
            f"{m[c] * 100:10.1f}%" if c in cols[-5:] else f"{m[c]:11.3f}" for c in cols)

    lines = [f"{'scene':{NAME_W}s}   view" + "".join(f"{c:>11s}" for c in cols)] + [line(*r) for r in rows]
    for k in dict.fromkeys(k for _, k, _ in rows):
        vals = {c: [m[c] for _, kk, m in rows if kk == k and np.isfinite(m[c])] for c in cols}
        lines.append(line("mean", k, {c: float(np.mean(v)) if v else float("nan") for c, v in vals.items()}))
    lines.append("(psnr / ssim: whole image, black = error; _in: without the pixels outside both input images; _cov: covered "
                 "pixels; _left / _right / _fill: by source. black includes outside)")
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
