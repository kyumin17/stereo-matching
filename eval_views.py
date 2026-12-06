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
     --mesh grid: regular grid, one disparity per vertex (exhaustive search + census refinement)
     --mesh slic: superpixels, one slanted plane per superpixel, torn at depth edges (superpixel_stereo.py)
2. Lift the vertices of each mesh to 3D and project them into the target camera.
3. Every triangle keeps its 3 vertices and brings its piece of the image along, affinely deformed by where they land.
   Triangles that straddle a depth edge (vertex disparities span more than --cut px) are dropped, as are flipped
   ones; overlaps are resolved by a z-buffer. A torn (slic) mesh has no such triangles, so --cut is off there.
4. The input camera closer to the target is the main source (Left if equally far). Pixels it does not cover are taken
   from the other one; what neither covers stays black.
5. --fill (optional): the remaining holes are covered with the dropped (stretched) triangles of the main mesh (slic: triangles that bridge its tears), taking
   their texture from the Right image, where they are wide (shrunk = sharp, instead of stretched = smeared). Their
   depth is still a slanted sheet between foreground and background, so the content can be misplaced.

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

from mesh_search import refine_census, search_disparity
from middlebury import list_scenes, load_multiview_scene, multiview_camera
from neural_passthrough import is_sequence, list_sequences, load_frame
from piecewise_affine import (
    make_grid_points,
    make_triangles,
    mesh_edges,
    segment_colour_jump,
    triangle_flipped,
    warp_by_mesh,
)
from superpixel_stereo import Mesh, match_superpixels
from utils import gaussian_blur, save_image


NAME_W = 30  # width of the scene column


# ---------------- matching ----------------
@torch.no_grad()
def match_mesh(ref: torch.Tensor, other: torch.Tensor, rows: int, cols: int, ndisp: int, lam: float = 0.2,
               tau: float = 2.0, slope: float = 0.2, refine_iters: int = 300) -> Mesh:
    """Grid mesh on ``ref`` with a disparity per vertex: ref (x, y) <-> other (x - d, y).

    Exhaustive search with belief propagation (mesh_search), then continuous refinement on the census cost.
    """
    _, _, H, W = ref.shape
    src = make_grid_points(H, W, rows, cols).reshape(-1, 2).to(ref.device)
    tris = make_triangles(rows, cols).to(ref.device)
    edges = mesh_edges(tris)
    jump = segment_colour_jump(ref, src[edges[:, 0]], src[edges[:, 1]])
    w = torch.exp(-jump / jump.median().clamp(min=1e-3)).clamp(min=0.1)  # edge-aware smoothness
    d, _ = search_disparity(ref, other, src, tris, edges, w, ndisp, lam=lam, tau=tau, slope=slope)
    if refine_iters > 0:
        d, _ = refine_census(ref, other, src, tris, d, ndisp, iters=refine_iters, verbose=False)
    return Mesh(src, tris, d)


def match_both(left: torch.Tensor, right: torch.Tensor, match, **kw) -> tuple[Mesh, Mesh]:
    """(Left mesh, Right mesh) with match(ref, other, **kw) -> Mesh = match_mesh or match_superpixels.
    In the Right image the match is at x + d, so that pair is matched mirrored."""
    mesh_l = match(left, right, **kw)
    m = match(right.flip(-1), left.flip(-1), **kw)
    return mesh_l, m._replace(src=torch.stack([left.shape[-1] - 1 - m.src[:, 0], m.src[:, 1]], -1))


# ---------------- rendering ----------------
def scaled_intrinsics(K: np.ndarray, sx: float, sy: float) -> torch.Tensor:
    """Intrinsics after resizing the image by (sx, sy); pixel centres are at integer coordinates."""
    K = torch.tensor(K, dtype=torch.float64)
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K


def lift(src: torch.Tensor, d: torch.Tensor, K: torch.Tensor, centre: torch.Tensor, baseline: float,
         doffs: float) -> torch.Tensor:
    """(V, 3) world points (mm, Left camera frame) of image points ``src`` with disparity d, seen by (K, centre)."""
    z = baseline * K[0, 0] / (d.double() + doffs).clamp(min=0.1)  # d + doffs = 0 is a point at infinity
    s = src.double()
    return torch.stack([(s[:, 0] - K[0, 2]) / K[0, 0] * z, (s[:, 1] - K[1, 2]) / K[1, 1] * z, z], -1) + centre


def _signed_area(p: torch.Tensor, tris: torch.Tensor) -> torch.Tensor:
    a, b, c = p[tris].unbind(1)
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


@torch.no_grad()
def render_mesh(img: torch.Tensor, mesh: Mesh, points: torch.Tensor, K: torch.Tensor, R: torch.Tensor,
                centre: torch.Tensor, cut: float = float("inf"), tex: torch.Tensor | None = None, gaps: bool = False):
    """Move every triangle of ``img`` to where its 3D vertices ``points`` (V, 3) project in camera (K, R, centre).

    cut: drop triangles whose vertex disparities span more than this.
    tex: (V, 2) vertex positions in ``img``, if it is not the image the mesh lies on (default: mesh.src).
    gaps: also draw the triangles that bridge the tears of the mesh.
    Returns (image, mask (1, 1, H, W)); see the module docstring for the triangles that are dropped.
    """
    cam = (points - centre) @ R.T
    z = cam[:, 2].clamp(min=1.0)
    to = (cam @ K.T)[:, :2] / z[:, None]
    to = (to * 1e6).round() / 1e6  # undo the 3D round-trip noise, which would lose the first / last image row
    src, tris = mesh.src.double(), mesh.tris
    dv = mesh.d[tris]
    skip = ((dv.amax(1) - dv.amin(1)) > cut) | triangle_flipped(src, to, tris)
    if gaps and mesh.gaps is not None:  # no area in src: they must be wound like the rest of the mesh
        sign = torch.sign(_signed_area(src, tris).sum())
        skip = torch.cat([skip, _signed_area(to, mesh.gaps) * sign <= 0])
        tris = torch.cat([tris, mesh.gaps])
    skip |= (cam[:, 2][tris] < 1.0).any(1)
    inv = 1.0 / z
    return warp_by_mesh(img, src if tex is None else tex.double(), to, tris, depth=inv / inv.median() * 100, skip=skip)


def scene_cameras(scene: dict, target: dict, dev) -> list:
    """[(K, centre)] of Left, Right and the target camera, at the resolution of the loaded images."""
    calib = scene["calib"]
    sx, sy = scene["scale"], scene["left"].shape[-2] / calib["height"]
    cams = [multiview_camera(calib, 0.0), multiview_camera(calib, 1.0), (target["K"], target["centre"])]
    return [(scaled_intrinsics(K, sx, sy).to(dev), torch.as_tensor(c, dtype=torch.float64, device=dev)) for K, c in cams]


@torch.no_grad()
def synthesize(scene: dict, meshes: tuple, target: dict, cut: float = 3.0, fill: str = "none"):
    """View of ``target`` = dict(K (3, 3) at the original resolution, centre (3,) in mm, Left camera frame). The
    cameras are parallel (no rotation), the centre can be anywhere, not only on the baseline.

    fill: what to do with the pixels that neither mesh covers: "none" = black; "right" = the dropped triangles of the
          main mesh with their texture from Right (from Left where they leave the Right image); "near" = the same,
          but starting with the image whose camera is closer to the target.
    Returns (image, from_left, from_right, filled, outside), bool masks (H, W). The first three are disjoint.
    outside: pixels that look past the border of both input images (not even a stretched triangle gets there).
    """
    dev = meshes[0].src.device
    cam_l, cam_r, (K, c) = scene_cameras(scene, target, dev)
    R = torch.eye(3, dtype=torch.float64, device=dev)
    doffs = scene["calib"]["doffs"] * scene["scale"]
    out, pts, seen = [], [], []
    for img, mesh, cam in ((scene["left"], meshes[0], cam_l), (scene["right"], meshes[1], cam_r)):
        pts.append(lift(mesh.src, mesh.d, *cam, scene["calib"]["baseline"], doffs))
        out.append(render_mesh(img.to(dev), mesh, pts[-1], K, R, c, cut))
        seen.append(render_mesh(img.to(dev), mesh, pts[-1], K, R, c, gaps=True)[1] > 0)
    (il, ml), (ir, mr) = out
    from_l, from_r = ml > 0, mr > 0
    dist_l, dist_r = (c - cam_l[1]).norm(), (c - cam_r[1]).norm()
    right_first = bool(dist_r < dist_l)
    if right_first:
        from_l = from_l & ~from_r
    else:
        from_r = from_r & ~from_l
    image, covered = il * from_l + ir * from_r, from_l | from_r
    filled = torch.zeros_like(covered)
    if fill != "none":
        mesh = meshes[int(right_first)]
        match = torch.stack([mesh.src[:, 0] + (mesh.d if right_first else -mesh.d), mesh.src[:, 1]], -1)
        in_left, in_right = (match, mesh.src) if right_first else (mesh.src, match)
        sources = [(scene["right"], in_right), (scene["left"], in_left)]
        if fill == "near" and dist_l < dist_r:
            sources.reverse()
        for img, tex in sources:  # no cut: only the dropped triangles can reach the pixels that are still empty
            im, m = render_mesh(img.to(dev), mesh, pts[int(right_first)], K, R, c, tex=tex, gaps=True)
            new = (m > 0) & ~covered & ~filled
            image = image + im * new
            filled |= new
    outside = ~(seen[0] | seen[1] | covered | filled)
    return image, from_l[0, 0], from_r[0, 0], filled[0, 0], outside[0, 0]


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
    p.add_argument("--mesh", choices=["grid", "slic"], default="grid", help="regular grid or torn superpixel mesh")
    p.add_argument("--rows", type=int, default=120, help="[grid]")
    p.add_argument("--cols", type=int, default=120, help="[grid]")
    p.add_argument("--n-segments", type=int, default=3000, help="[slic] number of superpixels")
    p.add_argument("--compactness", type=float, default=10.0, help="[slic] higher = rounder, lower = follows colour more")
    p.add_argument("--simplify", type=float, default=1.0, help="[slic] tolerance of the simplified boundaries (px)")
    p.add_argument("--weld", type=float, default=1.0,
                   help="[slic] neighbouring superpixels are connected if their disparities differ by less than this (px)")
    p.add_argument("--refine-iters", type=int, default=200,
                   help="[slic] iterations of the slanted plane refinement; 0 = one disparity per superpixel")
    p.add_argument("--cut", type=float, default=None,
                   help="drop triangles whose vertex disparities span more than this, px (default: grid 3, slic off)")
    p.add_argument("--fill", nargs="?", choices=["none", "right", "near"], default="none", const="right",
                   help="cover the remaining holes with the dropped triangles, textured from the Right image "
                        "(right, = --fill alone) or from the image closer to the synthesized view (near); "
                        "none = leave them black")
    p.add_argument("--ndisp", type=int, default=None, help="disparity range 0..N-1 at the loaded size (default: calib ndisp)")
    p.add_argument("--max-side", type=int, default=None, help="resize the images")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.cut is None:
        args.cut = 3.0 if args.mesh == "grid" else float("inf")
    if args.mesh == "grid":
        match, match_args = match_mesh, dict(rows=args.rows, cols=args.cols)
    else:
        match, match_args = match_superpixels, dict(n_segments=args.n_segments, compactness=args.compactness,
                                                    simplify=args.simplify, weld=args.weld,
                                                    refine_iters=args.refine_iters)

    dirs = args.scene or list_scenes(args.root) + list_sequences(args.root)
    if not dirs:
        sys.exit("no Middlebury 2005 / 2006 scenes or NeuralPassthrough sequences found")
    rows = []
    for scene in (s for d in dirs for s in load_targets(d, args.views, args.frames, args.max_side)):
        if not np.isfinite(scene["calib"]["doffs"]):
            print(f"[skip] {scene['name']}: no dmin.txt, cannot be lifted to 3D")
            continue
        out = os.path.join(args.out, scene["name"])
        os.makedirs(out, exist_ok=True)
        t0 = time.perf_counter()
        ndisp = args.ndisp or int(np.ceil(scene["calib"]["ndisp"] * scene["scale"]))
        meshes = match_both(scene["left"].to(args.device), scene["right"].to(args.device), match, ndisp=ndisp,
                            **match_args)
        t_match = time.perf_counter() - t0
        res = {}
        for target in scene["targets"]:
            name, gt = target["name"], target["image"]
            img, fl, fr, ff, fo = (x.cpu() for x in synthesize(scene, meshes, target, args.cut, args.fill))
            res[name] = view_metrics(img, gt, fl, fr, ff, fo)
            source = fl[None] * torch.tensor([0.6, 0.6, 0.6])[:, None, None] \
                + fr[None] * torch.tensor([1.0, 0.55, 0.1])[:, None, None] \
                + ff[None] * torch.tensor([0.2, 0.5, 1.0])[:, None, None]
            for suffix, im in (("", img), ("_gt", gt), ("_absdiff", (img - gt).abs().mean(1, keepdim=True) * 4),
                               ("_source", source)):
                save_image(im, os.path.join(out, f"{name}{suffix}.png"))
            rows.append((scene["name"], name, res[name]))
        with open(os.path.join(out, "metrics.json"), "w") as f:
            json.dump(dict(args=vars(args), match_time=t_match, views=res), f, indent=2)
        print(f"{scene['name']:{NAME_W}s} matched in {t_match:.1f}s  "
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
