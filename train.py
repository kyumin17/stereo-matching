"""Estimate a piecewise affine warp that maps the Left image onto the Right image.

Example:
    python train.py --left left.png --right right.png --out results/
"""

from __future__ import annotations

import argparse
import json
import os

import time

import numpy as np
import torch

from epipolar import estimate_fundamental, save_epipolar_plot
from features import build_feature_mesh, init_dst_from_disparity, sgbm_disparity
from lm import LevenbergMarquardt, ParamPacking
from piecewise_affine import PiecewiseAffineWarp, graph_laplacian, triangle_flipped, warp_by_mesh
from utils import (
    gaussian_blur,
    load_image,
    save_flow_plot,
    save_image,
    save_loss_curve,
    save_mesh_overlay,
    sigma_schedule,
)


def photometric_loss(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, kind: str = "charbonnier") -> torch.Tensor:
    diff = a - b
    if kind == "l1":
        err = diff.abs()
    elif kind == "l2":
        err = diff.pow(2)
    elif kind == "charbonnier":
        err = torch.sqrt(diff.pow(2) + 1e-6)
    else:
        raise ValueError(kind)
    err = err.mean(1, keepdim=True)  # average over channels
    return (err * mask).sum() / mask.sum().clamp(min=1.0)


class SobolevPreconditioner:
    """Spread each gradient step over neighbouring control points: g <- (I + lam * L)^-1 g.

    L is the graph Laplacian of the mesh. The loss (and so its minima) is unchanged, only the update
    direction: a point pulled by the data drags its neighbours along, with a reach of roughly sqrt(lam)
    mesh hops. lam = 0 is the plain gradient.
    """

    def __init__(self, model, lam0: float, decay: str, sigma_start: float):
        self.L = graph_laplacian(model.edges, model.src_init.shape[0])
        self.lam0, self.decay, self.sigma_start = lam0, decay, sigma_start
        self.P, self.lam = None, None

    def set_epoch(self, sigma: float) -> float:
        lam = self.lam0
        if self.decay == "sigma" and self.sigma_start > 0:
            lam = self.lam0 * sigma / self.sigma_start
        self.lam = lam
        n = self.L.shape[0]
        self.P = torch.linalg.inv(torch.eye(n, device=self.L.device) + lam * self.L) if lam > 0 else None
        return lam

    @torch.no_grad()
    def apply_(self, model) -> None:
        if self.P is None:
            return
        for prm, m in ((model.offset, model.mask), (model.src_offset, model.src_mask)):
            if prm.grad is not None:
                prm.grad.copy_((self.P @ prm.grad) * m)


def total_loss(model, left_b, right_b, args):
    """The training objective. Returns (loss tensor, dict of the individual terms)."""
    warped, mask = model(left_b)
    parts = dict(
        photo=photometric_loss(warped, right_b, mask, args.loss),
        smooth=model.smoothness_loss(),
        fold=model.fold_loss(),
        src_anchor=model.src_anchor_loss(),
        epi=model.epipolar_loss(args.epi_delta),
        vert=model.vertical_loss(args.vert_eps),
        smooth2=model.smoothness2_loss() if args.w_smooth2 > 0 else model.offset.new_zeros(()),
    )
    loss = (parts["photo"] + args.w_smooth * parts["smooth"] + args.w_fold * parts["fold"]
            + args.w_src_anchor * parts["src_anchor"] + args.w_epi * parts["epi"] + args.w_vert * parts["vert"]
            + args.w_smooth2 * parts["smooth2"])
    return loss, parts


@torch.no_grad()
def save_epoch_images(model, left, right, left_b, right_b, warped_sharp, mask, out_dir):
    """Snapshot of the current state: sharp and blurred warps, blurred inputs, error, mask, mesh, flow."""
    os.makedirs(out_dir, exist_ok=True)
    warped_b, _ = model(left_b)
    save_image(warped_sharp * mask, os.path.join(out_dir, "warped_left.png"))  # no-source pixels -> black
    save_image(warped_b * mask, os.path.join(out_dir, "warped_left_blur.png"))
    save_image(left_b, os.path.join(out_dir, "left_blur.png"))
    save_image(right_b, os.path.join(out_dir, "right_blur.png"))
    save_image(mask, os.path.join(out_dir, "valid_mask.png"))
    diff = (warped_sharp - right).abs().mean(1, keepdim=True) * mask
    save_image((diff * 4).clamp(0, 1), os.path.join(out_dir, "absdiff.png"))
    flipped = model.flipped() if model.allow_flip else None
    save_mesh_overlay(warped_sharp, model.dst, model.tris, os.path.join(out_dir, "mesh_right.png"), highlight=flipped)
    save_flow_plot(model.src, model.dst, left, os.path.join(out_dir, "flow.png"))
    if model.learn_src or model.allow_flip:
        save_mesh_overlay(left, model.src, model.tris, os.path.join(out_dir, "mesh_left.png"), highlight=flipped)
    if model.allow_flip:
        save_image(model.occlusion_left()[None, None].float(), os.path.join(out_dir, "occlusion_left.png"))


@torch.no_grad()
def save_midpoint_images(model, left, right, out_dir):
    """Intermediate view: control points at the midpoint of each (Left, Right) correspondence.

    Left is warped src -> mid, Right is warped dst -> mid, and the two are averaged where both are valid.
    """
    src, dst, tris = model.src, model.dst.detach(), model.tris
    mid = 0.5 * (src + dst)
    ra = {}
    if model.allow_flip:
        # occluded = flipped in Right (dst) or in the intermediate view (mid); same depth order for both warps
        ra = dict(depth=model.vertex_depth(), skip=model.flipped() | triangle_flipped(src, mid, tris))
    from_l, m_l = warp_by_mesh(left, src, mid, tris, **ra)
    from_r, m_r = warp_by_mesh(right, dst, mid, tris, **ra)
    w = m_l + m_r
    blend = (from_l * m_l + from_r * m_r) / w.clamp(min=1)
    save_image(from_l, os.path.join(out_dir, "mid_from_left.png"))
    save_image(from_r, os.path.join(out_dir, "mid_from_right.png"))
    save_image(blend, os.path.join(out_dir, "mid_blend.png"))
    save_mesh_overlay(blend, mid, tris, os.path.join(out_dir, "mesh_mid.png"), highlight=ra.get("skip"))
    return mid


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--left", required=True)
    p.add_argument("--right", required=True)
    p.add_argument("--out", default="results")
    p.add_argument("--max-side", type=int, default=None, help="resize images so the longer side <= this")
    # mesh
    p.add_argument("--init", choices=["features", "grid", "slic"], default="features",
                   help="control points from Left-image feature points (Delaunay mesh), a uniform grid, or a "
                        "mesh whose edges follow SLIC superpixel boundaries (no triangle crosses a superpixel)")
    p.add_argument("--n-segments", type=int, default=300, help="[slic] number of superpixels")
    p.add_argument("--slic-compactness", type=float, default=10.0,
                   help="[slic] SLIC compactness (higher = rounder superpixels, lower = follow colour more)")
    p.add_argument("--slic-simplify", type=float, default=3.0,
                   help="[slic] Douglas-Peucker tolerance for the superpixel boundaries (px)")
    p.add_argument("--slic-max-edge", type=float, default=None,
                   help="[slic] split boundary segments longer than this (px; default 1.25 * superpixel size)")
    p.add_argument("--rows", type=int, default=16, help="[grid] number of control points vertically")
    p.add_argument("--cols", type=int, default=16, help="[grid] number of control points horizontally")
    p.add_argument("--num-features", type=int, default=300, help="[features] max number of feature points")
    p.add_argument("--min-distance", type=float, default=None,
                   help="[features] min distance between features in px (default: 0.5*sqrt(H*W/num_features))")
    p.add_argument("--quality", type=float, default=0.001,
                   help="[features] Shi-Tomasi quality level, relative to the strongest corner (lower = more sensitive)")
    p.add_argument("--feature-blur", type=float, default=1.0,
                   help="[features] Gaussian pre-blur sigma before corner detection (suppresses false corners on edges)")
    p.add_argument("--border-spacing", type=float, default=None,
                   help="[features] spacing of border points in px (default: 2*sqrt(H*W/num_features))")
    p.add_argument("--no-track", action="store_true",
                   help="[features] do not initialize destinations with LK tracking (start from identity)")
    p.add_argument("--fb-thresh", type=float, default=1.0, help="[features] LK forward-backward error threshold (px)")
    p.add_argument("--outlier-thresh", type=float, default=0.0,
                   help="[features] reject tracks deviating from neighbour median by more than this (px); 0 = off")
    p.add_argument("--init-disp", choices=["lk", "sgbm", "search", "shift"], default="lk",
                   help="initial dst positions: lk = LK tracks of the features (grid: identity); "
                        "sgbm = OpenCV SGBM disparity sampled at every control point (dst = (x - d, y)); "
                        "search = exhaustive disparity search per control point + BP on the mesh (mesh_search.py); "
                        "shift = one global disparity d* for all points: the shift of the whole Left image with the "
                        "lowest mean error vs Right (see --shift-cost; range --search-ndisp). "
                        "Points on the left / right border only move with --boundary free. "
                        "With sgbm / search use a small --sigma-start (e.g. 1) so the refinement stays near it")
    p.add_argument("--search-cost", choices=["census", "zncc"], default="census", help="[search] matching cost")
    p.add_argument("--search-radius", type=int, default=2, help="[search] census / ZNCC window radius (px)")
    p.add_argument("--search-lambda", type=float, default=0.05,
                   help="[search] smoothness weight per px of disparity difference between neighbouring points")
    p.add_argument("--search-tau", type=float, default=2.0,
                   help="[search] truncation of the smoothness (px): larger jumps cost the same (depth edges)")
    p.add_argument("--search-iters", type=int, default=30, help="[search] BP iterations")
    p.add_argument("--search-slope", type=float, default=0.0,
                   help="[search] dead zone of the smoothness: neighbours may differ by slope * distance px of "
                        "disparity for free (slanted planes); 0 = plain truncated linear")
    p.add_argument("--search-edge-k", type=float, default=1.0,
                   help="[search] edge-aware weight of the smoothness: exp(-colour jump / (k * median jump)); "
                        "smaller k = cuts more easily at image edges; 0 = no edge-awareness")
    p.add_argument("--search-edge-min", type=float, default=0.1, help="[search] floor of the edge-aware weight")
    p.add_argument("--search-ndisp", type=int, default=None,
                   help="[search] disparity range 0..N-1 (default: width / 4, rounded up to 16)")
    p.add_argument("--refine", choices=["none", "census"], default="none",
                   help="census = after the initialization (e.g. --init-disp search), refine the per-point "
                        "disparity by gradient descent on the census cost volume (same criterion as the search; "
                        "slanted plane per triangle, sub-pixel). Runs before the photometric epochs: use "
                        "--epochs 0 to keep only it")
    p.add_argument("--refine-iters", type=int, default=300, help="[refine census] Adam iterations")
    p.add_argument("--refine-lr", type=float, default=0.1, help="[refine census] Adam lr (px of disparity)")
    p.add_argument("--refine-smooth", type=float, default=0.1,
                   help="[refine census] weight of the robust second-order smoothness (plane gradient "
                        "differences between neighbouring triangles, edge-aware)")
    p.add_argument("--refine-agg", type=int, default=1,
                   help="[refine census] box filter radius on the cost volume before refining (0 = off)")
    p.add_argument("--refine-eps", type=float, default=0.01,
                   help="[refine census] Charbonnier eps of the smoothness (smaller = closer to L1)")
    p.add_argument("--cut-stretched", type=float, default=0.0,
                   help="cut the triangles whose vertex disparities span more than this (px) -- they straddle a "
                        "depth edge -- and give each of their pixels the best neighbouring surface (census cost "
                        "+ colour), saved as disp_left in result.pt (used by eval_middlebury.py). 0 = off; e.g. 3")
    p.add_argument("--cut-agg", type=int, default=2, help="[cut] box radius of the census cost for the choice")
    p.add_argument("--cut-beta", type=float, default=2.0,
                   help="[cut] weight of the colour difference between the pixel and the candidate surface")
    p.add_argument("--shift-cost", choices=["abs", "census"], default="abs",
                   help="[shift] error of the shifted image: abs = mean |colour difference| after a Gaussian blur "
                        "(--shift-blur), census = census Hamming distance (robust to exposure changes)")
    p.add_argument("--shift-blur", type=float, default=1.0, help="[shift] blur sigma (px) for --shift-cost abs")
    p.add_argument("--sgbm-ndisp", type=int, default=None,
                   help="[sgbm] disparity search range in px (default: width / 4, rounded up to 16)")
    p.add_argument("--boundary", choices=["slide", "fixed", "free"], default="slide")
    p.add_argument("--horizontal-only", action="store_true", help="optimize x only (rectified stereo)")
    p.add_argument("--allow-flip", action=argparse.BooleanOptionalAction, default=True,
                   help="let dst triangles flip; a flipped triangle = occluded in Right (not rendered), "
                        "overlaps are resolved by a z-buffer (see --depth-order). --no-allow-flip = old fold penalty")
    p.add_argument("--depth-order", choices=["disparity", "neg-disparity", "magnitude"], default="disparity",
                   help="z-buffer depth per control point (larger = in front): disparity = src.x - dst.x, "
                        "neg-disparity = dst.x - src.x (swapped pair), magnitude = |dst - src|")
    # epipolar constraint (same rigid scene seen from two poses): x'^T F x = 0 for every control point
    p.add_argument("--w-epi", type=float, default=0.0,
                   help="weight of the robust Sampson (epipolar) loss on interior control points (0 = off; "
                        "the epipolar error is still reported if F can be estimated)")
    p.add_argument("--epi-delta", type=float, default=1.0, help="Huber threshold of the epipolar loss (px)")
    p.add_argument("--learn-F", action="store_true", help="optimize F jointly (initialized by RANSAC)")
    p.add_argument("--lr-F", type=float, default=1e-3, help="Adam lr for F (normalized coords)")
    p.add_argument("--epi-ransac-thresh", type=float, default=1.0, help="RANSAC threshold for estimating F (px)")
    # parallel-camera prior: correspondences should be horizontal
    p.add_argument("--w-vert", type=float, default=0.0,
                   help="weight of the parallel-camera penalty: mean over interior control points of "
                        "(<dst - src, y_axis> / |dst - src|)^2 = sin^2 of the angle from horizontal (0 = off)")
    p.add_argument("--vert-eps", type=float, default=1.0,
                   help="smoothing of |dst - src| in the parallel-camera penalty (px); avoids 0/0 for tiny displacements")
    p.add_argument("--learn-src", action="store_true",
                   help="also learn the control-point positions on the Left image (dx, dy of each point is kept "
                        "while its position moves; border points slide along the border)")
    p.add_argument("--lr-src", type=float, default=None, help="Adam lr for src positions (default: same as --lr)")
    p.add_argument("--src-start-epoch", type=int, default=0,
                   help="start updating src positions from this epoch (0 = from the beginning)")
    p.add_argument("--w-src-anchor", type=float, default=0.0,
                   help="weight of the penalty on src drift from its initial position (0 = off)")
    # optimization
    p.add_argument("--optimizer", choices=["adam", "lm"], default="adam",
                   help="adam: first-order, --iters steps per epoch; lm: Levenberg-Marquardt (Gauss-Newton with "
                        "damping, Jacobian by forward-mode autodiff), up to --lm-iters steps per epoch")
    p.add_argument("--lm-iters", type=int, default=10, help="[lm] max iterations per epoch")
    p.add_argument("--lm-lambda", type=float, default=1e-3, help="[lm] initial damping")
    p.add_argument("--lm-tol", type=float, default=1e-5,
                   help="[lm] stop the epoch when the relative loss decrease is below this")
    p.add_argument("--jac-chunk", type=int, default=16, help="[lm] Jacobian columns computed at once (memory)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--iters", type=int, default=50, help="iterations per epoch")
    p.add_argument("--lr", type=float, default=0.5, help="Adam lr (pixels)")
    p.add_argument("--loss", choices=["l1", "l2", "charbonnier"], default="charbonnier")
    p.add_argument("--w-smooth", type=float, default=0.1, help="weight of displacement smoothness (gradient)")
    p.add_argument("--w-smooth2", type=float, default=0.0,
                   help="weight of the second-order smoothness: squared difference of the displacement Jacobian "
                        "between adjacent triangles (0 for planar / slanted surfaces; 0 = off)")
    p.add_argument("--edge-aware", type=float, default=0.0,
                   help="edge-aware smoothing: weight each smoothness edge by max(min, exp(-c / (k * median c))), "
                        "c = largest colour jump along it in the Left image; this is k (e.g. 1). 0 = off (uniform)")
    p.add_argument("--edge-aware-min", type=float, default=0.1,
                   help="lower bound of the edge-aware weights (keeps some smoothing across every edge)")
    p.add_argument("--sobolev", type=float, default=0.0,
                   help="[adam] Sobolev gradient: precondition each step with (I + lambda L)^-1, L = mesh graph "
                        "Laplacian, so neighbours move together (reach ~ sqrt(lambda) hops). 0 = off")
    p.add_argument("--sobolev-decay", choices=["sigma", "none"], default="sigma",
                   help="sigma: lambda shrinks with the blur sigma (coarse -> fine, 0 at the end); none: constant")
    p.add_argument("--w-fold", type=float, default=1.0, help="weight of triangle fold/flip penalty")
    # blur schedule
    p.add_argument("--sigma-start", type=float, default=8.0)
    p.add_argument("--sigma-end", type=float, default=0.0)
    p.add_argument("--schedule", choices=["exp", "linear"], default="exp")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save-every", type=int, default=0, help="save intermediate warped image every N epochs (0=off)")
    p.add_argument("--save-full", action="store_true",
                   help="also save the diagnostic outputs (warped/diff/mask images, midpoint views, epipolar plot, "
                        "occlusion, src drift, loss curve, control_points.json, history.json)")
    p.add_argument("--save_all", "--save-all", dest="save_all", action="store_true",
                   help="save all images (warped, blurred inputs, diff, mask, mesh, flow) every epoch into <out>/epochs/epoch_XXX/")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device(args.device)

    left = load_image(args.left, args.max_side).to(dev)
    right = load_image(args.right, args.max_side).to(dev)
    if left.shape != right.shape:
        raise ValueError(f"Left {tuple(left.shape)} and Right {tuple(right.shape)} must have the same size")
    _, _, H, W = left.shape
    print(f"image size: {W}x{H}, init: {args.init}, device: {dev}")

    mesh_info = {}
    if args.init == "grid":
        print(f"control grid: {args.cols}x{args.rows}")
        model = PiecewiseAffineWarp.from_grid(
            H, W, args.rows, args.cols, boundary=args.boundary, horizontal_only=args.horizontal_only,
            learn_src=args.learn_src, allow_flip=args.allow_flip, depth_order=args.depth_order,
        )
    elif args.init == "slic":
        from slic_mesh import build_slic_mesh, lk_init_dst

        src_pts, tris, _, mesh_info = build_slic_mesh(left, args.n_segments, args.slic_compactness,
                                                      args.slic_simplify, args.slic_max_edge)
        init_dst = None
        if not args.no_track and args.init_disp == "lk":
            init_dst = lk_init_dst(left, right, src_pts, tris, args.fb_thresh)
        model = PiecewiseAffineWarp(
            H, W, src_pts, tris, boundary=args.boundary, horizontal_only=args.horizontal_only, init_dst=init_dst,
            learn_src=args.learn_src, allow_flip=args.allow_flip, depth_order=args.depth_order,
        )
    else:
        src_pts, tris, init_dst, mesh_info = build_feature_mesh(
            left, right, num_features=args.num_features, min_distance=args.min_distance, quality=args.quality, feature_blur=args.feature_blur,
            border_spacing=args.border_spacing, track=not args.no_track, fb_thresh=args.fb_thresh,
            outlier_thresh=args.outlier_thresh,
        )
        model = PiecewiseAffineWarp(
            H, W, src_pts, tris, boundary=args.boundary, horizontal_only=args.horizontal_only, init_dst=init_dst,
            learn_src=args.learn_src, allow_flip=args.allow_flip, depth_order=args.depth_order,
        )
    if args.init_disp == "sgbm":
        disp_sgbm, valid_sgbm = sgbm_disparity(left, right, args.sgbm_ndisp)
        with torch.no_grad():
            init = init_dst_from_disparity(model.src_init, disp_sgbm, valid_sgbm)
            model.offset.copy_((init - model.src_init.cpu()) * model.mask.cpu())
        print(f"init: SGBM disparity at control points (valid {valid_sgbm.mean() * 100:.0f}% of pixels, "
              f"median d {float(np.median(disp_sgbm)):.1f}px)")
    model = model.to(dev)
    if args.init_disp == "search":
        from mesh_search import search_disparity
        from piecewise_affine import segment_colour_jump

        t0 = time.perf_counter()
        with torch.no_grad():
            src0 = model.src_init
            je = segment_colour_jump(left, src0[model.edges[:, 0]], src0[model.edges[:, 1]])
            if args.search_edge_k > 0:  # edge-aware
                ew = torch.exp(-je / (args.search_edge_k * je.median().clamp(min=1e-3))).clamp(min=args.search_edge_min)
            else:
                ew = torch.ones_like(je)
            d, sinfo = search_disparity(left, right, src0, model.tris, model.edges, ew, args.search_ndisp,
                                        args.search_cost, args.search_radius, args.search_lambda, args.search_tau,
                                        args.search_iters, args.search_slope)
            init = src0.clone()
            init[:, 0] -= d
            model.offset.copy_((init - src0) * model.mask)
        print(f"init: exhaustive search ({args.search_cost}, D={sinfo['num_disp']}, lambda={args.search_lambda}, "
              f"tau={args.search_tau}): BP changed {sinfo['changed_by_bp'] * 100:.0f}% of the winner-take-all "
              f"labels, {time.perf_counter() - t0:.2f}s")
    if args.init_disp == "shift":
        from mesh_search import global_shift

        t0 = time.perf_counter()
        d, sh = global_shift(left, right, args.search_ndisp, args.shift_cost, args.shift_blur, args.search_radius)
        with torch.no_grad():
            init = model.src_init.clone()
            init[:, 0] -= d
            model.offset.copy_((init - model.src_init) * model.mask)
            moved = (model.mask[:, 0] > 0).float().mean().item()
        print(f"init: global shift d* = {d:.2f}px ({args.shift_cost}, D={sh['num_disp']}, error "
              f"{sh['curve'][sh['d_int']]:.4f} vs {sh['curve'][0]:.4f} at d=0), {moved * 100:.0f}% of the points "
              f"moved, {time.perf_counter() - t0:.2f}s")
    if args.refine == "census":
        from mesh_search import refine_census

        t0 = time.perf_counter()
        with torch.no_grad():
            d0 = model.src_init[:, 0] - model.dst[:, 0]
        d, _ = refine_census(left, right, model.src_init, model.tris, d0, args.search_ndisp, args.search_radius,
                             args.refine_agg, args.refine_iters, args.refine_lr, args.refine_smooth,
                             args.refine_eps)
        with torch.no_grad():
            model.offset[:, 0].copy_(-d * model.mask[:, 0])
        print(f"census refinement: {time.perf_counter() - t0:.2f}s")
    if args.edge_aware > 0:
        model.set_edge_weights(left, args.edge_aware, args.edge_aware_min)
        print(f"edge-aware smoothing: edge weights mean {model.edge_w.mean().item():.2f}, "
              f"<0.5 for {(model.edge_w < 0.5).float().mean().item() * 100:.0f}% of edges")
    sob = SobolevPreconditioner(model, args.sobolev, args.sobolev_decay, args.sigma_start) if args.sobolev > 0 else None
    if sob is not None and args.optimizer == "lm":
        print("note: --sobolev only affects --optimizer adam (LM already uses J^T J)")
    F_info = {}
    try:
        F0, F_info = estimate_fundamental(left, right, ransac_thresh=args.epi_ransac_thresh)
    except ImportError:
        F0 = None
        print("epipolar: OpenCV not available, F not estimated")
    if F0 is None and (args.w_epi > 0 or args.learn_F):
        raise RuntimeError("--w-epi / --learn-F need an estimated fundamental matrix")
    if F0 is not None:
        model.set_fundamental(F0, learn=args.learn_F)
        with torch.no_grad():
            e0 = model.epipolar_error()
        print(f"initial epipolar error of control points: median {e0.median().item():.3f}px  "
              f"mean {e0.mean().item():.3f}px")
    save_mesh_overlay(left, model.src, model.tris, os.path.join(args.out, "mesh_left.png"))
    with torch.no_grad():
        w0, m0 = model(left)
    if args.save_full:
        save_mesh_overlay(w0, model.dst, model.tris, os.path.join(args.out, "mesh_right_init.png"))
    with torch.no_grad():
        print(f"initial photo(sharp)={photometric_loss(w0, right, m0, args.loss).item():.5f}  "
              f"coverage={m0.mean().item():.3f}")
    groups = [dict(params=[model.offset], lr=args.lr)]
    if args.learn_src:
        groups.append(dict(params=[model.src_offset], lr=args.lr if args.lr_src is None else args.lr_src))
    if args.learn_F:
        groups.append(dict(params=[model.F_n], lr=args.lr_F))
    opt = torch.optim.Adam(groups)
    if args.optimizer == "lm":
        if args.learn_F:
            raise ValueError("--learn-F is not supported with --optimizer lm (F is kept fixed)")
        lm = LevenbergMarquardt(lam=args.lm_lambda, chunk=args.jac_chunk)

    history = []
    step = 0
    t_start = time.perf_counter()
    for epoch in range(args.epochs):
        sigma = sigma_schedule(epoch, args.epochs, args.sigma_start, args.sigma_end, args.schedule)
        sob_lam = sob.set_epoch(sigma) if sob is not None else None
        left_b = gaussian_blur(left, sigma)
        right_b = gaussian_blur(right, sigma)
        model.src_offset.requires_grad_(args.learn_src and epoch >= args.src_start_epoch)

        if args.optimizer == "lm":
            pack = ParamPacking(model, include_src=epoch >= args.src_start_epoch)
            loss_fn = lambda m: total_loss(m, left_b, right_b, args)[0].item()  # noqa: E731
            for _ in range(args.lm_iters):
                info = lm.step(model, pack, left_b, right_b, args, loss_fn)
                with torch.no_grad():
                    loss, parts = total_loss(model, left_b, right_b, args)
                history.append(dict(iter=step, epoch=epoch, sigma=sigma, total=loss.item(),
                                    **{k: v.item() for k, v in parts.items()}, lam=info["lam"],
                                    accepted=info["accepted"], time=time.perf_counter() - t_start))
                step += 1
                rel = (info["loss0"] - info["loss1"]) / max(info["loss0"], 1e-12)
                if not info["accepted"] or rel < args.lm_tol:
                    break
        else:
            for _ in range(args.iters):
                loss, parts = total_loss(model, left_b, right_b, args)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if sob is not None:
                    sob.apply_(model)
                opt.step()
                model.project_()
                history.append(dict(iter=step, epoch=epoch, sigma=sigma, total=loss.item(),
                                    **{k: v.item() for k, v in parts.items()},
                                    time=time.perf_counter() - t_start))
                step += 1

        with torch.no_grad():
            warped_sharp, mask = model(left)
            sharp = photometric_loss(warped_sharp, right, mask, args.loss).item()
        h = history[-1]
        print(
            f"epoch {epoch + 1:3d}/{args.epochs}  sigma={sigma:6.3f}  photo(blur)={h['photo']:.5f}  "
            f"photo(sharp)={sharp:.5f}  smooth={h['smooth']:.4f}  fold={h['fold']:.2e}  "
            f"coverage={mask.mean().item():.3f}"
            + (f"  flipped={int(model.flipped().sum())}/{model.tris.shape[0]}" if args.allow_flip else "")
            + (f"  iters={sum(h['epoch'] == epoch for h in history)}  lam={history[-1]['lam']:.1e}"
               if args.optimizer == "lm" else "")
            + f"  t={time.perf_counter() - t_start:.1f}s"
            + (f"  vert={h['vert']:.2e}" if args.w_vert > 0 else "")
            + (f"  smooth2={h['smooth2']:.4f}" if args.w_smooth2 > 0 else "")
            + (f"  sobolev_lam={sob_lam:.2f}" if sob_lam is not None and args.optimizer == "adam" else "")
            + (f"  epi(med)={model.epipolar_error().median().item():.3f}px" if model.F_n is not None else "")
            + (f"  src_drift={(model.src - model.src_init).norm(dim=-1).mean().item():.3f}px" if args.learn_src else "")
        )
        if args.save_every and (epoch + 1) % args.save_every == 0:
            save_image(warped_sharp * mask, os.path.join(args.out, f"warped_epoch{epoch + 1:03d}.png"))
        if args.save_all:
            save_epoch_images(
                model, left, right, left_b, right_b, warped_sharp, mask,
                os.path.join(args.out, "epochs", f"epoch_{epoch + 1:03d}"),
            )

    t_train = time.perf_counter() - t_start
    print(f"optimization time: {t_train:.1f}s ({step} iterations, {args.optimizer})"
          + (f"  [jacobian {lm.t_jac:.1f}s, loss evals {lm.t_eval:.1f}s]" if args.optimizer == "lm" else ""))

    # ---------------- outputs ----------------
    with torch.no_grad():
        warped, mask = model(left)
        coords, _ = model.dense_source_coords()
        diff_before = (left - right).abs().mean(1, keepdim=True)
        diff_after = (warped - right).abs().mean(1, keepdim=True) * mask
        # pixels with no Left source (right border strip past the Left image's edge, occluded = flipped
        # triangles) get an extrapolated garbage sample in forward(); they are masked out of the loss,
        # and are shown black here instead of as smeared streaks
        warped = warped * mask

    # default outputs: inputs, |Left - Right| and |warped Left - Right| (x4), initial mesh (mesh_left.png,
    # saved above), warped Left with and without the final mesh, src -> dst displacement vectors, result.pt (+ metrics.txt from eval_middlebury.py)
    save_image(left, os.path.join(args.out, "left.png"))
    save_image(right, os.path.join(args.out, "right.png"))
    save_image((diff_before * 4).clamp(0, 1), os.path.join(args.out, "absdiff_before.png"))
    save_image((diff_after * 4).clamp(0, 1), os.path.join(args.out, "absdiff_after.png"))
    flipped = model.flipped() if args.allow_flip else None
    save_image(warped, os.path.join(args.out, "warped_left.png"))  # = mesh_right.png without the mesh
    save_mesh_overlay(warped, model.dst, model.tris, os.path.join(args.out, "mesh_right.png"), highlight=flipped)
    save_flow_plot(model.src, model.dst, left, os.path.join(args.out, "flow.png"))
    epi_err = None
    if model.F_n is not None:
        with torch.no_grad():
            epi_err = model.epipolar_error().float().cpu()
        print(f"final epipolar error of control points: median {epi_err.median().item():.3f}px  "
              f"mean {epi_err.mean().item():.3f}px  >1px: {(epi_err > 1).float().mean().item() * 100:.0f}%")
    occ = model.occlusion_left() if args.allow_flip else torch.zeros(H, W, dtype=torch.bool, device=dev)
    if args.save_full:
        save_image(mask, os.path.join(args.out, "valid_mask.png"))
        if args.learn_src or args.allow_flip:
            save_mesh_overlay(left, model.src, model.tris, os.path.join(args.out, "mesh_left_learned.png"),
                              highlight=flipped)
        if model.F_n is not None:
            save_epipolar_plot(right, model.F, model.src, model.dst, model.interior,
                               os.path.join(args.out, "epipolar.png"))
        if args.allow_flip:
            save_image(occ[None, None].float(), os.path.join(args.out, "occlusion_left.png"))
            save_flow_plot(model.src_init, model.src, left, os.path.join(args.out, "src_drift.png"))
        save_loss_curve(history, os.path.join(args.out, "loss.png"))
        mid = save_midpoint_images(model, left, right, args.out)
    else:
        mid = 0.5 * (model.src + model.dst).detach()

    disp_left, cut = None, None
    if args.cut_stretched > 0:
        from mesh_search import cut_stretched

        t0 = time.perf_counter()
        with torch.no_grad():
            src_f = model.src.detach()
            disp_left, cut, cinfo = cut_stretched(left, right, src_f, model.tris, src_f[:, 0] - model.dst[:, 0].detach(),
                                                  args.search_ndisp, args.cut_stretched, args.search_radius,
                                                  args.cut_agg, args.cut_beta)
        print(f"cut stretched triangles (> {args.cut_stretched:g}px): {cinfo['cut_triangles']} "
              f"({cinfo['cut_fraction'] * 100:.1f}%), {cinfo['cut_pixels']} pixels re-assigned, "
              f"{time.perf_counter() - t0:.2f}s")
        disp_left, cut = disp_left.cpu(), cut.cpu()

    # dense mapping: for each Right pixel, the Left pixel it comes from (H, W, 2) as (x, y)
    torch.save(
        dict(
            src=model.src.detach().cpu(),
            src_init=model.src_init.cpu(),
            dst=model.dst.detach().cpu(),
            mid=mid.cpu(),
            tris=model.tris.cpu(),
            right_to_left_coords=coords.cpu(),
            valid=mask[0, 0].bool().cpu(),
            flipped=(flipped if flipped is not None else torch.zeros(len(model.tris), dtype=torch.bool)).cpu(),
            occlusion_left=occ.cpu(),
            F=None if model.F_n is None else model.F.detach().cpu(),
            F_init=F0,
            epipolar_error=epi_err,
            interior=model.interior.cpu(),
            disp_left=disp_left,  # (H, W) Left disparity after --cut-stretched (None = mesh interpolation)
            cut=cut,  # (T,) triangles cut by --cut-stretched (drop them from a 3D mesh)
            args=vars(args),
            train_time=t_train,
        ),
        os.path.join(args.out, "result.pt"),
    )
    if args.save_full:
        with open(os.path.join(args.out, "control_points.json"), "w") as f:
            json.dump(
                dict(
                    init=args.init,
                    mesh_info=mesh_info,
                    src=model.src.detach().reshape(-1, 2).tolist(),
                    src_init=model.src_init.reshape(-1, 2).tolist(),
                    dst=model.dst.detach().reshape(-1, 2).tolist(),
                    mid=mid.reshape(-1, 2).tolist(),
                    triangles=model.tris.tolist(),
                    flipped=[] if flipped is None else flipped.nonzero().flatten().tolist(),
                    F=None if model.F_n is None else model.F.detach().tolist(),
                    F_info={k: v for k, v in F_info.items() if k != "F"},
                ),
                f,
            )
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f)
    print(f"saved results to {args.out}")


if __name__ == "__main__":
    main()
