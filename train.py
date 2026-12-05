"""Estimate a piecewise affine warp that maps the Left image onto the Right image.

Example:
    python train.py --left left.png --right right.png --out results/
"""

from __future__ import annotations

import argparse
import json
import os

import time

import torch

from epipolar import estimate_fundamental, save_epipolar_plot
from features import build_feature_mesh
from lm import LevenbergMarquardt, ParamPacking
from piecewise_affine import PiecewiseAffineWarp, triangle_flipped, warp_by_mesh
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


def total_loss(model, left_b, right_b, args):
    """The training objective. Returns (loss tensor, dict of the individual terms)."""
    warped, mask = model(left_b)
    parts = dict(
        photo=photometric_loss(warped, right_b, mask, args.loss),
        smooth=model.smoothness_loss(),
        fold=model.fold_loss(),
        src_anchor=model.src_anchor_loss(),
        epi=model.epipolar_loss(args.epi_delta),
    )
    loss = (parts["photo"] + args.w_smooth * parts["smooth"] + args.w_fold * parts["fold"]
            + args.w_src_anchor * parts["src_anchor"] + args.w_epi * parts["epi"])
    return loss, parts


@torch.no_grad()
def save_epoch_images(model, left, right, left_b, right_b, warped_sharp, mask, out_dir):
    """Snapshot of the current state: sharp and blurred warps, blurred inputs, error, mask, mesh, flow."""
    os.makedirs(out_dir, exist_ok=True)
    warped_b, _ = model(left_b)
    save_image(warped_sharp, os.path.join(out_dir, "warped_left.png"))
    save_image(warped_b, os.path.join(out_dir, "warped_left_blur.png"))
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
    p.add_argument("--init", choices=["features", "grid"], default="features",
                   help="control points from Left-image feature points (Delaunay mesh) or a uniform grid")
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
    p.add_argument("--w-fold", type=float, default=1.0, help="weight of triangle fold/flip penalty")
    # blur schedule
    p.add_argument("--sigma-start", type=float, default=8.0)
    p.add_argument("--sigma-end", type=float, default=0.0)
    p.add_argument("--schedule", choices=["exp", "linear"], default="exp")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--save-every", type=int, default=0, help="save intermediate warped image every N epochs (0=off)")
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
    model = model.to(dev)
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
            + (f"  epi(med)={model.epipolar_error().median().item():.3f}px" if model.F_n is not None else "")
            + (f"  src_drift={(model.src - model.src_init).norm(dim=-1).mean().item():.3f}px" if args.learn_src else "")
        )
        if args.save_every and (epoch + 1) % args.save_every == 0:
            save_image(warped_sharp, os.path.join(args.out, f"warped_epoch{epoch + 1:03d}.png"))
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

    save_image(warped, os.path.join(args.out, "warped_left.png"))
    save_image(mask, os.path.join(args.out, "valid_mask.png"))
    save_image((diff_before * 4).clamp(0, 1), os.path.join(args.out, "absdiff_before.png"))
    save_image((diff_after * 4).clamp(0, 1), os.path.join(args.out, "absdiff_after.png"))
    flipped = model.flipped() if args.allow_flip else None
    save_mesh_overlay(warped, model.dst, model.tris, os.path.join(args.out, "mesh_right.png"), highlight=flipped)
    if args.learn_src or args.allow_flip:
        save_mesh_overlay(left, model.src, model.tris, os.path.join(args.out, "mesh_left_learned.png"),
                          highlight=flipped)
    epi_err = None
    if model.F_n is not None:
        with torch.no_grad():
            epi_err = model.epipolar_error().float().cpu()
        save_epipolar_plot(right, model.F, model.src, model.dst, model.interior,
                           os.path.join(args.out, "epipolar.png"))
        print(f"final epipolar error of control points: median {epi_err.median().item():.3f}px  "
              f"mean {epi_err.mean().item():.3f}px  >1px: {(epi_err > 1).float().mean().item() * 100:.0f}%")
    occ = model.occlusion_left() if args.allow_flip else torch.zeros(H, W, dtype=torch.bool, device=dev)
    if args.allow_flip:
        save_image(occ[None, None].float(), os.path.join(args.out, "occlusion_left.png"))
        save_flow_plot(model.src_init, model.src, left, os.path.join(args.out, "src_drift.png"))
    save_flow_plot(model.src, model.dst, left, os.path.join(args.out, "flow.png"))
    save_loss_curve(history, os.path.join(args.out, "loss.png"))
    mid = save_midpoint_images(model, left, right, args.out)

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
            args=vars(args),
            train_time=t_train,
        ),
        os.path.join(args.out, "result.pt"),
    )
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
