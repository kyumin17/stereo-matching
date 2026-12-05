"""Redraw mesh_right.png of an existing result folder on top of the warped Left image (no training).

Usage:
    python rerender_mesh.py box_10_feature [other_result_dir ...]
"""

import os
import sys

import torch

from piecewise_affine import triangle_flipped, warp_by_mesh
from utils import load_image, save_mesh_overlay


def main(out_dir: str) -> None:
    r = torch.load(os.path.join(out_dir, "result.pt"))
    a = r["args"]
    left = load_image(a["left"], a.get("max_side"))
    ra = {}
    if a.get("allow_flip"):
        disp = r["dst"] - r["src"]
        order = a.get("depth_order", "disparity")
        depth = -disp[:, 0] if order == "disparity" else disp[:, 0] if order == "neg-disparity" else disp.norm(dim=-1)
        ra = dict(depth=depth, skip=triangle_flipped(r["src"], r["dst"], r["tris"]))
    warped, _ = warp_by_mesh(left, r["src"], r["dst"], r["tris"], **ra)
    save_mesh_overlay(warped, r["dst"], r["tris"], os.path.join(out_dir, "mesh_right.png"), highlight=ra.get("skip"))
    print(f"{out_dir}: mesh_right.png redrawn on warped Left ({a['left']})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in sys.argv[1:]:
        main(d)
