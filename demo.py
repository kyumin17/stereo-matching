"""Demo video of NeuralPassthrough sequences, shown on http://localhost:8000:

    synthesized left eye   | synthesized right eye
    ground truth left eye  | ground truth right eye

    python demo.py                                                            # all sequences, one after another
    python demo.py --scene data/neural_passthrough/synthetic/dancestudio/seed003
    python demo.py --serve-only                                               # show the last video again

The frames are synthesized in advance (same steps as eval_views.py) and saved as <out>/demo.mp4; the page plays this
file at a fixed frame rate, which is not the speed of the method.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import os
import sys
import time

import cv2
import numpy as np

from eval_views import make_renderer, synthesize
from neural_passthrough import list_sequences, load_frame, num_frames
from region_stereo import match_stereo
from utils import to_bytes

TILE = 960, 540  # size of each of the four views in the video

PAGE = """<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><title>Stereo view synthesis</title>
<style>
  html, body { margin: 0; height: 100%; background: #111; }
  video { display: block; width: 100vw; height: 100vh; object-fit: contain; }
</style></head>
<body><video src="demo.mp4" autoplay loop muted playsinline controls></video></body></html>
"""


def tile(img: np.ndarray, label: str) -> np.ndarray:
    """RGB image -> BGR tile with a label in the upper left corner."""
    out = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), TILE, interpolation=cv2.INTER_AREA)
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    cv2.rectangle(out, (0, 0), (w + 24, h + 24), (0, 0, 0), -1)
    cv2.putText(out, label, (12, h + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def quad_frame(seq: str, frame: int, args: argparse.Namespace) -> np.ndarray:
    scene = load_frame(seq, frame)
    images = to_bytes(scene["left"]), to_bytes(scene["right"])
    meshes = match_stereo(*images, ndisp=scene["calib"]["ndisp"], move=args.move, shrink=args.shrink)
    renderer = make_renderer(scene, images, meshes)
    synth = [to_bytes(synthesize(renderer, scene, t, args.fill)[0]) for t in scene["targets"]]
    gt = [to_bytes(t["image"]) for t in scene["targets"]]
    out = np.vstack([np.hstack([tile(synth[0], "Synthesized - Left eye"), tile(synth[1], "Synthesized - Right eye")]),
                     np.hstack([tile(gt[0], "Ground truth - Left eye"), tile(gt[1], "Ground truth - Right eye")])])
    out[TILE[1] - 1:TILE[1] + 1] = 255  # lines between the views
    out[:, TILE[0] - 1:TILE[0] + 1] = 255
    return out


def open_video(path: str, fps: float) -> cv2.VideoWriter:
    """H.264, which browsers can play. Windows: its own encoder, OpenCV's FFmpeg does not include one."""
    api, codec = (cv2.CAP_MSMF, "H264") if os.name == "nt" else (cv2.CAP_FFMPEG, "avc1")
    video = cv2.VideoWriter(path, api, cv2.VideoWriter_fourcc(*codec), fps, (2 * TILE[0], 2 * TILE[1]))
    if not video.isOpened():
        sys.exit("OpenCV cannot write H.264 videos here")
    return video


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # always the latest video
        super().end_headers()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene", nargs="+", help="sequence folder(s); default: all under --root")
    p.add_argument("--root", default="data/neural_passthrough")
    p.add_argument("--out", default="results/demo")
    p.add_argument("--fps", type=float, default=30.0, help="playback speed (30 frames per sequence)")
    p.add_argument("--move", choices=["region", "point", "split"], default="point", help="see eval_views.py")
    p.add_argument("--shrink", type=int, default=3, help="see eval_views.py")
    p.add_argument("--fill", choices=["none", "right", "near"], default="near", help="see eval_views.py")
    p.add_argument("--port", type=int, default=8000)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--serve-only", action="store_true", help="show the existing video")
    g.add_argument("--no-serve", action="store_true", help="only make the video")
    args = p.parse_args()

    path = os.path.join(args.out, "demo.mp4")
    if not args.serve_only:
        seqs = args.scene or list_sequences(args.root)
        if not seqs:
            sys.exit(f"no NeuralPassthrough sequences under {args.root}")
        os.makedirs(args.out, exist_ok=True)
        tmp = os.path.join(args.out, "demo_tmp.mp4")
        video = open_video(tmp, args.fps)
        for seq in seqs:
            t0, n = time.perf_counter(), num_frames(seq)
            for f in range(n):
                video.write(quad_frame(seq, f, args))
            print(f"{seq}: {n} frames in {time.perf_counter() - t0:.0f} s", flush=True)
        video.release()
        os.replace(tmp, path)
        print(f"saved {path}")
    elif not os.path.exists(path):
        sys.exit(f"{path} does not exist, run without --serve-only first")
    if args.no_serve:
        return

    with open(os.path.join(args.out, "index.html"), "w", encoding="utf-8") as f:
        f.write(PAGE)
    handler = functools.partial(Handler, directory=args.out)
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"http://localhost:{args.port}  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
