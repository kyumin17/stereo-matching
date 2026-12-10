"""NeuralPassthrough (Meta, SIGGRAPH 2022) synthetic test set: stereo cameras + ground-truth eye views.

    <root>/synthetic/{dancestudio,electronicroom}/seed00{0..4}/{cam000,cam001,eye000,eye001}/rgb_frame.00NN.png
    <root>/real/...    captured with the headset prototype, no ground truth (not loaded here)

Geometry (test_synthetic.py of the official code; meters there, mm here): parallel pinhole cameras, 1280x720, 90 deg
horizontal field of view. World frame = Left camera: x right, y down, z forward.
    cam000 = Left (0, 0, 0)          eye000 = left eye  (20, 0, -93)
    cam001 = Right (100, 0, 0)       eye001 = right eye (80, 0, -93)      i.e. 93 mm behind the cameras
There is no ground-truth depth. The images are already rectified.

Download (2 GB):
    python neural_passthrough.py download --dest data/neural_passthrough
"""

from __future__ import annotations

import argparse
import os
import zipfile

import numpy as np

from middlebury import _open_url
from utils import load_image

URL = "https://media.githubusercontent.com/media/facebookresearch/NeuralPassthrough/main/data/test.zip"
WIDTH, HEIGHT, FOV_X = 1280, 720, 90.0
BASELINE = 100.0
NDISP = 192  # disparity range to search (not given by the dataset): objects down to 1/3 m
EYES = {"eye000": (20.0, 0.0, -93.0), "eye001": (80.0, 0.0, -93.0)}


def intrinsics() -> np.ndarray:
    f = WIDTH / 2 / np.tan(np.deg2rad(FOV_X / 2))
    return np.array([[f, 0, WIDTH / 2], [0, f, HEIGHT / 2], [0, 0, 1]])  # principal point as in the official code


def is_sequence(path: str) -> bool:
    return all(os.path.isdir(os.path.join(path, d)) for d in ("cam000", "cam001", *EYES))


def list_sequences(root: str) -> list[str]:
    """Sequence folders (…/synthetic/<scene>/seed00N) under ``root``, sorted."""
    return sorted(d for d, _, _ in os.walk(root) if is_sequence(d))


def num_frames(seq_dir: str) -> int:
    return len([f for f in os.listdir(os.path.join(seq_dir, "cam000")) if f.endswith(".png")])


def load_frame(seq_dir: str, frame: int = 0, max_side: int | None = None, read=load_image) -> dict:
    """One time step of a sequence. Returns dict with
        left, right   (1, 3, H, W) float tensors in [0, 1]
        targets       list of dict(name, image (1, 3, H, W), K (3, 3) unscaled, centre (3,) mm): the two eyes
        calib         like middlebury's (cam0, cam1, doffs = 0, baseline mm, width, height, ndisp = NDISP)
        scale         resized width / original width
        name          e.g. dancestudio_seed000_f0000
    read: (path, max_side) -> image; another one can return the images in another form.
    """
    load = lambda d: read(os.path.join(seq_dir, d, f"rgb_frame.{frame:04d}.png"), max_side)  # noqa: E731
    left, right = load("cam000"), load("cam001")
    K = intrinsics()
    parts = os.path.normpath(seq_dir).split(os.sep)
    return dict(
        name=f"{parts[-2]}_{parts[-1]}_f{frame:04d}",
        left=left,
        right=right,
        targets=[dict(name=n, image=load(n), K=K, centre=np.array(c)) for n, c in EYES.items()],
        calib=dict(cam0=K, cam1=K, doffs=0.0, baseline=BASELINE, width=WIDTH, height=HEIGHT, ndisp=NDISP),
        scale=left.shape[-1] / WIDTH,
    )


def download(dest: str) -> None:
    os.makedirs(dest, exist_ok=True)
    zpath = os.path.join(dest, "test.zip")
    print(f"downloading {URL}", flush=True)
    with _open_url(URL) as r, open(zpath, "wb") as f:
        total, done = int(r.headers["Content-Length"]), 0
        while chunk := r.read(1 << 22):
            f.write(chunk)
            done += len(chunk)
    if done != total:
        raise IOError(f"incomplete download: {done} of {total} bytes")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(dest)
    os.remove(zpath)
    for d in ("synthetic", "real"):  # drop the archive's top folder "test/"
        os.replace(os.path.join(dest, "test", d), os.path.join(dest, d))
    os.rmdir(os.path.join(dest, "test"))
    print(f"extracted to {dest}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["download", "info"])
    p.add_argument("--dest", default="data/neural_passthrough")
    a = p.parse_args()
    if a.cmd == "download":
        download(a.dest)
    for s in list_sequences(a.dest):
        print(s, num_frames(s), "frames")
