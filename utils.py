from __future__ import annotations

import ctypes
import math
import os
import platform
import shutil
import subprocess
import sys
import threading

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


# ---------------- image I/O ----------------
def load_image(path: str, max_side: int | None = None) -> torch.Tensor:
    """Load an RGB image as (1, 3, H, W) float tensor in [0, 1]."""
    img = Image.open(path).convert("RGB")
    if max_side is not None and max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)[None].contiguous()


def to_bytes(img: torch.Tensor) -> np.ndarray:
    """(1, 3, H, W) in [0, 1] -> (H, W, 3) uint8."""
    return (img[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).contiguous().numpy()


def save_image(t: torch.Tensor, path: str) -> None:
    """Save (1, C, H, W) or (C, H, W) tensor in [0, 1]."""
    if t.dim() == 4:
        t = t[0]
    arr = (t.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    if arr.shape[2] == 1:
        arr = arr[..., 0]
    Image.fromarray(arr).save(path)


# ---------------- Gaussian blur ----------------
def gaussian_kernel1d(sigma: float, device=None, dtype=torch.float32) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def gaussian_blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur on (B, C, H, W). sigma <= 0 returns the input unchanged."""
    if sigma <= 0:
        return img
    B, C, H, W = img.shape
    k = gaussian_kernel1d(sigma, img.device, img.dtype)
    r = k.numel() // 2
    # reflect padding requires pad < dim; fall back to replicate for very large sigma
    mode = "reflect" if r < min(H, W) else "replicate"
    kx = k.view(1, 1, 1, -1).expand(C, 1, 1, -1)
    ky = k.view(1, 1, -1, 1).expand(C, 1, -1, 1)
    out = F.conv2d(F.pad(img, (r, r, 0, 0), mode=mode), kx, groups=C)
    out = F.conv2d(F.pad(out, (0, 0, r, r), mode=mode), ky, groups=C)
    return out


# ---------------- C++ ----------------
_compiling = threading.Lock()


def load_cpp(name: str) -> ctypes.CDLL:
    """<name>.cpp of this folder as a shared library next to it, (re)compiled if missing or older than the source."""
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
    source, lib_path = base + ".cpp", base + (".dll" if os.name == "nt" else f".{sys.platform}.so")
    with _compiling:
        if not os.path.exists(lib_path) or os.path.getmtime(lib_path) < os.path.getmtime(source):
            cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
            if cxx is None:
                raise RuntimeError(f"{name}.cpp needs a C++17 compiler: install g++ or clang++ (Windows: MinGW-w64), "
                                   "or set CXX to its path")
            tmp = f"{lib_path}.{os.getpid()}.tmp"  # so that processes started together do not load a half written file
            flags = ["-static"] if os.name == "nt" else ["-fPIC", "-pthread"]  # Windows: no dependency on the MinGW DLLs
            if platform.machine().lower() in ("amd64", "x86_64"):
                flags.append("-mpopcnt")
            res = subprocess.run([cxx, "-std=c++17", "-O3", "-shared", *flags, source, "-o", tmp],
                                 capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(f"could not compile {source} with {cxx}:\n{res.stderr}")
            os.replace(tmp, lib_path)
    return ctypes.CDLL(lib_path)
