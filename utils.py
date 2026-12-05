from __future__ import annotations

import math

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


def sigma_schedule(epoch: int, num_epochs: int, sigma_start: float, sigma_end: float, mode: str = "exp") -> float:
    """Blur strength for a given epoch; decreases from sigma_start to sigma_end."""
    if num_epochs <= 1:
        return sigma_end
    t = epoch / (num_epochs - 1)
    if mode == "linear":
        return sigma_start + (sigma_end - sigma_start) * t
    if mode == "exp":
        lo = max(sigma_end, 1e-3)
        s = sigma_start * (lo / sigma_start) ** t
        return 0.0 if (sigma_end <= 0 and epoch == num_epochs - 1) else s
    raise ValueError(f"unknown schedule: {mode}")


# ---------------- visualization ----------------
def save_mesh_overlay(
    img: torch.Tensor, points: torch.Tensor, tris: torch.Tensor, path: str, color="lime",
    highlight: torch.Tensor | None = None, highlight_color="red",
) -> None:
    """Draw the mesh on the image. ``highlight``: optional (T,) bool, triangles drawn in ``highlight_color``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = img[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    pts = points.detach().reshape(-1, 2).cpu().numpy()
    H, W = arr.shape[:2]
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(arr)
    t = tris.cpu().numpy()
    if highlight is not None and bool(highlight.any()):
        hl = highlight.cpu().numpy().astype(bool)
        ax.tripcolor(pts[:, 0], pts[:, 1], t[hl], facecolors=np.ones(hl.sum()), cmap="Reds", vmin=0, vmax=1.5,
                     alpha=0.35, edgecolors="none")
        ax.triplot(pts[:, 0], pts[:, 1], t[~hl], color=color, linewidth=0.6)
        ax.triplot(pts[:, 0], pts[:, 1], t[hl], color=highlight_color, linewidth=0.8)
    else:
        ax.triplot(pts[:, 0], pts[:, 1], t, color=color, linewidth=0.6)
    ax.plot(pts[:, 0], pts[:, 1], "o", color="red", markersize=2)
    ax.set_xlim(0, W - 1)
    ax.set_ylim(H - 1, 0)
    ax.axis("off")
    fig.savefig(path)
    plt.close(fig)


def save_flow_plot(src: torch.Tensor, dst: torch.Tensor, img: torch.Tensor, path: str) -> None:
    """Quiver plot of control-point displacement (dst - src) on top of the Left image."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = img[0].detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    s = src.detach().reshape(-1, 2).cpu().numpy()
    d = dst.detach().reshape(-1, 2).cpu().numpy() - s
    H, W = arr.shape[:2]
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(arr)
    ax.quiver(s[:, 0], s[:, 1], d[:, 0], d[:, 1], color="yellow", angles="xy", scale_units="xy", scale=1, width=0.003)
    ax.set_xlim(0, W - 1)
    ax.set_ylim(H - 1, 0)
    ax.axis("off")
    fig.savefig(path)
    plt.close(fig)


def save_loss_curve(history: list[dict], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    it = [h["iter"] for h in history]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(it, [h["photo"] for h in history], label="photometric")
    ax1.set_xlabel("iteration")
    ax1.set_ylabel("photometric loss")
    ax1.set_yscale("log")
    ax2 = ax1.twinx()
    ax2.plot(it, [h["sigma"] for h in history], color="tab:orange", label="blur sigma")
    ax2.set_ylabel("blur sigma")
    fig.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
