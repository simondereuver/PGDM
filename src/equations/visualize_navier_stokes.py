# visualize.py
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

def overlay_obstacle(ax, mask: np.ndarray, alpha: float = 0.35) -> None:
    """
    mask: (H,W) bool, True inside obstacle
    """
    ax.imshow(mask.astype(float), origin="lower", cmap="gray", alpha=alpha)


def vorticity(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
    dvdx = np.zeros_like(v)
    dudy = np.zeros_like(u)

    dvdx[:, 1:-1] = (v[:, 2:] - v[:, :-2]) / (2.0 * dx)
    dudy[1:-1, :] = (u[2:, :] - u[:-2, :]) / (2.0 * dy)

    dvdx[:, 0] = (v[:, 1] - v[:, 0]) / dx
    dvdx[:, -1] = (v[:, -1] - v[:, -2]) / dx
    dudy[0, :] = (u[1, :] - u[0, :]) / dy
    dudy[-1, :] = (u[-1, :] - u[-2, :]) / dy

    return dvdx - dudy


def plot_snapshot(sim: dict, t: int = -1) -> None:
    U = sim["u"]
    P = sim["p"]
    mask = sim["mask"].astype(bool)
    dx = float(sim["dx"])
    dy = float(sim["dy"])

    u = U[t, ..., 0]
    v = U[t, ..., 1]
    p = P[t]
    speed = np.sqrt(u * u + v * v)
    w = vorticity(u, v, dx, dy)

    fig, axs = plt.subplots(2, 2, figsize=(12, 7))
    im0 = axs[0, 0].imshow(speed, origin="lower")
    axs[0, 0].set_title("Speed")
    fig.colorbar(im0, ax=axs[0, 0], fraction=0.046)

    im1 = axs[0, 1].imshow(p, origin="lower")
    axs[0, 1].set_title("Pressure")
    fig.colorbar(im1, ax=axs[0, 1], fraction=0.046)

    im2 = axs[1, 0].imshow(w, origin="lower")
    axs[1, 0].set_title("Vorticity")
    fig.colorbar(im2, ax=axs[1, 0], fraction=0.046)

    axs[1, 1].imshow(mask, origin="lower")
    axs[1, 1].set_title("Obstacle mask")

    plt.tight_layout()
    plt.show()


def animate_vorticity(sim: dict, stride: int = 5, save_path: str | None = None) -> None:
    U = sim["u"]
    dx = float(sim["dx"])
    dy = float(sim["dy"])

    frames = list(range(0, U.shape[0], stride))

    fig, ax = plt.subplots(figsize=(7, 3))
    u0 = U[frames[0], ..., 0]
    v0 = U[frames[0], ..., 1]
    w0 = vorticity(u0, v0, dx, dy)
    W = []
    for t in frames:
        u = U[t, ..., 0]; v = U[t, ..., 1]
        W.append(vorticity(u, v, dx, dy))
    W = np.stack(W, axis=0)
    vmin = float(np.percentile(W, 2))
    vmax = float(np.percentile(W, 98))
    im = ax.imshow(w0, origin="lower", vmin=vmin, vmax=vmax, cmap="coolwarm")
    ax.set_title("Vorticity (animated)")
    plt.colorbar(im, ax=ax, fraction=0.046)

    def update(i: int):
        t = frames[i]
        u = U[t, ..., 0]
        v = U[t, ..., 1]
        w = vorticity(u, v, dx, dy)
        im.set_data(w)
        ax.set_xlabel(f"t = {t}")
        return (im,)

    ani = FuncAnimation(fig, update, frames=len(frames), interval=50, blit=True)

    if save_path:
        # Needs ffmpeg for mp4 or pillow for gif depending on extension
        ani.save(save_path)
    plt.show()

def plot_force_magnitude(f: np.ndarray, t: int = -1, title: str = "Force magnitude |f|") -> None:
    """
    f: (T,H,W,2) or (H,W,2)
    """
    if f.ndim == 4:
        fx = f[t, ..., 0]
        fy = f[t, ..., 1]
    elif f.ndim == 3:
        fx = f[..., 0]
        fy = f[..., 1]
    else:
        raise ValueError("f must be (T,H,W,2) or (H,W,2)")

    mag = np.sqrt(fx * fx + fy * fy)

    fig, ax = plt.subplots(figsize=(7, 3))
    im = ax.imshow(mag, origin="lower", cmap="coolwarm")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, label="|f|")
    plt.tight_layout()
    plt.show()


def plot_force_field_quiver(
    f: np.ndarray,
    t: int = -1,
    stride: int = 8,
    eps: float = 1e-12,
    title: str = "Force field (direction + magnitude color)",
    mask: np.ndarray | None = None,
) -> None:
    """
    Colored quiver with constant arrow length:
      - direction from (fx, fy)
      - color from |f|
      - arrow length constant (vectors normalized)
    Optional mask: (H,W) bool, True means obstacle; we hide arrows there.
    """
    if f.ndim == 4:
        fx = f[t, ..., 0]
        fy = f[t, ..., 1]
    elif f.ndim == 3:
        fx = f[..., 0]
        fy = f[..., 1]
    else:
        raise ValueError("f must be (T,H,W,2) or (H,W,2)")

    mag = np.sqrt(fx * fx + fy * fy)

    # Downsample
    fx_s = fx[::stride, ::stride]
    fy_s = fy[::stride, ::stride]
    mag_s = mag[::stride, ::stride]

    # Optional mask downsample
    if mask is not None:
        m = mask[::stride, ::stride].astype(bool)
    else:
        m = None

    # Normalize for constant length arrows
    norm = np.sqrt(fx_s * fx_s + fy_s * fy_s) + eps
    ux = fx_s / norm
    uy = fy_s / norm

    if m is not None:
        ux = np.where(m, np.nan, ux)
        uy = np.where(m, np.nan, uy)
        mag_s = np.where(m, np.nan, mag_s)

    Hs, Ws = fx_s.shape
    X, Y = np.meshgrid(np.arange(Ws), np.arange(Hs))

    fig, ax = plt.subplots(figsize=(7, 3))
    q = ax.quiver(
        X, Y, ux, uy, mag_s,
        cmap="coolwarm",          # blue->red
        angles="xy",
        scale_units="xy",
        scale=1.0,
        pivot="mid",
    )
    ax.set_title(title)
    ax.set_aspect("equal")
    plt.colorbar(q, ax=ax, fraction=0.046, label="|f|")
    plt.tight_layout()
    plt.show()


def animate_force_field(
    f: np.ndarray,  # (T,H,W,2)
    stride: int = 8,
    frame_stride: int = 10,
    eps: float = 1e-12,
    save_path: str | None = None,
    mask: np.ndarray | None = None,
) -> None:
    """
    Animated colored quiver. Uses a fixed color scale based on percentiles.
    """
    if f.ndim != 4:
        raise ValueError("f must be (T,H,W,2)")

    T = f.shape[0]
    frames = list(range(0, T, frame_stride))

    mag_all = np.sqrt(f[..., 0] ** 2 + f[..., 1] ** 2)
    vmin = float(np.percentile(mag_all, 25))
    vmax = float(np.percentile(mag_all, 75))

    def frame_data(tidx: int):
        fx = f[tidx, ..., 0]
        fy = f[tidx, ..., 1]
        mag = np.sqrt(fx * fx + fy * fy)

        fx_s = fx[::stride, ::stride]
        fy_s = fy[::stride, ::stride]
        mag_s = mag[::stride, ::stride]

        norm = np.sqrt(fx_s * fx_s + fy_s * fy_s) + eps
        ux = fx_s / norm
        uy = fy_s / norm

        if mask is not None:
            m = mask[::stride, ::stride].astype(bool)
            ux = np.where(m, np.nan, ux)
            uy = np.where(m, np.nan, uy)
            mag_s = np.where(m, np.nan, mag_s)

        return ux, uy, mag_s

    ux0, uy0, mag0 = frame_data(frames[0])
    Hs, Ws = ux0.shape
    X, Y = np.meshgrid(np.arange(Ws), np.arange(Hs))

    fig, ax = plt.subplots(figsize=(7, 3))
    q = ax.quiver(
        X, Y, ux0, uy0, mag0,
        cmap="coolwarm",
        angles="xy",
        scale_units="xy",
        scale=1.0,
        pivot="mid",
    )
    q.set_clim(vmin, vmax)
    ax.set_title("Force field (animated)")
    plt.colorbar(q, ax=ax, fraction=0.046, label="|f|")

    def update(i: int):
        tidx = frames[i]
        ux, uy, mag_s = frame_data(tidx)
        q.set_UVC(ux, uy, mag_s)
        ax.set_xlabel(f"t = {tidx}")
        return (q,)

    ani = FuncAnimation(fig, update, frames=len(frames), interval=50, blit=False)

    if save_path:
        ani.save(save_path)
    plt.show()
