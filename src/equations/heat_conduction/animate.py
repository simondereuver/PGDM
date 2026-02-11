import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np


def animate_batch_data(
    data,
    batch_idx=0,
    channel_idx=0,
    interval=50,
    cmap="hot",
    vmin=None,
    vmax=None,
    title_prefix="Frame"
):
    """
    data: (B, S, C, H, W)
    batch_idx: which simulation to animate
    channel_idx: which channel (0=x, 1=x., 2=x..)
    """

    assert data.ndim == 5, "Expected (B,S,C,H,W)"

    B, S, C, H, W = data.shape
    assert batch_idx < B
    assert channel_idx < C

    frames = data[batch_idx, :, channel_idx]

    if vmin is None:
        vmin = np.min(frames)
    if vmax is None:
        vmax = np.max(frames)

    fig, ax = plt.subplots()
    im = ax.imshow(
        frames[0],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        animated=True
    )

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label(f"Channel {channel_idx}")

    def update(t):
        im.set_array(frames[t])
        ax.set_title(f"{title_prefix} {t}")
        return [im]

    anim = FuncAnimation(
        fig,
        update,
        frames=S,
        interval=interval,
        blit=True
    )

    plt.show()
    return anim


def animate_pair_data(
    data_a,
    data_b,
    batch_idx=0,
    channel_idx=0,
    interval=50,
    cmap="hot",
    vmin=None,
    vmax=None,
    title_a="GT",
    title_b="Pred",
):
    """
    Animate two datasets side-by-side for the same batch/channel.

    data_*: (B, S, C, H, W)
    """
    assert data_a.ndim == 5 and data_b.ndim == 5, "Expected (B,S,C,H,W)"
    assert data_a.shape == data_b.shape, "data_a and data_b must have same shape"

    B, S, C, H, W = data_a.shape
    assert batch_idx < B
    assert channel_idx < C

    frames_a = data_a[batch_idx, :, channel_idx]
    frames_b = data_b[batch_idx, :, channel_idx]

    if vmin is None:
        vmin = float(min(frames_a.min(), frames_b.min()))
    if vmax is None:
        vmax = float(max(frames_a.max(), frames_b.max()))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    im_a = ax_a.imshow(frames_a[0], cmap=cmap, vmin=vmin, vmax=vmax, animated=True)
    im_b = ax_b.imshow(frames_b[0], cmap=cmap, vmin=vmin, vmax=vmax, animated=True)

    ax_a.set_title(f"{title_a} 0")
    ax_b.set_title(f"{title_b} 0")

    cbar = fig.colorbar(im_a, ax=[ax_a, ax_b], shrink=0.85)
    cbar.set_label(f"Channel {channel_idx}")

    def update(t):
        im_a.set_array(frames_a[t])
        im_b.set_array(frames_b[t])
        ax_a.set_title(f"{title_a} {t}")
        ax_b.set_title(f"{title_b} {t}")
        return [im_a, im_b]

    anim = FuncAnimation(
        fig,
        update,
        frames=S,
        interval=interval,
        blit=True,
    )

    plt.show()
    return anim
