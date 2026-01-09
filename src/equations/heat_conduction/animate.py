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
