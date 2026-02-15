# src/equations/heat_conduction/params.py
import numpy as np

from src.equations.heat_conduction.solver import (
    generate_heat_conduction_data,
    make_gaussian_blob,
)
from src.equations.heat_conduction.solver import make_uniform_disk_blob

# GLOBAL DATASET STABILITY RULES
K_MIN_ALLOWED = 5.0
K_MAX_ALLOWED = 50.0   # cap conductivity so dt can be global and stable
DT_SAFETY = 0.8        # safety factor for dt scheme

def compute_dt_global(dx: float, k_max_allowed: float = K_MAX_ALLOWED) -> float:
    """
    Global dt chosen for stability of explicit scheme using the worst-case conductivity.
    Matches your previous formula:
        dt = 0.8 * (dx^2 / (8 * k_max))
    but now k_max is fixed to k_max_allowed for all samples.
    """
    return float(DT_SAFETY * (dx**2 / (8.0 * float(k_max_allowed))))

def generate_new_heat_data(
    Nx,
    Ny,
    dx=1.0,
    max_samples=1,
    save_every: int = 4,
    time_steps: int = 32,
    return_params: bool = False,
    return_flux: bool = False,
    seed: int = 0,
    # sampling ranges
    init_heat_range=(100.0, 500.0),
    base_k_range=(K_MIN_ALLOWED, K_MAX_ALLOWED),
    base_temp_range=(0.0, 50.0),
    r_pix_range=(6.0, 18.0),
    allow_k_blob: bool = True,
):
    """
    Random sampling version:
      - blob ALWAYS centered
      - radius varies
      - blob normalized by sum => init_heat = total power per unit time
      - heterogeneous k still supported
    """

    dx = float(dx)
    dt_global = compute_dt_global(dx, K_MAX_ALLOWED)
    dt_saved_global = dt_global * int(save_every)

    rng = np.random.default_rng(seed)
    params_list = []

    cx = int(Nx // 2)
    cy = int(Ny // 2)

    for _ in range(int(max_samples)):
        params = {}
        params["Nx"] = int(Nx)
        params["Ny"] = int(Ny)
        params["dx"] = float(dx)

        # --- Random init heat (total power per unit time) ---
        params["init_heat"] = float(rng.uniform(*init_heat_range))

        # --- Always continuous / constant if that’s what you want ---
        params["source_time_mode"] = "constant"
        params["source_continuous"] = True

        # --- Always centered ---
        params["source_pos"] = (cx, cy)

        # --- Vary blob size ---
        r = float(rng.uniform(*r_pix_range))
        params["source_sigma_pix"] = r  # keep your naming, even though it's radius now

        # --- k field (heterogeneous) ---
        base_k = float(rng.uniform(*base_k_range))
        k = np.ones((Ny, Nx), dtype=np.float32) * base_k  # NOTE: (Ny,Nx)

        if allow_k_blob and rng.random() < 0.7:
            y0 = int(rng.integers(10, max(11, Ny - 20)))
            x0 = int(rng.integers(10, max(11, Nx - 20)))
            h = int(rng.integers(5, 25))
            w = int(rng.integers(5, 25))
            y1 = min(Ny, y0 + h)
            x1 = min(Nx, x0 + w)
            k[y0:y1, x0:x1] *= float(rng.uniform(0.2, 3.0))

        k = np.clip(k, K_MIN_ALLOWED, K_MAX_ALLOWED).astype(np.float32)
        params["k"] = k

        # --- initial temperature ---
        base_temp = float(rng.uniform(*base_temp_range))
        params["temp"] = (np.ones((Ny, Nx), dtype=np.float32) * base_temp).astype(np.float32)

        # --- dt (global) ---
        params["dt"] = float(dt_global)
        params["save_every"] = int(save_every)
        params["dt_saved"] = float(dt_saved_global)
        params["seed"] = int(rng.integers(0, 2**31 - 1))

        # --- source blob: uniform disk, centered, SUM-normalized ---
        blob = make_uniform_disk_blob(Nx, Ny, cx, cy, r_pix=r).astype(np.float32)
        blob = blob / (float(blob.sum()) + 1e-12)   # <<<<<< THE IMPORTANT LINE
        params["_source_blob"] = blob

        params_list.append(params)

    if return_flux:
        data, flux = generate_heat_conduction_data(
            params_list,
            time_steps=time_steps,
            return_flux=True,
            save_every=save_every,
        )
        if return_params:
            return data, flux, params_list
        return data, flux

    data = generate_heat_conduction_data(
        params_list,
        time_steps=time_steps,
        save_every=save_every,
    )
    if return_params:
        return data, params_list
    return data


import time
import matplotlib.pyplot as plt
import numpy as np

def animate_heat_data(
    data,
    params,
    flux=None,
    batch_index=0,
    channel=0,
    cmap="inferno",
    vmin=None,
    vmax=None,
):
    """
    Real-time animation of heat solver output.

    data: (B, T, 3, Ny, Nx)
    flux: optional (B, T, 2, Ny, Nx)
    params: params_list[b]
    channel:
        0 = T
        1 = T_dot
        2 = T_ddot
    """

    dt_saved = float(params["dt_saved"])
    frames = data.shape[1]

    field = data[batch_index, :, channel]

    if vmin is None:
        vmin = np.min(field)
    if vmax is None:
        vmax = np.max(field)

    plt.ion()
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(field[0], cmap=cmap, vmin=vmin, vmax=vmax)
    cb = plt.colorbar(im, ax=ax)
    ax.set_title("t = 0")

    if flux is not None:
        skip = max(1, field.shape[-1] // 32)
        y, x = np.mgrid[0:field.shape[-2]:skip,
                        0:field.shape[-1]:skip]
        qx = flux[batch_index, 0, 0, ::skip, ::skip]
        qy = flux[batch_index, 0, 1, ::skip, ::skip]
        quiv = ax.quiver(x, y, qx, qy, color="cyan", scale=50)

    for t in range(frames):
        start = time.time()

        im.set_data(field[t])
        ax.set_title(f"t = {t * dt_saved:.3f}")

        if flux is not None:
            qx = flux[batch_index, t, 0, ::skip, ::skip]
            qy = flux[batch_index, t, 1, ::skip, ::skip]
            quiv.set_UVC(qx, qy)

        fig.canvas.draw()
        fig.canvas.flush_events()

        # real-time pacing
        elapsed = time.time() - start
        sleep = max(0.0, dt_saved - elapsed)
        time.sleep(sleep)

    plt.ioff()
    plt.show()

if __name__ == "__main__":
    data, flux, params_list = generate_new_heat_data(
        128, 128,
        max_samples=1,
        time_steps=32,
        save_every=128,
        return_flux=True,
        return_params=True,
    )

    animate_heat_data(
        data=data,
        flux=flux,
        params=params_list[0],
        channel=0,   # temperature
    )