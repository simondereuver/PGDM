# src/equations/heat_conduction/params.py
import numpy as np

from src.equations.heat_conduction.solver import (
    generate_heat_conduction_data,
    make_gaussian_blob,
    reconstruct_from_flux_faces
)
from src.equations.heat_conduction.solver import make_uniform_disk_blob

# GLOBAL DATASET STABILITY RULES
K_MIN_ALLOWED = 5.0
K_MAX_ALLOWED = 50.0   # cap conductivity so dt can be global and stable
DT_SAFETY = 0.8        # safety factor for dt scheme

def compute_dt_global(dx: float, k_max_allowed: float = K_MAX_ALLOWED) -> float:
    """
    Global dt chosen for stability of explicit scheme using the worst-case conductivity.
        dt = 0.8 * (dx^2 / (8 * k_max))
    but now k_max is fixed to k_max_allowed for all samples.
    """
    return float(DT_SAFETY * (dx**2 / (8.0 * float(k_max_allowed))))

def _make_patchy_k(
    rng: np.random.Generator,
    Ny: int,
    Nx: int,
    *,
    base_k: float,
    n_patches_y: int = 2,
    n_patches_x: int = 2,
    mult_range: tuple[float, float] = (0.4, 2.5),
    jitter: bool = True,
) -> np.ndarray:
    """
    Piecewise-constant patchy conductivity field.
    Safe for solver because final k is clipped into [K_MIN_ALLOWED, K_MAX_ALLOWED].
    """
    k = np.ones((Ny, Nx), dtype=np.float32) * float(base_k)

    # patch boundaries
    # optionally jitter boundaries a bit so patches aren't always identical shapes
    ys = np.linspace(0, Ny, n_patches_y + 1, dtype=int)
    xs = np.linspace(0, Nx, n_patches_x + 1, dtype=int)

    if jitter and n_patches_y > 1:
        for i in range(1, n_patches_y):
            ys[i] = int(np.clip(ys[i] + rng.integers(-Ny // 16, Ny // 16 + 1), 1, Ny - 1))
        ys = np.sort(ys)
    if jitter and n_patches_x > 1:
        for i in range(1, n_patches_x):
            xs[i] = int(np.clip(xs[i] + rng.integers(-Nx // 16, Nx // 16 + 1), 1, Nx - 1))
        xs = np.sort(xs)

    # apply per-patch multiplicative factors
    for py in range(n_patches_y):
        for px in range(n_patches_x):
            y0, y1 = ys[py], ys[py + 1]
            x0, x1 = xs[px], xs[px + 1]
            mult = float(rng.uniform(*mult_range))
            k[y0:y1, x0:x1] *= mult

    return k.astype(np.float32)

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
    source_power_range=(500.0, 1000.0), #renamed from init_heat_range
    base_k_range=(K_MIN_ALLOWED, K_MAX_ALLOWED),
    base_temp_range=(0.0, 50.0),
    r_pix_range=(30, 50),
    # k patches
    k_patch_mode: str = "patches",              # "patches" or "uniform"
    n_k_patches=(2, 2),                         # (py, px)
    k_mult_range=(0.4, 2.5),
):
    """
    Random sampling version:
      - blob ALWAYS centered
      - radius varies
      - blob SUM-normalized -> source_power is total power per unit time
      - conductivity can be patchy (piecewise constant) but always clipped for stability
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

        # --- Source power (total power per unit time) ---
        params["source_power"] = float(rng.uniform(*source_power_range))

        # --- Constant source over full duration ---
        params["source_time_mode"] = "constant"
        params["source_continuous"] = True

        # --- Blob position + size ---
        #params["source_pos_xy"] = (cx, cy)

        # --- Vary blob size ---
        #r = float(rng.uniform(*r_pix_range))
        #params["blob_radius_pix"] = r

        # --- Blob geometry: uniform disk, centered ---
        #blob_mask = make_uniform_disk_blob(Nx, Ny, cx, cy, r_pix=r).astype(np.float32)  # (Ny,Nx) 0/1
        #params["blob_mask"] = blob_mask  # for conditioning (geometry/position/size)

        # --- Solver blob should be SUM-normalized (so source_power is total power) ---
        #blob_norm = blob_mask / (float(blob_mask.sum()) + 1e-12)
        #params["_source_blob"] = blob_norm.astype(np.float32)

        # --- Blob position + size ---
        # sample radius first
        r = float(rng.uniform(*r_pix_range))
        params["blob_radius_pix"] = r

        # choose a random center that keeps disk inside bounds
        margin = int(np.ceil(r)) + 1
        if (Nx - 2 * margin) > 0 and (Ny - 2 * margin) > 0:
            cx = int(rng.integers(margin, Nx - margin))
            cy = int(rng.integers(margin, Ny - margin))
        else:
            # fallback (if radius too big)
            cx = int(Nx // 2)
            cy = int(Ny // 2)

        params["source_pos_xy"] = (cx, cy)

        # --- Blob geometry: uniform disk ---
        blob_mask = make_uniform_disk_blob(Nx, Ny, cx, cy, r_pix=r).astype(np.float32)
        params["blob_mask"] = blob_mask

        # --- Solver blob should be SUM-normalized ---
        blob_norm = blob_mask / (float(blob_mask.sum()) + 1e-12)
        params["_source_blob"] = blob_norm.astype(np.float32)

        # (optional but recommended) keep blob_norm explicitly for conditioning too
        params["blob_norm"] = params["_source_blob"]

        # --- Conductivity field ---
        base_k = float(rng.uniform(*base_k_range))
        if k_patch_mode == "uniform":
            k = np.ones((Ny, Nx), dtype=np.float32) * base_k
        elif k_patch_mode == "patches":
            py, px = int(n_k_patches[0]), int(n_k_patches[1])
            k = _make_patchy_k(
                rng, Ny, Nx,
                base_k=base_k,
                n_patches_y=py,
                n_patches_x=px,
                mult_range=k_mult_range,
                jitter=True,
            )
        else:
            raise ValueError(f"Unknown k_patch_mode={k_patch_mode}")
        #print(k)

        k = np.clip(k, K_MIN_ALLOWED, K_MAX_ALLOWED).astype(np.float32)
        params["k"] = k

        # --- Initial temperature ---
        base_temp = float(rng.uniform(*base_temp_range))
        params["temp"] = (np.ones((Ny, Nx), dtype=np.float32) * base_temp).astype(np.float32)

        # --- dt (global, stable for max k) ---
        params["dt"] = float(dt_global)
        params["save_every"] = int(save_every)
        params["dt_saved"] = float(dt_saved_global)
        params["seed"] = int(rng.integers(0, 2**31 - 1))

        # Optional metadata for conditioning normalization
        params["source_power_max"] = float(source_power_range[1])
        params["r_pix_minmax"] = (float(r_pix_range[0]), float(r_pix_range[1]))

        params_list.append(params)

    if return_flux:
        data, _, flux = generate_heat_conduction_data(
            params_list,
            time_steps=time_steps,
            return_flux=True,
            return_flux_faces=True,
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
    # Generate one sample and return the saved FACE fluxes
    ##IF PERFECT RECONSTRUCTION IS REQUIRED, USE SAVE_EVERY = 1
    data, flux_faces, params_list = generate_new_heat_data(
        128, 128,
        max_samples=1,
        time_steps=32,
        save_every=128,
        return_flux=True,
        return_params=True,
    )

    # Shapes
    B, T, _, Ny, Nx = flux_faces.shape

    # Use zero initial temperature as requested
    T0 = np.ones((B, Ny, Nx), dtype=np.float32) * 46.75362

    # Global saved-step dt and dx
    dt_saved = float(params_list[0]["dt_saved"])
    dx = float(params_list[0]["dx"])

    # Rebuild the saved source term: source[b, t, y, x]
    source = np.zeros((B, T, Ny, Nx), dtype=np.float32)
    for b, params in enumerate(params_list):
        a_out = params["_a_out"].astype(np.float32)          # (T,)
        blob = params["_source_blob"].astype(np.float32)     # (Ny, Nx)
        source_power = float(params["source_power"])

        # source at saved resolution
        source[b] = (source_power * a_out[:, None, None]) * blob[None, :, :]

    # Reconstruct temperature from face fluxes
    recon = reconstruct_from_flux_faces(
        flux_faces=flux_faces,
        T0=T0,
        dt=dt_saved,
        dx=dx,
        source=source,
        bc="neumann",
    )

    print("data shape :", data.shape)        # (B, T, 3, Ny, Nx)
    print("flux shape :", flux_faces.shape)  # (B, T, 4, Ny, Nx)
    print("recon shape:", recon.shape)       # (B, T, 3, Ny, Nx)

    # Compare reconstructed temperature to generated temperature channel
    temp_true = data[:, :, 0]
    temp_recon = recon[:, :, 0]
    print(temp_true)
    print(temp_recon)
    mae = np.mean(np.abs(temp_true - temp_recon))
    rmse = np.sqrt(np.mean((temp_true - temp_recon) ** 2))

    print(f"Temperature MAE : {mae:.6f}")
    print(f"Temperature RMSE: {rmse:.6f}")

    ## Optional: animate reconstruction
    #animate_heat_data(recon, params_list[0], batch_index=0, channel=0)