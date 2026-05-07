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
    source_power_range=(500.0, 1000.0),
    base_k_range=(K_MIN_ALLOWED, K_MAX_ALLOWED),
    base_temp_range=(0.0, 50.0),
    r_pix_range=(30, 50),
    # k patches
    k_patch_mode: str = "patches", # "patches" or "uniform"
    n_k_patches=(2, 2),
    k_mult_range=(0.4, 2.5),
):
    """
      - blob ALWAYS centered
      - radius varies
      - blob SUM-normalized -> source_power is total power per unit time
      - conductivity can be patchy (piecewise constant)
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

        params["source_power"] = float(rng.uniform(*source_power_range))

        params["source_time_mode"] = "constant"
        params["source_continuous"] = True

        #Blob position + size
        r = float(rng.uniform(*r_pix_range))
        params["blob_radius_pix"] = r

        margin = int(np.ceil(r)) + 1
        if (Nx - 2 * margin) > 0 and (Ny - 2 * margin) > 0:
            cx = int(rng.integers(margin, Nx - margin))
            cy = int(rng.integers(margin, Ny - margin))
        else:
            # fallback (if radius too large)
            cx = int(Nx // 2)
            cy = int(Ny // 2)

        params["source_pos_xy"] = (cx, cy)

        blob_mask = make_uniform_disk_blob(Nx, Ny, cx, cy, r_pix=r).astype(np.float32)
        params["blob_mask"] = blob_mask

        #Solver blob SUM-normalized
        blob_norm = blob_mask / (float(blob_mask.sum()) + 1e-12)
        params["_source_blob"] = blob_norm.astype(np.float32)

        params["blob_norm"] = params["_source_blob"]

        #Conductivity field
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

        k = np.clip(k, K_MIN_ALLOWED, K_MAX_ALLOWED).astype(np.float32)
        params["k"] = k

        #Initial temperature
        base_temp = float(rng.uniform(*base_temp_range))
        params["temp"] = (np.ones((Ny, Nx), dtype=np.float32) * base_temp).astype(np.float32)

        #dt (global, stable for max k)
        params["dt"] = float(dt_global)
        params["save_every"] = int(save_every)
        params["dt_saved"] = float(dt_saved_global)
        params["seed"] = int(rng.integers(0, 2**31 - 1))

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
