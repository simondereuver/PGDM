# src/equations/heat_conduction/params_dm_v2.py
import numpy as np

from src.equations.heat_conduction.solver_dm_v2 import (
    generate_heat_conduction_data,
    make_gaussian_blob,
)

K_MIN_ALLOWED = 5.0
K_MAX_ALLOWED = 30.0
DT_SAFETY = 0.8

# You SHOULD keep these consistent with your conditioning normalization
INIT_HEAT_MIN = 100.0
INIT_HEAT_MAX = 500.0

def compute_dt_global(dx: float, k_max_allowed: float = K_MAX_ALLOWED) -> float:
    return float(DT_SAFETY * (dx**2 / (8.0 * float(k_max_allowed))))

def _make_k_field(Ny: int, Nx: int, rng: np.random.Generator, base_k_range, allow_k_blob: bool):
    base_k = float(rng.uniform(*base_k_range))
    k = np.ones((Ny, Nx), dtype=np.float32) * base_k

    if allow_k_blob and rng.random() < 0.7:
        y0 = int(rng.integers(10, max(11, Ny - 20)))
        x0 = int(rng.integers(10, max(11, Nx - 20)))
        h = int(rng.integers(5, 25))
        w = int(rng.integers(5, 25))
        y1 = min(Ny, y0 + h)
        x1 = min(Nx, x0 + w)
        k[y0:y1, x0:x1] *= float(rng.uniform(0.8, 1.2))

    k = np.clip(k, K_MIN_ALLOWED, K_MAX_ALLOWED).astype(np.float32)
    return k

def _make_source_blob(
    Ny: int,
    Nx: int,
    rng: np.random.Generator,
    sigma_range,
    n_sources=(1, 2),
    blob_norm="sum",
):
    """
    Returns blob in (Ny, Nx).
    blob_norm:
      - "sum": sum(blob)=1 (recommended: total injected heat independent of sigma)
      - "max": max(blob)=1
    """
    ns = int(rng.integers(int(n_sources[0]), int(n_sources[1]) + 1))
    blob = np.zeros((Ny, Nx), dtype=np.float32)

    for _ in range(ns):
        cx = int(rng.integers(Nx // 6, 5 * Nx // 6))
        cy = int(rng.integers(Ny // 6, 5 * Ny // 6))
        sigma = float(rng.uniform(*sigma_range))
        blob += make_gaussian_blob(Nx, Ny, cx, cy, sigma_pix=sigma, norm="max")

    eps = 1e-12
    if blob_norm == "sum":
        blob /= (float(blob.sum()) + eps)
    elif blob_norm == "max":
        blob /= (float(blob.max()) + eps)
    else:
        raise ValueError(f"Unknown blob_norm: {blob_norm}")

    return blob.astype(np.float32)

def sample_params_random(
    Nx: int,
    Ny: int,
    dx: float,
    rng: np.random.Generator,
    init_heat_range=(INIT_HEAT_MIN, INIT_HEAT_MAX),
    base_k_range=(K_MIN_ALLOWED, K_MAX_ALLOWED),
    base_temp_range=(0.0, 300.0),
    sigma_range=(8.0, 14.0),
    source_time_modes=("random_blocks",),
    source_time_probs=None,
    allow_k_blob=True,
    blob_norm="sum",
    warmup_saved_range=(0, 0),
    n_sources=(1, 2),
):
    params = {}
    params["Nx"] = int(Nx)
    params["Ny"] = int(Ny)
    params["dx"] = float(dx)

    params["init_heat"] = float(rng.uniform(*init_heat_range))
    params["source_time_mode"] = str(rng.choice(source_time_modes, p=source_time_probs))
    params["warmup_saved"] = int(rng.integers(int(warmup_saved_range[0]), int(warmup_saved_range[1]) + 1))

    # Stored as (Ny,Nx)
    params["k"] = _make_k_field(Ny, Nx, rng, base_k_range, allow_k_blob)

    base_temp = float(rng.uniform(*base_temp_range))
    params["temp"] = (np.ones((Ny, Nx), dtype=np.float32) * base_temp).astype(np.float32)

    params["_source_blob"] = _make_source_blob(
        Ny, Nx, rng, sigma_range, n_sources=n_sources, blob_norm=blob_norm
    )

    return params

def generate_new_heat_data(
    Nx,
    Ny,
    dx=1.0,
    max_samples=1,
    save_every: int = 8,
    time_steps: int = 32,
    return_params: bool = False,
    return_flux: bool = False,
    return_flux_faces: bool = False,
    return_data: bool = False,   # <-- NEW
    seed: int = 0,
    allow_k_blob: bool = True,
):
    """
      If return_data=True AND return_flux=True, also get temperature frames:
        data: (B,T,3,H,W) channels [T, T_dot, T_ddot]
        flux: (B,T,2,H,W) channels [qx, qy]
    """
    dx = float(dx)
    dt_global = compute_dt_global(dx, K_MAX_ALLOWED)
    dt_saved_global = dt_global * int(save_every)

    rng = np.random.default_rng(seed)
    params_list = []

    for _ in range(int(max_samples)):
        params = sample_params_random(Nx, Ny, dx, rng, allow_k_blob=allow_k_blob)
        params["dt"] = float(dt_global)
        params["save_every"] = int(save_every)
        params["dt_saved"] = float(dt_saved_global)
        params["seed"] = int(rng.integers(0, 2**31 - 1))
        params_list.append(params)

    # --- If flux requested, call solver once and return flux (+ optional faces) (+ optional data)
    if return_flux or return_flux_faces:
        out = generate_heat_conduction_data(
            params_list,
            time_steps=time_steps,
            return_flux=return_flux,
            return_flux_faces=return_flux_faces,
            save_every=save_every,
            return_data=return_data,   # <-- NEW: allow data in flux path
        )

        # Normalize return shape:
        # - if return_flux_faces: (data_or_None, flux, flux_faces) or (None, flux, flux_faces)
        # - else:                (data_or_None, flux)
        if return_params:
            if isinstance(out, tuple):
                return (*out, params_list)
            return out, params_list
        return out

    # --- data-only path
    data = generate_heat_conduction_data(
        params_list,
        time_steps=time_steps,
        save_every=save_every,
        return_data=True,
    )
    if return_params:
        return data, params_list
    return data

if __name__ == "__main__":
    out = generate_new_heat_data(
        128, 128,
        max_samples=10,
        time_steps=32,
        save_every=4,
        return_params=True,
        return_flux=True,
        return_flux_faces=True,
        seed=0,
    )
    # out = (None, flux, flux_faces, params_list)
    _raw_obs, flux, flux_faces, params_list = out
    print("dt_global:", params_list[0]["dt"])
    print("dt_saved:", params_list[0]["dt_saved"])
    print("warmup_saved example:", params_list[0]["warmup_saved"])
    print("k min/max:", float(params_list[0]["k"].min()), float(params_list[0]["k"].max()))
