from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.equations.gravity_newton.solver import simulate_two_body_newton_sequence


G_DEFAULT = 1.0
MASS_MIN_ALLOWED = 0.5
MASS_MAX_ALLOWED = 2.5
SOFTENING_DEFAULT = 0.0
SIGMA_PIX_DEFAULT = 1.5
DT_ORBIT_FRACTION_DEFAULT = 1.0 / 96.0
MAX_COM_JITTER_FRAC = 0.08


def make_random_two_body_params(
    rng: np.random.Generator,
    *,
    Nx: int,
    Ny: int,
    dx: float,
    time_steps: int,
    G: float = G_DEFAULT,
    mass_range: tuple[float, float] = (MASS_MIN_ALLOWED, MASS_MAX_ALLOWED),
    sep_range_pix: tuple[float, float] | None = None,
    tangential_scale_range: tuple[float, float] = (0.4, 1.2),
    radial_scale_range: tuple[float, float] = (-0.5, 0.5),
    sigma_pix_range: tuple[float, float] = (1.0, 2.5),
    softening_range: tuple[float, float] = (0.0, 0.0),
    orbit_fraction_range: tuple[float, float] = (0.35, 0.9),
    dt_orbit_fraction: float = DT_ORBIT_FRACTION_DEFAULT,
) -> dict[str, Any]:
    """
    Sample one 2-body configuration designed for Newton-law discovery.

    Differences from your older field-gravity setup:
      - softening defaults to zero
      - relative velocity gets both tangential and radial components
      - this broadens the orbit family, which helps SR
    """
    if sep_range_pix is None:
        sep_range_pix = (0.18 * min(Nx, Ny), 0.30 * min(Nx, Ny))

    m1 = float(rng.uniform(*mass_range))
    m2 = float(rng.uniform(*mass_range))
    masses = np.array([m1, m2], dtype=np.float64)

    sep_pix = float(rng.uniform(*sep_range_pix))
    sep = sep_pix * float(dx)
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    tang_scale = float(rng.uniform(*tangential_scale_range))
    rad_scale = float(rng.uniform(*radial_scale_range))
    sigma_pix = float(rng.uniform(*sigma_pix_range))
    softening = float(rng.uniform(*softening_range))
    orbit_fraction = float(rng.uniform(*orbit_fraction_range))

    cx0 = 0.5 * float(Nx - 1) * float(dx)
    cy0 = 0.5 * float(Ny - 1) * float(dx)
    jitter_x = float(rng.uniform(-MAX_COM_JITTER_FRAC, MAX_COM_JITTER_FRAC) * Nx * dx)
    jitter_y = float(rng.uniform(-MAX_COM_JITTER_FRAC, MAX_COM_JITTER_FRAC) * Ny * dx)
    com = np.array([cx0 + jitter_x, cy0 + jitter_y], dtype=np.float64)

    u = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    u_perp = np.array([-u[1], u[0]], dtype=np.float64)

    M = m1 + m2
    rel = sep * u
    pos1 = com - (m2 / M) * rel
    pos2 = com + (m1 / M) * rel

    v_circ = math.sqrt(float(G) * M / max(sep, 1e-12))
    v_rel_vec = v_circ * (tang_scale * u_perp + rad_scale * u)

    vel1 = +(m2 / M) * v_rel_vec
    vel2 = -(m1 / M) * v_rel_vec

    T_orbit = 2.0 * math.pi * math.sqrt((sep ** 3) / max(float(G) * M, 1e-12))
    dt = max(1e-4, float(dt_orbit_fraction) * T_orbit)

    dt_saved_target = max(1e-4, orbit_fraction * T_orbit / float(time_steps))
    save_every = max(1, int(round(dt_saved_target / dt)))
    dt_saved = dt * save_every

    params: dict[str, Any] = {
        "Nx": int(Nx),
        "Ny": int(Ny),
        "dx": float(dx),
        "dt": float(dt),
        "save_every": int(save_every),
        "dt_saved": float(dt_saved),
        "time_steps": int(time_steps),
        "G": float(G),
        "masses": masses.astype(np.float32),
        "init_pos": np.stack([pos1, pos2], axis=0).astype(np.float32),
        "init_vel": np.stack([vel1, vel2], axis=0).astype(np.float32),
        "sigma_pix": float(sigma_pix),
        "softening": float(softening),
        "orbit_fraction": float(orbit_fraction),
        "theta": float(theta),
        "tangential_scale": float(tang_scale),
        "radial_scale": float(rad_scale),
        "mass_range": tuple(float(x) for x in mass_range),
        "sep_range_pix": tuple(float(x) for x in sep_range_pix),
        "sigma_pix_range": tuple(float(x) for x in sigma_pix_range),
        "softening_range": tuple(float(x) for x in softening_range),
        "boundary": "free_pairwise",
    }
    return params


def generate_new_gravity_newton_data(
    Nx: int,
    Ny: int,
    dx: float = 1.0,
    max_samples: int = 1,
    time_steps: int = 32,
    return_params: bool = False,
    return_positions: bool = False,
    return_accelerations: bool = False,
    seed: int = 0,
    G: float = G_DEFAULT,
    **sample_kwargs,
):
    """
    Generate batched data for Newton-target DM training.

    Output:
      data: (B, T, 2, Ny, Nx)
         channel 0 = body 1 map
         channel 1 = body 2 map
    """
    rng = np.random.default_rng(seed)
    params_list: list[dict[str, Any]] = []
    data_list: list[np.ndarray] = []
    pos_list: list[np.ndarray] = []
    acc_list: list[np.ndarray] = []

    for _ in range(int(max_samples)):
        sub_seed = int(rng.integers(0, 2**31 - 1))
        sub_rng = np.random.default_rng(sub_seed)

        params = make_random_two_body_params(
            sub_rng,
            Nx=int(Nx),
            Ny=int(Ny),
            dx=float(dx),
            time_steps=int(time_steps),
            G=float(G),
            **sample_kwargs,
        )
        params["seed"] = sub_seed

        positions, velocities, accelerations, maps_seq = simulate_two_body_newton_sequence(
            pos_init_xy=params["init_pos"],
            masses=params["masses"],
            velocities_init_xy=params["init_vel"],
            Nx=int(Nx),
            Ny=int(Ny),
            dx=float(dx),
            dt=float(params["dt"]),
            time_steps=int(time_steps),
            save_every=int(params["save_every"]),
            G=float(params["G"]),
            softening=float(params["softening"]),
            sigma_pix=float(params["sigma_pix"]),
        )

        params["_positions"] = positions.astype(np.float32)
        params["_velocities"] = velocities.astype(np.float32)
        params["_accelerations"] = accelerations.astype(np.float32)
        params["_maps0"] = maps_seq[0].astype(np.float32)

        data_list.append(maps_seq.astype(np.float32))
        pos_list.append(positions.astype(np.float32))
        acc_list.append(accelerations.astype(np.float32))
        params_list.append(params)

    final_data = np.stack(data_list, axis=0)  # (B,T,2,Ny,Nx)

    outs: list[Any] = [final_data]
    if return_positions:
        outs.append(np.stack(pos_list, axis=0).astype(np.float32))       # (B,T,2,2)
    if return_accelerations:
        outs.append(np.stack(acc_list, axis=0).astype(np.float32))       # (B,T,2,2)
    if return_params:
        outs.append(params_list)

    if len(outs) == 1:
        return outs[0]
    return tuple(outs)