from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.equations.gravity.solver import (
    deposit_mass_density,
    make_gaussian_mass_blob,
    simulate_two_body_gravity_sequence,
)


G_DEFAULT = 1.0
MASS_MIN_ALLOWED = 0.5
MASS_MAX_ALLOWED = 2.5
SOFTENING_DEFAULT = 1.5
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
    vel_scale_range: tuple[float, float] = (0.7, 1.3),
    sigma_pix_range: tuple[float, float] = (1.0, 2.5),
    softening_range: tuple[float, float] = (1.0, 2.0),
    orbit_fraction_range: tuple[float, float] = (0.35, 0.9),
    dt_orbit_fraction: float = DT_ORBIT_FRACTION_DEFAULT,
) -> dict[str, Any]:
    """
    Sample one 2-body configuration in nondimensional units.

    Notes:
      - Masses and velocities are O(1) by design.
      - The initial geometry is randomized by rotation and small COM jitter.
      - dt is chosen as a fraction of the orbital timescale for stability.
    """
    if sep_range_pix is None:
        sep_range_pix = (0.18 * min(Nx, Ny), 0.36 * min(Nx, Ny))

    m1 = float(rng.uniform(*mass_range))
    m2 = float(rng.uniform(*mass_range))
    masses = np.array([m1, m2], dtype=np.float64)

    sep_pix = float(rng.uniform(*sep_range_pix))
    sep = sep_pix * float(dx)
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    vel_scale = float(rng.uniform(*vel_scale_range))
    sigma_pix = float(rng.uniform(*sigma_pix_range))
    softening = float(rng.uniform(*softening_range))
    orbit_fraction = float(rng.uniform(*orbit_fraction_range))

    # Center-of-mass near center with mild jitter.
    cx0 = 0.5 * float(Nx - 1) * float(dx)
    cy0 = 0.5 * float(Ny - 1) * float(dx)
    jitter_x = float(rng.uniform(-MAX_COM_JITTER_FRAC, MAX_COM_JITTER_FRAC) * Nx * dx)
    jitter_y = float(rng.uniform(-MAX_COM_JITTER_FRAC, MAX_COM_JITTER_FRAC) * Ny * dx)
    com = np.array([cx0 + jitter_x, cy0 + jitter_y], dtype=np.float64)

    # Relative separation unit vector and perpendicular direction.
    u = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    u_perp = np.array([-u[1], u[0]], dtype=np.float64)

    # Place bodies so COM is correct.
    # r1 = -(m2/M) r_rel, r2 = +(m1/M) r_rel with |r_rel| = sep.
    M = m1 + m2
    rel = sep * u
    pos1 = com - (m2 / M) * rel
    pos2 = com + (m1 / M) * rel

    # Near-circular relative speed (softened slightly for consistency with dynamics).
    v_rel = math.sqrt(float(G) * M / math.sqrt(sep * sep + softening * softening))
    v_rel *= vel_scale

    vel1 = +(m2 / M) * v_rel * u_perp
    vel2 = -(m1 / M) * v_rel * u_perp

    # Orbital period estimate from the unsoftened two-body problem.
    T_orbit = 2.0 * math.pi * math.sqrt((sep ** 3) / max(float(G) * M, 1e-12))
    dt = max(1e-4, float(dt_orbit_fraction) * T_orbit)

    # Choose save_every so the visible sequence spans a useful fraction of an orbit.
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
        "vel_scale": float(vel_scale),
        "theta": float(theta),
        "mass_range": tuple(float(x) for x in mass_range),
        "sep_range_pix": tuple(float(x) for x in sep_range_pix),
        "vel_scale_range": tuple(float(x) for x in vel_scale_range),
        "sigma_pix_range": tuple(float(x) for x in sigma_pix_range),
        "softening_range": tuple(float(x) for x in softening_range),
        "boundary": "periodic",
    }

    return params


def generate_gravity_params(
    Nx: int,
    Ny: int,
    dx: float = 1.0,
    max_samples: int = 50,
    time_steps: int = 32,
    G: float = G_DEFAULT,
    seed: int | None = None,
    **sample_kwargs,
) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    return [
        make_random_two_body_params(
            rng,
            Nx=int(Nx),
            Ny=int(Ny),
            dx=float(dx),
            time_steps=int(time_steps),
            G=float(G),
            **sample_kwargs,
        )
        for _ in range(int(max_samples))
    ]


def generate_new_gravity_data(
    Nx: int,
    Ny: int,
    dx: float = 1.0,
    max_samples: int = 1,
    time_steps: int = 32,
    return_params: bool = False,
    return_rho: bool = False,
    return_positions: bool = False,
    seed: int = 0,
    G: float = G_DEFAULT,
    **sample_kwargs,
):
    """
    Generate batched gravity data for the latent-DM pipeline.

    Returns:
      data: (B, T, 3, Ny, Nx) with channels [phi, phi_dot, phi_ddot]
      rho:  (B, T, 1, Ny, Nx) if return_rho=True
      positions: (B, T, 2, 2) if return_positions=True
      params_list if return_params=True

    Why [phi, phi_dot, phi_ddot]?
      - It mirrors the heat-data convention.
      - Channel 0 is still the physical observable used for decoding + SR.
      - Channels 1/2 provide temporal structure to the VAE/DM if you want it.
    """
    rng = np.random.default_rng(seed)
    params_list: list[dict[str, Any]] = []
    data_list: list[np.ndarray] = []
    rho_list: list[np.ndarray] = []
    pos_list: list[np.ndarray] = []

    for _ in range(int(max_samples)):
        # Seed each sample independently for reproducibility.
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

        positions, velocities, rho_seq, phi_seq = simulate_two_body_gravity_sequence(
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

        # Derivatives at saved resolution.
        dt_saved = float(params["dt_saved"])
        x = phi_seq.astype(np.float32)
        x_dot = np.zeros_like(x, dtype=np.float32)
        x_ddot = np.zeros_like(x, dtype=np.float32)
        if time_steps > 1:
            x_dot[1:] = (x[1:] - x[:-1]) / dt_saved
        if time_steps > 2:
            x_ddot[2:] = (x[2:] - 2.0 * x[1:-1] + x[:-2]) / (dt_saved ** 2)

        data = np.stack([x, x_dot, x_ddot], axis=1).astype(np.float32)  # (T,3,Ny,Nx)
        rho_out = rho_seq[:, None, :, :].astype(np.float32)             # (T,1,Ny,Nx)

        # Store a few fields useful for conditioning and later physical decoding.
        params["_positions"] = positions.astype(np.float32)
        params["_velocities"] = velocities.astype(np.float32)
        params["_rho0"] = rho_seq[0].astype(np.float32)
        params["_phi0"] = phi_seq[0].astype(np.float32)
        params["_body1_blob0"] = deposit_mass_density(
            positions_xy=positions[0, 0:1],
            masses=np.asarray([params["masses"][0]], dtype=np.float32),
            Nx=int(Nx),
            Ny=int(Ny),
            dx=float(dx),
            sigma_pix=float(params["sigma_pix"]),
        ).astype(np.float32)
        params["_body2_blob0"] = deposit_mass_density(
            positions_xy=positions[0, 1:2],
            masses=np.asarray([params["masses"][1]], dtype=np.float32),
            Nx=int(Nx),
            Ny=int(Ny),
            dx=float(dx),
            sigma_pix=float(params["sigma_pix"]),
        ).astype(np.float32)
        params["_body1_mask0"] = make_gaussian_mass_blob(
            Nx=int(Nx),
            Ny=int(Ny),
            cx=float(positions[0, 0, 0]) / float(dx),
            cy=float(positions[0, 0, 1]) / float(dx),
            sigma_pix=float(params["sigma_pix"]),
        ).astype(np.float32)
        params["_body2_mask0"] = make_gaussian_mass_blob(
            Nx=int(Nx),
            Ny=int(Ny),
            cx=float(positions[0, 1, 0]) / float(dx),
            cy=float(positions[0, 1, 1]) / float(dx),
            sigma_pix=float(params["sigma_pix"]),
        ).astype(np.float32)

        data_list.append(data)
        rho_list.append(rho_out)
        pos_list.append(positions.astype(np.float32))
        params_list.append(params)

    final_data = np.stack(data_list, axis=0)  # (B,T,3,Ny,Nx)

    outs: list[Any] = [final_data]
    if return_rho:
        outs.append(np.stack(rho_list, axis=0).astype(np.float32))
    if return_positions:
        outs.append(np.stack(pos_list, axis=0).astype(np.float32))
    if return_params:
        outs.append(params_list)

    if len(outs) == 1:
        return outs[0]
    return tuple(outs)
