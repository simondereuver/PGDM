from __future__ import annotations

import math
from typing import Any

import numpy as np

from src_gravity.equations.gravity_newton.solver import simulate_single_mass_potential_sequence


G_DEFAULT = 1.0

# Wider ranges again now that you're no longer relying on tiny masses
# to suppress outliers.
MASS_MIN_ALLOWED = 20.0
MASS_MAX_ALLOWED = 80.0

SPEED_MIN_ALLOWED = 2.5
SPEED_MAX_ALLOWED = 4.5

SOFTENING_MIN_ALLOWED = 3.5
SOFTENING_MAX_ALLOWED = 7.0

DT_SAVED_MIN_ALLOWED = 0.90
DT_SAVED_MAX_ALLOWED = 1.10

BOUNDARY_MARGIN_PIX_DEFAULT = 10
MAX_SAMPLE_ATTEMPTS = 256


def _sample_interior_constant_velocity_path(
    rng: np.random.Generator,
    *,
    Nx: int,
    Ny: int,
    dx: float,
    time_steps: int,
    dt_saved: float,
    speed_range: tuple[float, float],
    margin_pix: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Sample (x0, y0, vx, vy) so that the whole trajectory stays inside the box
    [margin, W-1-margin] x [margin, H-1-margin].

    This supports wider nominal speed / dt ranges by first computing
    the maximum feasible speed for the sampled direction.
    """
    x_min = float(margin_pix) * float(dx)
    y_min = float(margin_pix) * float(dx)
    x_max = float(Nx - 1 - margin_pix) * float(dx)
    y_max = float(Ny - 1 - margin_pix) * float(dx)

    width = max(x_max - x_min, 1e-6)
    height = max(y_max - y_min, 1e-6)
    total_time = float(max(time_steps - 1, 1)) * float(dt_saved)

    speed_lo_nom = float(speed_range[0])
    speed_hi_nom = float(speed_range[1])

    if total_time <= 1e-12:
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        speed = float(rng.uniform(speed_lo_nom, speed_hi_nom))
        vel = np.array([speed * math.cos(theta), speed * math.sin(theta)], dtype=np.float32)
        x0 = float(rng.uniform(x_min, x_max))
        y0 = float(rng.uniform(y_min, y_max))
        return np.array([x0, y0], dtype=np.float32), vel, float(speed), float(theta)

    for _ in range(MAX_SAMPLE_ATTEMPTS):
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        ux = math.cos(theta)
        uy = math.sin(theta)

        feasible_speed_caps: list[float] = []
        if abs(ux) > 1e-8:
            feasible_speed_caps.append(width / (abs(ux) * total_time))
        if abs(uy) > 1e-8:
            feasible_speed_caps.append(height / (abs(uy) * total_time))

        if len(feasible_speed_caps) == 0:
            continue

        feasible_speed_hi = min(speed_hi_nom, 0.999 * min(feasible_speed_caps))
        if feasible_speed_hi <= speed_lo_nom:
            continue

        speed = float(rng.uniform(speed_lo_nom, feasible_speed_hi))
        vel = np.array([speed * ux, speed * uy], dtype=np.float32)
        disp = vel * total_time

        low_x = min(x_min, x_max - float(disp[0]))
        high_x = max(x_min, x_max - float(disp[0]))
        low_y = min(y_min, y_max - float(disp[1]))
        high_y = max(y_min, y_max - float(disp[1]))

        low_x = max(low_x, x_min)
        high_x = min(high_x, x_max)
        low_y = max(low_y, y_min)
        high_y = min(high_y, y_max)

        if (high_x - low_x) <= 1e-6 or (high_y - low_y) <= 1e-6:
            continue

        x0 = float(rng.uniform(low_x, high_x))
        y0 = float(rng.uniform(low_y, high_y))
        pos0 = np.array([x0, y0], dtype=np.float32)
        posT = pos0 + disp

        if (
            x_min <= float(pos0[0]) <= x_max
            and x_min <= float(posT[0]) <= x_max
            and y_min <= float(pos0[1]) <= y_max
            and y_min <= float(posT[1]) <= y_max
        ):
            return pos0, vel, float(speed), float(theta)

    raise RuntimeError(
        "Failed to sample a valid constant-velocity trajectory inside the domain. "
        "Try lowering SPEED_MAX_ALLOWED, lowering dt_saved, reducing time_steps, "
        "or reducing boundary_margin_pix."
    )


def make_random_single_mass_params(
    rng: np.random.Generator,
    *,
    Nx: int,
    Ny: int,
    dx: float,
    time_steps: int,
    G: float = G_DEFAULT,
    mass_range: tuple[float, float] = (MASS_MIN_ALLOWED, MASS_MAX_ALLOWED),
    speed_range: tuple[float, float] = (SPEED_MIN_ALLOWED, SPEED_MAX_ALLOWED),
    softening_range: tuple[float, float] = (SOFTENING_MIN_ALLOWED, SOFTENING_MAX_ALLOWED),
    dt_saved_range: tuple[float, float] = (DT_SAVED_MIN_ALLOWED, DT_SAVED_MAX_ALLOWED),
    boundary_margin_pix: float = BOUNDARY_MARGIN_PIX_DEFAULT,
) -> dict[str, Any]:
    """
    Sample one single-mass constant-velocity potential sequence.

    Target family:
        x(t) = x0 + vx t
        y(t) = y0 + vy t
        Phi(x, y, t) = -G m / sqrt((x-x(t))^2 + (y-y(t))^2 + eps^2)
    """
    mass = float(rng.uniform(*mass_range))
    softening = float(rng.uniform(*softening_range))
    dt_saved = float(rng.uniform(*dt_saved_range))

    pos0, vel, speed, theta = _sample_interior_constant_velocity_path(
        rng,
        Nx=int(Nx),
        Ny=int(Ny),
        dx=float(dx),
        time_steps=int(time_steps),
        dt_saved=float(dt_saved),
        speed_range=(float(speed_range[0]), float(speed_range[1])),
        margin_pix=float(boundary_margin_pix),
    )

    total_time = float(max(time_steps - 1, 0)) * dt_saved
    final_pos = (pos0 + total_time * vel).astype(np.float32)

    params: dict[str, Any] = {
        "Nx": int(Nx),
        "Ny": int(Ny),
        "dx": float(dx),
        "time_steps": int(time_steps),
        "G": float(G),
        "mass": float(mass),
        "init_pos": pos0.astype(np.float32),
        "final_pos": final_pos.astype(np.float32),
        "init_vel": vel.astype(np.float32),
        "dt_saved": float(dt_saved),
        "softening": float(softening),
        "speed": float(speed),
        "theta": float(theta),
        "mass_range": tuple(float(x) for x in mass_range),
        "speed_range": tuple(float(x) for x in speed_range),
        "softening_range": tuple(float(x) for x in softening_range),
        "dt_saved_range": tuple(float(x) for x in dt_saved_range),
        "boundary_margin_pix": float(boundary_margin_pix),
        "boundary": "stay_inside_box",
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
    return_velocities: bool = False,
    return_accelerations: bool = False,
    seed: int = 0,
    G: float = G_DEFAULT,
    **sample_kwargs,
):
    """
    Generates single-mass potential-field data.

    Output:
      data: (B, T, 1, Ny, Nx)
    """
    rng = np.random.default_rng(seed)
    params_list: list[dict[str, Any]] = []
    data_list: list[np.ndarray] = []
    pos_list: list[np.ndarray] = []
    vel_list: list[np.ndarray] = []
    acc_list: list[np.ndarray] = []

    for _ in range(int(max_samples)):
        sub_seed = int(rng.integers(0, 2**31 - 1))
        sub_rng = np.random.default_rng(sub_seed)

        params = make_random_single_mass_params(
            sub_rng,
            Nx=int(Nx),
            Ny=int(Ny),
            dx=float(dx),
            time_steps=int(time_steps),
            G=float(G),
            **sample_kwargs,
        )
        params["seed"] = sub_seed

        positions, velocities, accelerations, phi_seq = simulate_single_mass_potential_sequence(
            mass=float(params["mass"]),
            pos_init_xy=params["init_pos"],
            velocity_xy=params["init_vel"],
            Nx=int(Nx),
            Ny=int(Ny),
            dx=float(dx),
            dt_saved=float(params["dt_saved"]),
            time_steps=int(time_steps),
            G=float(params["G"]),
            softening=float(params["softening"]),
        )

        params["_positions"] = positions.astype(np.float32)
        params["_velocities"] = velocities.astype(np.float32)
        params["_accelerations"] = accelerations.astype(np.float32)
        params["_phi0_raw"] = phi_seq[0, 0].astype(np.float32)

        data_list.append(phi_seq.astype(np.float32))
        pos_list.append(positions.astype(np.float32))
        vel_list.append(velocities.astype(np.float32))
        acc_list.append(accelerations.astype(np.float32))
        params_list.append(params)

    final_data = np.stack(data_list, axis=0)  # (B,T,1,Ny,Nx)

    outs: list[Any] = [final_data]
    if return_positions:
        outs.append(np.stack(pos_list, axis=0).astype(np.float32))       # (B,T,2)
    if return_velocities:
        outs.append(np.stack(vel_list, axis=0).astype(np.float32))       # (B,T,2)
    if return_accelerations:
        outs.append(np.stack(acc_list, axis=0).astype(np.float32))       # (B,T,2)
    if return_params:
        outs.append(params_list)

    if len(outs) == 1:
        return outs[0]
    return tuple(outs)