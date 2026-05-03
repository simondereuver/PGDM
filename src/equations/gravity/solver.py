from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def make_gaussian_mass_blob(
    Nx: int,
    Ny: int,
    cx: float,
    cy: float,
    sigma_pix: float,
) -> np.ndarray:
    """
    Smooth mass blob in (Ny, Nx) layout, sum-normalized to 1.
    Used only for conditioning maps / visualization, not for the target phi.
    """
    x = np.arange(Nx, dtype=np.float32)[None, :]
    y = np.arange(Ny, dtype=np.float32)[:, None]
    sig2 = float(sigma_pix) ** 2
    blob = np.exp(-(((x - float(cx)) ** 2) + ((y - float(cy)) ** 2)) / (2.0 * sig2)).astype(np.float32)
    s = float(blob.sum())
    if s > 0.0:
        blob /= s
    return blob


def deposit_mass_density(
    positions_xy: np.ndarray,
    masses: np.ndarray,
    Nx: int,
    Ny: int,
    dx: float,
    sigma_pix: float,
) -> np.ndarray:
    """
    Smooth density field for conditioning only.
    """
    rho = np.zeros((Ny, Nx), dtype=np.float32)
    inv_cell_area = 1.0 / float(dx * dx)

    for i in range(len(masses)):
        blob = make_gaussian_mass_blob(
            Nx=Nx,
            Ny=Ny,
            cx=float(positions_xy[i, 0]) / float(dx),
            cy=float(positions_xy[i, 1]) / float(dx),
            sigma_pix=float(sigma_pix),
        )
        rho += float(masses[i]) * inv_cell_area * blob

    return rho.astype(np.float32)


def evaluate_newtonian_potential_grid(
    positions_xy: np.ndarray,
    masses: np.ndarray,
    *,
    Nx: int,
    Ny: int,
    dx: float,
    G: float = 1.0,
    potential_softening: float = 0.0,
) -> np.ndarray:
    """
    Direct Newtonian potential on the grid:

        phi(x,y) = - sum_i G m_i / sqrt((x-x_i)^2 + (y-y_i)^2 + eps^2)

    This is the field SR should be trained to discover.
    """
    x = np.arange(Nx, dtype=np.float32)[None, :] * float(dx)
    y = np.arange(Ny, dtype=np.float32)[:, None] * float(dx)

    phi = np.zeros((Ny, Nx), dtype=np.float32)
    eps2 = float(potential_softening) ** 2

    for i in range(len(masses)):
        rx = x - float(positions_xy[i, 0])
        ry = y - float(positions_xy[i, 1])
        r = np.sqrt(rx * rx + ry * ry + eps2).astype(np.float32)
        r = np.maximum(r, 1e-6)  # purely numerical guard
        phi -= float(G) * float(masses[i]) / r

    return phi.astype(np.float32)


def compute_pairwise_acceleration(
    positions_xy: np.ndarray,
    masses: np.ndarray,
    G: float = 1.0,
    softening: float = 0.0,
) -> np.ndarray:
    """
    Two-body acceleration law.

    Set softening=0.0 to target the bare Newton law.
    """
    N = positions_xy.shape[0]
    acc = np.zeros_like(positions_xy, dtype=np.float64)
    eps2 = float(softening) ** 2

    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            r_vec = positions_xy[j] - positions_xy[i]
            r2 = float(np.dot(r_vec, r_vec)) + eps2
            inv_r3 = 1.0 / max(r2 * math.sqrt(r2), 1e-18)
            acc[i] += float(G) * float(masses[j]) * r_vec * inv_r3

    return acc


def velocity_verlet_step(
    positions_xy: np.ndarray,
    velocities_xy: np.ndarray,
    masses: np.ndarray,
    dt: float,
    G: float = 1.0,
    softening: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    acc = compute_pairwise_acceleration(positions_xy, masses, G=G, softening=softening)
    pos_new = positions_xy + velocities_xy * float(dt) + 0.5 * acc * (float(dt) ** 2)
    acc_new = compute_pairwise_acceleration(pos_new, masses, G=G, softening=softening)
    vel_new = velocities_xy + 0.5 * (acc + acc_new) * float(dt)
    return pos_new, vel_new, acc_new


def simulate_two_body_gravity_sequence(
    pos_init_xy: np.ndarray,
    masses: np.ndarray,
    velocities_init_xy: np.ndarray,
    *,
    Nx: int,
    Ny: int,
    dx: float,
    dt: float,
    time_steps: int,
    save_every: int = 1,
    G: float = 1.0,
    softening: float = 0.0,
    sigma_pix: float = 1.5,
    potential_softening: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate 2-body motion and produce the DIRECT Newtonian potential field.

    Returns:
      positions_saved:      (T, 2, 2)
      velocities_saved:     (T, 2, 2)
      accelerations_saved:  (T, 2, 2)
      phi_saved:            (T, Ny, Nx)
    """
    internal_steps = int(time_steps) * int(save_every)

    positions_saved = np.zeros((time_steps, 2, 2), dtype=np.float32)
    velocities_saved = np.zeros((time_steps, 2, 2), dtype=np.float32)
    accelerations_saved = np.zeros((time_steps, 2, 2), dtype=np.float32)
    phi_saved = np.zeros((time_steps, Ny, Nx), dtype=np.float32)

    pos = np.asarray(pos_init_xy, dtype=np.float64).copy()
    vel = np.asarray(velocities_init_xy, dtype=np.float64).copy()

    out_t = 0
    for m in range(internal_steps):
        pos, vel, acc = velocity_verlet_step(
            positions_xy=pos,
            velocities_xy=vel,
            masses=np.asarray(masses, dtype=np.float64),
            dt=float(dt),
            G=float(G),
            softening=float(softening),
        )

        if (m % int(save_every)) == (int(save_every) - 1):
            phi = evaluate_newtonian_potential_grid(
                positions_xy=pos,
                masses=np.asarray(masses, dtype=np.float64),
                Nx=int(Nx),
                Ny=int(Ny),
                dx=float(dx),
                G=float(G),
                potential_softening=float(potential_softening),
            )

            positions_saved[out_t] = pos.astype(np.float32)
            velocities_saved[out_t] = vel.astype(np.float32)
            accelerations_saved[out_t] = acc.astype(np.float32)
            phi_saved[out_t] = phi
            out_t += 1

    if out_t != int(time_steps):
        raise RuntimeError(f"Saved {out_t} frames but expected {time_steps}")

    return positions_saved, velocities_saved, accelerations_saved, phi_saved


def reconstruct_density_from_positions(
    positions_saved_xy: np.ndarray,
    masses: np.ndarray,
    *,
    Nx: int,
    Ny: int,
    dx: float,
    sigma_pix: float,
) -> np.ndarray:
    T = positions_saved_xy.shape[0]
    rho = np.zeros((T, Ny, Nx), dtype=np.float32)
    for t in range(T):
        rho[t] = deposit_mass_density(
            positions_xy=positions_saved_xy[t],
            masses=masses,
            Nx=Nx,
            Ny=Ny,
            dx=dx,
            sigma_pix=sigma_pix,
        )
    return rho