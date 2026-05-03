from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def make_gaussian_body_blob(
    Nx: int,
    Ny: int,
    cx: float,
    cy: float,
    sigma_pix: float,
) -> np.ndarray:
    """
    Smooth per-body occupancy blob in (Ny, Nx), sum-normalized to 1.

    This is used as the DM-visible representation of each body.
    It preserves identity across channels:
      channel 0 = body 1
      channel 1 = body 2
    """
    x = np.arange(Nx, dtype=np.float32)[None, :]
    y = np.arange(Ny, dtype=np.float32)[:, None]
    sig2 = float(sigma_pix) ** 2

    blob = np.exp(-(((x - float(cx)) ** 2) + ((y - float(cy)) ** 2)) / (2.0 * sig2)).astype(np.float32)
    s = float(blob.sum())
    if s > 0.0:
        blob /= s
    return blob


def render_two_body_maps(
    positions_xy: np.ndarray,
    *,
    Nx: int,
    Ny: int,
    dx: float,
    sigma_pix: float,
) -> np.ndarray:
    """
    Render two tracked body channels:
      maps[0] = body 1 blob
      maps[1] = body 2 blob

    Returns:
      maps: (2, Ny, Nx)
    """
    maps = np.zeros((2, Ny, Nx), dtype=np.float32)
    for i in range(2):
        maps[i] = make_gaussian_body_blob(
            Nx=Nx,
            Ny=Ny,
            cx=float(positions_xy[i, 0]) / float(dx),
            cy=float(positions_xy[i, 1]) / float(dx),
            sigma_pix=float(sigma_pix),
        )
    return maps


def compute_pairwise_acceleration(
    positions_xy: np.ndarray,
    masses: np.ndarray,
    G: float = 1.0,
    softening: float = 0.0,
) -> np.ndarray:
    """
    Bare Newton when softening=0:
        a_i = sum_{j != i} G m_j (r_j-r_i) / |r_j-r_i|^3

    If softening > 0:
        a_i = sum_{j != i} G m_j (r_j-r_i) / (|r|^2 + eps^2)^(3/2)

    Returns:
      acc: (2, 2)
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
    """
    One velocity-Verlet step.

    Returns:
      pos_new, vel_new, acc_new
    """
    acc = compute_pairwise_acceleration(positions_xy, masses, G=G, softening=softening)
    pos_new = positions_xy + velocities_xy * float(dt) + 0.5 * acc * (float(dt) ** 2)
    acc_new = compute_pairwise_acceleration(pos_new, masses, G=G, softening=softening)
    vel_new = velocities_xy + 0.5 * (acc + acc_new) * float(dt)
    return pos_new, vel_new, acc_new


def simulate_two_body_newton_sequence(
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate 2-body motion and render a DM-friendly representation.

    Returns:
      positions_saved:      (T, 2, 2)
      velocities_saved:     (T, 2, 2)
      accelerations_saved:  (T, 2, 2)
      maps_saved:           (T, 2, Ny, Nx)
    """
    internal_steps = int(time_steps) * int(save_every)

    positions_saved = np.zeros((time_steps, 2, 2), dtype=np.float32)
    velocities_saved = np.zeros((time_steps, 2, 2), dtype=np.float32)
    accelerations_saved = np.zeros((time_steps, 2, 2), dtype=np.float32)
    maps_saved = np.zeros((time_steps, 2, Ny, Nx), dtype=np.float32)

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
            body_maps = render_two_body_maps(
                positions_xy=pos,
                Nx=int(Nx),
                Ny=int(Ny),
                dx=float(dx),
                sigma_pix=float(sigma_pix),
            )

            positions_saved[out_t] = pos.astype(np.float32)
            velocities_saved[out_t] = vel.astype(np.float32)
            accelerations_saved[out_t] = acc.astype(np.float32)
            maps_saved[out_t] = body_maps.astype(np.float32)
            out_t += 1

    if out_t != int(time_steps):
        raise RuntimeError(f"Saved {out_t} frames but expected {time_steps}")

    return positions_saved, velocities_saved, accelerations_saved, maps_saved