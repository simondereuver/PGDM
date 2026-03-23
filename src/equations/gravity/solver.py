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
    Smooth mass blob in (Ny, Nx) layout.

    The blob is sum-normalized to 1, so multiplying by a mass and dividing by dx^2
    yields a mass-density field whose discrete integral approximates that mass.
    """
    x = np.arange(Nx, dtype=np.float32)[None, :]
    y = np.arange(Ny, dtype=np.float32)[:, None]
    sig2 = float(sigma_pix) ** 2
    blob = np.exp(-(((x - float(cx)) ** 2) + ((y - float(cy)) ** 2)) / (2.0 * sig2)).astype(np.float32)
    blob_sum = float(blob.sum())
    if blob_sum > 0.0:
        blob /= blob_sum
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
    Deposit moving point masses as smooth Gaussian density on the grid.

    Returns:
      rho: (Ny, Nx) mass density

    Notes:
      - positions are in grid/world coordinates where one pixel corresponds to dx.
      - discrete mass conservation: sum(rho) * dx^2 ~= total mass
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


def solve_poisson_periodic_fft(rho: np.ndarray, dx: float, G: float = 1.0) -> np.ndarray:
    """
    Solve the *discrete periodic* Poisson problem

        laplacian(phi) = 4 * pi * G * (rho - mean(rho))

    in Fourier space using the exact eigenvalues of the standard 5-point stencil.

    Important:
      - periodic BCs make the zero-frequency mode singular, so we subtract mean(rho)
        and set mean(phi)=0.
      - this makes the dataset exactly compatible with a local Poisson residual loss.
    """
    Ny, Nx = rho.shape
    rhs = (4.0 * math.pi * float(G)) * (rho - rho.mean())

    rhs_hat = np.fft.rfftn(rhs)

    ky = np.arange(Ny, dtype=np.float64)
    kx = np.arange(Nx // 2 + 1, dtype=np.float64)

    lam_y = (2.0 * np.cos(2.0 * math.pi * ky / float(Ny)) - 2.0) / (float(dx) ** 2)
    lam_x = (2.0 * np.cos(2.0 * math.pi * kx / float(Nx)) - 2.0) / (float(dx) ** 2)
    lam = lam_y[:, None] + lam_x[None, :]

    phi_hat = np.zeros_like(rhs_hat, dtype=np.complex128)
    mask = np.abs(lam) > 1e-15
    phi_hat[mask] = rhs_hat[mask] / lam[mask]
    phi_hat[0, 0] = 0.0

    phi = np.fft.irfftn(phi_hat, s=(Ny, Nx)).astype(np.float32)
    return phi


def compute_softened_pairwise_acceleration(
    positions_xy: np.ndarray,
    masses: np.ndarray,
    G: float = 1.0,
    softening: float = 1.0,
) -> np.ndarray:
    """
    Softened Newtonian pairwise acceleration for 2 bodies in 2D.

    a_i = sum_{j != i} G m_j (r_j - r_i) / (|r_j-r_i|^2 + eps^2)^(3/2)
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
            inv_r3 = 1.0 / (r2 * math.sqrt(r2))
            acc[i] += float(G) * float(masses[j]) * r_vec * inv_r3

    return acc


def velocity_verlet_step(
    positions_xy: np.ndarray,
    velocities_xy: np.ndarray,
    masses: np.ndarray,
    dt: float,
    G: float = 1.0,
    softening: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    One velocity-Verlet step.

    Returns:
      pos_new, vel_new, acc_new
    """
    acc = compute_softened_pairwise_acceleration(positions_xy, masses, G=G, softening=softening)
    pos_new = positions_xy + velocities_xy * float(dt) + 0.5 * acc * (float(dt) ** 2)
    acc_new = compute_softened_pairwise_acceleration(pos_new, masses, G=G, softening=softening)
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
    softening: float = 1.0,
    sigma_pix: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Simulate 2-body motion and produce density + potential fields.

    The trajectories use softened Newtonian dynamics in the plane.
    The scalar field phi is then obtained by solving the discrete periodic Poisson
    equation on the grid for each saved frame.

    Returns:
      positions_saved: (T, 2, 2)
      velocities_saved: (T, 2, 2)
      rho_saved: (T, Ny, Nx)
      phi_saved: (T, Ny, Nx)
    """
    internal_steps = int(time_steps) * int(save_every)
    positions_saved = np.zeros((time_steps, 2, 2), dtype=np.float32)
    velocities_saved = np.zeros((time_steps, 2, 2), dtype=np.float32)
    rho_saved = np.zeros((time_steps, Ny, Nx), dtype=np.float32)
    phi_saved = np.zeros((time_steps, Ny, Nx), dtype=np.float32)

    pos = np.asarray(pos_init_xy, dtype=np.float64).copy()
    vel = np.asarray(velocities_init_xy, dtype=np.float64).copy()

    out_t = 0
    for m in range(internal_steps):
        pos, vel, _ = velocity_verlet_step(
            positions_xy=pos,
            velocities_xy=vel,
            masses=np.asarray(masses, dtype=np.float64),
            dt=float(dt),
            G=float(G),
            softening=float(softening),
        )

        if (m % int(save_every)) == (int(save_every) - 1):
            rho = deposit_mass_density(
                positions_xy=pos,
                masses=np.asarray(masses, dtype=np.float64),
                Nx=Nx,
                Ny=Ny,
                dx=float(dx),
                sigma_pix=float(sigma_pix),
            )
            phi = solve_poisson_periodic_fft(rho=rho, dx=float(dx), G=float(G))

            positions_saved[out_t] = pos.astype(np.float32)
            velocities_saved[out_t] = vel.astype(np.float32)
            rho_saved[out_t] = rho
            phi_saved[out_t] = phi
            out_t += 1

    if out_t != int(time_steps):
        raise RuntimeError(f"Saved {out_t} frames but expected {time_steps}")

    return positions_saved, velocities_saved, rho_saved, phi_saved


def reconstruct_density_from_positions(
    positions_saved_xy: np.ndarray,
    masses: np.ndarray,
    *,
    Nx: int,
    Ny: int,
    dx: float,
    sigma_pix: float,
) -> np.ndarray:
    """
    Helper used at inference time: rebuild rho(t,y,x) from positions and masses.

    Returns:
      rho_saved: (T, Ny, Nx)
    """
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
