from __future__ import annotations

import numpy as np

from src_gravity.equations.gravity_newton.solver import render_single_mass_potential_sequence_from_positions


def canon_potential_TC(x: np.ndarray) -> np.ndarray:
    """
    Canonicalize potential fields to (T, 1, H, W).

    Accepts:
      - (T, 1, H, W)
      - (1, T, H, W)
      - (T, H, W)
      - (B, T, 1, H, W) -> batch 0
    """
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 5:
        x = x[0]

    if x.ndim == 3:
        return x[:, None, :, :]
    if x.ndim != 4:
        raise ValueError(f"Expected 3D, 4D, or 5D potential fields, got shape={x.shape}")

    if x.shape[1] == 1:
        return x
    if x.shape[0] == 1:
        return np.transpose(x, (1, 0, 2, 3))

    raise ValueError(f"Could not interpret potential-field shape {x.shape}")


def _softmax_last(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    a = a - np.max(a, axis=-1, keepdims=True)
    e = np.exp(a)
    return (e / np.maximum(e.sum(axis=-1, keepdims=True), 1e-12)).astype(np.float32)


def extract_positions_from_potential_fields(
    phi_fields: np.ndarray,
    *,
    dx: float = 1.0,
    softmin_beta: float = 12.0,
) -> np.ndarray:
    """
    Estimate source positions from a potential sequence by a differentiable-like
    soft argmin over the most negative region.

    Input:
      phi_fields: (T,1,H,W)

    Returns:
      positions: (T,2)
    """
    phi_tc = canon_potential_TC(phi_fields)
    T, C, H, W = phi_tc.shape
    if C != 1:
        raise ValueError(f"Expected C=1 potential channel, got C={C}")

    xs = (np.arange(W, dtype=np.float32) * float(dx))[None, None, :]
    ys = (np.arange(H, dtype=np.float32) * float(dx))[None, :, None]

    positions = np.zeros((T, 2), dtype=np.float32)
    for t in range(T):
        phi = np.asarray(phi_tc[t, 0], dtype=np.float32)
        scale = float(np.std(phi)) + 1e-6
        logits = -float(softmin_beta) * (phi - float(phi.min())) / scale
        w = _softmax_last(logits.reshape(1, -1)).reshape(H, W)
        x_cm = float((w * xs[0]).sum())
        y_cm = float((w * ys[0]).sum())
        positions[t] = np.array([x_cm, y_cm], dtype=np.float32)
    return positions


def estimate_velocities_from_positions(
    positions_xy: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    positions_xy: (T,2)
    returns velocities: (T,2)
    """
    pos = np.asarray(positions_xy, dtype=np.float32)
    T = pos.shape[0]
    vel = np.zeros_like(pos, dtype=np.float32)

    if T < 2:
        return vel

    vel[1:-1] = (pos[2:] - pos[:-2]) / (2.0 * float(dt))
    vel[0] = (pos[1] - pos[0]) / float(dt)
    vel[-1] = (pos[-1] - pos[-2]) / float(dt)
    return vel


def fit_constant_velocity_trajectory(
    positions_xy: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit x(t)=x0+vx t and y(t)=y0+vy t by least squares.

    Returns:
      init_pos: (2,)
      velocity: (2,)
      positions_fit: (T,2)
    """
    pos = np.asarray(positions_xy, dtype=np.float64)
    T = int(pos.shape[0])
    t = np.arange(T, dtype=np.float64) * float(dt)

    A = np.stack([np.ones_like(t), t], axis=1)  # (T,2)
    coef_x, *_ = np.linalg.lstsq(A, pos[:, 0], rcond=None)
    coef_y, *_ = np.linalg.lstsq(A, pos[:, 1], rcond=None)

    init_pos = np.array([coef_x[0], coef_y[0]], dtype=np.float32)
    velocity = np.array([coef_x[1], coef_y[1]], dtype=np.float32)
    positions_fit = np.stack([coef_x[0] + coef_x[1] * t, coef_y[0] + coef_y[1] * t], axis=1).astype(np.float32)
    return init_pos, velocity, positions_fit


def estimate_mass_from_potential_fields(
    phi_fields: np.ndarray,
    positions_xy: np.ndarray,
    *,
    dx: float = 1.0,
    G: float = 1.0,
    softening: float = 1.0,
) -> float:
    """
    Estimate a constant mass by linear least squares after source positions are known.
    """
    phi_tc = canon_potential_TC(phi_fields)
    pos = np.asarray(positions_xy, dtype=np.float32)
    T, C, H, W = phi_tc.shape
    if C != 1:
        raise ValueError(f"Expected C=1 potential channel, got C={C}")
    if pos.shape != (T, 2):
        raise ValueError(f"Expected positions shape {(T, 2)}, got {pos.shape}")

    xs = np.arange(W, dtype=np.float32)[None, :] * float(dx)
    ys = np.arange(H, dtype=np.float32)[:, None] * float(dx)
    eps2 = float(softening) ** 2

    numer = 0.0
    denom = 0.0
    for t in range(T):
        px, py = float(pos[t, 0]), float(pos[t, 1])
        basis = 1.0 / np.sqrt((xs - px) ** 2 + (ys - py) ** 2 + eps2)
        phi = np.asarray(phi_tc[t, 0], dtype=np.float32)
        numer += float(-(basis * phi).sum())
        denom += float((basis * basis).sum()) * float(G)
    mass = numer / max(denom, 1e-12)
    return float(max(mass, 0.0))


def fit_single_mass_constant_velocity_from_potential_fields(
    phi_fields: np.ndarray,
    *,
    dx: float = 1.0,
    dt: float = 1.0,
    G: float = 1.0,
    softening: float = 1.0,
    softmin_beta: float = 12.0,
) -> dict[str, np.ndarray | float]:
    """
    End-to-end inverse fit from a potential sequence.
    """
    phi_tc = canon_potential_TC(phi_fields)
    pos_est = extract_positions_from_potential_fields(phi_tc, dx=float(dx), softmin_beta=float(softmin_beta))
    init_pos, velocity, positions_fit = fit_constant_velocity_trajectory(pos_est, dt=float(dt))
    mass_est = estimate_mass_from_potential_fields(
        phi_tc,
        positions_fit,
        dx=float(dx),
        G=float(G),
        softening=float(softening),
    )
    phi_recon = render_single_mass_potential_sequence_from_positions(
        positions_fit,
        mass=float(mass_est),
        Nx=int(phi_tc.shape[-1]),
        Ny=int(phi_tc.shape[-2]),
        dx=float(dx),
        G=float(G),
        softening=float(softening),
    )
    return {
        "mass": float(mass_est),
        "init_pos": init_pos.astype(np.float32),
        "velocity": velocity.astype(np.float32),
        "positions": positions_fit.astype(np.float32),
        "phi_reconstructed": phi_recon.astype(np.float32),
    }
