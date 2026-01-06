# force_field.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict

import numpy as np

from ..equations.navier_stokes import advect_velocity_semilag, faces_to_centers, laplace_u, laplace_v

@dataclass
class ForceFieldParams:
    rho: float = 1.0
    mu: float = 1e-3
    dt: float = 2.5e-3
    obstacle_dilate_iters: int = 1

def dilate_mask(mask: np.ndarray, iters: int = 2) -> np.ndarray:
    """4-neighborhood binary dilation."""
    m = mask.astype(bool).copy()
    for _ in range(iters):
        grown = m.copy()
        grown[1:, :] |= m[:-1, :]
        grown[:-1, :] |= m[1:, :]
        grown[:, 1:] |= m[:, :-1]
        grown[:, :-1] |= m[:, 1:]
        m = grown
    return m

def compute_force_field(sim: Dict[str, np.ndarray], ff: ForceFieldParams) -> np.ndarray:
    required = {"u", "p", "dx", "dy", "dt", "rho", "mu", "mask"}
    missing = [k for k in required if k not in sim]
    if missing:
        raise ValueError(f"sim missing required keys: {missing}")

    U = np.asarray(sim["u"], dtype=np.float64)
    P = np.asarray(sim["p"], dtype=np.float64)
    mask_c = np.asarray(sim["mask"], dtype=bool)
    dx = float(sim["dx"])
    dy = float(sim["dy"])
    dt = float(sim["dt"])
    rho_sim = float(sim["rho"])
    mu_sim = float(sim["mu"])

    if dt <= 0:
        raise ValueError("sim['dt'] must be positive.")
    if U.ndim != 4 or U.shape[-1] != 2:
        raise ValueError("sim['u'] must have shape (T, ny, nx, 2).")
    if P.ndim != 3:
        raise ValueError("sim['p'] must have shape (T, ny, nx).")
    if U.shape[0] < 2:
        raise ValueError("Need at least T>=2 frames to compute (T-1) force-field.")
    if P.shape[0] != U.shape[0] or P.shape[1:3] != U.shape[1:3]:
        raise ValueError("sim['p'] must match sim['u'] in (T, ny, nx).")

    T, ny, nx, _ = U.shape
    if mask_c.shape != (ny, nx):
        raise ValueError("sim['mask'] must have shape (ny, nx) matching sim['u'].")

    rho = float(ff.rho) if ff is not None else rho_sim
    mu = float(ff.mu) if ff is not None else mu_sim
    if ff is not None:
        if not np.isclose(rho, rho_sim, rtol=1e-6, atol=1e-9):
            raise ValueError(f"rho mismatch: ff.rho={rho} vs sim.rho={rho_sim}")
        if not np.isclose(mu, mu_sim, rtol=1e-6, atol=1e-9):
            raise ValueError(f"mu mismatch: ff.mu={mu} vs sim.mu={mu_sim}")

    def grad_scalar_center(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Center gradients with central differences, one-sided at domain boundaries."""
        dpdx = np.zeros_like(p)
        dpdy = np.zeros_like(p)

        dpdx[:, 1:-1] = (p[:, 2:] - p[:, :-2]) / (2.0 * dx)
        dpdx[:, 0] = (p[:, 1] - p[:, 0]) / dx
        dpdx[:, -1] = (p[:, -1] - p[:, -2]) / dx

        dpdy[1:-1, :] = (p[2:, :] - p[:-2, :]) / (2.0 * dy)
        dpdy[0, :] = (p[1, :] - p[0, :]) / dy
        dpdy[-1, :] = (p[-1, :] - p[-2, :]) / dy
        return dpdx, dpdy

    dilate_iters = int(getattr(ff, "obstacle_dilate_iters", 1)) if ff is not None else 1
    if dilate_iters < 0:
        raise ValueError("obstacle_dilate_iters must be >= 0")
    mask_eval = dilate_mask(mask_c, iters=dilate_iters) if dilate_iters > 0 else mask_c

    out = np.zeros((T - 1, ny, nx, 2), dtype=np.float32)

    # loop frames, compute force at centers for t=0..T-2
    for t in range(T - 1):
        uc = U[t, ..., 0]
        vc = U[t, ..., 1]
        uc_next = U[t + 1, ..., 0]
        vc_next = U[t + 1, ..., 1]
        p = P[t]

        # (a) centers -> faces (simple consistent mapping)
        u_faces = np.zeros((ny, nx + 1), dtype=np.float64)
        v_faces = np.zeros((ny + 1, nx), dtype=np.float64)
        u_faces[:, 1:-1] = 0.5 * (uc[:, :-1] + uc[:, 1:])
        u_faces[:, 0] = uc[:, 0]
        u_faces[:, -1] = uc[:, -1]
        v_faces[1:-1, :] = 0.5 * (vc[:-1, :] + vc[1:, :])
        v_faces[0, :] = vc[0, :]
        v_faces[-1, :] = vc[-1, :]

        # (b) semi-Lagrangian advection on faces, then back to centers
        u_adv_faces, v_adv_faces = advect_velocity_semilag(u_faces, v_faces, dx, dy, dt, mask_c=mask_c)
        uc_adv, vc_adv = faces_to_centers(u_adv_faces, v_adv_faces)

        # (c) convective term consistent with semi-Lagrangian transport
        adv_u = (uc - uc_adv) / dt
        adv_v = (vc - vc_adv) / dt

        # (d) forward time derivative
        du_dt = (uc_next - uc) / dt
        dv_dt = (vc_next - vc) / dt

        # (e) pressure gradient on centers
        dpdx, dpdy = grad_scalar_center(p)

        # (f) viscous term via face Laplacians mapped to centers
        lap_u_faces = laplace_u(u_faces, dx, dy)
        lap_v_faces = laplace_v(v_faces, dx, dy)
        lap_uc = 0.5 * (lap_u_faces[:, :-1] + lap_u_faces[:, 1:])
        lap_vc = 0.5 * (lap_v_faces[:-1, :] + lap_v_faces[1:, :])

        # (g) assemble
        fx = rho * (du_dt + adv_u) + dpdx - mu * lap_uc
        fy = rho * (dv_dt + adv_v) + dpdy - mu * lap_vc

        # (h) mask handling
        fx = fx.copy()
        fy = fy.copy()
        fx[mask_eval] = 0.0
        fy[mask_eval] = 0.0

        if not np.isfinite(fx).all() or not np.isfinite(fy).all():
            raise ValueError("solver_consistent force field contains NaN/inf")

        out[t, ..., 0] = fx.astype(np.float32)
        out[t, ..., 1] = fy.astype(np.float32)

    return out
    