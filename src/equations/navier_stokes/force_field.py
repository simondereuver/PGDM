# force_field.py
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Dict

import numpy as np

from .params import NSParamsMAC
from .solver import (
    advect_velocity_semilag,
    faces_to_centers,
    laplace_u,
    laplace_v,
    enforce_obstacle_faces,
    grad_phi_to_faces,
    apply_inflow_and_wall_bcs,
)

MTERM_CHANNEL_NAMES = (
    "material_x",
    "material_y",
    "gradp_x",
    "gradp_y",
    "visc_x",
    "visc_y",
)

_NS_FORCE_DEBUG_PRINTED = False


@dataclass
class ForceFieldParams:
    rho: float = 1.0
    mu: float = 1e-3
    obstacle_dilate_iters: int = 1
    invalid_stencil_iters: int | None = None
    invalid_wall_pad: int = 0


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

def compute_momentum_terms_step(
    uc: np.ndarray,
    vc: np.ndarray,
    uc_next: np.ndarray,
    vc_next: np.ndarray,
    p: np.ndarray,
    mask_c: np.ndarray,
    dx: float,
    dy: float,
    dt: float,
    rho: float,
    mu: float,
    obstacle_dilate_iters: int = 1,
    invalid_stencil_iters: int | None = None,
    invalid_wall_pad: int = 0,
    u_faces: np.ndarray | None = None,
    v_faces: np.ndarray | None = None,
    params: NSParamsMAC | None = None,
    yc: np.ndarray | None = None,
) -> np.ndarray:
    _, _, terms = compute_force_step(
        uc,
        vc,
        uc_next,
        vc_next,
        p,
        mask_c,
        dx,
        dy,
        dt,
        rho,
        mu,
        obstacle_dilate_iters=obstacle_dilate_iters,
        invalid_stencil_iters=invalid_stencil_iters,
        invalid_wall_pad=invalid_wall_pad,
        u_faces=u_faces,
        v_faces=v_faces,
        params=params,
        yc=yc,
        return_components=True,
    )

    material_x = terms["term_dt_x"] + terms["term_adv_x"]
    material_y = terms["term_dt_y"] + terms["term_adv_y"]
    gradp_x = terms["term_p_x"]
    gradp_y = terms["term_p_y"]
    visc_x = terms["term_visc_x"]
    visc_y = terms["term_visc_y"]

    out = np.stack(
        [material_x, material_y, gradp_x, gradp_y, visc_x, visc_y],
        axis=-1,
    ).astype(np.float32)

    if not np.isfinite(out).all():
        raise ValueError("momentum_terms contains NaN/inf")
    return out

def compute_momentum_terms_field(sim: Dict[str, np.ndarray], ff: ForceFieldParams) -> np.ndarray:
    required = {"u", "p", "dx", "dy", "dt_frame", "rho", "mu", "mask"}
    missing = [k for k in required if k not in sim]
    if missing:
        raise ValueError(f"sim missing required keys: {missing}")

    U = np.asarray(sim["u"], dtype=np.float64)
    P = np.asarray(sim["p"], dtype=np.float64)
    mask_c = np.asarray(sim["mask"], dtype=bool)
    dx = float(sim["dx"])
    dy = float(sim["dy"])
    dt = float(sim["dt_frame"])
    rho = float(sim["rho"])
    mu = float(sim["mu"])

    T, ny, nx, _ = U.shape
    out = np.zeros((T - 1, ny, nx, 6), dtype=np.float32)

    for t in range(T - 1):
        uc = U[t, ..., 0]
        vc = U[t, ..., 1]
        uc_next = U[t + 1, ..., 0]
        vc_next = U[t + 1, ..., 1]
        p_curr = P[t + 1]

        out[t] = compute_momentum_terms_step(
            uc,
            vc,
            uc_next,
            vc_next,
            p_curr,
            mask_c,
            dx,
            dy,
            dt,
            rho,
            mu,
            obstacle_dilate_iters=ff.obstacle_dilate_iters,
            invalid_stencil_iters=ff.invalid_stencil_iters,
            invalid_wall_pad=ff.invalid_wall_pad,
        )

    return out

def grad_p_solver_consistent_to_centers(
    p: np.ndarray,
    dx: float,
    dy: float,
    phi_outflow: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pressure/phi gradient mapped back to centers using the SAME face-gradient operator
    as the solver projection step.
    """
    gpx, gpy = grad_phi_to_faces(p, dx, dy, phi_outflow=phi_outflow)
    dpdx_c = 0.5 * (gpx[:, :-1] + gpx[:, 1:])
    dpdy_c = 0.5 * (gpy[:-1, :] + gpy[1:, :])
    return dpdx_c, dpdy_c


def compute_force_step(
    uc: np.ndarray,
    vc: np.ndarray,
    uc_next: np.ndarray,
    vc_next: np.ndarray,
    p: np.ndarray,
    mask_c: np.ndarray,
    dx: float,
    dy: float,
    dt: float,
    rho: float,
    mu: float,
    obstacle_dilate_iters: int = 1,
    invalid_stencil_iters: int | None = None,
    invalid_wall_pad: int = 0,
    u_faces: np.ndarray | None = None,
    v_faces: np.ndarray | None = None,
    params: NSParamsMAC | None = None,
    yc: np.ndarray | None = None,
    return_components: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """
    Recover the solver-consistent external/body force for ONE transition.

    Discrete step in solver:
        u_adv  = Advect(u^n)
        u_star = u_adv + dt * (nu * Lap(u_adv) + f/rho)
        u^{n+1} = Projection(u_star; p^{n+1})

    Rearranged:
        f = rho * (u^{n+1} - u_adv) / dt + grad(p^{n+1}) - mu * Lap(u_adv)

    Notes:
    - `p` must be the CURRENT-step projection scalar, i.e. the one associated with
      the transition from (uc,vc) -> (uc_next,vc_next). In your solver that is `p_new`.
    - If `params` and `yc` are provided, post-advection BCs are re-applied exactly like
      in the solver before the viscous term is evaluated.
    """
    if dt <= 0.0:
        raise ValueError("dt must be positive")

    uc = np.asarray(uc, dtype=np.float64)
    vc = np.asarray(vc, dtype=np.float64)
    uc_next = np.asarray(uc_next, dtype=np.float64)
    vc_next = np.asarray(vc_next, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    mask_c = np.asarray(mask_c, dtype=bool)

    if uc.shape != vc.shape or uc.shape != uc_next.shape or uc.shape != vc_next.shape or uc.shape != p.shape:
        raise ValueError("uc/vc/uc_next/vc_next/p must all have the same shape (ny, nx)")
    ny, nx = uc.shape
    if mask_c.shape != (ny, nx):
        raise ValueError("mask_c must have shape (ny, nx)")

    # Recover face velocities for the PREVIOUS state
    if u_faces is None or v_faces is None:
        u_faces_loc = np.zeros((ny, nx + 1), dtype=np.float64)
        v_faces_loc = np.zeros((ny + 1, nx), dtype=np.float64)

        u_faces_loc[:, 1:-1] = 0.5 * (uc[:, :-1] + uc[:, 1:])
        u_faces_loc[:, 0] = uc[:, 0]
        u_faces_loc[:, -1] = uc[:, -1]

        v_faces_loc[1:-1, :] = 0.5 * (vc[:-1, :] + vc[1:, :])
        v_faces_loc[0, :] = vc[0, :]
        v_faces_loc[-1, :] = vc[-1, :]
    else:
        u_faces_loc = np.asarray(u_faces, dtype=np.float64).copy()
        v_faces_loc = np.asarray(v_faces, dtype=np.float64).copy()
        if u_faces_loc.shape != (ny, nx + 1):
            raise ValueError(f"u_faces must have shape {(ny, nx + 1)}, got {u_faces_loc.shape}")
        if v_faces_loc.shape != (ny + 1, nx):
            raise ValueError(f"v_faces must have shape {(ny + 1, nx)}, got {v_faces_loc.shape}")

    enforce_obstacle_faces(u_faces_loc, v_faces_loc, mask_c)

    # Reproduce the solver advection stage
    u_adv_faces, v_adv_faces = advect_velocity_semilag(u_faces_loc, v_faces_loc, dx, dy, dt, mask_c=mask_c)

    # If we have the original solver params, re-apply BCs exactly like simulation_step()
    if params is not None:
        if yc is None:
            raise ValueError("yc must be provided when params is provided")
        apply_inflow_and_wall_bcs(u_adv_faces, v_adv_faces, params, np.asarray(yc, dtype=np.float64))

    enforce_obstacle_faces(u_adv_faces, v_adv_faces, mask_c)

    uc_adv, vc_adv = faces_to_centers(u_adv_faces, v_adv_faces)

    # Decompose rho * (u_next - u_adv) / dt as time-like + advective parts
    du_dt = (uc_next - uc) / dt
    dv_dt = (vc_next - vc) / dt
    adv_u = (uc - uc_adv) / dt
    adv_v = (vc - vc_adv) / dt

    # IMPORTANT: use the SAME gradient operator as the solver projection
    dpdx, dpdy = grad_p_solver_consistent_to_centers(p, dx, dy, phi_outflow=0.0)

    # IMPORTANT: viscous term must be evaluated on the ADVECTED state, matching the solver
    lap_u_faces = laplace_u(u_adv_faces, dx, dy)
    lap_v_faces = laplace_v(v_adv_faces, dx, dy)
    lap_uc = 0.5 * (lap_u_faces[:, :-1] + lap_u_faces[:, 1:])
    lap_vc = 0.5 * (lap_v_faces[:-1, :] + lap_v_faces[1:, :])

    global _NS_FORCE_DEBUG_PRINTED
    debug_force = os.environ.get("NS_FORCE_DEBUG", "0") == "1"
    if debug_force and (not _NS_FORCE_DEBUG_PRINTED):
        n_tail = min(5, nx)
        tail_mask = np.zeros((ny, nx), dtype=bool)
        tail_mask[:, nx - n_tail:] = True

        mask_eval_dbg = (
            dilate_mask(mask_c, iters=int(obstacle_dilate_iters))
            if int(obstacle_dilate_iters) > 0
            else mask_c
        )
        interior_mask = ~tail_mask
        fluid_mask = ~mask_eval_dbg

        tail_vals = np.abs(dpdx[tail_mask & fluid_mask])
        interior_vals = np.abs(dpdx[interior_mask & fluid_mask])

        tail_vals = tail_vals[np.isfinite(tail_vals)]
        interior_vals = interior_vals[np.isfinite(interior_vals)]

        def _p(v: np.ndarray, q: float) -> float:
            if v.size == 0:
                return float("nan")
            return float(np.percentile(v, q))

        print(
            "NS_FORCE_DEBUG dpdx tails: "
            f"outflow_last{n_tail} p99={_p(tail_vals, 99.0):.3e} p99.9={_p(tail_vals, 99.9):.3e} | "
            f"interior p99={_p(interior_vals, 99.0):.3e} p99.9={_p(interior_vals, 99.9):.3e}"
        )
        _NS_FORCE_DEBUG_PRINTED = True

    term_dt_x = rho * du_dt
    term_dt_y = rho * dv_dt
    term_adv_x = rho * adv_u
    term_adv_y = rho * adv_v
    term_p_x = dpdx
    term_p_y = dpdy
    term_visc_x = -mu * lap_uc
    term_visc_y = -mu * lap_vc

    fx = term_dt_x + term_adv_x + term_p_x + term_visc_x
    fy = term_dt_y + term_adv_y + term_p_y + term_visc_y

    dilate_iters = int(obstacle_dilate_iters)
    if dilate_iters < 0:
        raise ValueError("obstacle_dilate_iters must be >= 0")

    if invalid_stencil_iters is None:
        stencil_iters = max(2, dilate_iters)
    else:
        stencil_iters = int(invalid_stencil_iters)
    if stencil_iters < 0:
        raise ValueError("invalid_stencil_iters must be >= 0")

    touches_solid = dilate_mask(mask_c, iters=stencil_iters) if stencil_iters > 0 else mask_c
    valid = ~touches_solid

    wall_pad = int(invalid_wall_pad)
    if wall_pad < 0:
        raise ValueError("invalid_wall_pad must be >= 0")
    if wall_pad > 0:
        valid = valid.copy()
        wp = min(wall_pad, min(ny, nx) // 2)
        if wp > 0:
            valid[:wp, :] = False
            valid[-wp:, :] = False
            valid[:, :wp] = False
            valid[:, -wp:] = False

    fx = fx.copy()
    fy = fy.copy()
    fx[~valid] = 0.0
    fy[~valid] = 0.0

    term_dt_x = term_dt_x.copy()
    term_dt_y = term_dt_y.copy()
    term_adv_x = term_adv_x.copy()
    term_adv_y = term_adv_y.copy()
    term_p_x = term_p_x.copy()
    term_p_y = term_p_y.copy()
    term_visc_x = term_visc_x.copy()
    term_visc_y = term_visc_y.copy()

    term_dt_x[~valid] = 0.0
    term_dt_y[~valid] = 0.0
    term_adv_x[~valid] = 0.0
    term_adv_y[~valid] = 0.0
    term_p_x[~valid] = 0.0
    term_p_y[~valid] = 0.0
    term_visc_x[~valid] = 0.0
    term_visc_y[~valid] = 0.0

    if not np.isfinite(fx).all() or not np.isfinite(fy).all():
        raise ValueError("solver_consistent force field contains NaN/inf")

    if return_components:
        terms: dict[str, np.ndarray] = {
            "term_dt_x": term_dt_x,
            "term_dt_y": term_dt_y,
            "term_adv_x": term_adv_x,
            "term_adv_y": term_adv_y,
            "term_p_x": term_p_x,
            "term_p_y": term_p_y,
            "term_visc_x": term_visc_x,
            "term_visc_y": term_visc_y,
            "valid_mask": valid,
            "uc_adv": uc_adv,
            "vc_adv": vc_adv,
        }
        return fx, fy, terms

    return fx, fy


def compute_force_field(sim: Dict[str, np.ndarray], ff: ForceFieldParams, *, debug: bool = False) -> np.ndarray:
    """
    Fallback/debug recovery from saved frames only.

    This is exact only when the saved frames correspond to consecutive solver steps
    (e.g. save_stride == 1), or when you explicitly interpret the result as a coarse
    interval residual. The preferred path is the solver-generated sim['force'].
    """
    required = {"u", "p", "dx", "dy", "dt_frame", "rho", "mu", "mask"}
    missing = [k for k in required if k not in sim]
    if missing:
        raise ValueError(f"sim missing required keys: {missing}")

    U = np.asarray(sim["u"], dtype=np.float64)
    P = np.asarray(sim["p"], dtype=np.float64)
    mask_c = np.asarray(sim["mask"], dtype=bool)
    dx = float(sim["dx"])
    dy = float(sim["dy"])
    dt = float(sim["dt_frame"])
    rho_sim = float(sim["rho"])
    mu_sim = float(sim["mu"])

    if dt <= 0:
        raise ValueError("sim['dt_frame'] must be positive.")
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

    dilate_iters = int(getattr(ff, "obstacle_dilate_iters", 1)) if ff is not None else 1
    if dilate_iters < 0:
        raise ValueError("obstacle_dilate_iters must be >= 0")
    stencil_iters = getattr(ff, "invalid_stencil_iters", None) if ff is not None else None
    wall_pad = int(getattr(ff, "invalid_wall_pad", 0)) if ff is not None else 0

    out = np.zeros((T - 1, ny, nx, 2), dtype=np.float32)

    for t in range(T - 1):
        uc = U[t, ..., 0]
        vc = U[t, ..., 1]
        uc_next = U[t + 1, ..., 0]
        vc_next = U[t + 1, ..., 1]

        # Use p at the END of the interval, because that is the projection scalar
        # associated with the transition into frame t+1.
        p_curr = P[t + 1]

        fx, fy = compute_force_step(
            uc,
            vc,
            uc_next,
            vc_next,
            p_curr,
            mask_c,
            dx,
            dy,
            dt,
            rho,
            mu,
            obstacle_dilate_iters=dilate_iters,
            invalid_stencil_iters=stencil_iters,
            invalid_wall_pad=wall_pad,
        )

        if debug:
            abs_in = np.maximum(np.abs(fx[mask_c]), np.abs(fy[mask_c])) if np.any(mask_c) else np.array([], dtype=np.float64)
            abs_out = np.maximum(np.abs(fx[~mask_c]), np.abs(fy[~mask_c])) if np.any(~mask_c) else np.array([], dtype=np.float64)
            max_abs_inside = float(np.max(abs_in)) if abs_in.size > 0 else 0.0
            max_abs_outside = float(np.max(abs_out)) if abs_out.size > 0 else 0.0
            print(
                f"[force_debug t={t}] pre-mask max_abs_inside={max_abs_inside:.3e} "
                f"max_abs_outside={max_abs_outside:.3e}"
            )

            tol = 1e-12
            in_fx_max = float(np.max(np.abs(fx[mask_c]))) if np.any(mask_c) else 0.0
            in_fy_max = float(np.max(np.abs(fy[mask_c]))) if np.any(mask_c) else 0.0
            if in_fx_max > tol or in_fy_max > tol:
                bad_metric = np.maximum(np.abs(fx), np.abs(fy))
                bad_metric[~mask_c] = -np.inf
                flat_idx = np.argpartition(bad_metric.ravel(), -10)[-10:]
                flat_idx = flat_idx[np.argsort(bad_metric.ravel()[flat_idx])[::-1]]
                print("[force_debug] Post-mask inside-solid force assertion failed.")
                print(f"[force_debug] max|fx|_inside={in_fx_max:.3e}, max|fy|_inside={in_fy_max:.3e}, tol={tol:.1e}")
                print("[force_debug] Top offending solid-cell indices (j,i,fx,fy,max_abs):")
                for idx_flat in flat_idx:
                    val = bad_metric.ravel()[idx_flat]
                    if not np.isfinite(val) or val < 0:
                        continue
                    j, i = np.unravel_index(int(idx_flat), bad_metric.shape)
                    print(
                        f"  ({int(j)}, {int(i)}): fx={float(fx[j, i]):.6e}, "
                        f"fy={float(fy[j, i]):.6e}, max_abs={float(val):.6e}"
                    )
                raise ValueError("Forces inside solid are non-zero after masking.")

        out[t, ..., 0] = fx.astype(np.float32)
        out[t, ..., 1] = fy.astype(np.float32)

    return out