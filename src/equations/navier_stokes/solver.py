# solver.py
"""
2D incompressible Navier-Stokes on a MAC (staggered) grid with an obstacle mask.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.ndimage import distance_transform_edt

from .params import NSParamsMAC
from .obstacles import obstacle_factory

######### Grid + obstacle ########

def make_grid(params: NSParamsMAC) -> Tuple[np.ndarray, np.ndarray, float, float]:
    dx = params.lx / params.nx
    dy = params.ly / params.ny
    xc = (np.arange(params.nx) + 0.5) * dx
    yc = (np.arange(params.ny) + 0.5) * dy
    return xc.astype(np.float64), yc.astype(np.float64), float(dx), float(dy)


def inflow_profile(yc: np.ndarray, ly: float, u_in_max: float, kind: str) -> np.ndarray:
    if kind == "uniform":
        return np.full_like(yc, u_in_max, dtype=np.float64)
    if kind == "poiseuille":
        y = yc
        return 4.0 * u_in_max * y * (ly - y) / (ly * ly)
    raise ValueError(f"Unknown inflow_type: {kind}, currently supported: uniform, poiseuille")


def sdf_from_mask(mask: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """
    Signed distance field (negative inside obstacle).
    Uses Euclidean distance transform with anisotropic sampling.
    mask: True for solid/obstacle.
    """
    mask = mask.astype(bool)

    # distance_transform_edt computes distance to the nearest zero
    # For fluid (~mask): distance to nearest solid cell (where ~mask == 0)
    dist_out = distance_transform_edt(~mask, sampling=(dy, dx)).astype(np.float64)

    # For solid (mask): distance to nearest fluid cell (where mask == 0)
    dist_in = distance_transform_edt(mask, sampling=(dy, dx)).astype(np.float64)

    sdf = dist_out
    sdf[mask] = -dist_in[mask]
    return sdf


######## MAC operators ########

def faces_to_centers(u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    uc = 0.5 * (u[:, :-1] + u[:, 1:])
    vc = 0.5 * (v[:-1, :] + v[1:, :])
    return uc, vc


def div_mac(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
    return (u[:, 1:] - u[:, :-1]) / dx + (v[1:, :] - v[:-1, :]) / dy

def abs_stats_on_fluid(a: np.ndarray, fluid_mask: np.ndarray) -> dict[str, float]:
    """
    Compute abs-value diagnostics on fluid cells only.
    Returns max / p99 / mean / std of |a|.
    """
    vals = np.abs(np.asarray(a, dtype=np.float64)[fluid_mask])
    if vals.size == 0:
        return {
            "max": 0.0,
            "p99": 0.0,
            "mean": 0.0,
            "std": 0.0,
        }
    return {
        "max": float(np.max(vals)),
        "p99": float(np.percentile(vals, 99.0)),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
    }

def grad_phi_to_faces(
    phi: np.ndarray,
    dx: float,
    dy: float,
    phi_outflow: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gradient of phi (centers) to faces.

    BCs:
      - x=0 (inflow): Neumann -> gx[:,0]=0
      - x=L (outflow): Dirichlet -> phi boundary = phi_outflow
      - y walls: Neumann -> gy[0]=gy[ny]=0
    """
    ny, nx = phi.shape
    gx = np.zeros((ny, nx + 1), dtype=np.float64)
    gy = np.zeros((ny + 1, nx), dtype=np.float64)

    gx[:, 1:nx] = (phi[:, 1:] - phi[:, :-1]) / dx
    gx[:, 0] = 0.0
    gx[:, nx] = (phi_outflow - phi[:, nx - 1]) / dx

    gy[1:ny, :] = (phi[1:, :] - phi[:-1, :]) / dy
    gy[0, :] = 0.0
    gy[ny, :] = 0.0
    return gx, gy


def laplace_u(u: np.ndarray, dx: float, dy: float) -> np.ndarray:
    out = np.zeros_like(u)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    out[:, 1:-1] += (u[:, 2:] - 2.0 * u[:, 1:-1] + u[:, :-2]) * inv_dx2
    out[1:-1, :] += (u[2:, :] - 2.0 * u[1:-1, :] + u[:-2, :]) * inv_dy2

    out[0, :] = out[1, :]
    out[-1, :] = out[-2, :]
    out[:, 0] = out[:, 1]
    out[:, -1] = out[:, -2]
    return out


def laplace_v(v: np.ndarray, dx: float, dy: float) -> np.ndarray:
    out = np.zeros_like(v)
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    out[:, 1:-1] += (v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]) * inv_dx2
    out[1:-1, :] += (v[2:, :] - 2.0 * v[1:-1, :] + v[:-2, :]) * inv_dy2

    out[0, :] = out[1, :]
    out[-1, :] = out[-2, :]
    out[:, 0] = out[:, 1]
    out[:, -1] = out[:, -2]
    return out


######## Semi-Lagrangian advection ########

def sample_bilinear_center(qc: np.ndarray, x: np.ndarray, y: np.ndarray, dx: float, dy: float) -> np.ndarray:
    ny, nx = qc.shape
    ix = x / dx - 0.5
    iy = y / dy - 0.5

    ix0 = np.floor(ix).astype(int)
    iy0 = np.floor(iy).astype(int)
    ix1 = ix0 + 1
    iy1 = iy0 + 1

    ix0 = np.clip(ix0, 0, nx - 1)
    ix1 = np.clip(ix1, 0, nx - 1)
    iy0 = np.clip(iy0, 0, ny - 1)
    iy1 = np.clip(iy1, 0, ny - 1)

    sx = ix - ix0
    sy = iy - iy0

    q00 = qc[iy0, ix0]
    q10 = qc[iy0, ix1]
    q01 = qc[iy1, ix0]
    q11 = qc[iy1, ix1]

    return (1.0 - sx) * (1.0 - sy) * q00 + sx * (1.0 - sy) * q10 + (1.0 - sx) * sy * q01 + sx * sy * q11


def advect_velocity_semilag(
    u: np.ndarray,
    v: np.ndarray,
    dx: float,
    dy: float,
    dt: float,
    mask_c: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    uc, vc = faces_to_centers(u, v)
    ny, nx = uc.shape

    if mask_c is not None:
        uc = uc.copy()
        vc = vc.copy()
        uc[mask_c] = 0.0
        vc[mask_c] = 0.0

    xs = (np.arange(nx) + 0.5) * dx
    ys = (np.arange(ny) + 0.5) * dy
    X, Y = np.meshgrid(xs, ys)

    Xb = X - dt * uc
    Yb = Y - dt * vc
    Xb = np.clip(Xb, 0.5 * dx, (nx - 0.5) * dx)
    Yb = np.clip(Yb, 0.5 * dy, (ny - 0.5) * dy)

    uc_new = sample_bilinear_center(uc, Xb, Yb, dx, dy)
    vc_new = sample_bilinear_center(vc, Xb, Yb, dx, dy)

    if mask_c is not None:
        ix = np.clip((Xb / dx - 0.5).astype(int), 0, nx - 1)
        iy = np.clip((Yb / dy - 0.5).astype(int), 0, ny - 1)
        solid = mask_c[iy, ix]
        if np.any(solid):
            uc_new = uc_new.copy()
            vc_new = vc_new.copy()
            uc_new[solid] = 0.0
            vc_new[solid] = 0.0

    u_new = np.zeros_like(u)
    v_new = np.zeros_like(v)

    u_new[:, 1:-1] = 0.5 * (uc_new[:, :-1] + uc_new[:, 1:])
    u_new[:, 0] = uc_new[:, 0]
    u_new[:, -1] = uc_new[:, -1]

    v_new[1:-1, :] = 0.5 * (vc_new[:-1, :] + vc_new[1:, :])
    v_new[0, :] = vc_new[0, :]
    v_new[-1, :] = vc_new[-1, :]

    return u_new, v_new


def apply_inflow_and_wall_bcs(u: np.ndarray, v: np.ndarray, params: NSParamsMAC, yc: np.ndarray) -> None:
    """
    Velocity boundary conditions:
      - walls: no-slip (v=0 at y boundaries; u forced near walls)
      - inflow: u[:,0]=profile, v[:,0]=0
      - outflow: no explicit velocity BC (projection controls flux via phi Dirichlet)
    """
    prof = inflow_profile(yc, params.ly, params.u_in_max, params.inflow_type)
    u[:, 0] = prof
    v[:, 0] = 0.0

    # walls, applied after inflow so uniform inflow does not violate no-slip at the corners
    u[0, :] = 0.0
    u[-1, :] = 0.0
    v[0, :] = 0.0
    v[-1, :] = 0.0


def enforce_obstacle_faces(
    u: np.ndarray,
    v: np.ndarray,
    mask_c: np.ndarray,
    *,
    return_masks: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Clamp face velocities inside solids, optionally return solid face masks.

    solid_u: (ny, nx+1) faces adjacent to solid center cells
    solid_v: (ny+1, nx) faces adjacent to solid center cells
    """
    ny, nx = mask_c.shape

    solid_u = np.zeros((ny, nx + 1), dtype=bool)
    solid_u[:, 1:nx] = mask_c[:, :-1] | mask_c[:, 1:]
    solid_u[:, 0] = mask_c[:, 0]
    solid_u[:, nx] = mask_c[:, nx - 1]
    u[solid_u] = 0.0

    solid_v = np.zeros((ny + 1, nx), dtype=bool)
    solid_v[1:ny, :] = mask_c[:-1, :] | mask_c[1:, :]
    solid_v[0, :] = mask_c[0, :]
    solid_v[ny, :] = mask_c[ny - 1, :]
    v[solid_v] = 0.0

    if return_masks:
        return solid_u, solid_v
    return None


def poisson_matrix_init(
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    mask_c: np.ndarray,
) -> sp.csr_matrix:
    """
    Build A ≈ (-∇²) on centers with mixed domain BCs and solid obstacle masking.

    Domain BCs:
      - Neumann on x=0, y=0, y=Ly
      - Dirichlet phi=0 on x=L (outflow)

    Obstacle handling:
      - For solid cells: phi is pinned to 0.
      - For fluid cells: couplings across faces adjacent to solids are removed (Neumann at obstacle).
    """
    if mask_c.shape != (ny, nx):
        raise ValueError("mask_c must have shape (ny, nx)")

    n = nx * ny
    inv_dx2 = 1.0 / (dx * dx)
    inv_dy2 = 1.0 / (dy * dy)

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    def idx(j: int, i: int) -> int:
        return j * nx + i

    for j in range(ny):
        for i in range(nx):
            k = idx(j, i)

            if bool(mask_c[j, i]):
                rows.append(k)
                cols.append(k)
                data.append(1.0)
                continue

            diag = 0.0

            # left: Neumann
            if i > 0 and (not bool(mask_c[j, i - 1])):
                rows.append(k)
                cols.append(idx(j, i - 1))
                data.append(-inv_dx2)
                diag += inv_dx2

            # right: Dirichlet at outflow when i==nx-1
            if i < nx - 1:
                if not bool(mask_c[j, i + 1]):
                    rows.append(k)
                    cols.append(idx(j, i + 1))
                    data.append(-inv_dx2)
                    diag += inv_dx2
            else:
                diag += inv_dx2

            # bottom: Neumann
            if j > 0 and (not bool(mask_c[j - 1, i])):
                rows.append(k)
                cols.append(idx(j - 1, i))
                data.append(-inv_dy2)
                diag += inv_dy2

            # top: Neumann
            if j < ny - 1 and (not bool(mask_c[j + 1, i])):
                rows.append(k)
                cols.append(idx(j + 1, i))
                data.append(-inv_dy2)
                diag += inv_dy2

            rows.append(k)
            cols.append(k)
            data.append(diag)

    return sp.csr_matrix((data, (rows, cols)), shape=(n, n))


def solve_poisson(
    A: sp.csr_matrix,
    rhs: np.ndarray,
    factor: Optional[object],
    tol: float,
    maxiter: int,
) -> np.ndarray:
    ny, nx = rhs.shape
    b = rhs.reshape(-1).astype(np.float64)

    if factor is not None:
        phi_flat = factor(b)
        return np.asarray(phi_flat, dtype=np.float64).reshape(ny, nx)

    phi_flat, info = spla.cg(A, b, rtol=tol, atol=0.0, maxiter=maxiter)
    if info < 0:
        raise RuntimeError("Poisson CG failed with an illegal input or breakdown.")
    if info > 0:
        raise RuntimeError(f"Poisson CG did not converge within {maxiter} iterations (info={info}).")

    return phi_flat.reshape(ny, nx)


def project_velocity(
    u_star: np.ndarray,
    v_star: np.ndarray,
    params: NSParamsMAC,
    dx: float,
    dy: float,
    yc: np.ndarray,
    A: sp.csr_matrix,
    A_factor: Optional[object],
    mask_c: np.ndarray,
    *,
    return_diag: bool = False,
):
    """
    Project a face-velocity field onto a divergence-controlled field using the same
    BC/obstacle logic as the main solver step.

    Returns:
      if return_diag is False:
          u_new, v_new, phi
      else:
          u_new, v_new, phi, diag
    """
    fluid_mask = ~mask_c.astype(bool)

    apply_inflow_and_wall_bcs(u_star, v_star, params, yc)
    solid_u, solid_v = enforce_obstacle_faces(u_star, v_star, mask_c, return_masks=True)

    fixed_u = np.zeros_like(u_star, dtype=bool)
    fixed_v = np.zeros_like(v_star, dtype=bool)
    fixed_u[:, 0] = True
    fixed_u[0, :] = True
    fixed_u[-1, :] = True
    fixed_v[:, 0] = True
    fixed_v[0, :] = True
    fixed_v[-1, :] = True

    div_star = div_mac(u_star, v_star, dx, dy).astype(np.float64)
    div_star = div_star.copy()
    div_star[mask_c] = 0.0

    rhs_lap = (params.rho / params.dt) * div_star  # ∇²phi = rhs_lap
    phi = solve_poisson(A, -rhs_lap, A_factor, params.poisson_tol, params.poisson_maxiter)

    gpx, gpy = grad_phi_to_faces(phi, dx, dy, phi_outflow=0.0)

    u_new = u_star.copy()
    v_new = v_star.copy()
    upd_u = ~(solid_u | fixed_u)
    upd_v = ~(solid_v | fixed_v)

    scale = params.dt / params.rho
    u_new[upd_u] -= scale * gpx[upd_u]
    v_new[upd_v] -= scale * gpy[upd_v]

    apply_inflow_and_wall_bcs(u_new, v_new, params, yc)
    enforce_obstacle_faces(u_new, v_new, mask_c)

    if not return_diag:
        return u_new, v_new, phi

    div_post = div_mac(u_new, v_new, dx, dy).astype(np.float64)
    div_post = div_post.copy()
    div_post[mask_c] = 0.0

    phi_stats = abs_stats_on_fluid(phi, fluid_mask)
    div_star_stats = abs_stats_on_fluid(div_star, fluid_mask)
    div_post_stats = abs_stats_on_fluid(div_post, fluid_mask)

    diag = {
        "phi_abs_max": phi_stats["max"],
        "phi_abs_p99": phi_stats["p99"],
        "phi_abs_mean": phi_stats["mean"],
        "phi_abs_std": phi_stats["std"],
        "div_star_abs_max": div_star_stats["max"],
        "div_star_abs_p99": div_star_stats["p99"],
        "div_star_abs_mean": div_star_stats["mean"],
        "div_star_abs_std": div_star_stats["std"],
        "div_post_abs_max": div_post_stats["max"],
        "div_post_abs_p99": div_post_stats["p99"],
        "div_post_abs_mean": div_post_stats["mean"],
        "div_post_abs_std": div_post_stats["std"],
    }

    return u_new, v_new, phi, diag


def simulation_step(
    u: np.ndarray,
    v: np.ndarray,
    p: np.ndarray,
    params: NSParamsMAC,
    dx: float,
    dy: float,
    yc: np.ndarray,
    A: sp.csr_matrix,
    A_factor: Optional[object],
    mask_c: np.ndarray,
    external_force: Optional[np.ndarray] = None,  # (ny,nx,2) at centers
    *,
    return_diag: bool = False,
):
    apply_inflow_and_wall_bcs(u, v, params, yc)
    enforce_obstacle_faces(u, v, mask_c)

    # CFL sanity
    uc0, vc0 = faces_to_centers(u, v)
    umax = float(np.max(np.abs(uc0))) + 1e-12
    vmax = float(np.max(np.abs(vc0))) + 1e-12
    dt_cfl = params.cfl_safety * min(dx / umax, dy / vmax)
    if params.dt > dt_cfl and params.raise_on_cfl:
        raise ValueError(f"dt={params.dt:g} violates CFL ~ {dt_cfl:g}")

    # Advection
    u_adv, v_adv = advect_velocity_semilag(u, v, dx, dy, params.dt, mask_c=mask_c)
    apply_inflow_and_wall_bcs(u_adv, v_adv, params, yc)
    enforce_obstacle_faces(u_adv, v_adv, mask_c)

    # Diffusion (explicit)
    nu = params.mu / params.rho
    u_diff = nu * laplace_u(u_adv, dx, dy)
    v_diff = nu * laplace_v(v_adv, dx, dy)

    # External force at centers -> faces
    fx_u = np.zeros_like(u_adv)
    fy_v = np.zeros_like(v_adv)
    if external_force is not None:
        fx_c = (external_force[..., 0] / params.rho).astype(np.float64)
        fy_c = (external_force[..., 1] / params.rho).astype(np.float64)

        fx_u[:, 1:-1] = 0.5 * (fx_c[:, :-1] + fx_c[:, 1:])
        fx_u[:, 0] = fx_c[:, 0]
        fx_u[:, -1] = fx_c[:, -1]

        fy_v[1:-1, :] = 0.5 * (fy_c[:-1, :] + fy_c[1:, :])
        fy_v[0, :] = fy_c[0, :]
        fy_v[-1, :] = fy_c[-1, :]

    # Tentative velocity
    u_star = u_adv + params.dt * (u_diff + fx_u)
    v_star = v_adv + params.dt * (v_diff + fy_v)

    # Projection
    proj_out = project_velocity(
        u_star,
        v_star,
        params,
        dx,
        dy,
        yc,
        A,
        A_factor,
        mask_c,
        return_diag=return_diag,
    )

    if return_diag:
        u_new, v_new, p_new, diag = proj_out
        return u_new, v_new, p_new, diag

    u_new, v_new, p_new = proj_out
    return u_new, v_new, p_new
    
def run_simulation(
    params: NSParamsMAC,
) -> Dict[str, np.ndarray]:
    """Run NS rollout and save coarse observations.

    Args:
        params: Solver/grid/physics configuration.
    """
    xc, yc, dx, dy = make_grid(params)
    ny, nx = params.ny, params.nx

    # Initial field: fully developed inflow profile everywhere in x
    prof0 = inflow_profile(yc, params.ly, params.u_in_max, params.inflow_type)
    u = np.broadcast_to(prof0[:, None], (ny, nx + 1)).astype(np.float64).copy()
    v = np.zeros((ny + 1, nx), dtype=np.float64)
    p = np.zeros((ny, nx), dtype=np.float64)

    if params.obstacle_mask is None:
        params.obstacle_mask = obstacle_factory(params, xc, yc)
    mask_c = params.obstacle_mask.astype(bool)
    sdf = sdf_from_mask(mask_c, dx, dy)

    A = poisson_matrix_init(nx, ny, dx, dy, mask_c)

    A_factor = None
    if params.use_factorized_poisson:
        try:
            A_factor = spla.factorized(A.tocsc())
        except Exception:
            A_factor = None

    stride = max(1, int(params.save_stride))
    if params.steps % stride != 0:
        raise RuntimeError("steps must be a multiple of save_stride")

    T_force = params.steps // stride
    n_save = T_force + 1

    total_proj_calls = 1 + int(params.warmup_steps) + int(params.steps)

    diag_phi_abs_max = np.zeros((total_proj_calls,), dtype=np.float32)
    diag_phi_abs_p99 = np.zeros((total_proj_calls,), dtype=np.float32)

    diag_div_star_abs_max = np.zeros((total_proj_calls,), dtype=np.float32)
    diag_div_star_abs_p99 = np.zeros((total_proj_calls,), dtype=np.float32)

    diag_div_post_abs_max = np.zeros((total_proj_calls,), dtype=np.float32)
    diag_div_post_abs_p99 = np.zeros((total_proj_calls,), dtype=np.float32)

    diag_is_saved_frame = np.zeros((total_proj_calls,), dtype=np.uint8)
    diag_saved_frame_index = -np.ones((total_proj_calls,), dtype=np.int32)

    proj_idx = 0
    
    # Saved center observation fields
    Uc = np.zeros((n_save, ny, nx, 2), dtype=np.float32)
    Pc = np.zeros((n_save, ny, nx), dtype=np.float32)
    Div = np.zeros((n_save, ny, nx), dtype=np.float32) if params.save_div else None

    # Saved face fields for exact replay / diagnostics
    U_faces = np.zeros((n_save, ny, nx + 1), dtype=np.float32)
    V_faces = np.zeros((n_save, ny + 1, nx), dtype=np.float32)

    # Initial projection
    apply_inflow_and_wall_bcs(u, v, params, yc)
    enforce_obstacle_faces(u, v, mask_c)
    u, v, p, diag = project_velocity(
        u, v, params, dx, dy, yc, A, A_factor, mask_c, return_diag=True
    )

    diag_phi_abs_max[proj_idx] = np.float32(diag["phi_abs_max"])
    diag_phi_abs_p99[proj_idx] = np.float32(diag["phi_abs_p99"])
    diag_div_star_abs_max[proj_idx] = np.float32(diag["div_star_abs_max"])
    diag_div_star_abs_p99[proj_idx] = np.float32(diag["div_star_abs_p99"])
    diag_div_post_abs_max[proj_idx] = np.float32(diag["div_post_abs_max"])
    diag_div_post_abs_p99[proj_idx] = np.float32(diag["div_post_abs_p99"])
    diag_is_saved_frame[proj_idx] = 1
    diag_saved_frame_index[proj_idx] = 0
    proj_idx += 1

    # Optional warmup (no forcing)
    for _ in range(int(params.warmup_steps)):
        u, v, p, diag = simulation_step(
            u, v, p,
            params, dx, dy, yc, A, A_factor, mask_c,
            external_force=None,
            return_diag=True,
        )

        diag_phi_abs_max[proj_idx] = np.float32(diag["phi_abs_max"])
        diag_phi_abs_p99[proj_idx] = np.float32(diag["phi_abs_p99"])
        diag_div_star_abs_max[proj_idx] = np.float32(diag["div_star_abs_max"])
        diag_div_star_abs_p99[proj_idx] = np.float32(diag["div_star_abs_p99"])
        diag_div_post_abs_max[proj_idx] = np.float32(diag["div_post_abs_max"])
        diag_div_post_abs_p99[proj_idx] = np.float32(diag["div_post_abs_p99"])
        proj_idx += 1

    expected_force_shape = (T_force, ny, nx, 2)

    # Active observation pipeline is force-free.
    force_true = np.zeros(expected_force_shape, dtype=np.float32)

    if force_true.shape != expected_force_shape:
        raise ValueError(
            f"force schedule must have shape {expected_force_shape}, got {force_true.shape}"
        )
    if not np.isfinite(force_true).all():
        raise ValueError("force schedule contains NaN or inf values")

    # Replay contract: obstacle cells must be exactly zero in each coarse frame.
    obs_vals = force_true[:, mask_c, :]
    if obs_vals.size > 0 and not np.all(obs_vals == 0.0):
        max_obs = float(np.max(np.abs(obs_vals)))
        raise ValueError(
            "force schedule must be exactly zero on obstacle cells; "
            f"max |F| on obstacles = {max_obs:.3e}"
        )

    force_true = force_true.astype(np.float32, copy=False)

    if params.force_debug:
        print(f"[force_schedule] source=disabled shape={force_true.shape} mean|F|=0.000e+00")

    # Save initial coarse frame
    save_idx = 0
    uc, vc = faces_to_centers(u, v)
    Uc[save_idx, ..., 0] = uc.astype(np.float32)
    Uc[save_idx, ..., 1] = vc.astype(np.float32)
    Pc[save_idx] = p.astype(np.float32)
    U_faces[save_idx] = u.astype(np.float32)
    V_faces[save_idx] = v.astype(np.float32)

    if params.save_div:
        d = div_mac(u, v, dx, dy).astype(np.float32)
        d[mask_c] = 0.0
        Div[save_idx] = d

    save_idx += 1

    # Main coarse loop: each coarse interval uses ONE fixed true force field
    for k in range(T_force):
        Fk = force_true[k].astype(np.float64)

        last_proj_idx_this_frame = -1
        for _ in range(stride):
            u, v, p, diag = simulation_step(
                u, v, p,
                params, dx, dy, yc, A, A_factor, mask_c,
                external_force=Fk,
                return_diag=True,
            )

            diag_phi_abs_max[proj_idx] = np.float32(diag["phi_abs_max"])
            diag_phi_abs_p99[proj_idx] = np.float32(diag["phi_abs_p99"])
            diag_div_star_abs_max[proj_idx] = np.float32(diag["div_star_abs_max"])
            diag_div_star_abs_p99[proj_idx] = np.float32(diag["div_star_abs_p99"])
            diag_div_post_abs_max[proj_idx] = np.float32(diag["div_post_abs_max"])
            diag_div_post_abs_p99[proj_idx] = np.float32(diag["div_post_abs_p99"])

            last_proj_idx_this_frame = proj_idx
            proj_idx += 1

        uc, vc = faces_to_centers(u, v)
        Uc[save_idx, ..., 0] = uc.astype(np.float32)
        Uc[save_idx, ..., 1] = vc.astype(np.float32)
        Pc[save_idx] = p.astype(np.float32)
        U_faces[save_idx] = u.astype(np.float32)
        V_faces[save_idx] = v.astype(np.float32)

        if params.save_div:
            d = div_mac(u, v, dx, dy).astype(np.float32)
            d[mask_c] = 0.0
            Div[save_idx] = d

        if last_proj_idx_this_frame >= 0:
            diag_is_saved_frame[last_proj_idx_this_frame] = 1
            diag_saved_frame_index[last_proj_idx_this_frame] = save_idx

        save_idx += 1
        
    if save_idx != n_save:
        raise RuntimeError(
            f"Expected to save {n_save} frames, but saved {save_idx}."
        )

    if proj_idx != total_proj_calls:
        raise RuntimeError(
            f"Expected {total_proj_calls} projection diagnostics, got {proj_idx}"
        )
    dt_base = float(params.dt)
    dt_frame = dt_base * stride

    inflow_flux = float(np.sum(u[:, 0]) * dy)
    outflow_flux = float(np.sum(u[:, -1]) * dy)

    cx = float(params.obstacle_cx)
    cy = float(params.obstacle_cy)
    x_rel = (xc - cx).astype(np.float32)
    y_rel = (yc - cy).astype(np.float32)

    out: Dict[str, np.ndarray] = {
        "x": x_rel,
        "y": y_rel,
        "x_abs": xc.astype(np.float32),
        "y_abs": yc.astype(np.float32),
        "dx": np.float32(dx),
        "dy": np.float32(dy),
        "dt_base": np.float32(dt_base),
        "dt_frame": np.float32(dt_frame),
        "save_stride": np.int32(stride),
        "rho": np.float32(params.rho),
        "mu": np.float32(params.mu),

        # center observation fields
        "u": Uc,                        # (T_obs, ny, nx, 2)
        "p": Pc,                        # (T_obs, ny, nx)

        # exact replay fields
        "u_faces": U_faces,             # (T_obs, ny, nx+1)
        "v_faces": V_faces,             # (T_obs, ny+1, nx)

        # true learnable target
        "force": force_true.astype(np.float32),       # backward-compatible name
        "force_true": force_true.astype(np.float32),  # explicit name

        "div": Div,
        "mask": mask_c.astype(np.uint8),
        "sdf": sdf.astype(np.float32),
        "obstacle_center": np.array([cx, cy], dtype=np.float32),
        "flux_end": np.array([inflow_flux, outflow_flux], dtype=np.float64),
        "force_mode": np.array(params.force_mode),
        
        "diag_proj_phi_abs_max": diag_phi_abs_max,
        "diag_proj_phi_abs_p99": diag_phi_abs_p99,
        "diag_proj_div_star_abs_max": diag_div_star_abs_max,
        "diag_proj_div_star_abs_p99": diag_div_star_abs_p99,
        "diag_proj_div_post_abs_max": diag_div_post_abs_max,
        "diag_proj_div_post_abs_p99": diag_div_post_abs_p99,
        "diag_proj_is_saved_frame": diag_is_saved_frame,
        "diag_proj_saved_frame_index": diag_saved_frame_index,
    }

    return out