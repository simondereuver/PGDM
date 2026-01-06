"""Spectral Navier-Stokes solver utilities used by the physics pipeline."""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import numpy as np


def make_obstacle_mask(
    *,
    grid_size: int,
    kind: str = "none",
    center: Tuple[float, float] = (0.5, 0.5),
    radius: float = 0.15,
    box_size: Tuple[float, float] = (0.25, 0.25),
    obstacles: list[dict[str, Any]] | None = None,
    domain_length: float = 1.0,
) -> np.ndarray:
    """Create a binary obstacle mask on a periodic square domain.

    The mask is 1.0 inside solid regions and 0.0 in fluid.
    """

    N = int(grid_size)
    if N <= 0:
        raise ValueError("grid_size must be positive")

    kind = str(kind).lower()
    x = np.linspace(0.0, domain_length, num=N, endpoint=False)
    xx, yy = np.meshgrid(x, x)

    def build_single(spec: dict[str, Any]) -> np.ndarray:
        s_kind = str(spec.get("kind", "none")).lower()
        s_center = tuple(spec.get("center", center))
        s_radius = float(spec.get("radius", radius))
        s_box_size = tuple(spec.get("box_size", box_size))

        if s_kind in ("none", "", "null"):
            return np.zeros((N, N), dtype=np.float32)
        if s_kind == "circle":
            cx, cy = s_center
            r = s_radius
            return (((xx - cx) ** 2 + (yy - cy) ** 2) <= (r * r)).astype(np.float32)
        if s_kind == "box":
            cx, cy = s_center
            sx, sy = s_box_size
            return (
                (np.abs(xx - cx) <= 0.5 * float(sx))
                & (np.abs(yy - cy) <= 0.5 * float(sy))
            ).astype(np.float32)
        if s_kind == "triangle":
            cx, cy = s_center
            r = s_radius
            h = np.sqrt(3.0) * r
            p0 = np.array([cx, cy + (2.0 / 3.0) * h])
            p1 = np.array([cx - r, cy - (1.0 / 3.0) * h])
            p2 = np.array([cx + r, cy - (1.0 / 3.0) * h])

            pts = np.stack([xx, yy], axis=-1)

            def left_of(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> np.ndarray:
                return (b[0] - a[0]) * (p[..., 1] - a[1]) - (b[1] - a[1]) * (p[..., 0] - a[0])

            s0 = left_of(p0, p1, pts)
            s1 = left_of(p1, p2, pts)
            s2 = left_of(p2, p0, pts)
            inside = (s0 >= 0) & (s1 >= 0) & (s2 >= 0)
            inside |= (s0 <= 0) & (s1 <= 0) & (s2 <= 0)
            return inside.astype(np.float32)

        raise ValueError(f"Unknown obstacle kind '{s_kind}'. Use 'none', 'circle', 'box', or 'triangle'.")

    if kind == "multi":
        if not obstacles:
            return np.zeros((N, N), dtype=np.float32)
        masks = [build_single(spec) for spec in obstacles]
        mask = np.clip(np.sum(masks, axis=0), 0.0, 1.0).astype(np.float32)
    else:
        mask = build_single(
            {
                "kind": kind,
                "center": center,
                "radius": radius,
                "box_size": box_size,
            }
        )

    return mask

def random_div_free_initial_velocity(
    N: int,
    rng: np.random.Generator,
    kx: np.ndarray,
    ky: np.ndarray,
    ksq_inv: np.ndarray,
    *,
    k0: float = 6.0,
    slope: float = 4.0,
    target_rms_speed: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a random divergence-free velocity via a filtered random vorticity field.
    Steps:
      1) sample random omega in real space
      2) low-pass / power-law filter in Fourier
      3) solve Poisson for streamfunction psi: ∇² psi = omega
      4) set u = dpsi/dy, v = -dpsi/dx  (divergence-free)
    """
    omega = rng.standard_normal((N, N)).astype(np.float64)
    omega_hat = np.fft.fftn(omega)

    kx2 = kx.astype(np.float64)
    ky2 = ky.astype(np.float64)
    k = np.sqrt(kx2 * kx2 + ky2 * ky2)
    # Filter: exp(-(k/k0)^2) * (k+eps)^(-slope/2)
    filt = np.exp(-0.5 * (k / max(k0, 1e-6)) ** 2) * (k + 1e-6) ** (-0.5 * slope)
    omega_f = np.real(np.fft.ifftn(omega_hat * filt))

    # psi solves ∇² psi = omega_f
    psi = poisson_solve(omega_f, ksq_inv)
    dpsidx, dpsidy = grad(psi, kx, ky)

    vx = dpsidy
    vy = -dpsidx

    rms = np.sqrt(np.mean(vx * vx + vy * vy))
    if rms > 1e-12:
        scale = float(target_rms_speed / rms)
        vx *= scale
        vy *= scale
    return vx, vy

def poisson_solve(rho: np.ndarray, ksq_inv: np.ndarray) -> np.ndarray:
    """Solve the Poisson equation ∇²V = rho in Fourier space."""

    V_hat = -(np.fft.fftn(rho)) * ksq_inv
    return np.real(np.fft.ifftn(V_hat))


def diffusion_solve(v: np.ndarray, dt: float, nu: float, ksq: np.ndarray) -> np.ndarray:
    """Implicitly solve the diffusion step over dt with viscosity nu."""

    v_hat = (np.fft.fftn(v)) / (1.0 + dt * nu * ksq)
    return np.real(np.fft.ifftn(v_hat))


def grad(v: np.ndarray, kx: np.ndarray, ky: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return spatial gradient of scalar field v."""

    v_hat = np.fft.fftn(v)
    dvx = np.real(np.fft.ifftn(1j * kx * v_hat))
    dvy = np.real(np.fft.ifftn(1j * ky * v_hat))
    return dvx, dvy


def div(vx: np.ndarray, vy: np.ndarray, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    """Return divergence of velocity field (vx, vy)."""

    dvx_x = np.real(np.fft.ifftn(1j * kx * np.fft.fftn(vx)))
    dvy_y = np.real(np.fft.ifftn(1j * ky * np.fft.fftn(vy)))
    return dvx_x + dvy_y


def curl(vx: np.ndarray, vy: np.ndarray, kx: np.ndarray, ky: np.ndarray) -> np.ndarray:
    """Return scalar curl (vorticity) of the planar velocity field."""

    dvx_y = np.real(np.fft.ifftn(1j * ky * np.fft.fftn(vx)))
    dvy_x = np.real(np.fft.ifftn(1j * kx * np.fft.fftn(vy)))
    return dvy_x - dvx_y


def apply_dealias(field: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply the 2/3 rule dealiasing mask to a field in Fourier space."""

    f_hat = mask * np.fft.fftn(field)
    return np.real(np.fft.ifftn(f_hat))


def simulate_incompressible_flow(
    *,
    timesteps: int = 64,
    grid_size: int = 64,
    duration: float = 1.0,
    density: float = 1.0,
    viscosity: float = 1e-3,
    forcing_strength: float = 0.0,
    obstacle_mask: np.ndarray | None = None,
    obstacle_penalty: float = 0.0,
    seed: int | None = None,
    max_solver_dt: float = 1e-3,
    init_condition: str = "vortex",   # "vortex" or "random"
    init_energy: float = 1.0,
    init_k0: float = 6.0,
    init_slope: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Integrate 2D incompressible Navier-Stokes using a spectral method.

    Returns
    -------
    velocity : np.ndarray
        Array of shape (T, H, W, 2) containing (u, v) snapshots.
    pressure : np.ndarray
        Array of shape (T, H, W) containing pressure snapshots.
    diagnostics : Dict[str, np.ndarray]
        Includes vorticity, divergence, and time stamps for downstream use.
    """

    if timesteps < 2:
        raise ValueError("timesteps must be >= 2 for the integrator to advance")

    rng = np.random.default_rng(seed)
    N = grid_size
    frame_dt = duration / float(timesteps - 1)
    substeps = max(1, int(np.ceil(frame_dt / max_solver_dt)))
    solver_dt = frame_dt / substeps

    L = 1.0
    x_lin = np.linspace(0.0, L, num=N, endpoint=False)
    xx, yy = np.meshgrid(x_lin, x_lin)

    klin = 2.0 * np.pi / L * np.arange(-N / 2, N / 2)
    kx, ky = np.meshgrid(klin, klin)
    kx = np.fft.ifftshift(kx)
    ky = np.fft.ifftshift(ky)
    ksq = kx**2 + ky**2
    ksq_inv = np.zeros_like(ksq)
    ksq_inv[ksq > 0] = 1.0 / ksq[ksq > 0]

    kmax = np.max(np.abs(klin))
    dealias = (np.abs(kx) < (2.0 / 3.0) * kmax) & (np.abs(ky) < (2.0 / 3.0) * kmax)

    init_condition = str(init_condition).lower().strip()

    if init_condition == "vortex":
        vx = -np.sin(2.0 * np.pi * yy)
        vy = np.sin(4.0 * np.pi * xx)
    elif init_condition == "random":
        # target_rms_speed: sqrt(2*energy) is a rough mapping; keep it simple
        target = float(np.sqrt(max(2.0 * init_energy, 1e-6)))
        vx, vy = random_div_free_initial_velocity(
            N,
            rng,
            kx=kx,
            ky=ky,
            ksq_inv=ksq_inv,
            k0=float(init_k0),
            slope=float(init_slope),
            target_rms_speed=target,
        )
    else:
        raise ValueError("init_condition must be 'vortex' or 'random'")

    if obstacle_mask is None:
        obstacle = np.zeros((N, N), dtype=np.float32)
    else:
        obstacle = np.asarray(obstacle_mask, dtype=np.float32)
        if obstacle.shape != (N, N):
            raise ValueError(f"obstacle_mask must have shape {(N, N)}, got {obstacle.shape}")
        obstacle = np.clip(obstacle, 0.0, 1.0)

    penalty = float(obstacle_penalty)

    velocity = np.zeros((timesteps, N, N, 2), dtype=np.float32)
    pressure = np.zeros((timesteps, N, N), dtype=np.float32)
    vort = np.zeros((timesteps, N, N), dtype=np.float32)
    divergence = np.zeros((timesteps, N, N), dtype=np.float32)
    times = np.linspace(0.0, duration, num=timesteps, dtype=np.float32)

    P = np.zeros_like(vx)

    rho = float(density)
    if rho <= 0.0 or not np.isfinite(rho):
        raise ValueError("density must be positive and finite")

    for idx in range(timesteps):
        velocity[idx, :, :, 0] = vx.astype(np.float32)
        velocity[idx, :, :, 1] = vy.astype(np.float32)
        pressure[idx] = P.astype(np.float32)
        vort[idx] = curl(vx, vy, kx, ky).astype(np.float32)
        divergence[idx] = div(vx, vy, kx, ky).astype(np.float32)

        if idx == timesteps - 1:
            break

        for _ in range(substeps):
            dvx_x, dvx_y = grad(vx, kx, ky)
            dvy_x, dvy_y = grad(vy, kx, ky)
            rhs_x = -(vx * dvx_x + vy * dvx_y)
            rhs_y = -(vx * dvy_x + vy * dvy_y)

            if forcing_strength > 0.0:
                rhs_x += forcing_strength * np.sin(2.0 * np.pi * yy)
                rhs_y += forcing_strength * np.cos(2.0 * np.pi * xx)

            rhs_x = apply_dealias(rhs_x, dealias)
            rhs_y = apply_dealias(rhs_y, dealias)

            # Obstacle penalization (immersed boundary / Brinkman): drive v -> 0 in solid.
            if penalty > 0.0 and np.any(obstacle > 0.0):
                rhs_x -= penalty * obstacle * vx
                rhs_y -= penalty * obstacle * vy

            vx += solver_dt * rhs_x
            vy += solver_dt * rhs_y

            div_rhs = div(vx, vy, kx, ky)
            # Constant-density projection: ∇²p = (rho/dt) ∇·u*
            P = poisson_solve((rho / solver_dt) * div_rhs, ksq_inv)
            dPx, dPy = grad(P, kx, ky)

            vx -= (solver_dt / rho) * dPx
            vy -= (solver_dt / rho) * dPy

            vx = diffusion_solve(vx, solver_dt, viscosity, ksq)
            vy = diffusion_solve(vy, solver_dt, viscosity, ksq)

            # Hard damping inside obstacles (keeps no-slip stable for training data)
            if np.any(obstacle > 0.0):
                fluid = 1.0 - obstacle
                vx *= fluid
                vy *= fluid

    diagnostics = {
        "vorticity": vort,
        "divergence": divergence,
        "times": times,
        "frame_dt": frame_dt,
        "solver_dt": solver_dt,
        "substeps_per_frame": substeps,
        "density": rho,
        "viscosity": viscosity,
        "obstacle_mask": obstacle.astype(np.float32),
        "obstacle_penalty": penalty,
    }
    return velocity, pressure, diagnostics


def _sequence_from_field(
    field: np.ndarray,
    controls: np.ndarray,
    times: np.ndarray,
    *,
    name: str,
    channel_names: Tuple[str, ...],
    force_field: np.ndarray | None = None,
    force_meta: Dict[str, Any] | None = None,
) -> ObservationSequence:
    from src.data.types import ObservationSequence

    positions = field.reshape(field.shape[0], -1)
    velocities = np.gradient(positions, times, axis=0, edge_order=2)
    accelerations = np.gradient(velocities, times, axis=0, edge_order=2)
    metadata: Dict[str, Any] = {
        "name": name,
        "field_shape": field.shape[1:],
        "field_channels": field.shape[-1],
        "channel_names": channel_names,
        "regression_feature_names": [
            f"x_{i}" for i in range(positions.shape[1])
        ]
        + [f"xdot_{i}" for i in range(positions.shape[1])]
        + [f"u_{i}" for i in range(controls.shape[1])]
        + ["t"],
    }
    if force_meta:
        metadata.update(force_meta)
    return ObservationSequence(
        positions=positions.astype(np.float32),
        velocities=velocities.astype(np.float32),
        accelerations=accelerations.astype(np.float32),
        controls=controls.astype(np.float32),
        times=times.astype(np.float32),
        metadata=metadata,
        force_field=None if force_field is None else force_field.astype(np.float32),
    )

def laplacian_fft(f: np.ndarray, ksq: np.ndarray) -> np.ndarray:
    """Spectral Laplacian of a real field."""
    f_hat = np.fft.fftn(f)
    return np.real(np.fft.ifftn(-ksq * f_hat))


def compute_flow_derivatives_spectral(
    *,
    velocity: np.ndarray,   # (T,N,N,2)
    pressure: np.ndarray,   # (T,N,N)
    times: np.ndarray,      # (T,)
    kx: np.ndarray,
    ky: np.ndarray,
    ksq: np.ndarray,
    dealias_mask: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Compute derivatives using spectral spatial ops (consistent with solver)."""

    T = velocity.shape[0]
    dt = float(times[1] - times[0]) if T > 1 else 1.0

    u = velocity[..., 0]
    v = velocity[..., 1]

    # time derivatives (still finite diff in time, that’s fine)
    du_dt = np.gradient(u, dt, axis=0, edge_order=2)
    dv_dt = np.gradient(v, dt, axis=0, edge_order=2)

    # spatial derivatives (spectral)
    u_dx = np.empty_like(u)
    u_dy = np.empty_like(u)
    v_dx = np.empty_like(v)
    v_dy = np.empty_like(v)
    dp_dx = np.empty_like(pressure)
    dp_dy = np.empty_like(pressure)
    lap_u = np.empty_like(u)
    lap_v = np.empty_like(v)

    for t in range(T):
        ux, uy = grad(u[t], kx, ky)
        vx, vy = grad(v[t], kx, ky)
        px, py = grad(pressure[t], kx, ky)

        if dealias_mask is not None:
            # optional: dealias spatial deriv fields too (usually not critical, but safe)
            ux = apply_dealias(ux, dealias_mask)
            uy = apply_dealias(uy, dealias_mask)
            vx = apply_dealias(vx, dealias_mask)
            vy = apply_dealias(vy, dealias_mask)
            px = apply_dealias(px, dealias_mask)
            py = apply_dealias(py, dealias_mask)

        u_dx[t], u_dy[t] = ux, uy
        v_dx[t], v_dy[t] = vx, vy
        dp_dx[t], dp_dy[t] = px, py

        lap_u[t] = laplacian_fft(u[t], ksq)
        lap_v[t] = laplacian_fft(v[t], ksq)

    conv_u = u * u_dx + v * u_dy
    conv_v = u * v_dx + v * v_dy

    return {
        "du_dt": du_dt,
        "dv_dt": dv_dt,
        "u_dx": u_dx,
        "u_dy": u_dy,
        "v_dx": v_dx,
        "v_dy": v_dy,
        "conv_u": conv_u,
        "conv_v": conv_v,
        "dp_dx": dp_dx,
        "dp_dy": dp_dy,
        "lap_u": lap_u,
        "lap_v": lap_v,
    }

def make_navier_stokes_sequence(
    *,
    timesteps: int = 64,
    grid_shape: Tuple[int, int] | None = None,
    duration: float = 1.0,
    density: float = 1.0,
    dynamic_viscosity: float | None = None,
    reynolds: float = 200.0,
    noise_std: float = 0.0,
    obstacle_kind: str = "none",
    obstacle_center: Tuple[float, float] = (0.5, 0.5),
    obstacle_radius: float = 0.15,
    obstacle_box_size: Tuple[float, float] = (0.25, 0.25),
    obstacles: list[dict[str, Any]] | None = None,
    obstacle_penalty: float = 50.0,
    seed: int | None = None,
    init_condition: str = "vortex",
    init_energy: float = 1.0,
    init_k0: float = 6.0,
    init_slope: float = 4.0,
) -> ObservationSequence:
    """Generate an ObservationSequence from the spectral Navier-Stokes solver."""

    if grid_shape is not None and grid_shape[0] != grid_shape[1]:
        raise ValueError("Navier-Stokes solver requires a square grid")
    grid_size = grid_shape[0] if grid_shape is not None else 64
    rho = float(density)
    if rho <= 0.0 or not np.isfinite(rho):
        raise ValueError("density must be positive and finite")

    if dynamic_viscosity is not None:
        mu = float(dynamic_viscosity)
        if mu <= 0.0 or not np.isfinite(mu):
            raise ValueError("dynamic_viscosity must be positive and finite")
        viscosity = max(mu / rho, 1e-6)
    else:
        viscosity = max(1.0 / max(reynolds, 1e-6), 1e-4)
        mu = rho * viscosity

    obstacle_mask = make_obstacle_mask(
        grid_size=grid_size,
        kind=obstacle_kind,
        center=obstacle_center,
        radius=obstacle_radius,
        box_size=obstacle_box_size,
        obstacles=obstacles,
    )

    velocity, pressure, diagnostics = simulate_incompressible_flow(
        timesteps=timesteps,
        grid_size=grid_size,
        duration=duration,
        density=rho,
        viscosity=viscosity,
        obstacle_mask=obstacle_mask,
        obstacle_penalty=obstacle_penalty,
        seed=seed,
        init_condition = init_condition,
        init_energy = init_energy,
        init_k0 = init_k0,
        init_slope = init_slope,
    )
    obstacle_chan = np.broadcast_to(obstacle_mask[None, ...], pressure.shape).astype(np.float32)
    field = np.stack([velocity[..., 0], velocity[..., 1], pressure, obstacle_chan], axis=-1)
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        field += noise_std * rng.standard_normal(field.shape)

    times = diagnostics["times"]
    L = 1.0
    N = grid_size
    klin = 2.0 * np.pi / L * np.arange(-N / 2, N / 2)
    kx, ky = np.meshgrid(klin, klin)
    kx = np.fft.ifftshift(kx)
    ky = np.fft.ifftshift(ky)
    ksq = kx**2 + ky**2

    kmax = np.max(np.abs(klin))
    dealias = (np.abs(kx) < (2.0 / 3.0) * kmax) & (np.abs(ky) < (2.0 / 3.0) * kmax)

    # --- compute derivatives consistently (spectral space derivatives) ---
    derivative_tensors = compute_flow_derivatives_spectral(
        velocity=velocity,
        pressure=pressure,
        times=times,
        kx=kx,
        ky=ky,
        ksq=ksq,
        dealias_mask=dealias,
    )
    u = velocity[..., 0]
    v = velocity[..., 1]
    fx = rho * (derivative_tensors["du_dt"] + derivative_tensors["conv_u"]) + derivative_tensors["dp_dx"] - mu * derivative_tensors["lap_u"]
    fy = rho * (derivative_tensors["dv_dt"] + derivative_tensors["conv_v"]) + derivative_tensors["dp_dy"] - mu * derivative_tensors["lap_v"]
    force_field = np.stack([fx, fy, pressure, obstacle_chan], axis=-1)

    kinetic_energy = np.mean(u**2 + v**2, axis=(1, 2))
    enstrophy = np.mean(diagnostics["vorticity"] ** 2, axis=(1, 2))
    controls = np.stack([kinetic_energy, enstrophy], axis=1)

    force_meta = {
        "force_field_channel_names": ("f_x", "f_y", "pressure", "obstacle"),
        "force_field_vector_indices": (0, 1),
        "force_field_scalar_indices": (2, 3),
        "force_field_type": "navier_stokes_body_force_with_obstacles",
        "solver": "spectral_projection",
        "density": rho,
        "viscosity": viscosity,
        "dynamic_viscosity": mu,
        "obstacle_kind": str(obstacle_kind),
        "obstacle_center": obstacle_center,
        "obstacle_radius": float(obstacle_radius),
        "obstacle_box_size": obstacle_box_size,
        "obstacles": obstacles,
        "obstacle_penalty": float(obstacle_penalty),
    }

    force_meta.update(
        {
            "domain_length": 1.0,
            "grid_size": int(grid_size),
            "frame_dt": float(diagnostics["frame_dt"]),
            "solver_dt": float(diagnostics["solver_dt"]),
            "substeps_per_frame": int(diagnostics["substeps_per_frame"]),
        }
    )

    return _sequence_from_field(
        field=field.astype(np.float32),
        controls=controls.astype(np.float32),
        times=times.astype(np.float32),
        name="navier_stokes",
        channel_names=("u", "v", "p", "obstacle"),
        force_field=force_field.astype(np.float32),
        force_meta=force_meta,
    )

def render_flow_video(
    vorticity: np.ndarray,
    *,
    obstacle_mask: np.ndarray | None = None,
    path: str | None = None,
    fps: int = 24,
    cmap: str = "RdBu",
    show: bool = False,
) -> None:
    """Render or display a vorticity animation using matplotlib.

    Attempts to use ffmpeg if available, otherwise falls back to pillow.
    If ``path`` is ``None`` and ``show`` is True, displays the animation instead of saving.
    Silently skips rendering if matplotlib is missing.
    """

    try:
        import matplotlib.pyplot as plt
        from matplotlib import animation
    except ModuleNotFoundError:
        print("matplotlib is not installed; skipping video render.")
        return

    if vorticity.ndim != 3:
        raise ValueError("vorticity must have shape (T, H, W)")

    if path is not None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    fig, ax = plt.subplots()
    im = ax.imshow(vorticity[0], cmap=cmap, origin="lower")
    obs_im = None
    if obstacle_mask is not None:
        obs = np.asarray(obstacle_mask, dtype=np.float32)
        if obs.shape != vorticity.shape[1:]:
            raise ValueError("obstacle_mask must match vorticity spatial shape")
        obs_im = ax.imshow(obs, cmap="gray", origin="lower", alpha=0.35, vmin=0.0, vmax=1.0)
    ax.set_axis_off()

    def animate(i: int):
        im.set_data(vorticity[i])
        if obs_im is None:
            return (im,)
        return (im, obs_im)

    ani = animation.FuncAnimation(fig, animate, frames=vorticity.shape[0], blit=True)
    if path is not None:
        writer_cls = None
        if hasattr(animation, "writers") and animation.writers.is_available("ffmpeg"):
            writer_cls = animation.FFMpegWriter
        elif hasattr(animation, "writers") and animation.writers.is_available("pillow"):
            writer_cls = animation.PillowWriter

        if writer_cls is None:
            print("No suitable matplotlib writer (ffmpeg/pillow) available; skipping video render.")
        else:
            try:
                ani.save(path, writer=writer_cls(fps=fps))
                print(f"Saved Navier-Stokes vorticity video to {path}")
            except Exception as exc:  # pragma: no cover - runtime dependency on writer
                print(f"Video render failed: {exc}")

    if show and path is None:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    # Quick preview: run a short simulation with a circular obstacle and show vorticity.
    grid = 128
    obstacle = make_obstacle_mask(grid_size=grid, kind="circle", radius=0.15)
    _, _, diagnostics = simulate_incompressible_flow(
        timesteps=120,
        grid_size=grid,
        duration=1.0,
        viscosity=1e-3,
        obstacle_mask=obstacle,
        obstacle_penalty=50.0,
    )
    render_flow_video(
        diagnostics["vorticity"],
        obstacle_mask=diagnostics["obstacle_mask"],
        path=None,
        fps=24,
        show=True,
    )