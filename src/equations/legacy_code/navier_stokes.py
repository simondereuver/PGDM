"""Spectral Navier-Stokes solver utilities used by the physics pipeline."""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import numpy as np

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
    viscosity: float = 1e-3,
    forcing_strength: float = 0.0,
    seed: int | None = None,
    max_solver_dt: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Integrate 2D incompressible Navier–Stokes using a spectral method.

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

    # Vortex-like initial condition with mild noise to break symmetry.
    vx = -np.sin(2.0 * np.pi * yy)
    vy = np.sin(4.0 * np.pi * xx)

    klin = 2.0 * np.pi / L * np.arange(-N / 2, N / 2)
    kx, ky = np.meshgrid(klin, klin)
    kx = np.fft.ifftshift(kx)
    ky = np.fft.ifftshift(ky)
    ksq = kx**2 + ky**2
    ksq_inv = np.zeros_like(ksq)
    ksq_inv[ksq > 0] = 1.0 / ksq[ksq > 0]

    kmax = np.max(np.abs(klin))
    dealias = (np.abs(kx) < (2.0 / 3.0) * kmax) & (np.abs(ky) < (2.0 / 3.0) * kmax)

    velocity = np.zeros((timesteps, N, N, 2), dtype=np.float32)
    pressure = np.zeros((timesteps, N, N), dtype=np.float32)
    vort = np.zeros((timesteps, N, N), dtype=np.float32)
    divergence = np.zeros((timesteps, N, N), dtype=np.float32)
    times = np.linspace(0.0, duration, num=timesteps, dtype=np.float32)

    P = np.zeros_like(vx)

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

            vx += solver_dt * rhs_x
            vy += solver_dt * rhs_y

            div_rhs = div(vx, vy, kx, ky)
            P = poisson_solve(div_rhs / solver_dt, ksq_inv)
            dPx, dPy = grad(P, kx, ky)

            vx -= solver_dt * dPx
            vy -= solver_dt * dPy

            vx = diffusion_solve(vx, solver_dt, viscosity, ksq)
            vy = diffusion_solve(vy, solver_dt, viscosity, ksq)

    diagnostics = {
        "vorticity": vort,
        "divergence": divergence,
        "times": times,
        "frame_dt": frame_dt,
        "solver_dt": solver_dt,
        "substeps_per_frame": substeps,
        "viscosity": viscosity,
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


def make_navier_stokes_sequence(
    *,
    timesteps: int = 64,
    grid_shape: Tuple[int, int] | None = None,
    duration: float = 1.0,
    reynolds: float = 200.0,
    noise_std: float = 0.0,
    seed: int | None = None,
) -> ObservationSequence:
    """Generate an ObservationSequence from the spectral Navier-Stokes solver."""

    if grid_shape is not None and grid_shape[0] != grid_shape[1]:
        raise ValueError("Navier-Stokes solver requires a square grid")
    grid_size = grid_shape[0] if grid_shape is not None else 64
    viscosity = max(1.0 / max(reynolds, 1e-6), 1e-4)
    velocity, pressure, diagnostics = simulate_incompressible_flow(
        timesteps=timesteps,
        grid_size=grid_size,
        duration=duration,
        viscosity=viscosity,
        seed=seed,
    )
    field = np.stack([velocity[..., 0], velocity[..., 1], pressure], axis=-1)
    if noise_std > 0:
        rng = np.random.default_rng(seed)
        field += noise_std * rng.standard_normal(field.shape)

    times = diagnostics["times"]
    derivative_tensors = compute_flow_derivatives(
        velocity=velocity,
        pressure=pressure,
        times=times,
    )
    u = velocity[..., 0]
    v = velocity[..., 1]
    rho = 1.0
    mu = viscosity
    fx = rho * (derivative_tensors["du_dt"] + derivative_tensors["conv_u"]) + derivative_tensors["dp_dx"] - mu * derivative_tensors["lap_u"]
    fy = rho * (derivative_tensors["dv_dt"] + derivative_tensors["conv_v"]) + derivative_tensors["dp_dy"] - mu * derivative_tensors["lap_v"]
    force_field = np.stack([fx, fy, pressure], axis=-1)

    kinetic_energy = np.mean(u**2 + v**2, axis=(1, 2))
    enstrophy = np.mean(diagnostics["vorticity"] ** 2, axis=(1, 2))
    controls = np.stack([kinetic_energy, enstrophy], axis=1)

    force_meta = {
        "force_field_channel_names": ("f_x", "f_y", "pressure"),
        "force_field_vector_indices": (0, 1),
        "force_field_scalar_indices": (2,),
        "force_field_type": "navier_stokes_body_force",
        "solver": "spectral_projection",
        "viscosity": viscosity,
    }

    return _sequence_from_field(
        field=field.astype(np.float32),
        controls=controls.astype(np.float32),
        times=times.astype(np.float32),
        name="navier_stokes",
        channel_names=("u", "v", "p"),
        force_field=force_field.astype(np.float32),
        force_meta=force_meta,
    )


def compute_flow_derivatives(
    *,
    velocity: np.ndarray,
    pressure: np.ndarray,
    times: np.ndarray,
    domain_length: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Return key derivative tensors for Navier-Stokes diagnostics and SR.

    Parameters
    ----------
    velocity: np.ndarray
        Tensor of shape (T, H, W, 2) with (u, v) components.
    pressure: np.ndarray
        Tensor of shape (T, H, W) with scalar pressure snapshots.
    times: np.ndarray
        Monotonic array of timestamps used to derive temporal gradients.
    domain_length: float
        Physical length of the periodic domain (default 1.0, matching solver).
    """

    if velocity.ndim != 4 or velocity.shape[-1] != 2:
        raise ValueError("velocity must have shape (T, H, W, 2)")
    if pressure.shape != velocity.shape[:3]:
        raise ValueError("pressure must match velocity spatial dimensions")
    dt = times[1] - times[0] if times.size > 1 else 1.0
    grid_size = velocity.shape[1]
    dx = domain_length / grid_size
    dy = domain_length / grid_size

    u = velocity[..., 0]
    v = velocity[..., 1]
    du_dt = np.gradient(u, dt, axis=0, edge_order=2)
    dv_dt = np.gradient(v, dt, axis=0, edge_order=2)
    u_dy = np.gradient(u, dy, axis=1, edge_order=2)
    u_dx = np.gradient(u, dx, axis=2, edge_order=2)
    v_dy = np.gradient(v, dy, axis=1, edge_order=2)
    v_dx = np.gradient(v, dx, axis=2, edge_order=2)
    conv_u = u * u_dx + v * u_dy
    conv_v = u * v_dx + v * v_dy

    dp_dy = np.gradient(pressure, dy, axis=1, edge_order=2)
    dp_dx = np.gradient(pressure, dx, axis=2, edge_order=2)

    lap_u = np.gradient(u_dx, dx, axis=2, edge_order=2) + np.gradient(u_dy, dy, axis=1, edge_order=2)
    lap_v = np.gradient(v_dx, dx, axis=2, edge_order=2) + np.gradient(v_dy, dy, axis=1, edge_order=2)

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


def render_flow_video(
    vorticity: np.ndarray,
    *,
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
    ax.set_axis_off()

    def animate(i: int):
        im.set_data(vorticity[i])
        return (im,)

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
    # Quick preview: run a short simulation and show vorticity animation.
    _, _, diagnostics = simulate_incompressible_flow(timesteps=80, grid_size=128, duration=1.0, viscosity=1e-3)
    render_flow_video(diagnostics["vorticity"], path=None, fps=24, show=True)