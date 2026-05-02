"""
heat_conduction.py

P1: Heat Conduction (Scalar PDE -> Flux Vector Field)

We simulate 2D transient heat conduction on a rectangular domain:

    rho_cp * dT/dt = div( k(x,y) * grad(T) ) + s(x,y,t)

Fourier's law (vector-field mapping per frame):
    q(x,y,t) = -k(x,y) * grad(T)

This file provides:
- simulate_heat_conduction(...) -> (T_seq, q_seq, diagnostics)
- make_heat_conduction_sequence(...) -> ObservationSequence, matching your Navier-Stokes pattern

Boundary conditions per side:
- Dirichlet:       T = value
- Neumann_dTdn:    ∂T/∂n = g   (outward normal derivative)
- Neumann_flux:    q_n = q·n   (outward heat flux; positive means leaving domain)

Numerics:
- Cell-centered T and k on a regular grid.
- Conservative flux form using face fluxes (finite-volume style).
- Face conductivity uses harmonic mean in the interior; boundary faces use adjacent cell k.
- Explicit time stepping with substepping for stability.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Literal, Optional, Tuple, Union

import numpy as np

Array = np.ndarray
BCType = Literal["dirichlet", "neumann_dTdn", "neumann_flux"]


# ----------------------------
# Boundary condition dataclasses
# ----------------------------

@dataclass(frozen=True)
class BoundaryCondition:
    """
    Boundary condition descriptor for one side.

    kind:
      - "dirichlet": T = value
      - "neumann_dTdn": ∂T/∂n = value   (outward normal derivative)
      - "neumann_flux": q_n = value     (outward heat flux; q_n = -k ∂T/∂n)

    value:
      - float or shape-(N,) array along that boundary
    """
    kind: BCType
    value: Union[float, Array]


@dataclass(frozen=True)
class BoundarySet:
    """
    Boundary conditions for all four sides:

      left:   x = 0   (outward normal points in -x)
      right:  x = Lx  (outward normal points in +x)
      bottom: y = 0   (outward normal points in -y)
      top:    y = Ly  (outward normal points in +y)
    """
    left: BoundaryCondition
    right: BoundaryCondition
    bottom: BoundaryCondition
    top: BoundaryCondition


def _as_1d(v: Union[float, Array], n: int) -> Array:
    """Broadcast scalar boundary values or validate 1D arrays."""
    if np.isscalar(v):
        return np.full((n,), float(v), dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if v.ndim != 1 or v.shape[0] != n:
        raise ValueError(f"Boundary value must be scalar or shape ({n},), got {v.shape}")
    return v


def _apply_bc_ghost_cells(T: Array, k: Array, bc: BoundarySet, dx: float, dy: float) -> Array:
    """
    Build ghost-padded temperature Tg of shape (H+2, W+2), enforcing BCs.

    Dirichlet:
      If boundary lies midway between ghost cell and boundary-adjacent interior cell:
        T_boundary ≈ 0.5*(T_ghost + T_interior) => T_ghost = 2*T_boundary - T_interior

    Neumann_dTdn:
      value = outward ∂T/∂n. We convert this into a ghost value using a one-sided derivative.

    Neumann_flux:
      value = outward q_n = q·n. Using q_n = -k ∂T/∂n => ∂T/∂n = -q_n/k.
    """
    H, W = T.shape
    Tg = np.empty((H + 2, W + 2), dtype=np.float64)
    Tg[1:-1, 1:-1] = T.astype(np.float64)

    left_val = _as_1d(bc.left.value, H)
    right_val = _as_1d(bc.right.value, H)
    bottom_val = _as_1d(bc.bottom.value, W)
    top_val = _as_1d(bc.top.value, W)

    k_left = k[:, 0].astype(np.float64)
    k_right = k[:, -1].astype(np.float64)
    k_bottom = k[0, :].astype(np.float64)
    k_top = k[-1, :].astype(np.float64)

    # LEFT boundary (outward normal -x)
    if bc.left.kind == "dirichlet":
        Tg[1:-1, 0] = 2.0 * left_val - Tg[1:-1, 1]
    elif bc.left.kind == "neumann_dTdn":
        g = left_val
        Tg[1:-1, 0] = Tg[1:-1, 1] + g * dx
    elif bc.left.kind == "neumann_flux":
        qn = left_val
        g = -qn / np.maximum(k_left, 1e-12)
        Tg[1:-1, 0] = Tg[1:-1, 1] + g * dx
    else:
        raise ValueError(f"Unknown bc kind: {bc.left.kind}")

    # RIGHT boundary (outward normal +x)
    if bc.right.kind == "dirichlet":
        Tg[1:-1, -1] = 2.0 * right_val - Tg[1:-1, -2]
    elif bc.right.kind == "neumann_dTdn":
        g = right_val
        Tg[1:-1, -1] = Tg[1:-1, -2] + g * dx
    elif bc.right.kind == "neumann_flux":
        qn = right_val
        g = -qn / np.maximum(k_right, 1e-12)
        Tg[1:-1, -1] = Tg[1:-1, -2] + g * dx
    else:
        raise ValueError(f"Unknown bc kind: {bc.right.kind}")

    # BOTTOM boundary (outward normal -y)
    if bc.bottom.kind == "dirichlet":
        Tg[0, 1:-1] = 2.0 * bottom_val - Tg[1, 1:-1]
    elif bc.bottom.kind == "neumann_dTdn":
        g = bottom_val
        Tg[0, 1:-1] = Tg[1, 1:-1] + g * dy
    elif bc.bottom.kind == "neumann_flux":
        qn = bottom_val
        g = -qn / np.maximum(k_bottom, 1e-12)
        Tg[0, 1:-1] = Tg[1, 1:-1] + g * dy
    else:
        raise ValueError(f"Unknown bc kind: {bc.bottom.kind}")

    # TOP boundary (outward normal +y)
    if bc.top.kind == "dirichlet":
        Tg[-1, 1:-1] = 2.0 * top_val - Tg[-2, 1:-1]
    elif bc.top.kind == "neumann_dTdn":
        g = top_val
        Tg[-1, 1:-1] = Tg[-2, 1:-1] + g * dy
    elif bc.top.kind == "neumann_flux":
        qn = top_val
        g = -qn / np.maximum(k_top, 1e-12)
        Tg[-1, 1:-1] = Tg[-2, 1:-1] + g * dy
    else:
        raise ValueError(f"Unknown bc kind: {bc.top.kind}")

    # Corners: simple average (fine for this use-case)
    Tg[0, 0] = 0.5 * (Tg[0, 1] + Tg[1, 0])
    Tg[0, -1] = 0.5 * (Tg[0, -2] + Tg[1, -1])
    Tg[-1, 0] = 0.5 * (Tg[-2, 0] + Tg[-1, 1])
    Tg[-1, -1] = 0.5 * (Tg[-2, -1] + Tg[-1, -2])
    return Tg


def _harmonic_mean(a: Array, b: Array, eps: float = 1e-12) -> Array:
    """Harmonic mean for conductivities (better for heterogeneous media)."""
    return 2.0 * a * b / np.maximum(a + b, eps)


def _stable_dt(dx: float, dy: float, k: Array, rho_cp: float, safety: float = 0.45) -> float:
    """
    Conservative explicit stability guideline for diffusion:
      dt <= safety * min(dx,dy)^2 / (4 * a_max)
    where a_max = k_max / rho_cp.
    """
    amax = float(np.max(k) / max(rho_cp, 1e-12))
    if amax <= 0:
        return 1e-3
    h = min(dx, dy)
    return safety * (h * h) / (4.0 * amax)


def _build_face_conductivities(k: Array) -> tuple[Array, Array]:
    """
    Build non-periodic face conductivities:
      kx_face: (H, W+1) at vertical faces
      ky_face: (H+1, W) at horizontal faces
    Interior faces use harmonic mean; boundary faces use adjacent cell k.
    """
    H, W = k.shape

    kx_face = np.empty((H, W + 1), dtype=np.float64)
    kx_face[:, 1:-1] = _harmonic_mean(k[:, :-1], k[:, 1:])
    kx_face[:, 0] = k[:, 0]
    kx_face[:, -1] = k[:, -1]

    ky_face = np.empty((H + 1, W), dtype=np.float64)
    ky_face[1:-1, :] = _harmonic_mean(k[:-1, :], k[1:, :])
    ky_face[0, :] = k[0, :]
    ky_face[-1, :] = k[-1, :]

    return kx_face, ky_face


def _compute_face_fluxes(Tg: Array, kx_face: Array, ky_face: Array, dx: float, dy: float) -> tuple[Array, Array]:
    """
    Compute face fluxes using ghost-padded temperature Tg:
      qx_face: (H, W+1)
      qy_face: (H+1, W)
    """
    # Tg has shape (H+2, W+2)
    # dT/dx on vertical faces: (H, W+1)
    dTdx_face = (Tg[1:-1, 1:] - Tg[1:-1, :-1]) / dx
    # dT/dy on horizontal faces: (H+1, W)
    dTdy_face = (Tg[1:, 1:-1] - Tg[:-1, 1:-1]) / dy

    qx_face = -kx_face * dTdx_face
    qy_face = -ky_face * dTdy_face
    return qx_face, qy_face


def _divergence_from_faces(qx_face: Array, qy_face: Array, dx: float, dy: float) -> Array:
    """Compute cell-centered divergence div(q) from face fluxes."""
    div_q = (qx_face[:, 1:] - qx_face[:, :-1]) / dx + (qy_face[1:, :] - qy_face[:-1, :]) / dy
    return div_q


def _cell_center_flux_from_faces(qx_face: Array, qy_face: Array) -> tuple[Array, Array]:
    """Compute a cell-centered flux estimate from face fluxes (simple averaging)."""
    qx = 0.5 * (qx_face[:, 1:] + qx_face[:, :-1])
    qy = 0.5 * (qy_face[1:, :] + qy_face[:-1, :])
    return qx, qy


def simulate_heat_conduction(
    *,
    timesteps: int = 64,
    grid_shape: Tuple[int, int] = (64, 64),
    duration: float = 1.0,
    domain_size: Tuple[float, float] = (1.0, 1.0),  # (Ly, Lx)
    conductivity: Optional[Array] = None,           # k(x,y)
    rho_cp: float = 1.0,
    bc: Optional[BoundarySet] = None,
    source_fn: Optional[Callable[[float, Array, Array], Array]] = None,
    init_T: Optional[Array] = None,
    seed: Optional[int] = None,
    max_solver_dt: float = 1e-3,
) -> Tuple[Array, Array, Dict[str, Any]]:
    """
    Returns:
      T_seq: (T, H, W)
      q_seq: (T, H, W, 2)  [qx, qy]
      diagnostics: dict with times, dt, k, and optional source frames.
    """
    if timesteps < 2:
        raise ValueError("timesteps must be >= 2")

    rng = np.random.default_rng(seed)
    H, W = grid_shape
    Ly, Lx = domain_size
    dy = Ly / H
    dx = Lx / W

    # Cell-center coordinates
    y = (np.arange(H) + 0.5) * dy
    x = (np.arange(W) + 0.5) * dx
    xx, yy = np.meshgrid(x, y)

    # Default BC: insulated everywhere (∂T/∂n = 0)
    if bc is None:
        bc = BoundarySet(
            left=BoundaryCondition("neumann_dTdn", 0.0),
            right=BoundaryCondition("neumann_dTdn", 0.0),
            bottom=BoundaryCondition("neumann_dTdn", 0.0),
            top=BoundaryCondition("neumann_dTdn", 0.0),
        )

    # Conductivity k(x,y)
    if conductivity is None:
        conductivity = make_smooth_random_conductivity(
            grid_shape=grid_shape,
            k_min=0.2,
            k_max=1.5,
            smooth_sigma=0.06 * min(Lx, Ly),
            domain_size=domain_size,
            seed=seed,
        )
    k = np.asarray(conductivity, dtype=np.float64)
    if k.shape != (H, W):
        raise ValueError(f"conductivity must have shape {(H, W)}, got {k.shape}")
    if np.any(k <= 0):
        raise ValueError("conductivity must be strictly positive")

    # Initial temperature
    if init_T is None:
        init_T = (
            0.5
            + 0.2 * np.sin(2.0 * np.pi * xx / Lx) * np.sin(2.0 * np.pi * yy / Ly)
            + 0.05 * rng.standard_normal((H, W))
        )
    T = np.asarray(init_T, dtype=np.float64)
    if T.shape != (H, W):
        raise ValueError(f"init_T must have shape {(H, W)}, got {T.shape}")

    # Output storage
    T_seq = np.zeros((timesteps, H, W), dtype=np.float32)
    q_seq = np.zeros((timesteps, H, W, 2), dtype=np.float32)
    times = np.linspace(0.0, duration, timesteps, dtype=np.float64)

    frame_dt = duration / float(timesteps - 1)

    dt_stable = _stable_dt(dx=dx, dy=dy, k=k, rho_cp=rho_cp)
    target_solver_dt = min(max_solver_dt, dt_stable)
    substeps = max(1, int(np.ceil(frame_dt / target_solver_dt)))
    solver_dt = frame_dt / substeps

    # Face conductivities (non-periodic!)
    kx_face, ky_face = _build_face_conductivities(k)

    # Optional: store source frames (at output times)
    s_frames: Optional[Array] = None
    if source_fn is not None:
        s_frames = np.zeros((timesteps, H, W), dtype=np.float32)

    for ti, t_frame in enumerate(times):
        # Enforce BCs and compute flux for output frame
        Tg = _apply_bc_ghost_cells(T, k, bc, dx, dy)
        qx_face, qy_face = _compute_face_fluxes(Tg, kx_face, ky_face, dx, dy)
        qx, qy = _cell_center_flux_from_faces(qx_face, qy_face)

        T_seq[ti] = T.astype(np.float32)
        q_seq[ti, ..., 0] = qx.astype(np.float32)
        q_seq[ti, ..., 1] = qy.astype(np.float32)

        if s_frames is not None:
            s_frames[ti] = np.asarray(source_fn(float(t_frame), xx, yy), dtype=np.float32)

        if ti == timesteps - 1:
            break

        # Advance one frame via substeps
        for si in range(substeps):
            t_sub = float(t_frame + si * solver_dt)

            Tg = _apply_bc_ghost_cells(T, k, bc, dx, dy)
            qx_face, qy_face = _compute_face_fluxes(Tg, kx_face, ky_face, dx, dy)
            div_q = _divergence_from_faces(qx_face, qy_face, dx, dy)

            if source_fn is None:
                s = 0.0
            else:
                s = np.asarray(source_fn(t_sub, xx, yy), dtype=np.float64)
                if s.shape != (H, W):
                    raise ValueError(f"source_fn must return shape {(H, W)}, got {s.shape}")

            # Since q = -k grad(T), we have div(k grad T) = -div(q)
            # rho_cp dT/dt = div(k grad T) + s = -div(q) + s
            T = T + solver_dt * (-(div_q) + s) / max(rho_cp, 1e-12)

    diagnostics: Dict[str, Any] = {
        "times": times.astype(np.float32),
        "frame_dt": float(frame_dt),
        "solver_dt": float(solver_dt),
        "substeps_per_frame": int(substeps),
        "dx": float(dx),
        "dy": float(dy),
        "k": k.astype(np.float32),
        "rho_cp": float(rho_cp),
    }
    if s_frames is not None:
        diagnostics["source"] = s_frames

    return T_seq, q_seq, diagnostics


def make_smooth_random_conductivity(
    *,
    grid_shape: Tuple[int, int],
    k_min: float = 0.2,
    k_max: float = 1.5,
    smooth_sigma: float = 0.05,  # physical units
    domain_size: Tuple[float, float] = (1.0, 1.0),  # (Ly, Lx)
    seed: Optional[int] = None,
) -> Array:
    """Smooth heterogeneous k(x,y) via FFT low-pass filtering (no SciPy)."""
    rng = np.random.default_rng(seed)
    H, W = grid_shape
    Ly, Lx = domain_size
    dy = Ly / H
    dx = Lx / W

    noise = rng.standard_normal((H, W))

    ky = 2.0 * np.pi * np.fft.fftfreq(H, d=dy)
    kx = 2.0 * np.pi * np.fft.fftfreq(W, d=dx)
    kxg, kyg = np.meshgrid(kx, ky)
    k2 = kxg**2 + kyg**2

    sigma = float(smooth_sigma)
    filt = np.exp(-0.5 * (sigma**2) * k2)
    smooth = np.real(np.fft.ifft2(np.fft.fft2(noise) * filt))

    smooth -= smooth.min()
    denom = smooth.max() - smooth.min()
    smooth = smooth / denom if denom > 1e-12 else np.full_like(smooth, 0.5)

    k = k_min + (k_max - k_min) * smooth
    return k.astype(np.float64)


def make_time_varying_gaussian_source(
    *,
    grid_shape: Tuple[int, int],
    domain_size: Tuple[float, float] = (1.0, 1.0),  # (Ly, Lx)
    centers: Tuple[Tuple[float, float], ...] = ((0.3, 0.3), (0.7, 0.6)),  # normalized
    widths: Tuple[float, ...] = (0.06, 0.08),                             # normalized
    amplitudes: Tuple[float, ...] = (3.0, -2.0),
    omega: float = 2.0 * np.pi,
) -> Callable[[float, Array, Array], Array]:
    """s(t,x,y) = Σ a_i cos(omega t) exp(-||x-c||^2/(2 sigma^2))."""
    H, W = grid_shape
    Ly, Lx = domain_size

    if not (len(centers) == len(widths) == len(amplitudes)):
        raise ValueError("centers, widths, amplitudes must have same length")

    blobs: list[tuple[float, float, float, float]] = []
    for (cxn, cyn), w, a in zip(centers, widths, amplitudes):
        cx = cxn * Lx
        cy = cyn * Ly
        sigma = float(w) * min(Lx, Ly)
        blobs.append((cx, cy, sigma, float(a)))

    def s_fn(t: float, xx: Array, yy: Array) -> Array:
        s = np.zeros((H, W), dtype=np.float64)
        for cx, cy, sigma, a in blobs:
            r2 = (xx - cx) ** 2 + (yy - cy) ** 2
            blob = np.exp(-0.5 * r2 / max(sigma**2, 1e-12))
            s += (a * np.cos(omega * t)) * blob
        return s

    return s_fn


# ----------------------------
# Sequence wrapper (matches Navier–Stokes style)
# ----------------------------

def _sequence_from_field(
    field: np.ndarray,
    controls: np.ndarray,
    times: np.ndarray,
    *,
    name: str,
    channel_names: Tuple[str, ...],
    force_field: np.ndarray | None = None,
    force_meta: Dict[str, Any] | None = None,
) -> "ObservationSequence":
    from src.data.types import ObservationSequence

    positions = field.reshape(field.shape[0], -1)
    velocities = np.gradient(positions, times, axis=0, edge_order=2)
    accelerations = np.gradient(velocities, times, axis=0, edge_order=2)

    metadata: Dict[str, Any] = {
        "name": name,
        "field_shape": field.shape[1:],
        "field_channels": field.shape[-1],
        "channel_names": channel_names,
        "regression_feature_names": (
            [f"x_{i}" for i in range(positions.shape[1])]
            + [f"xdot_{i}" for i in range(positions.shape[1])]
            + [f"u_{i}" for i in range(controls.shape[1])]
            + ["t"]
        ),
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


def make_heat_conduction_sequence(
    *,
    timesteps: int = 64,
    grid_shape: Tuple[int, int] | None = None,
    duration: float = 1.0,
    rho_cp: float = 1.0,
    include_source_channel: bool = True,
    seed: int | None = None,
) -> "ObservationSequence":
    """
    Generates an ObservationSequence where:
      - field (positions) is temperature T (scalar, 1 channel)
      - force_field is the flux vector q (and optionally source s)

    This makes it consistent with your pipeline:
      convert_to_force_field() will use sequence.force_field for diffusion models.
    """
    if grid_shape is None:
        grid_shape = (64, 64)

    # Example BCs (you can change these presets per experiment)
    bc = BoundarySet(
        left=BoundaryCondition("dirichlet", 1.0),
        right=BoundaryCondition("dirichlet", 0.0),
        bottom=BoundaryCondition("neumann_dTdn", 0.0),
        top=BoundaryCondition("neumann_dTdn", 0.0),
    )

    k = make_smooth_random_conductivity(
        grid_shape=grid_shape,
        k_min=0.4,
        k_max=1.6,
        smooth_sigma=0.07,
        domain_size=(1.0, 1.0),
        seed=seed,
    )

    source_fn = make_time_varying_gaussian_source(
        grid_shape=grid_shape,
        omega=2.0 * np.pi,
    )

    T_seq, q_seq, diag = simulate_heat_conduction(
        timesteps=timesteps,
        grid_shape=grid_shape,
        duration=duration,
        conductivity=k,
        rho_cp=rho_cp,
        bc=bc,
        source_fn=source_fn,
        seed=seed,
        max_solver_dt=1e-3,
    )

    times = diag["times"]

    # State field: temperature only (T,H,W,1)
    field = T_seq[..., None].astype(np.float32)
    channel_names = ("T",)

    # Controls: mean temperature + mean flux magnitude
    heat_content = np.mean(T_seq, axis=(1, 2))
    flux_mag = np.mean(np.linalg.norm(q_seq, axis=-1), axis=(1, 2))
    controls = np.stack([heat_content, flux_mag], axis=1).astype(np.float32)

    # Force field video: q (and optionally s as scalar channel)
    if include_source_channel and "source" in diag:
        s_seq = diag["source"].astype(np.float32)
        force_field = np.concatenate([q_seq.astype(np.float32), s_seq[..., None]], axis=-1)  # (T,H,W,3)
        force_channel_names = ("q_x", "q_y", "s")
        vector_indices = (0, 1)
        scalar_indices = (2,)
    else:
        force_field = q_seq.astype(np.float32)  # (T,H,W,2)
        force_channel_names = ("q_x", "q_y")
        vector_indices = (0, 1)
        scalar_indices = ()

    force_meta = {
        "force_field_channel_names": force_channel_names,
        "force_field_vector_indices": vector_indices,
        "force_field_scalar_indices": scalar_indices if scalar_indices else None,
        "force_field_type": "heat_flux",
        "solver": "finite_volume_explicit",
        "rho_cp": float(rho_cp),
        "k_stats": {"min": float(np.min(k)), "max": float(np.max(k)), "mean": float(np.mean(k))},
        "dx": float(diag["dx"]),
        "dy": float(diag["dy"]),
        "substeps_per_frame": int(diag["substeps_per_frame"]),
        "solver_dt": float(diag["solver_dt"]),
        "frame_dt": float(diag["frame_dt"]),
    }

    return _sequence_from_field(
        field=field,
        controls=controls,
        times=times,
        name="heat_conduction",
        channel_names=channel_names,
        force_field=force_field,
        force_meta=force_meta,
    )


if __name__ == "__main__":
    seq = make_heat_conduction_sequence(timesteps=800, grid_shape=(96, 96), duration=1.0, seed=0)
    ff = seq.force_field
    if ff is None:
        raise RuntimeError("force_field missing")

    try:
        import matplotlib.pyplot as plt
        from matplotlib import animation
    except ModuleNotFoundError:
        print("matplotlib not installed; skipping demo.")
        raise SystemExit(0)

    H, W = 96, 96
    T = seq.positions.reshape(seq.sequence_length, H, W, 1)[..., 0]
    flux_mag = np.linalg.norm(ff[..., :2], axis=-1)

    # Use real frame dt for nicer playback speed
    dt = float(seq.times[1] - seq.times[0]) if seq.sequence_length > 1 else 0.02
    interval_ms = max(1, int(1000.0 * dt))

    fig, ax = plt.subplots()
    im = ax.imshow(T[0], origin="lower")
    ax.set_title("Temperature T")
    ax.set_axis_off()

    def animate_T(i: int):
        im.set_data(T[i])
        return (im,)

    ani = animation.FuncAnimation(
        fig, animate_T, frames=T.shape[0], interval=interval_ms, blit=False
    )

    fig2, ax2 = plt.subplots()
    im2 = ax2.imshow(flux_mag[0], origin="lower")
    ax2.set_title("Flux magnitude |q|")
    ax2.set_axis_off()

    def animate_q(i: int):
        im2.set_data(flux_mag[i])
        return (im2,)

    ani2 = animation.FuncAnimation(
        fig2, animate_q, frames=flux_mag.shape[0], interval=interval_ms, blit=False
    )

    plt.show()
