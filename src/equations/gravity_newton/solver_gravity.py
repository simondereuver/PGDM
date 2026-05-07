from __future__ import annotations

import numpy as np


def make_xy_grid(Nx: int, Ny: int, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns world-coordinate grids with shape (Ny, Nx).
    """
    xs = np.arange(Nx, dtype=np.float32) * float(dx)
    ys = np.arange(Ny, dtype=np.float32) * float(dx)
    xg, yg = np.meshgrid(xs, ys, indexing="xy")
    return xg.astype(np.float32), yg.astype(np.float32)


def render_single_mass_potential_field(
    *,
    Nx: int,
    Ny: int,
    dx: float,
    mass: float,
    position_xy: np.ndarray,
    G: float = 1.0,
    softening: float = 2.0,
) -> np.ndarray:
    """
    Render a softened Newtonian potential field on a 2D grid.

        Phi(x, y) = -G m / sqrt((x-xm)^2 + (y-ym)^2 + eps^2)

    Returns:
      phi: (Ny, Nx)
    """
    xg, yg = make_xy_grid(int(Nx), int(Ny), float(dx))
    px = float(position_xy[0])
    py = float(position_xy[1])
    eps2 = float(softening) ** 2
    r2 = (xg - px) ** 2 + (yg - py) ** 2 + eps2
    phi = -float(G) * float(mass) / np.sqrt(np.maximum(r2, 1e-12))
    return phi.astype(np.float32)


def render_single_mass_potential_sequence_from_positions(
    positions_xy: np.ndarray,
    *,
    mass: float,
    Nx: int,
    Ny: int,
    dx: float,
    G: float = 1.0,
    softening: float = 2.0,
) -> np.ndarray:
    """
    positions_xy: (T,2)

    Returns:
      phi_seq: (T,1,Ny,Nx)
    """
    pos = np.asarray(positions_xy, dtype=np.float32)
    T = int(pos.shape[0])
    phi_seq = np.zeros((T, 1, int(Ny), int(Nx)), dtype=np.float32)
    for t in range(T):
        phi_seq[t, 0] = render_single_mass_potential_field(
            Nx=int(Nx),
            Ny=int(Ny),
            dx=float(dx),
            mass=float(mass),
            position_xy=pos[t],
            G=float(G),
            softening=float(softening),
        )
    return phi_seq


def simulate_single_mass_potential_sequence(
    *,
    mass: float,
    pos_init_xy: np.ndarray,
    velocity_xy: np.ndarray,
    Nx: int,
    Ny: int,
    dx: float,
    dt_saved: float,
    time_steps: int,
    G: float = 1.0,
    softening: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-source constant-velocity sequence.

    The source trajectory is
        r(t_k) = r0 + v * (k * dt_saved)

    Returns:
      positions_saved:      (T,2)
      velocities_saved:     (T,2)
      accelerations_saved:  (T,2)  -- identically zero
      phi_saved:            (T,1,Ny,Nx)
    """
    T = int(time_steps)
    dt = float(dt_saved)

    pos0 = np.asarray(pos_init_xy, dtype=np.float32).reshape(2)
    vel = np.asarray(velocity_xy, dtype=np.float32).reshape(2)
    times = (np.arange(T, dtype=np.float32) * dt)[:, None]

    positions = pos0[None, :] + times * vel[None, :]
    velocities = np.repeat(vel[None, :], T, axis=0).astype(np.float32)
    accelerations = np.zeros_like(velocities, dtype=np.float32)

    phi_seq = render_single_mass_potential_sequence_from_positions(
        positions,
        mass=float(mass),
        Nx=int(Nx),
        Ny=int(Ny),
        dx=float(dx),
        G=float(G),
        softening=float(softening),
    )

    return positions.astype(np.float32), velocities, accelerations, phi_seq.astype(np.float32)