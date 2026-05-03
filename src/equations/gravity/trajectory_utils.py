from __future__ import annotations

import numpy as np


def canon_body_maps_TC(x: np.ndarray) -> np.ndarray:
    """
    Canonicalize body maps to (T, 2, H, W).

    Accepts:
      - (T, 2, H, W)
      - (2, T, H, W)
      - (B, T, 2, H, W) -> batch 0
    """
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 5:
        x = x[0]

    if x.ndim != 4:
        raise ValueError(f"Expected 4D or 5D body maps, got shape={x.shape}")

    if x.shape[1] == 2:
        return x
    if x.shape[0] == 2:
        return np.transpose(x, (1, 0, 2, 3))

    raise ValueError(f"Could not interpret body map shape {x.shape}")


def extract_positions_from_body_maps(
    body_maps: np.ndarray,
    *,
    dx: float = 1.0,
) -> np.ndarray:
    """
    Estimate tracked body positions from 2-channel rendered maps.

    Input:
      body_maps: (T,2,H,W)

    Returns:
      positions: (T,2,2) in world coordinates
    """
    maps_tc = canon_body_maps_TC(body_maps)
    T, C, H, W = maps_tc.shape
    if C != 2:
        raise ValueError(f"Expected C=2 body channels, got {C}")

    ys, xs = np.meshgrid(
        np.arange(H, dtype=np.float32) * float(dx),
        np.arange(W, dtype=np.float32) * float(dx),
        indexing="ij",
    )

    positions = np.zeros((T, 2, 2), dtype=np.float32)

    for t in range(T):
        for c in range(2):
            m = np.asarray(maps_tc[t, c], dtype=np.float32)
            s = float(m.sum())
            if s <= 1e-12:
                if t > 0:
                    positions[t, c] = positions[t - 1, c]
                else:
                    positions[t, c] = np.array([0.5 * (W - 1) * dx, 0.5 * (H - 1) * dx], dtype=np.float32)
                continue

            x_cm = float((m * xs).sum() / s)
            y_cm = float((m * ys).sum() / s)
            positions[t, c] = np.array([x_cm, y_cm], dtype=np.float32)

    return positions


def estimate_velocities_from_positions(
    positions_xy: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    positions_xy: (T,2,2)
    returns velocities: (T,2,2)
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


def estimate_accelerations_from_positions(
    positions_xy: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    positions_xy: (T,2,2)
    returns accelerations: (T,2,2)
    """
    pos = np.asarray(positions_xy, dtype=np.float32)
    T = pos.shape[0]
    acc = np.zeros_like(pos, dtype=np.float32)

    if T < 3:
        return acc

    acc[1:-1] = (pos[2:] - 2.0 * pos[1:-1] + pos[:-2]) / (float(dt) ** 2)
    acc[0] = acc[1]
    acc[-1] = acc[-2]
    return acc