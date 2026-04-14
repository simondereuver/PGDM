from __future__ import annotations

import numpy as np

from .params import NSParamsMAC


def build_force_schedule(
    params: NSParamsMAC,
    xc: np.ndarray,
    yc: np.ndarray,
    mask_c: np.ndarray,
    n_intervals: int,
) -> np.ndarray:
    """
    Build one TRUE center-grid force field per coarse interval.

    Returns:
      force_schedule: (n_intervals, ny, nx, 2) float32
    """
    ny, nx = mask_c.shape
    out = np.zeros((n_intervals, ny, nx, 2), dtype=np.float64)

    if n_intervals <= 0:
        return out.astype(np.float32)

    if params.force_mode == "none" or params.force_amp <= 0.0:
        return out.astype(np.float32)

    rng = np.random.default_rng(int(params.force_seed))
    X, Y = np.meshgrid(xc.astype(np.float64), yc.astype(np.float64))
    prev = np.zeros((ny, nx, 2), dtype=np.float64)
    alpha = float(params.force_ar)

    for k in range(n_intervals):
        fresh = np.zeros((ny, nx, 2), dtype=np.float64)

        for _ in range(int(params.force_num_blobs)):
            cx = float(rng.uniform(0.10 * params.lx, 0.90 * params.lx))
            cy = float(rng.uniform(0.10 * params.ly, 0.90 * params.ly))
            sig = float(rng.uniform(params.force_sigma_min, params.force_sigma_max))

            ax = float(rng.uniform(-params.force_amp, params.force_amp))
            ay = float(rng.uniform(-params.force_amp, params.force_amp))

            rr2 = (X - cx) ** 2 + (Y - cy) ** 2
            g = np.exp(-0.5 * rr2 / (sig * sig + 1e-12))

            fresh[..., 0] += ax * g
            fresh[..., 1] += ay * g

        Fk = alpha * prev + (1.0 - alpha) * fresh if alpha > 0.0 else fresh
        Fk[mask_c.astype(bool)] = 0.0
        out[k] = Fk
        prev = Fk.copy()

    return out.astype(np.float32)