from __future__ import annotations

from typing import Iterable

import numpy as np


def canon_phi_THW(x: np.ndarray) -> np.ndarray:
    """
    Canonicalize potential to shape (T, H, W).

    Accepts:
      - (T, H, W)
      - (T, 1, H, W)
      - (1, T, H, W)
      - (B, T, 1, H, W) -> takes batch 0
    """
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 5:
        x = x[0]

    if x.ndim == 4:
        if x.shape[1] == 1:   # (T,1,H,W)
            return x[:, 0]
        if x.shape[0] == 1:   # (1,T,H,W)
            return x[0]

    if x.ndim == 3:
        return x

    raise ValueError(f"Could not interpret phi shape {x.shape}")


def canon_positions_T22(x: np.ndarray) -> np.ndarray:
    """
    Canonicalize positions to shape (T, 2, 2).

    Accepts:
      - (T, 2, 2)
      - (2, 2) -> treated as one frame
      - (B, T, 2, 2) -> takes batch 0
    """
    x = np.asarray(x, dtype=np.float32)

    if x.ndim == 4:
        x = x[0]

    if x.ndim == 2 and x.shape == (2, 2):
        return x[None, ...]

    if x.ndim == 3 and x.shape[1:] == (2, 2):
        return x

    raise ValueError(f"Could not interpret positions shape {x.shape}")


def variable_names_for_feature_mode(feature_mode: str) -> list[str]:
    feature_mode = str(feature_mode).lower()
    if feature_mode == "inv_r":
        return ["m1", "m2", "inv_r1", "inv_r2"]
    if feature_mode == "r":
        return ["m1", "m2", "r1", "r2"]
    raise ValueError(f"Unknown feature_mode={feature_mode}")


def build_gravity_sr_rows_single(
    phi_data: np.ndarray,
    positions_data: np.ndarray,
    masses: np.ndarray,
    *,
    dx: float = 1.0,
    feature_mode: str = "inv_r",
    min_radius_factor: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build regression rows for the direct Newtonian potential law.

    Target:
        phi(x,y,t)

    Features:
      feature_mode="inv_r":
        X[:,0] = m1
        X[:,1] = m2
        X[:,2] = 1 / r1
        X[:,3] = 1 / r2

      feature_mode="r":
        X[:,0] = m1
        X[:,1] = m2
        X[:,2] = r1
        X[:,3] = r2

    where r1, r2 are distances from each grid cell to each body at time t.

    Pixels too close to either body are masked out to avoid singular domination.
    """
    phi_seq = canon_phi_THW(phi_data)              # (T,H,W)
    pos_seq = canon_positions_T22(positions_data)  # (T,2,2)
    masses = np.asarray(masses, dtype=np.float32).reshape(-1)

    if masses.shape != (2,):
        raise ValueError(f"masses must have shape (2,), got {masses.shape}")

    if phi_seq.shape[0] != pos_seq.shape[0]:
        raise ValueError(
            f"Time mismatch: phi has T={phi_seq.shape[0]}, positions have T={pos_seq.shape[0]}"
        )

    T, H, W = phi_seq.shape
    m1 = float(masses[0])
    m2 = float(masses[1])

    ys, xs = np.meshgrid(
        np.arange(H, dtype=np.float32) * float(dx),
        np.arange(W, dtype=np.float32) * float(dx),
        indexing="ij",
    )

    X_all = []
    y_all = []

    min_radius = float(min_radius_factor) * float(dx)

    feature_mode = str(feature_mode).lower()
    if feature_mode not in {"inv_r", "r"}:
        raise ValueError(f"Unknown feature_mode={feature_mode}")

    for t in range(T):
        p1 = pos_seq[t, 0]
        p2 = pos_seq[t, 1]

        r1 = np.sqrt((xs - p1[0]) ** 2 + (ys - p1[1]) ** 2).astype(np.float32)
        r2 = np.sqrt((xs - p2[0]) ** 2 + (ys - p2[1]) ** 2).astype(np.float32)

        mask = (r1 >= min_radius) & (r2 >= min_radius) & np.isfinite(phi_seq[t])

        if feature_mode == "inv_r":
            inv_r1 = 1.0 / np.maximum(r1, 1e-6)
            inv_r2 = 1.0 / np.maximum(r2, 1e-6)
            X_t = np.column_stack([
                np.full(mask.sum(), m1, dtype=np.float32),
                np.full(mask.sum(), m2, dtype=np.float32),
                inv_r1[mask].astype(np.float32),
                inv_r2[mask].astype(np.float32),
            ])
        else:
            X_t = np.column_stack([
                np.full(mask.sum(), m1, dtype=np.float32),
                np.full(mask.sum(), m2, dtype=np.float32),
                r1[mask].astype(np.float32),
                r2[mask].astype(np.float32),
            ])

        y_t = phi_seq[t][mask].astype(np.float32)

        finite = np.isfinite(X_t).all(axis=1) & np.isfinite(y_t)
        X_all.append(X_t[finite])
        y_all.append(y_t[finite])

    if not X_all:
        raise RuntimeError("No valid SR rows were built.")

    X = np.concatenate(X_all, axis=0)
    y = np.concatenate(y_all, axis=0)
    return X, y


def collect_gravity_sr_rows(
    examples: Iterable[dict],
    *,
    dx: float = 1.0,
    feature_mode: str = "inv_r",
    min_radius_factor: float = 2.0,
    max_rows: int | None = None,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Pool rows across many examples.

    Each example dict must contain:
      - "phi"
      - "positions"
      - "masses"
    """
    X_list = []
    y_list = []

    for ex in examples:
        X_i, y_i = build_gravity_sr_rows_single(
            phi_data=ex["phi"],
            positions_data=ex["positions"],
            masses=ex["masses"],
            dx=dx,
            feature_mode=feature_mode,
            min_radius_factor=min_radius_factor,
        )
        X_list.append(X_i)
        y_list.append(y_i)

    if not X_list:
        raise RuntimeError("No examples were provided for gravity SR.")

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    if max_rows is not None and len(y) > int(max_rows):
        rng = np.random.default_rng(int(random_state))
        idx = rng.choice(len(y), size=int(max_rows), replace=False)
        X = X[idx]
        y = y[idx]

    return X, y


def train_eval_split_rows(
    X: np.ndarray,
    y: np.ndarray,
    *,
    eval_fraction: float = 0.2,
    random_state: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not (0.0 < float(eval_fraction) < 1.0):
        raise ValueError(f"eval_fraction must be in (0,1), got {eval_fraction}")

    n = int(len(y))
    if n < 10:
        raise ValueError(f"Need at least 10 rows for a train/eval split, got {n}")

    rng = np.random.default_rng(int(random_state))
    perm = rng.permutation(n)

    n_eval = max(1, int(round(float(eval_fraction) * n)))
    eval_idx = perm[:n_eval]
    train_idx = perm[n_eval:]

    return X[train_idx], y[train_idx], X[eval_idx], y[eval_idx]