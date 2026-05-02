from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Literal, Optional

import numpy as np

from src.data.types import ObservationSequence

NSComponent = Literal["x", "y"]


@dataclass
class SRDataset:
    X: np.ndarray
    y: np.ndarray
    feature_names: list[str]
    target_name: str


def _subsample(
    X: np.ndarray,
    y: np.ndarray,
    sample_count: Optional[int],
    seed: Optional[int],
) -> tuple[np.ndarray, np.ndarray]:
    if sample_count is None or sample_count <= 0 or sample_count >= X.shape[0]:
        return X, y
    rng = np.random.default_rng(seed)
    idx = rng.choice(X.shape[0], size=sample_count, replace=False)
    return X[idx], y[idx]


def build_navier_stokes_sr_dataset(
    sequence: ObservationSequence,
    *,
    component: NSComponent = "x",
    sample_count: Optional[int] = 50_000,
    seed: Optional[int] = None,
) -> SRDataset:
    """
    Regress:
      du_dt = -conv_u - dp_dx + nu*lap_u   (up to sign conventions)
    using features: conv_u, dp_dx, lap_u (or y-component equivalents)
    """
    from src.equations.navier_stokes import compute_flow_derivatives

    if "field_shape" not in sequence.metadata:
        raise ValueError("sequence.metadata['field_shape'] missing; cannot reshape field")

    T = sequence.sequence_length
    H, W, C = sequence.metadata["field_shape"]
    if C < 3:
        raise ValueError("Navier-Stokes sequence must have at least 3 channels (u,v,p)")

    field = sequence.positions.reshape(T, H, W, C)
    u = field[..., 0]
    v = field[..., 1]
    p = field[..., 2]
    velocity = np.stack([u, v], axis=-1)

    derivs = compute_flow_derivatives(
        velocity=velocity,
        pressure=p,
        times=sequence.times,
    )

    if component == "x":
        feats = ["conv_u", "dp_dx", "lap_u"]
        target = derivs["du_dt"]
        target_name = "du_dt"
    else:
        feats = ["conv_v", "dp_dy", "lap_v"]
        target = derivs["dv_dt"]
        target_name = "dv_dt"

    X_full = np.column_stack([derivs[name].reshape(-1) for name in feats])
    y_full = target.reshape(-1)

    X, y = _subsample(X_full, y_full, sample_count, seed)
    return SRDataset(X=X, y=y, feature_names=feats, target_name=target_name)


def build_heat_conduction_sr_dataset(
    sequence: ObservationSequence,
    *,
    sample_count: Optional[int] = 50_000,
    seed: Optional[int] = None,
) -> SRDataset:
    """
    Use the physically meaningful identity:
      rho_cp * dT/dt = -div(q) + s
    where q and (optionally) s come from sequence.force_field channels.
    This avoids needing k and BCs for SR.
    """
    if sequence.force_field is None:
        raise ValueError("Heat conduction SR requires sequence.force_field (q_x, q_y[, s])")

    if "field_shape" not in sequence.metadata:
        raise ValueError("sequence.metadata['field_shape'] missing; cannot reshape T")

    Tn = sequence.sequence_length
    H, W, C = sequence.metadata["field_shape"]
    if C < 1:
        raise ValueError("Heat conduction state must contain temperature channel")

    T_seq = sequence.positions.reshape(Tn, H, W, C)[..., 0]

    rho_cp = float(sequence.metadata.get("rho_cp", 1.0))
    dx = float(sequence.metadata.get("dx", 1.0 / max(W, 1)))
    dy = float(sequence.metadata.get("dy", 1.0 / max(H, 1)))

    dt = float(sequence.times[1] - sequence.times[0]) if Tn > 1 else 1.0
    dTdt = np.gradient(T_seq, dt, axis=0, edge_order=2)

    qx = sequence.force_field[..., 0]
    qy = sequence.force_field[..., 1]

    dqx_dx = np.gradient(qx, dx, axis=2, edge_order=2)
    dqy_dy = np.gradient(qy, dy, axis=1, edge_order=2)
    div_q = dqx_dx + dqy_dy

    # Target: rho_cp * dT/dt  ; Features: (-div_q) and (s if present)
    y_full = (rho_cp * dTdt).reshape(-1)

    cols = [(-div_q).reshape(-1)]
    names = ["neg_div_q"]

    if sequence.force_field.shape[-1] >= 3:
        s = sequence.force_field[..., 2]
        cols.append(s.reshape(-1))
        names.append("s")

    X_full = np.column_stack(cols)
    X, y = _subsample(X_full, y_full, sample_count, seed)

    return SRDataset(X=X, y=y, feature_names=names, target_name="rho_cp*dTdt")


SR_BUILDERS: Dict[str, Callable[..., SRDataset]] = {
    "navier_stokes": build_navier_stokes_sr_dataset,
    "heat_conduction": build_heat_conduction_sr_dataset,
}
