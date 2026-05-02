"""Shared dataset abstractions for the PGDM pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Tuple

import numpy as np


@dataclass
class ObservationSequence:
    """Physics time-series formatted as (x, x_dot, x_ddot, u, t)."""

    positions: np.ndarray  # (T, F)
    velocities: np.ndarray  # (T, F)
    accelerations: np.ndarray  # (T, F)
    controls: np.ndarray  # (T, C_u)
    times: np.ndarray  # (T,)
    metadata: Dict[str, Any] = field(default_factory=dict)
    force_field: np.ndarray | None = None  # optional (T, H, W, C)

    def __post_init__(self) -> None:
        T = self.positions.shape[0]
        for name, arr in {
            "velocities": self.velocities,
            "accelerations": self.accelerations,
            "controls": self.controls,
            "times": self.times,
        }.items():
            if arr.shape[0] != T:
                raise ValueError(f"{name} length {arr.shape[0]} must match positions length {T}")
        if self.force_field is not None and self.force_field.shape[0] != T:
            raise ValueError("force_field length must match sequence length")

    @property
    def feature_size(self) -> int:
        return self.positions.shape[1]

    @property
    def sequence_length(self) -> int:
        return self.positions.shape[0]

    def stacked_state(self) -> np.ndarray:
        """Return [x, x_dot, x_ddot, u, t] stacked for convenience."""

        t_column = self.times.reshape(-1, 1)
        return np.concatenate(
            [self.positions, self.velocities, self.accelerations, self.controls, t_column],
            axis=1,
        )

    def regression_view(self, output_idx: int = 0) -> Tuple[np.ndarray, np.ndarray, Iterable[str]]:
        """Create (X, y, feature_names) for SR models."""

        X = np.concatenate(
            [self.positions, self.velocities, self.controls, self.times.reshape(-1, 1)],
            axis=1,
        )
        y = self.accelerations[:, output_idx]
        feature_names = list(self.metadata.get("regression_feature_names", []))
        if not feature_names:
            f = self.positions.shape[1]
            feature_names = [f"x_{i}" for i in range(f)]
            feature_names += [f"xdot_{i}" for i in range(f)]
            feature_names += [f"u_{i}" for i in range(self.controls.shape[1])]
            feature_names += ["t"]
        return X, y, feature_names


@dataclass
class ForceFieldVideo:
    """Tensor representation used by diffusion models."""

    tensor: np.ndarray  # (T, H, W, C)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def shape(self) -> Tuple[int, int, int, int]:
        return self.tensor.shape


@dataclass
class ConversionRecord:
    """Information required to convert back from the force-field domain."""

    sequence: ObservationSequence
    grid_shape: Tuple[int, int]
    channel_names: Tuple[str, ...]
    metadata: Dict[str, Any] = field(default_factory=dict)
    vector_indices: Tuple[int, ...] | None = None
    scalar_indices: Tuple[int, ...] | None = None
