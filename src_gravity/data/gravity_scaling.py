from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch


ScaleMode = Literal["asinh", "standard", "linear"]
ScaleEstMode = Literal["std", "p99", "absmax"]


@dataclass
class PotentialScaleMeta:
    mode: str
    estimator: str
    scale: float
    shift: float
    eps: float


class PotentialScaler:
    """
    Invertible transform for gravitational-potential observations.

    Modes:
      - asinh:    y = asinh((x - shift) / scale)
      - standard: y = (x - shift) / scale
      - linear:   y = x / scale  (shift ignored)

    All modes are exactly invertible given stored (mode, scale, shift).
    That is the key property needed for symbolic-regression workflows later.
    """

    def __init__(self, mode: ScaleMode = "asinh", scale: float = 1.0, shift: float = 0.0, eps: float = 1e-12):
        mode = str(mode).lower()
        if mode not in {"asinh", "standard", "linear"}:
            raise ValueError(f"Unknown PotentialScaler mode={mode}")
        self.mode = mode
        self.scale = float(max(abs(scale), eps))
        self.shift = float(shift)
        self.eps = float(eps)

    def forward_np(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if self.mode == "asinh":
            return np.arcsinh((x - self.shift) / self.scale).astype(np.float32)
        if self.mode == "standard":
            return ((x - self.shift) / self.scale).astype(np.float32)
        return (x / self.scale).astype(np.float32)

    def inverse_np(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float32)
        if self.mode == "asinh":
            return (self.scale * np.sinh(y) + self.shift).astype(np.float32)
        if self.mode == "standard":
            return (self.scale * y + self.shift).astype(np.float32)
        return (self.scale * y).astype(np.float32)

    def forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.as_tensor(self.scale, dtype=x.dtype, device=x.device)
        shift = torch.as_tensor(self.shift, dtype=x.dtype, device=x.device)
        if self.mode == "asinh":
            return torch.asinh((x - shift) / scale)
        if self.mode == "standard":
            return (x - shift) / scale
        return x / scale

    def inverse_torch(self, y: torch.Tensor) -> torch.Tensor:
        scale = torch.as_tensor(self.scale, dtype=y.dtype, device=y.device)
        shift = torch.as_tensor(self.shift, dtype=y.dtype, device=y.device)
        if self.mode == "asinh":
            return scale * torch.sinh(y) + shift
        if self.mode == "standard":
            return scale * y + shift
        return scale * y

    def state_dict(self) -> dict:
        return {
            "potential_transform_mode": self.mode,
            "potential_scale": float(self.scale),
            "potential_shift": float(self.shift),
            "potential_scaler_eps": float(self.eps),
        }

    @classmethod
    def from_state_dict(cls, d: dict) -> "PotentialScaler":
        return cls(
            mode=str(d.get("potential_transform_mode", "asinh")),
            scale=float(d.get("potential_scale", 1.0)),
            shift=float(d.get("potential_shift", 0.0)),
            eps=float(d.get("potential_scaler_eps", 1e-12)),
        )


def estimate_potential_scaler_from_array(
    raw_phi: np.ndarray,
    mode: ScaleMode = "asinh",
    estimator: ScaleEstMode = "p99",
    eps: float = 1e-12,
) -> tuple[PotentialScaler, PotentialScaleMeta]:
    """
    Estimate a stable, invertible scaler from raw potential observations.

    raw_phi may have shape (B,T,C,H,W) or any array-like layout.
    For mode='asinh', shift is set to the global median and scale is estimated from
    the centered magnitude.
    """
    x = np.asarray(raw_phi, dtype=np.float32)
    flat = x.reshape(-1)

    if mode == "linear":
        shift = 0.0
    else:
        shift = float(np.median(flat))

    centered = flat - shift
    abs_centered = np.abs(centered)

    estimator = str(estimator).lower()
    if estimator == "std":
        scale = float(np.std(centered))
    elif estimator == "absmax":
        scale = float(np.max(abs_centered))
    elif estimator == "p99":
        scale = float(np.percentile(abs_centered, 99.0))
    else:
        raise ValueError(f"Unknown estimator={estimator}")

    scale = max(scale, eps)
    scaler = PotentialScaler(mode=mode, scale=scale, shift=shift, eps=eps)
    meta = PotentialScaleMeta(mode=str(mode), estimator=estimator, scale=scale, shift=shift, eps=float(eps))
    return scaler, meta
