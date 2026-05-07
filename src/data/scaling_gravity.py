from __future__ import annotations

import numpy as np
import torch


class FieldScaler:
    """
    Generic invertible scaler for signed fields.

    Modes:
      - "linear" / "std": y = x / scale
      - "asinh":          y = asinh(x / scale)

    Notes:
      - No clipping is applied here.
      - Inverse is exact:
          linear/std: x = y * scale
          asinh:      x = sinh(y) * scale
    """

    def __init__(self, mode: str, scale: float, eps: float = 1e-12):
        self.mode = str(mode).lower()
        self.scale = float(scale)
        self.eps = float(eps)

        if self.scale <= 0:
            raise ValueError(f"scale must be > 0, got {self.scale}")

        if self.mode not in {"linear", "std", "asinh"}:
            raise ValueError(
                f"Unknown mode '{mode}'. Use 'linear', 'std', or 'asinh'."
            )

    def forward_np(self, x: np.ndarray) -> np.ndarray:
        s = self.scale + self.eps
        if self.mode in {"linear", "std"}:
            return (x / s).astype(np.float32)
        return np.arcsinh(x / s).astype(np.float32)

    def inverse_np(self, y: np.ndarray) -> np.ndarray:
        s = self.scale
        if self.mode in {"linear", "std"}:
            return (y * s).astype(np.float32)
        return (np.sinh(y) * s).astype(np.float32)

    def forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        s = self.scale + self.eps
        if self.mode in {"linear", "std"}:
            return x / s
        return torch.asinh(x / s)

    def inverse_torch(self, y: torch.Tensor) -> torch.Tensor:
        s = self.scale
        if self.mode in {"linear", "std"}:
            return y * s
        return torch.sinh(y) * s


# Backward-compatible aliases
FluxScaler = FieldScaler
PhiScaler = FieldScaler