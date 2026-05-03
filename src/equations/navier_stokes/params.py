from typing import Optional
from dataclasses import dataclass
import numpy as np


FORCE_MODES = ("none", "single_vortex", "vortex_pair", "wake_push", "shear_band")


@dataclass
class NSParamsMAC:
    """Configuration for 2D MAC-grid Navier-Stokes simulations.

    Force-generation contract:
    - `force_true` is a center-grid interior body-force field on `(ny, nx, 2)`.
    - It is applied inside the domain as an external source term in momentum.
    - It is NOT the inflow boundary condition; inflow is controlled by
      `inflow_type` and `u_in_max`.
        - `force_mode` selects a structured family in
            {none, single_vortex, vortex_pair, wake_push, shear_band}.
    """

    # Resolution
    nx: int = 128
    ny: int = 128

    # Domain size
    lx: float = 1.0
    ly: float = 1.0

    # Physical parameters
    rho: float = 1.0
    mu: float = 1e-3  # dynamic viscosity

    # Time
    dt: float = 2.5e-2          # internal stable solver step (dt_base)
    steps: int = 256           # total INTERNAL steps
    save_stride: int = 8        # coarse interval = save_stride * dt
    save_div: bool = False

    # Reynolds parameterization
    Re: float | None = None

    # Obstacle selection
    obstacle_kind: str = "circle"
    obstacle_naca: str = "0012"
    obstacle_chord: float = 0.25
    obstacle_aoa_deg: float = 0.0

    obstacle_char_length: float | None = None
    obstacle_radius: float = 0.12
    obstacle_cx: float = 0.5
    obstacle_cy: float = 0.5

    # Inflow
    u_in_max: float = 1.0
    inflow_type: str = "poiseuille"  # "uniform" | "poiseuille"

    # Obstacle mask at centers (ny,nx)
    obstacle_mask: Optional[np.ndarray] = None

    # Poisson solver
    poisson_tol: float = 1e-8
    poisson_maxiter: int = 4000
    use_factorized_poisson: bool = True

    # Safety checks
    cfl_safety: float = 0.5
    raise_on_cfl: bool = False

    # Optional startup settling
    warmup_steps: int = 0

    # -----------------------------
    # TRUE coarse force schedule for diffusion/force-video training
    # -----------------------------
    force_mode: str = "none"            # one of FORCE_MODES (structured force family)
    force_amp: float = 0.0              # body-force amplitude in physical units
    force_num_blobs: int = 2            # basis count per coarse interval
    force_sigma_min: float = 0.05       # spatial scale lower bound (physical units)
    force_sigma_max: float = 0.20       # spatial scale upper bound (physical units)
    force_seed: int = 0                 # deterministic force schedule seed
    force_ar: float = 0.0               # AR(1) persistence, 0 <= force_ar < 1
    force_debug: bool = False

    def L_ref_for_re(self) -> float:
        if self.obstacle_mask is not None:
            if self.obstacle_char_length is None:
                raise ValueError(
                    "Re-based parameterization with a custom obstacle_mask requires setting "
                    "obstacle_char_length."
                )
            return float(self.obstacle_char_length)

        if self.obstacle_kind == "circle":
            return 2.0 * float(self.obstacle_radius)
        if self.obstacle_kind == "airfoil_naca4":
            return float(self.obstacle_chord)

        raise ValueError(
            f"Unknown obstacle_kind={self.obstacle_kind!r} for Reynolds parameterization."
        )

    def __post_init__(self) -> None:
        if self.obstacle_cy is None:
            self.obstacle_cy = 0.5 * float(self.ly)

        if self.Re is not None:
            if self.Re <= 0:
                raise ValueError("Re must be positive.")
            U = float(self.u_in_max)
            L = self.L_ref_for_re()
            nu = U * L / float(self.Re)
            self.mu = float(self.rho) * nu

        if self.nx < 8 or self.ny < 8:
            raise ValueError("nx, ny are too small.")
        if self.steps < 0:
            raise ValueError("steps must be >= 0.")
        if self.save_stride < 1:
            raise ValueError("save_stride must be >= 1.")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0.")
        if self.steps % self.save_stride != 0:
            raise ValueError("Use steps as a multiple of save_stride for clean coarse datasets.")

        self.force_mode = str(self.force_mode).lower()
        if self.force_mode not in FORCE_MODES:
            raise ValueError(f"force_mode must be one of: {' | '.join(FORCE_MODES)}")
        if self.force_amp < 0.0:
            raise ValueError("force_amp must be >= 0")
        if self.force_num_blobs < 1:
            raise ValueError("force_num_blobs must be >= 1")
        if self.force_sigma_min <= 0 or self.force_sigma_max <= 0:
            raise ValueError("force_sigma_min/max must be > 0")
        if self.force_sigma_min > self.force_sigma_max:
            raise ValueError("force_sigma_min must be <= force_sigma_max")
        if not (0.0 <= self.force_ar < 1.0):
            raise ValueError("force_ar must satisfy 0 <= force_ar < 1")
