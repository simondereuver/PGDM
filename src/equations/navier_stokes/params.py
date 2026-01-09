from typing import Optional
from dataclasses import dataclass
import numpy as np

@dataclass
class NSParamsMAC:
    # Resolution
    nx: int = 192
    ny: int = 64

    # Domain size
    lx: float = 4.0
    ly: float = 1.0

    # Physical parameters
    rho: float = 1.0
    mu: float = 1e-3  # dynamic viscosity

    # Time
    dt: float = 2.5e-3
    steps: int = 2000

    # Reynolds parameterization (U=u_in_max, L=2R)
    Re: float | None = None

    obstacle_radius: float = 0.12
    obstacle_cx: float = 1.0
    obstacle_cy: float | None = None  # defaults to ly/2

    # Inflow
    u_in_max: float = 1.0
    inflow_type: str = "poiseuille"  # "uniform" | "poiseuille" uniform not checked for stability

    # Obstacle mask at centers (ny,nx)
    obstacle_mask: Optional[np.ndarray] = None

    # Poisson solver
    poisson_tol: float = 1e-8
    poisson_maxiter: int = 4000
    use_factorized_poisson: bool = True

    # Safety checks
    cfl_safety: float = 0.5
    raise_on_cfl: bool = False

    save_stride: int = 1       # store every k-th step
    save_div: bool = False     # almost always False

    def __post_init__(self) -> None:
        if self.obstacle_cy is None:
            self.obstacle_cy = 0.5 * float(self.ly)

        if self.Re is not None:
            if self.Re <= 0:
                raise ValueError("Re must be positive.")
            U = float(self.u_in_max)
            L = 2.0 * float(self.obstacle_radius)  # diameter
            nu = U * L / float(self.Re)
            self.mu = float(self.rho) * nu

        if self.nx < 8 or self.ny < 8:
            raise ValueError("nx, ny are too small.")
