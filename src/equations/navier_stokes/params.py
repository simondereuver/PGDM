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

    # Obstacle selection
    # - obstacle_mask: if provided, overrides all obstacle_* fields.
    # - obstacle_kind:
    #     * "circle" -> uses obstacle_radius/cx/cy (backward compatible)
    #     * "airfoil_naca4" -> uses obstacle_naca/obstacle_chord/obstacle_aoa_deg/cx/cy
    obstacle_kind: str = "circle"
    obstacle_naca: str = "0012"
    obstacle_chord: float = 0.25
    obstacle_aoa_deg: float = 0.0

    # Characteristic length for Reynolds parameterization when using a custom obstacle_mask.
    # If obstacle_mask is provided, the solver cannot infer L reliably here.
    obstacle_char_length: float | None = None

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

    def L_ref_for_re(self) -> float:
        """Characteristic length used for Reynolds-based viscosity.

        Rules:
          - If obstacle_mask is provided: require obstacle_char_length.
          - circle: L = 2 * obstacle_radius (diameter)
          - airfoil_naca4: L = obstacle_chord (chord)
        """
        if self.obstacle_mask is not None:
            if self.obstacle_char_length is None:
                raise ValueError(
                    "Re-based parameterization with a custom obstacle_mask requires setting "
                    "obstacle_char_length (the characteristic length scale for Re)."
                )
            return float(self.obstacle_char_length)

        if self.obstacle_kind == "circle":
            return 2.0 * float(self.obstacle_radius)
        if self.obstacle_kind == "airfoil_naca4":
            return float(self.obstacle_chord)

        raise ValueError(
            f"Unknown obstacle_kind={self.obstacle_kind!r} for Reynolds parameterization. "
            "Add this obstacle kind to NSParamsMAC.L_ref_for_re()."
        )

    def __post_init__(self) -> None:
        if self.obstacle_cy is None:
            self.obstacle_cy = 0.5 * float(self.ly)

        if self.Re is not None:
            # Reynolds parameterization:
            #   - Use U = u_in_max as reference velocity (existing convention)
            #   - Use L depending on obstacle kind:
            #       * circle: diameter = 2 * obstacle_radius
            #       * airfoil_naca4: chord = obstacle_chord
            #   - If obstacle_mask is provided (custom geometry), require obstacle_char_length.
            if self.Re <= 0:
                raise ValueError("Re must be positive.")
            U = float(self.u_in_max)
            L = self.L_ref_for_re()
            nu = U * L / float(self.Re)
            self.mu = float(self.rho) * nu

        if self.nx < 8 or self.ny < 8:
            raise ValueError("nx, ny are too small.")
