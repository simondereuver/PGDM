import torch
import numpy as np

import numpy as np

def compute_div_q(q, dx=1):
    """
    Compute divergence of heat flux ∇·q from a cell-centered flux field.

    Parameters
    ----------
    q : np.ndarray, shape (2, Ny, Nx)
        Heat flux field [qx, qy]
    dx : float
        Grid spacing (assumed equal in x and y)

    Returns
    -------
    div_q : np.ndarray, shape (Ny, Nx)
        Divergence of q
    """
    qx, qy = q

    div_q = np.zeros_like(qx)

    # interior central differences
    div_q[1:-1, 1:-1] = (
        (qx[1:-1, 2:] - qx[1:-1, :-2]) +
        (qy[2:, 1:-1] - qy[:-2, 1:-1])
    ) / (2.0 * dx)

    # Neumann BCs (copy interior)
    div_q[0, :]  = div_q[1, :]
    div_q[-1, :] = div_q[-2, :]
    div_q[:, 0]  = div_q[:, 1]
    div_q[:, -1] = div_q[:, -2]

    return div_q
    import numpy as np

def calc_T(T, S, q, dt, rho_c=1.0):
    """
    One explicit time step for temperature update.

    Parameters
    ----------
    T : np.ndarray, shape (128, 128)
        Current temperature field
    S : np.ndarray, shape (128, 128)
        Source term (per unit time)
    div_q : np.ndarray, shape (128, 128)
        Divergence of heat flux (∇·q)
    dt : float
        Time step
    rho_c : float, optional
        Volumetric heat capacity (default = 1)

    Returns
    -------
    T_next : np.ndarray, shape (128, 128)
        Updated temperature field
    """
    return T + dt * (S - compute_div_q(q)) / rho_c