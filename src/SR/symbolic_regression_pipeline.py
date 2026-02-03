from src.SR.DEAP import *
from src.SR.PythonSR import *
import numpy as np
import torch

"""
equations to be recovered:
    Heat Conduction:
        q = −k∇T    Currently stored in 
    Navier-Stokes:
"""
def transform_heat_from_torch(x: torch.Tensor,u: torch.Tensor):
    
    B,S,C,H,W = x.shape
    x = x.reshape(B*S, C, H, W)

    heat_array = x.numpy()
    temp_array = heat_array[:,0,:,:]
    q_array = heat_array[:,1,:,:]
    delta_q_array = heat_array[:,2,:,:]

    u_array = u.numpy()
    k_array = u_array[:,0]
    return temp_array, q_array, delta_q_array, k_array

def compute_fourier_terms(
    T: np.ndarray,
    dx: float,
    dt: float,
    k: float | np.ndarray,
    drop_boundary: int = 1
):
    """
    Compute Fourier-law quantities from T(t,x,y)

    Parameters
    ----------
    T : (T, Ny, Nx)
        Temperature field
    dx : float
        Spatial grid spacing (assumes dx = dy)
    dt : float
        Time step
    k : float or ndarray, shape (Ny, Nx)
        Thermal conductivity
    drop_boundary : int
        Number of boundary cells to remove (recommended >= 1)

    Returns
    -------
    dict of ndarrays with shape (T-1, Ny', Nx')
    """

    # -------------------------
    # Spatial gradients
    # -------------------------
    dTdx = np.gradient(T, dx, axis=2)
    dTdy = np.gradient(T, dx, axis=1)

    # -------------------------
    # Fourier heat flux
    # -------------------------
    qx = -k * dTdx
    qy = -k * dTdy

    # -------------------------
    # Divergence of heat flux
    # -------------------------
    div_q = (
        np.gradient(qx, dx, axis=2) +
        np.gradient(qy, dx, axis=1)
    )

    # -------------------------
    # Time derivative
    # -------------------------
    dTdt = (T[1:] - T[:-1]) / dt

    # -------------------------
    # Trim boundaries + align time
    # -------------------------
    sl = slice(drop_boundary, -drop_boundary)

    result = {
        "T": T[:-1, sl, sl],
        "dTdx": dTdx[:-1, sl, sl],
        "dTdy": dTdy[:-1, sl, sl],
        "qx": qx[:-1, sl, sl],
        "qy": qy[:-1, sl, sl],
        "div_q": div_q[:-1, sl, sl],
        "dTdt": dTdt[:, sl, sl],
    }

    return result
