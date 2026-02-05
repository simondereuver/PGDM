import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import copy
import pandas as pd
"""
x - temp of all cells
x. - q of all cells
x.. - delta q of all cells
u - source[t], k, source_continuous,  -: 
timesteps, H, W

problem:
x. -> 3D array
x.. -> 3D array
Timesteps, H, W, 5
"""

def new_generate_heat_conduction_data(params_list, time_steps = 100, return_flux: bool = True)-> np.ndarray: 
    """
    Docstring for generate_heat_conduction_data
    
    :param params_list: Contains a list of parameters the user wants to generate by
    :param time_steps: Contains the sequence length

    :return final_data: a numpy array of shape (B,S,C,H,W) where C contains
        [T, T_dot, T_ddot] unless return_flux=True, in which case a tuple
        (final_data, final_flux) is returned where final_flux is [qx, qy]
    """
    data_list = []
    flux_list = []
    u_list = []
    source_list = []
    for params in params_list:
        Nx, Ny = params["Nx"], params["Ny"]
        dx = params["dx"]
        data = np.zeros((time_steps, 3, Nx, Ny), dtype=np.float32)
        flux = np.zeros((time_steps, 2, Nx, Ny), dtype=np.float32)
        grid = params["temp"]
        T_prev = copy.deepcopy(grid)
        T_prev2 = copy.deepcopy(grid)
        q = copy.deepcopy(grid)
        delta_q = copy.deepcopy(q)
        conductivity = params["k"]
        u_list.append([params["k"]])
        source = np.zeros_like(params["temp"])
        cx,cy = params["source_pos"]
        cx = int(cx)
        cy = int(cy)
        dt = params["dt"]
        source_continuous = params["source_continuous"]

        source_applied = False
        source_data = np.zeros((time_steps, 1, Nx, Ny), dtype=np.float32)
        for m in range(time_steps):
            T_new = grid.copy()

            source.fill(0.0)
            if source_continuous:
                source[cx, cy] = params["init_heat"] / dt
            elif not source_applied:
                source[cx, cy] = params["init_heat"] / dt
                source_applied = True

            qx_arr = np.zeros_like(grid)
            qy_arr = np.zeros_like(grid)

            for i in range(1, Nx - 1):
                for j in range(1, Ny - 1):
                
                    kxp = 2 * conductivity[i, j] * conductivity[i+1, j] / (conductivity[i, j] + conductivity[i+1, j])
                    kxm = 2 * conductivity[i, j] * conductivity[i-1, j] / (conductivity[i, j] + conductivity[i-1, j])
                    kyp = 2 * conductivity[i, j] * conductivity[i, j+1] / (conductivity[i, j] + conductivity[i, j+1])
                    kym = 2 * conductivity[i, j] * conductivity[i, j-1] / (conductivity[i, j] + conductivity[i, j-1])

                    qx_p = -kxp * (grid[i+1, j] - grid[i, j]) / dx
                    qx_m = -kxm * (grid[i, j] - grid[i-1, j]) / dx
                    qy_p = -kyp * (grid[i, j+1] - grid[i, j]) / dx
                    qy_m = -kym * (grid[i, j] - grid[i, j-1]) / dx

                    div_q = -(qx_p - qx_m + qy_p - qy_m) / dx
                    T_new[i, j] = grid[i, j] + dt * (div_q + source[i, j])

                    qx_arr[i, j] = 0.5 * (qx_p + qx_m)
                    qy_arr[i, j] = 0.5 * (qy_p + qy_m)

            # Neumann BCs
            T_new[0, :]  = T_new[1, :]
            T_new[-1, :] = T_new[-2, :]
            T_new[:, 0]  = T_new[:, 1]
            T_new[:, -1] = T_new[:, -2]

            # --------------------
            # Time derivatives
            # --------------------
            x = T_new

            if m == 0:
                x_dot = np.zeros_like(x)
                x_ddot = np.zeros_like(x)
            elif m == 1:
                x_dot = (T_new - T_prev) / dt
                x_ddot = np.zeros_like(x)
            else:
                x_dot = (T_new - T_prev) / dt
                x_ddot = (T_new - 2*T_prev + T_prev2) / (dt**2)

            data[m, 0] = x
            data[m, 1] = x_dot
            data[m, 2] = x_ddot

            flux[m, 0] = qx_arr
            flux[m, 1] = qy_arr

            source_data[m, 0] = source

            T_prev2[:] = T_prev
            T_prev[:] = T_new
            grid[:] = T_new
        data_list.append(data)
        flux_list.append(flux)
        source_list.append(source_data)
    final_data = np.stack(data_list, axis=0)
    final_u = np.stack(u_list, axis=0)
    final_source = np.stack(source_list, axis=0)
    if return_flux:
        final_flux = np.stack(flux_list, axis=0)
        return final_data, final_flux, final_u, final_source
    return final_data, final_u, final_source
def generate_heat_conduction_data(params_list, time_steps=100):
    """
    Generates heat conduction data with flux outputs.

    Returns:
        final_data : (B, S, 3, H, W)  -> T, dT/dt, d²T/dt²
        final_q    : (B, S, 2, H, W)  -> qx, qy
        u_list     : list of parameters (k)
    """

    data_list = []
    q_list = []
    u_list = []

    for params in params_list:
        Nx, Ny = params["Nx"], params["Ny"]
        dx = params["dx"]
        dt = params["dt"]

        data = np.zeros((time_steps, 3, Ny, Nx), dtype=np.float32)
        q_data = np.zeros((time_steps, 2, Ny, Nx), dtype=np.float32)

        grid = params["temp"].copy()
        T_prev = grid.copy()
        T_prev2 = grid.copy()

        conductivity = params["k"]
        source = np.zeros_like(grid)

        cx, cy = map(int, params["source_pos"])
        source_continuous = params["source_continuous"]

        u_list.append([params["k"]])
        source_applied = False

        for m in range(time_steps):
            T_new = grid.copy()
            qx = np.zeros_like(grid)
            qy = np.zeros_like(grid)

            source.fill(0.0)
            if source_continuous:
                source[cx, cy] = params["init_heat"] / dt
            elif not source_applied:
                source[cx, cy] = params["init_heat"] / dt
                source_applied = True

            for i in range(1, Nx - 1):
                for j in range(1, Ny - 1):

                    kxp = 2 * conductivity[i, j] * conductivity[i+1, j] / (conductivity[i, j] + conductivity[i+1, j])
                    kxm = 2 * conductivity[i, j] * conductivity[i-1, j] / (conductivity[i, j] + conductivity[i-1, j])
                    kyp = 2 * conductivity[i, j] * conductivity[i, j+1] / (conductivity[i, j] + conductivity[i, j+1])
                    kym = 2 * conductivity[i, j] * conductivity[i, j-1] / (conductivity[i, j] + conductivity[i, j-1])

                    qx_p = -kxp * (grid[i+1, j] - grid[i, j]) / dx
                    qx_m = -kxm * (grid[i, j] - grid[i-1, j]) / dx
                    qy_p = -kyp * (grid[i, j+1] - grid[i, j]) / dx
                    qy_m = -kym * (grid[i, j] - grid[i, j-1]) / dx

                    # Cell-centered flux (average)
                    qx[i, j] = 0.5 * (qx_p + qx_m)
                    qy[i, j] = 0.5 * (qy_p + qy_m)

                    div_q = -(qx_p - qx_m + qy_p - qy_m) / dx
                    T_new[i, j] = grid[i, j] + dt * (div_q + source[i, j])

            # Neumann BCs
            T_new[0, :]  = T_new[1, :]
            T_new[-1, :] = T_new[-2, :]
            T_new[:, 0]  = T_new[:, 1]
            T_new[:, -1] = T_new[:, -2]

            qx[0, :]  = qx[1, :]
            qx[-1, :] = qx[-2, :]
            qx[:, 0]  = qx[:, 1]
            qx[:, -1] = qx[:, -2]

            qy[0, :]  = qy[1, :]
            qy[-1, :] = qy[-2, :]
            qy[:, 0]  = qy[:, 1]
            qy[:, -1] = qy[:, -2]

            # Time derivatives
            if m == 0:
                x_dot = np.zeros_like(T_new)
                x_ddot = np.zeros_like(T_new)
            elif m == 1:
                x_dot = (T_new - T_prev) / dt
                x_ddot = np.zeros_like(T_new)
            else:
                x_dot = (T_new - T_prev) / dt
                x_ddot = (T_new - 2*T_prev + T_prev2) / (dt**2)

            data[m, 0] = T_new
            data[m, 1] = x_dot
            data[m, 2] = x_ddot

            q_data[m, 0] = qx
            q_data[m, 1] = qy

            T_prev2[:] = T_prev
            T_prev[:] = T_new
            grid[:] = T_new

        data_list.append(data)
        q_list.append(q_data)

    final_data = np.stack(data_list, axis=0)
    final_q = np.stack(q_list, axis=0)
    final_u = np.stack(u_list, axis=0)

    return final_data, final_q, final_u
