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

def generate_heat_conduction_data(params_list, time_steps = 100)-> np.ndarray: 
    """
    Docstring for generate_heat_conduction_data
    
    :param params_list: Contains a list of parameters the user wants to generate by
    :param time_steps: Contains the sequence length

    :return final_data: a numpy array of shape (B,S,H,W,C) where C contains
    """
    data_list = []
    for params in params_list:
        Nx, Ny = params["Nx"], params["Ny"]
        dx = params["dx"]
        data = np.zeros((time_steps, 3, Ny, Nx), dtype=np.float32)
        grid = params["temp"]
        T_prev = copy.deepcopy(grid)
        T_prev2 = copy.deepcopy(grid)
        q = copy.deepcopy(grid)
        delta_q = copy.deepcopy(q)
        conductivity = params["k"]
        source = np.zeros_like(params["temp"])
        cx,cy = params["source_pos"]
        cx = int(cx)
        cy = int(cy)
        dt = params["dt"]
        source_continuous = params["source_continuous"]

        source_applied = False
        for m in range(time_steps):
            T_new = grid.copy()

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

                    div_q = -(qx_p - qx_m + qy_p - qy_m) / dx
                    T_new[i, j] = grid[i, j] + dt * (div_q + source[i, j])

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

            T_prev2[:] = T_prev
            T_prev[:] = T_new
            grid[:] = T_new
        data_list.append(data)
    final_data = np.stack(data_list, axis=0)
    final_data.reshape((final_data.shape[0],
                        final_data.shape[1],
                        final_data.shape[3], 
                        final_data.shape[4],
                        final_data.shape[2]))
    return final_data
