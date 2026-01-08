import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import copy

# ----------------------------
# Grid and physical parameters
# ----------------------------
Nx, Ny = 80, 80
dx = 1.0
dt = 0.005
steps = 300
k_max = 4.0
init_heat = 1000.0
source_continuous = True
source_applied = False

assert dt <= dx**2 / (8 * k_max), "Unstable time step!"

# ----------------------------
# Fields
# ----------------------------
T = np.zeros((Nx, Ny), dtype=float)
k = np.ones((Nx, Ny), dtype=float)
S = np.zeros((Nx, Ny), dtype=float)

# Heterogeneous conductivity
k[25:55, 25:55] = 4.0

# Initial condition
#T[Nx//2, Ny//2] = init_heat

# ----------------------------
# Storage array
# ----------------------------
# (time, channels, Nx, Ny) where channels = [T, qx, qy, S]
frames = np.zeros((steps, 4, Nx, Ny), dtype=float)

# ----------------------------
# Matplotlib setup
# ----------------------------
fig, ax = plt.subplots()
im = ax.imshow(T, cmap="hot", vmin=0, vmax=1000, animated=True)
cbar = plt.colorbar(im, ax=ax)
cbar.set_label("Temperature")
ax.set_title("2D Heat Conduction")

# ----------------------------
# Animation update
# ----------------------------
def update(frame_idx):
    global T
    global S
    t = frame_idx * dt
    T_new = copy.deepcopy(T)

    # Time-varying heat source
    #S.fill(0.0)
    cx, cy = Nx // 2, Ny // 2
    
    #if frame_idx < 1:
    #    S[cx, cy] = init_heat   # constant pulse
    global source_applied

    S.fill(0.0)
    if source_continuous:
        S[cx, cy] = init_heat / dt
    else:
        if not source_applied:
            S[cx, cy] = init_heat / dt
            source_applied = True


    # Interior update (NO ROLLOVER)
    for i in range(1, Nx - 1):
        for j in range(1, Ny - 1):

            kxp = 2 * k[i, j] * k[i+1, j] / (k[i, j] + k[i+1, j])
            kxm = 2 * k[i, j] * k[i-1, j] / (k[i, j] + k[i-1, j])
            kyp = 2 * k[i, j] * k[i, j+1] / (k[i, j] + k[i, j+1])
            kym = 2 * k[i, j] * k[i, j-1] / (k[i, j] + k[i, j-1])

            qx_p = -kxp * (T[i+1, j] - T[i, j]) / dx
            qx_m = -kxm * (T[i, j] - T[i-1, j]) / dx
            qy_p = -kyp * (T[i, j+1] - T[i, j]) / dx
            qy_m = -kym * (T[i, j] - T[i, j-1]) / dx

            div_q = -(qx_p - qx_m + qy_p - qy_m) / dx
            T_new[i, j] = T[i, j] + dt * (div_q + S[i, j])

    # Neumann boundaries (zero flux)
    T_new[0, :]  = T_new[1, :]
    T_new[-1, :] = T_new[-2, :]
    T_new[:, 0]  = T_new[:, 1]
    T_new[:, -1] = T_new[:, -2]

    # Update temperature
    T[:] = T_new

    # Compute heat flux for storage
    qx = np.zeros_like(T)
    qy = np.zeros_like(T)
    qx[1:-1, :] = -k[1:-1, :] * (T[2:, :] - T[:-2, :]) / (2 * dx)
    qy[:, 1:-1] = -k[:, 1:-1] * (T[:, 2:] - T[:, :-2]) / (2 * dx)

    # Store frame (same stacking style as before)
    frames[frame_idx, 0] = T
    frames[frame_idx, 1] = qx
    frames[frame_idx, 2] = qy
    frames[frame_idx, 3] = S

    im.set_array(T)
    ax.set_title(f"2D Heat Conduction (t = {t:.2f})")

    if frame_idx % 10 == 0:
        print(
            frame_idx,
            "T.max =", T.max(),
            "T.sum =", T.sum()
        )

    return [im]

# ----------------------------
# Run animation
# ----------------------------
anim = FuncAnimation(
    fig,
    update,
    frames=steps,
    interval=30,
    blit=True
)

plt.show()

print("Stored frame tensor shape:", frames.shape)
