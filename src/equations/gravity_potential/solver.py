import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

G = 6.67430e-11  # gravitational constant

def simulate_two_body_gravity(
    pos_init,   # np.array([[x1, y1], [x2, y2]])
    masses,     # np.array([m1, m2])
    velocities_init=None,  # optional np.array([[vx1, vy1],[vx2, vy2]])
    Nx=100, Ny=100,       # grid size for potential
    dx=1.0, dy=1.0,       # grid spacing
    dt=0.00001,               # time step
    n_steps=5000            # number of simulation steps
):
    """
    Simulates two bodies in space affected by mutual gravity and computes gravitational potential on a grid.

    Returns:
        positions      : (n_steps, 2, 2) array
        velocities     : (n_steps, 2, 2) array
        accelerations  : (n_steps, 2, 2) array
        potentials     : (n_steps, Ny, Nx) array
    """
    N = 2  # two bodies

    if velocities_init is None:
        velocities = np.zeros((N, 2))
    else:
        velocities = velocities_init.copy()

    positions = np.zeros((n_steps, N, 2))
    velocities_all = np.zeros((n_steps, N, 2))
    accelerations_all = np.zeros((n_steps, N, 2))
    potentials_all = np.zeros((n_steps, Ny, Nx))

    pos = pos_init.copy()

    # Grid coordinates for potential
    x_grid = np.linspace(0, (Nx - 1) * dx, Nx)
    y_grid = np.linspace(0, (Ny - 1) * dy, Ny)
    X, Y = np.meshgrid(x_grid, y_grid)

    for t in range(n_steps):
        # --- Compute pairwise accelerations ---
        acc = np.zeros((N, 2))
        for i in range(N):
            for j in range(N):
                if i != j:
                    r_vec = pos[j] - pos[i]
                    r = np.linalg.norm(r_vec) + 1e-12  # avoid div by zero
                    acc[i] += G * masses[j] * r_vec / r**3

        # --- Integrate positions and velocities (Euler) ---
        velocities += acc * dt
        pos += velocities * dt

        # --- Compute gravitational potential on grid ---
        phi = np.zeros((Ny, Nx))
        for i in range(N):
            r_grid = np.sqrt((X - pos[i, 0])**2 + (Y - pos[i, 1])**2) + 1e-12
            phi -= G * masses[i] / r_grid  # potential is negative

        # --- Store results ---
        positions[t] = pos
        velocities_all[t] = velocities
        accelerations_all[t] = acc
        potentials_all[t] = phi

    return positions, velocities_all, accelerations_all, potentials_all


def animate_two_body_sim(positions, potentials, interval=30):
    """
    Animates the gravitational potential and body positions in real time.
    """
    n_steps, N, _ = positions.shape
    Ny, Nx = potentials.shape[1:]

    fig, ax = plt.subplots(figsize=(7, 7))

    # Initial plot
    img = ax.imshow(potentials[0], origin='lower', cmap='inferno', extent=[0, Nx, 0, Ny],
                vmin=-3e13, vmax=0)
    scatter = ax.scatter(positions[0, :, 0], positions[0, :, 1], s=100, c='cyan', edgecolors='black')

    cbar = plt.colorbar(img, ax=ax)
    cbar.set_label("Gravitational Potential")

    ax.set_xlim(0, Nx)
    ax.set_ylim(0, Ny)
    ax.set_title("Two-Body Gravity Simulation")

    def update(frame):
        img.set_data(potentials[frame])
        scatter.set_offsets(positions[frame])
        ax.set_title(f"t = {frame}")
        return img, scatter

    anim = FuncAnimation(fig, update, frames=n_steps, interval=interval, blit=False)
    plt.show()
    return anim
# Initial positions (x, y)
pos_init = np.array([[50.0, 50.0], [50.0, 70.0]])

# Masses
masses = np.array([6e24, 7e22])

# Optional initial velocities
vel_init = np.array([[0.0, 0.0], [5000000.0, 0.0]])

# Run simulation
positions, velocities, accelerations, potentials = simulate_two_body_gravity(
    pos_init, masses, velocities_init=vel_init, Nx=100, Ny=100, dt=0.0000001, n_steps=400
)

# Animate
animate_two_body_sim(positions, potentials)
