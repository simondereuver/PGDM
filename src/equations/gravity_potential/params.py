import numpy as np

def generate_gravity_params(
    Nx,
    Ny,
    dx=1.0,
    max_samples=50,
    time_steps=200,
    gravity_speed=50.0,
    G=6.67430e-11,
    seed=None
):
    """
    Generates parameter dictionaries for the gravitational field solver.

    Returns:
        params_list : list of dicts
    """

    if seed is not None:
        np.random.seed(seed)

    params_list = []
    counter = 0

    # Sampling ranges
    mass_list = np.logspace(20, 25, 6)          # kg
    velocity_scale_list = np.linspace(0.2, 1.2, 5)
    separation_list = np.linspace(10, min(Nx, Ny) // 2, 5)

    dt = 0.4 * dx / gravity_speed  # CFL-like stability

    for m1 in mass_list:
        for m2 in mass_list:
            for vel_scale in velocity_scale_list:
                for sep in separation_list:

                    # --------------------------
                    # Positions
                    # --------------------------
                    cx = Nx * dx / 2
                    cy = Ny * dx / 2

                    pos1 = np.array([cx - sep/2, cy])
                    pos2 = np.array([cx + sep/2, cy])

                    # --------------------------
                    # Velocities (near-orbital)
                    # --------------------------
                    r = sep
                    v_circ = np.sqrt(G * (m1 + m2) / r)

                    v = vel_scale * v_circ

                    vel1 = np.array([0.0,  v * m2 / (m1 + m2)])
                    vel2 = np.array([0.0, -v * m1 / (m1 + m2)])

                    params = {
                        "Nx": Nx,
                        "Ny": Ny,
                        "dx": dx,
                        "dt": dt,
                        "gravity_speed": gravity_speed,
                        "masses": [m1, m2],
                        "init_pos": [pos1.tolist(), pos2.tolist()],
                        "init_vel": [vel1.tolist(), vel2.tolist()],
                        "time_steps": time_steps
                    }

                    params_list.append(params)
                    counter += 1

                    if counter >= max_samples:
                        return params_list

    return params_list
