# src/equations/heat_conduction/params.py
import numpy as np

from src.equations.heat_conduction.solver_dm import (
    generate_heat_conduction_data,
    make_gaussian_blob,
)

# GLOBAL DATASET STABILITY RULES
K_MIN_ALLOWED = 5.0
K_MAX_ALLOWED = 50.0   # cap conductivity so dt can be global and stable
DT_SAFETY = 0.8        # safety factor for dt scheme

def compute_dt_global(dx: float, k_max_allowed: float = K_MAX_ALLOWED) -> float:
    """
    Global dt chosen for stability of explicit scheme using the worst-case conductivity.
    Matches your previous formula:
        dt = 0.8 * (dx^2 / (8 * k_max))
    but now k_max is fixed to k_max_allowed for all samples.
    """
    return float(DT_SAFETY * (dx**2 / (8.0 * float(k_max_allowed))))


def sample_simulation_params(Nx, Ny, dx=1.0, seed=42, num_params=10):
    """
    (Kept for compatibility) Returns params with:
      - k clipped to [K_MIN_ALLOWED, K_MAX_ALLOWED]
      - dt fixed globally across all samples
    """
    assert Nx > 0 and Ny > 0
    params_list = []

    dt_global = compute_dt_global(dx, K_MAX_ALLOWED)

    for i in range(num_params):
        np.random.seed(seed + i)

        params = {}
        params["Nx"] = Nx
        params["Ny"] = Ny
        params["dx"] = float(dx)

        params["init_heat"] = float(np.random.uniform(100, 3000))
        params["source_continuous"] = bool(np.random.rand() < 0.5)

        params["source_pos"] = (
            int(np.random.randint(Nx // 4, 3 * Nx // 4)),
            int(np.random.randint(Ny // 4, 3 * Ny // 4)),
        )

        base_k = float(np.random.uniform(K_MIN_ALLOWED, K_MAX_ALLOWED))
        k = np.ones((Nx, Ny), dtype=np.float32) * base_k

        if np.random.rand() < 0.7:
            x0 = int(np.random.randint(10, Nx - 20))
            y0 = int(np.random.randint(10, Ny - 20))
            w = int(np.random.randint(5, 25))
            h = int(np.random.randint(5, 25))
            k[x0:x0 + w, y0:y0 + h] *= float(np.random.uniform(0.2, 3.0))

        # CAP k
        k = np.clip(k, K_MIN_ALLOWED, K_MAX_ALLOWED).astype(np.float32)
        params["k"] = k

        base_temp = float(np.random.randint(0, 50))
        temp = np.ones((Nx, Ny), dtype=np.float32) * base_temp
        params["temp"] = temp

        # FIX dt globally
        params["dt"] = float(dt_global)

        params_list.append(params)

    return params_list


def generate_new_heat_data(
    Nx,
    Ny,
    dx=1,
    max_init_heat=3000,
    max_base_k=50,       # kept for API compatibility but we override with K_MAX_ALLOWED
    max_base_temp=3000,
    max_samples=1,
    save_every: int = 4,
    time_steps: int = 32,
    return_params: bool = False,
    return_flux: bool = False,
):
    """
    Generates heat conduction data with:
      - k capped to [K_MIN_ALLOWED, K_MAX_ALLOWED]
      - dt fixed globally across all samples based on K_MAX_ALLOWED
    """

    dx = float(dx)
    dt_global = compute_dt_global(dx, K_MAX_ALLOWED)
    dt_saved_global = dt_global * int(save_every)

    init_heat_list = np.linspace(100, max_init_heat, 100)

    # Your original code had: np.linspace(5.0, max_base_k) (default num=50)
    # But we want to guarantee k stays in [K_MIN_ALLOWED, K_MAX_ALLOWED].
    base_k_list = np.linspace(K_MIN_ALLOWED, K_MAX_ALLOWED, 50)

    base_temp_list = np.linspace(0, max_base_temp, 10)
    Nx_list = np.linspace(5, Nx - Nx % 5, 5).astype(int)
    Ny_list = np.linspace(5, Ny - Ny % 5, 5).astype(int)

    params_list = []
    counter = 0

    for init_heat in init_heat_list:
        init_heat = float(init_heat)
        for base_k in base_k_list:
            base_k = float(base_k)
            for base_temp in base_temp_list:
                base_temp = float(base_temp)
                for nx in Nx_list:
                    nx = int(nx)
                    for ny in Ny_list:
                        ny = int(ny)

                        for i in range(2):
                            params = {}
                            params["Nx"] = int(Nx)
                            params["Ny"] = int(Ny)
                            params["dx"] = dx

                            params["init_heat"] = init_heat
                            params["source_continuous"] = bool(False if i > 0 else True)

                            params["source_pos"] = (nx, ny)
                            params["source_sigma_pix"] = float(np.random.uniform(1.5, 6.0))
                            params["source_time_mode"] = "random_blocks"

                            # k field
                            k = np.ones((Nx, Ny), dtype=np.float32) * base_k

                            if np.random.rand() < 0.7:
                                x0 = int(np.random.randint(10, Nx - 20))
                                y0 = int(np.random.randint(10, Ny - 20))
                                w = int(np.random.randint(5, 25))
                                h = int(np.random.randint(5, 25))
                                k[x0:x0 + w, y0:y0 + h] *= float(np.random.uniform(0.2, 3.0))

                            # CAP k
                            k = np.clip(k, K_MIN_ALLOWED, K_MAX_ALLOWED).astype(np.float32)
                            params["k"] = k

                            # initial temperature
                            temp = np.ones((Nx, Ny), dtype=np.float32) * base_temp
                            params["temp"] = temp

                            # FIX dt globally
                            params["dt"] = float(dt_global)
                            params["save_every"] = int(save_every)
                            params["dt_saved"] = float(dt_saved_global)

                            # precompute spatial source blob
                            cx, cy = params["source_pos"]
                            params["_source_blob"] = make_gaussian_blob(
                                Nx, Ny, int(cx), int(cy), params["source_sigma_pix"]
                            )

                            params_list.append(params)
                            counter += 1

                            if counter >= max_samples:
                                break
                        if counter >= max_samples:
                            break
                    if counter >= max_samples:
                        break
                if counter >= max_samples:
                    break
            if counter >= max_samples:
                break
        if counter >= max_samples:
            break

    if return_flux:
        data, flux = generate_heat_conduction_data(
            params_list,
            time_steps=time_steps,
            return_flux=True,
            save_every=save_every,
        )
        if return_params:
            return data, flux, params_list
        return data, flux

    data = generate_heat_conduction_data(
        params_list,
        time_steps=time_steps,
        save_every=save_every,
    )
    if return_params:
        return data, params_list
    return data


if __name__ == "__main__":
    data, flux, params_list = generate_new_heat_data(
        64, 64,
        max_samples=10,
        time_steps=32,
        save_every=4,
        return_params=True,
        return_flux=True,
    )
    print("dt_global (example):", params_list[0]["dt"])
    print("k min/max (example):", float(params_list[0]["k"].min()), float(params_list[0]["k"].max()))
