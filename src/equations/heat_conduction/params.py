import numpy as np
import copy
from src.equations.heat_conduction.solver import generate_heat_conduction_data
from src.equations.heat_conduction.animate import animate_batch_data
def sample_simulation_params(Nx, Ny, dx=1.0, seed=42, num_params=10):
    assert Nx > 0 and Ny > 0
    params_list = []
    for i in range(num_params):
        np.random.seed(seed + i)

        params = {}
        params["Nx"] = Nx
        params["Ny"] = Ny
        params["dx"] = dx

        params["init_heat"] = np.random.uniform(100, 3000)
        params["source_continuous"] = (np.random.rand() < 0.5)

        params["source_pos"] = (
            np.random.randint(Nx // 4, 3 * Nx // 4),
            np.random.randint(Ny // 4, 3 * Ny // 4),
        )

        base_k = np.random.uniform(5.0, 50.0)
        k = np.ones((Nx, Ny), dtype=np.float32) * base_k

        if np.random.rand() < 0.7:
            x0 = np.random.randint(10, Nx - 20)
            y0 = np.random.randint(10, Ny - 20)
            w = np.random.randint(5, 25)
            h = np.random.randint(5, 25)
            k[x0:x0+w, y0:y0+h] *= np.random.uniform(0.2, 3.0)

        params["k"] = k.astype(np.float32)

        base_temp = np.random.randint(0, 50)
        temp = np.ones((Nx, Ny), dtype=np.float32) * base_temp
        params["temp"] = temp

        k_max = float(k.max())
        params["dt"] = 0.8 * (dx**2 / (8 * k_max))

        params_list.append(params)

    return params_list

def generate_new_heat_data(Nx, Ny, dx=1, max_init_heat = 3000, max_base_k = 50, max_base_temp = 3000, max_samples = 1):
    init_heat_list = np.linspace(100, max_init_heat, 100)
    max_base_k_list = np.linspace(5.0, max_base_k)
    max_base_temp_list = np.linspace(0,max_base_temp, 10)
    Nx_list = np.linspace(5, Nx - Nx % 5, 5)
    Ny_list = np.linspace(5, Ny - Ny % 5, 5)
    params_list = []
    counter = 0
    for init_heat in init_heat_list:
        for base_k in max_base_k_list:
            for base_temp in max_base_temp_list:
                for nx in Nx_list:
                    for ny in Ny_list:
                        for i in range(2):
                            params = {}
                            params["Nx"] = Nx
                            params["Ny"] = Ny
                            params["dx"] = dx
                            params["init_heat"] = init_heat
                            params["source_continuous"] = False if i > 0 else True

                            params["source_pos"] = ( nx,ny )

                            k = np.ones((Nx, Ny)) * base_k

                            if np.random.rand() < 0.7:
                                x0 = np.random.randint(10, Nx - 20)
                                y0 = np.random.randint(10, Ny - 20)
                                w = np.random.randint(5, 25)
                                h = np.random.randint(5, 25)
                                k[x0:x0+w, y0:y0+h] *= np.random.uniform(0.2, 3.0)

                            params["k"] = k
                            temp = np.ones((Nx, Ny)) * base_temp

                            params["temp"] = temp
                            assert type(k) == np.ndarray
                            k_max = k.max()
                            params["dt"] = 0.8 * (dx**2 / (8 * k_max))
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

    return generate_heat_conduction_data(params_list)
animate_batch_data(generate_new_heat_data(64,64))
