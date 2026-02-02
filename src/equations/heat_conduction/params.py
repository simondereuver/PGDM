import numpy as np
import copy
from src.equations.heat_conduction.solver import generate_heat_conduction_data
from src.equations.heat_conduction.animate import animate_batch_data
import torch
from torch.utils.data import Dataset, DataLoader


class HeatCondVideoDataset(Dataset):
    """
    x: torch.Tensor (B, C, T, H, W)  (my diffusion input)
    params_list: list of dicts from sample_simulation_params
    Returns: (x0, cond_dict)
    """
    def __init__(self, x: torch.Tensor, params_list: list[dict]):
        assert x.ndim == 5, f"Expected (B,C,T,H,W), got {x.shape}"
        assert len(params_list) == x.shape[0]
        self.x = x
        self.params_list = params_list

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, idx):
        x0 = self.x[idx]  # (C, T, H, W)
        p = self.params_list[idx]

        _, T, H, W = x0.shape

        # --------------------
        # k_map (static)
        # --------------------
        # p["k"] is (Nx, Ny) in your pipeline
        # your x0 spatial is (H=Ny, W=Nx) if you used solver output (Ny, Nx)
        # so transpose k -> (Ny, Nx)
        k = torch.from_numpy(p["k"]).float().t()  # (H, W)
        k_map = k[None, None, :, :].repeat(1, T, 1, 1)  # (1, T, H, W)
        # normalize conductivity to [0,1] using known sampling bounds
        k_min, k_max = 5.0, 50.0
        k_map = (k_map - k_min) / (k_max - k_min)

        # --------------------
        # source_map(t) (time-varying)
        # --------------------
        source = torch.zeros((1, T, H, W), dtype=torch.float32)

        cx, cy = p["source_pos"]  # sampled in Nx,Ny indexing
        sx, sy = int(cx), int(cy)

        # convert to (y,x) for (H,W)
        y = sy
        x = sx

        init_heat = float(p["init_heat"])
        dt = float(p["dt"])
        val = init_heat / dt

        if bool(p["source_continuous"]):
            source[0, :, y, x] = val
        else:
            source[0, 0, y, x] = val

        # normalize source magnitude using known bounds from params
        # init_heat ∈ [100, 3000], k ∈ [5, 50], dt = 0.8 * (dx^2 / (8 * k_max))
        dx = float(p["dx"])
        k_min, k_max = 5.0, 50.0
        dt_min = 0.8 * (dx ** 2 / (8.0 * k_max))
        source_scale = 3000.0 / dt_min
        source = source / source_scale

        # --------------------
        # boundary mask (static)
        # --------------------
        bmask = torch.zeros((1, T, H, W), dtype=torch.float32)
        bmask[:, :, 0, :] = 1
        bmask[:, :, -1, :] = 1
        bmask[:, :, :, 0] = 1
        bmask[:, :, :, -1] = 1

        maps = torch.cat([k_map, source, bmask], dim=0)  # (3, T, H, W)

        # --------------------
        # vec scalars
        # --------------------
        source_cont = 1.0 if bool(p["source_continuous"]) else 0.0
        cx_norm = sx / max(1.0, (W - 1))
        cy_norm = sy / max(1.0, (H - 1))
        init_heat_norm = init_heat / 3000.0  # matches sampling range

        vec = torch.tensor([dx, init_heat_norm, source_cont, cx_norm, cy_norm], dtype=torch.float32)
        stacked_vecs = torch.stack(vec)
        cond = {"maps": maps, "vec": vec}
        return x0, cond

def sample_simulation_params(Nx, Ny, dx=1, seed=42, num_params = 10):
    assert Nx > 0
    assert Ny > 0
    params_list = []
    for i in num_params:
        params = {}
        np.random.seed = seed+i

        params["init_heat"] = np.random.uniform(100, 3000)
        params["source_continuous"] = np.random.rand() < 0.5

        params["source_pos"] = (
            np.random.randint(Nx // 4, 3 * Nx // 4),
            np.random.randint(Ny // 4, 3 * Ny // 4)
        )

        base_k = np.random.uniform(5.0, 50.0)
        k = np.ones((Nx, Ny)) * base_k

        if np.random.rand() < 0.7:
            x0 = np.random.randint(10, Nx - 20)
            y0 = np.random.randint(10, Ny - 20)
            w = np.random.randint(5, 25)
            h = np.random.randint(5, 25)
            k[x0:x0+w, y0:y0+h] *= np.random.uniform(0.2, 3.0)

        params["k"] = k
        base_temp = np.random.randint(0, 50)
        temp = np.ones((Nx, Ny)) * base_temp

        params["temp"] = temp

        k_max = k.max()
        params["dt"] = 0.8 * (dx**2 / (8 * k_max))
        params_list.append(params)

    return params_list

def generate_new_heat_data(Nx, Ny, dx=1, max_init_heat = 3000, max_base_k = 50, max_base_temp = 3000, max_samples = 50,time_steps=100):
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

    return params_list
#animate_batch_data(generate_new_heat_data(64,64))
