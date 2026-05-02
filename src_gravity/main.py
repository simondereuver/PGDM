import argparse
import pickle
import numpy as np

# --- v2 params + v3 solver imports ---
from src.equations.heat_conduction.params_dm_v2 import (
    sample_params_random,
    compute_dt_global,
    K_MAX_ALLOWED,
)

# Your solver file name in the paste is "solver_dm_v3.py".
# If you actually named it solver_dm_v2.py, just change this import.
from src.equations.heat_conduction.solver_dm_v2 import generate_heat_conduction_data


from src.SR.GPLearn.gplearn_functions import gp_learn_heat_flux_gp
from src.SR.DEAP.SR_fuctions import deap_learn_heat_flux_gp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run heat conduction pipeline with v2 params + v3 solver")

    parser.add_argument("--type", type=str, default="heat")
    parser.add_argument("--timesteps", type=int, default=64)
    parser.add_argument("--grid", type=int, default=128, help="Grid resolution (square)")
    parser.add_argument("--seed", type=int, default=0)

    # Number of independent simulations (batch size)
    parser.add_argument("--samples", type=int, default=1)

    # Desired spacing between SAVED frames (physical time)
    parser.add_argument("--dt_saved", type=float, default=1.0)

    # Ranges for sampling (optional overrides)
    parser.add_argument("--init_heat_min", type=float, default=100.0)
    parser.add_argument("--init_heat_max", type=float, default=500.0)
    parser.add_argument("--base_temp_min", type=float, default=0.0)
    parser.add_argument("--base_temp_max", type=float, default=300.0)

    # If you want to disable k blobs sometimes
    parser.add_argument("--allow_k_blob", action="store_true", default=True)

    return parser.parse_args()


def build_params_list_v2(
    Nx: int,
    Ny: int,
    seed: int,
    n_samples: int,
    desired_dt_saved: float,
    init_heat_range,
    base_temp_range,
    allow_k_blob: bool,
):
    """
    Create params_list in the v2/v3 convention:
      - temp, k, blob are (Ny, Nx)
      - dt is internal stable timestep
      - save_every chosen so dt_saved ~= desired_dt_saved
    """
    dx = 1.0

    # Stable INTERNAL dt based on worst-case k
    dt_internal = compute_dt_global(dx, K_MAX_ALLOWED)

    # Choose save_every to approximate desired dt_saved
    save_every = int(max(1, round(desired_dt_saved / dt_internal)))
    dt_saved_actual = dt_internal * save_every

    rng = np.random.default_rng(seed)
    params_list = []

    for _ in range(int(n_samples)):
        p = sample_params_random(
            Nx=Nx,
            Ny=Ny,
            dx=dx,
            rng=rng,
            init_heat_range=init_heat_range,
            base_temp_range=base_temp_range,
            allow_k_blob=allow_k_blob,
            # You can tune these too if you want:
            # sigma_range=(8.0, 14.0),
            # blob_norm="sum",
            # warmup_saved_range=(0, 16),
        )

        p["dt"] = float(dt_internal)
        p["save_every"] = int(save_every)
        p["dt_saved"] = float(dt_saved_actual)  # metadata
        p["seed"] = int(rng.integers(0, 2**31 - 1))  # per-sample randomness for time profile
        params_list.append(p)

    return params_list, dx, dt_internal, save_every, dt_saved_actual


def compute_source_from_params(params_list, time_steps: int):
    """
    Reconstruct the per-frame source field s(x,y,t) for the returned window:
      source[t] = source_power * a_out[t] * blob

    Returns:
      final_source: (B, T, Ny, Nx)
    """
    sources = []
    for p in params_list:
        blob = p["_source_blob"].astype(np.float32)  # (Ny,Nx)

        # v3 solver stores the used time profile window (length == time_steps)
        a_out = p.get("_a_out", None)
        if a_out is None:
            raise RuntimeError("Expected params['_a_out'] to be set by the solver, but it was missing.")
        a_out = a_out.astype(np.float32)
        if len(a_out) != time_steps:
            raise RuntimeError(f"Expected len(_a_out)=={time_steps}, got {len(a_out)}")

        # Source power per unit time (if you didn't set source_power explicitly,
        # v3 treats init_heat as source_power)
        source_power = float(p.get("source_power", p.get("init_heat", 0.0)))

        # Build (T,Ny,Nx)
        s = (source_power * a_out[:, None, None]) * blob[None, :, :]
        sources.append(s.astype(np.float32))

    return np.stack(sources, axis=0)  # (B,T,Ny,Nx)


def main():
    args = parse_args()
    if args.type != "heat":
        return None

    params_path = "./src/data/HC_Data/heat_params_v2.pkl"
    data_path = "./src/data/HC_Data/heat_data_v2.pkl"

    try:
        with open(params_path, "rb") as f:
            params_list = pickle.load(f)
        with open(data_path, "rb") as f:
            final_data, flux_data, final_u, final_source = pickle.load(f)

    except FileNotFoundError:
        # -------------------------
        # Generate params
        # -------------------------
        params_list, dx, dt_internal, save_every, dt_saved_actual = build_params_list_v2(
            Nx=args.grid,
            Ny=args.grid,
            seed=args.seed,
            n_samples=args.samples,
            desired_dt_saved=args.dt_saved,
            init_heat_range=(args.init_heat_min, args.init_heat_max),
            base_temp_range=(args.base_temp_min, args.base_temp_max),
            allow_k_blob=args.allow_k_blob,
        )

        print(f"[INFO] internal dt = {dt_internal:.6g}")
        print(f"[INFO] save_every  = {save_every}")
        print(f"[INFO] dt_saved    = {dt_saved_actual:.6g} (requested {args.dt_saved})")

        # -------------------------
        # Run solver: get BOTH data and flux
        # -------------------------
        final_data, flux_data = generate_heat_conduction_data(
            params_list=params_list,
            time_steps=args.timesteps,
            save_every=save_every,      # solver will also read params["save_every"]
            return_data=True,
            return_flux=True,
            return_flux_faces=False,
        )
        # final_data: (B,T,3,Ny,Nx)
        # flux_data : (B,T,2,Ny,Nx)

        # Package k like your old "final_u[b][0]"
        final_u = [[p["k"]] for p in params_list]

        # Reconstruct source per saved frame (B,T,Ny,Nx)
        final_source = compute_source_from_params(params_list, time_steps=args.timesteps)

        # Save cache
        with open(params_path, "wb") as f:
            pickle.dump(params_list, f)
        with open(data_path, "wb") as f:
            pickle.dump((final_data, flux_data, final_u, final_source), f)

    # -------------------------
    # Select sample
    # -------------------------
    b = 0
    t = -1

    T     = final_data[b, t, 0]   # (Ny, Nx)
    T_dot = final_data[b, t, 1]   # (Ny, Nx)

    qx = flux_data[b, t, 0]
    qy = flux_data[b, t, 1]

    # Conductivity
    k = final_u[b][0]  # (Ny,Nx)
    k_mat = k if np.ndim(k) == 2 else k * np.ones_like(T)

    # Source at this saved frame
    source = final_source[b, t]   # (Ny, Nx)

    # dx
    dx_val = float(params_list[b].get("dx", 1.0))

    # -------------------------
    # GP discovery: Fourier's law
    # -------------------------
    deap_fn = deap_learn_heat_flux_gp(T, params_list[b]["k"], qx, qy, dx_val)
    print(deap_fn["qx_expression"])
    print(deap_fn["qy_expression"])

    gp_fn = gp_learn_heat_flux_gp(T, params_list[b]["k"], qx, qy, dx_val)
    print(gp_fn["qx_expression"])
    print(gp_fn["qy_expression"])
    print(gp_fn["q_mse"])


if __name__ == "__main__":
    main()
