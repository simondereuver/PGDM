import argparse
import pickle
import sys
import numpy as np
from src.equations.heat_conduction.params import generate_new_heat_data
from src.equations.heat_conduction.solver import generate_heat_conduction_data, new_generate_heat_conduction_data
from src.SR.GPLearn.gplearn_functions import gp_learn_heat_flux_gp
from src.SR.DEAP.SR_fuctions import deap_learn_heat_flux_gp

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PGDM pipeline for a physics task")

    #Common
    parser.add_argument("--type", type=str, default="heat")
    parser.add_argument("--timesteps", type=int, default=64)
    parser.add_argument("--grid", type=int, default=128, help="Grid resolution (square)")
    parser.add_argument("--seed", type=int, default=0)

    #Heat-Only
    parser.add_argument("--max_init_heat", type=float, default=3000)
    parser.add_argument("--max_base_k", type=float, default=50)
    parser.add_argument("--max_base_temp", type=float, default=3000)

    return parser.parse_args()

def main():
    args = parse_args()
    if args.type == "heat":
        try:
                with open("./src/data/HC_Data/heat_params.pkl", 'rb') as file:
                    params = pickle.load(file)
                with open("./src/data/HC_Data/heat_data.pkl", 'rb') as file:
                    final_data, flux_data,final_u,final_source = pickle.load(file)
        except FileNotFoundError:
            # -------------------------
            # Generate data
            # -------------------------
            params = generate_new_heat_data(
                args.grid,
                args.grid,
                1,
                args.max_init_heat,
                args.max_base_k,
                args.max_base_temp,
                time_steps=args.timesteps
            )
            final_data, flux_data, final_u, final_source = new_generate_heat_conduction_data(
                    params_list=params,
                    time_steps=args.timesteps,
                    return_flux=True
                )
            heat_data = (final_data, flux_data, final_u, final_source)
            with open("./src/data/HC_Data/heat_params.pkl", 'wb') as file:
                pickle.dump(params, file)
            with open("./src/data/HC_Data/heat_data.pkl", 'wb') as file:
                pickle.dump(heat_data, file)
    #elif args.type=="fluid":
    #elif args.type=="gravity":

    else:
        return None
    

    # -------------------------
    # Select sample
    # -------------------------
    b = 0          # batch index
    t = -1         # timestep

    # Temperature and time derivative
    T     = final_data[b, t, 0]   # (H, W)
    T_dot = final_data[b, t, 1]   # (H, W)

    # Heat flux
    qx = flux_data[b, t, 0]
    qy = flux_data[b, t, 1]

    # Conductivity
    k = final_u[b][0]
    k_mat = k if np.ndim(k) == 2 else k * np.ones_like(T)

    # Source
    source = final_source[b, t]
    #best_qx, best_qy = learn_heat_flux_gp(
    #    k_matrix=k_mat,
    #    T_matrix=T,
    #    q_matrix=(qx, qy)
    #)
#
    #print("Discovered qx:", best_qx)
    #print("Discovered qy:", best_qy)


    #DM
    #----------------
    #----------------

    # Enrichment
    # -------------------------
    # GP discovery: Fourier's law (gplearn implementation)
    # -------------------------
    dx_val = params[b]["dx"] if isinstance(params, list) and "dx" in params[b] else 1.0
    
    deap_fn = deap_learn_heat_flux_gp(T, params[b]["k"], qx, qy, dx_val)
    print(deap_fn["qx_expression"])
    print(deap_fn["qy_expression"])

    gp_fn = gp_learn_heat_flux_gp(T, params[b]["k"], qx, qy, dx_val)
    print(gp_fn["qx_expression"])
    print(gp_fn["qy_expression"])
    print(gp_fn["q_mse"])
    ## Spatial resolution
    #dx = params[b]["dx"]
    #dTdt = params[b]["dt"]
#
    ## -------------------------
    ## GP discovery: energy balance
    ## -------------------------
    #best_eq = learn_energy_balance_gp(
    #    qx=qx,
    #    qy=qy,
    #    dTdt=1,
    #    source=source,
    #    dx=dx,
    #    pop_size=400,
    #    ngen=50,
    #)
#
    #print("\nDiscovered energy balance equation:")
    #print(best_eq)
#
    #print("Discovered ∇·q law:", best_div_q)


if __name__ == "__main__":
    main()