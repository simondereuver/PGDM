import argparse
import pickle
import sys
import numpy as np

#HEAT
from src.equations.heat_conduction.params import generate_new_heat_data
from src.equations.heat_conduction.solver import generate_heat_conduction_data

#SR
from src.SR.GPLearn.gplearn_functions import gp_learn_heat_flux_gp
from src.SR.DEAP.SR_fuctions import deap_learn_heat_flux_gp

def run_heat(args: argparse.Namespace):
        try:
            with open("./src/data/HC_Data/heat_params.pkl", 'rb') as file:
                params = pickle.load(file)
            with open("./src/data/HC_Data/heat_data.pkl", 'rb') as file:
                params, final_data, flux_data = pickle.load(file)
        except FileNotFoundError:
        # -------------------------
        # Generate data
        # -------------------------

            final_data, flux_data, params = generate_new_heat_data(
                args.grid, args.grid,
                max_samples=args.max_samples,
                time_steps=args.timesteps,
                save_every=1,
                return_params=True,
                return_flux=True,
                )
            #final_data, flux_data = generate_heat_conduction_data(
            #        params_list=params,
            #        time_steps=args.timesteps,
            #        return_flux=True
            #    )
            #heat_data = (params, final_data, flux_data)
            #with open("./src/data/HC_Data/heat_params.pkl", 'wb') as file:
            #    pickle.dump(params, file)
            #with open("./src/data/HC_Data/heat_data.pkl", 'wb') as file:
            #    pickle.dump(heat_data, file)

        finally:
            # -------------------------
            # Select sample
            # -------------------------
            b = 0          # batch index
            t = -1         # timestep

            # Temperature and time derivative
            T     = final_data[b, t, 0]   # (H, W)

            # Heat flux
            qx = flux_data[b, t, 0]
            qy = flux_data[b, t, 1]

            # Conductivity
            k = params[b]["k"]
            print(k.shape, T.shape)
            k_mat = k
            # Source
            #source = final_source[b, t]

            #deap_ret = deap_learn_heat_flux_gp(
            #    k=k_mat,
            #    T=T,
            #    qx=qx,
            #    qy=qy
            #)
            #print(deap_ret)

            dx_val = params[b]["dx"] if isinstance(params, list) and "dx" in params[b] else 1.0
            gp_fn = gp_learn_heat_flux_gp(T, params[b]["k"], qx, qy, dx_val)
            #print("DEAP Discovered qx:", best_qx)
            #print("DEAP Discovered qy:", best_qy)
            print("GPLEARN Discovered qx:", gp_fn["qx_expression"])
            print("GPLEARN Discovered qy:", gp_fn["qy_expression"])
            print("GPLEARN Discovered q mse:", gp_fn["q_mse"])

            ##DM
            #----------------
            #----------------

            ## Enrichment
            # -------------------------
            # GP discovery: Fourier's law (gplearn implementation)
            # -------------------------

            ##____________RUN SR AGAIN AFTER ENRICHMENT____________
            ## -------------------------
            ## Select sample
            ## -------------------------
            #b = 0          # batch index
            #t = -1         # timestep

            ## Temperature and time derivative
            #T     = final_data[b, t, 0]   # (H, W)
            #T_dot = final_data[b, t, 1]   # (H, W)

            ## Heat flux
            #qx = flux_data[b, t, 0]
            #qy = flux_data[b, t, 1]

            ## Conductivity
            #k = params[b]["k"]
            #k_mat = k if np.ndim(k) == 2 else k * np.ones_like(T)

            ## Source
            #source = final_source[b, t]
            #best_qx, best_qy = deap_learn_heat_flux_gp(
            #    k_matrix=k_mat,
            #    T_matrix=T,
            #    q_matrix=(qx, qy)
            #)
            #print("Discovered qx:", best_qx)
            #print("Discovered qy:", best_qy)
            #dx_val = params[b]["dx"] if isinstance(params, list) and "dx" in params[b] else 1.0
            #gp_fn = gp_learn_heat_flux_gp(T, params[b]["k"], qx, qy, dx_val)
            #print("DEAP Discovered qx:", best_qx)
            #print("DEAP Discovered qy:", best_qy)
            #print("DEAP Discovered qx:", gp_fn["qx_expression"])
            #print("DEAP Discovered qy:", gp_fn["qy_expression"])
            #print("DEAP Discovered q mse:", gp_fn["q_mse"])
            #print("\nDiscovered energy balance equation:")
            #print(best_eq)
            #print("Discovered ∇·q law:", best_div_q)