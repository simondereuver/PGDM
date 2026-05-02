import argparse
import pickle
import sys
import numpy as np

from src.run_heat import run_heat
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PGDM pipeline for a physics task")

    #Common
    parser.add_argument("--type", type=str, default="heat")
    parser.add_argument("--timesteps", type=int, default=128)
    parser.add_argument("--grid", type=int, default=128, help="Grid resolution (square)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=1)

    #Heat-Only
    parser.add_argument("--max_init_heat", type=float, default=3000)
    parser.add_argument("--max_base_k", type=float, default=50)
    parser.add_argument("--max_base_temp", type=float, default=3000)

    #Gravity-Only
    parser.add_argument("--max_mass", type=float, default=100.0)
    parser.add_argument("--min_mass", type=float, default=0.5)
    parser.add_argument("--init-mode", type=str, default="orbit")

    return parser.parse_args()

def main():
    args = parse_args()
    if args.type == "heat":
        print("running heat")
        run_heat(args)
    #elif args.type=="fluid":
    elif args.type=="gravity":
        print("running gravity")
        run_gravity(args)


    else:
        return None

if __name__ == "__main__":
    main()