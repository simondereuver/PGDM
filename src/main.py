"""
CLI entrypoint for running the PGDM pipeline on a chosen physics task.
Usage:
  python -m src.main --task navier_stokes
  python -m src.main --task heat_conduction
"""
from __future__ import annotations

import argparse
from pprint import pprint

from src.pipeline import PipelineConfig, DataGenerationConfig, available_tasks, run_pipeline
from src.SR.pysr_wrapper import SymbolicRegressionConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PGDM pipeline for a physics task")

    # Task selection
    parser.add_argument("--task", choices=available_tasks(), required=True)

    # Common sim args
    parser.add_argument("--timesteps", type=int, default=64)
    parser.add_argument("--grid", type=int, default=64, help="Grid resolution (square)")
    parser.add_argument("--duration", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)

    # Navier–Stokes-only
    parser.add_argument("--reynolds", type=float, default=200.0)
    parser.add_argument("--noise-std", type=float, default=0.0)

    # Heat-only
    parser.add_argument("--rho-cp", type=float, default=1.0)
    parser.add_argument("--no-source", action="store_true", help="Disable source channel in heat conduction")

    # SR args
    parser.add_argument("--sr-output-idx", type=int, default=0)
    parser.add_argument("--sr-test-size", type=float, default=0.2)
    parser.add_argument("--sr-random-state", type=int, default=0)

    # PySR model args (mapped into cfg.model_kwargs)
    parser.add_argument("--sr-iterations", type=int, default=200)
    parser.add_argument("--sr-populations", type=int, default=20)
    parser.add_argument("--sr-maxsize", type=int, default=16)
    parser.add_argument("--sr-verbosity", type=int, default=1)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    grid_shape = (args.grid, args.grid)

    # Build task kwargs (these are forwarded into make_*_sequence)
    task_kwargs: dict = {
        "timesteps": args.timesteps,
        "grid_shape": grid_shape,
        "duration": args.duration,
        "seed": args.seed,
    }

    if args.task == "navier":
        task_kwargs.update(
            {
                "reynolds": args.reynolds,
                "noise_std": args.noise_std,
            }
        )
    elif args.task == "heat":
        task_kwargs.update(
            {
                "rho_cp": args.rho_cp,
                "include_source_channel": (not args.no_source),
            }
        )
    elif args.task == "electricity":
        task_kwargs.update(
            {
                "rho_cp": args.rho_cp,
                "include_source_channel": (not args.no_source),
            }
        )


    sr_cfg = SymbolicRegressionConfig(
        output_idx=args.sr_output_idx,
        test_size=args.sr_test_size,
        random_state=args.sr_random_state,
        model_kwargs={
            "niterations": args.sr_iterations,
            "populations": args.sr_populations,
            "maxsize": args.sr_maxsize,
            "verbosity": args.sr_verbosity,
        },
    )

    pipe_cfg = PipelineConfig(
        data=DataGenerationConfig(
            grid_shape=grid_shape,
            task_kwargs=task_kwargs,
        ),
        sr=sr_cfg,
    )

    result = run_pipeline(args.task, pipe_cfg)

    print("\n=== Task ===")
    print(result.task)

    print("\n=== Force-field metadata ===")
    seq_meta = dict(result.force_field.metadata.get("sequence_metadata", {}))
    seq_meta.pop("regression_feature_names", None)  # avoid printing huge feature lists
    pprint(seq_meta)

    print("\n=== SR summary ===")
    if "error" in result.sr_summary:
        pprint(result.sr_summary)
        return

    print(f"test_mse = {result.sr_summary['test_mse']}")
    print("\nBest equation:")
    pprint(result.sr_summary["best_equation"])


if __name__ == "__main__":
    main()
