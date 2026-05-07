from __future__ import annotations

import argparse
import os

from src.SR.hc_utils.hc_experiment_runner import HeatCommonArgs
from src.SR.DEAP.hc_sparsity_deap import HeatDEAPArgs, run_heat_deap_experiment
from src.SR.GPLearn.hc_sparsity_gplearn import HeatGPLearnArgs, run_heat_gplearn_experiment
from src.SR.PythonSR.hc_sparsity_pysr import HeatPySRArgs, run_heat_pysr_experiment


def _parse_backends(text: str) -> list[str]:
    vals = [s.strip().lower() for s in str(text).split(",") if s.strip()]
    if not vals:
        return ["deap", "gplearn", "pysr"]
    allowed = {"deap", "gplearn", "pysr"}
    bad = sorted(set(vals) - allowed)
    if bad:
        raise ValueError(f"Unknown backends: {bad}. Allowed: {sorted(allowed)}")

    out = []
    seen = set()
    for v in vals:
        if v not in seen:
            out.append(v)
            seen.add(v)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run all heat-conduction SR backends from one place.")

    # shared heat args
    p.add_argument("--backends", type=str, default="deap,gplearn,pysr")
    p.add_argument("--out-dir", type=str, required=True)

    p.add_argument("--dm-ckpt", type=str, required=True)
    p.add_argument("--corrector-ckpt", type=str, required=True)
    p.add_argument("--data-root", type=str, default="data/heat_conduction")
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--num-seq", type=int, default=30)
    p.add_argument("--seq-indices", type=str, default=None)
    p.add_argument("--seeds", type=str, default="0,1,2,3,4")
    p.add_argument("--remove-every-list", type=str, default="")
    p.add_argument("--keep-n-real-list", type=str, default="2,4,8")
    p.add_argument("--budget-mode", type=str, default="independent", choices=["matched", "independent"])
    p.add_argument("--crop-h", type=int, default=64)
    p.add_argument("--crop-w", type=int, default=64)
    p.add_argument("--max-points", type=int, default=132000)
    p.add_argument("--dm-steps", type=int, default=80)
    p.add_argument("--dm-rho", type=float, default=7.0)
    p.add_argument("--synth-seed-base", type=int, default=10000)
    p.add_argument("--save-every", type=int, default=1)

    # DEAP
    p.add_argument("--deap-population-size", type=int, default=1200)
    p.add_argument("--deap-generations", type=int, default=30)
    p.add_argument("--deap-tournament-size", type=int, default=5)
    p.add_argument("--deap-height-limit", type=int, default=8)
    p.add_argument("--deap-complexity-penalty", type=float, default=1e-6)

    # gplearn
    p.add_argument("--gplearn-population-size", type=int, default=3000)
    p.add_argument("--gplearn-generations", type=int, default=30)

    # PySR
    p.add_argument("--pysr-niterations", type=int, default=100)
    p.add_argument("--pysr-population-size", type=int, default=50)
    p.add_argument("--pysr-parsimony", type=float, default=0.0)
    p.add_argument("--pysr-maxsize", type=int, default=30)
    p.add_argument(
        "--pysr-model-selection",
        type=str,
        default="best",
        choices=["best"],
        help="PySR model-selection policy for the final equation",
    )

    return p


def _make_common_args(args: argparse.Namespace, *, csv_out: str, equations_csv_out: str) -> HeatCommonArgs:
    return HeatCommonArgs(
        dm_ckpt=str(args.dm_ckpt),
        corrector_ckpt=str(args.corrector_ckpt),
        data_root=str(args.data_root),
        split=str(args.split),
        num_seq=int(args.num_seq),
        seq_indices=args.seq_indices,
        seeds=str(args.seeds),
        remove_every_list=str(args.remove_every_list),
        keep_n_real_list=str(args.keep_n_real_list),
        budget_mode=str(args.budget_mode),
        crop_h=int(args.crop_h),
        crop_w=int(args.crop_w),
        max_points=int(args.max_points),
        dm_steps=int(args.dm_steps),
        dm_rho=float(args.dm_rho),
        synth_seed_base=int(args.synth_seed_base),
        save_every=int(args.save_every),
        csv_out=str(csv_out),
        equations_csv_out=str(equations_csv_out),
    )


def main() -> None:
    args = build_parser().parse_args()
    backends = _parse_backends(args.backends)

    os.makedirs(args.out_dir, exist_ok=True)

    summaries: list[dict] = []

    if "deap" in backends:
        csv_out = os.path.join(args.out_dir, f"hc_deap_{args.split}.csv")
        eq_out = os.path.join(args.out_dir, f"hc_deap_{args.split}_equations.csv")
        common_args = _make_common_args(args, csv_out=csv_out, equations_csv_out=eq_out)
        backend_args = HeatDEAPArgs(
            population_size=int(args.deap_population_size),
            generations=int(args.deap_generations),
            tournament_size=int(args.deap_tournament_size),
            height_limit=int(args.deap_height_limit),
            complexity_penalty=float(args.deap_complexity_penalty),
        )
        summaries.append(run_heat_deap_experiment(common_args=common_args, backend_args=backend_args))

    if "gplearn" in backends:
        csv_out = os.path.join(args.out_dir, f"hc_gplearn_{args.split}.csv")
        eq_out = os.path.join(args.out_dir, f"hc_gplearn_{args.split}_equations.csv")
        common_args = _make_common_args(args, csv_out=csv_out, equations_csv_out=eq_out)
        backend_args = HeatGPLearnArgs(
            population_size=int(args.gplearn_population_size),
            generations=int(args.gplearn_generations),
        )
        summaries.append(run_heat_gplearn_experiment(common_args=common_args, backend_args=backend_args))

    if "pysr" in backends:
        csv_out = os.path.join(args.out_dir, f"hc_pysr_{args.split}.csv")
        eq_out = os.path.join(args.out_dir, f"hc_pysr_{args.split}_equations.csv")
        common_args = _make_common_args(args, csv_out=csv_out, equations_csv_out=eq_out)
        backend_args = HeatPySRArgs(
            niterations=int(args.pysr_niterations),
            population_size=int(args.pysr_population_size),
            parsimony=float(args.pysr_parsimony),
            maxsize=int(args.pysr_maxsize),
            model_selection=str(args.pysr_model_selection),
        )
        summaries.append(run_heat_pysr_experiment(common_args=common_args, backend_args=backend_args))

    print("\n=== Heat orchestrator summary ===")
    for s in summaries:
        print(
            f"{s['backend']}: n_total={s['n_total']} n_ok={s['n_ok']} "
            f"n_failed={s['n_failed']} csv={s['results_csv']}"
        )


if __name__ == "__main__":
    main()