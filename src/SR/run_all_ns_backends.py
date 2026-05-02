from __future__ import annotations

import argparse
import os

from src.SR.ns_utils.ns_experiment_runner import NSCommonArgs
from src.SR.DEAP.ns_sparsity_deap import DEAPArgs, run_ns_deap_experiment
from src.SR.GPLearn.ns_sparsity_gplearn import GPLearnArgs, run_ns_gplearn_experiment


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
    p = argparse.ArgumentParser(description="Run all NS SR backends from one place.")

    # shared NS args
    p.add_argument("--backends", type=str, default="deap,gplearn,pysr")
    p.add_argument("--out-dir", type=str, required=True)

    p.add_argument("--viscous-feature-mode", type=str, default="nu_scaled", choices=["raw", "nu_scaled"])
    p.add_argument("--dm-ckpt", type=str, required=True)
    p.add_argument("--corrector-ckpt", type=str, required=True)
    p.add_argument("--data-root", type=str, default="data/ns2d")
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--equation", type=str, choices=["u", "v"], default="v")
    p.add_argument("--num-seq", type=int, default=8)
    p.add_argument("--seq-indices", type=str, default=None)
    p.add_argument("--seeds", type=str, default="0,1,2")
    p.add_argument("--remove-every-list", type=str, default="")
    p.add_argument("--keep-n-real-list", type=str, default="")
    p.add_argument(
        "--keep-n-real-policy",
        type=str,
        default="interior_uniform",
        choices=["interior_uniform", "full_range_uniform"],
    )
    p.add_argument("--budget-mode", type=str, default="matched", choices=["matched", "independent"])
    p.add_argument("--crop-h", type=int, default=64)
    p.add_argument("--crop-w", type=int, default=64)
    p.add_argument("--boundary-margin", type=int, default=4)
    p.add_argument("--obstacle-margin", type=int, default=4)
    p.add_argument("--generation-chunk-size", type=int, default=16)
    p.add_argument("--use-multiprocessing", action="store_true")
    p.add_argument("--dm-steps", type=int, default=80)
    p.add_argument("--dm-rho", type=float, default=7.0)
    p.add_argument("--synth-seed-base", type=int, default=10000)
    p.add_argument("--max-points", type=int, default=25000)

    # DEAP
    p.add_argument("--deap-niterations", type=int, default=100)
    p.add_argument("--deap-population-size", type=int, default=500)
    p.add_argument("--deap-tournament-size", type=int, default=5)
    p.add_argument("--deap-const-min", type=float, default=-1.0)
    p.add_argument("--deap-const-max", type=float, default=1.0)
    p.add_argument("--deap-init-depth-min", type=int, default=1)
    p.add_argument("--deap-init-depth-max", type=int, default=3)
    p.add_argument("--deap-max-tree-height", type=int, default=17)
    p.add_argument("--deap-cxpb", type=float, default=0.7)
    p.add_argument("--deap-mutpb", type=float, default=0.2)
    p.add_argument("--deap-complexity-penalty", type=float, default=0.0)
    p.add_argument("--deap-function-set", type=str, default="add,sub,mul,div,neg")
    p.add_argument("--deap-disable-ephemeral-constants", action="store_true")

    # gplearn
    p.add_argument("--gplearn-niterations", type=int, default=100)
    p.add_argument("--gplearn-population-size", type=int, default=500)
    p.add_argument("--gplearn-tournament-size", type=int, default=20)
    p.add_argument("--gplearn-parsimony-coefficient", type=float, default=0.001)
    p.add_argument("--gplearn-const-min", type=float, default=-1.0)
    p.add_argument("--gplearn-const-max", type=float, default=1.0)
    p.add_argument("--gplearn-init-depth-min", type=int, default=2)
    p.add_argument("--gplearn-init-depth-max", type=int, default=6)
    p.add_argument("--gplearn-gp-n-jobs", type=int, default=1)
    p.add_argument("--gplearn-gp-verbose", type=int, default=0)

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


def _make_common_args(args, *, csv_out: str, equations_csv_out: str) -> NSCommonArgs:
    return NSCommonArgs(
        dm_ckpt=str(args.dm_ckpt),
        corrector_ckpt=str(args.corrector_ckpt),
        data_root=str(args.data_root),
        split=str(args.split),
        equation=str(args.equation),
        num_seq=int(args.num_seq),
        seq_indices=args.seq_indices,
        seeds=str(args.seeds),
        remove_every_list=str(args.remove_every_list),
        keep_n_real_list=str(args.keep_n_real_list),
        keep_n_real_policy=str(args.keep_n_real_policy),
        budget_mode=str(args.budget_mode),
        crop_h=int(args.crop_h),
        crop_w=int(args.crop_w),
        boundary_margin=int(args.boundary_margin),
        obstacle_margin=int(args.obstacle_margin),
        generation_chunk_size=int(args.generation_chunk_size),
        use_multiprocessing=bool(args.use_multiprocessing),
        dm_steps=int(args.dm_steps),
        dm_rho=float(args.dm_rho),
        synth_seed_base=int(args.synth_seed_base),
        max_points=int(args.max_points),
        viscous_feature_mode=str(args.viscous_feature_mode),
        csv_out=str(csv_out),
        equations_csv_out=str(equations_csv_out),
    )


def main() -> None:
    args = build_parser().parse_args()
    backends = _parse_backends(args.backends)

    os.makedirs(args.out_dir, exist_ok=True)

    summaries: list[dict] = []

    if "deap" in backends:
        csv_out = os.path.join(args.out_dir, f"ns_deap_{args.equation}_{args.split}.csv")
        eq_out = os.path.join(args.out_dir, f"ns_deap_{args.equation}_{args.split}_equations.csv")
        common_args = _make_common_args(args, csv_out=csv_out, equations_csv_out=eq_out)
        backend_args = DEAPArgs(
            niterations=int(args.deap_niterations),
            population_size=int(args.deap_population_size),
            tournament_size=int(args.deap_tournament_size),
            const_min=float(args.deap_const_min),
            const_max=float(args.deap_const_max),
            init_depth_min=int(args.deap_init_depth_min),
            init_depth_max=int(args.deap_init_depth_max),
            max_tree_height=int(args.deap_max_tree_height),
            cxpb=float(args.deap_cxpb),
            mutpb=float(args.deap_mutpb),
            complexity_penalty=float(args.deap_complexity_penalty),
            function_set=str(args.deap_function_set),
            use_ephemeral_constants=not bool(args.deap_disable_ephemeral_constants),
        )
        summaries.append(run_ns_deap_experiment(common_args=common_args, backend_args=backend_args))

    if "gplearn" in backends:
        csv_out = os.path.join(args.out_dir, f"ns_gplearn_{args.equation}_{args.split}.csv")
        eq_out = os.path.join(args.out_dir, f"ns_gplearn_{args.equation}_{args.split}_equations.csv")
        common_args = _make_common_args(args, csv_out=csv_out, equations_csv_out=eq_out)
        backend_args = GPLearnArgs(
            niterations=int(args.gplearn_niterations),
            population_size=int(args.gplearn_population_size),
            tournament_size=int(args.gplearn_tournament_size),
            parsimony_coefficient=float(args.gplearn_parsimony_coefficient),
            const_min=float(args.gplearn_const_min),
            const_max=float(args.gplearn_const_max),
            init_depth_min=int(args.gplearn_init_depth_min),
            init_depth_max=int(args.gplearn_init_depth_max),
            gp_n_jobs=int(args.gplearn_gp_n_jobs),
            gp_verbose=int(args.gplearn_gp_verbose),
        )
        summaries.append(run_ns_gplearn_experiment(common_args=common_args, backend_args=backend_args))

    if "pysr" in backends:
        from src.SR.PythonSR.ns_sparsity_pysr import PySRArgs, run_ns_pysr_experiment

        csv_out = os.path.join(args.out_dir, f"ns_pysr_{args.equation}_{args.split}.csv")
        eq_out = os.path.join(args.out_dir, f"ns_pysr_{args.equation}_{args.split}_equations.csv")
        common_args = _make_common_args(args, csv_out=csv_out, equations_csv_out=eq_out)
        backend_args = PySRArgs(
            niterations=int(args.pysr_niterations),
            population_size=int(args.pysr_population_size),
            parsimony=float(args.pysr_parsimony),
            maxsize=int(args.pysr_maxsize),
            model_selection=str(args.pysr_model_selection),
        )
        summaries.append(run_ns_pysr_experiment(common_args=common_args, backend_args=backend_args))

    print("\n=== NS orchestrator summary ===")
    for s in summaries:
        print(
            f"{s['backend']}: n_total={s['n_total']} n_ok={s['n_ok']} "
            f"n_failed={s['n_failed']} csv={s['results_csv']}"
        )


if __name__ == "__main__":
    main()