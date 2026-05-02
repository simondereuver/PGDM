from __future__ import annotations

import argparse
import os

from src_gravity.SR.gravity_utils.gravity_experiment_runner import GravityCommonArgs, build_gravity_shared_context
from src_gravity.SR.DEAP.gravity_sparsity_deap import DEAPArgs, run_gravity_deap_experiment
from src_gravity.SR.GPLearn.gravity_sparsity_gplearn import GPLearnArgs, run_gravity_gplearn_experiment
from src_gravity.SR.PythonSR.gravity_sparsity_pysr import PySRArgs, run_gravity_pysr_experiment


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
    p = argparse.ArgumentParser(description="Run all gravity-potential SR backends from one place.")
    p.add_argument("--backends", type=str, default="deap,gplearn,pysr")
    p.add_argument("--out-dir", type=str, required=True)

    p.add_argument("--dm-ckpt", type=str, required=True)
    p.add_argument("--corrector-ckpt", type=str, required=True)
    p.add_argument("--data-root", type=str, default="data/gravity_newton")
    p.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    p.add_argument("--num-seq", type=int, default=30)
    p.add_argument("--seq-indices", type=str, default=None)
    p.add_argument("--seeds", type=str, default="0,1,2,3,4")
    p.add_argument("--remove-every-list", type=str, default="")
    p.add_argument("--keep-n-real-list", type=str, default="2,4,8,16")
    p.add_argument("--budget-mode", type=str, default="independent", choices=["matched", "common", "independent"])
    p.add_argument("--crop-h", type=int, default=64)
    p.add_argument("--crop-w", type=int, default=64)
    p.add_argument("--max-points", type=int, default=132000)
    p.add_argument("--dm-steps", type=int, default=80)
    p.add_argument("--dm-rho", type=float, default=7.0)
    p.add_argument("--synth-seed-base", type=int, default=10000)
    p.add_argument("--generation-chunk-size", type=int, default=32)
    p.add_argument("--source-mask-radius-factor", type=float, default=0.0)
    p.add_argument("--source-mask-radius-pix", type=float, default=0.0)
    p.add_argument("--data-workers", type=int, default=1)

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
    p.add_argument("--deap-function-set", type=str, default="add,sub,mul,sqrt,square")
    p.add_argument("--deap-workers", type=int, default=1)
    p.add_argument("--deap-disable-ephemeral-constants", action="store_true")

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

    p.add_argument("--pysr-niterations", type=int, default=100)
    p.add_argument("--pysr-population-size", type=int, default=50)
    p.add_argument("--pysr-parsimony", type=float, default=0.0)
    p.add_argument("--pysr-maxsize", type=int, default=30)
    p.add_argument("--pysr-model-selection", type=str, default="best", choices=["best"])
    p.add_argument("--pysr-procs", type=int, default=1)
    p.add_argument("--pysr-parallelism", type=str, default="serial", choices=["serial", "multiprocessing", "multithreading"])
    return p


def _make_common_args(args: argparse.Namespace, *, csv_out: str, equations_csv_out: str) -> GravityCommonArgs:
    return GravityCommonArgs(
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
        generation_chunk_size=int(args.generation_chunk_size),
        source_mask_radius_factor=float(args.source_mask_radius_factor),
        source_mask_radius_pix=float(args.source_mask_radius_pix),
        data_workers=int(args.data_workers),
        csv_out=str(csv_out),
        equations_csv_out=str(equations_csv_out),
    )


def main() -> None:
    args = build_parser().parse_args()
    backends = _parse_backends(args.backends)
    os.makedirs(args.out_dir, exist_ok=True)
    summaries: list[dict] = []

    shared_common_args = _make_common_args(
        args,
        csv_out=os.path.join(args.out_dir, "_shared_unused.csv"),
        equations_csv_out=os.path.join(args.out_dir, "_shared_unused_equations.csv"),
    )
    shared_context = build_gravity_shared_context(shared_common_args)

    if "deap" in backends:
        csv_out = os.path.join(args.out_dir, f"gravity_deap_{args.split}.csv")
        eq_out = os.path.join(args.out_dir, f"gravity_deap_{args.split}_equations.csv")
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
            workers=int(args.deap_workers),
        )
        summaries.append(run_gravity_deap_experiment(common_args=common_args, backend_args=backend_args, shared_context=shared_context))

    if "gplearn" in backends:
        csv_out = os.path.join(args.out_dir, f"gravity_gplearn_{args.split}.csv")
        eq_out = os.path.join(args.out_dir, f"gravity_gplearn_{args.split}_equations.csv")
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
        summaries.append(run_gravity_gplearn_experiment(common_args=common_args, backend_args=backend_args, shared_context=shared_context))

    if "pysr" in backends:
        csv_out = os.path.join(args.out_dir, f"gravity_pysr_{args.split}.csv")
        eq_out = os.path.join(args.out_dir, f"gravity_pysr_{args.split}_equations.csv")
        common_args = _make_common_args(args, csv_out=csv_out, equations_csv_out=eq_out)
        backend_args = PySRArgs(
            niterations=int(args.pysr_niterations),
            population_size=int(args.pysr_population_size),
            parsimony=float(args.pysr_parsimony),
            maxsize=int(args.pysr_maxsize),
            model_selection=str(args.pysr_model_selection),
            procs=int(args.pysr_procs),
            parallelism=str(args.pysr_parallelism),
        )
        summaries.append(run_gravity_pysr_experiment(common_args=common_args, backend_args=backend_args, shared_context=shared_context))

    print("\n=== Gravity orchestrator summary ===")
    for s in summaries:
        print(
            f"{s['backend']}: n_total={s['n_total']} n_ok={s['n_ok']} "
            f"n_failed={s['n_failed']} csv={s['results_csv']}"
        )


if __name__ == "__main__":
    main()
