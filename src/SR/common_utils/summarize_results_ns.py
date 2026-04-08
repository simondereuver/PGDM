from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


NUMERIC_COLS = [
    "seq_index",
    "seed",
    "remove_every",
    "n_removed_frames",
    "n_kept_frames",
    "n_gt_timesteps",
    "n_pred_timesteps",
    "total_timesteps_for_variant",
    "matched_budget",
    "candidate_points",
    "selected_points",
    "fill_mse_u_missing",
    "fill_mse_v_missing",
    "fill_mse_p_missing",
    "fill_mse_all_missing",
    "seq_mse_u_all",
    "seq_mse_v_all",
    "seq_mse_p_all",
    "seq_mse_all",
    "mse",
    "mae",
    "y_rms",
    "n_expected_terms_present",
    "corr_x0_x1",
    "corr_x0_x2",
    "corr_x0_x3",
    "corr_x1_x2",
    "corr_x1_x3",
    "corr_x2_x3",
    "corr_x0_y",
    "corr_x1_y",
    "corr_x2_y",
    "corr_x3_y",
]

BOOL_COLS = [
    "uses_x0",
    "uses_x1",
    "uses_x2",
    "uses_x3",
    "all_expected_terms_present",
]


def parse_int_list(text: str | None) -> list[int]:
    if text is None or str(text).strip() == "":
        return []
    out: list[int] = []
    for item in str(text).split(","):
        s = item.strip()
        if s == "":
            continue
        out.append(int(s))
    return out



def read_results(csv_path: str) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Results CSV not found: {csv_path}")

    df = pd.read_csv(path)
    for c in NUMERIC_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in BOOL_COLS:
        if c in df.columns:
            df[c] = df[c].astype("boolean")
    return df



def apply_filters(
    df: pd.DataFrame,
    *,
    split: str | None,
    equation: str | None,
    seq_indices: list[int],
    seeds: list[int],
    remove_every_list: list[int],
) -> pd.DataFrame:
    out = df.copy()
    if split:
        out = out[out["split"] == split]
    if equation:
        out = out[out["equation_target"] == equation]
    if seq_indices:
        out = out[out["seq_index"].isin(seq_indices)]
    if seeds:
        out = out[out["seed"].isin(seeds)]
    if remove_every_list:
        out = out[out["remove_every"].isin(remove_every_list)]
    return out



def print_header(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)



def print_df(df: pd.DataFrame, max_rows: int = 50) -> None:
    if df.empty:
        print("<empty>")
        return
    with pd.option_context(
        "display.max_rows", max_rows,
        "display.max_columns", None,
        "display.width", 220,
        "display.max_colwidth", 140,
    ):
        print(df.to_string(index=False))



def overview(df: pd.DataFrame) -> None:
    print_header("Overview")
    print(f"Rows                     : {len(df)}")
    if "status" in df.columns:
        print(f"Statuses                 : {df['status'].value_counts(dropna=False).to_dict()}")
    if "seq_index" in df.columns:
        print(f"Sequence indices         : {sorted(df['seq_index'].dropna().unique().tolist())}")
    if "seed" in df.columns:
        print(f"Seeds                    : {sorted(df['seed'].dropna().unique().tolist())}")
    if "remove_every" in df.columns:
        print(f"remove_every values      : {sorted(df['remove_every'].dropna().unique().tolist())}")
    if "variant" in df.columns:
        print(f"Variants                 : {sorted(df['variant'].dropna().unique().tolist())}")
    if "selected_points" in df.columns and df["selected_points"].notna().any():
        print(
            f"Selected points min/max  : {int(df['selected_points'].min())} / {int(df['selected_points'].max())}"
        )



def aggregate_summary(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"] == "ok"].copy()
    if ok.empty:
        return ok

    grouped = (
        ok.groupby(["remove_every", "variant"], as_index=False)
        .agg(
            n_runs=("mse", "size"),
            mse_mean=("mse", "mean"),
            mse_std=("mse", "std"),
            mae_mean=("mae", "mean"),
            y_rms_mean=("y_rms", "mean"),
            selected_points_mean=("selected_points", "mean"),
            fill_mse_all_missing_mean=("fill_mse_all_missing", "mean"),
            n_terms_mean=("n_expected_terms_present", "mean"),
            all_terms_rate=("all_expected_terms_present", "mean"),
        )
        .sort_values(["remove_every", "variant"])
    )
    return grouped



def improvement_vs_gt(df: pd.DataFrame) -> pd.DataFrame:
    ok = df[df["status"] == "ok"].copy()
    if ok.empty:
        return ok

    keys = ["seq_index", "seed", "remove_every"]
    wide = ok.pivot_table(
        index=keys,
        columns="variant",
        values=["mse", "mae", "n_expected_terms_present", "equation_best"],
        aggfunc="first",
    )
    if wide.empty:
        return pd.DataFrame()

    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()

    if "mse_gt_sparse" in wide.columns:
        if "mse_dm_fill" in wide.columns:
            wide["dm_vs_gt_mse_delta"] = wide["mse_dm_fill"] - wide["mse_gt_sparse"]
            wide["dm_vs_gt_mse_ratio"] = wide["mse_dm_fill"] / wide["mse_gt_sparse"]
        if "mse_physdm_fill" in wide.columns:
            wide["phys_vs_gt_mse_delta"] = wide["mse_physdm_fill"] - wide["mse_gt_sparse"]
            wide["phys_vs_gt_mse_ratio"] = wide["mse_physdm_fill"] / wide["mse_gt_sparse"]
    if "mse_dm_fill" in wide.columns and "mse_physdm_fill" in wide.columns:
        wide["phys_vs_dm_mse_delta"] = wide["mse_physdm_fill"] - wide["mse_dm_fill"]
        wide["phys_vs_dm_mse_ratio"] = wide["mse_physdm_fill"] / wide["mse_dm_fill"]

    return wide.sort_values(keys)



def aggregated_improvement_table(df: pd.DataFrame) -> pd.DataFrame:
    wide = improvement_vs_gt(df)
    if wide.empty:
        return wide
    agg_cols = [c for c in wide.columns if c.endswith("_delta") or c.endswith("_ratio")]
    if not agg_cols:
        return pd.DataFrame()
    out = wide.groupby("remove_every", as_index=False)[agg_cols].mean().sort_values("remove_every")
    return out



def print_best_equation_table(df: pd.DataFrame) -> None:
    ok = df[df["status"] == "ok"].copy()
    if ok.empty:
        return
    cols = [
        "seq_index",
        "seed",
        "remove_every",
        "variant",
        "selected_points",
        "mse",
        "n_expected_terms_present",
        "equation_best",
    ]
    cols = [c for c in cols if c in ok.columns]
    print_header("Best equation per run")
    print_df(ok[cols].sort_values(["seq_index", "seed", "remove_every", "variant"]), max_rows=500)



def print_grouped_equation_table(df: pd.DataFrame) -> None:
    ok = df[df["status"] == "ok"].copy()
    if ok.empty:
        return
    print_header("Equation frequencies by remove_every and variant")
    grp = (
        ok.groupby(["remove_every", "variant", "equation_best"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values(["remove_every", "variant", "count"], ascending=[True, True, False])
    )
    print_df(grp, max_rows=500)



def print_all_equations_file(equations_csv: str) -> None:
    path = Path(equations_csv)
    if not path.exists():
        print_header("All PySR equations")
        print("No equations CSV found.")
        return

    eq = pd.read_csv(path)
    print_header("All PySR equations (raw file preview)")
    preview_cols = [
        c for c in [
            "seq_index",
            "seed",
            "remove_every",
            "variant",
            "equation_rank",
            "complexity",
            "loss",
            "score",
            "equation",
            "sympy_format",
        ] if c in eq.columns
    ]
    print_df(eq[preview_cols].head(200), max_rows=200)



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize NS frame-removal/fill symbolic-regression experiment results."
    )
    parser.add_argument(
        "--csv",
        type=str,
        required=True,
        help="Main results CSV from run_ns_frame_removal_fill_sr_experiment.py",
    )
    parser.add_argument(
        "--equations-csv",
        type=str,
        default="",
        help="Optional CSV containing all PySR equations per run.",
    )
    parser.add_argument("--split", type=str, default="")
    parser.add_argument("--equation", type=str, default="")
    parser.add_argument("--seq-indices", type=str, default="")
    parser.add_argument("--seeds", type=str, default="")
    parser.add_argument("--remove-every-list", type=str, default="")
    args = parser.parse_args()

    df = read_results(args.csv)
    df = apply_filters(
        df,
        split=args.split or None,
        equation=args.equation or None,
        seq_indices=parse_int_list(args.seq_indices),
        seeds=parse_int_list(args.seeds),
        remove_every_list=parse_int_list(args.remove_every_list),
    )

    overview(df)

    print_header("Aggregate summary by remove_every and variant")
    print_df(aggregate_summary(df), max_rows=200)

    print_header("Average improvement table (lower MSE is better)")
    print_df(aggregated_improvement_table(df), max_rows=200)

    print_header("Per-seed comparison against gt_sparse")
    wide = improvement_vs_gt(df)
    keep_cols = [
        c for c in [
            "seq_index",
            "seed",
            "remove_every",
            "mse_gt_sparse",
            "mse_dm_fill",
            "mse_physdm_fill",
            "dm_vs_gt_mse_delta",
            "dm_vs_gt_mse_ratio",
            "phys_vs_gt_mse_delta",
            "phys_vs_gt_mse_ratio",
            "phys_vs_dm_mse_delta",
            "phys_vs_dm_mse_ratio",
            "equation_best_gt_sparse",
            "equation_best_dm_fill",
            "equation_best_physdm_fill",
        ] if c in wide.columns
    ]
    print_df(wide[keep_cols], max_rows=500)

    print_best_equation_table(df)
    print_grouped_equation_table(df)

    if args.equations_csv:
        print_all_equations_file(args.equations_csv)
    else:
        print_header("All PySR equations")
        print(
            "The current main CSV only stores the best equation per run. "
            "Pass --equations-csv to preview the full PySR hall of fame file."
        )


if __name__ == "__main__":
    main()
