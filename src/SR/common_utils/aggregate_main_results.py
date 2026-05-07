from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

try:
    from .recovery_utils import evaluate_heat_exact_recovery
<<<<<<< HEAD
except Exception:  # pragma: no cover - optional recovery diagnostics dependency path
    evaluate_heat_exact_recovery = None
=======
except Exception:
    try:
        from src.SR.common_utils.recovery_utils import evaluate_heat_exact_recovery
    except Exception:
        evaluate_heat_exact_recovery = None
>>>>>>> origin


HEAT_METRICS = [
    "q_mse",
    "q_mae",
    "q_r2",
    "q_r2_clipped",
    "joint_exact_recovery",
]

NS_METRICS = [
    "mse",
    "mae",
    "r2",
    "r2_clipped",
    "n_expected_terms_present",
    "all_expected_terms_present",
<<<<<<< HEAD
]

=======
    "is_affine_in_true_library",
    "exact_support_recovery",
    "exact_equation_recovery",
    "recovered_coef_x0",
    "recovered_coef_x1",
    "recovered_coef_x2",
    "recovered_coef_x3",
    "recovered_bias",
    "coef_x0_abs_error",
    "coef_x1_abs_error",
    "coef_x2_abs_error",
    "coef_x3_abs_error",
    "coef_x3_rel_error",
    "coef_l1_error",
    "coef_l2_error",
    "bias_abs_error",
    "n_extra_terms",
    "true_x3_coeff",
    "effective_x3_coeff",
    "effective_x3_coeff_abs_error",
    "effective_x3_coeff_rel_error",
    "x3_coeff_abs_error",
    "x3_coeff_rel_error",
    "true_form_fit_mse",
    "true_form_fit_mae",
]

NS_COEFF_METRICS = {
    "recovered_coef_x0",
    "recovered_coef_x1",
    "recovered_coef_x2",
    "recovered_coef_x3",
    "recovered_bias",
    "coef_x0_abs_error",
    "coef_x1_abs_error",
    "coef_x2_abs_error",
    "coef_x3_abs_error",
    "coef_x3_rel_error",
    "coef_l1_error",
    "coef_l2_error",
    "bias_abs_error",
    "n_extra_terms",
    "true_x3_coeff",
    "effective_x3_coeff",
    "effective_x3_coeff_abs_error",
    "effective_x3_coeff_rel_error",
    "x3_coeff_abs_error",
    "x3_coeff_rel_error",
    "true_form_fit_mse",
    "true_form_fit_mae",
}

>>>>>>> origin
DEFAULT_GROUP_COLS = [
    "track",
    "dataset",
    "split",
    "equation_target",
    "backend",
    "keep_n_real",
    "variant",
]

DEFAULT_VARIANTS = ["gt_sparse", "dm_fill", "physdm_fill"]
DEFAULT_KEEP_N_REAL = [2, 4, 8]
DEFAULT_COMPARISONS = [
    ("physdm_fill", "gt_sparse"),
    ("physdm_fill", "dm_fill"),
    ("dm_fill", "gt_sparse"),
]


def _parse_csv_list(text: str | None) -> list[str]:
    if text is None or str(text).strip() == "":
        return []
    return [x.strip() for x in str(text).split(",") if x.strip()]


def _to_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def _normalize_columns(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    out = df.copy()

    if "source_seq_index" not in out.columns and "seq_index" in out.columns:
        out["source_seq_index"] = out["seq_index"]

    if "dataset" not in out.columns:
        if "track" in out.columns:
            out["dataset"] = out["track"]
        else:
            out["dataset"] = "unknown"

    if "track" not in out.columns:
        out["track"] = "unknown"

    if "equation_target" not in out.columns:
        out["equation_target"] = ""

<<<<<<< HEAD
=======
    if "keep_n_real_policy" not in out.columns:
        out["keep_n_real_policy"] = "interior_uniform"

>>>>>>> origin
    if "split" not in out.columns:
        out["split"] = ""

    if "backend" not in out.columns and "sr_algorithm" in out.columns:
        out["backend"] = out["sr_algorithm"]

    out["source_csv"] = source_name

    numeric_cols = {
        "source_seq_index",
        "seed",
        "keep_n_real",
        "q_mse",
        "q_mae",
        "q_r2",
        "q_r2_clipped",
        "joint_exact_recovery",
        "mse",
        "mae",
        "r2",
        "r2_clipped",
        "n_expected_terms_present",
        "all_expected_terms_present",
<<<<<<< HEAD
    }
    out = _to_numeric(out, [c for c in numeric_cols if c in out.columns])

=======
        "is_affine_in_true_library",
        "exact_support_recovery",
        "exact_equation_recovery",
        "recovered_coef_x0",
        "recovered_coef_x1",
        "recovered_coef_x2",
        "recovered_coef_x3",
        "recovered_bias",
        "coef_x0_abs_error",
        "coef_x1_abs_error",
        "coef_x2_abs_error",
        "coef_x3_abs_error",
        "coef_x3_rel_error",
        "coef_l1_error",
        "coef_l2_error",
        "bias_abs_error",
        "n_extra_terms",
        "true_x3_coeff",
        "effective_x3_coeff",
        "effective_x3_coeff_abs_error",
        "effective_x3_coeff_rel_error",
        "x3_coeff_abs_error",
        "x3_coeff_rel_error",
        "true_form_fit_mse",
        "true_form_fit_mae",
    }
    out = _to_numeric(out, [c for c in numeric_cols if c in out.columns])
    # Repair heat metrics if q_mse/q_mae/q_r2 columns are corrupted or unreliable.
    if str(out["track"].iloc[0]).strip() == "heat_conduction":
        for c in ["qx_mse", "qy_mse", "qx_mae", "qy_mae", "qx_r2", "qy_r2", "qx_r2_clipped", "qy_r2_clipped"]:
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors="coerce")

        if {"qx_mse", "qy_mse"}.issubset(out.columns):
            out["q_mse"] = 0.5 * (out["qx_mse"] + out["qy_mse"])

        if {"qx_mae", "qy_mae"}.issubset(out.columns):
            out["q_mae"] = 0.5 * (out["qx_mae"] + out["qy_mae"])

        if {"qx_r2", "qy_r2"}.issubset(out.columns):
            out["q_r2"] = 0.5 * (out["qx_r2"] + out["qy_r2"])

        if {"qx_r2_clipped", "qy_r2_clipped"}.issubset(out.columns):
            out["q_r2_clipped"] = 0.5 * (out["qx_r2_clipped"] + out["qy_r2_clipped"])
            
>>>>>>> origin
    if (
        evaluate_heat_exact_recovery is not None
        and {"equation_qx_final", "equation_qy_final"}.issubset(out.columns)
        and {"qx_exact_recovery", "qy_exact_recovery", "joint_exact_recovery"}.issubset(out.columns)
    ):
        for idx, row in out.iterrows():
            if str(row.get("track", "")).strip() != "heat_conduction":
                continue

            qx_expr = str(row.get("equation_qx_final", "")).strip()
            qy_expr = str(row.get("equation_qy_final", "")).strip()
            if not qx_expr or not qy_expr:
                continue

            try:
                qx_rec = evaluate_heat_exact_recovery(qx_expr, component="qx")
                qy_rec = evaluate_heat_exact_recovery(qy_expr, component="qy")
            except Exception:
                continue

            out.at[idx, "qx_exact_recovery"] = bool(qx_rec.get("exact_recovery", False))
            out.at[idx, "qy_exact_recovery"] = bool(qy_rec.get("exact_recovery", False))
            out.at[idx, "joint_exact_recovery"] = bool(
                out.at[idx, "qx_exact_recovery"] and out.at[idx, "qy_exact_recovery"]
            )

    return out


def collect_input_paths(paths: list[str], globs: list[str]) -> list[Path]:
    out: list[Path] = []

    for p in paths:
        path = Path(p)
        if not path.exists():
            raise FileNotFoundError(f"Input CSV does not exist: {path}")
        if path.is_dir():
            raise IsADirectoryError(f"Expected CSV file but got directory: {path}")
        out.append(path)

    for pattern in globs:
        for p in Path().glob(pattern):
            if p.is_file() and p.suffix.lower() == ".csv":
                out.append(p)

    unique_sorted = sorted({p.resolve() for p in out})
    if not unique_sorted:
        raise FileNotFoundError("No input CSVs matched. Provide --main-csv and/or --main-csv-glob.")
    return unique_sorted


def load_main_csvs(input_paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for p in input_paths:
        df = pd.read_csv(p)
        frames.append(_normalize_columns(df, source_name=str(p)))
    return pd.concat(frames, axis=0, ignore_index=True)


def apply_protocol_filters(
    df: pd.DataFrame,
    *,
    budget_mode: str | None,
    keep_n_real_values: list[int],
    variants: list[str],
    status_ok_only: bool,
) -> pd.DataFrame:
    out = df.copy()

    if status_ok_only and "status" in out.columns:
        out = out[out["status"] == "ok"]

    if budget_mode is not None and "budget_mode" in out.columns:
        out = out[out["budget_mode"] == budget_mode]

    if "keep_n_real" in out.columns and keep_n_real_values:
        out = out[out["keep_n_real"].isin(keep_n_real_values)]

    if "variant" in out.columns and variants:
        out = out[out["variant"].isin(variants)]

    return out


def bootstrap_ci(
    values: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    *,
    n_boot: int,
    rng: np.random.Generator,
    alpha: float = 0.05,
) -> tuple[float, float]:
    if values.size == 0:
        return (float("nan"), float("nan"))
    if values.size == 1:
        val = float(stat_fn(values))
        return (val, val)

    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    boot_stats = np.array([stat_fn(values[i]) for i in idx], dtype=np.float64)
    lo = float(np.quantile(boot_stats, alpha / 2.0))
    hi = float(np.quantile(boot_stats, 1.0 - alpha / 2.0))
    return (lo, hi)


def _summary_rows_for_group(
    grouped: pd.core.groupby.generic.DataFrameGroupBy,
    *,
    group_cols: list[str],
    metric: str,
    n_boot: int,
    seed: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    for group_key, g in grouped:
        vals = pd.to_numeric(g[metric], errors="coerce").dropna().to_numpy(dtype=np.float64)
        if vals.size == 0:
            continue

        rng = np.random.default_rng(seed + abs(hash((metric, str(group_key)))) % (2**31 - 1))
        mean_ci = bootstrap_ci(vals, lambda x: float(np.mean(x)), n_boot=n_boot, rng=rng)
        median_ci = bootstrap_ci(vals, lambda x: float(np.median(x)), n_boot=n_boot, rng=rng)

        row = {
            "metric": metric,
            "n": int(vals.size),
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            "ci95_mean_low": mean_ci[0],
            "ci95_mean_high": mean_ci[1],
            "ci95_median_low": median_ci[0],
            "ci95_median_high": median_ci[1],
        }

        if isinstance(group_key, tuple):
            for i, name in enumerate(group_cols):
                row[name] = group_key[i]
        else:
            row[group_cols[0]] = group_key

        rows.append(row)
    return rows


def summarize_metrics(
    df: pd.DataFrame,
    *,
    group_cols: list[str],
    metric_cols: list[str],
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    cols = [c for c in group_cols if c in df.columns]
    missing_metrics = [m for m in metric_cols if m not in df.columns]
    used_metrics = [m for m in metric_cols if m in df.columns]

    if not cols:
        raise ValueError("No grouping columns found in dataframe.")
    if not used_metrics:
        raise ValueError(
            "No requested metrics found. Missing metrics: " + ", ".join(missing_metrics)
        )

    grouped = df.groupby(cols, dropna=False)
    out_rows: list[dict[str, object]] = []
    for metric in used_metrics:
<<<<<<< HEAD
        out_rows.extend(
            _summary_rows_for_group(
                grouped,
=======
        metric_df = df
        if metric in NS_COEFF_METRICS:
            if "effective_x3_check_status" in df.columns:
                metric_df = metric_df[metric_df["effective_x3_check_status"] == "ok"]
            elif "x3_coeff_check_status" in df.columns:
                metric_df = metric_df[metric_df["x3_coeff_check_status"] == "ok"]
        grouped_metric = metric_df.groupby(cols, dropna=False)
        out_rows.extend(
            _summary_rows_for_group(
                grouped_metric,
>>>>>>> origin
                group_cols=cols,
                metric=metric,
                n_boot=n_boot,
                seed=seed,
            )
        )

    out = pd.DataFrame(out_rows)
    order_cols = cols + ["metric", "n", "mean", "median", "std", "ci95_mean_low", "ci95_mean_high"]
    keep_cols = [c for c in order_cols + ["ci95_median_low", "ci95_median_high"] if c in out.columns]
    return out[keep_cols].sort_values(cols + ["metric"]).reset_index(drop=True)


def _paired_test(values: np.ndarray, method: str) -> tuple[float, float]:
    if method == "none":
        return (float("nan"), float("nan"))

    if values.size < 2:
        return (float("nan"), float("nan"))

    try:
        from scipy import stats
    except Exception as e:  # pragma: no cover - optional dependency path
        raise RuntimeError(
            "Paired testing requested but scipy is unavailable. "
            "Install scipy or pass --paired-test none."
        ) from e

    if method == "wilcoxon":
        stat, pval = stats.wilcoxon(values)
        return (float(stat), float(pval))
    if method == "ttest_rel":
        stat, pval = stats.ttest_1samp(values, popmean=0.0, nan_policy="omit")
        return (float(stat), float(pval))

    raise ValueError(f"Unknown paired test method: {method}")


def paired_deltas(
    df: pd.DataFrame,
    *,
    group_cols: list[str],
    unit_cols: list[str],
    metric_cols: list[str],
    comparisons: list[tuple[str, str]],
    n_boot: int,
    seed: int,
    paired_test: str,
) -> pd.DataFrame:
    if "variant" not in df.columns:
        raise ValueError("Missing required column: variant")

    base_group_cols = [c for c in group_cols if c in df.columns and c != "variant"]
    unit_cols = [c for c in unit_cols if c in df.columns]
    if not unit_cols:
        raise ValueError("No paired unit columns present in dataframe.")

    metric_cols = [m for m in metric_cols if m in df.columns]
    if not metric_cols:
        return pd.DataFrame()

    rows: list[dict[str, object]] = []

    grouped = df.groupby(base_group_cols, dropna=False)
    for group_key, g in grouped:
        if isinstance(group_key, tuple):
            group_map = {base_group_cols[i]: group_key[i] for i in range(len(base_group_cols))}
        else:
            group_map = {base_group_cols[0]: group_key}

        for a, b in comparisons:
            ga = g[g["variant"] == a]
            gb = g[g["variant"] == b]
            if ga.empty or gb.empty:
                continue

<<<<<<< HEAD
            join_cols = unit_cols + [m for m in metric_cols]
            left = ga[join_cols].rename(columns={m: f"{m}_a" for m in metric_cols})
            right = gb[join_cols].rename(columns={m: f"{m}_b" for m in metric_cols})
=======
            status_col = None
            if "effective_x3_check_status" in g.columns:
                status_col = "effective_x3_check_status"
            elif "x3_coeff_check_status" in g.columns:
                status_col = "x3_coeff_check_status"
            join_cols = unit_cols + [m for m in metric_cols]
            if status_col is not None:
                join_cols.append(status_col)
            left = ga[join_cols].rename(columns={m: f"{m}_a" for m in metric_cols})
            right = gb[join_cols].rename(columns={m: f"{m}_b" for m in metric_cols})
            if status_col is not None:
                left = left.rename(columns={status_col: "coeff_check_status_a"})
                right = right.rename(columns={status_col: "coeff_check_status_b"})
>>>>>>> origin
            paired = pd.merge(left, right, on=unit_cols, how="inner")
            if paired.empty:
                continue

            for metric in metric_cols:
                a_vals = paired[f"{metric}_a"]
                b_vals = paired[f"{metric}_b"]

                # Convert booleans / boolean-like strings to numeric
                bool_map = {
                    True: 1.0,
                    False: 0.0,
                    "True": 1.0,
                    "False": 0.0,
                    "true": 1.0,
                    "false": 0.0,
                }

                a_vals = a_vals.replace(bool_map)
                b_vals = b_vals.replace(bool_map)

                a_vals = pd.to_numeric(a_vals, errors="coerce").to_numpy(dtype=np.float64)
                b_vals = pd.to_numeric(b_vals, errors="coerce").to_numpy(dtype=np.float64)

                mask = np.isfinite(a_vals) & np.isfinite(b_vals)
<<<<<<< HEAD
=======
                if metric in NS_COEFF_METRICS and {
                    "coeff_check_status_a",
                    "coeff_check_status_b",
                }.issubset(paired.columns):
                    status_mask = (
                        paired["coeff_check_status_a"].to_numpy() == "ok"
                    ) & (
                        paired["coeff_check_status_b"].to_numpy() == "ok"
                    )
                    mask = mask & status_mask
>>>>>>> origin
                d = a_vals[mask] - b_vals[mask]
                if d.size == 0:
                    continue

                rng = np.random.default_rng(
                    seed + abs(hash((str(group_key), metric, a, b))) % (2**31 - 1)
                )
                mean_ci = bootstrap_ci(d, lambda x: float(np.mean(x)), n_boot=n_boot, rng=rng)
                median_ci = bootstrap_ci(d, lambda x: float(np.median(x)), n_boot=n_boot, rng=rng)
                test_stat, test_pvalue = _paired_test(d, method=paired_test)

                row = {
                    **group_map,
                    "comparison": f"{a}_minus_{b}",
                    "variant_a": a,
                    "variant_b": b,
                    "metric": metric,
                    "n_pairs": int(d.size),
                    "delta_mean": float(np.mean(d)),
                    "delta_median": float(np.median(d)),
                    "delta_std": float(np.std(d, ddof=1)) if d.size > 1 else 0.0,
                    "delta_ci95_mean_low": mean_ci[0],
                    "delta_ci95_mean_high": mean_ci[1],
                    "delta_ci95_median_low": median_ci[0],
                    "delta_ci95_median_high": median_ci[1],
                    "paired_test": paired_test,
                    "paired_test_stat": test_stat,
                    "paired_test_pvalue": test_pvalue,
                }
                rows.append(row)

    if not rows:
        return pd.DataFrame()

    out = pd.DataFrame(rows)
    sort_cols = [c for c in [*base_group_cols, "comparison", "metric"] if c in out.columns]
    return out.sort_values(sort_cols).reset_index(drop=True)


<<<<<<< HEAD
def _fmt_ci(mean: float, lo: float, hi: float) -> str:
    if not np.isfinite(mean):
        return "nan"
    if not np.isfinite(lo) or not np.isfinite(hi):
        return f"{mean:.6g}"
    return f"{mean:.6g} [{lo:.6g}, {hi:.6g}]"


def build_markdown_report(
    *,
    input_paths: list[Path],
    filtered_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    deltas_df: pd.DataFrame,
    group_cols: list[str],
    metrics_by_track: dict[str, list[str]],
) -> str:
    lines: list[str] = []
    lines.append("# SR MAIN CSV Aggregation Report")
    lines.append("")
    lines.append("## Inputs")
    for p in input_paths:
        lines.append(f"- {p}")
    lines.append("")
    lines.append("## Filtered Data")
    lines.append(f"- Rows after filtering: {len(filtered_df)}")
    if "track" in filtered_df.columns:
        vc = filtered_df["track"].value_counts(dropna=False)
        for k, v in vc.items():
            lines.append(f"- track={k}: {int(v)} rows")
    lines.append("")

    lines.append("## Aggregated Metrics")
    for track, metrics in metrics_by_track.items():
        s = summary_df[(summary_df.get("track") == track) & (summary_df["metric"].isin(metrics))]
        if s.empty:
            continue

        lines.append("")
        lines.append(f"### Track: {track}")
        table_cols = [
            c
            for c in ["backend", "keep_n_real", "variant", "metric", "n", "mean", "ci95_mean_low", "ci95_mean_high"]
            if c in s.columns
        ]
        show = s[table_cols].copy()
        show["mean_ci95"] = [
            _fmt_ci(m, lo, hi)
            for m, lo, hi in zip(
                show["mean"].to_numpy(),
                show["ci95_mean_low"].to_numpy(),
                show["ci95_mean_high"].to_numpy(),
            )
        ]
        show = show.drop(columns=[c for c in ["mean", "ci95_mean_low", "ci95_mean_high"] if c in show.columns])

        lines.append("")
        lines.append("| " + " | ".join(show.columns) + " |")
        lines.append("| " + " | ".join(["---"] * len(show.columns)) + " |")
        for _, r in show.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in show.columns) + " |")

    lines.append("")
    lines.append("## Paired Deltas")
    if deltas_df.empty:
        lines.append("No paired deltas available.")
    else:
        dcols = [
            c
            for c in [
                "track",
                "backend",
                "keep_n_real",
                "comparison",
                "metric",
                "n_pairs",
                "delta_mean",
                "delta_ci95_mean_low",
                "delta_ci95_mean_high",
                "paired_test",
                "paired_test_pvalue",
            ]
            if c in deltas_df.columns
        ]
        dshow = deltas_df[dcols].copy()
        dshow["delta_mean_ci95"] = [
            _fmt_ci(m, lo, hi)
            for m, lo, hi in zip(
                dshow["delta_mean"].to_numpy(),
                dshow["delta_ci95_mean_low"].to_numpy(),
                dshow["delta_ci95_mean_high"].to_numpy(),
            )
        ]
        dshow = dshow.drop(
            columns=[c for c in ["delta_mean", "delta_ci95_mean_low", "delta_ci95_mean_high"] if c in dshow.columns]
        )

        lines.append("")
        lines.append("| " + " | ".join(dshow.columns) + " |")
        lines.append("| " + " | ".join(["---"] * len(dshow.columns)) + " |")
        for _, r in dshow.iterrows():
            lines.append("| " + " | ".join(str(r[c]) for c in dshow.columns) + " |")

    lines.append("")
    lines.append("## Notes")
    lines.append("- Paired unit: (source_seq_index, seed)")
    lines.append("- No model fitting is performed in this script; it is postprocessing only.")
    lines.append("- Bootstrap CI uses fixed RNG seed for reproducibility.")
    lines.append(f"- Group columns used: {group_cols}")
    return "\n".join(lines) + "\n"


=======
>>>>>>> origin
def maybe_make_plots(summary_df: pd.DataFrame, out_dir: Path, *, enabled: bool) -> None:
    if not enabled:
        return

    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("[warn] matplotlib unavailable; skipping plots")
        return

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for track in sorted(summary_df["track"].dropna().unique().tolist()):
        sdf = summary_df[summary_df["track"] == track]
        for metric in sorted(sdf["metric"].dropna().unique().tolist()):
            mdf = sdf[sdf["metric"] == metric].copy()
            if mdf.empty:
                continue

            fig, ax = plt.subplots(figsize=(9, 5))
            for (backend, variant), g in mdf.groupby(["backend", "variant"], dropna=False):
                gg = g.sort_values("keep_n_real")
                ax.plot(
                    gg["keep_n_real"].to_numpy(),
                    gg["mean"].to_numpy(),
                    marker="o",
                    label=f"{backend} | {variant}",
                )

            ax.set_title(f"{track} - {metric}")
            ax.set_xlabel("keep_n_real")
            ax.set_ylabel("mean")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            fig.tight_layout()
            out_path = plot_dir / f"{track}_{metric}.png"
            fig.savefig(out_path, dpi=140)
            plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate SR MAIN CSVs into paper-ready summaries.")
    p.add_argument("--main-csv", action="append", default=[], help="Path to a MAIN CSV (repeatable)")
    p.add_argument(
        "--main-csv-glob",
        action="append",
        default=[],
        help="Glob pattern for MAIN CSVs, resolved from current working directory",
    )
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for aggregated tables/report")

    p.add_argument("--group-cols", type=str, default=",".join(DEFAULT_GROUP_COLS))
    p.add_argument("--keep-n-real", type=str, default=",".join(str(x) for x in DEFAULT_KEEP_N_REAL))
    p.add_argument("--variants", type=str, default=",".join(DEFAULT_VARIANTS))
    p.add_argument("--budget-mode", type=str, default="independent")
    p.add_argument("--include-non-ok", action="store_true", help="Include non-ok status rows")

    p.add_argument("--bootstrap-iters", type=int, default=4000)
    p.add_argument("--bootstrap-seed", type=int, default=12345)

    p.add_argument(
        "--paired-test",
        type=str,
        default="none",
        choices=["none", "wilcoxon", "ttest_rel"],
        help="Optional paired test on deltas (paired unit: source_seq_index, seed)",
    )
    p.add_argument("--make-plots", action="store_true", help="Write simple summary plots (optional)")

    return p.parse_args()


def main() -> None:
    args = parse_args()

    in_paths = collect_input_paths(paths=args.main_csv, globs=args.main_csv_glob)
    df_all = load_main_csvs(in_paths)

    group_cols = _parse_csv_list(args.group_cols)
    keep_n_real_values = [int(x) for x in _parse_csv_list(args.keep_n_real)]
    variants = _parse_csv_list(args.variants)

    filtered = apply_protocol_filters(
        df_all,
        budget_mode=(None if str(args.budget_mode).strip() == "" else str(args.budget_mode).strip()),
        keep_n_real_values=keep_n_real_values,
        variants=variants,
        status_ok_only=not bool(args.include_non_ok),
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics_by_track: dict[str, list[str]] = {
        "heat_conduction": [m for m in HEAT_METRICS if m in filtered.columns],
        "navier_stokes": [m for m in NS_METRICS if m in filtered.columns],
        "unknown": [],
    }

    summary_parts: list[pd.DataFrame] = []
    deltas_parts: list[pd.DataFrame] = []

    tracks_present = sorted(filtered["track"].dropna().unique().tolist()) if "track" in filtered.columns else []
    if not tracks_present:
        tracks_present = ["unknown"]

    for track in tracks_present:
        tdf = filtered[filtered["track"] == track] if "track" in filtered.columns else filtered
        if tdf.empty:
            continue

        metric_cols = metrics_by_track.get(track, [])
        if not metric_cols:
            fallback = [m for m in [*HEAT_METRICS, *NS_METRICS] if m in tdf.columns]
            metric_cols = sorted(set(fallback))

        if not metric_cols:
            continue

        s = summarize_metrics(
            tdf,
            group_cols=group_cols,
            metric_cols=metric_cols,
            n_boot=int(args.bootstrap_iters),
            seed=int(args.bootstrap_seed),
        )
        summary_parts.append(s)

        d = paired_deltas(
            tdf,
            group_cols=group_cols,
            unit_cols=["source_seq_index", "seed"],
            metric_cols=metric_cols,
            comparisons=DEFAULT_COMPARISONS,
            n_boot=int(args.bootstrap_iters),
            seed=int(args.bootstrap_seed),
            paired_test=str(args.paired_test),
        )
        if not d.empty:
            deltas_parts.append(d)

    summary_df = pd.concat(summary_parts, ignore_index=True) if summary_parts else pd.DataFrame()
    deltas_df = pd.concat(deltas_parts, ignore_index=True) if deltas_parts else pd.DataFrame()

    filtered_out = out_dir / "filtered_main_rows.csv"
    summary_out = out_dir / "aggregated_summary.csv"
    deltas_out = out_dir / "paired_deltas.csv"
<<<<<<< HEAD
    md_out = out_dir / "report.md"
=======
>>>>>>> origin

    filtered.to_csv(filtered_out, index=False)
    summary_df.to_csv(summary_out, index=False)
    deltas_df.to_csv(deltas_out, index=False)

<<<<<<< HEAD
    report_text = build_markdown_report(
        input_paths=in_paths,
        filtered_df=filtered,
        summary_df=summary_df,
        deltas_df=deltas_df,
        group_cols=group_cols,
        metrics_by_track=metrics_by_track,
    )
    md_out.write_text(report_text, encoding="utf-8")

=======
>>>>>>> origin
    maybe_make_plots(summary_df, out_dir, enabled=bool(args.make_plots))

    print(f"[done] wrote filtered rows: {filtered_out}")
    print(f"[done] wrote aggregated summary: {summary_out}")
    print(f"[done] wrote paired deltas: {deltas_out}")
<<<<<<< HEAD
    print(f"[done] wrote markdown report: {md_out}")
=======
>>>>>>> origin


if __name__ == "__main__":
    main()
