from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _metric_pairs(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    pairs = []
    for c in df.columns:
        if not c.startswith("dm_"):
            continue
        metric = c[len("dm_"):]
        phys = f"physdm_{metric}"
        if phys in df.columns:
            pairs.append((metric, c, phys))
    return pairs


def _is_higher_better(metric: str) -> bool:
    m = metric.lower()
    return ("corr" in m) or ("r2" in m)


def _safe_metric_name(name: str) -> str:
    return (
        name.replace("/", "_")
        .replace(" ", "_")
        .replace(":", "_")
        .replace("(", "")
        .replace(")", "")
    )


def plot_bar_means(df: pd.DataFrame, out_dir: Path, max_metrics: int = 40) -> None:
    pairs = _metric_pairs(df)

    rows = []
    for metric, dm_col, phys_col in pairs:
        dm = pd.to_numeric(df[dm_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        phys = pd.to_numeric(df[phys_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        if len(dm) == 0 or len(phys) == 0:
            continue

        rows.append(
            {
                "metric": metric,
                "dm_mean": float(dm.mean()),
                "physdm_mean": float(phys.mean()),
                "abs_delta": abs(float(phys.mean() - dm.mean())),
            }
        )

    if not rows:
        return

    stat = pd.DataFrame(rows).sort_values("abs_delta", ascending=False).head(max_metrics)

    x = np.arange(len(stat))
    width = 0.38

    plt.figure(figsize=(max(12, len(stat) * 0.45), 6))
    plt.bar(x - width / 2, stat["dm_mean"], width, label="DM")
    plt.bar(x + width / 2, stat["physdm_mean"], width, label="PhysDM")
    plt.xticks(x, stat["metric"], rotation=75, ha="right")
    plt.ylabel("Mean value")
    plt.title("DM vs PhysDM mean metrics")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "metric_means_bar.png", dpi=200)
    plt.close()


def plot_improvement_fraction(summary: dict, out_dir: Path, max_metrics: int = 40) -> None:
    improvements = summary.get("improvements", {})
    if not improvements:
        return

    rows = []
    for metric, d in improvements.items():
        if "fraction_better" not in d:
            continue
        rows.append(
            {
                "metric": metric,
                "fraction_better": float(d["fraction_better"]),
                "mean_improvement": float(d.get("mean_improvement", np.nan)),
            }
        )

    if not rows:
        return

    stat = pd.DataFrame(rows).sort_values("fraction_better", ascending=False).head(max_metrics)

    x = np.arange(len(stat))
    plt.figure(figsize=(max(12, len(stat) * 0.45), 5))
    plt.bar(x, stat["fraction_better"])
    plt.axhline(0.5, linestyle="--", linewidth=1)
    plt.ylim(0, 1)
    plt.xticks(x, stat["metric"], rotation=75, ha="right")
    plt.ylabel("Fraction PhysDM better than DM")
    plt.title("Corrector improvement frequency")
    plt.tight_layout()
    plt.savefig(out_dir / "physdm_better_fraction.png", dpi=200)
    plt.close()


def plot_scatter_per_metric(df: pd.DataFrame, out_dir: Path, selected_metrics: list[str] | None = None) -> None:
    pairs = _metric_pairs(df)

    if selected_metrics:
        selected = set(selected_metrics)
        pairs = [p for p in pairs if p[0] in selected]

    scatter_dir = out_dir / "scatter"
    scatter_dir.mkdir(parents=True, exist_ok=True)

    for metric, dm_col, phys_col in pairs:
        dm = pd.to_numeric(df[dm_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        phys = pd.to_numeric(df[phys_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid = dm.notna() & phys.notna()
        if valid.sum() < 2:
            continue

        dm_v = dm[valid].to_numpy(dtype=float)
        phys_v = phys[valid].to_numpy(dtype=float)

        lo = float(np.nanmin([dm_v.min(), phys_v.min()]))
        hi = float(np.nanmax([dm_v.max(), phys_v.max()]))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            continue

        plt.figure(figsize=(5, 5))
        plt.scatter(dm_v, phys_v, s=18, alpha=0.75)
        plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)

        direction = "higher is better" if _is_higher_better(metric) else "lower is better"
        plt.xlabel("DM")
        plt.ylabel("PhysDM")
        plt.title(f"{metric}\n{direction}")
        plt.tight_layout()
        plt.savefig(scatter_dir / f"{_safe_metric_name(metric)}.png", dpi=200)
        plt.close()


def plot_box_selected(df: pd.DataFrame, out_dir: Path, selected_metrics: list[str]) -> None:
    pairs = _metric_pairs(df)
    pair_map = {metric: (dm_col, phys_col) for metric, dm_col, phys_col in pairs}

    for metric in selected_metrics:
        if metric not in pair_map:
            continue

        dm_col, phys_col = pair_map[metric]
        dm = pd.to_numeric(df[dm_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
        phys = pd.to_numeric(df[phys_col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()

        if len(dm) == 0 or len(phys) == 0:
            continue

        plt.figure(figsize=(5, 5))
        plt.boxplot([dm.to_numpy(), phys.to_numpy()], labels=["DM", "PhysDM"])
        plt.ylabel(metric)
        plt.title(f"Distribution: {metric}")
        plt.tight_layout()
        plt.savefig(out_dir / f"box_{_safe_metric_name(metric)}.png", dpi=200)
        plt.close()


def write_metric_table(df: pd.DataFrame, out_dir: Path) -> None:
    pairs = _metric_pairs(df)
    rows = []

    for metric, dm_col, phys_col in pairs:
        dm = pd.to_numeric(df[dm_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        phys = pd.to_numeric(df[phys_col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid = dm.notna() & phys.notna()

        if valid.sum() == 0:
            continue

        dm_v = dm[valid].to_numpy(dtype=float)
        phys_v = phys[valid].to_numpy(dtype=float)

        higher = _is_higher_better(metric)
        if higher:
            better = phys_v > dm_v
            improvement = phys_v - dm_v
        else:
            better = phys_v < dm_v
            improvement = dm_v - phys_v

        rows.append(
            {
                "metric": metric,
                "higher_better": higher,
                "n": int(valid.sum()),
                "dm_mean": float(np.mean(dm_v)),
                "physdm_mean": float(np.mean(phys_v)),
                "dm_median": float(np.median(dm_v)),
                "physdm_median": float(np.median(phys_v)),
                "fraction_physdm_better": float(np.mean(better)),
                "mean_improvement": float(np.mean(improvement)),
                "median_improvement": float(np.median(improvement)),
            }
        )

    if rows:
        pd.DataFrame(rows).sort_values("fraction_physdm_better", ascending=False).to_csv(
            out_dir / "metric_comparison_table.csv",
            index=False,
        )


def default_metrics_for_track(track: str) -> list[str]:
    track = track.lower()

    if track == "hc":
        return [
            "flux_rmse_to_gt",
            "q_rmse_to_gt",
            "temp_recon_rmse_to_gt",
            "divq_rmse_to_gt",
            "fourier_rmse",
        ]

    if track == "ns":
        return [
            "rmse_to_gt",
            "corr_to_gt_frame",
            "loss_div",
            "loss_mom",
            "loss_bc",
            "loss_p_gauge",
            "loss_p_solid",
            "div_abs_mean",
            "solid_face_vel_abs_mean",
            "u_rhs_mse",
            "v_rhs_mse",
        ]

    return []


def main() -> None:
    ap = argparse.ArgumentParser(description="Create plots from direct HC/NS fidelity evaluation outputs.")
    ap.add_argument("--eval-dir", type=str, required=True)
    ap.add_argument("--track", type=str, default="auto", choices=["auto", "hc", "ns"])
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--max-metrics", type=int, default=40)
    ap.add_argument("--scatter-all", action="store_true")
    ap.add_argument("--metrics", type=str, default="", help="Comma-separated metric names to plot as box/scatter")
    args = ap.parse_args()

    eval_dir = Path(args.eval_dir)
    csv_path = eval_dir / "per_run_metrics.csv"
    summary_path = eval_dir / "summary.json"

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)

    out_dir = Path(args.out_dir) if args.out_dir else eval_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)

    track = args.track
    if track == "auto":
        cols = set(df.columns)
        if any(c.startswith("dm_flux_") for c in cols):
            track = "hc"
        elif any(c.startswith("dm_loss_div") for c in cols) or any(c.startswith("dm_div_abs") for c in cols):
            track = "ns"
        else:
            track = "auto"

    selected = [s.strip() for s in args.metrics.split(",") if s.strip()]
    if not selected and track in {"hc", "ns"}:
        selected = default_metrics_for_track(track)

    write_metric_table(df, out_dir)
    plot_bar_means(df, out_dir, max_metrics=int(args.max_metrics))
    plot_improvement_fraction(summary, out_dir, max_metrics=int(args.max_metrics))
    plot_box_selected(df, out_dir, selected)

    if args.scatter_all:
        plot_scatter_per_metric(df, out_dir, selected_metrics=None)
    else:
        plot_scatter_per_metric(df, out_dir, selected_metrics=selected)

    print(f"[done] wrote plots to {out_dir}")


if __name__ == "__main__":
    main()