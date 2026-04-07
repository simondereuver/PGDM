import argparse
import os
from typing import Dict

import pandas as pd


VARIANT_MAP: Dict[str, str] = {
    "gt_sparse": "GT only",
    "dm_topup": "GT+DM",
    "physdm_topup": "GT+DMCorrector",
    "dm_fill": "GT+DM",
    "physdm_fill": "GT+DMCorrector",
}

ALGO_MAP: Dict[str, str] = {
    "gplearn": "GPLearn",
    "deap": "DEAP",
    "pysr": "PySR",
}

ROW_ORDER = ["GT only", "GT+DM", "GT+DMCorrector"]
COL_ORDER = ["GPLearn", "DEAP", "PySR"]


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "status" in df.columns:
        df = df[df["status"] == "ok"].copy()

    if "variant" not in df.columns:
        raise ValueError("Input CSV must contain a 'variant' column.")
    if "keep_n" not in df.columns:
        raise ValueError("Input CSV must contain a 'keep_n' column.")

    df["variant_label"] = df["variant"].map(VARIANT_MAP)
    df = df[df["variant_label"].notna()].copy()

    return df


def most_common_equation(series: pd.Series) -> str:
    s = series.dropna().astype(str)
    s = s[s.str.strip() != ""]
    if len(s) == 0:
        return ""

    counts = s.value_counts()
    best_eq = counts.index[0]
    best_n = int(counts.iloc[0])
    total = int(len(s))

    if best_n == total:
        return best_eq
    return f"{best_eq} [{best_n}/{total}]"


def make_mse_table(df_keep: pd.DataFrame, metric_suffix: str = "q_mse") -> pd.DataFrame:
    rows = []

    for row_label in ROW_ORDER:
        row_data = {"Variant": row_label}
        part = df_keep[df_keep["variant_label"] == row_label]

        for algo_key, algo_label in ALGO_MAP.items():
            col = f"{algo_key}_{metric_suffix}"
            if col not in part.columns:
                row_data[algo_label] = pd.NA
            else:
                vals = pd.to_numeric(part[col], errors="coerce").dropna()
                row_data[algo_label] = vals.mean() if len(vals) > 0 else pd.NA

        rows.append(row_data)

    out = pd.DataFrame(rows).set_index("Variant")
    return out.reindex(index=ROW_ORDER, columns=COL_ORDER)


def make_equation_table(df_keep: pd.DataFrame, component: str = "qx") -> pd.DataFrame:
    rows = []

    for row_label in ROW_ORDER:
        row_data = {"Variant": row_label}
        part = df_keep[df_keep["variant_label"] == row_label]

        for algo_key, algo_label in ALGO_MAP.items():
            col = f"{algo_key}_{component}_expression"
            if col not in part.columns:
                row_data[algo_label] = ""
            else:
                row_data[algo_label] = most_common_equation(part[col])

        rows.append(row_data)

    out = pd.DataFrame(rows).set_index("Variant")
    return out.reindex(index=ROW_ORDER, columns=COL_ORDER)


def main():
    ap = argparse.ArgumentParser(
        description="Build CSV-only per-keep_n summary tables from the heat SR results CSV."
    )
    ap.add_argument("--csv", type=str, required=True, help="Input results CSV")
    ap.add_argument("--out_dir", type=str, required=True, help="Directory to write CSV tables into")
    ap.add_argument(
        "--metric",
        type=str,
        default="q_mse",
        choices=["q_mse", "qx_mse", "qy_mse", "q_mae", "qx_mae", "qy_mae"],
        help="Metric to summarize in the numeric tables",
    )
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    df = pd.read_csv(args.csv)
    df = normalize_dataframe(df)

    keep_values = sorted(
        pd.to_numeric(df["keep_n"], errors="coerce").dropna().astype(int).unique().tolist()
    )
    if not keep_values:
        raise RuntimeError("No valid keep_n values found in the CSV.")

    for keep_n in keep_values:
        df_keep = df[df["keep_n"] == keep_n].copy()

        mse_table = make_mse_table(df_keep, metric_suffix=args.metric)
        qx_eq_table = make_equation_table(df_keep, component="qx")
        qy_eq_table = make_equation_table(df_keep, component="qy")

        mse_csv = os.path.join(args.out_dir, f"keep_n_{keep_n}_{args.metric}.csv")
        qx_csv = os.path.join(args.out_dir, f"keep_n_{keep_n}_qx_equations.csv")
        qy_csv = os.path.join(args.out_dir, f"keep_n_{keep_n}_qy_equations.csv")

        mse_table.to_csv(mse_csv)
        qx_eq_table.to_csv(qx_csv)
        qy_eq_table.to_csv(qy_csv)

    print(f"Done. Wrote CSV tables to: {args.out_dir}")


if __name__ == "__main__":
    main()