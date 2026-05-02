from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


# -----------------------------------------------------------------------------
# Helpers shared with the correlation evaluator
# -----------------------------------------------------------------------------


def _ensure_t_hw(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 4 and arr.shape[0] == 1:
        return arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected (T,H,W) or (1,T,H,W), got {arr.shape}")
    return arr


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.clip(np.sum(e, axis=axis, keepdims=True), 1e-12, None)


def softargmin_positions_from_phi_np(phi_seq: np.ndarray, *, dx: float, beta: float = 12.0, eps: float = 1e-6) -> np.ndarray:
    phi = _ensure_t_hw(phi_seq)
    T, H, W = phi.shape
    scale = np.clip(phi.std(axis=(-1, -2), keepdims=True), eps, None)
    logits = -float(beta) * (phi - phi.min(axis=(-1, -2), keepdims=True)) / scale
    weights = _softmax(logits.reshape(T, H * W), axis=-1).reshape(T, H, W)

    xs = (np.arange(W, dtype=np.float64) * float(dx))[None, None, :]
    ys = (np.arange(H, dtype=np.float64) * float(dx))[None, :, None]
    x_pos = np.sum(weights * xs, axis=(-1, -2))
    y_pos = np.sum(weights * ys, axis=(-1, -2))
    return np.stack([x_pos, y_pos], axis=-1)


def fit_constant_velocity_np(positions_xy: np.ndarray, dt_saved: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions_xy = np.asarray(positions_xy, dtype=np.float64)
    if positions_xy.ndim != 2 or positions_xy.shape[1] != 2:
        raise ValueError(f"positions_xy must be (T,2), got {positions_xy.shape}")
    T = positions_xy.shape[0]
    t = np.arange(T, dtype=np.float64)[:, None] * float(dt_saved)
    t_mean = np.mean(t, axis=0, keepdims=True)
    p_mean = np.mean(positions_xy, axis=0, keepdims=True)
    t_ctr = t - t_mean
    p_ctr = positions_xy - p_mean
    denom = np.clip(np.sum(t_ctr * t_ctr, axis=0), 1e-12, None)
    vel = np.sum(t_ctr * p_ctr, axis=0) / denom
    init_pos = p_mean[0] - vel * t_mean[0]
    positions_fit = init_pos[None, :] + vel[None, :] * t
    return init_pos, vel, positions_fit


def estimate_mass_from_phi_np(
    phi_seq: np.ndarray,
    positions_xy: np.ndarray,
    *,
    dx: float,
    G: float,
    softening: float,
) -> float:
    phi = _ensure_t_hw(phi_seq)
    positions_xy = np.asarray(positions_xy, dtype=np.float64)
    T, H, W = phi.shape
    xs = np.arange(W, dtype=np.float64) * float(dx)
    ys = np.arange(H, dtype=np.float64) * float(dx)
    xg = xs[None, None, :]
    yg = ys[None, :, None]
    px = positions_xy[:, 0][:, None, None]
    py = positions_xy[:, 1][:, None, None]
    eps2 = float(softening) ** 2
    basis = 1.0 / np.sqrt((xg - px) ** 2 + (yg - py) ** 2 + eps2 + 1e-12)
    numer = -np.sum(basis * phi)
    denom = max(float(G) * np.sum(basis * basis), 1e-12)
    return max(numer / denom, 0.0)


# -----------------------------------------------------------------------------
# Symbolic-regression dataset building
# -----------------------------------------------------------------------------


@dataclass
class SequenceParams:
    mass: float
    init_x: float
    init_y: float
    vx: float
    vy: float
    softening: float
    dx: float
    dt_saved: float
    G: float


def _infer_params_from_phi(
    phi_seq: np.ndarray,
    *,
    dx: float,
    dt_saved: float,
    G: float,
    softening: float,
    beta: float,
) -> SequenceParams:
    pos_soft = softargmin_positions_from_phi_np(phi_seq, dx=float(dx), beta=float(beta))
    init_pos, vel, pos_fit = fit_constant_velocity_np(pos_soft, dt_saved=float(dt_saved))
    mass = estimate_mass_from_phi_np(phi_seq, pos_fit, dx=float(dx), G=float(G), softening=float(softening))
    return SequenceParams(
        mass=float(mass),
        init_x=float(init_pos[0]),
        init_y=float(init_pos[1]),
        vx=float(vel[0]),
        vy=float(vel[1]),
        softening=float(softening),
        dx=float(dx),
        dt_saved=float(dt_saved),
        G=float(G),
    )


def _params_from_npz(z: dict[str, np.ndarray], source: str, beta: float) -> tuple[np.ndarray, SequenceParams]:
    dx = float(z["dx"])
    dt_saved = float(z["dt_saved"])
    G = float(z["G"])
    softening = float(z["softening"])

    if source == "gt":
        phi = _ensure_t_hw(z["phi_gt"])
        init_pos = np.asarray(z["init_pos_gt"], dtype=np.float64).reshape(2)
        init_vel = np.asarray(z["init_vel_gt"], dtype=np.float64).reshape(2)
        mass = float(z["mass_gt"])
        params = SequenceParams(mass, init_pos[0], init_pos[1], init_vel[0], init_vel[1], softening, dx, dt_saved, G)
        return phi, params

    if source == "raw":
        phi = _ensure_t_hw(z["phi_pred"])
        params = _infer_params_from_phi(phi, dx=dx, dt_saved=dt_saved, G=G, softening=softening, beta=beta)
        return phi, params

    if source == "base":
        if "phi_pred_base" not in z:
            raise KeyError("sample file does not contain 'phi_pred_base'; rerun sampling with a corrector")
        phi = _ensure_t_hw(z["phi_pred_base"])
        if "params_pred_base" in z:
            p = np.asarray(z["params_pred_base"], dtype=np.float64).reshape(-1)
            if p.size < 5:
                raise ValueError(f"params_pred_base must have at least 5 values, got {p.shape}")
            params = SequenceParams(float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]), softening, dx, dt_saved, G)
        else:
            params = _infer_params_from_phi(phi, dx=dx, dt_saved=dt_saved, G=G, softening=softening, beta=beta)
        return phi, params

    if source == "corrected":
        if "phi_pred_corrected" not in z:
            raise KeyError("sample file does not contain 'phi_pred_corrected'; rerun sampling with a corrector")
        phi = _ensure_t_hw(z["phi_pred_corrected"])
        if "params_pred_corrected" in z:
            p = np.asarray(z["params_pred_corrected"], dtype=np.float64).reshape(-1)
            if p.size < 5:
                raise ValueError(f"params_pred_corrected must have at least 5 values, got {p.shape}")
            params = SequenceParams(float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4]), softening, dx, dt_saved, G)
        else:
            params = _infer_params_from_phi(phi, dx=dx, dt_saved=dt_saved, G=G, softening=softening, beta=beta)
        return phi, params

    raise ValueError(f"Unknown source: {source}")


def build_pointwise_dataset_from_sample(
    npz_path: str,
    *,
    source: str,
    beta: float,
    points_per_sequence: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    z = np.load(npz_path)
    phi, params = _params_from_npz(z, source=source, beta=beta)

    T, H, W = phi.shape
    xs = np.arange(W, dtype=np.float64) * params.dx
    ys = np.arange(H, dtype=np.float64) * params.dx

    total_points = T * H * W
    n_take = min(int(points_per_sequence), total_points)
    flat_idx = rng.choice(total_points, size=n_take, replace=False)

    t_idx = flat_idx // (H * W)
    rem = flat_idx % (H * W)
    y_idx = rem // W
    x_idx = rem % W

    t_phys = t_idx.astype(np.float64) * params.dt_saved
    x_phys = xs[x_idx]
    y_phys = ys[y_idx]

    src_x = params.init_x + params.vx * t_phys
    src_y = params.init_y + params.vy * t_phys
    dx_rel = x_phys - src_x
    dy_rel = y_phys - src_y
    eps = np.full_like(dx_rel, params.softening, dtype=np.float64)
    mass = np.full_like(dx_rel, params.mass, dtype=np.float64)
    target = phi[t_idx, y_idx, x_idx].astype(np.float64)

    # Helpful derived quantities that SR may or may not use.
    r2 = dx_rel * dx_rel + dy_rel * dy_rel + eps * eps
    r = np.sqrt(np.clip(r2, 1e-12, None))

    return {
        "mass": mass,
        "dx_rel": dx_rel,
        "dy_rel": dy_rel,
        "eps": eps,
        "r2": r2,
        "r": r,
        "phi": target,
        "sample_file": np.full(n_take, os.path.basename(npz_path), dtype=object),
        "real_index": np.full(n_take, int(z["real_index"]), dtype=np.int64),
        "split_name": np.full(n_take, str(z["split_name"]), dtype=object),
        "source": np.full(n_take, source, dtype=object),
        "G": np.full(n_take, params.G, dtype=np.float64),
    }


def concat_dict_rows(rows: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if not rows:
        raise ValueError("No rows to concatenate")
    out: dict[str, np.ndarray] = {}
    for key in rows[0].keys():
        out[key] = np.concatenate([r[key] for r in rows], axis=0)
    return out


# -----------------------------------------------------------------------------
# Metrics and baselines
# -----------------------------------------------------------------------------


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    a = a - np.mean(a)
    b = b - np.mean(b)
    denom = math.sqrt(max(float(np.dot(a, a) * np.dot(b, b)), 1e-24))
    return float(np.dot(a, b) / denom)


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if ss_tot <= 1e-24:
        return 1.0 if ss_res <= 1e-24 else 0.0
    return 1.0 - ss_res / ss_tot


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(np.mean((y_true - y_pred) ** 2))
    rmse = float(math.sqrt(max(mse, 0.0)))
    nrmse = float(rmse / max(float(np.std(y_true)), 1e-12))
    return {
        "mse": mse,
        "rmse": rmse,
        "nrmse": nrmse,
        "pearson": pearson_corr(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def exact_formula_predict(features: np.ndarray, feature_names: list[str]) -> np.ndarray:
    idx = {name: i for i, name in enumerate(feature_names)}
    mass = features[:, idx["mass"]]
    dx_rel = features[:, idx["dx_rel"]]
    dy_rel = features[:, idx["dy_rel"]]
    eps = features[:, idx["eps"]]
    return -mass / np.sqrt(dx_rel * dx_rel + dy_rel * dy_rel + eps * eps)


# -----------------------------------------------------------------------------
# Optional PySR
# -----------------------------------------------------------------------------


def maybe_run_pysr(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    *,
    niterations: int,
    populations: int,
    population_size: int,
    tempdir: str,
) -> dict[str, Any]:
    try:
        from pysr import PySRRegressor
    except Exception as exc:  # pragma: no cover - optional dependency
        return {
            "ran": False,
            "reason": f"pysr import failed: {exc}",
        }

    model = PySRRegressor(
        niterations=int(niterations),
        populations=int(populations),
        population_size=int(population_size),
        model_selection="best",
        binary_operators=["+", "-", "*", "/"],
        unary_operators=["sqrt"],
        extra_sympy_mappings={},
        constraints={"sqrt": 1},
        nested_constraints={"sqrt": {"sqrt": 0}},
        loss="loss(x, y) = (x - y)^2",
        maxsize=30,
        verbosity=1,
        progress=True,
        temp_equation_file=True,
        tempdir=tempdir,
    )
    model.fit(X_train, y_train, variable_names=feature_names)

    y_pred = np.asarray(model.predict(X_test), dtype=np.float64).reshape(-1)
    metrics = regression_metrics(y_test, y_pred)

    equations = None
    try:
        equations = model.equations_.to_dict(orient="records")
    except Exception:
        equations = None

    best_equation = None
    try:
        best_equation = str(model.get_best())
    except Exception:
        best_equation = None

    return {
        "ran": True,
        "engine": "pysr",
        "best_equation": best_equation,
        "metrics": metrics,
        "equations": equations,
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample_dir", type=str, required=True, help="Directory containing sample_idx*.npz from the sampler")
    ap.add_argument("--source", type=str, default="corrected", choices=["gt", "raw", "base", "corrected"])
    ap.add_argument("--points_per_sequence", type=int, default=4096)
    ap.add_argument("--max_samples", type=int, default=0, help="0 means use all sample files")
    ap.add_argument("--beta", type=float, default=12.0, help="Softargmin sharpness used when inferring raw/base params")
    ap.add_argument("--train_frac", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--export_only", action="store_true", help="Only export the SR dataset; do not try to run PySR")
    ap.add_argument("--pysr_niterations", type=int, default=200)
    ap.add_argument("--pysr_populations", type=int, default=8)
    ap.add_argument("--pysr_population_size", type=int, default=60)
    args = ap.parse_args()

    if not (0.0 < float(args.train_frac) < 1.0):
        raise ValueError("train_frac must be between 0 and 1")

    sample_paths = sorted(glob.glob(os.path.join(args.sample_dir, "sample_idx*.npz")))
    if not sample_paths:
        raise FileNotFoundError(f"No sample_idx*.npz files found in {args.sample_dir}")

    if int(args.max_samples) > 0:
        sample_paths = sample_paths[: int(args.max_samples)]

    if not args.out_dir:
        args.out_dir = os.path.join(args.sample_dir, f"sr_{args.source}")
    os.makedirs(args.out_dir, exist_ok=True)

    rng = np.random.default_rng(int(args.seed))
    rows = [
        build_pointwise_dataset_from_sample(
            p,
            source=str(args.source),
            beta=float(args.beta),
            points_per_sequence=int(args.points_per_sequence),
            rng=rng,
        )
        for p in sample_paths
    ]
    data = concat_dict_rows(rows)

    feature_names = ["mass", "dx_rel", "dy_rel", "eps"]
    X = np.stack([data[k].astype(np.float64) for k in feature_names], axis=1)
    y = data["phi"].astype(np.float64)

    n = X.shape[0]
    perm = rng.permutation(n)
    n_train = int(round(float(args.train_frac) * n))
    idx_train = perm[:n_train]
    idx_test = perm[n_train:]

    X_train = X[idx_train]
    y_train = y[idx_train]
    X_test = X[idx_test]
    y_test = y[idx_test]

    # Exact known-law baseline on the same exported features.
    y_formula = exact_formula_predict(X_test, feature_names)
    formula_metrics = regression_metrics(y_test, y_formula)

    # Export compact NPZ for later SR with PySR / gplearn / DEAP.
    np.savez_compressed(
        os.path.join(args.out_dir, "sr_dataset.npz"),
        X_train=X_train.astype(np.float32),
        y_train=y_train.astype(np.float32),
        X_test=X_test.astype(np.float32),
        y_test=y_test.astype(np.float32),
        feature_names=np.asarray(feature_names, dtype=object),
        source=np.asarray(str(args.source), dtype=object),
    )

    # Export CSV too for external tooling.
    with open(os.path.join(args.out_dir, "sr_dataset_train.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(feature_names + ["phi"])
        for row_x, row_y in zip(X_train, y_train):
            writer.writerow([float(v) for v in row_x] + [float(row_y)])

    with open(os.path.join(args.out_dir, "sr_dataset_test.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(feature_names + ["phi"])
        for row_x, row_y in zip(X_test, y_test):
            writer.writerow([float(v) for v in row_x] + [float(row_y)])

    summary: dict[str, Any] = {
        "source": str(args.source),
        "n_sample_files": len(sample_paths),
        "points_per_sequence": int(args.points_per_sequence),
        "n_train": int(X_train.shape[0]),
        "n_test": int(X_test.shape[0]),
        "feature_names": feature_names,
        "exact_formula_baseline": formula_metrics,
        "formula_string": "phi = -mass / sqrt(dx_rel^2 + dy_rel^2 + eps^2)",
    }

    if not args.export_only:
        pysr_out = maybe_run_pysr(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            feature_names=feature_names,
            niterations=int(args.pysr_niterations),
            populations=int(args.pysr_populations),
            population_size=int(args.pysr_population_size),
            tempdir=args.out_dir,
        )
        summary["pysr"] = pysr_out
    else:
        summary["pysr"] = {"ran": False, "reason": "export_only"}

    with open(os.path.join(args.out_dir, "sr_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    equations_csv_path = os.path.join(args.out_dir, "sr_equations.csv")
    with open(equations_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "source",
            "formula_kind",
            "equation",
            "mse",
            "rmse",
            "nrmse",
            "pearson",
            "r2",
        ])
        writer.writerow([
            str(args.source),
            "exact_formula_baseline",
            summary["formula_string"],
            float(summary["exact_formula_baseline"]["mse"]),
            float(summary["exact_formula_baseline"]["rmse"]),
            float(summary["exact_formula_baseline"]["nrmse"]),
            float(summary["exact_formula_baseline"]["pearson"]),
            float(summary["exact_formula_baseline"]["r2"]),
        ])
        if summary["pysr"].get("ran", False):
            pysr_metrics = summary["pysr"].get("metrics", {})
            writer.writerow([
                str(args.source),
                "pysr_best",
                summary["pysr"].get("best_equation", ""),
                float(pysr_metrics.get("mse", float("nan"))),
                float(pysr_metrics.get("rmse", float("nan"))),
                float(pysr_metrics.get("nrmse", float("nan"))),
                float(pysr_metrics.get("pearson", float("nan"))),
                float(pysr_metrics.get("r2", float("nan"))),
            ])

    print("[done] wrote:", os.path.join(args.out_dir, "sr_dataset.npz"))
    print("[done] wrote:", os.path.join(args.out_dir, "sr_dataset_train.csv"))
    print("[done] wrote:", os.path.join(args.out_dir, "sr_dataset_test.csv"))
    print("[done] wrote:", os.path.join(args.out_dir, "sr_summary.json"))
    print("[done] wrote:", equations_csv_path)
    print("[baseline]", json.dumps(summary["exact_formula_baseline"], indent=2))
    if summary["pysr"].get("ran", False):
        print("[pysr best]", summary["pysr"].get("best_equation"))
        print("[pysr metrics]", json.dumps(summary["pysr"].get("metrics", {}), indent=2))
    else:
        print("[pysr skipped]", summary["pysr"].get("reason"))


if __name__ == "__main__":
    main()
