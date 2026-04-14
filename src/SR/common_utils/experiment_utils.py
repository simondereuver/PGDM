from __future__ import annotations

from typing import Any, Callable
import random

import numpy as np
import torch


def select_split_sequence_indices(
    *,
    split_path: str,
    split_name: str,
    num_seq: int,
    seq_indices_str: str | None,
    total_b: int,
    parse_int_list_fn: Callable[[str | None], list[int]],
) -> list[int]:
    if not split_path:
        raise FileNotFoundError(f"Missing split file: {split_path}")

    zsplit = np.load(split_path)
    split_name = str(split_name).lower()
    if split_name not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported split '{split_name}', expected train/val/test")

    pool = np.asarray(zsplit[split_name], dtype=np.int64)
    pool_set = set(int(i) for i in pool.tolist())

    if seq_indices_str is not None and str(seq_indices_str).strip() != "":
        out = parse_int_list_fn(seq_indices_str)
        if not out:
            raise ValueError("--seq-indices was provided but no valid indices were parsed")
        if len(set(int(i) for i in out)) != len(out):
            raise ValueError("--seq-indices must contain distinct source sequence indices")
        bad_range = [int(i) for i in out if i < 0 or i >= total_b]
        if bad_range:
            raise ValueError(
                f"Requested global indices out of range [0, {total_b - 1}]: {bad_range[:20]}"
                f"{' ...' if len(bad_range) > 20 else ''}"
            )
        bad_split = [int(i) for i in out if int(i) not in pool_set]
        if bad_split:
            raise ValueError(
                f"Requested indices not in split '{split_name}': {bad_split[:20]}"
                f"{' ...' if len(bad_split) > 20 else ''}"
            )
        return [int(i) for i in out]

    if num_seq < 1:
        raise ValueError("--num-seq must be >= 1")
    if num_seq > len(pool):
        raise ValueError(
            f"--num-seq={num_seq} exceeds available sequences in split '{split_name}' ({len(pool)})"
        )
    return pool[:num_seq].tolist()


def subsample_xy(X: np.ndarray, y: np.ndarray, n_take: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X/y length mismatch: {X.shape[0]} vs {y.shape[0]}")
    if n_take < 1:
        raise ValueError(f"n_take must be >= 1, got {n_take}")
    if X.shape[0] < n_take:
        raise ValueError(f"Cannot subsample {n_take} points from only {X.shape[0]} available")
    if X.shape[0] == n_take:
        return X, y
    rng = np.random.default_rng(int(seed))
    idx = rng.choice(X.shape[0], size=n_take, replace=False)
    return X[idx], y[idx]


def support_flags_from_equation(equation_str: str, n_features: int = 4) -> dict[str, Any]:
    eq = str(equation_str)
    uses = {f"uses_x{i}": (f"x{i}" in eq) for i in range(int(n_features))}
    n_present = sum(bool(v) for v in uses.values())
    return {
        **uses,
        "n_expected_terms_present": int(n_present),
        "all_expected_terms_present": bool(n_present == int(n_features)),
    }


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return float("nan")
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def compute_correlation_summary(X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    if X.ndim != 2:
        raise ValueError(f"Expected X shape (N,D), got {X.shape}")

    cols = [X[:, i] for i in range(X.shape[1])]
    out: dict[str, float] = {}

    for i in range(X.shape[1]):
        for j in range(i + 1, X.shape[1]):
            out[f"corr_x{i}_x{j}"] = safe_corr(cols[i], cols[j])

    for i in range(X.shape[1]):
        out[f"corr_x{i}_y"] = safe_corr(cols[i], y)

    return out


def build_base_result_row(
    *,
    sr_algorithm: str,
    seq_index: int,
    seed: int,
    selection_mode: str,
    selection_value: int,
    removed_idx: np.ndarray,
    kept_idx: np.ndarray,
    variant_name: str,
    budget_target_points: int,
    common_fields: dict[str, Any] | None = None,
    track_fields: dict[str, Any] | None = None,
    extra_backend_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        "status": "ok",
        "seq_index": int(seq_index),
        "seed": int(seed),
        "variant": str(variant_name),
        "sr_algorithm": str(sr_algorithm),
        "selection_mode": str(selection_mode),
        "selection_value": int(selection_value),
        "remove_every": int(selection_value) if selection_mode == "remove_every" else "",
        "keep_n_real": int(selection_value) if selection_mode == "keep_n_real" else "",
        "removed_frame_indices": ";".join(str(int(i)) for i in np.asarray(removed_idx, dtype=np.int64).tolist()),
        "kept_frame_indices": ";".join(str(int(i)) for i in np.asarray(kept_idx, dtype=np.int64).tolist()),
        "n_removed_frames": int(len(removed_idx)),
        "n_kept_frames": int(len(kept_idx)),
        "budget_target_points": int(budget_target_points),
    }

    if common_fields:
        row.update(common_fields)
    if track_fields:
        row.update(track_fields)
    if extra_backend_fields:
        row.update(extra_backend_fields)

    return row


def build_failed_result_row(
    *,
    base_row: dict[str, Any],
    status: str,
    error: Exception | str,
    selected_points: int,
    n_features: int,
) -> dict[str, Any]:
    row = {
        **base_row,
        "status": str(status),
        "selected_points": int(selected_points),
        "mse": float("nan"),
        "mae": float("nan"),
        "y_rms": float("nan"),
        "r2": float("nan"),
        "r2_clipped": float("nan"),
        "equation_best": "",
        "equation_complexity": "",
        "n_expected_terms_present": 0,
        "all_expected_terms_present": False,
        "error": repr(error),
    }

    for i in range(int(n_features)):
        row[f"uses_x{i}"] = False

    for i in range(int(n_features)):
        for j in range(i + 1, int(n_features)):
            row[f"corr_x{i}_x{j}"] = float("nan")

    for i in range(int(n_features)):
        row[f"corr_x{i}_y"] = float("nan")

    return row


def compute_fit_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return compute_standard_regression_metrics(y_true, y_pred)


def _safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    if y_true.shape[0] == 0 or y_true.shape != y_pred.shape:
        return float("nan")

    y_mean = float(np.mean(y_true))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_mean) ** 2))

    if not np.isfinite(ss_tot) or ss_tot <= 1e-20:
        return float("nan")

    return float(1.0 - (ss_res / ss_tot))


def compute_standard_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)

    if y_true.shape[0] == 0 or y_true.shape != y_pred.shape:
        return {
            "mse": float("nan"),
            "mae": float("nan"),
            "y_rms": float("nan"),
            "r2": float("nan"),
            "r2_clipped": float("nan"),
        }

    mse = float(np.mean((y_true - y_pred) ** 2))
    mae = float(np.mean(np.abs(y_true - y_pred)))
    y_rms = float(np.sqrt(np.mean(y_true**2)))
    r2 = _safe_r2(y_true, y_pred)
    r2_clipped = float(np.clip(r2, -1.0, 1.0)) if np.isfinite(r2) else float("nan")

    return {
        "mse": mse,
        "mae": mae,
        "y_rms": y_rms,
        "r2": r2,
        "r2_clipped": r2_clipped,
    }


def set_all_seeds(seed: int, deterministic: bool = False) -> None:
    seed = int(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False