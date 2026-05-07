from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Any

import numpy as np
import torch

from src.SR.hc_utils.hc_dm_utils import load_heat_dm_bundle, generate_synthetic_heat_flux
from src.SR.hc_utils.hc_corrector_utils import load_heat_corrector_bundle
from src.data.hc_dataloader import build_cond_from_params, load_or_generate_heat_flux
from src.equations.heat_conduction.solver import reconstruct_from_flux_faces


EVAL_METRICS = [
    "flux_mse_to_gt",
    "flux_r2_to_gt",
    "q_mse_to_gt",
    "q_r2_to_gt",
    "temp_recon_mse_to_gt",
    "temp_recon_r2_to_gt",
    "divq_mse_to_gt",
    "fourier_l1",
    "fourier_rmse",
]


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------


def parse_int_list(text: str) -> list[int]:
    vals = []
    for s in str(text).split(","):
        s = s.strip()
        if not s:
            continue
        vals.append(int(s))
    if not vals:
        raise ValueError("Expected at least one integer in comma-separated list")
    return vals


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))

def r2_score(pred: np.ndarray, target: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(pred, dtype=np.float64).reshape(-1)
    t = np.asarray(target, dtype=np.float64).reshape(-1)
    ss_res = np.sum((p - t) ** 2)
    ss_tot = np.sum((t - t.mean()) ** 2)
    if ss_tot < eps:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "median": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
        }
    return {
        "count": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _mean_from_store(store: dict[str, list[float]], metric: str) -> float:
    if metric not in store:
        return float("nan")
    return float(summarize(store[metric])["mean"])


def _gt_reference(metric: str, gt_store: dict[str, list[float]]) -> float:
    if metric in gt_store:
        return _mean_from_store(gt_store, metric)

    if metric.endswith("_r2_to_gt"):
        return 1.0
    if metric.endswith("_mse_to_gt") or metric.endswith("_mae_to_gt") or metric.endswith("_rmse_to_gt"):
        return 0.0
    return float("nan")


def build_metrics_table(
    *,
    dm_store: dict[str, list[float]],
    phys_store: dict[str, list[float]],
    gt_store: dict[str, list[float]],
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for metric in EVAL_METRICS:
        dm_mean = _mean_from_store(dm_store, metric)
        phys_mean = _mean_from_store(phys_store, metric)
        gt_ref = _gt_reference(metric, gt_store)
        rows.append(
            {
                "metric": metric,
                "gt_reference": float(gt_ref),
                "dm_mean": float(dm_mean),
                "physdm_mean": float(phys_mean),
            }
        )
    return rows


def infer_total_B_from_split(split_path: str) -> int:
    if not split_path or not os.path.exists(split_path):
        raise FileNotFoundError(f"Could not infer B: split file not found: {split_path}")

    z = np.load(split_path)
    arrays = []
    for k in z.files:
        arr = np.asarray(z[k])
        if arr.ndim == 1 and arr.size > 0 and np.issubdtype(arr.dtype, np.integer):
            arrays.append(arr.astype(np.int64))

    if not arrays:
        raise RuntimeError(f"No integer split arrays found in {split_path}. Keys: {list(z.files)}")

    merged = np.concatenate(arrays, axis=0)
    total_from_max = int(merged.max()) + 1
    total_from_sum = int(sum(len(a) for a in arrays))
    return max(total_from_max, total_from_sum)


def load_split_indices(split_path: str | None, split: str, total_B: int) -> np.ndarray:
    split = str(split).lower()

    if split == "all":
        return np.arange(total_B, dtype=np.int64)

    if split_path is None or not os.path.exists(split_path):
        return np.arange(total_B, dtype=np.int64)

    z = np.load(split_path)
    candidates = [split, f"{split}_idx", f"{split}_indices"]
    for key in candidates:
        if key in z:
            return np.asarray(z[key], dtype=np.int64).reshape(-1)

    raise KeyError(f"Split '{split}' not found in {split_path}. Available keys: {list(z.files)}")


def select_indices(indices: np.ndarray, num_seq: int, seq_offset: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if seq_offset < 0:
        raise ValueError("seq_offset must be >= 0")
    if seq_offset >= len(indices):
        raise ValueError(f"seq_offset={seq_offset} out of range for {len(indices)} available indices")
    if num_seq <= 0:
        return indices[seq_offset:]
    return indices[seq_offset: seq_offset + num_seq]


# -----------------------------------------------------------------------------
# Heat-specific helpers
# -----------------------------------------------------------------------------


def _ensure_hw(arr: np.ndarray, H: int, W: int, name: str) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.shape == (H, W):
        return arr
    if arr.shape == (W, H):
        return arr.T
    if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[1:] == (H, W):
        return arr[0]
    raise ValueError(f"{name} shape {arr.shape} incompatible with expected {(H, W)}")


def _ensure_flux_faces_tchw(flux4: np.ndarray) -> np.ndarray:
    flux4 = np.asarray(flux4, dtype=np.float32)
    if flux4.ndim != 4 or flux4.shape[1] != 4:
        raise ValueError(f"Expected face flux shape (T,4,H,W), got {flux4.shape}")
    return flux4


def flux4_to_center_qx_qy(flux4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flux4 = _ensure_flux_faces_tchw(flux4)
    qx = 0.5 * (flux4[:, 0] + flux4[:, 1])
    qy = 0.5 * (flux4[:, 2] + flux4[:, 3])
    return np.asarray(qx, dtype=np.float64), np.asarray(qy, dtype=np.float64)


def _extract_saved_source_profile(params: dict, T: int) -> np.ndarray | None:
    for key in ("_a_out", "a_out", "source_profile", "source_time_profile"):
        if key in params and params[key] is not None:
            a = np.asarray(params[key], dtype=np.float32).reshape(-1)
            if a.shape[0] != T:
                raise ValueError(f"Saved source profile '{key}' has length {a.shape[0]}, expected T={T}")
            return a
    return None


def _extract_normalized_source_blob(params: dict, H: int, W: int) -> np.ndarray | None:
    for key in ("_source_blob", "source_blob", "blob_norm"):
        if key in params and params[key] is not None:
            return _ensure_hw(params[key], H, W, key)

    if "blob_mask" in params and params["blob_mask"] is not None:
        blob_mask = _ensure_hw(params["blob_mask"], H, W, "blob_mask")
        s = float(blob_mask.sum())
        if s <= 0.0:
            raise ValueError("blob_mask exists but has zero mass")
        return (blob_mask / s).astype(np.float32)

    return None


def _build_saved_source_sequence_from_params(
    params: dict,
    T: int,
    H: int,
    W: int,
) -> np.ndarray | None:
    source_power = float(params.get("source_power", 0.0))
    if abs(source_power) < 1e-12:
        return None

    a_out = _extract_saved_source_profile(params, T)
    blob = _extract_normalized_source_blob(params, H, W)

    if a_out is None:
        raise KeyError("Missing saved source profile metadata for nonzero source_power")
    if blob is None:
        raise KeyError("Missing source blob metadata for nonzero source_power")

    return (source_power * a_out[:, None, None] * blob[None, :, :]).astype(np.float32)


def reconstruct_temperature_from_faces(
    *,
    flux_faces: np.ndarray,
    T0: np.ndarray,
    dt: float,
    dx: float,
    source_seq: np.ndarray | None,
) -> np.ndarray:
    flux_faces = _ensure_flux_faces_tchw(flux_faces)
    T_steps, _, H, W = flux_faces.shape

    T0 = _ensure_hw(T0, H, W, "T0")
    source_arg = None
    if source_seq is not None:
        source_arg = np.asarray(source_seq, dtype=np.float32)
        if source_arg.shape != (T_steps, H, W):
            raise ValueError(f"source_seq shape {source_arg.shape} incompatible with expected {(T_steps, H, W)}")

    recon = reconstruct_from_flux_faces(
        flux_faces=flux_faces,
        T0=T0,
        dt=float(dt),
        dx=float(dx),
        source=source_arg,
        bc="neumann",
    )  # (T,3,H,W)
    return np.asarray(recon[:, 0], dtype=np.float64)


def generate_heat_pair(
    *,
    bundle,
    corrector_bundle,
    params: dict,
    steps: int,
    rho: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    flux_dm_4 = _ensure_flux_faces_tchw(
        generate_synthetic_heat_flux(
            bundle=bundle,
            params=params,
            steps=int(steps),
            rho=float(rho),
            seed=int(seed),
        )
    )

    cond_np = build_cond_from_params(params, bundle.T, bundle.H, bundle.W)
    cond = {
        "maps": cond_np["maps"].unsqueeze(0).to(bundle.device),
        "vec": cond_np["vec"].unsqueeze(0).to(bundle.device),
    }

    with torch.no_grad():
        flux_dm_t = (
            torch.from_numpy(flux_dm_4)
            .permute(1, 0, 2, 3)
            .unsqueeze(0)
            .to(bundle.device)
            .float()
        )
        flux_phys_t = corrector_bundle.model(flux_dm_t, cond)
        flux_phys_4 = (
            flux_phys_t[0]
            .detach()
            .cpu()
            .numpy()
            .transpose(1, 0, 2, 3)
            .astype(np.float32)
        )

    flux_phys_4 = _ensure_flux_faces_tchw(flux_phys_4)
    return flux_dm_4, flux_phys_4


def array_mse_r2_metrics(pred: np.ndarray, gt: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_mse_to_gt": mse(pred, gt),
        f"{prefix}_r2_to_gt": r2_score(pred, gt),
    }


def array_mse_metric(pred: np.ndarray, gt: np.ndarray, prefix: str) -> dict[str, float]:
    return {f"{prefix}_mse_to_gt": mse(pred, gt)}


def divergence_center(qx: np.ndarray, qy: np.ndarray, dx: float) -> np.ndarray:
    dqx_dx = np.gradient(np.asarray(qx, dtype=np.float64), float(dx), axis=-1, edge_order=2)
    dqy_dy = np.gradient(np.asarray(qy, dtype=np.float64), float(dx), axis=-2, edge_order=2)
    return dqx_dx + dqy_dy


def fourier_residual_metrics(
    *,
    T_seq: np.ndarray,
    qx_seq: np.ndarray,
    qy_seq: np.ndarray,
    k_map: np.ndarray,
    dx: float,
) -> dict[str, float]:
    T_seq = np.asarray(T_seq, dtype=np.float64)
    qx_seq = np.asarray(qx_seq, dtype=np.float64)
    qy_seq = np.asarray(qy_seq, dtype=np.float64)
    k_map = np.asarray(k_map, dtype=np.float64)

    dT_dx = np.gradient(T_seq, float(dx), axis=-1, edge_order=2)
    dT_dy = np.gradient(T_seq, float(dx), axis=-2, edge_order=2)

    res_x = qx_seq + k_map[None, :, :] * dT_dx
    res_y = qy_seq + k_map[None, :, :] * dT_dy
    mag = np.sqrt(res_x ** 2 + res_y ** 2)

    return {
        "fourier_l1": float(np.mean(np.abs(mag))),
        "fourier_rmse": float(np.sqrt(np.mean(mag ** 2))),
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct Heat fidelity evaluation on cached split data with online DM/Corrector sampling.")
    ap.add_argument("--dm-ckpt", type=str, required=True)
    ap.add_argument("--corrector-ckpt", type=str, required=True)
    ap.add_argument("--data-root", type=str, default="data/heat_conduction")
    ap.add_argument("--B", type=int, default=0, help="Optional override for total cached dataset size")
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--num-seq", type=int, default=30)
    ap.add_argument("--seq-offset", type=int, default=0)
    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    ap.add_argument("--dm-steps", type=int, default=80)
    ap.add_argument("--dm-rho", type=float, default=7.0)
    ap.add_argument("--save-every", type=int, default=1)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-dir", type=str, required=True)

    # Only used if cache is missing and needs generation
    ap.add_argument("--generation-chunk-size", type=int, default=32)

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    bundle = load_heat_dm_bundle(args.dm_ckpt, device)
    corrector_bundle = load_heat_corrector_bundle(args.corrector_ckpt, device)

    split_path = bundle.split_path
    if args.B > 0:
        B_total = int(args.B)
    else:
        B_total = infer_total_B_from_split(split_path)

    raw_flux, raw_T, params_list = load_or_generate_heat_flux(
        H=int(bundle.H),
        W=int(bundle.W),
        T=int(bundle.T),
        B=B_total,
        data_root=args.data_root,
        include_T=True,
        save_every=int(args.save_every),
        seed=0,
        generation_chunk_size=int(args.generation_chunk_size),
    )

    split_indices = load_split_indices(split_path, args.split, B_total)
    selected_indices = select_indices(split_indices, int(args.num_seq), int(args.seq_offset))
    seeds = parse_int_list(args.seeds)

    rows: list[dict[str, Any]] = []

    gt_store: dict[str, list[float]] = {}
    dm_store: dict[str, list[float]] = {}
    phys_store: dict[str, list[float]] = {}

    print(f"[info] selected {len(selected_indices)} sequence(s) from split='{args.split}' with seeds={seeds}")

    for seq_i, real_idx in enumerate(selected_indices, start=1):
        real_idx = int(real_idx)

        params = params_list[real_idx]
        flux_real_4 = _ensure_flux_faces_tchw(np.asarray(raw_flux[real_idx], dtype=np.float32))
        T_real = np.asarray(raw_T[real_idx, :, 0], dtype=np.float64)

        dt = float(params.get("dt_saved", params.get("dt", 1.0)))
        dx = float(params.get("dx", 1.0))
        T0 = _ensure_hw(params["temp"], bundle.H, bundle.W, "temp")
        source_seq = _build_saved_source_sequence_from_params(
            params=params,
            T=int(bundle.T),
            H=int(bundle.H),
            W=int(bundle.W),
        )
        k_map = np.asarray(params["k"], dtype=np.float64)

        qx_real, qy_real = flux4_to_center_qx_qy(flux_real_4)
        T_real_recon = reconstruct_temperature_from_faces(
            flux_faces=flux_real_4,
            T0=T0,
            dt=dt,
            dx=dx,
            source_seq=source_seq,
        )

        gt_metrics = {}
        gt_metrics.update(fourier_residual_metrics(T_seq=T_real_recon, qx_seq=qx_real, qy_seq=qy_real, k_map=k_map, dx=dx))

        for k, v in gt_metrics.items():
            gt_store.setdefault(k, []).append(float(v))

        div_real = divergence_center(qx_real, qy_real, dx)

        for seed in seeds:
            flux_dm_4, flux_phys_4 = generate_heat_pair(
                bundle=bundle,
                corrector_bundle=corrector_bundle,
                params=params,
                steps=int(args.dm_steps),
                rho=float(args.dm_rho),
                seed=int(seed),
            )

            qx_dm, qy_dm = flux4_to_center_qx_qy(flux_dm_4)
            qx_phys, qy_phys = flux4_to_center_qx_qy(flux_phys_4)

            T_dm = reconstruct_temperature_from_faces(
                flux_faces=flux_dm_4,
                T0=T0,
                dt=dt,
                dx=dx,
                source_seq=source_seq,
            )
            T_phys = reconstruct_temperature_from_faces(
                flux_faces=flux_phys_4,
                T0=T0,
                dt=dt,
                dx=dx,
                source_seq=source_seq,
            )

            div_dm = divergence_center(qx_dm, qy_dm, dx)
            div_phys = divergence_center(qx_phys, qy_phys, dx)

            dm_metrics = {}
            dm_metrics.update(array_mse_r2_metrics(flux_dm_4, flux_real_4, "flux"))
            dm_metrics.update(
                array_mse_r2_metrics(
                    np.stack([qx_dm, qy_dm], axis=1),
                    np.stack([qx_real, qy_real], axis=1),
                    "q",
                )
            )
            dm_metrics.update(array_mse_r2_metrics(T_dm[:, None], T_real[:, None], "temp_recon"))
            dm_metrics.update(array_mse_metric(div_dm[:, None], div_real[:, None], "divq"))
            dm_metrics.update(fourier_residual_metrics(T_seq=T_dm, qx_seq=qx_dm, qy_seq=qy_dm, k_map=k_map, dx=dx))

            phys_metrics = {}
            phys_metrics.update(array_mse_r2_metrics(flux_phys_4, flux_real_4, "flux"))
            phys_metrics.update(
                array_mse_r2_metrics(
                    np.stack([qx_phys, qy_phys], axis=1),
                    np.stack([qx_real, qy_real], axis=1),
                    "q",
                )
            )
            phys_metrics.update(array_mse_r2_metrics(T_phys[:, None], T_real[:, None], "temp_recon"))
            phys_metrics.update(array_mse_metric(div_phys[:, None], div_real[:, None], "divq"))
            phys_metrics.update(fourier_residual_metrics(T_seq=T_phys, qx_seq=qx_phys, qy_seq=qy_phys, k_map=k_map, dx=dx))

            for k, v in dm_metrics.items():
                dm_store.setdefault(k, []).append(float(v))
            for k, v in phys_metrics.items():
                phys_store.setdefault(k, []).append(float(v))

            row = {
                "real_index": real_idx,
                "seed": int(seed),
                "dx": dx,
                "dt": dt,
            }
            for k, v in gt_metrics.items():
                row[f"gt_{k}"] = float(v)
            for k, v in dm_metrics.items():
                row[f"dm_{k}"] = float(v)
            for k, v in phys_metrics.items():
                row[f"physdm_{k}"] = float(v)

            rows.append(row)

        print(f"[info] processed {seq_i}/{len(selected_indices)} real_index={real_idx}")

    csv_path = os.path.join(args.out_dir, "per_run_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = sorted({k for row in rows for k in row.keys()})
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    all_metric_names = sorted(set(dm_store.keys()).intersection(phys_store.keys()))
    higher_better = {k for k in all_metric_names if ("corr" in k or "r2" in k)}
    improvements: dict[str, dict[str, float]] = {}

    for metric_name in all_metric_names:
        dm_vals = np.asarray(dm_store[metric_name], dtype=np.float64)
        phys_vals = np.asarray(phys_store[metric_name], dtype=np.float64)

        valid = np.isfinite(dm_vals) & np.isfinite(phys_vals)
        dm_vals = dm_vals[valid]
        phys_vals = phys_vals[valid]
        if dm_vals.size == 0:
            continue

        if metric_name in higher_better:
            better = phys_vals > dm_vals
            delta = phys_vals - dm_vals
        else:
            better = phys_vals < dm_vals
            delta = dm_vals - phys_vals

        improvements[metric_name] = {
            "count_better": int(np.sum(better)),
            "fraction_better": float(np.mean(better)),
            "mean_improvement": float(np.mean(delta)),
            "median_improvement": float(np.median(delta)),
        }

    summary = {
        "num_selected_sequences": int(len(selected_indices)),
        "seeds": [int(s) for s in seeds],
        "num_total_runs": int(len(rows)),
        "selected_real_indices": [int(i) for i in selected_indices.tolist()],
        "dm": {k: summarize(v) for k, v in dm_store.items()},
        "physdm": {k: summarize(v) for k, v in phys_store.items()},
        "gt_checks": {k: summarize(v) for k, v in gt_store.items()},
        "improvements": improvements,
        "notes": {
            "representation": "4 face-flux channels (qx_p, qx_m, qy_p, qy_m)",
            "temperature": "reconstructed from flux faces using reconstruct_from_flux_faces",
            "physics_checks": [
                "flux fidelity to GT",
                "center qx/qy fidelity to GT",
                "reconstructed temperature fidelity to GT",
                "divergence-of-q fidelity to GT",
                "Fourier-law residual q + k grad(T)",
            ],
            "important_detail": (
                "This uses the exact HC corrector inference pattern you pasted: "
                "flux_phys_t = corrector_bundle.model(flux_dm_t, cond)"
            ),
        },
    }

    summary_path = os.path.join(args.out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    metric_rows = build_metrics_table(dm_store=dm_store, phys_store=phys_store, gt_store=gt_store)
    metrics_path = os.path.join(args.out_dir, "metrics.csv")
    with open(metrics_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "gt_reference", "dm_mean", "physdm_mean"])
        writer.writeheader()
        writer.writerows(metric_rows)
    print(f"[done] wrote {metrics_path}")

    print(f"[done] wrote {csv_path}")
    print(f"[done] wrote {summary_path}")


if __name__ == "__main__":
    main()