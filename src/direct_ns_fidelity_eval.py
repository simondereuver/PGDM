from __future__ import annotations

import argparse
import csv
import json
import os
from typing import Any

import numpy as np
import torch

from src.SR.ns_utils.ns_dm_utils import load_dm_bundle
from src.SR.ns_utils.ns_corrector_utils import (
    load_corrector_bundle,
    generate_synthetic_packed_sequence_pair,
)
from src.data.ns_dataloader import (
    load_or_generate_ns_data,
    build_cond_from_params_ns,
)
from src.data.ns_face_packing import pack_uv_faces_p_valid_mask_from_obstacle_mask
from src.diffusion.physics_loss.ns_loss import (
    unpack_native_canvas,
    faces_to_centers_torch,
    div_mac_torch,
    grad_x_center,
    grad_y_center,
    laplace_center,
    center_obstacle_mask_to_face_solid_masks_torch,
    masked_mean_sq,
)


EVAL_METRICS = [
    "mse_to_gt",
    "loss_div",
    "loss_mom",
    "loss_bc",
    "loss_p_gauge",
    "loss_p_solid",
    "solid_face_vel_abs_mean",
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


def flatten_masked(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if x.ndim != 4 or mask.ndim != 3:
        raise ValueError(f"Expected x=(T,C,H,W), mask=(C,H,W), got {x.shape}, {mask.shape}")
    return x[:, mask].reshape(-1)


def masked_mse(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    da = flatten_masked(a, mask)
    db = flatten_masked(b, mask)
    return float(np.mean((da - db) ** 2))


def masked_mse_metric(pred: np.ndarray, gt: np.ndarray, valid_mask: np.ndarray) -> dict[str, float]:
    return {"mse_to_gt": masked_mse(pred, gt, valid_mask)}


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
# NS-specific helpers
# -----------------------------------------------------------------------------


def as_field_tensor(seq_tchw: np.ndarray, device: torch.device) -> torch.Tensor:
    x = np.array(seq_tchw, dtype=np.float32, copy=True)
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"Expected seq (T,3,Hp,Wp), got {x.shape}")
    return torch.from_numpy(x).permute(1, 0, 2, 3).unsqueeze(0).to(device).float()

def build_eval_cond(
    *,
    params: dict,
    mask_1hw: np.ndarray,
    sdf_1hw: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    base = build_cond_from_params_ns(params, mask=mask_1hw, sdf=sdf_1hw)

    mu = float(params.get("sampled_mu", params.get("mu", 1.0e-3)))
    rho = float(params.get("sampled_rho", params.get("rho", 1.0)))

    mask_np = np.array(mask_1hw, dtype=np.float32, copy=True)
    sdf_np = np.array(sdf_1hw, dtype=np.float32, copy=True)

    cond = {
        "maps": base["maps"].unsqueeze(0).to(device),
        "vec": base["vec"].unsqueeze(0).to(device),
        "raw_mask": torch.from_numpy(mask_np).unsqueeze(0).to(device),
        "raw_sdf": torch.from_numpy(sdf_np).unsqueeze(0).to(device),
        "orig_mu": torch.tensor([mu], dtype=torch.float32, device=device),
        "orig_rho": torch.tensor([rho], dtype=torch.float32, device=device),
    }
    return cond


def solid_face_masks_np(mask_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask_c = np.asarray(mask_c, dtype=bool)
    H, W = mask_c.shape

    solid_u = np.zeros((H, W + 1), dtype=bool)
    solid_v = np.zeros((H + 1, W), dtype=bool)

    if W > 1:
        solid_u[:, 1:W] = mask_c[:, :-1] | mask_c[:, 1:]
    solid_u[:, 0] = mask_c[:, 0]
    solid_u[:, W] = mask_c[:, W - 1]

    if H > 1:
        solid_v[1:H, :] = mask_c[:-1, :] | mask_c[1:, :]
    solid_v[0, :] = mask_c[0, :]
    solid_v[H, :] = mask_c[H - 1, :]

    return solid_u, solid_v


def interpretable_mac_metrics(
    seq_tchw: np.ndarray,
    *,
    obstacle_mask_hw: np.ndarray,
    H: int,
    W: int,
    dx: float,
    dy: float,
) -> dict[str, float]:
    x = np.asarray(seq_tchw, dtype=np.float64)
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"Expected seq (T,3,Hp,Wp), got {x.shape}")

    u = x[:, 0, :H, : W + 1]
    v = x[:, 1, : H + 1, :W]

    solid_u, solid_v = solid_face_masks_np(obstacle_mask_hw)
    solid_face_vals = np.concatenate(
        [
            np.abs(u[:, solid_u]).reshape(-1),
            np.abs(v[:, solid_v]).reshape(-1),
        ],
        axis=0,
    )
    if solid_face_vals.size == 0:
        solid_face_mean = float("nan")
    else:
        solid_face_mean = float(solid_face_vals.mean())

    return {
        "solid_face_vel_abs_mean": solid_face_mean,
    }


def physics_loss_like_metrics(
    field_phys: torch.Tensor,
    cond: dict[str, torch.Tensor],
    *,
    dx: float,
    dy: float,
    dt_frame: float,
    inflow_map_channel: int = 4,
    obs_margin_cells: float = 1.5,
) -> dict[str, float]:
    """
    Same spirit as compute_ns_physics_terms(...), but aligned with your current
    build_cond_from_params_ns channel order, where inflow_profile is channel 4.
    """
    field_phys = field_phys.float()

    raw_mask = cond["raw_mask"].float()
    raw_sdf = cond["raw_sdf"].float()
    maps = cond["maps"].float()
    mu = cond["orig_mu"].float()
    rho = cond["orig_rho"].float()

    bsz = field_phys.shape[0]
    h = raw_mask.shape[-2]
    w = raw_mask.shape[-1]
    t = field_phys.shape[2]

    u, v, p = unpack_native_canvas(field_phys, H=h, W=w)

    fluid = ~raw_mask[:, 0].bool()
    sdf = raw_sdf[:, 0]

    div = div_mac_torch(u, v, dx=dx, dy=dy)
    div_mask = fluid[:, None, :, :].expand(-1, t, -1, -1)
    loss_div = masked_mean_sq(div, div_mask)

    uc, vc = faces_to_centers_torch(u, v)

    if t >= 3:
        uc_mid = uc[:, 1:-1]
        vc_mid = vc[:, 1:-1]
        p_mid = p[:, 1:-1]

        du_dt = (uc[:, 2:] - uc[:, :-2]) / (2.0 * float(dt_frame))
        dv_dt = (vc[:, 2:] - vc[:, :-2]) / (2.0 * float(dt_frame))

        dudx = grad_x_center(uc_mid, dx)
        dudy = grad_y_center(uc_mid, dy)
        dvdx = grad_x_center(vc_mid, dx)
        dvdy = grad_y_center(vc_mid, dy)

        dpdx = grad_x_center(p_mid, dx)
        dpdy = grad_y_center(p_mid, dy)

        lap_u = laplace_center(uc_mid, dx, dy)
        lap_v = laplace_center(vc_mid, dx, dy)

        rho_b = rho.view(bsz, 1, 1, 1).clamp_min(1e-12)
        nu_b = (mu / rho.clamp_min(1e-12)).view(bsz, 1, 1, 1)

        res_u = du_dt + uc_mid * dudx + vc_mid * dudy + dpdx / rho_b - nu_b * lap_u
        res_v = dv_dt + uc_mid * dvdx + vc_mid * dvdy + dpdy / rho_b - nu_b * lap_v

        interior = torch.zeros((bsz, h, w), dtype=torch.bool, device=field_phys.device)
        if h > 2 and w > 2:
            interior[:, 1:-1, 1:-1] = True

        sdf_margin = float(obs_margin_cells) * max(float(dx), float(dy))
        safe_center = fluid & interior & (sdf > sdf_margin)
        safe_center_t = safe_center[:, None, :, :].expand(-1, t - 2, -1, -1)

        loss_mom_u = masked_mean_sq(res_u, safe_center_t)
        loss_mom_v = masked_mean_sq(res_v, safe_center_t)
        loss_mom = 0.5 * (loss_mom_u + loss_mom_v)
    else:
        loss_mom = field_phys.new_zeros(())

    # IMPORTANT: inflow profile is channel 4 in build_cond_from_params_ns
    inflow_profile = maps[:, int(inflow_map_channel), :, 0].clone()
    if inflow_profile.shape[1] >= 1:
        inflow_profile[:, 0] = 0.0
        inflow_profile[:, -1] = 0.0

    inflow_target_u = inflow_profile[:, None, :]
    loss_bc_inflow_u = torch.mean((u[:, :, :, 0] - inflow_target_u) ** 2)
    loss_bc_inflow_v = torch.mean(v[:, :, :, 0] ** 2)

    loss_bc_walls = 0.25 * (
        torch.mean(u[:, :, 0, :] ** 2)
        + torch.mean(u[:, :, -1, :] ** 2)
        + torch.mean(v[:, :, 0, :] ** 2)
        + torch.mean(v[:, :, -1, :] ** 2)
    )

    solid_u, solid_v = center_obstacle_mask_to_face_solid_masks_torch(raw_mask[:, 0].bool())
    solid_u_t = solid_u[:, None, :, :].expand(-1, t, -1, -1)
    solid_v_t = solid_v[:, None, :, :].expand(-1, t, -1, -1)

    loss_bc_obstacle_u = masked_mean_sq(u, solid_u_t)
    loss_bc_obstacle_v = masked_mean_sq(v, solid_v_t)

    loss_bc = (
        loss_bc_inflow_u
        + loss_bc_inflow_v
        + loss_bc_walls
        + loss_bc_obstacle_u
        + loss_bc_obstacle_v
    ) / 5.0

    fluid_t = fluid[:, None, :, :].expand(-1, t, -1, -1).to(dtype=p.dtype)
    fluid_count = fluid_t.sum(dim=(-2, -1)).clamp_min(1.0)
    p_mean = (p * fluid_t).sum(dim=(-2, -1)) / fluid_count
    loss_p_gauge = torch.mean(p_mean ** 2)

    solid_t = raw_mask[:, 0].bool()[:, None, :, :].expand(-1, t, -1, -1)
    loss_p_solid = masked_mean_sq(p, solid_t)

    return {
        "loss_div": float(loss_div.item()),
        "loss_mom": float(loss_mom.item()),
        "loss_bc": float(loss_bc.item()),
        "loss_p_gauge": float(loss_p_gauge.item()),
        "loss_p_solid": float(loss_p_solid.item()),
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct NS fidelity evaluation on cached split data with online DM/Corrector sampling.")
    ap.add_argument("--dm-ckpt", type=str, required=True)
    ap.add_argument("--corrector-ckpt", type=str, required=True)
    ap.add_argument("--data-root", type=str, default="data/ns2d")
    ap.add_argument("--cache-name", type=str, default="")
    ap.add_argument("--B", type=int, default=0, help="Optional override for total cached dataset size")
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--num-seq", type=int, default=30)
    ap.add_argument("--seq-offset", type=int, default=0)
    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    ap.add_argument("--dm-steps", type=int, default=80)
    ap.add_argument("--dm-rho", type=float, default=7.0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-dir", type=str, required=True)

    # Optional overrides if cache metadata is not fully in checkpoint
    ap.add_argument("--face-pack-pad-to-h", type=int, default=0)
    ap.add_argument("--face-pack-pad-to-w", type=int, default=0)
    ap.add_argument("--face-pack-pad-multiple", type=int, default=0)

    # Only used if cache is missing and needs generation
    ap.add_argument("--generation-chunk-size", type=int, default=16)
    ap.add_argument("--generation-seed", type=int, default=0)
    ap.add_argument("--use-multiprocessing", action="store_true", default=True)
    ap.add_argument("--mp-workers", type=int, default=4)

    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    dm_bundle = load_dm_bundle(args.dm_ckpt, device)
    corrector_bundle = load_corrector_bundle(args.corrector_ckpt, device)

    if str(dm_bundle.field_kind).lower() != "uv_faces_p":
        raise ValueError(
            f"This evaluator expects field_kind='uv_faces_p'. "
            f"Got '{dm_bundle.field_kind}' from checkpoint."
        )

    cache_name = str(args.cache_name).strip() or str(dm_bundle.cache_name).strip()
    if not cache_name:
        raise ValueError("Could not resolve cache_name from --cache-name or DM checkpoint metadata")

    split_path = dm_bundle.split_path
    if args.B > 0:
        B_total = int(args.B)
    else:
        B_total = infer_total_B_from_split(split_path)

    if args.face_pack_pad_to_h > 0 and args.face_pack_pad_to_w > 0:
        face_pack_pad_to_hw = (int(args.face_pack_pad_to_h), int(args.face_pack_pad_to_w))
    else:
        face_pack_pad_to_hw = dm_bundle.face_pack_pad_to_hw

    face_pack_pad_multiple = int(args.face_pack_pad_multiple) if int(args.face_pack_pad_multiple) > 0 else dm_bundle.face_pack_pad_multiple

    raw_x, raw_mask, raw_sdf, params_list = load_or_generate_ns_data(
        data_root=args.data_root,
        B=B_total,
        T=int(dm_bundle.T),
        H=int(dm_bundle.H),
        W=int(dm_bundle.W),
        cache_name=cache_name,
        field_kind="uv_faces_p",
        face_pack_pad_to_hw=face_pack_pad_to_hw,
        face_pack_pad_multiple=face_pack_pad_multiple,
        generation_chunk_size=int(args.generation_chunk_size),
        seed=int(args.generation_seed),
        use_multiprocessing=bool(args.use_multiprocessing),
        mp_workers=int(args.mp_workers),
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
        gt_packed = np.asarray(raw_x[real_idx], dtype=np.float32)        # (T,3,Hp,Wp)
        mask_1hw = np.asarray(raw_mask[real_idx], dtype=np.float32)      # (1,H,W)
        sdf_1hw = np.asarray(raw_sdf[real_idx], dtype=np.float32)        # (1,H,W)

        H = int(dm_bundle.H)
        W = int(dm_bundle.W)
        dx = float(params.get("dx", 1.0))
        dy = float(params.get("dy", dx))
        dt_frame = float(params.get("dt_frame", params.get("dt_saved", params.get("dt", 1.0))))

        obstacle_mask_hw = mask_1hw[0].astype(bool)

        packed_valid_mask = pack_uv_faces_p_valid_mask_from_obstacle_mask(
            obstacle_mask_hw,
            pad_to_hw=face_pack_pad_to_hw,
            pad_multiple=face_pack_pad_multiple,
            dtype=np.float32,
        ).astype(bool)

        cond_eval = build_eval_cond(
            params=params,
            mask_1hw=mask_1hw,
            sdf_1hw=sdf_1hw,
            device=device,
        )

        gt_field_t = as_field_tensor(gt_packed, device)
        with torch.no_grad():
            gt_metrics = {}
            gt_metrics.update(
                physics_loss_like_metrics(
                    gt_field_t,
                    cond_eval,
                    dx=dx,
                    dy=dy,
                    dt_frame=dt_frame,
                    inflow_map_channel=4,
                )
            )
            gt_metrics.update(
                interpretable_mac_metrics(
                    gt_packed,
                    obstacle_mask_hw=obstacle_mask_hw,
                    H=H,
                    W=W,
                    dx=dx,
                    dy=dy,
                )
            )

        for k, v in gt_metrics.items():
            gt_store.setdefault(k, []).append(float(v))

        for seed in seeds:
            dm_packed, phys_packed = generate_synthetic_packed_sequence_pair(
                bundle=dm_bundle,
                corrector_bundle=corrector_bundle,
                params=params,
                mask=mask_1hw,
                sdf=sdf_1hw,
                steps=int(args.dm_steps),
                rho=float(args.dm_rho),
                seed=int(seed),
            )

            dm_metrics = {}
            dm_metrics.update(masked_mse_metric(dm_packed, gt_packed, packed_valid_mask))

            phys_metrics = {}
            phys_metrics.update(masked_mse_metric(phys_packed, gt_packed, packed_valid_mask))

            dm_field_t = as_field_tensor(dm_packed, device)
            phys_field_t = as_field_tensor(phys_packed, device)

            with torch.no_grad():
                dm_metrics.update(
                    physics_loss_like_metrics(
                        dm_field_t,
                        cond_eval,
                        dx=dx,
                        dy=dy,
                        dt_frame=dt_frame,
                        inflow_map_channel=4,
                    )
                )
                dm_metrics.update(
                    interpretable_mac_metrics(
                        dm_packed,
                        obstacle_mask_hw=obstacle_mask_hw,
                        H=H,
                        W=W,
                        dx=dx,
                        dy=dy,
                    )
                )

                phys_metrics.update(
                    physics_loss_like_metrics(
                        phys_field_t,
                        cond_eval,
                        dx=dx,
                        dy=dy,
                        dt_frame=dt_frame,
                        inflow_map_channel=4,
                    )
                )
                phys_metrics.update(
                    interpretable_mac_metrics(
                        phys_packed,
                        obstacle_mask_hw=obstacle_mask_hw,
                        H=H,
                        W=W,
                        dx=dx,
                        dy=dy,
                    )
                )

            for k, v in dm_metrics.items():
                dm_store.setdefault(k, []).append(float(v))
            for k, v in phys_metrics.items():
                phys_store.setdefault(k, []).append(float(v))

            row = {
                "real_index": real_idx,
                "seed": int(seed),
                "dx": dx,
                "dy": dy,
                "dt_frame": dt_frame,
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
        "gt_physics": {k: summarize(v) for k, v in gt_store.items()},
        "improvements": improvements,
        "notes": {
            "representation": "uv_faces_p packed MAC field on shared canvas",
            "similarity_metric": "masked MSE on valid packed entries (padding excluded)",
            "physics_loss_like_metrics": "aligned to your solver/corrector conventions",
            "important_detail": (
                "I did not call compute_ns_physics_terms directly for BC metrics because "
                "your pasted build_cond_from_params_ns puts inflow_profile at map channel 4, "
                "while compute_ns_physics_terms reads channel 2."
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