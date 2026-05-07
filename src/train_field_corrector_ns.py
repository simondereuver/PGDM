from __future__ import annotations

import argparse
import os
import pickle
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.corrector.corrector_cache_ns_dataset import CorrectorCacheNSDataset
from src.corrector.ns_field_corrector import NSFieldCorrector3D, NSFieldCorrectorConfig
from src.diffusion.physics_loss.ns_loss import (
    combine_physics_terms,
    compute_ns_physics_terms,
    compute_ns_spectral_loss,
    compute_sr_amplitude_calibration_loss,
    compute_sr_coefficient_loss,
    compute_sr_correlation_loss,
    compute_sr_feature_loss,
    masked_mse,
)


@torch.no_grad()
def evaluate(
    model: NSFieldCorrector3D,
    loader: DataLoader,
    *,
    device: torch.device,
    amp_enabled: bool,
    dx: float,
    dy: float,
    dt_frame: float,
    sr_target_eq: str,
    obs_margin_cells: float,
    w_sup: float,
    w_phys: float,
    w_feat: float,
    w_spec: float,
    w_calib: float,
    w_coef: float,
    w_corr: float,
    w_calib_x0: float,
    w_calib_x1: float,
    w_calib_x2: float,
    w_calib_x3: float,
    w_coef_c: float,
    w_coef_x0: float,
    w_coef_x1: float,
    w_coef_x2: float,
    w_coef_x3: float,
    coef_ridge: float,
    w_corr_x0: float,
    w_corr_x1: float,
    w_corr_x2: float,
    w_corr_x3: float,
    w_div: float,
    w_mom: float,
    w_bc: float,
    w_p_gauge: float,
    w_p_solid: float,
    max_batches: int = 32,
):
    model.eval()

    use_sup = float(w_sup) != 0.0
    use_phys = float(w_phys) != 0.0
    use_feat = float(w_feat) != 0.0
    use_spec = float(w_spec) != 0.0
    use_calib = float(w_calib) != 0.0
    use_coef = float(w_coef) != 0.0
    use_corr = float(w_corr) != 0.0

    sums = {
        "loss": 0.0,
        "sup": 0.0,
        "phys": 0.0,
        "feat": 0.0,
        "feat_x0": 0.0,
        "feat_x1": 0.0,
        "feat_x2": 0.0,
        "feat_x3": 0.0,
        "spec": 0.0,
        "spec_x0": 0.0,
        "spec_x1": 0.0,
        "spec_x2": 0.0,
        "spec_x3": 0.0,
        "spec_rhs": 0.0,
        "calib": 0.0,
        "calib_x0": 0.0,
        "calib_x1": 0.0,
        "calib_x2": 0.0,
        "calib_x3": 0.0,
        "coef": 0.0,
        "coef_c": 0.0,
        "coef_x0": 0.0,
        "coef_x1": 0.0,
        "coef_x2": 0.0,
        "coef_x3": 0.0,
        "corr": 0.0,
        "corr_x0": 0.0,
        "corr_x1": 0.0,
        "corr_x2": 0.0,
        "corr_x3": 0.0,
        "div": 0.0,
        "mom": 0.0,
        "bc": 0.0,
        "p_gauge": 0.0,
        "p_solid": 0.0,
    }
    n = 0

    def amp_context():
        return torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else nullcontext()

    for bidx, batch in enumerate(loader):
        if bidx >= max_batches:
            break

        field_pred_phys, field_gt_phys, cond, valid_mask = batch
        field_pred_phys = field_pred_phys.to(device, non_blocking=True)
        field_gt_phys = field_gt_phys.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)
        cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

        with amp_context():
            field_corr_phys = model(field_pred_phys, cond)
        field_corr_phys = field_corr_phys.float()

        z = field_corr_phys.new_zeros(())
        sup = masked_mse(field_corr_phys, field_gt_phys, valid_mask) if use_sup else z

        phys_terms = {
            "div": z,
            "mom": z,
            "bc": z,
            "p_gauge": z,
            "p_solid": z,
        }
        phys = z
        if use_phys:
            phys_terms = compute_ns_physics_terms(
                field_corr_phys,
                cond,
                dx=dx,
                dy=dy,
                dt_frame=dt_frame,
                obs_margin_cells=obs_margin_cells,
            )
            phys = combine_physics_terms(
                phys_terms,
                w_div=w_div,
                w_mom=w_mom,
                w_bc=w_bc,
                w_p_gauge=w_p_gauge,
                w_p_solid=w_p_solid,
            )

        feat_terms = {"x0": z, "x1": z, "x2": z, "x3": z}
        feat = z
        if use_feat:
            feat, feat_terms = compute_sr_feature_loss(
                field_corr_phys,
                field_gt_phys,
                cond,
                dx=dx,
                dy=dy,
                equation=sr_target_eq,
                obs_margin_cells=obs_margin_cells,
            )

        spec_terms = {"x0": z, "x1": z, "x2": z, "x3": z, "rhs": z}
        spec = z
        if use_spec:
            spec, spec_terms = compute_ns_spectral_loss(
                field_corr_phys,
                field_gt_phys,
                cond,
                dx=dx,
                dy=dy,
                equation=sr_target_eq,
                obs_margin_cells=obs_margin_cells,
            )

        calib_terms = {"x0": z, "x1": z, "x2": z, "x3": z}
        calib = z
        if use_calib:
            calib, calib_terms = compute_sr_amplitude_calibration_loss(
                field_corr_phys,
                field_gt_phys,
                cond,
                dx=dx,
                dy=dy,
                equation=sr_target_eq,
                obs_margin_cells=obs_margin_cells,
                wx0=w_calib_x0,
                wx1=w_calib_x1,
                wx2=w_calib_x2,
                wx3=w_calib_x3,
            )

        coef_terms = {"c": z, "x0": z, "x1": z, "x2": z, "x3": z}
        coef = z
        if use_coef:
            coef, coef_terms = compute_sr_coefficient_loss(
                field_corr_phys,
                field_gt_phys,
                cond,
                dx=dx,
                dy=dy,
                dt_frame=dt_frame,
                equation=sr_target_eq,
                obs_margin_cells=obs_margin_cells,
                ridge=coef_ridge,
                wc=w_coef_c,
                wx0=w_coef_x0,
                wx1=w_coef_x1,
                wx2=w_coef_x2,
                wx3=w_coef_x3,
            )

        corr_terms = {"x0": z, "x1": z, "x2": z, "x3": z}
        corr = z
        if use_corr:
            corr, corr_terms = compute_sr_correlation_loss(
                field_corr_phys,
                field_gt_phys,
                cond,
                dx=dx,
                dy=dy,
                dt_frame=dt_frame,
                equation=sr_target_eq,
                obs_margin_cells=obs_margin_cells,
                wx0=w_corr_x0,
                wx1=w_corr_x1,
                wx2=w_corr_x2,
                wx3=w_corr_x3,
            )

        loss = (
            float(w_sup) * sup
            + float(w_phys) * phys
            + float(w_feat) * feat
            + float(w_spec) * spec
            + float(w_calib) * calib
            + float(w_coef) * coef
            + float(w_corr) * corr
        )

        sums["loss"] += float(loss.detach().cpu())
        sums["sup"] += float(sup.detach().cpu())

        sums["phys"] += float(phys.detach().cpu())
        sums["div"] += float(phys_terms["div"].detach().cpu())
        sums["mom"] += float(phys_terms["mom"].detach().cpu())
        sums["bc"] += float(phys_terms["bc"].detach().cpu())
        sums["p_gauge"] += float(phys_terms["p_gauge"].detach().cpu())
        sums["p_solid"] += float(phys_terms["p_solid"].detach().cpu())

        sums["feat"] += float(feat.detach().cpu())
        sums["feat_x0"] += float(feat_terms["x0"].detach().cpu())
        sums["feat_x1"] += float(feat_terms["x1"].detach().cpu())
        sums["feat_x2"] += float(feat_terms["x2"].detach().cpu())
        sums["feat_x3"] += float(feat_terms["x3"].detach().cpu())

        sums["spec"] += float(spec.detach().cpu())
        sums["spec_x0"] += float(spec_terms["x0"].detach().cpu())
        sums["spec_x1"] += float(spec_terms["x1"].detach().cpu())
        sums["spec_x2"] += float(spec_terms["x2"].detach().cpu())
        sums["spec_x3"] += float(spec_terms["x3"].detach().cpu())
        sums["spec_rhs"] += float(spec_terms["rhs"].detach().cpu())

        sums["calib"] += float(calib.detach().cpu())
        sums["calib_x0"] += float(calib_terms["x0"].detach().cpu())
        sums["calib_x1"] += float(calib_terms["x1"].detach().cpu())
        sums["calib_x2"] += float(calib_terms["x2"].detach().cpu())
        sums["calib_x3"] += float(calib_terms["x3"].detach().cpu())

        sums["coef"] += float(coef.detach().cpu())
        sums["coef_c"] += float(coef_terms["c"].detach().cpu())
        sums["coef_x0"] += float(coef_terms["x0"].detach().cpu())
        sums["coef_x1"] += float(coef_terms["x1"].detach().cpu())
        sums["coef_x2"] += float(coef_terms["x2"].detach().cpu())
        sums["coef_x3"] += float(coef_terms["x3"].detach().cpu())

        sums["corr"] += float(corr.detach().cpu())
        sums["corr_x0"] += float(corr_terms["x0"].detach().cpu())
        sums["corr_x1"] += float(corr_terms["x1"].detach().cpu())
        sums["corr_x2"] += float(corr_terms["x2"].detach().cpu())
        sums["corr_x3"] += float(corr_terms["x3"].detach().cpu())

        n += 1

    if n == 0:
        return {k: 0.0 for k in sums}

    return {k: v / n for k, v in sums.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--base_ch", type=int, default=32)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.0)

    ap.add_argument("--sr_target_eq", type=str, default="v", choices=["u", "v"])

    ap.add_argument("--w_sup", type=float, default=1.0)
    ap.add_argument("--w_phys", type=float, default=0.05)
    ap.add_argument("--w_feat", type=float, default=1.0)
    ap.add_argument("--w_spec", type=float, default=0.25)
    ap.add_argument("--w_calib", type=float, default=0.0)
    ap.add_argument("--w_coef", type=float, default=0.0)
    ap.add_argument("--w_corr", type=float, default=0.0)
    ap.add_argument("--w_calib_x0", type=float, default=1.0)
    ap.add_argument("--w_calib_x1", type=float, default=0.0)
    ap.add_argument("--w_calib_x2", type=float, default=1.0)
    ap.add_argument("--w_calib_x3", type=float, default=0.0)
    ap.add_argument("--w_coef_c", type=float, default=1.0)
    ap.add_argument("--w_coef_x0", type=float, default=1.0)
    ap.add_argument("--w_coef_x1", type=float, default=1.0)
    ap.add_argument("--w_coef_x2", type=float, default=1.0)
    ap.add_argument("--w_coef_x3", type=float, default=1.0)
    ap.add_argument("--coef_ridge", type=float, default=1e-5)
    ap.add_argument("--w_corr_x0", type=float, default=1.0)
    ap.add_argument("--w_corr_x1", type=float, default=1.0)
    ap.add_argument("--w_corr_x2", type=float, default=1.0)
    ap.add_argument("--w_corr_x3", type=float, default=1.0)

    ap.add_argument("--w_div", type=float, default=1.0)
    ap.add_argument("--w_mom", type=float, default=0.05)
    ap.add_argument("--w_bc", type=float, default=0.25)
    ap.add_argument("--w_p_gauge", type=float, default=0.02)
    ap.add_argument("--w_p_solid", type=float, default=0.02)

    ap.add_argument("--obs_margin_cells", type=float, default=1.5)
    ap.add_argument("--val_batches", type=int, default=32)
    ap.add_argument("--save_every_epochs", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = torch.cuda.is_available()

    print("Arguments:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")

    print("Running:", __file__)
    print("Using device:", device)

    dataset = CorrectorCacheNSDataset(args.cache_dir)
    with open(os.path.join(args.cache_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    splits_path = os.path.join(args.cache_dir, "splits.npz")
    if not os.path.exists(splits_path):
        raise FileNotFoundError(f"Missing splits file: {splits_path}")

    splits = np.load(splits_path)
    idx_train = splits["train"]
    idx_val = splits["val"]

    print("Setting up data loaders...")
    train_ds = Subset(dataset, idx_train.tolist())
    val_ds = Subset(dataset, idx_val.tolist())

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    sample = dataset[0]
    _, _, cond0, _ = sample
    cond_map_ch = int(cond0["maps"].shape[0])
    cond_vec_dim = int(cond0["vec"].shape[0])

    model_cfg = NSFieldCorrectorConfig(
        field_ch=3,
        cond_map_ch=cond_map_ch,
        cond_vec_dim=cond_vec_dim,
        vec_embed_ch=16,
        base_ch=args.base_ch,
        depth=args.depth,
        dropout=args.dropout,
    )
    model = NSFieldCorrector3D(model_cfg).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    def amp_context():
        return torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else nullcontext()

    dx = float(meta["dx"])
    dy = float(meta["dy"])
    dt_frame = float(meta["dt_frame"])

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("checkpoints", "ns_field_corrector", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join(args.out_dir, "tb"))
    best_val = float("inf")
    global_step = 0

    print("Starting training...")

    use_sup = float(args.w_sup) != 0.0
    use_phys = float(args.w_phys) != 0.0
    use_feat = float(args.w_feat) != 0.0
    use_spec = float(args.w_spec) != 0.0
    use_calib = float(args.w_calib) != 0.0
    use_coef = float(args.w_coef) != 0.0
    use_corr = float(args.w_corr) != 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        pbar = tqdm(train_dl, desc=f"Epoch {epoch:03d}", dynamic_ncols=True, mininterval=0.5)

        for batch in pbar:
            field_pred_phys, field_gt_phys, cond, valid_mask = batch
            field_pred_phys = field_pred_phys.to(device, non_blocking=True)
            field_gt_phys = field_gt_phys.to(device, non_blocking=True)
            valid_mask = valid_mask.to(device, non_blocking=True)
            cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

            optimizer.zero_grad(set_to_none=True)

            with amp_context():
                field_corr_phys = model(field_pred_phys, cond)
            field_corr_phys = field_corr_phys.float()

            z = field_corr_phys.new_zeros(())
            sup = masked_mse(field_corr_phys, field_gt_phys, valid_mask) if use_sup else z

            phys_terms = {
                "div": z,
                "mom": z,
                "bc": z,
                "p_gauge": z,
                "p_solid": z,
            }
            phys = z
            if use_phys:
                phys_terms = compute_ns_physics_terms(
                    field_corr_phys,
                    cond,
                    dx=dx,
                    dy=dy,
                    dt_frame=dt_frame,
                    obs_margin_cells=float(args.obs_margin_cells),
                )
                phys = combine_physics_terms(
                    phys_terms,
                    w_div=float(args.w_div),
                    w_mom=float(args.w_mom),
                    w_bc=float(args.w_bc),
                    w_p_gauge=float(args.w_p_gauge),
                    w_p_solid=float(args.w_p_solid),
                )

            feat_terms = {"x0": z, "x1": z, "x2": z, "x3": z}
            feat = z
            if use_feat:
                feat, feat_terms = compute_sr_feature_loss(
                    field_corr_phys,
                    field_gt_phys,
                    cond,
                    dx=dx,
                    dy=dy,
                    equation=str(args.sr_target_eq),
                    obs_margin_cells=float(args.obs_margin_cells),
                )

            spec_terms = {"x0": z, "x1": z, "x2": z, "x3": z, "rhs": z}
            spec = z
            if use_spec:
                spec, spec_terms = compute_ns_spectral_loss(
                    field_corr_phys,
                    field_gt_phys,
                    cond,
                    dx=dx,
                    dy=dy,
                    equation=str(args.sr_target_eq),
                    obs_margin_cells=float(args.obs_margin_cells),
                )

            calib_terms = {"x0": z, "x1": z, "x2": z, "x3": z}
            calib = z
            if use_calib:
                calib, calib_terms = compute_sr_amplitude_calibration_loss(
                    field_corr_phys,
                    field_gt_phys,
                    cond,
                    dx=dx,
                    dy=dy,
                    equation=str(args.sr_target_eq),
                    obs_margin_cells=float(args.obs_margin_cells),
                    wx0=float(args.w_calib_x0),
                    wx1=float(args.w_calib_x1),
                    wx2=float(args.w_calib_x2),
                    wx3=float(args.w_calib_x3),
                )

            coef_terms = {"c": z, "x0": z, "x1": z, "x2": z, "x3": z}
            coef = z
            if use_coef:
                coef, coef_terms = compute_sr_coefficient_loss(
                    field_corr_phys,
                    field_gt_phys,
                    cond,
                    dx=dx,
                    dy=dy,
                    dt_frame=dt_frame,
                    equation=str(args.sr_target_eq),
                    obs_margin_cells=float(args.obs_margin_cells),
                    ridge=float(args.coef_ridge),
                    wc=float(args.w_coef_c),
                    wx0=float(args.w_coef_x0),
                    wx1=float(args.w_coef_x1),
                    wx2=float(args.w_coef_x2),
                    wx3=float(args.w_coef_x3),
                )

            corr_terms = {"x0": z, "x1": z, "x2": z, "x3": z}
            corr = z
            if use_corr:
                corr, corr_terms = compute_sr_correlation_loss(
                    field_corr_phys,
                    field_gt_phys,
                    cond,
                    dx=dx,
                    dy=dy,
                    dt_frame=dt_frame,
                    equation=str(args.sr_target_eq),
                    obs_margin_cells=float(args.obs_margin_cells),
                    wx0=float(args.w_corr_x0),
                    wx1=float(args.w_corr_x1),
                    wx2=float(args.w_corr_x2),
                    wx3=float(args.w_corr_x3),
                )

            loss = (
                float(args.w_sup) * sup
                + float(args.w_phys) * phys
                + float(args.w_feat) * feat
                + float(args.w_spec) * spec
                + float(args.w_calib) * calib
                + float(args.w_coef) * coef
                + float(args.w_corr) * corr
            )

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()

            writer.add_scalar("train/loss_total", float(loss.detach().cpu()), global_step)
            writer.add_scalar("train/loss_sup", float(sup.detach().cpu()), global_step)

            writer.add_scalar("train/loss_phys", float(phys.detach().cpu()), global_step)
            writer.add_scalar("train/phys_div", float(phys_terms["div"].detach().cpu()), global_step)
            writer.add_scalar("train/phys_mom", float(phys_terms["mom"].detach().cpu()), global_step)
            writer.add_scalar("train/phys_bc", float(phys_terms["bc"].detach().cpu()), global_step)
            writer.add_scalar("train/phys_p_gauge", float(phys_terms["p_gauge"].detach().cpu()), global_step)
            writer.add_scalar("train/phys_p_solid", float(phys_terms["p_solid"].detach().cpu()), global_step)

            writer.add_scalar("train/loss_feat", float(feat.detach().cpu()), global_step)
            writer.add_scalar("train/feat_x0", float(feat_terms["x0"].detach().cpu()), global_step)
            writer.add_scalar("train/feat_x1", float(feat_terms["x1"].detach().cpu()), global_step)
            writer.add_scalar("train/feat_x2", float(feat_terms["x2"].detach().cpu()), global_step)
            writer.add_scalar("train/feat_x3", float(feat_terms["x3"].detach().cpu()), global_step)

            writer.add_scalar("train/loss_spec", float(spec.detach().cpu()), global_step)
            writer.add_scalar("train/spec_x0", float(spec_terms["x0"].detach().cpu()), global_step)
            writer.add_scalar("train/spec_x1", float(spec_terms["x1"].detach().cpu()), global_step)
            writer.add_scalar("train/spec_x2", float(spec_terms["x2"].detach().cpu()), global_step)
            writer.add_scalar("train/spec_x3", float(spec_terms["x3"].detach().cpu()), global_step)
            writer.add_scalar("train/spec_rhs", float(spec_terms["rhs"].detach().cpu()), global_step)

            writer.add_scalar("train/loss_calib", float(calib.detach().cpu()), global_step)
            writer.add_scalar("train/calib_x0", float(calib_terms["x0"].detach().cpu()), global_step)
            writer.add_scalar("train/calib_x1", float(calib_terms["x1"].detach().cpu()), global_step)
            writer.add_scalar("train/calib_x2", float(calib_terms["x2"].detach().cpu()), global_step)
            writer.add_scalar("train/calib_x3", float(calib_terms["x3"].detach().cpu()), global_step)

            writer.add_scalar("train/loss_coef", float(coef.detach().cpu()), global_step)
            writer.add_scalar("train/coef_c", float(coef_terms["c"].detach().cpu()), global_step)
            writer.add_scalar("train/coef_x0", float(coef_terms["x0"].detach().cpu()), global_step)
            writer.add_scalar("train/coef_x1", float(coef_terms["x1"].detach().cpu()), global_step)
            writer.add_scalar("train/coef_x2", float(coef_terms["x2"].detach().cpu()), global_step)
            writer.add_scalar("train/coef_x3", float(coef_terms["x3"].detach().cpu()), global_step)

            writer.add_scalar("train/loss_corr", float(corr.detach().cpu()), global_step)
            writer.add_scalar("train/corr_x0", float(corr_terms["x0"].detach().cpu()), global_step)
            writer.add_scalar("train/corr_x1", float(corr_terms["x1"].detach().cpu()), global_step)
            writer.add_scalar("train/corr_x2", float(corr_terms["x2"].detach().cpu()), global_step)
            writer.add_scalar("train/corr_x3", float(corr_terms["x3"].detach().cpu()), global_step)

            pbar.set_postfix(
                loss=float(loss.detach().cpu()),
                sup=float(sup.detach().cpu()),
                feat=float(feat.detach().cpu()),
                spec=float(spec.detach().cpu()),
            )
            global_step += 1

        val_metrics = evaluate(
            model=model,
            loader=val_dl,
            device=device,
            amp_enabled=amp_enabled,
            dx=dx,
            dy=dy,
            dt_frame=dt_frame,
            sr_target_eq=str(args.sr_target_eq),
            obs_margin_cells=float(args.obs_margin_cells),
            w_sup=float(args.w_sup),
            w_phys=float(args.w_phys),
            w_feat=float(args.w_feat),
            w_spec=float(args.w_spec),
            w_calib=float(args.w_calib),
            w_coef=float(args.w_coef),
            w_corr=float(args.w_corr),
            w_calib_x0=float(args.w_calib_x0),
            w_calib_x1=float(args.w_calib_x1),
            w_calib_x2=float(args.w_calib_x2),
            w_calib_x3=float(args.w_calib_x3),
            w_coef_c=float(args.w_coef_c),
            w_coef_x0=float(args.w_coef_x0),
            w_coef_x1=float(args.w_coef_x1),
            w_coef_x2=float(args.w_coef_x2),
            w_coef_x3=float(args.w_coef_x3),
            coef_ridge=float(args.coef_ridge),
            w_corr_x0=float(args.w_corr_x0),
            w_corr_x1=float(args.w_corr_x1),
            w_corr_x2=float(args.w_corr_x2),
            w_corr_x3=float(args.w_corr_x3),
            w_div=float(args.w_div),
            w_mom=float(args.w_mom),
            w_bc=float(args.w_bc),
            w_p_gauge=float(args.w_p_gauge),
            w_p_solid=float(args.w_p_solid),
            max_batches=int(args.val_batches),
        )

        for k, v in val_metrics.items():
            writer.add_scalar(f"val/{k}", v, epoch)

        print(
            f"[epoch {epoch:03d}] "
            f"val_total={val_metrics['loss']:.6f} "
            f"val_sup={val_metrics['sup']:.6f} "
            f"val_feat={val_metrics['feat']:.6f} "
            f"val_spec={val_metrics['spec']:.6f} "
            f"val_calib={val_metrics['calib']:.6f} "
            f"val_coef={val_metrics['coef']:.6f} "
            f"val_corr={val_metrics['corr']:.6f} "
            f"val_phys={val_metrics['phys']:.6f} "
            f"(div={val_metrics['div']:.6f}, mom={val_metrics['mom']:.6f}, bc={val_metrics['bc']:.6f})"
        )

        ckpt = {
            "state_dict": model.state_dict(),
            "model_cfg": asdict(model_cfg),
            "cache_dir": args.cache_dir,
            "epoch": epoch,
            "global_step": global_step,
            "val_metrics": val_metrics,
            "weights": {
                "sr_target_eq": str(args.sr_target_eq),
                "w_sup": float(args.w_sup),
                "w_phys": float(args.w_phys),
                "w_feat": float(args.w_feat),
                "w_spec": float(args.w_spec),
                "w_calib": float(args.w_calib),
                "w_coef": float(args.w_coef),
                "w_corr": float(args.w_corr),
                "w_calib_x0": float(args.w_calib_x0),
                "w_calib_x1": float(args.w_calib_x1),
                "w_calib_x2": float(args.w_calib_x2),
                "w_calib_x3": float(args.w_calib_x3),
                "w_coef_c": float(args.w_coef_c),
                "w_coef_x0": float(args.w_coef_x0),
                "w_coef_x1": float(args.w_coef_x1),
                "w_coef_x2": float(args.w_coef_x2),
                "w_coef_x3": float(args.w_coef_x3),
                "coef_ridge": float(args.coef_ridge),
                "w_corr_x0": float(args.w_corr_x0),
                "w_corr_x1": float(args.w_corr_x1),
                "w_corr_x2": float(args.w_corr_x2),
                "w_corr_x3": float(args.w_corr_x3),
                "w_div": float(args.w_div),
                "w_mom": float(args.w_mom),
                "w_bc": float(args.w_bc),
                "w_p_gauge": float(args.w_p_gauge),
                "w_p_solid": float(args.w_p_solid),
                "obs_margin_cells": float(args.obs_margin_cells),
            },
            "meta": meta,
        }

        torch.save(ckpt, os.path.join(args.out_dir, "corrector_last.pt"))

        save_every = int(args.save_every_epochs)
        if save_every > 0 and (epoch % save_every == 0):
            periodic_path = os.path.join(args.out_dir, f"corrector_epoch{epoch:03d}.pt")
            torch.save(ckpt, periodic_path)
            print("[save]", periodic_path)

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(ckpt, os.path.join(args.out_dir, "corrector_best.pt"))
            print("[save]", os.path.join(args.out_dir, "corrector_best.pt"))

    writer.close()
    print("[done] saved to", args.out_dir)


if __name__ == "__main__":
    main()