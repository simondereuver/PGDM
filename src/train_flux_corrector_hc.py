from __future__ import annotations

import argparse
import os
import pickle
from dataclasses import asdict
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from src.corrector.corrector_cache_dataset import CorrectorCacheDataset
from src.corrector.flux_corrector import FluxCorrector3D, FluxCorrectorConfig
from src.diffusion.physics_loss.hc_loss import make_hc_physics_loss


@torch.no_grad()
def evaluate(
    model: FluxCorrector3D,
    loader: DataLoader,
    physics_fn_phys,
    *,
    device: torch.device,
    amp_enabled: bool,
    w_sup: float,
    w_stay: float,
    w_phys: float,
    max_batches: int = 32,
):
    model.eval()
    total_loss = 0.0
    total_sup = 0.0
    total_stay = 0.0
    total_phys = 0.0
    n = 0

    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else torch.no_grad()

    for bidx, batch in enumerate(loader):
        if bidx >= max_batches:
            break

        flux_pred_phys, flux_gt_phys, cond, raw_T = batch
        flux_pred_phys = flux_pred_phys.to(device, non_blocking=True)
        flux_gt_phys = flux_gt_phys.to(device, non_blocking=True)
        raw_T = raw_T.to(device, non_blocking=True)
        cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

        with autocast_ctx:
            flux_corr_phys = model(flux_pred_phys, cond)
            sup = F.mse_loss(flux_corr_phys, flux_gt_phys)
            stay = F.mse_loss(flux_corr_phys, flux_pred_phys)
            phys = physics_fn_phys(flux_corr_phys, cond, raw_T)
            loss = w_sup * sup + w_stay * stay + w_phys * phys

        total_loss += float(loss.detach().cpu())
        total_sup += float(sup.detach().cpu())
        total_stay += float(stay.detach().cpu())
        total_phys += float(phys.detach().cpu())
        n += 1

        del flux_pred_phys, flux_gt_phys, cond, raw_T, flux_corr_phys, sup, stay, phys, loss
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if n == 0:
        return {"loss": 0.0, "sup": 0.0, "stay": 0.0, "phys": 0.0}

    return {
        "loss": total_loss / n,
        "sup": total_sup / n,
        "stay": total_stay / n,
        "phys": total_phys / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base_ch", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--w_sup", type=float, default=1.0)
    ap.add_argument("--w_stay", type=float, default=0.10)
    ap.add_argument("--w_phys", type=float, default=0.25)
    ap.add_argument("--w_pde", type=float, default=1.0)
    ap.add_argument("--w_fourier", type=float, default=1.0)
    ap.add_argument("--w_bc", type=float, default=1e-2)
    ap.add_argument("--w_smooth", type=float, default=0.0)
    ap.add_argument("--val_batches", type=int, default=32)
    ap.add_argument("--w_t_recon", type=float, default=0.0)
    ap.add_argument("--w_fourier_recon", type=float, default=0.0)   
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = torch.cuda.is_available()

    print("Running:", __file__)
    print("Using device:", device)

    dataset = CorrectorCacheDataset(args.cache_dir)
    with open(os.path.join(args.cache_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)

    splits = np.load(os.path.join(args.cache_dir, "splits.npz"))
    idx_train = splits["train"]
    idx_val = splits["val"]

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

    model_cfg = FluxCorrectorConfig(
        flux_ch=4,
        cond_map_ch=cond_map_ch,
        cond_vec_dim=cond_vec_dim,
        vec_embed_ch=16,
        base_ch=args.base_ch,
        depth=args.depth,
        dropout=args.dropout,
    )
    model = FluxCorrector3D(model_cfg).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else None

    physics_fn_phys = make_hc_physics_loss(
        flux_scale=1.0,
        flux_transform_mode="linear",
        flux_scaler_eps=0.0,
        dx=1.0,
        dt_saved=float(meta["dt_saved"]),
        save_every=int(meta["save_every"]),
        w_pde=float(args.w_pde),
        w_fourier=float(args.w_fourier),
        w_bc=float(args.w_bc),
        w_smooth=float(args.w_smooth),
        w_t_recon=float(args.w_t_recon),
        w_fourier_recon=float(args.w_fourier_recon),
    )

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("checkpoints", "flux_corrector", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join(args.out_dir, "tb"))
    best_val = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()

        for batch in train_dl:
            flux_pred_phys, flux_gt_phys, cond, raw_T = batch
            flux_pred_phys = flux_pred_phys.to(device, non_blocking=True)
            flux_gt_phys = flux_gt_phys.to(device, non_blocking=True)
            raw_T = raw_T.to(device, non_blocking=True)
            cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

            optimizer.zero_grad(set_to_none=True)

            if autocast_ctx is not None:
                with autocast_ctx:
                    flux_corr_phys = model(flux_pred_phys, cond)
                    sup = F.mse_loss(flux_corr_phys, flux_gt_phys)
                    stay = F.mse_loss(flux_corr_phys, flux_pred_phys)
                    phys = physics_fn_phys(flux_corr_phys, cond, raw_T)
                    loss = args.w_sup * sup + args.w_stay * stay + args.w_phys * phys
            else:
                flux_corr_phys = model(flux_pred_phys, cond)
                sup = F.mse_loss(flux_corr_phys, flux_gt_phys)
                stay = F.mse_loss(flux_corr_phys, flux_pred_phys)
                phys = physics_fn_phys(flux_corr_phys, cond, raw_T)
                loss = args.w_sup * sup + args.w_stay * stay + args.w_phys * phys

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()

            writer.add_scalar("train/loss_total", float(loss.detach().cpu()), global_step)
            writer.add_scalar("train/loss_sup", float(sup.detach().cpu()), global_step)
            writer.add_scalar("train/loss_stay", float(stay.detach().cpu()), global_step)
            writer.add_scalar("train/loss_phys", float(phys.detach().cpu()), global_step)
            global_step += 1

        val_metrics = evaluate(
            model=model,
            loader=val_dl,
            physics_fn_phys=physics_fn_phys,
            device=device,
            amp_enabled=amp_enabled,
            w_sup=float(args.w_sup),
            w_stay=float(args.w_stay),
            w_phys=float(args.w_phys),
            max_batches=int(args.val_batches),
        )

        writer.add_scalar("val/loss_total", val_metrics["loss"], epoch)
        writer.add_scalar("val/loss_sup", val_metrics["sup"], epoch)
        writer.add_scalar("val/loss_stay", val_metrics["stay"], epoch)
        writer.add_scalar("val/loss_phys", val_metrics["phys"], epoch)

        print(
            f"[epoch {epoch:03d}] "
            f"val_total={val_metrics['loss']:.6f} "
            f"val_sup={val_metrics['sup']:.6f} "
            f"val_stay={val_metrics['stay']:.6f} "
            f"val_phys={val_metrics['phys']:.6f}"
        )

        ckpt = {
            "state_dict": model.state_dict(),
            "model_cfg": asdict(model_cfg),
            "cache_dir": args.cache_dir,"weights": {
            "w_sup": float(args.w_sup),
            "w_stay": float(args.w_stay),
            "w_phys": float(args.w_phys),
            "w_pde": float(args.w_pde),
            "w_fourier": float(args.w_fourier),
            "w_bc": float(args.w_bc),
            "w_smooth": float(args.w_smooth),
            "w_t_recon": float(args.w_t_recon),
            "w_fourier_recon": float(args.w_fourier_recon),
            },
            "epoch": epoch,
            "global_step": global_step,
            "val_metrics": val_metrics,
        }

        torch.save(ckpt, os.path.join(args.out_dir, "corrector_last.pt"))

        if val_metrics["loss"] < best_val:
            best_val = val_metrics["loss"]
            torch.save(ckpt, os.path.join(args.out_dir, "corrector_best.pt"))
            print("[save]", os.path.join(args.out_dir, "corrector_best.pt"))

    writer.close()
    print("[done] saved to", args.out_dir)


if __name__ == "__main__":
    main()