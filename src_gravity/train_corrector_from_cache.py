from __future__ import annotations

import argparse
import os
import pickle
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter

from src.corrector.corrector_loss import make_single_mass_potential_corrector_loss
from src.corrector.trajectory_corrector import (
    PotentialSequenceCorrector,
    PotentialSequenceCorrectorConfig,
    inverse_fit_single_mass_from_phi,
)


class SingleMassPotentialCacheDataset(Dataset):
    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self.phi_pred = np.load(os.path.join(cache_dir, "phi_pred.npy"), mmap_mode="r")
        self.phi_gt = np.load(os.path.join(cache_dir, "phi_gt.npy"), mmap_mode="r")
        self.positions_gt = np.load(os.path.join(cache_dir, "positions_gt.npy"), mmap_mode="r")
        self.cond_maps = np.load(os.path.join(cache_dir, "cond_maps.npy"), mmap_mode="r")
        self.cond_vec = np.load(os.path.join(cache_dir, "cond_vec.npy"), mmap_mode="r")
        self.mass = np.load(os.path.join(cache_dir, "mass.npy"), mmap_mode="r")
        self.init_pos = np.load(os.path.join(cache_dir, "init_pos.npy"), mmap_mode="r")
        self.init_vel = np.load(os.path.join(cache_dir, "init_vel.npy"), mmap_mode="r")
        self.dt_saved = np.load(os.path.join(cache_dir, "dt_saved.npy"), mmap_mode="r")
        self.softening = np.load(os.path.join(cache_dir, "softening.npy"), mmap_mode="r")

        n = self.phi_pred.shape[0]
        assert self.phi_gt.shape[0] == n
        assert self.positions_gt.shape[0] == n
        assert self.cond_maps.shape[0] == n
        assert self.cond_vec.shape[0] == n
        assert self.mass.shape[0] == n
        assert self.init_pos.shape[0] == n
        assert self.init_vel.shape[0] == n
        assert self.dt_saved.shape[0] == n
        assert self.softening.shape[0] == n

    def __len__(self):
        return int(self.phi_pred.shape[0])

    def __getitem__(self, idx):
        phi_pred = torch.from_numpy(np.array(self.phi_pred[idx], dtype=np.float32, copy=True)).float()
        phi_gt = torch.from_numpy(np.array(self.phi_gt[idx], dtype=np.float32, copy=True)).float()
        positions_gt = torch.from_numpy(np.array(self.positions_gt[idx], dtype=np.float32, copy=True)).float()
        cond = {
            "maps": torch.from_numpy(np.array(self.cond_maps[idx], dtype=np.float32, copy=True)).float(),
            "vec": torch.from_numpy(np.array(self.cond_vec[idx], dtype=np.float32, copy=True)).float(),
            "mass": torch.tensor(float(self.mass[idx]), dtype=torch.float32),
            "init_pos": torch.from_numpy(np.array(self.init_pos[idx], dtype=np.float32, copy=True)).float(),
            "init_vel": torch.from_numpy(np.array(self.init_vel[idx], dtype=np.float32, copy=True)).float(),
            "dt_saved": torch.tensor(float(self.dt_saved[idx]), dtype=torch.float32),
            "softening": torch.tensor(float(self.softening[idx]), dtype=torch.float32),
        }
        return phi_pred, cond, phi_gt, positions_gt


@torch.no_grad()
def evaluate(
    model: PotentialSequenceCorrector,
    loader: DataLoader,
    loss_fn,
    *,
    device: torch.device,
    amp_enabled: bool,
    dx: float,
    G: float,
    beta: float,
    use_condition_mass: bool,
    max_batches: int = 32,
):
    model.eval()
    totals = {
        "loss": 0.0,
        "sup": 0.0,
        "stay": 0.0,
        "poisson": 0.0,
        "law": 0.0,
        "bc": 0.0,
        "smooth": 0.0,
        "traj_recon": 0.0,
        "phi_recon": 0.0,
        "fit_raw": 0.0,
        "fit_corr": 0.0,
    }
    n = 0

    autocast_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if amp_enabled else nullcontext()

    for bidx, batch in enumerate(loader):
        if bidx >= max_batches:
            break

        phi_pred, cond, phi_gt, positions_gt = batch
        phi_pred = phi_pred.to(device, non_blocking=True)
        phi_gt = phi_gt.to(device, non_blocking=True)
        positions_gt = positions_gt.to(device, non_blocking=True)
        cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

        with autocast_ctx:
            phi_corr = model(phi_pred, {"maps": cond["maps"], "vec": cond["vec"]})

        cond_loss = dict(cond)
        cond_loss["phi_in"] = phi_pred
        breakdown = loss_fn(phi_corr.float(), cond_loss, phi_gt.float(), positions_gt.float())

        fit_raw = inverse_fit_single_mass_from_phi(
            phi_pred.float(),
            dt_saved=cond["dt_saved"].float(),
            softening=cond["softening"].float(),
            dx=float(dx),
            G=float(G),
            beta=float(beta),
            known_mass=cond["mass"].float() if bool(use_condition_mass) else None,
        )
        fit_corr = inverse_fit_single_mass_from_phi(
            phi_corr.float(),
            dt_saved=cond["dt_saved"].float(),
            softening=cond["softening"].float(),
            dx=float(dx),
            G=float(G),
            beta=float(beta),
            known_mass=cond["mass"].float() if bool(use_condition_mass) else None,
        )
        fit_raw_mse = torch.mean((fit_raw["phi_fit"].float() - phi_gt.float()) ** 2)
        fit_corr_mse = torch.mean((fit_corr["phi_fit"].float() - phi_gt.float()) ** 2)

        totals["loss"] += float(breakdown.total.detach().cpu())
        totals["sup"] += float(breakdown.sup.detach().cpu())
        totals["stay"] += float(breakdown.stay.detach().cpu())
        totals["poisson"] += float(breakdown.poisson.detach().cpu())
        totals["law"] += float(breakdown.law.detach().cpu())
        totals["bc"] += float(breakdown.bc.detach().cpu())
        totals["smooth"] += float(breakdown.smooth.detach().cpu())
        totals["traj_recon"] += float(breakdown.traj_recon.detach().cpu())
        totals["phi_recon"] += float(breakdown.phi_recon.detach().cpu())
        totals["fit_raw"] += float(fit_raw_mse.detach().cpu())
        totals["fit_corr"] += float(fit_corr_mse.detach().cpu())
        n += 1

    if n == 0:
        return {k: 0.0 for k in totals}
    return {k: v / n for k, v in totals.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vec_embed_ch", type=int, default=16)
    ap.add_argument("--base_ch", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--softargmin_beta", type=float, default=12.0)
    ap.add_argument("--w_sup", type=float, default=0.10)
    ap.add_argument("--w_stay", type=float, default=0.01)
    ap.add_argument("--w_phys", type=float, default=1.0)
    ap.add_argument("--w_pde", type=float, default=1.0)
    ap.add_argument("--w_law", type=float, default=1.0)
    ap.add_argument("--w_bc", type=float, default=1e-2)
    ap.add_argument("--w_smooth", type=float, default=0.0)
    ap.add_argument("--w_traj_recon", type=float, default=1.0)
    ap.add_argument("--w_phi_recon", type=float, default=1.0)
    ap.add_argument("--use_condition_mass", action="store_true", default=True)
    ap.add_argument("--val_batches", type=int, default=32)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = torch.cuda.is_available()

    print("Running:", __file__)
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    dataset = SingleMassPotentialCacheDataset(args.cache_dir)
    with open(os.path.join(args.cache_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    assert meta.get("data_kind") == "single_mass_potential_cache", "Cache is not a single-mass-potential cache"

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

    speed_scale = max(abs(float(meta["speed_range"][0])), abs(float(meta["speed_range"][1])))

    model_cfg = PotentialSequenceCorrectorConfig(
        flux_ch=1,
        cond_map_ch=2,
        cond_vec_dim=7,
        vec_embed_ch=args.vec_embed_ch,
        base_ch=args.base_ch,
        depth=args.depth,
        dropout=args.dropout,
        softargmin_beta=args.softargmin_beta,
        dx=float(meta["dx"]),
        G=float(meta["G"]),
    )
    model = PotentialSequenceCorrector(model_cfg).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    autocast_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if amp_enabled else None

    loss_fn = make_single_mass_potential_corrector_loss(
        H=int(meta["H"]),
        W=int(meta["W"]),
        dx=float(meta["dx"]),
        speed_scale=float(speed_scale),
        G=float(meta["G"]),
        beta=float(args.softargmin_beta),
        w_sup=float(args.w_sup),
        w_stay=float(args.w_stay),
        w_phys=float(args.w_phys),
        w_pde=float(args.w_pde),
        w_law=float(args.w_law),
        w_bc=float(args.w_bc),
        w_smooth=float(args.w_smooth),
        w_traj_recon=float(args.w_traj_recon),
        w_phi_recon=float(args.w_phi_recon),
        use_condition_mass=bool(args.use_condition_mass),
        return_breakdown=True,
    )

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("checkpoints", "gravity_single_mass_corrector_flux_style", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join(args.out_dir, "tb"))
    best_val = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {
            "loss": 0.0,
            "sup": 0.0,
            "stay": 0.0,
            "poisson": 0.0,
            "law": 0.0,
            "bc": 0.0,
            "smooth": 0.0,
            "traj_recon": 0.0,
            "phi_recon": 0.0,
            "fit_raw": 0.0,
            "fit_corr": 0.0,
        }
        n_train = 0

        for batch in train_dl:
            phi_pred, cond, phi_gt, positions_gt = batch
            phi_pred = phi_pred.to(device, non_blocking=True)
            phi_gt = phi_gt.to(device, non_blocking=True)
            positions_gt = positions_gt.to(device, non_blocking=True)
            cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

            optimizer.zero_grad(set_to_none=True)

            if autocast_ctx is not None:
                with autocast_ctx:
                    phi_corr = model(phi_pred, {"maps": cond["maps"], "vec": cond["vec"]})
            else:
                phi_corr = model(phi_pred, {"maps": cond["maps"], "vec": cond["vec"]})

            cond_loss = dict(cond)
            cond_loss["phi_in"] = phi_pred
            breakdown = loss_fn(phi_corr.float(), cond_loss, phi_gt.float(), positions_gt.float())
            loss = breakdown.total

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()

            with torch.no_grad():
                fit_raw = inverse_fit_single_mass_from_phi(
                    phi_pred.float(),
                    dt_saved=cond["dt_saved"].float(),
                    softening=cond["softening"].float(),
                    dx=float(meta["dx"]),
                    G=float(meta["G"]),
                    beta=float(args.softargmin_beta),
                    known_mass=cond["mass"].float() if bool(args.use_condition_mass) else None,
                )
                fit_corr = inverse_fit_single_mass_from_phi(
                    phi_corr.float(),
                    dt_saved=cond["dt_saved"].float(),
                    softening=cond["softening"].float(),
                    dx=float(meta["dx"]),
                    G=float(meta["G"]),
                    beta=float(args.softargmin_beta),
                    known_mass=cond["mass"].float() if bool(args.use_condition_mass) else None,
                )
                fit_raw_mse = torch.mean((fit_raw["phi_fit"].float() - phi_gt.float()) ** 2)
                fit_corr_mse = torch.mean((fit_corr["phi_fit"].float() - phi_gt.float()) ** 2)

            bs = phi_pred.shape[0]
            totals["loss"] += float(loss.detach().cpu()) * bs
            totals["sup"] += float(breakdown.sup.detach().cpu()) * bs
            totals["stay"] += float(breakdown.stay.detach().cpu()) * bs
            totals["poisson"] += float(breakdown.poisson.detach().cpu()) * bs
            totals["law"] += float(breakdown.law.detach().cpu()) * bs
            totals["bc"] += float(breakdown.bc.detach().cpu()) * bs
            totals["smooth"] += float(breakdown.smooth.detach().cpu()) * bs
            totals["traj_recon"] += float(breakdown.traj_recon.detach().cpu()) * bs
            totals["phi_recon"] += float(breakdown.phi_recon.detach().cpu()) * bs
            totals["fit_raw"] += float(fit_raw_mse.detach().cpu()) * bs
            totals["fit_corr"] += float(fit_corr_mse.detach().cpu()) * bs
            n_train += bs

            writer.add_scalar("train_step/loss_total", float(loss.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_sup", float(breakdown.sup.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_stay", float(breakdown.stay.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_poisson", float(breakdown.poisson.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_law", float(breakdown.law.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_bc", float(breakdown.bc.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_smooth", float(breakdown.smooth.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_traj_recon", float(breakdown.traj_recon.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_phi_recon", float(breakdown.phi_recon.detach().cpu()), global_step)
            writer.add_scalar("train_step/fit_raw", float(fit_raw_mse.detach().cpu()), global_step)
            writer.add_scalar("train_step/fit_corr", float(fit_corr_mse.detach().cpu()), global_step)
            global_step += 1

        train_metrics = {k: v / max(n_train, 1) for k, v in totals.items()}

        val_metrics = evaluate(
            model=model,
            loader=val_dl,
            loss_fn=loss_fn,
            device=device,
            amp_enabled=amp_enabled,
            dx=float(meta["dx"]),
            G=float(meta["G"]),
            beta=float(args.softargmin_beta),
            use_condition_mass=bool(args.use_condition_mass),
            max_batches=int(args.val_batches),
        )

        for k, v in train_metrics.items():
            writer.add_scalar(f"train_epoch/{k}", v, epoch)
        for k, v in val_metrics.items():
            writer.add_scalar(f"val/{k}", v, epoch)

        print(
            f"[epoch {epoch:03d}] "
            f"train_total={train_metrics['loss']:.6f} "
            f"train_sup={train_metrics['sup']:.6f} "
            f"train_stay={train_metrics['stay']:.6f} "
            f"train_poisson={train_metrics['poisson']:.6f} "
            f"train_law={train_metrics['law']:.6f} "
            f"train_bc={train_metrics['bc']:.6f} "
            f"train_smooth={train_metrics['smooth']:.6f} "
            f"train_traj_recon={train_metrics['traj_recon']:.6f} "
            f"train_phi_recon={train_metrics['phi_recon']:.6f} "
            f"train_fit_raw={train_metrics['fit_raw']:.6f} "
            f"train_fit_corr={train_metrics['fit_corr']:.6f} | "
            f"val_total={val_metrics['loss']:.6f} "
            f"val_sup={val_metrics['sup']:.6f} "
            f"val_stay={val_metrics['stay']:.6f} "
            f"val_poisson={val_metrics['poisson']:.6f} "
            f"val_law={val_metrics['law']:.6f} "
            f"val_bc={val_metrics['bc']:.6f} "
            f"val_smooth={val_metrics['smooth']:.6f} "
            f"val_traj_recon={val_metrics['traj_recon']:.6f} "
            f"val_phi_recon={val_metrics['phi_recon']:.6f} "
            f"val_fit_raw={val_metrics['fit_raw']:.6f} "
            f"val_fit_corr={val_metrics['fit_corr']:.6f}"
        )

        ckpt = {
            "state_dict": model.state_dict(),
            "data_kind": "single_mass_potential_corrector_flux_style",
            "model_cfg": asdict(model_cfg),
            "cache_dir": args.cache_dir,
            "weights": {
                "w_sup": float(args.w_sup),
                "w_stay": float(args.w_stay),
                "w_phys": float(args.w_phys),
                "w_pde": float(args.w_pde),
                "w_law": float(args.w_law),
                "w_bc": float(args.w_bc),
                "w_smooth": float(args.w_smooth),
                "w_traj_recon": float(args.w_traj_recon),
                "w_phi_recon": float(args.w_phi_recon),
            },
            "epoch": epoch,
            "global_step": global_step,
            "train_metrics": train_metrics,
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
