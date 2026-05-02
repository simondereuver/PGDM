from __future__ import annotations

import argparse
import os
import pickle
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter

from src.corrector.trajectory_corrector import TrajectoryCorrector1D, TrajectoryCorrectorConfig


class NewtonTrajectoryCacheDataset(Dataset):
    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self.traj_pred = np.load(os.path.join(cache_dir, "traj_pred.npy"), mmap_mode="r")
        self.positions_gt = np.load(os.path.join(cache_dir, "positions_gt.npy"), mmap_mode="r")
        self.cond_maps = np.load(os.path.join(cache_dir, "cond_maps.npy"), mmap_mode="r")
        self.cond_vec = np.load(os.path.join(cache_dir, "cond_vec.npy"), mmap_mode="r")
        self.masses = np.load(os.path.join(cache_dir, "masses.npy"), mmap_mode="r")
        self.init_pos = np.load(os.path.join(cache_dir, "init_pos.npy"), mmap_mode="r")
        self.init_vel = np.load(os.path.join(cache_dir, "init_vel.npy"), mmap_mode="r")
        self.dt_saved = np.load(os.path.join(cache_dir, "dt_saved.npy"), mmap_mode="r")
        self.softening = np.load(os.path.join(cache_dir, "softening.npy"), mmap_mode="r")

        n = self.traj_pred.shape[0]
        assert self.positions_gt.shape[0] == n
        assert self.cond_maps.shape[0] == n
        assert self.cond_vec.shape[0] == n
        assert self.masses.shape[0] == n
        assert self.init_pos.shape[0] == n
        assert self.init_vel.shape[0] == n
        assert self.dt_saved.shape[0] == n
        assert self.softening.shape[0] == n

    def __len__(self):
        return int(self.traj_pred.shape[0])

    def __getitem__(self, idx):
        traj_pred = torch.from_numpy(np.array(self.traj_pred[idx], dtype=np.float32, copy=True)).float()
        positions_gt = torch.from_numpy(np.array(self.positions_gt[idx], dtype=np.float32, copy=True)).float()
        cond = {
            "maps": torch.from_numpy(np.array(self.cond_maps[idx], dtype=np.float32, copy=True)).float(),
            "vec": torch.from_numpy(np.array(self.cond_vec[idx], dtype=np.float32, copy=True)).float(),
            "masses": torch.from_numpy(np.array(self.masses[idx], dtype=np.float32, copy=True)).float(),
            "init_pos": torch.from_numpy(np.array(self.init_pos[idx], dtype=np.float32, copy=True)).float(),
            "init_vel": torch.from_numpy(np.array(self.init_vel[idx], dtype=np.float32, copy=True)).float(),
            "dt_saved": torch.tensor(float(self.dt_saved[idx]), dtype=torch.float32),
            "softening": torch.tensor(float(self.softening[idx]), dtype=torch.float32),
        }
        return traj_pred, cond, positions_gt


def estimate_velocities_from_positions_torch(positions_xy: torch.Tensor, dt_saved: torch.Tensor) -> torch.Tensor:
    B, T, _, _ = positions_xy.shape
    vel = torch.zeros_like(positions_xy)
    if T < 2:
        return vel

    dt = dt_saved.view(B, 1, 1, 1).clamp_min(1e-8)
    vel[:, 1:-1] = (positions_xy[:, 2:] - positions_xy[:, :-2]) / (2.0 * dt)
    vel[:, 0] = (positions_xy[:, 1] - positions_xy[:, 0]) / dt[:, 0]
    vel[:, -1] = (positions_xy[:, -1] - positions_xy[:, -2]) / dt[:, 0]
    return vel


def estimate_accelerations_from_positions_torch(positions_xy: torch.Tensor, dt_saved: torch.Tensor) -> torch.Tensor:
    B, T, _, _ = positions_xy.shape
    acc = torch.zeros_like(positions_xy)
    if T < 3:
        return acc

    dt2 = dt_saved.view(B, 1, 1, 1).clamp_min(1e-8) ** 2
    acc[:, 1:-1] = (positions_xy[:, 2:] - 2.0 * positions_xy[:, 1:-1] + positions_xy[:, :-2]) / dt2
    acc[:, 0] = acc[:, 1]
    acc[:, -1] = acc[:, -2]
    return acc


def compute_pairwise_acceleration_torch(
    positions_xy: torch.Tensor,
    masses: torch.Tensor,
    G: float,
    softening: torch.Tensor,
) -> torch.Tensor:
    p1 = positions_xy[:, :, 0, :]
    p2 = positions_xy[:, :, 1, :]
    r12 = p2 - p1

    eps2 = softening.view(-1, 1, 1).clamp_min(0.0) ** 2
    r2 = (r12 * r12).sum(dim=-1, keepdim=True) + eps2
    inv_r3 = (r2 * torch.sqrt(r2)).clamp_min(1e-18).reciprocal()

    m1 = masses[:, 0].view(-1, 1, 1)
    m2 = masses[:, 1].view(-1, 1, 1)
    a1 = float(G) * m2 * r12 * inv_r3
    a2 = -float(G) * m1 * r12 * inv_r3
    return torch.stack([a1, a2], dim=2)


def total_energy_torch(
    positions_xy: torch.Tensor,
    velocities_xy: torch.Tensor,
    masses: torch.Tensor,
    G: float,
    softening: torch.Tensor,
) -> torch.Tensor:
    p1 = positions_xy[:, :, 0, :]
    p2 = positions_xy[:, :, 1, :]
    v1 = velocities_xy[:, :, 0, :]
    v2 = velocities_xy[:, :, 1, :]

    m1 = masses[:, 0].view(-1, 1)
    m2 = masses[:, 1].view(-1, 1)

    ke = 0.5 * m1 * (v1 * v1).sum(dim=-1) + 0.5 * m2 * (v2 * v2).sum(dim=-1)
    r = torch.norm(p2 - p1, dim=-1)
    pe = -float(G) * (m1 * m2) / torch.sqrt(r * r + softening.view(-1, 1) ** 2).clamp_min(1e-8)
    return ke + pe


def angular_momentum_z_torch(
    positions_xy: torch.Tensor,
    velocities_xy: torch.Tensor,
    masses: torch.Tensor,
) -> torch.Tensor:
    p1 = positions_xy[:, :, 0, :]
    p2 = positions_xy[:, :, 1, :]
    v1 = velocities_xy[:, :, 0, :]
    v2 = velocities_xy[:, :, 1, :]

    m1 = masses[:, 0].view(-1, 1)
    m2 = masses[:, 1].view(-1, 1)
    l1 = m1 * (p1[..., 0] * v1[..., 1] - p1[..., 1] * v1[..., 0])
    l2 = m2 * (p2[..., 0] * v2[..., 1] - p2[..., 1] * v2[..., 0])
    return l1 + l2


def make_trajectory_physics_loss(
    *,
    G: float,
    w_pos: float = 1.0,
    w_vel: float = 0.2,
    w_acc: float = 0.2,
    w_newton: float = 5.0,
    w_energy: float = 0.1,
    w_angmom: float = 0.1,
):
    def physics_terms(traj_corr: torch.Tensor, cond: dict, positions_gt: torch.Tensor) -> dict[str, torch.Tensor]:
        dt_saved = cond["dt_saved"]
        masses = cond["masses"]
        softening = cond["softening"]

        vel_corr = estimate_velocities_from_positions_torch(traj_corr, dt_saved)
        vel_gt = estimate_velocities_from_positions_torch(positions_gt, dt_saved)
        acc_corr = estimate_accelerations_from_positions_torch(traj_corr, dt_saved)
        acc_gt = estimate_accelerations_from_positions_torch(positions_gt, dt_saved)
        acc_newton = compute_pairwise_acceleration_torch(traj_corr, masses, G=float(G), softening=softening)

        pos_loss = F.mse_loss(traj_corr, positions_gt)
        vel_loss = F.mse_loss(vel_corr, vel_gt)
        acc_loss = F.mse_loss(acc_corr, acc_gt)
        newton_loss = F.mse_loss(acc_corr[:, 1:-1], acc_newton[:, 1:-1])

        energy = total_energy_torch(traj_corr, vel_corr, masses, G=float(G), softening=softening)
        angmom = angular_momentum_z_torch(traj_corr, vel_corr, masses)
        energy_loss = energy.var(dim=1).mean()
        angmom_loss = angmom.var(dim=1).mean()

        total = (
            float(w_pos) * pos_loss
            + float(w_vel) * vel_loss
            + float(w_acc) * acc_loss
            + float(w_newton) * newton_loss
            + float(w_energy) * energy_loss
            + float(w_angmom) * angmom_loss
        )
        return {
            "total": total,
            "pos": pos_loss,
            "vel": vel_loss,
            "acc": acc_loss,
            "newton": newton_loss,
            "energy": energy_loss,
            "angmom": angmom_loss,
        }

    return physics_terms


@torch.no_grad()
def evaluate(
    model: TrajectoryCorrector1D,
    loader: DataLoader,
    physics_terms_fn,
    *,
    device: torch.device,
    amp_enabled: bool,
    w_stay: float,
    max_batches: int = 32,
):
    model.eval()
    total_loss = 0.0
    total_stay = 0.0
    total_phys = 0.0
    total_pos = 0.0
    total_vel = 0.0
    total_acc = 0.0
    total_newton = 0.0
    total_energy = 0.0
    total_angmom = 0.0
    n = 0

    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else nullcontext()

    for bidx, batch in enumerate(loader):
        if bidx >= max_batches:
            break

        traj_pred, cond, positions_gt = batch
        traj_pred = traj_pred.to(device, non_blocking=True)
        positions_gt = positions_gt.to(device, non_blocking=True)
        cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

        with autocast_ctx:
            traj_corr = model(traj_pred, {"maps": cond["maps"], "vec": cond["vec"]})
            stay = F.mse_loss(traj_corr, traj_pred)

        cond_phys = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in cond.items()}
        phys_terms = physics_terms_fn(traj_corr.float(), cond_phys, positions_gt.float())
        phys = phys_terms["total"]
        loss = float(w_stay) * stay + phys

        total_loss += float(loss.detach().cpu())
        total_stay += float(stay.detach().cpu())
        total_phys += float(phys.detach().cpu())
        total_pos += float(phys_terms["pos"].detach().cpu())
        total_vel += float(phys_terms["vel"].detach().cpu())
        total_acc += float(phys_terms["acc"].detach().cpu())
        total_newton += float(phys_terms["newton"].detach().cpu())
        total_energy += float(phys_terms["energy"].detach().cpu())
        total_angmom += float(phys_terms["angmom"].detach().cpu())
        n += 1

    if n == 0:
        return {k: 0.0 for k in ["loss", "stay", "phys", "pos", "vel", "acc", "newton", "energy", "angmom"]}

    return {
        "loss": total_loss / n,
        "stay": total_stay / n,
        "phys": total_phys / n,
        "pos": total_pos / n,
        "vel": total_vel / n,
        "acc": total_acc / n,
        "newton": total_newton / n,
        "energy": total_energy / n,
        "angmom": total_angmom / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden_ch", type=int, default=128)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--w_stay", type=float, default=0.01)
    ap.add_argument("--w_pos", type=float, default=1.0)
    ap.add_argument("--w_vel", type=float, default=0.2)
    ap.add_argument("--w_acc", type=float, default=0.2)
    ap.add_argument("--w_newton", type=float, default=5.0)
    ap.add_argument("--w_energy", type=float, default=0.1)
    ap.add_argument("--w_angmom", type=float, default=0.1)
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

    dataset = NewtonTrajectoryCacheDataset(args.cache_dir)
    with open(os.path.join(args.cache_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    assert meta.get("data_kind") == "newton_trajectory_cache", "Cache is not a Newton trajectory cache"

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

    model_cfg = TrajectoryCorrectorConfig(
        traj_dim=4,
        cond_map_ch=2,
        cond_vec_dim=10,
        cond_map_embed_ch=32,
        vec_embed_ch=32,
        hidden_ch=args.hidden_ch,
        depth=args.depth,
        dropout=args.dropout,
    )
    model = TrajectoryCorrector1D(model_cfg).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else None

    physics_terms_fn = make_trajectory_physics_loss(
        G=float(meta["G"]),
        w_pos=float(args.w_pos),
        w_vel=float(args.w_vel),
        w_acc=float(args.w_acc),
        w_newton=float(args.w_newton),
        w_energy=float(args.w_energy),
        w_angmom=float(args.w_angmom),
    )

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("checkpoints", "gravity_trajectory_corrector_cache", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join(args.out_dir, "tb"))
    best_val = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()

        train_total = 0.0
        train_stay_total = 0.0
        train_phys_total = 0.0
        train_pos_total = 0.0
        train_vel_total = 0.0
        train_acc_total = 0.0
        train_newton_total = 0.0
        train_energy_total = 0.0
        train_angmom_total = 0.0
        n_train = 0

        for batch in train_dl:
            traj_pred, cond, positions_gt = batch
            traj_pred = traj_pred.to(device, non_blocking=True)
            positions_gt = positions_gt.to(device, non_blocking=True)
            cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

            optimizer.zero_grad(set_to_none=True)

            if autocast_ctx is not None:
                with autocast_ctx:
                    traj_corr = model(traj_pred, {"maps": cond["maps"], "vec": cond["vec"]})
                    stay = F.mse_loss(traj_corr, traj_pred)
            else:
                traj_corr = model(traj_pred, {"maps": cond["maps"], "vec": cond["vec"]})
                stay = F.mse_loss(traj_corr, traj_pred)

            cond_phys = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in cond.items()}
            phys_terms = physics_terms_fn(traj_corr.float(), cond_phys, positions_gt.float())
            phys = phys_terms["total"]
            loss = float(args.w_stay) * stay + phys

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()

            bs = traj_pred.shape[0]
            train_total += float(loss.detach().cpu()) * bs
            train_stay_total += float(stay.detach().cpu()) * bs
            train_phys_total += float(phys.detach().cpu()) * bs
            train_pos_total += float(phys_terms["pos"].detach().cpu()) * bs
            train_vel_total += float(phys_terms["vel"].detach().cpu()) * bs
            train_acc_total += float(phys_terms["acc"].detach().cpu()) * bs
            train_newton_total += float(phys_terms["newton"].detach().cpu()) * bs
            train_energy_total += float(phys_terms["energy"].detach().cpu()) * bs
            train_angmom_total += float(phys_terms["angmom"].detach().cpu()) * bs
            n_train += bs

            writer.add_scalar("train_step/loss_total", float(loss.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_stay", float(stay.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_pos", float(phys_terms["pos"].detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_vel", float(phys_terms["vel"].detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_acc", float(phys_terms["acc"].detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_newton", float(phys_terms["newton"].detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_energy", float(phys_terms["energy"].detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_angmom", float(phys_terms["angmom"].detach().cpu()), global_step)
            global_step += 1

        train_metrics = {
            "loss": train_total / max(n_train, 1),
            "stay": train_stay_total / max(n_train, 1),
            "phys": train_phys_total / max(n_train, 1),
            "pos": train_pos_total / max(n_train, 1),
            "vel": train_vel_total / max(n_train, 1),
            "acc": train_acc_total / max(n_train, 1),
            "newton": train_newton_total / max(n_train, 1),
            "energy": train_energy_total / max(n_train, 1),
            "angmom": train_angmom_total / max(n_train, 1),
        }

        val_metrics = evaluate(
            model=model,
            loader=val_dl,
            physics_terms_fn=physics_terms_fn,
            device=device,
            amp_enabled=amp_enabled,
            w_stay=float(args.w_stay),
            max_batches=int(args.val_batches),
        )

        for k, v in train_metrics.items():
            writer.add_scalar(f"train_epoch/{k}", v, epoch)
        for k, v in val_metrics.items():
            writer.add_scalar(f"val/{k}", v, epoch)

        print(
            f"[epoch {epoch:03d}] "
            f"train_total={train_metrics['loss']:.6f} "
            f"train_stay={train_metrics['stay']:.6f} "
            f"train_pos={train_metrics['pos']:.6f} "
            f"train_vel={train_metrics['vel']:.6f} "
            f"train_acc={train_metrics['acc']:.6f} "
            f"train_newton={train_metrics['newton']:.6f} "
            f"train_energy={train_metrics['energy']:.6f} "
            f"train_angmom={train_metrics['angmom']:.6f} | "
            f"val_total={val_metrics['loss']:.6f} "
            f"val_stay={val_metrics['stay']:.6f} "
            f"val_pos={val_metrics['pos']:.6f} "
            f"val_vel={val_metrics['vel']:.6f} "
            f"val_acc={val_metrics['acc']:.6f} "
            f"val_newton={val_metrics['newton']:.6f} "
            f"val_energy={val_metrics['energy']:.6f} "
            f"val_angmom={val_metrics['angmom']:.6f}"
        )

        ckpt = {
            "state_dict": model.state_dict(),
            "data_kind": "newton_trajectory_corrector",
            "model_cfg": asdict(model_cfg),
            "cache_dir": args.cache_dir,
            "weights": {
                "w_stay": float(args.w_stay),
                "w_pos": float(args.w_pos),
                "w_vel": float(args.w_vel),
                "w_acc": float(args.w_acc),
                "w_newton": float(args.w_newton),
                "w_energy": float(args.w_energy),
                "w_angmom": float(args.w_angmom),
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