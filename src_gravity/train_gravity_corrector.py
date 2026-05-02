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

from src.corrector.potential_corrector import PotentialCorrector3D, PotentialCorrectorConfig


class NewtonCorrectorCacheDataset(Dataset):
    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self.maps_pred = np.load(os.path.join(cache_dir, "maps_pred.npy"), mmap_mode="r")
        self.maps_gt = np.load(os.path.join(cache_dir, "maps_gt.npy"), mmap_mode="r")
        self.positions_gt = np.load(os.path.join(cache_dir, "positions_gt.npy"), mmap_mode="r")
        self.cond_maps = np.load(os.path.join(cache_dir, "cond_maps.npy"), mmap_mode="r")
        self.cond_vec = np.load(os.path.join(cache_dir, "cond_vec.npy"), mmap_mode="r")
        self.masses = np.load(os.path.join(cache_dir, "masses.npy"), mmap_mode="r")
        self.init_pos = np.load(os.path.join(cache_dir, "init_pos.npy"), mmap_mode="r")
        self.init_vel = np.load(os.path.join(cache_dir, "init_vel.npy"), mmap_mode="r")
        self.dt_saved = np.load(os.path.join(cache_dir, "dt_saved.npy"), mmap_mode="r")
        self.softening = np.load(os.path.join(cache_dir, "softening.npy"), mmap_mode="r")

        n = self.maps_pred.shape[0]
        assert self.maps_gt.shape[0] == n
        assert self.positions_gt.shape[0] == n
        assert self.cond_maps.shape[0] == n
        assert self.cond_vec.shape[0] == n
        assert self.masses.shape[0] == n
        assert self.init_pos.shape[0] == n
        assert self.init_vel.shape[0] == n
        assert self.dt_saved.shape[0] == n
        assert self.softening.shape[0] == n

    def __len__(self):
        return int(self.maps_pred.shape[0])

    def __getitem__(self, idx):
        maps_pred = torch.from_numpy(np.array(self.maps_pred[idx], dtype=np.float32, copy=True)).float()   # (2,T,H,W)
        maps_gt = torch.from_numpy(np.array(self.maps_gt[idx], dtype=np.float32, copy=True)).float()       # (2,T,H,W)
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
        return maps_pred, maps_gt, cond, positions_gt


def body_maps_to_positions_torch(body_maps: torch.Tensor, dx: float, eps: float = 1e-8) -> torch.Tensor:
    """
    body_maps: (B,2,T,H,W)
    returns:   (B,T,2,2) with xy ordering

    Important: avoid softplus here. These maps are sparse blobs, and softplus can
    make the whole frame nearly uniform, which collapses both centroids toward the center.
    """
    assert body_maps.ndim == 5 and body_maps.shape[1] == 2, tuple(body_maps.shape)
    B, C, T, H, W = body_maps.shape

    weights = body_maps - body_maps.amin(dim=(-1, -2), keepdim=True)
    weights = weights.clamp_min(0).pow(2) + eps
    weights = weights / weights.sum(dim=(-1, -2), keepdim=True).clamp_min(eps)

    ys = torch.arange(H, device=body_maps.device, dtype=body_maps.dtype) * float(dx)
    xs = torch.arange(W, device=body_maps.device, dtype=body_maps.dtype) * float(dx)
    y_grid = ys.view(1, 1, 1, H, 1)
    x_grid = xs.view(1, 1, 1, 1, W)

    x_cm = (weights * x_grid).sum(dim=(-1, -2))
    y_cm = (weights * y_grid).sum(dim=(-1, -2))

    pos = torch.stack([x_cm, y_cm], dim=-1)      # (B,2,T,2)
    return pos.permute(0, 2, 1, 3).contiguous()  # (B,T,2,2)


def estimate_velocities_from_positions_torch(positions_xy: torch.Tensor, dt_saved: torch.Tensor) -> torch.Tensor:
    pos = positions_xy
    B, T, _, _ = pos.shape
    vel = torch.zeros_like(pos)
    if T < 2:
        return vel

    dt = dt_saved.view(B, 1, 1, 1).clamp_min(1e-8)
    vel[:, 1:-1] = (pos[:, 2:] - pos[:, :-2]) / (2.0 * dt)
    vel[:, 0] = (pos[:, 1] - pos[:, 0]) / dt[:, 0]
    vel[:, -1] = (pos[:, -1] - pos[:, -2]) / dt[:, 0]
    return vel


def estimate_accelerations_from_positions_torch(positions_xy: torch.Tensor, dt_saved: torch.Tensor) -> torch.Tensor:
    pos = positions_xy
    B, T, _, _ = pos.shape
    acc = torch.zeros_like(pos)
    if T < 3:
        return acc

    dt2 = (dt_saved.view(B, 1, 1, 1).clamp_min(1e-8) ** 2)
    acc[:, 1:-1] = (pos[:, 2:] - 2.0 * pos[:, 1:-1] + pos[:, :-2]) / dt2
    acc[:, 0] = acc[:, 1]
    acc[:, -1] = acc[:, -2]
    return acc


def compute_pairwise_acceleration_torch(
    positions_xy: torch.Tensor,
    masses: torch.Tensor,
    G: float,
    softening: torch.Tensor,
    dx: float,
) -> torch.Tensor:
    """
    positions_xy: (B,T,2,2)
    masses:       (B,2)
    softening:    (B,)
    returns:      (B,T,2,2)

    Important: use a minimum effective softening tied to dx so recovered centroids
    do not create singular 1/r^3 spikes when the maps overlap slightly.
    """
    p1 = positions_xy[:, :, 0, :]
    p2 = positions_xy[:, :, 1, :]
    r12 = p2 - p1

    eff_softening = torch.maximum(softening, torch.full_like(softening, float(dx)))
    eps2 = eff_softening.view(-1, 1, 1) ** 2
    r2 = (r12 * r12).sum(dim=-1, keepdim=True) + eps2
    inv_r3 = (r2 * torch.sqrt(r2)).clamp_min(1e-18).reciprocal()

    m1 = masses[:, 0].view(-1, 1, 1)
    m2 = masses[:, 1].view(-1, 1, 1)

    a1 = float(G) * m2 * r12 * inv_r3
    a2 = -float(G) * m1 * r12 * inv_r3

    return torch.stack([a1, a2], dim=2)


def make_newton_bodymap_physics_loss(
    *,
    dx: float,
    G: float,
    w_pos: float = 1.0,
    w_vel: float = 0.0,
    w_acc: float = 0.0,
    w_newton: float = 1.0,
):
    def physics_terms(maps_corr: torch.Tensor, cond: dict, positions_gt: torch.Tensor) -> dict[str, torch.Tensor]:
        pred_pos = body_maps_to_positions_torch(maps_corr, dx=float(dx))
        pos_loss = F.mse_loss(pred_pos, positions_gt)

        dt_saved = cond["dt_saved"]
        pred_vel = estimate_velocities_from_positions_torch(pred_pos, dt_saved)
        gt_vel = estimate_velocities_from_positions_torch(positions_gt, dt_saved)
        vel_loss = F.mse_loss(pred_vel, gt_vel)

        pred_acc = estimate_accelerations_from_positions_torch(pred_pos, dt_saved)
        gt_acc = estimate_accelerations_from_positions_torch(positions_gt, dt_saved)
        acc_loss = F.mse_loss(pred_acc, gt_acc)

        newton_acc = compute_pairwise_acceleration_torch(
            positions_xy=pred_pos,
            masses=cond["masses"],
            G=float(G),
            softening=cond["softening"],
            dx=float(dx),
        )
        newton_loss = F.mse_loss(pred_acc[:, 1:-1], newton_acc[:, 1:-1])

        total = (
            float(w_pos) * pos_loss
            + float(w_vel) * vel_loss
            + float(w_acc) * acc_loss
            + float(w_newton) * newton_loss
        )
        return {
            "total": total,
            "pos": pos_loss,
            "vel": vel_loss,
            "acc": acc_loss,
            "newton": newton_loss,
        }

    return physics_terms


@torch.no_grad()
def evaluate(
    model: PotentialCorrector3D,
    loader: DataLoader,
    physics_terms_fn,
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
    total_phys_pos = 0.0
    total_phys_vel = 0.0
    total_phys_acc = 0.0
    total_phys_newton = 0.0
    n = 0

    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else nullcontext()

    for bidx, batch in enumerate(loader):
        if bidx >= max_batches:
            break

        maps_pred, maps_gt, cond, positions_gt = batch
        maps_pred = maps_pred.to(device, non_blocking=True)
        maps_gt = maps_gt.to(device, non_blocking=True)
        positions_gt = positions_gt.to(device, non_blocking=True)
        cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

        with autocast_ctx:
            maps_corr = model(maps_pred, {"maps": cond["maps"], "vec": cond["vec"]})
            sup = F.mse_loss(maps_corr, maps_gt)
            stay = F.mse_loss(maps_corr, maps_pred)

        cond_phys = {
            k: (v.float() if torch.is_floating_point(v) else v)
            for k, v in cond.items()
        }
        phys_terms = physics_terms_fn(maps_corr.float(), cond_phys, positions_gt.float())
        phys = phys_terms["total"]
        loss = w_sup * sup + w_stay * stay + w_phys * phys

        total_loss += float(loss.detach().cpu())
        total_sup += float(sup.detach().cpu())
        total_stay += float(stay.detach().cpu())
        total_phys += float(phys.detach().cpu())
        total_phys_pos += float(phys_terms["pos"].detach().cpu())
        total_phys_vel += float(phys_terms["vel"].detach().cpu())
        total_phys_acc += float(phys_terms["acc"].detach().cpu())
        total_phys_newton += float(phys_terms["newton"].detach().cpu())
        n += 1

    if n == 0:
        return {
            "loss": 0.0,
            "sup": 0.0,
            "stay": 0.0,
            "phys": 0.0,
            "phys_pos": 0.0,
            "phys_vel": 0.0,
            "phys_acc": 0.0,
            "phys_newton": 0.0,
        }

    return {
        "loss": total_loss / n,
        "sup": total_sup / n,
        "stay": total_stay / n,
        "phys": total_phys / n,
        "phys_pos": total_phys_pos / n,
        "phys_vel": total_phys_vel / n,
        "phys_acc": total_phys_acc / n,
        "phys_newton": total_phys_newton / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base_ch", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--w_sup", type=float, default=1.0)
    ap.add_argument("--w_stay", type=float, default=0.05)
    ap.add_argument("--w_phys", type=float, default=0.01)
    ap.add_argument("--w_pos", type=float, default=1.0)
    ap.add_argument("--w_vel", type=float, default=0.01)
    ap.add_argument("--w_acc", type=float, default=0.01)
    ap.add_argument("--w_newton", type=float, default=0.05)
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

    dataset = NewtonCorrectorCacheDataset(args.cache_dir)
    with open(os.path.join(args.cache_dir, "meta.pkl"), "rb") as f:
        meta = pickle.load(f)
    assert meta.get("data_kind") == "newton_body_maps", "Corrector cache is not a Newtonian body-map cache"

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
    _, maps_gt0, cond0, _ = sample
    field_ch = int(maps_gt0.shape[0])
    cond_map_ch = int(cond0["maps"].shape[0])
    cond_vec_dim = int(cond0["vec"].shape[0])

    model_cfg = PotentialCorrectorConfig(
        field_ch=field_ch,
        cond_map_ch=cond_map_ch,
        cond_vec_dim=cond_vec_dim,
        vec_embed_ch=16,
        base_ch=args.base_ch,
        depth=args.depth,
        dropout=args.dropout,
    )
    model = PotentialCorrector3D(model_cfg).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else None

    physics_terms_fn = make_newton_bodymap_physics_loss(
        dx=float(meta["dx"]),
        G=float(meta["G"]),
        w_pos=float(args.w_pos),
        w_vel=float(args.w_vel),
        w_acc=float(args.w_acc),
        w_newton=float(args.w_newton),
    )

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("checkpoints", "gravity_corrector_newton", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join(args.out_dir, "tb"))
    best_val = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()

        train_total = 0.0
        train_sup_total = 0.0
        train_stay_total = 0.0
        train_phys_total = 0.0
        train_phys_pos_total = 0.0
        train_phys_vel_total = 0.0
        train_phys_acc_total = 0.0
        train_phys_newton_total = 0.0
        n_train = 0

        for batch in train_dl:
            maps_pred, maps_gt, cond, positions_gt = batch
            maps_pred = maps_pred.to(device, non_blocking=True)
            maps_gt = maps_gt.to(device, non_blocking=True)
            positions_gt = positions_gt.to(device, non_blocking=True)
            cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

            optimizer.zero_grad(set_to_none=True)

            if autocast_ctx is not None:
                with autocast_ctx:
                    maps_corr = model(maps_pred, {"maps": cond["maps"], "vec": cond["vec"]})
                    sup = F.mse_loss(maps_corr, maps_gt)
                    stay = F.mse_loss(maps_corr, maps_pred)

                cond_phys = {
                    k: (v.float() if torch.is_floating_point(v) else v)
                    for k, v in cond.items()
                }
                phys_terms = physics_terms_fn(maps_corr.float(), cond_phys, positions_gt.float())
                phys = phys_terms["total"]
                loss = args.w_sup * sup + args.w_stay * stay + args.w_phys * phys
            else:
                maps_corr = model(maps_pred, {"maps": cond["maps"], "vec": cond["vec"]})
                sup = F.mse_loss(maps_corr, maps_gt)
                stay = F.mse_loss(maps_corr, maps_pred)
                phys_terms = physics_terms_fn(maps_corr, cond, positions_gt)
                phys = phys_terms["total"]
                loss = args.w_sup * sup + args.w_stay * stay + args.w_phys * phys

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()

            bs = maps_pred.shape[0]
            train_total += float(loss.detach().cpu()) * bs
            train_sup_total += float(sup.detach().cpu()) * bs
            train_stay_total += float(stay.detach().cpu()) * bs
            train_phys_total += float(phys.detach().cpu()) * bs
            train_phys_pos_total += float(phys_terms["pos"].detach().cpu()) * bs
            train_phys_vel_total += float(phys_terms["vel"].detach().cpu()) * bs
            train_phys_acc_total += float(phys_terms["acc"].detach().cpu()) * bs
            train_phys_newton_total += float(phys_terms["newton"].detach().cpu()) * bs
            n_train += bs

            writer.add_scalar("train_step/loss_total", float(loss.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_sup", float(sup.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_stay", float(stay.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_phys", float(phys.detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_phys_pos", float(phys_terms["pos"].detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_phys_vel", float(phys_terms["vel"].detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_phys_acc", float(phys_terms["acc"].detach().cpu()), global_step)
            writer.add_scalar("train_step/loss_phys_newton", float(phys_terms["newton"].detach().cpu()), global_step)
            global_step += 1

        train_metrics = {
            "loss": train_total / max(n_train, 1),
            "sup": train_sup_total / max(n_train, 1),
            "stay": train_stay_total / max(n_train, 1),
            "phys": train_phys_total / max(n_train, 1),
            "phys_pos": train_phys_pos_total / max(n_train, 1),
            "phys_vel": train_phys_vel_total / max(n_train, 1),
            "phys_acc": train_phys_acc_total / max(n_train, 1),
            "phys_newton": train_phys_newton_total / max(n_train, 1),
        }

        val_metrics = evaluate(
            model=model,
            loader=val_dl,
            physics_terms_fn=physics_terms_fn,
            device=device,
            amp_enabled=amp_enabled,
            w_sup=float(args.w_sup),
            w_stay=float(args.w_stay),
            w_phys=float(args.w_phys),
            max_batches=int(args.val_batches),
        )

        writer.add_scalar("train_epoch/loss_total", train_metrics["loss"], epoch)
        writer.add_scalar("train_epoch/loss_sup", train_metrics["sup"], epoch)
        writer.add_scalar("train_epoch/loss_stay", train_metrics["stay"], epoch)
        writer.add_scalar("train_epoch/loss_phys", train_metrics["phys"], epoch)
        writer.add_scalar("train_epoch/loss_phys_pos", train_metrics["phys_pos"], epoch)
        writer.add_scalar("train_epoch/loss_phys_vel", train_metrics["phys_vel"], epoch)
        writer.add_scalar("train_epoch/loss_phys_acc", train_metrics["phys_acc"], epoch)
        writer.add_scalar("train_epoch/loss_phys_newton", train_metrics["phys_newton"], epoch)

        writer.add_scalar("val/loss_total", val_metrics["loss"], epoch)
        writer.add_scalar("val/loss_sup", val_metrics["sup"], epoch)
        writer.add_scalar("val/loss_stay", val_metrics["stay"], epoch)
        writer.add_scalar("val/loss_phys", val_metrics["phys"], epoch)
        writer.add_scalar("val/loss_phys_pos", val_metrics["phys_pos"], epoch)
        writer.add_scalar("val/loss_phys_vel", val_metrics["phys_vel"], epoch)
        writer.add_scalar("val/loss_phys_acc", val_metrics["phys_acc"], epoch)
        writer.add_scalar("val/loss_phys_newton", val_metrics["phys_newton"], epoch)

        print(
            f"[epoch {epoch:03d}] "
            f"train_total={train_metrics['loss']:.6f} "
            f"train_sup={train_metrics['sup']:.6f} "
            f"train_stay={train_metrics['stay']:.6f} "
            f"train_phys={train_metrics['phys']:.6f} "
            f"train_phys_pos={train_metrics['phys_pos']:.6f} "
            f"train_phys_vel={train_metrics['phys_vel']:.6f} "
            f"train_phys_acc={train_metrics['phys_acc']:.6f} "
            f"train_phys_newton={train_metrics['phys_newton']:.6f} | "
            f"val_total={val_metrics['loss']:.6f} "
            f"val_sup={val_metrics['sup']:.6f} "
            f"val_stay={val_metrics['stay']:.6f} "
            f"val_phys={val_metrics['phys']:.6f} "
            f"val_phys_pos={val_metrics['phys_pos']:.6f} "
            f"val_phys_vel={val_metrics['phys_vel']:.6f} "
            f"val_phys_acc={val_metrics['phys_acc']:.6f} "
            f"val_phys_newton={val_metrics['phys_newton']:.6f}"
        )

        ckpt = {
            "state_dict": model.state_dict(),
            "data_kind": "newton_body_maps",
            "model_cfg": asdict(model_cfg),
            "cache_dir": args.cache_dir,
            "weights": {
                "w_sup": float(args.w_sup),
                "w_stay": float(args.w_stay),
                "w_phys": float(args.w_phys),
                "w_pos": float(args.w_pos),
                "w_vel": float(args.w_vel),
                "w_acc": float(args.w_acc),
                "w_newton": float(args.w_newton),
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