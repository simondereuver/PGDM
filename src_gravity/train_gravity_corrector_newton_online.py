from __future__ import annotations

import argparse
import os
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter

from src.data.gravity_dataloader import (
    GravityLDMDataset,
    load_or_generate_gravity_potential,
)
from src.corrector.potential_corrector import PotentialCorrector3D, PotentialCorrectorConfig
from src.diffusion.VAE import VAE3D
from src.diffusion.diffusion import edm_heun_sampler
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.model_unet import Unet


class OnlineNewtonCorrectorDataset(Dataset):
    """
    Wraps GravityLDMDataset and augments cond with per-sample dt_saved/softening,
    which the online physics loss needs.
    """

    def __init__(
        self,
        *,
        raw_maps: np.ndarray,
        raw_positions: np.ndarray,
        params_list: list,
        indices: np.ndarray,
        T: int,
        H: int,
        W: int,
    ):
        self.base = GravityLDMDataset(
            raw_maps=raw_maps,
            raw_positions=raw_positions,
            params_list=params_list,
            T=T,
            H=H,
            W=W,
        )
        self.params_list = params_list
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return int(len(self.indices))

    def __getitem__(self, idx):
        src_idx = int(self.indices[idx])
        x0_maps, cond, positions_gt = self.base[src_idx]
        p = self.params_list[src_idx]
        cond = dict(cond)
        cond["dt_saved"] = torch.tensor(float(p["dt_saved"]), dtype=torch.float32)
        cond["softening"] = torch.tensor(float(p.get("softening", 0.0)), dtype=torch.float32)
        cond["source_index"] = torch.tensor(src_idx, dtype=torch.int64)
        return x0_maps, cond, positions_gt


def collate_fn_online_corrector(batch):
    x0s, conds, positions = zip(*batch)
    x0_b = torch.stack(x0s, dim=0)        # (B,2,T,H,W)
    pos_b = torch.stack(positions, dim=0) # (B,T,2,2)
    cond_b = {
        "maps": torch.stack([c["maps"] for c in conds], dim=0),
        "vec": torch.stack([c["vec"] for c in conds], dim=0),
        "masses": torch.stack([c["masses"] for c in conds], dim=0),
        "init_pos": torch.stack([c["init_pos"] for c in conds], dim=0),
        "init_vel": torch.stack([c["init_vel"] for c in conds], dim=0),
        "dt_saved": torch.stack([c["dt_saved"] for c in conds], dim=0),
        "softening": torch.stack([c["softening"] for c in conds], dim=0),
        "source_index": torch.stack([c["source_index"] for c in conds], dim=0),
    }
    return x0_b, cond_b, pos_b


def make_or_load_split_indices(
    *,
    n: int,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    seed: int = 42,
    save_path: str | None = None,
):
    assert 0 < train_frac < 1
    assert 0 < val_frac < 1
    assert train_frac + val_frac < 1

    if save_path is not None and os.path.exists(save_path):
        z = np.load(save_path)
        return z["train"], z["val"], z["test"]

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    idx_train = perm[:n_train]
    idx_val = perm[n_train:n_train + n_val]
    idx_test = perm[n_train + n_val:]

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(save_path, train=idx_train, val=idx_val, test=idx_test)

    return idx_train, idx_val, idx_test


def make_latent_norm_fns(dm: dict, device: torch.device):
    ln = dm.get("latent_norm", None)
    if ln is None:
        raise KeyError("DM checkpoint missing latent_norm")

    mode = str(ln.get("mode", "global")).lower()
    if mode == "per_channel":
        mean_c = torch.as_tensor(ln["per_channel"]["mean_c"], dtype=torch.float32, device=device)
        std_c = torch.as_tensor(ln["per_channel"]["std_c"], dtype=torch.float32, device=device).clamp_min(1e-6)

        def norm(z_raw: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)
            return (z_raw - mean_c.view(view)) / std_c.view(view)

        def unnorm(z_n: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * std_c.view(view) + mean_c.view(view)

        return norm, unnorm, "per_channel"

    mean = float(ln["global"]["mean"])
    std = max(float(ln["global"]["std"]), 1e-6)

    def norm(z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - mean) / std

    def unnorm(z_n: torch.Tensor) -> torch.Tensor:
        return z_n * std + mean

    return norm, unnorm, "global"


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def body_maps_to_positions_torch(body_maps: torch.Tensor, dx: float, eps: float = 1e-8) -> torch.Tensor:
    """
    body_maps: (B,2,T,H,W)
    returns:   (B,T,2,2) with xy ordering
    """
    assert body_maps.ndim == 5 and body_maps.shape[1] == 2, tuple(body_maps.shape)
    B, C, T, H, W = body_maps.shape

    weights = F.softplus(body_maps)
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

    dt2 = dt_saved.view(B, 1, 1, 1).clamp_min(1e-8) ** 2
    acc[:, 1:-1] = (pos[:, 2:] - 2.0 * pos[:, 1:-1] + pos[:, :-2]) / dt2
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

    eps2 = softening.view(-1, 1, 1) ** 2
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
    def physics_loss(maps_corr: torch.Tensor, cond: dict, positions_gt: torch.Tensor) -> torch.Tensor:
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
        )
        newton_loss = F.mse_loss(pred_acc[:, 1:-1], newton_acc[:, 1:-1])

        return (
            float(w_pos) * pos_loss
            + float(w_vel) * vel_loss
            + float(w_acc) * acc_loss
            + float(w_newton) * newton_loss
        )

    return physics_loss


def build_dm(dm_ckpt_path: str, device: torch.device):
    dm = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)
    assert dm.get("data_kind") == "newton_body_maps", "DM checkpoint is not a Newtonian body-map model"

    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])
    latent_dim = int(dm["edm"]["input_dims"][0])
    cond_map_channels = int(dm["cond"]["map_channels"])
    cond_vec_dim = int(dm["cond"]["vec_dim"])

    sig_embed = SigmaEmbedderSinCos(512)
    unet = Unet(
        in_dim=H // 4,
        in_ch=latent_dim,
        out_ch=latent_dim,
        seq_len=T,
        temb_ch=512,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=2,
        dropout=0.1,
        cond_map_channels=cond_map_channels,
        cond_vec_dim=cond_vec_dim,
    ).to(device)

    model = EDMPrecond(net=unet, input_dims=tuple(dm["edm"]["input_dims"])).to(device)
    model.load_state_dict(dm["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, dm


def build_vae(vae_ckpt_path: str, device: torch.device):
    ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt.get("data_kind") == "newton_body_maps", "VAE checkpoint is not a Newtonian body-map model"

    vae = VAE3D(
        latent_dim=int(ckpt["latent_dim"]),
        in_ch=int(ckpt["in_ch"]),
        out_ch=int(ckpt["out_ch"]),
        base_ch=int(ckpt["base_ch"]),
        num_downsamples=int(ckpt["num_downsamples"]),
    ).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae, ckpt


def sample_dm_batch(
    *,
    x0_maps: torch.Tensor,
    cond: dict,
    dm_model: EDMPrecond,
    vae: VAE3D,
    norm_lat,
    unnorm_lat,
    sigmas: torch.Tensor,
) -> torch.Tensor:
    """
    Returns frozen DM predictions in map-space: (B,2,T,H,W)
    """
    with torch.no_grad():
        mu, _ = vae.encoder(x0_maps)
        z0_raw = mu.float()
        _z0 = norm_lat(z0_raw)  # kept here in case you want recon-style debugging later

        xt0 = torch.randn_like(z0_raw) * sigmas[0]
        z_gen = edm_heun_sampler(model=dm_model, sigmas=sigmas, xt=xt0, cond=cond)
        z_gen_raw = unnorm_lat(z_gen)
        maps_pred = vae.decoder(z_gen_raw).float()
    return maps_pred


@torch.no_grad()
def evaluate(
    *,
    corrector: PotentialCorrector3D,
    loader: DataLoader,
    dm_model: EDMPrecond,
    vae: VAE3D,
    norm_lat,
    unnorm_lat,
    sigmas: torch.Tensor,
    physics_fn,
    device: torch.device,
    amp_enabled: bool,
    w_sup: float,
    w_stay: float,
    w_phys: float,
    max_batches: int = 32,
):
    corrector.eval()
    total_loss = 0.0
    total_sup = 0.0
    total_stay = 0.0
    total_phys = 0.0
    n = 0

    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else nullcontext()

    for bidx, batch in enumerate(loader):
        if bidx >= max_batches:
            break

        x0_maps, cond, positions_gt = batch
        x0_maps = x0_maps.to(device, non_blocking=True)
        positions_gt = positions_gt.to(device, non_blocking=True)
        cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

        maps_pred = sample_dm_batch(
            x0_maps=x0_maps,
            cond=cond,
            dm_model=dm_model,
            vae=vae,
            norm_lat=norm_lat,
            unnorm_lat=unnorm_lat,
            sigmas=sigmas,
        )

        with autocast_ctx:
            maps_corr = corrector(maps_pred, {"maps": cond["maps"], "vec": cond["vec"]})
            sup = F.mse_loss(maps_corr, x0_maps)
            stay = F.mse_loss(maps_corr, maps_pred)
            phys = physics_fn(maps_corr, cond, positions_gt)
            loss = w_sup * sup + w_stay * stay + w_phys * phys

        total_loss += float(loss.detach().cpu())
        total_sup += float(sup.detach().cpu())
        total_stay += float(stay.detach().cpu())
        total_phys += float(phys.detach().cpu())
        n += 1

        del x0_maps, cond, positions_gt, maps_pred, maps_corr, sup, stay, phys, loss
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
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--B", type=int, default=4096)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base_ch", type=int, default=32)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--w_sup", type=float, default=1.0)
    ap.add_argument("--w_stay", type=float, default=0.05)
    ap.add_argument("--w_phys", type=float, default=0.10)
    ap.add_argument("--w_pos", type=float, default=1.0)
    ap.add_argument("--w_vel", type=float, default=0.05)
    ap.add_argument("--w_acc", type=float, default=0.05)
    ap.add_argument("--w_newton", type=float, default=0.25)
    ap.add_argument("--val_batches", type=int, default=16)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = torch.cuda.is_available()

    print("Running:", __file__)
    print("Using device:", device)

    dm_model, dm = build_dm(args.dm_ckpt, device)
    vae, _ = build_vae(dm["vae_ckpt"], device)
    norm_lat, unnorm_lat, norm_mode = make_latent_norm_fns(dm, device)
    print("[latent_norm] mode:", norm_mode)

    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])

    split_path = str(dm.get("split", {}).get("path", "")).strip()
    if not split_path:
        split_path = os.path.join(
            "data",
            "gravity_newton",
            "splits",
            f"splits_{H}x{W}_T{T}_B{int(args.B)}_seed42.npz",
        )

    B_source = int(dm.get("split", {}).get("n", args.B))
    raw_maps, raw_positions, params_list = load_or_generate_gravity_potential(
        H=H,
        W=W,
        T=T,
        B=B_source,
        include_positions=True,
        seed=0,
        generation_chunk_size=32,
    )

    idx_train, idx_val, idx_test = make_or_load_split_indices(
        n=B_source,
        train_frac=0.8,
        val_frac=0.1,
        seed=42,
        save_path=split_path,
    )
    print(f"[Split] train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")

    train_ds = OnlineNewtonCorrectorDataset(
        raw_maps=raw_maps,
        raw_positions=raw_positions,
        params_list=params_list,
        indices=idx_train,
        T=T,
        H=H,
        W=W,
    )
    val_ds = OnlineNewtonCorrectorDataset(
        raw_maps=raw_maps,
        raw_positions=raw_positions,
        params_list=params_list,
        indices=idx_val,
        T=T,
        H=H,
        W=W,
    )

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
        collate_fn=collate_fn_online_corrector,
    )
    val_dl = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
        collate_fn=collate_fn_online_corrector,
    )

    sample_x, sample_cond, _sample_pos = next(iter(train_dl))
    print("[sanity] x0:", tuple(sample_x.shape))
    print("[sanity] cond maps:", tuple(sample_cond["maps"].shape))
    print("[sanity] cond vec:", tuple(sample_cond["vec"].shape))
    assert sample_x.ndim == 5 and sample_x.shape[1] == 2
    assert sample_cond["maps"].ndim == 4 and sample_cond["maps"].shape[1] == 2
    assert sample_cond["vec"].ndim == 2 and sample_cond["vec"].shape[1] == 10

    model_cfg = PotentialCorrectorConfig(
        field_ch=2,
        cond_map_ch=2,
        cond_vec_dim=10,
        vec_embed_ch=16,
        base_ch=args.base_ch,
        depth=args.depth,
        dropout=args.dropout,
    )
    corrector = PotentialCorrector3D(model_cfg).to(device)

    optimizer = torch.optim.AdamW(corrector.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if amp_enabled else None

    sigmas = karras_sigmas(
        sigma_min=float(dm["schedule"]["sigma_min"]),
        sigma_max=float(dm["schedule"]["sigma_max"]),
        steps=int(args.steps),
        rho=float(args.rho),
        device=device,
    )

    physics_fn = make_newton_bodymap_physics_loss(
        dx=float(params_list[0]["dx"]),
        G=float(params_list[0].get("G", 1.0)),
        w_pos=float(args.w_pos),
        w_vel=float(args.w_vel),
        w_acc=float(args.w_acc),
        w_newton=float(args.w_newton),
    )

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("checkpoints", "gravity_corrector_newton_online", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=os.path.join(args.out_dir, "tb"))
    best_val = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        corrector.train()

        for batch in train_dl:
            x0_maps, cond, positions_gt = batch
            x0_maps = x0_maps.to(device, non_blocking=True)
            positions_gt = positions_gt.to(device, non_blocking=True)
            cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

            maps_pred = sample_dm_batch(
                x0_maps=x0_maps,
                cond=cond,
                dm_model=dm_model,
                vae=vae,
                norm_lat=norm_lat,
                unnorm_lat=unnorm_lat,
                sigmas=sigmas,
            )

            optimizer.zero_grad(set_to_none=True)

            if autocast_ctx is not None:
                with autocast_ctx:
                    maps_corr = corrector(maps_pred, {"maps": cond["maps"], "vec": cond["vec"]})
                    sup = F.mse_loss(maps_corr, x0_maps)
                    stay = F.mse_loss(maps_corr, maps_pred)
                    phys = physics_fn(maps_corr, cond, positions_gt)
                    loss = args.w_sup * sup + args.w_stay * stay + args.w_phys * phys
            else:
                maps_corr = corrector(maps_pred, {"maps": cond["maps"], "vec": cond["vec"]})
                sup = F.mse_loss(maps_corr, x0_maps)
                stay = F.mse_loss(maps_corr, maps_pred)
                phys = physics_fn(maps_corr, cond, positions_gt)
                loss = args.w_sup * sup + args.w_stay * stay + args.w_phys * phys

            grad_scaler.scale(loss).backward()
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(corrector.parameters(), 1.0)
            grad_scaler.step(optimizer)
            grad_scaler.update()

            writer.add_scalar("train/loss_total", float(loss.detach().cpu()), global_step)
            writer.add_scalar("train/loss_sup", float(sup.detach().cpu()), global_step)
            writer.add_scalar("train/loss_stay", float(stay.detach().cpu()), global_step)
            writer.add_scalar("train/loss_phys", float(phys.detach().cpu()), global_step)
            global_step += 1

            del x0_maps, cond, positions_gt, maps_pred, maps_corr, sup, stay, phys, loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        val_metrics = evaluate(
            corrector=corrector,
            loader=val_dl,
            dm_model=dm_model,
            vae=vae,
            norm_lat=norm_lat,
            unnorm_lat=unnorm_lat,
            sigmas=sigmas,
            physics_fn=physics_fn,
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
            "state_dict": corrector.state_dict(),
            "data_kind": "newton_body_maps",
            "model_cfg": asdict(model_cfg),
            "dm_ckpt": args.dm_ckpt,
            "weights": {
                "w_sup": float(args.w_sup),
                "w_stay": float(args.w_stay),
                "w_phys": float(args.w_phys),
                "w_pos": float(args.w_pos),
                "w_vel": float(args.w_vel),
                "w_acc": float(args.w_acc),
                "w_newton": float(args.w_newton),
            },
            "sampler": {
                "steps": int(args.steps),
                "rho": float(args.rho),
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