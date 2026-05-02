from __future__ import annotations

import os
from contextlib import nullcontext
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter

from src.corrector.trajectory_corrector import softargmin_positions_from_phi
from src.data.gravity_dataloader_residual import (
    CACHE_VERSION,
    GravityLDMResidualDataset,
    compute_or_load_global_phi_stats,
    compute_or_load_global_residual_stats,
    load_or_generate_gravity_potential,
)
from src.diffusion.VAE import VAE3D, vae_loss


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


class GravityVAESequenceResidualDataset(Dataset):
    """
    Return:
      x_resid:  (1,T,H,W)   normalized residual target
      phi0_map: (1,H,W)     normalized physical phi0 conditioning map
      pos:      (T,2)
    """

    def __init__(
        self,
        *,
        raw_maps: np.ndarray,
        raw_positions: np.ndarray,
        params_list: list,
        T: int,
        H: int,
        W: int,
        residual_global_mu: float,
        residual_global_std: float,
        phi0_global_mu: float,
        phi0_global_std: float,
    ):
        self.base = GravityLDMResidualDataset(
            raw_maps=raw_maps,
            raw_positions=raw_positions,
            params_list=params_list,
            T=T,
            H=H,
            W=W,
            residual_global_mu=residual_global_mu,
            residual_global_std=residual_global_std,
            phi0_global_mu=phi0_global_mu,
            phi0_global_std=phi0_global_std,
        )

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x_resid, cond, positions_gt = self.base[idx]
        return x_resid, cond["maps"], positions_gt


def make_subset_loader(
    base_ds,
    indices: np.ndarray,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    drop_last: bool,
):
    subset = Subset(base_ds, indices.tolist())
    dl = DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return subset, dl


def amp_ctx(device: torch.device):
    if device.type == "cuda":
        return autocast("cuda", dtype=torch.float16)
    return nullcontext()


@torch.no_grad()
def residual_to_physical(
    resid_model: torch.Tensor,
    phi0_model: torch.Tensor,
    *,
    residual_mu: float,
    residual_std: float,
    phi0_mu: float,
    phi0_std: float,
) -> torch.Tensor:
    resid_phys = resid_model.float() * float(residual_std) + float(residual_mu)
    phi0_phys = phi0_model.float() * float(phi0_std) + float(phi0_mu)
    return resid_phys + phi0_phys.unsqueeze(2)


@torch.no_grad()
def position_error_pix_per_sample(
    phi_hat: torch.Tensor,
    positions_gt: torch.Tensor,
    *,
    dx: float,
    softargmin_beta: float = 12.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    pos_hat = softargmin_positions_from_phi(
        phi_hat.float(),
        dx=float(dx),
        beta=float(softargmin_beta),
    )
    pos_err_pix_ps = torch.norm(
        (pos_hat - positions_gt.float()) / float(dx),
        dim=-1,
    ).mean(dim=1)
    return pos_err_pix_ps, pos_hat


def spatial_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    gx_p = 0.5 * (pred[..., 1:-1, 2:] - pred[..., 1:-1, :-2])
    gx_t = 0.5 * (target[..., 1:-1, 2:] - target[..., 1:-1, :-2])
    gy_p = 0.5 * (pred[..., 2:, 1:-1] - pred[..., :-2, 1:-1])
    gy_t = 0.5 * (target[..., 2:, 1:-1] - target[..., :-2, 1:-1])
    return ((gx_p - gx_t).pow(2) + (gy_p - gy_t).pow(2)).mean()


def laplacian_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    cp = pred[..., 1:-1, 1:-1]
    ct = target[..., 1:-1, 1:-1]

    lap_p = pred[..., 1:-1, 2:] + pred[..., 1:-1, :-2] + pred[..., 2:, 1:-1] + pred[..., :-2, 1:-1] - 4.0 * cp
    lap_t = target[..., 1:-1, 2:] + target[..., 1:-1, :-2] + target[..., 2:, 1:-1] + target[..., :-2, 1:-1] - 4.0 * ct
    return (lap_p - lap_t).pow(2).mean()


def temporal_consistency_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    second_diff_ratio: float = 0.25,
) -> torch.Tensor:
    if pred.shape != target.shape:
        raise ValueError(f"pred shape {tuple(pred.shape)} != target shape {tuple(target.shape)}")
    if pred.ndim != 5:
        raise ValueError(f"Expected 5D tensors (B,C,T,H,W), got {tuple(pred.shape)}")

    T = pred.shape[2]
    loss = pred.new_zeros(())

    if T >= 2:
        d1_p = pred[:, :, 1:] - pred[:, :, :-1]
        d1_t = target[:, :, 1:] - target[:, :, :-1]
        loss = loss + (d1_p - d1_t).pow(2).mean()

    if T >= 3 and float(second_diff_ratio) > 0.0:
        d2_p = pred[:, :, 2:] - 2.0 * pred[:, :, 1:-1] + pred[:, :, :-2]
        d2_t = target[:, :, 2:] - 2.0 * target[:, :, 1:-1] + target[:, :, :-2]
        loss = loss + float(second_diff_ratio) * (d2_p - d2_t).pow(2).mean()

    return loss


@torch.no_grad()
def evaluate_epoch(
    *,
    vae: torch.nn.Module,
    dl: DataLoader,
    device: torch.device,
    beta_now: float,
    w_grad: float,
    w_lap: float,
    w_temp: float,
    w_pos: float,
    temp_second_diff_ratio: float,
    dx: float,
    softargmin_beta: float,
    residual_mu: float,
    residual_std: float,
    phi0_mu: float,
    phi0_std: float,
):
    vae.eval()

    totals = {
        "loss_total": 0.0,
        "loss_recon": 0.0,
        "loss_kl": 0.0,
        "loss_grad": 0.0,
        "loss_lap": 0.0,
        "loss_temp": 0.0,
        "loss_pos": 0.0,
        "pos_err_pix": 0.0,
        "loss_recon_phys": 0.0,
    }
    n = 0

    with torch.no_grad():
        for x_resid, phi0_map, positions_gt in dl:
            x_resid = x_resid.to(device, non_blocking=True)
            phi0_map = phi0_map.to(device, non_blocking=True)
            positions_gt = positions_gt.to(device, non_blocking=True)

            with amp_ctx(device):
                recon, mu, logvar = vae(x_resid)
                base_total, recon_loss, kl = vae_loss(recon, x_resid, mu, logvar, beta=float(beta_now))

                grad_loss = spatial_gradient_loss(recon, x_resid)
                lap_loss = laplacian_loss(recon, x_resid)
                temp_loss = temporal_consistency_loss(
                    recon,
                    x_resid,
                    second_diff_ratio=float(temp_second_diff_ratio),
                )

                recon_phys = residual_to_physical(
                    recon,
                    phi0_map,
                    residual_mu=float(residual_mu),
                    residual_std=float(residual_std),
                    phi0_mu=float(phi0_mu),
                    phi0_std=float(phi0_std),
                )
                target_phys = residual_to_physical(
                    x_resid,
                    phi0_map,
                    residual_mu=float(residual_mu),
                    residual_std=float(residual_std),
                    phi0_mu=float(phi0_mu),
                    phi0_std=float(phi0_std),
                )
                pos_err_pix_ps, _ = position_error_pix_per_sample(
                    recon_phys,
                    positions_gt,
                    dx=float(dx),
                    softargmin_beta=float(softargmin_beta),
                )
                pos_loss = pos_err_pix_ps.mean()
                recon_phys_loss = F.mse_loss(recon_phys, target_phys, reduction="mean")

                total = (
                    base_total
                    + float(w_grad) * grad_loss
                    + float(w_lap) * lap_loss
                    + float(w_temp) * temp_loss
                    + float(w_pos) * pos_loss
                )

            bs = x_resid.shape[0]
            totals["loss_total"] += float(total.detach().cpu()) * bs
            totals["loss_recon"] += float(recon_loss.detach().cpu()) * bs
            totals["loss_kl"] += float(kl.detach().cpu()) * bs
            totals["loss_grad"] += float(grad_loss.detach().cpu()) * bs
            totals["loss_lap"] += float(lap_loss.detach().cpu()) * bs
            totals["loss_temp"] += float(temp_loss.detach().cpu()) * bs
            totals["loss_pos"] += float(pos_loss.detach().cpu()) * bs
            totals["pos_err_pix"] += float(pos_loss.detach().cpu()) * bs
            totals["loss_recon_phys"] += float(recon_phys_loss.detach().cpu()) * bs
            n += bs

    if n == 0:
        return {k: 0.0 for k in totals}
    return {k: v / n for k, v in totals.items()}


def main():
    H = W = 128
    T = 32
    B = 4096
    train_B = 4096

    batch_size = 8
    num_workers = 0 if os.name == "nt" else 8

    latent_dim = 64
    base_ch = 32
    num_downsamples = 2
    epochs = 80
    lr = 1e-4

    beta_final = 1e-4
    beta_warmup_epochs = 10

    w_grad = 0.05
    w_lap = 0.01
    w_temp = 0.05
    w_pos = 0.02
    temp_second_diff_ratio = 0.25
    softargmin_beta = 12.0

    TRAIN_FRAC = 0.8
    VAL_FRAC = 0.1
    SPLIT_SEED = 42
    NORM_EPS = 1e-6
    DATASET_TAG = CACHE_VERSION

    raw_maps, raw_positions, params_list = load_or_generate_gravity_potential(
        H=H,
        W=W,
        T=T,
        B=B,
        include_positions=True,
        seed=0,
        generation_chunk_size=32,
    )

    raw_maps = raw_maps[:train_B]
    raw_positions = raw_positions[:train_B]
    params_list = params_list[:train_B]

    split_path = os.path.join(
        "data",
        "gravity_newton",
        "splits",
        f"single_mass_splits_{DATASET_TAG}_{H}x{W}_T{T}_B{train_B}_seed{SPLIT_SEED}.npz",
    )
    idx_train, idx_val, idx_test = make_or_load_split_indices(
        n=train_B,
        train_frac=TRAIN_FRAC,
        val_frac=VAL_FRAC,
        seed=SPLIT_SEED,
        save_path=split_path,
    )
    print(f"[Split] train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")

    phi0_stats_path = os.path.join(
        "data",
        "gravity_newton",
        "norm_stats",
        f"single_mass_phi0_global_fixed_{DATASET_TAG}_{H}x{W}_T{T}_B{train_B}_seed{SPLIT_SEED}.npz",
    )
    phi0_norm = compute_or_load_global_phi_stats(
        raw_maps=raw_maps,
        train_indices=idx_train.tolist(),
        save_path=phi0_stats_path,
        eps=NORM_EPS,
    )
    phi0_mu = float(phi0_norm["mu"])
    phi0_std = float(phi0_norm["std"])
    print(f"[phi0 norm] mode={phi0_norm['mode']} mu={phi0_mu:+.6e} std={phi0_std:.6e}")

    residual_stats_path = os.path.join(
        "data",
        "gravity_newton",
        "norm_stats",
        f"single_mass_residual_global_fixed_{DATASET_TAG}_{H}x{W}_T{T}_B{train_B}_seed{SPLIT_SEED}.npz",
    )
    residual_norm = compute_or_load_global_residual_stats(
        raw_maps=raw_maps,
        train_indices=idx_train.tolist(),
        save_path=residual_stats_path,
        eps=NORM_EPS,
    )
    residual_mu = float(residual_norm["mu"])
    residual_std = float(residual_norm["std"])
    print(f"[residual norm] mode={residual_norm['mode']} mu={residual_mu:+.6e} std={residual_std:.6e}")

    base_ds = GravityVAESequenceResidualDataset(
        raw_maps=raw_maps,
        raw_positions=raw_positions,
        params_list=params_list,
        T=T,
        H=H,
        W=W,
        residual_global_mu=residual_mu,
        residual_global_std=residual_std,
        phi0_global_mu=phi0_mu,
        phi0_global_std=phi0_std,
    )

    train_ds, train_dl = make_subset_loader(
        base_ds,
        idx_train,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        drop_last=True,
    )
    val_ds, val_dl = make_subset_loader(
        base_ds,
        idx_val,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
    )
    test_ds, test_dl = make_subset_loader(
        base_ds,
        idx_test,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print(f"[dataset] cache_version={DATASET_TAG}")

    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("Enabled TF32 for matmul/cudnn")
        except Exception:
            pass
    torch.set_float32_matmul_precision("high")

    dx = float(params_list[0].get("dx", 1.0))

    vae = VAE3D(
        latent_dim=latent_dim,
        in_ch=1,
        out_ch=1,
        base_ch=base_ch,
        num_downsamples=num_downsamples,
    ).to(device)
    optimizer = torch.optim.AdamW(vae.parameters(), lr=lr)
    grad_scaler = GradScaler("cuda", enabled=(device.type == "cuda"))

    x0, phi00, pos0 = next(iter(train_dl))
    print("[sanity] residual VAE batch shape:", tuple(x0.shape))
    print("[sanity] phi0 map shape:", tuple(phi00.shape))
    print("[sanity] positions shape:", tuple(pos0.shape))
    assert x0.ndim == 5 and x0.shape[1] == 1, f"Expected (B,1,T,H,W), got {tuple(x0.shape)}"

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", f"vae_gravity_single_mass_potential_residual_{DATASET_TAG}", run_id)
    ckpt_dir = os.path.join("checkpoints", f"vae_gravity_single_mass_potential_residual_{DATASET_TAG}", run_id)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    writer.add_text(
        "hparams",
        (
            f"cache_version={DATASET_TAG}, H={H}, W={W}, T={T}, B={B}, train_B={train_B}, "
            f"split=({len(idx_train)}/{len(idx_val)}/{len(idx_test)}), seed={SPLIT_SEED}, "
            f"batch_size={batch_size}, num_workers={num_workers}, "
            f"latent_dim={latent_dim}, base_ch={base_ch}, num_downsamples={num_downsamples}, "
            f"epochs={epochs}, lr={lr}, beta_final={beta_final}, beta_warmup_epochs={beta_warmup_epochs}, "
            f"w_grad={w_grad}, w_lap={w_lap}, w_temp={w_temp}, w_pos={w_pos}, "
            f"temp_second_diff_ratio={temp_second_diff_ratio}, softargmin_beta={softargmin_beta}, "
            f"residual_norm_mode=global_fixed, residual_mu={residual_mu}, residual_std={residual_std}, "
            f"phi0_norm_mode=global_fixed, phi0_mu={phi0_mu}, phi0_std={phi0_std}"
        ),
    )

    best_val = float("inf")

    try:
        for epoch in range(1, epochs + 1):
            vae.train()

            beta_now = beta_final * min(1.0, float(epoch) / max(1, int(beta_warmup_epochs)))

            train_totals = {
                "loss_total": 0.0,
                "loss_recon": 0.0,
                "loss_kl": 0.0,
                "loss_grad": 0.0,
                "loss_lap": 0.0,
                "loss_temp": 0.0,
                "loss_pos": 0.0,
                "pos_err_pix": 0.0,
                "loss_recon_phys": 0.0,
            }
            n_train = 0

            for x_resid, phi0_map, positions_gt in train_dl:
                x_resid = x_resid.to(device, non_blocking=True)
                phi0_map = phi0_map.to(device, non_blocking=True)
                positions_gt = positions_gt.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with amp_ctx(device):
                    recon, mu, logvar = vae(x_resid)
                    base_total, recon_loss, kl = vae_loss(recon, x_resid, mu, logvar, beta=float(beta_now))

                    grad_loss = spatial_gradient_loss(recon, x_resid)
                    lap_loss = laplacian_loss(recon, x_resid)
                    temp_loss = temporal_consistency_loss(
                        recon,
                        x_resid,
                        second_diff_ratio=float(temp_second_diff_ratio),
                    )

                    recon_phys = residual_to_physical(
                        recon,
                        phi0_map,
                        residual_mu=float(residual_mu),
                        residual_std=float(residual_std),
                        phi0_mu=float(phi0_mu),
                        phi0_std=float(phi0_std),
                    )
                    target_phys = residual_to_physical(
                        x_resid,
                        phi0_map,
                        residual_mu=float(residual_mu),
                        residual_std=float(residual_std),
                        phi0_mu=float(phi0_mu),
                        phi0_std=float(phi0_std),
                    )
                    pos_err_pix_ps, _ = position_error_pix_per_sample(
                        recon_phys,
                        positions_gt,
                        dx=float(dx),
                        softargmin_beta=float(softargmin_beta),
                    )
                    pos_loss = pos_err_pix_ps.mean()
                    recon_phys_loss = F.mse_loss(recon_phys, target_phys, reduction="mean")

                    total = (
                        base_total
                        + float(w_grad) * grad_loss
                        + float(w_lap) * lap_loss
                        + float(w_temp) * temp_loss
                        + float(w_pos) * pos_loss
                    )

                if device.type == "cuda":
                    grad_scaler.scale(total).backward()
                    grad_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                else:
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
                    optimizer.step()

                bs = x_resid.shape[0]
                train_totals["loss_total"] += float(total.detach().cpu()) * bs
                train_totals["loss_recon"] += float(recon_loss.detach().cpu()) * bs
                train_totals["loss_kl"] += float(kl.detach().cpu()) * bs
                train_totals["loss_grad"] += float(grad_loss.detach().cpu()) * bs
                train_totals["loss_lap"] += float(lap_loss.detach().cpu()) * bs
                train_totals["loss_temp"] += float(temp_loss.detach().cpu()) * bs
                train_totals["loss_pos"] += float(pos_loss.detach().cpu()) * bs
                train_totals["pos_err_pix"] += float(pos_loss.detach().cpu()) * bs
                train_totals["loss_recon_phys"] += float(recon_phys_loss.detach().cpu()) * bs
                n_train += bs

            train_metrics = {k: v / max(n_train, 1) for k, v in train_totals.items()}

            val_metrics = evaluate_epoch(
                vae=vae,
                dl=val_dl,
                device=device,
                beta_now=float(beta_now),
                w_grad=float(w_grad),
                w_lap=float(w_lap),
                w_temp=float(w_temp),
                w_pos=float(w_pos),
                temp_second_diff_ratio=float(temp_second_diff_ratio),
                dx=float(dx),
                softargmin_beta=float(softargmin_beta),
                residual_mu=float(residual_mu),
                residual_std=float(residual_std),
                phi0_mu=float(phi0_mu),
                phi0_std=float(phi0_std),
            )

            writer.add_scalar("train_epoch/loss_total", train_metrics["loss_total"], epoch)
            writer.add_scalar("train_epoch/loss_recon", train_metrics["loss_recon"], epoch)
            writer.add_scalar("train_epoch/loss_kl", train_metrics["loss_kl"], epoch)
            writer.add_scalar("train_epoch/loss_grad", train_metrics["loss_grad"], epoch)
            writer.add_scalar("train_epoch/loss_lap", train_metrics["loss_lap"], epoch)
            writer.add_scalar("train_epoch/loss_temp", train_metrics["loss_temp"], epoch)
            writer.add_scalar("train_epoch/loss_pos", train_metrics["loss_pos"], epoch)
            writer.add_scalar("train_epoch/pos_err_pix", train_metrics["pos_err_pix"], epoch)
            writer.add_scalar("train_epoch/loss_recon_phys", train_metrics["loss_recon_phys"], epoch)

            writer.add_scalar("val_epoch/loss_total", val_metrics["loss_total"], epoch)
            writer.add_scalar("val_epoch/loss_recon", val_metrics["loss_recon"], epoch)
            writer.add_scalar("val_epoch/loss_kl", val_metrics["loss_kl"], epoch)
            writer.add_scalar("val_epoch/loss_grad", val_metrics["loss_grad"], epoch)
            writer.add_scalar("val_epoch/loss_lap", val_metrics["loss_lap"], epoch)
            writer.add_scalar("val_epoch/loss_temp", val_metrics["loss_temp"], epoch)
            writer.add_scalar("val_epoch/loss_pos", val_metrics["loss_pos"], epoch)
            writer.add_scalar("val_epoch/pos_err_pix", val_metrics["pos_err_pix"], epoch)
            writer.add_scalar("val_epoch/loss_recon_phys", val_metrics["loss_recon_phys"], epoch)
            writer.add_scalar("train/beta_now", float(beta_now), epoch)

            print(
                f"[epoch {epoch:03d}] "
                f"beta={beta_now:.6e} | "
                f"train_total={train_metrics['loss_total']:.6f} "
                f"train_recon={train_metrics['loss_recon']:.6f} "
                f"train_kl={train_metrics['loss_kl']:.6f} "
                f"train_grad={train_metrics['loss_grad']:.6f} "
                f"train_lap={train_metrics['loss_lap']:.6f} "
                f"train_temp={train_metrics['loss_temp']:.6f} "
                f"train_pos={train_metrics['loss_pos']:.6f} "
                f"train_pospix={train_metrics['pos_err_pix']:.3f} "
                f"train_phys={train_metrics['loss_recon_phys']:.6f} | "
                f"val_total={val_metrics['loss_total']:.6f} "
                f"val_recon={val_metrics['loss_recon']:.6f} "
                f"val_kl={val_metrics['loss_kl']:.6f} "
                f"val_grad={val_metrics['loss_grad']:.6f} "
                f"val_lap={val_metrics['loss_lap']:.6f} "
                f"val_temp={val_metrics['loss_temp']:.6f} "
                f"val_pos={val_metrics['loss_pos']:.6f} "
                f"val_pospix={val_metrics['pos_err_pix']:.3f} "
                f"val_phys={val_metrics['loss_recon_phys']:.6f}"
            )

            ckpt = {
                "state_dict": vae.state_dict(),
                "data_kind": "single_mass_potential_residual",
                "cache_version": DATASET_TAG,
                "latent_dim": int(latent_dim),
                "in_ch": 1,
                "out_ch": 1,
                "base_ch": int(base_ch),
                "num_downsamples": int(num_downsamples),
                "split": {
                    "path": split_path,
                    "seed": SPLIT_SEED,
                    "train_frac": TRAIN_FRAC,
                    "val_frac": VAL_FRAC,
                    "n": train_B,
                },
                "H": int(H),
                "W": int(W),
                "T": int(T),
                "target_norm": {
                    "mode": "global_fixed",
                    "mu": float(residual_mu),
                    "std": float(residual_std),
                    "stats_path": residual_stats_path,
                    "semantics": "phi_residual = phi_t - phi_0",
                },
                "cond_phi0_norm": {
                    "mode": "global_fixed",
                    "mu": float(phi0_mu),
                    "std": float(phi0_std),
                    "stats_path": phi0_stats_path,
                    "semantics": "phi0 conditioning map",
                },
                "loss_weights": {
                    "beta_final": float(beta_final),
                    "beta_warmup_epochs": int(beta_warmup_epochs),
                    "w_grad": float(w_grad),
                    "w_lap": float(w_lap),
                    "w_temp": float(w_temp),
                    "w_pos": float(w_pos),
                    "temp_second_diff_ratio": float(temp_second_diff_ratio),
                    "softargmin_beta": float(softargmin_beta),
                },
                "conditioning": {
                    "map_semantics": ["phi0_map_norm"],
                    "vec_semantics": [
                        "mass_norm",
                        "vel_x_norm",
                        "vel_y_norm",
                        "sin_theta",
                        "cos_theta",
                        "init_pos_x_norm",
                        "init_pos_y_norm",
                        "speed_norm",
                        "softening_norm",
                        "dt_norm",
                    ],
                },
                "dx": float(dx),
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
            }

            torch.save(ckpt, os.path.join(ckpt_dir, "vae_last.pt"))
            if val_metrics["loss_total"] < best_val:
                best_val = val_metrics["loss_total"]
                torch.save(ckpt, os.path.join(ckpt_dir, "vae_best.pt"))
                print("[save]", os.path.join(ckpt_dir, "vae_best.pt"))

    finally:
        writer.close()

    print("Saved checkpoints to:", ckpt_dir)


if __name__ == "__main__":
    main()
