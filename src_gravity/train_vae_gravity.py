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

from src_gravity.corrector.trajectory_corrector import softargmin_positions_from_phi
from src_gravity.data.gravity_dataloader import CACHE_VERSION, load_or_generate_gravity_potential
from src_gravity.data.scaling_gravity import PhiScaler
from src_gravity.diffusion.VAE import VAE3D, vae_loss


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


def compute_phi_scale_from_indices(
    raw_maps: np.ndarray,
    train_indices: np.ndarray,
    *,
    mode: str = "p99",
    sample_n: int = 2_000_000,
    seed: int = 0,
) -> float:
    """
    Estimate one global scale from the TRAIN split only.

    mode:
      - "std": exact global std over all train elements (streaming)
      - "p99": 99th percentile of |phi| using random sampling
    """
    mode = str(mode).lower()
    train_indices = np.asarray(train_indices, dtype=np.int64)

    if len(train_indices) == 0:
        return 1.0

    if mode == "std":
        tot_sum = 0.0
        tot_sumsq = 0.0
        tot_n = 0

        for idx in train_indices:
            x = np.asarray(raw_maps[int(idx)], dtype=np.float64)
            tot_sum += float(x.sum())
            tot_sumsq += float((x * x).sum())
            tot_n += int(x.size)

        if tot_n == 0:
            return 1.0

        mu = tot_sum / float(tot_n)
        var = max(tot_sumsq / float(tot_n) - mu * mu, 1e-16)
        s = float(np.sqrt(var))
        return max(s, 1e-8)

    if mode == "p99":
        rng = np.random.default_rng(seed)
        B = len(train_indices)
        T = raw_maps.shape[1]
        H = raw_maps.shape[3]
        W = raw_maps.shape[4]

        n = int(min(sample_n, B * T * H * W))
        b_sel = train_indices[rng.integers(0, B, size=n, dtype=np.int64)]
        t_sel = rng.integers(0, T, size=n, dtype=np.int64)
        h_sel = rng.integers(0, H, size=n, dtype=np.int64)
        w_sel = rng.integers(0, W, size=n, dtype=np.int64)

        sample = raw_maps[b_sel, t_sel, 0, h_sel, w_sel].astype(np.float64)
        s = float(np.percentile(np.abs(sample), 99.0))
        return max(s, 1e-8)

    raise ValueError(f"Unknown phi scale mode: {mode} (use 'std' or 'p99')")


def sample_phi_stats_transformed(
    name: str,
    raw_maps: np.ndarray,
    indices: np.ndarray,
    *,
    scaler: PhiScaler,
    sample_n: int = 2_000_000,
    seed: int = 0,
    clip: float | None = None,
):
    """
    Sample-based stats in the exact space seen by the VAE.
    """
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0:
        print(f"\n[{name}] skipped (empty indices)")
        return

    rng = np.random.default_rng(seed)
    B = len(indices)
    T = raw_maps.shape[1]
    H = raw_maps.shape[3]
    W = raw_maps.shape[4]

    n_total = B * T * H * W
    n = int(min(sample_n, n_total))

    b_sel = indices[rng.integers(0, B, size=n, dtype=np.int64)]
    t_sel = rng.integers(0, T, size=n, dtype=np.int64)
    h_sel = rng.integers(0, H, size=n, dtype=np.int64)
    w_sel = rng.integers(0, W, size=n, dtype=np.int64)

    sample = raw_maps[b_sel, t_sel, 0, h_sel, w_sel].astype(np.float64)

    s = float(scaler.scale)
    eps = float(scaler.eps)
    denom = s + eps

    if scaler.mode in {"linear", "std"}:
        y = sample / denom
    elif scaler.mode == "asinh":
        y = np.arcsinh(sample / denom)
    else:
        raise ValueError(f"Unknown scaler.mode: {scaler.mode}")

    abs_y = np.abs(y)

    def pct(v: float) -> float:
        return float(np.percentile(abs_y, v))

    print(f"\n[{name}] sample_n={n:,} mode={scaler.mode} scale={s:.6g}")
    print(f"  mean={float(y.mean()):.6g} std={float(y.std()):.6g}")
    print(
        f"  |y| p90={pct(90):.6g} p99={pct(99):.6g} "
        f"p99.9={pct(99.9):.6g} p99.99={pct(99.99):.6g} "
        f"max(sample)={float(abs_y.max()):.6g}"
    )
    if clip is not None:
        frac_clip = float(np.mean(abs_y > clip))
        print(f"  approx frac(|y| > {clip}) in sample = {frac_clip:.6%}")


class GravityVAESequenceDatasetScaled(Dataset):
    """
    Returns:
      x:   (1,T,H,W)  in scaled space
      pos: (T,2)      in physical coordinates
    """

    def __init__(
        self,
        *,
        raw_maps: np.ndarray,
        raw_positions: np.ndarray,
        scaler: PhiScaler,
        T: int,
        H: int,
        W: int,
    ):
        assert raw_maps.ndim == 5, raw_maps.shape
        assert raw_maps.shape[2] == 1, raw_maps.shape
        assert raw_positions.ndim == 3, raw_positions.shape
        assert raw_maps.shape[0] == raw_positions.shape[0]
        assert raw_maps.shape[1] == int(T)
        assert raw_maps.shape[3] == int(H)
        assert raw_maps.shape[4] == int(W)

        self.raw_maps = raw_maps
        self.raw_positions = raw_positions
        self.scaler = scaler
        self.T = int(T)
        self.H = int(H)
        self.W = int(W)

    def __len__(self):
        return int(self.raw_maps.shape[0])

    def __getitem__(self, idx):
        x_raw = np.array(self.raw_maps[idx], dtype=np.float32, copy=True)          # (T,1,H,W)
        pos = np.array(self.raw_positions[idx], dtype=np.float32, copy=True)       # (T,2)

        x_scaled = self.scaler.forward_np(x_raw)                                   # (T,1,H,W)
        x = torch.from_numpy(x_scaled).permute(1, 0, 2, 3).float()                # (1,T,H,W)
        positions_gt = torch.from_numpy(pos).float()

        return x, positions_gt


def to_phys_phi(x_scaled: torch.Tensor, scaler: PhiScaler) -> torch.Tensor:
    """
    Differentiable inverse scaling.
    """
    return scaler.inverse_torch(x_scaled)


def position_error_pix_per_sample(
    phi_hat_phys: torch.Tensor,
    positions_gt: torch.Tensor,
    *,
    dx: float,
    softargmin_beta: float = 12.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    pos_hat = softargmin_positions_from_phi(
        phi_hat_phys.float(),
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
def check_vae_latent_health(
    vae: torch.nn.Module,
    dl: DataLoader,
    device: torch.device,
    *,
    n_batches: int = 32,
    inactive_std_thresh: float = 2e-2,
):
    vae.eval()

    mu_sum = None
    mu_sq_sum = None
    logvar_sum = None
    logvar_sq_sum = None
    kl_sum = None
    total_count_per_channel = 0

    mu_sum_all = 0.0
    mu_sumsq_all = 0.0
    mu_count_all = 0

    recon_mse_sum = 0.0
    recon_mae_sum = 0.0
    n_samples = 0

    with torch.no_grad():
        for bidx, batch in enumerate(dl):
            if bidx >= int(n_batches):
                break

            x, _positions = batch
            x = x.to(device, non_blocking=True)
            recon, mu, logvar = vae(x)

            bs = x.shape[0]
            n_samples += bs

            recon_mse_sum += float(F.mse_loss(recon, x, reduction="mean").item()) * bs
            recon_mae_sum += float(F.l1_loss(recon, x, reduction="mean").item()) * bs

            dims = (0, 2, 3, 4)
            count_this = mu.shape[0] * mu.shape[2] * mu.shape[3] * mu.shape[4]
            total_count_per_channel += count_this

            mu_b_sum = mu.sum(dim=dims).detach().cpu()
            mu_b_sq_sum = (mu * mu).sum(dim=dims).detach().cpu()
            lv_b_sum = logvar.sum(dim=dims).detach().cpu()
            lv_b_sq_sum = (logvar * logvar).sum(dim=dims).detach().cpu()

            kl_map = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)
            kl_b_sum = kl_map.sum(dim=dims).detach().cpu()

            mu_sum_all += float(mu.sum().item())
            mu_sumsq_all += float((mu * mu).sum().item())
            mu_count_all += int(mu.numel())

            if mu_sum is None:
                mu_sum = mu_b_sum
                mu_sq_sum = mu_b_sq_sum
                logvar_sum = lv_b_sum
                logvar_sq_sum = lv_b_sq_sum
                kl_sum = kl_b_sum
            else:
                mu_sum += mu_b_sum
                mu_sq_sum += mu_b_sq_sum
                logvar_sum += lv_b_sum
                logvar_sq_sum += lv_b_sq_sum
                kl_sum += kl_b_sum

    if n_samples == 0:
        raise RuntimeError("No batches were processed in check_vae_latent_health")

    count = float(total_count_per_channel)

    mean_c = mu_sum / count
    var_c = (mu_sq_sum / count) - mean_c.pow(2)
    var_c = torch.clamp(var_c, min=0.0)
    std_c = torch.sqrt(var_c)

    logvar_mean_c = logvar_sum / count
    logvar_var_c = (logvar_sq_sum / count) - logvar_mean_c.pow(2)
    logvar_var_c = torch.clamp(logvar_var_c, min=0.0)
    logvar_std_c = torch.sqrt(logvar_var_c)

    kl_mean_c = kl_sum / count

    global_mu_mean = mu_sum_all / max(mu_count_all, 1)
    global_mu_var = max(mu_sumsq_all / max(mu_count_all, 1) - global_mu_mean * global_mu_mean, 0.0)
    global_mu_std = float(np.sqrt(global_mu_var))

    recon_mse = recon_mse_sum / max(n_samples, 1)
    recon_mae = recon_mae_sum / max(n_samples, 1)

    std_min = float(std_c.min().item())
    std_p10 = float(torch.quantile(std_c, 0.10).item())
    std_p50 = float(torch.quantile(std_c, 0.50).item())
    std_p90 = float(torch.quantile(std_c, 0.90).item())
    std_max = float(std_c.max().item())

    inactive_frac = float((std_c < float(inactive_std_thresh)).float().mean().item())

    lv_mean = float(logvar_mean_c.mean().item())
    lv_std_mean = float(logvar_std_c.mean().item())
    kl_mean = float(kl_mean_c.mean().item())

    print(
        "[latent health] "
        f"recon_mse={recon_mse:.6e} "
        f"recon_mae={recon_mae:.6e} "
        f"mu_mean={global_mu_mean:+.3e} "
        f"mu_std={global_mu_std:.6f} | "
        f"per-ch std: min={std_min:.6f} p10={std_p10:.6f} p50={std_p50:.6f} p90={std_p90:.6f} max={std_max:.6f} "
        f"inactive(<{inactive_std_thresh:.3f})={inactive_frac:.1%} | "
        f"logvar_mean={lv_mean:+.3e} logvar_std_mean={lv_std_mean:.6f} | "
        f"kl_mean={kl_mean:.6e}"
    )

    return {
        "recon_mse": recon_mse,
        "recon_mae": recon_mae,
        "mu_mean": global_mu_mean,
        "mu_std": global_mu_std,
        "std_min": std_min,
        "std_p10": std_p10,
        "std_p50": std_p50,
        "std_p90": std_p90,
        "std_max": std_max,
        "inactive_frac": inactive_frac,
        "logvar_mean": lv_mean,
        "logvar_std_mean": lv_std_mean,
        "kl_mean": kl_mean,
    }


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
    scaler: PhiScaler,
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
        for x, positions_gt in dl:
            x = x.to(device, non_blocking=True)
            positions_gt = positions_gt.to(device, non_blocking=True)

            with amp_ctx(device):
                recon, mu, logvar = vae(x)
                base_total, recon_loss, kl = vae_loss(recon, x, mu, logvar, beta=float(beta_now))

            recon_phys = to_phys_phi(recon.float(), scaler)
            x_phys = to_phys_phi(x.float(), scaler)

            grad_loss = spatial_gradient_loss(recon_phys, x_phys)
            lap_loss = laplacian_loss(recon_phys, x_phys)
            temp_loss = temporal_consistency_loss(
                recon_phys,
                x_phys,
                second_diff_ratio=float(temp_second_diff_ratio),
            )
            pos_err_pix_ps, _ = position_error_pix_per_sample(
                recon_phys,
                positions_gt,
                dx=float(dx),
                softargmin_beta=float(softargmin_beta),
            )
            pos_loss = pos_err_pix_ps.mean()

            total = (
                base_total.float()
                + float(w_grad) * grad_loss
                + float(w_lap) * lap_loss
                + float(w_temp) * temp_loss
                + float(w_pos) * pos_loss
            )

            recon_phys_loss = F.mse_loss(recon_phys, x_phys, reduction="mean")

            bs = x.shape[0]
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
    DATASET_TAG = CACHE_VERSION

    # New scaler config
    PHI_SCALE_EST_MODE = "p99"     # "std" or "p99"
    PHI_TRANSFORM_MODE = "asinh"   # "asinh" or "linear"/"std"
    PHI_SCALE_SAMPLE_N = 2_000_000
    SAMPLE_STATS_CLIP_DIAG = 10.0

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
    print(f"[dataset] cache_version={DATASET_TAG}")
    print(f"[Split] train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")

    phi_scale = compute_phi_scale_from_indices(
        raw_maps=raw_maps,
        train_indices=idx_train,
        mode=PHI_SCALE_EST_MODE,
        sample_n=PHI_SCALE_SAMPLE_N,
        seed=0,
    )
    scaler = PhiScaler(mode=PHI_TRANSFORM_MODE, scale=phi_scale)

    print("\n=== Gravity phi scaling ===")
    print(
        f"scale_est={PHI_SCALE_EST_MODE}  "
        f"transform_mode={PHI_TRANSFORM_MODE}  "
        f"phi_scale={phi_scale:.6g}"
    )

    identity_scaler = PhiScaler(mode="linear", scale=1.0)
    sample_phi_stats_transformed(
        "phi_raw (physical units)",
        raw_maps,
        idx_train,
        scaler=identity_scaler,
        sample_n=PHI_SCALE_SAMPLE_N,
        seed=0,
        clip=None,
    )
    sample_phi_stats_transformed(
        "phi_transformed (what VAE sees)",
        raw_maps,
        idx_train,
        scaler=scaler,
        sample_n=PHI_SCALE_SAMPLE_N,
        seed=1,
        clip=SAMPLE_STATS_CLIP_DIAG,
    )

    base_ds = GravityVAESequenceDatasetScaled(
        raw_maps=raw_maps,
        raw_positions=raw_positions,
        scaler=scaler,
        T=T,
        H=H,
        W=W,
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

    x0, pos0 = next(iter(train_dl))
    print("[sanity] VAE batch shape:", tuple(x0.shape))
    print("[sanity] positions shape:", tuple(pos0.shape))
    assert x0.ndim == 5 and x0.shape[1] == 1, f"Expected (B,1,T,H,W), got {tuple(x0.shape)}"

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", f"vae_gravity_single_mass_potential_scaled_{DATASET_TAG}", run_id)
    ckpt_dir = os.path.join("checkpoints", f"vae_gravity_single_mass_potential_scaled_{DATASET_TAG}", run_id)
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
            f"phi_scale_est_mode={PHI_SCALE_EST_MODE}, phi_transform_mode={PHI_TRANSFORM_MODE}, "
            f"phi_scale={phi_scale:.6g}"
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

            for x, positions_gt in train_dl:
                x = x.to(device, non_blocking=True)                   # scaled space
                positions_gt = positions_gt.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                with amp_ctx(device):
                    recon, mu, logvar = vae(x)                        # scaled space
                    base_total, recon_loss, kl = vae_loss(
                        recon, x, mu, logvar, beta=float(beta_now)
                    )

                # Physical-space auxiliary losses
                recon_phys = to_phys_phi(recon.float(), scaler)
                x_phys = to_phys_phi(x.float(), scaler)

                grad_loss = spatial_gradient_loss(recon_phys, x_phys)
                lap_loss = laplacian_loss(recon_phys, x_phys)
                temp_loss = temporal_consistency_loss(
                    recon_phys,
                    x_phys,
                    second_diff_ratio=float(temp_second_diff_ratio),
                )
                pos_err_pix_ps, _ = position_error_pix_per_sample(
                    recon_phys,
                    positions_gt,
                    dx=float(dx),
                    softargmin_beta=float(softargmin_beta),
                )
                pos_loss = pos_err_pix_ps.mean()

                total = (
                    base_total.float()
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

                with torch.no_grad():
                    recon_phys_loss = F.mse_loss(recon_phys, x_phys, reduction="mean")

                bs = x.shape[0]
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
                scaler=scaler,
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
                "data_kind": "single_mass_potential_scaled",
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
                "phi_scaler": {
                    "mode": str(PHI_TRANSFORM_MODE),
                    "scale": float(phi_scale),
                    "scale_est_mode": str(PHI_SCALE_EST_MODE),
                    "sample_n": int(PHI_SCALE_SAMPLE_N),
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
                "dx": float(dx),
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
            }

            torch.save(ckpt, os.path.join(ckpt_dir, "vae_last.pt"))
            if val_metrics["loss_total"] < best_val:
                best_val = val_metrics["loss_total"]
                torch.save(ckpt, os.path.join(ckpt_dir, "vae_best.pt"))
                print("[save]", os.path.join(ckpt_dir, "vae_best.pt"))

        best_ckpt_path = os.path.join(ckpt_dir, "vae_best.pt")
        best_ckpt = torch.load(best_ckpt_path, map_location=device)
        vae.load_state_dict(best_ckpt["state_dict"])
        vae.eval()

        latent_report = check_vae_latent_health(
            vae=vae,
            dl=val_dl,
            device=device,
            n_batches=32,
            inactive_std_thresh=2e-2,
        )
        for k, v in latent_report.items():
            writer.add_scalar(f"latent_health/{k}", float(v), epochs)

        test_metrics = evaluate_epoch(
            vae=vae,
            dl=test_dl,
            device=device,
            beta_now=float(beta_final),
            w_grad=float(w_grad),
            w_lap=float(w_lap),
            w_temp=float(w_temp),
            w_pos=float(w_pos),
            temp_second_diff_ratio=float(temp_second_diff_ratio),
            dx=float(dx),
            softargmin_beta=float(softargmin_beta),
            scaler=scaler,
        )
        for k, v in test_metrics.items():
            writer.add_scalar(f"test/{k}", float(v), epochs)

        print(
            f"[test] total={test_metrics['loss_total']:.6f} recon={test_metrics['loss_recon']:.6f} "
            f"kl={test_metrics['loss_kl']:.6f} grad={test_metrics['loss_grad']:.6f} "
            f"lap={test_metrics['loss_lap']:.6f} temp={test_metrics['loss_temp']:.6f} "
            f"pos={test_metrics['loss_pos']:.6f} pospix={test_metrics['pos_err_pix']:.3f} "
            f"phys={test_metrics['loss_recon_phys']:.6f}"
        )

    finally:
        writer.close()

    print("Saved checkpoints to:", ckpt_dir)


if __name__ == "__main__":
    main()