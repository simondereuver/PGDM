# overfit_single_seq_uncond_latentnorm.py
#
# Full drop-in version of your script with **latent normalization** applied for the diffusion model:
#   - Encode with VAE to get z_single (mu)
#   - Compute z_scale = std(z_single)
#   - Train DM on z_single_n = z_single / z_scale  (normalized latent space)
#   - Sample/denoise in normalized space
#   - BEFORE decoding with VAE: unnormalize latent: z = z_n * z_scale
#
# This keeps your diffusion sigmas meaningful (now in ~unit latent std units).

import os
import numpy as np
import torch
from datetime import datetime
import matplotlib.pyplot as plt
from torch import nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader, Dataset

from src.data.hc_dataloader import load_or_generate_heat_flux, build_cond_from_params
from src.data.scaling import FluxScaler
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.diffusion import ScheduleLogLinear, samples
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.diffusion_interface import LossConfig


def load_scaler_from_vae_ckpt(ckpt: dict) -> tuple[FluxScaler, dict]:
    if "flux_scale" not in ckpt:
        raise KeyError("VAE checkpoint missing 'flux_scale'")

    flux_scale = float(ckpt["flux_scale"])
    flux_transform_mode = str(ckpt.get("flux_transform_mode", ckpt.get("flux_scale_mode", "std"))).lower()
    flux_scaler_eps = float(ckpt.get("flux_scaler_eps", 1e-12))

    scaler = FluxScaler(mode=flux_transform_mode, scale=flux_scale, eps=flux_scaler_eps)
    meta = {
        "flux_scale": flux_scale,
        "flux_transform_mode": flux_transform_mode,
        "flux_scaler_eps": flux_scaler_eps,
    }
    return scaler, meta


class SingleSeqLatentDataset(Dataset):
    def __init__(self, z_single: torch.Tensor, cond_single: dict[str, torch.Tensor], length: int):
        self.z_single = z_single.contiguous().float()  # (C,T,H,W)
        self.cond_single = {k: v.contiguous().float() for k, v in cond_single.items()}  # (1,H,W)/(1,)
        self.length = int(length)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        cond = {k: v for k, v in self.cond_single.items()}
        return self.z_single, cond


@torch.no_grad()
def eval_noise_objective(
    model: nn.Module,
    x0: torch.Tensor,
    cond: dict[str, torch.Tensor],
    schedule: ScheduleLogLinear,
    n_trials: int,
    device: torch.device,
) -> float:
    cfg = LossConfig(w_data=1.0, w_physics=0.0)
    vals = []
    model.eval()
    for _ in range(int(n_trials)):
        sigma = schedule.sample_batch(x0)
        while sigma.ndim < x0.ndim:
            sigma = sigma.unsqueeze(-1)
        eps = torch.randn_like(x0)
        _total, data_loss, _ = model.get_loss(x0, sigma, eps, cfg=cfg, physics_loss_fn=None, cond=cond)
        vals.append(float(data_loss.detach().cpu()))
    return float(np.mean(vals))


@torch.no_grad()
def eval_x0_objective(
    model: nn.Module,
    x0: torch.Tensor,
    cond: dict[str, torch.Tensor],
    schedule: ScheduleLogLinear,
    n_trials: int,
) -> float:
    vals = []
    model.eval()
    for _ in range(int(n_trials)):
        sigma = schedule.sample_batch(x0)
        while sigma.ndim < x0.ndim:
            sigma = sigma.unsqueeze(-1)
        eps = torch.randn_like(x0)
        xt = x0 + sigma * eps
        eps_hat = model.predict_eps(xt, sigma, cond=cond)
        x0_hat = xt - sigma * eps_hat
        vals.append(float(F.mse_loss(x0_hat, x0).detach().cpu()))
    return float(np.mean(vals))


@torch.no_grad()
def eval_x0_mse_by_sigma_bucket(
    model: nn.Module,
    x0: torch.Tensor,
    cond: dict[str, torch.Tensor],
    schedule: ScheduleLogLinear,
    n_trials: int,
) -> dict[str, float]:
    model.eval()

    edges = [0.0, 0.08, 0.25, 0.8, float("inf")]
    names = ["very_low", "low", "mid", "high"]
    sums = {k: 0.0 for k in names}
    counts = {k: 0 for k in names}

    for _ in range(int(n_trials)):
        sigma_flat = schedule.sample_batch(x0)
        sigma_scalar = float(sigma_flat[0].detach().cpu())

        sigma = sigma_flat
        while sigma.ndim < x0.ndim:
            sigma = sigma.unsqueeze(-1)

        eps = torch.randn_like(x0)
        xt = x0 + sigma * eps
        eps_hat = model.predict_eps(xt, sigma, cond=cond)
        x0_hat = xt - sigma * eps_hat
        mse = float(F.mse_loss(x0_hat, x0).detach().cpu())

        for i, name in enumerate(names):
            if edges[i] <= sigma_scalar < edges[i + 1]:
                sums[name] += mse
                counts[name] += 1
                break

    out = {}
    for name in names:
        c = counts[name]
        out[f"{name}_mse"] = (sums[name] / c) if c > 0 else float("nan")
        out[f"{name}_n"] = float(c)
    return out


@torch.no_grad()
def eval_x0_mse_at_fixed_sigma(
    model: nn.Module,
    x0: torch.Tensor,
    cond: dict[str, torch.Tensor],
    sigma_value: float,
    n_trials: int = 64,
) -> float:
    model.eval()
    mses = []
    B = x0.shape[0]
    for _ in range(int(n_trials)):
        sigma_flat = torch.full((B,), float(sigma_value), device=x0.device, dtype=x0.dtype)
        sigma = sigma_flat
        while sigma.ndim < x0.ndim:
            sigma = sigma.unsqueeze(-1)
        eps = torch.randn_like(x0)
        xt = x0 + sigma * eps
        eps_hat = model.predict_eps(xt, sigma, cond=cond)
        x0_hat = xt - sigma * eps_hat
        mses.append(float(F.mse_loss(x0_hat, x0).detach().cpu()))
    return float(np.mean(mses))


@torch.no_grad()
def eval_zero_cond_sensitivity(
    model: nn.Module,
    x0: torch.Tensor,
    cond: dict[str, torch.Tensor],
    schedule: ScheduleLogLinear,
) -> dict[str, float]:
    model.eval()
    sigma = schedule.sample_batch(x0)
    while sigma.ndim < x0.ndim:
        sigma = sigma.unsqueeze(-1)

    xt = x0 + sigma * torch.randn_like(x0)
    eps_base = model.predict_eps(xt, sigma, cond=cond)
    cond_zero = {k: torch.zeros_like(v) for k, v in cond.items()}
    eps_zero = model.predict_eps(xt, sigma, cond=cond_zero)

    mse_zero = (eps_base - eps_zero).pow(2).mean()
    base_rms = (eps_base.pow(2).mean().sqrt()).clamp_min(1e-12)
    rel_zero = mse_zero.sqrt() / base_rms

    return {
        "mse_zero": float(mse_zero.detach().cpu()),
        "rel_zero": float(rel_zero.detach().cpu()),
        "base_rms": float(base_rms.detach().cpu()),
    }


def save_overfit_plots(
    flux_gt: np.ndarray,
    flux_pred: np.ndarray,
    out_dir: str,
    seq_index: int,
):
    os.makedirs(out_dir, exist_ok=True)
    T = int(flux_gt.shape[0])
    frame_ids = sorted(set([0, T // 2, T - 1]))

    err = flux_pred - flux_gt
    mae_t = np.mean(np.abs(err), axis=(1, 2, 3))
    mse_t = np.mean(err**2, axis=(1, 2, 3))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(mae_t, label="MAE(t)")
    ax.plot(mse_t, label="MSE(t)")
    ax.set_title(f"Overfit errors vs time (seq={seq_index})")
    ax.set_xlabel("t")
    ax.set_ylabel("error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    p = os.path.join(out_dir, "errors_over_time.png")
    fig.tight_layout()
    fig.savefig(p, dpi=140)
    plt.close(fig)

    for ch, ch_name in [(0, "qx"), (1, "qy")]:
        vmin = float(min(flux_gt[:, ch].min(), flux_pred[:, ch].min()))
        vmax = float(max(flux_gt[:, ch].max(), flux_pred[:, ch].max()))
        eabs_max = float(np.abs(err[:, ch]).max())

        nrows = len(frame_ids)
        fig, axes = plt.subplots(nrows=nrows, ncols=3, figsize=(11, 3.2 * nrows))
        if nrows == 1:
            axes = np.expand_dims(axes, axis=0)

        for row, t in enumerate(frame_ids):
            ax0, ax1, ax2 = axes[row]
            im0 = ax0.imshow(flux_gt[t, ch], cmap="coolwarm", vmin=vmin, vmax=vmax)
            im1 = ax1.imshow(flux_pred[t, ch], cmap="coolwarm", vmin=vmin, vmax=vmax)
            im2 = ax2.imshow(err[t, ch], cmap="bwr", vmin=-eabs_max, vmax=eabs_max)

            ax0.set_title(f"GT {ch_name} t={t}")
            ax1.set_title(f"Pred {ch_name} t={t}")
            ax2.set_title(f"Err {ch_name} t={t}")
            for a in (ax0, ax1, ax2):
                a.set_xticks([])
                a.set_yticks([])

            fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.02)
            fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.02)
            fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.02)

        fig.suptitle(f"Overfit qualitative check ({ch_name}), seq={seq_index}")
        fig.tight_layout()
        p = os.path.join(out_dir, f"frames_{ch_name}.png")
        fig.savefig(p, dpi=140)
        plt.close(fig)


def save_flux_pair_npz(
    out_dir: str,
    name: str,
    *,
    flux_gt: np.ndarray,   # (T,2,H,W)
    flux_pred: np.ndarray, # (T,2,H,W)
    real_index: int,
    dt_saved: float,
    sigma_used: float | None = None,
    sigma_max: float | None = None,
    sigma_min: float | None = None,
):
    os.makedirs(out_dir, exist_ok=True)
    fp = os.path.join(out_dir, f"{name}.npz")
    np.savez_compressed(
        fp,
        flux_gt=flux_gt.astype(np.float32),
        flux_pred=flux_pred.astype(np.float32),
        real_index=np.int32(real_index),
        dt_saved=np.float32(dt_saved),
        sigma_used=np.float32(sigma_used) if sigma_used is not None else np.float32(-1.0),
        sigma_max=np.float32(sigma_max) if sigma_max is not None else np.float32(-1.0),
        sigma_min=np.float32(sigma_min) if sigma_min is not None else np.float32(-1.0),
    )
    print(f"Saved: {fp}")


@torch.no_grad()
def denoise_x0_at_sigma(
    model: nn.Module,
    x0: torch.Tensor,                  # (1,64,T,Hl,Wl)  (here: normalized latent)
    cond: dict[str, torch.Tensor],
    sigma_value: float,
    eps: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    model.eval()
    if eps is None:
        eps = torch.randn_like(x0)

    sigma_flat = torch.full((x0.shape[0],), float(sigma_value), device=x0.device, dtype=x0.dtype)
    sigma = sigma_flat
    while sigma.ndim < x0.ndim:
        sigma = sigma.unsqueeze(-1)

    xt = x0 + sigma * eps
    eps_hat = model.predict_eps(xt, sigma, cond=cond)
    x0_hat = xt - sigma * eps_hat
    return x0_hat, float(sigma_flat[0].detach().cpu())


def _sample_sigmas_karras_compat(schedule, steps: int, rho: float = 7.0) -> torch.Tensor:
    """
    Compatibility helper:
      - If your Schedule class has schedule.sample_sigmas_karras(), use it.
      - Else, try importing a free function sample_sigmas_karras(schedule, steps, rho).
    """
    if hasattr(schedule, "sample_sigmas_karras"):
        return schedule.sample_sigmas_karras(steps, rho=rho)
    # If you added it as a free function in diffusion.py, it likely takes (self, steps, rho)
    from src.diffusion.diffusion import sample_sigmas_karras  # type: ignore
    return sample_sigmas_karras(schedule, steps, rho=rho)


def main():
    # -------------------
    # Config
    # -------------------
    H = W = 128
    T = 32
    B = 4096
    SEQ_INDEX = 0

    DATA_SAVE_EVERY = 128
    DATA_SEED = 0

    VAE_CKPT = "checkpoints/vae/20260222-181909/vae_last.pt"

    BATCH_SIZE = 4
    STEPS_PER_EPOCH = 64
    EPOCHS = 1400
    LR = 1e-4

    EVAL_EVERY_STEPS = 100
    EVAL_TRIALS = 32
    EVAL_SIGMA_BUCKET_TRIALS = 128
    SAMPLE_STEPS = 200

    X0_AUX_WEIGHT = 0.2
    HIGH_SIGMA_WEIGHT = 12.0
    HIGH_SIGMA_WEIGHT_POW = 2.5

    P_FORCE_SIGMA_MAX = 0.35  # try 0.2–0.6

    OVERFIT_SEED = 1234
    USE_COND = False

    CHANNELS = [64, 128, 128, 64]
    ATTN_RES = []
    NUM_RES_BLOCKS = 2
    DROPOUT = 0.0

    SIGMA_MIN = 0.02
    SIGMA_MAX = 1.5
    SIGMA_LOW_VIS = max(SIGMA_MIN, 0.05)

    # -------------------
    # Device / seeds
    # -------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    np.random.seed(OVERFIT_SEED)
    torch.manual_seed(OVERFIT_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(OVERFIT_SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    use_cuda_amp = (device.type == "cuda")
    grad_scaler = GradScaler("cuda", enabled=use_cuda_amp)

    print("Using device:", device)

    # -------------------
    # Data
    # -------------------
    raw_flux, params_list = load_or_generate_heat_flux(
        H=H,
        W=W,
        T=T,
        B=B,
        include_T=False,
        save_every=DATA_SAVE_EVERY,
        seed=DATA_SEED,
    )
    assert 0 <= SEQ_INDEX < len(params_list), f"SEQ_INDEX={SEQ_INDEX} out of range"

    # -------------------
    # VAE + scaler
    # -------------------
    assert os.path.exists(VAE_CKPT), f"Missing VAE checkpoint: {VAE_CKPT}"
    ckpt = torch.load(VAE_CKPT, map_location="cpu")
    scaler, scaler_meta = load_scaler_from_vae_ckpt(ckpt)

    vae = VAE3D(latent_dim=64, in_ch=2, out_ch=2, base_ch=32, num_downsamples=2).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    # -------------------
    # Single-sequence tensors
    # -------------------
    flux_phys = np.asarray(raw_flux[SEQ_INDEX]).astype(np.float32)           # (T,2,H,W)
    flux_trans = scaler.forward_np(flux_phys).astype(np.float32)             # (T,2,H,W)
    x0_flux = torch.from_numpy(flux_trans).permute(1, 0, 2, 3).unsqueeze(0).to(device)  # (1,2,T,H,W)

    with torch.no_grad():
        mu, _logvar = vae.encoder(x0_flux)
        z_single = mu[0].detach().cpu().float()  # (64,T,32,32)

    # -------------------
    # LATENT NORMALIZATION (DM sees normalized latents)
    # -------------------
    z_scale = z_single.std().clamp_min(1e-6)      # 0-d tensor (cpu)
    z_single_n = (z_single / z_scale).contiguous()

    print(
        f"[latent norm] z_scale={float(z_scale):.6f}  "
        f"z_std_before={float(z_single.std()):.3f}  z_std_after={float(z_single_n.std()):.3f}"
    )

    cond_single = build_cond_from_params(params_list[SEQ_INDEX], T=T, H=H, W=W)
    if not USE_COND:
        cond_single = {k: torch.zeros_like(v) for k, v in cond_single.items()}

    # -------------------
    # Dataset/loader: repeat same sample (NORMALIZED LATENT)
    # -------------------
    ds = SingleSeqLatentDataset(z_single=z_single_n, cond_single=cond_single, length=STEPS_PER_EPOCH)
    dl = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        drop_last=True,
    )

    # -------------------
    # DM model
    # -------------------
    H_lat = H // 4
    sig_embed = SigmaEmbedderSinCos(512)

    model = Unet(
        in_dim=H_lat,
        in_ch=64,
        out_ch=64,
        seq_len=T,
        temb_ch=512,
        sig_embed=sig_embed,
        channels=CHANNELS,
        attn_resolutions=ATTN_RES,
        num_res_blocks=NUM_RES_BLOCKS,
        dropout=DROPOUT,
        cond_map_channels=3,
        debug_shapes=False,
        debug_max_forwards=0,
    ).to(device)

    schedule = ScheduleLogLinear(N=1000, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX)
    cfg = LossConfig(w_data=1.0, w_physics=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)

    # -------------------
    # Train
    # -------------------
    global_step = 0
    model.train()

    for epoch in range(1, EPOCHS + 1):
        running = []
        running_x0 = []

        for z_batch, cond_batch in dl:
            x0 = z_batch.to(device, non_blocking=True)  # normalized latent
            cond = {k: v.to(device, non_blocking=True) for k, v in cond_batch.items()}

            sigma_sched = schedule.sample_batch(x0)
            if P_FORCE_SIGMA_MAX > 0.0:
                u = torch.rand_like(sigma_sched)
                sigma_flat = torch.where(u < P_FORCE_SIGMA_MAX, torch.full_like(sigma_sched, SIGMA_MAX), sigma_sched)
            else:
                sigma_flat = sigma_sched

            sigma = sigma_flat
            while sigma.ndim < x0.ndim:
                sigma = sigma.unsqueeze(-1)

            eps = torch.randn_like(x0)  # fresh eps each step

            optimizer.zero_grad(set_to_none=True)

            if use_cuda_amp:
                with autocast("cuda", dtype=torch.float16):
                    xt = x0 + sigma * eps
                    eps_hat = model.predict_eps(xt, sigma, cond=cond)

                    sigma_norm = ((sigma_flat - SIGMA_MIN) / (SIGMA_MAX - SIGMA_MIN + 1e-12)).clamp(0.0, 1.0)
                    sigma_w = 1.0 + HIGH_SIGMA_WEIGHT * torch.pow(sigma_norm, HIGH_SIGMA_WEIGHT_POW)

                    data_mse_per_sample = (eps_hat - eps).pow(2).flatten(1).mean(dim=1)
                    data_loss = (sigma_w * data_mse_per_sample).mean()

                    x0_hat = xt - sigma * eps_hat
                    x0_mse_per_sample = (x0_hat - x0).pow(2).flatten(1).mean(dim=1)
                    x0_aux_loss = (sigma_w * x0_mse_per_sample).mean()

                    total = cfg.w_data * data_loss + X0_AUX_WEIGHT * x0_aux_loss

                grad_scaler.scale(total).backward()
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                xt = x0 + sigma * eps
                eps_hat = model.predict_eps(xt, sigma, cond=cond)

                sigma_norm = ((sigma_flat - SIGMA_MIN) / (SIGMA_MAX - SIGMA_MIN + 1e-12)).clamp(0.0, 1.0)
                sigma_w = 1.0 + HIGH_SIGMA_WEIGHT * torch.pow(sigma_norm, HIGH_SIGMA_WEIGHT_POW)

                data_mse_per_sample = (eps_hat - eps).pow(2).flatten(1).mean(dim=1)
                data_loss = (sigma_w * data_mse_per_sample).mean()

                x0_hat = xt - sigma * eps_hat
                x0_mse_per_sample = (x0_hat - x0).pow(2).flatten(1).mean(dim=1)
                x0_aux_loss = (sigma_w * x0_mse_per_sample).mean()

                total = cfg.w_data * data_loss + X0_AUX_WEIGHT * x0_aux_loss
                total.backward()
                optimizer.step()

            global_step += 1
            running.append(float(data_loss.detach().cpu()))
            running_x0.append(float(x0_aux_loss.detach().cpu()))

            if (global_step % EVAL_EVERY_STEPS) == 0:
                with torch.no_grad():
                    # IMPORTANT: eval in normalized latent space
                    eval_x0 = z_single_n.unsqueeze(0).to(device)
                    eval_cond = {k: v.unsqueeze(0).to(device) for k, v in cond_single.items()}

                    eval_obj = eval_noise_objective(
                        model=model,
                        x0=eval_x0,
                        cond=eval_cond,
                        schedule=schedule,
                        n_trials=EVAL_TRIALS,
                        device=device,
                    )
                    eval_x0_obj = eval_x0_objective(
                        model=model,
                        x0=eval_x0,
                        cond=eval_cond,
                        schedule=schedule,
                        n_trials=EVAL_TRIALS,
                    )
                    sigma_buckets = eval_x0_mse_by_sigma_bucket(
                        model=model,
                        x0=eval_x0,
                        cond=eval_cond,
                        schedule=schedule,
                        n_trials=EVAL_SIGMA_BUCKET_TRIALS,
                    )

                    x0_low = eval_x0_mse_at_fixed_sigma(model, eval_x0, eval_cond, SIGMA_LOW_VIS, n_trials=64)
                    x0_max = eval_x0_mse_at_fixed_sigma(model, eval_x0, eval_cond, SIGMA_MAX, n_trials=64)

                    sens = eval_zero_cond_sensitivity(
                        model=model,
                        x0=eval_x0,
                        cond=eval_cond,
                        schedule=schedule,
                    )

                print(
                    f"[step {global_step}] train_data_loss={np.mean(running):.4e} "
                    f"train_x0_loss={np.mean(running_x0):.4e} "
                    f"eval_data_loss={eval_obj:.4e} "
                    f"eval_x0_loss={eval_x0_obj:.4e} "
                    f"x0@low({SIGMA_LOW_VIS:.3f})={x0_low:.3e} x0@max({SIGMA_MAX:.3f})={x0_max:.3e} "
                    f"x0_by_sigma(vl/l/m/h)={sigma_buckets['very_low_mse']:.3e}/"
                    f"{sigma_buckets['low_mse']:.3e}/"
                    f"{sigma_buckets['mid_mse']:.3e}/"
                    f"{sigma_buckets['high_mse']:.3e} "
                    f"zero_mse={sens['mse_zero']:.4e} rel_zero={sens['rel_zero']:.4e}"
                )

        print(
            f"[epoch {epoch:03d}] mean_train_data_loss={np.mean(running):.4e} "
            f"mean_train_x0_loss={np.mean(running_x0):.4e}"
        )

    # -------------------
    # Final evaluation: sample (normalized) then unnormalize for VAE decode
    # -------------------
    model.eval()
    with torch.no_grad():
        cond_eval = {k: v.unsqueeze(0).to(device) for k, v in cond_single.items()}

        sigmas = _sample_sigmas_karras_compat(schedule, SAMPLE_STEPS, rho=7.0).to(device)

        print("SIGMAS CHECK:",
              "len=", len(sigmas),
              "sigmas[0]=", float(sigmas[0]),
              "sigmas[1]=", float(sigmas[1]),
              "sigmas[-2]=", float(sigmas[-2]),
              "sigmas[-1]=", float(sigmas[-1]))
        print("descending? ", bool(torch.all(sigmas[:-1] >= sigmas[1:])))

        # VAE floor: decode the true (unnormalized) latent
        vae_floor_trans = vae.decoder(z_single.unsqueeze(0).to(device))
        vae_floor_trans_np = vae_floor_trans.detach().cpu().numpy()[0].transpose(1, 0, 2, 3).astype(np.float32)
        vae_floor_phys_np = scaler.inverse_np(vae_floor_trans_np)
        vae_floor_mse_trans = float(np.mean((vae_floor_trans_np - flux_trans) ** 2))
        vae_floor_mse_phys = float(np.mean((vae_floor_phys_np - flux_phys) ** 2))
        vae_floor_mae_phys = float(np.mean(np.abs(vae_floor_phys_np - flux_phys)))

        # Sample in NORMALIZED latent space
        xt_final_n = None
        for xt in samples(model=model, sigmas=sigmas, batchsize=1, cond=cond_eval):
            xt_final_n = xt

        assert xt_final_n is not None
        z_gt_n = z_single_n.unsqueeze(0).to(device)
        lat_mse_n = F.mse_loss(xt_final_n, z_gt_n).item()

        # Unnormalize for VAE decode
        z_scale_dev = z_scale.to(device)
        xt_final = xt_final_n * z_scale_dev

        print(
            f"[final] latent_mse_to_gt (normalized) = {lat_mse_n:.6e} | "
            f"xt_std_n={xt_final_n.std().item():.3e} | z_std_n={z_gt_n.std().item():.3e} | "
            f"xt_std={xt_final.std().item():.3e} | z_std={z_single.std().item():.3e}"
        )

        recon_trans = vae.decoder(xt_final)  # (1,2,T,H,W)
        recon_trans_np = recon_trans.detach().cpu().numpy()[0].transpose(1, 0, 2, 3).astype(np.float32)
        recon_phys_np = scaler.inverse_np(recon_trans_np)

        mse_trans = float(np.mean((recon_trans_np - flux_trans) ** 2))
        mse_phys = float(np.mean((recon_phys_np - flux_phys) ** 2))
        mae_phys = float(np.mean(np.abs(recon_phys_np - flux_phys)))

    print("\n=== OVERFIT SINGLE-SEQUENCE RESULTS ===")
    print(f"seq_index={SEQ_INDEX}")
    print(f"final_transformed_MSE={mse_trans:.6e}")
    print(f"final_physical_MSE={mse_phys:.6e}")
    print(f"final_physical_MAE={mae_phys:.6e}")
    print(f"vae_floor_transformed_MSE={vae_floor_mse_trans:.6e}")
    print(f"vae_floor_physical_MSE={vae_floor_mse_phys:.6e}")
    print(f"vae_floor_physical_MAE={vae_floor_mae_phys:.6e}")

    out_dir = os.path.join("runs", "dm", "overfit_single")
    os.makedirs(out_dir, exist_ok=True)
    save_overfit_plots(
        flux_gt=flux_phys,
        flux_pred=recon_phys_np,
        out_dir=out_dir,
        seq_index=SEQ_INDEX,
    )
    print(f"Saved qualitative plots to: {out_dir}")

    # -------------------
    # Save sequences for visualization
    # -------------------
    out_seq_dir = os.path.join("runs", "dm", "overfit_sequence_saved")
    os.makedirs(out_seq_dir, exist_ok=True)
    dt_saved = 0.05

    with torch.no_grad():
        z_scale_dev = z_scale.to(device)

        # Use normalized x0 + eps for denoise visuals
        x0_lat_n = z_single_n.unsqueeze(0).to(device)
        cond_eval = {k: v.unsqueeze(0).to(device) for k, v in cond_single.items()}

        vis_gen = torch.Generator(device=device)
        vis_gen.manual_seed(OVERFIT_SEED + 999)
        eps_vis = torch.randn_like(x0_lat_n, generator=vis_gen)

        # low sigma denoise (normalized)
        x0_hat_low_n, sigma_used_low = denoise_x0_at_sigma(model, x0_lat_n, cond_eval, SIGMA_LOW_VIS, eps=eps_vis)
        x0_hat_low = x0_hat_low_n * z_scale_dev
        flux_low_trans = vae.decoder(x0_hat_low)
        flux_low_trans_np = flux_low_trans.detach().cpu().numpy()[0].transpose(1, 0, 2, 3).astype(np.float32)
        flux_low_phys_np = scaler.inverse_np(flux_low_trans_np)
        save_flux_pair_npz(
            out_seq_dir,
            f"seq{SEQ_INDEX:04d}_denoise_lowSigma",
            flux_gt=flux_phys,
            flux_pred=flux_low_phys_np,
            real_index=int(SEQ_INDEX),
            dt_saved=dt_saved,
            sigma_used=sigma_used_low,
            sigma_min=float(SIGMA_MIN),
            sigma_max=float(SIGMA_MAX),
        )

        # max sigma denoise (normalized)
        x0_hat_high_n, sigma_used_high = denoise_x0_at_sigma(model, x0_lat_n, cond_eval, SIGMA_MAX, eps=eps_vis)
        x0_hat_high = x0_hat_high_n * z_scale_dev
        flux_high_trans = vae.decoder(x0_hat_high)
        flux_high_trans_np = flux_high_trans.detach().cpu().numpy()[0].transpose(1, 0, 2, 3).astype(np.float32)
        flux_high_phys_np = scaler.inverse_np(flux_high_trans_np)
        save_flux_pair_npz(
            out_seq_dir,
            f"seq{SEQ_INDEX:04d}_denoise_maxSigma",
            flux_gt=flux_phys,
            flux_pred=flux_high_phys_np,
            real_index=int(SEQ_INDEX),
            dt_saved=dt_saved,
            sigma_used=sigma_used_high,
            sigma_min=float(SIGMA_MIN),
            sigma_max=float(SIGMA_MAX),
        )

        # full sampler output (already computed)
        sigma_used_sampler = float(sigmas[0].detach().cpu().item())
        sigma_max_used = float(sigmas.max().detach().cpu().item())
        sigma_min_used = float(sigmas[sigmas > 0].min().detach().cpu().item()) if (sigmas > 0).any() else 0.0

        save_flux_pair_npz(
            out_seq_dir,
            f"seq{SEQ_INDEX:04d}_fullSampler",
            flux_gt=flux_phys,
            flux_pred=recon_phys_np,
            real_index=int(SEQ_INDEX),
            dt_saved=dt_saved,
            sigma_used=sigma_used_sampler,
            sigma_min=sigma_min_used,
            sigma_max=sigma_max_used,
        )

        save_flux_pair_npz(
            out_seq_dir,
            f"seq{SEQ_INDEX:04d}_GT_only",
            flux_gt=flux_phys,
            flux_pred=flux_phys,
            real_index=int(SEQ_INDEX),
            dt_saved=dt_saved,
            sigma_used=-1.0,
            sigma_min=float(SIGMA_MIN),
            sigma_max=float(SIGMA_MAX),
        )

    print(f"Saved visualization .npz files to: {out_seq_dir}")

    out_path = os.path.join(out_dir, f"overfit_ldm_{datetime.now().strftime('%Y%m%d-%H%M%S')}.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vae_ckpt": VAE_CKPT,
            "seq_index": int(SEQ_INDEX),
            "latent_scale": float(z_scale.item()),  # IMPORTANT for reproducibility
            "config": {
                "H": H,
                "W": W,
                "T": T,
                "batch_size": BATCH_SIZE,
                "epochs": EPOCHS,
                "steps_per_epoch": STEPS_PER_EPOCH,
                "lr": LR,
                "channels": CHANNELS,
                "attn_resolutions": ATTN_RES,
                "num_res_blocks": NUM_RES_BLOCKS,
                "sample_steps": SAMPLE_STEPS,
                "sigma_min": SIGMA_MIN,
                "sigma_max": SIGMA_MAX,
                "x0_aux_weight": X0_AUX_WEIGHT,
                "high_sigma_weight": HIGH_SIGMA_WEIGHT,
                "high_sigma_weight_pow": HIGH_SIGMA_WEIGHT_POW,
                "p_force_sigma_max": P_FORCE_SIGMA_MAX,
                "use_cond": USE_COND,
                "latent_normalization": True,
            },
            "metrics": {
                "mse_trans": mse_trans,
                "mse_phys": mse_phys,
                "mae_phys": mae_phys,
                "vae_floor_mse_trans": vae_floor_mse_trans,
                "vae_floor_mse_phys": vae_floor_mse_phys,
                "vae_floor_mae_phys": vae_floor_mae_phys,
                "latent_mse_norm": lat_mse_n,
            },
            "flux_scaler": scaler_meta,
        },
        out_path,
    )
    print(f"Saved overfit checkpoint: {out_path}")


if __name__ == "__main__":
    main()