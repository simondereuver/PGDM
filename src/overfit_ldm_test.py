import os
import numpy as np
import torch
from datetime import datetime
import matplotlib.pyplot as plt
from torch import nn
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
        total, data_loss, _ = model.get_loss(x0, sigma, eps, cfg=cfg, physics_loss_fn=None, cond=cond)
        vals.append(float(data_loss.detach().cpu()))
    return float(np.mean(vals))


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
    """
    Save qualitative plots for overfit diagnostics.
    flux_gt/pred: (T,2,H,W)
    """
    os.makedirs(out_dir, exist_ok=True)
    T = int(flux_gt.shape[0])
    frame_ids = sorted(set([0, T // 2, T - 1]))

    err = flux_pred - flux_gt
    mae_t = np.mean(np.abs(err), axis=(1, 2, 3))
    mse_t = np.mean(err**2, axis=(1, 2, 3))

    # Time-series error plot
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

    # Channel-wise qualitative frames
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
    EPOCHS = 500
    LR = 1e-4

    EVAL_EVERY_STEPS = 100
    EVAL_TRIALS = 32
    SAMPLE_STEPS = 40

    # Match your current DM setup
    CHANNELS = [32, 64, 128, 128]
    ATTN_RES = [16, 8]
    NUM_RES_BLOCKS = 1
    DROPOUT = 0.1

    # -------------------
    # Device
    # -------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda_amp = (device.type == "cuda")
    grad_scaler = GradScaler("cuda", enabled=use_cuda_amp)

    print("Using device:", device)

    # -------------------
    # Data (flux only)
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
        mu, logvar = vae.encoder(x0_flux)
        z_single = mu[0].detach().cpu()  # (64,T,32,32)

    cond_single = build_cond_from_params(params_list[SEQ_INDEX], T=T, H=H, W=W)

    # -------------------
    # Dataset/loader: repeat same sample
    # -------------------
    ds = SingleSeqLatentDataset(z_single=z_single, cond_single=cond_single, length=STEPS_PER_EPOCH)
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

    schedule = ScheduleLogLinear(N=1000, sigma_min=0.02, sigma_max=10.0)
    cfg = LossConfig(w_data=1.0, w_physics=0.0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    # -------------------
    # Train
    # -------------------
    global_step = 0
    model.train()

    for epoch in range(1, EPOCHS + 1):
        running = []
        for z_batch, cond_batch in dl:
            x0 = z_batch.to(device, non_blocking=True)
            cond = {k: v.to(device, non_blocking=True) for k, v in cond_batch.items()}

            sigma = schedule.sample_batch(x0)
            while sigma.ndim < x0.ndim:
                sigma = sigma.unsqueeze(-1)
            eps = torch.randn_like(x0)

            optimizer.zero_grad(set_to_none=True)
            if use_cuda_amp:
                with autocast("cuda", dtype=torch.float16):
                    total, data_loss, _ = model.get_loss(
                        x0,
                        sigma,
                        eps,
                        cfg=cfg,
                        physics_loss_fn=None,
                        cond=cond,
                    )
                grad_scaler.scale(total).backward()
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                total, data_loss, _ = model.get_loss(
                    x0,
                    sigma,
                    eps,
                    cfg=cfg,
                    physics_loss_fn=None,
                    cond=cond,
                )
                total.backward()
                optimizer.step()

            global_step += 1
            running.append(float(data_loss.detach().cpu()))

            if (global_step % EVAL_EVERY_STEPS) == 0:
                with torch.no_grad():
                    eval_x0 = z_single.unsqueeze(0).to(device)
                    eval_cond = {k: v.unsqueeze(0).to(device) for k, v in cond_single.items()}
                    eval_obj = eval_noise_objective(
                        model=model,
                        x0=eval_x0,
                        cond=eval_cond,
                        schedule=schedule,
                        n_trials=EVAL_TRIALS,
                        device=device,
                    )
                    sens = eval_zero_cond_sensitivity(
                        model=model,
                        x0=eval_x0,
                        cond=eval_cond,
                        schedule=schedule,
                    )

                print(
                    f"[step {global_step}] train_data_loss={np.mean(running):.4e} "
                    f"eval_data_loss={eval_obj:.4e} "
                    f"zero_mse={sens['mse_zero']:.4e} rel_zero={sens['rel_zero']:.4e}"
                )

        print(f"[epoch {epoch:03d}] mean_train_data_loss={np.mean(running):.4e}")

    # -------------------
    # Final evaluation: sample and decode on the same sequence
    # -------------------
    model.eval()
    with torch.no_grad():
        cond_eval = {k: v.unsqueeze(0).to(device) for k, v in cond_single.items()}
        sigmas = schedule.sample_sigmas(SAMPLE_STEPS).to(device)

        xt_final = None
        for xt in samples(model=model, sigmas=sigmas, batchsize=1, cond=cond_eval):
            xt_final = xt

        recon_trans = vae.decoder(xt_final)  # (1,2,T,H,W)
        recon_trans_np = recon_trans.detach().cpu().numpy()[0].transpose(1, 0, 2, 3).astype(np.float32)  # (T,2,H,W)
        recon_phys_np = scaler.inverse_np(recon_trans_np)

        mse_trans = float(np.mean((recon_trans_np - flux_trans) ** 2))
        mse_phys = float(np.mean((recon_phys_np - flux_phys) ** 2))
        mae_phys = float(np.mean(np.abs(recon_phys_np - flux_phys)))

    print("\n=== OVERFIT SINGLE-SEQUENCE RESULTS ===")
    print(f"seq_index={SEQ_INDEX}")
    print(f"final_transformed_MSE={mse_trans:.6e}")
    print(f"final_physical_MSE={mse_phys:.6e}")
    print(f"final_physical_MAE={mae_phys:.6e}")

    out_dir = os.path.join("runs", "dm", "overfit_single")
    os.makedirs(out_dir, exist_ok=True)
    save_overfit_plots(
        flux_gt=flux_phys,
        flux_pred=recon_phys_np,
        out_dir=out_dir,
        seq_index=SEQ_INDEX,
    )
    print(f"Saved qualitative plots to: {out_dir}")

    out_path = os.path.join(out_dir, f"overfit_ldm_{datetime.now().strftime('%Y%m%d-%H%M%S')}.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "vae_ckpt": VAE_CKPT,
            "seq_index": int(SEQ_INDEX),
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
            },
            "metrics": {
                "mse_trans": mse_trans,
                "mse_phys": mse_phys,
                "mae_phys": mae_phys,
            },
            "flux_scaler": scaler_meta,
        },
        out_path,
    )
    print(f"Saved overfit checkpoint: {out_path}")


if __name__ == "__main__":
    main()
