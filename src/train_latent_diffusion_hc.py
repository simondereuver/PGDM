# src/train_latent_diffusion_hc.py
import os
import numpy as np
import torch
from accelerate import Accelerator
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Subset

from src.data.hc_dataloader import load_or_generate_heat_flux, LDMDataset, collate_fn_ldm_T
from src.data.scaling import FluxScaler
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.diffusion import training_loop, ScheduleLogLinear
from src.diffusion.embeddings import SigmaEmbedderSinCos
# from src.diffusion.physics_loss.hc_loss import hc_physics_loss
from src.diffusion.diffusion_interface import LossConfig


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


def load_scaler_from_vae_ckpt(ckpt: dict) -> tuple[FluxScaler, dict]:
    """
    Returns:
      scaler: FluxScaler(mode, scale, eps)
      meta:   dict with fields for logging/saving

    Expected NEW keys (from updated VAE training):
      - flux_scale
      - flux_transform_mode   ("asinh"|"linear"|"std")
      - scale_est_mode        ("std"|"p99")  (optional)
      - flux_scaler_eps       (optional)

    Old checkpoints might contain:
      - flux_scale
      - flux_scale_mode       (fallback)
    """
    if "flux_scale" not in ckpt:
        raise KeyError("VAE checkpoint missing 'flux_scale'")

    flux_scale = float(ckpt["flux_scale"])

    flux_transform_mode = ckpt.get("flux_transform_mode", None)
    if flux_transform_mode is None:
        flux_transform_mode = ckpt.get("flux_scale_mode", "std")
    flux_transform_mode = str(flux_transform_mode).lower()

    scale_est_mode = ckpt.get("scale_est_mode", ckpt.get("flux_scale_est_mode", None))
    if scale_est_mode is None:
        scale_est_mode = "std"
    scale_est_mode = str(scale_est_mode).lower()

    flux_scaler_eps = float(ckpt.get("flux_scaler_eps", 1e-12))

    scaler = FluxScaler(mode=flux_transform_mode, scale=flux_scale, eps=flux_scaler_eps)
    meta = {
        "flux_scale": flux_scale,
        "flux_transform_mode": flux_transform_mode,
        "scale_est_mode": scale_est_mode,
        "flux_scaler_eps": flux_scaler_eps,
    }
    return scaler, meta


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
        collate_fn=collate_fn_ldm_T,
    )
    return subset, dl


def _shuffle_cond_batch(cond: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Shuffle conditioning across batch dimension for sensitivity checks."""
    bsz = next(iter(cond.values())).shape[0]
    perm = torch.randperm(bsz, device=next(iter(cond.values())).device)
    return {k: v[perm] for k, v in cond.items()}


def _zero_cond_batch(cond: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Zero-out conditioning tensors (same shapes)."""
    return {k: torch.zeros_like(v) for k, v in cond.items()}


@torch.no_grad()
def compute_cond_sensitivity_metrics(
    model: torch.nn.Module,
    x0: torch.Tensor,
    sigma: torch.Tensor,
    cond: dict[str, torch.Tensor],
    eval_batch_cap: int = 4,
) -> dict[str, float]:
    """
    Compare eps predictions under:
      - true cond
      - shuffled cond across batch
      - zero cond
    Returns absolute and relative MSE deltas wrt base eps.
    """
    use_b = min(int(eval_batch_cap), int(x0.shape[0]))
    x = x0[:use_b]
    s = sigma[:use_b]
    c = {k: v[:use_b] for k, v in cond.items()}

    was_training = model.training
    model.eval()

    eps_base = model.predict_eps(x, s, cond=c)
    eps_shuf = model.predict_eps(x, s, cond=_shuffle_cond_batch(c))
    eps_zero = model.predict_eps(x, s, cond=_zero_cond_batch(c))

    base_rms = (eps_base.pow(2).mean().sqrt()).clamp_min(1e-12)
    mse_shuf = (eps_base - eps_shuf).pow(2).mean()
    mse_zero = (eps_base - eps_zero).pow(2).mean()

    if was_training:
        model.train()

    return {
        "mse_shuf": float(mse_shuf.detach().cpu()),
        "mse_zero": float(mse_zero.detach().cpu()),
        "rel_shuf": float((mse_shuf.sqrt() / base_rms).detach().cpu()),
        "rel_zero": float((mse_zero.sqrt() / base_rms).detach().cpu()),
        "base_rms": float(base_rms.detach().cpu()),
        "eval_b": float(use_b),
    }


def main():
    # -------------------
    # Data config
    # -------------------
    H = W = 128
    T = 32
    B = 4096
    train_B = 4096  # subset if desired

    # Split config
    TRAIN_FRAC = 0.8
    VAL_FRAC = 0.1
    SPLIT_SEED = 42

    # --- latent target options ---
    USE_POSTERIOR_LATENTS = False          # <--- main change
    LOGVAR_CLAMP = None #(-10.0, 6.0)           # prevents insane std outliers (optional but recommended)
    LATENT_STATS = {}                    # will be filled by preprocess_batch for logging

    # Cond sensitivity probe (helps verify cond affects output)
    COND_PROBE_EVERY = 50
    COND_PROBE_BATCH_CAP = 4

    raw_flux, params_list = load_or_generate_heat_flux(
        H=H, W=W, T=T, B=B,
        include_T=False,   # physics-off mode
        save_every=128,
        seed=0,
    )
    # raw_flux, raw_T, params_list = load_or_generate_heat_flux(H=H, W=W, T=T, B=B, include_T=True, save_every=128, seed=0)

    # Optional subset (still memmap-backed)
    raw_flux = raw_flux[:train_B]
    # raw_T = raw_T[:train_B]
    params_list = params_list[:train_B]

    # Persistent split file (so LDM/val/test are stable across runs)
    split_path = os.path.join(
        "data",
        "heat_conduction",
        "splits",
        f"splits_{H}x{W}_T{T}_B{train_B}_seed{SPLIT_SEED}.npz",
    )
    idx_train, idx_val, idx_test = make_or_load_split_indices(
        n=train_B,
        train_frac=TRAIN_FRAC,
        val_frac=VAL_FRAC,
        seed=SPLIT_SEED,
        save_path=split_path,
    )
    print(f"[Split] train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")
    print(f"[Split] path={split_path}")

    # -------------------
    # Load VAE + scaler meta (MUST match VAE training)
    # -------------------
    vae_ckpt = "checkpoints/vae/20260222-181909/vae_last.pt"
    assert os.path.exists(vae_ckpt), f"Missing VAE checkpoint: {vae_ckpt}"
    ckpt = torch.load(vae_ckpt, map_location="cpu")

    scaler, scaler_meta = load_scaler_from_vae_ckpt(ckpt)

    flux_scale = scaler_meta["flux_scale"]
    flux_transform_mode = scaler_meta["flux_transform_mode"]
    flux_scaler_eps = scaler_meta["flux_scaler_eps"]

    print(
        "[VAE ckpt] "
        f"flux_scale={flux_scale:.6e} "
        f"transform_mode={flux_transform_mode} "
        f"scale_est={scaler_meta['scale_est_mode']} "
        f"eps={flux_scaler_eps:.1e}"
    )

    # -------------------
    # Device / perf knobs
    # -------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("num gpu available:", torch.cuda.device_count())

    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("Enabled TF32 for matmul/cudnn")
        except Exception:
            pass

    # -------------------
    # Build VAE (frozen)
    # -------------------
    vae = VAE3D(latent_dim=64, in_ch=2, out_ch=2, base_ch=32, num_downsamples=2).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    # -------------------
    # Dataset + split loaders
    # -------------------
    batch_size = 16
    num_workers = 0 if os.name == "nt" else 8  # Windows-safe

    # IMPORTANT: LDMDataset applies scaler.forward_np() (asinh/linear/std) with NO clipping
    base_ds = LDMDataset(
        raw_flux=raw_flux,
        raw_T=None,
        # raw_T=raw_T,
        params_list=params_list, 
        scaler=scaler, 
        T=T, 
        H=H, 
        W=W
    )

    train_ds, train_dl = make_subset_loader(
        base_ds, idx_train,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        drop_last=True,
    )
    val_ds, val_dl = make_subset_loader(
        base_ds, idx_val,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
    )
    test_ds, test_dl = make_subset_loader(
        base_ds, idx_test,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
    )

    # -------------------
    # UNet on latents
    # -------------------
    H_lat = H // 4  # VAE downsamples twice: 128 -> 64 -> 32
    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)

    model = Unet(
        in_dim=H_lat,
        in_ch=64,
        out_ch=64,
        seq_len=T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=1,
        dropout=0.1,
        cond_map_channels=3,
    ).to(device)

    schedule = ScheduleLogLinear(N=1000, sigma_min=0.02, sigma_max=10.0)

    # -------------------
    # Preprocess: encode x0 -> mu latents (on the fly)
    # -------------------
    def preprocess_batch(batch, device_):
        # batch from collate_fn_ldm_T in physics-off mode: (x0, cond)
        x0_flux_trans, cond = batch

        x0_flux_trans = x0_flux_trans.to(device_, non_blocking=True)
        cond = {k: v.to(device_, non_blocking=True) for k, v in cond.items()}
        # T_gt = T_gt.to(device_, non_blocking=True)

        with torch.no_grad():
            mu, logvar = vae.encoder(x0_flux_trans)

            if LOGVAR_CLAMP is not None:
                logvar = logvar.clamp(LOGVAR_CLAMP[0], LOGVAR_CLAMP[1])

            if USE_POSTERIOR_LATENTS:
                std = torch.exp(0.5 * logvar)
                eps = torch.randn_like(std)
                z = mu + eps * std
            else:
                z = mu

            # stats unchanged...
            LATENT_STATS["mu_mean"] = float(mu.mean().detach().cpu())
            LATENT_STATS["mu_std"]  = float(mu.std().detach().cpu())
            LATENT_STATS["mu_maxabs"] = float(mu.abs().max().detach().cpu())
            LATENT_STATS["logvar_mean"] = float(logvar.mean().detach().cpu())
            LATENT_STATS["logvar_std"]  = float(logvar.std().detach().cpu())
            LATENT_STATS["std_mean"]    = float(torch.exp(0.5 * logvar).mean().detach().cpu())
            LATENT_STATS["z_mean"] = float(z.mean().detach().cpu())
            LATENT_STATS["z_std"]  = float(z.std().detach().cpu())
            LATENT_STATS["z_maxabs"] = float(z.abs().max().detach().cpu())

        # Attach for physics only (disabled for now)
        # cond["T_gt"] = T_gt
        return z, cond

    # -------------------
    # Training setup
    # -------------------
    accelerator = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=2)
    epochs = 150

    dt_saved = float(params_list[0].get("dt_saved", 1.0))
    # optional safety check (fast):
    # assert all(abs(float(p.get("dt_saved", dt_saved)) - dt_saved) < 1e-12 for p in params_list)
    print("[INFO] dt_saved =", dt_saved)
    
    #physics_fn = hc_physics_loss(
    #    decoder=vae.decoder,
    #    flux_scale=flux_scale,
    #    flux_transform_mode=flux_transform_mode,
    #    flux_scaler_eps=flux_scaler_eps,
    #    dx=1.0,
    #    dt_saved=dt_saved,     # <-- constant from params_list[0]
    #    w_bc=1.0,
    #    w_pde=0.1,
    #    w_fourier=0.1,
    #    w_smooth=0.0,
    #    band=1,
    #    latent_clip=3.0,
    #    latent_soft_clip=True,
    #    decode_fp32=True,
    #)
    physics_fn = None

    loss_cfg = LossConfig(w_data=1.0, w_physics=0.0)
    physics_name = "none"

    # -------------------
    # Logging
    # -------------------
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", "dm", run_id)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    writer.add_text(
        "hparams",
        (
            f"H={H}, W={W}, T={T}, B={B}, train_B={train_B}, "
            f"split=({len(idx_train)}/{len(idx_val)}/{len(idx_test)}), seed={SPLIT_SEED}, "
            f"batch_size={batch_size}, num_workers={num_workers}, "
            f"flux_scale={flux_scale:.6e}, transform_mode={flux_transform_mode}, eps={flux_scaler_eps:.1e}, "
            f"physics_loss={physics_name}, w_data={loss_cfg.w_data}, w_physics={loss_cfg.w_physics}, "
            f"epochs={epochs}"
        ),
    )

    # Physics ramp (optional, keep as you had)
    #loss_cfg.w_physics = 0.0
    #MAX_W = 0.4
    #WARMUP = 50
    #RAMP = 50
#
    #def phys_w(epoch: int) -> float:
    #    if epoch < WARMUP:
    #        return 0.0
    #    if epoch < WARMUP + RAMP:
    #        return MAX_W * (epoch - WARMUP + 1) / RAMP
    #    return MAX_W

    steps_per_epoch = len(train_dl)
    batch_seen = 0

    #loss_cfg.w_physics = phys_w(0)
    loss_cfg.w_physics = 0.0
    writer.add_scalar("train/w_physics", loss_cfg.w_physics, 0)

    # -------------------
    # Training loop (TRAIN ONLY)
    # -------------------
    loop = training_loop(
        loader=train_dl,
        model=model,
        schedule=schedule,
        epochs=epochs,
        lr=1e-4,
        preprocess_batch=preprocess_batch,
        accelerator=accelerator,
        loss_cfg=loss_cfg,
        physics_loss_fn=physics_fn,
    )

    try:
        for st in loop:
            writer.add_scalar("train/loss_total", float(st.loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_data", float(st.data_loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_physics", float(st.phys_loss.detach().cpu()), st.global_step)

            writer.add_scalar("latent/mu_mean", LATENT_STATS.get("mu_mean", 0.0), st.global_step)
            writer.add_scalar("latent/mu_std",  LATENT_STATS.get("mu_std", 0.0),  st.global_step)
            writer.add_scalar("latent/mu_maxabs", LATENT_STATS.get("mu_maxabs", 0.0), st.global_step)

            writer.add_scalar("latent/logvar_mean", LATENT_STATS.get("logvar_mean", 0.0), st.global_step)
            writer.add_scalar("latent/logvar_std",  LATENT_STATS.get("logvar_std", 0.0),  st.global_step)
            writer.add_scalar("latent/std_mean",    LATENT_STATS.get("std_mean", 0.0),    st.global_step)

            writer.add_scalar("latent/z_mean", LATENT_STATS.get("z_mean", 0.0), st.global_step)
            writer.add_scalar("latent/z_std",  LATENT_STATS.get("z_std", 0.0),  st.global_step)
            writer.add_scalar("latent/z_maxabs", LATENT_STATS.get("z_maxabs", 0.0), st.global_step)

            # ---- Conditioning sensitivity probe ----
            if (
                COND_PROBE_EVERY > 0
                and isinstance(st.cond, dict)
                and (st.global_step % COND_PROBE_EVERY == 0)
            ):
                metrics = compute_cond_sensitivity_metrics(
                    model=model,
                    x0=st.x0,
                    sigma=st.sigma,
                    cond=st.cond,
                    eval_batch_cap=COND_PROBE_BATCH_CAP,
                )
                writer.add_scalar("cond_probe/mse_shuffled", metrics["mse_shuf"], st.global_step)
                writer.add_scalar("cond_probe/mse_zero", metrics["mse_zero"], st.global_step)
                writer.add_scalar("cond_probe/rel_shuffled", metrics["rel_shuf"], st.global_step)
                writer.add_scalar("cond_probe/rel_zero", metrics["rel_zero"], st.global_step)
                writer.add_scalar("cond_probe/base_rms", metrics["base_rms"], st.global_step)

                print(
                    f"[COND PROBE step={st.global_step}] "
                    f"eval_b={int(metrics['eval_b'])} "
                    f"mse_shuf={metrics['mse_shuf']:.3e} "
                    f"mse_zero={metrics['mse_zero']:.3e} "
                    f"rel_shuf={metrics['rel_shuf']:.3e} "
                    f"rel_zero={metrics['rel_zero']:.3e}"
                )


            batch_seen += 1
            if (batch_seen % steps_per_epoch) == 0:
                #next_epoch = batch_seen // steps_per_epoch
                #loss_cfg.w_physics = phys_w(next_epoch)
                # next_epoch = batch_seen // steps_per_epoch
                loss_cfg.w_physics = 0.0
                writer.add_scalar("train/w_physics", loss_cfg.w_physics, st.global_step)

    finally:
        writer.close()

    # -------------------
    # Save DM checkpoint (include scaler + split!)
    # -------------------
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_out = f"checkpoints/unet3d_latent_lat64_phys={physics_name}_{run_id}.pt"

    torch.save(
        {
            "state_dict": model.state_dict(),
            "vae_ckpt": vae_ckpt,
            "flux_scaler": scaler_meta,   # everything needed to recreate FluxScaler later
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
            "schedule": {"type": "loglinear", "N": 1000, "sigma_min": 0.02, "sigma_max": 10.0},
            "latent_target": "posterior_sample" if USE_POSTERIOR_LATENTS else "mu_only",
            "logvar_clamp": LOGVAR_CLAMP,
        },
        ckpt_out,
    )
    print("Saved:", ckpt_out)
    print(f"[Note] val_dl and test_dl are ready for evaluation scripts.")


if __name__ == "__main__":
    main()
