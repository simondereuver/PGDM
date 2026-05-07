# src/train_ldm_hc.py
import os
import numpy as np
import torch
from accelerate import Accelerator
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Subset

from src.data.hc_dataloader import load_or_generate_heat_flux, LDMDataset, collate_fn_ldm_T
from src.data.latent_scaling import estimate_latent_norm_stats
from src.data.scaling import FluxScaler
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.conditioning import HCCondAdapter
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.diffusion import training_loop_hc, ScheduleLogLinear
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.physics_loss.hc_loss import make_hc_physics_loss
from src.diffusion.diffusion_interface import LossConfig
from src.training_analytics.cond_probe import (
    compute_cond_sensitivity_metrics_sigma_binned,
    compute_collapse_metrics_sigma_binned,
)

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


def main():
    # Data config
    H = W = 128
    T = 32
    B = 4096
    train_B = 4096  # subset if desired

    # Split config
    TRAIN_FRAC = 0.8
    VAL_FRAC = 0.1
    SPLIT_SEED = 42

    LATENT_STATS: dict[str, float] = {}

    # Latent normalization options
    USE_PER_CHANNEL_NORM = True
    LAT_NORM_BATCHES = 200  # estimate on first N batches from train loader

    # Cond sensitivity probe (helps verify cond affects output)
    COND_PROBE_EVERY = 50
    COND_PROBE_BATCH_CAP = 32

    epochs = 150
    save_every=128
    raw_flux, raw_T, params_list = load_or_generate_heat_flux(
        H=H, W=W, T=T, B=B,
        include_T=True,
        save_every=1,
        seed=0,
    )

    # Optional subset
    raw_flux = raw_flux[:train_B]
    params_list = params_list[:train_B]
    raw_T = raw_T[:train_B]

    # Persistent split file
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

    # Load VAE + scaler meta (MUST match VAE training)
    vae_ckpt = "checkpoints/vae/20260409-102728/vae_last.pt"
    assert os.path.exists(vae_ckpt), f"Missing VAE checkpoint: {vae_ckpt}"
    ckpt = torch.load(vae_ckpt, map_location="cpu", weights_only=False)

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

    # Device / perf knobs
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

    # Build VAE
    vae = VAE3D(latent_dim=64, in_ch=4, out_ch=4, base_ch=32, num_downsamples=2).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    # Dataset + split loaders
    batch_size = 8
    num_workers = 0 if os.name == "nt" else 8 # windows = 0, else 8 for linux

    #LDMDataset applies scaler.forward_np() (asinh/linear/std)
    base_ds = LDMDataset(
        raw_flux=raw_flux,
        raw_T=raw_T,
        params_list=params_list,
        scaler=scaler,
        T=T,
        H=H,
        W=W,
    )

    train_ds, train_dl = make_subset_loader(
        base_ds, idx_train,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        drop_last=True,
    )

    def _encode_latents(batch):
        x0_flux_trans, raw_T, _cond = batch
        x0_flux_trans = x0_flux_trans.to(device, non_blocking=True)
        mu, _ = vae.encoder(x0_flux_trans)
        return mu.float()

    # Latent normalization stats
    latent_stats = estimate_latent_norm_stats(
        dl=train_dl,
        encode_fn=_encode_latents,
        device=device,
        n_batches=LAT_NORM_BATCHES,
    )

    latent_mean = latent_stats.global_mean
    latent_std = latent_stats.global_std
    latent_mean_c = latent_stats.mean_c
    latent_std_c = latent_stats.std_c
    batches_used = latent_stats.batches_used
    latent_shape = latent_stats.latent_shape

    print(
        f"[latent norm] batches_used={batches_used} latent_shape={latent_shape} "
        f"global mean={latent_mean:+.3e} std={latent_std:.6f} "
        f"per-ch std: min={latent_stats.std_min:.6f} p50={latent_stats.std_p50:.6f} max={latent_stats.std_max:.6f}"
    )

    latent_std = max(latent_std, 1e-6)

    latent_mean_c_t = torch.from_numpy(latent_mean_c).to(device)
    latent_std_c_t = torch.from_numpy(latent_std_c).to(device).clamp_min(1e-6)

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

    # UNet in latent space
    H_lat = H // 4  # VAE downsamples twice: 128 -> 64 -> 32
    W_lat = W // 4
    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)

    unet = Unet(
        in_dim=H_lat,
        in_ch=64,
        out_ch=64,
        seq_len=T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=2,
        dropout=0.1,
        cond_map_channels=8,
        cond_adapter_cls=HCCondAdapter,
    ).to(device)

    model = EDMPrecond(
        net=unet,
        input_dims=(64, T, H_lat, W_lat),
    ).to(device)

    X0_AUX_WEIGHT = 0.5
    SIGMA_MIN = 0.02
    SIGMA_MAX = 10.0
    schedule = ScheduleLogLinear(N=1000, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX)

    # Preprocess: encode x0 -> latent z (on the fly) + normalize
    def preprocess_batch(batch, device_):
        x0_flux_trans, cond, raw_T = batch

        x0_flux_trans = x0_flux_trans.to(device_, non_blocking=True)
        cond = {k: v.to(device_, non_blocking=True) for k, v in cond.items()}

        with torch.no_grad():
            mu, _ = vae.encoder(x0_flux_trans)
            mu = mu.float()
            z_raw = mu

        # Normalize for diffusion
        if USE_PER_CHANNEL_NORM:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)  # -> (1,C,1,1,1)
            z = (z_raw - latent_mean_c_t.view(view)) / latent_std_c_t.view(view)
        else:
            z = (z_raw - latent_mean) / latent_std

        # Logging: normalized latent std
        LATENT_STATS["z_std_n"] = float(z.std().detach().cpu())

        return z, cond, raw_T

    # Training setup
    accelerator = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=2)

    dt_saved = float(params_list[0].get("dt_saved", 1.0))
    print("[INFO] dt_saved =", dt_saved)

    physics_fn = make_hc_physics_loss(
    flux_scale=flux_scale,
    #flux_transform_mode="asinh",   # e.g. "asinh"
    #flux_scaler_eps=1e-12,
    dx=1.0,
    dt_saved=dt_saved,                         # from your data generation
    save_every=save_every,                     # from your data generation
    w_pde=0.0,                                # set 0 if save_every > 1
    w_fourier=1.0,
    w_bc=1e-2,
    w_smooth=0.0,
    )
    physics_fn = None
    loss_cfg = LossConfig(w_data=1.0, w_physics=0.1)
    physics_name = "none"

    # Logging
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
            f"x0_aux_weight={X0_AUX_WEIGHT}, "
            f"epochs={epochs}, "
            f"latent_norm={'per_channel' if USE_PER_CHANNEL_NORM else 'global'} "
            f"(batches={batches_used})"
        ),
    )

    steps_per_epoch = len(train_dl)
    batch_seen = 0

    #loss_cfg.w_physics = 0.0
    writer.add_scalar("train/w_physics", loss_cfg.w_physics, 0)
    # Training loop
    loop = training_loop_hc(
        loader=train_dl,
        model=model,
        vae=vae,
        schedule=schedule,
        epochs=epochs,
        lr=1e-4,
        preprocess_batch=preprocess_batch,
        accelerator=accelerator,
        loss_cfg=loss_cfg,
        physics_loss_fn=physics_fn,
        channel_norm=USE_PER_CHANNEL_NORM,
        latent_mean_c=latent_mean_c_t,
        latent_std_c=latent_std_c_t,
        x0_aux_weight = 0.5
        x0_aux_weight=X0_AUX_WEIGHT,
    )

    try:
        for st in loop:
            writer.add_scalar("train/loss_total", float(st.loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_data", float(st.data_loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_physics", float(st.phys_loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_x0_aux", float(st.x0_aux.detach().cpu()), st.global_step)
            writer.add_scalar("latent/z_std_n", LATENT_STATS.get("z_std_n", 0.0), st.global_step)

            #Conditioning sensitivity probe, check if conditioning is affecting output
            if (
                COND_PROBE_EVERY > 0
                and isinstance(st.cond, dict)
                and (st.global_step % COND_PROBE_EVERY == 0)
            ):
                metrics = compute_cond_sensitivity_metrics_sigma_binned(
                    model=model,
                    xt=st.xt,
                    sigma=st.sigma,
                    cond=st.cond,
                    eval_batch_cap=COND_PROBE_BATCH_CAP,
                    sigma_min=SIGMA_MIN,
                    sigma_max=SIGMA_MAX,
                )
                collapse = compute_collapse_metrics_sigma_binned(
                    model=model,
                    xt=st.xt,
                    sigma=st.sigma,
                    cond=st.cond,
                    eval_batch_cap=COND_PROBE_BATCH_CAP,
                    sigma_min=SIGMA_MIN,
                    sigma_max=SIGMA_MAX,
                )

                for bin_name, m in collapse["bins"].items():
                    print(
                        f"  [COLLAPSE {bin_name}] "
                        f"x0_std={m['x0_std']:.3e} mean|x0|={m['x0_absmean']:.3e} "
                        f"eps_shortcut_rel={m['eps_shortcut_rel']:.3e}"
                    )
                # log sigma batch stats
                sb = metrics["sigma_batch"]

                # per-bin logs + prints
                print(
                    f"[COND PROBE step={st.global_step}] "
                    f"sigma(min/p50/max)={sb['min']:.3e}/{sb['p50']:.3e}/{sb['max']:.3e}"
                )

                for bin_name, m in metrics["bins"].items():
                    # print EXACTLY your labels
                    print(
                        f"  [{bin_name}] eval_b={int(m['eval_b'])} "
                        f"sigma(mean|min|max)={m['sigma_mean']:.3e}|{m['sigma_min']:.3e}|{m['sigma_max']:.3e} | "
                        f"eps rel(all): shuf={m['eps_rel_all_shuf']:.3e} zero={m['eps_rel_all_zero']:.3e} | "
                        f"x0  rel(all): shuf={m['x0_rel_all_shuf']:.3e} zero={m['x0_rel_all_zero']:.3e} | "
                        f"eps rel(maps): shuf={m['eps_rel_maps_shuf']:.3e} zero={m['eps_rel_maps_zero']:.3e} | "
                        f"eps rel(vec): shuf={m['eps_rel_vec_shuf']:.3e} zero={m['eps_rel_vec_zero']:.3e}"
                    )

            batch_seen += 1
            if (batch_seen % steps_per_epoch) == 0:
                loss_cfg.w_physics = 0.0
                writer.add_scalar("train/w_physics", loss_cfg.w_physics, st.global_step)

    finally:
        writer.close()

    # Save DM checkpoint (include scaler + split + latent norm)
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_out = f"checkpoints/unet3d_latent_lat64_phys={physics_name}_{run_id}.pt"

    torch.save(
        {
            "state_dict": model.state_dict(),
            "edm": {
                "input_dims": tuple(model.input_dims),
            },
            "vae_ckpt": vae_ckpt,
            "flux_scaler": scaler_meta,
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
            "schedule": {"type": "loglinear", "N": 1000, "sigma_min": float(SIGMA_MIN), "sigma_max": float(SIGMA_MAX)},
            "latent_norm": {
                "mode": "per_channel" if USE_PER_CHANNEL_NORM else "global",
                "batches_used": int(batches_used),
                "latent_shape": tuple(latent_shape) if latent_shape is not None else None,
                "global": {"mean": float(latent_mean), "std": float(latent_std)},
                "per_channel": {"mean_c": latent_mean_c.astype(np.float32), "std_c": latent_std_c.astype(np.float32)},
            },
        },
        ckpt_out,
    )
    print("Saved:", ckpt_out)
    print("[Note] val_dl and test_dl are ready for evaluation scripts.")


if __name__ == "__main__":
    main()