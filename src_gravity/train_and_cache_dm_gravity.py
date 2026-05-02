from __future__ import annotations

import copy
import glob
import os
from datetime import datetime

import numpy as np
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from src.data.gravity_dataloader import (
    GravityLDMDataset,
    collate_fn_gravity,
    load_or_generate_gravity_potential,
)
from src.data.latent_scaling import estimate_latent_norm_stats
from src.diffusion.VAE import VAE3D
from src.diffusion.diffusion import ScheduleLogLinear
from src.diffusion.diffusion_interface import LossConfig
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.model_unet import Unet
from src.diffusion.training_loop_latent_dm import (
    training_loop_latent_dm,
    generate_train_sample,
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
        collate_fn=collate_fn_gravity,
    )
    return subset, dl


def find_latest_vae_checkpoint(root: str) -> str:
    paths = sorted(glob.glob(os.path.join(root, "*", "vae_best.pt")))
    if not paths:
        raise FileNotFoundError(f"No VAE checkpoint found under {root}")
    return paths[-1]


@torch.no_grad()
def evaluate_latent_dm_epoch(
    *,
    val_loader,
    model,
    vae,
    schedule,
    preprocess_batch,
    accelerator,
    loss_cfg,
    x0_aux_weight: float,
    eval_model_override=None,
):
    eval_model = eval_model_override if eval_model_override is not None else (
        accelerator.unwrap_model(model) if hasattr(accelerator, "unwrap_model") else model
    )
    eval_model.eval()
    vae.eval()

    totals = {
        "loss_total": 0.0,
        "loss_data": 0.0,
        "loss_physics": 0.0,
        "loss_x0_aux": 0.0,
    }
    n_samples = 0

    for batch in val_loader:
        if preprocess_batch is not None:
            batch = preprocess_batch(batch, accelerator.device)

        x0, sigma_vec, eps, cond, aux = generate_train_sample(batch, schedule)

        sigma_b = sigma_vec
        while sigma_b.ndim < x0.ndim:
            sigma_b = sigma_b.unsqueeze(-1)

        xt = x0 + sigma_b * eps

        with accelerator.autocast():
            eps_hat = eval_model.predict_eps(xt, sigma_vec, cond=cond)

        data_loss = (eps_hat - eps).pow(2).flatten(1).mean(dim=1).mean()
        x0_hat = xt - sigma_b * eps_hat
        x0_aux = (x0_hat - x0).pow(2).flatten(1).mean(dim=1).mean()

        phys_loss = x0.new_zeros(())

        loss = (
            float(loss_cfg.w_data) * data_loss
            + float(x0_aux_weight) * x0_aux
        )

        bs = x0.shape[0]
        totals["loss_total"] += float(loss.detach().cpu()) * bs
        totals["loss_data"] += float(data_loss.detach().cpu()) * bs
        totals["loss_physics"] += float(phys_loss.detach().cpu()) * bs
        totals["loss_x0_aux"] += float(x0_aux.detach().cpu()) * bs
        n_samples += bs

    if n_samples == 0:
        return {k: 0.0 for k in totals}

    return {k: v / n_samples for k, v in totals.items()}


def main():
    H = W = 128
    T = 32
    B = 4096
    train_B = 4096

    TRAIN_FRAC = 0.8
    VAL_FRAC = 0.1
    SPLIT_SEED = 42

    USE_PER_CHANNEL_NORM = True
    LAT_NORM_BATCHES = 200

    epochs = 150
    batch_size = 8
    num_workers = 0 if os.name == "nt" else 8
    learning_rate = 1e-4

    x0_aux_weight = 0.0
    USE_COND_MAPS = False

    USE_EMA = True
    EMA_DECAY = 0.9995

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
        f"single_mass_splits_{H}x{W}_T{T}_B{train_B}_seed{SPLIT_SEED}.npz",
    )
    idx_train, idx_val, idx_test = make_or_load_split_indices(
        n=train_B,
        train_frac=TRAIN_FRAC,
        val_frac=VAL_FRAC,
        seed=SPLIT_SEED,
        save_path=split_path,
    )
    print(f"[Split] train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")

    vae_ckpt = find_latest_vae_checkpoint("checkpoints/vae_gravity_single_mass_potential")
    print("Using VAE checkpoint:", vae_ckpt)
    ckpt = torch.load(vae_ckpt, map_location="cpu")
    assert ckpt.get("data_kind") == "single_mass_potential", (
        "VAE checkpoint is not a single-mass-potential VAE"
    )

    phi_norm = ckpt.get("phi_norm", None)
    if phi_norm is None or str(phi_norm.get("mode", "")).lower() != "global_fixed":
        raise RuntimeError(
            "VAE checkpoint is missing global_fixed phi_norm stats. "
            "Retrain the VAE with the corrected VAE trainer first."
        )

    phi_mu = float(phi_norm["mu"])
    phi_std = float(phi_norm["std"])
    print(f"[phi norm] mode=global_fixed mu={phi_mu:+.6e} std={phi_std:.6e}")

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

    base_ds = GravityLDMDataset(
        raw_maps=raw_maps,
        raw_positions=raw_positions,
        params_list=params_list,
        T=T,
        H=H,
        W=W,
        normalize_mode="global_fixed",
        phi_norm_eps=1e-6,
        global_phi_mu=phi_mu,
        global_phi_std=phi_std,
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
    _test_ds, _test_dl = make_subset_loader(
        base_ds,
        idx_test,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
    )

    xb, condb, posb = next(iter(train_dl))
    print("[sanity] x0:", tuple(xb.shape))
    print("[sanity] cond maps:", tuple(condb["maps"].shape) if condb["maps"] is not None else None)
    print("[sanity] cond vec:", tuple(condb["vec"].shape))
    print("[sanity] positions:", tuple(posb.shape))
    print(f"[config] USE_COND_MAPS={USE_COND_MAPS} USE_EMA={USE_EMA} EMA_DECAY={EMA_DECAY}")

    def _encode_latents(batch):
        x0_maps, _cond, _positions_gt = batch
        x0_maps = x0_maps.to(device, non_blocking=True)
        mu, _ = vae.encoder(x0_maps)
        return mu.float()

    latent_stats = estimate_latent_norm_stats(
        dl=train_dl,
        encode_fn=_encode_latents,
        device=device,
        n_batches=LAT_NORM_BATCHES,
    )

    latent_mean = latent_stats.global_mean
    latent_std = max(latent_stats.global_std, 1e-6)
    latent_mean_c = latent_stats.mean_c
    latent_std_c = np.maximum(latent_stats.std_c, 1e-6)
    batches_used = latent_stats.batches_used
    latent_shape = latent_stats.latent_shape

    print(
        f"[latent norm] batches_used={batches_used} latent_shape={latent_shape} "
        f"global mean={latent_mean:+.3e} std={latent_std:.6f} "
        f"per-ch std: min={latent_stats.std_min:.6f} "
        f"p50={latent_stats.std_p50:.6f} max={latent_stats.std_max:.6f}"
    )

    latent_mean_c_t = torch.from_numpy(latent_mean_c).to(device)
    latent_std_c_t = torch.from_numpy(latent_std_c).to(device)

    if latent_shape is None:
        raise RuntimeError("latent_shape is None after estimating latent normalization stats")

    latent_c = int(latent_shape[1])
    H_lat = int(latent_shape[-2])
    W_lat = int(latent_shape[-1])

    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)

    unet = Unet(
        in_dim=H_lat,
        in_ch=latent_c,
        out_ch=latent_c,
        seq_len=T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=2,
        dropout=0.0,
        cond_map_channels=(2 if USE_COND_MAPS else 0),
        cond_vec_dim=7,
        ctx_dim=128,
    ).to(device)

    model = EDMPrecond(
        net=unet,
        input_dims=(latent_c, T, H_lat, W_lat),
    ).to(device)

    ema_model = None
    if USE_EMA:
        ema_model = copy.deepcopy(model).to(device)
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    SIGMA_MIN = 0.02
    SIGMA_MAX = 10.0
    schedule = ScheduleLogLinear(N=1000, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX)

    def preprocess_batch(batch, device_):
        x0_maps, cond, positions_gt = batch
        x0_maps = x0_maps.to(device_, non_blocking=True)
        cond = {k: (v.to(device_, non_blocking=True) if torch.is_tensor(v) else v) for k, v in cond.items()}
        positions_gt = positions_gt.to(device_, non_blocking=True)

        with torch.no_grad():
            mu, _ = vae.encoder(x0_maps)
            z_raw = mu.float()

        if USE_PER_CHANNEL_NORM:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)
            z = (z_raw - latent_mean_c_t.view(view)) / latent_std_c_t.view(view)
        else:
            z = (z_raw - latent_mean) / latent_std

        if not USE_COND_MAPS:
            cond["maps"] = None

        return z, cond, positions_gt

    accelerator = Accelerator(
        mixed_precision="fp16",
        gradient_accumulation_steps=2,
    )

    physics_fn = None
    loss_cfg = LossConfig(w_data=1.0, w_physics=0.0)
    physics_name = "none"

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", "dm_gravity_single_mass_potential", run_id)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    writer.add_text(
        "hparams",
        (
            f"H={H}, W={W}, T={T}, B={B}, train_B={train_B}, "
            f"split=({len(idx_train)}/{len(idx_val)}/{len(idx_test)}), seed={SPLIT_SEED}, "
            f"batch_size={batch_size}, num_workers={num_workers}, "
            f"epochs={epochs}, lr={learning_rate}, "
            f"phi_norm_mode=global_fixed, phi_mu={phi_mu}, phi_std={phi_std}, "
            f"latent_norm={'per_channel' if USE_PER_CHANNEL_NORM else 'global'}, "
            f"use_cond_maps={USE_COND_MAPS}, x0_aux_weight={x0_aux_weight}, "
            f"use_ema={USE_EMA}, ema_decay={EMA_DECAY}"
        ),
    )

    loop = training_loop_latent_dm(
        loader=train_dl,
        model=model,
        vae=vae,
        schedule=schedule,
        epochs=epochs,
        lr=learning_rate,
        preprocess_batch=preprocess_batch,
        accelerator=accelerator,
        loss_cfg=loss_cfg,
        physics_loss_fn=physics_fn,
        channel_norm=USE_PER_CHANNEL_NORM,
        latent_mean_c=latent_mean_c_t,
        latent_std_c=latent_std_c_t,
        x0_aux_weight=x0_aux_weight,
        ema_model=ema_model,
        ema_decay=EMA_DECAY,
    )

    current_epoch = None
    epoch_totals = {
        "loss_total": 0.0,
        "loss_data": 0.0,
        "loss_physics": 0.0,
        "loss_x0_aux": 0.0,
    }
    epoch_n = 0

    def reset_epoch_accum():
        return {
            "loss_total": 0.0,
            "loss_data": 0.0,
            "loss_physics": 0.0,
            "loss_x0_aux": 0.0,
        }, 0

    def finalize_epoch(epoch_idx: int, totals: dict, n_samples: int):
        if n_samples == 0:
            return

        train_metrics = {k: v / n_samples for k, v in totals.items()}

        eval_model = ema_model if ema_model is not None else None
        val_metrics = evaluate_latent_dm_epoch(
            val_loader=val_dl,
            model=model,
            vae=vae,
            schedule=schedule,
            preprocess_batch=preprocess_batch,
            accelerator=accelerator,
            loss_cfg=loss_cfg,
            x0_aux_weight=x0_aux_weight,
            eval_model_override=eval_model,
        )

        epoch_num = epoch_idx + 1

        writer.add_scalar("train_epoch/loss_total", train_metrics["loss_total"], epoch_num)
        writer.add_scalar("train_epoch/loss_data", train_metrics["loss_data"], epoch_num)
        writer.add_scalar("train_epoch/loss_physics", train_metrics["loss_physics"], epoch_num)
        writer.add_scalar("train_epoch/loss_x0_aux", train_metrics["loss_x0_aux"], epoch_num)

        writer.add_scalar("val_epoch/loss_total", val_metrics["loss_total"], epoch_num)
        writer.add_scalar("val_epoch/loss_data", val_metrics["loss_data"], epoch_num)
        writer.add_scalar("val_epoch/loss_physics", val_metrics["loss_physics"], epoch_num)
        writer.add_scalar("val_epoch/loss_x0_aux", val_metrics["loss_x0_aux"], epoch_num)

        print(
            f"[epoch {epoch_num:03d}] "
            f"train_total={train_metrics['loss_total']:.6f} "
            f"train_data={train_metrics['loss_data']:.6f} "
            f"train_x0_aux={train_metrics['loss_x0_aux']:.6f} "
            f"train_phys={train_metrics['loss_physics']:.6f} | "
            f"val_total={val_metrics['loss_total']:.6f} "
            f"val_data={val_metrics['loss_data']:.6f} "
            f"val_x0_aux={val_metrics['loss_x0_aux']:.6f} "
            f"val_phys={val_metrics['loss_physics']:.6f}"
        )

    try:
        for st in loop:
            if current_epoch is None:
                current_epoch = st.epoch

            if st.epoch != current_epoch:
                finalize_epoch(current_epoch, epoch_totals, epoch_n)
                epoch_totals, epoch_n = reset_epoch_accum()
                current_epoch = st.epoch

            bs = int(st.x0.shape[0])
            epoch_totals["loss_total"] += float(st.loss.detach().cpu()) * bs
            epoch_totals["loss_data"] += float(st.data_loss.detach().cpu()) * bs
            epoch_totals["loss_physics"] += float(st.phys_loss.detach().cpu()) * bs
            epoch_totals["loss_x0_aux"] += float(st.x0_aux.detach().cpu()) * bs
            epoch_n += bs

            writer.add_scalar("train/loss_total", float(st.loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_data", float(st.data_loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_physics", float(st.phys_loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_x0_aux", float(st.x0_aux.detach().cpu()), st.global_step)

        if current_epoch is not None:
            finalize_epoch(current_epoch, epoch_totals, epoch_n)

    finally:
        writer.close()

    os.makedirs("checkpoints", exist_ok=True)
    ckpt_out = f"checkpoints/unet3d_latent_gravity_single_mass_potential_phys={physics_name}_{run_id}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "ema_state_dict": (ema_model.state_dict() if ema_model is not None else None),
            "ema_decay": float(EMA_DECAY),
            "data_kind": "single_mass_potential",
            "edm": {"input_dims": tuple(model.input_dims)},
            "vae_ckpt": vae_ckpt,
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
            "schedule": {
                "type": "loglinear",
                "N": 1000,
                "sigma_min": float(SIGMA_MIN),
                "sigma_max": float(SIGMA_MAX),
            },
            "latent_norm": {
                "mode": "per_channel" if USE_PER_CHANNEL_NORM else "global",
                "batches_used": int(batches_used),
                "latent_shape": tuple(latent_shape) if latent_shape is not None else None,
                "global": {"mean": float(latent_mean), "std": float(latent_std)},
                "per_channel": {
                    "mean_c": latent_mean_c.astype(np.float32),
                    "std_c": latent_std_c.astype(np.float32),
                },
            },
            "cond": {
                "map_channels": (2 if USE_COND_MAPS else 0),
                "vec_dim": 7,
            },
            "phi_norm": {
                "mode": "global_fixed",
                "mu": float(phi_mu),
                "std": float(phi_std),
            },
        },
        ckpt_out,
    )
    print("Saved:", ckpt_out)
    print(f"[Note] val_dl contains {len(val_ds)} validation samples.")


if __name__ == "__main__":
    main()