from __future__ import annotations

import os
from datetime import datetime

import numpy as np
import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from src.data.gravity_dataloader import GravityLDMDataset, collate_fn_gravity, load_or_generate_gravity_potential
from src.data.latent_scaling import estimate_latent_norm_stats
from src.diffusion.VAE import VAE3D
from src.diffusion.diffusion import ScheduleLogLinear
from src.diffusion.diffusion_interface import LossConfig
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.model_unet import Unet
from src.diffusion.training_loop_latent_dm import training_loop_latent_dm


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


def make_subset_loader(base_ds, indices: np.ndarray, *, batch_size: int, num_workers: int, shuffle: bool, drop_last: bool):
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


def main():
    # ---------------------------
    # Data config
    # ---------------------------
    H = W = 128
    T = 32
    B = 4096
    train_B = 4096

    # ---------------------------
    # Split config
    # ---------------------------
    TRAIN_FRAC = 0.8
    VAL_FRAC = 0.1
    SPLIT_SEED = 42

    # ---------------------------
    # Latent normalization
    # ---------------------------
    USE_PER_CHANNEL_NORM = True
    LAT_NORM_BATCHES = 200

    # ---------------------------
    # Train config
    # ---------------------------
    epochs = 150
    batch_size = 8
    num_workers = 0 if os.name == "nt" else 8
    learning_rate = 1e-4
    x0_aux_weight = 1.0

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

    # ---------------------------
    # Load Newton VAE metadata
    # ---------------------------
    vae_ckpt = "checkpoints/vae_gravity_newton/20260414-194038/vae_best.pt"
    assert os.path.exists(vae_ckpt), f"Missing Newton VAE checkpoint: {vae_ckpt}"
    ckpt = torch.load(vae_ckpt, map_location="cpu")
    assert ckpt.get("data_kind") == "newton_body_maps", "VAE checkpoint is not a Newtonian body-map VAE"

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

    # Fail fast on shape mismatches.
    xb, condb, posb = next(iter(train_dl))
    print("[sanity] x0:", tuple(xb.shape))
    print("[sanity] cond maps:", tuple(condb["maps"].shape))
    print("[sanity] cond vec:", tuple(condb["vec"].shape))
    print("[sanity] positions:", tuple(posb.shape))
    assert xb.ndim == 5 and xb.shape[1] == 2, f"Expected x0=(B,2,T,H,W), got {tuple(xb.shape)}"
    assert condb["maps"].ndim == 4 and condb["maps"].shape[1] == 2, f"Expected cond maps=(B,2,H,W), got {tuple(condb['maps'].shape)}"
    assert condb["vec"].ndim == 2 and condb["vec"].shape[1] == 10, f"Expected cond vec=(B,10), got {tuple(condb['vec'].shape)}"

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
        f"per-ch std: min={latent_stats.std_min:.6f} p50={latent_stats.std_p50:.6f} max={latent_stats.std_max:.6f}"
    )

    latent_mean_c_t = torch.from_numpy(latent_mean_c).to(device)
    latent_std_c_t = torch.from_numpy(latent_std_c).to(device)

    H_lat = H // 4
    W_lat = W // 4
    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)

    unet = Unet(
        in_dim=H_lat,
        in_ch=int(ckpt["latent_dim"]),
        out_ch=int(ckpt["latent_dim"]),
        seq_len=T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=2,
        dropout=0.1,
        cond_map_channels=2,
        cond_vec_dim=10,
    ).to(device)

    model = EDMPrecond(net=unet, input_dims=(int(ckpt["latent_dim"]), T, H_lat, W_lat)).to(device)

    SIGMA_MIN = 0.02
    SIGMA_MAX = 10.0
    schedule = ScheduleLogLinear(N=1000, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX)

    def preprocess_batch(batch, device_):
        x0_maps, cond, positions_gt = batch
        x0_maps = x0_maps.to(device_, non_blocking=True)
        cond = {k: v.to(device_, non_blocking=True) for k, v in cond.items()}
        positions_gt = positions_gt.to(device_, non_blocking=True)

        with torch.no_grad():
            mu, _ = vae.encoder(x0_maps)
            z_raw = mu.float()

        if USE_PER_CHANNEL_NORM:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)
            z = (z_raw - latent_mean_c_t.view(view)) / latent_std_c_t.view(view)
        else:
            z = (z_raw - latent_mean) / latent_std

        return z, cond, positions_gt

    accelerator = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=2)

    # Start without a physics loss. Get the generative path stable first.
    physics_fn = None
    loss_cfg = LossConfig(w_data=1.0, w_physics=0.0)
    physics_name = "none"

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", "dm_gravity_newton", run_id)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    writer.add_text(
        "hparams",
        (
            f"H={H}, W={W}, T={T}, B={B}, train_B={train_B}, "
            f"split=({len(idx_train)}/{len(idx_val)}/{len(idx_test)}), seed={SPLIT_SEED}, "
            f"batch_size={batch_size}, num_workers={num_workers}, "
            f"data_kind=newton_body_maps, physics_loss={physics_name}, "
            f"w_data={loss_cfg.w_data}, w_physics={loss_cfg.w_physics}, "
            f"epochs={epochs}, latent_norm={'per_channel' if USE_PER_CHANNEL_NORM else 'global'}"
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
    )

    try:
        for st in loop:
            writer.add_scalar("train/loss_total", float(st.loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_data", float(st.data_loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_physics", float(st.phys_loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_x0_aux", float(st.x0_aux.detach().cpu()), st.global_step)
    finally:
        writer.close()

    os.makedirs("checkpoints", exist_ok=True)
    ckpt_out = f"checkpoints/unet3d_latent_gravity_newton_phys={physics_name}_{run_id}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "data_kind": "newton_body_maps",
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
                "map_channels": 2,
                "vec_dim": 10,
            },
        },
        ckpt_out,
    )
    print("Saved:", ckpt_out)
    print(f"[Note] val_dl contains {len(val_ds)} validation samples.")


if __name__ == "__main__":
    main()