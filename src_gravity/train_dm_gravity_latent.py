from __future__ import annotations

import argparse
import copy
import os
from datetime import datetime

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from src.data.gravity_dataloader import (
    GravityLDMDataset,
    collate_fn_gravity,
    compute_or_load_global_phi_stats,
    load_or_generate_gravity_potential,
)
from src.diffusion.VAE import VAE3D
from src.diffusion.diffusion import ScheduleLogLinear
from src.diffusion.diffusion_interface import LossConfig
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.model_unet import Unet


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


def amp_ctx(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    from contextlib import nullcontext
    return nullcontext()


def move_cond_to_device(cond: dict, device: torch.device) -> dict:
    out = {}
    for k, v in cond.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def update_ema_(ema_model: nn.Module, src_model: nn.Module, decay: float) -> None:
    ema_params = dict(ema_model.named_parameters())
    src_params = dict(src_model.named_parameters())

    for name, src_p in src_params.items():
        ema_p = ema_params[name]
        ema_p.data.mul_(decay).add_(
            src_p.data.to(device=ema_p.device, dtype=ema_p.dtype),
            alpha=1.0 - decay,
        )

    ema_buffers = dict(ema_model.named_buffers())
    src_buffers = dict(src_model.named_buffers())
    for name, src_b in src_buffers.items():
        if name in ema_buffers:
            ema_buffers[name].data.copy_(
                src_b.data.to(device=ema_buffers[name].device, dtype=ema_buffers[name].dtype)
            )


def build_vae(vae_ckpt_path: str, device: torch.device) -> tuple[VAE3D, dict]:
    ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt.get("data_kind") == "single_mass_potential", (
        f"VAE checkpoint at {vae_ckpt_path} is not a single_mass_potential VAE"
    )

    vae = VAE3D(
        latent_dim=int(ckpt["latent_dim"]),
        in_ch=int(ckpt["in_ch"]),
        out_ch=int(ckpt["out_ch"]),
        base_ch=int(ckpt["base_ch"]),
        num_downsamples=int(ckpt["num_downsamples"]),
    ).to(device)
    vae.load_state_dict(ckpt["state_dict"], strict=True)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae, ckpt


@torch.no_grad()
def estimate_latent_stats(
    *,
    vae: VAE3D,
    dl: DataLoader,
    device: torch.device,
    n_batches: int = 200,
) -> dict:
    sum_c = None
    sumsq_c = None
    total_count = 0
    batches_used = 0
    latent_shape = None

    for bidx, batch in enumerate(dl):
        if bidx >= int(n_batches):
            break

        x0_maps = batch[0].to(device, non_blocking=True)
        mu, _ = vae.encoder(x0_maps)
        z_raw = mu.float()

        if latent_shape is None:
            latent_shape = tuple(z_raw.shape[1:])

        dims = (0, 2, 3, 4)
        count_this = int(z_raw.shape[0] * z_raw.shape[2] * z_raw.shape[3] * z_raw.shape[4])
        total_count += count_this
        batches_used += 1

        b_sum = z_raw.sum(dim=dims)
        b_sumsq = (z_raw * z_raw).sum(dim=dims)

        if sum_c is None:
            sum_c = b_sum
            sumsq_c = b_sumsq
        else:
            sum_c = sum_c + b_sum
            sumsq_c = sumsq_c + b_sumsq

    if batches_used == 0 or total_count == 0:
        raise RuntimeError("Could not estimate latent stats: no batches processed")

    mean_c = sum_c / float(total_count)
    var_c = (sumsq_c / float(total_count)) - mean_c.pow(2)
    var_c = torch.clamp(var_c, min=1e-12)
    std_c = torch.sqrt(var_c)

    mean_global = float(mean_c.mean().item())
    std_global = float(std_c.mean().item())

    print(
        f"[latent norm] batches_used={batches_used} latent_shape={latent_shape} "
        f"global_mean={mean_global:+.3e} global_std~={std_global:.6f} "
        f"per-ch std min={float(std_c.min().item()):.6f} "
        f"p50={float(torch.quantile(std_c, 0.5).item()):.6f} "
        f"max={float(std_c.max().item()):.6f}"
    )

    return {
        "mode": "per_channel",
        "batches_used": int(batches_used),
        "latent_shape": latent_shape,
        "mean_c": mean_c.detach().clone(),
        "std_c": std_c.detach().clone(),
    }


def normalize_latents(z_raw: torch.Tensor, mean_c: torch.Tensor, std_c: torch.Tensor) -> torch.Tensor:
    view = (1, -1) + (1,) * (z_raw.ndim - 2)
    return (z_raw - mean_c.view(view)) / std_c.view(view)


@torch.no_grad()
def encode_batch_to_latents(
    *,
    vae: VAE3D,
    x0_maps: torch.Tensor,
    latent_mean_c: torch.Tensor,
    latent_std_c: torch.Tensor,
) -> torch.Tensor:
    mu, _ = vae.encoder(x0_maps)
    z_raw = mu.float()
    z = normalize_latents(z_raw, latent_mean_c, latent_std_c)
    return z


def reduce_epoch_totals(totals: dict[str, float], n_samples: int) -> dict[str, float]:
    if n_samples <= 0:
        return {k: 0.0 for k in totals}
    return {k: float(v) / float(n_samples) for k, v in totals.items()}


@torch.no_grad()
def evaluate_latent_dm_epoch(
    *,
    val_loader,
    model,
    vae,
    schedule,
    device,
    latent_mean_c,
    latent_std_c,
    loss_cfg,
    x0_aux_weight: float,
    use_cond_maps: bool,
    eval_model_override=None,
):
    eval_model = eval_model_override if eval_model_override is not None else model
    eval_model.eval()

    totals = {
        "loss_total": 0.0,
        "loss_data": 0.0,
        "loss_x0_aux": 0.0,
    }
    n_samples = 0

    for batch in val_loader:
        x0_maps, cond, _positions_gt = batch
        x0_maps = x0_maps.to(device, non_blocking=True)
        cond = move_cond_to_device(cond, device)

        if not use_cond_maps:
            cond["maps"] = None

        z0 = encode_batch_to_latents(
            vae=vae,
            x0_maps=x0_maps,
            latent_mean_c=latent_mean_c,
            latent_std_c=latent_std_c,
        )

        sigma_vec = schedule.sample_batch(z0)
        eps = torch.randn_like(z0)

        sigma_b = sigma_vec
        while sigma_b.ndim < z0.ndim:
            sigma_b = sigma_b.unsqueeze(-1)

        zt = z0 + sigma_b * eps

        with amp_ctx(device):
            eps_hat = eval_model(zt, sigma_vec, cond=cond)

        data_loss = (eps_hat - eps).pow(2).flatten(1).mean(dim=1).mean()
        z0_hat = zt - sigma_b * eps_hat
        x0_aux = (z0_hat - z0).pow(2).flatten(1).mean(dim=1).mean()

        loss = float(loss_cfg.w_data) * data_loss + float(x0_aux_weight) * x0_aux

        bs = z0.shape[0]
        totals["loss_total"] += float(loss.detach().cpu()) * bs
        totals["loss_data"] += float(data_loss.detach().cpu()) * bs
        totals["loss_x0_aux"] += float(x0_aux.detach().cpu()) * bs
        n_samples += bs

    return reduce_epoch_totals(totals, n_samples)


def training_loop_latent_dm(
    loader,
    model,
    optimizer,
    vae,
    schedule,
    device: torch.device,
    latent_mean_c: torch.Tensor,
    latent_std_c: torch.Tensor,
    *,
    epochs: int = 100,
    loss_cfg=None,
    x0_aux_weight: float = 0.0,
    debug_shapes: bool = False,
    ema_model: nn.Module | None = None,
    ema_decay: float = 0.9995,
    use_cond_maps: bool = True,
):
    loss_cfg = loss_cfg or LossConfig()

    global_step = 0
    printed_debug_shapes = False
    optimizer.zero_grad(set_to_none=True)

    for epoch in range(int(epochs)):
        for batch in loader:
            x0_maps, cond, _positions_gt = batch
            x0_maps = x0_maps.to(device, non_blocking=True)
            cond = move_cond_to_device(cond, device)

            if not use_cond_maps:
                cond["maps"] = None

            model.train()

            with torch.no_grad():
                z0 = encode_batch_to_latents(
                    vae=vae,
                    x0_maps=x0_maps,
                    latent_mean_c=latent_mean_c,
                    latent_std_c=latent_std_c,
                )

            sigma_vec = schedule.sample_batch(z0)
            eps = torch.randn_like(z0)

            sigma_b = sigma_vec
            while sigma_b.ndim < z0.ndim:
                sigma_b = sigma_b.unsqueeze(-1)

            zt = z0 + sigma_b * eps

            with amp_ctx(device):
                eps_hat = model(zt, sigma_vec, cond=cond)
                data_loss = (eps_hat - eps).pow(2).flatten(1).mean(dim=1).mean()
                z0_hat = zt - sigma_b * eps_hat
                x0_aux = (z0_hat - z0).pow(2).flatten(1).mean(dim=1).mean()
                loss = float(loss_cfg.w_data) * data_loss + float(x0_aux_weight) * x0_aux

            if debug_shapes and not printed_debug_shapes:
                print(
                    f"[training_loop_latent_dm] z0={tuple(z0.shape)} "
                    f"sigma_vec={tuple(sigma_vec.shape)} "
                    f"zt={tuple(zt.shape)} eps_hat={tuple(eps_hat.shape)}"
                )
                printed_debug_shapes = True

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            if ema_model is not None:
                update_ema_(ema_model, model, decay=float(ema_decay))

            yield {
                "epoch": epoch,
                "loss": loss,
                "data_loss": data_loss,
                "x0_aux": x0_aux,
                "z0": z0,
                "zt": zt,
                "sigma": sigma_vec,
                "eps": eps,
                "cond": cond,
                "global_step": global_step,
            }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vae_ckpt", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--latent_stats_batches", type=int, default=200)
    ap.add_argument("--x0_aux_weight", type=float, default=0.25)
    ap.add_argument("--disable_cond_maps", action="store_true")
    ap.add_argument("--disable_ema", action="store_true")
    ap.add_argument("--ema_decay", type=float, default=0.9995)
    args = ap.parse_args()

    H = W = 128
    T = 32
    B = 4096
    train_B = 4096

    TRAIN_FRAC = 0.8
    VAL_FRAC = 0.1
    SPLIT_SEED = 42
    PHI_NORM_EPS = 1e-6

    epochs = int(args.epochs)
    batch_size = int(args.batch_size)
    num_workers = 0 if os.name == "nt" else 8
    learning_rate = float(args.lr)

    use_cond_maps = not bool(args.disable_cond_maps)
    use_ema = not bool(args.disable_ema)
    ema_decay = float(args.ema_decay)

    torch.manual_seed(0)
    np.random.seed(0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("Enabled TF32 for matmul/cudnn")
        except Exception:
            pass

    vae, _vae_ckpt = build_vae(args.vae_ckpt, device=device)
    print(f"[vae] loaded: {args.vae_ckpt}")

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

    norm_stats_path = os.path.join(
        "data",
        "gravity_newton",
        "norm_stats",
        f"single_mass_phi_global_fixed_{H}x{W}_T{T}_B{train_B}_seed{SPLIT_SEED}.npz",
    )
    phi_norm = compute_or_load_global_phi_stats(
        raw_maps=raw_maps,
        train_indices=idx_train.tolist(),
        save_path=norm_stats_path,
        eps=PHI_NORM_EPS,
    )
    phi_mu = float(phi_norm["mu"])
    phi_std = float(phi_norm["std"])
    print(f"[phi norm] mode=global_fixed mu={phi_mu:+.6e} std={phi_std:.6e}")

    base_ds = GravityLDMDataset(
        raw_maps=raw_maps,
        raw_positions=raw_positions,
        params_list=params_list,
        T=T,
        H=H,
        W=W,
        normalize_mode="global_fixed",
        phi_norm_eps=PHI_NORM_EPS,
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
    cond_map_channels = int(condb["maps"].shape[1]) if (use_cond_maps and condb.get("maps") is not None) else 0
    cond_vec_dim = int(condb["vec"].shape[1]) if (condb.get("vec") is not None) else 0

    print("[sanity] x0:", tuple(xb.shape))
    print("[sanity] cond maps:", tuple(condb["maps"].shape) if condb["maps"] is not None else None)
    print("[sanity] cond vec:", tuple(condb["vec"].shape))
    print("[sanity] positions:", tuple(posb.shape))
    print(
        f"[config] use_cond_maps={use_cond_maps} cond_map_channels={cond_map_channels} "
        f"cond_vec_dim={cond_vec_dim} use_ema={use_ema} ema_decay={ema_decay} "
        f"x0_aux_weight={args.x0_aux_weight}"
    )

    latent_stats = estimate_latent_stats(
        vae=vae,
        dl=train_dl,
        device=device,
        n_batches=int(args.latent_stats_batches),
    )
    latent_mean_c = latent_stats["mean_c"].to(device)
    latent_std_c = latent_stats["std_c"].to(device).clamp_min(1e-6)

    with torch.no_grad():
        mu0, _ = vae.encoder(xb[:1].to(device))
    latent_dim = int(mu0.shape[1])
    H_lat = int(mu0.shape[3])
    W_lat = int(mu0.shape[4])
    print(f"[latent] latent_dim={latent_dim} H_lat={H_lat} W_lat={W_lat}")

    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)

    unet = Unet(
        in_dim=H_lat,
        in_ch=latent_dim,
        out_ch=latent_dim,
        seq_len=T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=2,
        dropout=0.1,
        cond_map_channels=cond_map_channels,
        cond_vec_dim=cond_vec_dim,
        ctx_dim=128,
    ).to(device)

    model = EDMPrecond(
        net=unet,
        input_dims=(latent_dim, T, H_lat, W_lat),
    ).to(device)

    ema_model = None
    if use_ema:
        ema_model = copy.deepcopy(model).to(device)
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    SIGMA_MIN = 0.02
    SIGMA_MAX = 10.0
    schedule = ScheduleLogLinear(N=1000, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX)
    loss_cfg = LossConfig(w_data=1.0, w_physics=0.0)

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", "dm_gravity_single_mass_potential_latent", run_id)
    ckpt_dir = os.path.join("checkpoints", "dm_gravity_single_mass_potential_latent", run_id)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    writer = SummaryWriter(log_dir=log_dir)
    writer.add_text(
        "hparams",
        (
            f"vae_ckpt={args.vae_ckpt}, H={H}, W={W}, T={T}, B={B}, train_B={train_B}, "
            f"split=({len(idx_train)}/{len(idx_val)}/{len(idx_test)}), seed={SPLIT_SEED}, "
            f"batch_size={batch_size}, num_workers={num_workers}, epochs={epochs}, lr={learning_rate}, "
            f"phi_norm_mode=global_fixed, phi_mu={phi_mu}, phi_std={phi_std}, "
            f"latent_norm_mode=per_channel, latent_stats_batches={args.latent_stats_batches}, "
            f"latent_dim={latent_dim}, H_lat={H_lat}, W_lat={W_lat}, "
            f"use_cond_maps={use_cond_maps}, cond_map_channels={cond_map_channels}, cond_vec_dim={cond_vec_dim}, "
            f"x0_aux_weight={args.x0_aux_weight}, use_ema={use_ema}, ema_decay={ema_decay}"
        ),
    )

    loop = training_loop_latent_dm(
        loader=train_dl,
        model=model,
        optimizer=optimizer,
        vae=vae,
        schedule=schedule,
        device=device,
        latent_mean_c=latent_mean_c,
        latent_std_c=latent_std_c,
        epochs=epochs,
        loss_cfg=loss_cfg,
        x0_aux_weight=float(args.x0_aux_weight),
        ema_model=ema_model,
        ema_decay=ema_decay,
        use_cond_maps=use_cond_maps,
    )

    current_epoch = None
    epoch_totals = {
        "loss_total": 0.0,
        "loss_data": 0.0,
        "loss_x0_aux": 0.0,
    }
    epoch_n = 0

    def reset_epoch_accum():
        return {
            "loss_total": 0.0,
            "loss_data": 0.0,
            "loss_x0_aux": 0.0,
        }, 0

    def finalize_epoch(epoch_idx: int, totals: dict, n_samples: int):
        if n_samples == 0:
            return

        train_metrics = reduce_epoch_totals(totals, n_samples)
        eval_model = ema_model if ema_model is not None else model

        val_metrics = evaluate_latent_dm_epoch(
            val_loader=val_dl,
            model=model,
            vae=vae,
            schedule=schedule,
            device=device,
            latent_mean_c=latent_mean_c,
            latent_std_c=latent_std_c,
            loss_cfg=loss_cfg,
            x0_aux_weight=float(args.x0_aux_weight),
            use_cond_maps=use_cond_maps,
            eval_model_override=eval_model,
        )

        epoch_num = epoch_idx + 1

        for key, value in train_metrics.items():
            writer.add_scalar(f"train_epoch/{key}", value, epoch_num)
        for key, value in val_metrics.items():
            writer.add_scalar(f"val_epoch/{key}", value, epoch_num)

        print(
            f"[epoch {epoch_num:03d}] "
            f"train_total={train_metrics['loss_total']:.6f} "
            f"train_data={train_metrics['loss_data']:.6f} "
            f"train_x0_aux={train_metrics['loss_x0_aux']:.6f} | "
            f"val_total={val_metrics['loss_total']:.6f} "
            f"val_data={val_metrics['loss_data']:.6f} "
            f"val_x0_aux={val_metrics['loss_x0_aux']:.6f}"
        )

    try:
        for st in loop:
            if current_epoch is None:
                current_epoch = st["epoch"]

            if st["epoch"] != current_epoch:
                finalize_epoch(current_epoch, epoch_totals, epoch_n)
                epoch_totals, epoch_n = reset_epoch_accum()
                current_epoch = st["epoch"]

            bs = int(st["z0"].shape[0])
            epoch_totals["loss_total"] += float(st["loss"].detach().cpu()) * bs
            epoch_totals["loss_data"] += float(st["data_loss"].detach().cpu()) * bs
            epoch_totals["loss_x0_aux"] += float(st["x0_aux"].detach().cpu()) * bs
            epoch_n += bs

            writer.add_scalar("train/loss_total", float(st["loss"].detach().cpu()), st["global_step"])
            writer.add_scalar("train/loss_data", float(st["data_loss"].detach().cpu()), st["global_step"])
            writer.add_scalar("train/loss_x0_aux", float(st["x0_aux"].detach().cpu()), st["global_step"])

        if current_epoch is not None:
            finalize_epoch(current_epoch, epoch_totals, epoch_n)

    finally:
        writer.close()

    ckpt_out = os.path.join(ckpt_dir, "dm_last.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "ema_state_dict": (ema_model.state_dict() if ema_model is not None else None),
            "ema_decay": float(ema_decay),
            "data_kind": "single_mass_potential",
            "representation": "latent",
            "vae_ckpt": args.vae_ckpt,
            "edm": {"input_dims": tuple(model.input_dims)},
            "model_cfg": {
                "in_dim": int(H_lat),
                "in_ch": int(latent_dim),
                "out_ch": int(latent_dim),
                "seq_len": int(T),
                "temb_ch": int(temb_ch),
                "channels": [64, 128, 128, 128],
                "attn_resolutions": [16, 8],
                "num_res_blocks": 2,
                "dropout": 0.1,
                "cond_map_channels": int(cond_map_channels),
                "cond_vec_dim": int(cond_vec_dim),
                "ctx_dim": 128,
            },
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
            "cond": {
                "map_channels": int(cond_map_channels),
                "vec_dim": int(cond_vec_dim),
            },
            "phi_norm": {
                "mode": "global_fixed",
                "mu": float(phi_mu),
                "std": float(phi_std),
            },
            "latent_norm": {
                "mode": "per_channel",
                "batches_used": int(latent_stats["batches_used"]),
                "latent_shape": tuple(latent_stats["latent_shape"]),
                "per_channel": {
                    "mean_c": latent_mean_c.detach().cpu().numpy().astype(np.float32),
                    "std_c": latent_std_c.detach().cpu().numpy().astype(np.float32),
                },
            },
            "loss_weights": {
                "w_data": float(loss_cfg.w_data),
                "x0_aux_weight": float(args.x0_aux_weight),
            },
        },
        ckpt_out,
    )
    print("Saved:", ckpt_out)
    print(f"[Note] val_dl contains {len(val_ds)} validation samples.")


if __name__ == "__main__":
    main()