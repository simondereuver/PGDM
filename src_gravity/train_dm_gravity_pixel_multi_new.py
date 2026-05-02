from __future__ import annotations

import copy
import os
from datetime import datetime

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from src.corrector.trajectory_corrector import softargmin_positions_from_phi
from src.data.gravity_dataloader import (
    GravityLDMDataset,
    collate_fn_gravity,
    load_or_generate_gravity_potential,
)
from src.diffusion.diffusion import ScheduleLogLinear, edm_heun_sampler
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


def compute_global_phi_stats(
    raw_maps: np.ndarray,
    *,
    indices: np.ndarray,
    eps: float = 1e-6,
) -> tuple[float, float]:
    tot_sum = 0.0
    tot_sumsq = 0.0
    tot_n = 0

    for idx in indices.tolist():
        x = np.asarray(raw_maps[int(idx)], dtype=np.float64)
        tot_sum += float(x.sum())
        tot_sumsq += float((x * x).sum())
        tot_n += int(x.size)

    if tot_n == 0:
        raise RuntimeError("No elements found while computing global phi stats")

    mu = tot_sum / float(tot_n)
    var = max(tot_sumsq / float(tot_n) - mu * mu, float(eps) ** 2)
    std = float(np.sqrt(var))
    return float(mu), float(std)


def compute_or_load_global_phi_stats(
    *,
    raw_maps: np.ndarray,
    train_indices: np.ndarray,
    save_path: str | None = None,
    eps: float = 1e-6,
) -> dict:
    if save_path is not None and os.path.exists(save_path):
        z = np.load(save_path)
        return {
            "mode": str(z["mode"].item() if hasattr(z["mode"], "item") else z["mode"]),
            "mu": float(z["mu"]),
            "std": float(z["std"]),
        }

    mu, std = compute_global_phi_stats(raw_maps, indices=train_indices, eps=eps)
    out = {
        "mode": "global_fixed",
        "mu": float(mu),
        "std": float(std),
    }

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez(
            save_path,
            mode=np.array(out["mode"]),
            mu=np.array(out["mu"], dtype=np.float64),
            std=np.array(out["std"], dtype=np.float64),
        )
    return out


def move_cond_to_device(cond: dict, device: torch.device) -> dict:
    out = {}
    for k, v in cond.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def generate_train_sample(batch, schedule):
    if isinstance(batch, (tuple, list)) and len(batch) == 3:
        x0, cond, aux = batch
        sigma = schedule.sample_batch(x0)
        eps = torch.randn_like(x0)
        return x0, sigma, eps, cond, aux
    if isinstance(batch, (tuple, list)) and len(batch) == 2:
        x0, cond = batch
        sigma = schedule.sample_batch(x0)
        eps = torch.randn_like(x0)
        return x0, sigma, eps, cond
    x0, cond = batch, None
    sigma = schedule.sample_batch(x0)
    eps = torch.randn_like(x0)
    return x0, sigma, eps, cond


def temporal_consistency_loss(
    x0_hat: torch.Tensor,
    x0: torch.Tensor,
    *,
    second_diff_ratio: float = 0.25,
) -> torch.Tensor:
    if x0_hat.shape != x0.shape:
        raise ValueError(f"x0_hat shape {tuple(x0_hat.shape)} != x0 shape {tuple(x0.shape)}")
    if x0_hat.ndim != 5:
        raise ValueError(f"Expected 5D tensors (B,C,T,H,W), got {tuple(x0_hat.shape)}")

    T = x0_hat.shape[2]
    loss = x0_hat.new_zeros(())

    if T >= 2:
        d1_hat = x0_hat[:, :, 1:] - x0_hat[:, :, :-1]
        d1_gt = x0[:, :, 1:] - x0[:, :, :-1]
        loss = loss + (d1_hat - d1_gt).pow(2).flatten(1).mean(dim=1).mean()

    if T >= 3 and float(second_diff_ratio) > 0.0:
        d2_hat = x0_hat[:, :, 2:] - 2.0 * x0_hat[:, :, 1:-1] + x0_hat[:, :, :-2]
        d2_gt = x0[:, :, 2:] - 2.0 * x0[:, :, 1:-1] + x0[:, :, :-2]
        loss = loss + float(second_diff_ratio) * (d2_hat - d2_gt).pow(2).flatten(1).mean(dim=1).mean()

    return loss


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


@torch.no_grad()
def update_ema_(ema_model: nn.Module, src_model: nn.Module, decay: float) -> None:
    ema_params = dict(ema_model.named_parameters())
    src_params = dict(src_model.named_parameters())

    for name, src_p in src_params.items():
        ema_p = ema_params[name]
        ema_p.data.mul_(decay).add_(src_p.data.to(device=ema_p.device, dtype=ema_p.dtype), alpha=1.0 - decay)

    ema_buffers = dict(ema_model.named_buffers())
    src_buffers = dict(src_model.named_buffers())
    for name, src_b in src_buffers.items():
        if name in ema_buffers:
            ema_buffers[name].data.copy_(src_b.data.to(device=ema_buffers[name].device, dtype=ema_buffers[name].dtype))


def reduce_epoch_totals(
    *,
    totals: dict[str, float],
    n_samples: int,
    accelerator: Accelerator,
) -> tuple[dict[str, float], int]:
    packed = torch.tensor(
        [
            float(totals["loss_total"]),
            float(totals["loss_data"]),
            float(totals["loss_physics"]),
            float(totals["loss_x0_aux"]),
            float(totals["loss_temporal"]),
            float(totals["loss_position"]),
            float(totals["pos_err_pix"]),
            float(n_samples),
        ],
        device=accelerator.device,
        dtype=torch.float64,
    )
    packed = accelerator.reduce(packed, reduction="sum")

    global_totals = {
        "loss_total": float(packed[0].item()),
        "loss_data": float(packed[1].item()),
        "loss_physics": float(packed[2].item()),
        "loss_x0_aux": float(packed[3].item()),
        "loss_temporal": float(packed[4].item()),
        "loss_position": float(packed[5].item()),
        "pos_err_pix": float(packed[6].item()),
    }
    global_n = int(round(float(packed[7].item())))
    return global_totals, global_n


@torch.no_grad()
def evaluate_pixel_dm_epoch(
    *,
    val_loader,
    model,
    schedule,
    preprocess_batch,
    accelerator,
    loss_cfg,
    x0_aux_weight: float,
    temporal_consistency_weight: float,
    temporal_second_diff_ratio: float,
    position_loss_weight: float,
    softargmin_beta: float,
    dx: float,
    eval_model_override=None,
):
    eval_model = eval_model_override if eval_model_override is not None else (
        accelerator.unwrap_model(model) if hasattr(accelerator, "unwrap_model") else model
    )
    eval_model.eval()

    totals = {
        "loss_total": 0.0,
        "loss_data": 0.0,
        "loss_physics": 0.0,
        "loss_x0_aux": 0.0,
        "loss_temporal": 0.0,
        "loss_position": 0.0,
        "pos_err_pix": 0.0,
    }
    n_samples = 0

    for batch in val_loader:
        if preprocess_batch is not None:
            batch = preprocess_batch(batch, accelerator.device)

        x0, sigma_vec, eps, cond, positions_gt = generate_train_sample(batch, schedule)

        sigma_b = sigma_vec
        while sigma_b.ndim < x0.ndim:
            sigma_b = sigma_b.unsqueeze(-1)

        xt = x0 + sigma_b * eps

        with accelerator.autocast():
            eps_hat = eval_model(xt, sigma_vec, cond=cond)

        data_loss = (eps_hat - eps).pow(2).flatten(1).mean(dim=1).mean()
        x0_hat = xt - sigma_b * eps_hat
        x0_aux = (x0_hat - x0).pow(2).flatten(1).mean(dim=1).mean()
        temp_loss = temporal_consistency_loss(
            x0_hat,
            x0,
            second_diff_ratio=float(temporal_second_diff_ratio),
        )

        pos_err_pix_ps, _ = position_error_pix_per_sample(
            x0_hat,
            positions_gt,
            dx=float(dx),
            softargmin_beta=float(softargmin_beta),
        )
        pos_loss = pos_err_pix_ps.mean()

        phys_loss = x0.new_zeros(())

        loss = (
            float(loss_cfg.w_data) * data_loss
            + float(x0_aux_weight) * x0_aux
            + float(temporal_consistency_weight) * temp_loss
            + float(position_loss_weight) * pos_loss
        )

        bs = x0.shape[0]
        totals["loss_total"] += float(loss.detach().cpu()) * bs
        totals["loss_data"] += float(data_loss.detach().cpu()) * bs
        totals["loss_physics"] += float(phys_loss.detach().cpu()) * bs
        totals["loss_x0_aux"] += float(x0_aux.detach().cpu()) * bs
        totals["loss_temporal"] += float(temp_loss.detach().cpu()) * bs
        totals["loss_position"] += float(pos_loss.detach().cpu()) * bs
        totals["pos_err_pix"] += float(pos_loss.detach().cpu()) * bs
        n_samples += bs

    global_totals, global_n = reduce_epoch_totals(
        totals=totals,
        n_samples=n_samples,
        accelerator=accelerator,
    )

    if global_n == 0:
        return {k: 0.0 for k in totals}

    return {k: v / global_n for k, v in global_totals.items()}


@torch.no_grad()
def evaluate_sampled_pixel_dm_epoch(
    *,
    val_loader,
    model,
    schedule,
    preprocess_batch,
    accelerator,
    x0_aux_weight: float,
    temporal_consistency_weight: float,
    temporal_second_diff_ratio: float,
    position_loss_weight: float,
    softargmin_beta: float,
    dx: float,
    sample_steps: int = 32,
    sample_batches: int = 8,
    use_karras_sigmas: bool = True,
    eval_model_override=None,
):
    sample_model = eval_model_override if eval_model_override is not None else (
        accelerator.unwrap_model(model) if hasattr(accelerator, "unwrap_model") else model
    )
    sample_model.eval()

    if use_karras_sigmas and hasattr(schedule, "sample_sigmas_karras"):
        sigmas = schedule.sample_sigmas_karras(int(sample_steps)).to(accelerator.device)
    else:
        sigmas = schedule.sample_sigmas(int(sample_steps)).to(accelerator.device)

    totals = {
        "sample_total": 0.0,
        "sample_x0_aux": 0.0,
        "sample_temporal": 0.0,
        "sample_position": 0.0,
        "sample_pos_err_pix": 0.0,
    }
    n_samples = 0
    n_batches = 0

    for batch in val_loader:
        if sample_batches is not None and n_batches >= int(sample_batches):
            break
        n_batches += 1

        if preprocess_batch is not None:
            batch = preprocess_batch(batch, accelerator.device)

        x0, cond, positions_gt = batch
        bs = x0.shape[0]

        x_init = torch.randn_like(x0) * sigmas[0]

        with accelerator.autocast():
            x0_hat = edm_heun_sampler(
                model=sample_model,
                sigmas=sigmas,
                xt=x_init,
                cond=cond,
                s_churn=0.0,
            )

        x0_aux = (x0_hat - x0).pow(2).flatten(1).mean(dim=1).mean()

        temp_loss = temporal_consistency_loss(
            x0_hat,
            x0,
            second_diff_ratio=float(temporal_second_diff_ratio),
        )

        pos_err_pix_ps, _ = position_error_pix_per_sample(
            x0_hat,
            positions_gt,
            dx=float(dx),
            softargmin_beta=float(softargmin_beta),
        )
        pos_loss = pos_err_pix_ps.mean()

        sample_total = (
            float(x0_aux_weight) * x0_aux
            + float(temporal_consistency_weight) * temp_loss
            + float(position_loss_weight) * pos_loss
        )

        totals["sample_total"] += float(sample_total.detach().cpu()) * bs
        totals["sample_x0_aux"] += float(x0_aux.detach().cpu()) * bs
        totals["sample_temporal"] += float(temp_loss.detach().cpu()) * bs
        totals["sample_position"] += float(pos_loss.detach().cpu()) * bs
        totals["sample_pos_err_pix"] += float(pos_loss.detach().cpu()) * bs
        n_samples += bs

    packed = torch.tensor(
        [
            float(totals["sample_total"]),
            float(totals["sample_x0_aux"]),
            float(totals["sample_temporal"]),
            float(totals["sample_position"]),
            float(totals["sample_pos_err_pix"]),
            float(n_samples),
        ],
        device=accelerator.device,
        dtype=torch.float64,
    )
    packed = accelerator.reduce(packed, reduction="sum")

    global_totals = {
        "sample_total": float(packed[0].item()),
        "sample_x0_aux": float(packed[1].item()),
        "sample_temporal": float(packed[2].item()),
        "sample_position": float(packed[3].item()),
        "sample_pos_err_pix": float(packed[4].item()),
    }
    global_n = int(round(float(packed[5].item())))

    if global_n == 0:
        return {k: 0.0 for k in totals}

    return {k: v / global_n for k, v in global_totals.items()}


def training_loop_pixel_dm(
    loader,
    model,
    optimizer,
    schedule,
    accelerator: Accelerator,
    *,
    epochs: int = 100,
    preprocess_batch=None,
    loss_cfg=None,
    x0_aux_weight: float = 0.0,
    temporal_consistency_weight: float = 0.0,
    temporal_second_diff_ratio: float = 0.25,
    position_loss_weight: float = 0.0,
    softargmin_beta: float = 12.0,
    dx: float = 1.0,
    debug_shapes: bool = False,
    ema_model: nn.Module | None = None,
    ema_decay: float = 0.9995,
):
    loss_cfg = loss_cfg or LossConfig()

    global_step = 0
    printed_debug_shapes = False

    optimizer.zero_grad(set_to_none=True)

    for epoch in range(int(epochs)):
        for batch in loader:
            if preprocess_batch is not None:
                batch = preprocess_batch(batch, accelerator.device)

            model.train()

            with accelerator.accumulate(model):
                x0, sigma_vec, eps, cond, positions_gt = generate_train_sample(batch, schedule)

                sigma_b = sigma_vec
                while sigma_b.ndim < x0.ndim:
                    sigma_b = sigma_b.unsqueeze(-1)

                xt = x0 + sigma_b * eps

                with accelerator.autocast():
                    eps_hat = model(xt, sigma_vec, cond=cond)

                assert eps_hat.shape == eps.shape, f"eps_hat {eps_hat.shape} != eps {eps.shape}"

                if debug_shapes and not printed_debug_shapes:
                    accelerator.print(
                        f"[training_loop_pixel_dm] x0={tuple(x0.shape)} "
                        f"sigma_vec={tuple(sigma_vec.shape)} "
                        f"xt={tuple(xt.shape)} eps_hat={tuple(eps_hat.shape)}"
                    )
                    printed_debug_shapes = True

                data_loss = (eps_hat - eps).pow(2).flatten(1).mean(dim=1).mean()

                x0_hat = xt - sigma_b * eps_hat
                x0_aux = (x0_hat - x0).pow(2).flatten(1).mean(dim=1).mean()
                temp_loss = temporal_consistency_loss(
                    x0_hat,
                    x0,
                    second_diff_ratio=float(temporal_second_diff_ratio),
                )

                pos_err_pix_ps, _ = position_error_pix_per_sample(
                    x0_hat,
                    positions_gt,
                    dx=float(dx),
                    softargmin_beta=float(softargmin_beta),
                )
                pos_loss = pos_err_pix_ps.mean()

                loss = (
                    float(loss_cfg.w_data) * data_loss
                    + float(x0_aux_weight) * x0_aux
                    + float(temporal_consistency_weight) * temp_loss
                    + float(position_loss_weight) * pos_loss
                )

                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                global_step += 1
                if ema_model is not None:
                    src_model = accelerator.unwrap_model(model)
                    update_ema_(ema_model, src_model, decay=float(ema_decay))

            yield {
                "epoch": epoch,
                "loss": loss,
                "data_loss": data_loss,
                "phys_loss": x0.new_zeros(()),
                "x0_aux": x0_aux,
                "temporal_loss": temp_loss,
                "position_loss": pos_loss,
                "pos_err_pix": pos_loss.detach(),
                "x0": x0,
                "xt": xt,
                "sigma": sigma_vec,
                "eps": eps,
                "cond": cond,
                "positions_gt": positions_gt,
                "global_step": global_step,
            }


def main():
    H = W = 128
    T = 32
    B = 4096
    train_B = 4096

    TRAIN_FRAC = 0.8
    VAL_FRAC = 0.1
    SPLIT_SEED = 42
    PHI_NORM_EPS = 1e-6

    epochs = 150
    batch_size = 4
    num_workers = 0 if os.name == "nt" else 8
    learning_rate = 1e-4

    #COND_FRAME_IDXS = (0,)
    USE_COND_MAPS = True

    x0_aux_weight = 0.25
    temporal_consistency_weight = 0.1
    temporal_second_diff_ratio = 0.25
    position_loss_weight = 0.10
    softargmin_beta = 12.0

    VAL_SAMPLE_EVERY = 5
    VAL_SAMPLE_STEPS = 32
    VAL_SAMPLE_BATCHES = 8
    VAL_SAMPLE_USE_KARRAS = True

    USE_EMA = True
    EMA_DECAY = 0.9995

    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=(not USE_COND_MAPS))
    accelerator = Accelerator(
        mixed_precision="fp16",
        gradient_accumulation_steps=4,
        kwargs_handlers=[ddp_kwargs],
    )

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
    accelerator.print(f"[Split] train={len(idx_train)} val={len(idx_val)} test={len(idx_test)}")

    norm_stats_path = os.path.join(
        "data",
        "gravity_newton",
        "norm_stats",
        f"single_mass_phi_global_fixed_{H}x{W}_T{T}_B{train_B}_seed{SPLIT_SEED}.npz",
    )
    phi_norm = compute_or_load_global_phi_stats(
        raw_maps=raw_maps,
        train_indices=idx_train,
        save_path=norm_stats_path,
        eps=PHI_NORM_EPS,
    )
    phi_mu = float(phi_norm["mu"])
    phi_std = float(phi_norm["std"])
    accelerator.print(f"[phi norm] mode=global_fixed mu={phi_mu:+.6e} std={phi_std:.6e}")

    device = accelerator.device
    accelerator.print("Using device:", device)
    accelerator.print("num gpu available:", torch.cuda.device_count())

    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            accelerator.print("Enabled TF32 for matmul/cudnn")
        except Exception:
            pass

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
        #cond_frame_idxs=(COND_FRAME_IDXS if USE_COND_MAPS else ()),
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

    dx = float(params_list[0].get("dx", 1.0))

    xb, condb, posb = next(iter(train_dl))
    cond_map_channels = int(condb["maps"].shape[1]) if (USE_COND_MAPS and condb.get("maps") is not None) else 0
    cond_vec_dim = int(condb["vec"].shape[1]) if (condb.get("vec") is not None) else 0

    if accelerator.is_main_process:
        print("[sanity] x0:", tuple(xb.shape))
        print("[sanity] cond maps:", tuple(condb["maps"].shape) if condb["maps"] is not None else None)
        print("[sanity] cond vec:", tuple(condb["vec"].shape))
        print("[sanity] positions:", tuple(posb.shape))
        print(
            f"[config] USE_COND_MAPS={USE_COND_MAPS} "
            #f"COND_FRAME_IDXS={COND_FRAME_IDXS} "
            f"cond_map_channels={cond_map_channels} "
            f"cond_vec_dim={cond_vec_dim} "
            f"USE_EMA={USE_EMA} EMA_DECAY={EMA_DECAY} "
            f"x0_aux_weight={x0_aux_weight} "
            f"temporal_consistency_weight={temporal_consistency_weight} "
            f"temporal_second_diff_ratio={temporal_second_diff_ratio} "
            f"position_loss_weight={position_loss_weight} "
            f"VAL_SAMPLE_EVERY={VAL_SAMPLE_EVERY} "
            f"VAL_SAMPLE_STEPS={VAL_SAMPLE_STEPS} "
            f"VAL_SAMPLE_BATCHES={VAL_SAMPLE_BATCHES}"
        )

    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)

    unet = Unet(
        in_dim=H,
        in_ch=1,
        out_ch=1,
        seq_len=T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=[32, 64, 96, 128],
        attn_resolutions=[32, 16],
        num_res_blocks=1,
        dropout=0.0,
        cond_map_channels=cond_map_channels,
        cond_vec_dim=cond_vec_dim,
        ctx_dim=128,
    ).to(device)

    model = EDMPrecond(
        net=unet,
        input_dims=(1, T, H, W),
    ).to(device)

    ema_model = None
    if USE_EMA:
        ema_model = copy.deepcopy(model).to(device)
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model, optimizer, train_dl, val_dl = accelerator.prepare(model, optimizer, train_dl, val_dl)

    SIGMA_MIN = 0.02
    SIGMA_MAX = 10.0
    schedule = ScheduleLogLinear(N=1000, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX)

    def preprocess_batch(batch, device_):
        x0_maps, cond, positions_gt = batch
        x0_maps = x0_maps.to(device_, non_blocking=True)
        cond = move_cond_to_device(cond, device_)
        positions_gt = positions_gt.to(device_, non_blocking=True)

        if not USE_COND_MAPS:
            cond["maps"] = None

        return x0_maps, cond, positions_gt

    loss_cfg = LossConfig(w_data=1.0, w_physics=0.0)
    physics_name = "none"

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = os.path.join("runs", "dm_gravity_single_mass_potential_pixel", run_id)
    if accelerator.is_main_process:
        os.makedirs(log_dir, exist_ok=True)
    accelerator.wait_for_everyone()

    writer = SummaryWriter(log_dir=log_dir) if accelerator.is_main_process else None

    if writer is not None:
        writer.add_text(
            "hparams",
            (
                f"H={H}, W={W}, T={T}, B={B}, train_B={train_B}, "
                f"split=({len(idx_train)}/{len(idx_val)}/{len(idx_test)}), seed={SPLIT_SEED}, "
                f"batch_size={batch_size}, num_workers={num_workers}, "
                f"epochs={epochs}, lr={learning_rate}, "
                f"phi_norm_mode=global_fixed, phi_mu={phi_mu}, phi_std={phi_std}, "
                #f"use_cond_maps={USE_COND_MAPS}, cond_frame_idxs={COND_FRAME_IDXS}, cond_map_channels={cond_map_channels}, cond_vec_dim={cond_vec_dim}, "
                f"x0_aux_weight={x0_aux_weight}, "
                f"temporal_consistency_weight={temporal_consistency_weight}, "
                f"temporal_second_diff_ratio={temporal_second_diff_ratio}, "
                f"position_loss_weight={position_loss_weight}, "
                f"val_sample_every={VAL_SAMPLE_EVERY}, "
                f"val_sample_steps={VAL_SAMPLE_STEPS}, "
                f"val_sample_batches={VAL_SAMPLE_BATCHES}, "
                f"val_sample_use_karras={VAL_SAMPLE_USE_KARRAS}, "
                f"use_ema={USE_EMA}, ema_decay={EMA_DECAY}"
            ),
        )

    loop = training_loop_pixel_dm(
        loader=train_dl,
        model=model,
        optimizer=optimizer,
        schedule=schedule,
        epochs=epochs,
        preprocess_batch=preprocess_batch,
        accelerator=accelerator,
        loss_cfg=loss_cfg,
        x0_aux_weight=x0_aux_weight,
        temporal_consistency_weight=temporal_consistency_weight,
        temporal_second_diff_ratio=temporal_second_diff_ratio,
        position_loss_weight=position_loss_weight,
        softargmin_beta=softargmin_beta,
        dx=dx,
        ema_model=ema_model,
        ema_decay=EMA_DECAY,
    )

    current_epoch = None
    epoch_totals = {
        "loss_total": 0.0,
        "loss_data": 0.0,
        "loss_physics": 0.0,
        "loss_x0_aux": 0.0,
        "loss_temporal": 0.0,
        "loss_position": 0.0,
        "pos_err_pix": 0.0,
    }
    epoch_n = 0

    def reset_epoch_accum():
        return {
            "loss_total": 0.0,
            "loss_data": 0.0,
            "loss_physics": 0.0,
            "loss_x0_aux": 0.0,
            "loss_temporal": 0.0,
            "loss_position": 0.0,
            "pos_err_pix": 0.0,
        }, 0

    def finalize_epoch(epoch_idx: int, totals: dict, n_samples: int):
        if n_samples == 0:
            return

        global_train_totals, global_train_n = reduce_epoch_totals(
            totals=totals,
            n_samples=n_samples,
            accelerator=accelerator,
        )
        if global_train_n == 0:
            return

        train_metrics = {k: v / global_train_n for k, v in global_train_totals.items()}

        eval_model = ema_model if ema_model is not None else None

        val_metrics = evaluate_pixel_dm_epoch(
            val_loader=val_dl,
            model=model,
            schedule=schedule,
            preprocess_batch=preprocess_batch,
            accelerator=accelerator,
            loss_cfg=loss_cfg,
            x0_aux_weight=x0_aux_weight,
            temporal_consistency_weight=temporal_consistency_weight,
            temporal_second_diff_ratio=temporal_second_diff_ratio,
            position_loss_weight=position_loss_weight,
            softargmin_beta=softargmin_beta,
            dx=dx,
            eval_model_override=eval_model,
        )

        epoch_num = epoch_idx + 1

        do_sample_eval = (
            epoch_num == 1
            or epoch_num % int(VAL_SAMPLE_EVERY) == 0
            or epoch_num == int(epochs)
        )

        sample_metrics = None
        if do_sample_eval:
            sample_metrics = evaluate_sampled_pixel_dm_epoch(
                val_loader=val_dl,
                model=model,
                schedule=schedule,
                preprocess_batch=preprocess_batch,
                accelerator=accelerator,
                x0_aux_weight=x0_aux_weight,
                temporal_consistency_weight=temporal_consistency_weight,
                temporal_second_diff_ratio=temporal_second_diff_ratio,
                position_loss_weight=position_loss_weight,
                softargmin_beta=softargmin_beta,
                dx=dx,
                sample_steps=VAL_SAMPLE_STEPS,
                sample_batches=VAL_SAMPLE_BATCHES,
                use_karras_sigmas=VAL_SAMPLE_USE_KARRAS,
                eval_model_override=eval_model,
            )

        if writer is not None:
            writer.add_scalar("train_epoch/loss_total", train_metrics["loss_total"], epoch_num)
            writer.add_scalar("train_epoch/loss_data", train_metrics["loss_data"], epoch_num)
            writer.add_scalar("train_epoch/loss_physics", train_metrics["loss_physics"], epoch_num)
            writer.add_scalar("train_epoch/loss_x0_aux", train_metrics["loss_x0_aux"], epoch_num)
            writer.add_scalar("train_epoch/loss_temporal", train_metrics["loss_temporal"], epoch_num)
            writer.add_scalar("train_epoch/loss_position", train_metrics["loss_position"], epoch_num)
            writer.add_scalar("train_epoch/pos_err_pix", train_metrics["pos_err_pix"], epoch_num)

            writer.add_scalar("val_epoch/loss_total", val_metrics["loss_total"], epoch_num)
            writer.add_scalar("val_epoch/loss_data", val_metrics["loss_data"], epoch_num)
            writer.add_scalar("val_epoch/loss_physics", val_metrics["loss_physics"], epoch_num)
            writer.add_scalar("val_epoch/loss_x0_aux", val_metrics["loss_x0_aux"], epoch_num)
            writer.add_scalar("val_epoch/loss_temporal", val_metrics["loss_temporal"], epoch_num)
            writer.add_scalar("val_epoch/loss_position", val_metrics["loss_position"], epoch_num)
            writer.add_scalar("val_epoch/pos_err_pix", val_metrics["pos_err_pix"], epoch_num)

            if sample_metrics is not None:
                writer.add_scalar("val_sample_epoch/total", sample_metrics["sample_total"], epoch_num)
                writer.add_scalar("val_sample_epoch/x0_aux", sample_metrics["sample_x0_aux"], epoch_num)
                writer.add_scalar("val_sample_epoch/temporal", sample_metrics["sample_temporal"], epoch_num)
                writer.add_scalar("val_sample_epoch/position", sample_metrics["sample_position"], epoch_num)
                writer.add_scalar("val_sample_epoch/pos_err_pix", sample_metrics["sample_pos_err_pix"], epoch_num)

        msg = (
            f"[epoch {epoch_num:03d}] "
            f"train_total={train_metrics['loss_total']:.6f} "
            f"train_data={train_metrics['loss_data']:.6f} "
            f"train_x0_aux={train_metrics['loss_x0_aux']:.6f} "
            f"train_temp={train_metrics['loss_temporal']:.6f} "
            f"train_pos={train_metrics['loss_position']:.6f} "
            f"train_pospix={train_metrics['pos_err_pix']:.3f} "
            f"train_phys={train_metrics['loss_physics']:.6f} | "
            f"val_total={val_metrics['loss_total']:.6f} "
            f"val_data={val_metrics['loss_data']:.6f} "
            f"val_x0_aux={val_metrics['loss_x0_aux']:.6f} "
            f"val_temp={val_metrics['loss_temporal']:.6f} "
            f"val_pos={val_metrics['loss_position']:.6f} "
            f"val_pospix={val_metrics['pos_err_pix']:.3f} "
            f"val_phys={val_metrics['loss_physics']:.6f}"
        )

        if sample_metrics is not None:
            msg += (
                f" | sample_total={sample_metrics['sample_total']:.6f} "
                f"sample_x0_aux={sample_metrics['sample_x0_aux']:.6f} "
                f"sample_temp={sample_metrics['sample_temporal']:.6f} "
                f"sample_pos={sample_metrics['sample_position']:.6f} "
                f"sample_pospix={sample_metrics['sample_pos_err_pix']:.3f}"
            )

        accelerator.print(msg)

    try:
        for st in loop:
            if current_epoch is None:
                current_epoch = st["epoch"]

            if st["epoch"] != current_epoch:
                finalize_epoch(current_epoch, epoch_totals, epoch_n)
                epoch_totals, epoch_n = reset_epoch_accum()
                current_epoch = st["epoch"]

            bs = int(st["x0"].shape[0])
            epoch_totals["loss_total"] += float(st["loss"].detach().cpu()) * bs
            epoch_totals["loss_data"] += float(st["data_loss"].detach().cpu()) * bs
            epoch_totals["loss_physics"] += float(st["phys_loss"].detach().cpu()) * bs
            epoch_totals["loss_x0_aux"] += float(st["x0_aux"].detach().cpu()) * bs
            epoch_totals["loss_temporal"] += float(st["temporal_loss"].detach().cpu()) * bs
            epoch_totals["loss_position"] += float(st["position_loss"].detach().cpu()) * bs
            epoch_totals["pos_err_pix"] += float(st["pos_err_pix"].detach().cpu()) * bs
            epoch_n += bs

            if writer is not None:
                writer.add_scalar("train/loss_total", float(st["loss"].detach().cpu()), st["global_step"])
                writer.add_scalar("train/loss_data", float(st["data_loss"].detach().cpu()), st["global_step"])
                writer.add_scalar("train/loss_physics", float(st["phys_loss"].detach().cpu()), st["global_step"])
                writer.add_scalar("train/loss_x0_aux", float(st["x0_aux"].detach().cpu()), st["global_step"])
                writer.add_scalar("train/loss_temporal", float(st["temporal_loss"].detach().cpu()), st["global_step"])
                writer.add_scalar("train/loss_position", float(st["position_loss"].detach().cpu()), st["global_step"])
                writer.add_scalar("train/pos_err_pix", float(st["pos_err_pix"].detach().cpu()), st["global_step"])

        if current_epoch is not None:
            finalize_epoch(current_epoch, epoch_totals, epoch_n)

    finally:
        if writer is not None:
            writer.close()

    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        os.makedirs("checkpoints", exist_ok=True)
        ckpt_out = f"checkpoints/unet3d_pixel_gravity_single_mass_potential_phys={physics_name}_{run_id}.pt"

        unwrapped_model = accelerator.unwrap_model(model)
        torch.save(
            {
                "state_dict": unwrapped_model.state_dict(),
                "ema_state_dict": (ema_model.state_dict() if ema_model is not None else None),
                "ema_decay": float(EMA_DECAY),
                "data_kind": "single_mass_potential_pixel",
                "edm": {"input_dims": tuple(unwrapped_model.input_dims)},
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
                    #"frame_idxs": list(COND_FRAME_IDXS) if USE_COND_MAPS else [],
                },
                "phi_norm": {
                    "mode": "global_fixed",
                    "mu": float(phi_mu),
                    "std": float(phi_std),
                },
                "loss_weights": {
                    "w_data": float(loss_cfg.w_data),
                    "x0_aux_weight": float(x0_aux_weight),
                    "temporal_consistency_weight": float(temporal_consistency_weight),
                    "temporal_second_diff_ratio": float(temporal_second_diff_ratio),
                    "position_loss_weight": float(position_loss_weight),
                    "softargmin_beta": float(softargmin_beta),
                },
                "validation": {
                    "sample_every": int(VAL_SAMPLE_EVERY),
                    "sample_steps": int(VAL_SAMPLE_STEPS),
                    "sample_batches": int(VAL_SAMPLE_BATCHES),
                    "sample_use_karras": bool(VAL_SAMPLE_USE_KARRAS),
                },
            },
            ckpt_out,
        )
        print("Saved:", ckpt_out)
        print(f"[Note] val_dl contains {len(val_ds)} validation samples.")


if __name__ == "__main__":
    main()