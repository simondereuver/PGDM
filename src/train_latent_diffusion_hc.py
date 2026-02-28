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
from src.diffusion.edm_precond import EDMPrecond

import torch

def _shuffle_like(x: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    return x[perm]

def _zero_like(x: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(x)

def _broadcast_sigma(sigma: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
    # sigma: (B,) -> (B,1,1,1,1) to match (B,C,T,H,W)
    while sigma.ndim < xt.ndim:
        sigma = sigma[:, None]
    return sigma

@torch.no_grad()
def compute_collapse_metrics_sigma_binned(
    *,
    model: torch.nn.Module,
    xt: torch.Tensor,          # (B,C,T,H,W)
    sigma: torch.Tensor,       # (B,) or broadcasted
    cond: dict[str, torch.Tensor],
    eval_batch_cap: int = 32,
    sigma_min: float = 0.02,
    sigma_max: float = 10.0,
) -> dict:
    """
    Per sigma-bin collapse metrics:
      - x0_hat std
      - mean(|x0_hat|)
      - shortcut error: ||eps_hat - xt/sigma|| / ||eps_hat||
    """
    was_training = model.training
    model.eval()

    B = xt.shape[0]
    # sigma may be broadcasted like (B,1,1,1,1); collapse to (B,)
    s = sigma.view(B, -1)[:, 0].detach()

    # log-space thirds
    lo = float(torch.log(torch.tensor(sigma_min)))
    hi = float(torch.log(torch.tensor(sigma_max)))
    t1 = lo + (hi - lo) / 3.0
    t2 = lo + 2.0 * (hi - lo) / 3.0

    log_s = torch.log(s.clamp_min(1e-12))
    bins = {
        "low":  torch.nonzero(log_s <= t1, as_tuple=False).view(-1),
        "mid":  torch.nonzero((log_s > t1) & (log_s <= t2), as_tuple=False).view(-1),
        "high": torch.nonzero(log_s > t2, as_tuple=False).view(-1),
    }

    def slice_cond(c: dict[str, torch.Tensor], idx: torch.Tensor) -> dict[str, torch.Tensor]:
        out = {}
        for k, v in c.items():
            if torch.is_tensor(v) and v.shape[0] == B:
                out[k] = v[idx]
            else:
                out[k] = v
        return out

    def broadcast_sigma(sb: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        # sb is (b,), return (b,1,1,1,1)
        while sb.ndim < x.ndim:
            sb = sb[:, None]
        return sb

    out = {"bins": {}}

    for name, idx in bins.items():
        if idx.numel() == 0:
            continue
        use_n = min(int(eval_batch_cap), int(idx.numel()))
        idx = idx[:use_n]

        x = xt[idx]
        sb = s[idx]
        c = slice_cond(cond, idx)

        eps_hat = model.predict_eps(x, sb, cond=c)

        sb_b = broadcast_sigma(sb, x)
        x0_hat = x - sb_b * eps_hat

        x0_std = float(x0_hat.std().detach().cpu())
        x0_absmean = float(x0_hat.abs().mean().detach().cpu())

        # shortcut check: eps_hat ~ xt/sigma
        eps_short = x / sb_b.clamp_min(1e-12)
        num = (eps_hat - eps_short).pow(2).mean().sqrt()
        den = eps_hat.pow(2).mean().sqrt().clamp_min(1e-12)
        shortcut_rel = float((num / den).detach().cpu())

        out["bins"][name] = {
            "eval_b": use_n,
            "sigma_mean": float(sb.mean().cpu()),
            "sigma_min": float(sb.min().cpu()),
            "sigma_max": float(sb.max().cpu()),
            "x0_std": x0_std,
            "x0_absmean": x0_absmean,
            "eps_shortcut_rel": shortcut_rel,
        }

    if was_training:
        model.train()
    return out

@torch.no_grad()
def compute_cond_sensitivity_metrics_sigma_binned(
    *,
    model: torch.nn.Module,
    xt: torch.Tensor,                     # (B,C,T,H,W)
    sigma: torch.Tensor,                  # (B,)
    cond: dict[str, torch.Tensor],        # contains "maps" (B,Cc,H,W), "vec" (B,D), plus optional extra keys
    eval_batch_cap: int = 4,
    sigma_min: float = 0.02,
    sigma_max: float = 10.0,
) -> dict:
    """
    Sigma-binned conditioning probe (NO sigma override).
    Splits batch into low/mid/high sigma bins in log-space thirds, then computes:
      eps rel(all) shuf/zero
      x0  rel(all) shuf/zero
      eps rel(maps) shuf/zero
      eps rel(vec)  shuf/zero
    """

    was_training = model.training
    model.eval()

    B = xt.shape[0]
    sigma = sigma.view(B, -1)[:, 0].detach()

    # ---- sigma stats ----
    sig_min = float(sigma.min().detach().cpu())
    sig_med = float(sigma.median().detach().cpu())
    sig_max = float(sigma.max().detach().cpu())

    # ---- bin thresholds in log-space ----
    lo = float(torch.log(torch.tensor(sigma_min)).cpu())
    hi = float(torch.log(torch.tensor(sigma_max)).cpu())
    t1 = lo + (hi - lo) / 3.0
    t2 = lo + 2.0 * (hi - lo) / 3.0

    log_s = torch.log(sigma.clamp_min(1e-12))
    idx_low = torch.nonzero(log_s <= t1, as_tuple=False).view(-1)
    idx_mid = torch.nonzero((log_s > t1) & (log_s <= t2), as_tuple=False).view(-1)
    idx_high = torch.nonzero(log_s > t2, as_tuple=False).view(-1)

    bins = {
        "low": idx_low,
        "mid": idx_mid,
        "high": idx_high,
    }

    # helpers to slice cond
    def slice_cond(c: dict[str, torch.Tensor], idx: torch.Tensor) -> dict[str, torch.Tensor]:
        out = {}
        for k, v in c.items():
            if torch.is_tensor(v) and v.shape[0] == B:
                out[k] = v[idx]
            else:
                out[k] = v
        return out

    def compute_one_bin(idx: torch.Tensor) -> dict[str, float] | None:
        if idx.numel() == 0:
            return None

        # cap bin size
        use_n = min(int(eval_batch_cap), int(idx.numel()))
        idx = idx[:use_n]

        x = xt[idx]
        s = sigma[idx]
        c = slice_cond(cond, idx)

        # build permutations for shuffling within this bin
        perm = torch.randperm(use_n, device=x.device)

        # ---- base ----
        eps_base = model.predict_eps(x, s, cond=c)

        # all shuffled / all zero
        c_all_shuf = {}
        for k, v in c.items():
            if torch.is_tensor(v) and v.shape[0] == use_n:
                c_all_shuf[k] = _shuffle_like(v, perm)
            else:
                c_all_shuf[k] = v

        c_all_zero = {}
        for k, v in c.items():
            if torch.is_tensor(v) and v.shape[0] == use_n:
                c_all_zero[k] = _zero_like(v)
            else:
                c_all_zero[k] = v

        eps_shuf = model.predict_eps(x, s, cond=c_all_shuf)
        eps_zero = model.predict_eps(x, s, cond=c_all_zero)

        # relative eps deltas
        base_rms = eps_base.pow(2).mean().sqrt().clamp_min(1e-12)
        eps_rel_all_shuf = ((eps_base - eps_shuf).pow(2).mean().sqrt() / base_rms)
        eps_rel_all_zero = ((eps_base - eps_zero).pow(2).mean().sqrt() / base_rms)

        # ---- x0 rel(all) via EDM identity x0_hat = xt - sigma*eps ----
        s_b = _broadcast_sigma(s, x)
        x0_base = x - s_b * eps_base
        x0_shuf = x - s_b * eps_shuf
        x0_zero = x - s_b * eps_zero

        x0_base_rms = x0_base.pow(2).mean().sqrt().clamp_min(1e-12)
        x0_rel_all_shuf = ((x0_base - x0_shuf).pow(2).mean().sqrt() / x0_base_rms)
        x0_rel_all_zero = ((x0_base - x0_zero).pow(2).mean().sqrt() / x0_base_rms)

        # ---- maps-only effect: shuffle/zero ONLY maps (keep vec fixed) ----
        eps_rel_maps_shuf = torch.tensor(0.0, device=x.device)
        eps_rel_maps_zero = torch.tensor(0.0, device=x.device)
        if "maps" in c and torch.is_tensor(c["maps"]):
            c_maps_shuf = dict(c)
            c_maps_zero = dict(c)
            c_maps_shuf["maps"] = _shuffle_like(c["maps"], perm)
            c_maps_zero["maps"] = _zero_like(c["maps"])
            eps_maps_shuf = model.predict_eps(x, s, cond=c_maps_shuf)
            eps_maps_zero = model.predict_eps(x, s, cond=c_maps_zero)
            eps_rel_maps_shuf = ((eps_base - eps_maps_shuf).pow(2).mean().sqrt() / base_rms)
            eps_rel_maps_zero = ((eps_base - eps_maps_zero).pow(2).mean().sqrt() / base_rms)

        # ---- vec-only effect: shuffle/zero ONLY vec (keep maps fixed) ----
        eps_rel_vec_shuf = torch.tensor(0.0, device=x.device)
        eps_rel_vec_zero = torch.tensor(0.0, device=x.device)
        if "vec" in c and torch.is_tensor(c["vec"]):
            c_vec_shuf = dict(c)
            c_vec_zero = dict(c)
            c_vec_shuf["vec"] = _shuffle_like(c["vec"], perm)
            c_vec_zero["vec"] = _zero_like(c["vec"])
            eps_vec_shuf = model.predict_eps(x, s, cond=c_vec_shuf)
            eps_vec_zero = model.predict_eps(x, s, cond=c_vec_zero)
            eps_rel_vec_shuf = ((eps_base - eps_vec_shuf).pow(2).mean().sqrt() / base_rms)
            eps_rel_vec_zero = ((eps_base - eps_vec_zero).pow(2).mean().sqrt() / base_rms)

        return {
            "eval_b": float(use_n),
            "sigma_mean": float(s.mean().detach().cpu()),
            "sigma_min": float(s.min().detach().cpu()),
            "sigma_max": float(s.max().detach().cpu()),
            # names aligned to your print
            "eps_rel_all_shuf": float(eps_rel_all_shuf.detach().cpu()),
            "eps_rel_all_zero": float(eps_rel_all_zero.detach().cpu()),
            "x0_rel_all_shuf": float(x0_rel_all_shuf.detach().cpu()),
            "x0_rel_all_zero": float(x0_rel_all_zero.detach().cpu()),
            "eps_rel_maps_shuf": float(eps_rel_maps_shuf.detach().cpu()),
            "eps_rel_maps_zero": float(eps_rel_maps_zero.detach().cpu()),
            "eps_rel_vec_shuf": float(eps_rel_vec_shuf.detach().cpu()),
            "eps_rel_vec_zero": float(eps_rel_vec_zero.detach().cpu()),
        }

    out = {
        "sigma_batch": {"min": sig_min, "p50": sig_med, "max": sig_max},
        "bins": {}
    }

    for name, idx in bins.items():
        res = compute_one_bin(idx)
        if res is not None:
            out["bins"][name] = res

    if was_training:
        model.train()

    return out

@torch.no_grad()
def estimate_latent_norm_stats(
    dl: DataLoader,
    vae: torch.nn.Module,
    device: torch.device,
    n_batches: int = 200,
    logvar_clamp=None,
    use_posterior: bool = False,
    seed: int = 0,
):
    """
    Estimate normalization stats for the *exact latent tensor* fed to the UNet.

    For your VAE, latents are typically: (B, C=64, 32, 32, 32)

    Returns:
      global_mean (float), global_std (float),
      mean_c (np.ndarray shape (C,)), std_c (np.ndarray shape (C,)),
      batches_used (int), latent_shape (tuple)
    """
    vae.eval()

    # Deterministic noise for posterior sampling (if enabled)
    gen = torch.Generator(device=device).manual_seed(int(seed))

    # Global accumulators (scalar over all elements)
    tot_n = 0
    tot_sum = 0.0
    tot_sumsq = 0.0

    # Per-channel accumulators
    sum_c = None
    sumsq_c = None
    n_c = 0

    used = 0
    latent_shape = None

    it = iter(dl)
    for _ in range(int(n_batches)):
        try:
            batch = next(it)
        except StopIteration:
            break
        used += 1

        x0_flux_trans, _cond = batch
        x0_flux_trans = x0_flux_trans.to(device, non_blocking=True)

        mu, logvar = vae.encoder(x0_flux_trans)
        mu = mu.float()
        logvar = logvar.float()

        if latent_shape is None:
            latent_shape = tuple(mu.shape)

        if logvar_clamp is not None:
            logvar = logvar.clamp(float(logvar_clamp[0]), float(logvar_clamp[1]))

        if use_posterior:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std, generator=gen)
            z = mu + eps * std
        else:
            z = mu

        z = z.float()

        # ---- Global scalar stats ----
        tot_sum += float(z.sum().double().cpu())
        tot_sumsq += float((z * z).sum().double().cpu())
        tot_n += z.numel()

        # ---- Per-channel stats ----
        # z: (B, C, ...)
        if z.ndim < 2:
            raise ValueError(f"Unexpected latent tensor shape: {tuple(z.shape)}")

        dims = (0,) + tuple(range(2, z.ndim))  # sum over batch + all trailing dims
        z_sum_c = z.sum(dim=dims).double().cpu()
        z_sumsq_c = (z * z).sum(dim=dims).double().cpu()

        if sum_c is None:
            sum_c = z_sum_c.clone()
            sumsq_c = z_sumsq_c.clone()
        else:
            sum_c += z_sum_c
            sumsq_c += z_sumsq_c

        trailing = int(np.prod(z.shape[2:])) if z.ndim > 2 else 1
        n_c += int(z.shape[0]) * trailing

    global_mean = tot_sum / max(tot_n, 1)
    global_var = tot_sumsq / max(tot_n, 1) - global_mean * global_mean
    global_std = float(max(global_var, 1e-12) ** 0.5)

    mean_c = (sum_c / max(n_c, 1)).numpy().astype(np.float32)
    var_c = (sumsq_c / max(n_c, 1) - (sum_c / max(n_c, 1)) ** 2).numpy()
    std_c = np.sqrt(np.maximum(var_c, 1e-12)).astype(np.float32)

    return float(global_mean), float(global_std), mean_c, std_c, int(used), latent_shape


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
    # pick B from any tensor
    any_v = next(iter(cond.values()))
    B = any_v.shape[0]
    if B < 2:
        return cond

    device = any_v.device
    perm = torch.randperm(B, device=device)
    # reject identity permutation
    if torch.all(perm == torch.arange(B, device=device)):
        perm = torch.roll(perm, shifts=1, dims=0)

    out = {}
    for k, v in cond.items():
        out[k] = v[perm]
    return out


def _zero_cond_batch(cond: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Zero-out conditioning tensors (same shapes)."""
    return {k: torch.zeros_like(v) for k, v in cond.items()}

def _shuffle_only(cond: dict[str, torch.Tensor], keys: list[str]) -> dict[str, torch.Tensor]:
    bsz = cond[keys[0]].shape[0]
    device = cond[keys[0]].device
    perm = torch.randperm(bsz, device=device)
    out = {k: v for k, v in cond.items()}
    for k in keys:
        out[k] = out[k][perm]
    return out

def _zero_only(cond: dict[str, torch.Tensor], keys: list[str]) -> dict[str, torch.Tensor]:
    out = {k: v for k, v in cond.items()}
    for k in keys:
        out[k] = torch.zeros_like(out[k])
    return out

@torch.no_grad()
def compute_cond_sensitivity_metrics(
    model: torch.nn.Module,
    xt: torch.Tensor,                 # (B,C,T,H,W)
    sigma: torch.Tensor,              # (B,) or (B,1)
    cond: dict[str, torch.Tensor],
    eval_batch_cap: int = 32,
    n_shuffles: int = 4,
) -> dict[str, float]:
    """
    Measures how much cond changes model outputs, with lower variance:
      - full cond vs shuffled cond
      - full cond vs zero cond
    Also splits:
      - maps-only shuffled/zeroed (vec intact)
      - vec-only shuffled/zeroed (maps intact)
    Reports effects on eps and on implied x0_hat = xt - sigma*eps.
    """

    use_b = min(int(eval_batch_cap), int(xt.shape[0]))
    x = xt[:use_b]
    s = sigma[:use_b].view(use_b)  # ensure (B,)
    c = {k: v[:use_b] for k, v in cond.items()}

    was_training = model.training
    model.eval()

    # Base
    eps_base = model.predict_eps(x, s, cond=c)
    base_rms = eps_base.pow(2).mean().sqrt().clamp_min(1e-12)

    # Helper: eps -> x0_hat
    # x = x0 + sigma*eps  =>  x0_hat = x - sigma*eps_hat
    s_view = s.view(use_b, 1, 1, 1, 1).to(dtype=x.dtype)
    x0_base = x - s_view * eps_base
    x0_rms = x0_base.pow(2).mean().sqrt().clamp_min(1e-12)

    def avg_over_shuffles(make_cond_fn):
        mse_eps_acc = 0.0
        mse_x0_acc = 0.0
        for _ in range(int(n_shuffles)):
            c2 = make_cond_fn(c)
            eps2 = model.predict_eps(x, s, cond=c2)
            x0_2 = x - s_view * eps2
            mse_eps_acc += (eps_base - eps2).pow(2).mean()
            mse_x0_acc  += (x0_base - x0_2).pow(2).mean()
        mse_eps = mse_eps_acc / float(n_shuffles)
        mse_x0  = mse_x0_acc / float(n_shuffles)
        return mse_eps, mse_x0

    # Decide keys
    map_keys = [k for k in ["maps"] if k in c]
    vec_keys = [k for k in ["vec"] if k in c]
    all_keys = list(set(map_keys + vec_keys))

    # Full shuffle/zero (only over maps+vec; ignores legacy k/blob/spower)
    def shuf_all(cc): return _shuffle_only(cc, all_keys) if all_keys else cc
    def zero_all(cc): return _zero_only(cc, all_keys) if all_keys else cc

    mse_shuf, mse_x0_shuf = avg_over_shuffles(shuf_all)
    mse_zero, mse_x0_zero = avg_over_shuffles(zero_all)

    out = {
        "eval_b": float(use_b),
        "base_eps_rms": float(base_rms.cpu()),
        "base_x0_rms": float(x0_rms.cpu()),

        "mse_eps_shuf_all": float(mse_shuf.cpu()),
        "mse_eps_zero_all": float(mse_zero.cpu()),
        "rel_eps_shuf_all": float((mse_shuf.sqrt() / base_rms).cpu()),
        "rel_eps_zero_all": float((mse_zero.sqrt() / base_rms).cpu()),

        "mse_x0_shuf_all": float(mse_x0_shuf.cpu()),
        "mse_x0_zero_all": float(mse_x0_zero.cpu()),
        "rel_x0_shuf_all": float((mse_x0_shuf.sqrt() / x0_rms).cpu()),
        "rel_x0_zero_all": float((mse_x0_zero.sqrt() / x0_rms).cpu()),
    }

    # Maps-only
    if map_keys:
        mse_m, mse_x0_m = avg_over_shuffles(lambda cc: _shuffle_only(cc, map_keys))
        mse_m0, mse_x0_m0 = avg_over_shuffles(lambda cc: _zero_only(cc, map_keys))
        out.update({
            "mse_eps_shuf_maps": float(mse_m.cpu()),
            "mse_eps_zero_maps": float(mse_m0.cpu()),
            "rel_eps_shuf_maps": float((mse_m.sqrt() / base_rms).cpu()),
            "rel_eps_zero_maps": float((mse_m0.sqrt() / base_rms).cpu()),

            "mse_x0_shuf_maps": float(mse_x0_m.cpu()),
            "mse_x0_zero_maps": float(mse_x0_m0.cpu()),
            "rel_x0_shuf_maps": float((mse_x0_m.sqrt() / x0_rms).cpu()),
            "rel_x0_zero_maps": float((mse_x0_m0.sqrt() / x0_rms).cpu()),
        })

    # Vec-only
    if vec_keys:
        mse_v, mse_x0_v = avg_over_shuffles(lambda cc: _shuffle_only(cc, vec_keys))
        mse_v0, mse_x0_v0 = avg_over_shuffles(lambda cc: _zero_only(cc, vec_keys))
        out.update({
            "mse_eps_shuf_vec": float(mse_v.cpu()),
            "mse_eps_zero_vec": float(mse_v0.cpu()),
            "rel_eps_shuf_vec": float((mse_v.sqrt() / base_rms).cpu()),
            "rel_eps_zero_vec": float((mse_v0.sqrt() / base_rms).cpu()),

            "mse_x0_shuf_vec": float(mse_x0_v.cpu()),
            "mse_x0_zero_vec": float(mse_x0_v0.cpu()),
            "rel_x0_shuf_vec": float((mse_x0_v.sqrt() / x0_rms).cpu()),
            "rel_x0_zero_vec": float((mse_x0_v0.sqrt() / x0_rms).cpu()),
        })

    if was_training:
        model.train()

    return out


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
    USE_POSTERIOR_LATENTS = False
    LOGVAR_CLAMP = None  # e.g. (-10.0, 6.0)
    LATENT_STATS: dict[str, float] = {}

    # Latent normalization options
    USE_PER_CHANNEL_NORM = True
    LAT_NORM_BATCHES = 200  # estimate on first N batches from train loader
    LAT_NORM_SEED = 0

    # Cond sensitivity probe (helps verify cond affects output)
    COND_PROBE_EVERY = 50
    COND_PROBE_BATCH_CAP = 32

    raw_flux, params_list = load_or_generate_heat_flux(
        H=H, W=W, T=T, B=B,
        include_T=False,  # physics-off mode
        save_every=128,
        seed=0,
    )

    # Optional subset (still memmap-backed)
    raw_flux = raw_flux[:train_B]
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
    vae_ckpt = "checkpoints/vae/20260227-141008/vae_last.pt"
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

    # -------------------
    # Latent normalization stats (computed inside this script)
    # -------------------
    latent_mean, latent_std, latent_mean_c, latent_std_c, batches_used, latent_shape = estimate_latent_norm_stats(
        dl=train_dl,
        vae=vae,
        device=device,
        n_batches=LAT_NORM_BATCHES,
        logvar_clamp=LOGVAR_CLAMP,
        use_posterior=USE_POSTERIOR_LATENTS,
        seed=LAT_NORM_SEED,
    )

    print(
        f"[latent norm] batches_used={batches_used} latent_shape={latent_shape} "
        f"global mean={latent_mean:+.3e} std={latent_std:.6f} "
        f"per-ch std: min={latent_std_c.min():.6f} p50={float(np.median(latent_std_c)):.6f} max={latent_std_c.max():.6f}"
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

    # -------------------
    # UNet on latents
    # -------------------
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
    ).to(device)

    model = EDMPrecond(
        net=unet,
        input_dims=(64, T, H_lat, W_lat),  # match your latent shape: (C,T,H,W)
    ).to(device)

    SIGMA_MIN = 0.02
    SIGMA_MAX = 10.0
    X0_AUX_WEIGHT = 0.5
    HIGH_SIGMA_WEIGHT = 0.0
    HIGH_SIGMA_WEIGHT_POW = 1.0
    P_FORCE_SIGMA_MAX = 0.0
    COND_DROP_PROB = 0.0
    schedule = ScheduleLogLinear(N=1000, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX)

    # -------------------
    # Preprocess: encode x0 -> latent z (on the fly) + normalize
    # -------------------
    def preprocess_batch(batch, device_):
        x0_flux_trans, cond = batch

        x0_flux_trans = x0_flux_trans.to(device_, non_blocking=True)
        cond = {k: v.to(device_, non_blocking=True) for k, v in cond.items()}

        with torch.no_grad():
            mu, logvar = vae.encoder(x0_flux_trans)
            mu = mu.float()
            logvar = logvar.float()

            if LOGVAR_CLAMP is not None:
                logvar = logvar.clamp(float(LOGVAR_CLAMP[0]), float(LOGVAR_CLAMP[1]))

            if USE_POSTERIOR_LATENTS:
                std = torch.exp(0.5 * logvar)
                eps = torch.randn_like(std)
                z_raw = mu + eps * std
            else:
                z_raw = mu

        # Normalize for diffusion
        if USE_PER_CHANNEL_NORM:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)  # -> (1,C,1,1,1) for your case
            z = (z_raw - latent_mean_c_t.view(view)) / latent_std_c_t.view(view)
        else:
            z = (z_raw - latent_mean) / latent_std

        # Logging: mu/logvar, and raw vs normalized z
        LATENT_STATS["mu_mean"] = float(mu.mean().detach().cpu())
        LATENT_STATS["mu_std"] = float(mu.std().detach().cpu())
        LATENT_STATS["mu_maxabs"] = float(mu.abs().max().detach().cpu())

        LATENT_STATS["logvar_mean"] = float(logvar.mean().detach().cpu())
        LATENT_STATS["logvar_std"] = float(logvar.std().detach().cpu())
        LATENT_STATS["std_mean"] = float(torch.exp(0.5 * logvar).mean().detach().cpu())

        LATENT_STATS["z_mean_raw"] = float(z_raw.mean().detach().cpu())
        LATENT_STATS["z_std_raw"] = float(z_raw.std().detach().cpu())
        LATENT_STATS["z_mean_n"] = float(z.mean().detach().cpu())
        LATENT_STATS["z_std_n"] = float(z.std().detach().cpu())
        LATENT_STATS["z_maxabs_n"] = float(z.abs().max().detach().cpu())

        return z, cond

    # -------------------
    # Training setup
    # -------------------
    accelerator = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=2)
    epochs = 150

    dt_saved = float(params_list[0].get("dt_saved", 1.0))
    print("[INFO] dt_saved =", dt_saved)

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
            f"epochs={epochs}, "
            f"latent_target={'posterior' if USE_POSTERIOR_LATENTS else 'mu'}, "
            f"latent_norm={'per_channel' if USE_PER_CHANNEL_NORM else 'global'} "
            f"(batches={batches_used})"
        ),
    )

    steps_per_epoch = len(train_dl)
    batch_seen = 0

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
        x0_aux_weight=X0_AUX_WEIGHT,
        high_sigma_weight=HIGH_SIGMA_WEIGHT,
        high_sigma_weight_pow=HIGH_SIGMA_WEIGHT_POW,
        p_force_sigma_max=P_FORCE_SIGMA_MAX,
        cond_drop_prob=COND_DROP_PROB,
        sigma_min=SIGMA_MIN,
        sigma_max=SIGMA_MAX,
    )

    try:
        for st in loop:
            writer.add_scalar("train/loss_total", float(st.loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_data", float(st.data_loss.detach().cpu()), st.global_step)
            writer.add_scalar("train/loss_physics", float(st.phys_loss.detach().cpu()), st.global_step)

            writer.add_scalar("latent/mu_mean", LATENT_STATS.get("mu_mean", 0.0), st.global_step)
            writer.add_scalar("latent/mu_std", LATENT_STATS.get("mu_std", 0.0), st.global_step)
            writer.add_scalar("latent/mu_maxabs", LATENT_STATS.get("mu_maxabs", 0.0), st.global_step)

            writer.add_scalar("latent/logvar_mean", LATENT_STATS.get("logvar_mean", 0.0), st.global_step)
            writer.add_scalar("latent/logvar_std", LATENT_STATS.get("logvar_std", 0.0), st.global_step)
            writer.add_scalar("latent/std_mean", LATENT_STATS.get("std_mean", 0.0), st.global_step)

            writer.add_scalar("latent/z_mean_raw", LATENT_STATS.get("z_mean_raw", 0.0), st.global_step)
            writer.add_scalar("latent/z_std_raw", LATENT_STATS.get("z_std_raw", 0.0), st.global_step)
            writer.add_scalar("latent/z_mean_n", LATENT_STATS.get("z_mean_n", 0.0), st.global_step)
            writer.add_scalar("latent/z_std_n", LATENT_STATS.get("z_std_n", 0.0), st.global_step)
            writer.add_scalar("latent/z_maxabs_n", LATENT_STATS.get("z_maxabs_n", 0.0), st.global_step)

            # ---- Conditioning sensitivity probe ----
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
                    writer.add_scalar(f"collapse/{bin_name}/x0_std", m["x0_std"], st.global_step)
                    writer.add_scalar(f"collapse/{bin_name}/x0_absmean", m["x0_absmean"], st.global_step)
                    writer.add_scalar(f"collapse/{bin_name}/eps_shortcut_rel", m["eps_shortcut_rel"], st.global_step)

                    print(
                        f"  [COLLAPSE {bin_name}] "
                        f"x0_std={m['x0_std']:.3e} mean|x0|={m['x0_absmean']:.3e} "
                        f"eps_shortcut_rel={m['eps_shortcut_rel']:.3e}"
                    )
                # log sigma batch stats
                sb = metrics["sigma_batch"]
                writer.add_scalar("cond_probe/sigma_min_batch", sb["min"], st.global_step)
                writer.add_scalar("cond_probe/sigma_p50_batch", sb["p50"], st.global_step)
                writer.add_scalar("cond_probe/sigma_max_batch", sb["max"], st.global_step)

                # per-bin logs + prints
                print(
                    f"[COND PROBE step={st.global_step}] "
                    f"sigma(min/p50/max)={sb['min']:.3e}/{sb['p50']:.3e}/{sb['max']:.3e}"
                )

                for bin_name, m in metrics["bins"].items():
                    # tensorboard
                    writer.add_scalar(f"cond_probe/{bin_name}/eps_rel_all_shuf",  m["eps_rel_all_shuf"],  st.global_step)
                    writer.add_scalar(f"cond_probe/{bin_name}/eps_rel_all_zero",  m["eps_rel_all_zero"],  st.global_step)
                    writer.add_scalar(f"cond_probe/{bin_name}/x0_rel_all_shuf",   m["x0_rel_all_shuf"],   st.global_step)
                    writer.add_scalar(f"cond_probe/{bin_name}/x0_rel_all_zero",   m["x0_rel_all_zero"],   st.global_step)
                    writer.add_scalar(f"cond_probe/{bin_name}/eps_rel_maps_shuf", m["eps_rel_maps_shuf"], st.global_step)
                    writer.add_scalar(f"cond_probe/{bin_name}/eps_rel_maps_zero", m["eps_rel_maps_zero"], st.global_step)
                    writer.add_scalar(f"cond_probe/{bin_name}/eps_rel_vec_shuf",  m["eps_rel_vec_shuf"],  st.global_step)
                    writer.add_scalar(f"cond_probe/{bin_name}/eps_rel_vec_zero",  m["eps_rel_vec_zero"],  st.global_step)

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

    # -------------------
    # Save DM checkpoint (include scaler + split + latent norm!)
    # -------------------
    os.makedirs("checkpoints", exist_ok=True)
    ckpt_out = f"checkpoints/unet3d_latent_lat64_phys={physics_name}_{run_id}.pt"

    torch.save(
        {
            "state_dict": unet.state_dict(),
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
            "latent_target": "posterior_sample" if USE_POSTERIOR_LATENTS else "mu_only",
            "latent_norm": {
                "mode": "per_channel" if USE_PER_CHANNEL_NORM else "global",
                "batches_used": int(batches_used),
                "latent_shape": tuple(latent_shape) if latent_shape is not None else None,
                "target": "posterior_sample" if USE_POSTERIOR_LATENTS else "mu_only",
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