from __future__ import annotations

"""Conditioning probe analytics for diffusion training.

This module provides reusable diagnostics for:
- conditioning sensitivity (shuffle/zero ablations), and
- collapse/shortcut checks.

Expected tensor shapes:
- xt: (B, C, T, H, W)
- sigma: (B,) in standard usage, though some call sites may pass broadcasted sigma;
  probe functions normalize both forms to per-sample vectors internally.
- cond: dict-like conditioning payload that may include keys "maps" and "vec"
  plus extra metadata keys. Probes only ablate "maps" and "vec".

Model requirement:
- model.predict_eps(xt, sigma_vec, cond=cond) expects sigma_vec with shape (B,).
"""

from typing import Any

import torch


def _sigma_vec_like_batch(sigma: torch.Tensor, batch_size: int) -> torch.Tensor:
    if sigma.ndim == 0:
        return sigma.expand(batch_size)
    return sigma.view(batch_size, -1)[:, 0]


def _broadcast_sigma(sigma: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
    # sigma: scalar, (B,), or broadcasted -> (B,1,1,1,1)
    B = xt.shape[0]
    sigma_vec = _sigma_vec_like_batch(sigma, B)
    while sigma_vec.ndim < xt.ndim:
        sigma_vec = sigma_vec[:, None]
    return sigma_vec


def _shuffle_like(x: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    return x[perm]


def _zero_like(x: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(x)


def _slice_cond_batch(cond: dict[str, Any], idx: torch.Tensor, full_batch_size: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in cond.items():
        if torch.is_tensor(v) and v.shape[0] == full_batch_size:
            out[k] = v[idx]
        else:
            out[k] = v
    return out


def _make_all_shuf_cond(cond: dict[str, Any], perm: torch.Tensor) -> dict[str, Any]:
    out = dict(cond)
    if "maps" in out and torch.is_tensor(out["maps"]):
        out["maps"] = _shuffle_like(out["maps"], perm)
    if "vec" in out and torch.is_tensor(out["vec"]):
        out["vec"] = _shuffle_like(out["vec"], perm)
    return out


def _make_all_zero_cond(cond: dict[str, Any]) -> dict[str, Any]:
    out = dict(cond)
    if "maps" in out and torch.is_tensor(out["maps"]):
        out["maps"] = _zero_like(out["maps"])
    if "vec" in out and torch.is_tensor(out["vec"]):
        out["vec"] = _zero_like(out["vec"])
    return out


@torch.no_grad()
def compute_collapse_metrics_sigma_binned(
    *,
    model: torch.nn.Module,
    xt: torch.Tensor,          # (B,C,T,H,W)
    sigma: torch.Tensor,       # (B,) or broadcasted
    cond: dict[str, Any],
    eval_batch_cap: int = 32,
    sigma_min: float = 0.02,
    sigma_max: float = 10.0,
) -> dict:
    """
    Per sigma-bin collapse metrics:
      - x0_hat std
      - mean(|x0_hat|)
      - shortcut error: ||eps_hat - xt/sigma|| / ||eps_hat||

    Notes:
      - very small x0_std can indicate collapse to a bland average
      - very small eps_shortcut_rel can indicate the model is using the trivial shortcut eps_hat ~ xt/sigma
    """
    was_training = model.training
    model.eval()

    B = xt.shape[0]
    s = _sigma_vec_like_batch(sigma, B).detach()

    lo = float(torch.log(torch.tensor(sigma_min)))
    hi = float(torch.log(torch.tensor(sigma_max)))
    t1 = lo + (hi - lo) / 3.0
    t2 = lo + 2.0 * (hi - lo) / 3.0

    log_s = torch.log(s.clamp_min(1e-12))
    bins = {
        "low": torch.nonzero(log_s <= t1, as_tuple=False).view(-1),
        "mid": torch.nonzero((log_s > t1) & (log_s <= t2), as_tuple=False).view(-1),
        "high": torch.nonzero(log_s > t2, as_tuple=False).view(-1),
    }

    out = {"bins": {}}

    for name, idx in bins.items():
        if idx.numel() == 0:
            continue

        use_n = min(int(eval_batch_cap), int(idx.numel()))
        idx = idx[:use_n]

        x = xt[idx]
        sb = s[idx]
        c = _slice_cond_batch(cond, idx, B)

        eps_hat = model.predict_eps(x, sb, cond=c)

        sb_b = _broadcast_sigma(sb, x)
        x0_hat = x - sb_b * eps_hat

        x0_std = float(x0_hat.std().detach().cpu())
        x0_absmean = float(x0_hat.abs().mean().detach().cpu())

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
    sigma: torch.Tensor,                  # (B,) or broadcasted
    cond: dict[str, Any],                 # contains "maps" and/or "vec" plus optional extras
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

    Here "all" means all model-used conditioning:
      - maps
      - vec
    """

    was_training = model.training
    model.eval()

    B = xt.shape[0]
    sigma_vec = _sigma_vec_like_batch(sigma, B).detach()

    sig_min = float(sigma_vec.min().detach().cpu())
    sig_med = float(sigma_vec.median().detach().cpu())
    sig_max = float(sigma_vec.max().detach().cpu())

    lo = float(torch.log(torch.tensor(sigma_min)).cpu())
    hi = float(torch.log(torch.tensor(sigma_max)).cpu())
    t1 = lo + (hi - lo) / 3.0
    t2 = lo + 2.0 * (hi - lo) / 3.0

    log_s = torch.log(sigma_vec.clamp_min(1e-12))
    bins = {
        "low": torch.nonzero(log_s <= t1, as_tuple=False).view(-1),
        "mid": torch.nonzero((log_s > t1) & (log_s <= t2), as_tuple=False).view(-1),
        "high": torch.nonzero(log_s > t2, as_tuple=False).view(-1),
    }

    def compute_one_bin(idx: torch.Tensor) -> dict[str, float] | None:
        if idx.numel() == 0:
            return None

        use_n = min(int(eval_batch_cap), int(idx.numel()))
        idx = idx[:use_n]

        x = xt[idx]
        s = sigma_vec[idx]
        c = _slice_cond_batch(cond, idx, B)

        if use_n >= 2:
            perm = torch.randperm(use_n, device=x.device)
        else:
            perm = torch.arange(use_n, device=x.device)

        eps_base = model.predict_eps(x, s, cond=c)

        c_all_shuf = _make_all_shuf_cond(c, perm)
        c_all_zero = _make_all_zero_cond(c)

        eps_shuf = model.predict_eps(x, s, cond=c_all_shuf)
        eps_zero = model.predict_eps(x, s, cond=c_all_zero)

        base_rms = eps_base.pow(2).mean().sqrt().clamp_min(1e-12)
        eps_rel_all_shuf = ((eps_base - eps_shuf).pow(2).mean().sqrt() / base_rms)
        eps_rel_all_zero = ((eps_base - eps_zero).pow(2).mean().sqrt() / base_rms)

        s_b = _broadcast_sigma(s, x)
        x0_base = x - s_b * eps_base
        x0_shuf = x - s_b * eps_shuf
        x0_zero = x - s_b * eps_zero

        x0_base_rms = x0_base.pow(2).mean().sqrt().clamp_min(1e-12)
        x0_rel_all_shuf = ((x0_base - x0_shuf).pow(2).mean().sqrt() / x0_base_rms)
        x0_rel_all_zero = ((x0_base - x0_zero).pow(2).mean().sqrt() / x0_base_rms)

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
        "bins": {},
    }

    for name, idx in bins.items():
        res = compute_one_bin(idx)
        if res is not None:
            out["bins"][name] = res

    if was_training:
        model.train()

    return out