"""Conditioning probe analytics for diffusion training.

This module provides reusable diagnostics for:
- conditioning sensitivity (shuffle/zero ablations), and
- collapse/shortcut checks.

Expected tensor shapes:
- xt: (B, C, T, H, W)
- sigma: (B,) in standard usage, though some call sites may pass broadcasted sigma;
  probe functions normalize both forms to per-sample vectors internally.
- cond: dict-like conditioning payload that must support keys "maps" and "vec"
  when present, and may include extra keys that are passed through unchanged.

Model requirement:
- model.predict_eps(xt, sigma_vec, cond=cond) expects sigma_vec with shape (B,).
"""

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

    #sigma stats
    sig_min = float(sigma.min().detach().cpu())
    sig_med = float(sigma.median().detach().cpu())
    sig_max = float(sigma.max().detach().cpu())

    #bin thresholds in log-space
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

        #base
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

        #x0 rel(all) via EDM identity x0_hat = xt - sigma*eps
        s_b = _broadcast_sigma(s, x)
        x0_base = x - s_b * eps_base
        x0_shuf = x - s_b * eps_shuf
        x0_zero = x - s_b * eps_zero

        x0_base_rms = x0_base.pow(2).mean().sqrt().clamp_min(1e-12)
        x0_rel_all_shuf = ((x0_base - x0_shuf).pow(2).mean().sqrt() / x0_base_rms)
        x0_rel_all_zero = ((x0_base - x0_zero).pow(2).mean().sqrt() / x0_base_rms)

        #maps-only effect: shuffle/zero ONLY maps (keep vec fixed)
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

        #vec-only effect: shuffle/zero ONLY vec (keep maps fixed)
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
