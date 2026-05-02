# src/analyze_cond_ctx_distances.py
import os
import json
import time
import argparse
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.hc_dataloader import load_or_generate_heat_flux, LDMDataset, collate_fn_ldm_T
from src.data.scaling import FluxScaler
from src.diffusion.unet_parts import PositionalEncoding


# -----------------------------
# Small helpers
# -----------------------------
def _as_list_csv(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]

def _safe_float(x):
    return float(x.detach().cpu().item()) if torch.is_tensor(x) else float(x)

def _summary_stats_1d(vals: np.ndarray) -> dict:
    if vals.size == 0:
        return {"mean": None, "median": None, "min": None, "max": None}
    return {
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "min": float(vals.min()),
        "max": float(vals.max()),
    }


@torch.no_grad()
def _pairwise_stats_from_means(
    m: torch.Tensor,  # (B,D)
    *,
    pairs_per_batch: int,
    gen: torch.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      cos_sims (pairs,), l2_dists (pairs,)
    """
    assert m.ndim == 2
    B, D = m.shape
    P = min(int(pairs_per_batch), B * (B - 1))

    # sample random pairs (i,j)
    i = torch.randint(0, B, (P,), generator=gen, device=m.device)
    j = torch.randint(0, B, (P,), generator=gen, device=m.device)

    # avoid i==j (cheap fix)
    same = (i == j)
    if same.any():
        j[same] = (j[same] + 1) % B

    mi = m[i]
    mj = m[j]

    cos = F.cosine_similarity(mi, mj, dim=1, eps=1e-12)
    l2 = (mi - mj).norm(dim=1)

    return cos.detach().cpu().numpy(), l2.detach().cpu().numpy()


@torch.no_grad()
def _paired_shuffle_stats_from_means(
    m: torch.Tensor,  # (B,D)
    *,
    gen: torch.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns cos/l2 for i vs perm[i] (B pairs)
    """
    B = m.shape[0]
    perm = torch.randperm(B, generator=gen, device=m.device)
    cos = F.cosine_similarity(m, m[perm], dim=1, eps=1e-12)
    l2 = (m - m[perm]).norm(dim=1)
    return cos.detach().cpu().numpy(), l2.detach().cpu().numpy()


# -----------------------------
# Tokenizer module (init-only)
# -----------------------------
class CtxTokenizerInit(nn.Module):
    """
    Reproduces your ctx token construction at init.

    Supports two modes:
      - time_rep:    ctx tokens are (B, T*r*r, D)  (your current approach)
      - spatial_only: ctx tokens are (B, r*r, D)   (recommended Option 2)
    """
    def __init__(
        self,
        *,
        cond_map_channels: int = 8,
        ctx_dim: int = 128,
        seq_len: int = 32,
        resolutions: List[int] = (16, 8, 4),
        seed: int = 0,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.cond_map_channels = int(cond_map_channels)
        self.ctx_dim = int(ctx_dim)
        self.seq_len = int(seq_len)
        self.resolutions = list(int(r) for r in resolutions)

        # Seed init so your report is stable between runs
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))

        self.cond_map_proj2d = nn.Conv2d(self.cond_map_channels, self.ctx_dim, kernel_size=1)

        # pos enc per resolution
        self.ctx_pos = nn.ModuleDict({str(r): PositionalEncoding(self.ctx_dim, r, r) for r in self.resolutions})

        # time embedding (used only in time_rep mode)
        self.ctx_time_emb = nn.Embedding(self.seq_len, self.ctx_dim)
        nn.init.normal_(self.ctx_time_emb.weight, std=0.02)

        if device is not None:
            self.to(device=device, dtype=dtype)

    @torch.no_grad()
    def build_time_rep(
        self, maps: torch.Tensor, r: int
    ) -> Dict[str, torch.Tensor]:
        """
        Returns dict with:
          proj:  (B, N, D) where N=T*r*r
          const: (B, N, D) time+pos only (no maps)
          full:  (B, N, D) proj+const
        """
        B, C, H, W = maps.shape
        T = self.seq_len
        r = int(r)

        mr = F.interpolate(maps, size=(r, r), mode="area")
        proj2d = self.cond_map_proj2d(mr)  # (B,D,r,r)

        # build proj tokens replicated over time
        proj = proj2d[:, :, None].expand(-1, -1, T, -1, -1)  # (B,D,T,r,r)

        # const = time + pos
        t_ids = torch.arange(T, device=maps.device)
        t_emb = self.ctx_time_emb(t_ids).to(dtype=maps.dtype)           # (T,D)
        t_emb = t_emb.transpose(0, 1)[None, :, :, None, None]          # (1,D,T,1,1)

        # pos param is constant: (1,D,1,r,r)
        pos = self.ctx_pos[str(r)].pos.to(device=maps.device, dtype=maps.dtype)

        const = t_emb + pos  # (1,D,T,r,r) broadcast over B
        const = const.expand(B, -1, -1, -1, -1)

        full = proj + const  # (B,D,T,r,r)

        # flatten to tokens
        proj_tok = proj.permute(0, 2, 3, 4, 1).reshape(B, T * r * r, self.ctx_dim)
        const_tok = const.permute(0, 2, 3, 4, 1).reshape(B, T * r * r, self.ctx_dim)
        full_tok = full.permute(0, 2, 3, 4, 1).reshape(B, T * r * r, self.ctx_dim)

        return {"proj": proj_tok, "const": const_tok, "full": full_tok}

    @torch.no_grad()
    def build_spatial_only(
        self, maps: torch.Tensor, r: int
    ) -> Dict[str, torch.Tensor]:
        """
        Option 2: NO replication over time.
        Tokens are only spatial: (B, r*r, D)

        Returns dict with:
          proj:  (B, N, D) where N=r*r
          const: (B, N, D) pos only (no maps)
          full:  (B, N, D) proj+const
        """
        B, C, H, W = maps.shape
        r = int(r)

        mr = F.interpolate(maps, size=(r, r), mode="area")
        proj2d = self.cond_map_proj2d(mr)  # (B,D,r,r)

        pos = self.ctx_pos[str(r)].pos.to(device=maps.device, dtype=maps.dtype)  # (1,D,1,r,r)
        pos2d = pos[:, :, 0]  # (1,D,r,r)
        const2d = pos2d.expand(B, -1, -1, -1)

        full2d = proj2d + const2d

        # flatten to tokens: (B, r*r, D)
        proj_tok = proj2d.permute(0, 2, 3, 1).reshape(B, r * r, self.ctx_dim)
        const_tok = const2d.permute(0, 2, 3, 1).reshape(B, r * r, self.ctx_dim)
        full_tok = full2d.permute(0, 2, 3, 1).reshape(B, r * r, self.ctx_dim)

        return {"proj": proj_tok, "const": const_tok, "full": full_tok}


# -----------------------------
# Metrics accumulator
# -----------------------------
@dataclass
class TokenStats:
    proj_rms: float
    const_rms: float
    full_rms: float
    within_sample_std: float      # avg over samples of std over tokens
    between_sample_std: float     # std over samples of token-mean vectors

    # distance stats on ctx_mean_tok (full)
    full_pair_cos: dict
    full_pair_l2: dict
    full_shuf_cos: dict
    full_shuf_l2: dict

    # same after removing const
    centered_pair_cos: dict
    centered_pair_l2: dict
    centered_shuf_cos: dict
    centered_shuf_l2: dict


def _compute_token_stats(
    *,
    proj_tok: torch.Tensor,   # (B,N,D)
    const_tok: torch.Tensor,  # (B,N,D)
    full_tok: torch.Tensor,   # (B,N,D)
    pairs_per_batch: int,
    gen: torch.Generator,
) -> TokenStats:
    B, N, D = full_tok.shape

    # RMS magnitudes
    proj_rms = (proj_tok.pow(2).mean().sqrt()).clamp_min(1e-12)
    const_rms = (const_tok.pow(2).mean().sqrt()).clamp_min(1e-12)
    full_rms = (full_tok.pow(2).mean().sqrt()).clamp_min(1e-12)

    # within-sample variation: std over tokens, averaged over (B,D)
    within = full_tok.std(dim=1).mean()

    # between-sample variation: token-mean vector std across samples, averaged over D
    m_full = full_tok.mean(dim=1)  # (B,D)
    between = m_full.std(dim=0).mean()

    # pairwise stats on m_full
    cos_pairs, l2_pairs = _pairwise_stats_from_means(m_full, pairs_per_batch=pairs_per_batch, gen=gen)
    cos_shuf, l2_shuf = _paired_shuffle_stats_from_means(m_full, gen=gen)

    # centered = full - const  (remove constant)
    centered_tok = full_tok - const_tok
    m_cent = centered_tok.mean(dim=1)

    cos_pairs_c, l2_pairs_c = _pairwise_stats_from_means(m_cent, pairs_per_batch=pairs_per_batch, gen=gen)
    cos_shuf_c, l2_shuf_c = _paired_shuffle_stats_from_means(m_cent, gen=gen)

    return TokenStats(
        proj_rms=_safe_float(proj_rms),
        const_rms=_safe_float(const_rms),
        full_rms=_safe_float(full_rms),
        within_sample_std=_safe_float(within),
        between_sample_std=_safe_float(between),
        full_pair_cos=_summary_stats_1d(cos_pairs),
        full_pair_l2=_summary_stats_1d(l2_pairs),
        full_shuf_cos=_summary_stats_1d(cos_shuf),
        full_shuf_l2=_summary_stats_1d(l2_shuf),
        centered_pair_cos=_summary_stats_1d(cos_pairs_c),
        centered_pair_l2=_summary_stats_1d(l2_pairs_c),
        centered_shuf_cos=_summary_stats_1d(cos_shuf_c),
        centered_shuf_l2=_summary_stats_1d(l2_shuf_c),
    )


# -----------------------------
# Main
# -----------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vae-ckpt", type=str, required=True)
    p.add_argument("--H", type=int, default=128)
    p.add_argument("--W", type=int, default=128)
    p.add_argument("--T", type=int, default=32)
    p.add_argument("--B", type=int, default=4096)
    p.add_argument("--save-every", type=int, default=128)
    p.add_argument("--data-seed", type=int, default=0)

    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--batches", type=int, default=128)

    p.add_argument("--ctx-dim", type=int, default=128)
    p.add_argument("--resolutions", type=str, default="16,8,4")
    p.add_argument("--pairs-per-batch", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    args = p.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu")
    print("Device:", device)

    # -----------------------
    # Load scaler meta from VAE ckpt
    # -----------------------
    assert os.path.exists(args.vae_ckpt), f"Missing VAE ckpt: {args.vae_ckpt}"
    ckpt = torch.load(args.vae_ckpt, map_location="cpu")

    flux_scale = float(ckpt.get("flux_scale", 1.0))
    flux_mode = str(ckpt.get("flux_transform_mode", ckpt.get("flux_scale_mode", "std"))).lower()
    flux_eps = float(ckpt.get("flux_scaler_eps", 1e-12))
    scaler = FluxScaler(mode=flux_mode, scale=flux_scale, eps=flux_eps)
    print("[VAE ckpt scaler]", {"flux_scale": flux_scale, "flux_transform_mode": flux_mode, "flux_scaler_eps": flux_eps})

    # -----------------------
    # Load data (memmap)
    # -----------------------
    raw_flux, params_list = load_or_generate_heat_flux(
        H=int(args.H), W=int(args.W), T=int(args.T), B=int(args.B),
        include_T=False,
        save_every=int(args.save_every),
        seed=int(args.data_seed),
    )

    base_ds = LDMDataset(
        raw_flux=raw_flux,
        raw_T=None,
        params_list=params_list,
        scaler=scaler,
        T=int(args.T),
        H=int(args.H),
        W=int(args.W),
    )

    dl = DataLoader(
        base_ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers) if os.name != "nt" else 0,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(int(args.num_workers) > 0 and os.name != "nt"),
        prefetch_factor=4 if (int(args.num_workers) > 0 and os.name != "nt") else None,
        collate_fn=collate_fn_ldm_T,
    )

    # -----------------------
    # Tokenizer init
    # -----------------------
    resolutions = _as_list_csv(args.resolutions)
    tokenizer = CtxTokenizerInit(
        cond_map_channels=8,
        ctx_dim=int(args.ctx_dim),
        seq_len=int(args.T),
        resolutions=resolutions,
        seed=int(args.seed),
        device=device,
        dtype=torch.float32,
    ).eval()

    # RNG for pair sampling
    gen = torch.Generator(device=device).manual_seed(int(args.seed) + 1337)

    # Accumulate per (mode, r)
    results = {
        "meta": {
            "H": int(args.H),
            "W": int(args.W),
            "T": int(args.T),
            "B": int(args.B),
            "batch_size": int(args.batch_size),
            "batches_requested": int(args.batches),
            "pairs_per_batch": int(args.pairs_per_batch),
            "resolutions": resolutions,
            "ctx_dim": int(args.ctx_dim),
            "scaler": {"mode": flux_mode, "scale": flux_scale, "eps": flux_eps},
        },
        "time_rep": {},
        "spatial_only": {},
    }

    start = time.time()
    used_batches = 0
    used_samples = 0

    for bi, batch in enumerate(dl):
        if used_batches >= int(args.batches):
            break

        _x0, cond = batch
        maps = cond["maps"].to(device=device, dtype=torch.float32, non_blocking=True)  # (B,8,H,W)

        used_batches += 1
        used_samples += int(maps.shape[0])

        # progress
        if used_batches % 25 == 0:
            print(f"[{used_batches:04d} batches] samples={used_samples} elapsed={time.time()-start:.1f}s")

        for r in resolutions:
            # -------- time_rep (your current) --------
            out_tr = tokenizer.build_time_rep(maps, r=r)
            stats_tr = _compute_token_stats(
                proj_tok=out_tr["proj"],
                const_tok=out_tr["const"],
                full_tok=out_tr["full"],
                pairs_per_batch=int(args.pairs_per_batch),
                gen=gen,
            )
            results["time_rep"].setdefault(str(r), []).append(asdict(stats_tr))

            # -------- spatial_only (Option 2) --------
            out_so = tokenizer.build_spatial_only(maps, r=r)
            stats_so = _compute_token_stats(
                proj_tok=out_so["proj"],
                const_tok=out_so["const"],
                full_tok=out_so["full"],
                pairs_per_batch=int(args.pairs_per_batch),
                gen=gen,
            )
            results["spatial_only"].setdefault(str(r), []).append(asdict(stats_so))

    # -----------------------
    # Reduce lists -> aggregate means (and show distance summaries)
    # -----------------------
    def _aggregate(stats_list: List[dict]) -> dict:
        # aggregate scalar fields by mean; keep distance dicts by aggregating their means
        out = {}
        scalars = ["proj_rms", "const_rms", "full_rms", "within_sample_std", "between_sample_std"]
        dist_fields = [
            "full_pair_cos", "full_pair_l2", "full_shuf_cos", "full_shuf_l2",
            "centered_pair_cos", "centered_pair_l2", "centered_shuf_cos", "centered_shuf_l2",
        ]
        for k in scalars:
            out[k] = float(np.mean([s[k] for s in stats_list]))
        for k in dist_fields:
            # average each statistic over batches
            out[k] = {}
            for stat_name in ["mean", "median", "min", "max"]:
                vals = [s[k][stat_name] for s in stats_list if s[k][stat_name] is not None]
                out[k][stat_name] = float(np.mean(vals)) if vals else None
        return out

    agg = {"time_rep": {}, "spatial_only": {}}
    for mode in ["time_rep", "spatial_only"]:
        for r in resolutions:
            lst = results[mode].get(str(r), [])
            agg[mode][str(r)] = _aggregate(lst) if lst else {}

    # print report
    print("\n==================== CTX DISTANCE REPORT ====================")
    print(f"batches_used={used_batches} samples_used={used_samples}")
    for mode in ["time_rep", "spatial_only"]:
        print(f"\n--- mode: {mode} ---")
        for r in resolutions:
            a = agg[mode][str(r)]
            if not a:
                continue
            snr = a["proj_rms"] / max(a["const_rms"], 1e-12)
            print(f"\n[r={r}]")
            print(f"  proj_rms={a['proj_rms']:.4e}  const_rms={a['const_rms']:.4e}  full_rms={a['full_rms']:.4e}  SNR={snr:.2f}")
            print(f"  within_sample_std={a['within_sample_std']:.4e}  between_sample_std={a['between_sample_std']:.4e}")

            print("  FULL  (ctx_mean_tok distances)")
            print(f"    random-pairs cosine: {a['full_pair_cos']}")
            print(f"    random-pairs l2:     {a['full_pair_l2']}")
            print(f"    shuf-paired cosine:  {a['full_shuf_cos']}")
            print(f"    shuf-paired l2:      {a['full_shuf_l2']}")

            print("  CENTERED = FULL - CONST")
            print(f"    random-pairs cosine: {a['centered_pair_cos']}")
            print(f"    random-pairs l2:     {a['centered_pair_l2']}")
            print(f"    shuf-paired cosine:  {a['centered_shuf_cos']}")
            print(f"    shuf-paired l2:      {a['centered_shuf_l2']}")

    # save
    os.makedirs("runs/cond_ctx_dist", exist_ok=True)
    out_path = os.path.join("runs/cond_ctx_dist", f"ctx_dist_report_{int(time.time())}.json")
    payload = {"raw": results, "agg": agg}
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print("\nSaved report:", out_path)


if __name__ == "__main__":
    main()