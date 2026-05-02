# src/analyze_cond_ctx_tokens_init.py
import os
import time
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.hc_dataloader import load_or_generate_heat_flux, LDMDataset, collate_fn_ldm_T
from src.data.scaling import FluxScaler


def load_scaler_from_vae_ckpt(ckpt: dict) -> tuple[FluxScaler, dict]:
    if "flux_scale" not in ckpt:
        raise KeyError("VAE checkpoint missing 'flux_scale'")
    flux_scale = float(ckpt["flux_scale"])
    flux_transform_mode = ckpt.get("flux_transform_mode", ckpt.get("flux_scale_mode", "std"))
    flux_transform_mode = str(flux_transform_mode).lower()
    scale_est_mode = ckpt.get("scale_est_mode", ckpt.get("flux_scale_est_mode", "std"))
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


class CtxTokenizer(nn.Module):
    """
    Reproduces your ctx token building (maps -> proj -> +time -> +pos -> flatten),
    WITHOUT needing the full Unet or any trained weights.
    """
    def __init__(self, *, cond_map_channels: int, ctx_dim: int, seq_len: int, ctx_resolutions: list[int]):
        super().__init__()
        self.cond_map_channels = int(cond_map_channels)
        self.ctx_dim = int(ctx_dim)
        self.seq_len = int(seq_len)
        self.ctx_resolutions = sorted(set(int(r) for r in ctx_resolutions))

        self.cond_map_proj2d = nn.Conv2d(self.cond_map_channels, self.ctx_dim, kernel_size=1)

        self.ctx_time_emb = nn.Embedding(self.seq_len, self.ctx_dim)
        nn.init.normal_(self.ctx_time_emb.weight, std=0.02)

        self.ctx_pos = nn.ParameterDict()
        for r in self.ctx_resolutions:
            p = nn.Parameter(torch.zeros(1, self.ctx_dim, 1, r, r))
            nn.init.normal_(p, std=0.02)
            self.ctx_pos[str(r)] = p

    @torch.no_grad()
    def build(self, maps: torch.Tensor) -> dict[int, torch.Tensor]:
        """
        maps: (B,C,H,W)
        returns dict r -> ctx: (B, T*r*r, D)
        also returns intermediate components to compute SNR etc.
        """
        B, C, H, W = maps.shape
        assert C == self.cond_map_channels, (C, self.cond_map_channels)

        out = {}
        for r in self.ctx_resolutions:
            mr = F.interpolate(maps, size=(r, r), mode="area")         # (B,C,r,r)
            proj = self.cond_map_proj2d(mr)                            # (B,D,r,r)
            proj3 = proj[:, :, None].expand(-1, -1, self.seq_len, -1, -1)  # (B,D,T,r,r)

            t_ids = torch.arange(self.seq_len, device=maps.device)
            t_emb = self.ctx_time_emb(t_ids).to(dtype=proj3.dtype)     # (T,D)
            t_emb = t_emb.transpose(0, 1)[None, :, :, None, None]      # (1,D,T,1,1)

            pos = self.ctx_pos[str(r)].to(dtype=proj3.dtype)           # (1,D,1,r,r)

            const = t_emb + pos                                        # (1,D,T,r,r)
            feat = proj3 + const                                       # (B,D,T,r,r)
            ctx = feat.permute(0, 2, 3, 4, 1).reshape(B, self.seq_len * r * r, self.ctx_dim)  # (B,N,D)

            out[r] = {
                "ctx": ctx,
                "proj3": proj3,
                "const": const,
                "t_emb": t_emb,
                "pos": pos,
            }
        return out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vae-ckpt", type=str, required=True)

    p.add_argument("--H", type=int, default=128)
    p.add_argument("--W", type=int, default=128)
    p.add_argument("--T", type=int, default=32)
    p.add_argument("--B", type=int, default=4096)
    p.add_argument("--save-every", type=int, default=128)
    p.add_argument("--data-seed", type=int, default=0)

    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--n-batches", type=int, default=128)

    p.add_argument("--cond-map-ch", type=int, default=8)
    p.add_argument("--ctx-dim", type=int, default=128)
    p.add_argument("--ctx-res", type=str, default="16,8,4")

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=str, default="runs/cond_ctx")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print("Device:", device)

    assert os.path.exists(args.vae_ckpt), f"Missing VAE ckpt: {args.vae_ckpt}"
    vae_ckpt = torch.load(args.vae_ckpt, map_location="cpu")
    scaler, scaler_meta = load_scaler_from_vae_ckpt(vae_ckpt)
    print("[VAE ckpt scaler]", scaler_meta)

    raw_flux, params_list = load_or_generate_heat_flux(
        H=args.H, W=args.W, T=args.T, B=args.B,
        include_T=False,
        save_every=int(args.save_every),
        seed=int(args.data_seed),
    )

    ds = LDMDataset(
        raw_flux=raw_flux,
        raw_T=None,
        params_list=params_list,
        scaler=scaler,
        T=args.T, H=args.H, W=args.W,
    )

    dl = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=True,
        num_workers=int(args.num_workers),
        pin_memory=True,
        drop_last=True,
        persistent_workers=(int(args.num_workers) > 0),
        prefetch_factor=4 if int(args.num_workers) > 0 else None,
        collate_fn=collate_fn_ldm_T,
    )

    ctx_res = [int(x) for x in args.ctx_res.split(",") if x.strip()]
    tok = CtxTokenizer(cond_map_channels=int(args.cond_map_ch), ctx_dim=int(args.ctx_dim), seq_len=int(args.T), ctx_resolutions=ctx_res).to(device)
    tok.eval()

    acc = {r: {"batches": 0, "n": 0,
               "proj_rms_sum": 0.0, "proj_rms_sumsq": 0.0,
               "const_rms_sum": 0.0, "const_rms_sumsq": 0.0,
               "ctx_rms_sum": 0.0, "ctx_rms_sumsq": 0.0,
               "snr_sum": 0.0,
               "between_sum": 0.0,
               "within_sum": 0.0}
           for r in ctx_res}

    t0 = time.time()
    used_batches = 0
    samples_used = 0

    for batch in dl:
        if used_batches >= int(args.n_batches):
            break
        used_batches += 1

        _x0, cond = batch
        maps = cond["maps"].to(device, non_blocking=True).float()  # (B,C,H,W)
        B = maps.shape[0]
        samples_used += B

        built = tok.build(maps)

        for r in ctx_res:
            ctx = built[r]["ctx"].float()      # (B,N,D)
            proj3 = built[r]["proj3"].float()  # (B,D,T,r,r)
            const = built[r]["const"].float()  # (1,D,T,r,r)

            proj_rms = proj3.pow(2).mean(dim=(1, 2, 3, 4)).sqrt()            # (B,)
            const_rms = const.pow(2).mean().sqrt().expand_as(proj_rms)       # (B,)
            ctx_rms = ctx.pow(2).mean(dim=(1, 2)).sqrt()                      # (B,)

            # variation that the model actually sees:
            ctx_mean_tok = ctx.mean(dim=1)                                   # (B,D)
            between = float(ctx_mean_tok.std(dim=0).mean().item())
            within = float(ctx.std(dim=1).mean().item())

            snr = float((proj_rms.mean() / (const_rms.mean() + 1e-12)).item())

            a = acc[r]
            a["batches"] += 1
            a["n"] += int(B)
            a["proj_rms_sum"] += float(proj_rms.sum().item())
            a["proj_rms_sumsq"] += float((proj_rms * proj_rms).sum().item())
            a["const_rms_sum"] += float(const_rms.sum().item())
            a["const_rms_sumsq"] += float((const_rms * const_rms).sum().item())
            a["ctx_rms_sum"] += float(ctx_rms.sum().item())
            a["ctx_rms_sumsq"] += float((ctx_rms * ctx_rms).sum().item())
            a["snr_sum"] += snr
            a["between_sum"] += between
            a["within_sum"] += within

        if (used_batches % 25) == 0:
            print(f"[{used_batches:04d} batches] samples={samples_used} elapsed={time.time()-t0:.1f}s")

    print("\n==================== CTX TOKENIZER (INIT) REPORT ====================")
    print(f"batches_used={used_batches} samples_used={samples_used}")

    report = {
        "batches_used": int(used_batches),
        "samples_used": int(samples_used),
        "vae_scaler": scaler_meta,
        "ctx_resolutions": ctx_res,
        "per_res": {},
    }

    for r in ctx_res:
        a = acc[r]
        n = max(a["n"], 1)
        batches = max(a["batches"], 1)

        def mean_std(sum_, sumsq_):
            m = sum_ / n
            v = sumsq_ / n - m * m
            s = float(np.sqrt(max(v, 1e-12)))
            return float(m), float(s)

        proj_m, proj_s = mean_std(a["proj_rms_sum"], a["proj_rms_sumsq"])
        const_m, const_s = mean_std(a["const_rms_sum"], a["const_rms_sumsq"])
        ctx_m, ctx_s = mean_std(a["ctx_rms_sum"], a["ctx_rms_sumsq"])

        snr = a["snr_sum"] / batches
        between = a["between_sum"] / batches
        within = a["within_sum"] / batches

        print(f"\n[r={r}]")
        print(f"  proj_rms(mean±std)  = {proj_m:.4e} ± {proj_s:.4e}")
        print(f"  const_rms(mean±std) = {const_m:.4e} ± {const_s:.4e}")
        print(f"  ctx_rms(mean±std)   = {ctx_m:.4e} ± {ctx_s:.4e}")
        print(f"  SNR(proj/const)     = {snr:.4e}")
        print(f"  between_sample_std  = {between:.4e}   (std of token-mean across samples)")
        print(f"  within_sample_std   = {within:.4e}    (avg std over tokens)")

        report["per_res"][str(r)] = {
            "proj_rms_mean": proj_m, "proj_rms_std": proj_s,
            "const_rms_mean": const_m, "const_rms_std": const_s,
            "ctx_rms_mean": ctx_m, "ctx_rms_std": ctx_s,
            "snr_proj_over_const": float(snr),
            "between_sample_std": float(between),
            "within_sample_std": float(within),
        }

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"ctx_init_report_{int(time.time())}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved report:", out_path)


if __name__ == "__main__":
    main()