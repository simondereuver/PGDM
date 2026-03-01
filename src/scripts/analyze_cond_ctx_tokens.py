# src/analyze_cond_ctx_tokens.py
import os
import time
import json
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.hc_dataloader import load_or_generate_heat_flux, LDMDataset, collate_fn_ldm_T
from src.data.scaling import FluxScaler
from src.diffusion.model_unet import Unet
from src.diffusion.embeddings import SigmaEmbedderSinCos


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


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vae-ckpt", type=str, required=True)
    p.add_argument("--dm-ckpt", type=str, default="", help="Optional: trained DM ckpt to load model weights")
    p.add_argument("--H", type=int, default=128)
    p.add_argument("--W", type=int, default=128)
    p.add_argument("--T", type=int, default=32)
    p.add_argument("--B", type=int, default=4096)
    p.add_argument("--save-every", type=int, default=128)
    p.add_argument("--data-seed", type=int, default=0)

    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--n-batches", type=int, default=128)

    # Must match your training Unet config
    p.add_argument("--in-dim", type=int, default=32)          # 128 -> 64 -> 32
    p.add_argument("--in-ch", type=int, default=64)
    p.add_argument("--out-ch", type=int, default=64)
    p.add_argument("--temb-ch", type=int, default=512)
    p.add_argument("--ctx-dim", type=int, default=128)
    p.add_argument("--cond-map-ch", type=int, default=8)
    p.add_argument("--cond-vec-dim", type=int, default=6)
    p.add_argument("--channels", type=str, default="64,128,128,128")
    p.add_argument("--attn-res", type=str, default="16,8")

    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=str, default="runs/cond_ctx")
    args = p.parse_args()

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    print("Device:", device)

    assert os.path.exists(args.vae_ckpt), f"Missing VAE ckpt: {args.vae_ckpt}"
    vae_ckpt = torch.load(args.vae_ckpt, map_location="cpu", weights_only=False)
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

    channels = [int(x) for x in args.channels.split(",") if x.strip()]
    attn_res = [int(x) for x in args.attn_res.split(",") if x.strip()]

    sig_embed = SigmaEmbedderSinCos(args.temb_ch)
    model = Unet(
        in_dim=int(args.in_dim),
        in_ch=int(args.in_ch),
        out_ch=int(args.out_ch),
        seq_len=int(args.T),
        temb_ch=int(args.temb_ch),
        sig_embed=sig_embed,
        channels=channels,
        attn_resolutions=attn_res,
        num_res_blocks=2,
        dropout=0.0,
        cond_map_channels=int(args.cond_map_ch),
        cond_vec_dim=int(args.cond_vec_dim),
        ctx_dim=int(args.ctx_dim),
    ).to(device)
    model.eval()

    if args.dm_ckpt:
        assert os.path.exists(args.dm_ckpt), f"Missing DM ckpt: {args.dm_ckpt}"
        dm = torch.load(args.dm_ckpt, map_location="cpu", weights_only=False)
        sd = dm.get("state_dict", dm)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        print(f"[DM ckpt] loaded. missing={len(missing)} unexpected={len(unexpected)}")
        if len(missing) > 0:
            print("  missing keys (first 10):", missing[:10])
        if len(unexpected) > 0:
            print("  unexpected keys (first 10):", unexpected[:10])

    # -------- accumulators per resolution ----------
    ctx_res = list(model.ctx_resolutions)  # includes attn res + bottleneck res
    print("[ctx resolutions]", ctx_res)

    acc = {
        r: {
            "n": 0,
            "map_rms_sum": 0.0,
            "map_rms_sumsq": 0.0,
            "ctx_rms_sum": 0.0,
            "ctx_rms_sumsq": 0.0,
            "between_sum": 0.0,   # mean over batches
            "within_sum": 0.0,    # mean over batches
            "snr_sum": 0.0,       # mean over batches
            "const_rms": None,    # scalar
            "time_rms": None,
            "pos_rms": None,
        }
        for r in ctx_res
    }

    t0 = time.time()
    used_batches = 0
    samples_used = 0

    for batch_idx, batch in enumerate(dl):
        if used_batches >= int(args.n_batches):
            break
        used_batches += 1

        _x0, cond = batch
        maps = cond["maps"].to(device, non_blocking=True).float()  # (B,C,H,W)
        B = maps.shape[0]
        samples_used += B

        # build ctx tokens exactly as model uses
        ctx_by_res = model._build_ctx_tokens_from_maps(maps=maps)

        # compute time emb RMS once per batch (same for all r)
        t_ids = torch.arange(int(args.T), device=device)
        t_emb = model.ctx_time_emb(t_ids).float()  # (T, D)
        time_rms = float(t_emb.pow(2).mean().sqrt().item())

        for r in ctx_res:
            mr = F.interpolate(maps, size=(r, r), mode="area")          # (B,C,r,r)
            map_feat = model.cond_map_proj2d(mr).float()                # (B,D,r,r)
            map_rms = map_feat.pow(2).mean(dim=(1, 2, 3)).sqrt()        # (B,)

            pos = model.ctx_pos[str(r)].pos.float()                     # (1,D,1,r,r)
            pos_rms = float(pos.pow(2).mean().sqrt().item())
            const_rms = float((time_rms**2 + pos_rms**2) ** 0.5)

            ctx = ctx_by_res[r].float()                                 # (B, N, D)
            ctx_rms = ctx.pow(2).mean(dim=(1, 2)).sqrt()                # (B,)

            # batch-level variation metrics on final ctx
            ctx_mean = ctx.mean(dim=1)                                  # (B, D)
            between = float(ctx_mean.std(dim=0).mean().item())          # scalar
            within = float(ctx.std(dim=1).mean().item())                # scalar

            # “signal vs constant” ratio (batch mean)
            map_rms_mean = float(map_rms.mean().item())
            snr = float(map_rms_mean / (const_rms + 1e-12))

            a = acc[r]
            a["n"] += int(B)
            a["map_rms_sum"] += float(map_rms.sum().item())
            a["map_rms_sumsq"] += float((map_rms * map_rms).sum().item())
            a["ctx_rms_sum"] += float(ctx_rms.sum().item())
            a["ctx_rms_sumsq"] += float((ctx_rms * ctx_rms).sum().item())
            a["between_sum"] += between
            a["within_sum"] += within
            a["snr_sum"] += snr
            a["time_rms"] = time_rms
            a["pos_rms"] = pos_rms
            a["const_rms"] = const_rms

        if (used_batches % 25) == 0:
            print(f"[{used_batches:04d} batches] samples={samples_used} elapsed={time.time()-t0:.1f}s")

    # -------- report ----------
    report = {
        "batches_used": int(used_batches),
        "samples_used": int(samples_used),
        "ctx_resolutions": ctx_res,
        "vae_scaler": scaler_meta,
        "dm_ckpt": args.dm_ckpt if args.dm_ckpt else None,
        "per_res": {},
    }

    print("\n==================== CTX TOKEN VARIATION REPORT ====================")
    print(f"batches_used={used_batches} samples_used={samples_used}")

    for r in ctx_res:
        a = acc[r]
        n = max(a["n"], 1)
        map_mean = a["map_rms_sum"] / n
        map_var = a["map_rms_sumsq"] / n - map_mean * map_mean
        map_std = float(np.sqrt(max(map_var, 1e-12)))

        ctx_mean = a["ctx_rms_sum"] / n
        ctx_var = a["ctx_rms_sumsq"] / n - ctx_mean * ctx_mean
        ctx_std = float(np.sqrt(max(ctx_var, 1e-12)))

        batches = max(used_batches, 1)
        between = a["between_sum"] / batches
        within = a["within_sum"] / batches
        snr = a["snr_sum"] / batches

        print(f"\n[r={r}]")
        print(f"  map_proj_rms: mean={map_mean:.4e} std={map_std:.4e}")
        print(f"  ctx_token_rms: mean={ctx_mean:.4e} std={ctx_std:.4e}")
        print(f"  time_rms={a['time_rms']:.4e} pos_rms={a['pos_rms']:.4e} const_rms={a['const_rms']:.4e}")
        print(f"  SNR(map/const)={snr:.4e}")
        print(f"  between-sample std (ctx mean over tokens)={between:.4e}")
        print(f"  within-sample std (ctx std over tokens)={within:.4e}")

        report["per_res"][str(r)] = {
            "map_proj_rms_mean": float(map_mean),
            "map_proj_rms_std": float(map_std),
            "ctx_token_rms_mean": float(ctx_mean),
            "ctx_token_rms_std": float(ctx_std),
            "time_rms": float(a["time_rms"]),
            "pos_rms": float(a["pos_rms"]),
            "const_rms": float(a["const_rms"]),
            "snr_map_over_const": float(snr),
            "between_sample_std": float(between),
            "within_sample_std": float(within),
        }

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, f"ctx_report_{int(time.time())}.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved report:", out_path)


if __name__ == "__main__":
    main()