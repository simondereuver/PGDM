# src/sample_latent_diffusion_hc.py
import argparse
import json
import os
from datetime import datetime
from typing import Dict, Optional, Tuple, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.hc_dataloader import load_or_generate_heat_flux, LDMDataset, collate_fn_ldm_T
from src.data.scaling import FluxScaler
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.conditioning import HCCondAdapter
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.diffusion import edm_heun_sampler
from src.corrector.flux_corrector import FluxCorrector3D, FluxCorrectorConfig

# Helpers: checkpoint stuff
def load_scaler_from_vae_ckpt(ckpt: dict) -> Tuple[FluxScaler, dict]:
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

def _ensure_map_nchw(x: torch.Tensor) -> torch.Tensor:
    """
    Ensure conditioning map is (B,1,H,W). Accepts:
      (B,H,W) -> (B,1,H,W)
      (H,W)   -> (1,1,H,W)
      (B,1,H,W) -> unchanged
    """
    if x.ndim == 4:
        return x
    if x.ndim == 3:
        return x.unsqueeze(1)
    if x.ndim == 2:
        return x.unsqueeze(0).unsqueeze(0)
    raise ValueError(f"Unexpected map shape for cond tensor: {tuple(x.shape)}")

def assert_cond_ok(cond: Dict[str, torch.Tensor], *, cond_map_channels: int, cond_vec_dim: int):
    assert "maps" in cond and "vec" in cond, f"cond keys={list(cond.keys())}"
    maps = cond["maps"]
    vec  = cond["vec"]
    assert maps.ndim == 4, maps.shape
    assert vec.ndim == 2, vec.shape
    assert maps.shape[1] == cond_map_channels, (maps.shape, cond_map_channels)
    assert vec.shape[1] == cond_vec_dim, (vec.shape, cond_vec_dim)

# Latent normalization I/O
def make_latent_norm_fns(dm: dict, device: torch.device):
    ln = dm.get("latent_norm", None)
    if ln is None:
        raise KeyError("DM checkpoint missing latent_norm")

    mode = ln.get("mode", "global")
    if mode == "per_channel":
        mean_c = ln["per_channel"]["mean_c"]
        std_c = ln["per_channel"]["std_c"]
        # mean_c/std_c may be numpy arrays (pickle) or lists; convert robustly
        mean_c_t = torch.as_tensor(mean_c, dtype=torch.float32, device=device)
        std_c_t = torch.as_tensor(std_c, dtype=torch.float32, device=device).clamp_min(1e-6)

        def norm(z_raw: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)  # (1,C,1,1,1)
            return (z_raw - mean_c_t.view(view)) / std_c_t.view(view)

        def unnorm(z_n: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * std_c_t.view(view) + mean_c_t.view(view)

        return norm, unnorm, "per_channel"

    # global
    g = ln["global"]
    mean = float(g["mean"])
    std = float(g["std"])
    std = max(std, 1e-6)

    def norm(z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - mean) / std

    def unnorm(z_n: torch.Tensor) -> torch.Tensor:
        return z_n * std + mean

    return norm, unnorm, "global"


def load_dm_state_dict(model: torch.nn.Module, state_dict: dict):
    """Load current DM checkpoints only (strict wrapper/model state dict)."""
    model.load_state_dict(state_dict, strict=True)
    print("[load_state_dict] loaded current EDM model keys")

# Karras sigmas + EDM Heun
def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)  # end at 0
def apply_physical_corrector(
    corrector: FluxCorrector3D | None,
    flux_phys_np: np.ndarray,
    cond: dict,
    device: torch.device,
) -> np.ndarray:
    """
    flux_phys_np: (T, 4, H, W) in physical units
    returns:      (T, 4, H, W) corrected physical flux
    """
    if corrector is None:
        return flux_phys_np

    # corrector expects (B, C, T, H, W)
    flux_t = torch.from_numpy(flux_phys_np).permute(1, 0, 2, 3).unsqueeze(0).to(device)

    cond_corr = {
        "maps": cond["maps"],
        "vec": cond["vec"],
    }

    with torch.no_grad():
        flux_corr_t = corrector(flux_t, cond_corr)

    flux_corr_np = (
        flux_corr_t[0]
        .permute(1, 0, 2, 3)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    return flux_corr_np

# Main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--corrector_ckpt", type=str, default="", help="optional physical-space corrector checkpoint")
    ap.add_argument("--B", type=int, default=4096)
    ap.add_argument("--H", type=int, default=128)
    ap.add_argument("--W", type=int, default=128)
    ap.add_argument("--T", type=int, default=32)

    ap.add_argument("--n", type=int, default=8, help="number of indices to sample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_npz", type=str, default="", help="npz file containing train/val/test source indices")
    ap.add_argument("--split_name", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--sigma_recon", type=float, default=1.0)

    args = ap.parse_args()
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
        # optional physical-space corrector
    corrector = None
    if args.corrector_ckpt:
        ckp = torch.load(args.corrector_ckpt, map_location="cpu", weights_only=False)
        model_cfg = ckp["model_cfg"]
        corrector = FluxCorrector3D(FluxCorrectorConfig(**model_cfg)).to(device)
        corrector.load_state_dict(ckp["state_dict"], strict=True)
        corrector.eval()
        for p in corrector.parameters():
            p.requires_grad_(False)
        print("[corrector] loaded:", args.corrector_ckpt)

    #load DM checkpoint
    dm = torch.load(args.dm_ckpt, map_location="cpu", weights_only=False)

    # output dir
    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("outputs", "dm_samples", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    #load VAE + scaler from VAE ckpt referenced in DM
    vae_ckpt_path = dm["vae_ckpt"]
    vae_raw = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)

    scaler_meta = dm.get("flux_scaler", None)
    if scaler_meta is None:
        # fallback: load from vae checkpoint
        scaler, scaler_meta = load_scaler_from_vae_ckpt(vae_raw)
    else:
        scaler = FluxScaler(
            mode=scaler_meta["flux_transform_mode"],
            scale=float(scaler_meta["flux_scale"]),
            eps=float(scaler_meta["flux_scaler_eps"]),
        )

    vae = VAE3D(latent_dim=64, in_ch=4, out_ch=4, base_ch=32, num_downsamples=2).to(device)
    vae.load_state_dict(vae_raw["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    # ---- dataset (to get GT + cond) ----
    raw_flux, params_list = load_or_generate_heat_flux(
        H=args.H, W=args.W, T=args.T, B=args.B, include_T=False, save_every=1, seed=0
    )

    base_ds = LDMDataset(
        raw_flux=raw_flux[: args.B],
        raw_T=None,
        params_list=params_list[: args.B],
        scaler=scaler,
        T=args.T,
        H=args.H,
        W=args.W,
    )

    # choose indices
    all_idx = np.arange(len(base_ds))# choose indices
    rng = np.random.default_rng(int(args.seed))
    
    if args.split_npz:
        if not os.path.exists(args.split_npz):
            raise FileNotFoundError(f"Split file not found: {args.split_npz}")
    
        zsplit = np.load(args.split_npz)
        if args.split_name not in zsplit:
            raise KeyError(f"Split file {args.split_npz} does not contain key '{args.split_name}'")
    
        split_indices = np.asarray(zsplit[args.split_name], dtype=np.int64)
    
        if len(split_indices) == 0:
            raise ValueError(f"Split '{args.split_name}' is empty in {args.split_npz}")
        if int(args.n) > len(split_indices):
            raise ValueError(
                f"Requested n={args.n}, but split '{args.split_name}' only has {len(split_indices)} samples"
            )
    
        pick = rng.choice(split_indices, size=int(args.n), replace=False).tolist()
        print(f"[split] Sampling {len(pick)} sample(s) from '{args.split_name}' split")
    else:
        all_idx = np.arange(len(base_ds))
        pick = rng.choice(all_idx, size=int(args.n), replace=False).tolist()
        print("[split] No split file provided; sampling from full dataset")

    # build UNet (MUST match training config)
    H_lat = args.H // 4
    W_lat = args.W // 4
    temb_ch = 512
    sig_embed = SigmaEmbedderSinCos(temb_ch)

    unet = Unet(
        in_dim=H_lat,
        in_ch=64,
        out_ch=64,
        seq_len=args.T,
        temb_ch=temb_ch,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=2,
        dropout=0.1,
        cond_map_channels=8,
        # FIX: Unet now requires an explicit conditioning adapter class.
        cond_adapter_cls=HCCondAdapter,
    ).to(device)
    edm_input_dims = tuple(dm.get("edm", {}).get("input_dims", (64, args.T, H_lat, W_lat)))
    model = EDMPrecond(net=unet, input_dims=edm_input_dims).to(device)
    load_dm_state_dict(model=model, state_dict=dm["state_dict"])
    model.eval()

    # latent norm fns (must match training)
    norm_lat, unnorm_lat, norm_mode = make_latent_norm_fns(dm, device)
    print("[latent_norm] mode:", norm_mode)

    # sigmas
    sigma_min = float(dm["schedule"]["sigma_min"])
    sigma_max = float(dm["schedule"]["sigma_max"])
    sigmas_gen = karras_sigmas(sigma_min=sigma_min, sigma_max=sigma_max, steps=int(args.steps), rho=float(args.rho), device=device)
    # FIX: keep schedule metadata consistent with the checkpoint values.

    manifest = {"items": []}

    # helper: get a single sample using the SAME collate_fn as training
    def get_one(idx: int):
        dl = DataLoader(Subset(base_ds, [idx]), batch_size=1, shuffle=False, collate_fn=collate_fn_ldm_T)
        x0_flux_trans, cond = next(iter(dl))
        x0_flux_trans = x0_flux_trans.to(device)
        cond = {k: v.to(device) for k, v in cond.items()}
        assert_cond_ok(cond, cond_map_channels=8, cond_vec_dim=8)
        return x0_flux_trans, cond

    for j, idx in enumerate(pick):
        # FIX: dt_saved must come from the selected sample, not params_list[0].
        dt_saved = float(params_list[idx].get("dt_saved", 1.0))
        x0_flux_trans, cond = get_one(idx)

        # encode GT to latent (raw) then normalize (what UNet was trained on)
        with torch.no_grad():
            mu, logvar = vae.encoder(x0_flux_trans)
            z0_raw = mu.float()  # matches USE_POSTERIOR_LATENTS=False training
        z0 = norm_lat(z0_raw)


        # Generation from pure noise
        xt0 = torch.randn_like(z0) * sigmas_gen[0]
        z_gen = edm_heun_sampler(
            model=model,
            sigmas=sigmas_gen,
            xt=xt0,
            cond=cond,
        )
        z_gen_raw = unnorm_lat(z_gen)

        with torch.no_grad():
            flux_gen_trans = vae.decoder(z_gen_raw).float()
        
        flux_gt_trans_np = x0_flux_trans[0].permute(1, 0, 2, 3).detach().cpu().numpy().astype(np.float32)
        flux_gen_trans_np = flux_gen_trans[0].permute(1, 0, 2, 3).detach().cpu().numpy().astype(np.float32)
        
        # invert scaling back to physical units
        flux_gt_phys_np = scaler.inverse_np(flux_gt_trans_np)
        flux_gen_phys_np = scaler.inverse_np(flux_gen_trans_np)
        flux_gen_phys_corr_np = apply_physical_corrector(
            corrector=corrector,
            flux_phys_np=flux_gen_phys_np,
            cond=cond,
            device=device,
        )
        k_phys_np = cond["orig_k"][0, 0].detach().cpu().numpy().astype(np.float32)
        source_phys_np = (
            cond["orig_spower"][0, 0] * cond["blob_norm"][0, 0]
        ).detach().cpu().numpy().astype(np.float32)
        out_gen = f"gen_idx{idx:05d}_{j:03d}.npz"
        np.savez_compressed(
            os.path.join(args.out_dir, out_gen),
            flux_gt_trans=flux_gt_trans_np,
            flux_pred_trans=flux_gen_trans_np,
            flux_gt_phys=flux_gt_phys_np,
            flux_pred_phys=flux_gen_phys_np,
            flux_pred_phys_corrected=flux_gen_phys_corr_np,
            k=k_phys_np,
            source=source_phys_np,
            real_index=int(idx),
            dt_saved=float(dt_saved),
            mode="gen",
            sigma_max=float(sigma_max),
            steps=int(args.steps),
            rho=float(args.rho),
        )
        print("[save]", os.path.join(args.out_dir, out_gen))
        # FIX: manifest should store the real sigma_max used during sampling.
        manifest["items"].append(
            {"npz": out_gen, "real_index": int(idx), "dt_saved": float(dt_saved), "mode": "gen", "sigma_max": float(sigma_max)}
        )

        #
        # B) Recon sanity test: start from z0 + sigma*eps and denoise sigma->0
        sigma_recon = float(args.sigma_recon)
        sigmas_recon = karras_sigmas(sigma_min=sigma_min, sigma_max=sigma_recon, steps=int(args.steps), rho=float(args.rho), device=device)

        eps = torch.randn_like(z0)
        xt_recon0 = z0 + sigmas_recon[0] * eps

        z_rec = edm_heun_sampler(
            model=model,
            sigmas=sigmas_recon,
            xt=xt_recon0,
            cond=cond,
        )
        z_rec_raw = unnorm_lat(z_rec)

        with torch.no_grad():
            flux_rec_trans = vae.decoder(z_rec_raw).float()

        flux_rec_np = flux_rec_trans[0].permute(1, 0, 2, 3).detach().cpu().numpy().astype(np.float32)

        out_rec = f"recon_idx{idx:05d}_{j:03d}_sig{sigma_recon:g}.npz"
        np.savez_compressed(
            os.path.join(args.out_dir, out_rec),
            #flux_gt=flux_gt_np,
            flux_pred=flux_rec_np,
            real_index=int(idx),
            dt_saved=float(dt_saved),
            mode="recon",
            sigma_used=float(sigma_recon),
            sigma_max=float(sigma_max),
            steps=int(args.steps),
            rho=float(args.rho),
        )
        print("[save]", os.path.join(args.out_dir, out_rec))
        manifest["items"].append(
            {"npz": out_rec, "real_index": int(idx), "dt_saved": float(dt_saved), "mode": "recon", "sigma_used": float(sigma_recon), "sigma_max": float(sigma_max)}
        )

    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("[done] wrote", os.path.join(args.out_dir, "manifest.json"))


if __name__ == "__main__":
    main()