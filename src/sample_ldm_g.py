import argparse
import json
import os
from datetime import datetime
from typing import Dict, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.gravity_dataloader import (
    load_or_generate_gravity_potential,
    GravityLDMDataset,
    collate_fn_gravity,
)
from src.data.gravity_scaling import PotentialScaler
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.diffusion import edm_heun_sampler
from src.corrector.potential_corrector import PotentialCorrector3D, PotentialCorrectorConfig


# ---------------------------------------------------------------------
# Helpers: scaler / checkpoint stuff
# ---------------------------------------------------------------------

def load_potential_scaler_from_ckpt(ckpt: dict) -> Tuple[PotentialScaler, dict]:
    """
    Works with either:
      - gravity DM ckpt containing "potential_scaler"
      - gravity VAE ckpt containing scaler metadata at top level
    """
    try:
        scaler = PotentialScaler.from_state_dict(ckpt)
        meta = scaler.state_dict() if hasattr(scaler, "state_dict") else {}
        return scaler, meta
    except Exception:
        if "potential_scaler" not in ckpt:
            raise
        scaler = PotentialScaler.from_state_dict(ckpt["potential_scaler"])
        meta = ckpt["potential_scaler"]
        return scaler, meta


def assert_cond_ok(cond: Dict[str, torch.Tensor], *, cond_map_channels: int, cond_vec_dim: int):
    assert "maps" in cond and "vec" in cond, f"cond keys={list(cond.keys())}"
    maps = cond["maps"]
    vec = cond["vec"]
    assert maps.ndim == 4, maps.shape
    assert vec.ndim == 2, vec.shape
    assert maps.shape[1] == cond_map_channels, (maps.shape, cond_map_channels)
    assert vec.shape[1] == cond_vec_dim, (vec.shape, cond_vec_dim)


def make_latent_norm_fns(dm: dict, device: torch.device):
    ln = dm.get("latent_norm", None)
    if ln is None:
        raise KeyError("DM checkpoint missing latent_norm")

    mode = ln.get("mode", "global")
    if mode == "per_channel":
        mean_c = ln["per_channel"]["mean_c"]
        std_c = ln["per_channel"]["std_c"]

        mean_c_t = torch.as_tensor(mean_c, dtype=torch.float32, device=device)
        std_c_t = torch.as_tensor(std_c, dtype=torch.float32, device=device).clamp_min(1e-6)

        def norm(z_raw: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)
            return (z_raw - mean_c_t.view(view)) / std_c_t.view(view)

        def unnorm(z_n: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * std_c_t.view(view) + mean_c_t.view(view)

        return norm, unnorm, "per_channel"

    g = ln["global"]
    mean = float(g["mean"])
    std = max(float(g["std"]), 1e-6)

    def norm(z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - mean) / std

    def unnorm(z_n: torch.Tensor) -> torch.Tensor:
        return z_n * std + mean

    return norm, unnorm, "global"


def load_dm_state_dict(model: torch.nn.Module, state_dict: dict):
    model.load_state_dict(state_dict, strict=True)
    print("[load_state_dict] loaded current EDM model keys")


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def apply_physical_corrector(
    corrector: PotentialCorrector3D | None,
    phi_phys_np: np.ndarray,
    cond: dict,
    device: torch.device,
) -> np.ndarray:
    """
    phi_phys_np: (T, 1, H, W) in physical units
    returns:     (T, 1, H, W) corrected physical potential
    """
    if corrector is None:
        return phi_phys_np

    # corrector expects (B, C, T, H, W)
    phi_t = torch.from_numpy(phi_phys_np).permute(1, 0, 2, 3).unsqueeze(0).to(device)

    cond_corr = {
        "maps": cond["maps"],
        "vec": cond["vec"],
    }

    with torch.no_grad():
        phi_corr_t = corrector(phi_t, cond_corr)

    phi_corr_np = (
        phi_corr_t[0]
        .permute(1, 0, 2, 3)
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    return phi_corr_np


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--corrector_ckpt", type=str, default="", help="optional physical-space gravity corrector ckpt")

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

    # -----------------------------------------------------------------
    # Load DM checkpoint first so we can inherit H/W/T and split info
    # -----------------------------------------------------------------
    dm = torch.load(args.dm_ckpt, map_location="cpu", weights_only=False)

    H = int(dm.get("H", args.H))
    W = int(dm.get("W", args.W))
    T = int(dm.get("T", args.T))

    if (H, W, T) != (args.H, args.W, args.T):
        print(f"[info] Using H/W/T from DM ckpt: H={H} W={W} T={T}")

    # -----------------------------------------------------------------
    # Optional physical-space corrector
    # -----------------------------------------------------------------
    corrector = None
    if args.corrector_ckpt:
        ckp = torch.load(args.corrector_ckpt, map_location="cpu", weights_only=False)
        model_cfg = ckp["model_cfg"]
        corrector = PotentialCorrector3D(PotentialCorrectorConfig(**model_cfg)).to(device)
        corrector.load_state_dict(ckp["state_dict"], strict=True)
        corrector.eval()
        for p in corrector.parameters():
            p.requires_grad_(False)
        print("[corrector] loaded:", args.corrector_ckpt)

    # -----------------------------------------------------------------
    # Output dir
    # -----------------------------------------------------------------
    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("outputs", "dm_gravity_samples", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    # -----------------------------------------------------------------
    # Load VAE + scaler
    # -----------------------------------------------------------------
    vae_ckpt_path = dm["vae_ckpt"]
    vae_raw = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)

    scaler_meta = dm.get("potential_scaler", None)
    if scaler_meta is None:
        scaler, scaler_meta = load_potential_scaler_from_ckpt(vae_raw)
    else:
        scaler, scaler_meta = load_potential_scaler_from_ckpt(dm)

    vae = VAE3D(latent_dim=64, in_ch=1, out_ch=1, base_ch=32, num_downsamples=2).to(device)
    vae.load_state_dict(vae_raw["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    # -----------------------------------------------------------------
    # Dataset source size:
    # if sampling from a saved split, use the exact source size from DM ckpt
    # -----------------------------------------------------------------
    split_npz = args.split_npz.strip()
    if not split_npz:
        split_npz = str(dm.get("split", {}).get("path", "")).strip()
        if split_npz and os.path.exists(split_npz):
            print("[split] using split path from DM ckpt:", split_npz)

    if split_npz:
        B_source = int(dm.get("split", {}).get("n", args.B))
    else:
        B_source = int(args.B)

    raw_phi, raw_rho, params_list = load_or_generate_gravity_potential(
        H=H,
        W=W,
        T=T,
        B=B_source,
        include_rho=True,
        seed=0,
        generation_chunk_size=32,
    )

    base_ds = GravityLDMDataset(
        raw_phi=raw_phi[:B_source],
        raw_rho=raw_rho[:B_source],
        params_list=params_list[:B_source],
        scaler=scaler,
        T=T,
        H=H,
        W=W,
    )

    # -----------------------------------------------------------------
    # Choose indices
    # -----------------------------------------------------------------
    rng = np.random.default_rng(int(args.seed))

    if split_npz:
        if not os.path.exists(split_npz):
            raise FileNotFoundError(f"Split file not found: {split_npz}")

        zsplit = np.load(split_npz)
        if args.split_name not in zsplit:
            raise KeyError(f"Split file {split_npz} does not contain key '{args.split_name}'")

        split_indices = np.asarray(zsplit[args.split_name], dtype=np.int64)

        if len(split_indices) == 0:
            raise ValueError(f"Split '{args.split_name}' is empty in {split_npz}")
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

    # -----------------------------------------------------------------
    # Build UNet (must match gravity training config)
    # -----------------------------------------------------------------
    H_lat = H // 4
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
        cond_vec_dim=10,
    ).to(device)

    edm_input_dims = tuple(dm.get("edm", {}).get("input_dims", (64, T, H_lat, W_lat)))
    model = EDMPrecond(net=unet, input_dims=edm_input_dims).to(device)
    load_dm_state_dict(model=model, state_dict=dm["state_dict"])
    model.eval()

    # -----------------------------------------------------------------
    # Latent norm fns
    # -----------------------------------------------------------------
    norm_lat, unnorm_lat, norm_mode = make_latent_norm_fns(dm, device)
    print("[latent_norm] mode:", norm_mode)

    sigma_min = float(dm["schedule"]["sigma_min"])
    sigma_max = float(dm["schedule"]["sigma_max"])
    sigmas_gen = karras_sigmas(
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        steps=int(args.steps),
        rho=float(args.rho),
        device=device,
    )

    manifest = {"items": []}

    def get_one(idx: int):
        dl = DataLoader(
            Subset(base_ds, [idx]),
            batch_size=1,
            shuffle=False,
            collate_fn=collate_fn_gravity,
        )
        x0_phi_trans, cond, rho_gt = next(iter(dl))
        x0_phi_trans = x0_phi_trans.to(device)
        rho_gt = rho_gt.to(device)
        cond = {k: v.to(device) for k, v in cond.items()}
        assert_cond_ok(cond, cond_map_channels=8, cond_vec_dim=10)
        return x0_phi_trans, cond, rho_gt

    for j, idx in enumerate(pick):
        x0_phi_trans, cond, rho_gt = get_one(idx)

        # -------------------------------------------------------------
        # encode GT to latent (raw) then normalize
        # -------------------------------------------------------------
        with torch.no_grad():
            mu, logvar = vae.encoder(x0_phi_trans)
            z0_raw = mu.float()
        z0 = norm_lat(z0_raw)

        # -------------------------------------------------------------
        # A) generation from pure noise
        # -------------------------------------------------------------
        xt0 = torch.randn_like(z0) * sigmas_gen[0]
        z_gen = edm_heun_sampler(
            model=model,
            sigmas=sigmas_gen,
            xt=xt0,
            cond=cond,
        )
        z_gen_raw = unnorm_lat(z_gen)

        with torch.no_grad():
            phi_gen_trans = vae.decoder(z_gen_raw).float()

        phi_gt_trans_np = (
            x0_phi_trans[0]
            .permute(1, 0, 2, 3)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )  # (T,1,H,W)

        phi_gen_trans_np = (
            phi_gen_trans[0]
            .permute(1, 0, 2, 3)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )  # (T,1,H,W)

        # invert scaling back to physical units
        phi_gt_phys_np = scaler.inverse_np(phi_gt_trans_np)
        phi_gen_phys_np = scaler.inverse_np(phi_gen_trans_np)

        phi_gen_phys_corr_np = apply_physical_corrector(
            corrector=corrector,
            phi_phys_np=phi_gen_phys_np,
            cond=cond,
            device=device,
        )

        rho_gt_np = (
            rho_gt[0]
            .permute(1, 0, 2, 3)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )  # (T,1,H,W)

        masses_np = cond["masses"][0].detach().cpu().numpy().astype(np.float32)
        init_pos_np = cond["init_pos"][0].detach().cpu().numpy().astype(np.float32)
        init_vel_np = cond["init_vel"][0].detach().cpu().numpy().astype(np.float32)
        rho0_np = cond["orig_rho0"][0, 0].detach().cpu().numpy().astype(np.float32)
        phi0_np = cond["orig_phi0"][0, 0].detach().cpu().numpy().astype(np.float32)

        # from params_list: useful if you later do symbolic regression on trajectories
        positions_gt_np = np.asarray(params_list[idx]["_positions"], dtype=np.float32)   # (T,2,2)
        velocities_gt_np = np.asarray(params_list[idx]["_velocities"], dtype=np.float32) # (T,2,2)

        out_gen = f"gen_idx{idx:05d}_{j:03d}.npz"
        np.savez_compressed(
            os.path.join(args.out_dir, out_gen),
            phi_gt_trans=phi_gt_trans_np,
            phi_pred_trans=phi_gen_trans_np,
            phi_gt_phys=phi_gt_phys_np,
            phi_pred_phys=phi_gen_phys_np,
            phi_pred_phys_corrected=phi_gen_phys_corr_np,
            rho_gt_phys=rho_gt_np,
            rho0=rho0_np,
            phi0=phi0_np,
            masses=masses_np,
            init_pos=init_pos_np,
            init_vel=init_vel_np,
            positions_gt=positions_gt_np,
            velocities_gt=velocities_gt_np,
            real_index=int(idx),
            mode="gen",
            sigma_max=float(sigma_max),
            steps=int(args.steps),
            rho=float(args.rho),
            H=int(H),
            W=int(W),
            T=int(T),
        )
        print("[save]", os.path.join(args.out_dir, out_gen))
        manifest["items"].append(
            {
                "npz": out_gen,
                "real_index": int(idx),
                "mode": "gen",
                "sigma_max": float(sigma_max),
                "steps": int(args.steps),
                "rho": float(args.rho),
            }
        )

        # -------------------------------------------------------------
        # B) recon sanity test: start from z0 + sigma*eps and denoise
        # -------------------------------------------------------------
        sigma_recon = float(args.sigma_recon)
        sigmas_recon = karras_sigmas(
            sigma_min=sigma_min,
            sigma_max=sigma_recon,
            steps=int(args.steps),
            rho=float(args.rho),
            device=device,
        )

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
            phi_rec_trans = vae.decoder(z_rec_raw).float()

        phi_rec_trans_np = (
            phi_rec_trans[0]
            .permute(1, 0, 2, 3)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )
        phi_rec_phys_np = scaler.inverse_np(phi_rec_trans_np)

        phi_rec_phys_corr_np = apply_physical_corrector(
            corrector=corrector,
            phi_phys_np=phi_rec_phys_np,
            cond=cond,
            device=device,
        )

        out_rec = f"recon_idx{idx:05d}_{j:03d}_sig{sigma_recon:g}.npz"
        np.savez_compressed(
            os.path.join(args.out_dir, out_rec),
            phi_gt_trans=phi_gt_trans_np,
            phi_pred_trans=phi_rec_trans_np,
            phi_gt_phys=phi_gt_phys_np,
            phi_pred_phys=phi_rec_phys_np,
            phi_pred_phys_corrected=phi_rec_phys_corr_np,
            rho_gt_phys=rho_gt_np,
            rho0=rho0_np,
            phi0=phi0_np,
            masses=masses_np,
            init_pos=init_pos_np,
            init_vel=init_vel_np,
            positions_gt=positions_gt_np,
            velocities_gt=velocities_gt_np,
            real_index=int(idx),
            mode="recon",
            sigma_used=float(sigma_recon),
            sigma_max=float(sigma_max),
            steps=int(args.steps),
            rho=float(args.rho),
            H=int(H),
            W=int(W),
            T=int(T),
        )
        print("[save]", os.path.join(args.out_dir, out_rec))
        manifest["items"].append(
            {
                "npz": out_rec,
                "real_index": int(idx),
                "mode": "recon",
                "sigma_used": float(sigma_recon),
                "sigma_max": float(sigma_max),
                "steps": int(args.steps),
                "rho": float(args.rho),
            }
        )

    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("[done] wrote", os.path.join(args.out_dir, "manifest.json"))


if __name__ == "__main__":
    main()