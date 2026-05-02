from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Dict, Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.gravity_dataloader import (
    GravityLDMDataset,
    collate_fn_gravity,
    load_or_generate_gravity_potential,
)
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.diffusion import edm_heun_sampler
from src.corrector.trajectory_corrector import (
    PotentialSequenceCorrector,
    PotentialSequenceCorrectorConfig,
    softargmin_positions_from_phi,
    fit_constant_velocity_torch,
    render_single_mass_potential_torch,
)


def move_cond_to_device(cond: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in cond.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def assert_cond_ok(cond: Dict[str, Any], *, cond_map_channels: int, cond_vec_dim: int):
    assert "vec" in cond, f"cond keys={list(cond.keys())}"
    vec = cond["vec"]
    assert torch.is_tensor(vec), f"cond['vec'] must be a tensor, got {type(vec)}"
    assert vec.ndim == 2, vec.shape
    assert vec.shape[1] == cond_vec_dim, (vec.shape, cond_vec_dim)

    if cond_map_channels > 0:
        assert "maps" in cond, f"cond keys={list(cond.keys())}"
        maps = cond["maps"]
        assert torch.is_tensor(maps), f"cond['maps'] must be a tensor when cond_map_channels>0, got {type(maps)}"
        assert maps.ndim == 4, maps.shape
        assert maps.shape[1] == cond_map_channels, (maps.shape, cond_map_channels)
    else:
        if "maps" in cond:
            maps = cond["maps"]
            assert maps is None or torch.is_tensor(maps), f"Unexpected cond['maps'] type: {type(maps)}"


def maybe_unnorm_phi(
    phi_seq: torch.Tensor,
    cond: dict[str, Any] | None = None,
    phi_norm_cfg: dict | None = None,
) -> torch.Tensor:
    """
    phi_seq: (B,1,T,H,W) in model space
    returns: (B,1,T,H,W) in physical-space potential units
    """
    if cond is not None:
        mu_t = cond.get("phi_norm_mu", None)
        std_t = cond.get("phi_norm_std", None)
        if torch.is_tensor(mu_t) and torch.is_tensor(std_t):
            mu = mu_t.float().view(-1, 1, 1, 1, 1)
            std = std_t.float().view(-1, 1, 1, 1, 1).clamp_min(1e-6)
            return phi_seq * std + mu

    if phi_norm_cfg is not None and str(phi_norm_cfg.get("mode", "none")).lower() == "global_fixed":
        mu = float(phi_norm_cfg["mu"])
        std = max(float(phi_norm_cfg["std"]), 1e-6)
        return phi_seq * std + mu

    return phi_seq


def make_latent_norm_fns(dm: dict, device: torch.device):
    ln = dm.get("latent_norm", None)
    if ln is None:
        raise KeyError("DM checkpoint missing latent_norm")

    mode = str(ln.get("mode", "global")).lower()
    if mode == "per_channel":
        mean_c_t = torch.as_tensor(ln["per_channel"]["mean_c"], dtype=torch.float32, device=device)
        std_c_t = torch.as_tensor(ln["per_channel"]["std_c"], dtype=torch.float32, device=device).clamp_min(1e-6)

        def norm(z_raw: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)
            return (z_raw - mean_c_t.view(view)) / std_c_t.view(view)

        def unnorm(z_n: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * std_c_t.view(view) + mean_c_t.view(view)

        return norm, unnorm, "per_channel"

    mean = float(ln["global"]["mean"])
    std = max(float(ln["global"]["std"]), 1e-6)

    def norm(z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - mean) / std

    def unnorm(z_n: torch.Tensor) -> torch.Tensor:
        return z_n * std + mean

    return norm, unnorm, "global"


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def inverse_fit_single_mass_known_mass(
    phi_seq: torch.Tensor,
    *,
    mass: torch.Tensor,
    dt_saved: torch.Tensor,
    softening: torch.Tensor,
    dx: float,
    G: float,
    beta: float,
) -> dict[str, torch.Tensor]:
    if phi_seq.ndim != 5 or phi_seq.shape[1] != 1:
        raise ValueError(f"phi_seq must be (B,1,T,H,W), got {tuple(phi_seq.shape)}")

    B, _, T, H, W = phi_seq.shape
    positions_raw = softargmin_positions_from_phi(phi_seq.float(), dx=float(dx), beta=float(beta))
    init_pos, velocity, positions_fit = fit_constant_velocity_torch(positions_raw, dt_saved=dt_saved.float())
    phi_fit, positions_fit_render = render_single_mass_potential_torch(
        mass=mass.float().reshape(B),
        init_pos=init_pos,
        velocity=velocity,
        T=int(T),
        H=int(H),
        W=int(W),
        dx=float(dx),
        dt_saved=dt_saved.float(),
        G=float(G),
        softening=softening.float(),
    )
    return {
        "positions_raw": positions_raw,
        "init_pos": init_pos,
        "velocity": velocity,
        "positions_fit": positions_fit_render,
        "mass": mass.float().reshape(B),
        "phi_fit": phi_fit,
    }


def build_dm(dm_ckpt_path: str, device: torch.device):
    dm = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)
    assert dm.get("data_kind") == "single_mass_potential", "DM checkpoint is not a single-mass potential model"

    input_dims = tuple(dm["edm"]["input_dims"])
    latent_dim = int(input_dims[0])
    T = int(dm["T"])
    H_lat = int(input_dims[2])

    cond_map_channels = int(dm["cond"]["map_channels"])
    cond_vec_dim = int(dm["cond"]["vec_dim"])

    sig_embed = SigmaEmbedderSinCos(512)
    unet = Unet(
        in_dim=H_lat,
        in_ch=latent_dim,
        out_ch=latent_dim,
        seq_len=T,
        temb_ch=512,
        sig_embed=sig_embed,
        channels=[64, 128, 128, 128],
        attn_resolutions=[16, 8],
        num_res_blocks=2,
        dropout=0.0,
        cond_map_channels=cond_map_channels,
        cond_vec_dim=cond_vec_dim,
    ).to(device)

    model = EDMPrecond(net=unet, input_dims=input_dims).to(device)
    model.load_state_dict(dm["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, dm


def build_vae(vae_ckpt_path: str, device: torch.device):
    ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt.get("data_kind") == "single_mass_potential", "VAE checkpoint is not a single-mass potential model"

    vae = VAE3D(
        latent_dim=int(ckpt["latent_dim"]),
        in_ch=int(ckpt["in_ch"]),
        out_ch=int(ckpt["out_ch"]),
        base_ch=int(ckpt["base_ch"]),
        num_downsamples=int(ckpt["num_downsamples"]),
    ).to(device)
    vae.load_state_dict(ckpt["state_dict"])
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    return vae, ckpt


def build_potential_corrector(corrector_ckpt_path: str, device: torch.device):
    ckpt = torch.load(corrector_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt.get("data_kind") in {
        "single_mass_potential_corrector_flux_style",
        "single_mass_potential_corrector",
    }, "Corrector checkpoint is not a single-mass potential corrector"
    model = PotentialSequenceCorrector(PotentialSequenceCorrectorConfig(**ckpt["model_cfg"])).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--corrector_ckpt", type=str, default="")
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--B", type=int, default=4096)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split_npz", type=str, default="")
    ap.add_argument("--split_name", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--sigma_recon", type=float, default=1.0)
    ap.add_argument("--save_recon", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    model, dm = build_dm(args.dm_ckpt, device)
    vae, _ = build_vae(dm["vae_ckpt"], device)

    potential_corrector = None
    corr_beta = 12.0
    if args.corrector_ckpt:
        potential_corrector, corr_ckpt = build_potential_corrector(args.corrector_ckpt, device)
        corr_beta = float(corr_ckpt.get("softargmin_beta", getattr(potential_corrector.cfg, "softargmin_beta", 12.0)))
        print("[potential_corrector] loaded:", args.corrector_ckpt)

    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])
    input_dims = tuple(dm["edm"]["input_dims"])
    cond_map_channels = int(dm["cond"]["map_channels"])
    cond_vec_dim = int(dm["cond"]["vec_dim"])

    phi_norm_cfg = dm.get("phi_norm", {"mode": "none"})
    phi_norm_mode = str(phi_norm_cfg.get("mode", "none")).lower()
    phi_norm_eps = float(phi_norm_cfg.get("eps", 1e-6))
    phi_mu = float(phi_norm_cfg["mu"]) if "mu" in phi_norm_cfg else None
    phi_std = float(phi_norm_cfg["std"]) if "std" in phi_norm_cfg else None

    if phi_norm_mode == "global_fixed":
        print(f"[phi_norm] mode=global_fixed mu={phi_mu:+.6e} std={phi_std:.6e}")
    else:
        print(f"[phi_norm] mode={phi_norm_mode} eps={phi_norm_eps:.1e}")

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("outputs", "dm_single_mass_potential_poisson_style", run_id)
    os.makedirs(args.out_dir, exist_ok=True)

    split_npz = args.split_npz.strip() or str(dm.get("split", {}).get("path", "")).strip()
    if split_npz and os.path.exists(split_npz):
        print("[split] using split path:", split_npz)

    B_source = int(dm.get("split", {}).get("n", args.B)) if split_npz else int(args.B)
    raw_maps, raw_positions, params_list = load_or_generate_gravity_potential(
        H=H,
        W=W,
        T=T,
        B=B_source,
        include_positions=True,
        seed=0,
        generation_chunk_size=32,
    )

    base_ds = GravityLDMDataset(
        raw_maps=raw_maps[:B_source],
        raw_positions=raw_positions[:B_source],
        params_list=params_list[:B_source],
        T=T,
        H=H,
        W=W,
        normalize_mode=phi_norm_mode,
        phi_norm_eps=phi_norm_eps,
        global_phi_mu=phi_mu,
        global_phi_std=phi_std,
    )

    rng = np.random.default_rng(int(args.seed))
    if split_npz:
        if not os.path.exists(split_npz):
            raise FileNotFoundError(f"Split file not found: {split_npz}")
        zsplit = np.load(split_npz)
        split_indices = np.asarray(zsplit[args.split_name], dtype=np.int64)
        if len(split_indices) == 0:
            raise ValueError(f"Split '{args.split_name}' is empty in {split_npz}")
        if int(args.n) > len(split_indices):
            raise ValueError(f"Requested n={args.n}, but split '{args.split_name}' only has {len(split_indices)} samples")
        pick = rng.choice(split_indices, size=int(args.n), replace=False).tolist()
    else:
        all_idx = np.arange(len(base_ds))
        pick = rng.choice(all_idx, size=int(args.n), replace=False).tolist()

    sample_ds = Subset(base_ds, pick)
    dl = DataLoader(
        sample_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        persistent_workers=(int(args.num_workers) > 0),
        prefetch_factor=4 if int(args.num_workers) > 0 else None,
        collate_fn=collate_fn_gravity,
    )

    norm_lat, unnorm_lat, norm_mode = make_latent_norm_fns(dm, device)
    print("[latent_norm] mode:", norm_mode)

    sigmas_gen = karras_sigmas(
        sigma_min=float(dm["schedule"]["sigma_min"]),
        sigma_max=float(dm["schedule"]["sigma_max"]),
        steps=int(args.steps),
        rho=float(args.rho),
        device=device,
    )

    manifest: dict[str, Any] = {"items": []}
    cursor = 0

    with torch.no_grad():
        for batch in dl:
            x0_maps, cond, positions_gt = batch
            bsz = x0_maps.shape[0]

            x0_maps = x0_maps.to(device, non_blocking=True)
            positions_gt = positions_gt.to(device, non_blocking=True)
            cond = move_cond_to_device(cond, device)
            assert_cond_ok(cond, cond_map_channels=cond_map_channels, cond_vec_dim=cond_vec_dim)

            mu, _ = vae.encoder(x0_maps)
            z0 = norm_lat(mu.float())

            xt0 = torch.randn((bsz,) + input_dims, device=device, dtype=z0.dtype) * sigmas_gen[0]
            z_gen = edm_heun_sampler(model=model, sigmas=sigmas_gen, xt=xt0, cond=cond)
            phi_gen_model = vae.decoder(unnorm_lat(z_gen)).float()
            phi_gen = maybe_unnorm_phi(phi_gen_model, cond=cond, phi_norm_cfg=phi_norm_cfg).float()

            phi_gt_phys = maybe_unnorm_phi(x0_maps, cond=cond, phi_norm_cfg=phi_norm_cfg).float()
            cond_maps_phys = torch.stack(
                [phi_gt_phys[:, 0, 0], phi_gt_phys[:, 0, 1]],
                dim=1,
            ).float()

            fit_raw = inverse_fit_single_mass_known_mass(
                phi_gen,
                mass=cond["mass"].float().reshape(bsz),
                dt_saved=cond["dt_saved"].float(),
                softening=cond["softening"].float(),
                dx=float(params_list[pick[cursor]]["dx"]),
                G=float(params_list[pick[cursor]].get("G", 1.0)),
                beta=float(corr_beta),
            )

            if potential_corrector is not None:
                phi_corr = potential_corrector(phi_gen, {"maps": cond_maps_phys, "vec": cond["vec"]}).float()
                fit_corr = inverse_fit_single_mass_known_mass(
                    phi_corr,
                    mass=cond["mass"].float().reshape(bsz),
                    dt_saved=cond["dt_saved"].float(),
                    softening=cond["softening"].float(),
                    dx=float(params_list[pick[cursor]]["dx"]),
                    G=float(params_list[pick[cursor]].get("G", 1.0)),
                    beta=float(corr_beta),
                )
            else:
                phi_corr = phi_gen
                fit_corr = fit_raw

            phi_recon = None
            fit_recon = None
            phi_recon_corr = None
            fit_recon_corr = None
            if args.save_recon:
                sigmas_recon = karras_sigmas(
                    sigma_min=float(dm["schedule"]["sigma_min"]),
                    sigma_max=float(args.sigma_recon),
                    steps=int(args.steps),
                    rho=float(args.rho),
                    device=device,
                )
                eps = torch.randn_like(z0)
                xt_recon0 = z0 + sigmas_recon[0] * eps
                z_rec = edm_heun_sampler(model=model, sigmas=sigmas_recon, xt=xt_recon0, cond=cond)
                phi_recon_model = vae.decoder(unnorm_lat(z_rec)).float()
                phi_recon = maybe_unnorm_phi(phi_recon_model, cond=cond, phi_norm_cfg=phi_norm_cfg).float()

                fit_recon = inverse_fit_single_mass_known_mass(
                    phi_recon,
                    mass=cond["mass"].float().reshape(bsz),
                    dt_saved=cond["dt_saved"].float(),
                    softening=cond["softening"].float(),
                    dx=float(params_list[pick[cursor]]["dx"]),
                    G=float(params_list[pick[cursor]].get("G", 1.0)),
                    beta=float(corr_beta),
                )
                if potential_corrector is not None:
                    phi_recon_corr = potential_corrector(phi_recon, {"maps": cond_maps_phys, "vec": cond["vec"]}).float()
                    fit_recon_corr = inverse_fit_single_mass_known_mass(
                        phi_recon_corr,
                        mass=cond["mass"].float().reshape(bsz),
                        dt_saved=cond["dt_saved"].float(),
                        softening=cond["softening"].float(),
                        dx=float(params_list[pick[cursor]]["dx"]),
                        G=float(params_list[pick[cursor]].get("G", 1.0)),
                        beta=float(corr_beta),
                    )
                else:
                    phi_recon_corr = phi_recon
                    fit_recon_corr = fit_recon

            for i in range(bsz):
                real_idx = int(pick[cursor + i])
                p = params_list[real_idx]

                out = {
                    "phi_gt": phi_gt_phys[i].detach().cpu().numpy().astype(np.float32),
                    "phi_pred": phi_gen[i].detach().cpu().numpy().astype(np.float32),
                    "phi_pred_base": fit_raw["phi_fit"][i].detach().cpu().numpy().astype(np.float32),
                    "phi_pred_corrected": phi_corr[i].detach().cpu().numpy().astype(np.float32),
                    "cond_maps": cond_maps_phys[i].detach().cpu().numpy().astype(np.float32),
                    "cond_vec": cond["vec"][i].detach().cpu().numpy().astype(np.float32),
                    "mass_gt": np.asarray(p["mass"], dtype=np.float32),
                    "init_pos_gt": np.asarray(p["init_pos"], dtype=np.float32),
                    "init_vel_gt": np.asarray(p["init_vel"], dtype=np.float32),
                    "positions_gt": positions_gt[i].detach().cpu().numpy().astype(np.float32),
                    "positions_pred_softargmin": fit_raw["positions_raw"][i].detach().cpu().numpy().astype(np.float32),
                    "positions_pred_fit": fit_raw["positions_fit"][i].detach().cpu().numpy().astype(np.float32),
                    "positions_pred_corrected_softargmin": fit_corr["positions_raw"][i].detach().cpu().numpy().astype(np.float32),
                    "positions_pred_corrected_fit": fit_corr["positions_fit"][i].detach().cpu().numpy().astype(np.float32),
                    "velocity_pred_fit": fit_raw["velocity"][i].detach().cpu().numpy().astype(np.float32),
                    "velocity_pred_corrected_fit": fit_corr["velocity"][i].detach().cpu().numpy().astype(np.float32),
                    "real_index": real_idx,
                    "split_name": args.split_name,
                    "mode": "gen",
                    "sigma_max": float(dm["schedule"]["sigma_max"]),
                    "steps": int(args.steps),
                    "rho": float(args.rho),
                    "H": int(H),
                    "W": int(W),
                    "T": int(T),
                    "dx": float(p["dx"]),
                    "dt_saved": float(p["dt_saved"]),
                    "G": float(p.get("G", 1.0)),
                    "softening": float(p.get("softening", 0.0)),
                }

                if phi_recon is not None and fit_recon is not None and phi_recon_corr is not None and fit_recon_corr is not None:
                    out["phi_recon"] = phi_recon[i].detach().cpu().numpy().astype(np.float32)
                    out["phi_recon_base"] = fit_recon["phi_fit"][i].detach().cpu().numpy().astype(np.float32)
                    out["phi_recon_corrected"] = phi_recon_corr[i].detach().cpu().numpy().astype(np.float32)
                    out["positions_recon_fit"] = fit_recon["positions_fit"][i].detach().cpu().numpy().astype(np.float32)
                    out["positions_recon_corrected_fit"] = fit_recon_corr["positions_fit"][i].detach().cpu().numpy().astype(np.float32)
                    out["sigma_recon"] = float(args.sigma_recon)

                fname = f"sample_idx{real_idx:05d}_{cursor+i:03d}.npz"
                np.savez_compressed(os.path.join(args.out_dir, fname), **out)
                print("[save]", os.path.join(args.out_dir, fname))

                manifest["items"].append(
                    {
                        "npz": fname,
                        "real_index": real_idx,
                        "split_name": args.split_name,
                        "mode": "gen",
                        "has_corrector": bool(potential_corrector is not None),
                        "corrector_kind": "potential_flux_style_poisson" if potential_corrector is not None else "none",
                        "has_recon": bool(phi_recon is not None),
                        "steps": int(args.steps),
                        "rho": float(args.rho),
                    }
                )

            cursor += bsz

    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("[done] wrote", os.path.join(args.out_dir, "manifest.json"))


if __name__ == "__main__":
    main()