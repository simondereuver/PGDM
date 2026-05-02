from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.gravity_dataloader import (
    GravityLDMDataset,
    collate_fn_gravity,
    load_or_generate_gravity_potential,
)
from src.diffusion.VAE import VAE3D
from src.diffusion.diffusion import edm_heun_sampler
from src.diffusion.edm_precond import EDMPrecond
from src.diffusion.embeddings import SigmaEmbedderSinCos
from src.diffusion.model_unet import Unet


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
    *,
    cond: dict[str, Any] | None = None,
    phi_norm_cfg: dict | None = None,
) -> torch.Tensor:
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


def maybe_unnorm_cond_maps(
    cond_maps: torch.Tensor | None,
    *,
    cond: dict[str, Any] | None = None,
    phi_norm_cfg: dict | None = None,
) -> torch.Tensor | None:
    if cond_maps is None:
        return None

    if cond is not None:
        mu_t = cond.get("phi_norm_mu", None)
        std_t = cond.get("phi_norm_std", None)
        if torch.is_tensor(mu_t) and torch.is_tensor(std_t):
            mu = mu_t.float().view(-1, 1, 1, 1)
            std = std_t.float().view(-1, 1, 1, 1).clamp_min(1e-6)
            return cond_maps * std + mu

    if phi_norm_cfg is not None and str(phi_norm_cfg.get("mode", "none")).lower() == "global_fixed":
        mu = float(phi_norm_cfg["mu"])
        std = max(float(phi_norm_cfg["std"]), 1e-6)
        return cond_maps * std + mu

    return cond_maps


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def build_vae(vae_ckpt_path: str, device: torch.device) -> tuple[VAE3D, dict]:
    ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt.get("data_kind") == "single_mass_potential", (
        f"VAE checkpoint at {vae_ckpt_path} is not a single_mass_potential VAE"
    )

    vae = VAE3D(
        latent_dim=int(ckpt["latent_dim"]),
        in_ch=int(ckpt["in_ch"]),
        out_ch=int(ckpt["out_ch"]),
        base_ch=int(ckpt["base_ch"]),
        num_downsamples=int(ckpt["num_downsamples"]),
    ).to(device)
    vae.load_state_dict(ckpt["state_dict"], strict=True)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    return vae, ckpt


def build_dm(dm_ckpt_path: str, device: torch.device, *, use_ema: bool = True):
    dm = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)

    data_kind = str(dm.get("data_kind", ""))
    if data_kind != "single_mass_potential":
        raise ValueError(f"Unexpected data_kind={data_kind!r}")

    model_cfg = dm.get("model_cfg", None)
    if model_cfg is None:
        raise ValueError("Checkpoint is missing model_cfg; cannot reliably rebuild the network.")

    input_dims = tuple(dm["edm"]["input_dims"])

    sig_embed = SigmaEmbedderSinCos(int(model_cfg["temb_ch"]))
    unet = Unet(
        in_dim=int(model_cfg["in_dim"]),
        in_ch=int(model_cfg["in_ch"]),
        out_ch=int(model_cfg["out_ch"]),
        seq_len=int(model_cfg["seq_len"]),
        temb_ch=int(model_cfg["temb_ch"]),
        sig_embed=sig_embed,
        channels=list(model_cfg["channels"]),
        attn_resolutions=list(model_cfg["attn_resolutions"]),
        num_res_blocks=int(model_cfg["num_res_blocks"]),
        dropout=float(model_cfg["dropout"]),
        cond_map_channels=int(model_cfg["cond_map_channels"]),
        cond_vec_dim=int(model_cfg["cond_vec_dim"]),
        ctx_dim=int(model_cfg["ctx_dim"]),
    ).to(device)

    model = EDMPrecond(net=unet, input_dims=input_dims).to(device)

    state_dict = dm.get("ema_state_dict", None) if use_ema else None
    if state_dict is None:
        state_dict = dm["state_dict"]

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, dm


def load_latent_norm_tensors(dm: dict, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    latent_norm = dm.get("latent_norm", None)
    if latent_norm is None:
        raise ValueError("Checkpoint is missing latent_norm")

    if str(latent_norm.get("mode", "")).lower() != "per_channel":
        raise ValueError(f"Unsupported latent_norm mode: {latent_norm.get('mode')}")

    per_channel = latent_norm.get("per_channel", None)
    if per_channel is None:
        raise ValueError("Checkpoint latent_norm missing per_channel stats")

    mean_c = torch.as_tensor(per_channel["mean_c"], device=device, dtype=torch.float32)
    std_c = torch.as_tensor(per_channel["std_c"], device=device, dtype=torch.float32).clamp_min(1e-6)
    return mean_c, std_c


def normalize_latents(z_raw: torch.Tensor, mean_c: torch.Tensor, std_c: torch.Tensor) -> torch.Tensor:
    view = (1, -1) + (1,) * (z_raw.ndim - 2)
    return (z_raw - mean_c.view(view)) / std_c.view(view)


def unnormalize_latents(z_norm: torch.Tensor, mean_c: torch.Tensor, std_c: torch.Tensor) -> torch.Tensor:
    view = (1, -1) + (1,) * (z_norm.ndim - 2)
    return z_norm * std_c.view(view) + mean_c.view(view)


@torch.no_grad()
def encode_batch_to_latents(
    *,
    vae: VAE3D,
    x0_maps: torch.Tensor,
    latent_mean_c: torch.Tensor,
    latent_std_c: torch.Tensor,
) -> torch.Tensor:
    mu, _ = vae.encoder(x0_maps)
    z_raw = mu.float()
    return normalize_latents(z_raw, latent_mean_c, latent_std_c)


@torch.no_grad()
def decode_latents_to_x0(
    *,
    vae: VAE3D,
    z_norm: torch.Tensor,
    latent_mean_c: torch.Tensor,
    latent_std_c: torch.Tensor,
) -> torch.Tensor:
    z_raw = unnormalize_latents(z_norm.float(), latent_mean_c, latent_std_c)

    if hasattr(vae, "decoder"):
        x = vae.decoder(z_raw)
    elif hasattr(vae, "decode"):
        x = vae.decode(z_raw)
    else:
        raise AttributeError("VAE has neither .decoder nor .decode")

    if isinstance(x, (tuple, list)):
        x = x[0]

    return x.float()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--vae_ckpt_override", type=str, default="")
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
    ap.add_argument("--use_raw_weights", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    model, dm = build_dm(args.dm_ckpt, device, use_ema=(not args.use_raw_weights))

    representation = str(dm.get("representation", "pixel")).lower()
    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])
    input_dims = tuple(dm["edm"]["input_dims"])
    cond_map_channels = int(dm["cond"]["map_channels"])
    cond_vec_dim = int(dm["cond"]["vec_dim"])

    vae = None
    latent_mean_c = None
    latent_std_c = None

    if representation == "latent":
        vae_ckpt_path = args.vae_ckpt_override.strip() or str(dm.get("vae_ckpt", "")).strip()
        if not vae_ckpt_path:
            raise ValueError("Latent DM checkpoint does not contain vae_ckpt; pass --vae_ckpt_override")
        if not os.path.exists(vae_ckpt_path):
            raise FileNotFoundError(
                f"VAE checkpoint not found: {vae_ckpt_path}. "
                f"If the path changed since training, pass --vae_ckpt_override."
            )

        vae, _vae_ckpt = build_vae(vae_ckpt_path, device=device)
        latent_mean_c, latent_std_c = load_latent_norm_tensors(dm, device=device)
        print(f"[representation] latent")
        print(f"[vae] loaded: {vae_ckpt_path}")
        print(f"[latent] input_dims={input_dims}")
    elif representation == "pixel":
        print(f"[representation] pixel")
    else:
        raise ValueError(f"Unsupported representation: {representation}")

    phi_norm_cfg = dm.get("phi_norm", {"mode": "none"})
    phi_norm_mode = str(phi_norm_cfg.get("mode", "none")).lower()
    phi_norm_eps = float(phi_norm_cfg.get("eps", 1e-6))
    phi_mu = float(phi_norm_cfg["mu"]) if "mu" in phi_norm_cfg else None
    phi_std = float(phi_norm_cfg["std"]) if "std" in phi_norm_cfg else None

    if phi_norm_mode == "global_fixed":
        print(f"[phi_norm] mode=global_fixed mu={phi_mu:+.6e} std={phi_std:.6e}")
    else:
        print(f"[phi_norm] mode={phi_norm_mode} eps={phi_norm_eps:.1e}")

    print(f"[sampling] using {'EMA' if (dm.get('ema_state_dict', None) is not None and not args.use_raw_weights) else 'raw'} weights")

    if not args.out_dir:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
        args.out_dir = os.path.join("outputs", f"dm_single_mass_potential_{representation}", run_id)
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

            if representation == "latent":
                zt0 = torch.randn((bsz,) + input_dims, device=device, dtype=torch.float32) * sigmas_gen[0]
                z_gen = edm_heun_sampler(model=model, sigmas=sigmas_gen, xt=zt0, cond=cond)
                x_gen_norm = decode_latents_to_x0(
                    vae=vae,
                    z_norm=z_gen,
                    latent_mean_c=latent_mean_c,
                    latent_std_c=latent_std_c,
                )
                phi_gen = maybe_unnorm_phi(x_gen_norm, cond=cond, phi_norm_cfg=phi_norm_cfg).float()

                phi_recon = None
                z_recon = None
                if args.save_recon:
                    sigmas_recon = karras_sigmas(
                        sigma_min=float(dm["schedule"]["sigma_min"]),
                        sigma_max=float(args.sigma_recon),
                        steps=int(args.steps),
                        rho=float(args.rho),
                        device=device,
                    )
                    z0 = encode_batch_to_latents(
                        vae=vae,
                        x0_maps=x0_maps,
                        latent_mean_c=latent_mean_c,
                        latent_std_c=latent_std_c,
                    )
                    eps = torch.randn_like(z0)
                    zt_recon0 = z0 + sigmas_recon[0] * eps
                    z_recon = edm_heun_sampler(model=model, sigmas=sigmas_recon, xt=zt_recon0, cond=cond)
                    x_recon_norm = decode_latents_to_x0(
                        vae=vae,
                        z_norm=z_recon,
                        latent_mean_c=latent_mean_c,
                        latent_std_c=latent_std_c,
                    )
                    phi_recon = maybe_unnorm_phi(x_recon_norm, cond=cond, phi_norm_cfg=phi_norm_cfg).float()

            else:
                xt0 = torch.randn((bsz,) + input_dims, device=device, dtype=x0_maps.dtype) * sigmas_gen[0]
                x_gen = edm_heun_sampler(model=model, sigmas=sigmas_gen, xt=xt0, cond=cond)
                phi_gen = maybe_unnorm_phi(x_gen.float(), cond=cond, phi_norm_cfg=phi_norm_cfg).float()

                phi_recon = None
                if args.save_recon:
                    sigmas_recon = karras_sigmas(
                        sigma_min=float(dm["schedule"]["sigma_min"]),
                        sigma_max=float(args.sigma_recon),
                        steps=int(args.steps),
                        rho=float(args.rho),
                        device=device,
                    )
                    eps = torch.randn_like(x0_maps)
                    xt_recon0 = x0_maps + sigmas_recon[0] * eps
                    x_rec = edm_heun_sampler(model=model, sigmas=sigmas_recon, xt=xt_recon0, cond=cond)
                    phi_recon = maybe_unnorm_phi(x_rec.float(), cond=cond, phi_norm_cfg=phi_norm_cfg).float()

            phi_gt_phys = maybe_unnorm_phi(x0_maps.float(), cond=cond, phi_norm_cfg=phi_norm_cfg).float()
            cond_maps_phys = maybe_unnorm_cond_maps(cond.get("maps", None), cond=cond, phi_norm_cfg=phi_norm_cfg)
            if cond_maps_phys is not None:
                cond_maps_phys = cond_maps_phys.float()

            for i in range(bsz):
                real_idx = int(pick[cursor + i])
                p = params_list[real_idx]

                out = {
                    "phi_gt": phi_gt_phys[i].detach().cpu().numpy().astype(np.float32),
                    "phi_pred": phi_gen[i].detach().cpu().numpy().astype(np.float32),
                    "cond_vec": cond["vec"][i].detach().cpu().numpy().astype(np.float32),
                    "mass_gt": np.asarray(p["mass"], dtype=np.float32),
                    "init_pos_gt": np.asarray(p["init_pos"], dtype=np.float32),
                    "init_vel_gt": np.asarray(p["init_vel"], dtype=np.float32),
                    "positions_gt": positions_gt[i].detach().cpu().numpy().astype(np.float32),
                    "real_index": real_idx,
                    "split_name": args.split_name,
                    "mode": "gen",
                    "representation": representation,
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

                if cond_maps_phys is not None:
                    out["cond_maps"] = cond_maps_phys[i].detach().cpu().numpy().astype(np.float32)

                if representation == "latent":
                    out["latent_pred_norm"] = z_gen[i].detach().cpu().numpy().astype(np.float32)

                if phi_recon is not None:
                    out["phi_recon"] = phi_recon[i].detach().cpu().numpy().astype(np.float32)
                    out["sigma_recon"] = float(args.sigma_recon)
                    if representation == "latent":
                        out["latent_recon_norm"] = z_recon[i].detach().cpu().numpy().astype(np.float32)

                fname = f"sample_idx{real_idx:05d}_{cursor+i:03d}.npz"
                np.savez_compressed(os.path.join(args.out_dir, fname), **out)
                print("[save]", os.path.join(args.out_dir, fname))

                manifest["items"].append(
                    {
                        "npz": fname,
                        "real_index": real_idx,
                        "split_name": args.split_name,
                        "mode": "gen",
                        "representation": representation,
                        "has_recon": bool(phi_recon is not None),
                        "steps": int(args.steps),
                        "rho": float(args.rho),
                        "used_ema": bool(dm.get("ema_state_dict", None) is not None and not args.use_raw_weights),
                    }
                )

            cursor += bsz

    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("[done] wrote", os.path.join(args.out_dir, "manifest.json"))


if __name__ == "__main__":
    main()