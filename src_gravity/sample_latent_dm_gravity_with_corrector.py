from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.corrector.trajectory_corrector import (
    PotentialSequenceCorrector,
    PotentialSequenceCorrectorConfig,
)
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


def maybe_unnorm_phi(phi_seq: torch.Tensor, cond: dict[str, torch.Tensor]) -> torch.Tensor:
    """
    phi_seq: (B,1,T,H,W) in normalized model space
    returns: (B,1,T,H,W) in physical potential space
    """
    if "phi_norm_mu" not in cond or "phi_norm_std" not in cond:
        return phi_seq
    mu = cond["phi_norm_mu"].float().view(-1, 1, 1, 1, 1)
    std = cond["phi_norm_std"].float().view(-1, 1, 1, 1, 1).clamp_min(1e-6)
    return phi_seq * std + mu


def make_latent_norm_fns(dm_ckpt: dict[str, Any], device: torch.device):
    ln = dm_ckpt.get("latent_norm", None)
    if ln is None:
        raise KeyError("DM checkpoint missing 'latent_norm'")

    mode = str(ln.get("mode", "global")).lower()

    if mode == "per_channel":
        mean_c = torch.as_tensor(
            ln["per_channel"]["mean_c"], dtype=torch.float32, device=device
        )
        std_c = torch.as_tensor(
            ln["per_channel"]["std_c"], dtype=torch.float32, device=device
        ).clamp_min(1e-6)

        def norm(z_raw: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_raw.ndim - 2)
            return (z_raw - mean_c.view(view)) / std_c.view(view)

        def unnorm(z_n: torch.Tensor) -> torch.Tensor:
            view = (1, -1) + (1,) * (z_n.ndim - 2)
            return z_n * std_c.view(view) + mean_c.view(view)

        return norm, unnorm, "per_channel"

    mean = float(ln["global"]["mean"])
    std = max(float(ln["global"]["std"]), 1e-6)

    def norm(z_raw: torch.Tensor) -> torch.Tensor:
        return (z_raw - mean) / std

    def unnorm(z_n: torch.Tensor) -> torch.Tensor:
        return z_n * std + mean

    return norm, unnorm, "global"


def karras_sigmas(
    sigma_min: float,
    sigma_max: float,
    steps: int,
    rho: float,
    device: torch.device,
) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


def cond_for_corrector(cond: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | None]:
    maps = cond.get("maps", None)
    vec = cond.get("vec", None)

    if maps is not None and maps.ndim >= 2 and maps.shape[1] == 0:
        maps = None
    if vec is not None and vec.ndim >= 2 and vec.shape[1] == 0:
        vec = None

    return {"maps": maps, "vec": vec}


def infer_dm_unet_defaults(dm_ckpt: dict[str, Any]) -> dict[str, Any]:
    """
    Fallbacks for older checkpoints that did not save full UNet config.
    """
    input_dims = tuple(dm_ckpt["edm"]["input_dims"])
    latent_dim = int(input_dims[0])
    T = int(dm_ckpt["T"])
    H_lat = int(input_dims[-2])

    cond_cfg = dm_ckpt.get("cond", {})
    cond_map_channels = int(cond_cfg.get("map_channels", 0))
    cond_vec_dim = int(cond_cfg.get("vec_dim", 0))

    arch = dm_ckpt.get("model_arch", {})
    channels = arch.get("channels", [64, 128, 128, 128])
    attn_resolutions = arch.get("attn_resolutions", [16, 8])
    num_res_blocks = int(arch.get("num_res_blocks", 2))
    dropout = float(arch.get("dropout", 0.1))
    ctx_dim = int(arch.get("ctx_dim", 128))
    temb_ch = int(arch.get("temb_ch", 512))

    return {
        "in_dim": H_lat,
        "latent_dim": latent_dim,
        "seq_len": T,
        "cond_map_channels": cond_map_channels,
        "cond_vec_dim": cond_vec_dim,
        "channels": channels,
        "attn_resolutions": attn_resolutions,
        "num_res_blocks": num_res_blocks,
        "dropout": dropout,
        "ctx_dim": ctx_dim,
        "temb_ch": temb_ch,
    }


def build_latent_dm(dm_ckpt_path: str, device: torch.device, use_ema: bool):
    dm = torch.load(dm_ckpt_path, map_location="cpu", weights_only=False)

    unet_cfg = infer_dm_unet_defaults(dm)
    sig_embed = SigmaEmbedderSinCos(unet_cfg["temb_ch"])

    unet = Unet(
        in_dim=unet_cfg["in_dim"],
        in_ch=unet_cfg["latent_dim"],
        out_ch=unet_cfg["latent_dim"],
        seq_len=unet_cfg["seq_len"],
        temb_ch=unet_cfg["temb_ch"],
        sig_embed=sig_embed,
        channels=unet_cfg["channels"],
        attn_resolutions=unet_cfg["attn_resolutions"],
        num_res_blocks=unet_cfg["num_res_blocks"],
        dropout=unet_cfg["dropout"],
        cond_map_channels=unet_cfg["cond_map_channels"],
        cond_vec_dim=unet_cfg["cond_vec_dim"],
        ctx_dim=unet_cfg["ctx_dim"],
    ).to(device)

    model = EDMPrecond(
        net=unet,
        input_dims=tuple(dm["edm"]["input_dims"]),
    ).to(device)

    state_dict = None
    if use_ema and dm.get("ema_state_dict", None) is not None:
        state_dict = dm["ema_state_dict"]
        print("[DM] using EMA weights")
    else:
        state_dict = dm["state_dict"]
        print("[DM] using main weights")

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, dm


def build_vae(vae_ckpt_path: str, device: torch.device):
    ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)

    latent_dim = int(ckpt["latent_dim"])
    in_ch = int(ckpt.get("in_ch", 1))
    out_ch = int(ckpt.get("out_ch", 1))
    base_ch = int(ckpt.get("base_ch", 32))
    num_downsamples = int(ckpt.get("num_downsamples", 2))

    vae = VAE3D(
        latent_dim=latent_dim,
        in_ch=in_ch,
        out_ch=out_ch,
        base_ch=base_ch,
        num_downsamples=num_downsamples,
    ).to(device)
    vae.load_state_dict(ckpt["state_dict"], strict=True)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)

    return vae, ckpt


def build_corrector(corrector_ckpt_path: str, device: torch.device):
    ckpt = torch.load(corrector_ckpt_path, map_location="cpu", weights_only=False)

    model_cfg_raw = ckpt["model_cfg"]
    if isinstance(model_cfg_raw, dict):
        model_cfg = PotentialSequenceCorrectorConfig(**model_cfg_raw)
    else:
        model_cfg = model_cfg_raw

    model = PotentialSequenceCorrector(model_cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, ckpt


def pick_split_indices(dm_ckpt: dict[str, Any], split_name: str) -> np.ndarray:
    split_path = str(dm_ckpt["split"]["path"])
    z = np.load(split_path)
    if split_name not in z:
        raise KeyError(f"Split '{split_name}' not found in {split_path}")
    return np.asarray(z[split_name], dtype=np.int64)


def save_json(path: Path, obj: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--corrector_ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, default="")
    ap.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    ap.add_argument("--max_samples", type=int, default=32)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--use_ema", action="store_true", default=False)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    dm_model, dm_ckpt = build_latent_dm(args.dm_ckpt, device=device, use_ema=bool(args.use_ema))
    vae, vae_ckpt = build_vae(str(dm_ckpt["vae_ckpt"]), device=device)
    corrector, corrector_ckpt = build_corrector(args.corrector_ckpt, device=device)
    _norm_lat, unnorm_lat, latent_norm_mode = make_latent_norm_fns(dm_ckpt, device)

    print("[latent_norm] mode:", latent_norm_mode)

    H = int(dm_ckpt["H"])
    W = int(dm_ckpt["W"])
    T = int(dm_ckpt["T"])
    B_source = int(dm_ckpt["split"]["n"])

    phi_norm = dm_ckpt.get("phi_norm", {})
    phi_norm_mode = str(phi_norm.get("mode", "global_fixed"))
    phi_mu = float(phi_norm.get("mu", 0.0))
    phi_std = float(phi_norm.get("std", 1.0))

    source_indices = pick_split_indices(dm_ckpt, args.split)
    if args.max_samples > 0:
        source_indices = source_indices[: int(args.max_samples)]

    print(f"[split] {args.split}: {len(source_indices)} sample(s)")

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
        phi_norm_eps=1e-6,
        global_phi_mu=phi_mu,
        global_phi_std=phi_std,
    )

    ds = Subset(base_ds, source_indices.tolist())
    dl = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        persistent_workers=(int(args.num_workers) > 0),
        prefetch_factor=4 if int(args.num_workers) > 0 else None,
        collate_fn=collate_fn_gravity,
    )

    out_dir = Path(args.out_dir) if args.out_dir else Path("samples") / f"latent_dm_corrected_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    sigmas = karras_sigmas(
        sigma_min=float(dm_ckpt["schedule"]["sigma_min"]),
        sigma_max=float(dm_ckpt["schedule"]["sigma_max"]),
        steps=int(args.steps),
        rho=float(args.rho),
        device=device,
    )

    manifest_items: list[dict[str, Any]] = []
    mse_dm_list: list[float] = []
    mse_corr_list: list[float] = []

    cursor = 0
    with torch.no_grad():
        for batch in dl:
            x0_maps, cond, positions_gt = batch
            bsz = int(x0_maps.shape[0])

            x0_maps = x0_maps.to(device, non_blocking=True)
            positions_gt = positions_gt.to(device, non_blocking=True)
            cond = {k: v.to(device, non_blocking=True) for k, v in cond.items()}

            latent_shape = (bsz, *tuple(dm_ckpt["edm"]["input_dims"]))
            zt0 = torch.randn(latent_shape, device=device, dtype=torch.float32) * sigmas[0]

            z_gen_n = edm_heun_sampler(
                model=dm_model,
                sigmas=sigmas,
                xt=zt0,
                cond=cond,
            )
            z_gen_raw = unnorm_lat(z_gen_n)

            phi_pred_n = vae.decoder(z_gen_raw).float()
            phi_pred = maybe_unnorm_phi(phi_pred_n, cond).float()
            phi_gt = maybe_unnorm_phi(x0_maps, cond).float()

            phi_corr = corrector(phi_pred, cond_for_corrector(cond)).float()

            for i in range(bsz):
                real_index = int(source_indices[cursor + i])

                phi_gt_i = phi_gt[i, 0].detach().cpu().numpy().astype(np.float32)          # (T,H,W)
                phi_dm_i = phi_pred[i, 0].detach().cpu().numpy().astype(np.float32)        # (T,H,W)
                phi_corr_i = phi_corr[i, 0].detach().cpu().numpy().astype(np.float32)      # (T,H,W)

                positions_gt_i = positions_gt[i].detach().cpu().numpy().astype(np.float32)
                cond_maps_i = cond["maps"][i].detach().cpu().numpy().astype(np.float32)
                cond_vec_i = cond["vec"][i].detach().cpu().numpy().astype(np.float32)

                mass_i = float(cond["mass"][i].detach().cpu().item())
                init_pos_i = cond["init_pos"][i].detach().cpu().numpy().astype(np.float32)
                init_vel_i = cond["init_vel"][i].detach().cpu().numpy().astype(np.float32)
                dt_saved_i = float(cond["dt_saved"][i].detach().cpu().item())
                softening_i = float(cond["softening"][i].detach().cpu().item())
                phi_norm_mu_i = float(cond["phi_norm_mu"][i].detach().cpu().item())
                phi_norm_std_i = float(cond["phi_norm_std"][i].detach().cpu().item())

                mse_dm = float(np.mean((phi_dm_i - phi_gt_i) ** 2))
                mse_corr = float(np.mean((phi_corr_i - phi_gt_i) ** 2))
                mse_dm_list.append(mse_dm)
                mse_corr_list.append(mse_corr)

                npz_name = f"sample_{cursor + i:04d}_idx{real_index}.npz"
                npz_path = out_dir / npz_name

                np.savez_compressed(
                    npz_path,
                    phi_gt=phi_gt_i,
                    phi_pred=phi_dm_i,
                    phi_pred_corrected=phi_corr_i,
                    cond_maps=cond_maps_i,
                    cond_vec=cond_vec_i,
                    positions_gt=positions_gt_i,
                    mass_gt=np.array(mass_i, dtype=np.float32),
                    init_pos_gt=init_pos_i,
                    init_vel_gt=init_vel_i,
                    real_index=np.array(real_index, dtype=np.int64),
                    split_name=np.array(args.split),
                    mode=np.array("latent_dm_with_corrector"),
                    sigma_max=np.array(float(dm_ckpt["schedule"]["sigma_max"]), dtype=np.float32),
                    steps=np.array(int(args.steps), dtype=np.int64),
                    rho=np.array(float(args.rho), dtype=np.float32),
                    H=np.array(H, dtype=np.int64),
                    W=np.array(W, dtype=np.int64),
                    T=np.array(T, dtype=np.int64),
                    dx=np.array(float(params_list[real_index].get("dx", 1.0)), dtype=np.float32),
                    dt_saved=np.array(dt_saved_i, dtype=np.float32),
                    G=np.array(float(params_list[real_index].get("G", 1.0)), dtype=np.float32),
                    softening=np.array(softening_i, dtype=np.float32),
                    phi_norm_mu=np.array(phi_norm_mu_i, dtype=np.float32),
                    phi_norm_std=np.array(phi_norm_std_i, dtype=np.float32),
                    mse_dm=np.array(mse_dm, dtype=np.float32),
                    mse_corrected=np.array(mse_corr, dtype=np.float32),
                )

                manifest_items.append(
                    {
                        "npz": npz_name,
                        "real_index": real_index,
                        "split": args.split,
                        "mse_dm": mse_dm,
                        "mse_corrected": mse_corr,
                    }
                )

            cursor += bsz
            print(f"[sampled] {cursor}/{len(source_indices)}")

    save_json(
        out_dir / "manifest.json",
        {
            "kind": "latent_dm_gravity_with_corrector",
            "split": args.split,
            "count": len(manifest_items),
            "dm_ckpt": args.dm_ckpt,
            "vae_ckpt": str(dm_ckpt["vae_ckpt"]),
            "corrector_ckpt": args.corrector_ckpt,
            "use_ema": bool(args.use_ema),
            "steps": int(args.steps),
            "rho": float(args.rho),
            "items": manifest_items,
        },
    )

    np.savez_compressed(
        out_dir / "metrics.npz",
        mse_dm=np.asarray(mse_dm_list, dtype=np.float32),
        mse_corrected=np.asarray(mse_corr_list, dtype=np.float32),
    )

    if len(mse_dm_list) > 0:
        print(f"[mean] DM MSE        = {float(np.mean(mse_dm_list)):.6e}")
        print(f"[mean] Corrected MSE = {float(np.mean(mse_corr_list)):.6e}")

    print("[done] wrote samples to", out_dir)


if __name__ == "__main__":
    main()