from __future__ import annotations

import argparse
import os
import pickle
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from src.data.dataloader_gravity import (
    GravityLDMDataset,
    collate_fn_gravity,
    load_or_generate_gravity_potential,
)
from src.data.scaling_gravity import PhiScaler
from src.diffusion.VAE_gravity import VAE3D
from src.diffusion.conditioning_gravity import GCondAdapter
from src.diffusion.diffusion_gravity import edm_heun_sampler
from src.diffusion.edm_precond_gravity import EDMPrecond
from src.diffusion.embeddings_gravity import SigmaEmbedderSinCos
from src.diffusion.model_unet_gravity import Unet


def move_cond_to_device(cond: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in cond.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def get_time_aware_maps_flag(dm_ckpt: dict) -> bool:
    model_cfg = dm_ckpt.get("model_cfg", {}) or {}
    cond_cfg = dm_ckpt.get("cond", {}) or {}
    return bool(
        model_cfg.get(
            "time_aware_map_conditioning",
            cond_cfg.get("time_aware_maps", False),
        )
    )


def assert_cond_ok(
    cond: Dict[str, Any],
    *,
    cond_map_channels: int,
    cond_vec_dim: int,
    time_aware_maps: bool,
):
    assert "vec" in cond, f"cond keys={list(cond.keys())}"
    vec = cond["vec"]
    assert torch.is_tensor(vec), f"cond['vec'] must be a tensor, got {type(vec)}"
    assert vec.ndim == 2, vec.shape
    assert vec.shape[1] == cond_vec_dim, (vec.shape, cond_vec_dim)

    if cond_map_channels > 0:
        assert "maps" in cond, f"cond keys={list(cond.keys())}"
        maps = cond["maps"]
        assert torch.is_tensor(maps), (
            f"cond['maps'] must be a tensor when cond_map_channels>0, got {type(maps)}"
        )
        if time_aware_maps:
            assert maps.ndim == 5, maps.shape   # (B,C,T,H,W)
        else:
            assert maps.ndim == 4, maps.shape   # (B,C,H,W)
        assert maps.shape[1] == cond_map_channels, (maps.shape, cond_map_channels)
    else:
        if "maps" in cond:
            maps = cond["maps"]
            assert maps is None or torch.is_tensor(maps), f"Unexpected cond['maps'] type: {type(maps)}"


def karras_sigmas(sigma_min: float, sigma_max: float, steps: int, rho: float, device) -> torch.Tensor:
    if steps <= 0:
        raise ValueError("steps must be > 0")
    ramp = torch.linspace(0, 1, steps, device=device)
    inv_rho = 1.0 / rho
    sig = (sigma_max**inv_rho + ramp * (sigma_min**inv_rho - sigma_max**inv_rho)) ** rho
    return torch.cat([sig, sig.new_zeros(1)], dim=0)


class AffineFieldTransform:
    def __init__(self, mu: float, std: float):
        self.mu = float(mu)
        self.std = max(float(std), 1e-6)

    def forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mu) / self.std

    def inverse_torch(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.std + self.mu


class IdentityFieldTransform:
    def forward_torch(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def inverse_torch(self, y: torch.Tensor) -> torch.Tensor:
        return y


def build_vae(vae_ckpt_path: str, device: torch.device) -> tuple[VAE3D, dict]:
    ckpt = torch.load(vae_ckpt_path, map_location="cpu", weights_only=False)

    data_kind = str(ckpt.get("data_kind", ""))
    if data_kind not in {"single_mass_potential", "single_mass_potential_scaled"}:
        raise AssertionError(
            f"VAE checkpoint at {vae_ckpt_path} has unsupported data_kind={data_kind!r}"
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
    time_aware_maps = get_time_aware_maps_flag(dm)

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
        cond_adapter_cls=GCondAdapter,
        time_aware_map_conditioning=time_aware_maps,
    ).to(device)

    model = EDMPrecond(net=unet, input_dims=input_dims).to(device)

    if use_ema and dm.get("ema_state_dict", None) is not None:
        state_dict = dm["ema_state_dict"]
        print("[build_dm] loading EMA weights")
    else:
        state_dict = dm["state_dict"]
        print("[build_dm] loading raw model weights")

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return model, dm


def build_field_transform(vae_ckpt: dict, dm_ckpt: dict):
    if "phi_scaler" in vae_ckpt:
        cfg = vae_ckpt["phi_scaler"]
        scaler = PhiScaler(
            mode=str(cfg["mode"]),
            scale=float(cfg["scale"]),
            eps=float(cfg.get("eps", 1e-12)),
        )
        return scaler, {
            "kind": "phi_scaler",
            "mode": str(cfg["mode"]),
            "scale": float(cfg["scale"]),
            "eps": float(cfg.get("eps", 1e-12)),
        }

    phi_norm = vae_ckpt.get("phi_norm", None)
    if phi_norm is None:
        phi_norm = dm_ckpt.get("phi_norm", None)

    if phi_norm is not None and str(phi_norm.get("mode", "")).lower() == "global_fixed":
        tfm = AffineFieldTransform(mu=float(phi_norm["mu"]), std=float(phi_norm["std"]))
        return tfm, {
            "kind": "phi_norm",
            "mode": "global_fixed",
            "mu": float(phi_norm["mu"]),
            "std": float(phi_norm["std"]),
        }

    return IdentityFieldTransform(), {
        "kind": "identity",
        "mode": "none",
    }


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


def transform_cond_to_model_space(
    *,
    cond_phys: dict[str, Any],
    use_cond_maps: bool,
) -> dict[str, Any]:
    """
    Keep conditioning maps in their native anchor-map space.
    Do NOT field-normalize them.
    """
    cond_model = {}
    for k, v in cond_phys.items():
        cond_model[k] = v

    if use_cond_maps and cond_phys.get("maps", None) is not None:
        cond_model["maps"] = cond_phys["maps"].float()
    else:
        cond_model["maps"] = None

    return cond_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm_ckpt", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--rho", type=float, default=7.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--no_ema", action="store_true")
    ap.add_argument("--sigma_max_override", type=float, default=-1.0)
    ap.add_argument("--vae_ckpt_override", type=str, default="")
    args = ap.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running:", __file__)
    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    dm_model, dm = build_dm(
        args.dm_ckpt,
        device=device,
        use_ema=(not args.no_ema),
    )

    representation = str(dm.get("representation", "pixel")).lower()
    H = int(dm["H"])
    W = int(dm["W"])
    T = int(dm["T"])
    input_dims = tuple(dm["edm"]["input_dims"])
    time_aware_maps = get_time_aware_maps_flag(dm)

    cond_cfg = dm.get("cond", {})
    cond_map_channels_ckpt = int(cond_cfg.get("map_channels", 0))
    cond_vec_dim_ckpt = int(cond_cfg.get("vec_dim", 0))
    use_cond_maps = cond_map_channels_ckpt > 0

    vae = None
    vae_ckpt = {}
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

        vae, vae_ckpt = build_vae(vae_ckpt_path, device=device)
        latent_mean_c, latent_std_c = load_latent_norm_tensors(dm, device=device)
        print("[representation] latent")
        print(f"[vae] loaded: {vae_ckpt_path}")
        print(f"[latent] input_dims={input_dims}")

    elif representation == "pixel":
        print("[representation] pixel")
    else:
        raise ValueError(f"Unsupported representation: {representation}")

    field_tfm, field_meta = build_field_transform(vae_ckpt, dm)
    print(f"[field_transform] {field_meta}")
    print(
        f"[conditioning] cond_map_channels={cond_map_channels_ckpt} "
        f"cond_vec_dim={cond_vec_dim_ckpt} "
        f"time_aware_maps={time_aware_maps}"
    )

    split_path = str(dm["split"]["path"])
    if not os.path.exists(split_path):
        raise FileNotFoundError(f"Split file not found in checkpoint metadata: {split_path}")

    zsplit = np.load(split_path)
    split_source = {
        "train": np.asarray(zsplit["train"], dtype=np.int64),
        "val": np.asarray(zsplit["val"], dtype=np.int64),
        "test": np.asarray(zsplit["test"], dtype=np.int64),
    }

    B_source = int(dm["split"]["n"])
    raw_maps, raw_positions, params_list = load_or_generate_gravity_potential(
        H=H,
        W=W,
        T=T,
        B=B_source,
        include_positions=True,
        seed=0,
        generation_chunk_size=32,
    )

    raw_maps = raw_maps[:B_source]
    raw_positions = raw_positions[:B_source]
    params_list = params_list[:B_source]

    base_ds = GravityLDMDataset(
        raw_maps=raw_maps,
        raw_positions=raw_positions,
        params_list=params_list,
        T=T,
        H=H,
        W=W,
        normalize_mode="none",
        phi_norm_eps=1e-6,
        global_phi_mu=None,
        global_phi_std=None,
        time_aware_maps=time_aware_maps,
    )

    ordered_source_idx = np.concatenate(
        [split_source["train"], split_source["val"], split_source["test"]],
        axis=0,
    )
    cache_ds = Subset(base_ds, ordered_source_idx.tolist())

    dl = DataLoader(
        cache_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        persistent_workers=(int(args.num_workers) > 0),
        prefetch_factor=4 if int(args.num_workers) > 0 else None,
        collate_fn=collate_fn_gravity,
    )

    x0_probe, cond_probe, pos_probe = next(iter(dl))
    cond_map_channels = int(cond_probe["maps"].shape[1]) if cond_probe.get("maps") is not None else 0
    cond_vec_dim = int(cond_probe["vec"].shape[1]) if cond_probe.get("vec") is not None else 0

    print("[sanity] x0:", tuple(x0_probe.shape))
    print("[sanity] cond maps:", tuple(cond_probe["maps"].shape) if cond_probe.get("maps") is not None else None)
    print("[sanity] cond vec:", tuple(cond_probe["vec"].shape) if cond_probe.get("vec") is not None else None)
    print("[sanity] positions:", tuple(pos_probe.shape))
    print(f"[ckpt cond] map_channels={cond_map_channels_ckpt} vec_dim={cond_vec_dim_ckpt}")
    print(f"[data cond] map_channels={cond_map_channels} vec_dim={cond_vec_dim}")

    if cond_map_channels != cond_map_channels_ckpt:
        raise ValueError(
            f"Conditioning map channel mismatch: dataset gives {cond_map_channels}, "
            f"checkpoint expects {cond_map_channels_ckpt}"
        )
    if cond_vec_dim != cond_vec_dim_ckpt:
        raise ValueError(
            f"Conditioning vec dim mismatch: dataset gives {cond_vec_dim}, "
            f"checkpoint expects {cond_vec_dim_ckpt}"
        )

    n_train = len(split_source["train"])
    n_val = len(split_source["val"])
    n_test = len(split_source["test"])
    B_data = n_train + n_val + n_test

    split_local = {
        "train": np.arange(0, n_train, dtype=np.int64),
        "val": np.arange(n_train, n_train + n_val, dtype=np.int64),
        "test": np.arange(n_train + n_val, B_data, dtype=np.int64),
    }

    os.makedirs(args.out_dir, exist_ok=True)
    np.savez(
        os.path.join(args.out_dir, "splits.npz"),
        train=split_local["train"],
        val=split_local["val"],
        test=split_local["test"],
    )
    np.savez(
        os.path.join(args.out_dir, "source_indices.npz"),
        train=split_source["train"],
        val=split_source["val"],
        test=split_source["test"],
    )
    np.save(os.path.join(args.out_dir, "ordered_source_indices.npy"), ordered_source_idx)

    phi_pred_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "phi_pred.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1, T, H, W),
    )
    phi_gt_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "phi_gt.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 1, T, H, W),
    )
    positions_gt_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "positions_gt.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, T, 2),
    )

    cond_maps_mm = None
    cond_maps_tail_shape = None
    if cond_probe.get("maps") is not None:
        cond_maps_tail_shape = tuple(cond_probe["maps"].shape[1:])
        cond_maps_mm = np.lib.format.open_memmap(
            os.path.join(args.out_dir, "cond_maps.npy"),
            mode="w+",
            dtype=np.float32,
            shape=(B_data,) + cond_maps_tail_shape,
        )

    cond_vec_mm = None
    if cond_vec_dim > 0:
        cond_vec_mm = np.lib.format.open_memmap(
            os.path.join(args.out_dir, "cond_vec.npy"),
            mode="w+",
            dtype=np.float32,
            shape=(B_data, cond_vec_dim),
        )

    mass_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "mass.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data,),
    )
    init_pos_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "init_pos.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 2),
    )
    init_vel_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "init_vel.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data, 2),
    )
    dt_saved_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "dt_saved.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data,),
    )
    softening_mm = np.lib.format.open_memmap(
        os.path.join(args.out_dir, "softening.npy"),
        mode="w+",
        dtype=np.float32,
        shape=(B_data,),
    )

    sigma_max_gen = (
        float(args.sigma_max_override)
        if float(args.sigma_max_override) > 0
        else float(dm["schedule"]["sigma_max"])
    )
    sigmas = karras_sigmas(
        sigma_min=float(dm["schedule"]["sigma_min"]),
        sigma_max=sigma_max_gen,
        steps=int(args.steps),
        rho=float(args.rho),
        device=device,
    )

    cursor = 0
    with torch.no_grad():
        for batch in dl:
            x0_phys, cond_phys, positions_gt = batch
            bsz = x0_phys.shape[0]

            x0_phys = x0_phys.to(device, non_blocking=True).float()
            positions_gt = positions_gt.to(device, non_blocking=True)
            cond_phys = move_cond_to_device(cond_phys, device)

            cond_model = transform_cond_to_model_space(
                cond_phys=cond_phys,
                use_cond_maps=use_cond_maps,
            )

            assert_cond_ok(
                cond_model,
                cond_map_channels=cond_map_channels,
                cond_vec_dim=cond_vec_dim,
                time_aware_maps=time_aware_maps,
            )

            if representation == "latent":
                zt0 = torch.randn((bsz,) + input_dims, device=device, dtype=torch.float32) * sigmas[0]
                z_gen = edm_heun_sampler(
                    model=dm_model,
                    sigmas=sigmas,
                    xt=zt0,
                    cond=cond_model,
                ).float()

                x_gen_model = decode_latents_to_x0(
                    vae=vae,
                    z_norm=z_gen,
                    latent_mean_c=latent_mean_c,
                    latent_std_c=latent_std_c,
                )
                phi_pred_phys = field_tfm.inverse_torch(x_gen_model).float()

            else:
                xt0 = torch.randn((bsz,) + input_dims, device=device, dtype=torch.float32) * sigmas[0]
                x_pred_model = edm_heun_sampler(
                    model=dm_model,
                    sigmas=sigmas,
                    xt=xt0,
                    cond=cond_model,
                ).float()
                phi_pred_phys = field_tfm.inverse_torch(x_pred_model).float()

            phi_gt_phys = x0_phys.float()

            sl = slice(cursor, cursor + bsz)

            phi_pred_mm[sl] = phi_pred_phys.detach().cpu().numpy().astype(np.float32)
            phi_gt_mm[sl] = phi_gt_phys.detach().cpu().numpy().astype(np.float32)
            positions_gt_mm[sl] = positions_gt.detach().cpu().numpy().astype(np.float32)

            if cond_maps_mm is not None:
                cond_maps_mm[sl] = cond_model["maps"].detach().cpu().numpy().astype(np.float32)

            if cond_vec_mm is not None:
                cond_vec_mm[sl] = cond_model["vec"].detach().cpu().numpy().astype(np.float32)

            mass_mm[sl] = cond_phys["mass"].detach().cpu().numpy().reshape(-1).astype(np.float32)
            init_pos_mm[sl] = cond_phys["init_pos"].detach().cpu().numpy().astype(np.float32)
            init_vel_mm[sl] = cond_phys["init_vel"].detach().cpu().numpy().astype(np.float32)
            dt_saved_mm[sl] = cond_phys["dt_saved"].detach().cpu().numpy().reshape(-1).astype(np.float32)
            softening_mm[sl] = cond_phys["softening"].detach().cpu().numpy().reshape(-1).astype(np.float32)

            cursor += bsz
            print(f"[cache] {cursor}/{B_data}")

    phi_pred_mm.flush()
    phi_gt_mm.flush()
    positions_gt_mm.flush()
    if cond_maps_mm is not None:
        cond_maps_mm.flush()
    if cond_vec_mm is not None:
        cond_vec_mm.flush()
    mass_mm.flush()
    init_pos_mm.flush()
    init_vel_mm.flush()
    dt_saved_mm.flush()
    softening_mm.flush()

    with open(os.path.join(args.out_dir, "meta.pkl"), "wb") as f:
        pickle.dump(
            {
                "data_kind": "single_mass_potential_corrector_cache",
                "representation": representation,
                "B": B_data,
                "B_source": B_source,
                "H": H,
                "W": W,
                "T": T,
                "steps": int(args.steps),
                "rho": float(args.rho),
                "sigma_max_gen": float(sigma_max_gen),
                "dm_ckpt": args.dm_ckpt,
                "used_ema": bool((not args.no_ema) and dm.get("ema_state_dict") is not None),
                "split_path": split_path,
                "cache_order": ["train", "val", "test"],
                "ordered_source_indices_path": "ordered_source_indices.npy",
                "source_indices_path": "source_indices.npz",
                "splits_path": "splits.npz",
                "dx": float(params_list[0].get("dx", 1.0)),
                "G": float(params_list[0].get("G", 1.0)),
                "softening_default": float(params_list[0].get("softening", 1.0)),
                "mass_range": tuple(params_list[0].get("mass_range", (0.5, 4.5))),
                "speed_range": tuple(params_list[0].get("speed_range", (0.35, 2.25))),
                "dt_saved_default": float(params_list[0].get("dt_saved", 1.0)),
                "cond_map_channels": int(cond_map_channels),
                "cond_vec_dim": int(cond_vec_dim),
                "cond_maps_tail_shape": cond_maps_tail_shape,
                "time_aware_maps": bool(time_aware_maps),
                "field_transform": field_meta,
                "schedule": dm.get("schedule", {}),
                "cond_meta": dm.get("cond", {}),
                "model_cfg": dm.get("model_cfg", {}),
            },
            f,
        )

    print("[done] cache written to", args.out_dir)


if __name__ == "__main__":
    main()