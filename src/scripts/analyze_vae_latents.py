# scripts/analyze_vae_latents.py
import os
import argparse
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import DataLoader

from src.data.hc_dataloader import load_or_generate_heat_flux, VAEDataset
from src.data.scaling import FluxScaler
from src.diffusion.VAE import VAE3D


def _get_mu_logvar(vae: torch.nn.Module, x: torch.Tensor, use_amp: bool):
    """
    Returns (mu, logvar) on device.
    Supports either:
      - vae.encoder(x) -> (mu, logvar)
      - vae(x) -> (recon, mu, logvar)
    """
    if hasattr(vae, "encoder"):
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = vae.encoder(x)
        else:
            out = vae.encoder(x)

        if isinstance(out, (tuple, list)) and len(out) == 2:
            return out[0], out[1]

    # fallback
    if use_amp:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            _recon, mu, logvar = vae(x)
    else:
        _recon, mu, logvar = vae(x)
    return mu, logvar


@torch.no_grad()
def accumulate_latent_stats(
    dl: DataLoader,
    vae: torch.nn.Module,
    device: torch.device,
    *,
    use_amp: bool,
    posterior: bool,
    logvar_clamp: tuple[float, float] | None,
    seed: int,
    max_batches: int | None,
):
    """
    Streams through dl and computes:
      - global mean/std (scalar) over all latent elements
      - per-channel mean/std (vector C) over all latent elements

    If posterior=True: compute stats of z = mu + exp(0.5 logvar) * eps
    else: stats of z = mu (mu-only latents).
    Also always computes mu/logvar stats (useful to inspect).
    """
    rng = torch.Generator(device=device)
    rng.manual_seed(int(seed))

    sum_mu = 0.0
    sumsq_mu = 0.0
    n_mu = 0

    sum_lv = 0.0
    sumsq_lv = 0.0
    n_lv = 0

    sum_z = 0.0
    sumsq_z = 0.0
    n_z = 0

    sum_mu_c = None
    sumsq_mu_c = None
    n_mu_c = 0

    sum_z_c = None
    sumsq_z_c = None
    n_z_c = 0

    latent_shape = None
    used = 0

    pbar = tqdm(dl, desc="Accumulating latent stats", dynamic_ncols=True)
    for batch in pbar:
        if max_batches is not None and used >= int(max_batches):
            break
        used += 1

        x0 = batch.to(device, non_blocking=True)

        mu, logvar = _get_mu_logvar(vae, x0, use_amp=use_amp)
        mu = mu.float()
        logvar = logvar.float()

        if logvar_clamp is not None:
            logvar = logvar.clamp(float(logvar_clamp[0]), float(logvar_clamp[1]))

        if latent_shape is None:
            latent_shape = tuple(mu.shape)

        # z target (what you’d feed to diffusion)
        if posterior:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std, generator=rng)
            z = mu + eps * std
        else:
            z = mu

        # ---- Global scalar stats ----
        sum_mu += float(mu.sum().double().cpu())
        sumsq_mu += float((mu * mu).sum().double().cpu())
        n_mu += mu.numel()

        sum_lv += float(logvar.sum().double().cpu())
        sumsq_lv += float((logvar * logvar).sum().double().cpu())
        n_lv += logvar.numel()

        sum_z += float(z.sum().double().cpu())
        sumsq_z += float((z * z).sum().double().cpu())
        n_z += z.numel()

        # ---- Per-channel stats ----
        # mu/logvar/z expected shape (B, C, ...)
        if mu.ndim < 2:
            raise ValueError(f"Unexpected latent ndim: {mu.ndim} with shape {tuple(mu.shape)}")

        C = int(mu.shape[1]) if mu.ndim >= 2 else 1

        # Sum over batch + all trailing dims, keep channel
        dims = (0,) + tuple(range(2, mu.ndim))  # works for (B,C) too (dims=(0,))
        mu_sum_c = mu.sum(dim=dims).double().cpu()
        mu_sumsq_c = (mu * mu).sum(dim=dims).double().cpu()

        z_sum_c = z.sum(dim=dims).double().cpu()
        z_sumsq_c = (z * z).sum(dim=dims).double().cpu()

        if sum_mu_c is None:
            sum_mu_c = mu_sum_c.clone()
            sumsq_mu_c = mu_sumsq_c.clone()
            sum_z_c = z_sum_c.clone()
            sumsq_z_c = z_sumsq_c.clone()
        else:
            sum_mu_c += mu_sum_c
            sumsq_mu_c += mu_sumsq_c
            sum_z_c += z_sum_c
            sumsq_z_c += z_sumsq_c

        # count per channel
        trailing = int(np.prod(mu.shape[2:])) if mu.ndim > 2 else 1
        n_batch = int(mu.shape[0]) * trailing
        n_mu_c += n_batch
        n_z_c += n_batch

    def finalize(sum_, sumsq_, n_):
        mean = sum_ / max(n_, 1)
        var = sumsq_ / max(n_, 1) - mean * mean
        std = float(max(var, 1e-12) ** 0.5)
        return float(mean), std

    mu_mean, mu_std = finalize(sum_mu, sumsq_mu, n_mu)
    lv_mean, lv_std = finalize(sum_lv, sumsq_lv, n_lv)
    z_mean, z_std = finalize(sum_z, sumsq_z, n_z)

    # per-channel
    mu_mean_c = (sum_mu_c / max(n_mu_c, 1)).numpy().astype(np.float32)
    mu_var_c = (sumsq_mu_c / max(n_mu_c, 1) - (sum_mu_c / max(n_mu_c, 1)) ** 2).numpy()
    mu_std_c = np.sqrt(np.maximum(mu_var_c, 1e-12)).astype(np.float32)

    z_mean_c = (sum_z_c / max(n_z_c, 1)).numpy().astype(np.float32)
    z_var_c = (sumsq_z_c / max(n_z_c, 1) - (sum_z_c / max(n_z_c, 1)) ** 2).numpy()
    z_std_c = np.sqrt(np.maximum(z_var_c, 1e-12)).astype(np.float32)

    return {
        "used_batches": used,
        "latent_shape": latent_shape,
        "mu_mean": mu_mean,
        "mu_std": mu_std,
        "logvar_mean": lv_mean,
        "logvar_std": lv_std,
        "z_mean": z_mean,
        "z_std": z_std,
        "mu_mean_c": mu_mean_c,
        "mu_std_c": mu_std_c,
        "z_mean_c": z_mean_c,
        "z_std_c": z_std_c,
        "posterior": bool(posterior),
        "logvar_clamp": logvar_clamp,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="checkpoints/vae/20260224-201245/vae_last.pt")
    ap.add_argument("--out_dir", type=str, default="outputs/latent_stats/20260224-201245")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=0 if os.name == "nt" else 4)
    ap.add_argument("--B", type=int, default=4096)

    ap.add_argument("--latent_dim", type=int, default=64)
    ap.add_argument("--base_ch", type=int, default=32)
    ap.add_argument("--num_downsamples", type=int, default=2)

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--posterior", action="store_true", help="compute stats of z ~ q(z|x) instead of mu-only")
    ap.add_argument("--logvar_clamp", type=str, default="", help='e.g. "--logvar_clamp -10,6" or empty')
    ap.add_argument("--max_batches", type=int, default=0, help="0 = use all batches")

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (device.type == "cuda")

    # ---- checkpoint ----
    ckpt = torch.load(args.ckpt, map_location="cpu")
    state_dict = ckpt["state_dict"]

    H = int(ckpt.get("H", 128))
    W = int(ckpt.get("W", 128))
    T = int(ckpt.get("T", 32))
    flux_scale = float(ckpt["flux_scale"])
    flux_transform_mode = str(ckpt["flux_transform_mode"]).lower()

    scaler = FluxScaler(mode=flux_transform_mode, scale=flux_scale)

    # ---- optional clamp parsing ----
    logvar_clamp = None
    if args.logvar_clamp.strip():
        a, b = args.logvar_clamp.split(",")
        logvar_clamp = (float(a), float(b))

    max_batches = None if args.max_batches == 0 else int(args.max_batches)

    print("Loaded ckpt:", args.ckpt)
    print(f"device={device} amp={use_amp}")
    print(f"H={H} W={W} T={T} B={args.B}")
    print(f"scaler: mode={flux_transform_mode} scale={flux_scale:.6g}")
    print(f"posterior={args.posterior} logvar_clamp={logvar_clamp} max_batches={max_batches}")

    # ---- data ----
    raw_flux, _params_list = load_or_generate_heat_flux(H=H, W=W, T=T, B=args.B, save_every=128)
    assert raw_flux.shape == (args.B, T, 2, H, W), f"Unexpected raw_flux shape: {raw_flux.shape}"

    ds = VAEDataset(raw_flux=raw_flux, scaler=scaler, T=T, H=H, W=W)
    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=4 if args.num_workers > 0 else None,
    )

    # ---- model ----
    vae = VAE3D(
        latent_dim=args.latent_dim,
        in_ch=2,
        out_ch=2,
        base_ch=args.base_ch,
        num_downsamples=args.num_downsamples,
    ).to(device)
    vae.load_state_dict(state_dict, strict=True)
    vae.eval()

    # ---- stats ----
    stats = accumulate_latent_stats(
        dl=dl,
        vae=vae,
        device=device,
        use_amp=use_amp,
        posterior=bool(args.posterior),
        logvar_clamp=logvar_clamp,
        seed=int(args.seed),
        max_batches=max_batches,
    )

    C = int(stats["mu_mean_c"].shape[0])
    print("\n" + "=" * 90)
    print("LATENT NORMALIZATION (what your diffusion model should use)")
    print("=" * 90)
    print(f"latent_shape={stats['latent_shape']}  (C={C})  batches_used={stats['used_batches']}")
    print("\nGlobal scalar (all latent elements):")
    print(f"  mu_mean={stats['mu_mean']:+.6g}  mu_std={stats['mu_std']:.6g}")
    print(f"  z_mean ={stats['z_mean']:+.6g}  z_std ={stats['z_std']:.6g}   (posterior={stats['posterior']})")

    mu_std_c = stats["mu_std_c"]
    z_std_c = stats["z_std_c"]
    print("\nPer-channel std ranges:")
    print(f"  mu_std_c: min={mu_std_c.min():.6g}  p50={np.median(mu_std_c):.6g}  max={mu_std_c.max():.6g}")
    print(f"  z_std_c : min={z_std_c.min():.6g}  p50={np.median(z_std_c):.6g}  max={z_std_c.max():.6g}")

    # ---- save ----
    out_path = os.path.join(args.out_dir, "latent_norm.npz")
    np.savez_compressed(
        out_path,
        ckpt=args.ckpt,
        H=H, W=W, T=T, B=args.B,
        flux_scale=flux_scale,
        flux_transform_mode=flux_transform_mode,
        posterior=stats["posterior"],
        logvar_clamp=str(stats["logvar_clamp"]),
        latent_shape=np.array(stats["latent_shape"], dtype=np.int64),
        mu_mean=np.float32(stats["mu_mean"]),
        mu_std=np.float32(stats["mu_std"]),
        logvar_mean=np.float32(stats["logvar_mean"]),
        logvar_std=np.float32(stats["logvar_std"]),
        z_mean=np.float32(stats["z_mean"]),
        z_std=np.float32(stats["z_std"]),
        mu_mean_c=stats["mu_mean_c"],
        mu_std_c=stats["mu_std_c"],
        z_mean_c=stats["z_mean_c"],
        z_std_c=stats["z_std_c"],
    )
    print("\nSaved:", out_path)
    print("\nUse in diffusion:")
    print("  BEST (per-channel): z = (z - mean_c[None,:, ...]) / std_c[None,:, ...]")
    print("  SIMPLE (global):    z = (z - mean) / std")


if __name__ == "__main__":
    main()