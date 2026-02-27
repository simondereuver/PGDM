import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from src.data.hc_dataloader import load_or_generate_heat_flux, build_cond_from_params
from src.data.scaling import FluxScaler
from src.diffusion.VAE import VAE3D
from src.diffusion.model_unet import Unet
from src.diffusion.diffusion import ScheduleLogLinear, samples_edm_heun
from src.diffusion.embeddings import SigmaEmbedderSinCos


def save_overfit_plots(flux_gt, flux_pred, out_dir, seq_index, tag):
    os.makedirs(out_dir, exist_ok=True)
    T = int(flux_gt.shape[0])
    frame_ids = sorted(set([0, T // 2, T - 1]))

    err = flux_pred - flux_gt
    mae_t = np.mean(np.abs(err), axis=(1, 2, 3))
    mse_t = np.mean(err**2, axis=(1, 2, 3))

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(mae_t, label="MAE(t)")
    ax.plot(mse_t, label="MSE(t)")
    ax.set_title(f"{tag}: errors vs time (seq={seq_index})")
    ax.set_xlabel("t")
    ax.set_ylabel("error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    p = os.path.join(out_dir, f"errors_over_time_{tag}.png")
    fig.tight_layout()
    fig.savefig(p, dpi=140)
    plt.close(fig)

    for ch, ch_name in [(0, "qx"), (1, "qy")]:
        vmin = float(min(flux_gt[:, ch].min(), flux_pred[:, ch].min()))
        vmax = float(max(flux_gt[:, ch].max(), flux_pred[:, ch].max()))
        eabs_max = float(np.abs(err[:, ch]).max())

        nrows = len(frame_ids)
        fig, axes = plt.subplots(nrows=nrows, ncols=3, figsize=(11, 3.2 * nrows))
        if nrows == 1:
            axes = np.expand_dims(axes, axis=0)

        for row, t in enumerate(frame_ids):
            ax0, ax1, ax2 = axes[row]
            im0 = ax0.imshow(flux_gt[t, ch], cmap="coolwarm", vmin=vmin, vmax=vmax)
            im1 = ax1.imshow(flux_pred[t, ch], cmap="coolwarm", vmin=vmin, vmax=vmax)
            im2 = ax2.imshow(err[t, ch], cmap="bwr", vmin=-eabs_max, vmax=eabs_max)

            ax0.set_title(f"GT {ch_name} t={t}")
            ax1.set_title(f"Pred {ch_name} t={t}")
            ax2.set_title(f"Err {ch_name} t={t}")
            for a in (ax0, ax1, ax2):
                a.set_xticks([])
                a.set_yticks([])

            fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.02)
            fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.02)
            fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.02)

        fig.suptitle(f"{tag}: qualitative check ({ch_name}), seq={seq_index}")
        fig.tight_layout()
        p = os.path.join(out_dir, f"frames_{ch_name}_{tag}.png")
        fig.savefig(p, dpi=140)
        plt.close(fig)


def _resolve_latent_scale(z_gt: torch.Tensor, mode: str, explicit: float | None) -> float:
    """
    Match training:
      z_scale = z_single.std()
      z_norm  = z / z_scale
    Here z_gt is (1,C,T,H,W), so use z_gt[0].std().
    """
    if explicit is not None:
        return float(max(explicit, 1e-12))

    mode = str(mode).lower()
    if mode == "none":
        return 1.0
    if mode == "auto":
        return float(max(z_gt[0].std().detach().cpu().item(), 1e-12))
    raise ValueError("latent-scale-mode must be 'none' or 'auto'")


def _karras_sigmas(*, sigma_max: float, sigma_min: float, steps: int, rho: float, device, dtype):
    """
    Returns (steps+1) descending sigmas ending with 0.0
    """
    steps = int(steps)
    ramp = torch.linspace(0, 1, steps + 1, device=device, dtype=dtype)
    s_max_r = sigma_max ** (1.0 / rho)
    s_min_r = sigma_min ** (1.0 / rho)
    sigmas = (s_max_r + ramp * (s_min_r - s_max_r)) ** rho
    sigmas[-1] = torch.tensor(0.0, device=device, dtype=dtype)
    return sigmas


def _ensure_sigma_shape(sigmas: torch.Tensor, *, sigma_max: float, device) -> torch.Tensor:
    """
    Ensure:
      - descending
      - last = 0
      - first = sigma_max (exact)
    """
    sigmas = sigmas.to(device)
    if sigmas.ndim != 1:
        sigmas = sigmas.flatten()

    # If schedule returned length==steps (no terminal 0), append 0
    if sigmas.numel() >= 1 and float(sigmas[-1].detach().cpu()) != 0.0:
        sigmas = torch.cat([sigmas, torch.zeros(1, device=device, dtype=sigmas.dtype)], dim=0)

    sigmas[0] = torch.tensor(float(sigma_max), device=device, dtype=sigmas.dtype)
    sigmas[-1] = torch.tensor(0.0, device=device, dtype=sigmas.dtype)
    return sigmas


def _make_sigmas(
    *,
    schedule: ScheduleLogLinear,
    sigma_min: float,
    sigma_max: float,
    steps: int,
    kind: str,
    rho: float,
    device,
) -> torch.Tensor:
    kind = str(kind).lower()
    if kind == "loglinear":
        sigmas = schedule.sample_sigmas(int(steps))
        sigmas = _ensure_sigma_shape(sigmas, sigma_max=sigma_max, device=device)
        return sigmas

    if kind == "karras":
        sigmas = _karras_sigmas(
            sigma_max=float(sigma_max),
            sigma_min=float(sigma_min),
            steps=int(steps),
            rho=float(rho),
            device=device,
            dtype=torch.float32,
        )
        sigmas = _ensure_sigma_shape(sigmas, sigma_max=sigma_max, device=device)
        return sigmas

    raise ValueError("--sigma-schedule must be 'loglinear' or 'karras'")


@torch.no_grad()
def _run_sampling_and_decode(
    *,
    tag: str,
    model: Unet,
    vae: VAE3D,
    scaler: FluxScaler,
    flux_phys: np.ndarray,
    flux_trans: np.ndarray,
    z_gt: torch.Tensor,          # (1,64,T,Hl,Wl) UNNORMALIZED mu
    z_scale: float,
    sigmas: torch.Tensor,
    cond_eval: dict[str, torch.Tensor],
    xt0: torch.Tensor | None,    # None => pure noise inside sampler
    s_churn: float,
    s_tmin: float,
    s_tmax: float,
    s_noise: float,
    debug_print: bool,
):
    # DM space normalized
    z_gt_n = z_gt / z_scale

    xt_final = None
    for xt in samples_edm_heun(
        model=model,
        sigmas=sigmas,
        batchsize=1,
        xt=xt0,
        cond=cond_eval,
        s_churn=float(s_churn),
        s_tmin=float(s_tmin),
        s_tmax=float(s_tmax),
        s_noise=float(s_noise),
        debug_print=bool(debug_print),
    ):
        xt_final = xt
    assert xt_final is not None

    lat_mse = float(F.mse_loss(xt_final, z_gt_n).detach().cpu().item())
    xt_std_n = float(xt_final.std().detach().cpu().item())
    z_std_n = float(z_gt_n.std().detach().cpu().item())
    print(f"[{tag}] latent MSE (norm)={lat_mse:.6e} | xt_std_n={xt_std_n:.3e} | z_std_n={z_std_n:.3e}")

    # unnormalize for VAE decode
    xt_decode = xt_final * z_scale

    recon_trans = vae.decoder(xt_decode)  # (1,2,T,H,W)
    recon_trans_np = recon_trans.detach().cpu().numpy()[0].transpose(1, 0, 2, 3).astype(np.float32)
    recon_phys_np = scaler.inverse_np(recon_trans_np)

    mse_trans = float(np.mean((recon_trans_np - flux_trans) ** 2))
    mse_phys = float(np.mean((recon_phys_np - flux_phys) ** 2))
    mae_phys = float(np.mean(np.abs(recon_phys_np - flux_phys)))

    return {
        "recon_phys_np": recon_phys_np,
        "mse_trans": mse_trans,
        "mse_phys": mse_phys,
        "mae_phys": mae_phys,
        "lat_mse": lat_mse,
        "xt_std_n": xt_std_n,
        "z_std_n": z_std_n,
    }


def main():
    p = argparse.ArgumentParser(description="Eval overfit DM checkpoint (pure noise + denoise-from-noisy-x0).")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--dataset-b", type=int, default=4096)
    p.add_argument("--data-seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=128)
    p.add_argument("--sample-steps", type=int, default=200)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--debug-print", action="store_true")

    # churn
    p.add_argument("--s-churn", type=float, default=0.0)
    p.add_argument("--s-tmin", type=float, default=0.0)
    p.add_argument("--s-tmax", type=float, default=1e9)
    p.add_argument("--s-noise", type=float, default=1.0)

    # latent normalization
    p.add_argument("--latent-scale-mode", choices=["none", "auto"], default="auto")
    p.add_argument("--latent-scale", type=float, default=None)

    # sigma schedule
    p.add_argument("--sigma-schedule", choices=["karras", "loglinear"], default="karras")
    p.add_argument("--rho", type=float, default=7.0)

    args = p.parse_args()
    assert os.path.exists(args.ckpt), f"Missing checkpoint: {args.ckpt}"

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    overfit_ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg = overfit_ckpt.get("config", {})

    H = int(cfg.get("H", 128))
    W = int(cfg.get("W", 128))
    T = int(cfg.get("T", 32))
    seq_index = int(overfit_ckpt.get("seq_index", 0))

    channels = cfg.get("channels", [64, 128, 128, 64])
    attn_resolutions = cfg.get("attn_resolutions", [])
    num_res_blocks = int(cfg.get("num_res_blocks", 2))
    sigma_min = float(cfg.get("sigma_min", 0.02))
    sigma_max = float(cfg.get("sigma_max", 1.5))

    print(f"Loaded ckpt seq_index={seq_index} | H={H} W={W} T={T}")
    print(f"Schedule: sigma_min={sigma_min} sigma_max={sigma_max} steps={args.sample_steps} kind={args.sigma_schedule} rho={args.rho}")

    # ---- VAE + scaler ----
    vae_ckpt_path = overfit_ckpt["vae_ckpt"]
    assert os.path.exists(vae_ckpt_path), f"Missing VAE checkpoint: {vae_ckpt_path}"
    vae_ckpt = torch.load(vae_ckpt_path, map_location="cpu")

    scaler_meta = overfit_ckpt.get("flux_scaler", {})
    flux_scale = float(scaler_meta.get("flux_scale", vae_ckpt.get("flux_scale", 1.0)))
    flux_mode = str(scaler_meta.get("flux_transform_mode", vae_ckpt.get("flux_transform_mode", "std"))).lower()
    flux_eps = float(scaler_meta.get("flux_scaler_eps", vae_ckpt.get("flux_scaler_eps", 1e-12)))
    scaler = FluxScaler(mode=flux_mode, scale=flux_scale, eps=flux_eps)
    print(f"FluxScaler: mode={flux_mode} scale={flux_scale:.6e} eps={flux_eps:.1e}")

    # ---- Load the exact sequence ----
    raw_flux, params_list = load_or_generate_heat_flux(
        H=H, W=W, T=T,
        B=int(args.dataset_b),
        include_T=False,
        save_every=int(args.save_every),
        seed=int(args.data_seed),
    )
    assert 0 <= seq_index < len(params_list), (
        f"seq_index={seq_index} out of range for params_list length={len(params_list)}. Increase --dataset-b."
    )

    flux_phys = np.asarray(raw_flux[seq_index]).astype(np.float32)
    flux_trans = scaler.forward_np(flux_phys).astype(np.float32)

    # ---- Conditioning not used => zero it ----
    cond_single = build_cond_from_params(params_list[seq_index], T=T, H=H, W=W)
    cond_single = {k: torch.zeros_like(v) for k, v in cond_single.items()}
    cond_eval = {k: v.unsqueeze(0).to(device) for k, v in cond_single.items()}

    # ---- VAE ----
    vae = VAE3D(latent_dim=64, in_ch=2, out_ch=2, base_ch=32, num_downsamples=2).to(device)
    vae.load_state_dict(vae_ckpt["state_dict"])
    vae.eval()

    # ---- z_gt (mu) ----
    x0_flux = torch.from_numpy(flux_trans).permute(1, 0, 2, 3).unsqueeze(0).float().to(device)
    with torch.no_grad():
        mu, _ = vae.encoder(x0_flux)
        z_gt = mu

    z_scale = _resolve_latent_scale(z_gt, args.latent_scale_mode, args.latent_scale)
    print(
        f"[latent norm] mode={args.latent_scale_mode} z_scale={z_scale:.6f} "
        f"z_std_before={z_gt[0].std().item():.3f} z_std_after={(z_gt[0]/z_scale).std().item():.3f}"
    )

    # ---- DM ----
    model = Unet(
        in_dim=H // 4,
        in_ch=64,
        out_ch=64,
        seq_len=T,
        temb_ch=512,
        sig_embed=SigmaEmbedderSinCos(512),
        channels=channels,
        attn_resolutions=attn_resolutions,
        num_res_blocks=num_res_blocks,
        dropout=float(cfg.get("dropout", 0.0)),
        cond_map_channels=3,
        debug_shapes=False,
        debug_max_forwards=0,
    ).to(device)
    model.load_state_dict(overfit_ckpt["state_dict"])
    model.eval()

    schedule = ScheduleLogLinear(N=1000, sigma_min=sigma_min, sigma_max=sigma_max)
    sigmas = _make_sigmas(
        schedule=schedule,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        steps=int(args.sample_steps),
        kind=args.sigma_schedule,
        rho=float(args.rho),
        device=device,
    )

    print(
        "SIGMAS CHECK:",
        "len=", len(sigmas),
        "s0=", float(sigmas[0]),
        "s1=", float(sigmas[1]),
        "s_end=", float(sigmas[-1]),
        "descending? ", bool(torch.all(sigmas[:-1] >= sigmas[1:])),
    )

    out_dir = os.path.join("runs", "dm", "overfit_single", "eval")
    os.makedirs(out_dir, exist_ok=True)

    # (A) pure noise
    print("\n=== (A) PURE NOISE SAMPLING ===")
    res_pure = _run_sampling_and_decode(
        tag="pure_noise",
        model=model, vae=vae, scaler=scaler,
        flux_phys=flux_phys, flux_trans=flux_trans,
        z_gt=z_gt, z_scale=z_scale,
        sigmas=sigmas,
        cond_eval=cond_eval,
        xt0=None,
        s_churn=args.s_churn, s_tmin=args.s_tmin, s_tmax=args.s_tmax, s_noise=args.s_noise,
        debug_print=args.debug_print,
    )
    print(f"[pure_noise] transformed_MSE={res_pure['mse_trans']:.6e} physical_MSE={res_pure['mse_phys']:.6e} physical_MAE={res_pure['mae_phys']:.6e}")
    save_overfit_plots(flux_phys, res_pure["recon_phys_np"], out_dir, seq_index, "pure_noise")

    # (B) denoise-from-noisy-x0 diagnostic
    print("\n=== (B) DENOISE FROM NOISY-X0 (DIAGNOSTIC) ===")
    z_gt_n = z_gt / z_scale
    eps = torch.randn_like(z_gt_n)
    xt0 = z_gt_n + float(sigma_max) * eps

    sigmas_test = sigmas.clone()
    sigmas_test[0] = torch.tensor(float(sigma_max), device=device, dtype=sigmas_test.dtype)

    res_dn = _run_sampling_and_decode(
        tag="denoise_x0",
        model=model, vae=vae, scaler=scaler,
        flux_phys=flux_phys, flux_trans=flux_trans,
        z_gt=z_gt, z_scale=z_scale,
        sigmas=sigmas_test,
        cond_eval=cond_eval,
        xt0=xt0,
        s_churn=args.s_churn, s_tmin=args.s_tmin, s_tmax=args.s_tmax, s_noise=args.s_noise,
        debug_print=args.debug_print,
    )
    print(f"[denoise_x0] transformed_MSE={res_dn['mse_trans']:.6e} physical_MSE={res_dn['mse_phys']:.6e} physical_MAE={res_dn['mae_phys']:.6e}")
    save_overfit_plots(flux_phys, res_dn["recon_phys_np"], out_dir, seq_index, "denoise_x0")

    print("\n=== SUMMARY ===")
    print(f"checkpoint={args.ckpt}")
    print(f"seq_index={seq_index}")
    print(f"latent_scale_mode={args.latent_scale_mode} latent_scale={z_scale:.6g}")
    print(f"sigma_schedule={args.sigma_schedule} rho={args.rho}")
    print(f"PURE:    lat_mse={res_pure['lat_mse']:.3e} xt_std_n={res_pure['xt_std_n']:.3e} phys_mae={res_pure['mae_phys']:.3e}")
    print(f"DENOISE: lat_mse={res_dn['lat_mse']:.3e} xt_std_n={res_dn['xt_std_n']:.3e} phys_mae={res_dn['mae_phys']:.3e}")
    print(f"Saved eval plots to: {out_dir}")


if __name__ == "__main__":
    main()