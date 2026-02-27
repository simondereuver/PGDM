# src/analyze_cond_variation.py
import os
import json
import argparse
import time
from dataclasses import dataclass
from typing import Dict, Tuple, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.hc_dataloader import load_or_generate_heat_flux, LDMDataset, collate_fn_ldm_T
from src.data.scaling import FluxScaler


# ----------------------------
# Small online stats utilities
# ----------------------------
@dataclass
class Welford:
    """Online mean/std for vectors shaped (..., D)."""
    count: int
    mean: np.ndarray
    M2: np.ndarray

    @staticmethod
    def create(D: int):
        return Welford(count=0, mean=np.zeros((D,), dtype=np.float64), M2=np.zeros((D,), dtype=np.float64))

    def update(self, x: np.ndarray):
        """
        x: (N, D) float
        """
        if x.ndim != 2:
            raise ValueError(f"Welford.update expects (N,D), got {x.shape}")
        for i in range(x.shape[0]):
            self.count += 1
            xi = x[i].astype(np.float64)
            delta = xi - self.mean
            self.mean += delta / self.count
            delta2 = xi - self.mean
            self.M2 += delta * delta2

    def finalize(self) -> Tuple[np.ndarray, np.ndarray]:
        var = self.M2 / max(self.count - 1, 1)
        std = np.sqrt(np.maximum(var, 1e-12))
        return self.mean.astype(np.float32), std.astype(np.float32)


@dataclass
class MinMax:
    mn: np.ndarray
    mx: np.ndarray

    @staticmethod
    def create(D: int):
        return MinMax(
            mn=np.full((D,), np.inf, dtype=np.float64),
            mx=np.full((D,), -np.inf, dtype=np.float64),
        )

    def update(self, x: np.ndarray):
        # x: (..., D) or (D,)
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            self.mn = np.minimum(self.mn, x)
            self.mx = np.maximum(self.mx, x)
        else:
            # reduce over all but last dim
            xmn = x.reshape(-1, x.shape[-1]).min(axis=0)
            xmx = x.reshape(-1, x.shape[-1]).max(axis=0)
            self.mn = np.minimum(self.mn, xmn)
            self.mx = np.maximum(self.mx, xmx)


def load_scaler_from_vae_ckpt(ckpt_path: str) -> Tuple[FluxScaler, Dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu")

    if "flux_scale" not in ckpt:
        raise KeyError("VAE checkpoint missing 'flux_scale'")

    flux_scale = float(ckpt["flux_scale"])
    flux_transform_mode = ckpt.get("flux_transform_mode", None)
    if flux_transform_mode is None:
        flux_transform_mode = ckpt.get("flux_scale_mode", "std")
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


def corrcoef(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson corr of two 1D arrays (same length)."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = (np.sqrt((a * a).mean()) * np.sqrt((b * b).mean())) + 1e-12
    return float((a * b).mean() / denom)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--vae-ckpt", type=str, required=True)
    p.add_argument("--H", type=int, default=128)
    p.add_argument("--W", type=int, default=128)
    p.add_argument("--T", type=int, default=32)
    p.add_argument("--B", type=int, default=4096)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--n_batches", type=int, default=200)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--save_every", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_root", type=str, default="data/heat_conduction")
    p.add_argument("--out_json", type=str, default="")
    p.add_argument("--max_store", type=int, default=4096, help="Store up to N samples for correlation checks.")
    args = p.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    scaler, scaler_meta = load_scaler_from_vae_ckpt(args.vae_ckpt)
    print("[VAE ckpt scaler]", scaler_meta)

    raw_flux, params_list = load_or_generate_heat_flux(
        H=args.H, W=args.W, T=args.T, B=args.B,
        data_root=args.data_root,
        include_T=False,
        save_every=int(args.save_every),
        seed=int(args.seed),
    )

    # dataset (CPU)
    ds = LDMDataset(
        raw_flux=raw_flux,
        raw_T=None,
        params_list=params_list,
        scaler=scaler,
        T=args.T,
        H=args.H,
        W=args.W,
    )

    # NOTE: your LDMDataset currently prints debug for idx<3.
    # With shuffle=False it will only print once in the very first batch.
    dl = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        drop_last=False,
        persistent_workers=(int(args.num_workers) > 0),
        prefetch_factor=4 if int(args.num_workers) > 0 else None,
        collate_fn=collate_fn_ldm_T,
    )

    # expected conditioning sizes
    Cc = 8
    Dv = 6
    map_names = ["k", "logk", "invk", "gradk", "blob", "sdist", "radial", "source"]
    vec_names = ["spower_norm", "r_norm", "mean_k", "std_k", "area_frac", "source_density"]

    # online stats
    vec_stats = Welford.create(Dv)
    vec_minmax = MinMax.create(Dv)

    # per-map-channel: stats of (per-sample spatial mean), (per-sample spatial std), (per-sample nonzero frac)
    map_mean_stats = Welford.create(Cc)
    map_std_stats = Welford.create(Cc)
    map_nz_stats = Welford.create(Cc)
    map_minmax = MinMax.create(Cc)

    # store a subset for correlations/debugging
    store_vec = []
    store_mapmeans = []
    store_mapstds = []

    t0 = time.time()
    seen_batches = 0
    seen_samples = 0

    for bi, batch in enumerate(dl):
        if seen_batches >= int(args.n_batches):
            break

        x0, cond = batch
        # cond: maps (B,C,H,W), vec (B,D), plus legacy
        maps = cond["maps"]
        vec = cond["vec"]

        if maps.shape[1] != Cc:
            raise ValueError(f"cond['maps'] C={maps.shape[1]} but expected {Cc}")
        if vec.shape[1] != Dv:
            raise ValueError(f"cond['vec'] D={vec.shape[1]} but expected {Dv}")

        B = maps.shape[0]
        seen_batches += 1
        seen_samples += B

        # move to CPU numpy (already CPU, but be safe)
        maps_np = maps.detach().cpu().numpy().astype(np.float32)  # (B,C,H,W)
        vec_np = vec.detach().cpu().numpy().astype(np.float32)    # (B,D)

        # vec stats
        vec_stats.update(vec_np)
        vec_minmax.update(vec_np)

        # per-sample spatial summaries for maps
        # mean/std over H,W
        map_means = maps_np.mean(axis=(2, 3))  # (B,C)
        map_stds = maps_np.std(axis=(2, 3))    # (B,C)
        map_nz = (np.abs(maps_np) > 1e-8).mean(axis=(2, 3))  # (B,C) fraction nonzero

        map_mean_stats.update(map_means)
        map_std_stats.update(map_stds)
        map_nz_stats.update(map_nz)

        # global min/max per channel over elements
        map_minmax.update(maps_np.reshape(B, Cc, -1).transpose(0, 2, 1).reshape(-1, Cc))

        # store
        if len(store_vec) < int(args.max_store):
            take = min(B, int(args.max_store) - len(store_vec))
            store_vec.append(vec_np[:take])
            store_mapmeans.append(map_means[:take])
            store_mapstds.append(map_stds[:take])

        if (bi + 1) % 25 == 0:
            dt = time.time() - t0
            print(f"[{bi+1:04d} batches] samples={seen_samples} elapsed={dt:.1f}s")

    vec_mean, vec_std = vec_stats.finalize()
    mmn, mmx = vec_minmax.mn.astype(np.float32), vec_minmax.mx.astype(np.float32)

    m_mean, m_mean_std = map_mean_stats.finalize()
    m_std_mean, m_std_std = map_std_stats.finalize()
    nz_mean, nz_std = map_nz_stats.finalize()
    map_mn, map_mx = map_minmax.mn.astype(np.float32), map_minmax.mx.astype(np.float32)

    # correlations (basic sanity)
    store_vec = np.concatenate(store_vec, axis=0) if store_vec else np.zeros((0, Dv), np.float32)
    store_mapmeans = np.concatenate(store_mapmeans, axis=0) if store_mapmeans else np.zeros((0, Cc), np.float32)

    # Useful checks:
    # - vec mean_k vs map channel0 mean (k_map)
    # - vec area_frac vs map blob mean (channel 4) (blob fraction)
    corrs = {}
    if store_vec.shape[0] >= 8:
        corrs["corr(vec.mean_k, mapmean.k)"] = corrcoef(store_vec[:, 2], store_mapmeans[:, 0])
        corrs["corr(vec.area_frac, mapmean.blob)"] = corrcoef(store_vec[:, 4], store_mapmeans[:, 4])
        corrs["corr(vec.spower, mapmean.source)"] = corrcoef(store_vec[:, 0], store_mapmeans[:, 7])

    # uniqueness-ish (rounded)
    uniq = {}
    if store_vec.shape[0] > 0:
        v_rounded = np.round(store_vec, 4)
        uniq["vec_unique_rows_round4"] = int(np.unique(v_rounded, axis=0).shape[0])
        uniq["vec_total_rows"] = int(v_rounded.shape[0])

        mm_rounded = np.round(store_mapmeans, 4)
        uniq["mapmeans_unique_rows_round4"] = int(np.unique(mm_rounded, axis=0).shape[0])
        uniq["mapmeans_total_rows"] = int(mm_rounded.shape[0])

    # pretty print
    print("\n==================== CONDITION VARIATION REPORT ====================")
    print(f"batches_used={seen_batches} samples_used={seen_samples}")
    print("\n[vec] dims:", vec_names)
    for i, n in enumerate(vec_names):
        print(f"  {n:>14s}: mean={vec_mean[i]:+.4f} std={vec_std[i]:.4f}  min={mmn[i]:+.4f} max={mmx[i]:+.4f}")

    print("\n[maps] channels:", map_names)
    print("  (stats of per-sample spatial MEAN, per-sample spatial STD, and nonzero-fraction)")
    for c, n in enumerate(map_names):
        print(
            f"  {n:>6s}: "
            f"mean(mean)={m_mean[c]:+.4f}  std(mean)={m_mean_std[c]:.4f} | "
            f"mean(std)={m_std_mean[c]:.4f} std(std)={m_std_std[c]:.4f} | "
            f"mean(nz)={nz_mean[c]:.4f} std(nz)={nz_std[c]:.4f} | "
            f"global_min={map_mn[c]:+.4f} global_max={map_mx[c]:+.4f}"
        )

    if corrs:
        print("\n[correlations sanity]")
        for k, v in corrs.items():
            print(f"  {k}: {v:+.4f}")

    if uniq:
        print("\n[uniqueness sanity (rounded 1e-4)]")
        for k, v in uniq.items():
            print(f"  {k}: {v}")

    report = {
        "meta": {
            "vae_ckpt": args.vae_ckpt,
            "scaler": scaler_meta,
            "H": args.H, "W": args.W, "T": args.T, "B": args.B,
            "batch_size": args.batch_size,
            "n_batches": seen_batches,
            "samples_used": seen_samples,
        },
        "vec": {
            "names": vec_names,
            "mean": vec_mean.tolist(),
            "std": vec_std.tolist(),
            "min": mmn.tolist(),
            "max": mmx.tolist(),
        },
        "maps": {
            "names": map_names,
            "mean_of_spatial_mean": m_mean.tolist(),
            "std_of_spatial_mean": m_mean_std.tolist(),
            "mean_of_spatial_std": m_std_mean.tolist(),
            "std_of_spatial_std": m_std_std.tolist(),
            "mean_of_nonzero_frac": nz_mean.tolist(),
            "std_of_nonzero_frac": nz_std.tolist(),
            "global_min": map_mn.tolist(),
            "global_max": map_mx.tolist(),
        },
        "sanity": {
            "correlations": corrs,
            "uniqueness": uniq,
        }
    }

    if args.out_json:
        out_path = args.out_json
    else:
        out_dir = os.path.join("runs", "cond")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"cond_report_{int(time.time())}.json")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved report:", out_path)


if __name__ == "__main__":
    main()