import argparse
import json
import os
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from src.run_heat import run_heat

def _safe_float(x, default: float) -> float:
    try:
        return float(x)
    except Exception:
        return float(default)


def load_npz_list(in_dir: str) -> Tuple[List[str], Dict[str, dict]]:
    manifest_path = os.path.join(in_dir, "manifest.json")
    meta_by_npz: Dict[str, dict] = {}

    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        if isinstance(manifest.get("items", None), list):
            files = []
            for item in manifest["items"]:
                npz_name = str(item.get("npz", "")).strip()
                if not npz_name:
                    continue
                files.append(os.path.join(in_dir, npz_name))
                meta_by_npz[npz_name] = item
            if files:
                return files, meta_by_npz

        if isinstance(manifest.get("files", None), list):
            files = []
            for fobj in manifest["files"]:
                npz_name = str(fobj.get("npz", "")).strip()
                if not npz_name:
                    continue
                files.append(os.path.join(in_dir, npz_name))
                meta_by_npz[npz_name] = fobj
            if files:
                return files, meta_by_npz

    files = sorted(os.path.join(in_dir, fn) for fn in os.listdir(in_dir) if fn.endswith(".npz"))
    return files, meta_by_npz


def canon_flux_TC(x: np.ndarray) -> np.ndarray:
    """
    Canonicalize flux to shape (T, C, H, W).

    Accepts either:
      - (C, T, H, W)
      - (T, C, H, W)

    Supports C in {2, 4}
      2: (qx, qy)
      4: (qx_p, qx_m, qy_p, qy_m)
    """
    if x.ndim != 4:
        raise ValueError(f"flux must be 4D, got {x.shape}")

    valid_c = {2, 4}

    if x.shape[0] in valid_c:
        return np.transpose(x, (1, 0, 2, 3))

    if x.shape[1] in valid_c:
        return x

    raise ValueError(f"Can't interpret flux shape {x.shape}; expected channel dim 2 or 4")


def face_to_center_flux(flux: np.ndarray) -> np.ndarray:
    """
    Convert canonical flux (T,C,H,W) to cell-centered 2-channel flux (T,2,H,W).

    If C == 2:
      returns unchanged.

    If C == 4:
      interprets channels as:
        0: qx_p
        1: qx_m
        2: qy_p
        3: qy_m
      and returns:
        qx = 0.5 * (qx_p + qx_m)
        qy = 0.5 * (qy_p + qy_m)
    """
    if flux.ndim != 4:
        raise ValueError(f"Expected (T,C,H,W), got {flux.shape}")

    T, C, H, W = flux.shape

    if C == 2:
        return flux

    if C == 4:
        qx = 0.5 * (flux[:, 0] + flux[:, 1])
        qy = 0.5 * (flux[:, 2] + flux[:, 3])
        return np.stack([qx, qy], axis=1)

    raise ValueError(f"Unsupported channel count C={C}; expected 2 or 4")


def flux_mse(flux_gt: np.ndarray, flux_pred: np.ndarray):
    """
    Compare canonical flux tensors directly in their stored channel space.
    Works for both 2-channel and 4-channel flux.
    """
    diff = flux_pred - flux_gt
    mse_t = np.mean(diff * diff, axis=(1, 2, 3))
    mse_all = float(np.mean(mse_t))
    mae_all = float(np.mean(np.abs(diff)))
    return mse_all, mse_t, mae_all


def tensor_stats(x: np.ndarray) -> dict:
    return {
        "min": float(np.min(x)),
        "max": float(np.max(x)),
        "mean": float(np.mean(x)),
        "std": float(np.std(x)),
        "mean_abs": float(np.mean(np.abs(x))),
    }


def set_black_style(fig, axes):
    fig.patch.set_facecolor("black")
    for ax in axes:
        ax.set_facecolor("black")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)


def animate_flux_single(
    flux: np.ndarray,
    *,
    dt_saved: float,
    title: str,
    scale: float = 50.0,
    stride: int | None = None,
    arrow_color: str = "cyan",
    title_color: str = "white",
):
    """
    flux must be canonical shape (T,C,H,W), with C in {2,4}.
    If C == 4, it is converted to cell-centered 2-channel flux for quiver display.
    """
    flux_vis = face_to_center_flux(flux)  # (T,2,H,W)

    T, _, H, W = flux_vis.shape
    if stride is None:
        stride = max(1, W // 32)

    y, x = np.mgrid[0:H:stride, 0:W:stride]

    plt.ion()
    fig, ax = plt.subplots(figsize=(6, 6))
    set_black_style(fig, [ax])

    ax.set_aspect("equal")
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_title(f"{title} | t=0", color=title_color)

    qx = flux_vis[0, 0, ::stride, ::stride]
    qy = flux_vis[0, 1, ::stride, ::stride]
    quiv = ax.quiver(x, y, qx, qy, color=arrow_color, scale=scale)

    for t in range(T):
        start = time.time()
        quiv.set_UVC(flux_vis[t, 0, ::stride, ::stride], flux_vis[t, 1, ::stride, ::stride])
        ax.set_title(f"{title} | t = {t * dt_saved:.3f}", color=title_color)
        fig.canvas.draw()
        fig.canvas.flush_events()
        elapsed = time.time() - start
        time.sleep(max(0.0, dt_saved - elapsed))

    plt.ioff()
    plt.show()


def animate_flux_side_by_side(
    flux_gt: np.ndarray,
    flux_pred: np.ndarray,
    *,
    dt_saved: float,
    title_left: str = "GT",
    title_right: str = "Pred",
    scale: float = 50.0,
    stride: int | None = None,
    arrow_color: str = "cyan",
    title_color: str = "white",
):
    """
    flux_gt, flux_pred must be canonical shape (T,C,H,W), with C in {2,4}.
    If C == 4, they are converted to cell-centered 2-channel flux for quiver display.
    """
    if flux_gt.shape != flux_pred.shape:
        raise ValueError(f"shape mismatch: gt {flux_gt.shape} vs pred {flux_pred.shape}")

    flux_gt_vis = face_to_center_flux(flux_gt)
    flux_pred_vis = face_to_center_flux(flux_pred)

    T, _, H, W = flux_gt_vis.shape
    if stride is None:
        stride = max(1, W // 32)

    y, x = np.mgrid[0:H:stride, 0:W:stride]

    plt.ion()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 6))
    set_black_style(fig, [axL, axR])

    for ax in (axL, axR):
        ax.set_aspect("equal")
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)

    axL.set_title(f"{title_left} | t=0", color=title_color)
    axR.set_title(f"{title_right} | t=0", color=title_color)

    quivL = axL.quiver(
        x, y,
        flux_gt_vis[0, 0, ::stride, ::stride],
        flux_gt_vis[0, 1, ::stride, ::stride],
        color=arrow_color,
        scale=scale,
    )
    quivR = axR.quiver(
        x, y,
        flux_pred_vis[0, 0, ::stride, ::stride],
        flux_pred_vis[0, 1, ::stride, ::stride],
        color=arrow_color,
        scale=scale,
    )

    for t in range(T):
        start = time.time()
        quivL.set_UVC(
            flux_gt_vis[t, 0, ::stride, ::stride],
            flux_gt_vis[t, 1, ::stride, ::stride],
        )
        quivR.set_UVC(
            flux_pred_vis[t, 0, ::stride, ::stride],
            flux_pred_vis[t, 1, ::stride, ::stride],
        )
        axL.set_title(f"{title_left} | t = {t * dt_saved:.3f}", color=title_color)
        axR.set_title(f"{title_right} | t = {t * dt_saved:.3f}", color=title_color)
        fig.canvas.draw()
        fig.canvas.flush_events()
        elapsed = time.time() - start
        time.sleep(max(0.0, dt_saved - elapsed))

    plt.ioff()
    plt.show()


def print_stats_block(
    name: str,
    gt_stats: dict,
    pred_stats: dict,
    mse_all: float,
    mae_all: float,
    mse_t: np.ndarray,
    channels: int,
):
    print(f"\n=== {name} ===")
    print(f"channels: {channels}")
    print(f"MSE(all): {mse_all:.6e} | MAE(all): {mae_all:.6e}")
    print(f"MSE(t): mean={float(mse_t.mean()):.6e} min={float(mse_t.min()):.6e} max={float(mse_t.max()):.6e}")
    print(
        "GT   : "
        f"min={gt_stats['min']:.6e} max={gt_stats['max']:.6e} "
        f"mean={gt_stats['mean']:.6e} std={gt_stats['std']:.6e} mean|x|={gt_stats['mean_abs']:.6e}"
    )
    print(
        "Pred : "
        f"min={pred_stats['min']:.6e} max={pred_stats['max']:.6e} "
        f"mean={pred_stats['mean']:.6e} std={pred_stats['std']:.6e} mean|x|={pred_stats['mean_abs']:.6e}"
    )
    print(
        "Delta(Pred-GT): "
        f"dmin={pred_stats['min']-gt_stats['min']:.6e} "
        f"dmax={pred_stats['max']-gt_stats['max']:.6e} "
        f"dmean={pred_stats['mean']-gt_stats['mean']:.6e} "
        f"dstd={pred_stats['std']-gt_stats['std']:.6e}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=str, required=True)
    ap.add_argument("--limit", type=int, default=0, help="0 = all files")
    ap.add_argument("--mode", type=str, default="side_by_side", choices=["side_by_side", "sequential"])
    ap.add_argument("--scale", type=float, default=50.0, help="matplotlib quiver scale (smaller => longer arrows)")
    ap.add_argument("--stride", type=int, default=0, help="0=auto, else grid step (e.g. 8)")
    ap.add_argument("--dt_default", type=float, default=0.05, help="fallback dt if not present in npz/manifest")
    ap.add_argument("--no_anim", action="store_true", help="Only print summaries, skip animations")
    args = ap.parse_args()

    files, meta_by_npz = load_npz_list(args.in_dir)
    if int(args.limit) > 0:
        files = files[: int(args.limit)]
    if not files:
        raise RuntimeError(f"No .npz files found in {args.in_dir}")

    stride = None if int(args.stride) == 0 else int(args.stride)

    all_mse = []
    all_mae = []
    all_gt_mean = []
    all_pr_mean = []

    for fp in files:
        z = np.load(fp)
        k = z["k"]
        source = z["source"]
        if "flux_gt_phys" not in z or "flux_pred_phys_corrected" not in z:
            print(f"[skip] {os.path.basename(fp)} missing flux_gt/flux_pred")
            continue

        flux_gt = canon_flux_TC(z["flux_gt_phys"].astype(np.float32))
        #flux_gt_noise = np.random.rand(flux_gt.shape[0], flux_gt.shape[1],flux_gt.shape[2],flux_gt.shape[3])
        #flux_gt += flux_gt_noise * 0.02
        flux_pred = canon_flux_TC(z["flux_pred_phys_corrected"].astype(np.float32))
        print(flux_gt.shape)
        t = flux_gt.shape[0]
        half = t // 2
#
        #new_flux = np.concatenate([flux_gt[:, :, :, :], flux_pred[:, :, :, :]], axis=0)
        #flux_gt = flux_gt[:31, :, :, :]
        #mse = (np.square(flux_gt-flux_pred)).mean(axis=0)
        #print(np.min(mse),np.max(mse))
        k = z["k"].astype(np.float32)
        source = z["source"].astype(np.float32)
        pred_lin = np.linspace(0,31,31,dtype=np.int64)
        for i in reversed(range(31)):
            gt_lin = np.linspace(0,31,i,dtype=np.int64)
            sr_flux_gt = flux_gt[gt_lin]
            sr_flux_gt = sr_flux_gt[:,:,32:96,32:96]
            k = k[32:96,32:96]
            source = source[32:96,32:96]
            run_heat(
                None,
                flux_data=sr_flux_gt,
                k=k,
                source=source,
                dt=z["dt_saved"],
                dx=1.0,
                crop=2,
            )
        for i in reversed(range(30)):
            gt_lin = np.linspace(0,31,i,dtype=np.int64)
            sr_flux_gt = flux_gt[gt_lin]
            sr_flux_gt = sr_flux_gt[:,:,32:96,32:96]
            sr_flux_pred = flux_pred[gt_lin - pred_lin]
            sr_flux_pred = sr_flux_pred[:,:,32:96,32:96]
            k = k[32:96,32:96]
            source = source[32:96,32:96]
            run_heat(
                None,
                flux_data=flux_gt,
                k=k,
                source=source,
                dt=z["dt_saved"],
                dx=1.0,
                crop=2,
            )
        
        

        gt_lin = np.linspace(0,31,31,dtype=np.int64)
        print(gt_lin)
        flux_gt = flux_gt[gt_lin]
        flux_gt = flux_gt[:,:,32:96,32:96]
        k = k[32:96,32:96]
        source = source[32:96,32:96]
        print(k.shape)
        run_heat(
            None,
            flux_data=flux_gt,
            k=k,
            source=source,
            dt=z["dt_saved"],
            dx=1.0,
            crop=2,
        )
        #run_heat(
        #    None,
        #    flux_data=flux_gt,
        #    extra_flux_data=flux_pred,
        #    k=k,
        #    source=source,
        #    dt=z["dt_saved"],
        #    dx=1.0,
        #    crop=2,
        #    eval_on_gt=False,
        #)
        #flux_gt[:, :, h1:h2, w1:w2] = flux_pred[:, :, h1:h2, w1:w2]
        #run_heat(None, flux_gt, k, source, z["dt_saved"])

        if flux_gt.shape != flux_pred.shape:
            print(f"[skip] {os.path.basename(fp)} shape mismatch: gt {flux_gt.shape} pred {flux_pred.shape}")
            continue

        npz_name = os.path.basename(fp)
        meta = meta_by_npz.get(npz_name, {})
        dt_saved = (
            _safe_float(z["dt_saved"], args.dt_default)
            if "dt_saved" in z
            else _safe_float(meta.get("dt_saved", args.dt_default), args.dt_default)
        )
        real_index = int(z["real_index"]) if "real_index" in z else int(meta.get("real_index", -1))

        mse_all, mse_t, mae_all = flux_mse(flux_gt, flux_pred)
        gt_stats = tensor_stats(flux_gt)
        pred_stats = tensor_stats(flux_pred)

        name = npz_name.replace(".npz", "")
        if real_index >= 0:
            name += f" (idx={real_index})"

        print_stats_block(
            name,
            gt_stats,
            pred_stats,
            mse_all,
            mae_all,
            mse_t,
            channels=flux_gt.shape[1],
        )

        if flux_gt.shape[1] == 4:
            print("  [info] 4-channel face flux detected; quiver animation uses averaged cell-centered flux.")

        all_mse.append(mse_all)
        all_mae.append(mae_all)
        all_gt_mean.append(gt_stats["mean"])
        all_pr_mean.append(pred_stats["mean"])

        if not args.no_anim:
            if args.mode == "side_by_side":
                animate_flux_side_by_side(
                    flux_gt,
                    flux_pred,
                    dt_saved=dt_saved,
                    title_left="GT flux",
                    title_right="Pred flux",
                    scale=float(args.scale),
                    stride=stride,
                    arrow_color="cyan",
                    title_color="white",
                )
            else:
                animate_flux_single(
                    flux_gt,
                    dt_saved=dt_saved,
                    title=f"{name} | GT flux",
                    scale=float(args.scale),
                    stride=stride,
                    arrow_color="cyan",
                    title_color="white",
                )
                animate_flux_single(
                    flux_pred,
                    dt_saved=dt_saved,
                    title=f"{name} | Pred flux",
                    scale=float(args.scale),
                    stride=stride,
                    arrow_color="cyan",
                    title_color="white",
                )

    if all_mse:
        print("\n================ Aggregate Summary ================")
        print(f"samples: {len(all_mse)}")
        print(f"MSE(all): mean={float(np.mean(all_mse)):.6e} min={float(np.min(all_mse)):.6e} max={float(np.max(all_mse)):.6e}")
        print(f"MAE(all): mean={float(np.mean(all_mae)):.6e} min={float(np.min(all_mae)):.6e} max={float(np.max(all_mae)):.6e}")
        print(
            "Mean flux bias (Pred-GT mean): "
            f"{float(np.mean(np.array(all_pr_mean) - np.array(all_gt_mean))):.6e}"
        )


if __name__ == "__main__":
    main()