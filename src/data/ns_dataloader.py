from __future__ import annotations

import os
import json
import pickle
import time
import traceback
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm

# IMPORTANT: this must be importable in worker processes
from src.equations.navier_stokes.dataset_gen import generate_ns_dataset_chunk


# ----------------------------
# Scaling
# ----------------------------

class FieldScaler:
    """
    Invertible scaling for generic multi-channel fields (e.g. force with C=2).
    Supports:
      - mode: "linear" | "std" | "asinh"
      - scale: scalar or per-channel array shape (C,)
    """

    def __init__(self, mode: str = "asinh", scale: np.ndarray | float = 1.0, eps: float = 1e-12):
        self.mode = str(mode).lower()
        self.scale = np.asarray(scale, dtype=np.float32)
        self.eps = float(eps)
        if self.mode not in {"linear", "std", "asinh"}:
            raise ValueError(f"Unknown scaler.mode={self.mode} (use linear|std|asinh)")

    def forward_np(self, x: np.ndarray) -> np.ndarray:
        """
        x: (T,C,H,W)
        returns: (T,C,H,W) float32
        """
        s = self.scale
        if s.ndim == 0:
            denom = float(s) + self.eps
            z = x / denom
        else:
            denom = (s.reshape(1, -1, 1, 1) + self.eps).astype(np.float32)
            z = x / denom

        if self.mode in {"linear", "std"}:
            return z.astype(np.float32)
        # asinh
        return np.arcsinh(z).astype(np.float32)

    def inverse_np(self, y: np.ndarray) -> np.ndarray:
        """
        y: (T,C,H,W)
        returns: (T,C,H,W) float32
        """
        s = self.scale
        if self.mode in {"linear", "std"}:
            z = y
        else:
            z = np.sinh(y)

        if np.ndim(s) == 0:
            return (z * (float(s) + self.eps)).astype(np.float32)
        denom = (s.reshape(1, -1, 1, 1) + self.eps).astype(np.float32)
        return (z * denom).astype(np.float32)


def compute_channel_scales(raw: np.ndarray, mode: str = "std") -> np.ndarray:
    """
    raw: (B,T,C,H,W)
    returns per-channel scale: (C,)
    """
    mode = str(mode).lower()
    if raw.ndim != 5:
        raise ValueError(f"expected raw shape (B,T,C,H,W), got {raw.shape}")

    C = raw.shape[2]
    out = np.zeros((C,), dtype=np.float64)
    for c in range(C):
        x = raw[:, :, c].astype(np.float64)
        if mode == "std":
            s = float(np.std(x))
        elif mode == "p99":
            s = float(np.percentile(np.abs(x), 99.0))
        else:
            raise ValueError("mode must be std|p99")
        out[c] = max(s, 1e-8)
    return out.astype(np.float32)


# ----------------------------
# Conditioning
# ----------------------------

def build_cond_from_params_ns(params: dict, mask: np.ndarray, sdf: np.ndarray) -> dict:
    """
    mask,sdf: (1,H,W) numpy arrays for this sample.
    Returns dict with:
      maps: (Cc,H,W) torch
      vec:  (D,) torch
    """
    # maps
    mask_t = torch.from_numpy(mask.astype(np.float32))  # (1,H,W)

    sdf_np = sdf.astype(np.float32)
    H, W = sdf_np.shape[-2], sdf_np.shape[-1]

    lx = float(params.get("lx", 4.0))
    ly = float(params.get("ly", 1.0))
    obstacle_kind = str(params.get("obstacle_kind", "circle"))
    if obstacle_kind == "circle":
        radius = float(params.get("obstacle_radius", 0.12))
        sdf_scale = max(2.0 * radius, 1e-12)
    elif obstacle_kind == "airfoil_naca4":
        chord = float(params.get("obstacle_chord", 0.25))
        sdf_scale = max(chord, 1e-12)
    else:
        sdf_scale = max(min(lx, ly), 1e-12)
    sdf_t = torch.from_numpy(np.clip(sdf_np / sdf_scale, -1.0, 1.0))  # (1,H,W)

    # inflow profile map
    inflow_type = str(params.get("inflow_type", "poiseuille"))
    u_in_max = float(params.get("u_in_max", 1.0))
    dy = ly / float(H)
    y = (torch.arange(H, dtype=torch.float32) + 0.5) * float(dy)
    y = y.view(H, 1)
    if inflow_type == "uniform":
        prof = torch.full((H, 1), u_in_max, dtype=torch.float32)
    else:
        prof = (4.0 * u_in_max * y * (float(ly) - y) / (float(ly) * float(ly) + 1e-12)).float()
    inflow_map = prof.repeat(1, W).unsqueeze(0)  # (1,H,W)

    # obstacle-centric x/y maps (normalized)
    cx = float(params.get("obstacle_cx", 1.0))
    cy = float(params.get("obstacle_cy", 0.5))
    dx = lx / float(W)
    xs = (torch.arange(W, dtype=torch.float32) + 0.5) * float(dx)
    ys = (torch.arange(H, dtype=torch.float32) + 0.5) * float(dy)
    Y, X = torch.meshgrid(ys, xs, indexing="ij")  # (H,W) each
    x_rel = ((X - cx) / (lx + 1e-12)).unsqueeze(0)  # (1,H,W)
    y_rel = ((Y - cy) / (ly + 1e-12)).unsqueeze(0)  # (1,H,W)

    maps = torch.cat([mask_t, sdf_t, inflow_map, x_rel, y_rel], dim=0).float()

    # vec
    Re = params.get("Re", None)
    mu = float(params.get("mu", 1e-3))

    if Re is not None:
        Re = float(Re)
        Re_norm = float(np.clip((Re - 50.0) / (300.0 - 50.0 + 1e-12), 0.0, 1.0))
        mu_norm = 0.0
    else:
        Re_norm = 0.0
        mu_norm = float(np.clip((mu - 1e-4) / (1e-2 - 1e-4 + 1e-12), 0.0, 1.0))

    dt_frame = float(params.get("dt_frame", 0.25))
    dt_norm = float(np.clip(dt_frame / 0.5, 0.0, 1.0))
    u_in_norm = float(np.clip(u_in_max / 2.0, 0.0, 1.0))

    is_circle = 1.0 if obstacle_kind == "circle" else 0.0
    radius = float(params.get("obstacle_radius", 0.12))
    radius_norm = float(np.clip((radius - 0.08) / (0.18 - 0.08 + 1e-12), 0.0, 1.0))
    aoa = float(params.get("obstacle_aoa_deg", 0.0))
    aoa_norm = float(np.clip((aoa + 20.0) / 40.0, 0.0, 1.0))

    vec = torch.tensor(
        [Re_norm, mu_norm, u_in_norm, dt_norm, is_circle, radius_norm, aoa_norm],
        dtype=torch.float32
    )
    return {"maps": maps, "vec": vec}


def collate_fn_ns_ldm(batch):
    x0s, conds = zip(*batch)
    x0_b = torch.stack(x0s, dim=0)  # (B,C,T,H,W)
    maps_b = torch.stack([c["maps"] for c in conds], dim=0)  # (B,Cc,H,W)
    vec_b = torch.stack([c["vec"] for c in conds], dim=0)    # (B,D)
    return x0_b, {"maps": maps_b, "vec": vec_b}


# ----------------------------
# Datasets
# ----------------------------

class NSVAEDataset(Dataset):
    """
    VAE-only: returns x0 only.
    raw_x is memmap/ndarray: (B,T,C,H,W)
    """
    def __init__(self, raw_x: np.ndarray, scaler: FieldScaler):
        self.raw_x = raw_x
        self.scaler = scaler

    def __len__(self):
        return self.raw_x.shape[0]

    def __getitem__(self, idx: int):
        x = self.raw_x[idx]                     # (T,C,H,W)
        x_scaled = self.scaler.forward_np(x)    # (T,C,H,W)
        x0 = torch.from_numpy(x_scaled).permute(1, 0, 2, 3).float()  # (C,T,H,W)
        return x0


class NSLDMDataset(Dataset):
    """
    LDM: returns (x0, cond).
    raw_x:    (B,T,C,H,W)
    raw_mask: (B,1,H,W)
    raw_sdf:  (B,1,H,W)
    """
    def __init__(
        self,
        raw_x: np.ndarray,
        raw_mask: np.ndarray,
        raw_sdf: np.ndarray,
        params_list: list[dict],
        scaler: FieldScaler,
    ):
        self.raw_x = raw_x
        self.raw_mask = raw_mask
        self.raw_sdf = raw_sdf
        self.params_list = params_list
        self.scaler = scaler

    def __len__(self):
        return self.raw_x.shape[0]

    def __getitem__(self, idx: int):
        x = self.raw_x[idx]                     # (T,C,H,W)
        x_scaled = self.scaler.forward_np(x)    # (T,C,H,W)
        x0 = torch.from_numpy(x_scaled).permute(1, 0, 2, 3).float()  # (C,T,H,W)

        cond = build_cond_from_params_ns(
            self.params_list[idx],
            mask=self.raw_mask[idx],
            sdf=self.raw_sdf[idx],
        )
        return x0, cond


def ns_vae_dataloader(
    *,
    raw_x: np.ndarray,
    batch_size: int,
    num_workers: int,
    scaler: FieldScaler,
    shuffle: bool = True,
    drop_last: bool = True,
):
    ds = NSVAEDataset(raw_x=raw_x, scaler=scaler)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )
    return ds, dl


def ns_ldm_dataloader(
    *,
    raw_x: np.ndarray,
    raw_mask: np.ndarray,
    raw_sdf: np.ndarray,
    params_list: list[dict],
    batch_size: int,
    num_workers: int,
    scaler: FieldScaler,
    shuffle: bool = True,
    drop_last: bool = True,
):
    ds = NSLDMDataset(raw_x=raw_x, raw_mask=raw_mask, raw_sdf=raw_sdf, params_list=params_list, scaler=scaler)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
        collate_fn=collate_fn_ns_ldm,
    )
    return ds, dl


# ----------------------------
# Multiprocess generation
# ----------------------------

@dataclass(frozen=True)
class _GenJob:
    start: int
    count: int
    seed: int


def _env_int(name: str) -> Optional[int]:
    v = os.environ.get(name, None)
    if v is None:
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _resolve_default_mp_workers(mp_workers: Optional[int], n_jobs: int) -> int:
    if mp_workers is not None:
        return max(1, min(int(mp_workers), n_jobs))

    slurm_cpus = _env_int("SLURM_CPUS_PER_TASK")
    cpu_total = int(os.cpu_count() or 1)
    if slurm_cpus is not None and slurm_cpus > 0:
        # Reserve one CPU for the parent process / I/O
        return max(1, min(slurm_cpus - 1, n_jobs))

    return max(1, min(cpu_total - 1, n_jobs))


def _resolve_mp_start_method(mp_start_method: str) -> str:
    m = str(mp_start_method or "auto").lower()
    if m != "auto":
        return m
    # On Linux HPC, forkserver avoids many spawn-import overhead issues
    # while remaining safer than raw fork for complex runtimes.
    if os.name == "posix":
        return "forkserver"
    return "spawn"


def _configure_thread_limits(thread_limit: Optional[int]) -> None:
    if thread_limit is None:
        return
    n = max(1, int(thread_limit))
    for env_name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(env_name, str(n))

    try:
        torch.set_num_threads(n)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def _worker_init(thread_limit: Optional[int]) -> None:
    _configure_thread_limits(thread_limit)

def _worker_generate_chunk(args):
    if isinstance(args, tuple):
        # backward-compatible path
        start, count, seed, H, W, T, store_uvp = args
        direct_write = False
        x_path = mask_path = sdf_path = None
    else:
        start = int(args["start"])
        count = int(args["count"])
        seed = int(args["seed"])
        H = int(args["H"])
        W = int(args["W"])
        T = int(args["T"])
        store_uvp = bool(args.get("store_uvp", False))
        direct_write = bool(args.get("direct_write", False))
        x_path = args.get("x_path", None)
        mask_path = args.get("mask_path", None)
        sdf_path = args.get("sdf_path", None)

    F, mask, sdf, params_list, _uvp = generate_ns_dataset_chunk(
        B=count,
        nx=W,
        ny=H,
        T_expected=T,
        seed=seed,
        store_uvp=store_uvp,
        progress=False,  # IMPORTANT: no tqdm in workers
    )

    if direct_write:
        if x_path is None or mask_path is None or sdf_path is None:
            raise ValueError("direct_write=True requires x_path/mask_path/sdf_path")
        x_mm = np.lib.format.open_memmap(x_path, mode="r+")
        mask_mm = np.lib.format.open_memmap(mask_path, mode="r+")
        sdf_mm = np.lib.format.open_memmap(sdf_path, mode="r+")

        n = int(F.shape[0])
        x_mm[start: start + n] = F
        mask_mm[start: start + n] = mask
        sdf_mm[start: start + n] = sdf

        x_mm.flush()
        mask_mm.flush()
        sdf_mm.flush()
        return start, n, params_list

    return start, F, mask, sdf, params_list

def load_or_generate_ns_data(
    *,
    data_root: str = "data/ns2d",
    B: int,
    T: int,
    H: int,
    W: int,
    cache_name: str = "ns_force_v1",
    store_uvp: bool = False,
    generation_chunk_size: int = 8,
    seed: int = 0,
    # multiprocessing knobs
    use_multiprocessing: bool = True,
    mp_workers: Optional[int] = None,
    mp_start_method: str = "auto",   # auto->forkserver(posix) else spawn
    mp_future_timeout_s: float = 120.0,
    mp_direct_write: bool = True,
    mp_worker_thread_limit: Optional[int] = 1,
    mp_fallback_to_sequential: bool = True,
):
    """
    Cache format:
      raw_x.npy:    (B,T,C,H,W) float32  (C=2 force)
      raw_mask.npy: (B,1,H,W)   uint8
      raw_sdf.npy:  (B,1,H,W)   float32
      params_list.pkl
      meta.json

    Returns:
      raw_x, raw_mask, raw_sdf as memmaps + params_list list[dict]
    """

    data_dir = os.path.join(data_root, f"{cache_name}_{H}x{W}_T{T}_B{B}")
    os.makedirs(data_dir, exist_ok=True)

    x_path = os.path.join(data_dir, "raw_x.npy")
    mask_path = os.path.join(data_dir, "raw_mask.npy")
    sdf_path = os.path.join(data_dir, "raw_sdf.npy")
    params_path = os.path.join(data_dir, "params_list.pkl")
    meta_path = os.path.join(data_dir, "meta.json")

    # fast path
    if os.path.exists(x_path) and os.path.exists(mask_path) and os.path.exists(sdf_path) and os.path.exists(params_path):
        raw_x = np.load(x_path, mmap_mode="r")
        raw_mask = np.load(mask_path, mmap_mode="r")
        raw_sdf = np.load(sdf_path, mmap_mode="r")
        with open(params_path, "rb") as f:
            params_list = pickle.load(f)
        return raw_x, raw_mask, raw_sdf, params_list

    # allocate memmaps
    C = 2  # force field channels
    raw_x_mm = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float32, shape=(B, T, C, H, W))
    raw_mask_mm = np.lib.format.open_memmap(mask_path, mode="w+", dtype=np.uint8, shape=(B, 1, H, W))
    raw_sdf_mm = np.lib.format.open_memmap(sdf_path, mode="w+", dtype=np.float32, shape=(B, 1, H, W))

    chunk = max(1, int(generation_chunk_size))

    jobs: list[_GenJob] = []
    filled = 0
    while filled < B:
        n = min(chunk, B - filled)
        # IMPORTANT: different seeds per chunk; start index is enough as offset
        jobs.append(_GenJob(start=filled, count=n, seed=seed + filled))
        filled += n

    params_list_all: list[dict] = [None] * B  # will fill in-place

    def _run_jobs_sequential() -> None:
        filled_local = 0
        for jb in jobs:
            start, F, mask, sdf, params_chunk = _worker_generate_chunk(
                {
                    "start": jb.start,
                    "count": jb.count,
                    "seed": jb.seed,
                    "H": H,
                    "W": W,
                    "T": T,
                    "store_uvp": store_uvp,
                    "direct_write": False,
                }
            )

            n = int(F.shape[0])
            raw_x_mm[start: start + n] = F
            raw_mask_mm[start: start + n] = mask
            raw_sdf_mm[start: start + n] = sdf
            params_list_all[start: start + n] = params_chunk

            raw_x_mm.flush()
            raw_mask_mm.flush()
            raw_sdf_mm.flush()

            filled_local += n
            print(f"[ns_gen] filled {filled_local}/{B} (sequential)", flush=True)

    # generation
    if use_multiprocessing and len(jobs) > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

        start_method = _resolve_mp_start_method(mp_start_method)
        try:
            mp_ctx = mp.get_context(start_method)
        except ValueError:
            print(f"[ns_gen] unknown start method '{start_method}', falling back to spawn", flush=True)
            mp_ctx = mp.get_context("spawn")
            start_method = "spawn"

        max_workers = _resolve_default_mp_workers(mp_workers, n_jobs=len(jobs))
        _configure_thread_limits(mp_worker_thread_limit)

        print(
            f"[ns_gen] launch mp workers={max_workers} jobs={len(jobs)} chunk={chunk} "
            f"start_method={start_method} direct_write={mp_direct_write} timeout={mp_future_timeout_s}s",
            flush=True,
        )

        try:
            future_to_job = {}
            with ProcessPoolExecutor(
                max_workers=max_workers,
                mp_context=mp_ctx,
                initializer=_worker_init,
                initargs=(mp_worker_thread_limit,),
            ) as ex:
                for jb in jobs:
                    args = {
                        "start": jb.start,
                        "count": jb.count,
                        "seed": jb.seed,
                        "H": H,
                        "W": W,
                        "T": T,
                        "store_uvp": store_uvp,
                        "direct_write": mp_direct_write,
                        "x_path": x_path,
                        "mask_path": mask_path,
                        "sdf_path": sdf_path,
                    }
                    fut = ex.submit(_worker_generate_chunk, args)
                    future_to_job[fut] = jb

                pending = set(future_to_job.keys())
                completed_chunks = 0
                filled_samples = 0
                last_progress_time = time.time()

                while pending:
                    done, pending = wait(
                        pending,
                        timeout=max(1.0, float(mp_future_timeout_s)),
                        return_when=FIRST_COMPLETED,
                    )

                    if not done:
                        idle = time.time() - last_progress_time
                        print(
                            f"[ns_gen] waiting... filled={filled_samples}/{B} "
                            f"chunks={completed_chunks}/{len(jobs)} pending={len(pending)} "
                            f"idle={idle:.1f}s",
                            flush=True,
                        )
                        continue

                    for fut in done:
                        jb = future_to_job[fut]
                        try:
                            result = fut.result()
                        except Exception as e:
                            for p in pending:
                                p.cancel()
                            tb = traceback.format_exc()
                            raise RuntimeError(
                                f"NS generation worker failed for chunk start={jb.start} count={jb.count}: {e}\n{tb}"
                            ) from e

                        if mp_direct_write:
                            start, n, params_chunk = result
                        else:
                            start, F, mask, sdf, params_chunk = result
                            n = int(F.shape[0])
                            raw_x_mm[start: start + n] = F
                            raw_mask_mm[start: start + n] = mask
                            raw_sdf_mm[start: start + n] = sdf
                            raw_x_mm.flush()
                            raw_mask_mm.flush()
                            raw_sdf_mm.flush()

                        params_list_all[start: start + n] = params_chunk

                        completed_chunks += 1
                        filled_samples += n
                        last_progress_time = time.time()
                        print(
                            f"[ns_gen] filled {filled_samples}/{B} "
                            f"(chunks {completed_chunks}/{len(jobs)}; last start={start} size={n})",
                            flush=True,
                        )

        except Exception as e:
            if not mp_fallback_to_sequential:
                raise
            print(f"[ns_gen] multiprocessing failed ({type(e).__name__}: {e}); falling back to sequential", flush=True)
            _run_jobs_sequential()

    else:
        _run_jobs_sequential()

    # save params/meta
    with open(params_path, "wb") as f:
        pickle.dump(params_list_all, f)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {"B": B, "T": T, "H": H, "W": W, "C": C, "cache_name": cache_name},
            f,
            indent=2
        )

    raw_x = np.load(x_path, mmap_mode="r")
    raw_mask = np.load(mask_path, mmap_mode="r")
    raw_sdf = np.load(sdf_path, mmap_mode="r")
    return raw_x, raw_mask, raw_sdf, params_list_all