# generate_data.py
from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..equations.navier_stokes.params import NSParamsMAC
from ..equations.navier_stokes.solver import run_simulation
from ..equations.navier_stokes.force_field import ForceFieldParams, compute_force_field

from ..equations.navier_stokes.obstacles import _naca4_polygon, _validate_polygon_in_domain

from tqdm import tqdm

# TODO: When all physical generators are completed, refactor (move) config etc and other things to generate_data.py
#       where the main generation for all physical tracks will reside.

###### Config

@dataclass(frozen=True)
class RunConfig:
    nx: int = 128
    ny: int = 128
    lx: float = 4.0
    ly: float = 1.0
    dt: float = 2e-3
    steps: int = 6000
    save_stride: int = 4

    burn_in_steps: int = 1000          # discard transient/initial steps
    inflow_type: str = "poiseuille"
    u_in_max: float = 1.0

    out_root: str = "data/navier_stokes"
    save_u_p: bool = False             # keep False unless needed

@dataclass(frozen=True)
class ClipConfig:
    clip_len: int = 128                #TODO: decide on number of timestept T (in FORCE frames (T_force))
    clips_per_run: int = 32
    min_gap: int = 64                  # minimum start-index separation within run

@dataclass(frozen=True)
class CircleRanges:
    radius: Tuple[float, float]        # absolute range
    # for ID: keep position fixed
    cx_range: Tuple[float, float]
    cy_range: Tuple[float, float]

@dataclass(frozen=True)
class AirfoilRanges:
    chord: Tuple[float, float]
    aoa_deg: Tuple[float, float]
    naca: str = "0012"
    cx_range: Tuple[float, float] = (0.8, 2.2)
    cy_range: Tuple[float, float] = (0.25, 0.75)
    max_tries: int = 50

####### Helpers

def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def _stable_hash(d: Dict[str, Any]) -> str:
    s = json.dumps(d, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

def _rng_for_run(seed: int, tag: str) -> np.random.Generator:
    # deterministic per (seed,tag)
    h = hashlib.sha256(f"{seed}:{tag}".encode("utf-8")).digest()
    ss = int.from_bytes(h[:8], "little", signed=False)
    return np.random.default_rng(ss)

def _uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return float(rng.uniform(lo, hi))

def _ceil_div(a: int, b: int) -> int:
    return int((a + b - 1) // b)

def _slice_after_burnin(sim: Dict[str, np.ndarray], burn_in_steps: int, save_stride: int) -> Dict[str, np.ndarray]:
    if burn_in_steps <= 0:
        return sim
    burn_saved = _ceil_div(int(burn_in_steps), max(1, int(save_stride)))
    out = dict(sim)
    out["u"] = sim["u"][burn_saved:]
    out["p"] = sim["p"][burn_saved:]
    if sim.get("div", None) is not None:
        out["div"] = sim["div"][burn_saved:]
    return out

def _sample_unique_starts(
    rng: np.random.Generator,
    n_frames: int,
    clip_len: int,
    K: int,
    min_gap: int,
) -> List[int]:
    """
    Sample starts without replacement + enforce min_gap.
    """
    max_start = n_frames - clip_len
    if max_start < 0:
        return []

    candidates = np.arange(max_start + 1, dtype=int)
    rng.shuffle(candidates)

    starts: List[int] = []
    for s in candidates:
        if all(abs(int(s) - t) >= int(min_gap) for t in starts):
            starts.append(int(s))
            if len(starts) >= int(K):
                break
    starts.sort()
    return starts

####### Obstacle sampling

def sample_circle_params(
    cfg: RunConfig,
    seed: int,
    ranges: CircleRanges,
    *,
    move: bool,
    fixed_cx: float,
    fixed_cy: float,
    wall_buffer: float = 0.02,
) -> Dict[str, Any]:
    rng = _rng_for_run(seed, "circle")

    r = _uniform(rng, ranges.radius[0], ranges.radius[1])

    if not move:
        cx, cy = float(fixed_cx), float(fixed_cy)
    else:
        # enforce domain fit: [r+buf, L-r-buf]
        cx_lo = max(r + wall_buffer, ranges.cx_range[0])
        cx_hi = min(cfg.lx - r - wall_buffer, ranges.cx_range[1])
        cy_lo = max(r + wall_buffer, ranges.cy_range[0])
        cy_hi = min(cfg.ly - r - wall_buffer, ranges.cy_range[1])
        if cx_lo >= cx_hi or cy_lo >= cy_hi:
            raise ValueError("circle position ranges invalid after applying radius/margins")
        cx = _uniform(rng, cx_lo, cx_hi)
        cy = _uniform(rng, cy_lo, cy_hi)

    return dict(
        obstacle_kind="circle",
        obstacle_radius=float(r),
        obstacle_cx=float(cx),
        obstacle_cy=float(cy),
    )

def sample_airfoil_params(
    cfg: RunConfig,
    seed: int,
    ranges: AirfoilRanges,
    *,
    move: bool,
    fixed_cx: float,
    fixed_cy: float,
) -> Dict[str, Any]:
    rng = _rng_for_run(seed, "airfoil")

    chord = _uniform(rng, ranges.chord[0], ranges.chord[1])
    aoa = _uniform(rng, ranges.aoa_deg[0], ranges.aoa_deg[1])

    if not move:
        cx, cy = float(fixed_cx), float(fixed_cy)
        # sanity check:
        poly = _naca4_polygon(
            naca=ranges.naca, chord=chord, aoa_deg=aoa, cx=cx, cy=cy,
            resolution_n=200, thickness_scale=None,
        )
        _validate_polygon_in_domain(poly, lx=float(cfg.lx), ly=float(cfg.ly))
        return dict(
            obstacle_kind="airfoil_naca4",
            obstacle_naca=ranges.naca,
            obstacle_chord=float(chord),
            obstacle_aoa_deg=float(aoa),
            obstacle_cx=float(cx),
            obstacle_cy=float(cy),
        )

    # Rejection sample (fast): pick cx,cy until polygon fits.
    for _ in range(int(ranges.max_tries)):
        cx = _uniform(rng, ranges.cx_range[0], ranges.cx_range[1])
        cy = _uniform(rng, ranges.cy_range[0], ranges.cy_range[1])
        poly = _naca4_polygon(
            naca=ranges.naca, chord=chord, aoa_deg=aoa, cx=cx, cy=cy,
            resolution_n=200, thickness_scale=None,
        )
        try:
            _validate_polygon_in_domain(poly, lx=float(cfg.lx), ly=float(cfg.ly))
            return dict(
                obstacle_kind="airfoil_naca4",
                obstacle_naca=ranges.naca,
                obstacle_chord=float(chord),
                obstacle_aoa_deg=float(aoa),
                obstacle_cx=float(cx),
                obstacle_cy=float(cy),
            )
        except ValueError:
            continue

    raise ValueError("Failed to place airfoil within domain after max_tries; tighten ranges or reduce chord/aoa.")

####### Run and save

def split_bucket(re: float) -> str:
    """
    Keep this simple and explicit.
    """
    # ID splits: split by Re bands (change this later)
    if re <= 600:
        return "train"
    if re <= 800:
        return "val"
    return "test"

def run_and_save(
    cfg: RunConfig,
    re: float,
    seed: int,
    obstacle_params: Dict[str, Any],
    bucket: str,
) -> Tuple[Path, Dict[str, Any]]:
    params = NSParamsMAC(
        nx=cfg.nx, ny=cfg.ny, lx=cfg.lx, ly=cfg.ly,
        dt=cfg.dt, steps=cfg.steps,
        save_stride=cfg.save_stride,
        save_div=False,
        inflow_type=cfg.inflow_type,
        u_in_max=cfg.u_in_max,
        Re=float(re),
        **obstacle_params,
    )

    sim = run_simulation(params)
    sim = _slice_after_burnin(sim, cfg.burn_in_steps, cfg.save_stride)

    ff_params = ForceFieldParams(rho=params.rho, mu=params.mu)
    force = compute_force_field(sim, ff_params)  # (T_force, ny, nx, 2)

    if not np.isfinite(force).all():
        raise ValueError("force field contains NaN/inf")

    out_root = Path(cfg.out_root)
    run_dir = out_root / "runs" / bucket
    _ensure_dir(run_dir)

    run_id = _stable_hash({
        "Re": float(re),
        "seed": int(seed),
        "bucket": bucket,
        "inflow_type": cfg.inflow_type,
        "obstacle": obstacle_params,
        "grid": (cfg.nx, cfg.ny, cfg.lx, cfg.ly),
        "dt_base": float(sim["dt_base"]),
        "dt_frame": float(sim["dt_frame"]),
        "save_stride": int(sim["save_stride"]),
        "stride": cfg.save_stride,
        "burn_in": cfg.burn_in_steps,
    })

    fname = f"{obstacle_params['obstacle_kind']}_Re{int(re)}_seed{seed}_{run_id}.npz"
    run_path = run_dir / fname

    payload: Dict[str, Any] = {
        "force": force.astype(np.float32),
        "mask": sim["mask"].astype(np.uint8),
        "sdf": sim["sdf"].astype(np.float32),
        "x": sim["x"].astype(np.float32),         # obstacle-centric coords (already produced by solver)
        "y": sim["y"].astype(np.float32),
        "x_abs": sim["x_abs"].astype(np.float32), # keep these if we want boundary-aware conditioning
        "y_abs": sim["y_abs"].astype(np.float32),
        "dx": np.float32(sim["dx"]),
        "dy": np.float32(sim["dy"]),
        "dt_frame": np.float32(sim["dt_frame"]),
        "dt_base": np.float32(sim["dt_base"]),
        "save_stride": np.int32(sim["save_stride"]),
        "rho": np.float32(sim["rho"]),
        "mu": np.float32(sim["mu"]),
        "Re": np.float32(re),
        "inflow_type": np.array([cfg.inflow_type], dtype=object),
        "obstacle_center": sim["obstacle_center"].astype(np.float32),
    }
    if cfg.save_u_p:
        payload["u"] = sim["u"].astype(np.float32)
        payload["p"] = sim["p"].astype(np.float32)

    np.savez_compressed(run_path, **payload)

    meta = {
        "run_path": str(run_path.relative_to(out_root)),
        "bucket": bucket,
        "Re": float(re),
        "seed": int(seed),
        "inflow_type": cfg.inflow_type,
        "grid": {"nx": cfg.nx, "ny": cfg.ny, "lx": cfg.lx, "ly": cfg.ly},
        "dt_base": float(sim["dt_base"]),
        "dt_frame": float(sim["dt_frame"]),
        "save_stride": int(sim["save_stride"]),
        "steps": int(cfg.steps),
        "save_stride": int(cfg.save_stride),
        "burn_in_steps": int(cfg.burn_in_steps),
        "rho": float(sim["rho"]),
        "mu": float(sim["mu"]),
        "obstacle_params": obstacle_params,
        "n_force_frames": int(force.shape[0]),
    }

    return run_path, meta


def generate_navier_stokes_data() -> None:
    cfg = RunConfig(
        out_root="data/navier_stokes",
        nx=128, ny=128,
        lx=4.0, ly=1.0,
        dt=2e-3, steps=6000,
        save_stride=4,
        burn_in_steps=1000,
        inflow_type="poiseuille",
        u_in_max=1.0,
        save_u_p=False,
    )
    clip_cfg = ClipConfig(clip_len=128, clips_per_run=32, min_gap=64)

    out_root = Path(cfg.out_root)
    _ensure_dir(out_root / "runs")
    _ensure_dir(out_root / "index")

    # Fixed “canonical” positions for ID
    circle_fixed = (1.0, 0.5)
    airfoil_fixed = (1.2, 0.5)

    # ID ranges (training distribution)
    circle_id = CircleRanges(
        radius=(0.10, 0.14),
        cx_range=(0.6, 1.6),
        cy_range=(0.25, 0.75),
    )
    airfoil_id = AirfoilRanges(
        chord=(0.45, 0.70),
        aoa_deg=(-5.0, 5.0),
        naca="0012",
        cx_range=(0.8, 2.2),
        cy_range=(0.25, 0.75),
        max_tries=50,
    )

    res_id = [200, 400, 600, 800, 1000] # use more for full generation
    seeds_per_scenario = 8

    manifest_path = out_root / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as mf:
        # ID dataset (position fixed, obstacle size varies with seed)
        for re in res_id:
            for k in tqdm(range(seeds_per_scenario), desc=f"Generating Navier Stokes data for Re in {res_id}"):

                seed = int(10_000 + 1000 * re + 37 * k)

                # Circle
                circle_params = sample_circle_params(
                    cfg, seed, circle_id,
                    move=False, fixed_cx=circle_fixed[0], fixed_cy=circle_fixed[1]
                )
                bucket = split_bucket(re)
                run_path, meta = run_and_save(cfg, re, seed, circle_params, bucket)
                mf.write(json.dumps(meta) + "\n")

                # Airfoil
                airfoil_params = sample_airfoil_params(
                    cfg, seed, airfoil_id,
                    move=False, fixed_cx=airfoil_fixed[0], fixed_cy=airfoil_fixed[1]
                )
                bucket = split_bucket(re)
                run_path, meta = run_and_save(cfg, re, seed, airfoil_params, bucket)
                mf.write(json.dumps(meta) + "\n")

    # Build clip index files (unique starts, seeded)
    # This scans all runs and creates clips per bucket.
    for bucket_dir in (out_root / "runs").iterdir():
        if not bucket_dir.is_dir():
            continue
        bucket = bucket_dir.name
        index_path = out_root / "index" / f"clips_{bucket}.jsonl"
        with index_path.open("w", encoding="utf-8") as fidx:
            for run_path in bucket_dir.glob("*.npz"):
                # extract seed from filename
                # safer: derive clip rng from run filename hash:
                clip_rng = _rng_for_run(int(_stable_hash({"p": run_path.name}), 16), "clips")

                with np.load(run_path, allow_pickle=True) as z:
                    n_frames = int(z["force"].shape[0])

                starts = _sample_unique_starts(
                    clip_rng, n_frames=n_frames,
                    clip_len=clip_cfg.clip_len,
                    K=clip_cfg.clips_per_run,
                    min_gap=clip_cfg.min_gap,
                )
                for t0 in starts:
                    rec = {
                        "bucket": bucket,
                        "run_path": str(run_path.relative_to(out_root)),
                        "t0": int(t0),
                        "t1": int(t0 + clip_cfg.clip_len),
                        "clip_len": int(clip_cfg.clip_len),
                    }
                    fidx.write(json.dumps(rec) + "\n")

    print("Wrote:", manifest_path)
    print("Wrote clip indices to:", out_root / "index")

if __name__ == "__main__":
    generate_navier_stokes_data()
