from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def parse_int_list(text: str | None) -> list[int]:
    if text is None:
        return []
    out: list[int] = []
    for item in str(text).split(","):
        s = item.strip()
        if s == "":
            continue
        out.append(int(s))
    return out


def parse_keep_n_real_list(text: str | None, total_t: int) -> list[int]:
    if text is None or str(text).strip() == "":
        return []
    vals = parse_int_list(text)
    if not vals:
        raise ValueError("--keep-n-real-list was provided but no valid values were parsed")

    out: list[int] = []
    seen = set()
    for k in vals:
        if k < 0:
            raise ValueError(f"keep_n_real must be >= 0, got {k}")
        if k > total_t:
            raise ValueError(f"keep_n_real {k} exceeds total timesteps {total_t}")
        if k not in seen:
            out.append(int(k))
            seen.add(int(k))
    return out


def parse_seed_list(text: str | None) -> list[int]:
    if text is None or str(text).strip() == "":
        return [0]
    vals = parse_int_list(text)
    if not vals:
        raise ValueError("--seeds was provided but no valid seeds were parsed")
    return vals


def parse_remove_every_list(text: str | None, total_t: int) -> list[int]:
    if text is None or str(text).strip() == "":
        return [6, 5, 4, 3, 2]
    vals = parse_int_list(text)
    if not vals:
        raise ValueError("--remove-every-list was provided but no valid values were parsed")
    out: list[int] = []
    seen = set()
    for r in vals:
        if r < 1:
            raise ValueError(f"remove_every must be >= 1, got {r}")
        if r > total_t:
            raise ValueError(f"remove_every {r} exceeds total timesteps {total_t}")
        if r not in seen:
            out.append(int(r))
            seen.add(int(r))
    return out


@dataclass
class FrameSelectionSpec:
    mode: str
    value: int
    kept_idx: np.ndarray
    removed_idx: np.ndarray
    label: str


def get_uniform_kept_frame_indices(total_t: int, n_keep: int) -> np.ndarray:
    if n_keep < 0:
        raise ValueError(f"n_keep must be >= 0, got {n_keep}")
    if n_keep == 0:
        return np.asarray([], dtype=np.int64)
    if n_keep > total_t:
        raise ValueError(f"n_keep {n_keep} exceeds total_t {total_t}")

    raw = np.linspace(0, total_t - 1, num=n_keep)
    idx = np.round(raw).astype(np.int64)
    idx[0] = 0
    idx[-1] = total_t - 1
    idx = np.clip(idx, 0, total_t - 1)

    used = set()
    out: list[int] = []
    for i in idx.tolist():
        if i not in used:
            used.add(i)
            out.append(int(i))

    if len(out) < n_keep:
        for i in range(total_t):
            if i not in used:
                out.append(i)
                used.add(i)
            if len(out) == n_keep:
                break

    return np.asarray(sorted(out), dtype=np.int64)


def get_removed_from_kept(total_t: int, kept_idx: np.ndarray) -> np.ndarray:
    all_idx = np.arange(total_t, dtype=np.int64)
    kept_idx = np.asarray(kept_idx, dtype=np.int64)
    return np.setdiff1d(all_idx, kept_idx, assume_unique=True)


def get_removed_frame_indices(total_t: int, remove_every: int) -> np.ndarray:
    if remove_every < 1:
        raise ValueError(f"remove_every must be >= 1, got {remove_every}")
    return np.arange(remove_every - 1, total_t, remove_every, dtype=np.int64)


def get_kept_frame_indices(total_t: int, removed_idx: np.ndarray) -> np.ndarray:
    all_idx = np.arange(total_t, dtype=np.int64)
    return np.setdiff1d(all_idx, np.asarray(removed_idx, dtype=np.int64), assume_unique=True)


def build_filled_sequence(real_seq: np.ndarray, synth_seq: np.ndarray, kept_idx: np.ndarray) -> np.ndarray:
    if real_seq.shape != synth_seq.shape:
        raise ValueError(f"real/synth shape mismatch: {real_seq.shape} vs {synth_seq.shape}")
    out = np.asarray(synth_seq, dtype=np.float64).copy()
    out[np.asarray(kept_idx, dtype=np.int64)] = np.asarray(real_seq, dtype=np.float64)[
        np.asarray(kept_idx, dtype=np.int64)
    ]
    return out


def build_frame_selection_specs(
    *,
    total_t: int,
    remove_every_list: list[int],
    keep_n_real_list: list[int],
) -> list[FrameSelectionSpec]:
    specs: list[FrameSelectionSpec] = []

    if keep_n_real_list and remove_every_list:
        raise ValueError("Use either --remove-every-list or --keep-n-real-list, not both.")

    if keep_n_real_list:
        for k in keep_n_real_list:
            kept_idx = get_uniform_kept_frame_indices(total_t, int(k))
            removed_idx = get_removed_from_kept(total_t, kept_idx)
            label = "generated_only" if int(k) == 0 else f"keep_{int(k)}_uniform"
            specs.append(
                FrameSelectionSpec(
                    mode="keep_n_real",
                    value=int(k),
                    kept_idx=kept_idx,
                    removed_idx=removed_idx,
                    label=label,
                )
            )
        return specs

    if not remove_every_list:
        remove_every_list = [6, 5, 4, 3, 2]

    for r in remove_every_list:
        removed_idx = get_removed_frame_indices(total_t, int(r))
        kept_idx = get_kept_frame_indices(total_t, removed_idx)
        specs.append(
            FrameSelectionSpec(
                mode="remove_every",
                value=int(r),
                kept_idx=kept_idx,
                removed_idx=removed_idx,
                label=f"remove_every_{int(r)}",
            )
        )
    return specs
