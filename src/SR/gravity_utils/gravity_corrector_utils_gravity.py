from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from src.corrector.trajectory_corrector_gravity import (
    PotentialSequenceCorrector,
    PotentialSequenceCorrectorConfig,
)

from .gravity_dm_utils_gravity import (
    GravityDMBundle,
    build_cond_for_sample,
    generate_synthetic_gravity_sequence,
    move_cond_to_device,
)


@dataclass
class GravityCorrectorBundle:
    device: torch.device
    ckpt_path: str
    model: PotentialSequenceCorrector
    model_cfg: dict[str, Any]


def maybe_none_maps(x: torch.Tensor | None) -> torch.Tensor | None:
    if x is None:
        return None
    if x.ndim >= 2 and x.shape[1] == 0:
        return None
    return x


def maybe_none_vec(x: torch.Tensor | None) -> torch.Tensor | None:
    if x is None:
        return None
    if x.ndim >= 2 and x.shape[1] == 0:
        return None
    return x


def cond_for_corrector(cond: dict[str, torch.Tensor]) -> dict[str, torch.Tensor | None]:
    return {
        "maps": maybe_none_maps(cond.get("maps", None)),
        "vec": maybe_none_vec(cond.get("vec", None)),
    }


def load_gravity_corrector_bundle(corrector_ckpt_path: str, device: torch.device) -> GravityCorrectorBundle:
    ckpt = torch.load(corrector_ckpt_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt.get("model_cfg", None)
    if model_cfg is None:
        raise ValueError("Corrector checkpoint is missing model_cfg")

    cfg = PotentialSequenceCorrectorConfig(**model_cfg)
    model = PotentialSequenceCorrector(cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return GravityCorrectorBundle(
        device=device,
        ckpt_path=str(corrector_ckpt_path),
        model=model,
        model_cfg=dict(model_cfg),
    )


@torch.no_grad()
def generate_synthetic_gravity_sequence_pair(
    bundle: GravityDMBundle,
    corrector_bundle: GravityCorrectorBundle,
    *,
    phi_seq_raw: np.ndarray,
    positions_raw: np.ndarray,
    params: dict,
    steps: int,
    rho: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    phi_dm = generate_synthetic_gravity_sequence(
        bundle,
        phi_seq_raw=phi_seq_raw,
        positions_raw=positions_raw,
        params=params,
        steps=int(steps),
        rho=float(rho),
        seed=int(seed),
    )

    cond_phys = build_cond_for_sample(
        bundle=bundle,
        phi_seq_raw=phi_seq_raw,
        positions_raw=positions_raw,
        params=params,
    )
    cond_phys = move_cond_to_device(cond_phys, corrector_bundle.device)

    cfg = corrector_bundle.model_cfg
    if int(cfg.get("field_ch", 1)) != 1:
        raise ValueError("This helper expects a single-channel potential corrector (field_ch=1).")
    if int(cfg.get("cond_map_ch", -1)) != int(bundle.cond_map_channels):
        raise ValueError(
            f"Corrector cond_map_ch={cfg.get('cond_map_ch')} does not match DM/data cond_map_channels={bundle.cond_map_channels}"
        )
    if int(cfg.get("cond_vec_dim", -1)) != int(bundle.cond_vec_dim):
        raise ValueError(
            f"Corrector cond_vec_dim={cfg.get('cond_vec_dim')} does not match DM/data cond_vec_dim={bundle.cond_vec_dim}"
        )

    phi_in = torch.from_numpy(phi_dm).unsqueeze(0).unsqueeze(0).to(corrector_bundle.device).float()
    phi_corr = corrector_bundle.model(phi_in, cond_for_corrector(cond_phys)).float()

    return (
        phi_dm.astype(np.float32, copy=False),
        phi_corr[0, 0].detach().cpu().numpy().astype(np.float32),
    )