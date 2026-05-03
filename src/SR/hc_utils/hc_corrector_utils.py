from __future__ import annotations

from dataclasses import dataclass

import torch

from src.corrector.flux_corrector import FluxCorrector3D, FluxCorrectorConfig


@dataclass
class HeatCorrectorBundle:
    device: torch.device
    ckpt_path: str
    model: FluxCorrector3D


def load_heat_corrector_bundle(corrector_ckpt_path: str, device: torch.device) -> HeatCorrectorBundle:
    ckpt = torch.load(corrector_ckpt_path, map_location="cpu", weights_only=False)

    if "model_cfg" not in ckpt:
        raise KeyError("Corrector checkpoint missing 'model_cfg'")
    if "state_dict" not in ckpt:
        raise KeyError("Corrector checkpoint missing 'state_dict'")

    model_cfg = FluxCorrectorConfig(**ckpt["model_cfg"])
    model = FluxCorrector3D(model_cfg).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    return HeatCorrectorBundle(device=device, ckpt_path=corrector_ckpt_path, model=model)