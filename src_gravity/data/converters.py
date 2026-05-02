"""
Utilities to convert ObservationSequence <-> ForceFieldVideo for diffusion.

Key rule (important for thesis alignment):
- For PDE tracks (navier_stokes, heat_conduction), the solver/mapping must populate
  sequence.force_field already. We do NOT synthesize force fields from accelerations.
- convert_from_force_field() currently performs "attach-only" recovery (no PDE solve).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .types import ConversionRecord, ForceFieldVideo, ObservationSequence


_PDE_TASKS_REQUIRE_FORCE_FIELD = {"navier_stokes", "heat_conduction"}


def _get_task_name(sequence: ObservationSequence) -> str:
    name = sequence.metadata.get("name", sequence.metadata.get("task", ""))
    return str(name).lower().strip()


def _infer_grid_from_metadata(sequence: ObservationSequence, grid_shape: Tuple[int, int] | None) -> Tuple[int, int]:
    if grid_shape is not None:
        return int(grid_shape[0]), int(grid_shape[1])

    if "field_shape" in sequence.metadata:
        # field_shape is typically (H, W, C)
        fs = sequence.metadata["field_shape"]
        if isinstance(fs, (tuple, list)) and len(fs) >= 2:
            return int(fs[0]), int(fs[1])

    raise ValueError(
        "grid_shape must be provided when sequence.metadata lacks 'field_shape'."
    )


def convert_to_force_field(
    sequence: ObservationSequence,
    grid_shape: Tuple[int, int] | None = None,
    *,
    allow_acceleration_fallback: bool = False,
) -> tuple[ForceFieldVideo, ConversionRecord]:
    """
    Convert an ObservationSequence into a ForceFieldVideo for diffusion.

    For navier_stokes / heat_conduction:
      - sequence.force_field MUST be present (unless allow_acceleration_fallback=True, not recommended)

    For other tasks:
      - you may optionally allow fallback to accelerations (legacy behavior), but it is marked as approximate.
    """

    task = _get_task_name(sequence)

    tensor = sequence.force_field
    if tensor is None:
        if task in _PDE_TASKS_REQUIRE_FORCE_FIELD and not allow_acceleration_fallback:
            raise ValueError(
                f"{task}: sequence.force_field is required. "
                "Do not derive PDE force fields from accelerations. "
                "Make sure the solver/mapping sets force_field."
            )

        if not allow_acceleration_fallback:
            raise ValueError(
                "sequence.force_field is None. If you really want to fall back to accelerations, "
                "call convert_to_force_field(..., allow_acceleration_fallback=True)."
            )

        # Legacy fallback: interpret accelerations as forces (only meaningful for some non-PDE tasks)
        T = int(sequence.sequence_length)
        H, W = _infer_grid_from_metadata(sequence, grid_shape)

        # If metadata provides field_channels, use it; otherwise treat accel dim as channels
        C = int(sequence.metadata.get("field_channels", -1))
        if C <= 0:
            # no channel count known; assume accel already corresponds to H*W*C
            C = int(sequence.accelerations.shape[1] // (H * W)) if H * W > 0 else sequence.accelerations.shape[1]

        expected = H * W * C
        if sequence.accelerations.shape[1] != expected:
            # If accelerations are not already per-grid, broadcast them (approximate)
            forces = sequence.accelerations.reshape(T, 1, 1, -1)
            tensor = np.broadcast_to(forces, (T, H, W, forces.shape[-1])).astype(np.float32)
            approx_note = "broadcast_accelerations_to_grid"
        else:
            tensor = sequence.accelerations.reshape(T, H, W, C).astype(np.float32)
            approx_note = "reshape_accelerations_to_grid"

        channel_names = tuple(f"F_{i}" for i in range(tensor.shape[-1]))
        vector_indices = None
        scalar_indices = None

        ff_video = ForceFieldVideo(
            tensor=tensor,
            metadata={
                "source": sequence.metadata.get("name", "unknown"),
                "task": task,
                "grid_shape": (H, W),
                "channel_names": channel_names,
                "sequence_metadata": dict(sequence.metadata),
                "vector_indices": vector_indices,
                "scalar_indices": scalar_indices,
                "field_type": "acceleration_fallback",
                "approximation": approx_note,
            },
        )

        record = ConversionRecord(
            sequence=sequence,
            grid_shape=(H, W),
            channel_names=channel_names,
            metadata={
                "field_shape": (H, W, tensor.shape[-1]),
                "approximation": approx_note,
            },
            vector_indices=vector_indices,
            scalar_indices=scalar_indices,
        )
        return ff_video, record

    # --- Normal path: use the explicitly provided force_field ---
    tensor = np.asarray(tensor, dtype=np.float32)
    if tensor.ndim != 4:
        raise ValueError(f"sequence.force_field must have shape (T,H,W,C). Got {tensor.shape}")

    T, H, W, C = tensor.shape

    if grid_shape is not None:
        if (H, W) != (int(grid_shape[0]), int(grid_shape[1])):
            raise ValueError(f"force_field grid {(H,W)} does not match requested grid_shape {grid_shape}")

    # Prefer explicit force-field channel names if provided
    channel_names = tuple(
        sequence.metadata.get(
            "force_field_channel_names",
            [f"F_{i}" for i in range(C)],
        )
    )

    vector_indices = sequence.metadata.get("force_field_vector_indices")
    scalar_indices = sequence.metadata.get("force_field_scalar_indices")

    ff_video = ForceFieldVideo(
        tensor=tensor,
        metadata={
            "source": sequence.metadata.get("name", "unknown"),
            "task": task,
            "grid_shape": (H, W),
            "channel_names": channel_names,
            "sequence_metadata": dict(sequence.metadata),
            "vector_indices": vector_indices,
            "scalar_indices": scalar_indices,
            "field_type": sequence.metadata.get("force_field_type"),
        },
    )

    record = ConversionRecord(
        sequence=sequence,
        grid_shape=(H, W),
        channel_names=channel_names,
        metadata={"field_shape": (H, W, C)},
        vector_indices=vector_indices,
        scalar_indices=scalar_indices,
    )
    return ff_video, record


def convert_from_force_field(
    video: ForceFieldVideo,
    conversion: ConversionRecord,
    *,
    mode: str = "attach_only",
) -> ObservationSequence:
    """
    Convert a diffusion output ForceFieldVideo back into an ObservationSequence.

    Current supported mode:
      - "attach_only": attach force_field tensor and keep original kinematic fields unchanged.
        (This is the correct thing for NS right now; reconstructing u,p from f requires a solve.)

    Returns a NEW ObservationSequence.
    """

    mode = str(mode).lower().strip()
    if mode != "attach_only":
        raise ValueError(
            f"Unsupported mode '{mode}'. Only 'attach_only' is implemented right now."
        )

    seq = conversion.sequence
    tensor = np.asarray(video.tensor, dtype=np.float32)

    if tensor.ndim != 4:
        raise ValueError(f"video.tensor must have shape (T,H,W,C). Got {tensor.shape}")

    # Keep original accelerations/velocities/positions as-is; just attach the new force_field
    new_meta = dict(seq.metadata)
    new_meta.update(
        {
            "recovered_from_force_field": True,
            "recovery_mode": "attach_only",
            "recovered_force_field_shape": tuple(tensor.shape),
            "recovered_force_field_channel_names": video.metadata.get("channel_names"),
            "recovered_force_field_task": video.metadata.get("task"),
        }
    )

    return ObservationSequence(
        positions=seq.positions.copy(),
        velocities=seq.velocities.copy(),
        accelerations=seq.accelerations.copy(),
        controls=seq.controls.copy(),
        times=seq.times.copy(),
        metadata=new_meta,
        force_field=tensor.copy(),
    )
