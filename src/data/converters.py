"""Utilities to convert observation sequences to/from force-field videos."""
from __future__ import annotations

from typing import Tuple

import numpy as np

from .types import ConversionRecord, ForceFieldVideo, ObservationSequence


def convert_to_force_field(
    sequence: ObservationSequence,
    grid_shape: Tuple[int, int] | None = None,
) -> tuple[ForceFieldVideo, ConversionRecord]:
    """Broadcast accelerations onto a regular grid for diffusion models."""

    tensor = sequence.force_field
    if tensor is None:
        if "field_shape" not in sequence.metadata and grid_shape is None:
            raise ValueError("grid_shape must be provided when metadata lacks 'field_shape'")

        T = sequence.sequence_length
        if grid_shape is None:
            h, w, c = sequence.metadata["field_shape"]
        else:
            h, w = grid_shape
            c = sequence.metadata.get("field_channels", 2)
        expected_features = h * w * c
        if sequence.accelerations.shape[1] != expected_features:
            forces = sequence.accelerations
            forces = forces.reshape(T, 1, 1, -1)
            tensor = np.broadcast_to(forces, (T, h, w, forces.shape[-1]))
        else:
            tensor = sequence.accelerations.reshape(T, h, w, c)
    else:
        T, h, w, _ = tensor.shape

    channel_names = tuple(
        sequence.metadata.get(
            "force_field_channel_names",
            sequence.metadata.get("channel_names", [f"F_{i}" for i in range(tensor.shape[-1])]),
        )
    )

    ff_video = ForceFieldVideo(
        tensor=tensor,
        metadata={
            "source": sequence.metadata.get("name", "unknown"),
            "grid_shape": (tensor.shape[1], tensor.shape[2]),
            "channel_names": channel_names,
            "sequence_metadata": sequence.metadata,
            "vector_indices": sequence.metadata.get("force_field_vector_indices"),
            "scalar_indices": sequence.metadata.get("force_field_scalar_indices"),
            "field_type": sequence.metadata.get("force_field_type"),
        },
    )
    record = ConversionRecord(
        sequence=sequence,
        grid_shape=(tensor.shape[1], tensor.shape[2]),
        channel_names=channel_names,
        metadata={"field_shape": (tensor.shape[1], tensor.shape[2], tensor.shape[-1])},
        vector_indices=sequence.metadata.get("force_field_vector_indices"),
        scalar_indices=sequence.metadata.get("force_field_scalar_indices"),
    )
    return ff_video, record


def convert_from_force_field(
    video: ForceFieldVideo, conversion: ConversionRecord
) -> ObservationSequence:
    """Recover an observation sequence from a diffusion output."""

    seq = conversion.sequence
    tensor = video.tensor
    flattened_forces = tensor.reshape(tensor.shape[0], -1)
    recovered = ObservationSequence(
        positions=seq.positions.copy(),
        velocities=seq.velocities.copy(),
        accelerations=flattened_forces,
        controls=seq.controls.copy(),
        times=seq.times.copy(),
        metadata={**seq.metadata, "recovered_from_force_field": True},
        force_field=tensor.copy(),
    )
    return recovered
