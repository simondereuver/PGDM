"""Deterministic wrappers to create physics observation sequences."""
from __future__ import annotations

from typing import Any, Callable, Dict

from src.data.types import ObservationSequence
from src.equations.navier_stokes import make_navier_stokes_sequence
from src.equations.heat_conduction import make_heat_conduction_sequence

DatasetFactory = Callable[..., ObservationSequence]

_DATASET_FACTORIES: Dict[str, DatasetFactory] = {
    "navier_stokes": make_navier_stokes_sequence,
    "heat_conduction": make_heat_conduction_sequence,
}


def list_available_tasks() -> list[str]:
    """Return the sorted list of dataset keys the pipeline can generate."""

    return sorted(_DATASET_FACTORIES.keys())


def generate_sequence(task: str, **task_kwargs: Any) -> ObservationSequence:
    """Instantiate the requested ObservationSequence."""

    try:
        factory = _DATASET_FACTORIES[task]
    except KeyError as exc:  # pragma: no cover - defensive path
        available = ", ".join(list_available_tasks())
        raise ValueError(f"Unknown task '{task}'. Available tasks: {available}") from exc
    return factory(**task_kwargs)
