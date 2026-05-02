"""End-to-end orchestration utilities for PGDM experiments."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from src.data.converters import convert_from_force_field, convert_to_force_field
#from src.data.generate_dataset import generate_sequence, list_available_tasks
from src.data.types import ForceFieldVideo, ObservationSequence
from src.SR.pysr_wrapper import SymbolicRegressionConfig, run_symbolic_regression


@dataclass
class DataGenerationConfig:
    """Controls how we obtain or shape observation sequences."""

    grid_shape: Optional[Tuple[int, int]] = None
    task_kwargs: Dict[str, Any] = field(default_factory=dict)
    preset_sequence: Optional[ObservationSequence] = None


@dataclass
class PipelineConfig:
    """Composite configuration covering data, diffusion, and SR blocks."""

    data: DataGenerationConfig = field(default_factory=DataGenerationConfig)
    sr: SymbolicRegressionConfig = field(default_factory=SymbolicRegressionConfig)


@dataclass
class PipelineResult:
    """Structured outputs from ``run_pipeline``."""

    task: str
    original_sequence: ObservationSequence
    force_field: ForceFieldVideo
    recovered_sequence: ObservationSequence
    sr_summary: Dict[str, Any]


def _obtain_sequence(task: str, cfg: DataGenerationConfig) -> ObservationSequence:
    if cfg.preset_sequence is not None:
        return cfg.preset_sequence
    return generate_sequence(task, **cfg.task_kwargs)


def run_pipeline(task: str, config: PipelineConfig) -> PipelineResult:
    """Execute the canonical PGDM workflow for a named physics task."""

    sequence = _obtain_sequence(task, config.data)
    ff_video, conversion = convert_to_force_field(sequence, grid_shape=config.data.grid_shape)

    recovered_sequence = convert_from_force_field(ff_video, conversion)

    sr_summary = run_symbolic_regression(recovered_sequence, config.sr)

    return PipelineResult(
        task=task,
        original_sequence=sequence,
        force_field=ff_video,
        recovered_sequence=recovered_sequence,
        sr_summary=sr_summary,
    )

def list_available_tasks() ->list[str]:
    return ["heat", "electricity", "fluid", "all"]
def available_tasks() -> list[str]:
    """Expose available dataset names for CLI/notebooks."""

    return list_available_tasks()