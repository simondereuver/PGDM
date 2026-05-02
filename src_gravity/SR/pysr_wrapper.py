"""Helper utilities for running PySR on ObservationSequence data."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split

from src.data.types import ObservationSequence

try:  # pragma: no cover - import guard
    from pysr import PySRRegressor
except ModuleNotFoundError:  # pragma: no cover - allows docs/tests without PySR
    PySRRegressor = None


from typing import Literal, Optional

DatasetMode = Literal["auto", "sequence", "physics"]
NSComponent = Literal["x", "y"]

@dataclass
class SymbolicRegressionConfig:
    output_idx: int = 0
    test_size: float = 0.2
    random_state: int = 0
    model_kwargs: Dict[str, Any] = field(default_factory=dict)

    dataset_mode: DatasetMode = "physics"
    sample_count: Optional[int] = 50_000
    navier_component: NSComponent = "x"

    def resolved_model_kwargs(self) -> Dict[str, Any]:
        """Return model kwargs (placeholder for future defaults/overrides)."""
        defaults = {
            "binary_operators": ["+", "-", "*"],
            "unary_operators": [],
            "model_selection": "best",
            "verbosity": 1,
            "progress": True,
        }
        # User-specified keys override defaults
        merged = {**defaults, **self.model_kwargs}
        return merged


def run_symbolic_regression(
    sequence: ObservationSequence, cfg: SymbolicRegressionConfig | None = None
) -> Dict[str, Any]:
    """Fit PySR and report simple metrics."""

    if PySRRegressor is None:  # pragma: no cover - import guard
        return {
            "error": "PySR not installed",
            "detail": "Install pysr to enable symbolic regression",
        }

    cfg = cfg or SymbolicRegressionConfig()
    from src.SR.physics_datasets import SR_BUILDERS

    task_name = str(sequence.metadata.get("name", ""))

    use_physics = (
        cfg.dataset_mode in ("auto", "physics")
        and task_name in SR_BUILDERS
    )

    if use_physics:
        if task_name == "navier_stokes":
            ds = SR_BUILDERS[task_name](
                sequence,
                component=cfg.navier_component,
                sample_count=cfg.sample_count,
                seed=cfg.random_state,
            )
        else:
            ds = SR_BUILDERS[task_name](
                sequence,
                sample_count=cfg.sample_count,
                seed=cfg.random_state,
            )
        X, y, feature_names = ds.X, ds.y, ds.feature_names
    else:
        print(
            f"[SR] Falling back to sequence features (dataset_mode={cfg.dataset_mode}, task={task_name});"
            " PDE-specific builder not applied."
        )
        X, y, feature_names = sequence.regression_view(output_idx=cfg.output_idx)

    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=cfg.test_size, random_state=cfg.random_state
    )
    model = PySRRegressor(**cfg.resolved_model_kwargs())
    model.fit(Xtr, ytr, variable_names=feature_names)
    preds = model.predict(Xte)
    mse = float(mean_squared_error(yte, preds))
    print(f"Model = {model}")
    return {
        "model": model,
        "best_equation": model.get_best(),
        "test_mse": mse,
        "feature_names": feature_names,
        "target_idx": cfg.output_idx,
    }


__all__ = ["SymbolicRegressionConfig", "run_symbolic_regression"]