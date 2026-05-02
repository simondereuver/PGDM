from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

import numpy as np


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def append_csv_row(csv_path: str, row: dict[str, Any]) -> None:
    ensure_parent_dir(csv_path)
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
        f.flush()


def default_equations_csv_path(main_csv_path: str) -> str:
    p = Path(main_csv_path)
    if p.suffix:
        return str(p.with_name(f"{p.stem}_equations{p.suffix}"))
    return f"{main_csv_path}_equations.csv"


def safe_scalar(x: Any) -> Any:
    if x is None:
        return ""
    if isinstance(x, (str, int, float, bool)):
        return x
    try:
        if np.isscalar(x):
            return x.item() if hasattr(x, "item") else x
    except Exception:
        pass
    return str(x)
