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
<<<<<<< HEAD
    ensure_parent_dir(csv_path)
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
=======
    """
    Append one dictionary row to a CSV file while preserving the existing
    header order. This avoids corrupting rows when different code paths
    construct dictionaries with different insertion orders.
    """
    ensure_parent_dir(csv_path)

    path_exists = os.path.exists(csv_path)
    file_nonempty = path_exists and os.path.getsize(csv_path) > 0

    row = {str(k): safe_scalar(v) for k, v in row.items()}

    if file_nonempty:
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            existing_header = next(reader, None)

        if existing_header is None:
            fieldnames = list(row.keys())
            write_header = True
        else:
            fieldnames = list(existing_header)
            write_header = False

            extra_keys = [k for k in row.keys() if k not in fieldnames]
            if extra_keys:
                raise ValueError(
                    f"Row contains keys not present in existing CSV header for {csv_path}: "
                    f"{extra_keys}. This would corrupt the CSV. Use a fixed schema or "
                    f"delete/regenerate the CSV with the full header."
                )
    else:
        fieldnames = list(row.keys())
        write_header = True

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="raise",
        )
        if write_header:
>>>>>>> origin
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
