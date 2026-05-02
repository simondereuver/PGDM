from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch


def is_state_dict_like(obj: Any) -> bool:
    if not isinstance(obj, dict) or len(obj) == 0:
        return False

    tensor_count = sum(torch.is_tensor(v) for v in obj.values())
    return tensor_count > 0 and tensor_count / max(len(obj), 1) > 0.5


def safe_tensor_stats(x: torch.Tensor) -> dict[str, Any]:
    info = {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "device": str(x.device),
        "numel": x.numel(),
        "requires_grad": bool(getattr(x, "requires_grad", False)),
    }

    if x.numel() == 0:
        return info

    if x.is_floating_point() or x.is_complex():
        y = x.detach().float().cpu()
        info.update(
            {
                "mean": float(y.mean()),
                "std": float(y.std()) if y.numel() > 1 else 0.0,
                "min": float(y.min()),
                "max": float(y.max()),
                "has_nan": bool(torch.isnan(y).any()),
                "has_inf": bool(torch.isinf(y).any()),
            }
        )
    elif x.dtype == torch.bool:
        y = x.detach().cpu()
        info.update(
            {
                "true_count": int(y.sum()),
                "false_count": int(y.numel() - y.sum()),
            }
        )
    else:
        y = x.detach().cpu()
        info.update(
            {
                "min": int(y.min()),
                "max": int(y.max()),
            }
        )

    return info


def print_header(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def print_subheader(title: str) -> None:
    print("\n" + "-" * 100)
    print(title)
    print("-" * 100)


def pretty(obj: Any) -> str:
    try:
        return json.dumps(obj, indent=2, default=str)
    except Exception:
        return str(obj)


def summarize_state_dict(
    sd: dict[str, Any],
    *,
    name: str,
    show_stats: bool,
    max_keys: int | None,
) -> None:
    tensor_items = [(k, v) for k, v in sd.items() if torch.is_tensor(v)]
    non_tensor_items = [(k, v) for k, v in sd.items() if not torch.is_tensor(v)]

    print_subheader(f"{name} | state_dict-like object")
    print(f"Total entries: {len(sd)}")
    print(f"Tensor entries: {len(tensor_items)}")
    print(f"Non-tensor entries: {len(non_tensor_items)}")

    total_params = 0
    trainable_like_params = 0

    for _, tensor in tensor_items:
        n = tensor.numel()
        total_params += n
        if tensor.is_floating_point():
            trainable_like_params += n

    print(f"Total tensor elements: {total_params:,}")
    print(f"Floating-point tensor elements: {trainable_like_params:,}")

    if non_tensor_items:
        print_subheader(f"{name} | non-tensor entries inside state_dict")
        for k, v in non_tensor_items:
            print(f"{k}: {repr(v)}")

    print_subheader(f"{name} | tensor entries")

    shown = 0
    for k, tensor in tensor_items:
        if max_keys is not None and shown >= max_keys:
            remaining = len(tensor_items) - shown
            print(f"... skipped {remaining} more tensor entries because --max-keys={max_keys}")
            break

        if show_stats:
            stats = safe_tensor_stats(tensor)
            print(f"{k}: {pretty(stats)}")
        else:
            print(
                f"{k}: shape={tuple(tensor.shape)}, "
                f"dtype={tensor.dtype}, "
                f"numel={tensor.numel():,}"
            )

        shown += 1


def inspect_object(
    obj: Any,
    *,
    name: str,
    depth: int = 0,
    max_depth: int = 8,
    show_stats: bool = False,
    max_keys: int | None = None,
) -> None:
    indent = "  " * depth

    if depth > max_depth:
        print(f"{indent}<max depth reached>")
        return

    if torch.is_tensor(obj):
        if show_stats:
            print(f"{indent}{pretty(safe_tensor_stats(obj))}")
        else:
            print(
                f"{indent}Tensor(shape={tuple(obj.shape)}, "
                f"dtype={obj.dtype}, "
                f"numel={obj.numel():,})"
            )
        return

    if isinstance(obj, dict):
        if is_state_dict_like(obj):
            summarize_state_dict(
                obj,
                name=name,
                show_stats=show_stats,
                max_keys=max_keys,
            )
            return

        print(f"{indent}dict with {len(obj)} keys")

        keys = list(obj.keys())
        for i, key in enumerate(keys):
            if max_keys is not None and i >= max_keys:
                remaining = len(keys) - i
                print(f"{indent}... skipped {remaining} more keys because --max-keys={max_keys}")
                break

            value = obj[key]
            print(f"{indent}{repr(key)}:")

            if isinstance(value, dict) and is_state_dict_like(value):
                summarize_state_dict(
                    value,
                    name=f"{name}.{key}",
                    show_stats=show_stats,
                    max_keys=max_keys,
                )
            else:
                inspect_object(
                    value,
                    name=f"{name}.{key}",
                    depth=depth + 1,
                    max_depth=max_depth,
                    show_stats=show_stats,
                    max_keys=max_keys,
                )

        return

    if isinstance(obj, (list, tuple)):
        print(f"{indent}{type(obj).__name__} with {len(obj)} items")
        for i, value in enumerate(obj):
            if max_keys is not None and i >= max_keys:
                remaining = len(obj) - i
                print(f"{indent}... skipped {remaining} more items because --max-keys={max_keys}")
                break

            print(f"{indent}[{i}]:")
            inspect_object(
                value,
                name=f"{name}[{i}]",
                depth=depth + 1,
                max_depth=max_depth,
                show_stats=show_stats,
                max_keys=max_keys,
            )
        return

    print(f"{indent}{repr(obj)}")


def load_checkpoint(path: Path) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        # Older PyTorch versions do not support weights_only.
        return torch.load(path, map_location="cpu")


def inspect_checkpoint(
    path: Path,
    *,
    label: str,
    show_stats: bool,
    max_depth: int,
    max_keys: int | None,
) -> None:
    print_header(f"{label}: {path}")

    if not path.exists():
        print(f"ERROR: file does not exist: {path}")
        return

    print(f"File size: {path.stat().st_size / (1024 ** 2):.2f} MB")

    ckpt = load_checkpoint(path)

    print_subheader("Top-level object")
    print(f"Type: {type(ckpt)}")

    if isinstance(ckpt, dict):
        print(f"Top-level keys: {list(ckpt.keys())}")

    inspect_object(
        ckpt,
        name=label,
        depth=0,
        max_depth=max_depth,
        show_stats=show_stats,
        max_keys=max_keys,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect PyTorch .pt checkpoints and print saved metadata, keys, tensor shapes, and optional stats."
    )

    parser.add_argument(
        "--dm-ckpt",
        type=Path,
        required=True,
        help="Path to diffusion model checkpoint, e.g. dm_last.pt",
    )

    parser.add_argument(
        "--corrector-ckpt",
        type=Path,
        required=True,
        help="Path to corrector checkpoint, e.g. corrector_best.pt",
    )

    parser.add_argument(
        "--stats",
        action="store_true",
        help="Also print mean/std/min/max for tensors. This is slower but useful.",
    )

    parser.add_argument(
        "--max-depth",
        type=int,
        default=8,
        help="Maximum recursion depth for nested metadata.",
    )

    parser.add_argument(
        "--max-keys",
        type=int,
        default=None,
        help="Maximum number of keys/items/tensors to print per container. Default: print all.",
    )

    args = parser.parse_args()

    inspect_checkpoint(
        args.dm_ckpt,
        label="DM checkpoint",
        show_stats=args.stats,
        max_depth=args.max_depth,
        max_keys=args.max_keys,
    )

    inspect_checkpoint(
        args.corrector_ckpt,
        label="Corrector checkpoint",
        show_stats=args.stats,
        max_depth=args.max_depth,
        max_keys=args.max_keys,
    )


if __name__ == "__main__":
    main()