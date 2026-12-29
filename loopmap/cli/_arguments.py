# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Input and output validation shared by the installed commands."""

import argparse
import math
from pathlib import Path

from loopmap.models.accelerated import ACCELERATE_PRESETS
from loopmap.models.memory_efficient_inference import MEMORY_EFFICIENT_PRESETS

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
RESIZE_POLICIES = ("crop", "strict", "stretch")


def add_schedule_arguments(parser: argparse.ArgumentParser) -> None:
    """Add unified ``--accelerate`` and ``--memory-efficient`` CLI flags."""
    parser.add_argument(
        "--accelerate",
        choices=ACCELERATE_PRESETS,
        default="auto",
        help="inference acceleration preset (default: auto)",
    )
    parser.add_argument(
        "--memory-efficient",
        choices=MEMORY_EFFICIENT_PRESETS,
        default="auto",
        help="chunked / host-offload memory schedule (default: auto)",
    )
    parser.add_argument(
        "--no-quantize-weights",
        action="store_true",
        help="keep full FP32/BF16 trunk weights instead of default W8A16 INT8",
    )


def resolve_cli_memory_option(
    args: argparse.Namespace,
) -> str | dict[str, object]:
    """Build the ``memory_efficient`` option from parsed CLI arguments."""
    mem = getattr(args, "memory_efficient", "auto")
    if not getattr(args, "no_quantize_weights", False) or mem == "off":
        return mem
    if mem == "auto":
        return {"quantize_weights": False}
    return {"preset": mem, "quantize_weights": False}


def validate_device(device: str) -> str:
    import torch

    if isinstance(device, str) and device.strip().lower() == "mlx":
        from loopmap.mlx import mlx_is_available

        if not mlx_is_available():
            raise ValueError(
                "device='mlx' requires Apple Silicon MLX "
                "(`python -m pip install 'loopmap[mlx]'`)"
            )
        return "mlx"
    try:
        torch.device(device)
    except (RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"invalid device: {device!r}") from error
    return device


def validate_num_gpus(num_gpus: int, device: str) -> None:
    import torch

    from loopmap.models._device import device_count, device_is_available

    if num_gpus == 1:
        return
    if isinstance(device, str) and device.strip().lower() == "mlx":
        raise ValueError("--num-gpus > 1 requires --device cuda or xpu")
    dev_type = torch.device(device).type
    if dev_type not in ("cuda", "xpu"):
        raise ValueError("--num-gpus > 1 requires --device cuda or xpu")
    label = "CUDA" if dev_type == "cuda" else "Intel XPU"
    if not device_is_available(dev_type):
        raise ValueError(f"--num-gpus > 1 requires available {label} GPUs")
    available = device_count(dev_type)
    if available < num_gpus:
        raise ValueError(
            f"--num-gpus {num_gpus} requested, but only {available} {label} "
            "device(s) are visible"
        )


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def patch_multiple(text: str) -> int:
    value = positive_int(text)
    if value % 16:
        raise argparse.ArgumentTypeError("must be a positive multiple of 16")
    return value


def nonnegative_finite(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value < 0:
        raise argparse.ArgumentTypeError("must be finite and nonnegative")
    return value


def image_paths(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise ValueError(f"not an image directory: {directory}")
    paths = sorted(
        p
        for p in directory.iterdir()
        if p.suffix.lower() in IMAGE_SUFFIXES and p.is_file()
    )
    if not paths:
        raise ValueError(f"no supported images in {directory}")
    return paths


def output_file(path: Path) -> None:
    if path.is_symlink() and not path.exists():
        raise ValueError(f"output is a broken symlink: {path}")
    if path.exists() and not path.is_file():
        raise ValueError(f"output is not a regular file: {path}")
    for parent in path.parents:
        if parent.is_symlink() and not parent.exists():
            raise ValueError(f"output parent is a broken symlink: {parent}")
        if parent.exists() and not parent.is_dir():
            raise ValueError(f"output parent is not a directory: {parent}")


def empty_output_directory(path: Path) -> None:
    if path.is_symlink() and not path.exists():
        raise ValueError(f"output is a broken symlink: {path}")
    if not path.exists():
        output_file(path)
    elif not path.is_dir() or any(path.iterdir()):
        raise ValueError(f"output must be a new or empty directory: {path}")
