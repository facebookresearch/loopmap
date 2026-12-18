# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Optional native Apple Silicon MLX backend for LoopMap inference."""

from __future__ import annotations

import importlib.util
import os

# Keep FP32 heads and token fusion in IEEE float32 (matching PyTorch's default
# allow_tf32=False and LoopMap's physical-quantity precision contract).
os.environ.setdefault("MLX_ENABLE_TF32", "0")


def mlx_is_available() -> bool:
    """Return whether ``mlx`` is importable in the current environment."""
    return importlib.util.find_spec("mlx") is not None


__all__ = ["MLXLoopMapper", "mlx_is_available"]


def __getattr__(name: str):
    if name == "MLXLoopMapper":
        from .inference import MLXLoopMapper

        return MLXLoopMapper
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
