# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Configuration and preset resolution for accelerated LoopMap inference."""

from __future__ import annotations

import importlib.util
import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Literal

import torch
from torch import nn

AcceleratePreset = Literal["auto", "balanced", "sparse", "low_vram", "off"]
ActivePreset = Literal["balanced", "sparse", "low_vram"]

ACCELERATE_PRESETS: tuple[AcceleratePreset, ...] = (
    "auto",
    "balanced",
    "sparse",
    "low_vram",
    "off",
)


def triton_is_available() -> bool:
    """Return whether Triton is importable in the current Python environment."""
    return importlib.util.find_spec("triton") is not None


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def model_supports_accelerated_kernels(
    model: nn.Module, device: torch.device | None = None
) -> bool:
    """Check whether ``model`` and ``device`` support the Triton kernels."""
    if (
        device is not None
        and device.type == "cuda"
        and torch.cuda.is_available()
    ):
        idx = (
            torch.cuda.current_device()
            if device.index is None
            else device.index
        )
        major, _ = torch.cuda.get_device_capability(idx)
        if major < 8:
            return False
    embed_dim = getattr(model, "embed_dim", None)
    aggregator = getattr(model, "aggregator", None)
    if not isinstance(embed_dim, int) or aggregator is None:
        return False
    if not _is_power_of_two(embed_dim) or embed_dim < 32 or embed_dim > 4096:
        return False
    blocks = getattr(aggregator, "inter_frame_blocks", ())
    if not blocks:
        return False
    for blk in blocks:
        num_heads = getattr(blk.attn, "num_heads", 0)
        if num_heads <= 0 or embed_dim % num_heads != 0:
            return False
        head_dim = embed_dim // num_heads
        if not (_is_power_of_two(head_dim) and 16 <= head_dim <= 128):
            return False
    return True


def encoder_supports_fused_kernels(image_encoder: nn.Module) -> bool:
    """Check whether ``image_encoder`` uses dimensions supported by Triton."""
    vit = getattr(image_encoder, "patch_embed", None)
    vit_blocks = getattr(vit, "blocks", ())
    if vit is None or not vit_blocks:
        return False
    vit_dim = getattr(vit, "embed_dim", 0)
    if (
        not isinstance(vit_dim, int)
        or not _is_power_of_two(vit_dim)
        or vit_dim < 32
        or vit_dim > 4096
    ):
        return False
    for blk in vit_blocks:
        vit_heads = getattr(blk.attn, "num_heads", 0)
        if vit_heads <= 0 or vit_dim % vit_heads != 0:
            return False
        vit_hd = vit_dim // vit_heads
        if not (_is_power_of_two(vit_hd) and 16 <= vit_hd <= 128):
            return False
    return True


@dataclass(frozen=True)
class AcceleratedInference:
    """Fused Triton kernels and ASAP3R-style hybrid sparse global attention.

    Global cross-view blocks run dense attention up to ``dense_token_threshold``
    tokens across all views, and cluster-guided importance-sampled attention
    with Horvitz-Thompson ratio tail correction above that threshold (building
    on ASAP3R, https://asap3r.github.io/). Memory chunking and host offload are
    configured separately via :class:`loopmap.MemoryEfficientInference`.

    Attributes:
        preset: Active preset name (``"balanced"``, ``"sparse"``, or
            ``"low_vram"``).
        budget: Fraction of candidate patch keys sampled per query cluster in
            ``(0, 1]``.
        dense_token_threshold: Maximum global token count (``F * T``) that uses
            dense global attention before switching to sampled global attention.
            Set to ``0`` to sample at every sequence length.
        min_sampled_keys: Minimum sampled patch keys per ``(head, cluster)``
            when running sampled global attention.
        warm_start_kmeans: Reuse previous refinement pass query centroids on
            passes ``>= 2`` with fewer Lloyd iterations (``4 -> 2 -> 1``).
        fused_encoder: Run the DINOv3 ViT-L image encoder with fused Triton
            LayerNorm, RoPE, and MLP kernels.
        precache_bf16_weights: Cache contiguous BF16 copies of linear weights
            for inference (defaults to ``False`` in the ``"low_vram"`` preset).
        seed: Base random seed for reproducible per-layer key sampling.
    """

    preset: ActivePreset = "balanced"
    budget: float = 0.01
    dense_token_threshold: int = 53_248
    min_sampled_keys: int = 2_560
    warm_start_kmeans: bool = True
    fused_encoder: bool = True
    precache_bf16_weights: bool = True
    seed: int = 31

    def __post_init__(self) -> None:
        if self.preset not in ("balanced", "sparse", "low_vram"):
            raise ValueError(
                "accelerate.preset must be 'balanced', 'sparse', or "
                f"'low_vram', got {self.preset!r}."
            )
        if (
            isinstance(self.budget, bool)
            or not isinstance(self.budget, (int, float))
            or not math.isfinite(self.budget)
            or not (0.0 < float(self.budget) <= 1.0)
        ):
            raise ValueError(
                "accelerate.budget must be a finite float in (0, 1], "
                f"got {self.budget!r}."
            )
        object.__setattr__(self, "budget", float(self.budget))
        if (
            isinstance(self.dense_token_threshold, bool)
            or not isinstance(self.dense_token_threshold, int)
            or self.dense_token_threshold < 0
        ):
            raise ValueError(
                "accelerate.dense_token_threshold must be an integer >= 0, "
                f"got {self.dense_token_threshold!r}."
            )
        if (
            isinstance(self.min_sampled_keys, bool)
            or not isinstance(self.min_sampled_keys, int)
            or self.min_sampled_keys < 2
        ):
            raise ValueError(
                "accelerate.min_sampled_keys must be an integer >= 2, "
                f"got {self.min_sampled_keys!r}."
            )
        for name in (
            "warm_start_kmeans",
            "fused_encoder",
            "precache_bf16_weights",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"accelerate.{name} must be a bool.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError(
                f"accelerate.seed must be an integer, got {self.seed!r}."
            )

    @classmethod
    def from_preset(cls, preset: str) -> AcceleratedInference | None:
        """Construct an :class:`AcceleratedInference` from a preset name."""
        if preset == "off":
            return None
        if preset == "balanced":
            return cls(
                preset="balanced",
                budget=0.01,
                dense_token_threshold=53_248,
                min_sampled_keys=2_560,
                warm_start_kmeans=True,
                fused_encoder=True,
                precache_bf16_weights=True,
            )
        if preset == "sparse":
            return cls(
                preset="sparse",
                budget=0.01,
                dense_token_threshold=0,
                min_sampled_keys=2,
                warm_start_kmeans=True,
                fused_encoder=True,
                precache_bf16_weights=True,
            )
        if preset == "low_vram":
            return cls(
                preset="low_vram",
                budget=0.01,
                dense_token_threshold=32_768,
                min_sampled_keys=1_536,
                warm_start_kmeans=True,
                fused_encoder=True,
                precache_bf16_weights=False,
            )
        raise ValueError(
            f"Unknown accelerate preset {preset!r}; "
            f"expected one of {list(ACCELERATE_PRESETS)}."
        )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> AcceleratedInference:
        """Construct an :class:`AcceleratedInference` from a field mapping."""
        known = {field.name for field in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(
                f"Unknown accelerate options {sorted(unknown)}; "
                f"expected {sorted(known)}."
            )
        base_preset = values.get("preset", "balanced")
        base = cls.from_preset(base_preset)
        if base is None:
            raise ValueError("accelerate mapping preset cannot be 'off'.")
        merged = {
            field.name: getattr(base, field.name) for field in fields(cls)
        }
        merged.update(values)
        return cls(**merged)


AccelerateOptions = (
    AcceleratedInference | AcceleratePreset | Mapping[str, Any] | bool
)


def resolve_accelerated(
    options: AccelerateOptions,
    *,
    model: nn.Module,
    device: torch.device,
    sequence_parallel: bool = False,
) -> AcceleratedInference | None:
    """Resolve user-facing ``accelerate`` options for ``model``."""
    if options is False or options == "off":
        return None
    if options == "auto":
        if (
            sequence_parallel
            or device.type != "cuda"
            or not torch.cuda.is_available()
            or not triton_is_available()
            or not model_supports_accelerated_kernels(model, device)
        ):
            return None
        return AcceleratedInference.from_preset("balanced")

    if isinstance(options, AcceleratedInference):
        resolved = options
    elif options is True:
        resolved = AcceleratedInference.from_preset("balanced")
    elif isinstance(options, str):
        resolved = AcceleratedInference.from_preset(options)
    elif isinstance(options, Mapping):
        resolved = AcceleratedInference.from_mapping(options)
    else:
        raise ValueError(
            "accelerate must be an AcceleratedInference, preset name, "
            f"mapping, or bool, got {type(options).__name__}."
        )

    if resolved is None:
        return None
    if sequence_parallel:
        raise ValueError(
            "Accelerated inference runs on a single GPU; pass "
            "accelerate='off' (or 'auto') with sequence_parallel=True."
        )
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            "Accelerated LoopMap inference requires a CUDA device "
            "(use accelerate='auto' or 'off' on CPU)."
        )
    if not triton_is_available():
        raise RuntimeError(
            "Accelerated LoopMap inference requires Triton to be installed."
        )
    if not model_supports_accelerated_kernels(model, device):
        raise ValueError(
            "Model or GPU is not supported by accelerated Triton kernels "
            "(requires CUDA SM80+ and power-of-two embed_dim in [32, 4096] "
            "with head_dim in [16, 128])."
        )
    return resolved
