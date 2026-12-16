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
from functools import lru_cache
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


@lru_cache(maxsize=16)
def _probe_triton_cuda_index(device_index: int) -> bool:
    """Verify Triton can compile and launch a minimal kernel on ``cuda:idx``."""
    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _probe_kernel(OUT):
            tl.store(OUT, 1)

        with torch.cuda.device(device_index):
            probe = torch.zeros(
                1, device=f"cuda:{device_index}", dtype=torch.int32
            )
            _probe_kernel[(1,)](probe)
        return True
    except Exception:
        return False


def triton_is_usable(device: torch.device | None = None) -> bool:
    """Return whether Triton is installed and launchable on ``device``."""
    if not triton_is_available():
        return False
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return True
    idx = torch.cuda.current_device() if device.index is None else device.index
    return _probe_triton_cuda_index(int(idx))


def device_supports_bf16_autocast(device: torch.device | None) -> bool:
    """Return whether ``device`` natively supports CUDA BF16 autocast."""
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return False
    if getattr(torch.version, "hip", None) is not None:
        return bool(torch.cuda.is_bf16_supported())
    idx = torch.cuda.current_device() if device.index is None else device.index
    major, _ = torch.cuda.get_device_capability(idx)
    return major >= 8


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _cuda_device_capability_and_name(
    device: torch.device | None,
) -> tuple[tuple[int, int], str] | None:
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return None
    idx = torch.cuda.current_device() if device.index is None else device.index
    return torch.cuda.get_device_capability(idx), torch.cuda.get_device_name(
        idx
    )


def cuda_supports_native_bf16(device: torch.device | None) -> bool:
    """Return whether ``device`` is an SM80+ NVIDIA CUDA GPU supporting BF16."""
    if getattr(torch.version, "hip", None) is not None:
        return False
    info = _cuda_device_capability_and_name(device)
    if info is None:
        return False
    (major, _minor), _name = info
    return major >= 8


def _model_dimension_issue(model: nn.Module) -> str | None:
    embed_dim = getattr(model, "embed_dim", None)
    aggregator = getattr(model, "aggregator", None)
    if not isinstance(embed_dim, int) or aggregator is None:
        return "model does not expose integer embed_dim and aggregator"
    if not _is_power_of_two(embed_dim) or embed_dim < 32 or embed_dim > 4096:
        return f"model embed_dim={embed_dim} is outside power-of-two [32, 4096]"
    blocks = getattr(aggregator, "inter_frame_blocks", ())
    if not blocks:
        return "model aggregator has no inter_frame_blocks"
    for blk in blocks:
        num_heads = getattr(blk.attn, "num_heads", 0)
        if num_heads <= 0 or embed_dim % num_heads != 0:
            return (
                f"invalid attention num_heads={num_heads} "
                f"for embed_dim={embed_dim}"
            )
        head_dim = embed_dim // num_heads
        if not (_is_power_of_two(head_dim) and 16 <= head_dim <= 128):
            return (
                f"attention head_dim={head_dim} "
                "is outside power-of-two [16, 128]"
            )
    return None


def model_supports_accelerated_kernels(
    model: nn.Module, device: torch.device | None = None
) -> bool:
    """Check whether ``model`` and ``device`` support the Triton kernels."""
    if (
        device is not None
        and device.type == "cuda"
        and torch.cuda.is_available()
        and not cuda_supports_native_bf16(device)
    ):
        return False
    return _model_dimension_issue(model) is None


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
            device.type != "cuda"
            or not torch.cuda.is_available()
            or not model_supports_accelerated_kernels(model, device)
            or not triton_is_usable(device)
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
    preset_label = f"accelerate={resolved.preset!r}"
    if device.type != "cuda" or not torch.cuda.is_available():
        reason = (
            f"device is {str(device)!r}"
            if device.type != "cuda"
            else "no CUDA GPU is available"
        )
        raise RuntimeError(
            f"{preset_label} requires a CUDA GPU, but {reason}. "
            "Use accelerate='auto' or accelerate='off' (CLI: --accelerate off)."
        )
    if not cuda_supports_native_bf16(device):
        info = _cuda_device_capability_and_name(device)
        if getattr(torch.version, "hip", None) is not None:
            gpu_desc = "an AMD ROCm HIP device"
        elif info is not None:
            (maj, minr), gname = info
            gpu_desc = f"{gname!r} (compute capability {maj}.{minr})"
        else:
            gpu_desc = str(device)
        raise ValueError(
            f"{preset_label} requires an NVIDIA Ampere (SM 8.0+) or newer GPU "
            f"with native BF16 Tensor Cores, but {device} is {gpu_desc}. "
            "Use accelerate='auto' or accelerate='off' (CLI: --accelerate off) "
            "to run standard PyTorch with memory_efficient chunking and W8A16 "
            "weight quantization."
        )
    if not triton_is_usable(device):
        raise RuntimeError(
            f"{preset_label} requires a working Triton toolchain on {device}, "
            "but Triton is missing or could not compile/launch on this "
            "driver/environment. Install compatible Triton or use "
            "accelerate='auto' / accelerate='off' (CLI: --accelerate off); "
            "memory_efficient='auto' still chunks activations and quantizes "
            "weights via PyTorch."
        )
    dim_issue = _model_dimension_issue(model)
    if dim_issue is not None:
        raise ValueError(
            f"{preset_label} does not support this model architecture "
            f"({dim_issue}). Use accelerate='auto' or accelerate='off' "
            "(CLI: --accelerate off)."
        )
    return resolved
