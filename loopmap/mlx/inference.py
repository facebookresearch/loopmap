# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""High-level Apple Silicon MLX LoopMap inference API (``MLXLoopMapper``).

Loads standard LoopMap ``.safetensors`` checkpoints directly via ``mx.load``
and exposes the same ``.loop(...)`` interface and ``LoopResult`` /
``Reconstruction`` return types as :class:`loopmap.LoopMapper`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import torch
from torch import Tensor

from loopmap.inference import (
    LoopResult,
    Reconstruction,
    StoppingOptions,
    _stopping_config,
    _validate_images,
    decode_cameras_and_points,
)
from loopmap.models.accelerated.config import (
    AcceleratedInference,
    AccelerateOptions,
)
from loopmap.models.adaptive_stopping import (
    AdaptiveStoppingConfig,
    validated_decode_steps,
)
from loopmap.models.loopmap import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_HUB_REPO_ID,
    resolve_pretrained_checkpoint,
)
from loopmap.models.memory_efficient_inference import (
    MemoryEfficientInference,
    MemoryOptions,
)

from .heads import MLXCameraHead, MLXDenseHead
from .layers import (
    MLXAcceleratedSession,
    MLXAggregator,
    MLXImageEncoder,
    default_mlx_compute_dtype,
)


def _resolve_mlx_accelerate(
    options: AccelerateOptions,
) -> AcceleratedInference | None:
    if options is False or options == "off":
        return None
    if options == "auto" or options is True:
        return AcceleratedInference.from_preset("balanced")
    if isinstance(options, AcceleratedInference):
        return options
    if isinstance(options, str):
        return AcceleratedInference.from_preset(options)
    if isinstance(options, Mapping):
        return AcceleratedInference.from_mapping(options)
    raise ValueError(
        "accelerate must be an AcceleratedInference, preset name, "
        f"mapping, or bool, got {type(options).__name__}."
    )


def _resolve_mlx_memory(
    options: MemoryOptions, accelerated: AcceleratedInference | None
) -> MemoryEfficientInference | None:
    if options is False or options == "off":
        return None
    if options == "auto":
        if getattr(accelerated, "preset", None) == "low_vram":
            return MemoryEfficientInference(
                chunk_tokens=16_384,
                host_offload_above_patches=None,
                quantize_weights=True,
            )
        return MemoryEfficientInference(
            chunk_tokens=65_536,
            host_offload_above_patches=None,
            quantize_weights=True,
        )
    if isinstance(options, MemoryEfficientInference):
        return options
    if options is True:
        return MemoryEfficientInference(
            chunk_tokens=65_536, host_offload_above_patches=None
        )
    if isinstance(options, str):
        cfg = MemoryEfficientInference.from_preset(options)
        return cfg
    if isinstance(options, Mapping):
        base = (
            _resolve_mlx_memory("auto", accelerated)
            if "preset" not in options
            else None
        )
        return MemoryEfficientInference.from_mapping(options, base=base)
    raise ValueError(
        "memory_efficient must be a MemoryEfficientInference, preset name, "
        f"mapping, or bool, got {type(options).__name__}."
    )


def _mlx_latent_stopping_signal(
    previous_latent: mx.array, current_latent: mx.array, patch_token_start: int
) -> float:
    """Compute scalar FP32 latent-token RMSE stopping signal (batch=1)."""
    diff = current_latent.astype(mx.float32) - previous_latent.astype(
        mx.float32
    )
    token_rmse = mx.sqrt(mx.mean(mx.square(diff), axis=-1))  # (1, F, T)
    cam_term = mx.mean(token_rmse[:, :, 0])
    patch_term = mx.mean(token_rmse[:, :, patch_token_start:])
    val = cam_term + patch_term
    mx.eval(val)
    return float(val)


class _MLXAdaptiveStopping:
    """Single-batch adaptive stopping state for MLX refinement."""

    def __init__(self, config: AdaptiveStoppingConfig) -> None:
        self.config = config
        self.consecutive_hits = 0
        self.stopped = False
        self.stop_step = config.max_steps
        self.signals: list[float] = []
        self.previous_latent: mx.array | None = None

    def can_be_endpoint(self, step: int) -> bool:
        return not self.stopped and (
            step == self.config.max_steps
            or (
                step >= 2
                and self.config.cutoff > 0.0
                and (
                    self.config.patience == 1
                    or self.consecutive_hits + 1 >= self.config.patience
                )
            )
        )

    def update(
        self, latent_state: mx.array, patch_token_start: int, step: int
    ) -> bool:
        newly_stopped = False
        if self.previous_latent is not None and not self.stopped:
            sig = _mlx_latent_stopping_signal(
                self.previous_latent, latent_state, patch_token_start
            )
            self.signals.append(sig)
            if sig < self.config.cutoff:
                self.consecutive_hits += 1
            else:
                self.consecutive_hits = 0
            if self.consecutive_hits >= self.config.patience:
                self.stopped = True
                newly_stopped = True
                self.stop_step = step
        self.previous_latent = latent_state
        return newly_stopped or (
            not self.stopped and step == self.config.max_steps
        )


def _infer_model_config_from_weights(
    weights: dict[str, mx.array],
    override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "patch_size": int(
            weights["image_encoder.patch_embed.patch_embed.proj.weight"].shape[
                -1
            ]
        ),
        "embed_dim": int(weights["camera_token"].shape[-1]),
        "depth": len(
            {
                int(k.split("aggregator.frame_blocks.")[1].split(".")[0])
                for k in weights
                if k.startswith("aggregator.frame_blocks.")
            }
        ),
        "num_heads": int(
            weights["camera_token"].shape[-1]
            // int(
                weights["aggregator.frame_blocks.0.attn.q_norm.weight"].shape[0]
            )
        ),
        "num_register_tokens": int(weights["register_token"].shape[2]),
        "register_attention_block_indices": (2, 6, 9, 14, 20),
        "cached_layer_indices": (4, 11, 17, 23),
    }
    if override:
        cfg.update(dict(override))
    return cfg


class MLXLoopMapper:
    """Native Apple Silicon MLX inference wrapper matching ``LoopMapper``."""

    def __init__(
        self,
        weights: dict[str, mx.array],
        *,
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
        model_config: Mapping[str, Any] | None = None,
        compute_dtype: mx.Dtype | None = None,
    ) -> None:
        weights = {
            k: v
            for k, v in weights.items()
            if not k.startswith("dense_head.proj_conf.")
        }
        cfg = _infer_model_config_from_weights(weights, model_config)
        self.device = "mlx"
        self.patch_size = int(cfg["patch_size"])
        self.embed_dim = int(cfg["embed_dim"])
        self.depth = int(cfg["depth"])
        self.num_heads = int(cfg["num_heads"])
        self.num_register_tokens = int(cfg["num_register_tokens"])
        self.patch_token_start = 1 + self.num_register_tokens
        self.cached_layer_indices = tuple(
            sorted(set(cfg["cached_layer_indices"]))
        )
        self.register_attention_block_indices = tuple(
            sorted(cfg["register_attention_block_indices"])
        )

        self._accelerate_option: AccelerateOptions = accelerate
        self._memory_option: MemoryOptions = memory_efficient
        self.accelerated_inference = _resolve_mlx_accelerate(accelerate)
        self.memory_efficient_inference = _resolve_mlx_memory(
            memory_efficient, self.accelerated_inference
        )
        self.quantize_weights = bool(
            self.memory_efficient_inference is not None
            and self.memory_efficient_inference.quantize_weights
        )
        self.compute_dtype = (
            default_mlx_compute_dtype()
            if compute_dtype is None
            else compute_dtype
        )

        self.camera_token = weights["camera_token"].astype(mx.float32)
        self.register_token = weights["register_token"].astype(mx.float32)
        self.token_fusion_w = weights["token_fusion.weight"].astype(mx.float32)
        self.token_fusion_b = weights["token_fusion.bias"].astype(mx.float32)

        enc_periods = weights["image_encoder.patch_embed.rope_embed.periods"]
        enc_head_dim = 4 * int(enc_periods.shape[0])
        enc_num_heads = self.embed_dim // enc_head_dim
        self.image_encoder = MLXImageEncoder(
            weights,
            patch_size=self.patch_size,
            embed_dim=self.embed_dim,
            num_heads=enc_num_heads,
            compute_dtype=self.compute_dtype,
            quantize=self.quantize_weights,
        )
        self.aggregator = MLXAggregator(
            weights,
            embed_dim=self.embed_dim,
            depth=self.depth,
            num_heads=self.num_heads,
            num_register_tokens=self.num_register_tokens,
            register_attention_block_indices=self.register_attention_block_indices,
            cached_layer_indices=self.cached_layer_indices,
            compute_dtype=self.compute_dtype,
            quantize=self.quantize_weights,
        )
        self.camera_head = MLXCameraHead(weights, num_heads=16)
        self.dense_head = MLXDenseHead(
            weights,
            patch_size=self.patch_size,
            intermediate_layer_idx=self.cached_layer_indices,
        )
        mx.eval(
            self.camera_token,
            self.register_token,
            self.token_fusion_w,
            self.token_fusion_b,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
        model_config: Mapping[str, Any] | None = None,
        compute_dtype: mx.Dtype | None = None,
    ) -> MLXLoopMapper:
        """Load directly from a ``.safetensors`` checkpoint file into MLX."""
        checkpoint_path = Path(checkpoint).expanduser()
        weights = mx.load(str(checkpoint_path))
        if not isinstance(weights, dict):
            raise ValueError(
                f"{checkpoint_path} is not a LoopMap .safetensors state dict."
            )
        return cls(
            weights,
            accelerate=accelerate,
            memory_efficient=memory_efficient,
            model_config=model_config,
            compute_dtype=compute_dtype,
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_HUB_REPO_ID,
        *,
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
        filename: str = DEFAULT_CHECKPOINT_FILENAME,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        model_config: Mapping[str, Any] | None = None,
        compute_dtype: mx.Dtype | None = None,
    ) -> MLXLoopMapper:
        """Load from Hugging Face Hub or a local directory into MLX."""
        checkpoint_path, resolved_config = resolve_pretrained_checkpoint(
            pretrained_model_name_or_path,
            filename=filename,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        merged: dict[str, Any] = {}
        if resolved_config is not None:
            merged.update(resolved_config)
        if model_config is not None:
            merged.update(model_config)
        return cls.from_checkpoint(
            checkpoint_path,
            accelerate=accelerate,
            memory_efficient=memory_efficient,
            model_config=merged or None,
            compute_dtype=compute_dtype,
        )

    @classmethod
    def from_torch_model(
        cls,
        model: torch.nn.Module,
        *,
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
        model_config: Mapping[str, Any] | None = None,
        compute_dtype: mx.Dtype | None = None,
    ) -> MLXLoopMapper:
        """Build an ``MLXLoopMapper`` directly from a PyTorch ``LoopMap``."""
        sd = model.state_dict()
        weights = {
            k: mx.array(v.detach().cpu().float().numpy()) for k, v in sd.items()
        }
        inferred = dict(model_config or {})
        if hasattr(model, "aggregator"):
            agg = model.aggregator
            inferred.setdefault(
                "register_attention_block_indices",
                tuple(
                    i
                    for i, t in enumerate(agg.inter_frame_attention_types)
                    if t == "register"
                ),
            )
            inferred.setdefault(
                "cached_layer_indices",
                tuple(sorted(agg.cached_layer_indices)),
            )
        return cls(
            weights,
            accelerate=accelerate,
            memory_efficient=memory_efficient,
            model_config=inferred,
            compute_dtype=compute_dtype,
        )

    def _special_tokens(self, num_frames: int) -> mx.array:
        parts = []
        for tok in (self.camera_token, self.register_token):
            first = tok[:, 0:1]
            if num_frames > 1:
                others = mx.broadcast_to(
                    tok[:, 1:], (1, num_frames - 1, tok.shape[2], tok.shape[3])
                )
                combined = mx.concatenate([first, others], axis=1)
            else:
                combined = first
            parts.append(combined)
        return mx.concatenate(parts, axis=2)  # (1, F, 1+R, C)

    def _encode_images(
        self, images_nchw: np.ndarray, mem_cfg: MemoryEfficientInference | None
    ) -> mx.array:
        num_frames, _, height, width = images_nchw.shape
        patches_per_frame = (height // self.patch_size) * (
            width // self.patch_size
        )
        tokens_per_frame = self.patch_token_start + patches_per_frame
        chunk_tokens = (
            mem_cfg.chunk_tokens
            if mem_cfg is not None
            else max(8192, num_frames * tokens_per_frame)
        )
        frames_per_chunk = max(1, chunk_tokens // tokens_per_frame)

        images_nhwc = np.transpose(images_nchw, (0, 2, 3, 1))
        patch_parts: list[mx.array] = []
        for start in range(0, num_frames, frames_per_chunk):
            stop = min(start + frames_per_chunk, num_frames)
            chunk = mx.array(images_nhwc[start:stop], dtype=mx.float32)
            patch_parts.append(self.image_encoder.encode_chunk(chunk))
        patches = mx.concatenate(patch_parts, axis=0)[None]  # (1, F, P, C)
        special = self._special_tokens(num_frames)
        x0 = mx.concatenate([special, patches], axis=2)
        mx.eval(x0)
        return x0

    def _fuse_tokens(
        self, original_tokens: mx.array, latent_state: mx.array
    ) -> mx.array:
        c = self.embed_dim
        w0_t = self.token_fusion_w[:, :c].T
        w1_t = self.token_fusion_w[:, c:].T
        out = original_tokens @ w0_t + latent_state @ w1_t + self.token_fusion_b
        mx.eval(out)
        return out

    def _decode_step(
        self,
        cached: dict[int, mx.array],
        num_frames: int,
        height: int,
        width: int,
        step: int,
    ) -> Reconstruction:
        final_layer = self.depth - 1
        pose_mx = self.camera_head(cached[final_layer], self.patch_token_start)
        depth_mx = self.dense_head(
            cached,
            num_frames=num_frames,
            height=height,
            width=width,
            patch_token_start=self.patch_token_start,
        )
        mx.eval(pose_mx, depth_mx)
        pose_t = torch.from_numpy(
            np.array(pose_mx, dtype=np.float32, copy=True)
        )
        depth_t = torch.from_numpy(
            np.array(depth_mx, dtype=np.float32, copy=True)
        )
        c2w, intrinsics, points = decode_cameras_and_points(pose_t, depth_t)
        return Reconstruction(
            c2w[0], intrinsics[0], depth_t[0], points[0], step
        )

    def loop(
        self,
        images: Tensor | np.ndarray | None = None,
        *,
        max_steps: int | None = None,
        decode_steps: Sequence[int] | None = None,
        adaptive_stopping: StoppingOptions | None = None,
        accelerate: AccelerateOptions | None = None,
        memory_efficient: MemoryOptions | None = None,
        resume: Any = None,
        return_state: bool = False,
        sequence_parallel: bool = False,
    ) -> LoopResult:
        """Run the LoopMap refinement loop natively on Apple Silicon via MLX."""
        if sequence_parallel:
            raise ValueError(
                "MLXLoopMapper runs single-device on Apple Silicon."
            )
        if resume is not None or return_state:
            raise NotImplementedError(
                "return_state/resume is not yet supported on MLXLoopMapper."
            )
        if isinstance(images, np.ndarray):
            images = torch.from_numpy(images)
        validated = _validate_images(images)
        images_np = validated.detach().cpu().float().numpy()
        num_frames, _, height, width = images_np.shape
        patch_grid_hw = (height // self.patch_size, width // self.patch_size)

        stop_cfg = _stopping_config(adaptive_stopping, max_steps)
        decode = validated_decode_steps(decode_steps or (), stop_cfg.max_steps)
        decode_set = set(decode)

        active_acc = (
            self.accelerated_inference
            if accelerate is None
            else _resolve_mlx_accelerate(accelerate)
        )
        active_mem = (
            self.memory_efficient_inference
            if memory_efficient is None
            else _resolve_mlx_memory(memory_efficient, active_acc)
        )

        x0 = self._encode_images(images_np, active_mem)
        latent_state: mx.array | None = None
        session = MLXAcceleratedSession()
        stopping = _MLXAdaptiveStopping(stop_cfg)
        reconstructions: dict[int, Reconstruction] = {}
        executed = 0

        for step in range(1, stop_cfg.max_steps + 1):
            executed = step
            session.step = step
            retain_dense = stopping.can_be_endpoint(step) or step in decode_set
            agg_in = (
                x0
                if latent_state is None
                else self._fuse_tokens(x0, latent_state)
            )
            cached, latent_state = self.aggregator(
                agg_in,
                patch_grid_hw,
                memory_config=active_mem,
                accel_config=active_acc,
                retain_dense=retain_dense,
                session=session,
            )

            takes_endpoint = stopping.update(
                latent_state, self.patch_token_start, step
            )
            if takes_endpoint or step in decode_set:
                reconstructions[step] = self._decode_step(
                    cached, num_frames, height, width, step
                )
            del cached
            if stopping.stopped and (not decode or step >= decode[-1]):
                break

        return LoopResult(
            reconstructions=reconstructions,
            stop_step=stopping.stop_step,
            stopped=stopping.stopped,
            executed_steps=executed,
            signals=stopping.signals,
            state=None,
        )
