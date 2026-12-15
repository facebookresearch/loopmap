# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-model execution schedule for accelerated single-GPU LoopMap inference."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn

from loopmap.models.memory_efficient_inference import (
    DEFAULT_OFFLOAD_ABOVE_PATCHES,
    LOW_VRAM_CHUNK_TOKENS,
    LOW_VRAM_OFFLOAD_ABOVE_PATCHES,
    MIN_CHUNK_TOKENS,
    MemoryEfficientInference,
    RetainedOutputs,
    check_memory_efficient_support,
    encode_images_memory_efficient,
)

from .config import AcceleratedInference, encoder_supports_fused_kernels

GIB_BYTES = 1024**3
SAFETY_VRAM_MARGIN_BYTES = 2 * GIB_BYTES
LOW_VRAM_SAFETY_MARGIN_BYTES = int(1.25 * GIB_BYTES)


@dataclass
class AcceleratedSession:
    """Mutable per-trajectory state (pass counter and warm-start centroids)."""

    step: int = 0
    centroids: dict[int, Tensor] = field(default_factory=dict)

    def reset(self) -> None:
        self.step = 0
        self.centroids.clear()


def default_memory_for_accelerated(
    accel: AcceleratedInference,
) -> MemoryEfficientInference:
    """Default chunking and offload paired with ``accel`` when ``auto``."""
    if accel.preset == "low_vram":
        return MemoryEfficientInference(
            chunk_tokens=LOW_VRAM_CHUNK_TOKENS,
            host_offload_above_patches=LOW_VRAM_OFFLOAD_ABOVE_PATCHES,
        )
    return MemoryEfficientInference(
        chunk_tokens=65_536,
        host_offload_above_patches=DEFAULT_OFFLOAD_ABOVE_PATCHES,
    )


def unchunked_memory_for_tokens(num_tokens: int) -> MemoryEfficientInference:
    """Single-tile GPU schedule used when ``memory_efficient='off'``."""
    return MemoryEfficientInference(
        chunk_tokens=max(MIN_CHUNK_TOKENS, num_tokens),
        host_offload_above_patches=None,
    )


def _normalize_cuda_device(device: torch.device) -> torch.device:
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _free_vram_bytes(device: torch.device, accel: AcceleratedInference) -> int:
    if device.type != "cuda":
        return 1 << 40
    norm_dev = _normalize_cuda_device(device)
    free_driver, _ = torch.cuda.mem_get_info(norm_dev)
    free_cached = int(torch.cuda.memory_reserved(norm_dev)) - int(
        torch.cuda.memory_allocated(norm_dev)
    )
    margin = (
        LOW_VRAM_SAFETY_MARGIN_BYTES
        if accel.preset == "low_vram"
        else SAFETY_VRAM_MARGIN_BYTES
    )
    return int(free_driver) + max(0, free_cached) - margin


def _choose_attend_slice(
    num_tokens: int,
    channels: int,
    chunk_tokens: int,
    device: torch.device,
    accel: AcceleratedInference,
) -> tuple[int, bool]:
    # K and V are already live in GPU memory when this runs; evaluate remaining
    # free bytes for retaining Q (2 * N * C) plus the attended + MLP buffers.
    free_bytes = _free_vram_bytes(device, accel)
    if free_bytes >= int(8.5 * num_tokens * channels):
        return num_tokens, True
    num_chunks = (num_tokens + chunk_tokens - 1) // chunk_tokens
    half_chunks = max(1, (num_chunks + 1) // 2)
    half_tokens = min(num_tokens, half_chunks * chunk_tokens)
    if free_bytes >= int(
        2.0 * num_tokens * channels + 6.5 * half_tokens * channels
    ):
        return half_tokens, True
    slice_tokens = chunk_tokens * 2
    keep_q = free_bytes >= int(
        2.0 * num_tokens * channels + 6.5 * slice_tokens * channels
    )
    return slice_tokens, keep_q


def encode_images_accelerated(
    image_encoder: nn.Module,
    images: Tensor,
    prefix_tokens: Tensor,
    patch_size: int,
    memory_config: MemoryEfficientInference | None,
    accel_config: AcceleratedInference,
    device: torch.device | None = None,
) -> Tensor:
    """Encode ``images`` into ``x_0`` using fused ViT kernels when enabled."""
    from . import fused_ops

    if getattr(image_encoder, "training", False):
        raise RuntimeError("Accelerated LoopMap inference requires eval mode.")
    exec_device = _normalize_cuda_device(
        next(image_encoder.parameters()).device if device is None else device
    )
    patches_per_frame = (images.shape[-2] // patch_size) * (
        images.shape[-1] // patch_size
    )
    tokens_per_frame = prefix_tokens.shape[2] + patches_per_frame
    eff_mem = memory_config or unchunked_memory_for_tokens(
        images.shape[0] * images.shape[1] * tokens_per_frame
    )
    use_fused_enc = (
        accel_config.fused_encoder
        and encoder_supports_fused_kernels(image_encoder)
    )
    with torch.cuda.device(exec_device):
        fused_ops.ensure_bf16_linear_cache(
            image_encoder,
            enabled=accel_config.precache_bf16_weights and use_fused_enc,
        )
        encoder_fn = (
            (
                lambda chunk: fused_ops.encode_vit_images_fused(
                    image_encoder, chunk
                )
            )
            if use_fused_enc
            else image_encoder
        )
        return encode_images_memory_efficient(
            encoder_fn,
            images,
            prefix_tokens,
            patch_size,
            eff_mem,
            sequence_parallel=None,
        )


def _run_global_block_accelerated(
    block: nn.Module,
    tokens_2d: Tensor,
    chunk_tokens: int,
    tokens_per_frame: int,
    patch_token_start: int,
    layer_index: int,
    accel_config: AcceleratedInference,
    session: AcceleratedSession,
) -> None:
    from . import fused_ops, sparse_ops

    num_tokens, channels = tokens_2d.shape
    num_heads = block.attn.num_heads
    head_dim = channels // num_heads
    chunks = [
        slice(start, min(start + chunk_tokens, num_tokens))
        for start in range(0, num_tokens, chunk_tokens)
    ]

    free_bytes = _free_vram_bytes(tokens_2d.device, accel_config)
    if (
        accel_config.dense_token_threshold > 0
        and num_tokens <= accel_config.dense_token_threshold
        and free_bytes >= int(6.0 * num_tokens * channels)
    ):
        fused_ops.run_dense_global_block_inplace(
            block, tokens_2d, chunks, free_vram_bytes=free_bytes
        )
        return

    key_pos, num_candidates = sparse_ops.order_candidate_and_special_keys(
        num_tokens, tokens_per_frame, patch_token_start, tokens_2d.device
    )
    if num_candidates <= 0:
        fused_ops.run_dense_global_block_inplace(
            block, tokens_2d, chunks, free_vram_bytes=free_bytes
        )
        return

    shape = (num_heads, num_tokens, head_dim)
    queries = torch.empty(shape, device=tokens_2d.device, dtype=torch.bfloat16)
    keys = torch.empty_like(queries)
    values = torch.empty_like(queries)
    strides = (0, num_tokens * head_dim, head_dim)
    for chunk in chunks:
        norm1_bf16 = fused_ops.layer_norm_to_bf16(tokens_2d[chunk], block.norm1)
        proj = fused_ops.linear_bf16(norm1_bf16, block.attn.qkv)
        fused_ops.normalize_heads(
            proj,
            block.attn,
            (queries, keys, values),
            strides,
            key_position=key_pos,
            first_row=chunk.start,
        )
        del proj, norm1_bf16

    eff_budget = accel_config.budget * num_tokens / num_candidates
    generator = torch.Generator(device=tokens_2d.device).manual_seed(
        accel_config.seed + layer_index
    )

    init_cents = None
    km_iters = sparse_ops.KMEANS_ITERATIONS
    if (
        accel_config.warm_start_kmeans
        and session.step >= 2
        and layer_index in session.centroids
    ):
        init_cents = session.centroids[layer_index]
        km_iters = 2 if session.step == 2 else 1

    plan, cents_fp32 = sparse_ops.build_sparse_plan(
        queries,
        keys,
        values,
        eff_budget,
        num_candidates,
        generator,
        init_centroids=init_cents,
        kmeans_iters=km_iters,
        min_sampled_keys=accel_config.min_sampled_keys,
    )
    if accel_config.warm_start_kmeans:
        session.centroids[layer_index] = cents_fp32

    attend_tokens, retain_q = _choose_attend_slice(
        num_tokens, channels, chunk_tokens, tokens_2d.device, accel_config
    )
    if retain_q and attend_tokens >= num_tokens:
        attended_all = sparse_ops.attend_with_plan(
            queries, keys, values, plan, 0, num_candidates, num_tokens
        ).flatten(1)
        del queries, keys, values, plan
        for chunk in chunks:
            fused_ops.finish_block_inplace(
                block, tokens_2d[chunk], attended_all[chunk]
            )
        del attended_all
        return

    queries_opt: Tensor | None = queries if retain_q else None
    if not retain_q:
        del queries

    for a_start in range(0, num_tokens, attend_tokens):
        a_stop = min(a_start + attend_tokens, num_tokens)
        if queries_opt is not None:
            q_slice = queries_opt[:, a_start:a_stop]
        else:
            s_len = a_stop - a_start
            norm1_bf16 = fused_ops.layer_norm_to_bf16(
                tokens_2d[a_start:a_stop], block.norm1
            )
            q_proj = fused_ops.q_linear_bf16(
                norm1_bf16, block.attn.qkv, channels
            )
            q_slice = torch.empty(
                num_heads,
                s_len,
                head_dim,
                device=tokens_2d.device,
                dtype=torch.bfloat16,
            )
            fused_ops.normalize_heads(
                q_proj, block.attn, (q_slice,), (0, s_len * head_dim, head_dim)
            )
            del q_proj, norm1_bf16
        attended = sparse_ops.attend_with_plan(
            q_slice, keys, values, plan, a_start, num_candidates, num_tokens
        ).flatten(1)
        del q_slice
        c_first = a_start // chunk_tokens
        c_stop = (a_stop + chunk_tokens - 1) // chunk_tokens
        for chunk in chunks[c_first:c_stop]:
            fused_ops.finish_block_inplace(
                block,
                tokens_2d[chunk],
                attended[chunk.start - a_start : chunk.stop - a_start],
            )
        del attended


def _refine_single_sample_accelerated(
    aggregator: nn.Module,
    token_fusion: nn.Linear,
    original_tokens: Tensor,
    latent_state: Tensor | None,
    patch_grid_hw: tuple[int, int],
    eff_mem: MemoryEfficientInference,
    accel_config: AcceleratedInference,
    retained_outputs: RetainedOutputs,
    exec_device: torch.device,
    session: AcceleratedSession,
) -> tuple[list[Tensor | None], Tensor]:
    from . import fused_ops

    tokens = fused_ops.build_aggregator_input(
        token_fusion, original_tokens, latent_state, eff_mem, exec_device
    )
    _, num_frames, num_tokens, embed_dim = tokens.shape
    patch_token_start = aggregator.patch_token_start
    frames_per_chunk = eff_mem.frames_per_chunk(num_tokens)
    frame_rope = aggregator.patch_rope(patch_grid_hw, exec_device)
    output_device = original_tokens.device
    final_layer = aggregator.depth - 1
    outputs: list[Tensor | None] = [None] * aggregator.depth

    with torch.autocast(
        device_type=exec_device.type,
        dtype=torch.bfloat16,
        enabled=exec_device.type == "cuda",
        cache_enabled=False,
    ):
        for layer_idx in range(aggregator.depth):
            frame_view = tokens.view(num_frames, num_tokens, embed_dim)
            for start in range(0, frame_view.shape[0], frames_per_chunk):
                fused_ops.run_dense_block_inplace(
                    aggregator.frame_blocks[layer_idx],
                    frame_view[start : start + frames_per_chunk],
                    frame_rope,
                )

            retained = None
            if layer_idx in aggregator.cached_layer_indices:
                if retained_outputs == "dense":
                    retained = tokens.new_empty(
                        (1, num_frames, num_tokens, 2 * embed_dim),
                        device=output_device,
                    )
                elif retained_outputs == "camera" and layer_idx == final_layer:
                    retained = tokens.new_empty(
                        (1, num_frames, patch_token_start, 2 * embed_dim)
                    )
            if retained is not None:
                retained[..., :embed_dim] = tokens[:, :, : retained.shape[2]]

            if aggregator.inter_frame_attention_types[layer_idx] == "global":
                _run_global_block_accelerated(
                    aggregator.inter_frame_blocks[layer_idx],
                    tokens.view(num_frames * num_tokens, embed_dim),
                    eff_mem.chunk_tokens,
                    num_tokens,
                    patch_token_start,
                    layer_idx,
                    accel_config,
                    session,
                )
            else:
                special = (
                    tokens[:, :, :patch_token_start]
                    .contiguous()
                    .view(1, num_frames * patch_token_start, embed_dim)
                )
                fused_ops.run_dense_block_inplace(
                    aggregator.inter_frame_blocks[layer_idx], special, None
                )
                tokens[:, :, :patch_token_start] = special.view(
                    1, num_frames, patch_token_start, embed_dim
                )

            if retained is not None:
                retained[..., embed_dim:] = tokens[:, :, : retained.shape[2]]
                outputs[layer_idx] = retained

    return outputs, tokens.to(output_device)


def refine_latent_accelerated(
    aggregator: nn.Module,
    token_fusion: nn.Linear,
    original_tokens: Tensor,
    latent_state: Tensor | None,
    patch_grid_hw: tuple[int, int],
    memory_config: MemoryEfficientInference | None,
    accel_config: AcceleratedInference,
    retained_outputs: RetainedOutputs,
    device: torch.device,
    session: AcceleratedSession,
) -> tuple[list[Tensor | None], Tensor]:
    """Run one accelerated fusion + aggregator pass on a single GPU."""
    from . import fused_ops

    check_memory_efficient_support()
    if aggregator.training:
        raise RuntimeError("Accelerated LoopMap inference requires eval mode.")
    if latent_state is not None and latent_state.shape != original_tokens.shape:
        raise ValueError("latent state shape must match raw input tokens.")

    batch_size, num_frames, num_tokens, _ = original_tokens.shape
    exec_device = _normalize_cuda_device(device)
    eff_mem = memory_config or unchunked_memory_for_tokens(
        num_frames * num_tokens
    )

    if latent_state is None:
        session.reset()
        session.step = 1
    else:
        session.step += 1

    with torch.cuda.device(exec_device):
        fused_ops.ensure_bf16_linear_cache(
            aggregator, enabled=accel_config.precache_bf16_weights
        )
        if batch_size == 1:
            return _refine_single_sample_accelerated(
                aggregator,
                token_fusion,
                original_tokens,
                latent_state,
                patch_grid_hw,
                eff_mem,
                accel_config,
                retained_outputs,
                exec_device,
                session,
            )

        # Batched LoopMap.forward: process each sample independently so batched
        # calls succeed cleanly without cross-sample centroid collisions.
        per_sample_outputs: list[list[Tensor | None]] = []
        per_sample_latents: list[Tensor] = []
        for b_idx in range(batch_size):
            sample_session = AcceleratedSession(step=session.step)
            s_out, s_lat = _refine_single_sample_accelerated(
                aggregator,
                token_fusion,
                original_tokens[b_idx : b_idx + 1],
                None
                if latent_state is None
                else latent_state[b_idx : b_idx + 1],
                patch_grid_hw,
                eff_mem,
                accel_config,
                retained_outputs,
                exec_device,
                sample_session,
            )
            per_sample_outputs.append(s_out)
            per_sample_latents.append(s_lat)

        merged_outputs: list[Tensor | None] = [
            None
            if per_sample_outputs[0][idx] is None
            else torch.cat([s[idx] for s in per_sample_outputs], dim=0)
            for idx in range(aggregator.depth)
        ]
        return merged_outputs, torch.cat(per_sample_latents, dim=0)
