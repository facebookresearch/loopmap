# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""MLX transformer layers, DINOv3 ImageEncoder, and LoopMap Aggregator."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from loopmap.models.accelerated.config import AcceleratedInference
from loopmap.models.memory_efficient_inference import MemoryEfficientInference

from .sparse_attention import (
    KMEANS_ITERATIONS,
    attend_with_plan_mlx,
    build_sparse_plan_mlx,
    mlx_gather_stream,
    order_candidate_and_special_indices,
)

_INV_SQRT2 = 0.7071067811865476
_RESNET_MEAN = (0.485, 0.456, 0.406)
_RESNET_STD = (0.229, 0.224, 0.225)
_QMM_GROUP_SIZE = 64
_QMM_BITS = 8


def _gelu(x: mx.array) -> mx.array:
    """Exact GELU using precompiled MLX ops (no runtime Metal source JIT)."""
    return 0.5 * x * (1.0 + mx.erf(x * _INV_SQRT2))


def default_mlx_compute_dtype() -> mx.Dtype:
    """Return ``mx.bfloat16`` on Apple Silicon supporting BF16, else FP16."""
    try:
        x = mx.zeros((2, 4), dtype=mx.bfloat16)
        y = x @ mx.zeros((4, 4), dtype=mx.bfloat16)
        mx.eval(y)
        return mx.bfloat16
    except Exception:
        return mx.float16


def compute_2d_rope(
    periods: mx.array, height: int, width: int
) -> tuple[mx.array, mx.array]:
    """Compute exact FP32 2D axial RoPE ``(sin, cos)`` of shape ``(HW, D)``."""
    max_hw = float(max(height, width))
    coords_h = (np.arange(height, dtype=np.float32) + 0.5) / max_hw
    coords_w = (np.arange(width, dtype=np.float32) + 0.5) / max_hw
    gh, gw = np.meshgrid(coords_h, coords_w, indexing="ij")
    coords = 2.0 * np.stack([gh, gw], axis=-1).reshape(-1, 2) - 1.0
    periods_np = np.asarray(periods, dtype=np.float32)
    angles = 2.0 * math.pi * coords[:, :, None] / periods_np[None, None, :]
    angles = angles.reshape(height * width, -1)
    angles = np.tile(angles, (1, 2))
    return (
        mx.array(np.sin(angles), dtype=mx.float32),
        mx.array(np.cos(angles), dtype=mx.float32),
    )


def apply_2d_rope(
    q: mx.array,
    k: mx.array,
    rope: tuple[mx.array, mx.array],
    compute_dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    """Apply FP32 2D RoPE to patch tokens of ``(B, H, T, D)`` Q and K."""
    sin, cos = rope
    seq_len = q.shape[-2]
    prefix = seq_len - sin.shape[0]
    half = q.shape[-1] // 2

    def _rot(t: mx.array) -> mx.array:
        t_f = t.astype(mx.float32)
        t_pre = t_f[:, :, :prefix, :]
        t_p = t_f[:, :, prefix:, :]
        rot_half = mx.concatenate([-t_p[..., half:], t_p[..., :half]], axis=-1)
        t_rot = t_p * cos + rot_half * sin
        return mx.concatenate([t_pre, t_rot], axis=-2).astype(compute_dtype)

    return _rot(q), _rot(k)


class MLXLinear:
    """Linear layer using fused Metal 8-bit ``quantized_matmul`` or BF16."""

    def __init__(
        self,
        weight: mx.array,
        bias: mx.array | None,
        *,
        compute_dtype: mx.Dtype,
        quantize: bool,
    ) -> None:
        self.out_features, self.in_features = weight.shape
        self.bias = None if bias is None else bias.astype(compute_dtype)
        self.quantized = quantize and (self.in_features % _QMM_GROUP_SIZE == 0)
        if self.quantized:
            w_cast = weight.astype(compute_dtype)
            self.w_q, self.scales, self.q_biases = mx.quantize(
                w_cast, group_size=_QMM_GROUP_SIZE, bits=_QMM_BITS
            )
            self.weight = None
            mx.eval(self.w_q, self.scales, self.q_biases)
        else:
            self.weight = weight.astype(compute_dtype)
            self.w_q = self.scales = self.q_biases = None
            mx.eval(self.weight)

    def __call__(self, x: mx.array) -> mx.array:
        if self.quantized:
            out = mx.quantized_matmul(
                x,
                self.w_q,
                scales=self.scales,
                biases=self.q_biases,
                transpose=True,
                group_size=_QMM_GROUP_SIZE,
                bits=_QMM_BITS,
            )
        else:
            out = x @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out

    def forward_rows(self, x: mx.array, out_rows: int) -> mx.array:
        """Project only the first ``out_rows`` rows (e.g. Q from QKV)."""
        if self.quantized:
            out = mx.quantized_matmul(
                x,
                self.w_q[:out_rows],
                scales=self.scales[:out_rows],
                biases=self.q_biases[:out_rows],
                transpose=True,
                group_size=_QMM_GROUP_SIZE,
                bits=_QMM_BITS,
            )
        else:
            out = x @ self.weight[:out_rows].T
        if self.bias is not None:
            out = out + self.bias[:out_rows]
        return out


class MLXLayerNorm:
    """FP32 LayerNorm casting output to ``compute_dtype``."""

    def __init__(
        self, weight: mx.array, bias: mx.array, eps: float = 1e-5
    ) -> None:
        self.weight = weight.astype(mx.float32)
        self.bias = bias.astype(mx.float32)
        self.eps = eps

    def __call__(
        self, x: mx.array, out_dtype: mx.Dtype | None = None
    ) -> mx.array:
        y = mx.fast.layer_norm(
            x.astype(mx.float32), self.weight, self.bias, self.eps
        )
        return y if out_dtype is None else y.astype(out_dtype)


class MLXSelfAttentionBlock:
    """Transformer block matching LoopMap's ``SelfAttentionBlock``."""

    def __init__(
        self,
        weights: dict[str, mx.array],
        prefix: str,
        *,
        num_heads: int,
        compute_dtype: mx.Dtype,
        quantize: bool,
        use_qk_norm: bool,
    ) -> None:
        self.num_heads = num_heads
        self.compute_dtype = compute_dtype
        self.use_qk_norm = use_qk_norm

        self.norm1 = MLXLayerNorm(
            weights[f"{prefix}.norm1.weight"],
            weights[f"{prefix}.norm1.bias"],
            eps=1e-5,
        )
        qkv_bias = weights.get(f"{prefix}.attn.qkv.bias")
        qkv_mask = weights.get(f"{prefix}.attn.qkv.bias_mask")
        if qkv_bias is not None and qkv_mask is not None:
            qkv_bias = qkv_bias.astype(mx.float32) * qkv_mask.astype(mx.float32)
        self.qkv = MLXLinear(
            weights[f"{prefix}.attn.qkv.weight"],
            qkv_bias,
            compute_dtype=compute_dtype,
            quantize=quantize,
        )
        if use_qk_norm:
            self.q_norm = MLXLayerNorm(
                weights[f"{prefix}.attn.q_norm.weight"],
                weights[f"{prefix}.attn.q_norm.bias"],
                eps=1e-5,
            )
            self.k_norm = MLXLayerNorm(
                weights[f"{prefix}.attn.k_norm.weight"],
                weights[f"{prefix}.attn.k_norm.bias"],
                eps=1e-5,
            )
        else:
            self.q_norm = self.k_norm = None

        self.proj = MLXLinear(
            weights[f"{prefix}.attn.proj.weight"],
            weights.get(f"{prefix}.attn.proj.bias"),
            compute_dtype=compute_dtype,
            quantize=quantize,
        )
        self.ls1 = weights[f"{prefix}.ls1.gamma"].astype(mx.float32)
        self.norm2 = MLXLayerNorm(
            weights[f"{prefix}.norm2.weight"],
            weights[f"{prefix}.norm2.bias"],
            eps=1e-5,
        )
        self.fc1 = MLXLinear(
            weights[f"{prefix}.mlp.fc1.weight"],
            weights.get(f"{prefix}.mlp.fc1.bias"),
            compute_dtype=compute_dtype,
            quantize=quantize,
        )
        self.fc2 = MLXLinear(
            weights[f"{prefix}.mlp.fc2.weight"],
            weights.get(f"{prefix}.mlp.fc2.bias"),
            compute_dtype=compute_dtype,
            quantize=quantize,
        )
        self.ls2 = weights[f"{prefix}.ls2.gamma"].astype(mx.float32)

    def project_qkv(
        self, x_3d: mx.array, rope: tuple[mx.array, mx.array] | None = None
    ) -> tuple[mx.array, mx.array, mx.array]:
        b, n, c = x_3d.shape
        head_dim = c // self.num_heads
        h = self.norm1(x_3d, out_dtype=self.compute_dtype)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, head_dim)
        q = mx.transpose(qkv[:, :, 0], (0, 2, 1, 3))
        k = mx.transpose(qkv[:, :, 1], (0, 2, 1, 3))
        v = mx.transpose(qkv[:, :, 2], (0, 2, 1, 3))
        if self.use_qk_norm:
            assert self.q_norm is not None and self.k_norm is not None
            q = self.q_norm(q, out_dtype=self.compute_dtype)
            k = self.k_norm(k, out_dtype=self.compute_dtype)
        if rope is not None:
            q, k = apply_2d_rope(q, k, rope, self.compute_dtype)
        return q, k, v

    def project_q_only(self, x_3d: mx.array) -> mx.array:
        b, n, c = x_3d.shape
        head_dim = c // self.num_heads
        h = self.norm1(x_3d, out_dtype=self.compute_dtype)
        q = self.qkv.forward_rows(h, c).reshape(b, n, self.num_heads, head_dim)
        q = mx.transpose(q, (0, 2, 1, 3))
        if self.use_qk_norm:
            assert self.q_norm is not None
            q = self.q_norm(q, out_dtype=self.compute_dtype)
        return q

    def finish(self, x: mx.array, attended: mx.array) -> mx.array:
        """Apply proj + ls1 residual + norm2 + GELU MLP + ls2 residual."""
        proj = self.proj(attended).astype(mx.float32)
        x = x + proj * self.ls1
        h2 = self.norm2(x, out_dtype=self.compute_dtype)
        m = _gelu(self.fc1(h2).astype(mx.float32)).astype(self.compute_dtype)
        mlp = self.fc2(m).astype(mx.float32)
        return x + mlp * self.ls2

    def run_dense(
        self, x_3d: mx.array, rope: tuple[mx.array, mx.array] | None = None
    ) -> mx.array:
        b, n, c = x_3d.shape
        head_dim = c // self.num_heads
        q, k, v = self.project_qkv(x_3d, rope=rope)
        attn = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=head_dim**-0.5
        )
        attn = mx.transpose(attn, (0, 2, 1, 3)).reshape(b, n, c)
        return self.finish(x_3d, attn)


class MLXImageEncoder:
    """MLX implementation of LoopMap's DINOv3 ViT-L ``ImageEncoder``."""

    def __init__(
        self,
        weights: dict[str, mx.array],
        *,
        patch_size: int = 16,
        embed_dim: int = 1024,
        num_heads: int = 16,
        compute_dtype: mx.Dtype,
        quantize: bool,
    ) -> None:
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.compute_dtype = compute_dtype
        self.mean = mx.array(_RESNET_MEAN, dtype=mx.float32).reshape(1, 1, 1, 3)
        self.std = mx.array(_RESNET_STD, dtype=mx.float32).reshape(1, 1, 1, 3)

        p = "image_encoder.patch_embed"
        self.proj_w = mx.transpose(
            weights[f"{p}.patch_embed.proj.weight"].astype(mx.float32),
            (0, 2, 3, 1),
        )
        self.proj_b = weights[f"{p}.patch_embed.proj.bias"].astype(mx.float32)
        self.cls_token = weights[f"{p}.cls_token"].astype(mx.float32)
        self.storage_tokens = weights.get(f"{p}.storage_tokens")
        if self.storage_tokens is not None:
            self.storage_tokens = self.storage_tokens.astype(mx.float32)
            self.n_storage = int(self.storage_tokens.shape[1])
        else:
            self.n_storage = 0
        self.rope_periods = weights[f"{p}.rope_embed.periods"].astype(
            mx.float32
        )

        # Count encoder blocks dynamically from weights.
        block_indices = sorted(
            {
                int(k.split(".blocks.")[1].split(".")[0])
                for k in weights
                if k.startswith(f"{p}.blocks.")
            }
        )
        self.blocks = [
            MLXSelfAttentionBlock(
                weights,
                f"{p}.blocks.{idx}",
                num_heads=num_heads,
                compute_dtype=compute_dtype,
                quantize=quantize,
                use_qk_norm=False,
            )
            for idx in block_indices
        ]
        self.norm = MLXLayerNorm(
            weights[f"{p}.norm.weight"],
            weights[f"{p}.norm.bias"],
            eps=1e-5,
        )

    def encode_chunk(self, images_nhwc: mx.array) -> mx.array:
        """Encode ``(F_c, H, W, 3)`` RGB in [0, 1] into ``(F_c, P, C)`` FP32."""
        f_c, height, width, _ = images_nhwc.shape
        h_grid = height // self.patch_size
        w_grid = width // self.patch_size
        normed = (images_nhwc.astype(mx.float32) - self.mean) / self.std
        patches = (
            mx.conv2d(normed, self.proj_w, stride=self.patch_size, padding=0)
            + self.proj_b
        )
        patches = patches.reshape(f_c, h_grid * w_grid, self.embed_dim)
        cls = mx.broadcast_to(self.cls_token, (f_c, 1, self.embed_dim))
        if self.n_storage > 0 and self.storage_tokens is not None:
            sto = mx.broadcast_to(
                self.storage_tokens, (f_c, self.n_storage, self.embed_dim)
            )
            x = mx.concatenate([cls, sto, patches], axis=1)
        else:
            x = mx.concatenate([cls, patches], axis=1)

        rope = compute_2d_rope(self.rope_periods, h_grid, w_grid)
        for idx, blk in enumerate(self.blocks):
            x = blk.run_dense(x, rope=rope)
            if (idx + 1) % 4 == 0:
                mx.eval(x)

        patch_x = mx.contiguous(x[:, self.n_storage + 1 :])
        out = self.norm(patch_x, out_dtype=mx.float32)
        mx.eval(out)
        return out


@dataclass
class MLXAcceleratedSession:
    step: int = 0
    centroids: dict[int, mx.array] = field(default_factory=dict)

    def reset(self) -> None:
        self.step = 0
        self.centroids.clear()


class MLXAggregator:
    """MLX implementation of LoopMap's ``Aggregator`` with dense & ASAP3R."""

    def __init__(
        self,
        weights: dict[str, mx.array],
        *,
        embed_dim: int = 1024,
        depth: int = 24,
        num_heads: int = 16,
        num_register_tokens: int = 16,
        register_attention_block_indices: tuple[int, ...] = (2, 6, 9, 14, 20),
        cached_layer_indices: tuple[int, ...] = (4, 11, 17, 23),
        compute_dtype: mx.Dtype,
        quantize: bool,
    ) -> None:
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads
        self.patch_token_start = 1 + num_register_tokens
        self.cached_layer_indices = set(cached_layer_indices)
        self.inter_frame_types = ["global"] * depth
        for idx in register_attention_block_indices:
            self.inter_frame_types[idx] = "register"
        self.compute_dtype = compute_dtype
        self.rope_periods = weights["aggregator.rope_embed.periods"].astype(
            mx.float32
        )
        self.frame_blocks = [
            MLXSelfAttentionBlock(
                weights,
                f"aggregator.frame_blocks.{idx}",
                num_heads=num_heads,
                compute_dtype=compute_dtype,
                quantize=quantize,
                use_qk_norm=True,
            )
            for idx in range(depth)
        ]
        self.inter_frame_blocks = [
            MLXSelfAttentionBlock(
                weights,
                f"aggregator.inter_frame_blocks.{idx}",
                num_heads=num_heads,
                compute_dtype=compute_dtype,
                quantize=quantize,
                use_qk_norm=True,
            )
            for idx in range(depth)
        ]

    def _run_global_dense(
        self,
        block: MLXSelfAttentionBlock,
        tokens_2d: mx.array,
        chunk_tokens: int,
    ) -> mx.array:
        num_tokens, channels = tokens_2d.shape
        head_dim = channels // self.num_heads
        chunks = [
            (start, min(start + chunk_tokens, num_tokens))
            for start in range(0, num_tokens, chunk_tokens)
        ]
        if len(chunks) == 1:
            return block.run_dense(tokens_2d[None], rope=None).reshape(
                num_tokens, channels
            )

        k_parts: list[mx.array] = []
        v_parts: list[mx.array] = []
        for s, e in chunks:
            _, kc, vc = block.project_qkv(tokens_2d[None, s:e], rope=None)
            k_parts.append(kc)
            v_parts.append(vc)
        k_all = mx.concatenate(k_parts, axis=2)
        v_all = mx.concatenate(v_parts, axis=2)
        mx.eval(k_all, v_all)

        out_parts: list[mx.array] = []
        for s, e in chunks:
            qc = block.project_q_only(tokens_2d[None, s:e])
            attn = mx.fast.scaled_dot_product_attention(
                qc, k_all, v_all, scale=head_dim**-0.5
            )
            attn = mx.transpose(attn, (0, 2, 1, 3)).reshape(e - s, channels)
            out_c = block.finish(tokens_2d[s:e], attn)
            mx.eval(out_c)
            out_parts.append(out_c)
        return mx.concatenate(out_parts, axis=0)

    def _run_global_sparse(
        self,
        block: MLXSelfAttentionBlock,
        tokens_2d: mx.array,
        chunk_tokens: int,
        tokens_per_frame: int,
        layer_index: int,
        accel: AcceleratedInference,
        session: MLXAcceleratedSession,
    ) -> mx.array:
        num_tokens, channels = tokens_2d.shape
        chunks = [
            (start, min(start + chunk_tokens, num_tokens))
            for start in range(0, num_tokens, chunk_tokens)
        ]
        head_dim = channels // self.num_heads
        q_parts: list[mx.array] = []
        k_parts: list[mx.array] = []
        v_parts: list[mx.array] = []
        for s, e in chunks:
            qc, kc, vc = block.project_qkv(tokens_2d[None, s:e], rope=None)
            q_parts.append(qc.reshape(self.num_heads, e - s, head_dim))
            k_parts.append(kc.reshape(self.num_heads, e - s, head_dim))
            v_parts.append(vc.reshape(self.num_heads, e - s, head_dim))
        queries = (
            q_parts[0] if len(q_parts) == 1 else mx.concatenate(q_parts, axis=1)
        )
        keys_raw = (
            k_parts[0] if len(k_parts) == 1 else mx.concatenate(k_parts, axis=1)
        )
        values_raw = (
            v_parts[0] if len(v_parts) == 1 else mx.concatenate(v_parts, axis=1)
        )

        g_stream = mlx_gather_stream()
        order, num_candidates = order_candidate_and_special_indices(
            num_tokens, tokens_per_frame, self.patch_token_start
        )
        keys = mx.take(keys_raw, order, axis=1, stream=g_stream)
        values = mx.take(values_raw, order, axis=1, stream=g_stream)
        mx.eval(queries, keys, values)

        eff_budget = accel.budget * num_tokens / num_candidates
        init_cents = None
        km_iters = KMEANS_ITERATIONS
        if (
            accel.warm_start_kmeans
            and session.step >= 2
            and layer_index in session.centroids
        ):
            init_cents = session.centroids[layer_index]
            km_iters = 2 if session.step == 2 else 1

        plan, cents_fp32 = build_sparse_plan_mlx(
            queries,
            keys,
            values,
            eff_budget,
            num_candidates,
            accel.seed + layer_index,
            init_centroids=init_cents,
            kmeans_iters=km_iters,
            min_sampled_keys=accel.min_sampled_keys,
        )
        if accel.warm_start_kmeans:
            session.centroids[layer_index] = cents_fp32

        attended = attend_with_plan_mlx(
            queries, keys, values, plan, 0, num_candidates, num_tokens
        ).reshape(num_tokens, channels)
        mx.eval(attended)

        out_parts: list[mx.array] = []
        for s, e in chunks:
            out_c = block.finish(tokens_2d[s:e], attended[s:e])
            mx.eval(out_c)
            out_parts.append(out_c)
        return mx.concatenate(out_parts, axis=0)

    def __call__(
        self,
        tokens: mx.array,
        patch_grid_hw: tuple[int, int],
        *,
        memory_config: MemoryEfficientInference | None,
        accel_config: AcceleratedInference | None,
        retain_dense: bool,
        session: MLXAcceleratedSession,
    ) -> tuple[dict[int, mx.array], mx.array]:
        """Run all ``depth`` layers on ``(1, F, T, C)`` FP32 tokens."""
        _, num_frames, num_tokens, channels = tokens.shape
        chunk_tokens = (
            memory_config.chunk_tokens
            if memory_config is not None
            else max(8192, num_frames * num_tokens)
        )
        frames_per_chunk = max(1, chunk_tokens // num_tokens)
        frame_rope = compute_2d_rope(
            self.rope_periods, patch_grid_hw[0], patch_grid_hw[1]
        )
        cached: dict[int, mx.array] = {}
        x = tokens.reshape(num_frames, num_tokens, channels)

        for layer_idx in range(self.depth):
            # 1. Frame attention (chunked over frames).
            if frames_per_chunk >= num_frames:
                x = self.frame_blocks[layer_idx].run_dense(x, rope=frame_rope)
            else:
                f_parts = []
                for f0 in range(0, num_frames, frames_per_chunk):
                    f1 = min(f0 + frames_per_chunk, num_frames)
                    fc = self.frame_blocks[layer_idx].run_dense(
                        x[f0:f1], rope=frame_rope
                    )
                    mx.eval(fc)
                    f_parts.append(fc)
                x = mx.concatenate(f_parts, axis=0)
            mx.eval(x)

            frame_half = (
                x
                if (retain_dense and layer_idx in self.cached_layer_indices)
                else None
            )

            # 2. Inter-frame attention (global or register).
            inter_blk = self.inter_frame_blocks[layer_idx]
            if self.inter_frame_types[layer_idx] == "global":
                total_tokens = num_frames * num_tokens
                use_sparse = (
                    accel_config is not None
                    and (num_tokens - self.patch_token_start) > 0
                    and (
                        accel_config.dense_token_threshold == 0
                        or total_tokens > accel_config.dense_token_threshold
                    )
                )
                flat = x.reshape(total_tokens, channels)
                if use_sparse:
                    assert accel_config is not None
                    flat = self._run_global_sparse(
                        inter_blk,
                        flat,
                        chunk_tokens,
                        num_tokens,
                        layer_idx,
                        accel_config,
                        session,
                    )
                else:
                    flat = self._run_global_dense(inter_blk, flat, chunk_tokens)
                x = flat.reshape(num_frames, num_tokens, channels)
            else:
                s = self.patch_token_start
                special = x[:, :s].reshape(1, num_frames * s, channels)
                special = inter_blk.run_dense(special, rope=None).reshape(
                    num_frames, s, channels
                )
                x = mx.concatenate([special, x[:, s:]], axis=1)
            mx.eval(x)

            if frame_half is not None:
                cached[layer_idx] = mx.concatenate([frame_half, x], axis=-1)[
                    None
                ]

        return cached, x[None]
