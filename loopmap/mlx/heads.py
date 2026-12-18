# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""MLX CameraHead and DenseHead (IEEE FP32, matching PyTorch numerics)."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

_INV_SQRT2 = 0.7071067811865476


def _gelu(x: mx.array) -> mx.array:
    return 0.5 * x * (1.0 + mx.erf(x * _INV_SQRT2))


def _make_sincos_pos_embed_np(
    embed_dim: int, pos: np.ndarray, omega_0: float = 100.0
) -> np.ndarray:
    omega = np.arange(embed_dim // 2, dtype=np.float64) / (embed_dim / 2.0)
    omega = 1.0 / (omega_0**omega)
    out = np.outer(pos.reshape(-1).astype(np.float64), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1).astype(np.float32)


def _create_uv_pos_embed(
    width: int,
    height: int,
    channels: int,
    aspect_ratio: float,
    ratio: float = 0.1,
) -> mx.array:
    diag = math.sqrt(aspect_ratio**2 + 1.0)
    span_x = aspect_ratio / diag
    span_y = 1.0 / diag
    lx = -span_x * (width - 1) / width
    rx = span_x * (width - 1) / width
    ty = -span_y * (height - 1) / height
    by = span_y * (height - 1) / height
    xs = np.linspace(lx, rx, width, dtype=np.float32)
    ys = np.linspace(ty, by, height, dtype=np.float32)
    uu, vv = np.meshgrid(xs, ys, indexing="xy")  # (H, W)
    emb_x = _make_sincos_pos_embed_np(channels // 2, uu)
    emb_y = _make_sincos_pos_embed_np(channels // 2, vv)
    emb = np.concatenate([emb_x, emb_y], axis=-1).reshape(
        1, height, width, channels
    )
    return mx.array(emb * ratio, dtype=mx.float32)


def _bilinear_weights_1d(in_size: int, out_size: int) -> mx.array:
    """Build ``(out_size, in_size)`` align_corners=True linear weights."""
    w = np.zeros((out_size, in_size), dtype=np.float32)
    if out_size == 1 or in_size == 1:
        w[:, 0] = 1.0
        return mx.array(w, dtype=mx.float32)
    coords = np.linspace(0.0, float(in_size - 1), out_size, dtype=np.float64)
    idx0 = np.floor(coords).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, in_size - 1)
    alpha = (coords - idx0).astype(np.float32)
    rows = np.arange(out_size)
    w[rows, idx0] += 1.0 - alpha
    w[rows, idx1] += alpha
    return mx.array(w, dtype=mx.float32)


def bilinear_interpolate_align_corners(
    x: mx.array, out_h: int, out_w: int
) -> mx.array:
    """Exact ``F.interpolate(..., mode='bilinear', align_corners=True)``."""
    b, in_h, in_w, c = x.shape
    if in_h == out_h and in_w == out_w:
        return x

    out = x
    if in_h != out_h:
        w_h = _bilinear_weights_1d(in_h, out_h)  # (out_h, in_h)
        # (B, in_h, in_w * C) -> (B, out_h, in_w * C)
        out = (w_h @ out.reshape(b, in_h, in_w * c)).reshape(b, out_h, in_w, c)
    if in_w != out_w:
        w_w = _bilinear_weights_1d(in_w, out_w)  # (out_w, in_w)
        # (B * out_h, in_w, C) -> (B * out_h, out_w, C)
        out = (w_w @ out.reshape(b * out_h, in_w, c)).reshape(
            b, out_h, out_w, c
        )
    return out


class _FP32Linear:
    def __init__(self, weight: mx.array, bias: mx.array | None = None) -> None:
        self.weight = weight.astype(mx.float32)
        self.bias = None if bias is None else bias.astype(mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        out = x @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out


class _FP32LayerNorm:
    def __init__(
        self, weight: mx.array, bias: mx.array, eps: float = 1e-5
    ) -> None:
        self.weight = weight.astype(mx.float32)
        self.bias = bias.astype(mx.float32)
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.layer_norm(x, self.weight, self.bias, self.eps)


class _FP32AttentionBlock:
    """FP32 SelfAttentionBlock used inside CameraHead trunk."""

    def __init__(
        self, weights: dict[str, mx.array], prefix: str, num_heads: int = 16
    ) -> None:
        self.num_heads = num_heads
        self.norm1 = _FP32LayerNorm(
            weights[f"{prefix}.norm1.weight"],
            weights[f"{prefix}.norm1.bias"],
            eps=1e-5,
        )
        qkv_bias = weights.get(f"{prefix}.attn.qkv.bias")
        qkv_mask = weights.get(f"{prefix}.attn.qkv.bias_mask")
        if qkv_bias is not None and qkv_mask is not None:
            qkv_bias = qkv_bias.astype(mx.float32) * qkv_mask.astype(mx.float32)
        self.qkv = _FP32Linear(weights[f"{prefix}.attn.qkv.weight"], qkv_bias)
        self.proj = _FP32Linear(
            weights[f"{prefix}.attn.proj.weight"],
            weights.get(f"{prefix}.attn.proj.bias"),
        )
        self.ls1 = weights[f"{prefix}.ls1.gamma"].astype(mx.float32)
        self.norm2 = _FP32LayerNorm(
            weights[f"{prefix}.norm2.weight"],
            weights[f"{prefix}.norm2.bias"],
            eps=1e-5,
        )
        self.fc1 = _FP32Linear(
            weights[f"{prefix}.mlp.fc1.weight"],
            weights.get(f"{prefix}.mlp.fc1.bias"),
        )
        self.fc2 = _FP32Linear(
            weights[f"{prefix}.mlp.fc2.weight"],
            weights.get(f"{prefix}.mlp.fc2.bias"),
        )
        self.ls2 = weights[f"{prefix}.ls2.gamma"].astype(mx.float32)

    def __call__(self, x: mx.array) -> mx.array:
        b, n, c = x.shape
        head_dim = c // self.num_heads
        h = self.norm1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, head_dim)
        q = mx.transpose(qkv[:, :, 0], (0, 2, 1, 3))
        k = mx.transpose(qkv[:, :, 1], (0, 2, 1, 3))
        v = mx.transpose(qkv[:, :, 2], (0, 2, 1, 3))
        attn = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=head_dim**-0.5
        )
        attn = mx.transpose(attn, (0, 2, 1, 3)).reshape(b, n, c)
        x = x + self.proj(attn) * self.ls1
        m = _gelu(self.fc1(self.norm2(x)))
        return x + self.fc2(m) * self.ls2


class MLXCameraHead:
    """FP32 MLX implementation of ``loopmap.models.heads.CameraHead``."""

    def __init__(
        self, weights: dict[str, mx.array], num_heads: int = 16
    ) -> None:
        self.token_norm = _FP32LayerNorm(
            weights["camera_head.token_norm.weight"],
            weights["camera_head.token_norm.bias"],
            eps=1e-5,
        )
        self.trunk = [
            _FP32AttentionBlock(
                weights, f"camera_head.trunk.{idx}", num_heads=num_heads
            )
            for idx in range(4)
        ]
        self.trunk_norm = _FP32LayerNorm(
            weights["camera_head.trunk_norm.weight"],
            weights["camera_head.trunk_norm.bias"],
            eps=1e-5,
        )
        self.branch_fc1 = _FP32Linear(
            weights["camera_head.camera_branch.0.weight"],
            weights["camera_head.camera_branch.0.bias"],
        )
        self.branch_fc2 = _FP32Linear(
            weights["camera_head.camera_branch.2.weight"],
            weights["camera_head.camera_branch.2.bias"],
        )

    def __call__(
        self, final_tokens: mx.array, patch_token_start: int
    ) -> mx.array:
        # final_tokens: (B, F, T', 2C) in FP32
        special = mx.contiguous(
            final_tokens[:, :, :patch_token_start].astype(mx.float32)
        )
        b, f, s, c = special.shape
        h = self.token_norm(special).reshape(b, f * s, c)
        for block in self.trunk:
            h = block(h)
        cam = self.trunk_norm(h.reshape(b, f, s, c)[:, :, 0])
        raw = self.branch_fc2(_gelu(self.branch_fc1(cam)))
        trans = raw[..., :3]
        quat = raw[..., 3:7]
        fov = mx.maximum(raw[..., 7:], 0.0) + 0.01
        return mx.concatenate([trans, quat, fov], axis=-1)


class _FP32Conv2d:
    """NHWC Conv2d storing transposed PyTorch ``(O, I, kH, kW)`` weights."""

    def __init__(
        self,
        weight_oihw: mx.array,
        bias: mx.array | None = None,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        self.weight = mx.transpose(weight_oihw.astype(mx.float32), (0, 2, 3, 1))
        self.bias = None if bias is None else bias.astype(mx.float32)
        self.stride = stride
        self.padding = padding

    def __call__(self, x: mx.array) -> mx.array:
        y = mx.conv2d(x, self.weight, stride=self.stride, padding=self.padding)
        if self.bias is not None:
            y = y + self.bias
        return y


class _FP32ConvTranspose2d:
    """NHWC ConvTranspose2d storing PyTorch ``(I, O, kH, kW)`` weights."""

    def __init__(
        self,
        weight_iohw: mx.array,
        bias: mx.array | None = None,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        self.weight = mx.transpose(weight_iohw.astype(mx.float32), (1, 2, 3, 0))
        self.bias = None if bias is None else bias.astype(mx.float32)
        self.stride = stride
        self.padding = padding

    def __call__(self, x: mx.array) -> mx.array:
        y = mx.conv_transpose2d(
            x, self.weight, stride=self.stride, padding=self.padding
        )
        if self.bias is not None:
            y = y + self.bias
        return y


class _ResidualConvUnit:
    def __init__(self, weights: dict[str, mx.array], prefix: str) -> None:
        self.conv1 = _FP32Conv2d(
            weights[f"{prefix}.conv1.weight"],
            weights[f"{prefix}.conv1.bias"],
            stride=1,
            padding=1,
        )
        self.conv2 = _FP32Conv2d(
            weights[f"{prefix}.conv2.weight"],
            weights[f"{prefix}.conv2.bias"],
            stride=1,
            padding=1,
        )

    def __call__(self, x: mx.array) -> mx.array:
        out = self.conv1(mx.maximum(x, 0.0))
        out = self.conv2(mx.maximum(out, 0.0))
        return out + x


class _FeatureFusionBlock:
    def __init__(
        self,
        weights: dict[str, mx.array],
        prefix: str,
        *,
        has_residual: bool = True,
    ) -> None:
        self.has_residual = has_residual
        self.out_conv = _FP32Conv2d(
            weights[f"{prefix}.out_conv.weight"],
            weights[f"{prefix}.out_conv.bias"],
            stride=1,
            padding=0,
        )
        if has_residual:
            self.res1 = _ResidualConvUnit(weights, f"{prefix}.resConfUnit1")
        self.res2 = _ResidualConvUnit(weights, f"{prefix}.resConfUnit2")

    def __call__(
        self,
        x: mx.array,
        residual: mx.array | None = None,
        size: tuple[int, int] | None = None,
    ) -> mx.array:
        out = x + self.res1(residual) if self.has_residual else x
        out = self.res2(out)
        if size is not None:
            out = bilinear_interpolate_align_corners(out, size[0], size[1])
        return self.out_conv(out)


class MLXDenseHead:
    """FP32 MLX implementation of ``loopmap.models.heads.DenseHead``."""

    def __init__(
        self,
        weights: dict[str, mx.array],
        *,
        patch_size: int = 16,
        intermediate_layer_idx: tuple[int, ...] = (4, 11, 17, 23),
    ) -> None:
        self.patch_size = patch_size
        self.intermediate_layer_idx = tuple(intermediate_layer_idx)
        self.final_shuffle_factor = patch_size // 4

        self.norm = _FP32LayerNorm(
            weights["dense_head.norm.weight"],
            weights["dense_head.norm.bias"],
            eps=1e-5,
        )
        self.projects = [
            _FP32Conv2d(
                weights[f"dense_head.projects.{i}.weight"],
                weights[f"dense_head.projects.{i}.bias"],
                stride=1,
                padding=0,
            )
            for i in range(4)
        ]
        self.resize_0 = _FP32ConvTranspose2d(
            weights["dense_head.resize_layers.0.weight"],
            weights["dense_head.resize_layers.0.bias"],
            stride=4,
            padding=0,
        )
        self.resize_1 = _FP32ConvTranspose2d(
            weights["dense_head.resize_layers.1.weight"],
            weights["dense_head.resize_layers.1.bias"],
            stride=2,
            padding=0,
        )
        self.resize_3 = _FP32Conv2d(
            weights["dense_head.resize_layers.3.weight"],
            weights["dense_head.resize_layers.3.bias"],
            stride=2,
            padding=1,
        )
        self.layer_rn = [
            _FP32Conv2d(
                weights[f"dense_head.scratch.layer{i}_rn.weight"],
                None,
                stride=1,
                padding=1,
            )
            for i in (1, 2, 3, 4)
        ]
        self.refinenet1 = _FeatureFusionBlock(
            weights, "dense_head.scratch.refinenet1", has_residual=True
        )
        self.refinenet2 = _FeatureFusionBlock(
            weights, "dense_head.scratch.refinenet2", has_residual=True
        )
        self.refinenet3 = _FeatureFusionBlock(
            weights, "dense_head.scratch.refinenet3", has_residual=True
        )
        self.refinenet4 = _FeatureFusionBlock(
            weights, "dense_head.scratch.refinenet4", has_residual=False
        )
        self.proj = _FP32Conv2d(
            weights["dense_head.proj.weight"],
            weights["dense_head.proj.bias"],
            stride=1,
            padding=0,
        )

    def _decode_chunk(
        self,
        cached_layers: dict[int, mx.array],
        start: int,
        stop: int,
        height: int,
        width: int,
        patch_token_start: int,
        pos_cache: dict[tuple[int, int, int], mx.array],
    ) -> mx.array:
        patch_h = height // self.patch_size
        patch_w = width // self.patch_size
        aspect = width / height
        n_frames = stop - start

        def add_pos(feat: mx.array) -> mx.array:
            _, fh, fw, fc = feat.shape
            key = (fh, fw, fc)
            pe = pos_cache.get(key)
            if pe is None:
                pe = _create_uv_pos_embed(fw, fh, fc, aspect)
                pos_cache[key] = pe
            return feat + pe

        multi_scale: list[mx.array] = []
        for idx, layer_idx in enumerate(self.intermediate_layer_idx):
            raw = cached_layers[layer_idx]
            x = raw.reshape(raw.shape[1], raw.shape[2], raw.shape[3])[
                start:stop, patch_token_start:
            ]
            x = mx.contiguous(x.astype(mx.float32))
            x = self.norm(x)
            x = x.reshape(n_frames, patch_h, patch_w, -1)
            x = self.projects[idx](x)
            x = add_pos(x)
            if idx == 0:
                x = self.resize_0(x)
            elif idx == 1:
                x = self.resize_1(x)
            elif idx == 3:
                x = self.resize_3(x)
            multi_scale.append(x)

        rn = [self.layer_rn[i](multi_scale[i]) for i in range(4)]
        out = self.refinenet4(rn[3], size=(rn[2].shape[1], rn[2].shape[2]))
        out = self.refinenet3(out, rn[2], size=(rn[1].shape[1], rn[1].shape[2]))
        out = self.refinenet2(out, rn[1], size=(rn[0].shape[1], rn[0].shape[2]))
        out = self.refinenet1(out, rn[0], size=(rn[0].shape[1], rn[0].shape[2]))
        out = add_pos(out)

        logits = self.proj(out)  # (F_c, H/r, W/r, r*r)
        r = self.final_shuffle_factor
        fh, fw = logits.shape[1], logits.shape[2]
        # PixelShuffle on NHWC: (F, fh, fw, r, r) -> (F, fh*r, fw*r)
        logits = logits.reshape(n_frames, fh, fw, r, r)
        logits = mx.transpose(logits, (0, 1, 3, 2, 4)).reshape(
            n_frames, fh * r, fw * r
        )
        return mx.exp(logits)

    def __call__(
        self,
        cached_layers: dict[int, mx.array],
        num_frames: int,
        height: int,
        width: int,
        patch_token_start: int,
        frames_chunk_size: int = 8,
    ) -> mx.array:
        pos_cache: dict[tuple[int, int, int], mx.array] = {}
        chunks: list[mx.array] = []
        for start in range(0, num_frames, frames_chunk_size):
            stop = min(start + frames_chunk_size, num_frames)
            chunk_depth = self._decode_chunk(
                cached_layers,
                start,
                stop,
                height,
                width,
                patch_token_start,
                pos_cache,
            )
            mx.eval(chunk_depth)
            chunks.append(chunk_depth)
        return mx.concatenate(chunks, axis=0)[None]  # (1, F, H, W)
