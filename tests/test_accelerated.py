# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Summary of tests in this file:

- test_unified_schedule_presets_and_validation: ``AcceleratedInference`` and
  ``MemoryEfficientInference`` presets, mappings, and error checks follow the
  same contract; ``auto`` falls back cleanly on CPU and pairs ``low_vram`` with
  smaller memory chunks and offload thresholds, while ``on`` chunks without
  host offload.
- test_loop_mapper_per_call_overrides_and_continue_loop: per-call
  ``accelerate`` and ``memory_efficient`` overrides execute cleanly, restore
  baseline settings afterwards, support ``continue_loop`` on states created with
  overrides, and reject explicit mismatched overrides on resume.
- test_cli_schedule_flags_validation: CLI entry points accept the unified
  ``--accelerate`` and ``--memory-efficient`` presets and reject invalid or
  incompatible ``--accelerate`` + ``--num-gpus > 1`` flags before touching
  checkpoints.
- test_cuda_stopping_signal_excludes_registers_and_matches_reference: the
  streaming Triton stopping-signal kernel excludes register tokens (matching
  ``latent_token_rmse_terms(..., accelerated=False)``) and handles unindexed
  ``torch.device("cuda")``.
- test_cuda_bf16_weight_cache_reload_and_cpu_move: reloading ``state_dict``
  invalidates cached BF16 linear weights immediately, and moving the model to
  CPU frees GPU-cached BF16 buffers without leaks.
- test_cuda_accelerated_balanced_sampled_resume_offload_and_batched: on CUDA,
  ``accelerate="balanced"`` matches ``accelerate="off"`` within BF16 precision,
  direct ``wrapped_model(batched_b2)`` succeeds after ``LoopMapper`` wrapping,
  ``memory_efficient="off"`` and ``"offload"`` both work as documented, and
  ``return_state=True`` / ``continue_loop`` is bitwise-identical to an
  uninterrupted loop in the sampled-attention regime.
- test_cuda_accelerated_sparse_and_low_vram_presets: ``sparse`` and
  ``low_vram`` presets run end-to-end on CUDA across multiple passes with
  warm-started k-means and produce close poses and depths to dense LoopMap.
- test_cuda_int64_head_offset_and_large_cluster_grid: ``normalize_heads``
  addresses head 15 without signed 32-bit overflow above ``2,236,963`` tokens,
  and ``_assign_to_centroids`` launches cleanly above ``8,388,608`` queries
  (more than 65,535 query blocks).
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from loopmap import (
    AcceleratedInference,
    AdaptiveStoppingConfig,
    LoopMap,
    LoopMapper,
    MemoryEfficientInference,
)
from loopmap.cli import benchmark_memory, demo, infer
from loopmap.models.accelerated import resolve_accelerated
from loopmap.models.adaptive_stopping import latent_token_rmse_terms
from loopmap.models.memory_efficient_inference import (
    DEFAULT_OFFLOAD_ABOVE_PATCHES,
    LOW_VRAM_CHUNK_TOKENS,
    LOW_VRAM_OFFLOAD_ABOVE_PATCHES,
    resolve_memory_efficient,
)
from tests.conftest import make_tiny_model


def _make_cuda_test_model(
    *, seed: int = 0, embed_dim: int = 128, num_heads: int = 2
) -> LoopMap:
    """Small power-of-two LoopMap with head_dim=64 suitable for Triton tests."""
    torch.manual_seed(seed)
    model = LoopMap(
        patch_size=16,
        embed_dim=embed_dim,
        depth=4,
        num_heads=num_heads,
        register_attention_block_indices=[1],
        cached_layer_indices=(0, 1, 2, 3),
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".gamma"):
                param.fill_(0.1)
            elif name.startswith("token_fusion."):
                param.add_(0.05 * torch.randn_like(param))
        cam_out = [
            mod
            for mod in model.camera_head.modules()
            if isinstance(mod, nn.Linear)
        ][-1]
        cam_out.bias[3] += 1.0
        cam_out.bias[7:9] += 1.0
    return model.eval()


def test_unified_schedule_presets_and_validation() -> None:
    tiny = make_tiny_model()
    cpu = torch.device("cpu")

    assert resolve_accelerated("auto", model=tiny, device=cpu) is None
    assert resolve_memory_efficient("auto", device=cpu) is None
    assert AcceleratedInference.from_preset("off") is None
    assert MemoryEfficientInference.from_preset("off") is None

    on_mem = MemoryEfficientInference.from_preset("on")
    assert on_mem == MemoryEfficientInference(
        chunk_tokens=65_536, host_offload_above_patches=None
    )

    balanced = AcceleratedInference.from_preset("balanced")
    assert balanced is not None
    assert balanced.dense_token_threshold == 53_248
    assert balanced.min_sampled_keys == 2_560
    auto_bal_mem = resolve_memory_efficient(
        "auto", device=torch.device("cuda"), accelerated=balanced
    )
    assert auto_bal_mem == MemoryEfficientInference(
        chunk_tokens=65_536,
        host_offload_above_patches=DEFAULT_OFFLOAD_ABOVE_PATCHES,
    )

    sparse = AcceleratedInference.from_preset("sparse")
    assert sparse is not None and sparse.dense_token_threshold == 0

    low_vram = AcceleratedInference.from_preset("low_vram")
    assert low_vram is not None and not low_vram.precache_bf16_weights
    paired_mem = resolve_memory_efficient(
        "auto", device=torch.device("cuda"), accelerated=low_vram
    )
    assert paired_mem == MemoryEfficientInference(
        chunk_tokens=LOW_VRAM_CHUNK_TOKENS,
        host_offload_above_patches=LOW_VRAM_OFFLOAD_ABOVE_PATCHES,
    )

    custom = AcceleratedInference.from_mapping(
        {"preset": "sparse", "budget": 0.05, "min_sampled_keys": 64}
    )
    assert custom.budget == pytest.approx(0.05)
    assert custom.min_sampled_keys == 64

    for bad_acc in (
        {"budget": 0.0},
        {"budget": 1.5},
        {"dense_token_threshold": -1},
        {"min_sampled_keys": 1},
        {"nope": 1},
    ):
        with pytest.raises(ValueError):
            AcceleratedInference.from_mapping(bad_acc)

    with pytest.raises(RuntimeError, match="CUDA"):
        LoopMapper(tiny, device="cpu", accelerate="balanced")

    with pytest.raises(ValueError, match="single GPU"):
        resolve_accelerated(
            "balanced", model=tiny, device=cpu, sequence_parallel=True
        )


def test_loop_mapper_per_call_overrides_and_continue_loop() -> None:
    mapper = LoopMapper(
        make_tiny_model(),
        device="cpu",
        accelerate="off",
        memory_efficient="off",
    )
    assert mapper.accelerated_inference is None
    assert mapper.memory_efficient_inference is None

    images = torch.rand(2, 3, 32, 48)
    plain = mapper.loop(images, max_steps=3, adaptive_stopping=False)
    chunked = mapper.loop(
        images,
        max_steps=3,
        adaptive_stopping=False,
        memory_efficient="on",
    )
    assert mapper.memory_efficient_inference is None
    torch.testing.assert_close(
        chunked.primary.depth, plain.primary.depth, atol=1e-5, rtol=1e-5
    )

    # States created with a per-call override seamlessly resume via
    # continue_loop without needing to re-pass the override.
    kept = mapper.loop(
        images,
        max_steps=1,
        adaptive_stopping=False,
        memory_efficient="on",
        return_state=True,
    )
    assert kept.state is not None
    resumed = mapper.continue_loop(kept.state, additional_steps=2)
    torch.testing.assert_close(
        resumed.latest.depth, chunked.primary.depth, atol=1e-5, rtol=1e-5
    )

    # Explicitly passing a conflicting schedule on resume is still rejected.
    with pytest.raises(ValueError, match="inference settings"):
        mapper.loop(
            resume=kept.state,
            max_steps=4,
            memory_efficient="off",
        )


def test_cli_schedule_flags_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    from PIL import Image

    Image.new("RGB", (32, 32)).save(imgs / "00.png")

    for cmd, out_arg in (
        (infer, tmp_path / "out.npz"),
        (demo, tmp_path / "out_dir"),
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                cmd.__name__,
                "--checkpoint",
                str(tmp_path / "unused.safetensors"),
                "--images",
                str(imgs),
                "--output",
                str(out_arg),
                "--accelerate",
                "invalid_preset",
            ],
        )
        with pytest.raises(SystemExit, match="2"):
            cmd.main()
        assert "invalid choice" in capsys.readouterr().err

    # --num-gpus > 1 + explicit --accelerate balanced fails cleanly before load.
    monkeypatch.setattr(infer, "validate_device", lambda _d: None)
    monkeypatch.setattr(infer, "validate_num_gpus", lambda _n, _d: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loopmap-infer",
            "--checkpoint",
            str(tmp_path / "unused.safetensors"),
            "--images",
            str(imgs),
            "--output",
            str(tmp_path / "sp_bad.npz"),
            "--device",
            "cuda",
            "--num-gpus",
            "2",
            "--accelerate",
            "balanced",
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        infer.main()
    assert "--accelerate runs on a single GPU" in capsys.readouterr().err

    monkeypatch.setattr(
        benchmark_memory.torch.cuda,
        "init",
        lambda: pytest.fail("touched CUDA before validating schedule flags"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loopmap-benchmark-memory",
            "--checkpoint",
            str(tmp_path / "missing.safetensors"),
            "--frames",
            "2",
            "--accelerate",
            "bad",
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        benchmark_memory.main()
    assert "invalid choice" in capsys.readouterr().err


@pytest.mark.cuda
def test_cuda_stopping_signal_excludes_registers_and_matches_reference() -> (
    None
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    prev = torch.randn(2, 4, 29, 128, device="cuda", dtype=torch.float32)
    curr = prev.clone()
    # Perturb ONLY register tokens [1..16]; camera token 0 is unchanged!
    curr[:, :, 1:17] += 3.5

    cam_ref, patch_ref = latent_token_rmse_terms(
        prev, curr, 17, compute_device=torch.device("cuda"), accelerated=False
    )
    cam_fast, patch_fast = latent_token_rmse_terms(
        prev, curr, 17, compute_device=torch.device("cuda"), accelerated=True
    )
    assert torch.all(cam_ref == 0.0)
    torch.testing.assert_close(cam_fast, cam_ref, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(patch_fast, patch_ref, atol=1e-6, rtol=1e-6)

    # Now perturb all tokens and verify general parity.
    curr2 = prev + 0.25 * torch.randn_like(prev)
    cam_ref2, patch_ref2 = latent_token_rmse_terms(
        prev, curr2, 17, compute_device=torch.device("cuda"), accelerated=False
    )
    cam_fast2, patch_fast2 = latent_token_rmse_terms(
        prev, curr2, 17, compute_device=torch.device("cuda"), accelerated=True
    )
    torch.testing.assert_close(cam_fast2, cam_ref2, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(patch_fast2, patch_ref2, atol=1e-6, rtol=1e-6)


@pytest.mark.cuda
def test_cuda_bf16_weight_cache_reload_and_cpu_move() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    model_a = _make_cuda_test_model(seed=31)
    model_b = _make_cuda_test_model(seed=32)
    images = torch.rand(2, 3, 64, 96, device="cuda")

    mapper_a = LoopMapper(model_a, device="cuda", accelerate="balanced")
    out_a = mapper_a.loop(images, max_steps=2, adaptive_stopping=False).primary
    assert out_a is not None

    # Load model_b's state_dict into model_a: cached BF16 weights must refresh.
    model_a.load_state_dict(model_b.state_dict())
    out_reloaded = mapper_a.loop(
        images, max_steps=2, adaptive_stopping=False
    ).primary

    fresh_b = LoopMapper(model_b, device="cuda", accelerate="balanced")
    out_b = fresh_b.loop(images, max_steps=2, adaptive_stopping=False).primary
    assert out_reloaded is not None and out_b is not None
    torch.testing.assert_close(
        out_reloaded.depth, out_b.depth, atol=1e-5, rtol=1e-5
    )

    # Moving model_a to CPU moves non-persistent buffers off CUDA without leaks.
    del out_a, out_reloaded, out_b, fresh_b, model_b, images
    model_a.to("cpu")
    gc.collect()
    for sub in model_a.modules():
        for buf in sub.buffers(recurse=False):
            assert buf.device.type == "cpu"


@pytest.mark.cuda
def test_cuda_accelerated_balanced_sampled_resume_offload_and_batched() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    wrapped_model = _make_cuda_test_model(seed=7)
    accel_mapper = LoopMapper(
        wrapped_model,
        device="cuda",
        accelerate="balanced",
        memory_efficient="auto",
    )
    assert accel_mapper.accelerated_inference is not None
    assert accel_mapper.memory_efficient_inference is not None

    dense_mapper = LoopMapper(
        _make_cuda_test_model(seed=7),
        device="cuda",
        accelerate="off",
        memory_efficient="on",
    )

    gen = torch.Generator(device="cuda").manual_seed(19)
    images = torch.rand(4, 3, 64, 96, generator=gen, device="cuda")
    stop_cfg = AdaptiveStoppingConfig(cutoff=0.0, max_steps=3)

    dense_res = dense_mapper.loop(
        images, adaptive_stopping=stop_cfg, decode_steps=[1, 3]
    )
    accel_res = accel_mapper.loop(
        images, adaptive_stopping=stop_cfg, decode_steps=[1, 3]
    )
    torch.testing.assert_close(
        accel_res.primary.camera_to_world,
        dense_res.primary.camera_to_world,
        atol=2e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        accel_res.primary.depth,
        dense_res.primary.depth,
        atol=2e-2,
        rtol=2e-2,
    )
    assert accel_res.signals == pytest.approx(
        dense_res.signals, abs=2e-2, rel=2e-2
    )

    # memory_efficient="off" (unchunked) and "offload" (host RAM) both work.
    unchunked_state = accel_mapper.loop(
        images,
        max_steps=1,
        adaptive_stopping=False,
        memory_efficient="off",
        return_state=True,
    ).state
    assert unchunked_state is not None
    assert unchunked_state.replay_inputs.original_tokens.device.type == "cuda"

    offload_state = accel_mapper.loop(
        images,
        max_steps=1,
        adaptive_stopping=False,
        memory_efficient="offload",
        return_state=True,
    ).state
    assert offload_state is not None
    assert offload_state.replay_inputs.original_tokens.device.type == "cpu"
    offload_cont = accel_mapper.continue_loop(offload_state, additional_steps=2)
    torch.testing.assert_close(
        offload_cont.latest.depth,
        accel_res.reconstructions[3].depth,
        atol=1e-4,
        rtol=1e-4,
    )

    # Real sampled-attention resume test (dense_token_threshold=0).
    sampled_cfg = AcceleratedInference(
        preset="sparse",
        budget=0.5,
        dense_token_threshold=0,
        min_sampled_keys=64,
        warm_start_kmeans=True,
    )
    full_sampled = accel_mapper.loop(
        images,
        max_steps=3,
        adaptive_stopping=False,
        accelerate=sampled_cfg,
    )
    part_sampled = accel_mapper.loop(
        images,
        max_steps=1,
        adaptive_stopping=False,
        accelerate=sampled_cfg,
        return_state=True,
    )
    assert part_sampled.state is not None
    cont_sampled = accel_mapper.continue_loop(
        part_sampled.state, additional_steps=2
    )
    assert torch.equal(cont_sampled.latest.depth, full_sampled.primary.depth)

    # Batched B=2 direct LoopMap.forward on the wrapped model succeeds cleanly.
    with torch.inference_mode():
        batched_out = wrapped_model(
            torch.stack([images, images.flip(0)], dim=0),
            AdaptiveStoppingConfig(cutoff=0.0, max_steps=2),
        )
    assert batched_out.depth.shape == (2, 4, 64, 96)


@pytest.mark.cuda
def test_cuda_accelerated_sparse_and_low_vram_presets() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    gen = torch.Generator(device="cuda").manual_seed(23)
    images = torch.rand(12, 3, 64, 96, generator=gen, device="cuda")

    dense_mapper = LoopMapper(
        _make_cuda_test_model(seed=11),
        device="cuda",
        accelerate="off",
        memory_efficient="on",
    )
    dense_out = dense_mapper.loop(
        images, max_steps=3, adaptive_stopping=False
    ).primary
    assert dense_out is not None

    sparse_mapper = LoopMapper(
        _make_cuda_test_model(seed=11),
        device="cuda",
        accelerate=AcceleratedInference(
            preset="sparse",
            budget=0.5,
            dense_token_threshold=0,
            min_sampled_keys=64,
            warm_start_kmeans=True,
        ),
    )
    sparse_out = sparse_mapper.loop(
        images, max_steps=3, adaptive_stopping=False
    ).primary
    assert sparse_out is not None
    torch.testing.assert_close(
        sparse_out.depth, dense_out.depth, atol=5e-2, rtol=5e-2
    )

    low_vram_mapper = LoopMapper(
        _make_cuda_test_model(seed=11),
        device="cuda",
        accelerate="low_vram",
    )
    assert low_vram_mapper.memory_efficient_inference is not None
    assert (
        low_vram_mapper.memory_efficient_inference.chunk_tokens
        == LOW_VRAM_CHUNK_TOKENS
    )
    low_out = low_vram_mapper.loop(
        images, max_steps=2, adaptive_stopping=False
    ).primary
    assert low_out is not None and torch.isfinite(low_out.depth).all()


@pytest.mark.cuda
def test_cuda_int64_head_offset_and_large_cluster_grid() -> None:
    """Verify int64 head offsets (>2.24M tokens) and >65,535 cluster blocks."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 16 * (1024**3):
        pytest.skip("requires >= 16 GiB free VRAM for large-token kernel tests")

    from loopmap.models.accelerated.fused_ops import normalize_heads
    from loopmap.models.accelerated.sparse_ops import _assign_to_centroids
    from loopmap.models.layers.attention import SelfAttention

    num_heads, head_dim = 16, 64
    num_tokens = 2_250_000
    chunk_rows = 256
    first_row = num_tokens - chunk_rows

    attn = (
        SelfAttention(
            dim=num_heads * head_dim, num_heads=num_heads, use_qk_norm=True
        )
        .cuda()
        .eval()
    )
    q_tail = torch.full(
        (num_heads, num_tokens, head_dim),
        float("nan"),
        device="cuda",
        dtype=torch.bfloat16,
    )
    proj = torch.ones(
        (chunk_rows, 3 * num_heads * head_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    normalize_heads(
        proj,
        attn,
        (q_tail,),
        (0, num_tokens * head_dim, head_dim),
        first_row=first_row,
    )
    assert torch.isfinite(q_tail[15, first_row:]).all()
    del q_tail, proj

    # > 8,388,480 queries -> cdiv(8_390_000, 128) = 65,547 blocks (> 65,535),
    # exercising grid axis 0 without hitting CUDA's gridDim.y <= 65,535 limit.
    large_n = 8_390_000
    q_stride0_zero = torch.ones(
        (1, 1, 16), device="cuda", dtype=torch.bfloat16
    ).expand(1, large_n, 16)
    cents = torch.ones((1, 4, 16), device="cuda", dtype=torch.float32)
    assign, _, _, _ = _assign_to_centroids(
        q_stride0_zero,
        cents,
        has_sums=False,
        need_assignment=True,
        need_best=False,
    )
    assert assign is not None and int(assign[0, -1]) == 0
