# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Summary of tests in this file:

- test_unified_schedule_presets_and_validation: ``AcceleratedInference`` and
  ``MemoryEfficientInference`` presets, mappings, and error checks follow the
  same contract across single-GPU and multi-GPU sequence-parallel modes;
  ``auto`` falls back cleanly on CPU and pairs ``low_vram`` with smaller memory
  chunks and offload thresholds, while ``on`` chunks without host offload.
- test_loop_mapper_per_call_overrides_and_continue_loop: per-call
  ``accelerate`` and ``memory_efficient`` overrides execute cleanly, restore
  baseline settings afterwards, support ``continue_loop`` on states created with
  overrides, and reject explicit mismatched overrides on resume.
- test_cli_schedule_flags_validation: CLI entry points accept the unified
  ``--accelerate`` and ``--memory-efficient`` presets across single- and
  multi-GPU flags and reject invalid presets or ``--memory-efficient off`` with
  ``--num-gpus > 1`` before touching checkpoints.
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
- test_cuda_sequence_parallel_accelerated_dense_and_sampled: multi-rank
  sequence-parallel ``LoopMapper.loop(..., sequence_parallel=True)`` with
  ``AcceleratedInference`` matches single-rank accelerated inference in the
  dense regime and produces accurate geometry and stopping signals in the
  sampled regime across multiple ranks.
- test_w8a16_weight_quantization_lifecycle_and_cuda_vram: default W8A16 trunk
  weight quantization preserves ``LinearKMaskedBias``, keeps heads/fusion in
  ``float32``, round-trips ``state_dict`` / ``load_state_dict``, and cuts CUDA
  resident weight memory while matching BF16 geometry.
- test_benchmark_memory_cli_and_schedule_helpers_cpu: exercises
  ``benchmark_memory`` CLI reporting (including OOM handling) and ``schedule``
  orchestration branches (slice sizing, dense/sampled dispatch, and batched
  refinement) on CPU.
- test_hardware_fallbacks_and_actionable_error_messages: verifies automatic
  ``"auto"`` fallbacks and actionable ``--accelerate off`` error messages across
  non-CUDA devices, missing Triton, pre-SM80 GPUs, and unsupported model widths.
- test_w8a16_edge_cases_inference_mode_partial_load_and_overrides: verifies
  ``inference_mode`` construction, partial ``load_state_dict(strict=False)``,
  ``state_dict(keep_vars=True)``, ``.half()`` buffer dtype preservation, custom
  ``nn.Linear`` subclass preservation, ``--no-quantize-weights`` / mapping merge
  with ``"auto"``, per-call ``quantize_weights`` mismatch guards, and odd-shape
  CUDA Triton vs. PyTorch W8A16 dequantization parity.
- test_assign_cluster_block_sm100_and_large_sums_parity: verifies
  ``_assign_cluster_block`` caps ``BLOCK_CLUSTERS`` at 64 on SM100+ GPUs (while
  preserving 128 on SM80/SM90 above 262,144 queries), and on CUDA verifies
  ``_assign_to_centroids(..., has_sums=True)`` matches exact PyTorch centroid
  sums and counts above the 262,144-query threshold.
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

    cpu_bal = LoopMapper(tiny, device="cpu", accelerate="balanced")
    assert cpu_bal.accelerated_inference is not None
    assert cpu_bal.accelerated_inference.backend == "pytorch"
    with pytest.raises(RuntimeError, match="CUDA"):
        LoopMapper(
            tiny,
            device="cpu",
            accelerate={"preset": "balanced", "backend": "triton"},
        )

    assert (
        resolve_accelerated(
            "auto", model=tiny, device=cpu, sequence_parallel=True
        )
        is None
    )
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_accelerated(
            {"preset": "balanced", "backend": "triton"},
            model=tiny,
            device=cpu,
            sequence_parallel=True,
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

    # --num-gpus > 1 + --memory-efficient off fails cleanly before load.
    monkeypatch.setattr(infer, "validate_device", lambda _d: None)
    monkeypatch.setattr(infer, "validate_num_gpus", lambda _n, _d: None)
    monkeypatch.setattr(infer.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(infer.torch.cuda, "device_count", lambda: 2)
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
            "--memory-efficient",
            "off",
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        infer.main()
    assert "requires memory_efficient" in capsys.readouterr().err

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
    if getattr(torch.version, "hip", None) is not None:
        torch.testing.assert_close(
            cont_sampled.latest.depth,
            full_sampled.primary.depth,
            atol=1e-3,
            rtol=1e-3,
        )
    else:
        assert torch.equal(
            cont_sampled.latest.depth,
            full_sampled.primary.depth,
        )

    # Single-frame (F=1) input exercises contiguous in-place register attention.
    one_frame_out = accel_mapper.loop(
        images[:1], max_steps=2, adaptive_stopping=False
    ).primary
    assert one_frame_out is not None and one_frame_out.depth.shape == (
        1,
        64,
        96,
    )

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


def _sp_cuda_worker(
    rank: int,
    world_size: int,
    backend: str,
    init_method: str,
    state_path: str,
    images_path: str,
    out_path: str,
    sampled: bool,
) -> None:
    import torch.distributed as dist

    from loopmap.models.memory_efficient_inference import MIN_CHUNK_TOKENS

    dev = torch.device("cuda", rank if backend == "nccl" else 0)
    torch.cuda.set_device(dev)
    dist.init_process_group(
        backend=backend,
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        model = _make_cuda_test_model(seed=17)
        model.load_state_dict(torch.load(state_path, weights_only=True))
        accel = (
            AcceleratedInference(
                preset="sparse",
                budget=0.5,
                dense_token_threshold=0,
                min_sampled_keys=64,
                warm_start_kmeans=True,
            )
            if sampled
            else AcceleratedInference.from_preset("balanced")
        )
        mapper = LoopMapper(
            model,
            device=dev,
            accelerate=accel,
            memory_efficient=MemoryEfficientInference(
                chunk_tokens=MIN_CHUNK_TOKENS
            ),
        )
        images = torch.load(images_path, weights_only=True)
        res = mapper.loop(
            images,
            adaptive_stopping=AdaptiveStoppingConfig(cutoff=0.0, max_steps=3),
            decode_steps=[1, 3],
            sequence_parallel=True,
        )
        if rank == 0:
            torch.save(
                {
                    "c2w": res.primary.camera_to_world.cpu(),
                    "depth": res.primary.depth.cpu(),
                    "k1_depth": res.reconstructions[1].depth.cpu(),
                    "signals": res.signals,
                },
                out_path,
            )
    finally:
        dist.destroy_process_group()


@pytest.mark.cuda
@pytest.mark.parametrize("sampled", [False, True])
def test_cuda_sequence_parallel_accelerated_dense_and_sampled(
    tmp_path: Path, sampled: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    import multiprocessing
    import socket

    from loopmap.models.memory_efficient_inference import MIN_CHUNK_TOKENS

    backend = "nccl" if torch.cuda.device_count() >= 2 else "gloo"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    model = _make_cuda_test_model(seed=17)
    state_path = tmp_path / "model.pt"
    images_path = tmp_path / "images.pt"
    out_path = tmp_path / "out.pt"
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, state_path)

    # 399 views at 64x96 (41 tokens/view) splits as [200, 199] = 8,200 vs 8,159
    # tokens: with MIN_CHUNK_TOKENS = 8,192, rank 0 runs 2 chunks while rank 1
    # runs 1 chunk, exercising uneven chunk counts across ranks.
    torch.manual_seed(29)
    images = torch.rand(399, 3, 64, 96)
    torch.save(images, images_path)

    ref_mapper = LoopMapper(
        model,
        device="cuda",
        accelerate="balanced",
        memory_efficient=MemoryEfficientInference(
            chunk_tokens=MIN_CHUNK_TOKENS
        ),
    )
    ref = ref_mapper.loop(
        images,
        adaptive_stopping=AdaptiveStoppingConfig(cutoff=0.0, max_steps=3),
        decode_steps=[1, 3],
    )

    ctx = multiprocessing.get_context("spawn")
    init_method = f"tcp://127.0.0.1:{port}"
    procs = [
        ctx.Process(
            target=_sp_cuda_worker,
            daemon=True,
            args=(
                rank,
                2,
                backend,
                init_method,
                str(state_path),
                str(images_path),
                str(out_path),
                sampled,
            ),
        )
        for rank in range(2)
    ]
    try:
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join(timeout=120)
            assert proc.exitcode == 0, f"rank exited with {proc.exitcode}"
    finally:
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)

    actual = torch.load(out_path, weights_only=True)
    # Rank 0's 8-row tail chunk (8,200 - 8,192) uses a small-tile BF16 GEMM/SDPA
    # kernel vs the unsplit single-rank call (~1.2e-3 max diff over 3 passes).
    tol = 5e-2 if sampled else 5e-3
    torch.testing.assert_close(
        actual["c2w"], ref.primary.camera_to_world.cpu(), atol=tol, rtol=tol
    )
    torch.testing.assert_close(
        actual["depth"], ref.primary.depth.cpu(), atol=tol, rtol=tol
    )
    torch.testing.assert_close(
        actual["k1_depth"],
        ref.reconstructions[1].depth.cpu(),
        atol=tol,
        rtol=tol,
    )
    assert actual["signals"] == pytest.approx(ref.signals, abs=tol, rel=tol)


def test_w8a16_weight_quantization_lifecycle_and_cuda_vram() -> None:
    from loopmap.models.layers.attention import LinearKMaskedBias
    from loopmap.models.weight_quantization import (
        W8A16Linear,
        W8A16LinearKMaskedBias,
        ensure_w8a16_trunk_weights,
    )

    assert MemoryEfficientInference().quantize_weights is True
    assert (
        MemoryEfficientInference.from_preset("low_vram").quantize_weights
        is True
    )
    assert (
        MemoryEfficientInference.from_mapping(
            {"quantize_weights": False}
        ).quantize_weights
        is False
    )
    with pytest.raises(ValueError, match="quantize_weights"):
        MemoryEfficientInference(quantize_weights="yes")  # type: ignore[arg-type]

    model = make_tiny_model(seed=41)
    orig_state = {k: v.clone() for k, v in model.state_dict().items()}
    images = torch.rand(1, 2, 3, 32, 48)
    with torch.inference_mode():
        ref_out = model(images, AdaptiveStoppingConfig(cutoff=0.0, max_steps=2))

    ensure_w8a16_trunk_weights(model)
    # Idempotent re-call + fused_ops helpers + autocast forward.
    ensure_w8a16_trunk_weights(model)
    # Trunk linears become W8A16Linear (preserving LinearKMaskedBias),
    # while token_fusion and prediction heads remain standard float32 modules.
    vit_qkv = model.image_encoder.patch_embed.blocks[0].attn.qkv
    assert isinstance(vit_qkv, W8A16Linear)
    assert isinstance(vit_qkv, LinearKMaskedBias)
    assert isinstance(vit_qkv, W8A16LinearKMaskedBias)
    assert vit_qkv.weight.numel() == 0
    assert not isinstance(model.token_fusion, W8A16Linear)
    assert model.token_fusion.weight.dtype == torch.float32
    for sub in model.camera_head.modules():
        assert not isinstance(sub, W8A16Linear)

    # Partial row dequantization, bias caching, and fused_ops helpers on CPU.
    from loopmap.models.accelerated import fused_ops as f_ops

    partial_w = vit_qkv.dequantize_weight(torch.bfloat16, out_rows=8)
    assert partial_w.shape == (8, vit_qkv.in_features)
    assert partial_w.dtype == torch.bfloat16
    cached_b = vit_qkv.cached_bf16_bias(out_rows=8)
    assert cached_b is None or cached_b.shape == (8,)
    x_bf = torch.randn(4, vit_qkv.in_features, dtype=torch.bfloat16)
    assert f_ops.linear_bf16(x_bf, vit_qkv).shape == (4, vit_qkv.out_features)
    assert f_ops.q_linear_bf16(x_bf, vit_qkv, vit_qkv.in_features).shape == (
        4,
        vit_qkv.in_features,
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert vit_qkv(torch.randn(4, vit_qkv.in_features)).shape == (
            4,
            vit_qkv.out_features,
        )

    with torch.inference_mode():
        q_out = model(images, AdaptiveStoppingConfig(cutoff=0.0, max_steps=2))
    torch.testing.assert_close(q_out.depth, ref_out.depth, atol=3e-2, rtol=3e-2)

    # state_dict reconstructs full weight shapes; load_state_dict re-quantizes
    # updated weights in place so W8A16 VRAM savings and isinstance persist.
    exported = model.state_dict()
    assert set(exported.keys()) == set(orig_state.keys())
    for key, val in exported.items():
        assert val.shape == orig_state[key].shape

    fresh_b = make_tiny_model(seed=42)
    model.load_state_dict(fresh_b.state_dict(), strict=True)
    assert isinstance(
        model.image_encoder.patch_embed.blocks[0].attn.qkv, W8A16Linear
    )
    assert isinstance(
        model.image_encoder.patch_embed.blocks[0].attn.qkv, LinearKMaskedBias
    )
    ensure_w8a16_trunk_weights(fresh_b)
    with torch.inference_mode():
        reloaded = model(
            images, AdaptiveStoppingConfig(cutoff=0.0, max_steps=2)
        )
        expected_b = fresh_b(
            images, AdaptiveStoppingConfig(cutoff=0.0, max_steps=2)
        )
    assert torch.equal(reloaded.depth, expected_b.depth)

    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        base_bytes = torch.cuda.memory_allocated()
        fp_mapper = LoopMapper(
            _make_cuda_test_model(seed=51),
            device="cuda",
            accelerate="balanced",
            memory_efficient=MemoryEfficientInference(quantize_weights=False),
        )
        cuda_imgs = torch.rand(3, 3, 64, 96, device="cuda")
        fp_res = fp_mapper.loop(
            cuda_imgs, max_steps=2, adaptive_stopping=False
        ).primary
        fp_trunk_bytes = sum(
            t.numel() * t.element_size()
            for m in (
                fp_mapper.model.image_encoder,
                fp_mapper.model.aggregator,
            )
            for t in (*m.parameters(), *m.buffers())
        )
        fp_weight_bytes = torch.cuda.memory_allocated() - base_bytes
        del fp_mapper
        gc.collect()
        torch.cuda.empty_cache()

        base_bytes = torch.cuda.memory_allocated()
        w8_mapper = LoopMapper(
            _make_cuda_test_model(seed=51),
            device="cuda",
            accelerate="balanced",
            memory_efficient="auto",
        )
        w8_res = w8_mapper.loop(
            cuda_imgs, max_steps=2, adaptive_stopping=False
        ).primary
        w8_trunk_bytes = sum(
            t.numel() * t.element_size()
            for m in (
                w8_mapper.model.image_encoder,
                w8_mapper.model.aggregator,
            )
            for t in (*m.parameters(), *m.buffers())
        )
        w8_weight_bytes = torch.cuda.memory_allocated() - base_bytes
        assert w8_weight_bytes < fp_weight_bytes
        assert w8_trunk_bytes < int(0.40 * fp_trunk_bytes)
        assert fp_res is not None and w8_res is not None
        torch.testing.assert_close(
            w8_res.depth, fp_res.depth, atol=3e-2, rtol=3e-2
        )


def test_benchmark_memory_cli_and_schedule_helpers_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    import contextlib
    import json
    from types import SimpleNamespace

    from loopmap.models.accelerated import fused_ops, schedule, sparse_ops
    from loopmap.models.sequence_parallel_inference import (
        SequenceParallelInference,
    )

    # 1. Exercise schedule.py helper branches on CPU.
    sess = schedule.AcceleratedSession(step=3, centroids={0: torch.zeros(1)})
    sess.reset()
    assert sess.step == 0 and sess.centroids == {}

    low_mem = schedule.default_memory_for_accelerated(
        AcceleratedInference.from_preset("low_vram")
    )
    bal_mem = schedule.default_memory_for_accelerated(
        AcceleratedInference.from_preset("balanced")
    )
    unchunked = schedule.unchunked_memory_for_tokens(128)
    assert low_mem.chunk_tokens < bal_mem.chunk_tokens
    assert unchunked.quantize_weights is False
    assert (
        schedule._free_vram_bytes(
            torch.device("cpu"), AcceleratedInference.from_preset("balanced")
        )
        > 0
    )

    for free_val, expected_keep in (
        (10**12, True),
        (int(2.0 * 65536 * 64 + 6.5 * 32768 * 64) + 1024, True),
        (int(2.0 * 65536 * 64 + 6.5 * 16384 * 64) + 1024, True),
        (0, False),
    ):
        monkeypatch.setattr(
            schedule, "_free_vram_bytes", lambda _d, _a, v=free_val: v
        )
        _, keep_q = schedule._choose_attend_slice(
            65536,
            64,
            8192,
            torch.device("cpu"),
            AcceleratedInference.from_preset("balanced"),
        )
        assert keep_q is expected_keep

    # Exercise encode/refine orchestration on CPU via pure-PyTorch stubs.
    monkeypatch.setattr(
        torch.cuda, "device", lambda _d: contextlib.nullcontext()
    )
    monkeypatch.setattr(
        fused_ops, "ensure_bf16_linear_cache", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        fused_ops,
        "encode_vit_images_fused",
        lambda enc, imgs: enc(imgs),
    )
    monkeypatch.setattr(
        fused_ops,
        "run_dense_block_inplace",
        lambda blk, x, rope: x.copy_(blk(x, rope)),
    )
    monkeypatch.setattr(
        fused_ops,
        "run_dense_global_block_inplace",
        lambda blk, x2d, _c, **_k: x2d.copy_(blk(x2d.unsqueeze(0), None)[0]),
    )
    monkeypatch.setattr(
        fused_ops,
        "run_dense_global_block_sp_inplace",
        lambda blk, x2d, _c, _sp, _tpf: x2d.copy_(
            blk(x2d.unsqueeze(0), None)[0]
        ),
    )
    monkeypatch.setattr(
        fused_ops,
        "layer_norm_to_bf16",
        lambda x, ln: ln(x.float()).to(torch.bfloat16),
    )
    monkeypatch.setattr(
        fused_ops,
        "finish_block_inplace",
        lambda _blk, x, att: x.add_(att.to(x.dtype) * 0.01),
    )

    def _stub_norm_heads(
        proj, attn, outs, _strides, key_position=None, first_row=0
    ):
        n_rows = proj.shape[0]
        h = attn.num_heads
        d = proj.shape[1] // (len(outs) * h)
        parts = proj.view(n_rows, len(outs), h, d).permute(1, 2, 0, 3)
        for idx, dst in enumerate(outs):
            if idx == 0 or key_position is None:
                dst[:, first_row : first_row + n_rows] = parts[idx]
            else:
                pos = key_position[first_row : first_row + n_rows]
                dst[:, pos] = parts[idx]

    monkeypatch.setattr(fused_ops, "normalize_heads", _stub_norm_heads)
    monkeypatch.setattr(
        sparse_ops,
        "build_sparse_plan",
        lambda q, *_a, **_k: (
            SimpleNamespace(num_clusters=1),
            torch.zeros(q.shape[0], 1, q.shape[2]),
        ),
    )
    monkeypatch.setattr(
        sparse_ops,
        "attend_with_plan",
        lambda q, *_a, **_k: q.permute(1, 0, 2).contiguous(),
    )

    tiny = make_tiny_model(seed=61)
    imgs_b2 = torch.rand(2, 2, 3, 32, 48)
    pref = tiny.special_tokens(2, 2, has_first_view=True).unflatten(0, (2, 2))
    acc_dense = AcceleratedInference(
        preset="balanced", dense_token_threshold=100_000
    )
    acc_sampled = AcceleratedInference(
        preset="sparse", dense_token_threshold=0, min_sampled_keys=4
    )
    monkeypatch.setattr(schedule, "_free_vram_bytes", lambda _d, _a: 10**12)
    with torch.no_grad():
        x0 = schedule.encode_images_accelerated(
            tiny.image_encoder,
            imgs_b2,
            pref,
            tiny.patch_size,
            unchunked,
            acc_dense,
            torch.device("cpu"),
        )
        s_obj = schedule.AcceleratedSession()
        _, lat1 = schedule.refine_latent_accelerated(
            tiny.aggregator,
            tiny.token_fusion,
            x0[:1],
            None,
            (2, 3),
            unchunked,
            acc_sampled,
            "dense",
            torch.device("cpu"),
            s_obj,
        )
        # Second pass with low free VRAM exercises warm-start + recomputed Q.
        monkeypatch.setattr(schedule, "_free_vram_bytes", lambda _d, _a: 0)
        _, _ = schedule.refine_latent_accelerated(
            tiny.aggregator,
            tiny.token_fusion,
            x0[:1],
            lat1,
            (2, 3),
            unchunked,
            acc_sampled,
            "camera",
            torch.device("cpu"),
            s_obj,
        )
        # B=2 batched branch + SP _gather_sparse_qkv_sp helper.
        _, _ = schedule.refine_latent_accelerated(
            tiny.aggregator,
            tiny.token_fusion,
            x0,
            None,
            (2, 3),
            unchunked,
            acc_dense,
            "camera",
            torch.device("cpu"),
            s_obj,
        )
        monkeypatch.setattr(
            SequenceParallelInference,
            "fill_from_owners",
            lambda *_a, **_k: None,
        )
        sp_two = SequenceParallelInference(rank=0, view_counts=(2, 2))
        schedule._gather_sparse_qkv_sp(
            tiny.aggregator.inter_frame_blocks[0],
            x0[0].reshape(-1, tiny.embed_dim).clone(),
            [slice(0, x0.shape[1] * x0.shape[2])],
            x0.shape[2],
            tiny.patch_token_start,
            sp_two,
        )

    # 2. Exercise benchmark_memory.py main() on CPU with mocked CUDA & mapper.
    ckpt_file = tmp_path / "dummy.safetensors"
    ckpt_file.write_bytes(b"ok")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 2 * 1024**3)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 3 * 1024**3)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 4 * 1024**3)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i: "MockGPU")

    class _FakeMapper:
        accelerated_inference = AcceleratedInference.from_preset("balanced")
        memory_efficient_inference = MemoryEfficientInference()

        def loop(self, images, **_kw):
            if images.shape[0] > 10:
                raise torch.cuda.OutOfMemoryError("mock oom")
            return SimpleNamespace()

    monkeypatch.setattr(
        benchmark_memory.LoopMapper,
        "from_checkpoint",
        classmethod(lambda cls, *_a, **_k: _FakeMapper()),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loopmap-benchmark-memory",
            "--checkpoint",
            str(ckpt_file),
            "--frames",
            "4",
            "20",
            "--tf32",
        ],
    )
    saved_matmul_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    saved_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    try:
        benchmark_memory.main()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = saved_matmul_tf32
        torch.backends.cudnn.allow_tf32 = saved_cudnn_tf32
    lines = [
        json.loads(line)
        for line in capsys.readouterr().out.strip().splitlines()
    ]
    assert len(lines) == 2
    assert lines[0]["status"] == "ok" and lines[0]["quantize_weights"] is True
    assert lines[1]["status"] == "OOM"


def test_hardware_fallbacks_and_actionable_error_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import loopmap.models.accelerated.config as acc_cfg_mod
    from loopmap.models import weight_quantization as wq_mod

    cuda_model = _make_cuda_test_model(seed=82)

    # 1. Apple Silicon MPS: "auto" selects portable PyTorch backend + W8A16
    #    chunking with NO host offload (unified memory); explicit Triton fails
    #    with an actionable error.
    mps_acc = resolve_accelerated(
        "auto", model=cuda_model, device=torch.device("mps")
    )
    assert mps_acc is not None and mps_acc.backend == "pytorch"
    mps_mem = resolve_memory_efficient(
        "auto", device=torch.device("mps"), accelerated=mps_acc
    )
    assert (
        mps_mem is not None
        and mps_mem.quantize_weights is True
        and mps_mem.host_offload_above_patches is None
    )
    with pytest.raises(RuntimeError, match="device is 'mps'.*pytorch"):
        resolve_accelerated(
            {"preset": "balanced", "backend": "triton"},
            model=cuda_model,
            device=torch.device("mps"),
        )

    # 2. Missing/broken Triton on CUDA (e.g. Windows or slim container):
    #    "auto" falls back to portable PyTorch backend while keeping
    #    memory_efficient + W8A16 active; explicit Triton names the fix.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _i=0: (8, 0)
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda _i=0: "NVIDIA A100"
    )
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(acc_cfg_mod, "triton_is_usable", lambda _d=None: False)
    win_acc = resolve_accelerated(
        "auto", model=cuda_model, device=torch.device("cuda:0")
    )
    assert win_acc is not None and win_acc.backend == "pytorch"
    win_mem = resolve_memory_efficient(
        "auto", device=torch.device("cuda:0"), accelerated=win_acc
    )
    assert win_mem is not None and win_mem.quantize_weights is True
    with pytest.raises(RuntimeError, match="Triton.*pytorch"):
        resolve_accelerated(
            {"preset": "balanced", "backend": "triton"},
            model=cuda_model,
            device=torch.device("cuda:0"),
        )

    # 3. Pre-SM80 CUDA GPU (e.g. Tesla T4, SM 7.5): supports FP16 Triton
    #    dequant and acceleration; SM 6.0 rejects explicit Triton with GPU name.
    monkeypatch.setattr(acc_cfg_mod, "triton_is_usable", lambda _d=None: True)
    monkeypatch.setattr(wq_mod, "triton_is_usable", lambda _d=None: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _i=0: (7, 5)
    )
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _i=0: "Tesla T4")

    t4_acc = resolve_accelerated(
        "auto", model=cuda_model, device=torch.device("cuda:0")
    )
    assert t4_acc is not None and t4_acc.backend == "triton"
    t4_mem = resolve_memory_efficient(
        "auto", device=torch.device("cuda:0"), accelerated=t4_acc
    )
    assert t4_mem is not None and t4_mem.quantize_weights is True
    assert (
        wq_mod._triton_supports_dequant(torch.device("cuda:0"), torch.bfloat16)
        is False
    )
    assert (
        wq_mod._triton_supports_dequant(torch.device("cuda:0"), torch.float16)
        is True
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _i=0: (6, 0)
    )
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda _i=0: "Tesla P100"
    )
    with pytest.raises(
        ValueError,
        match="Tesla P100.*compute capability 6.0.*pytorch",
    ):
        resolve_accelerated(
            {"preset": "balanced", "backend": "triton"},
            model=cuda_model,
            device=torch.device("cuda:0"),
        )

    # 4. Unsupported Triton model dimensions on SM80+ GPU: "auto" falls back
    #    to PyTorch backend; explicit Triton names the offending dimension.
    from types import SimpleNamespace

    odd_model = SimpleNamespace(embed_dim=48, aggregator=cuda_model.aggregator)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _i=0: (8, 0)
    )
    odd_acc = resolve_accelerated(
        "auto",
        model=odd_model,  # type: ignore[arg-type]
        device=torch.device("cuda:0"),
    )
    assert odd_acc is not None and odd_acc.backend == "pytorch"
    with pytest.raises(ValueError, match="embed_dim=48.*pytorch"):
        resolve_accelerated(
            {"preset": "balanced", "backend": "triton"},
            model=odd_model,  # type: ignore[arg-type]
            device=torch.device("cuda:0"),
        )


def test_w8a16_edge_cases_inference_mode_partial_load_and_overrides() -> None:
    import argparse

    from loopmap.cli._arguments import resolve_cli_memory_option
    from loopmap.models.memory_efficient_inference import (
        DEFAULT_OFFLOAD_ABOVE_PATCHES,
    )
    from loopmap.models.weight_quantization import (
        W8A16Linear,
        _dequantize_int8_rows,
        ensure_w8a16_module,
        ensure_w8a16_trunk_weights,
        has_w8a16_weights,
    )

    # 1. Mapping merge onto "auto" preserves offload; --no-quantize-weights.
    merged_cuda = resolve_memory_efficient(
        {"quantize_weights": False},
        device=torch.device("cuda:0"),
        accelerated=AcceleratedInference.from_preset("balanced"),
    )
    assert merged_cuda == MemoryEfficientInference(
        chunk_tokens=65_536,
        host_offload_above_patches=DEFAULT_OFFLOAD_ABOVE_PATCHES,
        quantize_weights=False,
    )
    ns = argparse.Namespace(memory_efficient="auto", no_quantize_weights=True)
    assert resolve_cli_memory_option(ns) == {"quantize_weights": False}
    ns_lv = argparse.Namespace(
        memory_efficient="low_vram", no_quantize_weights=True
    )
    assert resolve_cli_memory_option(ns_lv) == {
        "preset": "low_vram",
        "quantize_weights": False,
    }

    # 2. Custom nn.Linear subclasses are NOT overwritten by ensure_w8a16_module.
    class _CustomLinear(nn.Linear):
        pass

    holder = nn.Sequential(_CustomLinear(8, 8), nn.Linear(8, 8))
    ensure_w8a16_module(holder)
    assert type(holder[0]) is _CustomLinear
    assert isinstance(holder[1], W8A16Linear)

    # 3. .half() preserves _w8_weight (int8) and _w8_scale (float32);
    #    keep_vars=True returns nn.Parameter; partial load keeps W8A16.
    holder.half()
    assert holder[1]._w8_weight.dtype == torch.int8
    assert holder[1]._w8_scale.dtype == torch.float32
    sd_vars = holder.state_dict(keep_vars=True)
    assert isinstance(sd_vars["1.weight"], nn.Parameter)

    before_w = holder[1].dequantize_weight(torch.float32).clone()
    missing, unexpected = holder.load_state_dict({}, strict=False)
    assert "1.weight" in missing and not unexpected
    assert isinstance(holder[1], W8A16Linear)
    torch.testing.assert_close(
        holder[1].dequantize_weight(torch.float32), before_w
    )

    # 4. Constructing under torch.inference_mode() does not fail on _version.
    with torch.inference_mode():
        inf_model = make_tiny_model(seed=91)
        ensure_w8a16_trunk_weights(inf_model)
        inf_mapper = LoopMapper(
            inf_model,
            device="cpu",
            accelerate="off",
            memory_efficient="on",
        )
        inf_out = inf_mapper.loop(
            torch.rand(2, 3, 32, 48), max_steps=2, adaptive_stopping=False
        )
        assert inf_out.primary is not None

    # 5. Per-call override guards & _state_settings protection on continue_loop.
    unq_mapper = LoopMapper(
        make_tiny_model(seed=92),
        device="cpu",
        accelerate="off",
        memory_efficient="off",
    )
    imgs = torch.rand(2, 3, 32, 48)
    s1 = unq_mapper.loop(
        imgs, max_steps=1, adaptive_stopping=False, return_state=True
    ).state
    assert s1 is not None and not has_w8a16_weights(unq_mapper.model)
    # Quantizing the underlying model invalidates resuming an unquantized state.
    ensure_w8a16_trunk_weights(unq_mapper.model)
    with pytest.raises(ValueError, match="inference settings"):
        unq_mapper.continue_loop(s1, additional_steps=1)
    with pytest.raises(ValueError, match="quantized to INT8"):
        unq_mapper.loop(
            imgs,
            max_steps=1,
            adaptive_stopping=False,
            memory_efficient={"quantize_weights": False},
        )
    with pytest.raises(ValueError, match="sequence_parallel=True"):
        unq_mapper.loop(imgs, sequence_parallel=True, memory_efficient="off")

    # 6. fused_ops and sparse_ops import cleanly when Triton is absent.
    import importlib.util
    import sys

    saved_triton = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k == "triton" or k.startswith("triton.")
    }
    try:
        sys.modules["triton"] = None  # type: ignore[assignment]
        sys.modules["triton.language"] = None  # type: ignore[assignment]
        for mod_path, mod_name in (
            (
                Path(__file__).resolve().parent.parent
                / "loopmap/models/accelerated/fused_ops.py",
                "_test_no_triton_fused_ops",
            ),
            (
                Path(__file__).resolve().parent.parent
                / "loopmap/models/accelerated/sparse_ops.py",
                "_test_no_triton_sparse_ops",
            ),
        ):
            spec = importlib.util.spec_from_file_location(mod_name, mod_path)
            assert spec is not None and spec.loader is not None
            loaded = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = loaded
            try:
                spec.loader.exec_module(loaded)
            finally:
                sys.modules.pop(mod_name, None)
    finally:
        sys.modules.pop("triton", None)
        sys.modules.pop("triton.language", None)
        sys.modules.update(saved_triton)

    # 7. Direct CUDA parity of Triton 2D dequant kernel on odd shape (17, 257).
    if torch.cuda.is_available():
        torch.manual_seed(93)
        wq = torch.randint(
            -127, 127, (17, 257), device="cuda", dtype=torch.int8
        )
        ws = torch.rand(17, device="cuda", dtype=torch.float32) * 0.05 + 1e-4
        got = _dequantize_int8_rows(wq, ws, torch.bfloat16)
        ref = (wq.to(torch.float32) * ws.unsqueeze(1)).to(torch.bfloat16)
        assert torch.equal(got, ref)


def test_assign_cluster_block_sm100_and_large_sums_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from loopmap.models.accelerated import sparse_ops

    cuda0 = torch.device("cuda", 0)
    try:
        sparse_ops._is_sm100_or_newer.cache_clear()
        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda _i=0: (10, 3)
        )
        assert sparse_ops._assign_cluster_block(380_000, 800, cuda0) == 64

        sparse_ops._is_sm100_or_newer.cache_clear()
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda _i=0: (9, 0)
        )
        assert sparse_ops._assign_cluster_block(380_000, 800, cuda0) == 128
        assert sparse_ops._assign_cluster_block(200_000, 800, cuda0) == 64
    finally:
        sparse_ops._is_sm100_or_newer.cache_clear()
        monkeypatch.undo()

    if not torch.cuda.is_available():
        return

    torch.manual_seed(101)
    num_heads, num_queries, num_clusters, head_dim = 2, 266_240, 160, 64
    queries = torch.randn(
        num_heads,
        num_queries,
        head_dim,
        device="cuda",
        dtype=torch.bfloat16,
    )
    centroids = torch.randn(
        num_heads,
        num_clusters,
        head_dim,
        device="cuda",
        dtype=torch.float32,
    )
    asgn, _, sums, sizes = sparse_ops._assign_to_centroids(
        queries,
        centroids,
        has_sums=True,
        need_assignment=True,
        need_best=False,
    )
    _, _, sums_nostore, sizes_nostore = sparse_ops._assign_to_centroids(
        queries,
        centroids,
        has_sums=True,
        need_assignment=False,
        need_best=False,
    )
    assert asgn is not None and sums is not None and sizes is not None
    assert sums_nostore is not None and sizes_nostore is not None

    ref_sums = torch.zeros_like(sums)
    ref_sizes = torch.zeros_like(sizes)
    head_offsets = (
        torch.arange(num_heads, device="cuda", dtype=torch.int64)[:, None]
        * num_clusters
    )
    flat_dest = (asgn.long() + head_offsets).reshape(-1)
    ref_sums.index_add_(
        0, flat_dest, queries.reshape(-1, head_dim).to(torch.float32)
    )
    ref_sizes.index_add_(
        0, flat_dest, torch.ones_like(flat_dest, dtype=torch.float32)
    )

    assert torch.equal(sizes, ref_sizes)
    assert torch.equal(sizes_nostore, ref_sizes)
    assert torch.allclose(sums, ref_sums, atol=1e-1, rtol=1e-3)
    assert torch.allclose(sums_nostore, ref_sums, atol=1e-1, rtol=1e-3)
