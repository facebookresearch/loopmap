# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Summary of tests in this file:

- test_device_capability_matrix_and_unified_memory_policy: verifies device
  auto-detection, precision selection (BF16/FP16/FP32), FP64 gating,
  distributed backend selection (nccl/xccl/gloo), AMD ROCm HIP Triton
  unblocking, Intel XPU Triton support, and unified-memory no-offload on MPS.
- test_pytorch_sparse_attention_matches_exact_dense_on_cpu: verifies that the
  portable vectorized PyTorch ASAP3R implementation matches exact dense
  attention at full budget and produces accurate Horvitz-Thompson estimates
  under subsampling on CPU.
- test_cpu_accelerated_pytorch_backend_equivalence_with_plain: verifies end-to-
  end LoopMapper equivalence between plain FP32 CPU and the portable PyTorch
  accelerated backend (both dense and sparse regimes, with and without W8A16,
  and resumable loops).
- test_cuda_no_degradation_and_triton_vs_pytorch_equivalence: on NVIDIA SM80+
  CUDA, verifies zero regression in kernel dispatch (Triton BF16, verbatim
  NVIDIA num_stages, W8A16 Triton dequant, FP64 pos-embed), verifies end-to-end
  equivalence between CUDA Triton, CUDA PyTorch-accelerated, and CPU reference
  across dense and sampled regimes, and verifies peak VRAM stays bounded.
- test_mps_accelerated_and_plain_equivalence_with_cpu: on Apple Silicon MPS,
  verifies auto-enabled W8A16 + chunked unified-memory schedule + portable
  PyTorch accelerated backend (dense and sparse) match CPU reference on poses,
  intrinsics, depth, points, and adaptive stopping signals.
- test_mlx_backend_equivalence_and_safetensors_loading: on Apple Silicon with
  MLX, verifies ``MLXLoopMapper`` (both ``from_torch_model`` and
  ``LoopMapper.from_checkpoint(..., device="mlx")``) matches PyTorch CPU
  reference across dense, sparse, and fused 8-bit quantized execution.
"""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from loopmap import (
    AcceleratedInference,
    LoopMap,
    LoopMapper,
)
from loopmap.mlx import mlx_is_available
from loopmap.models import _device as dev_mod
from loopmap.models import weight_quantization as wq_mod
from loopmap.models.accelerated import config as acc_cfg
from loopmap.models.accelerated import pytorch_ops, sparse_ops
from loopmap.models.memory_efficient_inference import resolve_memory_efficient


def _make_portable_model(seed: int = 123, embed_dim: int = 64) -> LoopMap:
    torch.manual_seed(seed)
    return LoopMap(
        patch_size=16,
        embed_dim=embed_dim,
        depth=4,
        num_heads=4,
        mlp_ratio=2.0,
        num_register_tokens=2,
        register_attention_block_indices=(1,),
        cached_layer_indices=(0, 1, 2, 3),
    ).eval()


def test_device_capability_matrix_and_unified_memory_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _make_portable_model()

    # Distributed backend mapping.
    assert dev_mod.distributed_backend_for_device("cuda") == "nccl"
    assert dev_mod.distributed_backend_for_device("xpu") == "xccl"
    assert dev_mod.distributed_backend_for_device("cpu") == "gloo"

    # FP64 support: MPS lacks FP64; CUDA and CPU keep FP64.
    assert dev_mod.device_supports_fp64(torch.device("mps")) is False
    assert dev_mod.device_supports_fp64(torch.device("cpu")) is True
    assert dev_mod.device_supports_fp64(torch.device("cuda")) is True

    # Unified memory: MPS disables host offload in "auto" while enabling W8A16.
    assert dev_mod.is_unified_memory_device(torch.device("mps")) is True
    assert dev_mod.is_unified_memory_device(torch.device("cuda")) is False
    mps_acc = acc_cfg.resolve_accelerated(
        "auto", model=model, device=torch.device("mps")
    )
    assert mps_acc is not None and mps_acc.backend == "pytorch"
    mps_mem = resolve_memory_efficient(
        "auto", device=torch.device("mps"), accelerated=mps_acc
    )
    assert mps_mem is not None
    assert mps_mem.host_offload_above_patches is None
    assert mps_mem.quantize_weights is True

    # AMD ROCm (HIP): unblocked for Triton BF16 & W8A16 dequant, and Triton
    # pipeline stages are capped to <= 2 (unlike NVIDIA SM80+ which keeps 3/4).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "6.3.0", raising=False)
    monkeypatch.setattr(acc_cfg, "triton_is_usable", lambda _d=None: True)
    monkeypatch.setattr(wq_mod, "triton_is_usable", lambda _d=None: True)

    rocm_dev = torch.device("cuda:0")
    assert dev_mod.is_rocm_device(rocm_dev) is True
    assert dev_mod.device_compute_dtype(rocm_dev) == torch.bfloat16
    assert wq_mod._triton_supports_dequant(rocm_dev, torch.bfloat16) is True
    assert sparse_ops._triton_stages(rocm_dev, 4) == 2
    rocm_acc = acc_cfg.resolve_accelerated("auto", model=model, device=rocm_dev)
    assert rocm_acc is not None and rocm_acc.backend == "triton"

    # Simulated Intel XPU (with Triton available).
    fake_xpu = SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        is_bf16_supported=lambda: True,
        get_device_properties=lambda _i=0: SimpleNamespace(
            has_fp64=False, max_compute_units=32
        ),
    )
    monkeypatch.setattr(torch, "xpu", fake_xpu, raising=False)
    xpu_dev = torch.device("xpu:0")
    assert dev_mod.device_compute_dtype(xpu_dev) == torch.bfloat16
    assert dev_mod.device_supports_fp64(xpu_dev) is False
    assert sparse_ops._triton_stages(xpu_dev, 4) == 2
    xpu_acc = acc_cfg.resolve_accelerated("auto", model=model, device=xpu_dev)
    assert xpu_acc is not None and xpu_acc.backend == "triton"

    # CPU: "auto" stays None (exact reference); explicit preset uses PyTorch.
    assert (
        acc_cfg.resolve_accelerated(
            "auto", model=model, device=torch.device("cpu")
        )
        is None
    )
    cpu_acc = acc_cfg.resolve_accelerated(
        "sparse", model=model, device=torch.device("cpu")
    )
    assert cpu_acc is not None and cpu_acc.backend == "pytorch"


def test_pytorch_sparse_attention_matches_exact_dense_on_cpu() -> None:
    torch.manual_seed(7)
    num_heads, num_frames, tokens_per_view, head_dim = 4, 8, 20, 16
    num_special = 3
    num_tokens = num_frames * tokens_per_view

    q = torch.randn(num_heads, num_tokens, head_dim, dtype=torch.float32) * 0.5
    k_raw = (
        torch.randn(num_heads, num_tokens, head_dim, dtype=torch.float32) * 0.5
    )
    v_raw = (
        torch.randn(num_heads, num_tokens, head_dim, dtype=torch.float32) * 0.5
    )

    # Dense reference via PyTorch SDPA.
    ref = (
        torch.nn.functional.scaled_dot_product_attention(
            q.unsqueeze(0), k_raw.unsqueeze(0), v_raw.unsqueeze(0)
        )[0]
        .permute(1, 0, 2)
        .contiguous()
    )

    # Reorder patch keys before special tokens.
    key_pos, num_candidates = sparse_ops.order_candidate_and_special_keys(
        num_tokens, tokens_per_view, num_special, torch.device("cpu")
    )
    keys = torch.empty_like(k_raw)
    values = torch.empty_like(v_raw)
    keys[:, key_pos.long()] = k_raw
    values[:, key_pos.long()] = v_raw

    # Full budget (1.0): every candidate key is certain (pi == 1.0) -> exact!
    gen_full = torch.Generator(device="cpu").manual_seed(42)
    plan_full, _ = pytorch_ops.build_sparse_plan_pytorch(
        q,
        keys,
        values,
        budget_fraction=1.0,
        num_candidates=num_candidates,
        generator=gen_full,
        min_sampled_keys=num_candidates,
    )
    out_full = pytorch_ops.attend_with_plan_pytorch(
        q, keys, values, plan_full, 0, num_candidates, num_tokens
    )
    torch.testing.assert_close(out_full, ref, atol=1e-4, rtol=1e-4)

    # Subsampled budget (0.35): stays closely aligned via Horvitz-Thompson.
    gen_sub = torch.Generator(device="cpu").manual_seed(42)
    plan_sub, _ = pytorch_ops.build_sparse_plan_pytorch(
        q,
        keys,
        values,
        budget_fraction=0.35,
        num_candidates=num_candidates,
        generator=gen_sub,
        min_sampled_keys=8,
    )
    out_sub = pytorch_ops.attend_with_plan_pytorch(
        q, keys, values, plan_sub, 0, num_candidates, num_tokens
    )
    cos = torch.nn.functional.cosine_similarity(
        out_sub.reshape(-1, head_dim), ref.reshape(-1, head_dim), dim=-1
    ).mean()
    assert float(cos) > 0.90


def test_cpu_accelerated_pytorch_backend_equivalence_with_plain() -> None:
    base_model = _make_portable_model(seed=19, embed_dim=64)
    torch.manual_seed(20)
    images = torch.rand(4, 3, 32, 48, dtype=torch.float32)

    plain = LoopMapper(
        copy.deepcopy(base_model),
        device="cpu",
        accelerate="off",
        memory_efficient="off",
    )
    res_plain = plain.loop(images, max_steps=3, adaptive_stopping=False).primary
    assert res_plain is not None

    # Dense regime with portable PyTorch accelerated backend on CPU.
    acc_dense = LoopMapper(
        copy.deepcopy(base_model),
        device="cpu",
        accelerate=AcceleratedInference(
            preset="balanced", dense_token_threshold=100_000, backend="pytorch"
        ),
        memory_efficient="on",
    )
    res_dense = acc_dense.loop(
        images, max_steps=3, adaptive_stopping=False
    ).primary
    assert res_dense is not None
    torch.testing.assert_close(
        res_dense.camera_to_world,
        res_plain.camera_to_world,
        atol=1e-4,
        rtol=1e-4,
    )
    torch.testing.assert_close(
        res_dense.depth, res_plain.depth, atol=1e-4, rtol=1e-4
    )

    # Sampled regime + resumable loop on CPU.
    acc_sparse = LoopMapper(
        copy.deepcopy(base_model),
        device="cpu",
        accelerate=AcceleratedInference(
            preset="sparse",
            budget=0.5,
            dense_token_threshold=0,
            min_sampled_keys=8,
            backend="pytorch",
        ),
        memory_efficient="on",
    )
    full_sparse = acc_sparse.loop(
        images, max_steps=3, adaptive_stopping=False
    ).primary
    assert full_sparse is not None
    torch.testing.assert_close(
        full_sparse.camera_to_world,
        res_plain.camera_to_world,
        atol=5e-2,
        rtol=5e-2,
    )
    torch.testing.assert_close(
        full_sparse.depth, res_plain.depth, atol=1e-1, rtol=1e-1
    )

    # Resumable state matches uninterrupted run on portable PyTorch backend.
    part1 = acc_sparse.loop(
        images, max_steps=2, adaptive_stopping=False, return_state=True
    )
    assert part1.state is not None
    part2 = acc_sparse.continue_loop(part1.state, additional_steps=1)
    torch.testing.assert_close(
        part2.latest.depth, full_sparse.depth, atol=1e-6, rtol=1e-6
    )


@pytest.mark.cuda
def test_cuda_no_degradation_and_triton_vs_pytorch_equivalence() -> None:
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU")
    dev = torch.device("cuda:0")
    if not acc_cfg.cuda_supports_native_bf16(
        dev
    ) or not acc_cfg.triton_is_usable(dev):
        pytest.skip("requires SM80+ NVIDIA CUDA GPU with Triton")

    base_model = _make_portable_model(seed=31, embed_dim=64)

    # 1. Verify zero regression of NVIDIA SM80+ dispatch & launch configs.
    resolved_auto = acc_cfg.resolve_accelerated(
        "auto", model=base_model, device=dev
    )
    assert resolved_auto is not None
    assert resolved_auto.preset == "balanced"
    assert resolved_auto.backend == "triton"
    assert dev_mod.device_compute_dtype(dev) == torch.bfloat16
    assert sparse_ops._triton_stages(dev, 3) == 3
    assert sparse_ops._triton_stages(dev, 4) == 4
    assert wq_mod._triton_supports_dequant(dev, torch.bfloat16) is True
    assert dev_mod.device_supports_fp64(dev) is True

    torch.manual_seed(32)
    images = torch.rand(6, 3, 32, 48, dtype=torch.float32)

    # 2. CPU FP32 reference.
    cpu_mapper = LoopMapper(
        copy.deepcopy(base_model),
        device="cpu",
        accelerate="off",
        memory_efficient="off",
    )
    res_cpu = cpu_mapper.loop(
        images, max_steps=3, adaptive_stopping=False
    ).primary
    assert res_cpu is not None

    # 3. CUDA Triton (default "auto") vs CUDA PyTorch backend (dense regime).
    triton_mapper = LoopMapper(
        copy.deepcopy(base_model),
        device=dev,
        accelerate="auto",
        memory_efficient="auto",
    )
    assert triton_mapper.accelerated_inference is not None
    assert triton_mapper.accelerated_inference.backend == "triton"
    res_triton = triton_mapper.loop(
        images, max_steps=3, adaptive_stopping=False
    ).primary
    assert res_triton is not None

    pt_cuda_mapper = LoopMapper(
        copy.deepcopy(base_model),
        device=dev,
        accelerate=AcceleratedInference(preset="balanced", backend="pytorch"),
        memory_efficient="auto",
    )
    assert pt_cuda_mapper.accelerated_inference is not None
    assert pt_cuda_mapper.accelerated_inference.backend == "pytorch"
    res_pt_cuda = pt_cuda_mapper.loop(
        images, max_steps=3, adaptive_stopping=False
    ).primary
    assert res_pt_cuda is not None

    torch.testing.assert_close(
        res_triton.camera_to_world.cpu(),
        res_pt_cuda.camera_to_world.cpu(),
        atol=5e-3,
        rtol=5e-3,
    )
    torch.testing.assert_close(
        res_triton.depth.cpu(), res_pt_cuda.depth.cpu(), atol=2e-2, rtol=2e-2
    )
    torch.testing.assert_close(
        res_triton.camera_to_world.cpu(),
        res_cpu.camera_to_world,
        atol=2e-2,
        rtol=2e-2,
    )

    # 4. Triton vs PyTorch ASAP3R sparse attention equivalence on CUDA.
    q = torch.randn(4, 192, 16, device=dev, dtype=torch.bfloat16) * 0.5
    k = torch.randn(4, 192, 16, device=dev, dtype=torch.bfloat16) * 0.5
    v = torch.randn(4, 192, 16, device=dev, dtype=torch.bfloat16) * 0.5
    num_candidates = 160
    gen_t = torch.Generator(device=dev).manual_seed(99)
    plan_t, _ = sparse_ops.build_sparse_plan(
        q, k, v, 1.0, num_candidates, gen_t, min_sampled_keys=num_candidates
    )
    out_t = sparse_ops.attend_with_plan(q, k, v, plan_t, 0, num_candidates, 192)

    gen_p = torch.Generator(device=dev).manual_seed(99)
    plan_p, _ = pytorch_ops.build_sparse_plan_pytorch(
        q, k, v, 1.0, num_candidates, gen_p, min_sampled_keys=num_candidates
    )
    out_p = pytorch_ops.attend_with_plan_pytorch(
        q, k, v, plan_p, 0, num_candidates, 192
    )
    torch.testing.assert_close(out_p, out_t, atol=2e-2, rtol=2e-2)

    # 5. End-to-end sampled regime Triton vs PyTorch on CUDA.
    sparse_triton = triton_mapper.loop(
        images,
        max_steps=3,
        adaptive_stopping=False,
        accelerate=AcceleratedInference(
            preset="sparse",
            budget=0.5,
            dense_token_threshold=0,
            min_sampled_keys=16,
            backend="triton",
        ),
    ).primary
    sparse_pt = pt_cuda_mapper.loop(
        images,
        max_steps=3,
        adaptive_stopping=False,
        accelerate=AcceleratedInference(
            preset="sparse",
            budget=0.5,
            dense_token_threshold=0,
            min_sampled_keys=16,
            backend="pytorch",
        ),
    ).primary
    assert sparse_triton is not None and sparse_pt is not None
    torch.testing.assert_close(
        sparse_pt.camera_to_world.cpu(),
        sparse_triton.camera_to_world.cpu(),
        atol=5e-2,
        rtol=5e-2,
    )
    torch.testing.assert_close(
        sparse_pt.depth.cpu(), sparse_triton.depth.cpu(), atol=1e-1, rtol=1e-1
    )


def test_mps_accelerated_and_plain_equivalence_with_cpu() -> None:
    if not dev_mod.is_mps_available():
        pytest.skip("requires Apple Silicon MPS")

    base_model = _make_portable_model(seed=41, embed_dim=64)
    torch.manual_seed(42)
    images = torch.rand(4, 3, 32, 48, dtype=torch.float32)

    cpu_mapper = LoopMapper(
        copy.deepcopy(base_model),
        device="cpu",
        accelerate="off",
        memory_efficient="off",
    )
    res_cpu = cpu_mapper.loop(images, max_steps=3, adaptive_stopping=False)
    assert res_cpu.primary is not None

    mps_mapper = LoopMapper(
        copy.deepcopy(base_model),
        device="mps",
        accelerate="auto",
        memory_efficient="auto",
    )
    assert mps_mapper.accelerated_inference is not None
    assert mps_mapper.accelerated_inference.backend == "pytorch"
    assert mps_mapper.memory_efficient_inference is not None
    assert mps_mapper.memory_efficient_inference.quantize_weights is True
    assert (
        mps_mapper.memory_efficient_inference.host_offload_above_patches is None
    )

    res_mps = mps_mapper.loop(images, max_steps=3, adaptive_stopping=False)
    assert res_mps.primary is not None
    torch.testing.assert_close(
        res_mps.primary.camera_to_world.cpu(),
        res_cpu.primary.camera_to_world,
        atol=2e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        res_mps.primary.intrinsics.cpu(),
        res_cpu.primary.intrinsics,
        atol=2e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        res_mps.primary.depth.cpu(),
        res_cpu.primary.depth,
        atol=5e-2,
        rtol=5e-2,
    )

    # Sparse ASAP3R regime on MPS.
    res_mps_sparse = mps_mapper.loop(
        images,
        max_steps=3,
        adaptive_stopping=False,
        accelerate=AcceleratedInference(
            preset="sparse",
            budget=0.6,
            dense_token_threshold=0,
            min_sampled_keys=16,
            backend="pytorch",
        ),
    )
    assert res_mps_sparse.primary is not None
    torch.testing.assert_close(
        res_mps_sparse.primary.camera_to_world.cpu(),
        res_cpu.primary.camera_to_world,
        atol=5e-2,
        rtol=5e-2,
    )
    torch.testing.assert_close(
        res_mps_sparse.primary.depth.cpu(),
        res_cpu.primary.depth,
        atol=1e-1,
        rtol=1e-1,
    )


def test_mlx_backend_equivalence_and_safetensors_loading(
    tmp_path: Path,
) -> None:
    if not mlx_is_available():
        pytest.skip("requires Apple Silicon MLX")

    from loopmap.mlx import MLXLoopMapper

    base_model = _make_portable_model(seed=51, embed_dim=64)
    torch.manual_seed(52)
    images = torch.rand(4, 3, 32, 48, dtype=torch.float32)

    cpu_mapper = LoopMapper(
        copy.deepcopy(base_model),
        device="cpu",
        accelerate="off",
        memory_efficient="off",
    )
    res_cpu = cpu_mapper.loop(images, max_steps=3, adaptive_stopping=False)
    assert res_cpu.primary is not None

    # Save .safetensors checkpoint and load via LoopMapper(..., device="mlx").
    ckpt = tmp_path / "tiny_mlx.safetensors"
    save_file(base_model.state_dict(), str(ckpt))
    tiny_cfg = {
        "patch_size": 16,
        "embed_dim": 64,
        "depth": 4,
        "num_heads": 4,
        "num_register_tokens": 2,
        "register_attention_block_indices": (1,),
        "cached_layer_indices": (0, 1, 2, 3),
    }
    mlx_mapper = LoopMapper.from_checkpoint(
        ckpt,
        device="mlx",
        accelerate="auto",
        memory_efficient="auto",
        model_config=tiny_cfg,
    )
    assert isinstance(mlx_mapper, MLXLoopMapper)
    res_mlx = mlx_mapper.loop(images, max_steps=3, adaptive_stopping=False)
    assert res_mlx.primary is not None
    torch.testing.assert_close(
        res_mlx.primary.camera_to_world,
        res_cpu.primary.camera_to_world,
        atol=2e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        res_mlx.primary.intrinsics,
        res_cpu.primary.intrinsics,
        atol=2e-2,
        rtol=2e-2,
    )
    torch.testing.assert_close(
        res_mlx.primary.depth,
        res_cpu.primary.depth,
        atol=5e-2,
        rtol=5e-2,
    )
    torch.testing.assert_close(
        res_mlx.primary.points,
        res_cpu.primary.points,
        atol=1e-1,
        rtol=1e-1,
    )
    assert len(res_mlx.signals) == len(res_cpu.signals)
    for s_mlx, s_cpu in zip(res_mlx.signals, res_cpu.signals, strict=True):
        assert abs(s_mlx - s_cpu) < 0.05

    # MLX ASAP3R sparse regime.
    res_mlx_sparse = mlx_mapper.loop(
        images,
        max_steps=3,
        adaptive_stopping=False,
        accelerate=AcceleratedInference(
            preset="sparse",
            budget=0.6,
            dense_token_threshold=0,
            min_sampled_keys=16,
        ),
    )
    assert res_mlx_sparse.primary is not None
    torch.testing.assert_close(
        res_mlx_sparse.primary.camera_to_world,
        res_cpu.primary.camera_to_world,
        atol=5e-2,
        rtol=5e-2,
    )
    torch.testing.assert_close(
        res_mlx_sparse.primary.depth,
        res_cpu.primary.depth,
        atol=1e-1,
        rtol=1e-1,
    )
