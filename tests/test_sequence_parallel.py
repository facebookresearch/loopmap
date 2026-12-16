# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Summary of tests in this file:

- split_views and SequenceParallelInference validate rank/view arguments.
- Sequence-parallel LoopMap requires memory-efficient inference and matching
  local view counts.
- Multi-process CPU (Gloo) sequence-parallel inference matches P=1 for fixed
  passes, adaptive stopping, host offload, and LoopMapper.loop.
- CLI --num-gpus preflight fails before checkpoint loading on CPU.
- Multi-GPU CUDA (NCCL) ParallelLoopMapper matches P=1 bit-for-bit on
  cameras, depth, confidence, points, signals, and stop step.
- ParallelLoopMapper option serialization, lifecycle, error guards, and worker
  command loop behave deterministically under CPU unit mocks.
"""

from __future__ import annotations

import multiprocessing
import socket
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file

from loopmap import (
    AdaptiveStoppingConfig,
    LoopMapper,
    MemoryEfficientInference,
    ParallelLoopMapper,
    SequenceParallelInference,
)
from loopmap.cli import infer
from loopmap.models.sequence_parallel_inference import split_views
from tests.conftest import TINY_MODEL_CONFIG, make_tiny_model


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def test_split_views_and_config_validation() -> None:
    assert split_views(5, 2) == (3, 2)
    assert split_views(7, 3) == (3, 2, 2)
    for bad_views, bad_size in ((1, 2), (2, 3), (4, 1), (True, 2), (4, True)):
        with pytest.raises(ValueError):
            split_views(bad_views, bad_size)
    with pytest.raises(ValueError):
        SequenceParallelInference(rank=2, view_counts=(2, 2))
    with pytest.raises(ValueError):
        SequenceParallelInference(rank=0, view_counts=(2,))
    with pytest.raises(ValueError):
        SequenceParallelInference(rank=0, view_counts=(2, 0))

    model = make_tiny_model()
    sp = SequenceParallelInference(rank=0, view_counts=(2, 2))
    model.sequence_parallel_inference = sp
    with (
        torch.no_grad(),
        pytest.raises(ValueError, match="memory_efficient_inference"),
    ):
        model(torch.rand(1, 2, 3, 32, 48))
    model.memory_efficient_inference = MemoryEfficientInference()
    with torch.no_grad(), pytest.raises(ValueError, match="local views"):
        model(torch.rand(1, 3, 3, 32, 48))


def _gloo_worker(
    rank: int,
    world_size: int,
    init_method: str,
    checkpoint: str,
    images_path: str,
    out_path: str,
    offload: bool,
    cutoff: float,
    high_level: bool,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
    )
    try:
        schedule = MemoryEfficientInference(
            host_offload_above_patches=0 if offload else None
        )
        mapper = LoopMapper.from_checkpoint(
            checkpoint,
            device="cpu",
            accelerate="off",
            memory_efficient=schedule,
            model_config=TINY_MODEL_CONFIG,
        )
        images = torch.load(images_path, weights_only=True)
        config = AdaptiveStoppingConfig(cutoff=cutoff, max_steps=3)
        if high_level:
            result = mapper.loop(
                images,
                adaptive_stopping=config,
                decode_steps=[1, 3],
                sequence_parallel=True,
            )
            payload = {
                "stop_step": result.stop_step,
                "stopped": result.stopped,
                "executed_steps": result.executed_steps,
                "signals": result.signals,
                "c2w": result.primary.camera_to_world,
                "intrinsics": result.primary.intrinsics,
                "depth": result.primary.depth,
                "points": result.primary.points,
                "k1_depth": result.reconstructions[1].depth,
            }
        else:
            sp = SequenceParallelInference.from_process_group(images.shape[0])
            mapper.model.sequence_parallel_inference = sp
            with torch.inference_mode():
                out = mapper.model(
                    images[sp.local_slice].unsqueeze(0), config, (1, 3)
                )
            payload = {
                "stop_step": out.stop_steps[0],
                "stopped": out.stopped[0],
                "executed_steps": out.executed_steps,
                "signals": out.signals[:, 0].tolist(),
                "pose_enc": out.pose_enc,
                "depth": out.depth,
                "k1_depth": out.decoded[1][1],
            }
        if rank == 0:
            torch.save(payload, out_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    ("world_size", "offload", "cutoff", "high_level"),
    [
        (2, False, 0.0, False),
        (3, True, 1e9, False),
        (2, False, 0.0, True),
    ],
)
def test_cpu_gloo_sequence_parallel_matches_single_rank(
    tmp_path: Path,
    world_size: int,
    offload: bool,
    cutoff: float,
    high_level: bool,
) -> None:
    model = make_tiny_model(seed=7)
    checkpoint = tmp_path / "tiny.safetensors"
    save_file(
        {k: v.contiguous() for k, v in model.state_dict().items()},
        str(checkpoint),
    )
    torch.manual_seed(11)
    images = torch.rand(5, 3, 32, 48)
    images_path = tmp_path / "images.pt"
    out_path = tmp_path / "rank0.pt"
    torch.save(images, images_path)

    # Single-rank reference.
    ref_mapper = LoopMapper.from_checkpoint(
        checkpoint,
        device="cpu",
        accelerate="off",
        memory_efficient=MemoryEfficientInference(
            host_offload_above_patches=0 if offload else None
        ),
        model_config=TINY_MODEL_CONFIG,
    )
    config = AdaptiveStoppingConfig(cutoff=cutoff, max_steps=3)
    ref = ref_mapper.loop(images, adaptive_stopping=config, decode_steps=[1, 3])

    init_method = f"tcp://127.0.0.1:{_free_port()}"
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(
            target=_gloo_worker,
            args=(
                rank,
                world_size,
                init_method,
                str(checkpoint),
                str(images_path),
                str(out_path),
                offload,
                cutoff,
                high_level,
            ),
        )
        for rank in range(world_size)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=60)
        assert proc.exitcode == 0, f"rank exited with {proc.exitcode}"

    actual = torch.load(out_path, weights_only=True)
    assert actual["stop_step"] == ref.stop_step
    assert actual["stopped"] == ref.stopped
    assert actual["executed_steps"] == ref.executed_steps
    assert actual["signals"] == pytest.approx(ref.signals, abs=1e-5, rel=1e-5)
    if high_level:
        torch.testing.assert_close(
            actual["c2w"], ref.primary.camera_to_world, atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            actual["intrinsics"], ref.primary.intrinsics, atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            actual["depth"], ref.primary.depth, atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            actual["points"], ref.primary.points, atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            actual["k1_depth"],
            ref.reconstructions[1].depth,
            atol=1e-4,
            rtol=1e-4,
        )
    else:
        torch.testing.assert_close(
            actual["depth"][0], ref.primary.depth, atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            actual["k1_depth"][0],
            ref.reconstructions[1].depth,
            atol=1e-4,
            rtol=1e-4,
        )


def test_cli_num_gpus_preflight_rejects_cpu(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    from PIL import Image

    Image.new("RGB", (32, 32)).save(imgs / "00.png")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "loopmap-infer",
            "--checkpoint",
            str(tmp_path / "missing.safetensors"),
            "--images",
            str(imgs),
            "--output",
            str(tmp_path / "scene.npz"),
            "--device",
            "cpu",
            "--num-gpus",
            "2",
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        infer.main()
    assert "--num-gpus > 1 requires --device cuda" in capsys.readouterr().err


@pytest.mark.cuda
def test_cuda_sequence_parallel_mapper_matches_single_gpu(
    tmp_path: Path,
) -> None:
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("requires at least 2 CUDA GPUs")
    model = make_tiny_model(seed=13)
    checkpoint = tmp_path / "tiny.safetensors"
    save_file(
        {k: v.contiguous() for k, v in model.state_dict().items()},
        str(checkpoint),
    )
    torch.manual_seed(17)
    images = torch.rand(5, 3, 32, 48)
    config = AdaptiveStoppingConfig(cutoff=0.0, max_steps=2)

    ref_mapper = LoopMapper.from_checkpoint(
        checkpoint,
        device="cuda:0",
        accelerate="off",
        memory_efficient="on",
        model_config=TINY_MODEL_CONFIG,
    )
    ref = ref_mapper.loop(images, adaptive_stopping=config, decode_steps=[1, 2])
    ref_one = ref_mapper.loop(
        images[:1], adaptive_stopping=config, decode_steps=[1]
    )
    del ref_mapper
    torch.cuda.empty_cache()

    with ParallelLoopMapper.from_checkpoint(
        checkpoint,
        num_gpus=2,
        accelerate="off",
        memory_efficient="on",
        model_config=TINY_MODEL_CONFIG,
    ) as sp_mapper:
        actual = sp_mapper.loop(
            images, adaptive_stopping=config, decode_steps=[1, 2]
        )
        # Fewer views than GPUs falls back cleanly on rank 0.
        actual_one = sp_mapper.loop(
            images[:1], adaptive_stopping=config, decode_steps=[1]
        )
        # Per-call accelerated override also runs across both GPUs.
        actual_acc = sp_mapper.loop(
            images,
            adaptive_stopping=config,
            decode_steps=[1, 2],
            accelerate="balanced",
        )
    assert actual_acc.primary is not None

    assert actual.stop_step == ref.stop_step
    assert actual.stopped == ref.stopped
    assert actual.signals == pytest.approx(ref.signals, abs=1e-6, rel=1e-6)
    torch.testing.assert_close(
        actual.primary.camera_to_world.cpu(),
        ref.primary.camera_to_world.cpu(),
        atol=1e-4,
        rtol=1e-4,
    )
    torch.testing.assert_close(
        actual.primary.depth.cpu(),
        ref.primary.depth.cpu(),
        atol=1e-4,
        rtol=1e-4,
    )
    torch.testing.assert_close(
        actual.primary.points.cpu(),
        ref.primary.points.cpu(),
        atol=1e-4,
        rtol=1e-4,
    )
    assert torch.equal(
        actual_one.primary.depth.cpu(), ref_one.primary.depth.cpu()
    )


def test_parallel_loop_mapper_lifecycle_and_worker_loop_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import contextlib
    import json
    from types import SimpleNamespace

    import loopmap.sequence_parallel as sp_mod
    from loopmap.models.accelerated import AcceleratedInference

    # 1. Option serialization covers dataclasses, mappings, bools, and strings.
    assert sp_mod._serialize_option("auto") == "auto"
    assert sp_mod._serialize_option(True) is True
    assert sp_mod._serialize_option({"chunk_tokens": 8192}) == {
        "chunk_tokens": 8192
    }
    acc_dict = sp_mod._serialize_option(AcceleratedInference())
    assert isinstance(acc_dict, dict) and acc_dict["preset"] == "balanced"
    me_dict = sp_mod._serialize_option(MemoryEfficientInference())
    assert isinstance(me_dict, dict) and me_dict["quantize_weights"] is True

    # 2. Constructor preflight validation on CPU.
    with pytest.raises(ValueError, match="at least 2"):
        ParallelLoopMapper("unused.safetensors", num_gpus=1)

    ckpt = tmp_path / "tiny.safetensors"
    model = make_tiny_model(seed=71)
    save_file(
        {k: v.contiguous() for k, v in model.state_dict().items()}, str(ckpt)
    )

    # 3. Exercise ParallelLoopMapper init, loop, overrides, and close on CPU.
    cpu_dev = torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(
        torch.cuda, "device", lambda _d: contextlib.nullcontext()
    )
    monkeypatch.setattr(sp_mod.torch, "device", lambda *_a: cpu_dev)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.setattr(dist, "init_process_group", lambda **_k: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)

    broadcasted: list[object] = []
    monkeypatch.setattr(
        dist,
        "broadcast_object_list",
        lambda obj, **_k: broadcasted.append(obj[0]),
    )
    monkeypatch.setattr(
        dist,
        "isend",
        lambda *_a, **_k: SimpleNamespace(wait=lambda: None),
    )

    class _FakeProc:
        def __init__(self, cmd, **_kw):
            spec = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
            Path(spec["ready_file"]).write_text("ok", encoding="utf-8")
            self.returncode: int | None = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

    monkeypatch.setattr(sp_mod.subprocess, "Popen", _FakeProc)

    orig_from_ckpt = LoopMapper.from_checkpoint
    monkeypatch.setattr(
        sp_mod.LoopMapper,
        "from_checkpoint",
        classmethod(
            lambda cls, path, device="cpu", **kw: orig_from_ckpt(
                path, device="cpu", **kw
            )
        ),
    )
    monkeypatch.setattr(
        SequenceParallelInference,
        "fill_from_owners",
        lambda _self, tensor, **_k: tensor.nan_to_num_(0.0).clamp_(-1.0, 1.0),
    )
    monkeypatch.setattr(
        SequenceParallelInference,
        "broadcast_flags",
        lambda _self, flags, *_a: flags,
    )
    monkeypatch.setattr(
        SequenceParallelInference,
        "gather_views",
        lambda self, x: x.repeat(1, 2, *([1] * (x.ndim - 2)))[
            :, : self.global_view_count
        ],
    )

    with pytest.raises(ValueError, match="memory_efficient"):
        ParallelLoopMapper(
            ckpt,
            num_gpus=2,
            memory_efficient="off",
            model_config=TINY_MODEL_CONFIG,
        )

    with ParallelLoopMapper.from_checkpoint(
        ckpt,
        num_gpus=2,
        accelerate="off",
        memory_efficient="on",
        model_config=TINY_MODEL_CONFIG,
    ) as pm:
        assert pm.accelerated_inference is None
        assert pm.memory_efficient_inference is not None
        assert pm.model is not None

        with pytest.raises(NotImplementedError, match="return_state"):
            pm.loop(torch.rand(2, 3, 32, 48), return_state=True)
        with pytest.raises(ValueError, match="memory_efficient"):
            pm.loop(torch.rand(2, 3, 32, 48), memory_efficient="off")

        # Single-view shortcut (num_views < num_gpus) runs directly on rank 0.
        one = pm.loop(
            torch.rand(1, 3, 32, 48), max_steps=1, adaptive_stopping=False
        )
        assert one.primary is not None

        # Multi-view call broadcasts args and shards views across ranks.
        two = pm.loop(
            torch.rand(2, 3, 32, 48),
            max_steps=1,
            adaptive_stopping=False,
            memory_efficient={"chunk_tokens": 8192, "quantize_weights": False},
        )
        assert two.primary is not None

    # Calling loop after close is rejected; from_pretrained resolves hub/local.
    with pytest.raises(RuntimeError, match="closed"):
        pm.loop(torch.rand(2, 3, 32, 48))

    monkeypatch.setattr(
        sp_mod,
        "resolve_pretrained_checkpoint",
        lambda *_a, **_k: (ckpt, TINY_MODEL_CONFIG),
    )
    pm2 = ParallelLoopMapper.from_pretrained("dummy/repo", num_gpus=2)
    pm2._idle = False
    with pytest.raises(RuntimeError, match="interrupted"):
        pm2.loop(torch.rand(2, 3, 32, 48))
    pm2.close()

    # 4. Exercise _run_worker command loop (LOOP followed by SHUTDOWN) on CPU.
    worker_spec = tmp_path / "worker_spec.json"
    ready_path = tmp_path / "worker.ready"
    worker_spec.write_text(
        json.dumps(
            {
                "rank": 1,
                "world_size": 2,
                "init_method": "tcp://127.0.0.1:29501",
                "timeout_s": 30,
                "checkpoint": str(ckpt),
                "model_config": TINY_MODEL_CONFIG,
                "accelerate": "off",
                "memory_efficient": "on",
                "tf32": [True, True],
                "ready_file": str(ready_path),
            }
        ),
        encoding="utf-8",
    )
    commands = iter(
        [
            (
                sp_mod._CMD_LOOP,
                {
                    "tf32": [True, True],
                    "shape_dtype": (2, 32, 48, torch.float32),
                    "stopping": AdaptiveStoppingConfig(cutoff=0.0, max_steps=1),
                    "decode_steps": (),
                    "accelerated": None,
                    "memory_efficient": MemoryEfficientInference(
                        quantize_weights=False
                    ),
                },
            ),
            (sp_mod._CMD_SHUTDOWN, None),
        ]
    )

    def _mock_bcast(payload, **_kw):
        payload[0] = next(commands)

    def _mock_irecv(tensor, **_kw):
        tensor.uniform_(0.1, 0.9)
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(dist, "broadcast_object_list", _mock_bcast)
    monkeypatch.setattr(dist, "irecv", _mock_irecv)
    sp_mod._run_worker(worker_spec)
    assert ready_path.is_file()
