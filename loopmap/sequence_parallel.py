# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Single-host multi-GPU sequence-parallel inference runner for LoopMap.

Use :class:`ParallelLoopMapper` when running from a single Python process
on a multi-GPU machine (or via ``--num-gpus P`` in the CLIs). Workers are
launched as ``python -m loopmap.sequence_parallel`` subprocesses so callers do
not need ``if __name__ == "__main__":`` guards and interactive/notebook
sessions work out of the box. For ``torchrun`` or caller-managed process
groups, use ``LoopMapper.loop(..., sequence_parallel=True)`` directly.
"""

from __future__ import annotations

import atexit
import ctypes
import dataclasses
import datetime
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor

from loopmap.inference import (
    LoopMapper,
    LoopResult,
    StoppingOptions,
    _stopping_config,
    _validate_images,
)
from loopmap.models.accelerated import AccelerateOptions
from loopmap.models.adaptive_stopping import (
    positive_int,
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
    resolve_memory_efficient,
)
from loopmap.models.sequence_parallel_inference import (
    SequenceParallelInference,
    split_views,
)

_CMD_SHUTDOWN = 0
_CMD_LOOP = 1


def _set_pdeathsig() -> None:
    if sys.platform != "linux":
        return
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG = 1
    except OSError:
        pass


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _run_worker(spec_path: Path) -> None:
    _set_pdeathsig()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    rank = int(spec["rank"])
    world_size = int(spec["world_size"])
    ready_file = Path(spec["ready_file"])
    torch.backends.cuda.matmul.allow_tf32 = bool(spec["tf32"][0])
    torch.backends.cudnn.allow_tf32 = bool(spec["tf32"][1])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    mapper = LoopMapper.from_checkpoint(
        spec["checkpoint"],
        device=device,
        accelerate="off",
        memory_efficient=MemoryEfficientInference.from_mapping(
            spec["memory_efficient"]
        ),
        model_config=spec["model_config"],
    )
    ready_file.write_text("ok", encoding="utf-8")
    dist.init_process_group(
        backend="nccl",
        init_method=spec["init_method"],
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=int(spec["timeout_s"])),
    )
    try:
        while True:
            payload: list[Any] = [None]
            dist.broadcast_object_list(payload, src=0)
            command, args = payload[0]
            if command == _CMD_SHUTDOWN:
                break
            if command != _CMD_LOOP:
                raise RuntimeError(f"Unknown worker command: {command!r}")
            num_views, height, width, dtype = args["shape_dtype"]
            view_counts = split_views(num_views, world_size)
            local_images = torch.empty(
                (view_counts[rank], 3, height, width),
                dtype=dtype,
                device=device,
            )
            for work in dist.batch_isend_irecv(
                [dist.P2POp(dist.irecv, local_images, 0)]
            ):
                work.wait()
            sp = SequenceParallelInference(rank=rank, view_counts=view_counts)
            mapper.model.sequence_parallel_inference = sp
            try:
                with torch.inference_mode():
                    mapper.model(
                        local_images.unsqueeze(0),
                        args["stopping"],
                        args["decode_steps"],
                    )
            finally:
                mapper.model.sequence_parallel_inference = None
                del local_images
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class ParallelLoopMapper:
    """Run ``LoopMapper.loop`` across ``num_gpus`` CUDA GPUs on one host.

    Rank 0 stays in this process (``cuda:0``) and spawns ranks ``1..P-1`` on
    ``cuda:1..cuda:(P-1)`` using the process's existing ``CUDA_VISIBLE_DEVICES``
    mapping. Every view's encoding, frame attention, MLP, and dense depth
    decoding run in parallel across GPUs; global attention, register attention,
    the camera head, and adaptive stopping synchronize to match ``P = 1``.

    Use as a context manager (or call :meth:`close`) to release worker GPUs.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        num_gpus: int,
        memory_efficient: MemoryOptions = "on",
        model_config: Mapping[str, Any] | None = None,
        timeout_s: int = 3600,
    ) -> None:
        num_gpus = positive_int(num_gpus, "num_gpus")
        if num_gpus < 2:
            raise ValueError("num_gpus must be at least 2.")
        timeout_s = positive_int(timeout_s, "timeout_s")
        if not torch.cuda.is_available():
            raise RuntimeError("ParallelLoopMapper requires CUDA GPUs.")
        available = torch.cuda.device_count()
        if available < num_gpus:
            raise ValueError(
                f"requested num_gpus={num_gpus}, but only {available} CUDA "
                "device(s) are visible."
            )
        if dist.is_initialized():
            raise RuntimeError(
                "torch.distributed is already initialized; call "
                "LoopMapper.loop(..., sequence_parallel=True) directly."
            )

        self.num_gpus = num_gpus
        self.device = torch.device("cuda", 0)
        resolved_me = resolve_memory_efficient(
            "on" if memory_efficient is None else memory_efficient,
            device=self.device,
            sequence_parallel=True,
        )
        if resolved_me is None:
            raise ValueError(
                "ParallelLoopMapper requires memory_efficient to be enabled."
            )
        self.memory_efficient = resolved_me
        self._closed = False
        self._workers: list[subprocess.Popen[bytes]] = []
        self._idle = True
        self._tempdir = tempfile.TemporaryDirectory(prefix="loopmap-sp-")

        port = _find_free_port()
        init_method = f"tcp://127.0.0.1:{port}"
        tf32 = [
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(torch.backends.cudnn.allow_tf32),
        ]
        checkpoint_str = str(Path(checkpoint).expanduser())
        config_dict = None if model_config is None else dict(model_config)
        me_dict = dataclasses.asdict(self.memory_efficient)
        ready_files: list[Path] = []
        env = dict(os.environ)
        repo_root = str(Path(__file__).resolve().parents[1])
        existing_py = env.get("PYTHONPATH", "")
        if repo_root not in existing_py.split(os.pathsep):
            env["PYTHONPATH"] = (
                f"{repo_root}{os.pathsep}{existing_py}"
                if existing_py
                else repo_root
            )

        for rank in range(1, num_gpus):
            spec_path = Path(self._tempdir.name) / f"rank{rank}.json"
            ready_file = Path(self._tempdir.name) / f"rank{rank}.ready"
            ready_files.append(ready_file)
            spec_path.write_text(
                json.dumps(
                    {
                        "rank": rank,
                        "world_size": num_gpus,
                        "init_method": init_method,
                        "timeout_s": timeout_s,
                        "checkpoint": checkpoint_str,
                        "model_config": config_dict,
                        "memory_efficient": me_dict,
                        "tf32": tf32,
                        "ready_file": str(ready_file),
                    }
                ),
                encoding="utf-8",
            )
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "loopmap._sp_worker",
                    "--worker-spec",
                    str(spec_path),
                ],
                env=env,
            )
            self._workers.append(worker)

        try:
            torch.cuda.set_device(self.device)
            self._mapper = LoopMapper.from_checkpoint(
                checkpoint_str,
                device=self.device,
                accelerate="off",
                memory_efficient=self.memory_efficient,
                model_config=config_dict,
            )
            deadline = time.monotonic() + timeout_s
            while not all(path.exists() for path in ready_files):
                self._check_workers_alive()
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        "Timed out waiting for sequence-parallel workers to "
                        "load the checkpoint."
                    )
                time.sleep(0.1)
            dist.init_process_group(
                backend="nccl",
                init_method=init_method,
                rank=0,
                world_size=num_gpus,
                timeout=datetime.timedelta(seconds=timeout_s),
            )
        except Exception:
            self._idle = False
            self.close()
            raise
        atexit.register(self.close)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        num_gpus: int,
        memory_efficient: MemoryOptions = "on",
        model_config: Mapping[str, Any] | None = None,
        timeout_s: int = 3600,
    ) -> ParallelLoopMapper:
        return cls(
            checkpoint,
            num_gpus=num_gpus,
            memory_efficient=memory_efficient,
            model_config=model_config,
            timeout_s=timeout_s,
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_HUB_REPO_ID,
        *,
        num_gpus: int,
        memory_efficient: MemoryOptions = "on",
        filename: str = DEFAULT_CHECKPOINT_FILENAME,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        model_config: Mapping[str, Any] | None = None,
        timeout_s: int = 3600,
    ) -> ParallelLoopMapper:
        """Load a ParallelLoopMapper from Hugging Face Hub or a local path."""
        checkpoint_path, resolved_config = resolve_pretrained_checkpoint(
            pretrained_model_name_or_path,
            filename=filename,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        merged_config: dict[str, Any] = {}
        if resolved_config is not None:
            merged_config.update(resolved_config)
        if model_config is not None:
            merged_config.update(model_config)
        return cls(
            checkpoint_path,
            num_gpus=num_gpus,
            memory_efficient=memory_efficient,
            model_config=merged_config or None,
            timeout_s=timeout_s,
        )

    @property
    def accelerated_inference(self):
        return None

    @property
    def memory_efficient_inference(self) -> MemoryEfficientInference:
        return self.memory_efficient

    @property
    def model(self):
        return self._mapper.model

    def __enter__(self) -> ParallelLoopMapper:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _check_workers_alive(self) -> None:
        for rank, worker in enumerate(self._workers, start=1):
            code = worker.poll()
            if code is not None:
                raise RuntimeError(
                    f"sequence-parallel worker rank {rank} exited "
                    f"unexpectedly with code {code}."
                )

    @torch.inference_mode()
    def loop(
        self,
        images: Tensor | None = None,
        *,
        max_steps: int | None = None,
        decode_steps: Sequence[int] | None = None,
        adaptive_stopping: StoppingOptions | None = None,
        accelerate: AccelerateOptions | None = None,
        memory_efficient: MemoryOptions | None = None,
        resume=None,
        return_state: bool = False,
    ) -> LoopResult:
        """Run the refinement loop across all ``num_gpus`` GPUs."""
        if self._closed:
            raise RuntimeError("ParallelLoopMapper is already closed.")
        if accelerate not in (None, False, "auto", "off"):
            raise ValueError(
                "ParallelLoopMapper uses multi-GPU sequence parallelism; "
                "accelerate must be 'auto' or 'off'."
            )
        if memory_efficient is not None:
            requested_me = resolve_memory_efficient(
                memory_efficient, device=self.device, sequence_parallel=True
            )
            if requested_me != self.memory_efficient:
                raise ValueError(
                    "ParallelLoopMapper configures memory_efficient at "
                    "construction across spawned workers."
                )
        if resume is not None or return_state:
            raise NotImplementedError(
                "ParallelLoopMapper does not support return_state/resume "
                "across spawned workers; use torchrun with "
                "LoopMapper.loop(..., sequence_parallel=True) for stateful "
                "distributed runs."
            )
        self._check_workers_alive()
        images = _validate_images(images)
        config = _stopping_config(adaptive_stopping, max_steps)
        decode = validated_decode_steps(decode_steps or (), config.max_steps)
        num_views, _, height, width = images.shape

        # Fewer views than GPUs: run directly on rank 0 without waking workers.
        if num_views < self.num_gpus:
            return self._mapper.loop(
                images,
                max_steps=config.max_steps,
                decode_steps=decode,
                adaptive_stopping=config,
            )

        view_counts = split_views(num_views, self.num_gpus)
        sp = SequenceParallelInference(rank=0, view_counts=view_counts)
        self._idle = False
        try:
            args = {
                "shape_dtype": (num_views, height, width, images.dtype),
                "stopping": config,
                "decode_steps": decode,
            }
            dist.broadcast_object_list([(_CMD_LOOP, args)], src=0)
            offset = view_counts[0]
            shards = []
            ops = []
            for rank, count in enumerate(view_counts[1:], start=1):
                shard = (
                    images[offset : offset + count]
                    .to(self.device, non_blocking=True)
                    .contiguous()
                )
                shards.append(shard)
                ops.append(dist.P2POp(dist.isend, shard, rank))
                offset += count
            for work in dist.batch_isend_irecv(ops):
                work.wait()
            del shards, ops
            local_images = (
                images[: view_counts[0]]
                .to(self.device, non_blocking=True)
                .contiguous()
            )
            self._mapper.model.sequence_parallel_inference = sp
            try:
                output = self._mapper.model(
                    local_images.unsqueeze(0), config, decode
                )
            finally:
                self._mapper.model.sequence_parallel_inference = None
            result = self._mapper._build_loop_result(
                output, config, decode, state=None
            )
            self._idle = True
            return result
        except Exception:
            self._idle = False
            raise

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with suppress(Exception):
            if self._idle and dist.is_initialized():
                dist.broadcast_object_list([(_CMD_SHUTDOWN, None)], src=0)
        for worker in self._workers:
            with suppress(subprocess.TimeoutExpired):
                worker.wait(timeout=30 if self._idle else 1)
            if worker.poll() is None:
                worker.terminate()
                with suppress(subprocess.TimeoutExpired):
                    worker.wait(timeout=5)
                if worker.poll() is None:
                    worker.kill()
        if dist.is_initialized():
            with suppress(Exception):
                dist.destroy_process_group()
        with suppress(Exception):
            self._tempdir.cleanup()
