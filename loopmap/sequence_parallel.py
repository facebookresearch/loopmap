# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Single-command multi-GPU sequence-parallel inference on one host.

``ParallelLoopMapper`` spawns ``P - 1`` background worker processes on GPUs
``1..P-1`` while the caller's process acts as rank 0 on GPU ``0`` and returns
ordinary :class:`~loopmap.inference.LoopResult` values. Callers already running
under ``torchrun`` can use ``LoopMapper.loop(..., sequence_parallel=True)``
instead.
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
import threading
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
from loopmap.models._device import (
    device_context,
    device_count,
    device_is_available,
    distributed_backend_for_device,
    is_xpu_available,
    set_device,
)
from loopmap.models.accelerated import (
    AcceleratedInference,
    AccelerateOptions,
    resolve_accelerated,
)
from loopmap.models.accelerated.config import (
    _device_supports_triton_backend,
    triton_is_usable,
)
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
from loopmap.models.weight_quantization import has_w8a16_weights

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


def _serialize_option(option: Any) -> Any:
    if dataclasses.is_dataclass(option):
        return dataclasses.asdict(option)
    if isinstance(option, Mapping):
        return dict(option)
    return option


def _resolve_parallel_device_type(
    device_type: str | None, num_gpus: int
) -> str:
    if device_type is None:
        if torch.cuda.is_available():
            device_type = "cuda"
        elif is_xpu_available():
            device_type = "xpu"
        else:
            device_type = "cuda"
    device_type = device_type.split(":", 1)[0].strip().lower()
    if device_type not in ("cuda", "xpu"):
        raise ValueError(
            f"ParallelLoopMapper requires 'cuda' or 'xpu' devices, "
            f"got {device_type!r}."
        )
    if not device_is_available(device_type):
        label = "CUDA" if device_type == "cuda" else "Intel XPU"
        raise RuntimeError(f"ParallelLoopMapper requires {label} GPUs.")
    available = device_count(device_type)
    if available < num_gpus:
        label = "CUDA" if device_type == "cuda" else "XPU"
        raise ValueError(
            f"requested num_gpus={num_gpus}, but only {available} {label} "
            "device(s) are visible."
        )
    return device_type


def _resolve_worker_acceleration(
    accelerate: AccelerateOptions, device_type: str, num_gpus: int
) -> AccelerateOptions:
    eff_acc_opt: AccelerateOptions = accelerate
    if accelerate == "auto":
        all_triton = all(
            _device_supports_triton_backend(torch.device(device_type, r))
            and triton_is_usable(torch.device(device_type, r))
            for r in range(num_gpus)
        )
        if not all_triton:
            eff_acc_opt = dataclasses.replace(
                AcceleratedInference.from_preset(  # type: ignore[arg-type]
                    "balanced",
                ),
                backend="pytorch",
            )
    else:
        from types import SimpleNamespace

        probe_model = SimpleNamespace(
            embed_dim=1024,
            aggregator=SimpleNamespace(
                inter_frame_blocks=(
                    SimpleNamespace(attn=SimpleNamespace(num_heads=16)),
                )
            ),
        )
        for r in range(num_gpus):
            resolve_accelerated(
                accelerate,
                model=probe_model,  # type: ignore[arg-type]
                device=torch.device(device_type, r),
                sequence_parallel=True,
            )
    return eff_acc_opt


def _run_worker(spec_path: Path) -> None:
    _set_pdeathsig()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    rank = int(spec["rank"])
    world_size = int(spec["world_size"])
    ready_file = Path(spec["ready_file"])
    device_type = str(spec.get("device_type", "cuda"))
    if device_type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(spec["tf32"][0])
        torch.backends.cudnn.allow_tf32 = bool(spec["tf32"][1])
    device = torch.device(device_type, rank)
    set_device(device)
    mapper = LoopMapper.from_checkpoint(
        spec["checkpoint"],
        device=device,
        accelerate=spec["accelerate"],
        memory_efficient=spec["memory_efficient"],
        model_config=spec["model_config"],
    )
    resolved_acc, resolved_mem = mapper._resolve_schedules(
        accelerate=spec["accelerate"],
        memory_efficient=spec["memory_efficient"],
        sequence_parallel=True,
    )
    if resolved_mem is None:
        resolved_mem = MemoryEfficientInference.from_preset("on")
    worker_w8 = has_w8a16_weights(mapper.model)
    if resolved_mem.quantize_weights != worker_w8:
        resolved_mem = dataclasses.replace(
            resolved_mem, quantize_weights=worker_w8
        )
    mapper.model.accelerated_inference = resolved_acc
    mapper.model.memory_efficient_inference = resolved_mem
    ready_file.write_text("ok", encoding="utf-8")
    dist.init_process_group(
        backend=distributed_backend_for_device(device_type),
        init_method=spec["init_method"],
        rank=rank,
        world_size=world_size,
        timeout=datetime.timedelta(seconds=int(spec["timeout_s"])),
    )
    try:
        with device_context(device):
            while True:
                payload: list[Any] = [None]
                dist.broadcast_object_list(payload, src=0, device=device)
                command, args = payload[0]
                if command == _CMD_SHUTDOWN:
                    break
                if command != _CMD_LOOP:
                    raise RuntimeError(f"Unknown worker command: {command!r}")
                if device_type == "cuda":
                    tf32 = args["tf32"]
                    torch.backends.cuda.matmul.allow_tf32 = bool(tf32[0])
                    torch.backends.cudnn.allow_tf32 = bool(tf32[1])
                num_views, height, width, dtype = args["shape_dtype"]
                view_counts = split_views(num_views, world_size)
                local_images = torch.empty(
                    (view_counts[rank], 3, height, width),
                    dtype=dtype,
                    device=device,
                )
                work = dist.irecv(local_images, src=0)
                work.wait()
                sp = SequenceParallelInference(
                    rank=rank, view_counts=view_counts
                )
                prev_acc = mapper.model.accelerated_inference
                prev_me = mapper.model.memory_efficient_inference
                mapper.model.accelerated_inference = args["accelerated"]
                mapper.model.memory_efficient_inference = args[
                    "memory_efficient"
                ]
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
                    mapper.model.accelerated_inference = prev_acc
                    mapper.model.memory_efficient_inference = prev_me
                    del local_images
    finally:
        if dist.is_initialized():
            with suppress(Exception):
                dist.destroy_process_group()


class ParallelLoopMapper:
    """Run ``LoopMapper.loop`` across ``num_gpus`` CUDA GPUs on one host.

    Rank 0 stays in this process (``cuda:0``) and spawns ranks ``1..P-1`` on
    ``cuda:1..cuda:(P-1)`` using the process's existing ``CUDA_VISIBLE_DEVICES``
    mapping. Every view's encoding, frame attention, MLP, and dense depth
    decoding run in parallel across GPUs; global attention, register attention,
    the camera head, and adaptive stopping synchronize across ranks.

    By default ``accelerate="auto"`` and ``memory_efficient="auto"`` enable
    accelerated multi-GPU inference and chunked memory across all ``num_gpus``
    devices. Use as a context manager (or call :meth:`close`) to release worker
    GPUs.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        *,
        num_gpus: int,
        device_type: str | None = None,
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
        model_config: Mapping[str, Any] | None = None,
        timeout_s: int = 3600,
    ) -> None:
        num_gpus = positive_int(num_gpus, "num_gpus")
        if num_gpus < 2:
            raise ValueError("num_gpus must be at least 2.")
        timeout_s = positive_int(timeout_s, "timeout_s")
        device_type = _resolve_parallel_device_type(device_type, num_gpus)
        if dist.is_initialized():
            raise RuntimeError(
                "torch.distributed is already initialized; call "
                "LoopMapper.loop(..., sequence_parallel=True) directly."
            )
        if memory_efficient is False or memory_efficient == "off":
            raise ValueError(
                "ParallelLoopMapper requires memory_efficient to be enabled."
            )

        self.num_gpus = num_gpus
        self.device_type = device_type
        self.device = torch.device(device_type, 0)
        eff_me_opt: MemoryOptions = (
            "auto" if memory_efficient is None else memory_efficient
        )
        # Validate schedule options across all target GPUs before spawning
        # worker processes, and resolve "auto" acceleration to a backend every
        # rank supports on heterogeneous hosts.
        eff_acc_opt = _resolve_worker_acceleration(
            accelerate, device_type, num_gpus
        )
        pre_mem = resolve_memory_efficient(
            eff_me_opt,
            device=self.device,
            accelerated=None,
            sequence_parallel=True,
        )
        if pre_mem is None:
            raise ValueError(
                "ParallelLoopMapper requires memory_efficient to be enabled."
            )

        self._accelerate_option: AccelerateOptions = eff_acc_opt
        self._memory_option: MemoryOptions = eff_me_opt
        self._closed = False
        self._workers: list[subprocess.Popen[bytes]] = []
        self._idle = True
        self._call_lock = threading.Lock()
        self._tempdir = tempfile.TemporaryDirectory(prefix="loopmap-sp-")

        port = _find_free_port()
        init_method = f"tcp://127.0.0.1:{port}"
        tf32 = (
            [
                bool(torch.backends.cuda.matmul.allow_tf32),
                bool(torch.backends.cudnn.allow_tf32),
            ]
            if device_type == "cuda"
            else [False, False]
        )
        checkpoint_str = str(Path(checkpoint).expanduser())
        config_dict = None if model_config is None else dict(model_config)
        acc_serialized = _serialize_option(eff_acc_opt)
        me_serialized = _serialize_option(eff_me_opt)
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
                        "device_type": device_type,
                        "init_method": init_method,
                        "timeout_s": timeout_s,
                        "checkpoint": checkpoint_str,
                        "model_config": config_dict,
                        "accelerate": acc_serialized,
                        "memory_efficient": me_serialized,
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
            set_device(self.device)
            self._mapper = LoopMapper.from_checkpoint(
                checkpoint_str,
                device=self.device,
                accelerate=eff_acc_opt,
                memory_efficient=eff_me_opt,
                model_config=config_dict,
            )
            resolved_acc, resolved_mem = self._mapper._resolve_schedules(
                accelerate=eff_acc_opt,
                memory_efficient=eff_me_opt,
                sequence_parallel=True,
            )
            if resolved_mem is None:
                raise ValueError(
                    "ParallelLoopMapper requires memory_efficient to be "
                    "enabled."
                )
            actual_w8 = has_w8a16_weights(self._mapper.model)
            if resolved_mem.quantize_weights != actual_w8:
                resolved_mem = dataclasses.replace(
                    resolved_mem, quantize_weights=actual_w8
                )
            self.accelerated: AcceleratedInference | None = resolved_acc
            self.memory_efficient: MemoryEfficientInference = resolved_mem
            self._mapper.model.accelerated_inference = resolved_acc
            self._mapper.model.memory_efficient_inference = resolved_mem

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
                backend=distributed_backend_for_device(device_type),
                init_method=init_method,
                rank=0,
                world_size=num_gpus,
                timeout=datetime.timedelta(seconds=timeout_s),
            )
        except BaseException:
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
        device_type: str | None = None,
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
        model_config: Mapping[str, Any] | None = None,
        timeout_s: int = 3600,
    ) -> ParallelLoopMapper:
        return cls(
            checkpoint,
            num_gpus=num_gpus,
            device_type=device_type,
            accelerate=accelerate,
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
        device_type: str | None = None,
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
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
            device_type=device_type,
            accelerate=accelerate,
            memory_efficient=memory_efficient,
            model_config=merged_config or None,
            timeout_s=timeout_s,
        )

    @property
    def accelerated_inference(self) -> AcceleratedInference | None:
        return self.accelerated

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
        with self._call_lock:
            if self._closed:
                raise RuntimeError("ParallelLoopMapper is already closed.")
            if not self._idle:
                raise RuntimeError(
                    "ParallelLoopMapper had an interrupted or failed call; "
                    "close and recreate it."
                )
            if resume is not None or return_state:
                raise NotImplementedError(
                    "ParallelLoopMapper does not support return_state/resume "
                    "across spawned workers; use torchrun with "
                    "LoopMapper.loop(..., sequence_parallel=True) for stateful "
                    "distributed runs."
                )
            if memory_efficient is False or memory_efficient == "off":
                raise ValueError(
                    "ParallelLoopMapper requires memory_efficient to be "
                    "enabled."
                )

            active_acc = self.accelerated
            active_me = self.memory_efficient
            if accelerate is not None or memory_efficient is not None:
                if isinstance(memory_efficient, MemoryEfficientInference):
                    req_qw = memory_efficient.quantize_weights
                elif (
                    isinstance(memory_efficient, Mapping)
                    and "quantize_weights" in memory_efficient
                ):
                    req_qw = memory_efficient["quantize_weights"]
                else:
                    req_qw = None
                if (
                    req_qw is not None
                    and req_qw != self.memory_efficient.quantize_weights
                ):
                    raise ValueError(
                        "Cannot change quantize_weights in a per-call override "
                        "on ParallelLoopMapper; recreate it with the desired "
                        "memory_efficient setting."
                    )
                eff_acc_opt = (
                    self._accelerate_option
                    if (accelerate is None or accelerate == "auto")
                    and self._accelerate_option == "off"
                    and accelerate == "auto"
                    else (
                        self._accelerate_option
                        if accelerate is None
                        else accelerate
                    )
                )
                if eff_acc_opt not in ("auto", "off", False):
                    for r in range(self.num_gpus):
                        resolve_accelerated(
                            eff_acc_opt,
                            model=self._mapper.model,
                            device=torch.device(self.device_type, r),
                            sequence_parallel=True,
                        )
                eff_me_opt = (
                    self._memory_option
                    if memory_efficient is None
                    else memory_efficient
                )
                resolved_acc, resolved_me = self._mapper._resolve_schedules(
                    accelerate=eff_acc_opt,
                    memory_efficient=eff_me_opt,
                    sequence_parallel=True,
                )
                if resolved_me is None:
                    raise ValueError(
                        "ParallelLoopMapper requires memory_efficient to be "
                        "enabled."
                    )
                if (
                    resolved_me.quantize_weights
                    != self.memory_efficient.quantize_weights
                ):
                    resolved_me = dataclasses.replace(
                        resolved_me,
                        quantize_weights=self.memory_efficient.quantize_weights,
                    )
                active_acc = resolved_acc
                active_me = resolved_me

            self._check_workers_alive()
            images = _validate_images(images)
            config = _stopping_config(adaptive_stopping, max_steps)
            decode = validated_decode_steps(
                decode_steps or (), config.max_steps
            )
            num_views, _, height, width = images.shape

            # Fewer views than GPUs: run on rank 0 without waking workers.
            if num_views < self.num_gpus:
                return self._mapper.loop(
                    images,
                    max_steps=config.max_steps,
                    decode_steps=decode,
                    adaptive_stopping=config,
                    accelerate=accelerate,
                    memory_efficient=memory_efficient,
                )

            view_counts = split_views(num_views, self.num_gpus)
            sp = SequenceParallelInference(rank=0, view_counts=view_counts)
            self._idle = False
            prev_acc = self._mapper.model.accelerated_inference
            prev_me = self._mapper.model.memory_efficient_inference
            try:
                with device_context(self.device):
                    args = {
                        "shape_dtype": (
                            num_views,
                            height,
                            width,
                            images.dtype,
                        ),
                        "stopping": config,
                        "decode_steps": decode,
                        "accelerated": active_acc,
                        "memory_efficient": active_me,
                        "tf32": (
                            [
                                bool(torch.backends.cuda.matmul.allow_tf32),
                                bool(torch.backends.cudnn.allow_tf32),
                            ]
                            if self.device_type == "cuda"
                            else [False, False]
                        ),
                    }
                    dist.broadcast_object_list(
                        [(_CMD_LOOP, args)], src=0, device=self.device
                    )
                    offset = view_counts[0]
                    for rank, count in enumerate(view_counts[1:], start=1):
                        shard = (
                            images[offset : offset + count]
                            .to(self.device, non_blocking=True)
                            .contiguous()
                        )
                        work = dist.isend(shard, dst=rank)
                        work.wait()
                        del shard
                        offset += count
                    local_images = (
                        images[: view_counts[0]]
                        .to(self.device, non_blocking=True)
                        .contiguous()
                    )
                    self._mapper.model.accelerated_inference = active_acc
                    self._mapper.model.memory_efficient_inference = active_me
                    self._mapper.model.sequence_parallel_inference = sp
                    try:
                        output = self._mapper.model(
                            local_images.unsqueeze(0), config, decode
                        )
                    finally:
                        self._mapper.model.sequence_parallel_inference = None
                        self._mapper.model.accelerated_inference = prev_acc
                        self._mapper.model.memory_efficient_inference = prev_me
                    result = self._mapper._build_loop_result(
                        output, config, decode, state=None
                    )
                self._idle = True
                return result
            except BaseException:
                self._idle = False
                raise

    def _terminate_workers(self) -> None:
        for worker in self._workers:
            if worker.poll() is None:
                worker.terminate()
                with suppress(TimeoutError):
                    worker.wait(timeout=2)
            if worker.poll() is None:
                worker.kill()
                with suppress(Exception):
                    worker.wait(timeout=2)
        self._workers.clear()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        all_alive = all(worker.poll() is None for worker in self._workers)
        try:
            if self._idle and all_alive and dist.is_initialized():
                with suppress(Exception):
                    dist.broadcast_object_list(
                        [(_CMD_SHUTDOWN, None)], src=0, device=self.device
                    )
                for worker in self._workers:
                    if worker.poll() is None:
                        with suppress(TimeoutError, subprocess.TimeoutExpired):
                            worker.wait(timeout=5)
                with suppress(Exception):
                    dist.destroy_process_group()
                self._terminate_workers()
            else:
                # Failure path: terminate workers first so destroy_process_group
                # never hangs waiting on a peer stuck in an old collective.
                self._terminate_workers()
                if dist.is_initialized():
                    with suppress(Exception):
                        dist.destroy_process_group()
        finally:
            self._terminate_workers()
            with suppress(Exception):
                self._tempdir.cleanup()
