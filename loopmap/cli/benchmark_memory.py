# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Measure LoopMap runtime and peak accelerator memory on synthetic images.

Supports CUDA (NVIDIA / AMD ROCm), Intel XPU, Apple Silicon MPS, Apple MLX,
and CPU. Writes one JSON record per measured frame count and stops at the
first OOM; host input memory is reported separately.
"""

import argparse
import gc
import json
import time
from contextlib import ExitStack
from pathlib import Path

import torch

from loopmap.cli._arguments import (
    add_schedule_arguments,
    patch_multiple,
    positive_int,
    resolve_cli_memory_option,
    validate_device,
    validate_num_gpus,
)
from loopmap.inference import LoopMapper
from loopmap.models._device import (
    default_device,
    device_empty_cache,
    device_is_available,
    device_max_memory_allocated,
    device_memory_allocated,
    device_memory_reserved,
    device_name,
    device_reset_peak_memory_stats,
    device_synchronize,
    oom_error_types,
)
from loopmap.models.accelerated import AcceleratedInference
from loopmap.models.memory_efficient_inference import MemoryEfficientInference
from loopmap.sequence_parallel import ParallelLoopMapper

GIB = 1024**3


def _initialize_device(
    parser: argparse.ArgumentParser,
    dev_str: str,
    torch_dev: torch.device | None,
    *,
    tf32: bool,
) -> None:
    if torch_dev is not None and not device_is_available(torch_dev.type):
        parser.error(f"requested device {dev_str!r} is not available")
    if torch_dev is not None and torch_dev.type == "cuda":
        if tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.cuda.init()
        device_reset_peak_memory_stats(torch_dev)
    elif torch_dev is not None:
        device_reset_peak_memory_stats(torch_dev)
    else:
        import mlx.core as mx

        mx.reset_peak_memory()


def _runtime_fields(
    args: argparse.Namespace,
    local_frames: int,
    is_mlx: bool,
    torch_dev: torch.device | None,
    acc_cfg: AcceleratedInference | None,
    mem_cfg: MemoryEfficientInference | None,
) -> dict[str, str | bool | dict[str, bool]]:
    return {
        "accelerate": acc_cfg.preset if acc_cfg is not None else "off",
        "accelerate_backend": (
            "mlx"
            if is_mlx and acc_cfg is not None
            else (acc_cfg.backend if acc_cfg is not None else "off")
        ),
        "memory_efficient": mem_cfg is not None,
        "quantize_weights": bool(
            mem_cfg is not None and mem_cfg.quantize_weights
        ),
        "offload": (
            mem_cfg is not None
            and mem_cfg.offloads(
                local_frames * (args.height // 16) * (args.width // 16)
            )
        ),
        "tf32": (
            {
                "matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn": bool(torch.backends.cudnn.allow_tf32),
            }
            if torch_dev is not None and torch_dev.type == "cuda"
            else {"matmul": False, "cudnn": False}
        ),
    }


def _mlx_memory_stats() -> tuple[float, float, float]:
    import mlx.core as mx

    active = mx.get_active_memory() / GIB
    peak = mx.get_peak_memory() / GIB
    cache = mx.get_cache_memory() / GIB
    return active, peak, max(peak, active + cache)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--frames", type=positive_int, nargs="+", required=True)
    parser.add_argument("--iterations", type=positive_int, default=4)
    parser.add_argument("--height", type=patch_multiple, default=416)
    parser.add_argument("--width", type=patch_multiple, default=624)
    parser.add_argument(
        "--device",
        default=default_device(),
        help="target device (cuda, xpu, mps, mlx, cpu; default: auto)",
    )
    parser.add_argument(
        "--tf32",
        action="store_true",
        help="enable CUDA matmul and cuDNN TF32 (used for README timings)",
    )
    parser.add_argument(
        "--num-gpus",
        type=positive_int,
        default=1,
        help="sequence-parallel GPUs on this host (default: 1)",
    )
    add_schedule_arguments(parser)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint is not a regular file: {args.checkpoint}")
    try:
        dev_str = validate_device(args.device)
        validate_num_gpus(args.num_gpus, dev_str)
    except ValueError as error:
        parser.error(str(error))

    is_mlx = dev_str == "mlx"
    torch_dev = None if is_mlx else torch.device(dev_str)
    _initialize_device(parser, dev_str, torch_dev, tf32=args.tf32)

    mem_opt = resolve_cli_memory_option(args)
    with ExitStack() as stack:
        try:
            if args.num_gpus > 1:
                assert torch_dev is not None
                mapper = stack.enter_context(
                    ParallelLoopMapper.from_checkpoint(
                        args.checkpoint,
                        num_gpus=args.num_gpus,
                        device_type=torch_dev.type,
                        accelerate=args.accelerate,
                        memory_efficient=mem_opt,
                    )
                )
            else:
                mapper = LoopMapper.from_checkpoint(
                    args.checkpoint,
                    device=dev_str,
                    accelerate=args.accelerate,
                    memory_efficient=mem_opt,
                )
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))

        if is_mlx:
            weights_gib, load_peak_gib, load_reserved_gib = _mlx_memory_stats()
            hw_name = "Apple Silicon MLX"
        else:
            assert torch_dev is not None
            device_synchronize(torch_dev)
            weights_gib = device_memory_allocated(torch_dev) / GIB
            load_peak_gib = device_max_memory_allocated(torch_dev) / GIB
            load_reserved_gib = device_memory_reserved(torch_dev) / GIB
            hw_name = device_name(torch_dev)

        # Warm up before timing, without changing the per-count baseline.
        mapper.loop(
            torch.rand(
                max(2, args.num_gpus),
                3,
                args.height,
                args.width,
                dtype=torch.float32,
                device="cpu",
            ),
            max_steps=2,
            adaptive_stopping=False,
        )
        if not is_mlx and torch_dev is not None:
            device_synchronize(torch_dev)

        acc_cfg = getattr(mapper, "accelerated_inference", None)
        mem_cfg = getattr(mapper, "memory_efficient_inference", None)
        oom_exc = oom_error_types()
        for frames in args.frames:
            gc.collect()
            if is_mlx:
                import mlx.core as mx

                mx.clear_cache()
                mx.reset_peak_memory()
            elif torch_dev is not None:
                device_empty_cache(torch_dev)
                device_reset_peak_memory_stats(torch_dev)

            local_frames = (
                frames
                if frames < args.num_gpus
                else (frames + args.num_gpus - 1) // args.num_gpus
            )
            record = {
                "frames": frames,
                "size_hw": [args.height, args.width],
                "iterations": args.iterations,
                "num_gpus": args.num_gpus,
                "device": dev_str,
                **_runtime_fields(
                    args, local_frames, is_mlx, torch_dev, acc_cfg, mem_cfg
                ),
                "gpu": hw_name,
                "weights_gib": round(weights_gib, 2),
                "load_peak_allocated_gib": round(load_peak_gib, 2),
                "load_peak_reserved_gib": round(load_reserved_gib, 2),
                "host_input_gib": round(
                    frames * 3 * args.height * args.width * 4 / GIB, 2
                ),
            }
            images = torch.rand(
                frames,
                3,
                args.height,
                args.width,
                dtype=torch.float32,
                device="cpu",
            )
            result = None
            try:
                started = time.perf_counter()
                result = mapper.loop(
                    images,
                    max_steps=args.iterations,
                    adaptive_stopping=False,
                )
                if not is_mlx and torch_dev is not None:
                    device_synchronize(torch_dev)
                record["seconds"] = round(time.perf_counter() - started, 1)
                record["status"] = "ok"
            except oom_exc:
                record["status"] = "OOM"

            if is_mlx:
                _, peak_gib, res_gib = _mlx_memory_stats()
                record["peak_allocated_gib"] = round(
                    max(peak_gib, load_peak_gib), 2
                )
                record["peak_reserved_gib"] = round(
                    max(res_gib, load_reserved_gib), 2
                )
            else:
                assert torch_dev is not None
                record["peak_allocated_gib"] = round(
                    max(
                        device_max_memory_allocated(torch_dev) / GIB,
                        load_peak_gib,
                    ),
                    2,
                )
                record["peak_reserved_gib"] = round(
                    max(
                        device_memory_reserved(torch_dev) / GIB,
                        load_reserved_gib,
                    ),
                    2,
                )
            del result, images
            print(json.dumps(record), flush=True)
            if record["status"] == "OOM":
                break


if __name__ == "__main__":
    main()
