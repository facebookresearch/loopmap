# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Measure LoopMap runtime and peak PyTorch CUDA memory on synthetic images.

Writes one JSON record per measured frame count. The run stops at the first
CUDA OOM; host input memory is reported separately, not included in GPU peaks.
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
    validate_num_gpus,
)
from loopmap.inference import LoopMapper
from loopmap.sequence_parallel import ParallelLoopMapper

GIB = 1024**3


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--frames", type=positive_int, nargs="+", required=True)
    parser.add_argument("--iterations", type=positive_int, default=4)
    parser.add_argument("--height", type=patch_multiple, default=416)
    parser.add_argument("--width", type=patch_multiple, default=624)
    parser.add_argument(
        "--tf32",
        action="store_true",
        help="enable CUDA matmul and cuDNN TF32 (used for README timings)",
    )
    parser.add_argument(
        "--num-gpus",
        type=positive_int,
        default=1,
        help="sequence-parallel CUDA GPUs on this host (default: 1)",
    )
    add_schedule_arguments(parser)
    args = parser.parse_args()

    if not args.checkpoint.is_file():
        parser.error(f"checkpoint is not a regular file: {args.checkpoint}")
    if not torch.cuda.is_available():
        parser.error("this benchmark requires an available CUDA GPU")
    try:
        validate_num_gpus(args.num_gpus, "cuda")
        if args.num_gpus > 1 and args.accelerate not in ("auto", "off"):
            raise ValueError(
                "--accelerate runs on a single GPU; omit --accelerate or pass "
                "--accelerate off with --num-gpus > 1"
            )
    except ValueError as error:
        parser.error(str(error))
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.cuda.init()
    torch.cuda.reset_peak_memory_stats()

    with ExitStack() as stack:
        try:
            if args.num_gpus > 1:
                sp_me = (
                    "on"
                    if args.memory_efficient == "auto"
                    else args.memory_efficient
                )
                mapper = stack.enter_context(
                    ParallelLoopMapper.from_checkpoint(
                        args.checkpoint,
                        num_gpus=args.num_gpus,
                        memory_efficient=sp_me,
                    )
                )
            else:
                mapper = LoopMapper.from_checkpoint(
                    args.checkpoint,
                    device="cuda",
                    accelerate=args.accelerate,
                    memory_efficient=args.memory_efficient,
                )
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))

        torch.cuda.synchronize()
        weights_gib = torch.cuda.memory_allocated() / GIB
        load_peak_gib = torch.cuda.max_memory_allocated() / GIB
        load_reserved_gib = torch.cuda.max_memory_reserved() / GIB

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
        torch.cuda.synchronize()

        acc_cfg = getattr(mapper, "accelerated_inference", None)
        mem_cfg = getattr(mapper, "memory_efficient_inference", None)
        for frames in args.frames:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            local_frames = (frames + args.num_gpus - 1) // args.num_gpus
            record = {
                "frames": frames,
                "size_hw": [args.height, args.width],
                "iterations": args.iterations,
                "num_gpus": args.num_gpus,
                "accelerate": acc_cfg.preset if acc_cfg is not None else "off",
                "memory_efficient": mem_cfg is not None,
                "offload": (
                    mem_cfg is not None
                    and mem_cfg.offloads(
                        local_frames * (args.height // 16) * (args.width // 16)
                    )
                ),
                "tf32": {
                    "matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                    "cudnn": bool(torch.backends.cudnn.allow_tf32),
                },
                "gpu": torch.cuda.get_device_name(0),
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
                torch.cuda.synchronize()
                record["seconds"] = round(time.perf_counter() - started, 1)
                record["status"] = "ok"
            except torch.OutOfMemoryError:
                record["status"] = "OOM"
            record["peak_allocated_gib"] = round(
                max(torch.cuda.max_memory_allocated() / GIB, load_peak_gib), 2
            )
            record["peak_reserved_gib"] = round(
                max(torch.cuda.max_memory_reserved() / GIB, load_reserved_gib),
                2,
            )
            del result, images
            print(json.dumps(record), flush=True)
            if record["status"] == "OOM":
                break


if __name__ == "__main__":
    main()
