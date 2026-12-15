# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run the refinement loop on a folder of images and save decoded passes.

The primary result is K_stop, where the adaptive rule fires (or max_steps if
it never fires). Request other passes from the same loop with --decode-steps.
Writes K_stop.npz, optional K_stop.ply, requested K<N> files and summary.json
in a new or empty output directory. See the README for the NPZ format.
"""

import argparse
import json
import math
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from loopmap.cli._arguments import (
    RESIZE_POLICIES,
    add_schedule_arguments,
    empty_output_directory,
    image_paths,
    nonnegative_finite,
    patch_multiple,
    positive_int,
    validate_device,
    validate_num_gpus,
)
from loopmap.inference import LoopMapper, load_images
from loopmap.models.adaptive_stopping import LATENT_TOKEN_RMSE_DEFAULT_CUTOFF
from loopmap.sequence_parallel import ParallelLoopMapper
from loopmap.utils.export import point_cloud, write_ply


def parse_steps(text: str | None) -> list[int] | None:
    if text is None or not text.strip():
        return None
    try:
        return sorted({positive_int(value) for value in text.split(",")})
    except (ValueError, argparse.ArgumentTypeError) as error:
        raise argparse.ArgumentTypeError(
            "expected comma-separated positive integers"
        ) from error


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        type=Path,
        help="LoopMap .safetensors checkpoint",
    )
    parser.add_argument(
        "--images",
        required=True,
        type=Path,
        help="image directory (sorted by name)",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="new or empty output directory",
    )
    parser.add_argument(
        "--max-steps",
        type=positive_int,
        default=8,
        help="maximum number of refinement passes K",
    )
    parser.add_argument(
        "--decode-steps",
        type=parse_steps,
        help="extra passes K to decode, e.g. 1,4,8",
    )
    parser.add_argument(
        "--cutoff",
        type=nonnegative_finite,
        default=LATENT_TOKEN_RMSE_DEFAULT_CUTOFF,
        help="latent-token RMSE cutoff (0 disables adaptive stopping)",
    )
    parser.add_argument(
        "--patience",
        type=positive_int,
        default=1,
        help="consecutive passes below the cutoff",
    )
    parser.add_argument(
        "--long-side",
        type=patch_multiple,
        default=512,
        help="input long side (positive multiple of 16)",
    )
    parser.add_argument(
        "--resize-policy",
        choices=RESIZE_POLICIES,
        default="strict",
        help="strict rejects mixed aspect ratios; stretch resizes to view 0",
    )
    parser.add_argument(
        "--no-ply", action="store_true", help="skip the point clouds"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--num-gpus",
        type=positive_int,
        default=1,
        help="sequence-parallel CUDA GPUs on this host (default: 1)",
    )
    add_schedule_arguments(parser)
    args = parser.parse_args()
    requested = args.decode_steps or []
    if requested and requested[-1] > args.max_steps:
        parser.error("--decode-steps must not exceed --max-steps")
    try:
        validate_device(args.device)
        validate_num_gpus(args.num_gpus, args.device)
        empty_output_directory(args.output)
        paths = image_paths(args.images)
        images = load_images(
            paths, long_side=args.long_side, resize_policy=args.resize_policy
        )
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print(f"{len(paths)} images at {images.shape[-2]}x{images.shape[-1]}")

    rule = {
        "criterion": "latent_token_rmse",
        "cutoff": args.cutoff,
        "patience": args.patience,
    }
    with ExitStack() as stack:
        try:
            if args.num_gpus > 1:
                if args.accelerate not in ("auto", "off"):
                    raise ValueError(
                        "--accelerate runs on a single GPU; omit --accelerate "
                        "or pass --accelerate off with --num-gpus > 1"
                    )
                sp_me = (
                    "on"
                    if args.memory_efficient == "auto"
                    else args.memory_efficient
                )
                model = stack.enter_context(
                    ParallelLoopMapper.from_checkpoint(
                        args.checkpoint,
                        num_gpus=args.num_gpus,
                        memory_efficient=sp_me,
                    )
                )
            else:
                model = LoopMapper.from_checkpoint(
                    args.checkpoint,
                    device=args.device,
                    accelerate=args.accelerate,
                    memory_efficient=args.memory_efficient,
                )
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        started = time.perf_counter()
        result = model.loop(
            images,
            max_steps=args.max_steps,
            decode_steps=requested,
            adaptive_stopping=rule,
        )
        elapsed = time.perf_counter() - started
    fired = (
        "rule fired" if result.stopped else "rule did not fire within max_steps"
    )
    print(
        f"K_stop = {result.stop_step} ({fired}), "
        f"{result.executed_steps} passes run in {elapsed:.1f} s"
    )

    output = args.output
    try:
        empty_output_directory(output)
        output.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    image_array = images.numpy()
    names = [path.name for path in paths]
    files = []
    try:
        for name, step in [
            ("K_stop", result.stop_step),
            *((f"K{s}", s) for s in requested),
        ]:
            arrays = result.reconstructions[step].to_numpy()
            np.savez_compressed(
                output / f"{name}.npz",
                images=image_array,
                frames=np.array(names),
                **arrays,
            )
            files.append(f"{name}.npz")
            message = f"{name} (pass {step}): {output / files[-1]}"
            if not args.no_ply:
                points, colors = point_cloud(arrays["points"], image_array)
                write_ply(output / f"{name}.ply", points, colors)
                files.append(f"{name}.ply")
                message += f", {len(points)} points -> {output / files[-1]}"
            print(message)
        summary = {
            "images": names,
            "max_steps": args.max_steps,
            "stop_step": result.stop_step,
            "primary": "K_stop.npz",
            "decoded_steps": requested,
            "stopped": result.stopped,
            "executed_steps": result.executed_steps,
            "stopping_rule": rule,
            "signals": [
                value if math.isfinite(value) else None
                for value in result.signals
            ],
            "seconds": elapsed,
            "files": files,
        }
        (output / "summary.json").write_text(
            json.dumps(summary, indent=1, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    except OSError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
