# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reconstruct a folder of images or a video and save cameras, depth and points.

    loopmap-infer --checkpoint loopmap.safetensors \
        --images frames/ --output scene.npz [--steps 8] [--ply scene.ply]

Without ``--steps`` the refinement stops adaptively (latent-token RMSE rule).
"""

import argparse
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from loopmap.cli._arguments import (
    RESIZE_POLICIES,
    add_schedule_arguments,
    image_paths,
    output_file,
    patch_multiple,
    positive_int,
    resolve_cli_memory_option,
    validate_device,
    validate_num_gpus,
)
from loopmap.inference import LoopMapper, load_images
from loopmap.models._device import default_device
from loopmap.sequence_parallel import ParallelLoopMapper
from loopmap.utils.export import point_cloud, write_ply


def video_frames(video: Path, every: int, directory: Path) -> list[Path]:
    import cv2

    if every < 1:
        raise ValueError("video sampling interval must be positive")
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"could not open video: {video}")
        paths, index = [], 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % every == 0:
                path = directory / f"{index:06d}.png"
                try:
                    written = cv2.imwrite(str(path), frame)
                except cv2.error as error:
                    raise OSError(
                        f"could not write video frame {path}"
                    ) from error
                if not written:
                    raise OSError(f"could not write video frame {path}")
                paths.append(path)
            index += 1
        if not paths:
            raise ValueError(f"video has no decodable frames: {video}")
        return paths
    finally:
        capture.release()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--images",
        required=True,
        type=Path,
        help="image directory or video file",
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="output .npz"
    )
    parser.add_argument(
        "--steps", type=positive_int, help="fixed passes (default: adaptive)"
    )
    parser.add_argument(
        "--video-every",
        type=positive_int,
        default=10,
        help="keep every n-th frame",
    )
    parser.add_argument(
        "--ply", type=Path, help="also write a colored point cloud"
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
        default="crop",
        help=(
            "crop center-crops to preserve square pixels (default); "
            "strict rejects mixed aspect ratios; stretch resizes without crop"
        ),
    )
    parser.add_argument("--device", default=default_device())
    parser.add_argument(
        "--num-gpus",
        type=positive_int,
        default=1,
        help="sequence-parallel GPUs on this host (default: 1)",
    )
    add_schedule_arguments(parser)
    return parser


def _output_paths(args: argparse.Namespace) -> tuple[Path, set[Path]]:
    source = args.images
    output = args.output
    if output.is_symlink() and not output.exists():
        raise ValueError(f"output is a broken symlink: {output}")
    if not output.name or output.is_dir():
        raise ValueError(f"output is not a regular file: {output}")
    if not output.suffix:
        output = output.with_suffix(".npz")
    elif output.suffix.lower() != ".npz":
        raise ValueError("--output must end in .npz (or omit the extension)")
    if not source.is_dir() and not source.is_file():
        raise ValueError(f"image directory or video file not found: {source}")
    output_file(output)
    if args.ply:
        output_file(args.ply)
    destinations = [output, *([args.ply] if args.ply else [])]
    resolved = {path.resolve() for path in destinations}
    if len(resolved) != len(destinations):
        raise ValueError("--output and --ply must be different files")
    if resolved & {source.resolve(), args.checkpoint.resolve()}:
        raise ValueError("outputs must not overwrite the input or checkpoint")
    return output, resolved


def main() -> None:
    parser = _parser()
    args = parser.parse_args()

    source = args.images
    try:
        validate_device(args.device)
        validate_num_gpus(args.num_gpus, args.device)
        output, resolved = _output_paths(args)
        with tempfile.TemporaryDirectory() as temporary:
            paths = (
                image_paths(source)
                if source.is_dir()
                else video_frames(source, args.video_every, Path(temporary))
            )
            if source.is_dir() and resolved & {p.resolve() for p in paths}:
                raise ValueError("outputs must not overwrite input images")
            images = load_images(
                paths,
                long_side=args.long_side,
                resize_policy=args.resize_policy,
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    mem_opt = resolve_cli_memory_option(args)
    with ExitStack() as stack:
        try:
            if args.num_gpus > 1:
                model = stack.enter_context(
                    ParallelLoopMapper.from_checkpoint(
                        args.checkpoint,
                        num_gpus=args.num_gpus,
                        device_type=torch.device(args.device).type,
                        accelerate=args.accelerate,
                        memory_efficient=mem_opt,
                    )
                )
            else:
                model = LoopMapper.from_checkpoint(
                    args.checkpoint,
                    device=args.device,
                    accelerate=args.accelerate,
                    memory_efficient=mem_opt,
                )
            if args.steps is None:
                result = model.loop(images).primary
            else:
                result = model.loop(
                    images, max_steps=args.steps, adaptive_stopping=False
                ).primary
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        arrays = result.to_numpy()
    image_array = images.numpy()
    if args.ply:
        points, colors = point_cloud(arrays["points"], image_array)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            staging = Path(temporary) / "scene.npz"
            np.savez_compressed(
                staging,
                images=image_array,
                frames=np.array([path.name for path in paths]),
                **arrays,
            )
            staging.replace(output)
        if args.ply:
            args.ply.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=args.ply.parent) as temporary:
                staging = Path(temporary) / "scene.ply"
                write_ply(staging, points, colors)
                staging.replace(args.ply)
    except OSError as error:
        parser.error(str(error))
    print(
        f"{len(paths)} views, {result.refinement_steps} refinement passes "
        f"-> {output}"
    )
    if args.ply:
        print(f"{len(points)} points -> {args.ply}")


if __name__ == "__main__":
    main()
