#!/usr/bin/env python
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""LoopMap SLAM demo: a long image sequence (or video) -> uniformly strided
keyframes -> LoopMap -> every frame's camera.

Only every s-th frame and the last one are keyframes; the stride s comes from
the budget and the frequencies (``loopmap.slam.keyframe_stride``):
``--token-budget`` (frames x patches per frame; default the SLAM benchmark's
VGGT-Omega H100 budget, ``DEFAULT_TOKEN_BUDGET``) and/or ``--max-keyframes``,
``--keyframe-hz`` (nominal maximum) and ``--min-keyframe-hz`` (nominal
minimum; can override the caps). The final interval can be shorter. LoopMap
runs one refinement loop
over the keyframes (adaptive stopping, at most ``--max-steps`` passes; the
primary result is K_stop), and every other frame's camera is interpolated
between its neighbouring keyframes (rotation slerp, linear translation and
intrinsics). Only the keyframes are loaded, so the sequence can be far longer
than what fits in memory.

    # Frames recorded at 20 Hz; keyframes at most 2 Hz, at most 200 of them:
    python demo/demo_slam.py --checkpoint loopmap.safetensors \
        --images frames/ --fps 20 --keyframe-hz 2 --max-keyframes 200 \
        --output out/
    # A video (its frame rate is read from the file):
    python demo/demo_slam.py --checkpoint loopmap.safetensors \
        --video walk.mp4 --keyframe-hz 1 --output out/

Writes to --output:
- ``trajectory.npz``: every frame's ``camera_to_world`` (N, 4, 4) and
  ``intrinsics`` (N, 3, 3) at K_stop, the poses of every decoded pass
  (``camera_to_world_K<k>``), ``is_keyframe``, ``keyframes`` (positions),
  ``frames`` (names).
- ``trajectory_tum.txt``: the K_stop trajectory in TUM format (``timestamp tx ty
  tz qx qy qz qw``; timestamps in seconds with --fps / a video, else the frame
  index).
- ``keyframes_K_stop.npz`` (and ``keyframes_K<k>.npz`` per decoded pass): the
  keyframes' reconstruction (camera_to_world, intrinsics, depth, points,
  points, images).
- ``keyframes.ply``: the keyframes' colored points; ``scene.glb``: those points,
  the keyframe cameras and the interpolated trajectory; ``summary.json``:
  stride, keyframes, K_stop, timings. Poses are camera-to-world in OpenCV axes
  relative to frame 0, up to a global scale.
"""

import argparse
import importlib
import json
import math
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image, ImageOps

from loopmap.cli._arguments import (
    add_schedule_arguments,
    positive_int,
    validate_num_gpus,
)
from loopmap.inference import LoopMapper, inference_size_hw, load_images
from loopmap.models._device import (
    default_device,
    device_synchronize,
    is_accelerator_device,
)
from loopmap.models.adaptive_stopping import LATENT_TOKEN_RMSE_DEFAULT_CUTOFF
from loopmap.models.memory_efficient_inference import MemoryEfficientInference
from loopmap.sequence_parallel import ParallelLoopMapper
from loopmap.slam import (
    DEFAULT_TOKEN_BUDGET,
    add_trajectory,
    extract_video_frames,
    frame_timestamps,
    keyframe_positions,
    keyframe_stride,
    run_keyframe_slam,
    scan_video,
    write_tum_trajectory,
)
from loopmap.utils.export import write_ply
from loopmap.utils.visualization import reconstruction_scene, select_points

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PATCH_SIZE = 16


class _FrameSource(NamedTuple):
    frame_paths: list[Path]
    num_frames: int
    stream_hz: float | None
    size_hw: tuple[int, int]
    frame_names: list[str]
    timestamps: np.ndarray
    timestamp_source: str


class _KeyframeSelection(NamedTuple):
    height: int
    width: int
    patches_per_frame: int
    stride: int
    positions: np.ndarray


def parse_steps(text: str | None) -> list[int] | None:
    if text is None or not text.strip():
        return None
    return [int(value) for value in text.replace(" ", "").split(",") if value]


def _parse_args() -> tuple[argparse.ArgumentParser, argparse.Namespace]:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", required=True, help="LoopMap checkpoint (.safetensors)"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--images", help="folder of the sequence's frames (sorted by name)"
    )
    source.add_argument(
        "--video", help="video file (every frame is part of the sequence)"
    )
    parser.add_argument(
        "--output", required=True, help="new output folder (must not exist)"
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="frame rate of --images, or explicitly override video timestamps",
    )
    budget = parser.add_argument_group(
        "keyframe selection (loopmap.slam.keyframe_stride)"
    )
    budget.add_argument(
        "--token-budget",
        type=int,
        default=DEFAULT_TOKEN_BUDGET,
        help="keyframes x patches per frame (0: no token budget)",
    )
    budget.add_argument(
        "--max-keyframes",
        type=int,
        default=None,
        help="at most this many keyframes, the last frame included",
    )
    budget.add_argument(
        "--keyframe-hz",
        type=float,
        default=None,
        help="at most this many keyframes per second of the stream",
    )
    budget.add_argument(
        "--min-keyframe-hz",
        type=float,
        default=None,
        help="at least this many keyframes per second (may exceed the budget)",
    )
    budget.add_argument(
        "--stride",
        type=int,
        default=None,
        help="use this stride instead of the rules above",
    )
    loop = parser.add_argument_group("loop")
    loop.add_argument(
        "--max-steps",
        type=int,
        default=8,
        help="maximum number of refinement passes K",
    )
    loop.add_argument(
        "--decode-steps",
        default=None,
        help="comma-separated further passes K to decode besides K_stop, "
        "e.g. 1,4",
    )
    loop.add_argument(
        "--cutoff",
        type=float,
        default=LATENT_TOKEN_RMSE_DEFAULT_CUTOFF,
        help="stopping rule: latent-token RMSE cutoff",
    )
    loop.add_argument(
        "--patience",
        type=int,
        default=1,
        help="stopping rule: consecutive passes below the cutoff",
    )
    add_schedule_arguments(loop)
    loop.add_argument(
        "--chunk-tokens",
        type=int,
        default=None,
        help="override tokens per chunk for memory-efficient inference",
    )
    parser.add_argument(
        "--long-side",
        type=int,
        default=512,
        help="input long side in pixels (multiple of 16)",
    )
    parser.add_argument(
        "--resize-policy",
        choices=("crop", "strict", "stretch"),
        default="crop",
        help=(
            "crop center-crops to preserve square pixels (default); "
            "strict rejects mixed aspect ratios; stretch resizes without crop"
        ),
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=2_000_000,
        help="points written to the PLY / GLB at most",
    )
    parser.add_argument(
        "--no-scene",
        action="store_true",
        help="skip keyframes.ply and scene.glb",
    )
    parser.add_argument("--device", default=default_device())
    parser.add_argument(
        "--num-gpus",
        type=positive_int,
        default=1,
        help="sequence-parallel GPUs on this host (default: 1)",
    )
    args = parser.parse_args()
    return parser, args


def _validate_output_path(
    parser: argparse.ArgumentParser, output: Path
) -> None:
    if output.exists() or output.is_symlink():
        parser.error(f"output already exists: {output}; use a new directory")
    for parent in output.parents:
        if parent.is_symlink() and not parent.exists():
            parser.error(f"output parent is a broken symlink: {parent}")
        if parent.exists() and not parent.is_dir():
            parser.error(f"output parent is not a directory: {parent}")


def _resolve_memory_option(
    args: argparse.Namespace, device: torch.device
) -> MemoryEfficientInference | str | dict[str, object]:
    from loopmap.cli._arguments import resolve_cli_memory_option

    memory_option = resolve_cli_memory_option(args)
    if args.chunk_tokens is None:
        return memory_option
    if args.memory_efficient == "off":
        raise ValueError(
            "--chunk-tokens cannot be combined with --memory-efficient off"
        )
    from dataclasses import replace as dc_replace

    from loopmap.models.accelerated import AcceleratedInference
    from loopmap.models.memory_efficient_inference import (
        resolve_memory_efficient,
    )

    acc_hint = (
        AcceleratedInference.from_preset(
            "low_vram" if args.accelerate == "low_vram" else "balanced"
        )
        if (is_accelerator_device(device) and args.accelerate != "off")
        else None
    )
    base_mem = resolve_memory_efficient(
        memory_option,
        device=device,
        accelerated=acc_hint,
        sequence_parallel=args.num_gpus > 1,
    )
    return dc_replace(
        base_mem
        or MemoryEfficientInference(
            quantize_weights=not getattr(args, "no_quantize_weights", False)
        ),
        chunk_tokens=args.chunk_tokens,
    )


def _preflight_options(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[
    list[int] | None,
    torch.device,
    MemoryEfficientInference | str | dict[str, object],
]:
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps must be finite and positive")
    if args.long_side < PATCH_SIZE or args.long_side % PATCH_SIZE:
        parser.error(f"--long-side must be a positive multiple of {PATCH_SIZE}")
    if args.max_steps < 1 or args.patience < 1 or args.max_points < 0:
        parser.error(
            "--max-steps and --patience must be positive; "
            "--max-points must be nonnegative"
        )
    if not math.isfinite(args.cutoff) or args.cutoff < 0:
        parser.error("--cutoff must be finite and nonnegative")
    try:
        decode_steps = parse_steps(args.decode_steps)
        if any(not 1 <= step <= args.max_steps for step in decode_steps or ()):
            raise ValueError("--decode-steps must be within [1, --max-steps]")
        device = torch.device(args.device)
        validate_num_gpus(args.num_gpus, args.device)
        memory_option = _resolve_memory_option(args, device)
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))
    if not args.no_scene:
        try:
            importlib.import_module("trimesh")
        except ImportError as error:
            parser.error(
                f"scene export needs trimesh ({error}); "
                "install trimesh or use --no-scene"
            )
    return decode_steps, device, memory_option


def _inspect_source(args: argparse.Namespace) -> _FrameSource:
    if args.images:
        frame_paths = sorted(
            path
            for path in Path(args.images).iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not frame_paths:
            raise ValueError(f"no images in {args.images}")
        num_frames, stream_hz = len(frame_paths), args.fps
        with Image.open(frame_paths[0]) as first:
            oriented = ImageOps.exif_transpose(first)
            source_hw = (oriented.height, oriented.width)
        frame_names = [path.name for path in frame_paths]
        timestamps = frame_timestamps(num_frames, stream_hz)
        timestamp_source = (
            "image_fps" if stream_hz is not None else "frame_index"
        )
    else:
        frame_paths = []
        video = scan_video(Path(args.video))
        num_frames, source_hw = video.num_frames, video.size_hw
        if num_frames == 0:
            raise ValueError(f"no frames in {args.video}")
        timestamps, timestamp_source = video.timeline(fps_override=args.fps)
        stream_hz = args.fps or video.fps
        if (
            stream_hz is None
            and timestamp_source == "video_pts"
            and num_frames > 1
        ):
            stream_hz = (num_frames - 1) / (timestamps[-1] - timestamps[0])
        frame_names = [f"{position:06d}" for position in range(num_frames)]
        if timestamp_source in {"video_fps", "frame_index"}:
            print(
                "warning: video presentation timestamps unavailable; "
                f"using {timestamp_source}"
            )
    return _FrameSource(
        frame_paths=frame_paths,
        num_frames=num_frames,
        stream_hz=stream_hz,
        size_hw=source_hw,
        frame_names=frame_names,
        timestamps=timestamps,
        timestamp_source=timestamp_source,
    )


def _prepare_keyframes(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[_FrameSource, _KeyframeSelection]:
    try:
        source = _inspect_source(args)
        num_frames, stream_hz, source_hw = (
            source.num_frames,
            source.stream_hz,
            source.size_hw,
        )
        if min(source_hw) < 1:
            raise ValueError(f"invalid source size: {source_hw}")

        height, width = inference_size_hw(
            *source_hw, long_side=args.long_side, patch_size=PATCH_SIZE
        )
        patches_per_frame = (height // PATCH_SIZE) * (width // PATCH_SIZE)
        stride = args.stride
        if stride is None:
            stride = keyframe_stride(
                num_frames,
                patches_per_frame,
                token_budget=args.token_budget or None,
                max_keyframes=args.max_keyframes,
                stream_hz=stream_hz,
                keyframe_hz=args.keyframe_hz,
                min_keyframe_hz=args.min_keyframe_hz,
            )
        keyframes = keyframe_positions(num_frames, stride)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    rate = (
        f", nominally {stream_hz / stride:.2f} keyframes/s" if stream_hz else ""
    )
    print(
        f"{num_frames} frames at {height}x{width} "
        f"({patches_per_frame} patches each): stride {stride} -> "
        f"{len(keyframes)} keyframes{rate}"
    )
    total_patches = len(keyframes) * patches_per_frame
    if args.token_budget and total_patches > args.token_budget:
        print(
            f"warning: override selects {total_patches} patches, "
            f"above --token-budget {args.token_budget}"
        )
    if args.max_keyframes is not None and len(keyframes) > args.max_keyframes:
        print(
            f"warning: override selects {len(keyframes)} keyframes, "
            f"above --max-keyframes {args.max_keyframes}"
        )
    if (
        args.keyframe_hz
        and stream_hz
        and stream_hz / stride > args.keyframe_hz + 1e-9
    ):
        print("warning: override exceeds nominal --keyframe-hz")
    return source, _KeyframeSelection(
        height=height,
        width=width,
        patches_per_frame=patches_per_frame,
        stride=stride,
        positions=keyframes,
    )


def _load_keyframe_images(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    source: _FrameSource,
    selection: _KeyframeSelection,
) -> tuple[torch.Tensor, float]:
    keyframes = selection.positions
    height, width = selection.height, selection.width
    started = time.perf_counter()
    try:
        if args.images:
            keyframe_paths = [
                source.frame_paths[position] for position in keyframes
            ]
            keyframe_images = load_images(
                keyframe_paths,
                long_side=args.long_side,
                resize_policy=args.resize_policy,
                size_hw=(height, width),
            )
        else:
            with tempfile.TemporaryDirectory() as temporary:
                keyframe_paths = extract_video_frames(
                    Path(args.video), keyframes, Path(temporary)
                )
                keyframe_images = load_images(
                    keyframe_paths,
                    long_side=args.long_side,
                    resize_policy=args.resize_policy,
                    size_hw=(height, width),
                )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if tuple(keyframe_images.shape[-2:]) != (height, width):
        parser.error(
            "decoded dimensions differ from preflight; "
            "cannot guarantee the token budget"
        )
    load_seconds = time.perf_counter() - started
    return keyframe_images, load_seconds


def main() -> None:
    parser, args = _parse_args()
    output = Path(args.output)
    _validate_output_path(parser, output)
    decode_steps, device, memory_option = _preflight_options(parser, args)
    source, selection = _prepare_keyframes(parser, args)
    keyframe_images, load_seconds = _load_keyframe_images(
        parser, args, source, selection
    )
    keyframes = selection.positions

    rule = {
        "criterion": "latent_token_rmse",
        "cutoff": args.cutoff,
        "patience": args.patience,
    }
    with ExitStack() as stack:
        try:
            if args.num_gpus > 1:
                model = stack.enter_context(
                    ParallelLoopMapper.from_checkpoint(
                        args.checkpoint,
                        num_gpus=args.num_gpus,
                        accelerate=args.accelerate,
                        memory_efficient=memory_option,
                    )
                )
            else:
                model = LoopMapper.from_checkpoint(
                    args.checkpoint,
                    device=device,
                    accelerate=args.accelerate,
                    memory_efficient=memory_option,
                )
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        started = time.perf_counter()
        result = run_keyframe_slam(
            model,
            keyframe_images,
            keyframes,
            source.num_frames,
            max_steps=args.max_steps,
            decode_steps=decode_steps,
            adaptive_stopping=rule,
            timestamps=source.timestamps,
        )
        device_synchronize(device)
        loop_seconds = time.perf_counter() - started
        acc_cfg = getattr(model, "accelerated_inference", None)
        active_acc = acc_cfg.preset if acc_cfg is not None else "off"
        active_mem = (
            getattr(model, "memory_efficient_inference", None) is not None
        )
    loop_result = result.loop
    fired = (
        "rule fired"
        if loop_result.stopped
        else "rule did not fire within max_steps"
    )
    print(
        f"K_stop = {loop_result.stop_step} ({fired}), "
        f"{loop_result.executed_steps} passes over {len(keyframes)} "
        f"keyframes in {loop_seconds:.1f} s"
    )

    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        parser.error(f"cannot create output directory {output}: {error}")
    trajectory_arrays = {
        f"camera_to_world_K{step}": poses
        for step, poses in result.trajectories.items()
    }
    np.savez_compressed(
        output / "trajectory.npz",
        camera_to_world=result.camera_to_world,
        intrinsics=result.intrinsics,
        is_keyframe=result.is_keyframe,
        keyframes=keyframes,
        frames=np.array(source.frame_names),
        timestamps=result.timestamps,
        timestamp_source=source.timestamp_source,
        stop_step=loop_result.stop_step,
        trajectory_step=result.trajectory_step,
        **trajectory_arrays,
    )
    write_tum_trajectory(
        output / "trajectory_tum.txt", result.camera_to_world, source.timestamps
    )
    image_array = keyframe_images.numpy()
    keyframe_names = np.array(
        [source.frame_names[position] for position in keyframes]
    )
    requested = sorted(set(decode_steps or ()))
    saved_passes = [
        ("K_stop", loop_result.stop_step),
        *((f"K{step}", step) for step in requested),
    ]
    for name, step in saved_passes:
        np.savez_compressed(
            output / f"keyframes_{name}.npz",
            images=image_array,
            frames=keyframe_names,
            keyframes=keyframes,
            **loop_result.reconstructions[step].to_numpy(),
        )
    print(
        f"trajectory of all {source.num_frames} frames -> "
        f"{output / 'trajectory.npz'}, {output / 'trajectory_tum.txt'}"
    )

    if not args.no_scene:
        primary = loop_result.reconstructions[result.trajectory_step].to_numpy()
        points, colors = select_points(
            primary["points"], image_array, max_points=args.max_points
        )
        write_ply(output / "keyframes.ply", points, colors)
        scene = reconstruction_scene(
            points,
            colors,
            primary["camera_to_world"],
            primary["intrinsics"],
            tuple(image_array.shape[-2:]),
        )
        add_trajectory(scene, result.camera_to_world[:, :3, 3], points)
        scene.export(output / "scene.glb")
        print(
            f"{len(points)} keyframe points -> {output / 'keyframes.ply'}; "
            "points, keyframe cameras and trajectory -> "
            f"{output / 'scene.glb'}"
        )

    summary = {
        "source": args.images or args.video,
        "timestamp_source": source.timestamp_source,
        "trajectory_step": result.trajectory_step,
        "num_frames": source.num_frames,
        "stream_hz": source.stream_hz,
        "resolution_hw": [selection.height, selection.width],
        "patches_per_frame": selection.patches_per_frame,
        "stride": selection.stride,
        "num_keyframes": len(keyframes),
        "keyframe_selection": {
            key: getattr(args, key)
            for key in (
                "token_budget",
                "max_keyframes",
                "keyframe_hz",
                "min_keyframe_hz",
                "stride",
            )
        },
        "max_steps": args.max_steps,
        "stopping_rule": rule,
        "stop_step": loop_result.stop_step,
        "stopped": loop_result.stopped,
        "executed_steps": loop_result.executed_steps,
        "decoded_steps": sorted(loop_result.reconstructions),
        "signals": [
            value if math.isfinite(value) else None
            for value in loop_result.signals
        ],
        "accelerate": active_acc,
        "memory_efficient": active_mem,
        "num_gpus": args.num_gpus,
        "load_seconds": load_seconds,
        "loop_seconds": loop_seconds,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=1, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
