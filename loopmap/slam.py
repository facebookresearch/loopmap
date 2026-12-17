# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Offline reconstruction on uniformly strided keyframes of a long sequence.

The first and last frames are always included. ``keyframe_stride`` computes a
nominal stride from a hard patch/keyframe cap and optional nominal rate limits.
Between reconstructed keyframes, camera rotations use slerp and translations
and intrinsics use linear interpolation, in presentation time when supplied and
frame position otherwise. Depth and points exist only for keyframes. Poses are
camera-to-world in OpenCV axes relative to frame 0, up to a global scale.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from torch import Tensor

if TYPE_CHECKING:
    from loopmap.inference import (
        LoopMapper,
        LoopResult,
        LoopState,
        StoppingOptions,
    )
    from loopmap.models.accelerated import AccelerateOptions
    from loopmap.models.memory_efficient_inference import MemoryOptions


def _exact_int(value: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        return index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error


# Frames x patches of VGGT-Omega's H100 (96 GB) budget, the SLAM benchmark's
# default: the smallest frames x patches product of its per-dataset full-scene
# caps (EuRoC: 1,993 frames x 576 patches).
DEFAULT_TOKEN_BUDGET = 1_147_968


def keyframe_positions(num_frames: int, stride: int) -> np.ndarray:
    """Positions of every ``stride``-th frame and always the last one, so the
    keyframes span the whole sequence."""
    if num_frames < 1 or stride < 1:
        raise ValueError("num_frames and stride must be positive")
    return np.unique(
        np.append(np.arange(0, num_frames, stride), num_frames - 1)
    )


def keyframe_stride(
    num_frames: int,
    patches_per_frame: int,
    *,
    token_budget: int | None = None,
    max_keyframes: int | None = None,
    stream_hz: float | None = None,
    keyframe_hz: float | None = None,
    min_keyframe_hz: float | None = None,
) -> int:
    """Smallest stride meeting the caps and optional nominal maximum rate.

    Both endpoints count toward the caps. An explicit nominal minimum rate
    takes precedence over the caps and maximum rate. The final interval can
    be shorter than the stride; rate limits do not describe that interval.
    """
    num_frames = _exact_int(num_frames, "num_frames")
    patches_per_frame = _exact_int(patches_per_frame, "patches_per_frame")
    if num_frames < 1 or patches_per_frame < 1:
        raise ValueError("num_frames and patches_per_frame must be positive")
    for name, rate in (
        ("stream_hz", stream_hz),
        ("keyframe_hz", keyframe_hz),
        ("min_keyframe_hz", min_keyframe_hz),
    ):
        if rate is not None and (not math.isfinite(rate) or rate <= 0):
            raise ValueError(f"{name} must be finite and positive")
    if stream_hz is None and (
        keyframe_hz is not None or min_keyframe_hz is not None
    ):
        raise ValueError("keyframe_hz and min_keyframe_hz need stream_hz")

    def capped_stride(cap: int) -> int:
        if cap < min(2, num_frames):
            raise ValueError("the cap must fit the first and last frame")
        return 1 if num_frames == 1 else 1 + (num_frames - 2) // (cap - 1)

    stride = 1
    if token_budget is not None:
        cap = _exact_int(token_budget, "token_budget") // patches_per_frame
        if cap < min(2, num_frames):
            raise ValueError(
                f"token_budget {token_budget} cannot fit {min(2, num_frames)} "
                f"required endpoint frame(s), {patches_per_frame} patches each"
            )
        stride = capped_stride(cap)
    if max_keyframes is not None:
        stride = max(
            stride, capped_stride(_exact_int(max_keyframes, "max_keyframes"))
        )
    if keyframe_hz is not None:
        stride = max(stride, math.ceil(stream_hz / keyframe_hz - 1e-9))
    if min_keyframe_hz is not None:
        if min_keyframe_hz > stream_hz:
            raise ValueError("min_keyframe_hz cannot exceed stream_hz")
        stride = min(stride, math.floor(stream_hz / min_keyframe_hz + 1e-9))
    return stride


def _positions(values: Sequence[int], num_frames: int) -> np.ndarray:
    if num_frames < 1:
        raise ValueError("num_frames must be positive")
    positions = np.asarray(values)
    if (
        positions.ndim != 1
        or not len(positions)
        or positions.dtype.kind not in "iu"
    ):
        raise ValueError("frame positions must be a nonempty integer sequence")
    if (
        positions[0] < 0
        or positions[-1] >= num_frames
        or np.any(positions[1:] <= positions[:-1])
    ):
        raise ValueError(
            "frame positions must strictly increase within the sequence"
        )
    return positions.astype(np.int64, copy=False)


def frame_timestamps(num_frames: int, fps: float | None) -> np.ndarray:
    """Constant-rate timestamps, or frame indices if FPS is unknown."""
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("fps must be finite and positive")
    timeline = np.arange(num_frames, dtype=np.float64)
    return timeline if fps is None else timeline / fps


def _time_axis(timestamps: np.ndarray | None, num_frames: int) -> np.ndarray:
    if timestamps is None:
        return frame_timestamps(num_frames, None)
    timeline = np.asarray(timestamps, dtype=np.float64)
    if (
        timeline.shape != (num_frames,)
        or not np.isfinite(timeline).all()
        or np.any(timeline[1:] <= timeline[:-1])
    ):
        raise ValueError(
            "timestamps must be finite and strictly increasing, one per frame"
        )
    return timeline


def _interpolation_axis(timestamps: np.ndarray | None, num_frames: int):
    if timestamps is None:
        return np.arange(num_frames)
    axis = _time_axis(timestamps, num_frames)
    # An affine time axis gives the same fractions as frame indices. Use
    # the indices for constant-rate data to preserve interpolation exactly
    # despite the floating-point rounding incurred by conversion to seconds.
    if num_frames > 1:
        offsets = axis - axis[0]
        regular = np.linspace(0.0, offsets[-1], num_frames)
        tolerance = 4 * np.spacing(np.max(np.abs(axis)))
        if np.all(np.abs(offsets - regular) <= tolerance):
            return np.arange(num_frames)
    return axis


def interpolate_camera_to_world(
    processed_positions: np.ndarray,
    processed_poses_c2w: np.ndarray,
    num_frames: int,
    *,
    timestamps: np.ndarray | None = None,
) -> np.ndarray:
    """Interpolate ``(P, 4, 4)`` poses into ``(num_frames, 4, 4)``.

    Use presentation ``timestamps`` (one per frame) or frame positions. Keep
    keyframe poses exactly; outside their span hold the nearest pose.
    """
    from scipy.spatial.transform import Rotation, Slerp

    processed_positions = _positions(processed_positions, num_frames)
    processed_poses_c2w = np.asarray(processed_poses_c2w, dtype=np.float64)
    if (
        processed_poses_c2w.shape != (len(processed_positions), 4, 4)
        or not np.isfinite(processed_poses_c2w).all()
    ):
        raise ValueError(
            "expected one finite (4, 4) pose per processed position"
        )
    axis = _interpolation_axis(timestamps, num_frames)
    if len(processed_positions) == 1:
        return np.repeat(processed_poses_c2w, num_frames, axis=0)
    key_times = axis[processed_positions]
    query_times = np.clip(axis, key_times[0], key_times[-1])
    poses = np.tile(np.eye(4), (num_frames, 1, 1))
    poses[:, :3, :3] = Slerp(
        key_times,
        Rotation.from_matrix(processed_poses_c2w[:, :3, :3]),
    )(query_times).as_matrix()
    for component in range(3):
        poses[:, component, 3] = np.interp(
            query_times, key_times, processed_poses_c2w[:, component, 3]
        )
    poses[processed_positions] = processed_poses_c2w
    poses[: processed_positions[0]] = processed_poses_c2w[0]
    poses[processed_positions[-1] + 1 :] = processed_poses_c2w[-1]
    return poses


def interpolate_intrinsics(
    processed_positions: np.ndarray,
    processed_intrinsics: np.ndarray,
    num_frames: int,
    *,
    timestamps: np.ndarray | None = None,
) -> np.ndarray:
    """Interpolate ``(P, 4)`` intrinsics on the pose interpolation time axis."""
    positions = _positions(processed_positions, num_frames)
    values = np.asarray(processed_intrinsics)
    if values.shape != (len(positions), 4) or not np.isfinite(values).all():
        raise ValueError(
            "expected one finite (fx, fy, cx, cy) per processed position"
        )
    axis = _interpolation_axis(timestamps, num_frames)
    return np.stack(
        [np.interp(axis, axis[positions], component) for component in values.T],
        axis=-1,
    )


def intrinsics_to_vector(intrinsics: np.ndarray) -> np.ndarray:
    """Zero-skew pinhole matrices to ``(..., 4)`` vectors ``fx, fy, cx, cy``."""
    intrinsics = np.asarray(intrinsics)
    if (
        intrinsics.shape[-2:] != (3, 3)
        or not np.isfinite(intrinsics).all()
        or np.any(intrinsics[..., 0, 1] != 0)
        or np.any(intrinsics[..., 1, 0] != 0)
        or np.any(intrinsics[..., 2, :] != [0, 0, 1])
        or np.any(intrinsics[..., (0, 1), (0, 1)] <= 0)
    ):
        raise ValueError(
            "expected finite zero-skew intrinsics with positive focal lengths"
        )
    return np.stack(
        [
            intrinsics[..., 0, 0],
            intrinsics[..., 1, 1],
            intrinsics[..., 0, 2],
            intrinsics[..., 1, 2],
        ],
        axis=-1,
    )


def intrinsics_from_vector(vector: np.ndarray) -> np.ndarray:
    """``(..., 4)`` ``fx, fy, cx, cy`` to ``(..., 3, 3)`` pinhole matrices."""
    matrices = np.zeros((*vector.shape[:-1], 3, 3), dtype=vector.dtype)
    (
        matrices[..., 0, 0],
        matrices[..., 1, 1],
        matrices[..., 0, 2],
        matrices[..., 1, 2],
    ) = (vector[..., index] for index in range(4))
    matrices[..., 2, 2] = 1
    return matrices


@dataclass
class SlamResult:
    """A keyframe SLAM run: the loop over the keyframes and every frame's
    interpolated camera.

    ``keyframes`` are the keyframe positions in the sequence; ``loop`` is
    ``LoopMapper.loop``'s result over them (its reconstructions are
    keyframe-indexed: depth and points of the keyframes). ``camera_to_world`` /
    ``intrinsics`` are every frame's ``(N, 4, 4)`` / ``(N, 3, 3)`` camera at the
    primary pass ``K_stop`` (at the last decoded pass when a resumed call does
    not decode ``K_stop``, found earlier); ``trajectories`` holds the
    ``(N, 4, 4)`` poses of every decoded pass by pass number.
    """

    num_frames: int
    stride: int
    keyframes: np.ndarray
    loop: LoopResult
    camera_to_world: np.ndarray
    intrinsics: np.ndarray
    trajectories: dict[int, np.ndarray]
    trajectory_step: int
    timestamps: np.ndarray

    @property
    def is_keyframe(self) -> np.ndarray:
        mask = np.zeros(self.num_frames, dtype=bool)
        mask[self.keyframes] = True
        return mask


def _resumed_timeline(
    resume: LoopState,
    keyframe_images: Tensor | None,
    keyframes: np.ndarray,
    num_frames: int,
    timestamps: np.ndarray | None,
) -> np.ndarray:
    if keyframe_images is not None:
        raise ValueError("pass either keyframe_images or resume, not both")
    saved = getattr(resume, "_loopmap_slam_timeline", None)
    if saved is None:
        raise ValueError("resume must be a state returned by run_keyframe_slam")
    saved_positions, saved_timestamps = saved
    if len(saved_timestamps) != num_frames or not np.array_equal(
        saved_positions, keyframes
    ):
        raise ValueError(
            "resumed SLAM requires the same keyframe positions and length"
        )
    if timestamps is not None and not np.array_equal(
        _time_axis(timestamps, num_frames), saved_timestamps
    ):
        raise ValueError("resumed SLAM must keep the same timestamps")
    return saved_timestamps


def run_keyframe_slam(
    model: LoopMapper,
    keyframe_images: Tensor | None,
    keyframes: Sequence[int],
    num_frames: int,
    *,
    max_steps: int | None = None,
    decode_steps: Sequence[int] | None = None,
    adaptive_stopping: StoppingOptions | None = None,
    accelerate: AccelerateOptions | None = None,
    memory_efficient: MemoryOptions | None = None,
    timestamps: np.ndarray | None = None,
    resume: LoopState | None = None,
    return_state: bool = False,
) -> SlamResult:
    """Run on ``(K, 3, H, W)`` keyframe images and interpolate the sequence.

    A saved ``result.loop.state`` can be resumed without the images. The
    frame positions and length must be unchanged; omitted timestamps reuse
    the saved timeline. ``trajectory_step`` names the displayed pass.
    """
    num_frames = index(num_frames)
    keyframes = _positions(keyframes, num_frames)
    if keyframes[0] != 0 or keyframes[-1] != num_frames - 1:
        raise ValueError("keyframes must span frame 0 through the last frame")
    if resume is not None:
        timeline = _resumed_timeline(
            resume, keyframe_images, keyframes, num_frames, timestamps
        )
    else:
        if (
            keyframe_images is None
            or keyframe_images.ndim != 4
            or keyframe_images.shape[1] != 3
        ):
            raise ValueError("keyframe_images must have shape (K, 3, H, W)")
        if len(keyframes) != len(keyframe_images):
            raise ValueError(
                "expected one keyframe position per keyframe image"
            )
        timeline = _time_axis(timestamps, num_frames)
    loop_kwargs: dict[str, object] = {}
    if accelerate is not None:
        loop_kwargs["accelerate"] = accelerate
    if memory_efficient is not None:
        loop_kwargs["memory_efficient"] = memory_efficient
    loop = model.loop(
        keyframe_images,
        max_steps=8 if (resume is None and max_steps is None) else max_steps,
        decode_steps=decode_steps,
        adaptive_stopping=adaptive_stopping,
        resume=resume,
        return_state=return_state,
        **loop_kwargs,
    )
    if loop.state is not None and resume is None:
        # Own independent copies so callers changing result arrays cannot remap
        # cached keyframe images on a later continuation.
        loop.state._loopmap_slam_timeline = (keyframes.copy(), timeline.copy())
    trajectories = {
        step: interpolate_camera_to_world(
            keyframes,
            reconstruction.camera_to_world.cpu().double().numpy(),
            num_frames,
            timestamps=timeline,
        )
        for step, reconstruction in loop.reconstructions.items()
    }
    shown = (
        loop.stop_step
        if loop.stop_step in loop.reconstructions
        else max(loop.reconstructions)
    )
    primary = loop.reconstructions[shown]
    intrinsics = intrinsics_from_vector(
        interpolate_intrinsics(
            keyframes,
            intrinsics_to_vector(primary.intrinsics.cpu().double().numpy()),
            num_frames,
            timestamps=timeline,
        )
    )
    stride = int(keyframes[1] - keyframes[0]) if len(keyframes) > 1 else 1
    return SlamResult(
        num_frames=num_frames,
        stride=stride,
        keyframes=keyframes.copy(),
        loop=loop,
        camera_to_world=trajectories[shown],
        intrinsics=intrinsics,
        trajectories=trajectories,
        trajectory_step=shown,
        timestamps=timeline.copy(),
    )


@dataclass(frozen=True)
class VideoInfo:
    num_frames: int
    fps: float | None
    size_hw: tuple[int, int]
    presentation_times: np.ndarray | None

    def timeline(
        self, *, fps_override: float | None = None
    ) -> tuple[np.ndarray, str]:
        """Return the timestamps and their source; an explicit rate wins."""
        if fps_override is not None:
            return frame_timestamps(
                self.num_frames, fps_override
            ), "fps_override"
        if self.presentation_times is not None:
            return self.presentation_times, "video_pts"
        return frame_timestamps(self.num_frames, self.fps), (
            "video_fps" if self.fps is not None else "frame_index"
        )


def scan_video(video: Path) -> VideoInfo:
    """Count decoded frames and collect presentation times when available."""
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        size_hw = (
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        )
        times = []
        while capture.grab():
            times.append(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000)
    finally:
        capture.release()
    fps = fps if math.isfinite(fps) and fps > 0 else None
    # Backends without timestamp support often return a constant zero. Never
    # mix real timestamps and invented ones within a single trajectory.
    try:
        presentation_times = (
            _time_axis(np.asarray(times), len(times)) if times else None
        )
    except ValueError:
        presentation_times = None
    return VideoInfo(len(times), fps, size_hw, presentation_times)


def count_video_frames(video: Path) -> tuple[int, float, tuple[int, int]]:
    """Decoded frame count, nominal FPS (0 if unknown), and size (H, W)."""
    info = scan_video(video)
    return info.num_frames, info.fps or 0.0, info.size_hw


def extract_video_frames(
    video: Path, positions: np.ndarray, directory: Path
) -> list[Path]:
    """Decode ``video`` once and write the frames at ``positions`` as PNGs."""
    import cv2

    wanted = set(int(position) for position in positions)
    if not directory.is_dir():
        raise ValueError(f"frame output directory does not exist: {directory}")
    capture = cv2.VideoCapture(str(video))
    paths = []
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open {video}")
        index = 0
        while len(paths) < len(wanted) and capture.grab():
            if index in wanted:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"cannot decode frame {index} of {video}")
                path = directory / f"{index:06d}.png"
                if not cv2.imwrite(str(path), frame):
                    raise OSError(f"cannot write decoded frame to {path}")
                paths.append(path)
            index += 1
    finally:
        capture.release()
    if len(paths) != len(wanted):
        raise ValueError(
            f"decoded {len(paths)} of {len(wanted)} keyframes from {video}"
        )
    return paths


def write_tum_trajectory(
    path: Path, camera_to_world: np.ndarray, timestamps: np.ndarray
) -> None:
    from scipy.spatial.transform import Rotation

    quaternions = Rotation.from_matrix(
        camera_to_world[:, :3, :3]
    ).as_quat()  # x, y, z, w
    rows = np.concatenate(
        [timestamps[:, None], camera_to_world[:, :3, 3], quaternions], axis=1
    )
    np.savetxt(
        path,
        rows,
        fmt="%.9f",
        header="timestamp tx ty tz qx qy qz qw",
        comments="# ",
    )


def add_trajectory(
    scene,
    centers: np.ndarray,
    points: np.ndarray,
    max_segments: int = 2000,
    center: np.ndarray | None = None,
) -> None:
    """Add the camera path ``centers`` (``(N, 3)``, OpenCV world) to a
    ``reconstruction_scene`` as a thin dark polyline.

    ``reconstruction_scene`` centers the scene on ``center`` (default: the
    points' median) and flips to glTF axes; the path follows suit (pass the
    scene's ``center``). It is resampled to at most ``max_segments`` segments.
    """
    if len(centers) < 2:
        return
    if center is None:
        center = np.median(points, axis=0) if len(points) else np.zeros(3)
    extent = (
        float(np.percentile(np.linalg.norm(points - center, axis=1), 90))
        if len(points)
        else float(np.ptp(centers, axis=0).max() or 1.0)
    )
    keep = np.unique(
        np.linspace(0, len(centers) - 1, min(len(centers), max_segments + 1))
        .round()
        .astype(int)
    )
    positions = (centers[keep] - center) * np.array(
        [1.0, -1.0, -1.0]
    )  # OpenCV -> glTF axes
    edges = np.stack(
        [np.arange(len(positions) - 1), np.arange(1, len(positions))], axis=1
    )
    lengths = np.linalg.norm(
        positions[edges[:, 1]] - positions[edges[:, 0]], axis=1
    )
    edges = edges[lengths > 0]
    if not len(edges):  # the camera never moved
        return
    from loopmap.utils.visualization import wireframe_mesh

    path = wireframe_mesh(positions, edges, radius=0.004 * max(extent, 1e-6))
    path.visual.face_colors = np.tile(
        np.array([40, 40, 40, 255], dtype=np.uint8), (len(path.faces), 1)
    )
    scene.add_geometry(path, geom_name="trajectory")
