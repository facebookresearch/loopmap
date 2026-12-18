# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Export a loopmap-demo directory or a saved LoopMap NPZ pass to Rerun."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
from numpy.lib.npyio import NpzFile
from PIL import Image, ImageDraw, ImageFont

from loopmap.cli._arguments import output_file, positive_int
from loopmap.utils.visualization import select_points

if TYPE_CHECKING:
    import rerun as rr
    import rerun.blueprint as rrb

CAMERA = "world/camera"
TIMELINE = "replay"
REQUIRED_ARRAYS = ("images", "depth", "camera_to_world", "intrinsics", "points")


class _Timing(NamedTuple):
    executed_steps: int
    seconds: float


class _Replay(NamedTuple):
    images: np.ndarray
    depth: np.ndarray
    camera_to_world: np.ndarray
    intrinsics: np.ndarray
    points: np.ndarray
    colors: np.ndarray


def _read_timing(path: Path) -> _Timing:
    """Read the whole model call, including any extra requested decodes."""
    summary = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValueError("summary.json must contain a JSON object")
    steps = summary.get("executed_steps")
    seconds = summary.get("seconds")
    # Reject JSON booleans, which Python treats as integers.
    if type(steps) is not int or steps < 1:
        raise ValueError("executed_steps must be a positive integer")
    if type(seconds) not in (int, float) or not 0 < seconds < math.inf:
        raise ValueError("summary.json must report positive finite seconds")
    return _Timing(steps, seconds)


def _load_replay(
    path: Path, *, max_points: int, max_depth: float | None
) -> _Replay:
    """Keep full-resolution RGB and depth, but only the sampled world points."""
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, NpzFile):
        raise ValueError("expected a LoopMap NPZ archive")
    with archive:
        missing = [key for key in REQUIRED_ARRAYS if key not in archive.files]
        if missing:
            raise ValueError(
                f"NPZ is missing required arrays: {', '.join(missing)}"
            )
        images, depth = archive["images"], archive["depth"]
        poses, intrinsics = archive["camera_to_world"], archive["intrinsics"]
        if depth.ndim != 3 or not depth.size:
            raise ValueError("depth must have nonempty shape (V, H, W)")
        n, h, w = depth.shape
        if images.shape != (n, 3, h, w):
            raise ValueError("images and depth must share the same view grid")
        if poses.shape != (n, 4, 4) or intrinsics.shape != (n, 3, 3):
            raise ValueError("expected one camera pose and intrinsics per view")
        if not np.isfinite(poses).all() or not np.isfinite(intrinsics).all():
            raise ValueError("camera poses and intrinsics must be finite")
        focal_lengths = intrinsics[:, (0, 1), (0, 1)]
        if (focal_lengths <= 0).any():
            raise ValueError("focal lengths must be positive")

        keep = np.isfinite(depth) & (depth > 0)
        if max_depth is not None:
            keep &= depth <= max_depth
        points, colors = select_points(
            archive["points"], images, keep_mask=keep, max_points=max_points
        )
    return _Replay(images, depth, poses, intrinsics, points, colors)


def _blueprint(with_timings: bool) -> rrb.Blueprint:
    import rerun.blueprint as rrb

    # Exclude the depth child from 3D so it does not duplicate the cloud.
    panels = rrb.Horizontal(
        rrb.Spatial2DView(name="Input RGB", origin=f"/{CAMERA}/rgb"),
        rrb.Spatial3DView(
            name="Reconstruction",
            origin="/world",
            contents=["/world/points", "/world/path", f"/{CAMERA}"],
            line_grid=False,
        ),
        rrb.Spatial2DView(name="Relative depth", origin=f"/{CAMERA}/depth"),
        column_shares=[1, 2, 1],
    )
    if with_timings:
        panels = rrb.Vertical(
            rrb.Spatial2DView(name="LoopMap inference", origin="/timings"),
            panels,
            row_shares=[1, 3],
        )
    return rrb.Blueprint(panels, collapse_panels=True)


def _log_timings(
    rec: rr.RecordingStream, replay: _Replay, timing: _Timing
) -> None:
    """Show the batch measurements and expose their numeric values in Rerun."""
    import rerun as rr

    views, height, width = replay.depth.shape
    steps, seconds = timing
    rate = views / seconds
    rec.log(
        "measurements",
        rr.AnyValues(
            views=views,
            executed_steps=steps,
            inference_seconds=seconds,
            views_per_second=rate,
        ),
        static=True,
    )

    titles = ("LoopMap", "Batch inference", "Throughput")
    values = (
        f"{views} views" if views > 1 else "1 view",
        f"{seconds:.2f} s",
        f"{rate:.2f} views/s",
    )
    notes = (
        f"{width} x {height} px",
        f"{steps} refinement passes" if steps > 1 else "1 refinement pass",
        "Batch average",
    )
    canvas = Image.new("RGB", (1920, 204), "#151a1f")
    draw = ImageDraw.Draw(canvas)
    for labels, y, size, color in [
        (titles, 34, 30, "#b8cbd6"),
        (values, 100, 68, "#67eac2"),
        (notes, 172, 28, "#b8cbd6"),
    ]:
        font = ImageFont.load_default(size=size)
        for i, label in enumerate(labels):
            x = i * canvas.width // len(labels) + 28
            draw.text((x, y), label, fill=color, font=font, anchor="lm")
    rec.log("timings", rr.Image(np.asarray(canvas)), static=True)


def _log_scene(rec: rr.RecordingStream, replay: _Replay) -> None:
    import rerun as rr

    # LoopMap poses already use OpenCV axes (right, down, forward).
    rec.log("world", rr.ViewCoordinates.RDF, static=True)
    if len(replay.points):
        cloud = rr.Points3D(replay.points, colors=replay.colors)
        rec.log("world/points", cloud, static=True)
    if len(replay.camera_to_world) > 1:
        centers = replay.camera_to_world[:, :3, 3]
        path = rr.LineStrips3D([centers], colors=[243, 181, 85])
        rec.log("world/path", path, static=True)


def _log_views(
    rec: rr.RecordingStream, replay: _Replay, duration: float
) -> None:
    """Advance the camera, RGB and depth together in input order."""
    import rerun as rr

    views, height, width = replay.depth.shape
    # Share a depth scale and frustum size across views. Estimate both
    # from a subsample so we never sort the full depth stack.
    sample = replay.depth[:, ::8, ::8]
    sample = sample[np.isfinite(sample) & (sample > 0)]
    depth_range = [0, np.percentile(sample, 95)] if sample.size else None
    plane_distance = 0.2 * float(np.median(sample)) if sample.size else None
    for i, pose in enumerate(replay.camera_to_world):
        rec.set_time(TIMELINE, duration=i * duration / views)
        rec.log(
            CAMERA,
            rr.Transform3D(translation=pose[:3, 3], mat3x3=pose[:3, :3]),
            rr.Pinhole(
                image_from_camera=replay.intrinsics[i],
                resolution=[width, height],
                image_plane_distance=plane_distance,
            ),
            rr.AnyValues(view_index=i),
        )
        frame = np.moveaxis(replay.images[i], 0, -1)
        rgb = np.rint(frame.clip(0, 1) * 255).astype(np.uint8)
        rec.log(f"{CAMERA}/rgb", rr.Image(rgb).compress(jpeg_quality=92))
        rec.log(
            f"{CAMERA}/depth",
            rr.DepthImage(
                replay.depth[i],
                depth_range=depth_range,
                colormap=rr.components.Colormap.Viridis,
            ),
        )
    # Hold the last view for the same duration as the others.
    rec.set_time(TIMELINE, duration=duration)
    rec.log("replay", rr.AnyValues(complete=True))


def _save_recording(
    output: Path, replay: _Replay, timing: _Timing | None, duration: float
) -> None:
    import rerun as rr

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / output.name
        # Use a distinct recording ID for each export in the same process.
        rec = rr.RecordingStream("loopmap", recording_id=uuid4())
        try:
            rec.save(target, default_blueprint=_blueprint(timing is not None))
            rec.send_recording_name(output.stem)
            if timing is not None:
                _log_timings(rec, replay, timing)
            _log_scene(rec, replay)
            _log_views(rec, replay, duration)
            rec.flush()
        finally:
            rec.disconnect()
        # Publish only a complete recording, without replacing an existing file.
        os.link(target, output)


def export(
    source: Path,
    output: Path,
    *,
    max_points: int,
    duration: float,
    max_depth: float | None = None,
) -> None:
    """Save a demo run or NPZ pass to a new, self-contained .rrd file."""
    if max_points < 1:
        raise ValueError("--max-points must be positive")
    if not 0 < duration < math.inf:
        raise ValueError("--replay-seconds must be positive and finite")
    if max_depth is not None and not 0 < max_depth < math.inf:
        raise ValueError("--max-depth must be positive and finite")
    output_file(output)
    if output.suffix.lower() != ".rrd" or output.exists():
        raise ValueError("choose a new .rrd output file")

    timing = None
    if source.is_dir():
        timing = _read_timing(source / "summary.json")
        source = source / "K_stop.npz"
    if source.suffix.lower() != ".npz":
        raise ValueError("expected a loopmap-demo directory or .npz archive")
    replay = _load_replay(source, max_points=max_points, max_depth=max_depth)
    _save_recording(output, replay, timing, duration)


def main() -> None:
    """Convert an existing reconstruction without loading a checkpoint."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="loopmap-demo directory or .npz pass"
    )
    parser.add_argument("output", type=Path, help="new .rrd file")
    parser.add_argument(
        "--max-points",
        type=positive_int,
        default=2_000_000,
        help="maximum number of displayed points (default: %(default)s)",
    )
    parser.add_argument(
        "--max-depth",
        type=float,
        help="clip the cloud in relative depth units (default: no limit)",
    )
    parser.add_argument(
        "--replay-seconds",
        type=float,
        default=20,
        help="playback duration in seconds (default: %(default)s)",
    )
    args = parser.parse_args()
    try:
        import rerun as rr

        if not hasattr(rr, "RecordingStream"):
            raise ImportError(
                "Expected rerun-sdk, found a different rerun package"
            )
        rr.set_strict_mode(True)
        export(
            args.source,
            args.output,
            max_points=args.max_points,
            duration=args.replay_seconds,
            max_depth=args.max_depth,
        )
    except ImportError as error:
        parser.error(f'{error}. Install with pip install -e ".[rerun]"')
    except (BadZipFile, EOFError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
