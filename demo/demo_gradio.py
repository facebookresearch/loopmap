#!/usr/bin/env python
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""LoopMap Gradio demo: drop images (or a video), run the refinement loop, and
explore the 3D reconstruction.

    pip install -e ".[demo]"  # in the loopmap micromamba environment
    python demo/demo_gradio.py --checkpoint loopmap.safetensors \\
        [--sky-model skyseg.onnx] [--port 7860] [--share]

The primary result is K_stop, the pass at which the adaptive stopping rule fires
(at most "Max passes"); "Also decode passes" adds further passes of the same
loop, and "Decode all passes" decodes every pass up to "Max passes". The 3D
viewer (``loopmap/utils/viewer.html``, three.js loaded from jsDelivr by the
browser) steps through the decoded passes with a K slider and Play, like the
project page; point size and camera size are set there too. Visualization
controls (frames, cameras, sky and background filters) re-render without running
the model again. The sky filter uses VGGT's sky
segmentation (``loopmap.utils.sky``, ``skyseg.onnx``: --sky-model,
``$LOOPMAP_SKYSEG_MODEL`` or downloaded from Hugging Face); its masks are
computed once per run. Each run's inputs and outputs (``K_stop.npz``,
``K<K>.npz``, uncompressed so many passes save fast; ``scene_K<K>_*.glb``;
``summary.json``) live in a fresh folder under --workdir.

Mode "SLAM (keyframes)" treats the uploads as one long sequence
(``loopmap.slam``, as ``demo/demo_slam.py``): every image, or every frame of
the video at its own frame rate, is part of the sequence; LoopMap runs on
keyframes at a uniform stride from the budget (token budget, max keyframes) and
the frequencies (keyframe rate limits), and every other frame's camera is
interpolated. The viewer shows the keyframes' points and cameras plus the
interpolated camera path; the trajectory of every frame downloads as TUM text
(``trajectory_tum.txt``) and npz (``trajectory.npz``). SLAM outputs live in the
run folder's ``slam/``.

"Continue the loop" runs "More passes" further passes of the shown run (either
mode) from its kept image encoding and latent state, identical to one longer
loop; the --keep-states most recent runs stay in GPU memory, an older run is
first recomputed to where it stopped.
"""

from __future__ import annotations

import argparse
import base64
import collections
import contextlib
import gc
import hashlib
import html
import json
import math
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import NamedTuple, cast
from urllib.parse import quote

import numpy as np
import torch

from loopmap.cli._arguments import add_schedule_arguments
from loopmap.inference import (
    LoopMapper,
    LoopResult,
    LoopState,
    Reconstruction,
    inference_size_hw,
    load_images,
)
from loopmap.models._device import (
    default_device,
    device_empty_cache,
    device_synchronize,
    is_accelerator_device,
    oom_error_types,
)
from loopmap.models.accelerated import ACCELERATE_PRESETS
from loopmap.models.adaptive_stopping import LATENT_TOKEN_RMSE_DEFAULT_CUTOFF
from loopmap.slam import (
    DEFAULT_TOKEN_BUDGET,
    SlamResult,
    add_trajectory,
    extract_video_frames,
    frame_timestamps,
    keyframe_positions,
    keyframe_stride,
    run_keyframe_slam,
    scan_video,
    write_tum_trajectory,
)
from loopmap.utils.colmap import write_colmap_zip
from loopmap.utils.edges import non_edge_masks
from loopmap.utils.sky import SkySegmenter
from loopmap.utils.visualization import (
    FRUSTUM_RGBA,
    reconstruction_scene,
    select_points,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
RECONSTRUCTION_MODE = "Reconstruction"
SLAM_MODE = "SLAM (keyframes)"
GALLERY_LIMIT = 60
EXPORT_FORMATS = [
    ("NumPy (.npz)", "npz"),
    ("3D scene (.glb)", "glb"),
    ("COLMAP (.zip)", "colmap"),
    ("TUM trajectory (.txt, SLAM only)", "tum"),
    ("SLAM trajectory (.npz, SLAM only)", "trajectory_npz"),
]
START_DOWNLOAD = """(markup) => {
    const source = new DOMParser().parseFromString(markup, 'text/html')
        .querySelector('a[download]');
    if (!source) return [];
    const url = new URL(source.getAttribute('href'), window.location.href);
    if (url.origin !== window.location.origin) return [];
    const link = document.createElement('a');
    link.href = url.href;
    link.download = source.getAttribute('download');
    document.body.append(link);
    link.click();
    link.remove();
    return [];
}"""
REPO_DIR = Path(__file__).resolve().parents[1]
UTILS_DIR = REPO_DIR / "loopmap" / "utils"
VIEWER_TEMPLATE = (UTILS_DIR / "viewer.html").read_text(encoding="utf-8")
DEMO_CSS = (UTILS_DIR / "demo.css").read_text(encoding="utf-8")
MASTHEAD = """\
<header class="loopmap-hero">
  <img class="loopmap-logo loopmap-logo-light" src="{light}" alt="LoopMap">
  <img class="loopmap-logo loopmap-logo-dark" src="{dark}" alt="LoopMap">
  <p class="loopmap-kicker">Interactive demo</p>
  <h1>Structure-from-Motion by Looping a Feedforward Transformer</h1>
  <p>Reconstruct a scene from overlapping images or a video. See how it
  changes across passes and where adaptive stopping fires.</p>
</header>
"""
EMPTY_VIEWER = """\
<div class="loopmap-empty-viewer">
  <strong>No reconstruction yet</strong>
  <p>Add images or a video, then select Reconstruct.</p>
</div>
"""


def masthead_html() -> str:
    """Embed the existing wordmarks without a separate asset route."""
    assets = REPO_DIR / "assets"

    def data_uri(name: str) -> str:
        encoded = base64.b64encode((assets / name).read_bytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    return MASTHEAD.format(
        light=data_uri("logo.png"), dark=data_uri("logo_dark.png")
    )


def viewer_html(steps: list[tuple[int, str, Path]], initial: int) -> str:
    """An iframe running the three.js viewer on one GLB per decoded pass.

    ``steps``: ``(pass, label, glb)`` in pass order (GLBs served by Gradio from
    --workdir; the query busts caches); the viewer opens on ``steps[initial]``
    and its K slider / Play step through the others.
    """
    version = time.time_ns()
    entries = [
        {
            "step": step,
            "label": label,
            "url": (
                f"./gradio_api/file={quote(str(glb.resolve()), safe='/')}"
                f"?v={version}"
            ),
        }
        for step, label, glb in steps
    ]
    steps_json = (
        json.dumps(entries)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )
    page = VIEWER_TEMPLATE.replace("__INITIAL__", str(int(initial))).replace(
        "__STEPS__", steps_json
    )
    return (
        f'<iframe title="Interactive 3D reconstruction" '
        f'srcdoc="{html.escape(page, quote=True)}"></iframe>'
    )


MODEL: LoopMapper | None = None
SKY: SkySegmenter | None = None
ARGS: argparse.Namespace | None = None
MODEL_LOCK = threading.Lock()
SKY_LOCK = threading.Lock()
STATES_LOCK = threading.Lock()
_RUN_LOCKS_GUARD = threading.Lock()
_RUN_LOCKS: dict[Path, threading.RLock] = {}
# Loop states of the most recent runs (result folder -> LoopState), so
# "Continue the loop" resumes without recomputing.
STATES: collections.OrderedDict = collections.OrderedDict()


def _run_lock(run: Path) -> threading.RLock:
    """Per-run re-entrant lock serializing file writes within one run folder."""
    key = run.resolve()
    with _RUN_LOCKS_GUARD:
        lock = _RUN_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _RUN_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def _atomic_path(path: Path, *, suffix: str = ".tmp"):
    """Yield a temp path in ``path.parent`` and atomically replace ``path``."""
    fd, raw = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=suffix
    )
    os.close(fd)
    tmp = Path(raw)
    try:
        yield tmp
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _atomic_write_text(
    path: Path, content: str, *, encoding: str = "utf-8"
) -> None:
    with _atomic_path(path) as tmp:
        tmp.write_text(content, encoding=encoding)


def _atomic_savez(path: Path, **arrays) -> None:
    with _atomic_path(path) as tmp, tmp.open("wb") as handle:
        np.savez(handle, **arrays)


def _atomic_save_npy(path: Path, array: np.ndarray) -> None:
    with _atomic_path(path) as tmp, tmp.open("wb") as handle:
        np.save(handle, array)


def _atomic_copy(src: Path, dst: Path) -> None:
    with _atomic_path(dst) as tmp:
        shutil.copyfile(src, tmp)


def _atomic_export_glb(scene, path: Path) -> None:
    with _atomic_path(path, suffix=".glb") as tmp:
        scene.export(tmp, file_type="glb")


def _atomic_write_tum(
    path: Path, camera_to_world: np.ndarray, timestamps: np.ndarray
) -> None:
    with _atomic_path(path) as tmp:
        write_tum_trajectory(tmp, camera_to_world, timestamps)


def _json_safe(value):
    """Replace nonfinite floats with None so JSON stays strictly valid."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _write_summary(path: Path, summary: dict) -> None:
    _atomic_write_text(
        path,
        json.dumps(_json_safe(summary), indent=1, allow_nan=False),
        encoding="utf-8",
    )


def _strip_paths(
    message: str,
    *roots: Path | str | None,
    paths: list[Path] | tuple[Path, ...] = (),
) -> str:
    """Replace known file paths and any path under ``roots`` with basenames."""
    replacements: list[tuple[str, str]] = []
    for path in paths:
        for candidate in (path, path.resolve()):
            replacements.append((str(candidate), path.name))
    replacements.sort(key=lambda item: len(item[0]), reverse=True)
    for full, name in replacements:
        if full:
            message = message.replace(full, name)
    prefixes: list[str] = []
    for root in roots:
        if not root:
            continue
        for candidate in (Path(root), Path(root).resolve()):
            text = str(candidate)
            if text and text not in prefixes:
                prefixes.append(text)
    prefixes.sort(key=len, reverse=True)
    for prefix in prefixes:
        pattern = re.escape(prefix) + r"(?:[/\\][^\s'\":;,)]*)?"
        message = re.sub(
            pattern,
            lambda match: Path(match.group(0)).name or "file",
            message,
        )
    return message


def _resolve_run_dir(run_dir: str) -> Path:
    import gradio as gr

    if not run_dir:
        raise gr.Error("Upload images or a video first.")
    workdir = Path(ARGS.workdir).resolve()
    run = Path(run_dir).resolve()
    if run == workdir or not run.is_relative_to(workdir):
        raise gr.Error("Invalid reconstruction directory.")
    return run


def _resolve_pass_path(run: Path, pass_choice: str) -> Path:
    import gradio as gr

    if not pass_choice:
        raise gr.Error("Select a reconstruction pass first.")
    if pass_choice == "K_stop" or re.fullmatch(
        r"K_stop \(pass [0-9]+\)", pass_choice
    ):
        name = "K_stop"
    elif re.fullmatch(r"K[0-9]+", pass_choice):
        name = pass_choice
    else:
        raise gr.Error("Invalid reconstruction pass.")
    path = (run / f"{name}.npz").resolve()
    if not path.is_relative_to(run):
        raise gr.Error("Invalid reconstruction pass.")
    return path


def _parse_frame_choice(frame_choice: str | None) -> list[int] | None:
    import gradio as gr

    if frame_choice in (None, "", "All"):
        return None
    head = str(frame_choice).split(":", 1)[0].strip()
    if not (head.isascii() and head.isdigit()):
        raise gr.Error("Invalid frame selection.")
    return [int(head)]


def _load_images_or_error(
    paths: list[Path], *, resize_policy: str, run: Path
) -> torch.Tensor:
    import gradio as gr

    try:
        return load_images(
            paths, long_side=ARGS.long_side, resize_policy=resize_policy
        )
    except ValueError as error:
        text = _strip_paths(str(error), ARGS.workdir, run, paths=paths)
        if "aspect ratio" in text:
            raise gr.Error(
                f"{text} Enable 'Stretch mixed aspect ratios' in Settings "
                "to resize differing views."
            ) from error
        raise gr.Error(f"Could not load images: {text}") from error
    except OSError as error:
        text = _strip_paths(str(error), ARGS.workdir, run, paths=paths)
        raise gr.Error(f"Could not read uploaded image: {text}") from error


def keep_state(result_dir: str, state) -> None:
    """Keep ``state`` for ``result_dir``; at most --keep-states stay in GPU
    memory (the oldest is dropped)."""
    with STATES_LOCK:
        STATES[result_dir] = state
        STATES.move_to_end(result_dir)
        while len(STATES) > getattr(ARGS, "keep_states", 4):
            STATES.popitem(last=False)
    device_empty_cache()


def pass_choices(result: Path, stop_step: int) -> list[str]:
    """The Pass choices of a result folder: K_stop first, then every saved
    pass ``K<k>.npz`` in order."""
    steps = sorted(
        int(path.stem[1:])
        for path in result.glob("K*.npz")
        if path.stem[1:].isdigit() and int(path.stem[1:]) != stop_step
    )
    return [f"K_stop (pass {stop_step})"] + [f"K{step}" for step in steps]


def saved_passes(result: Path) -> dict[int, Path]:
    """Every decoded pass of a result folder, by pass number, in order:
    ``K<k>.npz`` and ``K_stop.npz`` (which stands for its own pass)."""
    passes = {
        int(path.stem[1:]): path
        for path in result.glob("K*.npz")
        if path.stem[1:].isdigit()
    }
    stop = result / "K_stop.npz"
    if stop.exists():
        with np.load(stop) as arrays:
            passes[int(arrays["refinement_steps"])] = stop
    return dict(sorted(passes.items()))


def requested_steps(
    decode_text: str, decode_all: bool, first: int, last: int
) -> list[int] | None:
    """The passes to decode besides K_stop: every pass ``first..last`` with
    "Decode all passes", else the "Also decode passes" list (checked against
    ``first..last``)."""
    import gradio as gr

    if decode_all:
        return list(range(first, last + 1))
    try:
        steps = parse_steps(decode_text)
    except ValueError as error:
        raise gr.Error(
            "'Also decode passes' must be comma-separated integers, e.g. "
            f"1,4,8: {error}"
        ) from error
    if steps and (min(steps) < first or max(steps) > last):
        raise gr.Error(
            f"Decoded passes must lie between {first} and Max passes ({last})."
        )
    return steps


def get_model() -> LoopMapper:
    global MODEL
    with MODEL_LOCK:
        if MODEL is None:
            print(f"Loading {ARGS.checkpoint} on {ARGS.device} ...")
            MODEL = LoopMapper.from_checkpoint(
                ARGS.checkpoint,
                device=ARGS.device,
                accelerate=getattr(ARGS, "accelerate", "auto"),
                memory_efficient=getattr(ARGS, "memory_efficient", "auto"),
            )
        return MODEL


def get_sky_segmenter() -> SkySegmenter:
    global SKY
    with SKY_LOCK:
        if SKY is None:
            SKY = SkySegmenter(ARGS.sky_model)
        return SKY


def non_sky_masks(run: Path, images: np.ndarray) -> np.ndarray | None:
    """The run's cached ``(V, H, W)`` non-sky masks (computed on first use), or
    None if sky segmentation is unavailable."""
    import gradio as gr

    cache = run / "non_sky_masks.npy"
    with _run_lock(run):
        if cache.exists():
            return np.load(cache)
        try:
            segmenter = get_sky_segmenter()
            with SKY_LOCK:
                masks = segmenter.non_sky_masks(images)
        except Exception as error:  # noqa: BLE001 - shown to the user; the scene renders without the filter
            gr.Warning(f"Sky filtering unavailable: {error}")
            return None
        _atomic_save_npy(cache, masks)
        return masks


def cached_non_edge_masks(
    source: Path,
    points: np.ndarray,
    camera_to_world: np.ndarray,
    frames: list[int] | None = None,
) -> np.ndarray:
    """Cached ``(V, H, W)`` non-edge masks for one saved pass (invalidated on
    ``.npz`` rewrite). When uncached and restricted to ``frames``, computes
    only those views without writing a partial cache."""
    run = source.parent
    with _run_lock(run):
        version = source.stat().st_mtime_ns
        cache = run / f"non_edge_masks_{source.stem}_{version}.npy"
        if cache.is_file():
            return np.load(cache)
        if frames is not None:
            masks = np.ones(points.shape[:-1], dtype=bool)
            masks[frames] = non_edge_masks(
                points[frames], camera_to_world[frames]
            )
            return masks
        for stale in run.glob(f"non_edge_masks_{source.stem}_*.npy"):
            if stale != cache:
                stale.unlink(missing_ok=True)
        masks = non_edge_masks(points, camera_to_world)
        _atomic_save_npy(cache, masks)
        return masks


def _file_path(item) -> str:
    return (
        item
        if isinstance(item, str)
        else getattr(item, "name", None) or item["name"]
    )


def _extract_sampled_video_frames(
    video: Path, images_dir: Path, video_fps: float
) -> list[Path]:
    """Sample frames from ``video`` into ``images_dir`` as ``video_*.png``."""
    import cv2
    import gradio as gr

    for stale in images_dir.glob("video_*.png"):
        stale.unlink(missing_ok=True)
    capture = cv2.VideoCapture(str(video))
    written: list[Path] = []
    try:
        if not capture.isOpened():
            raise gr.Error(f"Could not open video '{video.name}'.")
        raw_fps = capture.get(cv2.CAP_PROP_FPS)
        source_fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 30.0
        target_fps = float(video_fps or 1.0)
        every = max(1, round(source_fps / max(target_fps, 1e-3)))
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % every == 0:
                out_path = images_dir / f"video_{index:06d}.png"
                if not cv2.imwrite(str(out_path), frame):
                    raise gr.Error(
                        f"Could not write extracted video frame "
                        f"'{out_path.name}'."
                    )
                written.append(out_path)
            index += 1
    finally:
        capture.release()
    return written


def handle_uploads(
    files, video, video_fps: float, mode: str = RECONSTRUCTION_MODE
):
    """Copy the uploads (images and/or frames sampled from a video) into a fresh
    run folder; return it and a preview."""
    image_files = [
        Path(_file_path(item))
        for item in (files or [])
        if Path(_file_path(item)).suffix.lower() in IMAGE_SUFFIXES
    ]
    if not image_files and video is None:
        return "", [], "Upload images to start."
    stamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = Path(ARGS.workdir) / f"{stamp}_{secrets.token_hex(4)}"
    images_dir = run_dir / "images"
    images_dir.mkdir(parents=True)
    seen_names: set[str] = set()
    for idx, path in enumerate(image_files):
        dest_name = path.name
        if dest_name in seen_names:
            dest_name = f"{idx:04d}_{path.name}"
            while dest_name in seen_names:
                dest_name = f"_{dest_name}"
        seen_names.add(dest_name)
        shutil.copy(path, images_dir / dest_name)
    if video is not None:
        # The video itself, for SLAM mode (every frame at its own rate).
        source = Path(_file_path(video))
        copied_video = run_dir / f"input_video{source.suffix.lower()}"
        shutil.copy(source, copied_video)
        if mode != SLAM_MODE:
            _extract_sampled_video_frames(copied_video, images_dir, video_fps)
    paths = sorted(str(path) for path in images_dir.iterdir())
    video_note = (
        " (SLAM mode uses every frame of the video)"
        if video is not None
        else ""
    )
    return (
        str(run_dir),
        capped_gallery(paths),
        f"{len(paths)} images ready{video_note}. Set the loop options and "
        "click Reconstruct.",
    )


def capped_gallery(items: list) -> list:
    """At most ``GALLERY_LIMIT`` gallery items, evenly strided (first and last
    kept)."""
    if len(items) <= GALLERY_LIMIT:
        return list(items)
    stride = -(-len(items) // GALLERY_LIMIT)
    return [items[index] for index in keyframe_positions(len(items), stride)]


def inputs_preview(
    run_dir: str, mode: str, video_fps: float = 1.0
) -> tuple[list, str]:
    """The Inputs gallery and message for a run in ``mode``.

    Reconstruction mode, and SLAM mode on images, preview the images the run
    uses. SLAM mode on a video uses every frame of the video, not the frames
    sampled for Reconstruction mode, so the gallery stays empty until a run
    shows its keyframes.
    """
    if not run_dir:
        return [], "Upload images to start."
    run = _resolve_run_dir(run_dir)
    images, video = sequence_source(run)
    if mode == SLAM_MODE and video is not None:
        import cv2
        import gradio as gr

        capture = cv2.VideoCapture(str(video))
        try:
            if not capture.isOpened():
                raise gr.Error(f"Could not open video '{video.name}'.")
            frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            raw_fps = capture.get(cv2.CAP_PROP_FPS)
        finally:
            capture.release()
        fps = raw_fps if math.isfinite(raw_fps) and raw_fps > 0 else 0.0
        rate = f" at {fps:g} Hz" if fps else ""
        return [], (
            f"SLAM mode: every frame of the video (about {frames} frames"
            f"{rate}) is part of the sequence; the keyframes appear in Inputs "
            "after Reconstruct."
        )
    if mode != SLAM_MODE and video is not None:
        images_dir = run / "images"
        if not any(images_dir.glob("video_*.png")):
            with _run_lock(run):
                if not any(images_dir.glob("video_*.png")):
                    _extract_sampled_video_frames(video, images_dir, video_fps)
            images, _ = sequence_source(run)
    note = (
        f"SLAM mode: these {len(images)} images are the sequence; the "
        "keyframes appear in Inputs after Reconstruct."
        if mode == SLAM_MODE
        else f"{len(images)} images ready. Set the loop options and click "
        "Reconstruct."
    )
    return capped_gallery([str(path) for path in images]), note


def handle_uploads_and_reset(
    files, video, video_fps: float, mode: str = RECONSTRUCTION_MODE
):
    """``handle_uploads`` with the Inputs preview of ``mode``
    (``inputs_preview``) and an empty result folder (new inputs, no result
    yet)."""
    run_dir, _, _ = handle_uploads(files, video, video_fps, mode=mode)
    gallery, message = inputs_preview(run_dir, mode, video_fps=video_fps)
    return run_dir, gallery, message, ""


def resample_video(
    run_dir: str, video_fps: float, mode: str = RECONSTRUCTION_MODE
) -> tuple[list, str]:
    """Resample Reconstruction frames from the run's existing video."""
    if not run_dir:
        return [], "Upload images to start."
    if mode == SLAM_MODE:
        return inputs_preview(run_dir, mode, video_fps=video_fps)
    run = _resolve_run_dir(run_dir)
    _, video = sequence_source(run)
    if video is not None:
        with _run_lock(run):
            _extract_sampled_video_frames(video, run / "images", video_fps)
    return inputs_preview(run_dir, mode, video_fps=video_fps)


def switch_mode(mode: str, run_dir: str, video_fps: float = 1.0):
    """Mode switch: SLAM settings shown only in SLAM mode, the video
    subsampling slider only outside it (SLAM uses every frame), and the
    Inputs preview of the mode."""
    import gradio as gr

    gallery, message = inputs_preview(run_dir, mode, video_fps=video_fps)
    return (
        gr.update(visible=mode == SLAM_MODE),
        gr.update(visible=mode != SLAM_MODE),
        gallery,
        message,
    )


def parse_steps(text: str) -> list[int] | None:
    values = [
        int(value)
        for value in (text or "").replace(" ", "").split(",")
        if value
    ]
    return values or None


def render(
    run_dir: str,
    pass_choice: str,
    frame_choice: str,
    show_cameras: bool,
    mask_sky: bool,
    filter_black: bool,
    filter_white: bool,
    filter_edges: bool,
):
    """Write one GLB per decoded pass for the display filters and return the
    viewer (opened on the chosen pass; its K slider steps through all of
    them), the chosen pass's npz and its GLB.

    Every pass's scene shares the K_stop pass's center and camera size, so
    stepping keeps the view. GLBs are cached per filter setting and result
    (``scene_K<k>_<key>.glb``); with N passes each holds at most
    ``max(--max-points / N, 200,000)`` points.
    """
    import gradio as gr

    if not run_dir or not pass_choice:
        return EMPTY_VIEWER, None, None
    run = _resolve_run_dir(run_dir)
    npz_path = _resolve_pass_path(run, pass_choice)
    frames = _parse_frame_choice(frame_choice)
    with _run_lock(run):
        passes = saved_passes(run)
        stop_npz = run / "K_stop.npz"
        if not npz_path.exists() or not passes or not stop_npz.exists():
            return EMPTY_VIEWER, None, None
        with np.load(npz_path) as arrays:
            shown = int(arrays["refinement_steps"])
        with np.load(stop_npz) as arrays:
            stop_pass = int(arrays["refinement_steps"])
            num_views = int(arrays["points"].shape[0])
        if frames is not None and frames[0] >= num_views:
            raise gr.Error("Selected frame is out of range.")
        max_points = min(
            ARGS.max_points, max(ARGS.max_points // len(passes), 200_000)
        )
        key = hashlib.sha1(
            json.dumps(
                [
                    frame_choice,
                    bool(show_cameras),
                    FRUSTUM_RGBA if show_cameras else None,
                    bool(mask_sky),
                    bool(filter_black),
                    bool(filter_white),
                    bool(filter_edges),
                    max_points,
                    [
                        (step, path.name, path.stat().st_mtime_ns)
                        for step, path in passes.items()
                    ],
                ]
            ).encode()
        ).hexdigest()[:12]
        for stale in run.glob("scene_*.glb"):
            if not stale.stem.endswith(key):
                stale.unlink(missing_ok=True)
        trajectory_npz = run / "trajectory.npz"
        shared: dict = {}  # the K_stop pass's center and camera size

        def selected(path: Path):
            with np.load(path) as arrays:
                data = {name: arrays[name] for name in arrays.files}
            if frames is not None and frames[0] >= data["points"].shape[0]:
                raise gr.Error("Selected frame is out of range.")
            keep_mask = non_sky_masks(run, data["images"]) if mask_sky else None
            if filter_edges:
                edges = cached_non_edge_masks(
                    path,
                    data["points"],
                    data["camera_to_world"],
                    frames=frames,
                )
                keep_mask = edges if keep_mask is None else keep_mask & edges
            points, colors = select_points(
                data["points"],
                data["images"],
                keep_mask=keep_mask,
                frames=frames,
                filter_black_background=filter_black,
                filter_white_background=filter_white,
                max_points=max_points,
            )
            return data, points, colors

        def export_scene(
            step: int,
            glb: Path,
            data: dict[str, np.ndarray],
            points: np.ndarray,
            colors: np.ndarray,
        ) -> None:
            cameras = (
                (
                    data["camera_to_world"],
                    data["intrinsics"],
                    tuple(data["images"].shape[-2:]),
                )
                if show_cameras
                else (None, None, None)
            )
            scene = reconstruction_scene(points, colors, *cameras, **shared)
            if show_cameras and trajectory_npz.exists():
                # SLAM mode: every frame's interpolated camera path for this
                # pass.
                with np.load(trajectory_npz) as arrays:
                    trajectory_key = (
                        "camera_to_world"
                        if step == stop_pass
                        else f"camera_to_world_K{step}"
                    )
                    if trajectory_key in arrays.files:
                        add_trajectory(
                            scene,
                            arrays[trajectory_key][:, :3, 3],
                            points,
                            center=shared["center"],
                        )
            _atomic_export_glb(scene, glb)

        def set_shared_frame(reference: np.ndarray) -> None:
            center = (
                np.median(reference, axis=0) if len(reference) else np.zeros(3)
            )
            extent = (
                float(
                    np.percentile(
                        np.linalg.norm(reference - center, axis=1), 90
                    )
                )
                if len(reference)
                else 1.0
            )
            shared.update(center=center, camera_scale=0.1 * max(extent, 1e-6))

        steps = []
        stop_selected = None
        for step, path in passes.items():
            glb = run / f"scene_K{step}_{key}.glb"
            label = f"K = {step}" + (" (K_stop)" if step == stop_pass else "")
            steps.append((step, label, glb))
            if glb.exists():
                continue
            if not shared:
                stop_selected = selected(stop_npz)
                _, reference, _ = stop_selected
                set_shared_frame(reference)
            # Reuse the K_stop selection for framing and export (D137628517).
            if path == stop_npz and stop_selected is not None:
                data, points, colors = stop_selected
                stop_selected = None
            else:
                data, points, colors = selected(path)
            export_scene(step, glb, data, points, colors)
        initial = list(passes).index(shown)
        return (
            viewer_html(steps, initial),
            str(npz_path),
            str(steps[initial][2]),
        )


def _export_colmap(
    source: Path,
    mask_sky: bool,
    filter_black: bool,
    filter_white: bool,
    filter_edges: bool,
) -> Path:
    run = source.parent
    filters = "".join(
        str(int(option))
        for option in (mask_sky, filter_black, filter_white, filter_edges)
    )
    with _run_lock(run):
        version = source.stat().st_mtime_ns
        output = run / f"colmap_v2_{source.stem}_{filters}_{version}.zip"
        if not output.is_file():
            with (
                _atomic_path(output, suffix=".zip") as tmp_path,
                np.load(source, allow_pickle=False) as data,
            ):
                images = data["images"]
                keep_mask = non_sky_masks(run, images) if mask_sky else None
                if filter_edges:
                    edges = cached_non_edge_masks(
                        source, data["points"], data["camera_to_world"]
                    )
                    keep_mask = (
                        edges if keep_mask is None else keep_mask & edges
                    )
                write_colmap_zip(
                    tmp_path,
                    camera_to_world=data["camera_to_world"],
                    intrinsics=data["intrinsics"],
                    points=data["points"],
                    images=images,
                    keep_mask=keep_mask,
                    filter_black=filter_black,
                    filter_white=filter_white,
                )
        return output


def _export_tum(run: Path, source: Path) -> Path:
    """Export the selected pass's TUM trajectory from ``trajectory.npz``."""
    import gradio as gr

    trajectory_npz = run / "trajectory.npz"
    if trajectory_npz.is_file():
        with _run_lock(run):
            with np.load(source, allow_pickle=False) as arrays:
                step = int(arrays["refinement_steps"])
            with np.load(trajectory_npz, allow_pickle=False) as arrays:
                stop_step = (
                    int(arrays["stop_step"])
                    if "stop_step" in arrays.files
                    else None
                )
                if step == stop_step and "camera_to_world" in arrays.files:
                    poses = arrays["camera_to_world"]
                elif f"camera_to_world_K{step}" in arrays.files:
                    poses = arrays[f"camera_to_world_K{step}"]
                else:
                    raise gr.Error(
                        f"No SLAM trajectory is available for pass K{step}."
                    )
                timestamps = arrays["timestamps"]
            output = run / f"trajectory_tum_K{step}.txt"
            if (
                not output.is_file()
                or output.stat().st_mtime_ns < trajectory_npz.stat().st_mtime_ns
            ):
                _atomic_write_tum(output, poses, timestamps)
            return output
    legacy = run / "trajectory_tum.txt"
    if legacy.is_file():
        return legacy
    raise gr.Error("TUM trajectory export requires a SLAM reconstruction.")


def export_result(
    run_dir: str,
    pass_choice: str,
    export_format: str,
    frame_choice: str,
    show_cameras: bool,
    mask_sky: bool,
    filter_black: bool,
    filter_white: bool,
    filter_edges: bool,
) -> str:
    """Prepare one export and return a browser-origin-relative download link."""
    import gradio as gr

    if not run_dir or not pass_choice:
        raise gr.Error("Reconstruct a scene and select a pass first.")
    run = _resolve_run_dir(run_dir)
    source = _resolve_pass_path(run, pass_choice)
    if not source.is_file():
        raise gr.Error("The selected pass is no longer available.")
    if export_format == "npz":
        output = source
    elif export_format == "glb":
        _, _, glb = render(
            str(run),
            pass_choice,
            frame_choice,
            show_cameras,
            mask_sky,
            filter_black,
            filter_white,
            filter_edges,
        )
        if glb is None:
            raise gr.Error("There is no scene for the selected pass.")
        output = Path(glb)
    elif export_format == "colmap":
        output = _export_colmap(
            source, mask_sky, filter_black, filter_white, filter_edges
        )
    elif export_format == "tum":
        output = _export_tum(run, source)
    elif export_format == "trajectory_npz":
        output = run / "trajectory.npz"
        if not output.is_file():
            raise gr.Error(
                "SLAM trajectory export requires a SLAM reconstruction."
            )
    else:
        raise gr.Error("Select a supported export format.")
    output = output.resolve()
    if not output.is_relative_to(run) or not output.is_file():
        raise gr.Error("The export is not available.")
    # Use the browser's current origin, rather than one inferred by Gradio
    # from an upstream proxy request or a temporary file component.
    url = f"./gradio_api/file={quote(str(output), safe='/')}"
    filename = html.escape(output.name, quote=True)
    return f'<a href="{url}" download="{filename}">Download {filename}</a>'


def _reconstruction_inputs(run: Path) -> list[Path]:
    import gradio as gr

    paths, video = sequence_source(run)
    if not paths and video is not None:
        with _run_lock(run):
            paths, video = sequence_source(run)
            if not paths and video is not None:
                _extract_sampled_video_frames(video, run / "images", 1.0)
                paths, _ = sequence_source(run)
    if not paths:
        raise gr.Error("Upload images or a video first.")
    return paths


def reconstruct(
    run_dir: str,
    max_steps: float,
    decode_text: str,
    cutoff: float,
    patience: float,
    show_cameras: bool,
    mask_sky: bool,
    filter_black: bool,
    filter_white: bool,
    filter_edges: bool,
    decode_all: bool = False,
    stretch_mixed_aspect: bool = False,
    accelerate: str | None = None,
    memory_efficient: str | bool | None = None,
):
    """Run the loop on the run folder's images, save every decoded pass, and
    render K_stop."""
    import gradio as gr

    run = _resolve_run_dir(run_dir)
    paths = _reconstruction_inputs(run)
    max_steps = int(max_steps)
    decode_steps = requested_steps(decode_text, decode_all, 1, max_steps)

    resize_policy = "stretch" if stretch_mixed_aspect else "strict"
    images = _load_images_or_error(paths, resize_policy=resize_policy, run=run)
    rule = {
        "criterion": "latent_token_rmse",
        "cutoff": float(cutoff),
        "patience": int(patience),
    }
    acc_opt = accelerate or getattr(ARGS, "accelerate", "auto")
    mem_opt = (
        getattr(ARGS, "memory_efficient", "auto")
        if memory_efficient is None
        else memory_efficient
    )
    started = time.perf_counter()
    try:
        model = get_model()
        with MODEL_LOCK:
            with torch.inference_mode():
                result = model.loop(
                    images,
                    max_steps=max_steps,
                    decode_steps=decode_steps,
                    adaptive_stopping=rule,
                    accelerate=acc_opt,
                    memory_efficient=mem_opt,
                    return_state=True,
                )
            device_synchronize()
    except oom_error_types() as error:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise gr.Error(
            "GPU out of memory. Try fewer images or fewer passes."
        ) from error
    except (ValueError, RuntimeError, OSError) as error:
        text = _strip_paths(str(error), ARGS.workdir, run, paths=paths)
        raise gr.Error(f"Reconstruction failed: {text}") from error
    elapsed = time.perf_counter() - started

    image_array = images.numpy()
    names = [path.name for path in paths]
    choices = [f"K_stop (pass {result.stop_step})"]
    written = {"K_stop.npz"}
    with _run_lock(run):
        _atomic_savez(
            run / "K_stop.npz",
            images=image_array,
            frames=np.array(names),
            **result.primary.to_numpy(),
        )
        for step in sorted(set(decode_steps or ())):
            if step == result.stop_step:
                continue
            filename = f"K{step}.npz"
            _atomic_savez(
                run / filename,
                images=image_array,
                frames=np.array(names),
                **result.reconstructions[step].to_numpy(),
            )
            written.add(filename)
            choices.append(f"K{step}")
        for stale in run.glob("K*.npz"):
            if stale.name not in written:
                stale.unlink(missing_ok=True)
                for stale_mask in run.glob(
                    f"non_edge_masks_{stale.stem}_*.npy"
                ):
                    stale_mask.unlink(missing_ok=True)
        summary = {
            "images": names,
            "resolution_hw": list(images.shape[-2:]),
            "max_steps": max_steps,
            "stop_step": result.stop_step,
            "stopped": result.stopped,
            "executed_steps": result.executed_steps,
            "decoded_steps": sorted(result.reconstructions),
            "stopping_rule": rule,
            "accelerate": acc_opt,
            "memory_efficient": mem_opt,
            "signals": result.signals,
            "seconds": elapsed,
        }
        _write_summary(run / "summary.json", summary)
    keep_state(str(run), result.state)
    del result
    gc.collect()
    device_empty_cache()

    fired = (
        "the stopping rule fired"
        if summary["stopped"]
        else f"the rule did not fire within {max_steps} passes"
    )
    signals = ", ".join(
        "nan"
        if value is None or not math.isfinite(float(value))
        else f"{float(value):.3f}"
        for value in summary["signals"]
    )
    log = (
        f"{len(paths)} images at {images.shape[-2]}x{images.shape[-1]}: "
        f"K_stop = {summary['stop_step']} ({fired}); "
        f"{summary['executed_steps']} passes in {elapsed:.1f} "
        f"s.\nLatent-token RMSE per pass (from pass 2; cutoff {cutoff:g}): "
        f"{signals}"
    )
    frame_choices = ["All"] + [
        f"{index}: {name}" for index, name in enumerate(names)
    ]
    viewer, npz, glb = render(
        str(run),
        choices[0],
        "All",
        show_cameras,
        mask_sky,
        filter_black,
        filter_white,
        filter_edges,
    )
    return (
        viewer,
        npz,
        glb,
        log,
        gr.update(choices=choices, value=choices[0]),
        gr.update(choices=frame_choices, value="All"),
    )


def sequence_source(run: Path) -> tuple[list[Path], Path | None]:
    """The run's uploaded images and its video (None without one)."""
    images_dir = run / "images"
    images = (
        sorted(
            path
            for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if images_dir.is_dir()
        else []
    )
    videos = sorted(path for path in run.glob("input_video*") if path.is_file())
    return images, videos[0] if videos else None


class _SlamSource(NamedTuple):
    num_frames: int
    source_hw: tuple[int, int]
    stream_hz: float | None
    timestamps: np.ndarray
    timestamp_source: str
    frame_names: list[str]
    source: str


def _inspect_slam_source(
    run: Path, images: list[Path], video: Path | None, stream_fps_val: float
) -> _SlamSource:
    import gradio as gr

    if video is not None:
        try:
            info = scan_video(video)
        except (ValueError, OSError) as error:
            text = _strip_paths(str(error), ARGS.workdir, run, paths=(video,))
            raise gr.Error(
                f"Could not read video '{video.name}': {text}"
            ) from error
        num_frames, source_hw = info.num_frames, info.size_hw
        stream_hz = info.fps or (stream_fps_val or None)
        try:
            timestamps, timestamp_source = info.timeline()
            if timestamp_source == "frame_index" and stream_hz is not None:
                timestamps = frame_timestamps(num_frames, stream_hz)
                timestamp_source = "fps_override"
        except ValueError as error:
            raise gr.Error(f"Invalid video timeline: {error}") from error
        frame_names = [f"{index:06d}" for index in range(num_frames)]
        source = f"video, {stream_hz:g} Hz" if stream_hz else "video"
    else:
        from PIL import Image, ImageOps

        num_frames, stream_hz = len(images), (stream_fps_val or None)
        try:
            timestamps = frame_timestamps(num_frames, stream_hz)
        except ValueError as error:
            raise gr.Error(f"Invalid image sequence rate: {error}") from error
        timestamp_source = (
            "image_fps" if stream_hz is not None else "frame_index"
        )
        try:
            with Image.open(images[0]) as first:
                oriented = ImageOps.exif_transpose(first)
                source_hw = (oriented.height, oriented.width)
        except (ValueError, OSError) as error:
            text = _strip_paths(
                str(error), ARGS.workdir, run, paths=(images[0],)
            )
            raise gr.Error(
                f"Could not read image '{images[0].name}': {text}"
            ) from error
        frame_names = [path.name for path in images]
        source = f"images, {stream_hz:g} Hz" if stream_hz else "images"
    if num_frames == 0:
        raise gr.Error("The video has no frames.")
    return _SlamSource(
        num_frames=num_frames,
        source_hw=source_hw,
        stream_hz=stream_hz,
        timestamps=timestamps,
        timestamp_source=timestamp_source,
        frame_names=frame_names,
        source=source,
    )


def _select_slam_keyframes(
    num_frames: int,
    source_hw: tuple[int, int],
    stream_hz: float | None,
    token_budget_val: int,
    max_keyframes_val: int,
    keyframe_hz_val: float,
    min_keyframe_hz_val: float,
) -> tuple[int, int, int, list[int]]:
    import gradio as gr

    try:
        height, width = inference_size_hw(*source_hw, long_side=ARGS.long_side)
    except ValueError as error:
        raise gr.Error(f"Invalid input dimensions: {error}") from error
    patches_per_frame = (height // 16) * (width // 16)
    try:
        stride = keyframe_stride(
            num_frames,
            patches_per_frame,
            token_budget=token_budget_val or None,
            max_keyframes=max_keyframes_val or None,
            stream_hz=stream_hz,
            keyframe_hz=keyframe_hz_val or None,
            min_keyframe_hz=min_keyframe_hz_val or None,
        )
    except ValueError as error:
        raise gr.Error(f"Keyframe selection: {error}") from error
    keyframes = keyframe_positions(num_frames, stride)
    return height, width, stride, keyframes


def _prepare_slam_keyframes(
    run: Path,
    result_dir: Path,
    images: list[Path],
    video: Path | None,
    keyframes: list[int],
) -> list[Path]:
    import gradio as gr

    with _run_lock(result_dir):
        if result_dir.exists():
            shutil.rmtree(result_dir)
        result_dir.mkdir()
        if video is not None:
            try:
                keyframe_paths = extract_video_frames(
                    video, keyframes, result_dir
                )
            except (ValueError, OSError) as error:
                text = _strip_paths(
                    str(error), ARGS.workdir, run, paths=(video,)
                )
                raise gr.Error(
                    f"Could not extract video keyframes from '{video.name}': "
                    f"{text}"
                ) from error
        else:
            keyframe_paths = [images[position] for position in keyframes]
    return keyframe_paths


def _run_slam_inference(
    run: Path,
    keyframe_paths: list[Path],
    keyframe_images: torch.Tensor,
    keyframes: list[int],
    num_frames: int,
    max_steps: int,
    decode_steps: list[int] | None,
    rule: dict,
    timestamps: np.ndarray,
    memory_efficient: bool,
    accelerate: str | None = None,
) -> tuple[SlamResult, float, str, str | bool]:
    import gradio as gr

    acc_opt = accelerate or getattr(ARGS, "accelerate", "auto")
    cli_mem = getattr(ARGS, "memory_efficient", "auto")
    if memory_efficient:
        mem_opt = "offload" if cli_mem == "offload" else "low_vram"
    else:
        mem_opt = cli_mem
    started = time.perf_counter()
    try:
        model = get_model()
        with MODEL_LOCK:
            with torch.inference_mode():
                result = run_keyframe_slam(
                    model,
                    keyframe_images,
                    keyframes,
                    num_frames,
                    max_steps=max_steps,
                    decode_steps=decode_steps,
                    adaptive_stopping=rule,
                    accelerate=acc_opt,
                    memory_efficient=mem_opt,
                    timestamps=timestamps,
                    return_state=True,
                )
            device_synchronize()
    except oom_error_types() as error:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise gr.Error(
            "GPU out of memory. Try fewer keyframes, a smaller token budget, "
            "or enable memory-efficient inference."
        ) from error
    except (ValueError, RuntimeError, OSError) as error:
        text = _strip_paths(str(error), ARGS.workdir, run, paths=keyframe_paths)
        raise gr.Error(f"SLAM reconstruction failed: {text}") from error
    elapsed = time.perf_counter() - started
    return result, elapsed, acc_opt, mem_opt


def _save_slam_outputs(
    result_dir: Path,
    result: SlamResult,
    image_array: np.ndarray,
    keyframe_names: np.ndarray,
    keyframes: list[int],
    frame_names: list[str],
    timestamps: np.ndarray,
    timestamp_source: str,
    choices: list[str],
) -> Path:
    loop = result.loop
    for step, reconstruction in sorted(loop.reconstructions.items()):
        name = "K_stop" if step == loop.stop_step else f"K{step}"
        _atomic_savez(
            result_dir / f"{name}.npz",
            images=image_array,
            frames=keyframe_names,
            keyframes=keyframes,
            **reconstruction.to_numpy(),
        )
        if name != "K_stop":
            choices.append(name)
    choices.insert(0, f"K_stop (pass {loop.stop_step})")
    _atomic_savez(
        result_dir / "trajectory.npz",
        camera_to_world=result.camera_to_world,
        intrinsics=result.intrinsics,
        is_keyframe=result.is_keyframe,
        keyframes=keyframes,
        frames=np.array(frame_names),
        timestamps=result.timestamps,
        timestamp_source=timestamp_source,
        stop_step=loop.stop_step,
        trajectory_step=result.trajectory_step,
        **{
            f"camera_to_world_K{step}": poses
            for step, poses in result.trajectories.items()
            if step != loop.stop_step
        },
    )
    tum = result_dir / "trajectory_tum.txt"
    _atomic_write_tum(tum, result.camera_to_world, timestamps)
    return tum


def reconstruct_slam(
    run_dir: str,
    max_steps: float,
    decode_text: str,
    cutoff: float,
    patience: float,
    stream_fps: float,
    token_budget: float,
    max_keyframes: float,
    keyframe_hz: float,
    min_keyframe_hz: float,
    memory_efficient: bool,
    show_cameras: bool,
    mask_sky: bool,
    filter_black: bool,
    filter_white: bool,
    filter_edges: bool,
    decode_all: bool = False,
    stretch_mixed_aspect: bool = False,
    accelerate: str | None = None,
):
    """SLAM mode: keyframes at a uniform stride from the budget and the
    frequencies, LoopMap on them, every other frame's camera interpolated.

    Returns the viewer, the K_stop npz, the GLB, the log, the pass and frame
    dropdown updates, the result folder (``<run>/slam``), the TUM trajectory
    and the keyframes for the Inputs gallery (captioned with their frames).
    """
    import gradio as gr

    run = _resolve_run_dir(run_dir)
    images, video = sequence_source(run)
    if video is None and not images:
        raise gr.Error("Upload images or a video first.")
    max_steps = int(max_steps)
    decode_steps = requested_steps(decode_text, decode_all, 1, max_steps)

    stream_fps_val = float(stream_fps or 0)
    token_budget_val = int(token_budget or 0)
    max_keyframes_val = int(max_keyframes or 0)
    keyframe_hz_val = float(keyframe_hz or 0)
    min_keyframe_hz_val = float(min_keyframe_hz or 0)

    slam_source = _inspect_slam_source(run, images, video, stream_fps_val)
    height, width, stride, keyframes = _select_slam_keyframes(
        slam_source.num_frames,
        slam_source.source_hw,
        slam_source.stream_hz,
        token_budget_val,
        max_keyframes_val,
        keyframe_hz_val,
        min_keyframe_hz_val,
    )

    result_dir = run / "slam"
    keyframe_paths = _prepare_slam_keyframes(
        run, result_dir, images, video, keyframes
    )
    resize_policy = "stretch" if stretch_mixed_aspect else "strict"
    keyframe_images = _load_images_or_error(
        keyframe_paths, resize_policy=resize_policy, run=run
    )

    rule = {
        "criterion": "latent_token_rmse",
        "cutoff": float(cutoff),
        "patience": int(patience),
    }
    result, elapsed, acc_opt, mem_opt = _run_slam_inference(
        run,
        keyframe_paths,
        keyframe_images,
        keyframes,
        slam_source.num_frames,
        max_steps,
        decode_steps,
        rule,
        slam_source.timestamps,
        memory_efficient,
        accelerate=accelerate,
    )

    loop = result.loop
    image_array = keyframe_images.numpy()
    keyframe_names = np.array(
        [slam_source.frame_names[index] for index in keyframes]
    )
    choices = []
    with _run_lock(result_dir):
        tum = _save_slam_outputs(
            result_dir,
            result,
            image_array,
            keyframe_names,
            keyframes,
            slam_source.frame_names,
            slam_source.timestamps,
            slam_source.timestamp_source,
            choices,
        )
        summary = {
            "source": slam_source.source,
            "num_frames": slam_source.num_frames,
            "stream_hz": slam_source.stream_hz,
            "resolution_hw": [height, width],
            "stride": stride,
            "num_keyframes": len(keyframes),
            "keyframe_selection": {
                "token_budget": token_budget_val or None,
                "max_keyframes": max_keyframes_val or None,
                "keyframe_hz": keyframe_hz_val or None,
                "min_keyframe_hz": min_keyframe_hz_val or None,
            },
            "max_steps": max_steps,
            "stopping_rule": rule,
            "stop_step": loop.stop_step,
            "stopped": loop.stopped,
            "executed_steps": loop.executed_steps,
            "decoded_steps": sorted(loop.reconstructions),
            "signals": loop.signals,
            "accelerate": acc_opt,
            "memory_efficient": mem_opt,
            "seconds": elapsed,
        }
        _write_summary(result_dir / "summary.json", summary)
    keep_state(str(result_dir), loop.state)
    del result, loop
    gc.collect()
    device_empty_cache()

    rate = (
        f" ({slam_source.stream_hz / stride:.2f} keyframes/s)"
        if slam_source.stream_hz
        else ""
    )
    fired = (
        "the stopping rule fired"
        if summary["stopped"]
        else f"the rule did not fire within {max_steps} passes"
    )
    log = (
        f"SLAM: {slam_source.num_frames} frames ({slam_source.source}) "
        f"at {height}x{width}: stride {stride} -> {len(keyframes)} "
        f"keyframes{rate}. K_stop = {summary['stop_step']} ({fired}); "
        f"{summary['executed_steps']} passes over the keyframes in "
        f"{elapsed:.1f} s. The other "
        f"{slam_source.num_frames - len(keyframes)} frames' cameras "
        "are interpolated (dark line in the viewer)."
    )
    frame_choices = ["All"] + [
        f"{index}: {name}" for index, name in enumerate(keyframe_names)
    ]
    viewer, npz, glb = render(
        str(result_dir),
        choices[0],
        "All",
        show_cameras,
        mask_sky,
        filter_black,
        filter_white,
        filter_edges,
    )
    return (
        viewer,
        npz,
        glb,
        log,
        gr.update(choices=choices, value=choices[0]),
        gr.update(choices=frame_choices, value="All"),
        str(result_dir),
        str(tum),
        capped_gallery(
            [
                (str(path), f"keyframe {index}: frame {position}")
                for index, (path, position) in enumerate(
                    zip(keyframe_paths, keyframes, strict=True)
                )
            ]
        ),
    )


def save_pass(result: Path, name: str, reconstruction, template: dict) -> None:
    """Save ``reconstruction`` as ``<name>.npz`` with the run's images, frame
    names (and keyframe positions) from ``template``."""
    extras = {
        key: template[key]
        for key in ("images", "frames", "keyframes")
        if key in template
    }
    _atomic_savez(result / f"{name}.npz", **extras, **reconstruction.to_numpy())


class _ResumeResult(NamedTuple):
    continued: LoopResult | SlamResult
    loop: LoopResult
    state: LoopState | None
    initial_stop: Reconstruction | None
    initial_slam: tuple[np.ndarray, np.ndarray, int] | None
    elapsed: float


def _resume_loop(
    result: Path,
    result_dir: str,
    summary: dict,
    template: dict[str, np.ndarray],
    trajectory: dict[str, np.ndarray] | None,
    done: int,
    total: int,
    decode_all: bool,
) -> _ResumeResult:
    import gradio as gr

    slam = trajectory is not None

    # Runs saved before accelerated inference existed lack "accelerate" in
    # summary.json; default those legacy runs to "off" so recomputation uses
    # the unaccelerated schedule (up to the loaded mapper's weight format).
    acc_opt = summary.get("accelerate", "off")
    raw_mem = summary.get("memory_efficient", "off")
    mem_opt = (
        ("on" if raw_mem else "off") if isinstance(raw_mem, bool) else raw_mem
    )

    def refine(
        images, *, max_steps, decode_steps, adaptive_stopping=None, resume=None
    ):
        if trajectory is not None:
            return run_keyframe_slam(
                model,
                images,
                trajectory["keyframes"],
                len(trajectory["frames"]),
                timestamps=trajectory["timestamps"],
                max_steps=max_steps,
                decode_steps=decode_steps,
                adaptive_stopping=adaptive_stopping,
                accelerate=acc_opt,
                memory_efficient=mem_opt,
                resume=resume,
                return_state=True,
            )
        return model.loop(
            images,
            resume=resume,
            max_steps=max_steps,
            decode_steps=decode_steps,
            adaptive_stopping=adaptive_stopping,
            accelerate=acc_opt,
            memory_efficient=mem_opt,
            return_state=True,
        )

    started = time.perf_counter()
    initial_stop = None
    initial_slam = None
    try:
        model = get_model()
        with MODEL_LOCK:
            with torch.inference_mode():
                with STATES_LOCK:
                    state = STATES.get(str(result)) or STATES.get(result_dir)
                if state is None or state.steps_done != done:
                    initial = refine(
                        torch.from_numpy(template["images"]),
                        max_steps=done,
                        decode_steps=[done],
                        adaptive_stopping=summary["stopping_rule"],
                    )
                    initial_loop = initial.loop if slam else initial
                    state = initial_loop.state
                    if initial_loop.stopped:
                        initial_stop = initial_loop.primary
                        if slam:
                            initial_slam = (
                                initial.camera_to_world,
                                initial.intrinsics,
                                initial.trajectory_step,
                            )
                    del initial, initial_loop
                continued = refine(
                    None,
                    resume=state,
                    max_steps=total,
                    decode_steps=list(range(done + 1, total + 1))
                    if decode_all
                    else None,
                )
                loop = continued.loop if slam else continued
            device_synchronize()
    except oom_error_types() as error:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise gr.Error(
            "GPU out of memory while continuing the loop."
        ) from error
    except (ValueError, RuntimeError, OSError) as error:
        text = _strip_paths(str(error), ARGS.workdir, result)
        raise gr.Error(f"Could not continue the loop: {text}") from error
    elapsed = time.perf_counter() - started
    return _ResumeResult(
        continued=continued,
        loop=loop,
        state=state,
        initial_stop=initial_stop,
        initial_slam=initial_slam,
        elapsed=elapsed,
    )


def _save_continued_trajectory(
    result: Path,
    trajectory: dict[str, np.ndarray],
    continued: SlamResult,
    new_steps: list[int],
    new_stop: int | None,
    old_stop_step: int,
    target: Reconstruction | None,
    initial_stop: Reconstruction | None,
    initial_slam: tuple[np.ndarray, np.ndarray, int] | None,
) -> Path:
    for step in new_steps:
        trajectory[f"camera_to_world_K{step}"] = continued.trajectories[step]
    if new_stop is not None:
        old_key = f"camera_to_world_K{old_stop_step}"
        trajectory.setdefault(old_key, trajectory["camera_to_world"])
        if target is initial_stop and initial_slam is not None:
            stop_c2w, stop_intr, stop_traj_step = initial_slam
            trajectory["camera_to_world"] = stop_c2w
            trajectory["intrinsics"] = stop_intr
            trajectory["trajectory_step"] = np.array(stop_traj_step)
        else:
            trajectory["camera_to_world"] = continued.camera_to_world
            trajectory["intrinsics"] = continued.intrinsics
            trajectory["trajectory_step"] = np.array(continued.trajectory_step)
        trajectory["stop_step"] = np.array(new_stop)
    _atomic_savez(result / "trajectory.npz", **trajectory)
    tum = result / "trajectory_tum.txt"
    _atomic_write_tum(
        tum, trajectory["camera_to_world"], trajectory["timestamps"]
    )
    return tum


def continue_loop(
    result_dir: str,
    more_passes: float,
    show_cameras: bool,
    mask_sky: bool,
    filter_black: bool,
    filter_white: bool,
    filter_edges: bool,
    decode_all: bool = False,
):
    """Run ``more_passes`` further passes of the shown run's loop from its kept
    state (Reconstruction or SLAM mode) and show the new last pass.

    K_stop stays where the rule fired; if it had not fired, it moves to where it
    fires now or to the new last pass. A run whose state is not kept (evicted,
    or the server restarted) is first recomputed to where it stopped, from the
    images saved with it; the passes are the same. In SLAM mode every frame's
    trajectory is interpolated for the new passes. With ``decode_all`` every
    new pass is decoded and saved, not only the last one.
    """
    import gradio as gr

    if not result_dir:
        raise gr.Error("Reconstruct first, then continue the loop.")
    result = _resolve_run_dir(result_dir)
    if not (result / "summary.json").exists():
        raise gr.Error("Reconstruct first, then continue the loop.")
    more_passes = int(more_passes or 0)
    if more_passes < 1:
        raise gr.Error("Run at least one more pass.")
    summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
    slam = (result / "trajectory.npz").exists()
    done = int(summary["executed_steps"])
    total = done + more_passes
    with np.load(result / "K_stop.npz") as arrays:
        template = {
            key: arrays[key]
            for key in ("images", "frames", "keyframes")
            if key in arrays.files
        }
    trajectory = None
    if slam:
        with np.load(result / "trajectory.npz") as arrays:
            trajectory = {key: arrays[key] for key in arrays.files}

    resumed = _resume_loop(
        result,
        result_dir,
        summary,
        template,
        trajectory,
        done,
        total,
        decode_all,
    )

    new_steps = list(range(done + 1, total + 1)) if decode_all else [total]
    old_stop_step = int(summary["stop_step"])
    new_stop = None  # the pass K_stop moves to, if it moves
    target = None
    if not summary["stopped"]:
        target = resumed.loop.primary or (
            resumed.initial_stop
            if resumed.initial_stop is not None
            else resumed.loop.latest
        )
        new_stop = int(target.refinement_steps)
    effective_stop = new_stop if new_stop is not None else old_stop_step
    shown = f"K{total}"
    tum = None

    def save_reconstructions(
        shown: str, loop: LoopResult, target: Reconstruction | None
    ) -> str:
        for step in new_steps:
            if step == effective_stop:
                continue
            save_pass(result, f"K{step}", loop.reconstructions[step], template)
        if not summary["stopped"]:
            # Preserve the old K_stop as K<old> before atomically replacing
            # K_stop.npz so K_stop.npz is never missing on disk.
            if old_stop_step != new_stop:
                old = result / f"K{old_stop_step}.npz"
                if not old.exists():
                    _atomic_copy(result / "K_stop.npz", old)
            save_pass(result, "K_stop", target, template)
            (result / f"K{new_stop}.npz").unlink(missing_ok=True)
            if loop.stopped or new_stop == total:
                shown = f"K_stop (pass {new_stop})"
        return shown

    with _run_lock(result):
        shown = save_reconstructions(shown, resumed.loop, target)
        if trajectory is not None:
            tum = _save_continued_trajectory(
                result,
                trajectory,
                cast(SlamResult, resumed.continued),
                new_steps,
                new_stop,
                old_stop_step,
                target,
                resumed.initial_stop,
                resumed.initial_slam,
            )
        summary.update(
            max_steps=total,
            stop_step=effective_stop,
            stopped=resumed.loop.stopped,
            executed_steps=resumed.loop.executed_steps,
            decoded_steps=sorted(
                set(summary.get("decoded_steps", []))
                | set(new_steps)
                | {effective_stop}
            ),
            signals=resumed.loop.signals,
            seconds=resumed.elapsed,
        )
        _write_summary(result / "summary.json", summary)
    keep_state(str(result), resumed.loop.state)
    elapsed = resumed.elapsed
    del resumed, target
    gc.collect()
    device_empty_cache()

    fired = (
        f"the stopping rule fired at pass {summary['stop_step']}"
        if summary["stopped"]
        else f"the rule has not fired within {total} passes"
    )
    log = (
        f"Continued the loop from pass {done} to {total} in {elapsed:.1f} s: "
        f"K_stop = {summary['stop_step']} ({fired})."
    )
    viewer, npz, glb = render(
        str(result),
        shown,
        "All",
        show_cameras,
        mask_sky,
        filter_black,
        filter_white,
        filter_edges,
    )
    return (
        viewer,
        npz,
        glb,
        log,
        gr.update(
            choices=pass_choices(result, summary["stop_step"]), value=shown
        ),
        gr.update(value="All"),
        str(tum) if tum is not None else None,
    )


def run_mode(
    mode: str,
    run_dir: str,
    max_steps: float,
    decode_text: str,
    stream_fps: float,
    token_budget: float,
    max_keyframes: float,
    keyframe_hz: float,
    min_keyframe_hz: float,
    memory_efficient: bool,
    show_cameras: bool,
    mask_sky: bool,
    filter_black: bool,
    filter_white: bool,
    filter_edges: bool,
    decode_all: bool = False,
    cutoff: float = LATENT_TOKEN_RMSE_DEFAULT_CUTOFF,
    patience: int = 1,
    stretch_mixed_aspect: bool = False,
    accelerate: str | None = None,
):
    """The Reconstruct button: the chosen mode's outputs plus the result folder
    the viewer controls read from, the trajectory (SLAM mode only) and the
    Inputs gallery. The stopping rule is the default latent-token RMSE rule
    (``cutoff``, ``patience``; not exposed in the app)."""
    if mode == SLAM_MODE:
        return reconstruct_slam(
            run_dir,
            max_steps,
            decode_text,
            cutoff,
            patience,
            stream_fps,
            token_budget,
            max_keyframes,
            keyframe_hz,
            min_keyframe_hz,
            memory_efficient,
            show_cameras,
            mask_sky,
            filter_black,
            filter_white,
            filter_edges,
            decode_all,
            stretch_mixed_aspect=stretch_mixed_aspect,
            accelerate=accelerate,
        )
    outputs = reconstruct(
        run_dir,
        max_steps,
        decode_text,
        cutoff,
        patience,
        show_cameras,
        mask_sky,
        filter_black,
        filter_white,
        filter_edges,
        decode_all,
        stretch_mixed_aspect=stretch_mixed_aspect,
        accelerate=accelerate,
    )
    gallery, _ = inputs_preview(run_dir, mode)
    return (*outputs, run_dir, None, gallery)


def build_app():
    import gradio as gr

    with gr.Blocks(title="LoopMap") as app:
        gr.HTML(masthead_html(), elem_id="loopmap-masthead")
        run_dir = gr.State("")
        # Where the viewer controls read results: the run folder, or its slam/.
        result_dir = gr.State("")
        with gr.Row(elem_id="loopmap-workbench"):
            with gr.Column(scale=1, min_width=0, elem_id="loopmap-inputs"):
                gr.HTML(
                    '<div class="loopmap-section"><h2>Inputs</h2>'
                    "<p>Upload overlapping views of one scene.</p></div>"
                )
                files = gr.File(
                    label="Images",
                    file_count="multiple",
                    file_types=["image"],
                    height=108,
                    elem_id="loopmap-image-files",
                )
                video = gr.Video(
                    label="Or a video",
                    sources=["upload"],
                    height=112,
                    elem_id="loopmap-video-file",
                )
                gallery = gr.Gallery(
                    label="Input preview",
                    columns=6,
                    rows=2,
                    height=128,
                    fit_columns=False,
                    object_fit="cover",
                    elem_id="loopmap-input-preview",
                )
                log = gr.Textbox(
                    label="Log",
                    lines=3,
                    value="Upload images to start.",
                    interactive=False,
                )
            with gr.Column(scale=2, min_width=0, elem_id="loopmap-results"):
                gr.HTML(
                    '<div class="loopmap-section"><h2>3D reconstruction</h2>'
                    "<p>Inspect point clouds and camera poses "
                    "across decoded passes.</p></div>"
                )
                with gr.Column(elem_id="loopmap-settings"):
                    gr.HTML('<h3 class="loopmap-control-heading">Settings</h3>')
                    with gr.Row(elem_classes="loopmap-control-row"):
                        mode = gr.Radio(
                            [RECONSTRUCTION_MODE, SLAM_MODE],
                            value=RECONSTRUCTION_MODE,
                            label="Mode",
                        )
                        max_steps = gr.Slider(
                            1, 64, value=8, step=1, label="Max passes (K_max)"
                        )
                    with gr.Row(elem_classes="loopmap-control-row"):
                        decode_text = gr.Textbox(
                            label="Also decode passes",
                            placeholder="e.g. 1, 4, 8",
                            value="",
                        )
                        decode_all = gr.Checkbox(
                            value=False,
                            label="Decode all passes",
                            info="Use the viewer's K slider to compare passes.",
                        )
                        stretch_mixed_aspect = gr.Checkbox(
                            value=False,
                            label="Stretch mixed aspect ratios",
                            info=(
                                "Resize differing aspect ratios to the first "
                                "view."
                            ),
                        )
                        dev_str = (
                            getattr(ARGS, "device", "cpu")
                            if ARGS is not None
                            else "cpu"
                        )
                        is_cpu = dev_str != "mlx" and not is_accelerator_device(
                            torch.device(dev_str)
                        )
                        acc_choices = (
                            ["auto", "off"]
                            if is_cpu
                            else list(ACCELERATE_PRESETS)
                        )
                        default_acc = (
                            getattr(ARGS, "accelerate", "auto")
                            if ARGS is not None
                            else "auto"
                        )
                        if default_acc not in acc_choices:
                            default_acc = "auto"
                        accelerate = gr.Dropdown(
                            choices=acc_choices,
                            value=default_acc,
                            label="Acceleration",
                            info="Single-GPU acceleration preset.",
                        )
                    with gr.Accordion("Video sampling", open=False) as sampling:
                        video_fps = gr.Slider(
                            0.5,
                            10,
                            value=1,
                            step=0.5,
                            label="Video frames per second to keep",
                        )
                    with gr.Group(visible=False) as slam_settings:
                        gr.HTML(
                            '<h4 class="loopmap-control-heading">'
                            "SLAM keyframes</h4>"
                        )
                        with gr.Row():
                            stream_fps = gr.Number(
                                value=20,
                                minimum=0,
                                label="Image sequence rate (Hz)",
                                info="Video uses its original frame rate.",
                            )
                            max_keyframes = gr.Number(
                                value=200,
                                precision=0,
                                minimum=0,
                                label="Max keyframes (0: no limit)",
                            )
                            token_budget = gr.Number(
                                value=DEFAULT_TOKEN_BUDGET,
                                precision=0,
                                minimum=0,
                                label="Token budget (0: no limit)",
                                info="Keyframes × patches.",
                            )
                        with gr.Row():
                            keyframe_hz = gr.Number(
                                value=0,
                                minimum=0,
                                label="Max keyframe rate (Hz; 0: off)",
                            )
                            min_keyframe_hz = gr.Number(
                                value=0,
                                minimum=0,
                                label="Min keyframe rate (Hz; 0: off)",
                                info="May exceed the token budget.",
                            )
                            memory_efficient = gr.Checkbox(
                                value=False,
                                label="Low-VRAM host offload",
                                info="Smaller chunks & offload >250K patches.",
                            )
                    run_button = gr.Button(
                        "Reconstruct",
                        variant="primary",
                        elem_id="loopmap-reconstruct",
                    )
                with gr.Row(elem_id="loopmap-view-options"):
                    show_cameras = gr.Checkbox(value=True, label="Show cameras")
                    mask_sky = gr.Checkbox(value=True, label="Filter sky")
                    filter_black = gr.Checkbox(
                        value=False, label="Filter black background"
                    )
                    filter_white = gr.Checkbox(
                        value=False, label="Filter white background"
                    )
                    filter_edges = gr.Checkbox(value=True, label="Filter edges")
                viewer = gr.HTML(
                    EMPTY_VIEWER,
                    label="Reconstruction",
                    elem_id="loopmap-viewer",
                )
                with gr.Row():
                    pass_choice = gr.Dropdown(
                        label="Pass", choices=[], interactive=True
                    )
                    frame_choice = gr.Dropdown(
                        label="Frames",
                        choices=["All"],
                        value="All",
                        interactive=True,
                    )
                with gr.Row():
                    more_passes = gr.Number(
                        value=4, precision=0, minimum=1, label="More passes"
                    )
                    continue_button = gr.Button("Continue the loop")
                with gr.Row():
                    export_format = gr.Dropdown(
                        label="Export format",
                        choices=EXPORT_FORMATS,
                        value="npz",
                        elem_id="loopmap-export-format",
                    )
                    export_button = gr.Button(
                        "Export", elem_id="loopmap-export"
                    )
                export_link = gr.HTML("", elem_id="loopmap-export-link")

        def _handle_uploads_ui(files_in, video_in, fps_in: float, mode_in: str):
            new_run, new_gallery, message, reset_result = (
                handle_uploads_and_reset(files_in, video_in, fps_in, mode_in)
            )
            return (
                new_run,
                new_gallery,
                message,
                reset_result,
                EMPTY_VIEWER,
                gr.update(choices=[], value=None),
                gr.update(choices=["All"], value="All"),
            )

        def _switch_mode_ui(mode_in: str, run_in: str, fps_in: float):
            slam_vis, sampling_vis, new_gallery, message = switch_mode(
                mode_in, run_in, fps_in
            )
            return (
                slam_vis,
                sampling_vis,
                new_gallery,
                message,
                "",
                EMPTY_VIEWER,
                gr.update(choices=[], value=None),
                gr.update(choices=["All"], value="All"),
            )

        def _run_mode_ui(
            mode_in: str,
            run_in: str,
            max_steps_in: float,
            decode_text_in: str,
            stream_fps_in: float,
            token_budget_in: float,
            max_keyframes_in: float,
            keyframe_hz_in: float,
            min_keyframe_hz_in: float,
            memory_efficient_in: bool,
            show_cameras_in: bool,
            mask_sky_in: bool,
            filter_black_in: bool,
            filter_white_in: bool,
            filter_edges_in: bool,
            decode_all_in: bool,
            stretch_in: bool,
            accelerate_in: str,
        ):
            (
                viewer_out,
                _,
                _,
                log_out,
                pass_out,
                frame_out,
                result_out,
                _,
                gallery_out,
            ) = run_mode(
                mode_in,
                run_in,
                max_steps_in,
                decode_text_in,
                stream_fps_in,
                token_budget_in,
                max_keyframes_in,
                keyframe_hz_in,
                min_keyframe_hz_in,
                memory_efficient_in,
                show_cameras_in,
                mask_sky_in,
                filter_black_in,
                filter_white_in,
                filter_edges_in,
                decode_all_in,
                stretch_mixed_aspect=stretch_in,
                accelerate=accelerate_in,
            )
            return (
                viewer_out,
                log_out,
                pass_out,
                frame_out,
                result_out,
                gallery_out,
            )

        def _continue_loop_ui(
            result_in: str,
            more_in: float,
            show_cameras_in: bool,
            mask_sky_in: bool,
            filter_black_in: bool,
            filter_white_in: bool,
            filter_edges_in: bool,
            decode_all_in: bool,
        ):
            viewer_out, _, _, log_out, pass_out, frame_out, _ = continue_loop(
                result_in,
                more_in,
                show_cameras_in,
                mask_sky_in,
                filter_black_in,
                filter_white_in,
                filter_edges_in,
                decode_all_in,
            )
            return viewer_out, log_out, pass_out, frame_out

        def _render_ui(
            result_in: str,
            pass_in: str,
            frame_in: str,
            show_cameras_in: bool,
            mask_sky_in: bool,
            filter_black_in: bool,
            filter_white_in: bool,
            filter_edges_in: bool,
        ):
            viewer_out, _, _ = render(
                result_in,
                pass_in,
                frame_in,
                show_cameras_in,
                mask_sky_in,
                filter_black_in,
                filter_white_in,
                filter_edges_in,
            )
            return viewer_out

        export_button.click(
            export_result,
            [
                result_dir,
                pass_choice,
                export_format,
                frame_choice,
                show_cameras,
                mask_sky,
                filter_black,
                filter_white,
                filter_edges,
            ],
            export_link,
        ).success(fn=None, inputs=export_link, js=START_DOWNLOAD, queue=False)
        gr.on(
            triggers=[
                result_dir.change,
                pass_choice.change,
                export_format.change,
                frame_choice.change,
                show_cameras.change,
                mask_sky.change,
                filter_black.change,
                filter_white.change,
                filter_edges.change,
                run_button.click,
                continue_button.click,
            ],
            fn=lambda: "",
            outputs=export_link,
            queue=False,
        )
        upload_inputs = [files, video, video_fps, mode]
        upload_outputs = [
            run_dir,
            gallery,
            log,
            result_dir,
            viewer,
            pass_choice,
            frame_choice,
        ]
        files.change(_handle_uploads_ui, upload_inputs, upload_outputs)
        video.change(_handle_uploads_ui, upload_inputs, upload_outputs)
        video_fps.release(
            resample_video, [run_dir, video_fps, mode], [gallery, log]
        )
        decode_all.change(
            lambda everything: gr.update(interactive=not everything),
            decode_all,
            decode_text,
        )
        mode.change(
            _switch_mode_ui,
            [mode, run_dir, video_fps],
            [
                slam_settings,
                sampling,
                gallery,
                log,
                result_dir,
                viewer,
                pass_choice,
                frame_choice,
            ],
        )
        run_button.click(
            _run_mode_ui,
            [
                mode,
                run_dir,
                max_steps,
                decode_text,
                stream_fps,
                token_budget,
                max_keyframes,
                keyframe_hz,
                min_keyframe_hz,
                memory_efficient,
                show_cameras,
                mask_sky,
                filter_black,
                filter_white,
                filter_edges,
                decode_all,
                stretch_mixed_aspect,
                accelerate,
            ],
            [
                viewer,
                log,
                pass_choice,
                frame_choice,
                result_dir,
                gallery,
            ],
            concurrency_id="gpu",
        )
        continue_button.click(
            _continue_loop_ui,
            [
                result_dir,
                more_passes,
                show_cameras,
                mask_sky,
                filter_black,
                filter_white,
                filter_edges,
                decode_all,
            ],
            [
                viewer,
                log,
                pass_choice,
                frame_choice,
            ],
            concurrency_id="gpu",
        )
        view_inputs = [
            result_dir,
            pass_choice,
            frame_choice,
            show_cameras,
            mask_sky,
            filter_black,
            filter_white,
            filter_edges,
        ]
        for control in (pass_choice, frame_choice):
            control.input(_render_ui, view_inputs, [viewer])
        for control in (
            show_cameras,
            mask_sky,
            filter_black,
            filter_white,
            filter_edges,
        ):
            control.change(_render_ui, view_inputs, [viewer])
    return app


def main() -> None:
    import gradio as gr
    from starlette.middleware import Middleware

    from loopmap.utils.glb_http import GLBGZipMiddleware

    global ARGS
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", required=True, help="LoopMap checkpoint (.safetensors)"
    )
    parser.add_argument("--device", default=default_device())
    parser.add_argument(
        "--workdir",
        default="runs/gradio",
        help="where each run's inputs and outputs are written",
    )
    parser.add_argument(
        "--long-side",
        type=int,
        default=512,
        help="input long side in pixels (multiple of 16)",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=4_000_000,
        help="viewer point budget shared by decoded passes "
        "(default: %(default)d; per-pass floor: 200,000 unless lower)",
    )
    parser.add_argument(
        "--keep-states",
        type=int,
        default=4,
        help="runs whose loop state stays in GPU memory (Continue the loop)",
    )
    parser.add_argument(
        "--sky-model",
        default=None,
        help=(
            "skyseg.onnx for the sky filter (default: $LOOPMAP_SKYSEG_MODEL "
            "or Hugging Face JianyuanWang/skyseg)"
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--share", action="store_true", help="create a public Gradio link"
    )
    parser.add_argument(
        "--preload", action="store_true", help="load the model before serving"
    )
    add_schedule_arguments(parser)
    ARGS = parser.parse_args()
    if ARGS.long_side <= 0 or ARGS.long_side % 16 != 0:
        parser.error("--long-side must be a positive multiple of 16.")
    if ARGS.max_points <= 0:
        parser.error("--max-points must be positive.")
    if ARGS.keep_states < 0:
        parser.error("--keep-states must be non-negative.")
    Path(ARGS.workdir).mkdir(parents=True, exist_ok=True)
    if ARGS.preload:
        try:
            get_model()
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
    brand_red = gr.themes.colors.Color(
        name="loopmap-red",
        c50="#fff3f4",
        c100="#fde7ea",
        c200="#f9c6ce",
        c300="#f29ca9",
        c400="#ec6879",
        c500="#d62839",
        c600="#c32133",
        c700="#a81e2e",
        c800="#8b1b2a",
        c900="#6e1924",
        c950="#400b12",
    )
    build_app().queue(max_size=8).launch(
        css=DEMO_CSS,
        theme=gr.themes.Default(
            primary_hue=brand_red,
            secondary_hue=brand_red,
            font=["DejaVu Sans", "Verdana", "sans-serif"],
            font_mono=["DejaVu Sans Mono", "monospace"],
        ),
        server_name=ARGS.host,
        server_port=ARGS.port,
        share=ARGS.share,
        allowed_paths=[str(Path(ARGS.workdir).resolve())],
        app_kwargs={"middleware": [Middleware(GLBGZipMiddleware)]},
    )


if __name__ == "__main__":
    main()
