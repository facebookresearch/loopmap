# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Keyframe SLAM mode: keyframe selection, interpolation, the run over keyframes
and the demo script.

Summary of tests in this file:
- test_keyframe_positions_span_the_sequence: every stride-th frame and always
  the last one.
- test_keyframe_stride_rules: the token budget (the benchmark's ceil rule),
  max_keyframes (exact, last frame included), keyframe_hz (raises the stride)
  and min_keyframe_hz (lowers it, past the budget) give the expected strides;
  frequencies need the stream rate.
- test_token_budget_includes_endpoints: hard caps hold for the selected frames,
  unless the caller supplies a minimum nominal rate that overrides them.
- test_resume_validates_the_slam_timeline: same-count remaps and changed frame
  times fail; a valid continuation retains timing and reports its decoded pass.
- test_vfr_video_keeps_presentation_times: a real VFR video is exported and
  interpolated on its original presentation timeline.
- test_cli_preflight_refuses_stale_output_and_missing_scene_dependency:
  input/dependency errors occur before checkpoint loading.
- test_interpolation_is_exact_at_keyframes_and_smooth_between: keyframes keep
  their poses and intrinsics; a midpoint gets the half rotation (slerp) and the
  mean translation and intrinsics; one keyframe holds its pose.
- test_run_keyframe_slam_interpolates_every_frame: on a tiny model, the keyframe
  loop equals `LoopMapper.loop` on the keyframes, every frame gets a
  camera, keyframes keep the decoded poses, decoded passes get their own
  trajectories, and the memory-efficient schedule gives the same poses.
- test_demo_slam_script_on_images_and_video: `demo/demo_slam.py` on a folder
  (with --fps and --keyframe-hz) and on a video writes the trajectory (npz,
  TUM), the keyframe reconstruction, the scene and the summary with the expected
  stride (video part skipped when OpenCV cannot write one).
- test_gradio_slam_mode_on_images_and_video: the Gradio demo's SLAM mode on
  uploaded images (stream rate and max keyframes) and on a video (its own rate,
  max keyframe rate) writes the trajectory and keyframe passes to the run's
  slam/ folder, renders the camera path (per pass, only with cameras shown),
  shows the keyframes (captioned with their frames) in Inputs; on a video,
  Inputs stays empty in SLAM mode until then, while Reconstruction mode
  previews its sampled frames; Reconstruction mode on the same run still reads
  the run folder; the app exposes no stopping-rule controls (skipped without
  gradio).
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from loopmap.inference import LoopMapper
from loopmap.slam import (
    DEFAULT_TOKEN_BUDGET,
    interpolate_camera_to_world,
    interpolate_intrinsics,
    keyframe_positions,
    keyframe_stride,
    run_keyframe_slam,
)
from tests.conftest import make_tiny_model

NEVER_STOP = {"criterion": "latent_token_rmse", "cutoff": 0.0, "patience": 1}


def test_keyframe_positions_span_the_sequence() -> None:
    assert keyframe_positions(10, 3).tolist() == [0, 3, 6, 9]
    assert keyframe_positions(11, 3).tolist() == [0, 3, 6, 9, 10]
    assert keyframe_positions(5, 1).tolist() == [0, 1, 2, 3, 4]
    assert keyframe_positions(1, 4).tolist() == [0]


def test_keyframe_stride_rules() -> None:
    assert keyframe_stride(100, 10) == 1
    assert keyframe_stride(100, 10, token_budget=250) == 5  # both endpoints
    for frames, budget in ((100, 10), (101, 10), (1000, 37), (7, 2)):
        stride = keyframe_stride(frames, 1, max_keyframes=budget)
        assert len(keyframe_positions(frames, stride)) <= budget
        assert (
            stride == 1 or len(keyframe_positions(frames, stride - 1)) > budget
        )
    assert keyframe_stride(100, 10, stream_hz=30, keyframe_hz=2) == 15
    assert (
        keyframe_stride(100, 10, token_budget=50, stream_hz=30, keyframe_hz=2)
        == 25
    )  # the budget includes the last frame
    assert (
        keyframe_stride(
            100, 10, token_budget=50, stream_hz=30, min_keyframe_hz=3
        )
        == 10
    )  # min rate wins
    with pytest.raises(ValueError, match="stream_hz"):
        keyframe_stride(100, 10, keyframe_hz=1)
    with pytest.raises(ValueError, match="required endpoint"):
        keyframe_stride(100, 10, token_budget=5)
    with pytest.raises(ValueError, match="required endpoint"):
        keyframe_stride(2, 10, token_budget=10)


def test_token_budget_includes_endpoints() -> None:
    assert keyframe_stride(1, 6, token_budget=6) == 1
    for frames, patches, budget in [
        (100, 6, 600),
        (500, 6, 1000),
        (11, 5, 24),
        (3638, 544, DEFAULT_TOKEN_BUDGET),
        (1000, 8, 16),
    ]:
        stride = keyframe_stride(frames, patches, token_budget=budget)
        assert len(keyframe_positions(frames, stride)) * patches <= budget
        assert (
            stride == 1
            or len(keyframe_positions(frames, stride - 1)) * patches > budget
        )
    assert (
        keyframe_stride(
            500,
            6,
            token_budget=300,
            max_keyframes=8,
            stream_hz=20,
            keyframe_hz=1,
            min_keyframe_hz=4,
        )
        == 5
    )
    for rate in [0, -30, float("inf"), float("nan")]:
        with pytest.raises(ValueError, match="stream_hz"):
            keyframe_stride(4, 1, stream_hz=rate, keyframe_hz=1)


def test_interpolation_is_exact_at_keyframes_and_smooth_between() -> None:
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, :3, :3] = Rotation.from_euler("y", 60, degrees=True).as_matrix()
    poses[1, :3, 3] = [2.0, 0.0, 4.0]
    trajectory = interpolate_camera_to_world(np.array([0, 4]), poses, 5)
    np.testing.assert_allclose(trajectory[[0, 4]], poses)
    np.testing.assert_allclose(
        Rotation.from_matrix(trajectory[2, :3, :3]).as_euler(
            "xyz", degrees=True
        ),
        [0, 30, 0],
        atol=1e-9,
    )
    np.testing.assert_allclose(trajectory[2, :3, 3], [1.0, 0.0, 2.0])
    intrinsics = interpolate_intrinsics(
        np.array([0, 4]),
        np.array([[100.0, 100, 50, 40], [140, 120, 54, 40]]),
        5,
    )
    np.testing.assert_allclose(intrinsics[2], [120, 110, 52, 40])
    np.testing.assert_allclose(
        interpolate_camera_to_world(np.array([0]), poses[1:], 3),
        np.repeat(poses[1:], 3, axis=0),
    )


def test_run_keyframe_slam_interpolates_every_frame() -> None:
    loopmap = LoopMapper(make_tiny_model(), device="cpu")
    num_frames, stride = 9, 4
    keyframes = keyframe_positions(num_frames, stride)
    images = torch.rand(
        len(keyframes), 3, 32, 48, generator=torch.Generator().manual_seed(4)
    )
    result = run_keyframe_slam(
        loopmap,
        images,
        keyframes,
        num_frames,
        max_steps=3,
        decode_steps=[1],
        adaptive_stopping=NEVER_STOP,
    )
    reference = loopmap.loop(
        images, max_steps=3, decode_steps=[1], adaptive_stopping=NEVER_STOP
    )
    assert (
        result.loop.stop_step == reference.stop_step == 3
        and result.stride == stride
    )
    assert result.camera_to_world.shape == (
        9,
        4,
        4,
    ) and result.intrinsics.shape == (9, 3, 3)
    np.testing.assert_allclose(
        result.camera_to_world[keyframes],
        reference.primary.camera_to_world.double().numpy(),
        atol=1e-12,
    )
    np.testing.assert_allclose(result.camera_to_world[0], np.eye(4), atol=1e-5)
    assert sorted(result.trajectories) == [
        1,
        3,
    ] and result.is_keyframe.sum() == len(keyframes)
    np.testing.assert_allclose(
        result.trajectories[1][keyframes],
        reference.reconstructions[1].camera_to_world.double().numpy(),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.intrinsics[keyframes],
        reference.primary.intrinsics.double().numpy(),
        atol=1e-9,
    )
    # Intermediate frames lie between their keyframes (translation is linear in
    # position).
    np.testing.assert_allclose(
        result.camera_to_world[2, :3, 3],
        (result.camera_to_world[0, :3, 3] + result.camera_to_world[4, :3, 3])
        / 2,
        atol=1e-9,
    )

    from loopmap.models.memory_efficient_inference import (
        MIN_CHUNK_TOKENS,
        MemoryEfficientInference,
    )

    chunked = run_keyframe_slam(
        loopmap,
        images,
        keyframes,
        num_frames,
        max_steps=3,
        adaptive_stopping=NEVER_STOP,
        memory_efficient=MemoryEfficientInference(
            chunk_tokens=MIN_CHUNK_TOKENS
        ),
    )
    np.testing.assert_allclose(
        chunked.camera_to_world, result.camera_to_world, atol=1e-5
    )


def _load_demo():
    spec = importlib.util.spec_from_file_location(
        "demo_slam",
        Path(__file__).resolve().parents[1] / "demo" / "demo_slam.py",
    )
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    return demo


def test_demo_slam_script_on_images_and_video(
    tmp_path: Path, monkeypatch
) -> None:
    from PIL import Image

    tiny = make_tiny_model()
    monkeypatch.setattr(
        LoopMapper,
        "from_checkpoint",
        classmethod(
            lambda cls, checkpoint, device="cpu", **kwargs: cls(
                tiny,
                device="cpu",
                **{
                    k: v
                    for k, v in kwargs.items()
                    if k in ("accelerate", "memory_efficient")
                },
            )
        ),
    )
    frames = tmp_path / "frames"
    frames.mkdir()
    rng = np.random.default_rng(0)
    for index in range(23):
        Image.fromarray((rng.random((40, 64, 3)) * 255).astype(np.uint8)).save(
            frames / f"{index:04d}.png"
        )

    demo = _load_demo()
    output = tmp_path / "out"
    argv = [
        "demo_slam.py",
        "--checkpoint",
        "x",
        "--images",
        str(frames),
        "--fps",
        "10",
        "--keyframe-hz",
        "2",
        "--output",
        str(output),
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *argv,
            "--max-steps",
            "2",
            "--decode-steps",
            "1",
            "--long-side",
            "64",
            "--device",
            "cpu",
        ],
    )
    demo.main()
    summary = json.loads((output / "summary.json").read_text())
    assert (
        summary["stride"] == 5 and summary["num_keyframes"] == 6
    )  # 0, 5, 10, 15, 20, 22
    with np.load(output / "trajectory.npz") as arrays:
        assert (
            arrays["camera_to_world"].shape == (23, 4, 4)
            and arrays["is_keyframe"].sum() == 6
        )
        assert (
            arrays["keyframes"].tolist() == [0, 5, 10, 15, 20, 22]
            and "camera_to_world_K1" in arrays.files
        )
        np.testing.assert_allclose(arrays["timestamps"][:3], [0.0, 0.1, 0.2])
    tum = np.loadtxt(output / "trajectory_tum.txt")
    assert tum.shape == (23, 8)
    with np.load(output / "keyframes_K_stop.npz") as arrays:
        assert arrays["points"].shape == (6, 48, 64, 3)
    assert (output / "keyframes_K1.npz").exists() and (
        output / "scene.glb"
    ).stat().st_size > 0

    import cv2

    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (64, 40)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV cannot write a test video")
    for _ in range(30):
        writer.write((rng.random((40, 64, 3)) * 255).astype(np.uint8))
    writer.release()
    video_output = tmp_path / "video_out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "demo_slam.py",
            "--checkpoint",
            "x",
            "--video",
            str(video),
            "--keyframe-hz",
            "3",
            "--output",
            str(video_output),
            "--max-steps",
            "2",
            "--long-side",
            "64",
            "--no-scene",
            "--device",
            "cpu",
        ],
    )
    demo.main()
    video_summary = json.loads((video_output / "summary.json").read_text())
    assert (
        video_summary["num_frames"] == 30
        and video_summary["stride"] == 4
        and video_summary["num_keyframes"] == 9
    )
    with np.load(video_output / "trajectory.npz") as arrays:
        assert arrays["camera_to_world"].shape == (30, 4, 4)


def test_resume_validates_the_slam_timeline() -> None:
    mapper = LoopMapper(make_tiny_model(), device="cpu")
    frames = [0, 4, 8]
    timeline = np.arange(9, dtype=float) ** 2
    images = torch.rand(3, 3, 32, 48)
    first = run_keyframe_slam(
        mapper,
        images,
        frames,
        9,
        max_steps=2,
        timestamps=timeline,
        adaptive_stopping={"cutoff": 1e9},
        return_state=True,
    )
    state = first.loop.state
    assert first.trajectory_step == 2
    with pytest.raises(ValueError, match="same keyframe positions"):
        run_keyframe_slam(mapper, None, [0, 2, 8], 9, max_steps=3, resume=state)
    with pytest.raises(ValueError, match="same timestamps"):
        run_keyframe_slam(
            mapper,
            None,
            frames,
            9,
            max_steps=3,
            resume=state,
            timestamps=np.arange(9, dtype=float),
        )
    with pytest.raises(ValueError, match="integer sequence"):
        run_keyframe_slam(mapper, images, [0.1, 4.0, 8.0], 9)
    assert state.steps_done == 2
    first.timestamps[:] = 0
    resumed = run_keyframe_slam(
        mapper, None, frames, 9, max_steps=3, resume=state
    )
    assert resumed.trajectory_step == 3 and resumed.loop.stop_step == 2
    np.testing.assert_array_equal(resumed.timestamps, timeline)
    np.testing.assert_array_equal(
        resumed.camera_to_world, resumed.trajectories[3]
    )


def test_vfr_video_keeps_presentation_times(tmp_path, monkeypatch) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required to generate a VFR fixture")
    video = tmp_path / "vfr.mp4"
    created = subprocess.run(
        [
            ffmpeg,
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=64x48:rate=10",
            "-frames:v",
            "4",
            "-vf",
            "setpts='if(eq(N,0),0,if(eq(N,1),1,if(eq(N,2),7,12)))'",
            "-fps_mode",
            "vfr",
            "-c:v",
            "mpeg4",
            "-threads",
            "1",
            str(video),
        ],
        capture_output=True,
        timeout=15,
    )
    if created.returncode:
        pytest.skip(f"cannot generate VFR fixture: {created.stderr.decode()}")
    demo = _load_demo()
    mapper = LoopMapper(make_tiny_model(), device="cpu")
    monkeypatch.setattr(LoopMapper, "from_checkpoint", lambda *a, **kw: mapper)
    output = tmp_path / "out"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "demo_slam",
            "--checkpoint",
            "x",
            "--video",
            str(video),
            "--output",
            str(output),
            "--max-steps",
            "1",
            "--stride",
            "3",
            "--long-side",
            "64",
            "--device",
            "cpu",
            "--no-scene",
        ],
    )
    demo.main()
    with np.load(output / "trajectory.npz") as data:
        assert data["timestamp_source"].item() == "video_pts"
        np.testing.assert_allclose(
            data["timestamps"], [0.0, 0.1, 0.7, 1.2], atol=1e-7
        )
        translations = data["camera_to_world"][:, :3, 3]
        np.testing.assert_allclose(
            translations[1],
            translations[0] + (translations[3] - translations[0]) / 12,
            atol=1e-8,
        )
        assert data["trajectory_step"].item() == 1
    np.testing.assert_allclose(
        np.loadtxt(output / "trajectory_tum.txt")[:, 0], [0.0, 0.1, 0.7, 1.2]
    )


def test_cli_preflight_refuses_stale_output_and_missing_scene_dependency(
    tmp_path, monkeypatch, capsys
) -> None:
    demo = _load_demo()
    monkeypatch.setattr(
        LoopMapper,
        "from_checkpoint",
        lambda *a, **kw: pytest.fail("loaded model before preflight"),
    )
    argv = [
        "demo_slam",
        "--checkpoint",
        "x",
        "--images",
        "unused",
        "--device",
        "cpu",
    ]
    output = tmp_path / "out"
    output.mkdir()
    stale = output / "scene.glb"
    stale.write_bytes(b"old")
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(output)])
    with pytest.raises(SystemExit):
        demo.main()
    assert stale.read_bytes() == b"old"
    assert "output already exists" in capsys.readouterr().err

    def missing(name):
        assert name == "trimesh"
        raise ModuleNotFoundError(name)

    monkeypatch.setattr(demo.importlib, "import_module", missing)
    new = tmp_path / "new"
    monkeypatch.setattr(sys, "argv", [*argv, "--output", str(new)])
    with pytest.raises(SystemExit):
        demo.main()
    assert "install trimesh or use --no-scene" in capsys.readouterr().err
    assert not new.exists()
    monkeypatch.setattr(
        sys, "argv", [*argv, "--output", str(new), "--fps", "-12"]
    )
    with pytest.raises(SystemExit):
        demo.main()
    assert "--fps must be finite and positive" in capsys.readouterr().err


def test_gradio_slam_mode_on_images_and_video(tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    from argparse import Namespace

    import cv2
    from PIL import Image

    spec = importlib.util.spec_from_file_location(
        "demo_gradio",
        Path(__file__).resolve().parents[1] / "demo" / "demo_gradio.py",
    )
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    demo.ARGS = Namespace(
        workdir=str(tmp_path / "runs"),
        long_side=64,
        max_points=100_000,
        device="cpu",
        checkpoint="unused",
        sky_model=None,
    )
    demo.MODEL = LoopMapper(make_tiny_model(), device="cpu")
    rng = np.random.default_rng(1)
    uploads = []
    for index in range(17):
        path = tmp_path / f"{index:03d}.png"
        Image.fromarray((rng.random((40, 64, 3)) * 255).astype(np.uint8)).save(
            path
        )
        uploads.append(str(path))
    run_dir, _, _, result_reset = demo.handle_uploads_and_reset(
        uploads, None, 1.0
    )
    assert result_reset == ""
    # Images at 10 Hz, at most 4 keyframes: stride 6 -> frames 0, 6, 12, 16.
    outputs = demo.run_mode(
        demo.SLAM_MODE, run_dir, 2, "1",
        10, demo.DEFAULT_TOKEN_BUDGET, 4, 0, 0, False,
        True, False, False, False, False, cutoff=0.0,
    )  # fmt: skip
    viewer, npz, glb, log, passes, frames, result_dir, tum, gallery = outputs
    # Inputs shows the keyframes actually used, captioned with their frames.
    assert [caption for _, caption in gallery] == [
        "keyframe 0: frame 0",
        "keyframe 1: frame 6",
        "keyframe 2: frame 12",
        "keyframe 3: frame 16",
    ]
    assert result_dir == str(Path(run_dir) / "slam") and "stride 6" in log
    assert passes["choices"] == ["K_stop (pass 2)", "K1"]
    assert len(frames["choices"]) == 1 + 4
    with np.load(Path(result_dir) / "trajectory.npz") as arrays:
        assert arrays["camera_to_world"].shape == (17, 4, 4)
        assert arrays["keyframes"].tolist() == [0, 6, 12, 16]
        assert "camera_to_world_K1" in arrays.files
    assert np.loadtxt(tum).shape == (17, 8)
    assert viewer.startswith("<iframe") and npz.endswith("K_stop.npz")
    import trimesh

    assert "trajectory" in trimesh.load(glb).geometry
    # The other pass and the camera toggle re-render from the SLAM folder.
    _, _, glb_k1 = demo.render(
        result_dir, "K1", "All", True, False, False, False, False
    )
    assert "trajectory" in trimesh.load(glb_k1).geometry
    _, _, glb_plain = demo.render(
        result_dir, "K1", "All", False, False, False, False, False
    )
    assert "trajectory" not in trimesh.load(glb_plain).geometry

    # Reconstruction mode on the same uploads still reads the run folder.
    outputs = demo.run_mode(
        demo.RECONSTRUCTION_MODE, run_dir, 2, "",
        10, 0, 0, 0, 0, False, True, False, False, False, False, cutoff=1e9,
    )  # fmt: skip
    assert outputs[6] == run_dir and outputs[7] is None
    assert len(outputs[8]) == 17  # Reconstruction mode: the uploaded images

    # A video: every frame is part of the sequence, at the video's rate.
    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (64, 40)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV cannot write a test video")
    for _ in range(25):
        writer.write((rng.random((40, 64, 3)) * 255).astype(np.uint8))
    writer.release()
    # Reconstruction mode previews the frames it samples from the video (1 Hz);
    # SLAM mode uses every frame, so Inputs stays empty until the keyframes.
    run_dir, sampled, _, _ = demo.handle_uploads_and_reset(
        None, str(video), 1.0
    )
    assert len(sampled) == 3  # frames 0, 12, 24 of a 12 Hz video
    run_dir, gallery, message, _ = demo.handle_uploads_and_reset(
        None, str(video), 1.0, demo.SLAM_MODE
    )
    assert gallery == [] and "every frame of the video" in message
    _, _, switched_gallery, switched_message = demo.switch_mode(
        demo.RECONSTRUCTION_MODE, run_dir
    )
    assert len(switched_gallery) == 3 and "3 images ready" in switched_message
    outputs = demo.run_mode(
        demo.SLAM_MODE, run_dir, 2, "",
        0, 0, 0, 3, 0, False, True, False, False, False, False, cutoff=0.0,
    )  # fmt: skip
    log = outputs[3]
    assert "25 frames (video, 12 Hz)" in log and "stride 4" in log
    assert [caption for _, caption in outputs[8]][-1] == "keyframe 6: frame 24"
    with np.load(Path(outputs[6]) / "trajectory.npz") as arrays:
        assert arrays["camera_to_world"].shape == (25, 4, 4)
        assert arrays["keyframes"].tolist() == [0, 4, 8, 12, 16, 20, 24]

    # The app exposes no stopping-rule controls (the default rule is used).
    labels = [
        str(getattr(block, "label", ""))
        for block in demo.build_app().blocks.values()
    ]
    assert "Mode" in labels
    assert not any("Stopping" in label for label in labels)
