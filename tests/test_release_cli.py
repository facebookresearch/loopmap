# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Summary of tests in this file:

- Invalid CLI inputs fail before inference, decoder work, or output writes.
- Video capture is released on decoder and frame-write errors.
- Tiny CPU inference writes usable NPZ/PLY and converts to a COLMAP bundle.
- PLY filtering skips nonfinite samples and handles an empty result.
- Sky segmentation handles constant/invalid responses and local model paths.
- Mixed-aspect CLI policy, broken symlinks, bad devices, and directory outputs
  are checked before inference.
"""

import json
import sys
from argparse import Namespace
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pytest
from PIL import Image

from loopmap.cli import benchmark_memory, demo, export_colmap, infer
from loopmap.inference import LoopMapper
from loopmap.utils.export import point_cloud, write_ply
from loopmap.utils.sky import (
    non_sky_mask_from_response,
    resolve_sky_model,
    run_skyseg,
)


def _run(command, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [command.__name__, *map(str, args)])
    command.main()


@pytest.mark.parametrize(
    ("command", "extra", "message"),
    [
        (infer, ["--steps", "0"], "positive integer"),
        (infer, ["--video-every", "0"], "positive integer"),
        (infer, [], "video file not found"),
        (
            demo,
            ["--decode-steps", "1,oops"],
            "comma-separated positive integers",
        ),
        (demo, ["--decode-steps", "9"], "must not exceed --max-steps"),
        (demo, ["--long-side", "31"], "positive multiple of 16"),
        (demo, ["--cutoff", "inf"], "finite and nonnegative"),
        (demo, [], "not an image directory"),
    ],
)
def test_cli_preflight(command, extra, message, tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("loaded a checkpoint before validating input")

    monkeypatch.setattr(LoopMapper, "from_checkpoint", forbidden)
    output = tmp_path / "out"
    with pytest.raises(SystemExit, match="2"):
        _run(
            command,
            monkeypatch,
            "--checkpoint",
            "unused",
            "--images",
            tmp_path / "missing",
            "--output",
            output,
            *extra,
            "--device",
            "cpu",
        )
    assert message in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_output_alias_and_stale_directory(tmp_path, monkeypatch, capsys):
    images = tmp_path / "images"
    images.mkdir()
    output = tmp_path / "scene"
    npz = output.with_suffix(".npz")
    npz.write_bytes(b"existing")
    with pytest.raises(SystemExit, match="2"):
        _run(
            infer,
            monkeypatch,
            "--checkpoint",
            "unused",
            "--images",
            images,
            "--output",
            output,
            "--ply",
            npz,
            "--device",
            "cpu",
        )
    assert "different files" in capsys.readouterr().err
    assert npz.read_bytes() == b"existing"
    output.mkdir()
    stale = output / "K1.npz"
    stale.write_bytes(b"previous run")
    with pytest.raises(SystemExit, match="2"):
        _run(
            demo,
            monkeypatch,
            "--checkpoint",
            "unused",
            "--images",
            images,
            "--output",
            output,
            "--no-ply",
            "--device",
            "cpu",
        )
    assert "new or empty directory" in capsys.readouterr().err
    assert stale.read_bytes() == b"previous run"


def test_benchmark_arguments_before_cuda(monkeypatch, capsys):
    def forbidden():
        pytest.fail("touched CUDA before validating arguments")

    monkeypatch.setattr(benchmark_memory.torch.cuda, "init", forbidden)
    with pytest.raises(SystemExit, match="2"):
        _run(
            benchmark_memory,
            monkeypatch,
            "--checkpoint",
            "unused",
            "--frames",
            "1",
            "--height",
            "417",
        )
    assert "positive multiple of 16" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("opened", "read", "message"),
    [
        (False, False, "could not open video"),
        (True, False, "no decodable frames"),
        (True, True, "could not write video frame"),
    ],
)
def test_video_releases_capture(tmp_path, monkeypatch, opened, read, message):
    captured = Namespace(
        released=False, isOpened=lambda: opened, read=lambda: (read, None)
    )
    captured.release = lambda: setattr(captured, "released", True)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _path: captured)
    monkeypatch.setattr(cv2, "imwrite", lambda *_: False)
    with pytest.raises((ValueError, OSError), match=message):
        infer.video_frames(Path("input.avi"), 1, tmp_path)
    assert captured.released


def test_inference_and_export(tmp_path, tiny_model, monkeypatch, capsys):
    images = tmp_path / "images"
    images.mkdir()
    Image.new("RGB", (16, 16), (125, 125, 125)).save(images / "frame.png")
    (images / "ignore.png").mkdir()
    monkeypatch.setattr(
        LoopMapper,
        "from_checkpoint",
        lambda *args, **kwargs: LoopMapper(tiny_model, "cpu"),
    )
    npz = tmp_path / "nested" / "scene.npz"
    ply = tmp_path / "nested" / "scene.ply"
    _run(
        infer,
        monkeypatch,
        "--checkpoint",
        "unused",
        "--images",
        images,
        "--output",
        npz.with_suffix(""),
        "--ply",
        ply,
        "--steps",
        1,
        "--device",
        "cpu",
    )
    assert str(npz) in capsys.readouterr().out
    with np.load(npz, allow_pickle=False) as result:
        assert list(result["frames"]) == ["frame.png"]
        assert result["points"].shape == (1, 512, 512, 3)
    header, vertices = ply.read_bytes().split(b"end_header\n", 1)
    assert b"binary_little_endian" in header and len(vertices) % 15 == 0
    archive = tmp_path / "scene.zip"
    _run(export_colmap, monkeypatch, npz, archive, "--max-points", "1")
    with ZipFile(archive) as scene:
        assert "images/frame_000001.png" in scene.namelist()
    output = tmp_path / "demo"
    _run(
        demo,
        monkeypatch,
        "--checkpoint",
        "unused",
        "--images",
        images,
        "--output",
        output,
        "--long-side",
        16,
        "--max-steps",
        1,
        "--no-ply",
        "--device",
        "cpu",
    )
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    assert summary["files"] == ["K_stop.npz"]


def test_colmap_cli_reports_missing_keys(tmp_path, monkeypatch, capsys):
    source = tmp_path / "bad.npz"
    np.savez(source, points=np.zeros(0))
    output = tmp_path / "scene.zip"
    with pytest.raises(SystemExit, match="2"):
        _run(export_colmap, monkeypatch, source, output)
    assert "camera_to_world, intrinsics, images" in capsys.readouterr().err
    assert not output.exists()


def test_finite_point_cloud_and_ply(tmp_path):
    points = np.array([[[[1, 2, 3], [np.nan, 2, 3], [4, 5, 6]]]])
    images = np.full((1, 3, 1, 3), 0.5)
    xyz, rgb = point_cloud(points, images)
    np.testing.assert_array_equal(xyz, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(rgb, [[128, 128, 128], [128, 128, 128]])
    points[:] = np.nan
    xyz, rgb = point_cloud(points, images)
    assert xyz.shape == rgb.shape == (0, 3)
    output = tmp_path / "empty.ply"
    write_ply(output, xyz, rgb)
    assert b"element vertex 0\n" in output.read_bytes()
    with pytest.raises(ValueError, match="match the points"):
        write_ply(output, np.ones((2, 3)), np.zeros((1, 3), dtype=np.uint8))


def test_sky_constant_invalid_and_local_model(tmp_path, monkeypatch):
    model = tmp_path / "skyseg.onnx"
    model.touch()
    monkeypatch.setenv("LOOPMAP_SKYSEG_MODEL", str(model))
    assert resolve_sky_model() == model
    with pytest.raises(FileNotFoundError, match="regular file"):
        resolve_sky_model(tmp_path)
    response = np.full((1, 1, 320, 320), 0.5, dtype=np.float32)
    session = Namespace(
        get_inputs=lambda: [Namespace(name="x")],
        get_outputs=lambda: [Namespace(name="y")],
        run=lambda *_: [response],
    )
    image = np.zeros((8, 12, 3), dtype=np.uint8)
    with np.errstate(all="raise"):
        assert non_sky_mask_from_response(
            run_skyseg(session, image), (8, 12)
        ).all()
    response[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        run_skyseg(session, image)


def test_cli_resize_policy_and_preflight_edge_cases(
    tmp_path, monkeypatch, capsys
):
    from loopmap.utils.visualization import reconstruction_scene, select_points

    mixed = tmp_path / "mixed"
    mixed.mkdir()
    Image.new("RGB", (64, 32)).save(mixed / "00.png")
    Image.new("RGB", (32, 64)).save(mixed / "01.png")
    checkpoint = tmp_path / "unused.safetensors"
    checkpoint.write_bytes(b"")
    called = False

    def fail(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("checkpoint loader should not run")

    monkeypatch.setattr(LoopMapper, "from_checkpoint", classmethod(fail))
    # Broken symlink, "." output, directory, and invalid device fail fast.
    broken = tmp_path / "broken_out"
    broken.symlink_to(tmp_path / "missing_target")
    for argv in (
        ["--checkpoint", checkpoint, "--images", mixed, "--output", broken],
        ["--checkpoint", checkpoint, "--images", mixed, "--output", "."],
        ["--checkpoint", checkpoint, "--images", mixed, "--output", mixed],
        [
            "--checkpoint",
            checkpoint,
            "--images",
            mixed,
            "--output",
            tmp_path / "scene.npz",
            "--device",
            "bogus:0",
        ],
    ):
        with pytest.raises(SystemExit, match="2"):
            _run(infer, monkeypatch, *argv)
    with pytest.raises(SystemExit, match="2"):
        _run(
            demo,
            monkeypatch,
            "--checkpoint",
            checkpoint,
            "--images",
            mixed,
            "--output",
            broken,
        )
    assert not called
    capsys.readouterr()

    # Default --resize-policy crop and --resize-policy stretch allow
    # mixed-aspect images in loopmap-infer; --resize-policy strict rejects them.
    from tests.conftest import make_tiny_model

    mapper = LoopMapper(make_tiny_model(), "cpu")
    monkeypatch.setattr(
        LoopMapper,
        "from_checkpoint",
        classmethod(lambda cls, *_a, **_k: mapper),
    )
    with pytest.raises(SystemExit, match="2"):
        _run(
            infer,
            monkeypatch,
            "--checkpoint",
            checkpoint,
            "--images",
            mixed,
            "--output",
            tmp_path / "strict.npz",
            "--long-side",
            "32",
            "--resize-policy",
            "strict",
            "--steps",
            "1",
            "--device",
            "cpu",
        )
    capsys.readouterr()

    out_crop = tmp_path / "cropped.npz"
    _run(
        infer,
        monkeypatch,
        "--checkpoint",
        checkpoint,
        "--images",
        mixed,
        "--output",
        out_crop,
        "--long-side",
        "32",
        "--steps",
        "1",
        "--device",
        "cpu",
    )
    assert out_crop.is_file()

    out_npz = tmp_path / "stretched.npz"
    _run(
        infer,
        monkeypatch,
        "--checkpoint",
        checkpoint,
        "--images",
        mixed,
        "--output",
        out_npz,
        "--long-side",
        "32",
        "--resize-policy",
        "stretch",
        "--steps",
        "1",
        "--device",
        "cpu",
    )
    assert out_npz.is_file()

    # select_points drops float64 coordinates that overflow float32.
    huge = np.array([[[[1e39, 0.0, 1.0], [1.0, 2.0, 3.0]]]], dtype=np.float64)
    rgb = np.full((1, 3, 1, 2), 0.5, dtype=np.float32)
    xyz, colors = select_points(huge, rgb, max_points=10)
    assert xyz.shape == (1, 3) and np.isfinite(xyz).all()
    reconstruction_scene(xyz, colors)
