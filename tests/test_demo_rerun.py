# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Summary of tests in this file:

- test_replay_preflight rejects bad settings and existing destinations.
- test_replay_invalid_summary rejects invalid batch measurements.
- test_replay_invalid_pass rejects incomplete archives and mismatched cameras.
- test_replay_cloud applies display filters without changing RGB or depth.
- test_replay_views checks the camera calibration and synchronized timeline.
- test_replay_timings checks the logged batch time and throughput.
- test_replay_export verifies standalone and timed single-view recordings.
- test_replay_interrupted_export leaves no partial recording on failure.
"""

import json
import subprocess
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from demo import demo_rerun


def _pass(views=2):
    poses = np.tile(np.eye(4, dtype=np.float32), (views, 1, 1))
    poses[:, 0, 3] = np.arange(views)
    depth = np.ones((views, 8, 16), dtype=np.float32)
    depth[:, :, 8:] = 3
    return dict(
        images=np.zeros((views, 3, 8, 16), dtype=np.float32),
        depth=depth,
        points=np.repeat(depth[..., None], 3, axis=-1),
        camera_to_world=poses,
        intrinsics=np.tile(np.eye(3, dtype=np.float32), (views, 1, 1)),
    )


def test_replay_preflight(tmp_path):
    source, dest = tmp_path / "pass.npz", tmp_path / "view.rrd"
    with pytest.raises(ValueError, match="replay-seconds"):
        demo_rerun.export(source, dest, max_points=4, duration=float("nan"))
    with pytest.raises(ValueError, match="max-depth"):
        demo_rerun.export(source, dest, max_points=4, duration=1, max_depth=0)
    with pytest.raises(ValueError, match="max-points"):
        demo_rerun.export(source, dest, max_points=0, duration=1)
    dest.write_bytes(b"existing")
    with pytest.raises(ValueError, match="new .rrd"):
        demo_rerun.export(source, dest, max_points=4, duration=1)
    assert dest.read_bytes() == b"existing"


@pytest.mark.parametrize(
    "steps,seconds,field",
    [(True, 1, "executed_steps"), (4, 0, "seconds"), (4, None, "seconds")],
)
def test_replay_invalid_summary(tmp_path, steps, seconds, field):
    summary = {"executed_steps": steps, "seconds": seconds}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError, match=field):
        demo_rerun.export(
            tmp_path, tmp_path / "view.rrd", max_points=4, duration=1
        )


def test_replay_invalid_pass(tmp_path):
    archive, dest = tmp_path / "pass.npz", tmp_path / "view.rrd"
    arrays = _pass()
    arrays["intrinsics"] = arrays["intrinsics"][:1]
    np.savez(archive, **arrays)
    with pytest.raises(ValueError, match="one camera"):
        demo_rerun.export(archive, dest, max_points=4, duration=2)
    del arrays["points"]
    np.savez(archive, **arrays)
    with pytest.raises(ValueError, match="missing.*points"):
        demo_rerun.export(archive, dest, max_points=4, duration=2)
    assert not dest.exists()


@pytest.fixture
def replay(tmp_path):
    archive = tmp_path / "pass.npz"
    np.savez(archive, **_pass())
    return demo_rerun._load_replay(archive, max_points=7, max_depth=2)


def test_replay_cloud(replay):
    np.testing.assert_array_equal(replay.points, np.ones((7, 3)))
    original = _pass()
    np.testing.assert_array_equal(replay.depth, original["depth"])
    np.testing.assert_array_equal(replay.images, original["images"])


def test_replay_views(replay):
    pytest.importorskip("rerun.blueprint")
    rec = Mock()
    demo_rerun._log_views(rec, replay, duration=6)
    timeline = []
    for method, args, kwargs in rec.mock_calls:
        if method == "set_time":
            assert args == ("replay",)
            timeline.append((kwargs["duration"], []))
        elif method == "log":
            timeline[-1][1].append(args[0])
    paths = ["world/camera", "world/camera/rgb", "world/camera/depth"]
    assert timeline == [(0, paths), (3, paths), (6, ["replay"])]
    cameras = [
        c.args for c in rec.log.call_args_list if c.args[0] == "world/camera"
    ]
    _, transform, pinhole, _ = cameras[1]
    assert transform.translation.as_arrow_array().to_pylist() == [[1, 0, 0]]
    assert pinhole.resolution.as_arrow_array().to_pylist() == [[16, 8]]


def test_replay_timings(replay):
    pytest.importorskip("rerun.blueprint")
    rec = Mock()
    demo_rerun._log_timings(rec, replay, demo_rerun._Timing(4, 0.5))
    measurements, strip = rec.log.call_args_list
    assert measurements.args[0] == "measurements"
    assert strip.args[0] == "timings"
    assert measurements.kwargs["static"] and strip.kwargs["static"]
    values = {
        str(batch.component_descriptor()): batch.as_arrow_array().to_pylist()[0]
        for batch in measurements.args[1].as_component_batches()
    }
    assert values == dict(
        views=2, executed_steps=4, inference_seconds=0.5, views_per_second=4
    )


@pytest.mark.parametrize("with_summary", [False, True])
def test_replay_export(tmp_path, with_summary):
    pytest.importorskip("rerun.blueprint")
    archive, dest = tmp_path / "K_stop.npz", tmp_path / "view.rrd"
    np.savez(archive, **_pass(views=1))
    if with_summary:
        (tmp_path / "summary.json").write_text(
            json.dumps({"executed_steps": 4, "seconds": 1.5})
        )
    source = tmp_path if with_summary else archive
    demo_rerun.export(source, dest, max_points=16, duration=2)
    subprocess.run(
        [sys.executable, "-m", "rerun_cli", "rrd", "verify", str(dest)],
        check=True,
    )


def test_replay_interrupted_export(tmp_path, monkeypatch):
    pytest.importorskip("rerun.blueprint")
    archive, dest = tmp_path / "pass.npz", tmp_path / "view.rrd"
    np.savez(archive, **_pass())
    monkeypatch.setattr(
        demo_rerun, "_log_views", Mock(side_effect=OSError("interrupted"))
    )
    with pytest.raises(OSError, match="interrupted"):
        demo_rerun.export(archive, dest, max_points=4, duration=2)
    assert list(tmp_path.iterdir()) == [archive]
