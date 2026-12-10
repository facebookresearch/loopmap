# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""3D scene export, sky segmentation and the Gradio demo's callbacks.

Summary of tests in this file:
- test_select_points_filters_masks_frames_and_background: keep masks (sky), the
  optional confidence percentile, frame choice, background filters and the point
  cap select the expected points and colors.
- test_non_edge_masks_drop_only_depth_discontinuities: on two fronto-parallel
  planes (depths 1 and 2) split down the middle, only pixels within 2 px of
  the depth jump are edges; a single plane has none; masks are SE(3)-invariant,
  non-finite and non-positive-depth pixels stay kept without warnings, and
  invalid shapes raise ValueError.
- test_point_selection_validation_and_chunked_order: chunked selection retains
  seeded order; nonfinite data and mismatched image grids are handled.
- test_frustum_includes_skew_and_rejects_mismatched_cameras: skew changes
  corner rays and unmatched camera arrays fail clearly.
- test_reconstruction_scene_exports_glb: points and one wireframe frustum (8
  thin edge tubes) per camera export to a GLB that loads back.
- test_skyseg_pre_and_post_processing: `run_skyseg` feeds the model a 320x320
  ImageNet-standardized RGB tensor and min-max normalizes its output; responses
  below 32 are non-sky at the image size (VGGT's `segment_sky`).
- test_sky_segmenter_on_a_real_sky: with `$LOOPMAP_SKYSEG_MODEL`, a blue upper
  half over a textured lower half is segmented as sky above and not below
  (skipped without the model or onnxruntime).
- test_gradio_callbacks_run_the_loop_and_render: with a tiny model and a stub
  sky segmenter, the upload, reconstruct and render callbacks write K_stop
  (primary) and the requested passes without duplicating K<stop>, report
  K_stop, filter the sky with masks cached per run, and re-render a chosen pass
  and frame (skipped without gradio); "Decode all passes" saves every pass
  (also when continuing) and the viewer steps through them, opening on the
  chosen pass, with every pass's scene sharing one center; the Blocks app
  builds.
- test_gradio_mixed_aspect_and_friendly_errors: strict mode rejects mixed
  aspect ratios with a friendly gr.Error that omits server workdir paths,
  stretch mode succeeds, and unreadable images fail cleanly without leaking
  workdir paths.
- test_gradio_continue_loop_primary_none_and_atomic_k_stop: continuing an
  evicted run whose recomputed initial loop stops (leaving `loop.primary` as
  None) preserves and atomically updates `K_stop.npz` without error.
- test_gradio_render_rejects_path_traversal_and_bad_frames: `render` rejects
  directories outside `--workdir`, malformed pass names, and invalid or
  out-of-range frame selections with `gr.Error`.
- test_gradio_viewer_html_escaping_and_encoding: `viewer_html` percent-encodes
  relative GLB URLs, escapes `</script>` and `&`, and replaces `__INITIAL__`
  before `__STEPS__`.
- test_gradio_slam_exports_decoded_steps_and_uploads: `reconstruct_slam`
  records `decoded_steps` in `summary.json`, coerces None numeric inputs,
  exports per-pass TUM trajectories and `trajectory_npz`, and upload helpers
  avoid empty run folders and deduplicate colliding filenames.
"""

from __future__ import annotations

import importlib.util
import os
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from loopmap.utils.edges import non_edge_masks
from loopmap.utils.sky import non_sky_mask_from_response, run_skyseg
from loopmap.utils.visualization import (
    frustum_vertices_camera,
    reconstruction_scene,
    select_points,
)
from tests.conftest import make_tiny_model


def _arrays(views: int = 2, height: int = 4, width: int = 6):
    rng = np.random.default_rng(0)
    points = rng.normal(size=(views, height, width, 3)).astype(np.float32)
    images = rng.random((views, 3, height, width)).astype(np.float32)
    return points, images


def test_select_points_filters_masks_frames_and_background() -> None:
    points, images = _arrays()
    xyz, colors = select_points(points, images)
    assert xyz.shape == (48, 3) and colors.dtype == np.uint8
    keep = np.ones((2, 4, 6), dtype=bool)
    keep[:, :2] = False  # e.g. sky in the upper half
    assert len(select_points(points, images, keep_mask=keep)[0]) == 24
    xyz, _ = select_points(points, images, frames=[1])
    np.testing.assert_allclose(xyz, points[1].reshape(-1, 3))
    images[:, :, 0, 0] = 0.0
    assert (
        len(select_points(points, images, filter_black_background=True)[0])
        == 46
    )
    assert len(select_points(points, images, max_points=10)[0]) == 10


def test_non_edge_masks_drop_only_depth_discontinuities() -> None:
    import warnings

    height, width, focal = 16, 20, 20.0
    v, u = np.mgrid[:height, :width].astype(np.float32)
    rays = np.stack(
        [(u - width / 2) / focal, (v - height / 2) / focal, np.ones_like(u)],
        axis=-1,
    )
    depth = np.where(u < width // 2, 1.0, 2.0).astype(np.float32)
    identity = np.eye(4, dtype=np.float32)[None]
    cam_points = rays * depth[..., None]
    keep = non_edge_masks(cam_points[None], identity)[0]
    distance = np.minimum(np.abs(u - (width // 2 - 1)), np.abs(u - width // 2))
    assert not keep.all() and keep[distance > 2].all()
    assert (distance[~keep] <= 2).all()
    assert non_edge_masks(rays[None], identity).all()

    # Rigid camera-to-world transform preserves the exact edge mask.
    angle = np.float32(0.7)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    rotation = np.array(
        [[cos_a, 0.0, sin_a], [0.0, 1.0, 0.0], [-sin_a, 0.0, cos_a]],
        dtype=np.float32,
    )
    translation = np.array([1.5, -2.0, 3.25], dtype=np.float32)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3], pose[:3, 3] = rotation, translation
    world_points = cam_points @ rotation.T + translation
    assert np.array_equal(
        non_edge_masks(world_points[None], pose[None])[0], keep
    )

    # Non-finite and non-positive-depth pixels are excluded from neighbourhoods
    # and kept without emitting RuntimeWarnings.
    mixed = cam_points.copy()
    mixed[2, 2] = np.nan
    mixed[3, 3] = np.inf
    mixed[8, width // 2] = 0.0
    mixed[9, width // 2] = -rays[9, width // 2]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mixed_keep = non_edge_masks(mixed[None], identity)[0]
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    for row, col in ((2, 2), (3, 3), (8, width // 2), (9, width // 2)):
        assert mixed_keep[row, col]

    with pytest.raises(ValueError, match="points must have shape"):
        non_edge_masks(cam_points, identity)
    with pytest.raises(ValueError, match="camera_to_world must have shape"):
        non_edge_masks(cam_points[None], np.eye(4, dtype=np.float32))


def test_point_selection_validation_and_chunked_order() -> None:
    points, images = _arrays(
        2, 257, 256
    )  # crosses the per-frame chunk boundary
    points[1, 0, 0] = np.nan
    images[0, 0, 1, 1] = np.inf
    frames = [1, 0]
    flat = points[frames].reshape(-1, 3)
    colors = images[frames].transpose(0, 2, 3, 1).reshape(-1, 3)
    kept = np.flatnonzero(
        np.isfinite(flat).all(axis=1) & np.isfinite(colors).all(axis=1)
    )
    sampled = kept[
        np.random.default_rng(12).choice(len(kept), 100, replace=False)
    ]
    actual_xyz, actual_rgb = select_points(
        points, images, frames=frames, max_points=100, seed=12
    )
    np.testing.assert_array_equal(actual_xyz, flat[sampled])
    np.testing.assert_array_equal(
        actual_rgb, (colors[sampled] * 255).round().astype(np.uint8)
    )
    with pytest.raises(ValueError, match="matching points"):
        select_points(points, images.transpose(0, 1, 3, 2))


def test_frustum_includes_skew_and_rejects_mismatched_cameras() -> None:
    k = np.array([[2.0, 1.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 1.0]])
    actual = frustum_vertices_camera(k, (2, 3), 2)
    np.testing.assert_allclose(
        actual[1], np.linalg.solve(k, [-0.5, -0.5, 1.0]) * 2
    )
    with pytest.raises(ValueError, match="intrinsics matrix per"):
        reconstruction_scene(
            np.empty((0, 3)),
            np.empty((0, 3)),
            np.tile(np.eye(4), (2, 1, 1)),
            k[None],
            (2, 3),
        )


def test_reconstruction_scene_exports_glb(tmp_path: Path) -> None:
    import trimesh

    points, images = _arrays()
    xyz, colors = select_points(points, images)
    poses = np.tile(np.eye(4), (2, 1, 1))
    poses[1, 0, 3] = 1.0
    intrinsics = np.tile(
        np.array([[5.0, 0, 2.5], [0, 5.0, 1.5], [0, 0, 1]]), (2, 1, 1)
    )
    scene = reconstruction_scene(xyz, colors, poses, intrinsics, (4, 6))
    assert {"points", "camera_000", "camera_001"} <= set(scene.geometry)
    # Cameras are wireframes: 8 thin tubes, not a filled frustum (a tube's area
    # is tiny next to the frustum's sides).
    camera = scene.geometry["camera_000"]
    assert (camera.visual.face_colors == [214, 40, 57, 255]).all()
    assert (
        scene.geometry["camera_001"].visual.face_colors == [214, 40, 57, 255]
    ).all()
    assert len(camera.split(only_watertight=False)) == 8
    assert camera.area < 0.5 * 4 * 0.5 * 0.5
    # Each camera node carries its pose (glTF axes): its apex (local origin)
    # lands at the camera center.
    transform, _ = scene.graph.get("camera_001")
    center = np.median(xyz, axis=0)
    np.testing.assert_allclose(
        transform[:3, 3],
        np.diag([1.0, -1.0, -1.0]) @ (poses[1, :3, 3] - center),
        atol=1e-6,
    )
    scene.export(tmp_path / "scene.glb")
    assert len(trimesh.load(tmp_path / "scene.glb").geometry) == 3


class _RecordingSession:
    """An ONNX-session stand-in returning a fixed response with a vertical
    gradient (sky low at the top)."""

    def __init__(self) -> None:
        self.inputs = None

    def get_inputs(self):
        return [Namespace(name="input")]

    def get_outputs(self):
        return [Namespace(name="output")]

    def run(self, names, feed):
        self.inputs = feed["input"]
        return [
            np.linspace(-3.0, 5.0, 320, dtype=np.float32)[
                None, None, :, None
            ].repeat(320, axis=3)
        ]


def test_skyseg_pre_and_post_processing() -> None:
    session = _RecordingSession()
    image_bgr = np.zeros((64, 96, 3), dtype=np.uint8)
    image_bgr[..., 0] = 255  # pure blue in BGR
    response = run_skyseg(session, image_bgr)
    assert (
        session.inputs.shape == (1, 3, 320, 320)
        and session.inputs.dtype == np.float32
    )
    # Blue -> RGB channel 2
    np.testing.assert_allclose(
        session.inputs[0, 2, 0, 0], (1.0 - 0.406) / 0.225, rtol=1e-6
    )
    np.testing.assert_allclose(
        session.inputs[0, 0, 0, 0], (0.0 - 0.485) / 0.229, rtol=1e-6
    )
    assert (
        response.dtype == np.uint8
        and response.min() == 0
        and response.max() == 255
    )
    mask = non_sky_mask_from_response(response, (64, 96))
    assert mask.shape == (64, 96) and mask[0].all() and not mask[-1].any()


def test_sky_segmenter_on_a_real_sky() -> None:
    pytest.importorskip("onnxruntime")
    if not os.environ.get("LOOPMAP_SKYSEG_MODEL"):
        pytest.skip("set LOOPMAP_SKYSEG_MODEL to skyseg.onnx")
    from loopmap.utils.sky import SkySegmenter

    rng = np.random.default_rng(0)
    image = np.zeros((3, 160, 240), dtype=np.float32)
    image[:, :80] = np.array([0.45, 0.65, 0.95])[:, None, None]  # sky blue
    image[:, 80:] = rng.random((3, 80, 240)) * 0.5  # dark texture
    masks = SkySegmenter().non_sky_masks(image[None])
    assert masks.shape == (1, 160, 240)
    assert masks[0, :60].mean() < 0.2 and masks[0, 100:].mean() > 0.8


def test_gradio_callbacks_run_the_loop_and_render(tmp_path: Path) -> None:
    pytest.importorskip("gradio")
    from PIL import Image

    from loopmap.inference import LoopMapper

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

    class StubSky:
        calls = 0

        def non_sky_masks(self, images):
            StubSky.calls += 1
            masks = np.ones((images.shape[0], *images.shape[-2:]), dtype=bool)
            masks[:, : images.shape[-2] // 2] = False
            return masks

    demo.SKY = StubSky()
    uploads = []
    for index in range(3):
        path = tmp_path / f"{index}.png"
        Image.fromarray(
            (np.random.default_rng(index).random((40, 64, 3)) * 255).astype(
                np.uint8
            )
        ).save(path)
        uploads.append(str(path))

    run_dir, gallery, message = demo.handle_uploads(uploads, None, 1.0)
    assert len(gallery) == 3 and "3 images" in message
    viewer, npz, glb, log, pass_update, frame_update = demo.reconstruct(
        run_dir, 3, "1", 1e9, 1, True, True, False, False, False
    )
    assert (
        Path(glb).exists()
        and npz.endswith("K_stop.npz")
        and "K_stop = 2" in log
    )
    assert (
        viewer.startswith("<iframe ")
        and 'title="Interactive 3D reconstruction"' in viewer
        and f"/gradio_api/file={Path(glb).resolve()}" in viewer
        and "pointSize" in viewer
    )
    assert (
        pass_update["choices"] == ["K_stop (pass 2)", "K1"]
        and len(frame_update["choices"]) == 4
    )

    import trimesh

    def point_count(glb_path: str) -> int:
        return len(trimesh.load(glb_path).geometry["points"].vertices)

    full = point_count(
        demo.render(run_dir, "K1", "All", False, False, False, False, False)[2]
    )
    no_sky = point_count(
        demo.render(run_dir, "K1", "All", False, True, False, False, False)[2]
    )
    assert no_sky == full // 2
    demo.render(
        run_dir,
        "K_stop (pass 2)",
        "1: 1.png",
        True,
        True,
        True,
        True,
        False,
    )
    assert StubSky.calls == 1 and (Path(run_dir) / "non_sky_masks.npy").exists()
    from urllib.parse import unquote

    def export_path(
        format_name: str, mask_sky: bool = True, filter_edges: bool = False
    ) -> Path:
        markup = demo.export_result(
            run_dir,
            "K1",
            format_name,
            "All",
            False,
            mask_sky,
            False,
            False,
            filter_edges,
        )
        assert markup.startswith('<a href="./gradio_api/file=')
        return Path(unquote(markup.split("file=", 1)[1].split('"', 1)[0]))

    assert export_path("npz").name == "K1.npz"
    assert export_path("glb").suffix == ".glb"
    exported = export_path("colmap")
    assert exported.suffix == ".zip" and exported.is_file()
    assert export_path("colmap") == exported
    assert export_path("colmap", False) != exported
    with pytest.raises(Exception, match="requires a SLAM reconstruction"):
        export_path("tum")
    trajectory = Path(run_dir) / "trajectory_tum.txt"
    trajectory.write_text("0 0 0 0 0 0 0 1\n")
    assert export_path("tum") == trajectory

    # Exercise filter_edges=True end-to-end on piecewise-planar geometry (tiny
    # random weights have noisy depth at every pixel): single-frame scoping,
    # no double K_stop pass, disk caching across sky toggles and COLMAP export.
    for npz_name in ("K1.npz", "K_stop.npz"):
        pass_path = Path(run_dir) / npz_name
        with np.load(pass_path) as arrays:
            payload = {name: arrays[name] for name in arrays.files}
        views, height, width, _ = payload["points"].shape
        v_grid, u_grid = np.mgrid[:height, :width].astype(np.float32)
        rays = np.stack(
            [
                (u_grid - width / 2) / 32.0,
                (v_grid - height / 2) / 32.0,
                np.ones_like(u_grid),
            ],
            axis=-1,
        )
        step_depth = np.where(u_grid < width // 2, 1.0, 2.0).astype(np.float32)
        payload["points"] = np.broadcast_to(
            rays * step_depth[..., None], (views, height, width, 3)
        ).copy()
        payload["camera_to_world"] = np.broadcast_to(
            np.eye(4, dtype=np.float32), (views, 4, 4)
        ).copy()
        demo._atomic_savez(pass_path, **payload)

    edge_call_views: list[int] = []
    real_non_edge_masks = demo.non_edge_masks

    def spy_non_edge_masks(points, camera_to_world, **kwargs):
        edge_call_views.append(points.shape[0])
        return real_non_edge_masks(points, camera_to_world, **kwargs)

    demo.non_edge_masks = spy_non_edge_masks
    demo.render(
        run_dir,
        "K_stop (pass 2)",
        "1: 1.png",
        True,
        True,
        True,
        True,
        True,
    )
    assert edge_call_views == [1, 1]
    assert not list(Path(run_dir).glob("non_edge_masks_*.npy"))

    edge_call_views.clear()
    planar_full = point_count(
        demo.render(run_dir, "K1", "All", False, False, False, False, False)[2]
    )
    no_edges = point_count(
        demo.render(run_dir, "K1", "All", False, False, False, False, True)[2]
    )
    assert edge_call_views == [3, 3]
    assert len(list(Path(run_dir).glob("non_edge_masks_*.npy"))) == 2
    no_sky_and_edges = point_count(
        demo.render(run_dir, "K1", "All", False, True, False, False, True)[2]
    )
    assert edge_call_views == [3, 3]
    with np.load(Path(run_dir) / "K1.npz") as arrays:
        expected_edges = real_non_edge_masks(
            arrays["points"], arrays["camera_to_world"]
        )
        expected_sky = np.load(Path(run_dir) / "non_sky_masks.npy")
    assert 0 < no_edges < planar_full
    assert no_edges == int(expected_edges.sum())
    assert 0 < no_sky_and_edges < no_edges
    assert no_sky_and_edges == int((expected_sky & expected_edges).sum())
    exported_no_edges = export_path("colmap", True, False)
    exported_with_edges = export_path("colmap", True, True)
    assert (
        exported_with_edges.suffix == ".zip" and exported_with_edges.is_file()
    )
    assert exported_with_edges != exported_no_edges
    assert edge_call_views == [3, 3]
    demo.non_edge_masks = real_non_edge_masks
    # A single image is accepted (depth, intrinsics and points; the one camera
    # is the identity).
    single_dir, _, _ = demo.handle_uploads(uploads[:1], None, 1.0)
    _, single_npz, _, single_log, _, _ = demo.reconstruct(
        single_dir, 2, "", 1e9, 1, True, False, False, False, False
    )
    assert "1 images" in single_log
    with np.load(single_npz) as arrays:
        assert arrays["points"].shape[0] == 1 and np.allclose(
            arrays["camera_to_world"][0], np.eye(4), atol=1e-5
        )

    # Decode all passes: every pass is saved and the viewer steps through them
    # (K slider), opening on K_stop; the scenes share one center, so camera 0
    # (the reference view, at the origin) sits at the same spot in every pass.
    import html
    import json
    import re

    def viewer_steps(viewer_html: str) -> tuple[list[dict], int]:
        page = html.unescape(viewer_html)
        steps = json.loads(re.search(r"const STEPS = (\[.*?\]);", page)[1])
        return steps, int(re.search(r"const INITIAL = (\d+);", page)[1])

    all_dir, _, _ = demo.handle_uploads(uploads, None, 1.0)
    viewer, npz, glb, log, pass_update, _ = demo.reconstruct(
        all_dir,
        4,
        "2",
        0.0,
        1,
        True,
        False,
        False,
        False,
        False,
        decode_all=True,
    )
    assert "K_stop = 4" in log and pass_update["choices"] == [
        "K_stop (pass 4)",
        "K1",
        "K2",
        "K3",
    ]
    assert not (Path(all_dir) / "K4.npz").exists()
    steps, initial = viewer_steps(viewer)
    assert [step["label"] for step in steps] == [
        "K = 1",
        "K = 2",
        "K = 3",
        "K = 4 (K_stop)",
    ]
    assert initial == 3 and steps[3]["url"].split("?")[0].endswith(
        Path(glb).name
    )
    origins = [
        trimesh.load(
            Path(all_dir) / step["url"].split("?")[0].split("/")[-1]
        ).graph.get("camera_000")[0][:3, 3]
        for step in steps
    ]
    for origin in origins[1:]:
        np.testing.assert_allclose(origin, origins[0], atol=1e-6)
    # Choosing another pass opens the viewer there (GLBs reused).
    viewer_k2, _, _ = demo.render(
        all_dir, "K2", "All", True, False, False, False, False
    )
    assert viewer_steps(viewer_k2)[1] == 1
    # Continuing with "Decode all passes" saves every new pass without
    # duplicating K_stop.
    viewer, npz, _, log, pass_update, _, _ = demo.continue_loop(
        all_dir, 2, True, False, False, False, False, True
    )
    assert npz.endswith("K_stop.npz") and pass_update["choices"] == [
        "K_stop (pass 6)",
        "K1",
        "K2",
        "K3",
        "K4",
        "K5",
    ]
    assert not (Path(all_dir) / "K6.npz").exists()
    steps, initial = viewer_steps(viewer)
    assert len(steps) == 6 and initial == 5 and "K_stop" in steps[5]["label"]
    demo.build_app()


def _load_demo(tmp_path: Path):
    pytest.importorskip("gradio")
    from loopmap.inference import LoopMapper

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
        keep_states=4,
    )
    demo.MODEL = LoopMapper(make_tiny_model(), device="cpu")
    return demo


def _save_image(path: Path, hw: tuple[int, int], seed: int) -> str:
    from PIL import Image

    rng = np.random.default_rng(seed)
    Image.fromarray((rng.random((*hw, 3)) * 255).astype(np.uint8)).save(path)
    return str(path)


def test_gradio_mixed_aspect_and_friendly_errors(tmp_path: Path) -> None:
    gr = pytest.importorskip("gradio")
    demo = _load_demo(tmp_path)
    uploads = [
        _save_image(tmp_path / "landscape.png", (40, 64), 0),
        _save_image(tmp_path / "portrait.png", (64, 40), 1),
    ]
    run_dir, _, _ = demo.handle_uploads(uploads, None, 1.0)
    with pytest.raises(gr.Error) as exc_info:
        demo.reconstruct(
            run_dir,
            2,
            "",
            1e9,
            1,
            True,
            False,
            False,
            False,
            False,
        )
    message = str(exc_info.value)
    assert "portrait.png" in message
    assert str(tmp_path) not in message
    assert demo.ARGS.workdir not in message

    _, npz, glb, log, _, _ = demo.reconstruct(
        run_dir,
        2,
        "",
        1e9,
        1,
        True,
        False,
        False,
        False,
        False,
        stretch_mixed_aspect=True,
    )
    assert Path(npz).is_file() and Path(glb).is_file() and "2 images" in log

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not a valid image")
    bad_dir, _, _ = demo.handle_uploads([str(corrupt)], None, 1.0)
    with pytest.raises(gr.Error) as bad_exc:
        demo.reconstruct(
            bad_dir,
            2,
            "",
            1e9,
            1,
            True,
            False,
            False,
            False,
            False,
        )
    assert demo.ARGS.workdir not in str(bad_exc.value)
    assert str(tmp_path) not in str(bad_exc.value)


def test_gradio_continue_loop_primary_none_and_atomic_k_stop(
    tmp_path: Path,
) -> None:
    import json

    demo = _load_demo(tmp_path)
    uploads = [
        _save_image(tmp_path / f"img_{i}.png", (40, 64), i) for i in range(2)
    ]
    run_dir, _, _ = demo.handle_uploads(uploads, None, 1.0)
    demo.reconstruct(run_dir, 2, "", 0.0, 1, True, False, False, False, False)
    # Simulate an evicted state where recomputing the initial passes now fires
    # the stopping rule at pass 2, so the resumed loop returns primary=None.
    demo.STATES.clear()
    summary_path = Path(run_dir) / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["stopped"] is False
    summary["stopping_rule"]["cutoff"] = 1e9
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    _, npz, _, log, pass_update, _, _ = demo.continue_loop(
        run_dir, 2, True, False, False, False, False
    )
    assert Path(run_dir, "K_stop.npz").is_file()
    assert not (Path(run_dir) / "K2.npz").exists()
    assert npz.endswith("K_stop.npz")
    assert "K_stop = 2" in log
    assert pass_update["choices"] == ["K_stop (pass 2)", "K4"]
    updated = json.loads(summary_path.read_text(encoding="utf-8"))
    assert updated["stopped"] is True and updated["stop_step"] == 2


def test_gradio_render_rejects_path_traversal_and_bad_frames(
    tmp_path: Path,
) -> None:
    gr = pytest.importorskip("gradio")
    demo = _load_demo(tmp_path)
    uploads = [
        _save_image(tmp_path / f"v_{i}.png", (40, 64), i) for i in range(2)
    ]
    run_dir, _, _ = demo.handle_uploads(uploads, None, 1.0)
    demo.reconstruct(run_dir, 2, "", 1e9, 1, True, False, False, False, False)

    with pytest.raises(gr.Error, match="Invalid reconstruction directory"):
        demo.render(
            str(tmp_path),
            "K_stop (pass 2)",
            "All",
            True,
            False,
            False,
            False,
            False,
        )
    with pytest.raises(gr.Error, match="Invalid reconstruction directory"):
        demo.render(
            str(Path(run_dir) / ".."),
            "K_stop (pass 2)",
            "All",
            True,
            False,
            False,
            False,
            False,
        )
    for bad_pass in ("../K_stop", "K_stop/../evil", "foo"):
        with pytest.raises(gr.Error, match="Invalid reconstruction pass"):
            demo.render(
                run_dir,
                bad_pass,
                "All",
                True,
                False,
                False,
                False,
                False,
            )
    with pytest.raises(gr.Error, match="Invalid frame selection"):
        demo.render(
            run_dir,
            "K_stop (pass 2)",
            "bad: frame",
            True,
            False,
            False,
            False,
            False,
        )
    with pytest.raises(gr.Error, match="out of range"):
        demo.render(
            run_dir,
            "K_stop (pass 2)",
            "99: missing.png",
            True,
            False,
            False,
            False,
            False,
        )


def test_gradio_viewer_html_escaping_and_encoding(tmp_path: Path) -> None:
    import html
    import json
    import re

    demo = _load_demo(tmp_path)
    tricky_dir = tmp_path / "dir with space#1&__INITIAL__" / "scene?a=1<"
    tricky_dir.mkdir(parents=True)
    glb = tricky_dir / "script>.glb"
    glb.write_bytes(b"glTF")
    markup = demo.viewer_html([(1, "K = 1 </script>&__INITIAL__", glb)], 0)
    page = html.unescape(markup.split('srcdoc="', 1)[1].rsplit('">', 1)[0])
    steps_match = re.search(r"const STEPS = (\[.*?\]);", page)
    initial_match = re.search(r"const INITIAL = (\d+);", page)
    assert steps_match is not None and initial_match is not None
    raw_steps = steps_match[1]
    assert "</script>" not in raw_steps
    assert "\\u003c/script\\u003e" in raw_steps
    assert "\\u0026" in raw_steps
    steps = json.loads(raw_steps)
    assert int(initial_match[1]) == 0
    assert steps[0]["label"] == "K = 1 </script>&__INITIAL__"
    url_base = steps[0]["url"].split("?v=", 1)[0]
    assert url_base.startswith("./gradio_api/file=")
    assert "%20" in url_base and "%23" in url_base and "%3F" in url_base
    assert "__INITIAL__" in url_base
    assert "safeGet(" in page and "resolveStepUrl(" in page
    assert "pagehide" in page and "Number(a.name.slice(7))" in page
    assert "__loopmapViewerFallback" in page


def test_gradio_slam_exports_decoded_steps_and_uploads(
    tmp_path: Path,
) -> None:
    import json
    from urllib.parse import unquote

    gr = pytest.importorskip("gradio")
    demo = _load_demo(tmp_path)

    # Empty upload does not create a run folder.
    empty_dir, empty_gallery, empty_msg = demo.handle_uploads([], None, 1.0)
    assert empty_dir == "" and empty_gallery == []
    assert "Upload images" in empty_msg
    assert not Path(demo.ARGS.workdir).exists()

    # Colliding basenames from different folders are preserved via dedup prefix.
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    dup_a = _save_image(dir_a / "frame.png", (40, 64), 10)
    dup_b = _save_image(dir_b / "frame.png", (40, 64), 11)
    dup_dir, dup_gallery, _ = demo.handle_uploads([dup_a, dup_b], None, 1.0)
    assert len(dup_gallery) == 2
    saved_names = sorted(p.name for p in (Path(dup_dir) / "images").iterdir())
    assert saved_names == ["0001_frame.png", "frame.png"]

    # SLAM run with None numeric inputs coerced and decoded_steps recorded.
    uploads = [
        _save_image(tmp_path / f"s_{i:02d}.png", (40, 64), i) for i in range(6)
    ]
    run_dir, _, _, _ = demo.handle_uploads_and_reset(
        uploads, None, 1.0, demo.SLAM_MODE
    )
    outputs = demo.reconstruct_slam(
        run_dir,
        2,
        "1",
        0.0,
        1,
        None,
        None,
        3,
        None,
        None,
        False,
        True,
        False,
        False,
        False,
        False,
    )
    result_dir = Path(outputs[6])
    summary = json.loads((result_dir / "summary.json").read_text("utf-8"))
    assert summary["decoded_steps"] == [1, 2]

    def export_file(pass_choice: str, fmt: str) -> Path:
        link = demo.export_result(
            str(result_dir),
            pass_choice,
            fmt,
            "All",
            True,
            False,
            False,
            False,
            False,
        )
        return Path(unquote(link.split("file=", 1)[1].split('"', 1)[0]))

    tum_stop = export_file("K_stop (pass 2)", "tum")
    tum_k1 = export_file("K1", "tum")
    assert tum_stop.name == "trajectory_tum_K2.txt"
    assert tum_k1.name == "trajectory_tum_K1.txt"
    with np.load(result_dir / "trajectory.npz") as arrays:
        np.testing.assert_allclose(
            np.loadtxt(tum_k1)[:, 1:4],
            arrays["camera_to_world_K1"][:, :3, 3],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            np.loadtxt(tum_stop)[:, 1:4],
            arrays["camera_to_world"][:, :3, 3],
            atol=1e-6,
        )
    traj_npz = export_file("K_stop (pass 2)", "trajectory_npz")
    assert traj_npz == (result_dir / "trajectory.npz").resolve()
    assert ("SLAM trajectory (.npz, SLAM only)", "trajectory_npz") in (
        demo.EXPORT_FORMATS
    )
    with pytest.raises(gr.Error, match="requires a SLAM reconstruction"):
        demo.reconstruct(
            dup_dir,
            2,
            "",
            1e9,
            1,
            True,
            False,
            False,
            False,
            False,
        )
        demo.export_result(
            dup_dir,
            "K_stop (pass 2)",
            "trajectory_npz",
            "All",
            True,
            False,
            False,
            False,
            False,
        )

    # Video upload in SLAM mode skips Reconstruction PNG extraction until
    # switched, and resample_video resamples in place without a new run folder.
    import cv2

    video = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (64, 40)
    )
    if writer.isOpened():
        rng = np.random.default_rng(7)
        for _ in range(25):
            writer.write((rng.random((40, 64, 3)) * 255).astype(np.uint8))
        writer.release()
        vid_run, vid_gallery, _, _ = demo.handle_uploads_and_reset(
            None, str(video), 1.0, demo.SLAM_MODE
        )
        assert vid_gallery == []
        assert list((Path(vid_run) / "images").iterdir()) == []
        _, _, recon_gallery, _ = demo.switch_mode(
            demo.RECONSTRUCTION_MODE, vid_run, 1.0
        )
        assert len(recon_gallery) == 3
        resampled_gallery, _ = demo.resample_video(
            vid_run, 2.0, demo.RECONSTRUCTION_MODE
        )
        assert len(resampled_gallery) == 5
        assert len(list(Path(demo.ARGS.workdir).iterdir())) == 3
