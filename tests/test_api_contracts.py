# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Summary of tests in this file:

- Continuations preserve the stop index and reject incompatible state.
- Options are consistent across entry points and don't change TF32 flags.
- Image loading records orientation, crop/PP-centering, and exact transforms.
- EXIF un-orientation helpers invert 3D camera poses and intrinsics exactly.
- The geometry decoder rejects invalid depth and emits explicit FP32.
"""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from loopmap import AdaptiveStoppingConfig, LoopMapper, load_image_sequence
from loopmap.inference import decode_cameras_and_points, inference_size_hw
from tests.conftest import make_tiny_model


def test_continuation_contract() -> None:
    mapper = LoopMapper(make_tiny_model(), "cpu")
    other = LoopMapper(make_tiny_model(seed=2), "cpu")
    x = torch.rand(2, 3, 32, 48)
    first = mapper.loop(
        x, max_steps=2, adaptive_stopping={"cutoff": 1e9}, return_state=True
    )
    assert first.state is not None and first.stop_step == 2 and first.stopped
    with pytest.raises(ValueError, match="different LoopMapper"):
        other.continue_loop(first.state, additional_steps=2)
    assert first.state.steps_done == 2
    continuation = mapper.continue_loop(first.state, additional_steps=2)
    assert continuation.stop_step == 2
    assert continuation.primary is None and continuation.stop_result is None
    assert continuation.latest.refinement_steps == 4
    assert list(continuation.reconstructions) == [4]
    assert first.state.steps_done == 4 and first.executed_steps == 2


def test_step_validation_and_fixed_inference() -> None:
    mapper = LoopMapper(make_tiny_model(), "cpu")
    x = torch.rand(2, 3, 32, 48)
    for keep in [False, True]:
        with pytest.raises(ValueError, match="max_steps.*integer"):
            mapper.loop(x, max_steps=1.5, return_state=keep)
        with pytest.raises(ValueError, match="decode_steps.*integer"):
            mapper.loop(x, decode_steps=[1.5], return_state=keep)
        with pytest.raises(ValueError, match="nonempty"):
            mapper.loop(x[:0], return_state=keep)
    for kwargs in [
        {"criterion": "invalid"},
        {"cutoff": float("nan")},
        {"patience": True},
    ]:
        with pytest.raises(ValueError):
            AdaptiveStoppingConfig(**kwargs)
        with pytest.raises(ValueError):
            AdaptiveStoppingConfig.from_mapping(kwargs)
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        result = mapper.loop(x, max_steps=3, adaptive_stopping=False)
        assert not result.stopped
        assert result.stop_step == result.executed_steps == 3
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    config = AdaptiveStoppingConfig(cutoff=0, max_steps=2)
    assert mapper.loop(x, adaptive_stopping=config).executed_steps == 2


def test_preprocessing_metadata(tmp_path: Path) -> None:
    normal = tmp_path / "normal.png"
    upright = tmp_path / "upright.jpg"
    image = Image.new("RGB", (96, 48))
    image.save(normal)
    exif = image.getexif()
    exif[274] = 6
    image.save(upright, exif=exif)
    # Default resize_policy="crop" handles mixed portrait/landscape EXIF sets
    # while keeping square pixels (sx == sy).
    cropped = load_image_sequence([normal, upright], long_side=64)
    assert cropped.images.shape == (2, 3, 32, 64)
    for tr in cropped.transforms:
        mat = tr.source_to_inference
        np.testing.assert_allclose(mat[0, 0], mat[1, 1], rtol=1e-3)
    assert cropped.transforms[1].crop_box_xyxy == (0, 36, 48, 60)
    assert cropped.transforms[1].raw_source_hw == (48, 96)

    with pytest.raises(ValueError, match="aspect ratio"):
        load_image_sequence(
            [normal, upright], long_side=48, resize_policy="strict"
        )
    sequence = load_image_sequence([upright], long_side=64)
    assert sequence.images.shape == (1, 3, 64, 32)
    transform = sequence.transforms[0]
    assert transform.path == upright and transform.exif_orientation == 6
    assert transform.exif_applied and transform.raw_source_hw == (48, 96)
    assert transform.source_hw == (96, 48) and transform.inference_hw == (
        64,
        32,
    )
    assert transform.crop_box_xyxy == (0, 0, 48, 96)
    np.testing.assert_allclose(
        transform.source_to_inference @ [0, 0, 1], [-1 / 6, -1 / 6, 1]
    )
    stretched = load_image_sequence(
        [normal, upright], long_side=64, resize_policy="stretch"
    )
    assert stretched.images.shape == (2, 3, 32, 64)
    assert stretched.transforms[1].crop_box_xyxy == (0, 0, 48, 96)

    raw_seq = load_image_sequence([upright], long_side=64, apply_exif=False)
    assert raw_seq.images.shape == (1, 3, 32, 64)
    assert not raw_seq.transforms[0].exif_applied
    assert raw_seq.transforms[0].source_hw == (48, 96)
    assert raw_seq.transforms[0].raw_source_hw == (48, 96)

    with pytest.raises(ValueError, match="multiple"):
        inference_size_hw(32, 48, long_side=31)
    with pytest.raises(ValueError, match="resize_policy"):
        load_image_sequence(
            [normal],
            resize_policy="invalid",  # type: ignore[arg-type]
        )

    # Majority orientation wins under resize_policy="crop" even if frame 0 is
    # in the minority orientation; explicit size_hw overrides both.
    maj = load_image_sequence([upright, normal, normal], long_side=64)
    assert maj.images.shape == (3, 3, 32, 64)
    forced = load_image_sequence([normal, upright], size_hw=(64, 32))
    assert forced.images.shape == (2, 3, 64, 32)
    with pytest.raises(ValueError, match="multiples of patch_size"):
        load_image_sequence([normal], size_hw=(30, 64))


def test_aspect_crop_and_principal_point_centering(tmp_path: Path) -> None:
    # 3:2 photo at long_side=512 rounds to (336, 512): default "crop" keeps
    # square pixels (fx == fy), unlike anisotropic resizing.
    photo = tmp_path / "photo.png"
    arr = np.zeros((400, 600, 3), dtype=np.uint8)
    cx, cy = 330.0, 185.0
    arr[int(cy) - 2 : int(cy) + 3, int(cx) - 2 : int(cx) + 3] = 255
    Image.fromarray(arr).save(photo)

    seq_center = load_image_sequence([photo], long_side=512)
    assert seq_center.images.shape == (1, 3, 336, 512)
    tr_center = seq_center.transforms[0]
    m_center = tr_center.source_to_inference
    np.testing.assert_allclose(m_center[0, 0], m_center[1, 1], rtol=2e-3)

    seq_pp = load_image_sequence(
        [photo], long_side=512, principal_points=[(cx, cy)]
    )
    tr_pp = seq_pp.transforms[0]
    out_h, out_w = tr_pp.inference_hw
    mapped_pp = tr_pp.source_to_inference @ np.array([cx, cy, 1.0])
    np.testing.assert_allclose(
        mapped_pp[:2], [(out_w - 1) / 2.0, (out_h - 1) / 2.0], atol=0.5
    )
    # The bright marker placed at (cx, cy) lands at the center of the output.
    center_val = seq_pp.images[0, :, out_h // 2, out_w // 2].mean().item()
    assert center_val > 0.5
    k_inf = np.array(
        [
            [280.0, 0.0, (out_w - 1) / 2.0],
            [0.0, 280.0, (out_h - 1) / 2.0],
            [0.0, 0.0, 1.0],
        ]
    )
    k_src = tr_pp.intrinsics_to_source(k_inf)
    np.testing.assert_allclose(k_src[0, 0], k_src[1, 1], rtol=2e-3)
    np.testing.assert_allclose(k_src[:2, 2], [cx, cy], atol=0.5)

    with pytest.raises(ValueError, match="length"):
        load_image_sequence([photo], principal_points=[])
    with pytest.raises(ValueError, match="bounds"):
        load_image_sequence([photo], principal_points=[(700.0, 200.0)])
    # Normalized [0, 1] or edge-adjacent principal points must not silently
    # produce degenerate tiny crops.
    with pytest.raises(ValueError, match="too close to the edge"):
        load_image_sequence([photo], principal_points=[(0.5, 0.5)])
    with pytest.raises(ValueError, match="too close to the edge"):
        load_image_sequence([photo], principal_points=[(1.0, 200.0)])


def test_exif_unorient_3d_projection_roundtrip(tmp_path: Path) -> None:
    h_raw, w_raw = 48, 80
    u_raw, v_raw = 18.0, 11.0
    k_raw = np.array(
        [
            [60.0, 0.0, (w_raw - 1) / 2.0],
            [0.0, 60.0, (h_raw - 1) / 2.0],
            [0.0, 0.0, 1.0],
        ]
    )
    # Arbitrary c2w pose and a 3D point projecting to (u_raw, v_raw).
    angle = 0.35
    r_c2w_raw = np.array(
        [
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ]
    )
    t_c2w_raw = np.array([1.2, -0.4, 0.7])
    c2w_raw = np.eye(4)
    c2w_raw[:3, :3] = r_c2w_raw
    c2w_raw[:3, 3] = t_c2w_raw
    p_cam_raw = np.linalg.inv(k_raw) @ np.array([u_raw, v_raw, 1.0]) * 3.0
    p_world = r_c2w_raw @ p_cam_raw + t_c2w_raw

    # Raw image with a bright marker at (u_raw, v_raw).
    raw_arr = np.zeros((h_raw, w_raw, 3), dtype=np.uint8)
    raw_arr[int(v_raw), int(u_raw)] = 255
    raw_img = Image.fromarray(raw_arr)

    rot_or_from_raw = {
        1: np.eye(3),
        3: np.diag([-1.0, -1.0, 1.0]),
        6: np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        8: np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    }

    for orient, rot in rot_or_from_raw.items():
        path = tmp_path / f"orient_{orient}.tif"
        exif = raw_img.getexif()
        exif[274] = orient
        raw_img.save(path, exif=exif)

        seq = load_image_sequence([path], long_side=80, resize_policy="crop")
        tr = seq.transforms[0]
        assert tr.exif_orientation == orient
        assert tr.raw_source_hw == (h_raw, w_raw)

        # Ground-truth pose & intrinsics in the EXIF-oriented frame.
        c2w_or = np.eye(4)
        c2w_or[:3, :3] = r_c2w_raw @ rot.T
        c2w_or[:3, 3] = t_c2w_raw
        h_or, w_or = tr.source_hw
        k_or = np.array(
            [
                [60.0, 0.0, (w_or - 1) / 2.0],
                [0.0, 60.0, (h_or - 1) / 2.0],
                [0.0, 0.0, 1.0],
            ]
        )
        k_inf = tr.source_to_inference @ k_or

        # Project P_world into inference pixels and verify it hits the dot.
        p_cam_or = c2w_or[:3, :3].T @ (p_world - c2w_or[:3, 3])
        uv_inf = k_inf @ (p_cam_or / p_cam_or[2])
        img_np = seq.images[0].numpy().mean(axis=0)
        peak_v, peak_u = np.unravel_index(np.argmax(img_np), img_np.shape)
        np.testing.assert_allclose(uv_inf[:2], [peak_u, peak_v], atol=1.0)

        # Un-orient pose and intrinsics back to the raw file frame exactly.
        np.testing.assert_allclose(
            tr.pose_to_unoriented(c2w_or), c2w_raw, atol=1e-12
        )
        np.testing.assert_allclose(
            tr.intrinsics_to_source(k_inf, unorient=True), k_raw, atol=1e-10
        )

    # Mirrored EXIF orientations (det = -1) fail loudly as non-SO(3) transforms.
    for mirrored in (2, 4, 5, 7):
        path = tmp_path / f"mirror_{mirrored}.tif"
        exif = raw_img.getexif()
        exif[274] = mirrored
        raw_img.save(path, exif=exif)
        tr = load_image_sequence([path], long_side=80).transforms[0]
        with pytest.raises(ValueError, match="proper 3D camera rotation"):
            tr.pose_to_unoriented(np.eye(4))
        with pytest.raises(ValueError, match="proper 3D camera rotation"):
            tr.intrinsics_to_source(np.eye(3), unorient=True)


def test_checkpoint_ignores_legacy_confidence_weights(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from tests.conftest import TINY_MODEL_CONFIG

    checkpoint = tmp_path / "tiny.safetensors"
    model = make_tiny_model()
    state = {
        key: value.contiguous() for key, value in model.state_dict().items()
    }
    state["dense_head.proj_conf.weight"] = torch.zeros(1, 1, 1, 1)
    state["dense_head.proj_conf.bias"] = torch.zeros(1)
    save_file(state, str(checkpoint))
    loaded = LoopMapper.from_checkpoint(
        checkpoint, device="cpu", model_config=TINY_MODEL_CONFIG
    )
    assert torch.equal(loaded.model.camera_token, model.camera_token)
    with pytest.raises(ValueError, match="invalid LoopMap model_config"):
        LoopMapper.from_checkpoint(
            checkpoint,
            device="cpu",
            model_config={**TINY_MODEL_CONFIG, "nope": 1},
        )


def test_decode_contract_is_explicit_fp32() -> None:
    pose = torch.tensor([[[0, 0, 0, 0, 0, 0, 1, 1, 1]]], dtype=torch.float32)
    depth = torch.ones(1, 1, 2, 2, dtype=torch.float32)
    for invalid in (0, float("inf"), float("nan")):
        bad = depth.clone()
        bad[..., 0, 0] = invalid
        with pytest.raises(ValueError, match="Predicted depth"):
            decode_cameras_and_points(pose, bad)
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        assert all(
            t.dtype == torch.float32
            for t in decode_cameras_and_points(pose, depth)
        )
    finally:
        torch.set_default_dtype(original)
