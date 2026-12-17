# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Write LoopMap predictions as a COLMAP binary reconstruction."""

from __future__ import annotations

import io
import operator
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

_IMAGE_POINT = np.dtype([("xy", "<f8", (2,)), ("id", "<u8")])
# Each 3D point is unprojected from one pixel; store its one known observation.
_TRACKED_POINT = np.dtype(
    [
        ("id", "<u8"),
        ("xyz", "<f8", (3,)),
        ("rgb", "u1", (3,)),
        ("error", "<f8"),
        ("track_length", "<u8"),
        ("image_id", "<i4"),
        ("point2d_idx", "<i4"),
    ]
)


def _fair_budgets(counts: np.ndarray, budget: int) -> np.ndarray:
    """Split the budget as evenly as availability allows, in view order."""
    if counts.sum() <= budget:
        return counts
    low, high = 0, int(counts.max())
    while high - low > 1:
        middle = (low + high) // 2
        if np.minimum(counts, middle).sum() <= budget:
            low = middle
        else:
            high = middle
    quotas = np.minimum(counts, low)
    remainder = budget - int(quotas.sum())
    quotas[np.flatnonzero(counts > low)[:remainder]] += 1
    return quotas


def _sample_pixels(
    points,
    images,
    rotation,
    translation,
    intrinsics,
    keep_mask,
    filter_black,
    filter_white,
    max_points,
):
    """Pack one bit per pixel; quota redistribution need not retain XYZ/RGB."""
    views = len(images)
    if not max_points:
        return [None] * views, np.zeros(views, dtype=np.intp)
    masks = []
    counts = np.empty(views, dtype=np.intp)
    for index in range(views):
        xyz = points[index].reshape(-1, 3)
        rgb = images[index].reshape(3, -1)
        fx, fy = intrinsics[index, (0, 1), (0, 1)]
        cx, cy = intrinsics[index, :2, 2]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            xyz_cam = xyz.astype(np.float64, copy=False) @ rotation[index].T
            xyz_cam = xyz_cam + translation[index]
            depth = xyz_cam[:, 2]
            projected = (xyz_cam[:, :2] / xyz_cam[:, 2:]) * [fx, fy] + [
                cx + 0.5,
                cy + 0.5,
            ]
        keep = (
            np.isfinite(xyz).all(axis=1)
            & np.isfinite(depth)
            & (depth > 0)
            & np.isfinite(projected).all(axis=1)
            & np.isfinite(np.hypot(projected[:, 0], projected[:, 1]))
        )
        keep &= np.isfinite(rgb).all(axis=0)
        if keep_mask is not None:
            keep &= keep_mask[index].reshape(-1)
        if filter_black or filter_white:
            brightness = np.clip(rgb, 0, 1).sum(axis=0)
            if filter_black:
                keep &= brightness > 3 * 16 / 255
            if filter_white:
                keep &= brightness < 3 * 240 / 255
        masks.append(np.packbits(keep))
        counts[index] = np.count_nonzero(keep)
    return masks, _fair_budgets(counts, max_points)


def _validate_inputs(
    camera_to_world, intrinsics, points, images, keep_mask, max_points
):
    """Check shapes, finiteness, intrinsics and ``max_points``; return it."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("images must be (V, 3, H, W)")
    views, _, height, width = images.shape
    if min(views, height, width) < 1:
        raise ValueError("expected at least one nonempty image")
    if points.shape != (views, height, width, 3):
        raise ValueError("points must match the images")
    if keep_mask is not None and (
        keep_mask.shape != (views, height, width) or keep_mask.dtype != np.bool_
    ):
        raise ValueError("keep_mask must be boolean and match the images")
    if camera_to_world.shape != (views, 4, 4) or intrinsics.shape != (
        views,
        3,
        3,
    ):
        raise ValueError("expected one pose and intrinsic matrix per image")
    if (
        not np.isfinite(camera_to_world).all()
        or not np.isfinite(intrinsics).all()
    ):
        raise ValueError("poses and intrinsics must be finite")
    if (intrinsics[:, (0, 1), (0, 1)] <= 0).any():
        raise ValueError("focal lengths must be positive")
    if not (
        np.allclose(intrinsics[:, 2], [0, 0, 1], rtol=0, atol=1e-6)
        and np.allclose(intrinsics[:, (0, 1), (1, 0)], 0, rtol=0, atol=1e-6)
    ):
        raise ValueError("intrinsics must be zero-skew pinhole matrices")
    max_points = operator.index(max_points)
    if max_points < 0:
        raise ValueError("max_points must be nonnegative")
    return max_points


def write_colmap_zip(
    path: str | Path,
    *,
    camera_to_world: np.ndarray,
    intrinsics: np.ndarray,
    points: np.ndarray,
    images: np.ndarray,
    max_points: int = 100_000,
    keep_mask: np.ndarray | None = None,
    filter_black: bool = False,
    filter_white: bool = False,
) -> None:
    """Write a ZIP with ``sparse/0/*.bin`` and the corresponding PNG images.

    ``images`` is normalized RGB (V, 3, H, W), ``points`` is (V, H, W, 3),
    ``camera_to_world`` is (V, 4, 4), and ``intrinsics`` is (V, 3, 3). The
    optional boolean ``keep_mask`` selects pixels in (V, H, W). Poses must
    be rigid SE(3) transforms and intrinsics standard zero-skew pinhole K.
    World poses and scale are preserved at inference resolution. At most
    ``max_points`` eligible pixels are sampled, balanced across views as far as
    their available pixels allow. Nonfinite colors are black in the PNG and
    are not used for points. Each sample has one source observation, not a
    matched multi-view track; the export is not a bundle-adjustment input.
    """
    max_points = _validate_inputs(
        camera_to_world, intrinsics, points, images, keep_mask, max_points
    )
    views, _, height, width = images.shape

    # COLMAP writes a world-to-camera quaternion in (w, x, y, z) order.
    rotation = camera_to_world[:, :3, :3].transpose(0, 2, 1).astype(np.float64)
    if not (
        np.allclose(camera_to_world[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-6)
        and np.allclose(
            rotation @ rotation.transpose(0, 2, 1), np.eye(3), rtol=0, atol=1e-3
        )
        and np.allclose(np.linalg.det(rotation), 1, rtol=0, atol=1e-3)
    ):
        raise ValueError("camera_to_world must contain rigid SE(3) transforms")
    orientation = Rotation.from_matrix(rotation)
    quaternions = orientation.as_quat()[:, [3, 0, 1, 2]]
    # Use the exact rotation serialized in the quaternion for both translation
    # and projections, even if roundoff nudged the input off SO(3).
    rotation = orientation.as_matrix()
    translation = -np.einsum("vij,vj->vi", rotation, camera_to_world[:, :3, 3])
    masks, quotas = _sample_pixels(
        points,
        images,
        rotation,
        translation,
        intrinsics,
        keep_mask,
        filter_black,
        filter_white,
        max_points,
    )
    rng = np.random.default_rng(0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        tmp = Path(tmp)
        archive = tmp / "export.zip"
        with (
            ZipFile(archive, "w", compression=ZIP_DEFLATED) as out,
            (tmp / "cameras.bin").open("wb") as cameras,
            (tmp / "images.bin").open("wb") as image_records,
            (tmp / "rigs.bin").open("wb") as rigs,
            (tmp / "frames.bin").open("wb") as frames,
            (tmp / "points3D.bin").open("wb") as point_records,
        ):
            cameras.write(struct.pack("<Q", views))
            image_records.write(struct.pack("<Q", views))
            rigs.write(struct.pack("<Q", views))
            frames.write(struct.pack("<Q", views))
            point_records.write(struct.pack("<Q", 0))
            count = 0
            for index in range(views):
                image_id = index + 1
                name = f"frame_{image_id:06d}.png"
                fx, fy = intrinsics[index, (0, 1), (0, 1)]
                cx, cy = intrinsics[index, :2, 2]
                # LoopMap samples integer pixel centers; COLMAP centers its
                # first pixel at (0.5, 0.5). Shift both K and observations.
                cameras.write(
                    struct.pack(
                        "<iiQQ4d",
                        image_id,
                        1,
                        width,
                        height,
                        fx,
                        fy,
                        cx + 0.5,
                        cy + 0.5,
                    )
                )
                image_records.write(
                    struct.pack(
                        "<i7di",
                        image_id,
                        *quaternions[index],
                        *translation[index],
                        image_id,
                    )
                )
                # Each view has its own PINHOLE camera. Represent it as a
                # one-sensor rig with the camera as the reference sensor.
                rigs.write(struct.pack("<IIiI", image_id, 1, 0, image_id))
                frames.write(
                    struct.pack(
                        "<II7dIiIQ",
                        image_id,
                        image_id,
                        *quaternions[index],
                        *translation[index],
                        1,
                        0,
                        image_id,
                        image_id,
                    )
                )
                image_records.write(name.encode("ascii") + b"\0")
                rgb = images[index].transpose(1, 2, 0)
                rgb = np.where(
                    np.isfinite(rgb).all(axis=2, keepdims=True), rgb, 0
                )
                rgb8 = (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
                with io.BytesIO() as png:
                    Image.fromarray(rgb8).save(png, format="PNG")
                    out.writestr(f"images/{name}", png.getvalue(), ZIP_STORED)

                xyz = points[index].reshape(-1, 3)
                budget = quotas[index]
                if not budget:
                    image_records.write(struct.pack("<Q", 0))
                    continue
                selected = np.flatnonzero(
                    np.unpackbits(masks[index], count=height * width)
                )
                if selected.size > budget:
                    selected = np.sort(
                        rng.choice(selected, budget, replace=False)
                    )
                n = selected.size
                image_records.write(struct.pack("<Q", n))
                pixels = np.empty(n, dtype=_IMAGE_POINT)
                y, x = np.divmod(selected, width)
                pixels["xy"] = np.stack([x + 0.5, y + 0.5], axis=1)
                pixels["id"] = np.arange(count + 1, count + n + 1)
                image_records.write(pixels.tobytes())

                records = np.empty(n, dtype=_TRACKED_POINT)
                records["id"] = pixels["id"]
                records["xyz"] = xyz[selected]
                records["rgb"] = rgb8.reshape(-1, 3)[selected]
                xyz_cam = (
                    records["xyz"] @ rotation[index].T + translation[index]
                )
                with np.errstate(over="ignore", invalid="ignore"):
                    projected = xyz_cam[:, :2] / xyz_cam[:, 2:]
                    projected = projected * [fx, fy] + [cx + 0.5, cy + 0.5]
                    error = np.linalg.norm(projected - pixels["xy"], axis=1)
                if not np.isfinite(error).all():
                    raise ValueError(
                        "nonfinite COLMAP reprojection error "
                        "from extreme points"
                    )
                records["error"] = error
                records["track_length"] = 1
                records["image_id"] = image_id
                records["point2d_idx"] = np.arange(n)
                point_records.write(records.tobytes())
                count += n
            point_records.seek(0)
            point_records.write(struct.pack("<Q", count))
            for handle in (cameras, image_records, rigs, frames, point_records):
                handle.flush()
                binary = Path(handle.name)
                out.write(binary, f"sparse/0/{binary.name}")
        archive.replace(path)
