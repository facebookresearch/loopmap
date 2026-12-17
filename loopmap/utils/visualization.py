# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Build a 3D scene (GLB) of a LoopMap reconstruction: colored point cloud and
camera frustums."""

from __future__ import annotations

from collections.abc import Sequence
from operator import index

import numpy as np

# OpenCV camera axes (+Y down, +Z forward) to the glTF viewer convention (+Y up,
# -Z forward).
_OPENCV_TO_GLTF = np.diag([1.0, -1.0, -1.0])
FRUSTUM_RGBA = (214, 40, 57, 255)  # LoopMap red (#d62839).


def _validated_selection(
    points: np.ndarray,
    images: np.ndarray,
    keep_mask: np.ndarray | None,
    frames: Sequence[int] | None,
    max_points: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, int, np.ndarray]:
    """``select_points`` inputs as arrays, after checking their shapes, plus
    the selected frame indices."""
    points, images = np.asarray(points), np.asarray(images)
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError("points must have shape (V, H, W, 3)")
    views, height, width, _ = points.shape
    if images.shape != (views, 3, height, width):
        raise ValueError("images must have shape (V, 3, H, W) matching points")
    if keep_mask is not None:
        keep_mask = np.asarray(keep_mask)
        if keep_mask.shape != points.shape[:-1] or keep_mask.dtype != np.bool_:
            raise ValueError(
                "keep_mask must be boolean and match the (V, H, W) grid"
            )
    max_points = index(max_points)
    if max_points < 0:
        raise ValueError("max_points must be nonnegative")
    selected = (
        np.arange(views)
        if frames is None
        else np.array([index(frame) for frame in frames], dtype=np.int64)
    )
    if np.any((selected < 0) | (selected >= views)):
        raise ValueError("frame indices must be within the point grid")
    return points, images, keep_mask, max_points, selected


def select_points(
    points: np.ndarray,
    images: np.ndarray,
    *,
    keep_mask: np.ndarray | None = None,
    frames: Sequence[int] | None = None,
    filter_black_background: bool = False,
    filter_white_background: bool = False,
    max_points: int = 2_000_000,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Points ``(N, 3)`` and uint8 colors ``(N, 3)`` kept for display.

    Args:
        points: ``(V, H, W, 3)`` world points.
        images: ``(V, 3, H, W)`` RGB in [0, 1].
        keep_mask: ``(V, H, W)`` bool, False drops the pixel (e.g.
        ``SkySegmenter.non_sky_masks``).
        frames: Frame indices to show (None: all). filter_black_background /
        filter_white_background: Drop near-black / near-white pixels.
        max_points: Randomly subsample to at most this many points (browser
        memory).
    """
    points, images, keep_mask, max_points, selected = _validated_selection(
        points, images, keep_mask, frames, max_points
    )
    _, height, width, _ = points.shape
    rgb_grid = images.transpose(0, 2, 3, 1)
    # Keep only a per-pixel mask and gather dense values for a bounded chunk at
    # a time. After sampling ranks, gather coordinates/colors only for results.
    chunks = []
    for view in selected:
        for start in range(0, height * width, 65_536):
            rows, cols = np.divmod(
                np.arange(start, min(start + 65_536, height * width)), width
            )
            with np.errstate(over="ignore", invalid="ignore"):
                chunk_points = points[view, rows, cols].astype(
                    np.float32, copy=False
                )
            keep = np.isfinite(chunk_points).all(axis=1)
            keep &= np.isfinite(rgb_grid[view, rows, cols]).all(axis=1)
            if keep_mask is not None:
                keep &= keep_mask[view, rows, cols]
            chunks.append((view, start, keep))

    def values(grid, view, start, keep):
        rows, cols = np.divmod(start + np.flatnonzero(keep), width)
        return grid[view, rows, cols]

    if filter_black_background or filter_white_background:
        for view, start, keep in chunks:
            rows, cols = np.divmod(np.arange(start, start + len(keep)), width)
            brightness = rgb_grid[view, rows, cols].sum(axis=1)
            if filter_black_background:
                keep &= brightness > 3 * 16 / 255
            if filter_white_background:
                keep &= brightness < 3 * 240 / 255

    ends = np.cumsum([np.count_nonzero(keep) for _, _, keep in chunks])
    total = int(ends[-1]) if len(ends) else 0
    if total <= max_points:
        xyz = np.empty((total, 3), dtype=np.float32)
        colors = np.empty((total, 3), dtype=np.uint8)
        first = 0
        for (view, start, keep), end in zip(chunks, ends, strict=True):
            xyz[first:end] = values(points, view, start, keep)
            rgb = values(rgb_grid, view, start, keep)
            colors[first:end] = (
                (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
            )
            first = end
        return xyz, colors

    chosen = np.random.default_rng(seed).choice(
        total, max_points, replace=False
    )
    chunk_ids = np.searchsorted(ends, chosen, side="right")
    order = np.argsort(chunk_ids, kind="stable")
    xyz = np.empty((max_points, 3), dtype=np.float32)
    colors = np.empty((max_points, 3), dtype=np.uint8)
    splits = np.flatnonzero(np.diff(chunk_ids[order])) + 1
    for output in np.split(order, splits):
        if not len(output):
            continue
        chunk = chunk_ids[output[0]]
        view, start, keep = chunks[chunk]
        base = ends[chunk - 1] if chunk else 0
        rows, cols = np.divmod(
            start + np.flatnonzero(keep)[chosen[output] - base], width
        )
        xyz[output] = points[view, rows, cols]
        rgb = rgb_grid[view, rows, cols]
        colors[output] = (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
    return xyz, colors


# Frustum edges over its vertices (apex 0, image corners 1-4): apex to every
# corner, then the image rectangle.
FRUSTUM_EDGES = np.array(
    [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [2, 3], [3, 4], [4, 1]]
)


def frustum_vertices_camera(
    intrinsics: np.ndarray, size_hw: tuple[int, int], scale: float
) -> np.ndarray:
    """Camera-frame vertices ``(5, 3)`` of one frustum (OpenCV axes): the apex,
    then the image corners at depth ``scale``."""
    intrinsics = np.asarray(intrinsics)
    if (
        intrinsics.shape != (3, 3)
        or not np.isfinite(intrinsics).all()
        or np.any(intrinsics[2] != [0, 0, 1])
        or intrinsics[1, 0] != 0
        or intrinsics[0, 0] <= 0
        or intrinsics[1, 1] <= 0
    ):
        raise ValueError(
            "expected finite pinhole intrinsics and positive focal lengths"
        )
    height, width = size_hw
    if height <= 0 or width <= 0 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("image size and frustum scale must be positive")
    fx, fy, cx, cy = (
        intrinsics[0, 0],
        intrinsics[1, 1],
        intrinsics[0, 2],
        intrinsics[1, 2],
    )
    corners = np.array(
        [
            [-0.5, -0.5],
            [width - 0.5, -0.5],
            [width - 0.5, height - 0.5],
            [-0.5, height - 0.5],
        ]
    )
    y = (corners[:, 1] - cy) / fy
    x = (corners[:, 0] - cx - intrinsics[0, 1] * y) / fx
    return np.concatenate(
        [
            np.zeros((1, 3)),
            np.stack([x * scale, y * scale, np.full(4, scale)], axis=1),
        ]
    )


def frustum_vertices(
    camera_to_world: np.ndarray,
    intrinsics: np.ndarray,
    size_hw: tuple[int, int],
    scale: float,
) -> np.ndarray:
    """World vertices ``(5, 3)`` of one camera frustum: the apex, then the image
    corners at depth ``scale``."""
    return (
        frustum_vertices_camera(intrinsics, size_hw, scale)
        @ camera_to_world[:3, :3].T
        + camera_to_world[:3, 3]
    )


def wireframe_mesh(vertices: np.ndarray, edges: np.ndarray, radius: float):
    """Thin tubes (hexagonal prisms of ``radius``) along ``edges``: a wireframe
    that every glTF viewer renders."""
    import trimesh

    tubes = [
        trimesh.creation.cylinder(
            radius=radius, segment=vertices[list(edge)], sections=6
        )
        for edge in edges
        if np.linalg.norm(vertices[edge[0]] - vertices[edge[1]]) > 0
    ]
    return trimesh.util.concatenate(tubes)


def _validated_cameras(
    camera_to_world: np.ndarray | None,
    intrinsics: np.ndarray | None,
    size_hw: tuple[int, int] | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """``reconstruction_scene`` camera inputs as arrays (unchanged when none is
    given), after checking that they come together with matching shapes."""
    provided = [
        item is not None for item in (camera_to_world, intrinsics, size_hw)
    ]
    if any(provided) and not all(provided):
        raise ValueError(
            "camera_to_world, intrinsics, and size_hw are required together"
        )
    if all(provided):
        camera_to_world, intrinsics = (
            np.asarray(camera_to_world),
            np.asarray(intrinsics),
        )
        if (
            camera_to_world.ndim != 3
            or camera_to_world.shape[1:] != (4, 4)
            or intrinsics.shape != (len(camera_to_world), 3, 3)
        ):
            raise ValueError(
                "expected one (3, 3) intrinsics matrix per (4, 4) pose"
            )
        if not np.isfinite(camera_to_world).all():
            raise ValueError("camera poses must be finite")
    return camera_to_world, intrinsics


def reconstruction_scene(
    points: np.ndarray,
    colors: np.ndarray,
    camera_to_world: np.ndarray | None = None,
    intrinsics: np.ndarray | None = None,
    size_hw: tuple[int, int] | None = None,
    *,
    camera_scale: float | None = None,
    center: np.ndarray | None = None,
):
    """A ``trimesh.Scene`` of the point cloud and (optionally) one colored
    wireframe frustum per camera, in glTF axes.

    The scene is centered on ``center`` (default: the points' median; pass one
    shared center, and ``camera_scale``, to scenes of several passes so they
    line up); frustums default to 10% of the scene extent, their edges to 1.5%
    of a frustum's depth. Each camera is its
    own node (``camera_<i>``) whose transform is the camera's pose (glTF axes:
    +Y up, looking along -Z) and whose mesh is in camera coordinates, so a
    viewer can scale a frustum about its apex or look through the camera by
    reading the node transform.
    """
    import trimesh

    points, colors = np.asarray(points), np.asarray(colors)
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError("points and colors must have matching (N, 3) shapes")
    if not np.isfinite(points).all() or not np.isfinite(colors).all():
        raise ValueError("scene points and colors must be finite")
    camera_to_world, intrinsics = _validated_cameras(
        camera_to_world, intrinsics, size_hw
    )
    if center is None:
        center = np.median(points, axis=0) if len(points) else np.zeros(3)
    center = np.asarray(center)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("center must have three finite coordinates")
    scene = trimesh.Scene()
    if len(points):
        scene.add_geometry(
            trimesh.PointCloud(
                (points - center) @ _OPENCV_TO_GLTF.T, colors=colors
            ),
            geom_name="points",
        )
    if (
        camera_to_world is not None
        and intrinsics is not None
        and size_hw is not None
    ):
        extent = (
            float(np.percentile(np.linalg.norm(points - center, axis=1), 90))
            if len(points)
            else 1.0
        )
        scale = (
            camera_scale
            if camera_scale is not None
            else 0.05 * max(extent, 1e-6) * 2
        )
        for index, (pose, camera) in enumerate(
            zip(camera_to_world, intrinsics, strict=True)
        ):
            # With C = C^-1 the axis flip and c the scene center:
            # p_gltf = C (R p_cv + t - c) = (C R C)(C p_cv) + C (t - c).
            node_transform = np.eye(4)
            node_transform[:3, :3] = (
                _OPENCV_TO_GLTF @ pose[:3, :3] @ _OPENCV_TO_GLTF
            )
            node_transform[:3, 3] = _OPENCV_TO_GLTF @ (pose[:3, 3] - center)
            local_vertices = (
                frustum_vertices_camera(camera, size_hw, scale)
                @ _OPENCV_TO_GLTF.T
            )
            mesh = wireframe_mesh(
                local_vertices, FRUSTUM_EDGES, radius=0.015 * scale
            )
            mesh.visual.face_colors = np.tile(
                np.asarray(FRUSTUM_RGBA, dtype=np.uint8), (len(mesh.faces), 1)
            )
            scene.add_geometry(
                mesh,
                geom_name=f"camera_{index:03d}",
                node_name=f"camera_{index:03d}",
                transform=node_transform,
            )
    return scene
