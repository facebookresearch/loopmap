# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""High-level LoopMap inference: images in, cameras, depth and world points out.

Example::

    from loopmap import LoopMapper, load_images

    model = LoopMapper.from_checkpoint("loopmap.safetensors")
    images = load_images(sorted(Path("frames").glob("*.jpg")))
    # Adaptive stopping (latent-token RMSE rule): the primary result is K_stop.
    result = model.loop(images).primary
    # Also decode passes 1, 4 and 8 of the same loop:
    looped = model.loop(images, max_steps=32, decode_steps=[1, 4, 8])
    # A fixed budget of 8 passes:
    fixed = model.loop(images, max_steps=8, adaptive_stopping=False)
    result = fixed.primary

Conventions: images are ``(V, 3, H, W)`` RGB in [0, 1]; poses are
camera-to-world in OpenCV axes (+X right, +Y down, +Z forward), relative to the
first view and up to an unknown global scale; depth is z-depth in the same
scale.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import Tensor

from loopmap.models import LoopMap
from loopmap.models._device import is_accelerator_device
from loopmap.models.accelerated import (
    AcceleratedInference,
    AccelerateOptions,
    resolve_accelerated,
)
from loopmap.models.accelerated.schedule import (
    AcceleratedSession,
    default_memory_for_accelerated,
)
from loopmap.models.adaptive_stopping import (
    AdaptiveStopping,
    AdaptiveStoppingConfig,
    positive_int,
    validated_decode_steps,
)
from loopmap.models.loopmap import (
    DEFAULT_CHECKPOINT_FILENAME,
    DEFAULT_HUB_REPO_ID,
    LatentReplayInputs,
    LoopMapOutput,
)
from loopmap.models.memory_efficient_inference import (
    MemoryEfficientInference,
    MemoryOptions,
    RetainedOutputs,
    resolve_memory_efficient,
)
from loopmap.models.sequence_parallel_inference import (
    SequenceParallelInference,
)
from loopmap.models.weight_quantization import (
    ensure_w8a16_trunk_weights,
    has_w8a16_weights,
)
from loopmap.utils.camera import pixel_rays

StoppingOptions = AdaptiveStoppingConfig | Mapping[str, Any] | Literal[False]
ResizePolicy = Literal["crop", "strict", "stretch"]

# Proper 3D camera rotations R_oriented_from_raw for non-mirrored EXIF tags.
# Orientations 2, 4, 5, 7 include a reflection (det = -1) and are rejected by
# proper SO(3) un-orientation helpers.
_EXIF_ORIENTED_FROM_RAW_ROT: dict[int, np.ndarray] = {
    1: np.eye(3, dtype=np.float64),
    3: np.diag([-1.0, -1.0, 1.0]),
    6: np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    8: np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
}


def _exif_rotation_or_error(orientation: int) -> np.ndarray:
    rotation = _EXIF_ORIENTED_FROM_RAW_ROT.get(int(orientation))
    if rotation is None:
        raise ValueError(
            f"EXIF orientation {orientation} cannot be inverted as a proper "
            "3D camera rotation (only orientations 1, 3, 6, and 8 are "
            "rotation-only)."
        )
    return rotation


def _crop_box(
    width: int,
    height: int,
    target_hw: tuple[int, int],
    *,
    resize_policy: ResizePolicy,
    principal_point: tuple[float, float] | None,
) -> tuple[int, int, int, int]:
    """Compute integer crop box ``(x0, y0, x1, y1)`` centered on
    ``principal_point`` (or image center) and matching ``target_hw``'s aspect
    ratio unless ``resize_policy == "stretch"``."""
    if principal_point is None:
        cx, cy = (width - 1.0) / 2.0, (height - 1.0) / 2.0
    else:
        if len(principal_point) != 2:
            raise ValueError("principal_point must be a (cx, cy) pair.")
        cx, cy = float(principal_point[0]), float(principal_point[1])
        if (
            not (math.isfinite(cx) and math.isfinite(cy))
            or not (0.0 <= cx <= width - 1.0)
            or not (0.0 <= cy <= height - 1.0)
        ):
            raise ValueError(
                f"principal_point ({cx}, {cy}) must lie inside image bounds "
                f"[0, {width - 1}] x [0, {height - 1}]."
            )
    avail_w = 2.0 * min(cx + 0.5, width - 0.5 - cx)
    avail_h = 2.0 * min(cy + 0.5, height - 0.5 - cy)
    if principal_point is not None and (
        avail_w < 0.5 * width or avail_h < 0.5 * height
    ):
        raise ValueError(
            f"principal_point ({cx}, {cy}) is too close to the edge of "
            f"{width}x{height} for symmetric cropping (expected pixel "
            "coordinates near the image center, not normalized coordinates)."
        )
    if resize_policy == "stretch":
        crop_w = max(1, min(width, int(round(avail_w))))
        crop_h = max(1, min(height, int(round(avail_h))))
    else:
        out_h, out_w = target_hw
        target_ar = out_w / out_h
        if math.isclose(avail_w / avail_h, target_ar, rel_tol=1e-6):
            crop_w = max(1, min(width, int(round(avail_w))))
            crop_h = max(1, min(height, int(round(avail_h))))
        elif avail_w / avail_h > target_ar:
            crop_h = max(1, min(height, int(round(avail_h))))
            crop_w = max(1, min(width, int(round(crop_h * target_ar))))
        else:
            crop_w = max(1, min(width, int(round(avail_w))))
            crop_h = max(1, min(height, int(round(crop_w / target_ar))))
    x0 = max(0, min(width - crop_w, int(round(cx + 0.5 - crop_w / 2.0))))
    y0 = max(0, min(height - crop_h, int(round(cy + 0.5 - crop_h / 2.0))))
    return (x0, y0, x0 + crop_w, y0 + crop_h)


def inference_size_hw(
    height: int, width: int, *, long_side: int = 512, patch_size: int = 16
) -> tuple[int, int]:
    """Choose a patch-aligned size, preserving aspect ratio up to rounding."""
    height = positive_int(height, "height")
    width = positive_int(width, "width")
    patch_size = positive_int(patch_size, "patch_size")
    long_side = positive_int(long_side, "long_side")
    if long_side % patch_size:
        raise ValueError("long_side must be a multiple of patch_size.")
    scale = long_side / max(height, width)
    # Round half up (Python's round() rounds half to even).
    return tuple(
        max(
            patch_size, math.floor(size * scale / patch_size + 0.5) * patch_size
        )
        for size in (height, width)
    )


@dataclass(frozen=True)
class ImageTransform:
    """Mapping from the oriented source image to the inference pixel grid."""

    path: Path
    source_hw: tuple[int, int]
    inference_hw: tuple[int, int]
    exif_orientation: int
    crop_box_xyxy: tuple[int, int, int, int] | None = None
    exif_applied: bool = True

    @property
    def raw_source_hw(self) -> tuple[int, int]:
        """Encoded image ``(height, width)`` before EXIF orientation."""
        if self.exif_applied and self.exif_orientation in (5, 6, 7, 8):
            return (self.source_hw[1], self.source_hw[0])
        return self.source_hw

    @property
    def source_to_inference(self) -> np.ndarray:
        """Homogeneous pixel-center transform from oriented source to inference
        grid, including crop and resize offsets."""
        if self.crop_box_xyxy is None:
            x0, y0 = 0, 0
            crop_w, crop_h = self.source_hw[1], self.source_hw[0]
        else:
            x0, y0, x1, y1 = self.crop_box_xyxy
            crop_w, crop_h = x1 - x0, y1 - y0
        out_h, out_w = self.inference_hw
        sx = out_w / crop_w
        sy = out_h / crop_h
        return np.array(
            [
                [sx, 0.0, (sx - 1.0) / 2.0 - sx * x0],
                [0.0, sy, (sy - 1.0) / 2.0 - sy * y0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def intrinsics_to_source(
        self, intrinsics: np.ndarray, *, unorient: bool = False
    ) -> np.ndarray:
        """Map ``(3, 3)`` inference intrinsics to the oriented source pixel
        grid, or to the raw encoded file grid when ``unorient=True``."""
        k_inf = np.asarray(intrinsics, dtype=np.float64)
        if k_inf.shape != (3, 3):
            raise ValueError(f"Expected (3, 3) intrinsics, got {k_inf.shape}.")
        k_src = np.linalg.inv(self.source_to_inference) @ k_inf
        if not unorient or not self.exif_applied or self.exif_orientation == 1:
            return k_src
        _exif_rotation_or_error(self.exif_orientation)
        h_or, w_or = self.source_hw
        fx, fy = k_src[0, 0], k_src[1, 1]
        cx, cy = k_src[0, 2], k_src[1, 2]
        out = np.eye(3, dtype=np.float64)
        if self.exif_orientation == 3:
            out[0, 0], out[1, 1] = fx, fy
            out[0, 2] = (w_or - 1.0) - cx
            out[1, 2] = (h_or - 1.0) - cy
        elif self.exif_orientation == 6:
            out[0, 0], out[1, 1] = fy, fx
            out[0, 2] = cy
            out[1, 2] = (w_or - 1.0) - cx
        elif self.exif_orientation == 8:
            out[0, 0], out[1, 1] = fy, fx
            out[0, 2] = (h_or - 1.0) - cy
            out[1, 2] = cx
        return out

    def pose_to_unoriented(self, camera_to_world: np.ndarray) -> np.ndarray:
        """Map a ``(4, 4)`` OpenCV camera-to-world pose from the EXIF-oriented
        camera frame back to the raw encoded file's camera frame."""
        pose = np.asarray(camera_to_world, dtype=np.float64).copy()
        if pose.shape != (4, 4):
            raise ValueError(
                f"Expected (4, 4) camera_to_world, got {pose.shape}."
            )
        if not self.exif_applied or self.exif_orientation == 1:
            return pose
        rot_or_from_raw = _exif_rotation_or_error(self.exif_orientation)
        pose[:3, :3] = pose[:3, :3] @ rot_or_from_raw
        return pose


@dataclass(frozen=True)
class ImageSequence:
    images: Tensor
    transforms: tuple[ImageTransform, ...]


def _oriented_size_wh(path: Path, *, apply_exif: bool) -> tuple[int, int]:
    """Read oriented ``(width, height)`` from image headers without decoding."""
    from PIL import Image

    with Image.open(path) as source:
        width, height = source.size
        # Pillow's TIFF reader already swaps ``source.size`` for tags 5..8.
        if (
            apply_exif
            and source.format != "TIFF"
            and int(source.getexif().get(274, 1)) in (5, 6, 7, 8)
        ):
            return (height, width)
        return (width, height)


def _select_reference_index(
    paths: Sequence[Path], *, resize_policy: ResizePolicy, apply_exif: bool
) -> int:
    """Choose which frame defines the inference grid.

    Under ``crop``, selects the frame with median oriented aspect ratio
    (tie-broken toward frame 0), matching the dominant aspect ratio on
    mixed-orientation collections without depending on frame 0 alone. Under
    ``strict`` or ``stretch``, uses frame 0.
    """
    if resize_policy != "crop" or len(paths) <= 2:
        return 0
    ratios = []
    for index, path in enumerate(paths):
        width, height = _oriented_size_wh(path, apply_exif=apply_exif)
        ratios.append((width / height, index))
    ratios.sort()
    mid = len(ratios) // 2
    if len(ratios) % 2 == 1:
        return ratios[mid][1]
    # On an even count, prefer the side containing frame 0 (closest to frame 0).
    low_r, low_i = ratios[mid - 1]
    high_r, high_i = ratios[mid]
    first_r = next(r for r, i in ratios if i == 0)
    return low_i if abs(low_r - first_r) <= abs(high_r - first_r) else high_i


def load_image_sequence(
    paths: Sequence[str | Path],
    *,
    long_side: int = 512,
    patch_size: int = 16,
    resize_policy: ResizePolicy = "crop",
    principal_points: Sequence[tuple[float, float] | None] | None = None,
    apply_exif: bool = True,
    size_hw: tuple[int, int] | None = None,
) -> ImageSequence:
    """Load RGB images and preserve their crop/resize transforms.

    By default (``resize_policy="crop"``) images are EXIF-transposed
    (``apply_exif=True``), center-cropped to match a shared patch-aligned
    inference grid (preserving square pixels ``fx == fy`` and using the median
    oriented aspect ratio on mixed collections, tie-broken toward frame 0), and
    resized with Lanczos downscaling (bicubic when upscaling).
    Pass ``size_hw=(height, width)`` to specify the inference grid explicitly.
    Use ``resize_policy="strict"`` to reject oriented source aspect ratios
    differing by more than 1% from the first image, or ``"stretch"`` to resize
    without aspect cropping.

    When calibrated principal points ``(cx, cy)`` in oriented source pixel
    coordinates are known (for example on benchmarks with off-center sensors),
    pass ``principal_points`` to crop each image symmetrically around its
    principal point before resizing. Frame order follows ``paths``.
    """
    from PIL import Image, ImageOps

    if not paths:
        raise ValueError("no images given")
    if resize_policy not in ("crop", "strict", "stretch"):
        raise ValueError(
            "resize_policy must be 'crop', 'strict', or 'stretch'."
        )
    if principal_points is not None and len(principal_points) != len(paths):
        raise ValueError(
            f"principal_points length ({len(principal_points)}) must match "
            f"paths length ({len(paths)})."
        )
    resolved_paths = [Path(path) for path in paths]
    if size_hw is not None:
        if len(size_hw) != 2:
            raise ValueError("size_hw must be a (height, width) pair.")
        patch_size = positive_int(patch_size, "patch_size")
        out_h = positive_int(size_hw[0], "size_hw[0]")
        out_w = positive_int(size_hw[1], "size_hw[1]")
        if out_h % patch_size or out_w % patch_size:
            raise ValueError("size_hw entries must be multiples of patch_size.")
        target_hw: tuple[int, int] | None = (out_h, out_w)
    else:
        ref_idx = _select_reference_index(
            resolved_paths, resize_policy=resize_policy, apply_exif=apply_exif
        )
        ref_w, ref_h = _oriented_size_wh(
            resolved_paths[ref_idx], apply_exif=apply_exif
        )
        ref_pp = None if principal_points is None else principal_points[ref_idx]
        ref_box = _crop_box(
            ref_w,
            ref_h,
            (ref_h, ref_w),
            resize_policy="stretch",
            principal_point=ref_pp,
        )
        target_hw = inference_size_hw(
            ref_box[3] - ref_box[1],
            ref_box[2] - ref_box[0],
            long_side=long_side,
            patch_size=patch_size,
        )

    transforms = []
    frames = []
    first_ratio: float | None = None
    for index, path in enumerate(resolved_paths):
        pp = None if principal_points is None else principal_points[index]
        with Image.open(path) as source:
            exif_orientation = int(source.getexif().get(274, 1))
            oriented = ImageOps.exif_transpose(source) if apply_exif else source
            image = oriented.convert("RGB")
            src_w, src_h = image.width, image.height
            if first_ratio is None:
                first_ratio = src_w / src_h
            elif resize_policy == "strict" and not math.isclose(
                first_ratio, src_w / src_h, rel_tol=0.01
            ):
                raise ValueError(
                    f"{path} differs in aspect ratio from the first image; "
                    "use resize_policy='crop' or 'stretch'."
                )
            box = _crop_box(
                src_w,
                src_h,
                target_hw,
                resize_policy=resize_policy,
                principal_point=pp,
            )
            if box != (0, 0, src_w, src_h):
                image = image.crop(box)
            crop_w, crop_h = box[2] - box[0], box[3] - box[1]
            out_h, out_w = target_hw
            resample = (
                Image.Resampling.LANCZOS
                if (out_w < crop_w or out_h < crop_h)
                else Image.Resampling.BICUBIC
            )
            image = image.resize((out_w, out_h), resample)
            transforms.append(
                ImageTransform(
                    path,
                    (src_h, src_w),
                    target_hw,
                    exif_orientation,
                    crop_box_xyxy=box,
                    exif_applied=apply_exif,
                )
            )
            frames.append(np.asarray(image, dtype=np.float32) / 255.0)
    images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).contiguous()
    return ImageSequence(images, tuple(transforms))


def load_images(
    paths: Sequence[str | Path],
    *,
    long_side: int = 512,
    patch_size: int = 16,
    resize_policy: ResizePolicy = "crop",
    principal_points: Sequence[tuple[float, float] | None] | None = None,
    apply_exif: bool = True,
    size_hw: tuple[int, int] | None = None,
) -> Tensor:
    """Load ``(V, 3, H, W)`` float RGB in [0, 1].

    See :func:`load_image_sequence` for the sizing policy and metadata.
    """
    return load_image_sequence(
        paths,
        long_side=long_side,
        patch_size=patch_size,
        resize_policy=resize_policy,
        principal_points=principal_points,
        apply_exif=apply_exif,
        size_hw=size_hw,
    ).images


@dataclass
class Reconstruction:
    camera_to_world: Tensor  # (V, 4, 4) OpenCV axes
    intrinsics: Tensor  # (V, 3, 3) at the input resolution
    depth: Tensor  # (V, H, W) z-depth
    points: Tensor  # (V, H, W, 3) world points
    refinement_steps: int  # the endpoint's refinement pass

    def to_numpy(self) -> dict[str, Any]:
        return {
            key: (value.cpu().numpy() if isinstance(value, Tensor) else value)
            for key, value in self.__dict__.items()
        }


def decode_cameras_and_points(
    pose_encoding: Tensor, depth: Tensor, *, relative_to_first_view: bool = True
) -> tuple[Tensor, Tensor, Tensor]:
    """``(B, V, 9)`` pose encodings and ``(B, V, H, W)`` depth to
    camera-to-world, intrinsics and world points (IEEE FP32).

    The model predicts cameras in its own world frame;
    ``relative_to_first_view`` re-expresses poses and points in the first view's
    camera frame (``c2w_0^-1 @ c2w_i``), so the first pose is the identity.
    """
    from loopmap.utils.camera import closed_form_inverse_se3, encoding_to_camera

    height, width = depth.shape[-2:]
    with torch.autocast(device_type=depth.device.type, enabled=False):
        depth = depth.float()
        minimum, maximum = torch.aminmax(depth)
        if not bool(torch.isfinite(maximum) & (minimum > 0)):
            raise ValueError(
                "Predicted depth has nonfinite or nonpositive values."
            )
        extrinsics, intrinsics = encoding_to_camera(
            pose_encoding.float(), (height, width)
        )
        batch, views = extrinsics.shape[:2]
        camera_to_world = torch.eye(
            4, device=depth.device, dtype=torch.float32
        ).repeat(batch, views, 1, 1)
        camera_to_world[..., :3, :] = closed_form_inverse_se3(
            extrinsics.reshape(-1, 3, 4)
        ).reshape(batch, views, 4, 4)[..., :3, :]
        if relative_to_first_view:
            inv_first = closed_form_inverse_se3(
                camera_to_world[:, 0, :3, :]
            ).unsqueeze(1)
            camera_to_world = inv_first @ camera_to_world
        camera_points = pixel_rays(
            intrinsics, height, width
        ) * depth.float().unsqueeze(-1)
        world_points = (
            torch.einsum(
                "bvij,bvhwj->bvhwi", camera_to_world[..., :3, :3], camera_points
            )
            + camera_to_world[..., None, None, :3, 3]
        )
    return camera_to_world, intrinsics, world_points


@dataclass
class LoopState:
    """Everything the refinement loop needs to continue, kept by
    ``LoopMapper.loop(..., return_state=True)``.

    ``images`` is the ``(1, V, 3, H, W)`` input on the model's device;
    ``replay_inputs`` is the image encoding
    (``LoopMap.initialize_latent_state``), computed once; ``latent_state`` is
    the latent state after ``steps_done`` passes; ``stopping`` is the stopping
    rule's state (``AdaptiveStopping``: passes below the cutoff, whether and
    where it fired, its signals and the previous latent state). A loop resumed
    from it is identical to an uninterrupted one. Memory: the image encoding and
    the latent state each take frames x tokens x 1024 values (about 2.8 MB per
    336x512 frame in float32).
    """

    images: Tensor
    replay_inputs: LatentReplayInputs
    latent_state: Tensor | None
    stopping: AdaptiveStopping
    steps_done: int
    _owner: object = field(repr=False, compare=False)
    _settings: tuple[object, ...] = field(repr=False, compare=False)
    _accelerated_session: AcceleratedSession = field(
        default_factory=AcceleratedSession, repr=False, compare=False
    )
    _resolved_accelerated: AcceleratedInference | None = field(
        default=None, repr=False, compare=False
    )
    _resolved_memory_efficient: MemoryEfficientInference | None = field(
        default=None, repr=False, compare=False
    )


@dataclass
class LoopResult:
    """One refinement loop: the decoded endpoints by pass ``K`` and the adaptive
    stop step.

    ``stop_step`` is ``K_stop``, the first pass at which the stopping rule fired
    (``max_steps`` when it never fired within the loop); ``stopped`` says
    whether it fired. ``reconstructions`` holds the passes decoded by this
    call. On a fresh call it includes ``K_stop``; after an earlier stop,
    a continuation reports the historical ``stop_step`` without decoding that
    pass again. ``signals`` records the evaluated transitions (pass 2 on).
    """

    reconstructions: dict[int, Reconstruction]
    stop_step: int
    stopped: bool
    executed_steps: int
    signals: list[float]
    state: LoopState | None = None

    @property
    def primary(self) -> Reconstruction | None:
        """The stop result, or ``None`` if a previous call decoded it."""
        return self.stop_result

    @property
    def stop_result(self) -> Reconstruction | None:
        """The stop endpoint decoded by this call, if available."""
        return self.reconstructions.get(self.stop_step)

    @property
    def latest(self) -> Reconstruction:
        """The last decoded pass of this call."""
        return self.reconstructions[max(self.reconstructions)]


def _stopping_config(
    options: StoppingOptions | None, max_steps: int | None
) -> AdaptiveStoppingConfig:
    if isinstance(options, AdaptiveStoppingConfig):
        config = options
    elif options is False:
        config = AdaptiveStoppingConfig(cutoff=0)
    elif options is None:
        config = AdaptiveStoppingConfig()
    else:
        config = AdaptiveStoppingConfig.from_mapping(options)
    return config if max_steps is None else replace(config, max_steps=max_steps)


def _validate_images(images: Tensor | None) -> Tensor:
    if (
        images is None
        or images.ndim != 4
        or images.shape[1] != 3
        or min(images.shape) == 0
        or not images.is_floating_point()
    ):
        raise ValueError(
            "images must be a nonempty float tensor of shape (V, 3, H, W)."
        )
    return images


class LoopMapper:
    """A loaded LoopMap model: inference (under ``torch.inference_mode``) on
    one sequence of images at a time.

    By default ``accelerate="auto"`` and ``memory_efficient="auto"`` enable
    accelerated inference (fused Triton kernels + hybrid dense/sparse global
    attention) and chunked memory with host offload above 1M patches per GPU on
    CUDA when Triton is available (both single-GPU and multi-GPU
    ``sequence_parallel=True``), falling back cleanly to standard PyTorch on
    CPU.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        device: str | torch.device = "cuda",
        *,
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.eval().requires_grad_(False)
        self._accelerate_option: AccelerateOptions = accelerate
        self._memory_option: MemoryOptions = memory_efficient
        resolved_acc, resolved_mem = self._resolve_schedules(
            accelerate=accelerate,
            memory_efficient=memory_efficient,
            sequence_parallel=False,
        )
        if (
            resolved_mem is not None
            and resolved_mem.quantize_weights
            and is_accelerator_device(self.device)
        ):
            ensure_w8a16_trunk_weights(self.model, target_device=self.device)
        self.model = self.model.to(self.device)
        actual_w8 = has_w8a16_weights(self.model)
        if (
            resolved_mem is not None
            and resolved_mem.quantize_weights != actual_w8
        ):
            resolved_mem = replace(resolved_mem, quantize_weights=actual_w8)
        self.model.accelerated_inference = resolved_acc
        self.model.memory_efficient_inference = resolved_mem
        self._state_owner = object()

    @property
    def accelerated_inference(self) -> AcceleratedInference | None:
        return getattr(self.model, "accelerated_inference", None)

    @property
    def memory_efficient_inference(self) -> MemoryEfficientInference | None:
        return getattr(self.model, "memory_efficient_inference", None)

    def _resolve_schedules(
        self,
        *,
        accelerate: AccelerateOptions,
        memory_efficient: MemoryOptions,
        sequence_parallel: bool,
    ) -> tuple[AcceleratedInference | None, MemoryEfficientInference | None]:
        resolved_acc = resolve_accelerated(
            accelerate,
            model=self.model,
            device=self.device,
            sequence_parallel=sequence_parallel,
        )
        resolved_mem = resolve_memory_efficient(
            memory_efficient,
            device=self.device,
            accelerated=resolved_acc,
            sequence_parallel=sequence_parallel,
        )
        return resolved_acc, resolved_mem

    def _state_settings(self) -> tuple[object, ...]:
        precision = (
            (
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,
            )
            if self.device.type == "cuda"
            else ()
        )
        return (
            id(self.model),
            self.device,
            self.model.training,
            has_w8a16_weights(self.model),
            getattr(self.model, "memory_efficient_inference", None),
            getattr(self.model, "accelerated_inference", None),
            precision,
        )

    def continue_loop(
        self,
        state: LoopState,
        *,
        additional_steps: int,
        decode_steps: Sequence[int] | None = None,
    ) -> LoopResult:
        """Advance a state in place; decode steps use absolute pass indices."""
        return self.loop(
            resume=state,
            max_steps=state.steps_done
            + positive_int(additional_steps, "additional_steps"),
            decode_steps=decode_steps,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint: str | Path,
        *,
        device: str | torch.device = "cuda",
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
        model_config: Mapping[str, Any] | None = None,
    ) -> LoopMapper:
        if isinstance(device, str) and device.strip().lower() == "mlx":
            try:
                from loopmap.mlx import MLXLoopMapper
            except ImportError as error:
                raise ImportError(
                    "device='mlx' requires Apple Silicon MLX "
                    "(`python -m pip install 'loopmap[mlx]'`)."
                ) from error
            return MLXLoopMapper.from_checkpoint(  # type: ignore[return-value]
                checkpoint,
                accelerate=accelerate,
                memory_efficient=memory_efficient,
                model_config=model_config,
            )
        return cls(
            LoopMap.from_checkpoint(checkpoint, model_config=model_config),
            device,
            accelerate=accelerate,
            memory_efficient=memory_efficient,
        )

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path = DEFAULT_HUB_REPO_ID,
        *,
        device: str | torch.device = "cuda",
        accelerate: AccelerateOptions = "auto",
        memory_efficient: MemoryOptions = "auto",
        filename: str = DEFAULT_CHECKPOINT_FILENAME,
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | bool | None = None,
        local_files_only: bool = False,
        model_config: Mapping[str, Any] | None = None,
    ) -> LoopMapper:
        """Load a LoopMapper from Hugging Face Hub or a local path."""
        if isinstance(device, str) and device.strip().lower() == "mlx":
            try:
                from loopmap.mlx import MLXLoopMapper
            except ImportError as error:
                raise ImportError(
                    "device='mlx' requires Apple Silicon MLX "
                    "(`python -m pip install 'loopmap[mlx]'`)."
                ) from error
            return MLXLoopMapper.from_pretrained(  # type: ignore[return-value]
                pretrained_model_name_or_path,
                accelerate=accelerate,
                memory_efficient=memory_efficient,
                filename=filename,
                revision=revision,
                cache_dir=cache_dir,
                token=token,
                local_files_only=local_files_only,
                model_config=model_config,
            )
        return cls(
            LoopMap.from_pretrained(
                pretrained_model_name_or_path,
                filename=filename,
                revision=revision,
                cache_dir=cache_dir,
                token=token,
                local_files_only=local_files_only,
                model_config=model_config,
            ),
            device,
            accelerate=accelerate,
            memory_efficient=memory_efficient,
        )

    @staticmethod
    def _build_loop_result(
        output: LoopMapOutput,
        _config: AdaptiveStoppingConfig,
        _decode: Sequence[int],
        state: LoopState | None = None,
    ) -> LoopResult:
        stop_step = output.stop_steps[0]
        endpoints = {
            **output.decoded,
            stop_step: (output.pose_enc, output.depth),
        }
        reconstructions: dict[int, Reconstruction] = {}
        for step, (pose, depth) in sorted(endpoints.items()):
            camera_to_world, intrinsics, points = decode_cameras_and_points(
                pose, depth
            )
            reconstructions[step] = Reconstruction(
                camera_to_world[0],
                intrinsics[0],
                depth[0].float(),
                points[0],
                step,
            )
        return LoopResult(
            reconstructions,
            stop_step,
            output.stopped[0],
            output.executed_steps,
            output.signals[:, 0].tolist(),
            state,
        )

    @torch.inference_mode()
    def loop(
        self,
        images: Tensor | None = None,
        *,
        max_steps: int | None = None,
        decode_steps: Sequence[int] | None = None,
        adaptive_stopping: StoppingOptions | None = None,
        accelerate: AccelerateOptions | None = None,
        memory_efficient: MemoryOptions | None = None,
        resume: LoopState | None = None,
        return_state: bool = False,
        sequence_parallel: bool = False,
    ) -> LoopResult:
        """Run the refinement loop for at most ``max_steps`` passes and decode
        the requested passes.

        ``K_stop``, the adaptive endpoint, is always decoded: it is the primary
        result (``LoopResult.primary``). ``decode_steps``: further passes ``K``
        to decode (each at most ``max_steps``); the loop then runs until every
        requested pass is decoded and the stopping rule has decided (or
        ``max_steps``). Without ``decode_steps`` the loop exits at ``K_stop``.

        ``adaptive_stopping`` configures the latent-token RMSE stopping rule
        (:class:`AdaptiveStoppingConfig`, a mapping, or ``False`` for a fixed
        budget of ``max_steps`` passes). Pass ``return_state=True`` to retain a
        :class:`LoopState` for :meth:`continue_loop` (or ``resume=...``),
        ``sequence_parallel=True`` inside a ``torchrun`` process group to shard
        views across ranks, or ``accelerate`` / ``memory_efficient`` to
        override this mapper's schedule for a single call.
        """
        previous_sp = self.model.sequence_parallel_inference
        previous_me = self.model.memory_efficient_inference
        previous_acc = getattr(self.model, "accelerated_inference", None)
        model_is_w8 = has_w8a16_weights(self.model)

        self._validate_loop_memory_override(
            memory_efficient,
            model_is_w8=model_is_w8,
            sequence_parallel=sequence_parallel,
        )

        try:
            active_acc, active_mem = self._resolve_loop_schedules(
                accelerate=accelerate,
                memory_efficient=memory_efficient,
                resume=resume,
                sequence_parallel=sequence_parallel,
                previous_acc=previous_acc,
                previous_me=previous_me,
                model_is_w8=model_is_w8,
            )

            self.model.accelerated_inference = active_acc
            self.model.memory_efficient_inference = active_mem

            if resume is not None or return_state:
                if sequence_parallel:
                    raise ValueError(
                        "sequence_parallel=True on LoopMapper.loop does not "
                        "support return_state/resume; set "
                        "model.sequence_parallel_inference explicitly on local "
                        "shards instead."
                    )
                return self._resumable_loop(
                    images,
                    max_steps=max_steps,
                    decode_steps=decode_steps,
                    adaptive_stopping=adaptive_stopping,
                    resume=resume,
                )

            config = _stopping_config(adaptive_stopping, max_steps)
            validated = _validate_images(images)
            if sequence_parallel:
                import torch.distributed as dist

                if not dist.is_available() or not dist.is_initialized():
                    raise RuntimeError(
                        "sequence_parallel=True requires an initialized "
                        "torch.distributed process group (e.g. torchrun)."
                    )
                world_size = dist.get_world_size()
                if world_size > 1 and validated.shape[0] >= world_size:
                    sp = SequenceParallelInference.from_process_group(
                        validated.shape[0]
                    )
                    local_sched = (
                        self.model.accelerated_inference,
                        self.model.memory_efficient_inference,
                    )
                    gathered_sched: list[Any] = [None] * world_size
                    dist.all_gather_object(
                        gathered_sched, local_sched, group=sp.group
                    )
                    if any(s != gathered_sched[0] for s in gathered_sched):
                        raise RuntimeError(
                            "sequence_parallel=True requires all ranks to "
                            "agree on accelerated_inference and "
                            "memory_efficient_inference."
                        )
                    validated = validated[sp.local_slice]
                    if self.model.memory_efficient_inference is None:
                        self.model.memory_efficient_inference = (
                            default_memory_for_accelerated(
                                self.model.accelerated_inference, self.device
                            )
                            if self.model.accelerated_inference is not None
                            else MemoryEfficientInference()
                        )
                    self.model.sequence_parallel_inference = sp
            output = self.model(
                validated.to(self.device, non_blocking=True).unsqueeze(0),
                config,
                decode_steps or (),
            )
            return self._build_loop_result(output, config, decode_steps or ())
        finally:
            self.model.sequence_parallel_inference = previous_sp
            self.model.memory_efficient_inference = previous_me
            self.model.accelerated_inference = previous_acc

    def _validate_loop_memory_override(
        self,
        memory_efficient: MemoryOptions | None,
        *,
        model_is_w8: bool,
        sequence_parallel: bool,
    ) -> None:
        if sequence_parallel and (
            memory_efficient is False or memory_efficient == "off"
        ):
            raise ValueError(
                "sequence_parallel=True requires memory_efficient to be "
                "enabled."
            )
        explicit_qw: bool | None = None
        if isinstance(memory_efficient, MemoryEfficientInference):
            explicit_qw = memory_efficient.quantize_weights
        elif (
            isinstance(memory_efficient, Mapping)
            and "quantize_weights" in memory_efficient
        ):
            qw_val = memory_efficient["quantize_weights"]
            if not isinstance(qw_val, bool):
                raise ValueError(
                    "memory_efficient.quantize_weights must be a bool, "
                    f"got {qw_val!r}."
                )
            explicit_qw = qw_val

        if explicit_qw is False and model_is_w8:
            raise ValueError(
                "Trunk weights were quantized to INT8 (W8A16) when this "
                "LoopMapper was initialized; construct a new LoopMapper with "
                "memory_efficient={'quantize_weights': False} or "
                "memory_efficient='off' for unquantized FP32 weights."
            )
        if (
            isinstance(memory_efficient, Mapping)
            and explicit_qw is True
            and not model_is_w8
            and is_accelerator_device(self.device)
        ):
            raise ValueError(
                "Cannot quantize trunk weights to W8A16 in a per-call "
                "override; construct LoopMapper with memory_efficient='auto' "
                "to enable W8A16 at initialization."
            )

    def _resolve_loop_schedules(
        self,
        *,
        accelerate: AccelerateOptions | None,
        memory_efficient: MemoryOptions | None,
        resume: LoopState | None,
        sequence_parallel: bool,
        previous_acc: AcceleratedInference | None,
        previous_me: MemoryEfficientInference | None,
        model_is_w8: bool,
    ) -> tuple[AcceleratedInference | None, MemoryEfficientInference | None]:
        if (
            resume is not None
            and accelerate is None
            and memory_efficient is None
            and not sequence_parallel
        ):
            active_acc = resume._resolved_accelerated
            active_mem = resume._resolved_memory_efficient
        elif accelerate is None and memory_efficient is None:
            active_acc = previous_acc
            active_mem = previous_me
            if sequence_parallel and active_mem is None:
                if self._memory_option is False or self._memory_option == "off":
                    raise ValueError(
                        "sequence_parallel=True requires memory_efficient "
                        "to be enabled."
                    )
                active_mem = (
                    default_memory_for_accelerated(active_acc, self.device)
                    if active_acc is not None
                    else MemoryEfficientInference.from_preset("on")
                )
        else:
            eff_acc_opt = (
                self._accelerate_option if accelerate is None else accelerate
            )
            eff_mem_opt = (
                self._memory_option
                if memory_efficient is None
                else memory_efficient
            )
            active_acc, active_mem = self._resolve_schedules(
                accelerate=eff_acc_opt,
                memory_efficient=eff_mem_opt,
                sequence_parallel=sequence_parallel,
            )

        if (
            active_mem is not None
            and active_mem.quantize_weights != model_is_w8
        ):
            active_mem = replace(active_mem, quantize_weights=model_is_w8)

        return active_acc, active_mem

    def _resumable_loop(
        self,
        images: Tensor | None,
        *,
        max_steps: int | None,
        decode_steps: Sequence[int] | None,
        adaptive_stopping: StoppingOptions | None,
        resume: LoopState | None,
    ) -> LoopResult:
        """Retain the state of the same inference schedule for one sequence."""
        settings = self._state_settings()
        images, config, first_step, max_steps, decode = (
            self._validate_resumable_request(
                images,
                max_steps=max_steps,
                decode_steps=decode_steps,
                adaptive_stopping=adaptive_stopping,
                resume=resume,
                settings=settings,
            )
        )
        decode_set = set(decode)

        model_session = getattr(self.model, "_accelerated_session", None)
        if resume is None:
            batch = images.to(self.device, non_blocking=True).unsqueeze(0)
            state = LoopState(
                batch,
                self.model.initialize_latent_state(batch),
                None,
                AdaptiveStopping(config, 1, batch.device),
                0,
                self._state_owner,
                settings,
                AcceleratedSession(),
                getattr(self.model, "accelerated_inference", None),
                getattr(self.model, "memory_efficient_inference", None),
            )
        else:
            state = resume
            stopping = state.stopping
            stopping.config = config
            stopping.stop_steps = torch.where(
                stopping.stopped,
                stopping.stop_steps,
                torch.full_like(stopping.stop_steps, max_steps),
            )

        drop_undecoded = (
            getattr(self.model, "accelerated_inference", None) is not None
            or getattr(self.model, "memory_efficient_inference", None)
            is not None
        )
        reconstructions: dict[int, Reconstruction] = {}
        if model_session is not None:
            self.model._accelerated_session = state._accelerated_session
        try:
            for step in range(first_step, max_steps + 1):
                last_of_resumed = resume is not None and step == max_steps
                can_be_endpoint = state.stopping.can_be_endpoint(
                    step, max_steps
                )
                retained: RetainedOutputs = (
                    "dense"
                    if (
                        not drop_undecoded
                        or can_be_endpoint
                        or step in decode_set
                        or last_of_resumed
                    )
                    else "none"
                )
                outputs, patch_token_start, state.latent_state = (
                    self.model.refine_latent_once(
                        state.images,
                        state.replay_inputs,
                        state.latent_state,
                        retained_outputs=retained,
                    )
                )
                state.steps_done = step
                is_endpoint = state.stopping.update(
                    state.latent_state,
                    patch_token_start,
                    step,
                    sequence_parallel=self.model.sequence_parallel_inference,
                    accelerated=getattr(
                        self.model, "accelerated_inference", None
                    )
                    is not None,
                )
                if is_endpoint or step in decode_set or last_of_resumed:
                    pose, depth = self.model.decode_refinement(
                        state.images, outputs, patch_token_start
                    )
                    camera_to_world, intrinsics, points = (
                        decode_cameras_and_points(pose, depth)
                    )
                    reconstructions[step] = Reconstruction(
                        camera_to_world[0],
                        intrinsics[0],
                        depth[0].float(),
                        points[0],
                        step,
                    )
                del outputs
                if (
                    resume is None
                    and state.stopping.all_stopped
                    and (not decode or step >= decode[-1])
                ):
                    break
        finally:
            if model_session is not None:
                self.model._accelerated_session = model_session

        return LoopResult(
            reconstructions,
            int(state.stopping.stop_steps[0]),
            bool(state.stopping.stopped[0]),
            state.steps_done,
            state.stopping.signal_history()[:, 0].tolist(),
            state,
        )

    def _validate_resumable_request(
        self,
        images: Tensor | None,
        *,
        max_steps: int | None,
        decode_steps: Sequence[int] | None,
        adaptive_stopping: StoppingOptions | None,
        resume: LoopState | None,
        settings: tuple[object, ...],
    ) -> tuple[
        Tensor | None, AdaptiveStoppingConfig, int, int, tuple[int, ...]
    ]:
        if resume is None:
            images = _validate_images(images)
            config = _stopping_config(adaptive_stopping, max_steps)
            first_step = 1
        else:
            if images is not None:
                raise ValueError("pass either images or resume, not both")
            if resume._owner is not self._state_owner:
                raise ValueError(
                    "resume state belongs to a different LoopMapper"
                )
            if resume._settings != settings:
                raise ValueError("a resumed loop keeps its inference settings")
            if max_steps is None:
                raise ValueError("max_steps is required when resuming a loop")
            max_steps = positive_int(max_steps, "max_steps")
            if max_steps <= resume.steps_done:
                raise ValueError(
                    f"max_steps ({max_steps}) must exceed the passes already "
                    f"run ({resume.steps_done})"
                )
            config = replace(resume.stopping.config, max_steps=max_steps)
            if (
                adaptive_stopping is not None
                and _stopping_config(adaptive_stopping, max_steps) != config
            ):
                raise ValueError("a resumed loop keeps its stopping rule")
            first_step = resume.steps_done + 1
        max_steps = config.max_steps
        decode = validated_decode_steps(
            decode_steps or (), max_steps, first_step=first_step
        )
        return images, config, first_step, max_steps, decode
