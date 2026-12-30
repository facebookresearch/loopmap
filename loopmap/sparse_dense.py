# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Optional two-phase sparse-patch then full-grid reconstruction.

Phase 1 refines half of each frame's visual patches selected by checked Lucas-
Kanade tracks, Sobel gradient scores, and 2x2 cell coverage. Phase 2 restores
every patch once, initializes omitted latents from their most similar retained
3x3 neighbor, and runs full-grid refinement. With ``adaptive=True`` each
phase stops on latent-token RMSE evidence (default ``gate_mode="latent"``) or
on the optional implicit latent + explicit trajectory-geometry joint rule
(``gate_mode="joint"``); ``stable_clusters=True`` removes k-means atomic-sum
jitter via ordered sums. The selected endpoint is decoded once into a regular
``Reconstruction``. Default ``LoopMapper`` entry points are unchanged.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .inference import LoopMapper, Reconstruction, decode_cameras_and_points
from .models.accelerated.schedule import refine_latent_accelerated
from .models.adaptive_stopping import latent_token_rmse_terms
from .utils.camera import closed_form_inverse_se3, encoding_to_camera

_JOINT_CAM_REL_EPS = 0.02
_JOINT_DEV_MAX = 2.0
_JOINT_SIGNAL_REBOUND = 0.02
_JOINT_RESEED_PATIENCE = 3
_JOINT_RESEED_MAX = 3


def _bayer_order(rows: int, cols: int) -> np.ndarray:
    """Nested Bayer rank ordering so spatial ties cover the grid evenly."""
    rank = np.zeros((1, 1), dtype=np.int64)
    while len(rank) < max(rows, cols):
        r = 4 * rank
        rank = np.block([[r, r + 2], [r + 3, r + 1]])
    return rank[:rows, :cols].argsort(axis=None)


def select_half_patches(images: Tensor, patch_size: int) -> Tensor:
    """Select half the patches per frame as sorted 0-based grid indices.

    ``images`` is a CPU float tensor ``(V, 3, H, W)`` on an even patch grid.
    Priority is spatially stratified: 1/4 Bayer anchors, one winner per 2x2
    cell, then global FAST+LK forward-backward quality plus gradient density.
    """
    if (
        images.ndim != 4
        or images.size(1) != 3
        or images.size(0) == 0
        or images.device.type != "cpu"
        or not images.is_floating_point()
    ):
        raise ValueError("Expected nonempty CPU float images (V, 3, H, W).")
    h, w = images.shape[-2:]
    if h % patch_size or w % patch_size:
        raise ValueError("Image height and width must be multiples of patch.")
    rows, cols = h // patch_size, w // patch_size
    if rows % 2 or cols % 2:
        raise ValueError("Half-patch selection needs an even patch grid.")
    frames, count = len(images), rows * cols
    budget = count // 2

    gray = np.empty((frames, h, w), dtype=np.uint8)
    for i, image in enumerate(images):
        rgb = (image.detach().permute(1, 2, 0).numpy() * 255).round()
        cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2GRAY, dst=gray[i])

    detector = cv2.FastFeatureDetector_create(
        threshold=15, nonmaxSuppression=True
    )
    scores = np.zeros((frames, count), dtype=np.float32)
    for i in range(frames - 1):
        a, b = gray[i : i + 2]
        corners = detector.detect(a)
        if not corners:
            continue
        best = sorted(corners, key=lambda p: -p.response)[:1024]
        src = np.float32([p.pt for p in best])
        dst, forward, error = cv2.calcOpticalFlowPyrLK(a, b, src, None)
        valid = (
            (forward[:, 0] == 1)
            & (error[:, 0] < 20)
            & (dst >= 0).all(1)
            & (dst < [w, h]).all(1)
        )
        if not valid.any():
            continue
        src, dst = src[valid], dst[valid]
        back, backward, _ = cv2.calcOpticalFlowPyrLK(b, a, dst, None)
        fb = np.linalg.norm(src - back, axis=1)
        keep = (backward[:, 0] == 1) & (fb <= 1.0)
        quality = 1 / (1 + fb[keep])
        for frame, points in ((i, src), (i + 1, dst)):
            x, y = (points[keep] // patch_size).astype(np.int64).T
            np.maximum.at(scores[frame], y * cols + x, quality)

    for i, frame in enumerate(gray):
        dx, dy = cv2.spatialGradient(frame)
        grad = (np.abs(dx) + np.abs(dy)).reshape(
            rows, patch_size, cols, patch_size
        )
        scores[i] += grad.mean(axis=(1, 3)).ravel() / 8160

    order = _bayer_order(rows, cols)
    scores[:, order[: budget // 4]] = np.inf
    cell = (order // cols // 2) * (cols // 2) + (order % cols // 2)
    cells = order[np.argsort(cell, kind="stable")].reshape(-1, 4)
    rank = np.argsort(-scores[:, cells], axis=2, kind="stable")
    winners = np.take_along_axis(cells[None], rank[:, :, :1], axis=2)
    np.put_along_axis(scores, winners[:, :, 0], np.inf, axis=1)

    rank = np.argsort(-scores[:, order], axis=1, kind="stable")[:, :budget]
    kept = order[rank]
    return torch.from_numpy(np.sort(kept, axis=1))


class _PhaseStop:
    """Latent RMSE threshold and plateau rule for one grid phase.

    Sparse phase: decisions from S4 (threshold or plateau), plateau with
    camera-rebound release. Full phase: threshold from F2, plateau from F4
    (three F2+ observations). Cap exhaustion reports ``limit``.
    """

    def __init__(self, cutoff: float, *, sparse: bool):
        cutoff = float(cutoff)
        if not math.isfinite(cutoff) or cutoff < 0:
            raise ValueError("cutoff must be finite and non-negative.")
        self.cutoff = cutoff
        self.sparse = sparse
        self.warmup = 4 if sparse else 2
        self.trace: list[dict[str, float]] = []
        self.reason: str | None = None
        self.trigger: str | None = None

    def observe(
        self,
        previous: Tensor,
        current: Tensor,
        prefix: int,
        step: int,
        limit: int,
        compute_device: torch.device,
    ) -> bool:
        camera_t, visual_t = latent_token_rmse_terms(
            previous,
            current,
            prefix,
            compute_device=compute_device,
            accelerated=current.is_cuda,
        )
        cam, visual = torch.stack((camera_t[0], visual_t[0])).tolist()
        signal = cam + visual
        if not math.isfinite(signal):
            raise ValueError("Nonfinite latent change.")
        self.trace.append(
            {"step": step, "camera": cam, "visual": visual, "signal": signal}
        )
        self.reason = self._decide(step, limit)
        return self.reason is not None

    def plateau_ready(self) -> bool:
        return len(self.trace) >= 3

    def _plateau(self) -> bool:
        base, first, last = self.trace[-3:]
        return all(
            min(first[k], last[k]) >= 0.95 * base[k]
            for k in ("signal", "camera")
        )

    def _decide(self, step: int, limit: int) -> str | None:
        if step < self.warmup and step < limit:
            return None
        if self.trace[-1]["signal"] < self.cutoff:
            self.trigger = "threshold"
            return "threshold"
        if self.plateau_ready() and self._plateau():
            self.trigger = "plateau"
            return "plateau"
        if self.sparse and self.plateau_ready():
            a, b, c = self.trace[-3:]
            if a["camera"] < b["camera"] < c["camera"] and (
                c["signal"] >= 0.95 * b["signal"]
            ):
                self.trigger = "camera_rebound"
                return "plateau"
        if step == limit:
            self.trigger = "limit"
            return "limit"
        return None


def _seed_neighbors(
    original: Tensor,
    state: Tensor,
    ids: Tensor,
    prefix: int,
    width: int,
) -> Tensor:
    """Expand half-grid ``state`` to the full grid by original patch ID.

    Omitted patch rows copy the latent of the most similar retained encoder
    patch within their 3x3 neighborhood (cosine similarity of raw features).
    """
    views = state.size(1)
    full_patches = original.size(2) - prefix
    channels = state.size(-1)
    index = ids.to(state.device)
    special = torch.arange(prefix, device=state.device).expand(views, -1)
    kept_tokens = torch.cat((special, index + prefix), dim=1)
    grown = state.new_zeros((1, views, full_patches + prefix, channels))
    grown.scatter_(
        2,
        kept_tokens[None, :, :, None].expand(-1, -1, -1, channels),
        state,
    )

    pos = torch.arange(full_patches, device=state.device)
    for start in range(0, views, 16):
        stop = min(start + 16, views)
        chunk_ids = index[start:stop]
        feats = F.normalize(original[0, start:stop, prefix:].float(), dim=-1)
        held = feats.gather(
            1, chunk_ids[:, :, None].expand(-1, -1, feats.size(-1))
        )
        score = feats @ held.transpose(1, 2)
        dx = pos[None, :, None] % width - chunk_ids[:, None, :] % width
        dy = pos[None, :, None] // width - chunk_ids[:, None, :] // width
        score.masked_fill_((dx.abs() > 1) | (dy.abs() > 1), -torch.inf)
        best, donor = score.max(dim=-1)
        donor_tokens = (chunk_ids.gather(1, donor) + prefix)[..., None].expand(
            -1, -1, channels
        )
        donor_state = grown[0, start:stop].gather(1, donor_tokens)
        view = grown[0, start:stop, prefix:]
        use = torch.isfinite(best)[..., None]
        view.copy_(torch.where(use, donor_state, view))
    return grown


def _run_pass(
    model,
    original: Tensor,
    state: Tensor | None,
    grid: tuple[int, int],
    retained: str,
    device: torch.device,
    rope: tuple[Tensor, Tensor] | None,
    *,
    stable_clusters: bool = False,
):
    return refine_latent_accelerated(
        model.aggregator,
        model.token_fusion,
        original,
        state,
        grid,
        model.memory_efficient_inference,
        model.accelerated_inference,
        retained,
        device,
        model._accelerated_session,
        frame_rope=rope,
        stable_clusters=stable_clusters,
    )


def _decode(
    model,
    images: Tensor,
    outputs: list[Tensor | None],
    device: torch.device,
    steps: int,
) -> Reconstruction:
    with torch.autocast(device_type=device.type, enabled=False):
        pose, depth = model.decode_refinement(
            images[None].to(device), outputs, model.patch_token_start
        )
        c2w, intrinsics, points = decode_cameras_and_points(pose, depth)
    return Reconstruction(
        c2w[0], intrinsics[0], depth[0].float(), points[0], steps
    )


def _camera_c2w(
    model, retained: Tensor, h: int, w: int, device: torch.device
) -> np.ndarray:
    """Decode camera-to-world in first-camera frame from one pass's cache."""
    prefix = model.patch_token_start
    with torch.autocast(device_type=device.type, enabled=False):
        pose_enc = model.camera_head([retained], patch_token_start=prefix)
        extr, _ = encoding_to_camera(
            pose_enc.float(), (h, w), build_intrinsics=False
        )
        views = extr.size(1)
        inv = closed_form_inverse_se3(extr.reshape(-1, 3, 4)).reshape(
            1, views, 4, 4
        )
        c2w = torch.eye(4, device=device, dtype=torch.float32).repeat(
            1, views, 1, 1
        )
        c2w[..., :3, :] = inv[..., :3, :]
        inv_first = closed_form_inverse_se3(c2w[:, 0, :3, :]).unsqueeze(1)
        return (inv_first @ c2w)[0].cpu().numpy()


def _cam_rel(prev_c2w: np.ndarray | None, cur_c2w: np.ndarray) -> float | None:
    """Sim(3)-aligned camera-center step divided by RMS camera radius."""
    if prev_c2w is None:
        return None
    pc = cur_c2w[:, :3, 3].astype(np.float64)
    pp = prev_c2w[:, :3, 3].astype(np.float64)
    a, b = pp - pp.mean(0), pc - pc.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    signs = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    scale = (s @ signs) / max(float((a * a).sum()), 1e-30)
    aligned = scale * (a @ ((u * signs) @ vt)) + pc.mean(0)
    err = float(np.sqrt(np.mean(np.sum((pc - aligned) ** 2, axis=1))))
    radius = float(np.sqrt(np.mean(np.sum((pc - pc.mean(0)) ** 2, axis=1))))
    return err / max(radius, 1e-30)


def _traj_dev(c2w: np.ndarray) -> tuple[float, list[int], np.ndarray]:
    """Scale-free max midpoint deviation and outlier peak indices from c2w.

    For interior frame ``t`` let ``md`` be its center distance to the midpoint
    of its temporal neighbors divided by median frame step.
    Returns ``(max_md, peaks, bad_mask)`` where ``bad_mask[i]`` marks frame
    ``i + 1`` with ``md > _JOINT_DEV_MAX`` and ``peaks`` are local maxima above
    ``_JOINT_DEV_MAX``. Pure numpy on camera centers; zero extra forwards.
    """
    p = c2w[:, :3, 3].astype(np.float64)
    views = p.shape[0]
    if views < 3:
        return 0.0, [], np.zeros(0, dtype=bool)
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    med = float(np.median(steps)) + 1e-12
    md = np.linalg.norm(p[1:-1] - 0.5 * (p[:-2] + p[2:]), axis=1) / med
    pad = np.concatenate(([0.0], md, [0.0]))
    peaks = (
        np.where(
            (pad[1:-1] > pad[:-2])
            & (pad[1:-1] >= pad[2:])
            & (md > _JOINT_DEV_MAX)
        )[0]
        + 1
    ).tolist()
    return float(md.max()), peaks, md > _JOINT_DEV_MAX


def _reseed_outlier_latents(
    state: Tensor, peaks: list[int], bad_mask: np.ndarray
) -> Tensor:
    """Clone ``state`` and re-seed outlier frames from clean neighbors."""
    views = state.size(1)
    is_bad = np.zeros(views, dtype=bool)
    if bad_mask.shape == (views - 2,):
        is_bad[1:-1] = bad_mask
    out = state.clone()
    for t in peaks:
        left = next((k for k in range(t - 1, -1, -1) if not is_bad[k]), None)
        right = next((k for k in range(t + 1, views) if not is_bad[k]), None)
        if left is not None and right is not None:
            out[:, t] = 0.5 * (state[:, left] + state[:, right])
        elif left is not None:
            out[:, t] = state[:, left]
        elif right is not None:
            out[:, t] = state[:, right]
    return out


class _JointGate:
    """Implicit latent + explicit trajectory-geometry joint phase gate.

    Sparse switch: from S4 ``signal < cutoff`` or two consecutive
    ``cam_rel < 0.02`` passes (``trigger="cam_rel_stall"``), else ``limit``.
    Full rules use scale-free midpoint deviation ``traj_dev`` (clean when
    ``None`` or ``<= _JOINT_DEV_MAX``): ``signal < cutoff`` from F2 selects
    ``f``; from F4 a torn pass after a clean pass stops ``geom_tear`` selecting
    ``f - 1``; a clean pass whose ``signal`` rebounds above
    ``(1 + _JOINT_SIGNAL_REBOUND) * min`` of prior clean ``signal`` stops
    ``signal_rebound`` selecting that clean argmin step; otherwise ``limit``
    at cap (falling back to latest clean pass if the cap pass is torn).
    Only scalar observations are stored in ``trace``.
    """

    def __init__(self, cutoff: float, *, sparse: bool):
        cutoff = float(cutoff)
        if not math.isfinite(cutoff) or cutoff < 0:
            raise ValueError("cutoff must be finite and non-negative.")
        self.cutoff = cutoff
        self.sparse = sparse
        self.warmup = 4
        self.trace: list[dict] = []
        self.reason: str | None = None
        self.trigger: str | None = None
        self.selected_step: int | None = None

    @staticmethod
    def _clean(row: dict) -> bool:
        return row["traj_dev"] is None or row["traj_dev"] <= _JOINT_DEV_MAX

    def _decide(
        self,
        step: int,
        limit: int,
        cam_rel: float | None,
        traj_dev: float | None,
    ):
        if self.sparse:
            if step < self.warmup and step < limit:
                return None
            if self.trace[-1]["signal"] < self.cutoff:
                return ("threshold", "threshold", step)
            if len(self.trace) >= 2 and cam_rel is not None:
                prev_rel = self.trace[-2]["cam_rel"]
                if (
                    prev_rel is not None
                    and cam_rel < _JOINT_CAM_REL_EPS
                    and prev_rel < _JOINT_CAM_REL_EPS
                ):
                    return ("plateau", "cam_rel_stall", step)
            if step == limit:
                return ("limit", "limit", step)
            return None

        cur = self.trace[-1]
        prev = self.trace[:-1]
        cur_clean = self._clean(cur)
        clean_prev = [r for r in prev if self._clean(r)]
        if cur["signal"] < self.cutoff:
            return ("threshold", "threshold", step)
        if step >= self.warmup and prev:
            if not cur_clean and self._clean(prev[-1]):
                return ("rebound", "geom_tear", step - 1)
            if cur_clean and clean_prev:
                best = min(clean_prev, key=lambda r: r["signal"])
                bound = (1.0 + _JOINT_SIGNAL_REBOUND) * best["signal"]
                if cur["signal"] > bound:
                    return ("rebound", "signal_rebound", int(best["step"]))
        if step == limit:
            bf = (
                int(clean_prev[-1]["step"])
                if (not cur_clean and clean_prev)
                else step
            )
            return ("limit", "limit", bf)
        return None

    def observe(
        self,
        previous: Tensor,
        current: Tensor,
        prefix: int,
        step: int,
        limit: int,
        compute_device: torch.device,
        cam_rel: float | None = None,
        traj_dev: float | None = None,
    ) -> bool:
        camera_t, visual_t = latent_token_rmse_terms(
            previous,
            current,
            prefix,
            compute_device=compute_device,
            accelerated=current.is_cuda,
        )
        cam, visual = torch.stack((camera_t[0], visual_t[0])).tolist()
        signal = cam + visual
        if (
            not math.isfinite(signal)
            or (cam_rel is not None and not math.isfinite(cam_rel))
            or (traj_dev is not None and not math.isfinite(traj_dev))
        ):
            raise ValueError("Nonfinite joint gate signal.")
        self.trace.append(
            {
                "step": step,
                "camera": cam,
                "visual": visual,
                "signal": signal,
                "cam_rel": cam_rel,
                "traj_dev": traj_dev,
            }
        )
        decision = self._decide(step, limit, cam_rel, traj_dev)
        if decision is None:
            return False
        self.reason, self.trigger, self.selected_step = decision
        return True


@torch.inference_mode()
def reconstruct_sparse_full(
    mapper: LoopMapper,
    images: Tensor,
    *,
    sparse_cap: int = 24,
    full_cap: int = 5,
    adaptive: bool = True,
    cutoff: float = 0.2,
    diagnostics: dict | None = None,
    gate_mode: str = "latent",
    stable_clusters: bool = False,
) -> Reconstruction:
    """Run sparse half-patch refinement then one full-grid refinement stage.

    Caps bound work rather than prescribing a schedule. With the default
    ``gate_mode="latent"``, ``adaptive=True`` stops the sparse phase on
    threshold (S4+) or plateau (S4+, including camera rebound) or
    ``sparse_cap``, then stops the full phase on threshold (F2+), plateau
    (F4+), or ``full_cap``. ``gate_mode="joint"`` keeps sparse switching on
    threshold (S4+) or two consecutive ``cam_rel < 0.02`` passes (reported as
    ``sparse_reason="plateau"`` and ``sparse_trigger="cam_rel_stall"``), and
    gates full passes by implicit ``signal`` plus the scale-free trajectory
    midpoint deviation ``traj_dev`` (clean when ``traj_dev <= 2.0``): full
    stops on threshold (F2+), ``geom_tear`` (F4+, torn pass after a clean pass
    selecting ``f - 1``), ``signal_rebound`` (F4+, clean ``signal`` rebounding
    >2% above its prior clean minimum and selecting that minimum pass), or
    ``limit`` at cap (latest clean pass if cap is torn). In adaptive ``joint``
    full refinement, if ``traj_dev > 2.0`` persists for 3 consecutive passes,
    outlier frame latents (local midpoint peaks) are re-seeded from the mean
    of their nearest non-outlier temporal neighbors before a subsequent pass
    (at most 3 re-seeds, cooldown 3 passes; no extra forward passes, no pose
    post-processing).
    ``gate_mode="joint"`` with ``adaptive=True`` requires
    ``sparse_cap + full_cap <= 31`` so at most one replay keeps physical
    forwards ``<= 32``. ``joint`` full passes retain ``"dense"`` decode caches
    from ``full_joint.warmup`` (F4+) and at cap, and lightweight ``"camera"``
    caches before F4: a stop whose selected pass holds ``"dense"`` caches
    (``best_f == fstep`` and ``retained_mode == "dense"``) decodes in place
    without replay; otherwise the selected pass replays once from its exact
    pre-pass snapshot (input state after any pre-pass latent re-seed).
    ``stable_clusters=True`` computes k-means cluster sums
    with ordered reductions instead of ``tl.atomic_add`` for cross-process
    reproducibility. ``adaptive=False`` runs exactly ``sparse_cap + full_cap``
    passes (``gate_mode`` unused). ``scene.refinement_steps`` is
    ``sparse_done + selected_full_step``; ``diagnostics`` also reports
    ``full_executed_steps``, ``selected_full_step``, ``physical_passes``,
    ``replayed_full`` and ``reseed_count``. Any replay is included in wall time.
    """
    if gate_mode not in ("latent", "joint"):
        raise ValueError(
            f"gate_mode must be 'latent' or 'joint', got {gate_mode!r}."
        )
    if not isinstance(stable_clusters, bool):
        raise ValueError("stable_clusters must be a bool.")
    if type(sparse_cap) is not int or sparse_cap < 0:
        raise ValueError("sparse_cap must be a non-negative int.")
    if adaptive and 0 < sparse_cap < 4:
        raise ValueError("Adaptive sparse phase needs sparse_cap >= 4 or 0.")
    if gate_mode == "joint" and adaptive and sparse_cap + full_cap > 31:
        raise ValueError(
            "gate_mode='joint' adaptive requires sparse_cap + full_cap <= 31."
        )
    if type(full_cap) is not int or full_cap < 2:
        raise ValueError("full_cap must be an int of at least 2.")
    if (
        images.ndim != 4
        or images.size(1) != 3
        or images.size(0) == 0
        or images.device.type != "cpu"
        or not images.is_floating_point()
    ):
        raise ValueError("Expected nonempty CPU float images (V, 3, H, W).")
    model = mapper.model
    if (
        model.training
        or model.accelerated_inference is None
        or model.sequence_parallel_inference is not None
    ):
        raise ValueError(
            "Requires an eval mapper with single-GPU acceleration."
        )
    device = mapper.device
    h, w = images.shape[-2:]
    patch = model.patch_size
    if h % patch or w % patch:
        raise ValueError("Height and width must be multiples of patch size.")
    grid = (h // patch, w // patch)
    if sparse_cap and (grid[0] % 2 or grid[1] % 2):
        raise ValueError("Sparse phase requires an even patch grid.")
    prefix = model.patch_token_start

    full_original = model.initialize_latent_state(
        images[None].to(device)
    ).original_tokens.cpu()
    session = model._accelerated_session
    state: Tensor | None = None
    sparse_done = 0

    sparse_reason: str | None = None
    sparse_trigger: str | None = None
    sparse_trace: list[dict] = []
    prev_c2w: np.ndarray | None = None
    if sparse_cap:
        ids = select_half_patches(images, patch)
        special_idx = torch.arange(prefix).expand(ids.size(0), -1)
        gather_idx = (
            torch.cat((special_idx, ids + prefix), dim=1)[None, :, :, None]
            .expand(-1, -1, -1, full_original.size(-1))
            .to(full_original.device)
        )
        sparse_original = full_original.gather(2, gather_idx)
        sin, cos = model.aggregator.patch_rope(grid, device)
        pos = ids.to(device)
        rope = (sin[pos].contiguous(), cos[pos].contiguous())
        sparse_stop = (
            _PhaseStop(cutoff, sparse=True)
            if adaptive and gate_mode == "latent"
            else None
        )
        sparse_joint = (
            _JointGate(cutoff, sparse=True)
            if adaptive and gate_mode == "joint"
            else None
        )
        for s in range(1, sparse_cap + 1):
            latent_in = state
            outputs, state = _run_pass(
                model,
                sparse_original,
                latent_in,
                grid,
                "camera" if sparse_joint is not None else "none",
                device,
                rope,
                stable_clusters=stable_clusters,
            )
            sparse_done = s
            cam_rel = None
            if sparse_joint is not None:
                c2w = _camera_c2w(model, outputs[-1], h, w, device)
                cam_rel = _cam_rel(prev_c2w, c2w)
                prev_c2w = c2w
            del outputs
            if (
                sparse_stop is not None
                and latent_in is not None
                and sparse_stop.observe(
                    latent_in, state, prefix, s, sparse_cap, device
                )
            ):
                break
            if (
                sparse_joint is not None
                and latent_in is not None
                and sparse_joint.observe(
                    latent_in,
                    state,
                    prefix,
                    s,
                    sparse_cap,
                    device,
                    cam_rel=cam_rel,
                )
            ):
                break
        stop_obj = sparse_stop if sparse_stop is not None else sparse_joint
        sparse_reason = stop_obj.reason if stop_obj is not None else "fixed"
        sparse_trigger = stop_obj.trigger if stop_obj is not None else "fixed"
        sparse_trace = stop_obj.trace if stop_obj is not None else []
        state = _seed_neighbors(full_original, state, ids, prefix, grid[1])
        session.centroids.clear()

    full_reason: str | None = None
    full_trace: list[dict] = []
    replayed = False
    scene: Reconstruction | None = None
    full_stop = (
        _PhaseStop(cutoff, sparse=False)
        if adaptive and gate_mode == "latent"
        else None
    )
    full_joint = (
        _JointGate(cutoff, sparse=False)
        if adaptive and gate_mode == "joint"
        else None
    )
    full_done = 0
    selected_full_step = 0
    latent_in: Tensor | None = None
    pre_by_step: dict[int, tuple] = {}
    torn_streak = 0
    n_reseeds = 0
    last_reseed_at: int | None = None
    outputs: list[Tensor | None] | None = None

    for fstep in range(1, full_cap + 1):
        is_cap = fstep == full_cap
        if (
            full_joint is not None
            and prev_c2w is not None
            and torn_streak >= _JOINT_RESEED_PATIENCE
            and n_reseeds < _JOINT_RESEED_MAX
            and (
                last_reseed_at is None
                or fstep - last_reseed_at >= _JOINT_RESEED_PATIENCE
            )
        ):
            _, peaks, bad_mask = _traj_dev(prev_c2w)
            if peaks:
                state = _reseed_outlier_latents(state, peaks, bad_mask)
                n_reseeds += 1
                last_reseed_at = fstep
        latent_in = state
        if full_joint is not None:
            pre_by_step[fstep] = (
                latent_in,
                session.step,
                {k: v.clone() for k, v in session.centroids.items()},
            )
        if (
            is_cap
            or full_stop is not None
            or (full_joint is not None and fstep >= full_joint.warmup)
        ):
            retained_mode = "dense"
        elif full_joint is not None:
            retained_mode = "camera"
        else:
            retained_mode = "none"
        outputs = None
        outputs, state = _run_pass(
            model,
            full_original,
            state,
            grid,
            retained_mode,
            device,
            None,
            stable_clusters=stable_clusters,
        )
        full_done = fstep

        reason: str | None = None
        best_f = fstep
        if full_joint is not None:
            c2w = _camera_c2w(model, outputs[-1], h, w, device)
            dev_val, _, _ = _traj_dev(c2w)
            cam_rel = _cam_rel(prev_c2w, c2w)
            prev_c2w = c2w
            torn_streak = torn_streak + 1 if dev_val > _JOINT_DEV_MAX else 0
            if fstep >= 2 and full_joint.observe(
                latent_in,
                state,
                prefix,
                fstep,
                full_cap,
                device,
                cam_rel=cam_rel,
                traj_dev=dev_val,
            ):
                reason = full_joint.reason
                best_f = int(full_joint.selected_step)
        elif full_stop is None:
            reason = "fixed" if is_cap else None
        elif fstep >= 2 and full_stop.observe(
            latent_in, state, prefix, fstep, full_cap, device
        ):
            reason = full_stop.reason
        full_trace = (
            full_stop.trace
            if full_stop is not None
            else (full_joint.trace if full_joint is not None else [])
        )
        if reason is None:
            continue

        full_reason = reason
        selected_full_step = best_f
        if best_f != fstep or retained_mode != "dense":
            assert full_joint is not None and best_f in pre_by_step
            r_latent, r_step, r_cents = pre_by_step[best_f]
            replayed = True
            session.step = r_step
            session.centroids.clear()
            session.centroids.update(r_cents)
            outputs, state = _run_pass(
                model,
                full_original,
                r_latent,
                grid,
                "dense",
                device,
                None,
                stable_clusters=stable_clusters,
            )
        assert outputs is not None
        scene = _decode(model, images, outputs, device, sparse_done + best_f)
        del outputs
        break

    if scene is None:
        raise RuntimeError("Full phase did not decode an endpoint.")
    if diagnostics is not None:
        diagnostics.update(
            sparse_steps=sparse_done,
            full_steps=full_done,
            sparse_reason=sparse_reason,
            sparse_trigger=sparse_trigger,
            full_reason=full_reason,
            sparse_trace=sparse_trace,
            full_trace=full_trace,
            replayed_full=replayed,
            full_trigger=(
                full_joint.trigger
                if full_joint is not None
                else (
                    full_stop.trigger if full_stop is not None else full_reason
                )
            ),
            full_executed_steps=full_done,
            selected_full_step=selected_full_step,
            physical_passes=sparse_done + full_done + int(replayed),
            reseed_count=n_reseeds,
            gate_mode=gate_mode,
            stable_clusters=stable_clusters,
        )
    return scene
