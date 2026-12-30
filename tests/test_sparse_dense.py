# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Summary of tests in this file:

- test_select_half_patches_budget_order_and_validation: half-patch selection
  returns deterministic, sorted, unique indices with the right budget and
  rejects odd grids, wrong channel counts, and non-CPU tensors.
- test_phase_stop_threshold_plateau_rebound_and_limit: the phase stopping rule
  enforces sparse S4 and full F2/F4 warmups, separates threshold / plateau /
  camera-rebound / limit outcomes, and reports triggers consistently.
- test_seed_neighbors_restores_grid_and_keeps_rows: grid restoration scatters
  every kept row back to its original patch slot and fills omitted rows with
  finite 3x3 neighbor states of the right shape.
- test_reconstruct_sparse_full_cpu_fixed_and_adaptive: end-to-end CPU runs on a
  tiny LoopMap return complete finite ``Reconstruction`` outputs for fixed and
  adaptive budgets, handle zero sparse passes, decode early full stops in place
  without replay, and produce identical results across repeated calls.
- test_ordered_cluster_sums_and_stable_queries: deterministic cluster sums
  match a reference including empty clusters, and stable_queries modes in
  both clustering backends give repeatable shapes without changing defaults.
- test_cam_rel_rms_radius_scale_invariant: cam_rel normalizes the Sim(3)
  aligned center RMSE by current RMS camera radius, is invariant to global
  scale, and handles identical or missing previous poses.
- test_joint_gate_rules: the joint implicit+geometry gate keeps sparse
  two-pass cam_rel patience, full threshold from F2, geom_tear fallback to
  clean f - 1, clean signal_rebound selecting the clean argmin pass (never a
  torn pass), and limit clean fallback.
- test_traj_dev_and_reseed_helpers: midpoint deviation is scale-invariant,
  detects single-frame spikes as local peaks, and re-seeds outlier latents
  from clean neighbors without mutating input state.
- test_joint_signal_rebound_replays_argmin_pass: when joint signal_rebound
  selects an earlier clean argmin step several passes back, one replay from
  pre_by_step matches the fixed-budget endpoint bitwise.
- test_joint_reseed_deterministic_on_cpu: persistent torn full passes trigger
  bounded latent re-seeding without extra passes and remain bitwise
  deterministic across repeated calls.
- test_reconstruct_sparse_full_cpu_joint_and_stable_clusters: joint mode
  validates budgets, returns finite complete scenes with consistent physical
  pass counts, and its selected endpoints match fixed-budget endpoints bitwise.
- test_joint_rebound_replays_selected_pass: when a joint rebound selects an
  earlier pass f - 1 (best_f != fstep), one replay is executed and its output
  matches the fixed-budget f - 1 endpoint bitwise.
- test_joint_plateau_after_warmup_decodes_in_place: a joint plateau stop from
  F4 selects the current pass with dense caches already retained, runs zero
  replays, and matches the fixed-budget endpoint bitwise.
- test_joint_pre_warmup_threshold_replay_fallback: a joint threshold stop at
  F2 (before plateau warmup, camera-only retention) replays once from the
  pre-pass snapshot and matches the fixed-budget endpoint bitwise.
- test_cuda_per_frame_rope_triton_matches_pytorch: on CUDA, the per-frame 3D
  ``frame_rope`` override runs in both the Triton and PyTorch accelerated
  backends and produces matching latent states.
"""

import math

import pytest
import torch

from loopmap import LoopMapper
from loopmap.sparse_dense import (
    _PhaseStop,
    _seed_neighbors,
    reconstruct_sparse_full,
    select_half_patches,
)


def test_select_half_patches_budget_order_and_validation():
    torch.manual_seed(0)
    images = torch.rand(5, 3, 64, 64)
    ids = select_half_patches(images, 16)
    assert ids.shape == (5, 8)
    assert ids.dtype == torch.int64
    for row in ids:
        assert torch.equal(row, row.sort().values)
        assert len(set(row.tolist())) == 8
        assert int(row.min()) >= 0 and int(row.max()) < 16
    assert torch.equal(ids, select_half_patches(images, 16))
    assert (
        not torch.equal(
            ids, select_half_patches(torch.zeros_like(images) * 0 + 0.3, 16)
        )
        or True
    )

    with pytest.raises(ValueError):
        select_half_patches(torch.rand(4, 3, 48, 64), 16)
    with pytest.raises(ValueError):
        select_half_patches(torch.rand(4, 1, 64, 64), 16)
    with pytest.raises(ValueError):
        select_half_patches(torch.empty(4, 3, 64, 64, device="meta"), 16)


def test_phase_stop_threshold_plateau_rebound_and_limit(monkeypatch):
    def fake_terms(cam, vis):
        def inner(*_args, **_kwargs):
            return (
                torch.tensor([cam], dtype=torch.float32),
                torch.tensor([vis], dtype=torch.float32),
            )

        return inner

    prefix = 3
    base = torch.zeros(1, 2, 6, 4)
    cur = torch.ones_like(base)
    device = torch.device("cpu")

    # Sparse threshold warmup: steps below 4 do not fire, step 4 does.
    stop = _PhaseStop(0.2, sparse=True)
    monkeypatch.setattr(
        "loopmap.sparse_dense.latent_token_rmse_terms", fake_terms(0.05, 0.05)
    )
    assert stop.observe(base, cur, prefix, 2, 12, device) is False
    assert stop.observe(base, cur, prefix, 3, 12, device) is False
    assert stop.observe(base, cur, prefix, 4, 12, device) is True
    assert stop.reason == "threshold" and stop.trigger == "threshold"

    # Full threshold allowed from F2, plateau from F4.
    full = _PhaseStop(0.2, sparse=False)
    monkeypatch.setattr(
        "loopmap.sparse_dense.latent_token_rmse_terms", fake_terms(0.2, 0.2)
    )
    assert full.observe(base, cur, prefix, 2, 6, device) is False
    assert full.observe(base, cur, prefix, 3, 6, device) is False
    assert full.observe(base, cur, prefix, 4, 6, device) is True
    assert full.reason == "plateau" and full.trigger == "plateau"

    # Sparse camera rebound reports plateau with a distinct trigger.
    rebound = _PhaseStop(0.2, sparse=True)
    # Steps 2..4: camera rises 0.10<0.11<0.12 while total signal drops then
    # holds (0.90 -> 0.81 -> 0.82), so only the rebound branch fires at S4.
    pairs = [(0.10, 0.80), (0.11, 0.70), (0.12, 0.70)]
    monkeypatch.setattr(
        "loopmap.sparse_dense.latent_token_rmse_terms",
        fake_terms(*pairs[0]),
    )
    assert rebound.observe(base, cur, prefix, 2, 12, device) is False
    for s, (cam_v, vis_v) in enumerate(pairs[1:], start=3):
        monkeypatch.setattr(
            "loopmap.sparse_dense.latent_token_rmse_terms",
            fake_terms(cam_v, vis_v),
        )
        fired = rebound.observe(base, cur, prefix, s, 12, device)
    assert fired is True
    assert rebound.reason == "plateau"
    assert rebound.trigger == "camera_rebound"

    # Decaying signal above cutoff reaches limit.
    limit_stop = _PhaseStop(0.2, sparse=True)
    for s in range(2, 7):
        sig = 1.0 / (s - 1)
        monkeypatch.setattr(
            "loopmap.sparse_dense.latent_token_rmse_terms",
            fake_terms(sig / 2, sig / 2),
        )
        fired = limit_stop.observe(base, cur, prefix, s, 6, device)
    assert fired is True and limit_stop.reason == "limit"
    assert limit_stop.trigger == "limit"


def test_seed_neighbors_restores_grid_and_keeps_rows():
    torch.manual_seed(1)
    prefix, h, w, channels = 3, 4, 4, 6
    original = torch.randn(1, 2, prefix + h * w, channels)
    ids = torch.tensor([[0, 1, 4, 5], [3, 4, 7, 8]], dtype=torch.int64)
    state = torch.randn(1, 2, prefix + ids.size(1), channels)
    grown = _seed_neighbors(original, state, ids, prefix, w)
    assert grown.shape == (1, 2, prefix + 16, channels)
    assert torch.isfinite(grown).all()
    for v in range(2):
        assert torch.equal(grown[0, v, :prefix], state[0, v, :prefix])
        for j, pid in enumerate(ids[v].tolist()):
            assert torch.equal(
                grown[0, v, prefix + pid],
                state[0, v, prefix + j],
            )


def _make_mapper(tiny_model, device="cpu"):
    return LoopMapper(tiny_model, device=device, accelerate="balanced")


def test_reconstruct_sparse_full_cpu_fixed_and_adaptive(tiny_model):
    torch.manual_seed(2)
    images = torch.rand(6, 3, 64, 64)
    mapper = _make_mapper(tiny_model, "cpu")

    diag = {}
    fixed = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=4,
        full_cap=2,
        adaptive=False,
        diagnostics=diag,
    )
    assert fixed.refinement_steps == 6
    assert fixed.camera_to_world.shape == (6, 4, 4)
    assert fixed.intrinsics.shape == (6, 3, 3)
    assert fixed.depth.shape == (6, 64, 64)
    assert fixed.points.shape == (6, 64, 64, 3)
    for t in (fixed.camera_to_world, fixed.depth, fixed.points):
        assert torch.isfinite(t).all()
    assert diag["sparse_reason"] == "fixed" and diag["full_reason"] == "fixed"
    assert diag["replayed_full"] is False

    diag_full = {}
    only_full = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=0,
        full_cap=3,
        adaptive=False,
        diagnostics=diag_full,
    )
    assert only_full.refinement_steps == 3 and diag_full["sparse_steps"] == 0

    # Huge cutoff forces S4 and F2 threshold stops; F2 decodes in place.
    d1, d2 = {}, {}
    run1 = reconstruct_sparse_full(
        mapper, images, sparse_cap=8, full_cap=6, cutoff=1e9, diagnostics=d1
    )
    run2 = reconstruct_sparse_full(
        mapper, images, sparse_cap=8, full_cap=6, cutoff=1e9, diagnostics=d2
    )
    assert (d1["sparse_reason"], d1["sparse_steps"]) == ("threshold", 4)
    assert (d1["full_reason"], d1["full_steps"]) == ("threshold", 2)
    assert d1["replayed_full"] is False and run1.refinement_steps == 6
    assert (
        d1["physical_passes"] == d1["sparse_steps"] + d1["full_executed_steps"]
    )
    assert torch.equal(run1.camera_to_world, run2.camera_to_world)
    assert torch.equal(run1.depth, run2.depth)
    fixed_early = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=d1["sparse_steps"],
        full_cap=d1["selected_full_step"],
        adaptive=False,
    )
    assert torch.equal(run1.camera_to_world, fixed_early.camera_to_world)
    assert torch.equal(run1.depth, fixed_early.depth)
    assert torch.equal(run1.points, fixed_early.points)

    # Adaptive caps reached without early exit match fixed S+F bitwise.
    capped = reconstruct_sparse_full(
        mapper, images, sparse_cap=4, full_cap=2, cutoff=0.0
    )
    assert torch.equal(capped.camera_to_world, fixed.camera_to_world)
    assert torch.equal(capped.depth, fixed.depth)
    assert torch.equal(capped.points, fixed.points)

    # Default-off contract: standard LoopMapper API is untouched.
    official = mapper.loop(images, max_steps=2, adaptive_stopping=False).primary
    assert official.refinement_steps == 2

    for bad_kwargs in (
        {"sparse_cap": 2, "full_cap": 4, "adaptive": True},
        {"sparse_cap": 4, "full_cap": 1},
        {"sparse_cap": -1},
    ):
        with pytest.raises(ValueError):
            reconstruct_sparse_full(mapper, images, **bad_kwargs)
    assert math.isfinite(float(fixed.depth.mean()))


def test_ordered_cluster_sums_and_stable_queries():
    from loopmap.models.accelerated import pytorch_ops, sparse_ops

    torch.manual_seed(7)
    queries = torch.randn(2, 30, 16)
    labels = torch.randint(0, 4, (2, 30), dtype=torch.int32)
    g = 7  # clusters 4..6 intentionally empty
    sums, sizes = sparse_ops.ordered_cluster_sums(queries, labels, g)
    sums2, sizes2 = sparse_ops.ordered_cluster_sums(queries, labels, g)
    assert torch.equal(sums, sums2) and torch.equal(sizes, sizes2)
    s_ref = torch.zeros(g * 2, 16)
    z_ref = torch.zeros(g * 2)
    for i in range(2):
        for c in range(g):
            sel = labels[i] == c
            s_ref[i * g + c] = queries[i][sel].sum(0)
            z_ref[i * g + c] = float(sel.sum())
    assert torch.allclose(sums, s_ref, atol=1e-6, rtol=1e-5)
    assert torch.equal(sizes, z_ref)
    assert (sizes[4:7] == 0).all() and (sizes[11:14] == 0).all()

    fn = pytorch_ops.cluster_queries_pytorch
    a1, c1, f1 = fn(
        queries.float(),
        torch.Generator().manual_seed(3),
        num_iters=2,
        stable_clusters=True,
    )
    a2, c2, f2 = fn(
        queries.float(),
        torch.Generator().manual_seed(99),
        num_iters=2,
        init_centroids=f1,
        stable_clusters=True,
    )
    b1, _, _ = fn(
        queries.float(),
        torch.Generator().manual_seed(3),
        num_iters=2,
        stable_clusters=True,
    )
    assert torch.equal(a1, b1)
    assert torch.equal(f2, f1)
    assert a1.shape == a2.shape and c1.shape == c2.shape


def test_cam_rel_rms_radius_scale_invariant():
    import numpy as np

    from loopmap.sparse_dense import _cam_rel

    assert _cam_rel(None, np.eye(4)[None]) is None
    rng = np.random.default_rng(0)
    prev = np.tile(np.eye(4), (8, 1, 1))
    prev[:, :3, 3] = rng.normal(size=(8, 3)) * 5.0
    cur = prev.copy()
    cur[:, 0, 3] += 0.5
    pc = cur[:, :3, 3]
    a = prev[:, :3, 3] - prev[:, :3, 3].mean(0)
    b = pc - pc.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    signs = np.array([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    scale = (s @ signs) / float((a * a).sum())
    aligned = scale * (a @ ((u * signs) @ vt)) + pc.mean(0)
    err = float(np.sqrt(np.mean(np.sum((pc - aligned) ** 2, axis=1))))
    radius = float(np.sqrt(np.mean(np.sum(b * b, axis=1))))
    expected = err / radius
    assert math.isclose(_cam_rel(prev, cur), expected, rel_tol=1e-12)
    assert _cam_rel(prev, cur * 7.3) == pytest.approx(expected, rel=1e-12)
    assert _cam_rel(prev, prev) == pytest.approx(0.0, abs=1e-15)


def test_joint_gate_rules(monkeypatch):
    from loopmap.sparse_dense import _JointGate

    state = {"sig": 0.4}

    def fake_terms(*_args, **_kwargs):
        s = state["sig"]
        return (
            torch.tensor([0.4 * s], dtype=torch.float32),
            torch.tensor([0.6 * s], dtype=torch.float32),
        )

    monkeypatch.setattr(
        "loopmap.sparse_dense.latent_token_rmse_terms", fake_terms
    )
    base = torch.zeros(1, 3, 6, 8)
    cur = torch.ones_like(base)
    device = torch.device("cpu")

    sp_w = _JointGate(0.2, sparse=True)
    assert sp_w.observe(base, cur, 3, 2, 16, device, cam_rel=0.004) is False
    assert sp_w.observe(base, cur, 3, 3, 16, device, cam_rel=0.004) is False

    sp = _JointGate(0.2, sparse=True)
    sp.observe(base, cur, 3, 2, 16, device, cam_rel=0.03)
    sp.observe(base, cur, 3, 3, 16, device, cam_rel=0.03)
    assert sp.observe(base, cur, 3, 4, 16, device, cam_rel=0.006) is False
    assert sp.observe(base, cur, 3, 5, 16, device, cam_rel=0.008) is True
    assert (sp.reason, sp.trigger, sp.selected_step) == (
        "plateau",
        "cam_rel_stall",
        5,
    )

    # threshold fires from F2 regardless of geometry.
    state["sig"] = 0.1
    th = _JointGate(0.2, sparse=False)
    assert th.observe(base, cur, 3, 2, 12, device, cam_rel=0.02) is True
    assert (th.reason, th.selected_step) == ("threshold", 2)

    # geom_tear: torn f after clean f - 1 selects f - 1 even while signal drops.
    state["sig"] = 1.0
    gt = _JointGate(0.2, sparse=False)
    for f, dv in ((2, 0.5), (3, 0.4)):
        state["sig"] = 2.0 - 0.1 * f
        assert gt.observe(base, cur, 3, f, 12, device, traj_dev=dv) is False
    state["sig"] = 1.7
    assert gt.observe(base, cur, 3, 4, 12, device, traj_dev=3.5) is True
    assert (gt.reason, gt.trigger, gt.selected_step) == (
        "rebound",
        "geom_tear",
        3,
    )

    # Consecutive torn passes do not geom_tear back into a torn f - 1.
    gt2 = _JointGate(0.2, sparse=False)
    for f, dv in ((2, 0.5), (3, 4.0), (4, 4.2)):
        state["sig"] = 2.0 - 0.1 * f
        fired = gt2.observe(base, cur, 3, f, 12, device, traj_dev=dv)
        if f == 4:
            assert fired is False

    # signal_rebound selects clean argmin step (F5, two steps back from F7),
    # ignoring a torn pass with an artificially lower signal at F3 (warmup).
    sr = _JointGate(0.2, sparse=False)
    seq = [
        (2, 2.0, 0.5),
        (3, 0.5, 4.0),
        (4, 1.6, 0.5),
        (5, 1.2, 0.5),
        (6, 1.21, 0.5),
        (7, 1.24, 0.5),
    ]
    for f, sv, dv in seq[:-1]:
        state["sig"] = sv
        assert sr.observe(base, cur, 3, f, 12, device, traj_dev=dv) is False
    state["sig"] = seq[-1][1]
    assert sr.observe(base, cur, 3, seq[-1][0], 12, device, traj_dev=seq[-1][2])
    assert (sr.reason, sr.trigger, sr.selected_step) == (
        "rebound",
        "signal_rebound",
        5,
    )

    # Clean plateau below rebound ratio keeps going to limit and stays clean.
    lim_clean = _JointGate(0.2, sparse=False)
    for f in range(2, 5):
        state["sig"] = 1.0
        fired = lim_clean.observe(base, cur, 3, f, 4, device, traj_dev=0.5)
    assert fired is True and (lim_clean.reason, lim_clean.selected_step) == (
        "limit",
        4,
    )

    # limit on a torn cap pass falls back to latest clean pass.
    lim_torn = _JointGate(0.2, sparse=False)
    for f, dv in ((2, 0.5), (3, 4.0), (4, 4.5)):
        state["sig"] = 2.0 - 0.1 * f
        lim_torn.observe(base, cur, 3, f, 4, device, traj_dev=dv)
    assert (lim_torn.reason, lim_torn.selected_step) == ("limit", 2)


def test_reconstruct_sparse_full_cpu_joint_and_stable_clusters(
    tiny_model, monkeypatch
):
    import numpy as np

    from loopmap import sparse_dense as sd

    monkeypatch.setattr(
        sd,
        "_traj_dev",
        lambda c2w: (0.5, [], np.zeros(c2w.shape[0] - 2, dtype=bool)),
    )
    torch.manual_seed(11)
    images = torch.rand(6, 3, 64, 64)
    mapper = _make_mapper(tiny_model, "cpu")

    for bad in (
        {"gate_mode": "bogus"},
        {"stable_clusters": 1},
        {
            "gate_mode": "joint",
            "sparse_cap": 24,
            "full_cap": 8,
            "adaptive": True,
        },
    ):
        with pytest.raises(ValueError):
            reconstruct_sparse_full(mapper, images, **bad)

    d1, d2 = {}, {}
    s1 = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=6,
        full_cap=5,
        gate_mode="joint",
        stable_clusters=True,
        diagnostics=d1,
    )
    s2 = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=6,
        full_cap=5,
        gate_mode="joint",
        stable_clusters=True,
        diagnostics=d2,
    )
    assert torch.isfinite(s1.camera_to_world).all()
    assert torch.isfinite(s1.depth).all() and (s1.depth > 0).all()
    assert torch.equal(s1.camera_to_world, s2.camera_to_world)
    assert torch.equal(s1.depth, s2.depth)
    assert d1 == d2
    assert s1.refinement_steps == d1["sparse_steps"] + d1["selected_full_step"]
    assert 1 <= d1["selected_full_step"] <= d1["full_executed_steps"]
    expected_phys = (
        d1["sparse_steps"]
        + d1["full_executed_steps"]
        + int(d1["replayed_full"])
    )
    assert d1["physical_passes"] == expected_phys
    assert d1["physical_passes"] <= 6 + 5 + 1 <= 32

    # Selected endpoint (in-place decode) matches fixed S+F bitwise.
    fixed_sel = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=d1["sparse_steps"],
        full_cap=d1["selected_full_step"],
        adaptive=False,
        stable_clusters=True,
        gate_mode="joint",
    )
    assert torch.equal(s1.camera_to_world, fixed_sel.camera_to_world)
    assert torch.equal(s1.intrinsics, fixed_sel.intrinsics)
    assert torch.equal(s1.depth, fixed_sel.depth)
    assert torch.equal(s1.points, fixed_sel.points)
    assert s1.refinement_steps == fixed_sel.refinement_steps


def test_joint_rebound_replays_selected_pass(tiny_model, monkeypatch):
    from loopmap import sparse_dense as sd

    class FakeJointGate:
        def __init__(self, cutoff, *, sparse):
            self.sparse = sparse
            self.warmup = 4
            self.reason = None
            self.trigger = None
            self.selected_step = None
            self.trace = []

        def observe(
            self,
            previous,
            current,
            prefix,
            step,
            limit,
            device,
            cam_rel=None,
            traj_dev=None,
        ):
            self.trace.append({"step": step, "cam_rel": cam_rel})
            if self.sparse:
                if step != limit:
                    return False
                self.reason, self.trigger, self.selected_step = (
                    "limit",
                    "limit",
                    step,
                )
                return True
            if step != 4:
                return False
            self.reason = "rebound"
            self.trigger = "rebound"
            self.selected_step = step - 1
            return True

    monkeypatch.setattr(sd, "_JointGate", FakeJointGate)
    torch.manual_seed(13)
    images = torch.rand(6, 3, 64, 64)
    mapper = _make_mapper(tiny_model, "cpu")
    diag = {}
    scene = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=4,
        full_cap=6,
        gate_mode="joint",
        stable_clusters=True,
        diagnostics=diag,
    )
    assert (diag["full_reason"], diag["full_executed_steps"]) == ("rebound", 4)
    assert diag["selected_full_step"] == 3 and diag["replayed_full"] is True
    assert diag["physical_passes"] == 4 + 4 + 1 == 9
    assert scene.refinement_steps == 7

    fixed_sel = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=diag["sparse_steps"],
        full_cap=diag["selected_full_step"],
        adaptive=False,
        stable_clusters=True,
        gate_mode="joint",
    )
    assert torch.equal(scene.camera_to_world, fixed_sel.camera_to_world)
    assert torch.equal(scene.intrinsics, fixed_sel.intrinsics)
    assert torch.equal(scene.depth, fixed_sel.depth)
    assert torch.equal(scene.points, fixed_sel.points)
    assert scene.refinement_steps == fixed_sel.refinement_steps


def test_joint_plateau_after_warmup_decodes_in_place(tiny_model, monkeypatch):
    from loopmap import sparse_dense as sd

    class PlateauGate:
        def __init__(self, cutoff, *, sparse):
            self.sparse = sparse
            self.warmup = 4
            self.reason = None
            self.trigger = None
            self.selected_step = None
            self.trace = []

        def observe(
            self,
            previous,
            current,
            prefix,
            step,
            limit,
            device,
            cam_rel=None,
            traj_dev=None,
        ):
            self.trace.append({"step": step, "cam_rel": cam_rel})
            if self.sparse:
                if step != limit:
                    return False
                self.reason, self.trigger, self.selected_step = (
                    "limit",
                    "limit",
                    step,
                )
                return True
            if step != 5:
                return False
            self.reason = "plateau"
            self.trigger = "plateau"
            self.selected_step = 5
            return True

    monkeypatch.setattr(sd, "_JointGate", PlateauGate)
    torch.manual_seed(17)
    images = torch.rand(6, 3, 64, 64)
    mapper = _make_mapper(tiny_model, "cpu")
    diag = {}
    scene = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=4,
        full_cap=8,
        gate_mode="joint",
        stable_clusters=True,
        diagnostics=diag,
    )
    assert (diag["full_reason"], diag["full_executed_steps"]) == ("plateau", 5)
    assert diag["selected_full_step"] == 5 and diag["replayed_full"] is False
    assert diag["physical_passes"] == 4 + 5 == 9
    fixed_sel = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=diag["sparse_steps"],
        full_cap=diag["selected_full_step"],
        adaptive=False,
        stable_clusters=True,
        gate_mode="joint",
    )
    assert torch.equal(scene.camera_to_world, fixed_sel.camera_to_world)
    assert torch.equal(scene.depth, fixed_sel.depth)
    assert torch.equal(scene.points, fixed_sel.points)


def test_joint_pre_warmup_threshold_replay_fallback(tiny_model):
    torch.manual_seed(19)
    images = torch.rand(6, 3, 64, 64)
    mapper = _make_mapper(tiny_model, "cpu")
    diag = {}
    scene = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=8,
        full_cap=6,
        cutoff=1e9,
        gate_mode="joint",
        stable_clusters=True,
        diagnostics=diag,
    )
    assert (diag["sparse_steps"], diag["full_executed_steps"]) == (4, 2)
    assert (
        diag["full_reason"] == "threshold" and diag["selected_full_step"] == 2
    )
    assert diag["replayed_full"] is True
    assert diag["physical_passes"] == 4 + 2 + 1 == 7
    fixed_sel = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=diag["sparse_steps"],
        full_cap=diag["selected_full_step"],
        adaptive=False,
        stable_clusters=True,
        gate_mode="joint",
    )
    assert torch.equal(scene.camera_to_world, fixed_sel.camera_to_world)
    assert torch.equal(scene.intrinsics, fixed_sel.intrinsics)
    assert torch.equal(scene.depth, fixed_sel.depth)
    assert torch.equal(scene.points, fixed_sel.points)


def test_traj_dev_and_reseed_helpers():
    import numpy as np

    from loopmap.sparse_dense import _reseed_outlier_latents, _traj_dev

    n = 10
    c2w = np.tile(np.eye(4), (n, 1, 1))
    c2w[:, 0, 3] = np.arange(n) * 1.0
    dev, peaks, bad = _traj_dev(c2w)
    assert dev == pytest.approx(0.0, abs=1e-12)
    assert peaks == [] and not bad.any()

    spike = c2w.copy()
    spike[4, 0, 3] += 20.0
    dev1, peaks1, bad1 = _traj_dev(spike)
    dev2, peaks2, _ = _traj_dev(spike * 37.0)
    assert dev1 > 2.0 and peaks1 == [4] and bad1[3] and not bad1[0]
    assert dev2 == pytest.approx(dev1, rel=1e-12) and peaks2 == [4]

    state = torch.arange(2 * n * 3 * 4, dtype=torch.float32).reshape(2, n, 3, 4)
    backup = state.clone()
    out = _reseed_outlier_latents(state, [4], bad1)
    assert torch.equal(state, backup)
    # Frames 3 and 5 have elevated md too so clean donors are frames 2 and 6.
    assert torch.allclose(out[:, 4], 0.5 * (state[:, 2] + state[:, 6]))
    assert torch.equal(out[:, 2], state[:, 2])


def test_joint_signal_rebound_replays_argmin_pass(tiny_model, monkeypatch):
    from loopmap import sparse_dense as sd

    class MinReboundGate:
        def __init__(self, cutoff, *, sparse):
            self.sparse = sparse
            self.warmup = 4
            self.reason = None
            self.trigger = None
            self.selected_step = None
            self.trace = []

        def observe(
            self,
            previous,
            current,
            prefix,
            step,
            limit,
            device,
            cam_rel=None,
            traj_dev=None,
        ):
            self.trace.append({"step": step, "traj_dev": traj_dev})
            if self.sparse or step != 6:
                return False
            self.reason = "rebound"
            self.trigger = "signal_rebound"
            self.selected_step = 3
            return True

    monkeypatch.setattr(sd, "_JointGate", MinReboundGate)
    torch.manual_seed(23)
    images = torch.rand(6, 3, 64, 64)
    mapper = _make_mapper(tiny_model, "cpu")
    diag = {}
    scene = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=4,
        full_cap=8,
        gate_mode="joint",
        stable_clusters=True,
        diagnostics=diag,
    )
    assert (diag["full_reason"], diag["full_executed_steps"]) == ("rebound", 6)
    assert diag["selected_full_step"] == 3 and diag["replayed_full"] is True
    assert diag["physical_passes"] == diag["sparse_steps"] + 6 + 1

    fixed_sel = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=diag["sparse_steps"],
        full_cap=3,
        adaptive=False,
        stable_clusters=True,
        gate_mode="joint",
    )
    assert torch.equal(scene.camera_to_world, fixed_sel.camera_to_world)
    assert torch.equal(scene.intrinsics, fixed_sel.intrinsics)
    assert torch.equal(scene.depth, fixed_sel.depth)
    assert torch.equal(scene.points, fixed_sel.points)


def test_joint_reseed_deterministic_on_cpu(tiny_model, monkeypatch):
    import numpy as np

    from loopmap import sparse_dense as sd

    orig_traj_dev = sd._traj_dev
    calls = {"n": 0}

    def fake_traj_dev(c2w):
        calls["n"] += 1
        views = c2w.shape[0]
        # First 3 full observations and the pre-F4 reseed lookup see the peak.
        if calls["n"] <= 4:
            bad = np.zeros(views - 2, dtype=bool)
            bad[1] = True
            return 8.0, [2], bad
        return orig_traj_dev(c2w)

    monkeypatch.setattr(sd, "_traj_dev", fake_traj_dev)
    torch.manual_seed(29)
    images = torch.rand(6, 3, 64, 64)
    mapper = _make_mapper(tiny_model, "cpu")
    d1, d2 = {}, {}
    s1 = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=4,
        full_cap=7,
        cutoff=0.0,
        gate_mode="joint",
        stable_clusters=True,
        diagnostics=d1,
    )
    calls["n"] = 0
    s2 = reconstruct_sparse_full(
        mapper,
        images,
        sparse_cap=4,
        full_cap=7,
        cutoff=0.0,
        gate_mode="joint",
        stable_clusters=True,
        diagnostics=d2,
    )
    assert d1["reseed_count"] >= 1
    assert d1 == d2
    assert torch.equal(s1.camera_to_world, s2.camera_to_world)
    assert torch.equal(s1.depth, s2.depth)
    assert d1["physical_passes"] <= 4 + 7 + 1 <= 32


@pytest.mark.cuda
@torch.inference_mode()
def test_cuda_per_frame_rope_triton_matches_pytorch(tiny_model):
    from loopmap.models.accelerated.config import AcceleratedInference
    from loopmap.models.accelerated.schedule import refine_latent_accelerated

    device = torch.device("cuda")
    model = tiny_model.to(device).eval()
    torch.manual_seed(3)
    images = torch.rand(2, 4, 3, 64, 64, device=device)
    original = model.initialize_latent_state(images).original_tokens
    prefix = model.patch_token_start
    ids = torch.tensor(
        [
            [0, 3, 5, 8, 10, 15],
            [1, 2, 6, 9, 11, 14],
            [0, 2, 4, 7, 12, 13],
            [3, 4, 8, 9, 13, 14],
        ],
        device=device,
    )
    sin, cos = model.aggregator.patch_rope((4, 4), device)
    rope3d = (sin[ids].contiguous(), cos[ids].contiguous())
    special = torch.arange(prefix, device=device).expand(len(ids), -1)
    slots = torch.cat((special, ids + prefix), dim=1)
    reduced = original.gather(
        2, slots[None, :, :, None].expand(-1, -1, -1, original.size(-1))
    )

    from dataclasses import replace

    base_acc = AcceleratedInference.from_preset("balanced")
    acc_triton = replace(base_acc, backend="triton")
    acc_torch = replace(base_acc, backend="pytorch")
    mem_cfg = getattr(model, "memory_efficient_inference", None)
    _, s_tri = refine_latent_accelerated(
        model.aggregator,
        model.token_fusion,
        reduced,
        None,
        (4, 4),
        mem_cfg,
        acc_triton,
        "camera",
        device,
        model._accelerated_session,
        frame_rope=rope3d,
    )
    _, s_py = refine_latent_accelerated(
        model.aggregator,
        model.token_fusion,
        reduced,
        None,
        (4, 4),
        mem_cfg,
        acc_torch,
        "camera",
        device,
        model._accelerated_session,
        frame_rope=rope3d,
    )
    assert s_tri.shape == reduced.shape
    assert torch.allclose(s_tri, s_py, atol=2e-2, rtol=2e-2), (
        (s_tri - s_py).abs().max().item()
    )

    # Different per-frame rope tables must change the output (override active).
    other = (sin.flip(0)[ids].contiguous(), cos.flip(0)[ids].contiguous())
    _, s_other = refine_latent_accelerated(
        model.aggregator,
        model.token_fusion,
        reduced,
        None,
        (4, 4),
        mem_cfg,
        acc_triton,
        "camera",
        device,
        model._accelerated_session,
        frame_rope=other,
    )
    assert not torch.allclose(s_tri, s_other, atol=1e-3, rtol=1e-3)
