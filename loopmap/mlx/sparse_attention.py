# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""ASAP3R-style clustered importance-sampled global attention in MLX."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import mlx.core as mx
import numpy as np


@lru_cache(maxsize=1)
def mlx_gather_stream() -> mx.Stream:
    """Return ``mx.gpu`` when Metal gather JIT is available, else ``mx.cpu``."""
    try:
        probe = mx.take(
            mx.zeros((4, 4), dtype=mx.float32),
            mx.array([0, 1], dtype=mx.int32),
            axis=0,
            stream=mx.gpu,
        )
        mx.eval(probe)
        return mx.gpu
    except Exception:
        return mx.cpu


LOG2E = 1.4426950408889634
MIN_DIVISOR = 1e-30
MASKED_MAX = -1e30
QUERIES_PER_CLUSTER = 164
MAX_CLUSTERS = 800
MIN_CLUSTER_SIZE = 2
MIN_BUDGET = 2
KMEANS_ITERATIONS = 4
SEEDING_ROUNDS = 4
SEEDING_POOL_PER_CLUSTER = 64
SUBSAMPLE_SIZE = 4096
START_MARGIN = 1e-6
GUMBEL_MARGIN = 1e-6
PROBABILITY_BITS = 24
PROBABILITY_ONE = float(1 << PROBABILITY_BITS)
FRACTION_MASK = (1 << PROBABILITY_BITS) - 1
SAFETY_SLOTS = 2
MIN_REMAINING_BUDGET = 1.0
MAX_STEP_SCALE = 2.0**60
SAMPLED_KEY_ALIGN = 128

_SCORE_BUDGET_ELEMS = 8_000_000
_ATTEND_SCORE_BUDGET_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class MLXSparseAttentionPlan:
    key_index: mx.array  # (H*G, max_keys) int32
    log_weight: mx.array  # (H*G, max_keys) float32
    key_count: mx.array  # (H*G,) int32
    mass_gap: mx.array  # (H*G,) float32
    value_gap: mx.array  # (H*G, D) float32
    sample_mass: mx.array  # (H*G,) float32
    assignment: mx.array  # (H, N) int32
    num_clusters: int
    max_keys: int


def count_query_clusters(num_queries: int) -> int:
    return max(
        1,
        min(
            MAX_CLUSTERS,
            round(num_queries / QUERIES_PER_CLUSTER),
            num_queries // MIN_CLUSTER_SIZE,
        ),
    )


def order_candidate_and_special_indices(
    num_tokens: int, tokens_per_view: int, num_special: int
) -> tuple[mx.array, int]:
    """Return gather indices placing patch tokens before special tokens."""
    token_ids = np.arange(num_tokens, dtype=np.int32)
    is_special = (token_ids % tokens_per_view) < num_special
    order = np.concatenate([token_ids[~is_special], token_ids[is_special]])
    return mx.array(order, dtype=mx.int32), int((~is_special).sum())


def _assign_to_centroids_mlx(
    queries: mx.array,
    centroids: mx.array,
    *,
    has_sums: bool,
    need_assignment: bool,
    need_best: bool,
) -> tuple[mx.array | None, mx.array | None, mx.array | None, mx.array | None]:
    num_heads, num_queries, head_dim = queries.shape
    num_clusters = centroids.shape[1]
    compute_dtype = queries.dtype

    c_cast = centroids.astype(compute_dtype)
    c_t = mx.transpose(c_cast, (0, 2, 1))  # (H, D, G)
    half_norms = 0.5 * mx.sum(mx.square(c_cast.astype(mx.float32)), axis=-1)

    q_chunk = max(
        256,
        min(4096, _SCORE_BUDGET_ELEMS // max(1, num_heads * num_clusters)),
    )
    assign_chunks: list[mx.array] = []
    best_chunks: list[mx.array] = []
    sums = (
        mx.zeros((num_heads * num_clusters, head_dim), dtype=mx.float32)
        if has_sums
        else None
    )
    sizes = (
        mx.zeros((num_heads * num_clusters,), dtype=mx.float32)
        if has_sums
        else None
    )
    head_offsets = (mx.arange(num_heads, dtype=mx.int32) * num_clusters)[
        :, None
    ]

    g_stream = mlx_gather_stream()
    for start in range(0, num_queries, q_chunk):
        stop = min(start + q_chunk, num_queries)
        q_blk = queries[:, start:stop]  # (H, Q_c, D)
        scores = (q_blk @ c_t).astype(mx.float32) - half_norms[:, None, :]
        blk_idx = mx.argmax(scores, axis=-1).astype(mx.int32)
        if need_assignment:
            assign_chunks.append(blk_idx)
        if need_best:
            best_chunks.append(mx.max(scores, axis=-1))
        if has_sums:
            assert sums is not None and sizes is not None
            flat_dest = (head_offsets + blk_idx).reshape(-1)
            q_rows = q_blk.reshape(-1, head_dim).astype(mx.float32)
            if g_stream == mx.gpu:
                sums = sums.at[flat_dest].add(q_rows)
                sizes = sizes.at[flat_dest].add(
                    mx.ones((flat_dest.shape[0],), dtype=mx.float32)
                )
            else:
                mx.eval(flat_dest, q_rows, sums, sizes)
                dest_np = np.asarray(flat_dest)
                q_np = np.asarray(q_rows, dtype=np.float32)
                sums_np = np.asarray(sums, dtype=np.float32).copy()
                sizes_np = np.asarray(sizes, dtype=np.float32).copy()
                np.add.at(sums_np, dest_np, q_np)
                np.add.at(sizes_np, dest_np, 1.0)
                sums = mx.array(sums_np)
                sizes = mx.array(sizes_np)

    assignment = (
        mx.concatenate(assign_chunks, axis=1) if need_assignment else None
    )
    best = mx.concatenate(best_chunks, axis=1) if need_best else None
    return assignment, best, sums, sizes


def _seed_centroids_d2_mlx(
    queries: mx.array, num_clusters: int, rng: np.random.Generator
) -> mx.array:
    num_heads, num_queries, head_dim = queries.shape
    pool_size = min(num_queries, SEEDING_POOL_PER_CLUSTER * num_clusters)
    pool_idx = mx.array(
        rng.permutation(num_queries)[:pool_size].astype(np.int32)
    )
    g_stream = mlx_gather_stream()
    pool = mx.take(queries, pool_idx, axis=1, stream=g_stream)
    rounds = min(SEEDING_ROUNDS, num_clusters)
    batch_sizes = [
        num_clusters // rounds + (idx < num_clusters % rounds)
        for idx in range(rounds)
    ]
    seeds = pool[:, : batch_sizes[0]].astype(mx.float32)
    sq_norm = mx.sum(mx.square(pool.astype(mx.float32)), axis=-1)
    for batch_size in batch_sizes[1:]:
        _, best, _, _ = _assign_to_centroids_mlx(
            pool,
            seeds,
            has_sums=False,
            need_assignment=False,
            need_best=True,
        )
        assert best is not None
        sq_dist = mx.maximum(sq_norm - 2.0 * best, MIN_DIVISOR)
        uniform = mx.array(
            np.clip(
                rng.random((num_heads, pool_size)),
                MIN_DIVISOR,
                1.0 - GUMBEL_MARGIN,
            ).astype(np.float32)
        )
        gumbel_score = mx.log(sq_dist) - mx.log(-mx.log(uniform))
        drawn = mx.argpartition(
            -gumbel_score, kth=batch_size - 1, axis=-1, stream=g_stream
        )[:, :batch_size]
        gathered = mx.take_along_axis(
            pool.astype(mx.float32), drawn[:, :, None], axis=1, stream=g_stream
        )
        seeds = mx.concatenate([seeds, gathered], axis=1)
    return seeds


def cluster_queries_mlx(
    queries: mx.array,
    rng: np.random.Generator,
    *,
    init_centroids: mx.array | None = None,
    num_iters: int = KMEANS_ITERATIONS,
) -> tuple[mx.array, mx.array, mx.array]:
    num_heads, num_queries, head_dim = queries.shape
    target_g = count_query_clusters(num_queries)
    if init_centroids is not None and init_centroids.shape == (
        num_heads,
        target_g,
        head_dim,
    ):
        centroids = init_centroids
    else:
        centroids = _seed_centroids_d2_mlx(queries, target_g, rng)

    assignment: mx.array | None = None
    iters = max(1, num_iters)
    for step_idx in range(iters):
        assignment, _, sums, sizes = _assign_to_centroids_mlx(
            queries,
            centroids,
            has_sums=True,
            need_assignment=(step_idx == iters - 1),
            need_best=False,
        )
        assert sums is not None and sizes is not None
        is_filled = sizes[:, None] > 0.0
        centroids = mx.where(
            is_filled,
            sums / mx.maximum(sizes, 1.0)[:, None],
            centroids.reshape(-1, head_dim),
        ).reshape(num_heads, target_g, head_dim)
        mx.eval(centroids)
    assert assignment is not None
    centroids_cast = centroids.astype(queries.dtype)
    return assignment, centroids_cast, centroids


def _estimate_waterfill_threshold_mlx(
    centroids_3d: mx.array,
    keys_sub: mx.array,
    num_candidates: int,
    budget: int,
) -> mx.array:
    num_heads, num_clusters, head_dim = centroids_3d.shape
    scores = (
        (centroids_3d @ mx.transpose(keys_sub, (0, 2, 1))).astype(mx.float32)
        * (head_dim**-0.5)
    ).reshape(num_heads * num_clusters, -1)
    mx.eval(scores)
    scores_np = np.asarray(scores, dtype=np.float32)
    sub_n = scores_np.shape[1]
    sampled_budget = budget * sub_n / num_candidates
    n_cert = max(1, int(math.ceil(sampled_budget)))
    part_idx = np.argpartition(
        -scores_np, kth=min(n_cert - 1, sub_n - 1), axis=1
    )[:, :n_cert]
    top_vals = np.take_along_axis(scores_np, part_idx, axis=1)
    order = np.argsort(-top_vals, axis=1)
    top_sorted = np.take_along_axis(top_vals, order, axis=1)
    top_idx = np.take_along_axis(part_idx, order, axis=1)

    masked = scores_np.copy()
    rows_ar = np.arange(masked.shape[0])[:, None]
    masked[rows_ar, top_idx] = -np.inf
    max_rest = np.max(masked, axis=1, keepdims=True)
    finite_rest = np.isfinite(max_rest)
    safe_max = np.where(finite_rest, max_rest, 0.0)
    sum_rest = np.sum(np.exp(masked - safe_max), axis=1, keepdims=True)
    log_rest = np.where(
        finite_rest,
        safe_max + np.log(sum_rest + 1e-38),
        -np.inf,
    )

    # Suffix logsumexp of top_sorted
    rev = top_sorted[:, ::-1]
    log_top_suffix = np.empty_like(rev)
    acc = np.full((rev.shape[0],), -np.inf, dtype=np.float32)
    for j in range(rev.shape[1]):
        acc = np.logaddexp(acc, rev[:, j])
        log_top_suffix[:, j] = acc
    log_top_suffix = log_top_suffix[:, ::-1]

    log_tail = np.logaddexp(log_rest, log_top_suffix)
    certain = np.arange(n_cert, dtype=np.float32)[None, :]
    thresholds = log_tail - np.log(np.maximum(sampled_budget - certain, 1e-12))
    is_fitting = top_sorted < thresholds
    is_fitting[:, -1] = True
    first_fit = np.argmax(is_fitting, axis=1)
    tau = thresholds[np.arange(thresholds.shape[0]), first_fit]
    return mx.array(tau.astype(np.float32))


def build_sparse_plan_mlx(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    budget_fraction: float,
    num_candidates: int,
    seed: int,
    *,
    init_centroids: mx.array | None = None,
    kmeans_iters: int = KMEANS_ITERATIONS,
    min_sampled_keys: int = MIN_BUDGET,
) -> tuple[MLXSparseAttentionPlan, mx.array]:
    """Create a sampled-key plan in MLX with Horvitz-Thompson correction."""
    rng = np.random.default_rng(seed)
    assignment, centroids_cast, centroids_fp32 = cluster_queries_mlx(
        queries,
        rng,
        init_centroids=init_centroids,
        num_iters=kmeans_iters,
    )
    num_heads, _, head_dim = keys.shape
    num_clusters = centroids_cast.shape[1]
    rows = num_heads * num_clusters
    scale = head_dim**-0.5

    budget = min(
        num_candidates,
        max(
            MIN_BUDGET,
            min_sampled_keys,
            int(round(budget_fraction * num_candidates)),
        ),
    )

    g_stream = mlx_gather_stream()
    sub_size = min(num_candidates, SUBSAMPLE_SIZE)
    sub_idx = mx.array(
        rng.permutation(num_candidates)[:sub_size].astype(np.int32)
    )
    start_tau = _estimate_waterfill_threshold_mlx(
        centroids_cast,
        mx.take(keys, sub_idx, axis=1, stream=g_stream),
        num_candidates,
        budget,
    )
    start_tau_3d = start_tau.reshape(num_heads, num_clusters, 1)

    k_chunk = max(
        256,
        min(4096, _SCORE_BUDGET_ELEMS // max(1, num_heads * num_clusters)),
    )

    certain = mx.zeros((num_heads, num_clusters), dtype=mx.float32)
    tail = mx.zeros_like(certain)
    for start in range(0, num_candidates, k_chunk):
        stop = min(start + k_chunk, num_candidates)
        k_blk = keys[:, start:stop]
        scores = (centroids_cast @ mx.transpose(k_blk, (0, 2, 1))).astype(
            mx.float32
        ) * scale
        pi = mx.minimum(mx.exp(scores - start_tau_3d), 1.0)
        certain = certain + mx.sum((pi >= 1.0).astype(mx.float32), axis=-1)
        tail = tail + mx.sum(mx.where(pi < 1.0, pi, 0.0), axis=-1)
    mx.eval(certain, tail)

    certain_flat = certain.reshape(rows)
    tail_flat = tail.reshape(rows)
    step_scale = mx.minimum(
        mx.maximum(budget - certain_flat, MIN_REMAINING_BUDGET)
        / mx.maximum(tail_flat, MIN_DIVISOR),
        MAX_STEP_SCALE,
    )
    threshold = start_tau - mx.log(step_scale)
    threshold_3d = threshold.reshape(num_heads, num_clusters, 1)
    expected = mx.floor(certain_flat + step_scale * tail_flat) + (
        SAFETY_SLOTS + 4
    )
    mx.eval(threshold, expected)
    max_keys = max(
        SAMPLED_KEY_ALIGN,
        int(math.ceil(float(mx.max(expected)) / SAMPLED_KEY_ALIGN))
        * SAMPLED_KEY_ALIGN,
    )

    # Pass 2: systematic sampling + Horvitz-Thompson tail terms.
    start_offset = np.clip(
        rng.random((rows,)), START_MARGIN, 1.0 - START_MARGIN
    )
    start_fixed_np = (start_offset * PROBABILITY_ONE).astype(np.int64)
    fraction_np = np.zeros((rows,), dtype=np.int64)
    write_pos_np = np.zeros((rows,), dtype=np.int32)
    key_index_np = np.zeros((rows, max_keys), dtype=np.int32)
    log_weight_np = np.full((rows, max_keys), -np.inf, dtype=np.float32)

    mass_gap = mx.zeros((rows,), dtype=mx.float32)
    sample_mass = mx.zeros((rows,), dtype=mx.float32)
    value_gap = mx.zeros((num_heads, num_clusters, head_dim), dtype=mx.float32)

    for start in range(0, num_candidates, k_chunk):
        stop = min(start + k_chunk, num_candidates)
        k_blk = keys[:, start:stop]
        v_blk = values[:, start:stop]
        scores = (centroids_cast @ mx.transpose(k_blk, (0, 2, 1))).astype(
            mx.float32
        ) * scale
        pi_3d = mx.minimum(mx.exp(scores - threshold_3d), 1.0)
        mx.eval(pi_3d)
        pi_np = np.asarray(pi_3d, dtype=np.float32).reshape(rows, stop - start)

        pi_fixed = (pi_np * PROBABILITY_ONE + 0.5).astype(np.int64)
        shifted = (
            fraction_np[:, None]
            + np.cumsum(pi_fixed, axis=1)
            - start_fixed_np[:, None]
        )
        hits_through = shifted >> PROBABILITY_BITS
        hits_before = (shifted - pi_fixed) >> PROBABILITY_BITS
        is_hit_raw = (hits_through > hits_before) & (pi_np > 0.0)

        local_slot = write_pos_np[:, None] + np.cumsum(is_hit_raw, axis=1) - 1
        is_hit_np = is_hit_raw & (local_slot >= 0) & (local_slot < max_keys)

        hit_r, hit_c = np.nonzero(is_hit_np)
        if hit_r.size > 0:
            hit_s = local_slot[hit_r, hit_c]
            key_index_np[hit_r, hit_s] = hit_c.astype(np.int32) + start
            log_weight_np[hit_r, hit_s] = -np.log(pi_np[hit_r, hit_c])

        write_pos_np = np.minimum(
            write_pos_np + is_hit_np.sum(axis=1, dtype=np.int32), max_keys
        )
        block_sum = fraction_np + pi_fixed.sum(axis=1)
        fraction_np = block_sum & FRACTION_MASK

        is_hit_mx = mx.array(is_hit_np.reshape(num_heads, num_clusters, -1))
        is_tail = pi_3d < 1.0
        gap_3d = mx.where(is_tail, pi_3d - is_hit_mx.astype(mx.float32), 0.0)
        mass_gap = mass_gap + mx.sum(gap_3d, axis=-1).reshape(rows)
        sample_mass = sample_mass + mx.sum(
            (is_tail & is_hit_mx).astype(mx.float32), axis=-1
        ).reshape(rows)
        value_gap = value_gap + (gap_3d @ v_blk.astype(mx.float32))
        mx.eval(mass_gap, sample_mass, value_gap)

    plan = MLXSparseAttentionPlan(
        key_index=mx.array(key_index_np, dtype=mx.int32),
        log_weight=mx.array(log_weight_np, dtype=mx.float32),
        key_count=mx.array(write_pos_np, dtype=mx.int32),
        mass_gap=mass_gap,
        value_gap=value_gap.reshape(rows, head_dim),
        sample_mass=sample_mass,
        assignment=assignment,
        num_clusters=num_clusters,
        max_keys=max_keys,
    )
    return plan, centroids_fp32


def _attend_exact_mlx(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    exact_start: int,
    exact_end: int,
) -> tuple[mx.array, mx.array]:
    num_heads, m_len, head_dim = queries.shape
    scale = head_dim**-0.5
    if exact_end <= exact_start:
        return (
            mx.zeros((num_heads, m_len, head_dim), dtype=mx.float32),
            mx.full((num_heads, m_len), -float("inf"), dtype=mx.float32),
        )

    k_spec = keys[:, exact_start:exact_end]
    v_spec = values[:, exact_start:exact_end]
    num_spec = exact_end - exact_start
    k_chunk = min(num_spec, 2048)
    q_chunk = max(
        128, min(2048, _SCORE_BUDGET_ELEMS // max(1, num_heads * k_chunk))
    )

    out_chunks: list[mx.array] = []
    lse_chunks: list[mx.array] = []
    for q_start in range(0, m_len, q_chunk):
        q_stop = min(q_start + q_chunk, m_len)
        q_blk = queries[:, q_start:q_stop]
        scaled_q = (q_blk.astype(mx.float32) * scale).astype(q_blk.dtype)
        running_max = mx.full(
            (num_heads, q_stop - q_start), MASKED_MAX, dtype=mx.float32
        )
        running_sum = mx.zeros((num_heads, q_stop - q_start), dtype=mx.float32)
        acc = mx.zeros(
            (num_heads, q_stop - q_start, head_dim), dtype=mx.float32
        )
        for k_start in range(0, num_spec, k_chunk):
            k_stop = min(k_start + k_chunk, num_spec)
            k_blk = k_spec[:, k_start:k_stop]
            v_blk = v_spec[:, k_start:k_stop]
            scores = (scaled_q @ mx.transpose(k_blk, (0, 2, 1))).astype(
                mx.float32
            )
            new_max = mx.maximum(running_max, mx.max(scores, axis=-1))
            rescale = mx.exp(running_max - new_max)
            probs = mx.exp(scores - new_max[:, :, None])
            running_sum = running_sum * rescale + mx.sum(probs, axis=-1)
            acc = acc * rescale[:, :, None] + (
                probs.astype(v_blk.dtype) @ v_blk
            ).astype(mx.float32)
            running_max = new_max
        has_mass = running_sum > 0.0
        safe_sum = mx.where(has_mass, running_sum, 1.0)
        out_chunks.append(acc / safe_sum[:, :, None])
        lse_chunks.append(
            mx.where(has_mass, running_max + mx.log(safe_sum), -float("inf"))
        )
    return mx.concatenate(out_chunks, axis=1), mx.concatenate(
        lse_chunks, axis=1
    )


def _tile_queries_np(
    assignment_np: np.ndarray, num_clusters: int, query_tile: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    num_heads, num_queries = assignment_np.shape
    rows = num_heads * num_clusters
    row_of_q = (
        assignment_np.astype(np.int64)
        + (np.arange(num_heads, dtype=np.int64) * num_clusters)[:, None]
    ).reshape(-1)
    order = np.argsort(row_of_q, kind="stable")
    sizes = np.bincount(row_of_q, minlength=rows)
    query_offsets = np.concatenate([[0], np.cumsum(sizes)])
    tiles_per_row = (sizes + query_tile - 1) // query_tile
    total_tiles = int(tiles_per_row.sum())
    if total_tiles == 0:
        return (
            np.empty((0,), dtype=np.int32),
            np.empty((0, query_tile), dtype=np.int32),
            np.empty((0, query_tile), dtype=bool),
        )
    tile_row = np.repeat(np.arange(rows, dtype=np.int32), tiles_per_row)
    tile_starts = np.concatenate([[0], np.cumsum(tiles_per_row)[:-1]])
    local_tile = np.arange(total_tiles, dtype=np.int64) - tile_starts[tile_row]
    ranks = local_tile[:, None] * query_tile + np.arange(query_tile)[None, :]
    row_sizes = sizes[tile_row][:, None]
    tile_valid = ranks < row_sizes
    safe_ranks = np.minimum(ranks, np.maximum(row_sizes - 1, 0))
    flat_idx = query_offsets[tile_row][:, None] + safe_ranks
    tile_queries = (order[flat_idx] % num_queries).astype(np.int32)
    return tile_row, tile_queries, tile_valid


def attend_with_plan_mlx(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    plan: MLXSparseAttentionPlan,
    first_query: int,
    exact_start: int,
    exact_end: int,
) -> mx.array:
    """Combine exact special-token and sampled patch-key attention in MLX."""
    num_heads, m_len, head_dim = queries.shape
    num_keys_total = keys.shape[1]
    compute_dtype = queries.dtype
    scale = head_dim**-0.5

    exact_out, exact_log_sum = _attend_exact_mlx(
        queries, keys, values, exact_start, exact_end
    )
    mx.eval(exact_out, exact_log_sum, plan.assignment)

    avg_q = m_len / max(1, plan.num_clusters)
    if avg_q < 64.0:
        q_tile = 64
    elif avg_q <= 192.0:
        q_tile = 192
    else:
        q_tile = 128

    assign_slice = np.asarray(
        plan.assignment[:, first_query : first_query + m_len]
    )
    tile_row_np, tile_q_np, tile_valid_np = _tile_queries_np(
        assign_slice, plan.num_clusters, q_tile
    )
    num_tiles = tile_row_np.shape[0]
    if num_tiles == 0:
        return mx.zeros((m_len, num_heads, head_dim), dtype=compute_dtype)

    q_flat = queries.reshape(num_heads * m_len, head_dim)
    k_flat = keys.reshape(num_heads * num_keys_total, head_dim)
    v_flat = values.reshape(num_heads * num_keys_total, head_dim)
    eo_flat = exact_out.reshape(num_heads * m_len, head_dim)
    els_flat = exact_log_sum.reshape(num_heads * m_len)
    out_hm = mx.zeros((num_heads * m_len, head_dim), dtype=compute_dtype)

    key_count_np = np.asarray(plan.key_count)
    k_tile = min(plan.max_keys, 512)
    batch_tiles = max(
        1,
        min(256, _ATTEND_SCORE_BUDGET_BYTES // max(1, q_tile * k_tile * 4)),
    )

    g_stream = mlx_gather_stream()
    out_hm_np = (
        None
        if g_stream == mx.gpu
        else np.zeros((num_heads * m_len, head_dim), dtype=np.float32)
    )
    key_index_np = np.asarray(plan.key_index)
    log_weight_np = np.asarray(plan.log_weight)
    sample_mass_np = np.asarray(plan.sample_mass)
    mass_gap_np = np.asarray(plan.mass_gap)
    value_gap_np = np.asarray(plan.value_gap)

    for t_start in range(0, num_tiles, batch_tiles):
        t_stop = min(t_start + batch_tiles, num_tiles)
        rows_b_np = tile_row_np[t_start:t_stop]
        heads_b_np = rows_b_np // plan.num_clusters
        q_ids_b_np = tile_q_np[t_start:t_stop]
        valid_b_np = tile_valid_np[t_start:t_stop]
        flat_q_np = heads_b_np[:, None] * m_len + q_ids_b_np

        rows_b = mx.array(rows_b_np, dtype=mx.int32)
        heads_b = mx.array(heads_b_np, dtype=mx.int32)
        flat_q_b = mx.array(flat_q_np, dtype=mx.int32)

        q_b = mx.take(q_flat, flat_q_b, axis=0, stream=g_stream)
        scaled_q = (q_b.astype(mx.float32) * scale).astype(compute_dtype)

        running_max = mx.take(els_flat, flat_q_b, axis=0, stream=g_stream)
        running_sum = mx.ones_like(running_max)
        acc = mx.take(eo_flat, flat_q_b, axis=0, stream=g_stream)
        tail_mass = mx.zeros_like(running_max)

        batch_max_k = int(key_count_np[rows_b_np].max())
        for k_start in range(0, batch_max_k, k_tile):
            k_stop = min(k_start + k_tile, plan.max_keys)
            if g_stream == mx.gpu:
                k_idx_b = plan.key_index[rows_b, k_start:k_stop]
                log_w_b = plan.log_weight[rows_b, k_start:k_stop]
                flat_k_b = heads_b[:, None] * num_keys_total + k_idx_b
            else:
                k_idx_np = key_index_np[rows_b_np, k_start:k_stop]
                log_w_b = mx.array(log_weight_np[rows_b_np, k_start:k_stop])
                flat_k_b = mx.array(
                    heads_b_np[:, None] * num_keys_total + k_idx_np,
                    dtype=mx.int32,
                )
            k_b = mx.take(k_flat, flat_k_b, axis=0, stream=g_stream)
            v_b = mx.take(v_flat, flat_k_b, axis=0, stream=g_stream)

            scores = (scaled_q @ mx.transpose(k_b, (0, 2, 1))).astype(
                mx.float32
            ) + log_w_b[:, None, :]
            new_max = mx.maximum(running_max, mx.max(scores, axis=-1))
            new_max = mx.where(new_max == -float("inf"), MASKED_MAX, new_max)
            rescale = mx.exp(running_max - new_max)
            acc = acc * rescale[:, :, None]
            running_sum = running_sum * rescale
            running_max = new_max
            probs = mx.exp(scores - running_max[:, :, None])
            running_sum = running_sum + mx.sum(probs, axis=-1)
            tail_mass = tail_mass * rescale + mx.sum(
                mx.where(log_w_b[:, None, :] > 0.0, probs, 0.0), axis=-1
            )
            acc = acc + (probs.astype(v_b.dtype) @ v_b).astype(mx.float32)

        if g_stream == mx.gpu:
            s_mass = plan.sample_mass[rows_b][:, None]
            v_gap = plan.value_gap[rows_b][:, None, :]
            m_gap = plan.mass_gap[rows_b][:, None]
        else:
            s_mass = mx.array(sample_mass_np[rows_b_np])[:, None]
            v_gap = mx.array(value_gap_np[rows_b_np])[:, None, :]
            m_gap = mx.array(mass_gap_np[rows_b_np])[:, None]
        ratio = mx.where(
            s_mass > 0.0, tail_mass / mx.maximum(s_mass, MIN_DIVISOR), 0.0
        )
        acc = acc + ratio[:, :, None] * v_gap
        running_sum = running_sum + ratio * m_gap
        tile_out = (
            acc / mx.where(running_sum > 0.0, running_sum, 1.0)[:, :, None]
        ).astype(compute_dtype)

        if g_stream == mx.gpu:
            v_flat_idx = mx.array(flat_q_np[valid_b_np], dtype=mx.int32)
            v_mask_r, v_mask_c = np.nonzero(valid_b_np)
            v_vals = tile_out[mx.array(v_mask_r), mx.array(v_mask_c)]
            out_hm = out_hm.at[v_flat_idx].set(v_vals)
            mx.eval(out_hm)
        else:
            assert out_hm_np is not None
            mx.eval(tile_out)
            tile_np = np.asarray(tile_out.astype(mx.float32))
            out_hm_np[flat_q_np[valid_b_np]] = tile_np[valid_b_np]

    if out_hm_np is not None:
        out_hm = mx.array(out_hm_np, dtype=compute_dtype)

    return mx.transpose(out_hm.reshape(num_heads, m_len, head_dim), (1, 0, 2))
