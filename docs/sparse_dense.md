# Sparse-then-full adaptive refinement

`loopmap.sparse_dense.reconstruct_sparse_full` is an optional two-phase single-GPU entry point: it refines half of each frame's visual patches first, restores the full patch grid, refines it once, and decodes only the selected endpoint into a standard `Reconstruction`. It is off by default and does not change `LoopMapper`, `mapper.loop`, pretrained weights, or poses by post-processing.

## Usage

```python
from loopmap.sparse_dense import reconstruct_sparse_full

scene = reconstruct_sparse_full(
    mapper, images,
    sparse_cap=10, full_cap=12, adaptive=True, cutoff=0.2,
    gate_mode="joint", stable_clusters=True,
)
```

`images` is a CPU float RGB tensor `(V, 3, H, W)` whose height and width are multiples of the model patch size (and even patch grids when `sparse_cap > 0`). `mapper` must be an `eval` `LoopMapper` with single-GPU accelerated inference enabled and no `sequence_parallel`.

## How it works

1. **Sparse half-grid phase:** keep half of each frame's patches selected by forward-backward LK tracks, Sobel gradients, Bayer anchors, and 2x2 cell coverage, preserving original positions and per-frame patch RoPE.
2. **Full-grid restoration:** scatter retained latents back to full slots, initialize omitted patches from their most similar retained 3x3 neighbor, and clear warm-start centroids.
3. **Adaptive stop and decode:** stop each phase on its gate or cap (`limit`), then decode the selected endpoint once. Default `gate_mode="latent"` uses latent-token RMSE threshold/plateau stopping.

## Options

| Option | Effect (default first) |
|---|---|
| `gate_mode="latent"` / `"joint"` | `"latent"`: latent RMSE threshold/plateau. `"joint"`: camera-residual stall (`cam_rel < 0.02` twice) for sparse switching; for full passes, combines `signal` minimum rebound with scale-free trajectory midpoint deviation (clean threshold 2.0) plus bounded re-seeding of persistently outlier frame input latents from clean temporal neighbors. |
| `stable_clusters=False` / `True` | When `True`, k-means cluster sums use ordered reductions instead of atomic adds for cross-process determinism on CUDA. |
| `adaptive=True` / `False` | `False` runs exactly `sparse_cap + full_cap` passes (`gate_mode` unused). |

Exact `joint` thresholds and re-seed bounds are documented in the `reconstruct_sparse_full` docstring.

## Budget, replay, and diagnostics

- With `adaptive=True` and `gate_mode="joint"`, `sparse_cap + full_cap <= 31` is required and a stop triggers **at most one replay**, so physical forwards stay `<= sparse_cap + full_cap + 1 <= 32`. Re-seeding itself adds **zero** forward passes.
- A stop decodes in place when the selected pass is the pass just executed and already holds dense decode caches. Otherwise the selected pass is replayed once from its saved pre-pass snapshot with dense retention.
- `scene.refinement_steps` is `sparse_steps + selected_full_step` (logical trajectory depth). `diagnostics["physical_passes"]` counts actual executed forwards including replay; wall time includes replay.
- `diagnostics` (optional dict) receives `sparse_steps`, `full_steps`/`full_executed_steps`, `selected_full_step`, `physical_passes`, `replayed_full`, `reseed_count`, `sparse_reason`, `sparse_trigger`, `full_reason`, `full_trigger`, `sparse_trace`, `full_trace`, `gate_mode`, and `stable_clusters`. Reason labels distinguish `threshold`, `plateau`, `rebound`, `limit` (budget cap), and `fixed` (`adaptive=False`).
