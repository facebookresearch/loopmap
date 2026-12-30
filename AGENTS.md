# Agent Guidelines for LoopMap

- Ask before any operation that changes GitHub/GHE state (push, PRs, comments) or creates local commits.
- Use the `loopmap` environment (README, Installation); run `python -m pytest -m 'not cuda'` for CPU tests. Install `.[dev,colmap-test]` to include the real COLMAP reader and `.[demo]` for the interactive app.

## Ruff checks

Before committing or submitting Python changes, use the Ruff version pinned in
`pyproject.toml`. From the repository root, run:

```sh
ruff check loopmap demo scripts tests
ruff format --check loopmap demo scripts tests
```

Fix any lint errors, run `ruff format` on files that need formatting, and rerun
both checks. If you're submitting a stack, check each commit, not just the tip.

The optional pre-commit hook applies Ruff fixes and formatting using
`ruff.toml`. Run `pre-commit install` once to enable it, or run
`pre-commit run --files <files>` manually.

## Repository layout

| Path | Contents |
|---|---|
| `loopmap/models/loopmap.py` | `LoopMap`: owns the image encoder, special tokens, token fusion, aggregator, camera and depth heads; `forward` is the adaptive refinement loop |
| `loopmap/models/layers/` | `ImageEncoder` (DINOv3 patch tokens), `Aggregator` (frame / inter-frame attention, patch RoPE) and the transformer building blocks |
| `loopmap/models/heads/` | `CameraHead` and `DenseHead` (depth) |
| `loopmap/models/adaptive_stopping.py` | The latent-token RMSE stopping rule (`AdaptiveStoppingConfig`, `AdaptiveStopping`) |
| `loopmap/models/accelerated/` | Fused Triton kernels and ASAP3R-style hybrid dense/sparse global attention (`AcceleratedInference`) |
| `loopmap/models/weight_quantization.py` | Per-channel INT8 weight-only quantization (`W8A16Linear`) for trunk linear layers |
| `loopmap/models/memory_efficient_inference.py` | The chunked, optionally host-offloaded and weight-quantized inference schedule |
| `loopmap/inference.py` | Image loading and the `LoopMapper` inference API |
| `loopmap/sparse_dense.py` | Optional half-patch sparse then full-grid refinement (`reconstruct_sparse_full`), default off |
| `loopmap/slam.py` | Keyframe selection and camera interpolation for long sequences |
| `loopmap/utils/` | Camera decoding, PLY / GLB export, sky segmentation, the demos' three.js viewer |
| `loopmap/cli/` | Installed inference, demo, COLMAP export, and memory benchmark commands |
| `demo/` | Gradio web demo, keyframe SLAM launcher, CLI demo wrapper, and demo README |
| `scripts/` | CLI compatibility wrappers (`infer.py`, `export_colmap.py`, `benchmark_memory.py`) and release artifact check |
| `tests/` | pytest suite; `conftest.py` builds a tiny random `LoopMap` |

Checkpoints are single `.safetensors` state dicts (`LoopMap.from_checkpoint`).

## Conventions

- Image sizes are `(height, width)`; name size arguments `*_hw`. Pixel coordinates are `(x, y)` with pixel centers at integers.
- Camera axes are OpenCV (+X right, +Y down, +Z forward); absolute poses are camera-to-world.
- Physical-quantity decoding (cameras, depth unprojection) runs in IEEE float32 with autocast disabled.
- Avoid device-to-host synchronization in model hot paths (`.item()`, Python control flow on CUDA values) unless intended.
- Every test file starts with a "Summary of tests in this file" block listing its tests.
