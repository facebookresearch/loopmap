<div align="center">

<img src="assets/logo.png#gh-light-mode-only" width="380" alt="LoopMap">
<img src="assets/logo_dark.png#gh-dark-mode-only" width="380" alt="LoopMap">

<h3>Structure-from-Motion by Looping a Feedforward Transformer</h3>

<a href="https://facebookresearch.github.io/loopmap/assets/loopmap.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper (PDF)"></a>
<a href="https://arxiv.org/abs/2612.10865"><img src="https://img.shields.io/badge/arXiv-2612.10865-b31b1b" alt="arXiv:2612.10865"></a>
<a href="https://facebookresearch.github.io/loopmap/"><img src="https://img.shields.io/badge/Project_Page-LoopMap-007ec6" alt="Project Page"></a>
<a href="https://huggingface.co/facebook/loopmap"><img src="https://img.shields.io/badge/Hugging_Face-Weights-orange" alt="Hugging Face Weights"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-FAIR_Noncommercial-80b918" alt="License: FAIR Noncommercial Research"></a>

<p>
  <a href="https://lpanaf.github.io/">Linfei Pan</a><sup>1</sup> &nbsp;
  <a href="https://scholar.google.com/citations?user=484sccEAAAAJ">Samuel Rota Bulò</a><sup>1</sup> &nbsp;
  <a href="https://nik-v9.github.io/">Nikhil Keetha</a><sup>1,2</sup> &nbsp;
  <a href="https://www.linkedin.com/in/duncan-zauss/">Duncan Zauss</a><sup>1</sup> &nbsp;
  <a href="https://infinity1096.github.io/">Yuchen Zhang</a><sup>2</sup>
  <br>
  <a href="https://scholar.google.com/citations?user=I-t1ZrYAAAAJ">Manuel Lopez-Antequera</a><sup>1</sup> &nbsp;
  <a href="https://phogzone.com/">Peter Hedman</a><sup>1</sup> &nbsp;
  <a href="https://scholar.google.com/citations?user=CxbDDRMAAAAJ">Peter Kontschieder</a><sup>1</sup> &nbsp;
  <a href="https://demuc.de/">Johannes Schönberger</a><sup>1</sup>
</p>

<sup>1</sup>Meta Reality Labs &nbsp;&nbsp; <sup>2</sup>Carnegie Mellon University

</div>

<p align="center">
  <img src="assets/highlights.png#gh-light-mode-only" width="100%" alt="LoopMap beats every optimization-based and feedforward baseline across TDX, long sequences, dense geometry, and SLAM">
  <img src="assets/highlights_dark.png#gh-dark-mode-only" width="100%" alt="LoopMap beats every optimization-based and feedforward baseline across TDX, long sequences, dense geometry, and SLAM">
</p>

<p align="center">
  <img src="assets/teaser_kitti.gif" width="100%" alt="LoopMap refining the KITTI 00 trajectory over loop iterations">
  <br>
  <sub><b>Iterative refinement in latent space.</b> KITTI 00, 1,024 frames: every loop iteration <i>K</i> corrects the previous
  estimate, first globally (like motion averaging), then locally (like bundle adjustment). Pose AUC@5° rises from 4.1 at
  <i>K</i> = 1 to 71.2 at <i>K</i> = 12; a single pass of VGGT-Ω reaches 0.3.</sub>
</p>

---

## Overview

Feedforward reconstruction models predict cameras and geometry in a single pass, so they cannot refine their
estimate, and their accuracy drops on harder view graphs. **LoopMap** loops a pretrained feedforward model,
[VGGT-Ω](https://github.com/facebookresearch/vggt-omega), adding depth at test time by reusing its weights: every
iteration fuses the previous iteration's latent tokens with the image encodings, which are re-injected as an anchor,
and lets the model correct its own estimate.

<p align="center">
  <img src="assets/pipeline.png" width="100%" alt="LoopMap pipeline: encode, fuse, aggregate, decode">
</p>

- **Loops a feedforward transformer.** Encode the images once, then repeat *fuse → aggregate* with the same
  weights; decode cameras and depth whenever you need them.
- **Adaptive stopping.** The loop stops once the latent tokens settle, so easy inputs take a few iterations and hard ones take more.
- **Accurate.** LoopMap outperforms all feedforward and optimization-based baselines in camera and geometry
  accuracy across 23 datasets on average, with margins that grow on hard view graphs and long sequences.

---

## Installation

```bash
micromamba create -n loopmap -c conda-forge python=3.12 -y
micromamba activate loopmap
# Install PyTorch for your system (https://pytorch.org/get-started/locally/), then:
python -m pip install .
```

Add `.[demo]` for the Gradio app, `.[mlx]` for native Apple Silicon MLX inference on macOS, or `.[dev,colmap-test]` for development and tests. LoopMap supports accelerated inference across **NVIDIA CUDA** (SM70+), **AMD ROCm**, **Intel XPU**, **Apple Silicon** (`mps` and native `mlx`), and **CPU** — see [docs/installation.md](docs/installation.md) and [docs/api.md](docs/api.md#acceleration-memory-schedules-and-devices) for platform details, offline wheelhouses, and release checks.

<a id="checkpoint"></a>
## Checkpoint

Load the pretrained weights directly from [Hugging Face (`facebook/loopmap`)](https://huggingface.co/facebook/loopmap)
(after accepting the FAIR Noncommercial Research License and logging in with `hf auth login`):

```python
from loopmap import LoopMap

model = LoopMap.from_pretrained("facebook/loopmap", device="cuda")
```

For offline or CLI use, download the repository (`hf download facebook/loopmap --local-dir ./loopmap_ckpt`) or load a local `.safetensors` state dict directly:

```python
model = LoopMap.from_checkpoint("./loopmap_ckpt/model.safetensors", device="cuda")
```

---

## Quick Start

```python
from pathlib import Path

from loopmap import LoopMapper, load_images

mapper = LoopMapper.from_pretrained("facebook/loopmap", device="cuda")
# Or from a local checkpoint file:
# mapper = LoopMapper.from_checkpoint("loopmap.safetensors", device="cuda")
# (V, 3, H, W) images with a 512-pixel long side:
images = load_images(sorted(Path("frames").glob("*.jpg")))

# Adaptive stopping: the primary result is K_stop, the iteration where the
# stopping rule fires. Accelerated inference and chunked memory management are
# enabled automatically on CUDA/ROCm, Intel XPU, and Apple Silicon MPS/MLX
# (accelerate="auto", memory_efficient="auto").
result = mapper.loop(images).primary
result.camera_to_world, result.intrinsics
result.depth, result.points

# Several iterations of one loop:
looped = mapper.loop(images, max_steps=16, decode_steps=[1, 4, 16])
looped.stop_step, looped.primary.depth, looped.reconstructions[4].depth

# A fixed number of iterations:
result = mapper.loop(images, max_steps=8, adaptive_stopping=False).primary
```

`LoopMapper` runs under `torch.inference_mode()`, so no context manager is needed. `load_images` applies EXIF orientation and aspect-preserving center cropping at a 512-pixel long side by default (preserving square pixels `fx = fy`; pass `principal_points=...` for calibrated datasets with off-center principal points). Poses are camera-to-world in OpenCV
axes (+X right, +Y down, +Z forward), relative to the first view and up to a global scale; depth is z-depth in the same
scale. See the [inference API](docs/api.md) for [input assumptions and evaluation preprocessing](docs/api.md#input-assumptions-and-evaluation-preprocessing), resize/EXIF transforms, output shapes,
and how to continue a loop after it has stopped.

### Acceleration & Memory Presets

`LoopMapper` exposes two consistent schedule options (`accelerate` and `memory_efficient`, both defaulting to `"auto"`),
which can be set on the mapper or overridden per `.loop(...)` call:

```python
# Default ("auto"): fused Triton kernels + hybrid dense/sparse global attention
# ("balanced": dense up to 53,248 tokens, >= 2,560 sampled keys above) + chunked memory:
mapper = LoopMapper.from_pretrained("facebook/loopmap", device="cuda")

# 16-24 GB consumer GPUs (automatically pairs smaller chunks & earlier host offload):
mapper = LoopMapper.from_pretrained("facebook/loopmap", accelerate="low_vram")

# Pure 1% sampled global attention at all lengths, or unaccelerated dense LoopMap:
sparse_res = mapper.loop(images, accelerate="sparse").primary
dense_res = mapper.loop(images, accelerate="off", memory_efficient="on").primary
```

On a multi-GPU host, sequence-parallel inference splits one sequence's views across `P` GPUs (any `P >= 2`, with no
head-count divisibility requirement), running accelerated fused kernels and hybrid dense/sparse global attention across
all `P` GPUs by default (`accelerate="auto"`, `memory_efficient="auto"`):

```python
from loopmap import ParallelLoopMapper

with ParallelLoopMapper.from_checkpoint("loopmap.safetensors", num_gpus=4) as sp:
    result = sp.loop(images).primary
```

All inference CLIs (`loopmap-infer`, `loopmap-demo`, `demo/demo_slam.py`, and `loopmap-benchmark-memory`) auto-detect
the best available accelerator (`cuda` / ROCm, `xpu`, `mps`, or `cpu`, plus `--device mlx` on Apple Silicon with `.[mlx]`)
and accept `--accelerate {auto,balanced,sparse,low_vram,off}`, `--memory-efficient {auto,on,offload,low_vram,off}`, and `--num-gpus P`.
Inside an existing `torchrun` process group, pass `sequence_parallel=True` to `LoopMapper.loop`.
See [API](docs/api.md) and [model contracts](docs/model.md) for details.

---

## Runtime and GPU Memory

With `accelerate="auto"` and `memory_efficient="auto"` (enabled by default on `LoopMapper` and `ParallelLoopMapper`), LoopMap uses fused Triton LayerNorm/RoPE/MLP kernels, hybrid dense / [ASAP3R](https://asap3r.github.io/) importance-sampled global attention, and per-channel INT8 trunk weight quantization (`W8A16`, cutting resident GPU weights from 4.27 GiB to **1.81 GiB** with negligible accuracy impact), achieving up to **14.6×** faster inference at 1,000 frames on a single NVIDIA A100 (80 GB) at the default `long_side=512` resolution (`512×336` for 3:2 photos), scaling to 100 frames in **6.0 GiB**, 500 frames in **21.7 GiB**, and 2,000 frames within **28.5 GiB** VRAM (or 1,000 frames in **15.3 GiB** under `accelerate="low_vram"`).

### Single-GPU acceleration (`512×336` inputs, `long_side=512`, 4 iterations, BF16 autocast + TF32, NVIDIA A100 80 GB)

| Mode | 1 frame | 16 frames | 100 frames | 500 frames | 1000 frames | 2000 frames |
|---|---|---|---|---|---|---|
| Plain (`accelerate="off", memory_efficient="off"`) | 4.39 GiB / 0.3 s | 5.38 GiB / 1.1 s | 9.84 GiB / 13.8 s | 32.09 GiB / 253.6 s | 59.89 GiB / 993.0 s | OOM |
| **Accelerated (`auto` / `balanced`, default)** | **1.94 GiB / 0.4 s** | **2.97 GiB / 0.9 s** | **5.96 GiB / 4.6 s** | **21.68 GiB / 28.2 s** | **41.47 GiB / 68.2 s** | **28.52 GiB\* / 335.1 s\*** |
| Accelerated (`low_vram`) | 1.94 GiB / 0.4 s | 2.97 GiB / 0.7 s | 5.84 GiB / 4.1 s | 8.55 GiB\* / 61.7 s\* | 15.27 GiB\* / 135.4 s\* | 28.55 GiB\* / 330.4 s\* |

### Unaccelerated dense schedules (`512×336` inputs, `long_side=512`, 4 iterations, BF16 autocast + TF32, NVIDIA A100 80 GB)

| Mode | 10 frames | 100 frames | 500 frames | 1000 frames |
|---|---|---|---|---|
| Plain (`accelerate="off", memory_efficient="off"`) | 5.21 GiB / 0.6 s | 9.84 GiB / 13.8 s | 32.09 GiB / 253.6 s | 59.89 GiB / 993.0 s |
| Memory-efficient (`accelerate="off", memory_efficient="on"`) | 2.78 GiB / 0.7 s | 7.46 GiB / 14.5 s | 21.17 GiB / 255.6 s | 38.12 GiB / 969.0 s |
| Memory-efficient + offload (`accelerate="off", memory_efficient="offload"`) | 2.52 GiB\* / 1.3 s\* | 4.85 GiB\* / 19.9 s\* | 8.09 GiB\* / 286.5 s\* | 11.97 GiB\* / 1019.8 s\* |

*\*Entries marked with `*` activate host RAM offload.*

Peak GPU memory covers weights (**1.81 GiB** with default W8A16 trunk weight quantization, or 4.27 GiB under `Plain`) through decoded outputs and is independent of iteration count. On end-to-end keyframe SLAM sequences on a single NVIDIA H100 (96 GB), the default `balanced` schedule delivers a **4.5× mean (2.7× median)** speedup over dense LoopMap with negligible accuracy change (`-0.39` ATE AUC@5cm points across 226 sequences) and completes long trajectories on 1 GPU that otherwise require multi-GPU sequence parallelism. The same accelerated Triton path runs natively on AMD ROCm GPUs, while Apple Silicon (`mps` / `mlx`) and non-Triton devices use the portable ASAP3R PyTorch or native MLX backends.
See [docs/benchmarks.md](docs/benchmarks.md) for the full 1–2,000-frame tables, accuracy retention details, and `loopmap-benchmark-memory` reproduction commands.

---

## Demos

- **Interactive web demo (Gradio):** drop images or a video, step through decoded passes in the 3D viewer, run keyframe SLAM, and export NPZ, GLB, COLMAP binary, or TUM trajectories:
  ```bash
  python -m pip install -e ".[demo]"
  python demo/demo_gradio.py --checkpoint loopmap.safetensors --port 7860
  ```
- **[Rerun replay](demo/README.md#rerun-replay)** lets you scrub through a saved reconstruction with synchronized RGB, depth and camera poses. Export a demo directory or a single NPZ pass.
- **Command line:** `loopmap-demo` (multi-pass NPZ + PLY), `loopmap-infer` (images or video to NPZ/PLY), `loopmap-export-colmap` (COLMAP binary ZIP), and `python demo/demo_slam.py` (offline keyframe SLAM).

See [demo/README.md](demo/README.md) for full usage, options, NPZ/PLY/COLMAP export formats, and keyframe SLAM details.

---

## License

LoopMap is released under the FAIR Noncommercial Research License; see [LICENSE](LICENSE).

## Citation

```bibtex
@misc{pan2026loopmap,
  title         = {Structure-from-Motion by Looping a Feedforward Transformer},
  author        = {Pan, Linfei and Rota Bul{\`o}, Samuel and Keetha, Nikhil and Zauss, Duncan and Zhang, Yuchen and
                   Lopez-Antequera, Manuel and Hedman, Peter and Kontschieder, Peter and Sch{\"o}nberger, Johannes},
  year          = {2026},
  eprint        = {2612.10865},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## Acknowledgments

LoopMap builds on [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) and its
[DINOv3](https://github.com/facebookresearch/dinov3) image encoder, [ASAP3R](https://asap3r.github.io/) for clustered
importance-sampled global attention in accelerated inference, and VGGT's sky segmentation in the demos.
