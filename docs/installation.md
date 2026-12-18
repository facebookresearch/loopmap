# Installation Details

## Standard Install

Requires Python 3.10+ (3.12 recommended) and a matching [PyTorch](https://pytorch.org/get-started/locally/) build (NVIDIA CUDA, AMD ROCm, Intel XPU, Apple Silicon MPS, or CPU):

```bash
micromamba create -n loopmap -c conda-forge python=3.12 -y
micromamba activate loopmap
# Install PyTorch for your platform, then:
python -m pip install .
```

### Platform-Specific Notes

- **NVIDIA CUDA (SM70+):** Install a CUDA PyTorch build (`triton` is bundled with PyTorch on Linux). SM80+ GPUs run BF16 with Triton; SM70–75 GPUs (e.g., V100 / T4) run FP16 with Triton or the portable PyTorch backend.
- **AMD ROCm (Linux):** Install a ROCm PyTorch build (`torch.version.hip` enabled, with Triton). All fused Triton kernels, W8A16 dequantization, ASAP3R sparse attention, and multi-GPU RCCL sequence parallelism work out of the box with `device="cuda"` (ROCm's PyTorch device namespace). If Triton is unavailable on a given Radeon/OS setup, `accelerate="auto"` automatically falls back to the portable PyTorch backend.
- **Intel XPU:** Install a PyTorch XPU build and pass `--device xpu` (or omit `--device` to auto-detect). Uses Triton when available and falls back to the portable PyTorch backend otherwise; multi-GPU sequence parallelism uses `xccl`.
- **Apple Silicon (macOS):** Standard PyTorch wheels enable Metal (`--device mps`, auto-detected by default) with W8A16 trunk weights, BF16/FP16 autocast, and the portable ASAP3R PyTorch backend (host offload disabled for unified memory). For optional native MLX execution (fused 8-bit group-64 weights at ~0.90 GiB), install the `mlx` extra on Apple Silicon macOS and pass `--device mlx`:
  ```bash
  python -m pip install ".[mlx]"
  ```

To install from a prebuilt wheel instead:

```bash
python -m pip install ./dist/loopmap-1.0.0-py3-none-any.whl
```

Both install the Python API and the `loopmap-demo`, `loopmap-infer`, `loopmap-export-colmap`, and `loopmap-benchmark-memory` commands. The Gradio and SLAM launch scripts (`demo/demo_gradio.py`, `demo/demo_slam.py`) require a repository checkout or extracted source distribution. Without activating the environment, prefix commands with `micromamba run -n loopmap`.

## CPU and Offline Use

- **CPU inference:** pass `--device cpu` to any inference CLI (`loopmap-benchmark-memory` also supports `--device {cuda,xpu,mps,mlx,cpu}`).
- **Offline wheelhouse:** prepare a wheelhouse on a connected machine for the **same OS, Python version, and CPU/CUDA build** containing LoopMap, PyTorch, and all dependencies, then run:
  ```bash
  python -m pip install --no-index --find-links /path/to/wheelhouse loopmap
  ```
- **Local assets:** CLI inference and exports work fully offline with local inputs and a local checkpoint. The Gradio demo accepts a local sky-segmentation ONNX model via `--sky-model /path/to/skyseg.onnx` or `LOOPMAP_SKYSEG_MODEL` (otherwise it downloads from Hugging Face, and the interactive viewer loads Three.js from a CDN).

## Development and Testing

```bash
python -m pip install -e ".[dev,colmap-test]"
python -m pytest -m "not cuda"
```

Add the `demo` extra (`".[dev,colmap-test,demo]"`) to test the Gradio app. See [release checks](release.md) for release artifact verification.
