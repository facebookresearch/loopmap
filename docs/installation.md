# Installation Details

## Standard Install

Requires Python 3.12 and a matching [PyTorch](https://pytorch.org/get-started/locally/) build (CUDA or CPU):

```bash
micromamba create -n loopmap -c conda-forge python=3.12 -y
micromamba activate loopmap
# Install PyTorch for your platform, then:
python -m pip install .
```

To install from a prebuilt wheel instead:

```bash
python -m pip install ./dist/loopmap-1.0.0-py3-none-any.whl
```

Both install the Python API and the `loopmap-demo`, `loopmap-infer`, `loopmap-export-colmap`, and `loopmap-benchmark-memory` commands. The Gradio and SLAM launch scripts (`demo/demo_gradio.py`, `demo/demo_slam.py`) require a repository checkout or extracted source distribution. Without activating the environment, prefix commands with `micromamba run -n loopmap`.

## Pixi

[Pixi](https://pixi.sh) installs LoopMap (editable) with all dependencies from conda-forge, including the demo
extras, from the locked `pixi.lock`:

```bash
pixi run loopmap-infer --checkpoint loopmap.safetensors --images frames --output out.npz
pixi run gradio --checkpoint loopmap.safetensors   # Gradio demo
pixi run -e dev test                                # CPU tests
pixi run -e dev lint                                # ruff check and format check
```

The lock file covers `linux-64`, `linux-aarch64`, `osx-arm64` and `win-64`. On Linux and Windows hosts with an
NVIDIA driver (CUDA 12 or newer), pixi selects the `*-cuda` platform and installs the CUDA build of PyTorch; elsewhere
it installs the CPU build, which uses Metal (MPS) on Apple silicon (macOS 13.3 or newer). The inference CLIs default to `cuda`, then `mps`,
then `cpu`.

## CPU and Offline Use

- **CPU inference:** pass `--device cpu` to the inference CLIs (`loopmap-benchmark-memory` requires CUDA).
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
