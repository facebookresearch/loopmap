# LoopMap Demos and CLI Tools

Detailed usage for the interactive Gradio demo, command-line inference tools, Rerun replay, COLMAP binary export, and offline keyframe SLAM. All commands assume LoopMap is installed in your environment (see the [root README](../README.md#installation)).

## Interactive demo (Gradio)

Drop images or a video in the browser, run the refinement loop, and explore the point cloud and cameras of every decoded pass: tick *Decode all passes* and step through them with the viewer's **K** slider (or **Play**). The *SLAM (keyframes)* mode reconstructs a long sequence from its keyframes and overlays the interpolated camera trajectory.

```bash
python -m pip install -e ".[demo]"
python demo/demo_gradio.py --checkpoint loopmap.safetensors --port 7860
```

On a remote GPU machine, forward the port (`ssh -L 7860:localhost:7860 <machine>`) and open http://localhost:7860.

- **Viewer point budget & HTTP compression:** The viewer shares a 4-million-point budget across decoded passes by default (`--max-points`), with a floor of 200,000 points per pass unless the requested cap is lower. GLB responses use lossless HTTP gzip when the client supports it; saved GLBs and full-resolution NPZ exports are unchanged.
- **Sky filtering & offline use:** Pass `--sky-model /path/to/skyseg.onnx` (or set `LOOPMAP_SKYSEG_MODEL`) to use a local sky-segmentation model instead of downloading from Hugging Face. Note that the browser 3D viewer still loads Three.js from jsDelivr.
- **Mixed aspect ratios:** Images default to strict aspect-ratio matching against the first view; enable *Stretch mixed aspect ratios* in Settings to resize differing ratios to the first view's grid.

## Command-line demos (`loopmap-demo` and `loopmap-infer`)

```bash
# K_stop (NPZ + PLY) and summary.json. The output directory must be new or empty.
loopmap-demo --checkpoint loopmap.safetensors --images frames/ --output out/

# At most 16 iterations, also decoding iterations 1, 4 and 16 of the same loop:
loopmap-demo --checkpoint loopmap.safetensors --images frames/ --output out-passes/ \
    --max-steps 16 --decode-steps 1,4,16

# Cameras, depth and points of a folder of images or a video, as one .npz (and a PLY):
loopmap-infer --checkpoint loopmap.safetensors --images frames/ --output scene.npz --ply scene.ply

# Keep every 10th video frame (including the first), run exactly eight passes, and use the CPU:
loopmap-infer --checkpoint loopmap.safetensors --images clip.mp4 --video-every 10 \
    --steps 8 --device cpu --output video.npz
```

- `loopmap-demo` stops after at most 8 passes by default; `loopmap-infer` uses the API's default cap of 32 unless `--steps` is set.
- Both commands support `--long-side`, `--resize-policy {strict,stretch}`, `--accelerate {auto,balanced,sparse,low_vram,off}`, `--memory-efficient {auto,on,offload,low_vram,off}`, and `--num-gpus P` (sequence-parallel CUDA inference on one host).
- The `python demo/demo.py` and `python scripts/infer.py` compatibility wrappers remain available from a checkout or extracted source distribution.

### NPZ and PLY output format

Load the NPZ with `numpy.load(path, allow_pickle=False)`. Every array shares the same view order:

- `images`: float32 RGB `(V, 3, H, W)` in `[0, 1]` at inference resolution
- `camera_to_world`: `(V, 4, 4)` OpenCV camera-to-world poses relative to view 0 (up to global scale)
- `intrinsics`: `(V, 3, 3)` pinhole intrinsics at inference resolution, integer pixel centers
- `depth`: `(V, H, W)` (z-depth in the same scale)
- `points`: `(V, H, W, 3)` world coordinates
- `refinement_steps`: scalar pass index `K`
- `frames`: Unicode string array of image basenames or generated video frame labels such as `000010.png` (zero-based source frame index, not a permanent file)

PLY exports use binary little-endian XYZ + RGB and keep all finite points.

## Rerun replay

Use [Rerun](https://rerun.io/) to inspect a saved reconstruction. Scrub the
`replay` timeline to move the camera through the colored point cloud while
the RGB and relative depth panels show the corresponding view. The camera
path connects the views in input order.

The exporter runs on CPU and needs no checkpoint. From the repository
root, use either saved output from the CLI examples above.

```bash
python -m pip install -e ".[rerun]"

# Demo directory with batch timings
python demo/demo_rerun.py out/ scene.rrd
rerun scene.rrd

# Standalone pass from loopmap-infer or loopmap-demo
python demo/demo_rerun.py video.npz video.rrd
rerun video.rrd
```

A demo directory supplies `K_stop.npz` and `summary.json`. The timing strip
shows the time for the full model call, including any extra decodes, and
throughput in views per second. Rerun also stores the numeric values under
`/measurements`. A standalone NPZ omits these timings.

| Option | Default | Effect |
| --- | --- | --- |
| `--replay-seconds` | 20 | Space views evenly over this duration, independently of inference time. |
| `--max-points` | 2,000,000 | Limit the number of points in the cloud. |
| `--max-depth` | No limit | Hide points beyond this relative depth. |

Both filters leave the depth panel unchanged. Choose a new filename for
each self-contained `.rrd` recording.

## COLMAP binary export

In the Gradio demo, select a pass in **Pass**, choose **COLMAP (.zip)** under **Export format**, and click **Export** (the same control exports NumPy, GLB, SLAM `trajectory.npz`, and per-pass TUM trajectories). The export honors the active sky, edge, and background filters and includes all reconstructed views (keyframes in SLAM mode).

To export a saved pass from the command line:

```bash
loopmap-export-colmap out/K_stop.npz scene.zip --max-points 100000
```

Extract the archive and open `sparse/0` in COLMAP with `images/` as the image directory:

- Contains modern COLMAP binary files: `rigs.bin`, `frames.bin`, `cameras.bin`, `images.bin`, and `points3D.bin`.
- Generated PNG names (`frame_000001.png`, …) follow the NPZ view order at inference resolution, with intrinsics and 2D observations shifted by `+0.5` pixels to COLMAP's convention.
- `--max-points` is a global cap distributed as evenly across views as available observations allow (`--max-points 0` keeps only cameras and images).
- Each sampled 3D point has one source-pixel observation, not a multi-view track for bundle adjustment.

## Offline keyframe SLAM

LoopMap performs offline reconstruction on uniformly strided keyframes and interpolates a trajectory for the remaining frames (only keyframes have reconstructed depth). See [SLAM timing, budgets, and exports](../docs/slam.md) for endpoint-aware stride rules, budget overrides, and video timestamp handling.

```bash
# Frames recorded at 20 Hz; keyframes at most 2 Hz, at most 200 of them:
python demo/demo_slam.py --checkpoint loopmap.safetensors \
    --images frames/ --fps 20 --keyframe-hz 2 --max-keyframes 200 --output out-slam-frames/

# A video (its frame rate is read from the file), using accelerated + memory-efficient inference:
python demo/demo_slam.py --checkpoint loopmap.safetensors \
    --video walk.mp4 --keyframe-hz 1 --accelerate auto --memory-efficient on --output out-slam-video/
```

Pass `--num-gpus P` to run the keyframe reconstruction across `P` CUDA GPUs on one host. Outputs include the full-sequence trajectory (`trajectory.npz`, TUM-format `trajectory_tum.txt`), per-pass keyframe NPZs (`keyframes_K_stop.npz`, …), optional `keyframes.ply` / `scene.glb`, and `summary.json`.
