# Runtime and GPU Memory Benchmarks

End-to-end benchmarks of `LoopMapper.loop` at the default `long_side=512` resolution for 3:2 photos (`512×336` input images: `672` patches + `17` special = `689` tokens/frame), running for 4 iterations (BF16 autocast for the encoder and aggregator, with `--tf32` enabled for FP32 ops) on a single **NVIDIA A100-SXM4-80GB** GPU. Peak GPU memory (`torch.cuda.max_memory_allocated`) includes the model weights on the GPU (**1.81 GiB** with `MemoryEfficientInference`'s default `quantize_weights=True` W8A16 trunk quantization, or 4.27 GiB under `Plain`) through the refinement loop and its decoded outputs; it does not depend on the number of iterations (2 and 8 iterations give the same peak at 100 frames).

## Accelerated single-GPU inference (NVIDIA A100 80 GB)

Measured on a single NVIDIA A100-SXM4-80GB with default `MemoryEfficientInference` W8A16 weight quantization (`quantize_weights=True`) alongside the unaccelerated `Plain` baseline on the same GPU:

### Peak GPU memory & runtime (NVIDIA A100 80 GB, `512×336`, 4 iterations)

| Mode | 1 frame | 16 frames | 100 frames | 500 frames | 1000 frames | 2000 frames |
|---|---|---|---|---|---|---|
| Plain (`accelerate="off", memory_efficient="off"`) | 4.39 GiB / 0.3 s | 5.38 GiB / 1.1 s | 9.84 GiB / 13.8 s | 32.09 GiB / 253.6 s | 59.89 GiB / 993.0 s | OOM |
| **Accelerated (`auto` / `balanced`, default)** | **1.94 GiB / 0.4 s** | **2.97 GiB / 0.9 s** | **5.96 GiB / 4.6 s** | **21.68 GiB / 28.2 s** | **41.47 GiB / 68.2 s** | **28.52 GiB\* / 335.1 s\*** |
| Accelerated (`low_vram` + `auto` memory) | 1.94 GiB / 0.4 s | 2.97 GiB / 0.7 s | 5.84 GiB / 4.1 s | 8.55 GiB\* / 61.7 s\* | 15.27 GiB\* / 135.4 s\* | 28.55 GiB\* / 330.4 s\* |
| Memory-efficient (`accelerate="off", memory_efficient="on"`) | 1.94 GiB / 0.5 s | 2.97 GiB / 1.2 s | 7.46 GiB / 14.5 s | 21.17 GiB / 255.6 s | 38.12 GiB / 969.0 s | — |
| Memory-efficient + offload (`accelerate="off", memory_efficient="offload"`) | 1.91 GiB\* / 0.6 s\* | 2.55 GiB\* / 2.2 s\* | 4.85 GiB\* / 19.9 s\* | 8.09 GiB\* / 286.5 s\* | 11.97 GiB\* / 1019.8 s\* | — |

*\*Entries marked with `*` activate host RAM offload (`host_offload_above_patches = 1,000,000` for `balanced`/`sparse`, i.e. above 1,488 frames at `512×336`, and `250,000` patches for `low_vram`, i.e. above 372 frames; `0` for `offload`). Unaccelerated dense sweeps are capped at 1,000 frames.*

### Key takeaways & quality retention

- **Hybrid dense / [ASAP3R](https://asap3r.github.io/) global attention + W8A16 trunk weights (`balanced` + `auto`, default):** Stores `image_encoder` and `aggregator` trunk `nn.Linear` weights as per-channel `int8` (`1.81 GiB` total model weights vs. `4.27 GiB` FP32 — saving `2.46 GiB` of parameter memory, or `~4.2 GiB` compared with `4.27 GiB` FP32 + `1.75 GiB` cached BF16 weights — with negligible pose, depth, or SLAM ATE impact), runs exact fused dense attention up to `53,248` tokens (`<= 77` frames at `512×336`), and switches above that threshold to clustered importance-sampled global attention (`max(1% of tokens, 2,560)` sampled patch keys per cluster with Horvitz-Thompson tail ratio correction and `4 -> 2 -> 1` cross-pass centroid warm-starting). On A100 at `512×336`, `balanced` is **9.0× faster** than `Plain` at 500 frames (`28.2 s` vs `253.6 s`, `21.68 GiB` peak VRAM) and **14.6× faster** at 1,000 frames (`68.2 s` vs `993.0 s`, `41.47 GiB` peak VRAM, no host offload), while **100 frames fits in 5.96 GiB** (8 GB GPUs) and **2,000 frames fits in 28.52 GiB** with automatic host offload.
- **Pure 1% sparse global attention (`sparse`):** Samples `1%` of tokens at all lengths (`dense_token_threshold=0`), speeding up 50–200 frame sequences at the cost of a small pose/depth trade-off on short sequences (`< 50` views). Above ~372 frames (`>= 256K` tokens at `512×336`), `1%` exceeds the `2,560`-key floor so `balanced` and `sparse` have identical compute and accuracy.
- **Consumer GPUs (`low_vram`):** Pairs W8A16 trunk weights with `16,384`-token chunks and host offload above `250K` patches — fitting **500 frames in 8.55 GiB** (12 GB GPUs) and **1,000 frames in 15.27 GiB** (16 GB GPUs).
- **End-to-end SLAM & multi-view accuracy:** Across 226 keyframe SLAM benchmarks and ~202k multi-view evaluations, the default `balanced` schedule retains dense LoopMap accuracy within `-0.08` multi-view Pose AUC@5° points, `-0.39` SLAM ATE AUC@5cm points, and `-0.09` Long-Context (512–2,048 views) Pose AUC@5° points, while achieving a **4.46× mean (2.70× median)** end-to-end wall-clock speedup on a single NVIDIA H100 (96 GB) across 27 matched SLAM sequences and completing long sequences on 1 GPU without multi-GPU sequence parallelism.
- **Multi-GPU sequence parallelism (`--num-gpus P` / `ParallelLoopMapper`):** `accelerate` and `memory_efficient` apply across `P` GPUs as well — sharding ViT encoding, frame blocks, local query clustering/attention, MLPs, and dense head decoding across ranks while exchanging global keys/values.

---

## Detailed schedule sweep (NVIDIA A100 80 GB, `512×336`, 4 iterations)

Full frame-count sweep on the same NVIDIA A100-SXM4-80GB GPU (`Plain` uses FP32 weights; all other schedules use default W8A16 trunk quantization):

### Peak GPU memory (GiB, NVIDIA A100 80 GB)

| Input Frames | 1 | 10 | 25 | 50 | 100 | 200 | 300 | 400 | 500 | 750 | 1000 | 1500 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Accelerated (`auto` / `balanced`, default)** | **1.94** | **2.78** | **3.23** | **3.95** | **5.96** | **9.93** | **13.83** | **17.73** | **21.68** | **31.59** | **41.47** | **21.95\*** | **28.52\*** |
| Accelerated (`low_vram` + `auto` memory) | 1.94 | 2.78 | 3.23 | 3.96 | 5.84 | 9.84 | 13.78 | 7.26\* | 8.55\* | 11.95\* | 15.27\* | 21.97\* | 28.55\* |
| Plain (`--accelerate off --memory-efficient off`) | 4.39 | 5.21 | 5.67 | 7.07 | 9.84 | 15.40 | 20.97 | 26.53 | 32.09 | 45.99 | 59.89 | OOM | OOM |
| Memory-efficient (`--accelerate off --memory-efficient on`) | 1.94 | 2.78 | 3.48 | 5.14 | 7.46 | 10.99 | 14.38 | 17.77 | 21.17 | 30.08 | 38.12 | — | — |
| Memory-efficient + host offload (`--accelerate off --memory-efficient offload`) | 1.91\* | 2.52\* | 2.89\* | 3.96\* | 4.85\* | 5.76\* | 6.53\* | 7.31\* | 8.09\* | 10.59\* | 11.97\* | — | — |

### Runtime (s, 4 iterations, NVIDIA A100 80 GB)

| Input Frames | 1 | 10 | 25 | 50 | 100 | 200 | 300 | 400 | 500 | 750 | 1000 | 1500 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Accelerated (`auto` / `balanced`, default)** | **0.4** | **0.4** | **1.2** | **3.5** | **4.6** | **14.1** | **14.3** | **23.7** | **28.2** | **45.2** | **68.2** | **228.8\*** | **335.1\*** |
| Accelerated (`low_vram` + `auto` memory) | 0.4 | 0.4 | 1.3 | 2.3 | 4.1 | 9.1 | 14.3 | 47.5\* | 61.7\* | 96.8\* | 135.4\* | 224.4\* | 330.4\* |
| Plain (`--accelerate off --memory-efficient off`) | 0.3 | 0.6 | 1.8 | 4.7 | 13.8 | 45.8 | 96.4 | 165.4 | 253.6 | 560.7 | 993.0 | OOM | OOM |
| Memory-efficient (`--accelerate off --memory-efficient on`) | 0.5 | 0.7 | 2.0 | 5.0 | 14.5 | 47.5 | 99.0 | 168.6 | 255.6 | 555.8 | 969.0 | — | — |
| Memory-efficient + host offload (`--accelerate off --memory-efficient offload`) | 0.6\* | 1.3\* | 3.6\* | 7.8\* | 19.9\* | 59.8\* | 117.5\* | 192.6\* | 286.5\* | 596.6\* | 1019.8\* | — | — |

---

## Cross-platform backends (AMD ROCm & Apple Silicon)

The same `LoopMapper` schedules run across non-NVIDIA accelerators via `loopmap-benchmark-memory --device {cuda,xpu,mps,mlx,cpu}`:

- **AMD ROCm (`--device cuda`):** All 13 Triton kernels run natively under ROCm Triton with W8A16 weights (`1.81 GiB`).
- **Apple Silicon (`--device mps` / `--device mlx`):** PyTorch MPS runs portable PyTorch ASAP3R with W8A16 weights (`1.74 GiB`), while native MLX (`pip install -e ".[mlx]"`) uses native MLX quantization (`0.90 GiB` weights).

## Measurement notes

- **Allocated vs. reserved VRAM:** Peak memory is PyTorch's peak allocated memory (`torch.cuda.max_memory_allocated`). The caching allocator can reserve more (at 1,000 frames on A100 80 GB: `44.9 GiB` reserved for `Accelerated (auto)`, `19.6 GiB` for `low_vram`, and `73.8`, `41.6`, and `17.3 GiB` for `Plain`, `Memory-efficient`, and `Memory-efficient + offload`). `OOM` indicates out of memory on that GPU.
- **W8A16 trunk weights vs. BF16 weight cache:** By default (`MemoryEfficientInference.quantize_weights=True`), `LoopMapper` stores trunk `nn.Linear` weights inside `image_encoder` and `aggregator` on CUDA as per-channel symmetric `int8` (`1.81 GiB` total model weights vs. `4.27 GiB` FP32) and dequantizes per chunk into `bfloat16` via Triton on SM80+ GPUs (or PyTorch on older GPUs / without Triton). When `--no-quantize-weights` (`quantize_weights=False`) is passed at construction, `balanced` and `sparse` pre-cache contiguous BF16 linear weights (`precache_bf16_weights=True`, ~1.7 GiB) while `low_vram` sets `precache_bf16_weights=False`.
- **Host RAM:** The values above are GPU peaks, not system-wide memory limits. The 2,000-frame synthetic FP32 input at `512×336` alone takes `3.85 GiB` of host RAM, and host offload moves image tokens, latent state, and cached layers into host RAM.
- **Schedules:** Unaccelerated *Memory-efficient* (`memory_efficient="on"`, `--no-quantize-weights`) is bitwise identical to `Plain` on CUDA (see [model contracts](model.md) for chunk-tail and device caveats). With default W8A16 (`quantize_weights=True`) and/or `AcceleratedInference`, results agree within W8A16 / BF16 / sampling tolerance rather than bitwise; multi-GPU sampled attention uses per-rank query shards and RNG streams, so only dense or unaccelerated schedules are independent of GPU count `P` up to tolerance.
- **Timing:** Runtime covers the refinement loop alone after checkpoint loading and warm Triton JIT compilation.

## Reproducing the benchmark

```bash
# Default accelerated ("balanced") + auto memory schedule (512x336 default):
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --frames 1 10 25 50 100 200 300 400 500 750 1000 1500 2000

# Sparse or low-VRAM accelerated schedules:
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --accelerate sparse --frames 1 10 25 50 100 200 300 400 500 750 1000 1500 2000
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --accelerate low_vram --frames 1 10 25 50 100 200 300 400 500 750 1000 1500 2000

# Plain, Memory-efficient, or Memory-efficient + host offload dense baselines:
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --accelerate off --memory-efficient off --frames 1 10 25 50 100 200 300 400 500 750 1000 1500
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --accelerate off --memory-efficient on --frames 1 10 25 50 100 200 300 400 500 750 1000
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --accelerate off --memory-efficient offload --frames 1 10 25 50 100 200 300 400 500 750 1000
```

Pass `--width W --height H`, `--device {cuda,xpu,mps,mlx,cpu}`, `--accelerate {auto,balanced,sparse,low_vram,off}`, `--memory-efficient {auto,on,offload,low_vram,off}`, `--no-quantize-weights`, or `--num-gpus P` for other configurations. The command prints one JSON record per frame count (checkpoint-load peaks, peak allocated and reserved device memory, host input size, TF32 flags, and runtime) and stops at the first OOM.
