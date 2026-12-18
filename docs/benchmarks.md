# Runtime and GPU Memory Benchmarks

End-to-end benchmarks of `LoopMapper.loop` with `624×416` input images (`1,014` patches + `17` special = `1,031` tokens/frame), running for 4 iterations (BF16 autocast for the encoder and aggregator, with `--tf32` enabled for FP32 ops). Peak GPU memory (`torch.cuda.max_memory_allocated`) includes the model weights on the GPU (**1.81 GiB** with `MemoryEfficientInference`'s default `quantize_weights=True` W8A16 trunk quantization, or 4.27 GiB under `Plain`) through the refinement loop and its decoded outputs; it does not depend on the number of iterations (2 and 8 iterations give the same peak at 100 frames).

## Accelerated single-GPU inference (NVIDIA A100 80 GB)

Measured on a single NVIDIA A100-SXM4-80GB with default `MemoryEfficientInference` W8A16 weight quantization (`quantize_weights=True`) alongside the unaccelerated `Plain` baseline on the same GPU:

### Peak GPU memory & runtime (NVIDIA A100 80 GB, `624×416`, 4 iterations)

| Mode | 1 frame | 16 frames | 100 frames | 500 frames | 1000 frames | 2000 frames |
|---|---|---|---|---|---|---|
| Plain (`accelerate="off", memory_efficient="off"`) | 4.45 GiB / 0.3 s | 6.02 GiB / 1.8 s | 12.62 GiB / 27.9 s | 45.95 GiB / 562.2 s | OOM | OOM |
| **Accelerated (`auto` / `balanced`, default)** | **1.99 GiB / 0.4 s** | **3.54 GiB / 1.2 s** | **7.90 GiB / 6.8 s** | **31.51 GiB / 41.3 s** | **22.05 GiB\* / 205.1 s\*** | **41.84 GiB\* / 539.0 s\*** |
| Accelerated (`low_vram` + `auto` memory) | 1.99 GiB / 0.4 s | 3.54 GiB / 1.3 s | 7.83 GiB / 6.9 s | 11.87 GiB\* / 99.5 s\* | 21.90 GiB\* / 216.9 s\* | 40.4 GiB\* / 537 s\* |
| Memory-efficient (`accelerate="off", memory_efficient="on"`) | 1.99 GiB / 0.5 s | 3.54 GiB / 1.9 s | 9.59 GiB / 28.8 s | — | — | — |
| Memory-efficient + offload (`accelerate="off", memory_efficient="offload"`) | 1.95 GiB / 0.5 s | 2.91 GiB / 3.5 s | 5.80 GiB\* / 38.6 s\* | — | — | — |

*\*Entries marked with `*` activate host RAM offload (`host_offload_above_patches = 1,000,000` for `balanced`/`sparse`, i.e. above 986 frames at `624×416`, and `250,000` patches for `low_vram`, i.e. above 246 frames; `0` for `offload`).*

### Key takeaways & quality retention

- **Hybrid dense / [ASAP3R](https://asap3r.github.io/) global attention + W8A16 trunk weights (`balanced` + `auto`, default):** Stores `image_encoder` and `aggregator` trunk `nn.Linear` weights as per-channel `int8` (`1.81 GiB` total model weights vs. `4.27 GiB` FP32 — saving `2.46 GiB` of parameter memory, or `~4.2 GiB` compared with `4.27 GiB` FP32 + `1.75 GiB` cached BF16 weights — with negligible pose, depth, or SLAM ATE impact), runs exact fused dense attention up to `53,248` tokens (`<= 51` frames at `624×416`), and switches above that threshold to clustered importance-sampled global attention (`max(1% of tokens, 2,560)` sampled patch keys per cluster with Horvitz-Thompson tail ratio correction and `4 -> 2 -> 1` cross-pass centroid warm-starting). At 500 frames on A100, `balanced` is **13.6× faster** than `Plain` (`41.3 s` vs `562.2 s`) at `31.51 GiB` peak VRAM, while **100 frames fits in 7.90 GiB** (8 GB GPUs) and **1,000 frames fits in 22.05 GiB** (24 GB GPUs).
- **Pure 1% sparse global attention (`sparse`):** Samples `1%` of tokens at all lengths (`dense_token_threshold=0`), speeding up 50–200 frame sequences at the cost of a small pose/depth trade-off on short sequences (`< 50` views). Above ~250 frames (`>= 257K` tokens), `1%` exceeds the `2,560`-key floor so `balanced` and `sparse` have identical compute and accuracy.
- **Consumer GPUs (`low_vram`):** Pairs W8A16 trunk weights with `16,384`-token chunks and host offload above `250K` patches — fitting **500 frames in 11.87 GiB** (12–16 GB GPUs) and **1,000 frames in 21.90 GiB** (24 GB GPUs).
- **End-to-end SLAM & multi-view accuracy:** Across 226 keyframe SLAM benchmarks and ~202k multi-view evaluations, the default `balanced` schedule retains dense LoopMap accuracy within `-0.08` multi-view Pose AUC@5° points, `-0.39` SLAM ATE AUC@5cm points, and `-0.09` Long-Context (512–2,048 views) Pose AUC@5° points, while achieving a **4.46× mean (2.70× median)** end-to-end wall-clock speedup on a single NVIDIA H100 (96 GB) across 27 matched SLAM sequences and completing long sequences on 1 GPU without multi-GPU sequence parallelism.
- **Multi-GPU sequence parallelism (`--num-gpus P` / `ParallelLoopMapper`):** `accelerate` and `memory_efficient` apply across `P` GPUs as well — sharding ViT encoding, frame blocks, local query clustering/attention, MLPs, and dense head decoding across ranks while exchanging global keys/values.

---

## Cross-platform benchmarks (AMD ROCm & Apple Silicon)

End-to-end measurements of `LoopMapper.loop` on the 1.1B checkpoint (`624×416`, 4 iterations) across non-CUDA accelerators:

| Hardware / Backend | Mode | Weights | 16 frames | 100 frames | 500 frames |
|---|---|---:|---|---|---|
| **AMD Instinct MI350X (ROCm 7.0, Triton 3.7)** | **`balanced` + `auto`** | `1.81 GiB` | **`0.4 s` / `3.73 GiB`** | **`2.7 s` / `7.97 GiB`** | **`19.5 s` / `31.57 GiB`** |
| AMD Instinct MI350X (ROCm unaccelerated) | `off` + `on` (dense) | `1.81 GiB` | `0.6 s` / `3.73 GiB` | `8.0 s` / `9.65 GiB` | — |
| **Apple M5 Max 64 GB (PyTorch MPS)** | **`balanced` + `auto`** | `1.74 GiB` | `6.0 s` / `5.14 GiB` | — | — |
| Apple M5 Max 64 GB (PyTorch MPS plain) | `off` + `off` | `4.27 GiB` | `5.4 s` / `7.16 GiB` | `160.2 s` / `20.37 GiB` | — |
| **Apple M5 Max 64 GB (Native MLX)** | **`balanced` + `auto`** | **`0.90 GiB`** | `6.7 s` / `6.88 GiB` | `233.4 s` / `12.30 GiB` *(dense)* | — |

On AMD MI350X, all 13 Triton kernels run natively (`3.0×` faster than MI350X dense at 100 frames and `2.1–3.0×` faster than A100 across 16–500 frames, with `0.039%` median depth difference vs. ROCm PyTorch). On Apple Silicon MPS, portable PyTorch ASAP3R surpasses dense MPS SDPA per global-attention layer above ~140 frames (`1.34×` faster at 200 frames) while keeping W8A16 weights at `1.74 GiB` (`0.90 GiB` with native MLX).

---

## Unaccelerated dense schedules (NVIDIA H200 141 GB)

Reference measurements of the unaccelerated dense PyTorch schedules (`--accelerate off`) on a single NVIDIA H200 (141 GB):

### Peak GPU memory (GiB, NVIDIA H200 141 GB)

| Input Frames | 1 | 10 | 25 | 50 | 100 | 200 | 300 | 400 | 500 | 750 | 1000 | 1500 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain (`--accelerate off --memory-efficient off`) | 4.45 | 5.54 | 6.36 | 8.44 | 12.61 | 20.94 | 29.27 | 37.60 | 45.94 | 66.78 | 87.61 | 129.28 | OOM |
| Memory-efficient (`--accelerate off --memory-efficient on`) | 4.46 | 5.58 | 6.76 | 9.24 | 12.04 | 16.81 | 22.32 | 26.96 | 32.48 | 44.95 | 57.43 | 82.37 | 107.33 |
| Memory-efficient + host offload (`--accelerate off --memory-efficient offload`) | 4.42 | 5.19 | 5.87 | 7.47 | 8.25 | 8.99 | 10.71 | 11.32 | 13.04 | 15.68 | 18.31 | 23.58 | 28.85 |

### Runtime (s, 4 iterations, NVIDIA H200 141 GB)

| Input Frames | 1 | 10 | 25 | 50 | 100 | 200 | 300 | 400 | 500 | 750 | 1000 | 1500 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain (`--accelerate off --memory-efficient off`) | 0.27 | 0.62 | 1.45 | 3.70 | 11.1 | 38.1 | 81.4 | 142 | 222 | 503 | 899 | 2086 | OOM |
| Memory-efficient (`--accelerate off --memory-efficient on`) | 0.32 | 0.68 | 1.60 | 3.99 | 11.8 | 39.2 | 82.5 | 141 | 216 | 476 | 835 | 1868 | 3371 |
| Memory-efficient + host offload (`--accelerate off --memory-efficient offload`) | 0.37 | 1.86 | 4.64 | 9.91 | 23.7 | 62.5 | 117 | 189 | 279 | 579 | 968 | 2061 | 3605 |

## Measurement notes

- **Allocated vs. reserved VRAM:** Peak memory is PyTorch's peak allocated memory (`torch.cuda.max_memory_allocated`). The caching allocator can reserve more (at 1,000 frames: 33.1 GiB reserved for `Accelerated (auto)`, and 136.2, 65.6, and 25.3 GiB on H200 for the three unaccelerated rows). `OOM` indicates out of memory on that GPU.
- **W8A16 trunk weights vs. BF16 weight cache:** By default (`MemoryEfficientInference.quantize_weights=True`), `LoopMapper` stores trunk `nn.Linear` weights inside `image_encoder` and `aggregator` on CUDA as per-channel symmetric `int8` (`1.81 GiB` total model weights vs. `4.27 GiB` FP32) and dequantizes per chunk into `bfloat16` via Triton on SM80+ GPUs (or PyTorch on older GPUs / without Triton). When `--no-quantize-weights` (`quantize_weights=False`) is passed at construction, `balanced` and `sparse` pre-cache contiguous BF16 linear weights (`precache_bf16_weights=True`, ~1.7 GiB) while `low_vram` sets `precache_bf16_weights=False`.
- **Host RAM:** The values above are GPU peaks, not system-wide memory limits. The 2,000-frame synthetic FP32 input alone takes about 5.8 GiB of host RAM, and host offload moves image tokens, latent state, and cached layers into host RAM.
- **Schedules:** The H200 reference tables above were recorded prior to default W8A16 weight quantization (`quantize_weights=False`), where unaccelerated *Memory-efficient* (`memory_efficient="on"`) is bitwise identical to `Plain` on CUDA (see [model contracts](model.md) for chunk-tail and device caveats). With default W8A16 (`quantize_weights=True`) and/or `AcceleratedInference`, results agree within W8A16 / BF16 / sampling tolerance rather than bitwise; multi-GPU sampled attention uses per-rank query shards and RNG streams, so only dense or unaccelerated schedules are independent of GPU count `P` up to tolerance.
- **Timing:** Runtime covers the refinement loop alone after checkpoint loading and a short warmup.

## Reproducing the benchmark

```bash
# Default accelerated ("balanced") + auto memory schedule:
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --frames 1 10 25 50 100 200 300 400 500 750 1000 1500 2000

# Sparse or low-VRAM accelerated schedules:
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --accelerate sparse --frames 1 10 25 50 100 200 300 400 500 750 1000 1500 2000
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --accelerate low_vram --frames 1 10 25 50 100 200 300 400 500 750 1000 1500 2000

# Plain, unquantized Memory-efficient, or Memory-efficient + host offload dense baselines:
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --accelerate off --memory-efficient off --frames 1 10 25 50 100 200 300 400 500 750 1000 1500
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 --no-quantize-weights \
    --accelerate off --memory-efficient on --frames 1 10 25 50 100 200 300 400 500 750 1000 1500 2000
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 --no-quantize-weights \
    --accelerate off --memory-efficient offload --frames 1 10 25 50 100 200 300 400 500 750 1000 1500 2000
```

Pass `--device {cuda,xpu,mps,mlx,cpu}`, `--accelerate {auto,balanced,sparse,low_vram,off}`, `--memory-efficient {auto,on,offload,low_vram,off}`, or `--num-gpus P` for other configurations. The command prints one JSON record per frame count (checkpoint-load peaks, peak allocated and reserved device memory, host input size, TF32 flags, and runtime) and stops at the first OOM.
