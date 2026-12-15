# Runtime and GPU Memory

End-to-end benchmarks of `LoopMapper.loop` on a single NVIDIA H200 (141 GB) with `624×416` input images, running for 4 iterations (BF16 autocast for the encoder and aggregator, with `--tf32` enabled for FP32 ops). Peak GPU memory includes the model weights on the GPU (4.27 GiB) through the refinement loop and its decoded outputs; it does not depend on the number of iterations (2 and 8 iterations give the same peak at 100 frames).

## Peak GPU memory (GiB)

| Input Frames | 1 | 10 | 25 | 50 | 100 | 200 | 300 | 400 | 500 | 750 | 1000 | 1500 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain | 4.45 | 5.54 | 6.36 | 8.44 | 12.61 | 20.94 | 29.27 | 37.60 | 45.94 | 66.78 | 87.61 | 129.28 | OOM |
| Memory-efficient | 4.46 | 5.58 | 6.76 | 9.24 | 12.04 | 16.81 | 22.32 | 26.96 | 32.48 | 44.95 | 57.43 | 82.37 | 107.33 |
| Memory-efficient + host offload | 4.42 | 5.19 | 5.87 | 7.47 | 8.25 | 8.99 | 10.71 | 11.32 | 13.04 | 15.68 | 18.31 | 23.58 | 28.85 |

## Runtime (s, 4 iterations)

| Input Frames | 1 | 10 | 25 | 50 | 100 | 200 | 300 | 400 | 500 | 750 | 1000 | 1500 | 2000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plain | 0.27 | 0.62 | 1.45 | 3.70 | 11.1 | 38.1 | 81.4 | 142 | 222 | 503 | 899 | 2086 | OOM |
| Memory-efficient | 0.32 | 0.68 | 1.60 | 3.99 | 11.8 | 39.2 | 82.5 | 141 | 216 | 476 | 835 | 1868 | 3371 |
| Memory-efficient + host offload | 0.37 | 1.86 | 4.64 | 9.91 | 23.7 | 62.5 | 117 | 189 | 279 | 579 | 968 | 2061 | 3605 |

## Measurement notes

- **Allocated vs. reserved VRAM:** Peak memory is PyTorch's peak allocated memory (`torch.cuda.max_memory_allocated`). The caching allocator can reserve more (at 1,000 frames: 136.2, 65.6, and 25.3 GiB). `OOM` indicates out of memory on the 141 GB GPU.
- **Host RAM:** The values above are GPU peaks, not system-wide memory limits. The 2,000-frame synthetic FP32 input alone takes about 5.8 GiB of host RAM, and host offload moves image tokens, latent state, and cached layers into host RAM.
- **Schedules:** *Memory-efficient* is `MemoryEfficientInference()` (bitwise identical on CUDA in our H200 benchmark; see [model contracts](model.md) for chunk-tail and device caveats). *Host offload* is `MemoryEfficientInference(host_offload_above_patches=0)`.
- **Timing:** Runtime covers the refinement loop alone after checkpoint loading and a short warmup.

## Reproducing the benchmark

```bash
# Default accelerated ("balanced") + chunked memory schedule:
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --frames 1 10 25 50 100 200 300 400 500 750 1000 1500 2000

# Plain, Memory-efficient, or Memory-efficient + host offload dense baselines:
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --accelerate off --memory-efficient off --frames 1 10 25 50 100 200 300 400 500 750 1000 1500
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --accelerate off --memory-efficient on --frames 1 10 25 50 100 200 300 400 500 750 1000 1500 2000
loopmap-benchmark-memory --checkpoint loopmap.safetensors --tf32 \
    --accelerate off --memory-efficient offload --frames 1 10 25 50 100 200 300 400 500 750 1000 1500 2000
```

Pass `--accelerate {auto,balanced,sparse,low_vram,off}`, `--memory-efficient {auto,on,offload,low_vram,off}`, or `--num-gpus P` for other configurations. The command prints one JSON record per frame count (checkpoint-load peaks, peak allocated and reserved GPU memory, host input size, TF32 flags, and runtime) and stops at the first CUDA OOM.
