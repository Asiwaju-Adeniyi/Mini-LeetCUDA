# Attention Kernels

CUDA implementations of attention mechanisms, starting with Flash Attention v1.

## Layout

| File | Target | Description |
|------|--------|-------------|
| `flashv1.cu` | SM90 (Hopper) | Flash Attention v1 with online softmax, bf16 |
| `toy.cu` | Any | Simple proof-of-concept attention for learning |

## Flash Attention v1

A CUDA implementation of Flash Attention v1 (Dao et al., 2022) for Hopper GPUs.
The kernel uses:

- **Tiled computation**: Br=64 queries, Bc=64 keys per tile
- **Online softmax**: Incremental max/sum tracking to avoid storing N×N attention matrix
- **bf16 storage**: Brain float 16 for Q, K, V, O
- **Shared memory**: ~82 KB per block (Q, K, V, S tiles + softmax state)

### Algorithm

```
for each query block i:
    load Q[i] to shared memory
    for each key/value block j:
        load K[j], V[j] to shared memory
        S = Q @ K^T                    # GEMM-I: attention scores
        (m_new, l_new) = online_softmax_update(S, m_old, l_old)
        P = exp(S - m_new)             # softmax numerator
        O = rescale(O_old) + P @ V     # GEMM-II: weighted values
    O = O / l                          # final normalization
```

### Benchmarks

**H100 (sm_90a) — Flash Attention v1 (B=2, H=8, d=64)**

GFLOP/s, median of 3 reps, 5 warmup + 50 timed launches each. FLOPs computed as
`4 × B × H × N² × d` (two matrix multiplications per attention: Q×K^T and softmax(S)×V).

| N (seq len) | Time (ms) | GFLOP/s | TFLOP/s |
|-------------|-----------|---------|---------|
| 128 | 0.143 | 470 | 0.47 |
| 256 | 0.277 | 970 | 0.97 |
| 512 | 0.546 | 1966 | 1.97 |
| 1024 | 1.628 | 2640 | 2.64 |
| 2048 | 6.493 | 2646 | 2.65 |
| 4096 | 26.056 | 2637 | 2.64 |

**Observations:**

1. **Throughput saturates around 2.6 TFLOP/s** at N≥1024. This is expected for a
   non-tensor-core implementation using scalar float operations.

2. **Linear scaling with N²**: Time scales as expected (4× per doubling of N),
   confirming O(N²) complexity but with constant factors from tiling.

3. **Correctness verified** against CPU reference at N≤512 (0 mismatches,
   max_abs_diff < 0.01).

### Performance Analysis

The current implementation is a **baseline SIMT kernel** (no WGMMA/tensor cores):

| Metric | Value | Notes |
|--------|-------|-------|
| Registers/thread | 44 | Low register pressure |
| Shared memory | 82 KB | Q + K + V + S tiles |
| Achieved occupancy | ~25% | Limited by shared memory |
| Peak @ 4096 | 2.64 TFLOP/s | ~2.7% of H100 BF16 TC peak |

**Why is it slow?**

This implementation uses **scalar float32 FMAs** for both GEMMs, not tensor cores.
The H100's BF16 tensor core peak is 989 TFLOP/s; this kernel reaches 2.6 TFLOP/s
(0.3%). A production Flash Attention kernel would use:

- WGMMA instructions (`wgmma.mma_async.m64n*k16`)
- TMA for async global→shared loads
- Warp specialization (producer/consumer)
- Multi-stage pipelining

### Comparison to References

| Implementation | Hardware | N=2048 (B=2, H=8, d=64) |
|----------------|----------|-------------------------|
| This kernel (flashv1) | H100 | 2.65 TFLOP/s |
| FlashAttention-2 (Dao) | A100 | ~180 TFLOP/s |
| cuDNN 8.9+ fused MHA | H100 | ~700 TFLOP/s |
| PyTorch SDPA | H100 | ~500 TFLOP/s |

The 100× gap is expected: this is a learning implementation, not optimized for
production. The goal is to understand the algorithm, not compete with cuDNN.

### Running

```bash
# Local (requires Hopper GPU)
nvcc -O3 -std=c++17 -arch=sm_90a attention/flashv1.cu -o flashv1 -lcublas
./flashv1 512     # N=512, B=2, H=8
./flashv1 2048 4 16  # N=2048, B=4, H=16

# Modal (remote H100)
modal run modal/run_cuda.py --suite attention --jobs flashv1 \
  --mode sweep --sizes 128,256,512,1024,2048,4096 --reps 3 --gpu h100a
```

## Roadmap

- [x] Flash Attention v1 baseline (scalar SIMT)
- [ ] Flash Attention v1 with WGMMA tensor cores
- [ ] Flash Attention v2 (better work partitioning)
- [ ] Multi-head attention with TMA loads
- [ ] Causal masking support
- [ ] Variable sequence length (packed batching)

## References

1. Dao et al., "FlashAttention: Fast and Memory-Efficient Exact Attention with
   IO-Awareness" (2022) — https://arxiv.org/abs/2205.14135
2. Dao, "FlashAttention-2: Faster Attention with Better Parallelism and Work
   Partitioning" (2023) — https://arxiv.org/abs/2307.08691
3. NVIDIA, "Accelerating Attention with CUTLASS" — CUTLASS examples
