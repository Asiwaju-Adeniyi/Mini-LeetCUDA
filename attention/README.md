# Attention Kernels

Learning implementations of attention mechanisms. Not optimized for production.

## Flash Attention v1

Baseline SIMT kernel with online softmax (no tensor cores). Tiles: Br=64, Bc=64.

**H100 (sm_90a) — B=2, H=8, d=64**

| N | Time (ms) | TFLOP/s |
|---|-----------|---------|
| 128 | 0.143 | 0.47 |
| 256 | 0.277 | 0.97 |
| 512 | 0.546 | 1.97 |
| 1024 | 1.628 | 2.64 |
| 2048 | 6.493 | 2.65 |
| 4096 | 26.056 | 2.64 |

```bash
modal run modal/run_cuda.py --suite attention --jobs flashv1 \
  --mode sweep --sizes 128,256,512,1024,2048,4096 --reps 3 --gpu h100a
```
