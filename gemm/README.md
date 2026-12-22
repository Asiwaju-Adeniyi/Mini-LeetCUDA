# GEMM: Ampere, Hopper

## NOTE: Kernels 1-5 Are Handwritten For Learning Purposes but Claude helped push the remaining kernels to beat CuBLAS. Also other stuff like host harnesses, benchmark codes, README, etc. are written (and will be written) by agents.

Square GEMM, `M = N = K`. Each kernel is listed at its best-performing size,
next to cuBLAS at that same size. `% of peak` is against the GPU's dense
spec-sheet peak for the instruction path used.

Nsight Compute profiles and their write-ups are in [`NCU.md`](NCU.md).

## Ampere (SIMT, A10 sm_86)

Peak: 31.2 TFLOP/s FP32 (CUDA cores). Every kernel uses scalar FMA, so all are
measured against the FP32 peak. The faster of each kernel's fp32/fp16 versions
is shown; fp16 means fp16 storage with fp32 accumulation, no tensor cores.
cuBLAS is SGEMM for fp32 and HGEMM (tensor cores) for fp16. Median of 3 reps.

| kernel | precision | best size | TFLOP/s | cuBLAS TFLOP/s | % of cuBLAS | % of peak |
|---|---|---|---|---|---|---|
| naive | fp32 | 512 | 1.73 | 9.82 | 17.6 | 5.5 |
| shared | fp16 | 1024 | 2.29 | 76.15 | 3.0 | 7.4 |
| blocktiling 1D | fp32 | 1024 | 5.76 | 12.72 | 45.3 | 18.5 |
| blocktiling 2D | fp32 | 2048 | 11.79 | 16.38 | 72.0 | 37.8 |

## Hopper (WGMMA + TMA, H100 sm_90a)

Peak: 989.4 TFLOP/s dense BF16 (tensor cores). cuBLAS is HGEMM measured in the
same run as the kernel. Median of 5 reps.

| kernel | what it adds | best size | TFLOP/s | cuBLAS TFLOP/s | % of cuBLAS | % of peak |
|---|---|---|---|---|---|---|
| kernel1 | 64×64×64 tile, 1 warpgroup, `m64n64k16` | 4096 | 279.17 | 770.47 | 36.2 | 28.2 |
| kernel2 | 128×128×64 tile, 2 warpgroups, `m64n128k16` | 2048 | 431.74 | 690.85 | 62.5 | 43.6 |
| kernel3 | warp specialization, 2-stage ring buffer | 2048 | 432.63 | 690.85 | 62.6 | 43.7 |
| kernel4 | warp specialization variant | 2048 | 430.40 | 686.78 | 62.7 | 43.5 |
| kernel5 | 128×256×64 tile, 2 consumer warpgroups, `m64n256k16` | 8192 | 601.40 | 745.08 | 80.7 | 60.8 |
| kernel6 | persistent CTAs, grouped 16×8 tile order (L2 reuse) | 8192 | 645.72 | 745.08 | 86.7 | 65.3 |
| kernel7 | PTX mbarriers with parity waits | 8192 | 619.06 | 719.06 | 86.1 | 62.6 |
| kernel8 | 2×1 thread-block clusters, B tile TMA-multicast to both SMs, 4-stage queue | 8192 | 765.82 | 753.60 | 101.6 | 77.4 |
| kernel9 | micro-opts: no accumulator reset (scale-d), reordered stores, `__stwt` | 8192 | 729.73 | 717.04 | 101.8 | 73.8 |
| kernel10 | async stores: tile staged in SMEM, written to C by TMA; 3-stage queue | 8192 | 789.85 | 743.39 | 106.3 | 79.8 |
| kernel11 | Hilbert-curve tile order across cluster tiles | 8192 | 769.22 | 744.78 | 103.3 | 77.7 |

kernel1–kernel4 were measured up to 4096³; kernel5–kernel11 up to 8192³.
kernel8 and kernel9 at 8192³ are level with cuBLAS within run-to-run spread
(kernel8 747.7–799.3, kernel9 719.2–753.9 TFLOP/s across reps).
kernel10 and kernel11 are ahead of cuBLAS at 8192³ in every rep (kernel10
764.6–792.0 vs cuBLAS 718.4–760.4; kernel11 763.9–774.9 vs cuBLAS
731.4–761.4 TFLOP/s). SM clock snapshots in the kernel11 run dipped as low as
1560 MHz at 8192³, so treat that margin as approximate.
Reports: kernel1–3 `modal/reports/20261217T173927Z/`, kernel4
`20261221T170249Z/`, kernel5–6 `20261222T075753Z/`, kernel7
`20261222T091141Z/`, kernel8 `20261222T132136Z/`, kernel9
`20261222T143752Z/`, kernel10 `20261222T145222Z/`, kernel11
`20261222T150201Z/`.
