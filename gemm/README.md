# GEMM: Ampere, Hopper

## NOTE: All Kernels Are Handwritten For Learning Purposes while other stuff like host harnesses, benchmark codes, README, etc. are written (and will be written) by agents.

Square GEMM, `M = N = K`. `% of cuBLAS` is against the cuBLAS baseline measured
in the same table; `% of peak` is against the dense spec-sheet peak for the
instruction path used: FP32 CUDA-core peak for the SIMT kernels and cuBLAS SGEMM
(A10 31.2, H100 66.9, B200 80 TFLOP/s), BF16/FP16 tensor-core peak for the
WGMMA kernels and cuBLAS HGEMM (A10 250, H100 989.4, B200 2250 TFLOP/s).

Nsight Compute profiles and their write-ups are in [`NCU.md`](NCU.md).

## Ampere (SIMT ladder)

GFLOP/s, median of 3 reps. The `*_f16` kernels use fp16 storage with fp32
scalar accumulation (no tensor cores).

### A10 (sm_86)

fp32:

| size | naive | shared | blocktiling 1D | blocktiling 2D | cuBLAS SGEMM |
|---|---|---|---|---|---|
| 128 | 719 | 441 | 255 | 121 | 684 |
| 256 | 1380 | 1914 | 1095 | 609 | 3948 |
| 512 | 1730 | 2169 | 4514 | 2785 | 9818 |
| 1024 | 1556 | 2291 | 5761 | 8594 | 12723 |
| 2048 | 1238 | 2020 | 4931 | **11789** | 16384 |
| 4096 | 1270 | 1955 | 4815 | **11061** | 12555 |
| **% of cuBLAS @ 4096³** | 10.1 | 15.6 | 38.4 | **88.1** | 100 |
| **% of FP32 peak @ 4096³** | 4.1 | 6.3 | 15.4 | **35.5** | 40.2 |

fp16:

| size | naive | shared | blocktiling 1D | blocktiling 2D | cuBLAS HGEMM (tensor cores) |
|---|---|---|---|---|---|
| 128 | 454 | 437 | 234 | 138 | 493 |
| 256 | 1137 | 1894 | 998 | 634 | 3874 |
| 512 | 1615 | 2142 | 4113 | 2739 | 37556 |
| 1024 | 1639 | 2294 | 5628 | 10309 | 76151 |
| 2048 | 1298 | 1951 | 5355 | **10841** | 83894 |
| 4096 | 1238 | 1880 | 5153 | **10549** | 59370 |
| **% of cuBLAS @ 4096³** | 2.1 | 3.2 | 8.7 | **17.8** | 100 |
| **% of peak @ 4096³** | 4.0 | 6.0 | 16.5 | **33.8** | 23.7 (TC) |

### H100 (sm_90)

fp32:

| size | naive | shared | blocktiling 1D | blocktiling 2D | cuBLAS SGEMM |
|---|---|---|---|---|---|
| 128 | 649 | 678 | 292 | 139 | 522 |
| 256 | 3045 | 3204 | 1271 | 691 | 2993 |
| 512 | 4635 | 8155 | 5255 | 2991 | 17885 |
| 1024 | 5102 | 9184 | 16244 | 12972 | 38192 |
| 2048 | 5483 | 9323 | 15744 | **32668** | 50807 |
| 4096 | 5430 | 9135 | 13644 | **33564** | 52137 |
| **% of cuBLAS @ 4096³** | 10.4 | 17.5 | 26.2 | **64.4** | 100 |
| **% of FP32 peak @ 4096³** | 8.1 | 13.7 | 20.4 | **50.2** | 77.9 |

fp16:

| size | naive | shared | blocktiling 1D | blocktiling 2D | cuBLAS HGEMM (tensor cores) |
|---|---|---|---|---|---|
| 128 | 467 | 675 | 256 | 154 | 480 |
| 256 | 2144 | 3238 | 1115 | 705 | 3822 |
| 512 | 3995 | 8556 | 4572 | 3016 | 30210 |
| 1024 | 4405 | 9583 | 13321 | 12458 | 228106 |
| 2048 | 4617 | 9936 | 15508 | **29703** | 622228 |
| 4096 | 4739 | 9641 | 15661 | **30443** | 700307 |
| **% of cuBLAS @ 4096³** | 0.7 | 1.4 | 2.2 | **4.3** | 100 |
| **% of peak @ 4096³** | 7.1 | 14.4 | 23.4 | **45.5** | 70.8 (TC) |

### B200 (sm_100)

fp32:

| size | naive | shared | blocktiling 1D | blocktiling 2D | cuBLAS SGEMM |
|---|---|---|---|---|---|
| 128 | 752 | 702 | 296 | 148 | 733 |
| 256 | 3364 | 3280 | 1244 | 711 | 4623 |
| 512 | 5224 | 8097 | 5087 | 3157 | 21607 |
| 1024 | 5568 | 10384 | 15140 | 13219 | 47579 |
| 2048 | 6030 | 10668 | 17794 | **35293** | 55861 |
| 4096 | 6166 | 10568 | 14810 | **36327** | 63561 |
| **% of cuBLAS @ 4096³** | 9.7 | 16.6 | 23.3 | **57.1** | 100 |
| **% of FP32 peak @ 4096³** | 7.7 | 13.2 | 18.5 | **45.4** | 79.5 |

fp16:

| size | naive | shared | blocktiling 1D | blocktiling 2D | cuBLAS HGEMM (tensor cores) |
|---|---|---|---|---|---|
| 128 | 670 | 705 | 274 | 153 | 696 |
| 256 | 2875 | 3284 | 1153 | 697 | 4577 |
| 512 | 4353 | 8481 | 4684 | 2991 | 40474 |
| 1024 | 4789 | 10890 | 12512 | 12232 | 302265 |
| 2048 | 4920 | 11267 | 17184 | **25301** | 1185774 |
| 4096 | 5136 | 11445 | 18194 | **27694** | 1482885 |
| **% of cuBLAS @ 4096³** | 0.3 | 0.8 | 1.2 | **1.9** | 100 |
| **% of peak @ 4096³** | 6.4 | 14.3 | 22.7 | **34.6** | 65.9 (TC) |

## Hopper (WGMMA + TMA)

H100 (sm_90a, CUDA 13.3.1). TFLOP/s, median of 5 reps.

| size | kernel1 (64×64, 1 WG) | kernel2 (128×128, 2 WG) | kernel3 (warp spec) | kernel4 | kernel5 (128×256, 2 consumers) | cuBLAS HGEMM |
|---|---|---|---|---|---|---|
| 128 | **0.96** | 0.69 | 0.77 | — | — | 0.73 |
| 256 | **6.28** | 4.44 | 5.22 | 5.14† | 3.53 | 5.15 |
| 512 | **35.12** | 24.88 | 32.07 | 32.06† | 20.68 | 46.08 |
| 1024 | 146.62 | 121.08 | 173.04 | **173.25†** | 112.77 | 294.36 |
| 2048 | 277.03 | 431.74 | 432.63 | 430.40† | **512.13** | 690.85 |
| 4096 | 279.17 | 412.46 | 415.28 | 417.03 | **583.71** | 770.47 |
| **4096³ time (ms)** | 0.492 | 0.333 | 0.331 | 0.330 | **0.235** | 0.178 |
| **% of cuBLAS @ 4096³** | 36.2 | 53.5 | 53.9 | 54.1 | **75.8** | 100 |
| **% of peak @ 4096³** | 28.2 | 41.7 | 42.0 | 42.1 | **59.0** | 77.9 |

Bold marks the fastest hand-written kernel in each row. † kernel4 below 4096³
was first measured in the kernel5 sweep (`20261221T170249Z/`); its 4096³ value
there was 415.77.
