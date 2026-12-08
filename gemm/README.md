# GEMM: Ampere → Hopper → Blackwell

This is the repo's standalone CUDA C++ GEMM track, organized by target
architecture. `Ampere/` holds the original SIMT optimization ladder; the same
generic kernels are also run on H100 and B200 for a cross-generation comparison.
`Hopper/` holds the WGMMA/TMA track, starting with `kernel1.cu`; `Blackwell/` is
reserved for the UMMA/Tensor Memory track. All benchmark tables, NCU notes, and
reproduction commands stay in this README.

## NOTE: All Kernels Are Handwritten For Learning Purposes while other stuff like host harnesses, benchmark codes, README, etc. are written (and will be written) by agents.

## Layout

| Path | Target | What it is | Status |
|---|---|---|---|
| `Ampere/` | SM80–SM86 | Eight SIMT kernels: naive, shared, 1D blocktiling, 2D blocktiling, each in fp32 and fp16 | Benchmarked on A10, H100, B200 |
| `Hopper/` | SM90 | WGMMA + TMA GEMM (`kernel1`: one warpgroup, 64×64×64 tiles) | Benchmarked on H100 (sm_90a) |
| `Blackwell/` | SM100 | Reserved for the UMMA/Tensor Memory track | Empty |
| `cublas_ref.cu` | all | Shared cuBLAS SGEMM / HGEMM reference | Shared |
| `figures/` | A10 + H100 | Generated ladder plots and `make_figures.py` | A10 + H100 |

`Blackwell/` contains a `.gitkeep` so the empty directory survives a clone;
`Hopper/` now holds `kernel1.cu`. The implementation style for the Blackwell
track — raw CUDA/PTX or CUTLASS/CuTe — is still TBD.

## Ampere

Eight standalone compute kernels form the classic optimization ladder, each one
a standalone binary that allocates its inputs, verifies against a CPU reference,
and benchmarks with CUDA events (5 warmup launches + 50 timed launches,
`GFLOP/s = 2·M·N·K / time`). `cublas_ref.cu` is the shared reference binary for
both dtypes.

| File | Idea |
|---|---|
| `Ampere/naive_f32.cu` / `Ampere/naive_f16.cu` | One thread per output element, no shared memory. A is broadcast, B is fetched through strided, mostly uncoalesced loads. |
| `Ampere/shared_f32.cu` / `Ampere/shared_f16.cu` | One thread per output element, but both matrix stages (32×32×32 tile, 1024 threads) staged in shared memory; MACs run against shared. |
| `Ampere/blocktiling_1d_f32.cu` / `Ampere/blocktiling_1d_f16.cu` | 64×64×16 block tile (BM=64, BN=64, BK=16); each thread owns a register tile of TM=8 rows so every A-value loaded to shared is reused TM times. 512 threads/block. |
| `Ampere/blocktiling_2d_f32.cu` / `Ampere/blocktiling_2d_f16.cu` | 128×128×16 block tile; each thread owns an 8×8 register tile (TM=8, TN=8, 256 threads). Global loads staged into shared with `float4` vectorized copies. |
| `cublas_ref.cu` | cuBLAS `sgemm` / `hgemm` baselines so the ladder has a target. |

`*_f16.cu` variants keep **fp16 storage with fp32 accumulation**, computed with
scalar `FMA` — no tensor cores. That detail is the single biggest number in this
write-up.

### Results

Problem: square GEMM, `M = N = K` from 128 to 4096, median of 3 reps. The A10
tables are the original baseline. The H100 and B200 tables rerun the exact same
generic SIMT kernels on newer GPUs; they are not architecture-specific H100 or
B200 implementations. The H100 cuBLAS HGEMM reference is also re-measured on
the current CUDA 13.3.1 / `sm_90a` toolkit below; the historical H100 table
stays on CUDA 12.4.0 so it remains comparable to its original run.

**Peak denominators.** `% of peak` is achieved TFLOP/s divided by the dense,
no-sparsity spec-sheet peak for the instruction path actually used. The Ampere
SIMT kernels — including the fp16 variants, which use scalar FMA and never
issue an MMA — use the FP32 CUDA-core peak: **31.2** TFLOP/s on A10, **66.9**
on H100, and **80** on B200. Hopper and Blackwell tensor-core kernels use the
dense FP16/BF16 tensor peak: **989.4** TFLOP/s on H100 and **2250** on B200.
cuBLAS SGEMM uses the fp32 peak; cuBLAS HGEMM uses the fp16 tensor peak. These
are boost-clock specs, so the measured-clock percentages are conservative.
`% of cuBLAS` remains the measured baseline; `% of peak` is a second,
analytical utilization check.

**A10 (sm_86) — original baseline**

*fp32 kernels*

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

*fp16 storage, fp32 scalar accumulate (no tensor cores)*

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

Jump straight to the headline: **the 2D-blocktiling f32 kernel reaches ~72% of
cuBLAS SGEMM at 2048³ and ~88% at 4096³**, which is ~38% and ~35.5% of the
A10's 31.2 TFLOP/s FP32 peak — without tensor cores, without async copies, just
tiling + register blocking + vectorized loads. The fp16 kernels tell the other
half of the story: they are statistically the *same speed as their fp32 twins*
(~11 vs ~11 TFLOP/s) while cuBLAS HGEMM rides tensor cores to ~84 TFLOP/s at
2048³, itself only ~34% of the A10's 250 TFLOP/s tensor peak. Half-precision
storage costs nothing scalar-wise and buys nothing — until `mma` shows up.

**H100 (sm_90) — same SIMT ladder**

*fp32 kernels*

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

*fp16 storage, fp32 scalar accumulate (no tensor cores)*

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

**H100 (sm_90a, CUDA 13.3.1) — focused cuBLAS HGEMM reference**

The historical H100 table above uses CUDA 12.4.0. For the Hopper track, the
shared `cublas_ref.cu` HGEMM baseline is also measured with the CUDA 13.3.1
image and `sm_90a`, keeping the same `cublasGemmEx` fp16→fp32→fp16 call.
Median of 5 reps, each with 5 warmup + 50 timed launches:

| size | median | min | max | spread | SM clock | % of peak |
|---|---|---|---|---|---|---|
| 2048 | 680.6 TFLOP/s | 674.6 | 684.4 | 1.44% | 1980 MHz | 68.8% |
| 4096 | 762.7 TFLOP/s | 761.6 | 763.3 | 0.22% | 1980 MHz | 77.1% |

Both sizes report 0 mismatches. This focused run predates the patched-kernel
sweep; the cuBLAS rows measured alongside kernel1 in that sweep give
**745.0 TFLOP/s** at 4096³ (about 2% lower, within run-to-run variance; 75.3%
of peak). Reproduce with:

```bash
modal run modal/run_cuda.py --suite cublas_hgemm --mode sweep \
  --sizes 2048,4096 --reps 5 --gpu h100a
```

**H100 (sm_90a) — WGMMA + TMA (`Hopper/kernel1.cu`)**

The first architecture-specific kernel: one warpgroup (128 threads), a
64×64×64 CTA tile, single-stage TMA loads, and
`wgmma.mma_async.m64n64k16.f32.bf16.bf16` with fp32 accumulation. A is `M×K`
row-major, B is `N×K` row-major (K contiguous), and C is `M×N` row-major. The
harness rounds random inputs to bf16, mirrors the exact same values into fp16
for cuBLAS, and compares every output element. Median of 5 reps, each with
5 warmup + 50 timed launches:

| size | kernel1 ms | kernel1 TFLOP/s | cuBLAS HGEMM ms | cuBLAS HGEMM TFLOP/s | kernel1 % of cuBLAS | kernel1 % of peak |
|---|---|---|---|---|---|---|
| 128 | 0.0040 | 0.97 | 0.0070 | 0.58 | 166% | 0.1% |
| 256 | 0.0050 | 6.29 | 0.0070 | 4.53 | 139% | 0.6% |
| 512 | 0.0080 | 34.99 | 0.0070 | 39.55 | 88% | 3.5% |
| 1024 | 0.0150 | 146.32 | 0.0070 | 296.50 | 49% | 14.8% |
| 2048 | 0.0620 | 277.93 | 0.0250 | 680.96 | 41% | 28.1% |
| 4096 | 0.4940 | **278.17** | 0.1840 | 744.96 | 37.3% | **28.1%** |

At 4096³ kernel1 reaches **278.2 TFLOP/s**, 37.3% of cuBLAS HGEMM and 28.1% of
the 989.4 TFLOP/s dense BF16 tensor-core peak; cuBLAS itself reaches 75.3% of
that peak. The limiter is the tile and the single-stage pipeline: one 64×64
accumulator per CTA gives each loaded A/B element only 64 reuses, and the K loop
cannot overlap the next TMA fill with the current WGMMA batch. At 128–256 the
kernel appears to beat cuBLAS, but those rows are only 4–5 µs long and mostly
measure launch latency; the meaningful crossover is between 256³ and 512³. The
next rungs are larger 128×128 tiles with four warpgroups, a deeper TMA pipeline,
and warp specialization. Reproduce with:

```bash
modal run modal/run_cuda.py --suite hopper_gemm --mode sweep \
  --sizes 128,256,512,1024,2048,4096 --reps 5 --gpu h100a
```

**B200 (sm_100) — same SIMT ladder**

*fp32 kernels*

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

*fp16 storage, fp32 scalar accumulate (no tensor cores)*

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

**Cross-generation takeaway**

At 4096³, the 2D-blocktiling f32 kernel goes from 11.1 TFLOP/s on A10 to
33.6 TFLOP/s on H100 and 36.3 TFLOP/s on B200. That is real scaling, but cuBLAS
SGEMM climbs from 12.6 to 52.1 to 63.6 TFLOP/s over the same three GPUs, so the
hand-written kernel's share falls from **88% → 64% → 57%** of cuBLAS, or
**35.5% → 50.2% → 45.4%** of the FP32 peak. The fp16 story is starker: the 2D
kernel stays at 10.5 → 30.4 → 27.7 TFLOP/s while cuBLAS HGEMM uses tensor cores
to reach 59.4 → 700.3 → 1482.9 TFLOP/s, leaving the SIMT kernel at
**18% → 4.3% → 1.9%** of the reference. Against the FP32 SIMT peak those f16
kernels are **33.8% → 45.5% → 34.6%**, while cuBLAS HGEMM itself is
**23.7% → 70.8% → 65.9%** of the tensor peak. The Ampere ladder is a memory/
instruction-level exercise; the H100 and B200 tracks exist to replace that
scalar-FMA path with WGMMA and UMMA/Tensor Memory.

### Figures

Regenerate anytime with `.venv/bin/python gemm/figures/make_figures.py
[path/to/bench_all.csv]` (matplotlib inside the repo venv; the script defaults
to the Oct 27 2026 A10 sweep). The script filters the accumulated CSV by
architecture: `sm_86` rows produce the A10 ladder, `sm_90a` rows produce the
Hopper WGMMA charts. Passing a report that contains both — for example
`modal/reports/20261208T001552Z/bench_all.csv` — regenerates all five figures.
For `sm_90a` the script takes the latest run per (kernel, size), so split
sweeps and older kernel revisions are not mixed.

![GFLOP/s vs size, fp32 ladder vs cuBLAS SGEMM](figures/f32_gflops_vs_size.png)

![GFLOP/s vs size, fp16 storage vs cuBLAS HGEMM](figures/f16_gflops_vs_size.png)

![Best Ampere SIMT kernel as % of cuBLAS](figures/blocktiling_2d_vs_cublas.png)

![TFLOP/s vs size, Hopper WGMMA + TMA vs cuBLAS HGEMM](figures/hopper_gflops_vs_size.png)

![kernel1 as % of cuBLAS HGEMM on H100](figures/hopper_vs_cublas.png)

### NCU at 4096³ on A10 (Speed-of-Light summary)

| kernel | duration | SM % | DRAM % | L1/TEX % | achieved occ. | regs/thread |
|---|---|---|---|---|---|---|
| naive_f32 | 99.8 ms | 98.6 | 43.7 | 98.6 | 99.7 % | 40 |
| naive_f16 | 104.7 ms | 98.0 | 27.3 | 98.5 | 99.5 % | 26 |
| shared_f32 | 66.9 ms | 80.5 | 27.1 | 81.2 | 66.4 % | 38 |
| shared_f16 | 69.1 ms | 78.6 | 15.6 | 79.0 | 66.7 % | 36 |
| blocktiling_1d_f32 | 24.3 ms | 73.9 | 31.4 | 74.5 | 66.2 % | 58 |
| blocktiling_1d_f16 | 21.7 ms | 88.6 | 20.1 | 89.0 | 98.3 % | 40 |
| blocktiling_2d_f32 | 10.25 ms | 58.1 | 20.6 | 82.7 | 32.6 % | 122 |
| blocktiling_2d_f16 | 10.8 ms | 68.4 | 11.3 | 44.7 | 32.4 % | 128 |

Readings worth internalizing, one per rung:

1. **naive (99.8 ms)** — "high utilization" is not "efficient". SM and L1/TEX
   throughput both sit at ~98%, occupancy ~100%, and yet the kernel delivers
   ~4% of the device's fp32 peak. Every warp is saturated *issuing redundant
   work*: one thread per output element means each warp pulls 32 different
   rows/cols of A and B, so B's stride-1-column loads replay the same sectors
   over and over (DRAM traffic at 43.7% is almost all duplication). The
   pipelines are busy; the FLOPs are not.

2. **shared (67 ms)** — staging A and B tiles once per 32-k-tile in shared
   memory cuts duration by a third (99.8 → 66.9 ms) and L1/TEX utilization
   from 98.6% to 81.2%, at the cost of occupancy (66%: 8KB of shared +
   1024-thread blocks). The MAC loop
   is unchanged — every thread still re-loads sA/sB per dot product — so the
   ceiling is instruction throughput, and DRAM is quiet (27%) rather than
   done.

3. **blocktiling 1D (24 ms)** — giving each thread TM=8 register-resident rows
   halves the number of shared reads per useful FLOP again and shifts the
   balance: SM busy 74%, DRAM 31%. This is the first kernel whose bottleneck
   is the *memory system as a whole* rather than redundant L1 replay.

4. **blocktiling 2D (10.25 ms)** — 16× fewer output tiles, `float4` staging,
   8×8 register tiles per thread, ~10× faster than naive and ~6.5× faster than
   the shared-memory version. The trade shows up
   as occupancy collapsing to 32.6% — 128 regs/thread means only ~2 blocks of
   256 threads fit per SM's 64K-register file, and the SM spends part of its
   issue slots stalled (SM busy 58%). The f32 version runs aground on shared
   memory bandwidth (L1/TEX 82.7%); the f16 twin, with lighter shared traffic
   (44.7%), starts leaning on the compute pipes (68.4%). Both readings point
   the same way: the scalar FMA path is the thing to replace next.

5. **cuBLAS** — SGEMM peaks at 16.4 TFLOP/s (2048³), i.e. ~53% of A10's fp32
   peak; the hand-written 2D tiler reaches 72–88% of that without ever
   touching tensor cores. HGEMM at 84 TFLOP/s is a different instruction-set
   conversation (`mma.m16n8k16` with fp32 accumulate) and is the next ladder
   entirely.

The NCU numbers are A10-only. H100 and B200 were benchmarked with the same
harness but were not NCU-profiled in this pass.

### Running and profiling

Standalone (needs `common/cuda_utils.cuh`; sizes must be multiples of the tile
sizes, default 1024). The relative include resolves from the source file, so
these commands work from the repo root:

```bash
nvcc -O3 -std=c++17 -arch=native gemm/Ampere/blocktiling_2d_f32.cu -o b2d
./b2d 4096          # 4096 x 4096 x 4096
./b2d 4096 2048 512 # M=4096, N=2048, K=512
```

No local CUDA toolkit required — `modal/run_cuda.py` copies the repo into a
CUDA container, compiles, benchmarks, and NCU-profiles. See the root README for
the full flag list. The A10 command that produced the original ladder and NCU
write-up:

```bash
modal run modal/run_cuda.py --suite all --mode all --size 4096 --gpu a10 --open-reports
```

The H100 and B200 cross-generation tables were produced with:

```bash
modal run modal/run_cuda.py --suite all --mode sweep --gpu h100
modal run modal/run_cuda.py --suite all --mode sweep --gpu b200
```

The current H100 cuBLAS HGEMM reference (CUDA 13.3.1, `sm_90a`, 5 reps) uses
the focused suite and the `h100a` GPU config:

```bash
modal run modal/run_cuda.py --suite cublas_hgemm --mode sweep \
  --sizes 2048,4096 --reps 5 --gpu h100a
```

Median-of-3 results land in `modal/reports/<run_id>/bench_all.csv` (all sizes
128…4096, 3 reps). `--mode ncu-sweep` additionally writes one NCU report per
kernel per size, exported as both `.ncu-rep` (GUI) and `_details.txt` /
`_raw.csv` (text).

### Methodology

| | A10 (sm_86) | H100 (sm_90) | B200 (sm_100) |
|---|---|---|---|
| Where | Modal | Modal, GPU pinned as `H100!` | Modal |
| CUDA | 12.4.0 | 12.4.0 | 13.3.1 |
| Timing | 5 warmup + 50 timed launches per rep, 3 reps, median | same harness | same harness |
| Correctness | sampled compare against a CPU reference; 0 mismatches at every size | same | same |
| cuBLAS | `cublasSgemm` (default FP32, no TF32) and `cublasGemmEx` fp16→fp32→fp16 tensor-op | same calls | same calls |
| Peak (dense) | 31.2 FP32 / 250 FP16 TC | 66.9 FP32 / 989.4 BF16 TC | 80 FP32 / 2250 BF16 TC |
| NCU | `--launch-skip 6`, `--launch-count 1`, `--set full`, `--clock-control none` | not profiled | not profiled |

The `h100` column above is the historical CUDA 12.4.0 convention. The Hopper
track uses the `h100a` config (CUDA 13.3.1, `sm_90a`), which also builds raw
WGMMA kernels; its cuBLAS HGEMM reference is the 5-rep table above. The Hopper
kernel1 rows use the same 5 warmup + 50 timed launches and 5 reps, with bf16
inputs mirrored to fp16 for the cuBLAS comparison and a full elementwise
tolerance check.

Reports: the A10 numbers come from `modal/reports/20261027T065855Z/`, with the
smaller `20261027T065505Z/` and `20261027T065012Z/` runs alongside it. The
H100 table comes from `modal/reports/20261105T064144Z/` and the B200 table from
`modal/reports/20261105T065011Z/`. The Hopper kernel1 and cuBLAS HGEMM numbers
come from the patched-kernel 5-rep sweeps `20261207T225929Z/` (128³, 4096³),
`20261207T230954Z/` (256³), `20261207T231107Z/` (512³), `20261207T234535Z/`
(1024³), and `20261208T001552Z/` (2048³); the last report's `bench_all.csv` is
the cumulative table. An A10 warmup after the directory move is in
`modal/reports/20261105T063955Z/`.

One caveat NCU itself prints on every report: profiling ran with
`--clock-control none` so the SM frequency reflects whatever clocks the
benchmark had ramped to (`nvidia-smi` snapshots: 1095–1290 MHz across the
A10 run). Cross-kernel comparisons within a run are sound; absolute GFLOP/s can
wobble a few percent with the state of the die that day. The H100/B200 sweep
rows record their own clock snapshots in `bench_all.csv`.

## Hopper

`Hopper/kernel1.cu` is the first raw CUDA/PTX kernel on this track. It is a
single-warpgroup WGMMA GEMM:

- A is `M×K` row-major, B is `N×K` row-major (K contiguous), C is `M×N`
  row-major.
- 64×64×64 CTA tile, 128 threads, flat grid `(N/64)*(M/64)`.
- single-stage TMA pipeline with 128-byte swizzle; `cp.async.bulk.tensor.2d`
  loads tracked by mbarrier transaction counts. The 64×64 tile is reused for
  the four WGMMA K-steps, then a block-wide barrier admits the next K-slice.
- `wgmma.mma_async.m64n64k16.f32.bf16.bf16`, four K-steps per tile, 32 fp32
  accumulators per thread.
- the epilogue maps the WGMMA accumulator fragment directly to row-major C.

At 4096³ it runs at **278.2 TFLOP/s**, 37.3% of cuBLAS HGEMM and 28.1% of the
989.4 TFLOP/s dense BF16 tensor-core peak. The 64×64 tile and single-stage
pipeline are the main limiters: each loaded A/B element is reused only 64 times,
and one warpgroup cannot keep all four tensor cores saturated while it waits for
the next TMA fill. The next rungs are a 128×128×64 tile with four warpgroups, a
deeper TMA pipeline, and warp specialization. The cuBLAS HGEMM reference
measured in the same sweeps is **745.0 TFLOP/s** at 4096³, 75.3% of peak.

```bash
modal run modal/run_cuda.py --suite hopper_gemm --mode sweep \
  --sizes 128,256,512,1024,2048,4096 --reps 5 --gpu h100a
```

## Blackwell

`Blackwell/` is reserved for the SM100 track and currently contains only
`.gitkeep`; there are no kernels or benchmark rows yet. Implementation style
and file progression are TBD. Candidate topics: UMMA with Tensor Memory, TMA,
clusters / multicast, 2-SM MMA, and the epilogue.

## Roadmap

### Ampere

- [x] v0: naive kernel
- [x] shared-memory staging
- [x] 1D blocktiling
- [x] 2D blocktiling with vectorized loads
- [ ] `cp.async` double-buffering — overlap the global→shared copy of tile
  k+1 with the MAC loop of tile k.
- [ ] Occupancy vs ILP tuning on 2D — 128 regs/thread is the limiter at 32%
  occupancy; smaller TM/TN or `__launch_bounds__` pressure trades reusability
  for more blocks in flight.
- [ ] Tensor cores — replace the 8×8 scalar FMA tile with `ldmatrix` +
  `mma.sync.m16n8k16` (fp16 in, fp32 accumulate) and chase the cuBLAS HGEMM
  band.

### Hopper

- [x] Choose the implementation style: raw CUDA C++/PTX under `gemm/Hopper`
- [x] kernel1: TMA loads + `wgmma.mma_async` (64×64×64, one warpgroup,
  single-stage pipeline)
- [ ] 128×128×64 tile with four warpgroups and a deeper TMA pipeline
- [ ] Warp specialization (producer/consumer) and a vectorized epilogue

### Blackwell

- [ ] Choose the implementation style (raw CUDA/PTX vs CUTLASS/CuTe)
- [ ] Define the UMMA/Tensor Memory progression
