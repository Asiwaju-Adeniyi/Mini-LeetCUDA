# GEMM: Nsight Compute notes

Speed-of-Light summaries at 4096³ for the kernels benchmarked in
[`README.md`](README.md). Profiles use `--launch-skip 6 --launch-count 1
--set full --clock-control none`, so SM clocks reflect whatever the benchmark had
ramped to; compare kernels within a run rather than absolute numbers across
runs. Reports live under `modal/reports/<run_id>/`.

## A10 (sm_86): Ampere SIMT ladder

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

## H100 (sm_90a): Hopper WGMMA + TMA

The Hopper track is profiled with Nsight Compute 2026.2.1 on the same CUDA
13.3.1 H100 worker (`sm_90a`, driver 620.70.10): `--set full
--clock-control none`, one launch after the correctness run plus five warmups
(`--launch-skip 6`). The kernel2 report lives in
`modal/reports/20261215T093343Z/` and reports 331.8 µs for the profiled launch,
matching the 0.333 ms sweep median at 4096³.

| kernel | duration | Compute (SM) % | Memory % | DRAM % | L1/TEX % | L2 % | achieved occ. | regs/thread |
|---|---|---|---|---|---|---|---|---|
| kernel2 (128×128, 2 WG) | 331.8 µs | 42.8 | 58.1 | 18.0 | 35.5 | 57.9 | 24.1 % | 90 |

1. **Memory, not the tensor pipe, is the ceiling.** Compute (SM) throughput is
   42.8% while the memory side reports 58.1% (L2 57.9%, DRAM only 18.0%): the
   tile streams through L2 and shared memory, and the tensor pipe never becomes
   the limiting resource. Tensor is still the busiest compute pipeline (42.8%);
   ALU is second at 12.1% of executed instructions.

2. **Occupancy is capped by registers, not shared memory.** 90 regs/thread
   allows two 256-thread blocks per SM (Block Limit Registers = 2, Shared Mem =
   3), so theoretical occupancy is 25% and achieved is 24.1% — 15.4 active warps
   per SM, 3.86 per scheduler. There are no spills.

3. **The gap is latency, not raw bandwidth.** Each scheduler issues an
   instruction every 6.8 cycles (IPC 0.58, issue slots busy 14.3%) and has no
   eligible warp in 85.4% of cycles; 12.5 of the 26.5 cycles between issues
   (47%) are L1TEX scoreboard stalls. That is the signature of a single-stage
   pipeline that waits synchronously for each tile: the fix is deeper staging
   plus dedicated producer warps, which is exactly what kernel3 adds.

The A10 rows come from the Oct 2026 Ampere sweep; the H100 row comes from
the Dec 15 2026 Hopper sweep. kernel1 and kernel3–kernel5 have benchmark numbers but no
NCU report yet, and B200 was benchmarked with the same harness but not profiled.
