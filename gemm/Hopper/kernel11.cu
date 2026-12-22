#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda/barrier>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>
#include "../../common/cuda_utils.cuh"
#include "../cublas_ref.cuh"

using bf16 = __nv_bfloat16;
using barrier = cuda::barrier<cuda::thread_scope_block>;

namespace cde = cuda::device::experimental;

#define CU_CHECK(call)                                                     \
    do {                                                                   \
        CUresult status__ = (call);                                        \
        if (status__ != CUDA_SUCCESS) {                                    \
            const char* msg__ = nullptr;                                   \
            cuGetErrorString(status__, &msg__);                            \
            std::fprintf(stderr, "CUDA driver error at %s:%d: %s\n",       \
                         __FILE__, __LINE__, msg__ ? msg__ : "unknown");   \
            std::exit(EXIT_FAILURE);                                       \
        }                                                                  \
    } while (0)


template <int BSS, int BCS>
void tensorMapKernel(CUtensorMap* dstTmap, bf16* gPtr, int tileHeight,
                     int tileWidth) {
    uint64_t gmem_shape[2] = {(uint64_t)tileWidth, (uint64_t)tileHeight};
    uint64_t gmem_stride[1] = {(uint64_t)tileWidth * sizeof(bf16)};
    uint32_t smem_tile_shape[2] = {(uint32_t)BCS, (uint32_t)BSS};
    uint32_t smem_tile_stride[2] = {1, 1};

    CU_CHECK(cuTensorMapEncodeTiled(
        dstTmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, gPtr, gmem_shape,
        gmem_stride, smem_tile_shape, smem_tile_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

// Tensor map for C (kernel10): row-major M x N, box = one BM x BN output tile,
// no swizzle, because consumers write sC in plain row-major order.
template <int BM, int BN>
void tensorMapKernelC(CUtensorMap* dstTmap, bf16* gPtr, int M, int N) {
    uint64_t gmem_shape[2] = {(uint64_t)N, (uint64_t)M};
    uint64_t gmem_stride[1] = {(uint64_t)N * sizeof(bf16)};
    uint32_t smem_tile_shape[2] = {(uint32_t)BN, (uint32_t)BM};
    uint32_t smem_tile_stride[2] = {1, 1};

    CU_CHECK(cuTensorMapEncodeTiled(
        dstTmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, gPtr, gmem_shape,
        gmem_stride, smem_tile_shape, smem_tile_stride,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
}

// A and B tiles now have different heights (BM = 128 rows of A, BN = 256 rows
// of B), so each map gets its own TMA box: BSSA x BCS for A, BSSB x BCS for B.
template <int BSSA, int BSSB, int BCS>
__host__ static inline std::pair<CUtensorMap, CUtensorMap>
createAllocateTensorMap(bf16* srcA, bf16* srcB, int BM, int BN, int BK) {
    // TMA descriptors must live in constant/parameter space, so the maps are
    // returned by value and passed to the kernel as __grid_constant__
    // parameters.  Allocating them on the device does not work.
    CUtensorMap tmapA{};
    CUtensorMap tmapB{};
    tensorMapKernel<BSSA, BCS>(&tmapA, srcA, BM, BK);
    tensorMapKernel<BSSB, BCS>(&tmapB, srcB, BN, BK);
    return std::make_pair(tmapA, tmapB);
}



__device__ static inline uint64_t matDescEncode(uint64_t x) {
    return ((x & 0x3FFFF) >> 0x4);
}

// 128-byte-swizzled, K-major shared-memory descriptor.
//   LBO = 16 B   (encoded 1)
//   SBO = 1024 B (encoded 64)  -> eight 128 B rows per swizzle atom
__device__ static inline uint64_t makeSmemDesc(bf16* ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint64_t desc = 0x0000000000000000;

    desc |= matDescEncode(addr);
    desc |= matDescEncode((uint64_t)16) << 16;
    desc |= matDescEncode((uint64_t)1024) << 32;
    desc |= 1llu << 62;

    return desc;
}

__device__ void warpgroup_arrive() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}

__device__ void warpgroup_commit_batch() {
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}

template <int N>
__device__ void warpgroup_wait() {
    static_assert(N >= 0 && N <= 7, "WGMMA wait: N must be in range [0, 7]");
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}


// Fence every accumulator register: 128 per thread for m64n256.
template <int N>
__device__ __forceinline__ void wgmma_fence_operand(float* d) {
#pragma unroll
    for (int i = 0; i < N; ++i) {
        asm volatile("" : "+f"(d[i]) :: "memory");
    }
}

// m64n128k16: 64 rows x 128 columns per warpgroup, 64 f32 accumulators/thread.
// scaleD (runtime): 0 -> d = A*B (ignore old accumulators), 1 -> d = A*B + d.
template <int SA, int SB, int TA, int TB>
__device__ void wgmma128(float d[8][8], bf16* sA, bf16* sB, int scaleD) {
    static_assert(SA == 1 && SB == 1 && TA == 0 && TB == 0,
                  "wgmma128 only supports scale 1 and no transpose");
    uint64_t desc_a = makeSmemDesc(&sA[0]);
    uint64_t desc_b = makeSmemDesc(&sB[0]);
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31,  "
        " %32,  %33,  %34,  %35,  %36,  %37,  %38,  %39,  "
        " %40,  %41,  %42,  %43,  %44,  %45,  %46,  %47,  "
        " %48,  %49,  %50,  %51,  %52,  %53,  %54,  %55,  "
        " %56,  %57,  %58,  %59,  %60,  %61,  %62,  %63},"
        " %64,"
        " %65,"
        " p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
          "+f"(d[4][4]), "+f"(d[4][5]), "+f"(d[4][6]), "+f"(d[4][7]),
          "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[5][4]), "+f"(d[5][5]), "+f"(d[5][6]), "+f"(d[5][7]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
          "+f"(d[6][4]), "+f"(d[6][5]), "+f"(d[6][6]), "+f"(d[6][7]),
          "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]),
          "+f"(d[7][4]), "+f"(d[7][5]), "+f"(d[7][6]), "+f"(d[7][7])
        : "l"(desc_a), "l"(desc_b), "r"(scaleD), "n"(int32_t(SA)),
          "n"(int32_t(SB)), "n"(int32_t(TA)), "n"(int32_t(TB)));
}

// m64n256k16: 64 rows x 256 columns per warpgroup, 128 f32 accumulators/thread.
template <int SA, int SB, int TA, int TB>
__device__ void wgmma256(float d[16][8], bf16* sA, bf16* sB, int scaleD) {
    static_assert(SA == 1 && SB == 1 && TA == 0 && TB == 0,
                  "wgmma256 only supports scale 1 and no transpose");
    uint64_t desc_a = makeSmemDesc(&sA[0]);
    uint64_t desc_b = makeSmemDesc(&sB[0]);
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %130, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 "
        "{%0,    %1,    %2,    %3,    %4,    %5,    %6,    %7, "
        "%8,    %9,    %10,   %11,   %12,   %13,   %14,   %15, "
        "%16,   %17,   %18,   %19,   %20,   %21,   %22,   %23, "
        "%24,   %25,   %26,   %27,   %28,   %29,   %30,   %31, "
        "%32,   %33,   %34,   %35,   %36,   %37,   %38,   %39, "
        "%40,   %41,   %42,   %43,   %44,   %45,   %46,   %47, "
        "%48,   %49,   %50,   %51,   %52,   %53,   %54,   %55, "
        "%56,   %57,   %58,   %59,   %60,   %61,   %62,   %63, "
        "%64,   %65,   %66,   %67,   %68,   %69,   %70,   %71, "
        "%72,   %73,   %74,   %75,   %76,   %77,   %78,   %79, "
        "%80,   %81,   %82,   %83,   %84,   %85,   %86,   %87, "
        "%88,   %89,   %90,   %91,   %92,   %93,   %94,   %95, "
        "%96,   %97,   %98,   %99,   %100,  %101,  %102,  %103, "
        "%104,  %105,  %106,  %107,  %108,  %109,  %110,  %111, "
        "%112,  %113,  %114,  %115,  %116,  %117,  %118,  %119, "
        "%120,  %121,  %122,  %123,  %124,  %125,  %126,  %127},"
        " %128,"
        " %129,"
        " p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]), "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]), "+f"(d[3][6]), "+f"(d[3][7]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[4][4]), "+f"(d[4][5]), "+f"(d[4][6]), "+f"(d[4][7]),
          "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[5][4]), "+f"(d[5][5]), "+f"(d[5][6]), "+f"(d[5][7]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]), "+f"(d[6][4]), "+f"(d[6][5]), "+f"(d[6][6]), "+f"(d[6][7]),
          "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3]), "+f"(d[7][4]), "+f"(d[7][5]), "+f"(d[7][6]), "+f"(d[7][7]),
          "+f"(d[8][0]), "+f"(d[8][1]), "+f"(d[8][2]), "+f"(d[8][3]), "+f"(d[8][4]), "+f"(d[8][5]), "+f"(d[8][6]), "+f"(d[8][7]),
          "+f"(d[9][0]), "+f"(d[9][1]), "+f"(d[9][2]), "+f"(d[9][3]), "+f"(d[9][4]), "+f"(d[9][5]), "+f"(d[9][6]), "+f"(d[9][7]),
          "+f"(d[10][0]), "+f"(d[10][1]), "+f"(d[10][2]), "+f"(d[10][3]), "+f"(d[10][4]), "+f"(d[10][5]), "+f"(d[10][6]), "+f"(d[10][7]),
          "+f"(d[11][0]), "+f"(d[11][1]), "+f"(d[11][2]), "+f"(d[11][3]), "+f"(d[11][4]), "+f"(d[11][5]), "+f"(d[11][6]), "+f"(d[11][7]),
          "+f"(d[12][0]), "+f"(d[12][1]), "+f"(d[12][2]), "+f"(d[12][3]), "+f"(d[12][4]), "+f"(d[12][5]), "+f"(d[12][6]), "+f"(d[12][7]),
          "+f"(d[13][0]), "+f"(d[13][1]), "+f"(d[13][2]), "+f"(d[13][3]), "+f"(d[13][4]), "+f"(d[13][5]), "+f"(d[13][6]), "+f"(d[13][7]),
          "+f"(d[14][0]), "+f"(d[14][1]), "+f"(d[14][2]), "+f"(d[14][3]), "+f"(d[14][4]), "+f"(d[14][5]), "+f"(d[14][6]), "+f"(d[14][7]),
          "+f"(d[15][0]), "+f"(d[15][1]), "+f"(d[15][2]), "+f"(d[15][3]), "+f"(d[15][4]), "+f"(d[15][5]), "+f"(d[15][6]), "+f"(d[15][7])
        : "l"(desc_a), "l"(desc_b), "r"(scaleD), "n"(int32_t(SA)),
          "n"(int32_t(SB)), "n"(int32_t(TA)), "n"(int32_t(TB)));
}

// Picks the wgmma shape from the tile's N so the kernel body stays the same.
template <int WGMMA_N, int SA, int SB, int TA, int TB>
__device__ __forceinline__ void wgmma(float d[WGMMA_N / 16][8], bf16* sA, bf16* sB, int scaleD) {
    static_assert(WGMMA_N == 128 || WGMMA_N == 256, "WGMMA_N must be 128 or 256");
    if constexpr (WGMMA_N == 256) {
        wgmma256<SA, SB, TA, TB>(d, sA, sB, scaleD);
    } else {
        wgmma128<SA, SB, TA, TB>(d, sA, sB, scaleD);
    }
}


// ---------------------------------------------------------------------------
// PTX mbarrier API (kernel7). A barrier is just a 64-bit word in shared memory.
// No tokens: arrive() and wait() are independent, so a waiter does not have to
// arrive first. The caller tracks the phase parity it is waiting for.
// ---------------------------------------------------------------------------
__device__ static inline void init_barrier(uint64_t* bar, int arrivalCount) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n"
                 :: "r"(addr), "r"(arrivalCount) : "memory");
}

// Counts as this thread's arrival AND tells the barrier to also wait for
// `bytes` of TMA traffic before the phase can complete.
__device__ static inline void expect_bytes(uint64_t* bar, uint32_t bytes) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n"
                 :: "r"(addr), "r"(bytes) : "memory");
}

__device__ static inline void arrive(uint64_t* bar) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n"
                 :: "r"(addr) : "memory");
}

// Spin until the phase with parity `phase` has completed.
__device__ static inline void wait(uint64_t* bar, int phase) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    uint32_t done = 0;
    do {
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
            "selp.u32 %0, 1, 0, p;\n"
            "}\n"
            : "=r"(done) : "r"(addr), "r"(phase) : "memory");
    } while (!done);
}

// 2D TMA load (global -> shared) that completes `bytes` on `bar`.
// c0 is the inner (contiguous, K) coordinate, c1 the outer (row) coordinate.
__device__ static inline void load_async(bf16* dst, const CUtensorMap* tensorMap,
                                         uint64_t* bar, int c0, int c1) {
    uint32_t dstAddr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    uint32_t barAddr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%3, %4}], [%2];\n"
        :: "r"(dstAddr), "l"(reinterpret_cast<uint64_t>(tensorMap)), "r"(barAddr),
           "r"(c0), "r"(c1)
        : "memory");
}

// ---------------------------------------------------------------------------
// Cluster additions (kernel8): multicast TMA and cross-CTA barrier signalling.
// ---------------------------------------------------------------------------

// Same as load_async, but the tile lands at the same smem offset in every CTA
// of the cluster whose bit is set in ctaMask, and completes `bytes` on each of
// those CTAs' own `bar` (same offset as ours).
__device__ static inline void load_async_multicast(bf16* dst, const CUtensorMap* tensorMap,
                                                   uint64_t* bar, int c0, int c1,
                                                   uint16_t ctaMask) {
    uint32_t dstAddr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    uint32_t barAddr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster"
        " [%0], [%1, {%3, %4}], [%2], %5;\n"
        :: "r"(dstAddr), "l"(reinterpret_cast<uint64_t>(tensorMap)), "r"(barAddr),
           "r"(c0), "r"(c1), "h"(ctaMask)
        : "memory");
}

// Arrive on the barrier at the same smem offset as `bar`, but in CTA `ctaRank`
// of this cluster (mapa turns our local address into that CTA's address).
__device__ static inline void arrive_cluster(uint64_t* bar, uint32_t ctaRank) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "{\n"
        ".reg .b32 remAddr;\n"
        "mapa.shared::cluster.u32 remAddr, %0, %1;\n"
        "mbarrier.arrive.shared::cluster.b64 _, [remAddr];\n"
        "}\n"
        :: "r"(addr), "r"(ctaRank) : "memory");
}

// wait() with cluster-scope acquire: needed when the arrivals come from other
// CTAs (the producer waiting for every consumer in the cluster to free a slot).
__device__ static inline void wait_cluster(uint64_t* bar, int phase) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    uint32_t done = 0;
    do {
        asm volatile(
            "{\n"
            ".reg .pred p;\n"
            "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
            "selp.u32 %0, 1, 0, p;\n"
            "}\n"
            : "=r"(done) : "r"(addr), "r"(phase) : "memory");
    } while (!done);
}

__device__ static inline void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire;\n" ::: "memory");
}

__device__ static inline uint32_t cluster_ctarank() {
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    return rank;
}

// ---------------------------------------------------------------------------
// TMA store (kernel10): shared -> global, tracked as a per-thread bulk group.
// ---------------------------------------------------------------------------
__device__ static inline void store_async(const CUtensorMap* tensorMap, bf16* src,
                                          int c0, int c1) {
    uint32_t srcAddr = static_cast<uint32_t>(__cvta_generic_to_shared(src));
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"
        " [%0, {%2, %3}], [%1];\n"
        :: "l"(reinterpret_cast<uint64_t>(tensorMap)), "r"(srcAddr), "r"(c0), "r"(c1)
        : "memory");
}

// Grouped (L2-friendly) tile order. Output tiles are walked in groups of
// groupM x groupN tiles: groupM tile-rows form a band, and each band is cut into
// blocks groupN tiles wide. With 128 CTAs striding over tile ids, wave j
// (ids 128j .. 128j+127) is exactly one 16 x 8 block of tiles = 2048 x 2048
// elements of C, so CTAs running at the same time share A rows and B columns
// in L2. Edge bands/blocks are narrower; the mapping stays one-to-one.
template <int groupM, int groupN>
__device__ __forceinline__ void groupedTile(int tile, int numMtiles, int numNtiles,
                                            int& numMblock, int& numNblock) {
    const int band = tile / (groupM * numNtiles);
    const int bandStart = band * groupM;
    const int gm = min(groupM, numMtiles - bandStart);
    const int r = tile - band * groupM * numNtiles;
    const int block = r / (gm * groupN);
    const int q = r - block * gm * groupN;
    numMblock = bandStart + q % gm;
    numNblock = block * groupN + q / gm;
}

// clusterM x clusterN neighbouring C tiles run as one cluster on different SMs.
// clusterM = 2 (two tiles stacked in M) means both CTAs need the same B chunk,
// so one TMA multicast fills both; clusterN > 1 does the same for A.
template<int BM, int BN, int BK, int sizeQ, int threadNum, int clusterM, int clusterN>
__global__ __launch_bounds__(threadNum) void __cluster_dims__(clusterM * clusterN, 1, 1)
kernel11(int M, int K, int N, bf16* C,
    const __grid_constant__ CUtensorMap tensorMapA,
    const __grid_constant__ CUtensorMap tensorMapB,
    const __grid_constant__ CUtensorMap tensorMapC,
    const int* __restrict__ tileOrder) {

    constexpr int WGMMA_M = 64;
    constexpr int WGMMA_K = 16;
    constexpr int WGMMA_N = BN;
    constexpr int consumNum = (threadNum / 128) - 1;
    constexpr int BMworkerNum = BM / consumNum;
    constexpr int clusterSize = clusterM * clusterN;
    static_assert(BMworkerNum % WGMMA_M == 0,
                  "each consumer warpgroup needs a whole number of 64-row wgmma slabs");

    // The queue lives in dynamic shared memory: static __shared__ arrays can't
    // hold more than 2 stages of 48 KB, dynamic can go up to ~227 KB per CTA.
    // 128B swizzle repeats every 1024 B, so round the base up to 1024 B (the
    // host allocates 1 KB extra for this). Every CTA gets the same offsets,
    // which the multicast relies on.
    extern __shared__ uint8_t smemRaw[];
    const uint32_t smemBase = static_cast<uint32_t>(__cvta_generic_to_shared(smemRaw));
    bf16* sA = reinterpret_cast<bf16*>(smemRaw + (((smemBase + 1023) & ~1023u) - smemBase));
    bf16* sB = sA + BM * BK * sizeQ;
    // Staging buffer for one finished BM x BN output tile (64 KB), which TMA
    // then copies to C while the consumers move on to the next tile.
    bf16* sC = sB + BN * BK * sizeQ;

    // full[i]:  1 arrival (producer's expect_bytes) + all A and B bytes landing,
    //           including the part another CTA multicast into our smem.
    // empty[i]: 1 arrival per consumer warpgroup per CTA in the cluster. A
    //           multicast writes into every CTA's slot i, so the producer may
    //           only refill it once all of the cluster's consumers are done.
    __shared__ alignas(8) uint64_t empty[sizeQ];
    __shared__ alignas(8) uint64_t full[sizeQ];

    const int numKblock = K / BK;

    // Persistent schedule, per cluster: a "cluster tile" is clusterM x clusterN
    // C tiles. Clusters stride over cluster-tile ids, and tileOrder[] (built on
    // the host) lists the cluster tiles in Hilbert-curve order, so the ids in
    // flight at any moment, and from one wave to the next, stay spatially close.
    // Inside a cluster tile, this CTA owns the C tile at (rankM, rankN).
    const int numMtiles = M / (BM * clusterM);
    const int numNtiles = N / (BN * clusterN);
    const int numTiles = numMtiles * numNtiles;
    const int clusterId = blockIdx.x / clusterSize;
    const int numClusters = gridDim.x / clusterSize;
    const uint32_t rank = cluster_ctarank();
    const int rankM = rank / clusterN;
    const int rankN = rank % clusterN;

    int wgId = threadIdx.x / 128;
    int wgLane = threadIdx.x % 128;

    if (threadIdx.x == 0) {
        for (int i = 0; i < sizeQ; i++) {
            init_barrier(&full[i], 1);
            init_barrier(&empty[i], consumNum * clusterSize);
        }
        // Make the initialized barriers visible to the other CTAs and to TMA.
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        cde::fence_proxy_async_shared_cta();
    }
    // Every CTA's barriers must exist before anyone in the cluster signals them.
    cluster_sync();

    if (wgId == 0) {
        if (wgLane == 0) {
            // idxQ lives across tiles: the queue and barriers are never reset,
            // so as soon as a tile's last chunk is issued the producer moves on
            // to the next tile's first chunk, while consumers are still storing.
            int idxQ = 0;
            int phase = 0;  // parity of how many times we've wrapped the queue

            // CTAs in our cluster row share A (same rankM); CTAs in our cluster
            // column share B (same rankN). Rank = rankM * clusterN + rankN.
            const uint16_t rowMask = ((1u << clusterN) - 1) << (rankM * clusterN);
            uint16_t colMask = 0;
            for (int r = 0; r < clusterM; r++) colMask |= 1u << (r * clusterN + rankN);

            for (int tile = clusterId; tile < numTiles; tile += numClusters) {
                int numMblock, numNblock;
                numMblock = tileOrder[tile] >> 16; numNblock = tileOrder[tile] & 0xFFFF;
                numMblock = numMblock * clusterM + rankM;
                numNblock = numNblock * clusterN + rankN;

                for (int i = 0; i < numKblock; i++, idxQ++) {
                    if (idxQ == sizeQ) { idxQ = 0; phase ^= 1; }

                    wait_cluster(&empty[idxQ], phase);
                    // Still expect the full A + B bytes: whatever we don't load
                    // ourselves arrives by another CTA's multicast.
                    expect_bytes(&full[idxQ], (BK * BN + BK * BM) * sizeof(bf16));

                    if constexpr (clusterN > 1) {
                        if (rankN == 0)
                            load_async_multicast(&sA[idxQ * BM * BK], &tensorMapA, &full[idxQ], i * BK, numMblock * BM, rowMask);
                    } else {
                        load_async(&sA[idxQ * BM * BK], &tensorMapA, &full[idxQ], i * BK, numMblock * BM);
                    }

                    if constexpr (clusterM > 1) {
                        if (rankM == 0)
                            load_async_multicast(&sB[idxQ * BN * BK], &tensorMapB, &full[idxQ], i * BK, numNblock * BN, colMask);
                    } else {
                        load_async(&sB[idxQ * BN * BK], &tensorMapB, &full[idxQ], i * BK, numNblock * BN);
                    }
                }
            }
        }
    } else {
        --wgId;

        // Mark every slot free once, in every CTA of the cluster: thread r of
        // each consumer warpgroup arrives on CTA r's empty barrier.
        if (wgLane < clusterSize) {
            for (int i = 0; i < sizeQ; i++) {
                arrive_cluster(&empty[i], wgLane);
            }
        }

        float d[BMworkerNum / WGMMA_M][WGMMA_N / 16][8];
        // Same idea as the producer: idxQ carries over, so the next tile reads
        // the queue slot right after the one this tile finished on.
        int idxQ = 0;
        int phase = 0;

        for (int tile = clusterId; tile < numTiles; tile += numClusters) {
        int numMblock, numNblock;
        numMblock = tileOrder[tile] >> 16; numNblock = tileOrder[tile] & 0xFFFF;
        numMblock = numMblock * clusterM + rankM;
        numNblock = numNblock * clusterN + rankN;
        // No memset: the first wgmma of each tile runs with scaleD = 0, so it
        // overwrites d (d = A*B) instead of accumulating into stale values.

        for (int i = 0; i < numKblock; i++, idxQ++) {
            if (idxQ == sizeQ) { idxQ = 0; phase ^= 1; }
            wait(&full[idxQ], phase);

            warpgroup_arrive();
            #pragma unroll
            for (int m_it = 0; m_it < BMworkerNum / WGMMA_M; ++m_it) {
                bf16* wgmma_sA = &sA[idxQ * BM * BK + (wgId * BMworkerNum + m_it * WGMMA_M) * BK];
                #pragma unroll
                for (int k_it = 0; k_it < BK / WGMMA_K; ++k_it) {
                    wgmma<WGMMA_N, 1, 1, 0, 0>(d[m_it],
                        &wgmma_sA[k_it * WGMMA_K],
                        &sB[idxQ * BN * BK + k_it * WGMMA_K],
                        (i > 0 || k_it > 0) ? 1 : 0);
                }
            }
            warpgroup_commit_batch();
            warpgroup_wait<0>();

            // Free this slot in every CTA of the cluster (their producers may
            // multicast into our copy of it).
            if (wgLane < clusterSize) arrive_cluster(&empty[idxQ], wgLane);
        }

        wgmma_fence_operand<sizeof(d) / sizeof(float)>(&d[0][0][0]);

        // 1) The previous tile's TMA store may still be reading sC. Only the
        //    thread that issued it can wait on it (bulk groups are per thread),
        //    then the named barrier holds the other consumers until it's done.
        if (threadIdx.x == 128) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        asm volatile("bar.sync 1, %0;\n" :: "n"(consumNum * 128) : "memory");

        // 2) Registers -> sC (row-major BM x BN), same fragment layout and
        //    store order as before, just into shared memory instead of C.
        const int lane = wgLane % 32;
        const int warp = wgLane / 32;
        bf16* block_sC = sC + (wgId * BMworkerNum) * BN;

        #pragma unroll
        for (int m_it = 0; m_it < BMworkerNum / WGMMA_M; ++m_it) {
            int row_base = m_it * WGMMA_M + warp * 16 + lane / 4;
            #pragma unroll
            for (int w = 0; w < WGMMA_N / 16; ++w) {
                int col = w * 16 + (lane % 4) * 2;
                // d[..][w][0..1] -> (row, col),   [2..3] -> (row+8, col),
                // d[..][w][4..5] -> (row, col+8), [6..7] -> (row+8, col+8).
                __nv_bfloat162 pair0 = __floats2bfloat162_rn(d[m_it][w][0], d[m_it][w][1]);
                __nv_bfloat162 pair1 = __floats2bfloat162_rn(d[m_it][w][2], d[m_it][w][3]);
                __nv_bfloat162 pair2 = __floats2bfloat162_rn(d[m_it][w][4], d[m_it][w][5]);
                __nv_bfloat162 pair3 = __floats2bfloat162_rn(d[m_it][w][6], d[m_it][w][7]);

                bf16* rowPtr  = &block_sC[row_base * BN + col];
                bf16* row8Ptr = &block_sC[(row_base + 8) * BN + col];
                *reinterpret_cast<__nv_bfloat162*>(rowPtr) = pair0;
                *reinterpret_cast<__nv_bfloat162*>(rowPtr + 8) = pair2;
                *reinterpret_cast<__nv_bfloat162*>(row8Ptr) = pair1;
                *reinterpret_cast<__nv_bfloat162*>(row8Ptr + 8) = pair3;
            }
        }

        // 3) Make our ordinary smem writes visible to the TMA (async proxy),
        //    then wait for both consumer warpgroups to finish writing sC.
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        asm volatile("bar.sync 1, %0;\n" :: "n"(consumNum * 128) : "memory");

        // 4) One consumer thread ships the whole tile to C and moves on.
        if (threadIdx.x == 128) {
            store_async(&tensorMapC, sC, numNblock * BN, numMblock * BM);
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
        }  // tile loop

        // The last TMA store must finish before this CTA's smem goes away.
        if (threadIdx.x == 128) asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
    }

    // Don't exit while another CTA in the cluster may still multicast into our
    // smem or arrive on our barriers.
    cluster_sync();
}


// Hilbert-curve tile order (kernel11). d2xy maps a distance d along the curve
// to cell (x, y) on an n x n grid, n a power of two (standard iterative form).
static void hilbertD2xy(int n, int d, int& x, int& y) {
    x = y = 0;
    int t = d;
    for (int s = 1; s < n; s *= 2) {
        int rx = 1 & (t / 2);
        int ry = 1 & (t ^ rx);
        if (ry == 0) {               // rotate/flip the s x s quadrant
            if (rx == 1) {
                x = s - 1 - x;
                y = s - 1 - y;
            }
            std::swap(x, y);
        }
        x += s * rx;
        y += s * ry;
        t /= 4;
    }
}

// Every cluster tile of a numM x numN grid, listed in Hilbert-curve order and
// packed as (m << 16) | n. The curve runs over the enclosing power-of-two
// square; cells outside the grid are skipped, so any shape works.
static std::vector<int> hilbertTileOrder(int numM, int numN) {
    int n = 1;
    while (n < std::max(numM, numN)) n *= 2;
    std::vector<int> order;
    order.reserve(static_cast<size_t>(numM) * numN);
    for (int d = 0; d < n * n; ++d) {
        int x, y;
        hilbertD2xy(n, d, x, y);
        if (x < numM && y < numN) order.push_back((x << 16) | y);
    }
    return order;
}

int main(int argc, char** argv) {
    int M, N, K;
    parse_gemm_dims(argc, argv, M, N, K);
    // Cluster of 2 tiles stacked in M: M must cover whole clusters.
    require_divisible(M, N, K, 128 * 2, 256, 64);

    const size_t a_elems = static_cast<size_t>(M) * K;
    const size_t b_elems = static_cast<size_t>(N) * K;
    const size_t c_elems = static_cast<size_t>(M) * N;

    std::vector<float> h_a_f32(a_elems);
    std::vector<float> h_b_f32(b_elems);
    fill_random(h_a_f32);
    fill_random(h_b_f32);

    std::vector<bf16> h_a(a_elems);
    std::vector<bf16> h_b(b_elems);
    std::vector<__half> h_a_half(a_elems);
    std::vector<__half> h_b_half(b_elems);
    for (size_t i = 0; i < a_elems; ++i) {
        h_a[i] = __float2bfloat16(h_a_f32[i]);
        h_a_half[i] = __float2half(__bfloat162float(h_a[i]));
    }
    for (size_t i = 0; i < b_elems; ++i) {
        h_b[i] = __float2bfloat16(h_b_f32[i]);
        h_b_half[i] = __float2half(__bfloat162float(h_b[i]));
    }

    bf16* d_a = nullptr;
    bf16* d_b = nullptr;
    bf16* d_c = nullptr;
    __half* d_a_half = nullptr;
    __half* d_b_half = nullptr;
    __half* d_c_half = nullptr;

    CUDA_CHECK(cudaMalloc(&d_a, a_elems * sizeof(bf16)));
    CUDA_CHECK(cudaMalloc(&d_b, b_elems * sizeof(bf16)));
    CUDA_CHECK(cudaMalloc(&d_c, c_elems * sizeof(bf16)));
    CUDA_CHECK(cudaMalloc(&d_a_half, a_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_b_half, b_elems * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_c_half, c_elems * sizeof(__half)));

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), a_elems * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), b_elems * sizeof(bf16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_half, h_a_half.data(), a_elems * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_half, h_b_half.data(), b_elems * sizeof(__half), cudaMemcpyHostToDevice));

    // 3 warpgroups: 1 producer + 2 consumers, each consumer owns 64 x 256 of C.
    // 4 stages x 48 KB = 192 KB of queue, so each CTA can run up to 3 chunks
    // ahead of its cluster partner before it has to wait.
    // sC (64 KB) now shares smem with the queue: 3 stages x 48 KB + 64 KB
    // = 208 KB, which fits (4 stages would need 256 KB).
    constexpr int BM = 128, BN = 256, BK = 64, sizeQ = 3, threadNum = 128 * 3;
    constexpr int clusterM = 2, clusterN = 1;
    auto tmaps = createAllocateTensorMap<BM, BN, BK>(d_a, d_b, M, N, K);
    const CUtensorMap& tmap_a = tmaps.first;
    const CUtensorMap& tmap_b = tmaps.second;
    CUtensorMap tmap_c{};
    tensorMapKernelC<BM, BN>(&tmap_c, d_c, M, N);

    // Hilbert order over the cluster-tile grid, copied to the device once.
    const std::vector<int> h_order = hilbertTileOrder(M / (BM * clusterM), N / (BN * clusterN));
    int* d_order = nullptr;
    CUDA_CHECK(cudaMalloc(&d_order, h_order.size() * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_order, h_order.data(), h_order.size() * sizeof(int), cudaMemcpyHostToDevice));

    // Persistent launch with 128 CTAs (not all 132 SMs) so each wave of tile ids
    // is exactly one 16 x 8 group; fewer CTAs if there are fewer tiles.
    int numSM = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&numSM, cudaDevAttrMultiProcessorCount, 0));
    numSM = std::min(numSM, 128);
    const int numTiles = (M / BM) * (N / BN);
    const dim3 block(threadNum);
    // Grid must be a whole number of clusters (numTiles is even since M/BM is).
    const int clusterSize = clusterM * clusterN;
    const dim3 grid(std::min(numSM, numTiles) / clusterSize * clusterSize);

    // Dynamic shared memory for the queue + sC (+1 KB so the kernel can 1024-align it).
    const size_t smemBytes = (static_cast<size_t>(sizeQ) * (BM * BK + BN * BK) + BM * BN) * sizeof(bf16) + 1024;
    auto kernel = kernel11<BM, BN, BK, sizeQ, threadNum, clusterM, clusterN>;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(smemBytes)));

    auto launch = [&]() {
        kernel<<<grid, block, smemBytes>>>(M, K, N, d_c, tmap_a, tmap_b, tmap_c, d_order);
    };

    // Diagnostic: how many clusters of this shape can be resident at once?
    // If fewer than we launch, the extra clusters wait for a whole persistent
    // cluster to finish before they start.
    {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smemBytes;
        int maxClusters = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveClusters(&maxClusters, kernel, &cfg));
        std::printf("cluster check: SMs=%d launched CTAs=%d clusters=%d (size %d), "
                    "max active clusters=%d (%d CTAs)\n",
                    numSM, grid.x, grid.x / clusterSize, clusterSize,
                    maxClusters, maxClusters * clusterSize);
    }

    launch();
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    cublasHandle_t handle = nullptr;
    CUBLAS_CHECK(cublasCreate(&handle));
    cublas_hgemm_ref(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, d_b_half, K,
                     d_a_half, K, d_c_half, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<bf16> h_c(c_elems);
    std::vector<__half> h_c_half(c_elems);
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, c_elems * sizeof(bf16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c_half.data(), d_c_half, c_elems * sizeof(__half), cudaMemcpyDeviceToHost));

    int bad = 0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    for (size_t i = 0; i < c_elems; ++i) {
        const float ref = __half2float(h_c_half[i]);
        const float got = __bfloat162float(h_c[i]);
        const double diff = std::fabs(static_cast<double>(ref) - got);
        const double scale = std::max(1.0, std::fabs(static_cast<double>(ref)));
        max_abs = std::max(max_abs, diff);
        max_rel = std::max(max_rel, diff / scale);
        if (diff > 2e-2 * scale) {
            if (bad < 5) {
                std::fprintf(stderr, "  mismatch at flat %zu: ref=%f got=%f diff=%f\n",
                             i, ref, got, diff);
            }
            ++bad;
        }
    }

    std::printf("kernel11 mismatches: %d\n", bad);
    std::printf("kernel11 max_abs_diff: %.6g max_rel_diff: %.6g\n", max_abs, max_rel);

    const float ms = benchmark_ms(launch);
    std::printf("kernel11: %.3f ms, %.2f GFLOP/s\n", ms, gflops(M, N, K, ms));

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_order));
    CUDA_CHECK(cudaFree(d_a_half));
    CUDA_CHECK(cudaFree(d_b_half));
    CUDA_CHECK(cudaFree(d_c_half));
    return bad == 0 ? 0 : 1;
}
