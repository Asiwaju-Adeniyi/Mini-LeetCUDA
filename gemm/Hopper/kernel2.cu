// Pranjal increased tile sizes to improve arithmetic intensity. 
// While there could still have been other issues with the TMA load or the WGMMA read (as they're not immune to shared memory bank conflicts if we don't define the swizzle pattern properly), 
// I believe I did in the first kernel. Now, other generic proxies may have shared memory bank conflicts but I'll investigate that later. 
// Sticking with the tile increment for now given Pranjal

// This kernel will increase output tile sizes so we can iterate a WGMMA atom over it. 

// Kernel1 issues one m64n64k16 atom per CTA (64x64 tile), so every A/B element
// pulled in by TMA feeds only 32 FLOPs -- traffic-bound by construction.
// Kernel2 keeps the same TMA + 128B-swizzle machinery but grows the CTA tile
// to 128x128x64, doubling arithmetic intensity to 64 FLOP/byte.
//
// Tile decomposition (two warpgroups, 256 threads):
//
//           n = 0                          n = 128
//         +------------------------------+
//   wg 0  |  m64n128k16   (d[8][8])      |  output rows   0..63
//   wg 1  |  m64n128k16   (d[8][8])      |  output rows  64..127
//         +------------------------------+
//
// Both warpgroups read the full 128-column B tile; each owns a 64-row slice of
// A. One atom per warpgroup per K-slice, and BK=64 -> four atoms per tile.
//
// Shared memory: sA is 128x64 bf16 = 16 KB, sB is 128x64 bf16 = 16 KB, both
// filled by TMA with the 128B swizzle. The WGMMA descriptor (LBO 16 B, SBO
// 1024 B) is unchanged from kernel1: each row is exactly one 128B swizzle atom
// and the pattern repeats every 8 rows. Warpgroup 1 starts at
// sA + 64*64 elements = 8192 B, a multiple of 1024 B, so it sees the same
// swizzle phase as warpgroup 0.
//
// Accumulator fragments: m64n128k16 gives 64 f32/thread, d[8][8]. Register r
// maps to row = lane/4 + 16*warp + 8*((r/2)%2), column = 2*(lane%4) + (r%2)
// + 8*(r/4) -- the kernel1 formula with the column-block index extended from
// 8 to 16 blocks. Registers r and r+1 are adjacent columns, so the epilogue
// writes them as one 32-bit store.
//
// Layout contract (same as kernel1):
//   A : M x K row-major, K contiguous
//   B : N x K row-major, K contiguous     (i.e. B^T of the usual K x N GEMM)
//   C : M x N row-major
//   C[m, n] = sum_k A[m, k] * B[n, k]
//
// Usage:
//   ./kernel2                 -> 1024^3
//   ./kernel2 4096            -> 4096^3
//   ./kernel2 4096 2048 512   -> M=4096, N=2048, K=512
//
// M and N must be multiples of 128, K a multiple of 64.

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

template <int BSS, int BCS>
__host__ static inline std::pair<CUtensorMap, CUtensorMap>
createAllocateTensorMap(bf16* srcA, bf16* srcB, int BM, int BN, int BK) {
    // TMA descriptors must live in constant/parameter space, so the maps are
    // returned by value and passed to the kernel as __grid_constant__
    // parameters.  Allocating them on the device does not work.
    CUtensorMap tmapA{};
    CUtensorMap tmapB{};
    tensorMapKernel<BSS, BCS>(&tmapA, srcA, BM, BK);
    tensorMapKernel<BSS, BCS>(&tmapB, srcB, BN, BK);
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


__device__ __forceinline__ void wgmma_fence_operand(float* d) {
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        asm volatile("" : "+f"(d[i]) :: "memory");
    }
}

// m64n128k16: 64 rows x 128 columns per warpgroup, 64 f32 accumulators/thread.
template <int SD, int SA, int SB, int TA, int TB>
__device__ void wgmma128(float d[8][8], bf16* sA, bf16* sB) {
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
        : "l"(desc_a), "l"(desc_b), "n"(int32_t(SD)), "n"(int32_t(SA)),
          "n"(int32_t(SB)), "n"(int32_t(TA)), "n"(int32_t(TB)));
}



constexpr int WGMMA_K = 16;

template <int BM, int BK, int BN, int WGMMA_M, int WGMMA_N, int NumThreads>
__global__ void kernel2(int M, int N, int K, bf16* C,
                        const __grid_constant__ CUtensorMap tMapA,
                        const __grid_constant__ CUtensorMap tMapB) {
    static_assert(NumThreads == 256, "two warpgroups");
    static_assert(BM == 2 * WGMMA_M && BN == WGMMA_N,
                  "each warpgroup owns one 64x128 atom");

    // 1024-byte alignment keeps the 128 B swizzle pattern phase at zero.
    __shared__ alignas(1024) bf16 sA[BM * BK];
    __shared__ alignas(1024) bf16 sB[BN * BK];

    float d[WGMMA_N / 16][8];
    static_assert(sizeof(d) * NumThreads == BM * BN * sizeof(float),
                  "accumulators cover the whole CTA tile");

    const uint numKblock = K / BK;
    const uint numMblock = blockIdx.x / (N / BN);
    const uint numNblock = blockIdx.x % (N / BN);

    memset(d, 0, sizeof(d));

    __shared__ barrier aBar;
    __shared__ barrier bBar;

    if (threadIdx.x == 0) {
        init(&aBar, NumThreads);
        init(&bBar, NumThreads);
        cde::fence_proxy_async_shared_cta();
    }

    __syncthreads();

    barrier::arrival_token tA, tB;

    // Warpgroup wg computes output rows [64*wg, 64*wg + 64); it owns the
    // matching 64-row slice of the A tile and shares the full B tile.
    bf16* sA_wg = sA + (threadIdx.x / 128) * WGMMA_M * BK;

    for (uint i = 0; i < numKblock; i++) {
        if (threadIdx.x == 0) {
            cde::cp_async_bulk_tensor_2d_global_to_shared(
                &sA[0], &tMapA, i * BK, numMblock * BM, aBar);
            tA = cuda::device::barrier_arrive_tx(aBar, 1, sizeof(sA));
            cde::cp_async_bulk_tensor_2d_global_to_shared(
                &sB[0], &tMapB, i * BK, numNblock * BN, bBar);
            tB = cuda::device::barrier_arrive_tx(bBar, 1, sizeof(sB));
        } else {
            tA = aBar.arrive();
            tB = bBar.arrive();
        }

        aBar.wait(std::move(tA));
        bBar.wait(std::move(tB));
        __syncthreads();

        warpgroup_arrive();
#pragma unroll
        for (uint k = 0; k < BK / WGMMA_K; k++) {
            wgmma128<1, 1, 1, 0, 0>(d, sA_wg + k * WGMMA_K,
                                    &sB[k * WGMMA_K]);
        }

        warpgroup_commit_batch();
        warpgroup_wait<0>();

        // All threads are done reading the shared tiles; the next K-slice can
        // overwrite them.
        __syncthreads();
    }

    wgmma_fence_operand(&d[0][0]);

    const uint wg = threadIdx.x / 128;
    const uint warp = (threadIdx.x % 128) / 32;
    const uint lane = threadIdx.x % 32;

    bf16* block_C = C + static_cast<size_t>(numMblock * BM + wg * WGMMA_M) * N +
                    numNblock * BN;

    // One m64n128k16 atom per warpgroup.  Walk register pairs: r and r+1 are
    // neighbouring columns (v0 = 0/1), same row and same 8-column block.
#pragma unroll
    for (int r = 0; r < WGMMA_N / 2; r += 2) {
        int row = 16 * warp + lane / 4 + ((r / 2) % 2) * 8;
        int col = (r / 4) * 8 + (lane % 4) * 2;

        int w = r / 8;
        int i = r % 8;

        bf16 pair[2];
        pair[0] = __float2bfloat16(d[w][i]);
        pair[1] = __float2bfloat16(d[w][i + 1]);
        uint32_t bits;
        memcpy(&bits, pair, sizeof(bits));
        *reinterpret_cast<uint32_t*>(block_C +
                                     static_cast<size_t>(row) * N + col) =
            bits;
    }
}


// Host harness


int main(int argc, char** argv) {
    int M, N, K;
    parse_gemm_dims(argc, argv, M, N, K);
    require_divisible(M, N, K, 128, 128, 64);

    const size_t a_elems = static_cast<size_t>(M) * K;
    const size_t b_elems = static_cast<size_t>(N) * K;
    const size_t c_elems = static_cast<size_t>(M) * N;

    std::vector<float> h_a_f32(a_elems);
    std::vector<float> h_b_f32(b_elems);
    fill_random(h_a_f32);
    fill_random(h_b_f32);

    // Round once to bf16, then mirror the exact same values into fp16 for
    // cuBLAS so both paths see identical real inputs.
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

    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), a_elems * sizeof(bf16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), b_elems * sizeof(bf16),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a_half, h_a_half.data(),
                          a_elems * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b_half, h_b_half.data(),
                          b_elems * sizeof(__half), cudaMemcpyHostToDevice));

    auto tmaps = createAllocateTensorMap<128, 64>(d_a, d_b, M, N, K);
    const CUtensorMap& tmap_a = tmaps.first;
    const CUtensorMap& tmap_b = tmaps.second;

    const dim3 block(256);
    const dim3 grid((N / 128) * (M / 128));

    auto launch = [&]() {
        kernel2<128, 64, 128, 64, 128, 256>
            <<<grid, block>>>(M, N, K, d_c, tmap_a, tmap_b);
    };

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
    CUDA_CHECK(cudaMemcpy(h_c.data(), d_c, c_elems * sizeof(bf16),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_c_half.data(), d_c_half, c_elems * sizeof(__half),
                          cudaMemcpyDeviceToHost));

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
                std::fprintf(stderr,
                             "  mismatch at flat %zu: ref=%f got=%f diff=%f\n",
                             i, ref, got, diff);
            }
            ++bad;
        }
    }

    std::printf("kernel2 mismatches: %d\n", bad);
    std::printf("kernel2 max_abs_diff: %.6g max_rel_diff: %.6g\n", max_abs,
                max_rel);

    const float ms = benchmark_ms(launch);
    std::printf("kernel2: %.3f ms, %.2f GFLOP/s\n", ms, gflops(M, N, K, ms));

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_a_half));
    CUDA_CHECK(cudaFree(d_b_half));
    CUDA_CHECK(cudaFree(d_c_half));
    return bad == 0 ? 0 : 1;
}
