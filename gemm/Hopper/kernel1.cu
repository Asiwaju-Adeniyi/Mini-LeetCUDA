// Hopper Kernels follow almost the same pattern: 
// Define descriptors matching TMA's understanding of the shared memory state space. 
// Load memory from the HBM into the shared memory using the defined TMA. 
// Define WGMMA-primitive as laid out by Nvidia where M and K are bound to 64 and 16 respectively. But N ranges from 8=256. 
// Set up barriers. Why? This allows the hardware to synchronize asynchronous operations going on like a thread triggering the TMA load. 
// The barrier allows all threads to wait for that one thread before they continue. 
// Then we have the fence, which is some sort of an informant. It balances the async and generic proxies in knowing what both are doing hence preventing write/read errors. 
// We then call the WGMMA primitive, with its accompanying fence, waitgroup, and commit instructions. 
// Then the epilogue. 


// Hopper GEMM: TMA loads + WGMMA (m64n64k16), one warpgroup, 64x64x64 tiles.
//
// Layout contract:
//   A  : M x K row-major, K contiguous
//   B  : N x K row-major, K contiguous   (i.e. B^T of the usual K x N GEMM)
//   C  : M x N row-major
//   C[m, n] = sum_k A[m, k] * B[n, k]
// Usage:
//   ./kernel1                 -> 1024^3
//   ./kernel1 4096            -> 4096^3
//   ./kernel1 4096 2048 512   -> M=4096, N=2048, K=512
//
// M, N and K must be multiples of 64.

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
    for (int i = 0; i < 32; ++i) {
        asm volatile("" : "+f"(d[i]) :: "memory");
    }
}

template <int SD, int SA, int SB, int TA, int TB>
__device__ void wgmma64(float d[4][8], bf16* sA, bf16* sB) {
    static_assert(SA == 1 && SB == 1 && TA == 0 && TB == 0,
                  "wgmma64 only supports scale 1 and no transpose");
    uint64_t desc_a = makeSmemDesc(&sA[0]);
    uint64_t desc_b = makeSmemDesc(&sB[0]);
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31},"
        " %32,"
        " %33,"
        " p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
          "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]),
          "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
          "+f"(d[3][6]), "+f"(d[3][7])
        : "l"(desc_a), "l"(desc_b), "n"(int32_t(SD)), "n"(int32_t(SA)),
          "n"(int32_t(SB)), "n"(int32_t(TA)), "n"(int32_t(TB)));
}



constexpr int WGMMA_K = 16;

template <int BM, int BK, int BN, int WGMMA_M, int WGMMA_N, int NumThreads>
__global__ void kernel1(int M, int N, int K, bf16* C,
                        const __grid_constant__ CUtensorMap tMapA,
                        const __grid_constant__ CUtensorMap tMapB) {
    static_assert(NumThreads == 128, "one warpgroup");
    static_assert(BM == WGMMA_M && BN == WGMMA_N,
                  "the epilogue maps one WGMMA tile per CTA");

    // 1024-byte alignment keeps the 128 B swizzle pattern phase at zero.
    __shared__ alignas(1024) bf16 sA[BM * BK];
    __shared__ alignas(1024) bf16 sB[BN * BK];

    float d[WGMMA_N / 16][8];
    static_assert(sizeof(d) * NumThreads == BM * BN * sizeof(float));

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
            wgmma64<1, 1, 1, 0, 0>(d, &sA[k * WGMMA_K], &sB[k * WGMMA_K]);
        }

        warpgroup_commit_batch();
        warpgroup_wait<0>();

        // All threads are done reading the shared tiles; the next K-slice can
        // overwrite them.
        __syncthreads();
    }

    wgmma_fence_operand(&d[0][0]);

    uint warp = threadIdx.x / 32;
    uint lane = threadIdx.x % 32;

    bf16* block_C =
        C + static_cast<size_t>(numMblock) * BM * N + numNblock * BN;

    for (int m_it = 0; m_it < BM / WGMMA_M; ++m_it) {
        for (int n_it = 0; n_it < BN / WGMMA_N; ++n_it) {
            for (int reg_id = 0; reg_id < WGMMA_N / 2; ++reg_id) {
                int row = 16 * warp + lane / 4 + ((reg_id / 2) % 2) * 8;
                int col = (reg_id / 4) * 8 + (lane % 4) * 2 + (reg_id % 2);

                int w = reg_id / 8;
                int i = reg_id % 8;

                int global_row = m_it * WGMMA_M + row;
                int global_col = n_it * WGMMA_N + col;

                block_C[static_cast<size_t>(global_row) * N + global_col] =
                    __float2bfloat16(d[w][i]);
            }
        }
    }
}


// Host harness


int main(int argc, char** argv) {
    int M, N, K;
    parse_gemm_dims(argc, argv, M, N, K);
    require_divisible(M, N, K, 64, 64, 64);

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

    auto tmaps = createAllocateTensorMap<64, 64>(d_a, d_b, M, N, K);
    const CUtensorMap& tmap_a = tmaps.first;
    const CUtensorMap& tmap_b = tmaps.second;

    const dim3 block(128);
    const dim3 grid((N / 64) * (M / 64));

    auto launch = [&]() {
        kernel1<64, 64, 64, 64, 64, 128>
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

    std::printf("kernel1 mismatches: %d\n", bad);
    std::printf("kernel1 max_abs_diff: %.6g max_rel_diff: %.6g\n", max_abs,
                max_rel);

    const float ms = benchmark_ms(launch);
    std::printf("kernel1: %.3f ms, %.2f GFLOP/s\n", ms, gflops(M, N, K, ms));

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_a_half));
    CUDA_CHECK(cudaFree(d_b_half));
    CUDA_CHECK(cudaFree(d_c_half));
    return bad == 0 ? 0 : 1;
}
