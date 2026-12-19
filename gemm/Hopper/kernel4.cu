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


template<int BM, int BN, int BK, int sizeQ, int threadNum>
__global__ __launch_bounds__(threadNum) void kernel4(int M, int K, int N, bf16* C,
    const __grid_constant__ CUtensorMap tensorMapA,
    const __grid_constant__ CUtensorMap tensorMapB) {

    constexpr int WGMMA_M = 64;
    constexpr int WGMMA_K = 16;
    constexpr int WGMMA_N = BN;
    constexpr int consumNum = (threadNum / 128) - 1;
    constexpr int BMworkerNum = BM / consumNum;

    __shared__ alignas(128) bf16 sA[BM * BK * sizeQ];
    __shared__ alignas(128) bf16 sB[BK * BN * sizeQ];

    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ barrier empty[sizeQ];
    __shared__ barrier full[sizeQ];

    const int numKblock = K / BK;
    int numMblock = blockIdx.x / (N/BN);
    int numNblock = blockIdx.x % (N/BN);
    int wgId = threadIdx.x / 128;
    int wgLane = threadIdx.x % 128;

    if (threadIdx.x == 0) {
        for (int i = 0; i < sizeQ; i++) {
            init(&full[i], consumNum * 128 + 1);
            init(&empty[i], consumNum * 128 + 1);
        }
        cde::fence_proxy_async_shared_cta();
    }
    __syncthreads();

    if (wgId == 0) {
        if (wgLane == 0) {
            int idxQ = 0;
            for (int i = 0; i < numKblock; i++, idxQ++) {
                if (idxQ == sizeQ) idxQ = 0;

                empty[idxQ].wait(empty[idxQ].arrive());
                cde::cp_async_bulk_tensor_2d_global_to_shared(&sA[idxQ * BM * BK], &tensorMapA, i * BK, numMblock * BM, full[idxQ]);
                cde::cp_async_bulk_tensor_2d_global_to_shared(&sB[idxQ * BN * BK], &tensorMapB, i * BK, numNblock * BN, full[idxQ]);
                cuda::device::barrier_arrive_tx(full[idxQ], 1, (BK * BN + BK * BM) * sizeof(bf16));
            }
        }
    } else {
        --wgId;

        for (int i = 0; i < sizeQ; i++) {
            empty[i].arrive();
        }

        float d[BMworkerNum / WGMMA_M][WGMMA_N / 16][8];
        memset(d, 0, sizeof(d));
        int idxQ = 0;

        for (int i = 0; i < numKblock; i++, idxQ++) {
            if (idxQ == sizeQ) idxQ = 0;
            full[idxQ].wait(full[idxQ].arrive());

            warpgroup_arrive();
            #pragma unroll
            for (int m_it = 0; m_it < BMworkerNum / WGMMA_M; ++m_it) {
                bf16* wgmma_sA = &sA[idxQ * BM * BK + (wgId * BMworkerNum + m_it * WGMMA_M) * BK];
                #pragma unroll
                for (int k_it = 0; k_it < BK / WGMMA_K; ++k_it) {
                    wgmma128<1, 1, 1, 0, 0>(d[m_it],
                        &wgmma_sA[k_it * WGMMA_K],
                        &sB[idxQ * BN * BK + k_it * WGMMA_K]);
                }
            }
            warpgroup_commit_batch();
            warpgroup_wait<0>();

            empty[idxQ].arrive();
        }

        wgmma_fence_operand(&d[0][0][0]);

        const int lane = wgLane % 32;
        const int warp = wgLane / 32;
        bf16* block_C = C + static_cast<size_t>(numMblock * BM + wgId * BMworkerNum) * N + numNblock * BN;

        #pragma unroll
        for (int m_it = 0; m_it < BMworkerNum / WGMMA_M; ++m_it) {
            int row_base = m_it * WGMMA_M + warp * 16 + lane / 4;
            #pragma unroll
            for (int w = 0; w < WGMMA_N / 16; ++w) {
                int col = w * 16 + (lane % 4) * 2;
                bf16 pair0[2] = {__float2bfloat16(d[m_it][w][0]), __float2bfloat16(d[m_it][w][1])};
                bf16 pair1[2] = {__float2bfloat16(d[m_it][w][2]), __float2bfloat16(d[m_it][w][3])};
                bf16 pair2[2] = {__float2bfloat16(d[m_it][w][4]), __float2bfloat16(d[m_it][w][5])};
                bf16 pair3[2] = {__float2bfloat16(d[m_it][w][6]), __float2bfloat16(d[m_it][w][7])};

                *reinterpret_cast<uint32_t*>(&block_C[static_cast<size_t>(row_base) * N + col]) =
                    *reinterpret_cast<uint32_t*>(pair0);
                *reinterpret_cast<uint32_t*>(&block_C[static_cast<size_t>(row_base + 8) * N + col]) =
                    *reinterpret_cast<uint32_t*>(pair1);
                *reinterpret_cast<uint32_t*>(&block_C[static_cast<size_t>(row_base) * N + col + 8]) =
                    *reinterpret_cast<uint32_t*>(pair2);
                *reinterpret_cast<uint32_t*>(&block_C[static_cast<size_t>(row_base + 8) * N + col + 8]) =
                    *reinterpret_cast<uint32_t*>(pair3);
            }
        }
    }
}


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

    constexpr int BM = 128, BN = 128, BK = 64, sizeQ = 2;
    auto tmaps = createAllocateTensorMap<BM, BK>(d_a, d_b, M, N, K);
    const CUtensorMap& tmap_a = tmaps.first;
    const CUtensorMap& tmap_b = tmaps.second;

    const dim3 block(256);
    const dim3 grid((M / BM) * (N / BN));

    auto launch = [&]() {
        kernel4<BM, BN, BK, sizeQ, 256><<<grid, block>>>(M, K, N, d_c, tmap_a, tmap_b);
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

    std::printf("kernel4 mismatches: %d\n", bad);
    std::printf("kernel4 max_abs_diff: %.6g max_rel_diff: %.6g\n", max_abs, max_rel);

    const float ms = benchmark_ms(launch);
    std::printf("kernel4: %.3f ms, %.2f GFLOP/s\n", ms, gflops(M, N, K, ms));

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    CUDA_CHECK(cudaFree(d_a_half));
    CUDA_CHECK(cudaFree(d_b_half));
    CUDA_CHECK(cudaFree(d_c_half));
    return bad == 0 ? 0 : 1;
}