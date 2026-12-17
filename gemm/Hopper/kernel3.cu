// In this kernel, I'll try to hide latency problem using the producer-consumer tactic. 
// Copying Pranjal...I'll implement two warpgroups (256 threads) using warp specialization in a CTA; and then make one the producer and the other the consumer. 
// All these will be manifesting in the shared memory. The barriers and the ring buffer (cyclic queue) will help implement this. 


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


