// Based on Colfax Research's CUTLASS kernels (MIT License)
// https://github.com/ColfaxResearch/cutlass-kernels
#pragma once

#include <cute/tensor.hpp>

namespace cfk {

using namespace cute;

// GEMM wrapper with warpgroup synchronization
template <class TiledMma, class TensorA, class TensorB, class TensorC>
__device__ __forceinline__ void gemm(
    TiledMma& mma,
    TensorA const& tA,
    TensorB const& tB,
    TensorC& tC
) {
    warpgroup_fence_operand(tA);
    warpgroup_fence_operand(tB);
    warpgroup_fence_operand(tC);

    warpgroup_arrive();
    cute::gemm(mma, tA, tB, tC);
    warpgroup_commit_batch();
    warpgroup_wait<0>();

    warpgroup_fence_operand(tC);
}

// GEMM with TMA barrier wait
template <class TiledMma, class TensorA, class TensorB, class TensorC>
__device__ __forceinline__ void gemm_ldbar(
    TiledMma& mma,
    TensorA const& tA,
    TensorB const& tB,
    TensorC& tC,
    uint64_t& smem_bar,
    int phase
) {
    // Wait for TMA load to complete
    wait_barrier(smem_bar, phase);

    warpgroup_fence_operand(tA);
    warpgroup_fence_operand(tB);
    warpgroup_fence_operand(tC);

    warpgroup_arrive();
    cute::gemm(mma, tA, tB, tC);
    warpgroup_commit_batch();
    warpgroup_wait<0>();

    warpgroup_fence_operand(tC);
    __syncthreads();
}

} // namespace cfk
