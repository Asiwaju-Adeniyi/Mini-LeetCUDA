// Based on Colfax Research's CUTLASS kernels (MIT License)
// https://github.com/ColfaxResearch/cutlass-kernels
#pragma once

#include <cute/tensor.hpp>
#include <cute/arch/cluster_sm90.hpp>

namespace cfk {

using namespace cute;

// Initialize TMA barrier with expected transaction count
__device__ __forceinline__ void barrierInit(uint64_t& smem_bar, int thread_count) {
    if (threadIdx.x == 0) {
        initialize_barrier(smem_bar, thread_count);
    }
    __syncthreads();
    fence_barrier_init();
}

// Cluster sync - only sync if cluster has multiple blocks
template <class ClusterShape>
__device__ __forceinline__ void syncCluster() {
    if constexpr (size(ClusterShape{}) > 1) {
        cute::cluster_sync();
    }
}

// TMA copy with barrier - single tensor
template <class TensorS, class TensorD, class TiledCopy>
__device__ __forceinline__ void copy(
    TensorS const& src,
    TensorD& dst,
    TiledCopy const& tma,
    uint64_t& smem_bar,
    uint16_t mcast_mask = 0
) {
    int warp_idx = cutlass::canonical_warp_idx_sync();
    int lane_predicate = cute::elect_one_sync();

    if (warp_idx == 0 && lane_predicate) {
        // Calculate bytes for this TMA transaction
        constexpr int bytes = sizeof(typename TensorS::value_type) * size(src);
        set_barrier_transaction_bytes(smem_bar, bytes);

        if (mcast_mask != 0) {
            copy(tma.with(smem_bar, mcast_mask), src, dst);
        } else {
            copy(tma.with(smem_bar), src, dst);
        }
    }
}

// TMA copy with barrier - two tensors A and B
template <class TensorSA, class TensorDA, class TiledCopyA,
          class TensorSB, class TensorDB, class TiledCopyB>
__device__ __forceinline__ void copy(
    TensorSA const& srcA, TensorDA& dstA, TiledCopyA const& tmaA,
    TensorSB const& srcB, TensorDB& dstB, TiledCopyB const& tmaB,
    uint64_t& smem_bar,
    uint16_t mcast_mask = 0
) {
    int warp_idx = cutlass::canonical_warp_idx_sync();
    int lane_predicate = cute::elect_one_sync();

    if (warp_idx == 0 && lane_predicate) {
        constexpr int bytesA = sizeof(typename TensorSA::value_type) * size(srcA);
        constexpr int bytesB = sizeof(typename TensorSB::value_type) * size(srcB);
        set_barrier_transaction_bytes(smem_bar, bytesA + bytesB);

        if (mcast_mask != 0) {
            copy(tmaA.with(smem_bar, mcast_mask), srcA, dstA);
            copy(tmaB.with(smem_bar, mcast_mask), srcB, dstB);
        } else {
            copy(tmaA.with(smem_bar), srcA, dstA);
            copy(tmaB.with(smem_bar), srcB, dstB);
        }
    }
}

// Generic tensor copy with sync and fence
template <class TensorS, class TensorD>
__device__ __forceinline__ void copy(TensorS const& src, TensorD& dst) {
    __syncthreads();
    cute::copy(src, dst);
    cute::fence_view_async_shared();
    __syncthreads();
}

// Copy without initial sync
template <class TensorS, class TensorD>
__device__ __forceinline__ void copy_nosync(TensorS const& src, TensorD& dst) {
    cute::copy(src, dst);
    cute::fence_view_async_shared();
    __syncthreads();
}

} // namespace cfk
