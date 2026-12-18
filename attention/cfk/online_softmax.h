// Based on Colfax Research's CUTLASS kernels (MIT License)
// https://github.com/ColfaxResearch/cutlass-kernels
#pragma once

#include <cute/tensor.hpp>
#include <cutlass/numeric_limits.h>
#include <cutlass/array.h>
#include <cutlass/numeric_conversion.h>

using namespace cute;

// Reduction operators
template <typename T>
struct MaxOp {
    __device__ __forceinline__ T operator()(T a, T b) const {
        return a > b ? a : b;
    }
};

template <>
struct MaxOp<float> {
    __device__ __forceinline__ float operator()(float a, float b) const {
        return max(a, b);
    }
};

template <typename T>
struct SumOp {
    __device__ __forceinline__ T operator()(T a, T b) const {
        return a + b;
    }
};

// Warp-level shuffle reduction
template <int Threads, typename T, typename Op>
struct ShflReduce {
    __device__ __forceinline__ T operator()(T val, Op op) const {
        #pragma unroll
        for (int offset = Threads / 2; offset > 0; offset /= 2) {
            val = op(val, __shfl_xor_sync(0xffffffff, val, offset));
        }
        return val;
    }
};

// Specializations for specific thread counts
template <typename T, typename Op>
struct ShflReduce<32, T, Op> {
    __device__ __forceinline__ T operator()(T val, Op op) const {
        val = op(val, __shfl_xor_sync(0xffffffff, val, 16));
        val = op(val, __shfl_xor_sync(0xffffffff, val, 8));
        val = op(val, __shfl_xor_sync(0xffffffff, val, 4));
        val = op(val, __shfl_xor_sync(0xffffffff, val, 2));
        val = op(val, __shfl_xor_sync(0xffffffff, val, 1));
        return val;
    }
};

// Online softmax with rescaling for Flash Attention
template <bool IsFirst, typename AccumT, class RowMax, class RowSum, class FragS, class FragO>
__device__ __forceinline__ void onlineSoftmaxAndRescale(
    RowMax& rowMax,
    RowSum& rowSum,
    FragS& tSrS,
    FragO& tOrO,
    float scale
) {
    // Thread layout: 4 threads per row in warpgroup MMA
    constexpr int kThreadsPerRow = 4;

    // Get tile dimensions from fragment shape
    constexpr int kRows = size<1>(tSrS);
    constexpr int kCols = size<2>(tSrS);

    MaxOp<AccumT> maxOp;
    SumOp<AccumT> sumOp;
    ShflReduce<kThreadsPerRow, AccumT, MaxOp<AccumT>> maxReduce;
    ShflReduce<kThreadsPerRow, AccumT, SumOp<AccumT>> sumReduce;

    #pragma unroll
    for (int mi = 0; mi < kRows; ++mi) {
        // Find row max for this tile row
        AccumT localMax = -cutlass::platform::numeric_limits<AccumT>::infinity();

        #pragma unroll
        for (int ni = 0; ni < kCols; ++ni) {
            #pragma unroll
            for (int i = 0; i < size<0>(tSrS); ++i) {
                localMax = maxOp(localMax, tSrS(i, mi, ni) * scale);
            }
        }

        // Reduce across threads in row
        AccumT newMax = maxReduce(localMax, maxOp);
        AccumT oldMax = rowMax(mi);
        AccumT curMax = maxOp(oldMax, newMax);

        // Rescale previous output if not first iteration
        if constexpr (!IsFirst) {
            AccumT rescale = exp2f((oldMax - curMax) * float(M_LOG2E));
            #pragma unroll
            for (int di = 0; di < size<2>(tOrO); ++di) {
                #pragma unroll
                for (int i = 0; i < size<0>(tOrO); ++i) {
                    tOrO(i, mi, di) *= rescale;
                }
            }
            rowSum(mi) *= rescale;
        }

        // Compute exp and accumulate sum
        AccumT localSum = AccumT(0);

        #pragma unroll
        for (int ni = 0; ni < kCols; ++ni) {
            #pragma unroll
            for (int i = 0; i < size<0>(tSrS); ++i) {
                AccumT val = tSrS(i, mi, ni) * scale;
                AccumT expVal = exp2f((val - curMax) * float(M_LOG2E));
                tSrS(i, mi, ni) = expVal;
                localSum += expVal;
            }
        }

        // Reduce sum across threads
        AccumT newSum = sumReduce(localSum, sumOp);

        rowMax(mi) = curMax;
        rowSum(mi) += newSum;
    }
}

// Apply final softmax normalization
template <typename AccumT, class RowSum, class FragO>
__device__ __forceinline__ void applySoftmaxNormalizer(
    RowSum& rowSum,
    FragO& tOrO
) {
    constexpr int kRows = size<1>(tOrO);

    #pragma unroll
    for (int mi = 0; mi < kRows; ++mi) {
        AccumT invSum = AccumT(1.0) / rowSum(mi);

        #pragma unroll
        for (int di = 0; di < size<2>(tOrO); ++di) {
            #pragma unroll
            for (int i = 0; i < size<0>(tOrO); ++i) {
                tOrO(i, mi, di) *= invSum;
            }
        }
    }
}

// Utility: Reshape accumulator from GEMM-I (S) to operand for GEMM-II (P)
struct ReshapeTStoTP {
    template <class FragmentC, class FragmentQ>
    __device__ auto operator()(FragmentC& tC, FragmentQ& tQ) {
        auto layoutQRow = make_ordered_layout(tQ(_, 0, _).layout());
        auto layoutCM = get<1>(tC.layout());
        return make_layout(get<0>(layoutQRow), layoutCM, get<1>(layoutQRow));
    }
};
