// WGMMA GEMM: TMA. 

#include <cstdio>
#include <cuda_runtime.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <cute/tensor.hpp>
#include <cuda_fp16.h>
#include <cutlass/arch/barrier.h>

using namespace cute;

//Writing out the TMA code in the Host before using it in the kernel. 
// Note: The TMA is an async proxy; and therefore requires a barrier to understand what a generic proxy does. 

template<typename T, typename I, typename BM, class BN, class BK> 

void host_TMA(T* data, I M, I N, I K) {

    //global memory tensor object creation
    auto gLayoutA = make_layout(make_shape(M, K), LayoutRight{});
    auto gTensorA = make_tensor(make_gmem_ptr(T), gLayout);

    auto gLayoutB = make_layout(make_shape(N, K), LayoutRight{});
    auto gTensorB = make_tensor(make_gmem_ptr(T), gLayoutB{});

     //shared memory tensor object creation
    auto sLayoutA = make_layout(make_shape(BM, BK), LayoutRight{});
    auto sLayoutB = make_layout(make_shape(BN, BK), LayoutRight{});

    //create the TMA load object that takes global and shared memory tensor objects as parameters 
    auto tmaLoadA = make_tma_copy(SM90_TMA_LOAD{}, gTensorA, sLayoutA);
    auto tmaLoadB = make_tma_copy(SM90_TMA_LOAD{}, gTensorB, sLayoutB);

    //call the function

    tmaLoadFunction<BM, BN> <<<dim3{M/BM, N/BN, 1}>>>(tmaLoad, gTensorA, sLayoutA, gTensorB, sLayoutB);
}


//Now we define the TMA loading kernel

template<typename T, int mBlock, int nBlock, int kBlock, class TmaLoad, typename gmemTensor> 

void kernel_TMA(__grid_constant__ const TmaLoad tmaLoad, gmemTensor gmem_tensorA, gmemTensor gmem_tensorB) {

    __shared__ void smemBufferA[mBlock * kBlock];
    __shared__ void smemBufferB[nBlock * kBlock];
    __shared__ uint64_t tma_mbarrier; //barrier to synchronize async proxy (tma here) with generic proxy other memory operations that are asynchronous
    
    //In CUDA C++barriers require 3 things: arrival counts, transaction byte count, phase (0, 1). 
    //We use transaction bytes here. 
    constexpr int exp_trans_bytesA = mBlock * kBlock * sizeof(T); 
    constexpr int exp_trans_bytesB = nBlock * kBlock * sizeof(T);

    auto smemLayoutA = make_layout(make_shape(mBlock * kBlock), LayoutRight{});
    auto smemLayoutB = make_layout(make_shape(nBlock * kBlock), LayoutRight{});

    auto smemTensorA = make_tensor(make_smem_ptr(smemBufferA), smemLayoutA);
    auto smemTensorB = make_tensor(make_smem_ptr(smemBufferB), smemLayoutB);





}

