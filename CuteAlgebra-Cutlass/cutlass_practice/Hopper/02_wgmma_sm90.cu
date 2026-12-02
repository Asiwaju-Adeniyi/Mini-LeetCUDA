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

    tmaLoadFunction<BM, BN> <<<dim3{M/BM, N/BN, 1}>>>(tmaLoad, gTensor, sLayout);
}



