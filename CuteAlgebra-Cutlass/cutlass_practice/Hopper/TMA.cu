// WGMMA GEMM TMA from the Colfax article. 

#include <cstdio>
#include <cuda_runtime.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <cute/tensor.hpp>
#include <cuda_fp16.h>
#include <cutlass/arch/barrier.h>

using namespace cute;

//Writing out the TMA Store code in the Host before using it in the kernel. 
// Note: The TMA is an async proxy; and therefore requires a barrier to balance it with what other generic proxies are doing. 
// For the host: I create the layout and tensor for the global tensors with primitives make_layout, make_shape, and the contiguity marker. 
// I create only the layout for Shared memory of A and B. Why? Cos we aren't allocating memory for it in the host function (that happens in the kernel) hence...
// it's not a tensor yet in that sense. 
// We then create the load object which takes in the description of both tensors and their layouts. (we use the make_tma_copy primitive). 
// This we use to invoke the kernel. 

// P.S: Colfax made many syntactical and logical mistakes in the codes in the TMA article's code so I corrected them in mine. 

template<typename T, typename I, int BM, int BN, int BK> 

void host_TMA_load(T* A, T* B, I M, I N, I K) {

    //global memory tensor object creation
    auto gLayoutA = make_layout(make_shape(M, K), LayoutRight{});
    auto gTensorA = make_tensor(make_gmem_ptr(A), gLayoutA);

    auto gLayoutB = make_layout(make_shape(N, K), LayoutRight{});
    auto gTensorB = make_tensor(make_gmem_ptr(B), gLayoutB);

     //shared memory layout object creation
    auto sLayoutA = make_layout(make_shape(BM, BK), LayoutRight{});
    auto sLayoutB = make_layout(make_shape(BN, BK), LayoutRight{});

    //create the TMA load object that takes global memory tensors and and shared memory layouts as parameters 
    auto tmaLoadA = make_tma_copy(SM90_TMA_LOAD{}, gTensorA, sLayoutA);
    auto tmaLoadB = make_tma_copy(SM90_TMA_LOAD{}, gTensorB, sLayoutB);

    //call the function

    kernel_TMA_load<T, BM, BN, BK> 
    <<<dim3{M/BM, N/BN, 1}, 1>>>(tmaLoadA, tmaLoadB, gTensorA, gTensorB);
}


// Now I define the TMA loading kernel
// It's templated with a generic type, the tile shapes; and TMA types at compile time. 

template<typename T, int mBlock, int nBlock, int kBlock, class TmaLoadA, class TmaLoadB, typename gmemTensor> 

__global__ void kernel_TMA_load(__grid_constant__ const TmaLoadA tmaLoadA, __grid_constant__ const TmaLoadB tmaLoadB, 
    gmemTensor gmem_tensorA, gmemTensor gmem_tensorB) {

    __shared__ T smemBufferA[mBlock * kBlock];
    __shared__ T smemBufferB[nBlock * kBlock];
    __shared__ uint64_t tma_mbarrier; //It wraps the PTX instruciton mbarrier.init.shared.b64 barrier to synchronize the single thread triggering the TMA instruction and the remaining threads.
    //This is different from a fence (which helps to synchronize the async proxy (tma here) with generic proxies i.e. other memory operations that are synchronous. 
    

    //In CUDA, barriers require 3 things: arrival counts, transaction byte count, phase (0, 1). 
    //I use transaction bytes here. 
    constexpr int exp_trans_bytesA = mBlock * kBlock * sizeof(T); 
    constexpr int exp_trans_bytesB = nBlock * kBlock * sizeof(T);

    auto smemLayoutA = make_layout(make_shape(mBlock, kBlock), LayoutRight{});
    auto smemLayoutB = make_layout(make_shape(nBlock, kBlock), LayoutRight{});

    auto smemTensorA = make_tensor(make_smem_ptr(smemBufferA), smemLayoutA);
    auto smemTensorB = make_tensor(make_smem_ptr(smemBufferB), smemLayoutB);


  if (threadIdx.x == 0) {

    //This is like informing the TMA descriptor what the global tensors look like so it can access it. 
      auto gmemTensorCoordA = tmaLoadA.get_tma_tensor(shape(gmem_tensorA));
      auto gmemTensorCoordB = tmaLoadB.get_tma_tensor(shape(gmem_tensorB));

    //Carving out tiles per CTA for loading both A and B. 
      auto gmemTensorCoordCta_A = 
      local_tile(gmemTensorCoordA, Tile<Int<mBlock>, Int<kBlock>>{}, make_coord(BM, BK));
      auto gmemTensorCoordCta_B = 
      local_tile(gmemTensorCoordB, Tile<Int<nBlock>, Int<kBlock>>{}, make_coord(BN, bBK));

      initialize_barrier(tma_mbarrier, 1); //since one thread triggers the TMA instruction. 

      set_barrier_transaction_bytes(tma_mbarrier, exp_trans_bytesA); //set_barrier_transaction_bytes is a wrapper for the PTX instruction mbarrier.arrive.expect_tx.shared::cta.b64
      set_barrier_transaction_bytes(tma_mbarrier, exp_trans_bytesB);

     auto loadSliceA = tmaLoadA.get_slice(0);
     auto loadSliceB = tmaLoadB.get_slice(0);
      
      copy(tmaLoadA.with(tma_mbarrier), 
      loadSliceA.partition_S(gmemTensorCoordCta_A), loadSliceA.partition_D(smemTensorA));

      copy(tmaLoadB.with(tma_mbarrier),
      loadSliceB.partition_S(gmemTensorCoordCta_B), loadSliceB.partition_D(smemTensorB));

  }
     __syncthreads();

     wait_barrier(tma_mbarrier, 0); //expected phase bit change at completion. 
}


//Just as in TMA Load, we do the same for the TMA store. 

template<typename T, typename I, int BM, int BN>

void host_TMA_store(T* A, T* B, I M, I N) {

  // global memory tensor declarations for A
  auto gmemLayoutA = make_layout(make_shape(M, N), LayoutRight{});
  auto gmemTensorA = make_tensor(make_gmem_ptr(A), gmemLayoutA);
  auto gmemLayoutB = make_layout(make_shape(N, M), LayoutRight{});
  auto gmemTensorB = make_tensor(make_gmem_ptr(B), gmemLayoutB);

  // shared memory layout declarations for B
  auto smemLayoutA = make_layout(make_shape(BM, BN), LayoutRight{});
  auto smemLayoutB = make_layout(make_shape(BN, BK), LayoutRight{});

  //build TMA store copy object
  auto tmaStore = make_tma_copy(SM90_TMA_STORE{}, gmemTensor, smemLayout);
  

  //call kernel

  kernel_TMA_Store<T, BM, BN><<<dim3{M/BM, N/BN, 1}, dim3{BM, 1, 1}>>>(tmaStore, gmemTensorA, gmemTensorB);

}

template<typename T, int BM, int BN, class TmaStore, class gmemTensor> 

__global__ void kernel_TMA_Store(__grid_constant__ const TmaStore tmaStore,
  gmemTensor gmemTensor) {
  __shared__ T sC[BM * BN];

  auto smemLayout = make_layout(make_shape(BM, BN), LayoutRight{});
  auto smemTensor = make_tensor(make_smem_ptr(sC), smemLayout);

  for (int i = 0; i < BN; i++) {
    smemTensor(threadIdx.x, i) = threadIdx.x;
  }

  __syncthreads();
  tma_store_fence();

  if (threadIdx.x == 0) {
    auto gmemTensorC = tmaStore.get_tma_tensor(shape(gmemTensor));
    auto gmemTensorCtile = local_tile(gmemTensorC, Tile<Int<BM>, Int<BN>>{}, make_coord(BN, BM));

    auto tma_store_per_block = tmaStore.get_slice(0);

    copy(tmaStore, tma_store_per_block.partition_S(smemTensor), tma_store_per_block.partition_D(gmemTensorCtile));

    tma_store_arrive();
  
  }

  tma_store_wait<0>();
}



//Something like if (cute::thread(0)) {cute::print(gmem_tensor_coord)}

