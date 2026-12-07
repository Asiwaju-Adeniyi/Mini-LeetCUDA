
#include <cstdio>
#include <cuda_runtime.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <cuda_fp16.h>

template<int BSS, int BCS> //BSD: Block Strided Shape, BCD: Block Contiguous Shape. 
void tensorMapKernel(CUtensorMap dstTmapA, 
   CUtensorMap dstTmapB,
    half *gPtrA, half *gPtrB 
    int tileHeight, int tileWidth) {

        (void*)gmem_addressA = (void*)gPtrA;
        (void*)gmem_addressB = (void*)gPtrB;

        uint64_t gmem_shapeA[2] = {(uint64_t)BCS * tileWidth, (uint64_t)BSS * tileHeight};
        uint64_t gmem_strideA[2] = {sizeof(bf16), sizeof(bf16) * BSS * tileWidth};
        uint32_t smem_tile_shapeA[2] = {(uint32_t)BCS, (uint64_t)BSS};
        uint32_t smem_tile_strideA[2] = {1, 1};

        uint64_t gmem_shapeB[2] = {(uint64_t)BCS * tileWidth, (uint64_t)BSS * tileHeight};
        uint64_t gmem_strideB[2] = {sizeof(bf16), sizeof(bf16) * BSD * tileWidth};
        uint32_t smem_tile_shapeB[2] = {(uint32_t)BCS, (uint64_t)BSS};
        uint32_t smem_tile_strideB[2] = {1, 1};

        CUresult resultA = cuTensorMapEncodeTiled(
        dstTmapA, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, gmem_addressA, gmem_shapeA,
        gmem_strideA + 1, smem_tile_shapeA, smem_tile_strideA, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

        CUresult resultB = cuTensorMapEncodeTiled(
        dstTmapB, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, gmem_addressB, gmem_shapeB,
        gmem_strideB + 1, smem_tile_shapeB, smem_tile_strideB, CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

        assert(resultA == CUDA_SUCCESS);
        assert(resultB == CUDA_SUCCESS);
    }


    template<int BSS, int BCS> 
    __host__ static inline CUtensorMap* createAllocateTensorMap(half* srcA, half* srcB, int BM, int BN, int BK) {
        CUtensorMap *AtmapD;
        CUtensorMap *BtmapD
        cudaMalloc(&AtmapD, sizeof(CUtensorMap));
        cudaMalloc(&BtmapD, sizeof(CUtensorMap));
        CUtensorMap tmapHostA;
        CUtensorMap tmapHostB;
        tensorMapKernel<BSS, BCS>(&tmapHostA, srcA, BM, BK);
        tensorMapKernel<BSS, BCS>(&tmapHostB, srcB, BN, BK);
        cudaMemcpy(AtmapD, &tmapHostA, sizeof(CUtensorMap), cudaMemcpyHostToDevice);
        cudaMemcpy(BtmapD, &tmapHostB, sizeof(CUtensorMap), cudaMemcpyHostToDevice);

       return std::make_pair(AtmapD, BtmapD);
    }


    __device__ static inline uint64_t matDescEncode(uint64_t x) {return (((x) & 0x3FFFF) >> 0x4);}

    __device__ static_inline uint64_t makeSmemDesc(bf16* ptr) {
        uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
        uint64_t desc = 0x0000000000000000; 

        desc |= matDescEncode(addr);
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

template<int SD, int SA, int SB, int TA, int TB>
__device__ void wgmma64(float d[4][8], bf16* sA, bf16* sB) {
    uint64_t desc_a = makeSmemDesc(&sA[0]);
    uint64_t desc_b = makeSmemDesc(&sB[0]);
    asm volatile(
        "{\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,   %1,   %2,   %3,   %4,   %5,   %6,   %7,   "
        " %8,   %9,   %10,  %11,  %12,  %13,  %14,  %15,  "
        " %16,  %17,  %18,  %19,  %20,  %21,  %22,  %23,  "
        " %24,  %25,  %26,  %27,  %28,  %29,  %30,  %31},"
        " %32,"
        " %33,"
        " %34, %35, %36, %37, %38;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[0][4]), "+f"(d[0][5]),
          "+f"(d[0][6]), "+f"(d[0][7]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[1][4]), "+f"(d[1][5]), "+f"(d[1][6]), "+f"(d[1][7]), "+f"(d[2][0]), "+f"(d[2][1]),
          "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[2][4]), "+f"(d[2][5]), "+f"(d[2][6]), "+f"(d[2][7]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[3][4]), "+f"(d[3][5]),
          "+f"(d[3][6]), "+f"(d[3][7])
        : "l"(desc_a), "l"(desc_b), "n"(int32_t(ScaleD)), "n"(int32_t(SA)),
          "n"(int32_t(SB)), "n"(int32_t(TA)), "n"(int32_t(TB)));
}


template<int BM, int BK, int BN, int WGMMA_M, int WGMMA_N, int NumThreads> 

__global__ void kernel1(int M, int N, int K, bf16* C, const CUtensorMap* tMapA, const CUtensorMap* tMapB) {
    __shared__ alignas(128) bf16 sA[BM * BK];
    __shared__ alignas(128) bf16 sB[BK * BN];

    float d[WGMMA_N / 16][8];
    static_assert(sizeof(d) * 128 == BM * BN * sizeof(float));

    const uint numKblock = K / BK; 
    const uint numMblock = blockIdx.x / (N / blockDim.x); //Since BN == blockDim.x
    const uint numNblock = blockIdx.x % (N / blockDim.x);

    memset(d, 0, sizeof(d));

    __shared__ barrier aBar;
    __shared__ barrier bBar;

    if (threadIdx.x == 0) {
        init(&aBar, 128);
        init(&bBar, 128);
        cuda::device::experimental::fence_proxy_async_shared_cta();
    }

    __syncthreads();
   

    barrier::arrival_token tA, tB;

    for (uint i = 0; i < numKblock; i++) {

        if (threadIdx.x == 0) {
            cuda::device::experimental::cp_async_bulk_tensor_2d_global_to_shared(&sA[0], tMapA, i * BK, numMblock * BM, aBar);
            tA = cuda::device::barrier_arrive_tx(aBar, 1,, sizeof(sA));
            cuda::device::experimental::cp_async_bulk_tensor_2d_global_to_shared(&sB[0], tMapA, i * BK, numNblock * BN, bBar);
            tB = cuda::device::barrier_arrive_tx(aBar, 1,, sizeof(sB));
        } else {
            tA = aBar.arrive();
            tB = bBar.arrive();
        }
        
        aBar.wait(std::move(tokenA));
        bBar.wait(std::move(tokenB));
        __syncthreads();
    

       warpgroup_arrive();
       #pragma unroll 
    for (uint k = 0; k < BK / WGMMA_K; k++) {
        wgmma64<1,1,1,0,0>(d, &sA[k * WGMMA_K], &sB[k * WGMMA_K]);
        }

        warpgroup_commit_batch();
        warpgroup_wait<0>(); 



         uint warp = threadIdx.x / 32;
         uint lane = threadIdx.x % 32;
         


int tid = threadIdx.x;
int lane_id = tid % 32;
int warp_id = tid / 32;

bf16* block_C = C + num_block_n * BN * M
                  + num_block_m * BM;

for (int m_it = 0; m_it < BM / WGMMA_M; ++m_it) {
    for (int n_it = 0; n_it < BN / WGMMA_N; ++n_it) {

        for (int reg_id = 0; reg_id < WGMMA_N / 2; ++reg_id) {

            int row = 16 * warp_id + lane_id / 4
                    + ((reg_id / 2) % 2) * 8;

            int col = (reg_id / 4) * 8
                    + (lane_id % 4) * 2
                    + (reg_id % 2);

            int w = reg_id / 8;
            int i = reg_id % 8;

            int global_row = m_it * WGMMA_M + row;
            int global_col = n_it * WGMMA_N + col;

            block_C[global_col * M + global_row] =
                __float2bfloat16(d[w][i]);
        }
    }
}

}  
}
