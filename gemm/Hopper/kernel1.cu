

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

    __device__ uint makeSmemDesc(bf16* ptr) {
        uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
        uint64_t desc = 0x0000000000000000; 

        desc |= matrix_descriptor_encode(addr);
        desc |= matrix_descriptor_encode(addr);
        desc |= matrix_descriptor_encode((uint64_t)16) << 16;
        desc |= matrix_descriptor_encode((uint64_t)1024) << 32;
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

    