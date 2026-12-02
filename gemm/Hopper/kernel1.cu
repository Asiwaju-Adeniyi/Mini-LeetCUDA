

template<int BSS, int BCS> //BSD: Block Strided Shape, BCD: Block Contiguous Shape. 
void tensorMapKernel(const __grid_constant__ CUtensorMap dstTmapA, 
    const __grid_constant__ CUtensorMap dstTmapB,
    half gPtrA, half gPtrB 
    int tileHeight, int tileWidth) {

        (void*)gmem_addressA = (void*)gPtrA;
        (void*)gmem_addressB = (void*)gPtrB;

        uint64_t gmem_shapeA[2] = {(uint64_t)BCS * tileWidth, (uint64_t)BSS * tileHeight};
        uint64_t gmem_strideA[2] = {sizeof(bf16), sizeof(bf16) * BSD * tileWidth};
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


    