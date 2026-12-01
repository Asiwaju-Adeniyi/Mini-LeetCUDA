

template<int BSS, int BCS> //BSD: Block Strided Shape, BCD: Block Contiguous Shape. 
__device__ __forceinline__ tensorMapKernel(const __grid_constant__ CUtensorMap dstTmapA, 
    const __grid_constant__ CutensorMap dstTmapB,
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
            
        )
    }