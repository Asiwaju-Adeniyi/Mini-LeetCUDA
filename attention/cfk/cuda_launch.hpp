// Based on Colfax Research's CUTLASS kernels (MIT License)
// https://github.com/ColfaxResearch/cutlass-kernels
#pragma once

#include <cuda_runtime.h>
#include <cstdio>

namespace cfk {
namespace utils {

// Set dynamic shared memory size for kernels exceeding 48KB
inline void set_smem_size(int smem_size, void const* kernel) {
    if (smem_size >= (48 << 10)) {
        cudaError_t result = cudaFuncSetAttribute(
            kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_size
        );

        if (result != cudaSuccess) {
            fprintf(stderr, "Failed to set shared memory size: %s\n",
                    cudaGetErrorString(result));
            cudaGetLastError();  // Clear error
        }
    }
}

} // namespace utils
} // namespace cfk
