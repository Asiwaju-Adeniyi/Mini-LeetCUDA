// WGMMA GEMM 
#include <cstdio>
#include <cuda_runtime.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <cute/tensor.hpp>
#include <cuda_fp16.h>
#include <cutlass/arch/barrier.h>

using namespace cute;
