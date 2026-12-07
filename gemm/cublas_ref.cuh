// Shared cuBLAS HGEMM reference call.
//
// cublas_ref.cu and the per-kernel verification harnesses need the same
// tensor-core baseline. Keeping the call in one place avoids a second copy of
// the cublasGemmEx arguments in every kernel file.
//
// cuBLAS is column-major. The repo's kernels store A (M x K), B (K x N) and
// C (M x N) row-major, so callers use the transposed view:
//
//   C^T (N x M) = op(A) * op(B)
//
// with the op/leading dimensions that match their B layout. The Hopper kernel
// stores B as N x K, so it calls with op(A) = CUBLAS_OP_T and lda = K; the
// shared cublas_ref.cu stores B as K x N and calls with op(A) = CUBLAS_OP_N
// and lda = N.

#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CUBLAS_CHECK(call)                                                  \
    do {                                                                    \
        cublasStatus_t status__ = (call);                                   \
        if (status__ != CUBLAS_STATUS_SUCCESS) {                            \
            std::fprintf(stderr, "cuBLAS error at %s:%d: %d\n", __FILE__,   \
                         __LINE__, static_cast<int>(status__));             \
            std::exit(EXIT_FAILURE);                                        \
        }                                                                   \
    } while (0)

// C is column-major (m x n), A is op(A) (m x k), B is op(B) (k x n).
inline void cublas_hgemm_ref(cublasHandle_t handle, cublasOperation_t op_a,
                             cublasOperation_t op_b, int m, int n, int k,
                             const __half* a, int lda, const __half* b,
                             int ldb, __half* c, int ldc) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        handle, op_a, op_b, m, n, k, &alpha, a, CUDA_R_16F, lda, b,
        CUDA_R_16F, ldb, &beta, c, CUDA_R_16F, ldc, CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
