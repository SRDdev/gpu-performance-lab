#pragma once

#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace gemm {

/**
 * @brief Naive INT8 GEMM kernel on CUDA Cores.
 * Each thread computes one output element C[m, n] with explicit zero-point subtraction.
 */
__global__ void naive_int8_gemm_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    float* __restrict__ C,
    size_t M,
    size_t N,
    size_t K,
    float combined_scale,
    int32_t zp_a,
    int32_t zp_b
) {
    size_t m = blockIdx.y * blockDim.y + threadIdx.y;
    size_t n = blockIdx.x * blockDim.x + threadIdx.x;

    if (m < M && n < N) {
        int32_t acc = 0;
        for (size_t k = 0; k < K; ++k) {
            int32_t a_val = static_cast<int32_t>(A[m * K + k]) - zp_a;
            int32_t b_val = static_cast<int32_t>(B[k * N + n]) - zp_b;
            acc += a_val * b_val;
        }
        C[m * N + n] = static_cast<float>(acc) * combined_scale;
    }
}

inline void launch_naive_int8_gemm(
    const int8_t* d_A,
    const int8_t* d_B,
    float* d_C,
    size_t M,
    size_t N,
    size_t K,
    float scale_a,
    int32_t zp_a,
    float scale_b,
    int32_t zp_b,
    cudaStream_t stream = nullptr
) {
    dim3 block(16, 16);
    dim3 grid(
        static_cast<unsigned int>((N + block.x - 1) / block.x),
        static_cast<unsigned int>((M + block.y - 1) / block.y)
    );
    naive_int8_gemm_kernel<<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, M, N, K, scale_a * scale_b, zp_a, zp_b
    );
}

} // namespace gemm
} // namespace quant_lab
