#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace quant_lab {
namespace gemm {

__global__ void naive_int8_gemm_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    float* __restrict__ C,
    int M, int N, int K,
    float scale, int zp_a, int zp_b
) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    int acc = 0;
    for (int k = 0; k < K; k++) {
        int a = (int)A[row * K + k] - zp_a;
        int b = (int)B[k * N + col] - zp_b;
        acc += a * b;
    }
    C[row * N + col] = (float)acc * scale;
}

inline void launch_naive_int8_gemm(
    const int8_t* d_A, const int8_t* d_B, float* d_C,
    size_t M, size_t N, size_t K,
    float scale_a, int32_t zp_a,
    float scale_b, int32_t zp_b,
    cudaStream_t stream = nullptr
) {
    dim3 block(16, 16);
    dim3 grid((N + 15) / 16, (M + 15) / 16);
    naive_int8_gemm_kernel<<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, (int)M, (int)N, (int)K, scale_a * scale_b, zp_a, zp_b
    );
}

} // namespace gemm
} // namespace quant_lab
