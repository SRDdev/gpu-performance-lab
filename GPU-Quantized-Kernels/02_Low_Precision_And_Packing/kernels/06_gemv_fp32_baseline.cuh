#pragma once

#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace packing {

__global__ void gemv_fp32_baseline_kernel(
    const float* __restrict__ weights,     // [M, K]
    const float* __restrict__ activations, // [K]
    float* __restrict__ output,            // [M]
    size_t M,
    size_t K
) {
    size_t row = blockIdx.x;
    if (row >= M) return;

    int lane = threadIdx.x;
    float thread_sum = 0.0f;

    const float* row_weights = weights + row * K;

    for (size_t col = lane; col < K; col += 32) {
        thread_sum += row_weights[col] * activations[col];
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        thread_sum += __shfl_down_sync(0xFFFFFFFF, thread_sum, offset);
    }

    if (lane == 0) {
        output[row] = thread_sum;
    }
}

inline void launch_gemv_fp32_baseline(
    const float* d_weights,
    const float* d_activations,
    float* d_output,
    size_t M,
    size_t K,
    cudaStream_t stream = nullptr
) {
    dim3 block(32);
    dim3 grid(static_cast<unsigned int>(M));
    gemv_fp32_baseline_kernel<<<grid, block, 0, stream>>>(d_weights, d_activations, d_output, M, K);
}

} // namespace packing
} // namespace quant_lab
