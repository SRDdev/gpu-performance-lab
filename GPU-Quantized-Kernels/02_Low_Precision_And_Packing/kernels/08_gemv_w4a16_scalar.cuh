#pragma once

#include "packing_common.cuh"
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace packing {

__global__ void gemv_w4a16_scalar_kernel(
    const uint8_t* __restrict__ packed_weights, // [M, K/2]
    const float* __restrict__ scales,           // [M, num_groups]
    size_t group_size,
    const float* __restrict__ activations,      // [K]
    float* __restrict__ output,                 // [M]
    size_t M,
    size_t K
) {
    size_t row = blockIdx.x;
    if (row >= M) return;

    int lane = threadIdx.x;
    float thread_sum = 0.0f;

    size_t packed_row_bytes = K / 2;
    const uint8_t* row_packed = packed_weights + row * packed_row_bytes;
    size_t num_groups_per_row = (K + group_size - 1) / group_size;
    const float* row_scales = scales + row * num_groups_per_row;

    for (size_t byte_col = lane; byte_col < packed_row_bytes; byte_col += 32) {
        uint8_t byte_val = row_packed[byte_col];
        size_t col0 = byte_col * 2;
        size_t col1 = col0 + 1;

        int8_t w0 = sign_extend_int4(byte_val & 0x0F);
        int8_t w1 = sign_extend_int4((byte_val >> 4) & 0x0F);

        float s0 = row_scales[col0 / group_size];
        float s1 = row_scales[col1 / group_size];

        thread_sum += (static_cast<float>(w0) * s0) * activations[col0];
        thread_sum += (static_cast<float>(w1) * s1) * activations[col1];
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        thread_sum += __shfl_down_sync(0xFFFFFFFF, thread_sum, offset);
    }

    if (lane == 0) {
        output[row] = thread_sum;
    }
}

inline void launch_gemv_w4a16_scalar(
    const uint8_t* d_packed_weights,
    const float* d_scales,
    size_t group_size,
    const float* d_activations,
    float* d_output,
    size_t M,
    size_t K,
    cudaStream_t stream = nullptr
) {
    dim3 block(32);
    dim3 grid(static_cast<unsigned int>(M));
    gemv_w4a16_scalar_kernel<<<grid, block, 0, stream>>>(
        d_packed_weights, d_scales, group_size, d_activations, d_output, M, K
    );
}

} // namespace packing
} // namespace quant_lab
