#pragma once

#include "packing_common.cuh"
#include "06_gemv_fp32_baseline.cuh"
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace packing {

__global__ void dequantize_w4_to_dram_fp32_kernel(
    const uint8_t* __restrict__ packed_weights, // [M, K/2]
    const float* __restrict__ scales,           // [M, num_groups]
    size_t group_size,
    float* __restrict__ temp_fp32_weights,       // [M, K]
    size_t M,
    size_t K
) {
    size_t total_elements = M * K;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t elem_idx = idx * 2;

    if (elem_idx < total_elements) {
        size_t row = elem_idx / K;
        size_t col = elem_idx % K;
        size_t num_groups_per_row = (K + group_size - 1) / group_size;

        uint8_t byte_val = packed_weights[idx];
        int8_t w0 = sign_extend_int4(byte_val & 0x0F);
        int8_t w1 = sign_extend_int4((byte_val >> 4) & 0x0F);

        float s0 = scales[row * num_groups_per_row + (col / group_size)];
        temp_fp32_weights[elem_idx] = static_cast<float>(w0) * s0;

        if (elem_idx + 1 < total_elements) {
            size_t col1 = (elem_idx + 1) % K;
            float s1 = scales[row * num_groups_per_row + (col1 / group_size)];
            temp_fp32_weights[elem_idx + 1] = static_cast<float>(w1) * s1;
        }
    }
}

inline void launch_gemv_w4a16_unfused(
    const uint8_t* d_packed_weights,
    const float* d_scales,
    size_t group_size,
    const float* d_activations,
    float* d_temp_weights,
    float* d_output,
    size_t M,
    size_t K,
    cudaStream_t stream = nullptr
) {
    // Pass 1: Dequantize INT4 to DRAM FP32 buffer
    size_t packed_bytes = (M * K + 1) / 2;
    int block_size = 256;
    int grid_size = static_cast<int>((packed_bytes + block_size - 1) / block_size);
    dequantize_w4_to_dram_fp32_kernel<<<grid_size, block_size, 0, stream>>>(
        d_packed_weights, d_scales, group_size, d_temp_weights, M, K
    );

    // Pass 2: Stream FP32 from DRAM into GEMV
    dim3 gemv_block(32);
    dim3 gemv_grid(static_cast<unsigned int>(M));
    gemv_fp32_baseline_kernel<<<gemv_grid, gemv_block, 0, stream>>>(
        d_temp_weights, d_activations, d_output, M, K
    );
}

} // namespace packing
} // namespace quant_lab
