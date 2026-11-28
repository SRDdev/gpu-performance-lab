#pragma once

#include "packing_common.cuh"
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace packing {

__global__ void gemv_w4a16_fused_vectorized_kernel(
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
    const uint4* row_packed_u4 = reinterpret_cast<const uint4*>(packed_weights + row * packed_row_bytes);
    size_t num_u4_per_row = packed_row_bytes / 16;

    size_t num_groups_per_row = (K + group_size - 1) / group_size;
    const float* row_scales = scales + row * num_groups_per_row;

    int group_shift = 7;
    if (group_size == 32) group_shift = 5;
    else if (group_size == 64) group_shift = 6;
    else if (group_size == 128) group_shift = 7;

    for (size_t u4_idx = lane; u4_idx < num_u4_per_row; u4_idx += 32) {
        uint4 packed_vec = row_packed_u4[u4_idx];
        uint32_t words[4] = { packed_vec.x, packed_vec.y, packed_vec.z, packed_vec.w };
        size_t base_col = u4_idx * 32;

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t word = words[w];
            size_t word_base_col = base_col + w * 8;

            const float4* act_f4 = reinterpret_cast<const float4*>(activations + word_base_col);
            float4 act0 = act_f4[0];
            float4 act1 = act_f4[1];

            int8_t w0 = sign_extend_int4(static_cast<uint8_t>(word & 0x0F));
            int8_t w1 = sign_extend_int4(static_cast<uint8_t>((word >> 4) & 0x0F));
            int8_t w2 = sign_extend_int4(static_cast<uint8_t>((word >> 8) & 0x0F));
            int8_t w3 = sign_extend_int4(static_cast<uint8_t>((word >> 12) & 0x0F));
            int8_t w4 = sign_extend_int4(static_cast<uint8_t>((word >> 16) & 0x0F));
            int8_t w5 = sign_extend_int4(static_cast<uint8_t>((word >> 20) & 0x0F));
            int8_t w6 = sign_extend_int4(static_cast<uint8_t>((word >> 24) & 0x0F));
            int8_t w7 = sign_extend_int4(static_cast<uint8_t>((word >> 28) & 0x0F));

            float s = row_scales[word_base_col >> group_shift];

            thread_sum += (static_cast<float>(w0) * act0.x +
                           static_cast<float>(w1) * act0.y +
                           static_cast<float>(w2) * act0.z +
                           static_cast<float>(w3) * act0.w +
                           static_cast<float>(w4) * act1.x +
                           static_cast<float>(w5) * act1.y +
                           static_cast<float>(w6) * act1.z +
                           static_cast<float>(w7) * act1.w) * s;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        thread_sum += __shfl_down_sync(0xFFFFFFFF, thread_sum, offset);
    }

    if (lane == 0) {
        output[row] = thread_sum;
    }
}

inline void launch_gemv_w4a16_fused_vectorized(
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
    gemv_w4a16_fused_vectorized_kernel<<<grid, block, 0, stream>>>(
        d_packed_weights, d_scales, group_size, d_activations, d_output, M, K
    );
}

} // namespace packing
} // namespace quant_lab
