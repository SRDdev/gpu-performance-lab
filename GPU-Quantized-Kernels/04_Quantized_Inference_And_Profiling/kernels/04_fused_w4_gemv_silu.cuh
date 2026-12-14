#pragma once

#include "01_unfused_w4_dequant.cuh"
#include <cstdint>
#include <cuda_runtime.h>
#include <math.h>

namespace quant_lab {
namespace inference {

// Fused W4 dequantization + GEMV + SiLU (128-bit uint4 weight loads, float4 activations)
__global__ void fused_w4_gemv_silu_kernel(
    const uint8_t* __restrict__ packed_w,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K, int group_shift
) {
    int row = blockIdx.x;
    if (row >= M) return;

    int lane = threadIdx.x;
    int packed_row_bytes = K / 2;
    const uint4* w_u4 = (const uint4*)(packed_w + row * packed_row_bytes);
    int num_u4 = packed_row_bytes / 16;

    int groups_per_row = K >> group_shift;
    const float* row_scales = scales + row * groups_per_row;

    float sum = 0.0f;

    for (int i = lane; i < num_u4; i += 32) {
        uint4 vec = w_u4[i];
        uint32_t words[4] = { vec.x, vec.y, vec.z, vec.w };
        int base_col = i * 32;

        #pragma unroll
        for (int w = 0; w < 4; w++) {
            uint32_t word = words[w];
            int col0 = base_col + w * 8;

            const float4* x_f4 = (const float4*)(x + col0);
            float4 x0 = x_f4[0];
            float4 x1 = x_f4[1];

            int8_t w0 = sign_extend_i4((uint8_t)(word & 0x0F));
            int8_t w1 = sign_extend_i4((uint8_t)((word >> 4) & 0x0F));
            int8_t w2 = sign_extend_i4((uint8_t)((word >> 8) & 0x0F));
            int8_t w3 = sign_extend_i4((uint8_t)((word >> 12) & 0x0F));
            int8_t w4 = sign_extend_i4((uint8_t)((word >> 16) & 0x0F));
            int8_t w5 = sign_extend_i4((uint8_t)((word >> 20) & 0x0F));
            int8_t w6 = sign_extend_i4((uint8_t)((word >> 24) & 0x0F));
            int8_t w7 = sign_extend_i4((uint8_t)((word >> 28) & 0x0F));

            float s = row_scales[col0 >> group_shift];

            sum += ((float)w0 * x0.x + (float)w1 * x0.y +
                    (float)w2 * x0.z + (float)w3 * x0.w +
                    (float)w4 * x1.x + (float)w5 * x1.y +
                    (float)w6 * x1.z + (float)w7 * x1.w) * s;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, off);
    }

    if (lane == 0) {
        y[row] = sum / (1.0f + expf(-sum));
    }
}

inline void launch_fused_w4_gemv_silu(
    const uint8_t* d_packed_w, const float* d_scales, const float* d_x,
    float* d_y, int M, int K, int group_size, cudaStream_t stream = nullptr
) {
    int shift = 7;
    if (group_size == 32) shift = 5;
    else if (group_size == 64) shift = 6;
    else if (group_size == 128) shift = 7;

    fused_w4_gemv_silu_kernel<<<M, 32, 0, stream>>>(
        d_packed_w, d_scales, d_x, d_y, M, K, shift
    );
}

} // namespace inference
} // namespace quant_lab
