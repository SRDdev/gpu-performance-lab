#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace quant_lab {
namespace inference {

__device__ __forceinline__ int8_t sign_extend_i4(uint8_t nibble) {
    int8_t v = (int8_t)(nibble << 4);
    return (int8_t)(v >> 4);
}

// Pass 1 of unfused pipeline: unpack INT4 weights into a temp FP32 DRAM buffer
__global__ void unfused_w4_dequant_kernel(
    const uint8_t* __restrict__ packed_w,
    const float* __restrict__ scales,
    float* __restrict__ out_fp32,
    int M, int K, int group_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int elem = idx * 2;
    int total = M * K;

    if (elem >= total) return;

    int row = elem / K;
    int col = elem % K;
    int groups_per_row = K / group_size;

    uint8_t b = packed_w[idx];
    int8_t w0 = sign_extend_i4(b & 0x0F);
    int8_t w1 = sign_extend_i4((b >> 4) & 0x0F);

    float s = scales[row * groups_per_row + (col / group_size)];
    out_fp32[elem] = (float)w0 * s;

    if (elem + 1 < total) {
        float s1 = scales[row * groups_per_row + ((col + 1) / group_size)];
        out_fp32[elem + 1] = (float)w1 * s1;
    }
}

inline void launch_unfused_w4_dequant(
    const uint8_t* d_packed_w, const float* d_scales, float* d_out_fp32,
    int M, int K, int group_size, cudaStream_t stream = nullptr
) {
    int packed_bytes = (M * K + 1) / 2;
    int block = 256;
    int grid = (packed_bytes + block - 1) / block;
    unfused_w4_dequant_kernel<<<grid, block, 0, stream>>>(
        d_packed_w, d_scales, d_out_fp32, M, K, group_size
    );
}

} // namespace inference
} // namespace quant_lab
