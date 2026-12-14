#pragma once

#include <cuda_runtime.h>

namespace quant_lab {
namespace inference {

// Pass 2 of unfused pipeline: FP32 GEMV (1 warp per row)
__global__ void gemv_fp32_kernel(
    const float* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M, int K
) {
    int row = blockIdx.x;
    if (row >= M) return;

    int lane = threadIdx.x;
    const float* w_row = W + row * K;
    const float4* w4 = (const float4*)w_row;
    const float4* x4 = (const float4*)x;
    int k4 = K / 4;

    float sum = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        float4 wv = w4[i];
        float4 xv = x4[i];
        sum += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_down_sync(0xFFFFFFFF, sum, off);
    }

    if (lane == 0) y[row] = sum;
}

inline void launch_gemv_fp32(
    const float* d_W, const float* d_x, float* d_y,
    int M, int K, cudaStream_t stream = nullptr
) {
    gemv_fp32_kernel<<<M, 32, 0, stream>>>(d_W, d_x, d_y, M, K);
}

} // namespace inference
} // namespace quant_lab
