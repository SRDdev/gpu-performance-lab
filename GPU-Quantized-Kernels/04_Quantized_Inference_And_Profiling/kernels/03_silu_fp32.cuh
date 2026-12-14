#pragma once

#include <cuda_runtime.h>
#include <math.h>

namespace quant_lab {
namespace inference {

// Pass 3 of unfused pipeline: element-wise SiLU(x) = x / (1 + exp(-x))
__global__ void silu_fp32_kernel(float* __restrict__ y, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float v = y[idx];
        y[idx] = v / (1.0f + expf(-v));
    }
}

inline void launch_silu_fp32(float* d_y, int N, cudaStream_t stream = nullptr) {
    int block = 256;
    int grid = (N + block - 1) / block;
    silu_fp32_kernel<<<grid, block, 0, stream>>>(d_y, N);
}

} // namespace inference
} // namespace quant_lab
