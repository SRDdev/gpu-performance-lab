#pragma once

#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace packing {

__global__ void int8_dot_product_dp4a_kernel(
    const int8_t* __restrict__ a,
    const int8_t* __restrict__ b,
    float scale_a,
    float scale_b,
    float* __restrict__ result,
    size_t num_elements
) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    const int32_t* a_i32 = reinterpret_cast<const int32_t*>(a);
    const int32_t* b_i32 = reinterpret_cast<const int32_t*>(b);
    size_t num_i32 = num_elements / 4;

    int32_t thread_acc = 0;

    for (size_t i = tid; i < num_i32; i += stride) {
#if __CUDA_ARCH__ >= 610
        thread_acc = __dp4a(a_i32[i], b_i32[i], thread_acc);
#else
        int32_t va = a_i32[i];
        int32_t vb = b_i32[i];
        int8_t a0 = static_cast<int8_t>(va & 0xFF);
        int8_t a1 = static_cast<int8_t>((va >> 8) & 0xFF);
        int8_t a2 = static_cast<int8_t>((va >> 16) & 0xFF);
        int8_t a3 = static_cast<int8_t>((va >> 24) & 0xFF);
        int8_t b0 = static_cast<int8_t>(vb & 0xFF);
        int8_t b1 = static_cast<int8_t>((vb >> 8) & 0xFF);
        int8_t b2 = static_cast<int8_t>((vb >> 16) & 0xFF);
        int8_t b3 = static_cast<int8_t>((vb >> 24) & 0xFF);
        thread_acc += (a0 * b0) + (a1 * b1) + (a2 * b2) + (a3 * b3);
#endif
    }

    size_t tail_start = num_i32 * 4;
    for (size_t i = tail_start + tid; i < num_elements; i += stride) {
        thread_acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }

    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        thread_acc += __shfl_down_sync(0xFFFFFFFF, thread_acc, offset);
    }

    __shared__ int32_t warp_sums[32];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    if (lane == 0) {
        warp_sums[warp_id] = thread_acc;
    }
    __syncthreads();

    int32_t block_acc = 0;
    int num_warps = blockDim.x / 32;
    if (threadIdx.x < 32) {
        block_acc = (threadIdx.x < num_warps) ? warp_sums[threadIdx.x] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            block_acc += __shfl_down_sync(0xFFFFFFFF, block_acc, offset);
        }
    }

    if (threadIdx.x == 0) {
        float scaled_block_sum = static_cast<float>(block_acc) * (scale_a * scale_b);
        atomicAdd(result, scaled_block_sum);
    }
}

inline void launch_int8_dot_product(
    const int8_t* d_a,
    const int8_t* d_b,
    float scale_a,
    float scale_b,
    float* d_result,
    size_t num_elements,
    cudaStream_t stream = nullptr
) {
    cudaMemsetAsync(d_result, 0, sizeof(float), stream);
    int block_size = 256;
    int grid_size = 128;
    int8_dot_product_dp4a_kernel<<<grid_size, block_size, 0, stream>>>(
        d_a, d_b, scale_a, scale_b, d_result, num_elements
    );
}

} // namespace packing
} // namespace quant_lab
