#pragma once

#include "packing_common.cuh"
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace packing {

__global__ void pack_int8_to_int2_kernel(
    const int8_t* __restrict__ input,
    uint8_t* __restrict__ output,
    size_t num_elements
) {
    size_t byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t elem_idx = byte_idx * 4;

    if (elem_idx < num_elements) {
        uint8_t b0 = clamp_and_mask_int2(input[elem_idx]);
        uint8_t b1 = (elem_idx + 1 < num_elements) ? clamp_and_mask_int2(input[elem_idx + 1]) : 0;
        uint8_t b2 = (elem_idx + 2 < num_elements) ? clamp_and_mask_int2(input[elem_idx + 2]) : 0;
        uint8_t b3 = (elem_idx + 3 < num_elements) ? clamp_and_mask_int2(input[elem_idx + 3]) : 0;
        output[byte_idx] = b0 | (b1 << 2) | (b2 << 4) | (b3 << 6);
    }
}

inline void launch_pack_int8_to_int2(
    const int8_t* d_input,
    uint8_t* d_output,
    size_t num_elements,
    cudaStream_t stream = nullptr
) {
    size_t packed_bytes = (num_elements + 3) / 4;
    int block_size = 256;
    int grid_size = static_cast<int>((packed_bytes + block_size - 1) / block_size);
    if (grid_size > 0) {
        pack_int8_to_int2_kernel<<<grid_size, block_size, 0, stream>>>(d_input, d_output, num_elements);
    }
}

__global__ void unpack_int2_to_int8_kernel(
    const uint8_t* __restrict__ input,
    int8_t* __restrict__ output,
    size_t num_elements
) {
    size_t byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t elem_idx = byte_idx * 4;

    if (elem_idx < num_elements) {
        uint8_t byte_val = input[byte_idx];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (elem_idx + i < num_elements) {
                uint8_t bits = (byte_val >> (i * 2)) & 0x03;
                output[elem_idx + i] = sign_extend_int2(bits);
            }
        }
    }
}

inline void launch_unpack_int2_to_int8(
    const uint8_t* d_input,
    int8_t* d_output,
    size_t num_elements,
    cudaStream_t stream = nullptr
) {
    size_t packed_bytes = (num_elements + 3) / 4;
    int block_size = 256;
    int grid_size = static_cast<int>((packed_bytes + block_size - 1) / block_size);
    if (grid_size > 0) {
        unpack_int2_to_int8_kernel<<<grid_size, block_size, 0, stream>>>(d_input, d_output, num_elements);
    }
}

} // namespace packing
} // namespace quant_lab
