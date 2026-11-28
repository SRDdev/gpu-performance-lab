#pragma once

#include "packing_common.cuh"
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace packing {

__global__ void pack_int8_to_int4_kernel(
    const int8_t* __restrict__ input,
    uint8_t* __restrict__ output,
    size_t num_elements
) {
    size_t byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t elem_idx = byte_idx * 2;

    if (elem_idx < num_elements) {
        uint8_t low = clamp_and_mask_int4(input[elem_idx]);
        uint8_t high = 0;
        if (elem_idx + 1 < num_elements) {
            high = clamp_and_mask_int4(input[elem_idx + 1]);
        }
        output[byte_idx] = low | (high << 4);
    }
}

inline void launch_pack_int8_to_int4(
    const int8_t* d_input,
    uint8_t* d_output,
    size_t num_elements,
    cudaStream_t stream = nullptr
) {
    size_t packed_bytes = (num_elements + 1) / 2;
    int block_size = 256;
    int grid_size = static_cast<int>((packed_bytes + block_size - 1) / block_size);
    if (grid_size > 0) {
        pack_int8_to_int4_kernel<<<grid_size, block_size, 0, stream>>>(d_input, d_output, num_elements);
    }
}

} // namespace packing
} // namespace quant_lab
