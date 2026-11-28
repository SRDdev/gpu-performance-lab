#pragma once

#include "packing_common.cuh"
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace packing {

__global__ void unpack_int4_scalar_kernel(
    const uint8_t* __restrict__ input,
    int8_t* __restrict__ output,
    size_t num_elements
) {
    size_t byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t elem_idx = byte_idx * 2;

    if (elem_idx < num_elements) {
        uint8_t byte_val = input[byte_idx];
        output[elem_idx] = sign_extend_int4(byte_val & 0x0F);
        if (elem_idx + 1 < num_elements) {
            output[elem_idx + 1] = sign_extend_int4((byte_val >> 4) & 0x0F);
        }
    }
}

inline void launch_unpack_int4_to_int8(
    const uint8_t* d_input,
    int8_t* d_output,
    size_t num_elements,
    cudaStream_t stream = nullptr
) {
    size_t packed_bytes = (num_elements + 1) / 2;
    int block_size = 256;
    int grid_size = static_cast<int>((packed_bytes + block_size - 1) / block_size);
    if (grid_size > 0) {
        unpack_int4_scalar_kernel<<<grid_size, block_size, 0, stream>>>(d_input, d_output, num_elements);
    }
}

} // namespace packing
} // namespace quant_lab
