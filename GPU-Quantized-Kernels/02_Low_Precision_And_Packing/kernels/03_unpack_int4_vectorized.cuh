#pragma once

#include "packing_common.cuh"
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace packing {

__global__ void unpack_int4_vectorized_kernel(
    const uint8_t* __restrict__ input,
    int8_t* __restrict__ output,
    size_t num_elements
) {
    size_t word_idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t elem_start = word_idx * 8;

    if (elem_start < num_elements) {
        const uint32_t* in_u32 = reinterpret_cast<const uint32_t*>(input);
        size_t total_u32 = (num_elements + 7) / 8;

        if (word_idx < total_u32) {
            uint32_t packed_word = in_u32[word_idx];

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (elem_start + i < num_elements) {
                    uint8_t byte_val = static_cast<uint8_t>(packed_word >> ((i / 2) * 8));
                    uint8_t nibble = (i % 2 == 0) ? (byte_val & 0x0F) : ((byte_val >> 4) & 0x0F);
                    output[elem_start + i] = sign_extend_int4(nibble);
                }
            }
        }
    }
}

inline void launch_unpack_int4_vectorized(
    const uint8_t* d_input,
    int8_t* d_output,
    size_t num_elements,
    cudaStream_t stream = nullptr
) {
    size_t total_words = (num_elements + 7) / 8;
    int block_size = 256;
    int grid_size = static_cast<int>((total_words + block_size - 1) / block_size);
    if (grid_size > 0) {
        unpack_int4_vectorized_kernel<<<grid_size, block_size, 0, stream>>>(d_input, d_output, num_elements);
    }
}

} // namespace packing
} // namespace quant_lab
