#include "packing_kernels.cuh"
#include <cuda_runtime.h>
#include <cstdio>

namespace quant_lab {
namespace packing {

// ============================================================================
// Device Helpers: Bit manipulation & Sign extension
// ============================================================================

__device__ __forceinline__ int8_t device_sign_extend_int4(uint8_t nibble) {
    // Arithmetic right shift by 4 propagates bit 3 (the sign bit) into bits 4..7
    int8_t val = static_cast<int8_t>(nibble << 4);
    return static_cast<int8_t>(val >> 4);
}

__device__ __forceinline__ int8_t device_sign_extend_int2(uint8_t bits) {
    int8_t val = static_cast<int8_t>(bits << 6);
    return static_cast<int8_t>(val >> 6);
}

__device__ __forceinline__ uint8_t device_clamp_and_mask_int4(int8_t val) {
    val = (val < -8) ? -8 : ((val > 7) ? 7 : val);
    return static_cast<uint8_t>(val) & 0x0F;
}

__device__ __forceinline__ uint8_t device_clamp_and_mask_int2(int8_t val) {
    val = (val < -2) ? -2 : ((val > 1) ? 1 : val);
    return static_cast<uint8_t>(val) & 0x03;
}

// ============================================================================
// INT4 Packing Kernel
// Each thread packs 2 INT8 elements into 1 byte (uint8_t).
// ============================================================================

__global__ void pack_int8_to_int4_kernel(
    const int8_t* __restrict__ input,
    uint8_t* __restrict__ output,
    size_t num_elements
) {
    size_t byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t elem_idx = byte_idx * 2;

    if (elem_idx < num_elements) {
        uint8_t low = device_clamp_and_mask_int4(input[elem_idx]);
        uint8_t high = 0;
        if (elem_idx + 1 < num_elements) {
            high = device_clamp_and_mask_int4(input[elem_idx + 1]);
        }
        output[byte_idx] = low | (high << 4);
    }
}

void launch_pack_int8_to_int4(
    const int8_t* d_input,
    uint8_t* d_output,
    size_t num_elements,
    cudaStream_t stream
) {
    size_t packed_bytes = (num_elements + 1) / 2;
    int block_size = 256;
    int grid_size = static_cast<int>((packed_bytes + block_size - 1) / block_size);
    if (grid_size > 0) {
        pack_int8_to_int4_kernel<<<grid_size, block_size, 0, stream>>>(d_input, d_output, num_elements);
    }
}

// ============================================================================
// INT4 Unpacking Kernel (Scalar Baseline)
// Each thread reads a byte and emits 2 signed INT8 values.
// ============================================================================

__global__ void unpack_int4_to_int8_kernel(
    const uint8_t* __restrict__ input,
    int8_t* __restrict__ output,
    size_t num_elements
) {
    size_t byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t elem_idx = byte_idx * 2;

    if (elem_idx < num_elements) {
        uint8_t byte_val = input[byte_idx];
        output[elem_idx] = device_sign_extend_int4(byte_val & 0x0F);
        if (elem_idx + 1 < num_elements) {
            output[elem_idx + 1] = device_sign_extend_int4((byte_val >> 4) & 0x0F);
        }
    }
}

void launch_unpack_int4_to_int8(
    const uint8_t* d_input,
    int8_t* d_output,
    size_t num_elements,
    cudaStream_t stream
) {
    size_t packed_bytes = (num_elements + 1) / 2;
    int block_size = 256;
    int grid_size = static_cast<int>((packed_bytes + block_size - 1) / block_size);
    if (grid_size > 0) {
        unpack_int4_to_int8_kernel<<<grid_size, block_size, 0, stream>>>(d_input, d_output, num_elements);
    }
}

// ============================================================================
// INT4 Vectorized Unpacking Kernel
// Each thread reads 32-bit (uint32_t = 4 bytes = 8 INT4 values) and writes
// out 8 INT8 values (stored as two uint32_t words).
// ============================================================================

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
                    output[elem_start + i] = device_sign_extend_int4(nibble);
                }
            }
        }
    }
}

void launch_unpack_int4_vectorized(
    const uint8_t* d_input,
    int8_t* d_output,
    size_t num_elements,
    cudaStream_t stream
) {
    size_t total_words = (num_elements + 7) / 8;
    int block_size = 256;
    int grid_size = static_cast<int>((total_words + block_size - 1) / block_size);
    if (grid_size > 0) {
        unpack_int4_vectorized_kernel<<<grid_size, block_size, 0, stream>>>(d_input, d_output, num_elements);
    }
}

// ============================================================================
// INT2 Packing & Unpacking Kernels
// 4 elements packed per byte.
// ============================================================================

__global__ void pack_int8_to_int2_kernel(
    const int8_t* __restrict__ input,
    uint8_t* __restrict__ output,
    size_t num_elements
) {
    size_t byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t elem_idx = byte_idx * 4;

    if (elem_idx < num_elements) {
        uint8_t b0 = device_clamp_and_mask_int2(input[elem_idx]);
        uint8_t b1 = (elem_idx + 1 < num_elements) ? device_clamp_and_mask_int2(input[elem_idx + 1]) : 0;
        uint8_t b2 = (elem_idx + 2 < num_elements) ? device_clamp_and_mask_int2(input[elem_idx + 2]) : 0;
        uint8_t b3 = (elem_idx + 3 < num_elements) ? device_clamp_and_mask_int2(input[elem_idx + 3]) : 0;
        output[byte_idx] = b0 | (b1 << 2) | (b2 << 4) | (b3 << 6);
    }
}

void launch_pack_int8_to_int2(
    const int8_t* d_input,
    uint8_t* d_output,
    size_t num_elements,
    cudaStream_t stream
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
                output[elem_idx + i] = device_sign_extend_int2(bits);
            }
        }
    }
}

void launch_unpack_int2_to_int8(
    const uint8_t* d_input,
    int8_t* d_output,
    size_t num_elements,
    cudaStream_t stream
) {
    size_t packed_bytes = (num_elements + 3) / 4;
    int block_size = 256;
    int grid_size = static_cast<int>((packed_bytes + block_size - 1) / block_size);
    if (grid_size > 0) {
        unpack_int2_to_int8_kernel<<<grid_size, block_size, 0, stream>>>(d_input, d_output, num_elements);
    }
}

// ============================================================================
// INT8 Dot Product with Widened INT32 Accumulation (__dp4a)
// ============================================================================

__global__ void int8_dot_product_kernel(
    const int8_t* __restrict__ a,
    const int8_t* __restrict__ b,
    float scale_a,
    float scale_b,
    float* __restrict__ result,
    size_t num_elements
) {
    // Warp-aggregated reduction using 32-bit packed SIMD loads
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = blockDim.x * gridDim.x;

    const int32_t* a_i32 = reinterpret_cast<const int32_t*>(a);
    const int32_t* b_i32 = reinterpret_cast<const int32_t*>(b);
    size_t num_i32 = num_elements / 4;

    int32_t thread_acc = 0;

    // Process 4 elements at a time using __dp4a intrinsic
    for (size_t i = tid; i < num_i32; i += stride) {
#if __CUDA_ARCH__ >= 610
        thread_acc = __dp4a(a_i32[i], b_i32[i], thread_acc);
#else
        // Fallback for architectures without hardware __dp4a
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

    // Process remaining elements (if num_elements % 4 != 0)
    size_t tail_start = num_i32 * 4;
    for (size_t i = tail_start + tid; i < num_elements; i += stride) {
        thread_acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }

    // Warp reduction using shuffle down
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        thread_acc += __shfl_down_sync(0xFFFFFFFF, thread_acc, offset);
    }

    // Shared memory for block reduction
    __shared__ int32_t warp_sums[32];
    int lane = threadIdx.x % 32;
    int warp_id = threadIdx.x / 32;

    if (lane == 0) {
        warp_sums[warp_id] = thread_acc;
    }
    __syncthreads();

    // First warp reduces the warp sums
    int32_t block_acc = 0;
    int num_warps = blockDim.x / 32;
    if (threadIdx.x < 32) {
        block_acc = (threadIdx.x < num_warps) ? warp_sums[threadIdx.x] : 0;
        #pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            block_acc += __shfl_down_sync(0xFFFFFFFF, block_acc, offset);
        }
    }

    // Block 0 writes output with atomicAdd
    if (threadIdx.x == 0) {
        float scaled_block_sum = static_cast<float>(block_acc) * (scale_a * scale_b);
        atomicAdd(result, scaled_block_sum);
    }
}

void launch_int8_dot_product(
    const int8_t* d_a,
    const int8_t* d_b,
    float scale_a,
    float scale_b,
    float* d_result,
    size_t num_elements,
    cudaStream_t stream
) {
    cudaMemsetAsync(d_result, 0, sizeof(float), stream);
    int block_size = 256;
    int grid_size = 128; // Grid stride loop
    int8_dot_product_kernel<<<grid_size, block_size, 0, stream>>>(
        d_a, d_b, scale_a, scale_b, d_result, num_elements
    );
}

} // namespace packing
} // namespace quant_lab
