#include "packing_kernels.cuh"
#include <cuda_runtime.h>

namespace quant_lab {
namespace packing {

// ============================================================================
// Device Helpers: Register-level nibble extraction and sign extension
// ============================================================================

__device__ __forceinline__ int8_t fast_sign_extend_nibble(uint8_t nibble) {
    int8_t val = static_cast<int8_t>(nibble << 4);
    return static_cast<int8_t>(val >> 4);
}

// ============================================================================
// 1. Baseline: Standard FP32 GEMV streaming weights from DRAM
// Matrix size: M rows x K columns. Vector: K elements. Output: M elements.
// Workload: 1 warp per row.
// ============================================================================

__global__ void gemv_fp32_baseline_kernel(
    const float* __restrict__ weights,     // [M, K]
    const float* __restrict__ activations, // [K]
    float* __restrict__ output,            // [M]
    size_t M,
    size_t K
) {
    size_t row = blockIdx.x;
    if (row >= M) return;

    int lane = threadIdx.x;
    float thread_sum = 0.0f;

    const float* row_weights = weights + row * K;

    // Each thread processes elements with a stride of 32 (warp size)
    for (size_t col = lane; col < K; col += 32) {
        thread_sum += row_weights[col] * activations[col];
    }

    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        thread_sum += __shfl_down_sync(0xFFFFFFFF, thread_sum, offset);
    }

    if (lane == 0) {
        output[row] = thread_sum;
    }
}

void launch_gemv_fp32_baseline(
    const float* d_weights,
    const float* d_activations,
    float* d_output,
    size_t M,
    size_t K,
    cudaStream_t stream
) {
    // 32 threads per block (1 warp per row)
    dim3 block(32);
    dim3 grid(static_cast<unsigned int>(M));
    gemv_fp32_baseline_kernel<<<grid, block, 0, stream>>>(d_weights, d_activations, d_output, M, K);
}

// ============================================================================
// 2. Memory Trap 1: Two-Pass Unfused Dequantization
// Pass 1: Unpacks INT4 weights from DRAM and writes full FP32 to DRAM temp buffer.
// Pass 2: Reads FP32 temp buffer from DRAM and computes GEMV.
// ============================================================================

__global__ void dequantize_w4_to_dram_fp32_kernel(
    const uint8_t* __restrict__ packed_weights, // [M, K/2]
    const float* __restrict__ scales,           // [M, num_groups]
    size_t group_size,
    float* __restrict__ temp_fp32_weights,       // [M, K]
    size_t M,
    size_t K
) {
    size_t total_elements = M * K;
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    size_t elem_idx = idx * 2;

    if (elem_idx < total_elements) {
        size_t row = elem_idx / K;
        size_t col = elem_idx % K;
        size_t num_groups_per_row = (K + group_size - 1) / group_size;

        uint8_t byte_val = packed_weights[idx];
        int8_t w0 = fast_sign_extend_nibble(byte_val & 0x0F);
        int8_t w1 = fast_sign_extend_nibble((byte_val >> 4) & 0x0F);

        float s0 = scales[row * num_groups_per_row + (col / group_size)];
        temp_fp32_weights[elem_idx] = static_cast<float>(w0) * s0;

        if (elem_idx + 1 < total_elements) {
            size_t col1 = (elem_idx + 1) % K;
            float s1 = scales[row * num_groups_per_row + (col1 / group_size)];
            temp_fp32_weights[elem_idx + 1] = static_cast<float>(w1) * s1;
        }
    }
}

void launch_gemv_w4a16_unfused(
    const uint8_t* d_packed_weights,
    const float* d_scales,
    size_t group_size,
    const float* d_activations,
    float* d_temp_weights,
    float* d_output,
    size_t M,
    size_t K,
    cudaStream_t stream
) {
    // Pass 1: Dequantize INT4 to DRAM FP32
    size_t packed_bytes = (M * K + 1) / 2;
    int block_size = 256;
    int grid_size = static_cast<int>((packed_bytes + block_size - 1) / block_size);
    dequantize_w4_to_dram_fp32_kernel<<<grid_size, block_size, 0, stream>>>(
        d_packed_weights, d_scales, group_size, d_temp_weights, M, K
    );

    // Pass 2: Read FP32 back from DRAM and compute GEMV
    dim3 gemv_block(32);
    dim3 gemv_grid(static_cast<unsigned int>(M));
    gemv_fp32_baseline_kernel<<<gemv_grid, gemv_block, 0, stream>>>(
        d_temp_weights, d_activations, d_output, M, K
    );
}

// ============================================================================
// 3. Memory Trap 2: Scalar / Non-vectorized Dequantization
// Each thread reads individual 1-byte chunks from DRAM and unpacks 2 nibbles
// sequentially with scalar operations.
// ============================================================================

__global__ void gemv_w4a16_scalar_kernel(
    const uint8_t* __restrict__ packed_weights, // [M, K/2]
    const float* __restrict__ scales,           // [M, num_groups]
    size_t group_size,
    const float* __restrict__ activations,      // [K]
    float* __restrict__ output,                 // [M]
    size_t M,
    size_t K
) {
    size_t row = blockIdx.x;
    if (row >= M) return;

    int lane = threadIdx.x;
    float thread_sum = 0.0f;

    size_t packed_row_bytes = K / 2;
    const uint8_t* row_packed = packed_weights + row * packed_row_bytes;
    size_t num_groups_per_row = (K + group_size - 1) / group_size;
    const float* row_scales = scales + row * num_groups_per_row;

    // Threads in warp stride across the packed row 1 byte at a time
    for (size_t byte_col = lane; byte_col < packed_row_bytes; byte_col += 32) {
        uint8_t byte_val = row_packed[byte_col];
        size_t col0 = byte_col * 2;
        size_t col1 = col0 + 1;

        int8_t w0 = fast_sign_extend_nibble(byte_val & 0x0F);
        int8_t w1 = fast_sign_extend_nibble((byte_val >> 4) & 0x0F);

        float s0 = row_scales[col0 / group_size];
        float s1 = row_scales[col1 / group_size];

        thread_sum += (static_cast<float>(w0) * s0) * activations[col0];
        thread_sum += (static_cast<float>(w1) * s1) * activations[col1];
    }

    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        thread_sum += __shfl_down_sync(0xFFFFFFFF, thread_sum, offset);
    }

    if (lane == 0) {
        output[row] = thread_sum;
    }
}

void launch_gemv_w4a16_scalar(
    const uint8_t* d_packed_weights,
    const float* d_scales,
    size_t group_size,
    const float* d_activations,
    float* d_output,
    size_t M,
    size_t K,
    cudaStream_t stream
) {
    dim3 block(32);
    dim3 grid(static_cast<unsigned int>(M));
    gemv_w4a16_scalar_kernel<<<grid, block, 0, stream>>>(
        d_packed_weights, d_scales, group_size, d_activations, d_output, M, K
    );
}

// ============================================================================
// 4. The Solution: Fused Vectorized In-Register Dequantization (128-bit loads)
// Each thread loads uint4 (16 bytes = 32 packed INT4 weights) in a single instruction.
// Entire warp loads 32 * 16 bytes = 512 bytes per collective memory transaction!
// Unpacks 32 weights directly in registers and computes fused dot product.
// ============================================================================

__global__ void gemv_w4a16_fused_vectorized_kernel(
    const uint8_t* __restrict__ packed_weights, // [M, K/2]
    const float* __restrict__ scales,           // [M, num_groups]
    size_t group_size,
    const float* __restrict__ activations,      // [K]
    float* __restrict__ output,                 // [M]
    size_t M,
    size_t K
) {
    size_t row = blockIdx.x;
    if (row >= M) return;

    int lane = threadIdx.x;
    float thread_sum = 0.0f;

    size_t packed_row_bytes = K / 2;
    // Interpret row as an array of uint4 (16-byte vectorized chunks)
    const uint4* row_packed_u4 = reinterpret_cast<const uint4*>(packed_weights + row * packed_row_bytes);
    size_t num_u4_per_row = packed_row_bytes / 16;

    size_t num_groups_per_row = (K + group_size - 1) / group_size;
    const float* row_scales = scales + row * num_groups_per_row;

    // Stride across 16-byte chunks (each uint4 contains 32 INT4 values)
    for (size_t u4_idx = lane; u4_idx < num_u4_per_row; u4_idx += 32) {
        // Single 128-bit load from global memory into 4 32-bit registers
        uint4 packed_vec = row_packed_u4[u4_idx];
        uint32_t words[4] = { packed_vec.x, packed_vec.y, packed_vec.z, packed_vec.w };

        size_t base_col = u4_idx * 32;

        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t word = words[w];
            size_t word_base_col = base_col + w * 8;

            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint8_t byte_val = static_cast<uint8_t>(word >> (b * 8));
                size_t col0 = word_base_col + b * 2;
                size_t col1 = col0 + 1;

                int8_t w0 = fast_sign_extend_nibble(byte_val & 0x0F);
                int8_t w1 = fast_sign_extend_nibble((byte_val >> 4) & 0x0F);

                float s0 = row_scales[col0 / group_size];
                float s1 = row_scales[col1 / group_size];

                thread_sum += (static_cast<float>(w0) * s0) * activations[col0];
                thread_sum += (static_cast<float>(w1) * s1) * activations[col1];
            }
        }
    }

    // Warp reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        thread_sum += __shfl_down_sync(0xFFFFFFFF, thread_sum, offset);
    }

    if (lane == 0) {
        output[row] = thread_sum;
    }
}

void launch_gemv_w4a16_fused_vectorized(
    const uint8_t* d_packed_weights,
    const float* d_scales,
    size_t group_size,
    const float* d_activations,
    float* d_output,
    size_t M,
    size_t K,
    cudaStream_t stream
) {
    dim3 block(32);
    dim3 grid(static_cast<unsigned int>(M));
    gemv_w4a16_fused_vectorized_kernel<<<grid, block, 0, stream>>>(
        d_packed_weights, d_scales, group_size, d_activations, d_output, M, K
    );
}

} // namespace packing
} // namespace quant_lab
