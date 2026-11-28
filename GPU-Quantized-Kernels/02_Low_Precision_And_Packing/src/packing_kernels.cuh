#pragma once

#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace packing {

// ============================================================================
// CUDA Kernels: INT4 & INT2 Packing / Unpacking
// ============================================================================

/**
 * @brief Pack signed INT8 values into packed INT4 bytes (2 values per byte).
 */
void launch_pack_int8_to_int4(
    const int8_t* d_input,
    uint8_t* d_output,
    size_t num_elements,
    cudaStream_t stream = nullptr
);

/**
 * @brief Unpack packed INT4 bytes into signed INT8 values.
 */
void launch_unpack_int4_to_int8(
    const uint8_t* d_input,
    int8_t* d_output,
    size_t num_elements,
    cudaStream_t stream = nullptr
);

/**
 * @brief Vectorized unpack using 32-bit (uint32_t) loads, unpacking 8 INT4
 * values simultaneously with bitwise arithmetic.
 */
void launch_unpack_int4_vectorized(
    const uint8_t* d_input,
    int8_t* d_output,
    size_t num_elements,
    cudaStream_t stream = nullptr
);

/**
 * @brief Pack signed INT8 values into packed INT2 bytes (4 values per byte).
 */
void launch_pack_int8_to_int2(
    const int8_t* d_input,
    uint8_t* d_output,
    size_t num_elements,
    cudaStream_t stream = nullptr
);

/**
 * @brief Unpack packed INT2 bytes into signed INT8 values.
 */
void launch_unpack_int2_to_int8(
    const uint8_t* d_input,
    int8_t* d_output,
    size_t num_elements,
    cudaStream_t stream = nullptr
);

// ============================================================================
// CUDA Kernels: INT8 SIMD Dot Product with Widened Accumulation
// ============================================================================

/**
 * @brief Computes dot product of two INT8 vectors using __dp4a intrinsic
 * (or widening arithmetic) with INT32 accumulation and final scale adjustment.
 */
void launch_int8_dot_product(
    const int8_t* d_a,
    const int8_t* d_b,
    float scale_a,
    float scale_b,
    float* d_result,
    size_t num_elements,
    cudaStream_t stream = nullptr
);

// ============================================================================
// Memory Bottleneck Experiment Kernels (W4A16 Weight-Only GEMV)
// ============================================================================

/**
 * @brief Baseline: Standard FP32 GEMV streaming weights from DRAM (Memory bound baseline).
 */
void launch_gemv_fp32_baseline(
    const float* d_weights,
    const float* d_activations,
    float* d_output,
    size_t M,
    size_t K,
    cudaStream_t stream = nullptr
);

/**
 * @brief Memory Trap 1: Two-pass Unfused Dequantization.
 * Pass 1 dequantizes INT4 weights from DRAM into an FP32 buffer in DRAM.
 * Pass 2 computes standard GEMV on the FP32 buffer.
 */
void launch_gemv_w4a16_unfused(
    const uint8_t* d_packed_weights,
    const float* d_scales,
    size_t group_size,
    const float* d_activations,
    float* d_temp_weights, // Temporary DRAM buffer
    float* d_output,
    size_t M,
    size_t K,
    cudaStream_t stream = nullptr
);

/**
 * @brief Memory Trap 2: Scalar / Non-vectorized Dequantization.
 * Each thread reads byte-by-byte and unpacks individual nibbles sequentially.
 */
void launch_gemv_w4a16_scalar(
    const uint8_t* d_packed_weights,
    const float* d_scales,
    size_t group_size,
    const float* d_activations,
    float* d_output,
    size_t M,
    size_t K,
    cudaStream_t stream = nullptr
);

/**
 * @brief The Solution: Fused Vectorized In-Register Dequantization (128-bit uint4 loads).
 * Threads issue 128-bit loads (32 INT4 weights per transaction), unpack in registers,
 * and immediately compute dot products with activations without intermediate DRAM traffic.
 */
void launch_gemv_w4a16_fused_vectorized(
    const uint8_t* d_packed_weights,
    const float* d_scales,
    size_t group_size,
    const float* d_activations,
    float* d_output,
    size_t M,
    size_t K,
    cudaStream_t stream = nullptr
);

} // namespace packing
} // namespace quant_lab
