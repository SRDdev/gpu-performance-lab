#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <iostream>

namespace quant_lab {
namespace packing {

#include "../kernels/packing_common.cuh"

// ============================================================================
// CPU Reference: INT4 Packing & Unpacking
// ============================================================================

/**
 * @brief Pack signed INT8 elements into packed INT4 bytes (2 elements per byte).
 * 
 * Layout:
 * Element 2*i + 0 -> low nibble  (bits 0..3)
 * Element 2*i + 1 -> high nibble (bits 4..7)
 * 
 * @param input Host vector of signed int8 elements.
 * @return std::vector<uint8_t> Packed bytes. Size = ceil(input.size() / 2.0).
 */
inline std::vector<uint8_t> pack_int8_to_int4_cpu(const std::vector<int8_t>& input) {
    size_t n = input.size();
    size_t packed_size = (n + 1) / 2;
    std::vector<uint8_t> packed(packed_size, 0);

    for (size_t i = 0; i < packed_size; ++i) {
        uint8_t low = clamp_and_mask_int4(input[2 * i]);
        uint8_t high = 0;
        if (2 * i + 1 < n) {
            high = clamp_and_mask_int4(input[2 * i + 1]);
        }
        packed[i] = low | (high << 4);
    }
    return packed;
}

/**
 * @brief Unpack packed INT4 bytes into signed INT8 elements.
 * 
 * @param packed Packed bytes.
 * @param num_elements Original number of elements to reconstruct.
 * @return std::vector<int8_t> Unpacked signed int8 elements.
 */
inline std::vector<int8_t> unpack_int4_to_int8_cpu(const std::vector<uint8_t>& packed, size_t num_elements) {
    std::vector<int8_t> unpacked(num_elements);
    for (size_t i = 0; i < num_elements; ++i) {
        size_t byte_idx = i / 2;
        uint8_t byte_val = packed[byte_idx];
        uint8_t nibble = (i % 2 == 0) ? (byte_val & 0x0F) : ((byte_val >> 4) & 0x0F);
        unpacked[i] = sign_extend_int4(nibble);
    }
    return unpacked;
}

// ============================================================================
// CPU Reference: INT2 Packing & Unpacking
// ============================================================================

/**
 * @brief Pack signed INT8 elements into packed INT2 bytes (4 elements per byte).
 * 
 * Layout:
 * Element 4*i + 0 -> bits 0..1
 * Element 4*i + 1 -> bits 2..3
 * Element 4*i + 2 -> bits 4..5
 * Element 4*i + 3 -> bits 6..7
 */
inline std::vector<uint8_t> pack_int8_to_int2_cpu(const std::vector<int8_t>& input) {
    size_t n = input.size();
    size_t packed_size = (n + 3) / 4;
    std::vector<uint8_t> packed(packed_size, 0);

    for (size_t i = 0; i < packed_size; ++i) {
        uint8_t b0 = clamp_and_mask_int2(input[4 * i]);
        uint8_t b1 = (4 * i + 1 < n) ? clamp_and_mask_int2(input[4 * i + 1]) : 0;
        uint8_t b2 = (4 * i + 2 < n) ? clamp_and_mask_int2(input[4 * i + 2]) : 0;
        uint8_t b3 = (4 * i + 3 < n) ? clamp_and_mask_int2(input[4 * i + 3]) : 0;
        packed[i] = b0 | (b1 << 2) | (b2 << 4) | (b3 << 6);
    }
    return packed;
}

/**
 * @brief Unpack packed INT2 bytes into signed INT8 elements.
 */
inline std::vector<int8_t> unpack_int2_to_int8_cpu(const std::vector<uint8_t>& packed, size_t num_elements) {
    std::vector<int8_t> unpacked(num_elements);
    for (size_t i = 0; i < num_elements; ++i) {
        size_t byte_idx = i / 4;
        size_t shift = (i % 4) * 2;
        uint8_t bits = (packed[byte_idx] >> shift) & 0x03;
        unpacked[i] = sign_extend_int2(bits);
    }
    return unpacked;
}

// ============================================================================
// CPU Reference: INT8 Dot Product with INT32 Accumulation & Scaling
// ============================================================================

/**
 * @brief Exact CPU reference for INT8 dot product with INT32 accumulation.
 * Computes:
 *   acc = sum(a[i] * b[i]) in int32
 *   result = acc * (scale_a * scale_b)
 */
inline float int8_dot_product_cpu(
    const std::vector<int8_t>& a,
    const std::vector<int8_t>& b,
    float scale_a,
    float scale_b
) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Vector dimension mismatch");
    }
    int32_t acc = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return static_cast<float>(acc) * (scale_a * scale_b);
}

// ============================================================================
// CPU Reference: Fused Weight-Only Dequantization (W4A16 GEMV Simulation)
// ============================================================================

/**
 * @brief CPU reference for Weight-Only (W4A16) GEMV row operation.
 * Simulates multiplying an FP32/FP16 activation vector with a group-quantized
 * INT4 packed weight row.
 * 
 * @param packed_weights Packed INT4 weights for one matrix row.
 * @param scales Vector of scales, one per group (e.g. 1 scale per 32 or 128 elements).
 * @param group_size Number of elements per group.
 * @param activations FP32 activation vector.
 * @param num_elements Total row elements K.
 * @return float Accumulated dot product result.
 */
inline float weight_only_w4a16_gemv_row_cpu(
    const std::vector<uint8_t>& packed_weights,
    const std::vector<float>& scales,
    size_t group_size,
    const std::vector<float>& activations,
    size_t num_elements
) {
    if (activations.size() != num_elements) {
        throw std::invalid_argument("Activation dimension mismatch");
    }

    float total_sum = 0.0f;
    for (size_t i = 0; i < num_elements; ++i) {
        size_t byte_idx = i / 2;
        uint8_t byte_val = packed_weights[byte_idx];
        uint8_t nibble = (i % 2 == 0) ? (byte_val & 0x0F) : ((byte_val >> 4) & 0x0F);
        int8_t signed_int4 = sign_extend_int4(nibble);

        size_t group_idx = i / group_size;
        float scale = scales[group_idx];
        float dequantized_weight = static_cast<float>(signed_int4) * scale;

        total_sum += dequantized_weight * activations[i];
    }
    return total_sum;
}

} // namespace packing
} // namespace quant_lab
