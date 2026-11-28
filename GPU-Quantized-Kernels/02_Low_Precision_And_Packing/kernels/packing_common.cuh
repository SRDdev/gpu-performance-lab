#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace quant_lab {
namespace packing {

// __host__ __device__ qualifies these functions so they can be called by both
// host CPU code (packing_reference.hpp, tests) and device GPU code (kernels)
// without duplicate definition errors.

__host__ __device__ __forceinline__ int8_t sign_extend_int4(uint8_t nibble) {
    int8_t val = static_cast<int8_t>(nibble << 4);
    return static_cast<int8_t>(val >> 4);
}

__host__ __device__ __forceinline__ int8_t sign_extend_int2(uint8_t bits) {
    int8_t val = static_cast<int8_t>(bits << 6);
    return static_cast<int8_t>(val >> 6);
}

__host__ __device__ __forceinline__ uint8_t clamp_and_mask_int4(int8_t val) {
    val = (val < -8) ? -8 : ((val > 7) ? 7 : val);
    return static_cast<uint8_t>(val) & 0x0F;
}

__host__ __device__ __forceinline__ uint8_t clamp_and_mask_int2(int8_t val) {
    val = (val < -2) ? -2 : ((val > 1) ? 1 : val);
    return static_cast<uint8_t>(val) & 0x03;
}

} // namespace packing
} // namespace quant_lab
