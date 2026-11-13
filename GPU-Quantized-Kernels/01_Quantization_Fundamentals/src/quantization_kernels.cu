#include "quantization_kernels.cuh"

#include <cmath>

namespace {

__device__ __forceinline__ std::int8_t clamp_int8(std::int32_t value) {
    value = value < -128 ? -128 : value;
    value = value > 127 ? 127 : value;
    return static_cast<std::int8_t>(value);
}

__device__ __forceinline__ std::int8_t quantize_affine(float value, float scale,
                                                        std::int32_t zero_point) {
    // nearbyintf follows the current round-to-nearest-even CUDA rounding mode.
    // The CPU reference uses std::nearbyint with the same default mode.
    const float transformed = value / scale + static_cast<float>(zero_point);
    return clamp_int8(static_cast<std::int32_t>(nearbyintf(transformed)));
}

__device__ __forceinline__ std::size_t linear_index() {
    return static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
}

}  // namespace

__global__ void quantize_fp32_to_int8_kernel(
    const float* input, std::int8_t* output, std::size_t count,
    float scale, std::int32_t zero_point) {
    const std::size_t index = linear_index();
    if (index < count) output[index] = quantize_affine(input[index], scale, zero_point);
}

__global__ void quantize_fp32_to_int8_optimized_kernel(
    const float* input, std::int8_t* output, std::size_t count,
    float scale, std::int32_t zero_point) {
    // A grid-stride loop keeps accesses contiguous within each warp and lets
    // the same kernel cover workloads larger than one grid's first pass.
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t index = linear_index(); index < count; index += stride) {
        output[index] = quantize_affine(input[index], scale, zero_point);
    }
}

__global__ void dequantize_int8_to_fp32_kernel(
    const std::int8_t* input, float* output, std::size_t count,
    float scale, std::int32_t zero_point) {
    const std::size_t index = linear_index();
    if (index < count) {
        output[index] = scale * (static_cast<float>(input[index]) - zero_point);
    }
}

__global__ void symmetric_quantize_fp32_to_int8_kernel(
    const float* input, std::int8_t* output, std::size_t count, float scale) {
    const std::size_t index = linear_index();
    if (index < count) output[index] = quantize_affine(input[index], scale, 0);
}

__global__ void asymmetric_quantize_fp32_to_int8_kernel(
    const float* input, std::int8_t* output, std::size_t count,
    float scale, std::int32_t zero_point) {
    const std::size_t index = linear_index();
    if (index < count) output[index] = quantize_affine(input[index], scale, zero_point);
}
