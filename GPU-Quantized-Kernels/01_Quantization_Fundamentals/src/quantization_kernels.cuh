#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int kQuantizationThreads = 256;

__global__ void quantize_fp32_to_int8_kernel(
    const float* input, std::int8_t* output, std::size_t count,
    float scale, std::int32_t zero_point);

__global__ void quantize_fp32_to_int8_optimized_kernel(
    const float* input, std::int8_t* output, std::size_t count,
    float scale, std::int32_t zero_point);

__global__ void dequantize_int8_to_fp32_kernel(
    const std::int8_t* input, float* output, std::size_t count,
    float scale, std::int32_t zero_point);

__global__ void symmetric_quantize_fp32_to_int8_kernel(
    const float* input, std::int8_t* output, std::size_t count,
    float scale);

__global__ void asymmetric_quantize_fp32_to_int8_kernel(
    const float* input, std::int8_t* output, std::size_t count,
    float scale, std::int32_t zero_point);
