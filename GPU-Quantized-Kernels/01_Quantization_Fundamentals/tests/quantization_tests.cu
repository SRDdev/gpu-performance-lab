#include "../src/quantization_kernels.cuh"
#include "../src/quantization_reference.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <random>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { std::cerr << "CUDA error: " << cudaGetErrorString(e) << '\n'; return 2; } } while (0)
#define CUDA_CHECK_BOOL(call) do { cudaError_t e = (call); if (e != cudaSuccess) { std::cerr << "CUDA error: " << cudaGetErrorString(e) << '\n'; return false; } } while (0)

template <typename T>
static bool copy_to_device(const std::vector<T>& host, T** device) {
    cudaError_t error = cudaMalloc(device, host.size() * sizeof(T));
    if (error != cudaSuccess) { std::cerr << "CUDA error: " << cudaGetErrorString(error) << '\n'; return false; }
    error = cudaMemcpy(*device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice);
    if (error != cudaSuccess) { std::cerr << "CUDA error: " << cudaGetErrorString(error) << '\n'; return false; }
    return true;
}

enum class QuantizeKernel { Simple, Optimized, Symmetric, Asymmetric };

static bool run_case(const std::vector<float>& input, float scale, int zero_point, QuantizeKernel kind) {
    using namespace quantization_reference;
    std::vector<std::int8_t> expected, actual(input.size());
    quantize(input, expected, scale, kind == QuantizeKernel::Symmetric ? 0 : zero_point);
    float* d_input = nullptr; std::int8_t* d_output = nullptr;
    if (!copy_to_device(input, &d_input)) return false;
    CUDA_CHECK_BOOL(cudaMalloc(&d_output, actual.size()));
    const int blocks = static_cast<int>((input.size() + kQuantizationThreads - 1) / kQuantizationThreads);
    if (kind == QuantizeKernel::Simple) quantize_fp32_to_int8_kernel<<<blocks, kQuantizationThreads>>>(d_input, d_output, input.size(), scale, zero_point);
    else if (kind == QuantizeKernel::Optimized) quantize_fp32_to_int8_optimized_kernel<<<blocks, kQuantizationThreads>>>(d_input, d_output, input.size(), scale, zero_point);
    else if (kind == QuantizeKernel::Symmetric) symmetric_quantize_fp32_to_int8_kernel<<<blocks, kQuantizationThreads>>>(d_input, d_output, input.size(), scale);
    else asymmetric_quantize_fp32_to_int8_kernel<<<blocks, kQuantizationThreads>>>(d_input, d_output, input.size(), scale, zero_point);
    CUDA_CHECK_BOOL(cudaGetLastError()); CUDA_CHECK_BOOL(cudaDeviceSynchronize());
    CUDA_CHECK_BOOL(cudaMemcpy(actual.data(), d_output, actual.size(), cudaMemcpyDeviceToHost));
    const size_t mismatches = mismatch_count(actual, expected);
    cudaFree(d_input); cudaFree(d_output);
    if (mismatches != 0) { std::cerr << "quantization mismatches: " << mismatches << '\n'; return false; }
    return true;
}

int main() {
    int device_count = 0; CUDA_CHECK(cudaGetDeviceCount(&device_count));
    if (device_count == 0) { std::cerr << "No CUDA device available\n"; return 2; }
    const std::vector<float> boundary_values = { -1000.0f, -12.8f, -1.25f, -0.05f, 0.0f, 0.05f, 1.25f, 12.8f, 1000.0f };
    const auto symmetric = quantization_reference::symmetric_parameters(boundary_values);
    const auto asymmetric = quantization_reference::asymmetric_parameters({0.0f, 1.0f, 2.0f, 3.0f});
    if (symmetric.zero_point != 0 || !(symmetric.scale > 0.0f) || !(asymmetric.scale > 0.0f) ||
        asymmetric.zero_point < -128 || asymmetric.zero_point > 127) {
        std::cerr << "parameter derivation failed\n";
        return 1;
    }
    bool invalid_scale_rejected = false;
    try { quantization_reference::quantize_one(1.0f, 0.0f, 0); }
    catch (const std::invalid_argument&) { invalid_scale_rejected = true; }
    if (!invalid_scale_rejected) { std::cerr << "invalid scale was not rejected\n"; return 1; }
    if (!run_case(boundary_values, 0.05f, 7, QuantizeKernel::Simple) ||
        !run_case(boundary_values, 0.05f, 7, QuantizeKernel::Optimized) ||
        !run_case(boundary_values, 0.05f, 0, QuantizeKernel::Symmetric) ||
        !run_case(boundary_values, 0.05f, 7, QuantizeKernel::Asymmetric)) return 1;
    std::vector<float> values = boundary_values;
    std::mt19937 rng(1234); std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    values.resize(100003); for (float& value : values) value = dist(rng);
    if (!run_case(values, 0.05f, 7, QuantizeKernel::Simple) ||
        !run_case(values, 0.05f, 7, QuantizeKernel::Optimized) ||
        !run_case(values, 0.05f, 0, QuantizeKernel::Symmetric) ||
        !run_case(values, 0.05f, 7, QuantizeKernel::Asymmetric)) return 1;

    std::vector<std::int8_t> q, q_gpu(values.size()); std::vector<float> deq, deq_gpu(values.size());
    quantization_reference::quantize(values, q, 0.05f, 7);
    quantization_reference::dequantize(q, deq, 0.05f, 7);
    std::int8_t* d_q = nullptr; float* d_deq = nullptr;
    if (!copy_to_device(q, &d_q)) return 2; CUDA_CHECK(cudaMalloc(&d_deq, deq_gpu.size() * sizeof(float)));
    const int blocks = static_cast<int>((values.size() + kQuantizationThreads - 1) / kQuantizationThreads);
    dequantize_int8_to_fp32_kernel<<<blocks, kQuantizationThreads>>>(d_q, d_deq, values.size(), 0.05f, 7);
    CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaMemcpy(deq_gpu.data(), d_deq, deq_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    const auto metrics = quantization_reference::error_metrics(values, deq_gpu);
    const auto expected_metrics = quantization_reference::error_metrics(values, deq);
    cudaFree(d_q); cudaFree(d_deq);
    const bool metrics_match = std::abs(metrics.max_absolute_error - expected_metrics.max_absolute_error) < 1e-6 &&
                               std::abs(metrics.mean_squared_error - expected_metrics.mean_squared_error) < 1e-12;
    std::cout << "PASS: symmetric/asymmetric quantization and dequantization\n"
              << "max_abs_error=" << metrics.max_absolute_error << " max_rel_error=" << metrics.max_relative_error
              << " mse=" << metrics.mean_squared_error << " mismatches=0\n";
    return metrics_match ? 0 : 1;
}
