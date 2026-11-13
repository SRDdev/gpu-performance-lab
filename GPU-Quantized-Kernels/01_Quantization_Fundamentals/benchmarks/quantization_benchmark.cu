#include "../src/quantization_kernels.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

#define CUDA_CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { std::cerr << "CUDA error: " << cudaGetErrorString(e) << '\n'; return 2; } } while (0)

template <typename Launch>
static float time_kernel(Launch launch, int warmup, int iterations) {
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaGetLastError()); CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start{}, stop{}; CUDA_CHECK(cudaEventCreate(&start)); CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start)); for (int i = 0; i < iterations; ++i) launch();
    CUDA_CHECK(cudaEventRecord(stop)); CUDA_CHECK(cudaEventSynchronize(stop)); float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop)); cudaEventDestroy(start); cudaEventDestroy(stop);
    return ms / iterations;
}

int main(int argc, char** argv) {
    size_t count = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : (1u << 20);
    int iterations = argc > 2 ? std::atoi(argv[2]) : 100;
    int device_count = 0; CUDA_CHECK(cudaGetDeviceCount(&device_count)); if (device_count == 0) return 2;
    std::vector<float> input(count); std::mt19937 rng(1234); std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    for (float& value : input) value = dist(rng);
    float* d_input = nullptr; std::int8_t* d_q = nullptr; float* d_deq = nullptr;
    CUDA_CHECK(cudaMalloc(&d_input, count * sizeof(float))); CUDA_CHECK(cudaMalloc(&d_q, count)); CUDA_CHECK(cudaMalloc(&d_deq, count * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_input, input.data(), count * sizeof(float), cudaMemcpyHostToDevice));
    const int blocks = static_cast<int>((count + kQuantizationThreads - 1) / kQuantizationThreads);
    auto quant = [&] { quantize_fp32_to_int8_kernel<<<blocks, kQuantizationThreads>>>(d_input, d_q, count, 0.05f, 7); };
    auto quant_opt = [&] { quantize_fp32_to_int8_optimized_kernel<<<blocks, kQuantizationThreads>>>(d_input, d_q, count, 0.05f, 7); };
    auto dequant = [&] { dequantize_int8_to_fp32_kernel<<<blocks, kQuantizationThreads>>>(d_q, d_deq, count, 0.05f, 7); };
    auto symmetric = [&] { symmetric_quantize_fp32_to_int8_kernel<<<blocks, kQuantizationThreads>>>(d_input, d_q, count, 0.05f); };
    auto asymmetric = [&] { asymmetric_quantize_fp32_to_int8_kernel<<<blocks, kQuantizationThreads>>>(d_input, d_q, count, 0.05f, 7); };
    const size_t quant_bytes = count * (sizeof(float) + sizeof(std::int8_t)); const size_t dequant_bytes = count * (sizeof(std::int8_t) + sizeof(float));
    std::cout << "elements=" << count << " warmup=10 iterations=" << iterations << " block=" << kQuantizationThreads << '\n';
    std::cout << std::fixed << std::setprecision(3);
    auto report = [&](const char* name, auto&& fn, size_t bytes) { float ms = time_kernel(fn, 10, iterations); double seconds = ms * 1e-3; std::cout << name << ": " << ms << " ms, " << (count / seconds / 1e9) << " Gelem/s, " << (bytes / seconds / 1e9) << " GB/s\n"; };
    report("fp32_to_int8", quant, quant_bytes); report("fp32_to_int8_optimized", quant_opt, quant_bytes); report("int8_to_fp32", dequant, dequant_bytes); report("symmetric", symmetric, quant_bytes); report("asymmetric", asymmetric, quant_bytes);
    cudaFree(d_input); cudaFree(d_q); cudaFree(d_deq); return 0;
}
