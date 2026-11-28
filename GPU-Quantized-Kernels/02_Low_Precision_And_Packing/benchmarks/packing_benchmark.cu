#include "../kernels/packing_kernels.cuh"
#include "../src/packing_reference.hpp"
#include <iostream>
#include <vector>
#include <iomanip>
#include <random>
#include <string>

using namespace quant_lab::packing;

struct BenchmarkResult {
    std::string name;
    float time_ms;
    float gb_per_sec;
    float speedup;
};

void run_gemv_memory_bottleneck_suite(size_t M, size_t K, int iterations = 100) {
    size_t group_size = 128;
    size_t num_groups_per_row = K / group_size;

    std::cout << "\n=========================================================================================\n";
    std::cout << " BENCHMARK: Memory Bottleneck Experiment (Matrix M=" << M << ", K=" << K << ", Warmup=10, Iter=" << iterations << ")\n";
    std::cout << "=========================================================================================\n";

    // Allocate Host Data
    std::vector<float> h_weights_fp32(M * K, 0.5f);
    std::vector<uint8_t> h_packed_weights((M * K + 1) / 2, 0x55);
    std::vector<float> h_scales(M * num_groups_per_row, 0.02f);
    std::vector<float> h_activations(K, 1.0f);

    // Allocate Device Buffers
    float* d_weights_fp32 = nullptr;
    uint8_t* d_packed_weights = nullptr;
    float* d_scales = nullptr;
    float* d_activations = nullptr;
    float* d_temp_weights = nullptr;
    float* d_output = nullptr;

    cudaMalloc(&d_weights_fp32, M * K * sizeof(float));
    cudaMalloc(&d_packed_weights, h_packed_weights.size());
    cudaMalloc(&d_scales, h_scales.size() * sizeof(float));
    cudaMalloc(&d_activations, K * sizeof(float));
    cudaMalloc(&d_temp_weights, M * K * sizeof(float));
    cudaMalloc(&d_output, M * sizeof(float));

    cudaMemcpy(d_weights_fp32, h_weights_fp32.data(), M * K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_packed_weights, h_packed_weights.data(), h_packed_weights.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_activations, h_activations.data(), K * sizeof(float), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    auto time_kernel = [&](auto launch_fn, const char* label, double bytes_transferred) -> BenchmarkResult {
        // Warmup
        for (int i = 0; i < 10; ++i) launch_fn();
        cudaDeviceSynchronize();

        cudaEventRecord(start);
        for (int i = 0; i < iterations; ++i) launch_fn();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        ms /= iterations;

        float gb_per_sec = static_cast<float>((bytes_transferred / (ms * 1e-3)) / 1e9);
        return { label, ms, gb_per_sec, 0.0f };
    };

    // 1. Baseline FP32 GEMV: Reads M*K*4 bytes of weights + K*4 bytes of activations
    double fp32_bytes = (double)M * K * sizeof(float) + (double)K * sizeof(float) + (double)M * sizeof(float);
    BenchmarkResult res_baseline = time_kernel([&]() {
        launch_gemv_fp32_baseline(d_weights_fp32, d_activations, d_output, M, K);
    }, "1. Baseline FP32 GEMV (Memory Bound)", fp32_bytes);
    res_baseline.speedup = 1.0f;

    // 2. Memory Trap 1: Two-Pass Unfused INT4 Dequantization -> FP32 in DRAM -> FP32 GEMV
    // Total traffic: Reads INT4 weights (0.5 B/elem) + Writes FP32 (4 B/elem) + Reads FP32 (4 B/elem) = ~8.5 Bytes/elem!
    double unfused_bytes = (double)M * K * 0.5 + 2.0 * (double)M * K * 4.0;
    BenchmarkResult res_unfused = time_kernel([&]() {
        launch_gemv_w4a16_unfused(d_packed_weights, d_scales, group_size, d_activations, d_temp_weights, d_output, M, K);
    }, "2. Trap 1: Two-Pass Unfused Dequant", unfused_bytes);
    res_unfused.speedup = res_baseline.time_ms / res_unfused.time_ms;

    // 3. Memory Trap 2: Scalar / Byte-by-Byte Unpack
    // Traffic is compressed (0.5 Bytes/elem), but ALU instruction stalls limit throughput
    double int4_ideal_bytes = (double)M * K * 0.5 + (double)K * sizeof(float) + (double)M * sizeof(float);
    BenchmarkResult res_scalar = time_kernel([&]() {
        launch_gemv_w4a16_scalar(d_packed_weights, d_scales, group_size, d_activations, d_output, M, K);
    }, "3. Trap 2: Scalar Byte-by-Byte", int4_ideal_bytes);
    res_scalar.speedup = res_baseline.time_ms / res_scalar.time_ms;

    // 4. The Solution: Fused Vectorized 128-bit (uint4) in-register streaming
    BenchmarkResult res_fused = time_kernel([&]() {
        launch_gemv_w4a16_fused_vectorized(d_packed_weights, d_scales, group_size, d_activations, d_output, M, K);
    }, "4. Solution: Fused Vectorized uint4", int4_ideal_bytes);
    res_fused.speedup = res_baseline.time_ms / res_fused.time_ms;

    // Print Clean Markdown Table
    std::cout << std::left << std::setw(38) << "Kernel Implementation"
              << std::setw(15) << "Latency (ms)"
              << std::setw(20) << "Effective GB/s"
              << std::setw(12) << "Speedup" << "\n";
    std::cout << "-----------------------------------------------------------------------------------------\n";

    std::vector<BenchmarkResult> results = { res_baseline, res_unfused, res_scalar, res_fused };
    for (const auto& r : results) {
        std::cout << std::left << std::setw(38) << r.name
                  << std::setw(15) << std::fixed << std::setprecision(4) << r.time_ms
                  << std::setw(20) << std::fixed << std::setprecision(2) << r.gb_per_sec
                  << std::setw(10) << std::fixed << std::setprecision(2) << r.speedup << "x\n";
    }
    std::cout << "=========================================================================================\n\n";

    // Clean up
    cudaFree(d_weights_fp32);
    cudaFree(d_packed_weights);
    cudaFree(d_scales);
    cudaFree(d_activations);
    cudaFree(d_temp_weights);
    cudaFree(d_output);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

void run_pack_unpack_benchmarks(size_t num_elements = 16777216, int iterations = 100) {
    std::cout << "=========================================================================================\n";
    std::cout << " BENCHMARK: Standalone INT4 Pack & Unpack Bandwidth (N=" << num_elements << " elements)\n";
    std::cout << "=========================================================================================\n";

    size_t packed_bytes = (num_elements + 1) / 2;
    int8_t* d_in = nullptr;
    uint8_t* d_packed = nullptr;
    int8_t* d_out_scalar = nullptr;
    int8_t* d_out_vec = nullptr;

    cudaMalloc(&d_in, num_elements * sizeof(int8_t));
    cudaMalloc(&d_packed, packed_bytes);
    cudaMalloc(&d_out_scalar, num_elements * sizeof(int8_t));
    cudaMalloc(&d_out_vec, num_elements * sizeof(int8_t));

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    auto time_op = [&](auto fn, const char* name, double bytes) {
        for (int i = 0; i < 10; ++i) fn();
        cudaDeviceSynchronize();

        cudaEventRecord(start);
        for (int i = 0; i < iterations; ++i) fn();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        ms /= iterations;
        float gb_per_sec = static_cast<float>((bytes / (ms * 1e-3)) / 1e9);

        std::cout << std::left << std::setw(35) << name
                  << " Time: " << std::fixed << std::setprecision(4) << ms << " ms | "
                  << " Bandwidth: " << std::fixed << std::setprecision(2) << gb_per_sec << " GB/s\n";
    };

    double pack_traffic = (double)num_elements + (double)packed_bytes; // Read 1B + Write 0.5B
    time_op([&]() { launch_pack_int8_to_int4(d_in, d_packed, num_elements); }, "INT4 Pack (INT8 -> INT4)", pack_traffic);

    double unpack_traffic = (double)packed_bytes + (double)num_elements; // Read 0.5B + Write 1B
    time_op([&]() { launch_unpack_int4_to_int8(d_packed, d_out_scalar, num_elements); }, "INT4 Unpack (Scalar)", unpack_traffic);
    time_op([&]() { launch_unpack_int4_vectorized(d_packed, d_out_vec, num_elements); }, "INT4 Unpack (Vectorized uint32)", unpack_traffic);

    std::cout << "=========================================================================================\n\n";

    cudaFree(d_in);
    cudaFree(d_packed);
    cudaFree(d_out_scalar);
    cudaFree(d_out_vec);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int main(int argc, char** argv) {
    size_t M = 4096;
    size_t K = 4096;
    if (argc >= 3) {
        M = std::stoull(argv[1]);
        K = std::stoull(argv[2]);
    }

    run_pack_unpack_benchmarks();
    run_gemv_memory_bottleneck_suite(M, K);

    return 0;
}
