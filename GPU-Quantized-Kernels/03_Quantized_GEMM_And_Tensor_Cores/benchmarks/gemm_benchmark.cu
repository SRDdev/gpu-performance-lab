#include "../src/gemm_reference.hpp"
#include "../kernels/gemm_kernels.cuh"
#include <iostream>
#include <vector>
#include <iomanip>
#include <string>

using namespace quant_lab::gemm;

struct GemmBenchResult {
    std::string name;
    float time_ms;
    double tops;
    float speedup;
};

void run_gemm_benchmark(size_t M, size_t N, size_t K, int iterations = 50) {
    std::cout << "\n================================================================================\n";
    std::cout << " BENCHMARK: INT8 Quantized GEMM (M=" << M << ", N=" << N << ", K=" << K
              << ", Warmup=5, Iter=" << iterations << ")\n";
    std::cout << "================================================================================\n";

    std::vector<int8_t> h_A(M * K, 3);
    std::vector<int8_t> h_B(K * N, -2);
    std::vector<int32_t> h_row_sum_a(M, static_cast<int32_t>(K) * 3);
    std::vector<int32_t> h_col_sum_b(N, static_cast<int32_t>(K) * -2);

    int8_t *d_A = nullptr, *d_B = nullptr;
    int32_t *d_row_sum_a = nullptr, *d_col_sum_b = nullptr;
    float *d_C = nullptr;

    cudaMalloc(&d_A, M * K * sizeof(int8_t));
    cudaMalloc(&d_B, K * N * sizeof(int8_t));
    cudaMalloc(&d_row_sum_a, M * sizeof(int32_t));
    cudaMalloc(&d_col_sum_b, N * sizeof(int32_t));
    cudaMalloc(&d_C, M * N * sizeof(float));

    cudaMemcpy(d_A, h_A.data(), M * K * sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), K * N * sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_row_sum_a, h_row_sum_a.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_col_sum_b, h_col_sum_b.data(), N * sizeof(int32_t), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    double total_ops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);

    auto time_kernel = [&](auto launch_fn, const char* label) -> GemmBenchResult {
        for (int i = 0; i < 5; ++i) launch_fn();
        cudaDeviceSynchronize();

        cudaEventRecord(start);
        for (int i = 0; i < iterations; ++i) launch_fn();
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        ms /= iterations;

        double tops = (total_ops / (ms * 1e-3)) / 1e12;
        return { label, ms, tops, 0.0f };
    };

    float scale_a = 0.015f, scale_b = 0.020f;
    int32_t zp_a = -5, zp_b = 3;

    GemmBenchResult r1 = time_kernel([&]() {
        launch_naive_int8_gemm(d_A, d_B, d_C, M, N, K, scale_a, zp_a, scale_b, zp_b);
    }, "1. Naive CUDA Core INT8");
    r1.speedup = 1.0f;

    GemmBenchResult r2 = time_kernel([&]() {
        launch_tiled_int8_gemm_dp4a(d_A, d_B, d_C, d_row_sum_a, d_col_sum_b, M, N, K, scale_a, zp_a, scale_b, zp_b);
    }, "2. Tiled CUDA Core (__dp4a)");
    r2.speedup = r1.time_ms / r2.time_ms;

    GemmBenchResult r3 = time_kernel([&]() {
        launch_wmma_int8_gemm(d_A, d_B, d_C, d_row_sum_a, d_col_sum_b, M, N, K, scale_a, zp_a, scale_b, zp_b);
    }, "3. Tensor Core (WMMA 16x16x16)");
    r3.speedup = r1.time_ms / r3.time_ms;

    GemmBenchResult r4 = time_kernel([&]() {
        launch_ptx_mma_int8_gemm(d_A, d_B, d_C, d_row_sum_a, d_col_sum_b, M, N, K, scale_a, zp_a, scale_b, zp_b);
    }, "4. Tensor Core (PTX 1-warp)");
    r4.speedup = r1.time_ms / r4.time_ms;

    GemmBenchResult r5 = time_kernel([&]() {
        launch_ptx_mma_block_tiled_int8_gemm(d_A, d_B, d_C, d_row_sum_a, d_col_sum_b, M, N, K, scale_a, zp_a, scale_b, zp_b);
    }, "5. Tensor Core (PTX Block+Warp)");
    r5.speedup = r1.time_ms / r5.time_ms;

    std::cout << std::left << std::setw(34) << "Kernel Implementation"
              << std::setw(15) << "Latency (ms)"
              << std::setw(16) << "Throughput"
              << std::setw(12) << "Speedup" << "\n";
    std::cout << "--------------------------------------------------------------------------------\n";

    for (const auto& r : { r1, r2, r3, r4, r5 }) {
        std::cout << std::left << std::setw(34) << r.name
                  << std::setw(15) << std::fixed << std::setprecision(4) << r.time_ms
                  << std::setw(7) << std::fixed << std::setprecision(2) << r.tops << std::setw(9) << " TOPS"
                  << std::setw(8) << std::fixed << std::setprecision(2) << r.speedup << "x\n";
    }
    std::cout << "================================================================================\n\n";

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_row_sum_a);
    cudaFree(d_col_sum_b);
    cudaFree(d_C);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int main(int argc, char** argv) {
    size_t M = 1024, N = 1024, K = 1024;
    if (argc >= 4) {
        M = std::stoull(argv[1]);
        N = std::stoull(argv[2]);
        K = std::stoull(argv[3]);
    }
    run_gemm_benchmark(M, N, K);
    return 0;
}
