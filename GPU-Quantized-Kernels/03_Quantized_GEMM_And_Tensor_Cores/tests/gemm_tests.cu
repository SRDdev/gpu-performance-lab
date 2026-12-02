#include "../src/gemm_reference.hpp"
#include "../kernels/gemm_kernels.cuh"
#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>
#include <random>

using namespace quant_lab::gemm;

void test_int8_gemm_all_kernels(size_t M, size_t N, size_t K, int32_t zp_a, int32_t zp_b) {
    std::cout << "[TEST] INT8 GEMM (M=" << M << ", N=" << N << ", K=" << K
              << ", zp_a=" << zp_a << ", zp_b=" << zp_b << ")..." << std::endl;

    std::vector<int8_t> h_A(M * K);
    std::vector<int8_t> h_B(K * N);
    std::vector<float> h_C_ref(M * N, 0.0f);

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(-64, 64);
    for (size_t i = 0; i < M * K; ++i) h_A[i] = static_cast<int8_t>(dist(rng));
    for (size_t i = 0; i < K * N; ++i) h_B[i] = static_cast<int8_t>(dist(rng));

    float scale_a = 0.015f;
    float scale_b = 0.020f;

    // CPU reference
    int8_gemm_cpu(h_A, h_B, h_C_ref, M, N, K, scale_a, zp_a, scale_b, zp_b);

    // Precompute zero-point sums
    std::vector<int32_t> h_row_sum_a, h_col_sum_b;
    precompute_zero_point_sums(h_A, h_B, h_row_sum_a, h_col_sum_b, M, N, K);

    // Allocate GPU buffers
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

    auto verify = [&](const char* name) {
        cudaDeviceSynchronize();
        std::vector<float> h_C_gpu(M * N);
        cudaMemcpy(h_C_gpu.data(), d_C, M * N * sizeof(float), cudaMemcpyDeviceToHost);

        float max_diff = 0.0f;
        for (size_t i = 0; i < M * N; ++i) {
            float diff = std::abs(h_C_gpu[i] - h_C_ref[i]);
            if (diff > max_diff) max_diff = diff;
        }
        std::cout << "  -> " << name << " max diff: " << max_diff << std::endl;
        assert(max_diff < 1e-3f);
    };

    launch_naive_int8_gemm(d_A, d_B, d_C, M, N, K, scale_a, zp_a, scale_b, zp_b);
    verify("01_naive_int8_gemm");

    launch_tiled_int8_gemm_dp4a(d_A, d_B, d_C, d_row_sum_a, d_col_sum_b, M, N, K, scale_a, zp_a, scale_b, zp_b);
    verify("02_tiled_int8_gemm_dp4a");

    launch_wmma_int8_gemm(d_A, d_B, d_C, d_row_sum_a, d_col_sum_b, M, N, K, scale_a, zp_a, scale_b, zp_b);
    verify("03_wmma_int8_gemm");

    launch_ptx_mma_int8_gemm(d_A, d_B, d_C, d_row_sum_a, d_col_sum_b, M, N, K, scale_a, zp_a, scale_b, zp_b);
    verify("04_ptx_mma_int8_gemm");

    launch_ptx_mma_block_tiled_int8_gemm(d_A, d_B, d_C, d_row_sum_a, d_col_sum_b, M, N, K, scale_a, zp_a, scale_b, zp_b);
    verify("05_ptx_mma_block_tiled_int8_gemm");

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_row_sum_a);
    cudaFree(d_col_sum_b);
    cudaFree(d_C);
}

int main() {
    std::cout << "====================================================\n";
    std::cout << " Running Blog 03: Quantized GEMM & Tensor Core Tests\n";
    std::cout << "====================================================\n";

    // Symmetric (zp = 0)
    test_int8_gemm_all_kernels(64, 64, 64, 0, 0);
    // Asymmetric (non-zero zero-points)
    test_int8_gemm_all_kernels(128, 128, 128, -12, 7);

    std::cout << "====================================================\n";
    std::cout << " ALL TESTS PASSED SUCCESSFULLY!\n";
    std::cout << "====================================================\n";
    return 0;
}
