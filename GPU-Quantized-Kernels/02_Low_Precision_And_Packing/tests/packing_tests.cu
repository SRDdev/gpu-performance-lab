#include "../src/packing_reference.hpp"
#include "../kernels/packing_kernels.cuh"
#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>
#include <random>

using namespace quant_lab::packing;

void test_sign_extension() {
    std::cout << "[TEST] Running sign extension tests..." << std::endl;

    // INT4 sign extension: 4-bit range is [-8, 7]
    // 0b0000 = 0
    assert(sign_extend_int4(0x0) == 0);
    // 0b0111 = 7
    assert(sign_extend_int4(0x7) == 7);
    // 0b1111 = -1
    assert(sign_extend_int4(0xF) == -1);
    // 0b1000 = -8
    assert(sign_extend_int4(0x8) == -8);
    // 0b1110 = -2
    assert(sign_extend_int4(0xE) == -2);

    // INT2 sign extension: 2-bit range is [-2, 1]
    // 0b00 = 0
    assert(sign_extend_int2(0x0) == 0);
    // 0b01 = 1
    assert(sign_extend_int2(0x1) == 1);
    // 0b11 = -1
    assert(sign_extend_int2(0x3) == -1);
    // 0b10 = -2
    assert(sign_extend_int2(0x2) == -2);

    std::cout << "  -> PASSED: Sign extension exact matches.\n";
}

void test_int4_pack_unpack_gpu(size_t num_elements) {
    std::cout << "[TEST] Running GPU INT4 pack/unpack test (N = " << num_elements << ")..." << std::endl;

    std::vector<int8_t> h_input(num_elements);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(-8, 7);

    for (size_t i = 0; i < num_elements; ++i) {
        h_input[i] = static_cast<int8_t>(dist(rng));
    }

    // CPU Reference Pack
    std::vector<uint8_t> h_ref_packed = pack_int8_to_int4_cpu(h_input);
    std::vector<int8_t> h_ref_unpacked = unpack_int4_to_int8_cpu(h_ref_packed, num_elements);

    // GPU Buffers
    size_t packed_bytes = (num_elements + 1) / 2;
    int8_t* d_input = nullptr;
    uint8_t* d_packed = nullptr;
    int8_t* d_unpacked_scalar = nullptr;
    int8_t* d_unpacked_vec = nullptr;

    cudaMalloc(&d_input, num_elements * sizeof(int8_t));
    cudaMalloc(&d_packed, packed_bytes * sizeof(uint8_t));
    cudaMalloc(&d_unpacked_scalar, num_elements * sizeof(int8_t));
    cudaMalloc(&d_unpacked_vec, num_elements * sizeof(int8_t));

    cudaMemcpy(d_input, h_input.data(), num_elements * sizeof(int8_t), cudaMemcpyHostToDevice);

    // Launch Pack
    launch_pack_int8_to_int4(d_input, d_packed, num_elements);
    cudaDeviceSynchronize();

    // Check packed results against CPU
    std::vector<uint8_t> h_gpu_packed(packed_bytes);
    cudaMemcpy(h_gpu_packed.data(), d_packed, packed_bytes * sizeof(uint8_t), cudaMemcpyDeviceToHost);

    size_t pack_mismatches = 0;
    for (size_t i = 0; i < packed_bytes; ++i) {
        if (h_gpu_packed[i] != h_ref_packed[i]) {
            pack_mismatches++;
        }
    }
    assert(pack_mismatches == 0);

    // Launch Unpack (Scalar)
    launch_unpack_int4_to_int8(d_packed, d_unpacked_scalar, num_elements);
    // Launch Unpack (Vectorized)
    launch_unpack_int4_vectorized(d_packed, d_unpacked_vec, num_elements);
    cudaDeviceSynchronize();

    std::vector<int8_t> h_gpu_unpacked_scalar(num_elements);
    std::vector<int8_t> h_gpu_unpacked_vec(num_elements);
    cudaMemcpy(h_gpu_unpacked_scalar.data(), d_unpacked_scalar, num_elements * sizeof(int8_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gpu_unpacked_vec.data(), d_unpacked_vec, num_elements * sizeof(int8_t), cudaMemcpyDeviceToHost);

    size_t scalar_mismatches = 0;
    size_t vec_mismatches = 0;
    for (size_t i = 0; i < num_elements; ++i) {
        if (h_gpu_unpacked_scalar[i] != h_input[i]) scalar_mismatches++;
        if (h_gpu_unpacked_vec[i] != h_input[i]) vec_mismatches++;
    }

    assert(scalar_mismatches == 0);
    assert(vec_mismatches == 0);

    cudaFree(d_input);
    cudaFree(d_packed);
    cudaFree(d_unpacked_scalar);
    cudaFree(d_unpacked_vec);

    std::cout << "  -> PASSED: Exact match with CPU reference.\n";
}

void test_int2_pack_unpack_gpu(size_t num_elements) {
    std::cout << "[TEST] Running GPU INT2 pack/unpack test (N = " << num_elements << ")..." << std::endl;

    std::vector<int8_t> h_input(num_elements);
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> dist(-2, 1);

    for (size_t i = 0; i < num_elements; ++i) {
        h_input[i] = static_cast<int8_t>(dist(rng));
    }

    std::vector<uint8_t> h_ref_packed = pack_int8_to_int2_cpu(h_input);

    size_t packed_bytes = (num_elements + 3) / 4;
    int8_t* d_input = nullptr;
    uint8_t* d_packed = nullptr;
    int8_t* d_unpacked = nullptr;

    cudaMalloc(&d_input, num_elements * sizeof(int8_t));
    cudaMalloc(&d_packed, packed_bytes * sizeof(uint8_t));
    cudaMalloc(&d_unpacked, num_elements * sizeof(int8_t));

    cudaMemcpy(d_input, h_input.data(), num_elements * sizeof(int8_t), cudaMemcpyHostToDevice);

    launch_pack_int8_to_int2(d_input, d_packed, num_elements);
    launch_unpack_int2_to_int8(d_packed, d_unpacked, num_elements);
    cudaDeviceSynchronize();

    std::vector<int8_t> h_gpu_unpacked(num_elements);
    cudaMemcpy(h_gpu_unpacked.data(), d_unpacked, num_elements * sizeof(int8_t), cudaMemcpyDeviceToHost);

    size_t mismatches = 0;
    for (size_t i = 0; i < num_elements; ++i) {
        if (h_gpu_unpacked[i] != h_input[i]) mismatches++;
    }
    assert(mismatches == 0);

    cudaFree(d_input);
    cudaFree(d_packed);
    cudaFree(d_unpacked);

    std::cout << "  -> PASSED: Exact match with CPU reference.\n";
}

void test_int8_dot_product_gpu(size_t num_elements) {
    std::cout << "[TEST] Running INT8 SIMD dot product test (N = " << num_elements << ")..." << std::endl;

    std::vector<int8_t> a(num_elements);
    std::vector<int8_t> b(num_elements);
    std::mt19937 rng(1337);
    std::uniform_int_distribution<int> dist(-128, 127);

    for (size_t i = 0; i < num_elements; ++i) {
        a[i] = static_cast<int8_t>(dist(rng));
        b[i] = static_cast<int8_t>(dist(rng));
    }

    float scale_a = 0.015f;
    float scale_b = 0.025f;

    float ref_result = int8_dot_product_cpu(a, b, scale_a, scale_b);

    int8_t* d_a = nullptr;
    int8_t* d_b = nullptr;
    float* d_res = nullptr;

    cudaMalloc(&d_a, num_elements * sizeof(int8_t));
    cudaMalloc(&d_b, num_elements * sizeof(int8_t));
    cudaMalloc(&d_res, sizeof(float));

    cudaMemcpy(d_a, a.data(), num_elements * sizeof(int8_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b.data(), num_elements * sizeof(int8_t), cudaMemcpyHostToDevice);

    launch_int8_dot_product(d_a, d_b, scale_a, scale_b, d_res, num_elements);
    cudaDeviceSynchronize();

    float gpu_result = 0.0f;
    cudaMemcpy(&gpu_result, d_res, sizeof(float), cudaMemcpyDeviceToHost);

    float diff = std::abs(ref_result - gpu_result);
    float rel_diff = diff / std::max(std::abs(ref_result), 1e-5f);

    assert(rel_diff < 1e-4f);

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_res);

    std::cout << "  -> PASSED: Dot product matches CPU reference (Diff: " << diff << ").\n";
}

void test_w4a16_gemv_correctness() {
    std::cout << "[TEST] Running W4A16 Weight-Only GEMV correctness test..." << std::endl;

    size_t M = 128;
    size_t K = 1024;
    size_t group_size = 128;
    size_t num_groups_per_row = K / group_size;

    std::vector<int8_t> h_int4_weights(M * K);
    std::vector<float> h_scales(M * num_groups_per_row);
    std::vector<float> h_activations(K);
    std::vector<float> h_ref_output(M);

    std::mt19937 rng(999);
    std::uniform_int_distribution<int> w_dist(-8, 7);
    std::uniform_real_distribution<float> a_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> s_dist(0.01f, 0.05f);

    for (size_t i = 0; i < M * K; ++i) h_int4_weights[i] = static_cast<int8_t>(w_dist(rng));
    for (size_t i = 0; i < h_scales.size(); ++i) h_scales[i] = s_dist(rng);
    for (size_t i = 0; i < K; ++i) h_activations[i] = a_dist(rng);

    // Compute CPU Reference
    for (size_t m = 0; m < M; ++m) {
        std::vector<int8_t> row_weights(h_int4_weights.begin() + m * K, h_int4_weights.begin() + (m + 1) * K);
        std::vector<uint8_t> row_packed = pack_int8_to_int4_cpu(row_weights);
        std::vector<float> row_scales(h_scales.begin() + m * num_groups_per_row, h_scales.begin() + (m + 1) * num_groups_per_row);
        h_ref_output[m] = weight_only_w4a16_gemv_row_cpu(row_packed, row_scales, group_size, h_activations, K);
    }

    // Pack entire weight matrix for GPU
    std::vector<uint8_t> h_packed_matrix = pack_int8_to_int4_cpu(h_int4_weights);

    // Allocate GPU
    uint8_t* d_packed_weights = nullptr;
    float* d_scales = nullptr;
    float* d_activations = nullptr;
    float* d_temp_weights = nullptr;
    float* d_out_unfused = nullptr;
    float* d_out_scalar = nullptr;
    float* d_out_fused = nullptr;

    cudaMalloc(&d_packed_weights, h_packed_matrix.size());
    cudaMalloc(&d_scales, h_scales.size() * sizeof(float));
    cudaMalloc(&d_activations, K * sizeof(float));
    cudaMalloc(&d_temp_weights, M * K * sizeof(float));
    cudaMalloc(&d_out_unfused, M * sizeof(float));
    cudaMalloc(&d_out_scalar, M * sizeof(float));
    cudaMalloc(&d_out_fused, M * sizeof(float));

    cudaMemcpy(d_packed_weights, h_packed_matrix.data(), h_packed_matrix.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_activations, h_activations.data(), K * sizeof(float), cudaMemcpyHostToDevice);

    // Run all 3 W4A16 variants
    launch_gemv_w4a16_unfused(d_packed_weights, d_scales, group_size, d_activations, d_temp_weights, d_out_unfused, M, K);
    launch_gemv_w4a16_scalar(d_packed_weights, d_scales, group_size, d_activations, d_out_scalar, M, K);
    launch_gemv_w4a16_fused_vectorized(d_packed_weights, d_scales, group_size, d_activations, d_out_fused, M, K);
    cudaDeviceSynchronize();

    std::vector<float> h_gpu_unfused(M);
    std::vector<float> h_gpu_scalar(M);
    std::vector<float> h_gpu_fused(M);

    cudaMemcpy(h_gpu_unfused.data(), d_out_unfused, M * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gpu_scalar.data(), d_out_scalar, M * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gpu_fused.data(), d_out_fused, M * sizeof(float), cudaMemcpyDeviceToHost);

    for (size_t m = 0; m < M; ++m) {
        float ref = h_ref_output[m];
        assert(std::abs(h_gpu_unfused[m] - ref) < 1e-2f);
        assert(std::abs(h_gpu_scalar[m] - ref) < 1e-2f);
        assert(std::abs(h_gpu_fused[m] - ref) < 1e-2f);
    }

    cudaFree(d_packed_weights);
    cudaFree(d_scales);
    cudaFree(d_activations);
    cudaFree(d_temp_weights);
    cudaFree(d_out_unfused);
    cudaFree(d_out_scalar);
    cudaFree(d_out_fused);

    std::cout << "  -> PASSED: All 3 W4A16 GEMV kernels match CPU reference.\n";
}

int main() {
    std::cout << "====================================================\n";
    std::cout << " Running Blog 02: Low-Precision & Packing Test Suite\n";
    std::cout << "====================================================\n";

    test_sign_extension();
    test_int4_pack_unpack_gpu(256);
    test_int4_pack_unpack_gpu(100003); // Non-multiple of block size
    test_int2_pack_unpack_gpu(256);
    test_int2_pack_unpack_gpu(100003);
    test_int8_dot_product_gpu(1048576);
    test_w4a16_gemv_correctness();

    std::cout << "====================================================\n";
    std::cout << " ALL TESTS PASSED SUCCESSFULLY!\n";
    std::cout << "====================================================\n";
    return 0;
}
