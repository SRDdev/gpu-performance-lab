#include "../src/inference_reference.hpp"
#include "../kernels/inference_kernels.cuh"
#include <iostream>
#include <vector>
#include <cassert>
#include <cmath>
#include <random>

using namespace quant_lab::inference;

void test_w4_gemv_silu() {
    std::cout << "[TEST] W4 GEMV + SiLU (unfused vs fused)..." << std::endl;

    int M = 128, K = 512, group_size = 128;
    int groups_per_row = K / group_size;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> w_dist(-8, 7);
    std::uniform_real_distribution<float> f_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> s_dist(0.01f, 0.05f);

    std::vector<uint8_t> h_packed(M * K / 2);
    for (size_t i = 0; i < h_packed.size(); i++) {
        uint8_t lo = (uint8_t)w_dist(rng) & 0x0F;
        uint8_t hi = (uint8_t)w_dist(rng) & 0x0F;
        h_packed[i] = lo | (hi << 4);
    }

    std::vector<float> h_scales(M * groups_per_row);
    for (auto& s : h_scales) s = s_dist(rng);

    std::vector<float> h_x(K);
    for (auto& v : h_x) v = f_dist(rng);

    std::vector<float> h_ref;
    w4_gemv_silu_cpu(h_packed, h_scales, h_x, h_ref, M, K, group_size);

    uint8_t* d_packed = nullptr;
    float *d_scales = nullptr, *d_x = nullptr, *d_temp_w = nullptr;
    float *d_y_unfused = nullptr, *d_y_fused = nullptr;

    cudaMalloc(&d_packed, h_packed.size());
    cudaMalloc(&d_scales, h_scales.size() * sizeof(float));
    cudaMalloc(&d_x, K * sizeof(float));
    cudaMalloc(&d_temp_w, M * K * sizeof(float));
    cudaMalloc(&d_y_unfused, M * sizeof(float));
    cudaMalloc(&d_y_fused, M * sizeof(float));

    cudaMemcpy(d_packed, h_packed.data(), h_packed.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice);

    // Unfused 3-kernel pipeline
    launch_unfused_w4_dequant(d_packed, d_scales, d_temp_w, M, K, group_size);
    launch_gemv_fp32(d_temp_w, d_x, d_y_unfused, M, K);
    launch_silu_fp32(d_y_unfused, M);

    // Fused 1-kernel pipeline
    launch_fused_w4_gemv_silu(d_packed, d_scales, d_x, d_y_fused, M, K, group_size);
    cudaDeviceSynchronize();

    std::vector<float> h_unfused(M), h_fused(M);
    cudaMemcpy(h_unfused.data(), d_y_unfused, M * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_fused.data(), d_y_fused, M * sizeof(float), cudaMemcpyDeviceToHost);

    float max_diff_unfused = 0.0f, max_diff_fused = 0.0f;
    for (int i = 0; i < M; i++) {
        max_diff_unfused = std::max(max_diff_unfused, std::abs(h_unfused[i] - h_ref[i]));
        max_diff_fused = std::max(max_diff_fused, std::abs(h_fused[i] - h_ref[i]));
    }

    std::cout << "  -> Unfused max diff: " << max_diff_unfused << std::endl;
    std::cout << "  -> Fused   max diff: " << max_diff_fused << std::endl;
    assert(max_diff_unfused < 1e-4f);
    assert(max_diff_fused < 1e-4f);

    cudaFree(d_packed);
    cudaFree(d_scales);
    cudaFree(d_x);
    cudaFree(d_temp_w);
    cudaFree(d_y_unfused);
    cudaFree(d_y_fused);
}

void test_kv_decode_attention() {
    std::cout << "[TEST] KV-Cache Decode Attention (FP32 & INT8)..." << std::endl;

    int num_heads = 8, seq_len = 256, head_dim = 128;

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> f_dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> i8_dist(-127, 127);
    std::uniform_real_distribution<float> s_dist(0.01f, 0.03f);

    std::vector<float> h_Q(num_heads * head_dim);
    std::vector<float> h_K(num_heads * seq_len * head_dim);
    std::vector<float> h_V(num_heads * seq_len * head_dim);
    std::vector<int8_t> h_K_i8(num_heads * seq_len * head_dim);
    std::vector<int8_t> h_V_i8(num_heads * seq_len * head_dim);
    std::vector<float> h_Ks(num_heads * seq_len);
    std::vector<float> h_Vs(num_heads * seq_len);

    for (auto& v : h_Q) v = f_dist(rng);
    for (auto& v : h_Ks) v = s_dist(rng);
    for (auto& v : h_Vs) v = s_dist(rng);

    for (int h = 0; h < num_heads; h++) {
        for (int t = 0; t < seq_len; t++) {
            float ks = h_Ks[h * seq_len + t];
            float vs = h_Vs[h * seq_len + t];
            for (int d = 0; d < head_dim; d++) {
                size_t idx = (size_t)(h * seq_len + t) * head_dim + d;
                h_K_i8[idx] = (int8_t)i8_dist(rng);
                h_V_i8[idx] = (int8_t)i8_dist(rng);
                h_K[idx] = (float)h_K_i8[idx] * ks;
                h_V[idx] = (float)h_V_i8[idx] * vs;
            }
        }
    }

    std::vector<float> h_ref_fp32, h_ref_int8;
    kv_decode_attention_fp32_cpu(h_Q, h_K, h_V, h_ref_fp32, num_heads, seq_len, head_dim);
    kv_decode_attention_int8_cpu(h_Q, h_K_i8, h_Ks, h_V_i8, h_Vs, h_ref_int8, num_heads, seq_len, head_dim);

    float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
    int8_t *d_K_i8 = nullptr, *d_V_i8 = nullptr;
    float *d_Ks = nullptr, *d_Vs = nullptr;
    float *d_O_fp32 = nullptr, *d_O_int8 = nullptr;

    cudaMalloc(&d_Q, h_Q.size() * sizeof(float));
    cudaMalloc(&d_K, h_K.size() * sizeof(float));
    cudaMalloc(&d_V, h_V.size() * sizeof(float));
    cudaMalloc(&d_K_i8, h_K_i8.size());
    cudaMalloc(&d_V_i8, h_V_i8.size());
    cudaMalloc(&d_Ks, h_Ks.size() * sizeof(float));
    cudaMalloc(&d_Vs, h_Vs.size() * sizeof(float));
    cudaMalloc(&d_O_fp32, h_Q.size() * sizeof(float));
    cudaMalloc(&d_O_int8, h_Q.size() * sizeof(float));

    cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K.data(), h_K.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V.data(), h_V.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K_i8, h_K_i8.data(), h_K_i8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V_i8, h_V_i8.data(), h_V_i8.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ks, h_Ks.data(), h_Ks.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Vs, h_Vs.data(), h_Vs.size() * sizeof(float), cudaMemcpyHostToDevice);

    launch_kv_decode_attn_fp32(d_Q, d_K, d_V, d_O_fp32, num_heads, seq_len, head_dim);
    launch_kv_decode_attn_int8(d_Q, d_K_i8, d_Ks, d_V_i8, d_Vs, d_O_int8, num_heads, seq_len, head_dim);
    cudaDeviceSynchronize();

    std::vector<float> h_O_fp32(h_Q.size()), h_O_int8(h_Q.size());
    cudaMemcpy(h_O_fp32.data(), d_O_fp32, h_Q.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_O_int8.data(), d_O_int8, h_Q.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_diff_fp32 = 0.0f, max_diff_int8 = 0.0f;
    for (size_t i = 0; i < h_Q.size(); i++) {
        max_diff_fp32 = std::max(max_diff_fp32, std::abs(h_O_fp32[i] - h_ref_fp32[i]));
        max_diff_int8 = std::max(max_diff_int8, std::abs(h_O_int8[i] - h_ref_int8[i]));
    }

    std::cout << "  -> KV FP32 max diff: " << max_diff_fp32 << std::endl;
    std::cout << "  -> KV INT8 max diff: " << max_diff_int8 << std::endl;
    assert(max_diff_fp32 < 1e-4f);
    assert(max_diff_int8 < 1e-4f);

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V);
    cudaFree(d_K_i8); cudaFree(d_V_i8);
    cudaFree(d_Ks); cudaFree(d_Vs);
    cudaFree(d_O_fp32); cudaFree(d_O_int8);
}

int main() {
    std::cout << "====================================================\n";
    std::cout << " Running Blog 04: Quantized Inference Test Suite\n";
    std::cout << "====================================================\n";

    test_w4_gemv_silu();
    test_kv_decode_attention();

    std::cout << "====================================================\n";
    std::cout << " ALL TESTS PASSED SUCCESSFULLY!\n";
    std::cout << "====================================================\n";
    return 0;
}
