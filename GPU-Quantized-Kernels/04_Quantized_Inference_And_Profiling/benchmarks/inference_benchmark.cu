#include "../kernels/inference_kernels.cuh"
#include <iostream>
#include <vector>
#include <iomanip>
#include <string>

using namespace quant_lab::inference;

struct BenchResult {
    std::string name;
    float time_ms;
    float gb_per_sec;
    float speedup;
};

template <typename Fn>
BenchResult time_op(Fn fn, const char* name, double bytes, int warmup = 10, int iters = 100) {
    for (int i = 0; i < warmup; i++) fn();
    cudaDeviceSynchronize();

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < iters; i++) fn();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float ms = 0.0f;
    cudaEventElapsedTime(&ms, start, stop);
    ms /= iters;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    float gbps = (float)((bytes / (ms * 1e-3)) / 1e9);
    return { name, ms, gbps, 1.0f };
}

void run_linear_silu_bench(int M, int K, int group_size, const std::string& mode) {
    int groups_per_row = K / group_size;

    std::vector<uint8_t> h_packed((size_t)M * K / 2, 0x35);
    std::vector<float> h_scales((size_t)M * groups_per_row, 0.02f);
    std::vector<float> h_x(K, 0.5f);

    uint8_t* d_packed = nullptr;
    float *d_scales = nullptr, *d_x = nullptr, *d_temp_w = nullptr, *d_y = nullptr;

    cudaMalloc(&d_packed, h_packed.size());
    cudaMalloc(&d_scales, h_scales.size() * sizeof(float));
    cudaMalloc(&d_x, K * sizeof(float));
    cudaMalloc(&d_temp_w, (size_t)M * K * sizeof(float));
    cudaMalloc(&d_y, M * sizeof(float));

    cudaMemcpy(d_packed, h_packed.data(), h_packed.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice);

    // Unfused traffic: read W4 (0.5B) + write FP32 (4B) + read FP32 (4B) + SiLU
    double unfused_bytes = (double)M * K * 8.5 + (double)K * 4.0 + (double)M * 12.0;
    // Fused traffic: read W4 (0.5B) + scales + x + write y
    double fused_bytes = (double)M * K * 0.5 + (double)M * groups_per_row * 4.0 + (double)K * 4.0 + (double)M * 4.0;

    std::cout << "\n================================================================================\n";
    std::cout << " BENCHMARK 1: W4 Linear + SiLU (M=" << M << ", K=" << K << ", group=" << group_size << ")\n";
    std::cout << "================================================================================\n";

    std::vector<BenchResult> results;
    float base_ms = 0.0f;

    if (mode == "all" || mode == "unfused") {
        auto r = time_op([&]() {
            launch_unfused_w4_dequant(d_packed, d_scales, d_temp_w, M, K, group_size);
            launch_gemv_fp32(d_temp_w, d_x, d_y, M, K);
            launch_silu_fp32(d_y, M);
        }, "1. Unfused (Dequant + GEMV + SiLU)", unfused_bytes);
        base_ms = r.time_ms;
        results.push_back(r);
    }

    if (mode == "all" || mode == "fused") {
        auto r = time_op([&]() {
            launch_fused_w4_gemv_silu(d_packed, d_scales, d_x, d_y, M, K, group_size);
        }, "2. Fused (W4 + GEMV + SiLU)", fused_bytes);
        if (base_ms > 0.0f) r.speedup = base_ms / r.time_ms;
        results.push_back(r);
    }

    for (const auto& r : results) {
        std::cout << std::left << std::setw(38) << r.name
                  << std::setw(12) << std::fixed << std::setprecision(4) << r.time_ms << " ms  |  "
                  << std::setw(8) << std::fixed << std::setprecision(2) << r.gb_per_sec << " GB/s  |  "
                  << std::fixed << std::setprecision(2) << r.speedup << "x\n";
    }

    cudaFree(d_packed);
    cudaFree(d_scales);
    cudaFree(d_x);
    cudaFree(d_temp_w);
    cudaFree(d_y);
}

void run_kv_cache_bench(int num_heads, int seq_len, int head_dim, const std::string& mode) {
    size_t kv_elems = (size_t)num_heads * seq_len * head_dim;
    size_t scale_elems = (size_t)num_heads * seq_len;

    std::vector<float> h_Q(num_heads * head_dim, 0.25f);
    std::vector<float> h_K(kv_elems, 0.1f), h_V(kv_elems, 0.1f);
    std::vector<int8_t> h_K_i8(kv_elems, 10), h_V_i8(kv_elems, 10);
    std::vector<float> h_Ks(scale_elems, 0.01f), h_Vs(scale_elems, 0.01f);

    float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O = nullptr;
    int8_t *d_K_i8 = nullptr, *d_V_i8 = nullptr;
    float *d_Ks = nullptr, *d_Vs = nullptr;

    cudaMalloc(&d_Q, h_Q.size() * sizeof(float));
    cudaMalloc(&d_K, kv_elems * sizeof(float));
    cudaMalloc(&d_V, kv_elems * sizeof(float));
    cudaMalloc(&d_K_i8, kv_elems);
    cudaMalloc(&d_V_i8, kv_elems);
    cudaMalloc(&d_Ks, scale_elems * sizeof(float));
    cudaMalloc(&d_Vs, scale_elems * sizeof(float));
    cudaMalloc(&d_O, h_Q.size() * sizeof(float));

    cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K, h_K.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_V, h_V.data(), kv_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_K_i8, h_K_i8.data(), kv_elems, cudaMemcpyHostToDevice);
    cudaMemcpy(d_V_i8, h_V_i8.data(), kv_elems, cudaMemcpyHostToDevice);
    cudaMemcpy(d_Ks, h_Ks.data(), scale_elems * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Vs, h_Vs.data(), scale_elems * sizeof(float), cudaMemcpyHostToDevice);

    double fp32_bytes = 2.0 * (double)kv_elems * 4.0;
    double int8_bytes = 2.0 * (double)kv_elems * 1.0 + 2.0 * (double)scale_elems * 4.0;

    std::cout << "\n================================================================================\n";
    std::cout << " BENCHMARK 2: Decode Attention KV-Cache (heads=" << num_heads
              << ", seq=" << seq_len << ", dim=" << head_dim << ")\n";
    std::cout << "================================================================================\n";

    std::vector<BenchResult> results;
    float base_ms = 0.0f;

    if (mode == "all" || mode == "kv_fp32") {
        auto r = time_op([&]() {
            launch_kv_decode_attn_fp32(d_Q, d_K, d_V, d_O, num_heads, seq_len, head_dim);
        }, "1. FP32 KV-Cache Attention", fp32_bytes);
        base_ms = r.time_ms;
        results.push_back(r);
    }

    if (mode == "all" || mode == "kv_int8") {
        auto r = time_op([&]() {
            launch_kv_decode_attn_int8(d_Q, d_K_i8, d_Ks, d_V_i8, d_Vs, d_O, num_heads, seq_len, head_dim);
        }, "2. INT8 KV-Cache Attention", int8_bytes);
        if (base_ms > 0.0f) r.speedup = base_ms / r.time_ms;
        results.push_back(r);
    }

    float *d_pO = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    int num_splits = 16;
    cudaMalloc(&d_pO, (size_t)num_heads * num_splits * head_dim * sizeof(float));
    cudaMalloc(&d_pm, (size_t)num_heads * num_splits * sizeof(float));
    cudaMalloc(&d_pl, (size_t)num_heads * num_splits * sizeof(float));

    if (mode == "all" || mode == "kv_int8_splitk") {
        auto r = time_op([&]() {
            launch_kv_decode_attn_int8_splitk(
                d_Q, d_K_i8, d_Ks, d_V_i8, d_Vs, d_pO, d_pm, d_pl, d_O,
                num_heads, seq_len, head_dim, num_splits
            );
        }, "3. INT8 KV-Cache (Split-K=16)", int8_bytes);
        if (base_ms > 0.0f) r.speedup = base_ms / r.time_ms;
        results.push_back(r);
    }

    for (const auto& r : results) {
        std::cout << std::left << std::setw(38) << r.name
                  << std::setw(12) << std::fixed << std::setprecision(4) << r.time_ms << " ms  |  "
                  << std::setw(8) << std::fixed << std::setprecision(2) << r.gb_per_sec << " GB/s  |  "
                  << std::fixed << std::setprecision(2) << r.speedup << "x\n";
    }
    std::cout << "================================================================================\n\n";

    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V);
    cudaFree(d_K_i8); cudaFree(d_V_i8);
    cudaFree(d_Ks); cudaFree(d_Vs);
    cudaFree(d_pO); cudaFree(d_pm); cudaFree(d_pl);
    cudaFree(d_O);
}

int main(int argc, char** argv) {
    std::string mode = "all";
    if (argc >= 2) mode = argv[1];

    if (mode == "all" || mode == "unfused" || mode == "fused") {
        run_linear_silu_bench(4096, 4096, 128, mode);
    }
    if (mode == "all" || mode == "kv_fp32" || mode == "kv_int8" || mode == "kv_int8_splitk") {
        run_kv_cache_bench(32, 2048, 128, mode);
    }
    return 0;
}
