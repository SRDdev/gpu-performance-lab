#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <math.h>

namespace quant_lab {
namespace inference {

// Split-K (FlashDecoding) Phase 1:
// Grid: (num_splits, num_heads), Block: (head_dim)
// Each block processes a chunk of seq_len and writes partial (m_max, l_sum, acc_o).
__global__ void kv_decode_attn_int8_splitk_part1_kernel(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_i8,
    const float* __restrict__ K_scales,
    const int8_t* __restrict__ V_i8,
    const float* __restrict__ V_scales,
    float* __restrict__ partial_O, // [num_heads, num_splits, head_dim]
    float* __restrict__ partial_m, // [num_heads, num_splits]
    float* __restrict__ partial_l, // [num_heads, num_splits]
    int seq_len, int head_dim, int num_splits
) {
    int split = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int lane = d & 31;
    int wid = d >> 5;

    int chunk = (seq_len + num_splits - 1) / num_splits;
    int t_start = split * chunk;
    int t_end = min(seq_len, t_start + chunk);

    float q_val = Q[h * head_dim + d];
    float inv_sqrt_d = rsqrtf((float)head_dim);

    const int8_t* k_head = K_i8 + h * seq_len * head_dim;
    const int8_t* v_head = V_i8 + h * seq_len * head_dim;
    const float* ks_head = K_scales + h * seq_len;
    const float* vs_head = V_scales + h * seq_len;

    __shared__ float warp_dots[4];
    __shared__ float shared_score;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc_o = 0.0f;

    for (int t = t_start; t < t_end; t++) {
        float k_val = (float)k_head[t * head_dim + d] * ks_head[t];
        float dot = q_val * k_val;

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xFFFFFFFF, dot, off);
        }
        if (lane == 0) warp_dots[wid] = dot;
        __syncthreads();

        if (d == 0) {
            float total = warp_dots[0] + warp_dots[1] + warp_dots[2] + warp_dots[3];
            shared_score = total * inv_sqrt_d;
        }
        __syncthreads();

        float s = shared_score;
        float m_new = fmaxf(m_max, s);
        float alpha = expf(m_max - m_new);
        float p = expf(s - m_new);

        float v_val = (float)v_head[t * head_dim + d] * vs_head[t];
        acc_o = acc_o * alpha + p * v_val;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    int out_idx = (h * num_splits + split) * head_dim + d;
    partial_O[out_idx] = acc_o;
    if (d == 0) {
        partial_m[h * num_splits + split] = m_max;
        partial_l[h * num_splits + split] = l_sum;
    }
}

// Split-K Phase 2: Merge partial (m, l, O) across splits for each head.
__global__ void kv_decode_attn_int8_splitk_part2_kernel(
    const float* __restrict__ partial_O,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    float* __restrict__ O,
    int head_dim, int num_splits
) {
    int h = blockIdx.x;
    int d = threadIdx.x;

    float m_global = -1e30f;
    for (int s = 0; s < num_splits; s++) {
        m_global = fmaxf(m_global, partial_m[h * num_splits + s]);
    }

    float l_global = 0.0f;
    float o_global = 0.0f;
    for (int s = 0; s < num_splits; s++) {
        float m_s = partial_m[h * num_splits + s];
        float l_s = partial_l[h * num_splits + s];
        float scale = expf(m_s - m_global);
        l_global += l_s * scale;
        o_global += partial_O[(h * num_splits + s) * head_dim + d] * scale;
    }

    O[h * head_dim + d] = o_global / l_global;
}

inline void launch_kv_decode_attn_int8_splitk(
    const float* d_Q,
    const int8_t* d_K_i8, const float* d_K_scales,
    const int8_t* d_V_i8, const float* d_V_scales,
    float* d_partial_O, float* d_partial_m, float* d_partial_l,
    float* d_O,
    int num_heads, int seq_len, int head_dim, int num_splits = 16,
    cudaStream_t stream = nullptr
) {
    dim3 grid1(num_splits, num_heads);
    kv_decode_attn_int8_splitk_part1_kernel<<<grid1, head_dim, 0, stream>>>(
        d_Q, d_K_i8, d_K_scales, d_V_i8, d_V_scales,
        d_partial_O, d_partial_m, d_partial_l, seq_len, head_dim, num_splits
    );
    kv_decode_attn_int8_splitk_part2_kernel<<<num_heads, head_dim, 0, stream>>>(
        d_partial_O, d_partial_m, d_partial_l, d_O, head_dim, num_splits
    );
}

} // namespace inference
} // namespace quant_lab
