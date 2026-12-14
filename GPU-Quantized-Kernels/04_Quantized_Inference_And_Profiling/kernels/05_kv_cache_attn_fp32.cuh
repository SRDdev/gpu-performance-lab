#pragma once

#include <cuda_runtime.h>
#include <math.h>

namespace quant_lab {
namespace inference {

// Single-token decode attention over FP32 KV-cache using online softmax.
// 1 block (head_dim=128 threads) per attention head.
__global__ void kv_decode_attn_fp32_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_cache,
    const float* __restrict__ V_cache,
    float* __restrict__ O,
    int seq_len, int head_dim
) {
    int h = blockIdx.x;
    int d = threadIdx.x; // 0..127 (assumes head_dim == 128)
    int lane = d & 31;
    int wid = d >> 5;    // 0..3

    float q_val = Q[h * head_dim + d];
    float inv_sqrt_d = rsqrtf((float)head_dim);

    const float* k_head = K_cache + h * seq_len * head_dim;
    const float* v_head = V_cache + h * seq_len * head_dim;

    __shared__ float warp_dots[4];
    __shared__ float shared_score;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc_o = 0.0f;

    for (int t = 0; t < seq_len; t++) {
        float k_val = k_head[t * head_dim + d];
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

        float v_val = v_head[t * head_dim + d];
        acc_o = acc_o * alpha + p * v_val;
        l_sum = l_sum * alpha + p;
        m_max = m_new;
    }

    O[h * head_dim + d] = acc_o / l_sum;
}

inline void launch_kv_decode_attn_fp32(
    const float* d_Q, const float* d_K, const float* d_V, float* d_O,
    int num_heads, int seq_len, int head_dim, cudaStream_t stream = nullptr
) {
    kv_decode_attn_fp32_kernel<<<num_heads, head_dim, 0, stream>>>(
        d_Q, d_K, d_V, d_O, seq_len, head_dim
    );
}

} // namespace inference
} // namespace quant_lab
