#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <cmath>
#include <algorithm>

namespace quant_lab {
namespace inference {

inline int8_t sign_extend_int4_cpu(uint8_t nibble) {
    int8_t v = (int8_t)(nibble << 4);
    return (int8_t)(v >> 4);
}

inline void w4_gemv_silu_cpu(
    const std::vector<uint8_t>& packed_w,
    const std::vector<float>& scales,
    const std::vector<float>& x,
    std::vector<float>& y,
    int M, int K, int group_size
) {
    int groups_per_row = K / group_size;
    int packed_row_bytes = K / 2;
    y.resize(M);

    for (int row = 0; row < M; row++) {
        float sum = 0.0f;
        for (int col = 0; col < K; col++) {
            uint8_t b = packed_w[row * packed_row_bytes + (col / 2)];
            uint8_t nib = (col % 2 == 0) ? (b & 0x0F) : ((b >> 4) & 0x0F);
            int8_t q = sign_extend_int4_cpu(nib);
            float s = scales[row * groups_per_row + (col / group_size)];
            sum += ((float)q * s) * x[col];
        }
        y[row] = sum / (1.0f + std::exp(-sum));
    }
}

inline void kv_decode_attention_fp32_cpu(
    const std::vector<float>& Q,
    const std::vector<float>& K_cache,
    const std::vector<float>& V_cache,
    std::vector<float>& O,
    int num_heads, int seq_len, int head_dim
) {
    O.assign(num_heads * head_dim, 0.0f);
    float inv_sqrt_d = 1.0f / std::sqrt((float)head_dim);

    for (int h = 0; h < num_heads; h++) {
        std::vector<float> scores(seq_len);
        float max_s = -1e30f;

        for (int t = 0; t < seq_len; t++) {
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                dot += Q[h * head_dim + d] * K_cache[(h * seq_len + t) * head_dim + d];
            }
            scores[t] = dot * inv_sqrt_d;
            if (scores[t] > max_s) max_s = scores[t];
        }

        float sum_exp = 0.0f;
        for (int t = 0; t < seq_len; t++) {
            scores[t] = std::exp(scores[t] - max_s);
            sum_exp += scores[t];
        }

        for (int t = 0; t < seq_len; t++) {
            float p = scores[t] / sum_exp;
            for (int d = 0; d < head_dim; d++) {
                O[h * head_dim + d] += p * V_cache[(h * seq_len + t) * head_dim + d];
            }
        }
    }
}

inline void kv_decode_attention_int8_cpu(
    const std::vector<float>& Q,
    const std::vector<int8_t>& K_i8,
    const std::vector<float>& K_scales,
    const std::vector<int8_t>& V_i8,
    const std::vector<float>& V_scales,
    std::vector<float>& O,
    int num_heads, int seq_len, int head_dim
) {
    O.assign(num_heads * head_dim, 0.0f);
    float inv_sqrt_d = 1.0f / std::sqrt((float)head_dim);

    for (int h = 0; h < num_heads; h++) {
        std::vector<float> scores(seq_len);
        float max_s = -1e30f;

        for (int t = 0; t < seq_len; t++) {
            float ks = K_scales[h * seq_len + t];
            float dot = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                float k_val = (float)K_i8[(h * seq_len + t) * head_dim + d] * ks;
                dot += Q[h * head_dim + d] * k_val;
            }
            scores[t] = dot * inv_sqrt_d;
            if (scores[t] > max_s) max_s = scores[t];
        }

        float sum_exp = 0.0f;
        for (int t = 0; t < seq_len; t++) {
            scores[t] = std::exp(scores[t] - max_s);
            sum_exp += scores[t];
        }

        for (int t = 0; t < seq_len; t++) {
            float p = scores[t] / sum_exp;
            float vs = V_scales[h * seq_len + t];
            for (int d = 0; d < head_dim; d++) {
                float v_val = (float)V_i8[(h * seq_len + t) * head_dim + d] * vs;
                O[h * head_dim + d] += p * v_val;
            }
        }
    }
}

} // namespace inference
} // namespace quant_lab
