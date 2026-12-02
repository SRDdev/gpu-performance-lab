#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
#include <cmath>
#include <stdexcept>

namespace quant_lab {
namespace gemm {

/**
 * @brief CPU reference for Quantized INT8 GEMM with affine zero-point correction.
 *
 * Computes:
 *   C[m, n] = s_a * s_b * sum_k( (A[m, k] - zp_a) * (B[k, n] - zp_b) )
 *
 * Note on layout:
 *   A is [M, K] row-major
 *   B is [K, N] row-major
 *   C is [M, N] row-major (FP32 output)
 */
inline void int8_gemm_cpu(
    const std::vector<int8_t>& A,
    const std::vector<int8_t>& B,
    std::vector<float>& C,
    size_t M,
    size_t N,
    size_t K,
    float scale_a,
    int32_t zp_a,
    float scale_b,
    int32_t zp_b
) {
    if (A.size() != M * K || B.size() != K * N || C.size() != M * N) {
        throw std::invalid_argument("Matrix dimension mismatch in int8_gemm_cpu");
    }

    float combined_scale = scale_a * scale_b;

    for (size_t m = 0; m < M; ++m) {
        for (size_t n = 0; n < N; ++n) {
            int32_t acc = 0;
            for (size_t k = 0; k < K; ++k) {
                int32_t a_val = static_cast<int32_t>(A[m * K + k]) - zp_a;
                int32_t b_val = static_cast<int32_t>(B[k * N + n]) - zp_b;
                acc += a_val * b_val;
            }
            C[m * N + n] = static_cast<float>(acc) * combined_scale;
        }
    }
}

/**
 * @brief Precompute row sums of A and column sums of B for algebraic zero-point correction:
 *
 * sum_k (A[m,k] - zp_a)(B[k,n] - zp_b)
 *   = sum_k(A[m,k] * B[k,n])
 *     - zp_b * sum_k(A[m,k])
 *     - zp_a * sum_k(B[k,n])
 *     + K * zp_a * zp_b
 */
inline void precompute_zero_point_sums(
    const std::vector<int8_t>& A,
    const std::vector<int8_t>& B,
    std::vector<int32_t>& row_sum_a,
    std::vector<int32_t>& col_sum_b,
    size_t M,
    size_t N,
    size_t K
) {
    row_sum_a.assign(M, 0);
    col_sum_b.assign(N, 0);

    for (size_t m = 0; m < M; ++m) {
        int32_t sum = 0;
        for (size_t k = 0; k < K; ++k) {
            sum += static_cast<int32_t>(A[m * K + k]);
        }
        row_sum_a[m] = sum;
    }

    for (size_t n = 0; n < N; ++n) {
        int32_t sum = 0;
        for (size_t k = 0; k < K; ++k) {
            sum += static_cast<int32_t>(B[k * N + n]);
        }
        col_sum_b[n] = sum;
    }
}

} // namespace gemm
} // namespace quant_lab
