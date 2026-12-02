#pragma once

#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace gemm {

/**
 * @brief Shared-memory tiled INT8 GEMM using __dp4a and algebraic zero-point correction.
 *
 * Tile dimensions: BM=32, BN=32, BK=32 (8 int32 words along K).
 * Algebraic correction:
 *   acc_corrected = acc_raw - zp_b * row_sum_a[m] - zp_a * col_sum_b[n] + K * zp_a * zp_b
 *
 * Note: Assumes K is a multiple of 32 for clean __dp4a tiling.
 */
template <int TILE_M = 32, int TILE_N = 32, int TILE_K = 32>
__global__ void tiled_int8_gemm_dp4a_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    float* __restrict__ C,
    const int32_t* __restrict__ row_sum_a,
    const int32_t* __restrict__ col_sum_b,
    size_t M,
    size_t N,
    size_t K,
    float combined_scale,
    int32_t zp_a,
    int32_t zp_b
) {
    // Shared memory tiles:
    // As[TILE_M][TILE_K] stored as int8_t
    // Bs_T[TILE_N][TILE_K] stored transposed so 4 consecutive K elements are contiguous for __dp4a
    __shared__ int8_t As[TILE_M][TILE_K];
    __shared__ int8_t Bs_T[TILE_N][TILE_K];

    size_t row = blockIdx.y * TILE_M + threadIdx.y;
    size_t col = blockIdx.x * TILE_N + threadIdx.x;

    int32_t acc = 0;

    for (size_t k_base = 0; k_base < K; k_base += TILE_K) {
        // Load A tile [TILE_M, TILE_K]
        for (int k_offset = threadIdx.x; k_offset < TILE_K; k_offset += TILE_N) {
            size_t k_idx = k_base + k_offset;
            As[threadIdx.y][k_offset] = (row < M && k_idx < K) ? A[row * K + k_idx] : 0;
        }

        // Load B tile [TILE_K, TILE_N] into transposed Bs_T[TILE_N][TILE_K]
        for (int k_offset = threadIdx.y; k_offset < TILE_K; k_offset += TILE_M) {
            size_t k_idx = k_base + k_offset;
            Bs_T[threadIdx.x][k_offset] = (k_idx < K && col < N) ? B[k_idx * N + col] : 0;
        }

        __syncthreads();

        // Compute 4 elements at a time using __dp4a
        const int32_t* a_ptr = reinterpret_cast<const int32_t*>(&As[threadIdx.y][0]);
        const int32_t* b_ptr = reinterpret_cast<const int32_t*>(&Bs_T[threadIdx.x][0]);

        #pragma unroll
        for (int k_word = 0; k_word < TILE_K / 4; ++k_word) {
#if __CUDA_ARCH__ >= 610
            acc = __dp4a(a_ptr[k_word], b_ptr[k_word], acc);
#else
            int32_t va = a_ptr[k_word];
            int32_t vb = b_ptr[k_word];
            acc += static_cast<int8_t>(va & 0xFF) * static_cast<int8_t>(vb & 0xFF)
                 + static_cast<int8_t>((va >> 8) & 0xFF) * static_cast<int8_t>((vb >> 8) & 0xFF)
                 + static_cast<int8_t>((va >> 16) & 0xFF) * static_cast<int8_t>((vb >> 16) & 0xFF)
                 + static_cast<int8_t>((va >> 24) & 0xFF) * static_cast<int8_t>((vb >> 24) & 0xFF);
#endif
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        int32_t zp_corr = -zp_b * row_sum_a[row]
                          - zp_a * col_sum_b[col]
                          + static_cast<int32_t>(K) * zp_a * zp_b;
        int32_t final_acc = acc + zp_corr;
        C[row * N + col] = static_cast<float>(final_acc) * combined_scale;
    }
}

inline void launch_tiled_int8_gemm_dp4a(
    const int8_t* d_A,
    const int8_t* d_B,
    float* d_C,
    const int32_t* d_row_sum_a,
    const int32_t* d_col_sum_b,
    size_t M,
    size_t N,
    size_t K,
    float scale_a,
    int32_t zp_a,
    float scale_b,
    int32_t zp_b,
    cudaStream_t stream = nullptr
) {
    dim3 block(32, 32); // 1024 threads per block (within sm_86 limit)
    dim3 grid(
        static_cast<unsigned int>((N + 31) / 32),
        static_cast<unsigned int>((M + 31) / 32)
    );
    tiled_int8_gemm_dp4a_kernel<32, 32, 32><<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, d_row_sum_a, d_col_sum_b, M, N, K, scale_a * scale_b, zp_a, zp_b
    );
}

} // namespace gemm
} // namespace quant_lab
