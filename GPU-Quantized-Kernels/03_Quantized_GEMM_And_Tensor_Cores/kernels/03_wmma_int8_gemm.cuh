#pragma once

#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <mma.h>

namespace quant_lab {
namespace gemm {

/**
 * @brief Tensor Core INT8 GEMM using nvcuda::wmma (16x16x16 tiles).
 *
 * Each warp computes one 16x16 output tile of C.
 * Uses algebraic zero-point correction after the Tensor Core accumulation loop.
 *
 * Note: Assumes M, N, K are multiples of 16.
 */
__global__ void wmma_int8_gemm_kernel(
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
    using namespace nvcuda;

    const int warp_m = blockIdx.y;
    const int warp_n = blockIdx.x;

    const size_t row_base = static_cast<size_t>(warp_m) * 16;
    const size_t col_base = static_cast<size_t>(warp_n) * 16;

    if (row_base >= M || col_base >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, int8_t, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> acc_frag;

    wmma::fill_fragment(acc_frag, 0);

    for (size_t k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, A + row_base * K + k, static_cast<unsigned>(K));
        wmma::load_matrix_sync(b_frag, B + k * N + col_base, static_cast<unsigned>(N));
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }

    // Store raw int32 accumulator tile into shared memory to apply zero-point correction & scaling
    __shared__ int32_t tile_s32[16][16];
    wmma::store_matrix_sync(&tile_s32[0][0], acc_frag, 16, wmma::mem_row_major);
    __syncwarp();

    int lane = threadIdx.x; // 0..31
    for (int idx = lane; idx < 256; idx += 32) {
        int r = idx / 16;
        int c = idx % 16;
        size_t g_row = row_base + r;
        size_t g_col = col_base + c;

        int32_t raw_acc = tile_s32[r][c];
        int32_t zp_corr = -zp_b * row_sum_a[g_row]
                          - zp_a * col_sum_b[g_col]
                          + static_cast<int32_t>(K) * zp_a * zp_b;
        C[g_row * N + g_col] = static_cast<float>(raw_acc + zp_corr) * combined_scale;
    }
}

inline void launch_wmma_int8_gemm(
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
    dim3 block(32); // 1 warp per block
    dim3 grid(
        static_cast<unsigned int>(N / 16),
        static_cast<unsigned int>(M / 16)
    );
    wmma_int8_gemm_kernel<<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, d_row_sum_a, d_col_sum_b, M, N, K, scale_a * scale_b, zp_a, zp_b
    );
}

} // namespace gemm
} // namespace quant_lab
