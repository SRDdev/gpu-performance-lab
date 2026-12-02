#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <mma.h>

namespace quant_lab {
namespace gemm {

// 16x16x16 INT8 Tensor Core GEMM using WMMA (1 warp per block)
__global__ void wmma_int8_gemm_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    float* __restrict__ C,
    const int32_t* __restrict__ row_sum_a,
    const int32_t* __restrict__ col_sum_b,
    int M, int N, int K,
    float scale, int zp_a, int zp_b
) {
    using namespace nvcuda;

    int row0 = blockIdx.y * 16;
    int col0 = blockIdx.x * 16;
    if (row0 >= M || col0 >= N) return;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, int8_t, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> acc_frag;

    wmma::fill_fragment(acc_frag, 0);

    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag, A + row0 * K + k, K);
        wmma::load_matrix_sync(b_frag, B + k * N + col0, N);
        wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
    }

    __shared__ int32_t tile[16][16];
    wmma::store_matrix_sync(&tile[0][0], acc_frag, 16, wmma::mem_row_major);
    __syncwarp();

    for (int i = threadIdx.x; i < 256; i += 32) {
        int r = i / 16;
        int c = i % 16;
        int gr = row0 + r;
        int gc = col0 + c;
        int corr = -zp_b * row_sum_a[gr] - zp_a * col_sum_b[gc] + K * zp_a * zp_b;
        C[gr * N + gc] = (float)(tile[r][c] + corr) * scale;
    }
}

inline void launch_wmma_int8_gemm(
    const int8_t* d_A, const int8_t* d_B, float* d_C,
    const int32_t* d_row_sum_a, const int32_t* d_col_sum_b,
    size_t M, size_t N, size_t K,
    float scale_a, int32_t zp_a,
    float scale_b, int32_t zp_b,
    cudaStream_t stream = nullptr
) {
    dim3 block(32);
    dim3 grid(N / 16, M / 16);
    wmma_int8_gemm_kernel<<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, d_row_sum_a, d_col_sum_b,
        (int)M, (int)N, (int)K, scale_a * scale_b, zp_a, zp_b
    );
}

} // namespace gemm
} // namespace quant_lab
