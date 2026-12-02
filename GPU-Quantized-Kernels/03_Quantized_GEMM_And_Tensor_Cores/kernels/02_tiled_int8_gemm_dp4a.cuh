#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace quant_lab {
namespace gemm {

// 32x32x32 tiled INT8 GEMM using __dp4a + algebraic zero-point correction
__global__ void tiled_int8_gemm_dp4a_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    float* __restrict__ C,
    const int32_t* __restrict__ row_sum_a,
    const int32_t* __restrict__ col_sum_b,
    int M, int N, int K,
    float scale, int zp_a, int zp_b
) {
    // Store B transposed so 4 consecutive K elements sit together for __dp4a
    __shared__ int8_t As[32][32];
    __shared__ int8_t Bs_T[32][32];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * 32 + ty;
    int col = blockIdx.x * 32 + tx;

    int acc = 0;

    for (int k_base = 0; k_base < K; k_base += 32) {
        int kA = k_base + tx;
        int kB = k_base + ty;

        As[ty][tx] = (row < M && kA < K) ? A[row * K + kA] : 0;
        Bs_T[tx][ty] = (kB < K && col < N) ? B[kB * N + col] : 0;
        __syncthreads();

        const int32_t* a_ptr = (const int32_t*)As[ty];
        const int32_t* b_ptr = (const int32_t*)Bs_T[tx];

        #pragma unroll
        for (int k = 0; k < 8; k++) {
#if __CUDA_ARCH__ >= 610
            acc = __dp4a(a_ptr[k], b_ptr[k], acc);
#else
            int32_t va = a_ptr[k], vb = b_ptr[k];
            acc += (int8_t)(va & 0xFF) * (int8_t)(vb & 0xFF)
                 + (int8_t)((va >> 8) & 0xFF) * (int8_t)((vb >> 8) & 0xFF)
                 + (int8_t)((va >> 16) & 0xFF) * (int8_t)((vb >> 16) & 0xFF)
                 + (int8_t)((va >> 24) & 0xFF) * (int8_t)((vb >> 24) & 0xFF);
#endif
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        int corr = -zp_b * row_sum_a[row] - zp_a * col_sum_b[col] + K * zp_a * zp_b;
        C[row * N + col] = (float)(acc + corr) * scale;
    }
}

inline void launch_tiled_int8_gemm_dp4a(
    const int8_t* d_A, const int8_t* d_B, float* d_C,
    const int32_t* d_row_sum_a, const int32_t* d_col_sum_b,
    size_t M, size_t N, size_t K,
    float scale_a, int32_t zp_a,
    float scale_b, int32_t zp_b,
    cudaStream_t stream = nullptr
) {
    dim3 block(32, 32);
    dim3 grid((N + 31) / 32, (M + 31) / 32);
    tiled_int8_gemm_dp4a_kernel<<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, d_row_sum_a, d_col_sum_b,
        (int)M, (int)N, (int)K, scale_a * scale_b, zp_a, zp_b
    );
}

} // namespace gemm
} // namespace quant_lab
