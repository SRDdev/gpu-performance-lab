#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace quant_lab {
namespace gemm {

// Block-tiled (64x64x32, 4 warps) + warp-tiled (2x4 MMA tiles) PTX INT8 GEMM
__global__ void ptx_mma_block_tiled_int8_gemm_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    float* __restrict__ C,
    const int32_t* __restrict__ row_sum_a,
    const int32_t* __restrict__ col_sum_b,
    int M, int N, int K,
    float scale, int zp_a, int zp_b
) {
#if __CUDA_ARCH__ >= 800
    int bx = blockIdx.x * 64;
    int by = blockIdx.y * 64;
    if (by >= M || bx >= N) return;

    int tid = threadIdx.x;     // 0..127
    int wid = tid >> 5;        // 0..3
    int lane = tid & 31;       // 0..31
    int wm = (wid >> 1) * 32;  // warp row offset (0 or 32)
    int wn = (wid & 1) * 32;   // warp col offset (0 or 32)

    int gid = lane >> 2;       // 0..7
    int tid4 = lane & 3;       // 0..3

    // +16 padding to avoid smem bank conflicts
    __shared__ int8_t As[64][32 + 16];
    __shared__ int8_t Bs[32][64 + 16];

    int acc[2][4][4] = {};

    // Each thread loads 1 int4 (16 bytes) for A and 1 int4 for B
    int ar = tid >> 1, ac = (tid & 1) * 16;
    int br = tid >> 2, bc = (tid & 3) * 16;

    for (int k_base = 0; k_base < K; k_base += 32) {
        *(int4*)&As[ar][ac] = *(const int4*)&A[(by + ar) * K + k_base + ac];
        *(int4*)&Bs[br][bc] = *(const int4*)&B[(k_base + br) * N + bx + bc];
        __syncthreads();

        int k0 = tid4 * 4;
        int k1 = k0 + 16;

        uint32_t a[2][4];
        #pragma unroll
        for (int m = 0; m < 2; m++) {
            int r = wm + m * 16 + gid;
            a[m][0] = *(const uint32_t*)&As[r][k0];
            a[m][1] = *(const uint32_t*)&As[r + 8][k0];
            a[m][2] = *(const uint32_t*)&As[r][k1];
            a[m][3] = *(const uint32_t*)&As[r + 8][k1];
        }

        uint32_t b[4][2];
        #pragma unroll
        for (int n = 0; n < 4; n++) {
            int c = wn + n * 8 + gid;
            b[n][0] = (uint8_t)Bs[k0][c] | ((uint8_t)Bs[k0 + 1][c] << 8) |
                      ((uint8_t)Bs[k0 + 2][c] << 16) | ((uint8_t)Bs[k0 + 3][c] << 24);
            b[n][1] = (uint8_t)Bs[k1][c] | ((uint8_t)Bs[k1 + 1][c] << 8) |
                      ((uint8_t)Bs[k1 + 2][c] << 16) | ((uint8_t)Bs[k1 + 3][c] << 24);
        }

        #pragma unroll
        for (int m = 0; m < 2; m++) {
            #pragma unroll
            for (int n = 0; n < 4; n++) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+r"(acc[m][n][0]), "+r"(acc[m][n][1]),
                      "+r"(acc[m][n][2]), "+r"(acc[m][n][3])
                    : "r"(a[m][0]), "r"(a[m][1]), "r"(a[m][2]), "r"(a[m][3]),
                      "r"(b[n][0]), "r"(b[n][1])
                );
            }
        }
        __syncthreads();
    }

    int zc = K * zp_a * zp_b;
    #pragma unroll
    for (int m = 0; m < 2; m++) {
        int r0 = by + wm + m * 16 + gid;
        int r1 = r0 + 8;
        int rsum0 = row_sum_a[r0];
        int rsum1 = row_sum_a[r1];

        #pragma unroll
        for (int n = 0; n < 4; n++) {
            int c0 = bx + wn + n * 8 + tid4 * 2;
            int c1 = c0 + 1;
            int csum0 = col_sum_b[c0];
            int csum1 = col_sum_b[c1];

            C[r0 * N + c0] = (float)(acc[m][n][0] - zp_b * rsum0 - zp_a * csum0 + zc) * scale;
            C[r0 * N + c1] = (float)(acc[m][n][1] - zp_b * rsum0 - zp_a * csum1 + zc) * scale;
            C[r1 * N + c0] = (float)(acc[m][n][2] - zp_b * rsum1 - zp_a * csum0 + zc) * scale;
            C[r1 * N + c1] = (float)(acc[m][n][3] - zp_b * rsum1 - zp_a * csum1 + zc) * scale;
        }
    }
#endif
}

inline void launch_ptx_mma_block_tiled_int8_gemm(
    const int8_t* d_A, const int8_t* d_B, float* d_C,
    const int32_t* d_row_sum_a, const int32_t* d_col_sum_b,
    size_t M, size_t N, size_t K,
    float scale_a, int32_t zp_a,
    float scale_b, int32_t zp_b,
    cudaStream_t stream = nullptr
) {
    dim3 block(128);
    dim3 grid(N / 64, M / 64);
    ptx_mma_block_tiled_int8_gemm_kernel<<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, d_row_sum_a, d_col_sum_b,
        (int)M, (int)N, (int)K, scale_a * scale_b, zp_a, zp_b
    );
}

} // namespace gemm
} // namespace quant_lab
