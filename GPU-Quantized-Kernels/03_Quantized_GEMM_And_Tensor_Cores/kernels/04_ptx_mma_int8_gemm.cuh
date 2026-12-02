#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace quant_lab {
namespace gemm {

// Simple 1-warp PTX m16n8k32 INT8 GEMM (baseline before block/warp tiling)
__global__ void ptx_mma_int8_gemm_kernel(
    const int8_t* __restrict__ A,
    const int8_t* __restrict__ B,
    float* __restrict__ C,
    const int32_t* __restrict__ row_sum_a,
    const int32_t* __restrict__ col_sum_b,
    int M, int N, int K,
    float scale, int zp_a, int zp_b
) {
#if __CUDA_ARCH__ >= 800
    int row0 = blockIdx.y * 16;
    int col0 = blockIdx.x * 8;
    if (row0 >= M || col0 >= N) return;

    int lane = threadIdx.x;
    int gid = lane >> 2;   // 0..7
    int tid4 = lane & 3;   // 0..3

    __shared__ int8_t As[16][32];
    __shared__ int8_t Bs[32][8];

    int d0 = 0, d1 = 0, d2 = 0, d3 = 0;

    for (int k_base = 0; k_base < K; k_base += 32) {
        for (int i = lane; i < 512; i += 32)
            As[i / 32][i % 32] = A[(row0 + i / 32) * K + k_base + (i % 32)];

        for (int i = lane; i < 256; i += 32)
            Bs[i / 8][i % 8] = B[(k_base + i / 8) * N + col0 + (i % 8)];

        __syncthreads();

        int k0 = tid4 * 4;
        int k1 = k0 + 16;

        uint32_t a0 = *(const uint32_t*)&As[gid][k0];
        uint32_t a1 = *(const uint32_t*)&As[gid + 8][k0];
        uint32_t a2 = *(const uint32_t*)&As[gid][k1];
        uint32_t a3 = *(const uint32_t*)&As[gid + 8][k1];

        uint32_t b0 = (uint8_t)Bs[k0][gid] | ((uint8_t)Bs[k0 + 1][gid] << 8) |
                      ((uint8_t)Bs[k0 + 2][gid] << 16) | ((uint8_t)Bs[k0 + 3][gid] << 24);
        uint32_t b1 = (uint8_t)Bs[k1][gid] | ((uint8_t)Bs[k1 + 1][gid] << 8) |
                      ((uint8_t)Bs[k1 + 2][gid] << 16) | ((uint8_t)Bs[k1 + 3][gid] << 24);

        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
        __syncthreads();
    }

    int r0 = row0 + gid, r1 = r0 + 8;
    int c0 = col0 + tid4 * 2, c1 = c0 + 1;
    int zc = K * zp_a * zp_b;

    C[r0 * N + c0] = (float)(d0 - zp_b * row_sum_a[r0] - zp_a * col_sum_b[c0] + zc) * scale;
    C[r0 * N + c1] = (float)(d1 - zp_b * row_sum_a[r0] - zp_a * col_sum_b[c1] + zc) * scale;
    C[r1 * N + c0] = (float)(d2 - zp_b * row_sum_a[r1] - zp_a * col_sum_b[c0] + zc) * scale;
    C[r1 * N + c1] = (float)(d3 - zp_b * row_sum_a[r1] - zp_a * col_sum_b[c1] + zc) * scale;
#endif
}

inline void launch_ptx_mma_int8_gemm(
    const int8_t* d_A, const int8_t* d_B, float* d_C,
    const int32_t* d_row_sum_a, const int32_t* d_col_sum_b,
    size_t M, size_t N, size_t K,
    float scale_a, int32_t zp_a,
    float scale_b, int32_t zp_b,
    cudaStream_t stream = nullptr
) {
    dim3 block(32);
    dim3 grid(N / 8, M / 16);
    ptx_mma_int8_gemm_kernel<<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, d_row_sum_a, d_col_sum_b,
        (int)M, (int)N, (int)K, scale_a * scale_b, zp_a, zp_b
    );
}

} // namespace gemm
} // namespace quant_lab
