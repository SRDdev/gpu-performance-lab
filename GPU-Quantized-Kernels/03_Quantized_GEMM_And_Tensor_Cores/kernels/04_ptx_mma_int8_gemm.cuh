#pragma once

#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace gemm {

/**
 * @brief Tensor Core INT8 GEMM using inline PTX mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.
 *
 * Available on Ampere (sm_80 / sm_86) and later.
 * Each warp computes a 16x8 output tile per mma instruction, stepping K by 32.
 *
 * Fragment layout for m16n8k32 (row-major A, col-major B):
 *   A: 4x uint32_t registers per thread (each holds 4 int8_t values)
 *   B: 2x uint32_t registers per thread (each holds 4 int8_t values)
 *   C/D: 4x int32_t registers per thread
 *
 * Note: Assumes M is a multiple of 16, N is a multiple of 8, K is a multiple of 32.
 */
__global__ void ptx_mma_int8_gemm_kernel(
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
#if __CUDA_ARCH__ >= 800
    const size_t row_base = static_cast<size_t>(blockIdx.y) * 16;
    const size_t col_base = static_cast<size_t>(blockIdx.x) * 8;

    if (row_base >= M || col_base >= N) return;

    const int lane = threadIdx.x; // 0..31
    const int group_id = lane >> 2;        // 0..7
    const int thread_in_group = lane & 3;  // 0..3

    // Shared memory staging for A (16x32) and B (32x8)
    __shared__ int8_t As[16][32];
    __shared__ int8_t Bs[32][8];

    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;

    for (size_t k_base = 0; k_base < K; k_base += 32) {
        // Cooperatively load A[16][32] = 512 bytes (16 bytes per thread)
        for (int idx = lane; idx < 16 * 32; idx += 32) {
            int r = idx / 32;
            int c = idx % 32;
            As[r][c] = A[(row_base + r) * K + (k_base + c)];
        }

        // Cooperatively load B[32][8] = 256 bytes (8 bytes per thread)
        for (int idx = lane; idx < 32 * 8; idx += 32) {
            int r = idx / 8;
            int c = idx % 8;
            Bs[r][c] = B[(k_base + r) * N + (col_base + c)];
        }

        __syncthreads();

        // Pack A registers for m16n8k32.row:
        // a0: rows group_id,     cols thread_in_group*4 .. +3
        // a1: rows group_id + 8, cols thread_in_group*4 .. +3
        // a2: rows group_id,     cols thread_in_group*4 + 16 .. +19
        // a3: rows group_id + 8, cols thread_in_group*4 + 16 .. +19
        const int k_off0 = thread_in_group * 4;
        const int k_off1 = thread_in_group * 4 + 16;

        uint32_t a0 = *reinterpret_cast<const uint32_t*>(&As[group_id][k_off0]);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(&As[group_id + 8][k_off0]);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(&As[group_id][k_off1]);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(&As[group_id + 8][k_off1]);

        // Pack B registers for m16n8k32.col (4 consecutive K elements for column group_id):
        // b0: k = k_off0 .. k_off0+3, col = group_id
        // b1: k = k_off1 .. k_off1+3, col = group_id
        uint32_t b0 = (static_cast<uint8_t>(Bs[k_off0 + 0][group_id]))       |
                      (static_cast<uint8_t>(Bs[k_off0 + 1][group_id]) << 8)  |
                      (static_cast<uint8_t>(Bs[k_off0 + 2][group_id]) << 16) |
                      (static_cast<uint8_t>(Bs[k_off0 + 3][group_id]) << 24);

        uint32_t b1 = (static_cast<uint8_t>(Bs[k_off1 + 0][group_id]))       |
                      (static_cast<uint8_t>(Bs[k_off1 + 1][group_id]) << 8)  |
                      (static_cast<uint8_t>(Bs[k_off1 + 2][group_id]) << 16) |
                      (static_cast<uint8_t>(Bs[k_off1 + 3][group_id]) << 24);

        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%0, %1, %2, %3};"
            : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
              "r"(b0), "r"(b1)
        );

        __syncthreads();
    }

    // Store 4 output elements owned by this lane:
    // d0 -> (group_id,     thread_in_group * 2)
    // d1 -> (group_id,     thread_in_group * 2 + 1)
    // d2 -> (group_id + 8, thread_in_group * 2)
    // d3 -> (group_id + 8, thread_in_group * 2 + 1)
    const size_t r0 = row_base + group_id;
    const size_t r1 = row_base + group_id + 8;
    const size_t c0 = col_base + thread_in_group * 2;
    const size_t c1 = c0 + 1;

    const int32_t zp_const = static_cast<int32_t>(K) * zp_a * zp_b;

    C[r0 * N + c0] = static_cast<float>(d0 - zp_b * row_sum_a[r0] - zp_a * col_sum_b[c0] + zp_const) * combined_scale;
    C[r0 * N + c1] = static_cast<float>(d1 - zp_b * row_sum_a[r0] - zp_a * col_sum_b[c1] + zp_const) * combined_scale;
    C[r1 * N + c0] = static_cast<float>(d2 - zp_b * row_sum_a[r1] - zp_a * col_sum_b[c0] + zp_const) * combined_scale;
    C[r1 * N + c1] = static_cast<float>(d3 - zp_b * row_sum_a[r1] - zp_a * col_sum_b[c1] + zp_const) * combined_scale;
#endif
}

inline void launch_ptx_mma_int8_gemm(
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
        static_cast<unsigned int>(N / 8),
        static_cast<unsigned int>(M / 16)
    );
    ptx_mma_int8_gemm_kernel<<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, d_row_sum_a, d_col_sum_b, M, N, K, scale_a * scale_b, zp_a, zp_b
    );
}

} // namespace gemm
} // namespace quant_lab
