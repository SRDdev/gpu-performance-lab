#pragma once

#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

namespace quant_lab {
namespace gemm {

/**
 * @brief Block-tiled + Warp-tiled Tensor Core INT8 GEMM using inline PTX mma.sync.aligned.m16n8k32.
 *
 * Optimizations applied (inspired by CUTLASS / Sibohm / Salykova):
 *   1. Block tiling: 64x64x32 output tile shared across 4 warps (128 threads, 2x2 warp grid).
 *   2. Vectorized 128-bit (int4) global memory loads for both A and B tiles.
 *   3. Shared memory padding (+16 bytes) to eliminate shared memory bank conflicts.
 *   4. Warp-level register tiling: each warp computes a 32x32 tile (2x4 = 8 MMA tiles)
 *      reusing A and B fragments in registers across the warp tile.
 *
 * Note: Assumes M and N are multiples of 64, and K is a multiple of 32.
 */
__global__ void ptx_mma_block_tiled_int8_gemm_kernel(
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
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;

    const size_t block_row = static_cast<size_t>(blockIdx.y) * BM;
    const size_t block_col = static_cast<size_t>(blockIdx.x) * BN;

    if (block_row >= M || block_col >= N) return;

    const int tid = threadIdx.x;        // 0..127
    const int warp_id = tid >> 5;       // 0..3
    const int lane = tid & 31;          // 0..31
    const int warp_m = warp_id >> 1;    // 0..1 (each owns 32 rows)
    const int warp_n = warp_id & 1;     // 0..1 (each owns 32 cols)

    const int group_id = lane >> 2;       // 0..7
    const int thread_in_group = lane & 3; // 0..3

    // Shared memory with +16 byte padding to avoid bank conflicts
    __shared__ int8_t As[BM][BK + 16];
    __shared__ int8_t Bs[BK][BN + 16];

    // 2x4 MMA tiles per warp, 4 int32 accumulators per MMA tile
    int32_t acc[2][4][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 4; ++n)
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                acc[m][n][c] = 0;

    // Precompute global load coordinates for this thread:
    // A tile is 64x32 = 2048 bytes = 128 int4 loads (1 int4 per thread)
    const int a_load_row = tid >> 1;        // 0..63
    const int a_load_col = (tid & 1) * 16;  // 0 or 16

    // B tile is 32x64 = 2048 bytes = 128 int4 loads (1 int4 per thread)
    const int b_load_row = tid >> 2;        // 0..31
    const int b_load_col = (tid & 3) * 16;  // 0, 16, 32, 48

    for (size_t k_base = 0; k_base < K; k_base += BK) {
        // 128-bit vectorized global -> shared loads
        *reinterpret_cast<int4*>(&As[a_load_row][a_load_col]) =
            *reinterpret_cast<const int4*>(&A[(block_row + a_load_row) * K + (k_base + a_load_col)]);

        *reinterpret_cast<int4*>(&Bs[b_load_row][b_load_col]) =
            *reinterpret_cast<const int4*>(&B[(k_base + b_load_row) * N + (block_col + b_load_col)]);

        __syncthreads();

        const int k_off0 = thread_in_group * 4;
        const int k_off1 = thread_in_group * 4 + 16;

        // Load 2 A-fragments (covering 32 rows of this warp) into registers
        uint32_t a_frag[2][4];
        #pragma unroll
        for (int m_tile = 0; m_tile < 2; ++m_tile) {
            int r_base = warp_m * 32 + m_tile * 16;
            a_frag[m_tile][0] = *reinterpret_cast<const uint32_t*>(&As[r_base + group_id][k_off0]);
            a_frag[m_tile][1] = *reinterpret_cast<const uint32_t*>(&As[r_base + group_id + 8][k_off0]);
            a_frag[m_tile][2] = *reinterpret_cast<const uint32_t*>(&As[r_base + group_id][k_off1]);
            a_frag[m_tile][3] = *reinterpret_cast<const uint32_t*>(&As[r_base + group_id + 8][k_off1]);
        }

        // Load 4 B-fragments (covering 32 cols of this warp) into registers
        uint32_t b_frag[4][2];
        #pragma unroll
        for (int n_tile = 0; n_tile < 4; ++n_tile) {
            int c = warp_n * 32 + n_tile * 8 + group_id;
            b_frag[n_tile][0] = (static_cast<uint8_t>(Bs[k_off0 + 0][c]))       |
                                (static_cast<uint8_t>(Bs[k_off0 + 1][c]) << 8)  |
                                (static_cast<uint8_t>(Bs[k_off0 + 2][c]) << 16) |
                                (static_cast<uint8_t>(Bs[k_off0 + 3][c]) << 24);
            b_frag[n_tile][1] = (static_cast<uint8_t>(Bs[k_off1 + 0][c]))       |
                                (static_cast<uint8_t>(Bs[k_off1 + 1][c]) << 8)  |
                                (static_cast<uint8_t>(Bs[k_off1 + 2][c]) << 16) |
                                (static_cast<uint8_t>(Bs[k_off1 + 3][c]) << 24);
        }

        // Execute 2x4 = 8 Tensor Core MMA instructions reusing the loaded fragments
        #pragma unroll
        for (int m_tile = 0; m_tile < 2; ++m_tile) {
            #pragma unroll
            for (int n_tile = 0; n_tile < 4; ++n_tile) {
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0, %1, %2, %3}, "
                    "{%4, %5, %6, %7}, "
                    "{%8, %9}, "
                    "{%0, %1, %2, %3};"
                    : "+r"(acc[m_tile][n_tile][0]),
                      "+r"(acc[m_tile][n_tile][1]),
                      "+r"(acc[m_tile][n_tile][2]),
                      "+r"(acc[m_tile][n_tile][3])
                    : "r"(a_frag[m_tile][0]), "r"(a_frag[m_tile][1]),
                      "r"(a_frag[m_tile][2]), "r"(a_frag[m_tile][3]),
                      "r"(b_frag[n_tile][0]), "r"(b_frag[n_tile][1])
                );
            }
        }

        __syncthreads();
    }

    // Apply algebraic zero-point correction and store FP32 output
    const int32_t zp_const = static_cast<int32_t>(K) * zp_a * zp_b;

    #pragma unroll
    for (int m_tile = 0; m_tile < 2; ++m_tile) {
        const size_t r0 = block_row + warp_m * 32 + m_tile * 16 + group_id;
        const size_t r1 = r0 + 8;
        const int32_t rsum0 = row_sum_a[r0];
        const int32_t rsum1 = row_sum_a[r1];

        #pragma unroll
        for (int n_tile = 0; n_tile < 4; ++n_tile) {
            const size_t c0 = block_col + warp_n * 32 + n_tile * 8 + thread_in_group * 2;
            const size_t c1 = c0 + 1;
            const int32_t csum0 = col_sum_b[c0];
            const int32_t csum1 = col_sum_b[c1];

            C[r0 * N + c0] = static_cast<float>(acc[m_tile][n_tile][0] - zp_b * rsum0 - zp_a * csum0 + zp_const) * combined_scale;
            C[r0 * N + c1] = static_cast<float>(acc[m_tile][n_tile][1] - zp_b * rsum0 - zp_a * csum1 + zp_const) * combined_scale;
            C[r1 * N + c0] = static_cast<float>(acc[m_tile][n_tile][2] - zp_b * rsum1 - zp_a * csum0 + zp_const) * combined_scale;
            C[r1 * N + c1] = static_cast<float>(acc[m_tile][n_tile][3] - zp_b * rsum1 - zp_a * csum1 + zp_const) * combined_scale;
        }
    }
#endif
}

inline void launch_ptx_mma_block_tiled_int8_gemm(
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
    dim3 block(128); // 4 warps per block (2x2 warp tile)
    dim3 grid(
        static_cast<unsigned int>(N / 64),
        static_cast<unsigned int>(M / 64)
    );
    ptx_mma_block_tiled_int8_gemm_kernel<<<grid, block, 0, stream>>>(
        d_A, d_B, d_C, d_row_sum_a, d_col_sum_b, M, N, K, scale_a * scale_b, zp_a, zp_b
    );
}

} // namespace gemm
} // namespace quant_lab
