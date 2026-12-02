#pragma once

#include "01_naive_int8_gemm.cuh"
#include "02_tiled_int8_gemm_dp4a.cuh"
#include "03_wmma_int8_gemm.cuh"
#include "04_ptx_mma_int8_gemm.cuh"
#include "05_ptx_mma_block_tiled_int8_gemm.cuh"
