# 03 — Quantized GEMM and Tensor Cores

Status: **planned**; no implementation is included yet.

## Purpose and Objectives

This section connects quantized representation to full matrix multiplication and modern NVIDIA GPU hardware accelerators. It details the algebraic corrections necessary when multiplying quantized matrices, maps computation onto both CUDA Core and Tensor Core hardware pipelines, and demonstrates low-level PTX/WMMA sub-byte matrix instructions.

## Planned Concepts

- **Quantized GEMM Mathematics:**
  - INT8 GEMM formulation and integer dot products.
  - Zero-point correction terms ($A \times Z_B$, $Z_A \times B$, $Z_A \times Z_B$) and accumulator domains.
  - Per-row, per-column, and per-tensor scaling factors.
  - Output requantization and fused dequantization back to floating point (FP32/FP16).
- **GPU Hardware and Tensor Core Architecture:**
  - Execution paths: CUDA Cores vs. Tensor Cores (MMA pipelines).
  - Precision formats and instruction paths across architectures (FP16, BF16, TF32, INT8, INT4).
  - PTX instructions and generated SASS assembly inspection (`mma.sync.aligned.m16n8k32.row.col`).
  - WMMA and Warp-Level Matrix Multiply-Accumulate interfaces.
  - Fragment packing, register layout requirements, and architectural portability.

## Planned Implementations

- Naive and shared-memory-tiled educational INT8 GEMM kernels with zero-point correction.
- Tensor Core GEMM variants using WMMA and direct PTX `mma` instructions.
- Correctness test suite validating against high-precision CPU reference GEMM.
- Roofline and throughput benchmarks comparing CUDA core vs. Tensor Core implementations across various matrix dimensions.
