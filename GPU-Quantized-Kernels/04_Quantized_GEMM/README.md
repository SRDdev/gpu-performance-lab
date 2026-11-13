# 04 — Quantized GEMM

Status: **planned**; no implementation is included yet.

## Purpose and objectives

This section will connect quantized representation to matrix multiplication and make the cost of scale and zero-point correction explicit.

## Planned concepts

- INT8 GEMM and the relationship between integer dot products and FP32 results.
- Zero-point correction terms and accumulator domains.
- Per-row, per-column, and per-tensor scaling.
- Fused dequantization and output requantization.
- Correctness against a high-precision CPU GEMM.

## Planned implementations

Naive and tiled educational kernels with shape tests and benchmark tables. No GEMM implementation is part of this milestone.
