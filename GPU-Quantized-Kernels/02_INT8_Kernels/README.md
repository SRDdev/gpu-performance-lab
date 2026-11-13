# 02 — INT8 GPU Kernels

Status: **planned**; no implementation is included yet.

## Purpose and objectives

This section will move from representing one quantized value to performing integer arithmetic in CUDA. It will trace signed INT8 loads, widening conversions, integer products, accumulator width, post-accumulation scaling, and conversion back to FP32 or INT8.

## Planned concepts

- INT8 multiplication and INT32 accumulation.
- Overflow reasoning and accumulator bounds.
- Per-tensor and per-channel scales.
- Requantization, saturation, and conversion.
- A simple INT8 dot product and an educational INT8 GEMM.

## Planned implementations

Independent CUDA kernels, CPU references, correctness tests with adversarial ranges, and CUDA-event benchmarks. This section will not be implemented in the current session.
