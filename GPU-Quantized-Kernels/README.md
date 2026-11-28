# GPU Kernel Engineering for Quantized Models

This learning track focuses on what GPU kernels do with quantized neural-network data: represent it, pack it, load it, convert it, multiply it, accumulate it, and store it. It is not a general machine-learning quantization course. The track assumes prior CUDA fundamentals and GEMM optimization experience.

## Series Roadmap

1. [01 — Quantization Fundamentals](01_Quantization_Fundamentals/README.md) — **implemented / published**. Representations, affine/symmetric mappings, rounding, saturation, dequantization, validation, and baseline timing.
2. [02 — Low-Precision Formats and Memory Engineering](02_Low_Precision_And_Packing/README.md) — **planned**. INT8 arithmetic, sub-byte INT4/INT2 packing/unpacking, bit manipulation, and weight-only (W8A16/W4A16) layouts with fused dequantization.
3. [03 — Quantized GEMM and Tensor Cores](03_Quantized_GEMM_And_Tensor_Cores/README.md) — **planned**. INT8 GEMM, zero-point correction arithmetic, accumulator width, Tensor Core hardware architecture, and PTX/WMMA sub-byte matrix instructions.
4. [04 — Quantized Inference, Optimization, and Profiling](04_Quantized_Inference_And_Profiling/README.md) — **planned**. Quantized linear layers, GEMV decode paths, KV-cache quantization, memory coalescing/tiling optimizations, and deep Nsight Compute (NCU) / Nsight Systems (NSYS) profiling.

The 4-part progression follows the complete lifecycle of quantized kernels: first understanding fundamental values and mappings, then memory packing and sub-byte representations, progressing to matrix multiplication and Tensor Cores, and finally deploying, optimizing, and profiling realistic LLM inference workloads.
