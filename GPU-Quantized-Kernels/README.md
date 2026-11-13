# GPU Kernel Engineering for Quantized Models

This learning track focuses on what GPU kernels do with quantized neural-network data: represent it, pack it, load it, convert it, multiply it, accumulate it, and store it. It is not a general machine-learning quantization course. The track assumes prior CUDA fundamentals and GEMM optimization experience.

## Roadmap

1. [01 — Quantization Fundamentals](01_Quantization_Fundamentals/README.md) — **implemented**. Representations, affine/symmetric mappings, rounding, saturation, dequantization, validation, and basic timing.
2. [02 — INT8 Kernels](02_INT8_Kernels/README.md) — **planned**. Integer multiplication, accumulation, scaling, conversion, and INT8 GEMM.
3. [03 — INT4 and INT2 Packing](03_INT4_INT2_Packing/README.md) — **planned**. Bit packing, unpacking, signed codes, bit manipulation, and low-bit layouts.
4. [04 — Quantized GEMM](04_Quantized_GEMM/README.md) — **planned**. INT8 GEMM, scaling, zero-point correction, and fused dequantization.
5. [05 — Weight-Only Quantization](05_Weight_Only_Quantization/README.md) — **planned**. W8A16, W4A16, group-wise scales, and fused weight dequantization.
6. [06 — Quantized Kernel Optimization](06_Quantized_Kernel_Optimization/README.md) — **planned**. Coalescing, vectorization, tiling, register/warp execution, and fusion.
7. [07 — Tensor Cores and GPU Hardware](07_Tensor_Core_And_Hardware/README.md) — **planned**. CUDA cores, Tensor Cores, precision formats, PTX, SASS, and architecture-specific instructions.
8. [08 — Quantized Inference Kernels](08_Quantized_Inference_Kernels/README.md) — **planned**. GPTQ, AWQ, GGUF, quantized linear layers, matrix-vector multiplication, and KV-cache quantization.
9. [09 — Benchmarking and Profiling](09_Benchmarking_And_Profiling/README.md) — **planned**. Accuracy, bandwidth, occupancy, register pressure, and Nsight analysis.

The progression is intentional: first understand one value and one byte, then arithmetic and packing, then matrix tiles, hardware instructions, inference workloads, and finally systematic performance analysis. Sections 02–09 are documentation and structure only in this milestone; no source code is claimed there.
