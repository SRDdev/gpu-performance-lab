# 04 — Quantized Inference, Optimization, and Profiling

Status: **planned**; no implementation is included yet.

## Purpose and Objectives

This final section integrates quantized kernels into end-to-end language model inference workflows, applies systematic GPU performance optimization techniques, and establishes a disciplined profiling methodology using NVIDIA Nsight tools.

## Planned Concepts

- **Quantized Inference Workloads:**
  - Quantized linear layers and matrix-vector multiplication (GEMV) for LLM decode stages.
  - Formats and storage conventions in real-world inference engines (GPTQ, AWQ, GGUF).
  - Quantized KV-cache layouts, memory compression, and on-the-fly dequantization.
  - Prefill (compute-bound) vs. Decode (memory-bound) workload behavior.
- **Quantized Kernel Optimization:**
  - Coalesced byte loading and vectorized memory transactions (`float4` / `int4`).
  - Shared-memory tiling, register tiling, and warp-level data mapping.
  - Mitigating conversion/unpacking instruction overhead and maximizing instruction-level parallelism (ILP).
  - Kernel fusion: fusing dequantization + GEMV/GEMM + activation functions + requantization.
  - Launch configurations, occupancy, and register pressure management.
- **Systematic Benchmarking & Profiling:**
  - Accuracy metrics alongside latency, throughput, and effective memory bandwidth.
  - In-depth **Nsight Compute (NCU)** analysis:
    - Speed-of-Light (SOL) memory vs. compute rooflines.
    - Warp scheduler stall reasons (scoreboard dependency, memory throttle, math pipe).
    - Register allocation, shared-memory bank conflicts, and cache hit rates.
  - **Nsight Systems (NSYS)** timeline analysis:
    - Kernel execution duration, launch latency, and device-host synchronization overhead.
  - Rigorous benchmarking methodology: warmups, statistical repetitions, and avoiding cache bias.

## Planned Implementations

- Standalone inference-oriented kernels (GEMV decode, fused linear layer, quantized KV-cache load/store).
- Progressive kernel optimization variants with before-and-after performance metrics.
- Reusable benchmark scripts and reproducible NCU/NSYS profiling recipes.

## Nsight Systems Timeline

![Nsight Systems Unfused Timeline](assets/nsys_unfused.png)
*Unfused: 3 separate kernels (`unfused_w4_dequant` + `gemv_fp32` + `silu_fp32`) — only 2 iterations fit in ~1 ms.*

![Nsight Systems Fused Timeline](assets/nsys_fused.png)
*Fused: 1 kernel (`fused_w4_gemv_silu`) — 10 full iterations fit in the same ~1 ms window.*
