# 07 — Tensor Cores and GPU Hardware

Status: **planned**; no implementation is included yet.

## Purpose and objectives

This section will relate quantized arithmetic to the actual execution resources of an NVIDIA GPU, with explicit attention to what is available on compute capability 8.6.

## Planned concepts

- CUDA cores versus Tensor Cores.
- Supported FP16, BF16, TF32, INT8, and other instruction paths.
- PTX versus generated SASS and architecture-specific constraints.
- WMMA and lower-level matrix instruction interfaces.
- Portability across GPU generations.

## Planned implementations

Small hardware-oriented experiments and disassembly/profiling notes. No newer-GPU assumption will be introduced into Section 01.
