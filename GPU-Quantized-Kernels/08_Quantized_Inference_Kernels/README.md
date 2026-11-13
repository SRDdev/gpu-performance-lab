# 08 — Quantized Inference Kernels

Status: **planned**; no implementation is included yet.

## Purpose and objectives

This section will place the lower-level operations in realistic language-model inference paths.

## Planned concepts

- Quantized linear layers and matrix-vector multiplication.
- GPTQ, AWQ, and GGUF storage conventions.
- Prefill versus decode behavior.
- Quantized KV-cache layouts and dequantization.
- Group sizes, metadata, and model-format interoperability.

## Planned implementations

Small standalone inference-oriented kernels with format-specific references. No model-format or inference kernel is implemented here.
