# 05 — Weight-Only Quantization

Status: **planned**; no implementation is included yet.

## Purpose and objectives

This section will study inference paths where weights are stored in reduced precision while activations remain FP16 or FP32.

## Planned concepts

- W8A16 and W4A16 dataflow.
- Group-wise scales and zero-points.
- Dequantizing weights just in time for a matrix operation.
- Layout choices for linear layers and decode workloads.
- Accuracy and bandwidth trade-offs.

## Planned implementations

Reference and fused weight-dequantization kernels with controlled comparisons. GPTQ and AWQ integration is reserved for Section 08.
