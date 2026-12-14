# Quantized Inference, Operator Fusion, and Profiling with Nsight

*GPU Kernel Engineering · Part 04 (Series Finale)*

Across Parts 01–03, we built the core pieces of quantized GPU computing:
- **Part 01:** Mapping FP32 values to INT8 codes, rounding, clamping, and CPU/GPU validation.
- **Part 02:** Packing sub-byte INT4/INT2 values, branchless sign extension, `__dp4a`, and why unfused dequantization creates a memory bottleneck.
- **Part 03:** Quantized INT8 GEMM, algebraic zero-point correction, and scaling from CUDA Cores (`0.75 TOPS`) to block+warp-tiled Tensor Cores (`28.14 TOPS`).

In this final installment, we put those pieces into **two real LLM decode workloads** (`batch_size = 1`) on an RTX 3060 Laptop GPU, and use **NVIDIA Nsight Systems (`nsys`)** and **NVIDIA Nsight Compute (`ncu`)** to see what actually happens on the hardware:

1. **W4 Linear + SiLU (`M=4096, K=4096, group=128`):** Fusing dequantization, GEMV, and SiLU cuts kernel launches by 3× and delivers a **4.52× speedup** (`0.4950 ms → 0.1095 ms`).
2. **INT8 KV-Cache Decode Attention (`32 heads, seq_len=2048, head_dim=128`):** Compressing the KV-cache by 4× initially gives only a **1.09× speedup**. `ncu` reveals why—**8.90% occupancy**—and fixing it with **Split-K (FlashDecoding)** jumps occupancy to **76.23%** and unlocks a **4.29× speedup** (`0.7544 ms → 0.1757 ms`).

---

## 1. Workload 1: Operator Fusion (`W4 + GEMV + SiLU`)

In an LLM MLP block during single-token decode, a linear projection `W * x` is immediately followed by an element-wise activation like `SiLU(v) = v / (1 + exp(-v))`.

### The Unfused Pipeline (3 Kernels)
A naive implementation runs three separate kernels:
1. `01_unfused_w4_dequant.cuh` — reads `8 MB` of packed INT4 weights, writes `64 MB` of FP32 weights to DRAM.
2. `02_gemv_fp32.cuh` — reads those `64 MB` of FP32 weights back from DRAM, computes `W * x` using `float4` loads, writes `y` (`4096` floats) to DRAM.
3. `03_silu_fp32.cuh` — reads `y` from DRAM, applies `SiLU`, writes `y` back to DRAM.

### The Fused Kernel (`04_fused_w4_gemv_silu.cuh`)
Instead of materializing `64 MB` of temporary FP32 weights in DRAM, we fuse all three steps into one kernel:
- Each thread loads `uint4` (`16 bytes = 32 INT4 weights`) and `float4` activations.
- Unpacks and scales in registers, reduces across the warp with `__shfl_down_sync`, and computes `sum / (1.0f + expf(-sum))` in `lane 0`'s register before writing `y[row]` once.

### What Nsight Systems (`nsys`) Shows

Profiling `110` iterations (10 warmup + 100 timed) with `nsys profile --stats=true`:

| Pipeline | `cudaLaunchKernel` calls | Kernel breakdown (avg per call) | Total GPU time / step |
|---|---|---|---|
| **Unfused** | 330 | `unfused_w4_dequant` (`282.4 µs`) + `gemv_fp32` (`208.3 µs`) + `silu_fp32` (`2.0 µs`) | **492.7 µs** |
| **Fused** | 110 | `fused_w4_gemv_silu` (`107.0 µs`) | **107.0 µs (4.60×)** |

`nsys` makes the win obvious: 330 kernel launches drop to 110, CPU launch overhead drops from `3.22 ms` to `1.74 ms`, and the `282.4 µs` DRAM round-trip disappears completely.

![Nsight Systems Unfused Timeline](assets/nsys_unfused.png)
*Unfused: 3 separate kernels (`unfused_w4_dequant` + `gemv_fp32` + `silu_fp32`) — only 2 iterations fit in ~1 ms.*

![Nsight Systems Fused Timeline](assets/nsys_fused.png)
*Fused: 1 kernel (`fused_w4_gemv_silu`) — 10 full iterations fit in the same ~1 ms window.*

---

## 2. Workload 2: Quantized KV-Cache Decode Attention

During decode, attention reads the entire past `K` and `V` cache for every new token. For `32 heads`, `seq_len = 2048`, and `head_dim = 128`:
- **FP32 KV-Cache:** `32 MB` (`K`) + `32 MB` (`V`) = **`64 MB`** per token.
- **INT8 KV-Cache:** `8 MB` (`K`) + `8 MB` (`V`) + `0.5 MB` scales = **`16.5 MB`** per token (**4× smaller**).

We implemented online-softmax decode attention for both (`05_kv_cache_attn_fp32.cuh` and `06_kv_cache_attn_int8.cuh`), launching 1 block (`128` threads) per head (`32` blocks total) and dequantizing `K` and `V` in registers.

### The Surprise: Only 1.09× Speedup

| Kernel | Latency | Effective Bandwidth | Speedup |
|---|---|---|---|
| 1. FP32 KV-Cache Attention | 0.7544 ms | 88.96 GB/s | 1.00× |
| 2. INT8 KV-Cache Attention | 0.6948 ms | 24.90 GB/s | **1.09×** |

Cutting memory traffic by 4× barely moved the needle. Why?

### Diagnosing with Nsight Compute (`ncu`)

Running `ncu` on `kv_decode_attn_int8_kernel`:

```cmd
ncu --metrics gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct --launch-skip 10 --launch-count 2 .\inference_benchmark.exe kv_int8
```

| Metric | Measured Value | Diagnosis |
|---|---|---|
| `sm__warps_active` (Occupancy) | **8.90%** | Only 32 blocks × 4 warps across 28 SMs |
| `gpu__dram_throughput` | **6.16%** | Memory bus is almost completely idle |
| `sm__throughput` | **18.48%** | Compute units are mostly idle |
| `stalled_long_scoreboard` | **45.19%** | Warps stall waiting on DRAM with no other warps to hide latency |
| `stalled_barrier` | **8.87%** | Stalled on 4,096 `__syncthreads()` barriers (`2 × 2048` tokens) |

The kernel wasn't memory-bound—it was **starved of parallelism**. With only 32 blocks, each SM had ~1 block (4 warps) doing a 2,048-step serial loop.

You can also inspect the **Source** tab in Nsight Compute to view the generated **SASS / PTX** instructions alongside live registers and per-instruction stall sampling—useful when you want to see which exact instruction is stalling or consuming registers:

![Nsight Compute Source SASS View](assets/ncu_source_sass.png)

---

## 3. Fixing Occupancy: Split-K (FlashDecoding)

To expose enough parallelism for the GPU, `07_kv_cache_attn_int8_splitk.cuh` splits `seq_len = 2048` across `16` blocks per head (`num_splits = 16`):
1. **Phase 1 (`16 × 32 = 512` blocks):** Each block processes `128` tokens and writes its partial `(m_max, l_sum, acc_o)` to a small workspace.
2. **Phase 2 (`32` blocks):** Merges the 16 partial softmax states per head into the final output `O`.

### Before vs. After in `ncu`

| Metric | `kv_int8` (32 blocks) | `kv_int8_splitk` (512 blocks) |
|---|---|---|
| `sm__warps_active` (Occupancy) | 8.90% | **76.23%** |
| `sm__throughput` | 18.48% | **72.08%** |
| `gpu__dram_throughput` | 6.16% | **24.18%** |
| Latency | 0.6948 ms | **0.1757 ms** |
| **Speedup vs. FP32** | 1.09× | **4.29×** |

---

## 4. Full Benchmark Summary (RTX 3060 Laptop GPU)

| Workload | Implementation | Latency | Effective GB/s | Speedup |
|---|---|---|---|---|
| W4 Linear + SiLU (`4096×4096`) | Unfused (3 kernels) | 0.4950 ms | 288.24 GB/s | 1.00× |
| W4 Linear + SiLU (`4096×4096`) | **Fused (`uint4` + `float4` + SiLU)** | **0.1095 ms** | 81.68 GB/s | **4.52×** |
| KV-Cache Attn (`32×2048×128`) | FP32 KV-Cache | 0.7544 ms | 88.96 GB/s | 1.00× |
| KV-Cache Attn (`32×2048×128`) | INT8 KV-Cache (1 block/head) | 0.6948 ms | 24.90 GB/s | 1.09× |
| KV-Cache Attn (`32×2048×128`) | **INT8 KV-Cache (Split-K=16)** | **0.1757 ms** | 98.50 GB/s | **4.29×** |

---

## Series Conclusion

Across these four parts, one theme repeats at every level of the stack: **quantization only delivers hardware speedups when the kernel matches the hardware's memory and execution model.**

- **Part 01:** Exact numerical rules (`scale`, `zero_point`, rounding, clamping) and CPU/GPU validation.
- **Part 02:** Sub-byte packing, sign extension, and why unfused dequantization makes kernels slower.
- **Part 03:** Algebraic zero-point correction and block+warp tiling to unlock Tensor Core `mma` throughput (`28.14 TOPS`).
- **Part 04:** Operator fusion (`4.52×`) and using `nsys` + `ncu` to diagnose low occupancy (`8.90% → 76.23%`) and unlock `4.29×` faster INT8 KV-cache attention.

**Explore the full series on GitHub:** [SRDdev/gpu-performance-lab/GPU-Quantized-Kernels](https://github.com/SRDdev/gpu-performance-lab/tree/master/GPU-Quantized-Kernels)
