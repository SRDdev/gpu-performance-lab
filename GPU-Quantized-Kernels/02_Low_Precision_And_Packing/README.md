# 02 — Low-Precision Formats, Memory Engineering, and the Bottleneck Trap

Status: **implemented** (source, tests, and benchmarks complete).

## Purpose

This section explores what happens when quantization leaves the idealized realm of 8-bit integers and enters **sub-byte packing (INT4 and INT2)** and **weight-only inference (W4A16)**.

A common assumption among GPU practitioners is:
> *"Compressing FP16 weights to INT4 cuts storage by 4×, so our memory-bound kernel will immediately run 4× faster."*

In reality, naive sub-byte quantization often runs **slower** than the unquantized baseline. This guide breaks down the hardware mechanics of low-precision packing, uncovers the memory bottleneck trap, and implements the in-register fused solution.

---

## 1. Learning Objectives

- Understand the representation of signed sub-byte integers (two's-complement INT4 and INT2) and why naive bit-masking corrupts negative numbers.
- Implement branchless sign-extension using arithmetic bit-shifts.
- Discover why global memory cannot address nibbles directly, necessitating multi-element word packing (`uint8_t`, `uint32_t`, and `uint4`).
- Measure the **Memory Bottleneck Trap**: prove how two-pass unfused dequantization causes a DRAM traffic explosion that erases quantization speedups.
- Build the production solution: **Fused Vectorized In-Register Dequantization** using 128-bit (`uint4`) memory loads and register-level bit unpacking.

---

## 2. Representation & The Sub-Byte Mechanics

### 2.1 The Two's-Complement Trap: Why `val & 0x0F` Fails
In two's-complement arithmetic:
- Signed 4-bit integer (INT4) range: `[-8, 7]`
- Signed 2-bit integer (INT2) range: `[-2, 1]`

Consider the number `-1`. In 4-bit two's-complement binary, `-1` is `0b1111` (`0xF`).
If you unpack this nibble using standard unsigned masking:
```cpp
uint8_t raw_nibble = packed_byte & 0x0F; // 0x0F = 15
int8_t bad_val = static_cast<int8_t>(raw_nibble); // Evaluates to +15!
```
Instead of `-1`, the kernel computes with `+15`, producing catastrophic numerical error.

### 2.2 The Branchless Solution: Sign Extension
To properly interpret bit 3 as the sign bit, we cast to signed 8-bit, shift left by 4 to align the sign bit with bit 7, and perform an **arithmetic right shift** by 4:
```cpp
__device__ __forceinline__ int8_t device_sign_extend_int4(uint8_t nibble) {
    int8_t val = static_cast<int8_t>(nibble << 4);
    return static_cast<int8_t>(val >> 4); // Arithmetic shift propagates sign bit
}
```
If `nibble` is `0b1111` (`-1`):
1. `val << 4` yields `0b11110000` (`-16`).
2. `val >> 4` arithmetically shifts, copying the `1` into the upper nibble: `0b11111111` (`-1` in `int8_t`).

---

## 3. The Memory Bottleneck Experiment

In LLM autoregressive decoding (batch size = 1), matrix-vector multiplication (GEMV) is strictly **memory bandwidth bound** ($FLOPs / Byte < 1$). The GPU compute cores spend most of their time waiting for weights to arrive from DRAM.

We implement 4 contrasting kernels in [`src/weight_only_kernels.cu`](src/weight_only_kernels.cu) to study this behavior:

```mermaid
flowchart TD
    subgraph Traps ["Bottlenecks & Traps"]
        A["1. Baseline FP32 GEMV<br/>(Reads 4.0 Bytes / Weight from DRAM)"]
        B["2. Trap 1: Two-Pass Unfused Dequant<br/>Pass 1: Reads INT4 -> Writes FP32 to DRAM (4.5 B)<br/>Pass 2: Reads FP32 from DRAM (4.0 B)<br/><b>Total: 8.5 Bytes / Weight!</b>"]
        C["3. Trap 2: Scalar Byte-by-Byte<br/>(Narrow memory transactions & ALU instruction stalls)"]
    end

    subgraph Solution ["The Production Solution"]
        D["4. Fused Vectorized uint4 Streaming<br/>- 128-bit loads (32 weights per instruction)<br/>- Register-only unpack & fused MAC<br/><b>Total: 0.5 Bytes / Weight from DRAM!</b>"]
    end

    Traps -.->|"Architectural Fix"| Solution
```

### Why Unfused Dequantization Destroys Performance
When a runtime executes:
1. `dequantize_kernel<<<...>>>(int4_weights, temp_fp32_weights);`
2. `gemv_kernel<<<...>>>(temp_fp32_weights, activations, output);`

The GPU must:
- Read 0.5 bytes of INT4 weights from DRAM.
- Write 4.0 bytes of uncompressed FP32 weights back to DRAM.
- Read 4.0 bytes of FP32 weights back into the GEMV kernel.

**Net DRAM traffic: 8.5 bytes per element** — more than **double** the traffic of running in pure FP32! Quantization in this manner makes the kernel slower, not faster.

### The Solution: 128-Bit In-Register Vectorization
The optimal kernel (`launch_gemv_w4a16_fused_vectorized`):
1. Uses `uint4` (128-bit) vector loads: each thread fetches 16 bytes = 32 packed INT4 weights in a single load instruction.
2. The entire 32-thread warp fetches $32 \times 16 = 512$ contiguous bytes per transaction, achieving 100% memory bus saturation.
3. Nibbles are unpacked in registers via fast bit-shifts.
4. Scale multiplication and accumulation occur immediately in registers with zero intermediate DRAM traffic.

---

## 4. Source Code Architecture

Each kernel lives in its own dedicated `.cuh` file following the repository's kernel-engineering style:

```text
02_Low_Precision_And_Packing/
├── kernels/
│   ├── packing_common.cuh             # Shared device helpers (sign extension, clamps)
│   ├── 01_pack_int4.cuh               # INT8 -> INT4 pack
│   ├── 02_unpack_int4_scalar.cuh      # INT4 -> INT8 scalar unpack
│   ├── 03_unpack_int4_vectorized.cuh  # INT4 -> INT8 vectorized uint32 unpack
│   ├── 04_pack_unpack_int2.cuh        # INT2 pack and unpack
│   ├── 05_int8_dot_product_dp4a.cuh   # INT8 __dp4a SIMD dot product
│   ├── 06_gemv_fp32_baseline.cuh      # Baseline FP32 memory-bound GEMV
│   ├── 07_gemv_w4a16_unfused.cuh      # Memory Trap 1: Two-pass unfused dequant
│   ├── 08_gemv_w4a16_scalar.cuh       # Memory Trap 2: Scalar byte-by-byte
│   ├── 09_gemv_w4a16_fused_vectorized.cuh # Solution: Fused vectorized uint4
│   └── packing_kernels.cuh            # Aggregator header
├── src/
│   └── packing_reference.hpp          # CPU bit-exact pack, unpack, sign-ext, W4A16 reference
├── tests/
│   └── packing_tests.cu               # Full verification suite
└── benchmarks/
    └── packing_benchmark.cu           # Benchmark suite (DRAM GB/s, latency, speedup)
```

---

## 5. How to Build & Run

### Building the Test Suite
```bash
nvcc -O3 -std=c++17 -arch=sm_86 tests/packing_tests.cu -o packing_tests.exe
./packing_tests.exe
```

### Building & Running the Benchmark
```bash
nvcc -O3 -std=c++17 -arch=sm_86 benchmarks/packing_benchmark.cu -o packing_benchmark.exe

# Usage: ./packing_benchmark.exe [M] [K]
./packing_benchmark.exe 4096 4096
```

---

## 6. Verification & Measured Hardware Baselines

All kernels validate against exact CPU references in `packing_tests.cu`:
- Sign-extension matches bit-exact two's-complement ranges.
- Packing and unpacking match CPU references for power-of-two and odd non-multiple sizes (e.g. `100,003`).
- All 3 W4A16 GEMV kernel variants produce numerical results identical to the CPU reference.

### Measured Results on NVIDIA GeForce RTX 3060 Laptop GPU (Compute 8.6, CUDA 13.4)

#### Standalone INT4 Pack & Unpack Bandwidth ($N = 16,777,216$ elements):
| Operation | Average Kernel Time | Achieved Bandwidth |
|---|---:|---:|
| INT4 Pack (`INT8` $\to$ `INT4`) | 0.1375 ms | 183.03 GB/s |
| INT4 Unpack (`INT4` $\to$ `INT8` Scalar) | 0.1360 ms | 184.98 GB/s |
| INT4 Unpack (`INT4` $\to$ `INT8` Vectorized `uint32`) | 0.1234 ms | **203.90 GB/s** |

#### The Memory Bottleneck Experiment ($M = 4096, K = 4096$, 10 warmup, 100 iterations):
| Kernel Implementation | Latency (ms) | Effective Throughput | Speedup vs FP32 Baseline |
|---|---:|---:|---:|
| **1. Baseline FP32 GEMV** (Memory Bound) | 0.2089 ms | 321.36 GB/s | 1.00x |
| **2. Trap 1: Two-Pass Unfused Dequant** | 0.5766 ms | 247.31 GB/s | **0.36x (2.75x SLOWER!)** |
| **3. Trap 2: Scalar Byte-by-Byte** | 0.2987 ms | 28.20 GB/s | **0.70x (1.43x SLOWER!)** |
| **4. Solution: Fused Vectorized `uint4`** | **0.0861 ms** | **97.79 GB/s** | **2.43x SPEEDUP** 🚀 |

### Why This Matters for GPU Performance Engineering
1. **The Unfused Trap Confirmed**: Writing unpacked weights back to DRAM consumes **8.5 bytes/element** of DRAM traffic instead of the original 4.0 bytes, slowing the kernel down by **2.75x**.
2. **The Vectorized Solution Validated**: By loading weights in 128-bit `uint4` chunks (32 weights per instruction) and unpacking in registers with vectorized `float4` activations, memory traffic drops to just **0.5 bytes/element**, unlocking a **2.43x end-to-end speedup**!

