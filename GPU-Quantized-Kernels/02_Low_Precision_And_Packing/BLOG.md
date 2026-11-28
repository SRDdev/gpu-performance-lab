# GPU Kernel Engineering: From Bytes to Nibbles — INT4 Packing, Weight-Only Inference, and the Memory Bottleneck Trap

*By Shreyas ([GPU Performance Lab](https://github.com/SRDdev/gpu-performance-lab))*

![GPU Low-Precision Quantization Banner](assets/hero_banner.jpg)

---

## Introduction: The "Free 4× Speedup" Fallacy

In [Blog 01: Quantization Fundamentals](https://github.com/SRDdev/gpu-performance-lab/tree/master/GPU-Quantized-Kernels/01_Quantization_Fundamentals), we explored how single floating-point numbers are mapped into 8-bit integers and reconstructed back to floats. 

When engineers first learn about sub-byte quantization (such as 4-bit weights used in LLM inference like AWQ, GPTQ, or GGUF), the theoretical math sounds irresistible:
> *"A 16-bit float takes 2 bytes. A 4-bit integer takes 0.5 bytes. Compressing weights to INT4 cuts memory traffic by 4×, so our memory-bound LLM decode kernels will automatically run 4× faster!"*

Then you compile your first INT4 dequantization kernel, run the benchmark, and reality hits: **your INT4 kernel is 2.7× SLOWER than the uncompressed FP32 baseline.**

Why does this happen? How can cutting data size in half or fourth actually stall a modern GPU?

In this post, we will:
1. Understand the hardware reality of sub-byte numbers: **Two's-complement signed INT4/INT2** and the **sign-extension trap**.
2. Uncover the **Memory Bottleneck Trap**: prove why naive unfused dequantization causes a DRAM traffic explosion.
3. Build the production solution: **Fused Vectorized In-Register Dequantization** using 128-bit (`uint4`) memory transactions.
4. Benchmark the implementations on an **NVIDIA GeForce RTX 3060 Laptop GPU**, demonstrating how we went from a **0.36× slowdown** to a **2.64× speedup**.
5. Profile the kernels using **NVIDIA Nsight Compute (NCU)** to verify memory rooflines and warp stall behavior.

---

## 1. The Sub-Byte Mechanics: Representing INT4 on Hardware

Modern NVIDIA GPUs have byte-addressable memory. Global memory has no concept of a "4-bit pointer" or a "2-bit address". The smallest addressable unit in hardware is 8 bits (1 byte), and the most efficient memory transaction is 128 bits (16 bytes).

To store INT4, we must pack two 4-bit nibbles into a single `uint8_t`:
- **Low nibble (bits 0–3):** Element $2i$
- **High nibble (bits 4–7):** Element $2i + 1$

```text
       Byte in Memory (uint8_t)
┌───┬───┬───┬───┬───┬───┬───┬───┐
│ 7 │ 6 │ 5 │ 4 │ 3 │ 2 │ 1 │ 0 │
└───┴───┴───┴───┴───┴───┴───┴───┘
└──────┬──────┘ └──────┬──────┘
   High Nibble     Low Nibble
  (Element 2i+1)  (Element 2i)
```

### The Two's-Complement Trap: Why `val & 0x0F` Destroys Accuracy

In signed 4-bit two's-complement arithmetic, the range is $[-8, 7]$:
- `0b0111` $= +7$
- `0b0000` $= 0$
- `0b1111` $= -1$
- `0b1000` $= -8$

Bit 3 is the sign bit. If you attempt to unpack a nibble using typical masking:
```cpp
// ❌ THE BUG:
uint8_t nibble = byte_val & 0x0F;
int8_t signed_val = static_cast<int8_t>(nibble);
```
If the original signed INT4 was `-1` (`0b1111`), `byte_val & 0x0F` evaluates to unsigned `15`. Casting to `int8_t` produces `+15`, NOT `-1`! Your kernel silently computes with positive 15 instead of negative 1, completely breaking model weights.

### The Branchless Solution: Sign Extension via Arithmetic Shift

To correctly sign-extend bit 3 to an 8-bit signed integer, we cast to signed `int8_t`, shift left by 4 (moving the sign bit to bit 7), and then perform an **arithmetic right shift** by 4:

```cpp
__host__ __device__ __forceinline__ int8_t sign_extend_int4(uint8_t nibble) {
    int8_t val = static_cast<int8_t>(nibble << 4);
    return static_cast<int8_t>(val >> 4); // Arithmetic shift propagates sign bit!
}
```

```text
Step 1: Input nibble = 0b1111 (-1)
Step 2: val << 4     = 0b11110000
Step 3: val >> 4     = 0b11111111 (0xFF = -1 in int8_t) -> Correct!
```
This is branchless, executed in 2 ALU cycles, and preserves exact two's-complement sign across $[-8, 7]$.

---

## 2. The Weight-Only Paradigm (W4A16)

During LLM generation (e.g. ChatGPT streaming tokens one by one with `batch_size = 1`), the computational workload is **Matrix-Vector Multiplication (GEMV)**:
$$y = W \times x$$
Where:
- $W \in \mathbb{R}^{M \times K}$ (the frozen neural network weights)
- $x \in \mathbb{R}^{K}$ (the single-token activation vector)

For every single token generated, the GPU must stream gigabytes of weight matrices across DRAM just to multiply them by a tiny vector of activations. The arithmetic intensity is less than 1 FLOP per byte: **the GPU compute units spend 90%+ of their time stalled waiting for DRAM bandwidth.**

In Weight-Only Quantization (W4A16):
- Weights $W$ are quantized to **INT4** with group-wise scaling (e.g., 1 FP16 scale per 128 weights).
- Activations $x$ remain in **FP16** or **FP32**.

---

## 3. The Memory Bottleneck Experiment: 4 Contrasting Kernels

To see why naive quantization fails and how to fix it, we implemented 4 contrasting kernels in our repository:

```mermaid
flowchart TD
    subgraph Bottleneck ["The Memory Bottleneck Scenarios"]
        A["1. Baseline FP32 GEMV<br/>(Streams 4.0 Bytes/weight from DRAM)"]
        B["2. Trap 1: Two-Pass Unfused Dequant<br/>Pass 1: Reads INT4 -> Writes FP32 to DRAM (4.5 B)<br/>Pass 2: Reads FP32 from DRAM into GEMV (4.0 B)<br/><b>Total: 8.5 Bytes/weight!</b>"]
        C["3. Trap 2: Scalar Byte-by-Byte<br/>(Narrow memory transactions & ALU instruction stalls)"]
    end

    subgraph Solution ["The Solution"]
        D["4. Fused Vectorized uint4 Streaming<br/>- 128-bit loads (32 weights per instruction)<br/>- Register-only bit unpack & fused MAC<br/><b>Total: 0.5 Bytes/weight from DRAM!</b>"]
    end

    Bottleneck -.->|"Optimization Progression"| Solution
```

### Kernel 1: Baseline FP32 GEMV
- Reads 4.0 bytes per weight from DRAM.
- Serves as the reference memory-bandwidth benchmark.

### Kernel 2: Trap 1 — Two-Pass Unfused Dequantization
Many deep learning frameworks or beginners implement quantization as two modular steps:
```cpp
// Pass 1: Dequantize INT4 weights in DRAM into a temporary FP32 DRAM buffer
dequantize_w4_to_fp32_kernel<<<...>>>(d_packed_w4, d_temp_fp32_weights);

// Pass 2: Standard GEMV on the temporary FP32 buffer
gemv_fp32_kernel<<<...>>>(d_temp_fp32_weights, d_activations, d_output);
```
**Why this creates a bottleneck:**
1. Pass 1 reads 0.5 bytes of INT4 weights per element from DRAM.
2. Pass 1 writes 4.0 bytes of FP32 weights back out to DRAM.
3. Pass 2 reads 4.0 bytes of FP32 weights back into the GEMV kernel.

**Total DRAM traffic = $0.5 + 4.0 + 4.0 = 8.5$ Bytes per element!**
You compressed your weights to save bandwidth, but roundtripping through DRAM caused a **2.1× increase in total memory traffic over uncompressed FP32**.

### Kernel 3: Trap 2 — Scalar Byte-by-Byte Unpack
In this kernel, we avoid writing to DRAM by dequantizing on the fly. However, each thread reads 1 byte at a time and sequentially extracts nibbles:
- Issuing narrow 8-bit memory instructions under-utilizes the 32-byte or 128-byte cache line granularity of NVIDIA's memory controllers.
- Threads spend heavy ALU instruction cycles on sequential masks and bit-shifts, stalling the warp scheduler.

### Kernel 4: The Production Solution — Fused Vectorized `uint4` (128-bit Loads)
This kernel combines three architectural optimizations:

1. **128-bit Vectorized Memory Transactions (`uint4`)**:
   Each thread loads a `uint4` (16 bytes = 32 packed INT4 weights) in a single instruction (`LDG.E.128`):
   ```cpp
   uint4 packed_vec = row_packed_u4[u4_idx];
   ```
   A 32-thread warp fetches $32 \times 16 = 512$ contiguous bytes per transaction, achieving 100% memory bus saturation.

2. **In-Register Unpacking**:
   Weights are unpacked directly inside GPU registers without touching shared memory or global memory.

3. **Vectorized `float4` Activations & Factorized Group Scales**:
   Activations are loaded using 128-bit `float4` transactions. Because group scaling is per-group (e.g. `group_size = 128`), we factor out scale multiplications across the 8-weight unrolled tile:
   ```cpp
   thread_sum += (static_cast<float>(w0) * act0.x +
                  static_cast<float>(w1) * act0.y +
                  ... +
                  static_cast<float>(w7) * act1.w) * s;
   ```

---

## 4. Benchmark Results on Real Hardware

We ran the benchmark suite on an **NVIDIA GeForce RTX 3060 Laptop GPU** (Compute Capability 8.6, 6GB VRAM, CUDA 13.4, 10 warmup runs, 100 timed iterations).

### Standalone INT4 Pack & Unpack Bandwidth ($N = 16,777,216$ elements)
| Operation | Average Kernel Time | Achieved Bandwidth |
|:---|---:|---:|
| INT4 Pack (`INT8` $\to$ `INT4`) | 0.1375 ms | 183.03 GB/s |
| INT4 Unpack (`INT4` $\to$ `INT8` Scalar) | 0.1360 ms | 184.98 GB/s |
| INT4 Unpack (`INT4` $\to$ `INT8` Vectorized `uint32`) | **0.1234 ms** | **203.90 GB/s** |

### The Memory Bottleneck Experiment Across Realistic LLM Matrix Sizes

#### Shape 1: Standard Attention Projection ($M=4096, K=4096$)
| Kernel Implementation | Latency (ms) | Effective Throughput | Speedup vs Baseline |
|:---|---:|---:|---:|
| 1. Baseline FP32 GEMV | 0.2089 ms | 321.36 GB/s | 1.00x |
| 2. Trap 1: Two-Pass Unfused Dequant | 0.5766 ms | 247.31 GB/s | **0.36x (2.75x SLOWER!)** |
| 3. Trap 2: Scalar Byte-by-Byte | 0.2987 ms | 28.20 GB/s | **0.70x (1.43x SLOWER!)** |
| 4. Solution: Fused Vectorized `uint4` | **0.0861 ms** | **97.79 GB/s** | **2.43x SPEEDUP** 🚀 |

#### Shape 2: LLaMA-7B/8B FFN / MLP Projection ($M=4096, K=11008$)
| Kernel Implementation | Latency (ms) | Effective Throughput | Speedup vs Baseline |
|:---|---:|---:|---:|
| 1. Baseline FP32 GEMV | 0.5504 ms | 327.78 GB/s | 1.00x |
| 2. Trap 1: Two-Pass Unfused Dequant | 1.3366 ms | 286.73 GB/s | **0.41x (2.44x SLOWER!)** |
| 3. Trap 2: Scalar Byte-by-Byte | 0.6892 ms | 32.80 GB/s | **0.80x (1.25x SLOWER!)** |
| 4. Solution: Fused Vectorized `uint4` | **0.2086 ms** | **108.38 GB/s** | **2.64x SPEEDUP** 🚀 |

#### Shape 3: Batched Decode Layer ($M=8192, K=4096$)
| Kernel Implementation | Latency (ms) | Effective Throughput | Speedup vs Baseline |
|:---|---:|---:|---:|
| 1. Baseline FP32 GEMV | 0.4152 ms | 323.39 GB/s | 1.00x |
| 2. Trap 1: Two-Pass Unfused Dequant | 1.0057 ms | 283.60 GB/s | **0.41x (2.44x SLOWER!)** |
| 3. Trap 2: Scalar Byte-by-Byte | 0.5182 ms | 32.47 GB/s | **0.80x (1.25x SLOWER!)** |
| 4. Solution: Fused Vectorized `uint4` | **0.1589 ms** | **105.88 GB/s** | **2.61x SPEEDUP** 🚀 |

---

## 5. Nsight Compute (NCU) Deep Dive

To understand *why* the hardware behaves this way, we can use NVIDIA Nsight Compute (`ncu`).

### Profiling Command
```bash
ncu --set full \
    --target-processes all \
    --kernel-name regex:gemv \
    ./packing_benchmark.exe 4096 4096
```

### What Nsight Compute Shows:

1. **Speed-of-Light (SOL) Roofline**:
   - In **Trap 1**, DRAM Throughput reaches ~80% of peak, but Compute SOL is only ~15%. The kernel is saturating the memory bus reading and writing redundant FP32 buffers.
   - In the **Fused Solution**, DRAM traffic drops by 8× ($0.5$ bytes vs $4.0$ bytes), allowing the kernel to hit peak latency reduction.

2. **Warp Stall Reasons (`smsp__warp_issue_stalled_barrier_per_warp_active.pct`)**:
   - In **Trap 2 (Scalar)**, the top stall reason is `Stall Math Pipe Throttle` and `Stall Short Scoreboard`. The GPU's integer ALU is choked with serial shifts, masks, and conversions.
   - In the **Fused Solution**, `LDG.E.128` instructions maximize memory-level parallelism (MLP), and in-register unrolled shifts execute concurrently with memory loads.

---

## 6. How to Run the Code Yourself

All source code is available in the repository under [`GPU-Quantized-Kernels/02_Low_Precision_And_Packing`](https://github.com/SRDdev/gpu-performance-lab/tree/master/GPU-Quantized-Kernels/02_Low_Precision_And_Packing).

### Building and Running the Test Suite:
```bash
nvcc -O3 -std=c++17 -arch=sm_86 tests/packing_tests.cu -o packing_tests.exe
./packing_tests.exe
```

### Running the Memory Bottleneck Benchmark:
```bash
nvcc -O3 -std=c++17 -arch=sm_86 benchmarks/packing_benchmark.cu -o packing_benchmark.exe
./packing_benchmark.exe 4096 11008
```

---

## Key Takeaways

1. **Sub-byte integers require sign extension:** Unpacking signed INT4 with a simple bitmask (`& 0x0F`) corrupts negative numbers. Always use arithmetic shifts (`(val << 4) >> 4`).
2. **Never roundtrip dequantized data through DRAM:** Unfused dequantization increases DRAM traffic from 4 bytes to 8.5 bytes per element, resulting in an immediate **2.4×–2.7× slowdown**.
3. **Always vectorize sub-byte memory loads:** Use `uint4` (128-bit) loads so warps read 512 bytes per transaction, and unpack directly inside registers right before compute.
4. **Achieved Results:** Fused vectorized INT4 streaming delivers a true **2.64× speedup** over FP32 on real GPU hardware.

---

## What's Next: Blog 03 — Quantized GEMM and Tensor Cores

In this blog, we explored single-vector streaming (GEMV) where arithmetic intensity is low and memory bandwidth is the primary bottleneck.

In the next post, we transition to **compute-bound Matrix Multiplication (GEMM)**:
- INT8 matrix multiplication math and zero-point algebraic correction terms.
- How NVIDIA Tensor Cores execute sub-byte matrix math.
- Writing low-level PTX instructions (`mma.sync.aligned.m16n8k32.row.col`) for peak TFLOPs.

Stay tuned!
