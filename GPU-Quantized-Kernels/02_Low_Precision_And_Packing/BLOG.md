# Why 4-Bit Weights Can Make a Kernel Slower (And How to Fix It)

*GPU Kernel Engineering · Part 02*

In Part 01, we followed a single FP32 value through a CUDA kernel: load four bytes, scale, round, clamp, and store one signed INT8 byte.

That leaves a natural next question. If 8 bits is good, why not use 4 bits—or even 2 bits—and cut memory traffic even further? And once values are stored in 8 bits or 4 bits, how does a GPU actually do math with them?

Modern GPUs do not have 4-bit pointers, and they cannot address half a byte in global memory. At the same time, simply shrinking weights to 4 bits does not automatically make a kernel faster. In fact, if you unpack those weights the wrong way, the kernel can end up **2.7× slower** than running in plain FP32.

In this second installment, we move from single-element conversion to **low-precision arithmetic and sub-byte packing**. We will cover INT8 multiplication and widened accumulation (`__dp4a`), how 4-bit and 2-bit values are packed into bytes and sign-extended without corrupting negative numbers, and how weight-only quantization (W4A16) behaves on real GPU hardware. We will still stop before full tiled INT8 matrix multiplication and Tensor Core `mma` instructions—those come in Part 03.

---

### The Experiment

- **4 → 0.5** — Bytes per weight: FP32 down to packed INT4
- **32** — INT4 weights loaded per thread in a single 128-bit `uint4` instruction
- **4** — GEMV kernel variants compared on an RTX 3060 Laptop GPU

---

## 1. Storing 4-Bit Numbers Inside an 8-Bit Byte

GPU global memory is byte-addressable. The smallest unit a thread can point to or read from memory is **1 byte (8 bits)**. There is no `int4_t*` in C++ or CUDA, and no hardware instruction that loads half a byte from a memory address.

So if we want to store 4-bit integers (INT4) or 2-bit integers (INT2), we have to pack multiple values into a single `uint8_t` byte ourselves:

- **INT4 (2 values per byte):** Element `2*i` goes into the lower 4 bits (the low nibble), and element `2*i + 1` goes into the upper 4 bits (the high nibble).
- **INT2 (4 values per byte):** Four 2-bit values sit side by side at bit offsets `0`, `2`, `4`, and `6`.

```text
One byte in memory (uint8_t):

  7   6   5   4   3   2   1   0
+---+---+---+---+---+---+---+---+
|  High Nibble  |  Low Nibble   |
| (Element 2i+1)|  (Element 2i) |
+---+---+---+---+---+---+---+---+
```

Packing two INT4 values into one byte is straightforward:

```cpp
uint8_t low  = static_cast<uint8_t>(val0) & 0x0F;
uint8_t high = static_cast<uint8_t>(val1) & 0x0F;
uint8_t packed = low | (high << 4);
```

### The Sign Trap When Unpacking

Unpacking looks just as simple—until negative numbers appear.

In signed 4-bit two's-complement arithmetic, the representable range is `[-8, 7]`. Bit 3 is the sign bit:

- `0b0111` = `+7`
- `0b0000` = `0`
- `0b1111` = `-1`
- `0b1000` = `-8`

Suppose `packed` holds `-1` (`0b1111`) in its low nibble. If you extract it with a bitmask and cast it straight to `int8_t`:

```cpp
// Bug: treats the 4-bit value as unsigned
uint8_t nibble = packed & 0x0F;             // 0b00001111 = 15
int8_t bad_val = static_cast<int8_t>(nibble); // +15 instead of -1
```

Because the upper 4 bits of `nibble` are zeros, `int8_t` sees `+15` instead of `-1`. Every negative weight in `[-8, -1]` silently turns into a positive number in `[8, 15]`.

### Fixing It Without Branches: Sign Extension

To recover the original negative value, bit 3 (the 4-bit sign bit) has to be copied into bits 4 through 7 of the 8-bit integer. We can do this without any `if` branches using two shifts:

```cpp
__host__ __device__ __forceinline__ int8_t sign_extend_int4(uint8_t nibble) {
    int8_t val = static_cast<int8_t>(nibble << 4);
    return static_cast<int8_t>(val >> 4);
}
```

Tracing `-1` (`0b00001111`):

1. `nibble << 4` moves bit 3 into bit 7 (the 8-bit sign bit): `0b11110000` (`-16` in `int8_t`).
2. `val >> 4` is an arithmetic right shift on a signed `int8_t`, so it fills the upper bits with copies of the sign bit: `0b11111111` (`-1`).

For a positive value like `+5` (`0b00000101`), `val << 4` is `0b01010000`, the sign bit is `0`, and `val >> 4` produces `0b00000101` (`+5`). The exact same trick works for signed INT2 (`[-2, 1]`) by shifting left by 6 and right by 6.

---

## 2. INT8 Arithmetic, Overflow, and Widened Accumulation

Once values are stored as 8-bit integers, the next question is how to compute with them. Take the simplest building block of linear layers and attention: a dot product between two quantized vectors $a$ and $b$ of length $K$.

### Why INT8 × INT8 Cannot Stay in INT8 (or INT16)

In Part 01, signed INT8 values lived in `[-128, 127]`. The moment you multiply two INT8 values together, the result no longer fits in 8 bits:

```text
(-128) × (-128) = +16,384   (far outside [-128, 127])
```

Even a 16-bit integer (`int16_t`, max `32,767`) is not safe once you start summing products. If just two elements in the dot product are `-128 × -128`, their sum is `32,768`, which already overflows `int16_t`.

For a realistic LLM hidden dimension like $K = 4096$, the worst-case sum is:

```text
4096 × (-128 × -128) = 67,108,864
```

That fits comfortably inside a signed 32-bit integer (`int32_t`, max `2,147,483,647`), which can safely accumulate over **131,000** worst-case INT8 products before overflowing. This is why GPU quantized kernels follow a strict rule: **8-bit inputs, 32-bit integer accumulator**.

### Factoring the Scale Out of the Inner Loop

Suppose vector $a$ was quantized symmetrically with scale $s_a$, and vector $b$ with scale $s_b$. Their dequantized approximations are:

$$\hat{a}_i = s_a \cdot q_{a,i}, \qquad \hat{b}_i = s_b \cdot q_{b,i}$$

If we compute the dot product in floating point naively, every single element requires two dequantizations and a floating-point multiply-add. Instead, we can factor both constant scales outside the sum:

$$\sum_{i=0}^{K-1} \hat{a}_i \hat{b}_i = \sum_{i=0}^{K-1} (s_a q_{a,i})(s_b q_{b,i}) = (s_a \cdot s_b) \sum_{i=0}^{K-1} (q_{a,i} \cdot q_{b,i})$$

This separation is what makes integer arithmetic fast on a GPU:

1. **Inside the loop:** Pure integer multiply-adds (`int8 × int8 → int32`), with no floating-point conversions and no scale lookups.
2. **At the end of the reduction:** Cast the final `int32_t` sum to `float` once and multiply by `(scale_a * scale_b)`.

### Packing Four Products into One Instruction: `__dp4a`

If a CUDA thread reads one `int8_t` at a time, multiplies, and adds to an `int32_t`, it wastes both memory bandwidth and instruction issue slots.

Starting with Pascal (`sm_61`, and available on our RTX 3060 `sm_86`), NVIDIA GPUs include a hardware instruction specifically for this pattern: **`__dp4a`** (4-way 8-bit integer dot product and accumulate).

Instead of loading 1 byte at a time, each thread reinterprets the `int8_t` array as `int32_t`—loading **4 packed INT8 values** in a single 32-bit register—and passes two 32-bit registers plus an accumulator to `__dp4a`:

```cpp
const int32_t* a_i32 = reinterpret_cast<const int32_t*>(a);
const int32_t* b_i32 = reinterpret_cast<const int32_t*>(b);

int32_t thread_acc = 0;

for (size_t i = tid; i < num_elements / 4; i += stride) {
    // Computes: thread_acc += a0*b0 + a1*b1 + a2*b2 + a3*b3
    thread_acc = __dp4a(a_i32[i], b_i32[i], thread_acc);
}
```

One `__dp4a` instruction performs four signed 8-bit multiplications and accumulates all four products into `thread_acc` in a single cycle on the integer pipe.

To handle tensor lengths that are not multiples of 4, a short scalar tail loop processes the remaining `0–3` elements. Then each warp reduces its `thread_acc` values using `__shfl_down_sync`, and only after the block-wide integer sum is complete do we convert to `float` and apply `scale_a * scale_b`.

---

## 3. Weight-Only Quantization and Group-Wise Scaling

In Section 2, both inputs were quantized to INT8. In LLM inference—especially during single-token generation (decode)—a different pattern is often more practical: **weight-only quantization** (commonly written as **W8A16** or **W4A16**).

### Why Quantize Only the Weights?

When an LLM generates text one token at a time (`batch_size = 1`), each linear layer multiplies a large $M \times K$ weight matrix $W$ by a single $K$-element activation vector $x$:

$$y = W x$$

For every single output token, the GPU has to stream the entire weight matrix $W$ from global memory (DRAM) just to perform one multiply-add per weight. The arithmetic intensity is less than 1 FLOP per byte moved. That means the GPU's compute units spend most of their time idle, waiting on memory bandwidth.

In this regime:
- **Weights ($W$)** dominate memory traffic, so compressing them from 32-bit or 16-bit floats down to **INT4** (0.5 bytes per weight) directly attacks the bottleneck.
- **Activations ($x$)** are just a single vector of length $K$ (which easily fits in cache), and they often contain sharp outlier values that are harder to quantize cleanly. Keeping activations in floating point avoids activation-quantization error while still cutting the weight traffic by 4× to 8×.

### Why Per-Tensor Scaling Breaks at 4 Bits

With INT8, you have 256 discrete levels, so a single scale factor for an entire matrix (or row) is often tolerable. With INT4, you only have **16 discrete levels** (`[-8, 7]`).

If one weight row contains a few large outlier values alongside many small weights, a single per-row scale has to stretch across the outlier—crushing all the smaller weights into just 1 or 2 integer codes near zero.

The standard fix is **group-wise scaling**. Instead of one scale for the entire row of length $K$, we split the row into small contiguous groups—typically `group_size = 32`, `64`, or `128`—and store one scale factor per group:

```text
Row of K = 4096 INT4 weights (group_size = 128):

[ Group 0: 128 weights ] [ Group 1: 128 weights ] ... [ Group 31: 128 weights ]
        scale[0]                 scale[1]                     scale[31]
```

With `group_size = 128`, 128 weights share one 4-byte FP32 (or 2-byte FP16) scale—adding less than `0.03` bytes of metadata per weight while keeping the 4-bit range tightly fitted to local values.

The kernel's job for each element `col` in `row` is then:

```cpp
float w = static_cast<float>(sign_extend_int4(nibble)) * row_scales[col / group_size];
sum += w * activations[col];
```

How and *when* the kernel performs that unpack and multiply—whether in a separate pass through DRAM or fused inside registers—makes the difference between a slowdown and a speedup.

---

## 4. The Memory Bottleneck: Four GEMV Kernels Compared

Packing weights to 4 bits reduces their size in memory by 8× compared to FP32. It is tempting to assume the GEMV kernel will automatically run much faster.

To test that assumption, we built four variants of the same matrix-vector multiplication (`y = Wx`, with one 32-thread warp assigned to each output row) and timed them on the same hardware.

### 1. Baseline: Standard FP32 GEMV

The baseline kernel streams uncompressed FP32 weights directly from global memory:

```cpp
for (size_t col = lane; col < K; col += 32) {
    thread_sum += row_weights[col] * activations[col];
}
```

Each thread reads 4 bytes per weight and multiplies immediately. On a modern GPU, this saturates global memory bandwidth cleanly and serves as our reference point (`4.0 bytes/weight` of DRAM traffic).

### 2. Trap 1: Two-Pass Unfused Dequantization

A common mistake when adding quantization to an existing codebase is to keep the GEMV kernel untouched and insert a separate dequantization kernel in front of it:

```cpp
// Pass 1: Unpack INT4 -> write full FP32 matrix to a temporary DRAM buffer
dequantize_w4_to_dram_fp32_kernel<<<...>>>(d_packed, d_scales, d_temp_fp32);

// Pass 2: Run the standard FP32 GEMV on the temporary buffer
gemv_fp32_baseline_kernel<<<...>>>(d_temp_fp32, d_activations, d_output);
```

Count the bytes that actually cross the DRAM bus per weight:

- Pass 1 **reads** `0.5` bytes of packed INT4.
- Pass 1 **writes** `4.0` bytes of dequantized FP32 back to DRAM.
- Pass 2 **reads** `4.0` bytes of FP32 back into the GEMV kernel.

Total DRAM traffic jumps from `4.0` bytes/weight to **`8.5` bytes/weight**—more than double the traffic of running in plain FP32. Writing intermediate dequantized weights to DRAM completely erases the memory savings.

### 3. Trap 2: Scalar Byte-by-Byte Fused Unpack

The obvious fix is to fuse dequantization into the GEMV kernel so intermediate weights never touch DRAM. Each thread in the warp strides across the packed row one byte at a time, unpacks two nibbles, looks up the group scale, and accumulates:

```cpp
for (size_t byte_col = lane; byte_col < packed_row_bytes; byte_col += 32) {
    uint8_t byte_val = row_packed[byte_col];
    int8_t w0 = sign_extend_int4(byte_val & 0x0F);
    int8_t w1 = sign_extend_int4((byte_val >> 4) & 0x0F);

    float s0 = row_scales[col0 / group_size];
    float s1 = row_scales[col1 / group_size];

    thread_sum += (static_cast<float>(w0) * s0) * activations[col0];
    thread_sum += (static_cast<float>(w1) * s1) * activations[col1];
}
```

DRAM weight traffic drops to `0.5` bytes/weight—yet on our RTX 3060, **this kernel still ran slower than the FP32 baseline**.

Why? We traded a memory bottleneck for an **instruction bottleneck**:

1. **Narrow memory transactions:** Reading 1 byte per thread (`uint8_t`) issues far more load instructions than reading 16 bytes at a time.
2. **Integer division inside the loop:** `col0 / group_size` and `col1 / group_size` compile into expensive integer division sequences on every pair of weights.
3. **Scalar activation loads and redundant scale multiplies:** Every single element issues its own 32-bit activation load and its own scale multiplication.

### 4. Solution: Fused Vectorized `uint4` Streaming

To unlock the bandwidth savings of INT4 without stalling on ALU instructions, the kernel needs to match the width of the GPU's memory system and eliminate per-element overhead:

1. **128-bit weight loads (`uint4`):** Each thread loads 16 bytes (**32 INT4 weights**) in a single instruction. Across a 32-thread warp, one step fetches `512` contiguous bytes.
2. **128-bit activation loads (`float4`):** Activations are loaded four floats at a time instead of one float at a time.
3. **Bit-shift group indexing:** Because `group_size` is a power of two (`32`, `64`, or `128`), `word_base_col / group_size` becomes a single right-shift (`word_base_col >> group_shift`).
4. **Factorized scaling:** Since 8 consecutive weights within a `uint32_t` word belong to the same group, we look up `s` once for all 8 elements and factor it out of the inner dot product:

```cpp
// Load 16 bytes (32 INT4 weights) in one instruction
uint4 packed_vec = row_packed_u4[u4_idx];

// Inside the 4-word unroll (8 weights per word):
const float4* act_f4 = reinterpret_cast<const float4*>(activations + word_base_col);
float4 act0 = act_f4[0];
float4 act1 = act_f4[1];

float s = row_scales[word_base_col >> group_shift];

thread_sum += (static_cast<float>(w0) * act0.x +
               static_cast<float>(w1) * act0.y +
               static_cast<float>(w2) * act0.z +
               static_cast<float>(w3) * act0.w +
               static_cast<float>(w4) * act1.x +
               static_cast<float>(w5) * act1.y +
               static_cast<float>(w6) * act1.z +
               static_cast<float>(w7) * act1.w) * s;
```

Only `0.5` bytes per weight cross DRAM, and the unpacking and scaling overhead stays small enough that memory savings finally translate into wall-clock speedup.

---

## 5. CPU Reference vs CUDA Kernel Validation

When bit-shifting, sign extension, and vectorized pointer casts are involved, a bug rarely crashes the kernel—it silently corrupts values. Before timing anything, every kernel is checked against an independent CPU reference (`packing_reference.hpp`).

| Validation case | What it checks |
|---|---|
| Sign extension (`INT4` and `INT2`) | Boundary codes (`0`, `7`, `-1`, `-8` for INT4; `0`, `1`, `-1`, `-2` for INT2) |
| Pack / unpack (`N = 256` and `N = 100,003`) | Bit-exact match for aligned and odd, non-multiple-of-block tensor sizes |
| Vectorized `uint32_t` unpack | Agreement between 32-bit word unpack, scalar unpack, and CPU reference |
| INT8 `__dp4a` dot product (`N = 1,048,576`) | `int32_t` accumulation and final `(scale_a * scale_b)` scaling |
| W4A16 GEMV (`unfused`, `scalar`, `fused`) | All three quantized GEMV kernels match the CPU group-scaled reference |

For packing and unpacking, the expected mismatch count is **zero**: every byte and every sign-extended integer must match the CPU reference bit for bit. For the floating-point reductions (`__dp4a` and W4A16 GEMV), small floating-point accumulation order differences are expected and verified within tolerance.

---

## 6. Benchmarking on the RTX 3060

All measurements below were collected on an **NVIDIA GeForce RTX 3060 Laptop GPU** (compute capability 8.6, CUDA 13.4, `-O3`, `-arch=sm_86`) using CUDA events around the kernel launches, with 10 warmup launches and 100 timed iterations. Allocation and host-to-device copies are outside the timed region. As in Part 01, these numbers are specific to this GPU, launch configuration, and benchmark harness—they are not universal hardware guarantees.

### Standalone INT4 Pack and Unpack ($N = 16,777,216$ elements)

| Operation | Time | Bandwidth |
|---|---|---|
| INT4 Pack (`INT8 → INT4`) | 0.1375 ms | 183.03 GB/s |
| INT4 Unpack (Scalar) | 0.1360 ms | 184.98 GB/s |
| INT4 Unpack (Vectorized `uint32`) | 0.1234 ms | 203.90 GB/s |

Reading 4 packed bytes at a time via `uint32_t` improves standalone unpack throughput from `184.98 GB/s` to `203.90 GB/s`.

### The Four GEMV Kernels Across LLM Layer Shapes

| Matrix shape ($M \times K$) | Kernel implementation | Latency | Effective GB/s | Speedup vs FP32 |
|---|---|---|---|---|
| 4096 × 4096 | 1. Baseline FP32 GEMV | 0.2089 ms | 321.36 GB/s | 1.00× |
| 4096 × 4096 | 2. Two-Pass Unfused Dequant | 0.5766 ms | 247.31 GB/s | 0.36× |
| 4096 × 4096 | 3. Scalar Byte-by-Byte | 0.2987 ms | 28.20 GB/s | 0.70× |
| 4096 × 4096 | 4. Fused Vectorized `uint4` | **0.0861 ms** | 97.79 GB/s | **2.43×** |
| 4096 × 11008 | 1. Baseline FP32 GEMV | 0.5504 ms | 327.78 GB/s | 1.00× |
| 4096 × 11008 | 2. Two-Pass Unfused Dequant | 1.3366 ms | 286.73 GB/s | 0.41× |
| 4096 × 11008 | 3. Scalar Byte-by-Byte | 0.6892 ms | 32.80 GB/s | 0.80× |
| 4096 × 11008 | 4. Fused Vectorized `uint4` | **0.2086 ms** | 108.38 GB/s | **2.64×** |
| 8192 × 4096 | 1. Baseline FP32 GEMV | 0.4152 ms | 323.39 GB/s | 1.00× |
| 8192 × 4096 | 2. Two-Pass Unfused Dequant | 1.0057 ms | 283.60 GB/s | 0.41× |
| 8192 × 4096 | 3. Scalar Byte-by-Byte | 0.5182 ms | 32.47 GB/s | 0.80× |
| 8192 × 4096 | 4. Fused Vectorized `uint4` | **0.1589 ms** | 105.88 GB/s | **2.61×** |

Three patterns stand out in the data:

1. **Unfused dequantization is consistently 2.4×–2.8× slower than FP32.** Even though it achieves `247–287 GB/s` of DRAM throughput, it spends that bandwidth writing and re-reading an intermediate FP32 weight matrix.
2. **Scalar in-kernel unpacking is still slower than FP32 (`0.70×–0.80×`).** Narrow 1-byte loads and integer divisions inside the loop stall the execution pipeline, leaving effective bandwidth around `30 GB/s`.
3. **Fused vectorized `uint4` delivers a `2.43×–2.64×` speedup.** Notice that its effective weight-traffic bandwidth (`~98–108 GB/s`) is lower than the FP32 baseline's `~325 GB/s`, even though it finishes more than twice as fast. Because the kernel moves 8× fewer weight bytes, per-element unpacking shifts, `int8 → float` casts, and activation/scale reads now make up a larger share of the remaining `0.086 ms`.

---

## Summary

Moving below 8 bits changes both the arithmetic and the memory engineering of a CUDA kernel. Sub-byte values must be packed into bytes and sign-extended without branches on unpack; INT8 dot products must widen to `int32_t` accumulators before applying scale factors; and weight-only quantization only pays off when dequantization is fused into vectorized register loads rather than round-tripped through DRAM.

In Part 03, we move from memory-bound GEMV to **compute-bound Quantized GEMM**—covering zero-point correction terms, shared-memory tiling, and Tensor Core matrix instructions.

**Explore the implementation:** [GPU-Quantized-Kernels / 02_Low_Precision_And_Packing on GitHub](https://github.com/SRDdev/gpu-performance-lab/tree/master/GPU-Quantized-Kernels/02_Low_Precision_And_Packing)
