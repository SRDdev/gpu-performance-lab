# From CUDA Cores to Tensor Cores: Quantized INT8 GEMM and Zero-Point Math

*GPU Kernel Engineering · Part 03*

In Part 02, we focused on weight-only matrix-vector multiplication (`GEMV`), where a single activation vector is streamed against packed 4-bit weights. That workload is memory-bandwidth bound: the arithmetic is trivial, and performance is governed by how many bytes cross DRAM.

When batch size grows—or during the prefill phase of LLM inference, where hundreds of tokens are processed together—matrix-vector multiplication becomes **matrix-matrix multiplication (`GEMM`)**. Arithmetic intensity rises with matrix size, and the bottleneck shifts from memory bandwidth to **compute throughput**.

That shift changes how we design quantized kernels:

1. If both $A$ and $B$ are quantized with asymmetric zero-points, subtracting zero-points inside the inner loop breaks integer SIMD (`__dp4a`) and Tensor Core instructions.
2. Even when using Tensor Core PTX (`mma.sync`), a naive single-warp kernel can run **5× slower** than `wmma` if it ignores block-level data reuse, vectorized loads, and warp tiling.

In this third installment, we build and benchmark five INT8 GEMM kernels on an RTX 3060 Laptop GPU—starting from a naive CUDA Core loop (`0.75 TOPS`) and climbing to a block- and warp-tiled PTX Tensor Core kernel (`28.14 TOPS`, a **37.5× speedup**).

---

### The Experiment

- **INT8 → INT32** — 8-bit matrix inputs accumulated into 32-bit integers before scaling
- **16 × 8 × 32** — Native Ampere INT8 Tensor Core instruction shape (`mma.sync.aligned.m16n8k32`)
- **37.5×** — Measured speedup from naive CUDA Core INT8 (`0.75 TOPS`) to block+warp-tiled PTX (`28.14 TOPS`)

---

## 1. The Algebra of Quantized Matrix Multiplication

In affine quantization (from Part 01), each real value is approximated from an integer code $q$, a scale $s$, and an integer zero-point $z$:

$$\hat{A}_{m,k} = s_A (A_{m,k} - z_A), \qquad \hat{B}_{k,n} = s_B (B_{k,n} - z_B)$$

The quantized matrix product $C = \hat{A}\hat{B}$ is therefore:

$$C_{m,n} = s_A s_B \sum_{k=0}^{K-1} (A_{m,k} - z_A)(B_{k,n} - z_B)$$

### Why You Cannot Subtract Zero-Points Inside the Inner Loop

If you compute `(A[m,k] - zp_a) * (B[k,n] - zp_b)` directly inside the $K$ loop:

- `int8_t - int32_t` widens the operands to `int32_t` **before** multiplication.
- You can no longer use `__dp4a` (which requires packed `int8_t` inputs) or INT8 Tensor Cores (which take `s8` matrix fragments).
- Every single element pays two extra integer subtractions inside the hottest loop of the program.

### Moving Zero-Points Out of the Loop

Expanding the product algebraically separates the integer dot product from the zero-point terms:

$$\sum_{k=0}^{K-1} (A_{m,k} - z_A)(B_{k,n} - z_B) = \sum_{k=0}^{K-1} A_{m,k} B_{k,n} \;-\; z_B \sum_{k=0}^{K-1} A_{m,k} \;-\; z_A \sum_{k=0}^{K-1} B_{k,n} \;+\; K z_A z_B$$

Look at the four terms on the right:

1. $\sum_{k} A_{m,k} B_{k,n}$ — A pure, raw INT8 × INT8 → INT32 matrix multiplication with **no zero-points**. Tensor Cores and `__dp4a` can run at full speed on this term.
2. $\sum_{k} A_{m,k}$ — The row sum of $A$, which depends only on row $m$ (`row_sum_a[m]`).
3. $\sum_{k} B_{k,n}$ — The column sum of $B$, which depends only on column $n$ (`col_sum_b[n]`).
4. $K z_A z_B$ — A single constant per GEMM.

By precomputing `row_sum_a` ($M$ ints) and `col_sum_b` ($N$ ints), the inner $K$ loop stays 100% pure INT8 arithmetic, and the zero-point correction is applied **once** per output element right before writing `C[m, n]`:

```cpp
int32_t zp_corr = -zp_b * row_sum_a[row]
                  - zp_a * col_sum_b[col]
                  + static_cast<int32_t>(K) * zp_a * zp_b;
C[row * N + col] = static_cast<float>(raw_acc + zp_corr) * combined_scale;
```

---

## 2. CUDA Cores: Naive vs. Shared-Memory Tiled `__dp4a`

### Kernel 1: Naive CUDA Core INT8 (`01_naive_int8_gemm.cuh`)

Each thread computes one element `C[m, n]` by reading `A[m, k]` and `B[k, n]` directly from global memory:

```cpp
int32_t acc = 0;
for (size_t k = 0; k < K; ++k) {
    int32_t a_val = static_cast<int32_t>(A[m * K + k]) - zp_a;
    int32_t b_val = static_cast<int32_t>(B[k * N + n]) - zp_b;
    acc += a_val * b_val;
}
C[m * N + n] = static_cast<float>(acc) * combined_scale;
```

Every thread redundantly loads rows of $A$ and columns of $B$ from DRAM, and every iteration widens to 32-bit integers before multiplying. On `2048 × 2048 × 2048`, this reaches `0.75 TOPS`.

### Kernel 2: Shared-Memory Tiled `__dp4a` (`02_tiled_int8_gemm_dp4a.cuh`)

To reuse data across threads in a `32 × 32` block and use `__dp4a`, we stage tiles `As[32][32]` and `Bs_T[32][32]` in shared memory:

- `B` is stored **transposed** in shared memory (`Bs_T[col][k]`) so that 4 consecutive `k` elements for column `col` sit contiguously in 4 bytes.
- Each thread then casts `&As[threadIdx.y][0]` and `&Bs_T[threadIdx.x][0]` to `const int32_t*` and issues 8 `__dp4a` instructions per `BK = 32` tile.
- Zero-point correction is applied once at the end using `row_sum_a` and `col_sum_b`.

This raises throughput to `1.67–1.70 TOPS` (`2.27×–2.47×` faster than naive)—still limited by CUDA Core integer throughput.

---

## 3. Tensor Cores: `wmma` vs. 1-Warp PTX `mma`

To go substantially faster, we move from scalar/SIMD CUDA Cores to **Tensor Cores**, which execute matrix-multiply-accumulate across an entire 32-thread warp in hardware.

### Kernel 3: `nvcuda::wmma` (`03_wmma_int8_gemm.cuh`)

CUDA's warp-level matrix API (`wmma`) abstracts fragment layouts behind C++ types:

```cpp
wmma::fragment<wmma::matrix_a, 16, 16, 16, int8_t, wmma::row_major> a_frag;
wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::row_major> b_frag;
wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t> acc_frag;

wmma::fill_fragment(acc_frag, 0);
for (size_t k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(a_frag, A + row_base * K + k, K);
    wmma::load_matrix_sync(b_frag, B + k * N + col_base, N);
    wmma::mma_sync(acc_frag, a_frag, b_frag, acc_frag);
}
```

Each warp computes a `16 × 16` tile of `C`, stores the raw `int32_t` accumulator tile into shared memory, and applies the algebraic zero-point correction before writing `C`. On `1024 × 1024 × 1024`, `wmma` jumps to **`9.35 TOPS`** (`13.86×` over naive).

### Kernel 4: Why a Naive 1-Warp PTX `mma` Kernel Was Slower Than `wmma`

On Ampere (`sm_86`), the native INT8 Tensor Core instruction is:

```ptx
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
```

Each instruction computes a `16 × 8` output tile over `K = 32` across one warp:
- Each thread holds **4 `uint32_t` registers** for $A$ (16 bytes = 16 INT8s).
- Each thread holds **2 `uint32_t` registers** for $B$ (8 bytes = 8 INT8s).
- Each thread holds **4 `int32_t` registers** for $C/D$.

In Kernel 4 (`04_ptx_mma_int8_gemm.cuh`), we wrote the simplest possible `mma` wrapper: 1 warp per block (`16 × 8` output tile), loading `A[16][32]` and `B[32][8]` into shared memory byte-by-byte.

The result? **`1.84 TOPS`**—nearly **5× slower** than `wmma`!

Why? Not because PTX `mma` is slow, but because the surrounding memory and tiling structure left the Tensor Cores starved:
1. **No cross-warp reuse:** With 1 warp per block, every `16 × 8` tile reloaded `A` and `B` independently from global memory.
2. **Scalar shared-memory loads:** Loading `As` and `Bs` 1 byte at a time issued far more memory instructions than `128-bit` loads.
3. **No register-level warp tiling:** Each warp computed only one `m16n8` tile per `K` step, giving zero fragment reuse across $M$ or $N$.

---

## 4. Squeezing Performance: Block + Warp Tiling in PTX (`05_ptx_mma_block_tiled_int8_gemm.cuh`)

To unlock the actual Tensor Core pipeline, we applied four standard GEMM optimizations to the PTX `mma` kernel:

1. **Block Tiling (`64 × 64 × 32` across 4 warps):** Each thread block launches `128` threads (`2 × 2` warps). All 4 warps share the `64 × 32` tile of `A` and `32 × 64` tile of `B` in shared memory, cutting global memory traffic by 4× per block.
2. **Vectorized 128-bit (`int4`) Global-to-Shared Loads:** `64 × 32 = 2048` bytes is `128` `int4` loads—so each of the 128 threads loads one `int4` (16 consecutive bytes) for `A` and one `int4` for `B` in a single instruction.
3. **Shared-Memory Padding (`+16` bytes):** Declaring `As[64][32 + 16]` and `Bs[32][64 + 16]` shifts consecutive rows across memory banks to avoid shared-memory bank conflicts.
4. **Warp-Level Register Tiling (`2 × 4` MMA tiles per warp):** Each warp computes a `32 × 32` sub-tile (`2` tiles along $M \times$ `4` tiles along $N$ = **8 `mma` instructions**). It loads `a_frag[2][4]` and `b_frag[4][2]` into registers once per `BK = 32` step and reuses every fragment across multiple `mma` instructions:

```cpp
#pragma unroll
for (int m_tile = 0; m_tile < 2; ++m_tile) {
    #pragma unroll
    for (int n_tile = 0; n_tile < 4; ++n_tile) {
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
            "{%0, %1, %2, %3}, "
            "{%4, %5, %6, %7}, "
            "{%8, %9}, "
            "{%0, %1, %2, %3};"
            : "+r"(acc[m_tile][n_tile][0]), "+r"(acc[m_tile][n_tile][1]),
              "+r"(acc[m_tile][n_tile][2]), "+r"(acc[m_tile][n_tile][3])
            : "r"(a_frag[m_tile][0]), "r"(a_frag[m_tile][1]),
              "r"(a_frag[m_tile][2]), "r"(a_frag[m_tile][3]),
              "r"(b_frag[n_tile][0]), "r"(b_frag[n_tile][1])
        );
    }
}
```

And because we know the exact thread-to-element mapping of `m16n8k32` (`r0 = group_id`, `r1 = group_id + 8`, `c0 = thread_in_group * 2`, `c1 = c0 + 1`), each thread applies `row_sum_a` and `col_sum_b` directly in registers and writes `C` without needing an extra shared-memory staging pass.

---

## 5. CPU Reference vs. CUDA Kernel Validation

Every kernel is validated against an exact CPU reference (`src/gemm_reference.hpp`) that computes `(A[m,k] - zp_a) * (B[k,n] - zp_b)` directly in `int32_t` before scaling.

| Test case | Zero-points | Max diff across all 5 kernels |
|---|---|---|
| `64 × 64 × 64` (Symmetric) | `zp_a = 0, zp_b = 0` | `0` |
| `128 × 128 × 128` (Asymmetric) | `zp_a = -12, zp_b = 7` | `0` |

Every kernel—including the algebraic zero-point expansion on CUDA Cores, `wmma`, and PTX `mma`—matches the CPU reference with **`max diff: 0`**.

---

## 6. Benchmarking on the RTX 3060

All measurements were collected on an **NVIDIA GeForce RTX 3060 Laptop GPU** (compute capability 8.6, CUDA 13.4, `-O3`, `-arch=sm_86`) with 5 warmup launches and 50 timed iterations using CUDA events around the kernel launches. As in Parts 01 and 02, these numbers are specific to this GPU, launch configuration, and benchmark procedure.

### Matrix Size: `1024 × 1024 × 1024`

| Kernel implementation | Latency | Throughput | Speedup |
|---|---|---|---|
| 1. Naive CUDA Core INT8 | 3.1833 ms | 0.67 TOPS | 1.00× |
| 2. Tiled CUDA Core (`__dp4a`) | 1.2892 ms | 1.67 TOPS | 2.47× |
| 3. Tensor Core (`WMMA 16×16×16`) | 0.2296 ms | 9.35 TOPS | 13.86× |
| 4. Tensor Core (`PTX 1-warp`) | 1.1665 ms | 1.84 TOPS | 2.73× |
| 5. Tensor Core (`PTX Block+Warp`) | **0.0955 ms** | **22.49 TOPS** | **33.33×** |

### Matrix Size: `2048 × 2048 × 2048`

| Kernel implementation | Latency | Throughput | Speedup |
|---|---|---|---|
| 1. Naive CUDA Core INT8 | 22.8965 ms | 0.75 TOPS | 1.00× |
| 2. Tiled CUDA Core (`__dp4a`) | 10.0915 ms | 1.70 TOPS | 2.27× |
| 3. Tensor Core (`WMMA 16×16×16`) | 2.1081 ms | 8.15 TOPS | 10.86× |
| 4. Tensor Core (`PTX 1-warp`) | 10.8740 ms | 1.58 TOPS | 2.11× |
| 5. Tensor Core (`PTX Block+Warp`) | **0.6106 ms** | **28.14 TOPS** | **37.50×** |

Three takeaways stand out from the progression:

1. **`__dp4a` tiling gives a clean 2.3×–2.5× bump on CUDA Cores**, but CUDA Cores still top out around `1.70 TOPS`.
2. **PTX `mma` is not automatically faster than `wmma`.** Without block tiling and vectorized loads, the 1-warp PTX kernel (`1.58 TOPS`) loses badly to `wmma` (`8.15 TOPS`).
3. **Block + warp tiling unlocks the Tensor Core pipeline.** Sharing `64 × 64` tiles across 4 warps, loading with `int4`, padding shared memory, and tiling `2 × 4` MMA fragments per warp pushes throughput to **`28.14 TOPS`**—a **37.50× speedup** over naive INT8 GEMM and **3.45× faster** than our `wmma` baseline.

---

## Summary

Moving from memory-bound GEMV to compute-bound GEMM requires matching both the algebra and the hardware pipeline. Expanding zero-point terms algebraically keeps the $K$ loop pure INT8, while block tiling, vectorized `int4` loads, bank-conflict padding, and warp-level register tiling allow Tensor Core `mma` instructions to run at high throughput.

In Part 04—the final installment—we tie everything together into **end-to-end quantized inference kernels** (LLM decode GEMV, quantized KV-cache, and operator fusion) and systematic profiling with Nsight Compute and Nsight Systems.

**Explore the implementation:** [GPU-Quantized-Kernels / 03_Quantized_GEMM_And_Tensor_Cores on GitHub](https://github.com/SRDdev/gpu-performance-lab/tree/master/GPU-Quantized-Kernels/03_Quantized_GEMM_And_Tensor_Cores)
