# 01 — Quantization Fundamentals

Status: **implemented**. This is the only track section with CUDA implementations in the current milestone.

## Purpose

This section treats quantization as a data-representation and kernel-execution problem. A floating-point value is mapped to a small integer code, the code is loaded and stored as bytes, and a later kernel reconstructs an approximation. The exercises deliberately stop before INT8 Tensor Core GEMM, INT4 packing, GPTQ, and AWQ.

## Learning objectives

- Distinguish numerical format from quantization mapping.
- Follow scale, zero-point, rounding, clipping, and saturation through a kernel.
- Validate GPU results against a CPU reference using identical rules.
- Measure the cost of reading FP32 and writing INT8 with CUDA events.
- Understand why coalesced byte-wide accesses and boundary checks matter.

## Representation and equations

FP32 has a sign, an 8-bit exponent, and a 23-bit fraction. FP16 and BF16 use 16 bits, with FP16 allocating more fraction bits and BF16 retaining the FP32 exponent range. INT8 is a signed 8-bit integer with values `[-128, 127]`; INT4 is conceptually a 4-bit code (often `[-8, 7]` when signed), but packing is deferred to Section 03.

For affine quantization, with positive scale `s` and integer zero-point `z`:

```text
q = clamp(round(x / s) + z, qmin, qmax)
x_hat = s * (q - z)
```

For symmetric signed INT8, `z = 0`, and a common scale is `s = max(|x|) / 127`. For example, if the largest magnitude is `2.0`, `s = 2/127 ≈ 0.015748`; `x = 1.0` maps near `64`, and dequantization returns near `1.008`. Symmetric quantization wastes some available negative/positive asymmetry when the data range is not centered.

For an asymmetric range `[xmin, xmax]`, one common choice is `s = (xmax-xmin)/(qmax-qmin)` and `z = round(qmin - xmin/s)`, followed by clamping `z` to the target integer range. For example, `[0, 6]` mapped to `[0, 127]` has `s ≈ 0.04724`, `z = 0`; a range `[-1, 5]` generally needs a nonzero zero-point. The implementation accepts `s` and `z` explicitly so the kernel remains focused on representation.

Rounding chooses a nearby integer; this code uses `nearbyintf`/`std::nearbyint` (round-to-nearest-even under the default rounding mode). Values outside the range saturate: `200` becomes `127`, and `-200` becomes `-128`. Saturation is intentional, but it creates larger error for outliers.

For original `x` and reconstructed `x_hat`:

```text
absolute error = |x - x_hat|
relative error = |x - x_hat| / max(|x|, 1e-12)
MSE = (1/N) * sum((x - x_hat)^2)
```

Relative error is unstable near zero, so interpret it alongside maximum absolute error and MSE. Quantization error comes from rounding (at most about half a step for unsaturated values) and clipping (potentially much larger). In memory, FP32 occupies four bytes per value while INT8 occupies one. A quantization kernel therefore reads four-byte values, performs conversion, and emits compact byte values; a dequantization kernel reads signed bytes and widens them before applying scale.

## Implementations

- `src/quantization_kernels.cu` contains straightforward FP32→INT8, INT8→FP32, symmetric, and asymmetric kernels. All have bounds checks and use ordinary CUDA arithmetic compatible with compute capability 8.6.
- `quantize_fp32_to_int8_optimized_kernel` uses the same coalesced one-dimensional access pattern with a grid-stride loop. It is an instructional baseline, not a claim of superiority.
- `src/quantization_reference.hpp` contains CPU quantization, dequantization, error metrics, and exact INT8 mismatch counting.
- `tests/quantization_tests.cu` exercises signs, zero, clipping, a non-multiple-of-256 size (`100003`), and compares GPU codes and reconstructed values with CPU results.
- `benchmarks/quantization_benchmark.cu` times all requested operations with CUDA events. Allocation and host-device copies are outside the timed region. It reports elapsed time, elements/s, and nominal algorithmic GB/s.

Build from this directory (in a Visual Studio CUDA developer shell):

```powershell
nvcc -O3 -std=c++17 -arch=sm_86 src/quantization_kernels.cu tests/quantization_tests.cu -o quantization_tests.exe
nvcc -O3 -std=c++17 -arch=sm_86 src/quantization_kernels.cu benchmarks/quantization_benchmark.cu -o quantization_benchmark.exe
.\quantization_tests.exe
.\quantization_benchmark.exe 1048576 100
```

The RTX 3060 Laptop GPU is compute capability 8.6. No newer low-bit instruction, inline PTX, Tensor Core, or architecture-specific feature is required here. A machine without a CUDA device can still compile if the CUDA toolkit and host compiler are configured, but cannot run the executables.

## Expected validation

Exact INT8 code comparisons should report zero mismatches. Dequantized FP32 values are expected to differ from the original values; report maximum absolute error, maximum relative error, and MSE rather than treating those expected differences as implementation failures. Benchmark numbers are machine- and workload-dependent and must be collected locally.

## Next section

Section 02 introduces explicit INT8 arithmetic and accumulation. It will build on these mappings without adding those kernels here.

## Measured baseline

The following measurements were collected on the NVIDIA GeForce RTX 3060 Laptop GPU, compute capability 8.6, using CUDA 13.4, `-O3`, `-arch=sm_86`, 256 threads per block, 10 warmup launches, and the indicated number of timed launches. Times are kernel-only CUDA-event averages; allocation and host-device copies are excluded.

| Elements | Iterations | Operation | Average kernel time | Throughput | Nominal bandwidth |
|---:|---:|---|---:|---:|---:|
| 1,024 | 1,000 | FP32→INT8 | 0.009 ms | 0.120 Gelem/s | 0.598 GB/s |
| 1,024 | 1,000 | INT8→FP32 | 0.009 ms | 0.109 Gelem/s | 0.546 GB/s |
| 100,003 | 500 | FP32→INT8 | 0.008 ms | 11.769 Gelem/s | 58.845 GB/s |
| 100,003 | 500 | INT8→FP32 | 0.008 ms | 12.297 Gelem/s | 61.483 GB/s |
| 1,048,576 | 200 | FP32→INT8 | 0.023 ms | 45.051 Gelem/s | 225.253 GB/s |
| 1,048,576 | 200 | FP32→INT8 grid-stride | 0.023 ms | 45.330 Gelem/s | 226.649 GB/s |
| 1,048,576 | 200 | INT8→FP32 | 0.024 ms | 44.416 Gelem/s | 222.078 GB/s |
| 1,048,576 | 200 | Symmetric | 0.022 ms | 47.806 Gelem/s | 239.029 GB/s |
| 1,048,576 | 200 | Asymmetric | 0.022 ms | 47.573 Gelem/s | 237.863 GB/s |

These are baselines for this machine and launch configuration, not hardware limits. The 1,024-element case is dominated by launch and scheduling overhead. The large case exposes memory traffic more clearly. The grid-stride version was approximately equal to the straightforward version in this run; that is not evidence of a general speedup. Bandwidth is nominal algorithmic traffic: `4 + 1` bytes per element for quantization and `1 + 4` bytes per element for dequantization, divided by measured kernel time.

## Deep-dive implementation map

The complete Section 01 dataflow is:

```text
FP32 host tensor
    │ cudaMemcpy (setup, not timed)
    ▼
FP32 device tensor ── quantize: divide, round, offset, clamp ──► INT8 device tensor
                                                                  │
                                                                  └─ dequantize: widen, offset, scale ──► FP32
```

The central question is: what does one CUDA thread do when it turns a four-byte FP32 value into one signed byte, and what information is lost? The CPU reference defines the numerical contract, the CUDA kernels implement it, and the tests compare integer codes exactly while treating reconstruction error separately.

Implemented in this section:

1. CPU affine quantization and dequantization references.
2. CPU derivation of symmetric and asymmetric INT8 parameters from tensor ranges.
3. Straightforward one-thread-per-element FP32→INT8 quantization.
4. A grid-stride FP32→INT8 variant with coalesced access.
5. INT8→FP32 dequantization.
6. Independent symmetric and asymmetric quantization kernels.
7. Exact INT8 comparison plus maximum absolute error, maximum relative error, and MSE.
8. CUDA-event benchmarks for kernel-only time, elements/s, and nominal read/write bandwidth.

Intentionally deferred: integer dot products, INT8 accumulation, matrix multiplication, INT4/INT2 packing, Tensor Core instructions, weight-only formats, GPTQ, AWQ, and KV-cache quantization.

### Parameter derivation

The signed INT8 range is `qmin = -128` through `qmax = 127`. For symmetric quantization, the reference derives:

```text
scale = max(abs(x)) / 127
zero_point = 0
```

For asymmetric quantization over `[xmin, xmax]`, it derives:

```text
scale = (xmax - xmin) / 255
zero_point = round(-128 - xmin / scale)
```

The zero-point is clamped to the signed INT8 range. Constant or all-zero tensors use `scale = 1` as a safe no-range fallback. The CUDA kernels accept already-derived parameters so parameter estimation is not mixed into the per-element data path.

### Kernel walkthrough

The basic quantizer is conceptually:

```cpp
index = blockIdx.x * blockDim.x + threadIdx.x;
if (index < count) {
    q[index] = clamp(round(input[index] / scale) + zero_point);
}
```

With 256 threads per block, neighboring threads access neighboring FP32 values and neighboring INT8 outputs. That is the coalesced baseline. The bounds check is required because the grid is rounded up for arbitrary `count`. The optimized variant uses a grid-stride loop; it is an instructional coverage/access variant, not a claimed speedup.

The dequantizer widens the signed byte before arithmetic:

```cpp
output[index] = scale * (static_cast<float>(input[index]) - zero_point);
```

The cast is important: compact storage and arithmetic precision are different concerns.

### Test interpretation

Tests cover positive, negative, zero, half-step boundary, and out-of-range values; a small array; and a large `100003`-element array that is not divisible by 256. They execute all four quantization variants and dequantization against the CPU reference. An INT8 mismatch is an implementation failure for these deterministic inputs. Nonzero reconstruction error is expected quantization behavior and is reported with maximum absolute error, maximum relative error, and MSE rather than treated as an exact-equality failure.
