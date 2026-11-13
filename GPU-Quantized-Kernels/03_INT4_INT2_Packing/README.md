# 03 — INT4 and INT2 Packing

Status: **planned**; no implementation is included yet.

## Purpose and objectives

This section will explain how multiple low-bit values share a byte or word and how kernels extract them without confusing bit patterns with signed numerical values.

## Planned concepts

- Nibble and sub-nibble layouts, masks, shifts, and lane ownership.
- Two's-complement signed INT4/INT2 representations.
- Packed global-memory loads and alignment.
- Unpacking cost versus bandwidth savings.
- Tests for odd element counts, sign extension, and boundary words.

## Planned implementations

Pack/unpack kernels, CPU bit-exact references, and microbenchmarks. Low-bit GEMM remains outside this section and is not implemented here.
