# Tuning record

Times: single thread, grid, angles = N over [0, pi), ndet = N, width 1,
G = W = 24, best of 3, warm, plan not timed. AMD EPYC 9454, gcc 13.3.
ASTRA 2.2.0 CPU is single-threaded. One session, 2026-10-27
(`bench/results.jsonl`). All variants pass every gate (`make check`).

## Round 1: scalar C, no SIMD intrinsics, no threads

| N | kind | dir | ASTRA | scalar (ref) | scalar_inc | scalar_bf |
|---|---|---|---|---|---|---|
| 512 | strip | fwd | 1.37 | 2.90 | **0.94** | 1.52 |
| 512 | strip | back | 1.35 | 2.83 | **1.02** | 1.55 |
| 512 | line | fwd | 0.55 | 1.72 | **0.50** | 0.83 |
| 512 | line | back | **0.46** | 1.74 | 0.53 | 0.80 |
| 1024 | strip | fwd | 10.99 | 23.18 | **7.47** | 12.13 |
| 1024 | strip | back | 10.87 | 22.51 | **8.04** | 12.29 |
| 1024 | line | fwd | 4.41 | 13.82 | **3.98** | 6.60 |
| 1024 | line | back | **3.80** | 13.83 | 4.09 | 6.33 |
| 1024 | nearest | fwd | - | 5.16 | 5.13 | **2.51** |
| 1024 | nearest | back | - | 4.81 | 3.90 | **2.42** |

- **scalar_inc** (kept, the scalar base): bin index stepped along each row
  (one division per row), tight bin range per angle, phi once per bin edge
  shared by neighbouring bins. Beats ASTRA single core on strip by 1.35-1.47x;
  line forward 1.1x, line back 0.93x.
- **scalar_bf** (kept, the SIMD starting point): branch-free phi and chord,
  fixed bins per voxel and angle, blocks of 128 voxels, padded buffers. Slower
  as scalar code (-O3, SSE2 baseline: phi not vectorised, no 64-bit
  compare/min/max/mul in SSE2); 2x faster on nearest. gcc reports the phi
  loops vectorised with -mavx2 / -march=znver4; not yet timed or gated.

## Round 2: SIMD (src/simd, runtime dispatch, CELLSPLIT_ISA forces one)

Lanes = consecutive voxels of a row, on the scalar_bf layout: scalar prep
(t, first bin, first edge), vector branch-free phi/chord (no 64x64 multiply:
32-bit operands, two mul_epu32), scalar scatter for forward, vector gather
for back. All four tables (scalar, sse41, avx2, avx512) pass every gate.

| N=1024 | avx512 | avx2 | sse41 | scalar_inc | ASTRA |
|---|---|---|---|---|---|
| strip fwd | 11.35 | 12.79 | 19.91 | **7.47** | 10.99 |
| strip back | **7.56** | 9.01 | 15.30 | 8.04 | 10.87 |
| line fwd | 8.41 | 8.84 | 11.16 | **3.98** | 4.41 |
| line back | 4.37 | 4.84 | 6.66 | 4.09 | **3.80** |
| nearest fwd | 3.05 | 3.19 | 3.32 | 5.13 | - |

Not kept as the default: slower than scalar_inc except strip back. The phi
arithmetic is no longer the cost; the scalar prep, the weights round trip
through memory and the scalar forward scatter (read-modify-write of nb bins
per voxel) are. Kept in the tree for its dispatch and 64-bit-free vector
arithmetic. Timings sequential, single thread, conda cc 13.3.
