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

## Round 3: CUDA first version (src/cuda, L40S sm_89)

Forward (radon): one thread per matrix row; per volume line (rows or columns
by |Cq| >= |Sq|) a voxel range from a float estimate with 0.05 voxel margin
(a superset: the exact integer weights are zero outside), int64 weights as
the oracle. Back (iradon): one thread per voxel, all angles in order. No
atomics. Bit-exact (gates quick and full pass). Plan and sparse calls are the
CPU scalar_inc code.

Seconds, best of 5, grid, angles = ndet = N, width 1, G = W = 24; ours
kernel / end-to-end (malloc + copies each call); ASTRA CUDA run() of
FP_CUDA / BP_CUDA (interpolating projector, not strip):

| N | dir | strip | line | ASTRA CUDA |
|---|---|---|---|---|
| 512 | fwd | 0.0041 / 0.0049 | 0.0037 / 0.0044 | 0.0006 |
| 512 | back | 0.0013 / 0.0020 | 0.0009 / 0.0016 | 0.0006 |
| 1024 | fwd | 0.0378 / 0.0398 | 0.0365 / 0.0385 | 0.0017 |
| 1024 | back | 0.0089 / 0.0107 | 0.0067 / 0.0085 | 0.0018 |
| 2048 | fwd | 0.319 / 0.344 | 0.311 / 0.336 | 0.0088 |
| 2048 | back | 0.0706 / 0.0953 | 0.0525 / 0.0772 | 0.0093 |

Forward 36x and back 5.6x (strip, N = 2048, kernel) slower than ASTRA CUDA.
Forward spends its time on per-line range estimation (float, two floors, an
int64 multiply) for 2-3 weighted voxels per line. The float range estimate is
also against the fixed-point design; to be replaced by integer stepping.

## Round 4: CUDA round 2

Forward: integer incremental range stepping per line (no float), int32
positions relative to the voxel centre, transposed copy of x for
column-wise lines (prep kernel, inside the kernel time). Back: 16x16 voxel
tiles, per-angle constants in shared memory, reciprocal-multiply bin range.
32-bit operand products. Falls back to the CPU code when int32 positions
could overflow (G > 28, DW <= 1, DW + 64 Rmax >= 2^31). Gates pass.

Kernel seconds, best of 5, grid, angles = ndet = N, width 1, G = W = 24:

| N | dir | strip | line | ASTRA CUDA | strip / ASTRA |
|---|---|---|---|---|---|
| 512 | fwd | 0.0013 | 0.0008 | 0.0006 | 2.2 |
| 512 | back | 0.0011 | 0.0008 | 0.0006 | 1.8 |
| 1024 | fwd | 0.0085 | 0.0050 | 0.0017 | 5.0 |
| 1024 | back | 0.0076 | 0.0055 | 0.0018 | 4.2 |
| 2048 | fwd | 0.0645 | 0.0377 | 0.0088 | 7.3 |
| 2048 | back | 0.0580 | 0.0418 | 0.0095 | 6.1 |

Per lever at N = 1024 strip forward (ms): integer stepping 37.8 -> 14.5,
int32 positions -> 10.1, transposed x -> 8.5 (line 12.6 -> 5.0), 32-bit
products included. Back tiling shapes: no effect (instruction bound).
phi is ~40% of strip time. Scales worse than ASTRA from 1024 to 2048 (8x vs
5x); not explained.

Trajectory (N = 1024, 1e6 random frames): back takes 2.2 s because each voxel
thread loops over all frames; needs the frame index by omega (MATH.md 9).

## Round 5: JOSEPH kernel; CUDA without CPU fallback

JOSEPH in all libraries, bit-exact. CUDA returns CS_ERR_UNSUPPORTED where
its int32 positions could overflow (G <= 28, DW > 1, DW + 64 Rmax < 2^31
required). Like-for-like with ASTRA CUDA's interpolating projector, kernel
seconds, best of 5, angles = ndet = N, G = W = 24:

| N | dir | joseph | ASTRA CUDA | ratio |
|---|---|---|---|---|
| 512 | fwd | 0.0010 | 0.0006 | 1.7 |
| 512 | back | 0.0007 | 0.0006 | 1.2 |
| 1024 | fwd | 0.0063 | 0.0017 | 3.7 |
| 1024 | back | 0.0049 | 0.0018 | 2.7 |
| 2048 | fwd | 0.0473 | 0.0088 | 5.4 |
| 2048 | back | 0.0381 | 0.0092 | 4.1 |

So most of the gap to ASTRA is our implementation, not the exact strip
weights (strip is 1.3-1.5x joseph). The ratio grows with N for every kernel:
the next thing to understand. (A nabu timing agent may have shared the GPU
during part of this run; to be re-timed alone.)

## Round 6: CUDA loops after nabu (MIT; loop structure only, no code copied)

Back: 4 voxels per thread in nabu's 4-quadrant layout, 16x16 blocks, 128
angles per shared-memory chunk; position split once per (block, angle,
quadrant) into first bin + remainder, 32-bit per voxel-angle; y zero-padded,
fixed bins per kind. Forward JOSEPH: two voxels per line per bin, one
remainder stepped per line, x zero-padded. LINE/NEAREST forward: constant
window per line. STRIP forward unchanged (the window was slower). Cases
outside the fast paths use the previous kernels. Gates pass; also equal bit
for bit to the round-4 code on 24 grid cases and N = 512 / 128 problems.

Kernel ms, N = 2048, best of 5, same session:

| kind | fwd | back | ASTRA fwd | ASTRA back | nabu back |
|---|---|---|---|---|---|
| joseph | 13.5 | 14.7 | 8.8 | 9.2 | 7.8 |
| strip | 63.7 | 43.2 | | | |
| line | 34.0 | 26.9 | | | |
| nearest | 20 | 6.5 | | | |

JOSEPH at N = 512 / 1024 / 2048: fwd 0.3 / 1.8 / 13.5 ms (ASTRA 0.6 / 1.7 /
8.8), back 0.3 / 2.1 / 14.7 (ASTRA 0.6 / 1.8 / 9.2, nabu 0.3 / 1.3 / 7.8).
The ratio growing with N was ASTRA being under-filled at small N; ours was
already saturated, at ~250 lane-ops per voxel-angle vs ASTRA's ~46 (JOSEPH
forward, before this round). STRIP is instruction-bound (~150 ops per line).

A bug found by an agent's own equality check, not by the gates: RJ above 32
bits at W = 30 on the JOSEPH back fast path. Gates now include W = 30 and
non-power-of-two widths (0.37, 0.7, 2.3) for every kind (not verified by
re-introducing that bug).

## perf: scalar_inc, one core (Zen 4, perf stat, user space)

One forward or back call, grid N = 512 (512^3 = 1.34e8 voxel-angles),
G = W = 24; a run without the call (plan build, python) subtracted.

| kind | dir | instructions / voxel-angle | cycles / voxel-angle | IPC |
|---|---|---|---|---|
| strip | fwd | 148 | 37.7 | 3.9 |
| strip | back | 159 | 29.0 | 5.5 |
| line | fwd | 85 | 20.7 | 4.1 |
| line | back | 83 | 20.8 | 4.0 |
| joseph | fwd | 195 | 37.6 | 5.2 |
| joseph | back | 199 | 37.5 | 5.3 |
| nearest | fwd | 104 | 19.0 | 5.5 |
| nearest | back | 104 | 17.8 | 5.8 |

The scalar code runs at IPC 4-5.5: it is bound by its instruction count, not
by stalls. Speed has to come from fewer instructions per voxel-angle (SIMD,
the GPU's specialised loops). JOSEPH in scalar_inc still uses the generic
bin-range loop (no fast path), hence 195-199.

## Stored matrix vs on the fly (one core, N = 512 grid, G = W = 24)

scipy CSR (float32 data, int32 indices) times x, single thread, best of 3,
against our on-the-fly forward (scalar_inc, 1 thread):

| kind | nnz per voxel-angle | matrix size | CSR @ x | on the fly |
|---|---|---|---|---|
| strip | 2.1 | 2.3 GB | 0.24 s (1.2e9 nnz/s) | 0.94 s |
| joseph | 1.7 | 1.8 GB | 0.19 s | 1.33 s |
| nearest | 0.9 | 1.0 GB | 0.12 s | 0.67 s |

On one core the stored matrix is 4-7x faster. With 48 cores the matrix is
limited by memory bandwidth (~8 bytes per nonzero); on the fly scales with
cores but must also get its instruction count down (nearest takes 104
instructions per voxel-angle to place one weight of 1). Storage at N = 2048:
about 2 nonzeros x 8.6e9 voxel-angles x 8 bytes = 140 GB (fits RAM, not
the GPU). Not measured: multi-threaded SpMV.

## Round 7: AVX-512 radon / iradon after the CUDA loop design (src/avx512)

Back: 8 x 64 voxel tiles, angle chunks of 64, lanes = 16 voxels of a row,
first bin + remainder per lane, zero-padded y read through two loaded windows
+ permutex2var (gathers when the spread exceeds 32 entries), int64 even/odd
accumulators, empty tiles skipped. Forward: one task per angle, lanes = 16
bins, zero-padded masked (and for steep rays transposed) x, JOSEPH two voxels
per bin, others a window of <= 8 per line; only lines inside the mask's
bounding box. Falls back to scalar_inc (single thread) outside its limits,
and for frames-plan forward. Gates pass quick and full; 0 mismatches against
scalar_inc in ~15000 random calls.

perf, one thread, N = 512 grid (compare the scalar_inc table above):

| kind | dir | instructions / voxel-angle | cycles / voxel-angle | IPC |
|---|---|---|---|---|
| strip | fwd | 22.7 | 13.2 | 1.7 |
| strip | back | 14.7 | 8.6 | 1.7 |
| line | fwd | 10.5 | 6.0 | 1.8 |
| line | back | 8.6 | 4.9 | 1.7 |
| nearest | fwd | 4.9 | 2.4 | 2.1 |
| nearest | back | 1.9 | 0.9 | 2.2 |
| joseph | fwd | 4.0 | 2.4 | 1.7 |
| joseph | back | 5.0 | 2.2 | 2.3 |

Instructions per voxel-angle fell 7-55x (joseph 195 -> 4). IPC is now
1.7-2.3 (512-bit ops, double-pumped on Zen 4).

Seconds, grid, angles = det = N, width 1, G = W = 24; 48 threads with
OMP_PROC_BIND=spread (96 threads is 3-8% faster); CUDA = L40S kernel:

| N = 2048 | avx512 1t | avx512 48t | scalar_inc 1t | ASTRA CPU 1t | CUDA | CUDA faster by |
|---|---|---|---|---|---|---|
| strip fwd | 32.6 | 0.665 | 60.0 | 94.1 | 0.064 | 10.4x |
| strip back | 19.8 | 0.413 | 63.5 | 93.2 | 0.043 | 9.6x |
| line fwd | 14.6 | 0.307 | 31.8 | 37.6 | 0.034 | 9.0x |
| line back | 11.3 | 0.240 | 32.3 | 33.3 | 0.027 | 8.9x |
| nearest fwd | 5.90 | 0.130 | 43.3 | - | 0.020 | 6.5x |
| nearest back | 2.03 | 0.052 | 40.4 | - | 0.0065 | 8.0x |
| joseph fwd | 5.86 | 0.128 | 85.1 | - | 0.0135 | 9.5x |
| joseph back | 4.89 | 0.105 | 83.8 | - | 0.0147 | 7.1x |

ROI (64 x 64 mask in N = 2048), 96 threads: forward 0.015-0.042 s, back
0.005-0.051 s; back is dominated by the O(N^2) copy and range check of y.

## Round 8: AVX2 port (src/avx2) and other CPUs (Slurm, timings only)

Same design as round 7 with 8 lanes; vector-mask selects; permutex2var
replaced by two vpermd + blend (16-entry windows); gathers beyond. Gates
pass locally, on hpc6-02 (AMD EPYC 75F3, Zen 3, AVX2) for avx2 and
scalar_inc, and on hpc5-0102 (Xeon Gold 6248, Cascade Lake) for avx512,
avx2 and scalar_inc; the libraries load without a rebuild.

Seconds, N = 1024 grid, best of 3, G = W = 24; "32t" = 32 threads (srun -c 32):

| node | kind dir | avx512 1t / 32t | avx2 1t / 32t | scalar_inc 1t | ASTRA 1t |
|---|---|---|---|---|---|
| hpc6 | strip fwd | - | 4.71 / 0.166 | 7.83 | 11.2 |
| hpc6 | strip back | - | 2.67 / 0.093 | 8.18 | 10.9 |
| hpc6 | line fwd | - | 2.37 / 0.087 | 4.39 | 4.53 |
| hpc6 | line back | - | 1.79 / 0.062 | 4.27 | 4.30 |
| hpc6 | joseph fwd | - | 1.09 / 0.041 | 11.0 | - |
| hpc6 | joseph back | - | 0.883 / 0.032 | 10.4 | - |
| hpc5 | strip fwd | 5.40 / 0.204 | 9.05 / 0.319 | 13.3 | 17.0 |
| hpc5 | strip back | 3.18 / 0.104 | 5.16 / 0.165 | 17.5 | 16.7 |
| hpc5 | line fwd | 2.17 / 0.079 | 4.73 / 0.161 | 8.75 | 7.46 |
| hpc5 | line back | 1.80 / 0.059 | 2.95 / 0.095 | 7.15 | 7.68 |
| hpc5 | joseph fwd | 0.982 / 0.039 | 2.05 / 0.073 | 38.2 | - |
| hpc5 | joseph back | 0.832 / 0.029 | 1.38 / 0.047 | 37.6 | - |

perf on Zen 4 (one thread, N = 512): avx2 executes ~2.2x the instructions
of avx512 at IPC 2.8-3.8, so only 1.1-1.5x the cycles (Zen 4 double-pumps
512-bit ops). On Cascade Lake avx512 is 1.5-2.2x faster than avx2 in wall
time. avx2 instructions / voxel-angle: strip 50.9 / 32.7, line 24.4 / 19.0,
nearest 11.1 / 3.4, joseph 9.7 / 10.8 (fwd / back).

## Round 9: AVX-512 VNNI int16 path (inside src/avx512)

Taken automatically when W <= 14, the active inputs fit int16, and a safe
int32 widening interval exists (from the actual max |input| and max weight);
CELLSPLIT_NO_I16=1 disables it. Bit-identical to the int32 path (0
mismatches in 256 calls; gates pass; the operator gate now adds small and
int16-edge inputs so the path is exercised).

i32 time / i16 time, G = 24, W = 14, inputs in [-1000, 1000):
strip 1.03-1.07, line 1.08-1.11, nearest 1.15-1.29, joseph 1.10-1.32
(1 and 48 threads, N = 1024 and 2048). perf (N = 512, 1 thread):
instructions per voxel-angle barely change (joseph back 5.0 -> 3.3; strip
forward 22.7 -> 23.5, packing costs more than it saves).

Conclusion: the multiply-accumulate is not the cost; computing the weights
and the indexing are. Narrow data types give 3-30%. Not ported to AVX2
(vpmaddwd would gain less). The lever is the weight computation itself
(per-angle polynomial "fast" family; symmetric-angle sharing).

## Matrix size and compression (bench/compress_matrix.py)

Grid N = 512, N angles over [0, pi), ndet = N, G = 24, W = 15 (weights fit
u16). Layouts: CSR (u32 weights, int32 indices, int64 indptr) and runs
(u16 weights; per row, runs of consecutive voxel indices: int32 start, u16
length). blosc2 3.0, clevel 5, best of lz4/zstd x shuffle/bitshuffle per array.

| kind | layout | raw B/nnz | compressed B/nnz (best) | lz4+shuffle B/nnz |
|---|---|---|---|---|
| strip | CSR u32 | 8.01 | 0.80 (zstd+shuf, 10x) | 1.22 |
| strip | runs u16 | 3.69 | 0.74 (5x) | 1.01 |
| joseph | CSR u32 | 8.01 | 0.27 (30x) | 0.77 |
| joseph | runs u16 | 4.12 | 0.23 (18x) | 0.57 |
| nearest | CSR u32 | 8.02 | 0.11 (73x) | 0.38 |
| nearest | runs u16 | 5.81 | 0.05 (116x) | 0.20 |

nnz per voxel-angle: strip 2.1, joseph 1.7, nearest 0.9. So at N = 2048
(8.6e9 voxel-angles) strip is ~140 GB as CSR, ~66 GB as raw runs, ~13 GB
compressed. The matrix is highly redundant (per angle the weights depend only
on the voxel's offset within a bin), which is what compression finds and what
on-the-fly computation exploits. Not measured: decompression speed in the
apply loop.

## Why the stored matrix loses: perf counters and voxel reordering (N = 1024, W = 15)

perf (one thread; 48-thread counter values unreliable: spin/baseline offset),
per nonzero for the stored apply, per voxel-angle for on the fly:

| | instructions | cycles | IPC | fills from beyond L2 |
|---|---|---|---|---|
| stored CSR fwd, joseph | 6.1 | 5.5 | 1.1 | 0.65 |
| stored CSC back, joseph | 6.2 | 6.0 | 1.0 | 0.82 |
| stored CSR fwd, strip | 6.2 | 5.8 | 1.1 | 0.63 |
| on the fly fwd, joseph | 3.8 | 2.2 | 1.7 | 0.23 |
| on the fly back, joseph | 4.9 | 2.2 | 2.3 | 0.02 |
| on the fly fwd, strip | 22.5 | 13.7 | 1.7 | 0.23 |

The matrix stream is ~0.09 cache lines per nonzero (6 bytes), so most of
the 0.65-0.82 L2 misses per nonzero are the scattered reads of the input
vector (a ray's voxels are a volume row apart). Renumbering voxels in 16 x 16
tiles (results exact) cuts the stored forward to 0.43-0.46x at one thread
and 0.57-0.61x at 48 threads; the back only to 0.76-0.86x (its scattered
reads are over y, which the reordering leaves alone). Even tiled, stored
joseph forward is 1.24 s vs 0.66 s on the fly (1 thread) and 0.064 s vs
0.018 s (48 threads). The DRAM-fill counter (~1.2 B per nonzero) misses
prefetched traffic, so DRAM bytes are not measured.

## Packed powder matrix vs csc-run-int16 (bench/powder_packed.py)

4M detector (Eiger2_CdTe_4M, 0.15 m), W = 15, uint16 frame, kernel only, best
of 5; private int64 histograms per thread summed in thread order; all paths
exact against numpy int64 M @ frame. Packed: tiles of 16 pixels (int32 base,
uint8 offset per pixel, nw zero-padded u16 weights per pixel stored 16-wide),
AVX-512 multiply, scalar add into the histogram.

| bins | threads | csc-run-int16 ms | packed ms | bytes/pixel run16 / packed |
|---|---|---|---|---|
| 200 | 1 | 6.72 | 8.18 | 10.3 / 5.4 |
| 200 | 48 | 0.284 | 0.361 | |
| 2000 | 1 | 11.1 | 9.33 | 13.4 / 7.7 |
| 2000 | 48 | 0.489 | 0.459 | |

Not kept: packing halves the bytes but is slower at 200 bins and only ties at
2000; the per-pixel scatter-add into the histogram remains and padding adds
work. Consistent with earlier experience that packing costs what it saves.

## Round 10: CS_STRIP_FAST (per-angle piecewise quadratic) in C; AVX-512 path

Implemented in every CPU library (generic loops; avx512 fast path), bit-exact
(gates; 0 mismatches in 1800 random calls vs scalar_inc). CUDA forward/back
decline it (CS_ERR_UNSUPPORTED) for now.

perf, one thread, N = 512, G = W = 24, AVX-512:

| kind | dir | instr / voxel-angle | cycles / voxel-angle | IPC |
|---|---|---|---|---|
| strip (fixed-24) | fwd | 22.8 | 13.2 | 1.7 |
| strip (fixed-24) | back | 14.9 | 8.6 | 1.7 |
| strip_fast | fwd | 37.7 | 15.3 | 2.5 |
| strip_fast | back | 11.0 | 9.0 | 1.2 |

Seconds: strip_fast is 3-12% SLOWER than fixed-24 strip at N = 1024 and
2048, 1 and 48 threads (e.g. N = 2048, 48 threads: fwd 0.734 vs 0.669 s,
back 0.434 vs 0.415 s; joseph 0.140 / 0.114 s).

Why (lead's reading): the spec as written is not SIMD-friendly. Each edge
needs a floor division (done in double with a correction step), the piece
lookup needs permutes, the running max is serial over edges, and the
forward still scatters per voxel. The per-voxel bookkeeping, not the weight
formula, dominates; fixed-24 phi was already cheap at 16 lanes. A spec
designed for SIMD (multiply-shift instead of division, int32 Horner, no
running max) is the open question.

## Round 11: fast family v2 (int32 multiply-shift) in C; AVX-512 paths

Bit-exact (gates; 0 mismatches in 1200 random calls vs scalar_inc). AVX-512
back: 16 voxels in int32 lanes, per-piece table entries by vpermd, int16
dpwssd accumulation when |y| <= 32768. Forward: lanes = 16 voxels, int32
products, lane prefix sums + compress of equal-bin runs into the per-angle
row (one writer), when |2Cq| <= DW and max|x| 16 2^W < 2^31; else scalar
scatter.

perf, one thread, N = 512, W = 14 for every kind, per voxel-angle:

| kind | fwd instr / cycles | back instr / cycles |
|---|---|---|
| strip (fixed-24 arithmetic, W = 14) | 23.5 / 12.7 | 13.7 / 7.9 |
| joseph | 3.7 / 2.1 | 3.4 / 1.7 |
| strip_fast v2 | 13.8 / 6.9 | 5.7 / 2.9 |

Seconds, W = 14, inputs in [-1000, 1000):

| N | threads | strip fwd / back | joseph fwd / back | strip_fast fwd / back |
|---|---|---|---|---|
| 1024 | 1 | 3.63 / 2.22 | 0.574 / 0.456 | 1.91 / 0.806 |
| 1024 | 48 | 0.081 / 0.048 | 0.016 / 0.011 | 0.045 / 0.019 |
| 2048 | 1 | 31.0 / 17.8 | 5.18 / 3.77 | 15.4 / 6.50 |
| 2048 | 48 | 0.638 / 0.377 | 0.123 / 0.085 | 0.343 / 0.144 |

strip_fast is 1.9-2.6x faster than strip and within 1.7x (back) / 3x
(fwd) of joseph, at 1.3-1.6e-4 of a voxel from exact strip. The forward is
still limited by the equal-bin run reduction.

## Round 12: fast family v2 on CUDA and AVX2

AVX2 (src/avx2): 8 lanes, the forward run compress by a 256-entry vpermd
table; gates pass locally and on hpc6. hpc6 (Zen 3), N = 1024, W = 14,
seconds 1 thread / 32 threads, fwd and back: strip 4.70 / 0.162 and
2.65 / 0.092; strip_fast 3.11 / 0.110 and 1.32 / 0.048; joseph 1.08 /
0.041 and 0.88 / 0.032.

CUDA (src/cuda): tables built by the CPU plan code, uploaded with the
per-angle constants; back 4 voxels per thread (round-6 layout); forward one
thread per bin, every voxel whose first bin k0 lies in [k - nb + 1, k]
(the fast family can leave a 1-ulp residue in any of its nb bins, also
outside the exact footprint; a first version walked only the exact
footprint and dropped those: caught by the operator gate). Gates quick and
full, racecheck, synccheck, memcheck clean. Kernel ms, L40S, W = 14:

| N | strip fwd / back | joseph fwd / back | strip_fast fwd / back | ASTRA CUDA fwd / back |
|---|---|---|---|---|
| 512 | 1.4 / 1.2 | 0.3 / 0.3 | 1.6 / 0.5 | 0.6 / 0.6 |
| 1024 | 8.5 / 6.4 | 1.8 / 2.1 | 10.5 / 2.9 | 1.7 / 1.8 |
| 2048 | 63.9 / 43.0 | 13.4 / 14.6 | 80.3 / 19.5 | 8.8 / 9.2 |

On the GPU the fast back is 2.2x faster than strip; the fast forward is
1.25x slower (each (bin, voxel) pair re-evaluates the voxel's edges up to
that bin because of the running max, over a wider voxel window). A cheaper
exact forward is open.

## Round 13: CUDA int32 accumulation, JOSEPH at nabu/ASTRA level, voxel-major fast forward

Gates quick and full (backend line checked), racecheck / synccheck /
memcheck clean; int32-accumulation runs equal to int64-only runs
(CELLSPLIT_NO_I32=1) in 648 calls. Kernel ms, L40S, N = 2048 (N = 1024), W = 14:

| kind | fwd | back |
|---|---|---|
| strip | 58.4 (7.9) | 34.2 (5.2) |
| line | 32.2 (4.3) | 20.3 (3.2) |
| nearest | 19.1 (2.6) | 4.9 (0.8) |
| joseph | 10.2 (1.4) | 7.6 (1.1) |
| strip_fast | 38.5 (5.2) | 19.3 (2.8) |
| ASTRA CUDA | 8.8 (1.7) | 9.2 (1.8) |
| nabu back | | 7.8 |

- int32 accumulation (chunks sized on the host from max |input| and max
  weight, widened to int64): 2-18% (the GPU is limited by weights and
  indexing; at W = 24 it mostly falls back to int64).
- JOSEPH back 12.0 -> 7.5 ms: 32-bit umulhi hat weight (exact when
  RJ < 2^(G+3), host-checked), compile-time power-of-two bin split, IMNMX
  clamps, 32-bit offsets. SASS: 86 instructions per angle for 4 voxels (nabu
  non-texture: 154 incl. branches and the shared fetch).
- JOSEPH forward 13.1 -> 10.2 ms (ASTRA 8.8; at N = 1024 ours 1.4 vs 1.7).
- strip_fast forward 79.9 -> 38.4 ms: voxel-major, one block per (angle, 128
  bins); each voxel's weights evaluated once and added with shared-memory
  int32 atomicAdd, widened to int64 every wint lines. Integer sums: the
  result does not depend on order (bit-exact), but it uses atomics.
- Not exercised by the gates: the JOSEPH path when RJ >= 2^(G+3).

## Round 14: AVX2 int16 path (vpmaddwd + int32 add, widened every wint steps)

Same selection rule and CELLSPLIT_NO_I16 switch as AVX-512; bit-identical
(150 calls; gates quick and full, locally and on hpc6). hpc6 (Zen 3),
N = 1024, W = 14, inputs in [-1000, 1000): NO_I16 time / int16 time =
strip 1.08-1.13, joseph 1.21-1.30, strip_fast back 1.22-1.24 (1 and 32
threads). strip_fast forward has no int16 path (as on AVX-512).

## Round 15: strip_fast GPU forward without atomics

Two-phase gather: per line, 256 voxels at a time compute their weights once
into shared memory (double-buffered), then each bin thread sums the voxels
with k0 in [k - nb + 1, k] (found by binary search) in order; one writer
per bin. No ATOM/RED in the library. Gates, racecheck, synccheck clean; 0
mismatches vs CPU in 240 random cases (60 declined: CS_ERR_UNSUPPORTED,
G 26-28 or nb > 8). Forward kernel ms, W = 14: N = 1024 8.6, N = 2048 63.4
(atomic version 38.4; strip 58.4; joseph 10.2). Kept for the rule; the
binary search per line and half-empty last chunk are the suspected cost
(not profiled); next: a per-tile start table.

## Over/under-sampling: ASTRA CUDA supersampling vs our strip (bench/bench_supersampling.py)

N = 1024, L40S, reference = our exact strip on the CPU (the area of
piecewise-constant voxels in each bin, i.e. the pixelised model itself).
ASTRA 2.2 2D CUDA has one kernel (linear interpolation); forward
DetectorSuperSampling S works; BP_CUDA ignores VoxelSuperSampling for 2D
parallel ("unused configuration options").

Sharp grain-like phantom (40 discs/squares + one-voxel lines), forward /
back relative L2 (ms in brackets):

| bin width | ASTRA S=1 | ASTRA best S (fwd) | ours strip | ours strip_fast |
|---|---|---|---|---|
| 0.5 | 2.3e-3 (4.3) / 8.5e-5 | 2.3e-3 (S=1) | 8.8e-6 (17.1) / 3.7e-8 (7.1) | 7.4e-6 (17.0) / 2.8e-7 (3.7) |
| 1 | 8.2e-4 (2.5) / 1.8e-5 | 8.2e-4 (S=1) | 3.3e-6 (8.9) / 5.0e-8 (5.3) | 4.5e-6 (9.6) / 2.5e-7 (2.9) |
| 2 | 4.7e-3 (2.0) / 2.9e-4 | 5.0e-4 (S=2, 2.9) | 1.6e-6 (5.6) / 6.7e-8 (4.3) | 2.2e-6 (7.0) / 2.0e-7 (2.1) |
| 4 | 1.2e-2 (5.4) / 9.9e-4 | 3.3e-4 (S=4, 3.1) | 8.2e-7 (4.2) / 9.0e-8 (4.1) | 1.3e-6 (7.1) / 1.5e-7 (2.0) |
| 8 | 2.4e-2 (1.4) / 2.8e-3 | 2.3e-4 (S=8, 4.3) | 4.2e-7 (3.8) / 1.2e-7 (3.8) | 8.2e-7 (8.3) / 1.4e-7 (2.0) |

Errors near grain edges track these. ASTRA's error is its interpolation
model against the pixelised model; ours is fixed-point agreement with it.
Smooth phantom: ASTRA 1e-5 .. 1e-3. Weak spots of ours: forward with fine
bins (17 ms at w = 0.5 vs ASTRA 4.3) and strip_fast forward at coarse bins.
One phantom seed; best of 3; shared machine.

## Round 16: CUDA forward, fine bins and the strip_fast start table

- STRIP forward: G consecutive bins per thread share one line walk and the
  voxel's G+1 edge values (G = 4 if DW <= R_max, 2 if DW <= 2 R_max, else 1).
  N = 1024, sharp phantom, W = 14, kernel ms: w = 0.5 19.0 -> 12.6, w = 1
  9.8 -> 8.2, w >= 2 unchanged (ASTRA S = 1: 4.4 at w = 0.5).
- strip_fast voxel-major forward: per-chunk start table instead of a binary
  search: 10-16%. Ablation at w = 0.5: the line walk alone is 4 ms of 14;
  per-voxel weights and the gather are the rest. This kernel only runs for
  w <= ~1 (uint32 positions); at w >= 2 strip_fast forward is the
  bin-major kernel, which is the one slower than strip at coarse bins.
- Gates quick and full (also with CELLSPLIT_NO_I32=1), racecheck, synccheck,
  memcheck clean; no ATOM/RED. The GPU was shared (50-100% busy) during
  this round: absolute ms swing ~2x; the ratios are within one process.

## Round 17: masked operators (one plan, per-call grain and sinogram masks)

All libraries; simple ones zero the inputs and call the plain operator;
avx512, avx2 and CUDA work only on the voxel mask's bounding box and the
selected rows (and per angle the bins the box can reach). Gates quick and
full (incl. 36 large masked-vs-plain cases per library in --full), CUDA
racecheck / synccheck clean, no ATOM/RED.

N = 2048, 2048 angles, W = 14, disc grain off-centre; seconds; "reach" =
data mask of the rows the disc can reach, "all" = no data mask; plain = full
operator. Machine busy (load ~10, GPU shared): CUDA numbers noisy.

| kind | op | disc | avx512 1 thr reach / plain | avx512 48 thr reach / plain | CUDA reach / plain |
|---|---|---|---|---|---|
| strip | fwd | 64 | 0.058 / 30.9 | 0.0078 / 0.629 | 0.0003 / 0.110 |
| strip | back | 64 | 0.052 / 17.8 | 0.0078 / 0.377 | 0.0064 / 0.095 |
| joseph | fwd | 64 | 0.033 / 5.22 | 0.0078 / 0.117 | 0.00015 / 0.025 |
| joseph | back | 64 | 0.031 / 3.74 | 0.0064 / 0.085 | 0.0006 / 0.019 |
| strip_fast | fwd | 256 | 0.280 / 15.4 | 0.0127 / 0.343 | 0.0040 / 0.137 |
| strip_fast | back | 256 | 0.166 / 7.31 | 0.0117 / 0.144 | 0.0033 / 0.047 |

Limits: 48-thread floor ~3-8 ms at d = 64 (serial box scan of the mask,
zeroing the full output x, OpenMP start); strip forward without a data mask
walks all box lines for every bin chunk (0.91 s at d = 64, 1 thread); CUDA
back on a tiny box has few blocks (splitting angles would need a reduction).

## Round 18: CPU forward of pencil-beam scans (frames plans), 2026-12-22

Before: strip, line, joseph and nearest fell back to scalar_inc on one thread,
and strip_fast scattered every voxel, so every frame visited all n^2 voxels to
fill one bin. Now src/cpu/frames.h (shared by avx2 and avx512) walks the
lines of the volume along the ray and takes the 2-16 voxels per line the bin can
reach; lanes = consecutive lines of one frame, x by gathers, one OpenMP task per
32 frames. scalar_inc has the same walk (frame_walk). The strip_fast tables are
made per frame on the stack, not for all frames in advance.

EPYC 9454, forward, ms, best of 3, bench/bench_frames.py (n steps of dty x 32
angles, angle fastest), int32 input, W = 24 (strip_fast 14):

| n | frames | kind | before, 1 / 8 thr | now, 1 / 8 / 48 thr | CUDA |
|---|---|---|---|---|---|
| 256 | 8192 | strip | 1131 / 1128 | 9.7 / 1.5 / 0.8 | 0.7 |
| 256 | 8192 | strip_fast | 880 / 113 | 11.9 / 1.7 / 1.1 | 6.2 |
| 256 | 8192 | joseph | 1532 / 1517 | 3.2 / 0.6 / 0.6 | 0.5 |
| 1024 | 32768 | strip | not run | 154 / 21.9 / 7.5 | 4.0 |
| 2048 | 65536 | strip | not run | 751 / 108 / 28.5 | 11.0 |
| 2048 | 65536 | joseph | not run | 224 / 34 / 17.0 | 8.4 |

avx2 on the same machine: 10-100% slower than avx512 on one thread, about the
same on 48. Portable code, one thread, n = 256: strip 34 ms (was 1131). Frames in
random order cost 15-75% more (cache misses along the ray). Beams wider than about 10
voxels and G > 28 use the portable walk (one thread).

Found on the way: the int16 paths of avx2 and avx512 (W <= 14; joseph and
nearest; forward and back; grid plans too) accepted |value| = 32768, but +32768
is not an int16, so exactly that value gave wrong sums. The limit is now 32767;
gate_operator and gate_cross test it.

## Round 19: back of pencil-beam scans (frames plans), CPU and CUDA, 2026-12-22

Before: every voxel looped over all frames, on CPU and CUDA: n^2 per frame.

CPU (src/cpu/frames.h, frm_back): the walk of forward (same code, frm_walk),
adding w y instead of summing w x. Lanes are different lines, so no two lanes
write the same voxel; the up to 4 neighbours on a line are written by one 256
bit load-add-store after a transpose (no scatter instructions). Frames that walk
rows add into a padded copy of x, the others into a padded transposed copy; a
thread owns a band of at most 64 lines of one copy and does all the frames there.
That is one writer per element, and the band stays in L2, so the order of the
frames hardly matters. Then x = copy + copy' in the masks. Bands of 32, 64, 128:
equal within noise on 8 and 48 threads, 32 slower on one (n = 2048, joseph, 407 /
299 / 260 ms). Huge pages for the copies: joseph 85 -> 63 ms on 8 threads, 46 ->
28 on 48. The walk now also skips lines whose beam misses the box of the mask.

CUDA (back_frames_kernel): coarse tiles of 128^2 voxels get one bit per frame that
can reach them; each 8^2 tile tests the frames of its coarse tile; each voxel
sums over those left. The tests are single precision with a margin, the weights
exact. Kernel ms, n = 2048, 65536 frames, strip: tiles 16/128 9.4, 16/64 9.8,
8/64 6.9, 8/128 6.5. Without the coarse step (tiles of 16)
37 with the copies, against 13 for 16/128.
1048576 frames: 127 ms (148 with the copies).

Package: outputs from np.empty, not np.zeros. numpy asks for huge pages only for
the first; a fresh 32 MB output cost 20 ms of page faults.

EPYC 9454 + L40S, back, ms, best of 3, bench/bench_frames.py as in round 18:

| n | frames | kind | before, 1 / 8 thr | now, 1 / 8 / 48 thr | CUDA before | CUDA now |
|---|---|---|---|---|---|---|
| 256 | 8192 | strip | 1469 / 184 | 10.4 / 2.7 / 1.8 | 14.7 | 0.6 |
| 256 | 8192 | joseph | - / 68 | 4.1 / 1.4 / 0.8 | 2.6 | 0.5 |
| 1024 | 32768 | strip | not run | 169 / 29 / 12.4 | 184 | 3.1 |
| 2048 | 65536 | strip | not run | 680 / 113 / 38 | 1302 | 14 |
| 2048 | 65536 | strip_fast | not run | 668 / 120 / 38 | 714 | 33 |
| 2048 | 65536 | joseph | not run | 283 / 78 / 25 | 295 | 11 |

Random order, n = 2048, 8 threads: strip 136, joseph 127. Portable code, one
thread, n = 256: strip 38, joseph 31. Six planted bugs (box, mirrored lines,
bands, both reach tests, sets of frames) all fail the gates; the last one only
the new case of 140000 frames in gate_cross.
