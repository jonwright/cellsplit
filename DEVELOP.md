# Developing cellsplit: framework, gates, roles

Goal of the first milestone: 2D parallel-beam radon / iradon (strip, line,
nearest) on CPU, bit-exact to the oracle, faster than ASTRA CPU.

## Layers and who owns them

| layer | where | owner | may change |
|---|---|---|---|
| math, exact (Fractions) | `MATH.md`, `checks/` | lead | lead only |
| integer oracle = the spec | `oracle/fixed_tomo2d.py`, checked by `checks/check_fixed_tomo2d.py` | lead | lead only |
| C API | `include/cellsplit/*.h` | lead | lead only |
| gates (tests) | `tests/` | lead | lead only |
| implementations | `src/<variant>/` | implementer agents | yes, within a variant |
| benchmarks | `bench/`, results in `bench/results.jsonl` | harness: lead; runs: anyone | append only |

An implementer never edits the oracle, the headers or a gate to make a test
pass. A disagreement with the oracle is reported to the lead, with the
smallest input that shows it.

## Gates (all must pass; integers, so pass means equal)

1. `bitexact`: matrix export == oracle matrix, entry by entry, on random
   small problems (grid and arbitrary frames, all kernels, ROI and full).
2. `operator`: forward(x) == M x and back(y) == M^T y, exactly.
3. `adjoint`: <A x, y> == <x, A^T y> as integers, on larger problems
   where the oracle is too slow.
4. `consistency`: every variant (scalar, AVX-512, threads, CUDA) and every
   path (stored matrix, on the fly; ROI vs full, cut to the ROI) gives
   identical output bits. Thread count must not change a bit.
5. `conservation`: each voxel's strip weights sum to 2^W minus the
   recorded weight lost off the detector.
6. `astra`: scaled to float, against ASTRA CPU at its float32 level
   (bounds in MATH.md 4b, measured, not tuned).

Read the "backend:" line of every gate run: an environment variable that did
not reach the process silently tests the default (CPU) library instead
(it happened: a CUDA bug "passed" that way). Use `make check` /
`make check-cuda`, which set the backend on the same command line. The name in
brackets, e.g. `[avx2]`, is what the library itself reports (cs_isa).

7. `cross` (tests/gate_cross.py): scalar == avx2 == avx512 == cuda on larger
   problems than the oracle can do, with the plan of either library on all.

The C variants are compared with the oracle through a ctypes shim. The oracle
is slow, so gates 1-2 use small problems; gates 3-4 compare variants to the
scalar C at full size.

## Benchmark protocol (`bench/`)

- Fixed problem set: N = 256, 512, 1024, 2048; angles = N; det = N, width 1;
  strip and line; forward and back. Pencil-beam trajectory: random
  (omega, dty) list of the same size. Grain ROI: 64 x 64 in N = 1024.
- Baseline measured on this machine: `bench/astra_baseline.py`
  (AMD EPYC 9454, 48 cores; ASTRA 2.2.0 CPU is single-threaded):

  | N = angles | line FP / BP | strip FP / BP |
  |---|---|---|
  | 256 | 0.070 / 0.059 s | 0.172 / 0.169 s |
  | 512 | 0.548 / 0.461 s | 1.367 / 1.350 s |
  | 1024 | 4.41 / 3.82 s | 10.98 / 10.88 s |

  That is 2.4e8 (line) and 9.8e7 (strip) voxel-angles per second, one core.
- Every result line records: variant, git hash, compiler and flags, threads,
  problem, best of 5 wall time, and whether the gates passed for that build.
  Report single-thread and all-thread numbers separately: beating a
  single-threaded ASTRA with 48 threads says little by itself.

## Roles

- **Lead** (Opus): math, oracle, headers, gates, bench harness; reviews
  every diff; decides what is merged.
- **Implementers** (Sonnet): one variant each, from the spec, until all
  gates pass. Then tuning tasks.
- **Helpers** (Haiku): mechanical work: build files, ctypes bindings,
  running benches, collecting results, bisecting a failing seed.

## Order of work

1. Scalar C (`src/scalar/`), all gates passing. Nothing else starts before.
2. Threads (OpenMP), one writer per output, bit-identical to scalar.
3. SIMD only after 1 and 2: SSE4.1, AVX2 and AVX-512 variants, each passing
   every gate on its own; runtime dispatch on the CPU's features, with a
   way to force each variant so all three are tested on this machine.
   Examples of the style: `../bslz4_to_sparse-dev`.
4. CUDA, bit-identical to the CPU; the ctypes/fatbin CUDA wrapper in
   `../bslz4_to_sparse-dev/src/cuda` may be borrowed.
5. Python bindings with c2py23, as in `../bslz4_to_sparse-dev`, after the
   kernels work. Hence the C89-shaped calls. Until then the gates use a
   throwaway ctypes shim in `tests/`.

Target: single-core speed similar to or better than ASTRA CPU (table above);
SIMD/FMA may be needed for that.

## Tuning loop

1. A tuning round names 2-4 strategies, one agent each, each in its own
   worktree and `src/<variant>/`.
2. A variant enters `bench/results.jsonl` only after all gates pass.
3. The lead keeps a variant if it is faster on the problem set, or on a
   problem class (e.g. ROI), and records why in `TUNING.md`; losers are
   recorded too, with the number that ruled them out.

Candidate strategies for 2D radon / iradon on CPU:

- loop order: angle-major (forward, one writer per sinogram row) vs voxel
  tile-major (back, one writer per voxel); never atomics;
- traversal per angle along rows or columns, whichever is closer to the
  ray (row runs vs column runs; switch at 45 deg);
- bin index stepped incrementally along a row (no division) vs a per-frame
  reciprocal;
- SIMD across voxels in a row (16 x i32 or 8 x i64 lanes) vs across angles;
- branch-free phi (clamps) vs branches;
- tiles of angles x voxel rows sized to L1/L2;
- weights in 32-bit where the bit budget allows (W, G of 12-16).

## Bit budget (fixed point, 2D strip)

W = G = 24 (oracle default): reciprocal products < 2^(W+G+2) = 2^50;
phi and chord errors measured < 2 and < 3.4 ulp (`check_fixed_tomo2d`).
Operator values must be below `oracle.bound(W, max_terms)` so i64 sums are
exact; the plan computes max_terms and rejects larger inputs.

Known: the LINE kernel is ill-conditioned within about 0.1 deg of a multiple
of 90 deg (ramp width -> 0): the weight's derivative with respect to position
is 1/(ramp width). At theta = 2 pi - 0.0012 the oracle differs from ASTRA
by 7e-4 (5779 float32 eps), from the angle and positions rounded to 2^-24.
STRIP is not affected (23 eps). More angle bits than position bits would
reduce it; not decided.

## Precision tiers (decided 2026-10-28)

The exact oracle (Fractions, `checks/`) is the one answer. Every implementation
is an approximation of it, in a family with a declared tier. The accurate
kernels (fixed-24) are kept; faster families are added beside them.

| tier | max error per weight vs exact | notes |
|---|---|---|
| exact | 0 | rational oracle |
| fixed-24 | <= 2^-22 | current integer code; reference implementation of its family |
| fast | <= 2^-12 (proposed) | per-angle polynomial "peak shape function"; int16/VNNI |
| bf16 | <= 2^-8 | |
| fp8 | <= 2^-4 | about Joseph's model error; only if much faster |

Model error of the cheap kernels against exact strip (max per weight, voxel
units, bins 1 voxel): line 0.31-0.50, Joseph 0 (at 0 deg) to 0.50 (45 deg),
nearest 0.50. Limits are to be confirmed against what the first polynomial
version reaches.

Hard requirements in every tier:
- exact transpose: forward and back use bitwise the same weights;
- exact conservation: a voxel's weights over a complete detector sum to 1
  exactly in the family's number format (differences of one cumulative
  function, or the remainder in the last bin);
- results independent of the thread count.

Gates per family: bit-exact against the family's own reference; accuracy
against the exact oracle at the tier's limit; the invariants above.

Batching: weights shared by many slices (parallel-beam z-stacks) would make
the weight cost negligible and suit tensor cores. Grain maps do not have
this: their batch is the peaks of a grain, each with its own angle (a frames
list). So instruction count per weight stays the lever for grain maps.
GPU port of the fast family only if it wins on CPU.

## Stored sparse matrices: kept for export and debugging, not for speed (2026-10-28)

Measured (TUNING.md "Stored matrix vs on the fly", bench/spmv_vs_otf.png,
bench/bench_gpu_spmv.py): for regular-grid tomography, applying a stored
CSR/CSC matrix is slower than recomputing the weights, on CPU and GPU:
- CPU, 48 threads: joseph and nearest on the fly 2-7x faster at every N;
  stored wins only for strip at N <= 512 (at most 1.4x; 1.9x on one thread).
- GPU (L40S, cuSPARSE at 83% of VRAM bandwidth): stored 2.4-11x slower than
  our CUDA kernels; strip at N = 1024 already needs 37 GB of 46.
- Size: strip at N = 2048 is 110 GB per direction (u16 weights).

Why: a stored nonzero costs ~6 bytes (u16 weight + int32 index), i.e. 5-13
bytes per voxel-angle, streamed from DRAM, and its reads of the input vector
follow the matrix, not the memory layout (a ray's voxels are a volume row
apart). On the fly needs 2-23 instructions per voxel-angle (perf, AVX-512),
each over 16 lanes, reading x and y from L1 windows in tile order. 48 cores
issue those instructions faster than DRAM can deliver the matrix bytes. The
matrix is also highly redundant (per angle the weights depend only on a
voxel's offset within a bin; it compresses 10-100x), which is the structure
recomputation exploits. Measured with perf (TUNING.md): the stored apply takes ~6
instructions and 5.5-6 cycles per nonzero at IPC ~1, with 0.65-0.8 L2 misses
per nonzero, mostly scattered input reads; tiling the voxel order halves the
forward, which is still 2-3.5x slower than recomputing.

So: iterative methods (EM) recompute every iteration. The matrix export
(cs_tomo2d_csr/csc/sizes) stays, for export and for debugging: it lets anyone
trace the exact integers every kernel uses. Exceptions where storing may
still pay, not measured: a matrix that fits in cache (small grain ROI), and
static irregular geometry where weights are expensive (powder: the
bslz4_to_sparse layouts of include/cellsplit/powder1d.h).

## No atomics; one writer per output (decided 2026-10-28)

Every output element is written by exactly one thread, in a fixed order, on
CPU and GPU; no atomic operations. Reasons: an atomic stands in for a
reduction whose structure is known (gather instead); portability (shared-
memory atomics are emulated before sm_50); and the reference codes do the
same: ASTRA 2.2's CUDA kernels contain no ATOM/RED instruction (cuobjdump of
libastra.so.0, 1330 kernels; no atomic* in its cuda/ sources) and nabu's
projectors (proj.cu, backproj.cu) use none (only histogram.cu does).
Check: `cuobjdump -sass build/libcellsplit_cuda.so | grep -c -E "ATOMS?\.|RED\."` is 0.
