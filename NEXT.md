# Picking up again

State on 2026-12-22. Read this first, then
DEVELOP.md (rules, gates, roles, precision tiers, "no atomics", why stored
matrices lose), TUNING.md (every measured round, rounds 1-17) and MATH.md.

## Where things are

- Math: MATH.md; exact Fraction checks in `checks/` (also against
  O'Rourke's convconv, ASTRA and pyFAI).
- Specification = integer oracles in `oracle/`:
  `fixed_tomo2d.py` (strip, line, nearest, joseph), `fast_tomo2d.py` (kind
  CS_STRIP_FAST, v2: per-angle piecewise quadratic of the in-bin offset,
  int32, W <= 14), `fixed_powder1d.py` (1D powder, bslz4_to_sparse layouts).
- C API: `include/cellsplit/tomo2d.h` (plans, forward/back, masked
  forward/back, CSR/CSC export, sizes, lost) and `powder1d.h`.
- Code (`make`): scalar_inc (portable reference and shared plan code), avx2,
  avx512 (fastest CPU; int16 VNNI path), powder, cuda (L40S tuned), cpu (the
  dispatcher), python. Parked experiments in `attic/`.
- Gates: `make -j6 check`, `make check-cpu` without a GPU, `FULL=--full` for
  larger sizes. Read the `backend:` line of every run.

## Results worth remembering (details in TUNING.md)

- Single core: avx512 beats ASTRA CPU ~3x on strip and line.
- 48 cores vs L40S: GPU 6-10x faster, as expected from hardware.
- GPU: joseph back 7.6 ms at N = 2048 (nabu 7.8, ASTRA 9.2); forward
  1.5-3x slower than ASTRA. Over/under-sampled data (bin width != voxel):
  ASTRA errors 2e-4 .. 2e-2 on a sharp phantom (its 2D BP ignores
  supersampling), ours < 1e-5.
- Stored sparse matrices lose to recomputation on CPU and GPU for regular
  grids (memory traffic + scattered reads; perf-confirmed); the export is
  kept for debugging and for powder (bslz4_to_sparse layouts, exact round
  trip done).
- Masked operators (grain ROI): 9-650x faster than the full operator.

## Python package (branch python-package, 2026-12-22)

Decided by the user: scalar, scalar_bf and simd retired to attic/; the package
is `cellsplit`; integers only, with floats through an explicit scale
(`quantize`, `Plan.to_float`); C and CUDA both in the first version, with
cross checks that they match.

- `tools/build_extension.py` builds libcellsplit.so (src/cpu/dispatch.c picks
  avx512 / avx2 / scalar_inc at run time, CELLSPLIT_ISA), libcellsplit_cuda.so
  and the two c2py23 modules from the same objects.
- `src/python/glue.c` holds the c2py23 spec and the buffer length checks;
  `tools/regenerate_wrapper.py` makes the two wrappers from it (c2py23 0.6.1).
- A plan has the same bytes in both libraries, so one Plan runs on either.
- `tests/gate_cross.py`: scalar == avx2 == avx512 == cuda; no GPU or a declined
  plan is a failure. `tests/test_package.py`: the Python layer, 2.7 and 3.
- API: cs_version, cs_isa, cs_tomo2d_shape, cs_powder1d_shape, CS_ERR_DEVICE;
  cs_powder1d_plan takes nthreads.

CPU forward on frames plans walks along the ray (round 18): O(n) per frame.
back on frames plans still visits all n^2 voxels per frame, on CPU and CUDA, and
is now 50-170 times slower than forward on the CPU: the next thing to do for pencil-beam
reconstruction. Idea, one writer per voxel kept: frames that walk rows add into
x, a thread owning a band of rows; frames that walk columns add into a
transposed copy, a thread owning a band of columns; then add the two.

To do: wheels for other machines (manylinux container, CI), device arrays (each
CUDA call copies its input and output between host and GPU), aarch64 / ppc64le
(portable code only, untested).

Open technical items (lower priority):
- CUDA forward speed vs ASTRA (fine bins; strip_fast forward at coarse bins
  uses the bin-major kernel).
- Masked operators: 48-thread floor 3-8 ms (serial mask box scan, zeroing
  the full output); strip forward without a data mask; CUDA back on tiny
  boxes.
- Fast (piecewise) LINE and NEAREST in the same framework.
- Beam profile kernel (MATH.md section 7: K(omega, u) table), the beam tail
  operator, omega sweep, 3D (diffraction spots), irregular trajectories on
  the GPU (pre-sort frames into (omega, dty) bins).
- A test for the CUDA JOSEPH path with RJ >= 2^(G+3) (not exercised).
- Positivity proof for the 2D->1D branch switch; beam-centre pixel in powder.

## Environment notes (ESRF; adapt on another machine)

- Python with numpy, scipy, astra 2.2, pyFAI 2025.3, cupy, pycuda, blosc2:
  the jupyter-slurm conda env on /cvmfs/hpc.esrf.fr; nvcc 12.6, gcc 13.3.
- Newer nabu (2025.2.4): /cvmfs/tomo.esrf.fr/software/packages/ubuntu24.04/
  x86_64/tomotools/2026_03_05_stable (module load refuses inside a conda env).
- Sources for reading: ~/git/astra-toolbox (GPLv3: ideas only, no code into
  this MIT repo), ~/git/nabu (MIT: structure may be adapted with credit).
- perf needs /proc/sys/kernel/perf_event_paranoid <= 2; GPU counters (ncu)
  are not permitted (needs a driver option and reboot): use cuobjdump -sass
  and experiments instead.
- Other CPUs via Slurm partition `low`: hpc6 = AMD EPYC 75F3 (Zen 3, AVX2
  only), hpc5 = Xeon Gold 6248 (AVX-512); no perf there; write outputs to
  the shared filesystem (e.g. build/slurm/).
- O'Rourke's code: `sh checks/orourke/build.sh` (fetches from the author's
  page; pass a local tarball if TLS fails).

## Working method that worked

The lead writes math, oracle, header and gates and commits them first;
agents implement in their own directories against the gates, never editing
the spec or tests; the lead reruns the gates (reading the backend line),
records each round in TUNING.md and commits. Cheaper agents for
benchmarks and mechanical ports; the stronger one for bit-exact SIMD/CUDA.
