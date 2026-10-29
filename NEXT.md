# Picking up again

State on 2026-10-29 (commit after eea396d). Read this first, then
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
- Libraries (`make all cuda powder`): scalar, scalar_inc (portable reference
  and shared plan code), scalar_bf, simd, avx2, avx512 (fastest CPU; int16
  VNNI path), cuda (L40S tuned), powder. Parked experiments in `attic/`.
- Gates: `make check` (all CPU libraries), `make check-cuda`,
  `python3 tests/gate_powder.py`; add `--full` for larger sizes. Read the
  `backend:` line of every run.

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

## Next steps (agreed direction, not started)

Decisions needed from the user before starting (asked, not yet answered):
1. Retire scalar, scalar_bf, simd to attic/ (keep scalar_inc, avx2, avx512,
   cuda)?
2. Python package / module name (`cellsplit`?).
3. Python layer: integers only (as the C API), or also float arrays with an
   explicit scale?

Then:
1. One CPU library with runtime dispatch (avx512 / avx2 / scalar_inc),
   CELLSPLIT_ISA override; CUDA a separate library loaded only with a GPU.
2. API clean-up: naming, nthreads everywhere (cs_powder1d_plan lacks it),
   error codes, a version query; keep calls C89-shaped.
3. c2py23 wrappers as in ../bslz4_to_sparse-dev (spec block in the C file,
   generated wrapper, c2py_loader.py; its ctypes/fatbin CUDA loader in
   src/cuda). A thin Python layer (plan objects, numpy in/out). Run the
   existing gates through the wrappers as a third backend.
4. Packaging (pyproject/setup like bslz4_to_sparse) and README (API,
   precision tiers, measured speeds).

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
