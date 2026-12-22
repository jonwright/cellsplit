# attic

Parked experiments, kept for reference; not built, not tested.

- `omp_inc/tomo2d.c`: OpenMP threads on the scalar_inc code (round 2,
  stopped: "no sense threading code that is not vectorised"). Predates the
  JOSEPH and STRIP_FAST kinds.
- `symmetric_angles_avx512.patch`: unfinished weight sharing between
  symmetric angles in src/avx512 (stopped: real scans are rarely centred on
  the rotation axis, so the symmetry seldom applies). Against commit a9004c1.
- `scalar/`, `scalar_bf/`, `simd/` (retired 2026-12-22, last gated at 62b25e0):
  the first plain C version, its branch-free auto-vectorised form, and the
  first per-ISA kernels with GCC target pragmas. scalar_inc is the portable
  code that is kept; avx2 and avx512 replaced the others. Rounds in TUNING.md.
