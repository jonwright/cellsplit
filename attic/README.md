# attic

Parked experiments, kept for reference; not built, not tested.

- `omp_inc/tomo2d.c`: OpenMP threads on the scalar_inc code (round 2,
  stopped: "no sense threading code that is not vectorised"). Predates the
  JOSEPH and STRIP_FAST kinds.
- `symmetric_angles_avx512.patch`: unfinished weight sharing between
  symmetric angles in src/avx512 (stopped: real scans are rarely centred on
  the rotation axis, so the symmetry seldom applies). Against commit a9004c1.
