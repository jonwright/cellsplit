# cellsplit

To pick up the work: see [NEXT.md](NEXT.md).

Split source cells (detector pixels, sample voxels) over destination bins or
points: tomographic projection and powder rebinning as one operation.
Integer (fixed point) arithmetic for the splitting.

Status: math and the integer oracle; C in progress. See [MATH.md](MATH.md),
[DEVELOP.md](DEVELOP.md) (framework, gates, roles), `oracle/` (the bit-exact
specification) and `include/cellsplit/` (the C API). `checks/` holds exact (Fraction)
checks of each formula: `cd checks && python check_2d1d.py` etc.

Independent ground truth from O'Rourke's *Computational Geometry in C*:
`sh checks/orourke/build.sh` (fetches and builds `convconv` outside the
repository; see the script for source and licence), then
`cd checks && python check_orourke.py`.

Cross-checks against other codes (each reports its own numbers, MATH.md 4b, 4c):
`cd checks && python check_astra.py` (ASTRA strip and line matrices) and
`python check_pyfai.py` (pyFAI full-split CSR/CSC, 1D and 2D, regular and
distorted detector). `python check_kernel.py`: rectangular voxel trapezoid,
exact, and the beam kernel K(omega, u) interpolated across angle.
