# cellsplit

Split source cells (detector pixels, sample voxels) over destination bins:
tomographic projection and powder rebinning as one operation, in exact integer
arithmetic. The CPU and CUDA versions give identical numbers, bit for bit.

## Install

    pip install .        # needs gcc; builds the CUDA module if nvcc is on the PATH

`CELLSPLIT_CUDA=yes` makes a missing `nvcc` an error, `no` leaves CUDA out. One
build serves Python 2.7 and 3. The CUDA module needs only the NVIDIA driver at
run time. In a checkout, `make` builds in place.

## Use

```python
import numpy as np, cellsplit

theta = np.linspace(0, np.pi, 720, endpoint=False)
plan = cellsplit.grid_plan((512, 512), theta, ndet=512)   # regular detector
# or one bin per frame, any scan: cellsplit.frames_plan(shape, theta, dty, width)

y = plan.forward(x)                      # x: integers; y = A x, int64
y = plan.forward(x, backend="cuda")      # the same numbers
b = plan.back(y32, backend="cuda")       # x = A^T y, the exact transpose
g = plan.forward(x, vmask=grain, dmask=its_peaks)   # only one grain: much faster

xi, scale = cellsplit.quantize(volume, plan.bounds[0])    # floats: explicit scale
sino = plan.to_float(plan.forward(xi), scale)
```

- Weights are integers in units of 2^-W; inputs must stay within `plan.bounds`
  (an error, never an overflow). Floats are refused: use `quantize`.
- `backend="cuda"` runs on the GPU or raises `CellsplitError`; it never falls
  back to the CPU. `cellsplit.cuda_status()` says why it is not available.
- The CPU code picks AVX-512, AVX2 or portable C; `CELLSPLIT_ISA=scalar|avx2|avx512`
  forces one. The portable code is single-threaded.
- Pencil-beam scans (`frames_plan`): `forward` and `back` visit only the voxels
  near each ray, on the CPU and on CUDA. Frames can come in any order. `strip_fast`
  gains little there (CPU `forward` up to 25%, otherwise nothing) and is slower
  than `strip` on CUDA.
- Kinds: `strip` (exact area), `strip_fast` (within 2^-12 of it at W = 14, its maximum),
  `line`, `joseph`, `nearest`.
- `cellsplit.powder_plan` builds 1D powder matrices in the layouts
  bslz4_to_sparse reads (CPU only: they are built once per geometry).

From C: `include/cellsplit/tomo2d.h` and `powder1d.h`, with
`build/libcellsplit.so` or `build/libcellsplit_cuda.so`.

## Tests

`make -j6 check` runs everything (`check-cpu` without a GPU, `FULL=--full` for
larger sizes): each instruction set, the Python modules and CUDA against the
integer oracle, and `tests/gate_cross.py`: scalar == AVX2 == AVX-512 == CUDA.

## More

[MATH.md](MATH.md) the formulas; [DEVELOP.md](DEVELOP.md) rules, gates, precision
tiers; [TUNING.md](TUNING.md) measured speeds; [NEXT.md](NEXT.md) state and plans.
`oracle/` is the bit-exact specification; `checks/` has exact (Fraction) checks of
each formula and comparisons with ASTRA, pyFAI and O'Rourke's `convconv`
(`sh checks/orourke/build.sh` fetches it).
