"""'fast' family (oracle/fast_tomo2d.py) against the exact strip weights.

Random angles (including 0, 45, 90 deg and near them), bin widths 1, 0.37, 2.3
and 8 voxels (over- and under-sampling), random voxel positions: max |fast -
exact| per weight in units of 2^-W (and as a fraction of a voxel), negative
weights, voxels whose weights do not sum to 2^W, and the same for the
fixed-24 oracle for comparison.
"""
import math
import os
import random
import sys
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "oracle"))
import fixed_tomo2d as O
import fast_tomo2d as FT
from check_fixed_tomo2d import exact_phi


def run(rng, width, nangle=60, nvox=60, G=24, W=24, FB=16):
    one = 1 << W
    DW = O.llround(width * 2 ** G)
    E0 = O.llround(-50 * width * 2 ** G)
    worst_fast = worst_fix = F(0)
    nneg = nsum = 0
    for i in range(nangle):
        th = [0.0, math.pi / 4, math.pi / 2, 1e-3, math.pi / 2 - 1e-3][i] if i < 5 else rng.uniform(0, math.pi)
        fr = O.Frame(th, G, W)
        ff = FT.FastFrame(fr, E0, DW, FB)
        for _ in range(nvox):
            t = rng.randint(-20 * 2 ** G, 20 * 2 ** G)
            fw = dict(ff.weights(t))
            nneg += sum(1 for w in fw.values() if w < 0)
            nsum += sum(fw.values()) != one
            k0 = (t - fr.R - E0) // DW
            for k in range(k0 - 1, k0 + ff.nb + 1):
                e0, e1 = E0 + k * DW, E0 + (k + 1) * DW
                ex = exact_phi(fr, e1 - t) - exact_phi(fr, e0 - t)
                worst_fast = max(worst_fast, abs(F(fw.get(k, 0), one) - ex))
                worst_fix = max(worst_fix, abs(F(fr.phi(e1 - t) - fr.phi(e0 - t), one) - ex))
    print("fast tomo2d width %-5g FB=%d: max |fast - exact| %.2e of a voxel (%.0f ulp of 2^-%d); "
          "fixed-24 %.1e; negative %d; sum != 2^W %d"
          % (width, FB, float(worst_fast), float(worst_fast * one), W, float(worst_fix), nneg, nsum))
    assert nneg == 0 and nsum == 0
    return float(worst_fast)


if __name__ == "__main__":
    rng = random.Random(31)
    for width in (1.0, 0.37, 2.3, 8.0):
        run(rng, width)
    run(rng, 1.0, FB=12)
    run(rng, 1.0, FB=20)
