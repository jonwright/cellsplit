"""'fast' family (oracle/fast_tomo2d.py) against the exact strip weights.

Random angles (including 0, 45, 90 deg and near them), bin widths 1, 0.37, 2.3
and 8 voxels (over- and under-sampling), random voxel positions: max |fast -
exact| per weight in units of 2^-W (and as a fraction of a voxel), negative
weights, voxels whose weights do not sum to 2^W, and the same for the
largest int32 intermediate of the evaluation.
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


def run(rng, width, nangle=60, nvox=60, G=24, W=14):
    one = 1 << W
    DW = O.llround(width * 2 ** G)
    E0 = O.llround(-50 * width * 2 ** G)
    worst = F(0)
    nneg = nsum = 0
    big = 0                                    # largest |int32 intermediate| seen
    for i in range(nangle):
        th = [0.0, math.pi / 4, math.pi / 2, 1e-3, math.pi / 2 - 1e-3][i] if i < 5 else rng.uniform(0, math.pi)
        fr = O.Frame(th, G, FT.WT)
        ff = FT.FastFrame(fr, E0, DW, W)
        for s0, e0_, M, tab in ff.pieces:
            for xn in (0, 1 << 14, 1 << 15):
                for c0, c1, c2 in tab:
                    inner = c1 + ((xn * c2) >> 15)
                    big = max(big, abs(xn * c2), abs(xn * inner))
        for _ in range(nvox):
            t = rng.randint(-20 * 2 ** G, 20 * 2 ** G)
            k0, Fq = ff.locate(t)
            Ph = ff.Phi(Fq)
            fw = {k0 + j: Ph[j + 1] - Ph[j] for j in range(ff.nb)}
            nneg += sum(1 for w in fw.values() if w < 0)
            nsum += sum(fw.values()) != one
            for k in range(k0 - 1, k0 + ff.nb + 1):
                e0, e1 = E0 + k * DW, E0 + (k + 1) * DW
                ex = exact_phi(fr, e1 - t) - exact_phi(fr, e0 - t)
                worst = max(worst, abs(F(fw.get(k, 0), one) - ex))
    print("fast v2 width %-5g W=%d: max |fast - exact| %.2e of a voxel (%.2f ulp of 2^-%d); "
          "largest int32 intermediate 2^%.2f; negative %d; sum != 2^W %d"
          % (width, W, float(worst), float(worst * one), W, math.log2(max(big, 1)), nneg, nsum))
    assert nneg == 0 and nsum == 0 and big < 2 ** 31
    return float(worst)


if __name__ == "__main__":
    rng = random.Random(31)
    for width in (1.0, 0.37, 2.3, 8.0):
        run(rng, width)
    run(rng, 1.0, W=12)
