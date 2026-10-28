"""The powder 1D integer oracle (oracle/fixed_powder1d.py) against exact
Fractions of the same float inputs, and against pyFAI's full-split CSR.

1. Random quadrilateral pixels (convex, some degenerate: zero width in x, ties
   at bin edges), random regular bins: max |oracle - exact| per weight in ulp
   of 2^-W, negative weights, pixels whose in-range weights do not sum to
   2^W - lost.
2. pyFAI geometry of check_pyfai (Pilatus100k, beam centre on the detector):
   oracle / 2^W vs pyFAI FullSplitCSR_1d coefficients, in float32 eps, for
   random pixels, chi-crossing pixels and the beam-centre pixel separately.
"""
import math
import os
import random
import sys
from fractions import Fraction as F
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "oracle"))
import fixed_powder1d as P
from check_2d1d import V

EPS32 = 2.0 ** -23


def exact_weights(corners, x0, dx, nbins):
    """Exact fractions per bin with the oracle's definition (|area| split), from the
    exact values of the given floats (no rounding at all)."""
    xs = [(F(float(c[0])) - F(x0)) / F(dx) for c in corners]
    ch = [F(c) for c in P.unwrap([c[1] for c in corners])]
    pts = list(zip(xs, ch))

    def a2(p, q, r):
        return abs((q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1]))
    a1, a2_ = a2(pts[0], pts[1], pts[2]), a2(pts[0], pts[2], pts[3])
    s1 = a1 / (a1 + a2_) if a1 + a2_ else F(1, 2)
    tris = [(s1, sorted((xs[0], xs[1], xs[2]))), (1 - s1, sorted((xs[0], xs[2], xs[3])))]

    def phi(e):
        tot = F(0)
        for s, t in tris:
            if t[2] == t[0]:
                tot += s * (1 if e > t[0] else 0)
            else:
                tot += s * V(t, F(1), F(e))
        return tot
    k0, k1 = int(math.floor(min(xs))), int(math.floor(max(xs)))
    return {k: phi(k + 1) - phi(k) for k in range(k0, k1 + 1) if 0 <= k < nbins}


def random_pixel(rng):
    cx, cy = rng.uniform(5, 60), rng.uniform(-math.pi, math.pi)
    w, h = rng.uniform(0.05, 3.0), rng.uniform(1e-4, 0.05)
    th = rng.uniform(0, 2 * math.pi)
    c, s = math.cos(th), math.sin(th)
    pts = []
    for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        u, v = u * w / 2 * rng.uniform(0.7, 1.3), v * h / 2 * rng.uniform(0.7, 1.3)
        pts.append((np.float32(cx + c * u - s * v * 30), np.float32(cy + s * u / 30 + c * v)))
    return pts


def check_random(rng, n=3000, G=24, GC=24, W=24):
    one = 1 << W
    worst = F(0)
    nneg = nsum = 0
    for i in range(n):
        corners = random_pixel(rng)
        if i % 10 == 0:                       # ties: a corner exactly on a bin edge
            corners[1] = (np.float32(math.floor(float(corners[1][0]))), corners[1][1])
        if i % 37 == 0:                       # zero width in x
            x = corners[0][0]
            corners = [(x, c[1]) for c in corners]
        x0, dx, nbins = 0.0, rng.choice([1.0, 0.5, 0.25, 0.1]), 1000
        x0 = rng.uniform(-0.5, 0.5)
        pix = P.Pixel(corners, x0, dx, G, GC, W)
        ent, lost = pix.weights(nbins)
        nneg += sum(1 for _, w in ent if w < 0)
        nsum += sum(w for _, w in ent) + lost != one
        ex = exact_weights(corners, x0, dx, nbins)
        got = dict(ent)
        for k in set(ex) | set(got):
            worst = max(worst, abs(F(got.get(k, 0), one) - ex.get(k, F(0))) * one)
    print("fixed powder1d G=%d W=%d: %d pixels, max error %.2f ulp, negative weights %d, sum+lost != 2^W %d"
          % (G, W, n, float(worst), nneg, nsum))
    assert nneg == 0 and nsum == 0
    return float(worst)


def check_pyfai(nbins=200, nsample=1500, seed=11):
    import pyFAI
    import scipy.sparse
    from pyFAI.ext.splitPixelFullCSR import FullSplitCSR_1d
    import check_pyfai as CP
    pos = CP.geometry()
    flat = pos.reshape(-1, 4, 2)
    npix = len(flat)
    r = FullSplitCSR_1d(pos, bins=nbins)
    A = scipy.sparse.csr_matrix((r.data, r.indices, r.indptr), shape=(nbins, npix)).tocsc()
    rng = random.Random(seed)
    groups = CP.groups(pos, rng, nsample)
    x0, dx = float(r.pos0_min), float(r.delta)
    for name, idx in groups:
        worst = 0.0
        for i in idx:
            ent, lost = P.Pixel(flat[i], x0, dx, 24, 24, 24).weights(nbins)
            ours = np.zeros(nbins)
            for k, w in ent:
                ours[k] = w / 2.0 ** 24
            worst = max(worst, np.abs(ours - A[:, i].toarray().ravel()).max() / EPS32)
        print("  pyfai %s %-12s %4d pixels: max |oracle - pyFAI| %.3g float32 eps"
              % (pyFAI.version, name, len(idx), worst))


if __name__ == "__main__":
    rng = random.Random(23)
    check_random(rng)
    check_random(rng, n=1000, G=16, GC=16, W=15)
    check_pyfai()
