"""2D -> 1D in fixed point (Python ints standing in for u64/i64), measured.

The weight fraction of a triangle in bin [a_k, a_k+1) depends only on its three
projected positions x0 <= x1 <= x2:
    phi(a) = r1 * r2              r = (a - x0)/(x1 - x0), (a - x0)/(x2 - x0)
    phi(a) = 1 - q1 * q2          q = (x2 - a)/(x2 - x0), (x2 - a)/(x2 - x1)
Each ratio is in [0, 1] and is computed as an integer floor division to w bits.
Weights are differences of phi at consecutive edges, so they telescope.

Inputs are float64 positions far from the origin (as from a calibration),
made local by subtracting x0, then quantised to f fractional bits.
Reports: widest intermediate, max error vs exact in units of 2^-w,
whether every triangle's weights sum to exactly 2^w, and negative weights.
"""
import random
from fractions import Fraction as F


def phi_fixed(X0, X1, X2, A, w, stats):
    """Integers in, w-bit fraction out. X are local fixed point positions."""
    one = 1 << w
    if A <= X0:
        return 0
    if A >= X2:
        return one
    if A <= X1:                                   # X1 > X0 here
        n = (A - X0) << w
        r1, r2 = n // (X1 - X0), n // (X2 - X0)
        stats[0] = max(stats[0], n.bit_length(), (r1 * r2).bit_length())
        return (r1 * r2) >> w
    n = (X2 - A) << w                             # X2 > X1 here
    q1, q2 = n // (X2 - X0), n // (X2 - X1)
    stats[0] = max(stats[0], n.bit_length(), (q1 * q2).bit_length())
    return one - ((q1 * q2) >> w)


def phi_exact(x0, x1, x2, a):
    if a <= x0:
        return F(0)
    if a >= x2:
        return F(1)
    if a <= x1:
        return (a - x0) ** 2 / ((x1 - x0) * (x2 - x0))
    return 1 - (x2 - a) ** 2 / ((x2 - x0) * (x2 - x1))


def run(f, w, ntri=20000, seed=4):
    rng = random.Random(seed)
    stats = [0]
    maxerr = F(0)
    nsum_bad = nneg = 0
    for i in range(ntri):
        base = rng.uniform(-3000, 3000)
        width = rng.uniform(0.2, 2.0)                       # cell ~ 1 bin
        xs = sorted(base + width * rng.random() for _ in range(3))
        if i % 10 == 0:
            xs[1] = xs[0] if i % 20 == 0 else xs[2]         # ties
        if xs[0] == xs[2]:
            continue
        step = rng.uniform(0.25, 4.0)
        k0 = int((xs[0] - base) // step) - 1
        edges = [base + step * (k0 + k) for k in range(int(width / step) + 4)]
        ex = [F(x) for x in xs]                             # exact float values
        X = [int(round((e - ex[0]) * (1 << f))) for e in ex]
        E = [int(round((F(e) - ex[0]) * (1 << f))) for e in edges]
        ph = [phi_fixed(X[0], X[1], X[2], a, w, stats) for a in E]
        wts = [ph[k + 1] - ph[k] for k in range(len(ph) - 1)]
        nsum_bad += sum(wts) != (1 << w)
        nneg += sum(1 for x in wts if x < 0)
        for k in range(len(wts)):
            exact = phi_exact(*ex, F(edges[k + 1])) - phi_exact(*ex, F(edges[k]))
            maxerr = max(maxerr, abs(F(wts[k], 1 << w) - exact) * (1 << w))
    print("fixed 2d1d f=%d w=%d: widest intermediate %d bits, max error %.2f ulp(2^-w), "
          "sum != 2^w in %d triangles, negative weights %d"
          % (f, w, stats[0], float(maxerr), nsum_bad, nneg))
    return stats[0], maxerr, nsum_bad, nneg


if __name__ == "__main__":
    for f, w in ((10, 8), (26, 24)):
        bits, err, nsum, nneg = run(f, w)
        assert bits <= 64 and nsum == 0
