"""Integer oracle for 1D powder integration with pixel splitting.

This file is the specification of the fixed-point library for powder 1D:
the C code must reproduce its weights bit for bit.

Input
  per pixel 4 corners (x, y): x = the radial coordinate (2theta, q, ...),
  y = the azimuth chi in radians (pyFAI's corner array, float32), corners in
  pyFAI's order; regular bins: x0 (left edge of bin 0), dx (bin width), nbins.

Units
  G   fractional bits of a position in bin units: bin k spans [k 2^G, (k+1) 2^G)
  GC  fractional bits of chi (radians), used only for the area split
  W   fractional bits of a weight: a pixel's full weight is 2^W
  K   = G + 2, extra bits of the per-triangle reciprocals

Conversion (the only floats; C99 llround, IEEE double, this order):
  X = llround(((double) x - x0) / dx * 2^G)
  chi is unwrapped about corner 0 (period 2 pi, the double 2 * M_PI); with
  d_i = (double) chi_i - (double) chi_0 and span = max |d_i|, frexp(span) =
  m 2^E (0.5 <= m < 1; span == 0 gives all Y = 0):
  Y = llround(d_i * 2^(GC - E))      (scaling by a power of two is exact; the
  pixel's own chi range uses GC bits, since only the ratio of the two
  triangle areas is used)

Per pixel: triangles t1 = (0, 1, 2), t2 = (0, 2, 3).
  a_t = |area2| of the triangle in (X, Y) integers (twice the area; C: 128-bit
  for (a1 << W)).
  S1 = (2^W a1 + (a1 + a2) // 2) // (a1 + a2), S2 = 2^W - S1;
  if a1 + a2 == 0: S1 = S2 = 2^(W-1).
Per triangle, x sorted X0 <= X1 <= X2, reciprocals (floor), computed once:
  R01 = 2^(W+K) // (X1 - X0), R02 = 2^(W+K) // (X2 - X0), R12 = 2^(W+K) // (X2 - X1)
  (each only when its difference is > 0).
Cumulative fraction of the triangle left of e:
  e <= X0:        0
  e >= X2:        2^W
  e <= X1:        r1 = ((e-X0) R01) >> K, r2 = ((e-X0) R02) >> K,  (r1 r2) >> W
  else:           q1 = ((X2-e) R02) >> K, q2 = ((X2-e) R12) >> K,  2^W - ((q1 q2) >> W)
Pixel cumulative  phi(e) = (S1 phi1(e) + S2 phi2(e)) >> W.
Weight to bin k   phi((k+1) 2^G) - phi(k 2^G)   (telescopes: a pixel inside the
  bin range sums to exactly 2^W); bins outside [0, nbins) are dropped and
  counted as lost.
The area split uses |area| of each triangle, so a folded (non-convex) pixel,
e.g. the one at the beam centre, still has non-negative fractions that sum to 1;
it is a defined approximation there, not the true area.

NOSPLIT (pyFAI "histogram"): the pixel centre position xc (pyFAI's center
array) goes to bin floor(Xc / 2^G) with weight 2^W, Xc converted as X.
"""
import math
from fractions import Fraction

SPLIT, NOSPLIT = "split", "nosplit"


def llround(x):
    f = Fraction(x)
    return int(math.floor(f + Fraction(1, 2))) if f >= 0 else -int(math.floor(-f + Fraction(1, 2)))


def to_x(x, x0, dx, G):
    return llround((float(x) - x0) / dx * 2 ** G)


def unwrap(chis):
    c0 = float(chis[0])
    tp = 2 * math.pi
    out = []
    for c in chis:
        c = float(c)
        while c - c0 > tp / 2:
            c -= tp
        while c0 - c > tp / 2:
            c += tp
        out.append(c)
    return out


class Tri(object):
    def __init__(self, xs, W, K):
        self.X0, self.X1, self.X2 = sorted(xs)
        self.W, self.K = W, K
        one = 1 << (W + K)
        d01, d02, d12 = self.X1 - self.X0, self.X2 - self.X0, self.X2 - self.X1
        self.R01 = one // d01 if d01 > 0 else 0
        self.R02 = one // d02 if d02 > 0 else 0
        self.R12 = one // d12 if d12 > 0 else 0

    def phi(self, e):
        X0, X1, X2, W, K = self.X0, self.X1, self.X2, self.W, self.K
        if e <= X0:
            return 0
        if e >= X2:
            return 1 << W
        if e <= X1:
            r1 = ((e - X0) * self.R01) >> K
            r2 = ((e - X0) * self.R02) >> K
            return (r1 * r2) >> W
        q1 = ((X2 - e) * self.R02) >> K
        q2 = ((X2 - e) * self.R12) >> K
        return (1 << W) - ((q1 * q2) >> W)


def area2(p, q, r):
    return abs((q[0] - p[0]) * (r[1] - p[1]) - (r[0] - p[0]) * (q[1] - p[1]))


class Pixel(object):
    """corners: 4 (x, chi) pairs as given (float32 values)."""

    def __init__(self, corners, x0, dx, G, GC, W):
        self.W = W
        K = G + 2
        X = [to_x(c[0], x0, dx, G) for c in corners]
        ch = unwrap([c[1] for c in corners])
        d = [c - ch[0] for c in ch]
        span = max(abs(v) for v in d)
        E = math.frexp(span)[1] if span else 0
        Y = [llround(math.ldexp(v, GC - E)) for v in d]
        P = list(zip(X, Y))
        a1, a2 = area2(P[0], P[1], P[2]), area2(P[0], P[2], P[3])
        if a1 + a2 == 0:
            self.S1 = 1 << (W - 1)
        else:
            self.S1 = ((a1 << W) + (a1 + a2) // 2) // (a1 + a2)
        self.S2 = (1 << W) - self.S1
        self.t1 = Tri((X[0], X[1], X[2]), W, K)
        self.t2 = Tri((X[0], X[2], X[3]), W, K)
        self.lo, self.hi = min(X), max(X)
        self.G = G

    def phi(self, e):
        return (self.S1 * self.t1.phi(e) + self.S2 * self.t2.phi(e)) >> self.W

    def weights(self, nbins):
        """[(bin, weight)] for nonzero weights in [0, nbins), and the lost weight."""
        G = self.G
        k0, k1 = self.lo >> G, self.hi >> G           # floor (>> floors negatives too)
        out = []
        prev = self.phi(k0 << G)
        for k in range(k0, k1 + 1):
            cur = self.phi((k + 1) << G)
            w = cur - prev
            prev = cur
            if w and 0 <= k < nbins:
                out.append((k, w))
        return out, (1 << self.W) - sum(w for _, w in out)


def nosplit(xc, x0, dx, G, W, nbins):
    k = to_x(xc, x0, dx, G) >> G
    return ([(k, 1 << W)], 0) if 0 <= k < nbins else ([], 1 << W)


def csc(corners, x0, dx, nbins, G=24, GC=24, W=24, kind=SPLIT, centres=None):
    """Oracle CSC over pixels: (indptr, bins, weights, lost) as Python lists."""
    indptr, bins, wts, lost = [0], [], [], []
    for i, c in enumerate(corners):
        if kind == SPLIT:
            ent, lo = Pixel(c, x0, dx, G, GC, W).weights(nbins)
        else:
            ent, lo = nosplit(centres[i], x0, dx, G, W, nbins)
        bins += [k for k, _ in ent]
        wts += [w for _, w in ent]
        indptr.append(len(bins))
        lost.append(lo)
    return indptr, bins, wts, lost
