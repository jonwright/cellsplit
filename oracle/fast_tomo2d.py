"""'fast' family oracle, version 2 (SIMD/GPU-friendly arithmetic): STRIP
weights from a per-angle piecewise quadratic of the voxel's offset inside a
bin (MATH.md 7b). Version 1 (floor division per edge) was bit-exact but no
faster than fixed-24 strip (TUNING.md round 10); version 2 keeps the math and
uses only int32 multiplies, shifts, compares, min and max per voxel.

Built on oracle/fixed_tomo2d.py (Frame: positions in units 2^-G; the tables
are built from its exact integer phi at weight bits WT = 24). Output weights
have W <= 14 bits (every int32 product below then fits). Regular bins:
edges E0 + k DW.

Per voxel (t = its centre, integer), the nearest-kernel computation:
  q = t - E0 - R;  k0 = floor(q / DW);  F = floor((q - k0 DW) 2^16 / DW)   (0 <= F < 2^16)

Per angle (once, at plan time):
  nb = floor(2R / DW) + 2; edges j = 0 .. nb.
  Breakpoints: for a in (2R, R + r, R - r): B = ceil(((-a) mod DW) 2^16 / DW),
  kept if 0 < B < 2^16; pieces [s, e) between 0, the sorted unique B's, 2^16.
  Per piece: L = e - s, M = floor(2^31 / L); for F in the piece
      xn = ((F - s) M) >> 16                 (0 <= xn <= 2^15; uint32 product <= 2^31)
  Per piece and edge j: samples of the exact cumulative (fixed-24 phi, scaled to W)
      P(F) = round(phi24(j DW - R - ((F DW) >> 16)) 2^(W-24))   (round half up)
      at F0 = s, F1 = s + L // 2, F2 = e  (xn0 = 0, xn1, xn2 by the formula above;
      a piece with L < 2 is constant: c0 = P(s), c1 = c2 = 0)
  the quadratic P0 + a xn + b xn^2 through (0, P0), (xn1, P1), (xn2, P2) (exact
  rationals), then c0 = P0, c1 = round(a 2^15), c2 = round(b 2^30)   (round half up)
Evaluation, int32, >> is floor (arithmetic shift):
      Phi_j = c0 + ((xn (c1 + ((xn c2) >> 15))) >> 15)
  Phi_0 = 0 and Phi_nb = 2^W are forced; Phi_j = min(max(Phi_j, Phi_{j-1}), 2^W).
Weight to bin k0 + j: Phi_{j+1} - Phi_j (>= 0; sums to 2^W exactly).
"""
from fractions import Fraction
import fixed_tomo2d as O

FB = 16
WT = 24          # bits of the fixed-point phi the tables are sampled from


def rnd(x):
    """round half up of an exact rational"""
    x = Fraction(x)
    return (2 * x.numerator + x.denominator) // (2 * x.denominator)


class FastFrame(object):
    def __init__(self, fr24, E0, DW, W):
        assert fr24.W == WT and W <= 14
        self.fr, self.E0, self.DW, self.W = fr24, E0, DW, W
        R, r = fr24.R, fr24.r
        self.nb = (2 * R) // DW + 2
        one = 1 << FB
        bps = set()
        for a in (2 * R, R + r, R - r):
            B = -(-(((-a) % DW) << FB) // DW)          # ceil
            if 0 < B < one:
                bps.add(B)
        cuts = [0] + sorted(bps) + [one]
        self.pieces = []
        for s, e in zip(cuts[:-1], cuts[1:]):
            L = e - s
            M = (1 << 31) // L
            xn = lambda F: ((F - s) * M) >> 16
            tab = []
            for j in range(self.nb + 1):
                P = lambda F: rnd(Fraction(fr24.phi(j * DW - R - ((F * DW) >> FB)), 1 << (WT - W)))
                if L < 2:
                    tab.append((P(s), 0, 0))
                    continue
                F1 = s + L // 2
                x1, x2 = xn(F1), xn(e)
                P0, P1, P2 = P(s), P(F1), P(e)
                b = (Fraction(P2 - P0, x2) - Fraction(P1 - P0, x1)) / (x2 - x1)
                a = Fraction(P1 - P0, x1) - b * x1
                tab.append((P0, rnd(a * 2 ** 15), rnd(b * 2 ** 30)))
            self.pieces.append((s, e, M, tab))

    def locate(self, t):
        q = t - self.E0 - self.fr.R
        k0 = q // self.DW
        F = ((q - k0 * self.DW) << FB) // self.DW
        return k0, F

    def Phi(self, F):
        for s, e, M, tab in self.pieces:
            if s <= F < e:
                break
        xn = ((F - s) * M) >> 16
        out = [c0 + ((xn * (c1 + ((xn * c2) >> 15))) >> 15) for c0, c1, c2 in tab]
        one = 1 << self.W
        out[0], out[-1] = 0, one
        for j in range(1, len(out)):
            out[j] = min(max(out[j], out[j - 1]), one)
        return out


_cache = {}


def weight_bin(fr, t, e0, e1):
    """Weight (W = fr.W bits) of the voxel at t to the bin [e0, e1)."""
    DW = e1 - e0
    key = (fr.Cq, fr.Sq, fr.G, fr.W, DW)
    ff = _cache.get(key)
    if ff is None:
        fr24 = O.Frame(None, fr.G, WT, CqSq=(fr.Cq, fr.Sq))
        ff = _cache[key] = FastFrame(fr24, 0, DW, fr.W)
    ff.E0 = e0 % DW
    k0, F = ff.locate(t)
    Ph = ff.Phi(F)
    j = (e0 - ff.E0) // DW - k0
    return Ph[j + 1] - Ph[j] if 0 <= j < ff.nb else 0
