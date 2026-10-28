"""'fast' family oracle: STRIP weights from a per-angle piecewise quadratic of
the voxel's offset inside a bin (MATH.md 7b). Exact up to fixed point; the
tier is measured against the exact oracle (checks/check_fast_tomo2d.py).

Built on oracle/fixed_tomo2d.py (Frame: Cq, Sq, R, r, mn, mx, phi; positions
in units 2^-G, weights 2^W). Regular bins: edges E0 + k DW.

Per voxel (t = its centre, integer):
  q = t - E0 - R;  k0 = floor(q / DW);  F = floor((q - k0 DW) 2^FB / DW)   (0 <= F < 2^FB)
  k0 is the first bin the voxel can touch, F its offset in that bin (FB bits).
  This is the nearest-kernel computation; C may step it along a row exactly.

Per angle (once):
  nb = floor(2R / DW) + 2 edges intervals, i.e. edges j = 0 .. nb.
  Breakpoints in F: for a in (2R, R + r, R - r): B = ceil(((-a) mod DW) 2^FB / DW),
  kept if 0 < B < 2^FB; sorted, unique. Pieces [s, e) between 0, the B's, 2^FB.
  For each piece and edge j, three samples of the fixed-point cumulative:
    P(F) = phi(j DW - R - ((F DW) >> FB))      (Frame.phi; exact integer)
    h = (e - s) // 2 (h >= 1; a piece with e - s < 2 is constant: P(s))
    P0, P1, P2 = P(s), P(s + h), P(s + 2h)
    D1 = 4 P1 - 3 P0 - P2,  D2 = P0 - 2 P1 + P2
  Evaluated at x = F - s:
    Phi_j = P0 + floor(x (D1 h + D2 x) / (2 h^2))       (the quadratic through
                                                         the three samples)
  then Phi_0 = 0, Phi_nb = 2^W are forced (they are exactly 0 and 2^W in the
  exact model) and a clamped running max makes Phi non-decreasing in j and
  within [0, 2^W] (the quadratic can overshoot by a few ulp between samples):
    Phi_j = min(max(Phi_j, Phi_{j-1}), 2^W)
  Weight to bin k0 + j = Phi_{j+1} - Phi_j  (>= 0; sums to 2^W exactly).
"""
import fixed_tomo2d as O

FB_DEFAULT = 16


def floordiv(a, b):
    return a // b                      # Python floors; C must floor too (b > 0)


class FastFrame(object):
    def __init__(self, fr, E0, DW, FB=FB_DEFAULT):
        self.fr, self.E0, self.DW, self.FB = fr, E0, DW, FB
        R, r = fr.R, fr.r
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
            h = (e - s) // 2
            tab = []
            for j in range(self.nb + 1):
                P = lambda F: fr.phi(j * DW - R - ((F * DW) >> FB))
                if h < 1:
                    tab.append((P(s), 0, 0, 0))
                else:
                    P0, P1, P2 = P(s), P(s + h), P(s + 2 * h)
                    tab.append((P0, 4 * P1 - 3 * P0 - P2, P0 - 2 * P1 + P2, h))
            self.pieces.append((s, e, tab))

    def locate(self, t):
        q = t - self.E0 - self.fr.R
        k0 = floordiv(q, self.DW)
        F = ((q - k0 * self.DW) << self.FB) // self.DW
        return k0, F

    def Phi(self, F):
        for s, e, tab in self.pieces:
            if s <= F < e:
                break
        x = F - s
        out = []
        for P0, D1, D2, h in tab:
            out.append(P0 if h == 0 else P0 + floordiv(x * (D1 * h + D2 * x), 2 * h * h))
        out[0], out[-1] = 0, 1 << self.fr.W
        for j in range(1, len(out)):
            out[j] = min(max(out[j], out[j - 1]), 1 << self.fr.W)
        return out

    def weights(self, t):
        """[(bin, weight)] (bins may be out of the detector; caller clips)."""
        k0, F = self.locate(t)
        Ph = self.Phi(F)
        return [(k0 + j, Ph[j + 1] - Ph[j]) for j in range(self.nb) if Ph[j + 1] != Ph[j]]


_cache = {}


def weight_bin(fr, t, e0, e1, FB=FB_DEFAULT):
    """Weight of the voxel at t to the bin [e0, e1) (bins of width e1 - e0 with an
    edge at e0); the per-angle table depends on (Cq, Sq, G, W, DW) only."""
    DW = e1 - e0
    key = (fr.Cq, fr.Sq, fr.G, fr.W, DW, FB)
    ff = _cache.get(key)
    if ff is None:
        ff = _cache[key] = FastFrame(fr, 0, DW, FB)
    ff.E0 = e0 % DW
    k0, F = ff.locate(t)
    Ph = ff.Phi(F)
    j = (e0 - ff.E0) // DW - k0
    return Ph[j + 1] - Ph[j] if 0 <= j < ff.nb else 0


def matrix(n0, n1, thetas, E0, DW, ndet, G=24, W=24, FB=FB_DEFAULT):
    """Dense fast-family STRIP matrix for a grid plan (rows angle-major)."""
    frames = [FastFrame(O.Frame(th, G, W), E0, DW, FB) for th in thetas]
    out = [[0] * (n0 * n1) for _ in range(len(thetas) * ndet)]
    for a, ff in enumerate(frames):
        for v, X2, Y2 in O.voxel_centres(n0, n1):
            for k, w in ff.weights(ff.fr.centre(X2, Y2)):
                if 0 <= k < ndet:
                    out[a * ndet + k][v] = w
    return out
