"""Integer oracle for 2D parallel-beam projection of square voxels.

This file IS the specification of the fixed-point library for 2D tomography:
the C code must reproduce its weights bit for bit. Python ints are exact;
numpy int64 is used only where every value is proven < 2^62 (noted inline).

Units
  G  fractional bits of a position, in voxels (voxel size 1)
  W  fractional bits of a weight: a voxel's full weight is 2^W
  K  = G + 2, extra bits of the per-frame reciprocals

Geometry (ASTRA's conventions, checks/check_astra.py)
  volume n0 rows x n1 cols, centred on 0; voxel (r, c) centre
      x = c - (n1 - 1)/2,  y = (n0 - 1)/2 - r
  frame j: angle theta_j and a strip [e0, e1) on t = x cos + y sin

Per frame, from the doubles theta (the only floats; section 8 of MATH.md):
  Cq = llround(cos theta 2^(G-1)), Sq = llround(sin theta 2^(G-1))
  doubled centres X2 = 2c - (n1-1), Y2 = (n0-1) - 2r are integers, so the
  voxel centre is exactly  t = X2 Cq + Y2 Sq   (units 2^-G)
  trapezoid (MATH.md 3a), units 2^-G:  A = 2|Cq|, B = 2|Sq|
      R = |Cq| + |Sq|,  r = ||Cq| - |Sq||,  mn = min(A, B),  mx = max(A, B)
  reciprocals, floor, once per frame (no division per voxel):
      RMN = 2^(W+K) // mn  (if mn > 0),  RMX = 2^(W+K) // mx,  HMX = 2^(G+W) // mx

Cumulative fraction phi(u), u = position relative to the voxel centre:
  u <= 0:  u <= -R     0
           u <  -r     (q1 q2) >> (W+1),  q1 = ((u+R) RMN) >> K,  q2 = ((u+R) RMX) >> K
           else        ((2(u+R) - mn) RMX) >> (K+1)
  u == 0:  2^(W-1)
  u >  0:  2^W - phi(-u)
  Every shifted value is >= 0, so >> is floor. phi is monotone (floor
  reciprocals make the ramp end <= the flat start and phi(0-) <= 2^(W-1)), so
  strip weights are never negative, and they telescope: a voxel inside the
  detector sums to exactly 2^W.

Kernels, weight of voxel v to bin [e0, e1) with centre m = (e0 + e1)/2:
  STRIP    phi(e1 - t) - phi(e0 - t)                      (fraction of the voxel)
  LINE     L(m - t), chord length in voxels x 2^W:
             L(u) = L(-u);  u < -R: 0;  u == -R: HMX >> 1 if mn == 0 (edge on
             the ray: mean of the limits) else 0;  u < -r: (q1 HMX) >> W;  else HMX
           (m is a half-integer when e0 + e1 is odd: then all positions are
            doubled for the LINE kernel)
  NEAREST  2^W to the bin containing t, i.e. floor((t - E0)/DW); a centre on
           an edge goes to the upper bin
  JOSEPH   linear interpolation along the major axis (ASTRA 'linear', the
           texture projectors of ASTRA CUDA and nabu): a hat footprint of
           half-width mx and height 2^G / mx, sampled at the bin centre:
             with u2 = e0 + e1 - 2t (doubled offset, any parity)
             J = ((2 mx - |u2|) RJ) >> (K+1) if |u2| < 2 mx else 0,
             RJ = 2^(W+K+G) // mx^2  (once per frame)

Data sides
  grid:    angles list x regular bins, edges E0 + k DW (ASTRA 'parallel')
  frames:  one bin per frame, edges e0_j and e0_j + DW (ASTRA 'parallel_vec')
  edges:   E0 = llround(edge 2^G), DW = llround(width 2^G)
  All double -> integer conversions are C99 llround of the double product
  (the products by 2^k are exact). cos and sin are the platform libm; the C
  plan also takes Cq, Sq as integers so that results need not depend on libm.

Operators, integers: y = A x and x' = A^T y with A the weights; values are
bounded by the plan so that sums stay < 2^63 (see bound()).
"""
import math
from fractions import Fraction

STRIP, LINE, NEAREST, JOSEPH, STRIP_FAST = "strip", "line", "nearest", "joseph", "strip_fast"


def llround(x):
    """C99 llround of a double: nearest integer, halves away from zero. Exact."""
    f = Fraction(x)
    return int(math.floor(f + Fraction(1, 2))) if f >= 0 else -int(math.floor(-f + Fraction(1, 2)))


class Frame(object):
    """Per-frame constants. Only place a float is read."""

    def __init__(self, theta, G, W, CqSq=None):
        """theta in radians (double), or CqSq = (Cq, Sq) integers given directly."""
        self.G, self.W, self.K = G, W, G + 2
        if CqSq is None:
            CqSq = (llround(math.cos(theta) * 2 ** (G - 1)), llround(math.sin(theta) * 2 ** (G - 1)))
        self.Cq, self.Sq = CqSq
        a, b = abs(self.Cq), abs(self.Sq)
        self.R, self.r = a + b, abs(a - b)
        self.mn, self.mx = 2 * min(a, b), 2 * max(a, b)
        one = 1 << (W + self.K)
        self.RMN = one // self.mn if self.mn else 0
        self.RMX = one // self.mx
        self.HMX = (1 << (G + W)) // self.mx
        self.RJ = (1 << (W + self.K + G)) // (self.mx * self.mx)

    def centre(self, X2, Y2):
        return X2 * self.Cq + Y2 * self.Sq

    def phi(self, u):
        if u == 0:
            return 1 << (self.W - 1)
        if u > 0:
            return (1 << self.W) - self.phi(-u)
        R, r, K, W = self.R, self.r, self.K, self.W
        if u <= -R:
            return 0
        if u < -r:                       # only reached when mn > 0
            q1 = ((u + R) * self.RMN) >> K
            q2 = ((u + R) * self.RMX) >> K
            return (q1 * q2) >> (W + 1)
        return ((2 * (u + R) - self.mn) * self.RMX) >> (K + 1)

    def chord(self, u):
        u = -abs(u)
        R, r = self.R, self.r
        if u < -R:
            return 0
        if u == -R:
            return self.HMX >> 1 if self.mn == 0 else 0
        if u < -r:
            q1 = ((u + R) * self.RMN) >> self.K
            return (q1 * self.HMX) >> self.W
        return self.HMX


def voxel_centres(n0, n1):
    for r in range(n0):
        for c in range(n1):
            yield r * n1 + c, 2 * c - (n1 - 1), (n0 - 1) - 2 * r


def weights(fr, kind, t, e0, e1):
    """Weight of a voxel centred at t to the bin [e0, e1)."""
    if kind == STRIP:
        return fr.phi(e1 - t) - fr.phi(e0 - t)
    if kind == LINE:
        return fr.chord((e0 + e1 - 2 * t) // 2) if (e0 + e1) % 2 == 0 else \
            _chord2(fr, e0 + e1 - 2 * t)
    if kind == NEAREST:
        return (1 << fr.W) if e0 <= t < e1 else 0
    if kind == STRIP_FAST:                # 'fast' family: oracle/fast_tomo2d.py
        import fast_tomo2d
        return fast_tomo2d.weight_bin(fr, t, e0, e1)
    if kind == JOSEPH:
        u2 = abs(e0 + e1 - 2 * t)
        return ((2 * fr.mx - u2) * fr.RJ) >> (fr.K + 1) if u2 < 2 * fr.mx else 0
    raise ValueError(kind)


def _chord2(fr, u2):
    """chord at u2 / 2 when u2 is odd: same formula on doubled positions."""
    u = -abs(u2)
    R, r = 2 * fr.R, 2 * fr.r
    if u < -R:
        return 0
    if u == -R:
        return fr.HMX >> 1 if fr.mn == 0 else 0
    if u < -r:
        q1 = ((u + R) * fr.RMN) >> (fr.K + 1)
        return (q1 * fr.HMX) >> fr.W
    return fr.HMX


def matrix(n0, n1, thetas, edges, kind, G=24, W=24):
    """Dense oracle matrix for small problems.
    edges: per row of the matrix, (frame index, e0, e1) in units 2^-G.
    Returns a list of rows, each a list of ints over voxels."""
    frames = [Frame(th, G, W) for th in thetas]
    vox = list(voxel_centres(n0, n1))
    out = []
    for j, e0, e1 in edges:
        fr = frames[j]
        row = [0] * (n0 * n1)
        for v, X2, Y2 in vox:
            row[v] = weights(fr, kind, fr.centre(X2, Y2), e0, e1)
        out.append(row)
    return out


def grid_edges(nangle, ndet, width, G):
    """ASTRA 'parallel': angle-major rows, ndet bins of the given width."""
    DW = llround(width * 2 ** G)
    E0 = llround(-ndet * width / 2 * 2 ** G)
    return [(j, E0 + k * DW, E0 + (k + 1) * DW) for j in range(nangle) for k in range(ndet)]


def frame_edges(dty, width, G):
    """ASTRA 'parallel_vec', one bin per frame centred on dty."""
    DW = llround(width * 2 ** G)
    return [(j, llround((d - width / 2) * 2 ** G), llround((d - width / 2) * 2 ** G) + DW)
            for j, d in enumerate(dty)]


def bound(W, max_terms):
    """Largest |value| allowed in an operator input so the i64 sum is exact
    (a weight is < 2^(W+1)); max_terms at least 1; clamped to int32."""
    return min((1 << (62 - W)) // max(max_terms, 1) - 1, 2 ** 31 - 1)
