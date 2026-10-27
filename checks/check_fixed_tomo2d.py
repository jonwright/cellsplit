"""The 2D tomography integer oracle (oracle/fixed_tomo2d.py) against exact
Fractions of the same integer geometry, and against ASTRA.

1. phi and chord vs the exact trapezoid (check_kernel.T_exact) built from the
   frame's integers R, r, mn, mx: max error in ulp of 2^-W, over random
   angles (including multiples of 45 and 90 deg) and every u near the
   breakpoints. phi monotone on all tested u (so no negative strip weight),
   phi(u) + phi(-u) == 2^W.
2. Matrices, grid and trajectory geometries as in check_astra: every voxel's
   strip weights sum to exactly 2^W when it is inside the detector; no
   negative weight; weights / 2^W against ASTRA (strip: / width) in float32
   eps (the oracle's angle is cos, sin rounded to G-1 bits, so it is not
   ASTRA's angle exactly).
"""
import math
import os
import random
import sys
from fractions import Fraction as F
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "oracle"))
import fixed_tomo2d as O
from check_kernel import T_exact

EPS32 = 2.0 ** -23


def exact_phi(fr, u):
    R, r, mn, mx = F(fr.R), F(fr.r), F(fr.mn), F(fr.mx)
    h = 1 / mx                                   # any h: phi is a ratio
    return T_exact(R, r, h, F(u)) / (h * (R + r))


def exact_chord(fr, u):
    """Chord in voxels: footprint density x voxel area, units 2^-G."""
    R, r, mn, mx = fr.R, fr.r, fr.mn, fr.mx
    u = -abs(F(u))
    h = F(2 ** fr.G) / mx                        # flat-top chord in voxels
    if u < -R:
        return F(0)
    if u == -R:
        return h / 2 if mn == 0 else F(0)
    if u < -r:
        return h * (u + R) / mn
    return h


def exact_joseph(fr, u2):
    """Hat of half-width mx, height 2^G / mx (voxels), at offset u2 / 2."""
    u2, m2 = abs(F(u2)), 2 * fr.mx
    return (1 - u2 / m2) * F(2 ** fr.G, fr.mx) if u2 < m2 else F(0)


def check_functions(rng, G=24, W=24, nangle=300):
    one = 1 << W
    err_phi = err_ch = err_j = 0
    nmono = nsym = 0
    for i in range(nangle):
        th = [0.0, math.pi / 4, math.pi / 2, math.pi][i] if i < 4 else rng.uniform(0, 2 * math.pi)
        fr = O.Frame(th, G, W)
        us = set()
        for b in (fr.R, fr.r):
            for s in (-1, 1):
                us.update(s * b + d for d in range(-3, 4))
        us.update(rng.randint(-fr.R - 10, fr.R + 10) for _ in range(200))
        us = sorted(us)
        prev = None
        for u in us:
            p = fr.phi(u)
            err_phi = max(err_phi, abs(p - exact_phi(fr, u) * one))
            err_ch = max(err_ch, abs(fr.chord(u) - exact_chord(fr, u) * one))
            for u2 in (2 * u, 2 * u + 1):
                j = O.weights(fr, O.JOSEPH, 0, u2, 0)   # t = 0, bin [u2, 0): centre u2 / 2
                err_j = max(err_j, abs(j - exact_joseph(fr, u2) * one))
            nsym += p + fr.phi(-u) != one
            if prev is not None:
                nmono += p < prev
            prev = p
    print("fixed tomo2d G=%d W=%d: phi max error %.2f ulp, chord max error %.2f ulp, "
          "joseph max error %.2f ulp, non-monotone steps %d, phi(u)+phi(-u) != 2^W %d"
          % (G, W, float(err_phi), float(err_ch), float(err_j), nmono, nsym))
    assert nmono == 0 and nsym == 0 and err_phi < 4 and err_ch < 4 and err_j < 4


def check_matrices(rng, G=24, W=24, ntrial=12):
    import astra
    import check_astra as CA
    one = 1 << W
    worst = {O.STRIP: 0.0, O.LINE: 0.0, O.JOSEPH: 0.0}
    nneg = nsum = nvox = 0
    for trial in range(ntrial):
        n0, n1 = rng.randint(1, 6), rng.randint(1, 6)
        w = rng.choice([1.0, 0.5, 2.0, 1.25])
        geom = "grid" if trial % 2 == 0 else "trajectory"
        thetas = [0.0, math.pi / 2, math.pi / 4] + [rng.uniform(0, 2 * math.pi) for _ in range(5)]
        span = max(n0, n1) * 1.5 / w
        if geom == "grid":
            ndet = int(span) * 2 + 2
            edges = O.grid_edges(len(thetas), ndet, w, G)
            pg = astra.create_proj_geom('parallel', w, ndet, np.array(thetas))
        else:
            fth = [rng.choice(thetas) for _ in range(40)]
            dty = [rng.uniform(-span, span) * w for _ in fth]
            thetas = fth
            edges = O.frame_edges(dty, w, G)
            c, s = np.cos(fth), np.sin(fth)
            vec = np.c_[s, -c, np.array(dty) * c, np.array(dty) * s, w * c, w * s]
            pg = astra.create_proj_geom('parallel_vec', 1, vec)
        for kind in (O.STRIP, O.LINE, O.JOSEPH):
            M = np.array(O.matrix(n0, n1, thetas, edges, kind, G, W), dtype=object)
            if kind == O.STRIP:
                nneg += int((M < 0).sum())
                if geom == "grid":                      # all voxels inside the detector
                    per_angle = M.reshape(len(thetas), -1, n0 * n1).sum(axis=1)
                    nsum += int((per_angle != one).sum())
                    nvox += per_angle.size
            Wa = CA.astra_matrix("linear" if kind == O.JOSEPH else kind,
                                 n0, n1, F(-n1, 2), F(n0, 2), F(1), pg)
            ours = M.astype(float) / one / (w if kind == O.STRIP else 1.0)
            d = np.abs(Wa - ours) / EPS32
            if kind == O.LINE:                           # ties: ASTRA picks a side
                d[np.abs(np.abs(Wa - ours) - ours) < 1e-6] = 0
            worst[kind] = max(worst[kind], d.max())
    print("fixed tomo2d matrices: %d voxel-angles summed, sum != 2^W %d, negative weights %d; "
          "vs ASTRA max |diff| strip %.0f, line %.0f, joseph (ASTRA 'linear') %.0f float32 eps"
          % (nvox, nsum, nneg, worst[O.STRIP], worst[O.LINE], worst[O.JOSEPH]))
    assert nneg == 0 and nsum == 0


if __name__ == "__main__":
    rng = random.Random(17)
    check_functions(rng)
    check_functions(rng, G=12, W=12)
    check_matrices(rng)
