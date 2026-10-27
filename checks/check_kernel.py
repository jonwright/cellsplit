"""Rectangular voxel footprint (trapezoid) and the beam kernel K(omega, u).

1. Closed form, exact. A px x py voxel at angle omega (C = cos, S = sin)
   projects to a symmetric trapezoid in t about its centre:
       a = px |C|,  b = py |S|,  R = (a + b) / 2,  r = |a - b| / 2,
       h = px py / max(a, b)   (height of the flat top)
   zero outside [-R, R], flat on [-r, r], linear in between. Its cumulative
   T(u) is piecewise quadratic. Checked equal to V of section 3 on the
   voxel's two triangles, under exact rational rotations, at random u and at
   every breakpoint. Since T depends on |C| and |S| only, a square voxel's
   footprint is the same at omega and its images under omega -> -omega,
   omega -> 90 - omega, omega -> omega + 90: checked with the general
   two-triangle V at all 8 images.

2. Kernel. With a beam profile B (a histogram: edges e_m, densities b_m, unit
   area) the weight of the voxel to a frame is
       K(omega, u) = integral f(t) B(u - t) dt = sum_m b_m [T(u - e_m) - T(u - e_m+1)]
   with u = dty - (projected voxel centre). Every frame has its own omega,
   so K is tabulated on a regular (omega, u) grid, omega folded to [0, 45]
   deg (square voxel), and interpolated bilinearly. Measured: max |error|
   against the closed form at random (omega, u), relative to max K, for
   several grid spacings. Float64 throughout this part.
"""
import math
import random
from fractions import Fraction as F
import numpy as np
from exact import rot2
from check_2d1d import V


def trap(px, py, C, S):
    a, b = px * abs(C), py * abs(S)
    return (a + b) / 2, abs(a - b) / 2, px * py / max(a, b)


def T_exact(R, r, h, u):
    """Cumulative of the trapezoid, any number type. No division by R - r
    unless u lies strictly inside a ramp (then R > r)."""
    total = h * (R + r)
    if u <= -R:
        return 0 * total
    if u >= R:
        return total
    if u < -r:
        return h * (u + R) ** 2 / (2 * (R - r))
    if u <= r:
        return h * (R - r) / 2 + h * (u + r)
    return total - h * (R - u) ** 2 / (2 * (R - r))


def V_voxel(px, py, C, S, u):
    """Section 3: the voxel (centred at 0) as two triangles, cumulative at u."""
    corner = [(-px / 2, -py / 2), (px / 2, -py / 2), (px / 2, py / 2), (-px / 2, py / 2)]
    t = [x * C - y * S for x, y in corner]       # coordinate along the projection
    A = px * py / 2
    return sum(V(sorted(tri), A, u) for tri in ((t[0], t[1], t[2]), (t[0], t[2], t[3])))


def check_exact(rng, ntrial=400):
    nbad = nbad_sym = ncase = 0
    for trial in range(ntrial):
        px = F(rng.randint(1, 8), rng.randint(1, 4))
        py = px if trial % 2 else F(rng.randint(1, 8), rng.randint(1, 4))
        tq = F(0) if trial % 9 == 0 else F(rng.randint(-60, 60), rng.randint(1, 60))
        (C, mS), (S, _) = rot2(tq)                 # exact rational cos, sin
        R, r, h = trap(px, py, C, S)
        us = [-R, -r, r, R, F(0)] + [F(rng.randint(-400, 400), 97) * px for _ in range(8)]
        for u in us:
            ncase += 1
            nbad += T_exact(R, r, h, u) != V_voxel(px, py, C, S, u)
            if px == py:                          # 8 images of omega
                ref = V_voxel(px, py, C, S, u)
                for c2, s2 in ((C, -S), (-C, S), (-C, -S), (S, C), (-S, C), (S, -C), (-S, -C)):
                    nbad_sym += V_voxel(px, py, c2, s2, u) != ref
    print("kernel exact: %d cases, trapezoid vs two-triangle V mismatches %d, "
          "square symmetry mismatches %d" % (ncase, nbad, nbad_sym))
    assert nbad == nbad_sym == 0


def T_float(om, u, p=1.0):
    """Cumulative T of a p x p voxel at omega, vectorised (float64)."""
    C, S = np.abs(np.cos(om)), np.abs(np.sin(om))
    a, b = p * C, p * S
    R, r = (a + b) / 2, np.abs(a - b) / 2
    h = p * p / np.maximum(a, b)
    ramp = np.where(R > r, R - r, 1.0)        # where R == r the ramps are empty

    def g(s):                                  # area under a ramp of width R - r
        return np.clip(s, 0, R - r) ** 2 / (2 * ramp)
    return h * (g(u + R) + np.clip(u + r, 0, 2 * r)
                + np.where(u > r, (R - r) / 2 - g(R - u), 0.0))


def K_float(om, u, beam_e, beam_b):
    """K(omega, u) = sum_m b_m [T(u - e_m) - T(u - e_m+1)]."""
    K = 0.0
    for m in range(len(beam_b)):
        K = K + beam_b[m] * (T_float(om, u - beam_e[m]) - T_float(om, u - beam_e[m + 1]))
    return K


def fold(om):
    """omega -> [0, pi/4] for a square voxel."""
    om = np.mod(om, np.pi / 2)
    return np.where(om > np.pi / 4, np.pi / 2 - om, om)


def check_interp(rng, beam_e, beam_b, umax, nsample=200000):
    nr = np.random.RandomState(rng.randint(0, 2 ** 31))
    om = nr.uniform(0, 2 * np.pi, nsample)
    u = nr.uniform(-umax, umax, nsample)
    ref = K_float(om, u, beam_e, beam_b)
    kmax = np.abs(ref).max()
    for nom, nu in ((45, 16), (180, 64), (720, 256), (2880, 1024)):
        go = np.linspace(0, np.pi / 4, nom + 1)
        gu = np.linspace(-umax, umax, 2 * nu + 1)
        tab = K_float(go[:, None], gu[None, :], beam_e, beam_b)
        x = fold(om) / (np.pi / 4) * nom
        y = (u + umax) / (2 * umax) * (2 * nu)
        i = np.minimum(x.astype(int), nom - 1)
        j = np.minimum(y.astype(int), 2 * nu - 1)
        fx, fy = x - i, y - j
        K = ((1 - fx) * (1 - fy) * tab[i, j] + fx * (1 - fy) * tab[i + 1, j]
             + (1 - fx) * fy * tab[i, j + 1] + fx * fy * tab[i + 1, j + 1])
        print("  table %4d omega steps of %.4f deg, du = %.4f voxel: max |error| / max K = %.1e"
              % (nom, 45.0 / nom, umax / nu, np.abs(K - ref).max() / kmax))


def main(seed=13):
    rng = random.Random(seed)
    check_exact(rng)
    # float closed form against the exact one before using it as reference
    worst = 0.0
    for _ in range(5000):
        om, u = rng.uniform(0, 2 * math.pi), rng.uniform(-1.2, 1.2)
        R, r, h = trap(F(1), F(1), F(math.cos(om)), F(math.sin(om)))
        worst = max(worst, abs(float(T_float(np.array(om), np.array(u)))
                               - float(T_exact(R, r, h, F(u)))))
    print("kernel: float T vs exact T, 5000 random (omega, u): max diff %.1e" % worst)
    e = np.linspace(-1.125, 1.125, 10)
    b = np.array([1, 3, 8, 14, 16, 12, 6, 3, 1], float)
    beams = (("box 1 voxel wide", np.array([-0.5, 0.5]), np.array([1.0])),
             ("histogram, 9 bins of 0.25 voxel, asymmetric", e, b / (b.sum() * 0.25)))
    for name, be, bb in beams:
        print("kernel interpolation, square voxel, beam %s:" % name)
        check_interp(rng, be, bb, umax=1.0 + max(abs(be[0]), abs(be[-1])))


if __name__ == "__main__":
    main()
