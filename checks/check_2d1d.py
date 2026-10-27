"""2D -> 1D, exact.

Triangle cumulative area V(a) (closed form) against clipping, for rational
rotations including theta = 0 ties. Chord height (height interpolation with
H = 2A / width) against the exact length of the line x = a inside the triangle.
"""
import random
from fractions import Fraction as F
from exact import area, area2, clip, rot2, matvec


def V(xs, A, a):
    """Area of the triangle with x < a. xs sorted projected vertices."""
    x0, x1, x2 = xs
    if a <= x0:
        return F(0)
    if a >= x2:
        return A
    if a <= x1:   # here x1 > x0, so no 0/0
        return A * ((a - x0) / (x1 - x0)) * ((a - x0) / (x2 - x0))
    return A - A * ((x2 - a) / (x2 - x0)) * ((x2 - a) / (x2 - x1))


def chord(xs, A, a):
    """Height interpolation: 0 at x0 and x2, H = 2A/(x2-x0) at x1.
    An edge parallel to the cut (x0 == x1 or x1 == x2) is a jump; there the
    value is the mean of the two limits, H/2."""
    x0, x1, x2 = xs
    H = 2 * A / (x2 - x0)
    if (a == x0 == x1) or (a == x1 == x2):
        return H / 2
    if a <= x0 or a >= x2:
        return F(0)
    if a <= x1:
        return H * (a - x0) / (x1 - x0)
    return H * (x2 - a) / (x2 - x1)


def chord_exact(tri, a):
    """Length of {x = a} inside the triangle, from its edge crossings."""
    ys = []
    for i in range(3):
        P, Q = tri[i], tri[(i + 1) % 3]
        if P[0] == a:
            ys.append(P[1])
        if (P[0] - a) * (Q[0] - a) < 0:
            ys.append(P[1] + (a - P[0]) / (Q[0] - P[0]) * (Q[1] - P[1]))
    return max(ys) - min(ys) if ys else F(0)


def main(ntrial=3000, seed=1):
    random.seed(seed)
    nbad_v = nbad_h = ntie = ncase = 0
    for trial in range(ntrial):
        tri = [(F(random.randint(-50, 50)), F(random.randint(-50, 50)))
               for _ in range(3)]
        if area2(tri) == 0:
            continue
        t = F(0) if trial % 5 == 0 else F(random.randint(-1000, 1000), 1000)
        r = [matvec(rot2(t), p) for p in tri]
        A = area(r)
        assert A == area(tri)               # rotation preserves area exactly
        xs = sorted(p[0] for p in r)
        ntie += (xs[0] == xs[1] or xs[1] == xs[2])
        poly = r if area2(r) > 0 else r[::-1]
        for a in list(xs) + [F(random.randint(-80, 80), 7) for _ in range(5)]:
            ncase += 1
            nbad_v += area(clip(poly, 0, a, True)) != V(xs, A, a)
            ref = chord_exact(r, a)
            if (a == xs[0] == xs[1]) or (a == xs[1] == xs[2]):
                ref = ref / 2           # on the jump: mean of the limits
            nbad_h += ref != chord(xs, A, a)
    print("2d1d: %d cuts, V mismatches %d, chord mismatches %d, tied cases %d"
          % (ncase, nbad_v, nbad_h, ntie))
    assert nbad_v == 0 and nbad_h == 0


if __name__ == "__main__":
    main()
