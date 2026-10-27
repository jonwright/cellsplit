"""3D -> 2D, exact (plus one float cross-check).

A tetrahedron with integer vertices is rotated by an exact rational rotation
(integer quaternion) and projected along z. Its footprint is the chord length
L(x, y) of the line {x, y fixed} inside the tetrahedron. Claim:

  L is a pyramid: linear on the fan of triangles joining an apex to the hull
  edges of the projected vertices, zero on the hull boundary, with apex height
  h = 3 Vol / hull_area.

  apex = a projected vertex inside the triangle of the other three, or else the
  crossing point of the two opposite edges whose projections cross.

Checks:
  - rotation is exactly orthogonal and preserves volume
  - L from the pyramid equals the exact chord at random rational points
  - the integral of the pyramid over the plane equals Vol exactly
  - the integral over a rectangle (clip fan triangles, linear integrand)
    matches the volume of tet x rectangle-prism from scipy ConvexHull (float)
"""
import itertools
import random
from fractions import Fraction as F
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from exact import area, area2, clip_rect, rot3, matvec


def sub(a, b): return tuple(x - y for x, y in zip(a, b))
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def cross(a, b):
    return (a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0])


def tet_volume(v):
    return abs(dot(sub(v[1], v[0]), cross(sub(v[2], v[0]), sub(v[3], v[0])))) / 6


def in_triangle(p, t):
    s = [area2([t[i], t[(i + 1) % 3], p]) for i in range(3)]
    return all(x >= 0 for x in s) or all(x <= 0 for x in s)


def seg_cross(p0, p1, q0, q1):
    """Crossing point of two segments, or None. Exact."""
    d1, d2 = sub(p1, p0), sub(q1, q0)
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if den == 0:
        return None
    w = sub(q0, p0)
    s = (w[0] * d2[1] - w[1] * d2[0]) / den
    u = (w[0] * d1[1] - w[1] * d1[0]) / den
    if 0 <= s <= 1 and 0 <= u <= 1:
        return (p0[0] + s * d1[0], p0[1] + s * d1[1])
    return None


def pyramid(v):
    """Return (apex, h, hull) for the projected tet v (3D points)."""
    p = [(q[0], q[1]) for q in v]
    for i in range(4):
        others = [p[j] for j in range(4) if j != i]
        if area2(others) != 0 and in_triangle(p[i], others):
            hull = others if area2(others) > 0 else others[::-1]
            return p[i], 3 * tet_volume(v) / area(hull), hull
    for (a, b), (c, d) in (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))):
        x = seg_cross(p[a], p[b], p[c], p[d])
        if x is not None:
            hull = [p[a], p[c], p[b], p[d]]
            if area2(hull) < 0:
                hull = hull[::-1]
            return x, 3 * tet_volume(v) / area(hull), hull
    raise ValueError("degenerate projection")


def fan(apex, hull):
    n = len(hull)
    return [(apex, hull[i], hull[(i + 1) % n]) for i in range(n)]


def bary_apex(q, t):
    """Barycentric weight of t[0] at q."""
    return F(area2([q, t[1], t[2]])) / area2(list(t))


def L_pyramid(q, apex, h, hull):
    for t in fan(apex, hull):
        if area2(list(t)) != 0 and in_triangle(q, t):
            return h * bary_apex(q, t)
    return F(0)


def L_exact(q, v):
    """Chord of the vertical line at q through the tet, from its 4 faces."""
    zs = []
    for f in itertools.combinations(range(4), 3):
        a, b, c = (v[i] for i in f)
        t = [(a[0], a[1]), (b[0], b[1]), (c[0], c[1])]
        if area2(t) == 0 or not in_triangle(q, t):
            continue
        n = cross(sub(b, a), sub(c, a))           # plane: n.(r - a) = 0
        zs.append(a[2] - (n[0] * (q[0] - a[0]) + n[1] * (q[1] - a[1])) / n[2])
    return max(zs) - min(zs) if zs else F(0)


def integral_rect(apex, h, hull, a0, a1, b0, b1):
    """Integral of the pyramid over a rectangle: clip each fan triangle,
    integrand linear, so area * (mean of the 3 vertex values) per sub-triangle."""
    tot = F(0)
    for t in fan(apex, hull):
        if area2(list(t)) == 0:
            continue
        piece = clip_rect(list(t), a0, a1, b0, b1)
        for k in range(1, len(piece) - 1):
            tri = [piece[0], piece[k], piece[k + 1]]
            tot += area(tri) * h * sum(bary_apex(q, t) for q in tri) / 3
    return tot


def volume_clip_float(v, a0, a1, b0, b1):
    """Independent: vertices of tet intersect prism by brute force, then hull."""
    planes = []                                       # n.r <= c
    cen = tuple(sum(q[k] for q in v) / 4 for k in range(3))
    for f in itertools.combinations(range(4), 3):
        a, b, c = (v[i] for i in f)
        n = cross(sub(b, a), sub(c, a))
        if dot(n, sub(cen, a)) > 0:
            n = tuple(-x for x in n)
        planes.append((n, dot(n, a)))
    planes += [((1, 0, 0), a1), ((-1, 0, 0), -a0), ((0, 1, 0), b1), ((0, -1, 0), -b0)]
    pts = []
    for (n1, c1), (n2, c2), (n3, c3) in itertools.combinations(planes, 3):
        m = np.array([n1, n2, n3], dtype=object)
        det = (m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])
               + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0]))
        if det == 0:
            continue
        r = []
        for k in range(3):                            # Cramer
            mk = [list(row) for row in m]
            for i, c in enumerate((c1, c2, c3)):
                mk[i][k] = c
            dk = (mk[0][0]*(mk[1][1]*mk[2][2]-mk[1][2]*mk[2][1]) - mk[0][1]*(mk[1][0]*mk[2][2]-mk[1][2]*mk[2][0])
                  + mk[0][2]*(mk[1][0]*mk[2][1]-mk[1][1]*mk[2][0]))
            r.append(F(dk) / det)
        if all(dot(n, r) <= c for n, c in planes):
            pts.append([float(x) for x in r])
    try:
        return ConvexHull(np.array(pts)).volume if len(pts) >= 4 else 0.0
    except QhullError:
        return 0.0


def main(ntrial=150, seed=3):
    rng = random.Random(seed)
    nbad_rot = nbad_L = nbad_tot = 0
    maxrel = 0.0
    for trial in range(ntrial):
        while True:
            v0 = [tuple(F(rng.randint(-6, 6)) for _ in range(3)) for _ in range(4)]
            if tet_volume(v0) != 0:
                break
        qn = [rng.randint(-5, 5) for _ in range(4)]
        if trial % 7 == 0:
            qn = [1, 0, 0, 0]                         # identity: ties likely
        if not any(qn):
            qn[0] = 1
        R = rot3(*qn)
        RtR = [[sum(R[k][i] * R[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
        nbad_rot += RtR != [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        v = [matvec(R, q) for q in v0]
        nbad_rot += tet_volume(v) != tet_volume(v0)
        try:
            apex, h, hull = pyramid(v)
        except ValueError:
            continue
        for _ in range(10):
            q = (F(rng.randint(-60, 60), 9), F(rng.randint(-60, 60), 9))
            nbad_L += L_pyramid(q, apex, h, hull) != L_exact(q, v)
        big = F(100)
        nbad_tot += integral_rect(apex, h, hull, -big, big, -big, big) != tet_volume(v)
        if trial % 3 == 0:
            a0, b0 = F(rng.randint(-30, 10), 5), F(rng.randint(-30, 10), 5)
            a1, b1 = a0 + F(rng.randint(1, 30), 5), b0 + F(rng.randint(1, 30), 5)
            ex = float(integral_rect(apex, h, hull, a0, a1, b0, b1))
            fl = volume_clip_float(v, a0, a1, b0, b1)
            maxrel = max(maxrel, abs(ex - fl) / max(fl, 1e-300) if fl else abs(ex))
    print("3d2d: %d tets, rotation mismatches %d, chord mismatches %d, "
          "total-volume mismatches %d, rect vs ConvexHull max rel diff %.1e"
          % (ntrial, nbad_rot, nbad_L, nbad_tot, maxrel))
    assert nbad_rot == nbad_L == nbad_tot == 0 and maxrel < 1e-12


if __name__ == "__main__":
    main()
