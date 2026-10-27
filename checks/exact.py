"""Shared exact (Fraction) helpers for the checks. Slow and simple on purpose."""
from fractions import Fraction as F


def area2(p):
    """Twice the signed area of polygon p (list of (x, y)), shoelace."""
    n = len(p)
    return sum(p[i][0] * p[(i + 1) % n][1] - p[(i + 1) % n][0] * p[i][1]
               for i in range(n))


def area(p):
    return F(abs(area2(p)), 2) if len(p) >= 3 else F(0)   # Fraction even for int input


def clip(p, axis, bound, keep_below):
    """Sutherland-Hodgman against one axis-aligned line.
    Keeps u[axis] <= bound if keep_below else u[axis] >= bound.
    An edge is only cut if its ends are strictly on opposite sides,
    so the division is never by zero."""
    def inside(q):
        return q[axis] <= bound if keep_below else q[axis] >= bound
    out = []
    n = len(p)
    for i in range(n):
        P, Q = p[i], p[(i + 1) % n]
        if inside(P):
            out.append(P)
        if (P[axis] - bound) * (Q[axis] - bound) < 0:
            s = (bound - P[axis]) / (Q[axis] - P[axis])
            out.append(tuple(P[k] + s * (Q[k] - P[k]) for k in range(2)))
    return out


def clip_rect(p, a0, a1, b0, b1):
    for axis, bound, below in ((0, a1, True), (0, a0, False),
                               (1, b1, True), (1, b0, False)):
        p = clip(p, axis, bound, below)
        if len(p) < 3:
            return []
    return p


def rot2(t):
    """Exact rational rotation from t = tan(theta/2)."""
    d = 1 + t * t
    return ((1 - t * t) / d, -2 * t / d), (2 * t / d, (1 - t * t) / d)


def rot3(a, b, c, d):
    """Exact rational rotation from an integer quaternion (Euler-Rodrigues)."""
    n = F(a * a + b * b + c * c + d * d)
    return ((F(a*a + b*b - c*c - d*d) / n, F(2*(b*c - a*d)) / n, F(2*(b*d + a*c)) / n),
            (F(2*(b*c + a*d)) / n, F(a*a - b*b + c*c - d*d) / n, F(2*(c*d - a*b)) / n),
            (F(2*(b*d - a*c)) / n, F(2*(c*d + a*b)) / n, F(a*a - b*b - c*c + d*d) / n))


def matvec(m, v):
    return tuple(sum(m[i][k] * v[k] for k in range(len(v))) for i in range(len(m)))
