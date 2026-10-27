"""Cross-check the 2D formulas against O'Rourke's convconv (independent code).

Build it first:  sh orourke/build.sh   (see that file for the source and licence)

convconv intersects two convex integer polygons with exact integer predicates
and prints the result in double. It does not handle "one polygon inside the
other" (prints "boundaries do not cross"); there this driver decides
containment itself, and counts how often it did so. Its points are doubles,
so a difference counts as a mismatch only above the double error bound
(bound() below); the largest diff / bound is reported.

  2D -> 1D: triangle under an exact rational rotation t = p/q, scaled by
            p^2 + q^2 to stay integer, against a slab [a0, a1] x [-BIG, BIG].
            Compared with the closed form V(a1) - V(a0) of check_2d1d.
  2D -> 2D: convex integer quad against integer bin rectangles, regular
            (step 3..20) or, every other quad, irregular (random integer
            edges, different on each axis).
            Compared with clipping in check_2d2d (exact Fractions).
Bin edges are integers, so they often pass exactly through vertices. The
2D -> 1D cuts are irregular too (vertices plus random integers).
"""
import os
import random
import subprocess
import sys
from fractions import Fraction as F
from exact import area, area2, clip_rect
from check_2d1d import V

EXE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "orourke", "build", "convconv", "convconv")


def ccw(p):
    return p if area2(p) > 0 else p[::-1]


def contains(outer, inner):
    """Convex CCW polygons: every vertex of inner inside or on outer."""
    n = len(outer)
    return all(area2([outer[i], outer[(i + 1) % n], q]) >= 0
               for q in inner for i in range(n))


def convconv_area(P, Q):
    """Area of P intersect Q from convconv. P, Q: CCW integer polygons."""
    txt = "%d\n%s\n%d\n%s\n" % (
        len(P), "\n".join("%d %d" % v for v in P),
        len(Q), "\n".join("%d %d" % v for v in Q))
    out = subprocess.run([EXE], input=txt, capture_output=True, text=True,
                         check=True).stdout.splitlines()
    k = out.index("2 2 setlinewidth")
    pts = []
    status = "cross"
    for line in out[k:]:
        if "disjoint" in line:
            status = "disjoint"
        elif "do not cross" in line:
            status = "nocross"
        elif "A int B" in line:
            status = "shared_edge"
        f = line.split()
        if len(f) == 3 and f[2] in ("moveto", "lineto"):
            pts.append((float(f[0]), float(f[1])))
    if status == "shared_edge" or status == "disjoint":
        return 0.0, status
    if status == "nocross":     # containment, decided here, exactly
        if contains(Q, P):
            return float(area(P)), status
        if contains(P, Q):
            return float(area(Q)), status
        return 0.0, status
    n = len(pts)
    x0, y0 = pts[0]                 # shoelace relative to the first point
    d = [(x - x0, y - y0) for x, y in pts]
    a = sum(d[i][0] * d[(i + 1) % n][1] - d[(i + 1) % n][0] * d[i][1]
            for i in range(n)) / 2
    return abs(a), status


def bound(P, Q):
    """Scale of convconv's double error on the area: its intersection points
    are good to about eps * extent, times the other extent."""
    xs = [v[0] for v in P + Q]
    ys = [v[1] for v in P + Q]
    return 16 * sys.float_info.epsilon * (max(xs) - min(xs)) * (max(ys) - min(ys))


def compare(ours, theirs, worst, P, Q, key):
    """Mismatch if the difference exceeds the bound. Tracks diff / bound."""
    d = abs(float(ours) - theirs) / bound(P, Q)
    if d > worst[0]:
        worst[0], worst[1] = d, key
    return d > 1


def run_2d1d(rng, ntri=300):
    nbad, counts, worst = 0, {}, [0.0, None]
    for trial in range(ntri):
        while True:
            tri = [(rng.randint(-50, 50), rng.randint(-50, 50)) for _ in range(3)]
            if area2(tri) != 0:
                break
        if trial % 4 == 0:
            p, q = 0, 1                      # theta = 0: ties
        else:
            p, q = rng.randint(-50, 50), rng.randint(1, 50)
        c, s = q * q - p * p, 2 * p * q      # rotation * (p^2 + q^2)
        r = ccw([(c * x - s * y, s * x + c * y) for x, y in tri])
        A = area(r)
        xs = sorted(F(v[0]) for v in r)
        big = 4 * max(abs(v[1]) for v in r) + 1
        lo, hi = int(xs[0]) - 3, int(xs[2]) + 3
        cuts = sorted(set([int(x) for x in xs] + [rng.randint(lo, hi) for _ in range(4)]))
        for a0, a1 in zip(cuts[:-1], cuts[1:]):
            ours = V(xs, A, F(a1)) - V(xs, A, F(a0))
            slab = [(a0, -big), (a1, -big), (a1, big), (a0, big)]
            theirs, st = convconv_area(r, slab)
            counts[st] = counts.get(st, 0) + 1
            nbad += compare(ours, theirs, worst, r, slab, (tri, p, q, a0, a1))
    return nbad, counts, worst


def run_2d2d(rng, nquad=150):
    nbad, counts, worst = 0, {}, [0.0, None]
    for trial in range(nquad):
        while True:
            qd = [(rng.randint(-40, 40), rng.randint(-40, 40)) for _ in range(4)]
            if all(area2([qd[i], qd[(i + 1) % 4], qd[(i + 2) % 4]]) > 0 for i in range(4)):
                break
        xs = [v[0] for v in qd]
        ys = [v[1] for v in qd]
        if trial % 2:
            ea = sorted(set([min(xs) - 1, max(xs) + 1] + [rng.randint(min(xs), max(xs)) for _ in range(6)]))
            eb = sorted(set([min(ys) - 1, max(ys) + 1] + [rng.randint(min(ys), max(ys)) for _ in range(6)]))
        else:
            step = rng.randint(3, 20)
            ea = list(range(min(xs) - step, max(xs) + 2 * step, step))
            eb = list(range(min(ys) - step, max(ys) + 2 * step, step))
        for a0, a1 in zip(ea[:-1], ea[1:]):
            for b0, b1 in zip(eb[:-1], eb[1:]):
                rect = [(a0, b0), (a1, b0), (a1, b1), (a0, b1)]
                ours = area(clip_rect([(F(x), F(y)) for x, y in qd],
                                      F(a0), F(a1), F(b0), F(b1)))
                theirs, st = convconv_area(qd, rect)
                counts[st] = counts.get(st, 0) + 1
                nbad += compare(ours, theirs, worst, qd, rect, (qd, rect))
    return nbad, counts, worst


def main(seed=5):
    if not os.path.exists(EXE):
        raise SystemExit("build convconv first: sh orourke/build.sh")
    rng = random.Random(seed)
    for name, fn in (("2d1d", run_2d1d), ("2d2d", run_2d2d)):
        nbad, counts, worst = fn(rng)
        print("orourke %s: %d comparisons, mismatches %d, by convconv status %s, "
              "max |diff| / double bound %.1e" % (name, sum(counts.values()), nbad, counts, worst[0]))
        if nbad:
            print("   worst case:", worst[1])


if __name__ == "__main__":
    main()
