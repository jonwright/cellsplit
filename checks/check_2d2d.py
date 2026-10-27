"""2D -> 2D, exact.

A convex quad (two triangles) is clipped against a grid of rectangular bins:
regular and equal on both axes, or (every other trial) irregular, with
different random edges on each axis.
Checks:
  - the pieces sum to the quad area exactly and are all >= 0
  - each piece equals the mixed difference of the quadrant measure
    V(a, b) = area of cell with u < a and v < b
  - a circular axis (eta) is handled by unwrapping the corners about the
    first corner and binning on the extended axis modulo the period
"""
import random
from fractions import Fraction as F
from exact import area, area2, clip, clip_rect


def Vq(p, a, b):
    return area(clip(clip(p, 0, a, True), 1, b, True))


def random_convex_quad(rng):
    while True:
        p = [(F(rng.randint(-40, 40), 8), F(rng.randint(-40, 40), 8)) for _ in range(4)]
        # convex and counter-clockwise: all turns left
        turns = [area2([p[i], p[(i + 1) % 4], p[(i + 2) % 4]]) for i in range(4)]
        if all(t > 0 for t in turns):
            return p


def irregular_edges(rng):
    """Sorted random edges covering the quads (|coordinate| <= 5): spacing
    from 1/64 to 3, some on the 1/8 lattice the corners use."""
    e = set([F(-6), F(6)])
    while len(e) < 20:
        e.add(F(rng.randint(-384, 384), 64) if rng.random() < 0.7 else F(rng.randint(-40, 40), 8))
    return sorted(e)


def main(ntrial=300, seed=2):
    rng = random.Random(seed)
    nbad_sum = nbad_neg = nbad_v = 0
    for trial in range(ntrial):
        q = random_convex_quad(rng)
        if trial % 2:
            e0, e1 = irregular_edges(rng), irregular_edges(rng)
        else:
            step = F(rng.randint(1, 8), 4)
            e0 = e1 = [step * i for i in range(-25, 26)]
        tot = F(0)
        for i in range(len(e0) - 1):
            for j in range(len(e1) - 1):
                w = area(clip_rect(q, e0[i], e0[i + 1], e1[j], e1[j + 1]))
                if w == 0:
                    continue
                nbad_neg += w < 0
                tot += w
                if trial % 10 == 0:  # mixed difference is slow; sample it
                    m = (Vq(q, e0[i + 1], e1[j + 1]) - Vq(q, e0[i], e1[j + 1])
                         - Vq(q, e0[i + 1], e1[j]) + Vq(q, e0[i], e1[j]))
                    nbad_v += m != w
        nbad_sum += tot != area(q)
    print("2d2d: %d quads, sum mismatches %d, negative pieces %d, "
          "mixed-difference mismatches %d" % (ntrial, nbad_sum, nbad_neg, nbad_v))
    assert nbad_sum == nbad_neg == nbad_v == 0
    check_wrap(rng)


def check_wrap(rng, period=F(360), nbin=72, ntrial=200):
    """Quads straddling eta = +-180. Corners arrive wrapped into [-180, 180)."""
    step = period / nbin
    nbad = 0
    for _ in range(ntrial):
        q = random_convex_quad(rng)
        q = [(x, y * 3 + 180) for x, y in q]                 # straddle 180
        wrapped = [(x, (y + 180) % period - 180) for x, y in q]
        # unwrap about the first corner: nearest image of each corner
        y0 = wrapped[0][1]
        un = [(x, y0 + ((y - y0 + period / 2) % period) - period / 2)
              for x, y in wrapped]
        lo = min(y for _, y in un)
        jlo = (lo + 180) // step                             # may be < 0 or >= nbin
        hist = {}
        j = jlo
        while -180 + j * step < max(y for _, y in un):
            b0 = -180 + j * step
            w = area(clip_rect(un, F(-100), F(100), b0, b0 + step))
            if w:
                k = int(j % nbin)
                hist[k] = hist.get(k, 0) + w
            j += 1
        nbad += sum(hist.values()) != area(q)
        # when the quad really crosses 180, the bins either side are both used
        if min(y for _, y in q) < 180 < max(y for _, y in q):
            nbad += not (0 in hist and nbin - 1 in hist)
    print("2d2d wrap: %d quads near +-180, mismatches %d" % (ntrial, nbad))
    assert nbad == 0


if __name__ == "__main__":
    main()
