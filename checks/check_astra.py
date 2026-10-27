"""Cross-check against ASTRA's CPU 'strip' and 'line' projector matrices.

One row of the matrix is one data point: a strip of width w centred at
detector coordinate t on a projection at angle theta. Two geometries:

  grid:        ASTRA 'parallel', every angle times det_count detector cells,
               cell d centred at (d + 1/2 - n/2) w. Row = angle * n + d.
  trajectory:  ASTRA 'parallel_vec' with one row per frame: a random
               (omega, dty) each, det_count 1, detector centred at t = dty.
               Neither omega nor dty is on a grid (a scanning trajectory).

ASTRA returns a scipy CSR matrix, column = row_of_volume * cols + col.
Conventions, found by probing ASTRA 2.2:

  voxel (r, c): x in [MinX + c p, MinX + (c+1) p], y in [MaxY - (r+1) p, MaxY - r p]
  detector coordinate t = x cos(theta) + y sin(theta)
  parallel_vec row: ray (sin, -cos), centre t (cos, sin), pixel step w (cos, sin)
  strip weight = area(voxel and strip) / w      (mean chord over the strip)
  line weight  = chord length at the strip centre

Ours: corners of the voxel mapped to t exactly. At multiples of 90 deg cos and
sin are the exact 0 / +-1 meant (the double cos(pi/2) = 6e-17 would tilt every
edge by 6e-17 and turn each tie into an arbitrary side); elsewhere they are
the exact values of the doubles ASTRA was given. The square is two triangles; the
strip weight is (V(t1) - V(t0)) / w and the line weight is the chord. Since
float cos^2 + sin^2 is not exactly 1, the map scales areas by
cos^2 + sin^2 and lengths by its root; we divide that out. All exact
(Fractions) until that final root.

Reported, in units of float32 eps times the voxel size (ASTRA works in float32):
  - max |ASTRA - ours| over every matrix entry, zeros included;
  - max |ASTRA - ours| of the row sums (total over a ray or strip).
Line rays exactly on a voxel edge parallel to the ray (theta multiple of
90 deg) are ties. We give half the chord to each side (mean of the limits),
so a ray's total is unchanged and a ray on the volume's outer edge carries
half. ASTRA picks a side per voxel. Tie rays are left out of both maxima and
reported separately: how many have a ray total different from ours.
"""
import math
import random
from fractions import Fraction as F
import numpy as np
import astra
from check_2d1d import V, chord

EPS32 = 2.0 ** -23
RIGHT = [(k * math.pi / 2, F(c), F(s))
         for k, (c, s) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1)))]


def ours(rows, cols, minx, maxy, p, frames, w):
    """Dense (strip, line, tie mask) matrices from the closed form.
    frames: (theta, cos, sin, t) per row, cos and sin exact."""
    S = np.zeros((len(frames), rows * cols))
    L = np.zeros_like(S)
    tie = np.zeros(S.shape, bool)
    for row, (th, c, s, tc) in enumerate(frames):
        n2 = c * c + s * s
        t0, t1 = tc - w / 2, tc + w / 2
        for r in range(rows):
            for k in range(cols):
                x0, y1 = minx + k * p, maxy - r * p
                x1, y0 = x0 + p, y1 - p
                corner = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
                t = [x * c + y * s for x, y in corner]
                tris = [sorted((t[0], t[1], t[2])), sorted((t[0], t[2], t[3]))]
                A = p * p * n2 / 2                  # each half, in mapped coords
                col = r * cols + k
                S[row, col] = float(sum(V(xs, A, t1) - V(xs, A, t0) for xs in tris) / n2 / w)
                L[row, col] = float(sum(chord(xs, A, tc) for xs in tris)) / math.sqrt(n2)
                tie[row, col] = any(tc == xs[0] == xs[1] or tc == xs[1] == xs[2]
                                    for xs in tris)
    return S, L, tie


def astra_matrix(kind, rows, cols, minx, maxy, p, pg):
    vg = astra.create_vol_geom(rows, cols, float(minx), float(minx + cols * p),
                               float(maxy - rows * p), float(maxy))
    pid = astra.create_projector(kind, pg, vg)
    mid = astra.projector.matrix(pid)
    W = astra.matrix.get(mid).toarray()
    astra.matrix.delete(mid)
    astra.projector.delete(pid)
    return W


def grid(angles, w, ndet):
    """ASTRA 'parallel': rows are angle-major, det_count cells per angle."""
    frames = [(th, c, s, (d - F(ndet - 1, 2)) * w)
              for th, c, s in angles for d in range(ndet)]
    pg = astra.create_proj_geom('parallel', float(w), ndet, np.array([a[0] for a in angles]))
    return frames, pg


def trajectory(rng, w, span, nframe=60):
    """ASTRA 'parallel_vec': one row per frame at its own (omega, dty).
    A quarter of the frames sit at a multiple of 90 deg with dty on a
    multiple of w/4 (often a voxel edge: ties); the rest are random."""
    frames = []
    for i in range(nframe):
        if i % 4 == 0:
            th, c, s = RIGHT[rng.randrange(4)]
            t = F(rng.randint(-int(4 * span), int(4 * span)), 4) * w
        else:
            th = rng.uniform(0, 2 * math.pi)
            c, s = F(math.cos(th)), F(math.sin(th))
            t = F(rng.uniform(-span, span)) * w
        frames.append((th, c, s, t))
    vec = np.array([[float(s), -float(c), float(t * c), float(t * s), float(w * c), float(w * s)]
                    for th, c, s, t in frames])
    return frames, astra.create_proj_geom('parallel_vec', 1, vec)


def main(ntrial=40, seed=7):
    rng = random.Random(seed)
    for name in ('grid', 'trajectory'):
        worst = {'strip': 0.0, 'line': 0.0}
        worst_sum = {'strip': 0.0, 'line': 0.0}
        ntie_rows = ntie_rows_bad = nentries = 0
        for trial in range(ntrial):
            rows, cols = rng.randint(1, 6), rng.randint(1, 6)
            p = F(rng.choice([1, 1, 2, 3]), rng.choice([1, 2, 4]))       # voxel size
            w = F(rng.choice([1, 1, 2, 3, 5]), rng.choice([1, 2, 4]))    # strip width
            minx, maxy = -cols * p / 2, rows * p / 2                      # ASTRA default centring
            if trial % 2:
                minx += F(rng.randint(-8, 8), 4)                          # off-centre volume
                maxy += F(rng.randint(-8, 8), 4)
            span = float(max(rows, cols) * p * 1.5 + abs(minx) + abs(maxy)) / float(w)
            angles = RIGHT + [(th, F(math.cos(th)), F(math.sin(th)))
                              for th in [math.pi / 4] + [rng.uniform(0, 2 * math.pi) for _ in range(5)]]
            if name == 'grid':
                frames, pg = grid(angles, w, int(span) * 2 + 2)
            else:
                frames, pg = trajectory(rng, w, span)
            S, L, tie = ours(rows, cols, minx, maxy, p, frames, w)
            scale = EPS32 * float(p)
            tie_row = tie.any(axis=1)
            for kind, M in (('strip', S), ('line', L)):
                W = astra_matrix(kind, rows, cols, minx, maxy, p, pg)
                d = np.abs(W - M)
                dsum = np.abs(W.sum(axis=1) - M.sum(axis=1)) / scale
                if kind == 'line':
                    d[tie_row] = 0
                    ntie_rows += tie_row.sum()
                    ntie_rows_bad += (dsum[tie_row] > 1e3).sum()     # differs by >= 1e-4 voxel
                    dsum[tie_row] = 0
                worst[kind] = max(worst[kind], d.max() / scale)
                worst_sum[kind] = max(worst_sum[kind], dsum.max())
            nentries += S.size
        print("astra %s: %d trials, %d matrix entries per kind" % (name, ntrial, nentries))
        for kind in ('strip', 'line'):
            print("  %-5s max |astra - ours|: entry %.1f, row sum %.1f  (float32 eps x voxel size)"
                  % (kind, worst[kind], worst_sum[kind]))
        print("  line tie rays (left out above): %d, ray total differs from ours in %d"
              % (ntie_rows, ntie_rows_bad))


if __name__ == "__main__":
    main()
