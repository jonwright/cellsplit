"""Cross-check against pyFAI's full pixel splitting matrices (CSR and CSC).

pyFAI (FullSplitCSR_1d/_2d, FullSplitCSC_1d/_2d) takes the pixel corners in
(2theta deg, chi rad) as float32, (ny, nx, 4, 2), and splits each pixel by
the area of its quadrilateral (straight edges in that space) falling in each
bin. Bin edges are pos0_min + k * delta (and pos1_min + k * delta1 in 2D),
read back from pyFAI. Its matrices store float32 coefficients; a pixel inside
the range sums to 1.

Ours, exact (Fractions of the same float32 corners and float64 edges):
  - chi is unwrapped about the pixel's first corner (circular axis);
  - 1D: the quad is triangles (0,1,2) + (0,2,3), signed, and the fraction in a
    bin is the closed form sum V(e1) - V(e0) over the two, over the total;
  - 2D: each triangle clipped to each bin rectangle, the quad also shifted by
    +-2 pi in chi so a piece past pi lands in the bins at -pi.

Run twice: a regular detector, then the same detector with irregular pixels
(distort(): a smooth random displacement of the shared corner grid, up to
0.3 pixel, given to pyFAI with set_pixel_corners).

The geometry has the beam centre on the detector, so it contains the pixel
around the beam centre (whose 2theta-chi image is not a quadrilateral: chi
covers the whole circle) and pixels crossing chi = +-pi. They are reported
as their own groups, never merged with the rest.

Reported per group: max |pyFAI - ours| over every coefficient of the pixel's
column (zeros included), in float32 eps; in 2D also for the 2theta and chi
marginals (the pixel's column summed over the other axis). And how far
pyFAI's CSR and CSC differ from each other.
An independent check of a disputed pixel is grid sampling of the polygon
(matplotlib Path): see MATH.md section 4b.
"""
import math
import random
from fractions import Fraction as F
import numpy as np
import scipy.sparse
import pyFAI
import pyFAI.detectors
from pyFAI.ext.splitPixelFullCSR import FullSplitCSR_1d, FullSplitCSR_2d
from pyFAI.ext.splitPixelFullCSC import FullSplitCSC_1d, FullSplitCSC_2d
from exact import area, area2, clip_rect
from check_2d1d import V

EPS32 = 2.0 ** -23
TWOPI = F(2 * math.pi)       # the double pyFAI's chi range is built from


def distort(det, amplitude=0.3, seed=0):
    """Give det irregular pixels: move its shared corner grid by a smooth
    random field (a few sine modes, periods 20 to 100 pixels, up to
    `amplitude` pixel in y and x). Neighbours keep sharing corners."""
    c = det.get_pixel_corners()                     # (ny, nx, 4, (z, y, x)), corner
    ny, nx = c.shape[:2]                            # order (y0,x0) (y1,x0) (y1,x1) (y0,x1)
    g = np.zeros((ny + 1, nx + 1, 3), np.float64)
    g[:ny, :nx], g[ny, :nx], g[:ny, nx], g[ny, nx] = c[:, :, 0], c[-1, :, 1], c[:, -1, 3], c[-1, -1, 2]
    rs = np.random.RandomState(seed)
    iy, ix = np.mgrid[:ny + 1, :nx + 1]
    for axis, pixel in ((1, det.pixel1), (2, det.pixel2)):
        f = 0
        for _ in range(3):
            ky, kx = 2 * np.pi / rs.uniform(20, 100, 2)
            f = f + np.sin(ky * iy + kx * ix + rs.uniform(0, 2 * np.pi))
        g[..., axis] += amplitude * pixel * f / 3
    c = np.stack([g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]], axis=2)
    det.set_pixel_corners(np.ascontiguousarray(c, dtype=np.float32))
    return det


def geometry(distorted=False):
    det = pyFAI.detectors.detector_factory("Pilatus100k")
    if distorted:
        distort(det)
    ai = pyFAI.load({"detector": det, "dist": 0.1, "poni1": 0.01, "poni2": 0.02,
                     "wavelength": 1e-10})
    pos = ai.array_from_unit(shape=det.shape, typ="corner", unit="2th_deg")
    return np.ascontiguousarray(pos, dtype=np.float32)


def quad(pos, i):
    """Exact corners of pixel i, chi unwrapped about the first corner."""
    q = [(F(float(a)), F(float(b))) for a, b in pos[i]]
    out = [q[0]]
    for x, y in q[1:]:
        while y - q[0][1] > TWOPI / 2:
            y -= TWOPI
        while q[0][1] - y > TWOPI / 2:
            y += TWOPI
        out.append((x, y))
    return out


def ours_1d(q, edges):
    tris = (q[0], q[1], q[2]), (q[0], q[2], q[3])
    total = sum(F(area2(t), 2) for t in tris)
    w = []
    for k in range(len(edges) - 1):
        s = F(0)
        for t in tris:
            a2 = area2(t)
            if a2 == 0:
                continue
            xs = sorted(v[0] for v in t)
            s += (1 if a2 > 0 else -1) * (V(xs, F(abs(a2), 2), edges[k + 1]) - V(xs, F(abs(a2), 2), edges[k]))
        w.append(s / total)
    return w


def ours_2d(q, e0, e1):
    tris = (q[0], q[1], q[2]), (q[0], q[2], q[3])
    total = sum(F(area2(t), 2) for t in tris)
    w = np.zeros((len(e0) - 1, len(e1) - 1))
    xs = [v[0] for v in q]
    for shift in (-TWOPI, 0, TWOPI):
        ys = [v[1] + shift for v in q]
        if max(ys) <= e1[0] or min(ys) >= e1[-1]:
            continue
        for i in range(len(e0) - 1):
            if max(xs) <= e0[i] or min(xs) >= e0[i + 1]:
                continue
            for j in range(len(e1) - 1):
                if max(ys) <= e1[j] or min(ys) >= e1[j + 1]:
                    continue
                s = F(0)
                for t in tris:
                    a2 = area2(t)
                    if a2 == 0:
                        continue
                    tt = [(x, y + shift) for x, y in t]
                    if a2 < 0:
                        tt = tt[::-1]
                    s += (1 if a2 > 0 else -1) * area(clip_rect(tt, e0[i], e0[i + 1], e1[j], e1[j + 1]))
                w[i, j] += float(s / total)
    return w


def groups(pos, rng, nrandom):
    """Pixel indices: beam centre, chi crossing, random others."""
    flat = pos.reshape(-1, 4, 2)
    chi = flat[:, :, 1]
    tth = flat[:, :, 0]
    crossing = np.nonzero(chi.max(1) - chi.min(1) > np.pi)[0]
    centre = np.argsort(tth.min(1))[:4]              # pixels nearest the beam
    centre = np.array([i for i in centre if i in set(crossing)]) if len(crossing) else centre
    crossing = np.array([i for i in crossing if i not in set(centre)])
    others = np.array([i for i in rng.sample(range(len(flat)), nrandom)
                       if i not in set(crossing) and i not in set(centre)])
    return (("beam centre", centre), ("chi crossing", crossing), ("others", others))


def column_csr(M, npix, nout):
    return scipy.sparse.csr_matrix((M.data, M.indices, M.indptr), shape=(nout, npix)).tocsc()


def column_csc(M, npix, nout):
    return scipy.sparse.csc_matrix((M.data, M.indices, M.indptr), shape=(nout, npix))


def main(nbins=200, bins2=(60, 36), nrandom=1500, seed=11):
    for distorted in (False, True):
        print("pyfai, %s detector:" % ("distorted" if distorted else "regular"))
        run(geometry(distorted), nbins, bins2, nrandom, random.Random(seed))


def run(pos, nbins, bins2, nrandom, rng):
    npix = pos.shape[0] * pos.shape[1]
    flat = pos.reshape(-1, 4, 2)
    sel = groups(pos, rng, nrandom)

    r1, c1 = FullSplitCSR_1d(pos, bins=nbins), FullSplitCSC_1d(pos, bins=nbins)
    rng2 = (-math.pi, math.pi)
    r2 = FullSplitCSR_2d(pos, bins=bins2, pos1_range=rng2)
    c2 = FullSplitCSC_2d(pos, bins=bins2, pos1_range=rng2)
    A1, B1 = column_csr(r1, npix, nbins), column_csc(c1, npix, nbins)
    n2 = bins2[0] * bins2[1]
    A2, B2 = column_csr(r2, npix, n2), column_csc(c2, npix, n2)
    print("  pyfai %s: %s pixels, max |CSR - CSC|: 1D %.3g, 2D %.3g float32 eps"
          % (pyFAI.version, npix, abs(A1 - B1).max() / EPS32, abs(A2 - B2).max() / EPS32))

    e1d = [F(r1.pos0_min) + k * F(r1.delta) for k in range(nbins + 1)]
    e0 = [F(r2.pos0_min) + k * F(r2.delta0) for k in range(bins2[0] + 1)]
    e1 = [F(r2.pos1_min) + k * F(r2.delta1) for k in range(bins2[1] + 1)]
    for name, idx in sel:
        d1 = d2 = dm0 = dm1 = 0.0
        worst1 = worst2 = None
        for i in idx:
            q = quad(flat, i)
            mine = np.array([float(x) for x in ours_1d(q, e1d)])
            theirs = A1[:, i].toarray().ravel()
            d = np.abs(mine - theirs).max() / EPS32
            if d > d1:
                d1, worst1 = d, i
            mine = ours_2d(q, e0, e1)               # row index = i0 * bins1 + i1
            theirs = A2[:, i].toarray().reshape(bins2)
            d = np.abs(mine - theirs).max() / EPS32
            dm0 = max(dm0, np.abs(mine.sum(1) - theirs.sum(1)).max() / EPS32)
            dm1 = max(dm1, np.abs(mine.sum(0) - theirs.sum(0)).max() / EPS32)
            if d > d2:
                d2, worst2 = d, i
        print("  %-12s %5d pixels, max |pyfai - ours| in float32 eps: 1D %.3g;"
              " 2D %.3g, 2theta marginal %.3g, chi marginal %.3g (worst pixels %s, %s)"
              % (name, len(idx), d1, d2, dm0, dm1, worst1, worst2))


if __name__ == "__main__":
    main()
