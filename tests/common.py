"""Shared helpers for the gates: random problems, oracle reference matrices, sparse checks."""
import math
import os
import random
import sys

import numpy as np

from backend import ROOT, KINDS, KIND_NAMES, CSError, O  # noqa: F401

sys.path.insert(0, os.path.join(ROOT, "checks"))

SPECIAL = [0.0, math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 2]
WIDTHS = [1.0, 0.5, 2.0, 1.25]


class Skip(Exception):
    pass


def ncases(default):
    return int(os.environ.get("CELLSPLIT_NCASES", default))


class Case(object):
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        d = dict(self.__dict__)
        d["mask"] = None if self.mask is None else "".join(str(int(m)) for m in self.mask)
        return "Case(%s)" % ", ".join("%s=%r" % kv for kv in sorted(d.items()))

    def plan(self, be, kind=None):
        k = self.kind if kind is None else kind
        if self.geom == "grid":
            return be.plan_grid(self.n0, self.n1, self.mask, self.theta, self.ndet, self.width,
                                k, self.G, self.W)
        return be.plan_frames(self.n0, self.n1, self.mask, self.theta, self.dty, self.width,
                              k, self.G, self.W)

    def plan_q(self, be):
        assert self.geom == "frames"
        f = 2 ** (self.G - 1)
        Cq = [O.llround(math.cos(t) * f) for t in self.theta]
        Sq = [O.llround(math.sin(t) * f) for t in self.theta]
        return be.plan_frames_q(self.n0, self.n1, self.mask, Cq, Sq, self.dty, self.width,
                                self.kind, self.G, self.W)

    def edges(self):
        if self.geom == "grid":
            return O.grid_edges(len(self.theta), self.ndet, self.width, self.G)
        return O.frame_edges(self.dty, self.width, self.G)

    def ref(self, kind=None):
        """Dense oracle matrix (int64, nrow x nvox) with masked-out voxels zeroed."""
        k = self.kind if kind is None else kind
        M = O.matrix(self.n0, self.n1, self.theta, self.edges(), KINDS[k], self.G, self.W)
        M = np.array(M, dtype=np.int64).reshape(-1, self.n0 * self.n1)
        if self.mask is not None:
            M[:, np.asarray(self.mask) == 0] = 0
        return M


def make_case(rng, i, max_n=6):
    n0, n1 = rng.randint(1, max_n), rng.randint(1, max_n)
    kind = i % 5
    geom = "grid" if (i // 3) % 2 == 0 else "frames"
    G = W = 24 if (i // 6) % 2 == 0 else 12
    r = rng.random()
    if r < 0.15:
        mask = None
    elif r < 0.25:
        mask = np.ones(n0 * n1, np.uint8)
    elif r < 0.35:
        mask = np.zeros(n0 * n1, np.uint8)
    else:
        p = rng.uniform(0.2, 0.9)
        mask = np.array([rng.random() < p for _ in range(n0 * n1)], np.uint8)
    width = rng.choice(WIDTHS)
    m = max(n0, n1)
    pick = lambda: rng.choice(SPECIAL) if rng.random() < 0.6 else rng.uniform(0, 2 * math.pi)
    if kind == 4:                     # CS_STRIP_FAST: W <= 14
        W = min(W, 14)
    c = dict(n0=n0, n1=n1, mask=mask, kind=kind, geom=geom, G=G, W=W, width=width)
    if geom == "grid":
        c["theta"] = [pick() for _ in range(rng.randint(1, 6))]
        c["ndet"] = rng.randint(1, int(m * 1.5 / width) * 2 + 2)
    else:
        n = rng.randint(3, 20)
        c["theta"] = [pick() for _ in range(n)]
        if rng.random() < 0.5:           # on multiples of width/4: edges and centres tie
            k = int(6 * m)
            c["dty"] = [rng.randint(-k, k) * width / 4 for _ in range(n)]
        else:
            c["dty"] = [rng.uniform(-1.2 * m, 1.2 * m) for _ in range(n)]
    return Case(**c)


def cases(seed, n, max_n=6):
    rng = random.Random(seed)
    return [make_case(rng, i, max_n) for i in range(n)]


def sparse_to_dense(indptr, indices, data, nmaj, nmin, by_row):
    """Check the structure (ascending, no stored zeros, dtypes) and return int64 dense (rows x cols)."""
    assert indptr.dtype == np.int64 and indices.dtype == np.int32 and data.dtype == np.uint32
    assert indptr[0] == 0 and indptr[-1] == len(data) and len(indptr) == nmaj + 1
    assert np.all(np.diff(indptr) >= 0)
    assert np.all(data != 0), "zero weight stored"
    D = np.zeros((nmaj, nmin), np.int64)
    for a in range(nmaj):
        ix = indices[indptr[a]:indptr[a + 1]]
        assert np.all(np.diff(ix) > 0), "indices not strictly ascending"
        assert len(ix) == 0 or (ix[0] >= 0 and ix[-1] < nmin)
        D[a, ix] = data[indptr[a]:indptr[a + 1]]
    return D if by_row else D.T


def apply_sparse(indptr, indices, data, v):
    """sum over each major slice of data * v[indices], int64 (wraps harmlessly, result in range)."""
    prod = data.astype(np.int64) * np.asarray(v, np.int64)[indices]
    c = np.concatenate([[0], np.cumsum(prod, dtype=np.int64)])
    return c[indptr[1:]] - c[indptr[:-1]]


def rand_in(rs, n, b):
    """n random int32 in [-b, b] (b clamped to int32), with some entries exactly at +-b."""
    b = min(int(b), 2 ** 31 - 1)
    a = rs.randint(-b, b + 1, size=n, dtype=np.int64)
    if n:
        a[rs.rand(n) < 0.2] = b
        a[rs.rand(n) < 0.2] = -b
    return a.astype(np.int32)


def fixed_cases():
    """Edge cases: angles 0, pi/4, pi/2, pi, 3pi/2; ties (voxel edges on bin edges); empty, full,
    partial mask; every kind; G=W=24 and 12; W=30; non-power-of-two widths; grid and frames."""
    out = []
    n0, n1 = 3, 4
    masks = [None, np.zeros(n0 * n1, np.uint8), np.ones(n0 * n1, np.uint8),
             np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0], np.uint8)]
    dty = [k / 4.0 for k in range(-10, 11)]
    for kind in range(5):
        for G in (24, 12):
            for mi, m in enumerate(masks):
                if mi == 3 and G == 12:
                    continue
                out.append(Case(n0=n0, n1=n1, mask=m, kind=kind, geom="grid", G=G, W=min(G, 14) if kind == 4 else G,
                                theta=list(SPECIAL), ndet=7, width=1.0))
                out.append(Case(n0=n0, n1=n1, mask=m, kind=kind, geom="frames", G=G, W=min(G, 14) if kind == 4 else G,
                                theta=[SPECIAL[i % 5] for i in range(len(dty))], dty=dty, width=1.0))
        # widest weights (W = 30: reciprocals above 32 bits) and bin widths that are
        # not powers of two, on both sides of the voxel size (GPU fast paths)
        for G, W, width in ((24, 30, 1.0), (20, 20, 0.37), (20, 20, 2.3), (16, 30, 0.7)):
            if kind == 4:                     # CS_STRIP_FAST: W <= 14
                W = min(W, 14)
            out.append(Case(n0=n0, n1=n1, mask=None, kind=kind, geom="grid", G=G, W=W,
                            theta=list(SPECIAL) + [0.3, 1.1, 2.0, 4.0], ndet=int(12 / width) + 2,
                            width=width))
            out.append(Case(n0=n0, n1=n1, mask=masks[3], kind=kind, geom="frames", G=G, W=W,
                            theta=[SPECIAL[i % 5] + 0.1 * (i % 3) for i in range(len(dty))],
                            dty=dty, width=width))
    return out


def script_main(name, run):
    """Run one gate from the command line: one-line summary, exit status."""
    from backend import get_backend
    try:
        be = get_backend()
        msg = run(be, full='--full' in sys.argv)
        print("%s: PASS  %s  [%s]" % (name, msg, be.name))
    except Skip as e:
        print("%s: SKIP  %s  [%s]" % (name, e, be.name))
    except (AssertionError, CSError) as e:
        print("%s: FAIL  %s" % (name, str(e)[:600]))
        sys.exit(1)
