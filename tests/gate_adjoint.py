"""Gate 3: <A x, y> == <x, A^T y> as Python ints on large problems (C backend only)."""
import math
import numpy as np
from common import ncases, rand_in, script_main, Skip, Case
from backend import CSError

CS_ERR_UNSUPPORTED = -4


def dot(a, b):
    return int(np.dot(a.astype(object), b.astype(object)))


def run(be, full=False):
    if be.is_oracle:
        raise Skip("needs the C backend (oracle too slow)")
    big = ncases(256 if full else 64)
    specs = [(big, big, big, 24, 24), (100, 77, 130, 24, 24), (64, 64, 64, 12, 12), (40, 56, 33, 24, 30)]
    if not full:
        specs = [(big, big, big, 24, 24), (30, 22, 40, 24, 24), (24, 24, 24, 12, 12), (20, 28, 17, 24, 30)]
    rs = np.random.RandomState(9)
    cnt = nunsup = 0
    for n0, n1, na, G, W in specs:
        for kind in (0, 1, 2, 3, 4):
            if kind == 4 and W > 24:                  # CS_STRIP_FAST: W <= 24
                continue
            for geom in ("grid", "frames"):
                for masked in (False, True):
                    if masked and (geom == "frames" or kind):
                        continue
                    mask = (rs.rand(n0 * n1) < 0.5).astype(np.uint8) if masked else None
                    ang = np.linspace(0, 2 * math.pi, na, endpoint=False) + 0.0123
                    if geom == "grid":
                        c = Case(n0=n0, n1=n1, mask=mask, kind=kind, geom=geom, G=G, W=W,
                                 theta=ang, ndet=int(max(n0, n1) * 1.2), width=1.0)
                    else:
                        nf = 2 * na
                        c = Case(n0=n0, n1=n1, mask=mask, kind=kind, geom=geom, G=G, W=W,
                                 theta=rs.uniform(0, 2 * math.pi, nf), width=1.0,
                                 dty=rs.uniform(-0.8, 0.8, nf) * max(n0, n1))
                    p = c.plan(be)
                    bx, by = be.bounds(p)
                    for _ in range(2):
                        x, y = rand_in(rs, p.nvox, bx), rand_in(rs, p.nrow, by)
                        try:
                            fx, by_ = be.forward(p, x), be.back(p, y)
                        except CSError as e:              # a build may decline: counted, not passed
                            if e.rc != CS_ERR_UNSUPPORTED:
                                raise
                            nunsup += 1
                            break
                        lhs = dot(fx, y.astype(np.int64))
                        rhs = dot(x.astype(np.int64), by_)
                        assert lhs == rhs, "adjoint %dx%d %d angles %s %s G=%d W=%d: %d != %d" % (
                            n0, n1, na, geom, c.kind, G, W, lhs, rhs)
                        if n0 * n1 * na <= 400000:   # exact Python ints on the CSR nonzeros
                            ip, ix, d = be.csr(p)
                            rows = np.repeat(np.arange(p.nrow), np.diff(ip))
                            t = d.astype(object) * x[ix].astype(object)
                            assert int(np.dot(t, y[rows].astype(object))) == lhs, "CSR sum != <Ax,y> %dx%d" % (n0, n1)
                        cnt += 1
    return "%d random <Ax,y> == <x,A^T y> checks, up to %dx%d with %d angles; %d declined (CS_ERR_UNSUPPORTED)" % (
        cnt, big, big, big, nunsup)


if __name__ == "__main__":
    script_main("adjoint", run)
