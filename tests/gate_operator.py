"""Gate 2: forward == M x and back == M^T y exactly (Python ints, oracle matrix M);
inputs up to +-bound; bound+1 gives CS_ERR_RANGE and leaves the output untouched."""
import random
import numpy as np
from common import cases, fixed_cases, ncases, rand_in, script_main, Case, O
from backend import CS_ERR_RANGE

CS_ERR_UNSUPPORTED = -4


def supported(be, p):
    """False if this build declines the plan's operator (CS_ERR_UNSUPPORTED): counted, not passed."""
    y0 = np.zeros(p.nrow, np.int64)
    rc = be.forward_rc(p, np.zeros(p.nvox, np.int32), y0, 1)
    return rc != CS_ERR_UNSUPPORTED


def mv(M, x):
    return [sum(int(a) * int(b) for a, b in zip(row, x) if a) for row in M.tolist()]


def mtv(M, y):
    return [sum(int(M[i, v]) * int(y[i]) for i in range(M.shape[0]) if M[i, v])
            for v in range(M.shape[1])]


def run(be, full=False):
    n = ncases(120 if full else 30)
    rs = np.random.RandomState(5)
    nunsup = 0
    for i, c in enumerate(fixed_cases() + cases(2002, n)):
        M, p = c.ref(), c.plan(be)
        if not supported(be, p):
            nunsup += 1
            continue
        ctx = "case %d %r" % (i, c)
        if p.nactive == 0:
            bx = 1000                      # header: 2^(62-W) / nactive, undefined for an empty mask
            by = O.bound(c.W, p.nrow)
            rc = be.forward_rc(p, rand_in(rs, p.nvox, bx), np.zeros(p.nrow, np.int64), 1)
            assert rc == 0, "empty mask forward rc %d; %s" % (rc, ctx)
        else:
            bx, by = be.bounds(p)
        act = np.ones(p.nvox, bool) if c.mask is None else c.mask != 0
        for rep in range(5):
            x = rand_in(rs, p.nvox, bx)
            y = rand_in(rs, p.nrow, by)
            if rep == 3:                   # small values: int16 fast paths (W <= 14)
                x = rand_in(rs, p.nvox, min(bx, 300))
                y = rand_in(rs, p.nrow, min(by, 300))
            if rep == 4:                   # the int16 edge
                x = rand_in(rs, p.nvox, min(bx, 32767))
                y = rand_in(rs, p.nrow, min(by, 32767))
                x[::7] = -min(bx, 32768)
                y[::5] = min(by, 32767)
            if rep == 1:                   # all at +bound, then all at -bound
                x[:] = min(bx, 2 ** 31 - 1)
                y[:] = -min(by, 2 ** 31 - 1)
            if rep == 2:
                x[:] = -min(bx, 2 ** 31 - 1)
                y[:] = min(by, 2 ** 31 - 1)
            assert be.forward(p, x).tolist() == mv(M, x), "forward " + ctx
            assert be.back(p, y).tolist() == mtv(M, y), "back " + ctx
            x[~act] = 12345                # masked-out voxels are ignored
            assert be.forward(p, x).tolist() == mv(M, x), "forward masked-out input " + ctx
    nr = range_checks(be)
    return "%d+fixed cases x 5 inputs exact; %d range checks; %d cases declined (CS_ERR_UNSUPPORTED)" % (
        n, nr, nunsup)


def range_checks(be):
    """bound+1 must be representable in int32: W=30 small problems, W=24 with > 128 voxels/rows."""
    rng = random.Random(3)
    th = [0.0, 0.3, 1.1, 2.0, 4.0, 5.5]
    specs = [dict(n0=12, n1=12, ndet=26, G=24, W=24), dict(n0=4, n1=5, ndet=3, G=24, W=30),
             dict(n0=3, n1=3, ndet=2, G=20, W=30)]
    k = 0
    for s in specs:
        for kind in (0, 1, 2, 3, 4):
            if kind == 4 and s["W"] > 14:      # CS_STRIP_FAST: W <= 14
                continue
            c = Case(mask=None, kind=kind, geom="grid", theta=th, width=1.0, **s)
            p = c.plan(be)
            if not supported(be, p):
                continue
            bx, by = be.bounds(p)
            assert bx + 1 <= 2 ** 31 and by + 1 <= 2 ** 31, "test setup: bound too large for int32"
            rs = np.random.RandomState(k)
            for sign in (1, -1):
                x = rand_in(rs, p.nvox, bx)
                x[rng.randrange(p.nvox)] = sign * (bx + 1)
                y0 = np.full(p.nrow, 777, np.int64)
                assert be.forward_rc(p, x, y0, 1) == CS_ERR_RANGE, "forward range %r" % (s,)
                assert np.all(y0 == 777), "forward touched output on RANGE"
                y = rand_in(rs, p.nrow, by)
                y[rng.randrange(p.nrow)] = sign * (by + 1)
                x0 = np.full(p.nvox, 777, np.int64)
                assert be.back_rc(p, y, x0, 1) == CS_ERR_RANGE, "back range %r" % (s,)
                assert np.all(x0 == 777), "back touched output on RANGE"
                k += 1
    return k * 2


if __name__ == "__main__":
    script_main("operator", run)
