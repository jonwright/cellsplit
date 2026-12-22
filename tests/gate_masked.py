"""Gate 10: masked operators (cs_tomo2d_forward_masked / back_masked) ==
the oracle matrix restricted to the masks, exactly. Voxel masks are grain-like
(a disc or a rectangle), empty, full or NULL; data masks random, empty, full
or NULL. Values outside the masks are set beyond the input bound: they must
be ignored (no CS_ERR_RANGE, no effect)."""
import numpy as np
from common import cases, fixed_cases, ncases, rand_in, script_main, CSError
from gate_operator import frames_cases

CS_ERR_UNSUPPORTED = -4


def grain(rs, n0, n1):
    r, c = np.mgrid[:n0, :n1]
    if rs.rand() < 0.5:
        cy, cx, rad = rs.uniform(0, n0), rs.uniform(0, n1), rs.uniform(0.5, max(n0, n1) / 2)
        return ((r - cy) ** 2 + (c - cx) ** 2 <= rad ** 2).ravel().astype(np.uint8)
    r0, c0 = rs.randint(0, n0), rs.randint(0, n1)
    return ((r >= r0) & (r < r0 + rs.randint(1, n0 + 1)) & (c >= c0) & (c < c0 + rs.randint(1, n1 + 1))).ravel().astype(np.uint8)


def run(be, full=False):
    n = ncases(80 if full else 25)
    rs = np.random.RandomState(10)
    ncase = ndecl = 0
    for i, c in enumerate(fixed_cases() + cases(5005, n) + frames_cases()):
        M = np.array(c.ref(), dtype=object)
        p = c.plan(be)
        bx, by = be.bounds(p)
        act = np.ones(p.nvox, bool) if c.mask is None else np.asarray(c.mask) != 0
        for k in range(3):
            vm = [None, np.zeros(p.nvox, np.uint8), np.ones(p.nvox, np.uint8)][k] if i % 4 == 0 else grain(rs, c.n0, c.n1)
            dm = [None, (rs.rand(p.nrow) < 0.5).astype(np.uint8), np.zeros(p.nrow, np.uint8)][k] if i % 3 == 0 \
                else (rs.rand(p.nrow) < 0.7).astype(np.uint8)
            vmb = np.ones(p.nvox, bool) if vm is None else vm != 0
            dmb = np.ones(p.nrow, bool) if dm is None else dm != 0
            x = rand_in(rs, p.nvox, bx)
            y = rand_in(rs, p.nrow, by)
            x[~(vmb & act)] = 2 ** 31 - 1          # outside the masks: beyond the bound, ignored
            y[~dmb] = -(2 ** 31)
            xin = np.where(vmb & act, x, 0).astype(object)
            yin = np.where(dmb, y, 0).astype(object)
            want_y = np.where(dmb, M.dot(xin), 0).tolist()
            want_x = np.where(vmb & act, M.T.dot(yin), 0).tolist()
            try:
                got_y = be.forward_masked(p, x, vm, dm).tolist()
                got_x = be.back_masked(p, y, vm, dm).tolist()
            except CSError as e:
                if e.rc != CS_ERR_UNSUPPORTED:
                    raise
                ndecl += 1
                continue
            assert got_y == want_y, "forward_masked case %d %r" % (i, c)
            assert got_x == want_x, "back_masked case %d %r" % (i, c)
            ncase += 1
    nbig = big_check(be, rs) if (full and not be.is_oracle) else 0
    return "%d masked forward/back pairs exact (grain, empty, full, NULL masks); %d declined; %d large vs plain" % (
        ncase, ndecl, nbig)


def big_check(be, rs):
    """Larger problems (the windowed and box-restricted fast paths): masked ==
    plain operator with zeroed inputs and outputs, all kinds, W 14 and 20."""
    import math
    from common import Case
    k = 0
    for kind in (0, 1, 2, 3, 4):
        for W in (14, 20):
            if kind == 4 and W > 14:
                continue
            N = 160
            c = Case(n0=N, n1=N, mask=None, kind=kind, geom="grid", G=24, W=W,
                     theta=list(np.linspace(0, math.pi, 90, endpoint=False) + 0.01), ndet=N + 9, width=1.0)
            p = c.plan(be)
            bx, by = be.bounds(p)
            for vm in (grain(rs, N, N), None):
                for dm in ((rs.rand(p.nrow) < 0.6).astype(np.uint8), None):
                    vmb = np.ones(p.nvox, bool) if vm is None else vm != 0
                    dmb = np.ones(p.nrow, bool) if dm is None else dm != 0
                    x, y = rand_in(rs, p.nvox, min(bx, 30000)), rand_in(rs, p.nrow, min(by, 30000))
                    want_y = np.where(dmb, be.forward(p, np.where(vmb, x, 0).astype(np.int32)), 0)
                    want_x = np.where(vmb, be.back(p, np.where(dmb, y, 0).astype(np.int32)), 0)
                    assert np.array_equal(be.forward_masked(p, x, vm, dm), want_y), "big forward_masked kind %d W %d" % (kind, W)
                    assert np.array_equal(be.back_masked(p, y, vm, dm), want_x), "big back_masked kind %d W %d" % (kind, W)
                    k += 1
    return k


if __name__ == "__main__":
    script_main("masked", run)
