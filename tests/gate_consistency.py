"""Gate 4: thread counts 1, 2, 7, 0 identical; CSR-applied == forward; CSC-applied == back;
ROI (mask) == full with masked voxels zeroed in x (forward) / cut to the mask (back).
CPU instruction sets and CUDA against each other: gate_cross.py."""
import math
import numpy as np
from common import ncases, rand_in, script_main, apply_sparse, Case

THREADS = (1, 2, 7, 0)


def one(be, c, rs, ctx):
    p = c.plan(be)
    bx, by = be.bounds(p)
    x, y = rand_in(rs, p.nvox, bx), rand_in(rs, p.nrow, by)
    ref = None
    for nt in THREADS:
        r = (be.forward(p, x, nt), be.back(p, y, nt), be.nnz(p, nt), be.csr(p, nt), be.csc(p, nt))
        if p.grid and c.kind == 0:
            r += (be.lost(p, nt),)
        flat = [r[0], r[1], np.array([r[2]])] + list(r[3]) + list(r[4]) + list(r[5:])
        if ref is None:
            ref = flat
        else:
            for a, b in zip(ref, flat):
                assert a.dtype == b.dtype and np.array_equal(a, b), "nthreads=%d differs; %s" % (nt, ctx)
    fwd, bk = ref[0], ref[1]
    csr, csc = be.csr(p, 1), be.csc(p, 1)
    assert np.array_equal(apply_sparse(*csr, v=x), fwd), "CSR applied != forward; " + ctx
    assert np.array_equal(apply_sparse(*csc, v=y), bk), "CSC applied != back; " + ctx
    return p, x, y, fwd, bk


def roi(be, c, rs, ctx):
    """c has a mask; compare with the same problem unmasked."""
    pm, pf = c.plan(be), Case(**dict(c.__dict__, mask=None)).plan(be)
    bx, by = be.bounds(pf)                    # the full plan's (smaller) bound is valid for both
    x, y = rand_in(rs, pf.nvox, bx), rand_in(rs, pf.nrow, by)
    keep = c.mask != 0
    for nt in (1, 0):
        xm = x.copy()
        xm[~keep] = 0
        assert np.array_equal(be.forward(pm, x, nt), be.forward(pf, xm, nt)), "ROI forward; " + ctx
        full = be.back(pf, y, nt)
        full[~keep] = 0
        assert np.array_equal(be.back(pm, y, nt), full), "ROI back; " + ctx


def run(be, full=False):
    n = ncases(12 if full else 6)
    rs = np.random.RandomState(11)
    big = 5 if be.is_oracle else (40 if full else 16)
    cnt = 0
    for i in range(n):
        n0, n1 = big + i % 3, big + 1 + i % 2
        geom = "grid" if i % 2 == 0 else "frames"
        kind = (i // 2) % 3
        r2 = np.random.RandomState(i)
        mask = (r2.rand(n0 * n1) < 0.4).astype(np.uint8)
        kw = dict(n0=n0, n1=n1, kind=kind, geom=geom, G=24, W=24, width=1.0)
        if geom == "grid":
            kw.update(theta=[0.0, math.pi / 4, 1.0, 2.5, math.pi / 2], ndet=int(max(n0, n1) * 1.3))
        else:
            nf = 3 * max(n0, n1)
            kw.update(theta=r2.uniform(0, 2 * math.pi, nf), dty=r2.uniform(-1, 1, nf) * max(n0, n1))
        c = Case(mask=None, **kw)
        ctx = "case %d %s %s" % (i, geom, kind)
        one(be, c, rs, ctx)
        cm = Case(mask=mask, **kw)
        one(be, cm, rs, ctx + " masked")
        roi(be, cm, rs, ctx)
        cnt += 1
    return "%d problems: threads %s identical, CSR/CSC applied == forward/back, ROI == full" % (cnt, THREADS)


if __name__ == "__main__":
    script_main("consistency", run)
