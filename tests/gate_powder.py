"""Gate 8: powder 1D (include/cellsplit/powder1d.h) == oracle/fixed_powder1d.py:
csc-int, csc-run-int16, csc-nosplit, CSR, lost and sizes, entry by entry.
Library: CELLSPLIT_POWDER (default build/libcellsplit.so); skipped if absent."""
import ctypes
import math
import os
import random
import numpy as np
from backend import ROOT
from common import Skip, script_main
import fixed_powder1d as P

CS_SPLIT, CS_NOSPLIT = 0, 1


def lib():
    path = os.environ.get("CELLSPLIT_POWDER", os.path.join(ROOT, "build", "libcellsplit.so"))
    if not os.path.exists(path):
        raise Skip("no powder library at %s" % path)
    L = ctypes.CDLL(path)
    i64p, u32p = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint32)
    L.cs_powder1d_plan_len.restype = ctypes.c_size_t
    L.cs_powder1d_plan_len.argtypes = [ctypes.c_int]
    L.cs_powder1d_plan.argtypes = [i64p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                   ctypes.c_int, ctypes.c_double, ctypes.c_double, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    for n in ("sizes", "csc_int", "csc_run16", "csc_nosplit", "csr", "lost"):
        getattr(L, "cs_powder1d_" + n).restype = ctypes.c_int
    return L


def ptr(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


def p64(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def rc_ok(rc, what):
    assert rc == 0, "%s returned %d" % (what, rc)


def pixel_sets(rng, quick):
    """(name, corners float32 [n,4,2], centres float32 [n], x0, dx, nbins)"""
    out = []
    n = 300 if quick else 2000
    import check_fixed_powder1d as C
    corners = np.array([C.random_pixel(rng) for _ in range(n)], np.float32)
    corners[::10, 1, 0] = np.floor(corners[::10, 1, 0])             # corners on bin edges
    corners[::37, :, 0] = corners[::37, :1, 0]                      # zero width in x
    centres = corners[:, :, 0].mean(axis=1).astype(np.float32)
    centres[::11] = np.floor(centres[::11])                         # centres on bin edges
    for dx in (1.0, 0.25):
        out.append(("random dx=%g" % dx, corners, centres, 0.3, dx, 400))
    try:
        import check_pyfai as CP
        pos = CP.geometry().reshape(-1, 4, 2)
        sel = np.r_[np.argsort(pos[:, :, 0].min(1))[:50], np.arange(0, len(pos), len(pos) // (200 if quick else 1500))]
        cp = np.ascontiguousarray(pos[sel])
        out.append(("pyFAI Pilatus100k", cp, cp[:, :, 0].mean(1).astype(np.float32),
                    float(cp[:, :, 0].min()) - 0.01, 0.17, 220))
    except Exception:                          # pyFAI missing: random sets only
        pass
    return out


def check_one(L, name, corners, centres, x0, dx, nbins, kind, G, GC, W, active):
    npix = len(corners)
    plan = np.zeros(L.cs_powder1d_plan_len(npix), np.int64)
    rc_ok(L.cs_powder1d_plan(p64(plan), plan.size, ptr(corners), ptr(centres), ptr(active), npix,
                             x0, dx, nbins, kind, G, GC, W, 2), "plan")
    act = np.ones(npix, bool) if active is None else active != 0
    ent, lost = [], []
    for i in range(npix):
        if not act[i]:
            e, lo = [], 0
        elif kind == CS_SPLIT:
            e, lo = P.Pixel(corners[i], x0, dx, G, GC, W).weights(nbins)
        else:
            e, lo = P.nosplit(centres[i], x0, dx, G, W, nbins)
        ent.append(e)
        lost.append(lo)
    nnz = sum(len(e) for e in ent)
    runs = [list(range(e[0][0], e[-1][0] + 1)) if e else [] for e in ent]
    nruns = sum(len(r) for r in runs)
    ctx = "%s kind=%d G=%d W=%d" % (name, kind, G, W)
    sizes = np.zeros(5, np.int64)
    rc_ok(L.cs_powder1d_sizes(p64(plan), p64(sizes), 1), "sizes")
    want = [nnz, nruns, 8 * nnz + 4 * (npix + 1), 2 * nruns + 4 * npix + 4 * (npix + 1) if W <= 15 else -1, 4 * npix]
    assert sizes.tolist() == want, "sizes %r != %r; %s" % (sizes.tolist(), want, ctx)
    ip, ix, dt = np.zeros(npix + 1, np.uint32), np.zeros(nnz, np.uint32), np.zeros(nnz, np.uint32)
    rc_ok(L.cs_powder1d_csc_int(p64(plan), ptr(ip), ptr(ix), ptr(dt), ctypes.c_int64(nnz), 2), "csc_int")
    assert ip.tolist() == list(np.cumsum([0] + [len(e) for e in ent])), "csc_int indptr " + ctx
    assert ix.tolist() == [k for e in ent for k, _ in e], "csc_int indices " + ctx
    assert dt.tolist() == [w for e in ent for _, w in e], "csc_int data " + ctx
    if W <= 15:
        ip, ix, dt = np.zeros(npix + 1, np.uint32), np.zeros(npix, np.uint32), np.zeros(nruns, np.uint16)
        rc_ok(L.cs_powder1d_csc_run16(p64(plan), ptr(ip), ptr(ix), ptr(dt), ctypes.c_int64(nruns), 2), "csc_run16")
        assert ip.tolist() == list(np.cumsum([0] + [len(r) for r in runs])), "run16 indptr " + ctx
        assert ix.tolist() == [r[0] if r else 0 for r in runs], "run16 start " + ctx
        dd = [dict(e).get(k, 0) for e, r in zip(ent, runs) for k in r]
        assert dt.tolist() == dd, "run16 data " + ctx
    if kind == CS_NOSPLIT:
        ix = np.zeros(npix, np.uint32)
        rc_ok(L.cs_powder1d_csc_nosplit(p64(plan), ptr(ix), 2), "csc_nosplit")
        assert ix.tolist() == [e[0][0] if e else nbins for e in ent], "nosplit " + ctx
    lo = np.zeros(npix, np.int64)
    rc_ok(L.cs_powder1d_lost(p64(plan), p64(lo), 3), "lost")
    assert lo.tolist() == lost, "lost " + ctx
    rows = sorted((k, i, w) for i, e in enumerate(ent) for k, w in e)
    rp, ri, rd = np.zeros(nbins + 1, np.int64), np.zeros(nnz, np.int32), np.zeros(nnz, np.uint32)
    rc_ok(L.cs_powder1d_csr(p64(plan), p64(rp), ptr(ri), ptr(rd), ctypes.c_int64(nnz), 7), "csr")
    assert ri.tolist() == [i for _, i, _ in rows] and rd.tolist() == [w for _, _, w in rows], "csr " + ctx
    return nnz


def run(be=None, full=False):
    L = lib()
    rng = random.Random(29)
    tot = ncase = 0
    for name, corners, centres, x0, dx, nbins in pixel_sets(rng, not full):
        active = (np.arange(len(corners)) % 5 != 2).astype(np.uint8)
        for kind in (CS_SPLIT, CS_NOSPLIT):
            for G, GC, W, a in ((24, 24, 24, None), (16, 20, 15, active), (20, 12, 12, None)):
                tot += check_one(L, name, corners, centres, x0, dx, nbins, kind, G, GC, W, a)
                ncase += 1
    return "%d cases, %d entries: csc-int, csc-run-int16, nosplit, CSR, lost, sizes identical to oracle" % (ncase, tot)


if __name__ == "__main__":
    script_main("powder", run)
