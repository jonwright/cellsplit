"""Powder matrix x uint16 frame: csc-run-int16 (scalar C) vs packed 16-pixel tiles (AVX-512).

  python3 bench/powder_packed.py

Needs build/libcellsplit_powder.so (make powder) and build/libcellsplit_powder_dot.so
(make powder_dot). Weights are W = 15 (uint16 layout). Reference: numpy int64 M @ frame with M
from csc-int arrays of the same plan. Both kernels must equal it, at 1 and 48 threads.
Pilatus100k (200 bins) and Eiger2_CdTe_4M (200 and 2000 bins; the 2000-bin edges are the
200-bin edges split into tenths). Timing: best of 5, kernel only (matrix already packed).
"""
import ctypes
import os
import sys
import time
import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import powder_bslz4_roundtrip as R   # noqa: E402

vp = ctypes.c_void_p
NT = 48
W = 15


def dot_lib():
    L = ctypes.CDLL(os.path.join(HERE, "..", "build", "libcellsplit_powder_dot.so"))
    L.cs_powder_dot_run16.argtypes = [vp, vp, vp, vp, ctypes.c_int64, ctypes.c_int64, ctypes.c_int, vp]
    L.cs_powder_dot_packed.argtypes = [vp] * 6 + [ctypes.c_int64, ctypes.c_int64, ctypes.c_int, vp]
    for f in (L.cs_powder_dot_run16, L.cs_powder_dot_packed):
        f.restype = ctypes.c_int
    return L


def pack(ip, start, data, npix):
    """csc-run-int16 (indptr uint32, start uint32, data uint16) -> packed tiles, as powder_dot.c reads them."""
    ip = ip.astype(np.int64)
    nt = -(-npix // 16)
    n = np.zeros(nt * 16, np.int64)
    n[:npix] = np.diff(ip)
    st = np.zeros(nt * 16, np.int64)
    st[:npix] = start
    ne = (n > 0).reshape(nt, 16)
    st2, n2 = st.reshape(nt, 16), n.reshape(nt, 16)
    base = np.where(ne, st2, np.iinfo(np.int64).max).min(axis=1)
    base = np.where(ne.any(axis=1), base, 0)
    off = np.where(ne, st2 - base[:, None], 0)
    nw = n2.max(axis=1)
    assert off.min() >= 0 and off.max() < 256, "pixel offset within a tile must fit uint8"
    assert nw.max() < 256
    woff = np.zeros(nt, np.int64)
    woff[1:] = np.cumsum(16 * nw)[:-1]
    tw = np.zeros(int(16 * nw.sum()), np.uint16)
    pix = np.repeat(np.arange(npix), np.diff(ip))
    j = np.arange(ip[-1]) - ip[pix]
    tw[woff[pix // 16] + 16 * j + pix % 16] = data[:ip[-1]]
    return dict(tbase=base.astype(np.int32), tnw=nw.astype(np.uint8), twoff=woff.astype(np.uint32),
                toff=off.reshape(-1).astype(np.uint8), tw=tw)


def ptr(a):
    return a.ctypes.data_as(vp)


def apply_matrix(D, arrs, frame, npix, nbins, nt, out):
    if arrs["kind"] == "run16":
        ip, st, dt = arrs["ip"], arrs["st"], arrs["dt"]
        return D.cs_powder_dot_run16(ptr(ip), ptr(st), ptr(dt), ptr(frame), npix, nbins, nt, ptr(out))
    p = arrs["packed"]
    return D.cs_powder_dot_packed(ptr(p["tbase"]), ptr(p["tnw"]), ptr(p["twoff"]), ptr(p["toff"]),
                                  ptr(p["tw"]), ptr(frame), npix, nbins, nt, ptr(out))


def bytes_per_pixel(arrs, npix):
    if arrs["kind"] == "run16":
        return arrs["sizes"][3] / npix          # cs_powder1d_sizes: 2 runs + 4 npix + 4 (npix + 1)
    return sum(a.nbytes for a in arrs["packed"].values()) / npix


def best_of(fn, n=5):
    best = None
    for _ in range(n):
        t = time.perf_counter()
        fn()
        dt = time.perf_counter() - t
        best = dt if best is None else min(best, dt)
    return best


def setup(L, corners, x0, dx, nbins):
    """-> (run16 arrays, packed arrays, csc-int M) from one W = 15 plan."""
    npix = len(corners)
    plan, sizes, (ip, st, dt) = R.build(L, corners, x0, dx, nbins, W=W, run16=True)
    assert sizes[3] == 2 * sizes[1] + 8 * npix + 4 and sizes[1] == len(dt)
    _, _, (cip, cix, cdt) = R.build(L, corners, x0, dx, nbins, W=W, run16=False)
    run = dict(kind="run16", ip=ip, st=st, dt=dt, sizes=sizes)
    packed = dict(kind="packed", packed=pack(ip, st, dt, npix))
    M = sp.csc_matrix((cdt.astype(np.int64), cix, cip), shape=(nbins, npix))
    return run, packed, M


def check(L, D, name, corners, x0, dx, nbins, shape):
    npix = len(corners)
    run, packed, M = setup(L, corners, x0, dx, nbins)
    frame = np.random.RandomState(2).randint(0, 65536, shape).astype(np.uint16).ravel()
    want = M @ frame.astype(np.int64)
    for kind, arrs in (("run16", run), ("packed", packed)):
        for nt in (1, NT):
            out = np.zeros(nbins, np.int64)
            assert apply_matrix(D, arrs, frame, npix, nbins, nt, out) == 0
            ok = np.array_equal(out, want)
            print("  check %-14s %-7s threads %2d: equal to numpy int64 M @ frame: %s"
                  % (name, kind, nt, ok))
            assert ok, (name, kind, nt, np.flatnonzero(out != want)[:10])


def main():
    L = R.lib()
    D = dot_lib()
    pc, px0, pdx, pshape = R.pilatus()
    check(L, D, "Pilatus100k/200", pc, px0, pdx, 200, pshape)
    ec, ex0, edx, eshape = R.eiger4m()
    print("Eiger2_CdTe_4M: %d pixels, shape %s" % (len(ec), eshape))
    check(L, D, "4M/200", ec, ex0, edx, 200, eshape)
    check(L, D, "4M/2000", ec, ex0, edx / 10, 2000, eshape)

    frame = np.random.RandomState(3).randint(0, 65536, eshape).astype(np.uint16).ravel()
    npix = len(ec)
    print("\n4M detector, %d pixels, W = %d; best of 5 per frame, kernel only" % (npix, W))
    print("%-7s %-8s %-8s %-14s %-14s" % ("bins", "threads", "layout", "ms / frame", "bytes / pixel"))
    for nbins, dx in ((200, edx), (2000, edx / 10)):
        run_arr, packed, _ = setup(L, ec, ex0, dx, nbins)
        for nt in (1, NT):
            out = np.zeros(nbins, np.int64)
            for name, arrs in (("run16", run_arr), ("packed", packed)):
                t = best_of(lambda: apply_matrix(D, arrs, frame, npix, nbins, nt, out))
                print("%-7d %-8d %-8s %-14.3f %-14.3f" % (nbins, nt, name, t * 1e3,
                                                          bytes_per_pixel(arrs, npix)))


if __name__ == "__main__":
    main()
