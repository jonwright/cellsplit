"""cellsplit powder 1D matrices (csc-int, csc-run-int16) -> bslz4_to_sparse, exact round trip.

  python3 bench/powder_bslz4_roundtrip.py [--time]

Pilatus100k (checks/check_pyfai.py geometry), pyFAI FullSplitCSR_1d x0 / dx, 200 bins, W = 15
(run16) and W = 24 (csc-int).  A random uint16 frame is bitshuffle-lz4 compressed (hdf5plugin),
given to bslz4_to_sparse's integer dot; its int64 powder must equal the numpy int64 sum M @ frame
of our arrays.  bslz4's public API (fixed_point_matrix) quantises a float matrix; to give it our
integers as they are, FixedPointMatrix is constructed directly (internal class).  Set
BSLZ4_TO_SPARSE_PATH to a directory holding the bslz4_to_sparse package (e.g. a symlink to src/).
--time: build times (plan + csc-int + csc-run-int16) for Pilatus100k and Eiger2_CdTe_4M, bytes
and blosc2 sizes.
"""
import ctypes
import os
import sys
import tempfile
import time
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "checks"))
if os.environ.get("BSLZ4_TO_SPARSE_PATH"):
    sys.path.insert(0, os.environ["BSLZ4_TO_SPARSE_PATH"])

i64p = ctypes.POINTER(ctypes.c_int64)
vp = ctypes.c_void_p


def lib():
    L = ctypes.CDLL(os.path.join(ROOT, "build", "libcellsplit.so"))
    L.cs_powder1d_plan_len.restype = ctypes.c_size_t
    L.cs_powder1d_plan_len.argtypes = [ctypes.c_int]
    L.cs_powder1d_plan.argtypes = [vp, ctypes.c_size_t, vp, vp, vp, ctypes.c_int, ctypes.c_double,
                                   ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, ctypes.c_int]
    return L


def ptr(a):
    return a.ctypes.data_as(vp)


def build(L, corners, x0, dx, nbins, G=24, GC=24, W=24, nthreads=0, run16=False, timing=None):
    """-> plan, csc-int (indptr, indices, data) or csc-run-int16 (indptr, start, data)."""
    npix = len(corners)
    t = [time.perf_counter()]
    plan = np.zeros(L.cs_powder1d_plan_len(npix), np.int64)
    rc = L.cs_powder1d_plan(ptr(plan), plan.size, ptr(corners), None, None, npix, x0, dx, nbins, 0, G, GC, W, nthreads)
    assert rc == 0, rc
    t.append(time.perf_counter())
    sizes = np.zeros(5, np.int64)
    assert L.cs_powder1d_sizes(ptr(plan), ptr(sizes), nthreads) == 0
    t.append(time.perf_counter())
    ip = np.zeros(npix + 1, np.uint32)
    if run16:
        ix, dt = np.zeros(npix, np.uint32), np.zeros(sizes[1], np.uint16)
        rc = L.cs_powder1d_csc_run16(ptr(plan), ptr(ip), ptr(ix), ptr(dt), ctypes.c_int64(sizes[1]), nthreads)
    else:
        ix, dt = np.zeros(sizes[0], np.uint32), np.zeros(sizes[0], np.uint32)
        rc = L.cs_powder1d_csc_int(ptr(plan), ptr(ip), ptr(ix), ptr(dt), ctypes.c_int64(sizes[0]), nthreads)
    assert rc == 0, rc
    t.append(time.perf_counter())
    if timing is not None:
        timing.update(plan=t[1] - t[0], sizes=t[2] - t[1], fill=t[3] - t[2])
    return plan, sizes, (ip, ix, dt)


def pilatus():
    import check_pyfai as CP
    from pyFAI.ext.splitPixelFullCSR import FullSplitCSR_1d
    pos = CP.geometry()
    r = FullSplitCSR_1d(pos, bins=200)
    return np.ascontiguousarray(pos.reshape(-1, 4, 2)), float(r.pos0_min), float(r.delta), pos.shape[:2]


def eiger4m():
    import pyFAI
    import pyFAI.detectors
    det = pyFAI.detectors.detector_factory("Eiger2_CdTe_4M")
    ai = pyFAI.load({"detector": det, "dist": 0.15, "poni1": det.shape[0] * det.pixel1 / 2,
                     "poni2": det.shape[1] * det.pixel2 / 2, "wavelength": 1e-10})
    pos = np.ascontiguousarray(ai.array_from_unit(shape=det.shape, typ="corner", unit="2th_deg"), np.float32)
    x = pos[..., 0]
    lo, hi = float(x.min()), float(x.max())
    return pos.reshape(-1, 4, 2), lo, (hi - lo) / 200 * (1 + 1e-6), det.shape


def expand(ip, start, nbins):
    """csc-run-int16 -> per-entry bins (what bslz4's matrix object holds)."""
    n = np.diff(ip.astype(np.int64))
    pix = np.repeat(np.arange(len(n)), n)
    return (np.repeat(start, n).astype(np.int64) + np.arange(n.sum()) - ip[:-1].astype(np.int64)[pix]).astype(np.uint32)


def roundtrip():
    import h5py
    import hdf5plugin
    import scipy.sparse as sp
    import bslz4_to_sparse as b
    from bslz4_to_sparse import _matrix
    print("bslz4_to_sparse", b.version, b.__file__)
    L = lib()
    corners, x0, dx, shape = pilatus()
    nbins, npix = 200, len(corners)
    rng = np.random.RandomState(1)
    frame = rng.randint(0, 65536, shape).astype(np.uint16)
    with tempfile.TemporaryDirectory() as d:
        with h5py.File(os.path.join(d, "f.h5"), "w") as h:
            ds = h.create_dataset("f", data=frame[None], chunks=(1,) + shape, **hdf5plugin.Bitshuffle(cname="lz4"))
            chunk = ds.id.read_direct_chunk((0, 0, 0))[1]
    mask = np.ones(shape, np.uint8)
    for name, run16, W in (("csc-int", False, 24), ("csc-run-int16", True, 15)):
        plan, sizes, (ip, ix, dt) = build(L, corners, x0, dx, nbins, W=W, run16=run16)
        bins = expand(ip, ix, nbins) if run16 else ix
        M = sp.csc_matrix((dt.astype(np.int64), bins, ip), shape=(nbins, npix))
        want = M @ frame.ravel().astype(np.int64)
        nm = _matrix._NormalMatrix((dt / 2.0 ** W).astype(np.float32), bins, ip, nbins, npix)
        fixed = _matrix.FixedPointMatrix(nm, dt, W, np.uint16, None)
        c = b.chunk2sparseCSC(mask, fixed, np.uint16, pipeline={"dot": name})
        npx, (values, indices), powder = c(chunk, 70000)      # cut above all pixels: dense dot only
        got = np.asarray(powder).astype(np.int64)
        assert c.dot == name and c.powder_scale == 1 << W, (c.dot, c.powder_scale)
        assert np.array_equal(got, want), "%s: powder differs at %d bins" % (name, (got != want).sum())
        print("%-14s W=%d nnz %d  bslz4 int64 powder == numpy M @ frame, %d bins; total %.6g (sum frame 2^W %.6g)"
              % (name, W, len(dt), nbins, float(got.sum()), float(frame.sum()) * 2.0 ** W))


def timings():
    import blosc2
    L = lib()
    for name, geo in (("Pilatus100k", pilatus), ("Eiger2_CdTe_4M", eiger4m)):
        corners, x0, dx, shape = geo()
        npix = len(corners)
        print("%s: %d pixels" % (name, npix))
        for nt in (1, os.cpu_count()):
            res = {}
            for run16, W in ((False, 24), (True, 15)):
                tm = {}
                best = None
                for _ in range(3):
                    tm = {}
                    plan, sizes, arrs = build(L, corners, x0, dx, 200, W=W, nthreads=nt, run16=run16, timing=tm)
                    if best is None or sum(tm.values()) < sum(best.values()):
                        best = tm
                res[run16] = best
            print("  threads %2d: plan %.3f s  sizes %.3f  csc-int fill %.3f  csc-run16 fill %.3f  (best of 3, warm)"
                  % (nt, res[False]["plan"], res[False]["sizes"], res[False]["fill"], res[True]["fill"]))
        print("  bytes: nnz %d runs %d  csc-int %d  csc-run-int16 %d  csc-nosplit-int %d"
              % tuple(sizes[[0, 1, 2, 3, 4]]))
        if name != "Eiger2_CdTe_4M":
            continue
        plan, sizes, (ip, ix, dt) = build(L, corners, x0, dx, 200, W=24)
        plan, sizes, (rp, rs, rd) = build(L, corners, x0, dx, 200, W=15, run16=True)

        def comp(a, codec, filt):
            return len(blosc2.compress2(np.ascontiguousarray(a).tobytes(), typesize=a.dtype.itemsize, clevel=5,
                                        codec=codec, filters=[filt], nthreads=8))
        for label, parts in (("csc-int", (ip, ix, dt)), ("csc-run-int16", (rp, rs, rd))):
            raw = sum(a.nbytes for a in parts)
            best = {}
            for codec, cn in ((blosc2.Codec.LZ4, "lz4"), (blosc2.Codec.ZSTD, "zstd")):
                for filt, fn in ((blosc2.Filter.SHUFFLE, "shuf"), (blosc2.Filter.BITSHUFFLE, "bitshuf")):
                    best["%s+%s" % (cn, fn)] = sum(comp(a, codec, filt) for a in parts)
            print("  blosc2 %-14s raw %d B; " % (label, raw) + "  ".join("%s %d (x%.2f)" % (k, v, raw / v) for k, v in best.items()))


if __name__ == "__main__":
    if "--time" in sys.argv:
        timings()
    else:
        roundtrip()
