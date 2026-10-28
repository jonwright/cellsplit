"""Size and blosc2 compressibility of tomo matrices: CSR (data u32 + int32 indices)
and a run layout (per row: runs of consecutive voxel indices -> start, length; u16 weights, W = 15)."""
import os, sys, math, time
sys.path.insert(0, os.path.expanduser("~/git/cellsplit/tests"))
os.environ["CELLSPLIT_BACKEND"] = "c:" + os.path.expanduser("~/git/cellsplit/build/libcellsplit_scalar_inc.so")
import numpy as np, blosc2
from backend import get_backend
be = get_backend()

def comp(a, codec, filt):
    c = blosc2.compress2(np.ascontiguousarray(a).tobytes(), typesize=a.dtype.itemsize, clevel=5,
                         codec=codec, filters=[filt], nthreads=8)
    return len(c)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 512
for kind, name in ((0, "strip"), (3, "joseph"), (2, "nearest")):
    p = be.plan_grid(N, N, None, list(np.linspace(0, math.pi, N, endpoint=False)), N, 1.0, kind, 24, 15)
    indptr, indices, data = be.csr(p)
    nnz = len(indices)
    # runs within each row: break where index jumps by != 1
    brk = np.ones(nnz, bool)
    brk[1:] = np.diff(indices) != 1
    brk[indptr[:-1][indptr[:-1] < nnz]] = True
    starts = indices[brk].astype(np.int32)
    lens = np.diff(np.append(np.nonzero(brk)[0], nnz)).astype(np.uint16)
    w16 = data.astype(np.uint16)
    assert (w16 == data).all()
    parts_csr = {"data u32": data.astype(np.uint32), "indices i32": indices.astype(np.int32), "indptr i64": indptr.astype(np.int64)}
    parts_run = {"w u16": w16, "run start i32": starts, "run len u16": lens}
    for label, parts in (("CSR u32", parts_csr), ("runs u16", parts_run)):
        raw = sum(a.nbytes for a in parts.values())
        best = {}
        for codec, cn in ((blosc2.Codec.LZ4, "lz4"), (blosc2.Codec.ZSTD, "zstd")):
            for filt, fn in ((blosc2.Filter.SHUFFLE, "shuf"), (blosc2.Filter.BITSHUFFLE, "bitshuf")):
                best["%s+%s" % (cn, fn)] = sum(comp(a, codec, filt) for a in parts.values())
        k = min(best, key=best.get)
        print("N=%d %-7s %-8s nnz %.3e  raw %.2f B/nnz (%.2f GB)  best %s %.2f B/nnz (ratio %.1f)  lz4+shuf %.2f B/nnz"
              % (N, name, label, nnz, raw / nnz, raw / 1e9, k, best[k] / nnz, raw / best[k], best["lz4+shuf"] / nnz))
