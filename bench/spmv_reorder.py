"""Does a tiled voxel numbering speed up the stored CSR (forward) and CSC (back) apply?

Voxels are renumbered: old voxel v = r*N + c goes to the position of its tile (T x T tiles in
row-major tile order, row-major inside a tile). Data rows (CSR) and y (CSC row side) are unchanged.
CSR column indices are mapped and re-sorted within each row; x is permuted to match. CSC columns are
moved to the new voxel order. Both reordered applies must equal the original results exactly.
Grid N x N, N angles, ndet = N, width 1, G = 24, W = 15 (u16), as bench_spmv_vs_otf.py.

  python3 bench/spmv_reorder.py [--N 1024] [--tile 16] [--kinds joseph strip] [--nts 1 48] [--reps 2]
"""
import argparse, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_spmv_vs_otf as bs  # noqa: E402  (sets CELLSPLIT_BACKEND to avx512; loads spmv lib)

CHUNK_ROWS = 65536


def tiled_new_of_old(N, T):
    assert N % T == 0
    v = np.arange(N * N, dtype=np.int64)
    r, c = np.divmod(v, N)
    tile = (r // T) * (N // T) + (c // T)
    return (tile * T * T + (r % T) * T + (c % T)).astype(np.int64)


def reorder_csr(M, new_of_old, nrow):
    """Map column indices, re-sort each row by new column (sorting packed (row, col, w) keys)."""
    indptr, indices, data = M
    assert nrow <= 1 << 20 and len(new_of_old) <= 1 << 20
    new_idx = np.empty_like(indices)
    new_dat = np.empty_like(data)
    for r0 in range(0, nrow, CHUNK_ROWS):
        r1 = min(nrow, r0 + CHUNK_ROWS)
        s, e = indptr[r0], indptr[r1]
        cols = new_of_old[indices[s:e]]
        rows = np.repeat(np.arange(r0, r1, dtype=np.int64), np.diff(indptr[r0:r1 + 1]))
        key = (rows << 36) | (cols << 16) | data[s:e].astype(np.int64)
        key.sort()
        new_idx[s:e] = (key >> 16) & 0xFFFFF
        new_dat[s:e] = key & 0xFFFF
    return indptr, new_idx, new_dat


def reorder_csc(M, new_of_old):
    """Move column (voxel) blocks: new column new_of_old[j] holds old column j. Row ids unchanged."""
    indptr, indices, data = M
    nvox = len(indptr) - 1
    old_of_new = np.empty(nvox, np.int64)
    old_of_new[new_of_old] = np.arange(nvox)
    lens = np.diff(indptr)[old_of_new]
    new_ptr = np.zeros(nvox + 1, np.int64)
    np.cumsum(lens, out=new_ptr[1:])
    new_idx = np.empty_like(indices)
    new_dat = np.empty_like(data)
    for c0 in range(0, nvox, CHUNK_ROWS):
        c1 = min(nvox, c0 + CHUNK_ROWS)
        cols = old_of_new[c0:c1]
        ln = lens[c0:c1]
        tot = int(ln.sum())
        d0 = new_ptr[c0]
        src = np.repeat(indptr[cols] - new_ptr[c0:c1], ln) + np.arange(d0, d0 + tot, dtype=np.int64)
        new_idx[d0:d0 + tot] = indices[src]
        new_dat[d0:d0 + tot] = data[src]
    return new_ptr, new_idx, new_dat


def best(f, reps):
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = f()
        t.append(time.perf_counter() - t0)
    return min(t), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--tile", type=int, default=16)
    ap.add_argument("--kinds", nargs="+", default=["joseph", "strip"])
    ap.add_argument("--nts", type=int, nargs="+", default=[1, 48])
    ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    be = bs.get_backend()
    N = a.N
    new_of_old = tiled_new_of_old(N, a.tile)
    rs = np.random.RandomState(0)
    rows = []
    for kn in a.kinds:
        p = bs.plan(be, N, bs.KIND_NAMES.index(kn), 15)
        x = rs.randint(-1000, 1000, N * N).astype(np.int32)
        y = rs.randint(-1000, 1000, p.nrow).astype(np.int32)
        R, _ = bs.build(be, p, "csr", 48, True)
        C, _ = bs.build(be, p, "csc", 48, True)
        t0 = time.perf_counter()
        Rt = reorder_csr(R, new_of_old, p.nrow)
        xt = np.empty_like(x)
        xt[new_of_old] = x
        Ct = reorder_csc(C, new_of_old)
        print("%s: reordered in %.1f s" % (kn, time.perf_counter() - t0), flush=True)
        for nt in a.nts:
            y0 = bs.spmv(R, x, nt)
            yt = bs.spmv(Rt, xt, nt)
            assert np.array_equal(y0, yt), "forward mismatch"
            ts0, _ = best(lambda: bs.spmv(R, x, nt), a.reps)
            tst, _ = best(lambda: bs.spmv(Rt, xt, nt), a.reps)
            x0 = bs.spmv(C, y, nt)
            xb = bs.spmv(Ct, y, nt)
            assert np.array_equal(x0, xb[new_of_old]), "back mismatch"
            tb0, _ = best(lambda: bs.spmv(C, y, nt), a.reps)
            tbt, _ = best(lambda: bs.spmv(Ct, y, nt), a.reps)
            for op, t0_, t1_ in (("csr-forward", ts0, tst), ("csc-back", tb0, tbt)):
                rows.append((op, kn, nt, t0_, t1_))
                print("%-11s %-7s nt=%2d  orig %8.3f s  tiled %8.3f s  tiled/orig %.3f" % (
                    op, kn, nt, t0_, t1_, t1_ / t0_), flush=True)
        del R, C, Rt, Ct, p, x, y
    print("\nop           kind    nt  orig s    tiled s   tiled/orig")
    for op, kn, nt, t0_, t1_ in rows:
        print("%-12s %-7s %2d  %8.3f  %8.3f  %8.3f" % (op, kn, nt, t0_, t1_, t1_ / t0_))


if __name__ == "__main__":
    main()
