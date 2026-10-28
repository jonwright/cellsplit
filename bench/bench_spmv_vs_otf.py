"""Stored sparse matrix (build/libcellsplit_spmv.so on cs_tomo2d_csr / csc) against the on-the-fly
avx512 library, grid N x N, N angles over [0, pi), ndet = N, width 1, G = 24, W = 15 (u16 weights)
and W = 24 (u32). Inputs int32 in [-1000, 1000) for both. Best of --reps, warm. Appends JSON lines
(variant spmv-csr / spmv-csc, timing apply | build) and on-the-fly lines (variant avx512-otf-cmp).

  python3 bench/bench_spmv_vs_otf.py --check            # bit-exact check at N = 256, 4 kinds, W = 15, 24
  OMP_PROC_BIND=spread python3 bench/bench_spmv_vs_otf.py --sizes 256 512 1024 2048
"""
import argparse, ctypes, json, math, os, socket, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
os.environ["CELLSPLIT_BACKEND"] = "c:" + os.path.join(HERE, "..", "build", "libcellsplit_avx512.so")
from backend import get_backend, KIND_NAMES  # noqa: E402
import bench_tomo2d as bt  # noqa: E402

P = ctypes.POINTER
LIB = ctypes.CDLL(os.path.join(HERE, "..", "build", "libcellsplit_spmv.so"))
for _n, _w in (("u32", ctypes.c_uint32), ("u16", ctypes.c_uint16)):
    f = getattr(LIB, "cs_spmv_" + _n)
    f.argtypes = [ctypes.c_int64, P(ctypes.c_int64), P(ctypes.c_int32), P(_w), P(ctypes.c_int32),
                  P(ctypes.c_int64), ctypes.c_int]
    f.restype = ctypes.c_int


def spmv(M, x, nt):
    indptr, indices, data = M
    out = np.zeros(len(indptr) - 1, np.int64)
    f = getattr(LIB, "cs_spmv_u16" if data.dtype == np.uint16 else "cs_spmv_u32")
    assert f(len(out), indptr.ctypes.data_as(P(ctypes.c_int64)),
             indices.ctypes.data_as(P(ctypes.c_int32)),
             data.ctypes.data_as(P(ctypes.c_uint16 if data.dtype == np.uint16 else ctypes.c_uint32)),
             x.ctypes.data_as(P(ctypes.c_int32)), out.ctypes.data_as(P(ctypes.c_int64)), nt) == 0
    return out


def plan(be, N, kind, W):
    theta = np.linspace(0, math.pi, N, endpoint=False)
    return be.plan_grid(N, N, None, theta, N, 1.0, kind, 24, W)


def build(be, p, which, nt, w16):
    t0 = time.perf_counter()
    M = be.csr(p, nt) if which == "csr" else be.csc(p, nt)
    if w16:
        M = (M[0], M[1], M[2].astype(np.uint16))  # u32 export + copy; peak 10 B/nnz
    return M, time.perf_counter() - t0


def check():
    be = get_backend()
    rs = np.random.RandomState(1)
    N = 256
    for W in (15, 24):
        for kind, kn in enumerate(KIND_NAMES):
            p = plan(be, N, kind, W)
            x = rs.randint(-1000, 1000, N * N).astype(np.int32)
            y = rs.randint(-1000, 1000, p.nrow).astype(np.int32)
            R, _ = build(be, p, "csr", 0, W == 15)
            C, _ = build(be, p, "csc", 0, W == 15)
            for nt in (1, 48):
                okf = np.array_equal(spmv(R, x, nt), be.forward(p, x, nt))
                okb = np.array_equal(spmv(C, y, nt), be.back(p, y, nt))
                print("check N=%d W=%d %-7s nt=%2d forward %s back %s" % (N, W, kn, nt, okf, okb))
                assert okf and okb


def best(f, reps):
    return bt.best(f, reps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024, 2048])
    ap.add_argument("--widths", type=int, nargs="+", default=[15, 24])
    ap.add_argument("--kinds", nargs="+", default=["strip", "joseph", "nearest"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--build-reps", type=int, default=3)
    ap.add_argument("--nt", type=int, default=48)
    ap.add_argument("--out", default=os.path.join(HERE, "results.jsonl"))
    a = ap.parse_args()
    if a.check:
        return check()
    be = get_backend()
    gh, rs = bt.git_hash(), np.random.RandomState(0)
    base = dict(git=gh, ncpu=os.cpu_count(), host=socket.gethostname(), threads_cfg="OMP_PROC_BIND=" + os.environ.get("OMP_PROC_BIND", ""))
    out = open(a.out, "a")

    def emit(**k):
        r = dict(base, date=time.strftime("%Y-%m-%d %H:%M:%S"), problem="grid", G=24, **k)
        out.write(json.dumps(r) + "\n"); out.flush()
        print(json.dumps({k_: v for k_, v in r.items() if k_ in ("variant", "N", "W", "kind", "direction", "timing", "threads", "seconds", "bytes", "nnz", "path")}))
        sys.stdout.flush()

    for N in a.sizes:
        for W in a.widths:
            for kn in a.kinds:
                kind = KIND_NAMES.index(kn)
                p = plan(be, N, kind, W)
                w16 = W == 15
                sz = be.sizes(p, a.nt)
                nnz, nbytes = sz[0], sz[3] if w16 else sz[2]
                x = rs.randint(-1000, 1000, N * N).astype(np.int32)
                y = rs.randint(-1000, 1000, p.nrow).astype(np.int32)
                tn = best(lambda: be.nnz(p, a.nt), a.build_reps)
                res = {}
                for which, d, inp in (("csr", "forward", x), ("csc", "back", y)):
                    tb = []
                    for _ in range(a.build_reps):
                        M, t = build(be, p, which, a.nt, w16)
                        tb.append(t)
                        if _ < a.build_reps - 1:
                            del M
                    emit(variant="spmv-" + which, timing="build", N=N, W=W, kind=kn, direction=d,
                         threads=a.nt, seconds=min(tb) + tn, nnz=nnz, bytes=nbytes,
                         note="cs_tomo2d_nnz + export" + (" + u16 copy" if w16 else ""))
                    for nt in (1, a.nt):
                        r1 = 2 if (N >= 2048 and nt == 1) else a.reps
                        s = best(lambda: spmv(M, inp, nt), r1)
                        emit(variant="spmv-" + which, timing="apply", N=N, W=W, kind=kn, direction=d,
                             threads=nt, seconds=s, nnz=nnz, bytes=nbytes, reps=r1)
                    res[d] = spmv(M, inp, a.nt)
                    del M
                assert np.array_equal(res["forward"], be.forward(p, x, a.nt))
                assert np.array_equal(res["back"], be.back(p, y, a.nt))
                for d, f in (("forward", lambda nt: be.forward(p, x, nt)), ("back", lambda nt: be.back(p, y, nt))):
                    for nt in (1, a.nt):
                        r1 = 2 if (N >= 2048 and nt == 1) else a.reps
                        s = best(lambda: f(nt), r1)
                        pth = "int32"
                        if w16 and N <= 512:  # probe: does CELLSPLIT_NO_I16 change the time?
                            os.environ["CELLSPLIT_NO_I16"] = "1"
                            s0 = best(lambda: f(nt), r1)
                            del os.environ["CELLSPLIT_NO_I16"]
                            pth = "int16 (%.2fx faster than NO_I16)" % (s0 / s) if s0 / s > 1.05 else "int32 (NO_I16 time/time = %.2f)" % (s0 / s)
                        elif W <= 14:
                            pth = "int16 possible"
                        emit(variant="avx512-otf-cmp", timing="apply", N=N, W=W, kind=kn, direction=d,
                             threads=nt, seconds=s, path=pth, reps=r1)
                del p, x, y


if __name__ == "__main__":
    main()
