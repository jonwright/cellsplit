"""Stored sparse matrix on the GPU (cupyx cuSPARSE CSR, float32 data, int32 column indices, int64
indptr: nnz can exceed 2**31) against the on-the-fly CUDA kernel. Grid N x N, N angles over [0, pi),
ndet = N, width 1, G = 24, W = 24 (uint32 weights, exact in float32). Matrix built on the CPU
library; A and A.T (as CSR, built from the CSC of A) both live in VRAM. Best of --reps after warm-up,
timed with cupy events. The CUDA on-the-fly times are read from bench/results.jsonl (latest
variant "cuda", timing "kernel" line for the same N, kind and direction).

  python3 bench/bench_gpu_spmv.py                       # N = 512 1024, kinds strip joseph nearest
  python3 bench/bench_gpu_spmv.py --sizes 512 --kinds strip

Appends JSON lines (variant "cusparse", timing "kernel") to bench/results.jsonl.
"""
import argparse, gc, json, math, os, sys, time
import numpy as np
import cupy as cp
import cupyx.scipy.sparse as cs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
os.environ.setdefault("CELLSPLIT_BACKEND", "c:" + os.path.join(HERE, "..", "build", "libcellsplit_scalar_inc.so"))
from backend import get_backend, KIND_NAMES  # noqa: E402
import bench_tomo2d as bt  # noqa: E402


def best_seconds(fn, reps, warm=3):
    for _ in range(warm):
        fn()
    cp.cuda.Device().synchronize()
    s, e = cp.cuda.Event(), cp.cuda.Event()
    best = float("inf")
    for _ in range(reps):
        s.record(); fn(); e.record(); e.synchronize()
        best = min(best, cp.cuda.get_elapsed_time(s, e) * 1e-3)
    return best


CHUNK_NNZ = 2 ** 30  # cupy's cuSPARSE wrapper needs one index dtype: int32 indptr, so keep each chunk below 2**31


def to_device(indptr, indices, data, nrow, ncol):
    """CSR parts on the device: float32 data, int32 indices and indptr. A matrix with nnz above
    CHUNK_NNZ is cut into row blocks (each applied in turn, outputs concatenated); the blocks
    share the device with no copies and their rows are exact, so the result is the same."""
    bounds = [0]
    nch = int(indptr[-1] // CHUNK_NNZ) + 1
    if nch > 1:
        bounds += list(np.searchsorted(indptr, np.arange(1, nch) * CHUNK_NNZ, side="left"))
    bounds = sorted(set(int(b) for b in bounds) | {nrow})
    parts = []
    for r0, r1 in zip(bounds[:-1], bounds[1:]):
        o0, o1 = int(indptr[r0]), int(indptr[r1])
        P = cs.csr_matrix((cp.asarray(data[o0:o1].astype(np.float32)),
                           cp.asarray(indices[o0:o1].astype(np.int32)),
                           cp.asarray((indptr[r0:r1 + 1] - o0).astype(np.int32))),
                          shape=(r1 - r0, ncol))
        parts.append(P)
    return parts


def apply(parts, v):
    if len(parts) == 1:
        return parts[0] @ v
    return cp.concatenate([P @ v for P in parts])


def nbytes(parts):
    return sum(P.data.nbytes + P.indices.nbytes + P.indptr.nbytes for P in parts)


def cuda_kernel_seconds(N, kind, direction):
    """Latest variant 'cuda' kernel-timing line for this N, kind and direction, or None."""
    path = os.path.join(HERE, "results.jsonl")
    hit = None
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if (r.get("variant") == "cuda" and r.get("timing") == "kernel" and r.get("N") == N
                    and r.get("kind") == kind and r.get("direction") == direction):
                hit = r
    return hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024])
    ap.add_argument("--kinds", nargs="+", default=["strip", "joseph", "nearest"])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(HERE, "results.jsonl"))
    a = ap.parse_args()
    be = get_backend()
    gh = bt.git_hash()
    gpu = cp.cuda.runtime.getDeviceProperties(0)["name"].decode()
    rs = np.random.RandomState(0)
    fo = open(a.out, "a")
    for N in a.sizes:
        for kn in a.kinds:
            kind = KIND_NAMES.index(kn)
            p, desc = bt.make_plan(be, "grid", N, kind)
            x = rs.randint(-1000, 1001, p.nvox).astype(np.int32)
            y = rs.randint(-1000, 1001, p.nrow).astype(np.int32)
            ip, ix, dt = be.csr(p, nthreads=1)
            A = to_device(ip, ix, dt, p.nrow, p.nvox)
            del ip, ix, dt
            ip, ix, dt = be.csc(p, nthreads=1)          # CSC of A = CSR of A.T
            At = to_device(ip, ix, dt, p.nvox, p.nrow)
            del ip, ix, dt
            nnz = sum(int(P.data.size) for P in A)
            mat_bytes = {"forward": nbytes(A), "back": nbytes(At)}
            vram = mat_bytes["forward"] + mat_bytes["back"]
            xd, yd = cp.asarray(x.astype(np.float32)), cp.asarray(y.astype(np.float32))

            # correctness against the CPU library (single thread), int64 reference
            ref_f = be.forward(p, x, nthreads=1).astype(np.float64)
            ref_b = be.back(p, y, nthreads=1).astype(np.float64)
            err_f = float(np.abs(cp.asnumpy(apply(A, xd)).astype(np.float64) - ref_f).max() / np.abs(ref_f).max())
            err_b = float(np.abs(cp.asnumpy(apply(At, yd)).astype(np.float64) - ref_b).max() / np.abs(ref_b).max())
            del ref_f, ref_b

            for d, fn, rel in (("forward", lambda: apply(A, xd), err_f), ("back", lambda: apply(At, yd), err_b)):
                s = best_seconds(fn, a.reps)
                ref = cuda_kernel_seconds(N, kn, d)
                rec = dict(variant="cusparse", git=gh, backend="cupy-cusparse csr", gpu=gpu,
                           flags="cupy %s, float32 data, int32 indices, int64 indptr" % cp.__version__,
                           gates="none", ncpu=os.cpu_count(), date=time.strftime("%Y-%m-%d %H:%M:%S"),
                           threads=1, parts=len(A), problem="grid", problem_desc=desc, timing="kernel",
                           N=N, kind=kn, direction=d, nnz=nnz, seconds=s, reps=a.reps,
                           matrix_bytes=mat_bytes[d], vram_bytes_both=vram,
                           gbps=mat_bytes[d] / s / 1e9, rel_err_vs_cpu=rel,
                           cuda_seconds=None if ref is None else ref["seconds"],
                           cuda_git=None if ref is None else ref["git"],
                           ratio_cusparse_over_cuda=None if ref is None else s / ref["seconds"])
                fo.write(json.dumps(rec) + "\n"); fo.flush()
                print("N=%4d %-7s %-7s nnz %.4g  cuSPARSE %.4f ms (%.0f GB/s)  CUDA %s ms  rel_err %.2g" % (
                    N, kn, d, nnz, s * 1e3, rec["gbps"],
                    "%.4f" % (ref["seconds"] * 1e3) if ref else "n/a", rel)); sys.stdout.flush()
            del A, At, xd, yd
            cp.get_default_memory_pool().free_all_blocks()
            gc.collect()
    fo.close()


if __name__ == "__main__":
    main()
