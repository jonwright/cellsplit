"""Masked operators vs the plain operators: one grain (a disc) in a big volume.

  OMP_PROC_BIND=spread CELLSPLIT_BACKEND=c:build/libcellsplit_avx512.so python3 bench/bench_masked.py [--threads 1 48]
  CELLSPLIT_BACKEND=c:build/libcellsplit_cuda.so python3 bench/bench_masked.py     (kernel time, cs_cuda_last_kernel_ms)

Grid plan N = 2048, N angles, ndet = N, width 1, G = 24, W = 14; kinds strip, joseph, strip_fast.
Voxel mask: a disc of diameter 64 and 256 voxels, off centre. Data mask: "reach" = the rows with a non-zero
weight to the disc (computed with the plain forward of the disc's indicator) or "all" (NULL). Times: best of
--reps, seconds; "plain" = the full operator with the whole volume and all rows. Appends to bench/results.jsonl.
"""
import argparse
import ctypes
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
sys.path.insert(0, HERE)
from backend import get_backend, KIND_NAMES  # noqa: E402
import bench_tomo2d as bt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=2048)
    ap.add_argument("--W", type=int, default=14)
    ap.add_argument("--kinds", type=int, nargs="*", default=[0, 3, 4])
    ap.add_argument("--diam", type=int, nargs="*", default=[64, 256])
    ap.add_argument("--threads", type=int, nargs="*", default=None)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--gates", default="pass")
    ap.add_argument("--out", default=os.path.join(HERE, "results.jsonl"))
    a = ap.parse_args()
    be = get_backend()
    cuda = "cuda" in be.name
    kms = ctypes.c_double.in_dll(be.lib, "cs_cuda_last_kernel_ms") if cuda else None
    threads = [0] if cuda else (a.threads or [1, 48])
    N, gh, rs, lines = a.N, bt.git_hash(), np.random.RandomState(0), []
    variant = os.path.basename(be.name).replace("libcellsplit_", "").replace(".so", "")
    theta = np.linspace(0, math.pi, N, endpoint=False)
    r, c = np.mgrid[:N, :N]

    def timed(f, reps):
        t = []
        for _ in range(reps):
            t0 = time.perf_counter()
            f()
            t.append(kms.value * 1e-3 if cuda else time.perf_counter() - t0)
        return min(t)

    for kind in a.kinds:
        p = be.plan_grid(N, N, None, theta, N, 1.0, kind, 24, a.W)
        x = rs.randint(-1000, 1000, N * N).astype(np.int32)
        y = rs.randint(-1000, 1000, p.nrow).astype(np.int32)
        plain = {}
        for nt in threads:
            plain[nt] = {"forward": timed(lambda: be.forward(p, x, nt), 2), "back": timed(lambda: be.back(p, y, nt), 2)}
        for diam in a.diam:
            cy, cx = 0.37 * N, 0.61 * N    # off centre
            vm = (((r - cy) ** 2 + (c - cx) ** 2) <= (diam / 2.0) ** 2).ravel().astype(np.uint8)
            reach = (be.forward(p, vm.astype(np.int32), 0) > 0).astype(np.uint8)
            for dname, dm in (("reach", reach), ("all", None)):
                for nt in threads:
                    for d, f in (("forward", lambda: be.forward_masked(p, x, vm, dm, nt)),
                                 ("back", lambda: be.back_masked(p, y, vm, dm, nt))):
                        s = timed(f, a.reps)
                        sp = plain[nt][d]
                        print("%-9s %-10s disc %3d rows %-5s thr %2d %-7s masked %.5f s  plain %.4f s  x%.0f" % (
                            variant, KIND_NAMES[kind], diam, dname, nt, d, s, sp, sp / s))
                        sys.stdout.flush()
                        lines.append(dict(variant=variant, git=gh, flags="masked operators", backend=be.name,
                                          gates=a.gates, ncpu=os.cpu_count(), date=time.strftime("%Y-%m-%d %H:%M:%S"),
                                          threads=nt, problem="masked",
                                          problem_desc="N=%d angles=%d det=%d width=1 grid G=24 W=%d, disc d=%d off centre, data mask %s (%d of %d rows)" % (
                                              N, N, N, a.W, diam, dname, int(dm.sum()) if dm is not None else p.nrow, p.nrow),
                                          N=N, W=a.W, kind=KIND_NAMES[kind], direction=d, disc=diam, rows=dname,
                                          timing="kernel" if cuda else "wall", seconds=s, plain_seconds=sp,
                                          speedup=sp / s))
    with open(a.out, "a") as fo:
        for l in lines:
            fo.write(json.dumps(l) + "\n")


if __name__ == "__main__":
    main()
