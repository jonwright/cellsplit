"""Pencil-beam scans (frames plans): time of forward and back, CPU and CUDA.

  python3 bench/bench_frames.py [--n 256 1024] [--threads 1 8] [--kinds strip joseph] [--cuda] [--order scan|random]

Scan: n dty steps of one voxel, na = 2 n frames per step over 180 degrees would be the
full sinogram; here n x 32 frames, so that slow code finishes too. scan order: the angle
runs fastest, as measured. Best of 3 (or one run if above 2 s); W = 24 (strip_fast 14), values
below 300 (W14: the int16 path) and at the bound (W24)."""
from __future__ import print_function

import argparse
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import cellsplit  # noqa: E402


def best(f):
    ts = []
    while len(ts) < 3 and sum(ts) < 2:
        t = time.time()
        f()
        ts.append(time.time() - t)
    return 1e3 * min(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[256, 1024])
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--kinds", nargs="+", default=["strip", "strip_fast", "line", "joseph", "nearest"])
    ap.add_argument("--order", default="scan")
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--no-back", action="store_true")
    a = ap.parse_args()
    print("cpu %s, order %s" % (cellsplit.cpu_isa(), a.order))
    for n in a.n:
        na = 32
        th = np.tile(np.linspace(0, math.pi, na, endpoint=False) + 0.01, n)
        dty = np.repeat(np.arange(n) - (n - 1) / 2.0, na)
        rs = np.random.RandomState(0)
        if a.order == "random":
            i = rs.permutation(len(th))
            th, dty = th[i], dty[i]
        for kind in a.kinds:
            for W in ((14,) if kind == "strip_fast" else (14, 24)):
                p = cellsplit.frames_plan((n, n), th, dty, kind=kind, W=W)
                top = 300 if W == 14 else min(p.bounds)
                x = rs.randint(-top, top, (n, n)).astype(np.int32)
                y = rs.randint(-top, top, n * na).astype(np.int32)
                s = "n %4d frames %6d %-10s W %d" % (n, len(th), kind, W)
                for t in a.threads:
                    s += "  %2d thr fwd %8.2f" % (t, best(lambda: p.forward(x, nthreads=t)))
                    if not a.no_back:
                        s += " back %8.2f" % best(lambda: p.back(y, nthreads=t))
                if a.cuda:
                    s += "  cuda fwd %6.2f back %6.2f" % (best(lambda: p.forward(x, backend="cuda")),
                                                          best(lambda: p.back(y, backend="cuda")))
                print(s + " ms")
                sys.stdout.flush()


if __name__ == "__main__":
    main()
