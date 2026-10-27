"""Time forward and back of the C backend on the DEVELOP.md problem set and append JSON lines
to bench/results.jsonl.

  python3 bench/bench_tomo2d.py --variant scalar --flags "-O3 -march=native" [--sizes 256 512]
         [--astra] [--reps 5] [--gates pass]

Problem: n0 = n1 = N, angles = N over [0, pi), det = N bins of width 1 (grid); kinds strip, line,
nearest; nthreads = 1 and 0 (= all, the implementation's default). Plan build is not timed.
Backend: CELLSPLIT_BACKEND (default c:build/libcellsplit_scalar.so). Voxel-angles/s = N^3 / seconds.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
from backend import get_backend, KIND_NAMES, ROOT  # noqa: E402


def git_hash():
    def g(*a):
        return subprocess.check_output(("git", "-C", ROOT) + a, universal_newlines=True).strip()
    try:
        h = g("rev-parse", "--short", "HEAD")
        return h + ("-dirty" if g("status", "--porcelain", "--untracked-files=no") else "")
    except Exception:
        return "unknown"


def best(f, reps):
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        f()
        t.append(time.perf_counter() - t0)
    return min(t)


def astra_time(N, kind, reps):
    import astra
    vg = astra.create_vol_geom(N, N)
    pg = astra.create_proj_geom('parallel', 1.0, N, np.linspace(0, np.pi, N, endpoint=False))
    pid = astra.create_projector(kind, pg, vg)
    x = np.random.RandomState(0).rand(N, N).astype(np.float32)
    out = {}
    for name, d in (("FP", "forward"), ("BP", "back")):
        def once():
            vid = astra.data2d.create('-vol', vg, x if name == "FP" else 0)
            sid = astra.data2d.create('-sino', pg, 0 if name == "FP" else np.ones((N, N), np.float32))
            cfg = astra.astra_dict(name)
            cfg['ProjectorId'] = pid
            if name == "FP":
                cfg['VolumeDataId'], cfg['ProjectionDataId'] = vid, sid
            else:
                cfg['ReconstructionDataId'], cfg['ProjectionDataId'] = vid, sid
            aid = astra.algorithm.create(cfg)
            t0 = time.perf_counter()
            astra.algorithm.run(aid)
            dt = time.perf_counter() - t0
            astra.algorithm.delete(aid)
            astra.data2d.delete([vid, sid])
            return dt
        out[d] = min(once() for _ in range(reps))
    astra.projector.delete(pid)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--flags", default=os.environ.get("CELLSPLIT_FLAGS", "unknown"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[256, 512, 1024, 2048])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--astra", action="store_true", help="also time ASTRA CPU (strip, line)")
    ap.add_argument("--gates", default="unknown", help="pass|fail|unknown for this build")
    ap.add_argument("--out", default=os.path.join(HERE, "results.jsonl"))
    a = ap.parse_args()
    be = get_backend()
    if be.is_oracle:
        sys.exit("benchmark needs the C backend")
    gh, rs = git_hash(), np.random.RandomState(0)
    rec = lambda **k: dict(dict(variant=a.variant, git=gh, flags=a.flags, backend=be.name,
                                gates=a.gates, ncpu=os.cpu_count(), date=time.strftime("%Y-%m-%d %H:%M:%S")), **k)
    lines = []
    for N in a.sizes:
        theta = np.linspace(0, math.pi, N, endpoint=False)
        for kind, kn in enumerate(KIND_NAMES):
            p = be.plan_grid(N, N, None, theta, N, 1.0, kind, 24, 24)
            x = rs.randint(-1000, 1001, N * N).astype(np.int32)
            y = rs.randint(-1000, 1001, N * N).astype(np.int32)
            for nt in (1, 0):
                for d, f in (("forward", lambda: be.forward(p, x, nt)), ("back", lambda: be.back(p, y, nt))):
                    s = best(f, a.reps)
                    r = rec(threads=nt, problem="N=%d angles=%d det=%d width=1 grid" % (N, N, N),
                            N=N, kind=kn, direction=d, seconds=s, voxel_angles_per_s=N ** 3 / s)
                    lines.append(r)
                    print("N=%4d %-7s %-7s threads=%d %8.4f s  %.3e voxel-angle/s" % (N, kn, d, nt, s, N ** 3 / s))
                    sys.stdout.flush()
            del p
        if a.astra:
            for kn in ("strip", "line"):
                t = astra_time(N, kn, a.reps)
                for d in ("forward", "back"):
                    r = rec(variant="astra-cpu", flags="astra 2.2 CPU", backend="astra", threads=1,
                            problem="N=%d angles=%d det=%d width=1 grid" % (N, N, N), N=N, kind=kn,
                            direction=d, seconds=t[d], voxel_angles_per_s=N ** 3 / t[d])
                    lines.append(r)
                    mine = [l for l in lines if l["variant"] == a.variant and l["N"] == N and l["kind"] == kn
                            and l["direction"] == d and l["threads"] == 1]
                    print("N=%4d %-7s %-7s ASTRA %8.4f s%s" % (N, kn, d, t[d],
                          "  (ASTRA time / %s 1-thread time = %.2f)" % (a.variant, t[d] / mine[0]["seconds"]) if mine else ""))
    with open(a.out, "a") as f:
        for r in lines:
            f.write(json.dumps(r) + "\n")
    print("appended %d lines to %s" % (len(lines), a.out))


if __name__ == "__main__":
    main()
