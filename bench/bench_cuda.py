"""Time CUDA forward/back (kernel only and end-to-end) and ASTRA CUDA; append JSON lines.
  python3 bench/bench_cuda.py [--sizes 512 1024 2048]
Needs build/libcellsplit_cuda.so (make cuda). ASTRA's CUDA kernels interpolate (not strip)."""
import argparse, ctypes, json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))
os.environ.setdefault("CELLSPLIT_BACKEND", "c:" + os.path.join(HERE, "..", "build", "libcellsplit_cuda.so"))
from backend import get_backend, KIND_NAMES  # noqa: E402
import bench_tomo2d as bt  # noqa: E402


def astra_cuda(N, reps):
    import astra
    vg = astra.create_vol_geom(N, N)
    pg = astra.create_proj_geom('parallel', 1.0, N, np.linspace(0, np.pi, N, endpoint=False))
    pid = astra.create_projector('cuda', pg, vg)
    out = {}
    for name, d in (("FP_CUDA", "forward"), ("BP_CUDA", "back")):
        ts = []
        for _ in range(reps):
            vid = astra.data2d.create('-vol', vg, np.random.rand(N, N).astype(np.float32) if d == "forward" else 0)
            sid = astra.data2d.create('-sino', pg, 0 if d == "forward" else np.ones((N, N), np.float32))
            cfg = astra.astra_dict(name)
            cfg['ProjectorId'] = pid
            if d == "forward":
                cfg['VolumeDataId'], cfg['ProjectionDataId'] = vid, sid
            else:
                cfg['ReconstructionDataId'], cfg['ProjectionDataId'] = vid, sid
            aid = astra.algorithm.create(cfg)
            t0 = time.perf_counter(); astra.algorithm.run(aid); ts.append(time.perf_counter() - t0)
            astra.algorithm.delete(aid); astra.data2d.delete([vid, sid])
        out[d] = min(ts)
    astra.projector.delete(pid)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--W", type=int, default=24, help="weight bits (kind 4 needs <= 14)")
    ap.add_argument("--kinds", type=int, nargs="+", default=[0, 1, 3, 4])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--gates", default="pass")
    ap.add_argument("--out", default=os.path.join(HERE, "results.jsonl"))
    a = ap.parse_args()
    be = get_backend()
    kms = ctypes.c_double.in_dll(be.lib, "cs_cuda_last_kernel_ms")
    gh, rs, lines = bt.git_hash(), np.random.RandomState(0), []
    rec = lambda **k: dict(dict(variant="cuda", git=gh, flags="nvcc -O3 -arch=sm_89", backend=be.name,
                                gates=a.gates, ncpu=os.cpu_count(), date=time.strftime("%Y-%m-%d %H:%M:%S"),
                                threads=0, problem="grid", W=a.W), **k)
    for N in a.sizes:
        for kind, kn in enumerate(KIND_NAMES):
            if kind not in a.kinds or (kind == 4 and a.W > 14):
                continue
            p, desc = bt.make_plan(be, "grid", N, kind) if a.W == 24 else (
                be.plan_grid(N, N, None, np.linspace(0, math.pi, N, endpoint=False), N, 1.0, kind, 24, a.W),
                "N=%d angles=%d det=%d width=1 grid W=%d" % (N, N, N, a.W))
            x = rs.randint(-1000, 1000, N * N).astype(np.int32)
            y = rs.randint(-1000, 1000, p.nrow).astype(np.int32)
            for d, f in (("forward", lambda: be.forward(p, x, 0)), ("back", lambda: be.back(p, y, 0))):
                e2e, ker = [], []
                for _ in range(a.reps):
                    t0 = time.perf_counter(); f(); e2e.append(time.perf_counter() - t0); ker.append(kms.value * 1e-3)
                for tm, s in (("kernel", min(ker)), ("end-to-end", min(e2e))):
                    lines.append(rec(timing=tm, problem_desc=desc, N=N, kind=kn, direction=d, seconds=s,
                                     voxel_angles_per_s=N ** 3 / s))
                print("N=%4d %-5s %-7s kernel %.4f s  e2e %.4f s" % (N, kn, d, min(ker), min(e2e))); sys.stdout.flush()
        t = astra_cuda(N, a.reps)
        for d in ("forward", "back"):
            lines.append(rec(variant="astra-cuda", flags="astra 2.2 FP_CUDA/BP_CUDA (interpolating)", backend="astra",
                             timing="kernel+alloc-free run", problem_desc="N=%d angles=%d det=%d width=1 grid" % (N, N, N),
                             N=N, kind="astra-cuda", direction=d, seconds=t[d], voxel_angles_per_s=N ** 3 / t[d]))
            print("N=%4d ASTRA CUDA %-7s %.4f s" % (N, d, t[d]))
    with open(a.out, "a") as fo:
        for r in lines:
            fo.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
