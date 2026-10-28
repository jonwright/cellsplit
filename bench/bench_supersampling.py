"""Detector / voxel super-sampling: ASTRA CUDA (FP_CUDA, BP_CUDA with S sub-points) against
our CUDA strip (kind 0) and fast strip (kind 4), both compared with the CPU exact strip
(kind 0, W = 24). Same integer image and sinogram for every method.
  CELLSPLIT_BACKEND=c:build/libcellsplit_cuda.so python3 bench/bench_supersampling.py [--N 1024] [--phantom smooth|sharp]
--phantom sharp: grain-map-like integer image (non-overlapping discs/squares, one-voxel lines).
ASTRA BP ignores VoxelSuperSampling for 2D parallel, so with sharp only S = 1 is run for BP.
Edge error (sharp only): forward rel_l2 over bins whose footprint meets voxels within 2 voxels of a grain edge.
Units: our weights are 2^W x (fraction of voxel under the bin); ASTRA strip weights are
area / w, so physical value = int / 2^W / w. A CPU scale check (ASTRA CPU 'strip' at N = 128)
runs first for every w.
Errors: rel_l2 = ||a - b|| / ||b||; rel_max = max|a - b| / max|b| (reference max, not pointwise).
Timing: ours = cs_cuda_last_kernel_ms; ASTRA = algorithm.run wall time. Both best of 3 after warm-up.
"""
import argparse, ctypes, json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "tests"))
from backend import get_backend, CBackend, KIND_NAMES  # noqa: E402
import bench_tomo2d as bt  # noqa: E402

CPU_LIB = os.path.join(ROOT, "build", "libcellsplit_avx512.so")
WIDTHS = (0.5, 1, 2, 4, 8)
SS = (1, 2, 4, 8)
W_GPU, G, W_REF = 14, 24, 24


def angles(N):
    return np.linspace(0, np.pi, N, endpoint=False)


def ndet_for(N, w):
    return int(math.ceil(1.5 * N / w))


def phantom(N):
    rs = np.random.RandomState(1)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    img = np.zeros((N, N))
    for _ in range(6):
        cx, cy = rs.uniform(0.3 * N, 0.7 * N, 2)
        s = rs.uniform(0.04 * N, 0.12 * N)
        img += rs.uniform(0.3, 1.0) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
    return img


def sharp_phantom(N, ngrains=40, seed=2):
    """Integer image: non-overlapping discs and squares (radius 3..60, value 100..1000) on zero
    background, plus four one-voxel-wide lines."""
    rs = np.random.RandomState(seed)
    img = np.zeros((N, N), np.int32)
    occ = np.zeros((N, N), bool)
    placed = tries = 0
    while placed < ngrains:
        tries += 1
        assert tries < 100000, "could not place grains"
        r = rs.randint(3, 61)
        cx, cy = rs.randint(0, N, 2)
        y0, y1 = max(cy - r, 0), min(cy + r + 1, N)
        x0, x1 = max(cx - r, 0), min(cx + r + 1, N)
        if rs.rand() < 0.5:
            m = np.ones((y1 - y0, x1 - x0), bool)
        else:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        if occ[y0:y1, x0:x1][m].any():
            continue
        img[y0:y1, x0:x1][m] = rs.randint(100, 1001)
        occ[max(y0 - 1, 0):y1 + 1, max(x0 - 1, 0):x1 + 1] = True
        placed += 1
    for _ in range(4):
        (ya, xa), (yb, xb) = rs.randint(0, N, (2, 2))
        ys = np.round(np.linspace(ya, yb, 2 * N)).astype(int)
        xs = np.round(np.linspace(xa, xb, 2 * N)).astype(int)
        img[ys, xs] = rs.randint(100, 1001)
    return img


def edge_band(img, r=2):
    """Voxels within r (Chebyshev) of a voxel whose 4-neighbour differs (outside the image = 0)."""
    p = np.pad(img, 1)
    c = p[1:-1, 1:-1]
    e = (c != p[:-2, 1:-1]) | (c != p[2:, 1:-1]) | (c != p[1:-1, :-2]) | (c != p[1:-1, 2:])
    for _ in range(r):
        q = np.pad(e, 1)
        m = np.zeros_like(e)
        for dy in range(3):
            for dx in range(3):
                m |= q[dy:dy + e.shape[0], dx:dx + e.shape[1]]
        e = m
    return e


def err_bins(a, b, sel):
    """Relative L2 error restricted to the flattened bins where sel is True."""
    return err(np.asarray(a).reshape(-1)[sel], np.asarray(b).reshape(-1)[sel])[0]


def to_int(a):
    """Non-negative int32 in [0, 1000]."""
    return np.round(1000.0 * a / a.max()).astype(np.int32)


def err(a, b):
    d = np.asarray(a, np.float64) - np.asarray(b, np.float64)
    return float(np.linalg.norm(d) / np.linalg.norm(b)), float(np.abs(d).max() / np.abs(b).max())


def astra_op(fwd, N, w, ndet, kind, S, data, reps=3):
    """ASTRA FP (fwd) or BP with projector kind 'cuda' or 'strip' (CPU). Returns (result, best s).
    Data objects are created outside the timed run; one warm-up, then reps timed runs."""
    import astra
    vg = astra.create_vol_geom(N, N)
    pg = astra.create_proj_geom('parallel', float(w), ndet, angles(N))
    pid = astra.create_projector(kind, pg, vg)
    gpu = kind == 'cuda'
    name = ('FP_CUDA' if gpu else 'FP') if fwd else ('BP_CUDA' if gpu else 'BP')
    ts, res = [], None
    for rep in range(reps + 1):
        if fwd:
            vid = astra.data2d.create('-vol', vg, data)
            sid = astra.data2d.create('-sino', pg, 0)
        else:
            vid = astra.data2d.create('-vol', vg, 0)
            sid = astra.data2d.create('-sino', pg, data)
        cfg = astra.astra_dict(name)
        cfg['ProjectorId'] = pid
        if fwd:
            cfg['VolumeDataId'], cfg['ProjectionDataId'] = vid, sid
        else:
            cfg['ReconstructionDataId'], cfg['ProjectionDataId'] = vid, sid
        if gpu:
            cfg['option'] = {'DetectorSuperSampling': S} if fwd else {'VoxelSuperSampling': S}
        aid = astra.algorithm.create(cfg)
        t0 = time.perf_counter()
        astra.algorithm.run(aid)
        dt = time.perf_counter() - t0
        if rep:
            ts.append(dt)
        res = astra.data2d.get(sid if fwd else vid).astype(np.float64)
        astra.algorithm.delete(aid)
        astra.data2d.delete([vid, sid])
    astra.projector.delete(pid)
    return res, min(ts)


def scale_check(cpu, N=128):
    """ASTRA CPU strip against our CPU exact strip / w, per width: the physical units."""
    xi = to_int(phantom(N))
    print("scale check (ASTRA CPU 'strip' vs CPU exact W=24, N=%d):" % N)
    for w in WIDTHS:
        ndet = ndet_for(N, w)
        plan = cpu.plan_grid(N, N, None, angles(N), ndet, float(w), 0, G, W_REF)
        y = cpu.forward(plan, xi).astype(np.float64) / 2.0 ** W_REF / w
        a, _ = astra_op(True, N, w, ndet, 'strip', 1, xi.astype(np.float32), reps=1)
        s = to_int(y)
        xb = cpu.back(plan, s).astype(np.float64) / 2.0 ** W_REF / w
        b, _ = astra_op(False, N, w, ndet, 'strip', 1, s.astype(np.float32).reshape(N, ndet), reps=1)
        print("  w=%-4g fwd rel_l2 %.2e rel_max %.2e   back rel_l2 %.2e rel_max %.2e"
              % ((w,) + err(a.reshape(-1), y) + err(b, xb.reshape(N, N))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--phantom", choices=("smooth", "sharp"), default="smooth")
    ap.add_argument("--out", default=os.path.join(HERE, "results.jsonl"))
    a = ap.parse_args()
    gpu = get_backend()
    assert "cuda" in gpu.name, "set CELLSPLIT_BACKEND=c:build/libcellsplit_cuda.so on the command line"
    cpu = CBackend(CPU_LIB)
    print("backends: gpu %s | ref %s" % (gpu.name, cpu.name))
    kms = ctypes.c_double.in_dll(gpu.lib, "cs_cuda_last_kernel_ms")
    scale_check(cpu)

    N = a.N
    gh = bt.git_hash()
    base = dict(git=gh, backend=gpu.name, date=time.strftime("%Y-%m-%d %H:%M:%S"), ncpu=os.cpu_count(),
                N=N, ref="cpu exact strip W=24 (libcellsplit_avx512)", gates="not-run",
                phantom=a.phantom)
    lines, table = [], {}
    sharp = a.phantom == "sharp"
    back_S = (1,) if sharp else SS
    xi = sharp_phantom(N) if sharp else to_int(phantom(N))
    xf = xi.astype(np.float32)
    th = angles(N)

    def timed(fn):
        fn()                                  # warm-up
        ms, out = [], None
        for _ in range(a.reps):
            out = fn()
            ms.append(kms.value)
        return out, min(ms)

    for w in WIDTHS:
        ndet = ndet_for(N, w)
        desc = "N=%d angles=%d ndet=%d width=%g" % (N, N, ndet, w)
        pref = cpu.plan_grid(N, N, None, th, ndet, float(w), 0, G, W_REF)
        yref = cpu.forward(pref, xi).astype(np.float64) / 2.0 ** W_REF / w
        si = to_int(yref)
        xref = cpu.back(pref, si).astype(np.float64) / 2.0 ** W_REF / w
        near = None
        if sharp:
            band = edge_band(xi)
            near = np.asarray(cpu.forward(pref, band.astype(np.int32)), np.float64).reshape(-1) > 0
            print("  bins within 2 voxels of a grain edge: %d of %d" % (near.sum(), near.size))
        print("w=%g ndet=%d  reference done" % (w, ndet)); sys.stdout.flush()

        def rec(variant, S, direction, ms, l2, lmax, timing, flags, le=None):
            lines.append(dict(base, variant=variant, flags=flags, w=w, ndet=ndet, S=S, W=W_GPU if
                              variant.startswith("cuda") else None, G=G if variant.startswith("cuda") else None,
                              problem_desc=desc, timing=timing, direction=direction, ms=ms,
                              rel_l2=l2, rel_max=lmax, rel_l2_edge=le))
            d = table.setdefault((w, variant + ("" if S is None else " S=%d" % S)), {})
            d[direction] = (ms, l2)
            if le is not None:
                d[direction + "_edge"] = le

        for kind in (0, 4):
            plan = gpu.plan_grid(N, N, None, th, ndet, float(w), kind, G, W_GPU)
            y, msf = timed(lambda: gpu.forward(plan, xi))
            x, msb = timed(lambda: gpu.back(plan, si))
            lf, mf = err(y.astype(np.float64) / 2.0 ** W_GPU / w, yref)
            lb, mb = err(x.astype(np.float64) / 2.0 ** W_GPU / w, xref)
            v = "cuda-" + KIND_NAMES[kind]
            le = err_bins(y.astype(np.float64) / 2.0 ** W_GPU / w, yref, near) if sharp else None
            rec(v, None, "forward", msf, lf, mf, "kernel (cs_cuda_last_kernel_ms)", "nvcc -O3 -arch=sm_89", le)
            rec(v, None, "back", msb, lb, mb, "kernel (cs_cuda_last_kernel_ms)", "nvcc -O3 -arch=sm_89")
            print("  ours %-11s fwd %8.3f ms rel_l2 %.2e | back %8.3f ms rel_l2 %.2e"
                  % (v, msf, lf, msb, lb)); sys.stdout.flush()

        for S in SS:
            f, tf = astra_op(True, N, w, ndet, 'cuda', S, xf, a.reps)
            lf, mf = err(f.reshape(-1), yref)
            le = err_bins(f, yref, near) if sharp else None
            v = "astra-cuda-ss%d" % S
            flags = "astra %s FP_CUDA/BP_CUDA, DetectorSuperSampling/VoxelSuperSampling=%d" % ("2.2.0", S)
            rec(v, S, "forward", tf * 1e3, lf, mf, "algorithm.run (best of %d after warm-up)" % a.reps, flags, le)
            msg = "  ASTRA ss%d        fwd %8.3f ms rel_l2 %.2e" % (S, tf * 1e3, lf)
            if S in back_S:
                b, tb = astra_op(False, N, w, ndet, 'cuda', S, si.astype(np.float32).reshape(N, ndet), a.reps)
                lb, mb = err(b.reshape(-1), xref)
                rec(v, S, "back", tb * 1e3, lb, mb, "algorithm.run (best of %d after warm-up)" % a.reps, flags)
                msg += " | back %8.3f ms rel_l2 %.2e" % (tb * 1e3, lb)
            print(msg); sys.stdout.flush()

    with open(a.out, "a") as fo:
        for r in lines:
            fo.write(json.dumps(r) + "\n")

    print("\nphantom=%s\nw    method            fwd ms   back ms   fwd rel_l2   back rel_l2" % a.phantom)
    for w in WIDTHS:
        for (ww, m), d in sorted(table.items(), key=lambda kv: (kv[0][0], kv[0][1])):
            if ww != w:
                continue
            fwd, bck = d["forward"], d.get("back")
            print("%-4g %-16s %8.3f %9s   %.2e    %s"
                  % (w, m, fwd[0], "%.3f" % bck[0] if bck else "-", fwd[1], "%.2e" % bck[1] if bck else "-"))
    if sharp:
        print("\nw    method            fwd rel_l2 within 2 voxels of a grain edge")
        for w in WIDTHS:
            for (ww, m), d in sorted(table.items(), key=lambda kv: (kv[0][0], kv[0][1])):
                if ww == w and "forward_edge" in d:
                    print("%-4g %-16s %.2e" % (w, m, d["forward_edge"]))


if __name__ == "__main__":
    main()
