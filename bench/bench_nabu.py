"""Time nabu's CUDA back-projector (CudaBackprojector, unfiltered); append JSON lines.
  python3 bench/bench_nabu.py [--sizes 512 1024 2048]
Uses the default python (nabu 2024.2.10, pycuda). nabu's Projector (forward) does not compile
here: proj.cu uses legacy texture references, removed in CUDA 12 (nvcc 12.6), so forward is
recorded as not run. The back-projector is run with use_textures=False (the texture path
also uses texture references). Our timings are in results.jsonl already (bench_cuda.py); this script times nabu only.
Timings: 'kernel-ish' = nabu gpu_projector kernel launch with sinogram and slice already on the
GPU, plus a context synchronise; 'end-to-end' = nabu backproj(host sino) incl. copies in and out.
Ours: as bench_cuda.py (cs_cuda_last_kernel_ms for kernel, host wall time for end-to-end)."""
import argparse, json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_tomo2d as bt  # noqa: E402


def nabu_back(N, reps):
    import pycuda.driver as cuda
    from nabu.reconstruction.fbp import Backprojector
    import nabu
    theta = np.linspace(0, math.pi, N, endpoint=False)
    bp = Backprojector((N, N), slice_shape=N, angles=theta, extra_options={"use_textures": False})
    sino = np.random.RandomState(0).rand(N, N).astype(np.float32)
    bp.backproj(sino)  # compile, upload sinogram, set slice argument
    cuda.Context.synchronize()
    ker, e2e = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        bp.gpu_projector(*bp.kern_proj_args, **bp.kern_proj_kwargs)
        cuda.Context.synchronize()
        ker.append(time.perf_counter() - t0)
    for _ in range(reps):
        t0 = time.perf_counter()
        bp.backproj(sino)
        e2e.append(time.perf_counter() - t0)
    return {"kernel-ish": min(ker), "end-to-end": min(e2e)}, nabu.__version__


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=os.path.join(HERE, "results.jsonl"))
    a = ap.parse_args()
    gh, lines = bt.git_hash(), []
    rec = lambda **k: dict(dict(variant="nabu", git=gh, flags="", backend="", gates="not-run",
                                ncpu=os.cpu_count(), date=time.strftime("%Y-%m-%d %H:%M:%S"),
                                threads=0, problem="grid"), **k)
    for N in a.sizes:
        desc = "N=%d angles=%d det=%d width=1 grid" % (N, N, N)
        t, ver = nabu_back(N, a.reps)
        flags = "nabu %s CudaBackprojector use_textures=False (unfiltered), pycuda, nvcc 12.6 sm_89" % ver
        for tm, s in t.items():
            lines.append(rec(flags=flags, backend="nabu.reconstruction.fbp.CudaBackprojector", timing=tm,
                             problem_desc=desc, N=N, kind="nabu-linear", direction="back", seconds=s,
                             voxel_angles_per_s=N ** 3 / s,
                             nabu_calls="gpu_projector(kern_proj_args)+sync" if tm == "kernel-ish" else "backproj(host sino)"))
        lines.append(rec(flags=flags, backend="nabu.reconstruction.fbp.CudaBackprojector", timing="kernel-ish",
                         problem_desc=desc, N=N, kind="nabu-linear", direction="forward", seconds=None,
                         voxel_angles_per_s=None, nabu_calls="not run",
                         note="nabu Projector fails to compile: proj.cu uses texture references (CUDA 12)"))
        print("N=%4d nabu back kernel-ish %.4f s  end-to-end %.4f s" % (N, t["kernel-ish"], t["end-to-end"]))
        sys.stdout.flush()
    with open(a.out, "a") as fo:
        for r in lines:
            fo.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
