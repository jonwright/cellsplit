import time, os, sys, numpy as np, astra
def run(N, nang, kind, reps=2):
    vg = astra.create_vol_geom(N, N)
    pg = astra.create_proj_geom('parallel', 1.0, N, np.linspace(0, np.pi, nang, endpoint=False))
    pid = astra.create_projector(kind, pg, vg)
    x = np.random.RandomState(0).rand(N, N).astype(np.float32)
    out = {}
    for name in ("FP", "BP"):
        best = 1e9
        for _ in range(reps):
            vid = astra.data2d.create('-vol', vg, x if name == "FP" else 0)
            sid = astra.data2d.create('-sino', pg, 0 if name == "FP" else np.ones((nang, N), np.float32))
            cfg = astra.astra_dict(name)
            cfg['ProjectorId'] = pid
            if name == "FP":
                cfg['VolumeDataId'], cfg['ProjectionDataId'] = vid, sid
            else:
                cfg['ReconstructionDataId'], cfg['ProjectionDataId'] = vid, sid
            aid = astra.algorithm.create(cfg)
            t0 = time.perf_counter(); c0 = time.process_time()
            astra.algorithm.run(aid)
            t1 = time.perf_counter(); c1 = time.process_time()
            best = min(best, t1 - t0)
            astra.algorithm.delete(aid); astra.data2d.delete([vid, sid])
        out[name] = (best, (c1 - c0) / (t1 - t0))
    astra.projector.delete(pid)
    return out
for N in (256, 512, 1024):
    for kind in ("line", "strip"):
        r = run(N, N, kind)
        nnz_est = N * N * N * 2
        print("N=%4d angles=%4d %-5s FP %.3f s (cpu/wall %.1f)  BP %.3f s (cpu/wall %.1f)  ~%.1e voxel-angle/s FP"
              % (N, N, kind, r["FP"][0], r["FP"][1], r["BP"][0], r["BP"][1], N ** 3 / r["FP"][0]))
        sys.stdout.flush()
