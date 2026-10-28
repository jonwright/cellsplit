"""perf stat of one stored CSR (forward) or CSC (back) apply, and of one avx512 on-the-fly apply,
on the N x N grid with N angles over [0, pi), ndet = N, width 1, G = 24, W = 15 (u16 weights).

Each counted run applies --applies times. A SKIP run builds the same objects and does not apply.
Counts per apply = (apply run - SKIP run) / applies. Units: nonzeros for stored, voxel-angles
(N^3) for on-the-fly. Build of the stored matrix always uses 48 threads (cancelled by SKIP).

  python3 bench/perf_spmv.py stat [--N 1024] [--kinds joseph strip] [--nts 1 48] [--applies 2]
  python3 bench/perf_spmv.py run OP KIND NT [--N 1024] [--applies 2] [--skip]
      OP = csr | csc | otf-fwd | otf-back
"""
import argparse, json, os, subprocess, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_spmv_vs_otf as bs  # noqa: E402  (sets CELLSPLIT_BACKEND to avx512; loads spmv lib)

EVENTS = ("instructions,cycles,"
          "ls_any_fills_from_sys.all,ls_any_fills_from_sys.local_ccx,ls_any_fills_from_sys.dram_io_all")
EV_KEYS = ("instructions", "cycles", "fills_all", "fills_local_ccx", "fills_dram")


def run(op, kn, nt, N, applies, skip):
    be = bs.get_backend()
    kind = bs.KIND_NAMES.index(kn)
    p = bs.plan(be, N, kind, 15)
    rs = np.random.RandomState(0)
    x = rs.randint(-1000, 1000, N * N).astype(np.int32)
    y = rs.randint(-1000, 1000, p.nrow).astype(np.int32)
    M = None
    if op in ("csr", "csc"):
        M, _ = bs.build(be, p, op, 48, True)
    nnz = be.sizes(p, 48)[0]
    out = dict(op=op, kind=kn, nt=nt, N=N, applies=0 if skip else applies, nnz=int(nnz))
    if not skip:
        for _ in range(applies):
            t0 = time.perf_counter()
            if op == "csr":
                bs.spmv(M, x, nt)
            elif op == "csc":
                bs.spmv(M, y, nt)
            elif op == "otf-fwd":
                be.forward(p, x, nt)
            else:
                be.back(p, y, nt)
            out["seconds_last"] = time.perf_counter() - t0
    print(json.dumps(out))


def perf_counts(args, env):
    cmd = ["perf", "stat", "-x,", "-e", EVENTS, "--", sys.executable, os.path.abspath(__file__), "run"] + args
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode()[-2000:])
    info = json.loads(r.stdout.decode().strip().splitlines()[-1])
    counts = {}
    for line in r.stderr.decode().splitlines():
        f = line.split(",")
        if len(f) < 3 or f[0].strip() in ("", "<not counted>", "<not supported>"):
            continue
        counts[f[2].split(":")[0]] = float(f[0])
    vals = dict(zip(EV_KEYS, [counts.get(e, float("nan")) for e in
                              ("instructions", "cycles", "ls_any_fills_from_sys.all",
                               "ls_any_fills_from_sys.local_ccx", "ls_any_fills_from_sys.dram_io_all")]))
    return info, vals


def stat(a):
    rows = []
    for kn in a.kinds:
        for op in ("csr", "csc", "otf-fwd", "otf-back"):
            base_env = dict(os.environ, OMP_PROC_BIND="spread", OMP_NUM_THREADS="48")
            common = [op, kn]
            _, c0 = perf_counts(common + ["48", "--N", str(a.N), "--skip"], base_env)
            for nt in a.nts:
                env = dict(os.environ, OMP_PROC_BIND="spread", OMP_NUM_THREADS=str(nt))
                info, c1 = perf_counts(common + [str(nt), "--N", str(a.N), "--applies", str(a.applies)], env)
                per = {k: (c1[k] - c0[k]) / a.applies for k in EV_KEYS}
                unit = info["nnz"] if op in ("csr", "csc") else a.N ** 3
                rows.append(dict(op=op, kind=kn, nt=nt, unit=unit, unit_name="nnz" if op in ("csr", "csc") else "vox-angle",
                                 seconds=info["seconds_last"], **per))
                r = rows[-1]
                print(json.dumps(dict(r, **{k: r[k] / unit for k in EV_KEYS})), flush=True)
    print_table(rows)


def print_table(rows):
    print("\nop       kind    nt  unit      s/apply   instr/u  cyc/u   IPC    L2miss/u  L3hit/u  DRAM/u  DRAM B/u  DRAM GB/s")
    for r in rows:
        u = r["unit"]
        ipc = r["instructions"] / r["cycles"]
        dram_b = r["fills_dram"] * 64 / u
        gbs = r["fills_dram"] * 64 / r["seconds"] / 1e9
        print("%-8s %-7s %2d  %-9s %8.3f %9.2f %7.2f %6.2f %9.3f %8.3f %7.3f %9.2f %9.2f" % (
            r["op"], r["kind"], r["nt"], r["unit_name"], r["seconds"],
            r["instructions"] / u, r["cycles"] / u, ipc,
            r["fills_all"] / u, r["fills_local_ccx"] / u, r["fills_dram"] / u, dram_b, gbs))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("stat")
    s.add_argument("--N", type=int, default=1024)
    s.add_argument("--kinds", nargs="+", default=["joseph", "strip"])
    s.add_argument("--nts", type=int, nargs="+", default=[1, 48])
    s.add_argument("--applies", type=int, default=2)
    r = sub.add_parser("run")
    r.add_argument("op")
    r.add_argument("kind")
    r.add_argument("nt", type=int)
    r.add_argument("--N", type=int, default=1024)
    r.add_argument("--applies", type=int, default=2)
    r.add_argument("--skip", action="store_true")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.op, a.kind, a.nt, a.N, a.applies, a.skip)
    else:
        stat(a)


if __name__ == "__main__":
    main()
