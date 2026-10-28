"""Table and bench/spmv_vs_otf.png from bench/results.jsonl (latest line per key)."""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}
for l in open(os.path.join(HERE, "results.jsonl")):
    r = json.loads(l)
    v = r.get("variant")
    if v in ("spmv-csr", "spmv-csc", "avx512-otf-cmp"):
        R[(v, r["timing"], r["N"], r["W"], r["kind"], r["direction"], r["threads"])] = r
    elif v == "cuda" and r.get("timing") == "kernel":
        R[("cuda", r["N"], r["kind"], r["direction"])] = r
NT = 48
sizes = sorted({k[2] for k in R if k[0] == "spmv-csr" and k[1] == "apply"})
kinds = ["strip", "joseph", "nearest"]
ev = lambda v, t, N, W, k, d, th: R.get((v, t, N, W, k, d, th), {}).get("seconds", np.nan)
rows = []
for W in (15, 24):
    for N in sizes:
        for k in kinds:
            st = {d: [ev("spmv-csr" if d == "forward" else "spmv-csc", "apply", N, W, k, d, th) for th in (1, NT)] for d in ("forward", "back")}
            ot = {d: [ev("avx512-otf-cmp", "apply", N, W, k, d, th) for th in (1, NT)] for d in ("forward", "back")}
            cu = {d: R.get(("cuda", N, k, d), {}).get("seconds", np.nan) for d in ("forward", "back")}
            b = R.get(("spmv-csr", "build", N, W, k, "forward", NT), {})
            tb = b.get("seconds", np.nan) + ev("spmv-csc", "build", N, W, k, "back", NT)
            bd = {"forward": b.get("seconds", np.nan), "back": ev("spmv-csc", "build", N, W, k, "back", NT)}
            # n* = build (this direction's matrix) / (on the fly - stored), only where stored is faster
            nstar = {(d, th): (bd[d] / (ot[d][i] - st[d][i]) if ot[d][i] > st[d][i] else np.inf)
                     for d in st for i, th in enumerate((1, NT))}
            rows.append(dict(W=W, N=N, kind=k, st=st, ot=ot, cu=cu, bytes=b.get("bytes", np.nan), nnz=b.get("nnz", np.nan),
                             build=bd, nstar={"%s_%dt" % key: v for key, v in nstar.items()},
                             path=R.get(("avx512-otf-cmp", "apply", N, W, k, "forward", NT), {}).get("path", "")))
json.dump(rows, open(os.path.join(HERE, "..", "build", "spmv_table.json"), "w"), default=float)
for r in rows:
    print("W=%d N=%4d %-7s fwd st %.4g/%.4g otf %.4g/%.4g cuda %.4g | back st %.4g/%.4g otf %.4g/%.4g cuda %.4g | %.2f GB build %.1f/%.1fs n* f1 %.3g f48 %.3g b1 %.3g b48 %.3g" % (
        r["W"], r["N"], r["kind"], *r["st"]["forward"], *r["ot"]["forward"], r["cu"]["forward"],
        *r["st"]["back"], *r["ot"]["back"], r["cu"]["back"], r["bytes"] / 1e9, r["build"]["forward"], r["build"]["back"],
        r["nstar"]["forward_1t"], r["nstar"]["forward_48t"], r["nstar"]["back_1t"], r["nstar"]["back_48t"]))

col = {"stored 1t": "#d95f02", "stored 48t": "#a63603", "on the fly 1t": "#74a9cf", "on the fly 48t": "#045a8d", "CUDA kernel": "#2ca25f"}
mk = {"strip": "o", "joseph": "s", "nearest": "^"}
fig, ax = plt.subplots(1, 3, figsize=(19, 6.2))
W0 = 15
for k in kinds:
    for lab, f in (("stored 1t", lambda r: np.mean([r["st"][d][0] for d in r["st"]])),
                   ("stored 48t", lambda r: np.mean([r["st"][d][1] for d in r["st"]])),
                   ("on the fly 1t", lambda r: np.mean([r["ot"][d][0] for d in r["ot"]])),
                   ("on the fly 48t", lambda r: np.mean([r["ot"][d][1] for d in r["ot"]])),
                   ("CUDA kernel", lambda r: np.mean([r["cu"][d] for d in r["cu"]]))):
        rr = [r for r in rows if r["W"] == W0 and r["kind"] == k]
        if lab == "CUDA kernel" and k == "nearest":
            continue
        ax[0].plot([r["N"] for r in rr], [f(r) for r in rr], marker=mk[k], color=col[lab], ls="-" if k == "strip" else "--" if k == "joseph" else ":",
                   label=lab if k == "strip" else None)
ax[0].set(xscale="log", yscale="log", xlabel="N (N x N voxels, N angles)", ylabel="seconds per apply (mean of forward, back)",
          title="Apply time, W = 15 (u16 weights)")
ax[0].set_xticks(sizes); ax[0].set_xticklabels(sizes)
leg1 = ax[0].legend(loc="upper left", fontsize=8)
from matplotlib.lines import Line2D
ax[0].add_artist(leg1)
ax[0].legend(handles=[Line2D([], [], color="k", marker=mk[k], ls="-" if k == "strip" else "--" if k == "joseph" else ":", label=k) for k in kinds],
             loc="lower right", fontsize=8)
for W, c in ((15, "#1b9e77"), (24, "#7570b3")):
    for k in kinds:
        rr = [r for r in rows if r["W"] == W and r["kind"] == k]
        ax[1].plot([r["N"] for r in rr], [r["bytes"] / 1e9 for r in rr], marker=mk[k], color=c, ls="-" if k == "strip" else "--" if k == "joseph" else ":",
                   label=("W=%d, %s" % (W, "u16" if W == 15 else "u32")) if k == "strip" else None)
ax[1].axhline(48, color="#cb181d", lw=.8); ax[1].text(sizes[0], 52, "L40S 48 GB", color="#cb181d", fontsize=8)
ax[1].set(xscale="log", yscale="log", xlabel="N", ylabel="GB, one matrix (CSR or CSC)", title="Stored matrix size")
ax[1].set_xticks(sizes); ax[1].set_xticklabels(sizes); ax[1].legend(fontsize=8)
for W, c in ((15, "#1b9e77"), (24, "#7570b3")):
    for k in kinds:
        for key, ls in (("forward_1t", "-"), ("back_1t", "--")):
            rr = [r for r in rows if r["W"] == W and r["kind"] == k and np.isfinite(r["nstar"][key])]
            if rr:
                ax[2].plot([r["N"] for r in rr], [r["nstar"][key] for r in rr], marker=mk[k], color=c, ls=ls,
                           label="W=%d %s %s" % (W, k, key.split("_")[0]))
ax[2].set(xscale="log", yscale="log", xlabel="N", ylabel="n* = build / (on the fly - stored), applies",
          title="Break-even, 1 thread (only where stored is faster;\nat 48 threads stored is faster only for strip forward at N<=512)")
ax[2].set_xticks(sizes); ax[2].set_xticklabels(sizes); ax[2].legend(fontsize=7)
fig.suptitle("Stored CSR/CSC SpMV vs on-the-fly avx512 tomography. AMD EPYC 9454 (48 cores), L40S; grid N angles, ndet N, width 1, G = 24; "
             "int32 inputs in [-1000,1000); best of 3 (2 for 1t at N=2048), warm; build = nnz + export (48 t)", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "spmv_vs_otf.png"), dpi=130)
