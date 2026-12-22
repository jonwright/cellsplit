"""Cross check: the CUDA library and every CPU instruction set give the same numbers.

  python tests/gate_cross.py [--full] [--no-cuda] [--kind strip]

Uses the modules of the cellsplit package. For every problem: the plans made by
the CPU and the CUDA module are the same bytes; forward and back (plain, voxel
mask, data mask, both) are the same int64 from CUDA and from scalar, avx2 and
avx512 (those this CPU has); the same input is refused with the same code and
the output left alone. The problems are larger than those of the oracle gates
and all kinds must run on the GPU: a missing GPU, a declined plan (CS_ERR_UNSUPPORTED)
or an all-zero result is a failure here, not a skip. --no-cuda compares the CPU
instruction sets only, and says so. --kind: one kernel only, so that the five can
run side by side (make check-cross -j5)."""
from __future__ import print_function

import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from backend import CS_ERR_RANGE, CSError, KIND_NAMES, PyBackend  # noqa: E402
from common import Case, rand_in  # noqa: E402


class Isa(object):
    """The CPU module with CELLSPLIT_ISA set around every call."""

    def __init__(self, be, isa):
        self.be, self.name = be, isa

    def rc(self, op, *args):
        old = os.environ.get("CELLSPLIT_ISA")
        os.environ["CELLSPLIT_ISA"] = self.name
        try:
            return getattr(self.be, op)(*args)
        finally:
            if old is None:
                del os.environ["CELLSPLIT_ISA"]
            else:
                os.environ["CELLSPLIT_ISA"] = old


class Gpu(object):
    name = "cuda"

    def __init__(self, be):
        self.be = be

    def rc(self, op, *args):
        return getattr(self.be, op)(*args)


def problems(full, kinds):
    rs = np.random.RandomState(17)
    for kind in kinds:      # a long scan: more than one set of frames in back (CUDA 131072, cpu strip_fast 16384)
        nf = 140000
        yield Case(geom="frames", n0=37, n1=150, kind=kind, G=24, W=14, width=1.0, mask=None,
                   theta=rs.uniform(0, 2 * math.pi, nf), dty=rs.uniform(-80, 80, nf))
    sizes = [(96, 131, 90), (200, 157, 180)] + ([(640, 512, 700), (1024, 1024, 1024)] if full else [])
    for n0, n1, na in sizes:
        m = max(n0, n1)
        for kind in kinds:
            for G, W, width in ((24, 24, 1.0), (24, 14, 1.0), (20, 12, 0.5), (22, 14, 2.3), (22, 14, 6.0)):
                if kind == 4 and W > 14:
                    continue
                if n0 >= 1024 and width != 1.0:
                    continue
                base = dict(n0=n0, n1=n1, kind=kind, G=G, W=W, width=width)
                th = np.linspace(0, math.pi, na, endpoint=False) + 0.1 * (kind % 2)
                yield Case(geom="grid", theta=th, ndet=int(1.1 * m / width), mask=None, **base)
                nf = 4 * na if na < 500 else na
                yield Case(geom="frames", theta=rs.uniform(0, 2 * math.pi, nf), dty=rs.uniform(-0.6, 0.6, nf) * m,
                           mask=(rs.rand(n0 * n1) < 0.7).astype(np.uint8), **base)


def grain(n0, n1):
    """a disc off the centre, radius an eighth of the volume"""
    r, c = np.ogrid[:n0, :n1]
    return ((r - 0.6 * n0) ** 2 + (c - 0.3 * n1) ** 2 < (min(n0, n1) / 8.0) ** 2).astype(np.uint8).reshape(-1)


def compare(runs, p, op, args, nout, ctx, want=0):
    """op on every implementation; all return want and the same output. -> the output"""
    ref = None
    for r in runs:
        out = np.full(nout, 777, np.int64)
        rc = r.rc(op, p, *(args + (out, 0)))
        assert rc == want, "%s: %s returned %d, expected %d; %s" % (r.name, op, rc, want, ctx)
        if want:
            assert (out == 777).all(), "%s: %s touched the output; %s" % (r.name, op, ctx)
        elif ref is None:
            ref = out
        elif not np.array_equal(ref, out):
            bad = np.nonzero(ref != out)[0]
            raise AssertionError("%s: %s differs from %s in %d of %d elements, first %d: %d != %d; %s" % (
                op, r.name, runs[0].name, len(bad), nout, bad[0], out[bad[0]], ref[bad[0]], ctx))
    return ref


def run(cpu, gpu, full=False, kinds=range(5)):
    runs = [Isa(cpu, i) for i in ("scalar", "avx2", "avx512") if Isa(cpu, i).rc("isa_rc") >= 0]
    fast = runs[1:] or runs
    nprob = nop = 0
    rs = np.random.RandomState(23)
    t0 = time.time()
    for c in problems(full, kinds):
        ctx = "%s %s %dx%d W=%d width=%g" % (KIND_NAMES[c.kind], c.geom, c.n0, c.n1, c.W, c.width)
        p = c.plan(cpu)
        plans = [p]
        who = list(runs if c.n0 * c.n1 < 100000 else fast)    # portable code: one thread, small sizes only
        if gpu is not None:
            who.append(Gpu(gpu))
            q = c.plan(gpu)
            assert np.array_equal(p.buf, q.buf), "plans differ; " + ctx
            plans.append(q)
        bx, by = cpu.bounds(p)
        vm, dm = grain(c.n0, c.n1), (rs.rand(p.nrow) < 0.3).astype(np.uint8)
        for k, (bigx, bigy) in enumerate(((min(bx, 300), min(by, 300)), (min(bx, 32768), min(by, 32768)), (bx, by))):
            pl = plans[k % len(plans)]             # the plan of either module on all of them
            x, y = rand_in(rs, p.nvox, bigx), rand_in(rs, p.nrow, bigy)
            f = compare(who, pl, "forward_rc", (x,), p.nrow, ctx)
            b = compare(who, pl, "back_rc", (y,), p.nvox, ctx)
            assert f.any() and b.any(), "test setup: all-zero result; " + ctx
            nop += 2
        for v, d in ((vm, None), (None, dm), (vm, dm)):
            compare(who, p, "fwd_masked_rc", (x, v, d), p.nrow, ctx + " masked")
            compare(who, p, "back_masked_rc", (y, v, d), p.nvox, ctx + " masked")
            nop += 2
        if bx < 2 ** 31 - 1:
            x[np.nonzero(c.mask if c.mask is not None else vm)[0][0]] = bx + 1
            compare(who, p, "forward_rc", (x,), p.nrow, ctx + " range", CS_ERR_RANGE)
            nop += 1
        if by < 2 ** 31 - 1:
            y[p.nrow // 2] = -by - 1
            compare(who, p, "back_rc", (y,), p.nvox, ctx + " range", CS_ERR_RANGE)
            nop += 1
        nprob += 1
    names = [r.name for r in runs] + (["cuda"] if gpu is not None else [])
    return "%s: %d problems, %d operator calls each, identical%s (%.0f s)" % (
        " == ".join(names), nprob, nop, " (scalar on the smaller sizes only)" if full else "", time.time() - t0)


def main():
    cpu = PyBackend("cpu")
    cpu.isa_rc = cpu.m.isa
    kinds, label = range(5), "cross"
    if "--kind" in sys.argv:
        label = "cross " + sys.argv[sys.argv.index("--kind") + 1]
        kinds = [KIND_NAMES.index(label[6:])]
    try:
        gpu = None
        if "--no-cuda" not in sys.argv:
            gpu = PyBackend("cuda")
            assert gpu.m.isa() == 100, "no usable GPU (cs_isa returned %d)" % gpu.m.isa()
        print("%s: PASS  %s%s" % (label, run(cpu, gpu, "--full" in sys.argv, kinds), "" if gpu else "  [CUDA NOT COMPARED]"))
    except (AssertionError, CSError, ImportError) as e:
        print("%s: FAIL  %s" % (label, str(e)[:600]))
        sys.exit(1)


if __name__ == "__main__":
    main()
