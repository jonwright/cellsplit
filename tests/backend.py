"""Backends exposing the cs_tomo2d_* API with numpy arrays.

CELLSPLIT_BACKEND = 'oracle' | 'c:<path to .so>' (default c:build/libcellsplit.so,
relative to the repo root) | 'py:cpu' | 'py:cuda' (the c2py23 modules of the cellsplit
package). The name printed ends with the code that runs, [avx512] ... Methods return Python/numpy values and raise CSError on a
nonzero return code; the *_rc methods mirror the C calls (write into a given buffer,
return the code).
"""
import ctypes
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "oracle"))
sys.path.insert(0, ROOT)                          # the cellsplit package
import fixed_tomo2d as O  # noqa: E402

CS_STRIP, CS_LINE, CS_NEAREST, CS_JOSEPH, CS_STRIP_FAST = 0, 1, 2, 3, 4
CS_ERR_ARG, CS_ERR_SPACE, CS_ERR_RANGE = -1, -2, -3
KINDS = (O.STRIP, O.LINE, O.NEAREST, O.JOSEPH, O.STRIP_FAST)
KIND_NAMES = ("strip", "line", "nearest", "joseph", "strip_fast")
DEFAULT = "c:build/libcellsplit.so"
ISA_NAMES = {0: "scalar", 1: "avx2", 2: "avx512", 100: "cuda"}


class CSError(Exception):
    def __init__(self, rc, where=""):
        Exception.__init__(self, "%s returned %d" % (where, rc))
        self.rc = rc


def _chk(rc, where):
    if rc != 0:
        raise CSError(rc, where)


class Plan(object):
    """Backend-neutral facts about a plan, plus a private handle."""

    def __init__(self, n0, n1, mask, kind, G, W, nrow, nangle, grid):
        self.n0, self.n1, self.kind, self.G, self.W = n0, n1, kind, G, W
        self.nrow, self.nangle, self.grid = nrow, nangle, grid
        self.nvox = n0 * n1
        self.mask = None if mask is None else np.ascontiguousarray(mask, dtype=np.uint8).reshape(-1)
        self.nactive = self.nvox if mask is None else int((self.mask != 0).sum())


class Backend(object):
    name = "?"
    is_oracle = False

    # ---- convenience built on the *_rc primitives
    def bounds(self, plan):
        b = np.zeros(2, np.int64)
        _chk(self.bounds_rc(plan, b), "bounds")
        return int(b[0]), int(b[1])

    def forward(self, plan, x, nthreads=0):
        y = np.zeros(plan.nrow, np.int64)
        _chk(self.forward_rc(plan, x, y, nthreads), "forward")
        return y

    def back(self, plan, y, nthreads=0):
        x = np.zeros(plan.nvox, np.int64)
        _chk(self.back_rc(plan, y, x, nthreads), "back")
        return x

    def lost(self, plan, nthreads=0):
        out = np.zeros(plan.nvox, np.int64)
        _chk(self.lost_rc(plan, out, nthreads), "lost")
        return out

    def nnz(self, plan, nthreads=0):
        n = np.zeros(1, np.int64)
        _chk(self.nnz_rc(plan, n, nthreads), "nnz")
        return int(n[0])

    def forward_masked(self, plan, x, vmask, dmask, nthreads=0):
        y = np.zeros(plan.nrow, np.int64)
        _chk(self.fwd_masked_rc(plan, x, vmask, dmask, y, nthreads), "forward_masked")
        return y

    def back_masked(self, plan, y, vmask, dmask, nthreads=0):
        x = np.zeros(plan.nvox, np.int64)
        _chk(self.back_masked_rc(plan, y, vmask, dmask, x, nthreads), "back_masked")
        return x

    def sizes(self, plan, nthreads=0):
        out = np.zeros(5, np.int64)
        _chk(self.sizes_rc(plan, out, nthreads), "sizes")
        return out.tolist()

    def _sparse(self, plan, fn, nptr, nthreads):
        nnz = self.nnz(plan, nthreads)
        indptr = np.zeros(nptr + 1, np.int64)
        indices = np.zeros(nnz, np.int32)
        data = np.zeros(nnz, np.uint32)
        _chk(fn(plan, indptr, indices, data, nnz, nthreads), "csr/csc")
        return indptr, indices, data

    def csr(self, plan, nthreads=0):
        return self._sparse(plan, self.csr_rc, plan.nrow, nthreads)

    def csc(self, plan, nthreads=0):
        return self._sparse(plan, self.csc_rc, plan.nvox, nthreads)


# ---------------------------------------------------------------- C backend
def _P(a, ct):
    return None if a is None else a.ctypes.data_as(ctypes.POINTER(ct))


class CBackend(Backend):
    def __init__(self, path):
        L = self.lib = ctypes.CDLL(path)
        self.name = "c:" + path
        if hasattr(L, "cs_isa"):        # not in the single-variant libraries
            self.name += " [%s]" % ISA_NAMES.get(L.cs_isa(), "error %d" % L.cs_isa())
        c_int, c_dbl, c_sz = ctypes.c_int, ctypes.c_double, ctypes.c_size_t
        P, i64, i32, u32, u8 = (ctypes.POINTER, ctypes.c_int64, ctypes.c_int32,
                                ctypes.c_uint32, ctypes.c_uint8)
        L.cs_tomo2d_plan_len.argtypes = [c_int, c_int, c_int, c_int]
        L.cs_tomo2d_plan_len.restype = c_sz
        L.cs_tomo2d_plan_grid.argtypes = [P(i64), c_sz, c_int, c_int, P(u8), P(c_dbl), c_int,
                                          c_int, c_dbl, c_int, c_int, c_int]
        L.cs_tomo2d_plan_frames.argtypes = [P(i64), c_sz, c_int, c_int, P(u8), P(c_dbl), P(c_dbl),
                                            c_int, c_dbl, c_int, c_int, c_int]
        L.cs_tomo2d_plan_frames_q.argtypes = [P(i64), c_sz, c_int, c_int, P(u8), P(i64), P(i64),
                                              P(c_dbl), c_int, c_dbl, c_int, c_int, c_int]
        L.cs_tomo2d_bounds.argtypes = [P(i64), P(i64)]
        L.cs_tomo2d_forward.argtypes = [P(i64), P(i32), P(i64), c_int]
        L.cs_tomo2d_back.argtypes = [P(i64), P(i32), P(i64), c_int]
        L.cs_tomo2d_lost.argtypes = [P(i64), P(i64), c_int]
        L.cs_tomo2d_nnz.argtypes = [P(i64), P(i64), c_int]
        for n in ("csr", "csc"):
            f = getattr(L, "cs_tomo2d_" + n)
            f.argtypes = [P(i64), P(i64), P(i32), P(u32), i64, c_int]
        for n in ("plan_grid", "plan_frames", "plan_frames_q", "bounds", "forward", "back",
                  "lost", "nnz", "csr", "csc"):
            getattr(L, "cs_tomo2d_" + n).restype = c_int

    def _new(self, n0, n1, mask, nangle, nrow, kind, G, W, grid, call):
        p = Plan(n0, n1, mask, kind, G, W, nrow, nangle, grid)
        n = self.lib.cs_tomo2d_plan_len(n0, n1, nangle, nrow)
        p.buf = np.zeros(n, np.int64)
        p.keep = []
        rc = call(p.buf, n, p.mask)
        _chk(rc, "plan")
        return p

    @staticmethod
    def _d(a):
        return np.ascontiguousarray(a, dtype=np.float64)

    def plan_grid(self, n0, n1, mask, theta, ndet, det_width, kind, G, W):
        th = self._d(theta)
        f = lambda b, n, m: self.lib.cs_tomo2d_plan_grid(
            _P(b, ctypes.c_int64), n, n0, n1, _P(m, ctypes.c_uint8), _P(th, ctypes.c_double),
            len(th), ndet, det_width, kind, G, W)
        return self._new(n0, n1, mask, len(th), len(th) * ndet, kind, G, W, True, f)

    def plan_frames(self, n0, n1, mask, theta, dty, width, kind, G, W):
        th, dt = self._d(theta), self._d(dty)
        f = lambda b, n, m: self.lib.cs_tomo2d_plan_frames(
            _P(b, ctypes.c_int64), n, n0, n1, _P(m, ctypes.c_uint8), _P(th, ctypes.c_double),
            _P(dt, ctypes.c_double), len(th), width, kind, G, W)
        return self._new(n0, n1, mask, len(th), len(th), kind, G, W, False, f)

    def plan_frames_q(self, n0, n1, mask, Cq, Sq, dty, width, kind, G, W):
        c, s = np.ascontiguousarray(Cq, np.int64), np.ascontiguousarray(Sq, np.int64)
        dt = self._d(dty)
        f = lambda b, n, m: self.lib.cs_tomo2d_plan_frames_q(
            _P(b, ctypes.c_int64), n, n0, n1, _P(m, ctypes.c_uint8), _P(c, ctypes.c_int64),
            _P(s, ctypes.c_int64), _P(dt, ctypes.c_double), len(c), width, kind, G, W)
        return self._new(n0, n1, mask, len(c), len(c), kind, G, W, False, f)

    def bounds_rc(self, plan, b):
        return self.lib.cs_tomo2d_bounds(_P(plan.buf, ctypes.c_int64), _P(b, ctypes.c_int64))

    def forward_rc(self, plan, x, y, nthreads):
        x = np.ascontiguousarray(x, np.int32)
        return self.lib.cs_tomo2d_forward(_P(plan.buf, ctypes.c_int64), _P(x, ctypes.c_int32),
                                          _P(y, ctypes.c_int64), nthreads)

    def back_rc(self, plan, y, x, nthreads):
        y = np.ascontiguousarray(y, np.int32)
        return self.lib.cs_tomo2d_back(_P(plan.buf, ctypes.c_int64), _P(y, ctypes.c_int32),
                                       _P(x, ctypes.c_int64), nthreads)

    def lost_rc(self, plan, out, nthreads):
        return self.lib.cs_tomo2d_lost(_P(plan.buf, ctypes.c_int64), _P(out, ctypes.c_int64), nthreads)

    def nnz_rc(self, plan, n, nthreads):
        return self.lib.cs_tomo2d_nnz(_P(plan.buf, ctypes.c_int64), _P(n, ctypes.c_int64), nthreads)

    def _masked(self, name, plan, inp, vmask, dmask, out, nthreads):
        f = getattr(self.lib, name, None)
        if f is None:
            raise CSError(CS_ERR_ARG, name + " (missing from this library)")
        P = ctypes.POINTER
        f.argtypes = [P(ctypes.c_int64), P(ctypes.c_int32), P(ctypes.c_uint8), P(ctypes.c_uint8),
                      P(ctypes.c_int64), ctypes.c_int]
        f.restype = ctypes.c_int
        u8 = lambda m: None if m is None else np.ascontiguousarray(m, np.uint8)
        vm, dm = u8(vmask), u8(dmask)
        return f(_P(plan.buf, ctypes.c_int64), _P(np.ascontiguousarray(inp, np.int32), ctypes.c_int32),
                 _P(vm, ctypes.c_uint8), _P(dm, ctypes.c_uint8), _P(out, ctypes.c_int64), nthreads)

    def fwd_masked_rc(self, plan, x, vmask, dmask, y, nthreads):
        return self._masked("cs_tomo2d_forward_masked", plan, x, vmask, dmask, y, nthreads)

    def back_masked_rc(self, plan, y, vmask, dmask, x, nthreads):
        return self._masked("cs_tomo2d_back_masked", plan, y, vmask, dmask, x, nthreads)

    def sizes_rc(self, plan, out, nthreads):
        f = getattr(self.lib, "cs_tomo2d_sizes", None)
        if f is None:
            raise CSError(CS_ERR_ARG, "cs_tomo2d_sizes (missing from this library)")
        f.argtypes = [ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.c_int]
        f.restype = ctypes.c_int
        return f(_P(plan.buf, ctypes.c_int64), _P(out, ctypes.c_int64), nthreads)

    def _sp(self, name, plan, indptr, indices, data, nnz, nthreads):
        return getattr(self.lib, "cs_tomo2d_" + name)(
            _P(plan.buf, ctypes.c_int64), _P(indptr, ctypes.c_int64), _P(indices, ctypes.c_int32),
            _P(data, ctypes.c_uint32), nnz, nthreads)

    def csr_rc(self, plan, indptr, indices, data, nnz, nthreads):
        return self._sp("csr", plan, indptr, indices, data, nnz, nthreads)

    def csc_rc(self, plan, indptr, indices, data, nnz, nthreads):
        return self._sp("csc", plan, indptr, indices, data, nnz, nthreads)


# ----------------------------------------------- the package's native modules
class PyBackend(Backend):
    """The c2py23 modules, through the same calls as the cellsplit package."""

    def __init__(self, which):
        from cellsplit._native import native
        self.m = native(which)
        self.name = "py:%s [%s]" % (which, ISA_NAMES.get(self.m.isa(), "error %d" % self.m.isa()))

    @staticmethod
    def _m(m):
        return np.zeros(0, np.uint8) if m is None else np.ascontiguousarray(m, np.uint8).reshape(-1)

    def _new(self, n0, n1, mask, nangle, nrow, kind, G, W, grid, call):
        p = Plan(n0, n1, mask, kind, G, W, nrow, nangle, grid)
        n = np.zeros(1, np.int64)
        _chk(self.m.plan_len(n0, n1, nangle, nrow, n), "plan_len")
        p.buf = np.zeros(int(n[0]), np.int64)
        _chk(call(p.buf, self._m(p.mask)), "plan")
        return p

    def plan_grid(self, n0, n1, mask, theta, ndet, det_width, kind, G, W):
        th = np.ascontiguousarray(theta, np.float64)
        return self._new(n0, n1, mask, len(th), len(th) * ndet, kind, G, W, True, lambda b, m: self.m.plan_grid(
            b, n0, n1, m, th, ndet, float(det_width), kind, G, W))

    def plan_frames(self, n0, n1, mask, theta, dty, width, kind, G, W):
        th, dt = np.ascontiguousarray(theta, np.float64), np.ascontiguousarray(dty, np.float64)
        return self._new(n0, n1, mask, len(th), len(th), kind, G, W, False, lambda b, m: self.m.plan_frames(
            b, n0, n1, m, th, dt, float(width), kind, G, W))

    def plan_frames_q(self, n0, n1, mask, Cq, Sq, dty, width, kind, G, W):
        c, s = np.ascontiguousarray(Cq, np.int64), np.ascontiguousarray(Sq, np.int64)
        dt = np.ascontiguousarray(dty, np.float64)
        return self._new(n0, n1, mask, len(c), len(c), kind, G, W, False, lambda b, m: self.m.plan_frames_q(
            b, n0, n1, m, c, s, dt, float(width), kind, G, W))

    def bounds_rc(self, plan, b):
        return self.m.bounds(plan.buf, b)

    def forward_rc(self, plan, x, y, nthreads):
        return self.fwd_masked_rc(plan, x, None, None, y, nthreads)

    def back_rc(self, plan, y, x, nthreads):
        return self.back_masked_rc(plan, y, None, None, x, nthreads)

    def fwd_masked_rc(self, plan, x, vmask, dmask, y, nthreads):
        return self.m.forward(plan.buf, np.ascontiguousarray(x, np.int32), self._m(vmask), self._m(dmask), y, nthreads)

    def back_masked_rc(self, plan, y, vmask, dmask, x, nthreads):
        return self.m.back(plan.buf, np.ascontiguousarray(y, np.int32), self._m(vmask), self._m(dmask), x, nthreads)

    def lost_rc(self, plan, out, nthreads):
        return self.m.lost(plan.buf, out, nthreads)

    def sizes_rc(self, plan, out, nthreads):
        return self.m.sizes(plan.buf, out, nthreads)

    def nnz_rc(self, plan, n, nthreads):
        s = np.zeros(5, np.int64)
        rc = self.m.sizes(plan.buf, s, nthreads)
        n[0] = s[0]
        return rc

    def csr_rc(self, plan, indptr, indices, data, nnz, nthreads):
        return self.m.csr(plan.buf, indptr, indices, data, nthreads)

    def csc_rc(self, plan, indptr, indices, data, nnz, nthreads):
        return self.m.csc(plan.buf, indptr, indices, data, nthreads)


# ------------------------------------------------------------ oracle backend
class OracleBackend(Backend):
    """Pure Python API built on oracle/fixed_tomo2d.py. Slow: small sizes only.
    Subclasses (tests/selftest_mutants.py) override _weight and _build."""
    name = "oracle"
    is_oracle = True

    def _weight(self, fr, kind, t, e0, e1):
        return O.weights(fr, kind, t, e0, e1)

    def _build(self, p, kind):
        """Nonzero entries (row, voxel, weight) sorted by (row, voxel)."""
        ent = []
        vox = list(O.voxel_centres(p.n0, p.n1))
        for i, (j, e0, e1) in enumerate(p.rows):
            fr = p.frames[j]
            for v, X2, Y2 in vox:
                if p.act[v]:
                    w = self._weight(fr, KINDS[kind], fr.centre(X2, Y2), e0, e1)
                    if w:
                        ent.append((i, v, w))
        return ent

    def _new(self, n0, n1, mask, frames, rows, nangle, kind, G, W, grid, ndet=0):
        if not (n0 >= 1 and n1 >= 1 and kind in (0, 1, 2, 3, 4) and G >= 8 and 8 <= W <= 30 and G + W <= 56
                and not (kind == 4 and W > 14)):
            raise CSError(CS_ERR_ARG, "plan")
        p = Plan(n0, n1, mask, kind, G, W, len(rows), nangle, grid)
        p.frames, p.rows, p.ndet = frames, rows, ndet
        p.act = [True] * p.nvox if mask is None else [bool(m) for m in p.mask]
        p.ent = self._build(p, kind)
        return p

    def plan_grid(self, n0, n1, mask, theta, ndet, det_width, kind, G, W):
        fr = [O.Frame(float(t), G, W) for t in theta]
        rows = O.grid_edges(len(theta), ndet, det_width, G)
        return self._new(n0, n1, mask, fr, rows, len(theta), kind, G, W, True, ndet)

    def plan_frames(self, n0, n1, mask, theta, dty, width, kind, G, W):
        fr = [O.Frame(float(t), G, W) for t in theta]
        return self._new(n0, n1, mask, fr, O.frame_edges([float(d) for d in dty], width, G),
                         len(theta), kind, G, W, False)

    def plan_frames_q(self, n0, n1, mask, Cq, Sq, dty, width, kind, G, W):
        fr = [O.Frame(None, G, W, (int(c), int(s))) for c, s in zip(Cq, Sq)]
        return self._new(n0, n1, mask, fr, O.frame_edges([float(d) for d in dty], width, G),
                         len(fr), kind, G, W, False)

    def bounds_rc(self, plan, b):
        b[0] = O.bound(plan.W, max(plan.nactive, 1))
        b[1] = O.bound(plan.W, max(plan.nrow, 1))
        return 0

    def forward_rc(self, plan, x, y, nthreads):
        bx = O.bound(plan.W, max(plan.nactive, 1))
        x = [int(v) for v in x]
        if any(plan.act[v] and abs(x[v]) > bx for v in range(plan.nvox)):
            return CS_ERR_RANGE
        out = [0] * plan.nrow
        for i, v, w in plan.ent:
            out[i] += w * x[v]
        y[:] = out
        return 0

    def back_rc(self, plan, y, x, nthreads):
        by = O.bound(plan.W, max(plan.nrow, 1))
        y = [int(v) for v in y]
        if any(abs(v) > by for v in y):
            return CS_ERR_RANGE
        out = [0] * plan.nvox
        for i, v, w in plan.ent:
            out[v] += w * y[i]
        x[:] = out
        return 0

    def lost_rc(self, plan, out, nthreads):
        if not plan.grid:
            return CS_ERR_ARG
        tot = [plan.nangle << plan.W if plan.act[v] else 0 for v in range(plan.nvox)]
        for i, v, w in (plan.ent if plan.kind == CS_STRIP else self._build(plan, CS_STRIP)):
            tot[v] -= w
        out[:] = tot
        return 0

    def nnz_rc(self, plan, n, nthreads):
        n[0] = len(plan.ent)
        return 0

    def sizes_rc(self, plan, out, nthreads):
        out[:] = expected_sizes(sorted(plan.ent), plan.nrow, plan.W)
        return 0

    def fwd_masked_rc(self, plan, x, vmask, dmask, y, nthreads):
        vm = np.ones(plan.nvox, bool) if vmask is None else np.asarray(vmask) != 0
        dm = np.ones(plan.nrow, bool) if dmask is None else np.asarray(dmask) != 0
        x2 = np.where(vm, x, 0).astype(np.int32)
        rc = self.forward_rc(plan, x2, y, nthreads)
        y[~dm] = 0
        return rc

    def back_masked_rc(self, plan, y, vmask, dmask, x, nthreads):
        vm = np.ones(plan.nvox, bool) if vmask is None else np.asarray(vmask) != 0
        dm = np.ones(plan.nrow, bool) if dmask is None else np.asarray(dmask) != 0
        y2 = np.where(dm, y, 0).astype(np.int32)
        rc = self.back_rc(plan, y2, x, nthreads)
        x[~vm] = 0
        return rc

    def _fill(self, plan, ent, nptr, key, indptr, indices, data, nnz):
        if nnz < len(ent):
            return CS_ERR_SPACE
        ip = [0] * (nptr + 1)
        for e in ent:
            ip[e[key] + 1] += 1
        for k in range(nptr):
            ip[k + 1] += ip[k]
        indptr[:] = ip
        indices[:len(ent)] = [e[1 - key] for e in ent]
        data[:len(ent)] = [e[2] for e in ent]
        return 0

    def csr_rc(self, plan, indptr, indices, data, nnz, nthreads):
        return self._fill(plan, sorted(plan.ent), plan.nrow, 0, indptr, indices, data, nnz)

    def csc_rc(self, plan, indptr, indices, data, nnz, nthreads):
        return self._fill(plan, sorted(plan.ent, key=lambda e: (e[1], e[0])), plan.nvox, 1,
                          indptr, indices, data, nnz)


def expected_sizes(ent, nrow, W):
    """The header's cs_tomo2d_sizes from (row, voxel, weight) entries sorted by (row, voxel)."""
    nnz, nruns, prev, run = len(ent), 0, None, 0
    for i, v, w in ent:
        if prev is not None and prev[0] == i and prev[1] + 1 == v and run < 65535:
            run += 1
        else:
            nruns, run = nruns + 1, 1
        prev = (i, v)
    ptr = 8 * (nrow + 1)
    small = W <= 15
    return [nnz, nruns, 8 * nnz + ptr, 6 * nnz + ptr if small else -1,
            2 * nnz + 6 * nruns + ptr if small else -1]


def get_backend(spec=None):
    spec = spec or os.environ.get("CELLSPLIT_BACKEND", DEFAULT)
    if spec == "oracle":
        return OracleBackend()
    if spec.startswith("py:"):
        return PyBackend(spec[3:])
    if spec.startswith("c:"):
        path = spec[2:]
        if not os.path.isabs(path):
            path = os.path.join(ROOT, path)
        return CBackend(path)
    raise ValueError("bad CELLSPLIT_BACKEND %r" % spec)
