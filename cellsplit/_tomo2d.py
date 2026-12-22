"""2D parallel-beam plans and operators (include/cellsplit/tomo2d.h)."""
import numpy as np

from ._native import check, native

KINDS = {"strip": 0, "line": 1, "nearest": 2, "joseph": 3, "strip_fast": 4}
_NONE = np.zeros(0, np.uint8)       # an empty mask is no mask
_I32 = np.iinfo(np.int32)


def _mask(m, n, name):
    if m is None:
        return _NONE
    m = np.ascontiguousarray(np.asarray(m) != 0).reshape(-1).view(np.uint8)
    if m.size != n:
        raise ValueError("%s has %d elements, expected %d" % (name, m.size, n))
    return m


def _ints(a, n, name):
    """a as flat contiguous int32; never rounds, wraps or accepts floats."""
    a = np.asarray(a)
    if a.dtype.kind not in "iub":
        raise TypeError("%s must be an integer array, not %s (cellsplit.quantize converts floats)" % (name, a.dtype))
    if a.size != n:
        raise ValueError("%s has %d elements, expected %d" % (name, a.size, n))
    if a.dtype != np.int32:
        if a.dtype.itemsize >= 4 and (int(a.max()) > _I32.max or int(a.min()) < _I32.min):
            raise ValueError("%s does not fit int32" % name)
        a = a.astype(np.int32)
    return np.ascontiguousarray(a).reshape(-1)


def _bits(kind, G, W):
    if kind not in KINDS:
        raise ValueError("kind must be one of %s, not %r" % (", ".join(sorted(KINDS)), kind))
    if W is None:
        W = 14 if kind == "strip_fast" else 24
    return KINDS[kind], G, W


def _angles(theta, name="theta"):
    t = np.ascontiguousarray(theta, np.float64).reshape(-1)
    if t.size == 0 or not np.isfinite(t).all():
        raise ValueError("%s must be finite and not empty" % name)
    return t


def _buffer(n0, n1, nangle, nrow):
    n = np.zeros(1, np.int64)
    check(native().plan_len(n0, n1, nangle, nrow, n), "plan_len")
    return np.zeros(int(n[0]), np.int64)


def grid_plan(shape, theta, ndet, width=1.0, kind="strip", G=24, W=None, mask=None):
    """Regular detector: every angle theta (radians) sees ndet bins of the given
    width (in voxels), centred on the rotation axis; data shape (len(theta), ndet).

    shape: (n0, n1) voxels of size 1, centred on the axis. mask: voxels to use.
    kind: strip (exact area), strip_fast (within 2^-12 at W = 14, faster), line, joseph,
    nearest. G, W: bits of position and weight (W: 24; 14 for strip_fast)."""
    n0, n1 = shape
    th = _angles(theta)
    k, G, W = _bits(kind, G, W)
    buf = _buffer(n0, n1, th.size, th.size * ndet)
    check(native().plan_grid(buf, n0, n1, _mask(mask, n0 * n1, "mask"), th, ndet, float(width), k, G, W),
          "grid_plan")
    return Plan(buf, (th.size, ndet))


def frames_plan(shape, theta, dty, width=1.0, kind="strip", G=24, W=None, mask=None):
    """Any scan of a pencil beam: frame j at angle theta[j] is one bin of the
    given width centred on dty[j]; data shape (len(theta),). See grid_plan."""
    n0, n1 = shape
    th, dt = _angles(theta), _angles(dty, "dty")
    if th.size != dt.size:
        raise ValueError("theta and dty must have the same length")
    k, G, W = _bits(kind, G, W)
    buf = _buffer(n0, n1, th.size, th.size)
    check(native().plan_frames(buf, n0, n1, _mask(mask, n0 * n1, "mask"), th, dt, float(width), k, G, W),
          "frames_plan")
    return Plan(buf, (th.size,))


class Plan(object):
    """A geometry. Make it with grid_plan or frames_plan. It holds no state of a
    backend: each call says where to run, and all of them give the same numbers."""

    def __init__(self, buf, data_shape):
        s = np.zeros(8, np.int64)
        check(native().shape(buf, s), "shape")
        b = np.zeros(2, np.int64)
        check(native().bounds(buf, b), "bounds")
        self.buf = buf
        self.shape = (int(s[0]), int(s[1]))
        self.data_shape = tuple(int(i) for i in data_shape)
        self.kind = [k for k, v in KINDS.items() if v == s[5]][0]
        self.G, self.W = int(s[6]), int(s[7])
        self.bounds = (int(b[0]), int(b[1]))    # largest |x| for forward, |y| for back
        self._nv, self._nr = self.shape[0] * self.shape[1], int(s[2])

    def __repr__(self):
        return "<cellsplit.Plan %s %s -> %s G=%d W=%d>" % (self.kind, self.shape, self.data_shape, self.G, self.W)

    def forward(self, x, vmask=None, dmask=None, backend="cpu", nthreads=0):
        """y = A x: int64, shape data_shape, in units of 2^-W. Only voxels in vmask
        contribute; rows outside dmask are 0. nthreads (CPU): 0 = OpenMP default."""
        y = np.empty(self._nr, np.int64)        # all of it is written, or check() raises
        check(native(backend).forward(self.buf, _ints(x, self._nv, "x"), _mask(vmask, self._nv, "vmask"),
                                      _mask(dmask, self._nr, "dmask"), y, nthreads), "forward (%s)" % backend)
        return y.reshape(self.data_shape)

    def back(self, y, vmask=None, dmask=None, backend="cpu", nthreads=0):
        """x = A^T y: int64, shape of the volume, in units of 2^-W. The exact
        transpose of forward, with the same masks."""
        x = np.empty(self._nv, np.int64)        # as above; empty: huge pages, zeros: not (20 ms at 2048^2)
        check(native(backend).back(self.buf, _ints(y, self._nr, "y"), _mask(vmask, self._nv, "vmask"),
                                   _mask(dmask, self._nr, "dmask"), x, nthreads), "back (%s)" % backend)
        return x.reshape(self.shape)

    def to_float(self, result, scale=1.0):
        """The result of forward / back as float64, for input made with quantize(.., scale)."""
        return np.asarray(result, np.float64) / (float(scale) * 2.0 ** self.W)

    def lost(self, nthreads=0):
        """Weight of each voxel that misses the detector, summed over angles (strip grid plans)."""
        out = np.zeros(self._nv, np.int64)
        check(native().lost(self.buf, out, nthreads), "lost")
        return out.reshape(self.shape)

    def sizes(self, nthreads=0):
        """Entries and bytes of the stored matrix, without making it."""
        s = np.zeros(5, np.int64)
        check(native().sizes(self.buf, s, nthreads), "sizes")
        return dict(zip(("nnz", "runs", "csr_uint32", "csr_uint16", "runs_uint16"), s.tolist()))

    def _sparse(self, name, nptr, nthreads):
        nnz = self.sizes(nthreads)["nnz"]
        p, i, d = np.zeros(nptr + 1, np.int64), np.zeros(nnz, np.int32), np.zeros(nnz, np.uint32)
        check(getattr(native(), name)(self.buf, p, i, d, nthreads), name)
        return p, i, d

    def csr(self, nthreads=0):
        """The matrix, rows = data: (indptr, indices, data). Large; for export and checks."""
        return self._sparse("csr", self._nr, nthreads)

    def csc(self, nthreads=0):
        """The matrix, columns = voxels: (indptr, indices, data)."""
        return self._sparse("csc", self._nv, nthreads)


def quantize(a, bound, scale=None):
    """Round floats to int32 with an explicit scale: (rint(a * scale), scale).

    bound: the largest allowed |integer|, plan.bounds[0] for forward or
    plan.bounds[1] for back. scale None: the largest power of two that fits.
    Plan.to_float(result, scale) goes back to the units of a."""
    a = np.asarray(a, np.float64)
    top = float(np.abs(a).max()) if a.size else 0.0
    if not np.isfinite(top):
        raise ValueError("quantize: the array has nan or inf")
    bound = int(min(bound, _I32.max))
    if scale is None:
        scale = 1.0
        if top > 0:
            m, e = np.frexp(bound / top)
            scale = float(np.ldexp(1.0, int(e) - 1))
    scale = float(scale)
    if not (scale > 0 and np.isfinite(scale)):
        raise ValueError("quantize: scale must be positive")
    q = np.rint(a * scale)
    if a.size and np.abs(q).max() > bound:
        raise ValueError("quantize: scale %g gives values above the bound %d" % (scale, bound))
    return q.astype(np.int32), scale
