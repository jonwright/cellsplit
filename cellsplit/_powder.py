"""1D powder integration matrices (include/cellsplit/powder1d.h), built on the
CPU in the layouts bslz4_to_sparse reads."""
import numpy as np

from ._native import check, native
from ._tomo2d import _mask

_F0 = np.zeros(0, np.float32)


def powder_plan(corners=None, centres=None, x0=0.0, dx=1.0, nbins=1000, active=None, G=24, GC=24, W=24, nthreads=0):
    """Pixels over the bins [x0 + k dx, x0 + (k + 1) dx), k < nbins.

    corners: float32 (..., 4, 2), each pixel's (x, chi) corners in pyFAI's order:
    pixels are split. centres: float32 x per pixel instead: no splitting.
    active: pixels to use (nonzero; the opposite of a pyFAI mask). W <= 15 for
    csc_run16."""
    if (corners is None) == (centres is None):
        raise ValueError("powder_plan needs corners (split) or centres (no split)")
    if corners is not None:
        co, ce, kind = np.ascontiguousarray(corners, np.float32), _F0, 0
        if co.ndim < 2 or co.shape[-2:] != (4, 2):
            raise ValueError("corners must have shape (..., 4, 2)")
        co = co.reshape(-1)
        npix = co.size // 8
    else:
        co, ce, kind = _F0, np.ascontiguousarray(centres, np.float32).reshape(-1), 1
        npix = ce.size
    n = np.zeros(1, np.int64)
    check(native().powder_plan_len(npix, n), "powder_plan_len")
    buf = np.zeros(int(n[0]), np.int64)
    check(native().powder_plan(buf, co, ce, _mask(active, npix, "active"), npix, float(x0), float(dx), nbins,
                               kind, G, GC, W, nthreads), "powder_plan")
    return PowderPlan(buf, npix, nbins, W)


class PowderPlan(object):
    """Make it with powder_plan. Weights are integers in units of 2^-W."""

    def __init__(self, buf, npix, nbins, W):
        self.buf, self.npix, self.nbins, self.W = buf, npix, nbins, W

    def sizes(self, nthreads=0):
        s = np.zeros(5, np.int64)
        check(native().powder_sizes(self.buf, s, nthreads), "powder sizes")
        return dict(zip(("nnz", "run_entries", "csc_int", "csc_run16", "csc_nosplit"), s.tolist()))

    def csc_int(self, nthreads=0):
        """(indptr, indices, data), one column per pixel, uint32."""
        n = self.sizes(nthreads)["nnz"]
        p, i, d = np.zeros(self.npix + 1, np.uint32), np.zeros(n, np.uint32), np.zeros(n, np.uint32)
        check(native().powder_csc_int(self.buf, p, i, d, nthreads), "csc_int")
        return p, i, d

    def csc_run16(self, nthreads=0):
        """(indptr, first bin per pixel, uint16 weights of consecutive bins); needs W <= 15."""
        n = self.sizes(nthreads)["run_entries"]
        p, i, d = np.zeros(self.npix + 1, np.uint32), np.zeros(self.npix, np.uint32), np.zeros(n, np.uint16)
        check(native().powder_csc_run16(self.buf, p, i, d, nthreads), "csc_run16")
        return p, i, d

    def csc_nosplit(self, nthreads=0):
        """The bin of each pixel (nbins if none); plans made from centres."""
        i = np.zeros(self.npix, np.uint32)
        check(native().powder_csc_nosplit(self.buf, i, nthreads), "csc_nosplit")
        return i

    def csr(self, nthreads=0):
        """(indptr, indices, data), rows = bins."""
        n = self.sizes(nthreads)["nnz"]
        p, i, d = np.zeros(self.nbins + 1, np.int64), np.zeros(n, np.int32), np.zeros(n, np.uint32)
        check(native().powder_csr(self.buf, p, i, d, nthreads), "powder csr")
        return p, i, d

    def lost(self, nthreads=0):
        """Weight of each pixel outside the bins."""
        out = np.zeros(self.npix, np.int64)
        check(native().powder_lost(self.buf, out, nthreads), "powder lost")
        return out
