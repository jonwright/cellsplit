/* Python entry points of cellsplit, wrapped by c2py23 (spec at the end; run
 * tools/regenerate_wrapper.py after changing it). The same file is compiled
 * into the CPU module (_cellsplit_cpu) and, with -DCS_NO_POWDER, into the CUDA
 * module (_cellsplit_cuda): both have the same functions, so either can run a
 * plan made by the other.
 *
 * The wrapper checks element types, contiguity and overlap. Here: every buffer
 * is long enough for the plan (CS_ERR_SPACE), and an empty mask means NULL. */
#include <limits.h>
#include "cellsplit/tomo2d.h"
#ifndef CS_NO_POWDER
#include "cellsplit/powder1d.h"
#endif

/* shape of a plan held in n int64; the buffer must hold all of it */
static int tshape(const int64_t *plan, size_t n, int64_t *s)
{
    int err;
    if (n < cs_tomo2d_plan_len(0, 0, 0, 0)) return CS_ERR_ARG;
    if ((err = cs_tomo2d_shape(plan, s)) != 0) return err;
    if (s[0] < 1 || s[1] < 1 || s[2] < 1 || s[3] < 1 || s[2] > INT_MAX || s[3] > INT_MAX) return CS_ERR_ARG;
    if (n < cs_tomo2d_plan_len((int)s[0], (int)s[1], (int)s[3], (int)s[2])) return CS_ERR_SPACE;
    return 0;
}

#define TPLAN(plan, n) int64_t s[8]; size_t nv, nr; int err = tshape(plan, n, s); \
    if (err) return err; \
    nv = (size_t)s[0] * (size_t)s[1]; nr = (size_t)s[2]; (void)nv; (void)nr

/* a mask is empty (none) or has exactly n elements */
#define MASK(m, nm, n) do { if ((nm) != 0 && (nm) != (n)) return CS_ERR_SPACE; } while (0)

int csp_plan_len(int n0, int n1, int nangle, int nrow, int64_t *len, size_t nlen)
{
    if (n0 < 1 || n1 < 1 || nangle < 1 || nrow < 1) return CS_ERR_ARG;
    if (nlen < 1) return CS_ERR_SPACE;
    len[0] = (int64_t)cs_tomo2d_plan_len(n0, n1, nangle, nrow);
    return 0;
}

int csp_plan_grid(int64_t *plan, size_t nplan, int n0, int n1, const uint8_t *mask, size_t nmask,
                  const double *theta, int nangle, int ndet, double det_width, int kind, int G, int W)
{
    if (n0 < 1 || n1 < 1) return CS_ERR_ARG;
    MASK(mask, nmask, (size_t)n0 * (size_t)n1);
    return cs_tomo2d_plan_grid(plan, nplan, n0, n1, nmask ? mask : NULL, theta, nangle, ndet, det_width, kind, G, W);
}

int csp_plan_frames(int64_t *plan, size_t nplan, int n0, int n1, const uint8_t *mask, size_t nmask,
                    const double *theta, const double *dty, size_t ndty, int nframe, double width, int kind, int G, int W)
{
    if (n0 < 1 || n1 < 1) return CS_ERR_ARG;
    MASK(mask, nmask, (size_t)n0 * (size_t)n1);
    if (ndty != (size_t)nframe) return CS_ERR_SPACE;
    return cs_tomo2d_plan_frames(plan, nplan, n0, n1, nmask ? mask : NULL, theta, dty, nframe, width, kind, G, W);
}

int csp_plan_frames_q(int64_t *plan, size_t nplan, int n0, int n1, const uint8_t *mask, size_t nmask,
                      const int64_t *Cq, const int64_t *Sq, size_t nsq, const double *dty, size_t ndty, int nframe,
                      double width, int kind, int G, int W)
{
    if (n0 < 1 || n1 < 1) return CS_ERR_ARG;
    MASK(mask, nmask, (size_t)n0 * (size_t)n1);
    if (nsq != (size_t)nframe || ndty != (size_t)nframe) return CS_ERR_SPACE;
    return cs_tomo2d_plan_frames_q(plan, nplan, n0, n1, nmask ? mask : NULL, Cq, Sq, dty, nframe, width, kind, G, W);
}

int csp_shape(const int64_t *plan, size_t nplan, int64_t *shape, size_t nshape)
{
    int i;
    TPLAN(plan, nplan);
    if (nshape < 8) return CS_ERR_SPACE;
    for (i = 0; i < 8; i++) shape[i] = s[i];
    return 0;
}

int csp_bounds(const int64_t *plan, size_t nplan, int64_t *bounds, size_t nbounds)
{
    TPLAN(plan, nplan);
    if (nbounds < 2) return CS_ERR_SPACE;
    return cs_tomo2d_bounds(plan, bounds);
}

int csp_forward(const int64_t *plan, size_t nplan, const int32_t *x, size_t nx, const uint8_t *vmask, size_t nvm,
                const uint8_t *dmask, size_t ndm, int64_t *y, size_t ny, int nthreads)
{
    TPLAN(plan, nplan);
    MASK(vmask, nvm, nv); MASK(dmask, ndm, nr);
    if (nx != nv || ny != nr) return CS_ERR_SPACE;
    if (nvm == 0 && ndm == 0) return cs_tomo2d_forward(plan, x, y, nthreads);
    return cs_tomo2d_forward_masked(plan, x, nvm ? vmask : NULL, ndm ? dmask : NULL, y, nthreads);
}

int csp_back(const int64_t *plan, size_t nplan, const int32_t *y, size_t ny, const uint8_t *vmask, size_t nvm,
             const uint8_t *dmask, size_t ndm, int64_t *x, size_t nx, int nthreads)
{
    TPLAN(plan, nplan);
    MASK(vmask, nvm, nv); MASK(dmask, ndm, nr);
    if (nx != nv || ny != nr) return CS_ERR_SPACE;
    if (nvm == 0 && ndm == 0) return cs_tomo2d_back(plan, y, x, nthreads);
    return cs_tomo2d_back_masked(plan, y, nvm ? vmask : NULL, ndm ? dmask : NULL, x, nthreads);
}

int csp_lost(const int64_t *plan, size_t nplan, int64_t *lost, size_t n, int nthreads)
{
    TPLAN(plan, nplan);
    if (n != nv) return CS_ERR_SPACE;
    return cs_tomo2d_lost(plan, lost, nthreads);
}

int csp_sizes(const int64_t *plan, size_t nplan, int64_t *sizes, size_t n, int nthreads)
{
    TPLAN(plan, nplan);
    if (n < 5) return CS_ERR_SPACE;
    return cs_tomo2d_sizes(plan, sizes, nthreads);
}

int csp_csr(const int64_t *plan, size_t nplan, int64_t *indptr, size_t np, int32_t *indices, size_t ni,
            uint32_t *data, size_t nd, int nthreads)
{
    TPLAN(plan, nplan);
    if (np != nr + 1 || ni != nd) return CS_ERR_SPACE;
    return cs_tomo2d_csr(plan, indptr, indices, data, (int64_t)nd, nthreads);
}

int csp_csc(const int64_t *plan, size_t nplan, int64_t *indptr, size_t np, int32_t *indices, size_t ni,
            uint32_t *data, size_t nd, int nthreads)
{
    TPLAN(plan, nplan);
    if (np != nv + 1 || ni != nd) return CS_ERR_SPACE;
    return cs_tomo2d_csc(plan, indptr, indices, data, (int64_t)nd, nthreads);
}

#ifndef CS_NO_POWDER
static int pshape(const int64_t *plan, size_t n, int64_t *s)
{
    int err;
    if (n < cs_powder1d_plan_len(0)) return CS_ERR_ARG;
    if ((err = cs_powder1d_shape(plan, s)) != 0) return err;
    if (s[0] < 0 || s[0] > INT_MAX || s[1] < 0) return CS_ERR_ARG;
    return n < cs_powder1d_plan_len((int)s[0]) ? CS_ERR_SPACE : 0;
}
#define PPLAN(plan, n) int64_t s[6]; int err = pshape(plan, n, s); if (err) return err

int csp_powder_plan_len(int npix, int64_t *len, size_t nlen)
{
    if (npix < 0) return CS_ERR_ARG;
    if (nlen < 1) return CS_ERR_SPACE;
    len[0] = (int64_t)cs_powder1d_plan_len(npix);
    return 0;
}

int csp_powder_plan(int64_t *plan, size_t nplan, const float *corners, size_t nco, const float *centres, size_t nce,
                    const uint8_t *active, size_t nac, int npix, double x0, double dx, int nbins,
                    int kind, int G, int GC, int W, int nthreads)
{
    size_t n = (size_t)npix;
    if (npix < 0) return CS_ERR_ARG;
    if ((nco != 0 && nco != 8 * n) || (nce != 0 && nce != n)) return CS_ERR_SPACE;
    MASK(active, nac, n);
    return cs_powder1d_plan(plan, nplan, nco ? corners : NULL, nce ? centres : NULL, nac ? active : NULL,
                            npix, x0, dx, nbins, kind, G, GC, W, nthreads);
}

int csp_powder_sizes(const int64_t *plan, size_t nplan, int64_t *sizes, size_t n, int nthreads)
{
    PPLAN(plan, nplan);
    if (n < 5) return CS_ERR_SPACE;
    return cs_powder1d_sizes(plan, sizes, nthreads);
}

int csp_powder_csc_int(const int64_t *plan, size_t nplan, uint32_t *indptr, size_t np, uint32_t *indices, size_t ni,
                       uint32_t *data, size_t nd, int nthreads)
{
    PPLAN(plan, nplan);
    if (np != (size_t)s[0] + 1 || ni != nd) return CS_ERR_SPACE;
    return cs_powder1d_csc_int(plan, indptr, indices, data, (int64_t)nd, nthreads);
}

int csp_powder_csc_run16(const int64_t *plan, size_t nplan, uint32_t *indptr, size_t np, uint32_t *indices, size_t ni,
                         uint16_t *data, size_t nd, int nthreads)
{
    PPLAN(plan, nplan);
    if (np != (size_t)s[0] + 1 || ni != (size_t)s[0]) return CS_ERR_SPACE;
    return cs_powder1d_csc_run16(plan, indptr, indices, data, (int64_t)nd, nthreads);
}

int csp_powder_csc_nosplit(const int64_t *plan, size_t nplan, uint32_t *indices, size_t ni, int nthreads)
{
    PPLAN(plan, nplan);
    if (ni != (size_t)s[0]) return CS_ERR_SPACE;
    return cs_powder1d_csc_nosplit(plan, indices, nthreads);
}

int csp_powder_csr(const int64_t *plan, size_t nplan, int64_t *indptr, size_t np, int32_t *indices, size_t ni,
                   uint32_t *data, size_t nd, int nthreads)
{
    PPLAN(plan, nplan);
    if (np != (size_t)s[1] + 1 || ni != nd) return CS_ERR_SPACE;
    return cs_powder1d_csr(plan, indptr, indices, data, (int64_t)nd, nthreads);
}

int csp_powder_lost(const int64_t *plan, size_t nplan, int64_t *lost, size_t n, int nthreads)
{
    PPLAN(plan, nplan);
    if (n != (size_t)s[0]) return CS_ERR_SPACE;
    return cs_powder1d_lost(plan, lost, nthreads);
}
#endif

/* C2PY_BEGIN
{
    "module": "_cellsplit_cpu",
    "source": ["glue.c"],
    "timing": False,
    "functions": [
        {
            "py_sig": "version() -> int",
            "doc": "API version of the library",
            "gil_release": True,
            "c_overloads": [
                {"sig": "cs_version() -> int",
                 "map": {}},
            ],
        },
        {
            "py_sig": "isa() -> int",
            "doc": "CS_ISA_* the operators run on, or a negative error",
            "gil_release": True,
            "c_overloads": [
                {"sig": "cs_isa() -> int",
                 "map": {}},
            ],
        },
        {
            "py_sig": "plan_len(n0: int, n1: int, nangle: int, nrow: int, len: buffer) -> int",
            "doc": "int64 words of a plan",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_plan_len(int n0, int n1, int nangle, int nrow, int64_t *len, size_t nlen) -> int",
                 "map": {"n0": "n0", "n1": "n1", "nangle": "nangle", "nrow": "nrow", "len": "len.ptr", "nlen": "len.n"}},
            ],
        },
        {
            "py_sig": "plan_grid(plan: buffer, n0: int, n1: int, mask: buffer, theta: buffer, ndet: int, det_width: float, kind: int, G: int, W: int) -> int",
            "doc": "fill a plan: regular detector",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_plan_grid(int64_t *plan, size_t nplan, int n0, int n1, const uint8_t *mask, size_t nmask, const double *theta, int nangle, int ndet, double det_width, int kind, int G, int W) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "n0": "n0", "n1": "n1", "mask": "mask.ptr", "nmask": "mask.n", "theta": "theta.ptr", "nangle": "theta.n", "ndet": "ndet", "det_width": "det_width", "kind": "kind", "G": "G", "W": "W"}},
            ],
        },
        {
            "py_sig": "plan_frames(plan: buffer, n0: int, n1: int, mask: buffer, theta: buffer, dty: buffer, width: float, kind: int, G: int, W: int) -> int",
            "doc": "fill a plan: one bin per frame",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_plan_frames(int64_t *plan, size_t nplan, int n0, int n1, const uint8_t *mask, size_t nmask, const double *theta, const double *dty, size_t ndty, int nframe, double width, int kind, int G, int W) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "n0": "n0", "n1": "n1", "mask": "mask.ptr", "nmask": "mask.n", "theta": "theta.ptr", "dty": "dty.ptr", "ndty": "dty.n", "nframe": "theta.n", "width": "width", "kind": "kind", "G": "G", "W": "W"}},
            ],
        },
        {
            "py_sig": "plan_frames_q(plan: buffer, n0: int, n1: int, mask: buffer, Cq: buffer, Sq: buffer, dty: buffer, width: float, kind: int, G: int, W: int) -> int",
            "doc": "fill a plan: one bin per frame, integer angles",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_plan_frames_q(int64_t *plan, size_t nplan, int n0, int n1, const uint8_t *mask, size_t nmask, const int64_t *Cq, const int64_t *Sq, size_t nsq, const double *dty, size_t ndty, int nframe, double width, int kind, int G, int W) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "n0": "n0", "n1": "n1", "mask": "mask.ptr", "nmask": "mask.n", "Cq": "Cq.ptr", "Sq": "Sq.ptr", "nsq": "Sq.n", "dty": "dty.ptr", "ndty": "dty.n", "nframe": "Cq.n", "width": "width", "kind": "kind", "G": "G", "W": "W"}},
            ],
        },
        {
            "py_sig": "shape(plan: buffer, shape: buffer) -> int",
            "doc": "n0, n1, nrow, nangle, ndet, kind, G, W",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_shape(const int64_t *plan, size_t nplan, int64_t *shape, size_t nshape) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "shape": "shape.ptr", "nshape": "shape.n"}},
            ],
        },
        {
            "py_sig": "bounds(plan: buffer, bounds: buffer) -> int",
            "doc": "largest |x| for forward, |y| for back",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_bounds(const int64_t *plan, size_t nplan, int64_t *bounds, size_t nbounds) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "bounds": "bounds.ptr", "nbounds": "bounds.n"}},
            ],
        },
        {
            "py_sig": "forward(plan: buffer, x: buffer, vmask: buffer, dmask: buffer, y: buffer, nthreads: int) -> int",
            "doc": "y = A x; empty masks = none",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_forward(const int64_t *plan, size_t nplan, const int32_t *x, size_t nx, const uint8_t *vmask, size_t nvm, const uint8_t *dmask, size_t ndm, int64_t *y, size_t ny, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "x": "x.ptr", "nx": "x.n", "vmask": "vmask.ptr", "nvm": "vmask.n", "dmask": "dmask.ptr", "ndm": "dmask.n", "y": "y.ptr", "ny": "y.n", "nthreads": "nthreads"}},
            ],
        },
        {
            "py_sig": "back(plan: buffer, y: buffer, vmask: buffer, dmask: buffer, x: buffer, nthreads: int) -> int",
            "doc": "x = A^T y; empty masks = none",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_back(const int64_t *plan, size_t nplan, const int32_t *y, size_t ny, const uint8_t *vmask, size_t nvm, const uint8_t *dmask, size_t ndm, int64_t *x, size_t nx, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "y": "y.ptr", "ny": "y.n", "vmask": "vmask.ptr", "nvm": "vmask.n", "dmask": "dmask.ptr", "ndm": "dmask.n", "x": "x.ptr", "nx": "x.n", "nthreads": "nthreads"}},
            ],
        },
        {
            "py_sig": "lost(plan: buffer, lost: buffer, nthreads: int) -> int",
            "doc": "weight off the detector per voxel",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_lost(const int64_t *plan, size_t nplan, int64_t *lost, size_t n, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "lost": "lost.ptr", "n": "lost.n", "nthreads": "nthreads"}},
            ],
        },
        {
            "py_sig": "sizes(plan: buffer, sizes: buffer, nthreads: int) -> int",
            "doc": "nnz, runs, bytes per layout",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_sizes(const int64_t *plan, size_t nplan, int64_t *sizes, size_t n, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "sizes": "sizes.ptr", "n": "sizes.n", "nthreads": "nthreads"}},
            ],
        },
        {
            "py_sig": "csr(plan: buffer, indptr: buffer, indices: buffer, data: buffer, nthreads: int) -> int",
            "doc": "rows = data",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_csr(const int64_t *plan, size_t nplan, int64_t *indptr, size_t np, int32_t *indices, size_t ni, uint32_t *data, size_t nd, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "indptr": "indptr.ptr", "np": "indptr.n", "indices": "indices.ptr", "ni": "indices.n", "data": "data.ptr", "nd": "data.n", "nthreads": "nthreads"}},
            ],
        },
        {
            "py_sig": "csc(plan: buffer, indptr: buffer, indices: buffer, data: buffer, nthreads: int) -> int",
            "doc": "columns = voxels",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_csc(const int64_t *plan, size_t nplan, int64_t *indptr, size_t np, int32_t *indices, size_t ni, uint32_t *data, size_t nd, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "indptr": "indptr.ptr", "np": "indptr.n", "indices": "indices.ptr", "ni": "indices.n", "data": "data.ptr", "nd": "data.n", "nthreads": "nthreads"}},
            ],
        },
        {
            "py_sig": "powder_plan_len(npix: int, len: buffer) -> int",
            "doc": "int64 words of a powder plan",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_powder_plan_len(int npix, int64_t *len, size_t nlen) -> int",
                 "map": {"npix": "npix", "len": "len.ptr", "nlen": "len.n"}},
            ],
        },
        {
            "py_sig": "powder_plan(plan: buffer, corners: buffer, centres: buffer, active: buffer, npix: int, x0: float, dx: float, nbins: int, kind: int, G: int, GC: int, W: int, nthreads: int) -> int",
            "doc": "fill a powder plan; empty corners / centres / active = none",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_powder_plan(int64_t *plan, size_t nplan, const float *corners, size_t nco, const float *centres, size_t nce, const uint8_t *active, size_t nac, int npix, double x0, double dx, int nbins, int kind, int G, int GC, int W, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "corners": "corners.ptr", "nco": "corners.n", "centres": "centres.ptr", "nce": "centres.n", "active": "active.ptr", "nac": "active.n", "npix": "npix", "x0": "x0", "dx": "dx", "nbins": "nbins", "kind": "kind", "G": "G", "GC": "GC", "W": "W", "nthreads": "nthreads"}},
            ],
        },
        {
            "py_sig": "powder_sizes(plan: buffer, sizes: buffer, nthreads: int) -> int",
            "doc": "entries and bytes per layout",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_powder_sizes(const int64_t *plan, size_t nplan, int64_t *sizes, size_t n, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "sizes": "sizes.ptr", "n": "sizes.n", "nthreads": "nthreads"}},
            ],
        },
        {
            "py_sig": "powder_csc_int(plan: buffer, indptr: buffer, indices: buffer, data: buffer, nthreads: int) -> int",
            "doc": "csc-int",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_powder_csc_int(const int64_t *plan, size_t nplan, uint32_t *indptr, size_t np, uint32_t *indices, size_t ni, uint32_t *data, size_t nd, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "indptr": "indptr.ptr", "np": "indptr.n", "indices": "indices.ptr", "ni": "indices.n", "data": "data.ptr", "nd": "data.n", "nthreads": "nthreads"}},
            ],
        },
        {
            "py_sig": "powder_csc_run16(plan: buffer, indptr: buffer, indices: buffer, data: buffer, nthreads: int) -> int",
            "doc": "csc-run-int16",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_powder_csc_run16(const int64_t *plan, size_t nplan, uint32_t *indptr, size_t np, uint32_t *indices, size_t ni, uint16_t *data, size_t nd, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "indptr": "indptr.ptr", "np": "indptr.n", "indices": "indices.ptr", "ni": "indices.n", "data": "data.ptr", "nd": "data.n", "nthreads": "nthreads"}},
            ],
        },
        {
            "py_sig": "powder_csc_nosplit(plan: buffer, indices: buffer, nthreads: int) -> int",
            "doc": "csc-nosplit-int",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_powder_csc_nosplit(const int64_t *plan, size_t nplan, uint32_t *indices, size_t ni, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "indices": "indices.ptr", "ni": "indices.n", "nthreads": "nthreads"}},
            ],
        },
        {
            "py_sig": "powder_csr(plan: buffer, indptr: buffer, indices: buffer, data: buffer, nthreads: int) -> int",
            "doc": "rows = bins",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_powder_csr(const int64_t *plan, size_t nplan, int64_t *indptr, size_t np, int32_t *indices, size_t ni, uint32_t *data, size_t nd, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "indptr": "indptr.ptr", "np": "indptr.n", "indices": "indices.ptr", "ni": "indices.n", "data": "data.ptr", "nd": "data.n", "nthreads": "nthreads"}},
            ],
        },
        {
            "py_sig": "powder_lost(plan: buffer, lost: buffer, nthreads: int) -> int",
            "doc": "weight outside the bins per pixel",
            "gil_release": True,
            "c_overloads": [
                {"sig": "csp_powder_lost(const int64_t *plan, size_t nplan, int64_t *lost, size_t n, int nthreads) -> int",
                 "map": {"plan": "plan.ptr", "nplan": "plan.n", "lost": "lost.ptr", "n": "lost.n", "nthreads": "nthreads"}},
            ],
        },
    ],
}
C2PY_END */
