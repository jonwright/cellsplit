/*
 * cellsplit/powder1d.h -- 1D powder integration matrices, fixed point.
 * The weights are specified bit for bit by oracle/fixed_powder1d.py.
 *
 * Output layouts are those read by bslz4_to_sparse (src/pipeline/pipeline.h,
 * bslz4_mat_csc: data, uint32 indices, uint32 indptr; one column per pixel):
 *   csc-int          indices[k] = bin of entry k, data uint32 weights
 *   csc-run-int16    indices[p] = first bin of pixel p, data uint16 weights of
 *                    the consecutive bins first .. last (zeros inside a run kept)
 *   csc-nosplit-int  one bin per pixel, weight 1: indices[p] = bin, no data
 * and CSR (rows = bins) with uint32 weights, for row-wise use.
 * uint32 indptr: nnz < 2^32, else CS_ERR_SPACE.
 *
 * C89-shaped calls; the caller allocates every buffer; 0 or CS_ERR_*.
 * Pixels: corners[npix][4][2] = (x, chi) float32, pyFAI's corner array and
 * order; centres[npix] (x only) for NOSPLIT. active[npix] (uint8, NULL = all):
 * zero = the pixel is not used (note: the opposite of pyFAI's mask).
 * Bins: regular, bin k = [x0 + k dx, x0 + (k+1) dx), k < nbins.
 */
#ifndef CELLSPLIT_POWDER1D_H
#define CELLSPLIT_POWDER1D_H

#include <stddef.h>
#include <stdint.h>
#include "cellsplit/tomo2d.h"     /* CS_ERR_* */

#define CS_SPLIT 0
#define CS_NOSPLIT 1

#ifdef __cplusplus
extern "C" {
#endif

size_t cs_powder1d_plan_len(int npix);

/* G: bits of x per bin; GC: bits of the pixel's own chi range; W: weight bits.
 * 8 <= G <= 30, 8 <= GC <= 30, 8 <= W <= 30. NOSPLIT ignores corners and GC. */
int cs_powder1d_plan(int64_t *plan, size_t plan_len,
                     const float *corners, const float *centres, const uint8_t *active,
                     int npix, double x0, double dx, int nbins,
                     int kind, int G, int GC, int W, int nthreads);

/* shape[6] = npix, nbins, kind, G, GC, W of a plan. */
int cs_powder1d_shape(const int64_t *plan, int64_t *shape);

/* sizes[0] nnz (csc-int / CSR entries), sizes[1] run entries (csc-run-int16 data
 * length), sizes[2] bytes csc-int = 8 nnz + 4 (npix + 1), sizes[3] bytes
 * csc-run-int16 = 2 runs + 4 npix + 4 (npix + 1) (-1 if W > 15), sizes[4]
 * bytes csc-nosplit-int = 4 npix. */
int cs_powder1d_sizes(const int64_t *plan, int64_t *sizes, int nthreads);

int cs_powder1d_csc_int(const int64_t *plan, uint32_t *indptr, uint32_t *indices, uint32_t *data,
                        int64_t nnz, int nthreads);
/* W <= 15 (weights fit uint16), else CS_ERR_ARG. Pixels with no weight in
 * range have an empty run (indptr[p] == indptr[p+1]) and indices[p] = 0. */
int cs_powder1d_csc_run16(const int64_t *plan, uint32_t *indptr, uint32_t *indices, uint16_t *data,
                          int64_t nruns, int nthreads);
/* NOSPLIT plans only: indices[p] = bin, or nbins if out of range or inactive. */
int cs_powder1d_csc_nosplit(const int64_t *plan, uint32_t *indices, int nthreads);
int cs_powder1d_csr(const int64_t *plan, int64_t *indptr, int32_t *indices, uint32_t *data,
                    int64_t nnz, int nthreads);

/* lost[p] = 2^W - sum of pixel p's weights in [0, nbins) (0 if inactive). */
int cs_powder1d_lost(const int64_t *plan, int64_t *lost, int nthreads);

#ifdef __cplusplus
}
#endif
#endif
