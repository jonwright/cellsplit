/*
 * cellsplit/tomo2d.h -- 2D parallel-beam projection of square voxels,
 * fixed point. The weights are specified, bit for bit, by
 * oracle/fixed_tomo2d.py; read its docstring first.
 *
 * Calls are C89 in shape (plain pointers, ints, size_t; the caller allocates
 * every buffer) so that they can be wrapped by c2py23 later. The plan is an
 * int64 buffer the caller allocates (size from cs_tomo2d_plan_len) and the
 * plan functions fill; its layout is private to the implementation.
 *
 * Volume: n0 rows x n1 cols, voxel size 1, centred on 0 (ASTRA default),
 *   voxel v = r * n1 + c. mask (uint8, n0 * n1, NULL = all) selects the
 *   voxels that take part; the others have no weight anywhere.
 * Data: rows of the matrix.
 *   grid:   nangle x ndet, row = a * ndet + d (ASTRA 'parallel')
 *   frames: nframe, row = j, one bin centred on dty[j] (ASTRA 'parallel_vec')
 * Kinds: CS_STRIP, CS_LINE, CS_NEAREST, CS_JOSEPH (linear interpolation, as
 *   ASTRA 'linear' and the texture projectors of ASTRA CUDA and nabu).
 * G, W: fixed point bits of positions and weights: 8 <= G, 8 <= W <= 30,
 *   G + W <= 56. A weight is < 2^(W+1) (a chord can reach sqrt(2) 2^W).
 *
 * Operators are exact integer sums: forward y = A x, back x = A^T y.
 * Inputs must satisfy |value| <= the bound from cs_tomo2d_bounds, so the
 * int64 sums cannot overflow; larger values give CS_ERR_RANGE and no output.
 * Results do not depend on nthreads (0 = implementation default).
 *
 * Libraries: libcellsplit.so (CPU: AVX-512, AVX2 or portable code chosen at run
 * time, src/cpu/dispatch.c) and libcellsplit_cuda.so (forward and back on the
 * GPU). Both export these calls, the plan has the same bits in both, so a plan
 * made by one may be used by the other, and the results are identical.
 *
 * Return value: 0 or a negative CS_ERR_* code.
 */
#ifndef CELLSPLIT_TOMO2D_H
#define CELLSPLIT_TOMO2D_H

#include <stddef.h>
#include <stdint.h>

#define CS_STRIP 0
#define CS_LINE 1
#define CS_NEAREST 2
#define CS_JOSEPH 3
#define CS_STRIP_FAST 4   /* 'fast' family v2: per-angle piecewise quadratic of
                             the in-bin offset, int32 evaluation
                             (oracle/fast_tomo2d.py); requires W <= 14 and G <= 32
                             (its tables use the fixed-24 phi), else CS_ERR_ARG */

#define CS_ERR_ARG (-1)       /* bad size, kind, G, W, NULL pointer */
#define CS_ERR_SPACE (-2)     /* plan or output buffer too small */
#define CS_ERR_RANGE (-3)     /* input value above the bound */
#define CS_ERR_UNSUPPORTED (-4) /* valid, but not supported by this build
                                 (e.g. a GPU path's 32-bit position limits);
                                 never silently run elsewhere */
#define CS_ERR_DEVICE (-5)    /* no usable GPU, or the CUDA runtime reported an error;
                                 the output is not valid */

#define CS_VERSION 100        /* 100 * major + minor of this API (1.00) */

/* values of cs_isa */
#define CS_ISA_SCALAR 0
#define CS_ISA_AVX2 1
#define CS_ISA_AVX512 2       /* F, BW, VL, DQ and VNNI */
#define CS_ISA_CUDA 100

#ifdef __cplusplus
extern "C" {
#endif

/* CS_VERSION of the library (compare with the header's). */
int cs_version(void);

/* The code forward and back run on: CS_ISA_*. CPU library: the best the CPU
 * has, or what the environment variable CELLSPLIT_ISA (scalar, avx2, avx512;
 * read at every call) asks for: CS_ERR_UNSUPPORTED if this CPU or build does
 * not have it, CS_ERR_ARG if the name is unknown, and forward / back then
 * return the same code. CUDA library: CS_ISA_CUDA, or CS_ERR_DEVICE without a GPU. */
int cs_isa(void);

/* Number of int64 needed for a plan. nangle = number of distinct angles
 * (grid) or nframe (frames); nrow = rows of the matrix. */
size_t cs_tomo2d_plan_len(int n0, int n1, int nangle, int nrow);

/* ASTRA 'parallel': theta[nangle] in radians, ndet bins of det_width,
 * centred on 0. Angles are converted with llround(cos(theta) 2^(G-1)). */
int cs_tomo2d_plan_grid(int64_t *plan, size_t plan_len,
                        int n0, int n1, const uint8_t *mask,
                        const double *theta, int nangle,
                        int ndet, double det_width,
                        int kind, int G, int W);

/* One frame per row: theta[j], strip of width centred on dty[j]. */
int cs_tomo2d_plan_frames(int64_t *plan, size_t plan_len,
                          int n0, int n1, const uint8_t *mask,
                          const double *theta, const double *dty, int nframe,
                          double width, int kind, int G, int W);

/* As above with the angles given exactly as integers Cq[j], Sq[j]
 * (cos, sin times 2^(G-1)), so that no libm call is involved. */
int cs_tomo2d_plan_frames_q(int64_t *plan, size_t plan_len,
                            int n0, int n1, const uint8_t *mask,
                            const int64_t *Cq, const int64_t *Sq, const double *dty, int nframe,
                            double width, int kind, int G, int W);

/* shape[8] = n0, n1, nrow, nangle, ndet, kind, G, W of a plan (ndet = 1 for frames). */
int cs_tomo2d_shape(const int64_t *plan, int64_t *shape);

/* bounds[0]: max |x| for forward = 2^(62-W) / nactive - 1 (nactive = voxels
 * in the mask, at least 1), bounds[1]: max |y| for back = 2^(62-W) / nrow - 1;
 * each clamped to INT32_MAX (inputs are int32).
 * (oracle.bound). Conservative on purpose: simple and checkable. */
int cs_tomo2d_bounds(const int64_t *plan, int64_t *bounds);

/* y[nrow] = A x, x[n0 * n1] (masked-out voxels ignored, not range-checked). */
int cs_tomo2d_forward(const int64_t *plan, const int32_t *x, int64_t *y, int nthreads);

/* x[n0 * n1] = A^T y, y[nrow] (masked-out voxels get 0). */
int cs_tomo2d_back(const int64_t *plan, const int32_t *y, int64_t *x, int nthreads);

/* Masked operators: one plan (the whole geometry), many masks per call (e.g.
 * one grain and its sinogram in iterative EM). vmask[n0 * n1] (uint8, NULL =
 * all) restricts the voxels further than the plan's mask (both must be
 * nonzero); dmask[nrow] (uint8, NULL = all) selects the data rows.
 *   forward: y[i] = dmask[i] ? sum over voxels v in both masks of A_iv x_v : 0
 *   back:    x[v] = v in both masks ? sum over rows i with dmask[i] of A_iv y_i : 0
 * Values outside the masks are ignored and not range-checked; the bounds of
 * cs_tomo2d_bounds apply. Results equal the plain operators with the inputs
 * and outputs outside the masks set to 0; implementations should skip the
 * work outside the masks (e.g. the voxel mask's bounding box, unselected rows). */
int cs_tomo2d_forward_masked(const int64_t *plan, const int32_t *x, const uint8_t *vmask,
                             const uint8_t *dmask, int64_t *y, int nthreads);
int cs_tomo2d_back_masked(const int64_t *plan, const int32_t *y, const uint8_t *vmask,
                          const uint8_t *dmask, int64_t *x, int nthreads);

/* Weight lost per voxel (CS_STRIP grid plans only; CS_ERR_ARG otherwise;
 * 0 for masked-out voxels): sum over angles of 2^W minus the voxel's strip
 * weight on the detector (grid plans; CS_ERR_ARG for frames plans). */
int cs_tomo2d_lost(const int64_t *plan, int64_t *lost, int nthreads);

/* Sparse matrix, rows = data rows, columns = voxels. Zero weights are not
 * stored; columns ascend within a row (CSR) and rows ascend within a column
 * (CSC). First call *_nnz, then allocate. */
int cs_tomo2d_nnz(const int64_t *plan, int64_t *nnz, int nthreads);
int cs_tomo2d_csr(const int64_t *plan, int64_t *indptr, int32_t *indices, uint32_t *data,
                  int64_t nnz, int nthreads);
int cs_tomo2d_csc(const int64_t *plan, int64_t *indptr, int32_t *indices, uint32_t *data,
                  int64_t nnz, int nthreads);

/* Sizes, for memory planning before any build (exact; one counting pass).
 * sizes[0] nnz        nonzero weights
 * sizes[1] nruns      runs: maximal sets of consecutive voxel indices within a
 *                     CSR row (row-major voxel order), over all rows
 * sizes[2] bytes of CSR with uint32 weights: 8 nnz + 8 (nrow + 1)
 * sizes[3] bytes of CSR with uint16 weights (W <= 15, else -1): 6 nnz + 8 (nrow + 1)
 * sizes[4] bytes of runs with uint16 weights (W <= 15, else -1):
 *          2 nnz + 6 nruns + 8 (nrow + 1)   (int32 start + uint16 length per run;
 *          a run longer than 65535 counts as several)
 * Compressed sizes are not predicted; bench/compress_matrix.py measures them. */
int cs_tomo2d_sizes(const int64_t *plan, int64_t *sizes, int nthreads);

#ifdef __cplusplus
}
#endif
#endif
