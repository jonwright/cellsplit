/*
 * Stored sparse products for the cs_tomo2d_csr / csc exports.
 * Forward y = A x uses CSR (rows = data rows); back x = A^T y uses CSC
 * (columns = voxels). Both are the same gather loop: out[i] = sum over the
 * stored entries of line i of w * in[index]. One writer per output, int64
 * integer sums (exact, so independent of nthreads and of summation order).
 * Weights uint32 or uint16, indices int32, indptr int64, inputs int32.
 * No range check: the caller keeps |in| within cs_tomo2d_bounds.
 */
#include <stdint.h>
#include <stddef.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define DEFINE_SPMV(NAME, WT) \
static inline int64_t NAME##_line(const int32_t *ix, const WT *w, int64_t n, const int32_t *in) \
{ \
    int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0, k = 0; \
    for (; k + 4 <= n; k += 4) { \
        a0 += (int64_t)(w[k]) * in[ix[k]]; \
        a1 += (int64_t)(w[k + 1]) * in[ix[k + 1]]; \
        a2 += (int64_t)(w[k + 2]) * in[ix[k + 2]]; \
        a3 += (int64_t)(w[k + 3]) * in[ix[k + 3]]; \
    } \
    for (; k < n; k++) a0 += (int64_t)(w[k]) * in[ix[k]]; \
    return (a0 + a1) + (a2 + a3); \
} \
int NAME(int64_t nline, const int64_t *indptr, const int32_t *indices, const WT *data, \
         const int32_t *in, int64_t *out, int nthreads) \
{ \
    int64_t i; \
    if (nline < 0 || !indptr || !indices || !data || !in || !out) return -1; \
    _Pragma("omp parallel for num_threads(nthreads > 0 ? nthreads : omp_get_max_threads()) schedule(static, 256)") \
    for (i = 0; i < nline; i++) { \
        int64_t b = indptr[i], e = indptr[i + 1]; \
        if (i + 8 < nline) __builtin_prefetch(indices + indptr[i + 8]); \
        out[i] = NAME##_line(indices + b, data + b, e - b, in); \
    } \
    return 0; \
}

/* out[nline] = M in, M given as (indptr[nline+1], indices, data); CSR -> forward, CSC -> back */
DEFINE_SPMV(cs_spmv_u32, uint32_t)
DEFINE_SPMV(cs_spmv_u16, uint16_t)
