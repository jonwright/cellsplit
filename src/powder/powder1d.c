/* 1D powder integration matrices, fixed point; bit-exact to oracle/fixed_powder1d.py.
 * Plan (int64): 8 header words, then 5 words per pixel: X0 X1 X2 X3 S1
 * (X = positions in 2^-G bin units; for NOSPLIT X0 = centre; S1 = -1: pixel not used).
 * The triangle reciprocals are recomputed from X in each pass (6 divisions per pixel). */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include "cellsplit/powder1d.h"

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#define HDR 8
#define PW 5
#define MAGIC 0x31445057LL
#define XMAX (1LL << 61)

typedef struct { int64_t npix, nbins; int kind, G, GC, W; } hdr_t;

typedef struct { int64_t X0, X1, X2, R01, R02, R12; } tri_t;

size_t cs_powder1d_plan_len(int npix) { return npix < 0 ? 0 : (size_t)HDR + (size_t)PW * (size_t)npix; }

static int nthr(int n)
{
#ifdef _OPENMP
    return n > 0 ? n : omp_get_max_threads();
#else
    (void)n; return 1;
#endif
}

static int64_t rnd(double v) { return (int64_t)llround(v); }

static int to_x(double x, double x0, double dx, int G, int64_t *X)
{
    double v = (x - x0) / dx * (double)(1LL << G);
    if (!(fabs(v) < (double)XMAX)) return 0;
    *X = rnd(v);
    return 1;
}

static void tri_init(tri_t *t, int64_t a, int64_t b, int64_t c, int W, int K)
{
    int64_t s, one = (int64_t)1 << (W + K);
    if (a > b) { s = a; a = b; b = s; }
    if (b > c) { s = b; b = c; c = s; }
    if (a > b) { s = a; a = b; b = s; }
    t->X0 = a; t->X1 = b; t->X2 = c;
    t->R01 = b > a ? one / (b - a) : 0;
    t->R02 = c > a ? one / (c - a) : 0;
    t->R12 = c > b ? one / (c - b) : 0;
}

static int64_t tri_phi(const tri_t *t, int64_t e, int W, int K)
{
    int64_t r1, r2;
    if (e <= t->X0) return 0;
    if (e >= t->X2) return (int64_t)1 << W;
    if (e <= t->X1) {
        r1 = ((e - t->X0) * t->R01) >> K;
        r2 = ((e - t->X0) * t->R02) >> K;
        return (r1 * r2) >> W;
    }
    r1 = ((t->X2 - e) * t->R02) >> K;
    r2 = ((t->X2 - e) * t->R12) >> K;
    return ((int64_t)1 << W) - ((r1 * r2) >> W);
}

static int get_hdr(const int64_t *plan, hdr_t *h)
{
    if (!plan || plan[0] != MAGIC) return CS_ERR_ARG;
    h->npix = plan[1]; h->nbins = plan[2]; h->kind = (int)plan[3];
    h->G = (int)plan[4]; h->GC = (int)plan[5]; h->W = (int)plan[6];
    return 0;
}

/* The nonzero weights of one pixel in [0, nbins).
 * ob, ow (may be NULL): bins, weights written at [0..n); dense (run mode): ow is
 * written for every bin first..last, zeros kept, ob unused.
 * Returns n; *first, *last = first and last nonzero bin (n == 0: first = 0, last = -1);
 * *sum = sum of the weights. */
static int64_t walk(const hdr_t *h, const int64_t *r, uint32_t *ob, uint32_t *ow, uint16_t *run,
                    int64_t *first, int64_t *last, int64_t *sum)
{
    int64_t n = 0, k, ks, ke, prev, cur, w, e, f = 0, l = -1, s = 0;
    int G = h->G, W = h->W, K = h->G + 2;
    tri_t t1, t2;
    int64_t S1 = r[4], S2 = ((int64_t)1 << W) - S1;
    if (S1 < 0) goto done;
    if (h->kind == CS_NOSPLIT) {
        k = r[0] >> G;
        if (k >= 0 && k < h->nbins) {
            if (ob) ob[0] = (uint32_t)k;
            if (ow) ow[0] = (uint32_t)((int64_t)1 << W);
            if (run) run[0] = (uint16_t)((int64_t)1 << W);
            n = 1; f = l = k; s = (int64_t)1 << W;
        }
        goto done;
    }
    {
        int64_t lo = r[0], hi = r[0];
        for (k = 1; k < 4; k++) { if (r[k] < lo) lo = r[k]; if (r[k] > hi) hi = r[k]; }
        ks = lo >> G; ke = hi >> G;
        if (ks < 0) ks = 0;
        if (ke > h->nbins - 1) ke = h->nbins - 1;
        if (ks > ke) goto done;
        tri_init(&t1, r[0], r[1], r[2], W, K);
        tri_init(&t2, r[0], r[2], r[3], W, K);
        e = ks << G;
        prev = (S1 * tri_phi(&t1, e, W, K) + S2 * tri_phi(&t2, e, W, K)) >> W;
        for (k = ks; k <= ke; k++) {
            e = (k + 1) << G;
            cur = (S1 * tri_phi(&t1, e, W, K) + S2 * tri_phi(&t2, e, W, K)) >> W;
            w = cur - prev; prev = cur;
            if (w) {
                if (n == 0) f = k;
                if (run) {
                    int64_t j;
                    for (j = n ? l + 1 : k; j < k; j++) run[j - f] = 0;
                    run[k - f] = (uint16_t)w;
                }
                if (ob) ob[n] = (uint32_t)k;
                if (ow) ow[n] = (uint32_t)w;
                l = k; n++; s += w;
            }
        }
        if (n == 0) { f = 0; l = -1; }
    }
done:
    *first = f; *last = l; *sum = s;
    return n;
}

int cs_powder1d_plan(int64_t *plan, size_t plan_len,
                     const float *corners, const float *centres, const uint8_t *active,
                     int npix, double x0, double dx, int nbins,
                     int kind, int G, int GC, int W, int nthreads)
{
    int nt = nthr(nthreads);
    int64_t i, bad = 0;
    if (!plan || npix < 0 || nbins < 0 || (kind != CS_SPLIT && kind != CS_NOSPLIT) ||
        G < 8 || G > 30 || GC < 8 || GC > 30 || W < 8 || W > 30 || !(dx > 0) || !isfinite(x0))
        return CS_ERR_ARG;
    if (kind == CS_SPLIT ? !corners : !centres) return CS_ERR_ARG;
    if (plan_len < cs_powder1d_plan_len(npix)) return CS_ERR_SPACE;
    plan[0] = MAGIC; plan[1] = npix; plan[2] = nbins; plan[3] = kind;
    plan[4] = G; plan[5] = GC; plan[6] = W; plan[7] = 0;
#pragma omp parallel for num_threads(nt) reduction(|:bad) schedule(static)
    for (i = 0; i < npix; i++) {
        int64_t *r = plan + HDR + PW * i;
        int64_t X[4], Y[4];
        int j;
        if (active && !active[i]) { r[0] = r[1] = r[2] = r[3] = 0; r[4] = -1; continue; }
        if (kind == CS_NOSPLIT) {
            if (!to_x((double)centres[i], x0, dx, G, &X[0])) { bad = 1; continue; }
            r[0] = X[0]; r[1] = r[2] = r[3] = 0; r[4] = 0;
            continue;
        } else {
            const float *c = corners + 8 * i;
            double d[4], c0 = (double)c[1], span = 0, tp = 2 * M_PI;
            int E = 0, ok = 1;
            for (j = 0; j < 4; j++) {
                double v = (double)c[2 * j + 1];
                if (!isfinite(v)) { ok = 0; break; }
                while (v - c0 > tp / 2) v -= tp;
                while (c0 - v > tp / 2) v += tp;
                d[j] = v - c0;
                if (fabs(d[j]) > span) span = fabs(d[j]);
                if (!to_x((double)c[2 * j], x0, dx, G, &X[j])) ok = 0;
            }
            if (!ok) { bad = 1; continue; }
            if (span != 0) frexp(span, &E);
            for (j = 0; j < 4; j++) Y[j] = span == 0 ? 0 : rnd(ldexp(d[j], GC - E));
            {
                __int128 a1, a2, s1, tot;
                a1 = (__int128)(X[1] - X[0]) * (Y[2] - Y[0]) - (__int128)(X[2] - X[0]) * (Y[1] - Y[0]);
                a2 = (__int128)(X[2] - X[0]) * (Y[3] - Y[0]) - (__int128)(X[3] - X[0]) * (Y[2] - Y[0]);
                if (a1 < 0) a1 = -a1;
                if (a2 < 0) a2 = -a2;
                tot = a1 + a2;
                if (tot == 0) s1 = (__int128)1 << (W - 1);
                else s1 = (((a1 << W) + tot / 2) / tot);
                for (j = 0; j < 4; j++) r[j] = X[j];
                r[4] = (int64_t)s1;
            }
        }
    }
    return bad ? CS_ERR_RANGE : 0;
}

int cs_powder1d_shape(const int64_t *plan, int64_t *shape)
{
    int i;
    if (!plan || plan[0] != MAGIC || !shape) return CS_ERR_ARG;
    for (i = 0; i < 6; i++) shape[i] = plan[1 + i];
    return 0;
}

/* counts per pixel into cnt (uint32); first bin to first (may be NULL); runs: count the run length */
static int count_pass(const hdr_t *h, const int64_t *plan, uint32_t *cnt, uint32_t *first, int run, int nt)
{
    int64_t p, np = h->npix;
#pragma omp parallel for num_threads(nt) schedule(static)
    for (p = 0; p < np; p++) {
        int64_t f, l, s, n = walk(h, plan + HDR + PW * p, NULL, NULL, NULL, &f, &l, &s);
        cnt[p] = (uint32_t)(run ? (n ? l - f + 1 : 0) : n);
        if (first) first[p] = (uint32_t)f;
    }
    return 0;
}

/* in-place exclusive prefix: cnt[0..np) -> indptr[0..np]; returns total or -1 if >= 2^32 */
static int64_t prefix(uint32_t *ip, int64_t np)
{
    int64_t p, tot = 0, c;
    for (p = 0; p < np; p++) {
        c = ip[p]; ip[p] = (uint32_t)tot; tot += c;
        if (tot >= ((int64_t)1 << 32)) return -1;
    }
    ip[np] = (uint32_t)tot;
    return tot;
}

int cs_powder1d_sizes(const int64_t *plan, int64_t *sizes, int nthreads)
{
    hdr_t h;
    int64_t p, nnz = 0, runs = 0, np;
    int rc = get_hdr(plan, &h), nt = nthr(nthreads);
    if (rc) return rc;
    if (!sizes) return CS_ERR_ARG;
    np = h.npix;
#pragma omp parallel for num_threads(nt) schedule(static) reduction(+:nnz,runs)
    for (p = 0; p < np; p++) {
        int64_t f, l, s, n = walk(&h, plan + HDR + PW * p, NULL, NULL, NULL, &f, &l, &s);
        nnz += n;
        runs += n ? l - f + 1 : 0;
    }
    sizes[0] = nnz; sizes[1] = runs;
    sizes[2] = 8 * nnz + 4 * (np + 1);
    sizes[3] = h.W <= 15 ? 2 * runs + 4 * np + 4 * (np + 1) : -1;
    sizes[4] = 4 * np;
    return 0;
}

int cs_powder1d_csc_int(const int64_t *plan, uint32_t *indptr, uint32_t *indices, uint32_t *data,
                        int64_t nnz, int nthreads)
{
    hdr_t h;
    int64_t p, tot;
    int rc = get_hdr(plan, &h), nt = nthr(nthreads);
    if (rc) return rc;
    if (!indptr || (nnz > 0 && (!indices || !data))) return CS_ERR_ARG;
    count_pass(&h, plan, indptr, NULL, 0, nt);
    tot = prefix(indptr, h.npix);
    if (tot < 0 || tot > nnz) return CS_ERR_SPACE;
#pragma omp parallel for num_threads(nt) schedule(static)
    for (p = 0; p < h.npix; p++) {
        int64_t f, l, s;
        walk(&h, plan + HDR + PW * p, indices + indptr[p], data + indptr[p], NULL, &f, &l, &s);
    }
    return 0;
}

int cs_powder1d_csc_run16(const int64_t *plan, uint32_t *indptr, uint32_t *indices, uint16_t *data,
                          int64_t nruns, int nthreads)
{
    hdr_t h;
    int64_t p, tot;
    int rc = get_hdr(plan, &h), nt = nthr(nthreads);
    if (rc) return rc;
    if (h.W > 15) return CS_ERR_ARG;
    if (!indptr || !indices || (nruns > 0 && !data)) return CS_ERR_ARG;
    count_pass(&h, plan, indptr, indices, 1, nt);
    tot = prefix(indptr, h.npix);
    if (tot < 0 || tot > nruns) return CS_ERR_SPACE;
#pragma omp parallel for num_threads(nt) schedule(static)
    for (p = 0; p < h.npix; p++) {
        int64_t f, l, s;
        walk(&h, plan + HDR + PW * p, NULL, NULL, data + indptr[p], &f, &l, &s);
    }
    return 0;
}

int cs_powder1d_csc_nosplit(const int64_t *plan, uint32_t *indices, int nthreads)
{
    hdr_t h;
    int64_t p;
    int rc = get_hdr(plan, &h), nt = nthr(nthreads);
    if (rc) return rc;
    if (h.kind != CS_NOSPLIT) return CS_ERR_ARG;
    if (!indices) return CS_ERR_ARG;
#pragma omp parallel for num_threads(nt) schedule(static)
    for (p = 0; p < h.npix; p++) {
        int64_t f, l, s, n = walk(&h, plan + HDR + PW * p, NULL, NULL, NULL, &f, &l, &s);
        indices[p] = n ? (uint32_t)f : (uint32_t)h.nbins;
    }
    return 0;
}

int cs_powder1d_lost(const int64_t *plan, int64_t *lost, int nthreads)
{
    hdr_t h;
    int64_t p;
    int rc = get_hdr(plan, &h), nt = nthr(nthreads);
    if (rc) return rc;
    if (!lost) return CS_ERR_ARG;
#pragma omp parallel for num_threads(nt) schedule(static)
    for (p = 0; p < h.npix; p++) {
        const int64_t *r = plan + HDR + PW * p;
        int64_t f, l, s;
        walk(&h, r, NULL, NULL, NULL, &f, &l, &s);
        lost[p] = r[4] < 0 ? 0 : ((int64_t)1 << h.W) - s;
    }
    return 0;
}

int cs_powder1d_csr(const int64_t *plan, int64_t *indptr, int32_t *indices, uint32_t *data,
                    int64_t nnz, int nthreads)
{
    hdr_t h;
    int64_t p, k, b, tot = 0, np, nb, *hist = NULL;
    uint32_t *cip = NULL, *cix = NULL, *cdt = NULL;
    int rc = get_hdr(plan, &h), nt = nthr(nthreads);
    if (rc) return rc;
    if (!indptr || (nnz > 0 && (!indices || !data))) return CS_ERR_ARG;
    np = h.npix; nb = h.nbins;
    cip = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)(np + 1));
    if (!cip) return CS_ERR_ARG;
    count_pass(&h, plan, cip, NULL, 0, nt);
    tot = prefix(cip, np);
    if (tot < 0 || tot > nnz) { free(cip); return CS_ERR_SPACE; }
    cix = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)(tot + 1));
    cdt = (uint32_t *)malloc(sizeof(uint32_t) * (size_t)(tot + 1));
    hist = (int64_t *)calloc((size_t)nt * (size_t)(nb + 1), sizeof(int64_t));
    if (!cix || !cdt || !hist) { free(cip); free(cix); free(cdt); free(hist); return CS_ERR_ARG; }
#pragma omp parallel for num_threads(nt) schedule(static)
    for (p = 0; p < np; p++) {
        int64_t f, l, s;
        walk(&h, plan + HDR + PW * p, cix + cip[p], cdt + cip[p], NULL, &f, &l, &s);
    }
    /* block b = pixels [b np / nt, (b+1) np / nt): histogram of bins */
#pragma omp parallel for num_threads(nt) schedule(static)
    for (b = 0; b < nt; b++) {
        int64_t q, j, *hb = hist + b * (nb + 1);
        for (q = b * np / nt; q < (b + 1) * np / nt; q++)
            for (j = cip[q]; j < cip[q + 1]; j++) hb[cix[j]]++;
    }
    tot = 0;
    for (k = 0; k < nb; k++) {
        indptr[k] = tot;
        for (b = 0; b < nt; b++) { int64_t c = hist[b * (nb + 1) + k]; hist[b * (nb + 1) + k] = tot; tot += c; }
    }
    indptr[nb] = tot;
#pragma omp parallel for num_threads(nt) schedule(static)
    for (b = 0; b < nt; b++) {
        int64_t q, j, *hb = hist + b * (nb + 1);
        for (q = b * np / nt; q < (b + 1) * np / nt; q++)
            for (j = cip[q]; j < cip[q + 1]; j++) {
                int64_t o = hb[cix[j]]++;
                indices[o] = (int32_t)q; data[o] = cdt[j];
            }
    }
    free(cip); free(cix); free(cdt); free(hist);
    return 0;
}
