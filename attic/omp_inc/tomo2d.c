/* Scalar reference implementation of cellsplit/tomo2d.h.
 * Weights follow oracle/fixed_tomo2d.py bit for bit. Integer arithmetic after
 * the plan is made; right shifts only on non-negative values. */
#include <math.h>
#include <string.h>
#include <limits.h>
#include "cellsplit/tomo2d.h"
#ifdef _OPENMP
#include <omp.h>
#endif

#define MAGIC 0x43533244LL
#define HDR 32
#define FSLOT 16

/* header words */
enum { H_MAGIC, H_N0, H_N1, H_KIND, H_G, H_W, H_GRID, H_NANGLE, H_NDET, H_NROW,
       H_NACTIVE, H_DW, H_OFFF, H_OFFM, H_LEN };
/* frame slot words */
enum { F_CQ, F_SQ, F_R, F_r, F_MN, F_MX, F_RMN, F_RMX, F_HMX, F_SPAN, F_E0 };

typedef struct {
    int n0, n1, kind, G, W, K, grid, nangle, ndet, nrow;
    int64_t nactive, DW;
    const int64_t *fr;
    const uint8_t *mask;
} P;

typedef struct {
    int64_t Cq, Sq, R, r, mn, mx, RMN, RMX, HMX, span, E0;
} Fr;

size_t cs_tomo2d_plan_len(int n0, int n1, int nangle, int nrow)
{
    size_t nv = (size_t)n0 * (size_t)n1;
    (void)nrow;
    return HDR + (size_t)FSLOT * (size_t)nangle + (nv + 7) / 8;
}

static int load(const int64_t *plan, P *p)
{
    if (plan == NULL || plan[H_MAGIC] != MAGIC) return CS_ERR_ARG;
    p->n0 = (int)plan[H_N0]; p->n1 = (int)plan[H_N1];
    p->kind = (int)plan[H_KIND]; p->G = (int)plan[H_G]; p->W = (int)plan[H_W];
    p->K = p->G + 2; p->grid = (int)plan[H_GRID]; p->nangle = (int)plan[H_NANGLE];
    p->ndet = (int)plan[H_NDET]; p->nrow = (int)plan[H_NROW];
    p->nactive = plan[H_NACTIVE]; p->DW = plan[H_DW];
    p->fr = plan + plan[H_OFFF];
    p->mask = (const uint8_t *)(plan + plan[H_OFFM]);
    return 0;
}

static void getfr(const P *p, int a, Fr *f)
{
    const int64_t *s = p->fr + (size_t)FSLOT * a;
    f->Cq = s[F_CQ]; f->Sq = s[F_SQ]; f->R = s[F_R]; f->r = s[F_r];
    f->mn = s[F_MN]; f->mx = s[F_MX]; f->RMN = s[F_RMN]; f->RMX = s[F_RMX];
    f->HMX = s[F_HMX]; f->span = s[F_SPAN]; f->E0 = s[F_E0];
}

static int check_args(int n0, int n1, const void *mask_unused, int kind, int G, int W)
{
    (void)mask_unused;
    if (n0 < 1 || n1 < 1 || kind < CS_STRIP || kind > CS_NEAREST) return CS_ERR_ARG;
    if (G < 8 || W < 8 || W > 30 || G + W > 56) return CS_ERR_ARG;
    return 0;
}

static int64_t floordiv(int64_t a, int64_t b) /* b > 0 */
{
    int64_t q = a / b;
    if (a % b < 0) q--;
    return q;
}

/* ---- kernels (oracle Frame.phi, chord, _chord2) ---- */

static int64_t phi_neg(const P *p, const Fr *f, int64_t u) /* u < 0 */
{
    int64_t v;
    if (u <= -f->R) return 0;
    v = u + f->R;
    if (u < -f->r) {
        int64_t q1 = (v * f->RMN) >> p->K;
        int64_t q2 = (v * f->RMX) >> p->K;
        return (q1 * q2) >> (p->W + 1);
    }
    return ((2 * v - f->mn) * f->RMX) >> (p->K + 1);
}

static int64_t phi(const P *p, const Fr *f, int64_t u)
{
    if (u == 0) return (int64_t)1 << (p->W - 1);
    if (u > 0) return ((int64_t)1 << p->W) - phi_neg(p, f, -u);
    return phi_neg(p, f, u);
}

static int64_t chord(const P *p, const Fr *f, int64_t u)
{
    if (u > 0) u = -u;
    if (u < -f->R) return 0;
    if (u == -f->R) return f->mn == 0 ? (f->HMX >> 1) : 0;
    if (u < -f->r) {
        int64_t q1 = ((u + f->R) * f->RMN) >> p->K;
        return (q1 * f->HMX) >> p->W;
    }
    return f->HMX;
}

static int64_t chord2(const P *p, const Fr *f, int64_t u2)
{
    int64_t R = 2 * f->R, r = 2 * f->r, u = u2 > 0 ? -u2 : u2;
    if (u < -R) return 0;
    if (u == -R) return f->mn == 0 ? (f->HMX >> 1) : 0;
    if (u < -r) {
        int64_t q1 = ((u + R) * f->RMN) >> (p->K + 1);
        return (q1 * f->HMX) >> p->W;
    }
    return f->HMX;
}

/* weight of the voxel at t to bin k (edges E0 + k DW, + DW) */
static int64_t weight(const P *p, const Fr *f, int64_t t, int64_t k)
{
    int64_t e0 = f->E0 + k * p->DW, e1 = e0 + p->DW, s;
    switch (p->kind) {
    case CS_STRIP:
        return phi(p, f, e1 - t) - phi(p, f, e0 - t);
    case CS_LINE:
        s = e0 + e1 - 2 * t;
        return (s % 2 == 0) ? chord(p, f, s / 2) : chord2(p, f, s);
    default:
        return (e0 <= t && t < e1) ? ((int64_t)1 << p->W) : 0;
    }
}

/* superset of the bins with a non-zero weight, clamped to [0, ndet) */
static void krange(const P *p, const Fr *f, int64_t t, int64_t *k0, int64_t *k1)
{
    int64_t a, b;
    if (!p->grid) { *k0 = 0; *k1 = 1; return; }
    if (p->kind == CS_NEAREST) {
        a = floordiv(t - f->E0, p->DW); b = a + 1;
    } else {
        a = floordiv(t - f->R - f->E0, p->DW); b = a + f->span + 1;
    }
    if (a < 0) a = 0;
    if (b > p->ndet) b = p->ndet;
    *k0 = a; *k1 = b;
}

/* ---- plan ---- */

static int make_plan(int64_t *plan, size_t plan_len, int n0, int n1, const uint8_t *mask,
                     const int64_t *Cq, const int64_t *Sq, const double *theta,
                     const double *dty, int nangle, int grid, int ndet, double width,
                     int kind, int G, int W)
{
    size_t nv, i, need;
    int64_t DW, E0 = 0, nactive = 0, one, nrow;
    int K = G + 2, a;
    uint8_t *m;
    int err = check_args(n0, n1, NULL, kind, G, W);
    if (err) return err;
    if (plan == NULL || nangle < 1 || !(width > 0.0) || (grid && ndet < 1)) return CS_ERR_ARG;
    if (!grid) ndet = 1;
    nrow = (int64_t)nangle * ndet;
    if (nrow > INT_MAX) return CS_ERR_ARG;
    nv = (size_t)n0 * (size_t)n1;
    need = cs_tomo2d_plan_len(n0, n1, nangle, (int)nrow);
    if (plan_len < need) return CS_ERR_SPACE;

    DW = llround(width * ldexp(1.0, G));
    if (DW < 1) return CS_ERR_ARG;
    if (grid) E0 = llround(-ndet * width / 2 * ldexp(1.0, G));
    one = (int64_t)1 << (W + K);

    memset(plan, 0, need * sizeof(int64_t));
    m = (uint8_t *)(plan + HDR + (size_t)FSLOT * nangle);
    for (i = 0; i < nv; i++) {
        m[i] = (mask == NULL || mask[i]) ? 1 : 0;
        nactive += m[i];
    }
    for (a = 0; a < nangle; a++) {
        int64_t *s = plan + HDR + (size_t)FSLOT * a;
        int64_t cq, sq, aa, bb;
        if (Cq != NULL) { cq = Cq[a]; sq = Sq[a]; }
        else {
            cq = llround(cos(theta[a]) * ldexp(1.0, G - 1));
            sq = llround(sin(theta[a]) * ldexp(1.0, G - 1));
        }
        aa = cq < 0 ? -cq : cq; bb = sq < 0 ? -sq : sq;
        s[F_CQ] = cq; s[F_SQ] = sq;
        s[F_R] = aa + bb; s[F_r] = aa > bb ? aa - bb : bb - aa;
        s[F_MN] = 2 * (aa < bb ? aa : bb); s[F_MX] = 2 * (aa > bb ? aa : bb);
        if (s[F_MX] == 0) return CS_ERR_ARG;
        s[F_RMN] = s[F_MN] ? one / s[F_MN] : 0;
        s[F_RMX] = one / s[F_MX];
        s[F_HMX] = ((int64_t)1 << (G + W)) / s[F_MX];
        s[F_SPAN] = 2 * s[F_R] / DW + 2;
        s[F_E0] = grid ? E0 : llround((dty[a] - width / 2) * ldexp(1.0, G));
    }
    plan[H_MAGIC] = MAGIC; plan[H_N0] = n0; plan[H_N1] = n1; plan[H_KIND] = kind;
    plan[H_G] = G; plan[H_W] = W; plan[H_GRID] = grid; plan[H_NANGLE] = nangle;
    plan[H_NDET] = ndet; plan[H_NROW] = nrow; plan[H_NACTIVE] = nactive; plan[H_DW] = DW;
    plan[H_OFFF] = HDR; plan[H_OFFM] = HDR + (int64_t)FSLOT * nangle; plan[H_LEN] = (int64_t)need;
    return 0;
}

int cs_tomo2d_plan_grid(int64_t *plan, size_t plan_len, int n0, int n1, const uint8_t *mask,
                        const double *theta, int nangle, int ndet, double det_width,
                        int kind, int G, int W)
{
    if (theta == NULL) return CS_ERR_ARG;
    return make_plan(plan, plan_len, n0, n1, mask, NULL, NULL, theta, NULL, nangle, 1,
                     ndet, det_width, kind, G, W);
}

int cs_tomo2d_plan_frames(int64_t *plan, size_t plan_len, int n0, int n1, const uint8_t *mask,
                          const double *theta, const double *dty, int nframe,
                          double width, int kind, int G, int W)
{
    if (theta == NULL || dty == NULL) return CS_ERR_ARG;
    return make_plan(plan, plan_len, n0, n1, mask, NULL, NULL, theta, dty, nframe, 0,
                     1, width, kind, G, W);
}

int cs_tomo2d_plan_frames_q(int64_t *plan, size_t plan_len, int n0, int n1, const uint8_t *mask,
                            const int64_t *Cq, const int64_t *Sq, const double *dty, int nframe,
                            double width, int kind, int G, int W)
{
    if (Cq == NULL || Sq == NULL || dty == NULL) return CS_ERR_ARG;
    return make_plan(plan, plan_len, n0, n1, mask, Cq, Sq, NULL, dty, nframe, 0,
                     1, width, kind, G, W);
}

int cs_tomo2d_bounds(const int64_t *plan, int64_t *bounds)
{
    P p;
    int64_t top, na, nr;
    int err = load(plan, &p);
    if (err) return err;
    if (bounds == NULL) return CS_ERR_ARG;
    top = (int64_t)1 << (62 - p.W);
    na = p.nactive > 0 ? p.nactive : 1;
    nr = p.nrow;
    bounds[0] = top / na - 1;
    bounds[1] = top / nr - 1;
    if (bounds[0] > INT32_MAX) bounds[0] = INT32_MAX;
    if (bounds[1] > INT32_MAX) bounds[1] = INT32_MAX;
    return 0;
}

/* ---- operators ---- */

/* phi for u < 0, all constants passed by value (no reloads after stores) */
static inline int64_t phin(int64_t u, int64_t R, int64_t r, int64_t mn, int64_t RMN,
                           int64_t RMX, int K, int W)
{
    int64_t v;
    if (u <= -R) return 0;
    v = u + R;
    if (u < -r) {
        int64_t q1 = (v * RMN) >> K;
        int64_t q2 = (v * RMX) >> K;
        return (q1 * q2) >> (W + 1);
    }
    return ((2 * v - mn) * RMX) >> (K + 1);
}

static inline int64_t phiv(int64_t u, int64_t R, int64_t r, int64_t mn, int64_t RMN,
                           int64_t RMX, int K, int W)
{
    if (u == 0) return (int64_t)1 << (W - 1);
    if (u > 0) return ((int64_t)1 << W) - phin(-u, R, r, mn, RMN, RMX, K, W);
    return phin(u, R, r, mn, RMN, RMX, K, W);
}

/* chord on the doubled position s2 (equal to chord(s2 / 2) when s2 is even) */
static inline int64_t chv(int64_t s2, int64_t R2, int64_t r2, int64_t mn, int64_t RMN,
                          int64_t HMX, int K, int W)
{
    int64_t u = s2 > 0 ? -s2 : s2;
    if (u < -R2) return 0;
    if (u == -R2) return mn == 0 ? (HMX >> 1) : 0;
    if (u < -r2) {
        int64_t q1 = ((u + R2) * RMN) >> (K + 1);
        return (q1 * HMX) >> W;
    }
    return HMX;
}

/* Visit every voxel (r, c) of one angle in row-major order with the first and last bin
 * that can be non-zero: ia = floor((t - R - E0) / DW), rem = (t - R - E0) - ia DW,
 * last = floor((t + R - 1 - E0) / DW). Both advance along a row by integer steps. */
#define FR_SETUP \
    const int64_t Cq = f.Cq, R = f.R, r_ = f.r, mn = f.mn, RMN = f.RMN, RMX = f.RMX, \
                  HMX = f.HMX, E0 = f.E0, DW = p.DW, ONE = (int64_t)1 << p.W, \
                  R2 = 2 * f.R, r2 = 2 * f.r; \
    const int K = p.K, W = p.W, kind = p.kind, ndet = p.ndet; \
    int64_t qs, rs, m, s, st = 2 * Cq; \
    qs = floordiv(st, DW); rs = st - qs * DW; \
    m = (2 * R - 1) / DW; s = (2 * R - 1) - m * DW;

#define ROW_SETUP \
    t = (int64_t)(-(p.n1 - 1)) * Cq + (int64_t)((p.n0 - 1) - 2 * r) * f.Sq; \
    num = t - R - E0; ia = floordiv(num, DW); rem = num - ia * DW;

#define STEP \
    ia += qs; rem += rs; if (rem >= DW) { rem -= DW; ia++; }

/* body: edge/bin setup, then CODE(k, w) for each bin k of [k0, k1] */
#define EDGE_LOOP(CODE) \
    do { \
        int64_t last = ia + m + (rem + s >= DW), k0 = ia < 0 ? 0 : ia, \
                k1 = last >= ndet ? ndet - 1 : last, k, prev, cur, u; \
        if (k0 <= k1) { \
            u = (ia >= 0) ? -R - rem : E0 - t; \
            prev = (ia >= 0) ? 0 : phiv(u, R, r_, mn, RMN, RMX, K, W); \
            for (k = k0; k <= k1; k++) { \
                u += DW; \
                cur = (k == last) ? ONE : phiv(u, R, r_, mn, RMN, RMX, K, W); \
                { int64_t w = cur - prev; CODE } \
                prev = cur; \
            } \
        } \
    } while (0)

/* LINE: bins with centre in [t - R, t + R]; work in units of half a bin, D2 = 2 DW:
 * nn = 2 (t - R - E0) - DW + D2 - 1, fb = floor(nn / D2) is the first bin, rem2 = nn - fb D2,
 * last = fb + m2 + (rem2 + s2c >= D2), doubled centre offset of bin fb = D2 - 1 - R2 - rem2 */
#define LINE_SETUP \
    const int64_t D2 = 2 * DW, st2 = 4 * Cq; \
    int64_t qs2 = floordiv(st2, D2), rs2 = st2 - qs2 * D2, \
            m2 = floordiv(2 * R2 - D2 + 1, D2), s2c = 2 * R2 - D2 + 1 - m2 * D2;

#define LINE_ROW \
    t = (int64_t)(-(p.n1 - 1)) * Cq + (int64_t)((p.n0 - 1) - 2 * r) * f.Sq; \
    num = 2 * (t - R - E0) - DW + D2 - 1; ia = floordiv(num, D2); rem = num - ia * D2;

#define LINE_STEP \
    ia += qs2; rem += rs2; if (rem >= D2) { rem -= D2; ia++; }

#define LINE_LOOP(CODE) \
    do { \
        int64_t last = ia + m2 + (rem + s2c >= D2), k0 = ia < 0 ? 0 : ia, \
                k1 = last >= ndet ? ndet - 1 : last, k, s2; \
        if (k0 <= k1) { \
            s2 = (ia >= 0) ? D2 - 1 - R2 - rem : 2 * E0 + DW - 2 * t; \
            for (k = k0; k <= k1; k++, s2 += D2) { \
                int64_t w = chv(s2, R2, r2, mn, RMN, HMX, K, W); \
                CODE \
            } \
        } \
    } while (0)

/* threads for an OpenMP region: nthreads > 0 as given, 0 = OpenMP default */
static int pick_threads(int nthreads)
{
#ifdef _OPENMP
    return nthreads > 0 ? nthreads : omp_get_max_threads();
#else
    (void)nthreads;
    return 1;
#endif
}

int cs_tomo2d_forward(const int64_t *plan, const int32_t *x, int64_t *y, int nthreads)
{
    P p;
    int a, err = load(plan, &p);
    int64_t bnd[2], v;
    if (err) return err;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    cs_tomo2d_bounds(plan, bnd);
    for (v = 0; v < (int64_t)p.n0 * p.n1; v++) {
        int64_t xv = x[v];
        if (p.mask[v] && (xv > bnd[0] || xv < -bnd[0])) return CS_ERR_RANGE;
    }
    /* one writer per angle: each thread owns the y rows of its angles */
    #pragma omp parallel for schedule(static) num_threads(pick_threads(nthreads))
    for (a = 0; a < p.nangle; a++) {
        Fr f;
        int r, c;
        int64_t *ya = y + (size_t)a * p.ndet;
        int64_t k, k0, k1, v;
        getfr(&p, a, &f);
        for (k = 0; k < p.ndet; k++) ya[k] = 0;
        if (p.kind == CS_NEAREST) {
        for (r = 0; r < p.n0; r++) {
            int64_t t = (int64_t)(-(p.n1 - 1)) * f.Cq + (int64_t)((p.n0 - 1) - 2 * r) * f.Sq;
            for (c = 0; c < p.n1; c++, t += 2 * f.Cq) {
                v = (int64_t)r * p.n1 + c;
                if (!p.mask[v]) continue;
                krange(&p, &f, t, &k0, &k1);
                for (k = k0; k < k1; k++) ya[k] += weight(&p, &f, t, k) * (int64_t)x[v];
            }
        }
        } else {
        FR_SETUP
        for (r = 0; r < p.n0; r++) {
            const int32_t *xr = x + (size_t)r * p.n1;
            const uint8_t *mr = p.mask + (size_t)r * p.n1;
            int64_t t, num, ia, rem;
            ROW_SETUP
            if (kind == CS_STRIP) {
                for (c = 0; c < p.n1; c++, t += st) {
                    if (mr[c]) {
                        int64_t xv = xr[c];
                        EDGE_LOOP(ya[k] += w * xv;);
                    }
                    STEP
                }
            } else {
                LINE_SETUP
                LINE_ROW
                for (c = 0; c < p.n1; c++, t += st) {
                    if (mr[c]) {
                        int64_t xv = xr[c];
                        LINE_LOOP(ya[k] += w * xv;);
                    }
                    LINE_STEP
                }
            }
        }
        }
    }
    return 0;
}

int cs_tomo2d_back(const int64_t *plan, const int32_t *y, int64_t *x, int nthreads)
{
    P p;
    int r, err = load(plan, &p);
    int64_t bnd[2], i;
    if (err) return err;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    cs_tomo2d_bounds(plan, bnd);
    for (i = 0; i < p.nrow; i++) {
        int64_t yv = y[i];
        if (yv > bnd[1] || yv < -bnd[1]) return CS_ERR_RANGE;
    }
    /* one writer per voxel row: each thread owns whole rows of x and loops over all angles */
    #pragma omp parallel for schedule(static) num_threads(pick_threads(nthreads))
    for (r = 0; r < p.n0; r++) {
        Fr f;
        int a, c;
        int64_t *xr = x + (size_t)r * p.n1;
        int64_t k, k0, k1, v;
        for (c = 0; c < p.n1; c++) xr[c] = 0;
        for (a = 0; a < p.nangle; a++) {
            const int32_t *ya = y + (size_t)a * p.ndet;
            int64_t t;
            getfr(&p, a, &f);
            if (p.kind == CS_NEAREST) {
            t = (int64_t)(-(p.n1 - 1)) * f.Cq + (int64_t)((p.n0 - 1) - 2 * r) * f.Sq;
            for (c = 0; c < p.n1; c++, t += 2 * f.Cq) {
                int64_t s = 0;
                v = (int64_t)r * p.n1 + c;
                if (!p.mask[v]) continue;
                krange(&p, &f, t, &k0, &k1);
                for (k = k0; k < k1; k++) s += weight(&p, &f, t, k) * (int64_t)ya[k];
                xr[c] += s;
            }
            } else {
            FR_SETUP
            const uint8_t *mr = p.mask + (size_t)r * p.n1;
            int64_t num, ia, rem;
            ROW_SETUP
            if (kind == CS_STRIP) {
                for (c = 0; c < p.n1; c++, t += st) {
                    if (mr[c]) {
                        int64_t sum = 0;
                        EDGE_LOOP(sum += w * (int64_t)ya[k];);
                        xr[c] += sum;
                    }
                    STEP
                }
            } else {
                LINE_SETUP
                LINE_ROW
                for (c = 0; c < p.n1; c++, t += st) {
                    if (mr[c]) {
                        int64_t sum = 0;
                        LINE_LOOP(sum += w * (int64_t)ya[k];);
                        xr[c] += sum;
                    }
                    LINE_STEP
                }
            }
            }
        }
    }
    return 0;
}

int cs_tomo2d_lost(const int64_t *plan, int64_t *lost, int nthreads)
{
    P p; Fr f;
    int a, r, c, err = load(plan, &p);
    int64_t v;
    (void)nthreads;
    if (err) return err;
    if (lost == NULL || !p.grid || p.kind != CS_STRIP) return CS_ERR_ARG;
    for (r = 0; r < p.n0; r++) {
        for (c = 0; c < p.n1; c++) {
            int64_t s = 0;
            v = (int64_t)r * p.n1 + c;
            if (p.mask[v]) {
                for (a = 0; a < p.nangle; a++) {
                    int64_t t, ea, eb;
                    getfr(&p, a, &f);
                    t = (int64_t)(2 * c - (p.n1 - 1)) * f.Cq
                        + (int64_t)((p.n0 - 1) - 2 * r) * f.Sq;
                    ea = f.E0; eb = f.E0 + p.ndet * p.DW;
                    s += ((int64_t)1 << p.W) - (phi(&p, &f, eb - t) - phi(&p, &f, ea - t));
                }
            }
            lost[v] = s;
        }
    }
    return 0;
}

/* ---- sparse ---- */

/* CSR: pass 1 counts into indptr[row + 1]; pass 2 fills. Returns count. */
static int64_t csr_pass(const P *p, int64_t *indptr, int32_t *indices, uint32_t *data, int fill)
{
    Fr f;
    int a, r, c;
    int64_t v, k, k0, k1, tot = 0;
    for (a = 0; a < p->nangle; a++) {
        getfr(p, a, &f);
        for (r = 0; r < p->n0; r++) {
            int64_t t = (int64_t)(-(p->n1 - 1)) * f.Cq + (int64_t)((p->n0 - 1) - 2 * r) * f.Sq;
            for (c = 0; c < p->n1; c++, t += 2 * f.Cq) {
                v = (int64_t)r * p->n1 + c;
                if (!p->mask[v]) continue;
                krange(p, &f, t, &k0, &k1);
                for (k = k0; k < k1; k++) {
                    int64_t w = weight(p, &f, t, k), row = (int64_t)a * p->ndet + k;
                    if (w == 0) continue;
                    if (fill) {
                        int64_t pos = indptr[row]++;
                        indices[pos] = (int32_t)v; data[pos] = (uint32_t)w;
                    } else if (indptr) indptr[row + 1]++;
                    tot++;
                }
            }
        }
    }
    return tot;
}

/* CSC: per voxel, angles ascending, bins ascending. */
static int64_t csc_pass(const P *p, int64_t *indptr, int32_t *indices, uint32_t *data, int fill)
{
    Fr f;
    int a, r, c;
    int64_t v, k, k0, k1, tot = 0;
    for (r = 0; r < p->n0; r++) {
        for (c = 0; c < p->n1; c++) {
            int64_t pos = fill ? indptr[(int64_t)r * p->n1 + c] : 0, cnt = 0;
            v = (int64_t)r * p->n1 + c;
            if (p->mask[v]) {
                for (a = 0; a < p->nangle; a++) {
                    int64_t t;
                    getfr(p, a, &f);
                    t = (int64_t)(2 * c - (p->n1 - 1)) * f.Cq
                        + (int64_t)((p->n0 - 1) - 2 * r) * f.Sq;
                    krange(p, &f, t, &k0, &k1);
                    for (k = k0; k < k1; k++) {
                        int64_t w = weight(p, &f, t, k);
                        if (w == 0) continue;
                        if (fill) {
                            indices[pos] = (int32_t)((int64_t)a * p->ndet + k);
                            data[pos++] = (uint32_t)w;
                        }
                        cnt++;
                    }
                }
            }
            if (!fill) indptr[v + 1] = cnt;
            tot += cnt;
        }
    }
    return tot;
}

int cs_tomo2d_nnz(const int64_t *plan, int64_t *nnz, int nthreads)
{
    P p;
    int err = load(plan, &p);
    (void)nthreads;
    if (err) return err;
    if (nnz == NULL) return CS_ERR_ARG;
    *nnz = csr_pass(&p, NULL, NULL, NULL, 0);
    return 0;
}

int cs_tomo2d_csr(const int64_t *plan, int64_t *indptr, int32_t *indices, uint32_t *data,
                  int64_t nnz, int nthreads)
{
    P p;
    int64_t i, tot;
    int err = load(plan, &p);
    (void)nthreads;
    if (err) return err;
    if (indptr == NULL || indices == NULL || data == NULL || nnz < 0) return CS_ERR_ARG;
    for (i = 0; i <= p.nrow; i++) indptr[i] = 0;
    tot = csr_pass(&p, indptr, NULL, NULL, 0);
    if (tot > nnz) return CS_ERR_SPACE;
    if (tot < nnz) return CS_ERR_ARG;
    for (i = 0; i < p.nrow; i++) indptr[i + 1] += indptr[i];
    csr_pass(&p, indptr, indices, data, 1);
    for (i = p.nrow; i > 0; i--) indptr[i] = indptr[i - 1];
    indptr[0] = 0;
    return 0;
}

int cs_tomo2d_csc(const int64_t *plan, int64_t *indptr, int32_t *indices, uint32_t *data,
                  int64_t nnz, int nthreads)
{
    P p;
    int64_t i, tot, nv;
    int err = load(plan, &p);
    (void)nthreads;
    if (err) return err;
    if (indptr == NULL || indices == NULL || data == NULL || nnz < 0) return CS_ERR_ARG;
    nv = (int64_t)p.n0 * p.n1;
    indptr[0] = 0;
    tot = csc_pass(&p, indptr, NULL, NULL, 0);
    if (tot > nnz) return CS_ERR_SPACE;
    if (tot < nnz) return CS_ERR_ARG;
    for (i = 0; i < nv; i++) indptr[i + 1] += indptr[i];
    csc_pass(&p, indptr, indices, data, 1);
    return 0;
}
