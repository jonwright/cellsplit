/* Scalar reference implementation of cellsplit/tomo2d.h.
 * Weights follow oracle/fixed_tomo2d.py bit for bit. Integer arithmetic after
 * the plan is made; right shifts only on non-negative values. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include "cellsplit/tomo2d.h"

#define MAGIC 0x43533244LL
#define HDR 32
#define FSLOT 16

/* header words */
enum { H_MAGIC, H_N0, H_N1, H_KIND, H_G, H_W, H_GRID, H_NANGLE, H_NDET, H_NROW,
       H_NACTIVE, H_DW, H_OFFF, H_OFFM, H_LEN };
/* frame slot words */
enum { F_CQ, F_SQ, F_R, F_r, F_MN, F_MX, F_RMN, F_RMX, F_HMX, F_SPAN, F_E0, F_RJ };

/* 'fast' kind tables, one per angle (oracle/fast_tomo2d.py) */
#define FB 16
struct FTs { int np, nb; int64_t s[5], M[4]; int32_t *tab; };

typedef struct {
    int n0, n1, kind, G, W, K, grid, nangle, ndet, nrow;
    int64_t nactive, DW;
    const int64_t *fr;
    const uint8_t *mask;
    struct FTs *ft;
} P;

typedef struct {
    int64_t Cq, Sq, R, r, mn, mx, RMN, RMX, HMX, span, E0, RJ;
    const struct FTs *ft;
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
    p->ft = NULL;
    return 0;
}

static void getfr(const P *p, int a, Fr *f)
{
    const int64_t *s = p->fr + (size_t)FSLOT * a;
    f->Cq = s[F_CQ]; f->Sq = s[F_SQ]; f->R = s[F_R]; f->r = s[F_r];
    f->mn = s[F_MN]; f->mx = s[F_MX]; f->RMN = s[F_RMN]; f->RMX = s[F_RMX];
    f->HMX = s[F_HMX]; f->span = s[F_SPAN]; f->E0 = s[F_E0]; f->RJ = s[F_RJ];
    f->ft = p->ft ? p->ft + a : NULL;
}

static int check_args(int n0, int n1, const void *mask_unused, int kind, int G, int W)
{
    (void)mask_unused;
    if (n0 < 1 || n1 < 1 || kind < CS_STRIP || kind > CS_STRIP_FAST) return CS_ERR_ARG;
    if (kind == CS_STRIP_FAST && (W > 14 || G > 32)) return CS_ERR_ARG;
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

/* ---- CS_STRIP_FAST: per-angle piecewise quadratic of the in-bin offset (oracle/fast_tomo2d.py v2) ---- */

typedef char cs_arith_shift_check[((-1) >> 1) == -1 ? 1 : -1];

static int64_t fmod_pos(int64_t a, int64_t b) /* b > 0 */
{
    int64_t m = a % b;
    return m < 0 ? m + b : m;
}

static void ft_free(P *p)
{
    int a;
    if (p->ft == NULL) return;
    for (a = 0; a < p->nangle; a++) free(p->ft[a].tab);
    free(p->ft);
    p->ft = NULL;
}

/* floor((2 n + d) / (2 d)), d > 0: round half up of n / d */
static __int128 rnd128(__int128 n, __int128 d)
{
    __int128 m = 2 * n + d, q = m / (2 * d);
    if (m % (2 * d) < 0) q--;
    return q;
}

static int ft_make(P *p)
{
    int a, i, j, q, n;
    int64_t DW = p->DW, one = (int64_t)1 << FB;
    P p24 = *p;
    p24.W = 24;
    p->ft = (struct FTs *)calloc((size_t)p->nangle, sizeof(struct FTs));
    if (p->ft == NULL) return CS_ERR_SPACE;
    for (a = 0; a < p->nangle; a++) {
        Fr f;
        struct FTs *t = p->ft + a;
        int64_t av[3], cuts[5];
        getfr(p, a, &f);
        f.RMN = f.mn ? ((int64_t)1 << (24 + p->K)) / f.mn : 0;
        f.RMX = ((int64_t)1 << (24 + p->K)) / f.mx;
        av[0] = 2 * f.R; av[1] = f.R + f.r; av[2] = f.R - f.r;
        n = 1; cuts[0] = 0;
        for (i = 0; i < 3; i++) {
            int64_t B = (int64_t)((((__int128)fmod_pos(-av[i], DW) << FB) + DW - 1) / DW);
            if (B <= 0 || B >= one) continue;
            for (j = 1; j < n && cuts[j] < B; j++) ;
            if (j < n && cuts[j] == B) continue;
            memmove(cuts + j + 1, cuts + j, (size_t)(n - j) * sizeof(int64_t));
            cuts[j] = B; n++;
        }
        cuts[n++] = one;
        t->np = n - 1;
        t->nb = (int)((2 * f.R) / DW + 2);
        t->tab = (int32_t *)malloc((size_t)t->np * (size_t)(t->nb + 1) * 3 * sizeof(int32_t));
        if (t->tab == NULL) { ft_free(p); return CS_ERR_SPACE; }
        for (q = 0; q < t->np; q++) {
            int64_t s = cuts[q], e = cuts[q + 1], L = e - s, M = ((int64_t)1 << 31) / L, F1 = s + L / 2;
            int64_t x1 = ((F1 - s) * M) >> 16, x2 = ((e - s) * M) >> 16;
            t->s[q] = s; t->M[q] = M;
            for (j = 0; j <= t->nb; j++) {
                int32_t *c = t->tab + ((size_t)q * (t->nb + 1) + j) * 3;
                int64_t u0 = (int64_t)j * DW - f.R, sh = 24 - p->W, hf = (int64_t)1 << (sh - 1);
                int64_t P0 = (phi(&p24, &f, u0 - (int64_t)(((__int128)s * DW) >> FB)) + hf) >> sh;
                if (L < 2) { c[0] = (int32_t)P0; c[1] = 0; c[2] = 0; }
                else {
                    int64_t P1 = (phi(&p24, &f, u0 - (int64_t)(((__int128)F1 * DW) >> FB)) + hf) >> sh;
                    int64_t P2 = (phi(&p24, &f, u0 - (int64_t)(((__int128)e * DW) >> FB)) + hf) >> sh;
                    /* b = Bn / Bd, a = (P1 - P0) / x1 - b x1, exact */
                    __int128 Bn = (__int128)(P2 - P0) * x1 - (__int128)(P1 - P0) * x2;
                    __int128 Bd = (__int128)x1 * x2 * (x2 - x1);
                    __int128 an = (__int128)(P1 - P0) * Bd - Bn * x1 * x1, ad = (__int128)x1 * Bd;
                    c[0] = (int32_t)P0;
                    c[1] = (int32_t)rnd128(an * 32768, ad);
                    c[2] = (int32_t)rnd128(Bn * ((__int128)1 << 30), Bd);
                }
            }
        }
    }
    return 0;
}

/* load + tables for kind CS_STRIP_FAST; pair with ft_free */
static int loadf(const int64_t *plan, P *p)
{
    int err = load(plan, p);
    if (err == 0 && p->kind == CS_STRIP_FAST) err = ft_make(p);
    return err;
}

/* weight of the voxel at t to bin k: Phi_{j+1} - Phi_j, j = k - k0 (running max from Phi_0 = 0) */
static int64_t fast_w(const P *p, const Fr *f, int64_t t, int64_t k)
{
    const struct FTs *ft = f->ft;
    int64_t DW = p->DW, one = (int64_t)1 << p->W, Em = fmod_pos(f->E0, DW);
    int64_t q = t - Em - f->R, k0 = floordiv(q, DW), rem = q - k0 * DW, F, j, xn, lo = 0, hi = 0, i;
    const int32_t *tb;
    int pc = 0;
    F = DW < ((int64_t)1 << 46) ? (rem << FB) / DW : (int64_t)(((__int128)rem << FB) / DW);
    j = (f->E0 - Em) / DW + k - k0;
    if (j < 0 || j >= ft->nb) return 0;
    while (pc < ft->np - 1 && F >= ft->s[pc + 1]) pc++;
    xn = ((F - ft->s[pc]) * ft->M[pc]) >> 16;
    tb = ft->tab + (size_t)pc * (ft->nb + 1) * 3;
    for (i = 1; i <= j + 1; i++) {
        int64_t v;
        if (i == ft->nb) v = one;
        else {
            int32_t m = (int32_t)((xn * tb[3 * i + 2]) >> 15);
            v = tb[3 * i] + (int32_t)((xn * (tb[3 * i + 1] + m)) >> 15);
            if (v < hi) v = hi;
            if (v > one) v = one;
        }
        lo = hi; hi = v;
    }
    return hi - lo;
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
    case CS_STRIP_FAST:
        return fast_w(p, f, t, k);
    case CS_JOSEPH:
        s = e0 + e1 - 2 * t;
        if (s < 0) s = -s;
        return s < 2 * f->mx ? ((2 * f->mx - s) * f->RJ) >> (p->K + 1) : 0;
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
    } else if (p->kind == CS_JOSEPH) {
        /* centre within mx of t: bins floor((t - mx - E0) / DW) .. floor((t + mx - E0) / DW) */
        a = floordiv(t - f->mx - f->E0, p->DW); b = floordiv(t + f->mx - f->E0, p->DW) + 1;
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
        /* RJ = 2^(W+K+G) // mx^2, needs up to 106 bits */
        s[F_RJ] = (int64_t)(((unsigned __int128)1 << (W + K + G)) / ((unsigned __int128)s[F_MX] * (unsigned __int128)s[F_MX]));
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

static int forward_ref_i(const P *pp, const int64_t *plan, const int32_t *x, int64_t *y, int nthreads)
{
    P p = *pp; Fr f;
    int a, r, c, err = 0;
    int64_t bnd[2], v, k, k0, k1;
    (void)nthreads;
    if (err) return err;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    cs_tomo2d_bounds(plan, bnd);
    for (v = 0; v < (int64_t)p.n0 * p.n1; v++) {
        int64_t xv = x[v];
        if (p.mask[v] && (xv > bnd[0] || xv < -bnd[0])) return CS_ERR_RANGE;
    }
    for (a = 0; a < p.nangle; a++) {
        int64_t *ya = y + (size_t)a * p.ndet;
        getfr(&p, a, &f);
        for (k = 0; k < p.ndet; k++) ya[k] = 0;
        for (r = 0; r < p.n0; r++) {
            int64_t t = (int64_t)(-(p.n1 - 1)) * f.Cq + (int64_t)((p.n0 - 1) - 2 * r) * f.Sq;
            for (c = 0; c < p.n1; c++, t += 2 * f.Cq) {
                v = (int64_t)r * p.n1 + c;
                if (!p.mask[v]) continue;
                krange(&p, &f, t, &k0, &k1);
                for (k = k0; k < k1; k++) ya[k] += weight(&p, &f, t, k) * (int64_t)x[v];
            }
        }
    }
    return 0;
}

static int forward_ref(const int64_t *plan, const int32_t *x, int64_t *y, int nthreads)
{
    P p;
    int err = loadf(plan, &p);
    if (err) return err;
    err = forward_ref_i(&p, plan, x, y, nthreads);
    ft_free(&p);
    return err;
}

static int back_ref_i(const P *pp, const int64_t *plan, const int32_t *y, int64_t *x, int nthreads)
{
    P p = *pp; Fr f;
    int a, r, c, err = 0;
    int64_t bnd[2], v, k, k0, k1, i;
    (void)nthreads;
    if (err) return err;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    cs_tomo2d_bounds(plan, bnd);
    for (i = 0; i < p.nrow; i++) {
        int64_t yv = y[i];
        if (yv > bnd[1] || yv < -bnd[1]) return CS_ERR_RANGE;
    }
    for (r = 0; r < p.n0; r++) {
        int64_t *xr = x + (size_t)r * p.n1;
        for (c = 0; c < p.n1; c++) xr[c] = 0;
        for (a = 0; a < p.nangle; a++) {
            const int32_t *ya = y + (size_t)a * p.ndet;
            int64_t t;
            getfr(&p, a, &f);
            t = (int64_t)(-(p.n1 - 1)) * f.Cq + (int64_t)((p.n0 - 1) - 2 * r) * f.Sq;
            for (c = 0; c < p.n1; c++, t += 2 * f.Cq) {
                int64_t s = 0;
                v = (int64_t)r * p.n1 + c;
                if (!p.mask[v]) continue;
                krange(&p, &f, t, &k0, &k1);
                for (k = k0; k < k1; k++) s += weight(&p, &f, t, k) * (int64_t)ya[k];
                xr[c] += s;
            }
        }
    }
    return 0;
}

static int back_ref(const int64_t *plan, const int32_t *y, int64_t *x, int nthreads)
{
    P p;
    int err = loadf(plan, &p);
    if (err) return err;
    err = back_ref_i(&p, plan, y, x, nthreads);
    ft_free(&p);
    return err;
}


/* ---- branch-free kernels: same values as phi / chord2 above, no data-dependent
 * branches (selects only). Products are done in uint64 so that the unselected
 * arm cannot overflow into UB; the clamps keep every shifted value >= 0. ---- */

#define CH 128      /* voxels per block */
#define NBMAX 12    /* more bins than this per voxel: use the reference loops */

static inline int64_t sel(int c, int64_t a, int64_t b) { return c ? a : b; }

static inline int64_t phi_bf(int64_t u, int64_t R, int64_t r, int64_t mn, int64_t RMN,
                             int64_t RMX, int K, int W)
{
    int64_t au = u < 0 ? -u : u;
    int64_t v = R - au;                       /* u' + R with u' = -|u| */
    int64_t v0 = sel(v > 0, v, 0);
    int64_t vc = sel(v0 < mn, v0, mn);        /* only used when v < mn */
    uint64_t q1 = ((uint64_t)vc * (uint64_t)RMN) >> K;
    uint64_t q2 = ((uint64_t)vc * (uint64_t)RMX) >> K;
    int64_t c2 = (int64_t)((q1 * q2) >> (W + 1));
    int64_t a3 = 2 * v0 - mn;                 /* >= 0 whenever it is selected */
    int64_t c3;
    int64_t pn, res;
    a3 = sel(a3 > 0, a3, 0);
    c3 = (int64_t)(((uint64_t)a3 * (uint64_t)RMX) >> (K + 1));
    pn = sel(au > r, c2, c3);
    res = sel(u > 0, ((int64_t)1 << W) - pn, pn);
    return sel(u == 0, (int64_t)1 << (W - 1), res);
}

/* chord at s/2 for any integer s (even or odd: the doubled formula is identical) */
static inline int64_t chord_bf(int64_t s, int64_t R2, int64_t r2, int64_t mn2, int mn0,
                               int64_t RMN, int64_t HMX, int K, int W)
{
    int64_t au = s < 0 ? -s : s;
    int64_t v = R2 - au;
    int64_t v0 = sel(v > 0, v, 0);
    int64_t vc = sel(v0 < mn2, v0, mn2);
    uint64_t q1 = ((uint64_t)vc * (uint64_t)RMN) >> (K + 1);
    int64_t c2 = (int64_t)((q1 * (uint64_t)HMX) >> W);
    int64_t base = sel(au > r2, c2, HMX);
    return sel(v == 0 && mn0, HMX >> 1, base);
}

static int nbins(const P *p, const Fr *f)
{
    if (p->kind == CS_NEAREST || !p->grid) return 1;
    /* bins with a non-zero weight: STRIP k in (y-1, y+z), LINE centre in [y-1/2, y-1/2+z]
     * (y = (t-R-E0)/DW, z = 2R/DW), so at most ceil(z)+1 and floor(z)+1 of them */
    if (p->kind == CS_STRIP) return (int)((2 * f->R + p->DW - 1) / p->DW + 1);
    return (int)(2 * f->R / p->DW + 1);
}


/* Stage 1a (scalar, cheap): for voxels c0..c0+m-1 of a row (first centre t0, step dt)
 * fill kk[i] (clamped first bin, in [-nb, ndet]) and d0[i] (position of the first bin
 * edge relative to the voxel, doubled and centred for LINE). Lanes m..n-1 (n = m rounded
 * up to 8) are set to harmless values for the vector code. */
static void prep(const P *p, const Fr *f, int nb, int sh, int64_t t0, int64_t dt,
                 int c0, int m, int64_t *restrict kk, int64_t *restrict d0)
{
    int64_t t[CH];
    const int64_t E0 = f->E0, DW = p->DW, R = f->R;
    const int64_t ndet = p->ndet, off = (p->kind == CS_NEAREST) ? 0 : R;
    const int grid = p->grid, line = (p->kind == CS_LINE);
    const int64_t mul = line ? 2 : 1, add = line ? DW - 1 : 0, den = line ? 2 * DW : DW;
    int i;
    for (i = 0; i < m; i++) t[i] = t0 + dt * (int64_t)(c0 + i);
    if (!grid && p->kind != CS_NEAREST) {
        for (i = 0; i < m; i++) kk[i] = 0;
    } else if (sh >= 0) {
        for (i = 0; i < m; i++) kk[i] = (mul * (t[i] - off - E0) + add) >> sh;
    } else {
        for (i = 0; i < m; i++) kk[i] = floordiv(mul * (t[i] - off - E0) + add, den);
    }
    for (i = 0; i < m; i++) {
        int64_t k = kk[i];
        k = sel(k < -nb, -nb, k);
        kk[i] = sel(k > ndet, ndet, k);
    }
    if (line) for (i = 0; i < m; i++) d0[i] = 2 * (E0 + kk[i] * DW - t[i]) + DW;
    else for (i = 0; i < m; i++) d0[i] = E0 + kk[i] * DW - t[i];
    for (i = m; i < ((m + 7) & ~7); i++) { kk[i] = 0; d0[i] = 0; }
}

/* ---- scalar versions of the three vector kernels (CELLSPLIT_ISA=scalar) ---- */

static void weights_scalar(const P *p, const Fr *f, int nb, int m, const int64_t *d0,
                           int64_t (*w)[CH])
{
    const int64_t DW = p->DW, R = f->R, r = f->r, mn = f->mn;
    const int64_t RMN = f->RMN, RMX = f->RMX, HMX = f->HMX;
    const int K = p->K, W = p->W;
    int i, j;
    switch (p->kind) {
    case CS_STRIP:
        for (j = 0; j <= nb; j++) {
            const int64_t jd = (int64_t)j * DW;
            for (i = 0; i < m; i++) w[j][i] = phi_bf(d0[i] + jd, R, r, mn, RMN, RMX, K, W);
        }
        for (j = 0; j < nb; j++)
            for (i = 0; i < m; i++) w[j][i] = w[j + 1][i] - w[j][i];
        break;
    case CS_LINE: {
        const int mn0 = (mn == 0);
        for (j = 0; j < nb; j++) {
            const int64_t jd = 2 * (int64_t)j * DW;
            for (i = 0; i < m; i++)
                w[j][i] = chord_bf(d0[i] + jd, 2 * R, 2 * r, 2 * mn, mn0, RMN, HMX, K, W);
        }
        break;
    }
    default:
        for (i = 0; i < m; i++) w[0][i] = (int64_t)1 << W;
        break;
    }
}

static void mulx_scalar(int nb, int m, int64_t (*w)[CH], const int32_t *xv)
{
    int i, j;
    for (j = 0; j < nb; j++)
        for (i = 0; i < m; i++) w[j][i] *= (int64_t)xv[i];
}

static void gather_scalar(int nb, int m, const int64_t *kk, int64_t (*w)[CH],
                          const int32_t *ypad, int64_t *xr)
{
    int i, j;
    for (i = 0; i < m; i++) {
        const int32_t *q = ypad + kk[i];
        int64_t s = 0;
        for (j = 0; j < nb; j++) s += w[j][i] * (int64_t)q[j];
        xr[i] += s;
    }
}

/* ---- vector versions, one per ISA, from the same template (kern.h). Each is
 * compiled with its own target so the library loads on CPUs without them. ---- */

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define HAVE_X86 1

#pragma GCC push_options
#pragma GCC target("sse4.1")
#define ISANAME sse41
#include "ops_sse41.h"
#include "kern.h"
#include "ops_undef.h"
#undef ISANAME
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx2")
#define ISANAME avx2
#include "ops_avx2.h"
#include "kern.h"
#include "ops_undef.h"
#undef ISANAME
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq")
#define ISANAME avx512
#include "ops_avx512.h"
#include "kern.h"
#include "ops_undef.h"
#undef ISANAME
#pragma GCC pop_options
#endif

typedef struct {
    void (*weights)(const P *, const Fr *, int, int, const int64_t *, int64_t (*)[CH]);
    void (*mulx)(int, int, int64_t (*)[CH], const int32_t *);
    void (*gather)(int, int, const int64_t *, int64_t (*)[CH], const int32_t *, int64_t *);
} Isa;

static const Isa ISA_SCALAR = { weights_scalar, mulx_scalar, gather_scalar };
#ifdef HAVE_X86
static const Isa ISA_SSE41 = { weights_sse41, mulx_sse41, gather_sse41 };
static const Isa ISA_AVX2 = { weights_avx2, mulx_avx2, gather_avx2 };
static const Isa ISA_AVX512 = { weights_avx512, mulx_avx512, gather_avx512 };
#endif

/* CELLSPLIT_ISA=scalar|sse41|avx2|avx512 forces an ISA (read at each call); a forced
 * ISA the CPU lacks falls back to the best one below it. Default: best the CPU has.
 * The vector kernels need G <= 31 (32-bit operands, see kern.h); larger G: scalar. */
static const Isa *choose_isa(const P *p)
{
    int want = 3;
    const char *e = getenv("CELLSPLIT_ISA");
    if (e && *e) {
        if (!strcmp(e, "scalar")) want = 0;
        else if (!strcmp(e, "sse41")) want = 1;
        else if (!strcmp(e, "avx2")) want = 2;
    }
    if (p->G > 31) return &ISA_SCALAR;
#ifdef HAVE_X86
    __builtin_cpu_init();
    if (want >= 3 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
        && __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq"))
        return &ISA_AVX512;
    if (want >= 2 && __builtin_cpu_supports("avx2")) return &ISA_AVX2;
    if (want >= 1 && __builtin_cpu_supports("sse4.1")) return &ISA_SSE41;
#endif
    return &ISA_SCALAR;
}

static int log2_exact(int64_t d)
{
    int s = 0;
    if (d < 1 || (d & (d - 1))) return -1;
    while (((int64_t)1 << s) < d) s++;
    return s;
}

/* acc[kk[i] + j] += w[j][i] (w already multiplied by x) */
static inline void scatter(int nb, int m, const int64_t *kk, int64_t (*w)[CH], int64_t *acc)
{
    int i, j;
    for (i = 0; i < m; i++) {
        int64_t *q = acc + kk[i];
        for (j = 0; j < nb; j++) q[j] += w[j][i];
    }
}

#define scatter_call(NB, m, kk, w, acc) scatter(NB, m, kk, w, acc)
#define SPEC(FN, ...) switch (nb) { \
    case 1: FN(1, __VA_ARGS__); break; case 2: FN(2, __VA_ARGS__); break; \
    case 3: FN(3, __VA_ARGS__); break; case 4: FN(4, __VA_ARGS__); break; \
    case 5: FN(5, __VA_ARGS__); break; case 6: FN(6, __VA_ARGS__); break; \
    default: FN(nb, __VA_ARGS__); break; }

static int max_nb(const P *p)
{
    int a, nb = 1;
    Fr f;
    for (a = 0; a < p->nangle; a++) {
        getfr(p, a, &f);
        if (nbins(p, &f) > nb) nb = nbins(p, &f);
    }
    return nb;
}

int cs_tomo2d_forward(const int64_t *plan, const int32_t *x, int64_t *y, int nthreads)
{
    P p; Fr f;
    int a, r, c, nbmax, pad, nb, err = load(plan, &p);
    int64_t bnd[2], v, k, nv, *acc, *kkb, *d0;
    int32_t *xm;
    int sh;
    int64_t (*w)[CH];
    const Isa *isa;
    if (err) return err;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    nbmax = max_nb(&p);
    if (p.kind >= CS_JOSEPH || nbmax > NBMAX) return forward_ref(plan, x, y, nthreads);
    isa = choose_isa(&p);
    cs_tomo2d_bounds(plan, bnd);
    nv = (int64_t)p.n0 * p.n1;
    xm = (int32_t *)calloc((size_t)nv + 8, sizeof(int32_t));
    for (v = 0; v < nv; v++) {
        int64_t xv = x[v];
        if (p.mask[v] && (xv > bnd[0] || xv < -bnd[0])) { free(xm); return CS_ERR_RANGE; }
        xm[v] = p.mask[v] ? x[v] : 0;
    }
    pad = nbmax;
    acc = (int64_t *)malloc(((size_t)p.ndet + 2 * (size_t)pad) * sizeof(int64_t));
    w = malloc((NBMAX + 1) * sizeof(*w));
    kkb = (int64_t *)malloc(CH * sizeof(int64_t));
    d0 = (int64_t *)malloc(CH * sizeof(int64_t));
    if (!xm || !acc || !w || !kkb || !d0) {
        free(xm); free(acc); free(w); free(kkb); free(d0); return CS_ERR_SPACE;
    }
    sh = log2_exact(p.kind == CS_LINE ? 2 * p.DW : p.DW);
    for (a = 0; a < p.nangle; a++) {
        int64_t *ya = y + (size_t)a * p.ndet;
        getfr(&p, a, &f);
        nb = nbins(&p, &f);
        for (k = 0; k < p.ndet + 2 * pad; k++) acc[k] = 0;
        for (r = 0; r < p.n0; r++) {
            int64_t t0 = (int64_t)(-(p.n1 - 1)) * f.Cq + (int64_t)((p.n0 - 1) - 2 * r) * f.Sq;
            const int32_t *xr = xm + (size_t)r * p.n1;
            for (c = 0; c < p.n1; c += CH) {
                int m = p.n1 - c < CH ? p.n1 - c : CH;
                int i;
                prep(&p, &f, nb, sh, t0, 2 * f.Cq, c, m, kkb, d0);
                isa->weights(&p, &f, nb, m, d0, w);
                isa->mulx(nb, m, w, xr + c);
                for (i = 0; i < m; i++) kkb[i] += pad;
                SPEC(scatter_call, m, kkb, w, acc)
            }
        }
        for (k = 0; k < p.ndet; k++) ya[k] = acc[pad + k];
    }
    free(xm); free(acc); free(w); free(kkb); free(d0);
    return 0;
}

int cs_tomo2d_back(const int64_t *plan, const int32_t *y, int64_t *x, int nthreads)
{
    P p; Fr f;
    int a, r, c, nbmax, pad, nb, sh, err = load(plan, &p);
    int64_t bnd[2], i, *kkb, *d0;
    int32_t *yp;
    size_t pitch;
    int64_t (*w)[CH];
    const Isa *isa;
    if (err) return err;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    nbmax = max_nb(&p);
    if (p.kind >= CS_JOSEPH || nbmax > NBMAX) return back_ref(plan, y, x, nthreads);
    isa = choose_isa(&p);
    cs_tomo2d_bounds(plan, bnd);
    for (i = 0; i < p.nrow; i++) {
        int64_t yv = y[i];
        if (yv > bnd[1] || yv < -bnd[1]) return CS_ERR_RANGE;
    }
    pad = nbmax;
    pitch = (size_t)p.ndet + 2 * (size_t)pad;
    yp = (int32_t *)calloc(pitch * (size_t)p.nangle, sizeof(int32_t));
    w = malloc((NBMAX + 1) * sizeof(*w));
    kkb = (int64_t *)malloc(CH * sizeof(int64_t));
    d0 = (int64_t *)malloc(CH * sizeof(int64_t));
    if (!yp || !w || !kkb || !d0) { free(yp); free(w); free(kkb); free(d0); return CS_ERR_SPACE; }
    for (a = 0; a < p.nangle; a++)
        for (c = 0; c < p.ndet; c++) yp[pitch * a + pad + c] = y[(size_t)a * p.ndet + c];
    sh = log2_exact(p.kind == CS_LINE ? 2 * p.DW : p.DW);
    for (r = 0; r < p.n0; r++) {
        int64_t *xr = x + (size_t)r * p.n1;
        for (c = 0; c < p.n1; c++) xr[c] = 0;
        for (a = 0; a < p.nangle; a++) {
            const int32_t *ya = yp + pitch * (size_t)a;
            int64_t t0;
            getfr(&p, a, &f);
            nb = nbins(&p, &f);
            t0 = (int64_t)(-(p.n1 - 1)) * f.Cq + (int64_t)((p.n0 - 1) - 2 * r) * f.Sq;
            for (c = 0; c < p.n1; c += CH) {
                int m = p.n1 - c < CH ? p.n1 - c : CH;
                int j;
                prep(&p, &f, nb, sh, t0, 2 * f.Cq, c, m, kkb, d0);
                isa->weights(&p, &f, nb, m, d0, w);
                for (j = 0; j < m; j++) kkb[j] += pad;
                isa->gather(nb, m, kkb, w, ya, xr + c);
            }
        }
        for (c = 0; c < p.n1; c++) if (!p.mask[(size_t)r * p.n1 + c]) xr[c] = 0;
    }
    free(yp); free(w); free(kkb); free(d0);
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

/* Sizes (see cellsplit/tomo2d.h): the CSR counting pass, runs counted per row. */
static int sizes_i(const P *pp, const int64_t *plan, int64_t *sizes, int nthreads)
{
    (void)plan;
    P p = *pp;
    Fr f;
    int a, r, c;
    int64_t v, k, k0, k1, i, nnz = 0, nruns = 0, nrow, ptr, *prev, *run;
    int err = 0;
    (void)nthreads;
    if (err) return err;
    if (sizes == NULL) return CS_ERR_ARG;
    nrow = p.nrow;
    prev = (int64_t *)malloc(2 * (size_t)nrow * sizeof(int64_t));
    if (prev == NULL) return CS_ERR_SPACE;
    run = prev + nrow;
    for (i = 0; i < nrow; i++) { prev[i] = -2; run[i] = 0; }
    for (a = 0; a < p.nangle; a++) {
        getfr(&p, a, &f);
        for (r = 0; r < p.n0; r++) {
            int64_t t = (int64_t)(-(p.n1 - 1)) * f.Cq + (int64_t)((p.n0 - 1) - 2 * r) * f.Sq;
            for (c = 0; c < p.n1; c++, t += 2 * f.Cq) {
                v = (int64_t)r * p.n1 + c;
                if (!p.mask[v]) continue;
                krange(&p, &f, t, &k0, &k1);
                for (k = k0; k < k1; k++) {
                    int64_t row = (int64_t)a * p.ndet + k;
                    if (weight(&p, &f, t, k) == 0) continue;
                    nnz++;
                    if (prev[row] + 1 == v && run[row] < 65535) run[row]++;
                    else { nruns++; run[row] = 1; }
                    prev[row] = v;
                }
            }
        }
    }
    free(prev);
    ptr = 8 * (nrow + 1);
    sizes[0] = nnz;
    sizes[1] = nruns;
    sizes[2] = 8 * nnz + ptr;
    sizes[3] = p.W <= 15 ? 6 * nnz + ptr : -1;
    sizes[4] = p.W <= 15 ? 2 * nnz + 6 * nruns + ptr : -1;
    return 0;
}

int cs_tomo2d_sizes(const int64_t *plan, int64_t *sizes, int nthreads)
{
    P p;
    int err = loadf(plan, &p);
    if (err) return err;
    err = sizes_i(&p, plan, sizes, nthreads);
    ft_free(&p);
    return err;
}

static int nnz_i(const P *pp, const int64_t *plan, int64_t *nnz, int nthreads)
{
    (void)plan;
    P p = *pp;
    int err = 0;
    (void)nthreads;
    if (err) return err;
    if (nnz == NULL) return CS_ERR_ARG;
    *nnz = csr_pass(&p, NULL, NULL, NULL, 0);
    return 0;
}

int cs_tomo2d_nnz(const int64_t *plan, int64_t *nnz, int nthreads)
{
    P p;
    int err = loadf(plan, &p);
    if (err) return err;
    err = nnz_i(&p, plan, nnz, nthreads);
    ft_free(&p);
    return err;
}

static int csr_i(const P *pp, const int64_t *plan, int64_t *indptr, int32_t *indices, uint32_t *data, int64_t nnz, int nthreads)
{
    (void)plan;
    P p = *pp;
    int64_t i, tot;
    int err = 0;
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

int cs_tomo2d_csr(const int64_t *plan, int64_t *indptr, int32_t *indices, uint32_t *data, int64_t nnz, int nthreads)
{
    P p;
    int err = loadf(plan, &p);
    if (err) return err;
    err = csr_i(&p, plan, indptr, indices, data, nnz, nthreads);
    ft_free(&p);
    return err;
}

static int csc_i(const P *pp, const int64_t *plan, int64_t *indptr, int32_t *indices, uint32_t *data, int64_t nnz, int nthreads)
{
    (void)plan;
    P p = *pp;
    int64_t i, tot, nv;
    int err = 0;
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

int cs_tomo2d_csc(const int64_t *plan, int64_t *indptr, int32_t *indices, uint32_t *data, int64_t nnz, int nthreads)
{
    P p;
    int err = loadf(plan, &p);
    if (err) return err;
    err = csc_i(&p, plan, indptr, indices, data, nnz, nthreads);
    ft_free(&p);
    return err;
}

/* ---- masked operators: inputs outside the masks zeroed, plain operator, outputs outside zeroed ---- */

int cs_tomo2d_forward_masked(const int64_t *plan, const int32_t *x, const uint8_t *vmask,
                             const uint8_t *dmask, int64_t *y, int nthreads)
{
    P p;
    int32_t *x2;
    int64_t v, i, nv;
    int err = load(plan, &p);
    if (err) return err;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    nv = (int64_t)p.n0 * p.n1;
    x2 = (int32_t *)malloc(sizeof(int32_t) * (size_t)(nv + 1));
    if (x2 == NULL) return CS_ERR_SPACE;
    for (v = 0; v < nv; v++) x2[v] = (!vmask || vmask[v]) ? x[v] : 0;
    err = cs_tomo2d_forward(plan, x2, y, nthreads);
    free(x2);
    if (!err && dmask) for (i = 0; i < p.nrow; i++) if (!dmask[i]) y[i] = 0;
    return err;
}

int cs_tomo2d_back_masked(const int64_t *plan, const int32_t *y, const uint8_t *vmask,
                          const uint8_t *dmask, int64_t *x, int nthreads)
{
    P p;
    int32_t *y2;
    int64_t v, i, nv;
    int err = load(plan, &p);
    if (err) return err;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    nv = (int64_t)p.n0 * p.n1;
    y2 = (int32_t *)malloc(sizeof(int32_t) * (size_t)(p.nrow + 1));
    if (y2 == NULL) return CS_ERR_SPACE;
    for (i = 0; i < p.nrow; i++) y2[i] = (!dmask || dmask[i]) ? y[i] : 0;
    err = cs_tomo2d_back(plan, y2, x, nthreads);
    free(y2);
    if (!err && vmask) for (v = 0; v < nv; v++) if (!vmask[v]) x[v] = 0;
    return err;
}
