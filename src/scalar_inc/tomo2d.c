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

#define FT_LEN(nb) (4 * ((nb) + 1) * 3)      /* int32 of the table of one angle (at most 4 pieces) */

/* the table of angle a into t; buf: FT_LEN(nb) int32 to hold it, or NULL to allocate */
static int ft_one(const P *p, int a, struct FTs *t, int32_t *buf)
{
    Fr f;
    int64_t av[3], cuts[5], DW = p->DW, one = (int64_t)1 << FB;
    P p24 = *p;
    int i, j, q, n;
    p24.W = 24;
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
    t->tab = buf ? buf : (int32_t *)malloc((size_t)FT_LEN(t->nb) * sizeof(int32_t));
    if (t->tab == NULL) return CS_ERR_SPACE;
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
    return 0;
}

static int ft_make(P *p)
{
    int a;
    p->ft = (struct FTs *)calloc((size_t)p->nangle, sizeof(struct FTs));
    if (p->ft == NULL) return CS_ERR_SPACE;
    for (a = 0; a < p->nangle; a++) if (ft_one(p, a, p->ft + a, NULL)) { ft_free(p); return CS_ERR_SPACE; }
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

int cs_tomo2d_shape(const int64_t *plan, int64_t *shape)
{
    P p;
    int err = load(plan, &p);
    if (err) return err;
    if (shape == NULL) return CS_ERR_ARG;
    shape[0] = p.n0; shape[1] = p.n1; shape[2] = p.nrow; shape[3] = p.nangle;
    shape[4] = p.ndet; shape[5] = p.kind; shape[6] = p.G; shape[7] = p.W;
    return 0;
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

/* A frame of a frames plan: one bin [E0, E0 + DW). The sum of w x, or with xo: xo += w yv. Visits only the lines (rows if |Cq| >= |Sq|, else columns) and
 * on them the voxels with a position in [lo, hi], outside which the weight is 0. */
static int64_t frame_walk(const P *p, const Fr *f, const int32_t *x, int64_t *xo, int64_t yv)
{
    const int rows = llabs(f->Cq) >= llabs(f->Sq), nl = rows ? p->n0 : p->n1, nc = rows ? p->n1 : p->n0;
    const int64_t sc = rows ? 2 * f->Cq : -2 * f->Sq, sl = rows ? -2 * f->Sq : 2 * f->Cq;    /* step along / between lines */
    const int64_t vc = rows ? 1 : p->n1, vl = rows ? p->n1 : 1, as = sc < 0 ? -sc : sc;
    const int64_t Rm = f->R > f->mx ? f->R : f->mx;
    int64_t lo = f->E0 - Rm, hi = f->E0 + p->DW + Rm, sum = 0, l;
    if (p->kind == CS_STRIP_FAST) { lo = f->E0 + f->R - f->ft->nb * p->DW; hi = f->E0 + f->R + p->DW; }
    for (l = 0; l < nl; l++) {
        int64_t t = -(int64_t)(p->n1 - 1) * f->Cq + (int64_t)(p->n0 - 1) * f->Sq + l * sl, c, c0, c1;
        if (sc > 0) { c0 = -floordiv(t - lo, as); c1 = floordiv(hi - t, as); }
        else { c0 = -floordiv(hi - t, as); c1 = floordiv(t - lo, as); }
        if (c0 < 0) c0 = 0;
        if (c1 > nc - 1) c1 = nc - 1;
        for (c = c0, t += c0 * sc; c <= c1; c++, t += sc) {
            int64_t v = l * vl + c * vc;
            if (!p->mask[v]) continue;
            if (xo) xo[v] += weight(p, f, t, 0) * yv;
            else sum += weight(p, f, t, 0) * (int64_t)x[v];
        }
    }
    return sum;
}

static int forward_i(const P *pp, const int64_t *plan, const int32_t *x, int64_t *y, int nthreads)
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
        if (!p.grid) { y[a] = frame_walk(&p, &f, x, NULL, 0); continue; }
        for (k = 0; k < p.ndet; k++) ya[k] = 0;
        if (p.kind == CS_NEAREST || p.kind >= CS_JOSEPH) {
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

int cs_tomo2d_forward(const int64_t *plan, const int32_t *x, int64_t *y, int nthreads)
{
    P p;
    int err = loadf(plan, &p);
    if (err) return err;
    err = forward_i(&p, plan, x, y, nthreads);
    ft_free(&p);
    return err;
}

static int back_i(const P *pp, const int64_t *plan, const int32_t *y, int64_t *x, int nthreads)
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
    if (!p.grid) {
        memset(x, 0, sizeof(int64_t) * (size_t)p.n0 * p.n1);
        for (a = 0; a < p.nangle; a++) { getfr(&p, a, &f); if (y[a]) frame_walk(&p, &f, NULL, x, y[a]); }
        return 0;
    }
    for (r = 0; r < p.n0; r++) {
        int64_t *xr = x + (size_t)r * p.n1;
        for (c = 0; c < p.n1; c++) xr[c] = 0;
        for (a = 0; a < p.nangle; a++) {
            const int32_t *ya = y + (size_t)a * p.ndet;
            int64_t t;
            getfr(&p, a, &f);
            if (p.kind == CS_NEAREST || p.kind >= CS_JOSEPH) {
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

int cs_tomo2d_back(const int64_t *plan, const int32_t *y, int64_t *x, int nthreads)
{
    P p;
    int err = loadf(plan, &p);
    if (err) return err;
    err = back_i(&p, plan, y, x, nthreads);
    ft_free(&p);
    return err;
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

/* ---- helpers of the masked operators of the vectorised libraries (src/avx512, src/avx2, src/cuda) ---- */

/* first / last index in [0, n) with m[i] && (u == NULL || u[i]); n / -1 if none. 8 bytes at a time. */
static __attribute__((unused)) int mk_first(const uint8_t *m, const uint8_t *u, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t a, b = ~(uint64_t)0;
        memcpy(&a, m + i, 8);
        if (u) memcpy(&b, u + i, 8);
        if (a & b) break;
    }
    for (; i < n; i++) if (m[i] && (!u || u[i])) return i;
    return n;
}

static __attribute__((unused)) int mk_last(const uint8_t *m, const uint8_t *u, int n)
{
    int i = n;
    for (; i >= 8; i -= 8) {
        uint64_t a, b = ~(uint64_t)0;
        memcpy(&a, m + i - 8, 8);
        if (u) memcpy(&b, u + i - 8, 8);
        if (a & b) break;
    }
    for (i--; i >= 0; i--) if (m[i] && (!u || u[i])) return i;
    return -1;
}

/* bounding box of the voxels in the plan mask and vm (NULL = all); *r1 < *r0 if there are none */
static __attribute__((unused)) void mk_box(const P *p, const uint8_t *vm, int *r0, int *r1, int *c0, int *c1)
{
    int r, lo, hi;
    *r0 = p->n0; *r1 = -1; *c0 = p->n1; *c1 = -1;
    for (r = 0; r < p->n0; r++) {
        const uint8_t *m = p->mask + (size_t)r * p->n1, *u = vm ? vm + (size_t)r * p->n1 : NULL;
        lo = mk_first(m, u, p->n1);
        if (lo == p->n1) continue;
        hi = mk_last(m, u, p->n1);
        if (r < *r0) *r0 = r;
        *r1 = r;
        if (lo < *c0) *c0 = lo;
        if (hi > *c1) *c1 = hi;
    }
}

/* data mask: alist[nact] = the angles with a selected row, klo / khi[a] = first / last selected bin of angle a
 * (arrays of nangle). Returns nact. */
static __attribute__((unused)) int mk_angles(const P *p, const uint8_t *dm, int *alist, int *klo, int *khi)
{
    int a, n = 0;
    for (a = 0; a < p->nangle; a++) {
        const uint8_t *d = dm + (size_t)a * p->ndet;
        int lo = mk_first(d, NULL, p->ndet);
        klo[a] = lo; khi[a] = lo == p->ndet ? -1 : mk_last(d, NULL, p->ndet);
        if (khi[a] >= 0) alist[n++] = a;
    }
    return n;
}

/* 0 if no voxel of rows [ra, rb] x cols [ca, cb] can have weight in a bin of [klo, khi] at the angle with frame slot s */
static __attribute__((unused)) int mk_reach(const P *p, const int64_t *s, int ra, int rb, int ca, int cb, int klo, int khi)
{
    int64_t Cq = s[F_CQ], Sq = s[F_SQ], Rm = s[F_R] > s[F_MX] ? s[F_R] : s[F_MX], E0 = s[F_E0], tmin = 0, tmax = 0, t;
    int i;
    for (i = 0; i < 4; i++) {
        t = (int64_t)(2 * ((i & 1) ? cb : ca) - (p->n1 - 1)) * Cq + (int64_t)((p->n0 - 1) - 2 * ((i & 2) ? rb : ra)) * Sq;
        if (i == 0 || t < tmin) tmin = t;
        if (i == 0 || t > tmax) tmax = t;
    }
    /* bins with weight lie in floor((t - Rm - E0) / DW) .. floor((t + Rm - E0) / DW); one spare bin each side */
    return !(floordiv(tmax + Rm - E0, p->DW) + 1 < klo || floordiv(tmin - Rm - E0, p->DW) - 1 > khi);
}
