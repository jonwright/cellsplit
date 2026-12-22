/* AVX2 + FMA forward / back for cellsplit/tomo2d.h: the loop design of src/avx512/tomo2d.c with 8 int32
 * lanes (no AVX-512 instruction). Differences: masks are vectors (cmp + blendv / and / sub of -1);
 * a window is two loaded 8-entry vectors (16 entries) and a permute is two vpermd + blendv; gathers
 * (vpgatherdd) where the spread exceeds 16 entries. plan, bounds, csr, csc and the fallback
 * (cs_sc_forward / cs_sc_back) are the code of src/scalar_inc/tomo2d.c. Results are bit-identical
 * to scalar_inc and do not depend on nthreads.
 * back: tiles of TRH x TCW voxels (one OpenMP task each), angles in chunks of AC; lanes = 8 voxels of a row.
 * forward: one OpenMP task per angle, lanes = 8 bins. */
#include <immintrin.h>
#include <omp.h>
#include <stdlib.h>
#include <string.h>
#define cs_tomo2d_forward cs_sc_forward
#define cs_tomo2d_back cs_sc_back
#define cs_tomo2d_forward_masked cs_sc_forward_masked
#define cs_tomo2d_back_masked cs_sc_back_masked
#include "../scalar_inc/tomo2d.c"
#undef cs_tomo2d_forward
#undef cs_tomo2d_back
#undef cs_tomo2d_forward_masked
#undef cs_tomo2d_back_masked
#ifdef CS_ISA_PREFIX      /* built into libcellsplit.so, called by src/cpu/dispatch.c */
#include "../cpu/isa_ops.h"
#endif

#define AI static inline __attribute__((always_inline))
typedef __m256i V;

#define BP 4          /* y bins of zero padding at the left (and right when no window) */
#define YR 40         /* right padding of y rows when windows are used */
#define FP 16         /* zero columns at the left of every x line */
#define XR 48         /* ... and at the right */
#define NVMAX 8
#ifndef CS_WIN      /* 1: y / x windows + permutes where the spread allows, 0: gathers only */
#define CS_WIN 1
#endif
#define TCW 64
#define TRH 8
#define TCH (TCW / 8)
#define AC 64

AI V set1(int32_t x) { return _mm256_set1_epi32(x); }
AI V vzero(void) { return _mm256_setzero_si256(); }

/* (v * (hi:lo)) >> sh in each 32-bit lane (the shifted value must fit 32 bits, as in the CUDA code) */
AI V mulc_shr(V v, V lo, V hi, int sm, __m128i sh)
{
    V vo = _mm256_srli_epi64(v, 32);
    V e = _mm256_mul_epu32(v, lo), o = _mm256_mul_epu32(vo, lo);
    if (!sm) {
        e = _mm256_add_epi64(e, _mm256_slli_epi64(_mm256_mul_epu32(v, hi), 32));
        o = _mm256_add_epi64(o, _mm256_slli_epi64(_mm256_mul_epu32(vo, hi), 32));
    }
    e = _mm256_srl_epi64(e, sh); o = _mm256_srl_epi64(o, sh);
    return _mm256_blend_epi32(e, _mm256_slli_epi64(o, 32), 0xAA);
}

AI V mulvv_shr(V a, V b, __m128i sh)
{
    V e = _mm256_mul_epu32(a, b);
    V o = _mm256_mul_epu32(_mm256_srli_epi64(a, 32), _mm256_srli_epi64(b, 32));
    e = _mm256_srl_epi64(e, sh); o = _mm256_srl_epi64(o, sh);
    return _mm256_blend_epi32(e, _mm256_slli_epi64(o, 32), 0xAA);
}

/* acc += w * y as int64 over the even (ae) and odd (ao) 32-bit lanes; w < 2^31 */
AI void macc(V w, V y, V *ae, V *ao)
{
    *ae = _mm256_add_epi64(*ae, _mm256_mul_epi32(w, y));
    *ao = _mm256_add_epi64(*ao, _mm256_mul_epi32(_mm256_srli_epi64(w, 32), _mm256_srli_epi64(y, 32)));
}

/* int16 path: weights (< 2^15 when W <= 14) and values (|v| <= 32767) as int16 pairs, one vpmaddwd + int32 add
 * per 8 lanes = two exact products summed into an int32 lane (no VNNI on AVX2). The int32 lanes are widened
 * into the int64 even / odd accumulators before they can overflow: every pair-op adds at most 2 wmax vmax in
 * absolute value, so after wint ops of 2^31 / (2 wmax vmax) / ops-per-step steps. */
AI V pk2(V lo, V hi) { return _mm256_blend_epi16(lo, _mm256_slli_epi32(hi, 16), 0xAA); }
AI V dp2(V acc, V w, V y) { return _mm256_add_epi32(acc, _mm256_madd_epi16(w, y)); }

AI void widen(V *a3, V *ae, V *ao)
{
    V s = _mm256_srai_epi32(*a3, 31);
    *ae = _mm256_add_epi64(*ae, _mm256_blend_epi32(*a3, _mm256_shuffle_epi32(s, 0xA0), 0xAA));
    *ao = _mm256_add_epi64(*ao, _mm256_blend_epi32(_mm256_shuffle_epi32(*a3, 0xF5), _mm256_shuffle_epi32(s, 0xF5), 0xAA));
    *a3 = vzero();
}

/* steps (angles or lines) between widenings for ops pair-ops per step; 0 = int16 path not usable */
static int i16_interval(const P *p, const int64_t *plan, int64_t vmax, int ops)
{
    const int64_t *fr = plan + plan[H_OFFF];
    int64_t wmax = (int64_t)1 << p->W, a, nsafe;
    const char *e = getenv("CELLSPLIT_NO_I16");
    if (p->W > 14 || vmax > 32767 || (e != NULL && e[0] == '1')) return 0;
    if (p->kind == CS_LINE)
        for (a = 0; a < p->nangle; a++) if (fr[(size_t)FSLOT * a + F_HMX] > wmax) wmax = fr[(size_t)FSLOT * a + F_HMX];
    if (wmax >= 32768) return 0;
    nsafe = (((int64_t)1 << 31) - 1) / (2 * wmax * (vmax > 0 ? vmax : 1));
    return (int)(nsafe / ops > 1000000 ? 1000000 : nsafe / ops);
}

/* per-angle constants broadcast to vectors */
typedef struct {
    V R, r, R2, r2, mn, RMNl, RMNh, RMXl, RMXh, HMX, edge, DW, one, half, mx2, RJl, RJh;
    __m128i shK, shK1, shW, shW1;
    int sm, smj;
    const struct AT *at;
} WC;

static void wc_make(WC *c, const P *p, const int64_t *s)
{
    c->R = set1((int32_t)s[F_R]); c->r = set1((int32_t)s[F_r]);
    c->R2 = set1(2 * (int32_t)s[F_R]); c->r2 = set1(2 * (int32_t)s[F_r]);
    c->mn = set1((int32_t)s[F_MN]);
    c->RMNl = set1((int32_t)s[F_RMN]); c->RMNh = set1((int32_t)(s[F_RMN] >> 32));
    c->RMXl = set1((int32_t)s[F_RMX]); c->RMXh = set1((int32_t)(s[F_RMX] >> 32));
    c->HMX = set1((int32_t)s[F_HMX]); c->edge = set1(s[F_MN] == 0 ? (int32_t)(s[F_HMX] >> 1) : 0);
    c->DW = set1((int32_t)p->DW); c->one = set1((int32_t)((int64_t)1 << p->W));
    c->half = set1((int32_t)((int64_t)1 << (p->W - 1)));
    c->mx2 = set1((int32_t)(2 * s[F_MX]));
    c->RJl = set1((int32_t)s[F_RJ]); c->RJh = set1((int32_t)(s[F_RJ] >> 32));
    c->shK = _mm_cvtsi32_si128(p->K); c->shK1 = _mm_cvtsi32_si128(p->K + 1);
    c->shW = _mm_cvtsi32_si128(p->W); c->shW1 = _mm_cvtsi32_si128(p->W + 1);
    c->sm = ((s[F_RMN] | s[F_RMX]) >> 32) == 0;
    c->smj = (s[F_RJ] >> 32) == 0;
}

AI V vnot(V a) { return _mm256_xor_si256(a, _mm256_set1_epi32(-1)); }
AI V vgt(V a, V b) { return _mm256_cmpgt_epi32(a, b); }
AI V vlt(V a, V b) { return _mm256_cmpgt_epi32(b, a); }
AI V vle(V a, V b) { return vnot(vgt(a, b)); }
AI V vge(V a, V b) { return vnot(vlt(a, b)); }
AI V veq(V a, V b) { return _mm256_cmpeq_epi32(a, b); }
AI V vgeu(V a, V b) { return _mm256_cmpeq_epi32(_mm256_max_epu32(a, b), a); }
AI V vltu(V a, V b) { return vnot(vgeu(a, b)); }
AI V vsel(V m, V a, V b) { return _mm256_blendv_epi8(a, b, m); }   /* m ? b : a */
AI V vand(V m, V a) { return _mm256_and_si256(m, a); }
AI V vneg(V a) { return _mm256_sub_epi32(vzero(), a); }
/* 16 entries from two loaded windows: ix in [0, 16) */
AI V perm2(V w0, V w1, V ix)
{
    return vsel(vgt(ix, set1(7)), _mm256_permutevar8x32_epi32(w0, ix), _mm256_permutevar8x32_epi32(w1, ix));
}

/* ---- CS_STRIP_FAST (oracle/fast_tomo2d.py v2), the design of src/avx512/tomo2d.c with 8 int32 lanes.
 * Per voxel F = floor(rem 2^16 / DW) (double: exact for DW < 2^30), piece = 3 compares, xn = ((F - s) M) >> 16,
 * edges j = 1 .. NB - 1: c0 + ((xn (c1 + ((xn c2) >> 15))) >> 15) with the c's by vpermd from the piece index
 * (two 8-entry vectors per edge: c0 | c1 and c2), the clamped running max; w_j = Phi_{j+1} - Phi_j. ---- */
#define NBF 8
struct AT {
    int32_t brk[8];         /* breakpoints 1..3 of the pieces, minus 1 (INT32_MAX when unused) */
    int32_t sM[8];          /* lanes 0..3: piece starts, lanes 4..7: M */
    int32_t c[NBF - 1][16]; /* edge j: lanes 0..3 c0 (2^W from the edge nb on), 4..7 c1, 8..11 c2 */
    int32_t oneW;           /* 2^W */
    int32_t pw;             /* DW = 2^pw: F = rem shifted by pw - 16; -1 otherwise */
    double rf;              /* 2^16 / DW */
} __attribute__((aligned(64)));
typedef struct AT AT;

/* the vectors of one angle from its table t (nb <= NBF, 2 <= DW < 2^30); *o was zeroed */
static void at_one(const P *p, const struct FTs *t, AT *o)
{
    int q, j;
    for (q = 0; q < 8; q++) o->brk[q] = INT32_MAX;
    for (q = 0; q < t->np; q++) {
        if (q > 0) o->brk[q - 1] = (int32_t)t->s[q] - 1;
        o->sM[q] = (int32_t)t->s[q];
        o->sM[q + 4] = (int32_t)t->M[q];
    }
    for (j = 1; j < NBF; j++)
        for (q = 0; q < 4; q++) {
            int32_t c0 = (int32_t)((int64_t)1 << p->W), c1 = 0, c2 = 0;
            if (j < t->nb && q < t->np) {
                const int32_t *c = t->tab + ((size_t)q * (t->nb + 1) + j) * 3;
                c0 = c[0]; c1 = c[1]; c2 = c[2];
            }
            o->c[j - 1][q] = c0; o->c[j - 1][q + 4] = c1; o->c[j - 1][q + 8] = c2;
        }
    o->oneW = (int32_t)((int64_t)1 << p->W);
    o->pw = (p->DW & (p->DW - 1)) == 0 ? __builtin_ctzll((unsigned long long)p->DW) : -1;
    o->rf = 65536.0 / (double)p->DW;
}

/* tables for every angle, NULL when the fast paths do not apply (the callers fall back to scalar) */
static AT *at_make(const P *p)
{
    int a;
    AT *at;
    if (p->ft == NULL || p->DW < 2 || p->DW >= ((int64_t)1 << 30)) return NULL;
    for (a = 0; a < p->nangle; a++) if (p->ft[a].nb > NBF) return NULL;
    at = (AT *)_mm_malloc(sizeof(AT) * (size_t)p->nangle, 64);
    if (at == NULL) return NULL;
    memset(at, 0, sizeof(AT) * (size_t)p->nangle);
    for (a = 0; a < p->nangle; a++) at_one(p, p->ft + a, at + a);
    return at;
}

/* rem: the offset in the first bin (0 <= rem < DW, int32 lanes); w[0 .. NB-1]: the weights (int32 lanes) */
AI void fastw(const AT *t, V rem, int NB, V *w)
{
    V F, xn, one = set1(t->oneW), prev = vzero(), pv = vzero(), four = set1(4), p4, sM;
    int j;
    if (t->pw >= 0) {
        F = t->pw >= 16 ? _mm256_srl_epi32(rem, _mm_cvtsi32_si128(t->pw - 16)) : _mm256_sll_epi32(rem, _mm_cvtsi32_si128(16 - t->pw));
    } else {
        __m256d rf = _mm256_set1_pd(t->rf), bias = _mm256_set1_pd(0x1p-33);
        __m128i Fl = _mm256_cvttpd_epi32(_mm256_fmadd_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(rem)), rf, bias));
        __m128i Fh = _mm256_cvttpd_epi32(_mm256_fmadd_pd(_mm256_cvtepi32_pd(_mm256_extracti128_si256(rem, 1)), rf, bias));
        F = _mm256_inserti128_si256(_mm256_castsi128_si256(Fl), Fh, 1);
    }
    sM = _mm256_load_si256((const V *)t->sM);
    pv = _mm256_sub_epi32(pv, vgt(F, set1(t->brk[0])));
    pv = _mm256_sub_epi32(pv, vgt(F, set1(t->brk[1])));
    pv = _mm256_sub_epi32(pv, vgt(F, set1(t->brk[2])));
    p4 = _mm256_add_epi32(pv, four);
    xn = _mm256_srli_epi32(_mm256_mullo_epi32(_mm256_sub_epi32(F, _mm256_permutevar8x32_epi32(sM, pv)),
                           _mm256_permutevar8x32_epi32(sM, p4)), 16);
    for (j = 1; j < NB; j++) {
        V Ca = _mm256_load_si256((const V *)t->c[j - 1]), Cb = _mm256_load_si256((const V *)(t->c[j - 1] + 8)), cur, m, v;
        m = _mm256_srai_epi32(_mm256_mullo_epi32(xn, _mm256_permutevar8x32_epi32(Cb, pv)), 15);
        v = _mm256_srai_epi32(_mm256_mullo_epi32(xn, _mm256_add_epi32(_mm256_permutevar8x32_epi32(Ca, p4), m)), 15);
        v = _mm256_add_epi32(v, _mm256_permutevar8x32_epi32(Ca, pv));
        cur = _mm256_min_epi32(_mm256_max_epi32(v, prev), one);
        w[j - 1] = _mm256_sub_epi32(cur, prev);
        prev = cur;
    }
    w[NB - 1] = _mm256_sub_epi32(one, prev);
}

/* phi (oracle Frame.phi) for u <= 0 */
AI V phin_v(V un, const WC *c, int sm)
{
    V v = _mm256_add_epi32(un, c->R);
    V mz = vle(un, vneg(c->R)), mA = vlt(un, vneg(c->r));
    V q1 = mulc_shr(v, c->RMNl, c->RMNh, sm, c->shK);
    V q2 = mulc_shr(v, c->RMXl, c->RMXh, sm, c->shK);
    V resA = mulvv_shr(q1, q2, c->shW1);
    V t = _mm256_sub_epi32(_mm256_add_epi32(v, v), c->mn);
    V resB = mulc_shr(t, c->RMXl, c->RMXh, sm, c->shK1);
    return _mm256_andnot_si256(mz, vsel(mA, resB, resA));
}

AI V phi_v(V u, const WC *c, int sm)
{
    V un = vneg(_mm256_abs_epi32(u));
    V pn = phin_v(un, c, sm);
    V mp = vgt(u, vzero()), mz = veq(u, vzero());
    V res = vsel(mp, pn, _mm256_sub_epi32(c->one, pn));
    return vsel(mz, res, c->half);
}

/* chord (oracle chord / _chord2) of the doubled position s2 */
AI V chv_v(V s2, const WC *c, int sm)
{
    V u = vneg(_mm256_abs_epi32(s2));
    V mz = vlt(u, vneg(c->R2)), me = veq(u, vneg(c->R2)), mA = vlt(u, vneg(c->r2));
    V q1 = mulc_shr(_mm256_add_epi32(u, c->R2), c->RMNl, c->RMNh, sm, c->shK1);
    V resA = mulc_shr(q1, c->HMX, vzero(), 1, c->shW);
    V res = vsel(mA, c->HMX, resA);
    res = vsel(me, res, c->edge);
    return _mm256_andnot_si256(mz, res);
}

/* weight of a voxel at e0 - t = u0 to the bin [e0, e0 + DW) */
AI V wgt_v(int kind, V u0, const WC *c, int sm)
{
    V u1 = _mm256_add_epi32(u0, c->DW);
    if (kind == CS_STRIP) return _mm256_sub_epi32(phi_v(u1, c, sm), phi_v(u0, c, sm));
    if (kind == CS_LINE) return chv_v(_mm256_add_epi32(u0, u1), c, sm);
    return vand(vand(vle(u0, vzero()), vgt(u1, vzero())), c->one);
}

/* JOSEPH hat at a doubled offset s2 */
AI V jw_v(V s2, const WC *c)
{
    V a = _mm256_abs_epi32(s2);
    V v = vand(vltu(a, c->mx2), _mm256_sub_epi32(c->mx2, a));
    return c->smj ? mulc_shr(v, c->RJl, vzero(), 1, c->shK1) : mulc_shr(v, c->RJl, c->RJh, 0, c->shK1);
}

AI void store_acc(V e, V o, int64_t *dst, int n)
{
    int64_t te[4] __attribute__((aligned(32))), to[4] __attribute__((aligned(32))), i;
    _mm256_store_si256((V *)te, e); _mm256_store_si256((V *)to, o);
    for (i = 0; i < n; i++) dst[i] = (i & 1) ? to[i >> 1] : te[i >> 1];
}

/* ---- limits shared with the CUDA code: int32 positions ---- */
static int64_t rmax_of(const int64_t *plan, int kind, int nangle)
{
    const int64_t *fr = plan + plan[H_OFFF];
    int64_t rm = 0;
    int a;
    for (a = 0; a < nangle; a++) {
        int64_t R = fr[(size_t)FSLOT * a + (kind == CS_JOSEPH ? F_MX : F_R)];
        if (R > rm) rm = R;
    }
    return rm;
}

static int fits32(const P *p, int64_t rm)
{
    return p->G <= 28 && p->DW > 1 && p->DW + 64 * rm < ((int64_t)1 << 31);
}

static int nthr(int nthreads) { return nthreads > 0 ? nthreads : omp_get_max_threads(); }

/* the scalar fallbacks, masked or not */
static int sc_fwd(const int64_t *plan, const int32_t *x, const uint8_t *vm, const uint8_t *dm, int64_t *y, int nthreads)
{
    return vm || dm ? cs_sc_forward_masked(plan, x, vm, dm, y, nthreads) : cs_sc_forward(plan, x, y, nthreads);
}

static int sc_back(const int64_t *plan, const int32_t *y, const uint8_t *vm, const uint8_t *dm, int64_t *x, int nthreads)
{
    return vm || dm ? cs_sc_back_masked(plan, y, vm, dm, x, nthreads) : cs_sc_back(plan, y, x, nthreads);
}

/* ================= back ================= */
typedef struct {
    int n0, n1, ndet, nangle, kind, nb_bins, al, W, K;
    const AT *at;
    int64_t DW, U;
    uint32_t U32, recip32, mask32;
    int us, ystride, usewin, wint;   /* wint > 0: int16 path, yp holds pairs (y[k], y[k+1]) */
    const int64_t *fr;
    const uint8_t *mask;
    const int32_t *yp;
    int64_t *x;
    const uint8_t *vm;           /* voxel mask (NULL = all) */
    int r0, r1, c0, c1;          /* bounding box of the voxels in both masks */
    int nact;                    /* angles to do: alist[nact] (NULL: all of them) */
    const int *alist, *klo, *khi;   /* data mask: selected bin range per angle (NULL: no data mask) */
} BK;

/* NB bins per voxel-angle (1 NEAREST, 2 JOSEPH, 2-4 STRIP / LINE) or 0 if the fast path does not apply */
static void bias_range(const int64_t *s, int al, int64_t *lo, int64_t *hi)
{
    int64_t c = 2 * al * s[F_CQ] * (TCW - 1), t = -2 * al * s[F_SQ] * (TRH - 1);
    *lo = (c < 0 ? c : 0) + (t < 0 ? t : 0);
    *hi = (c > 0 ? c : 0) + (t > 0 ? t : 0);
}

static int back_ok(const P *p, const int64_t *plan, BK *b)
{
    const int64_t *fr = plan + plan[H_OFFF];
    int64_t rm = rmax_of(plan, p->kind, p->nangle), U;
    int nb, al = p->kind == CS_JOSEPH ? 2 : 1, a;
    if (!fits32(p, rm)) return 0;
    if (p->kind == CS_JOSEPH) { if (rm > p->DW || p->DW >= ((int64_t)1 << 29)) return 0; nb = 2; U = 2 * p->DW; }
    else { U = p->DW; nb = p->kind == CS_NEAREST ? 1 : (int)(2 * rm / p->DW) + 2; }
    if (nb > BP) return 0;
    /* per angle the offsets al 2 (dx Cq - dy Sq) of a tile lie in [lo, hi]; fr = fb + bias + offset
     * needs bias >= -lo (a multiple of U) and fr < 2^32 */
    for (a = 0; a < p->nangle; a++) {
        int64_t lo, hi;
        bias_range(fr + (size_t)FSLOT * a, al, &lo, &hi);
        if (((-lo + U - 1) / U + 1) * U + hi + U >= ((int64_t)1 << 32) || (-lo / U) >= ((int64_t)1 << 28)) return 0;
    }
    b->U = U; b->al = al; b->nb_bins = nb;
    b->U32 = (uint32_t)U; b->recip32 = (uint32_t)(((uint64_t)1 << 32) / (uint64_t)U);
    b->us = (U & (U - 1)) == 0 ? __builtin_ctzll((unsigned long long)U) : -1;
    b->mask32 = (uint32_t)(U - 1);
    return nb;
}

/* one 16-voxel vector, one angle. fr = fb + bias + position offset (u32 lanes), kbv = kb - nbias (+1 JOSEPH) */
AI void bchunk(const BK *b, int kind, int NB, int sm, int win, int dec, int i16, const WC *c, V fr, V kbv,
               const int32_t *yrow, V *ae, V *ao, V *a3)
{
    V q, rem, k, idx = vzero(), w0 = vzero(), w1 = vzero();
    if (b->us >= 0) {
        q = _mm256_srl_epi32(fr, _mm_cvtsi32_si128(b->us));
        rem = _mm256_and_si256(fr, set1((int32_t)b->mask32));
    } else {
        V rc = set1((int32_t)b->recip32), Uv = set1((int32_t)b->U32), m;
        V e = _mm256_mul_epu32(fr, rc), o = _mm256_mul_epu32(_mm256_srli_epi64(fr, 32), rc);
        q = _mm256_blend_epi32(_mm256_srli_epi64(e, 32), o, 0xAA);
        rem = _mm256_sub_epi32(fr, _mm256_mullo_epi32(q, Uv));
        m = vgeu(rem, Uv);
        rem = _mm256_sub_epi32(rem, vand(m, Uv));
        q = _mm256_sub_epi32(q, m);
    }
    k = _mm256_add_epi32(kbv, q);
    k = _mm256_min_epi32(_mm256_max_epi32(k, set1(-BP)), set1(b->ndet));
    if (win) {
        int km = dec ? _mm256_extract_epi32(k, 7) : _mm256_extract_epi32(k, 0);
        idx = _mm256_sub_epi32(k, set1(km));
        w0 = _mm256_loadu_si256((const V *)(yrow + km));
        w1 = _mm256_loadu_si256((const V *)(yrow + km + 8));
    }
#define YF(j) (win ? perm2(w0, w1, _mm256_add_epi32(idx, set1(j))) \
                   : _mm256_i32gather_epi32((const int *)yrow, _mm256_add_epi32(k, set1(j)), 4))
    if (i16) {
        if (kind == CS_NEAREST) {
            *a3 = dp2(*a3, c->one, YF(0));
        } else if (kind == CS_JOSEPH) {
            V d0 = _mm256_sub_epi32(_mm256_sub_epi32(set1((int32_t)b->U32), c->mx2), rem);
            V d1 = _mm256_add_epi32(d0, set1((int32_t)b->U32));
            *a3 = dp2(*a3, pk2(jw_v(d0, c), jw_v(d1, c)), YF(0));
        } else {
            V u = _mm256_sub_epi32(_mm256_sub_epi32(vzero(), c->R), rem), w[4];
            int j;
            if (kind == CS_STRIP_FAST) {
                fastw(c->at, rem, NB, w);
            } else if (kind == CS_STRIP) {
                V prev = phi_v(u, c, sm);
                for (j = 0; j < NB; j++) {
                    V cur;
                    u = _mm256_add_epi32(u, c->DW);
                    cur = phi_v(u, c, sm);
                    w[j] = _mm256_sub_epi32(cur, prev);
                    prev = cur;
                }
            } else {
                for (j = 0; j < NB; j++) { w[j] = wgt_v(CS_LINE, u, c, sm); u = _mm256_add_epi32(u, c->DW); }
            }
            *a3 = dp2(*a3, pk2(w[0], w[1]), YF(0));
            if (NB > 2) *a3 = dp2(*a3, pk2(w[2], NB > 3 ? w[3] : vzero()), YF(2));
        }
    } else if (kind == CS_NEAREST) {
        macc(c->one, YF(0), ae, ao);
    } else if (kind == CS_JOSEPH) {
        V d0 = _mm256_sub_epi32(_mm256_sub_epi32(set1((int32_t)b->U32), c->mx2), rem);
        V d1 = _mm256_add_epi32(d0, set1((int32_t)b->U32));
        macc(jw_v(d0, c), YF(0), ae, ao);
        macc(jw_v(d1, c), YF(1), ae, ao);
    } else if (kind == CS_STRIP_FAST) {
        V w[4];
        int j;
        fastw(c->at, rem, NB, w);
        for (j = 0; j < NB; j++) macc(w[j], YF(j), ae, ao);
    } else if (kind == CS_STRIP) {
        V u = _mm256_sub_epi32(_mm256_sub_epi32(vzero(), c->R), rem), prev = phi_v(u, c, sm);
        int j;
        for (j = 0; j < NB; j++) {
            V cur;
            u = _mm256_add_epi32(u, c->DW);
            cur = phi_v(u, c, sm);
            macc(_mm256_sub_epi32(cur, prev), YF(j), ae, ao);
            prev = cur;
        }
    } else {
        V u = _mm256_sub_epi32(_mm256_sub_epi32(vzero(), c->R), rem);
        int j;
        for (j = 0; j < NB; j++) {
            macc(wgt_v(CS_LINE, u, c, sm), YF(j), ae, ao);
            u = _mm256_add_epi32(u, c->DW);
        }
    }
#undef YF
}

AI void brows(const BK *b, int kind, int NB, int sm, int win, int dec, int i16, const WC *c, uint32_t fb, int32_t kb,
              int32_t al2C, int32_t al2S, const int32_t *yrow, V *ae, V *ao, V *a3)
{
    V lane = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), set1(al2C));
    V kbv = set1(kb), stp = set1(8 * al2C);
    int dy, ch;
    for (dy = 0; dy < TRH; dy++) {
        V fr = _mm256_add_epi32(set1((int32_t)fb - dy * al2S), lane);
        for (ch = 0; ch < TCH; ch++) {
            bchunk(b, kind, NB, sm, win, dec, i16, c, fr, kbv, yrow, &ae[dy * TCH + ch], &ao[dy * TCH + ch], &a3[dy * TCH + ch]);
            fr = _mm256_add_epi32(fr, stp);
        }
    }
}

AI void back_tile_k(const BK *b, const P *p, int kind, int NB, int tr, int tc)
{
    V ae[TRH * TCH], ao[TRH * TCH], a3[TRH * TCH];
    int cnt = 0;
    uint32_t fbs[AC];
    int32_t kbs[AC];
    int rb = tr * TRH, cb = tc * TCW, a0, j, i, dy, ch;
    const int al = kind == CS_JOSEPH ? 2 : 1;
    for (i = 0; i < TRH * TCH; i++) ae[i] = ao[i] = a3[i] = vzero();
    for (a0 = 0; a0 < b->nact; a0 += AC) {
        int na = b->nact - a0 < AC ? b->nact - a0 : AC;
        int aj[AC], use[AC];
        for (j = 0; j < na; j++) {
            int a = b->alist ? b->alist[a0 + j] : a0 + j;
            const int64_t *s = b->fr + (size_t)FSLOT * a;
            int64_t R = kind == CS_JOSEPH ? s[F_MX] : s[F_R], E0 = s[F_E0];
            int64_t Tb = (int64_t)(2 * cb - (b->n1 - 1)) * s[F_CQ] + (int64_t)((b->n0 - 1) - 2 * rb) * s[F_SQ];
            int64_t be = kind == CS_JOSEPH ? 2 * E0 + b->DW + 2 * R : (kind == CS_NEAREST ? E0 : E0 + R);
            int64_t P_ = al * Tb - be, kq, fb, lo, hi, nbA;
            bias_range(s, al, &lo, &hi);
            nbA = (-lo + b->U - 1) / b->U;
            if (b->us >= 0) { kq = P_ >> b->us; fb = P_ & (b->U - 1); }
            else { kq = floordiv(P_, b->U); fb = P_ - kq * b->U; }
            fbs[j] = (uint32_t)(fb + nbA * b->U);
            kbs[j] = (int32_t)(kq - nbA + (kind == CS_JOSEPH ? 1 : 0));
            aj[j] = a;
            /* data mask: the bins this tile (clamped to the box) can reach hold a selected row? */
            use[j] = !b->klo || mk_reach(p, s, rb > b->r0 ? rb : b->r0, rb + TRH - 1 < b->r1 ? rb + TRH - 1 : b->r1,
                                         cb > b->c0 ? cb : b->c0, cb + TCW - 1 < b->c1 ? cb + TCW - 1 : b->c1, b->klo[a], b->khi[a]);
        }
        for (j = 0; j < na; j++) {
            const int64_t *s = b->fr + (size_t)FSLOT * aj[j];
            const int32_t *yrow = b->yp + (size_t)aj[j] * b->ystride + BP;
            int32_t al2C = (int32_t)(2 * al * s[F_CQ]), al2S = (int32_t)(2 * al * s[F_SQ]);
            int win = b->usewin && (7 * (int64_t)(al2C < 0 ? -al2C : al2C)) / b->U + NB <= 15;
            int dec = al2C < 0;
            WC c;
            if (!use[j]) continue;
            wc_make(&c, p, s);
            c.at = b->at ? b->at + aj[j] : NULL;
#define BR(SM, WIN, I16) brows(b, kind, NB, SM, WIN, dec, I16, &c, fbs[j], kbs[j], al2C, al2S, yrow, ae, ao, a3)
            if (b->wint) {
                if (c.sm) { if (win) BR(1, 1, 1); else BR(1, 0, 1); }
                else { if (win) BR(0, 1, 1); else BR(0, 0, 1); }
                if (++cnt == b->wint) { for (i = 0; i < TRH * TCH; i++) widen(&a3[i], &ae[i], &ao[i]); cnt = 0; }
            } else if (c.sm) {
                if (win) BR(1, 1, 0); else BR(1, 0, 0);
            } else {
                if (win) BR(0, 1, 0); else BR(0, 0, 0);
            }
#undef BR
        }
    }
    if (b->wint) for (i = 0; i < TRH * TCH; i++) widen(&a3[i], &ae[i], &ao[i]);
    for (dy = 0; dy < TRH; dy++) {
        int r = rb + dy;
        if (r >= b->n0) continue;
        for (ch = 0; ch < TCH; ch++) {
            int c0 = cb + ch * 8, n = b->n1 - c0 > 8 ? 8 : b->n1 - c0, i2;
            int64_t tmp[8];
            if (n <= 0) continue;
            store_acc(ae[dy * TCH + ch], ao[dy * TCH + ch], tmp, n);
            for (i2 = 0; i2 < n; i2++) {
                size_t v = (size_t)r * b->n1 + c0 + i2;
                b->x[v] = b->mask[v] && (!b->vm || b->vm[v]) ? tmp[i2] : 0;
            }
        }
    }
}

static void back_tile(const BK *b, const P *p, int tr, int tc)
{
    int rb = tr * TRH, cb = tc * TCW, r, c, any = 0;
    for (r = rb; r < rb + TRH && r < b->n0 && !any; r++)
        for (c = cb; c < cb + TCW && c < b->n1; c++) if (b->mask[(size_t)r * b->n1 + c] && (!b->vm || b->vm[(size_t)r * b->n1 + c])) { any = 1; break; }
    if (!any) {
        for (r = rb; r < rb + TRH && r < b->n0; r++)
            for (c = cb; c < cb + TCW && c < b->n1; c++) b->x[(size_t)r * b->n1 + c] = 0;
        return;
    }
    switch (b->kind) {
    case CS_NEAREST: back_tile_k(b, p, CS_NEAREST, 1, tr, tc); break;
    case CS_JOSEPH: back_tile_k(b, p, CS_JOSEPH, 2, tr, tc); break;
    case CS_STRIP_FAST:
        if (b->nb_bins == 2) back_tile_k(b, p, CS_STRIP_FAST, 2, tr, tc);
        else if (b->nb_bins == 3) back_tile_k(b, p, CS_STRIP_FAST, 3, tr, tc);
        else back_tile_k(b, p, CS_STRIP_FAST, 4, tr, tc);
        break;
    case CS_STRIP:
        if (b->nb_bins == 2) back_tile_k(b, p, CS_STRIP, 2, tr, tc);
        else if (b->nb_bins == 3) back_tile_k(b, p, CS_STRIP, 3, tr, tc);
        else back_tile_k(b, p, CS_STRIP, 4, tr, tc);
        break;
    default:
        if (b->nb_bins == 2) back_tile_k(b, p, CS_LINE, 2, tr, tc);
        else if (b->nb_bins == 3) back_tile_k(b, p, CS_LINE, 3, tr, tc);
        else back_tile_k(b, p, CS_LINE, 4, tr, tc);
    }
}

static int back_core(const AT *at, const int64_t *plan, const int32_t *y, int64_t *x, int nthreads,
                     const uint8_t *vm, const uint8_t *dm)
{
    P p;
    BK b;
    int err = load(plan, &p), nt, ntr, ntc, t, tr0, tr1, tc0, tc1;
    int64_t bnd[2], i, bad = 0;
    int32_t *yp;
    int *alist = NULL, *klo = NULL, *khi = NULL;
    size_t ys;
    int64_t ymax = 0;
    if (err) return err;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    if (p.kind == CS_STRIP_FAST && at == NULL) return sc_back(plan, y, vm, dm, x, nthreads);
    memset(&b, 0, sizeof b);
    b.at = at;
    if (!back_ok(&p, plan, &b)) return sc_back(plan, y, vm, dm, x, nthreads);
    cs_tomo2d_bounds(plan, bnd);
    nt = nthr(nthreads);
    #pragma omp parallel for num_threads(nt) reduction(|:bad) reduction(max:ymax)
    for (i = 0; i < p.nrow; i++) {
        int64_t yv = y[i];
        if (dm && !dm[i]) continue;
        bad |= (yv > bnd[1] || yv < -bnd[1]);
        if (yv > ymax) ymax = yv;
        if (-yv > ymax) ymax = -yv;
    }
    if (bad) return CS_ERR_RANGE;
    b.vm = vm;
    mk_box(&p, vm, &b.r0, &b.r1, &b.c0, &b.c1);
    if (b.r1 < 0) {
        memset(x, 0, sizeof(int64_t) * (size_t)p.n0 * p.n1);
        return 0;
    }
    b.nact = p.nangle;
    if (dm) {
        alist = (int *)malloc(sizeof(int) * (size_t)p.nangle * 3);
        if (alist == NULL) return CS_ERR_SPACE;
        klo = alist + p.nangle; khi = klo + p.nangle;
        b.nact = mk_angles(&p, dm, alist, klo, khi);
        b.alist = alist; b.klo = klo; b.khi = khi;
    }
    b.n0 = p.n0; b.n1 = p.n1; b.ndet = p.ndet; b.nangle = p.nangle; b.kind = p.kind; b.W = p.W; b.K = p.K;
    b.DW = p.DW; b.fr = plan + plan[H_OFFF]; b.mask = p.mask; b.x = x;
    b.usewin = CS_WIN && p.ndet >= 64;
    b.wint = i16_interval(&p, plan, ymax, (p.kind == CS_STRIP || p.kind == CS_LINE || p.kind == CS_STRIP_FAST) && b.nb_bins > 2 ? 2 : 1);
    b.ystride = p.ndet + BP + (b.usewin ? YR : BP);
    ys = (size_t)b.ystride * p.nangle + 64;
    yp = (int32_t *)calloc(ys, sizeof(int32_t));
    if (yp == NULL) { free(alist); return CS_ERR_SPACE; }
    /* y zero padded; the unselected rows are zero, the angles without a selected row are not touched */
    #pragma omp parallel for num_threads(nt)
    for (t = 0; t < b.nact; t++) {
        int a = alist ? alist[t] : t, k;
        const int32_t *ys_ = y + (size_t)a * p.ndet;
        const uint8_t *da = dm ? dm + (size_t)a * p.ndet : NULL;
        int32_t *yr = yp + (size_t)a * b.ystride + BP;
        for (k = 0; k < p.ndet; k++) yr[k] = !da || da[k] ? ys_[k] : 0;
        if (b.wint)   /* yr[k] = y[k] | y[k + 1] << 16 for k = -1 .. ndet - 1, in place, yr[-1] = yr[ndet] = 0 before */
            for (k = -1; k < p.ndet; k++) yr[k] = (int32_t)((uint32_t)(uint16_t)yr[k] | ((uint32_t)yr[k + 1] << 16));
    }
    b.yp = yp;
    ntr = (p.n0 + TRH - 1) / TRH; ntc = (p.n1 + TCW - 1) / TCW;
    tr0 = b.r0 / TRH; tr1 = b.r1 / TRH; tc0 = b.c0 / TCW; tc1 = b.c1 / TCW;
    (void)ntr;
    /* x outside the tiles of the box: zero */
    #pragma omp parallel for num_threads(nt)
    for (t = 0; t < p.n0; t++) {
        int64_t *xr = x + (size_t)t * p.n1;
        int e0 = tc0 * TCW, e1 = (tc1 + 1) * TCW < p.n1 ? (tc1 + 1) * TCW : p.n1;
        if (t / TRH < tr0 || t / TRH > tr1) memset(xr, 0, sizeof(int64_t) * (size_t)p.n1);
        else { memset(xr, 0, sizeof(int64_t) * (size_t)e0); memset(xr + e1, 0, sizeof(int64_t) * (size_t)(p.n1 - e1)); }
    }
    ntc = tc1 - tc0 + 1;
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
    for (t = 0; t < (tr1 - tr0 + 1) * ntc; t++) back_tile(&b, &p, tr0 + t / ntc, tc0 + t % ntc);
    free(yp); free(alist);
    return 0;
}

/* ================= forward ================= */
typedef struct {
    int n0, n1, ndet, nangle, kind, xs0, xs1;
    int wint;                /* > 0: int16 path, xm / xT hold pairs (x[i], x[i + 1]) */
    int r0, r1, c0, c1;      /* bounding box of the active voxels (r1 < r0 if none): only these lines are walked */
    int64_t DW;
    const int64_t *fr;
    const int32_t *xm, *xT;
    const uint8_t *dm;       /* data mask (NULL = all rows): unselected bins of an angle are skipped, 16 at a time */
    int64_t *y;
} FW;

/* x line values for the address vector A (relative to xl) */
#define XF(win, A_, j_) ((win) ? perm2(w0, w1, _mm256_add_epi32(idx, set1(j_))) \
                               : _mm256_i32gather_epi32((const int *)xl, _mm256_add_epi32(A_, set1(j_)), 4))

/* 1 (and y zeroed) if no row of the 16 bins kc .. kc + n - 1 of angle a is selected */
AI int dm_skip(const FW *f, int a, int kc, int n)
{
    int i;
    if (f->dm == NULL) return 0;
    for (i = 0; i < n; i++) if (f->dm[(size_t)a * f->ndet + kc + i]) return 0;
    memset(f->y + (size_t)a * f->ndet + kc, 0, sizeof(int64_t) * (size_t)n);
    return 1;
}

/* JOSEPH forward, see src/cuda: two voxels per bin and line; rem in [0, S2) is stepped per line */
AI void fwd_joseph_angle(const FW *f, const P *p, const WC *c, int a, int win, int i16)
{
    const int64_t *s = f->fr + (size_t)FSLOT * a;
    int64_t Cq = s[F_CQ], Sq = s[F_SQ], E0 = s[F_E0], DW = f->DW, A, T0;
    int rows = llabs(Cq) >= llabs(Sq), mir, sg, nc, xs, kc, l, l0, l1, i;
    int32_t A2, d, S2, step;
    const int32_t *xbase;
    A = rows ? llabs(Cq) : llabs(Sq);
    A2 = (int32_t)(2 * A); S2 = 2 * A2;
    nc = rows ? f->n1 : f->n0; xs = rows ? f->xs0 : f->xs1;
    l0 = rows ? f->r0 : f->c0; l1 = rows ? f->r1 : f->c1;
    mir = rows ? (Cq < 0) : (Sq > 0); sg = mir ? -1 : 1;
    if (rows) { T0 = (int64_t)(f->n0 - 1) * Sq - (int64_t)(f->n1 - 1) * A; d = (int32_t)(-2 * Sq); }
    else { T0 = -(int64_t)(f->n1 - 1) * Cq - (int64_t)(f->n0 - 1) * A; d = (int32_t)(2 * Cq); }
    T0 += (int64_t)l0 * d;      /* position of the first voxel of line l0 */
    step = -2 * d;
    xbase = (rows ? f->xm : f->xT) + FP;
    for (kc = 0; kc < f->ndet; kc += 8) {
        int32_t remA[8] __attribute__((aligned(32))), cA[8] __attribute__((aligned(32)));
        V rem, cv, ae = vzero(), ao = vzero(), a3 = vzero(), S2v = set1(S2), stv = set1(step);
        int n = f->ndet - kc < 8 ? f->ndet - kc : 8, cnt = 0;
        if (dm_skip(f, a, kc, n)) continue;
        for (i = 0; i < 8; i++) {
            int64_t e0 = E0 + (int64_t)(kc + i) * DW, V0 = 2 * e0 + DW - 2 * T0, cq = floordiv(V0, S2);
            remA[i] = (int32_t)(V0 - S2 * cq); cA[i] = (int32_t)cq;
        }
        rem = _mm256_load_si256((const V *)remA); cv = _mm256_load_si256((const V *)cA);
        for (l = l0; l <= l1; l++) {
            const int32_t *xl = xbase + (size_t)l * xs;
            V cc = _mm256_min_epi32(_mm256_max_epi32(cv, set1(-2)), set1(nc));
            V A0 = _mm256_add_epi32(set1(mir ? nc - 1 : 0), sg > 0 ? cc : _mm256_sub_epi32(vzero(), cc));
            V idx = vzero(), w0 = vzero(), w1 = vzero();
            V wa, wb;
            if (win) {
                int base = sg > 0 ? _mm256_extract_epi32(A0, 0) : _mm256_extract_epi32(A0, 7) - 1;
                idx = _mm256_sub_epi32(A0, set1(base));
                w0 = _mm256_loadu_si256((const V *)(xl + base));
                w1 = _mm256_loadu_si256((const V *)(xl + base + 8));
                if (i16) wa = XF(1, A0, sg > 0 ? 0 : -1); else { wa = XF(1, A0, 0); wb = XF(1, A0, sg); }
            } else {
                if (i16) wa = XF(0, A0, sg > 0 ? 0 : -1); else { wa = XF(0, A0, 0); wb = XF(0, A0, sg); }
            }
            if (i16) {
                V h0, h1;
                if (c->smj) {
                    h0 = mulc_shr(_mm256_sub_epi32(S2v, rem), c->RJl, vzero(), 1, c->shK1);
                    h1 = mulc_shr(rem, c->RJl, vzero(), 1, c->shK1);
                } else {
                    h0 = mulc_shr(_mm256_sub_epi32(S2v, rem), c->RJl, c->RJh, 0, c->shK1);
                    h1 = mulc_shr(rem, c->RJl, c->RJh, 0, c->shK1);
                }
                a3 = dp2(a3, sg > 0 ? pk2(h0, h1) : pk2(h1, h0), wa);
                if (++cnt == f->wint) { widen(&a3, &ae, &ao); cnt = 0; }
            } else if (c->smj) {
                macc(mulc_shr(_mm256_sub_epi32(S2v, rem), c->RJl, vzero(), 1, c->shK1), wa, &ae, &ao);
                macc(mulc_shr(rem, c->RJl, vzero(), 1, c->shK1), wb, &ae, &ao);
            } else {
                macc(mulc_shr(_mm256_sub_epi32(S2v, rem), c->RJl, c->RJh, 0, c->shK1), wa, &ae, &ao);
                macc(mulc_shr(rem, c->RJl, c->RJh, 0, c->shK1), wb, &ae, &ao);
            }
            rem = _mm256_add_epi32(rem, stv);
            {
                V m1 = vlt(rem, vzero()), m2;
                rem = _mm256_add_epi32(rem, vand(m1, S2v)); cv = _mm256_add_epi32(cv, m1);
                m2 = vge(rem, S2v);
                rem = _mm256_sub_epi32(rem, vand(m2, S2v)); cv = _mm256_sub_epi32(cv, m2);
            }
        }
        if (i16) widen(&a3, &ae, &ao);
        store_acc(ae, ao, f->y + (size_t)a * f->ndet + kc, n);
    }
    (void)p;
}

/* STRIP / LINE / NEAREST forward with a window of nv lattice points per line */
AI void fwd_win_angle(const FW *f, const P *p, const WC *c, int kind, int a, int nv, int sm, int win, int i16)
{
    const int64_t *s = f->fr + (size_t)FSLOT * a;
    int64_t Cq = s[F_CQ], Sq = s[F_SQ], E0 = s[F_E0], DW = f->DW, A, T0;
    int32_t Rw = kind == CS_NEAREST ? 0 : (int32_t)s[F_R];
    int rows = llabs(Cq) >= llabs(Sq), mir, sg, nc, xs, kc, l, l0, l1, i, j;
    int32_t A2, d;
    const int32_t *xbase;
    A = rows ? llabs(Cq) : llabs(Sq);
    A2 = (int32_t)(2 * A);
    nc = rows ? f->n1 : f->n0; xs = rows ? f->xs0 : f->xs1;
    l0 = rows ? f->r0 : f->c0; l1 = rows ? f->r1 : f->c1;
    mir = rows ? (Cq < 0) : (Sq > 0); sg = mir ? -1 : 1;
    if (rows) { T0 = (int64_t)(f->n0 - 1) * Sq - (int64_t)(f->n1 - 1) * A; d = (int32_t)(-2 * Sq); }
    else { T0 = -(int64_t)(f->n1 - 1) * Cq - (int64_t)(f->n0 - 1) * A; d = (int32_t)(2 * Cq); }
    T0 += (int64_t)l0 * d;
    xbase = (rows ? f->xm : f->xT) + FP;
    for (kc = 0; kc < f->ndet; kc += 8) {
        int32_t relA[8] __attribute__((aligned(32))), cA[8] __attribute__((aligned(32)));
        V rel, cu, ae = vzero(), ao = vzero(), a3 = vzero(), A2v = set1(A2), dv = set1(d);
        int n = f->ndet - kc < 8 ? f->ndet - kc : 8, cnt = 0;
        for (i = 0; i < 8; i++) {
        if (dm_skip(f, a, kc, n)) continue;
            int64_t lo = E0 + (int64_t)(kc + i) * DW - Rw, c0l = -floordiv(T0 - lo, A2);
            relA[i] = (int32_t)(T0 + A2 * c0l - lo); cA[i] = (int32_t)c0l;
        }
        rel = _mm256_load_si256((const V *)relA); cu = _mm256_load_si256((const V *)cA);
        for (l = l0; l <= l1; l++) {
            const int32_t *xl = xbase + (size_t)l * xs;
            V cs = _mm256_min_epi32(_mm256_max_epi32(cu, set1(-nv)), set1(nc));
            V A0 = _mm256_add_epi32(set1(mir ? nc - 1 : 0), sg > 0 ? cs : _mm256_sub_epi32(vzero(), cs));
            V u0 = _mm256_sub_epi32(set1(Rw), rel), idx = vzero(), w0 = vzero(), w1 = vzero();
            if (win) {
                int base = sg > 0 ? _mm256_extract_epi32(A0, 0) : _mm256_extract_epi32(A0, 7) - (nv - 1);
                idx = _mm256_sub_epi32(A0, set1(base));
                w0 = _mm256_loadu_si256((const V *)(xl + base));
                w1 = _mm256_loadu_si256((const V *)(xl + base + 8));
            }
            if (i16) {
                V wj[NVMAX + 1];
                for (j = 0; j < nv; j++) { wj[j] = wgt_v(kind, u0, c, sm); u0 = _mm256_sub_epi32(u0, A2v); }
                for (j = 0; j < nv; j += 2) {
                    V h = j + 1 < nv ? wj[j + 1] : vzero(), xv, wp;
                    /* pair array entry i = (x[i], x[i + 1]); for sg < 0 the voxels run downwards */
                    int off = sg > 0 ? j : (j + 1 < nv ? -(j + 1) : -j);
                    xv = win ? perm2(w0, w1, _mm256_add_epi32(idx, set1(off)))
                             : _mm256_i32gather_epi32((const int *)xl, _mm256_add_epi32(A0, set1(off)), 4);
                    wp = sg > 0 ? pk2(wj[j], h) : (j + 1 < nv ? pk2(h, wj[j]) : pk2(wj[j], h));
                    a3 = dp2(a3, wp, xv);
                }
                if (++cnt == f->wint) { widen(&a3, &ae, &ao); cnt = 0; }
            } else
            for (j = 0; j < nv; j++) {
                V xv = win ? perm2(w0, w1, _mm256_add_epi32(idx, set1(sg * j)))
                           : _mm256_i32gather_epi32((const int *)xl, _mm256_add_epi32(A0, set1(sg * j)), 4);
                macc(wgt_v(kind, u0, c, sm), xv, &ae, &ao);
                u0 = _mm256_sub_epi32(u0, A2v);
            }
            rel = _mm256_add_epi32(rel, dv);
            {
                V m1 = vlt(rel, vzero()), m2;
                rel = _mm256_add_epi32(rel, vand(m1, A2v)); cu = _mm256_sub_epi32(cu, m1);
                m2 = vge(rel, A2v);
                rel = _mm256_sub_epi32(rel, vand(m2, A2v)); cu = _mm256_add_epi32(cu, m2);
            }
        }
        if (i16) widen(&a3, &ae, &ao);
        store_acc(ae, ao, f->y + (size_t)a * f->ndet + kc, n);
    }
    (void)p;
}

/* CS_STRIP_FAST forward: lanes = 8 voxels of a row (positions stepped exactly along the row), weights by
 * fastw, sums added into a padded row of the angle (one writer per angle, so bit-identical for any nthreads). */
typedef struct {
    int n0, n1, ndet, r0, r1, c0, c1, xs;
    int64_t DW;
    const uint8_t *dm;
    const int64_t *fr;
    const AT *at;
    const int32_t *xm;
    int64_t *y;
    int i32;                /* |x| 2^W 8 < 2^31: int32 products and run sums */
} FF;

#define FACC (NBF + 16)     /* padding of the row accumulator on both sides, in bins */

/* weights by fastw, products added by scalar code */
static void fwd_fast_angle(const FF *f, int a, int64_t *acc)
{
    const int64_t *s = f->fr + (size_t)FSLOT * a;
    int64_t Cq = s[F_CQ], Sq = s[F_SQ], R = s[F_R], E0 = s[F_E0], DW = f->DW, st = 2 * Cq, st8 = 8 * st;
    int64_t qs8 = floordiv(st8, DW), rs8 = st8 - qs8 * DW;
    int NB = (int)(2 * R / DW + 2), r, c, l, j;
    int32_t qd[8] __attribute__((aligned(32))), rd[8] __attribute__((aligned(32)));
    V vqd, vrd, DWv = set1((int32_t)DW);
    int64_t *ya = acc + FACC;
    for (l = 0; l < 8; l++) {
        int64_t d = st * l, q = floordiv(d, DW);
        qd[l] = (int32_t)q; rd[l] = (int32_t)(d - q * DW);
    }
    vqd = _mm256_load_si256((const V *)qd); vrd = _mm256_load_si256((const V *)rd);
    memset(acc, 0, sizeof(int64_t) * (size_t)(f->ndet + 2 * FACC));
    for (r = f->r0; r <= f->r1; r++) {
        int64_t t = (int64_t)(2 * f->c0 - (f->n1 - 1)) * Cq + (int64_t)((f->n0 - 1) - 2 * r) * Sq;
        int64_t num = t - E0 - R, k0 = floordiv(num, DW), rem = num - k0 * DW;
        const int32_t *xr = f->xm + (size_t)r * f->xs;
        for (c = f->c0; c <= f->c1; c += 8) {
            V xv = _mm256_loadu_si256((const V *)(xr + c));
            if (!_mm256_testz_si256(xv, xv)) {
                V remv = _mm256_add_epi32(set1((int32_t)rem), vrd), kv, w[NBF], xo = _mm256_srli_epi64(xv, 32), m, kc0;
                int64_t kc = k0 < -((int64_t)1 << 30) ? -((int64_t)1 << 30) : (k0 > ((int64_t)1 << 30) ? ((int64_t)1 << 30) : k0);
                int32_t kb[8] __attribute__((aligned(32)));
                int64_t prod[NBF][8] __attribute__((aligned(32)));
                m = vgeu(remv, DWv);
                remv = _mm256_sub_epi32(remv, vand(m, DWv));
                kc0 = _mm256_add_epi32(set1((int32_t)kc), vqd);
                kv = _mm256_sub_epi32(kc0, m);
                kv = _mm256_min_epi32(_mm256_max_epi32(kv, set1(-NBF)), set1(f->ndet));
                _mm256_store_si256((V *)kb, kv);
                fastw(f->at + a, remv, NB, w);
                for (j = 0; j < NB; j++) {
                    _mm256_store_si256((V *)prod[j], _mm256_mul_epi32(w[j], xv));
                    _mm256_store_si256((V *)(prod[j] + 4), _mm256_mul_epi32(_mm256_srli_epi64(w[j], 32), xo));
                }
                for (l = 0; l < 8; l++) {
                    int64_t *yy = ya + kb[l];
                    int ix = ((l & 1) << 2) | (l >> 1);
                    for (j = 0; j < NB; j++) yy[j] += prod[j][ix];
                }
            }
            k0 += qs8; rem += rs8;
            if (rem >= DW) { rem -= DW; k0++; }
        }
    }
    memcpy(f->y + (size_t)a * f->ndet, ya, sizeof(int64_t) * (size_t)f->ndet);
}

/* indices that compress the lanes selected by an 8-bit mask to the front, the rest repeating lane 7 (the last
 * lane is always selected, so the rest of the prefix sums repeats the total and the differences there are 0) */
static uint8_t cmpidx[256][8];
static void cmpidx_init(void)
{
    int m, i, n;
    for (m = 0; m < 256; m++) {
        n = 0;
        for (i = 0; i < 8; i++) if (m & (1 << i)) cmpidx[m][n++] = (uint8_t)i;
        while (n < 8) cmpidx[m][n++] = 7;
    }
}

/* Same output, for an angle with |2 Cq| <= DW (k0 of consecutive voxels differs by 0 or 1) and |x| 2^W 8 < 2^31:
 * lanes = 8 voxels of a row in order of increasing position (reversed lanes when Cq < 0). Products w_j x in
 * int32; per j an inclusive prefix sum over the lanes (3 shifts), the prefix values at the last lane of every
 * run of equal k0 compressed to the front (vpermd, indexed by the movemask), differenced = the run sums,
 * added at consecutive bins k0(0) + j + i. */
static void fwd_fast_angle2(const FF *f, int a, int64_t *acc)
{
    const int64_t *s = f->fr + (size_t)FSLOT * a;
    int64_t Cq = s[F_CQ], Sq = s[F_SQ], R = s[F_R], E0 = s[F_E0], DW = f->DW;
    int rev = Cq < 0, nch = (f->c1 - f->c0) / 8 + 1;
    int64_t st = 2 * (rev ? -Cq : Cq), st8 = 8 * st;
    int64_t qs8 = floordiv(st8, DW), rs8 = st8 - qs8 * DW;
    int NB = (int)(2 * R / DW + 2), r, ch, l, j;
    int32_t qd[8] __attribute__((aligned(32))), rd[8] __attribute__((aligned(32)));
    V vqd, vrd, DWv = set1((int32_t)DW), zero = vzero();
    V ridx = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0), nx = _mm256_setr_epi32(1, 2, 3, 4, 5, 6, 7, 7);
    V pidx = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6), nz0 = _mm256_setr_epi32(0, -1, -1, -1, -1, -1, -1, -1);
    int64_t *ya = acc + FACC;
    for (l = 0; l < 8; l++) {
        int64_t d = st * l, q = floordiv(d, DW);
        qd[l] = (int32_t)q; rd[l] = (int32_t)(d - q * DW);
    }
    vqd = _mm256_load_si256((const V *)qd); vrd = _mm256_load_si256((const V *)rd);
    memset(acc, 0, sizeof(int64_t) * (size_t)(f->ndet + 2 * FACC));
    for (r = f->r0; r <= f->r1; r++) {
        int cs = rev ? f->c0 + 8 * (nch - 1) + 7 : f->c0;
        int64_t t = (int64_t)(2 * cs - (f->n1 - 1)) * Cq + (int64_t)((f->n0 - 1) - 2 * r) * Sq;
        int64_t num = t - E0 - R, k0 = floordiv(num, DW), rem = num - k0 * DW;
        const int32_t *xr = f->xm + (size_t)r * f->xs;
        for (ch = 0; ch < nch; ch++) {
            int c = rev ? f->c0 + 8 * (nch - 1 - ch) : f->c0 + 8 * ch;
            V xv = _mm256_loadu_si256((const V *)(xr + c));
            if (!_mm256_testz_si256(xv, xv)) {
                V remv = _mm256_add_epi32(set1((int32_t)rem), vrd), kv, w[NBF], kn, m;
                int64_t kc = k0 < -((int64_t)1 << 30) ? -((int64_t)1 << 30) : (k0 > ((int64_t)1 << 30) ? ((int64_t)1 << 30) : k0);
                int D0, mk;
                if (rev) xv = _mm256_permutevar8x32_epi32(xv, ridx);
                m = vgeu(remv, DWv);
                remv = _mm256_sub_epi32(remv, vand(m, DWv));
                kv = _mm256_sub_epi32(_mm256_add_epi32(set1((int32_t)kc), vqd), m);
                kv = _mm256_min_epi32(_mm256_max_epi32(kv, set1(-NBF)), set1(f->ndet));
                kn = _mm256_permutevar8x32_epi32(kv, nx);
                mk = (~_mm256_movemask_ps(_mm256_castsi256_ps(veq(kv, kn)))) & 0xff;
                mk |= 0x80;
                {
                    V ci = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)cmpidx[mk]));
                    D0 = _mm256_cvtsi256_si32(kv);
                    fastw(f->at + a, remv, NB, w);
                    for (j = 0; j < NB; j++) {
                        V P = _mm256_mullo_epi32(w[j], xv), S, tt;
                        int64_t *dst = ya + D0 + j;
                        P = _mm256_add_epi32(P, _mm256_slli_si256(P, 4));
                        P = _mm256_add_epi32(P, _mm256_slli_si256(P, 8));
                        tt = _mm256_shuffle_epi32(P, 0xFF);
                        P = _mm256_add_epi32(P, _mm256_permute2x128_si256(tt, tt, 0x08));
                        P = _mm256_permutevar8x32_epi32(P, ci);
                        S = _mm256_sub_epi32(P, _mm256_and_si256(_mm256_permutevar8x32_epi32(P, pidx), nz0));
                        _mm256_storeu_si256((V *)dst, _mm256_add_epi64(_mm256_loadu_si256((const V *)dst),
                            _mm256_cvtepi32_epi64(_mm256_castsi256_si128(S))));
                        _mm256_storeu_si256((V *)(dst + 4), _mm256_add_epi64(_mm256_loadu_si256((const V *)(dst + 4)),
                            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(S, 1))));
                    }
                }
            }
            k0 += qs8; rem += rs8;
            if (rem >= DW) { rem -= DW; k0++; }
        }
    }
    (void)zero;
    memcpy(f->y + (size_t)a * f->ndet, ya, sizeof(int64_t) * (size_t)f->ndet);
}

/* y[a * ndet + k] = 0 where the data mask is 0 */
static void dm_zero(int64_t *ya, const uint8_t *da, int ndet)
{
    int k;
    for (k = 0; k < ndet; k++) if (!da[k]) ya[k] = 0;
}

static int fwd_fast(const P *p, const int64_t *plan, const int32_t *x, int64_t *y, int nthreads, const AT *at,
                    const uint8_t *vm, const uint8_t *dm)
{
    FF f;
    int64_t bnd[2], v, bad = 0, xmax = 0;
    int a, r, c, nt = nthr(nthreads);
    int32_t *xm;
    const int64_t *fr = plan + plan[H_OFFF];
    cs_tomo2d_bounds(plan, bnd);
    for (a = 0; a < p->nangle; a++) {
        int64_t A = llabs(fr[(size_t)FSLOT * a + F_CQ]) * 16;
        if (A >= ((int64_t)1 << 30) || A / p->DW >= ((int64_t)1 << 28)) return sc_fwd(plan, x, vm, dm, y, nthreads);
    }
    if (p->ndet >= (1 << 28)) return sc_fwd(plan, x, vm, dm, y, nthreads);
    f.r0 = p->n0; f.r1 = -1; f.c0 = p->n1; f.c1 = -1; f.xs = p->n1 + 16; f.dm = dm;
    mk_box(p, vm, &f.r0, &f.r1, &f.c0, &f.c1);
    if (f.r1 < 0) { memset(y, 0, sizeof(int64_t) * (size_t)p->nrow); return 0; }
    for (r = f.r0; r <= f.r1; r++)
        for (c = f.c0; c <= f.c1; c++) {
            v = (int64_t)r * p->n1 + c;
            if (p->mask[v] && (!vm || vm[v])) {
                int64_t xv = x[v];
                bad |= (xv > bnd[0] || xv < -bnd[0]);
                if (xv > xmax) xmax = xv;
                if (-xv > xmax) xmax = -xv;
            }
        }
    if (bad) return CS_ERR_RANGE;
    cmpidx_init();
    f.i32 = xmax * 8 * ((int64_t)1 << p->W) < ((int64_t)1 << 31);
    f.n0 = p->n0; f.n1 = p->n1; f.ndet = p->ndet; f.DW = p->DW; f.fr = fr; f.at = at; f.y = y;
    xm = (int32_t *)calloc((size_t)p->n0 * f.xs + 64, sizeof(int32_t));
    if (xm == NULL) return CS_ERR_SPACE;
    for (r = f.r0; r <= f.r1; r++)
        for (c = f.c0; c <= f.c1; c++) { size_t i = (size_t)r * p->n1 + c; xm[(size_t)r * f.xs + c] = p->mask[i] && (!vm || vm[i]) ? x[i] : 0; }
    f.xm = xm;
    {
        #pragma omp parallel num_threads(nt)
        {
            int64_t *acc = (int64_t *)malloc(sizeof(int64_t) * ((size_t)p->ndet + 2 * FACC));
            int aa;
            #pragma omp for schedule(dynamic, 1)
            for (aa = 0; aa < p->nangle; aa++) {
                int64_t c2 = 2 * llabs(fr[(size_t)FSLOT * aa + F_CQ]);
                const uint8_t *da = dm ? dm + (size_t)aa * p->ndet : NULL;
                if (da && mk_first(da, NULL, p->ndet) == p->ndet) { memset(y + (size_t)aa * p->ndet, 0, sizeof(int64_t) * (size_t)p->ndet); continue; }
                if (f.i32 && c2 <= p->DW && !getenv("CELLSPLIT_NO_F32")) fwd_fast_angle2(&f, aa, acc);
                else fwd_fast_angle(&f, aa, acc);
                if (da) dm_zero(y + (size_t)aa * p->ndet, da, p->ndet);
            }
            free(acc);
        }
    }
    free(xm);
    return 0;
}

static void fwd_angle1(const FW *f, const P *p, int a);
static void fwd_angle(const FW *f, const P *p, int a)
{
    fwd_angle1(f, p, a);
    if (f->dm) {
        int k;
        for (k = 0; k < f->ndet; k++) if (!f->dm[(size_t)a * f->ndet + k]) f->y[(size_t)a * f->ndet + k] = 0;
    }
}

static void fwd_angle1(const FW *f, const P *p, int a)
{
    const int64_t *s = f->fr + (size_t)FSLOT * a;
    WC c;
    int64_t Cq = s[F_CQ], Sq = s[F_SQ], A = llabs(Cq) >= llabs(Sq) ? llabs(Cq) : llabs(Sq);
    int64_t DW = f->DW, Rw = f->kind == CS_NEAREST ? 0 : s[F_R];
    int kind = f->kind, nv, win;
    wc_make(&c, p, s);
    if (kind == CS_JOSEPH) {
        win = CS_WIN && (14 * DW) / (4 * A) + 2 <= 15;
        if (f->wint) { if (win) fwd_joseph_angle(f, p, &c, a, 1, 1); else fwd_joseph_angle(f, p, &c, a, 0, 1); }
        else if (win) fwd_joseph_angle(f, p, &c, a, 1, 0); else fwd_joseph_angle(f, p, &c, a, 0, 0);
        return;
    }
    nv = (int)((2 * Rw + DW) / (2 * A)) + 1;
    win = CS_WIN && ((7 * DW + 2 * A - 1) / (2 * A) + 1 + nv - 1) <= 15;
#define FW1(K, SM, W_) if (f->wint) fwd_win_angle(f, p, &c, K, a, nv, SM, W_, 1); else fwd_win_angle(f, p, &c, K, a, nv, SM, W_, 0)
#define FWK(K) if (c.sm) { if (win) { FW1(K, 1, 1); } else { FW1(K, 1, 0); } } else { if (win) { FW1(K, 0, 1); } else { FW1(K, 0, 0); } }
    if (kind == CS_STRIP) { FWK(CS_STRIP) }
    else if (kind == CS_LINE) { FWK(CS_LINE) }
    else { FWK(CS_NEAREST) }
}

/* ---- frames plans (src/cpu/frames.h) ---- */
#define VL 8
AI V fv_load(const int32_t *a) { return _mm256_load_si256((const V *)a); }
AI V fv_add(V a, V b) { return _mm256_add_epi32(a, b); }
AI V fv_sub(V a, V b) { return _mm256_sub_epi32(a, b); }
AI V fv_add64(V a, V b) { return _mm256_add_epi64(a, b); }
AI int64_t fv_sum64(V a)
{
    __m128i t = _mm_add_epi64(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
    return _mm_cvtsi128_si64(t) + _mm_extract_epi64(t, 1);
}
/* where z >= b: a + c, a - c, c; else a */
AI V fv_add_ge(V a, V z, V b, V c) { return _mm256_add_epi32(a, _mm256_andnot_si256(vlt(z, b), c)); }
AI V fv_sub_ge(V a, V z, V b, V c) { return _mm256_sub_epi32(a, _mm256_andnot_si256(vlt(z, b), c)); }
AI V fv_sel_ge(V a, V z, V b, V c) { return vsel(vlt(z, b), c, a); }
AI V fv_dp(V acc, V w, V x) { return dp2(acc, w, x); }
/* base[idx] in the first n lanes, 0 (and no load) in the others */
AI V fv_gather(const int32_t *base, V idx, int n)
{
    V m = vgt(set1(n), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    return _mm256_mask_i32gather_epi32(vzero(), base, idx, m, 4);
}
/* dst[idx[i] + j] += wj[i] y for the first n lanes i (lanes are different lines: no two write the same element) */
AI void fv_a4(int64_t *d, __m256i v) { _mm256_storeu_si256((__m256i *)d, _mm256_add_epi64(_mm256_loadu_si256((const __m256i *)d), v)); }
AI void fv_a2(int64_t *d, __m128i v) { _mm_storeu_si128((__m128i *)d, _mm_add_epi64(_mm_loadu_si128((const __m128i *)d), v)); }
#define A4(l, v) if ((l) < n) fv_a4(dst + ix[l], v)
#define A2(l, v) if ((l) < n) fv_a2(dst + ix[l], v)
AI void fv_add4(int64_t *dst, V idx, V w0, V w1, V w2, V w3, V y, int n)
{
    int32_t ix[8] __attribute__((aligned(32)));
    int o;
    _mm256_store_si256((V *)ix, idx);
    for (o = 0; o < 2; o++) {               /* even lanes, odd lanes */
        V p0 = _mm256_mul_epi32(w0, y), p1 = _mm256_mul_epi32(w1, y), p2 = _mm256_mul_epi32(w2, y), p3 = _mm256_mul_epi32(w3, y);
        V a = _mm256_unpacklo_epi64(p0, p1), b = _mm256_unpacklo_epi64(p2, p3);
        A4(o, _mm256_permute2x128_si256(a, b, 0x20)); A4(o + 4, _mm256_permute2x128_si256(a, b, 0x31));
        a = _mm256_unpackhi_epi64(p0, p1); b = _mm256_unpackhi_epi64(p2, p3);
        A4(o + 2, _mm256_permute2x128_si256(a, b, 0x20)); A4(o + 6, _mm256_permute2x128_si256(a, b, 0x31));
        w0 = _mm256_srli_epi64(w0, 32); w1 = _mm256_srli_epi64(w1, 32); w2 = _mm256_srli_epi64(w2, 32); w3 = _mm256_srli_epi64(w3, 32);
    }
}
AI void fv_add2(int64_t *dst, V idx, V w0, V w1, V y, int n)
{
    int32_t ix[8] __attribute__((aligned(32)));
    int o;
    _mm256_store_si256((V *)ix, idx);
    for (o = 0; o < 2; o++) {
        V p0 = _mm256_mul_epi32(w0, y), p1 = _mm256_mul_epi32(w1, y);
        V a = _mm256_unpacklo_epi64(p0, p1), b = _mm256_unpackhi_epi64(p0, p1);
        A2(o, _mm256_castsi256_si128(a)); A2(o + 4, _mm256_extracti128_si256(a, 1));
        A2(o + 2, _mm256_castsi256_si128(b)); A2(o + 6, _mm256_extracti128_si256(b, 1));
        w0 = _mm256_srli_epi64(w0, 32); w1 = _mm256_srli_epi64(w1, 32);
    }
}
#undef A4
#undef A2
#include "../cpu/frames.h"

static int fwd_ok(const P *p, const int64_t *plan)
{
    const int64_t *fr = plan + plan[H_OFFF];
    int64_t rm = rmax_of(plan, p->kind, p->nangle);
    int a;
    if (!fits32(p, rm)) return 0;
    if (!p->grid) {
        for (a = 0; a < p->nangle; a++) if (frm_nv(p, fr + (size_t)FSLOT * a) == 0) return 0;
        return 1;
    }
    if (p->kind == CS_JOSEPH) return 1;
    for (a = 0; a < p->nangle; a++) {
        const int64_t *s = fr + (size_t)FSLOT * a;
        int64_t A = llabs(s[F_CQ]) >= llabs(s[F_SQ]) ? llabs(s[F_CQ]) : llabs(s[F_SQ]);
        int64_t Rw = p->kind == CS_NEAREST ? 0 : s[F_R];
        if ((2 * Rw + p->DW) / (2 * A) + 1 > NVMAX) return 0;
    }
    return 1;
}

static int fwd_core(const AT *at, const int64_t *plan, const int32_t *x, int64_t *y, int nthreads,
                    const uint8_t *vm, const uint8_t *dm)
{
    P p;
    FW f;
    int err = load(plan, &p), nt, a, r, c;
    int64_t bnd[2], bad = 0, xmax = 0;
    int32_t *xm, *xT;
    size_t nm, nT;
    if (err) return err;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    if (p.kind == CS_STRIP_FAST && p.grid) return at == NULL ? sc_fwd(plan, x, vm, dm, y, nthreads) : fwd_fast(&p, plan, x, y, nthreads, at, vm, dm);
    if (!fwd_ok(&p, plan)) return sc_fwd(plan, x, vm, dm, y, nthreads);
    cs_tomo2d_bounds(plan, bnd);
    nt = nthr(nthreads);
    mk_box(&p, vm, &f.r0, &f.r1, &f.c0, &f.c1);
    if (f.r1 < 0) { memset(y, 0, sizeof(int64_t) * (size_t)p.nrow); return 0; }
    /* only the bounding box of the voxels in both masks is read, copied and walked */
    #pragma omp parallel for num_threads(nt) reduction(|:bad) reduction(max:xmax)
    for (r = f.r0; r <= f.r1; r++) {
        int c1;
        for (c1 = f.c0; c1 <= f.c1; c1++) {
            int64_t xv, v1 = (int64_t)r * p.n1 + c1;
            if (!p.mask[v1] || (vm && !vm[v1])) continue;
            xv = x[v1];
            bad |= (xv > bnd[0] || xv < -bnd[0]);
            if (xv > xmax) xmax = xv;
            if (-xv > xmax) xmax = -xv;
        }
    }
    if (bad) return CS_ERR_RANGE;
    f.n0 = p.n0; f.n1 = p.n1; f.ndet = p.ndet; f.nangle = p.nangle; f.kind = p.kind; f.DW = p.DW; f.dm = dm;
    f.xs0 = FP + p.n1 + XR; f.xs1 = FP + p.n0 + XR;
    f.fr = plan + plan[H_OFFF]; f.y = y;
    nm = (size_t)p.n0 * f.xs0 + 64; nT = (size_t)p.n1 * f.xs1 + 64;
    xm = (int32_t *)calloc(nm, sizeof(int32_t)); xT = (int32_t *)calloc(nT, sizeof(int32_t));
    if (xm == NULL || xT == NULL) { free(xm); free(xT); return CS_ERR_SPACE; }
    #pragma omp parallel for num_threads(nt)
    for (r = f.r0; r <= f.r1; r++) {
        int c1;
        for (c1 = f.c0; c1 <= f.c1; c1++) { size_t i = (size_t)r * p.n1 + c1; xm[(size_t)r * f.xs0 + FP + c1] = p.mask[i] && (!vm || vm[i]) ? x[i] : 0; }
    }
    #pragma omp parallel for num_threads(nt)
    for (c = f.c0 & ~15; c <= f.c1; c += 16) {
        int r0, c1, rr;
        for (rr = f.r0 & ~15; rr <= f.r1; rr += 16)
            for (r0 = rr; r0 < rr + 16 && r0 < p.n0; r0++)
                for (c1 = c; c1 < c + 16 && c1 < p.n1; c1++)
                    xT[(size_t)c1 * f.xs1 + FP + r0] = xm[(size_t)r0 * f.xs0 + FP + c1];
    }
    {   /* int16 path: ops per line = pairs of the widest window */
        int nvm = 2;
        if (!p.grid) {
            for (a = 0; a < p.nangle; a++) { int nv1 = frm_nv(&p, f.fr + (size_t)FSLOT * a); if (nv1 > nvm) nvm = nv1; }
        } else if (p.kind != CS_JOSEPH) {
            for (a = 0; a < p.nangle; a++) {
                const int64_t *s = f.fr + (size_t)FSLOT * a;
                int64_t A = llabs(s[F_CQ]) >= llabs(s[F_SQ]) ? llabs(s[F_CQ]) : llabs(s[F_SQ]);
                int nv1 = (int)((2 * (p.kind == CS_NEAREST ? 0 : s[F_R]) + p.DW) / (2 * A)) + 1;
                if (nv1 > nvm) nvm = nv1;
            }
        }
        f.wint = i16_interval(&p, plan, xmax, p.kind == CS_JOSEPH ? 1 : (nvm + 1) / 2);
    }
    if (f.wint) {   /* pairs (x[i], x[i + 1]) in place, increasing i reads the next unchanged value */
        /* only the box, one entry to the left of it too; everything else is zero = the pair (0, 0) */
        #pragma omp parallel for num_threads(nt)
        for (r = f.r0; r <= f.r1; r++) {
            int32_t *q = xm + (size_t)r * f.xs0;
            int i;
            for (i = FP + f.c0 - 1; i <= FP + f.c1; i++) q[i] = (int32_t)((uint32_t)(uint16_t)q[i] | ((uint32_t)q[i + 1] << 16));
        }
        #pragma omp parallel for num_threads(nt)
        for (c = f.c0; c <= f.c1; c++) {
            int32_t *q = xT + (size_t)c * f.xs1;
            int i;
            for (i = FP + f.r0 - 1; i <= FP + f.r1; i++) q[i] = (int32_t)((uint32_t)(uint16_t)q[i] | ((uint32_t)q[i + 1] << 16));
        }
    }
    f.xm = xm; f.xT = xT;
    if (!p.grid) { frm_forward(&f, &p, nt); free(xm); free(xT); return 0; }
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
    for (a = 0; a < p.nangle; a++) fwd_angle(&f, &p, a);
    free(xm); free(xT);
    return 0;
}

/* public entry points: tables for CS_STRIP_FAST, then the cores above */
int cs_tomo2d_forward(const int64_t *plan, const int32_t *x, int64_t *y, int nthreads)
{
    P p;
    AT *at = NULL;
    int err = load(plan, &p);
    if (err) return err;
    if (p.kind == CS_STRIP_FAST && p.grid) {     /* frames: frm_one makes them */
        if ((err = ft_make(&p)) != 0) return err;
        at = at_make(&p);
    }
    err = fwd_core(at, plan, x, y, nthreads, NULL, NULL);
    _mm_free(at); ft_free(&p);
    return err;
}

int cs_tomo2d_forward_masked(const int64_t *plan, const int32_t *x, const uint8_t *vmask,
                             const uint8_t *dmask, int64_t *y, int nthreads)
{
    P p;
    AT *at = NULL;
    int err = load(plan, &p);
    if (err) return err;
    if (p.kind == CS_STRIP_FAST && p.grid) {     /* frames: frm_one makes them */
        if ((err = ft_make(&p)) != 0) return err;
        at = at_make(&p);
    }
    err = fwd_core(at, plan, x, y, nthreads, vmask, dmask);
    _mm_free(at); ft_free(&p);
    return err;
}

int cs_tomo2d_back(const int64_t *plan, const int32_t *y, int64_t *x, int nthreads)
{
    P p;
    AT *at = NULL;
    int err = load(plan, &p);
    if (err) return err;
    if (!p.grid && fwd_ok(&p, plan)) return frm_back(&p, plan, y, x, nthreads, NULL, NULL);
    if (p.kind == CS_STRIP_FAST) {
        if ((err = ft_make(&p)) != 0) return err;
        at = at_make(&p);
    }
    err = back_core(at, plan, y, x, nthreads, NULL, NULL);
    _mm_free(at); ft_free(&p);
    return err;
}

int cs_tomo2d_back_masked(const int64_t *plan, const int32_t *y, const uint8_t *vmask,
                          const uint8_t *dmask, int64_t *x, int nthreads)
{
    P p;
    AT *at = NULL;
    int err = load(plan, &p);
    if (err) return err;
    if (!p.grid && fwd_ok(&p, plan)) return frm_back(&p, plan, y, x, nthreads, vmask, dmask);
    if (p.kind == CS_STRIP_FAST) {
        if ((err = ft_make(&p)) != 0) return err;
        at = at_make(&p);
    }
    err = back_core(at, plan, y, x, nthreads, vmask, dmask);
    _mm_free(at); ft_free(&p);
    return err;
}
