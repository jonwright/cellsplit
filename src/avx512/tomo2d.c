/* AVX-512 forward / back for cellsplit/tomo2d.h, the loop design of src/cuda/tomo2d.cu (round 6) in
 * intrinsics. plan, bounds, lost, nnz, csr, csc are the code of src/scalar_inc/tomo2d.c, which is also
 * the fallback (cs_sc_forward / cs_sc_back) when the int32 position limits or the fixed bin windows of
 * the fast paths do not hold (same limits as the CUDA code, see fits32 / back_ok / fwd_ok).
 * The weights are the oracle's integer arithmetic in 32-bit lanes (products above 32 bits are split in
 * two mul_epu32 halves), so results are bit-identical to scalar_inc and do not depend on nthreads.
 *
 * back: tiles of TRH x TCW voxels (one OpenMP task each, one writer per voxel), angles in chunks of AC
 *   inside; lanes = 16 consecutive voxels of a row, position fr = (fb + bias) + trel split into first bin
 *   + remainder by a shift or a reciprocal with one exact correction; y zero padded; the y values come
 *   from two loaded windows + permutes (spread small) or from gathers; int64 accumulation in two
 *   vectors (even / odd lanes) kept in memory over the angles of the tile.
 * forward: one OpenMP task per angle, lanes = 16 consecutive bins; per volume line each lane's voxels
 *   from a zero padded copy of x (mask applied; transposed for near-horizontal rays; mirrored by the
 *   address); the first-voxel position is stepped from line to line per lane. */
#include <immintrin.h>
#include <omp.h>
#include <stdlib.h>
#define cs_tomo2d_forward cs_sc_forward
#define cs_tomo2d_back cs_sc_back
#include "../scalar_inc/tomo2d.c"
#undef cs_tomo2d_forward
#undef cs_tomo2d_back

#define AI static inline __attribute__((always_inline))
typedef __m512i V;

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
#define TCH (TCW / 16)
#define AC 64

AI V set1(int32_t x) { return _mm512_set1_epi32(x); }
AI V vzero(void) { return _mm512_setzero_si512(); }

/* (v * (hi:lo)) >> sh in each 32-bit lane (the shifted value must fit 32 bits, as in the CUDA code) */
AI V mulc_shr(V v, V lo, V hi, int sm, __m128i sh)
{
    V vo = _mm512_srli_epi64(v, 32);
    V e = _mm512_mul_epu32(v, lo), o = _mm512_mul_epu32(vo, lo);
    if (!sm) {
        e = _mm512_add_epi64(e, _mm512_slli_epi64(_mm512_mul_epu32(v, hi), 32));
        o = _mm512_add_epi64(o, _mm512_slli_epi64(_mm512_mul_epu32(vo, hi), 32));
    }
    e = _mm512_srl_epi64(e, sh); o = _mm512_srl_epi64(o, sh);
    return _mm512_mask_blend_epi32(0xAAAA, e, _mm512_slli_epi64(o, 32));
}

AI V mulvv_shr(V a, V b, __m128i sh)
{
    V e = _mm512_mul_epu32(a, b);
    V o = _mm512_mul_epu32(_mm512_srli_epi64(a, 32), _mm512_srli_epi64(b, 32));
    e = _mm512_srl_epi64(e, sh); o = _mm512_srl_epi64(o, sh);
    return _mm512_mask_blend_epi32(0xAAAA, e, _mm512_slli_epi64(o, 32));
}

/* acc += w * y as int64 over the even (ae) and odd (ao) 32-bit lanes; w < 2^31 */
AI void macc(V w, V y, V *ae, V *ao)
{
    *ae = _mm512_add_epi64(*ae, _mm512_mul_epi32(w, y));
    *ao = _mm512_add_epi64(*ao, _mm512_mul_epi32(_mm512_srli_epi64(w, 32), _mm512_srli_epi64(y, 32)));
}

/* int16 path (VNNI): weights (< 2^15 when W <= 14) and values (|v| <= 32768) as int16 pairs, one
 * _mm512_dpwssd_epi32 per 16 lanes = two exact products added into an int32 lane. The int32 lanes are
 * widened into the int64 even / odd accumulators before they can overflow: every pair-op adds at most
 * 2 wmax vmax in absolute value, so after wint ops of 2^31 / (2 wmax vmax) / ops-per-step steps. */
AI V pk2(V lo, V hi) { return _mm512_mask_blend_epi16(0xAAAAAAAA, lo, _mm512_slli_epi32(hi, 16)); }

AI void widen(V *a3, V *ae, V *ao)
{
    *ae = _mm512_add_epi64(*ae, _mm512_srai_epi64(_mm512_slli_epi64(*a3, 32), 32));
    *ao = _mm512_add_epi64(*ao, _mm512_srai_epi64(*a3, 32));
    *a3 = vzero();
}

/* steps (angles or lines) between widenings for ops dpwssd per step; 0 = int16 path not usable */
static int i16_interval(const P *p, const int64_t *plan, int64_t vmax, int ops)
{
    const int64_t *fr = plan + plan[H_OFFF];
    int64_t wmax = (int64_t)1 << p->W, a, nsafe;
    const char *e = getenv("CELLSPLIT_NO_I16");
    if (p->W > 14 || vmax > 32768 || (e != NULL && e[0] == '1')) return 0;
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

/* phi (oracle Frame.phi) for u <= 0 */
AI V phin_v(V un, const WC *c, int sm)
{
    V v = _mm512_add_epi32(un, c->R);
    __mmask16 mz = _mm512_cmple_epi32_mask(un, _mm512_sub_epi32(vzero(), c->R));
    __mmask16 mA = _mm512_cmplt_epi32_mask(un, _mm512_sub_epi32(vzero(), c->r));
    V q1 = mulc_shr(v, c->RMNl, c->RMNh, sm, c->shK);
    V q2 = mulc_shr(v, c->RMXl, c->RMXh, sm, c->shK);
    V resA = mulvv_shr(q1, q2, c->shW1);
    V t = _mm512_sub_epi32(_mm512_add_epi32(v, v), c->mn);
    V resB = mulc_shr(t, c->RMXl, c->RMXh, sm, c->shK1);
    V res = _mm512_mask_blend_epi32(mA, resB, resA);
    return _mm512_maskz_mov_epi32(_mm512_knot(mz), res);
}

AI V phi_v(V u, const WC *c, int sm)
{
    V un = _mm512_sub_epi32(vzero(), _mm512_abs_epi32(u));
    V pn = phin_v(un, c, sm);
    __mmask16 mp = _mm512_cmpgt_epi32_mask(u, vzero()), mz = _mm512_cmpeq_epi32_mask(u, vzero());
    V res = _mm512_mask_sub_epi32(pn, mp, c->one, pn);
    return _mm512_mask_mov_epi32(res, mz, c->half);
}

/* chord (oracle chord / _chord2) of the doubled position s2 */
AI V chv_v(V s2, const WC *c, int sm)
{
    V u = _mm512_sub_epi32(vzero(), _mm512_abs_epi32(s2));
    __mmask16 mz = _mm512_cmplt_epi32_mask(u, _mm512_sub_epi32(vzero(), c->R2));
    __mmask16 me = _mm512_cmpeq_epi32_mask(u, _mm512_sub_epi32(vzero(), c->R2));
    __mmask16 mA = _mm512_cmplt_epi32_mask(u, _mm512_sub_epi32(vzero(), c->r2));
    V q1 = mulc_shr(_mm512_add_epi32(u, c->R2), c->RMNl, c->RMNh, sm, c->shK1);
    V resA = mulc_shr(q1, c->HMX, vzero(), 1, c->shW);
    V res = _mm512_mask_blend_epi32(mA, c->HMX, resA);
    res = _mm512_mask_mov_epi32(res, me, c->edge);
    return _mm512_maskz_mov_epi32(_mm512_knot(mz), res);
}

/* weight of a voxel at e0 - t = u0 to the bin [e0, e0 + DW) */
AI V wgt_v(int kind, V u0, const WC *c, int sm)
{
    V u1 = _mm512_add_epi32(u0, c->DW);
    if (kind == CS_STRIP) return _mm512_sub_epi32(phi_v(u1, c, sm), phi_v(u0, c, sm));
    if (kind == CS_LINE) return chv_v(_mm512_add_epi32(u0, u1), c, sm);
    {
        __mmask16 m = _mm512_cmple_epi32_mask(u0, vzero()) & _mm512_cmpgt_epi32_mask(u1, vzero());
        return _mm512_maskz_mov_epi32(m, c->one);
    }
}

/* JOSEPH hat at a doubled offset s2 */
AI V jw_v(V s2, const WC *c)
{
    V a = _mm512_abs_epi32(s2);
    __mmask16 m = _mm512_cmplt_epu32_mask(a, c->mx2);
    V v = _mm512_maskz_sub_epi32(m, c->mx2, a);
    return c->smj ? mulc_shr(v, c->RJl, vzero(), 1, c->shK1) : mulc_shr(v, c->RJl, c->RJh, 0, c->shK1);
}

AI void store_acc(V e, V o, int64_t *dst, int n)
{
    int64_t te[8] __attribute__((aligned(64))), to[8] __attribute__((aligned(64))), i;
    _mm512_store_si512((void *)te, e); _mm512_store_si512((void *)to, o);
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

/* ================= back ================= */
typedef struct {
    int n0, n1, ndet, nangle, kind, nb_bins, al, W, K;
    int64_t DW, U;
    uint32_t U32, recip32, mask32;
    int us, ystride, usewin, wint;   /* wint > 0: int16 path, yp holds pairs (y[k], y[k+1]) */
    const int64_t *fr;
    const uint8_t *mask;
    const int32_t *yp;
    int64_t *x;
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
        q = _mm512_srl_epi32(fr, _mm_cvtsi32_si128(b->us));
        rem = _mm512_and_si512(fr, set1((int32_t)b->mask32));
    } else {
        V rc = set1((int32_t)b->recip32), Uv = set1((int32_t)b->U32);
        V e = _mm512_mul_epu32(fr, rc), o = _mm512_mul_epu32(_mm512_srli_epi64(fr, 32), rc);
        __mmask16 m;
        q = _mm512_mask_blend_epi32(0xAAAA, _mm512_srli_epi64(e, 32), o);
        rem = _mm512_sub_epi32(fr, _mm512_mullo_epi32(q, Uv));
        m = _mm512_cmpge_epu32_mask(rem, Uv);
        rem = _mm512_mask_sub_epi32(rem, m, rem, Uv);
        q = _mm512_mask_add_epi32(q, m, q, set1(1));
    }
    k = _mm512_add_epi32(kbv, q);
    k = _mm512_min_epi32(_mm512_max_epi32(k, set1(-BP)), set1(b->ndet));
    if (win) {
        int km = dec ? _mm512_cvtsi512_si32(_mm512_permutexvar_epi32(set1(15), k))
                     : _mm512_cvtsi512_si32(k);
        idx = _mm512_sub_epi32(k, set1(km));
        w0 = _mm512_loadu_si512((const void *)(yrow + km));
        w1 = _mm512_loadu_si512((const void *)(yrow + km + 16));
    }
#define YF(j) (win ? _mm512_permutex2var_epi32(w0, _mm512_add_epi32(idx, set1(j)), w1) \
                   : _mm512_i32gather_epi32(_mm512_add_epi32(k, set1(j)), (const void *)yrow, 4))
    if (i16) {
        if (kind == CS_NEAREST) {
            *a3 = _mm512_dpwssd_epi32(*a3, c->one, YF(0));
        } else if (kind == CS_JOSEPH) {
            V d0 = _mm512_sub_epi32(_mm512_sub_epi32(set1((int32_t)b->U32), c->mx2), rem);
            V d1 = _mm512_add_epi32(d0, set1((int32_t)b->U32));
            *a3 = _mm512_dpwssd_epi32(*a3, pk2(jw_v(d0, c), jw_v(d1, c)), YF(0));
        } else {
            V u = _mm512_sub_epi32(_mm512_sub_epi32(vzero(), c->R), rem), w[4];
            int j;
            if (kind == CS_STRIP) {
                V prev = phi_v(u, c, sm);
                for (j = 0; j < NB; j++) {
                    V cur;
                    u = _mm512_add_epi32(u, c->DW);
                    cur = phi_v(u, c, sm);
                    w[j] = _mm512_sub_epi32(cur, prev);
                    prev = cur;
                }
            } else {
                for (j = 0; j < NB; j++) { w[j] = wgt_v(CS_LINE, u, c, sm); u = _mm512_add_epi32(u, c->DW); }
            }
            *a3 = _mm512_dpwssd_epi32(*a3, pk2(w[0], w[1]), YF(0));
            if (NB > 2) *a3 = _mm512_dpwssd_epi32(*a3, pk2(w[2], NB > 3 ? w[3] : vzero()), YF(2));
        }
    } else if (kind == CS_NEAREST) {
        macc(c->one, YF(0), ae, ao);
    } else if (kind == CS_JOSEPH) {
        V d0 = _mm512_sub_epi32(_mm512_sub_epi32(set1((int32_t)b->U32), c->mx2), rem);
        V d1 = _mm512_add_epi32(d0, set1((int32_t)b->U32));
        macc(jw_v(d0, c), YF(0), ae, ao);
        macc(jw_v(d1, c), YF(1), ae, ao);
    } else if (kind == CS_STRIP) {
        V u = _mm512_sub_epi32(_mm512_sub_epi32(vzero(), c->R), rem), prev = phi_v(u, c, sm);
        int j;
        for (j = 0; j < NB; j++) {
            V cur;
            u = _mm512_add_epi32(u, c->DW);
            cur = phi_v(u, c, sm);
            macc(_mm512_sub_epi32(cur, prev), YF(j), ae, ao);
            prev = cur;
        }
    } else {
        V u = _mm512_sub_epi32(_mm512_sub_epi32(vzero(), c->R), rem);
        int j;
        for (j = 0; j < NB; j++) {
            macc(wgt_v(CS_LINE, u, c, sm), YF(j), ae, ao);
            u = _mm512_add_epi32(u, c->DW);
        }
    }
#undef YF
}

AI void brows(const BK *b, int kind, int NB, int sm, int win, int dec, int i16, const WC *c, uint32_t fb, int32_t kb,
              int32_t al2C, int32_t al2S, const int32_t *yrow, V *ae, V *ao, V *a3)
{
    V lane = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), set1(al2C));
    V kbv = set1(kb), stp = set1(16 * al2C);
    int dy, ch;
    for (dy = 0; dy < TRH; dy++) {
        V fr = _mm512_add_epi32(set1((int32_t)fb - dy * al2S), lane);
        for (ch = 0; ch < TCH; ch++) {
            bchunk(b, kind, NB, sm, win, dec, i16, c, fr, kbv, yrow, &ae[dy * TCH + ch], &ao[dy * TCH + ch], &a3[dy * TCH + ch]);
            fr = _mm512_add_epi32(fr, stp);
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
    for (a0 = 0; a0 < b->nangle; a0 += AC) {
        int na = b->nangle - a0 < AC ? b->nangle - a0 : AC;
        for (j = 0; j < na; j++) {
            const int64_t *s = b->fr + (size_t)FSLOT * (a0 + j);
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
        }
        for (j = 0; j < na; j++) {
            const int64_t *s = b->fr + (size_t)FSLOT * (a0 + j);
            const int32_t *yrow = b->yp + (size_t)(a0 + j) * b->ystride + BP;
            int32_t al2C = (int32_t)(2 * al * s[F_CQ]), al2S = (int32_t)(2 * al * s[F_SQ]);
            int win = b->usewin && (15 * (int64_t)(al2C < 0 ? -al2C : al2C)) / b->U + NB <= 31;
            int dec = al2C < 0;
            WC c;
            wc_make(&c, p, s);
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
            int c0 = cb + ch * 16, n = b->n1 - c0 > 16 ? 16 : b->n1 - c0, i2;
            int64_t tmp[16];
            if (n <= 0) continue;
            store_acc(ae[dy * TCH + ch], ao[dy * TCH + ch], tmp, n);
            for (i2 = 0; i2 < n; i2++) {
                size_t v = (size_t)r * b->n1 + c0 + i2;
                b->x[v] = b->mask[v] ? tmp[i2] : 0;
            }
        }
    }
}

static void back_tile(const BK *b, const P *p, int tr, int tc)
{
    int rb = tr * TRH, cb = tc * TCW, r, c, any = 0;
    for (r = rb; r < rb + TRH && r < b->n0 && !any; r++)
        for (c = cb; c < cb + TCW && c < b->n1; c++) if (b->mask[(size_t)r * b->n1 + c]) { any = 1; break; }
    if (!any) {
        for (r = rb; r < rb + TRH && r < b->n0; r++)
            for (c = cb; c < cb + TCW && c < b->n1; c++) b->x[(size_t)r * b->n1 + c] = 0;
        return;
    }
    switch (b->kind) {
    case CS_NEAREST: back_tile_k(b, p, CS_NEAREST, 1, tr, tc); break;
    case CS_JOSEPH: back_tile_k(b, p, CS_JOSEPH, 2, tr, tc); break;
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

int cs_tomo2d_back(const int64_t *plan, const int32_t *y, int64_t *x, int nthreads)
{
    P p;
    BK b;
    int err = load(plan, &p), nt, ntr, ntc, t;
    int64_t bnd[2], i, bad = 0;
    int32_t *yp;
    size_t ys;
    int64_t ymax = 0;
    if (err) return err;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    memset(&b, 0, sizeof b);
    if (!back_ok(&p, plan, &b)) return cs_sc_back(plan, y, x, nthreads);
    cs_tomo2d_bounds(plan, bnd);
    nt = nthr(nthreads);
    #pragma omp parallel for num_threads(nt) reduction(|:bad) reduction(max:ymax)
    for (i = 0; i < p.nrow; i++) {
        int64_t yv = y[i];
        bad |= (yv > bnd[1] || yv < -bnd[1]);
        if (yv > ymax) ymax = yv;
        if (-yv > ymax) ymax = -yv;
    }
    if (bad) return CS_ERR_RANGE;
    b.n0 = p.n0; b.n1 = p.n1; b.ndet = p.ndet; b.nangle = p.nangle; b.kind = p.kind; b.W = p.W; b.K = p.K;
    b.DW = p.DW; b.fr = plan + plan[H_OFFF]; b.mask = p.mask; b.x = x;
    b.usewin = CS_WIN && p.ndet >= 64;
    b.wint = i16_interval(&p, plan, ymax, (p.kind == CS_STRIP || p.kind == CS_LINE) && b.nb_bins > 2 ? 2 : 1);
    b.ystride = p.ndet + BP + (b.usewin ? YR : BP);
    ys = (size_t)b.ystride * p.nangle + 64;
    yp = (int32_t *)calloc(ys, sizeof(int32_t));
    if (yp == NULL) return CS_ERR_SPACE;
    #pragma omp parallel for num_threads(nt)
    for (t = 0; t < p.nangle; t++) {
        const int32_t *ys_ = y + (size_t)t * p.ndet;
        int32_t *yr = yp + (size_t)t * b.ystride + BP;
        if (!b.wint) { memcpy(yr, ys_, sizeof(int32_t) * p.ndet); continue; }
        {   /* yr[k] = y[k] | y[k + 1] << 16 for k = -1 .. ndet - 1 */
            int k;
            yr[-1] = (int32_t)((uint32_t)(uint16_t)0 | ((uint32_t)ys_[0] << 16));
            for (k = 0; k < p.ndet; k++)
                yr[k] = (int32_t)((uint32_t)(uint16_t)ys_[k] | (k + 1 < p.ndet ? (uint32_t)ys_[k + 1] << 16 : 0u));
        }
    }
    b.yp = yp;
    ntr = (p.n0 + TRH - 1) / TRH; ntc = (p.n1 + TCW - 1) / TCW;
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
    for (t = 0; t < ntr * ntc; t++) back_tile(&b, &p, t / ntc, t % ntc);
    free(yp);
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
    int64_t *y;
} FW;

/* x line values for the address vector A (relative to xl) */
#define XF(win, A_, j_) ((win) ? _mm512_permutex2var_epi32(w0, _mm512_add_epi32(idx, set1(j_)), w1) \
                               : _mm512_i32gather_epi32(_mm512_add_epi32(A_, set1(j_)), (const void *)xl, 4))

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
    for (kc = 0; kc < f->ndet; kc += 16) {
        int32_t remA[16] __attribute__((aligned(64))), cA[16] __attribute__((aligned(64)));
        V rem, cv, ae = vzero(), ao = vzero(), a3 = vzero(), S2v = set1(S2), stv = set1(step);
        int n = f->ndet - kc < 16 ? f->ndet - kc : 16, cnt = 0;
        for (i = 0; i < 16; i++) {
            int64_t e0 = E0 + (int64_t)(kc + i) * DW, V0 = 2 * e0 + DW - 2 * T0, cq = floordiv(V0, S2);
            remA[i] = (int32_t)(V0 - S2 * cq); cA[i] = (int32_t)cq;
        }
        rem = _mm512_load_si512((const void *)remA); cv = _mm512_load_si512((const void *)cA);
        for (l = l0; l <= l1; l++) {
            const int32_t *xl = xbase + (size_t)l * xs;
            V cc = _mm512_min_epi32(_mm512_max_epi32(cv, set1(-2)), set1(nc));
            V A0 = _mm512_add_epi32(set1(mir ? nc - 1 : 0), sg > 0 ? cc : _mm512_sub_epi32(vzero(), cc));
            V idx = vzero(), w0 = vzero(), w1 = vzero();
            V wa, wb;
            if (win) {
                int base = sg > 0 ? _mm512_cvtsi512_si32(A0)
                                  : _mm512_cvtsi512_si32(_mm512_permutexvar_epi32(set1(15), A0)) - 1;
                idx = _mm512_sub_epi32(A0, set1(base));
                w0 = _mm512_loadu_si512((const void *)(xl + base));
                w1 = _mm512_loadu_si512((const void *)(xl + base + 16));
                if (i16) wa = XF(1, A0, sg > 0 ? 0 : -1); else { wa = XF(1, A0, 0); wb = XF(1, A0, sg); }
            } else {
                if (i16) wa = XF(0, A0, sg > 0 ? 0 : -1); else { wa = XF(0, A0, 0); wb = XF(0, A0, sg); }
            }
            if (i16) {
                V h0, h1;
                if (c->smj) {
                    h0 = mulc_shr(_mm512_sub_epi32(S2v, rem), c->RJl, vzero(), 1, c->shK1);
                    h1 = mulc_shr(rem, c->RJl, vzero(), 1, c->shK1);
                } else {
                    h0 = mulc_shr(_mm512_sub_epi32(S2v, rem), c->RJl, c->RJh, 0, c->shK1);
                    h1 = mulc_shr(rem, c->RJl, c->RJh, 0, c->shK1);
                }
                a3 = _mm512_dpwssd_epi32(a3, sg > 0 ? pk2(h0, h1) : pk2(h1, h0), wa);
                if (++cnt == f->wint) { widen(&a3, &ae, &ao); cnt = 0; }
            } else if (c->smj) {
                macc(mulc_shr(_mm512_sub_epi32(S2v, rem), c->RJl, vzero(), 1, c->shK1), wa, &ae, &ao);
                macc(mulc_shr(rem, c->RJl, vzero(), 1, c->shK1), wb, &ae, &ao);
            } else {
                macc(mulc_shr(_mm512_sub_epi32(S2v, rem), c->RJl, c->RJh, 0, c->shK1), wa, &ae, &ao);
                macc(mulc_shr(rem, c->RJl, c->RJh, 0, c->shK1), wb, &ae, &ao);
            }
            rem = _mm512_add_epi32(rem, stv);
            {
                __mmask16 m1 = _mm512_cmplt_epi32_mask(rem, vzero()), m2;
                rem = _mm512_mask_add_epi32(rem, m1, rem, S2v); cv = _mm512_mask_sub_epi32(cv, m1, cv, set1(1));
                m2 = _mm512_cmpge_epi32_mask(rem, S2v);
                rem = _mm512_mask_sub_epi32(rem, m2, rem, S2v); cv = _mm512_mask_add_epi32(cv, m2, cv, set1(1));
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
    for (kc = 0; kc < f->ndet; kc += 16) {
        int32_t relA[16] __attribute__((aligned(64))), cA[16] __attribute__((aligned(64)));
        V rel, cu, ae = vzero(), ao = vzero(), a3 = vzero(), A2v = set1(A2), dv = set1(d);
        int n = f->ndet - kc < 16 ? f->ndet - kc : 16, cnt = 0;
        for (i = 0; i < 16; i++) {
            int64_t lo = E0 + (int64_t)(kc + i) * DW - Rw, c0l = -floordiv(T0 - lo, A2);
            relA[i] = (int32_t)(T0 + A2 * c0l - lo); cA[i] = (int32_t)c0l;
        }
        rel = _mm512_load_si512((const void *)relA); cu = _mm512_load_si512((const void *)cA);
        for (l = l0; l <= l1; l++) {
            const int32_t *xl = xbase + (size_t)l * xs;
            V cs = _mm512_min_epi32(_mm512_max_epi32(cu, set1(-nv)), set1(nc));
            V A0 = _mm512_add_epi32(set1(mir ? nc - 1 : 0), sg > 0 ? cs : _mm512_sub_epi32(vzero(), cs));
            V u0 = _mm512_sub_epi32(set1(Rw), rel), idx = vzero(), w0 = vzero(), w1 = vzero();
            if (win) {
                int base = sg > 0 ? _mm512_cvtsi512_si32(A0)
                                  : _mm512_cvtsi512_si32(_mm512_permutexvar_epi32(set1(15), A0)) - (nv - 1);
                idx = _mm512_sub_epi32(A0, set1(base));
                w0 = _mm512_loadu_si512((const void *)(xl + base));
                w1 = _mm512_loadu_si512((const void *)(xl + base + 16));
            }
            if (i16) {
                V wj[NVMAX + 1];
                for (j = 0; j < nv; j++) { wj[j] = wgt_v(kind, u0, c, sm); u0 = _mm512_sub_epi32(u0, A2v); }
                for (j = 0; j < nv; j += 2) {
                    V h = j + 1 < nv ? wj[j + 1] : vzero(), xv, wp;
                    /* pair array entry i = (x[i], x[i + 1]); for sg < 0 the voxels run downwards */
                    int off = sg > 0 ? j : (j + 1 < nv ? -(j + 1) : -j);
                    xv = win ? _mm512_permutex2var_epi32(w0, _mm512_add_epi32(idx, set1(off)), w1)
                             : _mm512_i32gather_epi32(_mm512_add_epi32(A0, set1(off)), (const void *)xl, 4);
                    wp = sg > 0 ? pk2(wj[j], h) : (j + 1 < nv ? pk2(h, wj[j]) : pk2(wj[j], h));
                    a3 = _mm512_dpwssd_epi32(a3, wp, xv);
                }
                if (++cnt == f->wint) { widen(&a3, &ae, &ao); cnt = 0; }
            } else
            for (j = 0; j < nv; j++) {
                V xv = win ? _mm512_permutex2var_epi32(w0, _mm512_add_epi32(idx, set1(sg * j)), w1)
                           : _mm512_i32gather_epi32(_mm512_add_epi32(A0, set1(sg * j)), (const void *)xl, 4);
                macc(wgt_v(kind, u0, c, sm), xv, &ae, &ao);
                u0 = _mm512_sub_epi32(u0, A2v);
            }
            rel = _mm512_add_epi32(rel, dv);
            {
                __mmask16 m1 = _mm512_cmplt_epi32_mask(rel, vzero()), m2;
                rel = _mm512_mask_add_epi32(rel, m1, rel, A2v); cu = _mm512_mask_add_epi32(cu, m1, cu, set1(1));
                m2 = _mm512_cmpge_epi32_mask(rel, A2v);
                rel = _mm512_mask_sub_epi32(rel, m2, rel, A2v); cu = _mm512_mask_sub_epi32(cu, m2, cu, set1(1));
            }
        }
        if (i16) widen(&a3, &ae, &ao);
        store_acc(ae, ao, f->y + (size_t)a * f->ndet + kc, n);
    }
    (void)p;
}

static void fwd_angle(const FW *f, const P *p, int a)
{
    const int64_t *s = f->fr + (size_t)FSLOT * a;
    WC c;
    int64_t Cq = s[F_CQ], Sq = s[F_SQ], A = llabs(Cq) >= llabs(Sq) ? llabs(Cq) : llabs(Sq);
    int64_t DW = f->DW, Rw = f->kind == CS_NEAREST ? 0 : s[F_R];
    int kind = f->kind, nv, win;
    wc_make(&c, p, s);
    if (kind == CS_JOSEPH) {
        win = CS_WIN && (30 * DW) / (4 * A) + 2 <= 31;
        if (f->wint) { if (win) fwd_joseph_angle(f, p, &c, a, 1, 1); else fwd_joseph_angle(f, p, &c, a, 0, 1); }
        else if (win) fwd_joseph_angle(f, p, &c, a, 1, 0); else fwd_joseph_angle(f, p, &c, a, 0, 0);
        return;
    }
    nv = (int)((2 * Rw + DW) / (2 * A)) + 1;
    win = CS_WIN && ((15 * DW + 2 * A - 1) / (2 * A) + 1 + nv - 1) <= 31;
#define FW1(K, SM, W_) if (f->wint) fwd_win_angle(f, p, &c, K, a, nv, SM, W_, 1); else fwd_win_angle(f, p, &c, K, a, nv, SM, W_, 0)
#define FWK(K) if (c.sm) { if (win) { FW1(K, 1, 1); } else { FW1(K, 1, 0); } } else { if (win) { FW1(K, 0, 1); } else { FW1(K, 0, 0); } }
    if (kind == CS_STRIP) { FWK(CS_STRIP) }
    else if (kind == CS_LINE) { FWK(CS_LINE) }
    else { FWK(CS_NEAREST) }
}

static int fwd_ok(const P *p, const int64_t *plan)
{
    const int64_t *fr = plan + plan[H_OFFF];
    int64_t rm = rmax_of(plan, p->kind, p->nangle);
    int a;
    if (!p->grid || !fits32(p, rm)) return 0;
    if (p->kind == CS_JOSEPH) return 1;
    for (a = 0; a < p->nangle; a++) {
        const int64_t *s = fr + (size_t)FSLOT * a;
        int64_t A = llabs(s[F_CQ]) >= llabs(s[F_SQ]) ? llabs(s[F_CQ]) : llabs(s[F_SQ]);
        int64_t Rw = p->kind == CS_NEAREST ? 0 : s[F_R];
        if ((2 * Rw + p->DW) / (2 * A) + 1 > NVMAX) return 0;
    }
    return 1;
}

int cs_tomo2d_forward(const int64_t *plan, const int32_t *x, int64_t *y, int nthreads)
{
    P p;
    FW f;
    int err = load(plan, &p), nt, a, r, c;
    int64_t bnd[2], bad = 0, v, xmax = 0;
    int32_t *xm, *xT;
    size_t nm, nT;
    if (err) return err;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    if (!fwd_ok(&p, plan)) return cs_sc_forward(plan, x, y, nthreads);
    cs_tomo2d_bounds(plan, bnd);
    nt = nthr(nthreads);
    #pragma omp parallel for num_threads(nt) reduction(|:bad) reduction(max:xmax)
    for (v = 0; v < (int64_t)p.n0 * p.n1; v++) {
        int64_t xv = x[v];
        bad |= (p.mask[v] && (xv > bnd[0] || xv < -bnd[0]));
        if (p.mask[v]) { if (xv > xmax) xmax = xv; if (-xv > xmax) xmax = -xv; }
    }
    if (bad) return CS_ERR_RANGE;
    f.n0 = p.n0; f.n1 = p.n1; f.ndet = p.ndet; f.nangle = p.nangle; f.kind = p.kind; f.DW = p.DW;
    f.r0 = p.n0; f.r1 = -1; f.c0 = p.n1; f.c1 = -1;
    for (r = 0; r < p.n0; r++)
        for (c = 0; c < p.n1; c++)
            if (p.mask[(size_t)r * p.n1 + c]) {
                if (r < f.r0) f.r0 = r;
                if (r > f.r1) f.r1 = r;
                if (c < f.c0) f.c0 = c;
                if (c > f.c1) f.c1 = c;
            }
    f.xs0 = FP + p.n1 + XR; f.xs1 = FP + p.n0 + XR;
    f.fr = plan + plan[H_OFFF]; f.y = y;
    nm = (size_t)p.n0 * f.xs0 + 64; nT = (size_t)p.n1 * f.xs1 + 64;
    xm = (int32_t *)calloc(nm, sizeof(int32_t)); xT = (int32_t *)calloc(nT, sizeof(int32_t));
    if (xm == NULL || xT == NULL) { free(xm); free(xT); return CS_ERR_SPACE; }
    #pragma omp parallel for num_threads(nt)
    for (r = 0; r < p.n0; r++) {
        int c1;
        for (c1 = 0; c1 < p.n1; c1++) { size_t i = (size_t)r * p.n1 + c1; xm[(size_t)r * f.xs0 + FP + c1] = p.mask[i] ? x[i] : 0; }
    }
    #pragma omp parallel for num_threads(nt)
    for (c = 0; c < p.n1; c += 16) {
        int r0, c1, rr;
        for (rr = 0; rr < p.n0; rr += 16)
            for (r0 = rr; r0 < rr + 16 && r0 < p.n0; r0++)
                for (c1 = c; c1 < c + 16 && c1 < p.n1; c1++)
                    xT[(size_t)c1 * f.xs1 + FP + r0] = xm[(size_t)r0 * f.xs0 + FP + c1];
    }
    {   /* int16 path: ops per line = pairs of the widest window */
        int nvm = 2;
        if (p.kind != CS_JOSEPH) {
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
        #pragma omp parallel for num_threads(nt)
        for (r = 0; r < p.n0; r++) {
            int32_t *q = xm + (size_t)r * f.xs0;
            int i;
            for (i = 0; i < f.xs0 - 1; i++) q[i] = (int32_t)((uint32_t)(uint16_t)q[i] | ((uint32_t)q[i + 1] << 16));
            q[f.xs0 - 1] = (int32_t)(uint16_t)q[f.xs0 - 1];
        }
        #pragma omp parallel for num_threads(nt)
        for (c = 0; c < p.n1; c++) {
            int32_t *q = xT + (size_t)c * f.xs1;
            int i;
            for (i = 0; i < f.xs1 - 1; i++) q[i] = (int32_t)((uint32_t)(uint16_t)q[i] | ((uint32_t)q[i + 1] << 16));
            q[f.xs1 - 1] = (int32_t)(uint16_t)q[f.xs1 - 1];
        }
    }
    f.xm = xm; f.xT = xT;
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
    for (a = 0; a < p.nangle; a++) fwd_angle(&f, &p, a);
    free(xm); free(xT);
    return 0;
}
