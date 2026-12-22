/* Forward and back of frames plans (one bin per angle), shared by src/avx512 and src/avx2.
 *
 * y[j] is one strip of the volume, so only the voxels near the ray count: the
 * walk goes over the lines of the volume (rows if |cos| >= |sin|, else columns)
 * and takes the nv voxels of each line that the bin can reach: n nv voxels per
 * frame, not n^2. Lanes = VL consecutive lines of one frame, so the weight code
 * and the per-angle constants are those of the grid operators, and results are
 * bit-identical. One writer per output: forward has one OpenMP task per group of
 * frames, back one per band of lines (frm_back).
 *
 * With T(l) = T0 + l d the position of the first voxel of line l and A2 the step
 * along a line, every kind has a range [lo, hi] of voxel positions outside which
 * its weight is 0:
 *   STRIP, LINE, NEAREST  E0 - Rw .. E0 + DW + Rw
 *   STRIP_FAST            E0 + R - (nb - 1) DW .. E0 + R + DW (the nb bins of its table)
 *   JOSEPH                within A2 = mx of the bin centre
 * Lines on which no voxel lies in the range are not walked; on the others the
 * first voxel c satisfies -nv <= c < nc + 1, inside the zero padding of xm / xT.
 *
 * The including file defines V, VL and the fv_* primitives below. */

#include <sys/mman.h>

#define FRNV 16               /* most voxels per line, a multiple of 4; at most the padding FP */

/* voxels per line and, for STRIP_FAST, bins of the table; 0 if this path does not apply */
static int frm_nv(const P *p, const int64_t *s)
{
    int64_t A = llabs(s[F_CQ]) >= llabs(s[F_SQ]) ? llabs(s[F_CQ]) : llabs(s[F_SQ]), len;
    if (p->kind == CS_JOSEPH) return 2;
    if (p->kind == CS_STRIP_FAST) {
        int64_t nb = 2 * s[F_R] / p->DW + 2;
        if (nb > NBF || (nb + 1) * p->DW + 2 * (FRNV + 1) * A >= ((int64_t)1 << 31)) return 0;
        len = nb * p->DW - 1;
    } else len = 2 * (p->kind == CS_NEAREST ? 0 : s[F_R]) + p->DW;
    len = len / (2 * A) + 1;
    return len <= FRNV ? (int)len : 0;
}

/* STRIP_FAST weight of the voxels at z = t - (E0 + R - (NB - 1) DW) >= 0 */
AI V frm_fastw(const AT *at, V z, int NB, int32_t DW)
{
    V rem = z, w[NBF], res;
    int i;
    for (i = 1; i < NB; i++) rem = fv_sub_ge(rem, z, set1(i * DW), set1(DW));
    fastw(at, rem, NB, w);
    res = w[NB - 1];
    for (i = 1; i < NB; i++) res = fv_sel_ge(res, z, set1(i * DW), w[NB - 1 - i]);
    return fv_sel_ge(res, z, set1(NB * DW), vzero());
}

/* mode: the sum of w x over the frame by int16 pairs or int64 products, or x += w yv on the lines of xo */
enum { FRM_SUM64, FRM_SUM16, FRM_BACK };
AI int64_t frm_walk(const FW *f, const int64_t *s, const WC *c, int kind, int nv, int NB, int sm, int mode,
                    int64_t la, int64_t lb, int64_t *xo, int32_t yv)
{
    const int i16 = mode == FRM_SUM16;
    const int64_t Cq = s[F_CQ], Sq = s[F_SQ], DW = f->DW, E0 = s[F_E0];
    const int rows = llabs(Cq) >= llabs(Sq), mir = rows ? Cq < 0 : Sq > 0, sg = mir ? -1 : 1;
    const int nc = rows ? f->n1 : f->n0, xs = rows ? f->xs0 : f->xs1;
    const int64_t A2 = 2 * (rows ? llabs(Cq) : llabs(Sq)), d = rows ? -2 * Sq : 2 * Cq;
    const int64_t T0 = rows ? (int64_t)(f->n0 - 1) * Sq - (int64_t)(f->n1 - 1) * (A2 / 2)
                            : -(int64_t)(f->n1 - 1) * Cq - (int64_t)(f->n0 - 1) * (A2 / 2);
    const int32_t Rw = kind == CS_NEAREST ? 0 : (int32_t)s[F_R];
    const int32_t *xbase = mode == FRM_BACK ? NULL : (rows ? f->xm : f->xT) + FP;
    const int b0 = rows ? f->c0 : f->r0, b1 = rows ? f->c1 : f->r1;       /* the box, along a line */
    int64_t lo, hi, a, b, l;
    int64_t M, st, rel, cc, rel0, cc0, q;   /* position of the first voxel relative to lo, in [0, M) */
    int32_t relA[VL] __attribute__((aligned(64))), idA[VL] __attribute__((aligned(64)));
    V relv, idv, Mv, rs, is, w1v, ae = vzero(), ao = vzero(), a3 = vzero(), A2v = set1((int32_t)A2);
    int i, j, dc, cnt = 0;

    if (kind == CS_JOSEPH) { int64_t ce = floordiv(2 * E0 + DW, 2); lo = ce - A2; hi = ce + 1 + A2; }
    else if (kind == CS_STRIP_FAST) { lo = E0 + s[F_R] - (NB - 1) * DW; hi = E0 + s[F_R] + DW; }
    else { lo = E0 - Rw; hi = E0 + DW + Rw; }
    /* lines with a voxel of the box in the range: T0 + l d + (first) A2 <= hi and T0 + l d + (last) A2 >= lo */
    a = lo - (int64_t)(mir ? nc - 1 - b0 : b1) * A2 - T0; b = hi - (int64_t)(mir ? nc - 1 - b1 : b0) * A2 - T0;
    if (d == 0) { if (a > 0 || b < 0) return 0; }
    else {
        int64_t e = d > 0 ? d : -d, a1 = d > 0 ? a : -b, b1 = d > 0 ? b : -a, l0 = -floordiv(-a1, e), l1 = floordiv(b1, e);
        if (l0 > la) la = l0;
        if (l1 < lb) lb = l1;
    }
    if (la > lb) return 0;
    if (kind == CS_JOSEPH) {        /* doubled units: rem = offset of the bin centre from voxel cc; it falls as T rises */
        int64_t V0 = 2 * E0 + DW - 2 * (T0 + la * d);
        M = 2 * A2; st = -2 * d; cc = floordiv(V0, M); rel = V0 - cc * M; dc = -1;
    } else {
        int64_t t = T0 + la * d - lo;
        M = A2; st = d; cc = -floordiv(t, M); rel = t + cc * M; dc = 1;
    }
    /* the lanes, line by line (|st| <= M: at most one wrap), then the step of VL lines */
    rel0 = rel; cc0 = cc;
    for (i = 0; i < VL; i++) {
        relA[i] = (int32_t)rel; idA[i] = (int32_t)(mir ? nc - 1 - cc : cc) + i * xs;
        rel += st;
        if (rel < 0) { rel += M; cc += dc; } else if (rel >= M) { rel -= M; cc -= dc; }
    }
    q = cc - cc0; rel -= rel0;
    if (rel < 0) { rel += M; q += dc; }    /* now VL st = rel - dc q M with 0 <= rel < M */
    relv = fv_load(relA); idv = fv_load(idA);
    Mv = set1((int32_t)M); rs = set1((int32_t)rel); is = set1((int32_t)(sg * q)); w1v = set1(-sg * dc);
    for (l = la; l <= lb; l += VL) {
        const int32_t *xl = mode == FRM_BACK ? NULL : xbase + (size_t)l * xs;
        const int nl = lb - l + 1 < VL ? (int)(lb - l + 1) : VL;
        V u0 = fv_sub(set1(Rw), relv), z = relv, wj[FRNV + 4];
        if (kind == CS_JOSEPH) {
            if (c->smj) {
                wj[0] = mulc_shr(fv_sub(Mv, relv), c->RJl, vzero(), 1, c->shK1);
                wj[1] = mulc_shr(relv, c->RJl, vzero(), 1, c->shK1);
            } else {
                wj[0] = mulc_shr(fv_sub(Mv, relv), c->RJl, c->RJh, 0, c->shK1);
                wj[1] = mulc_shr(relv, c->RJl, c->RJh, 0, c->shK1);
            }
        } else if (kind == CS_STRIP_FAST) {
            for (j = 0; j < nv; j++) { wj[j] = frm_fastw(c->at, z, NB, (int32_t)DW); z = fv_add(z, A2v); }
        } else {
            for (j = 0; j < nv; j++) { wj[j] = wgt_v(kind, u0, c, sm); u0 = fv_sub(u0, A2v); }
        }
        if (mode == FRM_BACK) {
            int64_t *xol = xo + FP + (size_t)l * xs;
            for (j = nv; j & 3; j++) wj[j] = vzero();
            for (j = 0; j < nv; j += 4) {
                if (nv - j <= 2) {
                    if (mir) fv_add2(xol, fv_sub(idv, set1(j + 1)), wj[j + 1], wj[j], set1(yv), nl);
                    else fv_add2(xol, fv_add(idv, set1(j)), wj[j], wj[j + 1], set1(yv), nl);
                } else if (mir) fv_add4(xol, fv_sub(idv, set1(j + 3)), wj[j + 3], wj[j + 2], wj[j + 1], wj[j], set1(yv), nl);
                else fv_add4(xol, fv_add(idv, set1(j)), wj[j], wj[j + 1], wj[j + 2], wj[j + 3], set1(yv), nl);
            }
        } else if (i16) {                   /* xl[i] = the pair (x[i], x[i + 1]) */
            for (j = 0; j + 1 < nv; j += 2)
                a3 = fv_dp(a3, mir ? pk2(wj[j + 1], wj[j]) : pk2(wj[j], wj[j + 1]),
                           fv_gather(xl, fv_add(idv, set1(mir ? -(j + 1) : j)), nl));
            if (j < nv) a3 = fv_dp(a3, wj[j], fv_gather(xl, fv_add(idv, set1(sg * j)), nl));
            if (++cnt == f->wint) { widen(&a3, &ae, &ao); cnt = 0; }
        } else
            for (j = 0; j < nv; j++) macc(wj[j], fv_gather(xl, fv_add(idv, set1(sg * j)), nl), &ae, &ao);
        relv = fv_add(relv, rs); idv = fv_add(idv, is);
        idv = fv_add_ge(idv, relv, Mv, w1v);
        relv = fv_sub_ge(relv, relv, Mv, Mv);
    }
    if (i16) widen(&a3, &ae, &ao);
    return mode == FRM_BACK ? 0 : fv_sum64(fv_add64(ae, ao));
}

/* frame j over the lines la .. lb of its direction (at: its table, STRIP_FAST): the sum, or with xo the products
 * with yv added to the lines of xo */
static int64_t frm_one(const FW *f, const P *p, int j, const AT *at, int la, int lb, int64_t *xo, int32_t yv)
{
    const int64_t *s = f->fr + (size_t)FSLOT * j;
    const int nv = frm_nv(p, s);
    WC c;
    wc_make(&c, p, s);
    c.at = at;
#define FRW(K, NV, NB, SM) (xo ? frm_walk(f, s, &c, K, NV, NB, SM, FRM_BACK, la, lb, xo, yv) : \
                            f->wint ? frm_walk(f, s, &c, K, NV, NB, SM, FRM_SUM16, la, lb, NULL, 0) : \
                                      frm_walk(f, s, &c, K, NV, NB, SM, FRM_SUM64, la, lb, NULL, 0))
    switch (p->kind) {
    case CS_JOSEPH: return FRW(CS_JOSEPH, 2, 0, 0);
    case CS_NEAREST: return FRW(CS_NEAREST, nv, 0, 1);
    case CS_LINE: return c.sm ? FRW(CS_LINE, nv, 0, 1) : FRW(CS_LINE, nv, 0, 0);
    case CS_STRIP_FAST: {
        const int nb = (int)(2 * s[F_R] / f->DW + 2);
        if (nb == 3) return FRW(CS_STRIP_FAST, nv, 3, 0);
        if (nb == 4) return FRW(CS_STRIP_FAST, nv, 4, 0);
        return FRW(CS_STRIP_FAST, nv, nb, 0);
    }
    default: return c.sm ? FRW(CS_STRIP, nv, 0, 1) : FRW(CS_STRIP, nv, 0, 0);
    }
}

static int frm_rows(const FW *f, int j)
{
    const int64_t *s = f->fr + (size_t)FSLOT * j;
    return llabs(s[F_CQ]) >= llabs(s[F_SQ]);
}

/* the STRIP_FAST table of one frame (a scan can have millions: never all of them at once) */
static void frm_table(const P *p, int j, AT *at)
{
    int32_t buf[FT_LEN(NBF)];
    struct FTs t;
    memset(at, 0, sizeof *at);
    ft_one(p, j, &t, buf);
    at_one(p, &t, at);
}

static void frm_forward(const FW *f, const P *p, int nt)
{
    int j;
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 32)
    for (j = 0; j < p->nangle; j++) {
        AT at;
        int rows = frm_rows(f, j);
        if (f->dm && !f->dm[j]) { f->y[j] = 0; continue; }
        if (p->kind == CS_STRIP_FAST) frm_table(p, j, &at);
        f->y[j] = frm_one(f, p, j, &at, rows ? f->r0 : f->c0, rows ? f->r1 : f->c1, NULL, 0);
    }
}

/* Back of frames plans. Frames that walk rows add into xr, the others into a transposed copy xt. A task owns a band
 * of lines of one of them and does all the frames there: one writer per element, and the band stays in the L2 cache
 * whatever the order of the frames. Then x = xr + xt' in the masks. Call it only if fwd_ok. */
#ifndef FRB_LINES
#define FRB_LINES 64          /* lines per band, at most (a multiple of VL) */
#endif
#define FRB_CHUNK 16384       /* STRIP_FAST: frames per set of tables */

/* n zeros, on huge pages if the system has them: the page faults cost more than the additions of a short scan */
static int64_t *frm_zeros(size_t n, int nt)
{
    const size_t hp = (size_t)1 << 21, part = (size_t)1 << 18;
    void *b = NULL;
    int64_t i, np = (int64_t)((n + part - 1) / part);
    if (posix_memalign(&b, hp, (n * sizeof(int64_t) + hp - 1) / hp * hp)) return NULL;
#ifdef MADV_HUGEPAGE
    if (n * sizeof(int64_t) >= hp) madvise(b, (n * sizeof(int64_t) + hp - 1) / hp * hp, MADV_HUGEPAGE);
#endif
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (i = 0; i < np; i++) memset((int64_t *)b + i * part, 0, sizeof(int64_t) * (i == np - 1 ? n - i * part : part));
    return (int64_t *)b;
}

static int frm_back(const P *p, const int64_t *plan, const int32_t *y, int64_t *x, int nthreads,
                    const uint8_t *vm, const uint8_t *dm)
{
    const int nt = nthr(nthreads), fast = p->kind == CS_STRIP_FAST, chunk = fast ? FRB_CHUNK : p->nangle;
    FW f;
    int64_t bnd[2], bad = 0, *buf[2] = {NULL, NULL};
    int *list, n[2], j, j0, r, t, bl, err = CS_ERR_SPACE;
    AT *at = NULL;
    if (x == NULL || y == NULL) return CS_ERR_ARG;
    cs_tomo2d_bounds(plan, bnd);
    for (j = 0; j < p->nangle; j++) if (!dm || dm[j]) bad |= (y[j] > bnd[1] || y[j] < -bnd[1]);
    if (bad) return CS_ERR_RANGE;
    memset(&f, 0, sizeof f);
    mk_box(p, vm, &f.r0, &f.r1, &f.c0, &f.c1);
    if (f.r1 < 0) { memset(x, 0, sizeof(int64_t) * (size_t)p->n0 * p->n1); return 0; }
    f.n0 = p->n0; f.n1 = p->n1; f.kind = p->kind; f.DW = p->DW; f.fr = p->fr;
    f.xs0 = 2 * FP + p->n1; f.xs1 = 2 * FP + p->n0;
    /* about 4 bands per thread */
    bl = ((f.r1 - f.r0 + f.c1 - f.c0 + 2) / (4 * nt) + VL - 1) / VL * VL;
    if (bl < VL) bl = VL;
    if (bl > FRB_LINES) bl = FRB_LINES;
    list = (int *)malloc(sizeof(int) * 2 * (size_t)(chunk < p->nangle ? chunk : p->nangle));
    if (fast) at = (AT *)_mm_malloc(sizeof(AT) * (size_t)(chunk < p->nangle ? chunk : p->nangle), 64);
    if (list == NULL || (fast && at == NULL)) goto done;
    for (j0 = 0; j0 < p->nangle; j0 += chunk) {
        const int j1 = p->nangle - j0 < chunk ? p->nangle : j0 + chunk, nl0 = f.r1 - f.r0 + 1, nl1 = f.c1 - f.c0 + 1;
        int b0, b1;
        n[0] = n[1] = 0;                 /* row frames from the front of list, column frames from the end */
        for (j = j0; j < j1; j++) {
            if ((dm && !dm[j]) || y[j] == 0) continue;
            if (frm_rows(&f, j)) list[n[0]++] = j; else list[2 * (j1 - j0) - ++n[1]] = j;
        }
        if (n[0] && !buf[0] && (buf[0] = frm_zeros((size_t)p->n0 * f.xs0, nt)) == NULL) goto done;
        if (n[1] && !buf[1] && (buf[1] = frm_zeros((size_t)p->n1 * f.xs1, nt)) == NULL) goto done;
        if (fast) {
            #pragma omp parallel for num_threads(nt) schedule(static)
            for (j = j0; j < j1; j++) if ((!dm || dm[j]) && y[j] != 0) frm_table(p, j, at + (j - j0));
        }
        b0 = n[0] ? (nl0 + bl - 1) / bl : 0; b1 = n[1] ? (nl1 + bl - 1) / bl : 0;
        #pragma omp parallel for num_threads(nt) schedule(dynamic, 1)
        for (t = 0; t < b0 + b1; t++) {
            const int col = t >= b0, la = col ? f.c0 + (t - b0) * bl : f.r0 + t * bl, end = col ? f.c1 : f.r1;
            const int lb = la + bl - 1 < end ? la + bl - 1 : end;
            int i;
            for (i = 0; i < n[col]; i++) {
                const int k = col ? list[2 * (j1 - j0) - 1 - i] : list[i];
                frm_one(&f, p, k, fast ? at + (k - j0) : NULL, la, lb, buf[col], y[k]);
            }
        }
    }
    #pragma omp parallel for num_threads(nt) schedule(static)
    for (r = 0; r < p->n0; r += 16) {
        int c0, c, q;
        for (c0 = 0; c0 < p->n1; c0 += 16)
            for (q = r; q < r + 16 && q < p->n0; q++) {
                const size_t v = (size_t)q * p->n1;
                const int64_t *b = buf[0] ? buf[0] + (size_t)q * f.xs0 + FP : NULL;
                for (c = c0; c < c0 + 16 && c < p->n1; c++)
                    x[v + c] = !p->mask[v + c] || (vm && !vm[v + c]) ? 0
                               : (b ? b[c] : 0) + (buf[1] ? buf[1][(size_t)c * f.xs1 + FP + q] : 0);
            }
    }
    err = 0;
done:
    free(list); free(buf[0]); free(buf[1]); _mm_free(at);
    return err;
}
