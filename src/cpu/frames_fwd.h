/* Forward of frames plans (one bin per angle), shared by src/avx512 and src/avx2.
 *
 * y[j] is one strip of the volume, so only the voxels near the ray count: the
 * walk goes over the lines of the volume (rows if |cos| >= |sin|, else columns)
 * and takes the nv voxels of each line that the bin can reach: n nv voxels per
 * frame, not n^2. Lanes = VL consecutive lines of one frame, so the weight code
 * and the per-angle constants are those of the grid operators, and results are
 * bit-identical. One OpenMP task per group of frames, one writer per output.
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

#define FRNV 16               /* most voxels per line; at most the padding FP */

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

AI int64_t frm_walk(const FW *f, const int64_t *s, const WC *c, int kind, int nv, int NB, int sm, int i16)
{
    const int64_t Cq = s[F_CQ], Sq = s[F_SQ], DW = f->DW, E0 = s[F_E0];
    const int rows = llabs(Cq) >= llabs(Sq), mir = rows ? Cq < 0 : Sq > 0, sg = mir ? -1 : 1;
    const int nc = rows ? f->n1 : f->n0, xs = rows ? f->xs0 : f->xs1;
    const int64_t A2 = 2 * (rows ? llabs(Cq) : llabs(Sq)), d = rows ? -2 * Sq : 2 * Cq;
    const int64_t T0 = rows ? (int64_t)(f->n0 - 1) * Sq - (int64_t)(f->n1 - 1) * (A2 / 2)
                            : -(int64_t)(f->n1 - 1) * Cq - (int64_t)(f->n0 - 1) * (A2 / 2);
    const int32_t Rw = kind == CS_NEAREST ? 0 : (int32_t)s[F_R];
    const int32_t *xbase = (rows ? f->xm : f->xT) + FP;
    int64_t lo, hi, la = rows ? f->r0 : f->c0, lb = rows ? f->r1 : f->c1, a, b, l;
    int64_t M, st, rel, cc, rel0, cc0, q;   /* position of the first voxel relative to lo, in [0, M) */
    int32_t relA[VL] __attribute__((aligned(64))), idA[VL] __attribute__((aligned(64)));
    V relv, idv, Mv, rs, is, w1v, ae = vzero(), ao = vzero(), a3 = vzero(), A2v = set1((int32_t)A2);
    int i, j, dc, cnt = 0;

    if (kind == CS_JOSEPH) { int64_t ce = floordiv(2 * E0 + DW, 2); lo = ce - A2; hi = ce + 1 + A2; }
    else if (kind == CS_STRIP_FAST) { lo = E0 + s[F_R] - (NB - 1) * DW; hi = E0 + s[F_R] + DW; }
    else { lo = E0 - Rw; hi = E0 + DW + Rw; }
    /* lines with T0 + l d <= hi and T0 + l d + (nc - 1) A2 >= lo */
    a = lo - (int64_t)(nc - 1) * A2 - T0; b = hi - T0;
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
        const int32_t *xl = xbase + (size_t)l * xs;
        const int nl = lb - l + 1 < VL ? (int)(lb - l + 1) : VL;
        V u0 = fv_sub(set1(Rw), relv), z = relv, wj[FRNV + 1];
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
        if (i16) {                          /* xl[i] = the pair (x[i], x[i + 1]) */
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
    return fv_sum64(fv_add64(ae, ao));
}

static int64_t frm_one(const FW *f, const P *p, int j)
{
    const int64_t *s = f->fr + (size_t)FSLOT * j;
    const int nv = frm_nv(p, s);
    WC c;
    wc_make(&c, p, s);
#define FRW(K, NV, NB, SM) (f->wint ? frm_walk(f, s, &c, K, NV, NB, SM, 1) : frm_walk(f, s, &c, K, NV, NB, SM, 0))
    switch (p->kind) {
    case CS_JOSEPH: return FRW(CS_JOSEPH, 2, 0, 0);
    case CS_NEAREST: return FRW(CS_NEAREST, nv, 0, 1);
    case CS_LINE: return c.sm ? FRW(CS_LINE, nv, 0, 1) : FRW(CS_LINE, nv, 0, 0);
    case CS_STRIP_FAST: {
        const int nb = (int)(2 * s[F_R] / f->DW + 2);
        int32_t buf[FT_LEN(NBF)];
        struct FTs t;                   /* one table at a time: a scan can have millions of frames */
        AT at;
        memset(&at, 0, sizeof at);
        ft_one(p, j, &t, buf);
        at_one(p, &t, &at);
        c.at = &at;
        if (nb == 3) return FRW(CS_STRIP_FAST, nv, 3, 0);
        if (nb == 4) return FRW(CS_STRIP_FAST, nv, 4, 0);
        return FRW(CS_STRIP_FAST, nv, nb, 0);
    }
    default: return c.sm ? FRW(CS_STRIP, nv, 0, 1) : FRW(CS_STRIP, nv, 0, 0);
    }
}

static void frm_forward(const FW *f, const P *p, int nt)
{
    int j;
    #pragma omp parallel for num_threads(nt) schedule(dynamic, 32)
    for (j = 0; j < p->nangle; j++) f->y[j] = f->dm && !f->dm[j] ? 0 : frm_one(f, p, j);
}
