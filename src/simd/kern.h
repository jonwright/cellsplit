/* Vector kernels, included once per ISA after an ops_*.h file and ISANAME.
 * Lanes are consecutive voxels of a row. Same selects and clamps as phi_bf /
 * chord_bf. 64-bit products: with G <= 31 the clamped operand vc (<= mn2 <
 * 2^32) and a3 (< 2^32) fit 32 bits, so a * B = a*Blo + ((a*Bhi) << 32) with two
 * 32x32->64 multiplies (exact, the true product is < 2^63); q1 * q2 and q1 * HMX
 * have both factors < 2^32 (one multiply). Weights are < 2^31, so the signed
 * 32x32->64 multiply w * x (x, y int32) is exact. */
#define CAT_(a, b) a##_##b
#define CAT(a, b) CAT_(a, b)
#define FN(n) CAT(n, ISANAME)
#define MUL64A32(a, lo, hi) V_ADD(V_MULU32(a, lo), V_SLL32(V_MULU32(a, hi)))

static void FN(weights)(const P *p, const Fr *f, int nb, int m, const int64_t *d0,
                        int64_t (*w)[CH])
{
    const int K = p->K, W = p->W;
    const int n = (m + VL - 1) / VL * VL;
    const VCNT cK = V_CNT(K), cK1 = V_CNT(K + 1), cW = V_CNT(W), cW1 = V_CNT(W + 1);
    const VT Z = V_ZERO();
    const VT vmn = V_SET1(f->mn), vR = V_SET1(f->R), vr = V_SET1(f->r);
    const VT RMNl = V_SET1(f->RMN & 0xffffffffLL), RMNh = V_SET1(f->RMN >> 32);
    const VT RMXl = V_SET1(f->RMX & 0xffffffffLL), RMXh = V_SET1(f->RMX >> 32);
    const VT vHMX = V_SET1(f->HMX), vHMXh = V_SET1(f->HMX >> 1);
    const VT oneW = V_SET1((int64_t)1 << W), halfW = V_SET1((int64_t)1 << (W - 1));
    const VT vR2 = V_SET1(2 * f->R), vr2 = V_SET1(2 * f->r), vmn2 = V_SET1(2 * f->mn);
    const int mn0 = (f->mn == 0);
    int i, j;
    if (p->kind == CS_NEAREST) {
        for (i = 0; i < n; i += VL) V_STORE(&w[0][i], oneW);
    } else if (p->kind == CS_STRIP) {
        for (i = 0; i < n; i += VL) {
            const VT dd = V_LOAD(d0 + i);
            VT prev = Z;
            for (j = 0; j <= nb; j++) {
                const VT u = V_ADD(dd, V_SET1((int64_t)j * p->DW));
                const VT au = V_SELGT(Z, u, V_SUB(Z, u), u);
                const VT v = V_SUB(vR, au);
                const VT v0 = V_SELGT(v, Z, v, Z);
                const VT vc = V_SELGT(vmn, v0, v0, vmn);
                const VT q1 = V_SRL(MUL64A32(vc, RMNl, RMNh), cK);
                const VT q2 = V_SRL(MUL64A32(vc, RMXl, RMXh), cK);
                const VT c2 = V_SRL(V_MULU32(q1, q2), cW1);
                VT a3 = V_SUB(V_ADD(v0, v0), vmn), c3, pn, res;
                a3 = V_SELGT(a3, Z, a3, Z);
                c3 = V_SRL(MUL64A32(a3, RMXl, RMXh), cK1);
                pn = V_SELGT(au, vr, c2, c3);
                res = V_SELGT(u, Z, V_SUB(oneW, pn), pn);
                res = V_SELEQ(u, Z, halfW, res);
                if (j > 0) V_STORE(&w[j - 1][i], V_SUB(res, prev));
                prev = res;
            }
        }
    } else {
        for (i = 0; i < n; i += VL) {
            const VT dd = V_LOAD(d0 + i);
            for (j = 0; j < nb; j++) {
                const VT s = V_ADD(dd, V_SET1(2 * (int64_t)j * p->DW));
                const VT au = V_SELGT(Z, s, V_SUB(Z, s), s);
                const VT v = V_SUB(vR2, au);
                const VT v0 = V_SELGT(v, Z, v, Z);
                const VT vc = V_SELGT(vmn2, v0, v0, vmn2);
                const VT q1 = V_SRL(MUL64A32(vc, RMNl, RMNh), cK1);
                const VT c2 = V_SRL(V_MULU32(q1, vHMX), cW);
                VT base = V_SELGT(au, vr2, c2, vHMX);
                if (mn0) base = V_SELEQ(v, Z, vHMXh, base);
                V_STORE(&w[j][i], base);
            }
        }
    }
}

/* w[j][i] *= x[i] (signed 32 x 32 -> 64) */
static void FN(mulx)(int nb, int m, int64_t (*w)[CH], const int32_t *xv)
{
    const int n = (m + VL - 1) / VL * VL;
    int i, j;
    for (i = 0; i < n; i += VL) {
        const VT xx = V_LOADX32(xv + i);
        for (j = 0; j < nb; j++) V_STORE(&w[j][i], V_MULS32(V_LOAD(&w[j][i]), xx));
    }
}

/* xr[i] += sum_j w[j][i] * y[kk[i] + j]; kk[m..] must be valid indices */
static void FN(gather)(int nb, int m, const int64_t *kk, int64_t (*w)[CH],
                       const int32_t *ypad, int64_t *xr)
{
    int64_t tmp[VL];
    int i, j, l;
    for (i = 0; i < m; i += VL) {
        VT s = V_ZERO();
        for (j = 0; j < nb; j++)
            s = V_ADD(s, V_MULS32(V_LOAD(&w[j][i]), V_GATHER32(ypad + j, kk + i)));
        if (i + VL <= m) {
            V_STORE(xr + i, V_ADD(V_LOAD(xr + i), s));
        } else {
            V_STORE(tmp, s);
            for (l = 0; i + l < m; l++) xr[i + l] += tmp[l];
        }
    }
}
#undef MUL64A32
#undef FN
#undef CAT
#undef CAT_
