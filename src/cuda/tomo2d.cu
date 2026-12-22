/* CUDA forward / back for cellsplit/tomo2d.h. plan, bounds, lost, nnz, csr, csc are the CPU code
 * of src/scalar_inc/tomo2d.c (forward and back renamed cpu_*, see the Makefile; the CPU operators are unused). The weights are
 * the oracle's integer arithmetic, so results are bit-identical to the CPU.
 * forward: one thread per matrix row, gathers over the voxels of its strip, one int64 register.
 * back: one thread per voxel, loops over the angles (frames plans: those that reach its tile), one int64 register.
 * No atomics. */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include "cellsplit/tomo2d.h"

#define MAGIC 0x43533244LL
#define HDR 32
#define FSLOT 16
enum { H_MAGIC, H_N0, H_N1, H_KIND, H_G, H_W, H_GRID, H_NANGLE, H_NDET, H_NROW,
       H_NACTIVE, H_DW, H_OFFF, H_OFFM, H_LEN };
enum { F_CQ, F_SQ, F_R, F_r, F_MN, F_MX, F_RMN, F_RMX, F_HMX, F_SPAN, F_E0, F_RJ };

struct Pd {                      /* kernel parameters */
    int n0, n1, G, W, K, ndet, nangle;
    int64_t DW;
    int32_t DW32;
    int dws;                     /* log2 DW if DW is a power of two, else -1 */
    uint64_t recip;              /* UINT64_MAX / DW <= 2^64 / DW; recip + 1 >= 2^64 / DW */
    const int64_t *fr;
    const uint8_t *mask;
    uint32_t U32, recip32, mask32; /* fast back: U = DW (JOSEPH: 2 DW), recip32 = 2^32 / U, U - 1 if U = 2^us */
    int us;                      /* log2 U if U is a power of two, else -1 */
    int64_t U, bias;             /* fast back: bias = U nb >= the largest |position offset in a block| */
    int nb;
    int xs0, xs1;                /* fwd: padded row length of xm (n1 + 2 FP) and of xT (n0 + 2 FP) */
    int ystride;                 /* fast back: padded y row length */
    const int32_t *tab;          /* CS_STRIP_FAST: per-angle tables, 12 NB int32 each (cs_cuda_fast_tables) */
    int jsm;                     /* JOSEPH: RJ << (31 - K) < 2^32 for every angle (hat weights by one umulhi, Fc.RJs) */
    int wint;                    /* steps (lines forward, angles back) summed in int32 before widening; 0 = int64 only */
    int br0, br1, bc0, bc1;      /* bounding box of the voxels that take part: only these lines (forward) and voxels (back) are done */
    int nact;                    /* back: angles to do, alist[nact] (NULL: all of them) */
    const uint8_t *dm;           /* data mask (NULL = all rows) */
    const int *alist, *klo, *khi;   /* data mask: angles with a selected row, first / last selected bin per angle */
};

/* I32: products are summed in int32 over wint steps, then added to the int64 sum (host: wint_calc, no overflow) */
template <bool I32> struct Acc { typedef int64_t T; };
template <> struct Acc<true> { typedef int32_t T; };

extern "C" int cs_cuda_fast_tables(const int64_t *plan, int NBT, int32_t *out);

extern "C" { double cs_cuda_last_kernel_ms = 0, cs_cuda_last_prep_ms = 0; }

/* per-frame constants. 32-bit where the oracle's arithmetic fits (G <= 31, see src/simd/kern.h) */
struct Fc {
    int64_t Cq, Sq, E0;
    int32_t R, r;
    uint32_t RJs, mn, RMNl, RMNh, RMXl, RMXh, HMX, mx2, RJl, RJh;  /* JOSEPH: mx2 = 2 mx, RJ = (RJh:RJl) < 2^(W+3) */
};

/* JOSEPH: the hat half-width mx takes the place of R (bin range and walk limits) */
template <int KIND>
__device__ __forceinline__ Fc getf(const Pd &p, int a)
{
    const int64_t *s = p.fr + (size_t)FSLOT * a;
    Fc f;
    int64_t rmn = s[F_RMN], rmx = s[F_RMX];
    f.Cq = s[F_CQ]; f.Sq = s[F_SQ]; f.R = (int32_t)(KIND == CS_JOSEPH ? s[F_MX] : s[F_R]); f.r = (int32_t)s[F_r]; f.E0 = s[F_E0];
    f.mn = (uint32_t)s[F_MN]; f.HMX = (uint32_t)s[F_HMX];
    f.RMNl = (uint32_t)rmn; f.RMNh = (uint32_t)(rmn >> 32);
    f.RJs = (uint32_t)(s[F_RJ] << (31 - p.K));
    f.mx2 = (uint32_t)(2 * s[F_MX]); f.RJl = (uint32_t)s[F_RJ]; f.RJh = (uint32_t)(s[F_RJ] >> 32);
    f.RMXl = (uint32_t)rmx; f.RMXh = (uint32_t)(rmx >> 32);
    return f;
}

/* a * (hi:lo), a < 2^32, exact product < 2^63 */
template <bool SM>   /* SM: hi == 0, a single 32 x 32 -> 64 multiply */
__device__ __forceinline__ uint64_t mulA(uint32_t a, uint32_t lo, uint32_t hi)
{
    if (SM) return (uint64_t)a * lo;
    return (uint64_t)a * lo + ((uint64_t)(a * hi) << 32);
}

/* positions relative to the voxel centre are int32 (host checks the range, else CPU) */
template <bool SM>
__device__ __forceinline__ int64_t phin(const Pd &p, const Fc &f, int32_t u) /* u < 0 */
{
    if (u <= -f.R) return 0;
    uint32_t v = (uint32_t)(u + f.R);
    if (u < -f.r) {
        uint32_t q1 = (uint32_t)(mulA<SM>(v, f.RMNl, f.RMNh) >> p.K);
        uint32_t q2 = (uint32_t)(mulA<SM>(v, f.RMXl, f.RMXh) >> p.K);
        return (int64_t)(((uint64_t)q1 * q2) >> (p.W + 1));
    }
    return (int64_t)(mulA<SM>(2 * v - f.mn, f.RMXl, f.RMXh) >> (p.K + 1));
}

template <bool SM>
__device__ __forceinline__ int64_t phi(const Pd &p, const Fc &f, int32_t u)
{
    if (u == 0) return (int64_t)1 << (p.W - 1);
    if (u > 0) return ((int64_t)1 << p.W) - phin<SM>(p, f, -u);
    return phin<SM>(p, f, u);
}

/* chord on the doubled position s2 */
template <bool SM>
__device__ __forceinline__ int64_t chv(const Pd &p, const Fc &f, int32_t s2)
{
    int32_t R2 = 2 * f.R, r2 = 2 * f.r, u = s2 > 0 ? -s2 : s2;
    if (u < -R2) return 0;
    if (u == -R2) return f.mn == 0 ? (int64_t)(f.HMX >> 1) : 0;
    if (u < -r2) {
        uint32_t q1 = (uint32_t)(mulA<SM>((uint32_t)(u + R2), f.RMNl, f.RMNh) >> (p.K + 1));
        return (int64_t)(((uint64_t)q1 * f.HMX) >> p.W);
    }
    return f.HMX;
}

/* weight of a voxel at relative position u0 = e0 - t to the bin [e0, e0 + DW) */
template <int KIND, bool SM>
__device__ __forceinline__ int64_t wgt(const Pd &p, const Fc &f, int32_t u0)
{
    int32_t u1 = u0 + p.DW32;
    if (KIND == CS_STRIP) return phi<SM>(p, f, u1) - phi<SM>(p, f, u0);
    if (KIND == CS_LINE) return chv<SM>(p, f, u0 + u1);
    if (KIND == CS_JOSEPH) {          /* hat of half-width mx at the bin centre, doubled offset */
        int32_t s2 = u0 + u1;
        uint32_t a = (uint32_t)(s2 < 0 ? -s2 : s2);
        return a < f.mx2 ? (int64_t)(mulA<false>(f.mx2 - a, f.RJl, f.RJh) >> (p.K + 1)) : 0;
    }
    return (u0 <= 0 && 0 < u1) ? ((int64_t)1 << p.W) : 0;
}

__device__ __forceinline__ int64_t fdiv(int64_t a, int64_t b) /* b > 0 */
{
    int64_t q = a / b;
    return (a % b < 0) ? q - 1 : q;
}

/* 0 if no voxel of rows [ra, rb] x cols [ca, cb] (clipped to the box) can have weight in a selected bin of angle a
 * (as mk_reach in src/scalar_inc) */
__device__ bool reach(const Pd &p, int a, int ra, int rb, int ca, int cb)
{
    ra = max(ra, p.br0); rb = min(rb, p.br1); ca = max(ca, p.bc0); cb = min(cb, p.bc1);
    if (rb < ra || cb < ca) return false;
    const int64_t *s = p.fr + (size_t)FSLOT * a;
    int64_t Cq = s[F_CQ], Sq = s[F_SQ], Rm = max(s[F_R], s[F_MX]), E0 = s[F_E0], tmin = 0, tmax = 0;
    for (int i = 0; i < 4; i++) {
        int64_t t = (int64_t)(2 * ((i & 1) ? cb : ca) - (p.n1 - 1)) * Cq + (int64_t)((p.n0 - 1) - 2 * ((i & 2) ? rb : ra)) * Sq;
        if (i == 0 || t < tmin) tmin = t;
        if (i == 0 || t > tmax) tmax = t;
    }
    return !(fdiv(tmax + Rm - E0, p.DW) + 1 < p.klo[a] || fdiv(tmin - Rm - E0, p.DW) - 1 > p.khi[a]);
}

#define FP 8     /* fwd: zero columns each side of every row of xm and xT */
/* xm = x with masked voxels zeroed, rows padded by FP zeros each side; xT[c * xs1 + FP + r] = xm[r * n1 + c] */
__global__ void prep_kernel(int n0, int n1, int xs0, int xs1, const int32_t *x, const uint8_t *mask, int32_t *xm, int32_t *xT,
                            int r0, int c0)   /* the 32 x 32 tiles start at (r0, c0): only the box is copied */
{
    __shared__ int32_t tile[32][33];
    int c = c0 + blockIdx.x * 32 + threadIdx.x, r;
    for (int j = threadIdx.y; j < 32; j += blockDim.y) {
        r = r0 + blockIdx.y * 32 + j;
        int32_t v = 0;
        if (r < n0 && c < n1) { size_t i = (size_t)r * n1 + c; v = mask[i] ? x[i] : 0; xm[(size_t)r * xs0 + FP + c] = v; }
        tile[j][threadIdx.x] = v;
    }
    __syncthreads();
    c = r0 + blockIdx.y * 32 + threadIdx.x;
    for (int j = threadIdx.y; j < 32; j += blockDim.y) {
        r = c0 + blockIdx.x * 32 + j;
        if (r < n1 && c < n0) xT[(size_t)r * xs1 + FP + c] = tile[threadIdx.x][j];
    }
}

/* y[a * ndet + k]: one thread per bin, blockIdx.y = angle. Lines of voxels (rows if |Cq| >= |Sq|, else
 * columns) are walked along c' with t = T0(l) + 2 A c' (A = |Cq| or |Sq|, c' mirrored if needed so the
 * coefficient is positive, A2 = 2 A). The first and last c' with lo <= t <= hi (lo = e0 - R, hi = e1 + R;
 * a superset of the non-zero weights) are stepped from line to line: T0 moves by a constant d,
 * |d| <= A2, so rel0 = t(c0) - lo and rel1 = hi - t(c1), both kept in [0, A2), need one add and one
 * compare each, in int32. One integer division per thread to start. Columns read the transposed x. */
template <int KIND, bool SM, bool I32>
__device__ __forceinline__ void fwd_body(const Pd &p, int a, int k, const int32_t *x, const int32_t *xT, int64_t *y)
{
    Fc f = getf<KIND>(p, a);
    int64_t e0 = f.E0 + (int64_t)k * p.DW, lo = e0 - f.R, hi = e0 + p.DW + f.R, sum = 0;
    typename Acc<I32>::T acc = 0;
    int cnt = 0;
    bool rows = llabs(f.Cq) >= llabs(f.Sq);
    int64_t A = rows ? llabs(f.Cq) : llabs(f.Sq), T0;
    int32_t A2 = (int32_t)(2 * A), d;
    int l0 = rows ? p.br0 : p.bc0, l1 = rows ? p.br1 : p.bc1, nc = rows ? p.n1 : p.n0;
    bool mir = rows ? (f.Cq < 0) : (f.Sq > 0);
    if (rows) { T0 = (int64_t)(p.n0 - 1) * f.Sq - (int64_t)(p.n1 - 1) * A; d = (int32_t)(-2 * f.Sq); }
    else      { T0 = -(int64_t)(p.n1 - 1) * f.Cq - (int64_t)(p.n0 - 1) * A; d = (int32_t)(2 * f.Cq); }
    T0 += (int64_t)l0 * d;   /* the first line of the box */
    int64_t c0 = -fdiv(T0 - lo, A2), c1 = fdiv(hi - T0, A2);
    int32_t rel0 = (int32_t)(T0 + A2 * c0 - lo), rel1 = (int32_t)(hi - (T0 + A2 * c1));
    /* u0 = e0 - t of the voxel at c0 is R - rel0 */
    for (int l = l0; l <= l1; l++) {
        int cl0 = (int)(c0 < 0 ? 0 : c0), cl1 = (int)(c1 > nc - 1 ? nc - 1 : c1);
        if (cl0 <= cl1) {
            int32_t u0 = f.R - rel0 - A2 * (int32_t)(cl0 - c0);
            const int32_t *xl = (rows ? x + (size_t)l * p.xs0 : xT + (size_t)l * p.xs1) + FP;
            for (int c = cl0; c <= cl1; c++, u0 -= A2) {
                int32_t xv = __ldg(xl + (mir ? nc - 1 - c : c));
                if (I32) acc += (typename Acc<I32>::T)(int32_t)wgt<KIND, SM>(p, f, u0) * (typename Acc<I32>::T)xv;
                else sum += (int64_t)(int32_t)wgt<KIND, SM>(p, f, u0) * (int64_t)xv;
            }
        }
        if (I32 && ++cnt == p.wint) { sum += acc; acc = 0; cnt = 0; }
        rel0 += d; rel1 -= d;
        if (rel0 < 0) { rel0 += A2; c0++; } else if (rel0 >= A2) { rel0 -= A2; c0--; }
        if (rel1 < 0) { rel1 += A2; c1--; } else if (rel1 >= A2) { rel1 -= A2; c1++; }
    }
    y[(size_t)a * p.ndet + k] = sum + acc;
}

/* STRIP, LINE, NEAREST forward with a constant number of voxels per line: the window is the nv lattice points
 * from the first t >= lo (voxels beyond hi have weight 0, x is zero padded, c0 clamped to [-nv, nc]);
 * only c0 is stepped. Needs nv <= FP, else fwd_body. */
template <int KIND, bool SM, bool I32>
__device__ __forceinline__ void fwd_win(const Pd &p, const Fc &f, int a, int k, int nv, const int32_t *x, const int32_t *xT, int64_t *y)
{
    int32_t Rw = KIND == CS_NEAREST ? 0 : f.R;
    int64_t e0 = f.E0 + (int64_t)k * p.DW, lo = e0 - Rw, sum = 0;
    typename Acc<I32>::T acc = 0;
    int cnt = 0;
    bool rows = llabs(f.Cq) >= llabs(f.Sq);
    int64_t A = rows ? llabs(f.Cq) : llabs(f.Sq), T0;
    int32_t A2 = (int32_t)(2 * A), d;
    int l0 = rows ? p.br0 : p.bc0, l1 = rows ? p.br1 : p.bc1, nc = rows ? p.n1 : p.n0, xs = rows ? p.xs0 : p.xs1;
    bool mir = rows ? (f.Cq < 0) : (f.Sq > 0);
    if (rows) { T0 = (int64_t)(p.n0 - 1) * f.Sq - (int64_t)(p.n1 - 1) * A; d = (int32_t)(-2 * f.Sq); }
    else      { T0 = -(int64_t)(p.n1 - 1) * f.Cq - (int64_t)(p.n0 - 1) * A; d = (int32_t)(2 * f.Cq); }
    T0 += (int64_t)l0 * d;   /* the first line of the box */
    int64_t c0l = -fdiv(T0 - lo, A2);
    int32_t rel0 = (int32_t)(T0 + A2 * c0l - lo);
    const int32_t *xl = (rows ? x : xT) + FP + (mir ? nc - 1 : 0) + (size_t)l0 * xs;
    int sg = mir ? -1 : 1;
    int64_t cu = c0l;
    for (int l = l0; l <= l1; l++, xl += xs) {
        int cs = cu < -nv ? -nv : (cu > nc ? nc : (int)cu);
        int32_t u0 = Rw - rel0;
        for (int j = 0; j < nv; j++, u0 -= A2)
            if (I32) acc += (typename Acc<I32>::T)(int32_t)wgt<KIND, SM>(p, f, u0) * (typename Acc<I32>::T)__ldg(xl + sg * (cs + j));
            else sum += (int64_t)(int32_t)wgt<KIND, SM>(p, f, u0) * (int64_t)__ldg(xl + sg * (cs + j));
        if (I32 && ++cnt == p.wint) { sum += acc; acc = 0; cnt = 0; }
        rel0 += d;
        if (rel0 < 0) { rel0 += A2; cu++; } else if (rel0 >= A2) { rel0 -= A2; cu--; }
    }
    y[(size_t)a * p.ndet + k] = sum + acc;
}

/* JOSEPH forward. The hat half-width mx = 2 max(|Cq|, |Sq|) is the voxel step A2 along a line, so a bin
 * centre has exactly two voxels (c, c + 1) of a line in its hat, c = floor(V / 2 A2), V = u2 of voxel 0,
 * V -> V - 2 A2 per voxel and V += -2 d per line. With rem = V - 2 A2 c in [0, 2 A2) the doubled offsets
 * are rem and rem - 2 A2: weights (2 A2 - rem) RJ >> (K+1) and rem RJ >> (K+1), exactly the oracle's
 * hat. rem is stepped from line to line (|step| <= 2 A2). x is zero padded, c clamped to [-2, nc]. */
template <bool SM, bool I32, bool MIR>
__device__ __forceinline__ void fwd_joseph(const Pd &p, int a, int k, const int32_t *x, const int32_t *xT, int64_t *y)
{
    Fc f = getf<CS_JOSEPH>(p, a);
    int64_t e0 = f.E0 + (int64_t)k * p.DW, sum = 0, T0, V0;
    typename Acc<I32>::T acc = 0;
    int cnt = 0;
    bool rows = llabs(f.Cq) >= llabs(f.Sq);
    int64_t A = rows ? llabs(f.Cq) : llabs(f.Sq);
    int32_t A2 = (int32_t)(2 * A), d, S2 = 2 * A2;
    int l0 = rows ? p.br0 : p.bc0, l1 = rows ? p.br1 : p.bc1, nc = rows ? p.n1 : p.n0, xs = rows ? p.xs0 : p.xs1;
    if (rows) { T0 = (int64_t)(p.n0 - 1) * f.Sq - (int64_t)(p.n1 - 1) * A; d = (int32_t)(-2 * f.Sq); }
    else      { T0 = -(int64_t)(p.n1 - 1) * f.Cq - (int64_t)(p.n0 - 1) * A; d = (int32_t)(2 * f.Cq); }
    T0 += (int64_t)l0 * d;   /* the first line of the box */
    V0 = 2 * e0 + p.DW - 2 * T0;
    int64_t cq = fdiv(V0, S2);
    int32_t rem = (int32_t)(V0 - S2 * cq), c = (int32_t)cq, step = -2 * d;
    /* the pair (c, c + 1) sits at x[idx(c)], x[idx(c + 1)], idx(c) = nc - 1 - c if MIR: adjacent, lower index nc - 2 - c, weights swapped */
    const int32_t *xl = (rows ? x : xT) + FP + (MIR ? nc - 2 : 0) + (size_t)l0 * xs;
    for (int l = l0; l <= l1; l++, xl += xs) {
        int cc = c < -2 ? -2 : (c > nc ? nc : c);
        const int32_t *xp = xl + (MIR ? -cc : cc);
        uint32_t w0, w1;
        if (SM) { w0 = __umulhi((uint32_t)(S2 - rem), f.RJs); w1 = __umulhi((uint32_t)rem, f.RJs); }   /* p.jsm */
        else { w0 = mulA<false>((uint32_t)(S2 - rem), f.RJl, f.RJh) >> (p.K + 1); w1 = mulA<false>((uint32_t)rem, f.RJl, f.RJh) >> (p.K + 1); }
        int32_t xa = __ldg(xp), xb = __ldg(xp + 1);
        if (MIR) { int32_t t = xa; xa = xb; xb = t; }
        if (I32) acc += (int32_t)w0 * xa + (int32_t)w1 * xb;
        else sum += (int64_t)(int32_t)w0 * (int64_t)xa + (int64_t)(int32_t)w1 * (int64_t)xb;
        if (I32 && ++cnt == p.wint) { sum += acc; acc = 0; cnt = 0; }
        rem += step;
        if (rem < 0) { rem += S2; c--; } else if (rem >= S2) { rem -= S2; c++; }
    }
    y[(size_t)a * p.ndet + k] = sum + acc;
}

/* ndet >= 32: block = FBS bins of one angle (blockIdx.x = angle, blockIdx.y = bin block);
 * else (frames, ndet = 1): thread = one matrix row i = a * ndet + k */
template <int KIND>
__global__ void fwd_kernel(Pd p, const int32_t *x, const int32_t *xT, int64_t *y)
{
    int a, k;
    if (p.ndet >= 32) { a = blockIdx.x; k = blockIdx.y * blockDim.x + threadIdx.x; }
    else {
        int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= (int64_t)p.nangle * p.ndet) return;
        a = (int)(i / p.ndet); k = (int)(i - (int64_t)a * p.ndet);
    }
    if (k >= p.ndet) return;
    if (p.dm && !p.dm[(size_t)a * p.ndet + k]) return;   /* y is zero (host) */
    const int64_t *s = p.fr + (size_t)FSLOT * a;
    if (KIND == CS_JOSEPH) {
        bool rows = llabs(s[F_CQ]) >= llabs(s[F_SQ]), mir = rows ? s[F_CQ] < 0 : s[F_SQ] > 0;
#define FJ(S_, I_) if (mir) fwd_joseph<S_, I_, true>(p, a, k, x, xT, y); else fwd_joseph<S_, I_, false>(p, a, k, x, xT, y);
        if (p.wint) { if (p.jsm) { FJ(true, true) } else { FJ(false, true) } }
        else if (p.jsm) { FJ(true, false) } else { FJ(false, false) }
    } else {
        Fc f = getf<KIND>(p, a);
        int64_t Rw = KIND == CS_NEAREST ? 0 : f.R, A = llabs(f.Cq) >= llabs(f.Sq) ? llabs(f.Cq) : llabs(f.Sq);
        int nv = (int)((2 * Rw + p.DW) / (2 * A)) + 1;
        bool sm = ((s[F_RMN] | s[F_RMX]) >> 32) == 0;
        if (p.wint) {
            if (KIND != CS_STRIP && nv <= FP) { if (sm) fwd_win<KIND, true, true>(p, f, a, k, nv, x, xT, y); else fwd_win<KIND, false, true>(p, f, a, k, nv, x, xT, y); }
            else if (sm) fwd_body<KIND, true, true>(p, a, k, x, xT, y);
            else fwd_body<KIND, false, true>(p, a, k, x, xT, y);
        } else {
            if (KIND != CS_STRIP && nv <= FP) { if (sm) fwd_win<KIND, true, false>(p, f, a, k, nv, x, xT, y); else fwd_win<KIND, false, false>(p, f, a, k, nv, x, xT, y); }
            else if (sm) fwd_body<KIND, true, false>(p, a, k, x, xT, y);
            else fwd_body<KIND, false, false>(p, a, k, x, xT, y);
        }
    }
}

#ifndef FBS
#define FBS 128
#endif
/* STRIP forward, G consecutive bins per thread (bins k .. k + G - 1): one line walk over the union window of the G
 * bins. Per voxel the G + 1 edge values phi(u0 + e DW) are computed once; bin j takes phi(edge j + 1) - phi(edge j),
 * the same integer as fwd_body. Needs (G + 1) DW + 64 Rmax < 2^31 (host). */
template <int G, bool SM, bool I32>
__device__ __forceinline__ void fwd_strip_grp(const Pd &p, int a, int k, const int32_t *x, const int32_t *xT, int64_t *y)
{
    Fc f = getf<CS_STRIP>(p, a);
    int64_t e0 = f.E0 + (int64_t)k * p.DW, lo = e0 - f.R, hi = e0 + (int64_t)G * p.DW + f.R;
    int64_t sum[G];
    typename Acc<I32>::T acc[G];
    int cnt = 0;
    #pragma unroll
    for (int j = 0; j < G; j++) { sum[j] = 0; acc[j] = 0; }
    bool rows = llabs(f.Cq) >= llabs(f.Sq);
    int64_t A = rows ? llabs(f.Cq) : llabs(f.Sq), T0;
    int32_t A2 = (int32_t)(2 * A), d;
    int l0 = rows ? p.br0 : p.bc0, l1 = rows ? p.br1 : p.bc1, nc = rows ? p.n1 : p.n0;
    bool mir = rows ? (f.Cq < 0) : (f.Sq > 0);
    if (rows) { T0 = (int64_t)(p.n0 - 1) * f.Sq - (int64_t)(p.n1 - 1) * A; d = (int32_t)(-2 * f.Sq); }
    else      { T0 = -(int64_t)(p.n1 - 1) * f.Cq - (int64_t)(p.n0 - 1) * A; d = (int32_t)(2 * f.Cq); }
    T0 += (int64_t)l0 * d;   /* the first line of the box */
    int64_t c0 = -fdiv(T0 - lo, A2), c1 = fdiv(hi - T0, A2);
    int32_t rel0 = (int32_t)(T0 + A2 * c0 - lo), rel1 = (int32_t)(hi - (T0 + A2 * c1));
    for (int l = l0; l <= l1; l++) {
        int cl0 = (int)(c0 < 0 ? 0 : c0), cl1 = (int)(c1 > nc - 1 ? nc - 1 : c1);
        if (cl0 <= cl1) {
            int32_t u0 = f.R - rel0 - A2 * (int32_t)(cl0 - c0);
            const int32_t *xl = (rows ? x + (size_t)l * p.xs0 : xT + (size_t)l * p.xs1) + FP;
            for (int c = cl0; c <= cl1; c++, u0 -= A2) {
                int32_t xv = __ldg(xl + (mir ? nc - 1 - c : c));
                int32_t ph[G + 1];
                #pragma unroll
                for (int e = 0; e <= G; e++) ph[e] = (int32_t)phi<SM>(p, f, u0 + e * p.DW32);
                #pragma unroll
                for (int j = 0; j < G; j++) {
                    int32_t w = ph[j + 1] - ph[j];
                    if (I32) acc[j] += (typename Acc<I32>::T)w * (typename Acc<I32>::T)xv;
                    else sum[j] += (int64_t)w * (int64_t)xv;
                }
            }
        }
        if (I32 && ++cnt == p.wint) {
            #pragma unroll
            for (int j = 0; j < G; j++) { sum[j] += acc[j]; acc[j] = 0; }
            cnt = 0;
        }
        rel0 += d; rel1 -= d;
        if (rel0 < 0) { rel0 += A2; c0++; } else if (rel0 >= A2) { rel0 -= A2; c0--; }
        if (rel1 < 0) { rel1 += A2; c1--; } else if (rel1 >= A2) { rel1 -= A2; c1++; }
    }
    for (int j = 0; j < G; j++)
        if (k + j < p.ndet) y[(size_t)a * p.ndet + k + j] = sum[j] + acc[j];
}

template <int G>
__global__ void fwd_strip_grp_kernel(Pd p, const int32_t *x, const int32_t *xT, int64_t *y)
{
    const int a = blockIdx.x, k = (blockIdx.y * FBS + threadIdx.x) * G;
    if (k >= p.ndet) return;
    if (p.dm) {
        bool any = false;
        for (int j = 0; j < G && k + j < p.ndet; j++) any |= p.dm[(size_t)a * p.ndet + k + j] != 0;
        if (!any) return;
    }
    const int64_t *s = p.fr + (size_t)FSLOT * a;
    bool sm = ((s[F_RMN] | s[F_RMX]) >> 32) == 0;
    if (p.wint) { if (sm) fwd_strip_grp<G, true, true>(p, a, k, x, xT, y); else fwd_strip_grp<G, false, true>(p, a, k, x, xT, y); }
    else { if (sm) fwd_strip_grp<G, true, false>(p, a, k, x, xT, y); else fwd_strip_grp<G, false, false>(p, a, k, x, xT, y); }
}

/* one voxel, one angle. t = Tb + trel, Tb (tile origin) is per angle and block, trel is int32.
 * XA = Tb - R - E0 (int64), E0T = (int32)(E0 - Tb): positions relative to the voxel are small, so
 * the int32 wrap-around arithmetic is exact. */
template <int KIND, bool SM>
__device__ __forceinline__ int64_t back_ang_gen(const Pd &p, const Fc &f, int64_t XA, int32_t E0T, int32_t trel,
                                            const int32_t *ya)
{
    int64_t sum = 0, xa = XA + trel, xb = xa + 2 * (int64_t)f.R;
    /* k0 <= floor(xa / DW) and k1 >= floor(xb / DW) (shift if DW = 2^s, else reciprocal below / above): a superset */
    int k0 = 0, k1 = -1;
    if (xa > 0) {
        uint64_t q = p.dws >= 0 ? (uint64_t)xa >> p.dws : __umul64hi((uint64_t)xa, p.recip);
        k0 = q > (uint64_t)p.ndet ? p.ndet : (int)q;
    }
    if (xb >= 0) {
        uint64_t q = p.dws >= 0 ? (uint64_t)xb >> p.dws : __umul64hi((uint64_t)xb, p.recip + 1);
        k1 = q > (uint64_t)(p.ndet - 1) ? p.ndet - 1 : (int)q;
    }
    if (KIND == CS_STRIP) {
        if (k0 > k1) return 0;
        int32_t u = E0T + k0 * p.DW32 - trel;
        int64_t prev = phi<SM>(p, f, u);
        for (int k = k0; k <= k1; k++) {
            u += p.DW32;
            int64_t cur = phi<SM>(p, f, u);
            sum += (int64_t)(int32_t)(cur - prev) * (int64_t)__ldg(ya + k);
            prev = cur;
        }
    } else {
        int32_t u = E0T + k0 * p.DW32 - trel;
        for (int k = k0; k <= k1; k++, u += p.DW32)
            sum += (int64_t)(int32_t)wgt<KIND, SM>(p, f, u) * (int64_t)__ldg(ya + k);
    }
    return sum;
}

#ifndef BX
#define BX 16     /* back: BX x BY voxel tile */
#define BY 16
#endif
#define AC 32     /* back: angles per shared chunk */

/* x[v] = sum over angles and bins of w * y. 16 x 16 voxel tile per block, threadIdx.x along a row;
 * angle constants and the tile-origin positions staged in shared memory AC at a time. */
template <int KIND>
__global__ void back_kernel_gen(Pd p, const int32_t *y, int64_t *x)
{
    __shared__ Fc fs[AC];
    __shared__ int64_t xas[AC];
    __shared__ int32_t e0t[AC];
    __shared__ int ai[AC];
    __shared__ bool use[AC];
    int c = p.bc0 + blockIdx.x * BX + threadIdx.x, r = p.br0 + blockIdx.y * BY + threadIdx.y;
    int tid = threadIdx.y * BX + threadIdx.x;
    bool act = (r < p.n0 && c < p.n1);
    size_t v = (size_t)r * p.n1 + c;
    if (act && !p.mask[v]) act = false;
    int64_t X2b = 2 * (p.bc0 + (int)(blockIdx.x * BX)) - (p.n1 - 1), Y2b = (p.n0 - 1) - 2 * (p.br0 + (int)(blockIdx.y * BY)), sum = 0;
    int dx = threadIdx.x, dy = threadIdx.y;
    for (int a0 = 0; a0 < p.nact; a0 += AC) {
        int na = p.nact - a0 < AC ? p.nact - a0 : AC;
        __syncthreads();
        if (tid < na) {
            int a = p.alist ? p.alist[a0 + tid] : a0 + tid;
            Fc g = getf<KIND>(p, a);
            int64_t Tb = X2b * g.Cq + Y2b * g.Sq;
            ai[tid] = a;
            fs[tid] = g; xas[tid] = Tb - g.R - g.E0; e0t[tid] = (int32_t)(g.E0 - Tb);
            use[tid] = p.klo == NULL || reach(p, a, p.br0 + (int)(blockIdx.y * BY), p.br0 + (int)(blockIdx.y * BY) + BY - 1,
                                              p.bc0 + (int)(blockIdx.x * BX), p.bc0 + (int)(blockIdx.x * BX) + BX - 1);
        }
        __syncthreads();
        if (!act) continue;
        for (int j = 0; j < na; j++) {
            if (!use[j]) continue;
            const Fc f = fs[j];
            const int32_t *ya = y + (size_t)ai[j] * p.ndet;
            int32_t trel = 2 * (dx * (int32_t)f.Cq - dy * (int32_t)f.Sq);
            if ((f.RMNh | f.RMXh) == 0) sum += back_ang_gen<KIND, true>(p, f, xas[j], e0t[j], trel, ya);
            else sum += back_ang_gen<KIND, false>(p, f, xas[j], e0t[j], trel, ya);
        }
    }
    if (r < p.n0 && c < p.n1) x[v] = sum;
}

/* ---- fast back: 4 voxels (quadrants) per thread, constant number of bins per voxel-angle ----
 * Voxel position t = Tb + trel (block origin per quadrant, Tb int64, in the staging step; trel int32).
 * P = al t - be (al = 1, be = E0 + R: first bin overlapping the voxel; JOSEPH al = 2, be = 2 E0 + DW + 2 mx, in
 * units of U = 2 DW) is split once per block and angle as P = U kb + fb, 0 <= fb < U; per voxel only the
 * int32 fb + al trel + bias is split by a shift or a reciprocal with one exact correction.
 * y is padded by BP zero bins each side, the first bin is clamped to [-BP, ndet], so no bounds tests. */
#define BP 8
#ifndef BQ
#define BQ 16
#define BR 16
#endif
#define BC 128    /* angles per shared chunk */

template <bool P2>   /* P2: U is a power of two */
__device__ __forceinline__ void split(const Pd &p, uint32_t fr, int &q, uint32_t &rem)
{
    if (P2) { q = (int)(fr >> p.us); rem = fr & p.mask32; return; }
    uint32_t qq = __umulhi(fr, p.recip32);
    uint32_t rr = fr - qq * p.U32;
    if (rr >= p.U32) { rr -= p.U32; qq++; }
    q = (int)qq; rem = rr;
}

/* contribution of one voxel at first-bin index kb + q, remainder rem, NB consecutive bins */
template <int KIND, int NB, bool SM, bool I32, bool P2>
__device__ __forceinline__ typename Acc<I32>::T back_vox(const Pd &p, const Fc &f, uint32_t fr, int kb, const int32_t *yp, int roff)
{
    int q; uint32_t rem;
    split<P2>(p, fr, q, rem);
    int k = max(min(kb + q, p.ndet), -BP);
    const int32_t *ya = yp + (roff + k);
    typedef typename Acc<I32>::T T;
    T sum = 0;
    if (KIND == CS_NEAREST) {
        sum = (T)__ldg(ya) << p.W;
    } else if (KIND == CS_JOSEPH) {
        int32_t d0 = (int32_t)(p.U32 - f.mx2) - (int32_t)rem, d1 = d0 + (int32_t)p.U32;   /* doubled offsets */
        int64_t w0, w1;
        if (SM) {   /* (mx2 - a) RJ >> (K + 1) = umulhi(mx2 - a, RJ << (31 - K)); d1 >= 0 */
            w0 = (int64_t)__umulhi((uint32_t)max((int32_t)f.mx2 - abs(d0), 0), f.RJs);
            w1 = (int64_t)__umulhi((uint32_t)max((int32_t)f.mx2 - d1, 0), f.RJs);
        } else {
            uint32_t a0 = (uint32_t)(d0 < 0 ? -d0 : d0), a1 = (uint32_t)d1;
            w0 = a0 < f.mx2 ? (int64_t)(mulA<false>(f.mx2 - a0, f.RJl, f.RJh) >> (p.K + 1)) : 0;
            w1 = a1 < f.mx2 ? (int64_t)(mulA<false>(f.mx2 - a1, f.RJl, f.RJh) >> (p.K + 1)) : 0;
        }
        sum = (T)(int32_t)w0 * (T)__ldg(ya) + (T)(int32_t)w1 * (T)__ldg(ya + 1);
    } else if (KIND == CS_STRIP) {
        int32_t u = -f.R - (int32_t)rem;
        int64_t prev = phi<SM>(p, f, u);
        #pragma unroll
        for (int j = 0; j < NB; j++) {
            u += p.DW32;
            int64_t cur = phi<SM>(p, f, u);
            sum += (T)(int32_t)(cur - prev) * (T)__ldg(ya + j);
            prev = cur;
        }
    } else {
        int32_t u = -f.R - (int32_t)rem;
        #pragma unroll
        for (int j = 0; j < NB; j++, u += p.DW32)
            sum += (T)(int32_t)wgt<KIND, SM>(p, f, u) * (T)__ldg(ya + j);
    }
    return sum;
}

__global__ void pad_kernel(const int32_t *y, int32_t *yp, int ndet, int ystride, int64_t n, const uint8_t *dm)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t a = i / ndet, k = i - a * ndet;
    yp[a * ystride + BP + k] = !dm || dm[i] ? y[i] : 0;
}

/* data mask: y = 0 on the unselected rows (y: forward output or back input) */
template <typename T>
__global__ void dmzero_kernel(T *y, const uint8_t *dm, int64_t n)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && !dm[i]) y[i] = 0;
}

template <int KIND, int NB, bool I32, bool P2>
__global__ void __launch_bounds__(BQ * BR) back_kernel(Pd p, const int32_t *yp, int64_t *x)
{
    __shared__ Fc fs[BC];
    __shared__ uint32_t fbs[BC][4];
    __shared__ int32_t kbs[BC][4];
    const int al = KIND == CS_JOSEPH ? 2 : 1;
    __shared__ int ai[BC];
    __shared__ bool use[BC];
    int Gx = BQ * gridDim.x, Gy = BR * gridDim.y;
    int cb = p.bc0 + blockIdx.x * BQ, rb = p.br0 + blockIdx.y * BR;
    int dx = threadIdx.x, dy = threadIdx.y, tid = dy * BQ + dx;
    int64_t sum[4] = {0, 0, 0, 0};
    typename Acc<I32>::T acc[4] = {0, 0, 0, 0};
    int cnt = 0;
    for (int a0 = 0; a0 < p.nact; a0 += BC) {
        int na = p.nact - a0 < BC ? p.nact - a0 : BC;
        __syncthreads();
        if (tid < na) {
            int a = p.alist ? p.alist[a0 + tid] : a0 + tid;
            Fc g = getf<KIND>(p, a);
            bool u = p.klo == NULL;
            ai[tid] = a;
            fs[tid] = g;
            int64_t be = KIND == CS_JOSEPH ? 2 * g.E0 + p.DW + 2 * (int64_t)g.R : (KIND == CS_NEAREST ? g.E0 : g.E0 + g.R);
            for (int qd = 0; qd < 4; qd++) {
                int c = cb + (qd & 1) * Gx, r = rb + (qd >> 1) * Gy;
                int64_t Tb = (int64_t)(2 * c - (p.n1 - 1)) * g.Cq + (int64_t)((p.n0 - 1) - 2 * r) * g.Sq;
                int64_t P = al * Tb - be, kq = fdiv(P, p.U);
                fbs[tid][qd] = (uint32_t)(P - kq * p.U + p.bias);
                kbs[tid][qd] = (int)kq - p.nb + (KIND == CS_JOSEPH ? 1 : 0);
                if (!u) u = reach(p, a, r, r + BR - 1, c, c + BQ - 1);
            }
            use[tid] = u;
        }
        __syncthreads();
        for (int j = 0; j < na; j++) {
            if (!use[j]) continue;
            const Fc &f = fs[j];
            const int roff = ai[j] * p.ystride + BP;
            int32_t pt = (int32_t)(2 * al) * (dx * (int32_t)f.Cq - dy * (int32_t)f.Sq);
            if (KIND == CS_JOSEPH ? p.jsm : (f.RMNh | f.RMXh) == 0) {
                #pragma unroll
                for (int qd = 0; qd < 4; qd++)
                    acc[qd] += back_vox<KIND, NB, true, I32, P2>(p, f, fbs[j][qd] + pt, kbs[j][qd], yp, roff);
            } else {
                #pragma unroll
                for (int qd = 0; qd < 4; qd++)
                    acc[qd] += back_vox<KIND, NB, false, I32, P2>(p, f, fbs[j][qd] + pt, kbs[j][qd], yp, roff);
            }
            if (I32 && ++cnt == p.wint) {
                #pragma unroll
                for (int qd = 0; qd < 4; qd++) { sum[qd] += acc[qd]; acc[qd] = 0; }
                cnt = 0;
            }
        }
    }
    #pragma unroll
    for (int qd = 0; qd < 4; qd++) {
        int c = cb + dx + (qd & 1) * Gx, r = rb + dy + (qd >> 1) * Gy;
        if (r < p.n0 && c < p.n1) { size_t v = (size_t)r * p.n1 + c; x[v] = p.mask[v] ? sum[qd] + acc[qd] : 0; }
    }
}

/* ---- CS_STRIP_FAST (oracle/fast_tomo2d.py v2): per-angle int32 tables tb (cs_cuda_fast_tables), NB edges ---- */
/* F = floor(rem 2^16 / DW), exact: reciprocal below the quotient by at most 1, one correction */
__device__ __forceinline__ int32_t ffrac(const Pd &p, uint32_t rem)
{
    if (p.dws >= 0) return (int32_t)(p.dws >= 16 ? rem >> (p.dws - 16) : rem << (16 - p.dws));
    uint64_t xx = (uint64_t)rem << 16, q = __umul64hi(xx, p.recip);
    if (xx - q * (uint64_t)p.DW >= (uint64_t)p.DW) q++;
    return (int32_t)q;
}
__device__ __forceinline__ void fpiece(const int32_t *tb, int32_t F, int &pv, int32_t &xn)
{
    pv = (F >= tb[0]) + (F >= tb[1]) + (F >= tb[2]);
    xn = (int32_t)(((uint32_t)(F - tb[4 + pv]) * (uint32_t)tb[8 + pv]) >> 16);
}
__device__ __forceinline__ int32_t fedge(const int32_t *tc, int pv, int32_t xn)   /* tc = tb + 12 e */
{
    int32_t m = (xn * tc[8 + pv]) >> 15;
    return tc[pv] + ((xn * (tc[4 + pv] + m)) >> 15);
}

/* weight to bin j (0 <= j < NB) of a voxel with offset rem in its first bin: Phi_{j+1} - Phi_j, Phi the clamped running max */
template <int NB>
__device__ __forceinline__ int32_t fweight(const Pd &p, const int32_t *tb, uint32_t rem, int j)
{
    int pv; int32_t xn, prev = 0, cur = 0, one = (int32_t)((int64_t)1 << p.W);
    fpiece(tb, ffrac(p, rem), pv, xn);
    #pragma unroll
    for (int e = 1; e <= NB; e++) {
        if (e <= j + 1) { prev = cur; cur = e == NB ? one : min(max(fedge(tb + 12 * e, pv, xn), prev), one); }
    }
    return cur - prev;
}

/* forward: as fwd_body, the weight of the voxel at u0 = e0 - t to the bin [e0, e0 + DW): m = u0 + R = j DW - rem,
 * so (NB DW - m) = (NB - j) DW + rem, split by DW; weight 0 unless 0 <= j < NB */
template <int NB, bool I32>
__device__ __forceinline__ void fwd_fast(const Pd &p, const int32_t *tb, int a, int k, const int32_t *x, const int32_t *xT, int64_t *y)
{
    Fc f = getf<CS_STRIP_FAST>(p, a);
    int64_t e0 = f.E0 + (int64_t)k * p.DW, lo = e0 + f.R - (int64_t)(NB - 1) * p.DW, hi = e0 + f.R + p.DW, sum = 0;
    typename Acc<I32>::T acc = 0;
    int cnt = 0;
    bool rows = llabs(f.Cq) >= llabs(f.Sq);
    int64_t A = rows ? llabs(f.Cq) : llabs(f.Sq), T0;
    int32_t elo = (int32_t)(e0 - lo), A2 = (int32_t)(2 * A), d;
    int l0 = rows ? p.br0 : p.bc0, l1 = rows ? p.br1 : p.bc1, nc = rows ? p.n1 : p.n0;
    bool mir = rows ? (f.Cq < 0) : (f.Sq > 0);
    if (rows) { T0 = (int64_t)(p.n0 - 1) * f.Sq - (int64_t)(p.n1 - 1) * A; d = (int32_t)(-2 * f.Sq); }
    else      { T0 = -(int64_t)(p.n1 - 1) * f.Cq - (int64_t)(p.n0 - 1) * A; d = (int32_t)(2 * f.Cq); }
    T0 += (int64_t)l0 * d;   /* the first line of the box */
    int64_t c0 = -fdiv(T0 - lo, A2), c1 = fdiv(hi - T0, A2);
    int32_t rel0 = (int32_t)(T0 + A2 * c0 - lo), rel1 = (int32_t)(hi - (T0 + A2 * c1));
    for (int l = l0; l <= l1; l++) {
        int cl0 = (int)(c0 < 0 ? 0 : c0), cl1 = (int)(c1 > nc - 1 ? nc - 1 : c1);
        if (cl0 <= cl1) {
            int32_t u0 = elo - rel0 - A2 * (int32_t)(cl0 - c0);
            const int32_t *xl = (rows ? x + (size_t)l * p.xs0 : xT + (size_t)l * p.xs1) + FP;
            for (int c = cl0; c <= cl1; c++, u0 -= A2) {
                int32_t m = u0 + f.R;
                if (m <= -p.DW32 || m > (NB - 1) * p.DW32) continue;
                int q; uint32_t rem;
                if (p.us >= 0) split<true>(p, (uint32_t)(NB * p.DW32 - m), q, rem); else split<false>(p, (uint32_t)(NB * p.DW32 - m), q, rem);
                if (I32) acc += fweight<NB>(p, tb, rem, NB - q) * __ldg(xl + (mir ? nc - 1 - c : c));
                else sum += (int64_t)fweight<NB>(p, tb, rem, NB - q) * (int64_t)__ldg(xl + (mir ? nc - 1 - c : c));
            }
        }
        if (I32 && ++cnt == p.wint) { sum += acc; acc = 0; cnt = 0; }
        rel0 += d; rel1 -= d;
        if (rel0 < 0) { rel0 += A2; c0++; } else if (rel0 >= A2) { rel0 -= A2; c0--; }
        if (rel1 < 0) { rel1 += A2; c1--; } else if (rel1 >= A2) { rel1 -= A2; c1++; }
    }
    y[(size_t)a * p.ndet + k] = sum + acc;
}

template <int NB>
__global__ void fwd_fast_kernel(Pd p, const int32_t *x, const int32_t *xT, int64_t *y)
{
    __shared__ int32_t ts[12 * NB];
    int a, k;
    const int32_t *tb;
    if (p.ndet >= 32) {
        a = blockIdx.x; k = blockIdx.y * blockDim.x + threadIdx.x;
        for (int i = threadIdx.x; i < 12 * NB; i += blockDim.x) ts[i] = p.tab[(size_t)12 * NB * a + i];
        __syncthreads();
        tb = ts;
    } else {
        int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= (int64_t)p.nangle * p.ndet) return;
        a = (int)(i / p.ndet); k = (int)(i - (int64_t)a * p.ndet);
        tb = p.tab + (size_t)12 * NB * a;
    }
    if (k >= p.ndet) return;
    if (p.dm && !p.dm[(size_t)a * p.ndet + k]) return;
    if (p.wint) fwd_fast<NB, true>(p, tb, a, k, x, xT, y); else fwd_fast<NB, false>(p, tb, a, k, x, xT, y);
}

/* Voxel-major forward (wint > 0, ndet >= 32). One block = one angle and FBS consecutive bins (one per thread).
 * Per line the voxels in the tile window are taken FBS at a time (consecutive along the line). Phase 1: thread j
 * evaluates the NB weights of voxel j once (as the back kernel does) and stores w x and its first bin k0 in shared
 * memory (k0 is monotone in j). Phase 2: thread k finds, by binary search, the voxels with k0 in [k - NB + 1, k]
 * and sums them in a fixed order into an int32 register; one writer per bin, no atomics. The int32 sums are widened
 * into the int64 register every wint lines. Needs (FBS + NB + 2) DW < 2^32: positions in the tile window are uint32. */
#ifndef VC
#define VC 256
#endif
template <int NB, bool P2>
__global__ void __launch_bounds__(FBS) fwd_fast_v_kernel(Pd p, const int32_t *x, const int32_t *xT, int64_t *y)
{
    __shared__ int32_t ts[12 * NB];
    __shared__ int32_t pw0[2][NB][VC];
    __shared__ int32_t kk0[2][VC];
    __shared__ int32_t st[2][FBS];   /* st[b][k]: first voxel j of chunk b with kk[j] >= k - NB + 1 (VC if none) */
    int buf = 0;
    const int a = blockIdx.x, kt = blockIdx.y * FBS, tid = threadIdx.x;
    if (p.dm) {   /* no selected bin in this block: y is zero, nothing to do (warp votes, no atomics) */
        __shared__ int wf[FBS / 32];
        wf[tid >> 5] = __any_sync(0xffffffffu, kt + tid < p.ndet && p.dm[(size_t)a * p.ndet + kt + tid]);
        __syncthreads();
        int any = 0;
        for (int w = 0; w < FBS / 32; w++) any |= wf[w];
        if (!any) return;
    }
    for (int i = tid; i < 12 * NB; i += FBS) ts[i] = p.tab[(size_t)12 * NB * a + i];
    st[0][tid] = VC; st[1][tid] = VC;
    __syncthreads();
    const int32_t *tb = ts;
    const int32_t one = (int32_t)((int64_t)1 << p.W);
    Fc f = getf<CS_STRIP_FAST>(p, a);
    int64_t lo = f.E0 + f.R + (int64_t)(kt - (NB - 1)) * p.DW, hi = f.E0 + f.R + (int64_t)(kt + FBS) * p.DW, sum = 0;
    bool rows = llabs(f.Cq) >= llabs(f.Sq);
    int64_t A = rows ? llabs(f.Cq) : llabs(f.Sq), T0;
    int32_t A2 = (int32_t)(2 * A), d;
    int l0 = rows ? p.br0 : p.bc0, l1 = rows ? p.br1 : p.bc1, nc = rows ? p.n1 : p.n0;
    bool mir = rows ? (f.Cq < 0) : (f.Sq > 0);
    if (rows) { T0 = (int64_t)(p.n0 - 1) * f.Sq - (int64_t)(p.n1 - 1) * A; d = (int32_t)(-2 * f.Sq); }
    else      { T0 = -(int64_t)(p.n1 - 1) * f.Cq - (int64_t)(p.n0 - 1) * A; d = (int32_t)(2 * f.Cq); }
    T0 += (int64_t)l0 * d;   /* the first line of the box */
    int64_t c0 = -fdiv(T0 - lo, A2), c1 = fdiv(hi - T0, A2);
    int32_t rel0 = (int32_t)(T0 + A2 * c0 - lo), rel1 = (int32_t)(hi - (T0 + A2 * c1));
    int cnt = 0;
    int32_t acc = 0;
    const int k = tid;
    for (int l = l0; l <= l1; l++) {
        int cl0 = (int)(c0 < 0 ? 0 : c0), cl1 = (int)(c1 > nc - 1 ? nc - 1 : c1);
        if (cl0 <= cl1) {
            const int32_t *xl = (rows ? x + (size_t)l * p.xs0 : xT + (size_t)l * p.xs1) + FP;
            uint32_t zs = (uint32_t)rel0 + (uint32_t)(cl0 - (int)c0) * (uint32_t)A2 + (uint32_t)p.DW;   /* t - lo + DW of voxel cl0, mod 2^32 */
            for (int cb = cl0; cb <= cl1; cb += VC) {
                int32_t (*pw)[VC] = pw0[buf]; int32_t *kk = kk0[buf]; int32_t *sb = st[buf]; buf ^= 1;
                for (int v = tid; v < VC; v += FBS) {
                    int c = cb + v;
                    int k0 = 0x7fffffff;
                    if (c <= cl1) {
                        int q; uint32_t rem;
                        split<P2>(p, zs + (uint32_t)(c - cl0) * (uint32_t)A2, q, rem);
                        k0 = q - NB;
                        if (v > 0) {   /* bins i in [q1, q - 1], q1 from voxel c - 1, have their first voxel at c */
                            int q1; uint32_t rem1;
                            split<P2>(p, zs + (uint32_t)(c - 1 - cl0) * (uint32_t)A2, q1, rem1);
                            for (int i = q1 < 0 ? 0 : q1; i < q && i < FBS; i++) sb[i] = v;
                        }
                        int32_t xv = __ldg(xl + (mir ? nc - 1 - c : c));
                        int pv; int32_t xn, prev = 0;
                        fpiece(tb, ffrac(p, rem), pv, xn);
                        #pragma unroll
                        for (int e = 1; e <= NB; e++) {
                            int32_t cur = e == NB ? one : min(max(fedge(tb + 12 * e, pv, xn), prev), one);
                            pw[e - 1][v] = (cur - prev) * xv;
                            prev = cur;
                        }
                    }
                    kk[v] = k0;
                }
                __syncthreads();
                int j = k - (NB - 1) <= kk[0] ? 0 : sb[k];   /* first j with kk[j] >= k - NB + 1 */
                for (; j < VC && kk[j] <= k; j++) acc += pw[k - kk[j]][j];
                sb[k] = VC;
            }
        }
        rel0 += d; rel1 -= d;
        if (rel0 < 0) { rel0 += A2; c0++; } else if (rel0 >= A2) { rel0 -= A2; c0--; }
        if (rel1 < 0) { rel1 += A2; c1--; } else if (rel1 >= A2) { rel1 -= A2; c1++; }
        if (++cnt == p.wint) { sum += acc; acc = 0; cnt = 0; }
    }
    sum += acc;
    if (kt + tid < p.ndet) y[(size_t)a * p.ndet + kt + tid] = sum;
}

/* back: as back_kernel; the angle tables are staged in shared memory with the other per-angle constants */
template <int NB, bool I32, bool P2>
__global__ void __launch_bounds__(BQ * BR) back_fast_kernel(Pd p, const int32_t *yp, int64_t *x)
{
    const int BCF = NB <= 4 ? 128 : 64;
    __shared__ int32_t ts[BCF * 12 * NB];
    __shared__ int32_t cq[BCF], sq[BCF];
    __shared__ uint32_t fbs[BCF][4];
    __shared__ int32_t kbs[BCF][4];
    __shared__ int ai[BCF];
    __shared__ bool use[BCF];
    int Gx = BQ * gridDim.x, Gy = BR * gridDim.y;
    int cb = p.bc0 + blockIdx.x * BQ, rb = p.br0 + blockIdx.y * BR;
    int dx = threadIdx.x, dy = threadIdx.y, tid = dy * BQ + dx;
    int64_t sum[4] = {0, 0, 0, 0};
    typename Acc<I32>::T acc[4] = {0, 0, 0, 0};
    int cnt = 0;
    const int32_t one = (int32_t)((int64_t)1 << p.W);
    for (int a0 = 0; a0 < p.nact; a0 += BCF) {
        int na = p.nact - a0 < BCF ? p.nact - a0 : BCF;
        __syncthreads();
        if (tid < na) ai[tid] = p.alist ? p.alist[a0 + tid] : a0 + tid;
        __syncthreads();
        for (int i = tid; i < na * 12 * NB; i += BQ * BR) ts[i] = p.tab[(size_t)12 * NB * ai[i / (12 * NB)] + i % (12 * NB)];
        if (tid < na) {
            Fc g = getf<CS_STRIP_FAST>(p, ai[tid]);
            bool u = p.klo == NULL;
            cq[tid] = (int32_t)g.Cq; sq[tid] = (int32_t)g.Sq;
            int64_t be = g.E0 + g.R;
            for (int qd = 0; qd < 4; qd++) {
                int c = cb + (qd & 1) * Gx, r = rb + (qd >> 1) * Gy;
                int64_t Tb = (int64_t)(2 * c - (p.n1 - 1)) * g.Cq + (int64_t)((p.n0 - 1) - 2 * r) * g.Sq;
                int64_t P = Tb - be, kq = fdiv(P, p.U);
                fbs[tid][qd] = (uint32_t)(P - kq * p.U + p.bias);
                kbs[tid][qd] = (int)kq - p.nb;
                if (!u) u = reach(p, ai[tid], r, r + BR - 1, c, c + BQ - 1);
            }
            use[tid] = u;
        }
        __syncthreads();
        for (int j = 0; j < na; j++) {
            if (!use[j]) continue;
            const int32_t *tb = ts + 12 * NB * j;
            const int32_t *yrow = yp + (size_t)ai[j] * p.ystride + BP;
            int32_t pt = 2 * (dx * cq[j] - dy * sq[j]);
            #pragma unroll
            for (int qd = 0; qd < 4; qd++) {
                int q; uint32_t rem;
                split<P2>(p, fbs[j][qd] + pt, q, rem);
                int k = max(min(kbs[j][qd] + q, p.ndet), -BP);
                const int32_t *ya = yrow + k;
                int pv; int32_t xn, prev = 0;
                fpiece(tb, ffrac(p, rem), pv, xn);
                typename Acc<I32>::T s = 0;
                #pragma unroll
                for (int e = 1; e <= NB; e++) {
                    int32_t cur = e == NB ? one : min(max(fedge(tb + 12 * e, pv, xn), prev), one);
                    s += (typename Acc<I32>::T)(cur - prev) * (typename Acc<I32>::T)__ldg(ya + e - 1);
                    prev = cur;
                }
                acc[qd] += s;
            }
            if (I32 && ++cnt == p.wint) {
                #pragma unroll
                for (int qd = 0; qd < 4; qd++) { sum[qd] += acc[qd]; acc[qd] = 0; }
                cnt = 0;
            }
        }
    }
    #pragma unroll
    for (int qd = 0; qd < 4; qd++) {
        int c = cb + dx + (qd & 1) * Gx, r = rb + dy + (qd >> 1) * Gy;
        if (r < p.n0 && c < p.n1) { size_t v = (size_t)r * p.n1 + c; x[v] = p.mask[v] ? sum[qd] + acc[qd] : 0; }
    }
}

/* ---- back of frames plans (pencil beams: one bin per frame) ----
 * A frame reaches few of the voxels. Step 1: one bit per frame and coarse tile of FCO x FCO voxels, set if the beam can
 * reach the tile. Step 2: every fine tile of FQ x FQ voxels tests the frames of its coarse tile, 32 of them per thread
 * (one word of bits); then every thread sums over the frames that are left for its voxel. The tests use 16 byte records
 * in single precision, with a margin far above the rounding: a frame too many costs time, the weights are the exact
 * ones. Frames are done in sets (nf from f0), so that the bits stay small. One writer per voxel, no atomics. */
#ifndef FQ
#define FQ 8
#endif
#ifndef FCO
#define FCO 128                  /* a multiple of FQ */
#endif
#define FQN (FQ * FQ)            /* a multiple of 32: full warps */

/* rec = (cos, sin, bin centre, reach) in voxels; reach < 0: never (y = 0 or not selected). fast: STRIP_FAST, whose
 * weights lie in E0 + R - nb DW .. E0 + R + DW; the others in E0 - R .. E0 + DW + R (JOSEPH: mx, within it) */
__global__ void frec_kernel(Pd p, const int32_t *y, float4 *rec, int joseph, int fast)
{
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= p.nangle) return;
    const int64_t *s = p.fr + (size_t)FSLOT * a;
    const double u = 1.0 / (double)((int64_t)1 << p.G), half = 0.5 * p.DW;
    double c = 2.0 * s[F_CQ] * u, si = 2.0 * s[F_SQ] * u, e = (s[F_E0] + half) * u, h = half + s[F_R];
    if (joseph) h = half + s[F_MX];
    if (fast) h = max(half + s[F_R], (double)(2 * s[F_R] / p.DW + 2) * p.DW - s[F_R] + half);
    h = h * u + 0.5 * (FQ - 1) * (fabs(c) + fabs(si)) + 1e-3 + 2e-6 * (fabs(e) + (fabs(c) + fabs(si)) * (p.n0 + p.n1));
    if (y[a] == 0 || (p.dm && !p.dm[a])) h = -1e30;
    rec[a] = make_float4((float)c, (float)si, (float)e, (float)h);
}

/* the bits of frames a .. a + 31 (of cand, below na) whose beam crosses the tile with centre (xc, yc); more: added reach */
__device__ __forceinline__ uint32_t cross32(const float4 *rec, int a, int na, uint32_t cand, float xc, float yc, float more)
{
    uint32_t h = 0;
    for (; cand; cand &= cand - 1) {
        const int b = __ffs(cand) - 1;
        if (a + b >= na) break;
        const float4 q = rec[a + b];
        if (fabsf(xc * q.x + yc * q.y - q.z) <= q.w + more * (fabsf(q.x) + fabsf(q.y))) h |= 1u << b;
    }
    return h;
}

/* bits[tile * nw + w]: frames f0 + 32 w ..; gx: coarse tiles along a row */
__global__ void coarse_kernel(Pd p, const float4 *rec, int f0, int nf, int nw, int gx, int64_t n, uint32_t *bits)
{
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int t = (int)(i / nw), w = (int)(i - (int64_t)t * nw);
    const float xc = p.bc0 + (t % gx) * FCO + 0.5f * (FCO - 1) - 0.5f * (p.n1 - 1);
    const float yc = 0.5f * (p.n0 - 1) - (p.br0 + (t / gx) * FCO) - 0.5f * (FCO - 1);
    bits[i] = cross32(rec, f0 + 32 * w, f0 + nf, 0xffffffffu, xc, yc, 0.5f * (FCO - FQ));
}

template <int KIND, bool SM, int NB>
__device__ __forceinline__ int64_t back_frame(const Pd &p, int a, int64_t X, int64_t Y, const int32_t *y)
{
    const int64_t *s = p.fr + (size_t)FSLOT * a;
    const int64_t d = s[F_E0] - X * s[F_CQ] - Y * s[F_SQ], R = s[KIND == CS_JOSEPH ? F_MX : F_R];     /* d = e0 - t */
    if (KIND == CS_STRIP_FAST) {
        const int64_t m = d + R;                       /* as fwd_fast */
        if (m <= -p.DW || m > (NB - 1) * p.DW) return 0;
        const int32_t *tb = p.tab + (size_t)12 * NB * a;
        int q; uint32_t rem;
        if (p.us >= 0) split<true>(p, (uint32_t)(NB * p.DW - m), q, rem); else split<false>(p, (uint32_t)(NB * p.DW - m), q, rem);
        return (int64_t)fweight<NB>(p, tb, rem, NB - q) * y[a];
    }
    if (d > R || d < -p.DW - R) return 0;              /* weight 0; the others fit int32 */
    const Fc f = getf<KIND>(p, a);
    return (int64_t)(int32_t)wgt<KIND, SM>(p, f, (int32_t)d) * y[a];
}

template <int KIND, bool SM, int NB>
__global__ void __launch_bounds__(FQN) back_frames_kernel(Pd p, const float4 *rec, int f0, int nf, int nw, int gx,
                                                          const uint32_t *bits, const int32_t *y, int64_t *x)
{
    __shared__ uint32_t hit[FQN], some[FQN / 32];      /* bits of 32 frames; which words of hit are not 0 */
    const int c0 = p.bc0 + blockIdx.x * FQ, r0 = p.br0 + blockIdx.y * FQ, c = c0 + threadIdx.x, r = r0 + threadIdx.y;
    const int tid = threadIdx.y * FQ + threadIdx.x;
    const bool act = r < p.n0 && c < p.n1 && p.mask[(size_t)r * p.n1 + c];
    const int64_t X = 2 * c - (p.n1 - 1), Y = (p.n0 - 1) - 2 * r;
    const float xc = c0 + 0.5f * (FQ - 1) - 0.5f * (p.n1 - 1), yc = 0.5f * (p.n0 - 1) - r0 - 0.5f * (FQ - 1);
    int64_t sum = 0;
    if (!__syncthreads_or(act)) return;
    bits += (size_t)(blockIdx.y / (FCO / FQ) * gx + blockIdx.x / (FCO / FQ)) * nw;
    for (int w0 = 0; w0 < nw; w0 += FQN) {
        const int w = w0 + tid;
        const uint32_t h = w < nw ? cross32(rec, f0 + 32 * w, f0 + nf, bits[w], xc, yc, 0.0f) : 0;
        const uint32_t b = __ballot_sync(0xffffffffu, h != 0);
        __syncthreads();                               /* the others are done with the last set */
        hit[tid] = h;
        if ((tid & 31) == 0) some[tid / 32] = b;
        __syncthreads();
        if (!act) continue;
        for (int g = 0; g < FQN / 32; g++)
            for (uint32_t m = some[g]; m; m &= m - 1) {
                const int k = 32 * g + __ffs(m) - 1;
                for (uint32_t q = hit[k]; q; q &= q - 1)
                    sum += back_frame<KIND, SM, NB>(p, f0 + 32 * (w0 + k) + __ffs(q) - 1, X, Y, y);
            }
    }
    if (act) x[(size_t)r * p.n1 + c] += sum;
}

/* ---- host ---- */

struct Host {
    int n0, n1, kind, G, W, grid, nangle, ndet, nrow;
    int64_t nactive, DW;
};

static int hload(const int64_t *plan, Host *h)
{
    if (plan == NULL || plan[H_MAGIC] != MAGIC) return CS_ERR_ARG;
    h->n0 = (int)plan[H_N0]; h->n1 = (int)plan[H_N1]; h->kind = (int)plan[H_KIND];
    h->G = (int)plan[H_G]; h->W = (int)plan[H_W]; h->grid = (int)plan[H_GRID];
    h->nangle = (int)plan[H_NANGLE]; h->ndet = (int)plan[H_NDET]; h->nrow = (int)plan[H_NROW];
    h->nactive = plan[H_NACTIVE]; h->DW = plan[H_DW];
    return 0;
}

/* Fast back applicable? Returns the number of bins per voxel-angle NB (1 NEAREST, 2 JOSEPH, 2-4 STRIP / LINE) and
 * sets the fast-path fields of p, or 0 (generic kernel). JOSEPH needs the hat half-width mx <= DW. */
static int fast_nb(const int64_t *plan, const Host *h, Pd *p)
{
    const int64_t *fr = plan + plan[H_OFFF];
    int64_t rm = 0, U, B;
    int a, nb;
    p->jsm = 1;
    for (a = 0; a < h->nangle; a++) {
        int64_t R = fr[(size_t)FSLOT * a + (h->kind == CS_JOSEPH ? F_MX : F_R)];
        if (R > rm) rm = R;
        if ((uint64_t)fr[(size_t)FSLOT * a + F_RJ] >> (h->G + 3)) p->jsm = 0;
    }
    if (h->kind == CS_JOSEPH) { if (rm > h->DW || h->DW >= ((int64_t)1 << 29)) return 0; nb = 2; U = 2 * h->DW; }
    else { U = h->DW; nb = h->kind == CS_NEAREST ? 1 : (int)(2 * rm / h->DW) + 2; }
    if (nb > (h->kind == CS_STRIP_FAST ? 8 : 4)) return 0;
    B = 64 * rm;
    p->U = U; p->nb = (int)(B / U + 1); p->bias = U * p->nb;
    if (p->bias + B + 2 * U >= ((int64_t)1 << 32)) return 0;
    p->U32 = (uint32_t)U; p->recip32 = (uint32_t)(((uint64_t)1 << 32) / (uint64_t)U);
    p->us = (U & (U - 1)) == 0 ? __builtin_ctzll((unsigned long long)U) : -1;
    p->mask32 = (uint32_t)(U - 1);
    p->ystride = h->ndet + 2 * BP;
    if ((int64_t)p->ystride * h->nangle >= ((int64_t)1 << 30)) return 0;   /* 32-bit element offsets */
    return nb;
}

/* Steps (lines forward, angles back) whose products can be summed in int32 without overflow, from the largest
 * |input| vmax: 2^31 / (bound of one step); 0 = int64 only. One step adds at most nbin (back) or nv (forward)
 * products of weight <= wmax; STRIP, STRIP_FAST and NEAREST back: the weights of a voxel sum to 2^W. */
static int wint_calc(const int64_t *plan, const Host *h, int fwd, int64_t vmax, int nbin)
{
    const int64_t *fr = plan + plan[H_OFFF];
    int64_t wmax = (int64_t)1 << h->W, cnt = fwd ? 0 : (h->kind == CS_STRIP || h->kind == CS_STRIP_FAST || h->kind == CS_NEAREST ? 1 : nbin);
    int a;
    for (a = 0; a < h->nangle; a++) {
        const int64_t *s = fr + (size_t)FSLOT * a;
        int64_t A = llabs(s[F_CQ]) >= llabs(s[F_SQ]) ? llabs(s[F_CQ]) : llabs(s[F_SQ]);
        if (h->kind == CS_LINE && s[F_HMX] > wmax) wmax = s[F_HMX];
        if (h->kind == CS_JOSEPH) {
            int64_t w = (int64_t)(((unsigned __int128)(2 * s[F_MX]) * (unsigned __int128)s[F_RJ]) >> (h->G + 3));
            if (w > wmax) wmax = w;
        }
        if (fwd) {   /* voxels of one line that can have weight: JOSEPH 2; others the window span / voxel step */
            int64_t span = h->kind == CS_JOSEPH ? 0 : (h->kind == CS_STRIP_FAST ? (int64_t)nbin * h->DW
                          : 2 * (h->kind == CS_NEAREST ? 0 : s[F_R]) + h->DW);
            int64_t nv = h->kind == CS_JOSEPH ? 2 : span / (2 * A) + 2;
            if (nv > cnt) cnt = nv;
        }
    }
    if (vmax < 1) vmax = 1;
    if (h->kind == CS_JOSEPH && !fwd) cnt = 2;
    {   /* h->W <= 28 and vmax < 2^31: split the division to stay in int64 */
        int64_t b = cnt * wmax;
        if (b >= ((int64_t)1 << 31) || vmax >= ((int64_t)1 << 31) / b) return 0;
        int64_t n = (((int64_t)1 << 31) - 1) / (b * vmax);
        return n > 1000000000 ? 1000000000 : (int)n;
    }
}

/* STRIP forward: bins per thread, 1, 2 or 4. Fine bins (DW <= R, R = the largest half footprint) share the line
 * walk over 4 bins; bins up to 2 R share it over 2. Each extra bin costs one MAC per voxel of the union window, so
 * coarse bins stay at 1 (measured: 4 bins at DW = 8 voxels is 3.7x slower). Needs (G + 1) DW + 64 R < 2^31. */
static int grp_calc(const int64_t *plan, const Host *h)
{
    const int64_t *fr = plan + plan[H_OFFF];
    int64_t rmax = 0;
    int a, g;
    if (h->kind != CS_STRIP) return 1;
    for (a = 0; a < h->nangle; a++)
        if (fr[(size_t)FSLOT * a + F_R] > rmax) rmax = fr[(size_t)FSLOT * a + F_R];
    g = h->DW <= rmax ? 4 : (h->DW <= 2 * rmax ? 2 : 1);
    while (g > 1 && (g + 1) * h->DW + 64 * rmax >= ((int64_t)1 << 31)) g /= 2;
    return g;
}

/* device allocation: out of memory is CS_ERR_SPACE, anything else (no GPU, driver) CS_ERR_DEVICE */
template <class T> static int dalloc(T **ptr, size_t bytes)
{
    cudaError_t e = cudaMalloc((void **)ptr, bytes);
    if (e == cudaSuccess) return 0;
    cudaGetLastError();                  /* reported here: do not leave it for the next call */
    return e == cudaErrorMemoryAllocation ? CS_ERR_SPACE : CS_ERR_DEVICE;
}

static int have_device(void)
{
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) { cudaGetLastError(); return 0; }
    return n > 0;
}

extern "C" int cs_version(void) { return CS_VERSION; }
extern "C" int cs_isa(void) { return have_device() ? CS_ISA_CUDA : CS_ERR_DEVICE; }

extern "C" int cs_cuda_masks(const int64_t *plan, const uint8_t *vm, const uint8_t *dm, uint8_t *emask, int *box,
                             int *alist, int *klo, int *khi);

static int run(const int64_t *plan, const void *in, void *out, int fwd, const uint8_t *vm, const uint8_t *dm)
{
    Host h;
    int err = hload(plan, &h), ret = 0, grp = 1;
    int64_t bnd[2], top, nv, i, nin, nout, vmax = 0;
    int64_t *dfr = NULL, *dout = NULL;
    uint8_t *dmask = NULL, *emask = NULL, *ddm = NULL;
    int *mlist = NULL, *dlist = NULL, box[4], nact;
    int32_t *din = NULL, *dxm = NULL, *dxT = NULL;
    cudaEvent_t e0, e1, e2;
    int nbf;
    int32_t *dyp = NULL, *dtab = NULL, *htab = NULL;
    float4 *drec = NULL;
    uint32_t *dbits = NULL;
    int NBT = 0;
    float ms = 0, ms0 = 0;
    Pd p;
    const uint8_t *mask;
    if (err) return err;
    if (in == NULL || out == NULL) return CS_ERR_ARG;
    if (!have_device()) return CS_ERR_DEVICE;
    cudaGetLastError();                  /* clear an error left by the caller's own CUDA use */
    mask = (const uint8_t *)(plan + plan[H_OFFM]);
    nv = (int64_t)h.n0 * h.n1;
    /* masks: the voxels taking part (plan mask and vm), their bounding box, the angles with a selected row */
    mlist = (int *)malloc(sizeof(int) * 3 * (size_t)h.nangle);
    if (vm) emask = (uint8_t *)malloc((size_t)nv);
    if (mlist == NULL || (vm && emask == NULL)) { ret = CS_ERR_SPACE; goto done; }
    nact = cs_cuda_masks(plan, vm, dm, emask, box, mlist, mlist + h.nangle, mlist + 2 * h.nangle);
    if (emask) mask = emask;
    top = (int64_t)1 << (62 - h.W);
    bnd[0] = top / (h.nactive > 0 ? h.nactive : 1) - 1;
    bnd[1] = top / h.nrow - 1;
    if (bnd[0] > INT32_MAX) bnd[0] = INT32_MAX;
    if (bnd[1] > INT32_MAX) bnd[1] = INT32_MAX;
    if (fwd) {
        const int32_t *x = (const int32_t *)in;
        for (int r = box[0]; r <= box[1]; r++)
            for (int c = box[2]; c <= box[3]; c++) {
                i = (int64_t)r * h.n1 + c;
                int64_t xv = x[i];
                if (mask[i] && (xv > bnd[0] || xv < -bnd[0])) { ret = CS_ERR_RANGE; goto done; }
                if (mask[i] && llabs(xv) > vmax) vmax = llabs(xv);
            }
        nin = nv; nout = h.nrow;
    } else {
        const int32_t *y = (const int32_t *)in;
        for (i = 0; i < h.nrow; i++) {
            int64_t yv = y[i];
            if (dm && !dm[i]) continue;
            if (yv > bnd[1] || yv < -bnd[1]) { ret = CS_ERR_RANGE; goto done; }
            if (llabs(yv) > vmax) vmax = llabs(yv);
        }
        nin = h.nrow; nout = nv;
    }
    if (box[1] < box[0]) { memset(out, 0, sizeof(int64_t) * (size_t)nout); goto done; }   /* nothing takes part */
    p.n0 = h.n0; p.n1 = h.n1; p.G = h.G; p.W = h.W; p.K = h.G + 2; p.ndet = h.ndet;
    p.nangle = h.nangle; p.DW = h.DW; p.recip = UINT64_MAX / (uint64_t)h.DW; p.DW32 = (int32_t)h.DW;
    p.dws = (h.DW & (h.DW - 1)) == 0 ? __builtin_ctzll((unsigned long long)h.DW) : -1;
    if ((ret = dalloc(&dfr, sizeof(int64_t) * FSLOT * h.nangle)) != 0 ||
        (ret = dalloc(&dmask, nv)) != 0 || (ret = dalloc(&din, sizeof(int32_t) * nin)) != 0 ||
        (ret = dalloc(&dout, sizeof(int64_t) * nout)) != 0) goto done;
    cudaMemcpy(dfr, plan + plan[H_OFFF], sizeof(int64_t) * FSLOT * h.nangle, cudaMemcpyHostToDevice);
    cudaMemcpy(dmask, mask, nv, cudaMemcpyHostToDevice);
    cudaMemcpy(din, in, sizeof(int32_t) * nin, cudaMemcpyHostToDevice);
    p.fr = dfr; p.mask = dmask;
    p.br0 = box[0]; p.br1 = box[1]; p.bc0 = box[2]; p.bc1 = box[3];
    p.nact = h.nangle; p.dm = NULL; p.alist = p.klo = p.khi = NULL;
    if (dm) {
        if ((ret = dalloc(&ddm, h.nrow)) != 0 || (ret = dalloc(&dlist, sizeof(int) * 3 * (size_t)h.nangle)) != 0) goto done;
        cudaMemcpy(ddm, dm, h.nrow, cudaMemcpyHostToDevice);
        cudaMemcpy(dlist, mlist, sizeof(int) * 3 * (size_t)h.nangle, cudaMemcpyHostToDevice);
        p.dm = ddm; p.nact = nact; p.alist = dlist; p.klo = dlist + h.nangle; p.khi = dlist + 2 * h.nangle;
    }
    nbf = fast_nb(plan, &h, &p);
    if (h.kind == CS_STRIP_FAST) {      /* the entry points checked nbf > 0 */
        int nbm = cs_cuda_fast_tables(plan, 0, NULL);
        if (nbm < 0) { ret = nbm; goto done; }
        NBT = nbm <= 2 ? 2 : (nbm <= 3 ? 3 : (nbm <= 4 ? 4 : 8));
        htab = (int32_t *)malloc(sizeof(int32_t) * 12 * NBT * h.nangle);
        if (htab == NULL) { ret = CS_ERR_SPACE; goto done; }
        if ((ret = dalloc(&dtab, sizeof(int32_t) * 12 * NBT * h.nangle)) != 0) goto done;
        if ((ret = cs_cuda_fast_tables(plan, NBT, htab)) != 0) goto done;
        cudaMemcpy(dtab, htab, sizeof(int32_t) * 12 * NBT * h.nangle, cudaMemcpyHostToDevice);
        p.tab = dtab;
    }
    p.wint = 0;
    if (!getenv("CELLSPLIT_NO_I32"))
        p.wint = wint_calc(plan, &h, fwd, vmax, h.kind == CS_STRIP_FAST ? NBT : (nbf > 0 ? nbf : 4));
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0);
    if (fwd) {
        p.xs0 = h.n1 + 2 * FP; p.xs1 = h.n0 + 2 * FP;
        if ((ret = dalloc(&dxm, sizeof(int32_t) * (size_t)h.n0 * p.xs0)) != 0 || (ret = dalloc(&dxT, sizeof(int32_t) * (size_t)h.n1 * p.xs1)) != 0) goto done;
        cudaMemset(dxm, 0, sizeof(int32_t) * (size_t)h.n0 * p.xs0); cudaMemset(dxT, 0, sizeof(int32_t) * (size_t)h.n1 * p.xs1);
        if (dm) cudaMemset(dout, 0, sizeof(int64_t) * (size_t)nout);   /* kernels skip the unselected rows */
        dim3 pb(32, 8), pg((box[3] - box[2]) / 32 + 1, (box[1] - box[0]) / 32 + 1);
        prep_kernel<<<pg, pb>>>(h.n0, h.n1, p.xs0, p.xs1, din, dmask, dxm, dxT, box[0], box[2]);
        cudaEventRecord(e2);
        grp = grp_calc(plan, &h);
        dim3 fg(h.nangle, (h.ndet + FBS - 1) / FBS);
        if (h.ndet < 32) fg = dim3((unsigned)(((int64_t)h.nangle * h.ndet + FBS - 1) / FBS), 1);
        if (h.kind == CS_STRIP_FAST && p.wint > 0 && h.ndet >= 32 && (int64_t)(FBS + NBT + 2) * h.DW < ((int64_t)1 << 32)) {
#define FV(NBV) if (NBT == NBV) { if (p.us >= 0) fwd_fast_v_kernel<NBV, true><<<fg, FBS>>>(p, dxm, dxT, dout); else fwd_fast_v_kernel<NBV, false><<<fg, FBS>>>(p, dxm, dxT, dout); }
            FV(2) else FV(3) else FV(4) else FV(8)
        } else if (h.kind == CS_STRIP_FAST) {
            if (NBT == 2) fwd_fast_kernel<2><<<fg, FBS>>>(p, dxm, dxT, dout);
            else if (NBT == 3) fwd_fast_kernel<3><<<fg, FBS>>>(p, dxm, dxT, dout);
            else if (NBT == 4) fwd_fast_kernel<4><<<fg, FBS>>>(p, dxm, dxT, dout);
            else fwd_fast_kernel<8><<<fg, FBS>>>(p, dxm, dxT, dout);
        } else if (h.kind == CS_STRIP && grp > 1 && h.ndet >= 32) {
            dim3 gg(h.nangle, (h.ndet + FBS * grp - 1) / (FBS * grp));
            if (grp == 2) fwd_strip_grp_kernel<2><<<gg, FBS>>>(p, dxm, dxT, dout);
            else fwd_strip_grp_kernel<4><<<gg, FBS>>>(p, dxm, dxT, dout);
        } else if (h.kind == CS_STRIP) fwd_kernel<CS_STRIP><<<fg, FBS>>>(p, dxm, dxT, dout);
        else if (h.kind == CS_LINE) fwd_kernel<CS_LINE><<<fg, FBS>>>(p, dxm, dxT, dout);
        else if (h.kind == CS_JOSEPH) fwd_kernel<CS_JOSEPH><<<fg, FBS>>>(p, dxm, dxT, dout);
        else fwd_kernel<CS_NEAREST><<<fg, FBS>>>(p, dxm, dxT, dout);
        if (dm) dmzero_kernel<int64_t><<<(unsigned)((nout + 255) / 256), 256>>>(dout, ddm, nout);
    } else if (!h.grid) {
        const dim3 bg((box[3] - box[2] + FQ) / FQ, (box[1] - box[0] + FQ) / FQ), bb(FQ, FQ);
        const int64_t *fr = plan + plan[H_OFFF];
        bool sm = true;
        for (i = 0; i < h.nangle; i++) if ((fr[FSLOT * i + F_RMN] | fr[FSLOT * i + F_RMX]) >> 32) sm = false;
        if ((ret = dalloc(&drec, sizeof(float4) * (size_t)h.nangle)) != 0) goto done;
        cudaMemset(dout, 0, sizeof(int64_t) * (size_t)nout);
        frec_kernel<<<(unsigned)((h.nangle + 255) / 256), 256>>>(p, din, drec, h.kind == CS_JOSEPH, h.kind == CS_STRIP_FAST);
        cudaEventRecord(e2);
        const int gx = (box[3] - box[2] + FCO) / FCO, gt = gx * ((box[1] - box[0] + FCO) / FCO);
        int64_t set = ((int64_t)1 << 27) / gt / 8192 * 8192;       /* frames per set: at most 131072, 16 MB of bits */
        if (set > 131072) set = 131072;
        if (set < 8192) set = 8192;
        if (set > h.nangle) set = h.nangle;
        if ((ret = dalloc(&dbits, sizeof(uint32_t) * (size_t)((set + 31) / 32) * gt)) != 0) goto done;
        for (int64_t f0 = 0; f0 < h.nangle; f0 += set) {
            const int nf = (int)(h.nangle - f0 < set ? h.nangle - f0 : set), nw = (nf + 31) / 32;
            coarse_kernel<<<(unsigned)(((int64_t)nw * gt + 255) / 256), 256>>>(p, drec, (int)f0, nf, nw, gx, (int64_t)nw * gt, dbits);
#define BFR(K, SMV, NBV) back_frames_kernel<K, SMV, NBV><<<bg, bb>>>(p, drec, (int)f0, nf, nw, gx, dbits, din, dout)
#define BFS(K) do { if (sm) BFR(K, true, 1); else BFR(K, false, 1); } while (0)
            if (h.kind == CS_STRIP) BFS(CS_STRIP);
            else if (h.kind == CS_LINE) BFS(CS_LINE);
            else if (h.kind == CS_NEAREST) BFR(CS_NEAREST, true, 1);
            else if (h.kind == CS_JOSEPH) BFR(CS_JOSEPH, false, 1);
            else if (NBT == 2) BFR(CS_STRIP_FAST, false, 2);
            else if (NBT == 3) BFR(CS_STRIP_FAST, false, 3);
            else if (NBT == 4) BFR(CS_STRIP_FAST, false, 4);
            else BFR(CS_STRIP_FAST, false, 8);
        }
    } else if (nbf > 0) {
#define BK1(IV, PV, ...) { const bool I = IV, P = PV; __VA_ARGS__<<<bg, bb>>>(p, dyp, dout); }
#define BK(...) do { if (p.wint) { if (p.us >= 0) BK1(true, true, __VA_ARGS__) else BK1(true, false, __VA_ARGS__) } \
                     else { if (p.us >= 0) BK1(false, true, __VA_ARGS__) else BK1(false, false, __VA_ARGS__) } } while (0)
        dim3 bg((box[3] - box[2] + 2 * BQ) / (2 * BQ), (box[1] - box[0] + 2 * BR) / (2 * BR)), bb(BQ, BR);
        cudaMemset(dout, 0, sizeof(int64_t) * (size_t)nout);   /* the kernels write the box only */
        if ((ret = dalloc(&dyp, sizeof(int32_t) * (size_t)p.ystride * h.nangle)) != 0) goto done;
        cudaMemset(dyp, 0, sizeof(int32_t) * (size_t)p.ystride * h.nangle);
        pad_kernel<<<(unsigned)((nin + 255) / 256), 256>>>(din, dyp, h.ndet, p.ystride, nin, ddm);
        cudaEventRecord(e2);
        if (h.kind == CS_STRIP_FAST) {
            if (NBT == 2) BK(back_fast_kernel<2, I, P>);
            else if (NBT == 3) BK(back_fast_kernel<3, I, P>);
            else if (NBT == 4) BK(back_fast_kernel<4, I, P>);
            else BK(back_fast_kernel<8, I, P>);
        } else if (h.kind == CS_STRIP) {
            if (nbf == 2) BK(back_kernel<CS_STRIP, 2, I, P>);
            else if (nbf == 3) BK(back_kernel<CS_STRIP, 3, I, P>);
            else BK(back_kernel<CS_STRIP, 4, I, P>);
        } else if (h.kind == CS_LINE) {
            if (nbf == 2) BK(back_kernel<CS_LINE, 2, I, P>);
            else if (nbf == 3) BK(back_kernel<CS_LINE, 3, I, P>);
            else BK(back_kernel<CS_LINE, 4, I, P>);
        } else if (h.kind == CS_JOSEPH) BK(back_kernel<CS_JOSEPH, 2, I, P>);
        else BK(back_kernel<CS_NEAREST, 1, I, P>);
    } else {
        dim3 bg((box[3] - box[2] + BX) / BX, (box[1] - box[0] + BY) / BY), bb(BX, BY);
        cudaMemset(dout, 0, sizeof(int64_t) * (size_t)nout);
        if (dm) dmzero_kernel<int32_t><<<(unsigned)((nin + 255) / 256), 256>>>(din, ddm, nin);
        cudaEventRecord(e2);
        if (h.kind == CS_STRIP) back_kernel_gen<CS_STRIP><<<bg, bb>>>(p, din, dout);
        else if (h.kind == CS_LINE) back_kernel_gen<CS_LINE><<<bg, bb>>>(p, din, dout);
        else if (h.kind == CS_JOSEPH) back_kernel_gen<CS_JOSEPH><<<bg, bb>>>(p, din, dout);
        else back_kernel_gen<CS_NEAREST><<<bg, bb>>>(p, din, dout);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventElapsedTime(&ms0, e0, e2);
    cs_cuda_last_kernel_ms = ms;      /* includes the x transpose / mask prep (forward) */
    cs_cuda_last_prep_ms = ms0;
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    if (cudaGetLastError() != cudaSuccess) { ret = CS_ERR_DEVICE; goto done; }
    if (cudaMemcpy(out, dout, sizeof(int64_t) * nout, cudaMemcpyDeviceToHost) != cudaSuccess) { cudaGetLastError(); ret = CS_ERR_DEVICE; }
done:
    free(htab); free(mlist); free(emask); cudaFree(ddm); cudaFree(drec); cudaFree(dbits); cudaFree(dlist); cudaFree(dtab); cudaFree(dyp); cudaFree(dxm); cudaFree(dxT); cudaFree(dfr); cudaFree(dmask); cudaFree(din); cudaFree(dout);
    return ret;
}

/* The kernels hold positions relative to a voxel centre in int32. Supported (else CS_ERR_UNSUPPORTED,
 * nothing is run and the outputs are not touched): G <= 28, DW > 1 (DW is the bin width in 2^-G units),
 * and DW + 64 Rmax < 2^31, where Rmax = max over angles of R = |Cq| + |Sq| (STRIP, LINE, NEAREST) or of
 * the hat half-width mx = 2 max(|Cq|, |Sq|) (JOSEPH): this bounds the int32 offsets and their steps. */
static int fits32(const int64_t *plan)
{
    Host h;
    const int64_t *fr;
    int64_t rmax = 0;
    int a;
    if (hload(plan, &h)) return 1;
    fr = plan + plan[H_OFFF];
    for (a = 0; a < h.nangle; a++) {
        int64_t R = fr[(size_t)FSLOT * a + (h.kind == CS_JOSEPH ? F_MX : F_R)];
        if (R > rmax) rmax = R;
    }
    return h.G <= 28 && h.DW > 1 && h.DW + 64 * rmax < ((int64_t)1 << 31);
}

/* CS_STRIP_FAST has only the fast kernels: needs fast_nb and (NB + 1) DW < 2^32 */
static int fast_ok(const int64_t *plan)
{
    Host h;
    Pd p;
    int nb;
    if (hload(plan, &h)) return 0;
    if (h.kind != CS_STRIP_FAST) return 1;
    nb = fast_nb(plan, &h, &p);
    return nb > 0 && (nb + 1) * h.DW < ((int64_t)1 << 32);
}

extern "C" int cs_tomo2d_forward(const int64_t *plan, const int32_t *x, int64_t *y, int nthreads)
{
    (void)nthreads;
    if (plan == NULL || plan[H_MAGIC] != MAGIC) return CS_ERR_ARG;
    if (!fits32(plan) || !fast_ok(plan)) return CS_ERR_UNSUPPORTED;
    return run(plan, x, y, 1, NULL, NULL);
}

extern "C" int cs_tomo2d_forward_masked(const int64_t *plan, const int32_t *x, const uint8_t *vmask, const uint8_t *dmask,
                                        int64_t *y, int nthreads)
{
    (void)nthreads;
    if (plan == NULL || plan[H_MAGIC] != MAGIC) return CS_ERR_ARG;
    if (!fits32(plan) || !fast_ok(plan)) return CS_ERR_UNSUPPORTED;
    return run(plan, x, y, 1, vmask, dmask);
}

extern "C" int cs_tomo2d_back(const int64_t *plan, const int32_t *y, int64_t *x, int nthreads)
{
    (void)nthreads;
    if (plan == NULL || plan[H_MAGIC] != MAGIC) return CS_ERR_ARG;
    if (!fits32(plan) || !fast_ok(plan)) return CS_ERR_UNSUPPORTED;
    return run(plan, y, x, 0, NULL, NULL);
}

extern "C" int cs_tomo2d_back_masked(const int64_t *plan, const int32_t *y, const uint8_t *vmask, const uint8_t *dmask,
                                     int64_t *x, int nthreads)
{
    (void)nthreads;
    if (plan == NULL || plan[H_MAGIC] != MAGIC) return CS_ERR_ARG;
    if (!fits32(plan) || !fast_ok(plan)) return CS_ERR_UNSUPPORTED;
    return run(plan, y, x, 0, vmask, dmask);
}
