/* CUDA forward / back for cellsplit/tomo2d.h. plan, bounds, lost, nnz, csr, csc are the CPU code
 * of src/scalar_inc/tomo2d.c (forward and back renamed cpu_*, see the Makefile). The weights are
 * the oracle's integer arithmetic, so results are bit-identical to the CPU.
 * forward: one thread per matrix row, gathers over the voxels of its strip, one int64 register.
 * back: one thread per voxel, loops over the angles, one int64 register. No atomics. */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>
#include "cellsplit/tomo2d.h"

#define MAGIC 0x43533244LL
#define HDR 32
#define FSLOT 16
enum { H_MAGIC, H_N0, H_N1, H_KIND, H_G, H_W, H_GRID, H_NANGLE, H_NDET, H_NROW,
       H_NACTIVE, H_DW, H_OFFF, H_OFFM, H_LEN };
enum { F_CQ, F_SQ, F_R, F_r, F_MN, F_MX, F_RMN, F_RMX, F_HMX, F_SPAN, F_E0 };

struct Pd {                      /* kernel parameters */
    int n0, n1, G, W, K, ndet, nangle;
    int64_t DW;
    float rdw;                   /* 1 / DW */
    const int64_t *fr;
    const uint8_t *mask;
};

extern "C" { double cs_cuda_last_kernel_ms = 0; }

struct Fc { int64_t Cq, Sq, R, r, mn, RMN, RMX, HMX, E0; };

__device__ __forceinline__ Fc getf(const Pd &p, int a)
{
    const int64_t *s = p.fr + (size_t)FSLOT * a;
    Fc f;
    f.Cq = s[F_CQ]; f.Sq = s[F_SQ]; f.R = s[F_R]; f.r = s[F_r]; f.mn = s[F_MN];
    f.RMN = s[F_RMN]; f.RMX = s[F_RMX]; f.HMX = s[F_HMX]; f.E0 = s[F_E0];
    return f;
}

__device__ __forceinline__ int64_t phin(const Pd &p, const Fc &f, int64_t u) /* u < 0 */
{
    int64_t v;
    if (u <= -f.R) return 0;
    v = u + f.R;
    if (u < -f.r) {
        int64_t q1 = (v * f.RMN) >> p.K;
        int64_t q2 = (v * f.RMX) >> p.K;
        return (q1 * q2) >> (p.W + 1);
    }
    return ((2 * v - f.mn) * f.RMX) >> (p.K + 1);
}

__device__ __forceinline__ int64_t phi(const Pd &p, const Fc &f, int64_t u)
{
    if (u == 0) return (int64_t)1 << (p.W - 1);
    if (u > 0) return ((int64_t)1 << p.W) - phin(p, f, -u);
    return phin(p, f, u);
}

/* chord on the doubled position s2 */
__device__ __forceinline__ int64_t chv(const Pd &p, const Fc &f, int64_t s2)
{
    int64_t R2 = 2 * f.R, r2 = 2 * f.r, u = s2 > 0 ? -s2 : s2;
    if (u < -R2) return 0;
    if (u == -R2) return f.mn == 0 ? (f.HMX >> 1) : 0;
    if (u < -r2) {
        int64_t q1 = ((u + R2) * f.RMN) >> (p.K + 1);
        return (q1 * f.HMX) >> p.W;
    }
    return f.HMX;
}

/* weight of a voxel at t to the bin [e0, e0 + DW) */
template <int KIND>
__device__ __forceinline__ int64_t wgt(const Pd &p, const Fc &f, int64_t t, int64_t e0)
{
    int64_t e1 = e0 + p.DW;
    if (KIND == CS_STRIP) return phi(p, f, e1 - t) - phi(p, f, e0 - t);
    if (KIND == CS_LINE) return chv(p, f, e0 + e1 - 2 * t);
    return (e0 <= t && t < e1) ? ((int64_t)1 << p.W) : 0;
}

__device__ __forceinline__ int clampi(float x, int lo, int hi)
{
    return (int)fminf(fmaxf(x, (float)lo), (float)hi);
}

/* y[a * ndet + k] = sum over voxels. Superset of voxels: t in [e0 - R, e1 + R], found in float with a
 * 0.05 voxel margin; the exact weights are zero outside the true range. */
template <int KIND>
__global__ void fwd_kernel(Pd p, const int32_t *x, int64_t *y, int64_t nrow)
{
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nrow) return;
    int a = (int)(i / p.ndet), k = (int)(i - (int64_t)a * p.ndet);
    Fc f = getf(p, a);
    int64_t e0 = f.E0 + k * p.DW, lo = e0 - f.R, hi = e0 + p.DW + f.R, sum = 0;
    bool rows = llabs(f.Cq) >= llabs(f.Sq);
    float rd = 1.0f / (float)(rows ? f.Cq : f.Sq);
    int nl = rows ? p.n0 : p.n1, nc = rows ? p.n1 : p.n0;
    for (int l = 0; l < nl; l++) {
        int64_t other = rows ? (int64_t)((p.n0 - 1) - 2 * l) * f.Sq
                             : (int64_t)(2 * l - (p.n1 - 1)) * f.Cq;
        float pa = (float)(lo - other) * rd, pb = (float)(hi - other) * rd, plo, phi_;
        plo = fminf(pa, pb); phi_ = fmaxf(pa, pb);
        int c0, c1;
        if (rows) {          /* X2 = 2c - (n1-1) */
            c0 = clampi(floorf((plo + (p.n1 - 1)) * 0.5f - 0.05f), 0, nc);
            c1 = clampi(floorf((phi_ + (p.n1 - 1)) * 0.5f + 0.05f), -1, nc - 1);
        } else {             /* Y2 = (n0-1) - 2r */
            c0 = clampi(floorf(((p.n0 - 1) - phi_) * 0.5f - 0.05f), 0, nc);
            c1 = clampi(floorf(((p.n0 - 1) - plo) * 0.5f + 0.05f), -1, nc - 1);
        }
        for (int c = c0; c <= c1; c++) {
            int r = rows ? l : c, cc = rows ? c : l;
            size_t v = (size_t)r * p.n1 + cc;
            if (!p.mask[v]) continue;
            int64_t t = (int64_t)(2 * cc - (p.n1 - 1)) * f.Cq + (int64_t)((p.n0 - 1) - 2 * r) * f.Sq;
            sum += wgt<KIND>(p, f, t, e0) * (int64_t)x[v];
        }
    }
    y[i] = sum;
}

/* x[v] = sum over angles and bins of w * y */
template <int KIND>
__global__ void back_kernel(Pd p, const int32_t *y, int64_t *x)
{
    int64_t v = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= (int64_t)p.n0 * p.n1) return;
    if (!p.mask[v]) { x[v] = 0; return; }
    int r = (int)(v / p.n1), c = (int)(v - (int64_t)r * p.n1);
    int64_t X2 = 2 * c - (p.n1 - 1), Y2 = (p.n0 - 1) - 2 * r, sum = 0;
    for (int a = 0; a < p.nangle; a++) {
        Fc f = getf(p, a);
        int64_t t = X2 * f.Cq + Y2 * f.Sq;
        const int32_t *ya = y + (size_t)a * p.ndet;
        float ka = (float)(t - f.R - f.E0) * p.rdw, kb = (float)(t + f.R - f.E0) * p.rdw;
        int k0 = clampi(floorf(ka - 0.05f), 0, p.ndet), k1 = clampi(floorf(kb + 0.05f), -1, p.ndet - 1);
        if (KIND == CS_STRIP) {
            if (k0 > k1) continue;
            int64_t e = f.E0 + (int64_t)k0 * p.DW, prev = phi(p, f, e - t);
            for (int k = k0; k <= k1; k++) {
                e += p.DW;
                int64_t cur = phi(p, f, e - t);
                sum += (cur - prev) * (int64_t)ya[k];
                prev = cur;
            }
        } else {
            for (int k = k0; k <= k1; k++)
                sum += wgt<KIND>(p, f, t, f.E0 + (int64_t)k * p.DW) * (int64_t)ya[k];
        }
    }
    x[v] = sum;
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

static int run(const int64_t *plan, const void *in, void *out, int fwd)
{
    Host h;
    int err = hload(plan, &h), ret = 0;
    int64_t bnd[2], top, nv, i, nin, nout;
    int64_t *dfr = NULL, *dout = NULL;
    uint8_t *dmask = NULL;
    int32_t *din = NULL;
    cudaEvent_t e0, e1;
    float ms = 0;
    Pd p;
    const uint8_t *mask;
    if (err) return err;
    if (in == NULL || out == NULL) return CS_ERR_ARG;
    mask = (const uint8_t *)(plan + plan[H_OFFM]);
    nv = (int64_t)h.n0 * h.n1;
    top = (int64_t)1 << (62 - h.W);
    bnd[0] = top / (h.nactive > 0 ? h.nactive : 1) - 1;
    bnd[1] = top / h.nrow - 1;
    if (bnd[0] > INT32_MAX) bnd[0] = INT32_MAX;
    if (bnd[1] > INT32_MAX) bnd[1] = INT32_MAX;
    if (fwd) {
        const int32_t *x = (const int32_t *)in;
        for (i = 0; i < nv; i++) {
            int64_t xv = x[i];
            if (mask[i] && (xv > bnd[0] || xv < -bnd[0])) return CS_ERR_RANGE;
        }
        nin = nv; nout = h.nrow;
    } else {
        const int32_t *y = (const int32_t *)in;
        for (i = 0; i < h.nrow; i++) {
            int64_t yv = y[i];
            if (yv > bnd[1] || yv < -bnd[1]) return CS_ERR_RANGE;
        }
        nin = h.nrow; nout = nv;
    }
    p.n0 = h.n0; p.n1 = h.n1; p.G = h.G; p.W = h.W; p.K = h.G + 2; p.ndet = h.ndet;
    p.nangle = h.nangle; p.DW = h.DW; p.rdw = 1.0f / (float)h.DW;
    if (cudaMalloc(&dfr, sizeof(int64_t) * FSLOT * h.nangle) ||
        cudaMalloc(&dmask, nv) || cudaMalloc(&din, sizeof(int32_t) * nin) ||
        cudaMalloc(&dout, sizeof(int64_t) * nout)) { ret = CS_ERR_SPACE; goto done; }
    cudaMemcpy(dfr, plan + plan[H_OFFF], sizeof(int64_t) * FSLOT * h.nangle, cudaMemcpyHostToDevice);
    cudaMemcpy(dmask, mask, nv, cudaMemcpyHostToDevice);
    cudaMemcpy(din, in, sizeof(int32_t) * nin, cudaMemcpyHostToDevice);
    p.fr = dfr; p.mask = dmask;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    cudaEventRecord(e0);
    {
        int64_t n = fwd ? h.nrow : nv;
        int bs = 128, nb = (int)((n + bs - 1) / bs);
        if (fwd) {
            if (h.kind == CS_STRIP) fwd_kernel<CS_STRIP><<<nb, bs>>>(p, din, dout, n);
            else if (h.kind == CS_LINE) fwd_kernel<CS_LINE><<<nb, bs>>>(p, din, dout, n);
            else fwd_kernel<CS_NEAREST><<<nb, bs>>>(p, din, dout, n);
        } else {
            if (h.kind == CS_STRIP) back_kernel<CS_STRIP><<<nb, bs>>>(p, din, dout);
            else if (h.kind == CS_LINE) back_kernel<CS_LINE><<<nb, bs>>>(p, din, dout);
            else back_kernel<CS_NEAREST><<<nb, bs>>>(p, din, dout);
        }
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    cudaEventElapsedTime(&ms, e0, e1);
    cs_cuda_last_kernel_ms = ms;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    if (cudaGetLastError() != cudaSuccess) { ret = CS_ERR_ARG; goto done; }
    cudaMemcpy(out, dout, sizeof(int64_t) * nout, cudaMemcpyDeviceToHost);
done:
    cudaFree(dfr); cudaFree(dmask); cudaFree(din); cudaFree(dout);
    return ret;
}

extern "C" int cs_tomo2d_forward(const int64_t *plan, const int32_t *x, int64_t *y, int nthreads)
{
    (void)nthreads;
    return run(plan, x, y, 1);
}

extern "C" int cs_tomo2d_back(const int64_t *plan, const int32_t *y, int64_t *x, int nthreads)
{
    (void)nthreads;
    return run(plan, y, x, 0);
}
