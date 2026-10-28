/* Powder matrix times uint16 frame, int64 exact: out[b] = sum_p M[b,p] * frame[p].
 * Two layouts of the same matrix:
 *   run16    csc-run-int16 (include/cellsplit/powder1d.h): indptr[p..p+1] entries,
 *            start[p] = first bin, data = uint16 weights of consecutive bins.
 *   packed   tiles of 16 consecutive pixels: tbase (first bin of the tile), tnw
 *            (max run in the tile), twoff (offset of its weights in tw, in uint16),
 *            toff[16] (first bin minus tbase per pixel), tw[nw][16] uint16 (zero padded).
 * Each thread owns a fixed block of pixels and a private int64 histogram; the
 * histograms are summed in thread order at the end. Single writer per histogram. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

#define TILE 16
#define MAXNW 255
#define PAD 512          /* bins written past nbins: base + off (<256) + nw (<256) */

static int reduce(const int64_t *priv, int nt, int64_t nbins, int64_t *out)
{
    int64_t b;
    int t;
    memset(out, 0, sizeof(int64_t) * (size_t)nbins);
    for (t = 0; t < nt; t++) {
        const int64_t *h = priv + (size_t)t * (size_t)(nbins + PAD);
        for (b = 0; b < nbins; b++) out[b] += h[b];
    }
    return 0;
}

int cs_powder_dot_run16(const uint32_t *indptr, const uint32_t *start, const uint16_t *data,
                        const uint16_t *frame, int64_t npix, int64_t nbins, int nthreads, int64_t *out)
{
    int nt = nthreads > 0 ? nthreads : 1, t;
    int64_t *priv;
    if (!indptr || !start || !data || !frame || !out || npix < 0 || nbins <= 0) return -1;
    priv = (int64_t *)calloc((size_t)nt * (size_t)(nbins + PAD), sizeof(int64_t));
    if (!priv) return -2;
#pragma omp parallel for num_threads(nt) schedule(static)
    for (t = 0; t < nt; t++) {
        int64_t *h = priv + (size_t)t * (size_t)(nbins + PAD);
        int64_t p, p0 = (int64_t)t * npix / nt, p1 = (int64_t)(t + 1) * npix / nt;
        for (p = p0; p < p1; p++) {
            uint32_t j, j0 = indptr[p], j1 = indptr[p + 1], s = start[p];
            int64_t v = (int64_t)frame[p];
            for (j = j0; j < j1; j++) h[s + (j - j0)] += (int64_t)data[j] * v;
        }
    }
    reduce(priv, nt, nbins, out);
    free(priv);
    return 0;
}

int cs_powder_dot_packed(const int32_t *tbase, const uint8_t *tnw, const uint32_t *twoff,
                         const uint8_t *toff, const uint16_t *tw, const uint16_t *frame,
                         int64_t npix, int64_t nbins, int nthreads, int64_t *out)
{
    int nt = nthreads > 0 ? nthreads : 1, t;
    int64_t ntiles, *priv;
    if (!tbase || !tnw || !twoff || !toff || !tw || !frame || !out || npix < 0 || nbins <= 0) return -1;
    ntiles = (npix + TILE - 1) / TILE;
    priv = (int64_t *)calloc((size_t)nt * (size_t)(nbins + PAD), sizeof(int64_t));
    if (!priv) return -2;
#pragma omp parallel for num_threads(nt) schedule(static)
    for (t = 0; t < nt; t++) {
        int64_t *h = priv + (size_t)t * (size_t)(nbins + PAD);
        int64_t k, k0 = (int64_t)t * ntiles / nt, k1 = (int64_t)(t + 1) * ntiles / nt;
        int32_t pb[TILE * MAXNW] __attribute__((aligned(64)));
        uint16_t vb[TILE] __attribute__((aligned(32)));
        for (k = k0; k < k1; k++) {
            const uint16_t *vp = frame + k * TILE, *w = tw + twoff[k];
            const uint8_t *o = toff + k * TILE;
            int64_t base = tbase[k], j, l, nw = tnw[k];
            if (k * TILE + TILE > npix) {               /* last tile: pad with zero pixels */
                int64_t i;
                memset(vb, 0, sizeof vb);
                for (i = 0; i < npix - k * TILE; i++) vb[i] = vp[i];
                vp = vb;
            }
#ifdef __AVX512F__
            {
                __m512i v32 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)vp));
                for (j = 0; j < nw; j++) {
                    __m512i w32 = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w + TILE * j)));
                    _mm512_store_si512((void *)(pb + TILE * j), _mm512_mullo_epi32(w32, v32));
                }
            }
#else
            for (j = 0; j < nw; j++)
                for (l = 0; l < TILE; l++) pb[TILE * j + l] = (int32_t)w[TILE * j + l] * (int32_t)vp[l];
#endif
            for (l = 0; l < TILE; l++) {
                int64_t *hl = h + base + o[l];
                for (j = 0; j < nw; j++) hl[j] += (int64_t)pb[TILE * j + l];
            }
        }
    }
    reduce(priv, nt, nbins, out);
    free(priv);
    return 0;
}
