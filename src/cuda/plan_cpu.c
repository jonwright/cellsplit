/* CPU side of the CUDA build: the plan / sparse code of src/scalar_inc (forward and back renamed cpu_*, see the
 * Makefile) plus the CS_STRIP_FAST per-angle tables for the GPU kernels. */
#include "../scalar_inc/tomo2d.c"

/* out == NULL: the largest bin count nb over the angles (> 0), or a negative error.
 * else out[a * 12 NBT + ...] (int32), NBT >= that nb, per angle:
 *   [0..2] breakpoints 1..3 of the pieces (INT32_MAX when unused), [4..7] piece starts, [8..11] M,
 *   [12 e + 4 comp + q], e = 1 .. NBT-1: c0 (comp 0, 2^W from the edge nb on), c1, c2 of piece q (as at_make in src/avx512). */
int cs_cuda_fast_tables(const int64_t *plan, int NBT, int32_t *out)
{
    P p;
    int a, e, q, c, err = load(plan, &p), nbmax = 0;
    if (err) return err;
    if (p.kind != CS_STRIP_FAST) return CS_ERR_ARG;
    if ((err = ft_make(&p)) != 0) return err;
    for (a = 0; a < p.nangle; a++) {
        const struct FTs *t = p.ft + a;
        int32_t *o;
        if (t->nb > nbmax) nbmax = t->nb;
        if (out == NULL) continue;
        o = out + (size_t)12 * NBT * a;
        memset(o, 0, sizeof(int32_t) * 12 * (size_t)NBT);
        for (q = 0; q < 3; q++) o[q] = INT32_MAX;
        for (q = 0; q < t->np; q++) {
            if (q > 0) o[q - 1] = (int32_t)t->s[q];
            o[4 + q] = (int32_t)t->s[q]; o[8 + q] = (int32_t)t->M[q];
        }
        for (e = 1; e < NBT; e++)
            for (q = 0; q < 4; q++) {
                int32_t v[3] = {(int32_t)((int64_t)1 << p.W), 0, 0};
                if (e < t->nb && q < t->np) for (c = 0; c < 3; c++) v[c] = t->tab[((size_t)q * (t->nb + 1) + e) * 3 + c];
                for (c = 0; c < 3; c++) o[12 * e + 4 * c + q] = v[c];
            }
    }
    ft_free(&p);
    return out == NULL ? nbmax : 0;
}
