/* libcellsplit.so: one CPU library, forward / back chosen at run time.
 * Everything else (plans, sparse export, lost, sizes) is the portable code of
 * src/scalar_inc, included here with its operators renamed cs_scalar_*.
 * src/avx2 and src/avx512 are separate objects with their own compiler flags
 * (isa_names.h), present when CS_HAVE_X86 is defined. No state: the choice is
 * made at each call from the CPU and CELLSPLIT_ISA. */
#define cs_tomo2d_forward cs_scalar_forward
#define cs_tomo2d_back cs_scalar_back
#define cs_tomo2d_forward_masked cs_scalar_forward_masked
#define cs_tomo2d_back_masked cs_scalar_back_masked
#include "../scalar_inc/tomo2d.c"
#undef cs_tomo2d_forward
#undef cs_tomo2d_back
#undef cs_tomo2d_forward_masked
#undef cs_tomo2d_back_masked

#define OPS(prefix) \
    int prefix##forward(const int64_t *, const int32_t *, int64_t *, int); \
    int prefix##back(const int64_t *, const int32_t *, int64_t *, int); \
    int prefix##forward_masked(const int64_t *, const int32_t *, const uint8_t *, const uint8_t *, int64_t *, int); \
    int prefix##back_masked(const int64_t *, const int32_t *, const uint8_t *, const uint8_t *, int64_t *, int);

int cs_tomo2d_forward(const int64_t *plan, const int32_t *x, int64_t *y, int nthreads);
int cs_tomo2d_back(const int64_t *plan, const int32_t *y, int64_t *x, int nthreads);
int cs_tomo2d_forward_masked(const int64_t *plan, const int32_t *x, const uint8_t *vmask,
                             const uint8_t *dmask, int64_t *y, int nthreads);
int cs_tomo2d_back_masked(const int64_t *plan, const int32_t *y, const uint8_t *vmask,
                          const uint8_t *dmask, int64_t *x, int nthreads);

#ifdef CS_HAVE_X86
OPS(cs_avx2_)
OPS(cs_avx512_)
#define CALL(isa, op, args) \
    ((isa) == CS_ISA_AVX512 ? cs_avx512_##op args : (isa) == CS_ISA_AVX2 ? cs_avx2_##op args : cs_scalar_##op args)

static int cpu_best(void)
{
    __builtin_cpu_init();       /* also checks that the OS saves the wide registers */
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
        __builtin_cpu_supports("avx512vnni")) return CS_ISA_AVX512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return CS_ISA_AVX2;
    return CS_ISA_SCALAR;
}
#else
#define CALL(isa, op, args) cs_scalar_##op args
static int cpu_best(void) { return CS_ISA_SCALAR; }
#endif

int cs_version(void) { return CS_VERSION; }

int cs_isa(void)
{
    const char *e = getenv("CELLSPLIT_ISA");
    int best = cpu_best(), want;
    if (e == NULL || e[0] == 0) return best;
    if (strcmp(e, "scalar") == 0) want = CS_ISA_SCALAR;
    else if (strcmp(e, "avx2") == 0) want = CS_ISA_AVX2;
    else if (strcmp(e, "avx512") == 0) want = CS_ISA_AVX512;
    else return CS_ERR_ARG;
    return want <= best ? want : CS_ERR_UNSUPPORTED;
}

int cs_tomo2d_forward(const int64_t *plan, const int32_t *x, int64_t *y, int nthreads)
{
    int isa = cs_isa();
    if (isa < 0) return isa;
    return CALL(isa, forward, (plan, x, y, nthreads));
}

int cs_tomo2d_back(const int64_t *plan, const int32_t *y, int64_t *x, int nthreads)
{
    int isa = cs_isa();
    if (isa < 0) return isa;
    return CALL(isa, back, (plan, y, x, nthreads));
}

int cs_tomo2d_forward_masked(const int64_t *plan, const int32_t *x, const uint8_t *vmask,
                             const uint8_t *dmask, int64_t *y, int nthreads)
{
    int isa = cs_isa();
    if (isa < 0) return isa;
    return CALL(isa, forward_masked, (plan, x, vmask, dmask, y, nthreads));
}

int cs_tomo2d_back_masked(const int64_t *plan, const int32_t *y, const uint8_t *vmask,
                          const uint8_t *dmask, int64_t *x, int nthreads)
{
    int isa = cs_isa();
    if (isa < 0) return isa;
    return CALL(isa, back_masked, (plan, y, vmask, dmask, x, nthreads));
}
