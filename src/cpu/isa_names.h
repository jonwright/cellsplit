/* Force-included (-include) when src/avx2 or src/avx512 is compiled into
 * libcellsplit.so with -DCS_ISA_PREFIX=cs_avx2_ (cs_avx512_): each of them
 * includes all of src/scalar_inc/tomo2d.c, so every public name gets the
 * prefix. src/cpu/isa_ops.h then names the four operators. */
#ifndef CELLSPLIT_ISA_NAMES_H
#define CELLSPLIT_ISA_NAMES_H
#define CS_CAT2(a, b) a##b
#define CS_CAT(a, b) CS_CAT2(a, b)
#define CS_N(x) CS_CAT(CS_ISA_PREFIX, x)

#define cs_tomo2d_plan_len CS_N(plan_len)
#define cs_tomo2d_plan_grid CS_N(plan_grid)
#define cs_tomo2d_plan_frames CS_N(plan_frames)
#define cs_tomo2d_plan_frames_q CS_N(plan_frames_q)
#define cs_tomo2d_shape CS_N(shape)
#define cs_tomo2d_bounds CS_N(bounds)
#define cs_tomo2d_lost CS_N(lost)
#define cs_tomo2d_nnz CS_N(nnz)
#define cs_tomo2d_csr CS_N(csr)
#define cs_tomo2d_csc CS_N(csc)
#define cs_tomo2d_sizes CS_N(sizes)
#define cs_sc_forward CS_N(sc_forward)
#define cs_sc_back CS_N(sc_back)
#define cs_sc_forward_masked CS_N(sc_forward_masked)
#define cs_sc_back_masked CS_N(sc_back_masked)
#endif
