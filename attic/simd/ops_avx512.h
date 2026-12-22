/* 8 x int64 lanes, AVX-512 F (compare into mask registers) */
#define VT __m512i
#define VL 8
#define VCNT __m128i
#define V_CNT(n) _mm_cvtsi32_si128(n)
#define V_ZERO() _mm512_setzero_si512()
#define V_SET1(x) _mm512_set1_epi64(x)
#define V_LOAD(p) _mm512_loadu_si512((const void *)(p))
#define V_STORE(p, v) _mm512_storeu_si512((void *)(p), v)
#define V_ADD(a, b) _mm512_add_epi64(a, b)
#define V_SUB(a, b) _mm512_sub_epi64(a, b)
#define V_SRL(a, c) _mm512_srl_epi64(a, c)
#define V_SLL32(a) _mm512_slli_epi64(a, 32)
#define V_MULU32(a, b) _mm512_mul_epu32(a, b)
#define V_MULS32(a, b) _mm512_mul_epi32(a, b)
#define V_LOADX32(p) _mm512_cvtepi32_epi64(_mm256_loadu_si256((const __m256i *)(p)))
#define V_GATHER32(base, idx) \
    _mm512_cvtepi32_epi64(_mm512_i64gather_epi32(V_LOAD(idx), (const void *)(base), 4))
#define V_SELGT(a, b, x, y) _mm512_mask_blend_epi64(_mm512_cmpgt_epi64_mask(a, b), y, x)
#define V_SELEQ(a, b, x, y) _mm512_mask_blend_epi64(_mm512_cmpeq_epi64_mask(a, b), y, x)
