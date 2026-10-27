/* 2 x int64 lanes, SSE4.1. No 64-bit compare (SSE4.2) or arithmetic shift:
 * compare by the sign of the difference (all operands here are below 2^62). */
#define VT __m128i
#define VL 2
#define VCNT __m128i
#define V_CNT(n) _mm_cvtsi32_si128(n)
#define V_ZERO() _mm_setzero_si128()
#define V_SET1(x) _mm_set1_epi64x(x)
#define V_LOAD(p) _mm_loadu_si128((const __m128i *)(p))
#define V_STORE(p, v) _mm_storeu_si128((__m128i *)(p), v)
#define V_ADD(a, b) _mm_add_epi64(a, b)
#define V_SUB(a, b) _mm_sub_epi64(a, b)
#define V_SRL(a, c) _mm_srl_epi64(a, c)
#define V_SLL32(a) _mm_slli_epi64(a, 32)
#define V_MULU32(a, b) _mm_mul_epu32(a, b)
#define V_MULS32(a, b) _mm_mul_epi32(a, b)
#define V_LOADX32(p) _mm_cvtepi32_epi64(_mm_loadl_epi64((const __m128i *)(p)))
#define V_GATHER32(base, idx) _mm_set_epi64x((int64_t)(base)[(idx)[1]], (int64_t)(base)[(idx)[0]])
/* a > b ? x : y */
static inline __m128i v_selgt(__m128i a, __m128i b, __m128i x, __m128i y)
{
    __m128i d = _mm_sub_epi64(b, a);
    __m128i m = _mm_shuffle_epi32(_mm_srai_epi32(d, 31), _MM_SHUFFLE(3, 3, 1, 1));
    return _mm_blendv_epi8(y, x, m);
}
#define V_SELGT(a, b, x, y) v_selgt(a, b, x, y)
#define V_SELEQ(a, b, x, y) _mm_blendv_epi8(y, x, _mm_cmpeq_epi64(a, b))
