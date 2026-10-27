/* 4 x int64 lanes, AVX2 (has 64-bit compare, no 64-bit multiply) */
#define VT __m256i
#define VL 4
#define VCNT __m128i
#define V_CNT(n) _mm_cvtsi32_si128(n)
#define V_ZERO() _mm256_setzero_si256()
#define V_SET1(x) _mm256_set1_epi64x(x)
#define V_LOAD(p) _mm256_loadu_si256((const __m256i *)(p))
#define V_STORE(p, v) _mm256_storeu_si256((__m256i *)(p), v)
#define V_ADD(a, b) _mm256_add_epi64(a, b)
#define V_SUB(a, b) _mm256_sub_epi64(a, b)
#define V_SRL(a, c) _mm256_srl_epi64(a, c)
#define V_SLL32(a) _mm256_slli_epi64(a, 32)
#define V_MULU32(a, b) _mm256_mul_epu32(a, b)
#define V_MULS32(a, b) _mm256_mul_epi32(a, b)
#define V_LOADX32(p) _mm256_cvtepi32_epi64(_mm_loadu_si128((const __m128i *)(p)))
#define V_GATHER32(base, idx) \
    _mm256_cvtepi32_epi64(_mm256_i64gather_epi32((const int *)(base), V_LOAD(idx), 4))
#define V_SELGT(a, b, x, y) _mm256_blendv_epi8(y, x, _mm256_cmpgt_epi64(a, b))
#define V_SELEQ(a, b, x, y) _mm256_blendv_epi8(y, x, _mm256_cmpeq_epi64(a, b))
