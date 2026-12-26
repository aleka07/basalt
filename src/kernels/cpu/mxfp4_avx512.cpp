// src/kernels/cpu/mxfp4_avx512.cpp - MXFP4 expert rows against Q8_0 activations, several tokens at once, in 512-bit
// lanes (AVX-512 VNNI).
//
// Each pair of block_mxfp4 (64 values = 2 Q8_0 blocks) is decoded once into one 512-bit vector for all NT tokens;
// every token applies the sign mask with a masked subtraction (`_mm512_mask_sub_epi8`) and accumulates both 32-value
// blocks with one `vpdpbusd` and one `vfmadd231ps`.  Low 256 bits hold ggml's `accum1`, high 256 bits hold `accum2`,
// and the final reduction folds them with the same `hsum_float_8(accum1 + accum2)` as `ggml_vec_dot_mxfp4_q8_0`,
// so every output float is bitwise identical to ggml's single-token dot.
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "sectors/down.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>

namespace basalt::kernels::cpu {
namespace {

// E8M0 half-scales as ggml's dot decodes them (GGML_CPU_E8M0_TO_FP32_HALF). Built at compile time so no static
// constructor runs in an AVX-512 translation unit before CPUID probing.
struct E8M0HalfLut {
    float v[256];
    constexpr E8M0HalfLut() : v{} {
        for (uint32_t x = 0; x < 256; ++x) {
            const uint32_t bits = x < 2 ? (0x00200000u << x) : ((x - 1u) << 23);
            v[x] = std::bit_cast<float>(bits);
        }
    }
};
constexpr E8M0HalfLut kE8m0Lut{};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

// Pre-packed Q8_0 pair for 64 values (2 block_q8_0) per token: low 256 bits = block 2*ip, high 256 bits = 2*ip + 1.
struct alignas(64) TokPair512 {
    __m512i a;
    __m512 d;
};

TokPair512* tok_buf() {
    alignas(64) static thread_local TokPair512 buf[kMaxT * kMaxN / 64];
    return buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

inline float hsum8(__m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// One decoded pair of block_mxfp4 (64 values): sign mask, |w| bytes in [0..12], and 16-lane E8M0 half-scales.
inline void decode_pair(const block_mxfp4* x, const __m512i magnitudes, __mmask64& negative, __m512i& aw, __m512& ws) {
    const __m128i q0 = _mm_loadu_si128((const __m128i*) x[0].qs);
    const __m128i q1 = _mm_loadu_si128((const __m128i*) x[1].qs);
    const __m256i q = _mm256_inserti128_si256(_mm256_castsi128_si256(q0), q1, 1);
    // Duplicate each block, extracting its high nibbles in every other 128-bit lane: [lo0 | hi0 | lo1 | hi1].
    const __m512i q512 = _mm512_castsi256_si512(q);
    const __m512i repeated = _mm512_shuffle_i64x2(q512, q512, _MM_SHUFFLE(1, 1, 0, 0));
    const __m512i nibbles = _mm512_mask_srli_epi16(repeated, 0xff00ff00u, repeated, 4);
    const __m512i codes = _mm512_and_si512(nibbles, _mm512_set1_epi8(15));
    // Codes 8..15 are the negative half; the sign of code 8 (-0) is immaterial because its magnitude is zero.
    negative = _mm512_test_epi8_mask(nibbles, _mm512_set1_epi8(8));
    aw = _mm512_shuffle_epi8(magnitudes, codes);
    const __m256 s0 = _mm256_set1_ps(kE8m0Lut.v[x[0].e]);
    const __m256 s1 = _mm256_set1_ps(kE8m0Lut.v[x[1].e]);
    ws = _mm512_insertf32x8(_mm512_castps256_ps512(s0), s1, 1);
}

template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int npairs, TokPair512* tb) {
    for (int ip = 0; ip < npairs; ++ip) {
        for (int t = 0; t < NT; ++t) {
            TokPair512& dst = tb[(size_t) ip * NT + t];
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 0].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 1].qs);
            dst.a = _mm512_inserti64x4(_mm512_castsi256_si512(y0), y1, 1);
            const __m256 d0 = _mm256_set1_ps(h2f(y[t][2 * ip + 0].d));
            const __m256 d1 = _mm256_set1_ps(h2f(y[t][2 * ip + 1].d));
            dst.d = _mm512_insertf32x8(_mm512_castps256_ps512(d0), d1, 1);
        }
    }
}

// R rows against NT tokens: res[k][t]. R * NT <= 16 keeps every accumulator in a ZMM register (2 rows x 8 tokens, or
// 4 rows x 4 tokens: each token pair loaded once for 4 rows).  `pf` (PF): R rows to prefetch into L1 alongside, the next
// rows' pair at the same offset (its last byte, so every cache line of theirs is touched once a pair or more).
template <int R, int NT, bool PF = false>
inline void rows_dot(const block_mxfp4* const* w, int npairs, const TokPair512* tb, float (*res)[kMaxT],
                     const block_mxfp4* const* pf = nullptr) {
    static_assert(R * NT <= 16, "the accumulators fit the 32 ZMM registers with the decoded rows");
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_mxfp4);
    const __m512i magnitudes = _mm512_broadcast_i32x4(_mm_abs_epi8(values));
    const __m512i zero = _mm512_setzero_si512();
    __m512 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm512_setzero_ps();

    for (int ip = 0; ip < npairs; ++ip) {
        if constexpr (PF)
            for (int k = 0; k < R; ++k) _mm_prefetch((const char*) (pf[k] + 2 * ip) + 2 * sizeof(block_mxfp4) - 1, _MM_HINT_T0);
        __mmask64 negative[R];
        __m512i aw[R];
        __m512 ws[R];
        for (int k = 0; k < R; ++k) decode_pair(w[k] + 2 * ip, magnitudes, negative[k], aw[k], ws[k]);
        const TokPair512* tk = tb + (size_t) ip * NT;
        for (int t = 0; t < NT; ++t) {
            const __m512i a = tk[t].a;
            const __m512 d = tk[t].d;
            for (int k = 0; k < R; ++k) {
                const __m512i sa = _mm512_mask_sub_epi8(a, negative[k], zero, a);
                const __m512i p = _mm512_dpbusd_epi32(zero, aw[k], sa);
                acc[k][t] = _mm512_fmadd_ps(_mm512_mul_ps(d, ws[k]), _mm512_cvtepi32_ps(p), acc[k][t]);
            }
        }
    }
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t)
            res[k][t] = hsum8(_mm256_add_ps(_mm512_castps512_ps256(acc[k][t]), _mm512_extractf32x8_ps(acc[k][t], 1)));
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu, const void* const* act,
             float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokPair512* tb = tok_buf();
    prep_tokens<NT>(y, npairs, tb);
    float res[2][kMaxT];
    for (int r = r0; r < r1; ++r) {
        const block_mxfp4* w[2] = {(const block_mxfp4*) (blob + (size_t) r * gu_row),
                                   (const block_mxfp4*) (blob + up_off + (size_t) r * gu_row)};
        rows_dot<2, NT>(w, npairs, tb, res);
        for (int t = 0; t < NT; ++t) ff[t][r] = swiglu(glu, res[0][t], res[1][t]);
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, const void* const* act, float* const* out, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int npairs = n / (2 * QK_MXFP4);
    TokPair512* tb = tok_buf();
    prep_tokens<NT>(y, npairs, tb);
    // R rows a pass (4 for up to 4 tokens, else 2), the next pass's rows prefetched (the last pass's re-touch its own)
    constexpr int R = NT <= 4 ? 4 : 2;
    const auto row = [&](int i) { return (const block_mxfp4*) (w0 + (size_t) i * row_bytes); };
    float res[R][kMaxT];
    int r = r0;
    for (; r + R <= r1; r += R) {
        const block_mxfp4* w[R];
        const block_mxfp4* pf[R];
        for (int k = 0; k < R; ++k) {
            w[k] = row(r + k);
            pf[k] = row(r + R + k < r1 ? r + R + k : r1 - 1);
        }
        rows_dot<R, NT, true>(w, npairs, tb, res, pf);
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < R; ++k) out[t][r + k] = res[k][t];
    }
    for (; r + 2 <= r1; r += 2) {
        const block_mxfp4* w[2] = {row(r), row(r + 1)};
        rows_dot<2, NT>(w, npairs, tb, res);
        for (int t = 0; t < NT; ++t) {
            out[t][r] = res[0][t];
            out[t][r + 1] = res[1][t];
        }
    }
    if (r < r1) {
        const block_mxfp4* w[1] = {row(r)};
        rows_dot<1, NT>(w, npairs, tb, res);
        for (int t = 0; t < NT; ++t) out[t][r] = res[0][t];
    }
}

// ---- sparse W_down over the column-major layout (mxfp4_permute_down_colmajor) ----
// A W_down [n_embd][n_ff] in groups of 32 columns, each n_embd * 17 bytes: the n_embd rows' E8M0 scales of the group's
// block, then its 32 columns of n_embd / 2 bytes. In column j, byte ch * 32 + k holds the 4-bit code of row ch * 64 + k
// (low nibble) and of row ch * 64 + 32 + k (high). A token's ReLU2 hidden values are mostly exact zeros, so the product
// reads only the columns some token in the batch needs, in FP32 (the h values are not quantized). A NaN h counts as
// nonzero, so it reaches the outputs as it would in the dense rows.
constexpr int kMaxGroups = kMaxN / 32;
static_assert(kMaxGroups == Mxfp4SparsePlan::kMaxGroups);

// Doubled E2M1 table in FP32 for direct VPERMPS nibble decoding (VPERMPS uses bits [3:0] of each 32-bit index, so low
// nibbles need no masking). Built at compile time so no static constructor runs in this AVX-512 translation unit.
alignas(64) constexpr float kMxfp4ValuesF32[16] = {
    0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f, 0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f,
};

inline __m512 decode_e8m0_half_16(const uint8_t* p) {
    const __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) p));
    const __m512i normal = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
    const __mmask16 sub_m = _mm512_cmplt_epu32_mask(e, _mm512_set1_epi32(2));
    const __m512i sub = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), e);
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(normal, sub_m, sub));
}

template <int NT>
inline void build_sparse_plan(const float* const* ff, int n_groups, Mxfp4SparsePlan& plan) {
    const __m512 z = _mm512_setzero_ps();
    int n_active = 0;
    for (int cg = 0; cg < n_groups; ++cg) {
        uint32_t mask = 0;
        for (int t = 0; t < NT; ++t) {
            const float* fp = ff[t] + cg * 32;
            const uint32_t m0 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp), z, _CMP_NEQ_UQ);
            const uint32_t m1 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp + 16), z, _CMP_NEQ_UQ);
            mask |= m0 | (m1 << 16);
        }
        if (mask != 0) {
            plan.masks[n_active] = mask;
            plan.active_cg[n_active] = (uint16_t) cg;
            ++n_active;
        }
    }
    plan.n_active = n_active;
}

template <int ROWS>
inline void prefetch_sparse_group(const uint8_t* w, int n_embd, size_t group_bytes, size_t col_stride, int r_base,
                                  size_t ch0_byte, const Mxfp4SparsePlan& plan, int idx) {
    const uint8_t* pg = w + (size_t) plan.active_cg[idx] * group_bytes;
    _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
    if constexpr (ROWS == 128) _mm_prefetch((const char*) (pg + (size_t) r_base + 64), _MM_HINT_T0);
    const uint8_t* pcols = pg + (size_t) n_embd + ch0_byte;
    uint32_t pm = plan.masks[idx];
    while (pm) {
        const int pj = std::countr_zero(pm);
        pm &= pm - 1;
        _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
    }
}

// 128-row single-pass sparse down for NT == 1..2:
// - Direct VPERMPS FP32 nibble decoding via fused vpmovzxbd loads (zero STLF stalls, zero extract/cvtepi8 chains).
// - Explicit scalar/fixed-chunk accumulators keep all ZMM state in registers without spills (NT=1: 16 ZMMs for
//   acc+g; NT=2: 16 ZMMs for g0..g7 across 2 tokens, acc in L1).
template <int NT>
void sparse_down_128(const uint8_t* w, int n_embd, const float* const* ff, float* const* out, int r0, int r1,
                     const Mxfp4SparsePlan& plan) {
    static_assert(NT == 1 || NT == 2);
    constexpr int kPfAhead = 3;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m512 lut = _mm512_load_ps(kMxfp4ValuesF32);
    const __m512 z = _mm512_setzero_ps();
    const int n_active = plan.n_active;

    for (int r_base = r0; r_base < r1; r_base += 128) {
        const size_t ch0_byte = (size_t) (r_base >> 6) * 32u;
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi)
            prefetch_sparse_group<128>(w, n_embd, group_bytes, col_stride, r_base, ch0_byte, plan, pi);

        if constexpr (NT == 1) {
            __m512 acc0 = z, acc1 = z, acc2 = z, acc3 = z;
            __m512 acc4 = z, acc5 = z, acc6 = z, acc7 = z;
            const float* f0 = ff[0];

            for (int ai = 0; ai < n_active; ++ai) {
                if (ai + kPfAhead < n_active)
                    prefetch_sparse_group<128>(w, n_embd, group_bytes, col_stride, r_base, ch0_byte, plan,
                                               ai + kPfAhead);
                const int cg = plan.active_cg[ai];
                uint32_t mask = plan.masks[ai];
                const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
                const uint8_t* cols = g_ptr + (size_t) n_embd + ch0_byte;
                const float* fp = f0 + cg * 32;
                __m512 g0 = z, g1 = z, g2 = z, g3 = z;
                __m512 g4 = z, g5 = z, g6 = z, g7 = z;

                while (mask) {
                    const int j = std::countr_zero(mask);
                    mask &= mask - 1;
                    const uint8_t* cp = cols + (size_t) j * col_stride;
                    const __m512 a = _mm512_set1_ps(fp[j]);

                    const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) cp));
                    g0 = _mm512_fmadd_ps(_mm512_permutexvar_ps(b0, lut), a, g0);
                    g2 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b0, 4), lut), a, g2);

                    const __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (cp + 16)));
                    g1 = _mm512_fmadd_ps(_mm512_permutexvar_ps(b1, lut), a, g1);
                    g3 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b1, 4), lut), a, g3);

                    const __m512i b2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (cp + 32)));
                    g4 = _mm512_fmadd_ps(_mm512_permutexvar_ps(b2, lut), a, g4);
                    g6 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b2, 4), lut), a, g6);

                    const __m512i b3 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (cp + 48)));
                    g5 = _mm512_fmadd_ps(_mm512_permutexvar_ps(b3, lut), a, g5);
                    g7 = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(b3, 4), lut), a, g7);
                }

                const uint8_t* sc = g_ptr + (size_t) r_base;
                acc0 = _mm512_fmadd_ps(g0, decode_e8m0_half_16(sc), acc0);
                acc1 = _mm512_fmadd_ps(g1, decode_e8m0_half_16(sc + 16), acc1);
                acc2 = _mm512_fmadd_ps(g2, decode_e8m0_half_16(sc + 32), acc2);
                acc3 = _mm512_fmadd_ps(g3, decode_e8m0_half_16(sc + 48), acc3);
                acc4 = _mm512_fmadd_ps(g4, decode_e8m0_half_16(sc + 64), acc4);
                acc5 = _mm512_fmadd_ps(g5, decode_e8m0_half_16(sc + 80), acc5);
                acc6 = _mm512_fmadd_ps(g6, decode_e8m0_half_16(sc + 96), acc6);
                acc7 = _mm512_fmadd_ps(g7, decode_e8m0_half_16(sc + 112), acc7);
            }

            float* dst = out[0] + r_base;
            _mm512_storeu_ps(dst, acc0);
            _mm512_storeu_ps(dst + 16, acc1);
            _mm512_storeu_ps(dst + 32, acc2);
            _mm512_storeu_ps(dst + 48, acc3);
            _mm512_storeu_ps(dst + 64, acc4);
            _mm512_storeu_ps(dst + 80, acc5);
            _mm512_storeu_ps(dst + 96, acc6);
            _mm512_storeu_ps(dst + 112, acc7);
        } else {
            alignas(64) float acc[2][128];
            for (int t = 0; t < 2; ++t)
                for (int k = 0; k < 8; ++k) _mm512_store_ps(acc[t] + 16 * k, z);
            const float* f0 = ff[0];
            const float* f1 = ff[1];

            for (int ai = 0; ai < n_active; ++ai) {
                if (ai + kPfAhead < n_active)
                    prefetch_sparse_group<128>(w, n_embd, group_bytes, col_stride, r_base, ch0_byte, plan,
                                               ai + kPfAhead);
                const int cg = plan.active_cg[ai];
                uint32_t mask = plan.masks[ai];
                const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
                const uint8_t* cols = g_ptr + (size_t) n_embd + ch0_byte;
                const float* fp0 = f0 + cg * 32;
                const float* fp1 = f1 + cg * 32;
                __m512 g00 = z, g01 = z, g02 = z, g03 = z, g04 = z, g05 = z, g06 = z, g07 = z;
                __m512 g10 = z, g11 = z, g12 = z, g13 = z, g14 = z, g15 = z, g16 = z, g17 = z;

                while (mask) {
                    const int j = std::countr_zero(mask);
                    mask &= mask - 1;
                    const uint8_t* cp = cols + (size_t) j * col_stride;
                    const __m512 a0 = _mm512_set1_ps(fp0[j]);
                    const __m512 a1 = _mm512_set1_ps(fp1[j]);

                    const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) cp));
                    const __m512 w0l = _mm512_permutexvar_ps(b0, lut);
                    const __m512 w0h = _mm512_permutexvar_ps(_mm512_srli_epi32(b0, 4), lut);
                    g00 = _mm512_fmadd_ps(w0l, a0, g00);
                    g10 = _mm512_fmadd_ps(w0l, a1, g10);
                    g02 = _mm512_fmadd_ps(w0h, a0, g02);
                    g12 = _mm512_fmadd_ps(w0h, a1, g12);

                    const __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (cp + 16)));
                    const __m512 w1l = _mm512_permutexvar_ps(b1, lut);
                    const __m512 w1h = _mm512_permutexvar_ps(_mm512_srli_epi32(b1, 4), lut);
                    g01 = _mm512_fmadd_ps(w1l, a0, g01);
                    g11 = _mm512_fmadd_ps(w1l, a1, g11);
                    g03 = _mm512_fmadd_ps(w1h, a0, g03);
                    g13 = _mm512_fmadd_ps(w1h, a1, g13);

                    const __m512i b2 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (cp + 32)));
                    const __m512 w2l = _mm512_permutexvar_ps(b2, lut);
                    const __m512 w2h = _mm512_permutexvar_ps(_mm512_srli_epi32(b2, 4), lut);
                    g04 = _mm512_fmadd_ps(w2l, a0, g04);
                    g14 = _mm512_fmadd_ps(w2l, a1, g14);
                    g06 = _mm512_fmadd_ps(w2h, a0, g06);
                    g16 = _mm512_fmadd_ps(w2h, a1, g16);

                    const __m512i b3 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (cp + 48)));
                    const __m512 w3l = _mm512_permutexvar_ps(b3, lut);
                    const __m512 w3h = _mm512_permutexvar_ps(_mm512_srli_epi32(b3, 4), lut);
                    g05 = _mm512_fmadd_ps(w3l, a0, g05);
                    g15 = _mm512_fmadd_ps(w3l, a1, g15);
                    g07 = _mm512_fmadd_ps(w3h, a0, g07);
                    g17 = _mm512_fmadd_ps(w3h, a1, g17);
                }

                const uint8_t* sc = g_ptr + (size_t) r_base;
                const __m512 s0 = decode_e8m0_half_16(sc);
                const __m512 s1 = decode_e8m0_half_16(sc + 16);
                const __m512 s2 = decode_e8m0_half_16(sc + 32);
                const __m512 s3 = decode_e8m0_half_16(sc + 48);
                const __m512 s4 = decode_e8m0_half_16(sc + 64);
                const __m512 s5 = decode_e8m0_half_16(sc + 80);
                const __m512 s6 = decode_e8m0_half_16(sc + 96);
                const __m512 s7 = decode_e8m0_half_16(sc + 112);
                _mm512_store_ps(acc[0], _mm512_fmadd_ps(g00, s0, _mm512_load_ps(acc[0])));
                _mm512_store_ps(acc[1], _mm512_fmadd_ps(g10, s0, _mm512_load_ps(acc[1])));
                _mm512_store_ps(acc[0] + 16, _mm512_fmadd_ps(g01, s1, _mm512_load_ps(acc[0] + 16)));
                _mm512_store_ps(acc[1] + 16, _mm512_fmadd_ps(g11, s1, _mm512_load_ps(acc[1] + 16)));
                _mm512_store_ps(acc[0] + 32, _mm512_fmadd_ps(g02, s2, _mm512_load_ps(acc[0] + 32)));
                _mm512_store_ps(acc[1] + 32, _mm512_fmadd_ps(g12, s2, _mm512_load_ps(acc[1] + 32)));
                _mm512_store_ps(acc[0] + 48, _mm512_fmadd_ps(g03, s3, _mm512_load_ps(acc[0] + 48)));
                _mm512_store_ps(acc[1] + 48, _mm512_fmadd_ps(g13, s3, _mm512_load_ps(acc[1] + 48)));
                _mm512_store_ps(acc[0] + 64, _mm512_fmadd_ps(g04, s4, _mm512_load_ps(acc[0] + 64)));
                _mm512_store_ps(acc[1] + 64, _mm512_fmadd_ps(g14, s4, _mm512_load_ps(acc[1] + 64)));
                _mm512_store_ps(acc[0] + 80, _mm512_fmadd_ps(g05, s5, _mm512_load_ps(acc[0] + 80)));
                _mm512_store_ps(acc[1] + 80, _mm512_fmadd_ps(g15, s5, _mm512_load_ps(acc[1] + 80)));
                _mm512_store_ps(acc[0] + 96, _mm512_fmadd_ps(g06, s6, _mm512_load_ps(acc[0] + 96)));
                _mm512_store_ps(acc[1] + 96, _mm512_fmadd_ps(g16, s6, _mm512_load_ps(acc[1] + 96)));
                _mm512_store_ps(acc[0] + 112, _mm512_fmadd_ps(g07, s7, _mm512_load_ps(acc[0] + 112)));
                _mm512_store_ps(acc[1] + 112, _mm512_fmadd_ps(g17, s7, _mm512_load_ps(acc[1] + 112)));
            }

            for (int t = 0; t < 2; ++t) {
                float* dst = out[t] + r_base;
                for (int k = 0; k < 8; ++k) _mm512_storeu_ps(dst + 16 * k, _mm512_load_ps(acc[t] + 16 * k));
            }
        }
    }
}

// 64-row sparse down for NT = 1..6: g0..g3[NT] <= 24 ZMMs live in registers with zero spills; acc[NT][64] in L1.
template <int NT>
void sparse_down_64(const uint8_t* w, int n_embd, const float* const* ff, float* const* out, int r0, int r1,
                    const Mxfp4SparsePlan& plan) {
    static_assert(NT >= 1 && NT <= 6);
    constexpr int kPfAhead = 2;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m512 lut = _mm512_load_ps(kMxfp4ValuesF32);
    const __m512 z = _mm512_setzero_ps();
    const int n_active = plan.n_active;

    for (int r_base = r0; r_base < r1; r_base += 64) {
        const size_t ch0_byte = (size_t) (r_base >> 6) * 32u;
        alignas(64) float acc[NT][64];
        for (int t = 0; t < NT; ++t) {
            _mm512_store_ps(acc[t], z);
            _mm512_store_ps(acc[t] + 16, z);
            _mm512_store_ps(acc[t] + 32, z);
            _mm512_store_ps(acc[t] + 48, z);
        }
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi)
            prefetch_sparse_group<64>(w, n_embd, group_bytes, col_stride, r_base, ch0_byte, plan, pi);

        for (int ai = 0; ai < n_active; ++ai) {
            if (ai + kPfAhead < n_active)
                prefetch_sparse_group<64>(w, n_embd, group_bytes, col_stride, r_base, ch0_byte, plan, ai + kPfAhead);
            const int cg = plan.active_cg[ai];
            uint32_t mask = plan.masks[ai];
            const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
            const uint8_t* cols = g_ptr + (size_t) n_embd + ch0_byte;
            const float* fp[NT];
            for (int t = 0; t < NT; ++t) fp[t] = ff[t] + cg * 32;
            __m512 g0[NT], g1[NT], g2[NT], g3[NT];
            for (int t = 0; t < NT; ++t) g0[t] = g1[t] = g2[t] = g3[t] = z;

            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const uint8_t* cp = cols + (size_t) j * col_stride;

                const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) cp));
                const __m512 w0l = _mm512_permutexvar_ps(b0, lut);
                const __m512 w0h = _mm512_permutexvar_ps(_mm512_srli_epi32(b0, 4), lut);

                const __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (cp + 16)));
                const __m512 w1l = _mm512_permutexvar_ps(b1, lut);
                const __m512 w1h = _mm512_permutexvar_ps(_mm512_srli_epi32(b1, 4), lut);

                for (int t = 0; t < NT; ++t) {
                    const __m512 a = _mm512_set1_ps(fp[t][j]);
                    g0[t] = _mm512_fmadd_ps(w0l, a, g0[t]);
                    g2[t] = _mm512_fmadd_ps(w0h, a, g2[t]);
                    g1[t] = _mm512_fmadd_ps(w1l, a, g1[t]);
                    g3[t] = _mm512_fmadd_ps(w1h, a, g3[t]);
                }
            }

            const uint8_t* sc = g_ptr + (size_t) r_base;
            const __m512 s0 = decode_e8m0_half_16(sc);
            const __m512 s1 = decode_e8m0_half_16(sc + 16);
            const __m512 s2 = decode_e8m0_half_16(sc + 32);
            const __m512 s3 = decode_e8m0_half_16(sc + 48);
            for (int t = 0; t < NT; ++t) {
                _mm512_store_ps(acc[t], _mm512_fmadd_ps(g0[t], s0, _mm512_load_ps(acc[t])));
                _mm512_store_ps(acc[t] + 16, _mm512_fmadd_ps(g1[t], s1, _mm512_load_ps(acc[t] + 16)));
                _mm512_store_ps(acc[t] + 32, _mm512_fmadd_ps(g2[t], s2, _mm512_load_ps(acc[t] + 32)));
                _mm512_store_ps(acc[t] + 48, _mm512_fmadd_ps(g3[t], s3, _mm512_load_ps(acc[t] + 48)));
            }
        }

        for (int t = 0; t < NT; ++t) {
            float* dst = out[t] + r_base;
            _mm512_storeu_ps(dst, _mm512_load_ps(acc[t]));
            _mm512_storeu_ps(dst + 16, _mm512_load_ps(acc[t] + 16));
            _mm512_storeu_ps(dst + 32, _mm512_load_ps(acc[t] + 32));
            _mm512_storeu_ps(dst + 48, _mm512_load_ps(acc[t] + 48));
        }
    }
}

// 32-row sub-pass helper for NT = 7..8: g0[NT], g1[NT] <= 16 ZMMs live in registers with zero spills.
template <int NT, int HALF>
void sparse_down_64_half(const uint8_t* w, int n_embd, const float* const* ff, float* const* out, int r_base,
                         const Mxfp4SparsePlan& plan) {
    static_assert(HALF == 0 || HALF == 1);
    constexpr int kPfAhead = 2;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const size_t ch0_byte = (size_t) (r_base >> 6) * 32u;
    const __m512 lut = _mm512_load_ps(kMxfp4ValuesF32);
    const __m512 z = _mm512_setzero_ps();
    const int n_active = plan.n_active;

    alignas(64) float acc[NT][32];
    for (int t = 0; t < NT; ++t) {
        _mm512_store_ps(acc[t], z);
        _mm512_store_ps(acc[t] + 16, z);
    }
    if constexpr (HALF == 0) {
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi)
            prefetch_sparse_group<64>(w, n_embd, group_bytes, col_stride, r_base, ch0_byte, plan, pi);
    }

    for (int ai = 0; ai < n_active; ++ai) {
        if constexpr (HALF == 0) {
            if (ai + kPfAhead < n_active)
                prefetch_sparse_group<64>(w, n_embd, group_bytes, col_stride, r_base, ch0_byte, plan, ai + kPfAhead);
        }
        const int cg = plan.active_cg[ai];
        uint32_t mask = plan.masks[ai];
        const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
        const uint8_t* cols = g_ptr + (size_t) n_embd + ch0_byte + (size_t) (16 * HALF);
        const float* fp[NT];
        for (int t = 0; t < NT; ++t) fp[t] = ff[t] + cg * 32;
        __m512 g0[NT], g1[NT];
        for (int t = 0; t < NT; ++t) g0[t] = g1[t] = z;

        while (mask) {
            const int j = std::countr_zero(mask);
            mask &= mask - 1;
            const __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (cols + (size_t) j * col_stride)));
            const __m512 wlo = _mm512_permutexvar_ps(b, lut);
            const __m512 whi = _mm512_permutexvar_ps(_mm512_srli_epi32(b, 4), lut);
            for (int t = 0; t < NT; ++t) {
                const __m512 a = _mm512_set1_ps(fp[t][j]);
                g0[t] = _mm512_fmadd_ps(wlo, a, g0[t]);
                g1[t] = _mm512_fmadd_ps(whi, a, g1[t]);
            }
        }

        const uint8_t* sc = g_ptr + (size_t) r_base;
        const __m512 s0 = decode_e8m0_half_16(sc + 16 * HALF);
        const __m512 s1 = decode_e8m0_half_16(sc + 16 * (HALF + 2));
        for (int t = 0; t < NT; ++t) {
            _mm512_store_ps(acc[t], _mm512_fmadd_ps(g0[t], s0, _mm512_load_ps(acc[t])));
            _mm512_store_ps(acc[t] + 16, _mm512_fmadd_ps(g1[t], s1, _mm512_load_ps(acc[t] + 16)));
        }
    }

    for (int t = 0; t < NT; ++t) {
        float* dst = out[t] + r_base;
        _mm512_storeu_ps(dst + 16 * HALF, _mm512_load_ps(acc[t]));
        _mm512_storeu_ps(dst + 16 * (HALF + 2), _mm512_load_ps(acc[t] + 16));
    }
}

template <int NT>
void sparse_down_64_wide(const uint8_t* w, int n_embd, const float* const* ff, float* const* out, int r0, int r1,
                         const Mxfp4SparsePlan& plan) {
    for (int r_base = r0; r_base < r1; r_base += 64) {
        sparse_down_64_half<NT, 0>(w, n_embd, ff, out, r_base, plan);
        sparse_down_64_half<NT, 1>(w, n_embd, ff, out, r_base, plan);
    }
}

void dispatch_sparse_down(const uint8_t* w, int n_embd, const float* const* ff, int k, float* const* out, int r0, int r1,
                          bool align128, const Mxfp4SparsePlan& plan) {
    if (align128 && k == 1) {
        sparse_down_128<1>(w, n_embd, ff, out, r0, r1, plan);
        return;
    }
    if (align128 && k == 2) {
        sparse_down_128<2>(w, n_embd, ff, out, r0, r1, plan);
        return;
    }
    switch (k) {
        case 1: sparse_down_64<1>(w, n_embd, ff, out, r0, r1, plan); break;
        case 2: sparse_down_64<2>(w, n_embd, ff, out, r0, r1, plan); break;
        case 3: sparse_down_64<3>(w, n_embd, ff, out, r0, r1, plan); break;
        case 4: sparse_down_64<4>(w, n_embd, ff, out, r0, r1, plan); break;
        case 5: sparse_down_64<5>(w, n_embd, ff, out, r0, r1, plan); break;
        case 6: sparse_down_64<6>(w, n_embd, ff, out, r0, r1, plan); break;
        case 7: sparse_down_64_wide<7>(w, n_embd, ff, out, r0, r1, plan); break;
        default: sparse_down_64_wide<8>(w, n_embd, ff, out, r0, r1, plan); break;
    }
}

}  // namespace

bool mxfp4_512_fits(int n_embd, int n_ff) noexcept {
    return n_embd > 0 && n_ff > 0 && n_embd % (2 * QK_MXFP4) == 0 && n_ff % (2 * QK_MXFP4) == 0 && n_embd <= kMaxN &&
           n_ff <= kMaxN;
}

void mxfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
            default: gu_rows<8>(blob, gu_row, up_off, n, glu, a, o, r0, r1); break;
        }
    }
}

void mxfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                         int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, a, o, r0, r1); break;
            default: down_rows<8>(w, row_bytes, n, a, o, r0, r1); break;
        }
    }
}

void mxfp4_512_sparse_down_plan(const float* const* ff, int nt, int n_ff, Mxfp4SparsePlan& plan) {
    if (nt <= 0 || n_ff <= 0) {
        plan.n_active = 0;
        return;
    }
    const int n_groups = n_ff / 32;
    switch (nt) {
        case 1: build_sparse_plan<1>(ff, n_groups, plan); break;
        case 2: build_sparse_plan<2>(ff, n_groups, plan); break;
        case 3: build_sparse_plan<3>(ff, n_groups, plan); break;
        case 4: build_sparse_plan<4>(ff, n_groups, plan); break;
        case 5: build_sparse_plan<5>(ff, n_groups, plan); break;
        case 6: build_sparse_plan<6>(ff, n_groups, plan); break;
        case 7: build_sparse_plan<7>(ff, n_groups, plan); break;
        case 8: build_sparse_plan<8>(ff, n_groups, plan); break;
        default: {
            const __m512 z = _mm512_setzero_ps();
            int n_active = 0;
            for (int cg = 0; cg < n_groups; ++cg) {
                uint32_t mask = 0;
                for (int t = 0; t < nt; ++t) {
                    const float* fp = ff[t] + cg * 32;
                    const uint32_t m0 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp), z, _CMP_NEQ_UQ);
                    const uint32_t m1 = (uint32_t) _mm512_cmp_ps_mask(_mm512_loadu_ps(fp + 16), z, _CMP_NEQ_UQ);
                    mask |= m0 | (m1 << 16);
                }
                if (mask != 0) {
                    plan.masks[n_active] = mask;
                    plan.active_cg[n_active] = (uint16_t) cg;
                    ++n_active;
                }
            }
            plan.n_active = n_active;
            break;
        }
    }
}

void mxfp4_512_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1, const Mxfp4SparsePlan* plan) {
    if (nt <= 0 || r0 >= r1) return;
    const bool align128 = ((r1 - r0) % 128) == 0 && (r0 % 128) == 0;
    const bool use_plan = plan != nullptr && nt <= kMaxT;
    Mxfp4SparsePlan local_plan;
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const float* const* f = ff + t0;
        float* const* o = out + t0;
        const Mxfp4SparsePlan* active_plan = use_plan ? plan : &local_plan;
        if (!use_plan) mxfp4_512_sparse_down_plan(f, k, n_ff, local_plan);
        dispatch_sparse_down(w_colmajor, n_embd, f, k, o, r0, r1, align128, *active_plan);
    }
}

}  // namespace basalt::kernels::cpu
