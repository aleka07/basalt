// src/kernels/cpu/nvfp4_avx512.cpp - NVFP4 expert rows against Q8_0 activations, several tokens at once.
//
// Each NVFP4 block (64 weights = 2 Q8_0 blocks) is decoded once into unsigned biased bytes (kvalues_fp4 + 12 in
// [0..24]) and UE4M3 scales in one 512-bit vector for all NT tokens. Each token precomputes
// `seed = -12 * four-wise byte sums of a`, so every (row, token) pair needs only one `vpdpbusd(seed, wu, a)` and one
// `vfmadd231ps` without sign-mask flips. Keeping each token's two Q8_0 scales in a compact pair outside the 128-byte
// activation block keeps the token buffer inside L1D across 8 tokens, and decoding the active rows before stepping
// through tokens keeps only one token's activations live at a time so every accumulator stays in a ZMM register. Per
// token and row the lane order, per-lane fp32 products d_y * scale, fused accumulation across blocks and final
// reduction match ggml_vec_dot_nvfp4_q8_0, so results are bitwise equal for all valid Q8_0 activations (bytes in
// [-127, 127]).
#include "basalt/kernels/cpu/nvfp4_avx512.hpp"
#include "basalt/kernels/cpu/swiglu.hpp"
#include "basalt/platform/compiler.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include <immintrin.h>

#include <bit>
#include <cmath>
#include <cstring>
#include <utility>

namespace basalt::kernels::cpu {
namespace {

// UE4M3 scale as ggml's dot decodes it (nvfp4_scale in ggml_cpu_dots.c), one entry per 7-bit code. Built at compile
// time: this file is compiled for AVX-512, and a static constructor here would run before the CPU is checked.
struct ScaleLut {
    float v[128];
    constexpr ScaleLut() : v{} {
        for (uint32_t x = 0; x < 128; ++x) {
            const uint32_t e = x >> 3, m = x & 7;
            if (x == 0 || x == 0x7F) v[x] = 0.0f;
            else if (e == 0) v[x] = (float) m * (1.0f / 1024.0f);
            else v[x] = std::bit_cast<float>((uint32_t) (((e + 119) << 23) | (m << 20)));
        }
    }
};
constexpr ScaleLut kLut{};

// kvalues_fp4 + 12 in [0..24], so every weight byte is unsigned for vpdpbusd without sign-mask flips.
// For any valid Q8_0 byte y in [-127, 127], sum_4 (w + 12) * y - 12 * sum_4 y == sum_4 w * y exactly in int32.
alignas(16) constexpr uint8_t kValuesU8[16] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

// Largest row the per-token activation buffer covers (values), and the tokens one pass takes.
constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;
constexpr int kMaxBlks = kMaxT * kMaxN / 64;

// Pre-unpacked Q8_0 activation pair for one NVFP4 block (64 weights = 2 Q8_0 blocks): 64 int8 activations in a and
// -12 * four-wise byte sums in seed (128 bytes = 2 cache lines). The two Q8_0 scales live in a separate compact array
// so the activation stream stays inside L1D across 8 tokens.
struct alignas(64) TokBlk {
    __m512i a;
    __m512i seed;
};

struct TokScale {
    float d0;
    float d1;
};

struct alignas(64) TokBuf {
    TokBlk blk[kMaxBlks];
    TokScale sc[kMaxBlks];
};

TokBuf* tok_buf() {
    alignas(64) static thread_local TokBuf buf;
    return &buf;
}

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

struct DecBlk {
    __m512i wu;
    __m512 ws;
};

// One decoded NVFP4 weight block: unsigned biased weights (kvalues_fp4 + 12) and 16-lane fp32 scales.
// Each 256-bit half holds two dot-product lanes per sub-block, in sub-block order.
BASALT_FORCEINLINE DecBlk decode_blk(const block_nvfp4* x, const __m512i values_u8, const __m512i m4b,
                                     const __m512i lane) {
    const __m512i packed = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) x->qs));
    const __m512i both = _mm512_mask_srli_epi16(packed, 0xffff0000u, packed, 4);
    const __m512i wu = _mm512_shuffle_epi8(values_u8, _mm512_and_si512(both, m4b));
    const __m128 s = _mm_setr_ps(kLut.v[x->d[0] & 0x7F], kLut.v[x->d[1] & 0x7F], kLut.v[x->d[2] & 0x7F],
                                 kLut.v[x->d[3] & 0x7F]);
    const __m512 ws = _mm512_permutexvar_ps(lane, _mm512_castps128_ps512(s));
    return {wu, ws};
}

// Pre-pack activations, bias-cancellation seeds, and scales per block: [ib * NT + t].
template <int NT>
BASALT_NOINLINE void prep_tokens(const block_q8_0* const* y, int nb, TokBuf* tb) {
    const __m512i bias = _mm512_set1_epi8(12);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
    const __mmask8 hi_256 = (__mmask8) 0xf0u;
    for (int ib = 0; ib < nb; ++ib) {
        const size_t base = (size_t) ib * NT;
        for (int t = 0; t < NT; ++t) {
            const __m512i a0 = _mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*) y[t][2 * ib].qs));
            const __m512i a_raw = _mm512_mask_broadcast_i64x4(
                a0, hi_256, _mm256_loadu_si256((const __m256i*) y[t][2 * ib + 1].qs));
            // Match the low and high nibble halves in memory once per activation, not for each weight row.
            const __m512i a = _mm512_permutexvar_epi64(order, a_raw);
            tb->blk[base + t].a = a;
            tb->blk[base + t].seed = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, bias, a));
            tb->sc[base + t] = {h2f(y[t][2 * ib].d), h2f(y[t][2 * ib + 1].d)};
        }
    }
}

BASALT_FORCEINLINE float reduce_blk(__m512 acc, const __m512i restore_order) {
    // Restore the original lane order before the horizontal sum for an identical reduction.
    const __m512 v = _mm512_castpd_ps(_mm512_permutexvar_pd(restore_order, _mm512_castps_pd(acc)));
    return _mm512_reduce_add_ps(v);
}

// Named ZMM accumulator fields (up to 8 tokens) so MSVC scalar-replaces every accumulator into registers without
// allocating an indexable stack array.
template <int NT>
struct TokAcc {
    __m512 v0{}, v1{}, v2{}, v3{}, v4{}, v5{}, v6{}, v7{};

    BASALT_FORCEINLINE void zero() {
        const __m512 z = _mm512_setzero_ps();
        v0 = z;
        if constexpr (NT >= 2) v1 = z;
        if constexpr (NT >= 3) v2 = z;
        if constexpr (NT >= 4) v3 = z;
        if constexpr (NT >= 5) v4 = z;
        if constexpr (NT >= 6) v5 = z;
        if constexpr (NT >= 7) v6 = z;
        if constexpr (NT >= 8) v7 = z;
    }

    template <int T>
    BASALT_FORCEINLINE void fma_at(const DecBlk& db, const __m512i a, const __m512i seed, const __m512 d) {
        const __m512i p = _mm512_dpbusd_epi32(seed, db.wu, a);
        const __m512 sc = _mm512_mul_ps(d, db.ws);
        const __m512 pf = _mm512_cvtepi32_ps(p);
        if constexpr (T == 0) v0 = _mm512_fmadd_ps(sc, pf, v0);
        else if constexpr (T == 1) v1 = _mm512_fmadd_ps(sc, pf, v1);
        else if constexpr (T == 2) v2 = _mm512_fmadd_ps(sc, pf, v2);
        else if constexpr (T == 3) v3 = _mm512_fmadd_ps(sc, pf, v3);
        else if constexpr (T == 4) v4 = _mm512_fmadd_ps(sc, pf, v4);
        else if constexpr (T == 5) v5 = _mm512_fmadd_ps(sc, pf, v5);
        else if constexpr (T == 6) v6 = _mm512_fmadd_ps(sc, pf, v6);
        else if constexpr (T == 7) v7 = _mm512_fmadd_ps(sc, pf, v7);
    }

    BASALT_FORCEINLINE void store_hsum(float* dst, const __m512i restore_order) const {
        dst[0] = reduce_blk(v0, restore_order);
        if constexpr (NT >= 2) dst[1] = reduce_blk(v1, restore_order);
        if constexpr (NT >= 3) dst[2] = reduce_blk(v2, restore_order);
        if constexpr (NT >= 4) dst[3] = reduce_blk(v3, restore_order);
        if constexpr (NT >= 5) dst[4] = reduce_blk(v4, restore_order);
        if constexpr (NT >= 6) dst[5] = reduce_blk(v5, restore_order);
        if constexpr (NT >= 7) dst[6] = reduce_blk(v6, restore_order);
        if constexpr (NT >= 8) dst[7] = reduce_blk(v7, restore_order);
    }
};

template <int NT>
struct RowStep {
    const DecBlk& blk;
    TokAcc<NT>& acc;
};

// Apply one token's activations to all active rows at once, then drop the activation registers before the next token.
// Scales expand into the permuted 16-lane order: d0 in lanes {0..3, 8..11}, d1 in {4..7, 12..15} (mask 0xF0F0).
template <int T, int NT, class... Rows>
BASALT_FORCEINLINE void step_tok(const TokBlk* tk, const TokScale* sc, const __mmask16 d1_mask, Rows... rows) {
    const __m512i a = tk[T].a;
    const __m512i seed = tk[T].seed;
    const __m512 d = _mm512_mask_broadcastss_ps(_mm512_set1_ps(sc[T].d0), d1_mask, _mm_load_ss(&sc[T].d1));
    (rows.acc.template fma_at<T>(rows.blk, a, seed, d), ...);
}

template <int NT, size_t... Is, class... Rows>
BASALT_FORCEINLINE void step_all_impl(std::index_sequence<Is...>, const TokBlk* tk, const TokScale* sc,
                                      const __mmask16 d1_mask, Rows... rows) {
    (step_tok<(int) Is, NT>(tk, sc, d1_mask, rows...), ...);
}

template <int NT, class... Rows>
BASALT_FORCEINLINE void step_all_toks(const TokBlk* tk, const TokScale* sc, const __mmask16 d1_mask, Rows... rows) {
    step_all_impl<NT>(std::make_index_sequence<NT>{}, tk, sc, d1_mask, rows...);
}

// Pure-SIMD gate/up dot chunk: P pairs (= 2*P rows) per pass across [r0, r1).
// Kept free of scalar math calls so constants and all accumulators stay in ZMM registers with zero stack spills.
template <int P, int NT>
BASALT_NOINLINE void gu_dot_main(const uint8_t* blob, size_t gu_row, size_t up_off, int nb, const TokBuf* tb,
                                 float (*g_out)[kMaxT], float (*u_out)[kMaxT], int r0, int r1) {
    static_assert((P == 1 || P == 2) && 2 * P * NT <= 16, "accumulators fit in ZMM registers with the decoded blocks");
    const __m512i values_u8 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kValuesU8));
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __m512i lane = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3);
    const __mmask16 d1_mask = (__mmask16) 0xF0F0u;

    int out_i = 0;
    for (int r = r0; r + P <= r1; r += P, out_i += P) {
        const block_nvfp4* g0 = (const block_nvfp4*) (blob + (size_t) r * gu_row);
        const block_nvfp4* u0 = (const block_nvfp4*) (blob + up_off + (size_t) r * gu_row);
        [[maybe_unused]] const block_nvfp4* g1 =
            P == 2 ? (const block_nvfp4*) (blob + (size_t) (r + 1) * gu_row) : nullptr;
        [[maybe_unused]] const block_nvfp4* u1 =
            P == 2 ? (const block_nvfp4*) (blob + up_off + (size_t) (r + 1) * gu_row) : nullptr;

        TokAcc<NT> ag0, au0;
        [[maybe_unused]] TokAcc<NT> ag1, au1;
        ag0.zero();
        au0.zero();
        if constexpr (P == 2) {
            ag1.zero();
            au1.zero();
        }

        for (int ib = 0; ib < nb; ++ib) {
            if (ib + 4 < nb && (ib & 1) == 0) {
                _mm_prefetch((const char*) (g0 + ib + 4), _MM_HINT_T0);
                _mm_prefetch((const char*) (u0 + ib + 4), _MM_HINT_T0);
                if constexpr (P == 2) {
                    _mm_prefetch((const char*) (g1 + ib + 4), _MM_HINT_T0);
                    _mm_prefetch((const char*) (u1 + ib + 4), _MM_HINT_T0);
                }
            }
            const DecBlk bg0 = decode_blk(g0 + ib, values_u8, m4b, lane);
            const DecBlk bu0 = decode_blk(u0 + ib, values_u8, m4b, lane);
            const size_t base = (size_t) ib * NT;
            const TokBlk* tk = tb->blk + base;
            const TokScale* sc = tb->sc + base;
            if constexpr (P == 1) {
                step_all_toks<NT>(tk, sc, d1_mask, RowStep<NT>{bg0, ag0}, RowStep<NT>{bu0, au0});
            } else {
                const DecBlk bg1 = decode_blk(g1 + ib, values_u8, m4b, lane);
                const DecBlk bu1 = decode_blk(u1 + ib, values_u8, m4b, lane);
                step_all_toks<NT>(tk, sc, d1_mask, RowStep<NT>{bg0, ag0}, RowStep<NT>{bu0, au0},
                                  RowStep<NT>{bg1, ag1}, RowStep<NT>{bu1, au1});
            }
        }
        const __m512i restore_order = _mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7);
        ag0.store_hsum(g_out[out_i], restore_order);
        au0.store_hsum(u_out[out_i], restore_order);
        if constexpr (P == 2) {
            ag1.store_hsum(g_out[out_i + 1], restore_order);
            au1.store_hsum(u_out[out_i + 1], restore_order);
        }
    }
}

BASALT_FORCEINLINE const block_nvfp4* clamped_row(const uint8_t* w0, size_t row_bytes, int idx, int r1) {
    return (const block_nvfp4*) (w0 + (size_t) (idx < r1 ? idx : r1 - 1) * row_bytes);
}

// Main hot loop of down_rows: R rows (1, 2, or 4) per pass across [r0, r1), prefetching 2*R rows ahead into L1.
template <int R, int NT>
BASALT_NOINLINE void down_rows_main(const uint8_t* w0, size_t row_bytes, int nb, float sd, const TokBuf* tb,
                                    float* const* out, int r0, int r1) {
    static_assert((R == 1 || R == 2 || R == 4) && R * NT <= 16,
                  "accumulators fit in ZMM registers with the decoded blocks");
    const __m512i values_u8 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kValuesU8));
    const __m512i m4b = _mm512_set1_epi8(0x0f);
    const __m512i lane = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 0, 0, 1, 1, 2, 2, 3, 3);
    const __mmask16 d1_mask = (__mmask16) 0xF0F0u;

    for (int r = r0; r + R <= r1; r += R) {
        const block_nvfp4* p0 = (const block_nvfp4*) (w0 + (size_t) (r + 0) * row_bytes);
        [[maybe_unused]] const block_nvfp4* p1 =
            R >= 2 ? (const block_nvfp4*) (w0 + (size_t) (r + 1) * row_bytes) : nullptr;
        [[maybe_unused]] const block_nvfp4* p2 =
            R == 4 ? (const block_nvfp4*) (w0 + (size_t) (r + 2) * row_bytes) : nullptr;
        [[maybe_unused]] const block_nvfp4* p3 =
            R == 4 ? (const block_nvfp4*) (w0 + (size_t) (r + 3) * row_bytes) : nullptr;

        const block_nvfp4* pf0 = clamped_row(w0, row_bytes, r + 2 * R + 0, r1);
        [[maybe_unused]] const block_nvfp4* pf1 = R >= 2 ? clamped_row(w0, row_bytes, r + 2 * R + 1, r1) : nullptr;
        [[maybe_unused]] const block_nvfp4* pf2 = R == 4 ? clamped_row(w0, row_bytes, r + 2 * R + 2, r1) : nullptr;
        [[maybe_unused]] const block_nvfp4* pf3 = R == 4 ? clamped_row(w0, row_bytes, r + 2 * R + 3, r1) : nullptr;

        TokAcc<NT> acc0;
        [[maybe_unused]] TokAcc<NT> acc1;
        [[maybe_unused]] TokAcc<NT> acc2;
        [[maybe_unused]] TokAcc<NT> acc3;
        acc0.zero();
        if constexpr (R >= 2) acc1.zero();
        if constexpr (R == 4) {
            acc2.zero();
            acc3.zero();
        }

        for (int ib = 0; ib < nb; ++ib) {
            if ((ib & 1) == 0) {
                _mm_prefetch((const char*) (pf0 + ib), _MM_HINT_T0);
                if constexpr (R >= 2) _mm_prefetch((const char*) (pf1 + ib), _MM_HINT_T0);
                if constexpr (R == 4) {
                    _mm_prefetch((const char*) (pf2 + ib), _MM_HINT_T0);
                    _mm_prefetch((const char*) (pf3 + ib), _MM_HINT_T0);
                }
            }
            const DecBlk b0 = decode_blk(p0 + ib, values_u8, m4b, lane);
            const size_t base = (size_t) ib * NT;
            const TokBlk* tk = tb->blk + base;
            const TokScale* sc = tb->sc + base;
            if constexpr (R == 1) {
                step_all_toks<NT>(tk, sc, d1_mask, RowStep<NT>{b0, acc0});
            } else if constexpr (R == 2) {
                const DecBlk b1 = decode_blk(p1 + ib, values_u8, m4b, lane);
                step_all_toks<NT>(tk, sc, d1_mask, RowStep<NT>{b0, acc0}, RowStep<NT>{b1, acc1});
            } else {
                const DecBlk b1 = decode_blk(p1 + ib, values_u8, m4b, lane);
                const DecBlk b2 = decode_blk(p2 + ib, values_u8, m4b, lane);
                const DecBlk b3 = decode_blk(p3 + ib, values_u8, m4b, lane);
                step_all_toks<NT>(tk, sc, d1_mask, RowStep<NT>{b0, acc0}, RowStep<NT>{b1, acc1},
                                  RowStep<NT>{b2, acc2}, RowStep<NT>{b3, acc3});
            }
        }
        const __m512i restore_order = _mm512_setr_epi64(0, 4, 1, 5, 2, 6, 3, 7);
        float res[R][kMaxT];
        acc0.store_hsum(res[0], restore_order);
        if constexpr (R >= 2) acc1.store_hsum(res[1], restore_order);
        if constexpr (R == 4) {
            acc2.store_hsum(res[2], restore_order);
            acc3.store_hsum(res[3], restore_order);
        }
        for (int t = 0; t < NT; ++t)
            for (int k = 0; k < R; ++k) out[t][r + k] = res[k][t] * sd;
    }
}

template <int NT>
void gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
             const void* const* act, float* const* ff, int r0, int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    TokBuf* tb = tok_buf();
    prep_tokens<NT>(y, nb, tb);
    constexpr int P = NT <= 3 ? 2 : 1;
    constexpr int kChunk = 64;
    float g_buf[kChunk][kMaxT];
    float u_buf[kChunk][kMaxT];
    for (int rc = r0; rc < r1; rc += kChunk) {
        const int re = rc + kChunk < r1 ? rc + kChunk : r1;
        const int n_rows = re - rc;
        const int n_main = (n_rows / P) * P;
        if (n_main > 0) gu_dot_main<P, NT>(blob, gu_row, up_off, nb, tb, g_buf, u_buf, rc, rc + n_main);
        if (n_main < n_rows)
            gu_dot_main<1, NT>(blob, gu_row, up_off, nb, tb, g_buf + n_main, u_buf + n_main, rc + n_main, re);
        for (int i = 0; i < n_rows; ++i)
            for (int t = 0; t < NT; ++t)
                ff[t][rc + i] = swiglu(glu, g_buf[i][t] * sg, u_buf[i][t] * su);
    }
}

template <int NT>
void down_rows(const uint8_t* w0, size_t row_bytes, int n, float sd, const void* const* act, float* const* out, int r0,
               int r1) {
    const block_q8_0* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const block_q8_0*) act[t];
    const int nb = n / QK_NVFP4;
    TokBuf* tb = tok_buf();
    prep_tokens<NT>(y, nb, tb);
    constexpr int R = NT <= 3 ? 4 : 2;
    const int n_main = ((r1 - r0) / R) * R;
    if (n_main > 0) down_rows_main<R, NT>(w0, row_bytes, nb, sd, tb, out, r0, r0 + n_main);
    int r = r0 + n_main;
    if constexpr (R == 4) {
        if (r + 2 <= r1) {
            down_rows_main<2, NT>(w0, row_bytes, nb, sd, tb, out, r, r + 2);
            r += 2;
        }
    }
    if (r < r1) down_rows_main<1, NT>(w0, row_bytes, nb, sd, tb, out, r, r1);
}

}  // namespace

bool nvfp4_512_fits(int n_embd, int n_ff) noexcept {
    return n_embd % QK_NVFP4 == 0 && n_ff % QK_NVFP4 == 0 && n_embd <= kMaxN && n_ff <= kMaxN;
}

void nvfp4_512_gu_rows(const uint8_t* blob, size_t gu_row, size_t up_off, int n, float sg, float su, const SwiGlu& glu,
                       const void* const* act, int nt, float* const* ff, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = ff + t0;
        switch (k) {
            case 1: gu_rows<1>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 2: gu_rows<2>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 3: gu_rows<3>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 4: gu_rows<4>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 5: gu_rows<5>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 6: gu_rows<6>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            case 7: gu_rows<7>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
            default: gu_rows<8>(blob, gu_row, up_off, n, sg, su, glu, a, o, r0, r1); break;
        }
    }
}

void nvfp4_512_down_rows(const uint8_t* w, size_t row_bytes, int n, float sd, const void* const* act, int nt,
                         float* const* out, int r0, int r1) {
    for (int t0 = 0; t0 < nt; t0 += kMaxT) {
        const int k = nt - t0 < kMaxT ? nt - t0 : kMaxT;
        const void* const* a = act + t0;
        float* const* o = out + t0;
        switch (k) {
            case 1: down_rows<1>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 2: down_rows<2>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 3: down_rows<3>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 4: down_rows<4>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 5: down_rows<5>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 6: down_rows<6>(w, row_bytes, n, sd, a, o, r0, r1); break;
            case 7: down_rows<7>(w, row_bytes, n, sd, a, o, r0, r1); break;
            default: down_rows<8>(w, row_bytes, n, sd, a, o, r0, r1); break;
        }
    }
}

}  // namespace basalt::kernels::cpu
