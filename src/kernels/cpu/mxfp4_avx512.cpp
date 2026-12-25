// src/kernels/cpu/mxfp4_avx512.cpp - MXFP4 expert rows against Q8_0 activations, several tokens at once, in 512-bit
// lanes (AVX-512 VNNI).
//
// Each pair of block_mxfp4 (64 values = 2 Q8_0 blocks) is decoded once into one 512-bit vector for all NT tokens
// using unsigned weights shifted by +12 (kvalues_mxfp4 + 12 in [0..24]) paired with a precomputed -12 * sum(y)
// four-wise seed per token block, avoiding per-element sign flips and YMM-to-ZMM widening casts.  Every token
// accumulates both 32-value blocks with one `vpdpbusd` and one `vfmadd231ps`.  Low 256 bits hold ggml's `accum1`,
// high 256 bits hold `accum2`, and the final reduction folds them with the same `hsum_float_8(accum1 + accum2)` as
// `ggml_vec_dot_mxfp4_q8_0`, so every output float is bitwise identical to ggml's single-token dot.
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

// kvalues_mxfp4 + 12 in [0..24] for unsigned VNNI products paired with a -12 * sum(y) seed.
alignas(16) constexpr uint8_t kValuesU8[16] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
};

// Doubled E2M1 values in FP32 for direct 16-lane VPERMPS lookups in column-major sparse down.
alignas(64) constexpr float kValuesF32[16] = {
    0.f, 1.f, 2.f, 3.f, 4.f, 6.f, 8.f, 12.f, 0.f, -1.f, -2.f, -3.f, -4.f, -6.f, -8.f, -12.f,
};

constexpr int kMaxN = 16384;
constexpr int kMaxT = 8;

// Pre-packed Q8_0 pair for 64 values (2 block_q8_0) per token: low 256 bits = block 2*ip, high 256 bits = 2*ip + 1.
struct alignas(64) TokPair512 {
    __m512i a;
    __m512i seed;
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

// One decoded pair of block_mxfp4 (64 values): unsigned biased weights (w + 12 in [0..24]) and 16-lane E8M0 half-scales.
// Constructs [q0 | q0 | q1 | q1] and [s0 | s1] directly in ZMM registers without YMM-to-ZMM casts.
BASALT_FORCEINLINE void decode_pair(const block_mxfp4* x, const __m512i values_u8, const __m512i m4b,
                                    __m512i& wu, __m512& ws) {
    const __m512i b0 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) x[0].qs));
    const __m512i b1 = _mm512_broadcast_i32x4(_mm_loadu_si128((const __m128i*) x[1].qs));
    const __m512i repeated = _mm512_mask_mov_epi64(b0, 0xf0u, b1);
    const __m512i nibbles = _mm512_mask_srli_epi16(repeated, 0xff00ff00u, repeated, 4);
    wu = _mm512_shuffle_epi8(values_u8, _mm512_and_si512(nibbles, m4b));
    const __m512 s0 = _mm512_set1_ps(kE8m0Lut.v[x[0].e]);
    ws = _mm512_mask_broadcastss_ps(s0, 0xff00u, _mm_load_ss(&kE8m0Lut.v[x[1].e]));
}

template <int NT>
inline void prep_tokens(const block_q8_0* const* y, int npairs, TokPair512* tb) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i bias = _mm512_set1_epi8(12);
    for (int ip = 0; ip < npairs; ++ip) {
        for (int t = 0; t < NT; ++t) {
            TokPair512& dst = tb[(size_t) ip * NT + t];
            const __m256i y0 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 0].qs);
            const __m256i y1 = _mm256_loadu_si256((const __m256i*) y[t][2 * ip + 1].qs);
            dst.a = _mm512_inserti64x4(_mm512_zextsi256_si512(y0), y1, 1);
            dst.seed = _mm512_sub_epi32(zero, _mm512_dpbusd_epi32(zero, bias, dst.a));
            const float f0 = h2f(y[t][2 * ip + 0].d);
            const float f1 = h2f(y[t][2 * ip + 1].d);
            dst.d = _mm512_mask_broadcastss_ps(_mm512_set1_ps(f0), 0xff00u, _mm_load_ss(&f1));
        }
    }
}

// R rows against NT tokens: res[k][t]. R * NT <= 16 keeps every accumulator in a ZMM register alongside one decoded
// row pair at a time, avoiding register spills for all NT <= 8.  `pf` (PF): R rows to prefetch into L1 alongside,
// the next rows' pair at the same offset (its last byte, so every cache line of theirs is touched once a pair or more).
template <int R, int NT, bool PF = false>
inline void rows_dot(const block_mxfp4* const* w, int npairs, const TokPair512* tb, float (*res)[kMaxT],
                     const block_mxfp4* const* pf = nullptr) {
    static_assert(R * NT <= 16, "the accumulators fit the 32 ZMM registers with the decoded row");
    const __m512i values_u8 = _mm512_broadcast_i32x4(_mm_load_si128((const __m128i*) kValuesU8));
    const __m512i m4b = _mm512_set1_epi8(15);
    __m512 acc[R][NT];
    for (int k = 0; k < R; ++k)
        for (int t = 0; t < NT; ++t) acc[k][t] = _mm512_setzero_ps();

    for (int ip = 0; ip < npairs; ++ip) {
        if constexpr (PF)
            for (int k = 0; k < R; ++k) _mm_prefetch((const char*) (pf[k] + 2 * ip) + 2 * sizeof(block_mxfp4) - 1, _MM_HINT_T0);
        const TokPair512* tk = tb + (size_t) ip * NT;
        if constexpr (NT == 1) {
            const __m512i a0 = tk[0].a;
            const __m512i seed0 = tk[0].seed;
            const __m512 d0 = tk[0].d;
            for (int k = 0; k < R; ++k) {
                __m512i wu;
                __m512 ws;
                decode_pair(w[k] + 2 * ip, values_u8, m4b, wu, ws);
                const __m512i p = _mm512_dpbusd_epi32(seed0, wu, a0);
                acc[k][0] = _mm512_fmadd_ps(_mm512_mul_ps(d0, ws), _mm512_cvtepi32_ps(p), acc[k][0]);
            }
        } else {
            for (int k = 0; k < R; ++k) {
                __m512i wu;
                __m512 ws;
                decode_pair(w[k] + 2 * ip, values_u8, m4b, wu, ws);
                for (int t = 0; t < NT; ++t) {
                    const __m512i p = _mm512_dpbusd_epi32(tk[t].seed, wu, tk[t].a);
                    acc[k][t] = _mm512_fmadd_ps(_mm512_mul_ps(tk[t].d, ws), _mm512_cvtepi32_ps(p), acc[k][t]);
                }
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

BASALT_FORCEINLINE __m512 decode_e8m0_half_16(const uint8_t* p) {
    const __m512i e = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) p));
    const __m512i normal = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
    const __mmask16 sub_m = _mm512_cmplt_epu32_mask(e, _mm512_set1_epi32(2));
    if (sub_m == 0) [[likely]] return _mm512_castsi512_ps(normal);
    const __m512i sub = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), e);
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(normal, sub_m, sub));
}

template <int NT>
int scan_active_groups(const float* const* ff, int n_groups, uint32_t* masks, int* active_cg) {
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
            masks[n_active] = mask;
            active_cg[n_active] = cg;
            ++n_active;
        }
    }
    return n_active;
}

// Decode 16 packed bytes (32 nibbles) directly into two 16-lane FP32 vectors via VPERMPS.
BASALT_FORCEINLINE void decode_col16(const uint8_t* p, const __m512 lut, __m512& w_lo, __m512& w_hi) {
    const __m512i b = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) p));
    w_lo = _mm512_permutexvar_ps(b, lut);
    w_hi = _mm512_permutexvar_ps(_mm512_srli_epi32(b, 4), lut);
}

// Single-token 128-row sparse down: reads each 64-byte column cache line once and keeps all 8 outer accumulators and
// 8 group sums in ZMM registers (20 ZMMs live in the inner loop).
void sparse_down_128(const uint8_t* w, int n_embd, int n_ff, const float* const* ff, float* const* out,
                     int r0, int r1) {
    const int n_groups = n_ff / 32;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m512 lut = _mm512_load_ps(kValuesF32);
    const __m512 z = _mm512_setzero_ps();

    uint32_t masks[kMaxGroups];
    int active_cg[kMaxGroups];
    const int n_active = scan_active_groups<1>(ff, n_groups, masks, active_cg);
    const float* const f0 = ff[0];

    constexpr int kPfAhead = 3;
    for (int r_base = r0; r_base < r1; r_base += 128) {
        const size_t ch0_byte = (size_t) (r_base >> 6) * 32u;
        __m512 acc[8];
        for (int k = 0; k < 8; ++k) acc[k] = z;

        const auto pf_group = [&](int idx) {
            const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
            _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
            _mm_prefetch((const char*) (pg + (size_t) r_base + 64), _MM_HINT_T0);
            const uint8_t* pcols = pg + (size_t) n_embd + ch0_byte;
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
            }
        };
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi) pf_group(pi);

        for (int ai = 0; ai < n_active; ++ai) {
            if (ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const int cg = active_cg[ai];
            uint32_t mask = masks[ai];

            const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
            const uint8_t* cols = g_ptr + (size_t) n_embd + ch0_byte;
            __m512 g[8];
            for (int k = 0; k < 8; ++k) g[k] = z;

            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const uint8_t* cp = cols + (size_t) j * col_stride;
                const __m512 a = _mm512_set1_ps(f0[cg * 32 + j]);
                __m512 wl, wh;
                decode_col16(cp + 0, lut, wl, wh);
                g[0] = _mm512_fmadd_ps(wl, a, g[0]);
                g[2] = _mm512_fmadd_ps(wh, a, g[2]);
                decode_col16(cp + 16, lut, wl, wh);
                g[1] = _mm512_fmadd_ps(wl, a, g[1]);
                g[3] = _mm512_fmadd_ps(wh, a, g[3]);
                decode_col16(cp + 32, lut, wl, wh);
                g[4] = _mm512_fmadd_ps(wl, a, g[4]);
                g[6] = _mm512_fmadd_ps(wh, a, g[6]);
                decode_col16(cp + 48, lut, wl, wh);
                g[5] = _mm512_fmadd_ps(wl, a, g[5]);
                g[7] = _mm512_fmadd_ps(wh, a, g[7]);
            }

            const uint8_t* sc = g_ptr + (size_t) r_base;
            for (int k = 0; k < 8; ++k) acc[k] = _mm512_fmadd_ps(g[k], decode_e8m0_half_16(sc + k * 16), acc[k]);
        }

        float* dst = out[0] + r_base;
        for (int k = 0; k < 8; ++k) _mm512_storeu_ps(dst + k * 16, acc[k]);
    }
}

// 64-row sparse down (NT = 1..6): keeps all per-group sums g[NT][4] live in ZMM registers (<= 24 regs even at NT = 6).
// Outer accumulators stay in registers for NT <= 3 and in L1 for NT >= 4 to prevent ZMM spilling.
template <int NT>
void sparse_down_64(const uint8_t* w, int n_embd, int n_ff, const float* const* ff, float* const* out,
                    int r0, int r1) {
    constexpr bool kRegAcc = NT <= 3;
    const int n_groups = n_ff / 32;
    const size_t group_bytes = (size_t) n_embd * 17u;
    const size_t col_stride = (size_t) (n_embd >> 1);
    const __m512 lut = _mm512_load_ps(kValuesF32);
    const __m512 z = _mm512_setzero_ps();

    uint32_t masks[kMaxGroups];
    int active_cg[kMaxGroups];
    const int n_active = scan_active_groups<NT>(ff, n_groups, masks, active_cg);

    constexpr int kPfAhead = 2;
    for (int r_base = r0; r_base < r1; r_base += 64) {
        const size_t ch_byte = (size_t) (r_base >> 6) * 32u;
        __m512 acc_reg[kRegAcc ? NT : 1][4];
        alignas(64) float acc_mem[kRegAcc ? 1 : NT][64];
        if constexpr (kRegAcc) {
            for (int t = 0; t < NT; ++t)
                for (int k = 0; k < 4; ++k) acc_reg[t][k] = z;
        } else {
            for (int t = 0; t < NT; ++t)
                for (int k = 0; k < 4; ++k) _mm512_store_ps(acc_mem[t] + k * 16, z);
        }

        const auto pf_group = [&](int idx) {
            const uint8_t* pg = w + (size_t) active_cg[idx] * group_bytes;
            _mm_prefetch((const char*) (pg + (size_t) r_base), _MM_HINT_T0);
            const uint8_t* pcols = pg + (size_t) n_embd + ch_byte;
            uint32_t pm = masks[idx];
            while (pm) {
                const int pj = std::countr_zero(pm);
                pm &= pm - 1;
                _mm_prefetch((const char*) (pcols + (size_t) pj * col_stride), _MM_HINT_T0);
            }
        };
        const int prime = n_active < kPfAhead ? n_active : kPfAhead;
        for (int pi = 0; pi < prime; ++pi) pf_group(pi);

        for (int ai = 0; ai < n_active; ++ai) {
            if (ai + kPfAhead < n_active) pf_group(ai + kPfAhead);
            const int cg = active_cg[ai];
            uint32_t mask = masks[ai];

            const uint8_t* g_ptr = w + (size_t) cg * group_bytes;
            const uint8_t* cols = g_ptr + (size_t) n_embd + ch_byte;
            __m512 g[NT][4];
            for (int t = 0; t < NT; ++t)
                for (int k = 0; k < 4; ++k) g[t][k] = z;

            while (mask) {
                const int j = std::countr_zero(mask);
                mask &= mask - 1;
                const uint8_t* cp = cols + (size_t) j * col_stride;
                const int col = cg * 32 + j;

                __m512 w0, w1, w2, w3;
                decode_col16(cp + 0, lut, w0, w2);
                decode_col16(cp + 16, lut, w1, w3);
                for (int t = 0; t < NT; ++t) {
                    const __m512 a = _mm512_set1_ps(ff[t][col]);
                    g[t][0] = _mm512_fmadd_ps(w0, a, g[t][0]);
                    g[t][1] = _mm512_fmadd_ps(w1, a, g[t][1]);
                    g[t][2] = _mm512_fmadd_ps(w2, a, g[t][2]);
                    g[t][3] = _mm512_fmadd_ps(w3, a, g[t][3]);
                }
            }

            const uint8_t* sc = g_ptr + (size_t) r_base;
            for (int k = 0; k < 4; ++k) {
                const __m512 s = decode_e8m0_half_16(sc + k * 16);
                for (int t = 0; t < NT; ++t) {
                    if constexpr (kRegAcc) {
                        acc_reg[t][k] = _mm512_fmadd_ps(g[t][k], s, acc_reg[t][k]);
                    } else {
                        const __m512 prev = _mm512_load_ps(acc_mem[t] + k * 16);
                        _mm512_store_ps(acc_mem[t] + k * 16, _mm512_fmadd_ps(g[t][k], s, prev));
                    }
                }
            }
        }

        for (int t = 0; t < NT; ++t) {
            float* dst = out[t] + r_base;
            if constexpr (kRegAcc) {
                for (int k = 0; k < 4; ++k) _mm512_storeu_ps(dst + k * 16, acc_reg[t][k]);
            } else {
                for (int k = 0; k < 4; ++k) _mm512_storeu_ps(dst + k * 16, _mm512_load_ps(acc_mem[t] + k * 16));
            }
        }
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

void mxfp4_512_sparse_down_rows(const uint8_t* w_colmajor, int n_embd, int n_ff, const float* const* ff, int nt,
                                float* const* out, int r0, int r1) {
    if (nt <= 0 || r0 >= r1) return;
    constexpr int kSparseMaxT = 6;
    const bool align128 = ((r1 - r0) % 128) == 0 && (r0 % 128) == 0;
    for (int t0 = 0; t0 < nt; t0 += kSparseMaxT) {
        const int k = nt - t0 < kSparseMaxT ? nt - t0 : kSparseMaxT;
        const float* const* f = ff + t0;
        float* const* o = out + t0;
        if (align128 && k == 1) {
            sparse_down_128(w_colmajor, n_embd, n_ff, f, o, r0, r1);
        } else {
            switch (k) {
                case 1: sparse_down_64<1>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
                case 2: sparse_down_64<2>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
                case 3: sparse_down_64<3>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
                case 4: sparse_down_64<4>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
                case 5: sparse_down_64<5>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
                default: sparse_down_64<6>(w_colmajor, n_embd, n_ff, f, o, r0, r1); break;
            }
        }
    }
}

}  // namespace basalt::kernels::cpu
