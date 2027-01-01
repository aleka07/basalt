// attn_prompt below sm_90, included by attn_prompt.cu, without tensor copies or transaction barriers: a kernel that streams tiles
// of fp16 cells in, and one that loads a tile at a time from a cache of any format, for a quantized cache with no room to be
// written out. Both share the same KV-head-grouped block coordinates and tile math (ada_tile_step), so staged and inline paths
// produce identical bits. Global layers (window == 0) accumulate 32-channel score partials and 1-tile value partials in fp16
// before adding into fp32 (matching upstream #5116); window layers accumulate in fp32 throughout.

// Group blocks by key/value head (matching attn_prompt_kernel) so concurrent blocks share the same KV head stream in L2.
__device__ __forceinline__ void ada_block_coords(const PromptArgs& a, int b, int n_kv, int& h, int& j, bool& big) {
    big = b < a.big;
    if (big) {
        const int big_per_h = a.big / n_kv;
        h = b / big_per_h;
        j = b - h * big_per_h;
    } else {
        const int small_per_h = (a.split + a.small - 1) / a.small;
        const int rem = b - a.big;
        h = rem / small_per_h;
        j = rem - h * small_per_h;
    }
}

// One tile of kKeys keys and values: QK, online fp32 softmax (base 2), and PV.
// kHalf = true (global layers): 32-channel QK and 1-tile PV partial sums in fp16 tensor cores, folded into fp32.
// kHalf = false (sliding-window layers): fp32 tensor-core accumulation throughout.
template <int kKeys, bool kHalf>
__device__ __forceinline__ void ada_tile_step(int tile, const __half* Kt, const __half* Vt,
                                              const unsigned (&qf)[HD / 16][4], const int (&rlo)[2], const int (&rhi)[2],
                                              int lane, int t, float (&m)[2], float (&l)[2], float (&o)[HD / 8][4]) {
    constexpr int KS = HD / 16, NT = HD / 8, NK = kKeys / 8;
    unsigned pa[kKeys / 16][4];
    float gain[2];
    {
        float s[NK][4] = {};
        if constexpr (kHalf) {
            constexpr int kPart = 32 / 16;
#pragma unroll
            for (int part = 0; part < KS / kPart; ++part) {
#pragma unroll
                for (int kb = 0; kb < kKeys / 16; ++kb) {
                    unsigned d0[2] = {}, d1[2] = {};
#pragma unroll
                    for (int ks = part * kPart; ks < (part + 1) * kPart; ++ks) {
                        unsigned b0, b1, b2, b3;
                        ldsm4(b0, b1, b2, b3,
                              Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                        mma_h(d0, qf[ks], b0, b1);
                        mma_h(d1, qf[ks], b2, b3);
                    }
                    const float2 x0 = halves(d0[0]), y0 = halves(d0[1]);
                    s[2 * kb][0] += x0.x, s[2 * kb][1] += x0.y, s[2 * kb][2] += y0.x, s[2 * kb][3] += y0.y;
                    const float2 x1 = halves(d1[0]), y1 = halves(d1[1]);
                    s[2 * kb + 1][0] += x1.x, s[2 * kb + 1][1] += x1.y, s[2 * kb + 1][2] += y1.x, s[2 * kb + 1][3] += y1.y;
                }
            }
        } else {
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb)
#pragma unroll
                for (int ks = 0; ks < KS; ++ks) {
                    unsigned b0, b1, b2, b3;
                    ldsm4(b0, b1, b2, b3,
                          Kt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 4) << 3), ks * 16 + ((lane >> 3) & 1) * 8));
                    mma(s[2 * kb], qf[ks], b0, b1);
                    mma(s[2 * kb + 1], qf[ks], b2, b3);
                }
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            float v[NK][2], mx = -INFINITY;
            const bool full_in = tile * kKeys >= rlo[e] && (tile + 1) * kKeys - 1 <= rhi[e];
#pragma unroll
            for (int nt = 0; nt < NK; ++nt)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    if (full_in) {
                        v[nt][c] = s[nt][2 * e + c] * kLog2e;
                    } else {
                        const int key = tile * kKeys + nt * 8 + 2 * t + c;
                        v[nt][c] = key >= rlo[e] && key <= rhi[e] ? s[nt][2 * e + c] * kLog2e : -INFINITY;
                    }
                    mx = fmaxf(mx, v[nt][c]);
                }
            mx = qmax(mx);
            const float mn = fmaxf(m[e], mx), corr = mn == -INFINITY ? 1.f : ex2(m[e] - mn);
            float sum = 0.f;
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
                const float p00 = v[2 * kb][0] == -INFINITY ? 0.f : ex2(v[2 * kb][0] - mn);
                const float p01 = v[2 * kb][1] == -INFINITY ? 0.f : ex2(v[2 * kb][1] - mn);
                const float p10 = v[2 * kb + 1][0] == -INFINITY ? 0.f : ex2(v[2 * kb + 1][0] - mn);
                const float p11 = v[2 * kb + 1][1] == -INFINITY ? 0.f : ex2(v[2 * kb + 1][1] - mn);
                sum += p00;
                sum += p01;
                sum += p10;
                sum += p11;
                pa[kb][e] = h2(p00, p01);
                pa[kb][2 + e] = h2(p10, p11);
            }
            l[e] = l[e] * corr + sum;
            m[e] = mn;
            if constexpr (kHalf) {
                gain[e] = corr;
            } else {
#pragma unroll
                for (int dt = 0; dt < NT; ++dt) {
                    o[dt][2 * e] *= corr;
                    o[dt][2 * e + 1] *= corr;
                }
            }
        }
    }
    if constexpr (kHalf) {
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
            unsigned d0[2] = {}, d1[2] = {};
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma_h(d0, pa[kb], b0, b1);
                mma_h(d1, pa[kb], b2, b3);
            }
            const float2 x0 = halves(d0[0]), y0 = halves(d0[1]);
            o[dt][0] = o[dt][0] * gain[0] + x0.x, o[dt][1] = o[dt][1] * gain[0] + x0.y;
            o[dt][2] = o[dt][2] * gain[1] + y0.x, o[dt][3] = o[dt][3] * gain[1] + y0.y;
            const float2 x1 = halves(d1[0]), y1 = halves(d1[1]);
            o[dt + 1][0] = o[dt + 1][0] * gain[0] + x1.x, o[dt + 1][1] = o[dt + 1][1] * gain[0] + x1.y;
            o[dt + 1][2] = o[dt + 1][2] * gain[1] + y1.x, o[dt + 1][3] = o[dt + 1][3] * gain[1] + y1.y;
        }
    } else {
#pragma unroll
        for (int dt = 0; dt < NT; dt += 2) {
#pragma unroll
            for (int kb = 0; kb < kKeys / 16; ++kb) {
                unsigned b0, b1, b2, b3;
                ldsm4t(b0, b1, b2, b3, Vt + sw<kKeys>(kb * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, dt * 8 + (lane >> 4) * 8));
                mma(o[dt], pa[kb], b0, b1);
                mma(o[dt + 1], pa[kb], b2, b3);
            }
        }
    }
}

template <int KF, int kKeys>
struct CfgAda {
    static constexpr bool kDirect = KF == (int) KvType::F16;
    static constexpr int kThreads = (kConsumers + 1) * 32;
    static constexpr int kStage = 2 * kKeys * HD * 2;   // bytes: a tile's keys then its values (fp16, swizzled)
    static constexpr int kRowB = KF == (int) KvType::N4 ? HD / 2 : HD;
    static constexpr size_t smem() { return (size_t) kStage; }
};

template <int KF, int kKeys, bool kHalf>
__global__ void __launch_bounds__(CfgAda<KF, kKeys>::kThreads, 1)
    attn_prompt_kernel_ada(const PromptArgs a, int rows, int64_t cells, int64_t scale_at) {
    using C = CfgAda<KF, kKeys>;
    static constexpr int KS = HD / 16, NT = HD / 8;
    extern __shared__ __align__(1024) uint8_t sm[];
    __half* const tile_kv = reinterpret_cast<__half*>(sm);
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    int h, j;
    bool big;
    ada_block_coords(a, blockIdx.x, sh.n_kv, h, j, big);
    const int top = big ? rows : a.split, per = big ? 16 * kConsumers / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per);
    const int P = last - first + 1;
    const int active = (P * G + 15) / 16;
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const SegKv cache = a.kv;
    const int t0 = kmin / kKeys, t1 = kmax / kKeys;
    const int cap = (int) cache.cap, kbase = kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kKeys - kbase;
        return c >= cap ? c - cap : c;
    };
    // tile `tile` into the stage: keys then values, every thread a share
    const auto load = [&](int tile) {
        constexpr int per_row = HD / 8, n = 2 * kKeys * per_row;
        const int c0 = cell0(tile);
        for (int x = tid; x < n; x += C::kThreads) {
            const int row = x / per_row, c = x - row * per_row;
            const int part = row >= kKeys, rr = row - part * kKeys;
            const int64_t cell = (int64_t) c0 + rr;
            const uint8_t* base = static_cast<const uint8_t*>(part ? cache.v : cache.k);
            const int64_t cs = part ? cache.vcs : cache.cs;
            uint4 out = make_uint4(0u, 0u, 0u, 0u);
            if (cell < cells) {
                const uint8_t* crow = base + cell * cs;
                if constexpr (C::kDirect) {
                    out = *reinterpret_cast<const uint4*>(crow + ((int64_t) h * HD + 8 * c) * 2);
                } else if constexpr (KF == (int) KvType::N4) {
                    const uint8_t* codes = crow + (int64_t) h * C::kRowB;
                    const uint8_t* scales = crow + scale_at;
                    out = kv4_decode8(*reinterpret_cast<const uint32_t*>(codes + 4 * c), scales[h * (HD / kKvGroup4) + c / 2]);
                } else if constexpr (KF == (int) KvType::F8) {
                    const uint2 w2 = *reinterpret_cast<const uint2*>(crow + (int64_t) h * HD + 8 * c);
                    const __half2 a0 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x & 0xffffu), __NV_E4M3));
                    const __half2 a1 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.x >> 16), __NV_E4M3));
                    const __half2 a2 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y & 0xffffu), __NV_E4M3));
                    const __half2 a3 = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w2.y >> 16), __NV_E4M3));
                    out = make_uint4(*reinterpret_cast<const unsigned*>(&a0), *reinterpret_cast<const unsigned*>(&a1),
                                     *reinterpret_cast<const unsigned*>(&a2), *reinterpret_cast<const unsigned*>(&a3));
                } else {   // int8: code times group scale, rounded to fp16 once like the sm_90 path
                    const uint2 w2 = *reinterpret_cast<const uint2*>(crow + (int64_t) h * HD + 8 * c);
                    const __half* scales = reinterpret_cast<const __half*>(crow + scale_at);
                    const __half sc = scales[h * (HD / kKvGroup) + (8 * c) / kKvGroup];
                    const __half2 sc2 = __half2(sc, sc), bias = __half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
                    const unsigned u0 = w2.x ^ 0x80808080u, u1 = w2.y ^ 0x80808080u;
                    unsigned q[4];
                    q[0] = __byte_perm(u0, 0x64646464u, 0x5140);
                    q[1] = __byte_perm(u0, 0x64646464u, 0x7362);
                    q[2] = __byte_perm(u1, 0x64646464u, 0x5140);
                    q[3] = __byte_perm(u1, 0x64646464u, 0x7362);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&q[k]), bias), sc2);
                        q[k] = *reinterpret_cast<const unsigned*>(&v);
                    }
                    out = make_uint4(q[0], q[1], q[2], q[3]);
                }
            }
            *reinterpret_cast<uint4*>(tile_kv + part * kKeys * HD + sw<kKeys>(rr, 8 * c)) = out;
        }
    };
    const bool computes = wp < active;
    int rlo[2] = {0, 0}, rhi[2] = {0, 0}, rrow[2] = {0, 0}, rhead[2] = {0, 0};
    bool rok[2] = {false, false};
    unsigned qf[KS][4] = {};
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    if (computes) {
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = wp * 16 + g + 8 * e;
            rok[e] = rr < P * G;
            rrow[e] = rok[e] ? first + rr % P : last;
            rhead[e] = h * G + (rok[e] ? rr / P : 0);
            const int p = (int) a.pos0 + rrow[e];
            rhi[e] = p;
            rlo[e] = W > 0 ? p - W + 1 : 0;
        }
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
                const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
                qf[ks][r] = h2(v.x, v.y);
            }
    }
    for (int tile = t0; tile <= t1; ++tile) {
        __syncthreads();   // every warp is done reading the previous tile
        load(tile);
        __syncthreads();
        if (!computes) continue;
        ada_tile_step<kKeys, kHalf>(tile, tile_kv, tile_kv + kKeys * HD, qf, rlo, rhi, lane, t, m, l, o);
    }
    if (!computes) return;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        if (!rok[e]) continue;
        const float inv = 1.f / L;
        float* out = a.out + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + 2 * t;
        const float* gt = a.gate + (size_t) rrow[e] * a.ld_gate + (size_t) rhead[e] * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) =
                make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                            o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
}

template <int KF, int kKeys>
void launch_ada(PromptArgs a, int rows, int G, cudaStream_t st) {
    using C = CfgAda<KF, kKeys>;
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);   // cs 0: the cells side by side
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kKeys != 0)
        throw std::runtime_error("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    // the cells a key may sit in: to the chunk's end (cells after it are not written yet)
    const int64_t cells = std::min<int64_t>(kv.cap, a.pos0 + rows);
    const int64_t scale_at = (int64_t) a.sh.n_kv * C::kRowB;   // a cell's scales after its codes (int8, NVFP4)
    const dim3 grid((unsigned) shape(a, rows, G, kConsumers));
    const auto kernel = a.sh.window == 0 ? attn_prompt_kernel_ada<KF, kKeys, true> : attn_prompt_kernel_ada<KF, kKeys, false>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) C::smem());
    kernel<<<grid, C::kThreads, C::smem(), st>>>(a, rows, cells, scale_at);
}

// ---- every warp computes, and the tiles stream in by cp.async while the ones before them are computed. A quantized cache is
// written out once as fp16 cells for the layer (stage_kv_to_fp16_kernel). A position gets the same bits whatever rows it runs with.
constexpr int kAdaWarps = 12, kAdaKeys = 32, kAdaStages = 4;

template <bool kHalf>
__global__ void __launch_bounds__(kAdaWarps * 32, 1) attn_prompt_stream_kernel(const PromptArgs a, int rows, int64_t cells, const uint8_t* __restrict__ kb,
                                                                               const uint8_t* __restrict__ vb, int64_t cs, int64_t vcs) {
    constexpr int KS = HD / 16, NT = HD / 8, TILE = 2 * kAdaKeys * HD * 2, NTH = kAdaWarps * 32;
    extern __shared__ __align__(1024) uint8_t sm[];
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, Wn = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5, g = lane >> 2, t = lane & 3;
    int h, j;
    bool big;
    ada_block_coords(a, blockIdx.x, sh.n_kv, h, j, big);
    const int top = big ? rows : a.split, per = big ? 16 * kAdaWarps / G : a.small;
    const int last = top - 1 - j * per, first = max(0, top - (j + 1) * per), P = last - first + 1;
    const bool computes = wp < (P * G + 15) / 16;
    const int kmax = (int) a.pos0 + last, kmin = Wn > 0 ? max(0, (int) a.pos0 + first - Wn + 1) : 0;
    const int t0 = kmin / kAdaKeys, t1 = kmax / kAdaKeys, cap = (int) a.kv.cap, kbase = kmin - kmin % cap;
    const auto load = [&](int tile) {
        if (tile <= t1) {
            int c0 = tile * kAdaKeys - kbase;
            c0 = c0 >= cap ? c0 - cap : c0;
            uint8_t* const st = sm + ((tile - t0) % kAdaStages) * TILE;
            __half* const dst = reinterpret_cast<__half*>(st);
#pragma unroll 1
            for (int x = tid; x < 2 * kAdaKeys * (HD / 8); x += NTH) {
                const int row = x / (HD / 8), c = x % (HD / 8), part = row >= kAdaKeys, rr = row - part * kAdaKeys;
                const int64_t cell = (int64_t) c0 + rr;
                const uint8_t* const src = (part ? vb + min(cell, cells - 1) * vcs : kb + min(cell, cells - 1) * cs) + (int64_t) h * HD * 2 + 16 * c;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(su32(dst + part * kAdaKeys * HD + sw<kAdaKeys>(rr, 8 * c))), "l"(src),
                             "r"(cell < cells ? 16 : 0) : "memory");
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    int rlo[2] = {0, 0}, rhi[2] = {0, 0};
    unsigned qf[KS][4] = {};
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < kAdaStages - 1; ++i) load(t0 + i);
    if (computes) {
        int rrow[2], rhead[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int rr = wp * 16 + g + 8 * e;
            const bool rok = rr < P * G;
            rrow[e] = rok ? first + rr % P : last;
            rhead[e] = h * G + (rok ? rr / P : 0);
            rhi[e] = (int) a.pos0 + rrow[e];
            rlo[e] = kHalf ? 0 : (Wn > 0 ? rhi[e] - Wn + 1 : 0);
        }
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int e = r & 1, d = ks * 16 + 2 * t + (r >> 1) * 8;
                const float2 v = *reinterpret_cast<const float2*>(a.q + ((size_t) rrow[e] * sh.n_head + rhead[e]) * HD + d);
                qf[ks][r] = h2(v.x, v.y);
            }
    }
    for (int tile = t0; tile <= t1; ++tile) {
        asm volatile("cp.async.wait_group %0;" ::"n"(kAdaStages - 2) : "memory");
        __syncthreads();   // the tile is in, and every warp is done with the one whose place the next copy takes
        load(tile + kAdaStages - 1);
        if (!computes) continue;
        const __half* const Kt = reinterpret_cast<const __half*>(sm + ((tile - t0) % kAdaStages) * TILE);
        ada_tile_step<kAdaKeys, kHalf>(tile, Kt, Kt + kAdaKeys * HD, qf, rlo, rhi, lane, t, m, l, o);
    }
    if (!computes) return;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const float L = qsum(l[e]);
        const int rr = wp * 16 + g + 8 * e;
        if (rr >= P * G) continue;
        const int rrow = first + rr % P, rhead = h * G + rr / P;
        const float inv = 1.f / L;
        float* const out = a.out + ((size_t) rrow * sh.n_head + rhead) * HD + 2 * t;
        const float* const gt = a.gate + (size_t) rrow * a.ld_gate + (size_t) rhead * HD + 2 * t;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            const float2 gv = *reinterpret_cast<const float2*>(gt + dt * 8);
            *reinterpret_cast<float2*>(out + dt * 8) = make_float2(o[dt][2 * e] * inv * (1.0f / (1.0f + expf(-gv.x))),
                                                                   o[dt][2 * e + 1] * inv * (1.0f / (1.0f + expf(-gv.y))));
        }
    }
}

// The streaming kernel, a quantized cache's cells written out into `ks`, `vs` (`bytes` each) first. False when they do not fit there.
template <int KF>
bool launch_ada_stream(PromptArgs a, int rows, int G, void* ks, void* vs, size_t bytes, cudaStream_t st) {
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD), wide = (int64_t) a.sh.n_kv * HD * 2;
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kAdaKeys != 0) return false;
    const int64_t cells = std::min<int64_t>(kv.cap, a.pos0 + rows);
    const uint8_t *kb = static_cast<const uint8_t*>(kv.k), *vb = static_cast<const uint8_t*>(kv.v);
    int64_t cs = kv.cs, vcs = kv.vcs;
    if constexpr (KF != (int) KvType::F16) {
        if (ks == nullptr || vs == nullptr || (size_t) (cells * wide) > bytes) return false;
        const dim3 sgrid((unsigned) ((cells * a.sh.n_kv * (HD / 8) + 255) / 256), 2);
        stage_kv_to_fp16_kernel<KF><<<sgrid, 256, 0, st>>>(kb, cs, vb, vcs, static_cast<__half*>(ks), static_cast<__half*>(vs), (int) cells, a.sh.n_kv);
        kb = static_cast<const uint8_t*>(ks), vb = static_cast<const uint8_t*>(vs), cs = vcs = wide;
    }
    const dim3 grid((unsigned) shape(a, rows, G, kAdaWarps));
    constexpr int smem = kAdaStages * 2 * kAdaKeys * HD * 2;
    const auto kernel = a.sh.window == 0 ? attn_prompt_stream_kernel<true> : attn_prompt_stream_kernel<false>;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    kernel<<<grid, kAdaWarps * 32, smem, st>>>(a, rows, cells, kb, vb, cs, vcs);
    return true;
}
