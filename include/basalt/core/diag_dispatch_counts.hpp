// Local PR #4066 diagnostic instrumentation (not for upstream): host-side dispatch counters.
// Enabled by BASALT_DISPATCH_COUNTS=<file>: each process appends "name count" lines at exit.
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace basalt::diag_dispatch {

static std::atomic<std::uint64_t> g_counts[128];

enum Id : int {
    hc_read_T1_xq, hc_read_T2_4_xq, hc_read_T5_8_xq, hc_read_T9_16_xq, hc_read_T17p_xq,
    hc_read_no_xq, hc_launch_grouped_up_q8, hc_launch_grouped_up, hc_launch_native_q8_1,
    hc_fused_q8_true, hc_fused_q8_false_xq,
    gate_up_small, gate_up_smallbulk, gate_up_mid, gate_up_gate, gate_up_midcompact, gate_up_compact, gate_up_mxfp8,
    gate_up_pairs_le8, gate_up_pairs_9_192, gate_up_pairs_193_1024, gate_up_pairs_1025p, gate_up_calls,
    down_small, down_bulk128, down_bulk64t16, down_256, down_wide256, down_compact, down_wide, down_mxfp8,
    down_pairs_le16, down_pairs_17_128, down_pairs_129_1024, down_pairs_1025p, down_calls,
    fops_calls, fops_pairs_le8, fops_pairs_9_192, fops_pairs_193_1024, fops_pairs_1025p, fops_T1, fops_T2_8, fops_T9p,
    rmoe_calls, rmoe_pairs_le8, rmoe_pairs_9_192, rmoe_pairs_193_1024, rmoe_pairs_1025p, rmoe_T1, rmoe_T2_8, rmoe_T9p,
    dense_sk_calls, dense_sk_ncols_1_4, dense_sk_ncols_5_8, dense_sk_ncols_9p, dense_sk_nin_2048, dense_sk_nin_4096,
    kCount
};

inline const char* const kNames[] = {
    "hc_read_T1_xq", "hc_read_T2_4_xq", "hc_read_T5_8_xq", "hc_read_T9_16_xq", "hc_read_T17p_xq",
    "hc_read_no_xq", "hc_launch_grouped_up_q8", "hc_launch_grouped_up", "hc_launch_native_q8_1",
    "hc_fused_q8_true", "hc_fused_q8_false_xq",
    "gate_up_small", "gate_up_smallbulk", "gate_up_mid", "gate_up_gate", "gate_up_midcompact", "gate_up_compact", "gate_up_mxfp8",
    "gate_up_pairs_le8", "gate_up_pairs_9_192", "gate_up_pairs_193_1024", "gate_up_pairs_1025p", "gate_up_calls",
    "down_small", "down_bulk128", "down_bulk64t16", "down_256", "down_wide256", "down_compact", "down_wide", "down_mxfp8",
    "down_pairs_le16", "down_pairs_17_128", "down_pairs_129_1024", "down_pairs_1025p", "down_calls",
    "fops_calls", "fops_pairs_le8", "fops_pairs_9_192", "fops_pairs_193_1024", "fops_pairs_1025p", "fops_T1", "fops_T2_8", "fops_T9p",
    "rmoe_calls", "rmoe_pairs_le8", "rmoe_pairs_9_192", "rmoe_pairs_193_1024", "rmoe_pairs_1025p", "rmoe_T1", "rmoe_T2_8", "rmoe_T9p",
    "dense_sk_calls", "dense_sk_ncols_1_4", "dense_sk_ncols_5_8", "dense_sk_ncols_9p", "dense_sk_nin_2048", "dense_sk_nin_4096",
};

inline void add(Id id, std::uint64_t v = 1) { g_counts[(int) id].fetch_add(v, std::memory_order_relaxed); }

struct Dumper {
    ~Dumper() {
        const char* path = std::getenv("BASALT_DISPATCH_COUNTS");
        if (path == nullptr || path[0] == '\0') return;
        FILE* f = std::fopen(path, "a");
        if (f == nullptr) return;
        for (int i = 0; i < (int) kCount; ++i) {
            const std::uint64_t v = g_counts[i].load(std::memory_order_relaxed);
            if (v != 0) std::fprintf(f, "%s %llu\n", kNames[i], (unsigned long long) v);
        }
        std::fclose(f);
    }
};
static Dumper g_dumper;

}  // namespace basalt::diag_dispatch
