// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/game.h>
#include <baremetal/timing.h>

#define GAME_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_game.c for zero-copy concurrent HETERO
GAME_HIDDEN uint32_t bm_game_pcores(void);
GAME_HIDDEN bm_status bm_game_cpu_zerosum_range(
    const float *a_in, float *x_out, float *y_out, float *diag_out,
    const bm_game_zerosum_params *params, uint32_t g0, uint32_t g1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *it_out);
GAME_HIDDEN bm_status bm_game_cpu_cfr_range(
    const uint32_t *node_meta_in, const uint32_t *edge_child_in,
    const float *edge_prob_in, const uint32_t *level_off_in,
    const uint32_t *infoset_meta_in, const float *payoffs_in, float *strat_out,
    float *diag_out, const bm_game_cfr_params *params, uint32_t g0, uint32_t g1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
GAME_HIDDEN bm_status bm_game_cpu_qre_range(
    const float *a_in, const float *b_in, float *x_out, float *y_out,
    float *diag_out, const bm_game_qre_params *params, uint32_t g0, uint32_t g1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *it_out);
GAME_HIDDEN bm_status bm_game_cpu_ce_range(
    const float *a_in, const float *b_in, float *mu_out, float *diag_out,
    const bm_game_ce_params *params, uint32_t g0, uint32_t g1, double *tot_out,
    double *aux_out, double *sc_out, double *ss_out, double *pk_out,
    uint32_t *it_out);
GAME_HIDDEN bm_status bm_game_cpu_replicator_range(
    const float *a_in, const float *x0_in, const float *b_in,
    const float *y0_in, const float *q1_in, const float *q2_in, float *x_out,
    float *y_out, float *diag_out, const bm_game_replicator_params *params,
    uint32_t g0, uint32_t g1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
GAME_HIDDEN bm_status bm_game_cpu_shapley_range(
    const float *data_in, const float *aux_in, float *phi_out,
    float *banzhaf_out, float *diag_out, const bm_game_shapley_params *params,
    uint32_t g0, uint32_t g1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);

#define GAME_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define GAME_POOL_KEEP 8u
#define GAME_SCRATCH_BUFS 6u
#define GAME_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define GAME_SUM_BYTES ((size_t)BM_GAME_SUMMARY_WORDS * sizeof(uint32_t))
#define GAME_ST_NONFINITE 1u
#define GAME_ST_RANGE 2u
#define GAME_ST_ARG 4u

#define GAME_HETERO_WINDOW 64u
#define GAME_HETERO_ALONE_TICK 32u
#define GAME_HETERO_MIN_FRAC 0.10
#define GAME_HETERO_MAX_FRAC 0.98
#define GAME_HETERO_HYSTERESIS 0.03
#define GAME_HETERO_RATE_ALPHA 0.50
#define GAME_HETERO_SNAP_RATIO 1.25

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_game_mode m)
{
    return m >= BM_GAME_AUTO && m <= BM_GAME_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// Device match, 4-byte alignment, bounds, and 32-bit offset wraparound guard.
static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct game_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} game_mtl_range;

static inline int mtl_ranges_overlap(game_mtl_range a, game_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const game_mtl_range *outs, size_t n_outs,
                              const game_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline uint32_t div_up(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_ARG || b == BM_ERR_ARG) return BM_ERR_ARG;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & GAME_ST_ARG) != 0u) return BM_ERR_ARG;
    if ((f & GAME_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & GAME_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline double merge_ssq_rms(float g_sc, float g_ss, double c_sc,
                                   double c_ss, size_t total_n)
{
    if (total_n == 0u) return 0.0;
    double a_sc = (double)g_sc, a_ss = (double)g_ss;
    if (!isfinite(a_sc) || !isfinite(a_ss) || !isfinite(c_sc) ||
        !isfinite(c_ss)) {
        return 0.0;
    }
    if (a_sc == 0.0) {
        return c_sc > 0.0 ? c_sc * sqrt(c_ss / (double)total_n) : 0.0;
    }
    if (c_sc == 0.0) return a_sc * sqrt(a_ss / (double)total_n);
    if (a_sc >= c_sc) {
        double r = c_sc / a_sc;
        return a_sc * sqrt((a_ss + c_ss * (r * r)) / (double)total_n);
    }
    double r = a_sc / c_sc;
    return c_sc * sqrt((c_ss + a_ss * (r * r)) / (double)total_n);
}

typedef struct game_out_stride {
    bm_game_buf buf;
    uint64_t item_bytes;
} game_out_stride;

// Finds the closest interior split s in [1, total - 1] such that every active
// writable output buffer starts on a 128-byte cache-line boundary at index s.
// Returns 0 when no aligned interior split exists (caller falls back cleanly
// to GPU-only).
static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const game_out_stride *outs,
                                           size_t n_outs)
{
    if (total <= 1u || frac <= 0.0 || frac >= 1.0) return 0u;
    // Also require every active writable buffer's base offset to be 128B aligned
    // when interior splits are considered (cleanly falls back on off = 4u).
    for (size_t k = 0u; k < n_outs; k++) {
        if (outs[k].buf.buf == NULL || outs[k].item_bytes == 0ull) continue;
        if ((outs[k].buf.off & 127u) != 0u) return 0u;
    }
    uint32_t target = (uint32_t)(frac * (double)total + 0.5);
    if (target < 1u) target = 1u;
    if (target >= total) target = total - 1u;

    for (uint32_t dist = 0u; dist < total; dist++) {
        uint32_t cands[2];
        uint32_t nc = 0u;
        if (dist == 0u) {
            cands[nc++] = target;
        } else {
            if (target + dist < total) cands[nc++] = target + dist;
            if (target > dist) cands[nc++] = target - dist;
        }
        for (uint32_t ci = 0u; ci < nc; ci++) {
            uint32_t s = cands[ci];
            int ok = 1;
            for (size_t k = 0u; k < n_outs; k++) {
                if (outs[k].buf.buf == NULL || outs[k].item_bytes == 0ull) {
                    continue;
                }
                id<MTLBuffer> mb = (__bridge id<MTLBuffer>)outs[k].buf.buf;
                uintptr_t addr = (uintptr_t)mb.contents + outs[k].buf.off +
                                 (uintptr_t)((uint64_t)s * outs[k].item_bytes);
                if ((addr & 127u) != 0u) {
                    ok = 0;
                    break;
                }
            }
            if (ok) return s;
        }
    }
    return 0u;
}

static inline const float *shared_f32_ro(bm_game_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline const uint32_t *shared_u32_ro(bm_game_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const uint32_t *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_game_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

// ---------------------------------------------------------------------------
// Host / Device Shared Parameter & Status Structs
// ---------------------------------------------------------------------------

typedef struct GameStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t aux_count;
    uint32_t reserved0;
    float total_val;
    float aux_val;
    float ssq_sc;
    float ssq_ss;
    float peak_val;
    float pad[7];
} GameStatHost;

_Static_assert(sizeof(GameStatHost) == 64u, "GameStatHost must be 64 B");

typedef struct ZsP {
    uint32_t g0, g1, m, n;
    uint32_t n_iters, algo, flags, mask;
    // mask bits: 1=has_diag, 2=need_met
    float eta, tol, pad0, pad1;
} ZsP;

typedef struct CfrTopoDev {
    uint32_t n_nodes, n_edges, n_levels, n_infosets;
    uint32_t total_actions, topo_bad, pad0, pad1;
    uint32_t is_node_off[BM_GAME_CFR_MAX_INFOSETS];
    uint32_t is_node_cnt[BM_GAME_CFR_MAX_INFOSETS];
    uint32_t info_level[BM_GAME_CFR_MAX_INFOSETS];
    uint32_t is_nodes[BM_GAME_CFR_MAX_NODES];
    float reach_c[BM_GAME_CFR_MAX_NODES];
} CfrTopoDev;

typedef struct CfrP {
    uint32_t g0, g1, n_nodes, n_edges;
    uint32_t n_levels, n_infosets, total_actions, n_iters;
    uint32_t algo, flags, mask, pad0;
    // mask bits: 1=has_diag, 2=need_met
    float dcfr_alpha, dcfr_beta, dcfr_gamma, pad1;
} CfrP;

typedef struct QreP {
    uint32_t g0, g1, m, n;
    uint32_t n_steps, max_newton, flags, mask;
    // mask bits: 1=has_diag, 2=need_met
    float lambda_max, tol, damping, pad0;
} QreP;

typedef struct CeP {
    uint32_t g0, g1, m, n;
    uint32_t n_iters, algo, flags, mask;
    // mask bits: 1=has_diag, 2=need_met
    float welfare_weight, tol, step_scale, pad0;
} CeP;

typedef struct RepP {
    uint32_t g0, g1, m, n;
    uint32_t n_steps, rep_mode, mask, pad0;
    // mask bits: 1=has_q1, 2=has_q2, 4=has_diag, 8=need_met
    float dt, mut_rate, pad1, pad2;
} RepP;

typedef struct ShapP {
    uint32_t g0, g1, n_players, n_samples;
    uint32_t coop_mode, mask, seed_lo, seed_hi;
    // mask bits: 1=has_aux, 2=has_banzhaf, 4=has_diag, 8=need_met
    float quota, synergy_scale, inv_bz, pad0;
    float w_sh[24];
    float cp[24];
    float cm[24];
} ShapP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute Metal Shader Source (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *game_metal_source_part1(void)
{
    return @""
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE     = 2u;\n"
        "constant uint ST_ARG       = 4u;\n"
        "constant float F_FLT_MIN   = 1.17549435e-38f;\n"
        "constant uint PHILOX_M0    = 0xD2511F53u;\n"
        "constant uint PHILOX_M1    = 0xCD9E8D57u;\n"
        "constant uint PHILOX_W0    = 0x9E3779B9u;\n"
        "constant uint PHILOX_W1    = 0xBB67AE85u;\n"
        "constant uint MC_CHUNK     = 32u;\n"
        "\n"
        "struct GameStatDev {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint aux_count;\n"
        "    uint reserved0;\n"
        "    float total_val;\n"
        "    float aux_val;\n"
        "    float ssq_sc;\n"
        "    float ssq_ss;\n"
        "    float peak_val;\n"
        "    float pad[7];\n"
        "};\n"
        "\n"
        "struct ZsP {\n"
        "    uint g0, g1, m, n;\n"
        "    uint n_iters, algo, flags, mask;\n"
        "    float eta, tol, pad0, pad1;\n"
        "};\n"
        "\n"
        "struct CfrTopoDev {\n"
        "    uint n_nodes, n_edges, n_levels, n_infosets;\n"
        "    uint total_actions, topo_bad, pad0, pad1;\n"
        "    uint is_node_off[256];\n"
        "    uint is_node_cnt[256];\n"
        "    uint info_level[256];\n"
        "    uint is_nodes[512];\n"
        "    float reach_c[512];\n"
        "};\n"
        "\n"
        "struct CfrP {\n"
        "    uint g0, g1, n_nodes, n_edges;\n"
        "    uint n_levels, n_infosets, total_actions, n_iters;\n"
        "    uint algo, flags, mask, pad0;\n"
        "    float dcfr_alpha, dcfr_beta, dcfr_gamma, pad1;\n"
        "};\n"
        "\n"
        "struct QreP {\n"
        "    uint g0, g1, m, n;\n"
        "    uint n_steps, max_newton, flags, mask;\n"
        "    float lambda_max, tol, damping, pad0;\n"
        "};\n"
        "\n"
        "struct CeP {\n"
        "    uint g0, g1, m, n;\n"
        "    uint n_iters, algo, flags, mask;\n"
        "    float welfare_weight, tol, step_scale, pad0;\n"
        "};\n"
        "\n"
        "struct RepP {\n"
        "    uint g0, g1, m, n;\n"
        "    uint n_steps, rep_mode, mask, pad0;\n"
        "    float dt, mut_rate, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct ShapP {\n"
        "    uint g0, g1, n_players, n_samples;\n"
        "    uint coop_mode, mask, seed_lo, seed_hi;\n"
        "    float quota, synergy_scale, inv_bz, pad0;\n"
        "    float w_sh[24];\n"
        "    float cp[24];\n"
        "    float cm[24];\n"
        "};\n"
        "\n"
        "inline void st_set_flag(device GameStatDev *st, uint bit) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bit, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "inline void st_max_it(device GameStatDev *st, uint v) {\n"
        "    atomic_fetch_max_explicit(&st->max_iters, v, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "inline void ssq_add_f(thread float &sc, thread float &ss, float v) {\n"
        "    float av = fabs(v);\n"
        "    if (av == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = av; ss = 1.0f; }\n"
        "    else if (av <= sc) { float r = av / sc; ss += r * r; }\n"
        "    else { float r = sc / av; ss = 1.0f + ss * (r * r); sc = av; }\n"
        "}\n"
        "\n"
        "inline void ssq_merge_f(thread float &sc, thread float &ss, float bsc, float bss) {\n"
        "    if (bsc == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = bsc; ss = bss; }\n"
        "    else if (bsc <= sc) { float r = bsc / sc; ss += bss * (r * r); }\n"
        "    else { float r = sc / bsc; ss = bss + ss * (r * r); sc = bsc; }\n"
        "}\n"
        "\n"
        "inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "\n"
        "inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 t = df_two_sum(a.x, b);\n"
        "    return df_two_sum(t.x, a.y + t.y);\n"
        "}\n"
        "\n"
        "inline float2 df_add_df(float2 a, float2 b) {\n"
        "    float2 t = df_two_sum(a.x, b.x);\n"
        "    return df_two_sum(t.x, t.y + a.y + b.y);\n"
        "}\n"
        "\n"
        "inline float sub16_sum(float v) {\n"
        "    v += simd_shuffle_xor(v, 8);\n"
        "    v += simd_shuffle_xor(v, 4);\n"
        "    v += simd_shuffle_xor(v, 2);\n"
        "    v += simd_shuffle_xor(v, 1);\n"
        "    return v;\n"
        "}\n"
        "\n"
        "inline float sub16_max(float v) {\n"
        "    v = fmax(v, simd_shuffle_xor(v, 8));\n"
        "    v = fmax(v, simd_shuffle_xor(v, 4));\n"
        "    v = fmax(v, simd_shuffle_xor(v, 2));\n"
        "    v = fmax(v, simd_shuffle_xor(v, 1));\n"
        "    return v;\n"
        "}\n"
        "\n"
        "inline float sub16_min(float v) {\n"
        "    v = fmin(v, simd_shuffle_xor(v, 8));\n"
        "    v = fmin(v, simd_shuffle_xor(v, 4));\n"
        "    v = fmin(v, simd_shuffle_xor(v, 2));\n"
        "    v = fmin(v, simd_shuffle_xor(v, 1));\n"
        "    return v;\n"
        "}\n"
        "\n"
        "inline bool sub16_any(bool b) {\n"
        "    uint u = b ? 1u : 0u;\n"
        "    u |= simd_shuffle_xor(u, 8);\n"
        "    u |= simd_shuffle_xor(u, 4);\n"
        "    u |= simd_shuffle_xor(u, 2);\n"
        "    u |= simd_shuffle_xor(u, 1);\n"
        "    return u != 0u;\n"
        "}\n"
        "\n"
        "inline uint4 philox4x32_10(uint c0, uint c1, uint c2, uint c3, uint k0, uint k1) {\n"
        "    for (uint s = 0u; s < 10u; s++) {\n"
        "        uint hi0 = mulhi(PHILOX_M0, c0);\n"
        "        uint lo0 = PHILOX_M0 * c0;\n"
        "        uint hi1 = mulhi(PHILOX_M1, c2);\n"
        "        uint lo1 = PHILOX_M1 * c2;\n"
        "        c0 = hi1 ^ c1 ^ k0;\n"
        "        c1 = lo1;\n"
        "        c2 = hi0 ^ c3 ^ k1;\n"
        "        c3 = lo0;\n"
        "        k0 += PHILOX_W0;\n"
        "        k1 += PHILOX_W1;\n"
        "    }\n"
        "    return uint4(c0, c1, c2, c3);\n"
        "}\n"
        "\n"
        "kernel void k_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                       constant uint &n [[buffer(1)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void k_reduce_batch_met(device const float *met [[buffer(0)]],\n"
        "                               device GameStatDev *st [[buffer(1)]],\n"
        "                               constant uint4 &meta [[buffer(2)]],\n"
        "                               uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint cnt = meta.x;\n"
        "    float tot = 0.0f, aux = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint i = tid; i < cnt; i += 32u) {\n"
        "        tot += met[i * 5u + 0u];\n"
        "        float ax = met[i * 5u + 1u];\n"
        "        if (ax > aux) aux = ax;\n"
        "        ssq_merge_f(sc, ss, met[i * 5u + 2u], met[i * 5u + 3u]);\n"
        "        float pkv = met[i * 5u + 4u];\n"
        "        if (pkv > pk) pk = pkv;\n"
        "    }\n"
        "    float gtot = simd_sum(tot);\n"
        "    float gaux = simd_max(aux);\n"
        "    float gpk = simd_max(pk);\n"
        "    threadgroup float s_sc[32], s_ss[32];\n"
        "    s_sc[tid] = sc; s_ss[tid] = ss;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float fsc = 0.0f, fss = 0.0f;\n"
        "        for (uint k = 0u; k < 32u; k++) ssq_merge_f(fsc, fss, s_sc[k], s_ss[k]);\n"
        "        st->total_val = gtot;\n"
        "        st->aux_val = gaux;\n"
        "        st->ssq_sc = fsc;\n"
        "        st->ssq_ss = fss;\n"
        "        st->peak_val = gpk;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(device GameStatDev *st [[buffer(0)]],\n"
        "                            device uint *summary [[buffer(1)]],\n"
        "                            constant uint2 &meta [[buffer(2)]]) {\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float scode = ((fl & ST_NONFINITE) != 0u) ? 1.0f : (((fl & ST_RANGE) != 0u) ? 2.0f : 0.0f);\n"
        "    float rms = 0.0f;\n"
        "    if (meta.y > 0u && st->ssq_sc > 0.0f && isfinite(st->ssq_sc) && isfinite(st->ssq_ss)) {\n"
        "        rms = st->ssq_sc * sqrt(st->ssq_ss / float(meta.y));\n"
        "    }\n"
        "    summary[0] = as_type<uint>(st->total_val);\n"
        "    summary[1] = as_type<uint>(st->aux_val);\n"
        "    summary[2] = as_type<uint>(st->peak_val);\n"
        "    summary[3] = as_type<uint>(scode);\n"
        "    summary[4] = meta.x;\n"
        "    summary[5] = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
        "    summary[6] = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "    summary[7] = 0u;\n"
        "    summary[8] = as_type<uint>(st->ssq_sc);\n"
        "    summary[9] = as_type<uint>(st->ssq_ss);\n"
        "    summary[10] = as_type<uint>(rms);\n"
        "    summary[11] = fl;\n"
        "}\n"
        "\n"
        "// ===========================================================================\n"
        "// PILLAR 1: Batched Zero-Sum Matrix Game (OMWU / RM+)\n"
        "// ===========================================================================\n"
        "\n"
        "// 2 games per 32-thread simdgroup for m <= 16 && n <= 16 (100% SIMD occupancy).\n"
        "// All 32 threads execute every barrier uniformly (odd batch tail clamped).\n"
        "kernel void k_zs_sg16(device const float *a_in [[buffer(0)]],\n"
        "                      device float *x_out [[buffer(1)]],\n"
        "                      device float *y_out [[buffer(2)]],\n"
        "                      device float *diag_out [[buffer(3)]],\n"
        "                      device float *met [[buffer(4)]],\n"
        "                      device GameStatDev *st [[buffer(5)]],\n"
        "                      constant ZsP &p [[buffer(6)]],\n"
        "                      uint tid [[thread_position_in_threadgroup]],\n"
        "                      uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint sub = tid >> 4;\n"
        "    uint l = tid & 15u;\n"
        "    uint local_g = tgid * 2u + sub;\n"
        "    uint cnt = p.g1 - p.g0;\n"
        "    if (tgid * 2u >= cnt) return;\n"
        "    bool active = (local_g < cnt);\n"
        "    uint safe_lg = active ? local_g : (cnt - 1u);\n"
        "    uint g = p.g0 + safe_lg;\n"
        "    uint m = p.m, n = p.n, mn = m * n;\n"
        "\n"
        "    threadgroup float an[2][16 * 17];\n"
        "    threadgroup float tx[2][16];\n"
        "    threadgroup float ty[2][16];\n"
        "\n"
        "    device const float *ag = a_in + size_t(g) * size_t(mn);\n"
        "    float lmin = INFINITY, lmax = -INFINITY;\n"
        "    bool nf = false;\n"
        "    for (uint idx = l; idx < mn; idx += 16u) {\n"
        "        float v = ag[idx];\n"
        "        if (!isfinite(v)) nf = true;\n"
        "        else {\n"
        "            lmin = fmin(lmin, v);\n"
        "            lmax = fmax(lmax, v);\n"
        "        }\n"
        "    }\n"
        "    bool sub_bad = sub16_any(nf);\n"
        "    if (sub_bad && active && l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "    if (simd_all(sub_bad)) return;\n"
        "\n"
        "    float amin = sub16_min(lmin);\n"
        "    float amax = sub16_max(lmax);\n"
        "    float half_span = sub_bad ? 0.0f : (0.5f * (amax - amin));\n"
        "    float mid = sub_bad ? 0.0f : (0.5f * (amax + amin));\n"
        "    if (!isfinite(half_span) || !isfinite(mid)) {\n"
        "        half_span = 0.5f * amax - 0.5f * amin;\n"
        "        mid = 0.5f * amax + 0.5f * amin;\n"
        "    }\n"
        "\n"
        "    float inv_m = 1.0f / float(m);\n"
        "    float inv_n = 1.0f / float(n);\n"
        "    float x = (l < m) ? inv_m : 0.0f;\n"
        "    float y = (l < n) ? inv_n : 0.0f;\n"
        "    float xb = 0.0f, yb = 0.0f;\n"
        "    float u = 0.0f, w = 0.0f, gxp = 0.0f, gyp = 0.0f;\n"
        "    uint used_it = 1u;\n"
        "    bool trivial = sub_bad || !(half_span >= F_FLT_MIN);\n"
        "\n"
        "    for (uint idx = l; idx < mn; idx += 16u) {\n"
        "        uint r = idx / n, c = idx - r * n;\n"
        "        an[sub][r * 17u + c] = trivial ? 0.0f : ((ag[idx] - mid) / half_span);\n"
        "    }\n"
        "    tx[sub][l] = x;\n"
        "    ty[sub][l] = y;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    if (trivial) {\n"
        "        xb = x; yb = y;\n"
        "    }\n"
        "    if (!simd_all(trivial)) {\n"
        "        bool is_rm = (p.algo == 1u);\n"
        "        bool last_it = ((p.flags & 1u) != 0u);\n"
        "        bool uni_avg = ((p.flags & 2u) != 0u);\n"
        "        bool fix_it = ((p.flags & 4u) != 0u);\n"
        "        float w_sum = 0.0f;\n"
        "        bool done = trivial;\n"
        "\n"
        "        if (!is_rm) {\n"
        "            for (uint it = 0u; it < p.n_iters; it++) {\n"
        "                if (!done) used_it = it + 1u;\n"
        "                float gx = 0.0f, gy = 0.0f;\n"
        "                if (!done && l < m) {\n"
        "                    uint row_o = l * 17u;\n"
        "                    for (uint c = 0u; c < n; c++) gx += an[sub][row_o + c] * ty[sub][c];\n"
        "                }\n"
        "                if (!done && l < n) {\n"
        "                    for (uint r = 0u; r < m; r++) gy += an[sub][r * 17u + l] * tx[sub][r];\n"
        "                }\n"
        "                if (!done) {\n"
        "                    if (it == 0u) {\n"
        "                        if (l < m) { u -= p.eta * gx; gxp = gx; }\n"
        "                        if (l < n) { w += p.eta * gy; gyp = gy; }\n"
        "                    } else {\n"
        "                        if (l < m) { u -= p.eta * (2.0f * gx - gxp); gxp = gx; }\n"
        "                        if (l < n) { w += p.eta * (2.0f * gy - gyp); gyp = gy; }\n"
        "                    }\n"
        "                    if (sub16_any((l < m && !isfinite(u)) || (l < n && !isfinite(w)))) {\n"
        "                        sub_bad = true; done = true;\n"
        "                        if (active && l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "                    }\n"
        "                }\n"
        "                if (!done) {\n"
        "                    float umx = sub16_max(l < m ? u : -INFINITY);\n"
        "                    float wmx = sub16_max(l < n ? w : -INFINITY);\n"
        "                    if (l < m) { float d = u - umx; u = d < -60.0f ? -60.0f : d; }\n"
        "                    if (l < n) { float d = w - wmx; w = d < -60.0f ? -60.0f : d; }\n"
        "                    float ex = (l < m) ? exp(u) : 0.0f;\n"
        "                    float ey = (l < n) ? exp(w) : 0.0f;\n"
        "                    float sx = sub16_sum(ex);\n"
        "                    float sy = sub16_sum(ey);\n"
        "                    if (!isfinite(sx) || sx <= 0.0f || !isfinite(sy) || sy <= 0.0f) {\n"
        "                        sub_bad = true; done = true;\n"
        "                        if (active && l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "                    } else {\n"
        "                        x = (l < m) ? (ex / sx) : 0.0f;\n"
        "                        y = (l < n) ? (ey / sy) : 0.0f;\n"
        "                        tx[sub][l] = x;\n"
        "                        ty[sub][l] = y;\n"
        "                        float wt = uni_avg ? 1.0f : float(it + 1u);\n"
        "                        w_sum += wt;\n"
        "                        xb += wt * x;\n"
        "                        yb += wt * y;\n"
        "                    }\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "                if (!fix_it && p.tol > 0.0f && ((it + 1u) & 15u) == 0u) {\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (!done) {\n"
        "                        tx[sub][l] = xb / w_sum;\n"
        "                        ty[sub][l] = yb / w_sum;\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (!done) {\n"
        "                        float ay = 0.0f, xa = 0.0f;\n"
        "                        if (l < m) {\n"
        "                            uint row_o = l * 17u;\n"
        "                            for (uint c = 0u; c < n; c++) ay += an[sub][row_o + c] * ty[sub][c];\n"
        "                        }\n"
        "                        if (l < n) {\n"
        "                            for (uint r = 0u; r < m; r++) xa += an[sub][r * 17u + l] * tx[sub][r];\n"
        "                        }\n"
        "                        float lo = sub16_min(l < m ? ay : INFINITY);\n"
        "                        float hi = sub16_max(l < n ? xa : -INFINITY);\n"
        "                        tx[sub][l] = x;\n"
        "                        ty[sub][l] = y;\n"
        "                        if ((hi - lo) * half_span <= p.tol) done = true;\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                if (simd_all(done)) break;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint it = 0u; it < p.n_iters; it++) {\n"
        "                if (!done) {\n"
        "                    used_it = it + 1u;\n"
        "                    float rp = (l < m) ? (u + gxp) : 0.0f;\n"
        "                    if (rp < 0.0f) rp = 0.0f;\n"
        "                    float rsum = sub16_sum(rp);\n"
        "                    x = (l < m) ? (rsum > 0.0f ? (rp / rsum) : inv_m) : 0.0f;\n"
        "                    tx[sub][l] = x;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (!done) {\n"
        "                    float gy = 0.0f;\n"
        "                    if (l < n) {\n"
        "                        for (uint r = 0u; r < m; r++) gy += an[sub][r * 17u + l] * tx[sub][r];\n"
        "                    }\n"
        "                    float vy = sub16_sum(l < n ? y * gy : 0.0f);\n"
        "                    float cp = 0.0f;\n"
        "                    if (l < n) {\n"
        "                        float inst_y = gy - vy;\n"
        "                        float r = w + inst_y;\n"
        "                        w = r > 0.0f ? r : 0.0f;\n"
        "                        gyp = inst_y;\n"
        "                        cp = w + inst_y;\n"
        "                        if (cp < 0.0f) cp = 0.0f;\n"
        "                    }\n"
        "                    float csum = sub16_sum(cp);\n"
        "                    y = (l < n) ? (csum > 0.0f ? (cp / csum) : inv_n) : 0.0f;\n"
        "                    ty[sub][l] = y;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (!done) {\n"
        "                    float gx = 0.0f;\n"
        "                    if (l < m) {\n"
        "                        uint row_o = l * 17u;\n"
        "                        for (uint c = 0u; c < n; c++) gx += an[sub][row_o + c] * ty[sub][c];\n"
        "                    }\n"
        "                    float vx = sub16_sum(l < m ? x * gx : 0.0f);\n"
        "                    if (l < m) {\n"
        "                        float inst_x = vx - gx;\n"
        "                        float r = u + inst_x;\n"
        "                        u = r > 0.0f ? r : 0.0f;\n"
        "                        gxp = inst_x;\n"
        "                    }\n"
        "                    float wt = uni_avg ? 1.0f : float(it + 1u);\n"
        "                    w_sum += wt;\n"
        "                    xb += wt * x;\n"
        "                    yb += wt * y;\n"
        "                }\n"
        "\n"
        "                if (!fix_it && p.tol > 0.0f && ((it + 1u) & 15u) == 0u) {\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (!done) {\n"
        "                        tx[sub][l] = xb / w_sum;\n"
        "                        ty[sub][l] = yb / w_sum;\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (!done) {\n"
        "                        float ay = 0.0f, xa = 0.0f;\n"
        "                        if (l < m) {\n"
        "                            uint row_o = l * 17u;\n"
        "                            for (uint c = 0u; c < n; c++) ay += an[sub][row_o + c] * ty[sub][c];\n"
        "                        }\n"
        "                        if (l < n) {\n"
        "                            for (uint r = 0u; r < m; r++) xa += an[sub][r * 17u + l] * tx[sub][r];\n"
        "                        }\n"
        "                        float lo = sub16_min(l < m ? ay : INFINITY);\n"
        "                        float hi = sub16_max(l < n ? xa : -INFINITY);\n"
        "                        tx[sub][l] = x;\n"
        "                        ty[sub][l] = y;\n"
        "                        if ((hi - lo) * half_span <= p.tol) done = true;\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                if (simd_all(done)) break;\n"
        "            }\n"
        "        }\n"
        "        if (!trivial && !sub_bad) {\n"
        "            if (last_it) { xb = x; yb = y; }\n"
        "            else {\n"
        "                float sx = sub16_sum(l < m ? xb : 0.0f);\n"
        "                float sy = sub16_sum(l < n ? yb : 0.0f);\n"
        "                xb = (l < m) ? (xb / sx) : 0.0f;\n"
        "                yb = (l < n) ? (yb / sy) : 0.0f;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Exact unnormalized duality gap certificate.\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tx[sub][l] = xb;\n"
        "    ty[sub][l] = yb;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (!active || sub_bad) return;\n"
        "    float ay = 0.0f, xa = 0.0f;\n"
        "    if (l < m) {\n"
        "        for (uint c = 0u; c < n; c++) ay += ag[l * n + c] * ty[sub][c];\n"
        "    }\n"
        "    if (l < n) {\n"
        "        for (uint r = 0u; r < m; r++) xa += ag[r * n + l] * tx[sub][r];\n"
        "    }\n"
        "    if (sub16_any((l < m && !isfinite(ay)) || (l < n && !isfinite(xa)))) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    float v_lo = sub16_min(l < m ? ay : INFINITY);\n"
        "    float v_hi = sub16_max(l < n ? xa : -INFINITY);\n"
        "    float v_game = sub16_sum(l < m ? xb * ay : 0.0f);\n"
        "    float gap = v_hi - v_lo;\n"
        "    if (!isfinite(v_game) || !isfinite(gap)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    if (gap < 0.0f) gap = 0.0f;\n"
        "\n"
        "    if (l < m) x_out[size_t(g) * size_t(m) + l] = xb;\n"
        "    if (l < n) y_out[size_t(g) * size_t(n) + l] = yb;\n"
        "    if (l == 0u) {\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            device float *dg = diag_out + size_t(g) * 4u;\n"
        "            dg[0] = v_game; dg[1] = v_lo; dg[2] = v_hi; dg[3] = gap;\n"
        "        }\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            st_max_it(st, used_it);\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float v = tx[sub][i];\n"
        "                ssq_add_f(sc, ss, v);\n"
        "                pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            for (uint c = 0u; c < n; c++) {\n"
        "                float v = ty[sub][c];\n"
        "                ssq_add_f(sc, ss, v);\n"
        "                pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            device float *mo = met + size_t(local_g) * 5u;\n"
        "            mo[0] = v_game; mo[1] = gap; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1 game per 32-thread simdgroup for m <= 32 && n <= 32.\n"
        "kernel void k_zs_sg32(device const float *a_in [[buffer(0)]],\n"
        "                      device float *x_out [[buffer(1)]],\n"
        "                      device float *y_out [[buffer(2)]],\n"
        "                      device float *diag_out [[buffer(3)]],\n"
        "                      device float *met [[buffer(4)]],\n"
        "                      device GameStatDev *st [[buffer(5)]],\n"
        "                      constant ZsP &p [[buffer(6)]],\n"
        "                      uint l [[thread_position_in_threadgroup]],\n"
        "                      uint local_g [[threadgroup_position_in_grid]]) {\n"
        "    uint cnt = p.g1 - p.g0;\n"
        "    if (local_g >= cnt) return;\n"
        "    uint g = p.g0 + local_g;\n"
        "    uint m = p.m, n = p.n, mn = m * n;\n"
        "\n"
        "    threadgroup float an[32 * 33];\n"
        "    threadgroup float tx[32];\n"
        "    threadgroup float ty[32];\n"
        "\n"
        "    device const float *ag = a_in + size_t(g) * size_t(mn);\n"
        "    float lmin = INFINITY, lmax = -INFINITY;\n"
        "    bool nf = false;\n"
        "    for (uint idx = l; idx < mn; idx += 32u) {\n"
        "        float v = ag[idx];\n"
        "        if (!isfinite(v)) nf = true;\n"
        "        else { lmin = fmin(lmin, v); lmax = fmax(lmax, v); }\n"
        "    }\n"
        "    if (simd_any(nf)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    float amin = simd_min(lmin);\n"
        "    float amax = simd_max(lmax);\n"
        "    float half_span = 0.5f * (amax - amin);\n"
        "    float mid = 0.5f * (amax + amin);\n"
        "    if (!isfinite(half_span) || !isfinite(mid)) {\n"
        "        half_span = 0.5f * amax - 0.5f * amin;\n"
        "        mid = 0.5f * amax + 0.5f * amin;\n"
        "    }\n"
        "\n"
        "    float inv_m = 1.0f / float(m), inv_n = 1.0f / float(n);\n"
        "    float x = (l < m) ? inv_m : 0.0f;\n"
        "    float y = (l < n) ? inv_n : 0.0f;\n"
        "    float xb = 0.0f, yb = 0.0f, u = 0.0f, w = 0.0f, gxp = 0.0f, gyp = 0.0f;\n"
        "    uint used_it = 1u;\n"
        "\n"
        "    if (!(half_span >= F_FLT_MIN)) {\n"
        "        xb = x; yb = y;\n"
        "    } else {\n"
        "        for (uint idx = l; idx < mn; idx += 32u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            an[r * 33u + c] = (ag[idx] - mid) / half_span;\n"
        "        }\n"
        "        tx[l] = x; ty[l] = y;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        bool is_rm = (p.algo == 1u);\n"
        "        bool last_it = ((p.flags & 1u) != 0u);\n"
        "        bool uni_avg = ((p.flags & 2u) != 0u);\n"
        "        bool fix_it = ((p.flags & 4u) != 0u);\n"
        "        float w_sum = 0.0f;\n"
        "\n"
        "        if (!is_rm) {\n"
        "            for (uint it = 0u; it < p.n_iters; it++) {\n"
        "                used_it = it + 1u;\n"
        "                float gx = 0.0f, gy = 0.0f;\n"
        "                if (l < m) {\n"
        "                    uint row_o = l * 33u;\n"
        "                    for (uint c = 0u; c < n; c++) gx += an[row_o + c] * ty[c];\n"
        "                }\n"
        "                if (l < n) {\n"
        "                    for (uint r = 0u; r < m; r++) gy += an[r * 33u + l] * tx[r];\n"
        "                }\n"
        "                if (it == 0u) {\n"
        "                    if (l < m) { u -= p.eta * gx; gxp = gx; }\n"
        "                    if (l < n) { w += p.eta * gy; gyp = gy; }\n"
        "                } else {\n"
        "                    if (l < m) { u -= p.eta * (2.0f * gx - gxp); gxp = gx; }\n"
        "                    if (l < n) { w += p.eta * (2.0f * gy - gyp); gyp = gy; }\n"
        "                }\n"
        "                if (simd_any((l < m && !isfinite(u)) || (l < n && !isfinite(w)))) {\n"
        "                    if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "                    return;\n"
        "                }\n"
        "                float umx = simd_max(l < m ? u : -INFINITY);\n"
        "                float wmx = simd_max(l < n ? w : -INFINITY);\n"
        "                if (l < m) { float d = u - umx; u = d < -60.0f ? -60.0f : d; }\n"
        "                if (l < n) { float d = w - wmx; w = d < -60.0f ? -60.0f : d; }\n"
        "                float ex = (l < m) ? exp(u) : 0.0f;\n"
        "                float ey = (l < n) ? exp(w) : 0.0f;\n"
        "                float sx = simd_sum(ex), sy = simd_sum(ey);\n"
        "                if (!isfinite(sx) || sx <= 0.0f || !isfinite(sy) || sy <= 0.0f) {\n"
        "                    if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "                    return;\n"
        "                }\n"
        "                x = (l < m) ? (ex / sx) : 0.0f;\n"
        "                y = (l < n) ? (ey / sy) : 0.0f;\n"
        "                tx[l] = x; ty[l] = y;\n"
        "                float wt = uni_avg ? 1.0f : float(it + 1u);\n"
        "                w_sum += wt;\n"
        "                xb += wt * x; yb += wt * y;\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "                if (!fix_it && p.tol > 0.0f && ((it + 1u) & 15u) == 0u) {\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    tx[l] = xb / w_sum; ty[l] = yb / w_sum;\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    float ay = 0.0f, xa = 0.0f;\n"
        "                    if (l < m) {\n"
        "                        uint row_o = l * 33u;\n"
        "                        for (uint c = 0u; c < n; c++) ay += an[row_o + c] * ty[c];\n"
        "                    }\n"
        "                    if (l < n) {\n"
        "                        for (uint r = 0u; r < m; r++) xa += an[r * 33u + l] * tx[r];\n"
        "                    }\n"
        "                    float lo = simd_min(l < m ? ay : INFINITY);\n"
        "                    float hi = simd_max(l < n ? xa : -INFINITY);\n"
        "                    tx[l] = x; ty[l] = y;\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if ((hi - lo) * half_span <= p.tol) break;\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint it = 0u; it < p.n_iters; it++) {\n"
        "                used_it = it + 1u;\n"
        "                float rp = (l < m) ? (u + gxp) : 0.0f;\n"
        "                if (rp < 0.0f) rp = 0.0f;\n"
        "                float rsum = simd_sum(rp);\n"
        "                x = (l < m) ? (rsum > 0.0f ? (rp / rsum) : inv_m) : 0.0f;\n"
        "                tx[l] = x;\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "                float gy = 0.0f;\n"
        "                if (l < n) {\n"
        "                    for (uint r = 0u; r < m; r++) gy += an[r * 33u + l] * tx[r];\n"
        "                }\n"
        "                float vy = simd_sum(l < n ? y * gy : 0.0f);\n"
        "                float cp = 0.0f;\n"
        "                if (l < n) {\n"
        "                    float inst_y = gy - vy;\n"
        "                    float r = w + inst_y;\n"
        "                    w = r > 0.0f ? r : 0.0f;\n"
        "                    gyp = inst_y;\n"
        "                    cp = w + inst_y;\n"
        "                    if (cp < 0.0f) cp = 0.0f;\n"
        "                }\n"
        "                float csum = simd_sum(cp);\n"
        "                y = (l < n) ? (csum > 0.0f ? (cp / csum) : inv_n) : 0.0f;\n"
        "                ty[l] = y;\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "                float gx = 0.0f;\n"
        "                if (l < m) {\n"
        "                    uint row_o = l * 33u;\n"
        "                    for (uint c = 0u; c < n; c++) gx += an[row_o + c] * ty[c];\n"
        "                }\n"
        "                float vx = simd_sum(l < m ? x * gx : 0.0f);\n"
        "                if (l < m) {\n"
        "                    float inst_x = vx - gx;\n"
        "                    float r = u + inst_x;\n"
        "                    u = r > 0.0f ? r : 0.0f;\n"
        "                    gxp = inst_x;\n"
        "                }\n"
        "                float wt = uni_avg ? 1.0f : float(it + 1u);\n"
        "                w_sum += wt;\n"
        "                xb += wt * x; yb += wt * y;\n"
        "\n"
        "                if (!fix_it && p.tol > 0.0f && ((it + 1u) & 15u) == 0u) {\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    tx[l] = xb / w_sum; ty[l] = yb / w_sum;\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    float ay = 0.0f, xa = 0.0f;\n"
        "                    if (l < m) {\n"
        "                        uint row_o = l * 33u;\n"
        "                        for (uint c = 0u; c < n; c++) ay += an[row_o + c] * ty[c];\n"
        "                    }\n"
        "                    if (l < n) {\n"
        "                        for (uint r = 0u; r < m; r++) xa += an[r * 33u + l] * tx[r];\n"
        "                    }\n"
        "                    float lo = simd_min(l < m ? ay : INFINITY);\n"
        "                    float hi = simd_max(l < n ? xa : -INFINITY);\n"
        "                    tx[l] = x; ty[l] = y;\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if ((hi - lo) * half_span <= p.tol) break;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (last_it) { xb = x; yb = y; }\n"
        "        else {\n"
        "            float sx = simd_sum(l < m ? xb : 0.0f);\n"
        "            float sy = simd_sum(l < n ? yb : 0.0f);\n"
        "            xb = (l < m) ? (xb / sx) : 0.0f;\n"
        "            yb = (l < n) ? (yb / sy) : 0.0f;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tx[l] = xb; ty[l] = yb;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float ay = 0.0f, xa = 0.0f;\n"
        "    if (l < m) { for (uint c = 0u; c < n; c++) ay += ag[l * n + c] * ty[c]; }\n"
        "    if (l < n) { for (uint r = 0u; r < m; r++) xa += ag[r * n + l] * tx[r]; }\n"
        "    if (simd_any((l < m && !isfinite(ay)) || (l < n && !isfinite(xa)))) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    float v_lo = simd_min(l < m ? ay : INFINITY);\n"
        "    float v_hi = simd_max(l < n ? xa : -INFINITY);\n"
        "    float v_game = simd_sum(l < m ? xb * ay : 0.0f);\n"
        "    float gap = v_hi - v_lo;\n"
        "    if (!isfinite(v_game) || !isfinite(gap)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    if (gap < 0.0f) gap = 0.0f;\n"
        "\n"
        "    if (l < m) x_out[size_t(g) * size_t(m) + l] = xb;\n"
        "    if (l < n) y_out[size_t(g) * size_t(n) + l] = yb;\n"
        "    if (l == 0u) {\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            device float *dg = diag_out + size_t(g) * 4u;\n"
        "            dg[0] = v_game; dg[1] = v_lo; dg[2] = v_hi; dg[3] = gap;\n"
        "        }\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            st_max_it(st, used_it);\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float v = tx[i]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            for (uint c = 0u; c < n; c++) {\n"
        "                float v = ty[c]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            device float *mo = met + size_t(local_g) * 5u;\n"
        "            mo[0] = v_game; mo[1] = gap; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1 game per 64-thread TG for 32 < max(m, n) <= 64.\n"
        "inline float tg64_sum(float v, uint tid, threadgroup float *s2) {\n"
        "    float s = simd_sum(v);\n"
        "    if ((tid & 31u) == 0u) s2[tid >> 5] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float res = s2[0] + s2[1];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return res;\n"
        "}\n"
        "\n"
        "inline float tg64_max(float v, uint tid, threadgroup float *s2) {\n"
        "    float s = simd_max(v);\n"
        "    if ((tid & 31u) == 0u) s2[tid >> 5] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float res = fmax(s2[0], s2[1]);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return res;\n"
        "}\n"
        "\n"
        "inline float tg64_min(float v, uint tid, threadgroup float *s2) {\n"
        "    float s = simd_min(v);\n"
        "    if ((tid & 31u) == 0u) s2[tid >> 5] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float res = fmin(s2[0], s2[1]);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return res;\n"
        "}\n"
        "\n"
        "inline bool tg64_any(bool b, uint tid, threadgroup uint *u2) {\n"
        "    uint s = simd_any(b) ? 1u : 0u;\n"
        "    if ((tid & 31u) == 0u) u2[tid >> 5] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    bool res = (u2[0] | u2[1]) != 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return res;\n"
        "}\n"
        "\n"
        "kernel void k_zs_tg64(device const float *a_in [[buffer(0)]],\n"
        "                      device float *x_out [[buffer(1)]],\n"
        "                      device float *y_out [[buffer(2)]],\n"
        "                      device float *diag_out [[buffer(3)]],\n"
        "                      device float *met [[buffer(4)]],\n"
        "                      device GameStatDev *st [[buffer(5)]],\n"
        "                      constant ZsP &p [[buffer(6)]],\n"
        "                      uint l [[thread_position_in_threadgroup]],\n"
        "                      uint local_g [[threadgroup_position_in_grid]]) {\n"
        "    uint cnt = p.g1 - p.g0;\n"
        "    if (local_g >= cnt) return;\n"
        "    uint g = p.g0 + local_g;\n"
        "    uint m = p.m, n = p.n, mn = m * n;\n"
        "\n"
        "    threadgroup float an[64 * 65];\n"
        "    threadgroup float tx[64], ty[64], s2[2];\n"
        "    threadgroup uint u2[2];\n"
        "\n"
        "    device const float *ag = a_in + size_t(g) * size_t(mn);\n"
        "    float lmin = INFINITY, lmax = -INFINITY;\n"
        "    bool nf = false;\n"
        "    for (uint idx = l; idx < mn; idx += 64u) {\n"
        "        float v = ag[idx];\n"
        "        if (!isfinite(v)) nf = true;\n"
        "        else { lmin = fmin(lmin, v); lmax = fmax(lmax, v); }\n"
        "    }\n"
        "    if (tg64_any(nf, l, u2)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    float amin = tg64_min(lmin, l, s2);\n"
        "    float amax = tg64_max(lmax, l, s2);\n"
        "    float half_span = 0.5f * (amax - amin);\n"
        "    float mid = 0.5f * (amax + amin);\n"
        "    if (!isfinite(half_span) || !isfinite(mid)) {\n"
        "        half_span = 0.5f * amax - 0.5f * amin;\n"
        "        mid = 0.5f * amax + 0.5f * amin;\n"
        "    }\n"
        "\n"
        "    float inv_m = 1.0f / float(m), inv_n = 1.0f / float(n);\n"
        "    float x = (l < m) ? inv_m : 0.0f;\n"
        "    float y = (l < n) ? inv_n : 0.0f;\n"
        "    float xb = 0.0f, yb = 0.0f, u = 0.0f, w = 0.0f, gxp = 0.0f, gyp = 0.0f;\n"
        "    uint used_it = 1u;\n"
        "\n"
        "    if (!(half_span >= F_FLT_MIN)) {\n"
        "        xb = x; yb = y;\n"
        "    } else {\n"
        "        for (uint idx = l; idx < mn; idx += 64u) {\n"
        "            uint r = idx / n, c = idx - r * n;\n"
        "            an[r * 65u + c] = (ag[idx] - mid) / half_span;\n"
        "        }\n"
        "        tx[l] = x; ty[l] = y;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        bool is_rm = (p.algo == 1u);\n"
        "        bool last_it = ((p.flags & 1u) != 0u);\n"
        "        bool uni_avg = ((p.flags & 2u) != 0u);\n"
        "        bool fix_it = ((p.flags & 4u) != 0u);\n"
        "        float w_sum = 0.0f;\n"
        "\n"
        "        if (!is_rm) {\n"
        "            for (uint it = 0u; it < p.n_iters; it++) {\n"
        "                used_it = it + 1u;\n"
        "                float gx = 0.0f, gy = 0.0f;\n"
        "                if (l < m) {\n"
        "                    uint row_o = l * 65u;\n"
        "                    for (uint c = 0u; c < n; c++) gx += an[row_o + c] * ty[c];\n"
        "                }\n"
        "                if (l < n) {\n"
        "                    for (uint r = 0u; r < m; r++) gy += an[r * 65u + l] * tx[r];\n"
        "                }\n"
        "                if (it == 0u) {\n"
        "                    if (l < m) { u -= p.eta * gx; gxp = gx; }\n"
        "                    if (l < n) { w += p.eta * gy; gyp = gy; }\n"
        "                } else {\n"
        "                    if (l < m) { u -= p.eta * (2.0f * gx - gxp); gxp = gx; }\n"
        "                    if (l < n) { w += p.eta * (2.0f * gy - gyp); gyp = gy; }\n"
        "                }\n"
        "                if (tg64_any((l < m && !isfinite(u)) || (l < n && !isfinite(w)), l, u2)) {\n"
        "                    if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "                    return;\n"
        "                }\n"
        "                float umx = tg64_max(l < m ? u : -INFINITY, l, s2);\n"
        "                float wmx = tg64_max(l < n ? w : -INFINITY, l, s2);\n"
        "                if (l < m) { float d = u - umx; u = d < -60.0f ? -60.0f : d; }\n"
        "                if (l < n) { float d = w - wmx; w = d < -60.0f ? -60.0f : d; }\n"
        "                float ex = (l < m) ? exp(u) : 0.0f;\n"
        "                float ey = (l < n) ? exp(w) : 0.0f;\n"
        "                float sx = tg64_sum(ex, l, s2);\n"
        "                float sy = tg64_sum(ey, l, s2);\n"
        "                if (!isfinite(sx) || sx <= 0.0f || !isfinite(sy) || sy <= 0.0f) {\n"
        "                    if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "                    return;\n"
        "                }\n"
        "                x = (l < m) ? (ex / sx) : 0.0f;\n"
        "                y = (l < n) ? (ey / sy) : 0.0f;\n"
        "                tx[l] = x; ty[l] = y;\n"
        "                float wt = uni_avg ? 1.0f : float(it + 1u);\n"
        "                w_sum += wt;\n"
        "                xb += wt * x; yb += wt * y;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "                if (!fix_it && p.tol > 0.0f && ((it + 1u) & 15u) == 0u) {\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    tx[l] = xb / w_sum; ty[l] = yb / w_sum;\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    float ay = 0.0f, xa = 0.0f;\n"
        "                    if (l < m) {\n"
        "                        uint row_o = l * 65u;\n"
        "                        for (uint c = 0u; c < n; c++) ay += an[row_o + c] * ty[c];\n"
        "                    }\n"
        "                    if (l < n) {\n"
        "                        for (uint r = 0u; r < m; r++) xa += an[r * 65u + l] * tx[r];\n"
        "                    }\n"
        "                    float lo = tg64_min(l < m ? ay : INFINITY, l, s2);\n"
        "                    float hi = tg64_max(l < n ? xa : -INFINITY, l, s2);\n"
        "                    tx[l] = x; ty[l] = y;\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if ((hi - lo) * half_span <= p.tol) break;\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint it = 0u; it < p.n_iters; it++) {\n"
        "                used_it = it + 1u;\n"
        "                float rp = (l < m) ? (u + gxp) : 0.0f;\n"
        "                if (rp < 0.0f) rp = 0.0f;\n"
        "                float rsum = tg64_sum(rp, l, s2);\n"
        "                x = (l < m) ? (rsum > 0.0f ? (rp / rsum) : inv_m) : 0.0f;\n"
        "                tx[l] = x;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "                float gy = 0.0f;\n"
        "                if (l < n) {\n"
        "                    for (uint r = 0u; r < m; r++) gy += an[r * 65u + l] * tx[r];\n"
        "                }\n"
        "                float vy = tg64_sum(l < n ? y * gy : 0.0f, l, s2);\n"
        "                float cp = 0.0f;\n"
        "                if (l < n) {\n"
        "                    float inst_y = gy - vy;\n"
        "                    float r = w + inst_y;\n"
        "                    w = r > 0.0f ? r : 0.0f;\n"
        "                    gyp = inst_y;\n"
        "                    cp = w + inst_y;\n"
        "                    if (cp < 0.0f) cp = 0.0f;\n"
        "                }\n"
        "                float csum = tg64_sum(cp, l, s2);\n"
        "                y = (l < n) ? (csum > 0.0f ? (cp / csum) : inv_n) : 0.0f;\n"
        "                ty[l] = y;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "                float gx = 0.0f;\n"
        "                if (l < m) {\n"
        "                    uint row_o = l * 65u;\n"
        "                    for (uint c = 0u; c < n; c++) gx += an[row_o + c] * ty[c];\n"
        "                }\n"
        "                float vx = tg64_sum(l < m ? x * gx : 0.0f, l, s2);\n"
        "                if (l < m) {\n"
        "                    float inst_x = vx - gx;\n"
        "                    float r = u + inst_x;\n"
        "                    u = r > 0.0f ? r : 0.0f;\n"
        "                    gxp = inst_x;\n"
        "                }\n"
        "                float wt = uni_avg ? 1.0f : float(it + 1u);\n"
        "                w_sum += wt;\n"
        "                xb += wt * x; yb += wt * y;\n"
        "\n"
        "                if (!fix_it && p.tol > 0.0f && ((it + 1u) & 15u) == 0u) {\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    tx[l] = xb / w_sum; ty[l] = yb / w_sum;\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    float ay = 0.0f, xa = 0.0f;\n"
        "                    if (l < m) {\n"
        "                        uint row_o = l * 65u;\n"
        "                        for (uint c = 0u; c < n; c++) ay += an[row_o + c] * ty[c];\n"
        "                    }\n"
        "                    if (l < n) {\n"
        "                        for (uint r = 0u; r < m; r++) xa += an[r * 65u + l] * tx[r];\n"
        "                    }\n"
        "                    float lo = tg64_min(l < m ? ay : INFINITY, l, s2);\n"
        "                    float hi = tg64_max(l < n ? xa : -INFINITY, l, s2);\n"
        "                    tx[l] = x; ty[l] = y;\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if ((hi - lo) * half_span <= p.tol) break;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (last_it) { xb = x; yb = y; }\n"
        "        else {\n"
        "            float sx = tg64_sum(l < m ? xb : 0.0f, l, s2);\n"
        "            float sy = tg64_sum(l < n ? yb : 0.0f, l, s2);\n"
        "            xb = (l < m) ? (xb / sx) : 0.0f;\n"
        "            yb = (l < n) ? (yb / sy) : 0.0f;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tx[l] = xb; ty[l] = yb;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float ay = 0.0f, xa = 0.0f;\n"
        "    if (l < m) { for (uint c = 0u; c < n; c++) ay += ag[l * n + c] * ty[c]; }\n"
        "    if (l < n) { for (uint r = 0u; r < m; r++) xa += ag[r * n + l] * tx[r]; }\n"
        "    if (tg64_any((l < m && !isfinite(ay)) || (l < n && !isfinite(xa)), l, u2)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    float v_lo = tg64_min(l < m ? ay : INFINITY, l, s2);\n"
        "    float v_hi = tg64_max(l < n ? xa : -INFINITY, l, s2);\n"
        "    float v_game = tg64_sum(l < m ? xb * ay : 0.0f, l, s2);\n"
        "    float gap = v_hi - v_lo;\n"
        "    if (!isfinite(v_game) || !isfinite(gap)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    if (gap < 0.0f) gap = 0.0f;\n"
        "\n"
        "    if (l < m) x_out[size_t(g) * size_t(m) + l] = xb;\n"
        "    if (l < n) y_out[size_t(g) * size_t(n) + l] = yb;\n"
        "    if (l == 0u) {\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            device float *dg = diag_out + size_t(g) * 4u;\n"
        "            dg[0] = v_game; dg[1] = v_lo; dg[2] = v_hi; dg[3] = gap;\n"
        "        }\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            st_max_it(st, used_it);\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float v = tx[i]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            for (uint c = 0u; c < n; c++) {\n"
        "                float v = ty[c]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            device float *mo = met + size_t(local_g) * 5u;\n"
        "            mo[0] = v_game; mo[1] = gap; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ===========================================================================\n"
        "// PILLAR 2: Batched Extensive-Form CFR+ / DCFR\n"
        "// ===========================================================================\n"
        "\n"
        "kernel void k_cfr_prep_topo(device const uint *node_meta [[buffer(0)]],\n"
        "                            device const uint *edge_child [[buffer(1)]],\n"
        "                            device const float *edge_prob [[buffer(2)]],\n"
        "                            device const uint *level_off [[buffer(3)]],\n"
        "                            device const uint *info_meta [[buffer(4)]],\n"
        "                            device CfrTopoDev *tp [[buffer(5)]],\n"
        "                            device GameStatDev *st [[buffer(6)]],\n"
        "                            constant CfrP &p [[buffer(7)]]) {\n"
        "    uint nn = p.n_nodes, ne = p.n_edges, nl = p.n_levels;\n"
        "    uint ni = p.n_infosets, ta = p.total_actions;\n"
        "    tp->n_nodes = nn; tp->n_edges = ne; tp->n_levels = nl;\n"
        "    tp->n_infosets = ni; tp->total_actions = ta; tp->topo_bad = 0u;\n"
        "\n"
        "    uint fl = 0u;\n"
        "    for (uint e = 0u; e < ne; e++) {\n"
        "        if (!isfinite(edge_prob[e])) fl |= ST_NONFINITE;\n"
        "    }\n"
        "\n"
        "    threadgroup uint node_lvl[512];\n"
        "    threadgroup uchar act_used[512];\n"
        "    threadgroup uchar par_seen[512];\n"
        "    for (uint i = 0u; i < ta; i++) act_used[i] = 0u;\n"
        "    for (uint v = 0u; v < nn; v++) par_seen[v] = 0u;\n"
        "    par_seen[0] = 1u;\n"
        "\n"
        "    if (level_off[0] != 0u || level_off[nl] != nn || level_off[1] != 1u) {\n"
        "        tp->topo_bad = 1u; st_set_flag(st, ST_ARG); return;\n"
        "    }\n"
        "    for (uint d = 0u; d < nl; d++) {\n"
        "        uint lo = level_off[d], hi = level_off[d + 1u];\n"
        "        if (hi <= lo || hi > nn) { tp->topo_bad = 1u; st_set_flag(st, ST_ARG); return; }\n"
        "        for (uint v = lo; v < hi; v++) node_lvl[v] = d;\n"
        "    }\n"
        "    for (uint I = 0u; I < ni; I++) {\n"
        "        uint pl = info_meta[I * 4u + 0u];\n"
        "        uint aoff = info_meta[I * 4u + 1u];\n"
        "        uint acnt = info_meta[I * 4u + 2u];\n"
        "        if ((pl != 1u && pl != 2u) || acnt == 0u || aoff > ta || acnt > ta - aoff) {\n"
        "            tp->topo_bad = 1u; st_set_flag(st, ST_ARG); return;\n"
        "        }\n"
        "        for (uint a = 0u; a < acnt; a++) {\n"
        "            if (act_used[aoff + a]) { tp->topo_bad = 1u; st_set_flag(st, ST_ARG); return; }\n"
        "            act_used[aoff + a] = 1u;\n"
        "        }\n"
        "        tp->info_level[I] = 0xFFFFFFFFu;\n"
        "        tp->is_node_cnt[I] = 0u;\n"
        "    }\n"
        "\n"
        "    for (uint v = 0u; v < nn; v++) {\n"
        "        uint nt = node_meta[v * 4u + 0u];\n"
        "        uint iid = node_meta[v * 4u + 1u];\n"
        "        uint coff = node_meta[v * 4u + 2u];\n"
        "        uint ccnt = node_meta[v * 4u + 3u];\n"
        "        if (nt > 3u) { tp->topo_bad = 1u; st_set_flag(st, ST_ARG); return; }\n"
        "        if (nt == 0u) {\n"
        "            if (ccnt != 0u) { tp->topo_bad = 1u; st_set_flag(st, ST_ARG); return; }\n"
        "        } else {\n"
        "            if (ccnt == 0u || coff > ne || ccnt > ne - coff || node_lvl[v] + 1u >= nl) {\n"
        "                tp->topo_bad = 1u; st_set_flag(st, ST_ARG); return;\n"
        "            }\n"
        "            if (nt == 2u || nt == 3u) {\n"
        "                uint expect_pl = (nt == 2u) ? 1u : 2u;\n"
        "                if (iid >= ni || info_meta[iid * 4u + 0u] != expect_pl ||\n"
        "                    ccnt != info_meta[iid * 4u + 2u]) {\n"
        "                    tp->topo_bad = 1u; st_set_flag(st, ST_ARG); return;\n"
        "                }\n"
        "                if (tp->info_level[iid] == 0xFFFFFFFFu) tp->info_level[iid] = node_lvl[v];\n"
        "                else if (tp->info_level[iid] != node_lvl[v]) {\n"
        "                    tp->topo_bad = 1u; st_set_flag(st, ST_ARG); return;\n"
        "                }\n"
        "                tp->is_node_cnt[iid]++;\n"
        "            }\n"
        "            float psum = 0.0f;\n"
        "            for (uint k = 0u; k < ccnt; k++) {\n"
        "                uint e = coff + k;\n"
        "                uint ch = edge_child[e];\n"
        "                if (ch == 0u || ch >= nn || node_lvl[ch] != node_lvl[v] + 1u || par_seen[ch]) {\n"
        "                    tp->topo_bad = 1u; st_set_flag(st, ST_ARG); return;\n"
        "                }\n"
        "                par_seen[ch] = 1u;\n"
        "                if (nt == 1u) {\n"
        "                    float ep = edge_prob[e];\n"
        "                    if (isfinite(ep)) {\n"
        "                        if (ep < 0.0f) fl |= ST_RANGE;\n"
        "                        psum += ep;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (nt == 1u && (fl & ST_NONFINITE) == 0u) {\n"
        "                if (!isfinite(psum) || fabs(psum - 1.0f) > 1.0e-3f) fl |= ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint v = 0u; v < nn; v++) {\n"
        "        if (!par_seen[v]) { tp->topo_bad = 1u; st_set_flag(st, ST_ARG); return; }\n"
        "    }\n"
        "    for (uint I = 0u; I < ni; I++) {\n"
        "        if (tp->is_node_cnt[I] == 0u) { tp->topo_bad = 1u; st_set_flag(st, ST_ARG); return; }\n"
        "    }\n"
        "    if (fl != 0u) st_set_flag(st, fl);\n"
        "\n"
        "    uint acc = 0u;\n"
        "    for (uint I = 0u; I < ni; I++) {\n"
        "        tp->is_node_off[I] = acc;\n"
        "        acc += tp->is_node_cnt[I];\n"
        "        tp->is_node_cnt[I] = 0u;\n"
        "    }\n"
        "    for (uint v = 0u; v < nn; v++) {\n"
        "        uint nt = node_meta[v * 4u + 0u];\n"
        "        if (nt == 2u || nt == 3u) {\n"
        "            uint I = node_meta[v * 4u + 1u];\n"
        "            uint pos = tp->is_node_off[I] + tp->is_node_cnt[I];\n"
        "            tp->is_node_cnt[I]++;\n"
        "            tp->is_nodes[pos] = v;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    tp->reach_c[0] = 1.0f;\n"
        "    for (uint d = 0u; d < nl; d++) {\n"
        "        for (uint v = level_off[d]; v < level_off[d + 1u]; v++) {\n"
        "            uint nt = node_meta[v * 4u + 0u];\n"
        "            uint coff = node_meta[v * 4u + 2u], ccnt = node_meta[v * 4u + 3u];\n"
        "            float rc = tp->reach_c[v];\n"
        "            if (nt == 1u) {\n"
        "                for (uint k = 0u; k < ccnt; k++) {\n"
        "                    tp->reach_c[edge_child[coff + k]] = rc * edge_prob[coff + k];\n"
        "                }\n"
        "            } else if (nt != 0u) {\n"
        "                for (uint k = 0u; k < ccnt; k++) tp->reach_c[edge_child[coff + k]] = rc;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "#define CFR_SOLVE_BODY(MAX_N, MAX_A)                                           \\\n"
        "    uint cnt = p.g1 - p.g0;                                                    \\\n"
        "    if (local_g >= cnt) return;                                                \\\n"
        "    if (simd_broadcast(tp->topo_bad, 0) != 0u) return;                         \\\n"
        "    uint g = p.g0 + local_g;                                                   \\\n"
        "    uint nn = p.n_nodes, nl = p.n_levels, ni = p.n_infosets;                   \\\n"
        "    uint ta = p.total_actions;                                                 \\\n"
        "    threadgroup float pay[MAX_N], val[MAX_N], r1[MAX_N], r2[MAX_N];            \\\n"
        "    threadgroup float reg[MAX_A], ssum[MAX_A], strat[MAX_A];                   \\\n"
        "    device const float *pg = payoffs_in + size_t(g) * size_t(nn);              \\\n"
        "    bool nf = false;                                                           \\\n"
        "    for (uint v = l; v < nn; v += 32u) {                                       \\\n"
        "        float pv = pg[v];                                                      \\\n"
        "        if (!isfinite(pv)) nf = true;                                          \\\n"
        "        pay[v] = pv;                                                           \\\n"
        "    }                                                                          \\\n"
        "    if (simd_any(nf)) {                                                        \\\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);                            \\\n"
        "        return;                                                                \\\n"
        "    }                                                                          \\\n"
        "    uint cur_fl = simd_broadcast(                                              \\\n"
        "        atomic_load_explicit(&st->status_flags, memory_order_relaxed), 0);     \\\n"
        "    if (cur_fl != 0u) return;                                                  \\\n"
        "    for (uint I = l; I < ni; I += 32u) {                                       \\\n"
        "        uint aoff = info_meta[I * 4u + 1u], acnt = info_meta[I * 4u + 2u];     \\\n"
        "        float uni = 1.0f / float(acnt);                                        \\\n"
        "        for (uint a = 0u; a < acnt; a++) {                                     \\\n"
        "            reg[aoff + a] = 0.0f; ssum[aoff + a] = 0.0f; strat[aoff + a] = uni;\\\n"
        "        }                                                                      \\\n"
        "    }                                                                          \\\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);                             \\\n"
        "    bool is_dcfr = (p.algo == 1u);                                             \\\n"
        "    bool skip_exp = ((p.flags & 1u) != 0u);                                    \\\n"
        "    float d_alpha = p.dcfr_alpha == 0.0f ? 1.5f : p.dcfr_alpha;                \\\n"
        "    float d_beta = p.dcfr_beta;                                                \\\n"
        "    float d_gamma = p.dcfr_gamma == 0.0f ? 2.0f : p.dcfr_gamma;                \\\n"
        "    bool s_nf = false;                                                         \\\n"
        "    for (uint it = 0u; it < p.n_iters; it++) {                                 \\\n"
        "        float t_f = float(it + 1u);                                            \\\n"
        "        float dp = 1.0f, dm = 1.0f, ds = 1.0f, wt = is_dcfr ? 1.0f : t_f;      \\\n"
        "        if (is_dcfr) {                                                         \\\n"
        "            dp = (d_alpha > 0.0f) ? (1.0f / (1.0f + pow(t_f, -d_alpha))) : 0.5f;\\\n"
        "            if (d_beta > 0.0f) dm = 1.0f / (1.0f + pow(t_f, -d_beta));         \\\n"
        "            else if (d_beta < 0.0f) { float tbp = pow(t_f, d_beta); dm = tbp / (tbp + 1.0f); }\\\n"
        "            else dm = 0.5f;                                                    \\\n"
        "            ds = pow(t_f / (t_f + 1.0f), d_gamma);                             \\\n"
        "        }                                                                      \\\n"
        "        for (uint pl = 1u; pl <= 2u; pl++) {                                   \\\n"
        "            if (l == 0u) { r1[0] = 1.0f; r2[0] = 1.0f; }                       \\\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);                     \\\n"
        "            for (uint d = 0u; d < nl; d++) {                                   \\\n"
        "                uint v0 = level_off[d], v1 = level_off[d + 1u];                \\\n"
        "                for (uint v = v0 + l; v < v1; v += 32u) {                      \\\n"
        "                    uint nt = node_meta[v * 4u + 0u];                          \\\n"
        "                    if (nt == 0u) continue;                                    \\\n"
        "                    uint coff = node_meta[v * 4u + 2u];                        \\\n"
        "                    uint ccnt = node_meta[v * 4u + 3u];                        \\\n"
        "                    float vr1 = r1[v], vr2 = r2[v];                            \\\n"
        "                    if (nt == 1u) {                                            \\\n"
        "                        for (uint k = 0u; k < ccnt; k++) {                     \\\n"
        "                            uint ch = edge_child[coff + k];                    \\\n"
        "                            r1[ch] = vr1; r2[ch] = vr2;                        \\\n"
        "                        }                                                      \\\n"
        "                    } else if (nt == 2u) {                                     \\\n"
        "                        uint aoff = info_meta[node_meta[v * 4u + 1u] * 4u + 1u];\\\n"
        "                        for (uint k = 0u; k < ccnt; k++) {                     \\\n"
        "                            uint ch = edge_child[coff + k];                    \\\n"
        "                            r1[ch] = vr1 * strat[aoff + k]; r2[ch] = vr2;      \\\n"
        "                        }                                                      \\\n"
        "                    } else {                                                   \\\n"
        "                        uint aoff = info_meta[node_meta[v * 4u + 1u] * 4u + 1u];\\\n"
        "                        for (uint k = 0u; k < ccnt; k++) {                     \\\n"
        "                            uint ch = edge_child[coff + k];                    \\\n"
        "                            r1[ch] = vr1; r2[ch] = vr2 * strat[aoff + k];      \\\n"
        "                        }                                                      \\\n"
        "                    }                                                          \\\n"
        "                }                                                              \\\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);                 \\\n"
        "            }                                                                  \\\n"
        "            for (int d = int(nl) - 1; d >= 0; d--) {                           \\\n"
        "                uint v0 = level_off[d], v1 = level_off[d + 1u];                \\\n"
        "                for (uint v = v0 + l; v < v1; v += 32u) {                      \\\n"
        "                    uint nt = node_meta[v * 4u + 0u];                          \\\n"
        "                    if (nt == 0u) { val[v] = pay[v]; }                         \\\n"
        "                    else if (nt == 1u) {                                       \\\n"
        "                        uint coff = node_meta[v * 4u + 2u];                    \\\n"
        "                        uint ccnt = node_meta[v * 4u + 3u];                    \\\n"
        "                        float acc = 0.0f;                                      \\\n"
        "                        for (uint k = 0u; k < ccnt; k++) {                     \\\n"
        "                            acc += edge_prob[coff + k] * val[edge_child[coff + k]];\\\n"
        "                        }                                                      \\\n"
        "                        val[v] = acc;                                          \\\n"
        "                    } else {                                                   \\\n"
        "                        uint coff = node_meta[v * 4u + 2u];                    \\\n"
        "                        uint ccnt = node_meta[v * 4u + 3u];                    \\\n"
        "                        uint aoff = info_meta[node_meta[v * 4u + 1u] * 4u + 1u];\\\n"
        "                        float acc = 0.0f;                                      \\\n"
        "                        for (uint k = 0u; k < ccnt; k++) {                     \\\n"
        "                            acc += strat[aoff + k] * val[edge_child[coff + k]];\\\n"
        "                        }                                                      \\\n"
        "                        val[v] = acc;                                          \\\n"
        "                    }                                                          \\\n"
        "                }                                                              \\\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);                 \\\n"
        "            }                                                                  \\\n"
        "            for (uint I = l; I < ni; I += 32u) {                               \\\n"
        "                if (info_meta[I * 4u + 0u] != pl) continue;                    \\\n"
        "                uint aoff = info_meta[I * 4u + 1u];                            \\\n"
        "                uint acnt = info_meta[I * 4u + 2u];                            \\\n"
        "                uint noff = tp->is_node_off[I], ncnt = tp->is_node_cnt[I];     \\\n"
        "                float own_s = 0.0f;                                            \\\n"
        "                for (uint mi = 0u; mi < ncnt; mi++) {                          \\\n"
        "                    uint v = tp->is_nodes[noff + mi];                          \\\n"
        "                    own_s += (pl == 1u) ? r1[v] : r2[v];                       \\\n"
        "                }                                                              \\\n"
        "                float own_r = own_s / float(ncnt);                             \\\n"
        "                float psum = 0.0f;                                             \\\n"
        "                for (uint a = 0u; a < acnt; a++) {                             \\\n"
        "                    float dr = 0.0f;                                           \\\n"
        "                    for (uint mi = 0u; mi < ncnt; mi++) {                      \\\n"
        "                        uint v = tp->is_nodes[noff + mi];                      \\\n"
        "                        uint ch = edge_child[node_meta[v * 4u + 2u] + a];      \\\n"
        "                        float cfr = tp->reach_c[v] * ((pl == 1u) ? r2[v] : r1[v]);\\\n"
        "                        float diff = (pl == 1u) ? (val[ch] - val[v]) : (val[v] - val[ch]);\\\n"
        "                        dr += cfr * diff;                                      \\\n"
        "                    }                                                          \\\n"
        "                    float rc = reg[aoff + a];                                  \\\n"
        "                    if (!is_dcfr) {                                            \\\n"
        "                        float rn = rc + dr;                                    \\\n"
        "                        if (!isfinite(rn)) s_nf = true;                        \\\n"
        "                        rn = rn > 0.0f ? rn : 0.0f;                            \\\n"
        "                        reg[aoff + a] = rn;                                    \\\n"
        "                        psum += rn;                                            \\\n"
        "                        ssum[aoff + a] += (wt * own_r) * strat[aoff + a];      \\\n"
        "                    } else {                                                   \\\n"
        "                        float rn = rc * (rc > 0.0f ? dp : dm) + dr;            \\\n"
        "                        if (!isfinite(rn)) s_nf = true;                        \\\n"
        "                        reg[aoff + a] = rn;                                    \\\n"
        "                        psum += (rn > 0.0f ? rn : 0.0f);                       \\\n"
        "                        ssum[aoff + a] = ssum[aoff + a] * ds + own_r * strat[aoff + a];\\\n"
        "                    }                                                          \\\n"
        "                }                                                              \\\n"
        "                float uni = 1.0f / float(acnt);                                \\\n"
        "                for (uint a = 0u; a < acnt; a++) {                             \\\n"
        "                    float rp = reg[aoff + a] > 0.0f ? reg[aoff + a] : 0.0f;    \\\n"
        "                    strat[aoff + a] = (psum > 0.0f) ? (rp / psum) : uni;       \\\n"
        "                }                                                              \\\n"
        "            }                                                                  \\\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);                     \\\n"
        "        }                                                                      \\\n"
        "    }                                                                          \\\n"
        "    for (uint I = l; I < ni; I += 32u) {                                       \\\n"
        "        uint aoff = info_meta[I * 4u + 1u], acnt = info_meta[I * 4u + 2u];     \\\n"
        "        float s = 0.0f;                                                        \\\n"
        "        for (uint a = 0u; a < acnt; a++) {                                     \\\n"
        "            float sv = ssum[aoff + a];                                         \\\n"
        "            if (!isfinite(sv)) s_nf = true;                                    \\\n"
        "            s += sv;                                                           \\\n"
        "        }                                                                      \\\n"
        "        float uni = 1.0f / float(acnt);                                        \\\n"
        "        for (uint a = 0u; a < acnt; a++) {                                     \\\n"
        "            strat[aoff + a] = (s > 0.0f && isfinite(s)) ? (ssum[aoff + a] / s) : uni;\\\n"
        "        }                                                                      \\\n"
        "    }                                                                          \\\n"
        "    if (simd_any(s_nf)) { if (l == 0u) st_set_flag(st, ST_NONFINITE); return; }\\\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);                             \\\n"
        "    for (int d = int(nl) - 1; d >= 0; d--) {                                   \\\n"
        "        uint v0 = level_off[d], v1 = level_off[d + 1u];                        \\\n"
        "        for (uint v = v0 + l; v < v1; v += 32u) {                              \\\n"
        "            uint nt = node_meta[v * 4u + 0u];                                  \\\n"
        "            if (nt == 0u) val[v] = pay[v];                                     \\\n"
        "            else if (nt == 1u) {                                               \\\n"
        "                uint coff = node_meta[v * 4u + 2u], ccnt = node_meta[v * 4u + 3u];\\\n"
        "                float acc = 0.0f;                                              \\\n"
        "                for (uint k = 0u; k < ccnt; k++) acc += edge_prob[coff + k] * val[edge_child[coff + k]];\\\n"
        "                val[v] = acc;                                                  \\\n"
        "            } else {                                                           \\\n"
        "                uint coff = node_meta[v * 4u + 2u], ccnt = node_meta[v * 4u + 3u];\\\n"
        "                uint aoff = info_meta[node_meta[v * 4u + 1u] * 4u + 1u];       \\\n"
        "                float acc = 0.0f;                                              \\\n"
        "                for (uint k = 0u; k < ccnt; k++) acc += strat[aoff + k] * val[edge_child[coff + k]];\\\n"
        "                val[v] = acc;                                                  \\\n"
        "            }                                                                  \\\n"
        "        }                                                                      \\\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);                         \\\n"
        "    }                                                                          \\\n"
        "    float v1_avg = val[0], v1_br = v1_avg, v2_br = v1_avg, expl = 0.0f;        \\\n"
        "    if (!isfinite(v1_avg)) {                                                   \\\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE); return;                    \\\n"
        "    }                                                                          \\\n"
        "    if (!skip_exp) {                                                           \\\n"
        "        if (l == 0u) { r1[0] = 1.0f; r2[0] = 1.0f; }                           \\\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);                         \\\n"
        "        for (uint d = 0u; d < nl; d++) {                                       \\\n"
        "            uint v0 = level_off[d], v1 = level_off[d + 1u];                    \\\n"
        "            for (uint v = v0 + l; v < v1; v += 32u) {                          \\\n"
        "                uint nt = node_meta[v * 4u + 0u];                              \\\n"
        "                if (nt == 0u) continue;                                        \\\n"
        "                uint coff = node_meta[v * 4u + 2u], ccnt = node_meta[v * 4u + 3u];\\\n"
        "                float vr1 = r1[v], vr2 = r2[v];                                \\\n"
        "                if (nt == 1u) {                                                \\\n"
        "                    for (uint k = 0u; k < ccnt; k++) { uint ch = edge_child[coff + k]; r1[ch] = vr1; r2[ch] = vr2; }\\\n"
        "                } else if (nt == 2u) {                                         \\\n"
        "                    uint aoff = info_meta[node_meta[v * 4u + 1u] * 4u + 1u];   \\\n"
        "                    for (uint k = 0u; k < ccnt; k++) { uint ch = edge_child[coff + k]; r1[ch] = vr1 * strat[aoff + k]; r2[ch] = vr2; }\\\n"
        "                } else {                                                       \\\n"
        "                    uint aoff = info_meta[node_meta[v * 4u + 1u] * 4u + 1u];   \\\n"
        "                    for (uint k = 0u; k < ccnt; k++) { uint ch = edge_child[coff + k]; r1[ch] = vr1; r2[ch] = vr2 * strat[aoff + k]; }\\\n"
        "                }                                                              \\\n"
        "            }                                                                  \\\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);                     \\\n"
        "        }                                                                      \\\n"
        "        for (uint br_pl = 1u; br_pl <= 2u; br_pl++) {                          \\\n"
        "            uint br_type = (br_pl == 1u) ? 2u : 3u;                            \\\n"
        "            for (int d = int(nl) - 1; d >= 0; d--) {                           \\\n"
        "                uint v0 = level_off[d], v1 = level_off[d + 1u];                \\\n"
        "                for (uint v = v0 + l; v < v1; v += 32u) {                      \\\n"
        "                    uint nt = node_meta[v * 4u + 0u];                          \\\n"
        "                    if (nt == 0u) val[v] = pay[v];                             \\\n"
        "                    else if (nt == 1u) {                                       \\\n"
        "                        uint coff = node_meta[v * 4u + 2u], ccnt = node_meta[v * 4u + 3u];\\\n"
        "                        float acc = 0.0f;                                      \\\n"
        "                        for (uint k = 0u; k < ccnt; k++) acc += edge_prob[coff + k] * val[edge_child[coff + k]];\\\n"
        "                        val[v] = acc;                                          \\\n"
        "                    } else if (nt != br_type) {                                \\\n"
        "                        uint coff = node_meta[v * 4u + 2u], ccnt = node_meta[v * 4u + 3u];\\\n"
        "                        uint aoff = info_meta[node_meta[v * 4u + 1u] * 4u + 1u];\\\n"
        "                        float acc = 0.0f;                                      \\\n"
        "                        for (uint k = 0u; k < ccnt; k++) acc += strat[aoff + k] * val[edge_child[coff + k]];\\\n"
        "                        val[v] = acc;                                          \\\n"
        "                    }                                                          \\\n"
        "                }                                                              \\\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);                 \\\n"
        "                for (uint I = l; I < ni; I += 32u) {                           \\\n"
        "                    if (info_meta[I * 4u + 0u] != br_pl || tp->info_level[I] != uint(d)) continue;\\\n"
        "                    uint acnt = info_meta[I * 4u + 2u];                        \\\n"
        "                    uint noff = tp->is_node_off[I], ncnt = tp->is_node_cnt[I]; \\\n"
        "                    float bq = (br_pl == 1u) ? -INFINITY : INFINITY;           \\\n"
        "                    uint ba = 0u;                                              \\\n"
        "                    for (uint a = 0u; a < acnt; a++) {                         \\\n"
        "                        float qv = 0.0f;                                       \\\n"
        "                        for (uint mi = 0u; mi < ncnt; mi++) {                  \\\n"
        "                            uint v = tp->is_nodes[noff + mi];                  \\\n"
        "                            uint ch = edge_child[node_meta[v * 4u + 2u] + a];  \\\n"
        "                            float cfr = tp->reach_c[v] * ((br_pl == 1u) ? r2[v] : r1[v]);\\\n"
        "                            qv += cfr * val[ch];                               \\\n"
        "                        }                                                      \\\n"
        "                        if (br_pl == 1u ? (qv > bq) : (qv < bq)) { bq = qv; ba = a; }\\\n"
        "                    }                                                          \\\n"
        "                    for (uint mi = 0u; mi < ncnt; mi++) {                      \\\n"
        "                        uint v = tp->is_nodes[noff + mi];                      \\\n"
        "                        val[v] = val[edge_child[node_meta[v * 4u + 2u] + ba]]; \\\n"
        "                    }                                                          \\\n"
        "                }                                                              \\\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);                 \\\n"
        "            }                                                                  \\\n"
        "            if (br_pl == 1u) v1_br = val[0]; else v2_br = val[0];              \\\n"
        "        }                                                                      \\\n"
        "        float e = 0.5f * (v1_br - v2_br);                                      \\\n"
        "        if (!isfinite(e) || !isfinite(v1_avg)) {                               \\\n"
        "            if (l == 0u) st_set_flag(st, ST_NONFINITE); return;                \\\n"
        "        }                                                                      \\\n"
        "        expl = e > 0.0f ? e : 0.0f;                                            \\\n"
        "    }                                                                          \\\n"
        "    device float *so = strat_out + size_t(g) * size_t(ta);                     \\\n"
        "    for (uint a = l; a < ta; a += 32u) so[a] = strat[a];                       \\\n"
        "    if (l == 0u) {                                                             \\\n"
        "        if ((p.mask & 1u) != 0u) {                                             \\\n"
        "            device float *dg = diag_out + size_t(g) * 4u;                      \\\n"
        "            dg[0] = v1_avg; dg[1] = v1_br; dg[2] = v2_br; dg[3] = expl;        \\\n"
        "        }                                                                      \\\n"
        "        if ((p.mask & 2u) != 0u) {                                             \\\n"
        "            st_max_it(st, p.n_iters);                                          \\\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;                             \\\n"
        "            for (uint a = 0u; a < ta; a++) {                                   \\\n"
        "                float v = strat[a]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\\\n"
        "            }                                                                  \\\n"
        "            device float *mo = met + size_t(local_g) * 5u;                     \\\n"
        "            mo[0] = v1_avg; mo[1] = expl; mo[2] = sc; mo[3] = ss; mo[4] = pk;  \\\n"
        "        }                                                                      \\\n"
        "    }\n"
        "\n"
        "kernel void k_cfr_solve_128(device const uint *node_meta [[buffer(0)]],\n"
        "                            device const uint *edge_child [[buffer(1)]],\n"
        "                            device const float *edge_prob [[buffer(2)]],\n"
        "                            device const uint *level_off [[buffer(3)]],\n"
        "                            device const uint *info_meta [[buffer(4)]],\n"
        "                            device const float *payoffs_in [[buffer(5)]],\n"
        "                            device const CfrTopoDev *tp [[buffer(6)]],\n"
        "                            device float *strat_out [[buffer(7)]],\n"
        "                            device float *diag_out [[buffer(8)]],\n"
        "                            device float *met [[buffer(9)]],\n"
        "                            device GameStatDev *st [[buffer(10)]],\n"
        "                            constant CfrP &p [[buffer(11)]],\n"
        "                            uint l [[thread_position_in_threadgroup]],\n"
        "                            uint local_g [[threadgroup_position_in_grid]]) {\n"
        "    CFR_SOLVE_BODY(128, 128)\n"
        "}\n"
        "\n"
        "kernel void k_cfr_solve_512(device const uint *node_meta [[buffer(0)]],\n"
        "                            device const uint *edge_child [[buffer(1)]],\n"
        "                            device const float *edge_prob [[buffer(2)]],\n"
        "                            device const uint *level_off [[buffer(3)]],\n"
        "                            device const uint *info_meta [[buffer(4)]],\n"
        "                            device const float *payoffs_in [[buffer(5)]],\n"
        "                            device const CfrTopoDev *tp [[buffer(6)]],\n"
        "                            device float *strat_out [[buffer(7)]],\n"
        "                            device float *diag_out [[buffer(8)]],\n"
        "                            device float *met [[buffer(9)]],\n"
        "                            device GameStatDev *st [[buffer(10)]],\n"
        "                            constant CfrP &p [[buffer(11)]],\n"
        "                            uint l [[thread_position_in_threadgroup]],\n"
        "                            uint local_g [[threadgroup_position_in_grid]]) {\n"
        "    CFR_SOLVE_BODY(512, 512)\n"
        "}\n"
        "\n";
}

static NSString *game_metal_source_part2(void)
{
    return @""
        "// ===========================================================================\n"
        "// PILLAR 3: Batched General-Sum Bimatrix Logit QRE Continuation Solver\n"
        "// ===========================================================================\n"
        "\n"
        "inline bool sg32_softmax(threadgroup float *z, threadgroup float *out,\n"
        "                         uint n, uint l) {\n"
        "    bool nf = (l < n) ? !isfinite(z[l]) : false;\n"
        "    if (simd_any(nf)) return false;\n"
        "    float mx = simd_max(l < n ? z[l] : -INFINITY);\n"
        "    float e = (l < n) ? exp(z[l] - mx) : 0.0f;\n"
        "    float s = simd_sum(e);\n"
        "    if (!isfinite(s) || s <= 0.0f) return false;\n"
        "    if (l < n) out[l] = e / s;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "inline void sg32_clip_renorm(threadgroup float *v, uint n, uint l) {\n"
        "    float val = (l < n && v[l] > 0.0f) ? v[l] : 0.0f;\n"
        "    float s = simd_sum(val);\n"
        "    if (l < n) v[l] = (s > 0.0f && isfinite(s)) ? (val / s) : (1.0f / float(n));\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "// Cooperative 32-thread simdgroup partial-pivoted LU solve for k <= 32.\n"
        "// mat is [k * stride], rhs is [k]. Result written in-place to rhs.\n"
        "inline bool sg32_lu_solve(threadgroup float *mat, threadgroup float *rhs,\n"
        "                          uint k, uint stride, float damp, uint l) {\n"
        "    for (uint col = 0u; col < k; col++) {\n"
        "        float av = (l >= col && l < k) ? fabs(mat[l * stride + col]) : -1.0f;\n"
        "        if (simd_any((l >= col && l < k) && !isfinite(av))) return false;\n"
        "        float best_v = simd_max(av);\n"
        "        uint cand = (l >= col && l < k && av == best_v) ? l : 32u;\n"
        "        uint best = simd_min(cand);\n"
        "        if (best >= k) return false;\n"
        "        if (best != col) {\n"
        "            if (l < k) {\n"
        "                float tmp = mat[col * stride + l];\n"
        "                mat[col * stride + l] = mat[best * stride + l];\n"
        "                mat[best * stride + l] = tmp;\n"
        "            }\n"
        "            if (l == 0u) {\n"
        "                float tr = rhs[col];\n"
        "                rhs[col] = rhs[best];\n"
        "                rhs[best] = tr;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float diag = mat[col * stride + col];\n"
        "        if (fabs(diag) < 1.0e-10f) {\n"
        "            float add = fmax(damp, 1.0e-5f);\n"
        "            diag = (diag >= 0.0f) ? (diag + add) : (diag - add);\n"
        "            if (l == 0u) mat[col * stride + col] = diag;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (l > col && l < k) {\n"
        "            float fac = mat[l * stride + col] / diag;\n"
        "            mat[l * stride + col] = fac;\n"
        "            uint r_off = l * stride;\n"
        "            uint c_off = col * stride;\n"
        "            for (uint c = col + 1u; c < k; c++) {\n"
        "                mat[r_off + c] -= fac * mat[c_off + c];\n"
        "            }\n"
        "            rhs[l] -= fac * rhs[col];\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (int r = int(k) - 1; r >= 0; r--) {\n"
        "        float diag = mat[uint(r) * stride + uint(r)];\n"
        "        if (!isfinite(diag) || fabs(diag) < F_FLT_MIN) return false;\n"
        "        float xr = rhs[r] / diag;\n"
        "        if (!isfinite(xr)) return false;\n"
        "        if (l == 0u) rhs[r] = xr;\n"
        "        if (l < uint(r)) rhs[l] -= mat[l * stride + uint(r)] * xr;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "#define QRE_SG_KERNEL(NAME, DIM, STRIDE)                                      \\\n"
        "kernel void NAME(device const float *a_in [[buffer(0)]],                      \\\n"
        "                 device const float *b_in [[buffer(1)]],                      \\\n"
        "                 device float *x_out [[buffer(2)]],                           \\\n"
        "                 device float *y_out [[buffer(3)]],                           \\\n"
        "                 device float *diag_out [[buffer(4)]],                        \\\n"
        "                 device float *met [[buffer(5)]],                             \\\n"
        "                 device GameStatDev *st [[buffer(6)]],                        \\\n"
        "                 constant QreP &p [[buffer(7)]],                              \\\n"
        "                 uint l [[thread_position_in_threadgroup]],                   \\\n"
        "                 uint local_g [[threadgroup_position_in_grid]]) {             \\\n"
        "    uint cnt = p.g1 - p.g0;                                                   \\\n"
        "    if (local_g >= cnt) return;                                               \\\n"
        "    uint g = p.g0 + local_g;                                                  \\\n"
        "    uint m = p.m, n = p.n, mn = m * n;                                        \\\n"
        "    threadgroup float ac[(DIM) * (STRIDE)];                                   \\\n"
        "    threadgroup float bc[(DIM) * (STRIDE)];                                   \\\n"
        "    threadgroup float smat[(DIM) * (STRIDE)];                                 \\\n"
        "    threadgroup float s1[DIM], s2[DIM], p1[DIM], p2[DIM];                     \\\n"
        "    threadgroup float f1[DIM], f2[DIM], u1[DIM], u2[DIM];                     \\\n"
        "    threadgroup float d1[DIM], d2[DIM], t1[DIM], t2[DIM];                     \\\n"
        "    threadgroup float p_at[DIM], b_q[DIM], z1[DIM], z2[DIM];                  \\\n"
        "    device const float *ag = a_in + size_t(g) * size_t(mn);                   \\\n"
        "    device const float *bg = b_in + size_t(g) * size_t(mn);                   \\\n"
        "    float amin_l = INFINITY, amax_l = -INFINITY;                              \\\n"
        "    float bmin_l = INFINITY, bmax_l = -INFINITY;                              \\\n"
        "    bool nf = false;                                                          \\\n"
        "    for (uint idx = l; idx < mn; idx += 32u) {                                \\\n"
        "        float va = ag[idx], vb = bg[idx];                                     \\\n"
        "        if (!isfinite(va) || !isfinite(vb)) nf = true;                        \\\n"
        "        else {                                                                \\\n"
        "            amin_l = fmin(amin_l, va); amax_l = fmax(amax_l, va);             \\\n"
        "            bmin_l = fmin(bmin_l, vb); bmax_l = fmax(bmax_l, vb);             \\\n"
        "        }                                                                     \\\n"
        "    }                                                                         \\\n"
        "    if (simd_any(nf)) {                                                       \\\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);                           \\\n"
        "        return;                                                               \\\n"
        "    }                                                                         \\\n"
        "    float amid = 0.5f * simd_min(amin_l) + 0.5f * simd_max(amax_l);           \\\n"
        "    float bmid = 0.5f * simd_min(bmin_l) + 0.5f * simd_max(bmax_l);           \\\n"
        "    for (uint idx = l; idx < mn; idx += 32u) {                                \\\n"
        "        uint r = idx / n, c = idx - r * n;                                    \\\n"
        "        ac[r * (STRIDE) + c] = ag[idx] - amid;                                \\\n"
        "        bc[r * (STRIDE) + c] = bg[idx] - bmid;                                \\\n"
        "    }                                                                         \\\n"
        "    if (l < m) s1[l] = 1.0f / float(m);                                       \\\n"
        "    if (l < n) s2[l] = 1.0f / float(n);                                       \\\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);                            \\\n"
        "    uint max_nw = p.max_newton == 0u ? 6u : p.max_newton;                     \\\n"
        "    float lmax = p.lambda_max;                                                \\\n"
        "    float tol = p.tol == 0.0f ? 1.0e-6f : p.tol;                              \\\n"
        "    float damp = p.damping == 0.0f ? 1.0e-6f : p.damping;                     \\\n"
        "    bool fixed_nw = ((p.flags & 1u) != 0u);                                   \\\n"
        "    bool no_pred = ((p.flags & 2u) != 0u);                                    \\\n"
        "    float dl = lmax / float(p.n_steps);                                       \\\n"
        "    uint total_nw = 0u;                                                       \\\n"
        "    if (lmax > 0.0f) {                                                        \\\n"
        "        for (uint step = 0u; step < p.n_steps; step++) {                      \\\n"
        "            float lam_prev = float(step) * dl;                                \\\n"
        "            float lam = (step + 1u == p.n_steps) ? lmax : (float(step + 1u) * dl);\\\n"
        "            if (!no_pred) {                                                   \\\n"
        "                if (l < m) {                                                  \\\n"
        "                    float s = 0.0f;                                           \\\n"
        "                    uint ro = l * (STRIDE);                                   \\\n"
        "                    for (uint c = 0u; c < n; c++) s += ac[ro + c] * s2[c];    \\\n"
        "                    u1[l] = s; z1[l] = lam_prev * s;                          \\\n"
        "                }                                                             \\\n"
        "                if (l < n) {                                                  \\\n"
        "                    float s = 0.0f;                                           \\\n"
        "                    for (uint r = 0u; r < m; r++) s += bc[r * (STRIDE) + l] * s1[r];\\\n"
        "                    u2[l] = s; z2[l] = lam_prev * s;                          \\\n"
        "                }                                                             \\\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);                \\\n"
        "                if (!sg32_softmax(z1, p1, m, l) || !sg32_softmax(z2, p2, n, l)) {\\\n"
        "                    if (l == 0u) st_set_flag(st, ST_NONFINITE);               \\\n"
        "                    return;                                                   \\\n"
        "                }                                                             \\\n"
        "                float mu1 = simd_sum(l < m ? p1[l] * u1[l] : 0.0f);           \\\n"
        "                float mu2 = simd_sum(l < n ? p2[l] * u2[l] : 0.0f);           \\\n"
        "                if (l < m) f1[l] = p1[l] * (u1[l] - mu1);                     \\\n"
        "                if (l < n) f2[l] = p2[l] * (u2[l] - mu2);                     \\\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);                \\\n"
        "                bool pred_ok = true;                                          \\\n"
        "                if (step == 0u) {                                             \\\n"
        "                    if (l < m) d1[l] = f1[l];                                 \\\n"
        "                    if (l < n) d2[l] = f2[l];                                 \\\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);            \\\n"
        "                } else {                                                      \\\n"
        "                    if (l < n) {                                              \\\n"
        "                        float s = 0.0f;                                       \\\n"
        "                        for (uint r = 0u; r < m; r++) s += p1[r] * ac[r * (STRIDE) + l];\\\n"
        "                        p_at[l] = s;                                          \\\n"
        "                    }                                                         \\\n"
        "                    if (l < m) {                                              \\\n"
        "                        float s = 0.0f;                                       \\\n"
        "                        uint ro = l * (STRIDE);                               \\\n"
        "                        for (uint c = 0u; c < n; c++) s += bc[ro + c] * p2[c];\\\n"
        "                        b_q[l] = s;                                           \\\n"
        "                    }                                                         \\\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);            \\\n"
        "                    float lam2 = lam_prev * lam_prev;                         \\\n"
        "                    if (m <= n) {                                             \\\n"
        "                        for (uint idx = l; idx < m * m; idx += 32u) {         \\\n"
        "                            uint r = idx / m, k = idx - r * m;                \\\n"
        "                            float sum = 0.0f;                                 \\\n"
        "                            uint ro = r * (STRIDE), ko = k * (STRIDE);        \\\n"
        "                            float bqk = b_q[k];                               \\\n"
        "                            for (uint c = 0u; c < n; c++) {                   \\\n"
        "                                sum += p2[c] * (ac[ro + c] - p_at[c]) * (bc[ko + c] - bqk);\\\n"
        "                            }                                                 \\\n"
        "                            smat[r * (STRIDE) + k] = (r == k ? (1.0f + damp) : 0.0f) - lam2 * p1[r] * sum;\\\n"
        "                        }                                                     \\\n"
        "                        if (l < m) {                                          \\\n"
        "                            float s = 0.0f;                                   \\\n"
        "                            uint ro = l * (STRIDE);                           \\\n"
        "                            for (uint c = 0u; c < n; c++) s += (ac[ro + c] - p_at[c]) * f2[c];\\\n"
        "                            d1[l] = f1[l] + lam_prev * p1[l] * s;             \\\n"
        "                        }                                                     \\\n"
        "                        simdgroup_barrier(mem_flags::mem_threadgroup);        \\\n"
        "                        pred_ok = sg32_lu_solve(smat, d1, m, (STRIDE), damp, l);\\\n"
        "                        if (pred_ok && l < n) {                               \\\n"
        "                            float s = 0.0f;                                   \\\n"
        "                            for (uint r = 0u; r < m; r++) s += (bc[r * (STRIDE) + l] - b_q[r]) * d1[r];\\\n"
        "                            d2[l] = f2[l] + lam_prev * p2[l] * s;             \\\n"
        "                        }                                                     \\\n"
        "                        simdgroup_barrier(mem_flags::mem_threadgroup);        \\\n"
        "                    } else {                                                  \\\n"
        "                        for (uint idx = l; idx < n * n; idx += 32u) {         \\\n"
        "                            uint c = idx / n, k = idx - c * n;                \\\n"
        "                            float sum = 0.0f;                                 \\\n"
        "                            float pak = p_at[k];                              \\\n"
        "                            for (uint r = 0u; r < m; r++) {                   \\\n"
        "                                sum += p1[r] * (bc[r * (STRIDE) + c] - b_q[r]) * (ac[r * (STRIDE) + k] - pak);\\\n"
        "                            }                                                 \\\n"
        "                            smat[c * (STRIDE) + k] = (c == k ? (1.0f + damp) : 0.0f) - lam2 * p2[c] * sum;\\\n"
        "                        }                                                     \\\n"
        "                        if (l < n) {                                          \\\n"
        "                            float s = 0.0f;                                   \\\n"
        "                            for (uint r = 0u; r < m; r++) s += (bc[r * (STRIDE) + l] - b_q[r]) * f1[r];\\\n"
        "                            d2[l] = f2[l] + lam_prev * p2[l] * s;             \\\n"
        "                        }                                                     \\\n"
        "                        simdgroup_barrier(mem_flags::mem_threadgroup);        \\\n"
        "                        pred_ok = sg32_lu_solve(smat, d2, n, (STRIDE), damp, l);\\\n"
        "                        if (pred_ok && l < m) {                               \\\n"
        "                            float s = 0.0f;                                   \\\n"
        "                            uint ro = l * (STRIDE);                           \\\n"
        "                            for (uint c = 0u; c < n; c++) s += (ac[ro + c] - p_at[c]) * d2[c];\\\n"
        "                            d1[l] = f1[l] + lam_prev * p1[l] * s;             \\\n"
        "                        }                                                     \\\n"
        "                        simdgroup_barrier(mem_flags::mem_threadgroup);        \\\n"
        "                    }                                                         \\\n"
        "                }                                                             \\\n"
        "                if (pred_ok) {                                                \\\n"
        "                    float lim = 1.0f;                                         \\\n"
        "                    if (l < m && d1[l] < 0.0f && s1[l] + dl * d1[l] < 0.1f * s1[l]) {\\\n"
        "                        lim = fmin(lim, (0.9f * s1[l]) / (-dl * d1[l]));      \\\n"
        "                    }                                                         \\\n"
        "                    if (l < n && d2[l] < 0.0f && s2[l] + dl * d2[l] < 0.1f * s2[l]) {\\\n"
        "                        lim = fmin(lim, (0.9f * s2[l]) / (-dl * d2[l]));      \\\n"
        "                    }                                                         \\\n"
        "                    float sc = simd_min(lim) * dl;                            \\\n"
        "                    if (l < m) s1[l] += sc * d1[l];                           \\\n"
        "                    if (l < n) s2[l] += sc * d2[l];                           \\\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);            \\\n"
        "                    sg32_clip_renorm(s1, m, l);                               \\\n"
        "                    sg32_clip_renorm(s2, n, l);                               \\\n"
        "                }                                                             \\\n"
        "            }                                                                 \\\n"
        "            for (uint nw = 0u; nw < max_nw; nw++) {                           \\\n"
        "                if (l < m) {                                                  \\\n"
        "                    float s = 0.0f;                                           \\\n"
        "                    uint ro = l * (STRIDE);                                   \\\n"
        "                    for (uint c = 0u; c < n; c++) s += ac[ro + c] * s2[c];    \\\n"
        "                    u1[l] = s; z1[l] = lam * s;                               \\\n"
        "                }                                                             \\\n"
        "                if (l < n) {                                                  \\\n"
        "                    float s = 0.0f;                                           \\\n"
        "                    for (uint r = 0u; r < m; r++) s += bc[r * (STRIDE) + l] * s1[r];\\\n"
        "                    u2[l] = s; z2[l] = lam * s;                               \\\n"
        "                }                                                             \\\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);                \\\n"
        "                if (!sg32_softmax(z1, p1, m, l) || !sg32_softmax(z2, p2, n, l)) {\\\n"
        "                    if (l == 0u) st_set_flag(st, ST_NONFINITE);               \\\n"
        "                    return;                                                   \\\n"
        "                }                                                             \\\n"
        "                float df1 = (l < m) ? (s1[l] - p1[l]) : 0.0f;                 \\\n"
        "                float df2 = (l < n) ? (s2[l] - p2[l]) : 0.0f;                 \\\n"
        "                if (l < m) f1[l] = df1;                                       \\\n"
        "                if (l < n) f2[l] = df2;                                       \\\n"
        "                float r_inf = simd_max(fmax(fabs(df1), fabs(df2)));           \\\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);                \\\n"
        "                if (!fixed_nw && r_inf <= tol) break;                         \\\n"
        "                total_nw++;                                                   \\\n"
        "                if (l < n) {                                                  \\\n"
        "                    float s = 0.0f;                                           \\\n"
        "                    for (uint r = 0u; r < m; r++) s += p1[r] * ac[r * (STRIDE) + l];\\\n"
        "                    p_at[l] = s;                                              \\\n"
        "                }                                                             \\\n"
        "                if (l < m) {                                                  \\\n"
        "                    float s = 0.0f;                                           \\\n"
        "                    uint ro = l * (STRIDE);                                   \\\n"
        "                    for (uint c = 0u; c < n; c++) s += bc[ro + c] * p2[c];    \\\n"
        "                    b_q[l] = s;                                               \\\n"
        "                }                                                             \\\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);                \\\n"
        "                float lam2 = lam * lam;                                       \\\n"
        "                bool solved = false;                                          \\\n"
        "                if (m <= n) {                                                 \\\n"
        "                    for (uint idx = l; idx < m * m; idx += 32u) {             \\\n"
        "                        uint r = idx / m, k = idx - r * m;                    \\\n"
        "                        float sum = 0.0f;                                     \\\n"
        "                        uint ro = r * (STRIDE), ko = k * (STRIDE);            \\\n"
        "                        float bqk = b_q[k];                                   \\\n"
        "                        for (uint c = 0u; c < n; c++) {                       \\\n"
        "                            sum += p2[c] * (ac[ro + c] - p_at[c]) * (bc[ko + c] - bqk);\\\n"
        "                        }                                                     \\\n"
        "                        smat[r * (STRIDE) + k] = (r == k ? (1.0f + damp) : 0.0f) - lam2 * p1[r] * sum;\\\n"
        "                    }                                                         \\\n"
        "                    if (l < m) {                                              \\\n"
        "                        float s = 0.0f;                                       \\\n"
        "                        uint ro = l * (STRIDE);                               \\\n"
        "                        for (uint c = 0u; c < n; c++) s += (ac[ro + c] - p_at[c]) * f2[c];\\\n"
        "                        d1[l] = -(f1[l] + lam * p1[l] * s);                   \\\n"
        "                    }                                                         \\\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);            \\\n"
        "                    solved = sg32_lu_solve(smat, d1, m, (STRIDE), damp, l);   \\\n"
        "                    if (solved && l < n) {                                    \\\n"
        "                        float s = 0.0f;                                       \\\n"
        "                        for (uint r = 0u; r < m; r++) s += (bc[r * (STRIDE) + l] - b_q[r]) * d1[r];\\\n"
        "                        d2[l] = -f2[l] + lam * p2[l] * s;                     \\\n"
        "                    }                                                         \\\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);            \\\n"
        "                } else {                                                      \\\n"
        "                    for (uint idx = l; idx < n * n; idx += 32u) {             \\\n"
        "                        uint c = idx / n, k = idx - c * n;                    \\\n"
        "                        float sum = 0.0f;                                     \\\n"
        "                        float pak = p_at[k];                                  \\\n"
        "                        for (uint r = 0u; r < m; r++) {                       \\\n"
        "                            sum += p1[r] * (bc[r * (STRIDE) + c] - b_q[r]) * (ac[r * (STRIDE) + k] - pak);\\\n"
        "                        }                                                     \\\n"
        "                        smat[c * (STRIDE) + k] = (c == k ? (1.0f + damp) : 0.0f) - lam2 * p2[c] * sum;\\\n"
        "                    }                                                         \\\n"
        "                    if (l < n) {                                              \\\n"
        "                        float s = 0.0f;                                       \\\n"
        "                        for (uint r = 0u; r < m; r++) s += (bc[r * (STRIDE) + l] - b_q[r]) * f1[r];\\\n"
        "                        d2[l] = -(f2[l] + lam * p2[l] * s);                   \\\n"
        "                    }                                                         \\\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);            \\\n"
        "                    solved = sg32_lu_solve(smat, d2, n, (STRIDE), damp, l);   \\\n"
        "                    if (solved && l < m) {                                    \\\n"
        "                        float s = 0.0f;                                       \\\n"
        "                        uint ro = l * (STRIDE);                               \\\n"
        "                        for (uint c = 0u; c < n; c++) s += (ac[ro + c] - p_at[c]) * d2[c];\\\n"
        "                        d1[l] = -f1[l] + lam * p1[l] * s;                     \\\n"
        "                    }                                                         \\\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);            \\\n"
        "                }                                                             \\\n"
        "                bool accepted = false;                                        \\\n"
        "                if (solved) {                                                 \\\n"
        "                    float alpha = 1.0f;                                       \\\n"
        "                    for (int ls = 0; ls < 5; ls++) {                          \\\n"
        "                        if (l < m) t1[l] = s1[l] + alpha * d1[l];             \\\n"
        "                        if (l < n) t2[l] = s2[l] + alpha * d2[l];             \\\n"
        "                        simdgroup_barrier(mem_flags::mem_threadgroup);        \\\n"
        "                        sg32_clip_renorm(t1, m, l);                           \\\n"
        "                        sg32_clip_renorm(t2, n, l);                           \\\n"
        "                        if (l < m) {                                          \\\n"
        "                            float s = 0.0f;                                   \\\n"
        "                            uint ro = l * (STRIDE);                           \\\n"
        "                            for (uint c = 0u; c < n; c++) s += ac[ro + c] * t2[c];\\\n"
        "                            z1[l] = lam * s;                                  \\\n"
        "                        }                                                     \\\n"
        "                        if (l < n) {                                          \\\n"
        "                            float s = 0.0f;                                   \\\n"
        "                            for (uint r = 0u; r < m; r++) s += bc[r * (STRIDE) + l] * t1[r];\\\n"
        "                            z2[l] = lam * s;                                  \\\n"
        "                        }                                                     \\\n"
        "                        simdgroup_barrier(mem_flags::mem_threadgroup);        \\\n"
        "                        if (sg32_softmax(z1, u1, m, l) && sg32_softmax(z2, u2, n, l)) {\\\n"
        "                            float nr1 = (l < m) ? fabs(t1[l] - u1[l]) : 0.0f; \\\n"
        "                            float nr2 = (l < n) ? fabs(t2[l] - u2[l]) : 0.0f; \\\n"
        "                            float nr = simd_max(fmax(nr1, nr2));            \\\n"
        "                            if (nr < r_inf || nr <= tol) {                    \\\n"
        "                                if (l < m) s1[l] = t1[l];                     \\\n"
        "                                if (l < n) s2[l] = t2[l];                     \\\n"
        "                                simdgroup_barrier(mem_flags::mem_threadgroup);\\\n"
        "                                accepted = true;                              \\\n"
        "                                break;                                        \\\n"
        "                            }                                                 \\\n"
        "                        }                                                     \\\n"
        "                        alpha *= 0.5f;                                        \\\n"
        "                    }                                                         \\\n"
        "                }                                                             \\\n"
        "                if (!accepted) {                                              \\\n"
        "                    if (l < m) s1[l] = 0.5f * (s1[l] + p1[l]);                \\\n"
        "                    if (l < n) s2[l] = 0.5f * (s2[l] + p2[l]);                \\\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);            \\\n"
        "                    sg32_clip_renorm(s1, m, l);                               \\\n"
        "                    sg32_clip_renorm(s2, n, l);                               \\\n"
        "                }                                                             \\\n"
        "            }                                                                 \\\n"
        "        }                                                                     \\\n"
        "    }                                                                         \\\n"
        "    if (l < m) {                                                              \\\n"
        "        float s = 0.0f;                                                       \\\n"
        "        uint ro = l * (STRIDE);                                               \\\n"
        "        for (uint c = 0u; c < n; c++) s += ac[ro + c] * s2[c];                \\\n"
        "        u1[l] = s; z1[l] = lmax * s;                                          \\\n"
        "    }                                                                         \\\n"
        "    if (l < n) {                                                              \\\n"
        "        float s = 0.0f;                                                       \\\n"
        "        for (uint r = 0u; r < m; r++) s += bc[r * (STRIDE) + l] * s1[r];      \\\n"
        "        u2[l] = s; z2[l] = lmax * s;                                          \\\n"
        "    }                                                                         \\\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);                            \\\n"
        "    if (!sg32_softmax(z1, p1, m, l) || !sg32_softmax(z2, p2, n, l)) {         \\\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);                           \\\n"
        "        return;                                                               \\\n"
        "    }                                                                         \\\n"
        "    if (simd_any((l < m && !isfinite(u1[l])) || (l < n && !isfinite(u2[l])))) {\\\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);                           \\\n"
        "        return;                                                               \\\n"
        "    }                                                                         \\\n"
        "    float max_u1 = simd_max(l < m ? u1[l] : -INFINITY);                       \\\n"
        "    float max_u2 = simd_max(l < n ? u2[l] : -INFINITY);                       \\\n"
        "    float pay1 = simd_sum(l < m ? s1[l] * u1[l] : 0.0f);                      \\\n"
        "    float pay2 = simd_sum(l < n ? s2[l] * u2[l] : 0.0f);                      \\\n"
        "    float d_r = fmax(l < m ? fabs(s1[l] - p1[l]) : 0.0f,                      \\\n"
        "                     l < n ? fabs(s2[l] - p2[l]) : 0.0f);                     \\\n"
        "    float qre_res = simd_max(!isfinite(d_r) ? INFINITY : d_r);                \\\n"
        "    float raw_eps1 = max_u1 - pay1;                                           \\\n"
        "    float raw_eps2 = max_u2 - pay2;                                           \\\n"
        "    float eps1 = fmax(0.0f, raw_eps1);                                        \\\n"
        "    float eps2 = fmax(0.0f, raw_eps2);                                        \\\n"
        "    float nash_eps = fmax(eps1, eps2);                                        \\\n"
        "    float eu1 = pay1 + amid, eu2 = pay2 + bmid;                               \\\n"
        "    if (!isfinite(max_u1) || !isfinite(max_u2) || !isfinite(pay1) ||          \\\n"
        "        !isfinite(pay2) || !isfinite(raw_eps1) || !isfinite(raw_eps2) ||      \\\n"
        "        !isfinite(qre_res) || !isfinite(nash_eps) || !isfinite(eu1) ||        \\\n"
        "        !isfinite(eu2)) {                                                     \\\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);                           \\\n"
        "        return;                                                               \\\n"
        "    }                                                                         \\\n"
        "    if (l < m) x_out[size_t(g) * size_t(m) + l] = s1[l];                      \\\n"
        "    if (l < n) y_out[size_t(g) * size_t(n) + l] = s2[l];                      \\\n"
        "    if (l == 0u) {                                                            \\\n"
        "        if ((p.mask & 1u) != 0u) {                                            \\\n"
        "            device float *dg = diag_out + size_t(g) * 4u;                     \\\n"
        "            dg[0] = qre_res; dg[1] = nash_eps; dg[2] = eu1; dg[3] = eu2;      \\\n"
        "        }                                                                     \\\n"
        "        if ((p.mask & 2u) != 0u) {                                            \\\n"
        "            st_max_it(st, total_nw);                                          \\\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;                            \\\n"
        "            for (uint i = 0u; i < m; i++) {                                   \\\n"
        "                float v = s1[i]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\\\n"
        "            }                                                                 \\\n"
        "            for (uint c = 0u; c < n; c++) {                                   \\\n"
        "                float v = s2[c]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\\\n"
        "            }                                                                 \\\n"
        "            device float *mo = met + size_t(local_g) * 5u;                    \\\n"
        "            mo[0] = eu1 + eu2; mo[1] = qre_res; mo[2] = sc; mo[3] = ss; mo[4] = pk;\\\n"
        "        }                                                                     \\\n"
        "    }                                                                         \\\n"
        "}\n"
        "QRE_SG_KERNEL(k_qre_sg16, 16u, 17u)\n"
        "QRE_SG_KERNEL(k_qre_sg32, 32u, 33u)\n"
        "\n"
        "// 64-thread TG general QRE solver for 32 < max(m, n) <= 64 using device scratch.\n"
        "inline bool tg64_softmax(threadgroup float *z, threadgroup float *out,\n"
        "                         uint n, uint l, threadgroup float *s2, threadgroup uint *u2) {\n"
        "    bool nf = (l < n) ? !isfinite(z[l]) : false;\n"
        "    if (tg64_any(nf, l, u2)) return false;\n"
        "    float mx = tg64_max(l < n ? z[l] : -INFINITY, l, s2);\n"
        "    float e = (l < n) ? exp(z[l] - mx) : 0.0f;\n"
        "    float s = tg64_sum(e, l, s2);\n"
        "    if (!isfinite(s) || s <= 0.0f) return false;\n"
        "    if (l < n) out[l] = e / s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "inline void tg64_clip_renorm(threadgroup float *v, uint n, uint l, threadgroup float *s2) {\n"
        "    float val = (l < n && v[l] > 0.0f) ? v[l] : 0.0f;\n"
        "    float s = tg64_sum(val, l, s2);\n"
        "    if (l < n) v[l] = (s > 0.0f && isfinite(s)) ? (val / s) : (1.0f / float(n));\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "inline bool tg64_lu_solve_dev(device float *mat, threadgroup float *rhs,\n"
        "                              uint k, float damp, uint l,\n"
        "                              threadgroup float *s2, threadgroup uint *u2) {\n"
        "    for (uint col = 0u; col < k; col++) {\n"
        "        float av = (l >= col && l < k) ? fabs(mat[l * k + col]) : -1.0f;\n"
        "        if (tg64_any((l >= col && l < k) && !isfinite(av), l, u2)) return false;\n"
        "        float best_v = tg64_max(av, l, s2);\n"
        "        uint cand = (l >= col && l < k && av == best_v) ? l : 64u;\n"
        "        uint b0 = simd_min(cand);\n"
        "        if ((l & 31u) == 0u) u2[l >> 5] = b0;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint best = min(u2[0], u2[1]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (best >= k) return false;\n"
        "        if (best != col) {\n"
        "            if (l < k) {\n"
        "                float tmp = mat[col * k + l];\n"
        "                mat[col * k + l] = mat[best * k + l];\n"
        "                mat[best * k + l] = tmp;\n"
        "            }\n"
        "            if (l == 0u) {\n"
        "                float tr = rhs[col]; rhs[col] = rhs[best]; rhs[best] = tr;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float diag = mat[col * k + col];\n"
        "        if (fabs(diag) < 1.0e-10f) {\n"
        "            float add = fmax(damp, 1.0e-5f);\n"
        "            diag = (diag >= 0.0f) ? (diag + add) : (diag - add);\n"
        "            if (l == 0u) mat[col * k + col] = diag;\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (l > col && l < k) {\n"
        "            float fac = mat[l * k + col] / diag;\n"
        "            mat[l * k + col] = fac;\n"
        "            for (uint c = col + 1u; c < k; c++) {\n"
        "                mat[l * k + c] -= fac * mat[col * k + c];\n"
        "            }\n"
        "            rhs[l] -= fac * rhs[col];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (int r = int(k) - 1; r >= 0; r--) {\n"
        "        float diag = mat[uint(r) * k + uint(r)];\n"
        "        if (!isfinite(diag) || fabs(diag) < F_FLT_MIN) return false;\n"
        "        float xr = rhs[r] / diag;\n"
        "        if (!isfinite(xr)) return false;\n"
        "        if (l == 0u) rhs[r] = xr;\n"
        "        if (l < uint(r)) rhs[l] -= mat[l * k + uint(r)] * xr;\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "kernel void k_qre_tg64(device const float *a_in [[buffer(0)]],\n"
        "                       device const float *b_in [[buffer(1)]],\n"
        "                       device float *x_out [[buffer(2)]],\n"
        "                       device float *y_out [[buffer(3)]],\n"
        "                       device float *diag_out [[buffer(4)]],\n"
        "                       device float *scratch [[buffer(5)]],\n"
        "                       device float *met [[buffer(6)]],\n"
        "                       device GameStatDev *st [[buffer(7)]],\n"
        "                       constant QreP &p [[buffer(8)]],\n"
        "                       uint l [[thread_position_in_threadgroup]],\n"
        "                       uint local_g [[threadgroup_position_in_grid]]) {\n"
        "    uint cnt = p.g1 - p.g0;\n"
        "    if (local_g >= cnt) return;\n"
        "    uint g = p.g0 + local_g;\n"
        "    uint m = p.m, n = p.n, mn = m * n;\n"
        "    uint kdim = min(m, n);\n"
        "    size_t per_g = size_t(mn) * 2u + size_t(kdim) * size_t(kdim);\n"
        "    device float *ac = scratch + size_t(local_g) * per_g;\n"
        "    device float *bc = ac + mn;\n"
        "    device float *smat = bc + mn;\n"
        "\n"
        "    threadgroup float s1[64], s2v[64], p1[64], p2[64];\n"
        "    threadgroup float f1[64], f2[64], u1[64], u2v[64];\n"
        "    threadgroup float d1[64], d2[64], t1[64], t2[64];\n"
        "    threadgroup float p_at[64], b_q[64], z1[64], z2[64];\n"
        "    threadgroup float s2[2];\n"
        "    threadgroup uint u2[2];\n"
        "\n"
        "    device const float *ag = a_in + size_t(g) * size_t(mn);\n"
        "    device const float *bg = b_in + size_t(g) * size_t(mn);\n"
        "    float amin_l = INFINITY, amax_l = -INFINITY;\n"
        "    float bmin_l = INFINITY, bmax_l = -INFINITY;\n"
        "    bool nf = false;\n"
        "    for (uint idx = l; idx < mn; idx += 64u) {\n"
        "        float va = ag[idx], vb = bg[idx];\n"
        "        if (!isfinite(va) || !isfinite(vb)) nf = true;\n"
        "        else {\n"
        "            amin_l = fmin(amin_l, va); amax_l = fmax(amax_l, va);\n"
        "            bmin_l = fmin(bmin_l, vb); bmax_l = fmax(bmax_l, vb);\n"
        "        }\n"
        "    }\n"
        "    if (tg64_any(nf, l, u2)) { if (l == 0u) st_set_flag(st, ST_NONFINITE); return; }\n"
        "    float amid = 0.5f * tg64_min(amin_l, l, s2) + 0.5f * tg64_max(amax_l, l, s2);\n"
        "    float bmid = 0.5f * tg64_min(bmin_l, l, s2) + 0.5f * tg64_max(bmax_l, l, s2);\n"
        "    for (uint idx = l; idx < mn; idx += 64u) {\n"
        "        ac[idx] = ag[idx] - amid;\n"
        "        bc[idx] = bg[idx] - bmid;\n"
        "    }\n"
        "    if (l < m) s1[l] = 1.0f / float(m);\n"
        "    if (l < n) s2v[l] = 1.0f / float(n);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint max_nw = p.max_newton == 0u ? 6u : p.max_newton;\n"
        "    float lmax = p.lambda_max;\n"
        "    float tol = p.tol == 0.0f ? 1.0e-6f : p.tol;\n"
        "    float damp = p.damping == 0.0f ? 1.0e-6f : p.damping;\n"
        "    bool fixed_nw = ((p.flags & 1u) != 0u);\n"
        "    bool no_pred = ((p.flags & 2u) != 0u);\n"
        "    float dl = lmax / float(p.n_steps);\n"
        "    uint total_nw = 0u;\n"
        "\n"
        "    if (lmax > 0.0f) {\n"
        "        for (uint step = 0u; step < p.n_steps; step++) {\n"
        "            float lam_prev = float(step) * dl;\n"
        "            float lam = (step + 1u == p.n_steps) ? lmax : (float(step + 1u) * dl);\n"
        "\n"
        "            if (!no_pred) {\n"
        "                if (l < m) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint c = 0u; c < n; c++) s += ac[l * n + c] * s2v[c];\n"
        "                    u1[l] = s; z1[l] = lam_prev * s;\n"
        "                }\n"
        "                if (l < n) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint r = 0u; r < m; r++) s += bc[r * n + l] * s1[r];\n"
        "                    u2v[l] = s; z2[l] = lam_prev * s;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (!tg64_softmax(z1, p1, m, l, s2, u2) || !tg64_softmax(z2, p2, n, l, s2, u2)) {\n"
        "                    if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "                }\n"
        "                float mu1 = tg64_sum(l < m ? p1[l] * u1[l] : 0.0f, l, s2);\n"
        "                float mu2 = tg64_sum(l < n ? p2[l] * u2v[l] : 0.0f, l, s2);\n"
        "                if (l < m) f1[l] = p1[l] * (u1[l] - mu1);\n"
        "                if (l < n) f2[l] = p2[l] * (u2v[l] - mu2);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "                bool pred_ok = true;\n"
        "                if (step == 0u) {\n"
        "                    if (l < m) d1[l] = f1[l];\n"
        "                    if (l < n) d2[l] = f2[l];\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                } else {\n"
        "                    if (l < n) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint r = 0u; r < m; r++) s += p1[r] * ac[r * n + l];\n"
        "                        p_at[l] = s;\n"
        "                    }\n"
        "                    if (l < m) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint c = 0u; c < n; c++) s += bc[l * n + c] * p2[c];\n"
        "                        b_q[l] = s;\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    float lam2 = lam_prev * lam_prev;\n"
        "                    if (m <= n) {\n"
        "                        for (uint idx = l; idx < m * m; idx += 64u) {\n"
        "                            uint r = idx / m, k = idx - r * m;\n"
        "                            float sum = 0.0f;\n"
        "                            for (uint c = 0u; c < n; c++) {\n"
        "                                sum += p2[c] * (ac[r * n + c] - p_at[c]) * (bc[k * n + c] - b_q[k]);\n"
        "                            }\n"
        "                            smat[r * m + k] = (r == k ? (1.0f + damp) : 0.0f) - lam2 * p1[r] * sum;\n"
        "                        }\n"
        "                        if (l < m) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint c = 0u; c < n; c++) s += (ac[l * n + c] - p_at[c]) * f2[c];\n"
        "                            d1[l] = f1[l] + lam_prev * p1[l] * s;\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                        pred_ok = tg64_lu_solve_dev(smat, d1, m, damp, l, s2, u2);\n"
        "                        if (pred_ok && l < n) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint r = 0u; r < m; r++) s += (bc[r * n + l] - b_q[r]) * d1[r];\n"
        "                            d2[l] = f2[l] + lam_prev * p2[l] * s;\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    } else {\n"
        "                        for (uint idx = l; idx < n * n; idx += 64u) {\n"
        "                            uint c = idx / n, k = idx - c * n;\n"
        "                            float sum = 0.0f;\n"
        "                            for (uint r = 0u; r < m; r++) {\n"
        "                                sum += p1[r] * (bc[r * n + c] - b_q[r]) * (ac[r * n + k] - p_at[k]);\n"
        "                            }\n"
        "                            smat[c * n + k] = (c == k ? (1.0f + damp) : 0.0f) - lam2 * p2[c] * sum;\n"
        "                        }\n"
        "                        if (l < n) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint r = 0u; r < m; r++) s += (bc[r * n + l] - b_q[r]) * f1[r];\n"
        "                            d2[l] = f2[l] + lam_prev * p2[l] * s;\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                        pred_ok = tg64_lu_solve_dev(smat, d2, n, damp, l, s2, u2);\n"
        "                        if (pred_ok && l < m) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint c = 0u; c < n; c++) s += (ac[l * n + c] - p_at[c]) * d2[c];\n"
        "                            d1[l] = f1[l] + lam_prev * p1[l] * s;\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    }\n"
        "                }\n"
        "                if (pred_ok) {\n"
        "                    float lim = 1.0f;\n"
        "                    if (l < m && d1[l] < 0.0f && s1[l] + dl * d1[l] < 0.1f * s1[l]) {\n"
        "                        lim = fmin(lim, (0.9f * s1[l]) / (-dl * d1[l]));\n"
        "                    }\n"
        "                    if (l < n && d2[l] < 0.0f && s2v[l] + dl * d2[l] < 0.1f * s2v[l]) {\n"
        "                        lim = fmin(lim, (0.9f * s2v[l]) / (-dl * d2[l]));\n"
        "                    }\n"
        "                    float sc = tg64_min(lim, l, s2) * dl;\n"
        "                    if (l < m) s1[l] += sc * d1[l];\n"
        "                    if (l < n) s2v[l] += sc * d2[l];\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    tg64_clip_renorm(s1, m, l, s2);\n"
        "                    tg64_clip_renorm(s2v, n, l, s2);\n"
        "                }\n"
        "            }\n"
        "\n"
        "            for (uint nw = 0u; nw < max_nw; nw++) {\n"
        "                if (l < m) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint c = 0u; c < n; c++) s += ac[l * n + c] * s2v[c];\n"
        "                    u1[l] = s; z1[l] = lam * s;\n"
        "                }\n"
        "                if (l < n) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint r = 0u; r < m; r++) s += bc[r * n + l] * s1[r];\n"
        "                    u2v[l] = s; z2[l] = lam * s;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (!tg64_softmax(z1, p1, m, l, s2, u2) || !tg64_softmax(z2, p2, n, l, s2, u2)) {\n"
        "                    if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "                }\n"
        "                float df1 = (l < m) ? (s1[l] - p1[l]) : 0.0f;\n"
        "                float df2 = (l < n) ? (s2v[l] - p2[l]) : 0.0f;\n"
        "                if (l < m) f1[l] = df1;\n"
        "                if (l < n) f2[l] = df2;\n"
        "                float r_inf = tg64_max(fmax(fabs(df1), fabs(df2)), l, s2);\n"
        "                if (!fixed_nw && r_inf <= tol) break;\n"
        "                total_nw++;\n"
        "\n"
        "                if (l < n) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint r = 0u; r < m; r++) s += p1[r] * ac[r * n + l];\n"
        "                    p_at[l] = s;\n"
        "                }\n"
        "                if (l < m) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint c = 0u; c < n; c++) s += bc[l * n + c] * p2[c];\n"
        "                    b_q[l] = s;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float lam2 = lam * lam;\n"
        "                bool solved = false;\n"
        "                if (m <= n) {\n"
        "                    for (uint idx = l; idx < m * m; idx += 64u) {\n"
        "                        uint r = idx / m, k = idx - r * m;\n"
        "                        float sum = 0.0f;\n"
        "                        for (uint c = 0u; c < n; c++) {\n"
        "                            sum += p2[c] * (ac[r * n + c] - p_at[c]) * (bc[k * n + c] - b_q[k]);\n"
        "                        }\n"
        "                        smat[r * m + k] = (r == k ? (1.0f + damp) : 0.0f) - lam2 * p1[r] * sum;\n"
        "                    }\n"
        "                    if (l < m) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint c = 0u; c < n; c++) s += (ac[l * n + c] - p_at[c]) * f2[c];\n"
        "                        d1[l] = -(f1[l] + lam * p1[l] * s);\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                    solved = tg64_lu_solve_dev(smat, d1, m, damp, l, s2, u2);\n"
        "                    if (solved && l < n) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint r = 0u; r < m; r++) s += (bc[r * n + l] - b_q[r]) * d1[r];\n"
        "                        d2[l] = -f2[l] + lam * p2[l] * s;\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                } else {\n"
        "                    for (uint idx = l; idx < n * n; idx += 64u) {\n"
        "                        uint c = idx / n, k = idx - c * n;\n"
        "                        float sum = 0.0f;\n"
        "                        for (uint r = 0u; r < m; r++) {\n"
        "                            sum += p1[r] * (bc[r * n + c] - b_q[r]) * (ac[r * n + k] - p_at[k]);\n"
        "                        }\n"
        "                        smat[c * n + k] = (c == k ? (1.0f + damp) : 0.0f) - lam2 * p2[c] * sum;\n"
        "                    }\n"
        "                    if (l < n) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint r = 0u; r < m; r++) s += (bc[r * n + l] - b_q[r]) * f1[r];\n"
        "                        d2[l] = -(f2[l] + lam * p2[l] * s);\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                    solved = tg64_lu_solve_dev(smat, d2, n, damp, l, s2, u2);\n"
        "                    if (solved && l < m) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint c = 0u; c < n; c++) s += (ac[l * n + c] - p_at[c]) * d2[c];\n"
        "                        d1[l] = -f1[l] + lam * p1[l] * s;\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "\n"
        "                bool accepted = false;\n"
        "                if (solved) {\n"
        "                    float alpha = 1.0f;\n"
        "                    for (int ls = 0; ls < 5; ls++) {\n"
        "                        if (l < m) t1[l] = s1[l] + alpha * d1[l];\n"
        "                        if (l < n) t2[l] = s2v[l] + alpha * d2[l];\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        tg64_clip_renorm(t1, m, l, s2);\n"
        "                        tg64_clip_renorm(t2, n, l, s2);\n"
        "                        if (l < m) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint c = 0u; c < n; c++) s += ac[l * n + c] * t2[c];\n"
        "                            z1[l] = lam * s;\n"
        "                        }\n"
        "                        if (l < n) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint r = 0u; r < m; r++) s += bc[r * n + l] * t1[r];\n"
        "                            z2[l] = lam * s;\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        if (tg64_softmax(z1, u1, m, l, s2, u2) && tg64_softmax(z2, u2v, n, l, s2, u2)) {\n"
        "                            float nr1 = (l < m) ? fabs(t1[l] - u1[l]) : 0.0f;\n"
        "                            float nr2 = (l < n) ? fabs(t2[l] - u2v[l]) : 0.0f;\n"
        "                            float nr = tg64_max(fmax(nr1, nr2), l, s2);\n"
        "                            if (nr < r_inf || nr <= tol) {\n"
        "                                if (l < m) s1[l] = t1[l];\n"
        "                                if (l < n) s2v[l] = t2[l];\n"
        "                                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                                accepted = true;\n"
        "                                break;\n"
        "                            }\n"
        "                        }\n"
        "                        alpha *= 0.5f;\n"
        "                    }\n"
        "                }\n"
        "                if (!accepted) {\n"
        "                    if (l < m) s1[l] = 0.5f * (s1[l] + p1[l]);\n"
        "                    if (l < n) s2v[l] = 0.5f * (s2v[l] + p2[l]);\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    tg64_clip_renorm(s1, m, l, s2);\n"
        "                    tg64_clip_renorm(s2v, n, l, s2);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    if (l < m) {\n"
        "        float s = 0.0f;\n"
        "        for (uint c = 0u; c < n; c++) s += ac[l * n + c] * s2v[c];\n"
        "        u1[l] = s; z1[l] = lmax * s;\n"
        "    }\n"
        "    if (l < n) {\n"
        "        float s = 0.0f;\n"
        "        for (uint r = 0u; r < m; r++) s += bc[r * n + l] * s1[r];\n"
        "        u2v[l] = s; z2[l] = lmax * s;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (!tg64_softmax(z1, p1, m, l, s2, u2) || !tg64_softmax(z2, p2, n, l, s2, u2)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    if (tg64_any((l < m && !isfinite(u1[l])) || (l < n && !isfinite(u2v[l])), l, u2)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    float max_u1 = tg64_max(l < m ? u1[l] : -INFINITY, l, s2);\n"
        "    float max_u2 = tg64_max(l < n ? u2v[l] : -INFINITY, l, s2);\n"
        "    float pay1 = tg64_sum(l < m ? s1[l] * u1[l] : 0.0f, l, s2);\n"
        "    float pay2 = tg64_sum(l < n ? s2v[l] * u2v[l] : 0.0f, l, s2);\n"
        "    float d_r = fmax(l < m ? fabs(s1[l] - p1[l]) : 0.0f,\n"
        "                     l < n ? fabs(s2v[l] - p2[l]) : 0.0f);\n"
        "    float qre_res = tg64_max(!isfinite(d_r) ? INFINITY : d_r, l, s2);\n"
        "    float raw_eps1 = max_u1 - pay1;\n"
        "    float raw_eps2 = max_u2 - pay2;\n"
        "    float eps1 = fmax(0.0f, raw_eps1);\n"
        "    float eps2 = fmax(0.0f, raw_eps2);\n"
        "    float nash_eps = fmax(eps1, eps2);\n"
        "    float eu1 = pay1 + amid, eu2 = pay2 + bmid;\n"
        "    if (!isfinite(max_u1) || !isfinite(max_u2) || !isfinite(pay1) ||\n"
        "        !isfinite(pay2) || !isfinite(raw_eps1) || !isfinite(raw_eps2) ||\n"
        "        !isfinite(qre_res) || !isfinite(nash_eps) || !isfinite(eu1) || !isfinite(eu2)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    if (l < m) x_out[size_t(g) * size_t(m) + l] = s1[l];\n"
        "    if (l < n) y_out[size_t(g) * size_t(n) + l] = s2v[l];\n"
        "    if (l == 0u) {\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            device float *dg = diag_out + size_t(g) * 4u;\n"
        "            dg[0] = qre_res; dg[1] = nash_eps; dg[2] = eu1; dg[3] = eu2;\n"
        "        }\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            st_max_it(st, total_nw);\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float v = s1[i]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            for (uint c = 0u; c < n; c++) {\n"
        "                float v = s2v[c]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            device float *mo = met + size_t(local_g) * 5u;\n"
        "            mo[0] = eu1 + eu2; mo[1] = qre_res; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ===========================================================================\n"
        "// PILLAR 4: Batched Correlated Equilibrium (CE) & CCE Solver\n"
        "// ===========================================================================\n"
        "\n"
        "// Exact Euclidean simplex projection over n elements in threadgroup SRAM (64 threads).\n"
        "inline bool tg64_simplex_proj_tg(threadgroup float *v, threadgroup float *out,\n"
        "                                 uint n, uint tid, threadgroup float *s2,\n"
        "                                 threadgroup uint *u2) {\n"
        "    float lsum = 0.0f, lmx = -INFINITY;\n"
        "    bool nf = false;\n"
        "    for (uint i = tid; i < n; i += 64u) {\n"
        "        float val = v[i];\n"
        "        if (!isfinite(val)) nf = true;\n"
        "        else { lsum += val; lmx = fmax(lmx, val); }\n"
        "    }\n"
        "    if (tg64_any(nf, tid, u2)) return false;\n"
        "    float sum = tg64_sum(lsum, tid, s2);\n"
        "    float mx = tg64_max(lmx, tid, s2);\n"
        "    float theta = (sum - 1.0f) / float(n);\n"
        "    uint prev_cnt = n + 1u;\n"
        "    for (uint iter = 0u; iter < 24u; iter++) {\n"
        "        float asum = 0.0f;\n"
        "        uint acnt = 0u;\n"
        "        for (uint i = tid; i < n; i += 64u) {\n"
        "            if (v[i] > theta) { asum += v[i]; acnt++; }\n"
        "        }\n"
        "        float gasum = tg64_sum(asum, tid, s2);\n"
        "        uint s_c = simd_sum(acnt);\n"
        "        if ((tid & 31u) == 0u) u2[tid >> 5] = s_c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint gcnt = u2[0] + u2[1];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (gcnt == 0u) { theta = mx - 1.0f; break; }\n"
        "        float next_th = (gasum - 1.0f) / float(gcnt);\n"
        "        if (gcnt == prev_cnt || fabs(next_th - theta) <= 1.0e-7f) {\n"
        "            theta = next_th;\n"
        "            break;\n"
        "        }\n"
        "        prev_cnt = gcnt;\n"
        "        theta = next_th;\n"
        "    }\n"
        "    float psum_l = 0.0f;\n"
        "    for (uint i = tid; i < n; i += 64u) {\n"
        "        float val = v[i] - theta;\n"
        "        float cl = val > 0.0f ? val : 0.0f;\n"
        "        out[i] = cl;\n"
        "        psum_l += cl;\n"
        "    }\n"
        "    float psum = tg64_sum(psum_l, tid, s2);\n"
        "    if (!isfinite(psum) || psum <= 0.0f) {\n"
        "        float uni = 1.0f / float(n);\n"
        "        for (uint i = tid; i < n; i += 64u) out[i] = uni;\n"
        "    } else {\n"
        "        for (uint i = tid; i < n; i += 64u) out[i] = out[i] / psum;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "// Single-simdgroup (32-thread) zero-barrier simplex projection for n <= 256.\n"
        "inline bool sg32_simplex_proj_tg(threadgroup float *v, threadgroup float *out,\n"
        "                                 uint n, uint l) {\n"
        "    float lsum = 0.0f, lmx = -INFINITY;\n"
        "    bool nf = false;\n"
        "    for (uint i = l; i < n; i += 32u) {\n"
        "        float val = v[i];\n"
        "        if (!isfinite(val)) nf = true;\n"
        "        else { lsum += val; lmx = fmax(lmx, val); }\n"
        "    }\n"
        "    if (simd_any(nf)) return false;\n"
        "    float sum = simd_sum(lsum);\n"
        "    float mx = simd_max(lmx);\n"
        "    float theta = (sum - 1.0f) / float(n);\n"
        "    uint prev_cnt = n + 1u;\n"
        "    for (uint iter = 0u; iter < 24u; iter++) {\n"
        "        float asum = 0.0f;\n"
        "        uint acnt = 0u;\n"
        "        for (uint i = l; i < n; i += 32u) {\n"
        "            float val = v[i];\n"
        "            if (val > theta) { asum += val; acnt++; }\n"
        "        }\n"
        "        float gasum = simd_sum(asum);\n"
        "        uint gcnt = simd_sum(acnt);\n"
        "        if (gcnt == 0u) { theta = mx - 1.0f; break; }\n"
        "        float next_th = (gasum - 1.0f) / float(gcnt);\n"
        "        if (gcnt == prev_cnt || fabs(next_th - theta) <= 1.0e-7f) {\n"
        "            theta = next_th;\n"
        "            break;\n"
        "        }\n"
        "        prev_cnt = gcnt;\n"
        "        theta = next_th;\n"
        "    }\n"
        "    float psum_l = 0.0f;\n"
        "    for (uint i = l; i < n; i += 32u) {\n"
        "        float cl = v[i] - theta;\n"
        "        cl = cl > 0.0f ? cl : 0.0f;\n"
        "        out[i] = cl;\n"
        "        psum_l += cl;\n"
        "    }\n"
        "    float psum = simd_sum(psum_l);\n"
        "    if (!isfinite(psum) || psum <= 0.0f) {\n"
        "        float uni = 1.0f / float(n);\n"
        "        for (uint i = l; i < n; i += 32u) out[i] = uni;\n"
        "    } else {\n"
        "        for (uint i = l; i < n; i += 32u) out[i] = out[i] / psum;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "// Ultra-high-occupancy 32-thread (1-SG, 6.25 KiB TG-SRAM) CE PDHG for m,n <= 16.\n"
        "kernel void k_ce_pdhg_16(device const float *a_in [[buffer(0)]],\n"
        "                         device const float *b_in [[buffer(1)]],\n"
        "                         device float *mu_out [[buffer(2)]],\n"
        "                         device float *diag_out [[buffer(3)]],\n"
        "                         device float *met [[buffer(4)]],\n"
        "                         device GameStatDev *st [[buffer(5)]],\n"
        "                         constant CeP &p [[buffer(6)]],\n"
        "                         uint l [[thread_position_in_threadgroup]],\n"
        "                         uint local_g [[threadgroup_position_in_grid]]) {\n"
        "    uint cnt = p.g1 - p.g0;\n"
        "    if (local_g >= cnt) return;\n"
        "    uint g = p.g0 + local_g;\n"
        "    uint m = p.m, n = p.n, mn = m * n, mm = m * m, nn = n * n;\n"
        "\n"
        "    threadgroup float an[256], bn[256], mu[256], mu_bar[256], al[256], be[256];\n"
        "    threadgroup float ras[16], rbs[16], u1r[16], u2c[16];\n"
        "    float ma[8], aa[8], ba[8];\n"
        "    for (uint k = 0u; k < 8u; k++) { ma[k] = 0.0f; aa[k] = 0.0f; ba[k] = 0.0f; }\n"
        "\n"
        "    device const float *ag = a_in + size_t(g) * size_t(mn);\n"
        "    device const float *bg = b_in + size_t(g) * size_t(mn);\n"
        "    float amin_l = INFINITY, amax_l = -INFINITY;\n"
        "    float bmin_l = INFINITY, bmax_l = -INFINITY;\n"
        "    bool nf = false;\n"
        "    for (uint idx = l; idx < mn; idx += 32u) {\n"
        "        float va = ag[idx], vb = bg[idx];\n"
        "        if (!isfinite(va) || !isfinite(vb)) nf = true;\n"
        "        else {\n"
        "            amin_l = fmin(amin_l, va); amax_l = fmax(amax_l, va);\n"
        "            bmin_l = fmin(bmin_l, vb); bmax_l = fmax(bmax_l, vb);\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(nf)) { if (l == 0u) st_set_flag(st, ST_NONFINITE); return; }\n"
        "    float amin = simd_min(amin_l), amax = simd_max(amax_l);\n"
        "    float bmin = simd_min(bmin_l), bmax = simd_max(bmax_l);\n"
        "    float sa = 0.5f * amax - 0.5f * amin, sb = 0.5f * bmax - 0.5f * bmin;\n"
        "    float span = fmax(sa, sb);\n"
        "    float amid = 0.5f * amax + 0.5f * amin, bmid = 0.5f * bmax + 0.5f * bmin;\n"
        "    float uni = 1.0f / float(mn);\n"
        "    uint used_it = 1u;\n"
        "\n"
        "    if (!(span >= F_FLT_MIN)) {\n"
        "        for (uint idx = l; idx < mn; idx += 32u) mu[idx] = uni;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        float fa2_l = 0.0f, fb2_l = 0.0f;\n"
        "        for (uint idx = l; idx < mn; idx += 32u) {\n"
        "            float na = (ag[idx] - amid) / span;\n"
        "            float nb = (bg[idx] - bmid) / span;\n"
        "            an[idx] = na; bn[idx] = nb;\n"
        "            fa2_l += na * na; fb2_l += nb * nb;\n"
        "            mu[idx] = uni;\n"
        "        }\n"
        "        for (uint i = l; i < mm; i += 32u) al[i] = 0.0f;\n"
        "        for (uint c = l; c < nn; c += 32u) be[c] = 0.0f;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float fa2 = simd_sum(fa2_l), fb2 = simd_sum(fb2_l);\n"
        "        float rmax_l = 0.0f, cmax_l = 0.0f;\n"
        "        if (l < m) {\n"
        "            float rs = 0.0f;\n"
        "            for (uint c = 0u; c < n; c++) { float v = an[l * n + c]; rs += v * v; }\n"
        "            rmax_l = rs;\n"
        "        }\n"
        "        if (l < n) {\n"
        "            float cs = 0.0f;\n"
        "            for (uint r = 0u; r < m; r++) { float v = bn[r * n + l]; cs += v * v; }\n"
        "            cmax_l = cs;\n"
        "        }\n"
        "        float rmax2 = simd_max(rmax_l), cmax2 = simd_max(cmax_l);\n"
        "        float l_bnd = sqrt(2.0f * (fa2 + float(m) * rmax2 + fb2 + float(n) * cmax2));\n"
        "        if (l_bnd < 1.0e-6f) l_bnd = 1.0f;\n"
        "        float step_sc = p.step_scale == 0.0f ? 1.0f : p.step_scale;\n"
        "        float ratio = step_sc / sqrt(float(mn));\n"
        "        float tau = (0.95f / l_bnd) * ratio;\n"
        "        float sig = (0.95f / l_bnd) / ratio;\n"
        "        float ww = p.welfare_weight;\n"
        "        float w_obj = ww > 0.0f ? (0.25f * ww / (1.0f + 0.25f * ww)) : 0.0f;\n"
        "        float tol = p.tol == 0.0f ? 1.0e-5f : p.tol;\n"
        "        bool fixed_it = ((p.flags & 1u) != 0u);\n"
        "        float w_acc = 0.0f;\n"
        "        ushort r_mn[8], c_mn[8], r_mm[8], c_mm[8], r_nn[8], c_nn[8];\n"
        "        for (uint k = 0u; k < 8u; k++) {\n"
        "            uint idx = l + k * 32u;\n"
        "            r_mn[k] = idx < mn ? ushort(idx / n) : 0u;\n"
        "            c_mn[k] = idx < mn ? ushort(idx - uint(r_mn[k]) * n) : 0u;\n"
        "            r_mm[k] = idx < mm ? ushort(idx / m) : 0u;\n"
        "            c_mm[k] = idx < mm ? ushort(idx - uint(r_mm[k]) * m) : 0u;\n"
        "            r_nn[k] = idx < nn ? ushort(idx / n) : 0u;\n"
        "            c_nn[k] = idx < nn ? ushort(idx - uint(r_nn[k]) * n) : 0u;\n"
        "        }\n"
        "\n"
        "        for (uint it = 0u; it < p.n_iters; it++) {\n"
        "            used_it = it + 1u;\n"
        "            if (l < m) {\n"
        "                float s = 0.0f;\n"
        "                for (uint ip = 0u; ip < m; ip++) s += al[l * m + ip];\n"
        "                ras[l] = s;\n"
        "            }\n"
        "            if (l < n) {\n"
        "                float s = 0.0f;\n"
        "                for (uint cp = 0u; cp < n; cp++) s += be[l * n + cp];\n"
        "                rbs[l] = s;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = 0u; k < 8u; k++) {\n"
        "                uint idx = l + k * 32u;\n"
        "                if (idx < mn) {\n"
        "                    uint r = uint(r_mn[k]), c = uint(c_mn[k]);\n"
        "                    float s_a = 0.0f;\n"
        "                    for (uint ip = 0u; ip < m; ip++) s_a += al[r * m + ip] * an[ip * n + c];\n"
        "                    float s_b = 0.0f;\n"
        "                    for (uint cp = 0u; cp < n; cp++) s_b += bn[r * n + cp] * be[c * n + cp];\n"
        "                    float na = an[idx], nb = bn[idx];\n"
        "                    float gv = -w_obj * (na + nb) + (s_a - ras[r] * na) + (s_b - rbs[c] * nb);\n"
        "                    mu_bar[idx] = mu[idx] - tau * gv;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (!sg32_simplex_proj_tg(mu_bar, mu_bar, mn, l)) {\n"
        "                if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "            }\n"
        "            for (uint k = 0u; k < 8u; k++) {\n"
        "                uint idx = l + k * 32u;\n"
        "                if (idx < mn) {\n"
        "                    float old_m = mu[idx], new_m = mu_bar[idx];\n"
        "                    mu[idx] = new_m;\n"
        "                    mu_bar[idx] = 2.0f * new_m - old_m;\n"
        "                    ma[k] += new_m;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (l < m) {\n"
        "                float s = 0.0f;\n"
        "                for (uint c = 0u; c < n; c++) s += mu_bar[l * n + c] * an[l * n + c];\n"
        "                u1r[l] = s;\n"
        "            }\n"
        "            if (l < n) {\n"
        "                float s = 0.0f;\n"
        "                for (uint r = 0u; r < m; r++) s += mu_bar[r * n + l] * bn[r * n + l];\n"
        "                u2c[l] = s;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint k = 0u; k < 8u; k++) {\n"
        "                uint idx = l + k * 32u;\n"
        "                if (idx < mm) {\n"
        "                    uint r = uint(r_mm[k]), ip = uint(c_mm[k]);\n"
        "                    float nv = 0.0f;\n"
        "                    if (r != ip) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint c = 0u; c < n; c++) s += mu_bar[r * n + c] * an[ip * n + c];\n"
        "                        nv = al[idx] + sig * (s - u1r[r]);\n"
        "                        if (nv < 0.0f) nv = 0.0f;\n"
        "                    }\n"
        "                    al[idx] = nv; aa[k] += nv;\n"
        "                }\n"
        "            }\n"
        "            for (uint k = 0u; k < 8u; k++) {\n"
        "                uint idx = l + k * 32u;\n"
        "                if (idx < nn) {\n"
        "                    uint c = uint(r_nn[k]), cp = uint(c_nn[k]);\n"
        "                    float nv = 0.0f;\n"
        "                    if (c != cp) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint r = 0u; r < m; r++) s += mu_bar[r * n + c] * bn[r * n + cp];\n"
        "                        nv = be[idx] + sig * (s - u2c[c]);\n"
        "                        if (nv < 0.0f) nv = 0.0f;\n"
        "                    }\n"
        "                    be[idx] = nv; ba[k] += nv;\n"
        "                }\n"
        "            }\n"
        "            w_acc += 1.0f;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (((it + 1u) & 31u) == 0u) {\n"
        "                for (uint k = 0u; k < 8u; k++) {\n"
        "                    uint idx = l + k * 32u;\n"
        "                    if (idx < mn) { mu[idx] = ma[k] / w_acc; ma[k] = 0.0f; }\n"
        "                    if (idx < mm) { al[idx] = aa[k] / w_acc; aa[k] = 0.0f; }\n"
        "                    if (idx < nn) { be[idx] = ba[k] / w_acc; ba[k] = 0.0f; }\n"
        "                }\n"
        "                w_acc = 0.0f;\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (!fixed_it && ww == 0.0f) {\n"
        "                    if (l < m) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint c = 0u; c < n; c++) s += mu[l * n + c] * ag[l * n + c];\n"
        "                        u1r[l] = s;\n"
        "                    }\n"
        "                    if (l < n) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint r = 0u; r < m; r++) s += mu[r * n + l] * bg[r * n + l];\n"
        "                        u2c[l] = s;\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    float mr = 0.0f;\n"
        "                    for (uint idx = l; idx < mm; idx += 32u) {\n"
        "                        uint r = idx / m, ip = idx - r * m;\n"
        "                        if (r != ip) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint c = 0u; c < n; c++) s += mu[r * n + c] * ag[ip * n + c];\n"
        "                            float dv = s - u1r[r];\n"
        "                            mr = !isfinite(dv) ? INFINITY : fmax(mr, dv);\n"
        "                        }\n"
        "                    }\n"
        "                    for (uint idx = l; idx < nn; idx += 32u) {\n"
        "                        uint c = idx / n, cp = idx - c * n;\n"
        "                        if (c != cp) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint r = 0u; r < m; r++) s += mu[r * n + c] * bg[r * n + cp];\n"
        "                            float dv = s - u2c[c];\n"
        "                            mr = !isfinite(dv) ? INFINITY : fmax(mr, dv);\n"
        "                        }\n"
        "                    }\n"
        "                    if (simd_max(mr) <= tol) break;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (w_acc > 0.0f) {\n"
        "            for (uint k = 0u; k < 8u; k++) {\n"
        "                uint idx = l + k * 32u;\n"
        "                if (idx < mn) mu[idx] = ma[k] / w_acc;\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    float u1_l = 0.0f, u2_l = 0.0f;\n"
        "    for (uint idx = l; idx < mn; idx += 32u) {\n"
        "        u1_l += mu[idx] * ag[idx];\n"
        "        u2_l += mu[idx] * bg[idx];\n"
        "    }\n"
        "    float u1 = simd_sum(u1_l), u2_tot = simd_sum(u2_l);\n"
        "    if (l < m) {\n"
        "        float s = 0.0f;\n"
        "        for (uint c = 0u; c < n; c++) s += mu[l * n + c] * ag[l * n + c];\n"
        "        u1r[l] = s;\n"
        "    }\n"
        "    if (l < n) {\n"
        "        float s = 0.0f;\n"
        "        for (uint r = 0u; r < m; r++) s += mu[r * n + l] * bg[r * n + l];\n"
        "        u2c[l] = s;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float mr_l = 0.0f;\n"
        "    for (uint idx = l; idx < mm; idx += 32u) {\n"
        "        uint r = idx / m, ip = idx - r * m;\n"
        "        if (r != ip) {\n"
        "            float s = 0.0f;\n"
        "            for (uint c = 0u; c < n; c++) s += mu[r * n + c] * ag[ip * n + c];\n"
        "            float dv = s - u1r[r];\n"
        "            mr_l = !isfinite(dv) ? INFINITY : fmax(mr_l, dv);\n"
        "        }\n"
        "    }\n"
        "    for (uint idx = l; idx < nn; idx += 32u) {\n"
        "        uint c = idx / n, cp = idx - c * n;\n"
        "        if (c != cp) {\n"
        "            float s = 0.0f;\n"
        "            for (uint r = 0u; r < m; r++) s += mu[r * n + c] * bg[r * n + cp];\n"
        "            float dv = s - u2c[c];\n"
        "            mr_l = !isfinite(dv) ? INFINITY : fmax(mr_l, dv);\n"
        "        }\n"
        "    }\n"
        "    float mx_reg = simd_max(mr_l);\n"
        "    float welf = u1 + u2_tot;\n"
        "    if (!isfinite(mx_reg) || !isfinite(u1) || !isfinite(u2_tot) || !isfinite(welf)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    device float *mo_dst = mu_out + size_t(g) * size_t(mn);\n"
        "    for (uint idx = l; idx < mn; idx += 32u) mo_dst[idx] = mu[idx];\n"
        "    if (l == 0u) {\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            device float *dg = diag_out + size_t(g) * 4u;\n"
        "            dg[0] = mx_reg; dg[1] = u1; dg[2] = u2_tot; dg[3] = welf;\n"
        "        }\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            st_max_it(st, used_it);\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "            for (uint idx = 0u; idx < mn; idx++) {\n"
        "                float v = mu[idx]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            device float *mo = met + size_t(local_g) * 5u;\n"
        "            mo[0] = welf; mo[1] = mx_reg; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 100% TG-SRAM resident 64-thread CE PDHG for 16 < max(m,n) <= 24 (13.9 KiB SRAM).\n"
        "kernel void k_ce_pdhg_24(device const float *a_in [[buffer(0)]],\n"
        "                         device const float *b_in [[buffer(1)]],\n"
        "                         device float *mu_out [[buffer(2)]],\n"
        "                         device float *diag_out [[buffer(3)]],\n"
        "                         device float *met [[buffer(4)]],\n"
        "                         device GameStatDev *st [[buffer(5)]],\n"
        "                         constant CeP &p [[buffer(6)]],\n"
        "                         uint tid [[thread_position_in_threadgroup]],\n"
        "                         uint local_g [[threadgroup_position_in_grid]]) {\n"
        "    uint cnt = p.g1 - p.g0;\n"
        "    if (local_g >= cnt) return;\n"
        "    uint g = p.g0 + local_g;\n"
        "    uint m = p.m, n = p.n, mn = m * n, mm = m * m, nn = n * n;\n"
        "\n"
        "    threadgroup float an[576], bn[576], mu[576], mu_bar[576], al[576], be[576];\n"
        "    threadgroup float ras[24], rbs[24], u1r[24], u2c[24], s2[2];\n"
        "    threadgroup uint u2[2];\n"
        "    float ma[9], aa[9], ba[9];\n"
        "    for (uint k = 0u; k < 9u; k++) { ma[k] = 0.0f; aa[k] = 0.0f; ba[k] = 0.0f; }\n"
        "\n"
        "    device const float *ag = a_in + size_t(g) * size_t(mn);\n"
        "    device const float *bg = b_in + size_t(g) * size_t(mn);\n"
        "    float amin_l = INFINITY, amax_l = -INFINITY;\n"
        "    float bmin_l = INFINITY, bmax_l = -INFINITY;\n"
        "    bool nf = false;\n"
        "    for (uint idx = tid; idx < mn; idx += 64u) {\n"
        "        float va = ag[idx], vb = bg[idx];\n"
        "        if (!isfinite(va) || !isfinite(vb)) nf = true;\n"
        "        else {\n"
        "            amin_l = fmin(amin_l, va); amax_l = fmax(amax_l, va);\n"
        "            bmin_l = fmin(bmin_l, vb); bmax_l = fmax(bmax_l, vb);\n"
        "        }\n"
        "    }\n"
        "    if (tg64_any(nf, tid, u2)) { if (tid == 0u) st_set_flag(st, ST_NONFINITE); return; }\n"
        "    float amin = tg64_min(amin_l, tid, s2), amax = tg64_max(amax_l, tid, s2);\n"
        "    float bmin = tg64_min(bmin_l, tid, s2), bmax = tg64_max(bmax_l, tid, s2);\n"
        "    float sa = 0.5f * amax - 0.5f * amin, sb = 0.5f * bmax - 0.5f * bmin;\n"
        "    float span = fmax(sa, sb);\n"
        "    float amid = 0.5f * amax + 0.5f * amin, bmid = 0.5f * bmax + 0.5f * bmin;\n"
        "    float uni = 1.0f / float(mn);\n"
        "    uint used_it = 1u;\n"
        "\n"
        "    if (!(span >= F_FLT_MIN)) {\n"
        "        for (uint idx = tid; idx < mn; idx += 64u) mu[idx] = uni;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        float fa2_l = 0.0f, fb2_l = 0.0f;\n"
        "        for (uint idx = tid; idx < mn; idx += 64u) {\n"
        "            float na = (ag[idx] - amid) / span;\n"
        "            float nb = (bg[idx] - bmid) / span;\n"
        "            an[idx] = na; bn[idx] = nb;\n"
        "            fa2_l += na * na; fb2_l += nb * nb;\n"
        "            mu[idx] = uni;\n"
        "        }\n"
        "        for (uint i = tid; i < mm; i += 64u) al[i] = 0.0f;\n"
        "        for (uint c = tid; c < nn; c += 64u) be[c] = 0.0f;\n"
        "        float fa2 = tg64_sum(fa2_l, tid, s2);\n"
        "        float fb2 = tg64_sum(fb2_l, tid, s2);\n"
        "        float rmax_l = 0.0f, cmax_l = 0.0f;\n"
        "        if (tid < m) {\n"
        "            float rs = 0.0f;\n"
        "            for (uint c = 0u; c < n; c++) { float v = an[tid * n + c]; rs += v * v; }\n"
        "            rmax_l = rs;\n"
        "        }\n"
        "        if (tid < n) {\n"
        "            float cs = 0.0f;\n"
        "            for (uint r = 0u; r < m; r++) { float v = bn[r * n + tid]; cs += v * v; }\n"
        "            cmax_l = cs;\n"
        "        }\n"
        "        float rmax2 = tg64_max(rmax_l, tid, s2);\n"
        "        float cmax2 = tg64_max(cmax_l, tid, s2);\n"
        "\n"
        "        float l_bnd = sqrt(2.0f * (fa2 + float(m) * rmax2 + fb2 + float(n) * cmax2));\n"
        "        if (l_bnd < 1.0e-6f) l_bnd = 1.0f;\n"
        "        float step_sc = p.step_scale == 0.0f ? 1.0f : p.step_scale;\n"
        "        float ratio = step_sc / sqrt(float(mn));\n"
        "        float tau = (0.95f / l_bnd) * ratio;\n"
        "        float sig = (0.95f / l_bnd) / ratio;\n"
        "        float ww = p.welfare_weight;\n"
        "        float w_obj = ww > 0.0f ? (0.25f * ww / (1.0f + 0.25f * ww)) : 0.0f;\n"
        "        float tol = p.tol == 0.0f ? 1.0e-5f : p.tol;\n"
        "        bool fixed_it = ((p.flags & 1u) != 0u);\n"
        "        float w_acc = 0.0f;\n"
        "        ushort r_mn[9], c_mn[9], r_mm[9], c_mm[9], r_nn[9], c_nn[9];\n"
        "        for (uint k = 0u; k < 9u; k++) {\n"
        "            uint idx = tid + k * 64u;\n"
        "            r_mn[k] = idx < mn ? ushort(idx / n) : 0u;\n"
        "            c_mn[k] = idx < mn ? ushort(idx - uint(r_mn[k]) * n) : 0u;\n"
        "            r_mm[k] = idx < mm ? ushort(idx / m) : 0u;\n"
        "            c_mm[k] = idx < mm ? ushort(idx - uint(r_mm[k]) * m) : 0u;\n"
        "            r_nn[k] = idx < nn ? ushort(idx / n) : 0u;\n"
        "            c_nn[k] = idx < nn ? ushort(idx - uint(r_nn[k]) * n) : 0u;\n"
        "        }\n"
        "\n"
        "        for (uint it = 0u; it < p.n_iters; it++) {\n"
        "            used_it = it + 1u;\n"
        "            if (tid < m) {\n"
        "                float s = 0.0f;\n"
        "                for (uint ip = 0u; ip < m; ip++) s += al[tid * m + ip];\n"
        "                ras[tid] = s;\n"
        "            }\n"
        "            if (tid < n) {\n"
        "                float s = 0.0f;\n"
        "                for (uint cp = 0u; cp < n; cp++) s += be[tid * n + cp];\n"
        "                rbs[tid] = s;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            // Store trial vector into mu_bar, project into mu_bar, then extrapolate.\n"
        "            for (uint k = 0u; k < 9u; k++) {\n"
        "                uint idx = tid + k * 64u;\n"
        "                if (idx < mn) {\n"
        "                    uint r = uint(r_mn[k]), c = uint(c_mn[k]);\n"
        "                    float s_a = 0.0f;\n"
        "                    for (uint ip = 0u; ip < m; ip++) s_a += al[r * m + ip] * an[ip * n + c];\n"
        "                    float s_b = 0.0f;\n"
        "                    for (uint cp = 0u; cp < n; cp++) s_b += bn[r * n + cp] * be[c * n + cp];\n"
        "                    float na = an[idx], nb = bn[idx];\n"
        "                    float gv = -w_obj * (na + nb) + (s_a - ras[r] * na) + (s_b - rbs[c] * nb);\n"
        "                    mu_bar[idx] = mu[idx] - tau * gv;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (!tg64_simplex_proj_tg(mu_bar, mu_bar, mn, tid, s2, u2)) {\n"
        "                if (tid == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "            }\n"
        "            for (uint k = 0u; k < 9u; k++) {\n"
        "                uint idx = tid + k * 64u;\n"
        "                if (idx < mn) {\n"
        "                    float old_m = mu[idx];\n"
        "                    float new_m = mu_bar[idx];\n"
        "                    mu[idx] = new_m;\n"
        "                    mu_bar[idx] = 2.0f * new_m - old_m;\n"
        "                    ma[k] += new_m;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            if (tid < m) {\n"
        "                float s = 0.0f;\n"
        "                for (uint c = 0u; c < n; c++) s += mu_bar[tid * n + c] * an[tid * n + c];\n"
        "                u1r[tid] = s;\n"
        "            }\n"
        "            if (tid < n) {\n"
        "                float s = 0.0f;\n"
        "                for (uint r = 0u; r < m; r++) s += mu_bar[r * n + tid] * bn[r * n + tid];\n"
        "                u2c[tid] = s;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            for (uint k = 0u; k < 9u; k++) {\n"
        "                uint idx = tid + k * 64u;\n"
        "                if (idx < mm) {\n"
        "                    uint r = uint(r_mm[k]), ip = uint(c_mm[k]);\n"
        "                    float nv = 0.0f;\n"
        "                    if (r != ip) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint c = 0u; c < n; c++) s += mu_bar[r * n + c] * an[ip * n + c];\n"
        "                        nv = al[idx] + sig * (s - u1r[r]);\n"
        "                        if (nv < 0.0f) nv = 0.0f;\n"
        "                    }\n"
        "                    al[idx] = nv;\n"
        "                    aa[k] += nv;\n"
        "                }\n"
        "            }\n"
        "            for (uint k = 0u; k < 9u; k++) {\n"
        "                uint idx = tid + k * 64u;\n"
        "                if (idx < nn) {\n"
        "                    uint c = uint(r_nn[k]), cp = uint(c_nn[k]);\n"
        "                    float nv = 0.0f;\n"
        "                    if (c != cp) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint r = 0u; r < m; r++) s += mu_bar[r * n + c] * bn[r * n + cp];\n"
        "                        nv = be[idx] + sig * (s - u2c[c]);\n"
        "                        if (nv < 0.0f) nv = 0.0f;\n"
        "                    }\n"
        "                    be[idx] = nv;\n"
        "                    ba[k] += nv;\n"
        "                }\n"
        "            }\n"
        "            w_acc += 1.0f;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "            if (((it + 1u) & 31u) == 0u) {\n"
        "                for (uint k = 0u; k < 9u; k++) {\n"
        "                    uint idx = tid + k * 64u;\n"
        "                    if (idx < mn) { mu[idx] = ma[k] / w_acc; ma[k] = 0.0f; }\n"
        "                    if (idx < mm) { al[idx] = aa[k] / w_acc; aa[k] = 0.0f; }\n"
        "                    if (idx < nn) { be[idx] = ba[k] / w_acc; ba[k] = 0.0f; }\n"
        "                }\n"
        "                w_acc = 0.0f;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (!fixed_it && ww == 0.0f) {\n"
        "                    // Check unnormalized swap regret.\n"
        "                    if (tid < m) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint c = 0u; c < n; c++) s += mu[tid * n + c] * ag[tid * n + c];\n"
        "                        u1r[tid] = s;\n"
        "                    }\n"
        "                    if (tid < n) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint r = 0u; r < m; r++) s += mu[r * n + tid] * bg[r * n + tid];\n"
        "                        u2c[tid] = s;\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    float mr = 0.0f;\n"
        "                    for (uint idx = tid; idx < mm; idx += 64u) {\n"
        "                        uint r = idx / m, ip = idx - r * m;\n"
        "                        if (r != ip) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint c = 0u; c < n; c++) s += mu[r * n + c] * ag[ip * n + c];\n"
        "                            float dv = s - u1r[r];\n"
        "                            mr = !isfinite(dv) ? INFINITY : fmax(mr, dv);\n"
        "                        }\n"
        "                    }\n"
        "                    for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "                        uint c = idx / n, cp = idx - c * n;\n"
        "                        if (c != cp) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint r = 0u; r < m; r++) s += mu[r * n + c] * bg[r * n + cp];\n"
        "                            float dv = s - u2c[c];\n"
        "                            mr = !isfinite(dv) ? INFINITY : fmax(mr, dv);\n"
        "                        }\n"
        "                    }\n"
        "                    float gmr = tg64_max(mr, tid, s2);\n"
        "                    if (gmr <= tol) break;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (w_acc > 0.0f) {\n"
        "            for (uint k = 0u; k < 9u; k++) {\n"
        "                uint idx = tid + k * 64u;\n"
        "                if (idx < mn) mu[idx] = ma[k] / w_acc;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Final unnormalized swap-regret & welfare certificate.\n"
        "    float u1_l = 0.0f, u2_l = 0.0f;\n"
        "    for (uint idx = tid; idx < mn; idx += 64u) {\n"
        "        u1_l += mu[idx] * ag[idx];\n"
        "        u2_l += mu[idx] * bg[idx];\n"
        "    }\n"
        "    float u1 = tg64_sum(u1_l, tid, s2);\n"
        "    float u2_tot = tg64_sum(u2_l, tid, s2);\n"
        "    if (tid < m) {\n"
        "        float s = 0.0f;\n"
        "        for (uint c = 0u; c < n; c++) s += mu[tid * n + c] * ag[tid * n + c];\n"
        "        u1r[tid] = s;\n"
        "    }\n"
        "    if (tid < n) {\n"
        "        float s = 0.0f;\n"
        "        for (uint r = 0u; r < m; r++) s += mu[r * n + tid] * bg[r * n + tid];\n"
        "        u2c[tid] = s;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float mr_l = 0.0f;\n"
        "    for (uint idx = tid; idx < mm; idx += 64u) {\n"
        "        uint r = idx / m, ip = idx - r * m;\n"
        "        if (r != ip) {\n"
        "            float s = 0.0f;\n"
        "            for (uint c = 0u; c < n; c++) s += mu[r * n + c] * ag[ip * n + c];\n"
        "            float dv = s - u1r[r];\n"
        "            mr_l = !isfinite(dv) ? INFINITY : fmax(mr_l, dv);\n"
        "        }\n"
        "    }\n"
        "    for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "        uint c = idx / n, cp = idx - c * n;\n"
        "        if (c != cp) {\n"
        "            float s = 0.0f;\n"
        "            for (uint r = 0u; r < m; r++) s += mu[r * n + c] * bg[r * n + cp];\n"
        "            float dv = s - u2c[c];\n"
        "            mr_l = !isfinite(dv) ? INFINITY : fmax(mr_l, dv);\n"
        "        }\n"
        "    }\n"
        "    float mx_reg = tg64_max(mr_l, tid, s2);\n"
        "    float welf = u1 + u2_tot;\n"
        "    if (!isfinite(mx_reg) || !isfinite(u1) || !isfinite(u2_tot) || !isfinite(welf)) {\n"
        "        if (tid == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    device float *mo_dst = mu_out + size_t(g) * size_t(mn);\n"
        "    for (uint idx = tid; idx < mn; idx += 64u) mo_dst[idx] = mu[idx];\n"
        "    if (tid == 0u) {\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            device float *dg = diag_out + size_t(g) * 4u;\n"
        "            dg[0] = mx_reg; dg[1] = u1; dg[2] = u2_tot; dg[3] = welf;\n"
        "        }\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            st_max_it(st, used_it);\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "            for (uint idx = 0u; idx < mn; idx++) {\n"
        "                float v = mu[idx]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            device float *mo = met + size_t(local_g) * 5u;\n"
        "            mo[0] = welf; mo[1] = mx_reg; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "inline bool tg64_simplex_proj_dev(device float *v, device float *out,\n"
        "                                  uint n, uint tid, threadgroup float *s2,\n"
        "                                  threadgroup uint *u2) {\n"
        "    float lsum = 0.0f, lmx = -INFINITY;\n"
        "    bool nf = false;\n"
        "    for (uint i = tid; i < n; i += 64u) {\n"
        "        float val = v[i];\n"
        "        if (!isfinite(val)) nf = true;\n"
        "        else { lsum += val; lmx = fmax(lmx, val); }\n"
        "    }\n"
        "    if (tg64_any(nf, tid, u2)) return false;\n"
        "    float sum = tg64_sum(lsum, tid, s2);\n"
        "    float mx = tg64_max(lmx, tid, s2);\n"
        "    float theta = (sum - 1.0f) / float(n);\n"
        "    uint prev_cnt = n + 1u;\n"
        "    for (uint iter = 0u; iter < 24u; iter++) {\n"
        "        float asum = 0.0f;\n"
        "        uint acnt = 0u;\n"
        "        for (uint i = tid; i < n; i += 64u) {\n"
        "            if (v[i] > theta) { asum += v[i]; acnt++; }\n"
        "        }\n"
        "        float gasum = tg64_sum(asum, tid, s2);\n"
        "        uint s_c = simd_sum(acnt);\n"
        "        if ((tid & 31u) == 0u) u2[tid >> 5] = s_c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint gcnt = u2[0] + u2[1];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (gcnt == 0u) { theta = mx - 1.0f; break; }\n"
        "        float next_th = (gasum - 1.0f) / float(gcnt);\n"
        "        if (gcnt == prev_cnt || fabs(next_th - theta) <= 1.0e-7f) {\n"
        "            theta = next_th;\n"
        "            break;\n"
        "        }\n"
        "        prev_cnt = gcnt;\n"
        "        theta = next_th;\n"
        "    }\n"
        "    float psum_l = 0.0f;\n"
        "    for (uint i = tid; i < n; i += 64u) {\n"
        "        float val = v[i] - theta;\n"
        "        float cl = val > 0.0f ? val : 0.0f;\n"
        "        out[i] = cl;\n"
        "        psum_l += cl;\n"
        "    }\n"
        "    float psum = tg64_sum(psum_l, tid, s2);\n"
        "    if (!isfinite(psum) || psum <= 0.0f) {\n"
        "        float uni = 1.0f / float(n);\n"
        "        for (uint i = tid; i < n; i += 64u) out[i] = uni;\n"
        "    } else {\n"
        "        for (uint i = tid; i < n; i += 64u) out[i] = out[i] / psum;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "// General 64-thread CE/CCE/SWAP_RM kernel supporting up to 32x32 via device scratch.\n"
        "kernel void k_ce_gen(device const float *a_in [[buffer(0)]],\n"
        "                     device const float *b_in [[buffer(1)]],\n"
        "                     device float *mu_out [[buffer(2)]],\n"
        "                     device float *diag_out [[buffer(3)]],\n"
        "                     device float *scratch [[buffer(4)]],\n"
        "                     device float *met [[buffer(5)]],\n"
        "                     device GameStatDev *st [[buffer(6)]],\n"
        "                     constant CeP &p [[buffer(7)]],\n"
        "                     uint tid [[thread_position_in_threadgroup]],\n"
        "                     uint local_g [[threadgroup_position_in_grid]]) {\n"
        "    uint cnt = p.g1 - p.g0;\n"
        "    if (local_g >= cnt) return;\n"
        "    uint g = p.g0 + local_g;\n"
        "    uint m = p.m, n = p.n, mn = m * n, mm = m * m, nn = n * n;\n"
        "    size_t per_g = size_t(mn) * 5u + size_t(mm) * 2u + size_t(nn) * 2u;\n"
        "    device float *an = scratch + size_t(local_g) * per_g;\n"
        "    device float *bn = an + mn;\n"
        "    device float *mu = bn + mn;\n"
        "    device float *mu_bar = mu + mn;\n"
        "    device float *mu_avg = mu_bar + mn;\n"
        "    device float *al = mu_avg + mn;\n"
        "    device float *al_avg = al + mm;\n"
        "    device float *be = al_avg + mm;\n"
        "    device float *be_avg = be + nn;\n"
        "\n"
        "    threadgroup float ras[32], rbs[32], u1r[32], u2c[32], vx[32], vy[32], s2[2];\n"
        "    threadgroup uint u2[2];\n"
        "\n"
        "    device const float *ag = a_in + size_t(g) * size_t(mn);\n"
        "    device const float *bg = b_in + size_t(g) * size_t(mn);\n"
        "    float amin_l = INFINITY, amax_l = -INFINITY;\n"
        "    float bmin_l = INFINITY, bmax_l = -INFINITY;\n"
        "    bool nf = false;\n"
        "    for (uint idx = tid; idx < mn; idx += 64u) {\n"
        "        float va = ag[idx], vb = bg[idx];\n"
        "        if (!isfinite(va) || !isfinite(vb)) nf = true;\n"
        "        else {\n"
        "            amin_l = fmin(amin_l, va); amax_l = fmax(amax_l, va);\n"
        "            bmin_l = fmin(bmin_l, vb); bmax_l = fmax(bmax_l, vb);\n"
        "        }\n"
        "    }\n"
        "    if (tg64_any(nf, tid, u2)) { if (tid == 0u) st_set_flag(st, ST_NONFINITE); return; }\n"
        "    float amin = tg64_min(amin_l, tid, s2), amax = tg64_max(amax_l, tid, s2);\n"
        "    float bmin = tg64_min(bmin_l, tid, s2), bmax = tg64_max(bmax_l, tid, s2);\n"
        "    float sa = 0.5f * amax - 0.5f * amin, sb = 0.5f * bmax - 0.5f * bmin;\n"
        "    float span = fmax(sa, sb);\n"
        "    float amid = 0.5f * amax + 0.5f * amin, bmid = 0.5f * bmax + 0.5f * bmin;\n"
        "    float uni = 1.0f / float(mn);\n"
        "    uint used_it = 1u;\n"
        "    bool is_cce = (p.algo == 1u);\n"
        "\n"
        "    if (!(span >= F_FLT_MIN)) {\n"
        "        for (uint idx = tid; idx < mn; idx += 64u) mu[idx] = uni;\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    } else {\n"
        "        float fa2_l = 0.0f, fb2_l = 0.0f;\n"
        "        for (uint idx = tid; idx < mn; idx += 64u) {\n"
        "            float na = (ag[idx] - amid) / span;\n"
        "            float nb = (bg[idx] - bmid) / span;\n"
        "            an[idx] = na; bn[idx] = nb;\n"
        "            fa2_l += na * na; fb2_l += nb * nb;\n"
        "            mu[idx] = uni; mu_avg[idx] = 0.0f;\n"
        "        }\n"
        "        for (uint i = tid; i < mm; i += 64u) { al[i] = 0.0f; al_avg[i] = 0.0f; }\n"
        "        for (uint c = tid; c < nn; c += 64u) { be[c] = 0.0f; be_avg[c] = 0.0f; }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        float fa2 = tg64_sum(fa2_l, tid, s2);\n"
        "        float fb2 = tg64_sum(fb2_l, tid, s2);\n"
        "        float step_sc = p.step_scale == 0.0f ? 1.0f : p.step_scale;\n"
        "        float ww = p.welfare_weight;\n"
        "        float w_obj = ww > 0.0f ? (0.25f * ww / (1.0f + 0.25f * ww)) : 0.0f;\n"
        "        float tol = p.tol == 0.0f ? 1.0e-5f : p.tol;\n"
        "        bool fixed_it = ((p.flags & 1u) != 0u);\n"
        "\n"
        "        if (p.algo == 0u) {\n"
        "            float rmax_l = 0.0f, cmax_l = 0.0f;\n"
        "            if (tid < m) {\n"
        "                float rs = 0.0f;\n"
        "                for (uint c = 0u; c < n; c++) { float v = an[tid * n + c]; rs += v * v; }\n"
        "                rmax_l = rs;\n"
        "            }\n"
        "            if (tid < n) {\n"
        "                float cs = 0.0f;\n"
        "                for (uint r = 0u; r < m; r++) { float v = bn[r * n + tid]; cs += v * v; }\n"
        "                cmax_l = cs;\n"
        "            }\n"
        "            float rmax2 = tg64_max(rmax_l, tid, s2);\n"
        "            float cmax2 = tg64_max(cmax_l, tid, s2);\n"
        "            float l_bnd = sqrt(2.0f * (fa2 + float(m) * rmax2 + fb2 + float(n) * cmax2));\n"
        "            if (l_bnd < 1.0e-6f) l_bnd = 1.0f;\n"
        "            float ratio = step_sc / sqrt(float(mn));\n"
        "            float tau = (0.95f / l_bnd) * ratio;\n"
        "            float sig = (0.95f / l_bnd) / ratio;\n"
        "            float w_acc = 0.0f;\n"
        "\n"
        "            for (uint it = 0u; it < p.n_iters; it++) {\n"
        "                used_it = it + 1u;\n"
        "                if (tid < m) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint ip = 0u; ip < m; ip++) s += al[tid * m + ip];\n"
        "                    ras[tid] = s;\n"
        "                }\n"
        "                if (tid < n) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint cp = 0u; cp < n; cp++) s += be[tid * n + cp];\n"
        "                    rbs[tid] = s;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                for (uint idx = tid; idx < mn; idx += 64u) {\n"
        "                    uint r = idx / n, c = idx - r * n;\n"
        "                    float s_a = 0.0f;\n"
        "                    for (uint ip = 0u; ip < m; ip++) s_a += al[r * m + ip] * an[ip * n + c];\n"
        "                    float s_b = 0.0f;\n"
        "                    for (uint cp = 0u; cp < n; cp++) s_b += bn[r * n + cp] * be[c * n + cp];\n"
        "                    float na = an[idx], nb = bn[idx];\n"
        "                    float gv = -w_obj * (na + nb) + (s_a - ras[r] * na) + (s_b - rbs[c] * nb);\n"
        "                    mu_bar[idx] = mu[idx] - tau * gv;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                if (!tg64_simplex_proj_dev(mu_bar, mu_bar, mn, tid, s2, u2)) {\n"
        "                    if (tid == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "                }\n"
        "                for (uint idx = tid; idx < mn; idx += 64u) {\n"
        "                    float old_m = mu[idx], new_m = mu_bar[idx];\n"
        "                    mu[idx] = new_m; mu_bar[idx] = 2.0f * new_m - old_m;\n"
        "                    mu_avg[idx] += new_m;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                if (tid < m) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint c = 0u; c < n; c++) s += mu_bar[tid * n + c] * an[tid * n + c];\n"
        "                    u1r[tid] = s;\n"
        "                }\n"
        "                if (tid < n) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint r = 0u; r < m; r++) s += mu_bar[r * n + tid] * bn[r * n + tid];\n"
        "                    u2c[tid] = s;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint idx = tid; idx < mm; idx += 64u) {\n"
        "                    uint r = idx / m, ip = idx - r * m;\n"
        "                    float nv = 0.0f;\n"
        "                    if (r != ip) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint c = 0u; c < n; c++) s += mu_bar[r * n + c] * an[ip * n + c];\n"
        "                        nv = al[idx] + sig * (s - u1r[r]);\n"
        "                        if (nv < 0.0f) nv = 0.0f;\n"
        "                    }\n"
        "                    al[idx] = nv; al_avg[idx] += nv;\n"
        "                }\n"
        "                for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "                    uint c = idx / n, cp = idx - c * n;\n"
        "                    float nv = 0.0f;\n"
        "                    if (c != cp) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint r = 0u; r < m; r++) s += mu_bar[r * n + c] * bn[r * n + cp];\n"
        "                        nv = be[idx] + sig * (s - u2c[c]);\n"
        "                        if (nv < 0.0f) nv = 0.0f;\n"
        "                    }\n"
        "                    be[idx] = nv; be_avg[idx] += nv;\n"
        "                }\n"
        "                w_acc += 1.0f;\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                if (((it + 1u) & 31u) == 0u) {\n"
        "                    for (uint idx = tid; idx < mn; idx += 64u) { mu[idx] = mu_avg[idx] / w_acc; mu_avg[idx] = 0.0f; }\n"
        "                    for (uint idx = tid; idx < mm; idx += 64u) { al[idx] = al_avg[idx] / w_acc; al_avg[idx] = 0.0f; }\n"
        "                    for (uint idx = tid; idx < nn; idx += 64u) { be[idx] = be_avg[idx] / w_acc; be_avg[idx] = 0.0f; }\n"
        "                    w_acc = 0.0f;\n"
        "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                    if (!fixed_it && ww == 0.0f) {\n"
        "                        if (tid < m) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint c = 0u; c < n; c++) s += mu[tid * n + c] * ag[tid * n + c];\n"
        "                            u1r[tid] = s;\n"
        "                        }\n"
        "                        if (tid < n) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint r = 0u; r < m; r++) s += mu[r * n + tid] * bg[r * n + tid];\n"
        "                            u2c[tid] = s;\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        float mr = 0.0f;\n"
        "                        for (uint idx = tid; idx < mm; idx += 64u) {\n"
        "                            uint r = idx / m, ip = idx - r * m;\n"
        "                            if (r != ip) {\n"
        "                                float s = 0.0f;\n"
        "                                for (uint c = 0u; c < n; c++) s += mu[r * n + c] * ag[ip * n + c];\n"
        "                                float dv = s - u1r[r];\n"
        "                                mr = !isfinite(dv) ? INFINITY : fmax(mr, dv);\n"
        "                            }\n"
        "                        }\n"
        "                        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "                            uint c = idx / n, cp = idx - c * n;\n"
        "                            if (c != cp) {\n"
        "                                float s = 0.0f;\n"
        "                                for (uint r = 0u; r < m; r++) s += mu[r * n + c] * bg[r * n + cp];\n"
        "                                float dv = s - u2c[c];\n"
        "                                mr = !isfinite(dv) ? INFINITY : fmax(mr, dv);\n"
        "                            }\n"
        "                        }\n"
        "                        if (tg64_max(mr, tid, s2) <= tol) break;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (w_acc > 0.0f) {\n"
        "                for (uint idx = tid; idx < mn; idx += 64u) mu_avg[idx] = mu_avg[idx] / w_acc;\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                for (uint idx = tid; idx < mn; idx += 64u) mu[idx] = mu_avg[idx];\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        } else if (p.algo == 1u) {\n"
        "            // Coarse Correlated Equilibrium PDHG.\n"
        "            float l_bnd = sqrt(2.0f * (fa2 + float(m) * fa2 + fb2 + float(n) * fb2));\n"
        "            if (l_bnd < 1.0e-6f) l_bnd = 1.0f;\n"
        "            float ratio = step_sc / sqrt(float(mn));\n"
        "            float tau = (0.95f / l_bnd) * ratio;\n"
        "            float sig = (0.95f / l_bnd) / ratio;\n"
        "            if (tid < m) { ras[tid] = 0.0f; u1r[tid] = 0.0f; } // al1, al1_avg\n"
        "            if (tid < n) { rbs[tid] = 0.0f; u2c[tid] = 0.0f; } // be1, be1_avg\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float w_acc = 0.0f;\n"
        "\n"
        "            for (uint it = 0u; it < p.n_iters; it++) {\n"
        "                used_it = it + 1u;\n"
        "                float sum_a = tg64_sum(tid < m ? ras[tid] : 0.0f, tid, s2);\n"
        "                float sum_b = tg64_sum(tid < n ? rbs[tid] : 0.0f, tid, s2);\n"
        "                if (tid < n) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint ip = 0u; ip < m; ip++) s += ras[ip] * an[ip * n + tid];\n"
        "                    vy[tid] = s; // al_a\n"
        "                }\n"
        "                if (tid < m) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint cp = 0u; cp < n; cp++) s += bn[tid * n + cp] * rbs[cp];\n"
        "                    vx[tid] = s; // b_be\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint idx = tid; idx < mn; idx += 64u) {\n"
        "                    uint r = idx / n, c = idx - r * n;\n"
        "                    float na = an[idx], nb = bn[idx];\n"
        "                    float gv = -w_obj * (na + nb) + (vy[c] - sum_a * na) + (vx[r] - sum_b * nb);\n"
        "                    mu_bar[idx] = mu[idx] - tau * gv;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                if (!tg64_simplex_proj_dev(mu_bar, mu_bar, mn, tid, s2, u2)) {\n"
        "                    if (tid == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "                }\n"
        "                float u1b_l = 0.0f, u2b_l = 0.0f;\n"
        "                for (uint idx = tid; idx < mn; idx += 64u) {\n"
        "                    float old_m = mu[idx], new_m = mu_bar[idx];\n"
        "                    mu[idx] = new_m;\n"
        "                    float mb = 2.0f * new_m - old_m;\n"
        "                    mu_bar[idx] = mb;\n"
        "                    mu_avg[idx] += new_m;\n"
        "                    u1b_l += mb * an[idx];\n"
        "                    u2b_l += mb * bn[idx];\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                float u1_b = tg64_sum(u1b_l, tid, s2);\n"
        "                float u2_b = tg64_sum(u2b_l, tid, s2);\n"
        "                if (tid < m) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint c = 0u; c < n; c++) s += mu_bar[tid * n + c];\n"
        "                    vx[tid] = s; // row_m\n"
        "                }\n"
        "                if (tid < n) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint r = 0u; r < m; r++) s += mu_bar[r * n + tid];\n"
        "                    vy[tid] = s; // col_m\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tid < m) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint c = 0u; c < n; c++) s += an[tid * n + c] * vy[c];\n"
        "                    float nv = ras[tid] + sig * (s - u1_b);\n"
        "                    if (nv < 0.0f) nv = 0.0f;\n"
        "                    ras[tid] = nv; u1r[tid] += nv;\n"
        "                }\n"
        "                if (tid < n) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint r = 0u; r < m; r++) s += bn[r * n + tid] * vx[r];\n"
        "                    float nv = rbs[tid] + sig * (s - u2_b);\n"
        "                    if (nv < 0.0f) nv = 0.0f;\n"
        "                    rbs[tid] = nv; u2c[tid] += nv;\n"
        "                }\n"
        "                w_acc += 1.0f;\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                if (((it + 1u) & 31u) == 0u) {\n"
        "                    for (uint idx = tid; idx < mn; idx += 64u) { mu[idx] = mu_avg[idx] / w_acc; mu_avg[idx] = 0.0f; }\n"
        "                    if (tid < m) { ras[tid] = u1r[tid] / w_acc; u1r[tid] = 0.0f; }\n"
        "                    if (tid < n) { rbs[tid] = u2c[tid] / w_acc; u2c[tid] = 0.0f; }\n"
        "                    w_acc = 0.0f;\n"
        "                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                    if (!fixed_it && ww == 0.0f) {\n"
        "                        float t1l = 0.0f, t2l = 0.0f;\n"
        "                        for (uint idx = tid; idx < mn; idx += 64u) {\n"
        "                            t1l += mu[idx] * ag[idx]; t2l += mu[idx] * bg[idx];\n"
        "                        }\n"
        "                        float tu1 = tg64_sum(t1l, tid, s2), tu2 = tg64_sum(t2l, tid, s2);\n"
        "                        if (tid < m) {\n"
        "                            float s = 0.0f; for (uint c = 0u; c < n; c++) s += mu[tid * n + c]; vx[tid] = s;\n"
        "                        }\n"
        "                        if (tid < n) {\n"
        "                            float s = 0.0f; for (uint r = 0u; r < m; r++) s += mu[r * n + tid]; vy[tid] = s;\n"
        "                        }\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                        float mr = 0.0f;\n"
        "                        if (tid < m) {\n"
        "                            float s = 0.0f; for (uint c = 0u; c < n; c++) s += ag[tid * n + c] * vy[c];\n"
        "                            float dv = s - tu1;\n"
        "                            mr = !isfinite(dv) ? INFINITY : fmax(mr, dv);\n"
        "                        }\n"
        "                        if (tid < n) {\n"
        "                            float s = 0.0f; for (uint r = 0u; r < m; r++) s += bg[r * n + tid] * vx[r];\n"
        "                            float dv = s - tu2;\n"
        "                            mr = !isfinite(dv) ? INFINITY : fmax(mr, dv);\n"
        "                        }\n"
        "                        if (tg64_max(mr, tid, s2) <= tol) break;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (w_acc > 0.0f) {\n"
        "                for (uint idx = tid; idx < mn; idx += 64u) mu[idx] = mu_avg[idx] / w_acc;\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        } else {\n"
        "            // Blum-Mansour Swap-Regret Matching+.\n"
        "            float inv_m = 1.0f / float(m), inv_n = 1.0f / float(n);\n"
        "            if (tid < m) vx[tid] = inv_m;\n"
        "            if (tid < n) vy[tid] = inv_n;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            float w_acc = 0.0f;\n"
        "            for (uint it = 0u; it < p.n_iters; it++) {\n"
        "                used_it = it + 1u;\n"
        "                float wt = float(it + 1u);\n"
        "                w_acc += wt;\n"
        "                for (uint idx = tid; idx < mn; idx += 64u) {\n"
        "                    uint r = idx / n, c = idx - r * n;\n"
        "                    mu_avg[idx] += wt * vx[r] * vy[c];\n"
        "                }\n"
        "                if (tid < m) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint c = 0u; c < n; c++) s += an[tid * n + c] * vy[c];\n"
        "                    u1r[tid] = s;\n"
        "                }\n"
        "                if (tid < n) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint r = 0u; r < m; r++) s += bn[r * n + tid] * vx[r];\n"
        "                    u2c[tid] = s;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tid < m) {\n"
        "                    float rs = 0.0f;\n"
        "                    for (uint ip = 0u; ip < m; ip++) {\n"
        "                        float rp = 0.0f;\n"
        "                        if (ip != tid) {\n"
        "                            float r = al[tid * m + ip] + vx[tid] * (u1r[ip] - u1r[tid]);\n"
        "                            rp = r > 0.0f ? r : 0.0f;\n"
        "                        }\n"
        "                        al[tid * m + ip] = rp; rs += rp;\n"
        "                    }\n"
        "                    float den = rs + 2.0f;\n"
        "                    for (uint ip = 0u; ip < m; ip++) {\n"
        "                        al_avg[tid * m + ip] = (ip == tid) ? (2.0f / den) : (al[tid * m + ip] / den);\n"
        "                    }\n"
        "                }\n"
        "                if (tid < n) {\n"
        "                    float rs = 0.0f;\n"
        "                    for (uint cp = 0u; cp < n; cp++) {\n"
        "                        float rp = 0.0f;\n"
        "                        if (cp != tid) {\n"
        "                            float r = be[tid * n + cp] + vy[tid] * (u2c[cp] - u2c[tid]);\n"
        "                            rp = r > 0.0f ? r : 0.0f;\n"
        "                        }\n"
        "                        be[tid * n + cp] = rp; rs += rp;\n"
        "                    }\n"
        "                    float den = rs + 2.0f;\n"
        "                    for (uint cp = 0u; cp < n; cp++) {\n"
        "                        be_avg[tid * n + cp] = (cp == tid) ? (2.0f / den) : (be[tid * n + cp] / den);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "                for (int pw = 0; pw < 16; pw++) {\n"
        "                    float nx = 0.0f, ny = 0.0f;\n"
        "                    if (tid < m) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint r = 0u; r < m; r++) s += vx[r] * al_avg[r * m + tid];\n"
        "                        nx = 0.5f * (vx[tid] + s);\n"
        "                    }\n"
        "                    if (tid < n) {\n"
        "                        float s = 0.0f;\n"
        "                        for (uint c = 0u; c < n; c++) s += vy[c] * be_avg[c * n + tid];\n"
        "                        ny = 0.5f * (vy[tid] + s);\n"
        "                    }\n"
        "                    float sx = tg64_sum(nx, tid, s2);\n"
        "                    float sy = tg64_sum(ny, tid, s2);\n"
        "                    if (tid < m) vx[tid] = nx / sx;\n"
        "                    if (tid < n) vy[tid] = ny / sy;\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "            }\n"
        "            for (uint idx = tid; idx < mn; idx += 64u) mu[idx] = mu_avg[idx] / w_acc;\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    float u1_l = 0.0f, u2_l = 0.0f;\n"
        "    for (uint idx = tid; idx < mn; idx += 64u) {\n"
        "        u1_l += mu[idx] * ag[idx];\n"
        "        u2_l += mu[idx] * bg[idx];\n"
        "    }\n"
        "    float u1 = tg64_sum(u1_l, tid, s2);\n"
        "    float u2_tot = tg64_sum(u2_l, tid, s2);\n"
        "    float mr_l = 0.0f;\n"
        "    if (!is_cce) {\n"
        "        if (tid < m) {\n"
        "            float s = 0.0f; for (uint c = 0u; c < n; c++) s += mu[tid * n + c] * ag[tid * n + c];\n"
        "            u1r[tid] = s;\n"
        "        }\n"
        "        if (tid < n) {\n"
        "            float s = 0.0f; for (uint r = 0u; r < m; r++) s += mu[r * n + tid] * bg[r * n + tid];\n"
        "            u2c[tid] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < mm; idx += 64u) {\n"
        "            uint r = idx / m, ip = idx - r * m;\n"
        "            if (r != ip) {\n"
        "                float s = 0.0f; for (uint c = 0u; c < n; c++) s += mu[r * n + c] * ag[ip * n + c];\n"
        "                float dv = s - u1r[r];\n"
        "                mr_l = !isfinite(dv) ? INFINITY : fmax(mr_l, dv);\n"
        "            }\n"
        "        }\n"
        "        for (uint idx = tid; idx < nn; idx += 64u) {\n"
        "            uint c = idx / n, cp = idx - c * n;\n"
        "            if (c != cp) {\n"
        "                float s = 0.0f; for (uint r = 0u; r < m; r++) s += mu[r * n + c] * bg[r * n + cp];\n"
        "                float dv = s - u2c[c];\n"
        "                mr_l = !isfinite(dv) ? INFINITY : fmax(mr_l, dv);\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        if (tid < m) {\n"
        "            float s = 0.0f; for (uint c = 0u; c < n; c++) s += mu[tid * n + c]; vx[tid] = s;\n"
        "        }\n"
        "        if (tid < n) {\n"
        "            float s = 0.0f; for (uint r = 0u; r < m; r++) s += mu[r * n + tid]; vy[tid] = s;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < m) {\n"
        "            float s = 0.0f; for (uint c = 0u; c < n; c++) s += ag[tid * n + c] * vy[c];\n"
        "            float dv = s - u1;\n"
        "            mr_l = !isfinite(dv) ? INFINITY : fmax(mr_l, dv);\n"
        "        }\n"
        "        if (tid < n) {\n"
        "            float s = 0.0f; for (uint r = 0u; r < m; r++) s += bg[r * n + tid] * vx[r];\n"
        "            float dv = s - u2_tot;\n"
        "            mr_l = !isfinite(dv) ? INFINITY : fmax(mr_l, dv);\n"
        "        }\n"
        "    }\n"
        "    float mx_reg = tg64_max(mr_l, tid, s2);\n"
        "    float welf = u1 + u2_tot;\n"
        "    if (!isfinite(mx_reg) || !isfinite(u1) || !isfinite(u2_tot) || !isfinite(welf)) {\n"
        "        if (tid == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    device float *mo_dst = mu_out + size_t(g) * size_t(mn);\n"
        "    for (uint idx = tid; idx < mn; idx += 64u) mo_dst[idx] = mu[idx];\n"
        "    if (tid == 0u) {\n"
        "        if ((p.mask & 1u) != 0u) {\n"
        "            device float *dg = diag_out + size_t(g) * 4u;\n"
        "            dg[0] = mx_reg; dg[1] = u1; dg[2] = u2_tot; dg[3] = welf;\n"
        "        }\n"
        "        if ((p.mask & 2u) != 0u) {\n"
        "            st_max_it(st, used_it);\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "            for (uint idx = 0u; idx < mn; idx++) {\n"
        "                float v = mu[idx]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            device float *mo = met + size_t(local_g) * 5u;\n"
        "            mo[0] = welf; mo[1] = mx_reg; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n";
}

static NSString *game_metal_source_part3(void)
{
    return @""
        "// ===========================================================================\n"
        "// PILLAR 5: Batched Evolutionary Replicator-Mutator Dynamics & ESS Engine\n"
        "// ===========================================================================\n"
        "\n"
        "inline bool sg32_softmax_masked(float z, bool alive, uint l, uint n,\n"
        "                                thread float &out_x) {\n"
        "    bool nf = (l < n && alive) ? !isfinite(z) : false;\n"
        "    if (simd_any(nf)) return false;\n"
        "    float mx = simd_max((l < n && alive) ? z : -INFINITY);\n"
        "    if (!isfinite(mx)) return false;\n"
        "    float e = 0.0f;\n"
        "    if (l < n && alive) {\n"
        "        float d = z - mx;\n"
        "        if (d < -80.0f) d = -80.0f;\n"
        "        e = exp(d);\n"
        "    }\n"
        "    float s = simd_sum(e);\n"
        "    if (!isfinite(s) || s <= 0.0f) return false;\n"
        "    out_x = (l < n && alive) ? (e / s) : 0.0f;\n"
        "    return true;\n"
        "}\n"
        "\n"
        "inline bool sub16_softmax_masked(float z, bool alive, uint l, uint n,\n"
        "                                 thread float &out_x) {\n"
        "    bool nf = (l < n && alive) ? !isfinite(z) : false;\n"
        "    if (sub16_any(nf)) return false;\n"
        "    float mx = sub16_max((l < n && alive) ? z : -INFINITY);\n"
        "    if (!isfinite(mx)) return false;\n"
        "    float e = 0.0f;\n"
        "    if (l < n && alive) {\n"
        "        float d = z - mx;\n"
        "        if (d < -80.0f) d = -80.0f;\n"
        "        e = exp(d);\n"
        "    }\n"
        "    float s = sub16_sum(e);\n"
        "    if (!isfinite(s) || s <= 0.0f) return false;\n"
        "    out_x = (l < n && alive) ? (e / s) : 0.0f;\n"
        "    return true;\n"
        "}\n"
        "\n"
        "// 2 symmetric games per 32-thread simdgroup for m <= 16 (q1 == NULL).\n"
        "// All 32 threads execute every barrier uniformly (odd batch tail clamped).\n"
        "kernel void k_rep_sym_sg16(device const float *a_in [[buffer(0)]],\n"
        "                           device const float *x0_in [[buffer(1)]],\n"
        "                           device float *x_out [[buffer(2)]],\n"
        "                           device float *diag_out [[buffer(3)]],\n"
        "                           device float *met [[buffer(4)]],\n"
        "                           device GameStatDev *st [[buffer(5)]],\n"
        "                           constant RepP &p [[buffer(6)]],\n"
        "                           uint tid [[thread_position_in_threadgroup]],\n"
        "                           uint tgid [[threadgroup_position_in_grid]]) {\n"
        "    uint sub = tid >> 4;\n"
        "    uint l = tid & 15u;\n"
        "    uint local_g = tgid * 2u + sub;\n"
        "    uint cnt = p.g1 - p.g0;\n"
        "    if (tgid * 2u >= cnt) return;\n"
        "    bool active = (local_g < cnt);\n"
        "    uint safe_lg = active ? local_g : (cnt - 1u);\n"
        "    uint g = p.g0 + safe_lg;\n"
        "    uint m = p.m, mm = m * m;\n"
        "\n"
        "    threadgroup float am[2][16 * 17];\n"
        "    threadgroup float tx[2][16];\n"
        "\n"
        "    device const float *ag = a_in + size_t(g) * size_t(mm);\n"
        "    device const float *x0g = x0_in + size_t(g) * size_t(m);\n"
        "\n"
        "    bool nf = false, rng = false;\n"
        "    for (uint idx = l; idx < mm; idx += 16u) {\n"
        "        float v = ag[idx];\n"
        "        if (!isfinite(v)) nf = true;\n"
        "        uint r = idx / m, c = idx - r * m;\n"
        "        am[sub][r * 17u + c] = isfinite(v) ? v : 0.0f;\n"
        "    }\n"
        "    float x0v = (l < m) ? x0g[l] : 0.0f;\n"
        "    if (l < m) {\n"
        "        if (!isfinite(x0v)) nf = true;\n"
        "        else if (x0v < 0.0f) rng = true;\n"
        "    }\n"
        "    bool sub_nf = sub16_any(nf);\n"
        "    bool sub_rng = sub16_any(rng);\n"
        "    float sx0 = sub16_sum((l < m && isfinite(x0v) && x0v >= 0.0f) ? x0v : 0.0f);\n"
        "    if (!sub_nf && (!isfinite(sx0) || sx0 < F_FLT_MIN)) sub_rng = true;\n"
        "    if (active && l == 0u) {\n"
        "        if (sub_nf) st_set_flag(st, ST_NONFINITE);\n"
        "        else if (sub_rng) st_set_flag(st, ST_RANGE);\n"
        "    }\n"
        "    bool sub_bad = sub_nf || sub_rng;\n"
        "    if (simd_all(sub_bad)) return;\n"
        "\n"
        "    float x = (!sub_bad && l < m) ? (x0v / sx0) : ((l < m) ? (1.0f / float(m)) : 0.0f);\n"
        "    bool alive = (l < m && x > 0.0f);\n"
        "    float dt = p.dt, mut = p.mut_rate, h_mut = 0.5f * dt;\n"
        "    bool has_mut = (mut > 0.0f);\n"
        "    float em_a = has_mut ? exp(-mut * h_mut) : 1.0f;\n"
        "    float em_b = has_mut ? ((1.0f - em_a) / float(m)) : 0.0f;\n"
        "\n"
        "    float z = 0.0f;\n"
        "    if (!has_mut) {\n"
        "        float raw_z = alive ? log(x) : -INFINITY;\n"
        "        float zmx = sub16_max(raw_z);\n"
        "        z = alive ? (raw_z - zmx) : -INFINITY;\n"
        "    }\n"
        "    tx[sub][l] = x;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint st_i = 0u; st_i < p.n_steps; st_i++) {\n"
        "        if (!sub_bad && has_mut) {\n"
        "            float nx = (l < m) ? (em_a * x + em_b) : 0.0f;\n"
        "            float s = sub16_sum(nx);\n"
        "            x = (l < m) ? (nx / s) : 0.0f;\n"
        "            alive = (l < m && x > 0.0f);\n"
        "            float raw_z = alive ? log(x) : -INFINITY;\n"
        "            float zmx = sub16_max(raw_z);\n"
        "            z = alive ? (raw_z - zmx) : -INFINITY;\n"
        "            tx[sub][l] = x;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        float k1 = 0.0f, k2 = 0.0f, k3 = 0.0f, k4 = 0.0f, xt = 0.0f;\n"
        "        if (!sub_bad) {\n"
        "            if (l < m) {\n"
        "                uint ro = l * 17u;\n"
        "                for (uint c = 0u; c < m; c++) k1 += am[sub][ro + c] * tx[sub][c];\n"
        "            }\n"
        "            if (!sub16_softmax_masked(z + 0.5f * dt * k1, alive, l, m, xt)) sub_bad = true;\n"
        "            else tx[sub][l] = xt;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (!sub_bad) {\n"
        "            if (l < m) {\n"
        "                uint ro = l * 17u;\n"
        "                for (uint c = 0u; c < m; c++) k2 += am[sub][ro + c] * tx[sub][c];\n"
        "            }\n"
        "            if (!sub16_softmax_masked(z + 0.5f * dt * k2, alive, l, m, xt)) sub_bad = true;\n"
        "            else tx[sub][l] = xt;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (!sub_bad) {\n"
        "            if (l < m) {\n"
        "                uint ro = l * 17u;\n"
        "                for (uint c = 0u; c < m; c++) k3 += am[sub][ro + c] * tx[sub][c];\n"
        "            }\n"
        "            if (!sub16_softmax_masked(z + dt * k3, alive, l, m, xt)) sub_bad = true;\n"
        "            else tx[sub][l] = xt;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (!sub_bad) {\n"
        "            if (l < m) {\n"
        "                uint ro = l * 17u;\n"
        "                for (uint c = 0u; c < m; c++) k4 += am[sub][ro + c] * tx[sub][c];\n"
        "                if (alive) z += (dt / 6.0f) * (k1 + 2.0f * k2 + 2.0f * k3 + k4);\n"
        "            }\n"
        "            if (sub16_any(alive && !isfinite(z))) {\n"
        "                sub_bad = true;\n"
        "            } else {\n"
        "                float zmx = sub16_max(alive ? z : -INFINITY);\n"
        "                if (alive) {\n"
        "                    float d = z - zmx;\n"
        "                    z = d < -80.0f ? -80.0f : d;\n"
        "                }\n"
        "                if (!sub16_softmax_masked(z, alive, l, m, x)) sub_bad = true;\n"
        "            }\n"
        "            if (!sub_bad && has_mut) {\n"
        "                float nx = (l < m) ? (em_a * x + em_b) : 0.0f;\n"
        "                float s = sub16_sum(nx);\n"
        "                x = (l < m) ? (nx / s) : 0.0f;\n"
        "            }\n"
        "            if (sub_bad && active && l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "            tx[sub][l] = x;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (simd_all(sub_bad)) return;\n"
        "    }\n"
        "\n"
        "    if (!active || sub_bad) return;\n"
        "    float fit = 0.0f;\n"
        "    if (l < m) {\n"
        "        uint ro = l * 17u;\n"
        "        for (uint c = 0u; c < m; c++) fit += am[sub][ro + c] * tx[sub][c];\n"
        "    }\n"
        "    bool fit_nf = sub16_any(l < m && !isfinite(fit));\n"
        "    float mean_fit = sub16_sum(l < m ? x * fit : 0.0f);\n"
        "    float max_fit = sub16_max(l < m ? fit : -INFINITY);\n"
        "    float ent = sub16_sum((l < m && x > 0.0f) ? (-x * log(x)) : 0.0f);\n"
        "    float dx = (l < m) ? (x * (fit - mean_fit) + (has_mut ? mut * (1.0f / float(m) - x) : 0.0f)) : 0.0f;\n"
        "    float spd = sub16_sum(fabs(dx));\n"
        "    float inv_adv = max_fit - mean_fit;\n"
        "    if (fit_nf || !isfinite(max_fit) || !isfinite(mean_fit) || !isfinite(inv_adv) || !isfinite(ent) || !isfinite(spd)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    if (l < m) x_out[size_t(g) * size_t(m) + l] = x;\n"
        "    if (l == 0u) {\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            device float *dg = diag_out + size_t(g) * 4u;\n"
        "            dg[0] = mean_fit; dg[1] = inv_adv; dg[2] = ent; dg[3] = spd;\n"
        "        }\n"
        "        if ((p.mask & 8u) != 0u) {\n"
        "            st_max_it(st, p.n_steps);\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float v = tx[sub][i]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            device float *mo = met + size_t(local_g) * 5u;\n"
        "            mo[0] = mean_fit; mo[1] = spd; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1 symmetric game per 32-thread simdgroup for m <= 32 (q1 == NULL).\n"
        "kernel void k_rep_sym_sg32(device const float *a_in [[buffer(0)]],\n"
        "                           device const float *x0_in [[buffer(1)]],\n"
        "                           device float *x_out [[buffer(2)]],\n"
        "                           device float *diag_out [[buffer(3)]],\n"
        "                           device float *met [[buffer(4)]],\n"
        "                           device GameStatDev *st [[buffer(5)]],\n"
        "                           constant RepP &p [[buffer(6)]],\n"
        "                           uint l [[thread_position_in_threadgroup]],\n"
        "                           uint local_g [[threadgroup_position_in_grid]]) {\n"
        "    uint cnt = p.g1 - p.g0;\n"
        "    if (local_g >= cnt) return;\n"
        "    uint g = p.g0 + local_g;\n"
        "    uint m = p.m, mm = m * m;\n"
        "\n"
        "    threadgroup float am[32 * 33];\n"
        "    threadgroup float tx[32];\n"
        "\n"
        "    device const float *ag = a_in + size_t(g) * size_t(mm);\n"
        "    device const float *x0g = x0_in + size_t(g) * size_t(m);\n"
        "\n"
        "    bool nf = false, rng = false;\n"
        "    for (uint idx = l; idx < mm; idx += 32u) {\n"
        "        float v = ag[idx];\n"
        "        if (!isfinite(v)) nf = true;\n"
        "        uint r = idx / m, c = idx - r * m;\n"
        "        am[r * 33u + c] = isfinite(v) ? v : 0.0f;\n"
        "    }\n"
        "    float x0v = (l < m) ? x0g[l] : 0.0f;\n"
        "    if (l < m) {\n"
        "        if (!isfinite(x0v)) nf = true;\n"
        "        else if (x0v < 0.0f) rng = true;\n"
        "    }\n"
        "    bool any_nf = simd_any(nf);\n"
        "    bool any_rng = simd_any(rng);\n"
        "    float sx0 = simd_sum((l < m && isfinite(x0v) && x0v >= 0.0f) ? x0v : 0.0f);\n"
        "    if (!any_nf && (!isfinite(sx0) || sx0 < F_FLT_MIN)) any_rng = true;\n"
        "    if (any_nf || any_rng) {\n"
        "        if (l == 0u) st_set_flag(st, any_nf ? ST_NONFINITE : ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float x = (l < m) ? (x0v / sx0) : 0.0f;\n"
        "    bool alive = (l < m && x > 0.0f);\n"
        "    float dt = p.dt, mut = p.mut_rate, h_mut = 0.5f * dt;\n"
        "    bool has_mut = (mut > 0.0f);\n"
        "    float em_a = has_mut ? exp(-mut * h_mut) : 1.0f;\n"
        "    float em_b = has_mut ? ((1.0f - em_a) / float(m)) : 0.0f;\n"
        "\n"
        "    float z = 0.0f;\n"
        "    if (!has_mut) {\n"
        "        float raw_z = alive ? log(x) : -INFINITY;\n"
        "        float zmx = simd_max(raw_z);\n"
        "        z = alive ? (raw_z - zmx) : -INFINITY;\n"
        "    }\n"
        "    tx[l] = x;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint st_i = 0u; st_i < p.n_steps; st_i++) {\n"
        "        if (has_mut) {\n"
        "            float nx = (l < m) ? (em_a * x + em_b) : 0.0f;\n"
        "            float s = simd_sum(nx);\n"
        "            x = (l < m) ? (nx / s) : 0.0f;\n"
        "            alive = (l < m && x > 0.0f);\n"
        "            float raw_z = alive ? log(x) : -INFINITY;\n"
        "            float zmx = simd_max(raw_z);\n"
        "            z = alive ? (raw_z - zmx) : -INFINITY;\n"
        "            tx[l] = x;\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float k1 = 0.0f, k2 = 0.0f, k3 = 0.0f, k4 = 0.0f, xt = 0.0f;\n"
        "        if (l < m) {\n"
        "            uint ro = l * 33u;\n"
        "            for (uint c = 0u; c < m; c++) k1 += am[ro + c] * tx[c];\n"
        "        }\n"
        "        if (!sg32_softmax_masked(z + 0.5f * dt * k1, alive, l, m, xt)) {\n"
        "            if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "        }\n"
        "        tx[l] = xt;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (l < m) {\n"
        "            uint ro = l * 33u;\n"
        "            for (uint c = 0u; c < m; c++) k2 += am[ro + c] * tx[c];\n"
        "        }\n"
        "        if (!sg32_softmax_masked(z + 0.5f * dt * k2, alive, l, m, xt)) {\n"
        "            if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "        }\n"
        "        tx[l] = xt;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (l < m) {\n"
        "            uint ro = l * 33u;\n"
        "            for (uint c = 0u; c < m; c++) k3 += am[ro + c] * tx[c];\n"
        "        }\n"
        "        if (!sg32_softmax_masked(z + dt * k3, alive, l, m, xt)) {\n"
        "            if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "        }\n"
        "        tx[l] = xt;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (l < m) {\n"
        "            uint ro = l * 33u;\n"
        "            for (uint c = 0u; c < m; c++) k4 += am[ro + c] * tx[c];\n"
        "            if (alive) z += (dt / 6.0f) * (k1 + 2.0f * k2 + 2.0f * k3 + k4);\n"
        "        }\n"
        "        if (simd_any(alive && !isfinite(z))) {\n"
        "            if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "        }\n"
        "        float zmx = simd_max(alive ? z : -INFINITY);\n"
        "        if (alive) {\n"
        "            float d = z - zmx;\n"
        "            z = d < -80.0f ? -80.0f : d;\n"
        "        }\n"
        "        if (!sg32_softmax_masked(z, alive, l, m, x)) {\n"
        "            if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "        }\n"
        "        if (has_mut) {\n"
        "            float nx = (l < m) ? (em_a * x + em_b) : 0.0f;\n"
        "            float s = simd_sum(nx);\n"
        "            x = (l < m) ? (nx / s) : 0.0f;\n"
        "        }\n"
        "        tx[l] = x;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    float fit = 0.0f;\n"
        "    if (l < m) {\n"
        "        uint ro = l * 33u;\n"
        "        for (uint c = 0u; c < m; c++) fit += am[ro + c] * tx[c];\n"
        "    }\n"
        "    bool fit_nf = simd_any(l < m && !isfinite(fit));\n"
        "    float mean_fit = simd_sum(l < m ? x * fit : 0.0f);\n"
        "    float max_fit = simd_max(l < m ? fit : -INFINITY);\n"
        "    float ent = simd_sum((l < m && x > 0.0f) ? (-x * log(x)) : 0.0f);\n"
        "    float dx = (l < m) ? (x * (fit - mean_fit) + (has_mut ? mut * (1.0f / float(m) - x) : 0.0f)) : 0.0f;\n"
        "    float spd = simd_sum(fabs(dx));\n"
        "    float inv_adv = max_fit - mean_fit;\n"
        "    if (fit_nf || !isfinite(max_fit) || !isfinite(mean_fit) || !isfinite(inv_adv) || !isfinite(ent) || !isfinite(spd)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    if (l < m) x_out[size_t(g) * size_t(m) + l] = x;\n"
        "    if (l == 0u) {\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            device float *dg = diag_out + size_t(g) * 4u;\n"
        "            dg[0] = mean_fit; dg[1] = inv_adv; dg[2] = ent; dg[3] = spd;\n"
        "        }\n"
        "        if ((p.mask & 8u) != 0u) {\n"
        "            st_max_it(st, p.n_steps);\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float v = tx[i]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            device float *mo = met + size_t(local_g) * 5u;\n"
        "            mo[0] = mean_fit; mo[1] = spd; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "inline bool tg64_softmax_masked(float z, bool alive, uint l, uint n,\n"
        "                                threadgroup float *out, threadgroup float *s2,\n"
        "                                threadgroup uint *u2) {\n"
        "    if (tg64_any((l < n && alive) && !isfinite(z), l, u2)) return false;\n"
        "    float mx = tg64_max((l < n && alive) ? z : -INFINITY, l, s2);\n"
        "    if (!isfinite(mx)) return false;\n"
        "    float e = 0.0f;\n"
        "    if (l < n && alive) {\n"
        "        float d = z - mx;\n"
        "        if (d < -80.0f) d = -80.0f;\n"
        "        e = exp(d);\n"
        "    }\n"
        "    float s = tg64_sum(e, l, s2);\n"
        "    if (!isfinite(s) || s <= 0.0f) return false;\n"
        "    if (l < n) out[l] = alive ? (e / s) : 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "inline bool tg64_apply_mat_mut(threadgroup float *x, device const float *qg,\n"
        "                               uint n, float h, uint l,\n"
        "                               threadgroup float *term, threadgroup float *nxt,\n"
        "                               threadgroup float *s2, threadgroup uint *u2) {\n"
        "    if (h <= 0.0f) return true;\n"
        "    uint n_sub = uint(ceil(h / 0.5f));\n"
        "    if (n_sub < 1u) n_sub = 1u;\n"
        "    float hs = h / float(n_sub);\n"
        "    float emh = exp(-hs);\n"
        "    for (uint sub = 0u; sub < n_sub; sub++) {\n"
        "        float acc = (l < n) ? x[l] : 0.0f;\n"
        "        if (l < n) term[l] = acc;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = 1u; k <= 6u; k++) {\n"
        "            float sc = hs / float(k);\n"
        "            float v = 0.0f;\n"
        "            if (l < n) {\n"
        "                // Q^T * term: row r of Q, col l -> qg[r * n + l] * term[r]\n"
        "                for (uint r = 0u; r < n; r++) v += qg[r * n + l] * term[r];\n"
        "                v *= sc;\n"
        "                nxt[l] = v;\n"
        "                acc += v;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (l < n) term[l] = nxt[l];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float xv = (l < n) ? (emh * acc) : 0.0f;\n"
        "        if (tg64_any(l < n && !isfinite(xv), l, u2)) return false;\n"
        "        if (xv < 0.0f) xv = 0.0f;\n"
        "        float s = tg64_sum(xv, l, s2);\n"
        "        if (!isfinite(s) || s <= 0.0f) return false;\n"
        "        if (l < n) x[l] = xv / s;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "// General 64-thread Replicator-Mutator kernel (asymmetric, Q matrices, m/n <= 64).\n"
        "kernel void k_rep_gen(device const float *a_in [[buffer(0)]],\n"
        "                      device const float *x0_in [[buffer(1)]],\n"
        "                      device const float *b_in [[buffer(2)]],\n"
        "                      device const float *y0_in [[buffer(3)]],\n"
        "                      device const float *q1_in [[buffer(4)]],\n"
        "                      device const float *q2_in [[buffer(5)]],\n"
        "                      device float *x_out [[buffer(6)]],\n"
        "                      device float *y_out [[buffer(7)]],\n"
        "                      device float *diag_out [[buffer(8)]],\n"
        "                      device float *met [[buffer(9)]],\n"
        "                      device GameStatDev *st [[buffer(10)]],\n"
        "                      constant RepP &p [[buffer(11)]],\n"
        "                      uint l [[thread_position_in_threadgroup]],\n"
        "                      uint local_g [[threadgroup_position_in_grid]]) {\n"
        "    uint cnt = p.g1 - p.g0;\n"
        "    if (local_g >= cnt) return;\n"
        "    uint g = p.g0 + local_g;\n"
        "    uint m = p.m, n = p.n, mn = m * n;\n"
        "    bool asym = (p.rep_mode == 1u);\n"
        "    bool has_q1 = ((p.mask & 1u) != 0u);\n"
        "    bool has_q2 = (asym && ((p.mask & 2u) != 0u));\n"
        "    float dt = p.dt, mut = p.mut_rate, h_mut = 0.5f * dt;\n"
        "    bool has_mut1 = has_q1 || (mut > 0.0f);\n"
        "    bool has_mut2 = asym && (has_q2 || (mut > 0.0f));\n"
        "\n"
        "    threadgroup float x[64], y[64], xt[64], yt[64], tmp1[64], tmp2[64], s2[2];\n"
        "    threadgroup uint u2[2];\n"
        "\n"
        "    device const float *ag = a_in + size_t(g) * size_t(mn);\n"
        "    device const float *x0g = x0_in + size_t(g) * size_t(m);\n"
        "    device const float *bg = asym ? (b_in + size_t(g) * size_t(mn)) : ag;\n"
        "    device const float *y0g = asym ? (y0_in + size_t(g) * size_t(n)) : x0g;\n"
        "    device const float *q1g = has_q1 ? (q1_in + size_t(g) * size_t(m * m)) : ag;\n"
        "    device const float *q2g = has_q2 ? (q2_in + size_t(g) * size_t(n * n)) : ag;\n"
        "\n"
        "    bool nf = false, rng = false;\n"
        "    for (uint idx = l; idx < mn; idx += 64u) {\n"
        "        if (!isfinite(ag[idx])) nf = true;\n"
        "        if (asym && !isfinite(bg[idx])) nf = true;\n"
        "    }\n"
        "    float x0v = (l < m) ? x0g[l] : 0.0f;\n"
        "    if (l < m) { if (!isfinite(x0v)) nf = true; else if (x0v < 0.0f) rng = true; }\n"
        "    float y0v = (asym && l < n) ? y0g[l] : 0.0f;\n"
        "    if (asym && l < n) { if (!isfinite(y0v)) nf = true; else if (y0v < 0.0f) rng = true; }\n"
        "    if (has_q1 && l < m) {\n"
        "        float rs = 0.0f;\n"
        "        for (uint c = 0u; c < m; c++) {\n"
        "            float v = q1g[l * m + c];\n"
        "            if (!isfinite(v)) nf = true;\n"
        "            else if (v < 0.0f) rng = true;\n"
        "            else rs += v;\n"
        "        }\n"
        "        if (!nf && (!isfinite(rs) || fabs(rs - 1.0f) > 1.0e-3f)) rng = true;\n"
        "    }\n"
        "    if (has_q2 && l < n) {\n"
        "        float rs = 0.0f;\n"
        "        for (uint c = 0u; c < n; c++) {\n"
        "            float v = q2g[l * n + c];\n"
        "            if (!isfinite(v)) nf = true;\n"
        "            else if (v < 0.0f) rng = true;\n"
        "            else rs += v;\n"
        "        }\n"
        "        if (!nf && (!isfinite(rs) || fabs(rs - 1.0f) > 1.0e-3f)) rng = true;\n"
        "    }\n"
        "    bool any_nf = tg64_any(nf, l, u2);\n"
        "    bool any_rng = tg64_any(rng, l, u2);\n"
        "    float sx0 = tg64_sum((l < m && isfinite(x0v) && x0v >= 0.0f) ? x0v : 0.0f, l, s2);\n"
        "    if (!any_nf && (!isfinite(sx0) || sx0 < F_FLT_MIN)) any_rng = true;\n"
        "    float sy0 = asym ? tg64_sum((l < n && isfinite(y0v) && y0v >= 0.0f) ? y0v : 0.0f, l, s2) : 1.0f;\n"
        "    if (asym && !any_nf && (!isfinite(sy0) || sy0 < F_FLT_MIN)) any_rng = true;\n"
        "    if (any_nf || any_rng) {\n"
        "        if (l == 0u) st_set_flag(st, any_nf ? ST_NONFINITE : ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    if (l < m) x[l] = x0v / sx0;\n"
        "    if (asym && l < n) y[l] = y0v / sy0;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float em_a = (mut > 0.0f) ? exp(-mut * h_mut) : 1.0f;\n"
        "    float em_bm = (mut > 0.0f) ? ((1.0f - em_a) / float(m)) : 0.0f;\n"
        "    float em_bn = (mut > 0.0f) ? ((1.0f - em_a) / float(n)) : 0.0f;\n"
        "\n"
        "    for (uint st_i = 0u; st_i < p.n_steps; st_i++) {\n"
        "        if (has_mut1) {\n"
        "            if (has_q1) {\n"
        "                if (!tg64_apply_mat_mut(x, q1g, m, h_mut, l, tmp1, tmp2, s2, u2)) {\n"
        "                    if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "                }\n"
        "            } else {\n"
        "                float nx = (l < m) ? (em_a * x[l] + em_bm) : 0.0f;\n"
        "                float s = tg64_sum(nx, l, s2);\n"
        "                if (l < m) x[l] = nx / s;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "        if (has_mut2) {\n"
        "            if (has_q2) {\n"
        "                if (!tg64_apply_mat_mut(y, q2g, n, h_mut, l, tmp1, tmp2, s2, u2)) {\n"
        "                    if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "                }\n"
        "            } else {\n"
        "                float ny = (l < n) ? (em_a * y[l] + em_bn) : 0.0f;\n"
        "                float s = tg64_sum(ny, l, s2);\n"
        "                if (l < n) y[l] = ny / s;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "\n"
        "        bool ax = (l < m && x[l] > 0.0f);\n"
        "        float raw_zx = ax ? log(x[l]) : -INFINITY;\n"
        "        float zmx = tg64_max(raw_zx, l, s2);\n"
        "        float zx = ax ? (raw_zx - zmx) : -INFINITY;\n"
        "\n"
        "        bool ay = (asym && l < n && y[l] > 0.0f);\n"
        "        float raw_zy = ay ? log(y[l]) : -INFINITY;\n"
        "        float zmy = asym ? tg64_max(raw_zy, l, s2) : 0.0f;\n"
        "        float zy = ay ? (raw_zy - zmy) : -INFINITY;\n"
        "\n"
        "        // Stage 1\n"
        "        float k1x = 0.0f, k1y = 0.0f;\n"
        "        if (l < m) {\n"
        "            for (uint c = 0u; c < n; c++) k1x += ag[l * n + c] * (asym ? y[c] : x[c]);\n"
        "        }\n"
        "        if (asym && l < n) {\n"
        "            for (uint r = 0u; r < m; r++) k1y += bg[r * n + l] * x[r];\n"
        "        }\n"
        "        if (!tg64_softmax_masked(zx + 0.5f * dt * k1x, ax, l, m, xt, s2, u2) ||\n"
        "            (asym && !tg64_softmax_masked(zy + 0.5f * dt * k1y, ay, l, n, yt, s2, u2))) {\n"
        "            if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "        }\n"
        "        // Stage 2\n"
        "        float k2x = 0.0f, k2y = 0.0f;\n"
        "        if (l < m) {\n"
        "            for (uint c = 0u; c < n; c++) k2x += ag[l * n + c] * (asym ? yt[c] : xt[c]);\n"
        "        }\n"
        "        if (asym && l < n) {\n"
        "            for (uint r = 0u; r < m; r++) k2y += bg[r * n + l] * xt[r];\n"
        "        }\n"
        "        if (!tg64_softmax_masked(zx + 0.5f * dt * k2x, ax, l, m, xt, s2, u2) ||\n"
        "            (asym && !tg64_softmax_masked(zy + 0.5f * dt * k2y, ay, l, n, yt, s2, u2))) {\n"
        "            if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "        }\n"
        "        // Stage 3\n"
        "        float k3x = 0.0f, k3y = 0.0f;\n"
        "        if (l < m) {\n"
        "            for (uint c = 0u; c < n; c++) k3x += ag[l * n + c] * (asym ? yt[c] : xt[c]);\n"
        "        }\n"
        "        if (asym && l < n) {\n"
        "            for (uint r = 0u; r < m; r++) k3y += bg[r * n + l] * xt[r];\n"
        "        }\n"
        "        if (!tg64_softmax_masked(zx + dt * k3x, ax, l, m, xt, s2, u2) ||\n"
        "            (asym && !tg64_softmax_masked(zy + dt * k3y, ay, l, n, yt, s2, u2))) {\n"
        "            if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "        }\n"
        "        // Stage 4\n"
        "        float k4x = 0.0f, k4y = 0.0f;\n"
        "        if (l < m) {\n"
        "            for (uint c = 0u; c < n; c++) k4x += ag[l * n + c] * (asym ? yt[c] : xt[c]);\n"
        "            if (ax) zx += (dt / 6.0f) * (k1x + 2.0f * k2x + 2.0f * k3x + k4x);\n"
        "        }\n"
        "        if (asym && l < n) {\n"
        "            for (uint r = 0u; r < m; r++) k4y += bg[r * n + l] * xt[r];\n"
        "            if (ay) zy += (dt / 6.0f) * (k1y + 2.0f * k2y + 2.0f * k3y + k4y);\n"
        "        }\n"
        "        if (!tg64_softmax_masked(zx, ax, l, m, x, s2, u2) ||\n"
        "            (asym && !tg64_softmax_masked(zy, ay, l, n, y, s2, u2))) {\n"
        "            if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "        }\n"
        "\n"
        "        if (has_mut1) {\n"
        "            if (has_q1) {\n"
        "                if (!tg64_apply_mat_mut(x, q1g, m, h_mut, l, tmp1, tmp2, s2, u2)) {\n"
        "                    if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "                }\n"
        "            } else {\n"
        "                float nx = (l < m) ? (em_a * x[l] + em_bm) : 0.0f;\n"
        "                float s = tg64_sum(nx, l, s2);\n"
        "                if (l < m) x[l] = nx / s;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "        if (has_mut2) {\n"
        "            if (has_q2) {\n"
        "                if (!tg64_apply_mat_mut(y, q2g, n, h_mut, l, tmp1, tmp2, s2, u2)) {\n"
        "                    if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "                }\n"
        "            } else {\n"
        "                float ny = (l < n) ? (em_a * y[l] + em_bn) : 0.0f;\n"
        "                float s = tg64_sum(ny, l, s2);\n"
        "                if (l < n) y[l] = ny / s;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    float fit = 0.0f;\n"
        "    if (l < m) {\n"
        "        for (uint c = 0u; c < n; c++) fit += ag[l * n + c] * (asym ? y[c] : x[c]);\n"
        "    }\n"
        "    bool fit_nf = tg64_any(l < m && !isfinite(fit), l, u2);\n"
        "    float xv = (l < m) ? x[l] : 0.0f;\n"
        "    float mean_fit = tg64_sum(xv * fit, l, s2);\n"
        "    float max_fit = tg64_max(l < m ? fit : -INFINITY, l, s2);\n"
        "    float ent = tg64_sum((l < m && xv > 0.0f) ? (-xv * log(xv)) : 0.0f, l, s2);\n"
        "    float dx = 0.0f;\n"
        "    if (l < m) {\n"
        "        dx = xv * (fit - mean_fit);\n"
        "        if (has_q1) {\n"
        "            float qx = 0.0f;\n"
        "            for (uint r = 0u; r < m; r++) qx += q1g[r * m + l] * x[r];\n"
        "            dx += qx - xv;\n"
        "        } else if (mut > 0.0f) {\n"
        "            dx += mut * (1.0f / float(m) - xv);\n"
        "        }\n"
        "    }\n"
        "    float spd = tg64_sum(fabs(dx), l, s2);\n"
        "    float inv_adv = max_fit - mean_fit;\n"
        "    if (fit_nf || !isfinite(max_fit) || !isfinite(mean_fit) || !isfinite(inv_adv) || !isfinite(ent) || !isfinite(spd)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "    }\n"
        "    if (l < m) x_out[size_t(g) * size_t(m) + l] = xv;\n"
        "    if (asym && l < n) y_out[size_t(g) * size_t(n) + l] = y[l];\n"
        "    if (l == 0u) {\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            device float *dg = diag_out + size_t(g) * 4u;\n"
        "            dg[0] = mean_fit; dg[1] = inv_adv; dg[2] = ent; dg[3] = spd;\n"
        "        }\n"
        "        if ((p.mask & 8u) != 0u) {\n"
        "            st_max_it(st, p.n_steps);\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "            for (uint i = 0u; i < m; i++) {\n"
        "                float v = x[i]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            if (asym) {\n"
        "                for (uint c = 0u; c < n; c++) {\n"
        "                    float v = y[c]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "                }\n"
        "            }\n"
        "            device float *mo = met + size_t(local_g) * 5u;\n"
        "            mo[0] = mean_fit; mo[1] = spd; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ===========================================================================\n"
        "// PILLAR 6: Exact Hypercube & Bit-Identical Philox4x32-10 MC Shapley/Banzhaf\n"
        "// ===========================================================================\n"
        "\n"
        "kernel void k_shap_exact(device const float *v_in [[buffer(0)]],\n"
        "                         device float *phi_out [[buffer(1)]],\n"
        "                         device float *bz_out [[buffer(2)]],\n"
        "                         device float *diag_out [[buffer(3)]],\n"
        "                         device float *met [[buffer(4)]],\n"
        "                         device GameStatDev *st [[buffer(5)]],\n"
        "                         constant ShapP &p [[buffer(6)]],\n"
        "                         uint tid [[thread_position_in_threadgroup]],\n"
        "                         uint local_g [[threadgroup_position_in_grid]]) {\n"
        "    uint cnt = p.g1 - p.g0;\n"
        "    if (local_g >= cnt) return;\n"
        "    uint g = p.g0 + local_g;\n"
        "    uint np = p.n_players;\n"
        "    uint n_coal = 1u << np;\n"
        "    device const float *vg = v_in + size_t(g) * size_t(n_coal);\n"
        "\n"
        "    if (np < 5u) {\n"
        "        // 32-thread single-simdgroup exact pairwise sweep.\n"
        "        bool nf = (tid < n_coal) ? !isfinite(vg[tid]) : false;\n"
        "        if (simd_any(nf)) { if (tid == 0u) st_set_flag(st, ST_NONFINITE); return; }\n"
        "        float my_phi = 0.0f, my_bz = 0.0f;\n"
        "        if (tid < np) {\n"
        "            uint bit = 1u << tid;\n"
        "            float2 ps = float2(0.0f, 0.0f);\n"
        "            float2 bs = float2(0.0f, 0.0f);\n"
        "            for (uint s = 0u; s < n_coal; s++) {\n"
        "                if ((s & bit) != 0u) continue;\n"
        "                uint k = popcount(s);\n"
        "                float d = vg[s | bit] - vg[s];\n"
        "                ps = df_add_f(ps, p.w_sh[k] * d);\n"
        "                bs = df_add_f(bs, d * p.inv_bz);\n"
        "            }\n"
        "            my_phi = ps.x + ps.y;\n"
        "            my_bz = bs.x + bs.y;\n"
        "        }\n"
        "        if (simd_any(tid < np && (!isfinite(my_phi) || !isfinite(my_bz)))) {\n"
        "            if (tid == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "        }\n"
        "        float phi_sum = simd_sum(tid < np ? my_phi : 0.0f);\n"
        "        float bz_sum = simd_sum(tid < np ? my_bz : 0.0f);\n"
        "        float gv = vg[n_coal - 1u] - vg[0];\n"
        "        float ee = fabs(phi_sum - gv);\n"
        "        if (!isfinite(gv) || !isfinite(phi_sum) || !isfinite(ee) || !isfinite(bz_sum)) {\n"
        "            if (tid == 0u) st_set_flag(st, ST_NONFINITE); return;\n"
        "        }\n"
        "        if (tid < np) {\n"
        "            phi_out[size_t(g) * size_t(np) + tid] = my_phi;\n"
        "            if ((p.mask & 2u) != 0u) bz_out[size_t(g) * size_t(np) + tid] = my_bz;\n"
        "        }\n"
        "        threadgroup float tp[5];\n"
        "        if (tid < np) tp[tid] = my_phi;\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            if ((p.mask & 4u) != 0u) {\n"
        "                device float *dg = diag_out + size_t(g) * 4u;\n"
        "                dg[0] = gv; dg[1] = phi_sum; dg[2] = ee; dg[3] = bz_sum;\n"
        "            }\n"
        "            if ((p.mask & 8u) != 0u) {\n"
        "                st_max_it(st, n_coal);\n"
        "                float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "                for (uint i = 0u; i < np; i++) {\n"
        "                    float v = tp[i]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "                }\n"
        "                device float *mo = met + size_t(local_g) * 5u;\n"
        "                mo[0] = phi_sum; mo[1] = ee; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 256-thread (8 simdgroups) coalesced 5-bit block-sliced hypercube sweep.\n"
        "    // Players 0..4 use exact simd_shuffle_xor pairs; players 5..np-1 use O(1)\n"
        "    // block-reduced TwoSum updates (zero loop over players!).\n"
        "    uint sg = tid >> 5;\n"
        "    uint l = tid & 31u;\n"
        "    uint pop_l = popcount(l);\n"
        "    uint n_hi = n_coal >> 5;\n"
        "\n"
        "    threadgroup atomic_uint tg_nf;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_nf, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float v0_raw = vg[0];\n"
        "    bool local_nf = !isfinite(v0_raw);\n"
        "    float v0_use = (isfinite(v0_raw) && fabs(v0_raw) <= 1.0e30f) ? v0_raw : 0.0f;\n"
        "\n"
        "    float2 low_s0 = float2(0.0f, 0.0f), low_b0 = float2(0.0f, 0.0f);\n"
        "    float2 low_s1 = float2(0.0f, 0.0f), low_b1 = float2(0.0f, 0.0f);\n"
        "    float2 low_s2 = float2(0.0f, 0.0f), low_b2 = float2(0.0f, 0.0f);\n"
        "    float2 low_s3 = float2(0.0f, 0.0f), low_b3 = float2(0.0f, 0.0f);\n"
        "    float2 low_s4 = float2(0.0f, 0.0f), low_b4 = float2(0.0f, 0.0f);\n"
        "    float2 hi_s = float2(0.0f, 0.0f);\n"
        "    float2 hi_b = float2(0.0f, 0.0f);\n"
        "    float inv_bz = p.inv_bz;\n"
        "\n"
        "    for (uint hi = sg; hi < n_hi; hi += 8u) {\n"
        "        float raw = vg[(hi << 5) | l];\n"
        "        if (!isfinite(raw)) {\n"
        "            local_nf = true;\n"
        "            raw = 0.0f;\n"
        "        }\n"
        "        float val = raw - v0_use;\n"
        "        uint k = popcount(hi) + pop_l;\n"
        "        float wk = p.w_sh[k];\n"
        "\n"
        "        float sv0 = simd_shuffle_xor(val, 1u);\n"
        "        float d0 = ((l & 1u) == 0u) ? (sv0 - val) : 0.0f;\n"
        "        low_s0 = df_add_f(low_s0, wk * d0);\n"
        "        low_b0 = df_add_f(low_b0, d0 * inv_bz);\n"
        "\n"
        "        float sv1 = simd_shuffle_xor(val, 2u);\n"
        "        float d1 = ((l & 2u) == 0u) ? (sv1 - val) : 0.0f;\n"
        "        low_s1 = df_add_f(low_s1, wk * d1);\n"
        "        low_b1 = df_add_f(low_b1, d1 * inv_bz);\n"
        "\n"
        "        float sv2 = simd_shuffle_xor(val, 4u);\n"
        "        float d2 = ((l & 4u) == 0u) ? (sv2 - val) : 0.0f;\n"
        "        low_s2 = df_add_f(low_s2, wk * d2);\n"
        "        low_b2 = df_add_f(low_b2, d2 * inv_bz);\n"
        "\n"
        "        float sv3 = simd_shuffle_xor(val, 8u);\n"
        "        float d3 = ((l & 8u) == 0u) ? (sv3 - val) : 0.0f;\n"
        "        low_s3 = df_add_f(low_s3, wk * d3);\n"
        "        low_b3 = df_add_f(low_b3, d3 * inv_bz);\n"
        "\n"
        "        float sv4 = simd_shuffle_xor(val, 16u);\n"
        "        float d4 = ((l & 16u) == 0u) ? (sv4 - val) : 0.0f;\n"
        "        low_s4 = df_add_f(low_s4, wk * d4);\n"
        "        low_b4 = df_add_f(low_b4, d4 * inv_bz);\n"
        "\n"
        "        if (np > 5u) {\n"
        "            float sp = simd_sum(p.cp[k] * val);\n"
        "            float sm = simd_sum(p.cm[k] * val);\n"
        "            float sb = simd_sum(val * inv_bz);\n"
        "            if (l >= 5u && l < np) {\n"
        "                uint bit = (hi >> (l - 5u)) & 1u;\n"
        "                hi_s = df_add_f(hi_s, bit ? sp : -sm);\n"
        "                hi_b = df_add_f(hi_b, bit ? sb : -sb);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    if (simd_any(local_nf) && l == 0u) {\n"
        "        atomic_fetch_or_explicit(&tg_nf, 1u, memory_order_relaxed);\n"
        "    }\n"
        "\n"
        "    threadgroup float tg_sh[8][20], tg_sl[8][20];\n"
        "    threadgroup float tg_bh[8][20], tg_bl[8][20];\n"
        "\n"
        "    float ls0_h = simd_sum(low_s0.x), ls0_l = simd_sum(low_s0.y);\n"
        "    float lb0_h = simd_sum(low_b0.x), lb0_l = simd_sum(low_b0.y);\n"
        "    float ls1_h = simd_sum(low_s1.x), ls1_l = simd_sum(low_s1.y);\n"
        "    float lb1_h = simd_sum(low_b1.x), lb1_l = simd_sum(low_b1.y);\n"
        "    float ls2_h = simd_sum(low_s2.x), ls2_l = simd_sum(low_s2.y);\n"
        "    float lb2_h = simd_sum(low_b2.x), lb2_l = simd_sum(low_b2.y);\n"
        "    float ls3_h = simd_sum(low_s3.x), ls3_l = simd_sum(low_s3.y);\n"
        "    float lb3_h = simd_sum(low_b3.x), lb3_l = simd_sum(low_b3.y);\n"
        "    float ls4_h = simd_sum(low_s4.x), ls4_l = simd_sum(low_s4.y);\n"
        "    float lb4_h = simd_sum(low_b4.x), lb4_l = simd_sum(low_b4.y);\n"
        "\n"
        "    if (l == 0u) {\n"
        "        float2 p0 = df_two_sum(ls0_h, ls0_l), q0 = df_two_sum(lb0_h, lb0_l);\n"
        "        float2 p1 = df_two_sum(ls1_h, ls1_l), q1 = df_two_sum(lb1_h, lb1_l);\n"
        "        float2 p2 = df_two_sum(ls2_h, ls2_l), q2 = df_two_sum(lb2_h, lb2_l);\n"
        "        float2 p3 = df_two_sum(ls3_h, ls3_l), q3 = df_two_sum(lb3_h, lb3_l);\n"
        "        float2 p4 = df_two_sum(ls4_h, ls4_l), q4 = df_two_sum(lb4_h, lb4_l);\n"
        "        tg_sh[sg][0] = p0.x; tg_sl[sg][0] = p0.y; tg_bh[sg][0] = q0.x; tg_bl[sg][0] = q0.y;\n"
        "        tg_sh[sg][1] = p1.x; tg_sl[sg][1] = p1.y; tg_bh[sg][1] = q1.x; tg_bl[sg][1] = q1.y;\n"
        "        tg_sh[sg][2] = p2.x; tg_sl[sg][2] = p2.y; tg_bh[sg][2] = q2.x; tg_bl[sg][2] = q2.y;\n"
        "        tg_sh[sg][3] = p3.x; tg_sl[sg][3] = p3.y; tg_bh[sg][3] = q3.x; tg_bl[sg][3] = q3.y;\n"
        "        tg_sh[sg][4] = p4.x; tg_sl[sg][4] = p4.y; tg_bh[sg][4] = q4.x; tg_bl[sg][4] = q4.y;\n"
        "    }\n"
        "    if (l >= 5u && l < np) {\n"
        "        tg_sh[sg][l] = hi_s.x; tg_sl[sg][l] = hi_s.y;\n"
        "        tg_bh[sg][l] = hi_b.x; tg_bl[sg][l] = hi_b.y;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    if (atomic_load_explicit(&tg_nf, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    if (sg == 0u) {\n"
        "        float pf = 0.0f, bf = 0.0f;\n"
        "        if (l < np) {\n"
        "            float2 ps = float2(0.0f, 0.0f), bs = float2(0.0f, 0.0f);\n"
        "            for (uint s = 0u; s < 8u; s++) {\n"
        "                ps = df_add_df(ps, float2(tg_sh[s][l], tg_sl[s][l]));\n"
        "                bs = df_add_df(bs, float2(tg_bh[s][l], tg_bl[s][l]));\n"
        "            }\n"
        "            pf = ps.x + ps.y;\n"
        "            bf = bs.x + bs.y;\n"
        "        }\n"
        "        if (simd_any(l < np && (!isfinite(pf) || !isfinite(bf)))) {\n"
        "            if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "            return;\n"
        "        }\n"
        "        float phi_sum = simd_sum(l < np ? pf : 0.0f);\n"
        "        float bz_sum = simd_sum(l < np ? bf : 0.0f);\n"
        "        float gv = vg[n_coal - 1u] - vg[0];\n"
        "        float ee = fabs(phi_sum - gv);\n"
        "        if (!isfinite(gv) || !isfinite(phi_sum) || !isfinite(ee) || !isfinite(bz_sum)) {\n"
        "            if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "            return;\n"
        "        }\n"
        "        if (l < np) {\n"
        "            phi_out[size_t(g) * size_t(np) + l] = pf;\n"
        "            if ((p.mask & 2u) != 0u) bz_out[size_t(g) * size_t(np) + l] = bf;\n"
        "            tg_sh[0][l] = pf;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (l == 0u) {\n"
        "            if ((p.mask & 4u) != 0u) {\n"
        "                device float *dg = diag_out + size_t(g) * 4u;\n"
        "                dg[0] = gv; dg[1] = phi_sum; dg[2] = ee; dg[3] = bz_sum;\n"
        "            }\n"
        "            if ((p.mask & 8u) != 0u) {\n"
        "                st_max_it(st, n_coal);\n"
        "                float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "                for (uint i = 0u; i < np; i++) {\n"
        "                    float v = tg_sh[0][i]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "                }\n"
        "                device float *mo = met + size_t(local_g) * 5u;\n"
        "                mo[0] = phi_sum; mo[1] = ee; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// 32-thread TG-SRAM Philox4x32-10 Antithetic MC Shapley (bit-identical to CPU).\n"
        "kernel void k_shap_mc(device const float *w_in [[buffer(0)]],\n"
        "                      device const float *aux_in [[buffer(1)]],\n"
        "                      device float *phi_out [[buffer(2)]],\n"
        "                      device float *bz_out [[buffer(3)]],\n"
        "                      device float *diag_out [[buffer(4)]],\n"
        "                      device float *met [[buffer(5)]],\n"
        "                      device GameStatDev *st [[buffer(6)]],\n"
        "                      constant ShapP &p [[buffer(7)]],\n"
        "                      uint l [[thread_position_in_threadgroup]],\n"
        "                      uint local_g [[threadgroup_position_in_grid]]) {\n"
        "    uint cnt = p.g1 - p.g0;\n"
        "    if (local_g >= cnt) return;\n"
        "    uint g = p.g0 + local_g;\n"
        "    uint np = p.n_players;\n"
        "    uint mode = p.coop_mode;\n"
        "    bool has_aux = ((p.mask & 1u) != 0u);\n"
        "    bool has_bz = ((p.mask & 2u) != 0u);\n"
        "\n"
        "    threadgroup ushort perm[512];\n"
        "    threadgroup uchar bits[512];\n"
        "    threadgroup float wg[512], mf[512], mr[512];\n"
        "    threadgroup float ch_phi[512], tot_phi[512], ch_bz[512], tot_bz[512];\n"
        "\n"
        "    device const float *w_src = w_in + size_t(g) * size_t(np);\n"
        "    bool nf = false, rng = false;\n"
        "    for (uint i = l; i < np; i += 32u) {\n"
        "        float v = w_src[i];\n"
        "        if (!isfinite(v)) nf = true;\n"
        "        else if (mode != 3u && v < 0.0f) rng = true;\n"
        "        wg[i] = v;\n"
        "        tot_phi[i] = 0.0f;\n"
        "        tot_bz[i] = 0.0f;\n"
        "    }\n"
        "    float q_val = p.quota;\n"
        "    if (mode == 2u && has_aux) {\n"
        "        q_val = aux_in[g];\n"
        "        if (!isfinite(q_val)) nf = true;\n"
        "        else if (!(q_val >= F_FLT_MIN) || !isfinite(1.0f / q_val)) rng = true;\n"
        "    }\n"
        "    bool any_nf = simd_any(nf);\n"
        "    bool any_rng = simd_any(rng);\n"
        "    if (any_nf || any_rng) {\n"
        "        if (l == 0u) st_set_flag(st, any_nf ? ST_NONFINITE : ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint nsamp = p.n_samples;\n"
        "    uint n_chunks = (nsamp + MC_CHUNK - 1u) / MC_CHUNK;\n"
        "    uint k0 = p.seed_lo, k1 = p.seed_hi;\n"
        "    float syn = p.synergy_scale;\n"
        "\n"
        "    for (uint ch = 0u; ch < n_chunks; ch++) {\n"
        "        uint s0 = ch * MC_CHUNK;\n"
        "        uint s1 = min(s0 + MC_CHUNK, nsamp);\n"
        "        for (uint i = l; i < np; i += 32u) { ch_phi[i] = 0.0f; ch_bz[i] = 0.0f; }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        for (uint s = s0; s < s1; s++) {\n"
        "            if (l == 0u) {\n"
        "                for (uint i = 0u; i < np; i++) perm[i] = ushort(i);\n"
        "                uint draw = 0u;\n"
        "                uint4 r4 = uint4(0u);\n"
        "                for (uint kk = np; kk > 1u; kk--) {\n"
        "                    uint k = kk - 1u;\n"
        "                    if ((draw & 3u) == 0u) {\n"
        "                        r4 = philox4x32_10(g, s, draw >> 2, 0u, k0, k1);\n"
        "                    }\n"
        "                    uint r = r4[draw & 3u];\n"
        "                    draw++;\n"
        "                    uint sw = mulhi(r, kk);\n"
        "                    ushort tmp = perm[k];\n"
        "                    perm[k] = perm[sw];\n"
        "                    perm[sw] = tmp;\n"
        "                }\n"
        "                if (mode == 1u) {\n"
        "                    float cm = 0.0f;\n"
        "                    for (uint t = 0u; t < np; t++) {\n"
        "                        uint idx = uint(perm[t]);\n"
        "                        float wi = wg[idx];\n"
        "                        float nm = wi > cm ? wi : cm;\n"
        "                        mf[idx] = nm - cm; cm = nm;\n"
        "                    }\n"
        "                    cm = 0.0f;\n"
        "                    for (int t = int(np) - 1; t >= 0; t--) {\n"
        "                        uint idx = uint(perm[t]);\n"
        "                        float wi = wg[idx];\n"
        "                        float nm = wi > cm ? wi : cm;\n"
        "                        mr[idx] = nm - cm; cm = nm;\n"
        "                    }\n"
        "                } else if (mode == 2u) {\n"
        "                    float cs = 0.0f;\n"
        "                    for (uint t = 0u; t < np; t++) {\n"
        "                        uint idx = uint(perm[t]);\n"
        "                        float ns = cs + wg[idx];\n"
        "                        mf[idx] = (cs < q_val && ns >= q_val) ? 1.0f : 0.0f;\n"
        "                        cs = ns;\n"
        "                    }\n"
        "                    cs = 0.0f;\n"
        "                    for (int t = int(np) - 1; t >= 0; t--) {\n"
        "                        uint idx = uint(perm[t]);\n"
        "                        float ns = cs + wg[idx];\n"
        "                        mr[idx] = (cs < q_val && ns >= q_val) ? 1.0f : 0.0f;\n"
        "                        cs = ns;\n"
        "                    }\n"
        "                } else {\n"
        "                    float cs = 0.0f;\n"
        "                    for (uint t = 0u; t < np; t++) {\n"
        "                        uint idx = uint(perm[t]);\n"
        "                        float wi = wg[idx];\n"
        "                        mf[idx] = fma(syn * wi, cs, wi);\n"
        "                        cs += wi;\n"
        "                    }\n"
        "                    cs = 0.0f;\n"
        "                    for (int t = int(np) - 1; t >= 0; t--) {\n"
        "                        uint idx = uint(perm[t]);\n"
        "                        float wi = wg[idx];\n"
        "                        mr[idx] = fma(syn * wi, cs, wi);\n"
        "                        cs += wi;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint i = l; i < np; i += 32u) {\n"
        "                ch_phi[i] = fma(0.5f, mf[i] + mr[i], ch_phi[i]);\n"
        "            }\n"
        "            if (has_bz) {\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (l == 0u) {\n"
        "                    uint bblk = 0u;\n"
        "                    uint4 r4 = uint4(0u);\n"
        "                    for (uint i = 0u; i < np; i++) {\n"
        "                        if ((i & 127u) == 0u) r4 = philox4x32_10(g, s, bblk++, 1u, k0, k1);\n"
        "                        uint wi_idx = (i & 127u) >> 5;\n"
        "                        bits[i] = uchar((r4[wi_idx] >> (i & 31u)) & 1u);\n"
        "                    }\n"
        "                    if (mode == 1u) {\n"
        "                        float m1f = 0.0f, m2f = 0.0f, m1r = 0.0f, m2r = 0.0f;\n"
        "                        uint i1f = 0xFFFFFFFFu, i1r = 0xFFFFFFFFu;\n"
        "                        for (uint i = 0u; i < np; i++) {\n"
        "                            float wi = wg[i];\n"
        "                            if (bits[i]) {\n"
        "                                if (wi >= m1f) { m2f = m1f; m1f = wi; i1f = i; }\n"
        "                                else if (wi > m2f) m2f = wi;\n"
        "                            } else {\n"
        "                                if (wi >= m1r) { m2r = m1r; m1r = wi; i1r = i; }\n"
        "                                else if (wi > m2r) m2r = wi;\n"
        "                            }\n"
        "                        }\n"
        "                        for (uint i = 0u; i < np; i++) {\n"
        "                            float bf_v = (i == i1f) ? m2f : m1f;\n"
        "                            float br_v = (i == i1r) ? m2r : m1r;\n"
        "                            mf[i] = wg[i] > bf_v ? (wg[i] - bf_v) : 0.0f;\n"
        "                            mr[i] = wg[i] > br_v ? (wg[i] - br_v) : 0.0f;\n"
        "                        }\n"
        "                    } else if (mode == 2u) {\n"
        "                        float sf = 0.0f, sr = 0.0f;\n"
        "                        for (uint i = 0u; i < np; i++) {\n"
        "                            if (bits[i]) sf += wg[i]; else sr += wg[i];\n"
        "                        }\n"
        "                        for (uint i = 0u; i < np; i++) {\n"
        "                            float wf = bits[i] ? (sf - wg[i]) : sf;\n"
        "                            float wr = bits[i] ? sr : (sr - wg[i]);\n"
        "                            mf[i] = (wf < q_val && (wf + wg[i]) >= q_val) ? 1.0f : 0.0f;\n"
        "                            mr[i] = (wr < q_val && (wr + wg[i]) >= q_val) ? 1.0f : 0.0f;\n"
        "                        }\n"
        "                    } else {\n"
        "                        float sf = 0.0f, sr = 0.0f;\n"
        "                        for (uint i = 0u; i < np; i++) {\n"
        "                            if (bits[i]) sf += wg[i]; else sr += wg[i];\n"
        "                        }\n"
        "                        for (uint i = 0u; i < np; i++) {\n"
        "                            float wf = bits[i] ? (sf - wg[i]) : sf;\n"
        "                            float wr = bits[i] ? sr : (sr - wg[i]);\n"
        "                            mf[i] = fma(syn * wg[i], wf, wg[i]);\n"
        "                            mr[i] = fma(syn * wg[i], wr, wg[i]);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint i = l; i < np; i += 32u) {\n"
        "                    ch_bz[i] = fma(0.5f, mf[i] + mr[i], ch_bz[i]);\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        for (uint i = l; i < np; i += 32u) {\n"
        "            tot_phi[i] = tot_phi[i] + ch_phi[i];\n"
        "            if (has_bz) tot_bz[i] = tot_bz[i] + ch_bz[i];\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    float f_ns = float(nsamp);\n"
        "    bool out_nf = false;\n"
        "    float psum_l = 0.0f, bsum_l = 0.0f;\n"
        "    for (uint i = l; i < np; i += 32u) {\n"
        "        float pf = tot_phi[i] / f_ns;\n"
        "        if (!isfinite(pf)) out_nf = true;\n"
        "        tot_phi[i] = pf;\n"
        "        psum_l += pf;\n"
        "        if (has_bz) {\n"
        "            float bf = tot_bz[i] / f_ns;\n"
        "            if (!isfinite(bf)) out_nf = true;\n"
        "            tot_bz[i] = bf;\n"
        "            bsum_l += bf;\n"
        "        }\n"
        "    }\n"
        "    if (simd_any(out_nf)) { if (l == 0u) st_set_flag(st, ST_NONFINITE); return; }\n"
        "    float phi_sum = simd_sum(psum_l);\n"
        "    float bz_sum = simd_sum(bsum_l);\n"
        "    float gv_l = 0.0f;\n"
        "    if (l == 0u) {\n"
        "        if (mode == 1u) {\n"
        "            float mx = 0.0f;\n"
        "            for (uint i = 0u; i < np; i++) mx = fmax(mx, wg[i]);\n"
        "            gv_l = mx;\n"
        "        } else if (mode == 2u) {\n"
        "            float s = 0.0f;\n"
        "            for (uint i = 0u; i < np; i++) s += wg[i];\n"
        "            gv_l = (s >= q_val) ? 1.0f : 0.0f;\n"
        "        } else {\n"
        "            float s = 0.0f, s2 = 0.0f;\n"
        "            for (uint i = 0u; i < np; i++) { s += wg[i]; if (syn != 0.0f) s2 += wg[i] * wg[i]; }\n"
        "            gv_l = (syn != 0.0f) ? (s + 0.5f * syn * (s * s - s2)) : s;\n"
        "        }\n"
        "    }\n"
        "    float gv = simd_broadcast(gv_l, 0u);\n"
        "    float ee = fabs(phi_sum - gv);\n"
        "    if (!isfinite(gv) || !isfinite(phi_sum) || !isfinite(ee) || !isfinite(bz_sum)) {\n"
        "        if (l == 0u) st_set_flag(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    device float *po = phi_out + size_t(g) * size_t(np);\n"
        "    device float *bo = bz_out + size_t(g) * size_t(np);\n"
        "    for (uint i = l; i < np; i += 32u) {\n"
        "        po[i] = tot_phi[i];\n"
        "        if (has_bz) bo[i] = tot_bz[i];\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (l == 0u) {\n"
        "        if ((p.mask & 4u) != 0u) {\n"
        "            device float *dg = diag_out + size_t(g) * 4u;\n"
        "            dg[0] = gv; dg[1] = phi_sum; dg[2] = ee; dg[3] = bz_sum;\n"
        "        }\n"
        "        if ((p.mask & 8u) != 0u) {\n"
        "            st_max_it(st, nsamp);\n"
        "            float sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "            for (uint i = 0u; i < np; i++) {\n"
        "                float v = tot_phi[i]; ssq_add_f(sc, ss, v); pk = fmax(pk, fabs(v));\n"
        "            }\n"
        "            device float *mo = met + size_t(local_g) * 5u;\n"
        "            mo[0] = phi_sum; mo[1] = ee; mo[2] = sc; mo[3] = ss; mo[4] = pk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n";
}

// ---------------------------------------------------------------------------
// Per-Device Cached Compute Pipeline State Table (MTLMathModeSafe)
// ---------------------------------------------------------------------------

enum {
    PSO_ZERO_U32 = 0,
    PSO_REDUCE_BATCH_MET,
    PSO_WRITE_SUMMARY,
    PSO_ZS_SG16,
    PSO_ZS_SG32,
    PSO_ZS_TG64,
    PSO_CFR_PREP_TOPO,
    PSO_CFR_SOLVE_128,
    PSO_CFR_SOLVE_512,
    PSO_QRE_SG16,
    PSO_QRE_SG32,
    PSO_QRE_TG64,
    PSO_CE_PDHG_16,
    PSO_CE_PDHG_24,
    PSO_CE_GEN,
    PSO_REP_SYM_SG16,
    PSO_REP_SYM_SG32,
    PSO_REP_GEN,
    PSO_SHAP_EXACT,
    PSO_SHAP_MC,
    PSO_COUNT
};

static const char *const k_game_fn_names[PSO_COUNT] = {
    "k_zero_u32",       "k_reduce_batch_met", "k_write_summary",
    "k_zs_sg16",        "k_zs_sg32",          "k_zs_tg64",
    "k_cfr_prep_topo",  "k_cfr_solve_128",    "k_cfr_solve_512",
    "k_qre_sg16",       "k_qre_sg32",         "k_qre_tg64",
    "k_ce_pdhg_16",     "k_ce_pdhg_24",       "k_ce_gen",         "k_rep_sym_sg16",     "k_rep_sym_sg32",
    "k_rep_gen",        "k_shap_exact",       "k_shap_mc",
};

@interface BmGamePsoCache : NSObject {
  @public
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLComputePipelineState> pso[PSO_COUNT];
}
@end
@implementation BmGamePsoCache
@end

static pthread_mutex_t g_game_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray<BmGamePsoCache *> *g_game_caches;

static BmGamePsoCache *game_get_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_game_cache_mu);
    if (g_game_caches == nil) g_game_caches = [NSMutableArray new];
    for (BmGamePsoCache *c in g_game_caches) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_game_cache_mu);
            return c;
        }
    }
    pthread_mutex_unlock(&g_game_cache_mu);

    NSString *src = [NSString stringWithFormat:@"%@\n%@\n%@",
                                               game_metal_source_part1(),
                                               game_metal_source_part2(),
                                               game_metal_source_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err ? err.localizedDescription.UTF8String
                    : "Failed to compile game Metal library");
        return nil;
    }

    BmGamePsoCache *nc = [BmGamePsoCache new];
    nc->dev = dev;
    for (int i = 0; i < PSO_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_game_fn_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            char buf[128];
            snprintf(buf, sizeof buf, "Missing Metal kernel %s",
                     k_game_fn_names[i]);
            set_msg(msg, msz, buf);
            return nil;
        }
        nc->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (nc->pso[i] == nil) {
            set_msg(msg, msz,
                    err ? err.localizedDescription.UTF8String
                        : "Failed to create game PSO");
            return nil;
        }
    }

    pthread_mutex_lock(&g_game_cache_mu);
    for (BmGamePsoCache *c in g_game_caches) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_game_cache_mu);
            return c;
        }
    }
    [g_game_caches addObject:nc];
    pthread_mutex_unlock(&g_game_cache_mu);
    return nc;
}

static inline int pso_fits_sg32(id<MTLComputePipelineState> ps, uint32_t tg)
{
    if (ps == nil) return 0;
    if (ps.threadExecutionWidth != 32u) return 0;
    return ps.maxTotalThreadsPerThreadgroup >= tg;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers)
// ---------------------------------------------------------------------------

@interface BmGameScratchSlot : NSObject {
  @public
    id<MTLSharedEvent> ev;
    uint64_t ev_val;
    id<MTLBuffer> st_buf;
    id<MTLBuffer> bufs[GAME_SCRATCH_BUFS];
    size_t caps[GAME_SCRATCH_BUFS];
}
@end
@implementation BmGameScratchSlot
@end

static inline int wait_shared_event(id<MTLSharedEvent> ev, uint64_t target)
{
    if (ev.signaledValue >= target) return 1;
    uint64_t t0 = bm_cpu_now_ns();
    uint32_t spins = 0u;
    while (ev.signaledValue < target) {
        if (++spins < 4096u) {
            __asm__ volatile("yield");
        } else {
            if (bm_cpu_now_ns() - t0 > GAME_GPU_SPIN_TIMEOUT_NS) return 0;
            struct timespec ts = {0, 10000};
            nanosleep(&ts, NULL);
        }
    }
    return 1;
}

static BmGameScratchSlot *pool_acquire(id<MTLDevice> dev,
                                       NSMutableArray<BmGameScratchSlot *> *pool,
                                       pthread_mutex_t *mu)
{
    pthread_mutex_lock(mu);
    for (NSUInteger i = 0; i < pool.count; i++) {
        BmGameScratchSlot *s = pool[i];
        if (s->ev.signaledValue >= s->ev_val) {
            [pool removeObjectAtIndex:i];
            pthread_mutex_unlock(mu);
            return s;
        }
    }
    pthread_mutex_unlock(mu);

    BmGameScratchSlot *ns = [BmGameScratchSlot new];
    ns->ev = [dev newSharedEvent];
    if (ns->ev == nil) return nil;
    ns->ev_val = 0ull;
    ns->st_buf = [dev newBufferWithLength:sizeof(GameStatHost)
                                  options:MTLResourceStorageModeShared];
    if (ns->st_buf == nil) return nil;
    return ns;
}

static void pool_release(BmGameScratchSlot *slot,
                         NSMutableArray<BmGameScratchSlot *> *pool,
                         pthread_mutex_t *mu)
{
    if (slot == nil) return;
    pthread_mutex_lock(mu);
    if (pool.count < GAME_POOL_KEEP) [pool addObject:slot];
    pthread_mutex_unlock(mu);
}

static bm_status sc_prepare(id<MTLDevice> dev, BmGameScratchSlot *slot,
                            const size_t *needs, uint32_t count)
{
    if (count > GAME_SCRATCH_BUFS) return BM_ERR_ARG;
    size_t total = sizeof(GameStatHost);
    for (uint32_t i = 0u; i < count; i++) {
        if (needs[i] > (size_t)UINT32_MAX) return BM_ERR_MEMORY;
        if (needs[i] > GAME_SCRATCH_MAX_TOTAL - total) return BM_ERR_MEMORY;
        total += needs[i];
    }
    for (uint32_t i = 0u; i < count; i++) {
        size_t req = needs[i];
        if (req == 0u) continue;
        if (slot->bufs[i] == nil || slot->caps[i] < req) {
            size_t alloc_sz = (req + 255u) & ~(size_t)255u;
            if (alloc_sz > (size_t)UINT32_MAX) alloc_sz = req;
            id<MTLBuffer> nb =
                [dev newBufferWithLength:alloc_sz
                                 options:MTLResourceStorageModePrivate];
            if (nb == nil) return BM_ERR_MEMORY;
            slot->bufs[i] = nb;
            slot->caps[i] = alloc_sz;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shape-Keyed Adaptive DVFS-Ramp HETERO Calibration (32-slot EMA + solo probe)
// ---------------------------------------------------------------------------

#define GAME_HETERO_SLOTS 32u

typedef struct game_hetero_entry {
    uint64_t key;
    uint32_t used;
    uint32_t calls;
    uint32_t tick;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double split_ns;
    double gpu_solo_ns;
    double cpu_solo_ns;
    int alone_mode; // 0 = split, 1 = gpu_alone, 2 = cpu_alone
} game_hetero_entry;

struct bm_gpu_game {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    BmGamePsoCache *cache;
    bm_game_mode mode;
    pthread_mutex_t pool_lock;
    pthread_mutex_t cal_lock;
    NSMutableArray<BmGameScratchSlot *> *pool;
    float split_override; // strictly read/written inside cal_lock
    game_hetero_entry htab[GAME_HETERO_SLOTS];
    uint32_t hnext;
};

static pthread_mutex_t g_game_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static BmGamePsoCache *lazy_cache_build(bm_gpu_game *c, char *msg, size_t msg_sz)
{
    if (c == nil) return nil;
    void *raw = __atomic_load_n((void **)(void *)&c->cache, __ATOMIC_ACQUIRE);
    BmGamePsoCache *have = (__bridge BmGamePsoCache *)raw;
    if (have != nil) return have;
    pthread_mutex_lock(&g_game_build_lock);
    if (c->cache == nil) {
        BmGamePsoCache *built = game_get_cache(c->dev, msg, msg_sz);
        if (built != nil) {
            __atomic_store_n((void **)(void *)&c->cache, (__bridge void *)built,
                             __ATOMIC_RELEASE);
        }
    }
    BmGamePsoCache *out = (__bridge BmGamePsoCache *)__atomic_load_n((void **)(void *)&c->cache,
                                                   __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_game_build_lock);
    return out;
}

static BmGamePsoCache *lazy_cache_get(const bm_gpu_game *ctx_in)
{
    return lazy_cache_build((bm_gpu_game *)ctx_in, nil, 0u);
}

static inline uint64_t game_hetero_key(uint32_t pillar, uint32_t a, uint32_t b,
                                       uint32_t c)
{
    uint64_t k = ((uint64_t)pillar << 56) ^ ((uint64_t)a << 32) ^
                 ((uint64_t)b << 12) ^ (uint64_t)c;
    return k == 0ull ? 1ull : k;
}

static game_hetero_entry *hetero_find_locked(bm_gpu_game *ctx, uint64_t key)
{
    for (uint32_t i = 0u; i < GAME_HETERO_SLOTS; i++) {
        if (ctx->htab[i].used && ctx->htab[i].key == key) return &ctx->htab[i];
    }
    for (uint32_t i = 0u; i < GAME_HETERO_SLOTS; i++) {
        if (!ctx->htab[i].used) {
            memset(&ctx->htab[i], 0, sizeof ctx->htab[i]);
            ctx->htab[i].used = 1u;
            ctx->htab[i].key = key;
            ctx->htab[i].gpu_frac = 0.78;
            return &ctx->htab[i];
        }
    }
    uint32_t slot = ctx->hnext++ % GAME_HETERO_SLOTS;
    memset(&ctx->htab[slot], 0, sizeof ctx->htab[slot]);
    ctx->htab[slot].used = 1u;
    ctx->htab[slot].key = key;
    ctx->htab[slot].gpu_frac = 0.78;
    return &ctx->htab[slot];
}

static double hetero_choose_frac(bm_gpu_game *ctx, uint64_t key,
                                 int *probe_kind_out)
{
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f && ov < 1.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        *probe_kind_out = 0;
        return (double)ov;
    }
    game_hetero_entry *e = hetero_find_locked(ctx, key);
    uint32_t call = e->calls++;
    double frac = e->gpu_frac;
    int probe = 0;
    if (call == 0u) {
        // Call 0 warms both the Metal pipeline and CPU pool simultaneously.
        frac = 0.75;
        probe = 0;
    } else if (call == 1u) {
        // Call 1 keeps >= 65% on GPU to drive GPU DVFS upward while measuring
        // warm CPU throughput on the tail.
        frac = e->gpu_frac;
        if (frac < 0.65) frac = 0.65;
        if (frac > 0.92) frac = 0.92;
        probe = 0;
    } else if (call == 2u) {
        // Call 2 probes warm GPU-alone immediately after Call 1.
        frac = 1.0;
        probe = 1;
    } else if (call == 3u) {
        // Call 3 measures the warm calibrated HETERO split.
        frac = e->gpu_frac;
        probe = 0;
    } else if (call == 4u && e->gpu_rate > 0.0 &&
               e->cpu_rate >= 3.0 * e->gpu_rate && e->gpu_frac <= 0.25) {
        // Rate-gated CPU solo probe only when CPU strongly dominates warm GPU.
        frac = 0.0;
        probe = 2;
    } else {
        uint32_t tk = ++e->tick;
        if (tk % GAME_HETERO_WINDOW == 0u) {
            // 64-call periodic recalibration preserved even on solo fallback.
            frac = e->gpu_frac;
            if (frac < GAME_HETERO_MIN_FRAC) frac = GAME_HETERO_MIN_FRAC;
            if (frac > GAME_HETERO_MAX_FRAC) frac = GAME_HETERO_MAX_FRAC;
            probe = 0;
        } else if (tk % GAME_HETERO_WINDOW == GAME_HETERO_ALONE_TICK &&
                   (e->gpu_frac >= 0.85 || e->alone_mode == 1)) {
            frac = 1.0;
            probe = 1;
        } else if (e->alone_mode == 1) {
            frac = 1.0;
        } else if (e->alone_mode == 2) {
            frac = 0.0;
        } else {
            frac = e->gpu_frac;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    *probe_kind_out = probe;
    return frac;
}

static void hetero_record(bm_gpu_game *ctx, uint64_t key, int probe_kind,
                          uint32_t g_items, uint64_t g_ns, uint32_t c_items,
                          uint64_t c_ns, int gpu_already_done)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f && ctx->split_override < 1.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    game_hetero_entry *e = hetero_find_locked(ctx, key);
    int snapped = 0;
    if (g_items > 0u && g_ns > 0ull) {
        double r = (double)g_items / (double)g_ns;
        if (gpu_already_done && c_items > 0u) {
            if (e->gpu_rate <= 0.0 || r * 1.50 > e->gpu_rate) {
                if (e->gpu_rate > 0.0 &&
                    r * 1.50 > e->gpu_rate * GAME_HETERO_SNAP_RATIO) {
                    snapped = 1;
                }
                e->gpu_rate = r * 1.50;
            }
        } else if (e->gpu_rate <= 0.0 || probe_kind == 1 || e->calls <= 2u ||
                   r > e->gpu_rate * GAME_HETERO_SNAP_RATIO ||
                   e->gpu_rate > r * GAME_HETERO_SNAP_RATIO) {
            if (e->gpu_rate > 0.0 && r > e->gpu_rate * GAME_HETERO_SNAP_RATIO) {
                snapped = 1;
            }
            e->gpu_rate = r;
        } else {
            e->gpu_rate = GAME_HETERO_RATE_ALPHA * r +
                          (1.0 - GAME_HETERO_RATE_ALPHA) * e->gpu_rate;
        }
    }
    if (c_items > 0u && c_ns > 0ull) {
        double r = (double)c_items / (double)c_ns;
        if (e->cpu_rate <= 0.0 || e->calls <= 4u ||
            r > e->cpu_rate * GAME_HETERO_SNAP_RATIO ||
            e->cpu_rate > r * GAME_HETERO_SNAP_RATIO) {
            e->cpu_rate = r;
        } else {
            e->cpu_rate = GAME_HETERO_RATE_ALPHA * r +
                          (1.0 - GAME_HETERO_RATE_ALPHA) * e->cpu_rate;
        }
    }
    if (g_items > 0u && c_items > 0u) {
        double w = (double)(g_ns > c_ns ? g_ns : c_ns);
        if (e->split_ns <= 0.0 || e->calls <= 4u || snapped ||
            w > e->split_ns * GAME_HETERO_SNAP_RATIO ||
            e->split_ns > w * GAME_HETERO_SNAP_RATIO) {
            e->split_ns = w;
        } else {
            e->split_ns = GAME_HETERO_RATE_ALPHA * w +
                          (1.0 - GAME_HETERO_RATE_ALPHA) * e->split_ns;
        }
        if (snapped) e->gpu_solo_ns = 0.0;
    } else if (g_items > 0u && c_items == 0u && g_ns > 0ull) {
        double w = (double)g_ns;
        e->gpu_solo_ns = (e->gpu_solo_ns <= 0.0 || probe_kind == 1)
                             ? w
                             : (GAME_HETERO_RATE_ALPHA * w +
                                (1.0 - GAME_HETERO_RATE_ALPHA) * e->gpu_solo_ns);
    } else if (c_items > 0u && g_items == 0u && c_ns > 0ull) {
        double w = (double)c_ns;
        e->cpu_solo_ns = (e->cpu_solo_ns <= 0.0 || probe_kind == 2)
                             ? w
                             : (GAME_HETERO_RATE_ALPHA * w +
                                (1.0 - GAME_HETERO_RATE_ALPHA) * e->cpu_solo_ns);
    }
    if (e->gpu_rate > 0.0 && e->cpu_rate > 0.0) {
        double opt = e->gpu_rate / (e->gpu_rate + e->cpu_rate);
        if (opt < GAME_HETERO_MIN_FRAC) opt = GAME_HETERO_MIN_FRAC;
        if (opt > GAME_HETERO_MAX_FRAC) opt = GAME_HETERO_MAX_FRAC;
        if (e->calls <= 4u || snapped ||
            fabs(opt - e->gpu_frac) > GAME_HETERO_HYSTERESIS) {
            e->gpu_frac = opt;
        }
        if (e->calls >= 4u) {
            int dec = 0;
            uint32_t tot = g_items + c_items;
            double actual_f = tot > 0u ? ((double)g_items / (double)tot) : 1.0;
            int coarse_quant =
                (g_items > 0u && c_items > 0u && e->gpu_frac >= 0.50 &&
                 fabs(actual_f - e->gpu_frac) > 0.10);
            int gpu_wins =
                ((e->gpu_frac >= 0.85 || coarse_quant) &&
                 e->gpu_solo_ns > 0.0 && e->split_ns > 0.0 &&
                 e->gpu_solo_ns <= e->split_ns * 0.96);
            int cpu_wins =
                (e->gpu_frac <= 0.25 && e->cpu_solo_ns > 0.0 &&
                 e->split_ns > 0.0 && e->cpu_solo_ns <= e->split_ns * 0.95 &&
                 (e->gpu_solo_ns <= 0.0 ||
                  e->cpu_solo_ns <= e->gpu_solo_ns * 0.95));
            if (gpu_wins) {
                dec = 1;
            } else if (cpu_wins) {
                dec = 2;
            } else {
                double t_gpu = (double)tot / e->gpu_rate;
                double t_cpu = (double)tot / e->cpu_rate;
                double t_spl = (double)tot / (e->gpu_rate + e->cpu_rate);
                if (t_gpu <= t_spl * 1.015 && e->gpu_frac > 0.93) dec = 1;
                else if (t_cpu <= t_spl * 1.015 && e->gpu_frac < 0.12) dec = 2;
            }
            e->alone_mode = dec;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

// ---------------------------------------------------------------------------
// Context Lifecycle & Common Encoder Helpers
// ---------------------------------------------------------------------------

bm_status bm_gpu_game_create(void *device, void *queue, bm_game_mode mode,
                             bm_gpu_game **out, char *message,
                             size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "Invalid bm_game_mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLDevice> dev =
            device ? (__bridge id<MTLDevice>)device : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "No Metal device available");
            return BM_ERR_METAL;
        }
        id<MTLCommandQueue> q = queue ? (__bridge id<MTLCommandQueue>)queue
                                      : [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "Failed to create Metal command queue");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size, "Metal queue device mismatch");
            return BM_ERR_ARG;
        }

        bm_gpu_game *ctx = (bm_gpu_game *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "Out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->dev = dev;
        ctx->queue = q;
        ctx->mode = mode;
        pthread_mutex_init(&ctx->pool_lock, NULL);
        pthread_mutex_init(&ctx->cal_lock, NULL);
        ctx->pool = [NSMutableArray new];
        ctx->split_override = 0.0f;
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_GAME_CPU && mode != BM_GAME_AUTO &&
        lazy_cache_build(ctx, message, message_size) == nil) {
        bm_gpu_game_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        set_msg(message, message_size, "ok");
        return BM_OK;
    }
}

void bm_gpu_game_free(bm_gpu_game *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->pool_lock);
        for (BmGameScratchSlot *s in ctx->pool) {
            wait_shared_event(s->ev, s->ev_val);
        }
        [ctx->pool removeAllObjects];
        ctx->pool = nil;
        pthread_mutex_unlock(&ctx->pool_lock);
        pthread_mutex_destroy(&ctx->pool_lock);
        pthread_mutex_destroy(&ctx->cal_lock);
        // The cache is owned by the device-keyed table, not by this
        // context, so clearing the field must not release it.
        __atomic_store_n((void **)(void *)&ctx->cache, NULL, __ATOMIC_RELEASE);
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_game_set_split(bm_gpu_game *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static void enc_zero_buf(id<MTLComputeCommandEncoder> enc, BmGamePsoCache *cache,
                         id<MTLBuffer> buf, size_t off, uint32_t n_u32)
{
    [enc setComputePipelineState:cache->pso[PSO_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n_u32 length:sizeof n_u32 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_u32, 256u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_reduce_and_summary(id<MTLComputeCommandEncoder> enc,
                                   BmGamePsoCache *cache,
                                   id<MTLBuffer> met_buf, id<MTLBuffer> st_buf,
                                   bm_game_buf summary, uint32_t cnt,
                                   uint32_t rms_denom, int need_met)
{
    if (need_met) {
        uint32_t rmeta[4] = {cnt, 1u, 0u, 0u};
        [enc setComputePipelineState:cache->pso[PSO_REDUCE_BATCH_MET]];
        [enc setBuffer:met_buf offset:0 atIndex:0];
        [enc setBuffer:st_buf offset:0 atIndex:1];
        [enc setBytes:rmeta length:sizeof rmeta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }
    if (summary.buf != NULL) {
        uint32_t meta[2] = {cnt, rms_denom};
        [enc setComputePipelineState:cache->pso[PSO_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)summary.buf
                offset:summary.off
               atIndex:1];
        [enc setBytes:meta length:sizeof meta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }
}

// ===========================================================================
// PILLAR 1: Batched Zero-Sum Matrix Game (GPU / CPU / HETERO / AUTO)
// ===========================================================================

static bm_status validate_zerosum_bufs(id<MTLDevice> dev, bm_game_buf a_in,
                                       bm_game_buf x_out, bm_game_buf y_out,
                                       bm_game_buf diag_out,
                                       bm_game_buf summary,
                                       const bm_game_zerosum_params *params,
                                       int *any_priv_out)
{
    bm_status st = bm_game_zerosum_params_check(params);
    if (st != BM_OK) return st;
    const size_t ng = params->n_games, m = params->m, n = params->n;
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_in.buf;
    id<MTLBuffer> bx = (__bridge id<MTLBuffer>)x_out.buf;
    id<MTLBuffer> by = (__bridge id<MTLBuffer>)y_out.buf;
    id<MTLBuffer> bd = (__bridge id<MTLBuffer>)diag_out.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, ba, a_in.off, ng * m * n * 4u) ||
        !check_range(dev, bx, x_out.off, ng * m * 4u) ||
        !check_range(dev, by, y_out.off, ng * n * 4u)) {
        return BM_ERR_ARG;
    }
    if (bd != nil &&
        !check_range(dev, bd, diag_out.off, ng * BM_GAME_DIAG_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (bs != nil && !check_range(dev, bs, summary.off, GAME_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    game_mtl_range ins[1] = {{ba, a_in.off, ng * m * n * 4u}};
    game_mtl_range outs[4] = {
        {bx, x_out.off, ng * m * 4u},
        {by, y_out.off, ng * n * 4u},
        {bd, diag_out.off, bd ? ng * BM_GAME_DIAG_STRIDE * 4u : 0u},
        {bs, summary.off, bs ? GAME_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(ba) || is_private_buf(bx) ||
                        is_private_buf(by) || is_private_buf(bd) ||
                        is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status zerosum_encode_core(
    bm_gpu_game *ctx, id<MTLCommandBuffer> cb, BmGameScratchSlot *slot,
    bm_game_buf a_in, bm_game_buf x_out, bm_game_buf y_out,
    bm_game_buf diag_out, bm_game_buf summary,
    const bm_game_zerosum_params *params, uint32_t g0, uint32_t g1,
    int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmGamePsoCache *cache = lazy_cache_get(ctx);
    const uint32_t cnt = g1 - g0, m = params->m, n = params->n;
    const uint32_t max_d = m > n ? m : n;
    int pso_idx =
        (max_d <= 16u) ? PSO_ZS_SG16 : ((max_d <= 32u) ? PSO_ZS_SG32 : PSO_ZS_TG64);
    uint32_t tg_w = (max_d <= 32u) ? 32u : 64u;
    if (!pso_fits_sg32(cache->pso[pso_idx], tg_w) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    size_t needs[1] = {need_met ? (size_t)cnt * 5u * 4u : 64u};
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 1u);
    if (sc_st != BM_OK) return sc_st;

    ZsP zp;
    memset(&zp, 0, sizeof zp);
    zp.g0 = g0;
    zp.g1 = g1;
    zp.m = m;
    zp.n = n;
    zp.n_iters = params->n_iters;
    zp.algo = params->algo;
    zp.flags = params->flags;
    zp.mask = (diag_out.buf ? 1u : 0u) | (need_met ? 2u : 0u);
    zp.eta = params->step_size == 0.0f ? 0.5f : params->step_size;
    zp.tol = params->tol;

    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_in.buf;
    id<MTLBuffer> bx = (__bridge id<MTLBuffer>)x_out.buf;
    id<MTLBuffer> by = (__bridge id<MTLBuffer>)y_out.buf;
    id<MTLBuffer> bd = diag_out.buf ? (__bridge id<MTLBuffer>)diag_out.buf : bx;
    size_t bd_o = diag_out.buf ? diag_out.off : x_out.off;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, slot->st_buf, 0u,
                 (uint32_t)(sizeof(GameStatHost) / 4u));
    [enc setComputePipelineState:cache->pso[pso_idx]];
    [enc setBuffer:ba offset:a_in.off atIndex:0];
    [enc setBuffer:bx offset:x_out.off atIndex:1];
    [enc setBuffer:by offset:y_out.off atIndex:2];
    [enc setBuffer:bd offset:bd_o atIndex:3];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:4];
    [enc setBuffer:slot->st_buf offset:0 atIndex:5];
    [enc setBytes:&zp length:sizeof zp atIndex:6];
    uint32_t n_tg = (pso_idx == PSO_ZS_SG16) ? div_up(cnt, 2u) : cnt;
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_w, 1u, 1u)];
    enc_reduce_and_summary(enc, cache, slot->bufs[0], slot->st_buf, summary,
                           cnt, cnt * (m + n), need_met);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_game_zerosum_f32_encode(bm_gpu_game *ctx, void *cb_ptr,
                                         bm_game_buf a_in, bm_game_buf x_out,
                                         bm_game_buf y_out,
                                         bm_game_buf diag_out,
                                         bm_game_buf summary,
                                         const bm_game_zerosum_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_zerosum_bufs(ctx->dev, a_in, x_out, y_out,
                                             diag_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmGameScratchSlot *slot =
            pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = zerosum_encode_core(ctx, cb, slot, a_in, x_out, y_out, diag_out,
                                 summary, params, 0u, params->n_games,
                                 summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_game_zerosum_f32(bm_gpu_game *ctx, bm_game_buf a_in,
                                  bm_game_buf x_out, bm_game_buf y_out,
                                  bm_game_buf diag_out,
                                  const bm_game_zerosum_params *params,
                                  bm_game_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_game_buf no_sum = {NULL, 0u};
        bm_status st = validate_zerosum_bufs(ctx->dev, a_in, x_out, y_out,
                                             diag_out, no_sum, params,
                                             &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_GAME_CPU || ctx->mode == BM_GAME_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t ng = params->n_games, m = params->m, n = params->n;
        bm_game_mode eff = ctx->mode;
        if (eff == BM_GAME_AUTO) {
            if (any_priv) eff = BM_GAME_GPU;
            else if ((uint64_t)ng * m * n * params->n_iters < 524288ull) {
                eff = BM_GAME_CPU;
            } else {
                eff = BM_GAME_HETERO;
            }
        }
        if (eff == BM_GAME_CPU) {
            return bm_cpu_game_zerosum_f32(
                shared_f32_ro(a_in), shared_f32_rw(x_out), shared_f32_rw(y_out),
                shared_f32_rw(diag_out), params, info);
        }

        uint32_t split = ng;
        int probe = 0;
        uint64_t hkey = game_hetero_key(1u, ng, (m << 8) | n,
                                        params->n_iters | (params->algo << 16));
        if (eff == BM_GAME_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_game_zerosum_f32(
                    shared_f32_ro(a_in), shared_f32_rw(x_out),
                    shared_f32_rw(y_out), shared_f32_rw(diag_out), params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, hkey, probe, 0u, 0ull, ng, c1 - c0, 0);
                }
                return st;
            } else if (frac < 1.0) {
                game_out_stride ostrs[3] = {
                    {x_out, (uint64_t)m * 4ull},
                    {y_out, (uint64_t)n * 4ull},
                    {diag_out, diag_out.buf ? 16ull : 0ull},
                };
                uint32_t s = choose_aligned_split_multi(ng, frac, ostrs, 3u);
                if (s > 0u && s < ng) split = s;
            }
        }

        BmGameScratchSlot *slot =
            pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb =
            [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return BM_ERR_METAL;
        }
        st = zerosum_encode_core(ctx, cb, slot, a_in, x_out, y_out, diag_out,
                                 no_sum, params, 0u, split, info != NULL);
        if (st != BM_OK) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return st;
        }
        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0_t = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_it = 0u;
        uint64_t c_ns = 0ull;
        if (split < ng) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_game_cpu_zerosum_range(
                shared_f32_ro(a_in), shared_f32_rw(x_out), shared_f32_rw(y_out),
                shared_f32_rw(diag_out), params, split, ng,
                info ? &c_tot : NULL, info ? &c_aux : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL,
                info ? &c_it : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done =
            (split < ng && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0_t;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(
                      ((GameStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_GAME_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, ng - split, c_ns,
                              gpu_done);
            }
            if (info != NULL) {
                GameStatHost *hs = (GameStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = ng - split;
                info->iters_used =
                    hs->max_iters > c_it ? hs->max_iters : c_it;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value =
                    (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc,
                                                 c_ss, (size_t)ng * (m + n));
                info->output_peak =
                    (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 2: Batched Extensive-Form CFR+ / DCFR (GPU / CPU / HETERO / AUTO)
// ===========================================================================

static bm_status validate_cfr_bufs(
    id<MTLDevice> dev, bm_game_buf node_meta_in, bm_game_buf edge_child_in,
    bm_game_buf edge_prob_in, bm_game_buf level_off_in,
    bm_game_buf infoset_meta_in, bm_game_buf payoffs_in, bm_game_buf strat_out,
    bm_game_buf diag_out, bm_game_buf summary, const bm_game_cfr_params *params,
    int *any_priv_out)
{
    bm_status st = bm_game_cfr_params_check(params);
    if (st != BM_OK) return st;
    const size_t ng = params->n_games, nn = params->n_nodes;
    const size_t ne = params->n_edges, nl = params->n_levels;
    const size_t ni = params->n_infosets, ta = params->total_actions;
    id<MTLBuffer> b_nm = (__bridge id<MTLBuffer>)node_meta_in.buf;
    id<MTLBuffer> b_ec = (__bridge id<MTLBuffer>)edge_child_in.buf;
    id<MTLBuffer> b_ep = (__bridge id<MTLBuffer>)edge_prob_in.buf;
    id<MTLBuffer> b_lo = (__bridge id<MTLBuffer>)level_off_in.buf;
    id<MTLBuffer> b_im = (__bridge id<MTLBuffer>)infoset_meta_in.buf;
    id<MTLBuffer> b_py = (__bridge id<MTLBuffer>)payoffs_in.buf;
    id<MTLBuffer> b_so = (__bridge id<MTLBuffer>)strat_out.buf;
    id<MTLBuffer> b_dg = (__bridge id<MTLBuffer>)diag_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_nm, node_meta_in.off,
                     nn * BM_GAME_CFR_NODE_META_STRIDE * 4u) ||
        !check_range(dev, b_ec, edge_child_in.off, ne * 4u) ||
        !check_range(dev, b_ep, edge_prob_in.off, ne * 4u) ||
        !check_range(dev, b_lo, level_off_in.off, (nl + 1u) * 4u) ||
        !check_range(dev, b_im, infoset_meta_in.off,
                     ni * BM_GAME_CFR_INFO_META_STRIDE * 4u) ||
        !check_range(dev, b_py, payoffs_in.off, ng * nn * 4u) ||
        !check_range(dev, b_so, strat_out.off, ng * ta * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_dg != nil &&
        !check_range(dev, b_dg, diag_out.off, ng * BM_GAME_DIAG_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, GAME_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    game_mtl_range ins[6] = {
        {b_nm, node_meta_in.off, nn * BM_GAME_CFR_NODE_META_STRIDE * 4u},
        {b_ec, edge_child_in.off, ne * 4u},
        {b_ep, edge_prob_in.off, ne * 4u},
        {b_lo, level_off_in.off, (nl + 1u) * 4u},
        {b_im, infoset_meta_in.off, ni * BM_GAME_CFR_INFO_META_STRIDE * 4u},
        {b_py, payoffs_in.off, ng * nn * 4u},
    };
    game_mtl_range outs[3] = {
        {b_so, strat_out.off, ng * ta * 4u},
        {b_dg, diag_out.off, b_dg ? ng * BM_GAME_DIAG_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? GAME_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 6u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_nm) || is_private_buf(b_ec) ||
                        is_private_buf(b_ep) || is_private_buf(b_lo) ||
                        is_private_buf(b_im) || is_private_buf(b_py) ||
                        is_private_buf(b_so) || is_private_buf(b_dg) ||
                        is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status cfr_encode_core(
    bm_gpu_game *ctx, id<MTLCommandBuffer> cb, BmGameScratchSlot *slot,
    bm_game_buf node_meta_in, bm_game_buf edge_child_in,
    bm_game_buf edge_prob_in, bm_game_buf level_off_in,
    bm_game_buf infoset_meta_in, bm_game_buf payoffs_in, bm_game_buf strat_out,
    bm_game_buf diag_out, bm_game_buf summary, const bm_game_cfr_params *params,
    uint32_t g0, uint32_t g1, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmGamePsoCache *cache = lazy_cache_get(ctx);
    const uint32_t cnt = g1 - g0;
    const int use_128 =
        (params->n_nodes <= 128u && params->total_actions <= 128u);
    const int pso_idx = use_128 ? PSO_CFR_SOLVE_128 : PSO_CFR_SOLVE_512;
    if (!pso_fits_sg32(cache->pso[PSO_CFR_PREP_TOPO], 1u) ||
        !pso_fits_sg32(cache->pso[pso_idx], 32u) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    size_t needs[2] = {
        need_met ? (size_t)cnt * 5u * 4u : 64u,
        sizeof(CfrTopoDev),
    };
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 2u);
    if (sc_st != BM_OK) return sc_st;

    CfrP cp;
    memset(&cp, 0, sizeof cp);
    cp.g0 = g0;
    cp.g1 = g1;
    cp.n_nodes = params->n_nodes;
    cp.n_edges = params->n_edges;
    cp.n_levels = params->n_levels;
    cp.n_infosets = params->n_infosets;
    cp.total_actions = params->total_actions;
    cp.n_iters = params->n_iters;
    cp.algo = params->algo;
    cp.flags = params->flags;
    cp.mask = (diag_out.buf ? 1u : 0u) | (need_met ? 2u : 0u);
    cp.dcfr_alpha = params->dcfr_alpha;
    cp.dcfr_beta = params->dcfr_beta;
    cp.dcfr_gamma = params->dcfr_gamma;

    id<MTLBuffer> b_nm = (__bridge id<MTLBuffer>)node_meta_in.buf;
    id<MTLBuffer> b_ec = (__bridge id<MTLBuffer>)edge_child_in.buf;
    id<MTLBuffer> b_ep = (__bridge id<MTLBuffer>)edge_prob_in.buf;
    id<MTLBuffer> b_lo = (__bridge id<MTLBuffer>)level_off_in.buf;
    id<MTLBuffer> b_im = (__bridge id<MTLBuffer>)infoset_meta_in.buf;
    id<MTLBuffer> b_py = (__bridge id<MTLBuffer>)payoffs_in.buf;
    id<MTLBuffer> b_so = (__bridge id<MTLBuffer>)strat_out.buf;
    id<MTLBuffer> b_dg =
        diag_out.buf ? (__bridge id<MTLBuffer>)diag_out.buf : b_so;
    size_t dg_o = diag_out.buf ? diag_out.off : strat_out.off;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, slot->st_buf, 0u,
                 (uint32_t)(sizeof(GameStatHost) / 4u));

    [enc setComputePipelineState:cache->pso[PSO_CFR_PREP_TOPO]];
    [enc setBuffer:b_nm offset:node_meta_in.off atIndex:0];
    [enc setBuffer:b_ec offset:edge_child_in.off atIndex:1];
    [enc setBuffer:b_ep offset:edge_prob_in.off atIndex:2];
    [enc setBuffer:b_lo offset:level_off_in.off atIndex:3];
    [enc setBuffer:b_im offset:infoset_meta_in.off atIndex:4];
    [enc setBuffer:slot->bufs[1] offset:0 atIndex:5];
    [enc setBuffer:slot->st_buf offset:0 atIndex:6];
    [enc setBytes:&cp length:sizeof cp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];

    [enc setComputePipelineState:cache->pso[pso_idx]];
    [enc setBuffer:b_nm offset:node_meta_in.off atIndex:0];
    [enc setBuffer:b_ec offset:edge_child_in.off atIndex:1];
    [enc setBuffer:b_ep offset:edge_prob_in.off atIndex:2];
    [enc setBuffer:b_lo offset:level_off_in.off atIndex:3];
    [enc setBuffer:b_im offset:infoset_meta_in.off atIndex:4];
    [enc setBuffer:b_py offset:payoffs_in.off atIndex:5];
    [enc setBuffer:slot->bufs[1] offset:0 atIndex:6];
    [enc setBuffer:b_so offset:strat_out.off atIndex:7];
    [enc setBuffer:b_dg offset:dg_o atIndex:8];
    [enc setBuffer:slot->bufs[0] offset:0 atIndex:9];
    [enc setBuffer:slot->st_buf offset:0 atIndex:10];
    [enc setBytes:&cp length:sizeof cp atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    enc_reduce_and_summary(enc, cache, slot->bufs[0], slot->st_buf, summary,
                           cnt, cnt * params->total_actions, need_met);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_game_cfr_f32_encode(
    bm_gpu_game *ctx, void *cb_ptr, bm_game_buf node_meta_in,
    bm_game_buf edge_child_in, bm_game_buf edge_prob_in,
    bm_game_buf level_off_in, bm_game_buf infoset_meta_in,
    bm_game_buf payoffs_in, bm_game_buf strat_out, bm_game_buf diag_out,
    bm_game_buf summary, const bm_game_cfr_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_cfr_bufs(
            ctx->dev, node_meta_in, edge_child_in, edge_prob_in, level_off_in,
            infoset_meta_in, payoffs_in, strat_out, diag_out, summary, params,
            NULL);
        if (st != BM_OK) return st;
        BmGameScratchSlot *slot =
            pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = cfr_encode_core(ctx, cb, slot, node_meta_in, edge_child_in,
                             edge_prob_in, level_off_in, infoset_meta_in,
                             payoffs_in, strat_out, diag_out, summary, params,
                             0u, params->n_games, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_game_cfr_f32(bm_gpu_game *ctx, bm_game_buf node_meta_in,
                              bm_game_buf edge_child_in,
                              bm_game_buf edge_prob_in,
                              bm_game_buf level_off_in,
                              bm_game_buf infoset_meta_in,
                              bm_game_buf payoffs_in, bm_game_buf strat_out,
                              bm_game_buf diag_out,
                              const bm_game_cfr_params *params,
                              bm_game_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_game_buf no_sum = {NULL, 0u};
        bm_status st = validate_cfr_bufs(
            ctx->dev, node_meta_in, edge_child_in, edge_prob_in, level_off_in,
            infoset_meta_in, payoffs_in, strat_out, diag_out, no_sum, params,
            &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_GAME_CPU || ctx->mode == BM_GAME_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t ng = params->n_games, ta = params->total_actions;
        bm_game_mode eff = ctx->mode;
        if (eff == BM_GAME_AUTO) {
            if (any_priv) eff = BM_GAME_GPU;
            else if ((uint64_t)ng * params->n_nodes * params->n_iters <
                     262144ull) {
                eff = BM_GAME_CPU;
            } else {
                eff = BM_GAME_HETERO;
            }
        }
        if (eff == BM_GAME_CPU) {
            return bm_cpu_game_cfr_f32(
                shared_u32_ro(node_meta_in), shared_u32_ro(edge_child_in),
                shared_f32_ro(edge_prob_in), shared_u32_ro(level_off_in),
                shared_u32_ro(infoset_meta_in), shared_f32_ro(payoffs_in),
                shared_f32_rw(strat_out), shared_f32_rw(diag_out), params, info);
        }

        uint32_t split = ng;
        int probe = 0;
        uint64_t hkey =
            game_hetero_key(2u, ng, params->n_nodes,
                            params->n_iters | (params->algo << 16));
        if (eff == BM_GAME_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_game_cfr_f32(
                    shared_u32_ro(node_meta_in), shared_u32_ro(edge_child_in),
                    shared_f32_ro(edge_prob_in), shared_u32_ro(level_off_in),
                    shared_u32_ro(infoset_meta_in), shared_f32_ro(payoffs_in),
                    shared_f32_rw(strat_out), shared_f32_rw(diag_out), params,
                    info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, hkey, probe, 0u, 0ull, ng, c1 - c0, 0);
                }
                return st;
            } else if (frac < 1.0) {
                game_out_stride ostrs[2] = {
                    {strat_out, (uint64_t)ta * 4ull},
                    {diag_out, diag_out.buf ? 16ull : 0ull},
                };
                uint32_t s = choose_aligned_split_multi(ng, frac, ostrs, 2u);
                if (s > 0u && s < ng) split = s;
            }
        }

        BmGameScratchSlot *slot =
            pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb =
            [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return BM_ERR_METAL;
        }
        st = cfr_encode_core(ctx, cb, slot, node_meta_in, edge_child_in,
                             edge_prob_in, level_off_in, infoset_meta_in,
                             payoffs_in, strat_out, diag_out, no_sum, params,
                             0u, split, info != NULL);
        if (st != BM_OK) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return st;
        }
        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0_t = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_ns = 0ull;
        if (split < ng) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_game_cpu_cfr_range(
                shared_u32_ro(node_meta_in), shared_u32_ro(edge_child_in),
                shared_f32_ro(edge_prob_in), shared_u32_ro(level_off_in),
                shared_u32_ro(infoset_meta_in), shared_f32_ro(payoffs_in),
                shared_f32_rw(strat_out), shared_f32_rw(diag_out), params,
                split, ng, info ? &c_tot : NULL, info ? &c_aux : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done =
            (split < ng && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0_t;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(
                      ((GameStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_GAME_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, ng - split, c_ns,
                              gpu_done);
            }
            if (info != NULL) {
                GameStatHost *hs = (GameStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = ng - split;
                info->iters_used = params->n_iters;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value =
                    (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc,
                                                 c_ss, (size_t)ng * ta);
                info->output_peak =
                    (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 3: Batched General-Sum Bimatrix Logit QRE (GPU / CPU / HETERO / AUTO)
// ===========================================================================

static bm_status validate_qre_bufs(id<MTLDevice> dev, bm_game_buf a_in,
                                   bm_game_buf b_in, bm_game_buf x_out,
                                   bm_game_buf y_out, bm_game_buf diag_out,
                                   bm_game_buf summary,
                                   const bm_game_qre_params *params,
                                   int *any_priv_out)
{
    bm_status st = bm_game_qre_params_check(params);
    if (st != BM_OK) return st;
    const size_t ng = params->n_games, m = params->m, n = params->n;
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_in.buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_in.buf;
    id<MTLBuffer> bx = (__bridge id<MTLBuffer>)x_out.buf;
    id<MTLBuffer> by = (__bridge id<MTLBuffer>)y_out.buf;
    id<MTLBuffer> bd = (__bridge id<MTLBuffer>)diag_out.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, ba, a_in.off, ng * m * n * 4u) ||
        !check_range(dev, bb, b_in.off, ng * m * n * 4u) ||
        !check_range(dev, bx, x_out.off, ng * m * 4u) ||
        !check_range(dev, by, y_out.off, ng * n * 4u)) {
        return BM_ERR_ARG;
    }
    if (bd != nil &&
        !check_range(dev, bd, diag_out.off, ng * BM_GAME_DIAG_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (bs != nil && !check_range(dev, bs, summary.off, GAME_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    game_mtl_range ins[2] = {
        {ba, a_in.off, ng * m * n * 4u},
        {bb, b_in.off, ng * m * n * 4u},
    };
    game_mtl_range outs[4] = {
        {bx, x_out.off, ng * m * 4u},
        {by, y_out.off, ng * n * 4u},
        {bd, diag_out.off, bd ? ng * BM_GAME_DIAG_STRIDE * 4u : 0u},
        {bs, summary.off, bs ? GAME_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(ba) || is_private_buf(bb) ||
                        is_private_buf(bx) || is_private_buf(by) ||
                        is_private_buf(bd) || is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status qre_encode_core(
    bm_gpu_game *ctx, id<MTLCommandBuffer> cb, BmGameScratchSlot *slot,
    bm_game_buf a_in, bm_game_buf b_in, bm_game_buf x_out, bm_game_buf y_out,
    bm_game_buf diag_out, bm_game_buf summary, const bm_game_qre_params *params,
    uint32_t g0, uint32_t g1, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmGamePsoCache *cache = lazy_cache_get(ctx);
    const uint32_t cnt = g1 - g0, m = params->m, n = params->n;
    const int use_sg16 = (m <= 16u && n <= 16u);
    const int use_sg32 = (m <= 32u && n <= 32u);
    const int pso_idx =
        use_sg16 ? PSO_QRE_SG16 : (use_sg32 ? PSO_QRE_SG32 : PSO_QRE_TG64);
    const uint32_t tg_w = use_sg32 ? 32u : 64u;
    if (!pso_fits_sg32(cache->pso[pso_idx], tg_w) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    uint32_t kdim = m < n ? m : n;
    size_t sc_bytes =
        use_sg32 ? 64u
                 : (size_t)cnt * ((size_t)m * n * 2u + (size_t)kdim * kdim) * 4u;
    size_t needs[2] = {need_met ? (size_t)cnt * 5u * 4u : 64u, sc_bytes};
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 2u);
    if (sc_st != BM_OK) return sc_st;

    QreP qp;
    memset(&qp, 0, sizeof qp);
    qp.g0 = g0;
    qp.g1 = g1;
    qp.m = m;
    qp.n = n;
    qp.n_steps = params->n_steps;
    qp.max_newton = params->max_newton;
    qp.flags = params->flags;
    qp.mask = (diag_out.buf ? 1u : 0u) | (need_met ? 2u : 0u);
    qp.lambda_max = params->lambda_max;
    qp.tol = params->tol;
    qp.damping = params->damping;

    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_in.buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_in.buf;
    id<MTLBuffer> bx = (__bridge id<MTLBuffer>)x_out.buf;
    id<MTLBuffer> by = (__bridge id<MTLBuffer>)y_out.buf;
    id<MTLBuffer> bd = diag_out.buf ? (__bridge id<MTLBuffer>)diag_out.buf : bx;
    size_t bd_o = diag_out.buf ? diag_out.off : x_out.off;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, slot->st_buf, 0u,
                 (uint32_t)(sizeof(GameStatHost) / 4u));
    [enc setComputePipelineState:cache->pso[pso_idx]];
    [enc setBuffer:ba offset:a_in.off atIndex:0];
    [enc setBuffer:bb offset:b_in.off atIndex:1];
    [enc setBuffer:bx offset:x_out.off atIndex:2];
    [enc setBuffer:by offset:y_out.off atIndex:3];
    [enc setBuffer:bd offset:bd_o atIndex:4];
    if (use_sg32) {
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:5];
        [enc setBuffer:slot->st_buf offset:0 atIndex:6];
        [enc setBytes:&qp length:sizeof qp atIndex:7];
    } else {
        [enc setBuffer:slot->bufs[1] offset:0 atIndex:5];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:6];
        [enc setBuffer:slot->st_buf offset:0 atIndex:7];
        [enc setBytes:&qp length:sizeof qp atIndex:8];
    }
    [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_w, 1u, 1u)];
    enc_reduce_and_summary(enc, cache, slot->bufs[0], slot->st_buf, summary,
                           cnt, cnt * (m + n), need_met);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_game_qre_f32_encode(bm_gpu_game *ctx, void *cb_ptr,
                                     bm_game_buf a_in, bm_game_buf b_in,
                                     bm_game_buf x_out, bm_game_buf y_out,
                                     bm_game_buf diag_out, bm_game_buf summary,
                                     const bm_game_qre_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_qre_bufs(ctx->dev, a_in, b_in, x_out, y_out,
                                         diag_out, summary, params, NULL);
        if (st != BM_OK) return st;
        BmGameScratchSlot *slot =
            pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = qre_encode_core(ctx, cb, slot, a_in, b_in, x_out, y_out, diag_out,
                             summary, params, 0u, params->n_games,
                             summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_game_qre_f32(bm_gpu_game *ctx, bm_game_buf a_in,
                              bm_game_buf b_in, bm_game_buf x_out,
                              bm_game_buf y_out, bm_game_buf diag_out,
                              const bm_game_qre_params *params,
                              bm_game_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_game_buf no_sum = {NULL, 0u};
        bm_status st = validate_qre_bufs(ctx->dev, a_in, b_in, x_out, y_out,
                                         diag_out, no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_GAME_CPU || ctx->mode == BM_GAME_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t ng = params->n_games, m = params->m, n = params->n;
        bm_game_mode eff = ctx->mode;
        if (eff == BM_GAME_AUTO) {
            if (any_priv) eff = BM_GAME_GPU;
            else if ((uint64_t)ng * m * n * params->n_steps < 131072ull) {
                eff = BM_GAME_CPU;
            } else {
                eff = BM_GAME_HETERO;
            }
        }
        if (eff == BM_GAME_CPU) {
            return bm_cpu_game_qre_f32(
                shared_f32_ro(a_in), shared_f32_ro(b_in), shared_f32_rw(x_out),
                shared_f32_rw(y_out), shared_f32_rw(diag_out), params, info);
        }

        uint32_t split = ng;
        int probe = 0;
        uint64_t hkey =
            game_hetero_key(3u, ng, (m << 8) | n, params->n_steps);
        if (eff == BM_GAME_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_game_qre_f32(
                    shared_f32_ro(a_in), shared_f32_ro(b_in),
                    shared_f32_rw(x_out), shared_f32_rw(y_out),
                    shared_f32_rw(diag_out), params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, hkey, probe, 0u, 0ull, ng, c1 - c0, 0);
                }
                return st;
            } else if (frac < 1.0) {
                game_out_stride ostrs[3] = {
                    {x_out, (uint64_t)m * 4ull},
                    {y_out, (uint64_t)n * 4ull},
                    {diag_out, diag_out.buf ? 16ull : 0ull},
                };
                uint32_t s = choose_aligned_split_multi(ng, frac, ostrs, 3u);
                if (s > 0u && s < ng) split = s;
            }
        }

        BmGameScratchSlot *slot =
            pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb =
            [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return BM_ERR_METAL;
        }
        st = qre_encode_core(ctx, cb, slot, a_in, b_in, x_out, y_out, diag_out,
                             no_sum, params, 0u, split, info != NULL);
        if (st != BM_OK) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return st;
        }
        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0_t = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_it = 0u;
        uint64_t c_ns = 0ull;
        if (split < ng) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_game_cpu_qre_range(
                shared_f32_ro(a_in), shared_f32_ro(b_in), shared_f32_rw(x_out),
                shared_f32_rw(y_out), shared_f32_rw(diag_out), params, split,
                ng, info ? &c_tot : NULL, info ? &c_aux : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL,
                info ? &c_it : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done =
            (split < ng && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0_t;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(
                      ((GameStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_GAME_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, ng - split, c_ns,
                              gpu_done);
            }
            if (info != NULL) {
                GameStatHost *hs = (GameStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = ng - split;
                info->iters_used =
                    hs->max_iters > c_it ? hs->max_iters : c_it;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value =
                    (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc,
                                                 c_ss, (size_t)ng * (m + n));
                info->output_peak =
                    (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 4: Batched Correlated Equilibrium (GPU / CPU / HETERO / AUTO)
// ===========================================================================

static bm_status validate_ce_bufs(id<MTLDevice> dev, bm_game_buf a_in,
                                  bm_game_buf b_in, bm_game_buf mu_out,
                                  bm_game_buf diag_out, bm_game_buf summary,
                                  const bm_game_ce_params *params,
                                  int *any_priv_out)
{
    bm_status st = bm_game_ce_params_check(params);
    if (st != BM_OK) return st;
    const size_t ng = params->n_games, m = params->m, n = params->n;
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_in.buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_in.buf;
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)mu_out.buf;
    id<MTLBuffer> bd = (__bridge id<MTLBuffer>)diag_out.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, ba, a_in.off, ng * m * n * 4u) ||
        !check_range(dev, bb, b_in.off, ng * m * n * 4u) ||
        !check_range(dev, bm, mu_out.off, ng * m * n * 4u)) {
        return BM_ERR_ARG;
    }
    if (bd != nil &&
        !check_range(dev, bd, diag_out.off, ng * BM_GAME_DIAG_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (bs != nil && !check_range(dev, bs, summary.off, GAME_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    game_mtl_range ins[2] = {
        {ba, a_in.off, ng * m * n * 4u},
        {bb, b_in.off, ng * m * n * 4u},
    };
    game_mtl_range outs[3] = {
        {bm, mu_out.off, ng * m * n * 4u},
        {bd, diag_out.off, bd ? ng * BM_GAME_DIAG_STRIDE * 4u : 0u},
        {bs, summary.off, bs ? GAME_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(ba) || is_private_buf(bb) ||
                        is_private_buf(bm) || is_private_buf(bd) ||
                        is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status ce_encode_core(bm_gpu_game *ctx, id<MTLCommandBuffer> cb,
                                BmGameScratchSlot *slot, bm_game_buf a_in,
                                bm_game_buf b_in, bm_game_buf mu_out,
                                bm_game_buf diag_out, bm_game_buf summary,
                                const bm_game_ce_params *params, uint32_t g0,
                                uint32_t g1, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmGamePsoCache *cache = lazy_cache_get(ctx);
    const uint32_t cnt = g1 - g0, m = params->m, n = params->n;
    const int use_16 = (params->algo == BM_GAME_CE_PDHG && m <= 16u && n <= 16u);
    const int use_24 = (params->algo == BM_GAME_CE_PDHG && m <= 24u && n <= 24u);
    const int pso_idx =
        use_16 ? PSO_CE_PDHG_16 : (use_24 ? PSO_CE_PDHG_24 : PSO_CE_GEN);
    const uint32_t tg_w = use_16 ? 32u : 64u;
    if (!pso_fits_sg32(cache->pso[pso_idx], tg_w) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    size_t per_g = (size_t)m * n * 5u + (size_t)m * m * 2u + (size_t)n * n * 2u;
    size_t sc_bytes = use_24 ? 64u : (size_t)cnt * per_g * 4u;
    size_t needs[2] = {need_met ? (size_t)cnt * 5u * 4u : 64u, sc_bytes};
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 2u);
    if (sc_st != BM_OK) return sc_st;

    CeP cp;
    memset(&cp, 0, sizeof cp);
    cp.g0 = g0;
    cp.g1 = g1;
    cp.m = m;
    cp.n = n;
    cp.n_iters = params->n_iters;
    cp.algo = params->algo;
    cp.flags = params->flags;
    cp.mask = (diag_out.buf ? 1u : 0u) | (need_met ? 2u : 0u);
    cp.welfare_weight = params->welfare_weight;
    cp.tol = params->tol;
    cp.step_scale = params->step_scale;

    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_in.buf;
    id<MTLBuffer> bb = (__bridge id<MTLBuffer>)b_in.buf;
    id<MTLBuffer> bm = (__bridge id<MTLBuffer>)mu_out.buf;
    id<MTLBuffer> bd = diag_out.buf ? (__bridge id<MTLBuffer>)diag_out.buf : bm;
    size_t bd_o = diag_out.buf ? diag_out.off : mu_out.off;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, slot->st_buf, 0u,
                 (uint32_t)(sizeof(GameStatHost) / 4u));
    [enc setComputePipelineState:cache->pso[pso_idx]];
    [enc setBuffer:ba offset:a_in.off atIndex:0];
    [enc setBuffer:bb offset:b_in.off atIndex:1];
    [enc setBuffer:bm offset:mu_out.off atIndex:2];
    [enc setBuffer:bd offset:bd_o atIndex:3];
    if (use_24) {
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:4];
        [enc setBuffer:slot->st_buf offset:0 atIndex:5];
        [enc setBytes:&cp length:sizeof cp atIndex:6];
    } else {
        [enc setBuffer:slot->bufs[1] offset:0 atIndex:4];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:5];
        [enc setBuffer:slot->st_buf offset:0 atIndex:6];
        [enc setBytes:&cp length:sizeof cp atIndex:7];
    }
    [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_w, 1u, 1u)];
    enc_reduce_and_summary(enc, cache, slot->bufs[0], slot->st_buf, summary,
                           cnt, cnt * m * n, need_met);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_game_ce_f32_encode(bm_gpu_game *ctx, void *cb_ptr,
                                    bm_game_buf a_in, bm_game_buf b_in,
                                    bm_game_buf mu_out, bm_game_buf diag_out,
                                    bm_game_buf summary,
                                    const bm_game_ce_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_ce_bufs(ctx->dev, a_in, b_in, mu_out, diag_out,
                                        summary, params, NULL);
        if (st != BM_OK) return st;
        BmGameScratchSlot *slot =
            pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = ce_encode_core(ctx, cb, slot, a_in, b_in, mu_out, diag_out,
                            summary, params, 0u, params->n_games,
                            summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_game_ce_f32(bm_gpu_game *ctx, bm_game_buf a_in,
                             bm_game_buf b_in, bm_game_buf mu_out,
                             bm_game_buf diag_out,
                             const bm_game_ce_params *params,
                             bm_game_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_game_buf no_sum = {NULL, 0u};
        bm_status st = validate_ce_bufs(ctx->dev, a_in, b_in, mu_out, diag_out,
                                        no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_GAME_CPU || ctx->mode == BM_GAME_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t ng = params->n_games, m = params->m, n = params->n;
        bm_game_mode eff = ctx->mode;
        if (eff == BM_GAME_AUTO) {
            if (any_priv) eff = BM_GAME_GPU;
            else if ((uint64_t)ng * m * n * params->n_iters < 262144ull) {
                eff = BM_GAME_CPU;
            } else {
                eff = BM_GAME_HETERO;
            }
        }
        if (eff == BM_GAME_CPU) {
            return bm_cpu_game_ce_f32(
                shared_f32_ro(a_in), shared_f32_ro(b_in), shared_f32_rw(mu_out),
                shared_f32_rw(diag_out), params, info);
        }

        uint32_t split = ng;
        int probe = 0;
        uint64_t hkey = game_hetero_key(4u, ng, (m << 8) | n,
                                        params->n_iters | (params->algo << 16));
        if (eff == BM_GAME_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_game_ce_f32(shared_f32_ro(a_in),
                                        shared_f32_ro(b_in),
                                        shared_f32_rw(mu_out),
                                        shared_f32_rw(diag_out), params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, hkey, probe, 0u, 0ull, ng, c1 - c0, 0);
                }
                return st;
            } else if (frac < 1.0) {
                game_out_stride ostrs[2] = {
                    {mu_out, (uint64_t)m * n * 4ull},
                    {diag_out, diag_out.buf ? 16ull : 0ull},
                };
                uint32_t s = choose_aligned_split_multi(ng, frac, ostrs, 2u);
                if (s > 0u && s < ng) split = s;
            }
        }

        BmGameScratchSlot *slot =
            pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb =
            [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return BM_ERR_METAL;
        }
        st = ce_encode_core(ctx, cb, slot, a_in, b_in, mu_out, diag_out, no_sum,
                            params, 0u, split, info != NULL);
        if (st != BM_OK) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return st;
        }
        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0_t = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint32_t c_it = 0u;
        uint64_t c_ns = 0ull;
        if (split < ng) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_game_cpu_ce_range(
                shared_f32_ro(a_in), shared_f32_ro(b_in), shared_f32_rw(mu_out),
                shared_f32_rw(diag_out), params, split, ng,
                info ? &c_tot : NULL, info ? &c_aux : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL,
                info ? &c_it : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done =
            (split < ng && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0_t;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(
                      ((GameStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_GAME_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, ng - split, c_ns,
                              gpu_done);
            }
            if (info != NULL) {
                GameStatHost *hs = (GameStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = ng - split;
                info->iters_used =
                    hs->max_iters > c_it ? hs->max_iters : c_it;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value =
                    (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc,
                                                 c_ss, (size_t)ng * m * n);
                info->output_peak =
                    (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 5: Batched Evolutionary Replicator-Mutator (GPU/CPU/HETERO/AUTO)
// ===========================================================================

static bm_status validate_rep_bufs(
    id<MTLDevice> dev, bm_game_buf a_in, bm_game_buf x0_in, bm_game_buf b_in,
    bm_game_buf y0_in, bm_game_buf q1_in, bm_game_buf q2_in, bm_game_buf x_out,
    bm_game_buf y_out, bm_game_buf diag_out, bm_game_buf summary,
    const bm_game_replicator_params *params, int *any_priv_out)
{
    bm_status st = bm_game_replicator_params_check(params);
    if (st != BM_OK) return st;
    const size_t ng = params->n_games, m = params->m, n = params->n;
    const int asym = (params->rep_mode == BM_GAME_REP_ASYMMETRIC);
    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_in.buf;
    id<MTLBuffer> bx0 = (__bridge id<MTLBuffer>)x0_in.buf;
    id<MTLBuffer> bb = asym ? (__bridge id<MTLBuffer>)b_in.buf : nil;
    id<MTLBuffer> by0 = asym ? (__bridge id<MTLBuffer>)y0_in.buf : nil;
    id<MTLBuffer> bq1 = (__bridge id<MTLBuffer>)q1_in.buf;
    id<MTLBuffer> bq2 = asym ? (__bridge id<MTLBuffer>)q2_in.buf : nil;
    id<MTLBuffer> bxo = (__bridge id<MTLBuffer>)x_out.buf;
    id<MTLBuffer> byo = asym ? (__bridge id<MTLBuffer>)y_out.buf : nil;
    id<MTLBuffer> bd = (__bridge id<MTLBuffer>)diag_out.buf;
    id<MTLBuffer> bs = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, ba, a_in.off, ng * m * n * 4u) ||
        !check_range(dev, bx0, x0_in.off, ng * m * 4u) ||
        !check_range(dev, bxo, x_out.off, ng * m * 4u)) {
        return BM_ERR_ARG;
    }
    if (asym && (!check_range(dev, bb, b_in.off, ng * m * n * 4u) ||
                 !check_range(dev, by0, y0_in.off, ng * n * 4u) ||
                 !check_range(dev, byo, y_out.off, ng * n * 4u))) {
        return BM_ERR_ARG;
    }
    if (bq1 != nil && !check_range(dev, bq1, q1_in.off, ng * m * m * 4u)) {
        return BM_ERR_ARG;
    }
    if (bq2 != nil && !check_range(dev, bq2, q2_in.off, ng * n * n * 4u)) {
        return BM_ERR_ARG;
    }
    if (bd != nil &&
        !check_range(dev, bd, diag_out.off, ng * BM_GAME_DIAG_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (bs != nil && !check_range(dev, bs, summary.off, GAME_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    game_mtl_range ins[6] = {
        {ba, a_in.off, ng * m * n * 4u},
        {bx0, x0_in.off, ng * m * 4u},
        {bb, b_in.off, asym ? ng * m * n * 4u : 0u},
        {by0, y0_in.off, asym ? ng * n * 4u : 0u},
        {bq1, q1_in.off, bq1 ? ng * m * m * 4u : 0u},
        {bq2, q2_in.off, bq2 ? ng * n * n * 4u : 0u},
    };
    game_mtl_range outs[4] = {
        {bxo, x_out.off, ng * m * 4u},
        {byo, y_out.off, asym ? ng * n * 4u : 0u},
        {bd, diag_out.off, bd ? ng * BM_GAME_DIAG_STRIDE * 4u : 0u},
        {bs, summary.off, bs ? GAME_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 6u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(ba) || is_private_buf(bx0) ||
                        is_private_buf(bb) || is_private_buf(by0) ||
                        is_private_buf(bq1) || is_private_buf(bq2) ||
                        is_private_buf(bxo) || is_private_buf(byo) ||
                        is_private_buf(bd) || is_private_buf(bs);
    }
    return BM_OK;
}

static bm_status rep_encode_core(
    bm_gpu_game *ctx, id<MTLCommandBuffer> cb, BmGameScratchSlot *slot,
    bm_game_buf a_in, bm_game_buf x0_in, bm_game_buf b_in, bm_game_buf y0_in,
    bm_game_buf q1_in, bm_game_buf q2_in, bm_game_buf x_out, bm_game_buf y_out,
    bm_game_buf diag_out, bm_game_buf summary,
    const bm_game_replicator_params *params, uint32_t g0, uint32_t g1,
    int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmGamePsoCache *cache = lazy_cache_get(ctx);
    const uint32_t cnt = g1 - g0, m = params->m, n = params->n;
    const int asym = (params->rep_mode == BM_GAME_REP_ASYMMETRIC);
    const int fast_sym = (!asym && q1_in.buf == NULL && m <= 32u);
    int pso_idx =
        fast_sym ? ((m <= 16u) ? PSO_REP_SYM_SG16 : PSO_REP_SYM_SG32) : PSO_REP_GEN;
    uint32_t tg_w = fast_sym ? 32u : 64u;
    if (!pso_fits_sg32(cache->pso[pso_idx], tg_w) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    size_t needs[1] = {need_met ? (size_t)cnt * 5u * 4u : 64u};
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 1u);
    if (sc_st != BM_OK) return sc_st;

    RepP rp;
    memset(&rp, 0, sizeof rp);
    rp.g0 = g0;
    rp.g1 = g1;
    rp.m = m;
    rp.n = n;
    rp.n_steps = params->n_steps;
    rp.rep_mode = params->rep_mode;
    rp.mask = (q1_in.buf ? 1u : 0u) | ((asym && q2_in.buf) ? 2u : 0u) |
              (diag_out.buf ? 4u : 0u) | (need_met ? 8u : 0u);
    rp.dt = params->dt;
    rp.mut_rate = params->mut_rate;

    id<MTLBuffer> ba = (__bridge id<MTLBuffer>)a_in.buf;
    id<MTLBuffer> bx0 = (__bridge id<MTLBuffer>)x0_in.buf;
    id<MTLBuffer> bxo = (__bridge id<MTLBuffer>)x_out.buf;
    id<MTLBuffer> bd = diag_out.buf ? (__bridge id<MTLBuffer>)diag_out.buf : bxo;
    size_t bd_o = diag_out.buf ? diag_out.off : x_out.off;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, slot->st_buf, 0u,
                 (uint32_t)(sizeof(GameStatHost) / 4u));
    [enc setComputePipelineState:cache->pso[pso_idx]];
    if (fast_sym) {
        [enc setBuffer:ba offset:a_in.off atIndex:0];
        [enc setBuffer:bx0 offset:x0_in.off atIndex:1];
        [enc setBuffer:bxo offset:x_out.off atIndex:2];
        [enc setBuffer:bd offset:bd_o atIndex:3];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:4];
        [enc setBuffer:slot->st_buf offset:0 atIndex:5];
        [enc setBytes:&rp length:sizeof rp atIndex:6];
        uint32_t n_tg = (pso_idx == PSO_REP_SYM_SG16) ? div_up(cnt, 2u) : cnt;
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    } else {
        id<MTLBuffer> bb = asym ? (__bridge id<MTLBuffer>)b_in.buf : ba;
        size_t bb_o = asym ? b_in.off : a_in.off;
        id<MTLBuffer> by0 = asym ? (__bridge id<MTLBuffer>)y0_in.buf : bx0;
        size_t by0_o = asym ? y0_in.off : x0_in.off;
        id<MTLBuffer> bq1 = q1_in.buf ? (__bridge id<MTLBuffer>)q1_in.buf : ba;
        size_t bq1_o = q1_in.buf ? q1_in.off : a_in.off;
        id<MTLBuffer> bq2 =
            (asym && q2_in.buf) ? (__bridge id<MTLBuffer>)q2_in.buf : ba;
        size_t bq2_o = (asym && q2_in.buf) ? q2_in.off : a_in.off;
        id<MTLBuffer> byo = asym ? (__bridge id<MTLBuffer>)y_out.buf : bxo;
        size_t byo_o = asym ? y_out.off : x_out.off;
        [enc setBuffer:ba offset:a_in.off atIndex:0];
        [enc setBuffer:bx0 offset:x0_in.off atIndex:1];
        [enc setBuffer:bb offset:bb_o atIndex:2];
        [enc setBuffer:by0 offset:by0_o atIndex:3];
        [enc setBuffer:bq1 offset:bq1_o atIndex:4];
        [enc setBuffer:bq2 offset:bq2_o atIndex:5];
        [enc setBuffer:bxo offset:x_out.off atIndex:6];
        [enc setBuffer:byo offset:byo_o atIndex:7];
        [enc setBuffer:bd offset:bd_o atIndex:8];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:9];
        [enc setBuffer:slot->st_buf offset:0 atIndex:10];
        [enc setBytes:&rp length:sizeof rp atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }
    enc_reduce_and_summary(enc, cache, slot->bufs[0], slot->st_buf, summary,
                           cnt, cnt * (asym ? (m + n) : m), need_met);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_game_replicator_f32_encode(
    bm_gpu_game *ctx, void *cb_ptr, bm_game_buf a_in, bm_game_buf x0_in,
    bm_game_buf b_in, bm_game_buf y0_in, bm_game_buf q1_in, bm_game_buf q2_in,
    bm_game_buf x_out, bm_game_buf y_out, bm_game_buf diag_out,
    bm_game_buf summary, const bm_game_replicator_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_rep_bufs(ctx->dev, a_in, x0_in, b_in, y0_in,
                                         q1_in, q2_in, x_out, y_out, diag_out,
                                         summary, params, NULL);
        if (st != BM_OK) return st;
        BmGameScratchSlot *slot =
            pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = rep_encode_core(ctx, cb, slot, a_in, x0_in, b_in, y0_in, q1_in,
                             q2_in, x_out, y_out, diag_out, summary, params, 0u,
                             params->n_games, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_game_replicator_f32(
    bm_gpu_game *ctx, bm_game_buf a_in, bm_game_buf x0_in, bm_game_buf b_in,
    bm_game_buf y0_in, bm_game_buf q1_in, bm_game_buf q2_in, bm_game_buf x_out,
    bm_game_buf y_out, bm_game_buf diag_out,
    const bm_game_replicator_params *params, bm_game_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_game_buf no_sum = {NULL, 0u};
        bm_status st = validate_rep_bufs(ctx->dev, a_in, x0_in, b_in, y0_in,
                                         q1_in, q2_in, x_out, y_out, diag_out,
                                         no_sum, params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_GAME_CPU || ctx->mode == BM_GAME_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t ng = params->n_games, m = params->m, n = params->n;
        const int asym = (params->rep_mode == BM_GAME_REP_ASYMMETRIC);
        bm_game_mode eff = ctx->mode;
        if (eff == BM_GAME_AUTO) {
            if (any_priv) eff = BM_GAME_GPU;
            else if ((uint64_t)ng * m * n * params->n_steps < 524288ull) {
                eff = BM_GAME_CPU;
            } else {
                eff = BM_GAME_HETERO;
            }
        }
        if (eff == BM_GAME_CPU) {
            return bm_cpu_game_replicator_f32(
                shared_f32_ro(a_in), shared_f32_ro(x0_in),
                asym ? shared_f32_ro(b_in) : NULL,
                asym ? shared_f32_ro(y0_in) : NULL, shared_f32_ro(q1_in),
                asym ? shared_f32_ro(q2_in) : NULL, shared_f32_rw(x_out),
                asym ? shared_f32_rw(y_out) : NULL, shared_f32_rw(diag_out),
                params, info);
        }

        uint32_t split = ng;
        int probe = 0;
        uint64_t hkey =
            game_hetero_key(5u, ng, (m << 8) | n,
                            params->n_steps | (params->rep_mode << 16));
        if (eff == BM_GAME_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_game_replicator_f32(
                    shared_f32_ro(a_in), shared_f32_ro(x0_in),
                    asym ? shared_f32_ro(b_in) : NULL,
                    asym ? shared_f32_ro(y0_in) : NULL, shared_f32_ro(q1_in),
                    asym ? shared_f32_ro(q2_in) : NULL, shared_f32_rw(x_out),
                    asym ? shared_f32_rw(y_out) : NULL, shared_f32_rw(diag_out),
                    params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, hkey, probe, 0u, 0ull, ng, c1 - c0, 0);
                }
                return st;
            } else if (frac < 1.0) {
                game_out_stride ostrs[3] = {
                    {x_out, (uint64_t)m * 4ull},
                    {asym ? y_out : no_sum, asym ? (uint64_t)n * 4ull : 0ull},
                    {diag_out, diag_out.buf ? 16ull : 0ull},
                };
                uint32_t s = choose_aligned_split_multi(ng, frac, ostrs, 3u);
                if (s > 0u && s < ng) split = s;
            }
        }

        BmGameScratchSlot *slot =
            pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb =
            [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return BM_ERR_METAL;
        }
        st = rep_encode_core(ctx, cb, slot, a_in, x0_in, b_in, y0_in, q1_in,
                             q2_in, x_out, y_out, diag_out, no_sum, params, 0u,
                             split, info != NULL);
        if (st != BM_OK) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return st;
        }
        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0_t = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_ns = 0ull;
        if (split < ng) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_game_cpu_replicator_range(
                shared_f32_ro(a_in), shared_f32_ro(x0_in),
                asym ? shared_f32_ro(b_in) : NULL,
                asym ? shared_f32_ro(y0_in) : NULL, shared_f32_ro(q1_in),
                asym ? shared_f32_ro(q2_in) : NULL, shared_f32_rw(x_out),
                asym ? shared_f32_rw(y_out) : NULL, shared_f32_rw(diag_out),
                params, split, ng, info ? &c_tot : NULL, info ? &c_aux : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done =
            (split < ng && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0_t;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(
                      ((GameStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_GAME_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, ng - split, c_ns,
                              gpu_done);
            }
            if (info != NULL) {
                GameStatHost *hs = (GameStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = ng - split;
                info->iters_used = params->n_steps;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value =
                    (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms =
                    merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc, c_ss,
                                  (size_t)ng * (asym ? (m + n) : m));
                info->output_peak =
                    (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}

// ===========================================================================
// PILLAR 6: Exact Hypercube & Antithetic MC Shapley (GPU/CPU/HETERO/AUTO)
// ===========================================================================

static bm_status validate_shapley_bufs(
    id<MTLDevice> dev, bm_game_buf data_in, bm_game_buf aux_in,
    bm_game_buf phi_out, bm_game_buf banzhaf_out, bm_game_buf diag_out,
    bm_game_buf summary, const bm_game_shapley_params *params,
    int *any_priv_out)
{
    bm_status st = bm_game_shapley_params_check(params);
    if (st != BM_OK) return st;
    const size_t ng = params->n_games, np = params->n_players;
    const size_t in_stride = (params->coop_mode == BM_GAME_SHAPLEY_EXACT)
                                 ? ((size_t)1u << np)
                                 : np;
    const int use_aux = (params->coop_mode == BM_GAME_SHAPLEY_MC_VOTING &&
                         aux_in.buf != NULL);
    id<MTLBuffer> b_in = (__bridge id<MTLBuffer>)data_in.buf;
    id<MTLBuffer> b_ax = use_aux ? (__bridge id<MTLBuffer>)aux_in.buf : nil;
    id<MTLBuffer> b_ph = (__bridge id<MTLBuffer>)phi_out.buf;
    id<MTLBuffer> b_bz = (__bridge id<MTLBuffer>)banzhaf_out.buf;
    id<MTLBuffer> b_dg = (__bridge id<MTLBuffer>)diag_out.buf;
    id<MTLBuffer> b_sm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, b_in, data_in.off, ng * in_stride * 4u) ||
        !check_range(dev, b_ph, phi_out.off, ng * np * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_ax != nil && !check_range(dev, b_ax, aux_in.off, ng * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_bz != nil && !check_range(dev, b_bz, banzhaf_out.off, ng * np * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_dg != nil &&
        !check_range(dev, b_dg, diag_out.off, ng * BM_GAME_DIAG_STRIDE * 4u)) {
        return BM_ERR_ARG;
    }
    if (b_sm != nil && !check_range(dev, b_sm, summary.off, GAME_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    game_mtl_range ins[2] = {
        {b_in, data_in.off, ng * in_stride * 4u},
        {b_ax, aux_in.off, b_ax ? ng * 4u : 0u},
    };
    game_mtl_range outs[4] = {
        {b_ph, phi_out.off, ng * np * 4u},
        {b_bz, banzhaf_out.off, b_bz ? ng * np * 4u : 0u},
        {b_dg, diag_out.off, b_dg ? ng * BM_GAME_DIAG_STRIDE * 4u : 0u},
        {b_sm, summary.off, b_sm ? GAME_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(b_in) || is_private_buf(b_ax) ||
                        is_private_buf(b_ph) || is_private_buf(b_bz) ||
                        is_private_buf(b_dg) || is_private_buf(b_sm);
    }
    return BM_OK;
}

static bm_status shapley_encode_core(
    bm_gpu_game *ctx, id<MTLCommandBuffer> cb, BmGameScratchSlot *slot,
    bm_game_buf data_in, bm_game_buf aux_in, bm_game_buf phi_out,
    bm_game_buf banzhaf_out, bm_game_buf diag_out, bm_game_buf summary,
    const bm_game_shapley_params *params, uint32_t g0, uint32_t g1,
    int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmGamePsoCache *cache = lazy_cache_get(ctx);
    const uint32_t cnt = g1 - g0, np = params->n_players;
    const int is_exact = (params->coop_mode == BM_GAME_SHAPLEY_EXACT);
    const int pso_idx = is_exact ? PSO_SHAP_EXACT : PSO_SHAP_MC;
    const uint32_t tg_w = (is_exact && np >= 5u) ? 256u : 32u;
    if (!pso_fits_sg32(cache->pso[pso_idx], tg_w) ||
        !pso_fits_sg32(cache->pso[PSO_REDUCE_BATCH_MET], 32u)) {
        return BM_ERR_METAL;
    }
    size_t needs[1] = {need_met ? (size_t)cnt * 5u * 4u : 64u};
    bm_status sc_st = sc_prepare(ctx->dev, slot, needs, 1u);
    if (sc_st != BM_OK) return sc_st;

    ShapP sp;
    memset(&sp, 0, sizeof sp);
    sp.g0 = g0;
    sp.g1 = g1;
    sp.n_players = np;
    sp.n_samples = params->n_samples;
    sp.coop_mode = params->coop_mode;
    const int use_aux = (params->coop_mode == BM_GAME_SHAPLEY_MC_VOTING &&
                         aux_in.buf != NULL);
    sp.mask = (use_aux ? 1u : 0u) | (banzhaf_out.buf ? 2u : 0u) |
              (diag_out.buf ? 4u : 0u) | (need_met ? 8u : 0u);
    sp.seed_lo = (uint32_t)params->seed;
    sp.seed_hi = (uint32_t)(params->seed >> 32);
    sp.quota = params->quota;
    sp.synergy_scale = params->synergy_scale;
    if (is_exact) {
        double w_d[24];
        w_d[0] = 1.0 / (double)np;
        for (uint32_t k = 1u; k < np; k++) {
            w_d[k] = w_d[k - 1u] * (double)k / (double)(np - k);
        }
        for (uint32_t k = 0u; k < np; k++) sp.w_sh[k] = (float)w_d[k];
        for (uint32_t k = 0u; k <= np; k++) {
            sp.cp[k] = (k >= 1u) ? (float)w_d[k - 1u] : 0.0f;
            sp.cm[k] = (k < np) ? (float)w_d[k] : 0.0f;
        }
        sp.inv_bz = (float)(1.0 / (double)(1u << (np - 1u)));
    }

    id<MTLBuffer> b_in = (__bridge id<MTLBuffer>)data_in.buf;
    id<MTLBuffer> b_ax = use_aux ? (__bridge id<MTLBuffer>)aux_in.buf : b_in;
    size_t ax_o = use_aux ? aux_in.off : data_in.off;
    id<MTLBuffer> b_ph = (__bridge id<MTLBuffer>)phi_out.buf;
    id<MTLBuffer> b_bz =
        banzhaf_out.buf ? (__bridge id<MTLBuffer>)banzhaf_out.buf : b_ph;
    size_t bz_o = banzhaf_out.buf ? banzhaf_out.off : phi_out.off;
    id<MTLBuffer> b_dg =
        diag_out.buf ? (__bridge id<MTLBuffer>)diag_out.buf : b_ph;
    size_t dg_o = diag_out.buf ? diag_out.off : phi_out.off;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    enc_zero_buf(enc, cache, slot->st_buf, 0u,
                 (uint32_t)(sizeof(GameStatHost) / 4u));
    [enc setComputePipelineState:cache->pso[pso_idx]];
    if (is_exact) {
        [enc setBuffer:b_in offset:data_in.off atIndex:0];
        [enc setBuffer:b_ph offset:phi_out.off atIndex:1];
        [enc setBuffer:b_bz offset:bz_o atIndex:2];
        [enc setBuffer:b_dg offset:dg_o atIndex:3];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:4];
        [enc setBuffer:slot->st_buf offset:0 atIndex:5];
        [enc setBytes:&sp length:sizeof sp atIndex:6];
    } else {
        [enc setBuffer:b_in offset:data_in.off atIndex:0];
        [enc setBuffer:b_ax offset:ax_o atIndex:1];
        [enc setBuffer:b_ph offset:phi_out.off atIndex:2];
        [enc setBuffer:b_bz offset:bz_o atIndex:3];
        [enc setBuffer:b_dg offset:dg_o atIndex:4];
        [enc setBuffer:slot->bufs[0] offset:0 atIndex:5];
        [enc setBuffer:slot->st_buf offset:0 atIndex:6];
        [enc setBytes:&sp length:sizeof sp atIndex:7];
    }
    [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_w, 1u, 1u)];
    enc_reduce_and_summary(enc, cache, slot->bufs[0], slot->st_buf, summary,
                           cnt, cnt * np, need_met);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_game_shapley_f32_encode(bm_gpu_game *ctx, void *cb_ptr,
                                         bm_game_buf data_in,
                                         bm_game_buf aux_in,
                                         bm_game_buf phi_out,
                                         bm_game_buf banzhaf_out,
                                         bm_game_buf diag_out,
                                         bm_game_buf summary,
                                         const bm_game_shapley_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        bm_status st = validate_shapley_bufs(ctx->dev, data_in, aux_in, phi_out,
                                             banzhaf_out, diag_out, summary,
                                             params, NULL);
        if (st != BM_OK) return st;
        BmGameScratchSlot *slot =
            pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        st = shapley_encode_core(ctx, cb, slot, data_in, aux_in, phi_out,
                                 banzhaf_out, diag_out, summary, params, 0u,
                                 params->n_games, summary.buf != NULL);
        if (st == BM_OK) {
            uint64_t v = ++slot->ev_val;
            [cb encodeSignalEvent:slot->ev value:v];
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
}

bm_status bm_gpu_game_shapley_f32(bm_gpu_game *ctx, bm_game_buf data_in,
                                  bm_game_buf aux_in, bm_game_buf phi_out,
                                  bm_game_buf banzhaf_out, bm_game_buf diag_out,
                                  const bm_game_shapley_params *params,
                                  bm_game_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int any_priv = 0;
        bm_game_buf no_sum = {NULL, 0u};
        bm_status st = validate_shapley_bufs(ctx->dev, data_in, aux_in, phi_out,
                                             banzhaf_out, diag_out, no_sum,
                                             params, &any_priv);
        if (st != BM_OK) return st;
        if ((ctx->mode == BM_GAME_CPU || ctx->mode == BM_GAME_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint32_t ng = params->n_games, np = params->n_players;
        const int is_exact = (params->coop_mode == BM_GAME_SHAPLEY_EXACT);
        const int use_aux = (params->coop_mode == BM_GAME_SHAPLEY_MC_VOTING &&
                             aux_in.buf != NULL);
        bm_game_mode eff = ctx->mode;
        if (eff == BM_GAME_AUTO) {
            if (any_priv) eff = BM_GAME_GPU;
            else if (is_exact && ((uint64_t)ng << np) < 131072ull) {
                eff = BM_GAME_CPU;
            } else if (!is_exact &&
                       (uint64_t)ng * np * params->n_samples < 262144ull) {
                eff = BM_GAME_CPU;
            } else {
                eff = BM_GAME_HETERO;
            }
        }
        if (eff == BM_GAME_CPU) {
            return bm_cpu_game_shapley_f32(
                shared_f32_ro(data_in), use_aux ? shared_f32_ro(aux_in) : NULL,
                shared_f32_rw(phi_out), shared_f32_rw(banzhaf_out),
                shared_f32_rw(diag_out), params, info);
        }

        uint32_t split = ng;
        int probe = 0;
        uint64_t hkey =
            game_hetero_key(6u, ng, np,
                            params->coop_mode | (params->n_samples << 4));
        if (eff == BM_GAME_HETERO) {
            double frac = hetero_choose_frac(ctx, hkey, &probe);
            if (frac <= 0.0) {
                uint64_t c0 = bm_cpu_now_ns();
                st = bm_cpu_game_shapley_f32(
                    shared_f32_ro(data_in),
                    use_aux ? shared_f32_ro(aux_in) : NULL,
                    shared_f32_rw(phi_out), shared_f32_rw(banzhaf_out),
                    shared_f32_rw(diag_out), params, info);
                uint64_t c1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record(ctx, hkey, probe, 0u, 0ull, ng, c1 - c0, 0);
                }
                return st;
            } else if (frac < 1.0) {
                game_out_stride ostrs[3] = {
                    {phi_out, (uint64_t)np * 4ull},
                    {banzhaf_out, banzhaf_out.buf ? (uint64_t)np * 4ull : 0ull},
                    {diag_out, diag_out.buf ? 16ull : 0ull},
                };
                uint32_t s = choose_aligned_split_multi(ng, frac, ostrs, 3u);
                if (s > 0u && s < ng) split = s;
            }
        }

        BmGameScratchSlot *slot =
            pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
        if (slot == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb =
            [ctx->queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return BM_ERR_METAL;
        }
        st = shapley_encode_core(ctx, cb, slot, data_in, aux_in, phi_out,
                                 banzhaf_out, diag_out, no_sum, params, 0u,
                                 split, info != NULL);
        if (st != BM_OK) {
            pool_release(slot, ctx->pool, &ctx->pool_lock);
            return st;
        }
        uint64_t ev_val = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:ev_val];
        uint64_t g0_t = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_aux = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t c_ns = 0ull;
        if (split < ng) {
            uint64_t c0 = bm_cpu_now_ns();
            cst = bm_game_cpu_shapley_range(
                shared_f32_ro(data_in), use_aux ? shared_f32_ro(aux_in) : NULL,
                shared_f32_rw(phi_out), shared_f32_rw(banzhaf_out),
                shared_f32_rw(diag_out), params, split, ng,
                info ? &c_tot : NULL, info ? &c_aux : NULL,
                info ? &c_sc : NULL, info ? &c_ss : NULL, info ? &c_pk : NULL);
            c_ns = bm_cpu_now_ns() - c0;
        }
        int gpu_done =
            (split < ng && slot->ev.signaledValue >= ev_val) ? 1 : 0;
        int waited = wait_shared_event(slot->ev, ev_val);
        uint64_t g_ns = bm_cpu_now_ns() - g0_t;
        bm_status gst =
            (!waited || cb.status == MTLCommandBufferStatusError)
                ? BM_ERR_METAL
                : flags_to_status(
                      ((GameStatHost *)slot->st_buf.contents)->status_flags);
        bm_status final_st = merge_err(gst, cst);
        if (final_st == BM_OK) {
            if (eff == BM_GAME_HETERO) {
                hetero_record(ctx, hkey, probe, split, g_ns, ng - split, c_ns,
                              gpu_done);
            }
            if (info != NULL) {
                GameStatHost *hs = (GameStatHost *)slot->st_buf.contents;
                memset(info, 0, sizeof *info);
                info->gpu_items = split;
                info->cpu_items = ng - split;
                info->iters_used = is_exact ? (1u << np) : params->n_samples;
                info->total_value = (double)hs->total_val + c_tot;
                info->aux_value =
                    (double)hs->aux_val > c_aux ? (double)hs->aux_val : c_aux;
                info->output_rms = merge_ssq_rms(hs->ssq_sc, hs->ssq_ss, c_sc,
                                                 c_ss, (size_t)ng * np);
                info->output_peak =
                    (double)hs->peak_val > c_pk ? (double)hs->peak_val : c_pk;
                info->gpu_ns = (double)g_ns;
            }
        }
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return final_st;
    }
}
