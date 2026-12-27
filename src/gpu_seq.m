// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/seq.h>
#include <baremetal/timing.h>

// Hidden CPU range-slice helpers from src/cpu_seq.c.
__attribute__((visibility("hidden"))) uint32_t
bm_seq_ctc_beam_eff_m_nb(const bm_seq_ctc_beam_desc *desc);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_seq_ctc_loss_grad_f32_range(const bm_seq_ctc_desc *desc,
                                   const float *logits,
                                   const uint32_t *in_lens,
                                   const int32_t *targets,
                                   const uint32_t *target_lens,
                                   float *loss_out_slice,
                                   float *dlogits_out_full, uint32_t b_start,
                                   uint32_t b_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_seq_soft_dtw_f32_range(const bm_seq_soft_dtw_desc *desc, const float *x,
                              const uint32_t *x_lens, const float *y,
                              const uint32_t *y_lens, float *dist_out_slice,
                              float *dx_out_full, float *dy_out_full,
                              uint32_t b_start, uint32_t b_end,
                              uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_seq_viterbi_f32_range(const bm_seq_crf_desc *desc, const float *emit,
                             const float *trans, const float *start_trans,
                             const float *end_trans, const uint32_t *seq_lens,
                             int32_t *path_out_full,
                             float *best_score_out_slice, uint32_t b_start,
                             uint32_t b_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_seq_crf_f32_range(const bm_seq_crf_desc *desc, const float *emit,
                         const float *trans, const float *start_trans,
                         const float *end_trans, const uint32_t *seq_lens,
                         float *log_z_out_slice, float *node_marg_out_full,
                         double *trans_marg_accum_f64, uint32_t b_start,
                         uint32_t b_end, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_seq_ctc_beam_search_f32_range(const bm_seq_ctc_beam_desc *desc,
                                     const float *logits,
                                     const uint32_t *in_lens,
                                     int32_t *out_tokens_full,
                                     uint32_t *out_lens_slice,
                                     float *out_scores_slice, uint32_t b_start,
                                     uint32_t b_end, uint32_t threads);

#define SEQ_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define SEQ_HETERO_CAL_CALLS 4u
#define SEQ_HETERO_RATE_WEIGHT 0.5
#define SEQ_HETERO_SNAP_RATIO 1.35
#define SEQ_HETERO_OH_CAP_NS 250000ull
#define SEQ_HETERO_HYSTERESIS 0.004
#define SEQ_HETERO_MIN_FRAC 0.15
#define SEQ_HETERO_MAX_FRAC 0.985
#define SEQ_MAX_SCRATCH_BYTES ((size_t)4u << 30)

// AUTO's CPU band. Below these sizes the GPU arm spends its 0.1-0.8 ms launch
// floor on too few parallel lanes and the CPU engine wins by 1.1x-39x; above
// them the CPU stops scaling with batch and the GPU or the HETERO split is
// faster. Batch is the CPU's thread count, lanes is what the GPU can fill: K
// states times B sequences for viterbi/crf, B times V for ctc, B times the
// score cells for soft-DTW. Measured on the M4 Pro over batch 1-1024, 16-16384
// frames, 4-256 states, 4-1024 vocabulary and 256-4M soft-DTW cells; soft-DTW
// is keyed on element work (cells times dim) rather than on batch, because the
// CPU wins 5.2x at batch 16 over 32x32 cells and is still ahead at batch 129,
// while the split wins once the cells pass ~262k at batch >= 16.
static int seq_auto_cpu_first(uint32_t batch, uint64_t work, uint64_t lanes,
                              uint32_t max_batch, uint64_t small_work)
{
    if (work > 1500000000ull) {
        return 0;
    }
    if (batch <= max_batch || (batch <= 128u && lanes <= 1024u)) {
        return 1;
    }
    return small_work != 0ull && batch <= 128u && work <= small_work;
}

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_seq_mode m)
{
    return m >= BM_SEQ_AUTO && m <= BM_SEQ_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) {
        return 0;
    }
    if (off > buf.length || need > buf.length - off) {
        return 0;
    }
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) {
        return 0;
    }
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)llround(s * 1e9) : 0ull;
}

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t a = stride_bytes & 127ull;
    uint64_t b = 128ull;
    while (a != 0ull) {
        uint64_t t = b % a;
        b = a;
        a = t;
    }
    return 128ull / b;
}

static inline uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static inline uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) {
        return a | b;
    }
    return (a / gcd_u64(a, b)) * b;
}

static inline uint64_t shape_key_5(uint32_t a, uint32_t b, uint32_t c,
                                   uint32_t d, uint32_t e)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0x517CC1B727220A95ull;
    h ^= (uint64_t)e * 0x2545F4914F6CDD1Dull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

// ---------------------------------------------------------------------------
// Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_ctc_params {
    uint32_t batch;
    uint32_t max_time;
    uint32_t vocab_size;
    uint32_t max_target_len;
    uint32_t blank_id;
    uint32_t input_is_log_probs;
    uint32_t zero_infinity;
    uint32_t has_in_lens;
    uint32_t has_target_lens;
    uint32_t has_targets;
    uint32_t has_dlogits;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t align_flags; // bit 0: logits 16B aligned, bit 1: dlogits 16B aligned
} gpu_ctc_params;

typedef struct gpu_sdtw_params {
    uint32_t batch;
    uint32_t len_x;
    uint32_t len_y;
    uint32_t dim;
    uint32_t has_x_lens;
    uint32_t has_y_lens;
    uint32_t has_dx;
    uint32_t has_dy;
    uint32_t b_start;
    uint32_t b_count;
    float gamma;
    float inv_gamma;
} gpu_sdtw_params;

typedef struct gpu_crf_params {
    uint32_t batch;
    uint32_t max_time;
    uint32_t num_states;
    uint32_t has_start;
    uint32_t has_end;
    uint32_t has_seq_lens;
    uint32_t has_node_marg;
    uint32_t has_trans_marg;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t bp_bytes; // 1 (u8) or 4 (u32)
    uint32_t pad0;
} gpu_crf_params;

typedef struct gpu_beam_params {
    uint32_t batch;
    uint32_t max_time;
    uint32_t vocab_size;
    uint32_t blank_id;
    uint32_t beam_width;
    uint32_t top_k;
    uint32_t max_out_len;
    uint32_t input_is_log_probs;
    uint32_t eff_m_nb;
    uint32_t has_in_lens;
    uint32_t b_start;
    uint32_t b_count;
    uint32_t align_flags; // bit 0: logits 16B aligned
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_beam_params;

// ---------------------------------------------------------------------------
// MSL Shader Source 1: CTC & Soft-DTW Kernels (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *seq_ctc_sdtw_metal_source(void)
{
    return
        @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "static inline float logaddexp2_f(float a, float b) {\n"
        "    if (a <= -1e30f) return b;\n"
        "    if (b <= -1e30f) return a;\n"
        "    float m = max(a, b);\n"
        "    float d = -abs(a - b);\n"
        "    float e = exp(d);\n"
        "    return m + (e < 1e-4f ? e : log(1.0f + e));\n"
        "}\n"
        "\n"
        "static inline float logaddexp3_f(float a, float b, float c) {\n"
        "    float m = max(a, max(b, c));\n"
        "    if (m <= -1e30f) return -INFINITY;\n"
        "    if (isinf(m)) return m;\n"
        "    float s = 0.0f;\n"
        "    if (a > -1e30f) s += (a == m) ? 1.0f : exp(a - m);\n"
        "    if (b > -1e30f) s += (b == m) ? 1.0f : exp(b - m);\n"
        "    if (c > -1e30f) s += (c == m) ? 1.0f : exp(c - m);\n"
        "    return m + log(s);\n"
        "}\n"
        "\n"
        "static inline float min_gamma3_f(float a, float b, float c, float gamma, float inv_gamma) {\n"
        "    float m = min(a, min(b, c));\n"
        "    if (m >= 1e30f) return INFINITY;\n"
        "    float s = 0.0f;\n"
        "    if (a < 1e30f) s += (a == m) ? 1.0f : exp((m - a) * inv_gamma);\n"
        "    if (b < 1e30f) s += (b == m) ? 1.0f : exp((m - b) * inv_gamma);\n"
        "    if (c < 1e30f) s += (c == m) ? 1.0f : exp((m - c) * inv_gamma);\n"
        "    return m - gamma * log(s);\n"
        "}\n"
        "\n"
        "// ==================== CTC Kernels ====================\n"
        "\n"
        "struct CtcP {\n"
        "    uint batch, max_time, vocab_size, max_target_len;\n"
        "    uint blank_id, input_is_log_probs, zero_infinity;\n"
        "    uint has_in_lens, has_target_lens, has_targets, has_dlogits;\n"
        "    uint b_start, b_count, align_flags;\n"
        "};\n"
        "\n"
        "static inline float4 seq_load_f4(device const float *p, uint i, bool al16) {\n"
        "    if (al16) return ((device const float4 *)p)[i];\n"
        "    uint j = i << 2;\n"
        "    return float4(p[j], p[j + 1u], p[j + 2u], p[j + 3u]);\n"
        "}\n"
        "\n"
        "static inline void seq_store_f4(device float *p, uint i, float4 v, bool al16) {\n"
        "    if (al16) { ((device float4 *)p)[i] = v; return; }\n"
        "    uint j = i << 2;\n"
        "    p[j] = v.x; p[j + 1u] = v.y; p[j + 2u] = v.z; p[j + 3u] = v.w;\n"
        "}\n"
        "\n"
        "struct CtcMeta {\n"
        "    uint T_b;\n"
        "    uint L_b;\n"
        "    uint valid;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "kernel void seq_ctc_meta(\n"
        "    device const uint *in_lens [[buffer(0)]],\n"
        "    device const int *targets [[buffer(1)]],\n"
        "    device const uint *target_lens [[buffer(2)]],\n"
        "    device CtcMeta *meta [[buffer(3)]],\n"
        "    constant CtcP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.b_count) return;\n"
        "    uint b = P.b_start + gid;\n"
        "    uint T_b = P.has_in_lens ? in_lens[b] : P.max_time;\n"
        "    uint L_b = P.has_target_lens ? target_lens[b] : P.max_target_len;\n"
        "    uint ok = (T_b <= P.max_time && L_b <= P.max_target_len) ? 1u : 0u;\n"
        "    uint repeats = 0u;\n"
        "    if (ok != 0u && L_b > 0u && P.has_targets != 0u) {\n"
        "        device const int *tb = targets + ulong(b) * P.max_target_len;\n"
        "        int prev = -1;\n"
        "        for (uint l = 0u; l < L_b; l++) {\n"
        "            int lbl = tb[l];\n"
        "            if (lbl < 0 || uint(lbl) >= P.vocab_size || uint(lbl) == P.blank_id) {\n"
        "                ok = 0u;\n"
        "                break;\n"
        "            }\n"
        "            if (l > 0u && lbl == prev) repeats++;\n"
        "            prev = lbl;\n"
        "        }\n"
        "    }\n"
        "    if (ok != 0u && T_b < L_b + repeats) ok = 0u;\n"
        "    meta[gid] = { T_b, L_b, ok, 0u };\n"
        "}\n"
        "\n"
        "kernel void seq_ctc_softmax_gather(\n"
        "    device const float *logits [[buffer(0)]],\n"
        "    device const int *targets [[buffer(1)]],\n"
        "    device const CtcMeta *meta [[buffer(2)]],\n"
        "    device float *y_emit [[buffer(3)]],\n"
        "    device float *dlogits [[buffer(4)]],\n"
        "    constant CtcP &P [[buffer(5)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    uint t = tgid.x;\n"
        "    uint bloc = tgid.y;\n"
        "    if (bloc >= P.b_count || t >= P.max_time) return;\n"
        "    CtcMeta m = meta[bloc];\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint V = P.vocab_size;\n"
        "    bool src_al16 = (P.align_flags & 1u) != 0u;\n"
        "    bool dst_al16 = (P.align_flags & 2u) != 0u;\n"
        "    ulong row_off = (ulong(b) * P.max_time + t) * V;\n"
        "    if (m.valid == 0u || t >= m.T_b) {\n"
        "        if (P.has_dlogits != 0u) {\n"
        "            device float *dst = dlogits + row_off;\n"
        "            uint v4 = V >> 2;\n"
        "            for (uint i = lid; i < v4; i += 256u) seq_store_f4(dst, i, float4(0.0f), dst_al16);\n"
        "            for (uint i = (v4 << 2) + lid; i < V; i += 256u) dst[i] = 0.0f;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    device const float *src = logits + row_off;\n"
        "    ulong E = ulong(P.max_target_len) + 1ull;\n"
        "    device float *ye = y_emit + (ulong(bloc) * P.max_time + t) * E;\n"
        "    if (P.input_is_log_probs != 0u) {\n"
        "        if (P.has_dlogits != 0u) {\n"
        "            device float *dst = dlogits + row_off;\n"
        "            uint v4 = V >> 2;\n"
        "            for (uint i = lid; i < v4; i += 256u) seq_store_f4(dst, i, float4(0.0f), dst_al16);\n"
        "            for (uint i = (v4 << 2) + lid; i < V; i += 256u) dst[i] = 0.0f;\n"
        "        }\n"
        "        if (lid == 0u) ye[0] = src[P.blank_id];\n"
        "        if (m.L_b > 0u && P.has_targets != 0u) {\n"
        "            device const int *tb = targets + ulong(b) * P.max_target_len;\n"
        "            for (uint l = lid; l < m.L_b; l += 256u) {\n"
        "                ye[l + 1u] = src[tb[l]];\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    // Register-cached 1-pass float4 log-softmax for V <= 4096 (1 DRAM read, 1 exp!).\n"
        "    uint v4 = V >> 2;\n"
        "    threadgroup float smax_buf[8];\n"
        "    threadgroup float ssum_buf[8];\n"
        "    if (v4 <= 1024u) {\n"
        "        float4 reg4[4];\n"
        "        uint nreg = 0u;\n"
        "        float lmax = -INFINITY;\n"
        "        for (uint i = lid; i < v4; i += 256u) {\n"
        "            float4 x = seq_load_f4(src, i, src_al16);\n"
        "            reg4[nreg++] = x;\n"
        "            lmax = max(lmax, max(max(x.x, x.y), max(x.z, x.w)));\n"
        "        }\n"
        "        uint ti = (v4 << 2) + lid;\n"
        "        float tail_v = (ti < V) ? src[ti] : -INFINITY;\n"
        "        if (ti < V) lmax = max(lmax, tail_v);\n"
        "        lmax = simd_max(lmax);\n"
        "        if (sl == 0u) smax_buf[sg] = lmax;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            float v = (sl < 8u) ? smax_buf[sl] : -INFINITY;\n"
        "            v = simd_max(v);\n"
        "            if (sl == 0u) smax_buf[0] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float rmax = smax_buf[0];\n"
        "        float lsum = 0.0f;\n"
        "        for (uint k = 0u; k < nreg; k++) {\n"
        "            float4 e = exp(reg4[k] - rmax);\n"
        "            reg4[k] = e;\n"
        "            lsum += (e.x + e.y) + (e.z + e.w);\n"
        "        }\n"
        "        float tail_e = 0.0f;\n"
        "        if (ti < V) {\n"
        "            tail_e = exp(tail_v - rmax);\n"
        "            lsum += tail_e;\n"
        "        }\n"
        "        lsum = simd_sum(lsum);\n"
        "        if (sl == 0u) ssum_buf[sg] = lsum;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            float v = (sl < 8u) ? ssum_buf[sl] : 0.0f;\n"
        "            v = simd_sum(v);\n"
        "            if (sl == 0u) ssum_buf[0] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float sum_exp = ssum_buf[0];\n"
        "        float lse = rmax + log(sum_exp);\n"
        "        if (P.has_dlogits != 0u) {\n"
        "            device float *dst = dlogits + row_off;\n"
        "            float inv_s = isfinite(rmax) ? (1.0f / sum_exp) : 0.0f;\n"
        "            for (uint k = 0u, i = lid; k < nreg; k++, i += 256u) {\n"
        "                seq_store_f4(dst, i, reg4[k] * inv_s, dst_al16);\n"
        "            }\n"
        "            if (ti < V) dst[ti] = tail_e * inv_s;\n"
        "        }\n"
        "        if (lid == 0u) ye[0] = src[P.blank_id] - lse;\n"
        "        if (m.L_b > 0u && P.has_targets != 0u) {\n"
        "            device const int *tb = targets + ulong(b) * P.max_target_len;\n"
        "            for (uint l = lid; l < m.L_b; l += 256u) {\n"
        "                ye[l + 1u] = src[tb[l]] - lse;\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    // General fallback for V > 4096.\n"
        "    float lmax = -INFINITY;\n"
        "    for (uint i = lid; i < v4; i += 256u) {\n"
        "        float4 x = seq_load_f4(src, i, src_al16);\n"
        "        lmax = max(lmax, max(max(x.x, x.y), max(x.z, x.w)));\n"
        "    }\n"
        "    for (uint i = (v4 << 2) + lid; i < V; i += 256u) {\n"
        "        lmax = max(lmax, src[i]);\n"
        "    }\n"
        "    lmax = simd_max(lmax);\n"
        "    if (sl == 0u) smax_buf[sg] = lmax;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float v = (sl < 8u) ? smax_buf[sl] : -INFINITY;\n"
        "        v = simd_max(v);\n"
        "        if (sl == 0u) smax_buf[0] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float rmax = smax_buf[0];\n"
        "    float lsum = 0.0f;\n"
        "    for (uint i = lid; i < v4; i += 256u) {\n"
        "        float4 e = exp(seq_load_f4(src, i, src_al16) - rmax);\n"
        "        lsum += (e.x + e.y) + (e.z + e.w);\n"
        "    }\n"
        "    for (uint i = (v4 << 2) + lid; i < V; i += 256u) {\n"
        "        lsum += exp(src[i] - rmax);\n"
        "    }\n"
        "    lsum = simd_sum(lsum);\n"
        "    if (sl == 0u) ssum_buf[sg] = lsum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        float v = (sl < 8u) ? ssum_buf[sl] : 0.0f;\n"
        "        v = simd_sum(v);\n"
        "        if (sl == 0u) ssum_buf[0] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float sum_exp = ssum_buf[0];\n"
        "    float lse = rmax + log(sum_exp);\n"
        "    if (P.has_dlogits != 0u) {\n"
        "        device float *dst = dlogits + row_off;\n"
        "        float inv_s = isfinite(rmax) ? (1.0f / sum_exp) : 0.0f;\n"
        "        for (uint i = lid; i < v4; i += 256u) {\n"
        "            seq_store_f4(dst, i, exp(seq_load_f4(src, i, src_al16) - rmax) * inv_s, dst_al16);\n"
        "        }\n"
        "        for (uint i = (v4 << 2) + lid; i < V; i += 256u) {\n"
        "            dst[i] = exp(src[i] - rmax) * inv_s;\n"
        "        }\n"
        "    }\n"
        "    if (lid == 0u) ye[0] = src[P.blank_id] - lse;\n"
        "    if (m.L_b > 0u && P.has_targets != 0u) {\n"
        "        device const int *tb = targets + ulong(b) * P.max_target_len;\n"
        "        for (uint l = lid; l < m.L_b; l += 256u) {\n"
        "            ye[l + 1u] = src[tb[l]] - lse;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// TG-resident CTC forward-backward for L_max <= 512 (S <= 1025, 15.3 KiB TG).\n"
        "kernel void seq_ctc_fb_tg(\n"
        "    device const int *targets [[buffer(0)]],\n"
        "    device const CtcMeta *meta [[buffer(1)]],\n"
        "    device const float *y_emit [[buffer(2)]],\n"
        "    device float *alpha_buf [[buffer(3)]],\n"
        "    device float *loss_out [[buffer(4)]],\n"
        "    device float *dlogits [[buffer(5)]],\n"
        "    constant CtcP &P [[buffer(6)]],\n"
        "    uint bloc [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (bloc >= P.b_count) return;\n"
        "    CtcMeta m = meta[bloc];\n"
        "    uint b = P.b_start + bloc;\n"
        "    if (m.valid == 0u) {\n"
        "        if (lid == 0u) loss_out[b] = P.zero_infinity ? 0.0f : INFINITY;\n"
        "        return;\n"
        "    }\n"
        "    if (m.T_b == 0u) {\n"
        "        if (lid == 0u) loss_out[b] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    uint T_b = m.T_b;\n"
        "    uint L_b = m.L_b;\n"
        "    uint S = 2u * L_b + 1u;\n"
        "    uint S_max = 2u * P.max_target_len + 1u;\n"
        "    ulong E = ulong(P.max_target_len) + 1ull;\n"
        "    device const float *ye_b = y_emit + ulong(bloc) * P.max_time * E;\n"
        "    device float *ab_b = alpha_buf + ulong(bloc) * P.max_time * S_max;\n"
        "\n"
        "    threadgroup float buf0[1028];\n"
        "    threadgroup float buf1[1028];\n"
        "    threadgroup int tg_tgt[514];\n"
        "    threadgroup ushort first_pos[514];\n"
        "    threadgroup ushort next_same[514];\n"
        "    threadgroup float sbuf[8];\n"
        "\n"
        "    if (L_b > 0u && P.has_targets != 0u) {\n"
        "        device const int *tb = targets + ulong(b) * P.max_target_len;\n"
        "        for (uint l = lid; l < L_b; l += 256u) tg_tgt[l] = tb[l];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Build canonical unique-label chains for race-free gradient scatter.\n"
        "    if (P.has_dlogits != 0u && L_b > 0u) {\n"
        "        for (uint l = lid; l < L_b; l += 256u) {\n"
        "            int lbl = tg_tgt[l];\n"
        "            ushort fp = ushort(l);\n"
        "            for (uint j = 0u; j < l; j++) {\n"
        "                if (tg_tgt[j] == lbl) { fp = ushort(j); break; }\n"
        "            }\n"
        "            first_pos[l] = fp;\n"
        "            ushort ns = 0xFFFFu;\n"
        "            for (uint j = l + 1u; j < L_b; j++) {\n"
        "                if (tg_tgt[j] == lbl) { ns = ushort(j); break; }\n"
        "            }\n"
        "            next_same[l] = ns;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Forward alpha pass.\n"
        "    for (uint s = lid; s < S; s += 256u) {\n"
        "        float v = -INFINITY;\n"
        "        if (s == 0u) v = ye_b[0];\n"
        "        else if (s == 1u) v = ye_b[1];\n"
        "        buf0[s] = v;\n"
        "        if (P.has_dlogits != 0u) ab_b[s] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint t = 1u; t < T_b; t++) {\n"
        "        threadgroup float *ap = ((t & 1u) != 0u) ? buf0 : buf1;\n"
        "        threadgroup float *ac = ((t & 1u) != 0u) ? buf1 : buf0;\n"
        "        device const float *ye = ye_b + ulong(t) * E;\n"
        "        device float *a_dst = ab_b + ulong(t) * S_max;\n"
        "        for (uint s = lid; s < S; s += 256u) {\n"
        "            float a0 = ap[s];\n"
        "            float a1 = (s >= 1u) ? ap[s - 1u] : -INFINITY;\n"
        "            float a2 = -INFINITY;\n"
        "            if (s >= 2u && (s & 1u) != 0u) {\n"
        "                uint l = s >> 1;\n"
        "                if (tg_tgt[l] != tg_tgt[l - 1u]) a2 = ap[s - 2u];\n"
        "            }\n"
        "            float em = ((s & 1u) == 0u) ? ye[0] : ye[(s >> 1) + 1u];\n"
        "            float val = logaddexp3_f(a0, a1, a2) + em;\n"
        "            ac[s] = val;\n"
        "            if (P.has_dlogits != 0u) a_dst[s] = val;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    threadgroup float *a_last = (((T_b - 1u) & 1u) == 0u) ? buf0 : buf1;\n"
        "    float log_z = (S == 1u) ? a_last[0] : logaddexp2_f(a_last[S - 1u], a_last[S - 2u]);\n"
        "    if (!isfinite(log_z)) {\n"
        "        if (lid == 0u) {\n"
        "            loss_out[b] = (log_z == -INFINITY) ? (P.zero_infinity ? 0.0f : INFINITY) : -log_z;\n"
        "        }\n"
        "        if (P.has_dlogits != 0u && log_z == -INFINITY) {\n"
        "            device float *dl = dlogits + ulong(b) * P.max_time * P.vocab_size;\n"
        "            ulong tot = ulong(T_b) * P.vocab_size;\n"
        "            for (ulong i = lid; i < tot; i += 256ull) dl[i] = 0.0f;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (lid == 0u) loss_out[b] = -log_z;\n"
        "    if (P.has_dlogits == 0u) return;\n"
        "\n"
        "    // Backward beta pass + exact race-free gradient subtraction.\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "    for (uint s = lid; s < S; s += 256u) {\n"
        "        buf0[s] = (s + 2u >= S) ? 0.0f : -INFINITY;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    device float *dl_b = dlogits + ulong(b) * P.max_time * P.vocab_size;\n"
        "    for (uint tr = 0u; tr < T_b; tr++) {\n"
        "        uint t = T_b - 1u - tr;\n"
        "        threadgroup float *bc = ((tr & 1u) == 0u) ? buf0 : buf1;\n"
        "        threadgroup float *bn = ((tr & 1u) == 0u) ? buf1 : buf0;\n"
        "        device const float *at = ab_b + ulong(t) * S_max;\n"
        "        device float *dl = dl_b + ulong(t) * P.vocab_size;\n"
        "\n"
        "        // Accumulate blank probability in parallel + store odd probs in bn[].\n"
        "        float bsum = 0.0f;\n"
        "        for (uint s = lid; s < S; s += 256u) {\n"
        "            float ab = at[s] + bc[s] - log_z;\n"
        "            float pr = (ab <= -88.0f) ? 0.0f : exp(ab);\n"
        "            if ((s & 1u) == 0u) bsum += pr;\n"
        "            else bn[s >> 1] = pr;\n"
        "        }\n"
        "        bsum = simd_sum(bsum);\n"
        "        if (sl == 0u) sbuf[sg] = bsum;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            float v = (sl < 8u) ? sbuf[sl] : 0.0f;\n"
        "            v = simd_sum(v);\n"
        "            if (sl == 0u) dl[P.blank_id] -= v;\n"
        "        }\n"
        "        for (uint l = lid; l < L_b; l += 256u) {\n"
        "            if (first_pos[l] == ushort(l)) {\n"
        "                float acc = 0.0f;\n"
        "                for (ushort j = ushort(l); j != 0xFFFFu; j = next_same[j]) {\n"
        "                    acc += bn[j];\n"
        "                }\n"
        "                dl[tg_tgt[l]] -= acc;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (t == 0u) break;\n"
        "\n"
        "        device const float *ye = ye_b + ulong(t) * E;\n"
        "        // Stage by[s] = bc[s] + ye[s] in bn[]? No, compute directly from bc.\n"
        "        for (uint s = lid; s < S; s += 256u) {\n"
        "            float em0 = ((s & 1u) == 0u) ? ye[0] : ye[(s >> 1) + 1u];\n"
        "            float v0 = bc[s] + em0;\n"
        "            float v1 = -INFINITY;\n"
        "            if (s + 1u < S) {\n"
        "                uint s1 = s + 1u;\n"
        "                float em1 = ((s1 & 1u) == 0u) ? ye[0] : ye[(s1 >> 1) + 1u];\n"
        "                v1 = bc[s1] + em1;\n"
        "            }\n"
        "            float v2 = -INFINITY;\n"
        "            if (s + 2u < S && (s & 1u) != 0u) {\n"
        "                uint l = s >> 1;\n"
        "                if (tg_tgt[l + 1u] != tg_tgt[l]) {\n"
        "                    v2 = bc[s + 2u] + ye[l + 2u];\n"
        "                }\n"
        "            }\n"
        "            bn[s] = logaddexp3_f(v0, v1, v2);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// General device-backed CTC forward-backward for arbitrary L_max > 512.\n"
        "kernel void seq_ctc_fb_gen(\n"
        "    device const int *targets [[buffer(0)]],\n"
        "    device const CtcMeta *meta [[buffer(1)]],\n"
        "    device const float *y_emit [[buffer(2)]],\n"
        "    device float *alpha_buf [[buffer(3)]],\n"
        "    device float *beta_buf [[buffer(4)]],\n"
        "    device float *loss_out [[buffer(5)]],\n"
        "    device float *dlogits [[buffer(6)]],\n"
        "    constant CtcP &P [[buffer(7)]],\n"
        "    uint bloc [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (bloc >= P.b_count) return;\n"
        "    CtcMeta m = meta[bloc];\n"
        "    uint b = P.b_start + bloc;\n"
        "    if (m.valid == 0u) {\n"
        "        if (lid == 0u) loss_out[b] = P.zero_infinity ? 0.0f : INFINITY;\n"
        "        return;\n"
        "    }\n"
        "    if (m.T_b == 0u) {\n"
        "        if (lid == 0u) loss_out[b] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    uint T_b = m.T_b;\n"
        "    uint L_b = m.L_b;\n"
        "    uint S = 2u * L_b + 1u;\n"
        "    uint S_max = 2u * P.max_target_len + 1u;\n"
        "    ulong E = ulong(P.max_target_len) + 1ull;\n"
        "    device const int *tb = targets + ulong(b) * P.max_target_len;\n"
        "    device const float *ye_b = y_emit + ulong(bloc) * P.max_time * E;\n"
        "    device float *ab_b = alpha_buf + ulong(bloc) * P.max_time * S_max;\n"
        "    device float *b0 = beta_buf + ulong(bloc) * 2ull * S_max;\n"
        "    device float *b1 = b0 + S_max;\n"
        "    threadgroup float sbuf[8];\n"
        "\n"
        "    for (uint s = lid; s < S; s += 256u) {\n"
        "        float v = (s == 0u) ? ye_b[0] : ((s == 1u) ? ye_b[1] : -INFINITY);\n"
        "        ab_b[s] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    for (uint t = 1u; t < T_b; t++) {\n"
        "        device const float *ap = ab_b + ulong(t - 1u) * S_max;\n"
        "        device float *ac = ab_b + ulong(t) * S_max;\n"
        "        device const float *ye = ye_b + ulong(t) * E;\n"
        "        for (uint s = lid; s < S; s += 256u) {\n"
        "            float a0 = ap[s];\n"
        "            float a1 = (s >= 1u) ? ap[s - 1u] : -INFINITY;\n"
        "            float a2 = -INFINITY;\n"
        "            if (s >= 2u && (s & 1u) != 0u) {\n"
        "                uint l = s >> 1;\n"
        "                if (tb[l] != tb[l - 1u]) a2 = ap[s - 2u];\n"
        "            }\n"
        "            float em = ((s & 1u) == 0u) ? ye[0] : ye[(s >> 1) + 1u];\n"
        "            ac[s] = logaddexp3_f(a0, a1, a2) + em;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "    device const float *al = ab_b + ulong(T_b - 1u) * S_max;\n"
        "    float log_z = (S == 1u) ? al[0] : logaddexp2_f(al[S - 1u], al[S - 2u]);\n"
        "    if (!isfinite(log_z)) {\n"
        "        if (lid == 0u) {\n"
        "            loss_out[b] = (log_z == -INFINITY) ? (P.zero_infinity ? 0.0f : INFINITY) : -log_z;\n"
        "        }\n"
        "        if (P.has_dlogits != 0u && log_z == -INFINITY) {\n"
        "            device float *dl = dlogits + ulong(b) * P.max_time * P.vocab_size;\n"
        "            ulong tot = ulong(T_b) * P.vocab_size;\n"
        "            for (ulong i = lid; i < tot; i += 256ull) dl[i] = 0.0f;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (lid == 0u) loss_out[b] = -log_z;\n"
        "    if (P.has_dlogits == 0u) return;\n"
        "\n"
        "    for (uint s = lid; s < S; s += 256u) {\n"
        "        b0[s] = (s + 2u >= S) ? 0.0f : -INFINITY;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    device float *dl_b = dlogits + ulong(b) * P.max_time * P.vocab_size;\n"
        "    for (uint tr = 0u; tr < T_b; tr++) {\n"
        "        uint t = T_b - 1u - tr;\n"
        "        device float *bc = ((tr & 1u) == 0u) ? b0 : b1;\n"
        "        device float *bn = ((tr & 1u) == 0u) ? b1 : b0;\n"
        "        device const float *at = ab_b + ulong(t) * S_max;\n"
        "        device float *dl = dl_b + ulong(t) * P.vocab_size;\n"
        "        float bsum = 0.0f;\n"
        "        for (uint s = lid; s < S; s += 256u) {\n"
        "            float ab = at[s] + bc[s] - log_z;\n"
        "            float pr = (ab <= -88.0f) ? 0.0f : exp(ab);\n"
        "            if ((s & 1u) == 0u) bsum += pr;\n"
        "            else bn[s >> 1] = pr;\n"
        "        }\n"
        "        bsum = simd_sum(bsum);\n"
        "        if (sl == 0u) sbuf[sg] = bsum;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "        if (sg == 0u) {\n"
        "            float v = (sl < 8u) ? sbuf[sl] : 0.0f;\n"
        "            v = simd_sum(v);\n"
        "            if (sl == 0u) {\n"
        "                dl[P.blank_id] -= v;\n"
        "                for (uint l = 0u; l < L_b; l++) dl[tb[l]] -= bn[l];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "        if (t == 0u) break;\n"
        "        device const float *ye = ye_b + ulong(t) * E;\n"
        "        for (uint s = lid; s < S; s += 256u) {\n"
        "            float em0 = ((s & 1u) == 0u) ? ye[0] : ye[(s >> 1) + 1u];\n"
        "            float v0 = bc[s] + em0;\n"
        "            float v1 = -INFINITY;\n"
        "            if (s + 1u < S) {\n"
        "                uint s1 = s + 1u;\n"
        "                float em1 = ((s1 & 1u) == 0u) ? ye[0] : ye[(s1 >> 1) + 1u];\n"
        "                v1 = bc[s1] + em1;\n"
        "            }\n"
        "            float v2 = -INFINITY;\n"
        "            if (s + 2u < S && (s & 1u) != 0u) {\n"
        "                uint l = s >> 1;\n"
        "                if (tb[l + 1u] != tb[l]) v2 = bc[s + 2u] + ye[l + 2u];\n"
        "            }\n"
        "            bn[s] = logaddexp3_f(v0, v1, v2);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ==================== Soft-DTW & Hard DTW Kernels ====================\n"
        "\n"
        "struct SdtwP {\n"
        "    uint batch, len_x, len_y, dim;\n"
        "    uint has_x_lens, has_y_lens, has_dx, has_dy;\n"
        "    uint b_start, b_count;\n"
        "    float gamma, inv_gamma;\n"
        "};\n"
        "\n"
        "static inline uint sdtw_i0(uint d, uint M) { return d < M ? 0u : (d - M + 1u); }\n"
        "static inline uint sdtw_len(uint d, uint N, uint M) {\n"
        "    uint i0 = d < M ? 0u : (d - M + 1u);\n"
        "    uint i1 = d < N ? d : (N - 1u);\n"
        "    return i1 - i0 + 1u;\n"
        "}\n"
        "static inline ulong sdtw_doff(uint d, uint N, uint M) {\n"
        "    uint a = min(N, M);\n"
        "    uint b = max(N, M);\n"
        "    if (d < a) return (ulong(d) * ulong(d + 1u)) >> 1;\n"
        "    if (d < b) return ((ulong(a) * ulong(a + 1u)) >> 1) + ulong(d - a) * ulong(a);\n"
        "    uint r = (N + M - 1u) - d;\n"
        "    return ulong(N) * ulong(M) - ((ulong(r) * ulong(r + 1u)) >> 1);\n"
        "}\n"
        "\n"
        "static inline float sq_dist_f32(device const float *a, device const float *b, uint D) {\n"
        "    float acc = 0.0f;\n"
        "    uint d = 0u;\n"
        "    for (; d + 4u <= D; d += 4u) {\n"
        "        float4 diff = float4(a[d] - b[d], a[d+1] - b[d+1], a[d+2] - b[d+2], a[d+3] - b[d+3]);\n"
        "        acc += dot(diff, diff);\n"
        "    }\n"
        "    for (; d < D; d++) { float diff = a[d] - b[d]; acc = fma(diff, diff, acc); }\n"
        "    return acc;\n"
        "}\n"
        "\n"
        "// Forward-only TG-ring Soft-DTW / Hard DTW (0 DRAM DP traffic, min(N,M) <= 1024).\n"
        "kernel void seq_sdtw_fwd_only_tg(\n"
        "    device const float *x [[buffer(0)]],\n"
        "    device const uint *x_lens [[buffer(1)]],\n"
        "    device const float *y [[buffer(2)]],\n"
        "    device const uint *y_lens [[buffer(3)]],\n"
        "    device float *dist_out [[buffer(4)]],\n"
        "    constant SdtwP &P [[buffer(5)]],\n"
        "    threadgroup float *tg_mem [[threadgroup(0)]],\n"
        "    uint bloc [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint N = P.has_x_lens ? clamp(x_lens[b], 1u, P.len_x) : P.len_x;\n"
        "    uint M = P.has_y_lens ? clamp(y_lens[b], 1u, P.len_y) : P.len_y;\n"
        "    uint D = P.dim;\n"
        "    uint stride = min(P.len_x, P.len_y) + 4u;\n"
        "    threadgroup float *r0 = tg_mem + 1u;\n"
        "    threadgroup float *r1 = tg_mem + stride + 1u;\n"
        "    threadgroup float *r2 = tg_mem + 2u * stride + 1u;\n"
        "    device const float *xb = x + ulong(b) * P.len_x * D;\n"
        "    device const float *yb = y + ulong(b) * P.len_y * D;\n"
        "    bool hard = (P.gamma == 0.0f);\n"
        "    uint n_diag = N + M - 1u;\n"
        "\n"
        "    for (uint k = lid; k < stride; k += 256u) {\n"
        "        tg_mem[k] = INFINITY;\n"
        "        tg_mem[stride + k] = INFINITY;\n"
        "        tg_mem[2u * stride + k] = INFINITY;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) r0[0] = sq_dist_f32(xb, yb, D);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint d = 1u; d < n_diag; d++) {\n"
        "        uint i0 = sdtw_i0(d, M);\n"
        "        uint len = sdtw_len(d, N, M);\n"
        "        int sh_up = int(i0) - int(sdtw_i0(d - 1u, M)) - 1;\n"
        "        int sh_dg = (d >= 2u) ? (int(i0) - int(sdtw_i0(d - 2u, M)) - 1) : 0;\n"
        "        uint s_c = d % 3u;\n"
        "        uint s_1 = (d - 1u) % 3u;\n"
        "        uint s_2 = (d >= 2u) ? ((d - 2u) % 3u) : 2u;\n"
        "        threadgroup float *rc = (s_c == 0u) ? r0 : ((s_c == 1u) ? r1 : r2);\n"
        "        threadgroup float *rp1 = (s_1 == 0u) ? r0 : ((s_1 == 1u) ? r1 : r2);\n"
        "        threadgroup float *rp2 = (s_2 == 0u) ? r0 : ((s_2 == 1u) ? r1 : r2);\n"
        "        for (uint k = lid; k < len; k += 256u) {\n"
        "            uint ii = i0 + k;\n"
        "            uint jj = d - ii;\n"
        "            float c = sq_dist_f32(xb + ulong(ii) * D, yb + ulong(jj) * D, D);\n"
        "            float vu = rp1[int(k) + sh_up];\n"
        "            float vl = rp1[int(k) + sh_up + 1];\n"
        "            float vd = (d >= 2u) ? rp2[int(k) + sh_dg] : INFINITY;\n"
        "            rc[k] = c + (hard ? min(vd, min(vu, vl)) : min_gamma3_f(vu, vl, vd, P.gamma, P.inv_gamma));\n"
        "        }\n"
        "        if (lid == 0u) { rc[-1] = INFINITY; rc[len] = INFINITY; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        uint slast = (n_diag - 1u) % 3u;\n"
        "        dist_out[b] = (slast == 0u) ? r0[0] : ((slast == 1u) ? r1[0] : r2[0]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// 2D tiled pairwise Euclidean cost written into contiguous anti-diagonal C_diag.\n"
        "kernel void seq_sdtw_cost_diag(\n"
        "    device const float *x [[buffer(0)]],\n"
        "    device const uint *x_lens [[buffer(1)]],\n"
        "    device const float *y [[buffer(2)]],\n"
        "    device const uint *y_lens [[buffer(3)]],\n"
        "    device float *c_diag [[buffer(4)]],\n"
        "    constant SdtwP &P [[buffer(5)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint3 tid [[thread_position_in_threadgroup]]) {\n"
        "    uint bloc = tgid.z;\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint N = P.has_x_lens ? clamp(x_lens[b], 1u, P.len_x) : P.len_x;\n"
        "    uint M = P.has_y_lens ? clamp(y_lens[b], 1u, P.len_y) : P.len_y;\n"
        "    uint D = P.dim;\n"
        "    uint i0 = tgid.y * 16u;\n"
        "    uint j0 = tgid.x * 16u;\n"
        "    if (i0 >= N || j0 >= M) return;\n"
        "    uint ii = i0 + tid.y;\n"
        "    uint jj = j0 + tid.x;\n"
        "    device const float *xb = x + ulong(b) * P.len_x * D;\n"
        "    device const float *yb = y + ulong(b) * P.len_y * D;\n"
        "\n"
        "    threadgroup float sx[16][32];\n"
        "    threadgroup float sy[16][32];\n"
        "    float acc = 0.0f;\n"
        "    for (uint d0 = 0u; d0 < D; d0 += 32u) {\n"
        "        uint chunk = min(32u, D - d0);\n"
        "        uint flat = tid.y * 16u + tid.x;\n"
        "        for (uint p = flat; p < 16u * chunk; p += 256u) {\n"
        "            uint r = p / chunk;\n"
        "            uint c = p % chunk;\n"
        "            sx[r][c] = (i0 + r < N) ? xb[ulong(i0 + r) * D + d0 + c] : 0.0f;\n"
        "            sy[r][c] = (j0 + r < M) ? yb[ulong(j0 + r) * D + d0 + c] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (ii < N && jj < M) {\n"
        "            for (uint c = 0u; c < chunk; c++) {\n"
        "                float diff = sx[tid.y][c] - sy[tid.x][c];\n"
        "                acc = fma(diff, diff, acc);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (ii < N && jj < M) {\n"
        "        uint d = ii + jj;\n"
        "        uint k = ii - sdtw_i0(d, M);\n"
        "        ulong nm = ulong(P.len_x) * ulong(P.len_y);\n"
        "        c_diag[ulong(bloc) * nm + sdtw_doff(d, N, M) + k] = acc;\n"
        "    }\n"
        "}\n"
        "\n"
        "// TG-ring Soft-DTW forward + backward wavefront (min(N,M) <= 1024, contiguous diag).\n"
        "kernel void seq_sdtw_dp_diag_tg(\n"
        "    device const uint *x_lens [[buffer(0)]],\n"
        "    device const uint *y_lens [[buffer(1)]],\n"
        "    device float *c_diag [[buffer(2)]],\n"
        "    device float *r_diag [[buffer(3)]],\n"
        "    device float *e_row [[buffer(4)]],\n"
        "    device float *dist_out [[buffer(5)]],\n"
        "    constant SdtwP &P [[buffer(6)]],\n"
        "    threadgroup float *tg_mem [[threadgroup(0)]],\n"
        "    uint bloc [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint N = P.has_x_lens ? clamp(x_lens[b], 1u, P.len_x) : P.len_x;\n"
        "    uint M = P.has_y_lens ? clamp(y_lens[b], 1u, P.len_y) : P.len_y;\n"
        "    ulong nm = ulong(P.len_x) * ulong(P.len_y);\n"
        "    device float *cd = c_diag + ulong(bloc) * nm;\n"
        "    device float *rd = r_diag + ulong(bloc) * nm;\n"
        "    device float *er = e_row + ulong(bloc) * nm;\n"
        "    uint stride = min(P.len_x, P.len_y) + 4u;\n"
        "    threadgroup float *s0 = tg_mem + 1u;\n"
        "    threadgroup float *s1 = tg_mem + stride + 1u;\n"
        "    threadgroup float *s2 = tg_mem + 2u * stride + 1u;\n"
        "    uint n_diag = N + M - 1u;\n"
        "\n"
        "    // Forward wavefront.\n"
        "    for (uint k = lid; k < stride; k += 256u) {\n"
        "        tg_mem[k] = INFINITY;\n"
        "        tg_mem[stride + k] = INFINITY;\n"
        "        tg_mem[2u * stride + k] = INFINITY;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) { float v = cd[0]; s0[0] = v; rd[0] = v; cd[0] = 0.0f; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint d = 1u; d < n_diag; d++) {\n"
        "        uint i0 = sdtw_i0(d, M);\n"
        "        uint len = sdtw_len(d, N, M);\n"
        "        int sh_up = int(i0) - int(sdtw_i0(d - 1u, M)) - 1;\n"
        "        int sh_dg = (d >= 2u) ? (int(i0) - int(sdtw_i0(d - 2u, M)) - 1) : 0;\n"
        "        ulong doff = sdtw_doff(d, N, M);\n"
        "        uint sc = d % 3u, sp1 = (d - 1u) % 3u, sp2 = (d >= 2u) ? ((d - 2u) % 3u) : 2u;\n"
        "        threadgroup float *rc = (sc == 0u) ? s0 : ((sc == 1u) ? s1 : s2);\n"
        "        threadgroup float *rp1 = (sp1 == 0u) ? s0 : ((sp1 == 1u) ? s1 : s2);\n"
        "        threadgroup float *rp2 = (sp2 == 0u) ? s0 : ((sp2 == 1u) ? s1 : s2);\n"
        "        for (uint k = lid; k < len; k += 256u) {\n"
        "            float vu = rp1[int(k) + sh_up];\n"
        "            float vl = rp1[int(k) + sh_up + 1];\n"
        "            float vd = (d >= 2u) ? rp2[int(k) + sh_dg] : INFINITY;\n"
        "            float mg = min_gamma3_f(vu, vl, vd, P.gamma, P.inv_gamma);\n"
        "            float vr = cd[doff + k] + mg;\n"
        "            rc[k] = vr;\n"
        "            rd[doff + k] = vr;\n"
        "            cd[doff + k] = mg;\n"
        "        }\n"
        "        if (lid == 0u) { rc[-1] = INFINITY; rc[len] = INFINITY; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) {\n"
        "        uint sl = (n_diag - 1u) % 3u;\n"
        "        dist_out[b] = (sl == 0u) ? s0[0] : ((sl == 1u) ? s1[0] : s2[0]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "\n"
        "    // Reverse wavefront: reuse s0, s1, s2 as E ring buffer (3 diagonals).\n"
        "    for (uint k = lid; k < stride; k += 256u) {\n"
        "        tg_mem[k] = 0.0f;\n"
        "        tg_mem[stride + k] = 0.0f;\n"
        "        tg_mem[2u * stride + k] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint dlast = n_diag - 1u;\n"
        "    if (lid == 0u) {\n"
        "        uint sl = dlast % 3u;\n"
        "        threadgroup float *el = (sl == 0u) ? s0 : ((sl == 1u) ? s1 : s2);\n"
        "        el[0] = 1.0f;\n"
        "        rd[sdtw_doff(dlast, N, M)] = 1.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint rev = 1u; rev < n_diag; rev++) {\n"
        "        uint d = dlast - rev;\n"
        "        uint i0 = sdtw_i0(d, M);\n"
        "        uint len = sdtw_len(d, N, M);\n"
        "        uint len1 = sdtw_len(d + 1u, N, M);\n"
        "        int sh_rt = int(i0) - int(sdtw_i0(d + 1u, M));\n"
        "        int sh_dn = sh_rt + 1;\n"
        "        bool has_n2 = (d + 2u < n_diag);\n"
        "        uint len2 = has_n2 ? sdtw_len(d + 2u, N, M) : 0u;\n"
        "        int sh_dg = has_n2 ? (int(i0) - int(sdtw_i0(d + 2u, M)) + 1) : 0;\n"
        "        ulong doff = sdtw_doff(d, N, M);\n"
        "        ulong doff1 = sdtw_doff(d + 1u, N, M);\n"
        "        ulong doff2 = has_n2 ? sdtw_doff(d + 2u, N, M) : 0ull;\n"
        "        uint sc = d % 3u, sn1 = (d + 1u) % 3u, sn2 = (d + 2u) % 3u;\n"
        "        threadgroup float *ec = (sc == 0u) ? s0 : ((sc == 1u) ? s1 : s2);\n"
        "        threadgroup float *en1 = (sn1 == 0u) ? s0 : ((sn1 == 1u) ? s1 : s2);\n"
        "        threadgroup float *en2 = (sn2 == 0u) ? s0 : ((sn2 == 1u) ? s1 : s2);\n"
        "        for (uint k = lid; k < len; k += 256u) {\n"
        "            float rcur = rd[doff + k];\n"
        "            float acc = 0.0f;\n"
        "            int krt = int(k) + sh_rt;\n"
        "            if (krt >= 0 && uint(krt) < len1) {\n"
        "                float e = en1[krt];\n"
        "                if (e != 0.0f) {\n"
        "                    float a = min(0.0f, (cd[doff1 + uint(krt)] - rcur) * P.inv_gamma);\n"
        "                    acc = fma(e, exp(a), acc);\n"
        "                }\n"
        "            }\n"
        "            int kdn = int(k) + sh_dn;\n"
        "            if (kdn >= 0 && uint(kdn) < len1) {\n"
        "                float e = en1[kdn];\n"
        "                if (e != 0.0f) {\n"
        "                    float a = min(0.0f, (cd[doff1 + uint(kdn)] - rcur) * P.inv_gamma);\n"
        "                    acc = fma(e, exp(a), acc);\n"
        "                }\n"
        "            }\n"
        "            if (has_n2) {\n"
        "                int kdg = int(k) + sh_dg;\n"
        "                if (kdg >= 0 && uint(kdg) < len2) {\n"
        "                    float e = en2[kdg];\n"
        "                    if (e != 0.0f) {\n"
        "                        float a = min(0.0f, (cd[doff2 + uint(kdg)] - rcur) * P.inv_gamma);\n"
        "                        acc = fma(e, exp(a), acc);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            ec[k] = acc;\n"
        "            rd[doff + k] = acc;\n"
        "        }\n"
        "        if (lid == 0u) { ec[-1] = 0.0f; ec[len] = 0.0f; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    (void)er;\n"
        "}\n"
        "\n"
        "// Coalesced unpack from anti-diagonal E_diag (stored in r_diag) -> row-major E_row.\n"
        "kernel void seq_sdtw_diag_to_row(\n"
        "    device const uint *x_lens [[buffer(0)]],\n"
        "    device const uint *y_lens [[buffer(1)]],\n"
        "    device const float *e_diag [[buffer(2)]],\n"
        "    device float *e_row [[buffer(3)]],\n"
        "    constant SdtwP &P [[buffer(4)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint3 tid [[thread_position_in_threadgroup]]) {\n"
        "    uint bloc = tgid.z;\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint N = P.has_x_lens ? clamp(x_lens[b], 1u, P.len_x) : P.len_x;\n"
        "    uint M = P.has_y_lens ? clamp(y_lens[b], 1u, P.len_y) : P.len_y;\n"
        "    uint ii = tgid.y * 16u + tid.y;\n"
        "    uint jj = tgid.x * 16u + tid.x;\n"
        "    if (ii >= N || jj >= M) return;\n"
        "    uint d = ii + jj;\n"
        "    uint k = ii - sdtw_i0(d, M);\n"
        "    ulong nm = ulong(P.len_x) * ulong(P.len_y);\n"
        "    e_row[ulong(bloc) * nm + ulong(ii) * M + jj] = e_diag[ulong(bloc) * nm + sdtw_doff(d, N, M) + k];\n"
        "}\n"
        "\n"
        "// General device-backed Soft-DTW forward + backward for arbitrary N, M.\n"
        "kernel void seq_sdtw_dp_diag_gen(\n"
        "    device const uint *x_lens [[buffer(0)]],\n"
        "    device const uint *y_lens [[buffer(1)]],\n"
        "    device float *c_diag [[buffer(2)]],\n"
        "    device float *r_diag [[buffer(3)]],\n"
        "    device float *e_row [[buffer(4)]],\n"
        "    device float *dist_out [[buffer(5)]],\n"
        "    constant SdtwP &P [[buffer(6)]],\n"
        "    uint bloc [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint N = P.has_x_lens ? clamp(x_lens[b], 1u, P.len_x) : P.len_x;\n"
        "    uint M = P.has_y_lens ? clamp(y_lens[b], 1u, P.len_y) : P.len_y;\n"
        "    ulong nm = ulong(P.len_x) * ulong(P.len_y);\n"
        "    device float *cd = c_diag + ulong(bloc) * nm;\n"
        "    device float *rd = r_diag + ulong(bloc) * nm;\n"
        "    device float *er = e_row + ulong(bloc) * nm;\n"
        "    uint n_diag = N + M - 1u;\n"
        "    if (lid == 0u) { rd[0] = cd[0]; cd[0] = 0.0f; }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    for (uint d = 1u; d < n_diag; d++) {\n"
        "        uint i0 = sdtw_i0(d, M);\n"
        "        uint len = sdtw_len(d, N, M);\n"
        "        uint len1 = sdtw_len(d - 1u, N, M);\n"
        "        int sh_up = int(i0) - int(sdtw_i0(d - 1u, M)) - 1;\n"
        "        uint len2 = (d >= 2u) ? sdtw_len(d - 2u, N, M) : 0u;\n"
        "        int sh_dg = (d >= 2u) ? (int(i0) - int(sdtw_i0(d - 2u, M)) - 1) : 0;\n"
        "        ulong doff = sdtw_doff(d, N, M);\n"
        "        ulong doff1 = sdtw_doff(d - 1u, N, M);\n"
        "        ulong doff2 = (d >= 2u) ? sdtw_doff(d - 2u, N, M) : 0ull;\n"
        "        for (uint k = lid; k < len; k += 256u) {\n"
        "            int ku = int(k) + sh_up;\n"
        "            int kl = ku + 1;\n"
        "            int kd = int(k) + sh_dg;\n"
        "            float vu = (ku >= 0 && uint(ku) < len1) ? rd[doff1 + uint(ku)] : INFINITY;\n"
        "            float vl = (kl >= 0 && uint(kl) < len1) ? rd[doff1 + uint(kl)] : INFINITY;\n"
        "            float vd = (d >= 2u && kd >= 0 && uint(kd) < len2) ? rd[doff2 + uint(kd)] : INFINITY;\n"
        "            float mg = min_gamma3_f(vu, vl, vd, P.gamma, P.inv_gamma);\n"
        "            rd[doff + k] = cd[doff + k] + mg;\n"
        "            cd[doff + k] = mg;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "    uint dlast = n_diag - 1u;\n"
        "    if (lid == 0u) {\n"
        "        dist_out[b] = rd[sdtw_doff(dlast, N, M)];\n"
        "        if (P.has_dx != 0u || P.has_dy != 0u) er[ulong(N - 1u) * M + (M - 1u)] = 1.0f;\n"
        "    }\n"
        "    if (P.has_dx == 0u && P.has_dy == 0u) return;\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    for (uint rev = 1u; rev < n_diag; rev++) {\n"
        "        uint d = dlast - rev;\n"
        "        uint i0 = sdtw_i0(d, M);\n"
        "        uint len = sdtw_len(d, N, M);\n"
        "        uint len1 = sdtw_len(d + 1u, N, M);\n"
        "        int sh_rt = int(i0) - int(sdtw_i0(d + 1u, M));\n"
        "        int sh_dn = sh_rt + 1;\n"
        "        bool has_n2 = (d + 2u < n_diag);\n"
        "        uint len2 = has_n2 ? sdtw_len(d + 2u, N, M) : 0u;\n"
        "        int sh_dg = has_n2 ? (int(i0) - int(sdtw_i0(d + 2u, M)) + 1) : 0;\n"
        "        ulong doff = sdtw_doff(d, N, M);\n"
        "        ulong doff1 = sdtw_doff(d + 1u, N, M);\n"
        "        ulong doff2 = has_n2 ? sdtw_doff(d + 2u, N, M) : 0ull;\n"
        "        for (uint k = lid; k < len; k += 256u) {\n"
        "            uint ii = i0 + k;\n"
        "            uint jj = d - ii;\n"
        "            float rcur = rd[doff + k];\n"
        "            float acc = 0.0f;\n"
        "            int krt = int(k) + sh_rt;\n"
        "            if (krt >= 0 && uint(krt) < len1) {\n"
        "                float e = er[ulong(ii) * M + (jj + 1u)];\n"
        "                if (e != 0.0f) {\n"
        "                    float a = min(0.0f, (cd[doff1 + uint(krt)] - rcur) * P.inv_gamma);\n"
        "                    acc = fma(e, exp(a), acc);\n"
        "                }\n"
        "            }\n"
        "            int kdn = int(k) + sh_dn;\n"
        "            if (kdn >= 0 && uint(kdn) < len1) {\n"
        "                float e = er[ulong(ii + 1u) * M + jj];\n"
        "                if (e != 0.0f) {\n"
        "                    float a = min(0.0f, (cd[doff1 + uint(kdn)] - rcur) * P.inv_gamma);\n"
        "                    acc = fma(e, exp(a), acc);\n"
        "                }\n"
        "            }\n"
        "            if (has_n2) {\n"
        "                int kdg = int(k) + sh_dg;\n"
        "                if (kdg >= 0 && uint(kdg) < len2) {\n"
        "                    float e = er[ulong(ii + 1u) * M + (jj + 1u)];\n"
        "                    if (e != 0.0f) {\n"
        "                        float a = min(0.0f, (cd[doff2 + uint(kdg)] - rcur) * P.inv_gamma);\n"
        "                        acc = fma(e, exp(a), acc);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            er[ulong(ii) * M + jj] = acc;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "}\n"
        "\n"
        "// TG-tiled Soft-DTW dX[b, i, d] = sum_j 2 * E[b, i, j] * (X[b, i, d] - Y[b, j, d]).\n"
        "kernel void seq_sdtw_grad_x(\n"
        "    device const float *x [[buffer(0)]],\n"
        "    device const uint *x_lens [[buffer(1)]],\n"
        "    device const float *y [[buffer(2)]],\n"
        "    device const uint *y_lens [[buffer(3)]],\n"
        "    device const float *e_row [[buffer(4)]],\n"
        "    device float *dx_out [[buffer(5)]],\n"
        "    constant SdtwP &P [[buffer(6)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint3 tid [[thread_position_in_threadgroup]]) {\n"
        "    uint bloc = tgid.z;\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint N = P.has_x_lens ? clamp(x_lens[b], 1u, P.len_x) : P.len_x;\n"
        "    uint M = P.has_y_lens ? clamp(y_lens[b], 1u, P.len_y) : P.len_y;\n"
        "    uint D = P.dim;\n"
        "    uint i0 = tgid.y * 8u;\n"
        "    uint d0 = tgid.x * 32u;\n"
        "    uint ii = i0 + tid.y;\n"
        "    uint dd = d0 + tid.x;\n"
        "    device const float *xb = x + ulong(b) * P.len_x * D;\n"
        "    device const float *yb = y + ulong(b) * P.len_y * D;\n"
        "    device const float *eb = e_row + ulong(bloc) * P.len_x * P.len_y;\n"
        "    device float *dxb = dx_out + ulong(b) * P.len_x * D;\n"
        "    threadgroup float sE[8][32];\n"
        "    threadgroup float sY[32][33];\n"
        "    float xval = (ii < N && dd < D) ? xb[ulong(ii) * D + dd] : 0.0f;\n"
        "    float acc = 0.0f;\n"
        "    for (uint j0 = 0u; j0 < M; j0 += 32u) {\n"
        "        uint chunk = min(32u, M - j0);\n"
        "        sE[tid.y][tid.x] = (ii < N && tid.x < chunk) ? eb[ulong(ii) * M + j0 + tid.x] : 0.0f;\n"
        "        for (uint r = tid.y; r < chunk; r += 8u) {\n"
        "            sY[r][tid.x] = (dd < D) ? yb[ulong(j0 + r) * D + dd] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (ii < N && dd < D) {\n"
        "            for (uint r = 0u; r < chunk; r++) {\n"
        "                acc = fma(sE[tid.y][r], xval - sY[r][tid.x], acc);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (ii < P.len_x && dd < D) {\n"
        "        dxb[ulong(ii) * D + dd] = (ii < N) ? (2.0f * acc) : 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "// TG-tiled coalesced Soft-DTW dY[b, j, d] = sum_i 2 * E[b, i, j] * (Y[b, j, d] - X[b, i, d]).\n"
        "kernel void seq_sdtw_grad_y(\n"
        "    device const float *x [[buffer(0)]],\n"
        "    device const uint *x_lens [[buffer(1)]],\n"
        "    device const float *y [[buffer(2)]],\n"
        "    device const uint *y_lens [[buffer(3)]],\n"
        "    device const float *e_row [[buffer(4)]],\n"
        "    device float *dy_out [[buffer(5)]],\n"
        "    constant SdtwP &P [[buffer(6)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint3 tid [[thread_position_in_threadgroup]]) {\n"
        "    uint bloc = tgid.z;\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint N = P.has_x_lens ? clamp(x_lens[b], 1u, P.len_x) : P.len_x;\n"
        "    uint M = P.has_y_lens ? clamp(y_lens[b], 1u, P.len_y) : P.len_y;\n"
        "    uint D = P.dim;\n"
        "    uint j0 = tgid.y * 32u;\n"
        "    uint d0 = tgid.x * 32u;\n"
        "    uint dd = d0 + tid.x;\n"
        "    device const float *xb = x + ulong(b) * P.len_x * D;\n"
        "    device const float *yb = y + ulong(b) * P.len_y * D;\n"
        "    device const float *eb = e_row + ulong(bloc) * P.len_x * P.len_y;\n"
        "    device float *dyb = dy_out + ulong(b) * P.len_y * D;\n"
        "    threadgroup float sE[16][33];\n"
        "    threadgroup float sX[16][33];\n"
        "    uint jj0 = j0 + tid.y;\n"
        "    uint jj1 = jj0 + 8u;\n"
        "    uint jj2 = jj0 + 16u;\n"
        "    uint jj3 = jj0 + 24u;\n"
        "    float yv0 = (jj0 < M && dd < D) ? yb[ulong(jj0) * D + dd] : 0.0f;\n"
        "    float yv1 = (jj1 < M && dd < D) ? yb[ulong(jj1) * D + dd] : 0.0f;\n"
        "    float yv2 = (jj2 < M && dd < D) ? yb[ulong(jj2) * D + dd] : 0.0f;\n"
        "    float yv3 = (jj3 < M && dd < D) ? yb[ulong(jj3) * D + dd] : 0.0f;\n"
        "    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;\n"
        "    for (uint i0 = 0u; i0 < N; i0 += 16u) {\n"
        "        uint chunk = min(16u, N - i0);\n"
        "        for (uint r = tid.y; r < chunk; r += 8u) {\n"
        "            sE[r][tid.x] = (j0 + tid.x < M) ? eb[ulong(i0 + r) * M + j0 + tid.x] : 0.0f;\n"
        "            sX[r][tid.x] = (dd < D) ? xb[ulong(i0 + r) * D + dd] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (dd < D) {\n"
        "            for (uint r = 0u; r < chunk; r++) {\n"
        "                float xv = sX[r][tid.x];\n"
        "                a0 = fma(sE[r][tid.y],       yv0 - xv, a0);\n"
        "                a1 = fma(sE[r][tid.y + 8u],  yv1 - xv, a1);\n"
        "                a2 = fma(sE[r][tid.y + 16u], yv2 - xv, a2);\n"
        "                a3 = fma(sE[r][tid.y + 24u], yv3 - xv, a3);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (dd < D) {\n"
        "        if (jj0 < P.len_y) dyb[ulong(jj0) * D + dd] = (jj0 < M) ? (2.0f * a0) : 0.0f;\n"
        "        if (jj1 < P.len_y) dyb[ulong(jj1) * D + dd] = (jj1 < M) ? (2.0f * a1) : 0.0f;\n"
        "        if (jj2 < P.len_y) dyb[ulong(jj2) * D + dd] = (jj2 < M) ? (2.0f * a2) : 0.0f;\n"
        "        if (jj3 < P.len_y) dyb[ulong(jj3) * D + dd] = (jj3 < M) ? (2.0f * a3) : 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Hard DTW (gamma == 0) forward + backtrack + direct dX/dY.\n"
        "kernel void seq_sdtw_hard_bwd(\n"
        "    device const float *x [[buffer(0)]],\n"
        "    device const uint *x_lens [[buffer(1)]],\n"
        "    device const float *y [[buffer(2)]],\n"
        "    device const uint *y_lens [[buffer(3)]],\n"
        "    device const float *c_diag [[buffer(4)]],\n"
        "    device float *r_diag [[buffer(5)]],\n"
        "    device uchar *dir_diag [[buffer(6)]],\n"
        "    device float *dist_out [[buffer(7)]],\n"
        "    device float *dx_out [[buffer(8)]],\n"
        "    device float *dy_out [[buffer(9)]],\n"
        "    constant SdtwP &P [[buffer(10)]],\n"
        "    uint bloc [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint N = P.has_x_lens ? clamp(x_lens[b], 1u, P.len_x) : P.len_x;\n"
        "    uint M = P.has_y_lens ? clamp(y_lens[b], 1u, P.len_y) : P.len_y;\n"
        "    uint D = P.dim;\n"
        "    ulong nm = ulong(P.len_x) * ulong(P.len_y);\n"
        "    device const float *cd = c_diag + ulong(bloc) * nm;\n"
        "    device float *rd = r_diag + ulong(bloc) * nm;\n"
        "    device uchar *dd = dir_diag + ulong(bloc) * nm;\n"
        "    uint n_diag = N + M - 1u;\n"
        "    if (lid == 0u) { rd[0] = cd[0]; dd[0] = 0u; }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    for (uint d = 1u; d < n_diag; d++) {\n"
        "        uint i0 = sdtw_i0(d, M);\n"
        "        uint len = sdtw_len(d, N, M);\n"
        "        uint len1 = sdtw_len(d - 1u, N, M);\n"
        "        int sh_up = int(i0) - int(sdtw_i0(d - 1u, M)) - 1;\n"
        "        uint len2 = (d >= 2u) ? sdtw_len(d - 2u, N, M) : 0u;\n"
        "        int sh_dg = (d >= 2u) ? (int(i0) - int(sdtw_i0(d - 2u, M)) - 1) : 0;\n"
        "        ulong doff = sdtw_doff(d, N, M);\n"
        "        ulong doff1 = sdtw_doff(d - 1u, N, M);\n"
        "        ulong doff2 = (d >= 2u) ? sdtw_doff(d - 2u, N, M) : 0ull;\n"
        "        for (uint k = lid; k < len; k += 256u) {\n"
        "            int ku = int(k) + sh_up;\n"
        "            int kl = ku + 1;\n"
        "            int kd = int(k) + sh_dg;\n"
        "            float vd = (d >= 2u && kd >= 0 && uint(kd) < len2) ? rd[doff2 + uint(kd)] : INFINITY;\n"
        "            float vu = (ku >= 0 && uint(ku) < len1) ? rd[doff1 + uint(ku)] : INFINITY;\n"
        "            float vl = (kl >= 0 && uint(kl) < len1) ? rd[doff1 + uint(kl)] : INFINITY;\n"
        "            float best = vd;\n"
        "            uchar dir = 0u;\n"
        "            if (vu < best) { best = vu; dir = 1u; }\n"
        "            if (vl < best) { best = vl; dir = 2u; }\n"
        "            rd[doff + k] = cd[doff + k] + best;\n"
        "            dd[doff + k] = dir;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device);\n"
        "    }\n"
        "    if (lid == 0u) dist_out[b] = rd[sdtw_doff(n_diag - 1u, N, M)];\n"
        "    if (P.has_dx != 0u) {\n"
        "        device float *dxb = dx_out + ulong(b) * P.len_x * D;\n"
        "        ulong tot = ulong(P.len_x) * D;\n"
        "        for (ulong i = lid; i < tot; i += 256ull) dxb[i] = 0.0f;\n"
        "    }\n"
        "    if (P.has_dy != 0u) {\n"
        "        device float *dyb = dy_out + ulong(b) * P.len_y * D;\n"
        "        ulong tot = ulong(P.len_y) * D;\n"
        "        for (ulong i = lid; i < tot; i += 256ull) dyb[i] = 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (P.has_dx == 0u && P.has_dy == 0u) return;\n"
        "\n"
        "    device const float *xb = x + ulong(b) * P.len_x * D;\n"
        "    device const float *yb = y + ulong(b) * P.len_y * D;\n"
        "    device float *dxb = dx_out + ulong(b) * P.len_x * D;\n"
        "    device float *dyb = dy_out + ulong(b) * P.len_y * D;\n"
        "    uint ii = N - 1u, jj = M - 1u;\n"
        "    for (;;) {\n"
        "        for (uint f = lid; f < D; f += 256u) {\n"
        "            float diff = 2.0f * (xb[ulong(ii) * D + f] - yb[ulong(jj) * D + f]);\n"
        "            if (P.has_dx != 0u) dxb[ulong(ii) * D + f] += diff;\n"
        "            if (P.has_dy != 0u) dyb[ulong(jj) * D + f] -= diff;\n"
        "        }\n"
        "        if (ii == 0u && jj == 0u) break;\n"
        "        uint d = ii + jj;\n"
        "        uint k = ii - sdtw_i0(d, M);\n"
        "        uchar dir = dd[sdtw_doff(d, N, M) + k];\n"
        "        if (dir == 0u && ii > 0u && jj > 0u) { ii--; jj--; }\n"
        "        else if (dir == 1u && ii > 0u) { ii--; }\n"
        "        else if (jj > 0u) { jj--; }\n"
        "        else if (ii > 0u) { ii--; }\n"
        "        else break;\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// MSL Shader Source 2: CRF, Viterbi & CTC Beam Search Kernels (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *seq_crf_beam_metal_source(void)
{
    return
        @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "static inline float logaddexp2_f(float a, float b) {\n"
        "    if (a <= -1e30f) return b;\n"
        "    if (b <= -1e30f) return a;\n"
        "    float m = max(a, b);\n"
        "    float d = -abs(a - b);\n"
        "    float e = exp(d);\n"
        "    return m + (e < 1e-4f ? e : log(1.0f + e));\n"
        "}\n"
        "\n"
        "static inline ulong mix64_u(ulong x) {\n"
        "    x += 0x9E3779B97F4A7C15ull;\n"
        "    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;\n"
        "    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;\n"
        "    return x ^ (x >> 31);\n"
        "}\n"
        "\n"
        "static inline float2 two_sum_add(float2 acc, float x) {\n"
        "    float s = acc.x + x;\n"
        "    float v = s - acc.x;\n"
        "    float e = (acc.x - (s - v)) + (x - v);\n"
        "    return isfinite(s) ? float2(s, acc.y + e) : float2(s, 0.0f);\n"
        "}\n"
        "\n"
        "static inline float4 seq_load_f4(device const float *p, uint i, bool al16) {\n"
        "    if (al16) return ((device const float4 *)p)[i];\n"
        "    uint j = i << 2;\n"
        "    return float4(p[j], p[j + 1u], p[j + 2u], p[j + 3u]);\n"
        "}\n"
        "\n"
        "// ==================== Viterbi Kernels ====================\n"
        "\n"
        "struct CrfP {\n"
        "    uint batch, max_time, num_states;\n"
        "    uint has_start, has_end, has_seq_lens;\n"
        "    uint has_node_marg, has_trans_marg;\n"
        "    uint b_start, b_count, bp_bytes, pad0;\n"
        "};\n"
        "\n"
        "// Fast K <= 32 Viterbi: 2 batch items per 64-thread TG, zero barriers in time loop!\n"
        "kernel void seq_viterbi_tg32(\n"
        "    device const float *emit [[buffer(0)]],\n"
        "    device const float *trans [[buffer(1)]],\n"
        "    device const float *start_tr [[buffer(2)]],\n"
        "    device const float *end_tr [[buffer(3)]],\n"
        "    device const uint *seq_lens [[buffer(4)]],\n"
        "    device uchar *bp_u8 [[buffer(5)]],\n"
        "    device int *path_out [[buffer(6)]],\n"
        "    device float *best_score_out [[buffer(7)]],\n"
        "    constant CrfP &P [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    uint K = P.num_states;\n"
        "    threadgroup float sA[32 * 32];\n"
        "    threadgroup float sEnd[32];\n"
        "    uint kk = K * K;\n"
        "    for (uint i = lid; i < kk; i += 64u) sA[i] = trans[i];\n"
        "    if (lid < K) sEnd[lid] = P.has_end ? end_tr[lid] : 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint bloc = tgid * 2u + sg;\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint T = P.max_time;\n"
        "    uint T_b = P.has_seq_lens ? clamp(seq_lens[b], 1u, T) : T;\n"
        "    device const float *eb = emit + ulong(b) * T * K;\n"
        "    device uchar *bpb = bp_u8 + ulong(bloc) * T * K;\n"
        "    device int *pb = path_out + ulong(b) * T;\n"
        "\n"
        "    float v = (sl < K) ? (eb[sl] + (P.has_start ? start_tr[sl] : 0.0f)) : -INFINITY;\n"
        "    for (uint t = 1u; t < T_b; t++) {\n"
        "        float v0_i = simd_broadcast(v, ushort(0));\n"
        "        float best = (sl < K) ? (v0_i + sA[sl]) : -INFINITY;\n"
        "        uint best_i = 0u;\n"
        "        uint i = 1u;\n"
        "        for (; i + 4u <= K; i += 4u) {\n"
        "            float va = simd_broadcast(v, ushort(i));\n"
        "            float vb = simd_broadcast(v, ushort(i + 1u));\n"
        "            float vc = simd_broadcast(v, ushort(i + 2u));\n"
        "            float vd = simd_broadcast(v, ushort(i + 3u));\n"
        "            if (sl < K) {\n"
        "                float c0 = va + sA[i * K + sl];\n"
        "                if (c0 > best) { best = c0; best_i = i; }\n"
        "                float c1 = vb + sA[(i + 1u) * K + sl];\n"
        "                if (c1 > best) { best = c1; best_i = i + 1u; }\n"
        "                float c2 = vc + sA[(i + 2u) * K + sl];\n"
        "                if (c2 > best) { best = c2; best_i = i + 2u; }\n"
        "                float c3 = vd + sA[(i + 3u) * K + sl];\n"
        "                if (c3 > best) { best = c3; best_i = i + 3u; }\n"
        "            }\n"
        "        }\n"
        "        for (; i < K; i++) {\n"
        "            float vi = simd_broadcast(v, ushort(i));\n"
        "            if (sl < K) {\n"
        "                float cand = vi + sA[i * K + sl];\n"
        "                if (cand > best) { best = cand; best_i = i; }\n"
        "            }\n"
        "        }\n"
        "        if (sl < K) {\n"
        "            bpb[ulong(t) * K + sl] = uchar(best_i);\n"
        "            v = best + eb[ulong(t) * K + sl];\n"
        "        }\n"
        "    }\n"
        "    float term = (sl < K) ? (v + sEnd[sl]) : -INFINITY;\n"
        "    float best_sc = simd_max(term);\n"
        "    uint match_mask = uint(simd_vote::vote_t(simd_ballot(sl < K && term == best_sc)));\n"
        "    uint best_k = (match_mask != 0u) ? ctz(match_mask) : 0u;\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    if (sl == 0u) {\n"
        "        best_score_out[b] = best_sc;\n"
        "        int cur = int(best_k);\n"
        "        pb[T_b - 1u] = cur;\n"
        "        for (uint tr = 1u; tr < T_b; tr++) {\n"
        "            uint t = T_b - tr;\n"
        "            cur = int(bpb[ulong(t) * K + uint(cur)]);\n"
        "            pb[t - 1u] = cur;\n"
        "        }\n"
        "        for (uint t = T_b; t < T; t++) pb[t] = -1;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fast 32 < K <= 128 Viterbi: 4 batch items in lockstep per TG (nt=64 for K<=64 with TG trans, nt=128 for K<=128).\n"
        "kernel void seq_viterbi_b4(\n"
        "    device const float *emit [[buffer(0)]],\n"
        "    device const float *trans [[buffer(1)]],\n"
        "    device const float *start_tr [[buffer(2)]],\n"
        "    device const float *end_tr [[buffer(3)]],\n"
        "    device const uint *seq_lens [[buffer(4)]],\n"
        "    device uchar *bp_u8 [[buffer(5)]],\n"
        "    device int *path_out [[buffer(6)]],\n"
        "    device float *best_score_out [[buffer(7)]],\n"
        "    constant CrfP &P [[buffer(8)]],\n"
        "    threadgroup float *sA [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint nt [[threads_per_threadgroup]]) {\n"
        "    uint K = P.num_states;\n"
        "    uint T = P.max_time;\n"
        "    bool tg_mat = (K <= 64u);\n"
        "    threadgroup float sV0[4][128];\n"
        "    threadgroup float sV1[4][128];\n"
        "    threadgroup float sEnd[128];\n"
        "    threadgroup uint sTb[4];\n"
        "    if (tg_mat) {\n"
        "        uint kk = K * K;\n"
        "        for (uint i = lid; i < kk; i += nt) sA[i] = trans[i];\n"
        "    }\n"
        "    if (lid < K) sEnd[lid] = P.has_end ? end_tr[lid] : 0.0f;\n"
        "    if (lid < 4u) {\n"
        "        uint bl = tgid * 4u + lid;\n"
        "        if (bl < P.b_count) {\n"
        "            uint b = P.b_start + bl;\n"
        "            sTb[lid] = P.has_seq_lens ? clamp(seq_lens[b], 1u, T) : T;\n"
        "        } else {\n"
        "            sTb[lid] = 0u;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint tb0 = sTb[0], tb1 = sTb[1], tb2 = sTb[2], tb3 = sTb[3];\n"
        "    uint T_lim = max(max(tb0, tb1), max(tb2, tb3));\n"
        "    if (T_lim == 0u) return;\n"
        "\n"
        "    uint bl0 = tgid * 4u + 0u, bl1 = tgid * 4u + 1u, bl2 = tgid * 4u + 2u, bl3 = tgid * 4u + 3u;\n"
        "    uint b0 = P.b_start + bl0, b1 = P.b_start + bl1, b2 = P.b_start + bl2, b3 = P.b_start + bl3;\n"
        "    ulong str_e = ulong(T) * K;\n"
        "    device const float *e0 = emit + ulong(b0) * str_e;\n"
        "    device const float *e1 = emit + ulong(b1) * str_e;\n"
        "    device const float *e2 = emit + ulong(b2) * str_e;\n"
        "    device const float *e3 = emit + ulong(b3) * str_e;\n"
        "    device uchar *bp0 = bp_u8 + ulong(bl0) * str_e;\n"
        "    device uchar *bp1 = bp_u8 + ulong(bl1) * str_e;\n"
        "    device uchar *bp2 = bp_u8 + ulong(bl2) * str_e;\n"
        "    device uchar *bp3 = bp_u8 + ulong(bl3) * str_e;\n"
        "\n"
        "    float st_v = (lid < K && P.has_start != 0u) ? start_tr[lid] : 0.0f;\n"
        "    float v0 = (lid < K && tb0 > 0u) ? (e0[lid] + st_v) : -INFINITY;\n"
        "    float v1 = (lid < K && tb1 > 0u) ? (e1[lid] + st_v) : -INFINITY;\n"
        "    float v2 = (lid < K && tb2 > 0u) ? (e2[lid] + st_v) : -INFINITY;\n"
        "    float v3 = (lid < K && tb3 > 0u) ? (e3[lid] + st_v) : -INFINITY;\n"
        "    if (lid < K) {\n"
        "        sV0[0][lid] = v0; sV0[1][lid] = v1; sV0[2][lid] = v2; sV0[3][lid] = v3;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint t = 1u; t < T_lim; t++) {\n"
        "        bool parity = ((t & 1u) != 0u);\n"
        "        if (lid < K) {\n"
        "            float w0 = tg_mat ? sA[lid] : trans[lid];\n"
        "            float m0 = (parity ? sV0[0][0] : sV1[0][0]) + w0;\n"
        "            float m1 = (parity ? sV0[1][0] : sV1[1][0]) + w0;\n"
        "            float m2 = (parity ? sV0[2][0] : sV1[2][0]) + w0;\n"
        "            float m3 = (parity ? sV0[3][0] : sV1[3][0]) + w0;\n"
        "            uint bi0 = 0u, bi1 = 0u, bi2 = 0u, bi3 = 0u;\n"
        "            uint i = 1u;\n"
        "            for (; i + 4u <= K; i += 4u) {\n"
        "                float wa = tg_mat ? sA[i * K + lid] : trans[ulong(i) * K + lid];\n"
        "                float wb = tg_mat ? sA[(i + 1u) * K + lid] : trans[ulong(i + 1u) * K + lid];\n"
        "                float wc = tg_mat ? sA[(i + 2u) * K + lid] : trans[ulong(i + 2u) * K + lid];\n"
        "                float wd = tg_mat ? sA[(i + 3u) * K + lid] : trans[ulong(i + 3u) * K + lid];\n"
        "                float c;\n"
        "                if (parity) {\n"
        "                    c = sV0[0][i] + wa; if (c > m0) { m0 = c; bi0 = i; }\n"
        "                    c = sV0[1][i] + wa; if (c > m1) { m1 = c; bi1 = i; }\n"
        "                    c = sV0[2][i] + wa; if (c > m2) { m2 = c; bi2 = i; }\n"
        "                    c = sV0[3][i] + wa; if (c > m3) { m3 = c; bi3 = i; }\n"
        "                    c = sV0[0][i+1] + wb; if (c > m0) { m0 = c; bi0 = i + 1u; }\n"
        "                    c = sV0[1][i+1] + wb; if (c > m1) { m1 = c; bi1 = i + 1u; }\n"
        "                    c = sV0[2][i+1] + wb; if (c > m2) { m2 = c; bi2 = i + 1u; }\n"
        "                    c = sV0[3][i+1] + wb; if (c > m3) { m3 = c; bi3 = i + 1u; }\n"
        "                    c = sV0[0][i+2] + wc; if (c > m0) { m0 = c; bi0 = i + 2u; }\n"
        "                    c = sV0[1][i+2] + wc; if (c > m1) { m1 = c; bi1 = i + 2u; }\n"
        "                    c = sV0[2][i+2] + wc; if (c > m2) { m2 = c; bi2 = i + 2u; }\n"
        "                    c = sV0[3][i+2] + wc; if (c > m3) { m3 = c; bi3 = i + 2u; }\n"
        "                    c = sV0[0][i+3] + wd; if (c > m0) { m0 = c; bi0 = i + 3u; }\n"
        "                    c = sV0[1][i+3] + wd; if (c > m1) { m1 = c; bi1 = i + 3u; }\n"
        "                    c = sV0[2][i+3] + wd; if (c > m2) { m2 = c; bi2 = i + 3u; }\n"
        "                    c = sV0[3][i+3] + wd; if (c > m3) { m3 = c; bi3 = i + 3u; }\n"
        "                } else {\n"
        "                    c = sV1[0][i] + wa; if (c > m0) { m0 = c; bi0 = i; }\n"
        "                    c = sV1[1][i] + wa; if (c > m1) { m1 = c; bi1 = i; }\n"
        "                    c = sV1[2][i] + wa; if (c > m2) { m2 = c; bi2 = i; }\n"
        "                    c = sV1[3][i] + wa; if (c > m3) { m3 = c; bi3 = i; }\n"
        "                    c = sV1[0][i+1] + wb; if (c > m0) { m0 = c; bi0 = i + 1u; }\n"
        "                    c = sV1[1][i+1] + wb; if (c > m1) { m1 = c; bi1 = i + 1u; }\n"
        "                    c = sV1[2][i+1] + wb; if (c > m2) { m2 = c; bi2 = i + 1u; }\n"
        "                    c = sV1[3][i+1] + wb; if (c > m3) { m3 = c; bi3 = i + 1u; }\n"
        "                    c = sV1[0][i+2] + wc; if (c > m0) { m0 = c; bi0 = i + 2u; }\n"
        "                    c = sV1[1][i+2] + wc; if (c > m1) { m1 = c; bi1 = i + 2u; }\n"
        "                    c = sV1[2][i+2] + wc; if (c > m2) { m2 = c; bi2 = i + 2u; }\n"
        "                    c = sV1[3][i+2] + wc; if (c > m3) { m3 = c; bi3 = i + 2u; }\n"
        "                    c = sV1[0][i+3] + wd; if (c > m0) { m0 = c; bi0 = i + 3u; }\n"
        "                    c = sV1[1][i+3] + wd; if (c > m1) { m1 = c; bi1 = i + 3u; }\n"
        "                    c = sV1[2][i+3] + wd; if (c > m2) { m2 = c; bi2 = i + 3u; }\n"
        "                    c = sV1[3][i+3] + wd; if (c > m3) { m3 = c; bi3 = i + 3u; }\n"
        "                }\n"
        "            }\n"
        "            for (; i < K; i++) {\n"
        "                float w = tg_mat ? sA[i * K + lid] : trans[ulong(i) * K + lid];\n"
        "                float c;\n"
        "                if (parity) {\n"
        "                    c = sV0[0][i] + w; if (c > m0) { m0 = c; bi0 = i; }\n"
        "                    c = sV0[1][i] + w; if (c > m1) { m1 = c; bi1 = i; }\n"
        "                    c = sV0[2][i] + w; if (c > m2) { m2 = c; bi2 = i; }\n"
        "                    c = sV0[3][i] + w; if (c > m3) { m3 = c; bi3 = i; }\n"
        "                } else {\n"
        "                    c = sV1[0][i] + w; if (c > m0) { m0 = c; bi0 = i; }\n"
        "                    c = sV1[1][i] + w; if (c > m1) { m1 = c; bi1 = i; }\n"
        "                    c = sV1[2][i] + w; if (c > m2) { m2 = c; bi2 = i; }\n"
        "                    c = sV1[3][i] + w; if (c > m3) { m3 = c; bi3 = i; }\n"
        "                }\n"
        "            }\n"
        "            ulong toff = ulong(t) * K + lid;\n"
        "            if (t < tb0) { bp0[toff] = uchar(bi0); v0 = m0 + e0[toff]; }\n"
        "            if (t < tb1) { bp1[toff] = uchar(bi1); v1 = m1 + e1[toff]; }\n"
        "            if (t < tb2) { bp2[toff] = uchar(bi2); v2 = m2 + e2[toff]; }\n"
        "            if (t < tb3) { bp3[toff] = uchar(bi3); v3 = m3 + e3[toff]; }\n"
        "            if (parity) {\n"
        "                sV1[0][lid] = v0; sV1[1][lid] = v1; sV1[2][lid] = v2; sV1[3][lid] = v3;\n"
        "            } else {\n"
        "                sV0[0][lid] = v0; sV0[1][lid] = v1; sV0[2][lid] = v2; sV0[3][lid] = v3;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid < K) {\n"
        "        float ev = sEnd[lid];\n"
        "        sV0[0][lid] = v0 + ev; sV0[1][lid] = v1 + ev; sV0[2][lid] = v2 + ev; sV0[3][lid] = v3 + ev;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "    if (lid < 4u) {\n"
        "        uint T_b = sTb[lid];\n"
        "        if (T_b > 0u) {\n"
        "            uint bl = tgid * 4u + lid;\n"
        "            uint b = P.b_start + bl;\n"
        "            float best_sc = sV0[lid][0];\n"
        "            uint best_k = 0u;\n"
        "            for (uint k = 1u; k < K; k++) {\n"
        "                float sc = sV0[lid][k];\n"
        "                if (sc > best_sc) { best_sc = sc; best_k = k; }\n"
        "            }\n"
        "            best_score_out[b] = best_sc;\n"
        "            device uchar *bpb = bp_u8 + ulong(bl) * str_e;\n"
        "            device int *pb = path_out + ulong(b) * T;\n"
        "            int cur = int(best_k);\n"
        "            pb[T_b - 1u] = cur;\n"
        "            for (uint tr = 1u; tr < T_b; tr++) {\n"
        "                uint t = T_b - tr;\n"
        "                cur = int(bpb[ulong(t) * K + uint(cur)]);\n"
        "                pb[t - 1u] = cur;\n"
        "            }\n"
        "            for (uint t = T_b; t < T; t++) pb[t] = -1;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General Viterbi for K > 64 (K = 128, 256, ... arbitrary).\n"
        "kernel void seq_viterbi_gen(\n"
        "    device const float *emit [[buffer(0)]],\n"
        "    device const float *trans [[buffer(1)]],\n"
        "    device const float *start_tr [[buffer(2)]],\n"
        "    device const float *end_tr [[buffer(3)]],\n"
        "    device const uint *seq_lens [[buffer(4)]],\n"
        "    device uchar *bp_raw [[buffer(5)]],\n"
        "    device float *v_dev [[buffer(6)]],\n"
        "    device int *path_out [[buffer(7)]],\n"
        "    device float *best_score_out [[buffer(8)]],\n"
        "    constant CrfP &P [[buffer(9)]],\n"
        "    uint bloc [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]]) {\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint T = P.max_time;\n"
        "    uint K = P.num_states;\n"
        "    uint T_b = P.has_seq_lens ? clamp(seq_lens[b], 1u, T) : T;\n"
        "    device const float *eb = emit + ulong(b) * T * K;\n"
        "    device int *pb = path_out + ulong(b) * T;\n"
        "    bool u8_bp = (P.bp_bytes == 1u);\n"
        "    device uchar *bp8 = bp_raw + ulong(bloc) * T * K;\n"
        "    device uint *bp32 = ((device uint *)bp_raw) + ulong(bloc) * T * K;\n"
        "\n"
        "    threadgroup float sV0[1024];\n"
        "    threadgroup float sV1[1024];\n"
        "    bool use_tg = (K <= 1024u);\n"
        "    device float *dV0 = v_dev + ulong(bloc) * 2ull * K;\n"
        "    device float *dV1 = dV0 + K;\n"
        "\n"
        "    for (uint k = lid; k < K; k += 128u) {\n"
        "        float v0 = eb[k] + (P.has_start ? start_tr[k] : 0.0f);\n"
        "        if (use_tg) sV0[k] = v0; else dV0[k] = v0;\n"
        "    }\n"
        "    threadgroup_barrier(use_tg ? mem_flags::mem_threadgroup : mem_flags::mem_device);\n"
        "\n"
        "    for (uint t = 1u; t < T_b; t++) {\n"
        "        bool parity = ((t & 1u) != 0u);\n"
        "        device const float *em = eb + ulong(t) * K;\n"
        "        for (uint j = lid; j < K; j += 128u) {\n"
        "            float best = (use_tg ? (parity ? sV0[0] : sV1[0]) : (parity ? dV0[0] : dV1[0])) + trans[j];\n"
        "            uint best_i = 0u;\n"
        "            uint i = 1u;\n"
        "            for (; i + 4u <= K; i += 4u) {\n"
        "                float vp0 = use_tg ? (parity ? sV0[i] : sV1[i]) : (parity ? dV0[i] : dV1[i]);\n"
        "                float vp1 = use_tg ? (parity ? sV0[i+1] : sV1[i+1]) : (parity ? dV0[i+1] : dV1[i+1]);\n"
        "                float vp2 = use_tg ? (parity ? sV0[i+2] : sV1[i+2]) : (parity ? dV0[i+2] : dV1[i+2]);\n"
        "                float vp3 = use_tg ? (parity ? sV0[i+3] : sV1[i+3]) : (parity ? dV0[i+3] : dV1[i+3]);\n"
        "                float c0 = vp0 + trans[ulong(i) * K + j];\n"
        "                if (c0 > best) { best = c0; best_i = i; }\n"
        "                float c1 = vp1 + trans[ulong(i + 1u) * K + j];\n"
        "                if (c1 > best) { best = c1; best_i = i + 1u; }\n"
        "                float c2 = vp2 + trans[ulong(i + 2u) * K + j];\n"
        "                if (c2 > best) { best = c2; best_i = i + 2u; }\n"
        "                float c3 = vp3 + trans[ulong(i + 3u) * K + j];\n"
        "                if (c3 > best) { best = c3; best_i = i + 3u; }\n"
        "            }\n"
        "            for (; i < K; i++) {\n"
        "                float vp = use_tg ? (parity ? sV0[i] : sV1[i]) : (parity ? dV0[i] : dV1[i]);\n"
        "                float c = vp + trans[ulong(i) * K + j];\n"
        "                if (c > best) { best = c; best_i = i; }\n"
        "            }\n"
        "            if (u8_bp) bp8[ulong(t) * K + j] = uchar(best_i);\n"
        "            else bp32[ulong(t) * K + j] = best_i;\n"
        "            float nv = best + em[j];\n"
        "            if (use_tg) { if (parity) sV1[j] = nv; else sV0[j] = nv; }\n"
        "            else { if (parity) dV1[j] = nv; else dV0[j] = nv; }\n"
        "        }\n"
        "        threadgroup_barrier(use_tg ? mem_flags::mem_threadgroup : mem_flags::mem_device);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (lid == 0u) {\n"
        "        bool last_p = (((T_b - 1u) & 1u) != 0u);\n"
        "        float best_sc = (use_tg ? (last_p ? sV1[0] : sV0[0]) : (last_p ? dV1[0] : dV0[0])) + (P.has_end ? end_tr[0] : 0.0f);\n"
        "        uint best_k = 0u;\n"
        "        for (uint k = 1u; k < K; k++) {\n"
        "            float vk = use_tg ? (last_p ? sV1[k] : sV0[k]) : (last_p ? dV1[k] : dV0[k]);\n"
        "            float sc = vk + (P.has_end ? end_tr[k] : 0.0f);\n"
        "            if (sc > best_sc) { best_sc = sc; best_k = k; }\n"
        "        }\n"
        "        best_score_out[b] = best_sc;\n"
        "        int cur = int(best_k);\n"
        "        pb[T_b - 1u] = cur;\n"
        "        for (uint tr = 1u; tr < T_b; tr++) {\n"
        "            uint t = T_b - tr;\n"
        "            cur = u8_bp ? int(bp8[ulong(t) * K + uint(cur)]) : int(bp32[ulong(t) * K + uint(cur)]);\n"
        "            pb[t - 1u] = cur;\n"
        "        }\n"
        "        for (uint t = T_b; t < T; t++) pb[t] = -1;\n"
        "    }\n"
        "}\n"
        "\n"
        "// ==================== CRF / HMM Forward-Backward Kernels ====================\n"
        "\n"
        "// Precomputes per-column / per-row max-shifted exponentials of trans[K*K].\n"
        "kernel void seq_crf_prep_trans(\n"
        "    device const float *trans [[buffer(0)]],\n"
        "    device float *col_max [[buffer(1)]],\n"
        "    device float *row_max [[buffer(2)]],\n"
        "    device float *a_col [[buffer(3)]],\n"
        "    device float *a_row_t [[buffer(4)]],\n"
        "    device float *a_exp_max [[buffer(5)]],\n"
        "    device float *meta [[buffer(6)]],\n"
        "    constant CrfP &P [[buffer(7)]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    uint K = P.num_states;\n"
        "    float lmin = INFINITY;\n"
        "    float lmax = -INFINITY;\n"
        "    for (uint j = lid; j < K; j += 256u) {\n"
        "        float cm = -INFINITY;\n"
        "        for (uint i = 0u; i < K; i++) {\n"
        "            float v = trans[ulong(i) * K + j];\n"
        "            if (v > cm || isnan(v)) cm = v;\n"
        "            if (v < lmin || isnan(v)) lmin = v;\n"
        "            if (v > lmax || isnan(v)) lmax = v;\n"
        "        }\n"
        "        col_max[j] = cm;\n"
        "    }\n"
        "    for (uint i = lid; i < K; i += 256u) {\n"
        "        float rm = -INFINITY;\n"
        "        for (uint j = 0u; j < K; j++) {\n"
        "            float v = trans[ulong(i) * K + j];\n"
        "            if (v > rm || isnan(v)) rm = v;\n"
        "        }\n"
        "        row_max[i] = rm;\n"
        "    }\n"
        "    threadgroup float smin[8], smax[8];\n"
        "    lmin = simd_min(lmin);\n"
        "    lmax = simd_max(lmax);\n"
        "    if (sl == 0u) { smin[sg] = lmin; smax[sg] = lmax; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "    if (sg == 0u) {\n"
        "        float mn = (sl < 8u) ? smin[sl] : INFINITY;\n"
        "        float mx = (sl < 8u) ? smax[sl] : -INFINITY;\n"
        "        mn = simd_min(mn);\n"
        "        mx = simd_max(mx);\n"
        "        if (sl == 0u) {\n"
        "            meta[0] = mx;\n"
        "            meta[1] = (isfinite(mn) && isfinite(mx) && (mx - mn <= 30.0f)) ? 1.0f : 0.0f;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    float amax = meta[0];\n"
        "    bool fast_tm = (meta[1] > 0.5f);\n"
        "    ulong kk = ulong(K) * ulong(K);\n"
        "    for (ulong idx = lid; idx < kk; idx += 256ull) {\n"
        "        uint i = uint(idx / K);\n"
        "        uint j = uint(idx - ulong(i) * K);\n"
        "        float v = trans[idx];\n"
        "        float cm = col_max[j];\n"
        "        float rm = row_max[i];\n"
        "        a_col[idx] = (isfinite(cm) && isfinite(v)) ? exp(v - cm) : 0.0f;\n"
        "        a_row_t[ulong(j) * K + i] = (isfinite(rm) && isfinite(v)) ? exp(v - rm) : 0.0f;\n"
        "        a_exp_max[idx] = fast_tm ? exp(v - amax) : 0.0f;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fast K <= 32 CRF forward-backward: 2 items per 64-thread TG, zero stack spill, zero barriers in time loops!\n"
        "kernel void seq_crf_fb_tg32(\n"
        "    device const float *emit [[buffer(0)]],\n"
        "    device const float *trans [[buffer(1)]],\n"
        "    device const float *start_tr [[buffer(2)]],\n"
        "    device const float *end_tr [[buffer(3)]],\n"
        "    device const uint *seq_lens [[buffer(4)]],\n"
        "    device const float *col_max [[buffer(5)]],\n"
        "    device const float *row_max [[buffer(6)]],\n"
        "    device const float *a_col [[buffer(7)]],\n"
        "    device const float *a_row_t [[buffer(8)]],\n"
        "    device const float *a_exp_max [[buffer(9)]],\n"
        "    device const float *meta [[buffer(10)]],\n"
        "    device float *alpha_buf [[buffer(11)]],\n"
        "    device float *log_z_out [[buffer(12)]],\n"
        "    device float *node_marg_out [[buffer(13)]],\n"
        "    device float *tm_part [[buffer(14)]],\n"
        "    device float *u_buf [[buffer(15)]],\n"
        "    device float *v_buf [[buffer(16)]],\n"
        "    constant CrfP &P [[buffer(17)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    uint K = P.num_states;\n"
        "    uint kk = K * K;\n"
        "    threadgroup float sAcol[32 * 32];\n"
        "    threadgroup float sArowT[32 * 32];\n"
        "    threadgroup float sCmax[32];\n"
        "    threadgroup float sRmax[32];\n"
        "    threadgroup float sEnd[32];\n"
        "    for (uint i = lid; i < kk; i += 64u) {\n"
        "        sAcol[i] = a_col[i];\n"
        "        sArowT[i] = a_row_t[i];\n"
        "    }\n"
        "    if (lid < K) {\n"
        "        sCmax[lid] = col_max[lid];\n"
        "        sRmax[lid] = row_max[lid];\n"
        "        sEnd[lid] = P.has_end ? end_tr[lid] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    (void)a_exp_max;\n"
        "\n"
        "    uint bloc = tgid * 2u + sg;\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint T = P.max_time;\n"
        "    uint T_b = P.has_seq_lens ? clamp(seq_lens[b], 1u, T) : T;\n"
        "    bool need_bwd = (P.has_node_marg != 0u || P.has_trans_marg != 0u);\n"
        "    device const float *eb = emit + ulong(b) * T * K;\n"
        "    device float *ab = alpha_buf + ulong(bloc) * T * K;\n"
        "    device float *nmb = node_marg_out + ulong(b) * T * K;\n"
        "\n"
        "    float a = (sl < K) ? (eb[sl] + (P.has_start ? start_tr[sl] : 0.0f)) : -INFINITY;\n"
        "    if (need_bwd && sl < K) ab[sl] = a;\n"
        "\n"
        "    for (uint t = 1u; t < T_b; t++) {\n"
        "        float ma = simd_max(a);\n"
        "        float at = (sl < K && isfinite(ma)) ? exp(a - ma) : 0.0f;\n"
        "        float acc = 0.0f;\n"
        "        uint i = 0u;\n"
        "        for (; i + 4u <= K; i += 4u) {\n"
        "            float t0 = simd_broadcast(at, ushort(i));\n"
        "            float t1 = simd_broadcast(at, ushort(i + 1u));\n"
        "            float t2 = simd_broadcast(at, ushort(i + 2u));\n"
        "            float t3 = simd_broadcast(at, ushort(i + 3u));\n"
        "            if (sl < K) {\n"
        "                acc = fma(t0, sAcol[i * K + sl], acc);\n"
        "                acc = fma(t1, sAcol[(i + 1u) * K + sl], acc);\n"
        "                acc = fma(t2, sAcol[(i + 2u) * K + sl], acc);\n"
        "                acc = fma(t3, sAcol[(i + 3u) * K + sl], acc);\n"
        "            }\n"
        "        }\n"
        "        for (; i < K; i++) {\n"
        "            float ti = simd_broadcast(at, ushort(i));\n"
        "            if (sl < K) acc = fma(ti, sAcol[i * K + sl], acc);\n"
        "        }\n"
        "        float na = -INFINITY;\n"
        "        float em = (sl < K) ? eb[ulong(t) * K + sl] : 0.0f;\n"
        "        bool need_fb = (sl < K) && !(acc > 1e-20f && isfinite(ma) && isfinite(sCmax[sl]));\n"
        "        if (sl < K && !need_fb) {\n"
        "            na = ma + ((em + sCmax[sl]) + log(acc));\n"
        "        }\n"
        "        if (simd_any(need_fb)) {\n"
        "            float m = -INFINITY;\n"
        "            for (uint ii = 0u; ii < K; ii++) {\n"
        "                float ai = simd_broadcast(a, ushort(ii));\n"
        "                if (need_fb) m = max(m, ai + trans[ii * K + sl]);\n"
        "            }\n"
        "            float s = 0.0f;\n"
        "            for (uint ii = 0u; ii < K; ii++) {\n"
        "                float ai = simd_broadcast(a, ushort(ii));\n"
        "                if (need_fb && isfinite(m)) {\n"
        "                    float v = ai + trans[ii * K + sl];\n"
        "                    if (v != -INFINITY) s += exp(v - m);\n"
        "                }\n"
        "            }\n"
        "            if (need_fb) na = isfinite(m) ? (em + m + log(s)) : m;\n"
        "        }\n"
        "        if (sl < K && need_bwd) ab[ulong(t) * K + sl] = na;\n"
        "        a = na;\n"
        "    }\n"
        "    float term = (sl < K) ? (a + sEnd[sl]) : -INFINITY;\n"
        "    float mt = simd_max(term);\n"
        "    float st = (sl < K && isfinite(mt)) ? exp(term - mt) : 0.0f;\n"
        "    float sum_t = simd_sum(st);\n"
        "    float log_z = isfinite(mt) ? (mt + log(sum_t)) : mt;\n"
        "    if (sl == 0u) log_z_out[b] = log_z;\n"
        "    if (!need_bwd) return;\n"
        "\n"
        "    if (P.has_node_marg != 0u) {\n"
        "        for (uint t = T_b; t < T; t++) {\n"
        "            if (sl < K) nmb[ulong(t) * K + sl] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    float amax = meta[0];\n"
        "    bool fast_tm = (meta[1] > 0.5f);\n"
        "    device float *tmb = tm_part + ulong(bloc) * kk;\n"
        "    device float *ub = u_buf + ulong(bloc) * T * K;\n"
        "    device float *vb = v_buf + ulong(bloc) * T * K;\n"
        "    if (P.has_trans_marg != 0u) {\n"
        "        if (fast_tm) {\n"
        "            if (sl < K) { ub[sl] = 0.0f; vb[sl] = 0.0f; }\n"
        "            for (uint t = T_b; t < T; t++) {\n"
        "                if (sl < K) { ub[ulong(t) * K + sl] = 0.0f; vb[ulong(t) * K + sl] = 0.0f; }\n"
        "            }\n"
        "        } else {\n"
        "            for (uint idx = sl; idx < kk; idx += 32u) tmb[idx] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    if (!isfinite(log_z)) {\n"
        "        if (P.has_node_marg != 0u) {\n"
        "            for (uint t = 0u; t < T_b; t++) {\n"
        "                if (sl < K) nmb[ulong(t) * K + sl] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        if (P.has_trans_marg != 0u && fast_tm) {\n"
        "            for (uint t = 1u; t < T_b; t++) {\n"
        "                if (sl < K) { ub[ulong(t) * K + sl] = 0.0f; vb[ulong(t) * K + sl] = 0.0f; }\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float beta = (sl < K) ? sEnd[sl] : -INFINITY;\n"
        "    for (uint tr = 0u; tr < T_b; tr++) {\n"
        "        uint t = T_b - 1u - tr;\n"
        "        if (P.has_node_marg != 0u && sl < K) {\n"
        "            float atv = ab[ulong(t) * K + sl];\n"
        "            nmb[ulong(t) * K + sl] = exp(atv + beta - log_z);\n"
        "        }\n"
        "        if (t == 0u) break;\n"
        "        float ebv = (sl < K) ? (eb[ulong(t) * K + sl] + beta) : -INFINITY;\n"
        "        if (P.has_trans_marg != 0u) {\n"
        "            float apv = (sl < K) ? ab[ulong(t - 1u) * K + sl] : -INFINITY;\n"
        "            if (fast_tm) {\n"
        "                float mapv = simd_max(apv);\n"
        "                if (sl < K) {\n"
        "                    bool ok_m = isfinite(mapv);\n"
        "                    ub[ulong(t) * K + sl] = ok_m ? exp(apv - mapv) : 0.0f;\n"
        "                    vb[ulong(t) * K + sl] = ok_m ? exp(((ebv + mapv) - log_z) + amax) : 0.0f;\n"
        "                }\n"
        "            } else {\n"
        "                for (uint i = 0u; i < K; i++) {\n"
        "                    float ai = simd_broadcast(apv, ushort(i));\n"
        "                    if (sl < K) {\n"
        "                        float lg = ai + trans[i * K + sl] + ebv - log_z;\n"
        "                        if (isfinite(lg) && lg > -88.0f) tmb[i * K + sl] += exp(lg);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float mb = simd_max(ebv);\n"
        "        float bt = (sl < K && isfinite(mb)) ? exp(ebv - mb) : 0.0f;\n"
        "        float acc = 0.0f;\n"
        "        uint j = 0u;\n"
        "        for (; j + 4u <= K; j += 4u) {\n"
        "            float t0 = simd_broadcast(bt, ushort(j));\n"
        "            float t1 = simd_broadcast(bt, ushort(j + 1u));\n"
        "            float t2 = simd_broadcast(bt, ushort(j + 2u));\n"
        "            float t3 = simd_broadcast(bt, ushort(j + 3u));\n"
        "            if (sl < K) {\n"
        "                acc = fma(t0, sArowT[j * K + sl], acc);\n"
        "                acc = fma(t1, sArowT[(j + 1u) * K + sl], acc);\n"
        "                acc = fma(t2, sArowT[(j + 2u) * K + sl], acc);\n"
        "                acc = fma(t3, sArowT[(j + 3u) * K + sl], acc);\n"
        "            }\n"
        "        }\n"
        "        for (; j < K; j++) {\n"
        "            float tj = simd_broadcast(bt, ushort(j));\n"
        "            if (sl < K) acc = fma(tj, sArowT[j * K + sl], acc);\n"
        "        }\n"
        "        float nb = -INFINITY;\n"
        "        bool need_fb = (sl < K) && !(acc > 1e-20f && isfinite(mb) && isfinite(sRmax[sl]));\n"
        "        if (sl < K && !need_fb) {\n"
        "            nb = mb + (sRmax[sl] + log(acc));\n"
        "        }\n"
        "        if (simd_any(need_fb)) {\n"
        "            float m = -INFINITY;\n"
        "            for (uint jj = 0u; jj < K; jj++) {\n"
        "                float ej = simd_broadcast(ebv, ushort(jj));\n"
        "                if (need_fb) m = max(m, trans[sl * K + jj] + ej);\n"
        "            }\n"
        "            float s = 0.0f;\n"
        "            for (uint jj = 0u; jj < K; jj++) {\n"
        "                float ej = simd_broadcast(ebv, ushort(jj));\n"
        "                if (need_fb && isfinite(m)) {\n"
        "                    float v = trans[sl * K + jj] + ej;\n"
        "                    if (v != -INFINITY) s += exp(v - m);\n"
        "                }\n"
        "            }\n"
        "            if (need_fb) nb = isfinite(m) ? (m + log(s)) : m;\n"
        "        }\n"
        "        beta = nb;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Fast 32 < K <= 128 CRF forward-backward: 4 batch items in lockstep per TG, only 2 barriers/step!\n"
        "kernel void seq_crf_fb_b4(\n"
        "    device const float *emit [[buffer(0)]],\n"
        "    device const float *trans [[buffer(1)]],\n"
        "    device const float *start_tr [[buffer(2)]],\n"
        "    device const float *end_tr [[buffer(3)]],\n"
        "    device const uint *seq_lens [[buffer(4)]],\n"
        "    device const float *col_max [[buffer(5)]],\n"
        "    device const float *row_max [[buffer(6)]],\n"
        "    device const float *a_col [[buffer(7)]],\n"
        "    device const float *a_row_t [[buffer(8)]],\n"
        "    device const float *a_exp_max [[buffer(9)]],\n"
        "    device const float *meta [[buffer(10)]],\n"
        "    device float *alpha_buf [[buffer(11)]],\n"
        "    device float *log_z_out [[buffer(12)]],\n"
        "    device float *node_marg_out [[buffer(13)]],\n"
        "    device float *tm_part [[buffer(14)]],\n"
        "    device float *u_buf [[buffer(15)]],\n"
        "    device float *v_buf [[buffer(16)]],\n"
        "    constant CrfP &P [[buffer(17)]],\n"
        "    threadgroup float *sMat [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]],\n"
        "    uint nt [[threads_per_threadgroup]]) {\n"
        "    uint K = P.num_states;\n"
        "    uint T = P.max_time;\n"
        "    uint n_sg = nt >> 5;\n"
        "    bool tg_mat = (K <= 64u);\n"
        "    bool need_bwd = (P.has_node_marg != 0u || P.has_trans_marg != 0u);\n"
        "    (void)a_exp_max;\n"
        "\n"
        "    threadgroup float sTil[4][128];\n"
        "    threadgroup float sPrev[4][128];\n"
        "    threadgroup float sRed[8][4];\n"
        "    threadgroup float sEnd[128];\n"
        "    threadgroup uint sTb[4];\n"
        "\n"
        "    if (tg_mat) {\n"
        "        uint kk = K * K;\n"
        "        for (uint i = lid; i < kk; i += nt) sMat[i] = a_col[i];\n"
        "    }\n"
        "    if (lid < K) sEnd[lid] = P.has_end ? end_tr[lid] : 0.0f;\n"
        "    if (lid < 4u) {\n"
        "        uint bl = tgid * 4u + lid;\n"
        "        if (bl < P.b_count) {\n"
        "            uint b = P.b_start + bl;\n"
        "            sTb[lid] = P.has_seq_lens ? clamp(seq_lens[b], 1u, T) : T;\n"
        "        } else {\n"
        "            sTb[lid] = 0u;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint tb0 = sTb[0], tb1 = sTb[1], tb2 = sTb[2], tb3 = sTb[3];\n"
        "    uint T_lim = max(max(tb0, tb1), max(tb2, tb3));\n"
        "    if (T_lim == 0u) return;\n"
        "\n"
        "    uint bl0 = tgid * 4u + 0u, bl1 = tgid * 4u + 1u, bl2 = tgid * 4u + 2u, bl3 = tgid * 4u + 3u;\n"
        "    uint b0 = P.b_start + bl0, b1 = P.b_start + bl1, b2 = P.b_start + bl2, b3 = P.b_start + bl3;\n"
        "    ulong str_e = ulong(T) * K;\n"
        "    device const float *e0 = emit + ulong(b0) * str_e;\n"
        "    device const float *e1 = emit + ulong(b1) * str_e;\n"
        "    device const float *e2 = emit + ulong(b2) * str_e;\n"
        "    device const float *e3 = emit + ulong(b3) * str_e;\n"
        "    device float *ab0 = alpha_buf + ulong(bl0) * str_e;\n"
        "    device float *ab1 = alpha_buf + ulong(bl1) * str_e;\n"
        "    device float *ab2 = alpha_buf + ulong(bl2) * str_e;\n"
        "    device float *ab3 = alpha_buf + ulong(bl3) * str_e;\n"
        "\n"
        "    float st_v = (lid < K && P.has_start != 0u) ? start_tr[lid] : 0.0f;\n"
        "    float a0 = (lid < K && tb0 > 0u) ? (e0[lid] + st_v) : -INFINITY;\n"
        "    float a1 = (lid < K && tb1 > 0u) ? (e1[lid] + st_v) : -INFINITY;\n"
        "    float a2 = (lid < K && tb2 > 0u) ? (e2[lid] + st_v) : -INFINITY;\n"
        "    float a3 = (lid < K && tb3 > 0u) ? (e3[lid] + st_v) : -INFINITY;\n"
        "    if (need_bwd && lid < K) {\n"
        "        if (tb0 > 0u) ab0[lid] = a0;\n"
        "        if (tb1 > 0u) ab1[lid] = a1;\n"
        "        if (tb2 > 0u) ab2[lid] = a2;\n"
        "        if (tb3 > 0u) ab3[lid] = a3;\n"
        "    }\n"
        "    float cm_k = (lid < K) ? col_max[lid] : -INFINITY;\n"
        "\n"
        "    for (uint t = 1u; t < T_lim; t++) {\n"
        "        float r0 = simd_max(a0), r1 = simd_max(a1), r2 = simd_max(a2), r3 = simd_max(a3);\n"
        "        if (sl == 0u) { sRed[0][sg] = r0; sRed[1][sg] = r1; sRed[2][sg] = r2; sRed[3][sg] = r3; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float ma0 = max(sRed[0][0], sRed[0][1]);\n"
        "        float ma1 = max(sRed[1][0], sRed[1][1]);\n"
        "        float ma2 = max(sRed[2][0], sRed[2][1]);\n"
        "        float ma3 = max(sRed[3][0], sRed[3][1]);\n"
        "        if (n_sg > 2u) {\n"
        "            ma0 = max(ma0, max(sRed[0][2], sRed[0][3]));\n"
        "            ma1 = max(ma1, max(sRed[1][2], sRed[1][3]));\n"
        "            ma2 = max(ma2, max(sRed[2][2], sRed[2][3]));\n"
        "            ma3 = max(ma3, max(sRed[3][2], sRed[3][3]));\n"
        "        }\n"
        "        if (lid < K) {\n"
        "            sPrev[0][lid] = a0; sTil[0][lid] = isfinite(ma0) ? exp(a0 - ma0) : 0.0f;\n"
        "            sPrev[1][lid] = a1; sTil[1][lid] = isfinite(ma1) ? exp(a1 - ma1) : 0.0f;\n"
        "            sPrev[2][lid] = a2; sTil[2][lid] = isfinite(ma2) ? exp(a2 - ma2) : 0.0f;\n"
        "            sPrev[3][lid] = a3; sTil[3][lid] = isfinite(ma3) ? exp(a3 - ma3) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (lid < K) {\n"
        "            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
        "            uint i = 0u;\n"
        "            for (; i + 4u <= K; i += 4u) {\n"
        "                float wa = tg_mat ? sMat[i * K + lid] : a_col[ulong(i) * K + lid];\n"
        "                float wb = tg_mat ? sMat[(i + 1u) * K + lid] : a_col[ulong(i + 1u) * K + lid];\n"
        "                float wc = tg_mat ? sMat[(i + 2u) * K + lid] : a_col[ulong(i + 2u) * K + lid];\n"
        "                float wd = tg_mat ? sMat[(i + 3u) * K + lid] : a_col[ulong(i + 3u) * K + lid];\n"
        "                acc0 = fma(sTil[0][i], wa, acc0); acc1 = fma(sTil[1][i], wa, acc1);\n"
        "                acc2 = fma(sTil[2][i], wa, acc2); acc3 = fma(sTil[3][i], wa, acc3);\n"
        "                acc0 = fma(sTil[0][i+1], wb, acc0); acc1 = fma(sTil[1][i+1], wb, acc1);\n"
        "                acc2 = fma(sTil[2][i+1], wb, acc2); acc3 = fma(sTil[3][i+1], wb, acc3);\n"
        "                acc0 = fma(sTil[0][i+2], wc, acc0); acc1 = fma(sTil[1][i+2], wc, acc1);\n"
        "                acc2 = fma(sTil[2][i+2], wc, acc2); acc3 = fma(sTil[3][i+2], wc, acc3);\n"
        "                acc0 = fma(sTil[0][i+3], wd, acc0); acc1 = fma(sTil[1][i+3], wd, acc1);\n"
        "                acc2 = fma(sTil[2][i+3], wd, acc2); acc3 = fma(sTil[3][i+3], wd, acc3);\n"
        "            }\n"
        "            for (; i < K; i++) {\n"
        "                float w = tg_mat ? sMat[i * K + lid] : a_col[ulong(i) * K + lid];\n"
        "                acc0 = fma(sTil[0][i], w, acc0); acc1 = fma(sTil[1][i], w, acc1);\n"
        "                acc2 = fma(sTil[2][i], w, acc2); acc3 = fma(sTil[3][i], w, acc3);\n"
        "            }\n"
        "            ulong toff = ulong(t) * K + lid;\n"
        "            if (t < tb0) {\n"
        "                float na;\n"
        "                if (acc0 > 1e-20f && isfinite(ma0) && isfinite(cm_k)) na = ma0 + ((e0[toff] + cm_k) + log(acc0));\n"
        "                else {\n"
        "                    float m = -INFINITY;\n"
        "                    for (uint ii = 0u; ii < K; ii++) m = max(m, sPrev[0][ii] + trans[ulong(ii) * K + lid]);\n"
        "                    if (!isfinite(m)) na = m;\n"
        "                    else { float s = 0.0f; for (uint ii = 0u; ii < K; ii++) { float v = sPrev[0][ii] + trans[ulong(ii) * K + lid]; if (v > -1e30f) s += exp(v - m); } na = e0[toff] + m + log(s); }\n"
        "                }\n"
        "                a0 = na; if (need_bwd) ab0[toff] = na;\n"
        "            }\n"
        "            if (t < tb1) {\n"
        "                float na;\n"
        "                if (acc1 > 1e-20f && isfinite(ma1) && isfinite(cm_k)) na = ma1 + ((e1[toff] + cm_k) + log(acc1));\n"
        "                else {\n"
        "                    float m = -INFINITY;\n"
        "                    for (uint ii = 0u; ii < K; ii++) m = max(m, sPrev[1][ii] + trans[ulong(ii) * K + lid]);\n"
        "                    if (!isfinite(m)) na = m;\n"
        "                    else { float s = 0.0f; for (uint ii = 0u; ii < K; ii++) { float v = sPrev[1][ii] + trans[ulong(ii) * K + lid]; if (v > -1e30f) s += exp(v - m); } na = e1[toff] + m + log(s); }\n"
        "                }\n"
        "                a1 = na; if (need_bwd) ab1[toff] = na;\n"
        "            }\n"
        "            if (t < tb2) {\n"
        "                float na;\n"
        "                if (acc2 > 1e-20f && isfinite(ma2) && isfinite(cm_k)) na = ma2 + ((e2[toff] + cm_k) + log(acc2));\n"
        "                else {\n"
        "                    float m = -INFINITY;\n"
        "                    for (uint ii = 0u; ii < K; ii++) m = max(m, sPrev[2][ii] + trans[ulong(ii) * K + lid]);\n"
        "                    if (!isfinite(m)) na = m;\n"
        "                    else { float s = 0.0f; for (uint ii = 0u; ii < K; ii++) { float v = sPrev[2][ii] + trans[ulong(ii) * K + lid]; if (v > -1e30f) s += exp(v - m); } na = e2[toff] + m + log(s); }\n"
        "                }\n"
        "                a2 = na; if (need_bwd) ab2[toff] = na;\n"
        "            }\n"
        "            if (t < tb3) {\n"
        "                float na;\n"
        "                if (acc3 > 1e-20f && isfinite(ma3) && isfinite(cm_k)) na = ma3 + ((e3[toff] + cm_k) + log(acc3));\n"
        "                else {\n"
        "                    float m = -INFINITY;\n"
        "                    for (uint ii = 0u; ii < K; ii++) m = max(m, sPrev[3][ii] + trans[ulong(ii) * K + lid]);\n"
        "                    if (!isfinite(m)) na = m;\n"
        "                    else { float s = 0.0f; for (uint ii = 0u; ii < K; ii++) { float v = sPrev[3][ii] + trans[ulong(ii) * K + lid]; if (v > -1e30f) s += exp(v - m); } na = e3[toff] + m + log(s); }\n"
        "                }\n"
        "                a3 = na; if (need_bwd) ab3[toff] = na;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // Compute log_z for all 4 items.\n"
        "    float ev_k = (lid < K) ? sEnd[lid] : 0.0f;\n"
        "    float tm0 = (lid < K && tb0 > 0u) ? (a0 + ev_k) : -INFINITY;\n"
        "    float tm1 = (lid < K && tb1 > 0u) ? (a1 + ev_k) : -INFINITY;\n"
        "    float tm2 = (lid < K && tb2 > 0u) ? (a2 + ev_k) : -INFINITY;\n"
        "    float tm3 = (lid < K && tb3 > 0u) ? (a3 + ev_k) : -INFINITY;\n"
        "    float rm0 = simd_max(tm0), rm1 = simd_max(tm1), rm2 = simd_max(tm2), rm3 = simd_max(tm3);\n"
        "    if (sl == 0u) { sRed[0][sg] = rm0; sRed[1][sg] = rm1; sRed[2][sg] = rm2; sRed[3][sg] = rm3; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float mt0 = max(sRed[0][0], sRed[0][1]);\n"
        "    float mt1 = max(sRed[1][0], sRed[1][1]);\n"
        "    float mt2 = max(sRed[2][0], sRed[2][1]);\n"
        "    float mt3 = max(sRed[3][0], sRed[3][1]);\n"
        "    if (n_sg > 2u) {\n"
        "        mt0 = max(mt0, max(sRed[0][2], sRed[0][3]));\n"
        "        mt1 = max(mt1, max(sRed[1][2], sRed[1][3]));\n"
        "        mt2 = max(mt2, max(sRed[2][2], sRed[2][3]));\n"
        "        mt3 = max(mt3, max(sRed[3][2], sRed[3][3]));\n"
        "    }\n"
        "    float sm0 = simd_sum((lid < K && tb0 > 0u && isfinite(mt0)) ? exp(tm0 - mt0) : 0.0f);\n"
        "    float sm1 = simd_sum((lid < K && tb1 > 0u && isfinite(mt1)) ? exp(tm1 - mt1) : 0.0f);\n"
        "    float sm2 = simd_sum((lid < K && tb2 > 0u && isfinite(mt2)) ? exp(tm2 - mt2) : 0.0f);\n"
        "    float sm3 = simd_sum((lid < K && tb3 > 0u && isfinite(mt3)) ? exp(tm3 - mt3) : 0.0f);\n"
        "    if (sl == 0u) { sRed[4][sg] = sm0; sRed[5][sg] = sm1; sRed[6][sg] = sm2; sRed[7][sg] = sm3; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float st0 = sRed[4][0] + sRed[4][1] + (n_sg > 2u ? (sRed[4][2] + sRed[4][3]) : 0.0f);\n"
        "    float st1 = sRed[5][0] + sRed[5][1] + (n_sg > 2u ? (sRed[5][2] + sRed[5][3]) : 0.0f);\n"
        "    float st2 = sRed[6][0] + sRed[6][1] + (n_sg > 2u ? (sRed[6][2] + sRed[6][3]) : 0.0f);\n"
        "    float st3 = sRed[7][0] + sRed[7][1] + (n_sg > 2u ? (sRed[7][2] + sRed[7][3]) : 0.0f);\n"
        "    float lz0 = isfinite(mt0) ? (mt0 + log(st0)) : mt0;\n"
        "    float lz1 = isfinite(mt1) ? (mt1 + log(st1)) : mt1;\n"
        "    float lz2 = isfinite(mt2) ? (mt2 + log(st2)) : mt2;\n"
        "    float lz3 = isfinite(mt3) ? (mt3 + log(st3)) : mt3;\n"
        "    if (lid == 0u) {\n"
        "        if (tb0 > 0u) log_z_out[b0] = lz0;\n"
        "        if (tb1 > 0u) log_z_out[b1] = lz1;\n"
        "        if (tb2 > 0u) log_z_out[b2] = lz2;\n"
        "        if (tb3 > 0u) log_z_out[b3] = lz3;\n"
        "    }\n"
        "    if (!need_bwd) return;\n"
        "\n"
        "    float amax = meta[0];\n"
        "    bool fast_tm = (meta[1] > 0.5f);\n"
        "    ulong kk = ulong(K) * ulong(K);\n"
        "    device float *nm0 = node_marg_out + ulong(b0) * str_e;\n"
        "    device float *nm1 = node_marg_out + ulong(b1) * str_e;\n"
        "    device float *nm2 = node_marg_out + ulong(b2) * str_e;\n"
        "    device float *nm3 = node_marg_out + ulong(b3) * str_e;\n"
        "    device float *u0 = u_buf + ulong(bl0) * str_e, *v0b = v_buf + ulong(bl0) * str_e;\n"
        "    device float *u1 = u_buf + ulong(bl1) * str_e, *v1b = v_buf + ulong(bl1) * str_e;\n"
        "    device float *u2 = u_buf + ulong(bl2) * str_e, *v2b = v_buf + ulong(bl2) * str_e;\n"
        "    device float *u3 = u_buf + ulong(bl3) * str_e, *v3b = v_buf + ulong(bl3) * str_e;\n"
        "    bool ok0 = (tb0 > 0u && isfinite(lz0));\n"
        "    bool ok1 = (tb1 > 0u && isfinite(lz1));\n"
        "    bool ok2 = (tb2 > 0u && isfinite(lz2));\n"
        "    bool ok3 = (tb3 > 0u && isfinite(lz3));\n"
        "\n"
        "    if (P.has_node_marg != 0u && lid < K) {\n"
        "        if (tb0 > 0u) for (uint t = ok0 ? tb0 : 0u; t < T; t++) nm0[ulong(t) * K + lid] = 0.0f;\n"
        "        if (tb1 > 0u) for (uint t = ok1 ? tb1 : 0u; t < T; t++) nm1[ulong(t) * K + lid] = 0.0f;\n"
        "        if (tb2 > 0u) for (uint t = ok2 ? tb2 : 0u; t < T; t++) nm2[ulong(t) * K + lid] = 0.0f;\n"
        "        if (tb3 > 0u) for (uint t = ok3 ? tb3 : 0u; t < T; t++) nm3[ulong(t) * K + lid] = 0.0f;\n"
        "    }\n"
        "    if (P.has_trans_marg != 0u) {\n"
        "        if (fast_tm) {\n"
        "            if (lid < K) {\n"
        "                if (tb0 > 0u) { u0[lid] = 0.0f; v0b[lid] = 0.0f; for (uint t = ok0 ? tb0 : 1u; t < T; t++) { u0[ulong(t) * K + lid] = 0.0f; v0b[ulong(t) * K + lid] = 0.0f; } }\n"
        "                if (tb1 > 0u) { u1[lid] = 0.0f; v1b[lid] = 0.0f; for (uint t = ok1 ? tb1 : 1u; t < T; t++) { u1[ulong(t) * K + lid] = 0.0f; v1b[ulong(t) * K + lid] = 0.0f; } }\n"
        "                if (tb2 > 0u) { u2[lid] = 0.0f; v2b[lid] = 0.0f; for (uint t = ok2 ? tb2 : 1u; t < T; t++) { u2[ulong(t) * K + lid] = 0.0f; v2b[ulong(t) * K + lid] = 0.0f; } }\n"
        "                if (tb3 > 0u) { u3[lid] = 0.0f; v3b[lid] = 0.0f; for (uint t = ok3 ? tb3 : 1u; t < T; t++) { u3[ulong(t) * K + lid] = 0.0f; v3b[ulong(t) * K + lid] = 0.0f; } }\n"
        "            }\n"
        "        } else {\n"
        "            if (tb0 > 0u) for (ulong idx = lid; idx < kk; idx += nt) tm_part[ulong(bl0) * kk + idx] = 0.0f;\n"
        "            if (tb1 > 0u) for (ulong idx = lid; idx < kk; idx += nt) tm_part[ulong(bl1) * kk + idx] = 0.0f;\n"
        "            if (tb2 > 0u) for (ulong idx = lid; idx < kk; idx += nt) tm_part[ulong(bl2) * kk + idx] = 0.0f;\n"
        "            if (tb3 > 0u) for (ulong idx = lid; idx < kk; idx += nt) tm_part[ulong(bl3) * kk + idx] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    if (!ok0 && !ok1 && !ok2 && !ok3) return;\n"
        "\n"
        "    if (tg_mat) {\n"
        "        for (uint i = lid; i < uint(kk); i += nt) sMat[i] = a_row_t[i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "\n"
        "    float bt0 = (lid < K && ok0) ? ev_k : -INFINITY;\n"
        "    float bt1 = (lid < K && ok1) ? ev_k : -INFINITY;\n"
        "    float bt2 = (lid < K && ok2) ? ev_k : -INFINITY;\n"
        "    float bt3 = (lid < K && ok3) ? ev_k : -INFINITY;\n"
        "    float rm_k = (lid < K) ? row_max[lid] : -INFINITY;\n"
        "\n"
        "    for (uint tr = 0u; tr < T_lim; tr++) {\n"
        "        uint t = T_lim - 1u - tr;\n"
        "        ulong toff = ulong(t) * K + lid;\n"
        "        if (P.has_node_marg != 0u && lid < K) {\n"
        "            if (ok0 && t < tb0) nm0[toff] = exp(ab0[toff] + bt0 - lz0);\n"
        "            if (ok1 && t < tb1) nm1[toff] = exp(ab1[toff] + bt1 - lz1);\n"
        "            if (ok2 && t < tb2) nm2[toff] = exp(ab2[toff] + bt2 - lz2);\n"
        "            if (ok3 && t < tb3) nm3[toff] = exp(ab3[toff] + bt3 - lz3);\n"
        "        }\n"
        "        if (t == 0u) break;\n"
        "\n"
        "        float eb0 = (lid < K && ok0 && t < tb0) ? (e0[toff] + bt0) : -INFINITY;\n"
        "        float eb1 = (lid < K && ok1 && t < tb1) ? (e1[toff] + bt1) : -INFINITY;\n"
        "        float eb2 = (lid < K && ok2 && t < tb2) ? (e2[toff] + bt2) : -INFINITY;\n"
        "        float eb3 = (lid < K && ok3 && t < tb3) ? (e3[toff] + bt3) : -INFINITY;\n"
        "        float ap0 = -INFINITY, ap1 = -INFINITY, ap2 = -INFINITY, ap3 = -INFINITY;\n"
        "        if (P.has_trans_marg != 0u && fast_tm && lid < K) {\n"
        "            ulong poff = ulong(t - 1u) * K + lid;\n"
        "            if (ok0 && t < tb0) ap0 = ab0[poff];\n"
        "            if (ok1 && t < tb1) ap1 = ab1[poff];\n"
        "            if (ok2 && t < tb2) ap2 = ab2[poff];\n"
        "            if (ok3 && t < tb3) ap3 = ab3[poff];\n"
        "        }\n"
        "        float re0 = simd_max(eb0), re1 = simd_max(eb1), re2 = simd_max(eb2), re3 = simd_max(eb3);\n"
        "        if (sl == 0u) { sRed[0][sg] = re0; sRed[1][sg] = re1; sRed[2][sg] = re2; sRed[3][sg] = re3; }\n"
        "        if (P.has_trans_marg != 0u && fast_tm) {\n"
        "            float ra0 = simd_max(ap0), ra1 = simd_max(ap1), ra2 = simd_max(ap2), ra3 = simd_max(ap3);\n"
        "            if (sl == 0u) { sRed[4][sg] = ra0; sRed[5][sg] = ra1; sRed[6][sg] = ra2; sRed[7][sg] = ra3; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        float me0 = max(sRed[0][0], sRed[0][1]);\n"
        "        float me1 = max(sRed[1][0], sRed[1][1]);\n"
        "        float me2 = max(sRed[2][0], sRed[2][1]);\n"
        "        float me3 = max(sRed[3][0], sRed[3][1]);\n"
        "        if (n_sg > 2u) {\n"
        "            me0 = max(me0, max(sRed[0][2], sRed[0][3]));\n"
        "            me1 = max(me1, max(sRed[1][2], sRed[1][3]));\n"
        "            me2 = max(me2, max(sRed[2][2], sRed[2][3]));\n"
        "            me3 = max(me3, max(sRed[3][2], sRed[3][3]));\n"
        "        }\n"
        "        if (P.has_trans_marg != 0u && fast_tm && lid < K) {\n"
        "            float mp0 = max(sRed[4][0], sRed[4][1]);\n"
        "            float mp1 = max(sRed[5][0], sRed[5][1]);\n"
        "            float mp2 = max(sRed[6][0], sRed[6][1]);\n"
        "            float mp3 = max(sRed[7][0], sRed[7][1]);\n"
        "            if (n_sg > 2u) {\n"
        "                mp0 = max(mp0, max(sRed[4][2], sRed[4][3]));\n"
        "                mp1 = max(mp1, max(sRed[5][2], sRed[5][3]));\n"
        "                mp2 = max(mp2, max(sRed[6][2], sRed[6][3]));\n"
        "                mp3 = max(mp3, max(sRed[7][2], sRed[7][3]));\n"
        "            }\n"
        "            if (ok0 && t < tb0) { bool f = isfinite(mp0); u0[toff] = f ? exp(ap0 - mp0) : 0.0f; v0b[toff] = f ? exp(((eb0 + mp0) - lz0) + amax) : 0.0f; }\n"
        "            if (ok1 && t < tb1) { bool f = isfinite(mp1); u1[toff] = f ? exp(ap1 - mp1) : 0.0f; v1b[toff] = f ? exp(((eb1 + mp1) - lz1) + amax) : 0.0f; }\n"
        "            if (ok2 && t < tb2) { bool f = isfinite(mp2); u2[toff] = f ? exp(ap2 - mp2) : 0.0f; v2b[toff] = f ? exp(((eb2 + mp2) - lz2) + amax) : 0.0f; }\n"
        "            if (ok3 && t < tb3) { bool f = isfinite(mp3); u3[toff] = f ? exp(ap3 - mp3) : 0.0f; v3b[toff] = f ? exp(((eb3 + mp3) - lz3) + amax) : 0.0f; }\n"
        "        }\n"
        "        if (lid < K) {\n"
        "            sPrev[0][lid] = eb0; sTil[0][lid] = isfinite(me0) ? exp(eb0 - me0) : 0.0f;\n"
        "            sPrev[1][lid] = eb1; sTil[1][lid] = isfinite(me1) ? exp(eb1 - me1) : 0.0f;\n"
        "            sPrev[2][lid] = eb2; sTil[2][lid] = isfinite(me2) ? exp(eb2 - me2) : 0.0f;\n"
        "            sPrev[3][lid] = eb3; sTil[3][lid] = isfinite(me3) ? exp(eb3 - me3) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        if (P.has_trans_marg != 0u && !fast_tm && lid < K) {\n"
        "            ulong pbase = ulong(t - 1u) * K;\n"
        "            if (ok0 && t < tb0) {\n"
        "                device float *tmb = tm_part + ulong(bl0) * kk;\n"
        "                for (uint i = 0u; i < K; i++) { float lg = ab0[pbase + i] + trans[ulong(i) * K + lid] + eb0 - lz0; if (isfinite(lg) && lg > -88.0f) tmb[ulong(i) * K + lid] += exp(lg); }\n"
        "            }\n"
        "            if (ok1 && t < tb1) {\n"
        "                device float *tmb = tm_part + ulong(bl1) * kk;\n"
        "                for (uint i = 0u; i < K; i++) { float lg = ab1[pbase + i] + trans[ulong(i) * K + lid] + eb1 - lz1; if (isfinite(lg) && lg > -88.0f) tmb[ulong(i) * K + lid] += exp(lg); }\n"
        "            }\n"
        "            if (ok2 && t < tb2) {\n"
        "                device float *tmb = tm_part + ulong(bl2) * kk;\n"
        "                for (uint i = 0u; i < K; i++) { float lg = ab2[pbase + i] + trans[ulong(i) * K + lid] + eb2 - lz2; if (isfinite(lg) && lg > -88.0f) tmb[ulong(i) * K + lid] += exp(lg); }\n"
        "            }\n"
        "            if (ok3 && t < tb3) {\n"
        "                device float *tmb = tm_part + ulong(bl3) * kk;\n"
        "                for (uint i = 0u; i < K; i++) { float lg = ab3[pbase + i] + trans[ulong(i) * K + lid] + eb3 - lz3; if (isfinite(lg) && lg > -88.0f) tmb[ulong(i) * K + lid] += exp(lg); }\n"
        "            }\n"
        "        }\n"
        "\n"
        "        if (lid < K) {\n"
        "            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;\n"
        "            uint j = 0u;\n"
        "            for (; j + 4u <= K; j += 4u) {\n"
        "                float wa = tg_mat ? sMat[j * K + lid] : a_row_t[ulong(j) * K + lid];\n"
        "                float wb = tg_mat ? sMat[(j + 1u) * K + lid] : a_row_t[ulong(j + 1u) * K + lid];\n"
        "                float wc = tg_mat ? sMat[(j + 2u) * K + lid] : a_row_t[ulong(j + 2u) * K + lid];\n"
        "                float wd = tg_mat ? sMat[(j + 3u) * K + lid] : a_row_t[ulong(j + 3u) * K + lid];\n"
        "                acc0 = fma(sTil[0][j], wa, acc0); acc1 = fma(sTil[1][j], wa, acc1);\n"
        "                acc2 = fma(sTil[2][j], wa, acc2); acc3 = fma(sTil[3][j], wa, acc3);\n"
        "                acc0 = fma(sTil[0][j+1], wb, acc0); acc1 = fma(sTil[1][j+1], wb, acc1);\n"
        "                acc2 = fma(sTil[2][j+1], wb, acc2); acc3 = fma(sTil[3][j+1], wb, acc3);\n"
        "                acc0 = fma(sTil[0][j+2], wc, acc0); acc1 = fma(sTil[1][j+2], wc, acc1);\n"
        "                acc2 = fma(sTil[2][j+2], wc, acc2); acc3 = fma(sTil[3][j+2], wc, acc3);\n"
        "                acc0 = fma(sTil[0][j+3], wd, acc0); acc1 = fma(sTil[1][j+3], wd, acc1);\n"
        "                acc2 = fma(sTil[2][j+3], wd, acc2); acc3 = fma(sTil[3][j+3], wd, acc3);\n"
        "            }\n"
        "            for (; j < K; j++) {\n"
        "                float w = tg_mat ? sMat[j * K + lid] : a_row_t[ulong(j) * K + lid];\n"
        "                acc0 = fma(sTil[0][j], w, acc0); acc1 = fma(sTil[1][j], w, acc1);\n"
        "                acc2 = fma(sTil[2][j], w, acc2); acc3 = fma(sTil[3][j], w, acc3);\n"
        "            }\n"
        "            if (ok0 && t < tb0) {\n"
        "                if (acc0 > 1e-20f && isfinite(me0) && isfinite(rm_k)) bt0 = me0 + (rm_k + log(acc0));\n"
        "                else {\n"
        "                    float m = -INFINITY;\n"
        "                    for (uint jj = 0u; jj < K; jj++) m = max(m, trans[ulong(lid) * K + jj] + sPrev[0][jj]);\n"
        "                    if (!isfinite(m)) bt0 = m;\n"
        "                    else { float s = 0.0f; for (uint jj = 0u; jj < K; jj++) { float v = trans[ulong(lid) * K + jj] + sPrev[0][jj]; if (v > -1e30f) s += exp(v - m); } bt0 = m + log(s); }\n"
        "                }\n"
        "            }\n"
        "            if (ok1 && t < tb1) {\n"
        "                if (acc1 > 1e-20f && isfinite(me1) && isfinite(rm_k)) bt1 = me1 + (rm_k + log(acc1));\n"
        "                else {\n"
        "                    float m = -INFINITY;\n"
        "                    for (uint jj = 0u; jj < K; jj++) m = max(m, trans[ulong(lid) * K + jj] + sPrev[1][jj]);\n"
        "                    if (!isfinite(m)) bt1 = m;\n"
        "                    else { float s = 0.0f; for (uint jj = 0u; jj < K; jj++) { float v = trans[ulong(lid) * K + jj] + sPrev[1][jj]; if (v > -1e30f) s += exp(v - m); } bt1 = m + log(s); }\n"
        "                }\n"
        "            }\n"
        "            if (ok2 && t < tb2) {\n"
        "                if (acc2 > 1e-20f && isfinite(me2) && isfinite(rm_k)) bt2 = me2 + (rm_k + log(acc2));\n"
        "                else {\n"
        "                    float m = -INFINITY;\n"
        "                    for (uint jj = 0u; jj < K; jj++) m = max(m, trans[ulong(lid) * K + jj] + sPrev[2][jj]);\n"
        "                    if (!isfinite(m)) bt2 = m;\n"
        "                    else { float s = 0.0f; for (uint jj = 0u; jj < K; jj++) { float v = trans[ulong(lid) * K + jj] + sPrev[2][jj]; if (v > -1e30f) s += exp(v - m); } bt2 = m + log(s); }\n"
        "                }\n"
        "            }\n"
        "            if (ok3 && t < tb3) {\n"
        "                if (acc3 > 1e-20f && isfinite(me3) && isfinite(rm_k)) bt3 = me3 + (rm_k + log(acc3));\n"
        "                else {\n"
        "                    float m = -INFINITY;\n"
        "                    for (uint jj = 0u; jj < K; jj++) m = max(m, trans[ulong(lid) * K + jj] + sPrev[3][jj]);\n"
        "                    if (!isfinite(m)) bt3 = m;\n"
        "                    else { float s = 0.0f; for (uint jj = 0u; jj < K; jj++) { float v = trans[ulong(lid) * K + jj] + sPrev[3][jj]; if (v > -1e30f) s += exp(v - m); } bt3 = m + log(s); }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General K > 128 CRF forward-backward (128 threads/TG, compact 6 KiB TG SRAM).\n"
        "kernel void seq_crf_fb_gen(\n"
        "    device const float *emit [[buffer(0)]],\n"
        "    device const float *trans [[buffer(1)]],\n"
        "    device const float *start_tr [[buffer(2)]],\n"
        "    device const float *end_tr [[buffer(3)]],\n"
        "    device const uint *seq_lens [[buffer(4)]],\n"
        "    device const float *col_max [[buffer(5)]],\n"
        "    device const float *row_max [[buffer(6)]],\n"
        "    device const float *a_col [[buffer(7)]],\n"
        "    device const float *a_row_t [[buffer(8)]],\n"
        "    device const float *a_exp_max [[buffer(9)]],\n"
        "    device const float *meta [[buffer(10)]],\n"
        "    device float *alpha_buf [[buffer(11)]],\n"
        "    device float *work_dev [[buffer(12)]],\n"
        "    device float *log_z_out [[buffer(13)]],\n"
        "    device float *node_marg_out [[buffer(14)]],\n"
        "    device float *tm_part [[buffer(15)]],\n"
        "    device float *u_buf [[buffer(16)]],\n"
        "    device float *v_buf [[buffer(17)]],\n"
        "    constant CrfP &P [[buffer(18)]],\n"
        "    uint bloc [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint T = P.max_time;\n"
        "    uint K = P.num_states;\n"
        "    uint T_b = P.has_seq_lens ? clamp(seq_lens[b], 1u, T) : T;\n"
        "    bool need_bwd = (P.has_node_marg != 0u || P.has_trans_marg != 0u);\n"
        "    device const float *eb = emit + ulong(b) * T * K;\n"
        "    device float *ab = alpha_buf + ulong(bloc) * T * K;\n"
        "    device float *nmb = node_marg_out + ulong(b) * T * K;\n"
        "    (void)a_exp_max;\n"
        "\n"
        "    threadgroup float sV0[512];      // 2 KiB\n"
        "    threadgroup float sV1[512];      // 2 KiB\n"
        "    threadgroup float sTil[512];     // 2 KiB\n"
        "    threadgroup float sRed[4];\n"
        "    bool tg_vec = (K <= 512u);\n"
        "    device float *dV0 = work_dev + ulong(bloc) * 3ull * K;\n"
        "    device float *dV1 = dV0 + K;\n"
        "    device float *dTil = dV1 + K;\n"
        "\n"
        "    for (uint k = lid; k < K; k += 128u) {\n"
        "        float v0 = eb[k] + (P.has_start ? start_tr[k] : 0.0f);\n"
        "        if (tg_vec) sV0[k] = v0; else dV0[k] = v0;\n"
        "        if (need_bwd) ab[k] = v0;\n"
        "    }\n"
        "    threadgroup_barrier(tg_vec ? mem_flags::mem_threadgroup : mem_flags::mem_device);\n"
        "\n"
        "    for (uint t = 1u; t < T_b; t++) {\n"
        "        bool parity = ((t & 1u) != 0u);\n"
        "        float lmax = -INFINITY;\n"
        "        for (uint i = lid; i < K; i += 128u) {\n"
        "            float vp = tg_vec ? (parity ? sV0[i] : sV1[i]) : (parity ? dV0[i] : dV1[i]);\n"
        "            lmax = max(lmax, vp);\n"
        "        }\n"
        "        lmax = simd_max(lmax);\n"
        "        if (sl == 0u) sRed[sg] = lmax;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float ma = max(max(sRed[0], sRed[1]), max(sRed[2], sRed[3]));\n"
        "        for (uint i = lid; i < K; i += 128u) {\n"
        "            float vp = tg_vec ? (parity ? sV0[i] : sV1[i]) : (parity ? dV0[i] : dV1[i]);\n"
        "            float tv = isfinite(ma) ? exp(vp - ma) : 0.0f;\n"
        "            if (tg_vec) sTil[i] = tv; else dTil[i] = tv;\n"
        "        }\n"
        "        threadgroup_barrier(tg_vec ? mem_flags::mem_threadgroup : mem_flags::mem_device);\n"
        "\n"
        "        device const float *em = eb + ulong(t) * K;\n"
        "        for (uint j = lid; j < K; j += 128u) {\n"
        "            float acc = 0.0f;\n"
        "            uint i = 0u;\n"
        "            for (; i + 4u <= K; i += 4u) {\n"
        "                float t0 = tg_vec ? sTil[i] : dTil[i];\n"
        "                float t1 = tg_vec ? sTil[i+1] : dTil[i+1];\n"
        "                float t2 = tg_vec ? sTil[i+2] : dTil[i+2];\n"
        "                float t3 = tg_vec ? sTil[i+3] : dTil[i+3];\n"
        "                acc = fma(t0, a_col[ulong(i) * K + j], acc);\n"
        "                acc = fma(t1, a_col[ulong(i + 1u) * K + j], acc);\n"
        "                acc = fma(t2, a_col[ulong(i + 2u) * K + j], acc);\n"
        "                acc = fma(t3, a_col[ulong(i + 3u) * K + j], acc);\n"
        "            }\n"
        "            for (; i < K; i++) {\n"
        "                float ti = tg_vec ? sTil[i] : dTil[i];\n"
        "                acc = fma(ti, a_col[ulong(i) * K + j], acc);\n"
        "            }\n"
        "            float cm = col_max[j];\n"
        "            float na;\n"
        "            if (acc > 1e-20f && isfinite(ma) && isfinite(cm)) {\n"
        "                na = ma + ((em[j] + cm) + log(acc));\n"
        "            } else {\n"
        "                float m = -INFINITY;\n"
        "                for (uint ii = 0u; ii < K; ii++) {\n"
        "                    float vp = tg_vec ? (parity ? sV0[ii] : sV1[ii]) : (parity ? dV0[ii] : dV1[ii]);\n"
        "                    m = max(m, vp + trans[ulong(ii) * K + j]);\n"
        "                }\n"
        "                if (!isfinite(m)) na = m;\n"
        "                else {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint ii = 0u; ii < K; ii++) {\n"
        "                        float vp = tg_vec ? (parity ? sV0[ii] : sV1[ii]) : (parity ? dV0[ii] : dV1[ii]);\n"
        "                        float v = vp + trans[ulong(ii) * K + j];\n"
        "                        if (v > -1e30f) s += exp(v - m);\n"
        "                    }\n"
        "                    na = em[j] + m + log(s);\n"
        "                }\n"
        "            }\n"
        "            if (tg_vec) { if (parity) sV1[j] = na; else sV0[j] = na; }\n"
        "            else { if (parity) dV1[j] = na; else dV0[j] = na; }\n"
        "            if (need_bwd) ab[ulong(t) * K + j] = na;\n"
        "        }\n"
        "        threadgroup_barrier(tg_vec ? mem_flags::mem_threadgroup : mem_flags::mem_device);\n"
        "    }\n"
        "\n"
        "    // Compute log_z.\n"
        "    bool last_p = (((T_b - 1u) & 1u) != 0u);\n"
        "    float lmax = -INFINITY;\n"
        "    for (uint k = lid; k < K; k += 128u) {\n"
        "        float vk = tg_vec ? (last_p ? sV1[k] : sV0[k]) : (last_p ? dV1[k] : dV0[k]);\n"
        "        lmax = max(lmax, vk + (P.has_end ? end_tr[k] : 0.0f));\n"
        "    }\n"
        "    lmax = simd_max(lmax);\n"
        "    if (sl == 0u) sRed[sg] = lmax;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float mt = max(max(sRed[0], sRed[1]), max(sRed[2], sRed[3]));\n"
        "    float lsum = 0.0f;\n"
        "    for (uint k = lid; k < K; k += 128u) {\n"
        "        float vk = tg_vec ? (last_p ? sV1[k] : sV0[k]) : (last_p ? dV1[k] : dV0[k]);\n"
        "        float tv = vk + (P.has_end ? end_tr[k] : 0.0f);\n"
        "        if (isfinite(mt)) lsum += exp(tv - mt);\n"
        "    }\n"
        "    lsum = simd_sum(lsum);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sl == 0u) sRed[sg] = lsum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float sum_t = (sRed[0] + sRed[1]) + (sRed[2] + sRed[3]);\n"
        "    float log_z = isfinite(mt) ? (mt + log(sum_t)) : mt;\n"
        "    if (lid == 0u) log_z_out[b] = log_z;\n"
        "    if (!need_bwd) return;\n"
        "\n"
        "    if (P.has_node_marg != 0u) {\n"
        "        for (uint t = T_b; t < T; t++) {\n"
        "            for (uint k = lid; k < K; k += 128u) nmb[ulong(t) * K + k] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    ulong kk = ulong(K) * ulong(K);\n"
        "    float amax = meta[0];\n"
        "    bool fast_tm = (meta[1] > 0.5f);\n"
        "    device float *tmb = tm_part + ulong(bloc) * kk;\n"
        "    device float *ub = u_buf + ulong(bloc) * T * K;\n"
        "    device float *vb = v_buf + ulong(bloc) * T * K;\n"
        "    if (P.has_trans_marg != 0u) {\n"
        "        if (fast_tm) {\n"
        "            for (uint k = lid; k < K; k += 128u) { ub[k] = 0.0f; vb[k] = 0.0f; }\n"
        "            for (uint t = T_b; t < T; t++) {\n"
        "                for (uint k = lid; k < K; k += 128u) {\n"
        "                    ub[ulong(t) * K + k] = 0.0f;\n"
        "                    vb[ulong(t) * K + k] = 0.0f;\n"
        "                }\n"
        "            }\n"
        "        } else {\n"
        "            for (ulong idx = lid; idx < kk; idx += 128ull) tmb[idx] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    if (!isfinite(log_z)) {\n"
        "        if (P.has_node_marg != 0u) {\n"
        "            for (uint t = 0u; t < T_b; t++) {\n"
        "                for (uint k = lid; k < K; k += 128u) nmb[ulong(t) * K + k] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        if (P.has_trans_marg != 0u && fast_tm) {\n"
        "            for (uint t = 1u; t < T_b; t++) {\n"
        "                for (uint k = lid; k < K; k += 128u) {\n"
        "                    ub[ulong(t) * K + k] = 0.0f;\n"
        "                    vb[ulong(t) * K + k] = 0.0f;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    for (uint k = lid; k < K; k += 128u) {\n"
        "        float bv = P.has_end ? end_tr[k] : 0.0f;\n"
        "        if (tg_vec) sV0[k] = bv; else dV0[k] = bv;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "\n"
        "    for (uint tr = 0u; tr < T_b; tr++) {\n"
        "        uint t = T_b - 1u - tr;\n"
        "        bool parity = ((tr & 1u) != 0u);\n"
        "        device const float *at = ab + ulong(t) * K;\n"
        "        if (P.has_node_marg != 0u) {\n"
        "            device float *dst = nmb + ulong(t) * K;\n"
        "            for (uint k = lid; k < K; k += 128u) {\n"
        "                float bv = tg_vec ? (parity ? sV1[k] : sV0[k]) : (parity ? dV1[k] : dV0[k]);\n"
        "                dst[k] = exp(at[k] + bv - log_z);\n"
        "            }\n"
        "        }\n"
        "        if (t == 0u) break;\n"
        "\n"
        "        device const float *em = eb + ulong(t) * K;\n"
        "        float mb = -INFINITY;\n"
        "        for (uint j = lid; j < K; j += 128u) {\n"
        "            float bv = tg_vec ? (parity ? sV1[j] : sV0[j]) : (parity ? dV1[j] : dV0[j]);\n"
        "            float ebv = em[j] + bv;\n"
        "            if (tg_vec) sTil[j] = ebv; else dTil[j] = ebv;\n"
        "            mb = max(mb, ebv);\n"
        "        }\n"
        "        mb = simd_max(mb);\n"
        "        if (sl == 0u) sRed[sg] = mb;\n"
        "        threadgroup_barrier(tg_vec ? mem_flags::mem_threadgroup : mem_flags::mem_device);\n"
        "        float max_eb = max(max(sRed[0], sRed[1]), max(sRed[2], sRed[3]));\n"
        "\n"
        "        if (P.has_trans_marg != 0u) {\n"
        "            device const float *ap = ab + ulong(t - 1u) * K;\n"
        "            if (fast_tm) {\n"
        "                float ma = -INFINITY;\n"
        "                for (uint i = lid; i < K; i += 128u) ma = max(ma, ap[i]);\n"
        "                ma = simd_max(ma);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (sl == 0u) sRed[sg] = ma;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                float mapv = max(max(sRed[0], sRed[1]), max(sRed[2], sRed[3]));\n"
        "                device float *ud = ub + ulong(t) * K;\n"
        "                device float *vd = vb + ulong(t) * K;\n"
        "                bool ok_m = isfinite(mapv);\n"
        "                for (uint k = lid; k < K; k += 128u) {\n"
        "                    float ebv = tg_vec ? sTil[k] : dTil[k];\n"
        "                    ud[k] = ok_m ? exp(ap[k] - mapv) : 0.0f;\n"
        "                    vd[k] = ok_m ? exp(((ebv + mapv) - log_z) + amax) : 0.0f;\n"
        "                }\n"
        "            } else {\n"
        "                for (uint j = lid; j < K; j += 128u) {\n"
        "                    float ebv = tg_vec ? sTil[j] : dTil[j];\n"
        "                    for (uint i = 0u; i < K; i++) {\n"
        "                        float lg = ap[i] + trans[ulong(i) * K + j] + ebv - log_z;\n"
        "                        if (isfinite(lg) && lg > -88.0f) tmb[ulong(i) * K + j] += exp(lg);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "\n"
        "        threadgroup_barrier(tg_vec ? mem_flags::mem_threadgroup : mem_flags::mem_device);\n"
        "        for (uint j = lid; j < K; j += 128u) {\n"
        "            float ebv = tg_vec ? sTil[j] : dTil[j];\n"
        "            float tv = isfinite(max_eb) ? exp(ebv - max_eb) : 0.0f;\n"
        "            if (tg_vec) sTil[j] = tv; else dTil[j] = tv;\n"
        "        }\n"
        "        threadgroup_barrier(tg_vec ? mem_flags::mem_threadgroup : mem_flags::mem_device);\n"
        "\n"
        "        for (uint i = lid; i < K; i += 128u) {\n"
        "            float acc = 0.0f;\n"
        "            uint j = 0u;\n"
        "            for (; j + 4u <= K; j += 4u) {\n"
        "                float t0 = tg_vec ? sTil[j] : dTil[j];\n"
        "                float t1 = tg_vec ? sTil[j+1] : dTil[j+1];\n"
        "                float t2 = tg_vec ? sTil[j+2] : dTil[j+2];\n"
        "                float t3 = tg_vec ? sTil[j+3] : dTil[j+3];\n"
        "                acc = fma(t0, a_row_t[ulong(j) * K + i], acc);\n"
        "                acc = fma(t1, a_row_t[ulong(j + 1u) * K + i], acc);\n"
        "                acc = fma(t2, a_row_t[ulong(j + 2u) * K + i], acc);\n"
        "                acc = fma(t3, a_row_t[ulong(j + 3u) * K + i], acc);\n"
        "            }\n"
        "            for (; j < K; j++) {\n"
        "                float tj = tg_vec ? sTil[j] : dTil[j];\n"
        "                acc = fma(tj, a_row_t[ulong(j) * K + i], acc);\n"
        "            }\n"
        "            float rm = row_max[i];\n"
        "            float nb;\n"
        "            if (acc > 1e-20f && isfinite(max_eb) && isfinite(rm)) {\n"
        "                nb = max_eb + (rm + log(acc));\n"
        "            } else {\n"
        "                float m = -INFINITY;\n"
        "                for (uint jj = 0u; jj < K; jj++) {\n"
        "                    float bv = tg_vec ? (parity ? sV1[jj] : sV0[jj]) : (parity ? dV1[jj] : dV0[jj]);\n"
        "                    m = max(m, trans[ulong(i) * K + jj] + em[jj] + bv);\n"
        "                }\n"
        "                if (!isfinite(m)) nb = m;\n"
        "                else {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint jj = 0u; jj < K; jj++) {\n"
        "                        float bv = tg_vec ? (parity ? sV1[jj] : sV0[jj]) : (parity ? dV1[jj] : dV0[jj]);\n"
        "                        float v = trans[ulong(i) * K + jj] + em[jj] + bv;\n"
        "                        if (v > -1e30f) s += exp(v - m);\n"
        "                    }\n"
        "                    nb = m + log(s);\n"
        "                }\n"
        "            }\n"
        "            if (tg_vec) { if (parity) sV0[i] = nb; else sV1[i] = nb; }\n"
        "            else { if (parity) dV0[i] = nb; else dV1[i] = nb; }\n"
        "        }\n"
        "        threadgroup_barrier(tg_vec ? mem_flags::mem_threadgroup : mem_flags::mem_device);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Split-F 32x32 TG-tiled GEMM for CRF transition marginals (U^T @ V * a_exp_max).\n"
        "kernel void seq_crf_tm_gemm(\n"
        "    device const float *u_buf [[buffer(0)]],\n"
        "    device const float *v_buf [[buffer(1)]],\n"
        "    device const float *a_exp_max [[buffer(2)]],\n"
        "    device const float *meta [[buffer(3)]],\n"
        "    device float *tm_part [[buffer(4)]],\n"
        "    constant CrfP &P [[buffer(5)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint3 tid [[thread_position_in_threadgroup]]) {\n"
        "    if (meta[1] <= 0.5f) return;\n"
        "    uint K = P.num_states;\n"
        "    uint split_k = P.bp_bytes;\n"
        "    uint sid = tgid.z;\n"
        "    if (sid >= split_k) return;\n"
        "    uint i0 = tgid.y * 32u;\n"
        "    uint j0 = tgid.x * 32u;\n"
        "    ulong nf = ulong(P.b_count) * ulong(P.max_time);\n"
        "    ulong f_start = (nf * ulong(sid)) / ulong(split_k);\n"
        "    ulong f_end = (nf * ulong(sid + 1u)) / ulong(split_k);\n"
        "    threadgroup float sU[32][33];\n"
        "    threadgroup float sV[32][33];\n"
        "    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;\n"
        "    uint ty0 = tid.y, ty1 = tid.y + 16u;\n"
        "    uint tx0 = tid.x, tx1 = tid.x + 16u;\n"
        "    for (ulong f0 = f_start; f0 < f_end; f0 += 32ull) {\n"
        "        uint chunk = uint(min(32ull, f_end - f0));\n"
        "        for (uint rf = 0u; rf < 2u; rf++) {\n"
        "            uint r = tid.y + rf * 16u;\n"
        "            bool ok_r = (r < chunk);\n"
        "            ulong base = (f0 + r) * ulong(K);\n"
        "            sU[r][tx0] = (ok_r && i0 + tx0 < K) ? u_buf[base + i0 + tx0] : 0.0f;\n"
        "            sU[r][tx1] = (ok_r && i0 + tx1 < K) ? u_buf[base + i0 + tx1] : 0.0f;\n"
        "            sV[r][tx0] = (ok_r && j0 + tx0 < K) ? v_buf[base + j0 + tx0] : 0.0f;\n"
        "            sV[r][tx1] = (ok_r && j0 + tx1 < K) ? v_buf[base + j0 + tx1] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint r = 0u; r < chunk; r++) {\n"
        "            float u0 = sU[r][ty0];\n"
        "            float u1 = sU[r][ty1];\n"
        "            float v0 = sV[r][tx0];\n"
        "            float v1 = sV[r][tx1];\n"
        "            c00 = fma(u0, v0, c00);\n"
        "            c01 = fma(u0, v1, c01);\n"
        "            c10 = fma(u1, v0, c10);\n"
        "            c11 = fma(u1, v1, c11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    ulong kk = ulong(K) * ulong(K);\n"
        "    device float *dst = tm_part + ulong(sid) * kk;\n"
        "    if (i0 + ty0 < K && j0 + tx0 < K) { ulong idx = ulong(i0 + ty0) * K + (j0 + tx0); dst[idx] = c00 * a_exp_max[idx]; }\n"
        "    if (i0 + ty0 < K && j0 + tx1 < K) { ulong idx = ulong(i0 + ty0) * K + (j0 + tx1); dst[idx] = c01 * a_exp_max[idx]; }\n"
        "    if (i0 + ty1 < K && j0 + tx0 < K) { ulong idx = ulong(i0 + ty1) * K + (j0 + tx0); dst[idx] = c10 * a_exp_max[idx]; }\n"
        "    if (i0 + ty1 < K && j0 + tx1 < K) { ulong idx = ulong(i0 + ty1) * K + (j0 + tx1); dst[idx] = c11 * a_exp_max[idx]; }\n"
        "}\n"
        "\n"
        "// Exact TwoSum reduction of per-batch or split-F transition marginals into trans_marg[K*K].\n"
        "kernel void seq_crf_tm_reduce(\n"
        "    device const float *tm_part [[buffer(0)]],\n"
        "    device float *trans_marg_out [[buffer(1)]],\n"
        "    device const float *meta [[buffer(2)]],\n"
        "    constant CrfP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    ulong kk = ulong(P.num_states) * ulong(P.num_states);\n"
        "    if (ulong(gid) >= kk) return;\n"
        "    uint n_parts = (meta[1] > 0.5f) ? P.bp_bytes : P.b_count;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint b = 0u; b < n_parts; b++) {\n"
        "        acc = two_sum_add(acc, tm_part[ulong(b) * kk + gid]);\n"
        "    }\n"
        "    trans_marg_out[gid] = acc.x + acc.y;\n"
        "}\n"
        "\n"
        "// ==================== CTC Prefix Beam Search Kernels ====================\n"
        "\n"
        "struct BeamP {\n"
        "    uint batch, max_time, vocab_size, blank_id;\n"
        "    uint beam_width, top_k, max_out_len, input_is_log_probs;\n"
        "    uint eff_m_nb, has_in_lens, b_start, b_count;\n"
        "    uint align_flags, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "// Pass 1: per-(b,t) fused log-softmax + exact top-M_nb non-blank pruning (lowest-id tie-break).\n"
        "kernel void seq_beam_topk_f32(\n"
        "    device const float *logits [[buffer(0)]],\n"
        "    device const uint *in_lens [[buffer(1)]],\n"
        "    device float *blank_lp [[buffer(2)]],\n"
        "    device float *top_vals [[buffer(3)]],\n"
        "    device int *top_ids [[buffer(4)]],\n"
        "    constant BeamP &P [[buffer(5)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    uint t = tgid.x;\n"
        "    uint bloc = tgid.y;\n"
        "    if (bloc >= P.b_count || t >= P.max_time) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint T_b = P.has_in_lens ? min(in_lens[b], P.max_time) : P.max_time;\n"
        "    if (t >= T_b) return;\n"
        "\n"
        "    uint V = P.vocab_size;\n"
        "    uint M = P.eff_m_nb;\n"
        "    device const float *src = logits + (ulong(b) * P.max_time + t) * V;\n"
        "    ulong out_base = (ulong(bloc) * P.max_time + t) * M;\n"
        "    device float *ov = top_vals + out_base;\n"
        "    device int *oi = top_ids + out_base;\n"
        "\n"
        "    threadgroup float sbuf[8];\n"
        "    threadgroup uint sidx[8];\n"
        "    threadgroup atomic_uint hist[8][64];\n"
        "    threadgroup uint cut_bin_s;\n"
        "    threadgroup uint cut_tot_s;\n"
        "    threadgroup float cand_v[512];\n"
        "    threadgroup uint cand_id[512];\n"
        "    threadgroup atomic_uint cand_cnt;\n"
        "    threadgroup float pv_s;\n"
        "    threadgroup uint pid_s;\n"
        "    float lse = 0.0f;\n"
        "    float rmax = -INFINITY;\n"
        "    uint v4 = V >> 2;\n"
        "    bool src_al16 = ((P.align_flags & 1u) != 0u);\n"
        "    {\n"
        "        float lmax = -INFINITY;\n"
        "        for (uint i = lid; i < v4; i += 256u) {\n"
        "            float4 x = seq_load_f4(src, i, src_al16);\n"
        "            lmax = max(lmax, max(max(x.x, x.y), max(x.z, x.w)));\n"
        "        }\n"
        "        for (uint i = (v4 << 2) + lid; i < V; i += 256u) lmax = max(lmax, src[i]);\n"
        "        lmax = simd_max(lmax);\n"
        "        if (sl == 0u) sbuf[sg] = lmax;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            float v = (sl < 8u) ? sbuf[sl] : -INFINITY;\n"
        "            v = simd_max(v);\n"
        "            if (sl == 0u) sbuf[0] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        rmax = sbuf[0];\n"
        "    }\n"
        "\n"
        "    // 8-bank per-simdgroup 64-bin quantile histogram + coalesced float4 sum_exp.\n"
        "    for (uint h = lid; h < 512u; h += 256u) {\n"
        "        atomic_store_explicit(&hist[h >> 6][h & 63u], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float lsum = 0.0f;\n"
        "    float hmin = rmax - 7.875f;\n"
        "    if (P.input_is_log_probs == 0u) {\n"
        "        for (uint i = lid; i < v4; i += 256u) {\n"
        "            float4 x = seq_load_f4(src, i, src_al16);\n"
        "            float4 e = exp(x - rmax);\n"
        "            lsum += (e.x + e.y) + (e.z + e.w);\n"
        "            uint base = i << 2;\n"
        "            if (x.x > hmin && base != P.blank_id) {\n"
        "                float d = (rmax - x.x) * 8.0f;\n"
        "                if (isfinite(d) && d < 63.0f) atomic_fetch_add_explicit(&hist[sg][d <= 0.0f ? 0u : uint(d)], 1u, memory_order_relaxed);\n"
        "            }\n"
        "            if (x.y > hmin && base + 1u != P.blank_id) {\n"
        "                float d = (rmax - x.y) * 8.0f;\n"
        "                if (isfinite(d) && d < 63.0f) atomic_fetch_add_explicit(&hist[sg][d <= 0.0f ? 0u : uint(d)], 1u, memory_order_relaxed);\n"
        "            }\n"
        "            if (x.z > hmin && base + 2u != P.blank_id) {\n"
        "                float d = (rmax - x.z) * 8.0f;\n"
        "                if (isfinite(d) && d < 63.0f) atomic_fetch_add_explicit(&hist[sg][d <= 0.0f ? 0u : uint(d)], 1u, memory_order_relaxed);\n"
        "            }\n"
        "            if (x.w > hmin && base + 3u != P.blank_id) {\n"
        "                float d = (rmax - x.w) * 8.0f;\n"
        "                if (isfinite(d) && d < 63.0f) atomic_fetch_add_explicit(&hist[sg][d <= 0.0f ? 0u : uint(d)], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        for (uint i = (v4 << 2) + lid; i < V; i += 256u) {\n"
        "            float x = src[i];\n"
        "            lsum += exp(x - rmax);\n"
        "            if (x > hmin && i != P.blank_id) {\n"
        "                float d = (rmax - x) * 8.0f;\n"
        "                if (isfinite(d) && d < 63.0f) atomic_fetch_add_explicit(&hist[sg][d <= 0.0f ? 0u : uint(d)], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        lsum = simd_sum(lsum);\n"
        "        if (sl == 0u) sbuf[sg] = lsum;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            float v = (sl < 8u) ? sbuf[sl] : 0.0f;\n"
        "            v = simd_sum(v);\n"
        "            if (sl == 0u) sbuf[0] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        lse = rmax + log(sbuf[0]);\n"
        "    } else {\n"
        "        for (uint i = lid; i < v4; i += 256u) {\n"
        "            float4 x = seq_load_f4(src, i, src_al16);\n"
        "            uint base = i << 2;\n"
        "            if (x.x > hmin && base != P.blank_id) {\n"
        "                float d = (rmax - x.x) * 8.0f;\n"
        "                if (isfinite(d) && d < 63.0f) atomic_fetch_add_explicit(&hist[sg][d <= 0.0f ? 0u : uint(d)], 1u, memory_order_relaxed);\n"
        "            }\n"
        "            if (x.y > hmin && base + 1u != P.blank_id) {\n"
        "                float d = (rmax - x.y) * 8.0f;\n"
        "                if (isfinite(d) && d < 63.0f) atomic_fetch_add_explicit(&hist[sg][d <= 0.0f ? 0u : uint(d)], 1u, memory_order_relaxed);\n"
        "            }\n"
        "            if (x.z > hmin && base + 2u != P.blank_id) {\n"
        "                float d = (rmax - x.z) * 8.0f;\n"
        "                if (isfinite(d) && d < 63.0f) atomic_fetch_add_explicit(&hist[sg][d <= 0.0f ? 0u : uint(d)], 1u, memory_order_relaxed);\n"
        "            }\n"
        "            if (x.w > hmin && base + 3u != P.blank_id) {\n"
        "                float d = (rmax - x.w) * 8.0f;\n"
        "                if (isfinite(d) && d < 63.0f) atomic_fetch_add_explicit(&hist[sg][d <= 0.0f ? 0u : uint(d)], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        for (uint i = (v4 << 2) + lid; i < V; i += 256u) {\n"
        "            float x = src[i];\n"
        "            if (x > hmin && i != P.blank_id) {\n"
        "                float d = (rmax - x) * 8.0f;\n"
        "                if (isfinite(d) && d < 63.0f) atomic_fetch_add_explicit(&hist[sg][d <= 0.0f ? 0u : uint(d)], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) blank_lp[ulong(bloc) * P.max_time + t] = src[P.blank_id] - lse;\n"
        "\n"
        "    // Reduce 8 banks across 63 bins and find cutoff bin containing >= M items.\n"
        "    if (lid < 63u) {\n"
        "        uint s = 0u;\n"
        "        for (uint b8 = 0u; b8 < 8u; b8++) s += atomic_load_explicit(&hist[b8][lid], memory_order_relaxed);\n"
        "        atomic_store_explicit(&hist[0][lid], s, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        uint acc = 0u;\n"
        "        uint cb = 63u;\n"
        "        for (uint bi = 0u; bi < 63u; bi++) {\n"
        "            acc += atomic_load_explicit(&hist[0][bi], memory_order_relaxed);\n"
        "            if (acc >= M) { cb = bi; break; }\n"
        "        }\n"
        "        cut_bin_s = cb;\n"
        "        cut_tot_s = (cb < 63u) ? acc : (V > 0u ? V - 1u : 0u);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    if (cut_bin_s < 63u && cut_tot_s <= 512u && isfinite(rmax)) {\n"
        "        if (lid == 0u) atomic_store_explicit(&cand_cnt, 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint cb = cut_bin_s;\n"
        "        float thr = rmax - float(cb + 1u) * 0.125f - 1e-5f;\n"
        "        for (uint i = lid; i < v4; i += 256u) {\n"
        "            float4 x = seq_load_f4(src, i, src_al16);\n"
        "            uint base = i << 2;\n"
        "            if (x.x >= thr && base != P.blank_id) {\n"
        "                float d = (rmax - x.x) * 8.0f;\n"
        "                if (isfinite(d) && (d <= 0.0f ? 0u : uint(d)) <= cb) {\n"
        "                    uint pos = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);\n"
        "                    if (pos < 512u) { cand_v[pos] = x.x; cand_id[pos] = base; }\n"
        "                }\n"
        "            }\n"
        "            if (x.y >= thr && base + 1u != P.blank_id) {\n"
        "                float d = (rmax - x.y) * 8.0f;\n"
        "                if (isfinite(d) && (d <= 0.0f ? 0u : uint(d)) <= cb) {\n"
        "                    uint pos = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);\n"
        "                    if (pos < 512u) { cand_v[pos] = x.y; cand_id[pos] = base + 1u; }\n"
        "                }\n"
        "            }\n"
        "            if (x.z >= thr && base + 2u != P.blank_id) {\n"
        "                float d = (rmax - x.z) * 8.0f;\n"
        "                if (isfinite(d) && (d <= 0.0f ? 0u : uint(d)) <= cb) {\n"
        "                    uint pos = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);\n"
        "                    if (pos < 512u) { cand_v[pos] = x.z; cand_id[pos] = base + 2u; }\n"
        "                }\n"
        "            }\n"
        "            if (x.w >= thr && base + 3u != P.blank_id) {\n"
        "                float d = (rmax - x.w) * 8.0f;\n"
        "                if (isfinite(d) && (d <= 0.0f ? 0u : uint(d)) <= cb) {\n"
        "                    uint pos = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);\n"
        "                    if (pos < 512u) { cand_v[pos] = x.w; cand_id[pos] = base + 3u; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        for (uint i = (v4 << 2) + lid; i < V; i += 256u) {\n"
        "            if (i == P.blank_id) continue;\n"
        "            float x = src[i];\n"
        "            if (x >= thr) {\n"
        "                float d = (rmax - x) * 8.0f;\n"
        "                if (isfinite(d) && (d <= 0.0f ? 0u : uint(d)) <= cb) {\n"
        "                    uint pos = atomic_fetch_add_explicit(&cand_cnt, 1u, memory_order_relaxed);\n"
        "                    if (pos < 512u) { cand_v[pos] = x; cand_id[pos] = i; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint n = min(atomic_load_explicit(&cand_cnt, memory_order_relaxed), 512u);\n"
        "        // Exact parallel M-step argmax in TG SRAM (lowest-id tie-break).\n"
        "        for (uint k = 0u; k < M; k++) {\n"
        "            float bv = -INFINITY;\n"
        "            uint bi = 0xFFFFFFFFu;\n"
        "            uint bpos = 0xFFFFFFFFu;\n"
        "            for (uint p = lid; p < n; p += 256u) {\n"
        "                uint cid = cand_id[p];\n"
        "                if (cid == 0xFFFFFFFFu) continue;\n"
        "                float cv = cand_v[p];\n"
        "                if (bi == 0xFFFFFFFFu || cv > bv || (cv == bv && cid < bi)) {\n"
        "                    bv = cv; bi = cid; bpos = p;\n"
        "                }\n"
        "            }\n"
        "            float smx = simd_max(bi == 0xFFFFFFFFu ? -INFINITY : bv);\n"
        "            uint cid_m = (bi != 0xFFFFFFFFu && bv == smx) ? bi : 0xFFFFFFFFu;\n"
        "            uint win_id = simd_min(cid_m);\n"
        "            if (sl == 0u) { sbuf[sg] = smx; sidx[sg] = win_id; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid == 0u) {\n"
        "                float gv = -INFINITY;\n"
        "                uint gi = 0xFFFFFFFFu;\n"
        "                for (uint s = 0u; s < 8u; s++) {\n"
        "                    if (sidx[s] == 0xFFFFFFFFu) continue;\n"
        "                    if (gi == 0xFFFFFFFFu || sbuf[s] > gv || (sbuf[s] == gv && sidx[s] < gi)) {\n"
        "                        gv = sbuf[s]; gi = sidx[s];\n"
        "                    }\n"
        "                }\n"
        "                ov[k] = gv - lse;\n"
        "                oi[k] = int(gi);\n"
        "                sidx[0] = gi;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (bpos != 0xFFFFFFFFu && bi == sidx[0]) cand_id[bpos] = 0xFFFFFFFFu;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    } else {\n"
        "        // Exact fallback for dense ties / non-finite rows: iterative scan with (prev_v, prev_id) bound.\n"
        "        if (lid == 0u) { pv_s = INFINITY; pid_s = 0u; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = 0u; k < M; k++) {\n"
        "            float pv = pv_s;\n"
        "            uint pid = pid_s;\n"
        "            float bv = -INFINITY;\n"
        "            uint bi = 0xFFFFFFFFu;\n"
        "            for (uint i = lid; i < V; i += 256u) {\n"
        "                if (i == P.blank_id) continue;\n"
        "                float cv = src[i];\n"
        "                if (k > 0u) {\n"
        "                    if (cv > pv || (cv == pv && i <= pid)) continue;\n"
        "                }\n"
        "                if (bi == 0xFFFFFFFFu || cv > bv || (cv == bv && i < bi)) {\n"
        "                    bv = cv; bi = i;\n"
        "                }\n"
        "            }\n"
        "            float smx = simd_max(bi == 0xFFFFFFFFu ? -INFINITY : bv);\n"
        "            uint cid_m = (bi != 0xFFFFFFFFu && bv == smx) ? bi : 0xFFFFFFFFu;\n"
        "            uint win_id = simd_min(cid_m);\n"
        "            if (sl == 0u) { sbuf[sg] = smx; sidx[sg] = win_id; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid == 0u) {\n"
        "                float gv = -INFINITY;\n"
        "                uint gi = 0xFFFFFFFFu;\n"
        "                for (uint s = 0u; s < 8u; s++) {\n"
        "                    if (sidx[s] == 0xFFFFFFFFu) continue;\n"
        "                    if (gi == 0xFFFFFFFFu || sbuf[s] > gv || (sbuf[s] == gv && sidx[s] < gi)) {\n"
        "                        gv = sbuf[s]; gi = sidx[s];\n"
        "                    }\n"
        "                }\n"
        "                ov[k] = gv - lse;\n"
        "                oi[k] = int(gi);\n"
        "                pv_s = gv;\n"
        "                pid_s = gi;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "struct BeamTrie {\n"
        "    int parent;\n"
        "    int tok;\n"
        "};\n"
        "\n"
        "struct BeamHyp {\n"
        "    float p_b;\n"
        "    float p_nb;\n"
        "    float score;\n"
        "    uint len;\n"
        "    int last_tok;\n"
        "    int trie_idx;\n"
        "    ulong hash;\n"
        "};\n"
        "\n"
        "struct BeamCand {\n"
        "    float p_b;\n"
        "    float p_nb;\n"
        "    float score;\n"
        "    uint len;\n"
        "    int last_tok;\n"
        "    int trie_idx;\n"
        "    int parent_tid;\n"
        "    uint valid;\n"
        "    ulong hash;\n"
        "};\n"
        "\n"
        "static inline bool gpu_trie_eq(device const BeamTrie *tr, int a, int b) {\n"
        "    while (a != b) {\n"
        "        if (a < 0 || b < 0) return false;\n"
        "        if (tr[a].tok != tr[b].tok) return false;\n"
        "        a = tr[a].parent;\n"
        "        b = tr[b].parent;\n"
        "    }\n"
        "    return true;\n"
        "}\n"
        "\n"
        "// Exact lexicographic comparison of two equal-score beam candidates (O(len), only on exact ties).\n"
        "static inline bool gpu_cand_lex_lt(device const BeamTrie *tr, BeamCand a, BeamCand b) {\n"
        "    // Walk both paths from end to start? No: find first differing position from index 0.\n"
        "    // Align lengths by stepping deeper pointer back to min_len, tracking last difference.\n"
        "    uint la = a.len, lb = b.len;\n"
        "    uint lim = min(la, lb);\n"
        "    int ca = a.trie_idx, cb = b.trie_idx;\n"
        "    uint pa = la, pb = lb;\n"
        "    int ta_cur = -1, tb_cur = -1;\n"
        "    // Step from tail down to lim.\n"
        "    while (pa > lim) {\n"
        "        if (ca < 0) { ca = a.parent_tid; } else { ca = tr[ca].parent; }\n"
        "        pa--;\n"
        "    }\n"
        "    while (pb > lim) {\n"
        "        if (cb < 0) { cb = b.parent_tid; } else { cb = tr[cb].parent; }\n"
        "        pb--;\n"
        "    }\n"
        "    // Now pa == pb == lim; step down together to 0, remembering the earliest (lowest-index) diff!\n"
        "    bool found_diff = false;\n"
        "    bool a_smaller = false;\n"
        "    while (pa > 0u) {\n"
        "        if (ca < 0) { ta_cur = a.last_tok; ca = a.parent_tid; }\n"
        "        else { ta_cur = tr[ca].tok; ca = tr[ca].parent; }\n"
        "        if (cb < 0) { tb_cur = b.last_tok; cb = b.parent_tid; }\n"
        "        else { tb_cur = tr[cb].tok; cb = tr[cb].parent; }\n"
        "        if (ta_cur != tb_cur) { found_diff = true; a_smaller = (ta_cur < tb_cur); }\n"
        "        pa--;\n"
        "    }\n"
        "    if (found_diff) return a_smaller;\n"
        "    return la < lb;\n"
        "}\n"
        "\n"
        "// Pass 2: 128-thread TG prefix beam expansion per batch item (lock-free Type-A merge).\n"
        "kernel void seq_beam_expand_f32(\n"
        "    device const uint *in_lens [[buffer(0)]],\n"
        "    device const float *blank_lp [[buffer(1)]],\n"
        "    device const float *top_vals [[buffer(2)]],\n"
        "    device const int *top_ids [[buffer(3)]],\n"
        "    device BeamTrie *trie_buf [[buffer(4)]],\n"
        "    device BeamCand *cand_buf [[buffer(5)]],\n"
        "    device int *out_tokens [[buffer(6)]],\n"
        "    device uint *out_lens [[buffer(7)]],\n"
        "    device float *out_scores [[buffer(8)]],\n"
        "    constant BeamP &P [[buffer(9)]],\n"
        "    uint bloc [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_index_in_threadgroup]],\n"
        "    uint sg [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (bloc >= P.b_count) return;\n"
        "    uint b = P.b_start + bloc;\n"
        "    uint T = P.max_time;\n"
        "    uint T_b = P.has_in_lens ? min(in_lens[b], T) : T;\n"
        "    uint W = P.beam_width;\n"
        "    uint M = P.eff_m_nb;\n"
        "    uint top_k = P.top_k;\n"
        "    uint max_out = P.max_out_len;\n"
        "\n"
        "    ulong trie_stride = ulong(T) * W + 8ull;\n"
        "    ulong cand_stride = ulong(W) + ulong(W) * M + 4ull;\n"
        "    device BeamTrie *trie = trie_buf + ulong(bloc) * trie_stride;\n"
        "    device BeamCand *cands = cand_buf + ulong(bloc) * cand_stride;\n"
        "\n"
        "    threadgroup BeamHyp beams[32];\n"
        "    threadgroup BeamHyp next_b[32];\n"
        "    threadgroup float merge_pnb[32];\n"
        "    threadgroup float self_pnb[32];\n"
        "    threadgroup float sVal[4];\n"
        "    threadgroup uint sIdx[4];\n"
        "    threadgroup uint win_idx_s;\n"
        "    threadgroup uint tg_bi[128];\n"
        "    threadgroup float tg_bv[128];\n"
        "    threadgroup float cand_sc[1056];\n"
        "    threadgroup uchar cand_ok[1056];\n"
        "    bool use_tg_sc = (W + W * M <= 1056u);\n"
        "\n"
        "    uint n_beams = 1u;\n"
        "    uint trie_used = 0u;\n"
        "    if (lid == 0u) {\n"
        "        beams[0] = { 0.0f, -INFINITY, 0.0f, 0u, -1, -1, 0ull };\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint t = 0u; t < T_b; t++) {\n"
        "        float lpb = blank_lp[ulong(bloc) * T + t];\n"
        "        ulong m_off = (ulong(bloc) * T + t) * M;\n"
        "        device const float *tv = top_vals + m_off;\n"
        "        device const int *ti = top_ids + m_off;\n"
        "\n"
        "        if (lid < n_beams) {\n"
        "            BeamHyp bk = beams[lid];\n"
        "            cands[lid] = { bk.score + lpb, -INFINITY, bk.score + lpb, bk.len, bk.last_tok, bk.trie_idx, -1, 1u, bk.hash };\n"
        "            merge_pnb[lid] = -INFINITY;\n"
        "            self_pnb[lid] = -INFINITY;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "\n"
        "        // Parallel Type B expansion across all (k, m) pairs.\n"
        "        uint tot_ext = n_beams * M;\n"
        "        for (uint e = lid; e < tot_ext; e += 128u) {\n"
        "            uint k = e / M;\n"
        "            uint m = e - k * M;\n"
        "            BeamHyp bk = beams[k];\n"
        "            int tok = ti[m];\n"
        "            float lpv = tv[m];\n"
        "            float p_ext = -INFINITY;\n"
        "            if (bk.len > 0u && bk.last_tok == tok) {\n"
        "                if (bk.p_nb > -INFINITY) self_pnb[k] = bk.p_nb + lpv;\n"
        "                p_ext = bk.p_b + lpv;\n"
        "            } else {\n"
        "                p_ext = bk.score + lpv;\n"
        "            }\n"
        "            uint cslot = n_beams + e;\n"
        "            if (p_ext == -INFINITY) {\n"
        "                cands[cslot].valid = 0u;\n"
        "                cands[cslot].score = -INFINITY;\n"
        "                if (use_tg_sc) { cand_ok[cslot] = 0u; cand_sc[cslot] = -INFINITY; }\n"
        "                continue;\n"
        "            }\n"
        "            uint nlen = bk.len + 1u;\n"
        "            ulong nhash = mix64_u(bk.hash ^ ulong(tok + 1));\n"
        "            bool merged = false;\n"
        "            for (uint ma = 0u; ma < n_beams; ma++) {\n"
        "                if (beams[ma].len == nlen && beams[ma].last_tok == tok && beams[ma].hash == nhash) {\n"
        "                    int ma_par = (beams[ma].trie_idx >= 0) ? trie[beams[ma].trie_idx].parent : -1;\n"
        "                    if (gpu_trie_eq(trie, ma_par, bk.trie_idx)) {\n"
        "                        merge_pnb[ma] = p_ext;\n"
        "                        merged = true;\n"
        "                        break;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (merged) {\n"
        "                cands[cslot].valid = 0u;\n"
        "                cands[cslot].score = -INFINITY;\n"
        "                if (use_tg_sc) { cand_ok[cslot] = 0u; cand_sc[cslot] = -INFINITY; }\n"
        "            } else {\n"
        "                cands[cslot] = { -INFINITY, p_ext, p_ext, nlen, tok, -1, bk.trie_idx, 1u, nhash };\n"
        "                if (use_tg_sc) { cand_ok[cslot] = 1u; cand_sc[cslot] = p_ext; }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "\n"
        "        if (lid < n_beams) {\n"
        "            float pnb = logaddexp2_f(self_pnb[lid], merge_pnb[lid]);\n"
        "            float sc = logaddexp2_f(cands[lid].p_b, pnb);\n"
        "            cands[lid].p_nb = pnb;\n"
        "            cands[lid].score = sc;\n"
        "            if (use_tg_sc) { cand_ok[lid] = 1u; cand_sc[lid] = sc; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "\n"
        "        // Exact parallel top-W selection with lexicographic tie-breaking (TG-cached scores).\n"
        "        uint n_all = n_beams + tot_ext;\n"
        "        uint keep = 0u;\n"
        "        for (uint s = 0u; s < W; s++) {\n"
        "            float bv = -INFINITY;\n"
        "            uint bi = 0xFFFFFFFFu;\n"
        "            for (uint c = lid; c < n_all; c += 128u) {\n"
        "                if (use_tg_sc ? (cand_ok[c] == 0u) : (cands[c].valid == 0u)) continue;\n"
        "                float cv = use_tg_sc ? cand_sc[c] : cands[c].score;\n"
        "                bool better = false;\n"
        "                if (bi == 0xFFFFFFFFu) better = true;\n"
        "                else if (cv != bv) better = (!isnan(cv) && (isnan(bv) || cv > bv));\n"
        "                else better = gpu_cand_lex_lt(trie, cands[c], cands[bi]);\n"
        "                if (better) { bv = cv; bi = c; }\n"
        "            }\n"
        "            // Reduce within 32-thread simdgroup.\n"
        "            float smx = simd_max(bi == 0xFFFFFFFFu ? -INFINITY : bv);\n"
        "            uint tie_mask = uint(simd_vote::vote_t(simd_ballot(bi != 0xFFFFFFFFu && bv == smx)));\n"
        "            uint sg_win = 0xFFFFFFFFu;\n"
        "            if (tie_mask != 0u) {\n"
        "                uint first_ln = ctz(tie_mask);\n"
        "                sg_win = simd_broadcast(bi, ushort(first_ln));\n"
        "            }\n"
        "            tg_bi[lid] = bi;\n"
        "            tg_bv[lid] = bv;\n"
        "            if (sl == 0u) { sVal[sg] = smx; sIdx[sg] = (tie_mask == 0u) ? 0xFFFFFFFFu : ((popcount(tie_mask) == 1u) ? sg_win : 0xFFFFFFFEu); }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (lid == 0u) {\n"
        "                float gv = -INFINITY;\n"
        "                uint gi = 0xFFFFFFFFu;\n"
        "                for (uint g = 0u; g < 4u; g++) {\n"
        "                    uint idx_g = sIdx[g];\n"
        "                    if (idx_g == 0xFFFFFFFFu) continue;\n"
        "                    if (idx_g == 0xFFFFFFFEu) {\n"
        "                        for (uint l = g * 32u; l < (g + 1u) * 32u; l++) {\n"
        "                            uint ci = tg_bi[l];\n"
        "                            if (ci == 0xFFFFFFFFu) continue;\n"
        "                            float cv = tg_bv[l];\n"
        "                            bool bet = (gi == 0xFFFFFFFFu) || (cv != gv ? (!isnan(cv) && (isnan(gv) || cv > gv)) : gpu_cand_lex_lt(trie, cands[ci], cands[gi]));\n"
        "                            if (bet) { gv = cv; gi = ci; }\n"
        "                        }\n"
        "                    } else {\n"
        "                        float cv = sVal[g];\n"
        "                        bool bet = (gi == 0xFFFFFFFFu) || (cv != gv ? (!isnan(cv) && (isnan(gv) || cv > gv)) : gpu_cand_lex_lt(trie, cands[idx_g], cands[gi]));\n"
        "                        if (bet) { gv = cv; gi = idx_g; }\n"
        "                    }\n"
        "                }\n"
        "                win_idx_s = gi;\n"
        "                if (gi != 0xFFFFFFFFu) {\n"
        "                    BeamCand win = cands[gi];\n"
        "                    cands[gi].valid = 0u;\n"
        "                    if (use_tg_sc) cand_ok[gi] = 0u;\n"
        "                    int tidx = win.trie_idx;\n"
        "                    if (tidx < 0 && win.len > 0u) {\n"
        "                        tidx = int(trie_used++);\n"
        "                        trie[tidx] = { win.parent_tid, win.last_tok };\n"
        "                    }\n"
        "                    next_b[s] = { win.p_b, win.p_nb, win.score, win.len, win.last_tok, tidx, win.hash };\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);\n"
        "            if (win_idx_s == 0xFFFFFFFFu) break;\n"
        "            keep++;\n"
        "        }\n"
        "        n_beams = keep;\n"
        "        if (lid < n_beams) beams[lid] = next_b[lid];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Emit top_k decoded beams.\n"
        "    if (lid == 0u) {\n"
        "        device int *otok = out_tokens + ulong(b) * top_k * max_out;\n"
        "        device uint *olen = out_lens + ulong(b) * top_k;\n"
        "        device float *osc = out_scores + ulong(b) * top_k;\n"
        "        for (uint k = 0u; k < top_k; k++) {\n"
        "            device int *dst = otok + ulong(k) * max_out;\n"
        "            if (k < n_beams) {\n"
        "                uint full_len = beams[k].len;\n"
        "                uint wlen = min(full_len, max_out);\n"
        "                int cur = beams[k].trie_idx;\n"
        "                uint rem = full_len;\n"
        "                while (cur >= 0 && rem > wlen) { cur = trie[cur].parent; rem--; }\n"
        "                uint pos = wlen;\n"
        "                while (cur >= 0 && pos > 0u) {\n"
        "                    dst[--pos] = trie[cur].tok;\n"
        "                    cur = trie[cur].parent;\n"
        "                }\n"
        "                for (uint p = wlen; p < max_out; p++) dst[p] = -1;\n"
        "                olen[k] = wlen;\n"
        "                osc[k] = beams[k].score;\n"
        "            } else {\n"
        "                for (uint p = 0u; p < max_out; p++) dst[p] = -1;\n"
        "                olen[k] = 0u;\n"
        "                osc[k] = -INFINITY;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Per-Device PSO Cache & ARC Cleanup on Partial Failure
// ---------------------------------------------------------------------------

typedef struct seq_gpu_cache {
    uint64_t registry_id;
    id<MTLComputePipelineState> pso_ctc_meta;
    id<MTLComputePipelineState> pso_ctc_softmax_gather;
    id<MTLComputePipelineState> pso_ctc_fb_tg;
    id<MTLComputePipelineState> pso_ctc_fb_gen;
    id<MTLComputePipelineState> pso_sdtw_fwd_only_tg;
    id<MTLComputePipelineState> pso_sdtw_cost_diag;
    id<MTLComputePipelineState> pso_sdtw_dp_diag_tg;
    id<MTLComputePipelineState> pso_sdtw_dp_diag_gen;
    id<MTLComputePipelineState> pso_sdtw_diag_to_row;
    id<MTLComputePipelineState> pso_sdtw_grad_x;
    id<MTLComputePipelineState> pso_sdtw_grad_y;
    id<MTLComputePipelineState> pso_sdtw_hard_bwd;
    id<MTLComputePipelineState> pso_viterbi_tg32;
    id<MTLComputePipelineState> pso_viterbi_b4;
    id<MTLComputePipelineState> pso_viterbi_gen;
    id<MTLComputePipelineState> pso_crf_prep_trans;
    id<MTLComputePipelineState> pso_crf_fb_tg32;
    id<MTLComputePipelineState> pso_crf_fb_b4;
    id<MTLComputePipelineState> pso_crf_fb_gen;
    id<MTLComputePipelineState> pso_crf_tm_gemm;
    id<MTLComputePipelineState> pso_crf_tm_reduce;
    id<MTLComputePipelineState> pso_beam_topk;
    id<MTLComputePipelineState> pso_beam_expand;
    id<MTLBuffer> dummy_buf; // Read-only 64B zero buffer; NEVER bound writable!
    int ready;
} seq_gpu_cache;

static pthread_mutex_t g_seq_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static seq_gpu_cache g_seq_caches[4];
static uint32_t g_seq_cache_count = 0u;

static void clear_seq_cache(seq_gpu_cache *c)
{
    c->pso_ctc_meta = nil;
    c->pso_ctc_softmax_gather = nil;
    c->pso_ctc_fb_tg = nil;
    c->pso_ctc_fb_gen = nil;
    c->pso_sdtw_fwd_only_tg = nil;
    c->pso_sdtw_cost_diag = nil;
    c->pso_sdtw_dp_diag_tg = nil;
    c->pso_sdtw_dp_diag_gen = nil;
    c->pso_sdtw_diag_to_row = nil;
    c->pso_sdtw_grad_x = nil;
    c->pso_sdtw_grad_y = nil;
    c->pso_sdtw_hard_bwd = nil;
    c->pso_viterbi_tg32 = nil;
    c->pso_viterbi_b4 = nil;
    c->pso_viterbi_gen = nil;
    c->pso_crf_prep_trans = nil;
    c->pso_crf_fb_tg32 = nil;
    c->pso_crf_fb_b4 = nil;
    c->pso_crf_fb_gen = nil;
    c->pso_crf_tm_gemm = nil;
    c->pso_crf_tm_reduce = nil;
    c->pso_beam_topk = nil;
    c->pso_beam_expand = nil;
    c->dummy_buf = nil;
    c->ready = 0;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib,
                                            NSString *fn_name, char *msg,
                                            size_t msg_sz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        set_msg(msg, msg_sz, "seq Metal function missing");
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "seq Metal PSO creation failed");
        }
        return nil;
    }
    return pso;
}

static bm_status get_or_build_cache(id<MTLDevice> dev, seq_gpu_cache **out,
                                    char *msg, size_t msg_sz)
{
    const uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_seq_cache_lock);
    for (uint32_t i = 0u; i < g_seq_cache_count; i++) {
        if (g_seq_caches[i].ready && g_seq_caches[i].registry_id == rid) {
            *out = &g_seq_caches[i];
            pthread_mutex_unlock(&g_seq_cache_lock);
            return BM_OK;
        }
    }
    if (g_seq_cache_count >= 4u) {
        pthread_mutex_unlock(&g_seq_cache_lock);
        set_msg(msg, msg_sz, "seq device cache full");
        return BM_ERR_MEMORY;
    }
    seq_gpu_cache *c = &g_seq_caches[g_seq_cache_count];
    clear_seq_cache(c);
    c->registry_id = rid;

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib1 = [dev newLibraryWithSource:seq_ctc_sdtw_metal_source()
                                            options:opts
                                              error:&err];
    if (lib1 == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "seq CTC/Soft-DTW Metal compile failed");
        }
        clear_seq_cache(c);
        pthread_mutex_unlock(&g_seq_cache_lock);
        return BM_ERR_METAL;
    }
    id<MTLLibrary> lib2 = [dev newLibraryWithSource:seq_crf_beam_metal_source()
                                            options:opts
                                              error:&err];
    if (lib2 == nil) {
        if (err != nil) {
            set_msg(msg, msg_sz, err.localizedDescription.UTF8String);
        } else {
            set_msg(msg, msg_sz, "seq CRF/Beam Metal compile failed");
        }
        clear_seq_cache(c);
        pthread_mutex_unlock(&g_seq_cache_lock);
        return BM_ERR_METAL;
    }

    c->pso_ctc_meta = make_pso(dev, lib1, @"seq_ctc_meta", msg, msg_sz);
    c->pso_ctc_softmax_gather =
        make_pso(dev, lib1, @"seq_ctc_softmax_gather", msg, msg_sz);
    c->pso_ctc_fb_tg = make_pso(dev, lib1, @"seq_ctc_fb_tg", msg, msg_sz);
    c->pso_ctc_fb_gen = make_pso(dev, lib1, @"seq_ctc_fb_gen", msg, msg_sz);
    c->pso_sdtw_fwd_only_tg =
        make_pso(dev, lib1, @"seq_sdtw_fwd_only_tg", msg, msg_sz);
    c->pso_sdtw_cost_diag =
        make_pso(dev, lib1, @"seq_sdtw_cost_diag", msg, msg_sz);
    c->pso_sdtw_dp_diag_tg =
        make_pso(dev, lib1, @"seq_sdtw_dp_diag_tg", msg, msg_sz);
    c->pso_sdtw_dp_diag_gen =
        make_pso(dev, lib1, @"seq_sdtw_dp_diag_gen", msg, msg_sz);
    c->pso_sdtw_diag_to_row =
        make_pso(dev, lib1, @"seq_sdtw_diag_to_row", msg, msg_sz);
    c->pso_sdtw_grad_x = make_pso(dev, lib1, @"seq_sdtw_grad_x", msg, msg_sz);
    c->pso_sdtw_grad_y = make_pso(dev, lib1, @"seq_sdtw_grad_y", msg, msg_sz);
    c->pso_sdtw_hard_bwd =
        make_pso(dev, lib1, @"seq_sdtw_hard_bwd", msg, msg_sz);

    c->pso_viterbi_tg32 = make_pso(dev, lib2, @"seq_viterbi_tg32", msg, msg_sz);
    c->pso_viterbi_b4 = make_pso(dev, lib2, @"seq_viterbi_b4", msg, msg_sz);
    c->pso_viterbi_gen = make_pso(dev, lib2, @"seq_viterbi_gen", msg, msg_sz);
    c->pso_crf_prep_trans =
        make_pso(dev, lib2, @"seq_crf_prep_trans", msg, msg_sz);
    c->pso_crf_fb_tg32 = make_pso(dev, lib2, @"seq_crf_fb_tg32", msg, msg_sz);
    c->pso_crf_fb_b4 = make_pso(dev, lib2, @"seq_crf_fb_b4", msg, msg_sz);
    c->pso_crf_fb_gen = make_pso(dev, lib2, @"seq_crf_fb_gen", msg, msg_sz);
    c->pso_crf_tm_gemm = make_pso(dev, lib2, @"seq_crf_tm_gemm", msg, msg_sz);
    c->pso_crf_tm_reduce =
        make_pso(dev, lib2, @"seq_crf_tm_reduce", msg, msg_sz);
    c->pso_beam_topk = make_pso(dev, lib2, @"seq_beam_topk_f32", msg, msg_sz);
    c->pso_beam_expand =
        make_pso(dev, lib2, @"seq_beam_expand_f32", msg, msg_sz);

    c->dummy_buf = [dev newBufferWithLength:64u
                                    options:MTLResourceStorageModeShared];
    if (c->dummy_buf != nil) {
        memset(c->dummy_buf.contents, 0, 64u);
    }

    if (c->pso_ctc_meta == nil || c->pso_ctc_softmax_gather == nil ||
        c->pso_ctc_fb_tg == nil || c->pso_ctc_fb_gen == nil ||
        c->pso_sdtw_fwd_only_tg == nil || c->pso_sdtw_cost_diag == nil ||
        c->pso_sdtw_dp_diag_tg == nil || c->pso_sdtw_dp_diag_gen == nil ||
        c->pso_sdtw_diag_to_row == nil || c->pso_sdtw_grad_x == nil ||
        c->pso_sdtw_grad_y == nil || c->pso_sdtw_hard_bwd == nil ||
        c->pso_viterbi_tg32 == nil || c->pso_viterbi_b4 == nil ||
        c->pso_viterbi_gen == nil || c->pso_crf_prep_trans == nil ||
        c->pso_crf_fb_tg32 == nil || c->pso_crf_fb_b4 == nil ||
        c->pso_crf_fb_gen == nil ||
        c->pso_crf_tm_gemm == nil || c->pso_crf_tm_reduce == nil ||
        c->pso_beam_topk == nil || c->pso_beam_expand == nil ||
        c->dummy_buf == nil) {
        clear_seq_cache(c);
        pthread_mutex_unlock(&g_seq_cache_lock);
        return BM_ERR_METAL;
    }

    c->ready = 1;
    g_seq_cache_count++;
    *out = c;
    pthread_mutex_unlock(&g_seq_cache_lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero addCompletedHandler!)
// ---------------------------------------------------------------------------

#define SEQ_PRIV_SLOTS 12

@interface BmSeqScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SEQ_PRIV_SLOTS];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmSeqScratch
@end

static int ensure_priv(BmSeqScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    if (bytes > SEQ_MAX_SCRATCH_BYTES) {
        return 0;
    }
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

@interface BmSeqScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmSeqScratch *> *_slots;
}
- (BmSeqScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmSeqScratch *)sc;
@end

@implementation BmSeqScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmSeqScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmSeqScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmSeqScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmSeqScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    return sc;
}
- (void)recycle:(BmSeqScratch *)sc
{
    if (sc == nil) {
        return;
    }
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Engine Handle, Sync, & Shape-Key-Aware Adaptive Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    SEQ_OP_CTC = 0,
    SEQ_OP_SDTW = 1,
    SEQ_OP_VITERBI = 2,
    SEQ_OP_CRF = 3,
    SEQ_OP_BEAM = 4,
    SEQ_OP_COUNT = 5
};

typedef struct seq_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t early_streak;
    uint32_t recal;
    uint32_t analytical_pending;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} seq_hetero_state;

struct bm_gpu_seq {
    bm_seq_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    seq_gpu_cache *cache;
    BmSeqScratch *sync_scratch;
    BmSeqScratchPool *encode_pool;
    float user_split_frac;
    seq_hetero_state hetero[SEQ_OP_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_seq *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + SEQ_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_seq *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        pthread_mutex_unlock(&eng->lock);
        [cb waitUntilCompleted];
        pthread_mutex_lock(&eng->lock);
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime;
            const CFTimeInterval ge = cb.GPUEndTime;
            *gpu_ns_out += (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    const uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    pthread_mutex_unlock(&eng->lock);
    bm_status st = wait_event_spin(eng, sig);
    pthread_mutex_lock(&eng->lock);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) {
        return;
    }
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * SEQ_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = SEQ_HETERO_RATE_WEIGHT * cur +
                (1.0 - SEQ_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > SEQ_HETERO_OH_CAP_NS) {
        return;
    }
    if (*slot <= 0.0 || (double)ns * SEQ_HETERO_SNAP_RATIO < *slot) {
        *slot = (double)ns;
    } else {
        *slot = SEQ_HETERO_RATE_WEIGHT * (double)ns +
                (1.0 - SEQ_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_seq *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) {
        return 0;
    }
    seq_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < SEQ_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_seq *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) {
            f = 0.001;
        }
        if (f > 0.999) {
            f = 0.999;
        }
        return f;
    }
    seq_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        tr->key = key;
        tr->calls = 0u;
        tr->early_streak = 0u;
        tr->recal = 0u;
        tr->analytical_pending = 0u;
        tr->gpu_frac = init_frac;
        tr->gpu_rate = 0.0;
        tr->cpu_rate = 0.0;
        tr->gpu_launch_ns = 0.0;
    }
    if (tr->analytical_pending != 0u && tr->gpu_rate > 0.0 &&
        tr->cpu_rate > 0.0 && total_work > 0.0) {
        tr->analytical_pending = 0u;
        const double denom = tr->gpu_rate + tr->cpu_rate;
        double f = (tr->gpu_rate / denom) *
                   (1.0 - (tr->cpu_rate * tr->gpu_launch_ns) / total_work);
        if (f <= 0.0) {
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < SEQ_HETERO_MIN_FRAC) {
            f = SEQ_HETERO_MIN_FRAC;
        }
        if (f > SEQ_HETERO_MAX_FRAC) {
            f = SEQ_HETERO_MAX_FRAC;
        }
        if (fabs(f - tr->gpu_frac) > SEQ_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    return tr->gpu_frac;
}

static void hetero_record(bm_gpu_seq *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work,
                          uint64_t commit_uptime_ns, id<MTLCommandBuffer> cb,
                          uint64_t cpu_dur_ns, uint64_t gpu_wall_ns,
                          int used_wait_ts, int gpu_early)
{
    if (eng->user_split_frac > 0.0f) {
        return;
    }
    seq_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        return;
    }
    const uint32_t prev_calls = tr->calls++;
    if (prev_calls == 0u) {
        return;
    }
    update_rate(&tr->cpu_rate, cpu_work, cpu_dur_ns);
    const double total_work = gpu_work + cpu_work;
    if (used_wait_ts) {
        tr->recal = 0u;
        tr->early_streak = 0u;
        const uint64_t gs = host_sec_ns(cb.GPUStartTime);
        const uint64_t ge = host_sec_ns(cb.GPUEndTime);
        if (ge > gs && gs > 0ull) {
            update_rate(&tr->gpu_rate, gpu_work, ge - gs);
            const uint64_t launch_ns =
                (gs > commit_uptime_ns) ? (gs - commit_uptime_ns) : 0ull;
            if (launch_ns > 0ull) {
                update_latency(&tr->gpu_launch_ns, launch_ns);
            }
            tr->analytical_pending = 1u;
        }
    } else if (gpu_early) {
        tr->early_streak++;
        if (tr->gpu_frac < SEQ_HETERO_MAX_FRAC - 0.002) {
            double step = 0.25 * (1.0 - tr->gpu_frac);
            if (step < 0.004) {
                step = 0.004;
            }
            if (step > 0.04) {
                step = 0.04;
            }
            double nf = tr->gpu_frac + step;
            if (nf > SEQ_HETERO_MAX_FRAC) {
                nf = SEQ_HETERO_MAX_FRAC;
            }
            tr->gpu_frac = nf;
        }
    } else if (gpu_wall_ns > 0ull && cpu_dur_ns > 0ull) {
        tr->early_streak = 0u;
        const double diff = (double)gpu_wall_ns - (double)cpu_dur_ns;
        const double scale =
            (double)(gpu_wall_ns > cpu_dur_ns ? gpu_wall_ns : cpu_dur_ns);
        if (tr->gpu_frac <= SEQ_HETERO_MIN_FRAC + 1e-6 && tr->cpu_rate > 0.0 &&
            (double)gpu_wall_ns > (total_work / tr->cpu_rate) * 1.03) {
            tr->gpu_frac = 0.0;
        } else if (scale > 0.0 && diff > 0.04 * scale) {
            double rem = 1.0 - tr->gpu_frac;
            if (rem < 0.015) {
                rem = 0.015;
            }
            double step = -0.35 * rem * (diff / scale);
            if (step < -0.06) {
                step = -0.06;
            }
            double nf = tr->gpu_frac + step;
            if (nf < SEQ_HETERO_MIN_FRAC) {
                nf = SEQ_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = nf;
        }
    }
}

typedef struct seq_batch_split {
    int can_split;
    uint32_t gpu_count;
} seq_batch_split;

// Strict 128B cache-line-disjoint batch split with aligned max_gpu clamp.
static seq_batch_split plan_batch_split(uint32_t batch, uint64_t step,
                                        double frac)
{
    seq_batch_split sp = {0, 0u};
    if (batch < 2u || frac <= 0.0 || frac >= 1.0 || step == 0ull) {
        return sp;
    }
    if ((uint64_t)batch < 2ull * step) {
        return sp;
    }
    const uint64_t max_gpu = (((uint64_t)batch - step) / step) * step;
    if (max_gpu < step) {
        return sp;
    }
    uint64_t raw = (uint64_t)llround(frac * (double)batch);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) {
        g = step;
    }
    if (g > max_gpu) {
        g = max_gpu;
    }
    sp.can_split = 1;
    sp.gpu_count = (uint32_t)g;
    return sp;
}

// ---------------------------------------------------------------------------
// Lifecycle API
// ---------------------------------------------------------------------------

bm_status bm_gpu_seq_create(void *device, void *queue, bm_seq_mode mode,
                            bm_gpu_seq **out, char *message,
                            size_t message_size)
{
    if (message != NULL && message_size > 0u) {
        message[0] = '\0';
    }
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_seq_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "queue device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) {
            dev = q.device;
        }
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size, "failed to create Metal queue");
                return BM_ERR_METAL;
            }
        }
        seq_gpu_cache *cache = NULL;
        bm_status st = get_or_build_cache(dev, &cache, message, message_size);
        if (st != BM_OK) {
            return st;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmSeqScratch *sync_sc = [[BmSeqScratch alloc] init];
        BmSeqScratchPool *pool = [[BmSeqScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal sync state");
            return BM_ERR_MEMORY;
        }
        bm_gpu_seq *eng = (bm_gpu_seq *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->cache = cache;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_seq_free(bm_gpu_seq *eng)
{
    if (eng == NULL) {
        return;
    }
    @autoreleasepool {
        pthread_mutex_destroy(&eng->lock);
        eng->dev = nil;
        eng->queue = nil;
        eng->event = nil;
        eng->sync_scratch = nil;
        eng->encode_pool = nil;
        free(eng);
    }
}

bm_status bm_gpu_seq_set_split(bm_gpu_seq *eng, float gpu_frac)
{
    if (eng == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal GPU Range Encoders (Pre-Validated, Pre-Allocated, Zero Waits)
// ---------------------------------------------------------------------------

static bm_status encode_ctc_range(
    seq_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmSeqScratch *sc, const bm_seq_ctc_desc *desc, id<MTLBuffer> logits,
    size_t logits_off, id<MTLBuffer> in_lens, size_t in_lens_off,
    id<MTLBuffer> targets, size_t targets_off, id<MTLBuffer> target_lens,
    size_t target_lens_off, id<MTLBuffer> loss, size_t loss_off,
    id<MTLBuffer> dlogits, size_t dlogits_off, uint32_t b_start,
    uint32_t b_count)
{
    if (b_count == 0u) {
        return BM_OK;
    }
    const uint32_t T = desc->max_time;
    const uint32_t L_max = desc->max_target_len;
    const uint32_t S_max = 2u * L_max + 1u;
    const int use_tg = (L_max <= 512u);
    id<MTLComputePipelineState> pso_fb =
        use_tg ? c->pso_ctc_fb_tg : c->pso_ctc_fb_gen;

    // Guard threadgroup sizes BEFORE opening any encoder.
    if (c->pso_ctc_meta.maxTotalThreadsPerThreadgroup < 64u ||
        c->pso_ctc_softmax_gather.maxTotalThreadsPerThreadgroup < 256u ||
        pso_fb.maxTotalThreadsPerThreadgroup < 256u) {
        return BM_ERR_UNSUPPORTED;
    }

    // Pre-compute and pre-allocate ALL scratch BEFORE opening any encoder.
    size_t meta_bytes = (size_t)b_count * 16u;
    size_t bt = 0u, ye_elems = 0u, ye_bytes = 0u;
    size_t al_elems = 0u, al_bytes = 0u, be_bytes = 64u;
    if (mul_sz_ovf(b_count, T, &bt) ||
        mul_sz_ovf(bt, (size_t)L_max + 1u, &ye_elems) ||
        mul_sz_ovf(ye_elems, sizeof(float), &ye_bytes)) {
        return BM_ERR_RANGE;
    }
    if (dlogits != nil || !use_tg) {
        if (mul_sz_ovf(bt, S_max, &al_elems) ||
            mul_sz_ovf(al_elems, sizeof(float), &al_bytes)) {
            return BM_ERR_RANGE;
        }
    } else {
        al_bytes = 64u;
    }
    if (!use_tg) {
        size_t be_e = 0u;
        if (mul_sz_ovf((size_t)b_count * 2u, S_max, &be_e) ||
            mul_sz_ovf(be_e, sizeof(float), &be_bytes)) {
            return BM_ERR_RANGE;
        }
    }
    if (!ensure_priv(sc, dev, 0, meta_bytes) ||
        !ensure_priv(sc, dev, 1, ye_bytes) ||
        !ensure_priv(sc, dev, 2, al_bytes) ||
        !ensure_priv(sc, dev, 3, be_bytes) ||
        !ensure_priv(sc, dev, 9, 64u)) {
        return BM_ERR_MEMORY;
    }

    gpu_ctc_params P;
    memset(&P, 0, sizeof P);
    P.batch = desc->batch;
    P.max_time = T;
    P.vocab_size = desc->vocab_size;
    P.max_target_len = L_max;
    P.blank_id = desc->blank_id;
    P.input_is_log_probs = desc->input_is_log_probs != 0u ? 1u : 0u;
    P.zero_infinity = desc->zero_infinity != 0u ? 1u : 0u;
    P.has_in_lens = in_lens != nil ? 1u : 0u;
    P.has_target_lens = target_lens != nil ? 1u : 0u;
    P.has_targets = (targets != nil && L_max > 0u) ? 1u : 0u;
    P.has_dlogits = dlogits != nil ? 1u : 0u;
    P.b_start = b_start;
    P.b_count = b_count;
    P.align_flags =
        (((desc->vocab_size & 3u) == 0u && (logits_off & 15u) == 0u) ? 1u
                                                                     : 0u) |
        (((desc->vocab_size & 3u) == 0u && dlogits != nil &&
          (dlogits_off & 15u) == 0u)
             ? 2u
             : 0u);

    id<MTLBuffer> ro_in = in_lens != nil ? in_lens : c->dummy_buf;
    size_t ro_in_off = in_lens != nil ? in_lens_off : 0u;
    id<MTLBuffer> ro_tgt = (targets != nil && L_max > 0u) ? targets : c->dummy_buf;
    size_t ro_tgt_off = (targets != nil && L_max > 0u) ? targets_off : 0u;
    id<MTLBuffer> ro_tl = target_lens != nil ? target_lens : c->dummy_buf;
    size_t ro_tl_off = target_lens != nil ? target_lens_off : 0u;
    id<MTLBuffer> wr_dl = dlogits != nil ? dlogits : sc->_priv[9];
    size_t wr_dl_off = dlogits != nil ? dlogits_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    // Pass 0: metadata & valid-length flags.
    [enc setComputePipelineState:c->pso_ctc_meta];
    [enc setBuffer:ro_in offset:ro_in_off atIndex:0];
    [enc setBuffer:ro_tgt offset:ro_tgt_off atIndex:1];
    [enc setBuffer:ro_tl offset:ro_tl_off atIndex:2];
    [enc setBuffer:sc->_priv[0] offset:0 atIndex:3];
    [enc setBytes:&P length:sizeof P atIndex:4];
    {
        uint32_t tg = b_count < 64u ? b_count : 64u;
        uint32_t ng = (b_count + tg - 1u) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }

    // Pass 1: fused log-softmax + gather y_emit + write p into dlogits.
    [enc setComputePipelineState:c->pso_ctc_softmax_gather];
    [enc setBuffer:logits offset:logits_off atIndex:0];
    [enc setBuffer:ro_tgt offset:ro_tgt_off atIndex:1];
    [enc setBuffer:sc->_priv[0] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[1] offset:0 atIndex:3];
    [enc setBuffer:wr_dl offset:wr_dl_off atIndex:4];
    [enc setBytes:&P length:sizeof P atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(T, b_count, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // Pass 2: forward-backward trellis + race-free gradient scatter.
    [enc setComputePipelineState:pso_fb];
    [enc setBuffer:ro_tgt offset:ro_tgt_off atIndex:0];
    [enc setBuffer:sc->_priv[0] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[1] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[2] offset:0 atIndex:3];
    if (use_tg) {
        [enc setBuffer:loss offset:loss_off atIndex:4];
        [enc setBuffer:wr_dl offset:wr_dl_off atIndex:5];
        [enc setBytes:&P length:sizeof P atIndex:6];
    } else {
        [enc setBuffer:sc->_priv[3] offset:0 atIndex:4];
        [enc setBuffer:loss offset:loss_off atIndex:5];
        [enc setBuffer:wr_dl offset:wr_dl_off atIndex:6];
        [enc setBytes:&P length:sizeof P atIndex:7];
    }
    [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_sdtw_range(
    seq_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmSeqScratch *sc, const bm_seq_soft_dtw_desc *desc, id<MTLBuffer> x,
    size_t x_off, id<MTLBuffer> x_lens, size_t x_lens_off, id<MTLBuffer> y,
    size_t y_off, id<MTLBuffer> y_lens, size_t y_lens_off, id<MTLBuffer> dist,
    size_t dist_off, id<MTLBuffer> dx, size_t dx_off, id<MTLBuffer> dy,
    size_t dy_off, uint32_t b_start, uint32_t b_count)
{
    if (b_count == 0u) {
        return BM_OK;
    }
    const uint32_t N = desc->len_x;
    const uint32_t M = desc->len_y;
    const uint32_t D = desc->dim;
    const uint32_t K_min = N < M ? N : M;
    const int hard = (desc->gamma == 0.0f);
    const int need_bwd = (dx != nil || dy != nil);
    const int use_tg_ring = (K_min <= 1024u);

    // Check PSO threadgroup capacities BEFORE opening any encoder.
    if (!need_bwd && use_tg_ring) {
        if (c->pso_sdtw_fwd_only_tg.maxTotalThreadsPerThreadgroup < 256u) {
            return BM_ERR_UNSUPPORTED;
        }
    } else if (hard) {
        if (c->pso_sdtw_cost_diag.maxTotalThreadsPerThreadgroup < 256u ||
            c->pso_sdtw_hard_bwd.maxTotalThreadsPerThreadgroup < 256u) {
            return BM_ERR_UNSUPPORTED;
        }
    } else {
        id<MTLComputePipelineState> pso_dp =
            use_tg_ring ? c->pso_sdtw_dp_diag_tg : c->pso_sdtw_dp_diag_gen;
        if (c->pso_sdtw_cost_diag.maxTotalThreadsPerThreadgroup < 256u ||
            pso_dp.maxTotalThreadsPerThreadgroup < 256u ||
            (use_tg_ring &&
             c->pso_sdtw_diag_to_row.maxTotalThreadsPerThreadgroup < 256u) ||
            c->pso_sdtw_grad_x.maxTotalThreadsPerThreadgroup < 256u ||
            c->pso_sdtw_grad_y.maxTotalThreadsPerThreadgroup < 256u) {
            return BM_ERR_UNSUPPORTED;
        }
    }

    // Pre-allocate ALL required scratch BEFORE opening any encoder.
    size_t nm = 0u, bnm = 0u, mat_bytes = 64u, dir_bytes = 64u;
    if (need_bwd || !use_tg_ring) {
        if (mul_sz_ovf(N, M, &nm) || mul_sz_ovf(b_count, nm, &bnm) ||
            mul_sz_ovf(bnm, sizeof(float), &mat_bytes)) {
            return BM_ERR_RANGE;
        }
        dir_bytes = hard ? bnm : mat_bytes;
        if (!ensure_priv(sc, dev, 0, mat_bytes) ||
            !ensure_priv(sc, dev, 1, mat_bytes) ||
            !ensure_priv(sc, dev, 2, dir_bytes) ||
            !ensure_priv(sc, dev, 9, 64u)) {
            return BM_ERR_MEMORY;
        }
    } else {
        if (!ensure_priv(sc, dev, 9, 64u)) {
            return BM_ERR_MEMORY;
        }
    }

    gpu_sdtw_params P;
    memset(&P, 0, sizeof P);
    P.batch = desc->batch;
    P.len_x = N;
    P.len_y = M;
    P.dim = D;
    P.has_x_lens = x_lens != nil ? 1u : 0u;
    P.has_y_lens = y_lens != nil ? 1u : 0u;
    P.has_dx = dx != nil ? 1u : 0u;
    P.has_dy = dy != nil ? 1u : 0u;
    P.b_start = b_start;
    P.b_count = b_count;
    P.gamma = desc->gamma;
    P.inv_gamma = hard ? 0.0f : (1.0f / desc->gamma);

    id<MTLBuffer> ro_xl = x_lens != nil ? x_lens : c->dummy_buf;
    size_t ro_xl_off = x_lens != nil ? x_lens_off : 0u;
    id<MTLBuffer> ro_yl = y_lens != nil ? y_lens : c->dummy_buf;
    size_t ro_yl_off = y_lens != nil ? y_lens_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    if (!need_bwd && use_tg_ring) {
        // Zero-DRAM-DP forward-only TG ring buffer.
        size_t tg_bytes =
            (3u * (size_t)(K_min + 4u) * sizeof(float) + 15u) & ~(size_t)15u;
        [enc setComputePipelineState:c->pso_sdtw_fwd_only_tg];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:ro_xl offset:ro_xl_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBuffer:ro_yl offset:ro_yl_off atIndex:3];
        [enc setBuffer:dist offset:dist_off atIndex:4];
        [enc setBytes:&P length:sizeof P atIndex:5];
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

    // Pass 1: 2D tiled cost matrix into contiguous anti-diagonal C_diag.
    [enc setComputePipelineState:c->pso_sdtw_cost_diag];
    [enc setBuffer:x offset:x_off atIndex:0];
    [enc setBuffer:ro_xl offset:ro_xl_off atIndex:1];
    [enc setBuffer:y offset:y_off atIndex:2];
    [enc setBuffer:ro_yl offset:ro_yl_off atIndex:3];
    [enc setBuffer:sc->_priv[0] offset:0 atIndex:4];
    [enc setBytes:&P length:sizeof P atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, (N + 15u) / 16u,
                                          b_count)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    if (hard) {
        id<MTLBuffer> wr_dx = dx != nil ? dx : sc->_priv[9];
        size_t wr_dx_off = dx != nil ? dx_off : 0u;
        id<MTLBuffer> wr_dy = dy != nil ? dy : sc->_priv[9];
        size_t wr_dy_off = dy != nil ? dy_off : 0u;
        [enc setComputePipelineState:c->pso_sdtw_hard_bwd];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:ro_xl offset:ro_xl_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBuffer:ro_yl offset:ro_yl_off atIndex:3];
        [enc setBuffer:sc->_priv[0] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[1] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[2] offset:0 atIndex:6];
        [enc setBuffer:dist offset:dist_off atIndex:7];
        [enc setBuffer:wr_dx offset:wr_dx_off atIndex:8];
        [enc setBuffer:wr_dy offset:wr_dy_off atIndex:9];
        [enc setBytes:&P length:sizeof P atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

    // Pass 2: Soft-DTW forward + reverse anti-diagonal wavefront.
    if (use_tg_ring) {
        size_t tg_bytes =
            (3u * (size_t)(K_min + 4u) * sizeof(float) + 15u) & ~(size_t)15u;
        [enc setComputePipelineState:c->pso_sdtw_dp_diag_tg];
        [enc setBuffer:ro_xl offset:ro_xl_off atIndex:0];
        [enc setBuffer:ro_yl offset:ro_yl_off atIndex:1];
        [enc setBuffer:sc->_priv[0] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[1] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[2] offset:0 atIndex:4];
        [enc setBuffer:dist offset:dist_off atIndex:5];
        [enc setBytes:&P length:sizeof P atIndex:6];
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // Unpack coalesced anti-diagonal E_diag (priv[1]) -> row-major E_row (priv[2]).
        [enc setComputePipelineState:c->pso_sdtw_diag_to_row];
        [enc setBuffer:ro_xl offset:ro_xl_off atIndex:0];
        [enc setBuffer:ro_yl offset:ro_yl_off atIndex:1];
        [enc setBuffer:sc->_priv[1] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[2] offset:0 atIndex:3];
        [enc setBytes:&P length:sizeof P atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((M + 15u) / 16u, (N + 15u) / 16u,
                                              b_count)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso_sdtw_dp_diag_gen];
        [enc setBuffer:ro_xl offset:ro_xl_off atIndex:0];
        [enc setBuffer:ro_yl offset:ro_yl_off atIndex:1];
        [enc setBuffer:sc->_priv[0] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[1] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[2] offset:0 atIndex:4];
        [enc setBuffer:dist offset:dist_off atIndex:5];
        [enc setBytes:&P length:sizeof P atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    // Pass 3: TG-tiled dX and/or dY gradients.
    if (dx != nil) {
        [enc setComputePipelineState:c->pso_sdtw_grad_x];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:ro_xl offset:ro_xl_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBuffer:ro_yl offset:ro_yl_off atIndex:3];
        [enc setBuffer:sc->_priv[2] offset:0 atIndex:4];
        [enc setBuffer:dx offset:dx_off atIndex:5];
        [enc setBytes:&P length:sizeof P atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((D + 31u) / 32u, (N + 7u) / 8u,
                                              b_count)
            threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
    }
    if (dy != nil) {
        [enc setComputePipelineState:c->pso_sdtw_grad_y];
        [enc setBuffer:x offset:x_off atIndex:0];
        [enc setBuffer:ro_xl offset:ro_xl_off atIndex:1];
        [enc setBuffer:y offset:y_off atIndex:2];
        [enc setBuffer:ro_yl offset:ro_yl_off atIndex:3];
        [enc setBuffer:sc->_priv[2] offset:0 atIndex:4];
        [enc setBuffer:dy offset:dy_off atIndex:5];
        [enc setBytes:&P length:sizeof P atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((D + 31u) / 32u, (M + 31u) / 32u,
                                              b_count)
            threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_viterbi_range(
    seq_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmSeqScratch *sc, const bm_seq_crf_desc *desc, id<MTLBuffer> emit,
    size_t emit_off, id<MTLBuffer> trans, size_t trans_off,
    id<MTLBuffer> start_tr, size_t start_tr_off, id<MTLBuffer> end_tr,
    size_t end_tr_off, id<MTLBuffer> seq_lens, size_t seq_lens_off,
    id<MTLBuffer> path, size_t path_off, id<MTLBuffer> best_score,
    size_t best_score_off, uint32_t b_start, uint32_t b_count)
{
    if (b_count == 0u) {
        return BM_OK;
    }
    const uint32_t T = desc->max_time;
    const uint32_t K = desc->num_states;
    const uint32_t bp_bytes_el = (K <= 256u) ? 1u : 4u;
    const int use_tg32 = (K <= 32u);
    const int use_b4 = (!use_tg32 && K <= 128u);
    const uint32_t nt = use_tg32 ? 64u : ((use_b4 && K <= 64u) ? 64u : 128u);
    id<MTLComputePipelineState> pso =
        use_tg32 ? c->pso_viterbi_tg32
                 : (use_b4 ? c->pso_viterbi_b4 : c->pso_viterbi_gen);
    if (pso.maxTotalThreadsPerThreadgroup < nt) {
        return BM_ERR_UNSUPPORTED;
    }

    size_t bt = 0u, btk = 0u, bp_bytes = 0u, vdev_bytes = 64u;
    if (mul_sz_ovf(b_count, T, &bt) || mul_sz_ovf(bt, K, &btk) ||
        mul_sz_ovf(btk, bp_bytes_el, &bp_bytes)) {
        return BM_ERR_RANGE;
    }
    if (K > 1024u) {
        size_t bk2 = 0u;
        if (mul_sz_ovf((size_t)b_count * 2u, K, &bk2) ||
            mul_sz_ovf(bk2, sizeof(float), &vdev_bytes)) {
            return BM_ERR_RANGE;
        }
    }
    if (!ensure_priv(sc, dev, 0, bp_bytes) ||
        !ensure_priv(sc, dev, 1, vdev_bytes)) {
        return BM_ERR_MEMORY;
    }

    gpu_crf_params P;
    memset(&P, 0, sizeof P);
    P.batch = desc->batch;
    P.max_time = T;
    P.num_states = K;
    P.has_start = start_tr != nil ? 1u : 0u;
    P.has_end = end_tr != nil ? 1u : 0u;
    P.has_seq_lens = seq_lens != nil ? 1u : 0u;
    P.b_start = b_start;
    P.b_count = b_count;
    P.bp_bytes = bp_bytes_el;

    id<MTLBuffer> ro_st = start_tr != nil ? start_tr : c->dummy_buf;
    size_t ro_st_off = start_tr != nil ? start_tr_off : 0u;
    id<MTLBuffer> ro_et = end_tr != nil ? end_tr : c->dummy_buf;
    size_t ro_et_off = end_tr != nil ? end_tr_off : 0u;
    id<MTLBuffer> ro_sl = seq_lens != nil ? seq_lens : c->dummy_buf;
    size_t ro_sl_off = seq_lens != nil ? seq_lens_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }
    [enc setComputePipelineState:pso];
    [enc setBuffer:emit offset:emit_off atIndex:0];
    [enc setBuffer:trans offset:trans_off atIndex:1];
    [enc setBuffer:ro_st offset:ro_st_off atIndex:2];
    [enc setBuffer:ro_et offset:ro_et_off atIndex:3];
    [enc setBuffer:ro_sl offset:ro_sl_off atIndex:4];
    [enc setBuffer:sc->_priv[0] offset:0 atIndex:5];
    if (use_tg32) {
        [enc setBuffer:path offset:path_off atIndex:6];
        [enc setBuffer:best_score offset:best_score_off atIndex:7];
        [enc setBytes:&P length:sizeof P atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((b_count + 1u) / 2u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    } else if (use_b4) {
        size_t tg_mat_bytes =
            (K <= 64u)
                ? (((size_t)K * (size_t)K * sizeof(float) + 15u) & ~(size_t)15u)
                : 16u;
        [enc setBuffer:path offset:path_off atIndex:6];
        [enc setBuffer:best_score offset:best_score_off atIndex:7];
        [enc setBytes:&P length:sizeof P atIndex:8];
        [enc setThreadgroupMemoryLength:tg_mat_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((b_count + 3u) / 4u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(nt, 1u, 1u)];
    } else {
        [enc setBuffer:sc->_priv[1] offset:0 atIndex:6];
        [enc setBuffer:path offset:path_off atIndex:7];
        [enc setBuffer:best_score offset:best_score_off atIndex:8];
        [enc setBytes:&P length:sizeof P atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_crf_range(
    seq_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmSeqScratch *sc, const bm_seq_crf_desc *desc, id<MTLBuffer> emit,
    size_t emit_off, id<MTLBuffer> trans, size_t trans_off,
    id<MTLBuffer> start_tr, size_t start_tr_off, id<MTLBuffer> end_tr,
    size_t end_tr_off, id<MTLBuffer> seq_lens, size_t seq_lens_off,
    id<MTLBuffer> log_z, size_t log_z_off, id<MTLBuffer> node_marg,
    size_t node_marg_off, id<MTLBuffer> trans_marg, size_t trans_marg_off,
    uint32_t b_start, uint32_t b_count)
{
    if (b_count == 0u) {
        return BM_OK;
    }
    const uint32_t T = desc->max_time;
    const uint32_t K = desc->num_states;
    const int need_bwd = (node_marg != nil || trans_marg != nil);
    const int use_tg32 = (K <= 32u);
    const int use_b4 = (!use_tg32 && K <= 128u);
    const uint32_t nt = use_tg32 ? 64u : ((use_b4 && K <= 64u) ? 64u : 128u);
    id<MTLComputePipelineState> pso_fb =
        use_tg32 ? c->pso_crf_fb_tg32
                 : (use_b4 ? c->pso_crf_fb_b4 : c->pso_crf_fb_gen);

    if (c->pso_crf_prep_trans.maxTotalThreadsPerThreadgroup < 256u ||
        pso_fb.maxTotalThreadsPerThreadgroup < nt ||
        (trans_marg != nil &&
         (c->pso_crf_tm_gemm.maxTotalThreadsPerThreadgroup < 256u ||
          c->pso_crf_tm_reduce.maxTotalThreadsPerThreadgroup < 64u))) {
        return BM_ERR_UNSUPPORTED;
    }

    size_t k_bytes = (size_t)K * sizeof(float);
    size_t kk = 0u, kk_bytes = 0u, al_bytes = 64u, wdev_bytes = 64u,
           tm_bytes = 64u, uv_bytes = 64u;
    if (mul_sz_ovf(K, K, &kk) || mul_sz_ovf(kk, sizeof(float), &kk_bytes)) {
        return BM_ERR_RANGE;
    }
    if (need_bwd) {
        size_t bt = 0u, btk = 0u;
        if (mul_sz_ovf(b_count, T, &bt) || mul_sz_ovf(bt, K, &btk) ||
            mul_sz_ovf(btk, sizeof(float), &al_bytes)) {
            return BM_ERR_RANGE;
        }
    }
    if (!use_tg32 && !use_b4 && K > 512u) {
        size_t bk3 = 0u;
        if (mul_sz_ovf((size_t)b_count * 3u, K, &bk3) ||
            mul_sz_ovf(bk3, sizeof(float), &wdev_bytes)) {
            return BM_ERR_RANGE;
        }
    }
    if (trans_marg != nil) {
        if (mul_sz_ovf(b_count, kk_bytes, &tm_bytes)) {
            return BM_ERR_RANGE;
        }
        uv_bytes = al_bytes;
    }
    if (!ensure_priv(sc, dev, 0, k_bytes) ||
        !ensure_priv(sc, dev, 1, k_bytes) ||
        !ensure_priv(sc, dev, 2, kk_bytes) ||
        !ensure_priv(sc, dev, 3, kk_bytes) ||
        !ensure_priv(sc, dev, 4, kk_bytes) ||
        !ensure_priv(sc, dev, 5, 64u) ||
        !ensure_priv(sc, dev, 6, al_bytes) ||
        !ensure_priv(sc, dev, 7, wdev_bytes) ||
        !ensure_priv(sc, dev, 8, tm_bytes) ||
        !ensure_priv(sc, dev, 9, 64u) ||
        !ensure_priv(sc, dev, 10, uv_bytes) ||
        !ensure_priv(sc, dev, 11, uv_bytes)) {
        return BM_ERR_MEMORY;
    }

    const uint32_t split_cap = (K <= 32u) ? 20u : ((K <= 64u) ? 16u : 8u);
    const uint32_t split_k = b_count < split_cap ? b_count : split_cap;
    gpu_crf_params P;
    memset(&P, 0, sizeof P);
    P.batch = desc->batch;
    P.max_time = T;
    P.num_states = K;
    P.has_start = start_tr != nil ? 1u : 0u;
    P.has_end = end_tr != nil ? 1u : 0u;
    P.has_seq_lens = seq_lens != nil ? 1u : 0u;
    P.has_node_marg = node_marg != nil ? 1u : 0u;
    P.has_trans_marg = trans_marg != nil ? 1u : 0u;
    P.b_start = b_start;
    P.b_count = b_count;
    P.bp_bytes = split_k;

    id<MTLBuffer> ro_st = start_tr != nil ? start_tr : c->dummy_buf;
    size_t ro_st_off = start_tr != nil ? start_tr_off : 0u;
    id<MTLBuffer> ro_et = end_tr != nil ? end_tr : c->dummy_buf;
    size_t ro_et_off = end_tr != nil ? end_tr_off : 0u;
    id<MTLBuffer> ro_sl = seq_lens != nil ? seq_lens : c->dummy_buf;
    size_t ro_sl_off = seq_lens != nil ? seq_lens_off : 0u;
    id<MTLBuffer> wr_nm = node_marg != nil ? node_marg : sc->_priv[9];
    size_t wr_nm_off = node_marg != nil ? node_marg_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    // Pass 0: prep max-shifted transition matrices once per batch.
    [enc setComputePipelineState:c->pso_crf_prep_trans];
    [enc setBuffer:trans offset:trans_off atIndex:0];
    [enc setBuffer:sc->_priv[0] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[1] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[2] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[3] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[4] offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[5] offset:0 atIndex:6];
    [enc setBytes:&P length:sizeof P atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // Pass 1: forward-backward log_z + node_marg + (U/V factors or fallback tm_part).
    [enc setComputePipelineState:pso_fb];
    [enc setBuffer:emit offset:emit_off atIndex:0];
    [enc setBuffer:trans offset:trans_off atIndex:1];
    [enc setBuffer:ro_st offset:ro_st_off atIndex:2];
    [enc setBuffer:ro_et offset:ro_et_off atIndex:3];
    [enc setBuffer:ro_sl offset:ro_sl_off atIndex:4];
    [enc setBuffer:sc->_priv[0] offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[1] offset:0 atIndex:6];
    [enc setBuffer:sc->_priv[2] offset:0 atIndex:7];
    [enc setBuffer:sc->_priv[3] offset:0 atIndex:8];
    [enc setBuffer:sc->_priv[4] offset:0 atIndex:9];
    [enc setBuffer:sc->_priv[5] offset:0 atIndex:10];
    [enc setBuffer:sc->_priv[6] offset:0 atIndex:11];
    if (use_tg32) {
        [enc setBuffer:log_z offset:log_z_off atIndex:12];
        [enc setBuffer:wr_nm offset:wr_nm_off atIndex:13];
        [enc setBuffer:sc->_priv[8] offset:0 atIndex:14];
        [enc setBuffer:sc->_priv[10] offset:0 atIndex:15];
        [enc setBuffer:sc->_priv[11] offset:0 atIndex:16];
        [enc setBytes:&P length:sizeof P atIndex:17];
        [enc dispatchThreadgroups:MTLSizeMake((b_count + 1u) / 2u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    } else if (use_b4) {
        size_t tg_mat_bytes =
            (K <= 64u) ? ((kk_bytes + 15u) & ~(size_t)15u) : 16u;
        [enc setBuffer:log_z offset:log_z_off atIndex:12];
        [enc setBuffer:wr_nm offset:wr_nm_off atIndex:13];
        [enc setBuffer:sc->_priv[8] offset:0 atIndex:14];
        [enc setBuffer:sc->_priv[10] offset:0 atIndex:15];
        [enc setBuffer:sc->_priv[11] offset:0 atIndex:16];
        [enc setBytes:&P length:sizeof P atIndex:17];
        [enc setThreadgroupMemoryLength:tg_mat_bytes atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake((b_count + 3u) / 4u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(nt, 1u, 1u)];
    } else {
        [enc setBuffer:sc->_priv[7] offset:0 atIndex:12];
        [enc setBuffer:log_z offset:log_z_off atIndex:13];
        [enc setBuffer:wr_nm offset:wr_nm_off atIndex:14];
        [enc setBuffer:sc->_priv[8] offset:0 atIndex:15];
        [enc setBuffer:sc->_priv[10] offset:0 atIndex:16];
        [enc setBuffer:sc->_priv[11] offset:0 atIndex:17];
        [enc setBytes:&P length:sizeof P atIndex:18];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    // Pass 2: Split-F 32x32 GEMM (for fast_tm) + TwoSum reduction.
    if (trans_marg != nil) {
        [enc setComputePipelineState:c->pso_crf_tm_gemm];
        [enc setBuffer:sc->_priv[10] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[11] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[4] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[5] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[8] offset:0 atIndex:4];
        [enc setBytes:&P length:sizeof P atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((K + 31u) / 32u,
                                              (K + 31u) / 32u, split_k)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        [enc setComputePipelineState:c->pso_crf_tm_reduce];
        [enc setBuffer:sc->_priv[8] offset:0 atIndex:0];
        [enc setBuffer:trans_marg offset:trans_marg_off atIndex:1];
        [enc setBuffer:sc->_priv[5] offset:0 atIndex:2];
        [enc setBytes:&P length:sizeof P atIndex:3];
        uint32_t tg = kk < 64u ? (uint32_t)kk : 64u;
        uint32_t ng = (uint32_t)((kk + tg - 1u) / tg);
        [enc dispatchThreadgroups:MTLSizeMake(ng, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_beam_range(
    seq_gpu_cache *c, id<MTLDevice> dev, id<MTLCommandBuffer> cb,
    BmSeqScratch *sc, const bm_seq_ctc_beam_desc *desc, id<MTLBuffer> logits,
    size_t logits_off, id<MTLBuffer> in_lens, size_t in_lens_off,
    id<MTLBuffer> out_tokens, size_t out_tokens_off, id<MTLBuffer> out_lens,
    size_t out_lens_off, id<MTLBuffer> out_scores, size_t out_scores_off,
    uint32_t b_start, uint32_t b_count)
{
    if (b_count == 0u) {
        return BM_OK;
    }
    if (c->pso_beam_topk.maxTotalThreadsPerThreadgroup < 256u ||
        c->pso_beam_expand.maxTotalThreadsPerThreadgroup < 128u) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint32_t T = desc->max_time;
    const uint32_t W = desc->beam_width;
    const uint32_t M = bm_seq_ctc_beam_eff_m_nb(desc);

    size_t bt = 0u, btm = 0u, blp_bytes = 0u, top_bytes = 0u;
    size_t trie_stride = (size_t)T * W + 8u;
    size_t cand_stride = (size_t)W + (size_t)W * M + 4u;
    size_t trie_bytes = 0u, cand_bytes = 0u;
    if (mul_sz_ovf(b_count, T, &bt) ||
        mul_sz_ovf(bt, sizeof(float), &blp_bytes) ||
        mul_sz_ovf(bt, M, &btm) ||
        mul_sz_ovf(btm, sizeof(float), &top_bytes) ||
        mul_sz_ovf(b_count, trie_stride, &trie_bytes) ||
        mul_sz_ovf(trie_bytes, 8u, &trie_bytes) ||
        mul_sz_ovf(b_count, cand_stride, &cand_bytes) ||
        mul_sz_ovf(cand_bytes, 48u, &cand_bytes)) {
        return BM_ERR_RANGE;
    }
    if (!ensure_priv(sc, dev, 0, blp_bytes) ||
        !ensure_priv(sc, dev, 1, top_bytes) ||
        !ensure_priv(sc, dev, 2, top_bytes) ||
        !ensure_priv(sc, dev, 3, trie_bytes) ||
        !ensure_priv(sc, dev, 4, cand_bytes)) {
        return BM_ERR_MEMORY;
    }

    gpu_beam_params P;
    memset(&P, 0, sizeof P);
    P.batch = desc->batch;
    P.max_time = T;
    P.vocab_size = desc->vocab_size;
    P.blank_id = desc->blank_id;
    P.beam_width = W;
    P.top_k = desc->top_k;
    P.max_out_len = desc->max_out_len;
    P.input_is_log_probs = desc->input_is_log_probs != 0u ? 1u : 0u;
    P.eff_m_nb = M;
    P.has_in_lens = in_lens != nil ? 1u : 0u;
    P.b_start = b_start;
    P.b_count = b_count;
    P.align_flags =
        ((desc->vocab_size & 3u) == 0u && (logits_off & 15u) == 0u) ? 1u : 0u;

    id<MTLBuffer> ro_il = in_lens != nil ? in_lens : c->dummy_buf;
    size_t ro_il_off = in_lens != nil ? in_lens_off : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        return BM_ERR_METAL;
    }

    // Pass 1: fused log-softmax + exact top-M_nb non-blank pruning.
    [enc setComputePipelineState:c->pso_beam_topk];
    [enc setBuffer:logits offset:logits_off atIndex:0];
    [enc setBuffer:ro_il offset:ro_il_off atIndex:1];
    [enc setBuffer:sc->_priv[0] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[1] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[2] offset:0 atIndex:4];
    [enc setBytes:&P length:sizeof P atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(T, b_count, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // Pass 2: TG-resident prefix beam expansion & trie backtrack.
    [enc setComputePipelineState:c->pso_beam_expand];
    [enc setBuffer:ro_il offset:ro_il_off atIndex:0];
    [enc setBuffer:sc->_priv[0] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[1] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[2] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[3] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[4] offset:0 atIndex:5];
    [enc setBuffer:out_tokens offset:out_tokens_off atIndex:6];
    [enc setBuffer:out_lens offset:out_lens_off atIndex:7];
    [enc setBuffer:out_scores offset:out_scores_off atIndex:8];
    [enc setBytes:&P length:sizeof P atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Per-Slot MTLSharedEvent Pool)
// ---------------------------------------------------------------------------

bm_status bm_gpu_seq_ctc_loss_grad_f32_encode(
    bm_gpu_seq *eng, void *command_buffer, const bm_seq_ctc_desc *desc,
    void *logits_buf, size_t logits_off, void *in_lens_buf, size_t in_lens_off,
    void *targets_buf, size_t targets_off, void *target_lens_buf,
    size_t target_lens_off, void *loss_buf, size_t loss_off, void *dlogits_buf,
    size_t dlogits_off)
{
    if (eng == NULL || command_buffer == NULL || logits_buf == NULL ||
        loss_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_seq_ctc_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (desc->max_target_len > 0u && targets_buf == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> logits = (__bridge id<MTLBuffer>)logits_buf;
        id<MTLBuffer> in_lens = (__bridge id<MTLBuffer>)in_lens_buf;
        id<MTLBuffer> targets = (__bridge id<MTLBuffer>)targets_buf;
        id<MTLBuffer> target_lens = (__bridge id<MTLBuffer>)target_lens_buf;
        id<MTLBuffer> loss = (__bridge id<MTLBuffer>)loss_buf;
        id<MTLBuffer> dlogits = (__bridge id<MTLBuffer>)dlogits_buf;

        const size_t log_bytes = (size_t)desc->batch * desc->max_time *
                                 desc->vocab_size * sizeof(float);
        const size_t len_bytes = (size_t)desc->batch * sizeof(uint32_t);
        const size_t tgt_bytes =
            (size_t)desc->batch * desc->max_target_len * sizeof(int32_t);
        const size_t loss_bytes = (size_t)desc->batch * sizeof(float);

        if (!check_range(logits, logits_off, log_bytes, 4u) ||
            !check_range(loss, loss_off, loss_bytes, 4u) ||
            (in_lens != nil && !check_range(in_lens, in_lens_off, len_bytes, 4u)) ||
            (desc->max_target_len > 0u &&
             !check_range(targets, targets_off, tgt_bytes, 4u)) ||
            (target_lens != nil &&
             !check_range(target_lens, target_lens_off, len_bytes, 4u)) ||
            (dlogits != nil &&
             !check_range(dlogits, dlogits_off, log_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(loss, loss_off, loss_bytes, logits, logits_off,
                         log_bytes) ||
            bufs_overlap(loss, loss_off, loss_bytes, in_lens, in_lens_off,
                         len_bytes) ||
            bufs_overlap(loss, loss_off, loss_bytes, targets, targets_off,
                         tgt_bytes) ||
            bufs_overlap(loss, loss_off, loss_bytes, target_lens,
                         target_lens_off, len_bytes) ||
            (dlogits != nil &&
             (bufs_overlap(dlogits, dlogits_off, log_bytes, logits, logits_off,
                           log_bytes) ||
              bufs_overlap(dlogits, dlogits_off, log_bytes, loss, loss_off,
                           loss_bytes) ||
              bufs_overlap(dlogits, dlogits_off, log_bytes, in_lens,
                           in_lens_off, len_bytes) ||
              bufs_overlap(dlogits, dlogits_off, log_bytes, targets,
                           targets_off, tgt_bytes) ||
              bufs_overlap(dlogits, dlogits_off, log_bytes, target_lens,
                           target_lens_off, len_bytes)))) {
            return BM_ERR_ARG;
        }

        BmSeqScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_ctc_range(eng->cache, eng->dev, cb, sc, desc, logits,
                              logits_off, in_lens, in_lens_off, targets,
                              targets_off, target_lens, target_lens_off, loss,
                              loss_off, dlogits, dlogits_off, 0u, desc->batch);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_seq_soft_dtw_f32_encode(
    bm_gpu_seq *eng, void *command_buffer, const bm_seq_soft_dtw_desc *desc,
    void *x_buf, size_t x_off, void *x_lens_buf, size_t x_lens_off, void *y_buf,
    size_t y_off, void *y_lens_buf, size_t y_lens_off, void *dist_buf,
    size_t dist_off, void *dx_buf, size_t dx_off, void *dy_buf, size_t dy_off)
{
    if (eng == NULL || command_buffer == NULL || x_buf == NULL ||
        y_buf == NULL || dist_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_seq_soft_dtw_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> x_lens = (__bridge id<MTLBuffer>)x_lens_buf;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> y_lens = (__bridge id<MTLBuffer>)y_lens_buf;
        id<MTLBuffer> dist = (__bridge id<MTLBuffer>)dist_buf;
        id<MTLBuffer> dx = (__bridge id<MTLBuffer>)dx_buf;
        id<MTLBuffer> dy = (__bridge id<MTLBuffer>)dy_buf;

        const size_t x_bytes =
            (size_t)desc->batch * desc->len_x * desc->dim * sizeof(float);
        const size_t y_bytes =
            (size_t)desc->batch * desc->len_y * desc->dim * sizeof(float);
        const size_t len_bytes = (size_t)desc->batch * sizeof(uint32_t);
        const size_t d_bytes = (size_t)desc->batch * sizeof(float);

        if (!check_range(x, x_off, x_bytes, 4u) ||
            !check_range(y, y_off, y_bytes, 4u) ||
            !check_range(dist, dist_off, d_bytes, 4u) ||
            (x_lens != nil && !check_range(x_lens, x_lens_off, len_bytes, 4u)) ||
            (y_lens != nil && !check_range(y_lens, y_lens_off, len_bytes, 4u)) ||
            (dx != nil && !check_range(dx, dx_off, x_bytes, 4u)) ||
            (dy != nil && !check_range(dy, dy_off, y_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(dist, dist_off, d_bytes, x, x_off, x_bytes) ||
            bufs_overlap(dist, dist_off, d_bytes, y, y_off, y_bytes) ||
            bufs_overlap(dist, dist_off, d_bytes, x_lens, x_lens_off, len_bytes) ||
            bufs_overlap(dist, dist_off, d_bytes, y_lens, y_lens_off, len_bytes) ||
            (dx != nil &&
             (bufs_overlap(dx, dx_off, x_bytes, x, x_off, x_bytes) ||
              bufs_overlap(dx, dx_off, x_bytes, y, y_off, y_bytes) ||
              bufs_overlap(dx, dx_off, x_bytes, dist, dist_off, d_bytes) ||
              bufs_overlap(dx, dx_off, x_bytes, x_lens, x_lens_off, len_bytes) ||
              bufs_overlap(dx, dx_off, x_bytes, y_lens, y_lens_off, len_bytes))) ||
            (dy != nil &&
             (bufs_overlap(dy, dy_off, y_bytes, x, x_off, x_bytes) ||
              bufs_overlap(dy, dy_off, y_bytes, y, y_off, y_bytes) ||
              bufs_overlap(dy, dy_off, y_bytes, dist, dist_off, d_bytes) ||
              bufs_overlap(dy, dy_off, y_bytes, x_lens, x_lens_off, len_bytes) ||
              bufs_overlap(dy, dy_off, y_bytes, y_lens, y_lens_off, len_bytes))) ||
            (dx != nil && dy != nil &&
             bufs_overlap(dx, dx_off, x_bytes, dy, dy_off, y_bytes))) {
            return BM_ERR_ARG;
        }

        BmSeqScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_sdtw_range(eng->cache, eng->dev, cb, sc, desc, x, x_off,
                               x_lens, x_lens_off, y, y_off, y_lens, y_lens_off,
                               dist, dist_off, dx, dx_off, dy, dy_off, 0u,
                               desc->batch);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_seq_viterbi_f32_encode(
    bm_gpu_seq *eng, void *command_buffer, const bm_seq_crf_desc *desc,
    void *emit_buf, size_t emit_off, void *trans_buf, size_t trans_off,
    void *start_trans_buf, size_t start_trans_off, void *end_trans_buf,
    size_t end_trans_off, void *seq_lens_buf, size_t seq_lens_off,
    void *path_buf, size_t path_off, void *best_score_buf,
    size_t best_score_off)
{
    if (eng == NULL || command_buffer == NULL || emit_buf == NULL ||
        trans_buf == NULL || path_buf == NULL || best_score_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_seq_crf_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> emit = (__bridge id<MTLBuffer>)emit_buf;
        id<MTLBuffer> trans = (__bridge id<MTLBuffer>)trans_buf;
        id<MTLBuffer> start_tr = (__bridge id<MTLBuffer>)start_trans_buf;
        id<MTLBuffer> end_tr = (__bridge id<MTLBuffer>)end_trans_buf;
        id<MTLBuffer> seq_lens = (__bridge id<MTLBuffer>)seq_lens_buf;
        id<MTLBuffer> path = (__bridge id<MTLBuffer>)path_buf;
        id<MTLBuffer> best_sc = (__bridge id<MTLBuffer>)best_score_buf;

        const size_t e_bytes = (size_t)desc->batch * desc->max_time *
                               desc->num_states * sizeof(float);
        const size_t a_bytes =
            (size_t)desc->num_states * desc->num_states * sizeof(float);
        const size_t k_bytes = (size_t)desc->num_states * sizeof(float);
        const size_t l_bytes = (size_t)desc->batch * sizeof(uint32_t);
        const size_t p_bytes =
            (size_t)desc->batch * desc->max_time * sizeof(int32_t);
        const size_t s_bytes = (size_t)desc->batch * sizeof(float);

        if (!check_range(emit, emit_off, e_bytes, 4u) ||
            !check_range(trans, trans_off, a_bytes, 4u) ||
            !check_range(path, path_off, p_bytes, 4u) ||
            !check_range(best_sc, best_score_off, s_bytes, 4u) ||
            (start_tr != nil &&
             !check_range(start_tr, start_trans_off, k_bytes, 4u)) ||
            (end_tr != nil && !check_range(end_tr, end_trans_off, k_bytes, 4u)) ||
            (seq_lens != nil &&
             !check_range(seq_lens, seq_lens_off, l_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(path, path_off, p_bytes, emit, emit_off, e_bytes) ||
            bufs_overlap(path, path_off, p_bytes, trans, trans_off, a_bytes) ||
            bufs_overlap(path, path_off, p_bytes, start_tr, start_trans_off,
                         k_bytes) ||
            bufs_overlap(path, path_off, p_bytes, end_tr, end_trans_off,
                         k_bytes) ||
            bufs_overlap(path, path_off, p_bytes, seq_lens, seq_lens_off,
                         l_bytes) ||
            bufs_overlap(path, path_off, p_bytes, best_sc, best_score_off,
                         s_bytes) ||
            bufs_overlap(best_sc, best_score_off, s_bytes, emit, emit_off,
                         e_bytes) ||
            bufs_overlap(best_sc, best_score_off, s_bytes, trans, trans_off,
                         a_bytes) ||
            bufs_overlap(best_sc, best_score_off, s_bytes, start_tr,
                         start_trans_off, k_bytes) ||
            bufs_overlap(best_sc, best_score_off, s_bytes, end_tr,
                         end_trans_off, k_bytes) ||
            bufs_overlap(best_sc, best_score_off, s_bytes, seq_lens,
                         seq_lens_off, l_bytes)) {
            return BM_ERR_ARG;
        }

        BmSeqScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_viterbi_range(eng->cache, eng->dev, cb, sc, desc, emit,
                                  emit_off, trans, trans_off, start_tr,
                                  start_trans_off, end_tr, end_trans_off,
                                  seq_lens, seq_lens_off, path, path_off,
                                  best_sc, best_score_off, 0u, desc->batch);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_seq_crf_f32_encode(
    bm_gpu_seq *eng, void *command_buffer, const bm_seq_crf_desc *desc,
    void *emit_buf, size_t emit_off, void *trans_buf, size_t trans_off,
    void *start_trans_buf, size_t start_trans_off, void *end_trans_buf,
    size_t end_trans_off, void *seq_lens_buf, size_t seq_lens_off,
    void *log_z_buf, size_t log_z_off, void *node_marg_buf,
    size_t node_marg_off, void *trans_marg_buf, size_t trans_marg_off)
{
    if (eng == NULL || command_buffer == NULL || emit_buf == NULL ||
        trans_buf == NULL || log_z_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_seq_crf_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> emit = (__bridge id<MTLBuffer>)emit_buf;
        id<MTLBuffer> trans = (__bridge id<MTLBuffer>)trans_buf;
        id<MTLBuffer> start_tr = (__bridge id<MTLBuffer>)start_trans_buf;
        id<MTLBuffer> end_tr = (__bridge id<MTLBuffer>)end_trans_buf;
        id<MTLBuffer> seq_lens = (__bridge id<MTLBuffer>)seq_lens_buf;
        id<MTLBuffer> log_z = (__bridge id<MTLBuffer>)log_z_buf;
        id<MTLBuffer> node_marg = (__bridge id<MTLBuffer>)node_marg_buf;
        id<MTLBuffer> trans_marg = (__bridge id<MTLBuffer>)trans_marg_buf;

        const size_t e_bytes = (size_t)desc->batch * desc->max_time *
                               desc->num_states * sizeof(float);
        const size_t a_bytes =
            (size_t)desc->num_states * desc->num_states * sizeof(float);
        const size_t k_bytes = (size_t)desc->num_states * sizeof(float);
        const size_t l_bytes = (size_t)desc->batch * sizeof(uint32_t);
        const size_t z_bytes = (size_t)desc->batch * sizeof(float);

        if (!check_range(emit, emit_off, e_bytes, 4u) ||
            !check_range(trans, trans_off, a_bytes, 4u) ||
            !check_range(log_z, log_z_off, z_bytes, 4u) ||
            (start_tr != nil &&
             !check_range(start_tr, start_trans_off, k_bytes, 4u)) ||
            (end_tr != nil && !check_range(end_tr, end_trans_off, k_bytes, 4u)) ||
            (seq_lens != nil &&
             !check_range(seq_lens, seq_lens_off, l_bytes, 4u)) ||
            (node_marg != nil &&
             !check_range(node_marg, node_marg_off, e_bytes, 4u)) ||
            (trans_marg != nil &&
             !check_range(trans_marg, trans_marg_off, a_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(log_z, log_z_off, z_bytes, emit, emit_off, e_bytes) ||
            bufs_overlap(log_z, log_z_off, z_bytes, trans, trans_off, a_bytes) ||
            bufs_overlap(log_z, log_z_off, z_bytes, start_tr, start_trans_off,
                         k_bytes) ||
            bufs_overlap(log_z, log_z_off, z_bytes, end_tr, end_trans_off,
                         k_bytes) ||
            bufs_overlap(log_z, log_z_off, z_bytes, seq_lens, seq_lens_off,
                         l_bytes) ||
            (node_marg != nil &&
             (bufs_overlap(node_marg, node_marg_off, e_bytes, emit, emit_off,
                           e_bytes) ||
              bufs_overlap(node_marg, node_marg_off, e_bytes, trans, trans_off,
                           a_bytes) ||
              bufs_overlap(node_marg, node_marg_off, e_bytes, start_tr,
                           start_trans_off, k_bytes) ||
              bufs_overlap(node_marg, node_marg_off, e_bytes, end_tr,
                           end_trans_off, k_bytes) ||
              bufs_overlap(node_marg, node_marg_off, e_bytes, seq_lens,
                           seq_lens_off, l_bytes) ||
              bufs_overlap(node_marg, node_marg_off, e_bytes, log_z, log_z_off,
                           z_bytes))) ||
            (trans_marg != nil &&
             (bufs_overlap(trans_marg, trans_marg_off, a_bytes, emit, emit_off,
                           e_bytes) ||
              bufs_overlap(trans_marg, trans_marg_off, a_bytes, trans,
                           trans_off, a_bytes) ||
              bufs_overlap(trans_marg, trans_marg_off, a_bytes, start_tr,
                           start_trans_off, k_bytes) ||
              bufs_overlap(trans_marg, trans_marg_off, a_bytes, end_tr,
                           end_trans_off, k_bytes) ||
              bufs_overlap(trans_marg, trans_marg_off, a_bytes, seq_lens,
                           seq_lens_off, l_bytes) ||
              bufs_overlap(trans_marg, trans_marg_off, a_bytes, log_z,
                           log_z_off, z_bytes) ||
              (node_marg != nil &&
               bufs_overlap(trans_marg, trans_marg_off, a_bytes, node_marg,
                            node_marg_off, e_bytes))))) {
            return BM_ERR_ARG;
        }

        BmSeqScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_crf_range(eng->cache, eng->dev, cb, sc, desc, emit,
                              emit_off, trans, trans_off, start_tr,
                              start_trans_off, end_tr, end_trans_off, seq_lens,
                              seq_lens_off, log_z, log_z_off, node_marg,
                              node_marg_off, trans_marg, trans_marg_off, 0u,
                              desc->batch);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_seq_ctc_beam_search_f32_encode(
    bm_gpu_seq *eng, void *command_buffer, const bm_seq_ctc_beam_desc *desc,
    void *logits_buf, size_t logits_off, void *in_lens_buf, size_t in_lens_off,
    void *out_tokens_buf, size_t out_tokens_off, void *out_lens_buf,
    size_t out_lens_off, void *out_scores_buf, size_t out_scores_off)
{
    if (eng == NULL || command_buffer == NULL || logits_buf == NULL ||
        out_tokens_buf == NULL || out_lens_buf == NULL ||
        out_scores_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_seq_ctc_beam_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
        id<MTLBuffer> logits = (__bridge id<MTLBuffer>)logits_buf;
        id<MTLBuffer> in_lens = (__bridge id<MTLBuffer>)in_lens_buf;
        id<MTLBuffer> out_tokens = (__bridge id<MTLBuffer>)out_tokens_buf;
        id<MTLBuffer> out_lens = (__bridge id<MTLBuffer>)out_lens_buf;
        id<MTLBuffer> out_scores = (__bridge id<MTLBuffer>)out_scores_buf;

        const size_t log_bytes = (size_t)desc->batch * desc->max_time *
                                 desc->vocab_size * sizeof(float);
        const size_t il_bytes = (size_t)desc->batch * sizeof(uint32_t);
        const size_t tok_bytes = (size_t)desc->batch * desc->top_k *
                                 desc->max_out_len * sizeof(int32_t);
        const size_t ol_bytes =
            (size_t)desc->batch * desc->top_k * sizeof(uint32_t);
        const size_t os_bytes =
            (size_t)desc->batch * desc->top_k * sizeof(float);

        if (!check_range(logits, logits_off, log_bytes, 4u) ||
            !check_range(out_tokens, out_tokens_off, tok_bytes, 4u) ||
            !check_range(out_lens, out_lens_off, ol_bytes, 4u) ||
            !check_range(out_scores, out_scores_off, os_bytes, 4u) ||
            (in_lens != nil && !check_range(in_lens, in_lens_off, il_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(out_tokens, out_tokens_off, tok_bytes, logits,
                         logits_off, log_bytes) ||
            bufs_overlap(out_tokens, out_tokens_off, tok_bytes, in_lens,
                         in_lens_off, il_bytes) ||
            bufs_overlap(out_tokens, out_tokens_off, tok_bytes, out_lens,
                         out_lens_off, ol_bytes) ||
            bufs_overlap(out_tokens, out_tokens_off, tok_bytes, out_scores,
                         out_scores_off, os_bytes) ||
            bufs_overlap(out_lens, out_lens_off, ol_bytes, logits, logits_off,
                         log_bytes) ||
            bufs_overlap(out_lens, out_lens_off, ol_bytes, in_lens, in_lens_off,
                         il_bytes) ||
            bufs_overlap(out_lens, out_lens_off, ol_bytes, out_scores,
                         out_scores_off, os_bytes) ||
            bufs_overlap(out_scores, out_scores_off, os_bytes, logits,
                         logits_off, log_bytes) ||
            bufs_overlap(out_scores, out_scores_off, os_bytes, in_lens,
                         in_lens_off, il_bytes)) {
            return BM_ERR_ARG;
        }

        BmSeqScratch *sc = [eng->encode_pool borrowForDevice:eng->dev];
        if (sc == nil) {
            return BM_ERR_MEMORY;
        }
        st = encode_beam_range(eng->cache, eng->dev, cb, sc, desc, logits,
                               logits_off, in_lens, in_lens_off, out_tokens,
                               out_tokens_off, out_lens, out_lens_off,
                               out_scores, out_scores_off, 0u, desc->batch);
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Blocking GPU / CPU / AUTO / Whole-Machine HETERO Execution APIs
// ---------------------------------------------------------------------------

static bm_status validate_shared_ctc_inputs(const bm_seq_ctc_desc *desc,
                                            id<MTLBuffer> in_lens,
                                            id<MTLBuffer> targets,
                                            id<MTLBuffer> target_lens)
{
    const uint32_t *il =
        (in_lens != nil && !is_private_buf(in_lens))
            ? (const uint32_t *)in_lens.contents
            : NULL;
    const uint32_t *tl =
        (target_lens != nil && !is_private_buf(target_lens))
            ? (const uint32_t *)target_lens.contents
            : NULL;
    const int32_t *tg =
        (desc->max_target_len > 0u && targets != nil && !is_private_buf(targets))
            ? (const int32_t *)targets.contents
            : NULL;
    if (il == NULL && tl == NULL && tg == NULL) {
        return BM_OK;
    }
    for (uint32_t b = 0u; b < desc->batch; b++) {
        uint32_t tb = il != NULL ? il[b] : desc->max_time;
        uint32_t lb = tl != NULL ? tl[b] : desc->max_target_len;
        if (tb > desc->max_time || lb > desc->max_target_len) {
            return BM_ERR_RANGE;
        }
        if (tg != NULL && lb > 0u &&
            (target_lens == nil || !is_private_buf(target_lens))) {
            const int32_t *row = tg + (size_t)b * desc->max_target_len;
            for (uint32_t l = 0u; l < lb; l++) {
                if (row[l] < 0 || (uint32_t)row[l] >= desc->vocab_size ||
                    (uint32_t)row[l] == desc->blank_id) {
                    return BM_ERR_RANGE;
                }
            }
        }
    }
    return BM_OK;
}

bm_status bm_gpu_seq_ctc_loss_grad_f32(bm_gpu_seq *eng,
                                       const bm_seq_ctc_desc *desc,
                                       void *logits_buf, void *in_lens_buf,
                                       void *targets_buf, void *target_lens_buf,
                                       void *loss_buf, void *dlogits_buf,
                                       double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || logits_buf == NULL || loss_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_seq_ctc_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (desc->max_target_len > 0u && targets_buf == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLBuffer> logits = (__bridge id<MTLBuffer>)logits_buf;
        id<MTLBuffer> in_lens = (__bridge id<MTLBuffer>)in_lens_buf;
        id<MTLBuffer> targets = (__bridge id<MTLBuffer>)targets_buf;
        id<MTLBuffer> target_lens = (__bridge id<MTLBuffer>)target_lens_buf;
        id<MTLBuffer> loss = (__bridge id<MTLBuffer>)loss_buf;
        id<MTLBuffer> dlogits = (__bridge id<MTLBuffer>)dlogits_buf;

        const size_t log_bytes = (size_t)desc->batch * desc->max_time *
                                 desc->vocab_size * sizeof(float);
        const size_t len_bytes = (size_t)desc->batch * sizeof(uint32_t);
        const size_t tgt_bytes =
            (size_t)desc->batch * desc->max_target_len * sizeof(int32_t);
        const size_t loss_bytes = (size_t)desc->batch * sizeof(float);

        if (!check_range(logits, 0u, log_bytes, 4u) ||
            !check_range(loss, 0u, loss_bytes, 4u) ||
            (in_lens != nil && !check_range(in_lens, 0u, len_bytes, 4u)) ||
            (desc->max_target_len > 0u &&
             !check_range(targets, 0u, tgt_bytes, 4u)) ||
            (target_lens != nil &&
             !check_range(target_lens, 0u, len_bytes, 4u)) ||
            (dlogits != nil && !check_range(dlogits, 0u, log_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(loss, 0u, loss_bytes, logits, 0u, log_bytes) ||
            bufs_overlap(loss, 0u, loss_bytes, in_lens, 0u, len_bytes) ||
            bufs_overlap(loss, 0u, loss_bytes, targets, 0u, tgt_bytes) ||
            bufs_overlap(loss, 0u, loss_bytes, target_lens, 0u, len_bytes) ||
            (dlogits != nil &&
             (bufs_overlap(dlogits, 0u, log_bytes, logits, 0u, log_bytes) ||
              bufs_overlap(dlogits, 0u, log_bytes, loss, 0u, loss_bytes) ||
              bufs_overlap(dlogits, 0u, log_bytes, in_lens, 0u, len_bytes) ||
              bufs_overlap(dlogits, 0u, log_bytes, targets, 0u, tgt_bytes) ||
              bufs_overlap(dlogits, 0u, log_bytes, target_lens, 0u,
                           len_bytes)))) {
            return BM_ERR_ARG;
        }

        const int any_priv =
            is_private_buf(logits) || is_private_buf(in_lens) ||
            (desc->max_target_len > 0u && is_private_buf(targets)) ||
            is_private_buf(target_lens) || is_private_buf(loss) ||
            is_private_buf(dlogits);
        if ((eng->mode == BM_SEQ_CPU || eng->mode == BM_SEQ_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }

        st = validate_shared_ctc_inputs(desc, in_lens, targets, target_lens);
        if (st != BM_OK) {
            return st;
        }

        bm_seq_mode eff = eng->mode;
        if (eff == BM_SEQ_AUTO) {
            if (any_priv) {
                eff = BM_SEQ_GPU;
            } else {
                const uint64_t work = (uint64_t)desc->batch * desc->max_time *
                                      desc->vocab_size;
                const uint64_t lanes =
                    (uint64_t)desc->batch * desc->vocab_size;
                if (lanes <= 2048ull || (desc->batch < 16u && lanes <= 16384ull) ||
                    work <= 262144ull) {
                    eff = BM_SEQ_CPU;
                } else {
                    eff = (desc->batch >= 16u && work >= 1048576ull)
                              ? BM_SEQ_HETERO
                              : BM_SEQ_GPU;
                }
            }
        }

        if (eff == BM_SEQ_CPU) {
            return bm_cpu_seq_ctc_loss_grad_f32(
                desc, (const float *)logits.contents,
                in_lens != nil ? (const uint32_t *)in_lens.contents : NULL,
                desc->max_target_len > 0u ? (const int32_t *)targets.contents
                                          : NULL,
                target_lens != nil ? (const uint32_t *)target_lens.contents
                                   : NULL,
                (float *)loss.contents,
                dlogits != nil ? (float *)dlogits.contents : NULL, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_SEQ_HETERO) {
            const uint64_t key =
                shape_key_5(desc->batch, desc->max_time, desc->vocab_size,
                            desc->max_target_len,
                            (desc->input_is_log_probs ? 2u : 0u) |
                                (dlogits != nil ? 1u : 0u));
            const double total_work =
                (double)desc->batch * (double)desc->max_time *
                (double)(desc->vocab_size + 2u * desc->max_target_len + 1u);
            const double frac =
                hetero_choose_frac(eng, SEQ_OP_CTC, key, total_work, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_seq_ctc_loss_grad_f32(
                    desc, (const float *)logits.contents,
                    in_lens != nil ? (const uint32_t *)in_lens.contents : NULL,
                    desc->max_target_len > 0u
                        ? (const int32_t *)targets.contents
                        : NULL,
                    target_lens != nil ? (const uint32_t *)target_lens.contents
                                       : NULL,
                    (float *)loss.contents,
                    dlogits != nil ? (float *)dlogits.contents : NULL, 0u);
            }
            const uint64_t step =
                dlogits != nil
                    ? cacheline_step_u64((uint64_t)desc->max_time *
                                         desc->vocab_size * sizeof(float))
                    : 1ull;
            seq_batch_split sp = plan_batch_split(desc->batch, step, frac);
            if (sp.can_split) {
                const uint32_t g = sp.gpu_count;
                const uint32_t c_cnt = desc->batch - g;
                float *cpu_loss_tmp = (float *)malloc(c_cnt * sizeof(float));
                if (cpu_loss_tmp == NULL) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    free(cpu_loss_tmp);
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                st = encode_ctc_range(eng->cache, eng->dev, cb,
                                      eng->sync_scratch, desc, logits, 0u,
                                      in_lens, 0u, targets, 0u, target_lens, 0u,
                                      loss, 0u, dlogits, 0u, 0u, g);
                if (st != BM_OK) {
                    free(cpu_loss_tmp);
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(eng, SEQ_OP_CTC, key) ||
                    (gpu_ns_out != NULL);
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++eng->signal;
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                const uint64_t t_commit_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                const uint64_t t0 = bm_cpu_now_ns();
                [cb commit];

                bm_status cst = bm_cpu_seq_ctc_loss_grad_f32_range(
                    desc, (const float *)logits.contents,
                    in_lens != nil ? (const uint32_t *)in_lens.contents : NULL,
                    desc->max_target_len > 0u
                        ? (const int32_t *)targets.contents
                        : NULL,
                    target_lens != nil ? (const uint32_t *)target_lens.contents
                                       : NULL,
                    cpu_loss_tmp,
                    dlogits != nil ? (float *)dlogits.contents : NULL, g,
                    desc->batch, 0u);
                const uint64_t t_cpu_end = bm_cpu_now_ns();
                const int gpu_early =
                    (!cal_wait && eng->event.signaledValue >= sig) ? 1 : 0;

                bm_status gst = BM_OK;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        *gpu_ns_out =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(eng, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_gpu_end = bm_cpu_now_ns();

                if (gst == BM_OK && cst == BM_OK) {
                    memcpy((float *)loss.contents + g, cpu_loss_tmp,
                           c_cnt * sizeof(float));
                    const double g_work =
                        total_work * ((double)g / (double)desc->batch);
                    const double c_work = total_work - g_work;
                    hetero_record(eng, SEQ_OP_CTC, key, g_work, c_work,
                                  t_commit_up, cb, t_cpu_end - t0,
                                  t_gpu_end - t0, cal_wait, gpu_early);
                }
                free(cpu_loss_tmp);
                pthread_mutex_unlock(&eng->lock);
                return gst != BM_OK ? gst : cst;
            }
        }

        // Pure GPU execution (covers BM_SEQ_GPU, BM_SEQ_AUTO private/small, and unsplittable HETERO).
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_ctc_range(eng->cache, eng->dev, cb, eng->sync_scratch, desc,
                              logits, 0u, in_lens, 0u, targets, 0u, target_lens,
                              0u, loss, 0u, dlogits, 0u, 0u, desc->batch);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_seq_soft_dtw_f32(bm_gpu_seq *eng,
                                  const bm_seq_soft_dtw_desc *desc, void *x_buf,
                                  void *x_lens_buf, void *y_buf,
                                  void *y_lens_buf, void *dist_buf,
                                  void *dx_buf, void *dy_buf,
                                  double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || x_buf == NULL || y_buf == NULL || dist_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_seq_soft_dtw_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> x = (__bridge id<MTLBuffer>)x_buf;
        id<MTLBuffer> x_lens = (__bridge id<MTLBuffer>)x_lens_buf;
        id<MTLBuffer> y = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> y_lens = (__bridge id<MTLBuffer>)y_lens_buf;
        id<MTLBuffer> dist = (__bridge id<MTLBuffer>)dist_buf;
        id<MTLBuffer> dx = (__bridge id<MTLBuffer>)dx_buf;
        id<MTLBuffer> dy = (__bridge id<MTLBuffer>)dy_buf;

        const size_t x_bytes =
            (size_t)desc->batch * desc->len_x * desc->dim * sizeof(float);
        const size_t y_bytes =
            (size_t)desc->batch * desc->len_y * desc->dim * sizeof(float);
        const size_t len_bytes = (size_t)desc->batch * sizeof(uint32_t);
        const size_t d_bytes = (size_t)desc->batch * sizeof(float);

        if (!check_range(x, 0u, x_bytes, 4u) ||
            !check_range(y, 0u, y_bytes, 4u) ||
            !check_range(dist, 0u, d_bytes, 4u) ||
            (x_lens != nil && !check_range(x_lens, 0u, len_bytes, 4u)) ||
            (y_lens != nil && !check_range(y_lens, 0u, len_bytes, 4u)) ||
            (dx != nil && !check_range(dx, 0u, x_bytes, 4u)) ||
            (dy != nil && !check_range(dy, 0u, y_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(dist, 0u, d_bytes, x, 0u, x_bytes) ||
            bufs_overlap(dist, 0u, d_bytes, y, 0u, y_bytes) ||
            bufs_overlap(dist, 0u, d_bytes, x_lens, 0u, len_bytes) ||
            bufs_overlap(dist, 0u, d_bytes, y_lens, 0u, len_bytes) ||
            (dx != nil &&
             (bufs_overlap(dx, 0u, x_bytes, x, 0u, x_bytes) ||
              bufs_overlap(dx, 0u, x_bytes, y, 0u, y_bytes) ||
              bufs_overlap(dx, 0u, x_bytes, dist, 0u, d_bytes) ||
              bufs_overlap(dx, 0u, x_bytes, x_lens, 0u, len_bytes) ||
              bufs_overlap(dx, 0u, x_bytes, y_lens, 0u, len_bytes))) ||
            (dy != nil &&
             (bufs_overlap(dy, 0u, y_bytes, x, 0u, x_bytes) ||
              bufs_overlap(dy, 0u, y_bytes, y, 0u, y_bytes) ||
              bufs_overlap(dy, 0u, y_bytes, dist, 0u, d_bytes) ||
              bufs_overlap(dy, 0u, y_bytes, x_lens, 0u, len_bytes) ||
              bufs_overlap(dy, 0u, y_bytes, y_lens, 0u, len_bytes))) ||
            (dx != nil && dy != nil &&
             bufs_overlap(dx, 0u, x_bytes, dy, 0u, y_bytes))) {
            return BM_ERR_ARG;
        }

        const int any_priv =
            is_private_buf(x) || is_private_buf(x_lens) || is_private_buf(y) ||
            is_private_buf(y_lens) || is_private_buf(dist) ||
            is_private_buf(dx) || is_private_buf(dy);
        if ((eng->mode == BM_SEQ_CPU || eng->mode == BM_SEQ_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }

        if (x_lens != nil && !is_private_buf(x_lens)) {
            const uint32_t *xl = (const uint32_t *)x_lens.contents;
            for (uint32_t b = 0u; b < desc->batch; b++) {
                if (xl[b] == 0u || xl[b] > desc->len_x) {
                    return BM_ERR_RANGE;
                }
            }
        }
        if (y_lens != nil && !is_private_buf(y_lens)) {
            const uint32_t *yl = (const uint32_t *)y_lens.contents;
            for (uint32_t b = 0u; b < desc->batch; b++) {
                if (yl[b] == 0u || yl[b] > desc->len_y) {
                    return BM_ERR_RANGE;
                }
            }
        }

        bm_seq_mode eff = eng->mode;
        if (eff == BM_SEQ_AUTO) {
            if (any_priv) {
                eff = BM_SEQ_GPU;
            } else {
                const uint64_t cells =
                    (uint64_t)desc->batch * desc->len_x * desc->len_y;
                const uint64_t work = cells * desc->dim;
                if (work <= 1500000ull ||
                    (desc->batch <= 8u && cells <= 524288ull)) {
                    eff = BM_SEQ_CPU;
                } else {
                    eff = (desc->batch >= 16u && cells >= 262144ull)
                              ? BM_SEQ_HETERO
                              : BM_SEQ_GPU;
                }
            }
        }

        if (eff == BM_SEQ_CPU) {
            return bm_cpu_seq_soft_dtw_f32(
                desc, (const float *)x.contents,
                x_lens != nil ? (const uint32_t *)x_lens.contents : NULL,
                (const float *)y.contents,
                y_lens != nil ? (const uint32_t *)y_lens.contents : NULL,
                (float *)dist.contents,
                dx != nil ? (float *)dx.contents : NULL,
                dy != nil ? (float *)dy.contents : NULL, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_SEQ_HETERO) {
            const uint32_t flags = (dx != nil ? 1u : 0u) |
                                   (dy != nil ? 2u : 0u) |
                                   (desc->gamma == 0.0f ? 4u : 0u);
            const uint64_t key =
                shape_key_5(desc->batch, desc->len_x, desc->len_y, desc->dim,
                            flags);
            const double total_work =
                (double)desc->batch * (double)desc->len_x * (double)desc->len_y *
                (double)(desc->dim + 8u);
            const double frac =
                hetero_choose_frac(eng, SEQ_OP_SDTW, key, total_work, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_seq_soft_dtw_f32(
                    desc, (const float *)x.contents,
                    x_lens != nil ? (const uint32_t *)x_lens.contents : NULL,
                    (const float *)y.contents,
                    y_lens != nil ? (const uint32_t *)y_lens.contents : NULL,
                    (float *)dist.contents,
                    dx != nil ? (float *)dx.contents : NULL,
                    dy != nil ? (float *)dy.contents : NULL, 0u);
            }
            uint64_t step = 1ull;
            if (dx != nil) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)desc->len_x *
                                                        desc->dim *
                                                        sizeof(float)));
            }
            if (dy != nil) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)desc->len_y *
                                                        desc->dim *
                                                        sizeof(float)));
            }
            seq_batch_split sp = plan_batch_split(desc->batch, step, frac);
            if (sp.can_split) {
                const uint32_t g = sp.gpu_count;
                const uint32_t c_cnt = desc->batch - g;
                float *cpu_dist_tmp = (float *)malloc(c_cnt * sizeof(float));
                if (cpu_dist_tmp == NULL) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    free(cpu_dist_tmp);
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                st = encode_sdtw_range(eng->cache, eng->dev, cb,
                                       eng->sync_scratch, desc, x, 0u, x_lens,
                                       0u, y, 0u, y_lens, 0u, dist, 0u, dx, 0u,
                                       dy, 0u, 0u, g);
                if (st != BM_OK) {
                    free(cpu_dist_tmp);
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(eng, SEQ_OP_SDTW, key) ||
                    (gpu_ns_out != NULL);
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++eng->signal;
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                const uint64_t t_commit_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                const uint64_t t0 = bm_cpu_now_ns();
                [cb commit];

                bm_status cst = bm_cpu_seq_soft_dtw_f32_range(
                    desc, (const float *)x.contents,
                    x_lens != nil ? (const uint32_t *)x_lens.contents : NULL,
                    (const float *)y.contents,
                    y_lens != nil ? (const uint32_t *)y_lens.contents : NULL,
                    cpu_dist_tmp, dx != nil ? (float *)dx.contents : NULL,
                    dy != nil ? (float *)dy.contents : NULL, g, desc->batch, 0u);
                const uint64_t t_cpu_end = bm_cpu_now_ns();
                const int gpu_early =
                    (!cal_wait && eng->event.signaledValue >= sig) ? 1 : 0;

                bm_status gst = BM_OK;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        *gpu_ns_out =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(eng, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_gpu_end = bm_cpu_now_ns();

                if (gst == BM_OK && cst == BM_OK) {
                    memcpy((float *)dist.contents + g, cpu_dist_tmp,
                           c_cnt * sizeof(float));
                    const double g_work =
                        total_work * ((double)g / (double)desc->batch);
                    const double c_work = total_work - g_work;
                    hetero_record(eng, SEQ_OP_SDTW, key, g_work, c_work,
                                  t_commit_up, cb, t_cpu_end - t0,
                                  t_gpu_end - t0, cal_wait, gpu_early);
                }
                free(cpu_dist_tmp);
                pthread_mutex_unlock(&eng->lock);
                return gst != BM_OK ? gst : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_sdtw_range(eng->cache, eng->dev, cb, eng->sync_scratch,
                               desc, x, 0u, x_lens, 0u, y, 0u, y_lens, 0u, dist,
                               0u, dx, 0u, dy, 0u, 0u, desc->batch);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_seq_viterbi_f32(bm_gpu_seq *eng, const bm_seq_crf_desc *desc,
                                 void *emit_buf, void *trans_buf,
                                 void *start_trans_buf, void *end_trans_buf,
                                 void *seq_lens_buf, void *path_buf,
                                 void *best_score_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || emit_buf == NULL || trans_buf == NULL ||
        path_buf == NULL || best_score_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_seq_crf_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> emit = (__bridge id<MTLBuffer>)emit_buf;
        id<MTLBuffer> trans = (__bridge id<MTLBuffer>)trans_buf;
        id<MTLBuffer> start_tr = (__bridge id<MTLBuffer>)start_trans_buf;
        id<MTLBuffer> end_tr = (__bridge id<MTLBuffer>)end_trans_buf;
        id<MTLBuffer> seq_lens = (__bridge id<MTLBuffer>)seq_lens_buf;
        id<MTLBuffer> path = (__bridge id<MTLBuffer>)path_buf;
        id<MTLBuffer> best_sc = (__bridge id<MTLBuffer>)best_score_buf;

        const size_t e_bytes = (size_t)desc->batch * desc->max_time *
                               desc->num_states * sizeof(float);
        const size_t a_bytes =
            (size_t)desc->num_states * desc->num_states * sizeof(float);
        const size_t k_bytes = (size_t)desc->num_states * sizeof(float);
        const size_t l_bytes = (size_t)desc->batch * sizeof(uint32_t);
        const size_t p_bytes =
            (size_t)desc->batch * desc->max_time * sizeof(int32_t);
        const size_t s_bytes = (size_t)desc->batch * sizeof(float);

        if (!check_range(emit, 0u, e_bytes, 4u) ||
            !check_range(trans, 0u, a_bytes, 4u) ||
            !check_range(path, 0u, p_bytes, 4u) ||
            !check_range(best_sc, 0u, s_bytes, 4u) ||
            (start_tr != nil && !check_range(start_tr, 0u, k_bytes, 4u)) ||
            (end_tr != nil && !check_range(end_tr, 0u, k_bytes, 4u)) ||
            (seq_lens != nil && !check_range(seq_lens, 0u, l_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(path, 0u, p_bytes, emit, 0u, e_bytes) ||
            bufs_overlap(path, 0u, p_bytes, trans, 0u, a_bytes) ||
            bufs_overlap(path, 0u, p_bytes, start_tr, 0u, k_bytes) ||
            bufs_overlap(path, 0u, p_bytes, end_tr, 0u, k_bytes) ||
            bufs_overlap(path, 0u, p_bytes, seq_lens, 0u, l_bytes) ||
            bufs_overlap(path, 0u, p_bytes, best_sc, 0u, s_bytes) ||
            bufs_overlap(best_sc, 0u, s_bytes, emit, 0u, e_bytes) ||
            bufs_overlap(best_sc, 0u, s_bytes, trans, 0u, a_bytes) ||
            bufs_overlap(best_sc, 0u, s_bytes, start_tr, 0u, k_bytes) ||
            bufs_overlap(best_sc, 0u, s_bytes, end_tr, 0u, k_bytes) ||
            bufs_overlap(best_sc, 0u, s_bytes, seq_lens, 0u, l_bytes)) {
            return BM_ERR_ARG;
        }

        const int any_priv =
            is_private_buf(emit) || is_private_buf(trans) ||
            is_private_buf(start_tr) || is_private_buf(end_tr) ||
            is_private_buf(seq_lens) || is_private_buf(path) ||
            is_private_buf(best_sc);
        if ((eng->mode == BM_SEQ_CPU || eng->mode == BM_SEQ_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (seq_lens != nil && !is_private_buf(seq_lens)) {
            const uint32_t *sl = (const uint32_t *)seq_lens.contents;
            for (uint32_t b = 0u; b < desc->batch; b++) {
                if (sl[b] == 0u || sl[b] > desc->max_time) {
                    return BM_ERR_RANGE;
                }
            }
        }

        bm_seq_mode eff = eng->mode;
        if (eff == BM_SEQ_AUTO) {
            if (any_priv) {
                eff = BM_SEQ_GPU;
            } else {
                const uint64_t work = (uint64_t)desc->batch * desc->max_time *
                                      desc->num_states * desc->num_states;
                if (seq_auto_cpu_first(desc->batch, work,
                                       (uint64_t)desc->batch * desc->num_states,
                                       32u, 1048576ull)) {
                    eff = BM_SEQ_CPU;
                } else {
                    eff = (desc->batch >= 16u && work >= 8388608ull)
                              ? BM_SEQ_HETERO
                              : BM_SEQ_GPU;
                }
            }
        }

        if (eff == BM_SEQ_CPU) {
            return bm_cpu_seq_viterbi_f32(
                desc, (const float *)emit.contents,
                (const float *)trans.contents,
                start_tr != nil ? (const float *)start_tr.contents : NULL,
                end_tr != nil ? (const float *)end_tr.contents : NULL,
                seq_lens != nil ? (const uint32_t *)seq_lens.contents : NULL,
                (int32_t *)path.contents, (float *)best_sc.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_SEQ_HETERO) {
            const uint64_t key =
                shape_key_5(desc->batch, desc->max_time, desc->num_states, 0u,
                            0u);
            const double total_work =
                (double)desc->batch * (double)desc->max_time *
                (double)desc->num_states * (double)desc->num_states;
            const double frac =
                hetero_choose_frac(eng, SEQ_OP_VITERBI, key, total_work, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_seq_viterbi_f32(
                    desc, (const float *)emit.contents,
                    (const float *)trans.contents,
                    start_tr != nil ? (const float *)start_tr.contents : NULL,
                    end_tr != nil ? (const float *)end_tr.contents : NULL,
                    seq_lens != nil ? (const uint32_t *)seq_lens.contents : NULL,
                    (int32_t *)path.contents, (float *)best_sc.contents, 0u);
            }
            const uint64_t step =
                cacheline_step_u64((uint64_t)desc->max_time * sizeof(int32_t));
            seq_batch_split sp = plan_batch_split(desc->batch, step, frac);
            if (sp.can_split) {
                const uint32_t g = sp.gpu_count;
                const uint32_t c_cnt = desc->batch - g;
                float *cpu_sc_tmp = (float *)malloc(c_cnt * sizeof(float));
                if (cpu_sc_tmp == NULL) {
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    free(cpu_sc_tmp);
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                st = encode_viterbi_range(eng->cache, eng->dev, cb,
                                          eng->sync_scratch, desc, emit, 0u,
                                          trans, 0u, start_tr, 0u, end_tr, 0u,
                                          seq_lens, 0u, path, 0u, best_sc, 0u,
                                          0u, g);
                if (st != BM_OK) {
                    free(cpu_sc_tmp);
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(eng, SEQ_OP_VITERBI, key) ||
                    (gpu_ns_out != NULL);
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++eng->signal;
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                const uint64_t t_commit_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                const uint64_t t0 = bm_cpu_now_ns();
                [cb commit];

                bm_status cst = bm_cpu_seq_viterbi_f32_range(
                    desc, (const float *)emit.contents,
                    (const float *)trans.contents,
                    start_tr != nil ? (const float *)start_tr.contents : NULL,
                    end_tr != nil ? (const float *)end_tr.contents : NULL,
                    seq_lens != nil ? (const uint32_t *)seq_lens.contents : NULL,
                    (int32_t *)path.contents, cpu_sc_tmp, g, desc->batch, 0u);
                const uint64_t t_cpu_end = bm_cpu_now_ns();
                const int gpu_early =
                    (!cal_wait && eng->event.signaledValue >= sig) ? 1 : 0;

                bm_status gst = BM_OK;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        *gpu_ns_out =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(eng, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_gpu_end = bm_cpu_now_ns();

                if (gst == BM_OK && cst == BM_OK) {
                    memcpy((float *)best_sc.contents + g, cpu_sc_tmp,
                           c_cnt * sizeof(float));
                    const double g_work =
                        total_work * ((double)g / (double)desc->batch);
                    const double c_work = total_work - g_work;
                    hetero_record(eng, SEQ_OP_VITERBI, key, g_work, c_work,
                                  t_commit_up, cb, t_cpu_end - t0,
                                  t_gpu_end - t0, cal_wait, gpu_early);
                }
                free(cpu_sc_tmp);
                pthread_mutex_unlock(&eng->lock);
                return gst != BM_OK ? gst : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_viterbi_range(eng->cache, eng->dev, cb, eng->sync_scratch,
                                  desc, emit, 0u, trans, 0u, start_tr, 0u,
                                  end_tr, 0u, seq_lens, 0u, path, 0u, best_sc,
                                  0u, 0u, desc->batch);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_seq_crf_f32(bm_gpu_seq *eng, const bm_seq_crf_desc *desc,
                             void *emit_buf, void *trans_buf,
                             void *start_trans_buf, void *end_trans_buf,
                             void *seq_lens_buf, void *log_z_buf,
                             void *node_marg_buf, void *trans_marg_buf,
                             double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || emit_buf == NULL || trans_buf == NULL ||
        log_z_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_seq_crf_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> emit = (__bridge id<MTLBuffer>)emit_buf;
        id<MTLBuffer> trans = (__bridge id<MTLBuffer>)trans_buf;
        id<MTLBuffer> start_tr = (__bridge id<MTLBuffer>)start_trans_buf;
        id<MTLBuffer> end_tr = (__bridge id<MTLBuffer>)end_trans_buf;
        id<MTLBuffer> seq_lens = (__bridge id<MTLBuffer>)seq_lens_buf;
        id<MTLBuffer> log_z = (__bridge id<MTLBuffer>)log_z_buf;
        id<MTLBuffer> node_marg = (__bridge id<MTLBuffer>)node_marg_buf;
        id<MTLBuffer> trans_marg = (__bridge id<MTLBuffer>)trans_marg_buf;

        const size_t e_bytes = (size_t)desc->batch * desc->max_time *
                               desc->num_states * sizeof(float);
        const size_t a_bytes =
            (size_t)desc->num_states * desc->num_states * sizeof(float);
        const size_t k_bytes = (size_t)desc->num_states * sizeof(float);
        const size_t l_bytes = (size_t)desc->batch * sizeof(uint32_t);
        const size_t z_bytes = (size_t)desc->batch * sizeof(float);

        if (!check_range(emit, 0u, e_bytes, 4u) ||
            !check_range(trans, 0u, a_bytes, 4u) ||
            !check_range(log_z, 0u, z_bytes, 4u) ||
            (start_tr != nil && !check_range(start_tr, 0u, k_bytes, 4u)) ||
            (end_tr != nil && !check_range(end_tr, 0u, k_bytes, 4u)) ||
            (seq_lens != nil && !check_range(seq_lens, 0u, l_bytes, 4u)) ||
            (node_marg != nil && !check_range(node_marg, 0u, e_bytes, 4u)) ||
            (trans_marg != nil && !check_range(trans_marg, 0u, a_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(log_z, 0u, z_bytes, emit, 0u, e_bytes) ||
            bufs_overlap(log_z, 0u, z_bytes, trans, 0u, a_bytes) ||
            bufs_overlap(log_z, 0u, z_bytes, start_tr, 0u, k_bytes) ||
            bufs_overlap(log_z, 0u, z_bytes, end_tr, 0u, k_bytes) ||
            bufs_overlap(log_z, 0u, z_bytes, seq_lens, 0u, l_bytes) ||
            (node_marg != nil &&
             (bufs_overlap(node_marg, 0u, e_bytes, emit, 0u, e_bytes) ||
              bufs_overlap(node_marg, 0u, e_bytes, trans, 0u, a_bytes) ||
              bufs_overlap(node_marg, 0u, e_bytes, start_tr, 0u, k_bytes) ||
              bufs_overlap(node_marg, 0u, e_bytes, end_tr, 0u, k_bytes) ||
              bufs_overlap(node_marg, 0u, e_bytes, seq_lens, 0u, l_bytes) ||
              bufs_overlap(node_marg, 0u, e_bytes, log_z, 0u, z_bytes))) ||
            (trans_marg != nil &&
             (bufs_overlap(trans_marg, 0u, a_bytes, emit, 0u, e_bytes) ||
              bufs_overlap(trans_marg, 0u, a_bytes, trans, 0u, a_bytes) ||
              bufs_overlap(trans_marg, 0u, a_bytes, start_tr, 0u, k_bytes) ||
              bufs_overlap(trans_marg, 0u, a_bytes, end_tr, 0u, k_bytes) ||
              bufs_overlap(trans_marg, 0u, a_bytes, seq_lens, 0u, l_bytes) ||
              bufs_overlap(trans_marg, 0u, a_bytes, log_z, 0u, z_bytes) ||
              (node_marg != nil &&
               bufs_overlap(trans_marg, 0u, a_bytes, node_marg, 0u,
                            e_bytes))))) {
            return BM_ERR_ARG;
        }

        const int any_priv =
            is_private_buf(emit) || is_private_buf(trans) ||
            is_private_buf(start_tr) || is_private_buf(end_tr) ||
            is_private_buf(seq_lens) || is_private_buf(log_z) ||
            is_private_buf(node_marg) || is_private_buf(trans_marg);
        if ((eng->mode == BM_SEQ_CPU || eng->mode == BM_SEQ_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (seq_lens != nil && !is_private_buf(seq_lens)) {
            const uint32_t *sl = (const uint32_t *)seq_lens.contents;
            for (uint32_t b = 0u; b < desc->batch; b++) {
                if (sl[b] == 0u || sl[b] > desc->max_time) {
                    return BM_ERR_RANGE;
                }
            }
        }

        bm_seq_mode eff = eng->mode;
        if (eff == BM_SEQ_AUTO) {
            if (any_priv) {
                eff = BM_SEQ_GPU;
            } else {
                const uint64_t work = (uint64_t)desc->batch * desc->max_time *
                                      desc->num_states * desc->num_states;
                const uint32_t cpu_max_batch =
                    (node_marg != nil || trans_marg != nil) ? 8u : 16u;
                if (seq_auto_cpu_first(desc->batch, work,
                                       (uint64_t)desc->batch * desc->num_states,
                                       cpu_max_batch, 1048576ull)) {
                    eff = BM_SEQ_CPU;
                } else {
                    eff = (desc->batch >= 16u && work >= 8388608ull)
                              ? BM_SEQ_HETERO
                              : BM_SEQ_GPU;
                }
            }
        }

        if (eff == BM_SEQ_CPU) {
            return bm_cpu_seq_crf_f32(
                desc, (const float *)emit.contents,
                (const float *)trans.contents,
                start_tr != nil ? (const float *)start_tr.contents : NULL,
                end_tr != nil ? (const float *)end_tr.contents : NULL,
                seq_lens != nil ? (const uint32_t *)seq_lens.contents : NULL,
                (float *)log_z.contents,
                node_marg != nil ? (float *)node_marg.contents : NULL,
                trans_marg != nil ? (float *)trans_marg.contents : NULL, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_SEQ_HETERO) {
            const uint32_t flags = (node_marg != nil ? 1u : 0u) |
                                   (trans_marg != nil ? 2u : 0u);
            const uint64_t key =
                shape_key_5(desc->batch, desc->max_time, desc->num_states,
                            flags, 0u);
            const double total_work =
                (double)desc->batch * (double)desc->max_time *
                (double)desc->num_states * (double)desc->num_states *
                (flags != 0u ? 2.0 : 1.0);
            const double frac =
                hetero_choose_frac(eng, SEQ_OP_CRF, key, total_work, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_seq_crf_f32(
                    desc, (const float *)emit.contents,
                    (const float *)trans.contents,
                    start_tr != nil ? (const float *)start_tr.contents : NULL,
                    end_tr != nil ? (const float *)end_tr.contents : NULL,
                    seq_lens != nil ? (const uint32_t *)seq_lens.contents : NULL,
                    (float *)log_z.contents,
                    node_marg != nil ? (float *)node_marg.contents : NULL,
                    trans_marg != nil ? (float *)trans_marg.contents : NULL,
                    0u);
            }
            const uint64_t step =
                node_marg != nil
                    ? cacheline_step_u64((uint64_t)desc->max_time *
                                         desc->num_states * sizeof(float))
                    : 1ull;
            seq_batch_split sp = plan_batch_split(desc->batch, step, frac);
            if (sp.can_split) {
                const uint32_t g = sp.gpu_count;
                const uint32_t c_cnt = desc->batch - g;
                const size_t kk = (size_t)desc->num_states * desc->num_states;
                float *cpu_lz_tmp = (float *)malloc(c_cnt * sizeof(float));
                double *cpu_tm_tmp =
                    trans_marg != nil ? (double *)malloc(kk * sizeof(double))
                                      : NULL;
                if (cpu_lz_tmp == NULL ||
                    (trans_marg != nil && cpu_tm_tmp == NULL)) {
                    free(cpu_lz_tmp);
                    free(cpu_tm_tmp);
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    free(cpu_lz_tmp);
                    free(cpu_tm_tmp);
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                st = encode_crf_range(eng->cache, eng->dev, cb,
                                      eng->sync_scratch, desc, emit, 0u, trans,
                                      0u, start_tr, 0u, end_tr, 0u, seq_lens,
                                      0u, log_z, 0u, node_marg, 0u, trans_marg,
                                      0u, 0u, g);
                if (st != BM_OK) {
                    free(cpu_lz_tmp);
                    free(cpu_tm_tmp);
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(eng, SEQ_OP_CRF, key) ||
                    (gpu_ns_out != NULL);
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++eng->signal;
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                const uint64_t t_commit_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                const uint64_t t0 = bm_cpu_now_ns();
                [cb commit];

                bm_status cst = bm_cpu_seq_crf_f32_range(
                    desc, (const float *)emit.contents,
                    (const float *)trans.contents,
                    start_tr != nil ? (const float *)start_tr.contents : NULL,
                    end_tr != nil ? (const float *)end_tr.contents : NULL,
                    seq_lens != nil ? (const uint32_t *)seq_lens.contents : NULL,
                    cpu_lz_tmp,
                    node_marg != nil ? (float *)node_marg.contents : NULL,
                    cpu_tm_tmp, g, desc->batch, 0u);
                const uint64_t t_cpu_end = bm_cpu_now_ns();
                const int gpu_early =
                    (!cal_wait && eng->event.signaledValue >= sig) ? 1 : 0;

                bm_status gst = BM_OK;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        *gpu_ns_out =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(eng, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_gpu_end = bm_cpu_now_ns();

                if (gst == BM_OK && cst == BM_OK) {
                    memcpy((float *)log_z.contents + g, cpu_lz_tmp,
                           c_cnt * sizeof(float));
                    if (trans_marg != nil) {
                        float *tm_out = (float *)trans_marg.contents;
                        for (size_t q = 0u; q < kk; q++) {
                            tm_out[q] = (float)((double)tm_out[q] +
                                                cpu_tm_tmp[q]);
                        }
                    }
                    const double g_work =
                        total_work * ((double)g / (double)desc->batch);
                    const double c_work = total_work - g_work;
                    hetero_record(eng, SEQ_OP_CRF, key, g_work, c_work,
                                  t_commit_up, cb, t_cpu_end - t0,
                                  t_gpu_end - t0, cal_wait, gpu_early);
                }
                free(cpu_lz_tmp);
                free(cpu_tm_tmp);
                pthread_mutex_unlock(&eng->lock);
                return gst != BM_OK ? gst : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_crf_range(eng->cache, eng->dev, cb, eng->sync_scratch, desc,
                              emit, 0u, trans, 0u, start_tr, 0u, end_tr, 0u,
                              seq_lens, 0u, log_z, 0u, node_marg, 0u,
                              trans_marg, 0u, 0u, desc->batch);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}

bm_status bm_gpu_seq_ctc_beam_search_f32(bm_gpu_seq *eng,
                                         const bm_seq_ctc_beam_desc *desc,
                                         void *logits_buf, void *in_lens_buf,
                                         void *out_tokens_buf,
                                         void *out_lens_buf,
                                         void *out_scores_buf,
                                         double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    if (eng == NULL || logits_buf == NULL || out_tokens_buf == NULL ||
        out_lens_buf == NULL || out_scores_buf == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_seq_ctc_beam_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    @autoreleasepool {
        id<MTLBuffer> logits = (__bridge id<MTLBuffer>)logits_buf;
        id<MTLBuffer> in_lens = (__bridge id<MTLBuffer>)in_lens_buf;
        id<MTLBuffer> out_tokens = (__bridge id<MTLBuffer>)out_tokens_buf;
        id<MTLBuffer> out_lens = (__bridge id<MTLBuffer>)out_lens_buf;
        id<MTLBuffer> out_scores = (__bridge id<MTLBuffer>)out_scores_buf;

        const size_t log_bytes = (size_t)desc->batch * desc->max_time *
                                 desc->vocab_size * sizeof(float);
        const size_t il_bytes = (size_t)desc->batch * sizeof(uint32_t);
        const size_t tok_bytes = (size_t)desc->batch * desc->top_k *
                                 desc->max_out_len * sizeof(int32_t);
        const size_t ol_bytes =
            (size_t)desc->batch * desc->top_k * sizeof(uint32_t);
        const size_t os_bytes =
            (size_t)desc->batch * desc->top_k * sizeof(float);

        if (!check_range(logits, 0u, log_bytes, 4u) ||
            !check_range(out_tokens, 0u, tok_bytes, 4u) ||
            !check_range(out_lens, 0u, ol_bytes, 4u) ||
            !check_range(out_scores, 0u, os_bytes, 4u) ||
            (in_lens != nil && !check_range(in_lens, 0u, il_bytes, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(out_tokens, 0u, tok_bytes, logits, 0u, log_bytes) ||
            bufs_overlap(out_tokens, 0u, tok_bytes, in_lens, 0u, il_bytes) ||
            bufs_overlap(out_tokens, 0u, tok_bytes, out_lens, 0u, ol_bytes) ||
            bufs_overlap(out_tokens, 0u, tok_bytes, out_scores, 0u, os_bytes) ||
            bufs_overlap(out_lens, 0u, ol_bytes, logits, 0u, log_bytes) ||
            bufs_overlap(out_lens, 0u, ol_bytes, in_lens, 0u, il_bytes) ||
            bufs_overlap(out_lens, 0u, ol_bytes, out_scores, 0u, os_bytes) ||
            bufs_overlap(out_scores, 0u, os_bytes, logits, 0u, log_bytes) ||
            bufs_overlap(out_scores, 0u, os_bytes, in_lens, 0u, il_bytes)) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(logits) ||
                             is_private_buf(in_lens) ||
                             is_private_buf(out_tokens) ||
                             is_private_buf(out_lens) ||
                             is_private_buf(out_scores);
        if ((eng->mode == BM_SEQ_CPU || eng->mode == BM_SEQ_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }
        if (in_lens != nil && !is_private_buf(in_lens)) {
            const uint32_t *il = (const uint32_t *)in_lens.contents;
            for (uint32_t b = 0u; b < desc->batch; b++) {
                if (il[b] > desc->max_time) {
                    return BM_ERR_RANGE;
                }
            }
        }

        bm_seq_mode eff = eng->mode;
        if (eff == BM_SEQ_AUTO) {
            if (any_priv) {
                eff = BM_SEQ_GPU;
            } else {
                const uint64_t work = (uint64_t)desc->batch * desc->max_time *
                                      desc->vocab_size;
                eff = (desc->batch >= 16u && work >= 1048576ull)
                          ? BM_SEQ_HETERO
                          : BM_SEQ_GPU;
            }
        }

        if (eff == BM_SEQ_CPU) {
            return bm_cpu_seq_ctc_beam_search_f32(
                desc, (const float *)logits.contents,
                in_lens != nil ? (const uint32_t *)in_lens.contents : NULL,
                (int32_t *)out_tokens.contents, (uint32_t *)out_lens.contents,
                (float *)out_scores.contents, 0u);
        }

        pthread_mutex_lock(&eng->lock);
        if (eff == BM_SEQ_HETERO) {
            const uint64_t key =
                shape_key_5(desc->batch, desc->max_time, desc->vocab_size,
                            desc->beam_width,
                            (desc->top_k << 1) |
                                (desc->input_is_log_probs ? 1u : 0u));
            const double total_work =
                (double)desc->batch * (double)desc->max_time *
                (double)(desc->vocab_size +
                         desc->beam_width * bm_seq_ctc_beam_eff_m_nb(desc));
            const double frac =
                hetero_choose_frac(eng, SEQ_OP_BEAM, key, total_work, 0.72);
            if (frac <= 0.0) {
                pthread_mutex_unlock(&eng->lock);
                return bm_cpu_seq_ctc_beam_search_f32(
                    desc, (const float *)logits.contents,
                    in_lens != nil ? (const uint32_t *)in_lens.contents : NULL,
                    (int32_t *)out_tokens.contents,
                    (uint32_t *)out_lens.contents, (float *)out_scores.contents,
                    0u);
            }
            const uint64_t step = cacheline_step_u64(
                (uint64_t)desc->top_k * desc->max_out_len * sizeof(int32_t));
            seq_batch_split sp = plan_batch_split(desc->batch, step, frac);
            if (sp.can_split) {
                const uint32_t g = sp.gpu_count;
                const uint32_t c_cnt = desc->batch - g;
                const size_t ck = (size_t)c_cnt * desc->top_k;
                uint32_t *cpu_ol_tmp = (uint32_t *)malloc(ck * sizeof(uint32_t));
                float *cpu_os_tmp = (float *)malloc(ck * sizeof(float));
                if (cpu_ol_tmp == NULL || cpu_os_tmp == NULL) {
                    free(cpu_ol_tmp);
                    free(cpu_os_tmp);
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_MEMORY;
                }
                id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
                if (cb == nil) {
                    free(cpu_ol_tmp);
                    free(cpu_os_tmp);
                    pthread_mutex_unlock(&eng->lock);
                    return BM_ERR_METAL;
                }
                st = encode_beam_range(eng->cache, eng->dev, cb,
                                       eng->sync_scratch, desc, logits, 0u,
                                       in_lens, 0u, out_tokens, 0u, out_lens,
                                       0u, out_scores, 0u, 0u, g);
                if (st != BM_OK) {
                    free(cpu_ol_tmp);
                    free(cpu_os_tmp);
                    pthread_mutex_unlock(&eng->lock);
                    return st;
                }
                const int cal_wait =
                    want_hetero_cal_wait(eng, SEQ_OP_BEAM, key) ||
                    (gpu_ns_out != NULL);
                uint64_t sig = 0ull;
                if (!cal_wait) {
                    sig = ++eng->signal;
                    [cb encodeSignalEvent:eng->event value:sig];
                }
                const uint64_t t_commit_up =
                    host_sec_ns([NSProcessInfo processInfo].systemUptime);
                const uint64_t t0 = bm_cpu_now_ns();
                [cb commit];

                bm_status cst = bm_cpu_seq_ctc_beam_search_f32_range(
                    desc, (const float *)logits.contents,
                    in_lens != nil ? (const uint32_t *)in_lens.contents : NULL,
                    (int32_t *)out_tokens.contents, cpu_ol_tmp, cpu_os_tmp, g,
                    desc->batch, 0u);
                const uint64_t t_cpu_end = bm_cpu_now_ns();
                const int gpu_early =
                    (!cal_wait && eng->event.signaledValue >= sig) ? 1 : 0;

                bm_status gst = BM_OK;
                if (cal_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (gpu_ns_out != NULL) {
                        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
                        *gpu_ns_out =
                            (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
                    }
                } else {
                    gst = wait_event_spin(eng, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t t_gpu_end = bm_cpu_now_ns();

                if (gst == BM_OK && cst == BM_OK) {
                    memcpy((uint32_t *)out_lens.contents +
                               (size_t)g * desc->top_k,
                           cpu_ol_tmp, ck * sizeof(uint32_t));
                    memcpy((float *)out_scores.contents +
                               (size_t)g * desc->top_k,
                           cpu_os_tmp, ck * sizeof(float));
                    const double g_work =
                        total_work * ((double)g / (double)desc->batch);
                    const double c_work = total_work - g_work;
                    hetero_record(eng, SEQ_OP_BEAM, key, g_work, c_work,
                                  t_commit_up, cb, t_cpu_end - t0,
                                  t_gpu_end - t0, cal_wait, gpu_early);
                }
                free(cpu_ol_tmp);
                free(cpu_os_tmp);
                pthread_mutex_unlock(&eng->lock);
                return gst != BM_OK ? gst : cst;
            }
        }

        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_beam_range(eng->cache, eng->dev, cb, eng->sync_scratch,
                               desc, logits, 0u, in_lens, 0u, out_tokens, 0u,
                               out_lens, 0u, out_scores, 0u, 0u, desc->batch);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, 0, gpu_ns_out);
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
}
