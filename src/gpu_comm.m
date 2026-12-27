// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/comm.h>
#include <baremetal/timing.h>

// Hidden CPU range-slice workers from src/cpu_comm.c for BM_COMM_HETERO.
__attribute__((visibility("hidden"))) bm_status bm_cpu_comm_ofdm_rx_range(
    const float *rx_time, const float *pilot_ref, float *eq_out,
    float *h_est_out, const bm_comm_ofdm_params *params, uint32_t s_start,
    uint32_t s_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_comm_qam_demap_range(
    const float *rx_syms, const float *n0_vec, float *llr_out,
    const bm_comm_qam_params *params, uint32_t s_start, uint32_t s_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_comm_mimo_detect_range(
    const float *H, const float *y, const float *noise_vec, float *x_out,
    float *sinr_out, const bm_comm_mimo_params *params, uint32_t s_start,
    uint32_t s_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_comm_ldpc_decode_range(
    const bm_comm_ldpc_graph *graph, const float *llr_in, float *llr_out,
    uint8_t *bits_out, uint32_t *iters_out, uint8_t *converged_out,
    const bm_comm_ldpc_params *params, uint32_t b_start, uint32_t b_end,
    uint32_t *total_iters_out, uint32_t *converged_cnt_out);

__attribute__((visibility("hidden"))) bm_status bm_cpu_comm_polar_decode_range(
    const float *llr_in, const uint8_t *frozen_mask, uint8_t *u_hat_out,
    float *pm_out, uint8_t *crc_pass_out, const bm_comm_polar_params *params,
    uint32_t b_start, uint32_t b_end, uint32_t *crc_pass_cnt_out);

#define COMM_TWO_PI 6.28318530717958647692528676655900576
#define COMM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define COMM_HETERO_CAL_CALLS 4u
#define COMM_HETERO_RATE_WEIGHT 0.5
#define COMM_HETERO_SNAP_RATIO 1.15
#define COMM_HETERO_OH_CAP_NS 80000ull
#define COMM_HETERO_HYSTERESIS 0.02
#define COMM_HETERO_MIN_FRAC 0.08
#define COMM_HETERO_MAX_FRAC 0.96
#define COMM_AUTO_GPU_MIN_WORK 32768ull
#define COMM_DEFAULT_ALPHA 0.75f
#define COMM_DEFAULT_LLR_CLIP 64.0f

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_comm_mode m)
{
    return m >= BM_COMM_AUTO && m <= BM_COMM_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (off % align) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) return 0;
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static bm_status check_m_x_n_overlaps(id<MTLBuffer> __strong *outs,
                                      const size_t *o_offs,
                                      const size_t *o_lens, int n_outs,
                                      id<MTLBuffer> __strong *ins,
                                      const size_t *i_offs,
                                      const size_t *i_lens, int n_ins)
{
    for (int i = 0; i < n_outs; i++) {
        if (outs[i] == nil || o_lens[i] == 0u) continue;
        for (int j = i + 1; j < n_outs; j++) {
            if (outs[j] == nil || o_lens[j] == 0u) continue;
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], outs[j], o_offs[j],
                             o_lens[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < n_ins; k++) {
            if (ins[k] == nil || i_lens[k] == 0u) continue;
            if (bufs_overlap(outs[i], o_offs[i], o_lens[i], ins[k], i_offs[k],
                             i_lens[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

static inline int check_tg_fit(id<MTLComputePipelineState> pso, uint32_t tg)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= tg;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t cacheline_step_u64(uint64_t stride_bytes)
{
    uint64_t g = gcd_u64(stride_bytes & 127ull, 128ull);
    return g > 0ull ? (128ull / g) : 128ull;
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return a > b ? a : b;
    return (a / gcd_u64(a, b)) * b;
}

static inline uint64_t mix64(uint64_t h, uint64_t v)
{
    h ^= v * 0x9E3779B97F4A7C15ull;
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
    return h ^ (h >> 31);
}

static inline uint64_t shape_key_comm(const uint64_t *vals, int count)
{
    uint64_t h = 0xD6E8FEB86659FD93ull;
    for (int i = 0; i < count; i++) h = mix64(h, vals[i]);
    return h == 0ull ? 1ull : h;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline uint64_t f64_to_u64_nearest(double v)
{
    if (!isfinite(v) || v <= 0.0) return 0ull;
    return (uint64_t)(v + 0.5);
}

// ---------------------------------------------------------------------------
// Host / MSL Layout-Matched Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_comm_ofdm_p {
    uint32_t s_start;
    uint32_t s_count;
    uint32_t n_fft;
    uint32_t cp_len;
    uint32_t pilot_spacing;
    uint32_t pilot_offset;
    uint32_t n_pilots;
    uint32_t interp;
    uint32_t kw;
    uint32_t raw_fft;
    uint32_t per_sym_pilot;
    uint32_t has_h_out;
    float noise_var;
    float inv_2bw2;
    float reg_w;
    float inv_sqrt_n;
} gpu_comm_ofdm_p;

typedef struct gpu_comm_qam_p {
    uint32_t s_start;
    uint32_t s_count;
    uint32_t bps;
    uint32_t m_half;
    uint32_t k_pam;
    uint32_t maxlog;
    uint32_t has_n0_vec;
    float inv_n0;
    float scale;
    float pad0;
    float pad1;
    float pad2;
} gpu_comm_qam_p;

typedef struct gpu_comm_mimo_p {
    uint32_t s_start;
    uint32_t s_count;
    uint32_t n_rx;
    uint32_t n_tx;
    uint32_t n_sym;
    uint32_t method;
    uint32_t unbiased;
    uint32_t has_sinr;
    uint32_t has_nv_vec;
    uint32_t sic_bits;
    float noise_var;
    float qscale;
} gpu_comm_mimo_p;

typedef struct gpu_comm_ldpc_p {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t mb;
    uint32_t nb;
    uint32_t z;
    uint32_t n_edges;
    uint32_t max_iters;
    uint32_t is_oms;
    uint32_t early_exit;
    uint32_t has_llr_out;
    uint32_t has_bits_out;
    uint32_t has_iters_out;
    uint32_t has_conv_out;
    uint32_t cnu_in_tg;
    float alpha;
    float beta;
    float llr_clip;
    float pad0;
} gpu_comm_ldpc_p;

typedef struct gpu_comm_polar_p {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t n_bits;
    uint32_t n_log;
    uint32_t list_size;
    uint32_t exact_f;
    uint32_t crc_kind;
    uint32_t has_pm_out;
    uint32_t has_crc_out;
    uint32_t top_in_priv;
    uint32_t pad0;
    uint32_t pad1;
} gpu_comm_polar_p;

typedef struct gpu_comm_sum_p {
    uint32_t count;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_comm_sum_p;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Source (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *comm_metal_source_part1(void)
{
    return @
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define COMM_MAX_FFT    4096u\n"
        "#define COMM_CHOL_EPS   1.0e-24f\n"
        "#define COMM_LOG2E      1.4426950408889634f\n"
        "#define COMM_LN2        0.6931471805599453f\n"
        "#define COMM_CRC11_POLY 0x621u\n"
        "#define COMM_CRC24_POLY 0xB2B117u\n"
        "\n"
        "struct OfdmP {\n"
        "    uint s_start; uint s_count; uint n_fft; uint cp_len;\n"
        "    uint pilot_spacing; uint pilot_offset; uint n_pilots; uint interp;\n"
        "    uint kw; uint raw_fft; uint per_sym_pilot; uint has_h_out;\n"
        "    float noise_var; float inv_2bw2; float reg_w; float inv_sqrt_n;\n"
        "};\n"
        "struct QamP {\n"
        "    uint s_start; uint s_count; uint bps; uint m_half;\n"
        "    uint k_pam; uint maxlog; uint has_n0_vec; float inv_n0;\n"
        "    float scale; float pad0; float pad1; float pad2;\n"
        "};\n"
        "struct MimoP {\n"
        "    uint s_start; uint s_count; uint n_rx; uint n_tx;\n"
        "    uint n_sym; uint method; uint unbiased; uint has_sinr;\n"
        "    uint has_nv_vec; uint sic_bits; float noise_var; float qscale;\n"
        "};\n"
        "struct LdpcP {\n"
        "    uint b_start; uint b_count; uint mb; uint nb;\n"
        "    uint z; uint n_edges; uint max_iters; uint is_oms;\n"
        "    uint early_exit; uint has_llr_out; uint has_bits_out; uint has_iters_out;\n"
        "    uint has_conv_out; uint cnu_in_tg; float alpha; float beta;\n"
        "    float llr_clip; float pad0;\n"
        "};\n"
        "struct PolarP {\n"
        "    uint b_start; uint b_count; uint n_bits; uint n_log;\n"
        "    uint list_size; uint exact_f; uint crc_kind; uint has_pm_out;\n"
        "    uint has_crc_out; uint top_in_priv; uint pad0; uint pad1;\n"
        "};\n"
        "struct SumP {\n"
        "    uint count; uint pad0; uint pad1; uint pad2;\n"
        "};\n"
        "\n"
        "static inline float2 df_two_sum(float2 a, float2 b) {\n"
        "    float s = a.x + b.x;\n"
        "    float v = s - a.x;\n"
        "    float e = (a.x - (s - v)) + (b.x - v) + a.y + b.y;\n"
        "    float hi = s + e;\n"
        "    return float2(hi, e - (hi - s));\n"
        "}\n"
        "static inline float2 df_from_u32(uint v) {\n"
        "    return df_two_sum(float2(float(v & 0xffff0000u), 0.0f),\n"
        "                      float2(float(v & 0x0000ffffu), 0.0f));\n"
        "}\n"
        "static inline void record_err(device atomic_uint *err_buf, uint code) {\n"
        "    uint cur = atomic_load_explicit(err_buf, memory_order_relaxed);\n"
        "    while (cur != 1u && (code == 1u || cur == 0u)) {\n"
        "        uint nxt = (code == 1u || cur == 1u) ? 1u : code;\n"
        "        if (nxt == cur) break;\n"
        "        if (atomic_compare_exchange_weak_explicit(err_buf, &cur, nxt,\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "static inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline float2 cmul_conj_a(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, a.y * b.y), fma(a.x, b.y, -a.y * b.x));\n"
        "}\n"
        "static inline float2 cmul_conj_b(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, a.y * b.y), fma(a.y, b.x, -a.x * b.y));\n"
        "}\n"
        "static inline float2 ld_c32(device const float *buf, ulong idx) {\n"
        "    ulong o = idx << 1ul;\n"
        "    return float2(buf[o], buf[o + 1ul]);\n"
        "}\n"
        "static inline void st_c32(device float *buf, ulong idx, float2 v) {\n"
        "    ulong o = idx << 1ul;\n"
        "    buf[o] = v.x; buf[o + 1ul] = v.y;\n"
        "}\n"
        "static inline uint swz16(uint i) {\n"
        "    return i ^ (((i >> 4) ^ (i >> 8)) & 15u);\n"
        "}\n"
        "static inline void radix4_b(thread float2 &x0, thread float2 &x1,\n"
        "                            thread float2 &x2, thread float2 &x3) {\n"
        "    float2 a0 = x0 + x2, a1 = x0 - x2;\n"
        "    float2 a2 = x1 + x3, a3 = x1 - x3;\n"
        "    x0 = a0 + a2;\n"
        "    x2 = a0 - a2;\n"
        "    x1 = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "    x3 = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "}\n"
        "static inline void tg_fft_fwd(threadgroup float2 *sm, uint N, uint tid,\n"
        "                              uint tg_sz, device const float2 *tw) {\n"
        "    const uint tw_base = COMM_MAX_FFT / N;\n"
        "    const uint tw_mask = COMM_MAX_FFT - 1u;\n"
        "    const uint q = N >> 2u;\n"
        "    uint m = 1u;\n"
        "    uint shift = 0u;\n"
        "    while ((m << 2u) <= N) {\n"
        "        uint step = (q >> shift) * tw_base;\n"
        "        float2 x0 = float2(0.0f), x1 = float2(0.0f);\n"
        "        float2 x2 = float2(0.0f), x3 = float2(0.0f);\n"
        "        uint ob = 0u;\n"
        "        if (tid < q) {\n"
        "            uint j = tid >> shift;\n"
        "            uint k = tid & (m - 1u);\n"
        "            x0 = sm[swz16(tid)];\n"
        "            x1 = sm[swz16(tid + q)];\n"
        "            x2 = sm[swz16(tid + (q << 1u))];\n"
        "            x3 = sm[swz16(tid + 3u * q)];\n"
        "            if (m > 1u) {\n"
        "                uint i1 = (k * step) & tw_mask;\n"
        "                x1 = cmul(x1, tw[i1]);\n"
        "                x2 = cmul(x2, tw[(i1 << 1u) & tw_mask]);\n"
        "                x3 = cmul(x3, tw[(3u * i1) & tw_mask]);\n"
        "            }\n"
        "            radix4_b(x0, x1, x2, x3);\n"
        "            ob = (j << (shift + 2u)) + k;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < q) {\n"
        "            sm[swz16(ob)]             = x0;\n"
        "            sm[swz16(ob + m)]         = x1;\n"
        "            sm[swz16(ob + (m << 1u))] = x2;\n"
        "            sm[swz16(ob + 3u * m)]    = x3;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        m <<= 2u;\n"
        "        shift += 2u;\n"
        "    }\n"
        "    if (m < N) {\n"
        "        const uint half_n = N >> 1u;\n"
        "        float2 a0 = float2(0.0f), a1 = float2(0.0f);\n"
        "        float2 b0 = float2(0.0f), b1 = float2(0.0f);\n"
        "        uint k0 = tid, k1 = tid + tg_sz;\n"
        "        if (k0 < half_n) {\n"
        "            float2 u = sm[swz16(k0)];\n"
        "            float2 v = cmul(sm[swz16(k0 + half_n)], tw[(k0 * tw_base) & tw_mask]);\n"
        "            a0 = u + v; a1 = u - v;\n"
        "        }\n"
        "        if (k1 < half_n) {\n"
        "            float2 u = sm[swz16(k1)];\n"
        "            float2 v = cmul(sm[swz16(k1 + half_n)], tw[(k1 * tw_base) & tw_mask]);\n"
        "            b0 = u + v; b1 = u - v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (k0 < half_n) { sm[swz16(k0)] = a0; sm[swz16(k0 + half_n)] = a1; }\n"
        "        if (k1 < half_n) { sm[swz16(k1)] = b0; sm[swz16(k1 + half_n)] = b1; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void comm_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                          constant uint &count [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) buf[gid] = 0u;\n"
        "}\n"
        "kernel void comm_finalize_summary_f32(device const uint *err_buf [[buffer(0)]],\n"
        "                                      device const uint *cnt_buf [[buffer(1)]],\n"
        "                                      device float *sum_out [[buffer(2)]],\n"
        "                                      device uint *cnt_out [[buffer(3)]],\n"
        "                                      constant SumP &P [[buffer(4)]],\n"
        "                                      uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    uint ec = err_buf[0];\n"
        "    uint c0 = cnt_buf[0], c1 = cnt_buf[1];\n"
        "    cnt_out[0] = c0; cnt_out[1] = c1;\n"
        "    sum_out[0] = df_from_u32(c0).x;\n"
        "    sum_out[1] = df_from_u32(c1).x;\n"
        "    sum_out[2] = float(P.count);\n"
        "    sum_out[3] = (ec == 1u) ? 1.0f : ((ec == 2u) ? 2.0f : 0.0f);\n"
        "}\n"
        "\n"
        "// Pillar 1a: Precompute windowed Wiener LMMSE interpolation table on GPU.\n"
        "// Factors the single shift-invariant Toeplitz kw x kw matrix ONCE in TG\n"
        "// memory (zero stack spills) and solves all subcarriers in parallel.\n"
        "kernel void comm_ofdm_wiener_tab_f32(\n"
        "    device uint *p0_out [[buffer(0)]],\n"
        "    device float *w_out [[buffer(1)]],\n"
        "    constant OfdmP &P [[buffer(2)]],\n"
        "    uint k [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float L_tg[64];\n"
        "    const uint kw = P.kw;\n"
        "    const uint sp = P.pilot_spacing;\n"
        "    if (tid == 0u) {\n"
        "        float kd[8];\n"
        "        for (uint d = 0u; d < kw; d++) {\n"
        "            float df = float(d * sp);\n"
        "            kd[d] = precise::exp(-df * df * P.inv_2bw2);\n"
        "        }\n"
        "        for (uint i = 0u; i < kw; i++) {\n"
        "            for (uint j = 0u; j <= i; j++) {\n"
        "                float val = kd[i - j];\n"
        "                if (i == j) val += P.reg_w;\n"
        "                for (uint t = 0u; t < j; t++) val -= L_tg[i * 8u + t] * L_tg[j * 8u + t];\n"
        "                if (i == j) L_tg[i * 8u + i] = precise::sqrt(max(val, 1.0e-20f));\n"
        "                else L_tg[i * 8u + j] = val / L_tg[j * 8u + j];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (k >= P.n_fft) return;\n"
        "    const uint np = P.n_pilots;\n"
        "    const uint off = P.pilot_offset;\n"
        "    uint p_near = 0u;\n"
        "    if (k > off) {\n"
        "        p_near = (k - off) / sp;\n"
        "        if (p_near >= np) p_near = np - 1u;\n"
        "    }\n"
        "    int p0 = int(p_near) - int(kw / 2u - 1u);\n"
        "    if (p0 < 0) p0 = 0;\n"
        "    if (uint(p0) + kw > np) p0 = int(np - kw);\n"
        "    p0_out[k] = uint(p0);\n"
        "    float r[8];\n"
        "    float dk0 = float(int(k) - int(off + uint(p0) * sp));\n"
        "    for (uint i = 0u; i < kw; i++) {\n"
        "        float dk = dk0 - float(i * sp);\n"
        "        r[i] = precise::exp(-dk * dk * P.inv_2bw2);\n"
        "    }\n"
        "    for (uint i = 0u; i < kw; i++) {\n"
        "        float s = r[i];\n"
        "        for (uint t = 0u; t < i; t++) s -= L_tg[i * 8u + t] * r[t];\n"
        "        r[i] = s / L_tg[i * 8u + i];\n"
        "    }\n"
        "    for (int i = int(kw) - 1; i >= 0; i--) {\n"
        "        float s = r[i];\n"
        "        for (uint t = uint(i) + 1u; t < kw; t++) s -= L_tg[t * 8u + uint(i)] * r[t];\n"
        "        r[i] = s / L_tg[uint(i) * 8u + uint(i)];\n"
        "    }\n"
        "    ulong wb = ulong(k) * ulong(kw);\n"
        "    for (uint i = 0u; i < kw; i++) w_out[wb + ulong(i)] = r[i];\n"
        "}\n"
        "\n"
        "// Pillar 1b: Single-pass fused TG-resident 5G NR OFDM RX (N in 256..4096).\n"
        "// Holds each thread's 4 subcarriers in registers after FFT so pilot LS\n"
        "// reuses the exact same <= 32 KiB TG array with ZERO DRAM intermediates!\n"
        "kernel void comm_ofdm_rx_tg_f32(\n"
        "    device const float *rx_time [[buffer(0)]],\n"
        "    device const float *pilot_ref [[buffer(1)]],\n"
        "    device float *eq_out [[buffer(2)]],\n"
        "    device float *h_out [[buffer(3)]],\n"
        "    device const float2 *tw [[buffer(4)]],\n"
        "    device const uint *w_p0 [[buffer(5)]],\n"
        "    device const float *w_tab [[buffer(6)]],\n"
        "    device atomic_uint *err_buf [[buffer(7)]],\n"
        "    constant OfdmP &P [[buffer(8)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.s_count) return;\n"
        "    const uint sym = P.s_start + tgid;\n"
        "    const uint N = P.n_fft;\n"
        "    const ulong stride = ulong(N + P.cp_len);\n"
        "    const ulong in_base = ulong(sym) * stride + ulong(P.cp_len);\n"
        "    bool bad = false;\n"
        "    for (uint i = tid; i < N; i += tg_sz) {\n"
        "        float2 v = ld_c32(rx_time, in_base + ulong(i));\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "        sm[swz16(i)] = v;\n"
        "    }\n"
        "    if (bad) record_err(err_buf, 1u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_fwd(sm, N, tid, tg_sz, tw);\n"
        "    const ulong out_base = ulong(sym) * ulong(N);\n"
        "    const float sc = P.inv_sqrt_n;\n"
        "    if (P.raw_fft != 0u) {\n"
        "        for (uint i = tid; i < N; i += tg_sz) {\n"
        "            float2 y = sm[swz16(i)] * sc;\n"
        "            if (!isfinite(y.x) || !isfinite(y.y)) record_err(err_buf, 1u);\n"
        "            st_c32(eq_out, out_base + ulong(i), y);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    // Latch thread's 4 subcarriers into registers (tg_sz == N / 4).\n"
        "    const uint k0 = tid, k1 = tid + tg_sz, k2 = tid + 2u * tg_sz, k3 = tid + 3u * tg_sz;\n"
        "    float2 y0 = sm[swz16(k0)] * sc;\n"
        "    float2 y1 = sm[swz16(k1)] * sc;\n"
        "    float2 y2 = sm[swz16(k2)] * sc;\n"
        "    float2 y3 = sm[swz16(k3)] * sc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Write pilot LS estimates directly into reused sm[0..n_pilots-1].\n"
        "    const uint sp = P.pilot_spacing;\n"
        "    const uint off = P.pilot_offset;\n"
        "    const uint np = P.n_pilots;\n"
        "    const ulong ref_base = (P.per_sym_pilot != 0u) ? (ulong(sym) * ulong(np)) : 0ul;\n"
        "#define DO_PILOT_LS(KK, YY) do { \\\n"
        "        if ((KK) >= off && (((KK) - off) % sp) == 0u) { \\\n"
        "            uint pi = ((KK) - off) / sp; \\\n"
        "            float2 xr = ld_c32(pilot_ref, ref_base + ulong(pi)); \\\n"
        "            if (!isfinite(xr.x) || !isfinite(xr.y) || !isfinite((YY).x) || !isfinite((YY).y)) { \\\n"
        "                record_err(err_buf, 1u); sm[pi] = float2(0.0f); \\\n"
        "            } else { \\\n"
        "                float pw = fma(xr.x, xr.x, xr.y * xr.y); \\\n"
        "                if (!isfinite(pw)) { record_err(err_buf, 1u); sm[pi] = float2(0.0f); } \\\n"
        "                else if (pw <= 0.0f) { record_err(err_buf, 2u); sm[pi] = float2(0.0f); } \\\n"
        "                else { \\\n"
        "                    float ip = 1.0f / pw; \\\n"
        "                    float2 hl = cmul_conj_b((YY), xr) * ip; \\\n"
        "                    if (!isfinite(hl.x) || !isfinite(hl.y)) record_err(err_buf, 1u); \\\n"
        "                    sm[pi] = hl; \\\n"
        "                } \\\n"
        "            } \\\n"
        "        } \\\n"
        "    } while (0)\n"
        "    DO_PILOT_LS(k0, y0);\n"
        "    DO_PILOT_LS(k1, y1);\n"
        "    DO_PILOT_LS(k2, y2);\n"
        "    DO_PILOT_LS(k3, y3);\n"
        "#undef DO_PILOT_LS\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint k_last = off + (np - 1u) * sp;\n"
        "    const float inv_sp = 1.0f / float(sp);\n"
        "    const float nv = P.noise_var;\n"
        "#define DO_EQ(KK, YY) do { \\\n"
        "        float2 hh = float2(0.0f); \\\n"
        "        if (P.interp == 0u) { \\\n"
        "            if ((KK) <= off || np == 1u) hh = sm[0]; \\\n"
        "            else if ((KK) >= k_last) hh = sm[np - 1u]; \\\n"
        "            else { \\\n"
        "                uint pi = ((KK) - off) / sp; \\\n"
        "                float t = float((KK) - (off + pi * sp)) * inv_sp; \\\n"
        "                float2 h0 = sm[pi], h1 = sm[pi + 1u]; \\\n"
        "                hh = float2(fma(t, h1.x - h0.x, h0.x), fma(t, h1.y - h0.y, h0.y)); \\\n"
        "            } \\\n"
        "        } else { \\\n"
        "            uint p0 = w_p0[(KK)]; \\\n"
        "            ulong wb = ulong((KK)) * ulong(P.kw); \\\n"
        "            for (uint j = 0u; j < P.kw; j++) hh += sm[p0 + j] * w_tab[wb + ulong(j)]; \\\n"
        "        } \\\n"
        "        if (P.has_h_out != 0u) st_c32(h_out, out_base + ulong((KK)), hh); \\\n"
        "        float den = fma(hh.x, hh.x, fma(hh.y, hh.y, nv)); \\\n"
        "        if (!isfinite(den)) { record_err(err_buf, 1u); st_c32(eq_out, out_base + ulong((KK)), float2(0.0f)); } \\\n"
        "        else if (den <= 0.0f) { record_err(err_buf, 2u); st_c32(eq_out, out_base + ulong((KK)), float2(0.0f)); } \\\n"
        "        else { \\\n"
        "            float2 eqv = cmul_conj_a(hh, (YY)) * (1.0f / den); \\\n"
        "            if (!isfinite(eqv.x) || !isfinite(eqv.y)) record_err(err_buf, 1u); \\\n"
        "            st_c32(eq_out, out_base + ulong((KK)), eqv); \\\n"
        "        } \\\n"
        "    } while (0)\n"
        "    DO_EQ(k0, y0);\n"
        "    DO_EQ(k1, y1);\n"
        "    DO_EQ(k2, y2);\n"
        "    DO_EQ(k3, y3);\n"
        "#undef DO_EQ\n"
        "}\n"
        "\n"
        "// Pillar 1c: Radix-16 256T/128T fused TG OFDM RX for N in {2048, 4096}.\n"
        "// Cuts barriers from 15 (1024T) down to 5 (256T) with zero DRAM-load copy.\n"
        "kernel void comm_ofdm_rx_r16_f32(\n"
        "    device const float *rx_time [[buffer(0)]],\n"
        "    device const float *pilot_ref [[buffer(1)]],\n"
        "    device float *eq_out [[buffer(2)]],\n"
        "    device float *h_out [[buffer(3)]],\n"
        "    device const float2 *tw [[buffer(4)]],\n"
        "    device const uint *w_p0 [[buffer(5)]],\n"
        "    device const float *w_tab [[buffer(6)]],\n"
        "    device atomic_uint *err_buf [[buffer(7)]],\n"
        "    constant OfdmP &P [[buffer(8)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tgid >= P.s_count) return;\n"
        "    const uint sym = P.s_start + tgid;\n"
        "    const uint N = P.n_fft;\n"
        "    const uint q16 = N >> 4u;\n"
        "    const uint tw_mask = COMM_MAX_FFT - 1u;\n"
        "    const ulong stride = ulong(N + P.cp_len);\n"
        "    const ulong in_base = ulong(sym) * stride + ulong(P.cp_len);\n"
        "    float2 x[16];\n"
        "    bool bad = false;\n"
        "    for (uint r = 0u; r < 16u; r++) {\n"
        "        float2 v = ld_c32(rx_time, in_base + ulong(tid + r * q16));\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "        x[r] = v;\n"
        "    }\n"
        "    if (bad) record_err(err_buf, 1u);\n"
        "    // Pass 1 (m=1 -> 16): Step 1 (1->4, unity twiddles) + Step 2 (4->16).\n"
        "    for (uint r0 = 0u; r0 < 4u; r0++) {\n"
        "        radix4_b(x[r0], x[r0 + 4u], x[r0 + 8u], x[r0 + 12u]);\n"
        "    }\n"
        "    for (uint c1 = 0u; c1 < 4u; c1++) {\n"
        "        uint base4 = c1 << 2u;\n"
        "        if (c1 > 0u) {\n"
        "            uint i1 = (c1 << 8u) & tw_mask;\n"
        "            x[base4 + 1u] = cmul(x[base4 + 1u], tw[i1]);\n"
        "            x[base4 + 2u] = cmul(x[base4 + 2u], tw[(i1 << 1u) & tw_mask]);\n"
        "            x[base4 + 3u] = cmul(x[base4 + 3u], tw[(3u * i1) & tw_mask]);\n"
        "        }\n"
        "        radix4_b(x[base4], x[base4 + 1u], x[base4 + 2u], x[base4 + 3u]);\n"
        "        uint ob = (tid << 4u) + c1;\n"
        "        sm[swz16(ob)]       = x[base4];\n"
        "        sm[swz16(ob + 4u)]  = x[base4 + 1u];\n"
        "        sm[swz16(ob + 8u)]  = x[base4 + 2u];\n"
        "        sm[swz16(ob + 12u)] = x[base4 + 3u];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Pass 2 (m=16 -> 256).\n"
        "    for (uint r = 0u; r < 16u; r++) x[r] = sm[swz16(tid + r * q16)];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    {\n"
        "        uint j = tid >> 4u, k = tid & 15u;\n"
        "        uint i1 = (k << 6u) & tw_mask;\n"
        "        float2 w1 = tw[i1], w2 = tw[(i1 << 1u) & tw_mask], w3 = tw[(3u * i1) & tw_mask];\n"
        "        for (uint r0 = 0u; r0 < 4u; r0++) {\n"
        "            if (k > 0u) {\n"
        "                x[r0 + 4u]  = cmul(x[r0 + 4u], w1);\n"
        "                x[r0 + 8u]  = cmul(x[r0 + 8u], w2);\n"
        "                x[r0 + 12u] = cmul(x[r0 + 12u], w3);\n"
        "            }\n"
        "            radix4_b(x[r0], x[r0 + 4u], x[r0 + 8u], x[r0 + 12u]);\n"
        "        }\n"
        "        for (uint c1 = 0u; c1 < 4u; c1++) {\n"
        "            uint base4 = c1 << 2u;\n"
        "            uint j1 = ((k + (c1 << 4u)) << 4u) & tw_mask;\n"
        "            if (j1 != 0u) {\n"
        "                x[base4 + 1u] = cmul(x[base4 + 1u], tw[j1]);\n"
        "                x[base4 + 2u] = cmul(x[base4 + 2u], tw[(j1 << 1u) & tw_mask]);\n"
        "                x[base4 + 3u] = cmul(x[base4 + 3u], tw[(3u * j1) & tw_mask]);\n"
        "            }\n"
        "            radix4_b(x[base4], x[base4 + 1u], x[base4 + 2u], x[base4 + 3u]);\n"
        "            uint ob = (j << 8u) + k + (c1 << 4u);\n"
        "            sm[swz16(ob)]        = x[base4];\n"
        "            sm[swz16(ob + 64u)]  = x[base4 + 1u];\n"
        "            sm[swz16(ob + 128u)] = x[base4 + 2u];\n"
        "            sm[swz16(ob + 192u)] = x[base4 + 3u];\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Pass 3: keep all 16 scaled subcarriers in-place in x[0..15] (zero extra regs)!\n"
        "    const float sc = P.inv_sqrt_n;\n"
        "    if (N == 4096u) {\n"
        "        for (uint r = 0u; r < 16u; r++) x[r] = sm[swz16(tid + (r << 8u))];\n"
        "        uint i1 = (tid << 2u) & tw_mask;\n"
        "        float2 w1 = tw[i1], w2 = tw[(i1 << 1u) & tw_mask], w3 = tw[(3u * i1) & tw_mask];\n"
        "        for (uint r0 = 0u; r0 < 4u; r0++) {\n"
        "            if (tid > 0u) {\n"
        "                x[r0 + 4u]  = cmul(x[r0 + 4u], w1);\n"
        "                x[r0 + 8u]  = cmul(x[r0 + 8u], w2);\n"
        "                x[r0 + 12u] = cmul(x[r0 + 12u], w3);\n"
        "            }\n"
        "            radix4_b(x[r0], x[r0 + 4u], x[r0 + 8u], x[r0 + 12u]);\n"
        "        }\n"
        "        for (uint c1 = 0u; c1 < 4u; c1++) {\n"
        "            uint base4 = c1 << 2u;\n"
        "            uint j1 = (tid + (c1 << 8u)) & tw_mask;\n"
        "            if (j1 != 0u) {\n"
        "                x[base4 + 1u] = cmul(x[base4 + 1u], tw[j1]);\n"
        "                x[base4 + 2u] = cmul(x[base4 + 2u], tw[(j1 << 1u) & tw_mask]);\n"
        "                x[base4 + 3u] = cmul(x[base4 + 3u], tw[(3u * j1) & tw_mask]);\n"
        "            }\n"
        "            radix4_b(x[base4], x[base4 + 1u], x[base4 + 2u], x[base4 + 3u]);\n"
        "            x[base4]      *= sc;\n"
        "            x[base4 + 1u] *= sc;\n"
        "            x[base4 + 2u] *= sc;\n"
        "            x[base4 + 3u] *= sc;\n"
        "        }\n"
        "    } else {\n"
        "        // N == 2048: two 8-pt butterflies per thread (hi=0 -> x[0..7], hi=1 -> x[8..15]).\n"
        "        for (uint hi = 0u; hi < 2u; hi++) {\n"
        "            uint kk = tid + (hi << 7u);\n"
        "            uint o = hi << 3u;\n"
        "            for (uint r = 0u; r < 8u; r++) x[o + r] = sm[swz16(kk + (r << 8u))];\n"
        "            uint i1 = (kk << 2u) & tw_mask;\n"
        "            float2 w1 = tw[i1], w2 = tw[(i1 << 1u) & tw_mask], w3 = tw[(3u * i1) & tw_mask];\n"
        "            for (uint r0 = 0u; r0 < 2u; r0++) {\n"
        "                if (kk > 0u) {\n"
        "                    x[o + r0 + 2u] = cmul(x[o + r0 + 2u], w1);\n"
        "                    x[o + r0 + 4u] = cmul(x[o + r0 + 4u], w2);\n"
        "                    x[o + r0 + 6u] = cmul(x[o + r0 + 6u], w3);\n"
        "                }\n"
        "                radix4_b(x[o + r0], x[o + r0 + 2u], x[o + r0 + 4u], x[o + r0 + 6u]);\n"
        "            }\n"
        "            for (uint c1 = 0u; c1 < 4u; c1++) {\n"
        "                uint k1 = kk + (c1 << 8u);\n"
        "                float2 u0 = x[o + (c1 << 1u)];\n"
        "                float2 u1 = cmul(x[o + (c1 << 1u) + 1u], tw[(k1 << 1u) & tw_mask]);\n"
        "                x[o + (c1 << 1u)]      = (u0 + u1) * sc;\n"
        "                x[o + (c1 << 1u) + 1u] = (u0 - u1) * sc;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    // Subcarrier index formula for slot p in 0..15:\n"
        "    // N==4096: p = c1*4 + c2 -> kk = tid + (c1 + 4*c2)*256\n"
        "    // N==2048: p = hi*8 + c1*2 + b -> kk = tid + hi*128 + c1*256 + b*1024\n"
        "#define R16_K(P_) ((N == 4096u) ? (tid + ((((P_) >> 2u) + (((P_) & 3u) << 2u)) << 8u)) \\\n"
        "                                : (tid + (((P_) >> 3u) << 7u) + ((((P_) >> 1u) & 3u) << 8u) + (((P_) & 1u) << 10u)))\n"
        "    const ulong out_base = ulong(sym) * ulong(N);\n"
        "    if (P.raw_fft != 0u) {\n"
        "        for (uint p = 0u; p < 16u; p++) {\n"
        "            uint kk = R16_K(p);\n"
        "            if (!isfinite(x[p].x) || !isfinite(x[p].y)) record_err(err_buf, 1u);\n"
        "            st_c32(eq_out, out_base + ulong(kk), x[p]);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint sp = P.pilot_spacing;\n"
        "    const uint off = P.pilot_offset;\n"
        "    const uint np = P.n_pilots;\n"
        "    const ulong ref_base = (P.per_sym_pilot != 0u) ? (ulong(sym) * ulong(np)) : 0ul;\n"
        "    for (uint p = 0u; p < 16u; p++) {\n"
        "        uint kk = R16_K(p);\n"
        "        if (kk >= off && ((kk - off) % sp) == 0u) {\n"
        "            uint pi = (kk - off) / sp;\n"
        "            float2 xr = ld_c32(pilot_ref, ref_base + ulong(pi));\n"
        "            float2 yy = x[p];\n"
        "            if (!isfinite(xr.x) || !isfinite(xr.y) || !isfinite(yy.x) || !isfinite(yy.y)) {\n"
        "                record_err(err_buf, 1u); sm[pi] = float2(0.0f);\n"
        "            } else {\n"
        "                float pw = fma(xr.x, xr.x, xr.y * xr.y);\n"
        "                if (!isfinite(pw)) { record_err(err_buf, 1u); sm[pi] = float2(0.0f); }\n"
        "                else if (pw <= 0.0f) { record_err(err_buf, 2u); sm[pi] = float2(0.0f); }\n"
        "                else {\n"
        "                    float2 hl = cmul_conj_b(yy, xr) * (1.0f / pw);\n"
        "                    if (!isfinite(hl.x) || !isfinite(hl.y)) record_err(err_buf, 1u);\n"
        "                    sm[pi] = hl;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint k_last = off + (np - 1u) * sp;\n"
        "    const float inv_sp = 1.0f / float(sp);\n"
        "    const float nv = P.noise_var;\n"
        "    for (uint p = 0u; p < 16u; p++) {\n"
        "        uint kk = R16_K(p);\n"
        "        float2 yy = x[p];\n"
        "        float2 hh = float2(0.0f);\n"
        "        if (P.interp == 0u) {\n"
        "            if (kk <= off || np == 1u) hh = sm[0];\n"
        "            else if (kk >= k_last) hh = sm[np - 1u];\n"
        "            else {\n"
        "                uint pi = (kk - off) / sp;\n"
        "                float t = float(kk - (off + pi * sp)) * inv_sp;\n"
        "                float2 h0 = sm[pi], h1 = sm[pi + 1u];\n"
        "                hh = float2(fma(t, h1.x - h0.x, h0.x), fma(t, h1.y - h0.y, h0.y));\n"
        "            }\n"
        "        } else {\n"
        "            uint p0 = w_p0[kk];\n"
        "            ulong wb = ulong(kk) * ulong(P.kw);\n"
        "            for (uint j = 0u; j < P.kw; j++) hh += sm[p0 + j] * w_tab[wb + ulong(j)];\n"
        "        }\n"
        "        if (P.has_h_out != 0u) st_c32(h_out, out_base + ulong(kk), hh);\n"
        "        float den = fma(hh.x, hh.x, fma(hh.y, hh.y, nv));\n"
        "        if (!isfinite(den)) { record_err(err_buf, 1u); st_c32(eq_out, out_base + ulong(kk), float2(0.0f)); }\n"
        "        else if (den <= 0.0f) { record_err(err_buf, 2u); st_c32(eq_out, out_base + ulong(kk), float2(0.0f)); }\n"
        "        else {\n"
        "            float2 eqv = cmul_conj_a(hh, yy) * (1.0f / den);\n"
        "            if (!isfinite(eqv.x) || !isfinite(eqv.y)) record_err(err_buf, 1u);\n"
        "            st_c32(eq_out, out_base + ulong(kk), eqv);\n"
        "        }\n"
        "    }\n"
        "#undef R16_K\n"
        "}\n"
        "\n"
        "// Pillar 2: Exact Separable 1D-PAM Gray-Coded QAM Log-MAP & Max-Log-MAP.\n"
        "static inline void qam_pam_gpu(float y, float inv_n0, uint m, uint K,\n"
        "                               float scale, uint maxlog, thread float *out,\n"
        "                               thread bool &bad_nf) {\n"
        "    if (m == 1u) {\n"
        "        float llr = 4.0f * scale * y * inv_n0;\n"
        "        if (!isfinite(llr)) bad_nf = true;\n"
        "        out[0] = llr;\n"
        "        return;\n"
        "    }\n"
        "    float d[32];\n"
        "    float m_all = -INFINITY;\n"
        "    const float km1 = float(K - 1u);\n"
        "    for (uint i = 0u; i < K; i++) {\n"
        "        float lv = (km1 - 2.0f * float(i)) * scale;\n"
        "        float df = y - lv;\n"
        "        float v = -(df * df) * inv_n0;\n"
        "        d[i] = v;\n"
        "        m_all = max(m_all, v);\n"
        "    }\n"
        "    if (!isfinite(m_all)) {\n"
        "        bad_nf = true;\n"
        "        for (uint j = 0u; j < m; j++) out[j] = 0.0f;\n"
        "        return;\n"
        "    }\n"
        "    if (maxlog != 0u) {\n"
        "        for (uint j = 0u; j < m; j++) {\n"
        "            uint sh = m - 1u - j;\n"
        "            float m0 = -INFINITY, m1 = -INFINITY;\n"
        "            for (uint i = 0u; i < K; i++) {\n"
        "                uint g = i ^ (i >> 1u);\n"
        "                if (((g >> sh) & 1u) == 0u) m0 = max(m0, d[i]);\n"
        "                else m1 = max(m1, d[i]);\n"
        "            }\n"
        "            float llr = m0 - m1;\n"
        "            if (!isfinite(llr)) bad_nf = true;\n"
        "            out[j] = llr;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    float ev[32];\n"
        "    for (uint i = 0u; i < K; i++) {\n"
        "        float dv = d[i] - m_all;\n"
        "        ev[i] = (dv > -87.3f) ? exp2(dv * COMM_LOG2E) : 0.0f;\n"
        "    }\n"
        "    for (uint j = 0u; j < m; j++) {\n"
        "        uint sh = m - 1u - j;\n"
        "        float s0 = 0.0f, s1 = 0.0f;\n"
        "        for (uint i = 0u; i < K; i++) {\n"
        "            uint g = i ^ (i >> 1u);\n"
        "            if (((g >> sh) & 1u) == 0u) s0 += ev[i];\n"
        "            else s1 += ev[i];\n"
        "        }\n"
        "        float llr;\n"
        "        if (s0 >= 1.0e-20f && s1 >= 1.0e-20f) {\n"
        "            llr = (log2(s0) - log2(s1)) * COMM_LN2;\n"
        "        } else {\n"
        "            float m0 = -INFINITY, m1 = -INFINITY;\n"
        "            for (uint i = 0u; i < K; i++) {\n"
        "                uint g = i ^ (i >> 1u);\n"
        "                if (((g >> sh) & 1u) == 0u) m0 = max(m0, d[i]);\n"
        "                else m1 = max(m1, d[i]);\n"
        "            }\n"
        "            float w0 = 0.0f, w1 = 0.0f;\n"
        "            for (uint i = 0u; i < K; i++) {\n"
        "                uint g = i ^ (i >> 1u);\n"
        "                if (((g >> sh) & 1u) == 0u) {\n"
        "                    float dv = d[i] - m0;\n"
        "                    if (dv > -87.3f) w0 += exp2(dv * COMM_LOG2E);\n"
        "                } else {\n"
        "                    float dv = d[i] - m1;\n"
        "                    if (dv > -87.3f) w1 += exp2(dv * COMM_LOG2E);\n"
        "                }\n"
        "            }\n"
        "            llr = (m0 + log2(w0) * COMM_LN2) - (m1 + log2(w1) * COMM_LN2);\n"
        "        }\n"
        "        if (!isfinite(llr)) bad_nf = true;\n"
        "        out[j] = llr;\n"
        "    }\n"
        "}\n"
        "kernel void comm_qam_demap_f32(\n"
        "    device const float *rx_syms [[buffer(0)]],\n"
        "    device const float *n0_vec [[buffer(1)]],\n"
        "    device float *llr_out [[buffer(2)]],\n"
        "    device atomic_uint *err_buf [[buffer(3)]],\n"
        "    constant QamP &P [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.s_count) return;\n"
        "    const uint s = P.s_start + gid;\n"
        "    float2 y = ld_c32(rx_syms, ulong(s));\n"
        "    float inv_n0 = P.inv_n0;\n"
        "    if (P.has_n0_vec != 0u) {\n"
        "        float n0 = n0_vec[s];\n"
        "        if (!isfinite(n0)) { record_err(err_buf, 1u); return; }\n"
        "        if (n0 <= 0.0f) { record_err(err_buf, 2u); return; }\n"
        "        inv_n0 = 1.0f / n0;\n"
        "        if (!isfinite(inv_n0)) { record_err(err_buf, 2u); return; }\n"
        "    }\n"
        "    if (!isfinite(y.x) || !isfinite(y.y)) { record_err(err_buf, 1u); return; }\n"
        "    float li[5], lq[5];\n"
        "    bool bad = false;\n"
        "    qam_pam_gpu(y.x, inv_n0, P.m_half, P.k_pam, P.scale, P.maxlog, li, bad);\n"
        "    qam_pam_gpu(y.y, inv_n0, P.m_half, P.k_pam, P.scale, P.maxlog, lq, bad);\n"
        "    if (bad) record_err(err_buf, 1u);\n"
        "    ulong ob = ulong(s) * ulong(P.bps);\n"
        "    for (uint j = 0u; j < P.m_half; j++) {\n"
        "        llr_out[ob + ulong(2u * j)] = li[j];\n"
        "        llr_out[ob + ulong(2u * j + 1u)] = lq[j];\n"
        "    }\n"
        "}\n";
}

static NSString *comm_metal_source_part2(void)
{
    return @
        "// Pillar 3a: Register-only MIMO MMSE for N_tx <= 4, N_rx <= 8 (1 thread/sc).\n"
        "kernel void comm_mimo_mmse_small_f32(\n"
        "    device const float *H [[buffer(0)]],\n"
        "    device const float *y [[buffer(1)]],\n"
        "    device const float *nv_vec [[buffer(2)]],\n"
        "    device float *x_out [[buffer(3)]],\n"
        "    device float *sinr_out [[buffer(4)]],\n"
        "    device atomic_uint *err_buf [[buffer(5)]],\n"
        "    constant MimoP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.s_count) return;\n"
        "    const uint sc = P.s_start + gid;\n"
        "    const uint nr = P.n_rx, nt = P.n_tx;\n"
        "    float nv = P.noise_var;\n"
        "    if (P.has_nv_vec != 0u) {\n"
        "        nv = nv_vec[sc];\n"
        "        if (!isfinite(nv)) { record_err(err_buf, 1u); return; }\n"
        "        if (nv < 0.0f) { record_err(err_buf, 2u); return; }\n"
        "        if (nv > 0.0f && !isfinite(1.0f / nv)) { record_err(err_buf, 2u); return; }\n"
        "    }\n"
        "    float2 Hm[8 * 4];\n"
        "    const ulong hb = ulong(sc) * ulong(nr * nt);\n"
        "    for (uint i = 0u; i < nr * nt; i++) {\n"
        "        float2 v = ld_c32(H, hb + ulong(i));\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) { record_err(err_buf, 1u); return; }\n"
        "        Hm[i] = v;\n"
        "    }\n"
        "    float2 L[4 * 4];\n"
        "    for (uint i = 0u; i < nt; i++) {\n"
        "        for (uint j = 0u; j <= i; j++) {\n"
        "            float2 s = (i == j) ? float2(nv, 0.0f) : float2(0.0f);\n"
        "            for (uint r = 0u; r < nr; r++) s += cmul_conj_a(Hm[r * nt + i], Hm[r * nt + j]);\n"
        "            for (uint k = 0u; k < j; k++) s -= cmul_conj_b(L[i * 4u + k], L[j * 4u + k]);\n"
        "            if (i == j) {\n"
        "                if (!isfinite(s.x)) { record_err(err_buf, 1u); return; }\n"
        "                if (s.x <= COMM_CHOL_EPS) { record_err(err_buf, 2u); return; }\n"
        "                L[i * 4u + i] = float2(precise::sqrt(s.x), 0.0f);\n"
        "            } else {\n"
        "                float2 v = s * (1.0f / L[j * 4u + j].x);\n"
        "                if (!isfinite(v.x) || !isfinite(v.y)) { record_err(err_buf, 1u); return; }\n"
        "                L[i * 4u + j] = v;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float mu[4] = {1.0f, 1.0f, 1.0f, 1.0f};\n"
        "    if (P.has_sinr != 0u || P.unbiased != 0u) {\n"
        "        for (uint c = 0u; c < nt; c++) {\n"
        "            float2 v[4];\n"
        "            float wcc = 0.0f;\n"
        "            for (uint i = c; i < nt; i++) {\n"
        "                float2 s = (i == c) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
        "                for (uint k = c; k < i; k++) s -= cmul(L[i * 4u + k], v[k]);\n"
        "                v[i] = s * (1.0f / L[i * 4u + i].x);\n"
        "                wcc = fma(v[i].x, v[i].x, fma(v[i].y, v[i].y, wcc));\n"
        "            }\n"
        "            if (!isfinite(wcc) || wcc <= 0.0f) { record_err(err_buf, 1u); return; }\n"
        "            if (nv > 0.0f) {\n"
        "                float s2w = nv * wcc;\n"
        "                float mv = max(1.0f - s2w, 0.0f);\n"
        "                mu[c] = mv;\n"
        "                if (P.has_sinr != 0u) {\n"
        "                    float snr = mv / max(s2w, 1.0e-30f);\n"
        "                    if (!isfinite(snr)) record_err(err_buf, 1u);\n"
        "                    sinr_out[ulong(sc) * ulong(nt) + ulong(c)] = snr;\n"
        "                }\n"
        "                if (P.unbiased != 0u && mv <= 1.0e-12f) { record_err(err_buf, 2u); return; }\n"
        "            } else if (P.has_sinr != 0u) {\n"
        "                float snr = 1.0f / max(wcc, 1.0e-30f);\n"
        "                if (!isfinite(snr)) record_err(err_buf, 1u);\n"
        "                sinr_out[ulong(sc) * ulong(nt) + ulong(c)] = snr;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint m = 0u; m < P.n_sym; m++) {\n"
        "        const ulong yb = (ulong(sc) * ulong(P.n_sym) + ulong(m)) * ulong(nr);\n"
        "        float2 yv[8];\n"
        "        for (uint r = 0u; r < nr; r++) {\n"
        "            yv[r] = ld_c32(y, yb + ulong(r));\n"
        "            if (!isfinite(yv[r].x) || !isfinite(yv[r].y)) { record_err(err_buf, 1u); return; }\n"
        "        }\n"
        "        float2 z[4];\n"
        "        for (uint i = 0u; i < nt; i++) {\n"
        "            float2 s = float2(0.0f);\n"
        "            for (uint r = 0u; r < nr; r++) s += cmul_conj_a(Hm[r * nt + i], yv[r]);\n"
        "            for (uint k = 0u; k < i; k++) s -= cmul(L[i * 4u + k], z[k]);\n"
        "            z[i] = s * (1.0f / L[i * 4u + i].x);\n"
        "        }\n"
        "        const ulong xb = (ulong(sc) * ulong(P.n_sym) + ulong(m)) * ulong(nt);\n"
        "        for (int i = int(nt) - 1; i >= 0; i--) {\n"
        "            float2 s = z[i];\n"
        "            for (uint k = uint(i) + 1u; k < nt; k++) s -= cmul_conj_a(L[k * 4u + uint(i)], z[k]);\n"
        "            z[i] = s * (1.0f / L[uint(i) * 4u + uint(i)].x);\n"
        "            float2 xv = (P.unbiased != 0u) ? (z[i] * (1.0f / mu[i])) : z[i];\n"
        "            if (!isfinite(xv.x) || !isfinite(xv.y)) record_err(err_buf, 1u);\n"
        "            st_c32(x_out, xb + ulong(i), xv);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 3b: Zero-TG 8-thread/sc simd_shuffle MIMO MMSE (N_tx <= 8, 4 sc/simdgroup).\n"
        "// All simd_shuffle calls run uniformly across all 32 SIMD threads!\n"
        "kernel void comm_mimo_mmse_sg8_f32(\n"
        "    device const float *H [[buffer(0)]],\n"
        "    device const float *y [[buffer(1)]],\n"
        "    device const float *nv_vec [[buffer(2)]],\n"
        "    device float *x_out [[buffer(3)]],\n"
        "    device float *sinr_out [[buffer(4)]],\n"
        "    device atomic_uint *err_buf [[buffer(5)]],\n"
        "    constant MimoP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint sub_id = gid >> 3u;\n"
        "    const uint id = sgl & 7u;\n"
        "    const uint base = sgl & ~7u;\n"
        "    const bool act = (sub_id < P.s_count);\n"
        "    const uint sc = act ? (P.s_start + sub_id) : 0u;\n"
        "    const uint nr = P.n_rx, nt = P.n_tx;\n"
        "    bool ok = act;\n"
        "    float nv = P.noise_var;\n"
        "    if (act && P.has_nv_vec != 0u) {\n"
        "        nv = nv_vec[sc];\n"
        "        if (!isfinite(nv)) { if (id == 0u) record_err(err_buf, 1u); ok = false; nv = 1.0f; }\n"
        "        else if (nv < 0.0f) { if (id == 0u) record_err(err_buf, 2u); ok = false; nv = 1.0f; }\n"
        "        else if (nv > 0.0f && !isfinite(1.0f / nv)) { if (id == 0u) record_err(err_buf, 2u); ok = false; nv = 1.0f; }\n"
        "    }\n"
        "    float2 l0=0, l1=0, l2=0, l3=0, l4=0, l5=0, l6=0, l7=0;\n"
        "    const ulong hb = ulong(sc) * ulong(nr * nt);\n"
        "    for (uint r = 0u; r < nr; r++) {\n"
        "        float2 h = (ok && id < nt) ? ld_c32(H, hb + ulong(r * nt + id)) : float2(0.0f);\n"
        "        if (ok && id < nt && (!isfinite(h.x) || !isfinite(h.y))) { record_err(err_buf, 1u); ok = false; h = float2(0.0f); }\n"
        "        float2 h0 = simd_shuffle(h, base + 0u); l0 += cmul_conj_a(h, h0);\n"
        "        float2 h1 = simd_shuffle(h, base + 1u); l1 += cmul_conj_a(h, h1);\n"
        "        float2 h2 = simd_shuffle(h, base + 2u); l2 += cmul_conj_a(h, h2);\n"
        "        float2 h3 = simd_shuffle(h, base + 3u); l3 += cmul_conj_a(h, h3);\n"
        "        float2 h4 = simd_shuffle(h, base + 4u); l4 += cmul_conj_a(h, h4);\n"
        "        float2 h5 = simd_shuffle(h, base + 5u); l5 += cmul_conj_a(h, h5);\n"
        "        float2 h6 = simd_shuffle(h, base + 6u); l6 += cmul_conj_a(h, h6);\n"
        "        float2 h7 = simd_shuffle(h, base + 7u); l7 += cmul_conj_a(h, h7);\n"
        "    }\n"
        "    // Propagate ok flag across all 8 threads of this subcarrier.\n"
        "    uint bad8 = ok ? 0u : 1u;\n"
        "    bad8 |= simd_shuffle_xor(bad8, 4u); bad8 |= simd_shuffle_xor(bad8, 2u); bad8 |= simd_shuffle_xor(bad8, 1u);\n"
        "    ok = (bad8 == 0u);\n"
        "    float diag_add = (ok && id < nt) ? nv : 1.0f;\n"
        "    if (id == 0u) l0.x += diag_add; if (id == 1u) l1.x += diag_add;\n"
        "    if (id == 2u) l2.x += diag_add; if (id == 3u) l3.x += diag_add;\n"
        "    if (id == 4u) l4.x += diag_add; if (id == 5u) l5.x += diag_add;\n"
        "    if (id == 6u) l6.x += diag_add; if (id == 7u) l7.x += diag_add;\n"
        "    float inv_d_me = 1.0f;\n"
        "#define CHOL8_COL(K, LK) do { \\\n"
        "        float pv = simd_shuffle((LK).x, base + (K)); \\\n"
        "        if (ok && (K) < nt) { \\\n"
        "            if (!isfinite(pv)) { if (id == 0u) record_err(err_buf, 1u); ok = false; } \\\n"
        "            else if (pv <= COMM_CHOL_EPS) { if (id == 0u) record_err(err_buf, 2u); ok = false; } \\\n"
        "        } \\\n"
        "        float d = (ok && (K) < nt) ? precise::sqrt(pv) : 1.0f; \\\n"
        "        float invd = 1.0f / d; \\\n"
        "        if (id == (K)) { (LK) = float2(d, 0.0f); inv_d_me = invd; } \\\n"
        "        if (id > (K) && id < nt) { \\\n"
        "            (LK) *= invd; \\\n"
        "            if (ok && (!isfinite((LK).x) || !isfinite((LK).y))) { record_err(err_buf, 1u); ok = false; } \\\n"
        "        } \\\n"
        "    } while (0)\n"
        "#define CHOL8_UPD(K, LK, J, LJ) do { \\\n"
        "        float2 ljk = simd_shuffle((LK), base + (J)); \\\n"
        "        if (id >= (J) && id < nt && (K) < nt && (J) < nt) (LJ) -= cmul_conj_b((LK), ljk); \\\n"
        "    } while (0)\n"
        "    CHOL8_COL(0u, l0);\n"
        "    CHOL8_UPD(0u, l0, 1u, l1); CHOL8_UPD(0u, l0, 2u, l2); CHOL8_UPD(0u, l0, 3u, l3);\n"
        "    CHOL8_UPD(0u, l0, 4u, l4); CHOL8_UPD(0u, l0, 5u, l5); CHOL8_UPD(0u, l0, 6u, l6); CHOL8_UPD(0u, l0, 7u, l7);\n"
        "    CHOL8_COL(1u, l1);\n"
        "    CHOL8_UPD(1u, l1, 2u, l2); CHOL8_UPD(1u, l1, 3u, l3); CHOL8_UPD(1u, l1, 4u, l4);\n"
        "    CHOL8_UPD(1u, l1, 5u, l5); CHOL8_UPD(1u, l1, 6u, l6); CHOL8_UPD(1u, l1, 7u, l7);\n"
        "    CHOL8_COL(2u, l2);\n"
        "    CHOL8_UPD(2u, l2, 3u, l3); CHOL8_UPD(2u, l2, 4u, l4); CHOL8_UPD(2u, l2, 5u, l5);\n"
        "    CHOL8_UPD(2u, l2, 6u, l6); CHOL8_UPD(2u, l2, 7u, l7);\n"
        "    CHOL8_COL(3u, l3);\n"
        "    CHOL8_UPD(3u, l3, 4u, l4); CHOL8_UPD(3u, l3, 5u, l5); CHOL8_UPD(3u, l3, 6u, l6); CHOL8_UPD(3u, l3, 7u, l7);\n"
        "    CHOL8_COL(4u, l4);\n"
        "    CHOL8_UPD(4u, l4, 5u, l5); CHOL8_UPD(4u, l4, 6u, l6); CHOL8_UPD(4u, l4, 7u, l7);\n"
        "    CHOL8_COL(5u, l5);\n"
        "    CHOL8_UPD(5u, l5, 6u, l6); CHOL8_UPD(5u, l5, 7u, l7);\n"
        "    CHOL8_COL(6u, l6);\n"
        "    CHOL8_UPD(6u, l6, 7u, l7);\n"
        "    CHOL8_COL(7u, l7);\n"
        "#undef CHOL8_COL\n"
        "#undef CHOL8_UPD\n"
        "    float mu_me = 1.0f;\n"
        "    if (P.has_sinr != 0u || P.unbiased != 0u) {\n"
        "        float w_me = 1.0f;\n"
        "        for (uint c = 0u; c < nt; c++) {\n"
        "            float2 v = (id == c) ? float2(1.0f, 0.0f) : float2(0.0f);\n"
        "#define INV8_S(K, LK) do { \\\n"
        "                if ((K) >= c && (K) < nt) { \\\n"
        "                    if (id == (K)) v *= inv_d_me; \\\n"
        "                    float2 vk = simd_shuffle(v, base + (K)); \\\n"
        "                    if (id > (K) && id < nt) v -= cmul((LK), vk); \\\n"
        "                } \\\n"
        "            } while (0)\n"
        "            INV8_S(0u, l0); INV8_S(1u, l1); INV8_S(2u, l2); INV8_S(3u, l3);\n"
        "            INV8_S(4u, l4); INV8_S(5u, l5); INV8_S(6u, l6); INV8_S(7u, l7);\n"
        "#undef INV8_S\n"
        "            float v2 = (id >= c && id < nt) ? fma(v.x, v.x, v.y * v.y) : 0.0f;\n"
        "            v2 += simd_shuffle_xor(v2, 4u); v2 += simd_shuffle_xor(v2, 2u); v2 += simd_shuffle_xor(v2, 1u);\n"
        "            if (id == c) w_me = v2;\n"
        "        }\n"
        "        if (ok && id < nt) {\n"
        "            if (!isfinite(w_me) || w_me <= 0.0f) { record_err(err_buf, 1u); ok = false; }\n"
        "            else if (nv > 0.0f) {\n"
        "                float s2w = nv * w_me;\n"
        "                mu_me = max(1.0f - s2w, 0.0f);\n"
        "                if (P.has_sinr != 0u) {\n"
        "                    float snr = mu_me / max(s2w, 1.0e-30f);\n"
        "                    if (!isfinite(snr)) record_err(err_buf, 1u);\n"
        "                    sinr_out[ulong(sc) * ulong(nt) + ulong(id)] = snr;\n"
        "                }\n"
        "                if (P.unbiased != 0u && mu_me <= 1.0e-12f) { record_err(err_buf, 2u); ok = false; }\n"
        "            } else if (P.has_sinr != 0u) {\n"
        "                float snr = 1.0f / max(w_me, 1.0e-30f);\n"
        "                if (!isfinite(snr)) record_err(err_buf, 1u);\n"
        "                sinr_out[ulong(sc) * ulong(nt) + ulong(id)] = snr;\n"
        "            }\n"
        "        }\n"
        "        uint bad_m = ok ? 0u : 1u;\n"
        "        bad_m |= simd_shuffle_xor(bad_m, 4u); bad_m |= simd_shuffle_xor(bad_m, 2u); bad_m |= simd_shuffle_xor(bad_m, 1u);\n"
        "        ok = (bad_m == 0u);\n"
        "    }\n"
        "    for (uint m = 0u; m < P.n_sym; m++) {\n"
        "        const ulong yb = (ulong(sc) * ulong(P.n_sym) + ulong(m)) * ulong(nr);\n"
        "        float2 z = float2(0.0f);\n"
        "        bool ym_ok = ok;\n"
        "        for (uint r = 0u; r < nr; r++) {\n"
        "            float2 yv = act ? ld_c32(y, yb + ulong(r)) : float2(0.0f);\n"
        "            if (act && (!isfinite(yv.x) || !isfinite(yv.y))) { if (id == 0u) record_err(err_buf, 1u); ym_ok = false; yv = float2(0.0f); }\n"
        "            float2 h = (ok && id < nt) ? ld_c32(H, hb + ulong(r * nt + id)) : float2(0.0f);\n"
        "            z += cmul_conj_a(h, yv);\n"
        "        }\n"
        "#define FWD8(K, LK) do { \\\n"
        "            if (id == (K)) z *= inv_d_me; \\\n"
        "            float2 zk = simd_shuffle(z, base + (K)); \\\n"
        "            if (id > (K) && id < nt && (K) < nt) z -= cmul((LK), zk); \\\n"
        "        } while (0)\n"
        "        FWD8(0u, l0); FWD8(1u, l1); FWD8(2u, l2); FWD8(3u, l3);\n"
        "        FWD8(4u, l4); FWD8(5u, l5); FWD8(6u, l6); FWD8(7u, l7);\n"
        "#undef FWD8\n"
        "        float2 x = float2(0.0f);\n"
        "#define BWD8(K, LK) do { \\\n"
        "            float2 tm = (id > (K) && id < nt) ? cmul_conj_a((LK), x) : float2(0.0f); \\\n"
        "            tm += simd_shuffle_xor(tm, 4u); tm += simd_shuffle_xor(tm, 2u); tm += simd_shuffle_xor(tm, 1u); \\\n"
        "            if (id == (K) && (K) < nt) x = (z - tm) * inv_d_me; \\\n"
        "        } while (0)\n"
        "        BWD8(7u, l7); BWD8(6u, l6); BWD8(5u, l5); BWD8(4u, l4);\n"
        "        BWD8(3u, l3); BWD8(2u, l2); BWD8(1u, l1); BWD8(0u, l0);\n"
        "#undef BWD8\n"
        "        if (ym_ok && id < nt) {\n"
        "            float2 xv = (P.unbiased != 0u) ? (x * (1.0f / mu_me)) : x;\n"
        "            if (!isfinite(xv.x) || !isfinite(xv.y)) record_err(err_buf, 1u);\n"
        "            const ulong xb = (ulong(sc) * ulong(P.n_sym) + ulong(m)) * ulong(nt);\n"
        "            st_c32(x_out, xb + ulong(id), xv);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 3c: Zero-spill compact-TG 16-thread/sc MIMO MMSE (N_tx <= 16,\n"
        "// 2 sc/simdgroup, 4 sc/TG, parallel 16-column L^{-1} with zero shuffles).\n"
        "kernel void comm_mimo_mmse_sg16_f32(\n"
        "    device const float *H [[buffer(0)]],\n"
        "    device const float *y [[buffer(1)]],\n"
        "    device const float *nv_vec [[buffer(2)]],\n"
        "    device float *x_out [[buffer(3)]],\n"
        "    device float *sinr_out [[buffer(4)]],\n"
        "    device atomic_uint *err_buf [[buffer(5)]],\n"
        "    constant MimoP &P [[buffer(6)]],\n"
        "    threadgroup float2 *tg_mem [[threadgroup(0)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint sub_id = gid >> 4u;\n"
        "    const uint id = sgl & 15u;\n"
        "    const uint base = sgl & ~15u;\n"
        "    const bool act = (sub_id < P.s_count);\n"
        "    const uint sc = act ? (P.s_start + sub_id) : 0u;\n"
        "    const uint nr = P.n_rx, nt = P.n_tx;\n"
        "    threadgroup float2 *L = tg_mem + (tid >> 4u) * (2u * 16u * 17u);\n"
        "    threadgroup float2 *W = L + (16u * 17u);\n"
        "    bool ok = act;\n"
        "    float nv = P.noise_var;\n"
        "    if (act && P.has_nv_vec != 0u) {\n"
        "        nv = nv_vec[sc];\n"
        "        if (!isfinite(nv)) { if (id == 0u) record_err(err_buf, 1u); ok = false; nv = 1.0f; }\n"
        "        else if (nv < 0.0f) { if (id == 0u) record_err(err_buf, 2u); ok = false; nv = 1.0f; }\n"
        "        else if (nv > 0.0f && !isfinite(1.0f / nv)) { if (id == 0u) record_err(err_buf, 2u); ok = false; nv = 1.0f; }\n"
        "    }\n"
        "    const ulong hb = ulong(sc) * ulong(nr * nt);\n"
        "    if (id < nt) {\n"
        "        for (uint j = 0u; j <= id; j++) L[id * 17u + j] = float2(0.0f);\n"
        "    }\n"
        "    for (uint r = 0u; r < nr; r++) {\n"
        "        float2 h = (ok && id < nt) ? ld_c32(H, hb + ulong(r * nt + id)) : float2(0.0f);\n"
        "        if (ok && id < nt && (!isfinite(h.x) || !isfinite(h.y))) { record_err(err_buf, 1u); ok = false; h = float2(0.0f); }\n"
        "        for (uint j = 0u; j < nt; j++) {\n"
        "            float2 hj = simd_shuffle(h, base + j);\n"
        "            if (j <= id && id < nt) L[id * 17u + j] += cmul_conj_a(h, hj);\n"
        "        }\n"
        "    }\n"
        "    uint bad16 = ok ? 0u : 1u;\n"
        "    bad16 |= simd_shuffle_xor(bad16, 8u); bad16 |= simd_shuffle_xor(bad16, 4u);\n"
        "    bad16 |= simd_shuffle_xor(bad16, 2u); bad16 |= simd_shuffle_xor(bad16, 1u);\n"
        "    ok = (bad16 == 0u);\n"
        "    if (id < nt) {\n"
        "        L[id * 17u + id].x += ok ? nv : 1.0f;\n"
        "        L[id * 17u + id].y = 0.0f;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float inv_d_me = 1.0f;\n"
        "    for (uint k = 0u; k < nt; k++) {\n"
        "        if (id == k) {\n"
        "            float pv = L[k * 17u + k].x;\n"
        "            if (ok) {\n"
        "                if (!isfinite(pv)) { record_err(err_buf, 1u); ok = false; }\n"
        "                else if (pv <= COMM_CHOL_EPS) { record_err(err_buf, 2u); ok = false; }\n"
        "            }\n"
        "            float d = ok ? precise::sqrt(pv) : 1.0f;\n"
        "            float invd = 1.0f / d;\n"
        "            inv_d_me = invd;\n"
        "            L[k * 17u + k] = float2(d, invd);\n"
        "        }\n"
        "        uint bad_c = ok ? 0u : 1u;\n"
        "        bad_c |= simd_shuffle_xor(bad_c, 8u); bad_c |= simd_shuffle_xor(bad_c, 4u);\n"
        "        bad_c |= simd_shuffle_xor(bad_c, 2u); bad_c |= simd_shuffle_xor(bad_c, 1u);\n"
        "        ok = (bad_c == 0u);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float invd = L[k * 17u + k].y;\n"
        "        if (id > k && id < nt) {\n"
        "            float2 lik = L[id * 17u + k] * invd;\n"
        "            if (ok && (!isfinite(lik.x) || !isfinite(lik.y))) { record_err(err_buf, 1u); ok = false; }\n"
        "            L[id * 17u + k] = lik;\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (id > k && id < nt) {\n"
        "            float2 lik = L[id * 17u + k];\n"
        "            for (uint j = k + 1u; j <= id; j++) {\n"
        "                L[id * 17u + j] -= cmul_conj_b(lik, L[j * 17u + k]);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float mu_me = 1.0f;\n"
        "    if ((P.has_sinr != 0u || P.unbiased != 0u) && ok && id < nt) {\n"
        "        threadgroup float2 *w = W + id * 17u;\n"
        "        w[id] = float2(inv_d_me, 0.0f);\n"
        "        float w_me = inv_d_me * inv_d_me;\n"
        "        for (uint i = id + 1u; i < nt; i++) {\n"
        "            float2 acc = float2(0.0f);\n"
        "            for (uint k = id; k < i; k++) {\n"
        "                acc += cmul(L[i * 17u + k], w[k]);\n"
        "            }\n"
        "            float2 wi = -acc * L[i * 17u + i].y;\n"
        "            w[i] = wi;\n"
        "            w_me = fma(wi.x, wi.x, fma(wi.y, wi.y, w_me));\n"
        "        }\n"
        "        if (!isfinite(w_me) || w_me <= 0.0f) { record_err(err_buf, 1u); ok = false; }\n"
        "        else if (nv > 0.0f) {\n"
        "            float s2w = nv * w_me;\n"
        "            mu_me = max(1.0f - s2w, 0.0f);\n"
        "            if (P.has_sinr != 0u) {\n"
        "                float snr = mu_me / max(s2w, 1.0e-30f);\n"
        "                if (!isfinite(snr)) record_err(err_buf, 1u);\n"
        "                sinr_out[ulong(sc) * ulong(nt) + ulong(id)] = snr;\n"
        "            }\n"
        "            if (P.unbiased != 0u && mu_me <= 1.0e-12f) { record_err(err_buf, 2u); ok = false; }\n"
        "        } else if (P.has_sinr != 0u) {\n"
        "            float snr = 1.0f / max(w_me, 1.0e-30f);\n"
        "            if (!isfinite(snr)) record_err(err_buf, 1u);\n"
        "            sinr_out[ulong(sc) * ulong(nt) + ulong(id)] = snr;\n"
        "        }\n"
        "    }\n"
        "    if (P.has_sinr != 0u || P.unbiased != 0u) {\n"
        "        uint bad_m = ok ? 0u : 1u;\n"
        "        bad_m |= simd_shuffle_xor(bad_m, 8u); bad_m |= simd_shuffle_xor(bad_m, 4u);\n"
        "        bad_m |= simd_shuffle_xor(bad_m, 2u); bad_m |= simd_shuffle_xor(bad_m, 1u);\n"
        "        ok = (bad_m == 0u);\n"
        "    }\n"
        "    for (uint m = 0u; m < P.n_sym; m++) {\n"
        "        const ulong yb = (ulong(sc) * ulong(P.n_sym) + ulong(m)) * ulong(nr);\n"
        "        float2 z = float2(0.0f);\n"
        "        bool ym_ok = ok;\n"
        "        for (uint r = 0u; r < nr; r++) {\n"
        "            float2 yv = act ? ld_c32(y, yb + ulong(r)) : float2(0.0f);\n"
        "            if (act && (!isfinite(yv.x) || !isfinite(yv.y))) { if (id == 0u) record_err(err_buf, 1u); ym_ok = false; yv = float2(0.0f); }\n"
        "            float2 h = (ok && id < nt) ? ld_c32(H, hb + ulong(r * nt + id)) : float2(0.0f);\n"
        "            z += cmul_conj_a(h, yv);\n"
        "        }\n"
        "        for (uint k = 0u; k < nt; k++) {\n"
        "            if (id == k) z *= inv_d_me;\n"
        "            float2 zk = simd_shuffle(z, base + k);\n"
        "            if (id > k && id < nt) z -= cmul(L[id * 17u + k], zk);\n"
        "        }\n"
        "        float2 x = float2(0.0f);\n"
        "        for (int ki = int(nt) - 1; ki >= 0; ki--) {\n"
        "            uint k = uint(ki);\n"
        "            float2 tm = (id > k && id < nt) ? cmul_conj_a(L[id * 17u + k], x) : float2(0.0f);\n"
        "            tm += simd_shuffle_xor(tm, 8u); tm += simd_shuffle_xor(tm, 4u);\n"
        "            tm += simd_shuffle_xor(tm, 2u); tm += simd_shuffle_xor(tm, 1u);\n"
        "            if (id == k) x = (z - tm) * inv_d_me;\n"
        "        }\n"
        "        if (ym_ok && id < nt) {\n"
        "            float2 xv = (P.unbiased != 0u) ? (x * (1.0f / mu_me)) : x;\n"
        "            if (!isfinite(xv.x) || !isfinite(xv.y)) record_err(err_buf, 1u);\n"
        "            const ulong xb = (ulong(sc) * ulong(P.n_sym) + ulong(m)) * ulong(nt);\n"
        "            st_c32(x_out, xb + ulong(id), xv);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 3d: Exact Complex Householder QR-SIC (1..16 x 1..16, 1 thread/sc).\n"
        "static inline float pam_slice_gpu(float v, uint m_half, float scale) {\n"
        "    uint K = 1u << m_half;\n"
        "    float fidx = 0.5f * float(K - 1u) - v * (0.5f / scale);\n"
        "    float cidx = clamp(floor(fidx + 0.5f), 0.0f, float(K - 1u));\n"
        "    return (float(K - 1u) - 2.0f * cidx) * scale;\n"
        "}\n"
        "kernel void comm_mimo_qrsic_f32(\n"
        "    device const float *H [[buffer(0)]],\n"
        "    device const float *y [[buffer(1)]],\n"
        "    device const float *nv_vec [[buffer(2)]],\n"
        "    device float *x_out [[buffer(3)]],\n"
        "    device float *sinr_out [[buffer(4)]],\n"
        "    device atomic_uint *err_buf [[buffer(5)]],\n"
        "    constant MimoP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.s_count) return;\n"
        "    const uint sc = P.s_start + gid;\n"
        "    const uint nr = P.n_rx, nt = P.n_tx;\n"
        "    float nv = P.noise_var;\n"
        "    if (P.has_nv_vec != 0u) {\n"
        "        nv = nv_vec[sc];\n"
        "        if (!isfinite(nv)) { record_err(err_buf, 1u); return; }\n"
        "        if (nv < 0.0f) { record_err(err_buf, 2u); return; }\n"
        "        if (nv > 0.0f && !isfinite(1.0f / nv)) { record_err(err_buf, 2u); return; }\n"
        "    }\n"
        "    const uint m_aug = (nv > 0.0f) ? (nr + nt) : nr;\n"
        "    const float sigma = (nv > 0.0f) ? precise::sqrt(nv) : 0.0f;\n"
        "    float2 A[32 * 16];\n"
        "    const ulong hb = ulong(sc) * ulong(nr * nt);\n"
        "    for (uint r = 0u; r < nr; r++) {\n"
        "        for (uint c = 0u; c < nt; c++) {\n"
        "            float2 v = ld_c32(H, hb + ulong(r * nt + c));\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) { record_err(err_buf, 1u); return; }\n"
        "            A[r * nt + c] = v;\n"
        "        }\n"
        "    }\n"
        "    if (nv > 0.0f) {\n"
        "        for (uint r = 0u; r < nt; r++) {\n"
        "            for (uint c = 0u; c < nt; c++) A[(nr + r) * nt + c] = (r == c) ? float2(sigma, 0.0f) : float2(0.0f);\n"
        "        }\n"
        "    }\n"
        "    float2 bvec[32];\n"
        "    float2 vr[16 * 32];\n"
        "    float beta_a[16];\n"
        "    float2 ph_a[16];\n"
        "    for (uint k = 0u; k < nt; k++) {\n"
        "        float n2 = 0.0f;\n"
        "        for (uint r = k; r < m_aug; r++) {\n"
        "            float2 v = A[r * nt + k];\n"
        "            n2 = fma(v.x, v.x, fma(v.y, v.y, n2));\n"
        "        }\n"
        "        if (!isfinite(n2)) { record_err(err_buf, 1u); return; }\n"
        "        if (n2 <= COMM_CHOL_EPS) { record_err(err_buf, 2u); return; }\n"
        "        float alpha = precise::sqrt(n2);\n"
        "        float2 x0 = A[k * nt + k];\n"
        "        float abs0 = length(x0);\n"
        "        float2 p = (abs0 > 0.0f) ? (x0 / abs0) : float2(1.0f, 0.0f);\n"
        "        ph_a[k] = float2(-p.x, p.y);\n"
        "        float vn2 = 0.0f;\n"
        "        for (uint r = k; r < m_aug; r++) {\n"
        "            float2 v = A[r * nt + k];\n"
        "            if (r == k) v += p * alpha;\n"
        "            vr[k * 32u + r] = v;\n"
        "            vn2 = fma(v.x, v.x, fma(v.y, v.y, vn2));\n"
        "        }\n"
        "        if (!isfinite(vn2) || vn2 <= 0.0f) { record_err(err_buf, 2u); return; }\n"
        "        float beta = 2.0f / vn2;\n"
        "        beta_a[k] = beta;\n"
        "        A[k * nt + k] = float2(alpha, 0.0f);\n"
        "        for (uint r = k + 1u; r < m_aug; r++) A[r * nt + k] = float2(0.0f);\n"
        "        for (uint j = k + 1u; j < nt; j++) {\n"
        "            float2 d = float2(0.0f);\n"
        "            for (uint r = k; r < m_aug; r++) d += cmul_conj_a(vr[k * 32u + r], A[r * nt + j]);\n"
        "            d *= beta;\n"
        "            for (uint r = k; r < m_aug; r++) A[r * nt + j] -= cmul(vr[k * 32u + r], d);\n"
        "            A[k * nt + j] = cmul(ph_a[k], A[k * nt + j]);\n"
        "        }\n"
        "    }\n"
        "    if (P.has_sinr != 0u) {\n"
        "        for (uint k = 0u; k < nt; k++) {\n"
        "            float r2 = A[k * nt + k].x * A[k * nt + k].x;\n"
        "            float snr = (nv > 0.0f) ? (max(r2 - nv, 0.0f) / nv) : r2;\n"
        "            if (!isfinite(snr)) record_err(err_buf, 1u);\n"
        "            sinr_out[ulong(sc) * ulong(nt) + ulong(k)] = snr;\n"
        "        }\n"
        "    }\n"
        "    const uint qm = P.sic_bits >> 1u;\n"
        "    for (uint m = 0u; m < P.n_sym; m++) {\n"
        "        const ulong yb = (ulong(sc) * ulong(P.n_sym) + ulong(m)) * ulong(nr);\n"
        "        for (uint r = 0u; r < nr; r++) {\n"
        "            bvec[r] = ld_c32(y, yb + ulong(r));\n"
        "            if (!isfinite(bvec[r].x) || !isfinite(bvec[r].y)) { record_err(err_buf, 1u); return; }\n"
        "        }\n"
        "        for (uint r = nr; r < m_aug; r++) bvec[r] = float2(0.0f);\n"
        "        for (uint k = 0u; k < nt; k++) {\n"
        "            float2 d = float2(0.0f);\n"
        "            for (uint r = k; r < m_aug; r++) d += cmul_conj_a(vr[k * 32u + r], bvec[r]);\n"
        "            d *= beta_a[k];\n"
        "            for (uint r = k; r < m_aug; r++) bvec[r] -= cmul(vr[k * 32u + r], d);\n"
        "            bvec[k] = cmul(ph_a[k], bvec[k]);\n"
        "        }\n"
        "        float2 xc[16];\n"
        "        const ulong xb = (ulong(sc) * ulong(P.n_sym) + ulong(m)) * ulong(nt);\n"
        "        for (int k = int(nt) - 1; k >= 0; k--) {\n"
        "            float2 s = bvec[k];\n"
        "            for (uint j = uint(k) + 1u; j < nt; j++) s -= cmul(A[uint(k) * nt + j], xc[j]);\n"
        "            float2 xh = s * (1.0f / A[uint(k) * nt + uint(k)].x);\n"
        "            if (!isfinite(xh.x) || !isfinite(xh.y)) record_err(err_buf, 1u);\n"
        "            st_c32(x_out, xb + ulong(k), xh);\n"
        "            xc[k] = (P.sic_bits > 0u) ? float2(pam_slice_gpu(xh.x, qm, P.qscale),\n"
        "                                               pam_slice_gpu(xh.y, qm, P.qscale)) : xh;\n"
        "        }\n"
        "    }\n"
        "}\n";
}

static NSString *comm_metal_source_part3(void)
{
    return @
        "// Pillar 4a: Single-dispatch TG-resident QC-LDPC Min-Sum BP (max_row_deg <= 23).\n"
        "// Compressed check-node state (min1, min2, meta) keeps Z <= 128 100% in TG SRAM\n"
        "// and keeps post[] in TG SRAM up to Z = 256 with hardware early syndrome exit!\n"
        "kernel void comm_ldpc_tg_f32(\n"
        "    device const float *llr_in [[buffer(0)]],\n"
        "    device float *llr_out [[buffer(1)]],\n"
        "    device uchar *bits_out [[buffer(2)]],\n"
        "    device uint *iters_out [[buffer(3)]],\n"
        "    device uchar *conv_out [[buffer(4)]],\n"
        "    device const uint *g_meta [[buffer(5)]],\n"
        "    device float *cnu_f_priv [[buffer(6)]],\n"
        "    device uint *cnu_u_priv [[buffer(7)]],\n"
        "    device atomic_uint *err_buf [[buffer(8)]],\n"
        "    device atomic_uint *cnt_buf [[buffer(9)]],\n"
        "    constant LdpcP &P [[buffer(10)]],\n"
        "    threadgroup uint *sm_raw [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.b_count) return;\n"
        "    const uint b = P.b_start + tgid;\n"
        "    const uint mb = P.mb, nb = P.nb, Z = P.z, ne = P.n_edges;\n"
        "    const uint n_code = nb * Z;\n"
        "    const ulong lin_base = ulong(b) * ulong(n_code);\n"
        "    // g_meta packed layout:\n"
        "    //   row_ptr[mb+1], row_col[ne], row_shift[ne], edge_row[ne], edge_rpos[ne],\n"
        "    //   col_ptr[nb+1], col_edge[ne]\n"
        "    device const uint *row_ptr = g_meta;\n"
        "    device const uint *row_col = row_ptr + (mb + 1u);\n"
        "    device const uint *row_shift = row_col + ne;\n"
        "    device const uint *edge_row = row_shift + ne;\n"
        "    device const uint *edge_rpos = edge_row + ne;\n"
        "    device const uint *col_ptr = edge_rpos + ne;\n"
        "    device const uint *col_edge = col_ptr + (nb + 1u);\n"
        "\n"
        "    threadgroup atomic_uint *tg_syn = (threadgroup atomic_uint *)sm_raw;\n"
        "    threadgroup float *post = (threadgroup float *)(sm_raw + 4u);\n"
        "    threadgroup float *tg_m1 = post + n_code;\n"
        "    threadgroup float *tg_m2 = tg_m1 + (mb * Z);\n"
        "    threadgroup uint *tg_mt = (threadgroup uint *)(tg_m2 + (mb * Z));\n"
        "    const ulong cnu_off = ulong(tgid) * ulong(mb * Z);\n"
        "    device float *dv_m1 = cnu_f_priv + (cnu_off << 1ul);\n"
        "    device float *dv_m2 = dv_m1 + ulong(mb * Z);\n"
        "    device uint *dv_mt = cnu_u_priv + cnu_off;\n"
        "\n"
        "    bool bad_in = false;\n"
        "    for (uint i = tid; i < n_code; i += tg_sz) {\n"
        "        float v = llr_in[lin_base + ulong(i)];\n"
        "        if (!isfinite(v)) bad_in = true;\n"
        "        post[i] = v;\n"
        "    }\n"
        "    if (tid == 0u) atomic_store_explicit(tg_syn, 0u, memory_order_relaxed);\n"
        "    if (bad_in) record_err(err_buf, 1u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Propagate input NaN uniformly so all threads skip cleanly.\n"
        "    if (bad_in) atomic_store_explicit(tg_syn, 2u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(tg_syn, memory_order_relaxed) == 2u) return;\n"
        "\n"
        "    uint it_done = 0u;\n"
        "    uint conv = 0u;\n"
        "    if (P.early_exit != 0u) {\n"
        "        if (tid == 0u) atomic_store_explicit(tg_syn, 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        bool fail = false;\n"
        "        for (uint z = tid; z < Z && !fail; z += tg_sz) {\n"
        "            for (uint r = 0u; r < mb; r++) {\n"
        "                uint acc = 0u;\n"
        "                uint es = row_ptr[r], ee = row_ptr[r + 1u];\n"
        "                for (uint e = es; e < ee; e++) {\n"
        "                    uint v = z + row_shift[e];\n"
        "                    if (v >= Z) v -= Z;\n"
        "                    acc ^= (post[row_col[e] * Z + v] < 0.0f) ? 1u : 0u;\n"
        "                }\n"
        "                if (acc != 0u) { fail = true; break; }\n"
        "            }\n"
        "        }\n"
        "        if (fail) atomic_store_explicit(tg_syn, 1u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(tg_syn, memory_order_relaxed) == 0u) conv = 1u;\n"
        "    }\n"
        "\n"
        "    if (conv == 0u) {\n"
        "        for (uint it = 1u; it <= P.max_iters; it++) {\n"
        "            // CNU: compute compressed (min1, min2, meta) per (r, z).\n"
        "            for (uint z = tid; z < Z; z += tg_sz) {\n"
        "                for (uint r = 0u; r < mb; r++) {\n"
        "                    uint rz = r * Z + z;\n"
        "                    float om1 = 0.0f, om2 = 0.0f;\n"
        "                    uint omt = 0u;\n"
        "                    if (it > 1u) {\n"
        "                        if (P.cnu_in_tg != 0u) { om1 = tg_m1[rz]; om2 = tg_m2[rz]; omt = tg_mt[rz]; }\n"
        "                        else { om1 = dv_m1[rz]; om2 = dv_m2[rz]; omt = dv_mt[rz]; }\n"
        "                    }\n"
        "                    uint o_arg = omt >> 24u;\n"
        "                    uint o_ts = (omt >> 23u) & 1u;\n"
        "                    float min1 = INFINITY, min2 = INFINITY;\n"
        "                    uint arg1 = 0u, smask = 0u, tsgn = 0u;\n"
        "                    uint es = row_ptr[r], ee = row_ptr[r + 1u];\n"
        "                    uint deg = ee - es;\n"
        "                    for (uint d = 0u; d < deg; d++) {\n"
        "                        uint e = es + d;\n"
        "                        uint v = z + row_shift[e];\n"
        "                        if (v >= Z) v -= Z;\n"
        "                        float old = 0.0f;\n"
        "                        if (it > 1u) {\n"
        "                            float om = (d == o_arg) ? om2 : om1;\n"
        "                            uint os = o_ts ^ ((omt >> d) & 1u);\n"
        "                            old = (os != 0u) ? -om : om;\n"
        "                        }\n"
        "                        float qv = clamp(post[row_col[e] * Z + v] - old, -P.llr_clip, P.llr_clip);\n"
        "                        uint sgn = (qv < 0.0f) ? 1u : 0u;\n"
        "                        tsgn ^= sgn;\n"
        "                        smask |= (sgn << d);\n"
        "                        float mag = fabs(qv);\n"
        "                        if (mag < min1) { min2 = min1; min1 = mag; arg1 = d; }\n"
        "                        else if (mag < min2) { min2 = mag; }\n"
        "                    }\n"
        "                    float sm1 = (P.is_oms != 0u) ? max(min1 - P.beta, 0.0f) : (P.alpha * min1);\n"
        "                    float sm2 = (P.is_oms != 0u) ? max(min2 - P.beta, 0.0f) : (P.alpha * min2);\n"
        "                    uint nmt = (arg1 << 24u) | (tsgn << 23u) | smask;\n"
        "                    if (P.cnu_in_tg != 0u) { tg_m1[rz] = sm1; tg_m2[rz] = sm2; tg_mt[rz] = nmt; }\n"
        "                    else { dv_m1[rz] = sm1; dv_m2[rz] = sm2; dv_mt[rz] = nmt; }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(P.cnu_in_tg != 0u ? mem_flags::mem_threadgroup\n"
        "                                                  : (mem_flags::mem_device | mem_flags::mem_threadgroup));\n"
        "            // VNU: reconstruct c2v messages and update post[c, v].\n"
        "            for (uint v = tid; v < Z; v += tg_sz) {\n"
        "                for (uint c = 0u; c < nb; c++) {\n"
        "                    uint idx = c * Z + v;\n"
        "                    float acc = llr_in[lin_base + ulong(idx)];\n"
        "                    uint cs = col_ptr[c], ce = col_ptr[c + 1u];\n"
        "                    for (uint k = cs; k < ce; k++) {\n"
        "                        uint e = col_edge[k];\n"
        "                        uint sh = row_shift[e];\n"
        "                        uint zi = (v >= sh) ? (v - sh) : (v + Z - sh);\n"
        "                        uint r = edge_row[e];\n"
        "                        uint pos = edge_rpos[e];\n"
        "                        uint rz = r * Z + zi;\n"
        "                        float m1 = (P.cnu_in_tg != 0u) ? tg_m1[rz] : dv_m1[rz];\n"
        "                        float m2 = (P.cnu_in_tg != 0u) ? tg_m2[rz] : dv_m2[rz];\n"
        "                        uint mt = (P.cnu_in_tg != 0u) ? tg_mt[rz] : dv_mt[rz];\n"
        "                        float mg = (pos == (mt >> 24u)) ? m2 : m1;\n"
        "                        uint sg = ((mt >> 23u) ^ (mt >> pos)) & 1u;\n"
        "                        acc += (sg != 0u) ? -mg : mg;\n"
        "                    }\n"
        "                    post[idx] = acc;\n"
        "                }\n"
        "            }\n"
        "            if (tid == 0u) atomic_store_explicit(tg_syn, 0u, memory_order_relaxed);\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            it_done = it;\n"
        "            if (P.early_exit != 0u || it == P.max_iters) {\n"
        "                bool fail = false;\n"
        "                for (uint z = tid; z < Z && !fail; z += tg_sz) {\n"
        "                    for (uint r = 0u; r < mb; r++) {\n"
        "                        uint acc = 0u;\n"
        "                        uint es = row_ptr[r], ee = row_ptr[r + 1u];\n"
        "                        for (uint e = es; e < ee; e++) {\n"
        "                            uint v = z + row_shift[e];\n"
        "                            if (v >= Z) v -= Z;\n"
        "                            acc ^= (post[row_col[e] * Z + v] < 0.0f) ? 1u : 0u;\n"
        "                        }\n"
        "                        if (acc != 0u) { fail = true; break; }\n"
        "                    }\n"
        "                }\n"
        "                if (fail) atomic_store_explicit(tg_syn, 1u, memory_order_relaxed);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (atomic_load_explicit(tg_syn, memory_order_relaxed) == 0u) {\n"
        "                    conv = 1u;\n"
        "                    if (P.early_exit != 0u) break;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    for (uint i = tid; i < n_code; i += tg_sz) {\n"
        "        float v = post[i];\n"
        "        if (!isfinite(v)) record_err(err_buf, 1u);\n"
        "        if (P.has_llr_out != 0u) llr_out[lin_base + ulong(i)] = v;\n"
        "    }\n"
        "    if (P.has_bits_out != 0u) {\n"
        "        uint n_bytes = (n_code + 7u) >> 3u;\n"
        "        ulong bb = ulong(b) * ulong(n_bytes);\n"
        "        for (uint bi = tid; bi < n_bytes; bi += tg_sz) {\n"
        "            uint base_i = bi << 3u;\n"
        "            uchar byte = 0u;\n"
        "            for (uint k = 0u; k < 8u && base_i + k < n_code; k++) {\n"
        "                if (post[base_i + k] < 0.0f) byte |= uchar(1u << k);\n"
        "            }\n"
        "            bits_out[bb + ulong(bi)] = byte;\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (P.has_iters_out != 0u) iters_out[b] = it_done;\n"
        "        if (P.has_conv_out != 0u) conv_out[b] = uchar(conv);\n"
        "        atomic_fetch_add_explicit(cnt_buf, it_done, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(cnt_buf + 1u, conv, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 4b: General uncompressed QC-LDPC fallback (arbitrary row degree or large N).\n"
        "kernel void comm_ldpc_gen_f32(\n"
        "    device const float *llr_in [[buffer(0)]],\n"
        "    device float *llr_out [[buffer(1)]],\n"
        "    device uchar *bits_out [[buffer(2)]],\n"
        "    device uint *iters_out [[buffer(3)]],\n"
        "    device uchar *conv_out [[buffer(4)]],\n"
        "    device const uint *g_meta [[buffer(5)]],\n"
        "    device float *post_priv [[buffer(6)]],\n"
        "    device float *c2v_priv [[buffer(7)]],\n"
        "    device atomic_uint *err_buf [[buffer(8)]],\n"
        "    device atomic_uint *cnt_buf [[buffer(9)]],\n"
        "    constant LdpcP &P [[buffer(10)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.b_count) return;\n"
        "    const uint b = P.b_start + tgid;\n"
        "    const uint mb = P.mb, nb = P.nb, Z = P.z, ne = P.n_edges;\n"
        "    const uint n_code = nb * Z;\n"
        "    const ulong lin_base = ulong(b) * ulong(n_code);\n"
        "    device const uint *row_ptr = g_meta;\n"
        "    device const uint *row_col = row_ptr + (mb + 1u);\n"
        "    device const uint *row_shift = row_col + ne;\n"
        "    device const uint *edge_row = row_shift + ne;\n"
        "    device const uint *edge_rpos = edge_row + ne;\n"
        "    device const uint *col_ptr = edge_rpos + ne;\n"
        "    device const uint *col_edge = col_ptr + (nb + 1u);\n"
        "    device float *post = post_priv + ulong(tgid) * ulong(n_code);\n"
        "    device float *c2v = c2v_priv + ulong(tgid) * ulong(ne * Z);\n"
        "    threadgroup atomic_uint tg_syn;\n"
        "    bool bad_in = false;\n"
        "    for (uint i = tid; i < n_code; i += tg_sz) {\n"
        "        float v = llr_in[lin_base + ulong(i)];\n"
        "        if (!isfinite(v)) bad_in = true;\n"
        "        post[i] = v;\n"
        "    }\n"
        "    for (uint i = tid; i < ne * Z; i += tg_sz) c2v[i] = 0.0f;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_syn, 0u, memory_order_relaxed);\n"
        "    if (bad_in) record_err(err_buf, 1u);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (bad_in) atomic_store_explicit(&tg_syn, 2u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_syn, memory_order_relaxed) == 2u) return;\n"
        "    uint it_done = 0u, conv = 0u;\n"
        "    if (P.early_exit != 0u) {\n"
        "        if (tid == 0u) atomic_store_explicit(&tg_syn, 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        bool fail = false;\n"
        "        for (uint z = tid; z < Z && !fail; z += tg_sz) {\n"
        "            for (uint r = 0u; r < mb; r++) {\n"
        "                uint acc = 0u;\n"
        "                for (uint e = row_ptr[r]; e < row_ptr[r + 1u]; e++) {\n"
        "                    uint v = z + row_shift[e]; if (v >= Z) v -= Z;\n"
        "                    acc ^= (post[row_col[e] * Z + v] < 0.0f) ? 1u : 0u;\n"
        "                }\n"
        "                if (acc != 0u) { fail = true; break; }\n"
        "            }\n"
        "        }\n"
        "        if (fail) atomic_store_explicit(&tg_syn, 1u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&tg_syn, memory_order_relaxed) == 0u) conv = 1u;\n"
        "    }\n"
        "    if (conv == 0u) {\n"
        "        for (uint it = 1u; it <= P.max_iters; it++) {\n"
        "            for (uint z = tid; z < Z; z += tg_sz) {\n"
        "                for (uint r = 0u; r < mb; r++) {\n"
        "                    uint es = row_ptr[r], ee = row_ptr[r + 1u];\n"
        "                    float min1 = INFINITY, min2 = INFINITY;\n"
        "                    uint arg1 = es, tsgn = 0u;\n"
        "                    for (uint e = es; e < ee; e++) {\n"
        "                        uint v = z + row_shift[e]; if (v >= Z) v -= Z;\n"
        "                        float qv = clamp(post[row_col[e] * Z + v] - c2v[e * Z + z], -P.llr_clip, P.llr_clip);\n"
        "                        c2v[e * Z + z] = qv;\n"
        "                        tsgn ^= (qv < 0.0f) ? 1u : 0u;\n"
        "                        float mag = fabs(qv);\n"
        "                        if (mag < min1) { min2 = min1; min1 = mag; arg1 = e; }\n"
        "                        else if (mag < min2) { min2 = mag; }\n"
        "                    }\n"
        "                    float sm1 = (P.is_oms != 0u) ? max(min1 - P.beta, 0.0f) : (P.alpha * min1);\n"
        "                    float sm2 = (P.is_oms != 0u) ? max(min2 - P.beta, 0.0f) : (P.alpha * min2);\n"
        "                    for (uint e = es; e < ee; e++) {\n"
        "                        uint sg = tsgn ^ ((c2v[e * Z + z] < 0.0f) ? 1u : 0u);\n"
        "                        float mg = (e == arg1) ? sm2 : sm1;\n"
        "                        c2v[e * Z + z] = (sg != 0u) ? -mg : mg;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            for (uint v = tid; v < Z; v += tg_sz) {\n"
        "                for (uint c = 0u; c < nb; c++) {\n"
        "                    uint idx = c * Z + v;\n"
        "                    float acc = llr_in[lin_base + ulong(idx)];\n"
        "                    for (uint k = col_ptr[c]; k < col_ptr[c + 1u]; k++) {\n"
        "                        uint e = col_edge[k], sh = row_shift[e];\n"
        "                        uint zi = (v >= sh) ? (v - sh) : (v + Z - sh);\n"
        "                        acc += c2v[e * Z + zi];\n"
        "                    }\n"
        "                    post[idx] = acc;\n"
        "                }\n"
        "            }\n"
        "            if (tid == 0u) atomic_store_explicit(&tg_syn, 0u, memory_order_relaxed);\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            it_done = it;\n"
        "            if (P.early_exit != 0u || it == P.max_iters) {\n"
        "                bool fail = false;\n"
        "                for (uint z = tid; z < Z && !fail; z += tg_sz) {\n"
        "                    for (uint r = 0u; r < mb; r++) {\n"
        "                        uint acc = 0u;\n"
        "                        for (uint e = row_ptr[r]; e < row_ptr[r + 1u]; e++) {\n"
        "                            uint v = z + row_shift[e]; if (v >= Z) v -= Z;\n"
        "                            acc ^= (post[row_col[e] * Z + v] < 0.0f) ? 1u : 0u;\n"
        "                        }\n"
        "                        if (acc != 0u) { fail = true; break; }\n"
        "                    }\n"
        "                }\n"
        "                if (fail) atomic_store_explicit(&tg_syn, 1u, memory_order_relaxed);\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (atomic_load_explicit(&tg_syn, memory_order_relaxed) == 0u) {\n"
        "                    conv = 1u;\n"
        "                    if (P.early_exit != 0u) break;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint i = tid; i < n_code; i += tg_sz) {\n"
        "        float v = post[i];\n"
        "        if (!isfinite(v)) record_err(err_buf, 1u);\n"
        "        if (P.has_llr_out != 0u) llr_out[lin_base + ulong(i)] = v;\n"
        "    }\n"
        "    if (P.has_bits_out != 0u) {\n"
        "        uint n_bytes = (n_code + 7u) >> 3u;\n"
        "        ulong bb = ulong(b) * ulong(n_bytes);\n"
        "        for (uint bi = tid; bi < n_bytes; bi += tg_sz) {\n"
        "            uint base_i = bi << 3u;\n"
        "            uchar byte = 0u;\n"
        "            for (uint k = 0u; k < 8u && base_i + k < n_code; k++) {\n"
        "                if (post[base_i + k] < 0.0f) byte |= uchar(1u << k);\n"
        "            }\n"
        "            bits_out[bb + ulong(bi)] = byte;\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (P.has_iters_out != 0u) iters_out[b] = it_done;\n"
        "        if (P.has_conv_out != 0u) conv_out[b] = uchar(conv);\n"
        "        atomic_fetch_add_explicit(cnt_buf, it_done, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(cnt_buf + 1u, conv, memory_order_relaxed);\n"
        "    }\n"
        "}\n";
}

static NSString *comm_metal_source_part4(void)
{
    return @
        "// Pillar 5: Single-SIMDgroup (32 threads, ZERO TG barriers) 5G NR Polar SC/SCL.\n"
        "// Handles N in {64..1024}, L in {1, 2, 4, 8}, MINSUM (exact Rate-0/Rep) &\n"
        "// EXACT_F, plus 3GPP CRC-11 / CRC-24C list selection inside ONE kernel!\n"
        "static inline float p_f_exact(float a, float b) {\n"
        "    float mag = min(fabs(a), fabs(b));\n"
        "    float sgn = ((a < 0.0f) != (b < 0.0f)) ? -1.0f : 1.0f;\n"
        "    float apb = fabs(a + b), amb = fabs(a - b);\n"
        "    float c1 = (apb < 30.0f) ? precise::log(1.0f + precise::exp(-apb)) : 0.0f;\n"
        "    float c2 = (amb < 30.0f) ? precise::log(1.0f + precise::exp(-amb)) : 0.0f;\n"
        "    return sgn * mag + c1 - c2;\n"
        "}\n"
        "static inline float p_pm_pen(float llr, uint bit, uint exact_f) {\n"
        "    float x = (bit == 0u) ? llr : -llr;\n"
        "    if (exact_f == 0u) return (x < 0.0f) ? -x : 0.0f;\n"
        "    float ax = fabs(x);\n"
        "    return ((x < 0.0f) ? -x : 0.0f) + ((ax < 30.0f) ? precise::log(1.0f + precise::exp(-ax)) : 0.0f);\n"
        "}\n"
        "static inline uint p_get_beta(threadgroup const uint *bw, uint pos) {\n"
        "    return (bw[pos >> 5u] >> (pos & 31u)) & 1u;\n"
        "}\n"
        "static inline void p_set_beta_small(threadgroup uint *bw, uint sz, uint val_bit) {\n"
        "    uint mask = ((1u << sz) - 1u) << sz;\n"
        "    uint bits = val_bit != 0u ? mask : 0u;\n"
        "    bw[0] = (bw[0] & ~mask) | bits;\n"
        "}\n"
        "kernel void comm_polar_scl_f32(\n"
        "    device const float *llr_in [[buffer(0)]],\n"
        "    device const uchar *frozen_mask [[buffer(1)]],\n"
        "    device uchar *u_hat_out [[buffer(2)]],\n"
        "    device float *pm_out [[buffer(3)]],\n"
        "    device uchar *crc_out [[buffer(4)]],\n"
        "    device float *top_priv [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]],\n"
        "    device atomic_uint *cnt_buf [[buffer(7)]],\n"
        "    constant PolarP &P [[buffer(8)]],\n"
        "    threadgroup uint *sm_raw [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    if (tgid >= P.b_count) return;\n"
        "    const uint b = P.b_start + tgid;\n"
        "    const uint N = P.n_bits;\n"
        "    const uint n_log = P.n_log;\n"
        "    const uint L = P.list_size;\n"
        "    const uint a_stride = (P.top_in_priv != 0u) ? (N >> 1u) : N;\n"
        "    const uint b_words = N >> 4u; // 2*N bits / 32\n"
        "    const uint u_words = N >> 5u; // N bits / 32\n"
        "    const ulong lin_base = ulong(b) * ulong(N);\n"
        "\n"
        "    // Partition dynamic TG buffer cleanly on 4-byte boundaries:\n"
        "    //   alpha_tg[L * a_stride] (float)\n"
        "    //   beta_tg[L * b_words], beta_tmp[L * b_words] (uint)\n"
        "    //   u_tg[L * u_words],    u_tmp[L * u_words]    (uint)\n"
        "    //   pm[8] (float), a_ptr[8*12] (uchar -> 24 uints), a_ptr_tmp[24 uints]\n"
        "    //   f_prefix[(N+2)/2 uints of ushort]\n"
        "    //   misc[8 uints]: [0]=bad_in, [1]=active_l, [2..5]=scratch\n"
        "    threadgroup float *alpha_tg = (threadgroup float *)sm_raw;\n"
        "    threadgroup uint *beta_tg = sm_raw + (L * a_stride);\n"
        "    threadgroup uint *beta_tmp = beta_tg + (L * b_words);\n"
        "    threadgroup uint *u_tg = beta_tmp + (L * b_words);\n"
        "    threadgroup uint *u_tmp = u_tg + (L * u_words);\n"
        "    threadgroup float *pm = (threadgroup float *)(u_tmp + (L * u_words));\n"
        "    threadgroup uchar *a_ptr = (threadgroup uchar *)(pm + 8u);\n"
        "    threadgroup uchar *a_ptr_tmp = a_ptr + 96u;\n"
        "    threadgroup ushort *f_pref = (threadgroup ushort *)(a_ptr_tmp + 96u);\n"
        "    threadgroup float *rep_p0 = (threadgroup float *)(f_pref + (N + 2u));\n"
        "    threadgroup float *rep_p1 = rep_p0 + 8u;\n"
        "    device float *top_a = top_priv + ulong(tgid) * ulong(L * (N >> 1u));\n"
        "\n"
        "    // Check input finiteness and validate CRC info bit count.\n"
        "    bool bad = false;\n"
        "    for (uint i = sgl; i < N; i += 32u) {\n"
        "        if (!isfinite(llr_in[lin_base + ulong(i)])) bad = true;\n"
        "    }\n"
        "    if (simd_any(bad)) {\n"
        "        if (sgl == 0u) record_err(err_buf, 1u);\n"
        "        return;\n"
        "    }\n"
        "    if (sgl == 0u) {\n"
        "        ushort acc = 0u;\n"
        "        f_pref[0] = 0u;\n"
        "        for (uint i = 0u; i < N; i++) {\n"
        "            if (frozen_mask[i] == 0u) acc++;\n"
        "            f_pref[i + 1u] = acc;\n"
        "        }\n"
        "        pm[0] = 0.0f;\n"
        "        for (uint s = 0u; s <= n_log; s++) a_ptr[s] = 0u;\n"
        "    }\n"
        "    for (uint i = sgl; i < L * u_words; i += 32u) u_tg[i] = 0u;\n"
        "    for (uint i = sgl; i < L * b_words; i += 32u) beta_tg[i] = 0u;\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint k_total = uint(f_pref[N]);\n"
        "    uint crc_len = (P.crc_kind == 1u) ? 11u : ((P.crc_kind == 2u) ? 24u : 0u);\n"
        "    if (P.crc_kind != 0u && k_total <= crc_len) {\n"
        "        if (sgl == 0u) record_err(err_buf, 2u);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    uint active_l = 1u;\n"
        "    uint st_stage[12], st_base[12], st_state[12];\n"
        "    int sp = 0;\n"
        "    st_stage[0] = n_log; st_base[0] = 0u; st_state[0] = 0u;\n"
        "\n"
        "#define LD_ALPHA(PATH, STG, IDX) \\\n"
        "    (((STG) == n_log) ? llr_in[lin_base + ulong((IDX))] : \\\n"
        "     ((P.top_in_priv != 0u && (STG) == n_log - 1u) ? top_a[ulong(a_ptr[(PATH) * 12u + (STG)]) * ulong(N >> 1u) + ulong((IDX))] : \\\n"
        "      alpha_tg[uint(a_ptr[(PATH) * 12u + (STG)]) * a_stride + (1u << (STG)) + (IDX)]))\n"
        "#define ST_ALPHA(PATH, STG, IDX, VAL) do { \\\n"
        "        if (P.top_in_priv != 0u && (STG) == n_log - 1u) \\\n"
        "            top_a[ulong((PATH)) * ulong(N >> 1u) + ulong((IDX))] = (VAL); \\\n"
        "        else \\\n"
        "            alpha_tg[(PATH) * a_stride + (1u << (STG)) + (IDX)] = (VAL); \\\n"
        "    } while (0)\n"
        "\n"
        "    while (sp >= 0) {\n"
        "        uint stg = st_stage[sp];\n"
        "        uint base = st_base[sp];\n"
        "        uint state = st_state[sp];\n"
        "        uint sz = 1u << stg;\n"
        "        if (state == 0u) {\n"
        "            uint unf = uint(f_pref[base + sz]) - uint(f_pref[base]);\n"
        "            // Exact Rate-0 shortcut (MINSUM).\n"
        "            if (P.exact_f == 0u && unf == 0u) {\n"
        "                for (uint l = 0u; l < active_l; l++) {\n"
        "                    float pen = 0.0f;\n"
        "                    for (uint j = sgl; j < sz; j += 32u) {\n"
        "                        float v = LD_ALPHA(l, stg, j);\n"
        "                        if (v < 0.0f) pen -= v;\n"
        "                    }\n"
        "                    pen = simd_sum(pen);\n"
        "                    if (sgl == 0u) pm[l] += pen;\n"
        "                    if (sz >= 32u) {\n"
        "                        uint w0 = sz >> 5u;\n"
        "                        for (uint w = sgl; w < w0; w += 32u) beta_tg[l * b_words + w0 + w] = 0u;\n"
        "                    } else if (sgl == 0u) {\n"
        "                        p_set_beta_small(beta_tg + l * b_words, sz, 0u);\n"
        "                    }\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                sp--;\n"
        "                continue;\n"
        "            }\n"
        "            // Exact Rep shortcut (MINSUM) or Leaf (stg == 0).\n"
        "            bool is_rep = (P.exact_f == 0u && stg >= 1u && unf == 1u && frozen_mask[base + sz - 1u] == 0u);\n"
        "            if (is_rep || stg == 0u) {\n"
        "                if (!is_rep && frozen_mask[base] != 0u) {\n"
        "                    if (sgl < active_l) {\n"
        "                        float lv = LD_ALPHA(sgl, 0u, 0u);\n"
        "                        pm[sgl] += p_pm_pen(lv, 0u, P.exact_f);\n"
        "                        p_set_beta_small(beta_tg + sgl * b_words, 1u, 0u);\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    sp--;\n"
        "                    continue;\n"
        "                }\n"
        "                uint bit_idx = is_rep ? (base + sz - 1u) : base;\n"
        "                if (is_rep) {\n"
        "                    for (uint l = 0u; l < active_l; l++) {\n"
        "                        float p0 = 0.0f, p1 = 0.0f;\n"
        "                        for (uint j = sgl; j < sz; j += 32u) {\n"
        "                            float v = LD_ALPHA(l, stg, j);\n"
        "                            if (v < 0.0f) p0 -= v; else p1 += v;\n"
        "                        }\n"
        "                        p0 = simd_sum(p0); p1 = simd_sum(p1);\n"
        "                        if (sgl == 0u) { rep_p0[l] = pm[l] + p0; rep_p1[l] = pm[l] + p1; }\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                } else {\n"
        "                    if (sgl < active_l) {\n"
        "                        float lv = LD_ALPHA(sgl, 0u, 0u);\n"
        "                        rep_p0[sgl] = pm[sgl] + p_pm_pen(lv, 0u, P.exact_f);\n"
        "                        rep_p1[sgl] = pm[sgl] + p_pm_pen(lv, 1u, P.exact_f);\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                // Path doubling or 2*L -> L pruning!\n"
        "                if (active_l < L) {\n"
        "                    for (uint l = 0u; l < active_l; l++) {\n"
        "                        uint dl = l + active_l;\n"
        "                        for (uint w = sgl; w < b_words; w += 32u) beta_tg[dl * b_words + w] = beta_tg[l * b_words + w];\n"
        "                        for (uint w = sgl; w < u_words; w += 32u) u_tg[dl * u_words + w] = u_tg[l * u_words + w];\n"
        "                        if (sgl <= n_log) a_ptr[dl * 12u + sgl] = a_ptr[l * 12u + sgl];\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (sgl < active_l) {\n"
        "                        uint dl = sgl + active_l;\n"
        "                        pm[sgl] = rep_p0[sgl]; pm[dl] = rep_p1[sgl];\n"
        "                        u_tg[dl * u_words + (bit_idx >> 5u)] |= (1u << (bit_idx & 31u));\n"
        "                        if (sz < 32u) {\n"
        "                            p_set_beta_small(beta_tg + sgl * b_words, sz, 0u);\n"
        "                            p_set_beta_small(beta_tg + dl * b_words, sz, 1u);\n"
        "                        }\n"
        "                    }\n"
        "                    if (sz >= 32u) {\n"
        "                        uint w0 = sz >> 5u;\n"
        "                        for (uint l = 0u; l < active_l; l++) {\n"
        "                            uint dl = l + active_l;\n"
        "                            for (uint w = sgl; w < w0; w += 32u) {\n"
        "                                beta_tg[l * b_words + w0 + w] = 0u;\n"
        "                                beta_tg[dl * b_words + w0 + w] = 0xFFFFFFFFu;\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    active_l <<= 1u;\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                } else {\n"
        "                    // Select top L of 2*L candidates deterministically on thread 0.\n"
        "                    uint par_arr[8], bit_arr[8];\n"
        "                    float new_pm[8];\n"
        "                    float cpm[16];\n"
        "                    uint ord[16];\n"
        "                    for (uint l = 0u; l < L; l++) {\n"
        "                        cpm[2u * l] = rep_p0[l]; cpm[2u * l + 1u] = rep_p1[l];\n"
        "                        ord[2u * l] = 2u * l; ord[2u * l + 1u] = 2u * l + 1u;\n"
        "                    }\n"
        "                    for (uint i = 0u; i < L; i++) {\n"
        "                        uint best = i;\n"
        "                        for (uint j = i + 1u; j < 2u * L; j++) {\n"
        "                            uint oi = ord[best], oj = ord[j];\n"
        "                            if (cpm[oj] < cpm[oi] || (cpm[oj] == cpm[oi] && oj < oi)) best = j;\n"
        "                        }\n"
        "                        uint t = ord[i]; ord[i] = ord[best]; ord[best] = t;\n"
        "                        par_arr[i] = ord[i] >> 1u;\n"
        "                        bit_arr[i] = ord[i] & 1u;\n"
        "                        new_pm[i] = cpm[ord[i]];\n"
        "                    }\n"
        "                    for (uint nl = 0u; nl < L; nl++) {\n"
        "                        uint par = par_arr[nl];\n"
        "                        for (uint w = sgl; w < b_words; w += 32u) beta_tmp[nl * b_words + w] = beta_tg[par * b_words + w];\n"
        "                        for (uint w = sgl; w < u_words; w += 32u) u_tmp[nl * u_words + w] = u_tg[par * u_words + w];\n"
        "                        if (sgl <= n_log) a_ptr_tmp[nl * 12u + sgl] = a_ptr[par * 12u + sgl];\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    for (uint nl = 0u; nl < L; nl++) {\n"
        "                        for (uint w = sgl; w < b_words; w += 32u) beta_tg[nl * b_words + w] = beta_tmp[nl * b_words + w];\n"
        "                        for (uint w = sgl; w < u_words; w += 32u) u_tg[nl * u_words + w] = u_tmp[nl * u_words + w];\n"
        "                        if (sgl <= n_log) a_ptr[nl * 12u + sgl] = a_ptr_tmp[nl * 12u + sgl];\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    if (sgl < L) {\n"
        "                        pm[sgl] = new_pm[sgl];\n"
        "                        if (bit_arr[sgl] != 0u) u_tg[sgl * u_words + (bit_idx >> 5u)] |= (1u << (bit_idx & 31u));\n"
        "                        if (sz < 32u) p_set_beta_small(beta_tg + sgl * b_words, sz, bit_arr[sgl]);\n"
        "                    }\n"
        "                    if (sz >= 32u) {\n"
        "                        uint w0 = sz >> 5u;\n"
        "                        for (uint nl = 0u; nl < L; nl++) {\n"
        "                            uint fill = bit_arr[nl] != 0u ? 0xFFFFFFFFu : 0u;\n"
        "                            for (uint w = sgl; w < w0; w += 32u) beta_tg[nl * b_words + w0 + w] = fill;\n"
        "                        }\n"
        "                    }\n"
        "                    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                sp--;\n"
        "                continue;\n"
        "            }\n"
        "            // Internal node: compute left f-stage across active paths.\n"
        "            uint hsz = sz >> 1u;\n"
        "            for (uint l = 0u; l < active_l; l++) {\n"
        "                for (uint j = sgl; j < hsz; j += 32u) {\n"
        "                    float a = LD_ALPHA(l, stg, j);\n"
        "                    float bb = LD_ALPHA(l, stg, j + hsz);\n"
        "                    float fv;\n"
        "                    if (P.exact_f == 0u) {\n"
        "                        float m = min(fabs(a), fabs(bb));\n"
        "                        fv = ((a < 0.0f) != (bb < 0.0f)) ? -m : m;\n"
        "                    } else {\n"
        "                        fv = p_f_exact(a, bb);\n"
        "                    }\n"
        "                    ST_ALPHA(l, stg - 1u, j, fv);\n"
        "                }\n"
        "                if (sgl == 0u) a_ptr[l * 12u + (stg - 1u)] = uchar(l);\n"
        "            }\n"
        "            if (P.top_in_priv != 0u && stg == n_log) {\n"
        "                simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            } else {\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            st_state[sp] = 1u;\n"
        "            sp++;\n"
        "            st_stage[sp] = stg - 1u; st_base[sp] = base; st_state[sp] = 0u;\n"
        "        } else if (state == 1u) {\n"
        "            uint hsz = sz >> 1u;\n"
        "            // Save beta_L from stage (stg-1) into left half of stage stg.\n"
        "            if (hsz >= 32u) {\n"
        "                uint w_cnt = hsz >> 5u;\n"
        "                uint dst_w = sz >> 5u;\n"
        "                for (uint l = 0u; l < active_l; l++) {\n"
        "                    for (uint w = sgl; w < w_cnt; w += 32u) {\n"
        "                        beta_tg[l * b_words + dst_w + w] = beta_tg[l * b_words + w_cnt + w];\n"
        "                    }\n"
        "                }\n"
        "            } else if (sgl < active_l) {\n"
        "                threadgroup uint *bw = beta_tg + sgl * b_words;\n"
        "                uint bits = (bw[0] >> hsz) & ((1u << hsz) - 1u);\n"
        "                if (sz == 32u) {\n"
        "                    bw[1] = (bw[1] & 0xFFFF0000u) | bits;\n"
        "                } else {\n"
        "                    uint mask = ((1u << hsz) - 1u) << sz;\n"
        "                    bw[0] = (bw[0] & ~mask) | (bits << sz);\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            // Compute right g-stage using saved beta_L.\n"
        "            for (uint l = 0u; l < active_l; l++) {\n"
        "                for (uint j = sgl; j < hsz; j += 32u) {\n"
        "                    float a = LD_ALPHA(l, stg, j);\n"
        "                    float bb = LD_ALPHA(l, stg, j + hsz);\n"
        "                    uint bl = p_get_beta(beta_tg + l * b_words, sz + j);\n"
        "                    ST_ALPHA(l, stg - 1u, j, (bl != 0u ? -a : a) + bb);\n"
        "                }\n"
        "                if (sgl == 0u) a_ptr[l * 12u + (stg - 1u)] = uchar(l);\n"
        "            }\n"
        "            if (P.top_in_priv != 0u && stg == n_log) {\n"
        "                simdgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            } else {\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            st_state[sp] = 2u;\n"
        "            sp++;\n"
        "            st_stage[sp] = stg - 1u; st_base[sp] = base + hsz; st_state[sp] = 0u;\n"
        "        } else {\n"
        "            uint hsz = sz >> 1u;\n"
        "            // Combine beta_L (at sz..sz+hsz-1) and beta_R (at hsz..2*hsz-1).\n"
        "            if (hsz >= 32u) {\n"
        "                uint w_cnt = hsz >> 5u;\n"
        "                uint dst_w = sz >> 5u;\n"
        "                for (uint l = 0u; l < active_l; l++) {\n"
        "                    for (uint w = sgl; w < w_cnt; w += 32u) {\n"
        "                        uint br = beta_tg[l * b_words + w_cnt + w];\n"
        "                        beta_tg[l * b_words + dst_w + w] ^= br;\n"
        "                        beta_tg[l * b_words + dst_w + w_cnt + w] = br;\n"
        "                    }\n"
        "                }\n"
        "            } else if (sgl < active_l) {\n"
        "                threadgroup uint *bw = beta_tg + sgl * b_words;\n"
        "                uint br = (bw[0] >> hsz) & ((1u << hsz) - 1u);\n"
        "                if (sz == 32u) {\n"
        "                    uint bl = bw[1] & 0xFFFFu;\n"
        "                    bw[1] = (bl ^ br) | (br << 16u);\n"
        "                } else {\n"
        "                    uint m_h = (1u << hsz) - 1u;\n"
        "                    uint bl = (bw[0] >> sz) & m_h;\n"
        "                    uint comb = (bl ^ br) | (br << hsz);\n"
        "                    uint mask = ((1u << sz) - 1u) << sz;\n"
        "                    bw[0] = (bw[0] & ~mask) | (comb << sz);\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sp--;\n"
        "        }\n"
        "    }\n"
        "#undef LD_ALPHA\n"
        "#undef ST_ALPHA\n"
        "\n"
        "    // Final path selection (ascending PM + optional 3GPP CRC-11 / CRC-24C) on thread 0.\n"
        "    if (sgl == 0u) {\n"
        "        uint ord[8];\n"
        "        for (uint l = 0u; l < active_l; l++) ord[l] = l;\n"
        "        for (uint i = 0u; i < active_l; i++) {\n"
        "            uint best = i;\n"
        "            for (uint j = i + 1u; j < active_l; j++) {\n"
        "                uint oi = ord[best], oj = ord[j];\n"
        "                if (pm[oj] < pm[oi] || (pm[oj] == pm[oi] && oj < oi)) best = j;\n"
        "            }\n"
        "            uint t = ord[i]; ord[i] = ord[best]; ord[best] = t;\n"
        "        }\n"
        "        uint winner = ord[0];\n"
        "        uint crc_ok = (P.crc_kind == 0u) ? 1u : 0u;\n"
        "        if (P.crc_kind != 0u) {\n"
        "            uint poly = (P.crc_kind == 1u) ? COMM_CRC11_POLY : COMM_CRC24_POLY;\n"
        "            uint top = 1u << (crc_len - 1u);\n"
        "            uint mask = (1u << crc_len) - 1u;\n"
        "            for (uint oi = 0u; oi < active_l; oi++) {\n"
        "                uint l = ord[oi];\n"
        "                uint reg = 0u;\n"
        "                for (uint i = 0u; i < N; i++) {\n"
        "                    if (frozen_mask[i] != 0u) continue;\n"
        "                    uint bit = (u_tg[l * u_words + (i >> 5u)] >> (i & 31u)) & 1u;\n"
        "                    uint fb = (((reg & top) != 0u) ? 1u : 0u) ^ bit;\n"
        "                    reg = (reg << 1u) & mask;\n"
        "                    if (fb != 0u) reg ^= poly;\n"
        "                }\n"
        "                if (reg == 0u) { winner = l; crc_ok = 1u; break; }\n"
        "            }\n"
        "        }\n"
        "        float wpm = pm[winner];\n"
        "        if (!isfinite(wpm)) record_err(err_buf, 1u);\n"
        "        if (P.has_pm_out != 0u) pm_out[b] = wpm;\n"
        "        if (P.has_crc_out != 0u) crc_out[b] = uchar(crc_ok);\n"
        "        atomic_fetch_add_explicit(cnt_buf, crc_ok, memory_order_relaxed);\n"
        "        // Broadcast winner via pm[0] slot? Better: write packed bytes directly or broadcast via simd.\n"
        "        rep_p0[0] = as_type<float>(winner);\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint win = as_type<uint>(rep_p0[0]);\n"
        "    uint n_bytes = N >> 3u;\n"
        "    ulong ob = ulong(b) * ulong(n_bytes);\n"
        "    for (uint bi = sgl; bi < n_bytes; bi += 32u) {\n"
        "        uint w = u_tg[win * u_words + (bi >> 2u)];\n"
        "        u_hat_out[ob + ulong(bi)] = uchar((w >> ((bi & 3u) << 3u)) & 0xFFu);\n"
        "    }\n"
        "}\n";
}

static NSString *comm_metal_source(void)
{
    return [NSString stringWithFormat:@"%@%@%@%@", comm_metal_source_part1(),
                                      comm_metal_source_part2(),
                                      comm_metal_source_part3(),
                                      comm_metal_source_part4()];
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary, Precomputed Twiddles, & ARC Cache Cleanup
// ---------------------------------------------------------------------------

typedef struct comm_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLBuffer> tw_buf; // 4096 float2 twiddles exp(-i 2*pi*k / 4096)
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> finalize_summary;
    id<MTLComputePipelineState> ofdm_wiener_tab;
    id<MTLComputePipelineState> ofdm_rx_tg;
    id<MTLComputePipelineState> ofdm_rx_r16;
    id<MTLComputePipelineState> qam_demap;
    id<MTLComputePipelineState> mimo_mmse_small;
    id<MTLComputePipelineState> mimo_mmse_sg8;
    id<MTLComputePipelineState> mimo_mmse_sg16;
    id<MTLComputePipelineState> mimo_qrsic;
    id<MTLComputePipelineState> ldpc_tg;
    id<MTLComputePipelineState> ldpc_gen;
    id<MTLComputePipelineState> polar_scl;
    struct comm_gpu_cache *next;
} comm_gpu_cache;

static pthread_mutex_t g_comm_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static comm_gpu_cache *g_comm_cache_head = NULL;

static void clear_comm_cache(comm_gpu_cache *c)
{
    if (c == NULL) return;
    c->dev = nil;
    c->lib = nil;
    c->ro_dummy = nil;
    c->tw_buf = nil;
    c->zero_u32 = nil;
    c->finalize_summary = nil;
    c->ofdm_wiener_tab = nil;
    c->ofdm_rx_tg = nil;
    c->ofdm_rx_r16 = nil;
    c->qam_demap = nil;
    c->mimo_mmse_small = nil;
    c->mimo_mmse_sg8 = nil;
    c->mimo_mmse_sg16 = nil;
    c->mimo_qrsic = nil;
    c->ldpc_tg = nil;
    c->ldpc_gen = nil;
    c->polar_scl = nil;
}

static __attribute__((destructor)) void comm_gpu_cache_teardown(void)
{
    @autoreleasepool {
        pthread_mutex_lock(&g_comm_cache_lock);
        comm_gpu_cache *cur = g_comm_cache_head;
        g_comm_cache_head = NULL;
        while (cur != NULL) {
            comm_gpu_cache *nxt = cur->next;
            clear_comm_cache(cur);
            free(cur);
            cur = nxt;
        }
        pthread_mutex_unlock(&g_comm_cache_lock);
    }
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg != NULL && msz > 0u && msg[0] == '\0') {
            snprintf(msg, msz, "missing Metal kernel %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msz > 0u && msg[0] == '\0') {
        snprintf(msg, msz, "PSO build failed for %s: %s", name.UTF8String,
                 err != nil ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static comm_gpu_cache *get_comm_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msz)
{
    pthread_mutex_lock(&g_comm_cache_lock);
    for (comm_gpu_cache *c = g_comm_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_comm_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:comm_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_comm_cache_lock);
        return NULL;
    }
    comm_gpu_cache *n = (comm_gpu_cache *)calloc(1u, sizeof(comm_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating comm GPU cache");
        pthread_mutex_unlock(&g_comm_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) memset(n->ro_dummy.contents, 0, 256u);
    n->tw_buf = [dev newBufferWithLength:(size_t)BM_COMM_OFDM_MAX_FFT * 8u
                                 options:MTLResourceStorageModeShared];
    if (n->tw_buf != nil) {
        float *tw = (float *)n->tw_buf.contents;
        const double step = -COMM_TWO_PI / (double)BM_COMM_OFDM_MAX_FFT;
        for (uint32_t k = 0u; k < BM_COMM_OFDM_MAX_FFT; k++) {
            const double ang = step * (double)k;
            tw[2u * k] = (float)cos(ang);
            tw[2u * k + 1u] = (float)sin(ang);
        }
    }
    n->zero_u32 = make_pso(dev, lib, @"comm_zero_u32", msg, msz);
    n->finalize_summary =
        make_pso(dev, lib, @"comm_finalize_summary_f32", msg, msz);
    n->ofdm_wiener_tab =
        make_pso(dev, lib, @"comm_ofdm_wiener_tab_f32", msg, msz);
    n->ofdm_rx_tg = make_pso(dev, lib, @"comm_ofdm_rx_tg_f32", msg, msz);
    n->ofdm_rx_r16 = make_pso(dev, lib, @"comm_ofdm_rx_r16_f32", msg, msz);
    n->qam_demap = make_pso(dev, lib, @"comm_qam_demap_f32", msg, msz);
    n->mimo_mmse_small =
        make_pso(dev, lib, @"comm_mimo_mmse_small_f32", msg, msz);
    n->mimo_mmse_sg8 = make_pso(dev, lib, @"comm_mimo_mmse_sg8_f32", msg, msz);
    n->mimo_mmse_sg16 =
        make_pso(dev, lib, @"comm_mimo_mmse_sg16_f32", msg, msz);
    n->mimo_qrsic = make_pso(dev, lib, @"comm_mimo_qrsic_f32", msg, msz);
    n->ldpc_tg = make_pso(dev, lib, @"comm_ldpc_tg_f32", msg, msz);
    n->ldpc_gen = make_pso(dev, lib, @"comm_ldpc_gen_f32", msg, msz);
    n->polar_scl = make_pso(dev, lib, @"comm_polar_scl_f32", msg, msz);

    const int ok =
        (n->ro_dummy != nil && n->tw_buf != nil && n->zero_u32 != nil &&
         n->finalize_summary != nil && n->ofdm_wiener_tab != nil &&
         n->ofdm_rx_tg != nil && n->ofdm_rx_r16 != nil && n->qam_demap != nil &&
         n->mimo_mmse_small != nil && n->mimo_mmse_sg8 != nil &&
         n->mimo_mmse_sg16 != nil && n->mimo_qrsic != nil &&
         n->ldpc_tg != nil && n->ldpc_gen != nil && n->polar_scl != nil);
    if (!ok) {
        if (msg != NULL && msz > 0u && msg[0] == '\0') {
            snprintf(msg, msz, "failed to allocate Metal comm cache buffers");
        }
        clear_comm_cache(n);
        free(n);
        pthread_mutex_unlock(&g_comm_cache_lock);
        return NULL;
    }
    n->next = g_comm_cache_head;
    g_comm_cache_head = n;
    pthread_mutex_unlock(&g_comm_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    COMM_SC_PRIV_ERR = 0,   // uint32 err_flag[1]
    COMM_SC_PRIV_CNT = 1,   // uint32 cnt[4]
    COMM_SC_PRIV_SINK = 2,  // writable private sink for nil optional outputs
    COMM_SC_PRIV_WORK1 = 3, // Wiener p0 / LDPC cnu_f or post_priv / Polar top
    COMM_SC_PRIV_WORK2 = 4, // Wiener w_tab / LDPC cnu_u or c2v_priv
    COMM_SC_PRIV_COUNT = 5
};

enum {
    COMM_SC_SH_STAT = 0, // [0..15]: float summary[4], [16..31]: exact uint32 cnt[4]
    COMM_SC_SH_COUNT = 1
};

@interface BmCommScratch : NSObject {
  @public
    id<MTLBuffer> _priv[COMM_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[COMM_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmCommScratch
- (void)dealloc
{
    for (int i = 0; i < COMM_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < COMM_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmCommScratch *sc, id<MTLDevice> dev, int slot,
                       size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_priv[slot] == nil || sc->_priv[slot].length < need) {
        sc->_priv[slot] =
            [dev newBufferWithLength:need
                             options:MTLResourceStorageModePrivate];
    }
    return sc->_priv[slot] != nil;
}

static int ensure_sh(BmCommScratch *sc, id<MTLDevice> dev, int slot,
                     size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmCommScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmCommScratch *> *_slots;
}
- (BmCommScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmCommScratch *)sc;
@end

@implementation BmCommScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc { pthread_mutex_destroy(&_lock); }
- (BmCommScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmCommScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmCommScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmCommScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmCommScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle, Uploaded LDPC Graph, & Adaptive Hetero Engine
// ---------------------------------------------------------------------------

enum {
    COMM_OP_OFDM = 0,
    COMM_OP_QAM = 1,
    COMM_OP_MIMO = 2,
    COMM_OP_LDPC = 3,
    COMM_OP_POLAR = 4,
    COMM_OP_COUNT = 5
};

typedef struct comm_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    uint32_t wake_cnt;
    uint32_t imbal_cnt;
    uint64_t last_end_ns;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} comm_hetero_state;

struct bm_gpu_comm {
    bm_comm_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    comm_gpu_cache *cache;
    BmCommScratch *sync_scratch;
    BmCommScratchPool *encode_pool;
    float user_split_frac;
    comm_hetero_state hetero[COMM_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_comm_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static comm_gpu_cache *lazy_cache_build(bm_gpu_comm *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    comm_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_comm_build_lock);
    if (c->cache == NULL) {
        comm_gpu_cache *built = get_comm_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    comm_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_comm_build_lock);
    return out;
}

static comm_gpu_cache *lazy_cache_get(const bm_gpu_comm *ctx_in)
{
    return lazy_cache_build((bm_gpu_comm *)ctx_in, NULL, 0u);
}

struct bm_gpu_comm_ldpc_graph {
    id<MTLDevice> dev;
    bm_comm_ldpc_graph host;
    id<MTLBuffer> gpu_meta;
};

static bm_status wait_event_spin(bm_gpu_comm *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + COMM_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_comm *eng,
                                        id<MTLCommandBuffer> cb,
                                        int force_wait_ts, double *gpu_ns_out)
{
    if (force_wait_ts || gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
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
    bm_status st = wait_event_spin(eng, sig);
    if (st == BM_OK && cb.status == MTLCommandBufferStatusError) {
        return BM_ERR_GPU;
    }
    return st;
}

static bm_status summary_err_to_status(float err_code)
{
    if (err_code == 1.0f) return BM_ERR_NONFINITE;
    if (err_code == 2.0f) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * COMM_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else if (cur >= *slot) {
        *slot = COMM_HETERO_RATE_WEIGHT * cur +
                (1.0 - COMM_HETERO_RATE_WEIGHT) * (*slot);
    } else {
        // Gentle downward damping prevents a single cold P-state sample from
        // slashing a warm P15 throughput estimate in half.
        *slot = 0.20 * cur + 0.80 * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > COMM_HETERO_OH_CAP_NS) ns = COMM_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_comm *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    comm_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return 0;
    // Skip calls 0..1 so a cold GPU waking from P1 after a CPU workload ramps
    // to P15 before recording rates, then calibrate on calls 2..5.
    if (tr->calls < 2u) return 0;
    if (tr->calls < 2u + COMM_HETERO_CAL_CALLS) return 1;
    const uint64_t now = bm_cpu_now_ns();
    if (tr->last_end_ns > 0ull && now > tr->last_end_ns + 20000000ull) {
        // After an idle pause (>20 ms), let the GPU ramp back to P15 before
        // measuring rates instead of poisoning the split on a P1 wake-up call.
        tr->wake_cnt = 4u;
        tr->recal = 0u;
        return 0;
    }
    return tr->recal != 0u ? 1 : 0;
}

static double hetero_choose_frac(bm_gpu_comm *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    comm_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        if (tr->recal != 0u && tr->gpu_frac < init_frac * 0.65 &&
            total_work / tr->cpu_rate > tr->gpu_launch_ns * 1.5) {
            return init_frac;
        }
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            // Honor pure-CPU when CPU alone beats GPU launch overhead, while
            // still advancing call count so periodic recalibration can recover.
            tr->calls++;
            if ((tr->calls & 63u) == 0u) {
                tr->gpu_rate = 0.0;
                tr->gpu_frac = init_frac;
                tr->recal = 1u;
                return init_frac;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < COMM_HETERO_MIN_FRAC) f = COMM_HETERO_MIN_FRAC;
        if (f > COMM_HETERO_MAX_FRAC) f = COMM_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= COMM_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
        return tr->gpu_frac;
    }
    return tr->gpu_frac > 0.0 ? tr->gpu_frac : init_frac;
}

static uint64_t measure_gpu_launch_ns(id<MTLCommandBuffer> cb, uint64_t wall,
                                      uint64_t gns, uint64_t cpu_ns)
{
    if (wall > cpu_ns + 5000ull && wall > gns) return wall - gns;
    if (cb.GPUStartTime > cb.kernelStartTime && cb.kernelStartTime > 0.0) {
        const double d = (cb.GPUStartTime - cb.kernelStartTime) * 1e9;
        if (d > 0.0 && d < (double)COMM_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_comm *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, uint64_t wall_ns,
                          uint64_t end_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    comm_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    int need_recal = 0;
    if (used_wait_ts && gpu_ns > 0ull) {
        const double prev_gr = tr->gpu_rate;
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
        if (prev_gr > 0.0 && tr->gpu_rate > prev_gr * COMM_HETERO_SNAP_RATIO) {
            need_recal = 1;
        }
        tr->imbal_cnt = 0u;
    } else if (wall_ns > 0ull && cpu_ns > 0ull) {
        const uint64_t wait_ns = (wall_ns > cpu_ns) ? (wall_ns - cpu_ns) : 0ull;
        if (wait_ns * 3ull > cpu_ns && wall_ns > 150000ull &&
            tr->gpu_frac > COMM_HETERO_MIN_FRAC + 0.03) {
            tr->imbal_cnt++;
            if (tr->imbal_cnt >= 3u) {
                need_recal = 1;
                tr->imbal_cnt = 0u;
            }
        } else {
            tr->imbal_cnt = 0u;
        }
    }
    if (tr->wake_cnt > 0u) {
        tr->wake_cnt--;
        if (tr->wake_cnt == 0u) need_recal = 1;
    }
    tr->last_end_ns = end_ns;
    tr->calls++;
    tr->recal = (need_recal || tr->calls == 8u || tr->calls == 16u ||
                 (tr->calls > 0u && (tr->calls & 63u) == 0u))
                    ? 1u
                    : 0u;
}

static uint32_t compute_aligned_gpu_count(uint32_t total, uint64_t align,
                                          double frac)
{
    if (align == 0ull) align = 1ull;
    if ((uint64_t)total < 2ull * align) return total;
    const uint64_t max_gpu = (((uint64_t)total - align) / align) * align;
    if (max_gpu < align) return total;
    uint64_t g = f64_to_u64_nearest((double)total * frac);
    g = ((g + align / 2ull) / align) * align;
    if (g < align) g = align;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static bm_comm_mode resolve_mode(bm_gpu_comm *eng, int any_priv, uint64_t work)
{
    if (eng->mode == BM_COMM_CPU) return BM_COMM_CPU;
    if (eng->mode == BM_COMM_GPU) return BM_COMM_GPU;
    if (eng->mode == BM_COMM_HETERO) return BM_COMM_HETERO;
    if (any_priv) return BM_COMM_GPU;
    if (work < COMM_AUTO_GPU_MIN_WORK) return BM_COMM_CPU;
    return BM_COMM_GPU;
}

bm_status bm_gpu_comm_create(void *device, void *queue, bm_comm_mode mode,
                             bm_gpu_comm **out, char *message,
                             size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_comm_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "queue.device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "failed to create MTLCommandQueue");
            return BM_ERR_METAL;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmCommScratch *sync_sc = [[BmCommScratch alloc] init];
        BmCommScratchPool *pool = [[BmCommScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_comm *eng = (bm_gpu_comm *)calloc(1u, sizeof(bm_gpu_comm));
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->signal = 0ull;
        eng->sync_scratch = sync_sc;
        eng->encode_pool = pool;
        eng->user_split_frac = 0.0f;
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_COMM_CPU && mode != BM_COMM_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_comm_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_comm_free(bm_gpu_comm *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_comm_set_split(bm_gpu_comm *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

bm_status bm_gpu_comm_ldpc_graph_create(bm_gpu_comm *ctx,
                                        const bm_comm_ldpc_graph *host_graph,
                                        bm_gpu_comm_ldpc_graph **out)
{
    if (ctx == NULL || out == NULL) return BM_ERR_ARG;
    *out = NULL;
    bm_status gst = bm_comm_ldpc_graph_check(host_graph);
    if (gst != BM_OK) return gst;
    @autoreleasepool {
        bm_gpu_comm_ldpc_graph *gg = (bm_gpu_comm_ldpc_graph *)calloc(
            1u, sizeof(bm_gpu_comm_ldpc_graph));
        if (gg == NULL) return BM_ERR_MEMORY;
        bm_status bst = bm_comm_ldpc_graph_build(
            host_graph->n_bg_rows, host_graph->n_bg_cols, host_graph->lifting_z,
            host_graph->row_ptr, host_graph->row_col, host_graph->row_shift,
            &gg->host);
        if (bst != BM_OK) {
            free(gg);
            return bst;
        }
        const uint32_t mb = host_graph->n_bg_rows;
        const uint32_t nb = host_graph->n_bg_cols;
        const uint32_t ne = host_graph->n_edges;
        const size_t total_u32 =
            (size_t)(mb + 1u) + (size_t)(nb + 1u) + 5u * (size_t)ne;
        const size_t bytes = total_u32 * sizeof(uint32_t);
        id<MTLBuffer> stage =
            [ctx->dev newBufferWithLength:bytes
                                  options:MTLResourceStorageModeShared];
        id<MTLBuffer> priv =
            [ctx->dev newBufferWithLength:bytes
                                  options:MTLResourceStorageModePrivate];
        if (stage == nil || priv == nil) {
            bm_comm_ldpc_graph_free(&gg->host);
            free(gg);
            return BM_ERR_METAL;
        }
        uint32_t *dst = (uint32_t *)stage.contents;
        memcpy(dst, gg->host.row_ptr, (size_t)(mb + 1u) * 4u);
        dst += (mb + 1u);
        memcpy(dst, gg->host.row_col, (size_t)ne * 4u);
        dst += ne;
        memcpy(dst, gg->host.row_shift, (size_t)ne * 4u);
        dst += ne;
        memcpy(dst, gg->host.edge_row, (size_t)ne * 4u);
        dst += ne;
        memcpy(dst, gg->host.edge_rpos, (size_t)ne * 4u);
        dst += ne;
        memcpy(dst, gg->host.col_ptr, (size_t)(nb + 1u) * 4u);
        dst += (nb + 1u);
        memcpy(dst, gg->host.col_edge, (size_t)ne * 4u);

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            bm_comm_ldpc_graph_free(&gg->host);
            free(gg);
            return BM_ERR_METAL;
        }
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (blit == nil) {
            bm_comm_ldpc_graph_free(&gg->host);
            free(gg);
            return BM_ERR_METAL;
        }
        [blit copyFromBuffer:stage
                sourceOffset:0u
                    toBuffer:priv
           destinationOffset:0u
                        size:bytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            bm_comm_ldpc_graph_free(&gg->host);
            free(gg);
            return BM_ERR_GPU;
        }
        gg->dev = ctx->dev;
        gg->gpu_meta = priv;
        *out = gg;
        return BM_OK;
    }
}

void bm_gpu_comm_ldpc_graph_free(bm_gpu_comm_ldpc_graph *graph)
{
    if (graph == NULL) return;
    @autoreleasepool {
        bm_comm_ldpc_graph_free(&graph->host);
        graph->gpu_meta = nil;
        graph->dev = nil;
        free(graph);
    }
}

// ---------------------------------------------------------------------------
// Internal Single-CB Encoding Helpers (Pre-Allocate ALL Scratch First!)
// ---------------------------------------------------------------------------

static bm_status encode_zero_err_cnt(comm_gpu_cache *c, id<MTLCommandBuffer> cb,
                                     BmCommScratch *sc)
{
    if (!check_tg_fit(c->zero_u32, 32u)) return BM_ERR_UNSUPPORTED;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    uint32_t one = 1u, four = 4u;
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:sc->_priv[COMM_SC_PRIV_ERR] offset:0u atIndex:0u];
    [enc setBytes:&one length:sizeof one atIndex:1u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc setBuffer:sc->_priv[COMM_SC_PRIV_CNT] offset:0u atIndex:0u];
    [enc setBytes:&four length:sizeof four atIndex:1u];
    [enc dispatchThreads:MTLSizeMake(4u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(4u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_finalize_summary(comm_gpu_cache *c,
                                         id<MTLCommandBuffer> cb,
                                         BmCommScratch *sc,
                                         id<MTLBuffer> sum_buf, size_t sum_off,
                                         id<MTLBuffer> cnt_out_buf,
                                         size_t cnt_out_off, uint32_t count)
{
    if (!check_tg_fit(c->finalize_summary, 1u)) return BM_ERR_UNSUPPORTED;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    gpu_comm_sum_p sp = {count, 0u, 0u, 0u};
    [enc setComputePipelineState:c->finalize_summary];
    [enc setBuffer:sc->_priv[COMM_SC_PRIV_ERR] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[COMM_SC_PRIV_CNT] offset:0u atIndex:1u];
    [enc setBuffer:(sum_buf != nil ? sum_buf : sc->_priv[COMM_SC_PRIV_SINK])
            offset:(sum_buf != nil ? sum_off : 0u)
           atIndex:2u];
    [enc setBuffer:(cnt_out_buf != nil ? cnt_out_buf
                                       : sc->_priv[COMM_SC_PRIV_SINK])
            offset:(cnt_out_buf != nil ? cnt_out_off : 0u)
           atIndex:3u];
    [enc setBytes:&sp length:sizeof sp atIndex:4u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

// 1. OFDM RX internal encoder.
static bm_status encode_ofdm_rx_core(
    bm_gpu_comm *eng, id<MTLCommandBuffer> cb, BmCommScratch *sc,
    id<MTLBuffer> rx_buf, size_t rx_off, id<MTLBuffer> pref_buf,
    size_t pref_off, id<MTLBuffer> eq_buf, size_t eq_off, id<MTLBuffer> h_buf,
    size_t h_off, id<MTLBuffer> sum_buf, size_t sum_off,
    id<MTLBuffer> cnt_out_buf, size_t cnt_out_off,
    const bm_comm_ofdm_params *params, uint32_t s_start, uint32_t s_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    comm_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t n_fft = params->n_fft;
    const int use_r16 = (n_fft >= 2048u);
    const uint32_t tg_sz = use_r16 ? (n_fft >> 4u) : (n_fft >> 2u);
    id<MTLComputePipelineState> rx_pso = use_r16 ? c->ofdm_rx_r16 : c->ofdm_rx_tg;
    const int raw_fft = (params->flags & BM_COMM_FLAG_OFDM_RAW_FFT) != 0u;
    const uint32_t np =
        raw_fft ? 0u
                : bm_comm_ofdm_pilot_count(n_fft, params->pilot_spacing,
                                           params->pilot_offset);
    const uint32_t kw =
        np < BM_COMM_OFDM_WIENER_TAPS ? np : BM_COMM_OFDM_WIENER_TAPS;
    const int need_w = (!raw_fft && params->interp == BM_COMM_INTERP_WIENER);

    // Check PSO TG limits and pre-allocate ALL scratch BEFORE opening encoder.
    if (!check_tg_fit(rx_pso, tg_sz)) return BM_ERR_UNSUPPORTED;
    if (need_w && !check_tg_fit(c->ofdm_wiener_tab, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, COMM_SC_PRIV_ERR, 64u) ||
        !ensure_priv(sc, eng->dev, COMM_SC_PRIV_CNT, 64u) ||
        !ensure_priv(sc, eng->dev, COMM_SC_PRIV_SINK, 256u)) {
        return BM_ERR_METAL;
    }
    if (need_w) {
        if (!ensure_priv(sc, eng->dev, COMM_SC_PRIV_WORK1,
                         (size_t)n_fft * 4u) ||
            !ensure_priv(sc, eng->dev, COMM_SC_PRIV_WORK2,
                         (size_t)n_fft * (size_t)kw * 4u)) {
            return BM_ERR_METAL;
        }
    }

    bm_status zst = encode_zero_err_cnt(c, cb, sc);
    if (zst != BM_OK) return zst;

    const float bw = params->corr_bw > 0.0f
                         ? params->corr_bw
                         : 1.5f * (float)params->pilot_spacing;
    gpu_comm_ofdm_p op;
    memset(&op, 0, sizeof op);
    op.s_start = s_start;
    op.s_count = s_count;
    op.n_fft = n_fft;
    op.cp_len = params->cp_len;
    op.pilot_spacing = params->pilot_spacing;
    op.pilot_offset = params->pilot_offset;
    op.n_pilots = np;
    op.interp = (uint32_t)params->interp;
    op.kw = kw;
    op.raw_fft = (uint32_t)raw_fft;
    op.per_sym_pilot =
        (params->flags & BM_COMM_FLAG_PER_SYMBOL_PILOT) != 0u ? 1u : 0u;
    op.has_h_out = h_buf != nil ? 1u : 0u;
    op.noise_var = params->noise_var;
    op.inv_2bw2 = need_w ? (0.5f / (bw * bw)) : 0.0f;
    op.reg_w = params->noise_var > 1.0e-7f ? params->noise_var : 1.0e-7f;
    op.inv_sqrt_n = 1.0f / sqrtf((float)n_fft);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    if (need_w) {
        [enc setComputePipelineState:c->ofdm_wiener_tab];
        [enc setBuffer:sc->_priv[COMM_SC_PRIV_WORK1] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[COMM_SC_PRIV_WORK2] offset:0u atIndex:1u];
        [enc setBytes:&op length:sizeof op atIndex:2u];
        [enc dispatchThreads:MTLSizeMake(n_fft, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
    [enc setComputePipelineState:rx_pso];
    [enc setBuffer:rx_buf offset:rx_off atIndex:0u];
    [enc setBuffer:(pref_buf != nil ? pref_buf : c->ro_dummy)
            offset:(pref_buf != nil ? pref_off : 0u)
           atIndex:1u];
    [enc setBuffer:eq_buf offset:eq_off atIndex:2u];
    [enc setBuffer:(h_buf != nil ? h_buf : sc->_priv[COMM_SC_PRIV_SINK])
            offset:(h_buf != nil ? h_off : 0u)
           atIndex:3u];
    [enc setBuffer:c->tw_buf offset:0u atIndex:4u];
    [enc setBuffer:(need_w ? sc->_priv[COMM_SC_PRIV_WORK1] : c->ro_dummy)
            offset:0u
           atIndex:5u];
    [enc setBuffer:(need_w ? sc->_priv[COMM_SC_PRIV_WORK2] : c->ro_dummy)
            offset:0u
           atIndex:6u];
    [enc setBuffer:sc->_priv[COMM_SC_PRIV_ERR] offset:0u atIndex:7u];
    [enc setBytes:&op length:sizeof op atIndex:8u];
    [enc setThreadgroupMemoryLength:(size_t)n_fft * 8u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(s_count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_out_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_out_buf,
                                       cnt_out_off, s_count);
    }
    return BM_OK;
}

// 2. QAM Demapper internal encoder.
static bm_status encode_qam_demap_core(
    bm_gpu_comm *eng, id<MTLCommandBuffer> cb, BmCommScratch *sc,
    id<MTLBuffer> rx_buf, size_t rx_off, id<MTLBuffer> n0_buf, size_t n0_off,
    id<MTLBuffer> llr_buf, size_t llr_off, id<MTLBuffer> sum_buf,
    size_t sum_off, id<MTLBuffer> cnt_out_buf, size_t cnt_out_off,
    const bm_comm_qam_params *params, uint32_t s_start, uint32_t s_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    comm_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t tg_sz = 256u;
    if (!check_tg_fit(c->qam_demap, tg_sz)) return BM_ERR_UNSUPPORTED;
    if (!ensure_priv(sc, eng->dev, COMM_SC_PRIV_ERR, 64u) ||
        !ensure_priv(sc, eng->dev, COMM_SC_PRIV_CNT, 64u) ||
        !ensure_priv(sc, eng->dev, COMM_SC_PRIV_SINK, 256u)) {
        return BM_ERR_METAL;
    }
    bm_status zst = encode_zero_err_cnt(c, cb, sc);
    if (zst != BM_OK) return zst;

    gpu_comm_qam_p qp;
    memset(&qp, 0, sizeof qp);
    qp.s_start = s_start;
    qp.s_count = s_count;
    qp.bps = params->bits_per_sym;
    qp.m_half = params->bits_per_sym >> 1u;
    qp.k_pam = 1u << qp.m_half;
    qp.maxlog = (params->mode == BM_COMM_QAM_MAX_LOG_MAP) ? 1u : 0u;
    qp.has_n0_vec = n0_buf != nil ? 1u : 0u;
    qp.inv_n0 = n0_buf == nil ? (1.0f / params->noise_var) : 0.0f;
    qp.scale = bm_comm_qam_norm_scale(params->bits_per_sym);

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    [enc setComputePipelineState:c->qam_demap];
    [enc setBuffer:rx_buf offset:rx_off atIndex:0u];
    [enc setBuffer:(n0_buf != nil ? n0_buf : c->ro_dummy)
            offset:(n0_buf != nil ? n0_off : 0u)
           atIndex:1u];
    [enc setBuffer:llr_buf offset:llr_off atIndex:2u];
    [enc setBuffer:sc->_priv[COMM_SC_PRIV_ERR] offset:0u atIndex:3u];
    [enc setBytes:&qp length:sizeof qp atIndex:4u];
    [enc dispatchThreads:MTLSizeMake(s_count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_out_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_out_buf,
                                       cnt_out_off, s_count);
    }
    return BM_OK;
}

// 3. MIMO MMSE / QR-SIC internal encoder.
static bm_status encode_mimo_detect_core(
    bm_gpu_comm *eng, id<MTLCommandBuffer> cb, BmCommScratch *sc,
    id<MTLBuffer> H_buf, size_t H_off, id<MTLBuffer> y_buf, size_t y_off,
    id<MTLBuffer> nv_buf, size_t nv_off, id<MTLBuffer> x_buf, size_t x_off,
    id<MTLBuffer> sinr_buf, size_t sinr_off, id<MTLBuffer> sum_buf,
    size_t sum_off, id<MTLBuffer> cnt_out_buf, size_t cnt_out_off,
    const bm_comm_mimo_params *params, uint32_t s_start, uint32_t s_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    comm_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t nr = params->n_rx, nt = params->n_tx;
    id<MTLComputePipelineState> pso = nil;
    uint32_t tg_sz = 128u;
    uint32_t grid_threads = s_count;
    if (params->method == BM_COMM_MIMO_QR_SIC) {
        pso = c->mimo_qrsic;
        tg_sz = 64u;
        grid_threads = s_count;
    } else if (nt <= 4u && nr <= 8u) {
        pso = c->mimo_mmse_small;
        tg_sz = 128u;
        grid_threads = s_count;
    } else if (nt <= 8u) {
        pso = c->mimo_mmse_sg8;
        tg_sz = 128u;
        const uint32_t n_sg = (s_count + 3u) >> 2u;
        grid_threads = n_sg * 32u;
    } else {
        pso = c->mimo_mmse_sg16;
        tg_sz = 64u;
        const uint32_t n_sg = (s_count + 1u) >> 1u;
        grid_threads = n_sg * 32u;
    }
    if (!check_tg_fit(pso, tg_sz)) return BM_ERR_UNSUPPORTED;
    if (!ensure_priv(sc, eng->dev, COMM_SC_PRIV_ERR, 64u) ||
        !ensure_priv(sc, eng->dev, COMM_SC_PRIV_CNT, 64u) ||
        !ensure_priv(sc, eng->dev, COMM_SC_PRIV_SINK, 256u)) {
        return BM_ERR_METAL;
    }
    bm_status zst = encode_zero_err_cnt(c, cb, sc);
    if (zst != BM_OK) return zst;

    gpu_comm_mimo_p mp;
    memset(&mp, 0, sizeof mp);
    mp.s_start = s_start;
    mp.s_count = s_count;
    mp.n_rx = nr;
    mp.n_tx = nt;
    mp.n_sym = params->n_sym == 0u ? 1u : params->n_sym;
    mp.method = (uint32_t)params->method;
    mp.unbiased =
        (params->flags & BM_COMM_FLAG_MIMO_UNBIASED) != 0u ? 1u : 0u;
    mp.has_sinr = sinr_buf != nil ? 1u : 0u;
    mp.has_nv_vec = nv_buf != nil ? 1u : 0u;
    mp.sic_bits = params->sic_qam_bits;
    mp.noise_var = params->noise_var;
    mp.qscale = params->sic_qam_bits > 0u
                    ? bm_comm_qam_norm_scale(params->sic_qam_bits)
                    : 0.0f;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    [enc setComputePipelineState:pso];
    [enc setBuffer:H_buf offset:H_off atIndex:0u];
    [enc setBuffer:y_buf offset:y_off atIndex:1u];
    [enc setBuffer:(nv_buf != nil ? nv_buf : c->ro_dummy)
            offset:(nv_buf != nil ? nv_off : 0u)
           atIndex:2u];
    [enc setBuffer:x_buf offset:x_off atIndex:3u];
    [enc setBuffer:(sinr_buf != nil ? sinr_buf : sc->_priv[COMM_SC_PRIV_SINK])
            offset:(sinr_buf != nil ? sinr_off : 0u)
           atIndex:4u];
    [enc setBuffer:sc->_priv[COMM_SC_PRIV_ERR] offset:0u atIndex:5u];
    [enc setBytes:&mp length:sizeof mp atIndex:6u];
    if (pso == c->mimo_mmse_sg16) {
        [enc setThreadgroupMemoryLength:(4u * 2u * 16u * 17u * 8u) atIndex:0u];
    }
    if (params->method == BM_COMM_MIMO_MMSE && !(nt <= 4u && nr <= 8u)) {
        // Dispatch exact full threadgroups so every 32-thread SIMDgroup runs
        // uniformly without boundary truncation.
        const uint32_t ntg = (grid_threads + tg_sz - 1u) / tg_sz;
        [enc dispatchThreadgroups:MTLSizeMake(ntg, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];
    } else {
        [enc dispatchThreads:MTLSizeMake(grid_threads, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];
    }
    [enc endEncoding];

    if (sum_buf != nil || cnt_out_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_out_buf,
                                       cnt_out_off, s_count);
    }
    return BM_OK;
}

// 4. QC-LDPC internal encoder.
static bm_status encode_ldpc_decode_core(
    bm_gpu_comm *eng, id<MTLCommandBuffer> cb, BmCommScratch *sc,
    const bm_gpu_comm_ldpc_graph *gg, id<MTLBuffer> lin_buf, size_t lin_off,
    id<MTLBuffer> lout_buf, size_t lout_off, id<MTLBuffer> bits_buf,
    size_t bits_off, id<MTLBuffer> it_buf, size_t it_off,
    id<MTLBuffer> conv_buf, size_t conv_off, id<MTLBuffer> sum_buf,
    size_t sum_off, id<MTLBuffer> cnt_out_buf, size_t cnt_out_off,
    const bm_comm_ldpc_params *params, uint32_t b_start, uint32_t b_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    comm_gpu_cache *c = lazy_cache_get(eng);
    const bm_comm_ldpc_graph *g = &gg->host;
    const uint32_t mb = g->n_bg_rows, nb = g->n_bg_cols, z = g->lifting_z;
    const uint32_t ne = g->n_edges;
    const uint32_t n_code = nb * z;
    uint32_t tg_sz = 32u;
    while (tg_sz < z && tg_sz < 256u) tg_sz <<= 1u;

    const size_t post_tg_bytes = (size_t)(n_code + 4u) * 4u;
    const size_t cnu_tg_bytes = (size_t)mb * (size_t)z * 12u;
    const int use_tg = (g->max_row_deg <= 23u && post_tg_bytes <= 28672u);
    const int cnu_in_tg = (use_tg && (post_tg_bytes + cnu_tg_bytes) <= 32768u);

    id<MTLComputePipelineState> pso = use_tg ? c->ldpc_tg : c->ldpc_gen;
    if (!check_tg_fit(pso, tg_sz)) return BM_ERR_UNSUPPORTED;
    if (!ensure_priv(sc, eng->dev, COMM_SC_PRIV_ERR, 64u) ||
        !ensure_priv(sc, eng->dev, COMM_SC_PRIV_CNT, 64u) ||
        !ensure_priv(sc, eng->dev, COMM_SC_PRIV_SINK, 256u)) {
        return BM_ERR_METAL;
    }
    if (use_tg) {
        if (!cnu_in_tg) {
            if (!ensure_priv(sc, eng->dev, COMM_SC_PRIV_WORK1,
                             (size_t)b_count * (size_t)mb * (size_t)z * 8u) ||
                !ensure_priv(sc, eng->dev, COMM_SC_PRIV_WORK2,
                             (size_t)b_count * (size_t)mb * (size_t)z * 4u)) {
                return BM_ERR_METAL;
            }
        }
    } else {
        if (!ensure_priv(sc, eng->dev, COMM_SC_PRIV_WORK1,
                         (size_t)b_count * (size_t)n_code * 4u) ||
            !ensure_priv(sc, eng->dev, COMM_SC_PRIV_WORK2,
                         (size_t)b_count * (size_t)ne * (size_t)z * 4u)) {
            return BM_ERR_METAL;
        }
    }

    bm_status zst = encode_zero_err_cnt(c, cb, sc);
    if (zst != BM_OK) return zst;

    gpu_comm_ldpc_p lp;
    memset(&lp, 0, sizeof lp);
    lp.b_start = b_start;
    lp.b_count = b_count;
    lp.mb = mb;
    lp.nb = nb;
    lp.z = z;
    lp.n_edges = ne;
    lp.max_iters = params->max_iters;
    lp.is_oms = (params->method == BM_COMM_LDPC_OMS) ? 1u : 0u;
    lp.early_exit =
        (params->flags & BM_COMM_FLAG_LDPC_EARLY_EXIT) != 0u ? 1u : 0u;
    lp.has_llr_out = lout_buf != nil ? 1u : 0u;
    lp.has_bits_out = bits_buf != nil ? 1u : 0u;
    lp.has_iters_out = it_buf != nil ? 1u : 0u;
    lp.has_conv_out = conv_buf != nil ? 1u : 0u;
    lp.cnu_in_tg = (uint32_t)cnu_in_tg;
    lp.alpha = params->alpha > 0.0f ? params->alpha : COMM_DEFAULT_ALPHA;
    lp.beta = params->beta;
    lp.llr_clip =
        params->llr_clip > 0.0f ? params->llr_clip : COMM_DEFAULT_LLR_CLIP;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    [enc setComputePipelineState:pso];
    [enc setBuffer:lin_buf offset:lin_off atIndex:0u];
    [enc setBuffer:(lout_buf != nil ? lout_buf : sc->_priv[COMM_SC_PRIV_SINK])
            offset:(lout_buf != nil ? lout_off : 0u)
           atIndex:1u];
    [enc setBuffer:(bits_buf != nil ? bits_buf : sc->_priv[COMM_SC_PRIV_SINK])
            offset:(bits_buf != nil ? bits_off : 0u)
           atIndex:2u];
    [enc setBuffer:(it_buf != nil ? it_buf : sc->_priv[COMM_SC_PRIV_SINK])
            offset:(it_buf != nil ? it_off : 0u)
           atIndex:3u];
    [enc setBuffer:(conv_buf != nil ? conv_buf : sc->_priv[COMM_SC_PRIV_SINK])
            offset:(conv_buf != nil ? conv_off : 0u)
           atIndex:4u];
    [enc setBuffer:gg->gpu_meta offset:0u atIndex:5u];
    [enc setBuffer:(use_tg && cnu_in_tg ? sc->_priv[COMM_SC_PRIV_SINK]
                                        : sc->_priv[COMM_SC_PRIV_WORK1])
            offset:0u
           atIndex:6u];
    [enc setBuffer:(use_tg && cnu_in_tg ? sc->_priv[COMM_SC_PRIV_SINK]
                                        : sc->_priv[COMM_SC_PRIV_WORK2])
            offset:0u
           atIndex:7u];
    [enc setBuffer:sc->_priv[COMM_SC_PRIV_ERR] offset:0u atIndex:8u];
    [enc setBuffer:sc->_priv[COMM_SC_PRIV_CNT] offset:0u atIndex:9u];
    [enc setBytes:&lp length:sizeof lp atIndex:10u];
    if (use_tg) {
        size_t tg_bytes = post_tg_bytes + (cnu_in_tg ? cnu_tg_bytes : 0u);
        tg_bytes = (tg_bytes + 15u) & ~(size_t)15u;
        [enc setThreadgroupMemoryLength:tg_bytes atIndex:0u];
    }
    [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg_sz, 1u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_out_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_out_buf,
                                       cnt_out_off, b_count);
    }
    return BM_OK;
}

// 5. Polar SC / SCL internal encoder.
static bm_status encode_polar_decode_core(
    bm_gpu_comm *eng, id<MTLCommandBuffer> cb, BmCommScratch *sc,
    id<MTLBuffer> lin_buf, size_t lin_off, id<MTLBuffer> fz_buf, size_t fz_off,
    id<MTLBuffer> u_buf, size_t u_off, id<MTLBuffer> pm_buf, size_t pm_off,
    id<MTLBuffer> crc_buf, size_t crc_off, id<MTLBuffer> sum_buf,
    size_t sum_off, id<MTLBuffer> cnt_out_buf, size_t cnt_out_off,
    const bm_comm_polar_params *params, uint32_t b_start, uint32_t b_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    comm_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t N = params->n_bits;
    const uint32_t L = params->list_size;
    uint32_t n_log = 0u;
    while ((1u << n_log) < N) n_log++;
    const int top_in_priv = (N == 1024u && L == 8u) ? 1 : 0;
    const uint32_t a_stride = top_in_priv ? (N >> 1u) : N;
    const uint32_t b_words = N >> 4u;
    const uint32_t u_words = N >> 5u;
    const size_t sm_u32 =
        (size_t)L * (size_t)(a_stride + 2u * b_words + 2u * u_words) + 8u +
        24u + 24u + ((size_t)(N + 2u) >> 1u) + 16u;
    const size_t tg_bytes = ((sm_u32 * 4u) + 15u) & ~(size_t)15u;

    if (!check_tg_fit(c->polar_scl, 32u)) return BM_ERR_UNSUPPORTED;
    if (!ensure_priv(sc, eng->dev, COMM_SC_PRIV_ERR, 64u) ||
        !ensure_priv(sc, eng->dev, COMM_SC_PRIV_CNT, 64u) ||
        !ensure_priv(sc, eng->dev, COMM_SC_PRIV_SINK, 256u)) {
        return BM_ERR_METAL;
    }
    if (top_in_priv) {
        if (!ensure_priv(sc, eng->dev, COMM_SC_PRIV_WORK1,
                         (size_t)b_count * (size_t)L * (size_t)(N >> 1u) *
                             4u)) {
            return BM_ERR_METAL;
        }
    }

    bm_status zst = encode_zero_err_cnt(c, cb, sc);
    if (zst != BM_OK) return zst;

    gpu_comm_polar_p pp;
    memset(&pp, 0, sizeof pp);
    pp.b_start = b_start;
    pp.b_count = b_count;
    pp.n_bits = N;
    pp.n_log = n_log;
    pp.list_size = L;
    pp.exact_f = (params->f_mode == BM_COMM_POLAR_EXACT_F) ? 1u : 0u;
    pp.crc_kind = (uint32_t)params->crc_kind;
    pp.has_pm_out = pm_buf != nil ? 1u : 0u;
    pp.has_crc_out = crc_buf != nil ? 1u : 0u;
    pp.top_in_priv = (uint32_t)top_in_priv;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    [enc setComputePipelineState:c->polar_scl];
    [enc setBuffer:lin_buf offset:lin_off atIndex:0u];
    [enc setBuffer:fz_buf offset:fz_off atIndex:1u];
    [enc setBuffer:u_buf offset:u_off atIndex:2u];
    [enc setBuffer:(pm_buf != nil ? pm_buf : sc->_priv[COMM_SC_PRIV_SINK])
            offset:(pm_buf != nil ? pm_off : 0u)
           atIndex:3u];
    [enc setBuffer:(crc_buf != nil ? crc_buf : sc->_priv[COMM_SC_PRIV_SINK])
            offset:(crc_buf != nil ? crc_off : 0u)
           atIndex:4u];
    [enc setBuffer:(top_in_priv ? sc->_priv[COMM_SC_PRIV_WORK1]
                                : sc->_priv[COMM_SC_PRIV_SINK])
            offset:0u
           atIndex:5u];
    [enc setBuffer:sc->_priv[COMM_SC_PRIV_ERR] offset:0u atIndex:6u];
    [enc setBuffer:sc->_priv[COMM_SC_PRIV_CNT] offset:0u atIndex:7u];
    [enc setBytes:&pp length:sizeof pp atIndex:8u];
    [enc setThreadgroupMemoryLength:tg_bytes atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    [enc endEncoding];

    if (sum_buf != nil || cnt_out_buf != nil) {
        return encode_finalize_summary(c, cb, sc, sum_buf, sum_off, cnt_out_buf,
                                       cnt_out_off, b_count);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Per-Slot MTLSharedEvent Pool)
// ---------------------------------------------------------------------------

bm_status bm_gpu_comm_ofdm_rx_f32_encode(
    bm_gpu_comm *ctx, void *cb, void *rx_time_buf, size_t rx_time_off,
    void *pilot_ref_buf, size_t pilot_ref_off, void *eq_out_buf,
    size_t eq_out_off, void *h_est_out_buf, size_t h_est_out_off,
    void *summary_buf, size_t summary_off, const bm_comm_ofdm_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status pst = bm_comm_ofdm_params_check(params);
    if (pst != BM_OK) return pst;
    const int raw_fft = (params->flags & BM_COMM_FLAG_OFDM_RAW_FFT) != 0u;
    if (raw_fft && (pilot_ref_buf != NULL || h_est_out_buf != NULL)) {
        return BM_ERR_ARG;
    }
    if (!raw_fft && pilot_ref_buf == NULL) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> rx = (__bridge id<MTLBuffer>)rx_time_buf;
        id<MTLBuffer> pr = (__bridge id<MTLBuffer>)pilot_ref_buf;
        id<MTLBuffer> eq = (__bridge id<MTLBuffer>)eq_out_buf;
        id<MTLBuffer> he = (__bridge id<MTLBuffer>)h_est_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const uint32_t total = params->n_symbols * params->n_antennas;
        const size_t rx_b =
            (size_t)total * (size_t)(params->n_fft + params->cp_len) * 8u;
        const size_t eq_b = (size_t)total * (size_t)params->n_fft * 8u;
        const uint32_t np =
            raw_fft ? 0u
                    : bm_comm_ofdm_pilot_count(params->n_fft,
                                               params->pilot_spacing,
                                               params->pilot_offset);
        const size_t pr_b =
            raw_fft ? 0u
                    : (size_t)np * 8u *
                          ((params->flags & BM_COMM_FLAG_PER_SYMBOL_PILOT) != 0u
                               ? (size_t)total
                               : 1u);
        if (!check_range(rx, rx_time_off, rx_b, 4u) ||
            !check_range(eq, eq_out_off, eq_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (pr != nil && !check_range(pr, pilot_ref_off, pr_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (he != nil && !check_range(he, h_est_out_off, eq_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range(sm, summary_off, 16u, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {eq, he, sm};
        size_t oo[3] = {eq_out_off, h_est_out_off, summary_off};
        size_t ol[3] = {eq_b, he != nil ? eq_b : 0u, sm != nil ? 16u : 0u};
        id<MTLBuffer> ins[2] = {rx, pr};
        size_t io[2] = {rx_time_off, pilot_ref_off};
        size_t il[2] = {rx_b, pr_b};
        if (check_m_x_n_overlaps(outs, oo, ol, 3, ins, io, il, 2) != BM_OK) {
            return BM_ERR_ARG;
        }

        BmCommScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_ofdm_rx_core(
            ctx, mcb, sc, rx, rx_time_off, pr, pilot_ref_off, eq, eq_out_off,
            he, h_est_out_off, sm, summary_off, nil, 0u, params, 0u, total);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_comm_qam_demap_f32_encode(
    bm_gpu_comm *ctx, void *cb, void *rx_syms_buf, size_t rx_syms_off,
    void *n0_vec_buf, size_t n0_vec_off, void *llr_out_buf, size_t llr_out_off,
    void *summary_buf, size_t summary_off, const bm_comm_qam_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status pst = bm_comm_qam_params_check(params);
    if (pst != BM_OK) return pst;
    if (n0_vec_buf == NULL && params->noise_var <= 0.0f) return BM_ERR_RANGE;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> rx = (__bridge id<MTLBuffer>)rx_syms_buf;
        id<MTLBuffer> n0 = (__bridge id<MTLBuffer>)n0_vec_buf;
        id<MTLBuffer> lo = (__bridge id<MTLBuffer>)llr_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const size_t rx_b = (size_t)params->n_syms * 8u;
        const size_t n0_b = n0 != nil ? (size_t)params->n_syms * 4u : 0u;
        const size_t lo_b =
            (size_t)params->n_syms * (size_t)params->bits_per_sym * 4u;
        if (!check_range(rx, rx_syms_off, rx_b, 4u) ||
            !check_range(lo, llr_out_off, lo_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (n0 != nil && !check_range(n0, n0_vec_off, n0_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range(sm, summary_off, 16u, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {lo, sm};
        size_t oo[2] = {llr_out_off, summary_off};
        size_t ol[2] = {lo_b, sm != nil ? 16u : 0u};
        id<MTLBuffer> ins[2] = {rx, n0};
        size_t io[2] = {rx_syms_off, n0_vec_off};
        size_t il[2] = {rx_b, n0_b};
        if (check_m_x_n_overlaps(outs, oo, ol, 2, ins, io, il, 2) != BM_OK) {
            return BM_ERR_ARG;
        }

        BmCommScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_qam_demap_core(
            ctx, mcb, sc, rx, rx_syms_off, n0, n0_vec_off, lo, llr_out_off, sm,
            summary_off, nil, 0u, params, 0u, params->n_syms);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_comm_mimo_detect_f32_encode(
    bm_gpu_comm *ctx, void *cb, void *H_buf, size_t H_off, void *y_buf,
    size_t y_off, void *noise_vec_buf, size_t noise_vec_off, void *x_out_buf,
    size_t x_out_off, void *sinr_out_buf, size_t sinr_out_off,
    void *summary_buf, size_t summary_off, const bm_comm_mimo_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status pst = bm_comm_mimo_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> hb = (__bridge id<MTLBuffer>)H_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> nv = (__bridge id<MTLBuffer>)noise_vec_buf;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)sinr_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const uint32_t nsym = params->n_sym == 0u ? 1u : params->n_sym;
        const size_t hl = (size_t)params->n_sc * params->n_rx * params->n_tx * 8u;
        const size_t yl = (size_t)params->n_sc * nsym * params->n_rx * 8u;
        const size_t nvl = nv != nil ? (size_t)params->n_sc * 4u : 0u;
        const size_t xl = (size_t)params->n_sc * nsym * params->n_tx * 8u;
        const size_t sl =
            sb != nil ? (size_t)params->n_sc * params->n_tx * 4u : 0u;
        if (!check_range(hb, H_off, hl, 4u) ||
            !check_range(yb, y_off, yl, 4u) ||
            !check_range(xb, x_out_off, xl, 4u)) {
            return BM_ERR_ARG;
        }
        if (nv != nil && !check_range(nv, noise_vec_off, nvl, 4u)) {
            return BM_ERR_ARG;
        }
        if (sb != nil && !check_range(sb, sinr_out_off, sl, 4u)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range(sm, summary_off, 16u, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {xb, sb, sm};
        size_t oo[3] = {x_out_off, sinr_out_off, summary_off};
        size_t ol[3] = {xl, sl, sm != nil ? 16u : 0u};
        id<MTLBuffer> ins[3] = {hb, yb, nv};
        size_t io[3] = {H_off, y_off, noise_vec_off};
        size_t il[3] = {hl, yl, nvl};
        if (check_m_x_n_overlaps(outs, oo, ol, 3, ins, io, il, 3) != BM_OK) {
            return BM_ERR_ARG;
        }

        BmCommScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_mimo_detect_core(
            ctx, mcb, sc, hb, H_off, yb, y_off, nv, noise_vec_off, xb,
            x_out_off, sb, sinr_out_off, sm, summary_off, nil, 0u, params, 0u,
            params->n_sc);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_comm_ldpc_decode_f32_encode(
    bm_gpu_comm *ctx, void *cb, const bm_gpu_comm_ldpc_graph *graph,
    void *llr_in_buf, size_t llr_in_off, void *llr_out_buf, size_t llr_out_off,
    void *bits_out_buf, size_t bits_out_off, void *iters_out_buf,
    size_t iters_out_off, void *converged_out_buf, size_t converged_out_off,
    void *summary_buf, size_t summary_off, const bm_comm_ldpc_params *params)
{
    if (ctx == NULL || cb == NULL || graph == NULL) return BM_ERR_ARG;
    if (graph->dev != ctx->dev) return BM_ERR_ARG;
    bm_status pst = bm_comm_ldpc_params_check(&graph->host, params);
    if (pst != BM_OK) return pst;
    if (llr_out_buf == NULL && bits_out_buf == NULL) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> li = (__bridge id<MTLBuffer>)llr_in_buf;
        id<MTLBuffer> lo = (__bridge id<MTLBuffer>)llr_out_buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)bits_out_buf;
        id<MTLBuffer> io = (__bridge id<MTLBuffer>)iters_out_buf;
        id<MTLBuffer> co = (__bridge id<MTLBuffer>)converged_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const size_t n_code =
            (size_t)graph->host.n_bg_cols * (size_t)graph->host.lifting_z;
        const size_t n_bytes = (n_code + 7u) >> 3u;
        const size_t llr_l = (size_t)params->batch * n_code * 4u;
        const size_t bit_l = (size_t)params->batch * n_bytes;
        const size_t it_l = (size_t)params->batch * 4u;
        const size_t cv_l = (size_t)params->batch;

        if (!check_range(li, llr_in_off, llr_l, 4u)) return BM_ERR_ARG;
        if (lo != nil && !check_range(lo, llr_out_off, llr_l, 4u)) {
            return BM_ERR_ARG;
        }
        if (bo != nil && !check_range(bo, bits_out_off, bit_l, 1u)) {
            return BM_ERR_ARG;
        }
        if (io != nil && !check_range(io, iters_out_off, it_l, 4u)) {
            return BM_ERR_ARG;
        }
        if (co != nil && !check_range(co, converged_out_off, cv_l, 1u)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range(sm, summary_off, 16u, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[5] = {lo, bo, io, co, sm};
        size_t oo[5] = {llr_out_off, bits_out_off, iters_out_off,
                        converged_out_off, summary_off};
        size_t ol[5] = {lo != nil ? llr_l : 0u, bo != nil ? bit_l : 0u,
                        io != nil ? it_l : 0u, co != nil ? cv_l : 0u,
                        sm != nil ? 16u : 0u};
        id<MTLBuffer> ins[1] = {li};
        size_t ino[1] = {llr_in_off};
        size_t inl[1] = {llr_l};
        if (check_m_x_n_overlaps(outs, oo, ol, 5, ins, ino, inl, 1) != BM_OK) {
            return BM_ERR_ARG;
        }

        BmCommScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_ldpc_decode_core(
            ctx, mcb, sc, graph, li, llr_in_off, lo, llr_out_off, bo,
            bits_out_off, io, iters_out_off, co, converged_out_off, sm,
            summary_off, nil, 0u, params, 0u, params->batch);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_comm_polar_decode_f32_encode(
    bm_gpu_comm *ctx, void *cb, void *llr_in_buf, size_t llr_in_off,
    void *frozen_mask_buf, size_t frozen_mask_off, void *u_hat_out_buf,
    size_t u_hat_out_off, void *pm_out_buf, size_t pm_out_off,
    void *crc_pass_out_buf, size_t crc_pass_out_off, void *summary_buf,
    size_t summary_off, const bm_comm_polar_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    bm_status pst = bm_comm_polar_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLBuffer> li = (__bridge id<MTLBuffer>)llr_in_buf;
        id<MTLBuffer> fz = (__bridge id<MTLBuffer>)frozen_mask_buf;
        id<MTLBuffer> uo = (__bridge id<MTLBuffer>)u_hat_out_buf;
        id<MTLBuffer> pm = (__bridge id<MTLBuffer>)pm_out_buf;
        id<MTLBuffer> cr = (__bridge id<MTLBuffer>)crc_pass_out_buf;
        id<MTLBuffer> sm = (__bridge id<MTLBuffer>)summary_buf;

        const size_t llr_l =
            (size_t)params->batch * (size_t)params->n_bits * 4u;
        const size_t fz_l = (size_t)params->n_bits;
        const size_t u_l =
            (size_t)params->batch * ((size_t)params->n_bits >> 3u);
        const size_t pm_l = pm != nil ? (size_t)params->batch * 4u : 0u;
        const size_t cr_l = cr != nil ? (size_t)params->batch : 0u;
        if (!check_range(li, llr_in_off, llr_l, 4u) ||
            !check_range(fz, frozen_mask_off, fz_l, 1u) ||
            !check_range(uo, u_hat_out_off, u_l, 1u)) {
            return BM_ERR_ARG;
        }
        if (pm != nil && !check_range(pm, pm_out_off, pm_l, 4u)) {
            return BM_ERR_ARG;
        }
        if (cr != nil && !check_range(cr, crc_pass_out_off, cr_l, 1u)) {
            return BM_ERR_ARG;
        }
        if (sm != nil && !check_range(sm, summary_off, 16u, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {uo, pm, cr, sm};
        size_t oo[4] = {u_hat_out_off, pm_out_off, crc_pass_out_off,
                        summary_off};
        size_t ol[4] = {u_l, pm_l, cr_l, sm != nil ? 16u : 0u};
        id<MTLBuffer> ins[2] = {li, fz};
        size_t ino[2] = {llr_in_off, frozen_mask_off};
        size_t inl[2] = {llr_l, fz_l};
        if (check_m_x_n_overlaps(outs, oo, ol, 4, ins, ino, inl, 2) != BM_OK) {
            return BM_ERR_ARG;
        }

        BmCommScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        bm_status st = encode_polar_decode_core(
            ctx, mcb, sc, li, llr_in_off, fz, frozen_mask_off, uo,
            u_hat_out_off, pm, pm_out_off, cr, crc_pass_out_off, sm,
            summary_off, nil, 0u, params, 0u, params->batch);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [mcb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous GPU / CPU / AUTO / Whole-Machine HETERO APIs
// ---------------------------------------------------------------------------

// 1. Synchronous OFDM RX
bm_status bm_gpu_comm_ofdm_rx_f32(bm_gpu_comm *ctx, void *rx_time_buf,
                                  void *pilot_ref_buf, void *eq_out_buf,
                                  void *h_est_out_buf,
                                  const bm_comm_ofdm_params *params,
                                  bm_comm_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_comm_ofdm_params_check(params);
    if (pst != BM_OK) return pst;
    const int raw_fft = (params->flags & BM_COMM_FLAG_OFDM_RAW_FFT) != 0u;
    if (raw_fft && (pilot_ref_buf != NULL || h_est_out_buf != NULL)) {
        return BM_ERR_ARG;
    }
    if (!raw_fft && pilot_ref_buf == NULL) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLBuffer> rx = (__bridge id<MTLBuffer>)rx_time_buf;
        id<MTLBuffer> pr = (__bridge id<MTLBuffer>)pilot_ref_buf;
        id<MTLBuffer> eq = (__bridge id<MTLBuffer>)eq_out_buf;
        id<MTLBuffer> he = (__bridge id<MTLBuffer>)h_est_out_buf;

        const uint32_t total = params->n_symbols * params->n_antennas;
        const size_t rx_b =
            (size_t)total * (size_t)(params->n_fft + params->cp_len) * 8u;
        const size_t eq_b = (size_t)total * (size_t)params->n_fft * 8u;
        const uint32_t np =
            raw_fft ? 0u
                    : bm_comm_ofdm_pilot_count(params->n_fft,
                                               params->pilot_spacing,
                                               params->pilot_offset);
        const size_t pr_b =
            raw_fft ? 0u
                    : (size_t)np * 8u *
                          ((params->flags & BM_COMM_FLAG_PER_SYMBOL_PILOT) != 0u
                               ? (size_t)total
                               : 1u);
        if (!check_range(rx, 0u, rx_b, 4u) || !check_range(eq, 0u, eq_b, 4u) ||
            (pr != nil && !check_range(pr, 0u, pr_b, 4u)) ||
            (he != nil && !check_range(he, 0u, eq_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {eq, he};
        size_t oo[2] = {0u, 0u};
        size_t ol[2] = {eq_b, he != nil ? eq_b : 0u};
        id<MTLBuffer> ins[2] = {rx, pr};
        size_t io[2] = {0u, 0u};
        size_t il[2] = {rx_b, pr_b};
        if (check_m_x_n_overlaps(outs, oo, ol, 2, ins, io, il, 2) != BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(rx) || is_private_buf(pr) ||
                             is_private_buf(eq) || is_private_buf(he);
        if ((ctx->mode == BM_COMM_CPU || ctx->mode == BM_COMM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)total * (uint64_t)params->n_fft;
        const bm_comm_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_COMM_CPU) {
            return bm_cpu_comm_ofdm_rx_f32(
                (const float *)rx.contents,
                pr != nil ? (const float *)pr.contents : NULL,
                (float *)eq.contents, he != nil ? (float *)he.contents : NULL,
                params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmCommScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, COMM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[COMM_SC_SH_STAT];

        if (eff == BM_COMM_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_ofdm_rx_core(
                ctx, cb, sc, rx, 0u, pr, 0u, eq, 0u, he, 0u, st_buf, 0u, st_buf,
                16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            const float *s4 = (const float *)st_buf.contents;
            bm_status fst = summary_err_to_status(s4[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        // Whole-machine BM_COMM_HETERO: 128B cache-line-disjoint symbol split.
        const uint64_t kv[7] = {
            total,          params->n_fft,        params->cp_len,
            params->pilot_spacing, (uint64_t)params->interp,
            params->flags,  he != nil ? 1ull : 0ull};
        const uint64_t key = shape_key_comm(kv, 7);
        const double frac = hetero_choose_frac(
            ctx, COMM_OP_OFDM, key, (double)total,
            params->n_fft >= 1024u ? 0.78 : 0.72);
        if (frac <= 0.0) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_comm_ofdm_rx_f32(
                (const float *)rx.contents,
                pr != nil ? (const float *)pr.contents : NULL,
                (float *)eq.contents, he != nil ? (float *)he.contents : NULL,
                params, info);
        }
        const uint64_t align =
            cacheline_step_u64((uint64_t)params->n_fft * 8ull);
        const uint32_t gpu_n = compute_aligned_gpu_count(total, align, frac);
        if (gpu_n >= total) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_ofdm_rx_core(
                ctx, cb, sc, rx, 0u, pr, 0u, eq, 0u, he, 0u, st_buf, 0u, st_buf,
                16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            const float *s4 = (const float *)st_buf.contents;
            bm_status fst = summary_err_to_status(s4[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const int cal_wait = want_hetero_cal_wait(ctx, COMM_OP_OFDM, key);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_ofdm_rx_core(ctx, cb, sc, rx, 0u, pr, 0u, eq, 0u,
                                            he, 0u, st_buf, 0u, st_buf, 16u,
                                            params, 0u, gpu_n);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_c0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = bm_cpu_comm_ofdm_rx_range(
            (const float *)rx.contents,
            pr != nil ? (const float *)pr.contents : NULL, (float *)eq.contents,
            he != nil ? (float *)he.contents : NULL, params, gpu_n, total);
        const uint64_t t_c1 = bm_cpu_now_ns();

        bm_status wst = BM_OK;
        uint64_t gns_u = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) wst = BM_ERR_GPU;
            else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            wst = wait_event_spin(ctx, sig);
            if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                wst = BM_ERR_GPU;
            }
        }
        const uint64_t t_end = bm_cpu_now_ns();
        bm_status gst =
            wst == BM_OK
                ? summary_err_to_status(((const float *)st_buf.contents)[3])
                : wst;
        bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK) {
            const uint64_t lns =
                (sig == 0ull && gns_u > 0ull)
                    ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u,
                                            t_c1 - t_c0)
                    : 0ull;
            hetero_record(ctx, COMM_OP_OFDM, key, (double)gpu_n,
                          (double)(total - gpu_n), gns_u, t_c1 - t_c0, lns,
                          t_end - t_c0, t_end, sig == 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_n;
            info->cpu_items = total - gpu_n;
            info->gpu_ns = (double)gns_u;
        }
        return fst;
    }
}

// 2. Synchronous QAM Demapper
bm_status bm_gpu_comm_qam_demap_f32(bm_gpu_comm *ctx, void *rx_syms_buf,
                                    void *n0_vec_buf, void *llr_out_buf,
                                    const bm_comm_qam_params *params,
                                    bm_comm_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_comm_qam_params_check(params);
    if (pst != BM_OK) return pst;
    if (n0_vec_buf == NULL && params->noise_var <= 0.0f) return BM_ERR_RANGE;

    @autoreleasepool {
        id<MTLBuffer> rx = (__bridge id<MTLBuffer>)rx_syms_buf;
        id<MTLBuffer> n0 = (__bridge id<MTLBuffer>)n0_vec_buf;
        id<MTLBuffer> lo = (__bridge id<MTLBuffer>)llr_out_buf;

        const size_t rx_b = (size_t)params->n_syms * 8u;
        const size_t n0_b = n0 != nil ? (size_t)params->n_syms * 4u : 0u;
        const size_t lo_b =
            (size_t)params->n_syms * (size_t)params->bits_per_sym * 4u;
        if (!check_range(rx, 0u, rx_b, 4u) || !check_range(lo, 0u, lo_b, 4u) ||
            (n0 != nil && !check_range(n0, 0u, n0_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[1] = {lo};
        size_t oo[1] = {0u};
        size_t ol[1] = {lo_b};
        id<MTLBuffer> ins[2] = {rx, n0};
        size_t io[2] = {0u, 0u};
        size_t il[2] = {rx_b, n0_b};
        if (check_m_x_n_overlaps(outs, oo, ol, 1, ins, io, il, 2) != BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv =
            is_private_buf(rx) || is_private_buf(n0) || is_private_buf(lo);
        if ((ctx->mode == BM_COMM_CPU || ctx->mode == BM_COMM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work =
            (uint64_t)params->n_syms * (uint64_t)params->bits_per_sym;
        const bm_comm_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_COMM_CPU) {
            return bm_cpu_comm_qam_demap_f32(
                (const float *)rx.contents,
                n0 != nil ? (const float *)n0.contents : NULL,
                (float *)lo.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmCommScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, COMM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[COMM_SC_SH_STAT];
        const uint32_t total = params->n_syms;

        if (eff == BM_COMM_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_qam_demap_core(ctx, cb, sc, rx, 0u, n0, 0u,
                                                  lo, 0u, st_buf, 0u, st_buf,
                                                  16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const uint64_t kv[4] = {total, params->bits_per_sym,
                                (uint64_t)params->mode,
                                n0 != nil ? 1ull : 0ull};
        const uint64_t key = shape_key_comm(kv, 4);
        const double frac =
            hetero_choose_frac(ctx, COMM_OP_QAM, key, (double)total, 0.78);
        if (frac <= 0.0) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_comm_qam_demap_f32(
                (const float *)rx.contents,
                n0 != nil ? (const float *)n0.contents : NULL,
                (float *)lo.contents, params, info);
        }
        const uint64_t align =
            cacheline_step_u64((uint64_t)params->bits_per_sym * 4ull);
        const uint32_t gpu_n = compute_aligned_gpu_count(total, align, frac);
        if (gpu_n >= total) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_qam_demap_core(ctx, cb, sc, rx, 0u, n0, 0u,
                                                  lo, 0u, st_buf, 0u, st_buf,
                                                  16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const int cal_wait = want_hetero_cal_wait(ctx, COMM_OP_QAM, key);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_qam_demap_core(ctx, cb, sc, rx, 0u, n0, 0u, lo,
                                              0u, st_buf, 0u, st_buf, 16u,
                                              params, 0u, gpu_n);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_c0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = bm_cpu_comm_qam_demap_range(
            (const float *)rx.contents,
            n0 != nil ? (const float *)n0.contents : NULL, (float *)lo.contents,
            params, gpu_n, total);
        const uint64_t t_c1 = bm_cpu_now_ns();

        bm_status wst = BM_OK;
        uint64_t gns_u = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) wst = BM_ERR_GPU;
            else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            wst = wait_event_spin(ctx, sig);
            if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                wst = BM_ERR_GPU;
            }
        }
        const uint64_t t_end = bm_cpu_now_ns();
        bm_status gst =
            wst == BM_OK
                ? summary_err_to_status(((const float *)st_buf.contents)[3])
                : wst;
        bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK) {
            const uint64_t lns =
                (sig == 0ull && gns_u > 0ull)
                    ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u,
                                            t_c1 - t_c0)
                    : 0ull;
            hetero_record(ctx, COMM_OP_QAM, key, (double)gpu_n,
                          (double)(total - gpu_n), gns_u, t_c1 - t_c0, lns,
                          t_end - t_c0, t_end, sig == 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_n;
            info->cpu_items = total - gpu_n;
            info->gpu_ns = (double)gns_u;
        }
        return fst;
    }
}

// 3. Synchronous MIMO Detector
bm_status bm_gpu_comm_mimo_detect_f32(bm_gpu_comm *ctx, void *H_buf,
                                      void *y_buf, void *noise_vec_buf,
                                      void *x_out_buf, void *sinr_out_buf,
                                      const bm_comm_mimo_params *params,
                                      bm_comm_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_comm_mimo_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLBuffer> hb = (__bridge id<MTLBuffer>)H_buf;
        id<MTLBuffer> yb = (__bridge id<MTLBuffer>)y_buf;
        id<MTLBuffer> nv = (__bridge id<MTLBuffer>)noise_vec_buf;
        id<MTLBuffer> xb = (__bridge id<MTLBuffer>)x_out_buf;
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)sinr_out_buf;

        const uint32_t nsym = params->n_sym == 0u ? 1u : params->n_sym;
        const size_t hl = (size_t)params->n_sc * params->n_rx * params->n_tx * 8u;
        const size_t yl = (size_t)params->n_sc * nsym * params->n_rx * 8u;
        const size_t nvl = nv != nil ? (size_t)params->n_sc * 4u : 0u;
        const size_t xl = (size_t)params->n_sc * nsym * params->n_tx * 8u;
        const size_t sl =
            sb != nil ? (size_t)params->n_sc * params->n_tx * 4u : 0u;
        if (!check_range(hb, 0u, hl, 4u) || !check_range(yb, 0u, yl, 4u) ||
            !check_range(xb, 0u, xl, 4u) ||
            (nv != nil && !check_range(nv, 0u, nvl, 4u)) ||
            (sb != nil && !check_range(sb, 0u, sl, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {xb, sb};
        size_t oo[2] = {0u, 0u};
        size_t ol[2] = {xl, sl};
        id<MTLBuffer> ins[3] = {hb, yb, nv};
        size_t io[3] = {0u, 0u, 0u};
        size_t il[3] = {hl, yl, nvl};
        if (check_m_x_n_overlaps(outs, oo, ol, 2, ins, io, il, 3) != BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(hb) || is_private_buf(yb) ||
                             is_private_buf(nv) || is_private_buf(xb) ||
                             is_private_buf(sb);
        if ((ctx->mode == BM_COMM_CPU || ctx->mode == BM_COMM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)params->n_sc *
                              (uint64_t)params->n_rx * (uint64_t)params->n_tx *
                              (uint64_t)params->n_tx;
        const bm_comm_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_COMM_CPU) {
            return bm_cpu_comm_mimo_detect_f32(
                (const float *)hb.contents, (const float *)yb.contents,
                nv != nil ? (const float *)nv.contents : NULL,
                (float *)xb.contents, sb != nil ? (float *)sb.contents : NULL,
                params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmCommScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, COMM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[COMM_SC_SH_STAT];
        const uint32_t total = params->n_sc;

        if (eff == BM_COMM_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_mimo_detect_core(
                ctx, cb, sc, hb, 0u, yb, 0u, nv, 0u, xb, 0u, sb, 0u, st_buf, 0u,
                st_buf, 16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const uint64_t kv[8] = {
            total,                  params->n_rx,
            params->n_tx,           nsym,
            (uint64_t)params->method, params->sic_qam_bits,
            params->flags,          sb != nil ? 1ull : 0ull};
        const uint64_t key = shape_key_comm(kv, 8);
        const double frac =
            hetero_choose_frac(ctx, COMM_OP_MIMO, key, (double)total, 0.78);
        if (frac <= 0.0) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_comm_mimo_detect_f32(
                (const float *)hb.contents, (const float *)yb.contents,
                nv != nil ? (const float *)nv.contents : NULL,
                (float *)xb.contents, sb != nil ? (float *)sb.contents : NULL,
                params, info);
        }
        uint64_t align =
            cacheline_step_u64((uint64_t)nsym * (uint64_t)params->n_tx * 8ull);
        if (sb != nil) {
            align =
                lcm_u64(align, cacheline_step_u64((uint64_t)params->n_tx * 4ull));
        }
        const uint32_t gpu_n = compute_aligned_gpu_count(total, align, frac);
        if (gpu_n >= total) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_mimo_detect_core(
                ctx, cb, sc, hb, 0u, yb, 0u, nv, 0u, xb, 0u, sb, 0u, st_buf, 0u,
                st_buf, 16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            bm_status fst =
                summary_err_to_status(((const float *)st_buf.contents)[3]);
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const int cal_wait = want_hetero_cal_wait(ctx, COMM_OP_MIMO, key);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_mimo_detect_core(ctx, cb, sc, hb, 0u, yb, 0u, nv,
                                                0u, xb, 0u, sb, 0u, st_buf, 0u,
                                                st_buf, 16u, params, 0u, gpu_n);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_c0 = bm_cpu_now_ns();
        [cb commit];

        bm_status cst = bm_cpu_comm_mimo_detect_range(
            (const float *)hb.contents, (const float *)yb.contents,
            nv != nil ? (const float *)nv.contents : NULL, (float *)xb.contents,
            sb != nil ? (float *)sb.contents : NULL, params, gpu_n, total);
        const uint64_t t_c1 = bm_cpu_now_ns();

        bm_status wst = BM_OK;
        uint64_t gns_u = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) wst = BM_ERR_GPU;
            else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            wst = wait_event_spin(ctx, sig);
            if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                wst = BM_ERR_GPU;
            }
        }
        const uint64_t t_end = bm_cpu_now_ns();
        bm_status gst =
            wst == BM_OK
                ? summary_err_to_status(((const float *)st_buf.contents)[3])
                : wst;
        bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK) {
            const uint64_t lns =
                (sig == 0ull && gns_u > 0ull)
                    ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u,
                                            t_c1 - t_c0)
                    : 0ull;
            hetero_record(ctx, COMM_OP_MIMO, key, (double)gpu_n,
                          (double)(total - gpu_n), gns_u, t_c1 - t_c0, lns,
                          t_end - t_c0, t_end, sig == 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_n;
            info->cpu_items = total - gpu_n;
            info->gpu_ns = (double)gns_u;
        }
        return fst;
    }
}

// 4. Synchronous QC-LDPC Decoder
bm_status bm_gpu_comm_ldpc_decode_f32(bm_gpu_comm *ctx,
                                      const bm_gpu_comm_ldpc_graph *graph,
                                      void *llr_in_buf, void *llr_out_buf,
                                      void *bits_out_buf, void *iters_out_buf,
                                      void *converged_out_buf,
                                      const bm_comm_ldpc_params *params,
                                      bm_comm_info *info)
{
    if (ctx == NULL || graph == NULL) return BM_ERR_ARG;
    if (graph->dev != ctx->dev) return BM_ERR_ARG;
    bm_status pst = bm_comm_ldpc_params_check(&graph->host, params);
    if (pst != BM_OK) return pst;
    if (llr_out_buf == NULL && bits_out_buf == NULL) return BM_ERR_ARG;

    @autoreleasepool {
        id<MTLBuffer> li = (__bridge id<MTLBuffer>)llr_in_buf;
        id<MTLBuffer> lo = (__bridge id<MTLBuffer>)llr_out_buf;
        id<MTLBuffer> bo = (__bridge id<MTLBuffer>)bits_out_buf;
        id<MTLBuffer> io = (__bridge id<MTLBuffer>)iters_out_buf;
        id<MTLBuffer> co = (__bridge id<MTLBuffer>)converged_out_buf;

        const size_t n_code =
            (size_t)graph->host.n_bg_cols * (size_t)graph->host.lifting_z;
        const size_t n_bytes = (n_code + 7u) >> 3u;
        const size_t llr_l = (size_t)params->batch * n_code * 4u;
        const size_t bit_l = (size_t)params->batch * n_bytes;
        const size_t it_l = (size_t)params->batch * 4u;
        const size_t cv_l = (size_t)params->batch;
        if (!check_range(li, 0u, llr_l, 4u) ||
            (lo != nil && !check_range(lo, 0u, llr_l, 4u)) ||
            (bo != nil && !check_range(bo, 0u, bit_l, 1u)) ||
            (io != nil && !check_range(io, 0u, it_l, 4u)) ||
            (co != nil && !check_range(co, 0u, cv_l, 1u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {lo, bo, io, co};
        size_t oo[4] = {0u, 0u, 0u, 0u};
        size_t ol[4] = {lo != nil ? llr_l : 0u, bo != nil ? bit_l : 0u,
                        io != nil ? it_l : 0u, co != nil ? cv_l : 0u};
        id<MTLBuffer> ins[1] = {li};
        size_t ino[1] = {0u};
        size_t inl[1] = {llr_l};
        if (check_m_x_n_overlaps(outs, oo, ol, 4, ins, ino, inl, 1) != BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(li) || is_private_buf(lo) ||
                             is_private_buf(bo) || is_private_buf(io) ||
                             is_private_buf(co);
        if ((ctx->mode == BM_COMM_CPU || ctx->mode == BM_COMM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)params->batch *
                              (uint64_t)graph->host.n_edges *
                              (uint64_t)graph->host.lifting_z *
                              (uint64_t)params->max_iters;
        const bm_comm_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_COMM_CPU) {
            return bm_cpu_comm_ldpc_decode_f32(
                &graph->host, (const float *)li.contents,
                lo != nil ? (float *)lo.contents : NULL,
                bo != nil ? (uint8_t *)bo.contents : NULL,
                io != nil ? (uint32_t *)io.contents : NULL,
                co != nil ? (uint8_t *)co.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmCommScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, COMM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[COMM_SC_SH_STAT];
        const uint32_t total = params->batch;

        if (eff == BM_COMM_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_ldpc_decode_core(
                ctx, cb, sc, graph, li, 0u, lo, 0u, bo, 0u, io, 0u, co, 0u,
                st_buf, 0u, st_buf, 16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            const float *s4 = (const float *)st_buf.contents;
            const uint32_t *c4 =
                (const uint32_t *)((const uint8_t *)st_buf.contents + 16u);
            bm_status fst = summary_err_to_status(s4[3]);
            const uint32_t g_it = c4[0], g_cv = c4[1];
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->total_iters = g_it;
                info->converged_count = g_cv;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const uint64_t kv[8] = {
            total,                  graph->host.n_bg_rows,
            graph->host.n_bg_cols,  graph->host.lifting_z,
            graph->host.n_edges,    params->max_iters,
            (uint64_t)params->method, params->flags};
        const uint64_t key = shape_key_comm(kv, 8);
        const double frac =
            hetero_choose_frac(ctx, COMM_OP_LDPC, key, (double)total, 0.72);
        if (frac <= 0.0) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_comm_ldpc_decode_f32(
                &graph->host, (const float *)li.contents,
                lo != nil ? (float *)lo.contents : NULL,
                bo != nil ? (uint8_t *)bo.contents : NULL,
                io != nil ? (uint32_t *)io.contents : NULL,
                co != nil ? (uint8_t *)co.contents : NULL, params, info);
        }
        uint64_t align = 1ull;
        if (lo != nil) align = lcm_u64(align, cacheline_step_u64(n_code * 4ull));
        if (bo != nil) align = lcm_u64(align, cacheline_step_u64(n_bytes));
        if (io != nil) align = lcm_u64(align, cacheline_step_u64(4ull));
        if (co != nil) align = lcm_u64(align, cacheline_step_u64(1ull));
        const uint32_t gpu_n = compute_aligned_gpu_count(total, align, frac);
        if (gpu_n >= total) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_ldpc_decode_core(
                ctx, cb, sc, graph, li, 0u, lo, 0u, bo, 0u, io, 0u, co, 0u,
                st_buf, 0u, st_buf, 16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            const float *s4 = (const float *)st_buf.contents;
            const uint32_t *c4 =
                (const uint32_t *)((const uint8_t *)st_buf.contents + 16u);
            bm_status fst = summary_err_to_status(s4[3]);
            const uint32_t g_it = c4[0], g_cv = c4[1];
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->total_iters = g_it;
                info->converged_count = g_cv;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const int cal_wait = want_hetero_cal_wait(ctx, COMM_OP_LDPC, key);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_ldpc_decode_core(
            ctx, cb, sc, graph, li, 0u, lo, 0u, bo, 0u, io, 0u, co, 0u, st_buf,
            0u, st_buf, 16u, params, 0u, gpu_n);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_c0 = bm_cpu_now_ns();
        [cb commit];

        uint32_t c_it = 0u, c_cv = 0u;
        bm_status cst = bm_cpu_comm_ldpc_decode_range(
            &graph->host, (const float *)li.contents,
            lo != nil ? (float *)lo.contents : NULL,
            bo != nil ? (uint8_t *)bo.contents : NULL,
            io != nil ? (uint32_t *)io.contents : NULL,
            co != nil ? (uint8_t *)co.contents : NULL, params, gpu_n, total,
            &c_it, &c_cv);
        const uint64_t t_c1 = bm_cpu_now_ns();

        bm_status wst = BM_OK;
        uint64_t gns_u = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) wst = BM_ERR_GPU;
            else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            wst = wait_event_spin(ctx, sig);
            if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                wst = BM_ERR_GPU;
            }
        }
        const uint64_t t_end = bm_cpu_now_ns();
        const float *s4 = (const float *)st_buf.contents;
        const uint32_t *c4 =
            (const uint32_t *)((const uint8_t *)st_buf.contents + 16u);
        bm_status gst = wst == BM_OK ? summary_err_to_status(s4[3]) : wst;
        const uint32_t g_it = wst == BM_OK ? c4[0] : 0u;
        const uint32_t g_cv = wst == BM_OK ? c4[1] : 0u;
        bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK) {
            const uint64_t lns =
                (sig == 0ull && gns_u > 0ull)
                    ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u,
                                            t_c1 - t_c0)
                    : 0ull;
            hetero_record(ctx, COMM_OP_LDPC, key, (double)gpu_n,
                          (double)(total - gpu_n), gns_u, t_c1 - t_c0, lns,
                          t_end - t_c0, t_end, sig == 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_n;
            info->cpu_items = total - gpu_n;
            info->total_iters = g_it + c_it;
            info->converged_count = g_cv + c_cv;
            info->gpu_ns = (double)gns_u;
        }
        return fst;
    }
}

// 5. Synchronous Polar SC / SCL Decoder
bm_status bm_gpu_comm_polar_decode_f32(bm_gpu_comm *ctx, void *llr_in_buf,
                                       void *frozen_mask_buf,
                                       void *u_hat_out_buf, void *pm_out_buf,
                                       void *crc_pass_out_buf,
                                       const bm_comm_polar_params *params,
                                       bm_comm_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status pst = bm_comm_polar_params_check(params);
    if (pst != BM_OK) return pst;

    @autoreleasepool {
        id<MTLBuffer> li = (__bridge id<MTLBuffer>)llr_in_buf;
        id<MTLBuffer> fz = (__bridge id<MTLBuffer>)frozen_mask_buf;
        id<MTLBuffer> uo = (__bridge id<MTLBuffer>)u_hat_out_buf;
        id<MTLBuffer> pm = (__bridge id<MTLBuffer>)pm_out_buf;
        id<MTLBuffer> cr = (__bridge id<MTLBuffer>)crc_pass_out_buf;

        const size_t llr_l =
            (size_t)params->batch * (size_t)params->n_bits * 4u;
        const size_t fz_l = (size_t)params->n_bits;
        const size_t u_l =
            (size_t)params->batch * ((size_t)params->n_bits >> 3u);
        const size_t pm_l = pm != nil ? (size_t)params->batch * 4u : 0u;
        const size_t cr_l = cr != nil ? (size_t)params->batch : 0u;
        if (!check_range(li, 0u, llr_l, 4u) ||
            !check_range(fz, 0u, fz_l, 1u) ||
            !check_range(uo, 0u, u_l, 1u) ||
            (pm != nil && !check_range(pm, 0u, pm_l, 4u)) ||
            (cr != nil && !check_range(cr, 0u, cr_l, 1u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {uo, pm, cr};
        size_t oo[3] = {0u, 0u, 0u};
        size_t ol[3] = {u_l, pm_l, cr_l};
        id<MTLBuffer> ins[2] = {li, fz};
        size_t ino[2] = {0u, 0u};
        size_t inl[2] = {llr_l, fz_l};
        if (check_m_x_n_overlaps(outs, oo, ol, 3, ins, ino, inl, 2) != BM_OK) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(li) || is_private_buf(fz) ||
                             is_private_buf(uo) || is_private_buf(pm) ||
                             is_private_buf(cr);
        if ((ctx->mode == BM_COMM_CPU || ctx->mode == BM_COMM_HETERO) &&
            any_priv) {
            return BM_ERR_ARG;
        }
        // Enforce identical CRC info-bit count validation on shared frozen_mask
        // across CPU, shared-GPU, and HETERO.
        if (!is_private_buf(fz) && params->crc_kind != BM_COMM_CRC_NONE) {
            const uint8_t *fm = (const uint8_t *)fz.contents;
            uint32_t kt = 0u;
            for (uint32_t i = 0u; i < params->n_bits; i++) {
                if (fm[i] == 0u) kt++;
            }
            const uint32_t cl =
                (params->crc_kind == BM_COMM_CRC_11) ? 11u : 24u;
            if (kt <= cl) return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)params->batch *
                              (uint64_t)params->n_bits *
                              (uint64_t)params->list_size * 8ull;
        const bm_comm_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_COMM_CPU) {
            return bm_cpu_comm_polar_decode_f32(
                (const float *)li.contents, (const uint8_t *)fz.contents,
                (uint8_t *)uo.contents, pm != nil ? (float *)pm.contents : NULL,
                cr != nil ? (uint8_t *)cr.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmCommScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, COMM_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> st_buf = sc->_sh[COMM_SC_SH_STAT];
        const uint32_t total = params->batch;

        if (eff == BM_COMM_GPU) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_polar_decode_core(
                ctx, cb, sc, li, 0u, fz, 0u, uo, 0u, pm, 0u, cr, 0u, st_buf, 0u,
                st_buf, 16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            const float *s4 = (const float *)st_buf.contents;
            const uint32_t *c4 =
                (const uint32_t *)((const uint8_t *)st_buf.contents + 16u);
            bm_status fst = summary_err_to_status(s4[3]);
            const uint32_t g_crc = c4[0];
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->crc_pass_count = g_crc;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const uint64_t kv[5] = {total, params->n_bits, params->list_size,
                                (uint64_t)params->f_mode,
                                (uint64_t)params->crc_kind};
        const uint64_t key = shape_key_comm(kv, 5);
        const double frac =
            hetero_choose_frac(ctx, COMM_OP_POLAR, key, (double)total, 0.70);
        if (frac <= 0.0) {
            pthread_mutex_unlock(&ctx->lock);
            return bm_cpu_comm_polar_decode_f32(
                (const float *)li.contents, (const uint8_t *)fz.contents,
                (uint8_t *)uo.contents, pm != nil ? (float *)pm.contents : NULL,
                cr != nil ? (uint8_t *)cr.contents : NULL, params, info);
        }
        uint64_t align = cacheline_step_u64((uint64_t)(params->n_bits >> 3u));
        if (pm != nil) align = lcm_u64(align, cacheline_step_u64(4ull));
        if (cr != nil) align = lcm_u64(align, cacheline_step_u64(1ull));
        const uint32_t gpu_n = compute_aligned_gpu_count(total, align, frac);
        if (gpu_n >= total) {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            bm_status est = encode_polar_decode_core(
                ctx, cb, sc, li, 0u, fz, 0u, uo, 0u, pm, 0u, cr, 0u, st_buf, 0u,
                st_buf, 16u, params, 0u, total);
            if (est != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return est;
            }
            double gns = 0.0;
            bm_status wst =
                commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gns : NULL);
            if (wst != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return wst;
            }
            const float *s4 = (const float *)st_buf.contents;
            const uint32_t *c4 =
                (const uint32_t *)((const uint8_t *)st_buf.contents + 16u);
            bm_status fst = summary_err_to_status(s4[3]);
            const uint32_t g_crc = c4[0];
            pthread_mutex_unlock(&ctx->lock);
            if (fst == BM_OK && info != NULL) {
                memset(info, 0, sizeof *info);
                info->gpu_items = total;
                info->crc_pass_count = g_crc;
                info->gpu_ns = gns;
            }
            return fst;
        }

        const int cal_wait = want_hetero_cal_wait(ctx, COMM_OP_POLAR, key);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        bm_status est = encode_polar_decode_core(
            ctx, cb, sc, li, 0u, fz, 0u, uo, 0u, pm, 0u, cr, 0u, st_buf, 0u,
            st_buf, 16u, params, 0u, gpu_n);
        if (est != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return est;
        }
        const uint64_t sig = (cal_wait || info != NULL) ? 0ull : ++ctx->signal;
        if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
        const uint64_t t_c0 = bm_cpu_now_ns();
        [cb commit];

        uint32_t c_crc = 0u;
        bm_status cst = bm_cpu_comm_polar_decode_range(
            (const float *)li.contents, (const uint8_t *)fz.contents,
            (uint8_t *)uo.contents, pm != nil ? (float *)pm.contents : NULL,
            cr != nil ? (uint8_t *)cr.contents : NULL, params, gpu_n, total,
            &c_crc);
        const uint64_t t_c1 = bm_cpu_now_ns();

        bm_status wst = BM_OK;
        uint64_t gns_u = 0ull;
        if (sig == 0ull) {
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) wst = BM_ERR_GPU;
            else if (cb.GPUEndTime > cb.GPUStartTime && cb.GPUStartTime > 0.0) {
                gns_u = (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
            }
        } else {
            wst = wait_event_spin(ctx, sig);
            if (wst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                wst = BM_ERR_GPU;
            }
        }
        const uint64_t t_end = bm_cpu_now_ns();
        const float *s4 = (const float *)st_buf.contents;
        const uint32_t *c4 =
            (const uint32_t *)((const uint8_t *)st_buf.contents + 16u);
        bm_status gst = wst == BM_OK ? summary_err_to_status(s4[3]) : wst;
        const uint32_t g_crc = wst == BM_OK ? c4[0] : 0u;
        bm_status fst = merge_err(gst, cst);
        if (fst == BM_OK && pm != nil) {
            // Guard merged float32 pm_out finiteness.
            const float *pmf = (const float *)pm.contents;
            if (!isfinite(pmf[0]) || !isfinite(pmf[gpu_n - 1u]) ||
                !isfinite(pmf[gpu_n]) || !isfinite(pmf[total - 1u])) {
                fst = BM_ERR_NONFINITE;
            }
        }
        if (fst == BM_OK) {
            const uint64_t lns =
                (sig == 0ull && gns_u > 0ull)
                    ? measure_gpu_launch_ns(cb, t_end - t_c0, gns_u,
                                            t_c1 - t_c0)
                    : 0ull;
            hetero_record(ctx, COMM_OP_POLAR, key, (double)gpu_n,
                          (double)(total - gpu_n), gns_u, t_c1 - t_c0, lns,
                          t_end - t_c0, t_end, sig == 0ull);
        }
        pthread_mutex_unlock(&ctx->lock);
        if (fst == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = gpu_n;
            info->cpu_items = total - gpu_n;
            info->crc_pass_count = g_crc + c_crc;
            info->gpu_ns = (double)gns_u;
        }
        return fst;
    }
}
