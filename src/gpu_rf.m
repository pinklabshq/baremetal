// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/rf.h>
#include <baremetal/timing.h>

// Hidden CPU range-slice workers from src/cpu_rf.c for BM_RF_HETERO.
__attribute__((visibility("hidden"))) bm_status bm_cpu_rf_pulse_compress_range(
    const float *x, const float *ref, float *out,
    const bm_rf_pulse_compress_params *params, uint32_t b_start,
    uint32_t b_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_rf_range_doppler_rx_range(
    const float *cpi, const float *ref, float *rd_out,
    const bm_rf_range_doppler_params *params, uint32_t rx_start, uint32_t rx_end,
    int apply_output);

__attribute__((visibility("hidden"))) bm_status bm_cpu_rf_cfar2d_map_range(
    const float *power_maps, uint8_t *det_mask_out, float *threshold_out,
    bm_rf_cfar_det *dets_out, uint32_t *det_count_out,
    const bm_rf_cfar2d_params *params, uint32_t m_start, uint32_t m_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_rf_das_pts_range(
    const float *rx_data, const float *rx_pos, const float *focal_pts,
    const float *apod, float *out, const bm_rf_das_params *params,
    uint32_t p_start, uint32_t p_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_rf_beamform_freq_range(
    const float *W, const float *X, float *Y,
    const bm_rf_beamform_freq_params *params, uint32_t f_start, uint32_t f_end);

__attribute__((visibility("hidden"))) bm_status bm_cpu_rf_doa_bin_range(
    const float *X, const float *steering, float *spectrum_out,
    float *weights_out, float *eigenvalues_out, const bm_rf_doa_params *params,
    uint32_t b_start, uint32_t b_end, uint32_t *max_sweeps_out);

#define RF_PI 3.14159265358979323846264338327950288
#define RF_TWO_PI 6.28318530717958647692528676655900576
#define RF_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define RF_HETERO_CAL_CALLS 4u
#define RF_HETERO_RATE_WEIGHT 0.5
#define RF_HETERO_SNAP_RATIO 1.15
#define RF_HETERO_OH_CAP_NS 80000ull
#define RF_HETERO_HYSTERESIS 0.02
#define RF_HETERO_MIN_FRAC 0.08
#define RF_HETERO_MAX_FRAC 0.96
#define RF_AUTO_GPU_MIN_WORK 65536ull
#define RF_DEFAULT_FLOOR_EPS 1.0e-12f
#define RF_DEFAULT_JACOBI_SWEEPS 12u
#define RF_BIG_FFT_SCRATCH_CAP (64u << 20)
#define RF_RD_CHUNK_BYTES (16u << 20)

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_rf_mode m)
{
    return m >= BM_RF_AUTO && m <= BM_RF_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int mul_ov_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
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

static inline int bufs_partial_overlap(id<MTLBuffer> a, size_t a_off,
                                       id<MTLBuffer> b, size_t b_off,
                                       size_t len)
{
    if (a == nil || b == nil || len == 0u) return 0;
    if (a == b && a_off == b_off) return 0;
    return bufs_overlap(a, a_off, len, b, b_off, len);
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

static inline uint64_t shape_key_rf(uint32_t a, uint32_t b, uint32_t c,
                                    uint32_t d)
{
    uint64_t h = (uint64_t)a * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t)b * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t)c * 0x94D049BB133111EBull;
    h ^= (uint64_t)d * 0xD6E8FEB86659FD93ull;
    h ^= h >> 33;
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

typedef struct gpu_rf_pc_p {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t n_samples;
    uint32_t ref_len;
    uint32_t n_fft;
    uint32_t out_len;
    uint32_t window;
    uint32_t ref_is_spec;
    uint32_t stage_m;
    uint32_t stage_rad;
    uint32_t stage_inv;
    uint32_t out_stride_b; // complex elements per batch row in out
} gpu_rf_pc_p;

typedef struct gpu_rf_rd_p {
    uint32_t n_rx;
    uint32_t rx_start;
    uint32_t rx_count;
    uint32_t n_pulses;
    uint32_t n_samples;
    uint32_t n_range;
    uint32_t n_doppler;
    uint32_t fast_window;
    uint32_t slow_window;
    uint32_t combine;
    uint32_t output;
    uint32_t dop_shift;
    uint32_t is_first_chunk;
    uint32_t is_last_chunk;
    uint32_t tile_r;
    float log_floor;
} gpu_rf_rd_p;

typedef struct gpu_rf_cfar_p {
    uint32_t m_start;
    uint32_t m_count;
    uint32_t n_doppler;
    uint32_t n_range;
    uint32_t gd;
    uint32_t gr;
    uint32_t td;
    uint32_t tr;
    uint32_t method;
    uint32_t range_bc;
    uint32_t os_rank;
    uint32_t n_train;
    uint32_t nms;
    uint32_t has_mask;
    uint32_t has_thresh;
    uint32_t has_dets;
    uint32_t max_dets;
    uint32_t tiles_r;
    uint32_t tiles_d;
    uint32_t num_tgs;
    uint32_t tile_d;
    uint32_t tile_r;
    uint32_t halo_d;
    uint32_t halo_r;
    float alpha;
    float pad0;
    float pad1;
    float pad2;
} gpu_rf_cfar_p;

typedef struct gpu_rf_das_p {
    uint32_t p_start;
    uint32_t p_count;
    uint32_t n_rx;
    uint32_t n_samples;
    uint32_t signal_kind;
    uint32_t interp;
    uint32_t two_way;
    uint32_t has_apod;
    uint32_t per_pt_apod;
    uint32_t has_demod;
    float inv_c;
    float inv_c_fs;
    float t0_fs;
    float two_pi_fc;
    float tx_x;
    float tx_y;
    float tx_z;
    float pad0;
} gpu_rf_das_p;

typedef struct gpu_rf_bf_freq_p {
    uint32_t f_start;
    uint32_t f_count;
    uint32_t n_beams;
    uint32_t n_rx;
    uint32_t n_snap;
    uint32_t conj_w;
    uint32_t pad0;
    uint32_t pad1;
} gpu_rf_bf_freq_p;

typedef struct gpu_rf_doa_p {
    uint32_t b_start;
    uint32_t b_count;
    uint32_t n_rx;
    uint32_t n_snap;
    uint32_t n_grid;
    uint32_t n_sources;
    uint32_t method;
    uint32_t fbss;
    uint32_t per_bin_st;
    uint32_t out_db;
    uint32_t has_weights;
    uint32_t has_eig;
    uint32_t max_sweeps;
    uint32_t n_q_rows; // M for MVDR, M - n_sources for MUSIC
    float diag_load;
    float floor_eps;
} gpu_rf_doa_p;

typedef struct gpu_rf_sum_p {
    uint32_t mode;
    uint32_t count;
    uint32_t pad0;
    uint32_t pad1;
} gpu_rf_sum_p;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Source (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *rf_metal_source_part1(void)
{
    return @
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "#define RF_MAX_FFT     16384u\n"
        "#define RF_TWO_PI      6.2831853071795864769f\n"
        "#define RF_TAYLOR_F1   0.341897257f\n"
        "#define RF_TAYLOR_F2   -0.0149964777f\n"
        "#define RF_TAYLOR_F3   0.00372906027f\n"
        "#define RF_TAYLOR_IPK  0.601952851f\n"
        "#define RF_CHOL_TOL    1.0e-18f\n"
        "#define RF_JACOBI_TOL  2.0e-5f\n"
        "\n"
        "struct PcP {\n"
        "    uint b_start; uint b_count; uint n_samples; uint ref_len;\n"
        "    uint n_fft; uint out_len; uint window; uint ref_is_spec;\n"
        "    uint stage_m; uint stage_rad; uint stage_inv; uint out_stride_b;\n"
        "};\n"
        "struct RdP {\n"
        "    uint n_rx; uint rx_start; uint rx_count; uint n_pulses;\n"
        "    uint n_samples; uint n_range; uint n_doppler; uint fast_window;\n"
        "    uint slow_window; uint combine; uint output; uint dop_shift;\n"
        "    uint is_first_chunk; uint is_last_chunk; uint tile_r; float log_floor;\n"
        "};\n"
        "struct CfarP {\n"
        "    uint m_start; uint m_count; uint n_doppler; uint n_range;\n"
        "    uint gd; uint gr; uint td; uint tr;\n"
        "    uint method; uint range_bc; uint os_rank; uint n_train;\n"
        "    uint nms; uint has_mask; uint has_thresh; uint has_dets;\n"
        "    uint max_dets; uint tiles_r; uint tiles_d; uint num_tgs;\n"
        "    uint tile_d; uint tile_r; uint halo_d; uint halo_r;\n"
        "    float alpha; float pad0; float pad1; float pad2;\n"
        "};\n"
        "struct DasP {\n"
        "    uint p_start; uint p_count; uint n_rx; uint n_samples;\n"
        "    uint signal_kind; uint interp; uint two_way; uint has_apod;\n"
        "    uint per_pt_apod; uint has_demod; float inv_c; float inv_c_fs;\n"
        "    float t0_fs; float two_pi_fc; float tx_x; float tx_y;\n"
        "    float tx_z; float pad0;\n"
        "};\n"
        "struct BfFreqP {\n"
        "    uint f_start; uint f_count; uint n_beams; uint n_rx;\n"
        "    uint n_snap; uint conj_w; uint pad0; uint pad1;\n"
        "};\n"
        "struct DoaP {\n"
        "    uint b_start; uint b_count; uint n_rx; uint n_snap;\n"
        "    uint n_grid; uint n_sources; uint method; uint fbss;\n"
        "    uint per_bin_st; uint out_db; uint has_weights; uint has_eig;\n"
        "    uint max_sweeps; uint n_q_rows; float diag_load; float floor_eps;\n"
        "};\n"
        "struct SumP {\n"
        "    uint mode; uint count; uint pad0; uint pad1;\n"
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
        "static inline float eval_win(uint kind, uint idx, uint len) {\n"
        "    if (kind == 0u || len <= 1u) return 1.0f;\n"
        "    float inv_l = 1.0f / float(len);\n"
        "    if (kind == 1u) return 0.5f - 0.5f * precise::cos(RF_TWO_PI * float(idx) * inv_l);\n"
        "    if (kind == 2u) return 0.54f - 0.46f * precise::cos(RF_TWO_PI * float(idx) * inv_l);\n"
        "    if (kind == 3u) {\n"
        "        float ph = RF_TWO_PI * float(idx) * inv_l;\n"
        "        return 0.42f - 0.5f * precise::cos(ph) + 0.08f * precise::cos(2.0f * ph);\n"
        "    }\n"
        "    float ph = RF_TWO_PI * (float(idx) + 0.5f) * inv_l;\n"
        "    float v = 1.0f + 2.0f * (-RF_TAYLOR_F1 * precise::cos(ph)\n"
        "                           + RF_TAYLOR_F2 * precise::cos(2.0f * ph)\n"
        "                           - RF_TAYLOR_F3 * precise::cos(3.0f * ph));\n"
        "    return v * RF_TAYLOR_IPK;\n"
        "}\n"
        "static inline void radix4_b(thread float2 &x0, thread float2 &x1,\n"
        "                            thread float2 &x2, thread float2 &x3, bool inv) {\n"
        "    float2 a0 = x0 + x2, a1 = x0 - x2;\n"
        "    float2 a2 = x1 + x3, a3 = x1 - x3;\n"
        "    x0 = a0 + a2;\n"
        "    x2 = a0 - a2;\n"
        "    if (!inv) {\n"
        "        x1 = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "        x3 = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "    } else {\n"
        "        x1 = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "        x3 = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "    }\n"
        "}\n"
        "// Zero-division, zero-spill in-TG Stockham radix-4 / radix-2 1D FFT (N <= 4096).\n"
        "static inline void tg_fft_1d(threadgroup float2 *sm, uint N, uint tid,\n"
        "                             uint tg_sz, device const float2 *tw, bool inv) {\n"
        "    const uint tw_base = RF_MAX_FFT / N;\n"
        "    const uint tw_mask = RF_MAX_FFT - 1u;\n"
        "    const uint q = N >> 2u;\n"
        "    uint m = 1u;\n"
        "    uint shift = 0u;\n"
        "    if (tg_sz >= q) {\n"
        "        // Fast register-only path: <= 1 butterfly per thread, 0 arrays, 0 stack spills!\n"
        "        while ((m << 2u) <= N) {\n"
        "            uint step = (q >> shift) * tw_base;\n"
        "            float2 x0, x1, x2, x3;\n"
        "            uint ob = 0u;\n"
        "            if (tid < q) {\n"
        "                uint j = tid >> shift;\n"
        "                uint k = tid & (m - 1u);\n"
        "                x0 = sm[swz16(tid)];\n"
        "                x1 = sm[swz16(tid + q)];\n"
        "                x2 = sm[swz16(tid + (q << 1u))];\n"
        "                x3 = sm[swz16(tid + 3u * q)];\n"
        "                if (m > 1u) {\n"
        "                    uint i1 = (k * step) & tw_mask;\n"
        "                    float2 w1 = tw[i1];\n"
        "                    float2 w2 = tw[(i1 << 1u) & tw_mask];\n"
        "                    float2 w3 = tw[(3u * i1) & tw_mask];\n"
        "                    if (inv) { w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y; }\n"
        "                    x1 = cmul(x1, w1); x2 = cmul(x2, w2); x3 = cmul(x3, w3);\n"
        "                }\n"
        "                radix4_b(x0, x1, x2, x3, inv);\n"
        "                ob = (j << (shift + 2u)) + k;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid < q) {\n"
        "                sm[swz16(ob)]           = x0;\n"
        "                sm[swz16(ob + m)]       = x1;\n"
        "                sm[swz16(ob + (m << 1u))] = x2;\n"
        "                sm[swz16(ob + 3u * m)]  = x3;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            m <<= 2u;\n"
        "            shift += 2u;\n"
        "        }\n"
        "        if (m < N) {\n"
        "            const uint half_n = N >> 1u;\n"
        "            float2 a0 = float2(0.0f), a1 = float2(0.0f);\n"
        "            float2 b0 = float2(0.0f), b1 = float2(0.0f);\n"
        "            uint k0 = tid, k1 = tid + tg_sz;\n"
        "            if (k0 < half_n) {\n"
        "                float2 x0 = sm[swz16(k0)];\n"
        "                float2 x1 = sm[swz16(k0 + half_n)];\n"
        "                float2 w = tw[(k0 * tw_base) & tw_mask];\n"
        "                if (inv) w.y = -w.y;\n"
        "                x1 = cmul(x1, w);\n"
        "                a0 = x0 + x1; a1 = x0 - x1;\n"
        "            }\n"
        "            if (k1 < half_n) {\n"
        "                float2 x0 = sm[swz16(k1)];\n"
        "                float2 x1 = sm[swz16(k1 + half_n)];\n"
        "                float2 w = tw[(k1 * tw_base) & tw_mask];\n"
        "                if (inv) w.y = -w.y;\n"
        "                x1 = cmul(x1, w);\n"
        "                b0 = x0 + x1; b1 = x0 - x1;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (k0 < half_n) { sm[swz16(k0)] = a0; sm[swz16(k0 + half_n)] = a1; }\n"
        "            if (k1 < half_n) { sm[swz16(k1)] = b0; sm[swz16(k1 + half_n)] = b1; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    while ((m << 2u) <= N) {\n"
        "        uint step = (q >> shift) * tw_base;\n"
        "        float2 r0[4], r1[4], r2[4], r3[4];\n"
        "        uint oidx[4];\n"
        "        uint cnt = 0u;\n"
        "        for (uint id = tid; id < q; id += tg_sz) {\n"
        "            uint j = id >> shift;\n"
        "            uint k = id & (m - 1u);\n"
        "            float2 x0 = sm[swz16(id)];\n"
        "            float2 x1 = sm[swz16(id + q)];\n"
        "            float2 x2 = sm[swz16(id + (q << 1u))];\n"
        "            float2 x3 = sm[swz16(id + 3u * q)];\n"
        "            if (m > 1u) {\n"
        "                uint i1 = (k * step) & tw_mask;\n"
        "                float2 w1 = tw[i1];\n"
        "                float2 w2 = tw[(i1 << 1u) & tw_mask];\n"
        "                float2 w3 = tw[(3u * i1) & tw_mask];\n"
        "                if (inv) { w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y; }\n"
        "                x1 = cmul(x1, w1); x2 = cmul(x2, w2); x3 = cmul(x3, w3);\n"
        "            }\n"
        "            radix4_b(x0, x1, x2, x3, inv);\n"
        "            r0[cnt] = x0; r1[cnt] = x1; r2[cnt] = x2; r3[cnt] = x3;\n"
        "            oidx[cnt] = (j << (shift + 2u)) + k;\n"
        "            cnt++;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint u = 0u; u < cnt; u++) {\n"
        "            uint ob = oidx[u];\n"
        "            sm[swz16(ob)]           = r0[u];\n"
        "            sm[swz16(ob + m)]       = r1[u];\n"
        "            sm[swz16(ob + (m << 1u))] = r2[u];\n"
        "            sm[swz16(ob + 3u * m)]  = r3[u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        m <<= 2u;\n"
        "        shift += 2u;\n"
        "    }\n"
        "    if (m < N) {\n"
        "        const uint half_n = N >> 1u;\n"
        "        float2 r0[8], r1[8];\n"
        "        uint oidx[8];\n"
        "        uint cnt = 0u;\n"
        "        for (uint k = tid; k < half_n; k += tg_sz) {\n"
        "            float2 x0 = sm[swz16(k)];\n"
        "            float2 x1 = sm[swz16(k + half_n)];\n"
        "            float2 w = tw[(k * tw_base) & tw_mask];\n"
        "            if (inv) w.y = -w.y;\n"
        "            x1 = cmul(x1, w);\n"
        "            r0[cnt] = x0 + x1; r1[cnt] = x0 - x1;\n"
        "            oidx[cnt] = k;\n"
        "            cnt++;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint u = 0u; u < cnt; u++) {\n"
        "            uint k = oidx[u];\n"
        "            sm[swz16(k)] = r0[u];\n"
        "            sm[swz16(k + half_n)] = r1[u];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Zero-division, zero-spill Simdgroup Stockham 1D FFT (N <= 512, 32 threads).\n"
        "static inline void sg_fft_1d(threadgroup float2 *sm, uint N, uint sgl,\n"
        "                             device const float2 *tw, bool inv) {\n"
        "    const uint tw_base = RF_MAX_FFT / N;\n"
        "    const uint tw_mask = RF_MAX_FFT - 1u;\n"
        "    const uint q = N >> 2u;\n"
        "    uint m = 1u;\n"
        "    uint shift = 0u;\n"
        "    while ((m << 2u) <= N) {\n"
        "        uint step = (q >> shift) * tw_base;\n"
        "        float2 a0=0,a1=0,a2=0,a3=0, b0=0,b1=0,b2=0,b3=0;\n"
        "        float2 c0=0,c1=0,c2=0,c3=0, d0=0,d1=0,d2=0,d3=0;\n"
        "        uint oa=0u, ob=0u, oc=0u, od=0u;\n"
        "#define SG_R4_LD(ID, X0, X1, X2, X3, OB) do { \\\n"
        "            uint j = (ID) >> shift; uint k = (ID) & (m - 1u); \\\n"
        "            X0 = sm[swz16(ID)]; X1 = sm[swz16((ID) + q)]; \\\n"
        "            X2 = sm[swz16((ID) + (q << 1u))]; X3 = sm[swz16((ID) + 3u * q)]; \\\n"
        "            if (m > 1u) { \\\n"
        "                uint i1 = (k * step) & tw_mask; \\\n"
        "                float2 w1 = tw[i1], w2 = tw[(i1 << 1u) & tw_mask], w3 = tw[(3u * i1) & tw_mask]; \\\n"
        "                if (inv) { w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y; } \\\n"
        "                X1 = cmul(X1, w1); X2 = cmul(X2, w2); X3 = cmul(X3, w3); \\\n"
        "            } \\\n"
        "            radix4_b(X0, X1, X2, X3, inv); \\\n"
        "            OB = (j << (shift + 2u)) + k; \\\n"
        "        } while (0)\n"
        "#define SG_R4_ST(X0, X1, X2, X3, OB) do { \\\n"
        "            sm[swz16(OB)] = X0; sm[swz16((OB) + m)] = X1; \\\n"
        "            sm[swz16((OB) + (m << 1u))] = X2; sm[swz16((OB) + 3u * m)] = X3; \\\n"
        "        } while (0)\n"
        "        if (sgl < q)        SG_R4_LD(sgl,       a0, a1, a2, a3, oa);\n"
        "        if (sgl + 32u < q)  SG_R4_LD(sgl + 32u, b0, b1, b2, b3, ob);\n"
        "        if (sgl + 64u < q)  SG_R4_LD(sgl + 64u, c0, c1, c2, c3, oc);\n"
        "        if (sgl + 96u < q)  SG_R4_LD(sgl + 96u, d0, d1, d2, d3, od);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sgl < q)        SG_R4_ST(a0, a1, a2, a3, oa);\n"
        "        if (sgl + 32u < q)  SG_R4_ST(b0, b1, b2, b3, ob);\n"
        "        if (sgl + 64u < q)  SG_R4_ST(c0, c1, c2, c3, oc);\n"
        "        if (sgl + 96u < q)  SG_R4_ST(d0, d1, d2, d3, od);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "#undef SG_R4_LD\n"
        "#undef SG_R4_ST\n"
        "        m <<= 2u;\n"
        "        shift += 2u;\n"
        "    }\n"
        "    if (m < N) {\n"
        "        const uint half_n = N >> 1u;\n"
        "        float2 p0=0,p1=0, q0=0,q1=0, r0=0,r1=0, s0=0,s1=0;\n"
        "        float2 t0=0,t1=0, u0=0,u1=0, v0=0,v1=0, z0=0,z1=0;\n"
        "#define SG_R2_LD(K, Y0, Y1) do { \\\n"
        "            float2 x0 = sm[swz16(K)], x1 = sm[swz16((K) + half_n)]; \\\n"
        "            float2 w = tw[((K) * tw_base) & tw_mask]; if (inv) w.y = -w.y; \\\n"
        "            x1 = cmul(x1, w); Y0 = x0 + x1; Y1 = x0 - x1; \\\n"
        "        } while (0)\n"
        "        if (sgl < half_n)        SG_R2_LD(sgl,        p0, p1);\n"
        "        if (sgl + 32u < half_n)  SG_R2_LD(sgl + 32u,  q0, q1);\n"
        "        if (sgl + 64u < half_n)  SG_R2_LD(sgl + 64u,  r0, r1);\n"
        "        if (sgl + 96u < half_n)  SG_R2_LD(sgl + 96u,  s0, s1);\n"
        "        if (sgl + 128u < half_n) SG_R2_LD(sgl + 128u, t0, t1);\n"
        "        if (sgl + 160u < half_n) SG_R2_LD(sgl + 160u, u0, u1);\n"
        "        if (sgl + 192u < half_n) SG_R2_LD(sgl + 192u, v0, v1);\n"
        "        if (sgl + 224u < half_n) SG_R2_LD(sgl + 224u, z0, z1);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sgl < half_n)        { sm[swz16(sgl)]        = p0; sm[swz16(sgl + half_n)]        = p1; }\n"
        "        if (sgl + 32u < half_n)  { sm[swz16(sgl + 32u)]  = q0; sm[swz16(sgl + 32u + half_n)]  = q1; }\n"
        "        if (sgl + 64u < half_n)  { sm[swz16(sgl + 64u)]  = r0; sm[swz16(sgl + 64u + half_n)]  = r1; }\n"
        "        if (sgl + 96u < half_n)  { sm[swz16(sgl + 96u)]  = s0; sm[swz16(sgl + 96u + half_n)]  = s1; }\n"
        "        if (sgl + 128u < half_n) { sm[swz16(sgl + 128u)] = t0; sm[swz16(sgl + 128u + half_n)] = t1; }\n"
        "        if (sgl + 160u < half_n) { sm[swz16(sgl + 160u)] = u0; sm[swz16(sgl + 160u + half_n)] = u1; }\n"
        "        if (sgl + 192u < half_n) { sm[swz16(sgl + 192u)] = v0; sm[swz16(sgl + 192u + half_n)] = v1; }\n"
        "        if (sgl + 224u < half_n) { sm[swz16(sgl + 224u)] = z0; sm[swz16(sgl + 224u + half_n)] = z1; }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "#undef SG_R2_LD\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void rf_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                        constant uint &count [[buffer(1)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) buf[gid] = 0u;\n"
        "}\n"
        "kernel void rf_zero_f32(device float *buf [[buffer(0)]],\n"
        "                        constant uint &count [[buffer(1)]],\n"
        "                        uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count) buf[gid] = 0.0f;\n"
        "}\n"
        "kernel void rf_check_finite_f32(device const float *buf [[buffer(0)]],\n"
        "                                device atomic_uint *err_buf [[buffer(1)]],\n"
        "                                constant uint &count [[buffer(2)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < count && !isfinite(buf[gid])) record_err(err_buf, 1u);\n"
        "}\n"
        "kernel void rf_finalize_summary_f32(device const uint *err_buf [[buffer(0)]],\n"
        "                                    device const uint *cnt_buf [[buffer(1)]],\n"
        "                                    device float *sum_out [[buffer(2)]],\n"
        "                                    constant SumP &P [[buffer(3)]],\n"
        "                                    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    uint ec = err_buf[0];\n"
        "    float2 dc = df_from_u32(cnt_buf[0]);\n"
        "    float2 a1 = df_from_u32(cnt_buf[1]);\n"
        "    sum_out[0] = dc.x;\n"
        "    sum_out[1] = a1.x;\n"
        "    sum_out[2] = float(P.count);\n"
        "    sum_out[3] = (ec == 1u) ? 1.0f : ((ec == 2u) ? 2.0f : 0.0f);\n"
        "}\n"
        "\n"
        "// Pillar 1a: Precompute conj(FFT(ref)) / n_fft (n_fft <= 4096 in TG).\n"
        "kernel void rf_ref_fft_conj_tg_f32(\n"
        "    device const float *ref_buf [[buffer(0)]],\n"
        "    device float2 *h_out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    device atomic_uint *err_buf [[buffer(3)]],\n"
        "    constant PcP &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    const uint N = P.n_fft;\n"
        "    const float inv_n = 1.0f / float(N);\n"
        "    bool bad = false;\n"
        "    for (uint i = tid; i < N; i += tg_sz) {\n"
        "        float2 v = float2(0.0f, 0.0f);\n"
        "        if (i < P.ref_len) {\n"
        "            v = ld_c32(ref_buf, ulong(i));\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "        }\n"
        "        sm[swz16(i)] = v;\n"
        "    }\n"
        "    if (bad) record_err(err_buf, 1u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.ref_is_spec == 0u) tg_fft_1d(sm, N, tid, tg_sz, tw, false);\n"
        "    for (uint i = tid; i < N; i += tg_sz) {\n"
        "        float2 h = sm[swz16(i)];\n"
        "        float2 hc = float2(h.x * inv_n, -h.y * inv_n);\n"
        "        if (!isfinite(hc.x) || !isfinite(hc.y)) record_err(err_buf, 1u);\n"
        "        h_out[i] = hc;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 1a: Fused single-pass TG-resident pulse compression (n_fft <= 4096).\n"
        "kernel void rf_pc_tg_f32(\n"
        "    device const float *x_buf [[buffer(0)]],\n"
        "    device const float2 *h_conj [[buffer(1)]],\n"
        "    device float *out_buf [[buffer(2)]],\n"
        "    device const float2 *tw [[buffer(3)]],\n"
        "    device atomic_uint *err_buf [[buffer(4)]],\n"
        "    constant PcP &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.b_count) return;\n"
        "    const uint b = P.b_start + tgid;\n"
        "    const uint N = P.n_fft;\n"
        "    const ulong x_base = ulong(b) * ulong(P.n_samples);\n"
        "    const ulong o_base = ulong(tgid + ((P.out_stride_b == 0u) ? P.b_start : 0u)) * ulong(P.out_len);\n"
        "    bool bad = false;\n"
        "    for (uint i = tid; i < N; i += tg_sz) {\n"
        "        float2 v = float2(0.0f, 0.0f);\n"
        "        if (i < P.n_samples) {\n"
        "            v = ld_c32(x_buf, x_base + ulong(i));\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "            if (P.window != 0u) v *= eval_win(P.window, i, P.n_samples);\n"
        "        }\n"
        "        sm[swz16(i)] = v;\n"
        "    }\n"
        "    if (bad) record_err(err_buf, 1u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_1d(sm, N, tid, tg_sz, tw, false);\n"
        "    for (uint i = tid; i < N; i += tg_sz) {\n"
        "        sm[swz16(i)] = cmul(sm[swz16(i)], h_conj[i]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_1d(sm, N, tid, tg_sz, tw, true);\n"
        "    for (uint i = tid; i < P.out_len; i += tg_sz) {\n"
        "        float2 v = sm[swz16(i)];\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) record_err(err_buf, 1u);\n"
        "        st_c32(out_buf, o_base + ulong(i), v);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 1a Global fallback for n_fft = 8192 or 16384.\n"
        "kernel void rf_pc_load_global_f32(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float2 *dst [[buffer(1)]],\n"
        "    device atomic_uint *err_buf [[buffer(2)]],\n"
        "    constant PcP &P [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.y >= P.b_count || gid.x >= P.n_fft) return;\n"
        "    uint b = P.b_start + gid.y;\n"
        "    float2 v = float2(0.0f, 0.0f);\n"
        "    if (gid.x < P.n_samples) {\n"
        "        v = ld_c32(src, ulong(b) * ulong(P.n_samples) + ulong(gid.x));\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) record_err(err_buf, 1u);\n"
        "        if (P.window != 0u) v *= eval_win(P.window, gid.x, P.n_samples);\n"
        "    }\n"
        "    dst[ulong(gid.y) * ulong(P.n_fft) + ulong(gid.x)] = v;\n"
        "}\n"
        "kernel void rf_fft_stage_global_f32(\n"
        "    device const float2 *src [[buffer(0)]],\n"
        "    device float2 *dst [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    constant PcP &P [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    const uint N = P.n_fft;\n"
        "    const uint m = P.stage_m;\n"
        "    const bool inv = (P.stage_inv != 0u);\n"
        "    const uint tw_base = RF_MAX_FFT / N;\n"
        "    const uint tw_mask = RF_MAX_FFT - 1u;\n"
        "    if (gid.y >= P.b_count) return;\n"
        "    const ulong base = ulong(gid.y) * ulong(N);\n"
        "    if (P.stage_rad == 4u) {\n"
        "        const uint q = N >> 2u;\n"
        "        if (gid.x >= q) return;\n"
        "        uint j = gid.x / m;\n"
        "        uint k = gid.x - j * m;\n"
        "        uint sc = N / (m << 2u);\n"
        "        uint ib = j * m + k;\n"
        "        float2 x0 = src[base + ulong(ib)];\n"
        "        float2 x1 = src[base + ulong(ib + q)];\n"
        "        float2 x2 = src[base + ulong(ib + 2u * q)];\n"
        "        float2 x3 = src[base + ulong(ib + 3u * q)];\n"
        "        if (m > 1u) {\n"
        "            uint i1 = (k * sc * tw_base) & tw_mask;\n"
        "            float2 w1 = tw[i1], w2 = tw[(2u * i1) & tw_mask], w3 = tw[(3u * i1) & tw_mask];\n"
        "            if (inv) { w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y; }\n"
        "            x1 = cmul(x1, w1); x2 = cmul(x2, w2); x3 = cmul(x3, w3);\n"
        "        }\n"
        "        radix4_b(x0, x1, x2, x3, inv);\n"
        "        uint ob = j * (m << 2u) + k;\n"
        "        dst[base + ulong(ob)]           = x0;\n"
        "        dst[base + ulong(ob + m)]       = x1;\n"
        "        dst[base + ulong(ob + 2u * m)]  = x2;\n"
        "        dst[base + ulong(ob + 3u * m)]  = x3;\n"
        "    } else {\n"
        "        const uint half_n = N >> 1u;\n"
        "        if (gid.x >= half_n) return;\n"
        "        float2 x0 = src[base + ulong(gid.x)];\n"
        "        float2 x1 = src[base + ulong(gid.x + half_n)];\n"
        "        float2 w = tw[(gid.x * tw_base) & tw_mask];\n"
        "        if (inv) w.y = -w.y;\n"
        "        x1 = cmul(x1, w);\n"
        "        dst[base + ulong(gid.x)]          = x0 + x1;\n"
        "        dst[base + ulong(gid.x + half_n)] = x0 - x1;\n"
        "    }\n"
        "}\n"
        "kernel void rf_ref_conj_scale_global_f32(\n"
        "    device float2 *h_buf [[buffer(0)]],\n"
        "    device atomic_uint *err_buf [[buffer(1)]],\n"
        "    constant PcP &P [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= P.n_fft) return;\n"
        "    float inv_n = 1.0f / float(P.n_fft);\n"
        "    float2 h = h_buf[gid];\n"
        "    float2 hc = float2(h.x * inv_n, -h.y * inv_n);\n"
        "    if (!isfinite(hc.x) || !isfinite(hc.y)) record_err(err_buf, 1u);\n"
        "    h_buf[gid] = hc;\n"
        "}\n"
        "kernel void rf_pc_mul_ref_global_f32(\n"
        "    device float2 *buf [[buffer(0)]],\n"
        "    device const float2 *h_conj [[buffer(1)]],\n"
        "    constant PcP &P [[buffer(2)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.y >= P.b_count || gid.x >= P.n_fft) return;\n"
        "    ulong idx = ulong(gid.y) * ulong(P.n_fft) + ulong(gid.x);\n"
        "    buf[idx] = cmul(buf[idx], h_conj[gid.x]);\n"
        "}\n"
        "kernel void rf_pc_store_global_f32(\n"
        "    device const float2 *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device atomic_uint *err_buf [[buffer(2)]],\n"
        "    constant PcP &P [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.y >= P.b_count || gid.x >= P.out_len) return;\n"
        "    float2 v = src[ulong(gid.y) * ulong(P.n_fft) + ulong(gid.x)];\n"
        "    if (!isfinite(v.x) || !isfinite(v.y)) record_err(err_buf, 1u);\n"
        "    ulong o_row = ulong(gid.y + ((P.out_stride_b == 0u) ? P.b_start : 0u));\n"
        "    st_c32(dst, o_row * ulong(P.out_len) + ulong(gid.x), v);\n"
        "}\n"
        "\n"
        "// Pillar 1b: Range-Doppler coherent RX pre-sum & direct skip-PC copy.\n"
        "kernel void rf_rd_coherent_sum_rx_f32(\n"
        "    device const float *cpi [[buffer(0)]],\n"
        "    device float *sum_out [[buffer(1)]],\n"
        "    device atomic_uint *err_buf [[buffer(2)]],\n"
        "    constant RdP &P [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.y >= P.n_pulses || gid.x >= P.n_samples) return;\n"
        "    const ulong rx_stride = ulong(P.n_pulses) * ulong(P.n_samples);\n"
        "    const ulong pos = ulong(gid.y) * ulong(P.n_samples) + ulong(gid.x);\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint r = 0u; r < P.rx_count; r++) {\n"
        "        float2 v = ld_c32(cpi, ulong(P.rx_start + r) * rx_stride + pos);\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) record_err(err_buf, 1u);\n"
        "        acc += v;\n"
        "    }\n"
        "    if (!isfinite(acc.x) || !isfinite(acc.y)) record_err(err_buf, 1u);\n"
        "    st_c32(sum_out, pos, acc);\n"
        "}\n"
        "kernel void rf_rd_copy_win_f32(\n"
        "    device const float *cpi [[buffer(0)]],\n"
        "    device float *pc_out [[buffer(1)]],\n"
        "    device atomic_uint *err_buf [[buffer(2)]],\n"
        "    constant RdP &P [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.z >= P.rx_count || gid.y >= P.n_pulses || gid.x >= P.n_range) return;\n"
        "    ulong src_i = (ulong(P.rx_start + gid.z) * ulong(P.n_pulses) + ulong(gid.y)) * ulong(P.n_samples) + ulong(gid.x);\n"
        "    ulong dst_i = (ulong(gid.z) * ulong(P.n_pulses) + ulong(gid.y)) * ulong(P.n_range) + ulong(gid.x);\n"
        "    float2 v = ld_c32(cpi, src_i);\n"
        "    if (!isfinite(v.x) || !isfinite(v.y)) record_err(err_buf, 1u);\n"
        "    if (P.fast_window != 0u) v *= eval_win(P.fast_window, gid.x, P.n_samples);\n"
        "    st_c32(pc_out, dst_i, v);\n"
        "}\n"
        "\n"
        "// Pillar 1b: Coalesced T_R-wide slow-time Doppler FFT + RX accumulation.\n"
        "// For n_doppler <= 512, 8 simdgroups run independent range bins with zero TG barriers!\n"
        "kernel void rf_rd_doppler_sg_f32(\n"
        "    device const float *pc_chunk [[buffer(0)]],\n"
        "    device float *rd_out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    device atomic_uint *err_buf [[buffer(3)]],\n"
        "    constant RdP &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    const uint T_R = P.tile_r; // <= 8\n"
        "    const uint ND = P.n_doppler;\n"
        "    const uint NP = P.n_pulses;\n"
        "    const uint NR = P.n_range;\n"
        "    const uint r0 = tgid * T_R;\n"
        "    if (r0 >= NR) return;\n"
        "    const uint r_cnt = min(T_R, NR - r0);\n"
        "    const uint half_d = P.dop_shift ? (ND >> 1u) : 0u;\n"
        "    const ulong rx_stride = ulong(NP) * ulong(NR);\n"
        "    const ulong map_stride = ulong(ND) * ulong(NR);\n"
        "\n"
        "    for (uint rxi = 0u; rxi < P.rx_count; rxi++) {\n"
        "        // Coalesced load of [NP, r_cnt] into sm[rl * ND + swz16(p)]\n"
        "        const ulong base_rx = ulong(rxi) * rx_stride;\n"
        "        const uint tot_in = ND * r_cnt;\n"
        "        for (uint idx = tid; idx < tot_in; idx += tg_sz) {\n"
        "            uint p = idx / r_cnt;\n"
        "            uint rl = idx - p * r_cnt;\n"
        "            float2 v = float2(0.0f, 0.0f);\n"
        "            if (p < NP) {\n"
        "                v = ld_c32(pc_chunk, base_rx + ulong(p) * ulong(NR) + ulong(r0 + rl));\n"
        "                if (P.slow_window != 0u) v *= eval_win(P.slow_window, p, NP);\n"
        "            }\n"
        "            sm[rl * ND + swz16(p)] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sgid < r_cnt) {\n"
        "            sg_fft_1d(sm + sgid * ND, ND, sgl, tw, false);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Coalesced write / accumulate to rd_out\n"
        "        const bool first_wr = (P.is_first_chunk != 0u && rxi == 0u);\n"
        "        const bool last_wr  = (P.is_last_chunk != 0u && rxi + 1u == P.rx_count);\n"
        "        for (uint idx = tid; idx < tot_in; idx += tg_sz) {\n"
        "            uint d = idx / r_cnt;\n"
        "            uint rl = idx - d * r_cnt;\n"
        "            uint dout = (d + half_d) & (ND - 1u);\n"
        "            float2 v = sm[rl * ND + swz16(d)];\n"
        "            float pw = fma(v.x, v.x, v.y * v.y);\n"
        "            if (!isfinite(pw)) record_err(err_buf, 1u);\n"
        "            if (P.combine == 2u) {\n"
        "                ulong oi = ulong(P.rx_start + rxi) * map_stride + ulong(dout) * ulong(NR) + ulong(r0 + rl);\n"
        "                rd_out[oi] = (P.output == 1u) ? (10.0f * precise::log10(max(pw, P.log_floor))) : pw;\n"
        "            } else if (P.combine == 1u) {\n"
        "                // COHERENT runs on pre-summed single RX slice (rx_count == 1).\n"
        "                ulong oi = ulong(dout) * ulong(NR) + ulong(r0 + rl);\n"
        "                if (P.is_last_chunk == 0u) {\n"
        "                    st_c32(rd_out, oi, v);\n"
        "                } else {\n"
        "                    rd_out[oi] = (P.output == 1u) ? (10.0f * precise::log10(max(pw, P.log_floor))) : pw;\n"
        "                }\n"
        "            } else {\n"
        "                ulong oi = ulong(dout) * ulong(NR) + ulong(r0 + rl);\n"
        "                float cur = first_wr ? pw : (rd_out[oi] + pw);\n"
        "                if (!isfinite(cur)) record_err(err_buf, 1u);\n"
        "                rd_out[oi] = (last_wr && P.output == 1u) ? (10.0f * precise::log10(max(cur, P.log_floor))) : cur;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// General Doppler FFT for n_doppler in {1024, 2048, 4096} (1 range bin per TG).\n"
        "kernel void rf_rd_doppler_tg_f32(\n"
        "    device const float *pc_chunk [[buffer(0)]],\n"
        "    device float *rd_out [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    device atomic_uint *err_buf [[buffer(3)]],\n"
        "    constant RdP &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    const uint r = tgid;\n"
        "    if (r >= P.n_range) return;\n"
        "    const uint ND = P.n_doppler, NP = P.n_pulses, NR = P.n_range;\n"
        "    const uint half_d = P.dop_shift ? (ND >> 1u) : 0u;\n"
        "    const ulong rx_stride = ulong(NP) * ulong(NR);\n"
        "    const ulong map_stride = ulong(ND) * ulong(NR);\n"
        "    for (uint rxi = 0u; rxi < P.rx_count; rxi++) {\n"
        "        const ulong base_rx = ulong(rxi) * rx_stride;\n"
        "        for (uint p = tid; p < ND; p += tg_sz) {\n"
        "            float2 v = float2(0.0f, 0.0f);\n"
        "            if (p < NP) {\n"
        "                v = ld_c32(pc_chunk, base_rx + ulong(p) * ulong(NR) + ulong(r));\n"
        "                if (P.slow_window != 0u) v *= eval_win(P.slow_window, p, NP);\n"
        "            }\n"
        "            sm[swz16(p)] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_fft_1d(sm, ND, tid, tg_sz, tw, false);\n"
        "        const bool first_wr = (P.is_first_chunk != 0u && rxi == 0u);\n"
        "        const bool last_wr  = (P.is_last_chunk != 0u && rxi + 1u == P.rx_count);\n"
        "        for (uint d = tid; d < ND; d += tg_sz) {\n"
        "            uint dout = (d + half_d) & (ND - 1u);\n"
        "            float2 v = sm[swz16(d)];\n"
        "            float pw = fma(v.x, v.x, v.y * v.y);\n"
        "            if (!isfinite(pw)) record_err(err_buf, 1u);\n"
        "            if (P.combine == 2u) {\n"
        "                ulong oi = ulong(P.rx_start + rxi) * map_stride + ulong(dout) * ulong(NR) + ulong(r);\n"
        "                rd_out[oi] = (P.output == 1u) ? (10.0f * precise::log10(max(pw, P.log_floor))) : pw;\n"
        "            } else if (P.combine == 1u) {\n"
        "                ulong oi = ulong(dout) * ulong(NR) + ulong(r);\n"
        "                if (P.is_last_chunk == 0u) {\n"
        "                    st_c32(rd_out, oi, v);\n"
        "                } else {\n"
        "                    rd_out[oi] = (P.output == 1u) ? (10.0f * precise::log10(max(pw, P.log_floor))) : pw;\n"
        "                }\n"
        "            } else {\n"
        "                ulong oi = ulong(dout) * ulong(NR) + ulong(r);\n"
        "                float cur = first_wr ? pw : (rd_out[oi] + pw);\n"
        "                if (!isfinite(cur)) record_err(err_buf, 1u);\n"
        "                rd_out[oi] = (last_wr && P.output == 1u) ? (10.0f * precise::log10(max(cur, P.log_floor))) : cur;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n";
}

static NSString *rf_metal_source_part2(void)
{
    return @
        "\n"
        "// Pillar 2: Single-CB 2D CFAR (CA, OS, GO, SO) + 3x3 NMS + Deterministic Compaction\n"
        "struct CfarDet {\n"
        "    uint map_idx; uint doppler_idx; uint range_idx; float power; float snr;\n"
        "};\n"
        "static inline int cfar_mirror(int idx, int n) {\n"
        "    if (n <= 1) return 0;\n"
        "    while (idx < 0 || idx >= n) {\n"
        "        if (idx < 0) idx = -idx;\n"
        "        if (idx >= n) idx = 2 * n - 2 - idx;\n"
        "    }\n"
        "    return idx;\n"
        "}\n"
        "static inline uint cfar_wrap(int idx, int n) {\n"
        "    int r = idx % n;\n"
        "    return uint(r < 0 ? r + n : r);\n"
        "}\n"
        "static inline float cfar_read_bc(device const float *pmap, int d, int r,\n"
        "                                 int D, int R, uint range_bc) {\n"
        "    uint wd = cfar_wrap(d, D);\n"
        "    if (r < 0 || r >= R) {\n"
        "        if (range_bc == 1u) return 0.0f;\n"
        "        r = cfar_mirror(r, R);\n"
        "    }\n"
        "    return pmap[ulong(wd) * ulong(R) + ulong(uint(r))];\n"
        "}\n"
        "static inline float cfar_os_select_tile(threadgroup const float *tile,\n"
        "                                        uint pw, uint y0, uint x0,\n"
        "                                        uint hd, uint hr, uint gd, uint gr,\n"
        "                                        uint td, uint tr, uint n_train, uint k) {\n"
        "    const uint from_top = n_train - 1u - k;\n"
        "    if (from_top < 16u && from_top <= k) {\n"
        "        const uint m = from_top + 1u;\n"
        "        float top[16];\n"
        "        for (uint i = 0u; i < m; i++) top[i] = -INFINITY;\n"
        "        for (uint dy = 0u; dy <= 2u * hd; dy++) {\n"
        "            bool in_gd = (dy >= td && dy <= td + 2u * gd);\n"
        "            uint row_o = (y0 + dy) * pw + x0;\n"
        "            for (uint dx = 0u; dx <= 2u * hr; dx++) {\n"
        "                if (in_gd && dx >= tr && dx <= tr + 2u * gr) continue;\n"
        "                float v = tile[row_o + dx];\n"
        "                if (v > top[0]) {\n"
        "                    uint j = 0u;\n"
        "                    while (j + 1u < m && v > top[j + 1u]) { top[j] = top[j + 1u]; j++; }\n"
        "                    top[j] = v;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        return top[0];\n"
        "    }\n"
        "    if (k < 16u) {\n"
        "        const uint m = k + 1u;\n"
        "        float bot[16];\n"
        "        for (uint i = 0u; i < m; i++) bot[i] = INFINITY;\n"
        "        for (uint dy = 0u; dy <= 2u * hd; dy++) {\n"
        "            bool in_gd = (dy >= td && dy <= td + 2u * gd);\n"
        "            uint row_o = (y0 + dy) * pw + x0;\n"
        "            for (uint dx = 0u; dx <= 2u * hr; dx++) {\n"
        "                if (in_gd && dx >= tr && dx <= tr + 2u * gr) continue;\n"
        "                float v = tile[row_o + dx];\n"
        "                if (v < bot[0]) {\n"
        "                    uint j = 0u;\n"
        "                    while (j + 1u < m && v < bot[j + 1u]) { bot[j] = bot[j + 1u]; j++; }\n"
        "                    bot[j] = v;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        return bot[0];\n"
        "    }\n"
        "    // Exact binary-search over value range (0 stack array of 256!).\n"
        "    float lo = INFINITY, hi = -INFINITY;\n"
        "    for (uint dy = 0u; dy <= 2u * hd; dy++) {\n"
        "        bool in_gd = (dy >= td && dy <= td + 2u * gd);\n"
        "        uint row_o = (y0 + dy) * pw + x0;\n"
        "        for (uint dx = 0u; dx <= 2u * hr; dx++) {\n"
        "            if (in_gd && dx >= tr && dx <= tr + 2u * gr) continue;\n"
        "            float v = tile[row_o + dx];\n"
        "            lo = min(lo, v); hi = max(hi, v);\n"
        "        }\n"
        "    }\n"
        "    // Exact IEEE-754 order-preserving uint32 radix binary search (32 iterations, bit-exact!)\n"
        "    uint ulo = as_type<uint>(lo), uhi = as_type<uint>(hi);\n"
        "    ulo = (ulo & 0x80000000u) ? ~ulo : (ulo ^ 0x80000000u);\n"
        "    uhi = (uhi & 0x80000000u) ? ~uhi : (uhi ^ 0x80000000u);\n"
        "    while (ulo < uhi) {\n"
        "        uint umid = ulo + ((uhi - ulo) >> 1u);\n"
        "        uint le_cnt = 0u;\n"
        "        for (uint dy = 0u; dy <= 2u * hd; dy++) {\n"
        "            bool in_gd = (dy >= td && dy <= td + 2u * gd);\n"
        "            uint row_o = (y0 + dy) * pw + x0;\n"
        "            for (uint dx = 0u; dx <= 2u * hr; dx++) {\n"
        "                if (in_gd && dx >= tr && dx <= tr + 2u * gr) continue;\n"
        "                uint uv = as_type<uint>(tile[row_o + dx]);\n"
        "                uv = (uv & 0x80000000u) ? ~uv : (uv ^ 0x80000000u);\n"
        "                if (uv <= umid) le_cnt++;\n"
        "            }\n"
        "        }\n"
        "        if (le_cnt > k) uhi = umid;\n"
        "        else ulo = umid + 1u;\n"
        "    }\n"
        "    uint ans_bits = (ulo & 0x80000000u) ? (ulo ^ 0x80000000u) : ~ulo;\n"
        "    return as_type<float>(ans_bits);\n"
        "}\n"
        "\n"
        "// Fast TG-SRAM tiled 2D CFAR (hd <= 16, hr <= 16, separable zero-subtraction CA + sparse noise skip!).\n"
        "kernel void rf_cfar2d_tile_f32(\n"
        "    device const float *power_maps [[buffer(0)]],\n"
        "    device uchar *mask_out [[buffer(1)]],\n"
        "    device float *thresh_out [[buffer(2)]],\n"
        "    device float *noise_scratch [[buffer(3)]],\n"
        "    device uint *tg_counts [[buffer(4)]],\n"
        "    device atomic_uint *tot_cnt [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]],\n"
        "    constant CfarP &P [[buffer(7)]],\n"
        "    threadgroup float *tg_smem [[threadgroup(0)]],\n"
        "    uint3 tgid3 [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint mi = tgid3.z;\n"
        "    if (mi >= P.m_count) return;\n"
        "    const uint m = P.m_start + mi;\n"
        "    const uint D = P.n_doppler, R = P.n_range;\n"
        "    const uint hd = P.gd + P.td, hr = P.gr + P.tr;\n"
        "    const uint halo_d = P.halo_d, halo_r = P.halo_r;\n"
        "    const uint td_sz = P.tile_d, tr_sz = P.tile_r;\n"
        "    const uint pad_h = td_sz + 2u * halo_d;\n"
        "    const uint pad_w = tr_sz + 2u * halo_r;\n"
        "    const uint d0 = tgid3.y * td_sz;\n"
        "    const uint r0 = tgid3.x * tr_sz;\n"
        "    const ulong map_el = ulong(D) * ulong(R);\n"
        "    device const float *pmap = power_maps + ulong(m) * map_el;\n"
        "    threadgroup float *tg_tile = tg_smem;\n"
        "\n"
        "    const uint tot_pad = pad_h * pad_w;\n"
        "    for (uint idx = tid; idx < tot_pad; idx += 256u) {\n"
        "        uint py = idx / pad_w;\n"
        "        uint px = idx - py * pad_w;\n"
        "        int sd = int(d0) + int(py) - int(halo_d);\n"
        "        int sr = int(r0) + int(px) - int(halo_r);\n"
        "        float v = cfar_read_bc(pmap, sd, sr, int(D), int(R), P.range_bc);\n"
        "        if (!isfinite(v)) record_err(err_buf, 1u);\n"
        "        else if (v < 0.0f) record_err(err_buf, 2u);\n"
        "        tg_tile[idx] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    threadgroup float *tg_hfull = tg_tile + tot_pad;\n"
        "    const uint hf_rows = td_sz + 2u * hd;\n"
        "    threadgroup float *tg_hring = tg_hfull + hf_rows * tr_sz;\n"
        "    if (P.method == 0u) {\n"
        "        // Zero-subtraction separable horizontal strip sums (1 pass -> both full & outer ring).\n"
        "        const uint y_off = halo_d - hd;\n"
        "        const uint x_off = halo_r - hr;\n"
        "        const uint tot_hf = hf_rows * tr_sz;\n"
        "        const uint ring_lo = P.td;\n"
        "        const uint ring_hi = P.td + td_sz + 2u * P.gd;\n"
        "        for (uint idx = tid; idx < tot_hf; idx += 256u) {\n"
        "            uint py = idx >> 5u;\n"
        "            uint lx = idx & 31u;\n"
        "            uint ro = (py + y_off) * pad_w + (lx + x_off);\n"
        "            float s_ring = 0.0f, s_mid = 0.0f;\n"
        "            for (uint dx = 0u; dx < P.tr; dx++) s_ring += tg_tile[ro + dx];\n"
        "            for (uint dx = P.tr; dx <= P.tr + 2u * P.gr; dx++) s_mid += tg_tile[ro + dx];\n"
        "            for (uint dx = P.tr + 2u * P.gr + 1u; dx <= 2u * hr; dx++) s_ring += tg_tile[ro + dx];\n"
        "            tg_hfull[idx] = s_ring + s_mid;\n"
        "            if (py >= ring_lo && py < ring_hi) {\n"
        "                tg_hring[(py - ring_lo) * tr_sz + lx] = s_ring;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    const uint lx = tid & 31u;\n"
        "    const uint ly_base = tid >> 5u; // 0..7\n"
        "    const uint r = r0 + lx;\n"
        "    uint hit_sum = 0u;\n"
        "    uint h_arr[2] = {0u, 0u};\n"
        "    float n_arr[2] = {-1.0f, -1.0f};\n"
        "    ulong li_arr[2] = {0ul, 0ul};\n"
        "    bool v_arr[2] = {false, false};\n"
        "    const float inv_nt = 1.0f / float(P.n_train);\n"
        "\n"
        "    for (uint pass = 0u; pass < 2u; pass++) {\n"
        "        const uint ly = ly_base + (pass << 3u);\n"
        "        const uint d = d0 + ly;\n"
        "        const bool valid = (ly < td_sz && lx < tr_sz && d < D && r < R);\n"
        "        v_arr[pass] = valid;\n"
        "        if (!valid) continue;\n"
        "        const uint cy = ly + halo_d;\n"
        "        const uint cx = lx + halo_r;\n"
        "        const float p_cut = tg_tile[cy * pad_w + cx];\n"
        "        float noise_est = 0.0f;\n"
        "        if (P.method == 0u) {\n"
        "            float sum = 0.0f;\n"
        "            for (uint k = 0u; k < P.td; k++) sum += tg_hfull[(ly + k) * tr_sz + lx];\n"
        "            const uint b_off = ly + P.td + 2u * P.gd + 1u;\n"
        "            for (uint k = 0u; k < P.td; k++) sum += tg_hfull[(b_off + k) * tr_sz + lx];\n"
        "            for (uint k = 0u; k <= 2u * P.gd; k++) sum += tg_hring[(ly + k) * tr_sz + lx];\n"
        "            noise_est = sum * inv_nt;\n"
        "        } else if (P.method == 2u || P.method == 3u) {\n"
        "            const bool is_go = (P.method == 2u);\n"
        "            float best = is_go ? -1.0f : INFINITY;\n"
        "            const uint y_top = cy - hd;\n"
        "            const uint x_left = cx - hr;\n"
        "            if (P.tr > 0u) {\n"
        "                float inv_lr = 1.0f / float(P.tr * (2u * hd + 1u));\n"
        "                float sl = 0.0f, sr_v = 0.0f;\n"
        "                for (uint dy = 0u; dy <= 2u * hd; dy++) {\n"
        "                    uint ro = (y_top + dy) * pad_w + x_left;\n"
        "                    for (uint dx = 0u; dx < P.tr; dx++) sl += tg_tile[ro + dx];\n"
        "                    for (uint dx = hr + P.gr + 1u; dx <= 2u * hr; dx++) sr_v += tg_tile[ro + dx];\n"
        "                }\n"
        "                sl *= inv_lr; sr_v *= inv_lr;\n"
        "                best = is_go ? max(best, max(sl, sr_v)) : min(best, min(sl, sr_v));\n"
        "            }\n"
        "            if (P.td > 0u) {\n"
        "                float inv_tb = 1.0f / float(P.td * (2u * hr + 1u));\n"
        "                float st_v = 0.0f, sb = 0.0f;\n"
        "                for (uint dy = 0u; dy < P.td; dy++) {\n"
        "                    uint ro = (y_top + dy) * pad_w + x_left;\n"
        "                    for (uint dx = 0u; dx <= 2u * hr; dx++) st_v += tg_tile[ro + dx];\n"
        "                }\n"
        "                for (uint dy = hd + P.gd + 1u; dy <= 2u * hd; dy++) {\n"
        "                    uint ro = (y_top + dy) * pad_w + x_left;\n"
        "                    for (uint dx = 0u; dx <= 2u * hr; dx++) sb += tg_tile[ro + dx];\n"
        "                }\n"
        "                st_v *= inv_tb; sb *= inv_tb;\n"
        "                best = is_go ? max(best, max(st_v, sb)) : min(best, min(st_v, sb));\n"
        "            }\n"
        "            noise_est = max(best, 0.0f);\n"
        "        } else {\n"
        "            noise_est = cfar_os_select_tile(tg_tile, pad_w, cy - hd, cx - hr,\n"
        "                                            hd, hr, P.gd, P.gr, P.td, P.tr,\n"
        "                                            P.n_train, P.os_rank);\n"
        "        }\n"
        "        float thr = P.alpha * noise_est;\n"
        "        if (!isfinite(thr)) record_err(err_buf, 1u);\n"
        "        ulong ci = ulong(m) * map_el + ulong(d) * ulong(R) + ulong(r);\n"
        "        if (P.has_thresh != 0u) thresh_out[ci] = thr;\n"
        "        uint hit = 0u;\n"
        "        if (p_cut > thr) {\n"
        "            bool pk = true;\n"
        "            if (P.nms != 0u) {\n"
        "                for (int dd = -1; dd <= 1 && pk; dd++) {\n"
        "                    uint ny = uint(int(cy) + dd);\n"
        "                    for (int dr = -1; dr <= 1; dr++) {\n"
        "                        if (dd == 0 && dr == 0) continue;\n"
        "                        int gr_i = int(r) + dr;\n"
        "                        if (gr_i < 0 || gr_i >= int(R)) continue;\n"
        "                        float pn = tg_tile[ny * pad_w + uint(int(cx) + dr)];\n"
        "                        if (dd < 0 || (dd == 0 && dr < 0)) {\n"
        "                            if (!(p_cut > pn)) { pk = false; break; }\n"
        "                        } else {\n"
        "                            if (!(p_cut >= pn)) { pk = false; break; }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            hit = pk ? 1u : 0u;\n"
        "        }\n"
        "        if (P.has_mask != 0u) mask_out[ci] = uchar(hit);\n"
        "        hit_sum += hit;\n"
        "        h_arr[pass] = hit;\n"
        "        n_arr[pass] = hit != 0u ? max(noise_est, 1.0e-30f) : -1.0f;\n"
        "        li_arr[pass] = ulong(mi) * map_el + ulong(d) * ulong(R) + ulong(r);\n"
        "    }\n"
        "    threadgroup uint sg_cnt[8];\n"
        "    threadgroup uint tg_tot_sh;\n"
        "    uint sc = simd_sum(hit_sum);\n"
        "    if (sgl == 0u) sg_cnt[sgid] = sc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint tot = sg_cnt[0] + sg_cnt[1] + sg_cnt[2] + sg_cnt[3]\n"
        "                 + sg_cnt[4] + sg_cnt[5] + sg_cnt[6] + sg_cnt[7];\n"
        "        tg_tot_sh = tot;\n"
        "        uint lin_tg = (mi * P.tiles_d + tgid3.y) * P.tiles_r + tgid3.x;\n"
        "        if (P.has_dets != 0u) tg_counts[lin_tg] = tot;\n"
        "        if (tot > 0u) atomic_fetch_add_explicit(&tot_cnt[0], tot, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Sparse noise_scratch write: skip 99.8% of zero-hit tiles completely!\n"
        "    if (P.has_dets != 0u && tg_tot_sh != 0u) {\n"
        "        if (v_arr[0]) noise_scratch[li_arr[0]] = n_arr[0];\n"
        "        if (v_arr[1]) noise_scratch[li_arr[1]] = n_arr[1];\n"
        "    }\n"
        "}\n"
        "\n"
        "// General global-memory 2D CFAR fallback for large windows (hd > 16 || hr > 16).\n"
        "kernel void rf_cfar2d_gen_f32(\n"
        "    device const float *power_maps [[buffer(0)]],\n"
        "    device uchar *mask_out [[buffer(1)]],\n"
        "    device float *thresh_out [[buffer(2)]],\n"
        "    device float *noise_scratch [[buffer(3)]],\n"
        "    device uint *tg_counts [[buffer(4)]],\n"
        "    device atomic_uint *tot_cnt [[buffer(5)]],\n"
        "    device atomic_uint *err_buf [[buffer(6)]],\n"
        "    constant CfarP &P [[buffer(7)]],\n"
        "    uint3 tgid3 [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint mi = tgid3.z;\n"
        "    if (mi >= P.m_count) return;\n"
        "    const uint m = P.m_start + mi;\n"
        "    const uint D = P.n_doppler, R = P.n_range;\n"
        "    const uint hd = P.gd + P.td, hr = P.gr + P.tr;\n"
        "    const uint d = tgid3.y * P.tile_d + (tid / P.tile_r);\n"
        "    const uint r = tgid3.x * P.tile_r + (tid % P.tile_r);\n"
        "    const ulong map_el = ulong(D) * ulong(R);\n"
        "    device const float *pmap = power_maps + ulong(m) * map_el;\n"
        "    uint hit = 0u;\n"
        "    if (d < D && r < R) {\n"
        "        float p_cut = pmap[ulong(d) * ulong(R) + ulong(r)];\n"
        "        if (!isfinite(p_cut)) record_err(err_buf, 1u);\n"
        "        else if (p_cut < 0.0f) record_err(err_buf, 2u);\n"
        "        float noise_est = 0.0f;\n"
        "        if (P.method == 0u) {\n"
        "            float sum = 0.0f;\n"
        "            for (int dy = -int(hd); dy <= int(hd); dy++) {\n"
        "                bool in_gd = (abs(dy) <= int(P.gd));\n"
        "                for (int dx = -int(hr); dx <= int(hr); dx++) {\n"
        "                    if (in_gd && abs(dx) <= int(P.gr)) continue;\n"
        "                    float v = cfar_read_bc(pmap, int(d) + dy, int(r) + dx, int(D), int(R), P.range_bc);\n"
        "                    if (!isfinite(v)) record_err(err_buf, 1u);\n"
        "                    else if (v < 0.0f) record_err(err_buf, 2u);\n"
        "                    sum += v;\n"
        "                }\n"
        "            }\n"
        "            noise_est = sum / float(P.n_train);\n"
        "        } else if (P.method == 2u || P.method == 3u) {\n"
        "            const bool is_go = (P.method == 2u);\n"
        "            float best = is_go ? -1.0f : INFINITY;\n"
        "            if (P.tr > 0u) {\n"
        "                float inv_lr = 1.0f / float(P.tr * (2u * hd + 1u));\n"
        "                float sl = 0.0f, sr_v = 0.0f;\n"
        "                for (int dy = -int(hd); dy <= int(hd); dy++) {\n"
        "                    for (int dx = -int(hr); dx < -int(P.gr); dx++) {\n"
        "                        sl += cfar_read_bc(pmap, int(d) + dy, int(r) + dx, int(D), int(R), P.range_bc);\n"
        "                    }\n"
        "                    for (int dx = int(P.gr) + 1; dx <= int(hr); dx++) {\n"
        "                        sr_v += cfar_read_bc(pmap, int(d) + dy, int(r) + dx, int(D), int(R), P.range_bc);\n"
        "                    }\n"
        "                }\n"
        "                sl *= inv_lr; sr_v *= inv_lr;\n"
        "                best = is_go ? max(best, max(sl, sr_v)) : min(best, min(sl, sr_v));\n"
        "            }\n"
        "            if (P.td > 0u) {\n"
        "                float inv_tb = 1.0f / float(P.td * (2u * hr + 1u));\n"
        "                float st_v = 0.0f, sb = 0.0f;\n"
        "                for (int dy = -int(hd); dy < -int(P.gd); dy++) {\n"
        "                    for (int dx = -int(hr); dx <= int(hr); dx++) {\n"
        "                        st_v += cfar_read_bc(pmap, int(d) + dy, int(r) + dx, int(D), int(R), P.range_bc);\n"
        "                    }\n"
        "                }\n"
        "                for (int dy = int(P.gd) + 1; dy <= int(hd); dy++) {\n"
        "                    for (int dx = -int(hr); dx <= int(hr); dx++) {\n"
        "                        sb += cfar_read_bc(pmap, int(d) + dy, int(r) + dx, int(D), int(R), P.range_bc);\n"
        "                    }\n"
        "                }\n"
        "                st_v *= inv_tb; sb *= inv_tb;\n"
        "                best = is_go ? max(best, max(st_v, sb)) : min(best, min(st_v, sb));\n"
        "            }\n"
        "            noise_est = max(best, 0.0f);\n"
        "        } else {\n"
        "            // OS-CFAR exact IEEE radix binary search (works for any half-win up to 64).\n"
        "            float lo = INFINITY, hi = -INFINITY;\n"
        "            for (int dy = -int(hd); dy <= int(hd); dy++) {\n"
        "                bool in_gd = (abs(dy) <= int(P.gd));\n"
        "                for (int dx = -int(hr); dx <= int(hr); dx++) {\n"
        "                    if (in_gd && abs(dx) <= int(P.gr)) continue;\n"
        "                    float v = cfar_read_bc(pmap, int(d) + dy, int(r) + dx, int(D), int(R), P.range_bc);\n"
        "                    lo = min(lo, v); hi = max(hi, v);\n"
        "                }\n"
        "            }\n"
        "            uint ulo = as_type<uint>(lo), uhi = as_type<uint>(hi);\n"
        "            ulo = (ulo & 0x80000000u) ? ~ulo : (ulo ^ 0x80000000u);\n"
        "            uhi = (uhi & 0x80000000u) ? ~uhi : (uhi ^ 0x80000000u);\n"
        "            while (ulo < uhi) {\n"
        "                uint umid = ulo + ((uhi - ulo) >> 1u);\n"
        "                uint le_cnt = 0u;\n"
        "                for (int dy = -int(hd); dy <= int(hd); dy++) {\n"
        "                    bool in_gd = (abs(dy) <= int(P.gd));\n"
        "                    for (int dx = -int(hr); dx <= int(hr); dx++) {\n"
        "                        if (in_gd && abs(dx) <= int(P.gr)) continue;\n"
        "                        float v = cfar_read_bc(pmap, int(d) + dy, int(r) + dx, int(D), int(R), P.range_bc);\n"
        "                        uint uv = as_type<uint>(v);\n"
        "                        uv = (uv & 0x80000000u) ? ~uv : (uv ^ 0x80000000u);\n"
        "                        if (uv <= umid) le_cnt++;\n"
        "                    }\n"
        "                }\n"
        "                if (le_cnt > P.os_rank) uhi = umid;\n"
        "                else ulo = umid + 1u;\n"
        "            }\n"
        "            uint ans_bits = (ulo & 0x80000000u) ? (ulo ^ 0x80000000u) : ~ulo;\n"
        "            noise_est = as_type<float>(ans_bits);\n"
        "        }\n"
        "        float thr = P.alpha * noise_est;\n"
        "        if (!isfinite(thr)) record_err(err_buf, 1u);\n"
        "        ulong ci = ulong(m) * map_el + ulong(d) * ulong(R) + ulong(r);\n"
        "        if (P.has_thresh != 0u) thresh_out[ci] = thr;\n"
        "        if (p_cut > thr) {\n"
        "            bool pk = true;\n"
        "            if (P.nms != 0u) {\n"
        "                for (int dd = -1; dd <= 1 && pk; dd++) {\n"
        "                    uint nd = cfar_wrap(int(d) + dd, int(D));\n"
        "                    for (int dr = -1; dr <= 1; dr++) {\n"
        "                        if (dd == 0 && dr == 0) continue;\n"
        "                        int rr = int(r) + dr;\n"
        "                        if (rr < 0 || rr >= int(R)) continue;\n"
        "                        float pn = pmap[ulong(nd) * ulong(R) + ulong(uint(rr))];\n"
        "                        if (dd < 0 || (dd == 0 && dr < 0)) {\n"
        "                            if (!(p_cut > pn)) { pk = false; break; }\n"
        "                        } else {\n"
        "                            if (!(p_cut >= pn)) { pk = false; break; }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            hit = pk ? 1u : 0u;\n"
        "        }\n"
        "        if (P.has_mask != 0u) mask_out[ci] = uchar(hit);\n"
        "        if (P.has_dets != 0u) {\n"
        "            ulong li = ulong(mi) * map_el + ulong(d) * ulong(R) + ulong(r);\n"
        "            noise_scratch[li] = hit != 0u ? max(noise_est, 1.0e-30f) : -1.0f;\n"
        "        }\n"
        "    }\n"
        "    threadgroup uint sg_cnt[8];\n"
        "    uint sc = simd_sum(hit);\n"
        "    if (sgl == 0u) sg_cnt[sgid] = sc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint tot = sg_cnt[0] + sg_cnt[1] + sg_cnt[2] + sg_cnt[3]\n"
        "                 + sg_cnt[4] + sg_cnt[5] + sg_cnt[6] + sg_cnt[7];\n"
        "        uint lin_tg = (mi * P.tiles_d + tgid3.y) * P.tiles_r + tgid3.x;\n"
        "        if (P.has_dets != 0u) tg_counts[lin_tg] = tot;\n"
        "        if (tot > 0u) atomic_fetch_add_explicit(&tot_cnt[0], tot, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Deterministic (map, doppler, range) compaction for 2D CFAR detections.\n"
        "kernel void rf_cfar_write_count_u32(\n"
        "    device const uint *tot_cnt [[buffer(0)]],\n"
        "    device uint *det_count_out [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid == 0u) det_count_out[0] = tot_cnt[0];\n"
        "}\n"
        "kernel void rf_cfar_scan_block_u32(\n"
        "    device const uint *in_cnt [[buffer(0)]],\n"
        "    device uint *out_off [[buffer(1)]],\n"
        "    device uint *blk_sum [[buffer(2)]],\n"
        "    constant uint &n [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    uint idx = tgid * 256u + tid;\n"
        "    uint v = (idx < n) ? in_cnt[idx] : 0u;\n"
        "    uint p = simd_prefix_exclusive_sum(v);\n"
        "    threadgroup uint sg_tot[8];\n"
        "    if (sgl == 31u) sg_tot[sgid] = p + v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sgid == 0u) {\n"
        "        uint st = (sgl < 8u) ? sg_tot[sgl] : 0u;\n"
        "        uint sp = simd_prefix_exclusive_sum(st);\n"
        "        if (sgl < 8u) sg_tot[sgl] = sp;\n"
        "        if (sgl == 7u) blk_sum[tgid] = sp + st;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (idx < n) out_off[idx] = p + sg_tot[sgid];\n"
        "}\n"
        "kernel void rf_cfar_scan_add_u32(\n"
        "    device uint *out_off [[buffer(0)]],\n"
        "    device const uint *blk_off [[buffer(1)]],\n"
        "    constant uint &n [[buffer(2)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    uint idx = tgid * 256u + tid;\n"
        "    if (idx < n) out_off[idx] += blk_off[tgid];\n"
        "}\n"
        "// Compact in exact row-major (map, doppler, range) order, skipping zero-hit tiles!\n"
        "kernel void rf_cfar_compact_rows_f32(\n"
        "    device const float *power_maps [[buffer(0)]],\n"
        "    device const float *noise_scratch [[buffer(1)]],\n"
        "    device uint *row_counts [[buffer(2)]],\n"
        "    constant CfarP &P [[buffer(3)]],\n"
        "    device const uint *tg_counts [[buffer(4)]],\n"
        "    uint2 tgid2 [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint mi = tgid2.y, d = tgid2.x;\n"
        "    if (mi >= P.m_count || d >= P.n_doppler) return;\n"
        "    const uint ty = d / P.tile_d;\n"
        "    const uint tg_row_base = (mi * P.tiles_d + ty) * P.tiles_r;\n"
        "    // Quick tile-level early exit: skip entire row if all tile counts == 0!\n"
        "    uint any_tg = 0u;\n"
        "    for (uint tx = tid; tx < P.tiles_r; tx += 256u) {\n"
        "        if (tg_counts[tg_row_base + tx] != 0u) any_tg = 1u;\n"
        "    }\n"
        "    threadgroup uint sg_s[8];\n"
        "    uint sa = simd_sum(any_tg);\n"
        "    if (sgl == 0u) sg_s[sgid] = sa;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if ((sg_s[0]|sg_s[1]|sg_s[2]|sg_s[3]|sg_s[4]|sg_s[5]|sg_s[6]|sg_s[7]) == 0u) {\n"
        "        if (tid == 0u) row_counts[mi * P.n_doppler + d] = 0u;\n"
        "        return;\n"
        "    }\n"
        "    const ulong row_o = (ulong(mi) * ulong(P.n_doppler) + ulong(d)) * ulong(P.n_range);\n"
        "    uint cnt = 0u;\n"
        "    for (uint r = tid; r < P.n_range; r += 256u) {\n"
        "        uint tx = r >> 5u;\n"
        "        if (tg_counts[tg_row_base + tx] != 0u && noise_scratch[row_o + ulong(r)] > 0.0f) cnt++;\n"
        "    }\n"
        "    uint sc = simd_sum(cnt);\n"
        "    if (sgl == 0u) sg_s[sgid] = sc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        row_counts[mi * P.n_doppler + d] =\n"
        "            sg_s[0]+sg_s[1]+sg_s[2]+sg_s[3]+sg_s[4]+sg_s[5]+sg_s[6]+sg_s[7];\n"
        "    }\n"
        "}\n"
        "kernel void rf_cfar_emit_rows_f32(\n"
        "    device const float *power_maps [[buffer(0)]],\n"
        "    device const float *noise_scratch [[buffer(1)]],\n"
        "    device const uint *row_counts [[buffer(2)]],\n"
        "    device const uint *row_offsets [[buffer(3)]],\n"
        "    device CfarDet *dets_out [[buffer(4)]],\n"
        "    constant CfarP &P [[buffer(5)]],\n"
        "    device const uint *tg_counts [[buffer(6)]],\n"
        "    uint2 tgid2 [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]]) {\n"
        "    const uint mi = tgid2.y, d = tgid2.x;\n"
        "    if (mi >= P.m_count || d >= P.n_doppler) return;\n"
        "    const uint lin_r = mi * P.n_doppler + d;\n"
        "    if (row_counts[lin_r] == 0u) return;\n"
        "    uint base = row_offsets[lin_r];\n"
        "    if (base >= P.max_dets) return;\n"
        "    const uint m = P.m_start + mi;\n"
        "    const uint ty = d / P.tile_d;\n"
        "    const uint tg_row_base = (mi * P.tiles_d + ty) * P.tiles_r;\n"
        "    const ulong map_el = ulong(P.n_doppler) * ulong(P.n_range);\n"
        "    const ulong p_row = ulong(m) * map_el + ulong(d) * ulong(P.n_range);\n"
        "    const ulong n_row = ulong(mi) * map_el + ulong(d) * ulong(P.n_range);\n"
        "    threadgroup uint sg_tot[8];\n"
        "    for (uint r0 = 0u; r0 < P.n_range; r0 += 256u) {\n"
        "        uint r = r0 + tid;\n"
        "        float ns = -1.0f;\n"
        "        if (r < P.n_range && tg_counts[tg_row_base + (r >> 5u)] != 0u) {\n"
        "            ns = noise_scratch[n_row + ulong(r)];\n"
        "        }\n"
        "        uint h = (ns > 0.0f) ? 1u : 0u;\n"
        "        uint p = simd_prefix_exclusive_sum(h);\n"
        "        if (sgl == 31u) sg_tot[sgid] = p + h;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sgid == 0u) {\n"
        "            uint st = (sgl < 8u) ? sg_tot[sgl] : 0u;\n"
        "            uint sp = simd_prefix_exclusive_sum(st);\n"
        "            if (sgl < 8u) sg_tot[sgl] = sp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (h != 0u) {\n"
        "            uint out_i = base + p + sg_tot[sgid];\n"
        "            if (out_i < P.max_dets) {\n"
        "                float pw = power_maps[p_row + ulong(r)];\n"
        "                float snr = pw / ns;\n"
        "                dets_out[out_i] = CfarDet{m, d, r, pw, isfinite(snr) ? snr : 1.0e30f};\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        // Advance base by total hits in this 256-wide chunk\n"
        "        uint last_h = simd_sum(h);\n"
        "        if (sgl == 0u) sg_tot[sgid] = last_h;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        base += sg_tot[0]+sg_tot[1]+sg_tot[2]+sg_tot[3]+sg_tot[4]+sg_tot[5]+sg_tot[6]+sg_tot[7];\n"
        "        if (base >= P.max_dets) return;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n";
}

static NSString *rf_metal_source_part3(void)
{
    return @
        "\n"
        "// Pillar 3a: Zero-Materialization 3D Delay-and-Sum (DAS) Beamforming\n"
        "static inline float das_interp_real(device const float *row, uint ns,\n"
        "                                    float s, uint interp) {\n"
        "    const float max_s = float(ns - 1u);\n"
        "    if (s < 0.0f || s > max_s) return 0.0f;\n"
        "    const float fl = clamp(floor(s), 0.0f, max_s);\n"
        "    const int i0 = int(fl);\n"
        "    const float f = s - float(i0);\n"
        "    const int hi = int(ns) - 1;\n"
        "    if (interp == 0u) {\n"
        "        int i1 = min(i0 + 1, hi);\n"
        "        return fma(f, row[uint(i1)] - row[uint(i0)], row[uint(i0)]);\n"
        "    }\n"
        "    float y0 = row[uint(clamp(i0 - 1, 0, hi))];\n"
        "    float y1 = row[uint(i0)];\n"
        "    float y2 = row[uint(clamp(i0 + 1, 0, hi))];\n"
        "    float y3 = row[uint(clamp(i0 + 2, 0, hi))];\n"
        "    float w0 = fma(fma(-0.5f, f, 1.0f), f, -0.5f) * f;\n"
        "    float w1 = fma(fma(1.5f, f, -2.5f) * f, f, 1.0f);\n"
        "    float w2 = fma(fma(-1.5f, f, 2.0f), f, 0.5f) * f;\n"
        "    float w3 = fma(0.5f, f, -0.5f) * f * f;\n"
        "    return fma(w0, y0, fma(w1, y1, fma(w2, y2, w3 * y3)));\n"
        "}\n"
        "static inline float2 das_interp_cplx(device const float *row, uint ns,\n"
        "                                     float s, uint interp) {\n"
        "    const float max_s = float(ns - 1u);\n"
        "    if (s < 0.0f || s > max_s) return float2(0.0f, 0.0f);\n"
        "    const float fl = clamp(floor(s), 0.0f, max_s);\n"
        "    const int i0 = int(fl);\n"
        "    const float f = s - float(i0);\n"
        "    const int hi = int(ns) - 1;\n"
        "    if (interp == 0u) {\n"
        "        int i1 = min(i0 + 1, hi);\n"
        "        float2 a = ld_c32(row, ulong(uint(i0)));\n"
        "        float2 b = ld_c32(row, ulong(uint(i1)));\n"
        "        return mix(a, b, f);\n"
        "    }\n"
        "    float2 y0 = ld_c32(row, ulong(uint(clamp(i0 - 1, 0, hi))));\n"
        "    float2 y1 = ld_c32(row, ulong(uint(i0)));\n"
        "    float2 y2 = ld_c32(row, ulong(uint(clamp(i0 + 1, 0, hi))));\n"
        "    float2 y3 = ld_c32(row, ulong(uint(clamp(i0 + 2, 0, hi))));\n"
        "    float w0 = fma(fma(-0.5f, f, 1.0f), f, -0.5f) * f;\n"
        "    float w1 = fma(fma(1.5f, f, -2.5f) * f, f, 1.0f);\n"
        "    float w2 = fma(fma(-1.5f, f, 2.0f), f, 0.5f) * f;\n"
        "    float w3 = fma(0.5f, f, -0.5f) * f * f;\n"
        "    return w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3;\n"
        "}\n"
        "kernel void rf_das_real_f32(\n"
        "    device const float *rx_data [[buffer(0)]],\n"
        "    device const float *rx_pos [[buffer(1)]],\n"
        "    device const float *focal_pts [[buffer(2)]],\n"
        "    device const float *apod [[buffer(3)]],\n"
        "    device float *out_buf [[buffer(4)]],\n"
        "    device atomic_uint *err_buf [[buffer(5)]],\n"
        "    constant DasP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float tg_rx[64];\n"
        "    threadgroup float tg_ry[64];\n"
        "    threadgroup float tg_rz[64];\n"
        "    threadgroup float tg_ap[64];\n"
        "    const bool active = (gid < P.p_count);\n"
        "    const uint p = P.p_start + (active ? gid : 0u);\n"
        "    float px = 0.0f, py = 0.0f, pz = 0.0f, d_tx = 0.0f;\n"
        "    bool bad_pt = false;\n"
        "    if (active) {\n"
        "        ulong po = ulong(p) * 3ul;\n"
        "        px = focal_pts[po]; py = focal_pts[po + 1ul]; pz = focal_pts[po + 2ul];\n"
        "        if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) { bad_pt = true; record_err(err_buf, 1u); }\n"
        "        else if (P.two_way != 0u) {\n"
        "            float dx = px - P.tx_x, dy = py - P.tx_y, dz = pz - P.tx_z;\n"
        "            d_tx = precise::sqrt(fma(dx, dx, fma(dy, dy, dz * dz)));\n"
        "        }\n"
        "    }\n"
        "    float acc = 0.0f;\n"
        "    for (uint r0 = 0u; r0 < P.n_rx; r0 += 64u) {\n"
        "        const uint rc = min(64u, P.n_rx - r0);\n"
        "        if (tid < rc) {\n"
        "            uint r = r0 + tid;\n"
        "            float rx = rx_pos[3u * r], ry = rx_pos[3u * r + 1u], rz = rx_pos[3u * r + 2u];\n"
        "            float ap = (P.has_apod != 0u && P.per_pt_apod == 0u) ? apod[r] : 1.0f;\n"
        "            if (!isfinite(rx) || !isfinite(ry) || !isfinite(rz) || !isfinite(ap)) record_err(err_buf, 1u);\n"
        "            tg_rx[tid] = rx; tg_ry[tid] = ry; tg_rz[tid] = rz; tg_ap[tid] = ap;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active && !bad_pt) {\n"
        "            for (uint j = 0u; j < rc; j++) {\n"
        "                float dx = px - tg_rx[j], dy = py - tg_ry[j], dz = pz - tg_rz[j];\n"
        "                float dist = d_tx + precise::sqrt(fma(dx, dx, fma(dy, dy, dz * dz)));\n"
        "                float s = fma(dist, P.inv_c_fs, -P.t0_fs);\n"
        "                if (!isfinite(s)) { bad_pt = true; record_err(err_buf, 1u); break; }\n"
        "                float w = (P.has_apod != 0u && P.per_pt_apod != 0u)\n"
        "                              ? apod[ulong(p) * ulong(P.n_rx) + ulong(r0 + j)]\n"
        "                              : tg_ap[j];\n"
        "                if (!isfinite(w)) { bad_pt = true; record_err(err_buf, 1u); break; }\n"
        "                device const float *row = rx_data + ulong(r0 + j) * ulong(P.n_samples);\n"
        "                acc = fma(w, das_interp_real(row, P.n_samples, s, P.interp), acc);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (active) {\n"
        "        if (!isfinite(acc)) record_err(err_buf, 1u);\n"
        "        out_buf[p] = acc;\n"
        "    }\n"
        "}\n"
        "kernel void rf_das_cplx_f32(\n"
        "    device const float *rx_data [[buffer(0)]],\n"
        "    device const float *rx_pos [[buffer(1)]],\n"
        "    device const float *focal_pts [[buffer(2)]],\n"
        "    device const float *apod [[buffer(3)]],\n"
        "    device float *out_buf [[buffer(4)]],\n"
        "    device atomic_uint *err_buf [[buffer(5)]],\n"
        "    constant DasP &P [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float tg_rx[64];\n"
        "    threadgroup float tg_ry[64];\n"
        "    threadgroup float tg_rz[64];\n"
        "    threadgroup float tg_ap[64];\n"
        "    const bool active = (gid < P.p_count);\n"
        "    const uint p = P.p_start + (active ? gid : 0u);\n"
        "    float px = 0.0f, py = 0.0f, pz = 0.0f, d_tx = 0.0f;\n"
        "    bool bad_pt = false;\n"
        "    if (active) {\n"
        "        ulong po = ulong(p) * 3ul;\n"
        "        px = focal_pts[po]; py = focal_pts[po + 1ul]; pz = focal_pts[po + 2ul];\n"
        "        if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) { bad_pt = true; record_err(err_buf, 1u); }\n"
        "        else if (P.two_way != 0u) {\n"
        "            float dx = px - P.tx_x, dy = py - P.tx_y, dz = pz - P.tx_z;\n"
        "            d_tx = precise::sqrt(fma(dx, dx, fma(dy, dy, dz * dz)));\n"
        "        }\n"
        "    }\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint r0 = 0u; r0 < P.n_rx; r0 += 64u) {\n"
        "        const uint rc = min(64u, P.n_rx - r0);\n"
        "        if (tid < rc) {\n"
        "            uint r = r0 + tid;\n"
        "            float rx = rx_pos[3u * r], ry = rx_pos[3u * r + 1u], rz = rx_pos[3u * r + 2u];\n"
        "            float ap = (P.has_apod != 0u && P.per_pt_apod == 0u) ? apod[r] : 1.0f;\n"
        "            if (!isfinite(rx) || !isfinite(ry) || !isfinite(rz) || !isfinite(ap)) record_err(err_buf, 1u);\n"
        "            tg_rx[tid] = rx; tg_ry[tid] = ry; tg_rz[tid] = rz; tg_ap[tid] = ap;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (active && !bad_pt) {\n"
        "            for (uint j = 0u; j < rc; j++) {\n"
        "                float dx = px - tg_rx[j], dy = py - tg_ry[j], dz = pz - tg_rz[j];\n"
        "                float dist = d_tx + precise::sqrt(fma(dx, dx, fma(dy, dy, dz * dz)));\n"
        "                float s = fma(dist, P.inv_c_fs, -P.t0_fs);\n"
        "                float tau = dist * P.inv_c;\n"
        "                if (!isfinite(s) || !isfinite(tau)) { bad_pt = true; record_err(err_buf, 1u); break; }\n"
        "                float w = (P.has_apod != 0u && P.per_pt_apod != 0u)\n"
        "                              ? apod[ulong(p) * ulong(P.n_rx) + ulong(r0 + j)]\n"
        "                              : tg_ap[j];\n"
        "                if (!isfinite(w)) { bad_pt = true; record_err(err_buf, 1u); break; }\n"
        "                device const float *row = rx_data + ulong(r0 + j) * ulong(P.n_samples) * 2ul;\n"
        "                float2 v = das_interp_cplx(row, P.n_samples, s, P.interp);\n"
        "                if (P.has_demod != 0u) {\n"
        "                    float ph = P.two_pi_fc * tau;\n"
        "                    float cs = precise::cos(ph), sn = precise::sin(ph);\n"
        "                    v = float2(fma(v.x, cs, -v.y * sn), fma(v.x, sn, v.y * cs));\n"
        "                }\n"
        "                acc += w * v;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (active) {\n"
        "        if (!isfinite(acc.x) || !isfinite(acc.y)) record_err(err_buf, 1u);\n"
        "        st_c32(out_buf, ulong(p), acc);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Pillar 3b: Narrowband Frequency-Domain Beamforming (Y = W^H X).\n"
        "// Named-scalar simdgroup_float8x8 32x32x16 complex GEMM (0 stack spills).\n"
        "kernel void rf_bf_freq_mma_f32(\n"
        "    device const float *W [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device float *Y [[buffer(2)]],\n"
        "    device atomic_uint *err_buf [[buffer(3)]],\n"
        "    constant BfFreqP &P [[buffer(4)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    const uint fi = tgid.z;\n"
        "    if (fi >= P.f_count) return;\n"
        "    const uint f = P.f_start + fi;\n"
        "    const uint b0 = tgid.y * 32u;\n"
        "    const uint s0 = tgid.x * 32u;\n"
        "    const uint B = P.n_beams, M = P.n_rx, K = P.n_snap;\n"
        "    const ulong w_base = ulong(f) * ulong(B) * ulong(M);\n"
        "    const ulong x_base = ulong(f) * ulong(M) * ulong(K);\n"
        "    const ulong y_base = ulong(f) * ulong(B) * ulong(K);\n"
        "    threadgroup float tg_buf[2048];\n"
        "    threadgroup float *tg_wr = tg_buf;\n"
        "    threadgroup float *tg_wi = tg_buf + 512u;\n"
        "    threadgroup float *tg_xr = tg_buf + 1024u;\n"
        "    threadgroup float *tg_xi = tg_buf + 1536u;\n"
        "    simdgroup_float8x8 yr00 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 yr01 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 yr10 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 yr11 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 yi00 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 yi01 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 yi10 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 yi11 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    const uint sg_r = (sgid >> 1u) * 16u;\n"
        "    const uint sg_c = (sgid & 1u) * 16u;\n"
        "    const float sgn = (P.conj_w != 0u) ? -1.0f : 1.0f;\n"
        "\n"
        "    for (uint k0 = 0u; k0 < M; k0 += 16u) {\n"
        "        for (uint idx = tid; idx < 512u; idx += 128u) {\n"
        "            uint lr = idx >> 4u, lc = idx & 15u;\n"
        "            float2 wv = float2(0.0f, 0.0f);\n"
        "            if (b0 + lr < B && k0 + lc < M) {\n"
        "                wv = ld_c32(W, w_base + ulong(b0 + lr) * ulong(M) + ulong(k0 + lc));\n"
        "                if (!isfinite(wv.x) || !isfinite(wv.y)) record_err(err_buf, 1u);\n"
        "            }\n"
        "            tg_wr[idx] = wv.x;\n"
        "            tg_wi[idx] = sgn * wv.y;\n"
        "            uint xr = idx >> 5u, xc = idx & 31u;\n"
        "            float2 xv = float2(0.0f, 0.0f);\n"
        "            if (k0 + xr < M && s0 + xc < K) {\n"
        "                xv = ld_c32(X, x_base + ulong(k0 + xr) * ulong(K) + ulong(s0 + xc));\n"
        "                if (!isfinite(xv.x) || !isfinite(xv.y)) record_err(err_buf, 1u);\n"
        "            }\n"
        "            tg_xr[idx] = xv.x;\n"
        "            tg_xi[idx] = xv.y;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_float8x8 ar0, ar1, ai0, ai1, br0, br1, bi0, bi1;\n"
        "            simdgroup_load(ar0, tg_wr + (sg_r + 0u) * 16u + kk, 16u);\n"
        "            simdgroup_load(ar1, tg_wr + (sg_r + 8u) * 16u + kk, 16u);\n"
        "            simdgroup_load(ai0, tg_wi + (sg_r + 0u) * 16u + kk, 16u);\n"
        "            simdgroup_load(ai1, tg_wi + (sg_r + 8u) * 16u + kk, 16u);\n"
        "            simdgroup_load(br0, tg_xr + kk * 32u + (sg_c + 0u), 32u);\n"
        "            simdgroup_load(br1, tg_xr + kk * 32u + (sg_c + 8u), 32u);\n"
        "            simdgroup_load(bi0, tg_xi + kk * 32u + (sg_c + 0u), 32u);\n"
        "            simdgroup_load(bi1, tg_xi + kk * 32u + (sg_c + 8u), 32u);\n"
        "            simdgroup_multiply_accumulate(yr00, ar0, br0, yr00);\n"
        "            simdgroup_multiply_accumulate(yr01, ar0, br1, yr01);\n"
        "            simdgroup_multiply_accumulate(yr10, ar1, br0, yr10);\n"
        "            simdgroup_multiply_accumulate(yr11, ar1, br1, yr11);\n"
        "            simdgroup_multiply_accumulate(yi00, ar0, bi0, yi00);\n"
        "            simdgroup_multiply_accumulate(yi01, ar0, bi1, yi01);\n"
        "            simdgroup_multiply_accumulate(yi10, ar1, bi0, yi10);\n"
        "            simdgroup_multiply_accumulate(yi11, ar1, bi1, yi11);\n"
        "            simdgroup_multiply_accumulate(yi00, ai0, br0, yi00);\n"
        "            simdgroup_multiply_accumulate(yi01, ai0, br1, yi01);\n"
        "            simdgroup_multiply_accumulate(yi10, ai1, br0, yi10);\n"
        "            simdgroup_multiply_accumulate(yi11, ai1, br1, yi11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < 512u; idx += 128u) tg_xi[idx] = -tg_xi[idx];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_float8x8 ai0, ai1, nbi0, nbi1;\n"
        "            simdgroup_load(ai0, tg_wi + (sg_r + 0u) * 16u + kk, 16u);\n"
        "            simdgroup_load(ai1, tg_wi + (sg_r + 8u) * 16u + kk, 16u);\n"
        "            simdgroup_load(nbi0, tg_xi + kk * 32u + (sg_c + 0u), 32u);\n"
        "            simdgroup_load(nbi1, tg_xi + kk * 32u + (sg_c + 8u), 32u);\n"
        "            simdgroup_multiply_accumulate(yr00, ai0, nbi0, yr00);\n"
        "            simdgroup_multiply_accumulate(yr01, ai0, nbi1, yr01);\n"
        "            simdgroup_multiply_accumulate(yr10, ai1, nbi0, yr10);\n"
        "            simdgroup_multiply_accumulate(yr11, ai1, nbi1, yr11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    threadgroup float *tg_out_r = tg_buf;\n"
        "    threadgroup float *tg_out_i = tg_buf + 1024u;\n"
        "    simdgroup_store(yr00, tg_out_r + (sg_r + 0u) * 32u + (sg_c + 0u), 32u);\n"
        "    simdgroup_store(yr01, tg_out_r + (sg_r + 0u) * 32u + (sg_c + 8u), 32u);\n"
        "    simdgroup_store(yr10, tg_out_r + (sg_r + 8u) * 32u + (sg_c + 0u), 32u);\n"
        "    simdgroup_store(yr11, tg_out_r + (sg_r + 8u) * 32u + (sg_c + 8u), 32u);\n"
        "    simdgroup_store(yi00, tg_out_i + (sg_r + 0u) * 32u + (sg_c + 0u), 32u);\n"
        "    simdgroup_store(yi01, tg_out_i + (sg_r + 0u) * 32u + (sg_c + 8u), 32u);\n"
        "    simdgroup_store(yi10, tg_out_i + (sg_r + 8u) * 32u + (sg_c + 0u), 32u);\n"
        "    simdgroup_store(yi11, tg_out_i + (sg_r + 8u) * 32u + (sg_c + 8u), 32u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "        uint lr = idx >> 5u, lc = idx & 31u;\n"
        "        if (b0 + lr < B && s0 + lc < K) {\n"
        "            float vr = tg_out_r[idx], vi = tg_out_i[idx];\n"
        "            if (!isfinite(vr) || !isfinite(vi)) record_err(err_buf, 1u);\n"
        "            st_c32(Y, y_base + ulong(b0 + lr) * ulong(K) + ulong(s0 + lc), float2(vr, vi));\n"
        "        }\n"
        "    }\n"
        "}\n"
        "kernel void rf_bf_freq_gen_f32(\n"
        "    device const float *W [[buffer(0)]],\n"
        "    device const float *X [[buffer(1)]],\n"
        "    device float *Y [[buffer(2)]],\n"
        "    device atomic_uint *err_buf [[buffer(3)]],\n"
        "    constant BfFreqP &P [[buffer(4)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    const uint s = gid.x, b = gid.y, fi = gid.z;\n"
        "    if (fi >= P.f_count || b >= P.n_beams || s >= P.n_snap) return;\n"
        "    const uint f = P.f_start + fi;\n"
        "    const uint M = P.n_rx, K = P.n_snap;\n"
        "    const ulong wb = (ulong(f) * ulong(P.n_beams) + ulong(b)) * ulong(M);\n"
        "    const ulong xb = ulong(f) * ulong(M) * ulong(K) + ulong(s);\n"
        "    const float sgn = (P.conj_w != 0u) ? -1.0f : 1.0f;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint r = 0u; r < M; r++) {\n"
        "        float2 w = ld_c32(W, wb + ulong(r));\n"
        "        float2 x = ld_c32(X, xb + ulong(r) * ulong(K));\n"
        "        if (!isfinite(w.x) || !isfinite(w.y) || !isfinite(x.x) || !isfinite(x.y)) record_err(err_buf, 1u);\n"
        "        w.y *= sgn;\n"
        "        acc += cmul(w, x);\n"
        "    }\n"
        "    if (!isfinite(acc.x) || !isfinite(acc.y)) record_err(err_buf, 1u);\n"
        "    st_c32(Y, (ulong(f) * ulong(P.n_beams) + ulong(b)) * ulong(K) + ulong(s), acc);\n"
        "}\n";
}

static NSString *rf_metal_source_part4(void)
{
    return @
        "\n"
        "// Pillar 4: Batched Spatial Covariance, Hermitian Cholesky (MVDR),\n"
        "// Parallel Cyclic-Tournament Hermitian Jacobi (MUSIC), & Fused MMA Spectrum\n"
        "\n"
        "// Step 1a: General fused Covariance + optional FBSS + diag_load (1 TG/bin, M <= 64).\n"
        "kernel void rf_doa_cov_gen_f32(\n"
        "    device const float *X [[buffer(0)]],\n"
        "    device float2 *R_out [[buffer(1)]],\n"
        "    device atomic_uint *err_buf [[buffer(2)]],\n"
        "    constant DoaP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tgid >= P.b_count) return;\n"
        "    const uint b = P.b_start + tgid;\n"
        "    const uint M = P.n_rx, K = P.n_snap;\n"
        "    const float inv_k = 1.0f / float(K);\n"
        "    const ulong xb = ulong(b) * ulong(M) * ulong(K);\n"
        "    const ulong rb = ulong(tgid) * ulong(M) * ulong(M);\n"
        "    const uint mm = M * M;\n"
        "    // Validate all X[b] elements for finiteness.\n"
        "    const ulong tot_x = ulong(M) * ulong(K);\n"
        "    for (ulong u = ulong(tid); u < tot_x; u += 128ul) {\n"
        "        float2 v = ld_c32(X, xb + u);\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) record_err(err_buf, 1u);\n"
        "    }\n"
        "    for (uint idx = tid; idx < mm; idx += 128u) {\n"
        "        uint i = idx / M, j = idx - i * M;\n"
        "        if (j > i) continue;\n"
        "        float sr = 0.0f, si = 0.0f;\n"
        "        const ulong xi = xb + ulong(i) * ulong(K);\n"
        "        const ulong xj = xb + ulong(j) * ulong(K);\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            float2 a = ld_c32(X, xi + ulong(k));\n"
        "            float2 c = ld_c32(X, xj + ulong(k));\n"
        "            sr = fma(a.x, c.x, fma(a.y, c.y, sr));\n"
        "            si = fma(a.y, c.x, fma(-a.x, c.y, si));\n"
        "        }\n"
        "        sr *= inv_k;\n"
        "        si = (i == j) ? 0.0f : (si * inv_k);\n"
        "        if (!isfinite(sr) || !isfinite(si)) record_err(err_buf, 1u);\n"
        "        R_out[rb + ulong(i * M + j)] = float2(sr, si);\n"
        "        if (i != j) R_out[rb + ulong(j * M + i)] = float2(sr, -si);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Step 1b: simdgroup_float8x8 32x32 MMA Covariance R = (1/K) X X^H (M >= 16, K >= 32).\n"
        "kernel void rf_doa_cov_mma_f32(\n"
        "    device const float *X [[buffer(0)]],\n"
        "    device float2 *R_out [[buffer(1)]],\n"
        "    device atomic_uint *err_buf [[buffer(2)]],\n"
        "    constant DoaP &P [[buffer(3)]],\n"
        "    uint3 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    const uint bi = tgid.z;\n"
        "    if (bi >= P.b_count) return;\n"
        "    const uint b = P.b_start + bi;\n"
        "    const uint i0 = tgid.y * 32u;\n"
        "    const uint j0 = tgid.x * 32u;\n"
        "    const uint M = P.n_rx, K = P.n_snap;\n"
        "    const float inv_k = 1.0f / float(K);\n"
        "    const ulong xb = ulong(b) * ulong(M) * ulong(K);\n"
        "    const ulong rb = ulong(bi) * ulong(M) * ulong(M);\n"
        "    threadgroup float tg_buf[2048];\n"
        "    threadgroup float *tg_ar = tg_buf;\n"
        "    threadgroup float *tg_ai = tg_buf + 512u;\n"
        "    threadgroup float *tg_br = tg_buf + 1024u;\n"
        "    threadgroup float *tg_bi = tg_buf + 1536u;\n"
        "    simdgroup_float8x8 rr00 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 rr01 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 rr10 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 rr11 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 ri00 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 ri01 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 ri10 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    simdgroup_float8x8 ri11 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "    const uint sg_r = (sgid >> 1u) * 16u;\n"
        "    const uint sg_c = (sgid & 1u) * 16u;\n"
        "    for (uint k0 = 0u; k0 < K; k0 += 16u) {\n"
        "        for (uint idx = tid; idx < 512u; idx += 128u) {\n"
        "            uint lr = idx >> 4u, lc = idx & 15u;\n"
        "            float2 av = float2(0.0f, 0.0f);\n"
        "            if (i0 + lr < M && k0 + lc < K) {\n"
        "                av = ld_c32(X, xb + ulong(i0 + lr) * ulong(K) + ulong(k0 + lc));\n"
        "                if (!isfinite(av.x) || !isfinite(av.y)) record_err(err_buf, 1u);\n"
        "            }\n"
        "            tg_ar[idx] = av.x;\n"
        "            tg_ai[idx] = av.y;\n"
        "            // B = X^H: B[kk, j] = conj(X[j, kk]) -> br = Xr[j, kk], bi = -Xi[j, kk]\n"
        "            uint kk = idx >> 5u, jc = idx & 31u;\n"
        "            float2 bv = float2(0.0f, 0.0f);\n"
        "            if (j0 + jc < M && k0 + kk < K) {\n"
        "                bv = ld_c32(X, xb + ulong(j0 + jc) * ulong(K) + ulong(k0 + kk));\n"
        "                if (!isfinite(bv.x) || !isfinite(bv.y)) record_err(err_buf, 1u);\n"
        "            }\n"
        "            tg_br[idx] = bv.x;\n"
        "            tg_bi[idx] = bv.y;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_float8x8 ar0, ar1, ai0, ai1, br0, br1, bi0, bi1;\n"
        "            simdgroup_load(ar0, tg_ar + (sg_r + 0u) * 16u + kk, 16u);\n"
        "            simdgroup_load(ar1, tg_ar + (sg_r + 8u) * 16u + kk, 16u);\n"
        "            simdgroup_load(ai0, tg_ai + (sg_r + 0u) * 16u + kk, 16u);\n"
        "            simdgroup_load(ai1, tg_ai + (sg_r + 8u) * 16u + kk, 16u);\n"
        "            simdgroup_load(br0, tg_br + kk * 32u + (sg_c + 0u), 32u);\n"
        "            simdgroup_load(br1, tg_br + kk * 32u + (sg_c + 8u), 32u);\n"
        "            simdgroup_load(bi0, tg_bi + kk * 32u + (sg_c + 0u), 32u);\n"
        "            simdgroup_load(bi1, tg_bi + kk * 32u + (sg_c + 8u), 32u);\n"
        "            // Re(X X^H) = ar*br + ai*bi ; Im(X X^H) = ai*br - ar*bi\n"
        "            simdgroup_multiply_accumulate(rr00, ar0, br0, rr00);\n"
        "            simdgroup_multiply_accumulate(rr01, ar0, br1, rr01);\n"
        "            simdgroup_multiply_accumulate(rr10, ar1, br0, rr10);\n"
        "            simdgroup_multiply_accumulate(rr11, ar1, br1, rr11);\n"
        "            simdgroup_multiply_accumulate(rr00, ai0, bi0, rr00);\n"
        "            simdgroup_multiply_accumulate(rr01, ai0, bi1, rr01);\n"
        "            simdgroup_multiply_accumulate(rr10, ai1, bi0, rr10);\n"
        "            simdgroup_multiply_accumulate(rr11, ai1, bi1, rr11);\n"
        "            simdgroup_multiply_accumulate(ri00, ai0, br0, ri00);\n"
        "            simdgroup_multiply_accumulate(ri01, ai0, br1, ri01);\n"
        "            simdgroup_multiply_accumulate(ri10, ai1, br0, ri10);\n"
        "            simdgroup_multiply_accumulate(ri11, ai1, br1, ri11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < 512u; idx += 128u) tg_bi[idx] = -tg_bi[idx];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "            simdgroup_float8x8 ar0, ar1, nbi0, nbi1;\n"
        "            simdgroup_load(ar0, tg_ar + (sg_r + 0u) * 16u + kk, 16u);\n"
        "            simdgroup_load(ar1, tg_ar + (sg_r + 8u) * 16u + kk, 16u);\n"
        "            simdgroup_load(nbi0, tg_bi + kk * 32u + (sg_c + 0u), 32u);\n"
        "            simdgroup_load(nbi1, tg_bi + kk * 32u + (sg_c + 8u), 32u);\n"
        "            simdgroup_multiply_accumulate(ri00, ar0, nbi0, ri00);\n"
        "            simdgroup_multiply_accumulate(ri01, ar0, nbi1, ri01);\n"
        "            simdgroup_multiply_accumulate(ri10, ar1, nbi0, ri10);\n"
        "            simdgroup_multiply_accumulate(ri11, ar1, nbi1, ri11);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    threadgroup float *tg_out_r = tg_buf;\n"
        "    threadgroup float *tg_out_i = tg_buf + 1024u;\n"
        "    simdgroup_store(rr00, tg_out_r + (sg_r + 0u) * 32u + (sg_c + 0u), 32u);\n"
        "    simdgroup_store(rr01, tg_out_r + (sg_r + 0u) * 32u + (sg_c + 8u), 32u);\n"
        "    simdgroup_store(rr10, tg_out_r + (sg_r + 8u) * 32u + (sg_c + 0u), 32u);\n"
        "    simdgroup_store(rr11, tg_out_r + (sg_r + 8u) * 32u + (sg_c + 8u), 32u);\n"
        "    simdgroup_store(ri00, tg_out_i + (sg_r + 0u) * 32u + (sg_c + 0u), 32u);\n"
        "    simdgroup_store(ri01, tg_out_i + (sg_r + 0u) * 32u + (sg_c + 8u), 32u);\n"
        "    simdgroup_store(ri10, tg_out_i + (sg_r + 8u) * 32u + (sg_c + 0u), 32u);\n"
        "    simdgroup_store(ri11, tg_out_i + (sg_r + 8u) * 32u + (sg_c + 8u), 32u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "        uint lr = idx >> 5u, lc = idx & 31u;\n"
        "        uint gi = i0 + lr, gj = j0 + lc;\n"
        "        if (gi < M && gj < M) {\n"
        "            float vr = tg_out_r[idx] * inv_k;\n"
        "            float vi = (gi == gj) ? 0.0f : (tg_out_i[idx] * inv_k);\n"
        "            if (!isfinite(vr) || !isfinite(vi)) record_err(err_buf, 1u);\n"
        "            R_out[rb + ulong(gi * M + gj)] = float2(vr, vi);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Step 1c: Optional FBSS + exact Hermitian symmetrize + diag_load in-place on R.\n"
        "kernel void rf_doa_cov_post_f32(\n"
        "    device float2 *R [[buffer(0)]],\n"
        "    device atomic_uint *err_buf [[buffer(1)]],\n"
        "    constant DoaP &P [[buffer(2)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tgid >= P.b_count) return;\n"
        "    const uint M = P.n_rx;\n"
        "    const uint mm = M * M;\n"
        "    const ulong rb = ulong(tgid) * ulong(mm);\n"
        "    for (uint idx = tid; idx < mm; idx += 64u) sm[idx] = R[rb + ulong(idx)];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < mm; idx += 64u) {\n"
        "        uint i = idx / M, j = idx - i * M;\n"
        "        float2 a = sm[i * M + j];\n"
        "        float2 b = sm[j * M + i];\n"
        "        float2 h = float2(0.5f * (a.x + b.x), (i == j) ? 0.0f : 0.5f * (a.y - b.y));\n"
        "        if (P.fbss != 0u) {\n"
        "            uint mi = M - 1u - i, mj = M - 1u - j;\n"
        "            float2 c = sm[mi * M + mj];\n"
        "            float2 d = sm[mj * M + mi];\n"
        "            float2 h2 = float2(0.5f * (c.x + d.x), (mi == mj) ? 0.0f : 0.5f * (c.y - d.y));\n"
        "            h = float2(0.5f * (h.x + h2.x), (i == j) ? 0.0f : 0.5f * (h.y - h2.y));\n"
        "        }\n"
        "        if (i == j) h.x += P.diag_load;\n"
        "        if (!isfinite(h.x) || !isfinite(h.y)) record_err(err_buf, 1u);\n"
        "        R[rb + ulong(idx)] = h;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Step 2a (MVDR): Parallel TG-resident Hermitian Cholesky R = L L^H + In-Place L^{-1}\n"
        "// (+ optional R^{-1} = L^{-H} L^{-1} when has_weights != 0). 1 TG (64 threads) per bin.\n"
        "kernel void rf_doa_chol_inv_f32(\n"
        "    device const float2 *R [[buffer(0)]],\n"
        "    device float2 *Q_out [[buffer(1)]],\n"
        "    device atomic_uint *err_buf [[buffer(2)]],\n"
        "    constant DoaP &P [[buffer(3)]],\n"
        "    threadgroup float2 *L [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tgid >= P.b_count) return;\n"
        "    const uint M = P.n_rx;\n"
        "    const uint mm = M * M;\n"
        "    const ulong rb = ulong(tgid) * ulong(mm);\n"
        "    for (uint idx = tid; idx < mm; idx += 64u) {\n"
        "        L[idx] = R[rb + ulong(idx)];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float sc = 0.0f;\n"
        "    for (uint i = 0u; i < M; i++) sc = max(sc, L[i * M + i].x);\n"
        "    const float scale = RF_CHOL_TOL * max(sc, 1.0f);\n"
        "    if (M >= 2u && tid == 0u) L[1].x = 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    bool bad_bin = false;\n"
        "    // Parallel right-looking Hermitian Cholesky in TG SRAM (0 B static TG).\n"
        "    for (uint k = 0u; k < M; k++) {\n"
        "        if (tid == 0u) {\n"
        "            float d = L[k * M + k].x;\n"
        "            if (!isfinite(d)) { L[k * M + k].y = -1.0f; record_err(err_buf, 1u); }\n"
        "            else if (d <= scale) { L[k * M + k].y = -1.0f; record_err(err_buf, 2u); }\n"
        "            else {\n"
        "                float lkk = precise::sqrt(d);\n"
        "                float ilkk = 1.0f / lkk;\n"
        "                if (!isfinite(ilkk)) { L[k * M + k].y = -1.0f; record_err(err_buf, 1u); }\n"
        "                else L[k * M + k] = float2(lkk, ilkk);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float ilkk = L[k * M + k].y;\n"
        "        if (!(ilkk > 0.0f)) { bad_bin = true; break; }\n"
        "        if (tid > k && tid < M) {\n"
        "            float2 v = L[tid * M + k] * ilkk;\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) {\n"
        "                record_err(err_buf, 1u);\n"
        "                if (M >= 2u) L[1].x = -1.0f;\n"
        "            }\n"
        "            L[tid * M + k] = v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (M >= 2u && L[1].x < 0.0f) { bad_bin = true; break; }\n"
        "        // Trailing Hermitian rank-1 update on lower triangle (i >= j > k)\n"
        "        if (tid > k && tid < M) {\n"
        "            float2 lik = L[tid * M + k];\n"
        "            for (uint j = k + 1u; j <= tid; j++) {\n"
        "                float2 ljk = L[j * M + k];\n"
        "                float2 cur = L[tid * M + j];\n"
        "                cur.x -= fma(lik.x, ljk.x, lik.y * ljk.y);\n"
        "                cur.y = (tid == j) ? 0.0f : (cur.y - fma(lik.y, ljk.x, -lik.x * ljk.y));\n"
        "                L[tid * M + j] = cur;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (bad_bin) {\n"
        "        for (uint idx = tid; idx < mm; idx += 64u) Q_out[rb + ulong(idx)] = float2(0.0f, 0.0f);\n"
        "        return;\n"
        "    }\n"
        "    // In-place parallel row-by-row lower-triangular inversion L -> L^{-1}.\n"
        "    // L[i, i].y already stores 1 / L[i, i].x -> move into L[i, i].x (0 B static TG).\n"
        "    if (tid < M) {\n"
        "        float id = L[tid * M + tid].y;\n"
        "        L[tid * M + tid] = float2(id, 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = 1u; i < M; i++) {\n"
        "        float2 new_v = float2(0.0f, 0.0f);\n"
        "        if (tid < i) {\n"
        "            float2 s = float2(0.0f, 0.0f);\n"
        "            for (uint k = tid; k < i; k++) {\n"
        "                s += cmul(L[i * M + k], L[k * M + tid]);\n"
        "            }\n"
        "            new_v = (-L[i * M + i].x) * s;\n"
        "            if (!isfinite(new_v.x) || !isfinite(new_v.y)) record_err(err_buf, 1u);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < i) L[i * M + tid] = new_v;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (P.has_weights == 0u) {\n"
        "        // Zero strict upper triangle and store Q = L^{-1} [M, M].\n"
        "        for (uint idx = tid; idx < mm; idx += 64u) {\n"
        "            uint i = idx / M, j = idx - i * M;\n"
        "            Q_out[rb + ulong(idx)] = (j <= i) ? L[idx] : float2(0.0f, 0.0f);\n"
        "        }\n"
        "    } else {\n"
        "        // Compute R^{-1} = L^{-H} * L^{-1} directly from TG L^{-1}.\n"
        "        for (uint idx = tid; idx < mm; idx += 64u) {\n"
        "            uint i = idx / M, j = idx - i * M;\n"
        "            uint k0 = max(i, j);\n"
        "            float2 s = float2(0.0f, 0.0f);\n"
        "            for (uint k = k0; k < M; k++) {\n"
        "                float2 a = L[k * M + i]; // conj(a) * b\n"
        "                float2 b = L[k * M + j];\n"
        "                s.x += fma(a.x, b.x, a.y * b.y);\n"
        "                s.y += fma(a.x, b.y, -a.y * b.x);\n"
        "            }\n"
        "            if (i == j) s.y = 0.0f;\n"
        "            if (!isfinite(s.x) || !isfinite(s.y)) record_err(err_buf, 1u);\n"
        "            Q_out[rb + ulong(idx)] = s;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Bank-conflict-free cyclic indexing (0 extra bytes) + O(1) tournament pair.\n"
        "static inline uint jidx(uint r, uint c, uint M) {\n"
        "    uint cc = c + r;\n"
        "    if (cc >= M) cc -= M;\n"
        "    return r * M + cc;\n"
        "}\n"
        "static inline uint rr_idx(uint pos, uint stg, uint nm1) {\n"
        "    if (pos == 0u) return 0u;\n"
        "    uint t = pos - 1u + stg;\n"
        "    if (t >= nm1) t -= nm1;\n"
        "    return 1u + t;\n"
        "}\n"
        "\n"
        "// Step 2b (MUSIC, M <= 32): 1 simdgroup (32 threads) per bin, 100% TG-SRAM resident\n"
        "// bank-conflict-free zero-spill parallel cyclic-tournament Hermitian Jacobi.\n"
        "kernel void rf_doa_jacobi_sg32_f32(\n"
        "    device const float2 *R [[buffer(0)]],\n"
        "    device float2 *Q_out [[buffer(1)]],\n"
        "    device float *eig_out [[buffer(2)]],\n"
        "    device atomic_uint *sw_out [[buffer(3)]],\n"
        "    device atomic_uint *err_buf [[buffer(4)]],\n"
        "    constant DoaP &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm_base [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgs_per_tg [[simdgroups_per_threadgroup]]) {\n"
        "    const uint bi = tgid * sgs_per_tg + sgid;\n"
        "    const bool valid_b = (bi < P.b_count);\n"
        "    const uint M = P.n_rx;\n"
        "    const uint P_even = (M + 1u) & ~1u;\n"
        "    const uint nm1 = P_even - 1u;\n"
        "    const uint half_p = P_even >> 1u;\n"
        "    const uint stride = M * M;\n"
        "    // Per-simdgroup TG layout: A[M*M], U[M*M] (exact 16 KiB at M=32 -> 2 bins/32KiB!).\n"
        "    threadgroup float2 *A = sm_base + sgid * (2u * stride);\n"
        "    threadgroup float2 *U = A + stride;\n"
        "    const ulong rb = ulong(valid_b ? bi : 0u) * ulong(stride);\n"
        "    if (valid_b) {\n"
        "        for (uint idx = sgl; idx < stride; idx += 32u) {\n"
        "            uint r = idx / M, c = idx - r * M;\n"
        "            uint ji = jidx(r, c, M);\n"
        "            A[ji] = R[rb + ulong(idx)];\n"
        "            U[ji] = (r == c) ? float2(1.0f, 0.0f) : float2(0.0f, 0.0f);\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float d_abs = (valid_b && sgl < M) ? fabs(A[jidx(sgl, sgl, M)].x) : 0.0f;\n"
        "    float scale = simd_max(d_abs);\n"
        "    float tol = RF_JACOBI_TOL * max(scale, 1.0f);\n"
        "    const bool dual_au = (M <= 16u);\n"
        "    const uint au_row = dual_au ? (sgl & 15u) : sgl;\n"
        "    const bool do_u_half = dual_au && (sgl >= 16u);\n"
        "    threadgroup float2 *AU_mat = do_u_half ? U : A;\n"
        "    uint sw = 0u;\n"
        "    for (; sw < P.max_sweeps; sw++) {\n"
        "        bool sweep_rot = false;\n"
        "        for (uint stg = 0u; stg < nm1; stg++) {\n"
        "            float my_c = 1.0f, my_scr = 0.0f, my_sci = 0.0f;\n"
        "            bool my_rot = false;\n"
        "            uint my_p = 0u, my_q = 0u;\n"
        "            if (valid_b && sgl < half_p) {\n"
        "                uint p = rr_idx(sgl, stg, nm1);\n"
        "                uint q = rr_idx(nm1 - sgl, stg, nm1);\n"
        "                if (p > q) { uint t = p; p = q; q = t; }\n"
        "                my_p = p; my_q = q;\n"
        "                if (p < M && q < M) {\n"
        "                    float2 apq = A[jidx(p, q, M)];\n"
        "                    float r2 = fma(apq.x, apq.x, apq.y * apq.y);\n"
        "                    if (!isfinite(r2)) record_err(err_buf, 1u);\n"
        "                    else if (r2 > tol * tol) {\n"
        "                        float r = precise::sqrt(r2);\n"
        "                        float app = A[jidx(p, p, M)].x, aqq = A[jidx(q, q, M)].x;\n"
        "                        float tau = (aqq - app) / (2.0f * r);\n"
        "                        float t = (tau >= 0.0f)\n"
        "                                      ? (1.0f / (tau + precise::sqrt(fma(tau, tau, 1.0f))))\n"
        "                                      : (-1.0f / (-tau + precise::sqrt(fma(tau, tau, 1.0f))));\n"
        "                        my_c = 1.0f / precise::sqrt(fma(t, t, 1.0f));\n"
        "                        float s = t * my_c;\n"
        "                        float inv_r = 1.0f / r;\n"
        "                        my_scr = s * (apq.x * inv_r);\n"
        "                        my_sci = s * (apq.y * inv_r);\n"
        "                        my_rot = true;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            uint rot_mask = uint(simd_vote::vote_t(simd_ballot(my_rot)));\n"
        "            if (rot_mask != 0u) {\n"
        "                sweep_rot = true;\n"
        "                // Column updates A <- A G, U <- U G via register simd_shuffle + ctz bit-skip.\n"
        "                uint rm = rot_mask;\n"
        "                while (rm != 0u) {\n"
        "                    uint j = ctz(rm);\n"
        "                    rm &= (rm - 1u);\n"
        "                    float c_v = simd_shuffle(my_c, j);\n"
        "                    float scr = simd_shuffle(my_scr, j);\n"
        "                    float sci = simd_shuffle(my_sci, j);\n"
        "                    uint p = simd_shuffle(my_p, j);\n"
        "                    uint q = simd_shuffle(my_q, j);\n"
        "                    if (valid_b && au_row < M) {\n"
        "                        uint ip = jidx(au_row, p, M), iq = jidx(au_row, q, M);\n"
        "                        float2 ap = AU_mat[ip], aq = AU_mat[iq];\n"
        "                        AU_mat[ip] = float2(c_v * ap.x - (scr * aq.x + sci * aq.y),\n"
        "                                            c_v * ap.y - (scr * aq.y - sci * aq.x));\n"
        "                        AU_mat[iq] = float2((scr * ap.x - sci * ap.y) + c_v * aq.x,\n"
        "                                            (scr * ap.y + sci * ap.x) + c_v * aq.y);\n"
        "                        if (!dual_au) {\n"
        "                            float2 up = U[ip], uq = U[iq];\n"
        "                            U[ip] = float2(c_v * up.x - (scr * uq.x + sci * uq.y),\n"
        "                                           c_v * up.y - (scr * uq.y - sci * uq.x));\n"
        "                            U[iq] = float2((scr * up.x - sci * up.y) + c_v * uq.x,\n"
        "                                           (scr * up.y + sci * up.x) + c_v * uq.y);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                // Row updates A <- G^H A.\n"
        "                rm = rot_mask;\n"
        "                while (rm != 0u) {\n"
        "                    uint j = ctz(rm);\n"
        "                    rm &= (rm - 1u);\n"
        "                    float c_v = simd_shuffle(my_c, j);\n"
        "                    float scr = simd_shuffle(my_scr, j);\n"
        "                    float sci = simd_shuffle(my_sci, j);\n"
        "                    uint p = simd_shuffle(my_p, j);\n"
        "                    uint q = simd_shuffle(my_q, j);\n"
        "                    if (valid_b && sgl < M) {\n"
        "                        uint ip = jidx(p, sgl, M), iq = jidx(q, sgl, M);\n"
        "                        float2 ap = A[ip], aq = A[iq];\n"
        "                        A[ip] = float2(c_v * ap.x - (scr * aq.x - sci * aq.y),\n"
        "                                       c_v * ap.y - (scr * aq.y + sci * aq.x));\n"
        "                        A[iq] = float2((scr * ap.x + sci * ap.y) + c_v * aq.x,\n"
        "                                       (scr * ap.y - sci * ap.x) + c_v * aq.y);\n"
        "                    }\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (valid_b && my_rot) {\n"
        "                    A[jidx(my_p, my_q, M)] = float2(0.0f, 0.0f);\n"
        "                    A[jidx(my_q, my_p, M)] = float2(0.0f, 0.0f);\n"
        "                    A[jidx(my_p, my_p, M)].y = 0.0f;\n"
        "                    A[jidx(my_q, my_q, M)].y = 0.0f;\n"
        "                }\n"
        "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "        if (!simd_any(sweep_rot)) break;\n"
        "    }\n"
        "    if (valid_b) {\n"
        "        if (sgl == 0u) {\n"
        "            uint sw_u = sw + (sw < P.max_sweeps ? 1u : 0u);\n"
        "            atomic_fetch_max_explicit(sw_out, sw_u, memory_order_relaxed);\n"
        "        }\n"
        "        // Parallel ascending rank computation for eigenvalues (M <= 32).\n"
        "        float my_ev = (sgl < M) ? A[jidx(sgl, sgl, M)].x : INFINITY;\n"
        "        if (sgl < M && !isfinite(my_ev)) record_err(err_buf, 1u);\n"
        "        uint rank = 0u;\n"
        "        if (sgl < M) {\n"
        "            for (uint k = 0u; k < M; k++) {\n"
        "                float ek = A[jidx(k, k, M)].x;\n"
        "                if (ek < my_ev || (ek == my_ev && k < sgl)) rank++;\n"
        "            }\n"
        "            if (P.has_eig != 0u) eig_out[ulong(P.b_start + bi) * ulong(M) + ulong(rank)] = my_ev;\n"
        "            if (rank < P.n_q_rows) {\n"
        "                ulong qb = ulong(bi) * ulong(P.n_q_rows) * ulong(M) + ulong(rank) * ulong(M);\n"
        "                for (uint row = 0u; row < M; row++) {\n"
        "                    float2 u = U[jidx(row, sgl, M)];\n"
        "                    Q_out[qb + ulong(row)] = float2(u.x, -u.y);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Step 2b-fast (MUSIC, 3 <= M <= 32): In-place TG-SRAM Hermitian Householder\n"
        "// Tridiagonalization + Implicit Wilkinson-Shifted Tridiagonal QL (ONLY M*M*8 B/bin!).\n"
        "// 8 bins/TG at M<=16 (16 KiB), 4 bins/TG at M<=32 (32 KiB), 0 barriers inside QL!\n"
        "kernel void rf_doa_herm_qr_sg32_f32(\n"
        "    device const float2 *R [[buffer(0)]],\n"
        "    device float2 *Q_out [[buffer(1)]],\n"
        "    device float *eig_out [[buffer(2)]],\n"
        "    device atomic_uint *sw_out [[buffer(3)]],\n"
        "    device atomic_uint *err_buf [[buffer(4)]],\n"
        "    constant DoaP &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm_base [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]],\n"
        "    uint sgl [[thread_index_in_simdgroup]],\n"
        "    uint sgs_per_tg [[simdgroups_per_threadgroup]]) {\n"
        "    const uint bi = tgid * sgs_per_tg + sgid;\n"
        "    const bool valid_b = (bi < P.b_count);\n"
        "    const uint M = P.n_rx;\n"
        "    const uint stride = M * M;\n"
        "    threadgroup float2 *A = sm_base + sgid * stride;\n"
        "    const ulong rb = ulong(valid_b ? bi : 0u) * ulong(stride);\n"
        "    if (valid_b) {\n"
        "        for (uint idx = sgl; idx < stride; idx += 32u) {\n"
        "            uint r = idx / M, c = idx - r * M;\n"
        "            A[jidx(r, c, M)] = R[rb + ulong(idx)];\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float my_d = 0.0f, my_e = 0.0f;\n"
        "    float2 my_tau = float2(0.0f, 0.0f);\n"
        "    // Stage 1: Hermitian Householder reduction R = Q T Q^H (real symmetric tridiagonal T).\n"
        "    for (uint k = 0u; k + 1u < M; k++) {\n"
        "        float2 x_v = (valid_b && sgl > k && sgl < M) ? A[jidx(sgl, k, M)] : float2(0.0f, 0.0f);\n"
        "        float n2 = simd_sum(fma(x_v.x, x_v.x, x_v.y * x_v.y));\n"
        "        float2 x0 = float2(simd_shuffle(x_v.x, k + 1u), simd_shuffle(x_v.y, k + 1u));\n"
        "        float2 tau = float2(0.0f, 0.0f);\n"
        "        float e_k = 0.0f;\n"
        "        float2 u_v = float2(0.0f, 0.0f);\n"
        "        if (valid_b && n2 > 0.0f) {\n"
        "            float nx = precise::sqrt(n2);\n"
        "            if (!isfinite(nx)) record_err(err_buf, 1u);\n"
        "            float br = (x0.x >= 0.0f) ? -nx : nx;\n"
        "            float2 v0 = float2(x0.x - br, x0.y);\n"
        "            float v0_n2 = fma(v0.x, v0.x, v0.y * v0.y);\n"
        "            if (v0_n2 > 0.0f) {\n"
        "                float inv_n2 = 1.0f / v0_n2;\n"
        "                float2 inv_v0 = float2(v0.x * inv_n2, -v0.y * inv_n2);\n"
        "                float inv_br = 1.0f / br;\n"
        "                tau = float2((br - x0.x) * inv_br, -x0.y * inv_br);\n"
        "                e_k = br;\n"
        "                if (sgl == k + 1u) u_v = float2(1.0f, 0.0f);\n"
        "                else if (sgl > k + 1u && sgl < M) u_v = cmul(x_v, inv_v0);\n"
        "            }\n"
        "        }\n"
        "        if (sgl == k) { my_tau = tau; my_e = e_k; }\n"
        "        if (valid_b && sgl > k + 1u && sgl < M) A[jidx(sgl, k, M)] = u_v;\n"
        "        if (valid_b && (k + 2u < M) && (tau.x != 0.0f || tau.y != 0.0f)) {\n"
        "            float2 Au = float2(0.0f, 0.0f);\n"
        "            for (uint j = k + 1u; j < M; j++) {\n"
        "                float2 uj = float2(simd_shuffle(u_v.x, j), simd_shuffle(u_v.y, j));\n"
        "                if (sgl > k && sgl < M) Au += cmul(A[jidx(sgl, j, M)], uj);\n"
        "            }\n"
        "            float2 q_v = cmul(tau, Au);\n"
        "            float uAu = simd_sum((sgl > k && sgl < M) ? fma(u_v.x, Au.x, u_v.y * Au.y) : 0.0f);\n"
        "            float ak = -0.5f * fma(tau.x, tau.x, tau.y * tau.y) * uAu;\n"
        "            float2 w_v = q_v + ak * u_v;\n"
        "            for (uint j = k + 1u; j < M; j++) {\n"
        "                float2 uj = float2(simd_shuffle(u_v.x, j), simd_shuffle(u_v.y, j));\n"
        "                float2 wj = float2(simd_shuffle(w_v.x, j), simd_shuffle(w_v.y, j));\n"
        "                if (sgl > k && sgl < M) {\n"
        "                    uint ij = jidx(sgl, j, M);\n"
        "                    float2 cur = A[ij] - cmul_conj_b(u_v, wj) - cmul_conj_b(w_v, uj);\n"
        "                    if (sgl == j) cur.y = 0.0f;\n"
        "                    A[ij] = cur;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (valid_b && sgl < M) my_d = A[jidx(sgl, sgl, M)].x;\n"
        "    if (sgl == M - 1u) my_e = 0.0f;\n"
        "    // Stage 2: In-place backward Householder accumulation Q = H_0 * ... * H_{M-2}.\n"
        "    if (valid_b && sgl == M - 1u) A[jidx(M - 1u, M - 1u, M)] = float2(1.0f, 0.0f);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (int ki = int(M) - 2; ki >= 0; ki--) {\n"
        "        uint k = uint(ki);\n"
        "        float2 tau_k = float2(simd_shuffle(my_tau.x, k), simd_shuffle(my_tau.y, k));\n"
        "        float2 u_v = float2(0.0f, 0.0f);\n"
        "        if (valid_b) {\n"
        "            if (sgl == k + 1u) u_v = float2(1.0f, 0.0f);\n"
        "            else if (sgl > k + 1u && sgl < M) u_v = A[jidx(sgl, k, M)];\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (valid_b) {\n"
        "            if (sgl > k && sgl < M) {\n"
        "                A[jidx(sgl, k, M)] = float2(0.0f, 0.0f);\n"
        "                A[jidx(k, sgl, M)] = float2(0.0f, 0.0f);\n"
        "            }\n"
        "            if (sgl == k) A[jidx(k, k, M)] = float2(1.0f, 0.0f);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (valid_b && (tau_k.x != 0.0f || tau_k.y != 0.0f)) {\n"
        "            for (uint c = k + 1u; c < M; c++) {\n"
        "                float2 qc = (sgl > k && sgl < M) ? A[jidx(sgl, c, M)] : float2(0.0f, 0.0f);\n"
        "                float dr = simd_sum(fma(u_v.x, qc.x, u_v.y * qc.y));\n"
        "                float di = simd_sum(fma(u_v.x, qc.y, -u_v.y * qc.x));\n"
        "                float2 tdot = cmul(tau_k, float2(dr, di));\n"
        "                if (sgl > k && sgl < M) A[jidx(sgl, c, M)] = qc - cmul(u_v, tdot);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Stage 3: Implicit Wilkinson-Shifted Real Symmetric Tridiagonal QL (0 barriers!).\n"
        "    uint tot_it = 0u;\n"
        "    const uint max_it = 40u;\n"
        "    if (valid_b) {\n"
        "        for (uint l = 0u; l < M; l++) {\n"
        "            uint it = 0u;\n"
        "            for (; it < max_it; it++) {\n"
        "                uint m = l;\n"
        "                for (; m + 1u < M; m++) {\n"
        "                    float dm = simd_shuffle(my_d, m);\n"
        "                    float dm1 = simd_shuffle(my_d, m + 1u);\n"
        "                    float em = simd_shuffle(my_e, m);\n"
        "                    if (fabs(em) <= 1.1920929e-7f * (fabs(dm) + fabs(dm1))) break;\n"
        "                }\n"
        "                if (m == l) break;\n"
        "                tot_it++;\n"
        "                float dl = simd_shuffle(my_d, l);\n"
        "                float dl1 = simd_shuffle(my_d, l + 1u);\n"
        "                float el = simd_shuffle(my_e, l);\n"
        "                float dm = simd_shuffle(my_d, m);\n"
        "                float g = (dl1 - dl) / (2.0f * el);\n"
        "                float ag = fabs(g);\n"
        "                float r = (ag > 1.0e10f) ? ag : precise::sqrt(fma(g, g, 1.0f));\n"
        "                float denom = g + ((g >= 0.0f) ? r : -r);\n"
        "                g = dm - dl + el / denom;\n"
        "                float s_v = 1.0f, c_v = 1.0f, p_v = 0.0f;\n"
        "                bool broke = false;\n"
        "                for (int ii = int(m) - 1; ii >= int(l); ii--) {\n"
        "                    uint i = uint(ii);\n"
        "                    float ei = simd_shuffle(my_e, i);\n"
        "                    float di = simd_shuffle(my_d, i);\n"
        "                    float di1 = simd_shuffle(my_d, i + 1u);\n"
        "                    float f = s_v * ei;\n"
        "                    float b = c_v * ei;\n"
        "                    float af = fabs(f), ag2 = fabs(g);\n"
        "                    if (af == 0.0f && ag2 == 0.0f) {\n"
        "                        if (sgl == i + 1u) my_d = di1 - p_v;\n"
        "                        if (sgl == m) my_e = 0.0f;\n"
        "                        broke = true;\n"
        "                        break;\n"
        "                    }\n"
        "                    if (af >= ag2) {\n"
        "                        c_v = g / f;\n"
        "                        r = precise::sqrt(fma(c_v, c_v, 1.0f));\n"
        "                        if (sgl == i + 1u) my_e = f * r;\n"
        "                        s_v = 1.0f / r;\n"
        "                        c_v *= s_v;\n"
        "                    } else {\n"
        "                        s_v = f / g;\n"
        "                        r = precise::sqrt(fma(s_v, s_v, 1.0f));\n"
        "                        if (sgl == i + 1u) my_e = g * r;\n"
        "                        c_v = 1.0f / r;\n"
        "                        s_v *= c_v;\n"
        "                    }\n"
        "                    g = di1 - p_v;\n"
        "                    r = fma(di - g, s_v, 2.0f * c_v * b);\n"
        "                    p_v = s_v * r;\n"
        "                    if (sgl == i + 1u) my_d = g + p_v;\n"
        "                    g = fma(c_v, r, -b);\n"
        "                    if (sgl < M) {\n"
        "                        uint ip = jidx(sgl, i, M), iq = jidx(sgl, i + 1u, M);\n"
        "                        float2 qi = A[ip], qi1 = A[iq];\n"
        "                        A[iq] = s_v * qi + c_v * qi1;\n"
        "                        A[ip] = c_v * qi - s_v * qi1;\n"
        "                    }\n"
        "                }\n"
        "                if (!broke) {\n"
        "                    if (sgl == l) { my_d = dl - p_v; my_e = g; }\n"
        "                    if (sgl == m) my_e = 0.0f;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (valid_b) {\n"
        "        if (sgl == 0u) {\n"
        "            uint sw_u = max(1u, (tot_it + M - 1u) / M);\n"
        "            atomic_fetch_max_explicit(sw_out, sw_u, memory_order_relaxed);\n"
        "        }\n"
        "        if (sgl < M && !isfinite(my_d)) record_err(err_buf, 1u);\n"
        "        uint rank = 0u;\n"
        "        for (uint k = 0u; k < M; k++) {\n"
        "            float ek = simd_shuffle(my_d, k);\n"
        "            if (sgl < M && (ek < my_d || (ek == my_d && k < sgl))) rank++;\n"
        "        }\n"
        "        if (sgl < M) {\n"
        "            if (P.has_eig != 0u) eig_out[ulong(P.b_start + bi) * ulong(M) + ulong(rank)] = my_d;\n"
        "            if (rank < P.n_q_rows) {\n"
        "                ulong qb = ulong(bi) * ulong(P.n_q_rows) * ulong(M) + ulong(rank) * ulong(M);\n"
        "                for (uint row = 0u; row < M; row++) {\n"
        "                    float2 u = A[jidx(row, sgl, M)];\n"
        "                    Q_out[qb + ulong(row)] = float2(u.x, -u.y);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Step 2b (MUSIC, 32 < M <= 64): 1 TG (64 threads) per bin, A in 32 KiB TG SRAM (0 B static TG),\n"
        "// bank-conflict-free cyclic indexing, zero ord[] spill, U in L2-resident private scratch.\n"
        "kernel void rf_doa_jacobi_64_f32(\n"
        "    device float2 *R [[buffer(0)]],\n"
        "    device float2 *U_buf [[buffer(1)]],\n"
        "    device float2 *Q_out [[buffer(2)]],\n"
        "    device float *eig_out [[buffer(3)]],\n"
        "    device atomic_uint *sw_out [[buffer(4)]],\n"
        "    device atomic_uint *err_buf [[buffer(5)]],\n"
        "    constant DoaP &P [[buffer(6)]],\n"
        "    threadgroup float2 *A [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tgid >= P.b_count) return;\n"
        "    const uint M = P.n_rx;\n"
        "    const uint P_even = (M + 1u) & ~1u;\n"
        "    const uint nm1 = P_even - 1u;\n"
        "    const uint half_p = P_even >> 1u;\n"
        "    const uint stride = M * M;\n"
        "    const ulong rb = ulong(tgid) * ulong(stride);\n"
        "    device float2 *U = U_buf + rb;\n"
        "    device float2 *rot_ca = R + rb;\n"
        "    device float2 *rot_sc = R + rb + 32u;\n"
        "    device float2 *rot_flag = R + rb + 64u;\n"
        "    for (uint idx = tid; idx < stride; idx += 64u) {\n"
        "        uint r = idx / M, c = idx - r * M;\n"
        "        A[jidx(r, c, M)] = R[rb + ulong(idx)];\n"
        "        U[idx] = (r == c) ? float2(1.0f, 0.0f) : float2(0.0f, 0.0f);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    float sc = 0.0f;\n"
        "    for (uint i = 0u; i < M; i++) sc = max(sc, fabs(A[jidx(i, i, M)].x));\n"
        "    const float tol = RF_JACOBI_TOL * max(sc, 1.0f);\n"
        "    uint sw = 0u;\n"
        "    for (; sw < P.max_sweeps; sw++) {\n"
        "        bool sweep_rot = false;\n"
        "        for (uint stg = 0u; stg < nm1; stg++) {\n"
        "            bool my_act = false;\n"
        "            if (tid < half_p) {\n"
        "                uint p = rr_idx(tid, stg, nm1);\n"
        "                uint q = rr_idx(nm1 - tid, stg, nm1);\n"
        "                if (p > q) { uint t = p; p = q; q = t; }\n"
        "                float c_v = 1.0f, scr = 0.0f, sci = 0.0f, act = 0.0f;\n"
        "                if (p < M && q < M) {\n"
        "                    float2 apq = A[jidx(p, q, M)];\n"
        "                    float r2 = fma(apq.x, apq.x, apq.y * apq.y);\n"
        "                    if (!isfinite(r2)) record_err(err_buf, 1u);\n"
        "                    else if (r2 > tol * tol) {\n"
        "                        float r = precise::sqrt(r2);\n"
        "                        float app = A[jidx(p, p, M)].x, aqq = A[jidx(q, q, M)].x;\n"
        "                        float tau = (aqq - app) / (2.0f * r);\n"
        "                        float t = (tau >= 0.0f)\n"
        "                                      ? (1.0f / (tau + precise::sqrt(fma(tau, tau, 1.0f))))\n"
        "                                      : (-1.0f / (-tau + precise::sqrt(fma(tau, tau, 1.0f))));\n"
        "                        c_v = 1.0f / precise::sqrt(fma(t, t, 1.0f));\n"
        "                        float s = t * c_v;\n"
        "                        float inv_r = 1.0f / r;\n"
        "                        scr = s * (apq.x * inv_r);\n"
        "                        sci = s * (apq.y * inv_r);\n"
        "                        act = 1.0f;\n"
        "                        my_act = true;\n"
        "                    }\n"
        "                }\n"
        "                rot_ca[tid] = float2(c_v, act);\n"
        "                rot_sc[tid] = float2(scr, sci);\n"
        "            }\n"
        "            if (tid < 32u) {\n"
        "                bool any_r = simd_any(my_act);\n"
        "                if (tid == 0u) rot_flag[0] = float2(any_r ? 1.0f : 0.0f, 0.0f);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            if (rot_flag[0].x != 0.0f) {\n"
        "                sweep_rot = true;\n"
        "                if (tid < M) {\n"
        "                    for (uint j = 0u; j < half_p; j++) {\n"
        "                        float2 ca = rot_ca[j];\n"
        "                        if (ca.y == 0.0f) continue;\n"
        "                        uint p = rr_idx(j, stg, nm1), q = rr_idx(nm1 - j, stg, nm1);\n"
        "                        if (p > q) { uint t = p; p = q; q = t; }\n"
        "                        float c_v = ca.x;\n"
        "                        float2 sc_v = rot_sc[j];\n"
        "                        uint ip = jidx(tid, p, M), iq = jidx(tid, q, M);\n"
        "                        float2 ap = A[ip], aq = A[iq];\n"
        "                        A[ip] = float2(c_v * ap.x - (sc_v.x * aq.x + sc_v.y * aq.y),\n"
        "                                       c_v * ap.y - (sc_v.x * aq.y - sc_v.y * aq.x));\n"
        "                        A[iq] = float2((sc_v.x * ap.x - sc_v.y * ap.y) + c_v * aq.x,\n"
        "                                       (sc_v.x * ap.y + sc_v.y * ap.x) + c_v * aq.y);\n"
        "                        float2 up = U[tid * M + p], uq = U[tid * M + q];\n"
        "                        U[tid * M + p] = float2(c_v * up.x - (sc_v.x * uq.x + sc_v.y * uq.y),\n"
        "                                                c_v * up.y - (sc_v.x * uq.y - sc_v.y * uq.x));\n"
        "                        U[tid * M + q] = float2((sc_v.x * up.x - sc_v.y * up.y) + c_v * uq.x,\n"
        "                                                (sc_v.x * up.y + sc_v.y * up.x) + c_v * uq.y);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tid < M) {\n"
        "                    for (uint j = 0u; j < half_p; j++) {\n"
        "                        float2 ca = rot_ca[j];\n"
        "                        if (ca.y == 0.0f) continue;\n"
        "                        uint p = rr_idx(j, stg, nm1), q = rr_idx(nm1 - j, stg, nm1);\n"
        "                        if (p > q) { uint t = p; p = q; q = t; }\n"
        "                        float c_v = ca.x;\n"
        "                        float2 sc_v = rot_sc[j];\n"
        "                        uint ip = jidx(p, tid, M), iq = jidx(q, tid, M);\n"
        "                        float2 ap = A[ip], aq = A[iq];\n"
        "                        A[ip] = float2(c_v * ap.x - (sc_v.x * aq.x - sc_v.y * aq.y),\n"
        "                                       c_v * ap.y - (sc_v.x * aq.y + sc_v.y * aq.x));\n"
        "                        A[iq] = float2((sc_v.x * ap.x + sc_v.y * ap.y) + c_v * aq.x,\n"
        "                                       (sc_v.x * ap.y - sc_v.y * ap.x) + c_v * aq.y);\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (tid < half_p && rot_ca[tid].y != 0.0f) {\n"
        "                    uint p = rr_idx(tid, stg, nm1), q = rr_idx(nm1 - tid, stg, nm1);\n"
        "                    if (p > q) { uint t = p; p = q; q = t; }\n"
        "                    A[jidx(p, q, M)] = float2(0.0f, 0.0f); A[jidx(q, p, M)] = float2(0.0f, 0.0f);\n"
        "                    A[jidx(p, p, M)].y = 0.0f; A[jidx(q, q, M)].y = 0.0f;\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (!sweep_rot) break;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint sw_u = sw + (sw < P.max_sweeps ? 1u : 0u);\n"
        "        atomic_fetch_max_explicit(sw_out, sw_u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid < M) {\n"
        "        float my_ev = A[jidx(tid, tid, M)].x;\n"
        "        if (!isfinite(my_ev)) record_err(err_buf, 1u);\n"
        "        uint rank = 0u;\n"
        "        for (uint k = 0u; k < M; k++) {\n"
        "            float ek = A[jidx(k, k, M)].x;\n"
        "            if (ek < my_ev || (ek == my_ev && k < tid)) rank++;\n"
        "        }\n"
        "        if (P.has_eig != 0u) eig_out[ulong(P.b_start + tgid) * ulong(M) + ulong(rank)] = my_ev;\n"
        "        if (rank < P.n_q_rows) {\n"
        "            ulong qb = ulong(tgid) * ulong(P.n_q_rows) * ulong(M) + ulong(rank) * ulong(M);\n"
        "            for (uint row = 0u; row < M; row++) {\n"
        "                float2 u = U[row * M + tid];\n"
        "                Q_out[qb + ulong(row)] = float2(u.x, -u.y);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Step 3a (MVDR & MUSIC unified): Fused simdgroup_float8x8 Spectrum P[b, g] = 1 / ||Q * a_g||_2^2.\n"
        "// Zero intermediate Y materialization! Each TG processes 32 grid points for 1 bin.\n"
        "kernel void rf_doa_spec_mma_f32(\n"
        "    device const float2 *Q_mat [[buffer(0)]],\n"
        "    device const float *steering [[buffer(1)]],\n"
        "    device float *spec_out [[buffer(2)]],\n"
        "    device atomic_uint *err_buf [[buffer(3)]],\n"
        "    constant DoaP &P [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sgid [[simdgroup_index_in_threadgroup]]) {\n"
        "    const uint bi = tgid.y;\n"
        "    if (bi >= P.b_count) return;\n"
        "    const uint b = P.b_start + bi;\n"
        "    const uint g0 = tgid.x * 32u;\n"
        "    const uint M = P.n_rx, G = P.n_grid, R_rows = P.n_q_rows;\n"
        "    const ulong qb = ulong(bi) * ulong(R_rows) * ulong(M);\n"
        "    const ulong sb = P.per_bin_st ? (ulong(b) * ulong(G) * ulong(M)) : 0ul;\n"
        "    threadgroup float tg_buf[2048];\n"
        "    threadgroup float *tg_qr = tg_buf;\n"
        "    threadgroup float *tg_qi = tg_buf + 512u;\n"
        "    threadgroup float *tg_ar = tg_buf + 1024u;\n"
        "    threadgroup float *tg_ai = tg_buf + 1536u;\n"
        "    threadgroup float *tg_yr = tg_buf;\n"
        "    threadgroup float *tg_yi = tg_buf + 1024u;\n"
        "    threadgroup float tg_norm2[32];\n"
        "    if (tid < 32u) tg_norm2[tid] = 0.0f;\n"
        "    const uint sg_r = (sgid >> 1u) * 16u;\n"
        "    const uint sg_c = (sgid & 1u) * 16u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint r0 = 0u; r0 < R_rows; r0 += 32u) {\n"
        "        simdgroup_float8x8 yr00 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "        simdgroup_float8x8 yr01 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "        simdgroup_float8x8 yr10 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "        simdgroup_float8x8 yr11 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "        simdgroup_float8x8 yi00 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "        simdgroup_float8x8 yi01 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "        simdgroup_float8x8 yi10 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "        simdgroup_float8x8 yi11 = make_filled_simdgroup_matrix<float,8,8>(0.0f);\n"
        "        for (uint k0 = 0u; k0 < M; k0 += 16u) {\n"
        "            for (uint idx = tid; idx < 512u; idx += 128u) {\n"
        "                uint lr = idx >> 4u, lc = idx & 15u;\n"
        "                float2 qv = float2(0.0f, 0.0f);\n"
        "                if (r0 + lr < R_rows && k0 + lc < M) {\n"
        "                    qv = Q_mat[qb + ulong((r0 + lr) * M + (k0 + lc))];\n"
        "                }\n"
        "                tg_qr[idx] = qv.x;\n"
        "                tg_qi[idx] = qv.y;\n"
        "                // A[kk, gc] = steering[g0 + gc, k0 + kk]\n"
        "                uint kk = idx >> 5u, gc = idx & 31u;\n"
        "                float2 av = float2(0.0f, 0.0f);\n"
        "                if (g0 + gc < G && k0 + kk < M) {\n"
        "                    av = ld_c32(steering, sb + ulong(g0 + gc) * ulong(M) + ulong(k0 + kk));\n"
        "                    if (r0 == 0u && (!isfinite(av.x) || !isfinite(av.y))) record_err(err_buf, 1u);\n"
        "                }\n"
        "                tg_ar[idx] = av.x;\n"
        "                tg_ai[idx] = av.y;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "                simdgroup_float8x8 qr0, qr1, qi0, qi1, ar0, ar1, ai0, ai1;\n"
        "                simdgroup_load(qr0, tg_qr + (sg_r + 0u) * 16u + kk, 16u);\n"
        "                simdgroup_load(qr1, tg_qr + (sg_r + 8u) * 16u + kk, 16u);\n"
        "                simdgroup_load(qi0, tg_qi + (sg_r + 0u) * 16u + kk, 16u);\n"
        "                simdgroup_load(qi1, tg_qi + (sg_r + 8u) * 16u + kk, 16u);\n"
        "                simdgroup_load(ar0, tg_ar + kk * 32u + (sg_c + 0u), 32u);\n"
        "                simdgroup_load(ar1, tg_ar + kk * 32u + (sg_c + 8u), 32u);\n"
        "                simdgroup_load(ai0, tg_ai + kk * 32u + (sg_c + 0u), 32u);\n"
        "                simdgroup_load(ai1, tg_ai + kk * 32u + (sg_c + 8u), 32u);\n"
        "                simdgroup_multiply_accumulate(yr00, qr0, ar0, yr00);\n"
        "                simdgroup_multiply_accumulate(yr01, qr0, ar1, yr01);\n"
        "                simdgroup_multiply_accumulate(yr10, qr1, ar0, yr10);\n"
        "                simdgroup_multiply_accumulate(yr11, qr1, ar1, yr11);\n"
        "                simdgroup_multiply_accumulate(yi00, qr0, ai0, yi00);\n"
        "                simdgroup_multiply_accumulate(yi01, qr0, ai1, yi01);\n"
        "                simdgroup_multiply_accumulate(yi10, qr1, ai0, yi10);\n"
        "                simdgroup_multiply_accumulate(yi11, qr1, ai1, yi11);\n"
        "                simdgroup_multiply_accumulate(yi00, qi0, ar0, yi00);\n"
        "                simdgroup_multiply_accumulate(yi01, qi0, ar1, yi01);\n"
        "                simdgroup_multiply_accumulate(yi10, qi1, ar0, yi10);\n"
        "                simdgroup_multiply_accumulate(yi11, qi1, ar1, yi11);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint idx = tid; idx < 512u; idx += 128u) tg_ai[idx] = -tg_ai[idx];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
        "                simdgroup_float8x8 qi0, qi1, nai0, nai1;\n"
        "                simdgroup_load(qi0, tg_qi + (sg_r + 0u) * 16u + kk, 16u);\n"
        "                simdgroup_load(qi1, tg_qi + (sg_r + 8u) * 16u + kk, 16u);\n"
        "                simdgroup_load(nai0, tg_ai + kk * 32u + (sg_c + 0u), 32u);\n"
        "                simdgroup_load(nai1, tg_ai + kk * 32u + (sg_c + 8u), 32u);\n"
        "                simdgroup_multiply_accumulate(yr00, qi0, nai0, yr00);\n"
        "                simdgroup_multiply_accumulate(yr01, qi0, nai1, yr01);\n"
        "                simdgroup_multiply_accumulate(yr10, qi1, nai0, yr10);\n"
        "                simdgroup_multiply_accumulate(yr11, qi1, nai1, yr11);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        simdgroup_store(yr00, tg_yr + (sg_r + 0u) * 32u + (sg_c + 0u), 32u);\n"
        "        simdgroup_store(yr01, tg_yr + (sg_r + 0u) * 32u + (sg_c + 8u), 32u);\n"
        "        simdgroup_store(yr10, tg_yr + (sg_r + 8u) * 32u + (sg_c + 0u), 32u);\n"
        "        simdgroup_store(yr11, tg_yr + (sg_r + 8u) * 32u + (sg_c + 8u), 32u);\n"
        "        simdgroup_store(yi00, tg_yi + (sg_r + 0u) * 32u + (sg_c + 0u), 32u);\n"
        "        simdgroup_store(yi01, tg_yi + (sg_r + 0u) * 32u + (sg_c + 8u), 32u);\n"
        "        simdgroup_store(yi10, tg_yi + (sg_r + 8u) * 32u + (sg_c + 0u), 32u);\n"
        "        simdgroup_store(yi11, tg_yi + (sg_r + 8u) * 32u + (sg_c + 8u), 32u);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < 32u) {\n"
        "            const uint lim = min(32u, R_rows - r0);\n"
        "            float acc = tg_norm2[tid];\n"
        "            for (uint lr = 0u; lr < lim; lr++) {\n"
        "                float xr = tg_yr[lr * 32u + tid];\n"
        "                float xi = tg_yi[lr * 32u + tid];\n"
        "                acc = fma(xr, xr, fma(xi, xi, acc));\n"
        "            }\n"
        "            tg_norm2[tid] = acc;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < 32u && g0 + tid < G) {\n"
        "        float n2 = tg_norm2[tid];\n"
        "        if (!isfinite(n2)) record_err(err_buf, 1u);\n"
        "        float denom = max(n2, P.floor_eps);\n"
        "        float pv = 1.0f / denom;\n"
        "        if (!isfinite(pv)) record_err(err_buf, 1u);\n"
        "        spec_out[ulong(b) * ulong(G) + ulong(g0 + tid)] =\n"
        "            (P.out_db != 0u) ? (10.0f * precise::log10(max(pv, P.floor_eps))) : pv;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Step 3b (MVDR with adaptive weights): uses R_inv staged in TG SRAM.\n"
        "kernel void rf_doa_mvdr_weights_f32(\n"
        "    device const float2 *R_inv [[buffer(0)]],\n"
        "    device const float *steering [[buffer(1)]],\n"
        "    device float *spec_out [[buffer(2)]],\n"
        "    device float *w_out [[buffer(3)]],\n"
        "    device atomic_uint *err_buf [[buffer(4)]],\n"
        "    constant DoaP &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm_rinv [[threadgroup(0)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    const uint bi = tgid.y;\n"
        "    if (bi >= P.b_count) return;\n"
        "    const uint b = P.b_start + bi;\n"
        "    const uint M = P.n_rx, G = P.n_grid;\n"
        "    const uint mm = M * M;\n"
        "    const ulong rb = ulong(bi) * ulong(mm);\n"
        "    for (uint idx = tid; idx < mm; idx += 64u) sm_rinv[idx] = R_inv[rb + ulong(idx)];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint g = tgid.x * 64u + tid;\n"
        "    if (g >= G) return;\n"
        "    const ulong sb = (P.per_bin_st ? (ulong(b) * ulong(G)) : 0ul) * ulong(M) + ulong(g) * ulong(M);\n"
        "    float2 ag[64];\n"
        "    for (uint j = 0u; j < M; j++) {\n"
        "        float2 v = ld_c32(steering, sb + ulong(j));\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) record_err(err_buf, 1u);\n"
        "        ag[j] = v;\n"
        "    }\n"
        "    float2 zg[64];\n"
        "    float denom = 0.0f;\n"
        "    for (uint i = 0u; i < M; i++) {\n"
        "        float2 s = float2(0.0f, 0.0f);\n"
        "        for (uint j = 0u; j < M; j++) {\n"
        "            s += cmul(sm_rinv[i * M + j], ag[j]);\n"
        "        }\n"
        "        zg[i] = s;\n"
        "        denom = fma(ag[i].x, s.x, fma(ag[i].y, s.y, denom));\n"
        "    }\n"
        "    if (!isfinite(denom)) record_err(err_buf, 1u);\n"
        "    float safe_d = max(denom, P.floor_eps);\n"
        "    float pv = 1.0f / safe_d;\n"
        "    if (!isfinite(pv)) record_err(err_buf, 1u);\n"
        "    spec_out[ulong(b) * ulong(G) + ulong(g)] =\n"
        "        (P.out_db != 0u) ? (10.0f * precise::log10(max(pv, P.floor_eps))) : pv;\n"
        "    const ulong wb = (ulong(b) * ulong(G) + ulong(g)) * ulong(M);\n"
        "    for (uint i = 0u; i < M; i++) {\n"
        "        float2 wv = zg[i] * pv;\n"
        "        if (!isfinite(wv.x) || !isfinite(wv.y)) record_err(err_buf, 1u);\n"
        "        st_c32(w_out, wb + ulong(i), wv);\n"
        "    }\n"
        "}\n";
}

static NSString *rf_metal_source(void)
{
    return [NSString stringWithFormat:@"%@%@%@%@", rf_metal_source_part1(),
                                      rf_metal_source_part2(),
                                      rf_metal_source_part3(),
                                      rf_metal_source_part4()];
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary, Precomputed Twiddles, & ARC Cache Cleanup
// ---------------------------------------------------------------------------

typedef struct rf_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> ro_dummy;
    id<MTLBuffer> tw_buf; // 16384 float2 twiddles exp(-i 2*pi*k / 16384)
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> zero_f32;
    id<MTLComputePipelineState> check_finite;
    id<MTLComputePipelineState> finalize_summary;
    // Pillar 1
    id<MTLComputePipelineState> ref_fft_tg;
    id<MTLComputePipelineState> pc_tg;
    id<MTLComputePipelineState> pc_load_g;
    id<MTLComputePipelineState> fft_stage_g;
    id<MTLComputePipelineState> ref_conj_g;
    id<MTLComputePipelineState> pc_mul_ref_g;
    id<MTLComputePipelineState> pc_store_g;
    id<MTLComputePipelineState> rd_coh_sum;
    id<MTLComputePipelineState> rd_copy_win;
    id<MTLComputePipelineState> rd_dop_sg;
    id<MTLComputePipelineState> rd_dop_tg;
    // Pillar 2
    id<MTLComputePipelineState> cfar_tile;
    id<MTLComputePipelineState> cfar_gen;
    id<MTLComputePipelineState> cfar_wr_cnt;
    id<MTLComputePipelineState> cfar_scan_blk;
    id<MTLComputePipelineState> cfar_scan_add;
    id<MTLComputePipelineState> cfar_cnt_rows;
    id<MTLComputePipelineState> cfar_emit_rows;
    // Pillar 3
    id<MTLComputePipelineState> das_real;
    id<MTLComputePipelineState> das_cplx;
    id<MTLComputePipelineState> bf_freq_mma;
    id<MTLComputePipelineState> bf_freq_gen;
    // Pillar 4
    id<MTLComputePipelineState> doa_cov_gen;
    id<MTLComputePipelineState> doa_cov_mma;
    id<MTLComputePipelineState> doa_cov_post;
    id<MTLComputePipelineState> doa_chol_inv;
    id<MTLComputePipelineState> doa_herm_qr;
    id<MTLComputePipelineState> doa_jac_sg32;
    id<MTLComputePipelineState> doa_jac_64;
    id<MTLComputePipelineState> doa_spec_mma;
    id<MTLComputePipelineState> doa_mvdr_w;
    struct rf_gpu_cache *next;
} rf_gpu_cache;

static pthread_mutex_t g_rf_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static rf_gpu_cache *g_rf_cache_head = NULL;

static void clear_rf_cache(rf_gpu_cache *c)
{
    if (c == NULL) return;
    c->dev = nil;
    c->lib = nil;
    c->ro_dummy = nil;
    c->tw_buf = nil;
    c->zero_u32 = nil;
    c->zero_f32 = nil;
    c->check_finite = nil;
    c->finalize_summary = nil;
    c->ref_fft_tg = nil;
    c->pc_tg = nil;
    c->pc_load_g = nil;
    c->fft_stage_g = nil;
    c->ref_conj_g = nil;
    c->pc_mul_ref_g = nil;
    c->pc_store_g = nil;
    c->rd_coh_sum = nil;
    c->rd_copy_win = nil;
    c->rd_dop_sg = nil;
    c->rd_dop_tg = nil;
    c->cfar_tile = nil;
    c->cfar_gen = nil;
    c->cfar_wr_cnt = nil;
    c->cfar_scan_blk = nil;
    c->cfar_scan_add = nil;
    c->cfar_cnt_rows = nil;
    c->cfar_emit_rows = nil;
    c->das_real = nil;
    c->das_cplx = nil;
    c->bf_freq_mma = nil;
    c->bf_freq_gen = nil;
    c->doa_cov_gen = nil;
    c->doa_cov_mma = nil;
    c->doa_cov_post = nil;
    c->doa_chol_inv = nil;
    c->doa_herm_qr = nil;
    c->doa_jac_sg32 = nil;
    c->doa_jac_64 = nil;
    c->doa_spec_mma = nil;
    c->doa_mvdr_w = nil;
}

static __attribute__((destructor)) void rf_gpu_cache_teardown(void)
{
    @autoreleasepool {
        pthread_mutex_lock(&g_rf_cache_lock);
        rf_gpu_cache *cur = g_rf_cache_head;
        g_rf_cache_head = NULL;
        while (cur != NULL) {
            rf_gpu_cache *nxt = cur->next;
            clear_rf_cache(cur);
            free(cur);
            cur = nxt;
        }
        pthread_mutex_unlock(&g_rf_cache_lock);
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

static rf_gpu_cache *get_rf_gpu_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_rf_cache_lock);
    for (rf_gpu_cache *c = g_rf_cache_head; c != NULL; c = c->next) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_rf_cache_lock);
            return c;
        }
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:rf_metal_source()
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String
                                : "unknown");
        }
        pthread_mutex_unlock(&g_rf_cache_lock);
        return NULL;
    }
    rf_gpu_cache *n = (rf_gpu_cache *)calloc(1u, sizeof(rf_gpu_cache));
    if (n == NULL) {
        set_msg(msg, msz, "out of memory allocating rf GPU cache");
        pthread_mutex_unlock(&g_rf_cache_lock);
        return NULL;
    }
    n->dev = dev;
    n->lib = lib;
    n->ro_dummy = [dev newBufferWithLength:256u
                                   options:MTLResourceStorageModeShared];
    if (n->ro_dummy != nil) memset(n->ro_dummy.contents, 0, 256u);
    n->tw_buf = [dev newBufferWithLength:(size_t)BM_RF_MAX_FFT * 8u
                                 options:MTLResourceStorageModeShared];
    if (n->tw_buf != nil) {
        float *tw = (float *)n->tw_buf.contents;
        const double step = -RF_TWO_PI / (double)BM_RF_MAX_FFT;
        for (uint32_t k = 0u; k < BM_RF_MAX_FFT; k++) {
            const double ang = step * (double)k;
            tw[2u * k] = (float)cos(ang);
            tw[2u * k + 1u] = (float)sin(ang);
        }
    }

    n->zero_u32 = make_pso(dev, lib, @"rf_zero_u32", msg, msz);
    n->zero_f32 = make_pso(dev, lib, @"rf_zero_f32", msg, msz);
    n->check_finite = make_pso(dev, lib, @"rf_check_finite_f32", msg, msz);
    n->finalize_summary =
        make_pso(dev, lib, @"rf_finalize_summary_f32", msg, msz);
    n->ref_fft_tg = make_pso(dev, lib, @"rf_ref_fft_conj_tg_f32", msg, msz);
    n->pc_tg = make_pso(dev, lib, @"rf_pc_tg_f32", msg, msz);
    n->pc_load_g = make_pso(dev, lib, @"rf_pc_load_global_f32", msg, msz);
    n->fft_stage_g = make_pso(dev, lib, @"rf_fft_stage_global_f32", msg, msz);
    n->ref_conj_g =
        make_pso(dev, lib, @"rf_ref_conj_scale_global_f32", msg, msz);
    n->pc_mul_ref_g = make_pso(dev, lib, @"rf_pc_mul_ref_global_f32", msg, msz);
    n->pc_store_g = make_pso(dev, lib, @"rf_pc_store_global_f32", msg, msz);
    n->rd_coh_sum = make_pso(dev, lib, @"rf_rd_coherent_sum_rx_f32", msg, msz);
    n->rd_copy_win = make_pso(dev, lib, @"rf_rd_copy_win_f32", msg, msz);
    n->rd_dop_sg = make_pso(dev, lib, @"rf_rd_doppler_sg_f32", msg, msz);
    n->rd_dop_tg = make_pso(dev, lib, @"rf_rd_doppler_tg_f32", msg, msz);
    n->cfar_tile = make_pso(dev, lib, @"rf_cfar2d_tile_f32", msg, msz);
    n->cfar_gen = make_pso(dev, lib, @"rf_cfar2d_gen_f32", msg, msz);
    n->cfar_wr_cnt = make_pso(dev, lib, @"rf_cfar_write_count_u32", msg, msz);
    n->cfar_scan_blk = make_pso(dev, lib, @"rf_cfar_scan_block_u32", msg, msz);
    n->cfar_scan_add = make_pso(dev, lib, @"rf_cfar_scan_add_u32", msg, msz);
    n->cfar_cnt_rows =
        make_pso(dev, lib, @"rf_cfar_compact_rows_f32", msg, msz);
    n->cfar_emit_rows = make_pso(dev, lib, @"rf_cfar_emit_rows_f32", msg, msz);
    n->das_real = make_pso(dev, lib, @"rf_das_real_f32", msg, msz);
    n->das_cplx = make_pso(dev, lib, @"rf_das_cplx_f32", msg, msz);
    n->bf_freq_mma = make_pso(dev, lib, @"rf_bf_freq_mma_f32", msg, msz);
    n->bf_freq_gen = make_pso(dev, lib, @"rf_bf_freq_gen_f32", msg, msz);
    n->doa_cov_gen = make_pso(dev, lib, @"rf_doa_cov_gen_f32", msg, msz);
    n->doa_cov_mma = make_pso(dev, lib, @"rf_doa_cov_mma_f32", msg, msz);
    n->doa_cov_post = make_pso(dev, lib, @"rf_doa_cov_post_f32", msg, msz);
    n->doa_chol_inv = make_pso(dev, lib, @"rf_doa_chol_inv_f32", msg, msz);
    n->doa_herm_qr = make_pso(dev, lib, @"rf_doa_herm_qr_sg32_f32", msg, msz);
    n->doa_jac_sg32 = make_pso(dev, lib, @"rf_doa_jacobi_sg32_f32", msg, msz);
    n->doa_jac_64 = make_pso(dev, lib, @"rf_doa_jacobi_64_f32", msg, msz);
    n->doa_spec_mma = make_pso(dev, lib, @"rf_doa_spec_mma_f32", msg, msz);
    n->doa_mvdr_w = make_pso(dev, lib, @"rf_doa_mvdr_weights_f32", msg, msz);

    const int ok =
        (n->ro_dummy != nil && n->tw_buf != nil && n->zero_u32 != nil &&
         n->zero_f32 != nil && n->check_finite != nil &&
         n->finalize_summary != nil && n->ref_fft_tg != nil &&
         n->pc_tg != nil && n->pc_load_g != nil && n->fft_stage_g != nil &&
         n->ref_conj_g != nil && n->pc_mul_ref_g != nil &&
         n->pc_store_g != nil && n->rd_coh_sum != nil &&
         n->rd_copy_win != nil && n->rd_dop_sg != nil && n->rd_dop_tg != nil &&
         n->cfar_tile != nil && n->cfar_gen != nil && n->cfar_wr_cnt != nil &&
         n->cfar_scan_blk != nil && n->cfar_scan_add != nil &&
         n->cfar_cnt_rows != nil && n->cfar_emit_rows != nil &&
         n->das_real != nil && n->das_cplx != nil && n->bf_freq_mma != nil &&
         n->bf_freq_gen != nil && n->doa_cov_gen != nil &&
         n->doa_cov_mma != nil && n->doa_cov_post != nil &&
         n->doa_chol_inv != nil && n->doa_herm_qr != nil &&
         n->doa_jac_sg32 != nil &&
         n->doa_jac_64 != nil && n->doa_spec_mma != nil &&
         n->doa_mvdr_w != nil);
    if (!ok) {
        clear_rf_cache(n);
        free(n);
        pthread_mutex_unlock(&g_rf_cache_lock);
        return NULL;
    }
    n->next = g_rf_cache_head;
    g_rf_cache_head = n;
    pthread_mutex_unlock(&g_rf_cache_lock);
    return n;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, TSan-Clean)
// ---------------------------------------------------------------------------

enum {
    RF_SC_PRIV_ERR = 0,     // uint32 err_flag[1]
    RF_SC_PRIV_CNT = 1,     // uint32 cnt[4]
    RF_SC_PRIV_SINK = 2,    // writable private sink for nil optional outputs
    RF_SC_PRIV_REF_SPEC = 3,// conj(FFT(ref)) / n_fft [n_fft float2]
    RF_SC_PRIV_WORK1 = 4,   // FFT ping / RD chunk / CFAR noise / DOA R_cov
    RF_SC_PRIV_WORK2 = 5,   // FFT pong / RD coh_sum / CFAR scan / DOA Q_mat
    RF_SC_PRIV_WORK3 = 6,   // CFAR row_cnt / DOA Jacobi U (M > 32)
    RF_SC_PRIV_WORK4 = 7,   // CFAR row_off / blk_sum
    RF_SC_PRIV_WORK5 = 8,   // CFAR blk_off
    RF_SC_PRIV_WORK6 = 9,   // CFAR blk2_sum / blk2_off
    RF_SC_PRIV_COUNT = 10
};

enum {
    RF_SC_SH_STAT = 0, // summary_out[4] sync readback
    RF_SC_SH_HET = 1,  // hetero GPU partial Range-Doppler / CFAR dets
    RF_SC_SH_COUNT = 2
};

@interface BmRfScratch : NSObject {
  @public
    id<MTLBuffer> _priv[RF_SC_PRIV_COUNT];
    id<MTLBuffer> _sh[RF_SC_SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmRfScratch
- (void)dealloc
{
    for (int i = 0; i < RF_SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < RF_SC_SH_COUNT; i++) _sh[i] = nil;
}
@end

static int ensure_priv(BmRfScratch *sc, id<MTLDevice> dev, int slot,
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

static int ensure_sh(BmRfScratch *sc, id<MTLDevice> dev, int slot, size_t bytes)
{
    const size_t need = bytes > 64u ? bytes : 64u;
    if (sc->_sh[slot] == nil || sc->_sh[slot].length < need) {
        sc->_sh[slot] =
            [dev newBufferWithLength:need options:MTLResourceStorageModeShared];
    }
    return sc->_sh[slot] != nil;
}

@interface BmRfScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmRfScratch *> *_slots;
}
- (BmRfScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmRfScratch *)sc;
@end

@implementation BmRfScratchPool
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
- (BmRfScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmRfScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmRfScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmRfScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmRfScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle & Shape-Key-Aware Adaptive Hetero Engine
// ---------------------------------------------------------------------------

enum {
    RF_OP_PC = 0,
    RF_OP_RD = 1,
    RF_OP_CFAR = 2,
    RF_OP_DAS = 3,
    RF_OP_BF_FREQ = 4,
    RF_OP_DOA = 5,
    RF_OP_COUNT = 6
};

typedef struct rf_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} rf_hetero_state;

struct bm_gpu_rf {
    bm_rf_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    rf_gpu_cache *cache;
    BmRfScratch *sync_scratch;
    BmRfScratchPool *encode_pool;
    // Cached host scratch for zero-malloc hot HETERO merges.
    float *het_rd_host;
    size_t het_rd_cap;
    bm_rf_cfar_det *het_dets_host;
    size_t het_dets_cap;
    float user_split_frac;
    rf_hetero_state hetero[RF_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_rf_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static rf_gpu_cache *lazy_cache_build(bm_gpu_rf *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    rf_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_rf_build_lock);
    if (c->cache == NULL) {
        rf_gpu_cache *built = get_rf_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    rf_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_rf_build_lock);
    return out;
}

static rf_gpu_cache *lazy_cache_get(const bm_gpu_rf *ctx_in)
{
    return lazy_cache_build((bm_gpu_rf *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_rf *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + RF_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_rf *eng, id<MTLCommandBuffer> cb,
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
    if (*slot <= 0.0 || cur > (*slot) * RF_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = RF_HETERO_RATE_WEIGHT * cur +
                (1.0 - RF_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > RF_HETERO_OH_CAP_NS) ns = RF_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_rf *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    rf_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < RF_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_rf *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    rf_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < RF_HETERO_MIN_FRAC) f = RF_HETERO_MIN_FRAC;
        if (f > RF_HETERO_MAX_FRAC) f = RF_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= RF_HETERO_HYSTERESIS) {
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
        if (d > 0.0 && d < (double)RF_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 20000ull;
}

static void hetero_record(bm_gpu_rf *eng, int op, uint64_t key, double gpu_work,
                          double cpu_work, uint64_t gpu_ns, uint64_t cpu_ns,
                          uint64_t launch_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    rf_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    if (used_wait_ts && gpu_ns > 0ull) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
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

static bm_rf_mode resolve_mode(bm_gpu_rf *eng, int any_priv, uint64_t work)
{
    if (eng->mode == BM_RF_CPU) return BM_RF_CPU;
    if (eng->mode == BM_RF_GPU) return BM_RF_GPU;
    if (eng->mode == BM_RF_HETERO) return BM_RF_HETERO;
    // BM_RF_AUTO: private buffers ALWAYS run on GPU (including minimal 1-item shapes!).
    if (any_priv) return BM_RF_GPU;
    if (work < RF_AUTO_GPU_MIN_WORK) return BM_RF_CPU;
    return BM_RF_GPU;
}

bm_status bm_gpu_rf_create(void *device, void *queue, bm_rf_mode mode,
                           bm_gpu_rf **out, char *message, size_t message_size)
{
    if (message != NULL && message_size > 0u) message[0] = '\0';
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_rf_create arguments");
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
        BmRfScratch *sync_sc = [[BmRfScratch alloc] init];
        BmRfScratchPool *pool = [[BmRfScratchPool alloc] init];
        if (ev == nil || sync_sc == nil || pool == nil) {
            set_msg(message, message_size,
                    "failed to allocate Metal shared event or scratch pool");
            return BM_ERR_METAL;
        }
        bm_gpu_rf *eng = (bm_gpu_rf *)calloc(1u, sizeof(bm_gpu_rf));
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
    if (mode != BM_RF_CPU && mode != BM_RF_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_rf_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_rf_free(bm_gpu_rf *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        free(ctx->het_rd_host);
        free(ctx->het_dets_host);
        ctx->het_rd_host = NULL;
        ctx->het_dets_host = NULL;
        ctx->het_rd_cap = 0u;
        ctx->het_dets_cap = 0u;
        ctx->sync_scratch = nil;
        ctx->encode_pool = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_rf_set_split(bm_gpu_rf *ctx, float gpu_frac)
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

// ---------------------------------------------------------------------------
// Internal Single-CB Encoding Helpers (Pre-Alloc & Exact TG-Fit Before Encode)
// ---------------------------------------------------------------------------

static void encode_zero_u32_in(id<MTLComputeCommandEncoder> enc,
                               rf_gpu_cache *c, id<MTLBuffer> buf,
                               uint32_t count)
{
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:buf offset:0u atIndex:0u];
    [enc setBytes:&count length:sizeof count atIndex:1u];
    uint32_t tg = count < 64u ? (count > 0u ? count : 1u) : 64u;
    [enc dispatchThreads:MTLSizeMake(count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static void encode_finalize_summary_in(id<MTLComputeCommandEncoder> enc,
                                       rf_gpu_cache *c, id<MTLBuffer> err_buf,
                                       id<MTLBuffer> cnt_buf,
                                       id<MTLBuffer> sum_buf, size_t sum_off,
                                       uint32_t count)
{
    gpu_rf_sum_p sp = {0u, count, 0u, 0u};
    [enc setComputePipelineState:c->finalize_summary];
    [enc setBuffer:err_buf offset:0u atIndex:0u];
    [enc setBuffer:cnt_buf offset:0u atIndex:1u];
    [enc setBuffer:sum_buf offset:sum_off atIndex:2u];
    [enc setBytes:&sp length:sizeof sp atIndex:3u];
    [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static uint32_t pc_tg_size_for_fft(uint32_t n_fft,
                                   id<MTLComputePipelineState> pso)
{
    uint32_t want = n_fft >> 2u;
    if (want < 32u) want = 32u;
    if (want > 1024u) want = 1024u;
    const uint32_t max_tg =
        pso != nil ? (uint32_t)pso.maxTotalThreadsPerThreadgroup : 256u;
    while (want > max_tg && want > 32u) want >>= 1u;
    return want;
}

static void encode_fft_global_in(id<MTLComputeCommandEncoder> enc,
                                 rf_gpu_cache *c, id<MTLBuffer> ping,
                                 id<MTLBuffer> pong, uint32_t batch_n,
                                 uint32_t n_fft, uint32_t inv,
                                 id<MTLBuffer> *result_buf)
{
    id<MTLBuffer> src = ping;
    id<MTLBuffer> dst = pong;
    uint32_t m = 1u;
    while ((m << 2u) <= n_fft) {
        gpu_rf_pc_p gp = {0u, batch_n, n_fft, n_fft, n_fft, n_fft,
                          0u, 0u,      m,     4u,    inv,   0u};
        [enc setComputePipelineState:c->fft_stage_g];
        [enc setBuffer:src offset:0u atIndex:0u];
        [enc setBuffer:dst offset:0u atIndex:1u];
        [enc setBuffer:c->tw_buf offset:0u atIndex:2u];
        [enc setBytes:&gp length:sizeof gp atIndex:3u];
        [enc dispatchThreads:MTLSizeMake(n_fft >> 2u, batch_n, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        id<MTLBuffer> t = src;
        src = dst;
        dst = t;
        m <<= 2u;
    }
    if (m < n_fft) {
        gpu_rf_pc_p gp = {0u, batch_n, n_fft, n_fft, n_fft, n_fft,
                          0u, 0u,      m,     2u,    inv,   0u};
        [enc setComputePipelineState:c->fft_stage_g];
        [enc setBuffer:src offset:0u atIndex:0u];
        [enc setBuffer:dst offset:0u atIndex:1u];
        [enc setBuffer:c->tw_buf offset:0u atIndex:2u];
        [enc setBytes:&gp length:sizeof gp atIndex:3u];
        [enc dispatchThreads:MTLSizeMake(n_fft >> 1u, batch_n, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        id<MTLBuffer> t = src;
        src = dst;
        dst = t;
    }
    *result_buf = src;
}

static void encode_ref_fft_in(id<MTLComputeCommandEncoder> enc, rf_gpu_cache *c,
                              BmRfScratch *sc, id<MTLBuffer> ref_buf,
                              size_t ref_off, uint32_t ref_len, uint32_t n_fft,
                              uint32_t ref_is_spec)
{
    if (n_fft <= 4096u) {
        const uint32_t tg = pc_tg_size_for_fft(n_fft, c->ref_fft_tg);
        gpu_rf_pc_p rp = {0u, 1u, ref_len, ref_len, n_fft, n_fft,
                          0u, ref_is_spec, 0u, 0u, 0u, 0u};
        [enc setComputePipelineState:c->ref_fft_tg];
        [enc setBuffer:ref_buf offset:ref_off atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_REF_SPEC] offset:0u atIndex:1u];
        [enc setBuffer:c->tw_buf offset:0u atIndex:2u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:3u];
        [enc setBytes:&rp length:sizeof rp atIndex:4u];
        [enc setThreadgroupMemoryLength:(size_t)n_fft * 8u atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    } else {
        gpu_rf_pc_p lp = {0u, 1u, ref_len, ref_len, n_fft, n_fft,
                          0u, ref_is_spec, 0u, 0u, 0u, 0u};
        [enc setComputePipelineState:c->pc_load_g];
        [enc setBuffer:ref_buf offset:ref_off atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:2u];
        [enc setBytes:&lp length:sizeof lp atIndex:3u];
        [enc dispatchThreads:MTLSizeMake(n_fft, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        id<MTLBuffer> res = sc->_priv[RF_SC_PRIV_WORK1];
        if (!ref_is_spec) {
            encode_fft_global_in(enc, c, sc->_priv[RF_SC_PRIV_WORK1],
                                 sc->_priv[RF_SC_PRIV_WORK2], 1u, n_fft, 0u,
                                 &res);
        }
        // Copy into REF_SPEC with conj + scale 1/n_fft via ref_conj_g + copy.
        [enc setComputePipelineState:c->ref_conj_g];
        [enc setBuffer:res offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:1u];
        [enc setBytes:&lp length:sizeof lp atIndex:2u];
        [enc dispatchThreads:MTLSizeMake(n_fft, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        // Copy res -> REF_SPEC using pc_store_g (out_len = n_fft).
        [enc setComputePipelineState:c->pc_store_g];
        [enc setBuffer:res offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_REF_SPEC] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:2u];
        [enc setBytes:&lp length:sizeof lp atIndex:3u];
        [enc dispatchThreads:MTLSizeMake(n_fft, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
}

static bm_status encode_pc_sc(bm_gpu_rf *eng, id<MTLCommandBuffer> cb,
                              BmRfScratch *sc, id<MTLBuffer> x_buf,
                              size_t x_off, id<MTLBuffer> ref_buf,
                              size_t ref_off, id<MTLBuffer> out_buf,
                              size_t out_off, id<MTLBuffer> sum_buf,
                              size_t sum_off,
                              const bm_rf_pulse_compress_params *params,
                              uint32_t b_start, uint32_t b_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    rf_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t need_n =
        params->n_samples > params->ref_len ? params->n_samples : params->ref_len;
    const uint32_t n_fft =
        params->n_fft == 0u ? bm_rf_next_pow2(need_n, BM_RF_MIN_FFT)
                            : params->n_fft;
    const uint32_t out_len =
        params->out_len == 0u ? params->n_samples : params->out_len;
    const uint32_t ref_is_spec =
        (params->flags & BM_RF_FLAG_REF_IS_SPECTRUM) ? 1u : 0u;
    const uint32_t tg =
        n_fft <= 4096u ? pc_tg_size_for_fft(n_fft, c->pc_tg) : 256u;

    if (!check_tg_fit(c->zero_u32, 4u) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (n_fft <= 4096u) {
        if (!check_tg_fit(c->ref_fft_tg, tg) || !check_tg_fit(c->pc_tg, tg) ||
            (size_t)n_fft * 8u > (size_t)eng->dev.maxThreadgroupMemoryLength) {
            return BM_ERR_UNSUPPORTED;
        }
    } else {
        if (!check_tg_fit(c->pc_load_g, 256u) ||
            !check_tg_fit(c->fft_stage_g, 256u) ||
            !check_tg_fit(c->ref_conj_g, 256u) ||
            !check_tg_fit(c->pc_mul_ref_g, 256u) ||
            !check_tg_fit(c->pc_store_g, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
    }

    uint32_t big_chunk = b_count;
    size_t work_b = 64u;
    if (n_fft > 4096u) {
        const size_t row_b = (size_t)n_fft * 8u;
        big_chunk = (uint32_t)(RF_BIG_FFT_SCRATCH_CAP / (2u * row_b));
        if (big_chunk == 0u) big_chunk = 1u;
        if (big_chunk > b_count) big_chunk = b_count;
        work_b = (size_t)big_chunk * row_b;
    }
    if (!ensure_priv(sc, eng->dev, RF_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, RF_SC_PRIV_CNT, 32u) ||
        !ensure_priv(sc, eng->dev, RF_SC_PRIV_REF_SPEC, (size_t)n_fft * 8u) ||
        (n_fft > 4096u &&
         (!ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK1, work_b) ||
          !ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK2, work_b)))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    encode_zero_u32_in(enc, c, sc->_priv[RF_SC_PRIV_ERR], 1u);
    encode_zero_u32_in(enc, c, sc->_priv[RF_SC_PRIV_CNT], 4u);
    encode_ref_fft_in(enc, c, sc, ref_buf, ref_off, params->ref_len, n_fft,
                      ref_is_spec);

    if (n_fft <= 4096u) {
        gpu_rf_pc_p pp = {b_start,
                          b_count,
                          params->n_samples,
                          params->ref_len,
                          n_fft,
                          out_len,
                          (uint32_t)params->window,
                          ref_is_spec,
                          0u,
                          0u,
                          0u,
                          0u};
        [enc setComputePipelineState:c->pc_tg];
        [enc setBuffer:x_buf offset:x_off atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_REF_SPEC] offset:0u atIndex:1u];
        [enc setBuffer:out_buf offset:out_off atIndex:2u];
        [enc setBuffer:c->tw_buf offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:4u];
        [enc setBytes:&pp length:sizeof pp atIndex:5u];
        [enc setThreadgroupMemoryLength:(size_t)n_fft * 8u atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    } else {
        for (uint32_t off = 0u; off < b_count; off += big_chunk) {
            const uint32_t cn =
                (b_count - off < big_chunk) ? (b_count - off) : big_chunk;
            gpu_rf_pc_p lp = {b_start + off,
                              cn,
                              params->n_samples,
                              params->ref_len,
                              n_fft,
                              out_len,
                              (uint32_t)params->window,
                              ref_is_spec,
                              0u,
                              0u,
                              0u,
                              0u};
            [enc setComputePipelineState:c->pc_load_g];
            [enc setBuffer:x_buf offset:x_off atIndex:0u];
            [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1] offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:2u];
            [enc setBytes:&lp length:sizeof lp atIndex:3u];
            [enc dispatchThreads:MTLSizeMake(n_fft, cn, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            id<MTLBuffer> spec = nil;
            encode_fft_global_in(enc, c, sc->_priv[RF_SC_PRIV_WORK1],
                                 sc->_priv[RF_SC_PRIV_WORK2], cn, n_fft, 0u,
                                 &spec);
            id<MTLBuffer> other = (spec == sc->_priv[RF_SC_PRIV_WORK1])
                                      ? sc->_priv[RF_SC_PRIV_WORK2]
                                      : sc->_priv[RF_SC_PRIV_WORK1];
            [enc setComputePipelineState:c->pc_mul_ref_g];
            [enc setBuffer:spec offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[RF_SC_PRIV_REF_SPEC] offset:0u atIndex:1u];
            [enc setBytes:&lp length:sizeof lp atIndex:2u];
            [enc dispatchThreads:MTLSizeMake(n_fft, cn, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            id<MTLBuffer> td = nil;
            encode_fft_global_in(enc, c, spec, other, cn, n_fft, 1u, &td);
            [enc setComputePipelineState:c->pc_store_g];
            [enc setBuffer:td offset:0u atIndex:0u];
            [enc setBuffer:out_buf offset:out_off atIndex:1u];
            [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:2u];
            [enc setBytes:&lp length:sizeof lp atIndex:3u];
            [enc dispatchThreads:MTLSizeMake(out_len, cn, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
    }

    if (sum_buf != nil) {
        encode_finalize_summary_in(enc, c, sc->_priv[RF_SC_PRIV_ERR],
                                   sc->_priv[RF_SC_PRIV_CNT], sum_buf, sum_off,
                                   b_count);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_rd_sc(bm_gpu_rf *eng, id<MTLCommandBuffer> cb,
                              BmRfScratch *sc, id<MTLBuffer> cpi_buf,
                              size_t cpi_off, id<MTLBuffer> ref_buf,
                              size_t ref_off, id<MTLBuffer> rd_out_buf,
                              size_t rd_out_off, id<MTLBuffer> sum_buf,
                              size_t sum_off,
                              const bm_rf_range_doppler_params *params,
                              uint32_t rx_start, uint32_t rx_count,
                              int is_final_output)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    rf_gpu_cache *c = lazy_cache_get(eng);
    const int skip_pc = (params->flags & BM_RF_FLAG_SKIP_PULSE_COMPRESS) != 0u;
    const uint32_t n_range =
        params->n_range == 0u ? params->n_samples : params->n_range;
    const uint32_t n_dop =
        params->n_doppler == 0u
            ? bm_rf_next_pow2(params->n_pulses, BM_RF_MIN_FFT)
            : params->n_doppler;
    uint32_t n_fft_r = 16u;
    if (!skip_pc) {
        const uint32_t need_r = params->n_samples > params->ref_len
                                    ? params->n_samples
                                    : params->ref_len;
        n_fft_r = params->n_fft_range == 0u
                      ? bm_rf_next_pow2(need_r, BM_RF_MIN_FFT)
                      : params->n_fft_range;
    }
    const uint32_t ref_is_spec =
        (params->flags & BM_RF_FLAG_REF_IS_SPECTRUM) ? 1u : 0u;
    const float log_floor =
        params->log_floor > 0.0f ? params->log_floor : RF_DEFAULT_FLOOR_EPS;
    const uint32_t dop_shift =
        (params->flags & BM_RF_FLAG_DOPPLER_SHIFT) ? 1u : 0u;
    const int use_sg_dop = (n_dop <= 512u);
    const uint32_t tile_r = use_sg_dop ? (n_dop <= 256u ? 8u : 4u) : 1u;
    const uint32_t pc_tg =
        n_fft_r <= 4096u ? pc_tg_size_for_fft(n_fft_r, c->pc_tg) : 256u;
    const uint32_t dop_tg =
        use_sg_dop ? (tile_r * 32u) : pc_tg_size_for_fft(n_dop, c->rd_dop_tg);

    // Exact PSO threadgroup guards before opening any encoder.
    if (!check_tg_fit(c->zero_u32, 4u) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u)) ||
        (params->combine == BM_RF_RD_COHERENT &&
         !check_tg_fit(c->rd_coh_sum, 256u)) ||
        (skip_pc && !check_tg_fit(c->rd_copy_win, 256u)) ||
        (use_sg_dop &&
         (!check_tg_fit(c->rd_dop_sg, dop_tg) ||
          (size_t)tile_r * (size_t)n_dop * 8u >
              (size_t)eng->dev.maxThreadgroupMemoryLength)) ||
        (!use_sg_dop &&
         (!check_tg_fit(c->rd_dop_tg, dop_tg) ||
          (size_t)n_dop * 8u > (size_t)eng->dev.maxThreadgroupMemoryLength))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!skip_pc) {
        if (n_fft_r <= 4096u) {
            if (!check_tg_fit(c->ref_fft_tg, pc_tg) ||
                !check_tg_fit(c->pc_tg, pc_tg) ||
                (size_t)n_fft_r * 8u >
                    (size_t)eng->dev.maxThreadgroupMemoryLength) {
                return BM_ERR_UNSUPPORTED;
            }
        } else {
            if (!check_tg_fit(c->pc_load_g, 256u) ||
                !check_tg_fit(c->fft_stage_g, 256u) ||
                !check_tg_fit(c->ref_conj_g, 256u) ||
                !check_tg_fit(c->pc_mul_ref_g, 256u) ||
                !check_tg_fit(c->pc_store_g, 256u)) {
                return BM_ERR_UNSUPPORTED;
            }
        }
    }

    // Pre-allocate L2/SLC-resident chunk buffers BEFORE opening any encoder.
    const size_t one_rx_pc_b =
        (size_t)params->n_pulses * (size_t)n_range * 8u;
    uint32_t chunk_rx = 1u;
    if (params->combine != BM_RF_RD_COHERENT) {
        chunk_rx = (uint32_t)(RF_RD_CHUNK_BYTES / (one_rx_pc_b > 0u ? one_rx_pc_b : 1u));
        if (chunk_rx < 1u) chunk_rx = 1u;
        if (chunk_rx > rx_count) chunk_rx = rx_count;
    }
    size_t pc_chunk_b = 0u, coh_b = 64u, big_fft_b = 64u;
    if (mul_ov_sz((size_t)chunk_rx, one_rx_pc_b, &pc_chunk_b)) {
        return BM_ERR_RANGE;
    }
    if (params->combine == BM_RF_RD_COHERENT) {
        if (mul_ov_sz((size_t)params->n_pulses * (size_t)params->n_samples, 8u,
                      &coh_b)) {
            return BM_ERR_RANGE;
        }
    }
    uint32_t big_p_chunk = 1u;
    if (!skip_pc && n_fft_r > 4096u) {
        const size_t row_b = (size_t)n_fft_r * 8u;
        const uint32_t max_p = chunk_rx * params->n_pulses;
        big_p_chunk = (uint32_t)(RF_BIG_FFT_SCRATCH_CAP / (2u * row_b));
        if (big_p_chunk < 1u) big_p_chunk = 1u;
        if (big_p_chunk > max_p) big_p_chunk = max_p;
        big_fft_b = (size_t)big_p_chunk * row_b;
    }

    if (!ensure_priv(sc, eng->dev, RF_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, RF_SC_PRIV_CNT, 32u) ||
        (!skip_pc &&
         !ensure_priv(sc, eng->dev, RF_SC_PRIV_REF_SPEC, (size_t)n_fft_r * 8u)) ||
        !ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK3, pc_chunk_b) ||
        (params->combine == BM_RF_RD_COHERENT &&
         !ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK4, coh_b)) ||
        (!skip_pc && n_fft_r > 4096u &&
         (!ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK1, big_fft_b) ||
          !ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK2, big_fft_b)))) {
        return BM_ERR_MEMORY;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    encode_zero_u32_in(enc, c, sc->_priv[RF_SC_PRIV_ERR], 1u);
    encode_zero_u32_in(enc, c, sc->_priv[RF_SC_PRIV_CNT], 4u);
    if (!skip_pc) {
        encode_ref_fft_in(enc, c, sc, ref_buf, ref_off, params->ref_len,
                          n_fft_r, ref_is_spec);
    }

    id<MTLBuffer> pc_chunk = sc->_priv[RF_SC_PRIV_WORK3];
    if (params->combine == BM_RF_RD_COHERENT) {
        // Coherent linearity fast path: sum CPI across RX first -> 1 single RX slice!
        id<MTLBuffer> coh_cpi = sc->_priv[RF_SC_PRIV_WORK4];
        gpu_rf_rd_p rdp = {params->n_rx,
                           rx_start,
                           rx_count,
                           params->n_pulses,
                           params->n_samples,
                           n_range,
                           n_dop,
                           (uint32_t)params->fast_window,
                           (uint32_t)params->slow_window,
                           (uint32_t)params->combine,
                           (uint32_t)params->output,
                           dop_shift,
                           1u,
                           is_final_output ? 1u : 0u,
                           tile_r,
                           log_floor};
        [enc setComputePipelineState:c->rd_coh_sum];
        [enc setBuffer:cpi_buf offset:cpi_off atIndex:0u];
        [enc setBuffer:coh_cpi offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:2u];
        [enc setBytes:&rdp length:sizeof rdp atIndex:3u];
        [enc dispatchThreads:MTLSizeMake(params->n_samples, params->n_pulses, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        if (skip_pc) {
            rdp.rx_start = 0u;
            rdp.rx_count = 1u;
            [enc setComputePipelineState:c->rd_copy_win];
            [enc setBuffer:coh_cpi offset:0u atIndex:0u];
            [enc setBuffer:pc_chunk offset:0u atIndex:1u];
            [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:2u];
            [enc setBytes:&rdp length:sizeof rdp atIndex:3u];
            [enc dispatchThreads:MTLSizeMake(n_range, params->n_pulses, 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        } else if (n_fft_r <= 4096u) {
            gpu_rf_pc_p pp = {0u,
                              params->n_pulses,
                              params->n_samples,
                              params->ref_len,
                              n_fft_r,
                              n_range,
                              (uint32_t)params->fast_window,
                              ref_is_spec,
                              0u,
                              0u,
                              0u,
                              1u};
            [enc setComputePipelineState:c->pc_tg];
            [enc setBuffer:coh_cpi offset:0u atIndex:0u];
            [enc setBuffer:sc->_priv[RF_SC_PRIV_REF_SPEC] offset:0u atIndex:1u];
            [enc setBuffer:pc_chunk offset:0u atIndex:2u];
            [enc setBuffer:c->tw_buf offset:0u atIndex:3u];
            [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:4u];
            [enc setBytes:&pp length:sizeof pp atIndex:5u];
            [enc setThreadgroupMemoryLength:(size_t)n_fft_r * 8u atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(params->n_pulses, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(pc_tg, 1u, 1u)];
        } else {
            for (uint32_t p0 = 0u; p0 < params->n_pulses; p0 += big_p_chunk) {
                const uint32_t cn = (params->n_pulses - p0 < big_p_chunk)
                                        ? (params->n_pulses - p0)
                                        : big_p_chunk;
                gpu_rf_pc_p lp = {p0,
                                  cn,
                                  params->n_samples,
                                  params->ref_len,
                                  n_fft_r,
                                  n_range,
                                  (uint32_t)params->fast_window,
                                  ref_is_spec,
                                  0u,
                                  0u,
                                  0u,
                                  0u};
                [enc setComputePipelineState:c->pc_load_g];
                [enc setBuffer:coh_cpi offset:0u atIndex:0u];
                [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1] offset:0u atIndex:1u];
                [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:2u];
                [enc setBytes:&lp length:sizeof lp atIndex:3u];
                [enc dispatchThreads:MTLSizeMake(n_fft_r, cn, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                id<MTLBuffer> spec = nil;
                encode_fft_global_in(enc, c, sc->_priv[RF_SC_PRIV_WORK1],
                                     sc->_priv[RF_SC_PRIV_WORK2], cn, n_fft_r,
                                     0u, &spec);
                id<MTLBuffer> oth = (spec == sc->_priv[RF_SC_PRIV_WORK1])
                                        ? sc->_priv[RF_SC_PRIV_WORK2]
                                        : sc->_priv[RF_SC_PRIV_WORK1];
                [enc setComputePipelineState:c->pc_mul_ref_g];
                [enc setBuffer:spec offset:0u atIndex:0u];
                [enc setBuffer:sc->_priv[RF_SC_PRIV_REF_SPEC]
                        offset:0u
                       atIndex:1u];
                [enc setBytes:&lp length:sizeof lp atIndex:2u];
                [enc dispatchThreads:MTLSizeMake(n_fft_r, cn, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                id<MTLBuffer> td = nil;
                encode_fft_global_in(enc, c, spec, oth, cn, n_fft_r, 1u, &td);
                [enc setComputePipelineState:c->pc_store_g];
                [enc setBuffer:td offset:0u atIndex:0u];
                [enc setBuffer:pc_chunk offset:0u atIndex:1u];
                [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:2u];
                [enc setBytes:&lp length:sizeof lp atIndex:3u];
                [enc dispatchThreads:MTLSizeMake(n_range, cn, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
        }

        rdp.rx_start = 0u;
        rdp.rx_count = 1u;
        if (use_sg_dop) {
            [enc setComputePipelineState:c->rd_dop_sg];
            [enc setBuffer:pc_chunk offset:0u atIndex:0u];
            [enc setBuffer:rd_out_buf offset:rd_out_off atIndex:1u];
            [enc setBuffer:c->tw_buf offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:3u];
            [enc setBytes:&rdp length:sizeof rdp atIndex:4u];
            [enc setThreadgroupMemoryLength:(size_t)tile_r * (size_t)n_dop * 8u
                                    atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake((n_range + tile_r - 1u) /
                                                      tile_r,
                                                  1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(dop_tg, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->rd_dop_tg];
            [enc setBuffer:pc_chunk offset:0u atIndex:0u];
            [enc setBuffer:rd_out_buf offset:rd_out_off atIndex:1u];
            [enc setBuffer:c->tw_buf offset:0u atIndex:2u];
            [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:3u];
            [enc setBytes:&rdp length:sizeof rdp atIndex:4u];
            [enc setThreadgroupMemoryLength:(size_t)n_dop * 8u atIndex:0u];
            [enc dispatchThreadgroups:MTLSizeMake(n_range, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(dop_tg, 1u, 1u)];
        }
    } else {
        // Non-coherent & Per-RX L2/SLC-chunked Range-Doppler pipeline!
        for (uint32_t ro = 0u; ro < rx_count; ro += chunk_rx) {
            const uint32_t rc =
                (rx_count - ro < chunk_rx) ? (rx_count - ro) : chunk_rx;
            const uint32_t cur_rx = rx_start + ro;
            const uint32_t is_first = (ro == 0u) ? 1u : 0u;
            const uint32_t is_last =
                (is_final_output && ro + rc >= rx_count) ? 1u : 0u;

            gpu_rf_rd_p rdp = {params->n_rx,
                               cur_rx,
                               rc,
                               params->n_pulses,
                               params->n_samples,
                               n_range,
                               n_dop,
                               (uint32_t)params->fast_window,
                               (uint32_t)params->slow_window,
                               (uint32_t)params->combine,
                               (uint32_t)params->output,
                               dop_shift,
                               is_first,
                               is_last,
                               tile_r,
                               log_floor};
            if (skip_pc) {
                [enc setComputePipelineState:c->rd_copy_win];
                [enc setBuffer:cpi_buf offset:cpi_off atIndex:0u];
                [enc setBuffer:pc_chunk offset:0u atIndex:1u];
                [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:2u];
                [enc setBytes:&rdp length:sizeof rdp atIndex:3u];
                [enc dispatchThreads:MTLSizeMake(n_range, params->n_pulses, rc)
                    threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            } else if (n_fft_r <= 4096u) {
                gpu_rf_pc_p pp = {cur_rx * params->n_pulses,
                                  rc * params->n_pulses,
                                  params->n_samples,
                                  params->ref_len,
                                  n_fft_r,
                                  n_range,
                                  (uint32_t)params->fast_window,
                                  ref_is_spec,
                                  0u,
                                  0u,
                                  0u,
                                  1u};
                [enc setComputePipelineState:c->pc_tg];
                [enc setBuffer:cpi_buf offset:cpi_off atIndex:0u];
                [enc setBuffer:sc->_priv[RF_SC_PRIV_REF_SPEC]
                        offset:0u
                       atIndex:1u];
                [enc setBuffer:pc_chunk offset:0u atIndex:2u];
                [enc setBuffer:c->tw_buf offset:0u atIndex:3u];
                [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:4u];
                [enc setBytes:&pp length:sizeof pp atIndex:5u];
                [enc setThreadgroupMemoryLength:(size_t)n_fft_r * 8u
                                        atIndex:0u];
                [enc dispatchThreadgroups:MTLSizeMake(rc * params->n_pulses, 1u,
                                                      1u)
                    threadsPerThreadgroup:MTLSizeMake(pc_tg, 1u, 1u)];
            } else {
                const uint32_t tot_p = rc * params->n_pulses;
                for (uint32_t p0 = 0u; p0 < tot_p; p0 += big_p_chunk) {
                    const uint32_t cn =
                        (tot_p - p0 < big_p_chunk) ? (tot_p - p0) : big_p_chunk;
                    gpu_rf_pc_p lp = {cur_rx * params->n_pulses + p0,
                                      cn,
                                      params->n_samples,
                                      params->ref_len,
                                      n_fft_r,
                                      n_range,
                                      (uint32_t)params->fast_window,
                                      ref_is_spec,
                                      0u,
                                      0u,
                                      0u,
                                      1u};
                    [enc setComputePipelineState:c->pc_load_g];
                    [enc setBuffer:cpi_buf offset:cpi_off atIndex:0u];
                    [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1]
                            offset:0u
                           atIndex:1u];
                    [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR]
                            offset:0u
                           atIndex:2u];
                    [enc setBytes:&lp length:sizeof lp atIndex:3u];
                    [enc dispatchThreads:MTLSizeMake(n_fft_r, cn, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    id<MTLBuffer> spec = nil;
                    encode_fft_global_in(enc, c, sc->_priv[RF_SC_PRIV_WORK1],
                                         sc->_priv[RF_SC_PRIV_WORK2], cn,
                                         n_fft_r, 0u, &spec);
                    id<MTLBuffer> oth = (spec == sc->_priv[RF_SC_PRIV_WORK1])
                                            ? sc->_priv[RF_SC_PRIV_WORK2]
                                            : sc->_priv[RF_SC_PRIV_WORK1];
                    [enc setComputePipelineState:c->pc_mul_ref_g];
                    [enc setBuffer:spec offset:0u atIndex:0u];
                    [enc setBuffer:sc->_priv[RF_SC_PRIV_REF_SPEC]
                            offset:0u
                           atIndex:1u];
                    [enc setBytes:&lp length:sizeof lp atIndex:2u];
                    [enc dispatchThreads:MTLSizeMake(n_fft_r, cn, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    id<MTLBuffer> td = nil;
                    encode_fft_global_in(enc, c, spec, oth, cn, n_fft_r, 1u,
                                         &td);
                    gpu_rf_pc_p sp_g = lp;
                    sp_g.b_start = p0;
                    sp_g.out_stride_b = 0u;
                    [enc setComputePipelineState:c->pc_store_g];
                    [enc setBuffer:td offset:0u atIndex:0u];
                    [enc setBuffer:pc_chunk offset:0u atIndex:1u];
                    [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR]
                            offset:0u
                           atIndex:2u];
                    [enc setBytes:&sp_g length:sizeof sp_g atIndex:3u];
                    [enc dispatchThreads:MTLSizeMake(n_range, cn, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                }
            }

            if (use_sg_dop) {
                [enc setComputePipelineState:c->rd_dop_sg];
                [enc setBuffer:pc_chunk offset:0u atIndex:0u];
                [enc setBuffer:rd_out_buf offset:rd_out_off atIndex:1u];
                [enc setBuffer:c->tw_buf offset:0u atIndex:2u];
                [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:3u];
                [enc setBytes:&rdp length:sizeof rdp atIndex:4u];
                [enc setThreadgroupMemoryLength:(size_t)tile_r * (size_t)n_dop *
                                                8u
                                        atIndex:0u];
                [enc dispatchThreadgroups:MTLSizeMake((n_range + tile_r - 1u) /
                                                          tile_r,
                                                      1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(dop_tg, 1u, 1u)];
            } else {
                [enc setComputePipelineState:c->rd_dop_tg];
                [enc setBuffer:pc_chunk offset:0u atIndex:0u];
                [enc setBuffer:rd_out_buf offset:rd_out_off atIndex:1u];
                [enc setBuffer:c->tw_buf offset:0u atIndex:2u];
                [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:3u];
                [enc setBytes:&rdp length:sizeof rdp atIndex:4u];
                [enc setThreadgroupMemoryLength:(size_t)n_dop * 8u atIndex:0u];
                [enc dispatchThreadgroups:MTLSizeMake(n_range, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(dop_tg, 1u, 1u)];
            }
        }
    }

    if (sum_buf != nil) {
        encode_finalize_summary_in(enc, c, sc->_priv[RF_SC_PRIV_ERR],
                                   sc->_priv[RF_SC_PRIV_CNT], sum_buf, sum_off,
                                   rx_count);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_cfar_sc(
    bm_gpu_rf *eng, id<MTLCommandBuffer> cb, BmRfScratch *sc,
    id<MTLBuffer> power_buf, size_t power_off, id<MTLBuffer> mask_buf,
    size_t mask_off, id<MTLBuffer> thresh_buf, size_t thresh_off,
    id<MTLBuffer> dets_buf, size_t dets_off, id<MTLBuffer> det_cnt_buf,
    size_t det_cnt_off, id<MTLBuffer> sum_buf, size_t sum_off,
    const bm_rf_cfar2d_params *params, uint32_t m_start, uint32_t m_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    rf_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t D = params->n_doppler, R = params->n_range;
    const uint32_t hd = params->guard_doppler + params->train_doppler;
    const uint32_t hr = params->guard_range + params->train_range;
    const uint32_t nms = (params->flags & BM_RF_FLAG_CFAR_NMS_3X3) ? 1u : 0u;
    const uint32_t halo_d = (nms && hd < 1u) ? 1u : hd;
    const uint32_t halo_r = (nms && hr < 1u) ? 1u : hr;
    const uint32_t tile_r = 32u;
    const uint32_t tile_d_try = 16u;
    const size_t pad_el =
        (size_t)(tile_d_try + 2u * halo_d) * (size_t)(tile_r + 2u * halo_r);
    const size_t ca_extra =
        (params->method == BM_RF_CFAR_CA)
            ? ((size_t)(tile_d_try + 2u * hd) * (size_t)tile_r +
               (size_t)(tile_d_try + 2u * params->guard_doppler) * (size_t)tile_r)
            : 0u;
    const size_t tile_smem = (pad_el + ca_extra) * 4u;
    const int use_tile =
        (halo_d <= 16u && halo_r <= 16u &&
         tile_smem + 64u <= (size_t)eng->dev.maxThreadgroupMemoryLength);
    const uint32_t tile_d = use_tile ? tile_d_try : 8u;
    const uint32_t n_train = bm_rf_cfar2d_train_count(
        params->guard_doppler, params->guard_range, params->train_doppler,
        params->train_range);
    const uint32_t tiles_d = (D + tile_d - 1u) / tile_d;
    const uint32_t tiles_r = (R + tile_r - 1u) / tile_r;
    const uint64_t num_tgs_64 =
        (uint64_t)m_count * (uint64_t)tiles_d * (uint64_t)tiles_r;
    const uint64_t n_rows_64 = (uint64_t)m_count * (uint64_t)D;
    if (num_tgs_64 > UINT32_MAX || n_rows_64 > (uint64_t)(256u * 256u * 256u)) {
        return BM_ERR_RANGE;
    }
    const uint32_t n_rows = (uint32_t)n_rows_64;
    const uint32_t has_dets =
        (dets_buf != nil && params->max_dets > 0u) ? 1u : 0u;

    // Exact PSO threadgroup checks BEFORE opening encoder.
    if (!check_tg_fit(c->zero_u32, 4u) ||
        (use_tile && !check_tg_fit(c->cfar_tile, 256u)) ||
        (!use_tile && !check_tg_fit(c->cfar_gen, 256u)) ||
        (det_cnt_buf != nil && !check_tg_fit(c->cfar_wr_cnt, 1u)) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u)) ||
        (has_dets &&
         (!check_tg_fit(c->cfar_cnt_rows, 256u) ||
          !check_tg_fit(c->cfar_scan_blk, 256u) ||
          !check_tg_fit(c->cfar_scan_add, 256u) ||
          !check_tg_fit(c->cfar_emit_rows, 256u)))) {
        return BM_ERR_UNSUPPORTED;
    }

    size_t noise_b = 64u, tg_c_b = 64u, row_b = 64u, blk1_b = 64u, blk2_b = 64u;
    const uint32_t b1 = (n_rows + 255u) / 256u;
    const uint32_t b2 = (b1 + 255u) / 256u;
    if (has_dets) {
        if (mul_ov_sz((size_t)m_count * (size_t)D, (size_t)R, &noise_b) ||
            mul_ov_sz(noise_b, sizeof(float), &noise_b) ||
            mul_ov_sz((size_t)num_tgs_64, sizeof(uint32_t), &tg_c_b) ||
            mul_ov_sz((size_t)n_rows, sizeof(uint32_t), &row_b) ||
            mul_ov_sz((size_t)b1, sizeof(uint32_t), &blk1_b) ||
            mul_ov_sz((size_t)b2, sizeof(uint32_t), &blk2_b)) {
            return BM_ERR_RANGE;
        }
        if (b2 > 256u) return BM_ERR_RANGE;
    }

    if (!ensure_priv(sc, eng->dev, RF_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, RF_SC_PRIV_CNT, 32u) ||
        !ensure_priv(sc, eng->dev, RF_SC_PRIV_SINK, 64u) ||
        (has_dets &&
         (!ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK1, noise_b) ||
          !ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK2, tg_c_b) ||
          !ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK3, row_b) ||
          !ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK4, row_b) ||
          !ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK5, blk1_b * 2u) ||
          !ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK6, blk2_b * 2u)))) {
        return BM_ERR_MEMORY;
    }

    gpu_rf_cfar_p cp = {m_start,
                        m_count,
                        D,
                        R,
                        params->guard_doppler,
                        params->guard_range,
                        params->train_doppler,
                        params->train_range,
                        (uint32_t)params->method,
                        (uint32_t)params->range_bc,
                        params->os_rank,
                        n_train,
                        nms,
                        mask_buf != nil ? 1u : 0u,
                        thresh_buf != nil ? 1u : 0u,
                        has_dets,
                        params->max_dets,
                        tiles_r,
                        tiles_d,
                        (uint32_t)num_tgs_64,
                        tile_d,
                        tile_r,
                        halo_d,
                        halo_r,
                        params->alpha,
                        0.0f,
                        0.0f,
                        0.0f};
    id<MTLBuffer> sink = sc->_priv[RF_SC_PRIV_SINK];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    encode_zero_u32_in(enc, c, sc->_priv[RF_SC_PRIV_ERR], 1u);
    encode_zero_u32_in(enc, c, sc->_priv[RF_SC_PRIV_CNT], 4u);

    [enc setComputePipelineState:(use_tile ? c->cfar_tile : c->cfar_gen)];
    [enc setBuffer:power_buf offset:power_off atIndex:0u];
    [enc setBuffer:(mask_buf != nil ? mask_buf : sink)
            offset:(mask_buf != nil ? mask_off : 0u)
           atIndex:1u];
    [enc setBuffer:(thresh_buf != nil ? thresh_buf : sink)
            offset:(thresh_buf != nil ? thresh_off : 0u)
           atIndex:2u];
    [enc setBuffer:(has_dets ? sc->_priv[RF_SC_PRIV_WORK1] : sink)
            offset:0u
           atIndex:3u];
    [enc setBuffer:(has_dets ? sc->_priv[RF_SC_PRIV_WORK2] : sink)
            offset:0u
           atIndex:4u];
    [enc setBuffer:sc->_priv[RF_SC_PRIV_CNT] offset:0u atIndex:5u];
    [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:6u];
    [enc setBytes:&cp length:sizeof cp atIndex:7u];
    if (use_tile) [enc setThreadgroupMemoryLength:tile_smem atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(tiles_r, tiles_d, m_count)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (det_cnt_buf != nil) {
        [enc setComputePipelineState:c->cfar_wr_cnt];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_CNT] offset:0u atIndex:0u];
        [enc setBuffer:det_cnt_buf offset:det_cnt_off atIndex:1u];
        [enc dispatchThreads:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }

    if (has_dets) {
        id<MTLBuffer> row_cnt = sc->_priv[RF_SC_PRIV_WORK3];
        id<MTLBuffer> row_off = sc->_priv[RF_SC_PRIV_WORK4];
        id<MTLBuffer> blk1_buf = sc->_priv[RF_SC_PRIV_WORK5];
        id<MTLBuffer> blk2_buf = sc->_priv[RF_SC_PRIV_WORK6];
        const size_t b1_off = blk1_b;
        const size_t b2_off = blk2_b;

        [enc setComputePipelineState:c->cfar_cnt_rows];
        [enc setBuffer:power_buf offset:power_off atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1] offset:0u atIndex:1u];
        [enc setBuffer:row_cnt offset:0u atIndex:2u];
        [enc setBytes:&cp length:sizeof cp atIndex:3u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK2] offset:0u atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(D, m_count, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // Level 1 scan of row_cnt -> row_off + blk1_sum
        [enc setComputePipelineState:c->cfar_scan_blk];
        [enc setBuffer:row_cnt offset:0u atIndex:0u];
        [enc setBuffer:row_off offset:0u atIndex:1u];
        [enc setBuffer:blk1_buf offset:0u atIndex:2u];
        [enc setBytes:&n_rows length:sizeof n_rows atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(b1, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        if (b1 > 1u) {
            [enc setComputePipelineState:c->cfar_scan_blk];
            [enc setBuffer:blk1_buf offset:0u atIndex:0u];
            [enc setBuffer:blk1_buf offset:b1_off atIndex:1u];
            [enc setBuffer:blk2_buf offset:0u atIndex:2u];
            [enc setBytes:&b1 length:sizeof b1 atIndex:3u];
            [enc dispatchThreadgroups:MTLSizeMake(b2, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            if (b2 > 1u) {
                [enc setComputePipelineState:c->cfar_scan_blk];
                [enc setBuffer:blk2_buf offset:0u atIndex:0u];
                [enc setBuffer:blk2_buf offset:b2_off atIndex:1u];
                [enc setBuffer:sink offset:0u atIndex:2u];
                [enc setBytes:&b2 length:sizeof b2 atIndex:3u];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                [enc setComputePipelineState:c->cfar_scan_add];
                [enc setBuffer:blk1_buf offset:b1_off atIndex:0u];
                [enc setBuffer:blk2_buf offset:b2_off atIndex:1u];
                [enc setBytes:&b1 length:sizeof b1 atIndex:2u];
                [enc dispatchThreadgroups:MTLSizeMake(b2, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            [enc setComputePipelineState:c->cfar_scan_add];
            [enc setBuffer:row_off offset:0u atIndex:0u];
            [enc setBuffer:blk1_buf offset:b1_off atIndex:1u];
            [enc setBytes:&n_rows length:sizeof n_rows atIndex:2u];
            [enc dispatchThreadgroups:MTLSizeMake(b1, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        [enc setComputePipelineState:c->cfar_emit_rows];
        [enc setBuffer:power_buf offset:power_off atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1] offset:0u atIndex:1u];
        [enc setBuffer:row_cnt offset:0u atIndex:2u];
        [enc setBuffer:row_off offset:0u atIndex:3u];
        [enc setBuffer:dets_buf offset:dets_off atIndex:4u];
        [enc setBytes:&cp length:sizeof cp atIndex:5u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK2] offset:0u atIndex:6u];
        [enc dispatchThreadgroups:MTLSizeMake(D, m_count, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (sum_buf != nil) {
        encode_finalize_summary_in(enc, c, sc->_priv[RF_SC_PRIV_ERR],
                                   sc->_priv[RF_SC_PRIV_CNT], sum_buf, sum_off,
                                   m_count);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_das_sc(bm_gpu_rf *eng, id<MTLCommandBuffer> cb,
                               BmRfScratch *sc, id<MTLBuffer> rx_data_buf,
                               size_t rx_data_off, id<MTLBuffer> rx_pos_buf,
                               size_t rx_pos_off, id<MTLBuffer> pts_buf,
                               size_t pts_off, id<MTLBuffer> apod_buf,
                               size_t apod_off, id<MTLBuffer> out_buf,
                               size_t out_off, id<MTLBuffer> sum_buf,
                               size_t sum_off, const bm_rf_das_params *params,
                               uint32_t p_start, uint32_t p_count,
                               int check_rx_finite)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    rf_gpu_cache *c = lazy_cache_get(eng);
    id<MTLComputePipelineState> pso =
        params->signal_kind == BM_RF_SIGNAL_COMPLEX ? c->das_cplx : c->das_real;
    if (!check_tg_fit(c->zero_u32, 4u) || !check_tg_fit(pso, 256u) ||
        (check_rx_finite && !check_tg_fit(c->check_finite, 256u)) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u))) {
        return BM_ERR_UNSUPPORTED;
    }
    const uint64_t rx_fl64 =
        (uint64_t)params->n_rx * (uint64_t)params->n_samples *
        (params->signal_kind == BM_RF_SIGNAL_COMPLEX ? 2ull : 1ull);
    if (rx_fl64 > UINT32_MAX) return BM_ERR_RANGE;

    if (!ensure_priv(sc, eng->dev, RF_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, RF_SC_PRIV_CNT, 32u)) {
        return BM_ERR_MEMORY;
    }

    gpu_rf_das_p dp = {p_start,
                       p_count,
                       params->n_rx,
                       params->n_samples,
                       (uint32_t)params->signal_kind,
                       (uint32_t)params->interp,
                       (params->flags & BM_RF_FLAG_DAS_TWO_WAY) ? 1u : 0u,
                       apod_buf != nil ? 1u : 0u,
                       (params->flags & BM_RF_FLAG_PER_POINT_APOD) ? 1u : 0u,
                       (params->signal_kind == BM_RF_SIGNAL_COMPLEX &&
                        params->f_carrier != 0.0f)
                           ? 1u
                           : 0u,
                       (float)(1.0 / (double)params->c_sound),
                       (float)((double)params->fs / (double)params->c_sound),
                       (float)((double)params->t0 * (double)params->fs),
                       (float)(RF_TWO_PI * (double)params->f_carrier),
                       params->tx_pos[0],
                       params->tx_pos[1],
                       params->tx_pos[2],
                       0.0f};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    encode_zero_u32_in(enc, c, sc->_priv[RF_SC_PRIV_ERR], 1u);
    encode_zero_u32_in(enc, c, sc->_priv[RF_SC_PRIV_CNT], 4u);

    if (check_rx_finite) {
        const uint32_t rx_fl = (uint32_t)rx_fl64;
        [enc setComputePipelineState:c->check_finite];
        [enc setBuffer:rx_data_buf offset:rx_data_off atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:1u];
        [enc setBytes:&rx_fl length:sizeof rx_fl atIndex:2u];
        [enc dispatchThreads:MTLSizeMake(rx_fl, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc setComputePipelineState:pso];
    [enc setBuffer:rx_data_buf offset:rx_data_off atIndex:0u];
    [enc setBuffer:rx_pos_buf offset:rx_pos_off atIndex:1u];
    [enc setBuffer:pts_buf offset:pts_off atIndex:2u];
    [enc setBuffer:(apod_buf != nil ? apod_buf : c->ro_dummy)
            offset:(apod_buf != nil ? apod_off : 0u)
           atIndex:3u];
    [enc setBuffer:out_buf offset:out_off atIndex:4u];
    [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:5u];
    [enc setBytes:&dp length:sizeof dp atIndex:6u];
    const uint32_t tgs = (p_count + 255u) / 256u;
    [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (sum_buf != nil) {
        encode_finalize_summary_in(enc, c, sc->_priv[RF_SC_PRIV_ERR],
                                   sc->_priv[RF_SC_PRIV_CNT], sum_buf, sum_off,
                                   p_count);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_bf_freq_sc(bm_gpu_rf *eng, id<MTLCommandBuffer> cb,
                                   BmRfScratch *sc, id<MTLBuffer> W_buf,
                                   size_t W_off, id<MTLBuffer> X_buf,
                                   size_t X_off, id<MTLBuffer> Y_buf,
                                   size_t Y_off, id<MTLBuffer> sum_buf,
                                   size_t sum_off,
                                   const bm_rf_beamform_freq_params *params,
                                   uint32_t f_start, uint32_t f_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    rf_gpu_cache *c = lazy_cache_get(eng);
    const int use_mma = (params->n_beams >= 16u && params->n_snap >= 16u &&
                         check_tg_fit(c->bf_freq_mma, 128u));
    if (!check_tg_fit(c->zero_u32, 4u) ||
        (!use_mma && !check_tg_fit(c->bf_freq_gen, 256u)) ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, RF_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, RF_SC_PRIV_CNT, 32u)) {
        return BM_ERR_MEMORY;
    }

    gpu_rf_bf_freq_p bp = {f_start,
                           f_count,
                           params->n_beams,
                           params->n_rx,
                           params->n_snap,
                           (params->flags & BM_RF_FLAG_NO_CONJ_W) ? 0u : 1u,
                           0u,
                           0u};
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    encode_zero_u32_in(enc, c, sc->_priv[RF_SC_PRIV_ERR], 1u);
    encode_zero_u32_in(enc, c, sc->_priv[RF_SC_PRIV_CNT], 4u);

    if (use_mma) {
        [enc setComputePipelineState:c->bf_freq_mma];
        [enc setBuffer:W_buf offset:W_off atIndex:0u];
        [enc setBuffer:X_buf offset:X_off atIndex:1u];
        [enc setBuffer:Y_buf offset:Y_off atIndex:2u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:3u];
        [enc setBytes:&bp length:sizeof bp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake((params->n_snap + 31u) / 32u,
                                              (params->n_beams + 31u) / 32u,
                                              f_count)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->bf_freq_gen];
        [enc setBuffer:W_buf offset:W_off atIndex:0u];
        [enc setBuffer:X_buf offset:X_off atIndex:1u];
        [enc setBuffer:Y_buf offset:Y_off atIndex:2u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:3u];
        [enc setBytes:&bp length:sizeof bp atIndex:4u];
        [enc dispatchThreads:MTLSizeMake(params->n_snap, params->n_beams,
                                         f_count)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }

    if (sum_buf != nil) {
        encode_finalize_summary_in(enc, c, sc->_priv[RF_SC_PRIV_ERR],
                                   sc->_priv[RF_SC_PRIV_CNT], sum_buf, sum_off,
                                   f_count);
    }
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_doa_sc(bm_gpu_rf *eng, id<MTLCommandBuffer> cb,
                               BmRfScratch *sc, id<MTLBuffer> X_buf,
                               size_t X_off, id<MTLBuffer> st_buf,
                               size_t st_off, id<MTLBuffer> spec_buf,
                               size_t spec_off, id<MTLBuffer> w_buf,
                               size_t w_off, id<MTLBuffer> eig_buf,
                               size_t eig_off, id<MTLBuffer> sum_buf,
                               size_t sum_off, const bm_rf_doa_params *params,
                               uint32_t b_start, uint32_t b_count)
{
    if (eng != NULL && lazy_cache_get(eng) == NULL) return BM_ERR_METAL;
    rf_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t M = params->n_rx;
    const uint32_t K = params->n_snap;
    const uint32_t G = params->n_grid;
    const int is_music = (params->method == BM_RF_DOA_MUSIC);
    const uint32_t n_q_rows = is_music ? (M - params->n_sources) : M;
    const uint32_t has_w = (!is_music && w_buf != nil) ? 1u : 0u;
    const uint32_t has_eig = (is_music && eig_buf != nil) ? 1u : 0u;
    const uint32_t max_sw = params->max_jacobi_sweeps == 0u
                                ? RF_DEFAULT_JACOBI_SWEEPS
                                : params->max_jacobi_sweeps;
    const float floor_eps =
        params->floor_eps > 0.0f ? params->floor_eps : RF_DEFAULT_FLOOR_EPS;
    const int use_cov_mma = (M >= 16u && K >= 32u &&
                             check_tg_fit(c->doa_cov_mma, 128u));
    const size_t cov_smem = (size_t)M * (size_t)M * 8u;
    const int use_herm_qr = (M >= 3u && M <= 32u);
    const uint32_t qr_sgs = (M <= 16u) ? 8u : 4u;
    const size_t qr_smem = (size_t)qr_sgs * cov_smem;
    const uint32_t jac_sgs =
        (M <= 16u) ? 4u : ((M <= 32u) ? 2u : 1u);
    const size_t jac32_smem =
        (size_t)jac_sgs * 2u * (size_t)M * (size_t)M * 8u;

    // Exact PSO threadgroup and TG SRAM checks BEFORE opening any encoder.
    if (!check_tg_fit(c->zero_u32, 4u) ||
        (!use_cov_mma && !check_tg_fit(c->doa_cov_gen, 128u)) ||
        !check_tg_fit(c->doa_cov_post, 64u) ||
        cov_smem > (size_t)eng->dev.maxThreadgroupMemoryLength ||
        (sum_buf != nil && !check_tg_fit(c->finalize_summary, 1u))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!is_music) {
        if (!check_tg_fit(c->doa_chol_inv, 64u) ||
            (has_w ? !check_tg_fit(c->doa_mvdr_w, 64u)
                   : !check_tg_fit(c->doa_spec_mma, 128u))) {
            return BM_ERR_UNSUPPORTED;
        }
    } else {
        if (use_herm_qr) {
            if (!check_tg_fit(c->doa_herm_qr, qr_sgs * 32u) ||
                qr_smem > (size_t)eng->dev.maxThreadgroupMemoryLength) {
                return BM_ERR_UNSUPPORTED;
            }
        } else if (M <= 32u) {
            if (!check_tg_fit(c->doa_jac_sg32, jac_sgs * 32u) ||
                jac32_smem > (size_t)eng->dev.maxThreadgroupMemoryLength) {
                return BM_ERR_UNSUPPORTED;
            }
        } else {
            if (!check_tg_fit(c->doa_jac_64, 64u)) return BM_ERR_UNSUPPORTED;
        }
        if (!check_tg_fit(c->doa_spec_mma, 128u)) return BM_ERR_UNSUPPORTED;
    }

    size_t r_bytes = 0u, q_bytes = 0u;
    if (mul_ov_sz((size_t)b_count, (size_t)M * (size_t)M * 8u, &r_bytes) ||
        mul_ov_sz((size_t)b_count, (size_t)n_q_rows * (size_t)M * 8u,
                  &q_bytes)) {
        return BM_ERR_RANGE;
    }
    if (!ensure_priv(sc, eng->dev, RF_SC_PRIV_ERR, 16u) ||
        !ensure_priv(sc, eng->dev, RF_SC_PRIV_CNT, 32u) ||
        !ensure_priv(sc, eng->dev, RF_SC_PRIV_SINK, 64u) ||
        !ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK1, r_bytes) ||
        !ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK2, q_bytes) ||
        (is_music && M > 32u &&
         !ensure_priv(sc, eng->dev, RF_SC_PRIV_WORK3, r_bytes))) {
        return BM_ERR_MEMORY;
    }

    gpu_rf_doa_p dp = {b_start,
                       b_count,
                       M,
                       K,
                       G,
                       params->n_sources,
                       (uint32_t)params->method,
                       (params->flags & BM_RF_FLAG_DOA_FBSS) ? 1u : 0u,
                       (params->flags & BM_RF_FLAG_PER_BIN_STEERING) ? 1u : 0u,
                       (params->flags & BM_RF_FLAG_OUT_LOG_DB) ? 1u : 0u,
                       has_w,
                       has_eig,
                       max_sw,
                       n_q_rows,
                       params->diag_load,
                       floor_eps};
    id<MTLBuffer> sink = sc->_priv[RF_SC_PRIV_SINK];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    encode_zero_u32_in(enc, c, sc->_priv[RF_SC_PRIV_ERR], 1u);
    encode_zero_u32_in(enc, c, sc->_priv[RF_SC_PRIV_CNT], 4u);

    // Step 1: Spatial Covariance R = (1/K) X X^H (+ FBSS + diag_load)
    if (use_cov_mma) {
        const uint32_t mt = (M + 31u) / 32u;
        [enc setComputePipelineState:c->doa_cov_mma];
        [enc setBuffer:X_buf offset:X_off atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:2u];
        [enc setBytes:&dp length:sizeof dp atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(mt, mt, b_count)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->doa_cov_gen];
        [enc setBuffer:X_buf offset:X_off atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:2u];
        [enc setBytes:&dp length:sizeof dp atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
    [enc setComputePipelineState:c->doa_cov_post];
    [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1] offset:0u atIndex:0u];
    [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:1u];
    [enc setBytes:&dp length:sizeof dp atIndex:2u];
    [enc setThreadgroupMemoryLength:cov_smem atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    // Step 2: MVDR Cholesky+Inv OR MUSIC Parallel Cyclic-Tournament Jacobi
    if (!is_music) {
        [enc setComputePipelineState:c->doa_chol_inv];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK2] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:2u];
        [enc setBytes:&dp length:sizeof dp atIndex:3u];
        [enc setThreadgroupMemoryLength:cov_smem atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    } else if (use_herm_qr) {
        const uint32_t tgs = (b_count + qr_sgs - 1u) / qr_sgs;
        [enc setComputePipelineState:c->doa_herm_qr];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK2] offset:0u atIndex:1u];
        [enc setBuffer:(eig_buf != nil ? eig_buf : sink)
                offset:(eig_buf != nil ? eig_off : 0u)
               atIndex:2u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_CNT] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:4u];
        [enc setBytes:&dp length:sizeof dp atIndex:5u];
        [enc setThreadgroupMemoryLength:qr_smem atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(qr_sgs * 32u, 1u, 1u)];
    } else if (M <= 32u) {
        const uint32_t tgs = (b_count + jac_sgs - 1u) / jac_sgs;
        [enc setComputePipelineState:c->doa_jac_sg32];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK2] offset:0u atIndex:1u];
        [enc setBuffer:(eig_buf != nil ? eig_buf : sink)
                offset:(eig_buf != nil ? eig_off : 0u)
               atIndex:2u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_CNT] offset:0u atIndex:3u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:4u];
        [enc setBytes:&dp length:sizeof dp atIndex:5u];
        [enc setThreadgroupMemoryLength:jac32_smem atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(jac_sgs * 32u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->doa_jac_64];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK1] offset:0u atIndex:0u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK3] offset:0u atIndex:1u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK2] offset:0u atIndex:2u];
        [enc setBuffer:(eig_buf != nil ? eig_buf : sink)
                offset:(eig_buf != nil ? eig_off : 0u)
               atIndex:3u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_CNT] offset:0u atIndex:4u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:5u];
        [enc setBytes:&dp length:sizeof dp atIndex:6u];
        [enc setThreadgroupMemoryLength:cov_smem atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake(b_count, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    // Step 3: Spectrum (+ optional MVDR Adaptive Weights)
    if (has_w) {
        [enc setComputePipelineState:c->doa_mvdr_w];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK2] offset:0u atIndex:0u];
        [enc setBuffer:st_buf offset:st_off atIndex:1u];
        [enc setBuffer:spec_buf offset:spec_off atIndex:2u];
        [enc setBuffer:w_buf offset:w_off atIndex:3u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:4u];
        [enc setBytes:&dp length:sizeof dp atIndex:5u];
        [enc setThreadgroupMemoryLength:cov_smem atIndex:0u];
        [enc dispatchThreadgroups:MTLSizeMake((G + 63u) / 64u, b_count, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->doa_spec_mma];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_WORK2] offset:0u atIndex:0u];
        [enc setBuffer:st_buf offset:st_off atIndex:1u];
        [enc setBuffer:spec_buf offset:spec_off atIndex:2u];
        [enc setBuffer:sc->_priv[RF_SC_PRIV_ERR] offset:0u atIndex:3u];
        [enc setBytes:&dp length:sizeof dp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake((G + 31u) / 32u, b_count, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    if (sum_buf != nil) {
        encode_finalize_summary_in(enc, c, sc->_priv[RF_SC_PRIV_ERR],
                                   sc->_priv[RF_SC_PRIV_CNT], sum_buf, sum_off,
                                   b_count);
    }
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB Metal _encode APIs (Per-Slot MTLSharedEvent Pool)
// ---------------------------------------------------------------------------

bm_status bm_gpu_rf_pulse_compress_f32_encode(
    bm_gpu_rf *ctx, void *cb_ptr, void *x_ptr, size_t x_off, void *ref_ptr,
    size_t ref_off, void *out_ptr, size_t out_off, void *sum_ptr,
    size_t sum_off, const bm_rf_pulse_compress_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_rf_pulse_compress_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> x_buf = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> ref_buf = (__bridge id<MTLBuffer>)ref_ptr;
        id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)out_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint32_t out_len =
            params->out_len == 0u ? params->n_samples : params->out_len;
        const size_t x_b =
            (size_t)params->batch * (size_t)params->n_samples * 8u;
        const size_t ref_b = (size_t)params->ref_len * 8u;
        const size_t out_b = (size_t)params->batch * (size_t)out_len * 8u;
        const size_t sum_b = BM_RF_SUMMARY_FLOATS * sizeof(float);
        if (!check_range(x_buf, x_off, x_b, 4u) ||
            !check_range(ref_buf, ref_off, ref_b, 4u) ||
            !check_range(out_buf, out_off, out_b, 4u) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(out_buf, out_off, out_b, ref_buf, ref_off, ref_b)) {
            return BM_ERR_ARG;
        }
        if (out_len == params->n_samples) {
            if (bufs_partial_overlap(out_buf, out_off, x_buf, x_off, x_b)) {
                return BM_ERR_ARG;
            }
        } else if (bufs_overlap(out_buf, out_off, out_b, x_buf, x_off, x_b)) {
            return BM_ERR_ARG;
        }
        if (sum_buf != nil) {
            if (bufs_overlap(sum_buf, sum_off, sum_b, out_buf, out_off, out_b) ||
                bufs_overlap(sum_buf, sum_off, sum_b, x_buf, x_off, x_b) ||
                bufs_overlap(sum_buf, sum_off, sum_b, ref_buf, ref_off, ref_b)) {
                return BM_ERR_ARG;
            }
        }

        BmRfScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_pc_sc(ctx, cb, sc, x_buf, x_off, ref_buf, ref_off, out_buf,
                          out_off, sum_buf, sum_off, params, 0u, params->batch);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_rf_range_doppler_f32_encode(
    bm_gpu_rf *ctx, void *cb_ptr, void *cpi_ptr, size_t cpi_off, void *ref_ptr,
    size_t ref_off, void *rd_ptr, size_t rd_off, void *sum_ptr, size_t sum_off,
    const bm_rf_range_doppler_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_rf_range_doppler_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> cpi_buf = (__bridge id<MTLBuffer>)cpi_ptr;
        id<MTLBuffer> ref_buf = (__bridge id<MTLBuffer>)ref_ptr;
        id<MTLBuffer> rd_buf = (__bridge id<MTLBuffer>)rd_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const int skip_pc =
            (params->flags & BM_RF_FLAG_SKIP_PULSE_COMPRESS) != 0u;
        if ((skip_pc && ref_buf != nil) || (!skip_pc && ref_buf == nil)) {
            return BM_ERR_ARG;
        }
        const uint32_t n_range =
            params->n_range == 0u ? params->n_samples : params->n_range;
        const uint32_t n_dop =
            params->n_doppler == 0u
                ? bm_rf_next_pow2(params->n_pulses, BM_RF_MIN_FFT)
                : params->n_doppler;
        const size_t cpi_b = (size_t)params->n_rx * (size_t)params->n_pulses *
                             (size_t)params->n_samples * 8u;
        const size_t ref_b = (size_t)params->ref_len * 8u;
        const size_t maps =
            params->combine == BM_RF_RD_PER_RX ? (size_t)params->n_rx : 1u;
        const size_t rd_b =
            maps * (size_t)n_dop * (size_t)n_range * sizeof(float);
        const size_t sum_b = BM_RF_SUMMARY_FLOATS * sizeof(float);
        if (!check_range(cpi_buf, cpi_off, cpi_b, 4u) ||
            (!skip_pc && !check_range(ref_buf, ref_off, ref_b, 4u)) ||
            !check_range(rd_buf, rd_off, rd_b, 4u) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {rd_buf, sum_buf};
        size_t o_offs[2] = {rd_off, sum_off};
        size_t o_lens[2] = {rd_b, sum_buf != nil ? sum_b : 0u};
        id<MTLBuffer> ins[2] = {cpi_buf, ref_buf};
        size_t i_offs[2] = {cpi_off, ref_off};
        size_t i_lens[2] = {cpi_b, !skip_pc ? ref_b : 0u};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 2, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;

        BmRfScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_rd_sc(ctx, cb, sc, cpi_buf, cpi_off, ref_buf, ref_off,
                          rd_buf, rd_off, sum_buf, sum_off, params, 0u,
                          params->n_rx, 1);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_rf_cfar2d_f32_encode(
    bm_gpu_rf *ctx, void *cb_ptr, void *power_ptr, size_t power_off,
    void *mask_ptr, size_t mask_off, void *thresh_ptr, size_t thresh_off,
    void *dets_ptr, size_t dets_off, void *det_cnt_ptr, size_t det_cnt_off,
    void *sum_ptr, size_t sum_off, const bm_rf_cfar2d_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_rf_cfar2d_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> power_buf = (__bridge id<MTLBuffer>)power_ptr;
        id<MTLBuffer> mask_buf = (__bridge id<MTLBuffer>)mask_ptr;
        id<MTLBuffer> thresh_buf = (__bridge id<MTLBuffer>)thresh_ptr;
        id<MTLBuffer> dets_buf = (__bridge id<MTLBuffer>)dets_ptr;
        id<MTLBuffer> det_cnt_buf = (__bridge id<MTLBuffer>)det_cnt_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        if (mask_buf == nil && thresh_buf == nil && dets_buf == nil &&
            det_cnt_buf == nil) {
            return BM_ERR_ARG;
        }
        if (dets_buf != nil && (det_cnt_buf == nil || params->max_dets == 0u)) {
            return BM_ERR_ARG;
        }
        const size_t cells = (size_t)params->n_maps *
                             (size_t)params->n_doppler *
                             (size_t)params->n_range;
        const size_t p_b = cells * sizeof(float);
        const size_t m_b = mask_buf != nil ? cells : 0u;
        const size_t t_b = thresh_buf != nil ? p_b : 0u;
        const size_t d_b =
            dets_buf != nil ? (size_t)params->max_dets * sizeof(bm_rf_cfar_det)
                            : 0u;
        const size_t c_b = det_cnt_buf != nil ? sizeof(uint32_t) : 0u;
        const size_t s_b = sum_buf != nil ? BM_RF_SUMMARY_FLOATS * 4u : 0u;
        if (!check_range(power_buf, power_off, p_b, 4u) ||
            (mask_buf != nil && !check_range(mask_buf, mask_off, m_b, 4u)) ||
            (thresh_buf != nil &&
             !check_range(thresh_buf, thresh_off, t_b, 4u)) ||
            (dets_buf != nil && !check_range(dets_buf, dets_off, d_b, 4u)) ||
            (det_cnt_buf != nil &&
             !check_range(det_cnt_buf, det_cnt_off, c_b, 4u)) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, s_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[5] = {mask_buf, thresh_buf, dets_buf, det_cnt_buf,
                                 sum_buf};
        size_t o_offs[5] = {mask_off, thresh_off, dets_off, det_cnt_off,
                            sum_off};
        size_t o_lens[5] = {m_b, t_b, d_b, c_b, s_b};
        id<MTLBuffer> ins[1] = {power_buf};
        size_t i_offs[1] = {power_off};
        size_t i_lens[1] = {p_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 5, ins, i_offs, i_lens,
                                  1);
        if (st != BM_OK) return st;

        BmRfScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_cfar_sc(ctx, cb, sc, power_buf, power_off, mask_buf,
                            mask_off, thresh_buf, thresh_off, dets_buf,
                            dets_off, det_cnt_buf, det_cnt_off, sum_buf,
                            sum_off, params, 0u, params->n_maps);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_rf_beamform_das_f32_encode(
    bm_gpu_rf *ctx, void *cb_ptr, void *rx_data_ptr, size_t rx_data_off,
    void *rx_pos_ptr, size_t rx_pos_off, void *pts_ptr, size_t pts_off,
    void *apod_ptr, size_t apod_off, void *out_ptr, size_t out_off,
    void *sum_ptr, size_t sum_off, const bm_rf_das_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_rf_das_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> rx_data_buf = (__bridge id<MTLBuffer>)rx_data_ptr;
        id<MTLBuffer> rx_pos_buf = (__bridge id<MTLBuffer>)rx_pos_ptr;
        id<MTLBuffer> pts_buf = (__bridge id<MTLBuffer>)pts_ptr;
        id<MTLBuffer> apod_buf = (__bridge id<MTLBuffer>)apod_ptr;
        id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)out_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const size_t el_b =
            params->signal_kind == BM_RF_SIGNAL_COMPLEX ? 8u : 4u;
        const size_t rx_b =
            (size_t)params->n_rx * (size_t)params->n_samples * el_b;
        const size_t pos_b = (size_t)params->n_rx * 3u * sizeof(float);
        const size_t pts_b = (size_t)params->n_pts * 3u * sizeof(float);
        const size_t out_b = (size_t)params->n_pts * el_b;
        const size_t apod_b =
            apod_buf == nil
                ? 0u
                : ((params->flags & BM_RF_FLAG_PER_POINT_APOD)
                       ? (size_t)params->n_pts * (size_t)params->n_rx * 4u
                       : (size_t)params->n_rx * 4u);
        const size_t sum_b = sum_buf != nil ? BM_RF_SUMMARY_FLOATS * 4u : 0u;
        if (!check_range(rx_data_buf, rx_data_off, rx_b, 4u) ||
            !check_range(rx_pos_buf, rx_pos_off, pos_b, 4u) ||
            !check_range(pts_buf, pts_off, pts_b, 4u) ||
            (apod_buf != nil && !check_range(apod_buf, apod_off, apod_b, 4u)) ||
            !check_range(out_buf, out_off, out_b, 4u) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {out_buf, sum_buf};
        size_t o_offs[2] = {out_off, sum_off};
        size_t o_lens[2] = {out_b, sum_b};
        id<MTLBuffer> ins[4] = {rx_data_buf, rx_pos_buf, pts_buf, apod_buf};
        size_t i_offs[4] = {rx_data_off, rx_pos_off, pts_off, apod_off};
        size_t i_lens[4] = {rx_b, pos_b, pts_b, apod_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 2, ins, i_offs, i_lens,
                                  4);
        if (st != BM_OK) return st;

        BmRfScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_das_sc(ctx, cb, sc, rx_data_buf, rx_data_off, rx_pos_buf,
                           rx_pos_off, pts_buf, pts_off, apod_buf, apod_off,
                           out_buf, out_off, sum_buf, sum_off, params, 0u,
                           params->n_pts, 1);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_rf_beamform_freq_f32_encode(
    bm_gpu_rf *ctx, void *cb_ptr, void *W_ptr, size_t W_off, void *X_ptr,
    size_t X_off, void *Y_ptr, size_t Y_off, void *sum_ptr, size_t sum_off,
    const bm_rf_beamform_freq_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_rf_beamform_freq_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> W_buf = (__bridge id<MTLBuffer>)W_ptr;
        id<MTLBuffer> X_buf = (__bridge id<MTLBuffer>)X_ptr;
        id<MTLBuffer> Y_buf = (__bridge id<MTLBuffer>)Y_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const size_t w_b = (size_t)params->n_freq * (size_t)params->n_beams *
                           (size_t)params->n_rx * 8u;
        const size_t x_b = (size_t)params->n_freq * (size_t)params->n_rx *
                           (size_t)params->n_snap * 8u;
        const size_t y_b = (size_t)params->n_freq * (size_t)params->n_beams *
                           (size_t)params->n_snap * 8u;
        const size_t sum_b = sum_buf != nil ? BM_RF_SUMMARY_FLOATS * 4u : 0u;
        if (!check_range(W_buf, W_off, w_b, 4u) ||
            !check_range(X_buf, X_off, x_b, 4u) ||
            !check_range(Y_buf, Y_off, y_b, 4u) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[2] = {Y_buf, sum_buf};
        size_t o_offs[2] = {Y_off, sum_off};
        size_t o_lens[2] = {y_b, sum_b};
        id<MTLBuffer> ins[2] = {W_buf, X_buf};
        size_t i_offs[2] = {W_off, X_off};
        size_t i_lens[2] = {w_b, x_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 2, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;

        BmRfScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_bf_freq_sc(ctx, cb, sc, W_buf, W_off, X_buf, X_off, Y_buf,
                               Y_off, sum_buf, sum_off, params, 0u,
                               params->n_freq);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

bm_status bm_gpu_rf_mvdr_music_f32_encode(
    bm_gpu_rf *ctx, void *cb_ptr, void *X_ptr, size_t X_off, void *st_ptr,
    size_t st_off, void *spec_ptr, size_t spec_off, void *w_ptr, size_t w_off,
    void *eig_ptr, size_t eig_off, void *sum_ptr, size_t sum_off,
    const bm_rf_doa_params *params)
{
    if (ctx == NULL || cb_ptr == NULL) return BM_ERR_ARG;
    bm_status st = bm_rf_doa_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> X_buf = (__bridge id<MTLBuffer>)X_ptr;
        id<MTLBuffer> st_buf = (__bridge id<MTLBuffer>)st_ptr;
        id<MTLBuffer> spec_buf = (__bridge id<MTLBuffer>)spec_ptr;
        id<MTLBuffer> w_buf = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> eig_buf = (__bridge id<MTLBuffer>)eig_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        if ((params->method == BM_RF_DOA_MUSIC && w_buf != nil) ||
            (params->method == BM_RF_DOA_MVDR && eig_buf != nil)) {
            return BM_ERR_ARG;
        }
        const size_t x_b = (size_t)params->n_bins * (size_t)params->n_rx *
                           (size_t)params->n_snap * 8u;
        const size_t st_bins =
            (params->flags & BM_RF_FLAG_PER_BIN_STEERING)
                ? (size_t)params->n_bins
                : 1u;
        const size_t st_b =
            st_bins * (size_t)params->n_grid * (size_t)params->n_rx * 8u;
        const size_t sp_b = (size_t)params->n_bins * (size_t)params->n_grid * 4u;
        const size_t w_b =
            w_buf != nil ? (size_t)params->n_bins * (size_t)params->n_grid *
                               (size_t)params->n_rx * 8u
                         : 0u;
        const size_t ev_b =
            eig_buf != nil ? (size_t)params->n_bins * (size_t)params->n_rx * 4u
                           : 0u;
        const size_t sum_b = sum_buf != nil ? BM_RF_SUMMARY_FLOATS * 4u : 0u;
        if (!check_range(X_buf, X_off, x_b, 4u) ||
            !check_range(st_buf, st_off, st_b, 4u) ||
            !check_range(spec_buf, spec_off, sp_b, 4u) ||
            (w_buf != nil && !check_range(w_buf, w_off, w_b, 4u)) ||
            (eig_buf != nil && !check_range(eig_buf, eig_off, ev_b, 4u)) ||
            (sum_buf != nil && !check_range(sum_buf, sum_off, sum_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {spec_buf, w_buf, eig_buf, sum_buf};
        size_t o_offs[4] = {spec_off, w_off, eig_off, sum_off};
        size_t o_lens[4] = {sp_b, w_b, ev_b, sum_b};
        id<MTLBuffer> ins[2] = {X_buf, st_buf};
        size_t i_offs[2] = {X_off, st_off};
        size_t i_lens[2] = {x_b, st_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 4, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;

        BmRfScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        st = encode_doa_sc(ctx, cb, sc, X_buf, X_off, st_buf, st_off, spec_buf,
                           spec_off, w_buf, w_off, eig_buf, eig_off, sum_buf,
                           sum_off, params, 0u, params->n_bins);
        if (st == BM_OK) {
            const uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [ctx->encode_pool recycle:sc];
        return st;
    }
}

// ---------------------------------------------------------------------------
// Public Synchronous GPU & Whole-Machine BM_RF_HETERO APIs
// ---------------------------------------------------------------------------

bm_status bm_gpu_rf_pulse_compress_f32(bm_gpu_rf *ctx, void *x_ptr,
                                       void *ref_ptr, void *out_ptr,
                                       const bm_rf_pulse_compress_params *params,
                                       bm_rf_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_rf_pulse_compress_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> x_buf = (__bridge id<MTLBuffer>)x_ptr;
        id<MTLBuffer> ref_buf = (__bridge id<MTLBuffer>)ref_ptr;
        id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)out_ptr;

        const uint32_t out_len =
            params->out_len == 0u ? params->n_samples : params->out_len;
        const size_t x_b =
            (size_t)params->batch * (size_t)params->n_samples * 8u;
        const size_t ref_b = (size_t)params->ref_len * 8u;
        const size_t out_b = (size_t)params->batch * (size_t)out_len * 8u;
        if (!check_range(x_buf, 0u, x_b, 4u) ||
            !check_range(ref_buf, 0u, ref_b, 4u) ||
            !check_range(out_buf, 0u, out_b, 4u)) {
            return BM_ERR_ARG;
        }
        if (bufs_overlap(out_buf, 0u, out_b, ref_buf, 0u, ref_b)) {
            return BM_ERR_ARG;
        }
        if (out_len == params->n_samples) {
            if (bufs_partial_overlap(out_buf, 0u, x_buf, 0u, x_b)) {
                return BM_ERR_ARG;
            }
        } else if (bufs_overlap(out_buf, 0u, out_b, x_buf, 0u, x_b)) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(x_buf) || is_private_buf(ref_buf) ||
                             is_private_buf(out_buf);
        if ((ctx->mode == BM_RF_CPU || ctx->mode == BM_RF_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t work =
            (uint64_t)params->batch * (uint64_t)params->n_samples;
        const bm_rf_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_RF_CPU) {
            return bm_cpu_rf_pulse_compress_f32(
                (const float *)x_buf.contents, (const float *)ref_buf.contents,
                (float *)out_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmRfScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, RF_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_RF_HETERO) {
            const uint64_t align = cacheline_step_u64((uint64_t)out_len * 8ull);
            const uint64_t key =
                shape_key_rf(params->batch, params->n_samples, params->n_fft,
                             params->ref_len);
            const int cal_wait = want_hetero_cal_wait(ctx, RF_OP_PC, key);
            const double frac = hetero_choose_frac(
                ctx, RF_OP_PC, key, (double)params->batch, 0.58);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_rf_pulse_compress_f32(
                    (const float *)x_buf.contents,
                    (const float *)ref_buf.contents, (float *)out_buf.contents,
                    params, info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->batch, align, frac);
            if (g > 0u && g < params->batch) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_pc_sc(ctx, cb, sc, x_buf, 0u, ref_buf, 0u, out_buf,
                                  0u, sc->_sh[RF_SC_SH_STAT], 0u, params, 0u,
                                  g);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_rf_pulse_compress_range(
                    (const float *)x_buf.contents,
                    (const float *)ref_buf.contents, (float *)out_buf.contents,
                    params, g, params->batch);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[RF_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                }
                bm_status fst = merge_err(gst, cst);
                if (fst == BM_OK) {
                    const int used_wait_ts = (sig == 0ull);
                    uint64_t lns =
                        (used_wait_ts && gpu_ns > 0.0)
                            ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns,
                                                    cpu_ns)
                            : 0ull;
                    hetero_record(ctx, RF_OP_PC, key, (double)g,
                                  (double)(params->batch - g), (uint64_t)gpu_ns,
                                  cpu_ns, lns, used_wait_ts);
                    if (info != NULL) {
                        memset(info, 0, sizeof *info);
                        info->gpu_items = g;
                        info->cpu_items = params->batch - g;
                        info->gpu_ns = gpu_ns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_pc_sc(ctx, cb, sc, x_buf, 0u, ref_buf, 0u, out_buf, 0u,
                          sc->_sh[RF_SC_SH_STAT], 0u, params, 0u,
                          params->batch);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[RF_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->batch;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_rf_range_doppler_f32(bm_gpu_rf *ctx, void *cpi_ptr,
                                      void *ref_ptr, void *rd_ptr,
                                      const bm_rf_range_doppler_params *params,
                                      bm_rf_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_rf_range_doppler_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> cpi_buf = (__bridge id<MTLBuffer>)cpi_ptr;
        id<MTLBuffer> ref_buf = (__bridge id<MTLBuffer>)ref_ptr;
        id<MTLBuffer> rd_buf = (__bridge id<MTLBuffer>)rd_ptr;

        const int skip_pc =
            (params->flags & BM_RF_FLAG_SKIP_PULSE_COMPRESS) != 0u;
        if ((skip_pc && ref_buf != nil) || (!skip_pc && ref_buf == nil)) {
            return BM_ERR_ARG;
        }
        const uint32_t n_range =
            params->n_range == 0u ? params->n_samples : params->n_range;
        const uint32_t n_dop =
            params->n_doppler == 0u
                ? bm_rf_next_pow2(params->n_pulses, BM_RF_MIN_FFT)
                : params->n_doppler;
        const size_t cpi_b = (size_t)params->n_rx * (size_t)params->n_pulses *
                             (size_t)params->n_samples * 8u;
        const size_t ref_b = (size_t)params->ref_len * 8u;
        const size_t maps =
            params->combine == BM_RF_RD_PER_RX ? (size_t)params->n_rx : 1u;
        const size_t map_el = (size_t)n_dop * (size_t)n_range;
        const size_t rd_b = maps * map_el * sizeof(float);
        if (!check_range(cpi_buf, 0u, cpi_b, 4u) ||
            (!skip_pc && !check_range(ref_buf, 0u, ref_b, 4u)) ||
            !check_range(rd_buf, 0u, rd_b, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[1] = {rd_buf};
        size_t o_offs[1] = {0u};
        size_t o_lens[1] = {rd_b};
        id<MTLBuffer> ins[2] = {cpi_buf, ref_buf};
        size_t i_offs[2] = {0u, 0u};
        size_t i_lens[2] = {cpi_b, !skip_pc ? ref_b : 0u};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 1, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;

        const int any_priv = is_private_buf(cpi_buf) ||
                             (!skip_pc && is_private_buf(ref_buf)) ||
                             is_private_buf(rd_buf);
        if ((ctx->mode == BM_RF_CPU || ctx->mode == BM_RF_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)params->n_rx *
                              (uint64_t)params->n_pulses *
                              (uint64_t)params->n_samples;
        const bm_rf_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_RF_CPU) {
            return bm_cpu_rf_range_doppler_f32(
                (const float *)cpi_buf.contents,
                !skip_pc ? (const float *)ref_buf.contents : NULL,
                (float *)rd_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmRfScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, RF_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_RF_HETERO && params->n_rx >= 2u) {
            const uint64_t align =
                params->combine == BM_RF_RD_PER_RX
                    ? cacheline_step_u64((uint64_t)map_el * 4ull)
                    : 1ull;
            const uint64_t key =
                shape_key_rf(params->n_rx, params->n_pulses, params->n_samples,
                             (uint32_t)params->combine * 8u +
                                 (uint32_t)params->output +
                                 (skip_pc ? 32u : 0u));
            const int cal_wait = want_hetero_cal_wait(ctx, RF_OP_RD, key);
            const double frac = hetero_choose_frac(
                ctx, RF_OP_RD, key, (double)params->n_rx, 0.72);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_rf_range_doppler_f32(
                    (const float *)cpi_buf.contents,
                    !skip_pc ? (const float *)ref_buf.contents : NULL,
                    (float *)rd_buf.contents, params, info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->n_rx, align, frac);
            if (g > 0u && g < params->n_rx) {
                const size_t part_floats =
                    params->combine == BM_RF_RD_COHERENT ? (2u * map_el)
                                                         : map_el;
                // Pre-allocate ALL host and GPU merge scratch BEFORE creating CB!
                if (params->combine != BM_RF_RD_PER_RX) {
                    if (ctx->het_rd_cap < part_floats) {
                        float *np = (float *)realloc(
                            ctx->het_rd_host, part_floats * sizeof(float));
                        if (np == NULL) {
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_MEMORY;
                        }
                        ctx->het_rd_host = np;
                        ctx->het_rd_cap = part_floats;
                    }
                    if (!ensure_sh(sc, ctx->dev, RF_SC_SH_HET,
                                   part_floats * sizeof(float))) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_MEMORY;
                    }
                }
                id<MTLBuffer> gpu_dst =
                    params->combine == BM_RF_RD_PER_RX ? rd_buf
                                                       : sc->_sh[RF_SC_SH_HET];
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_rd_sc(ctx, cb, sc, cpi_buf, 0u, ref_buf, 0u,
                                  gpu_dst, 0u, sc->_sh[RF_SC_SH_STAT], 0u,
                                  params, 0u, g,
                                  params->combine == BM_RF_RD_PER_RX ? 1 : 0);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                float *cpu_dst = params->combine == BM_RF_RD_PER_RX
                                     ? (float *)rd_buf.contents
                                     : ctx->het_rd_host;
                bm_status cst = bm_cpu_rf_range_doppler_rx_range(
                    (const float *)cpi_buf.contents,
                    !skip_pc ? (const float *)ref_buf.contents : NULL, cpu_dst,
                    params, g, params->n_rx,
                    params->combine == BM_RF_RD_PER_RX ? 1 : 0);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[RF_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                }
                bm_status fst = merge_err(gst, cst);
                if (fst == BM_OK && params->combine != BM_RF_RD_PER_RX) {
                    const float *gp = (const float *)gpu_dst.contents;
                    const float *cp = ctx->het_rd_host;
                    float *dst = (float *)rd_buf.contents;
                    const float lf = params->log_floor > 0.0f
                                         ? params->log_floor
                                         : RF_DEFAULT_FLOOR_EPS;
                    int nonfin = 0;
                    if (params->combine == BM_RF_RD_NONCOHERENT) {
                        for (size_t i = 0u; i < map_el; i++) {
                            float pw = gp[i] + cp[i];
                            float v = params->output == BM_RF_OUT_LOG_DB
                                          ? (10.0f * log10f(pw > lf ? pw : lf))
                                          : pw;
                            if (!isfinite(pw) || !isfinite(v)) nonfin = 1;
                            dst[i] = v;
                        }
                    } else {
                        for (size_t i = 0u; i < map_el; i++) {
                            float sr = gp[2u * i] + cp[2u * i];
                            float si = gp[2u * i + 1u] + cp[2u * i + 1u];
                            float pw = sr * sr + si * si;
                            float v = params->output == BM_RF_OUT_LOG_DB
                                          ? (10.0f * log10f(pw > lf ? pw : lf))
                                          : pw;
                            if (!isfinite(pw) || !isfinite(v)) nonfin = 1;
                            dst[i] = v;
                        }
                    }
                    if (nonfin) fst = BM_ERR_NONFINITE;
                }
                if (fst == BM_OK) {
                    const int used_wait_ts = (sig == 0ull);
                    uint64_t lns =
                        (used_wait_ts && gpu_ns > 0.0)
                            ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns,
                                                    cpu_ns)
                            : 0ull;
                    hetero_record(ctx, RF_OP_RD, key, (double)g,
                                  (double)(params->n_rx - g), (uint64_t)gpu_ns,
                                  cpu_ns, lns, used_wait_ts);
                    if (info != NULL) {
                        memset(info, 0, sizeof *info);
                        info->gpu_items = g;
                        info->cpu_items = params->n_rx - g;
                        info->gpu_ns = gpu_ns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_rd_sc(ctx, cb, sc, cpi_buf, 0u, ref_buf, 0u, rd_buf, 0u,
                          sc->_sh[RF_SC_SH_STAT], 0u, params, 0u, params->n_rx,
                          1);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[RF_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_rx;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_rf_cfar2d_f32(bm_gpu_rf *ctx, void *power_ptr, void *mask_ptr,
                               void *thresh_ptr, void *dets_ptr,
                               void *det_cnt_ptr,
                               const bm_rf_cfar2d_params *params,
                               bm_rf_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_rf_cfar2d_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> power_buf = (__bridge id<MTLBuffer>)power_ptr;
        id<MTLBuffer> mask_buf = (__bridge id<MTLBuffer>)mask_ptr;
        id<MTLBuffer> thresh_buf = (__bridge id<MTLBuffer>)thresh_ptr;
        id<MTLBuffer> dets_buf = (__bridge id<MTLBuffer>)dets_ptr;
        id<MTLBuffer> det_cnt_buf = (__bridge id<MTLBuffer>)det_cnt_ptr;

        if (mask_buf == nil && thresh_buf == nil && dets_buf == nil &&
            det_cnt_buf == nil) {
            return BM_ERR_ARG;
        }
        if (dets_buf != nil && (det_cnt_buf == nil || params->max_dets == 0u)) {
            return BM_ERR_ARG;
        }
        const size_t map_el =
            (size_t)params->n_doppler * (size_t)params->n_range;
        const size_t cells = (size_t)params->n_maps * map_el;
        const size_t p_b = cells * sizeof(float);
        const size_t m_b = mask_buf != nil ? cells : 0u;
        const size_t t_b = thresh_buf != nil ? p_b : 0u;
        const size_t d_b =
            dets_buf != nil ? (size_t)params->max_dets * sizeof(bm_rf_cfar_det)
                            : 0u;
        const size_t c_b = det_cnt_buf != nil ? sizeof(uint32_t) : 0u;
        if (!check_range(power_buf, 0u, p_b, 4u) ||
            (mask_buf != nil && !check_range(mask_buf, 0u, m_b, 4u)) ||
            (thresh_buf != nil && !check_range(thresh_buf, 0u, t_b, 4u)) ||
            (dets_buf != nil && !check_range(dets_buf, 0u, d_b, 4u)) ||
            (det_cnt_buf != nil && !check_range(det_cnt_buf, 0u, c_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[4] = {mask_buf, thresh_buf, dets_buf, det_cnt_buf};
        size_t o_offs[4] = {0u, 0u, 0u, 0u};
        size_t o_lens[4] = {m_b, t_b, d_b, c_b};
        id<MTLBuffer> ins[1] = {power_buf};
        size_t i_offs[1] = {0u};
        size_t i_lens[1] = {p_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 4, ins, i_offs, i_lens,
                                  1);
        if (st != BM_OK) return st;

        const int any_priv =
            is_private_buf(power_buf) ||
            (mask_buf != nil && is_private_buf(mask_buf)) ||
            (thresh_buf != nil && is_private_buf(thresh_buf)) ||
            (dets_buf != nil && is_private_buf(dets_buf)) ||
            (det_cnt_buf != nil && is_private_buf(det_cnt_buf));
        if ((ctx->mode == BM_RF_CPU || ctx->mode == BM_RF_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }

        const bm_rf_mode eff = resolve_mode(ctx, any_priv, (uint64_t)cells);
        if (eff == BM_RF_CPU) {
            return bm_cpu_rf_cfar2d_f32(
                (const float *)power_buf.contents,
                mask_buf != nil ? (uint8_t *)mask_buf.contents : NULL,
                thresh_buf != nil ? (float *)thresh_buf.contents : NULL,
                dets_buf != nil ? (bm_rf_cfar_det *)dets_buf.contents : NULL,
                det_cnt_buf != nil ? (uint32_t *)det_cnt_buf.contents : NULL,
                params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmRfScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, RF_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_RF_HETERO && params->n_maps >= 2u) {
            uint64_t align = 1ull;
            if (mask_buf != nil) {
                align = lcm_u64(align, cacheline_step_u64((uint64_t)map_el));
            }
            if (thresh_buf != nil) {
                align =
                    lcm_u64(align, cacheline_step_u64((uint64_t)map_el * 4ull));
            }
            const uint64_t key =
                shape_key_rf(params->n_maps, params->n_doppler, params->n_range,
                             (uint32_t)params->method * 16u + params->train_range);
            const int cal_wait = want_hetero_cal_wait(ctx, RF_OP_CFAR, key);
            const double frac = hetero_choose_frac(
                ctx, RF_OP_CFAR, key, (double)params->n_maps, 0.78);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_rf_cfar2d_f32(
                    (const float *)power_buf.contents,
                    mask_buf != nil ? (uint8_t *)mask_buf.contents : NULL,
                    thresh_buf != nil ? (float *)thresh_buf.contents : NULL,
                    dets_buf != nil ? (bm_rf_cfar_det *)dets_buf.contents
                                    : NULL,
                    det_cnt_buf != nil ? (uint32_t *)det_cnt_buf.contents
                                       : NULL,
                    params, info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->n_maps, align, frac);
            if (g > 0u && g < params->n_maps) {
                // Pre-allocate cached host dets buffer BEFORE creating CB!
                if (dets_buf != nil && params->max_dets > 0u &&
                    ctx->het_dets_cap < (size_t)params->max_dets) {
                    bm_rf_cfar_det *nd = (bm_rf_cfar_det *)realloc(
                        ctx->het_dets_host,
                        (size_t)params->max_dets * sizeof(bm_rf_cfar_det));
                    if (nd == NULL) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_MEMORY;
                    }
                    ctx->het_dets_host = nd;
                    ctx->het_dets_cap = (size_t)params->max_dets;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_cfar_sc(ctx, cb, sc, power_buf, 0u, mask_buf, 0u,
                                    thresh_buf, 0u, dets_buf, 0u,
                                    sc->_sh[RF_SC_SH_STAT], 16u,
                                    sc->_sh[RF_SC_SH_STAT], 0u, params, 0u, g);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                uint32_t cpu_det_cnt = 0u;
                bm_status cst = bm_cpu_rf_cfar2d_map_range(
                    (const float *)power_buf.contents,
                    mask_buf != nil ? (uint8_t *)mask_buf.contents : NULL,
                    thresh_buf != nil ? (float *)thresh_buf.contents : NULL,
                    dets_buf != nil ? ctx->het_dets_host : NULL, &cpu_det_cnt,
                    params, g, params->n_maps);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                uint32_t gpu_det_cnt = 0u;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[RF_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                    gpu_det_cnt =
                        ((const uint32_t *)sc->_sh[RF_SC_SH_STAT].contents)[4];
                }
                bm_status fst = merge_err(gst, cst);
                if (fst == BM_OK) {
                    const uint64_t tot_d64 =
                        (uint64_t)gpu_det_cnt + (uint64_t)cpu_det_cnt;
                    const uint32_t tot_d =
                        tot_d64 > UINT32_MAX ? UINT32_MAX : (uint32_t)tot_d64;
                    if (det_cnt_buf != nil) {
                        *((uint32_t *)det_cnt_buf.contents) = tot_d;
                    }
                    if (dets_buf != nil && gpu_det_cnt < params->max_dets &&
                        cpu_det_cnt > 0u) {
                        const uint32_t room = params->max_dets - gpu_det_cnt;
                        const uint32_t take =
                            cpu_det_cnt < room ? cpu_det_cnt : room;
                        memcpy(((bm_rf_cfar_det *)dets_buf.contents) +
                                   gpu_det_cnt,
                               ctx->het_dets_host,
                               (size_t)take * sizeof(bm_rf_cfar_det));
                    }
                    const int used_wait_ts = (sig == 0ull);
                    uint64_t lns =
                        (used_wait_ts && gpu_ns > 0.0)
                            ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns,
                                                    cpu_ns)
                            : 0ull;
                    hetero_record(ctx, RF_OP_CFAR, key, (double)g,
                                  (double)(params->n_maps - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns, used_wait_ts);
                    if (info != NULL) {
                        memset(info, 0, sizeof *info);
                        info->gpu_items = g;
                        info->cpu_items = params->n_maps - g;
                        info->det_count = tot_d;
                        info->gpu_ns = gpu_ns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        id<MTLBuffer> wr_cnt_buf =
            det_cnt_buf != nil ? det_cnt_buf : sc->_sh[RF_SC_SH_STAT];
        const size_t wr_cnt_off = det_cnt_buf != nil ? 0u : 16u;
        st = encode_cfar_sc(ctx, cb, sc, power_buf, 0u, mask_buf, 0u,
                            thresh_buf, 0u, dets_buf, 0u, wr_cnt_buf,
                            wr_cnt_off, sc->_sh[RF_SC_SH_STAT], 0u, params, 0u,
                            params->n_maps);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        uint32_t gpu_det_cnt = 0u;
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[RF_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
            if (det_cnt_buf == nil) {
                gpu_det_cnt =
                    ((const uint32_t *)sc->_sh[RF_SC_SH_STAT].contents)[4];
            } else if (!is_private_buf(det_cnt_buf)) {
                gpu_det_cnt = *((const uint32_t *)det_cnt_buf.contents);
            } else {
                gpu_det_cnt = (uint32_t)f64_to_u64_nearest((double)stat[0]);
            }
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_maps;
            info->det_count = gpu_det_cnt;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_rf_beamform_das_f32(bm_gpu_rf *ctx, void *rx_data_ptr,
                                     void *rx_pos_ptr, void *pts_ptr,
                                     void *apod_ptr, void *out_ptr,
                                     const bm_rf_das_params *params,
                                     bm_rf_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_rf_das_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> rx_data_buf = (__bridge id<MTLBuffer>)rx_data_ptr;
        id<MTLBuffer> rx_pos_buf = (__bridge id<MTLBuffer>)rx_pos_ptr;
        id<MTLBuffer> pts_buf = (__bridge id<MTLBuffer>)pts_ptr;
        id<MTLBuffer> apod_buf = (__bridge id<MTLBuffer>)apod_ptr;
        id<MTLBuffer> out_buf = (__bridge id<MTLBuffer>)out_ptr;

        const size_t el_b =
            params->signal_kind == BM_RF_SIGNAL_COMPLEX ? 8u : 4u;
        const size_t rx_b =
            (size_t)params->n_rx * (size_t)params->n_samples * el_b;
        const size_t pos_b = (size_t)params->n_rx * 3u * sizeof(float);
        const size_t pts_b = (size_t)params->n_pts * 3u * sizeof(float);
        const size_t out_b = (size_t)params->n_pts * el_b;
        const size_t apod_b =
            apod_buf == nil
                ? 0u
                : ((params->flags & BM_RF_FLAG_PER_POINT_APOD)
                       ? (size_t)params->n_pts * (size_t)params->n_rx * 4u
                       : (size_t)params->n_rx * 4u);
        if (!check_range(rx_data_buf, 0u, rx_b, 4u) ||
            !check_range(rx_pos_buf, 0u, pos_b, 4u) ||
            !check_range(pts_buf, 0u, pts_b, 4u) ||
            (apod_buf != nil && !check_range(apod_buf, 0u, apod_b, 4u)) ||
            !check_range(out_buf, 0u, out_b, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[1] = {out_buf};
        size_t o_offs[1] = {0u};
        size_t o_lens[1] = {out_b};
        id<MTLBuffer> ins[4] = {rx_data_buf, rx_pos_buf, pts_buf, apod_buf};
        size_t i_offs[4] = {0u, 0u, 0u, 0u};
        size_t i_lens[4] = {rx_b, pos_b, pts_b, apod_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 1, ins, i_offs, i_lens,
                                  4);
        if (st != BM_OK) return st;

        const int any_priv =
            is_private_buf(rx_data_buf) || is_private_buf(rx_pos_buf) ||
            is_private_buf(pts_buf) ||
            (apod_buf != nil && is_private_buf(apod_buf)) ||
            is_private_buf(out_buf);
        if ((ctx->mode == BM_RF_CPU || ctx->mode == BM_RF_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)params->n_rx * (uint64_t)params->n_pts;
        const bm_rf_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_RF_CPU) {
            return bm_cpu_rf_beamform_das_f32(
                (const float *)rx_data_buf.contents,
                (const float *)rx_pos_buf.contents,
                (const float *)pts_buf.contents,
                apod_buf != nil ? (const float *)apod_buf.contents : NULL,
                (float *)out_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmRfScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, RF_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_RF_HETERO) {
            const uint64_t align = cacheline_step_u64((uint64_t)el_b);
            const uint64_t key =
                shape_key_rf(params->n_rx, params->n_pts, params->n_samples,
                             (uint32_t)params->signal_kind * 4u +
                                 (uint32_t)params->interp);
            const int cal_wait = want_hetero_cal_wait(ctx, RF_OP_DAS, key);
            const double frac = hetero_choose_frac(
                ctx, RF_OP_DAS, key, (double)params->n_pts, 0.78);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_rf_beamform_das_f32(
                    (const float *)rx_data_buf.contents,
                    (const float *)rx_pos_buf.contents,
                    (const float *)pts_buf.contents,
                    apod_buf != nil ? (const float *)apod_buf.contents : NULL,
                    (float *)out_buf.contents, params, info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->n_pts, align, frac);
            if (g > 0u && g < params->n_pts) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                // CPU validates full rx_data finiteness in bm_cpu_rf_das_pts_range,
                // so GPU skips redundant check_rx_finite pass on HETERO hot path!
                st = encode_das_sc(ctx, cb, sc, rx_data_buf, 0u, rx_pos_buf, 0u,
                                   pts_buf, 0u, apod_buf, 0u, out_buf, 0u,
                                   sc->_sh[RF_SC_SH_STAT], 0u, params, 0u, g,
                                   0);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_rf_das_pts_range(
                    (const float *)rx_data_buf.contents,
                    (const float *)rx_pos_buf.contents,
                    (const float *)pts_buf.contents,
                    apod_buf != nil ? (const float *)apod_buf.contents : NULL,
                    (float *)out_buf.contents, params, g, params->n_pts);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[RF_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                }
                bm_status fst = merge_err(gst, cst);
                if (fst == BM_OK) {
                    const int used_wait_ts = (sig == 0ull);
                    uint64_t lns =
                        (used_wait_ts && gpu_ns > 0.0)
                            ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns,
                                                    cpu_ns)
                            : 0ull;
                    hetero_record(ctx, RF_OP_DAS, key, (double)g,
                                  (double)(params->n_pts - g), (uint64_t)gpu_ns,
                                  cpu_ns, lns, used_wait_ts);
                    if (info != NULL) {
                        memset(info, 0, sizeof *info);
                        info->gpu_items = g;
                        info->cpu_items = params->n_pts - g;
                        info->gpu_ns = gpu_ns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_das_sc(ctx, cb, sc, rx_data_buf, 0u, rx_pos_buf, 0u,
                           pts_buf, 0u, apod_buf, 0u, out_buf, 0u,
                           sc->_sh[RF_SC_SH_STAT], 0u, params, 0u,
                           params->n_pts, 1);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[RF_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_pts;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_rf_beamform_freq_f32(bm_gpu_rf *ctx, void *W_ptr, void *X_ptr,
                                      void *Y_ptr,
                                      const bm_rf_beamform_freq_params *params,
                                      bm_rf_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_rf_beamform_freq_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> W_buf = (__bridge id<MTLBuffer>)W_ptr;
        id<MTLBuffer> X_buf = (__bridge id<MTLBuffer>)X_ptr;
        id<MTLBuffer> Y_buf = (__bridge id<MTLBuffer>)Y_ptr;

        const size_t w_b = (size_t)params->n_freq * (size_t)params->n_beams *
                           (size_t)params->n_rx * 8u;
        const size_t x_b = (size_t)params->n_freq * (size_t)params->n_rx *
                           (size_t)params->n_snap * 8u;
        const size_t y_b = (size_t)params->n_freq * (size_t)params->n_beams *
                           (size_t)params->n_snap * 8u;
        if (!check_range(W_buf, 0u, w_b, 4u) ||
            !check_range(X_buf, 0u, x_b, 4u) ||
            !check_range(Y_buf, 0u, y_b, 4u)) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[1] = {Y_buf};
        size_t o_offs[1] = {0u};
        size_t o_lens[1] = {y_b};
        id<MTLBuffer> ins[2] = {W_buf, X_buf};
        size_t i_offs[2] = {0u, 0u};
        size_t i_lens[2] = {w_b, x_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 1, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;

        const int any_priv = is_private_buf(W_buf) || is_private_buf(X_buf) ||
                             is_private_buf(Y_buf);
        if ((ctx->mode == BM_RF_CPU || ctx->mode == BM_RF_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)params->n_freq *
                              (uint64_t)params->n_beams *
                              (uint64_t)params->n_rx * (uint64_t)params->n_snap;
        const bm_rf_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_RF_CPU) {
            return bm_cpu_rf_beamform_freq_f32(
                (const float *)W_buf.contents, (const float *)X_buf.contents,
                (float *)Y_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmRfScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, RF_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_RF_HETERO && params->n_freq >= 2u) {
            const uint64_t slice_b =
                (uint64_t)params->n_beams * (uint64_t)params->n_snap * 8ull;
            const uint64_t align = cacheline_step_u64(slice_b);
            const uint64_t key = shape_key_rf(params->n_freq, params->n_beams,
                                              params->n_rx, params->n_snap);
            const int cal_wait = want_hetero_cal_wait(ctx, RF_OP_BF_FREQ, key);
            const double frac = hetero_choose_frac(
                ctx, RF_OP_BF_FREQ, key, (double)params->n_freq, 0.70);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_rf_beamform_freq_f32(
                    (const float *)W_buf.contents,
                    (const float *)X_buf.contents, (float *)Y_buf.contents,
                    params, info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->n_freq, align, frac);
            if (g > 0u && g < params->n_freq) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_bf_freq_sc(ctx, cb, sc, W_buf, 0u, X_buf, 0u, Y_buf,
                                       0u, sc->_sh[RF_SC_SH_STAT], 0u, params,
                                       0u, g);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                bm_status cst = bm_cpu_rf_beamform_freq_range(
                    (const float *)W_buf.contents,
                    (const float *)X_buf.contents, (float *)Y_buf.contents,
                    params, g, params->n_freq);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[RF_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                }
                bm_status fst = merge_err(gst, cst);
                if (fst == BM_OK) {
                    const int used_wait_ts = (sig == 0ull);
                    uint64_t lns =
                        (used_wait_ts && gpu_ns > 0.0)
                            ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns,
                                                    cpu_ns)
                            : 0ull;
                    hetero_record(ctx, RF_OP_BF_FREQ, key, (double)g,
                                  (double)(params->n_freq - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns, used_wait_ts);
                    if (info != NULL) {
                        memset(info, 0, sizeof *info);
                        info->gpu_items = g;
                        info->cpu_items = params->n_freq - g;
                        info->gpu_ns = gpu_ns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_bf_freq_sc(ctx, cb, sc, W_buf, 0u, X_buf, 0u, Y_buf, 0u,
                               sc->_sh[RF_SC_SH_STAT], 0u, params, 0u,
                               params->n_freq);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[RF_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_freq;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_rf_mvdr_music_f32(bm_gpu_rf *ctx, void *X_ptr, void *st_ptr,
                                   void *spec_ptr, void *w_ptr, void *eig_ptr,
                                   const bm_rf_doa_params *params,
                                   bm_rf_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_rf_doa_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLBuffer> X_buf = (__bridge id<MTLBuffer>)X_ptr;
        id<MTLBuffer> st_buf = (__bridge id<MTLBuffer>)st_ptr;
        id<MTLBuffer> spec_buf = (__bridge id<MTLBuffer>)spec_ptr;
        id<MTLBuffer> w_buf = (__bridge id<MTLBuffer>)w_ptr;
        id<MTLBuffer> eig_buf = (__bridge id<MTLBuffer>)eig_ptr;

        if ((params->method == BM_RF_DOA_MUSIC && w_buf != nil) ||
            (params->method == BM_RF_DOA_MVDR && eig_buf != nil)) {
            return BM_ERR_ARG;
        }
        const size_t x_b = (size_t)params->n_bins * (size_t)params->n_rx *
                           (size_t)params->n_snap * 8u;
        const size_t st_bins =
            (params->flags & BM_RF_FLAG_PER_BIN_STEERING)
                ? (size_t)params->n_bins
                : 1u;
        const size_t st_b =
            st_bins * (size_t)params->n_grid * (size_t)params->n_rx * 8u;
        const size_t sp_b = (size_t)params->n_bins * (size_t)params->n_grid * 4u;
        const size_t w_b =
            w_buf != nil ? (size_t)params->n_bins * (size_t)params->n_grid *
                               (size_t)params->n_rx * 8u
                         : 0u;
        const size_t ev_b =
            eig_buf != nil ? (size_t)params->n_bins * (size_t)params->n_rx * 4u
                           : 0u;
        if (!check_range(X_buf, 0u, x_b, 4u) ||
            !check_range(st_buf, 0u, st_b, 4u) ||
            !check_range(spec_buf, 0u, sp_b, 4u) ||
            (w_buf != nil && !check_range(w_buf, 0u, w_b, 4u)) ||
            (eig_buf != nil && !check_range(eig_buf, 0u, ev_b, 4u))) {
            return BM_ERR_ARG;
        }
        id<MTLBuffer> outs[3] = {spec_buf, w_buf, eig_buf};
        size_t o_offs[3] = {0u, 0u, 0u};
        size_t o_lens[3] = {sp_b, w_b, ev_b};
        id<MTLBuffer> ins[2] = {X_buf, st_buf};
        size_t i_offs[2] = {0u, 0u};
        size_t i_lens[2] = {x_b, st_b};
        st = check_m_x_n_overlaps(outs, o_offs, o_lens, 3, ins, i_offs, i_lens,
                                  2);
        if (st != BM_OK) return st;

        const int any_priv =
            is_private_buf(X_buf) || is_private_buf(st_buf) ||
            is_private_buf(spec_buf) ||
            (w_buf != nil && is_private_buf(w_buf)) ||
            (eig_buf != nil && is_private_buf(eig_buf));
        if ((ctx->mode == BM_RF_CPU || ctx->mode == BM_RF_HETERO) && any_priv) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)params->n_bins *
                              (uint64_t)params->n_rx * (uint64_t)params->n_rx *
                              ((uint64_t)params->n_snap + (uint64_t)params->n_grid);
        const bm_rf_mode eff = resolve_mode(ctx, any_priv, work);
        if (eff == BM_RF_CPU) {
            return bm_cpu_rf_mvdr_music_f32(
                (const float *)X_buf.contents, (const float *)st_buf.contents,
                (float *)spec_buf.contents,
                w_buf != nil ? (float *)w_buf.contents : NULL,
                eig_buf != nil ? (float *)eig_buf.contents : NULL, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        BmRfScratch *sc = ctx->sync_scratch;
        if (!ensure_sh(sc, ctx->dev, RF_SC_SH_STAT, 64u)) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_MEMORY;
        }

        if (eff == BM_RF_HETERO && params->n_bins >= 2u) {
            uint64_t align = cacheline_step_u64((uint64_t)params->n_grid * 4ull);
            if (w_buf != nil) {
                align = lcm_u64(align,
                                cacheline_step_u64((uint64_t)params->n_grid *
                                                   (uint64_t)params->n_rx *
                                                   8ull));
            }
            if (eig_buf != nil) {
                align = lcm_u64(
                    align, cacheline_step_u64((uint64_t)params->n_rx * 4ull));
            }
            const uint64_t key = shape_key_rf(
                params->n_bins, params->n_rx, params->n_grid,
                ((uint32_t)params->method * 4u + (w_buf != nil ? 1u : 0u)) ^
                    (params->n_snap << 4u));
            const int cal_wait = want_hetero_cal_wait(ctx, RF_OP_DOA, key);
            const double frac = hetero_choose_frac(
                ctx, RF_OP_DOA, key, (double)params->n_bins, 0.85);
            if (frac <= 0.0 && ctx->user_split_frac == 0.0f) {
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_rf_mvdr_music_f32(
                    (const float *)X_buf.contents,
                    (const float *)st_buf.contents, (float *)spec_buf.contents,
                    w_buf != nil ? (float *)w_buf.contents : NULL,
                    eig_buf != nil ? (float *)eig_buf.contents : NULL, params,
                    info);
            }
            const uint32_t g =
                compute_aligned_gpu_count(params->n_bins, align, frac);
            if (g > 0u && g < params->n_bins) {
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                if (cb == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                st = encode_doa_sc(ctx, cb, sc, X_buf, 0u, st_buf, 0u, spec_buf,
                                   0u, w_buf, 0u, eig_buf, 0u,
                                   sc->_sh[RF_SC_SH_STAT], 0u, params, 0u, g);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_wait = (cal_wait || info != NULL);
                uint64_t sig = 0ull;
                if (!need_wait) {
                    sig = ++ctx->signal;
                    [cb encodeSignalEvent:ctx->event value:sig];
                }
                [cb commit];
                const uint64_t t_c0 = bm_cpu_now_ns();
                uint32_t cpu_sw = 0u;
                bm_status cst = bm_cpu_rf_doa_bin_range(
                    (const float *)X_buf.contents,
                    (const float *)st_buf.contents, (float *)spec_buf.contents,
                    w_buf != nil ? (float *)w_buf.contents : NULL,
                    eig_buf != nil ? (float *)eig_buf.contents : NULL, params,
                    g, params->n_bins, &cpu_sw);
                const uint64_t cpu_ns = bm_cpu_now_ns() - t_c0;
                double gpu_ns = 0.0;
                bm_status gst = BM_OK;
                if (need_wait) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gpu_ns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst == BM_OK &&
                        cb.status == MTLCommandBufferStatusError) {
                        gst = BM_ERR_GPU;
                    }
                }
                const uint64_t wall = bm_cpu_now_ns() - t_wall0;
                uint32_t gpu_sw = 0u;
                if (gst == BM_OK) {
                    const float *stat =
                        (const float *)sc->_sh[RF_SC_SH_STAT].contents;
                    gst = summary_err_to_status(stat[3]);
                    gpu_sw = (uint32_t)f64_to_u64_nearest((double)stat[0]);
                }
                bm_status fst = merge_err(gst, cst);
                if (fst == BM_OK) {
                    const int used_wait_ts = (sig == 0ull);
                    uint64_t lns =
                        (used_wait_ts && gpu_ns > 0.0)
                            ? measure_gpu_launch_ns(cb, wall, (uint64_t)gpu_ns,
                                                    cpu_ns)
                            : 0ull;
                    hetero_record(ctx, RF_OP_DOA, key, (double)g,
                                  (double)(params->n_bins - g),
                                  (uint64_t)gpu_ns, cpu_ns, lns, used_wait_ts);
                    if (info != NULL) {
                        memset(info, 0, sizeof *info);
                        info->gpu_items = g;
                        info->cpu_items = params->n_bins - g;
                        info->jacobi_sweeps = gpu_sw > cpu_sw ? gpu_sw : cpu_sw;
                        info->gpu_ns = gpu_ns;
                    }
                }
                pthread_mutex_unlock(&ctx->lock);
                return fst;
            }
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = encode_doa_sc(ctx, cb, sc, X_buf, 0u, st_buf, 0u, spec_buf, 0u,
                           w_buf, 0u, eig_buf, 0u, sc->_sh[RF_SC_SH_STAT], 0u,
                           params, 0u, params->n_bins);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gpu_ns = 0.0;
        st = commit_and_wait_locked(ctx, cb, 0, info != NULL ? &gpu_ns : NULL);
        uint32_t gpu_sw = 0u;
        if (st == BM_OK) {
            const float *stat = (const float *)sc->_sh[RF_SC_SH_STAT].contents;
            st = summary_err_to_status(stat[3]);
            gpu_sw = (uint32_t)f64_to_u64_nearest((double)stat[0]);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = params->n_bins;
            info->jacobi_sweeps = gpu_sw;
            info->gpu_ns = gpu_ns;
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
