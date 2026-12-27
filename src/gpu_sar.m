// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/sar.h>
#include <baremetal/timing.h>

// Hidden CPU range-slice workers from src/cpu_sar.c for BM_SAR_HETERO.
__attribute__((visibility("hidden"))) bm_status bm_cpu_sar_range_compress_range(
    const float *raw, const float *ref, float *out,
    const bm_sar_range_compress_params *params, uint32_t a_start,
    uint32_t a_end, double *in_e_out, double *out_e_out, double *peak_out);

__attribute__((visibility("hidden"))) bm_status bm_cpu_sar_backproject_row_range(
    const float *rc_data, const float *sensor_pos, const float *dem,
    float *slc_out, const bm_sar_backproject_params *params, uint32_t y_start,
    uint32_t y_end, int validate_shared, double *out_e_out, double *peak_out);

__attribute__((visibility("hidden"))) bm_status
bm_cpu_sar_insar_stage1_row_range(const float *slc1, const float *slc2,
                                  float *interf_out, float *coh_out,
                                  float *wrap_out,
                                  const bm_sar_insar_params *params,
                                  uint32_t y_start, uint32_t y_end,
                                  double *sum_coh_out, double *max_coh_out);

#define SAR_GPU_PI 3.14159265358979323846264338327950288
#define SAR_GPU_TWO_PI 6.28318530717958647692528676655900576
#define SAR_GPU_INV_TWO_PI 0.15915494309189533576888376337251436
#define SAR_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define SAR_HETERO_CAL_CALLS 6u
#define SAR_HETERO_RATE_WEIGHT 0.35
#define SAR_HETERO_SNAP_RATIO 1.15
#define SAR_HETERO_OH_CAP_NS 150000ull
#define SAR_HETERO_HYSTERESIS 0.015
#define SAR_HETERO_MIN_FRAC 0.08
#define SAR_HETERO_MAX_FRAC 0.96
#define SAR_RED_TG 256u
#define SAR_RED_MAX_TGS 256u
#define SAR_PGA_MAX_PART_TGS 64u
#define SAR_DEFAULT_PGA_THRESH 0.02f
#define SAR_DEFAULT_WLS_RTOL 1.0e-5f
#define SAR_DEFAULT_WEIGHT_FLOOR 1.0e-3f

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_sar_mode m)
{
    return m >= BM_SAR_AUTO && m <= BM_SAR_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range4(id<MTLBuffer> buf, size_t off, size_t bytes)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || bytes > buf.length - off) return 0;
    return 1;
}

typedef struct sar_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} sar_mtl_range;

static inline int mtl_ranges_overlap(sar_mtl_range a, sar_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static inline int mtl_partial_overlap(id<MTLBuffer> a, size_t a_off,
                                      id<MTLBuffer> b, size_t b_off,
                                      size_t len)
{
    if (a == nil || b == nil || len == 0u) return 0;
    if (a == b && a_off == b_off) return 0;
    sar_mtl_range ra = {a, a_off, len};
    sar_mtl_range rb = {b, b_off, len};
    return mtl_ranges_overlap(ra, rb);
}

static int check_mtl_overlaps(const sar_mtl_range *outs, size_t n_outs,
                              const sar_mtl_range *ins, size_t n_ins)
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

static inline bm_status check_pso_tg(id<MTLComputePipelineState> pso,
                                     uint32_t want)
{
    if (pso == nil || (uint32_t)pso.maxTotalThreadsPerThreadgroup < want) {
        return BM_ERR_UNSUPPORTED;
    }
    return BM_OK;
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

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return a > b ? a : b;
    return (a / gcd_u64(a, b)) * b;
}

static uint64_t mix_key(uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    uint64_t h = a * 0x9e3779b97f4a7c15ull;
    h ^= (b + 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2));
    h ^= (c + 0x94d049bb133111ebull + (h << 6) + (h >> 2));
    h ^= (d + 0x517cc1b727220a95ull + (h << 6) + (h >> 2));
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline uint32_t sar_dct_tw_off(uint32_t n)
{
    return (n >> 1u) - 8u;
}

static inline uint32_t rc_resolve_nfft(const bm_sar_range_compress_params *p)
{
    if (p->n_fft != 0u) return p->n_fft;
    uint32_t mx = p->n_range > p->ref_len ? p->n_range : p->ref_len;
    return bm_sar_next_pow2(mx, BM_SAR_MIN_FFT);
}

static inline uint32_t rc_resolve_outlen(const bm_sar_range_compress_params *p)
{
    return p->out_len != 0u ? p->out_len : p->n_range;
}

static void pga_resolve_win(const bm_sar_pga_params *p, uint32_t *init_h,
                            uint32_t *min_h, float *thresh)
{
    uint32_t ih = p->init_half_win != 0u ? p->init_half_win : (p->n_az >> 2u);
    if (ih < 1u) ih = 1u;
    uint32_t mh = p->min_half_win;
    if (mh == 0u) {
        mh = p->n_az >> 3u;
        if (mh > 8u) mh = 8u;
        if (mh < 2u) mh = 2u;
        if (mh > ih) mh = ih;
    }
    *init_h = ih;
    *min_h = mh;
    *thresh =
        p->win_thresh_ratio > 0.0f ? p->win_thresh_ratio : SAR_DEFAULT_PGA_THRESH;
}

// ---------------------------------------------------------------------------
// Host <-> MSL Layout-Matched Parameter & Shared State Structs
// ---------------------------------------------------------------------------

typedef struct gpu_sar_state {
    uint32_t err_flags;     // bit0 = nonfinite, bit1 = range
    uint32_t half_win;      // PGA current adaptive half-window
    uint32_t iters_used;    // PGA / InSAR WLS iteration count
    uint32_t converged;     // 0 = not converged, 1 = converged, 2 = breakdown
    uint32_t pcg_done[2];   // ping-ponged WLS-PCG stop flag
    uint32_t pad0;
    uint32_t pad1;
    float pcg_alpha[2];     // ping-ponged WLS-PCG alpha
    float pcg_beta[2];      // ping-ponged WLS-PCG beta
    float pcg_rz_hi[2];     // ping-ponged 48-bit rz
    float pcg_rz_lo[2];
    float b_norm;           // WLS-PCG ||b||_2
    float final_rel_res;    // WLS-PCG relative residual or PGA phase step RMS
    float in_scale;         // overflow-proof input scale
    float in_sq_hi;         // scaled input energy
    float in_sq_lo;
    float out_scale;        // overflow-proof output scale
    float out_sq_hi;        // scaled output energy
    float out_sq_lo;
    float peak_mag;         // max output magnitude
    float mean_coh_hi;      // InSAR sum(coherence) hi
    float mean_coh_lo;      // InSAR sum(coherence) lo
    float mean_u;           // InSAR zero-mean shift
} gpu_sar_state;

typedef struct gpu_sar_rc_p {
    uint32_t a_start;
    uint32_t a_count;
    uint32_t n_range;
    uint32_t ref_len;
    uint32_t n_fft;
    uint32_t out_len;
    uint32_t window;
    uint32_t flags; // bit0=ref_is_spec, bit1=dechirp
    uint32_t stage_m;
    uint32_t stage_rad;
    uint32_t stage_inv;
    uint32_t pad0;
} gpu_sar_rc_p;

typedef struct gpu_sar_bp_p {
    uint32_t y_start;
    uint32_t y_count;
    uint32_t nx;
    uint32_t n_az;
    uint32_t n_range;
    uint32_t interp;
    uint32_t has_dem;
    uint32_t has_fc;
    float x0, y0, z0, dx;
    float dy, r0, inv_dr, alpha_hi;
    float alpha_lo, ref_cyc_mod1, pad0, pad1;
} gpu_sar_bp_p;

typedef struct gpu_sar_ok_p {
    uint32_t n_az;
    uint32_t n_range;
    uint32_t interp;
    uint32_t rfm_only;
    uint32_t inv_dir;
    uint32_t pad0;
    float kr0, dkr, inv_dkr, dkx;
    float kxc, ky0, kx_span, r_ref;
    float r_shift, scale, pad1, pad2;
} gpu_sar_ok_p;

typedef struct gpu_sar_pga_p {
    uint32_t n_az;
    uint32_t n_range;
    uint32_t iter;
    uint32_t init_hw;
    uint32_t min_hw;
    uint32_t geo_win;
    uint32_t n_part_tgs;
    uint32_t pad0;
    float thresh_ratio;
    float inv_na;
    float m_bar;
    float inv_sum_dm2;
} gpu_sar_pga_p;

typedef struct gpu_sar_insar_p {
    uint32_t ny;
    uint32_t nx;
    uint32_t y_start;
    uint32_t y_count;
    uint32_t ml_ry;
    uint32_t ml_rx;
    uint32_t has_wrap;
    uint32_t patch;
    uint32_t npy;
    uint32_t npx;
    uint32_t cy;
    uint32_t cx;
    uint32_t iter;
    uint32_t fixed_it;
    uint32_t dct_off;
    uint32_t pad0;
    float gold_alpha;
    float w_floor;
    float wls_rtol;
    float pad1;
} gpu_sar_insar_p;

typedef struct gpu_sar_sum_p {
    uint32_t count;
    uint32_t is_cplx; // 1 = complex float2, 0 = real float
    uint32_t slot;    // 0 = input energy, 1 = output energy + peak, 2 = coh sum
    uint32_t write_summary;
    uint32_t n_tgs;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_sar_sum_p;

typedef struct gpu_sar_tr_p {
    uint32_t h;
    uint32_t w;
    uint32_t pad0;
    uint32_t pad1;
} gpu_sar_tr_p;

// ---------------------------------------------------------------------------
// Metal Shading Language Part 1: Math, Stockham FFT, Makhoul DCT, RC & TDBP
// ---------------------------------------------------------------------------

static NSString *sar_msl_part1(void)
{
    return @
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define SAR_MAX_FFT   16384u\n"
        "#define SAR_PI        3.14159265358979323846f\n"
        "#define SAR_TWO_PI    6.28318530717958647692f\n"
        "#define SAR_INV_2PI   0.15915494309189533577f\n"
        "#define SAR_SQRT1_2   0.70710678118654752440f\n"
        "#define SAR_SQRT2     1.41421356237309504880f\n"
        "#define SAR_TAY_F1    0.387482295404f\n"
        "#define SAR_TAY_F2    (-0.009564288749f)\n"
        "#define SAR_TAY_F3    0.004696303137f\n"
        "#define SAR_TAY_F4    (-0.001333991071f)\n"
        "#define SAR_TAY_IPK   0.567356367070f\n"
        "#define SAR_RED_TG    256u\n"
        "\n"
        "struct SarState {\n"
        "    uint err_flags, half_win, iters_used, converged;\n"
        "    uint pcg_done[2];\n"
        "    uint pad0, pad1;\n"
        "    float pcg_alpha[2];\n"
        "    float pcg_beta[2];\n"
        "    float pcg_rz_hi[2];\n"
        "    float pcg_rz_lo[2];\n"
        "    float b_norm, final_rel_res;\n"
        "    float in_scale, in_sq_hi, in_sq_lo;\n"
        "    float out_scale, out_sq_hi, out_sq_lo;\n"
        "    float peak_mag, mean_coh_hi, mean_coh_lo, mean_u;\n"
        "};\n"
        "struct RcP {\n"
        "    uint a_start, a_count, n_range, ref_len;\n"
        "    uint n_fft, out_len, window, flags;\n"
        "    uint stage_m, stage_rad, stage_inv, pad0;\n"
        "};\n"
        "struct BpP {\n"
        "    uint y_start, y_count, nx, n_az;\n"
        "    uint n_range, interp, has_dem, has_fc;\n"
        "    float x0, y0, z0, dx;\n"
        "    float dy, r0, inv_dr, alpha_hi;\n"
        "    float alpha_lo, ref_cyc_mod1, pad0, pad1;\n"
        "};\n"
        "struct OkP {\n"
        "    uint n_az, n_range, interp, rfm_only;\n"
        "    uint inv_dir, pad0;\n"
        "    float kr0, dkr, inv_dkr, dkx;\n"
        "    float kxc, ky0, kx_span, r_ref;\n"
        "    float r_shift, scale, pad1, pad2;\n"
        "};\n"
        "struct PgaP {\n"
        "    uint n_az, n_range, iter, init_hw;\n"
        "    uint min_hw, geo_win, n_part_tgs, pad0;\n"
        "    float thresh_ratio, inv_na, m_bar, inv_sum_dm2;\n"
        "};\n"
        "struct InsarP {\n"
        "    uint ny, nx, y_start, y_count;\n"
        "    uint ml_ry, ml_rx, has_wrap, patch;\n"
        "    uint npy, npx, cy, cx;\n"
        "    uint iter, fixed_it, dct_off, pad0;\n"
        "    float gold_alpha, w_floor, wls_rtol, pad1;\n"
        "};\n"
        "struct SumP {\n"
        "    uint count, is_cplx, slot, write_summary;\n"
        "    uint n_tgs, pad0, pad1, pad2;\n"
        "};\n"
        "struct TrP { uint h, w, pad0, pad1; };\n"
        "\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    return float2(s, (a - (s - v)) + (b - v));\n"
        "}\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = df_two_sum(a.x, b.x);\n"
        "    float2 t = df_two_sum(a.y, b.y);\n"
        "    s.y += t.x;\n"
        "    s = df_two_sum(s.x, s.y);\n"
        "    s.y += t.y;\n"
        "    return df_two_sum(s.x, s.y);\n"
        "}\n"
        "static inline float2 df_add_f(float2 a, float b) {\n"
        "    float2 s = df_two_sum(a.x, b);\n"
        "    return df_two_sum(s.x, s.y + a.y);\n"
        "}\n"
        "static inline float2 df_from_u32(uint v) {\n"
        "    return df_two_sum(float(v & 0xFFFF0000u), float(v & 0x0000FFFFu));\n"
        "}\n"
        "static inline float df_to_f(float2 a) { return a.x + a.y; }\n"
        "static inline float df_div_f(float2 a, float2 b) {\n"
        "    float q = a.x / b.x;\n"
        "    float r = (a.x - q * b.x) + (a.y - q * b.y);\n"
        "    return q + r / b.x;\n"
        "}\n"
        "static inline float safe_hypot2(float a, float b) {\n"
        "    float aa = fabs(a), ab = fabs(b);\n"
        "    float mx = max(aa, ab);\n"
        "    if (mx == 0.0f) return 0.0f;\n"
        "    float ra = aa / mx, rb = ab / mx;\n"
        "    return mx * sqrt(fma(ra, ra, rb * rb));\n"
        "}\n"
        "static inline void mark_nf(device SarState *st) {\n"
        "    atomic_fetch_or_explicit((device atomic_uint *)&st->err_flags, 1u,\n"
        "                             memory_order_relaxed);\n"
        "}\n"
        "static inline float2 ld_c32(device const float *p, ulong idx) {\n"
        "    ulong o = idx << 1ul;\n"
        "    return float2(p[o], p[o + 1ul]);\n"
        "}\n"
        "static inline void st_c32(device float *p, ulong idx, float2 v) {\n"
        "    ulong o = idx << 1ul;\n"
        "    p[o] = v.x; p[o + 1ul] = v.y;\n"
        "}\n"
        "static inline float2 cmul(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "static inline uint swz16(uint i) {\n"
        "    return i ^ (((i >> 4) ^ (i >> 8)) & 15u);\n"
        "}\n"
        "static inline float eval_win(uint kind, uint idx, uint len) {\n"
        "    if (kind == 0u || len <= 1u) return 1.0f;\n"
        "    float ph = SAR_TWO_PI * (float(idx) + 0.5f) / float(len);\n"
        "    if (kind == 1u) return 0.5f - 0.5f * precise::cos(ph);\n"
        "    if (kind == 2u) return 0.54f - 0.46f * precise::cos(ph);\n"
        "    float v = 1.0f + 2.0f * (-SAR_TAY_F1 * precise::cos(ph)\n"
        "                           + SAR_TAY_F2 * precise::cos(2.0f * ph)\n"
        "                           - SAR_TAY_F3 * precise::cos(3.0f * ph)\n"
        "                           + SAR_TAY_F4 * precise::cos(4.0f * ph));\n"
        "    return v * SAR_TAY_IPK;\n"
        "}\n"
        "static inline void radix4_b(thread float2 &x0, thread float2 &x1,\n"
        "                            thread float2 &x2, thread float2 &x3, bool inv) {\n"
        "    float2 a0 = x0 + x2, a1 = x0 - x2;\n"
        "    float2 a2 = x1 + x3, a3 = x1 - x3;\n"
        "    x0 = a0 + a2; x2 = a0 - a2;\n"
        "    if (!inv) {\n"
        "        x1 = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "        x3 = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "    } else {\n"
        "        x1 = float2(a1.x - a3.y, a1.y + a3.x);\n"
        "        x3 = float2(a1.x + a3.y, a1.y - a3.x);\n"
        "    }\n"
        "}\n"
        "static inline void tg_fft_1d(threadgroup float2 *sm, uint N, uint tid,\n"
        "                             uint tg_sz, device const float2 *tw, bool inv) {\n"
        "    const uint tw_base = SAR_MAX_FFT / N;\n"
        "    const uint tw_mask = SAR_MAX_FFT - 1u;\n"
        "    const uint q = N >> 2u;\n"
        "    uint m = 1u, shift = 0u;\n"
        "    if (tg_sz >= q) {\n"
        "        while ((m << 2u) <= N) {\n"
        "            uint step = (q >> shift) * tw_base;\n"
        "            float2 x0=0, x1=0, x2=0, x3=0;\n"
        "            uint ob = 0u;\n"
        "            if (tid < q) {\n"
        "                uint j = tid >> shift, k = tid & (m - 1u);\n"
        "                x0 = sm[swz16(tid)];\n"
        "                x1 = sm[swz16(tid + q)];\n"
        "                x2 = sm[swz16(tid + (q << 1u))];\n"
        "                x3 = sm[swz16(tid + 3u * q)];\n"
        "                if (m > 1u) {\n"
        "                    uint i1 = (k * step) & tw_mask;\n"
        "                    float2 w1 = tw[i1]; if (inv) w1.y = -w1.y;\n"
        "                    float2 w2 = cmul(w1, w1); float2 w3 = cmul(w2, w1);\n"
        "                    x1 = cmul(x1, w1); x2 = cmul(x2, w2); x3 = cmul(x3, w3);\n"
        "                }\n"
        "                radix4_b(x0, x1, x2, x3, inv);\n"
        "                ob = (j << (shift + 2u)) + k;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (tid < q) {\n"
        "                sm[swz16(ob)] = x0; sm[swz16(ob + m)] = x1;\n"
        "                sm[swz16(ob + (m << 1u))] = x2; sm[swz16(ob + 3u * m)] = x3;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            m <<= 2u; shift += 2u;\n"
        "        }\n"
        "        if (m < N) {\n"
        "            const uint hn = N >> 1u;\n"
        "            float2 a0=0,a1=0,b0=0,b1=0;\n"
        "            uint k0 = tid, k1 = tid + tg_sz;\n"
        "            if (k0 < hn) {\n"
        "                float2 x0 = sm[swz16(k0)], x1 = sm[swz16(k0 + hn)];\n"
        "                float2 w = tw[(k0 * tw_base) & tw_mask]; if (inv) w.y = -w.y;\n"
        "                x1 = cmul(x1, w); a0 = x0 + x1; a1 = x0 - x1;\n"
        "            }\n"
        "            if (k1 < hn) {\n"
        "                float2 x0 = sm[swz16(k1)], x1 = sm[swz16(k1 + hn)];\n"
        "                float2 w = tw[(k1 * tw_base) & tw_mask]; if (inv) w.y = -w.y;\n"
        "                x1 = cmul(x1, w); b0 = x0 + x1; b1 = x0 - x1;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (k0 < hn) { sm[swz16(k0)] = a0; sm[swz16(k0 + hn)] = a1; }\n"
        "            if (k1 < hn) { sm[swz16(k1)] = b0; sm[swz16(k1 + hn)] = b1; }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    // Zero-spill explicit 2-butterfly register path (q == 2 * tg_sz, e.g. N=4096, tg=512)\n"
        "    while ((m << 2u) <= N) {\n"
        "        uint step = (q >> shift) * tw_base;\n"
        "        uint id0 = tid, id1 = tid + tg_sz;\n"
        "        float2 a0=0, a1=0, a2=0, a3=0, b0=0, b1=0, b2=0, b3=0;\n"
        "        uint ob0 = 0u, ob1 = 0u;\n"
        "        if (id0 < q) {\n"
        "            uint j = id0 >> shift, k = id0 & (m - 1u);\n"
        "            a0 = sm[swz16(id0)]; a1 = sm[swz16(id0 + q)];\n"
        "            a2 = sm[swz16(id0 + (q << 1u))]; a3 = sm[swz16(id0 + 3u * q)];\n"
        "            if (m > 1u) {\n"
        "                uint i1 = (k * step) & tw_mask;\n"
        "                float2 w1 = tw[i1]; if (inv) w1.y = -w1.y;\n"
        "                float2 w2 = cmul(w1, w1); float2 w3 = cmul(w2, w1);\n"
        "                a1 = cmul(a1, w1); a2 = cmul(a2, w2); a3 = cmul(a3, w3);\n"
        "            }\n"
        "            radix4_b(a0, a1, a2, a3, inv);\n"
        "            ob0 = (j << (shift + 2u)) + k;\n"
        "        }\n"
        "        if (id1 < q) {\n"
        "            uint j = id1 >> shift, k = id1 & (m - 1u);\n"
        "            b0 = sm[swz16(id1)]; b1 = sm[swz16(id1 + q)];\n"
        "            b2 = sm[swz16(id1 + (q << 1u))]; b3 = sm[swz16(id1 + 3u * q)];\n"
        "            if (m > 1u) {\n"
        "                uint i1 = (k * step) & tw_mask;\n"
        "                float2 w1 = tw[i1]; if (inv) w1.y = -w1.y;\n"
        "                float2 w2 = cmul(w1, w1); float2 w3 = cmul(w2, w1);\n"
        "                b1 = cmul(b1, w1); b2 = cmul(b2, w2); b3 = cmul(b3, w3);\n"
        "            }\n"
        "            radix4_b(b0, b1, b2, b3, inv);\n"
        "            ob1 = (j << (shift + 2u)) + k;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (id0 < q) {\n"
        "            sm[swz16(ob0)] = a0; sm[swz16(ob0 + m)] = a1;\n"
        "            sm[swz16(ob0 + (m << 1u))] = a2; sm[swz16(ob0 + 3u * m)] = a3;\n"
        "        }\n"
        "        if (id1 < q) {\n"
        "            sm[swz16(ob1)] = b0; sm[swz16(ob1 + m)] = b1;\n"
        "            sm[swz16(ob1 + (m << 1u))] = b2; sm[swz16(ob1 + 3u * m)] = b3;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        m <<= 2u; shift += 2u;\n"
        "    }\n"
        "    if (m < N) {\n"
        "        const uint hn = N >> 1u;\n"
        "        uint k0 = tid, k1 = tid + tg_sz, k2 = tid + 2u * tg_sz, k3 = tid + 3u * tg_sz;\n"
        "        float2 p0=0,p1=0, q0=0,q1=0, r0=0,r1=0, s0=0,s1=0;\n"
        "#define TG_R2(K, Y0, Y1) do { float2 x0=sm[swz16(K)], x1=sm[swz16((K)+hn)]; \\\n"
        "            float2 w=tw[((K)*tw_base)&tw_mask]; if (inv) w.y=-w.y; \\\n"
        "            x1=cmul(x1,w); Y0=x0+x1; Y1=x0-x1; } while (0)\n"
        "        if (k0 < hn) TG_R2(k0, p0, p1);\n"
        "        if (k1 < hn) TG_R2(k1, q0, q1);\n"
        "        if (k2 < hn) TG_R2(k2, r0, r1);\n"
        "        if (k3 < hn) TG_R2(k3, s0, s1);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (k0 < hn) { sm[swz16(k0)] = p0; sm[swz16(k0 + hn)] = p1; }\n"
        "        if (k1 < hn) { sm[swz16(k1)] = q0; sm[swz16(k1 + hn)] = q1; }\n"
        "        if (k2 < hn) { sm[swz16(k2)] = r0; sm[swz16(k2 + hn)] = r1; }\n"
        "        if (k3 < hn) { sm[swz16(k3)] = s0; sm[swz16(k3 + hn)] = s1; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "#undef TG_R2\n"
        "    }\n"
        "}\n"
        "// 1-barrier-per-stage Ping-Pong Stockham FFT in TG SRAM (N <= 1024, tg_sz >= N/4)\n"
        "static inline threadgroup float2 *tg_fft_1d_pp(\n"
        "    threadgroup float2 *s0, threadgroup float2 *s1, uint N, uint tid,\n"
        "    uint tg_sz, device const float2 *tw, bool inv) {\n"
        "    const uint tw_base = SAR_MAX_FFT / N, tw_mask = SAR_MAX_FFT - 1u;\n"
        "    const uint q = N >> 2u;\n"
        "    uint m = 1u, shift = 0u;\n"
        "    threadgroup float2 *src = s0;\n"
        "    threadgroup float2 *dst = s1;\n"
        "    while ((m << 2u) <= N) {\n"
        "        uint step = (q >> shift) * tw_base;\n"
        "        if (tid < q) {\n"
        "            uint j = tid >> shift, k = tid & (m - 1u);\n"
        "            float2 x0 = src[swz16(tid)], x1 = src[swz16(tid + q)];\n"
        "            float2 x2 = src[swz16(tid + (q << 1u))], x3 = src[swz16(tid + 3u * q)];\n"
        "            if (m > 1u) {\n"
        "                uint i1 = (k * step) & tw_mask;\n"
        "                float2 w1 = tw[i1]; if (inv) w1.y = -w1.y;\n"
        "                float2 w2 = cmul(w1, w1); float2 w3 = cmul(w2, w1);\n"
        "                x1 = cmul(x1, w1); x2 = cmul(x2, w2); x3 = cmul(x3, w3);\n"
        "            }\n"
        "            radix4_b(x0, x1, x2, x3, inv);\n"
        "            uint ob = (j << (shift + 2u)) + k;\n"
        "            dst[swz16(ob)] = x0; dst[swz16(ob + m)] = x1;\n"
        "            dst[swz16(ob + (m << 1u))] = x2; dst[swz16(ob + 3u * m)] = x3;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        threadgroup float2 *sw = src; src = dst; dst = sw;\n"
        "        m <<= 2u; shift += 2u;\n"
        "    }\n"
        "    if (m < N) {\n"
        "        const uint hn = N >> 1u;\n"
        "        uint k0 = tid, k1 = tid + tg_sz;\n"
        "        if (k0 < hn) {\n"
        "            float2 x0 = src[swz16(k0)], x1 = src[swz16(k0 + hn)];\n"
        "            float2 w = tw[(k0 * tw_base) & tw_mask]; if (inv) w.y = -w.y;\n"
        "            x1 = cmul(x1, w);\n"
        "            dst[swz16(k0)] = x0 + x1; dst[swz16(k0 + hn)] = x0 - x1;\n"
        "        }\n"
        "        if (k1 < hn) {\n"
        "            float2 x0 = src[swz16(k1)], x1 = src[swz16(k1 + hn)];\n"
        "            float2 w = tw[(k1 * tw_base) & tw_mask]; if (inv) w.y = -w.y;\n"
        "            x1 = cmul(x1, w);\n"
        "            dst[swz16(k1)] = x0 + x1; dst[swz16(k1 + hn)] = x0 - x1;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        threadgroup float2 *sw = src; src = dst; dst = sw;\n"
        "    }\n"
        "    return src;\n"
        "}\n"
        "static inline void sg_fft_1d(threadgroup float2 *sm, uint N, uint sgl,\n"
        "                             device const float2 *tw, bool inv) {\n"
        "    const uint tw_base = SAR_MAX_FFT / N;\n"
        "    const uint tw_mask = SAR_MAX_FFT - 1u;\n"
        "    const uint q = N >> 2u;\n"
        "    uint m = 1u, shift = 0u;\n"
        "    while ((m << 2u) <= N) {\n"
        "        uint step = (q >> shift) * tw_base;\n"
        "        float2 a0=0,a1=0,a2=0,a3=0, b0=0,b1=0,b2=0,b3=0;\n"
        "        float2 c0=0,c1=0,c2=0,c3=0, d0=0,d1=0,d2=0,d3=0;\n"
        "        uint oa=0u, ob=0u, oc=0u, od=0u;\n"
        "#define SG_LD(ID, X0, X1, X2, X3, OB) do { \\\n"
        "            uint j=(ID)>>shift; uint k=(ID)&(m-1u); \\\n"
        "            X0=sm[swz16(ID)]; X1=sm[swz16((ID)+q)]; \\\n"
        "            X2=sm[swz16((ID)+(q<<1u))]; X3=sm[swz16((ID)+3u*q)]; \\\n"
        "            if (m > 1u) { uint i1=(k*step)&tw_mask; \\\n"
        "                float2 w1=tw[i1], w2=tw[(i1<<1u)&tw_mask], w3=tw[(3u*i1)&tw_mask]; \\\n"
        "                if (inv) { w1.y=-w1.y; w2.y=-w2.y; w3.y=-w3.y; } \\\n"
        "                X1=cmul(X1,w1); X2=cmul(X2,w2); X3=cmul(X3,w3); } \\\n"
        "            radix4_b(X0,X1,X2,X3,inv); OB=(j<<(shift+2u))+k; } while (0)\n"
        "#define SG_ST(X0, X1, X2, X3, OB) do { \\\n"
        "            sm[swz16(OB)]=X0; sm[swz16((OB)+m)]=X1; \\\n"
        "            sm[swz16((OB)+(m<<1u))]=X2; sm[swz16((OB)+3u*m)]=X3; } while (0)\n"
        "        if (sgl < q)        SG_LD(sgl,       a0,a1,a2,a3, oa);\n"
        "        if (sgl + 32u < q)  SG_LD(sgl + 32u, b0,b1,b2,b3, ob);\n"
        "        if (sgl + 64u < q)  SG_LD(sgl + 64u, c0,c1,c2,c3, oc);\n"
        "        if (sgl + 96u < q)  SG_LD(sgl + 96u, d0,d1,d2,d3, od);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sgl < q)        SG_ST(a0,a1,a2,a3, oa);\n"
        "        if (sgl + 32u < q)  SG_ST(b0,b1,b2,b3, ob);\n"
        "        if (sgl + 64u < q)  SG_ST(c0,c1,c2,c3, oc);\n"
        "        if (sgl + 96u < q)  SG_ST(d0,d1,d2,d3, od);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "#undef SG_LD\n"
        "#undef SG_ST\n"
        "        m <<= 2u; shift += 2u;\n"
        "    }\n"
        "    if (m < N) {\n"
        "        const uint hn = N >> 1u;\n"
        "        float2 p0=0,p1=0,q0=0,q1=0,r0=0,r1=0,s0=0,s1=0;\n"
        "        float2 t0=0,t1=0,u0=0,u1=0,v0=0,v1=0,z0=0,z1=0;\n"
        "#define SG_R2(K, Y0, Y1) do { float2 x0=sm[swz16(K)], x1=sm[swz16((K)+hn)]; \\\n"
        "            float2 w=tw[((K)*tw_base)&tw_mask]; if (inv) w.y=-w.y; \\\n"
        "            x1=cmul(x1,w); Y0=x0+x1; Y1=x0-x1; } while (0)\n"
        "        if (sgl < hn)        SG_R2(sgl,        p0,p1);\n"
        "        if (sgl + 32u < hn)  SG_R2(sgl + 32u,  q0,q1);\n"
        "        if (sgl + 64u < hn)  SG_R2(sgl + 64u,  r0,r1);\n"
        "        if (sgl + 96u < hn)  SG_R2(sgl + 96u,  s0,s1);\n"
        "        if (sgl + 128u < hn) SG_R2(sgl + 128u, t0,t1);\n"
        "        if (sgl + 160u < hn) SG_R2(sgl + 160u, u0,u1);\n"
        "        if (sgl + 192u < hn) SG_R2(sgl + 192u, v0,v1);\n"
        "        if (sgl + 224u < hn) SG_R2(sgl + 224u, z0,z1);\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sgl < hn)        { sm[swz16(sgl)]=p0; sm[swz16(sgl+hn)]=p1; }\n"
        "        if (sgl + 32u < hn)  { sm[swz16(sgl+32u)]=q0; sm[swz16(sgl+32u+hn)]=q1; }\n"
        "        if (sgl + 64u < hn)  { sm[swz16(sgl+64u)]=r0; sm[swz16(sgl+64u+hn)]=r1; }\n"
        "        if (sgl + 96u < hn)  { sm[swz16(sgl+96u)]=s0; sm[swz16(sgl+96u+hn)]=s1; }\n"
        "        if (sgl + 128u < hn) { sm[swz16(sgl+128u)]=t0; sm[swz16(sgl+128u+hn)]=t1; }\n"
        "        if (sgl + 160u < hn) { sm[swz16(sgl+160u)]=u0; sm[swz16(sgl+160u+hn)]=u1; }\n"
        "        if (sgl + 192u < hn) { sm[swz16(sgl+192u)]=v0; sm[swz16(sgl+192u+hn)]=v1; }\n"
        "        if (sgl + 224u < hn) { sm[swz16(sgl+224u)]=z0; sm[swz16(sgl+224u+hn)]=z1; }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "#undef SG_R2\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sar_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                         constant uint &cnt [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < cnt) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void sar_check_finite_f32(device const float *buf [[buffer(0)]],\n"
        "                                 device SarState *st [[buffer(1)]],\n"
        "                                 constant uint &cnt [[buffer(2)]],\n"
        "                                 uint gid [[thread_position_in_grid]],\n"
        "                                 uint gsz [[threads_per_grid]]) {\n"
        "    bool bad = false;\n"
        "    for (uint i = gid; i < cnt; i += gsz) {\n"
        "        if (!isfinite(buf[i])) { bad = true; break; }\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "// ---------------- Pillar 1: Range Compression & Dechirp ----------------\n"
        "kernel void sar_rc_prep_ref(\n"
        "    device const float *ref [[buffer(0)]],\n"
        "    device float2 *h_ref [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    device SarState *st [[buffer(3)]],\n"
        "    constant RcP &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    const uint nf = P.n_fft;\n"
        "    const bool is_spec = (P.flags & 1u) != 0u;\n"
        "    const bool dechirp = (P.flags & 2u) != 0u;\n"
        "    bool bad = false;\n"
        "    if (dechirp) {\n"
        "        for (uint i = tid; i < P.ref_len; i += tg_sz) {\n"
        "            float2 v = ld_c32(ref, i);\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "            float w = eval_win(P.window, i, P.ref_len);\n"
        "            h_ref[i] = float2(v.x * w, -v.y * w);\n"
        "        }\n"
        "        if (bad) mark_nf(st);\n"
        "        return;\n"
        "    }\n"
        "    if (is_spec) {\n"
        "        const float inv_n = 1.0f / float(nf);\n"
        "        for (uint i = tid; i < nf; i += tg_sz) {\n"
        "            float2 v = ld_c32(ref, i);\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "            h_ref[i] = float2(v.x * inv_n, -v.y * inv_n);\n"
        "        }\n"
        "        if (bad) mark_nf(st);\n"
        "        return;\n"
        "    }\n"
        "    for (uint i = tid; i < nf; i += tg_sz) {\n"
        "        float2 v = float2(0.0f);\n"
        "        if (i < P.ref_len) {\n"
        "            v = ld_c32(ref, i);\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "            v *= eval_win(P.window, i, P.ref_len);\n"
        "        }\n"
        "        sm[swz16(i)] = v;\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_1d(sm, nf, tid, tg_sz, tw, false);\n"
        "    const float inv_n = 1.0f / float(nf);\n"
        "    for (uint i = tid; i < nf; i += tg_sz) {\n"
        "        float2 v = sm[swz16(i)] * inv_n;\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "        h_ref[i] = float2(v.x, -v.y);\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "kernel void sar_rc_fused_tg(\n"
        "    device const float *raw [[buffer(0)]],\n"
        "    device const float2 *h_ref [[buffer(1)]],\n"
        "    device float *out [[buffer(2)]],\n"
        "    device const float2 *tw [[buffer(3)]],\n"
        "    device SarState *st [[buffer(4)]],\n"
        "    constant RcP &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.a_count) return;\n"
        "    const uint a = P.a_start + tgid;\n"
        "    const uint nf = P.n_fft;\n"
        "    const bool dechirp = (P.flags & 2u) != 0u;\n"
        "    const ulong in_base = ulong(a) * ulong(P.n_range);\n"
        "    const ulong out_base = ulong(a) * ulong(P.out_len);\n"
        "    const uint m_len = min(P.n_range, P.ref_len);\n"
        "    bool bad = false;\n"
        "    for (uint i = tid; i < nf; i += tg_sz) {\n"
        "        float2 v = float2(0.0f);\n"
        "        if (i < P.n_range) {\n"
        "            v = ld_c32(raw, in_base + i);\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "            if (dechirp) v = (i < m_len) ? cmul(v, h_ref[i]) : float2(0.0f);\n"
        "        }\n"
        "        sm[swz16(i)] = v;\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    threadgroup float2 *cur = sm;\n"
        "    if ((P.flags & 4u) != 0u) {\n"
        "        threadgroup float2 *alt = sm + nf;\n"
        "        cur = tg_fft_1d_pp(sm, alt, nf, tid, tg_sz, tw, false);\n"
        "        if (!dechirp) {\n"
        "            for (uint i = tid; i < nf; i += tg_sz) {\n"
        "                cur[swz16(i)] = cmul(cur[swz16(i)], h_ref[i]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            threadgroup float2 *nxt = (cur == sm) ? alt : sm;\n"
        "            cur = tg_fft_1d_pp(cur, nxt, nf, tid, tg_sz, tw, true);\n"
        "        }\n"
        "    } else {\n"
        "        tg_fft_1d(sm, nf, tid, tg_sz, tw, false);\n"
        "        if (!dechirp) {\n"
        "            for (uint i = tid; i < nf; i += tg_sz) {\n"
        "                sm[swz16(i)] = cmul(sm[swz16(i)], h_ref[i]);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            tg_fft_1d(sm, nf, tid, tg_sz, tw, true);\n"
        "        }\n"
        "    }\n"
        "    for (uint i = tid; i < P.out_len; i += tg_sz) {\n"
        "        float2 v = cur[swz16(i)];\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "        st_c32(out, out_base + i, v);\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "kernel void sar_rc_fused_sg(\n"
        "    device const float *raw [[buffer(0)]],\n"
        "    device const float2 *h_ref [[buffer(1)]],\n"
        "    device float *out [[buffer(2)]],\n"
        "    device const float2 *tw [[buffer(3)]],\n"
        "    device SarState *st [[buffer(4)]],\n"
        "    constant RcP &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm_all [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    const uint sg_id = tid >> 5u;\n"
        "    const uint sgl = tid & 31u;\n"
        "    const uint local_a = tgid * 4u + sg_id;\n"
        "    if (local_a >= P.a_count) return;\n"
        "    const uint a = P.a_start + local_a;\n"
        "    const uint nf = P.n_fft;\n"
        "    const bool dechirp = (P.flags & 2u) != 0u;\n"
        "    const ulong in_base = ulong(a) * ulong(P.n_range);\n"
        "    const ulong out_base = ulong(a) * ulong(P.out_len);\n"
        "    const uint m_len = min(P.n_range, P.ref_len);\n"
        "    threadgroup float2 *sm = sm_all + sg_id * nf;\n"
        "    bool bad = false;\n"
        "    for (uint i = sgl; i < nf; i += 32u) {\n"
        "        float2 v = float2(0.0f);\n"
        "        if (i < P.n_range) {\n"
        "            v = ld_c32(raw, in_base + i);\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "            if (dechirp) v = (i < m_len) ? cmul(v, h_ref[i]) : float2(0.0f);\n"
        "        }\n"
        "        sm[swz16(i)] = v;\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    sg_fft_1d(sm, nf, sgl, tw, false);\n"
        "    if (!dechirp) {\n"
        "        for (uint i = sgl; i < nf; i += 32u) {\n"
        "            sm[swz16(i)] = cmul(sm[swz16(i)], h_ref[i]);\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        sg_fft_1d(sm, nf, sgl, tw, true);\n"
        "    }\n"
        "    for (uint i = sgl; i < P.out_len; i += 32u) {\n"
        "        float2 v = sm[swz16(i)];\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) bad = true;\n"
        "        st_c32(out, out_base + i, v);\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "// Global-memory radix-4/2 fallback for n_fft = 8192 / 16384\n"
        "kernel void sar_rc_big_load(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device const float2 *h_ref [[buffer(1)]],\n"
        "    device float2 *dst [[buffer(2)]],\n"
        "    device SarState *st [[buffer(3)]],\n"
        "    constant RcP &P [[buffer(4)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint i = gid.x, k = gid.y;\n"
        "    if (i >= P.n_fft || k >= P.a_count) return;\n"
        "    const bool is_ref = (P.stage_rad == 1u);\n"
        "    const bool dechirp = (P.flags & 2u) != 0u;\n"
        "    float2 v = float2(0.0f);\n"
        "    if (is_ref) {\n"
        "        if (i < P.ref_len) {\n"
        "            v = ld_c32(src, i);\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) mark_nf(st);\n"
        "            v *= eval_win(P.window, i, P.ref_len);\n"
        "        }\n"
        "        dst[i] = v;\n"
        "    } else {\n"
        "        uint a = P.a_start + k;\n"
        "        if (i < P.n_range) {\n"
        "            v = ld_c32(src, ulong(a) * P.n_range + i);\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) mark_nf(st);\n"
        "            if (dechirp) v = (i < P.ref_len) ? cmul(v, h_ref[i]) : float2(0.0f);\n"
        "        }\n"
        "        dst[ulong(k) * P.n_fft + i] = v;\n"
        "    }\n"
        "}\n"
        "kernel void sar_fft_global_stage(\n"
        "    device const float2 *src [[buffer(0)]],\n"
        "    device float2 *dst [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    constant RcP &P [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    const uint nf = P.n_fft, m = P.stage_m, rad = P.stage_rad;\n"
        "    const uint n_bf = nf / rad;\n"
        "    uint id = gid.x, b = gid.y;\n"
        "    if (id >= n_bf || b >= P.a_count) return;\n"
        "    const bool inv = (P.stage_inv != 0u);\n"
        "    const uint tw_base = SAR_MAX_FFT / nf, tw_mask = SAR_MAX_FFT - 1u;\n"
        "    const ulong base = ulong(b) * nf;\n"
        "    const uint j = id / m, k = id & (m - 1u);\n"
        "    if (rad == 4u) {\n"
        "        const uint q = nf >> 2u;\n"
        "        float2 x0 = src[base + id], x1 = src[base + id + q];\n"
        "        float2 x2 = src[base + id + (q << 1u)], x3 = src[base + id + 3u * q];\n"
        "        if (m > 1u && k > 0u) {\n"
        "            uint step = (q / m) * tw_base;\n"
        "            uint i1 = (k * step) & tw_mask;\n"
        "            float2 w1 = tw[i1], w2 = tw[(i1 << 1u) & tw_mask], w3 = tw[(3u * i1) & tw_mask];\n"
        "            if (inv) { w1.y = -w1.y; w2.y = -w2.y; w3.y = -w3.y; }\n"
        "            x1 = cmul(x1, w1); x2 = cmul(x2, w2); x3 = cmul(x3, w3);\n"
        "        }\n"
        "        radix4_b(x0, x1, x2, x3, inv);\n"
        "        uint ob = j * (4u * m) + k;\n"
        "        dst[base + ob] = x0; dst[base + ob + m] = x1;\n"
        "        dst[base + ob + 2u * m] = x2; dst[base + ob + 3u * m] = x3;\n"
        "    } else {\n"
        "        const uint hn = nf >> 1u;\n"
        "        float2 x0 = src[base + id], x1 = src[base + id + hn];\n"
        "        if (k > 0u) {\n"
        "            float2 w = tw[(k * tw_base) & tw_mask]; if (inv) w.y = -w.y;\n"
        "            x1 = cmul(x1, w);\n"
        "        }\n"
        "        dst[base + id] = x0 + x1; dst[base + id + hn] = x0 - x1;\n"
        "    }\n"
        "}\n"
        "kernel void sar_rc_big_post(\n"
        "    device float2 *buf [[buffer(0)]],\n"
        "    device const float2 *h_ref [[buffer(1)]],\n"
        "    device float *out [[buffer(2)]],\n"
        "    device SarState *st [[buffer(3)]],\n"
        "    constant RcP &P [[buffer(4)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint i = gid.x, k = gid.y;\n"
        "    if (P.stage_rad == 0u) {\n"
        "        if (i >= P.n_fft) return;\n"
        "        float inv_n = 1.0f / float(P.n_fft);\n"
        "        float2 v = buf[i] * inv_n;\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) mark_nf(st);\n"
        "        buf[i] = float2(v.x, -v.y);\n"
        "    } else if (P.stage_rad == 1u) {\n"
        "        if (i >= P.n_fft || k >= P.a_count) return;\n"
        "        ulong idx = ulong(k) * P.n_fft + i;\n"
        "        buf[idx] = cmul(buf[idx], h_ref[i]);\n"
        "    } else {\n"
        "        if (i >= P.out_len || k >= P.a_count) return;\n"
        "        float2 v = buf[ulong(k) * P.n_fft + i];\n"
        "        if (!isfinite(v.x) || !isfinite(v.y)) mark_nf(st);\n"
        "        st_c32(out, ulong(P.a_start + k) * P.out_len + i, v);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ------------ Pillar 2: Arbitrary-Trajectory 3D TDBP ------------\n"
        "static inline float2 bp_interp(device const float *rc_k, uint nr,\n"
        "                               float u, uint mode) {\n"
        "    if (u < 0.0f || u > float(nr - 1u)) return float2(0.0f);\n"
        "    float fl = floor(u);\n"
        "    int i0 = int(clamp(fl, 0.0f, float(nr - 1u)));\n"
        "    float t = u - fl;\n"
        "    if (mode == 0u) {\n"
        "        float2 a = ld_c32(rc_k, uint(i0));\n"
        "        float2 b = (i0 + 1 < int(nr)) ? ld_c32(rc_k, uint(i0 + 1)) : float2(0.0f);\n"
        "        return fma(float2(t), b - a, a);\n"
        "    }\n"
        "    if (mode == 1u) {\n"
        "        float t2 = t * t, t3 = t2 * t;\n"
        "        float w0 = -0.5f * t + t2 - 0.5f * t3;\n"
        "        float w1 = 1.0f - 2.5f * t2 + 1.5f * t3;\n"
        "        float w2 = 0.5f * t + 2.0f * t2 - 1.5f * t3;\n"
        "        float w3 = -0.5f * t2 + 0.5f * t3;\n"
        "        float2 s = float2(0.0f);\n"
        "        if (i0 >= 1 && i0 + 2 < int(nr)) {\n"
        "            ulong b = ulong(uint(i0 - 1)) << 1ul;\n"
        "            s = fma(w0, float2(rc_k[b], rc_k[b + 1ul]), s);\n"
        "            s = fma(w1, float2(rc_k[b + 2ul], rc_k[b + 3ul]), s);\n"
        "            s = fma(w2, float2(rc_k[b + 4ul], rc_k[b + 5ul]), s);\n"
        "            s = fma(w3, float2(rc_k[b + 6ul], rc_k[b + 7ul]), s);\n"
        "        } else {\n"
        "            float ws[4] = {w0, w1, w2, w3};\n"
        "            for (int m = -1; m <= 2; m++) {\n"
        "                int idx = i0 + m;\n"
        "                if (idx >= 0 && idx < int(nr)) {\n"
        "                    s = fma(ws[m + 1], ld_c32(rc_k, uint(idx)), s);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        return s;\n"
        "    }\n"
        "    float2 s = float2(0.0f);\n"
        "    for (int m = -3; m <= 4; m++) {\n"
        "        int idx = i0 + m;\n"
        "        if (idx >= 0 && idx < int(nr)) {\n"
        "            float d = t - float(m);\n"
        "            float w = 1.0f;\n"
        "            if (fabs(d) > 1.0e-6f) {\n"
        "                float pd = SAR_PI * d;\n"
        "                float hw = 0.5f + 0.5f * precise::cos(0.25f * pd);\n"
        "                w = (precise::sin(pd) / pd) * hw;\n"
        "            }\n"
        "            s = fma(w, ld_c32(rc_k, uint(idx)), s);\n"
        "        }\n"
        "    }\n"
        "    return s;\n"
        "}\n"
        "\n"
        "static inline float2 bp_range_48(float3 p, float3 g, thread bool &bad) {\n"
        "    float2 dx = df_two_sum(p.x, -g.x);\n"
        "    float2 dy = df_two_sum(p.y, -g.y);\n"
        "    float2 dz = df_two_sum(p.z, -g.z);\n"
        "    float mx = max(fabs(dx.x), max(fabs(dy.x), fabs(dz.x)));\n"
        "    if (!isfinite(mx)) { bad = true; return float2(0.0f); }\n"
        "    if (mx == 0.0f) return float2(0.0f);\n"
        "    if (mx > 1.0e18f) {\n"
        "        float3 s = float3(dx.x, dy.x, dz.x) / mx;\n"
        "        return float2(mx * sqrt(fma(s.x, s.x, fma(s.y, s.y, s.z * s.z))), 0.0f);\n"
        "    }\n"
        "    float x2 = dx.x * dx.x, xe = fma(dx.x, dx.x, -x2);\n"
        "    float y2 = dy.x * dy.x, ye = fma(dy.x, dy.x, -y2);\n"
        "    float z2 = dz.x * dz.x, ze = fma(dz.x, dz.x, -z2);\n"
        "    float2 s1 = df_two_sum(x2, y2);\n"
        "    float2 s2 = df_two_sum(s1.x, z2);\n"
        "    float c2 = 2.0f * fma(dx.x, dx.y, fma(dy.x, dy.y, dz.x * dz.y));\n"
        "    float d2_lo = s1.y + s2.y + xe + ye + ze + c2;\n"
        "    float r_hi = sqrt(s2.x);\n"
        "    float r_lo = (r_hi > 0.0f) ? ((fma(-r_hi, r_hi, s2.x) + d2_lo) * (0.5f / r_hi)) : 0.0f;\n"
        "    return float2(r_hi, r_lo);\n"
        "}\n"
        "\n"
        "kernel void sar_bp_tiled(\n"
        "    device const float *rc_data [[buffer(0)]],\n"
        "    device const float *sensor_pos [[buffer(1)]],\n"
        "    device const float *dem [[buffer(2)]],\n"
        "    device float *slc_out [[buffer(3)]],\n"
        "    device SarState *st [[buffer(4)]],\n"
        "    constant BpP &P [[buffer(5)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 ltid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float tg_px[64], tg_py[64], tg_pz[64];\n"
        "    const uint tid = ltid.y * 16u + ltid.x;\n"
        "    const uint ry = tgid.y * 16u + ltid.y;\n"
        "    const uint x0 = tgid.x * 32u + ltid.x;\n"
        "    const uint x1 = x0 + 16u;\n"
        "    const bool a0 = (ry < P.y_count && x0 < P.nx);\n"
        "    const bool a1 = (ry < P.y_count && x1 < P.nx);\n"
        "    const uint y = P.y_start + ry;\n"
        "    const float gy = fma(float(y), P.dy, P.y0);\n"
        "    const float gx0 = fma(float(x0), P.dx, P.x0);\n"
        "    const float gx1 = fma(float(x1), P.dx, P.x0);\n"
        "    bool bad = false;\n"
        "    float gz0 = P.z0, gz1 = P.z0;\n"
        "    if (P.has_dem != 0u) {\n"
        "        if (a0) { gz0 = dem[ulong(y) * P.nx + x0]; if (!isfinite(gz0)) bad = true; }\n"
        "        if (a1) { gz1 = dem[ulong(y) * P.nx + x1]; if (!isfinite(gz1)) bad = true; }\n"
        "    }\n"
        "    float2 acc0 = float2(0.0f), acc1 = float2(0.0f);\n"
        "    const float nr_lim = float(P.n_range - 1u);\n"
        "    for (uint k0 = 0u; k0 < P.n_az; k0 += 64u) {\n"
        "        const uint bk = min(64u, P.n_az - k0);\n"
        "        if (tid < bk) {\n"
        "            ulong po = ulong(k0 + tid) * 3ul;\n"
        "            tg_px[tid] = sensor_pos[po];\n"
        "            tg_py[tid] = sensor_pos[po + 1ul];\n"
        "            tg_pz[tid] = sensor_pos[po + 2ul];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint j = 0u; j < bk; j++) {\n"
        "            float3 pk = float3(tg_px[j], tg_py[j], tg_pz[j]);\n"
        "            device const float *rc_k = rc_data + (ulong(k0 + j) * P.n_range) * 2ul;\n"
        "            if (a0) {\n"
        "                float2 r48 = bp_range_48(pk, float3(gx0, gy, gz0), bad);\n"
        "                float u = fma(r48.x - P.r0, P.inv_dr, r48.y * P.inv_dr);\n"
        "                if (u >= 0.0f && u <= nr_lim) {\n"
        "                    float2 v = bp_interp(rc_k, P.n_range, u, P.interp);\n"
        "                    if (P.has_fc != 0u) {\n"
        "                        float phi_hi = r48.x * P.alpha_hi;\n"
        "                        float phi_lo = fma(r48.x, P.alpha_hi, -phi_hi);\n"
        "                        float frac = (phi_hi - rint(phi_hi)) + phi_lo + fma(r48.x, P.alpha_lo, r48.y * P.alpha_hi) - P.ref_cyc_mod1;\n"
        "                        float ph = SAR_TWO_PI * (frac - rint(frac));\n"
        "                        float cs; float sn = sincos(ph, cs);\n"
        "                        acc0 = float2(fma(v.x, cs, fma(-v.y, sn, acc0.x)),\n"
        "                                      fma(v.x, sn, fma(v.y, cs, acc0.y)));\n"
        "                    } else { acc0 += v; }\n"
        "                }\n"
        "            }\n"
        "            if (a1) {\n"
        "                float2 r48 = bp_range_48(pk, float3(gx1, gy, gz1), bad);\n"
        "                float u = fma(r48.x - P.r0, P.inv_dr, r48.y * P.inv_dr);\n"
        "                if (u >= 0.0f && u <= nr_lim) {\n"
        "                    float2 v = bp_interp(rc_k, P.n_range, u, P.interp);\n"
        "                    if (P.has_fc != 0u) {\n"
        "                        float phi_hi = r48.x * P.alpha_hi;\n"
        "                        float phi_lo = fma(r48.x, P.alpha_hi, -phi_hi);\n"
        "                        float frac = (phi_hi - rint(phi_hi)) + phi_lo + fma(r48.x, P.alpha_lo, r48.y * P.alpha_hi) - P.ref_cyc_mod1;\n"
        "                        float ph = SAR_TWO_PI * (frac - rint(frac));\n"
        "                        float cs; float sn = sincos(ph, cs);\n"
        "                        acc1 = float2(fma(v.x, cs, fma(-v.y, sn, acc1.x)),\n"
        "                                      fma(v.x, sn, fma(v.y, cs, acc1.y)));\n"
        "                    } else { acc1 += v; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (a0) {\n"
        "        if (!isfinite(acc0.x) || !isfinite(acc0.y)) bad = true;\n"
        "        st_c32(slc_out, ulong(y) * P.nx + x0, acc0);\n"
        "    }\n"
        "    if (a1) {\n"
        "        if (!isfinite(acc1.x) || !isfinite(acc1.y)) bad = true;\n"
        "        st_c32(slc_out, ulong(y) * P.nx + x1, acc1);\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Metal Shading Language Part 2: Omega-K, PGA, InSAR & Scaled Summaries
// ---------------------------------------------------------------------------

static NSString *sar_msl_part2(void)
{
    return @
        "// ---------------- Pillar 3: Omega-K (w-k) Migration ----------------\n"
        "kernel void sar_transpose_c2c(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device SarState *st [[buffer(2)]],\n"
        "    constant TrP &P [[buffer(3)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 ltid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float2 tile[16][17];\n"
        "    uint x = tgid.x * 16u + ltid.x;\n"
        "    uint y = tgid.y * 16u + ltid.y;\n"
        "    if (y < P.h && x < P.w) {\n"
        "        float2 v = ld_c32(src, ulong(y) * P.w + x);\n"
        "        if (P.pad0 != 0u && (!isfinite(v.x) || !isfinite(v.y))) mark_nf(st);\n"
        "        tile[ltid.y][ltid.x] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint ox = tgid.y * 16u + ltid.x;\n"
        "    uint oy = tgid.x * 16u + ltid.y;\n"
        "    if (oy < P.w && ox < P.h) {\n"
        "        float2 v = tile[ltid.x][ltid.y];\n"
        "        if (P.pad1 != 0u && (!isfinite(v.x) || !isfinite(v.y))) mark_nf(st);\n"
        "        st_c32(dst, ulong(oy) * P.h + ox, v);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sar_c2c_rows(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    device SarState *st [[buffer(3)]],\n"
        "    constant OkP &P [[buffer(4)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    const uint rows = P.n_az, cols = P.n_range;\n"
        "    if (tgid >= rows) return;\n"
        "    const ulong base = ulong(tgid) * ulong(cols);\n"
        "    bool bad = false;\n"
        "    for (uint i = tid; i < cols; i += tg_sz) {\n"
        "        float2 v = ld_c32(src, base + i);\n"
        "        if (P.pad0 != 0u && (!isfinite(v.x) || !isfinite(v.y))) bad = true;\n"
        "        sm[swz16(i)] = v;\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    threadgroup float2 *cur = sm;\n"
        "    if (cols <= 1024u) {\n"
        "        cur = tg_fft_1d_pp(sm, sm + cols, cols, tid, tg_sz, tw, P.inv_dir != 0u);\n"
        "    } else {\n"
        "        tg_fft_1d(sm, cols, tid, tg_sz, tw, P.inv_dir != 0u);\n"
        "    }\n"
        "    const float sc = P.scale;\n"
        "    for (uint i = tid; i < cols; i += tg_sz) {\n"
        "        float2 v = cur[swz16(i)] * sc;\n"
        "        st_c32(dst, base + i, v);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float2 ok_interp_sm(threadgroup const float2 *sm, uint nr,\n"
        "                                  float u, uint mode) {\n"
        "    if (u < 0.0f || u > float(nr - 1u)) return float2(0.0f);\n"
        "    float fl = floor(u);\n"
        "    int i0 = int(clamp(fl, 0.0f, float(nr - 1u)));\n"
        "    float t = u - fl;\n"
        "    if (mode == 0u) {\n"
        "        float2 a = sm[swz16(uint(i0))];\n"
        "        float2 b = (i0 + 1 < int(nr)) ? sm[swz16(uint(i0 + 1))] : float2(0.0f);\n"
        "        return fma(float2(t), b - a, a);\n"
        "    }\n"
        "    if (mode == 1u) {\n"
        "        float t2 = t * t, t3 = t2 * t;\n"
        "        float ws[4] = {\n"
        "            -0.5f * t + t2 - 0.5f * t3,\n"
        "            1.0f - 2.5f * t2 + 1.5f * t3,\n"
        "            0.5f * t + 2.0f * t2 - 1.5f * t3,\n"
        "            -0.5f * t2 + 0.5f * t3\n"
        "        };\n"
        "        float2 s = float2(0.0f);\n"
        "        for (int m = -1; m <= 2; m++) {\n"
        "            int idx = i0 + m;\n"
        "            if (idx >= 0 && idx < int(nr)) s = fma(ws[m + 1], sm[swz16(uint(idx))], s);\n"
        "        }\n"
        "        return s;\n"
        "    }\n"
        "    float2 s = float2(0.0f);\n"
        "    for (int m = -3; m <= 4; m++) {\n"
        "        int idx = i0 + m;\n"
        "        if (idx >= 0 && idx < int(nr)) {\n"
        "            float d = t - float(m);\n"
        "            float w = 1.0f;\n"
        "            if (fabs(d) > 1.0e-6f) {\n"
        "                float pd = SAR_PI * d;\n"
        "                w = (precise::sin(pd) / pd) * (0.5f + 0.5f * precise::cos(0.25f * pd));\n"
        "            }\n"
        "            s = fma(w, sm[swz16(uint(idx))], s);\n"
        "        }\n"
        "    }\n"
        "    return s;\n"
        "}\n"
        "\n"
        "// Fused single-pass RFM + Stolt interpolation + Range IFFT in TG SRAM!\n"
        "kernel void sar_ok_rfm_stolt_row_ifft(\n"
        "    device float *spec [[buffer(0)]],\n"
        "    device const float2 *tw [[buffer(1)]],\n"
        "    constant OkP &P [[buffer(2)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    const uint p = tgid;\n"
        "    if (p >= P.n_az) return;\n"
        "    const uint nr = P.n_range, half_r = nr >> 1u, mask = nr - 1u;\n"
        "    const ulong base = ulong(p) * ulong(nr);\n"
        "    const float raw_kx = P.dkx * float(p);\n"
        "    const float kx = P.kxc + (raw_kx - P.kxc) - P.kx_span * rint((raw_kx - P.kxc) / P.kx_span);\n"
        "    const float kx2 = kx * kx;\n"
        "    for (uint q = tid; q < nr; q += tg_sz) {\n"
        "        int qs = (q < half_r) ? int(q) : (int(q) - int(nr));\n"
        "        float dk = P.dkr * float(qs);\n"
        "        float kr = P.kr0 + dk;\n"
        "        float2 v = float2(0.0f);\n"
        "        if (kr > 0.0f && kr * kr > kx2) {\n"
        "            float kz = sqrt(fma(kr, kr, -kx2));\n"
        "            // Rationalized kz - kr = -kx^2 / (kz + kr) eliminates cancellation!\n"
        "            float cyc = P.r_ref * (-kx2 / (kz + kr));\n"
        "            if (P.rfm_only == 0u) cyc = fma(P.r_shift, float(qs), cyc);\n"
        "            float ph_r = SAR_TWO_PI * (cyc - rint(cyc));\n"
        "            float cs; float sn = sincos(ph_r, cs);\n"
        "            float2 s = ld_c32(spec, base + q);\n"
        "            v = float2(fma(s.x, cs, -s.y * sn), fma(s.x, sn, s.y * cs));\n"
        "        }\n"
        "        uint dst_q = (P.rfm_only != 0u) ? q : ((q + half_r) & mask);\n"
        "        sm[swz16(dst_q)] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (P.rfm_only == 0u) {\n"
        "        // Zero-spill explicit register unroll (nr / tg_sz <= 8 for all nr <= 4096)\n"
        "        float2 v0=0,v1=0,v2=0,v3=0,v4=0,v5=0,v6=0,v7=0;\n"
        "#define OK_EVAL(Q, DST) do { \\\n"
        "            int qs = ((Q) < half_r) ? int(Q) : (int(Q) - int(nr)); \\\n"
        "            float dk = P.dkr * float(qs); float ky = P.ky0 + dk; \\\n"
        "            float2 vv = float2(0.0f); \\\n"
        "            if (ky > 0.0f) { \\\n"
        "                float dky = P.pad1 + dk; \\\n"
        "                float kr_s = sqrt(fma(ky, ky, kx2)); \\\n"
        "                float dkr_s = fma(dky, ky + P.kr0, kx2) / (kr_s + P.kr0); \\\n"
        "                float u_sh = fma(dkr_s, P.inv_dkr, float(half_r)); \\\n"
        "                if (u_sh >= 0.0f && u_sh <= float(nr - 1u)) { \\\n"
        "                    float2 iv = ok_interp_sm(sm, nr, u_sh, P.interp); \\\n"
        "                    float cyc = -P.r_shift * float(qs); \\\n"
        "                    float ph_r = SAR_TWO_PI * (cyc - rint(cyc)); \\\n"
        "                    float cs; float sn = sincos(ph_r, cs); \\\n"
        "                    vv = float2(fma(iv.x, cs, -iv.y * sn), fma(iv.x, sn, iv.y * cs)); \\\n"
        "                } \\\n"
        "            } DST = vv; } while (0)\n"
        "        uint q0 = tid, q1 = tid + tg_sz, q2 = tid + 2u * tg_sz, q3 = tid + 3u * tg_sz;\n"
        "        uint q4 = tid + 4u * tg_sz, q5 = tid + 5u * tg_sz, q6 = tid + 6u * tg_sz, q7 = tid + 7u * tg_sz;\n"
        "        if (q0 < nr) OK_EVAL(q0, v0);\n"
        "        if (q1 < nr) OK_EVAL(q1, v1);\n"
        "        if (q2 < nr) OK_EVAL(q2, v2);\n"
        "        if (q3 < nr) OK_EVAL(q3, v3);\n"
        "        if (q4 < nr) OK_EVAL(q4, v4);\n"
        "        if (q5 < nr) OK_EVAL(q5, v5);\n"
        "        if (q6 < nr) OK_EVAL(q6, v6);\n"
        "        if (q7 < nr) OK_EVAL(q7, v7);\n"
        "#undef OK_EVAL\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (q0 < nr) sm[swz16(q0)] = v0;\n"
        "        if (q1 < nr) sm[swz16(q1)] = v1;\n"
        "        if (q2 < nr) sm[swz16(q2)] = v2;\n"
        "        if (q3 < nr) sm[swz16(q3)] = v3;\n"
        "        if (q4 < nr) sm[swz16(q4)] = v4;\n"
        "        if (q5 < nr) sm[swz16(q5)] = v5;\n"
        "        if (q6 < nr) sm[swz16(q6)] = v6;\n"
        "        if (q7 < nr) sm[swz16(q7)] = v7;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    threadgroup float2 *cur = sm;\n"
        "    if (nr <= 1024u) {\n"
        "        cur = tg_fft_1d_pp(sm, sm + nr, nr, tid, tg_sz, tw, true);\n"
        "    } else {\n"
        "        tg_fft_1d(sm, nr, tid, tg_sz, tw, true);\n"
        "    }\n"
        "    for (uint q = tid; q < nr; q += tg_sz) {\n"
        "        st_c32(spec, base + q, cur[swz16(q)]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---------------- Pillar 4: Iterative PGA Autofocus ----------------\n"
        "kernel void sar_pga_peak_prof_4(\n"
        "    device const float2 *W [[buffer(0)]],\n"
        "    device uint *peak_ix [[buffer(1)]],\n"
        "    device float2 *part_prof [[buffer(2)]],\n"
        "    constant PgaP &P [[buffer(3)]],\n"
        "    threadgroup float *sm_p [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.n_part_tgs) return;\n"
        "    threadgroup float s_max[16];\n"
        "    threadgroup uint s_idx[16];\n"
        "    const uint na = P.n_az, mask = na - 1u;\n"
        "    const uint sgl = tid & 31u, sg_id = tid >> 5u, n_sg = tg_sz >> 5u;\n"
        "    const uint a0 = tid, a1 = tid + tg_sz, a2 = tid + 2u * tg_sz, a3 = tid + 3u * tg_sz;\n"
        "    float2 p0=0, p1=0, p2=0, p3=0;\n"
        "    for (uint r = tgid; r < P.n_range; r += P.n_part_tgs) {\n"
        "        device const float2 *row = W + ulong(r) * ulong(na);\n"
        "        float bp = -1.0f; uint ba = 0u;\n"
        "        for (uint a = tid; a < na; a += tg_sz) {\n"
        "            float2 v = row[a];\n"
        "            float pv = fma(v.x, v.x, v.y * v.y);\n"
        "            sm_p[a] = pv;\n"
        "            if (pv > bp || (pv == bp && a < ba)) { bp = pv; ba = a; }\n"
        "        }\n"
        "        float smx = simd_max(bp);\n"
        "        uint win_a = simd_min((bp == smx) ? ba : 0xFFFFFFFFu);\n"
        "        if (sgl == 0u) { s_max[sg_id] = smx; s_idx[sg_id] = win_a; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float gp = s_max[0]; uint ga = s_idx[0];\n"
        "            for (uint s = 1u; s < n_sg; s++) {\n"
        "                if (s_max[s] > gp || (s_max[s] == gp && s_idx[s] < ga)) {\n"
        "                    gp = s_max[s]; ga = s_idx[s];\n"
        "                }\n"
        "            }\n"
        "            s_idx[0] = ga;\n"
        "            peak_ix[r] = ga;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint pk = s_idx[0];\n"
        "        if (a0 < na) p0 = df_add_f(p0, sm_p[(a0 + pk) & mask]);\n"
        "        if (a1 < na) p1 = df_add_f(p1, sm_p[(a1 + pk) & mask]);\n"
        "        if (a2 < na) p2 = df_add_f(p2, sm_p[(a2 + pk) & mask]);\n"
        "        if (a3 < na) p3 = df_add_f(p3, sm_p[(a3 + pk) & mask]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    device float2 *my_prof = part_prof + ulong(tgid) * ulong(na);\n"
        "    if (a0 < na) my_prof[a0] = p0;\n"
        "    if (a1 < na) my_prof[a1] = p1;\n"
        "    if (a2 < na) my_prof[a2] = p2;\n"
        "    if (a3 < na) my_prof[a3] = p3;\n"
        "}\n"
        "\n"
        "kernel void sar_pga_peak_prof(\n"
        "    device const float2 *W [[buffer(0)]],\n"
        "    device uint *peak_ix [[buffer(1)]],\n"
        "    device float2 *part_prof [[buffer(2)]],\n"
        "    constant PgaP &P [[buffer(3)]],\n"
        "    threadgroup float *sm_p [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.n_part_tgs) return;\n"
        "    threadgroup float s_max[32];\n"
        "    threadgroup uint s_idx[32];\n"
        "    const uint na = P.n_az, mask = na - 1u;\n"
        "    const uint sgl = tid & 31u, sg_id = tid >> 5u, n_sg = tg_sz >> 5u;\n"
        "    const uint a0 = tid, a1 = tid + tg_sz, a2 = tid + 2u * tg_sz, a3 = tid + 3u * tg_sz;\n"
        "    const uint a4 = tid + 4u * tg_sz, a5 = tid + 5u * tg_sz, a6 = tid + 6u * tg_sz, a7 = tid + 7u * tg_sz;\n"
        "    float2 p0=0,p1=0,p2=0,p3=0,p4=0,p5=0,p6=0,p7=0;\n"
        "    for (uint r = tgid; r < P.n_range; r += P.n_part_tgs) {\n"
        "        device const float2 *row = W + ulong(r) * ulong(na);\n"
        "        float bp = -1.0f; uint ba = 0u;\n"
        "        for (uint a = tid; a < na; a += tg_sz) {\n"
        "            float2 v = row[a];\n"
        "            float pv = fma(v.x, v.x, v.y * v.y);\n"
        "            sm_p[a] = pv;\n"
        "            if (pv > bp || (pv == bp && a < ba)) { bp = pv; ba = a; }\n"
        "        }\n"
        "        float smx = simd_max(bp);\n"
        "        uint win_a = simd_min((bp == smx) ? ba : 0xFFFFFFFFu);\n"
        "        if (sgl == 0u) { s_max[sg_id] = smx; s_idx[sg_id] = win_a; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float gp = s_max[0]; uint ga = s_idx[0];\n"
        "            for (uint s = 1u; s < n_sg; s++) {\n"
        "                if (s_max[s] > gp || (s_max[s] == gp && s_idx[s] < ga)) {\n"
        "                    gp = s_max[s]; ga = s_idx[s];\n"
        "                }\n"
        "            }\n"
        "            s_idx[0] = ga;\n"
        "            peak_ix[r] = ga;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint pk = s_idx[0];\n"
        "        if (a0 < na) p0 = df_add_f(p0, sm_p[(a0 + pk) & mask]);\n"
        "        if (a1 < na) p1 = df_add_f(p1, sm_p[(a1 + pk) & mask]);\n"
        "        if (a2 < na) p2 = df_add_f(p2, sm_p[(a2 + pk) & mask]);\n"
        "        if (a3 < na) p3 = df_add_f(p3, sm_p[(a3 + pk) & mask]);\n"
        "        if (a4 < na) p4 = df_add_f(p4, sm_p[(a4 + pk) & mask]);\n"
        "        if (a5 < na) p5 = df_add_f(p5, sm_p[(a5 + pk) & mask]);\n"
        "        if (a6 < na) p6 = df_add_f(p6, sm_p[(a6 + pk) & mask]);\n"
        "        if (a7 < na) p7 = df_add_f(p7, sm_p[(a7 + pk) & mask]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    device float2 *my_prof = part_prof + ulong(tgid) * ulong(na);\n"
        "    if (a0 < na) my_prof[a0] = p0;\n"
        "    if (a1 < na) my_prof[a1] = p1;\n"
        "    if (a2 < na) my_prof[a2] = p2;\n"
        "    if (a3 < na) my_prof[a3] = p3;\n"
        "    if (a4 < na) my_prof[a4] = p4;\n"
        "    if (a5 < na) my_prof[a5] = p5;\n"
        "    if (a6 < na) my_prof[a6] = p6;\n"
        "    if (a7 < na) my_prof[a7] = p7;\n"
        "}\n"
        "\n"
        "kernel void sar_pga_choose_win(\n"
        "    device const float2 *part_prof [[buffer(0)]],\n"
        "    device float *prof_sum [[buffer(1)]],\n"
        "    device SarState *st [[buffer(2)]],\n"
        "    constant PgaP &P [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    const uint na = P.n_az;\n"
        "    if (P.geo_win != 0u) {\n"
        "        if (tid == 0u) {\n"
        "            uint hw = (P.iter < 31u) ? (P.init_hw >> P.iter) : P.min_hw;\n"
        "            st->half_win = max(hw, P.min_hw);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    for (uint a = tid; a < na; a += tg_sz) {\n"
        "        float2 acc = float2(0.0f);\n"
        "        for (uint t = 0u; t < P.n_part_tgs; t++) {\n"
        "            acc = df_add(acc, part_prof[ulong(t) * ulong(na) + a]);\n"
        "        }\n"
        "        prof_sum[a] = df_to_f(acc);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint prev_hw = (P.iter == 0u) ? P.init_hw : st->half_win;\n"
        "        float p_peak = prof_sum[0];\n"
        "        uint half_a = na >> 1u, q1 = na >> 2u, q3 = q1 + half_a;\n"
        "        float2 fl_acc = float2(0.0f);\n"
        "        for (uint a = q1; a < q3; a++) fl_acc = df_add_f(fl_acc, prof_sum[a]);\n"
        "        float p_floor = df_to_f(fl_acc) / float(q3 - q1);\n"
        "        float thr = max(P.thresh_ratio * p_peak, 3.0f * p_floor);\n"
        "        uint h_cap = (P.iter == 0u) ? P.init_hw\n"
        "                     : ((prev_hw > P.min_hw) ? ((prev_hw * 4u) / 5u) : P.min_hw);\n"
        "        if (P.iter > 0u && h_cap == prev_hw && h_cap > P.min_hw) h_cap--;\n"
        "        h_cap = max(h_cap, P.min_hw);\n"
        "        uint h_floor = (P.iter < 31u) ? (P.init_hw >> P.iter) : P.min_hw;\n"
        "        h_floor = max(h_floor, P.min_hw);\n"
        "        uint h_meas = h_floor;\n"
        "        if (p_peak > 0.0f) {\n"
        "            for (uint d = h_cap; d >= 1u; d--) {\n"
        "                float sym = 0.5f * (prof_sum[d] + prof_sum[na - d]);\n"
        "                if (sym > thr) { h_meas = (3u * d + 1u) >> 1u; break; }\n"
        "                if (d == 1u) break;\n"
        "            }\n"
        "        }\n"
        "        st->half_win = min(prev_hw, min(h_cap, max(h_meas, h_floor)));\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sar_pga_cross_4(\n"
        "    device const float2 *W [[buffer(0)]],\n"
        "    device const uint *peak_ix [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    device float4 *part_cross [[buffer(3)]],\n"
        "    device const SarState *st [[buffer(4)]],\n"
        "    constant PgaP &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.n_part_tgs) return;\n"
        "    const uint na = P.n_az, half_a = na >> 1u, mask = na - 1u;\n"
        "    const uint hw = st->half_win;\n"
        "    const uint m0 = tid, m1 = tid + tg_sz, m2 = tid + 2u * tg_sz, m3 = tid + 3u * tg_sz;\n"
        "    float2 r0=0,i0=0, r1=0,i1=0, r2=0,i2=0, r3=0,i3=0;\n"
        "#define PGA_ACC4(CUR, M, RR, II) do { \\\n"
        "        float2 g0 = (CUR)[swz16(((M) + half_a) & mask)]; \\\n"
        "        float2 g1 = (CUR)[swz16(((M) + 1u + half_a) & mask)]; \\\n"
        "        RR = df_add_f(RR, fma(g1.x, g0.x, g1.y * g0.y)); \\\n"
        "        II = df_add_f(II, fma(g1.y, g0.x, -g1.x * g0.y)); } while (0)\n"
        "    for (uint r = tgid; r < P.n_range; r += P.n_part_tgs) {\n"
        "        device const float2 *row = W + ulong(r) * ulong(na);\n"
        "        uint pk = peak_ix[r];\n"
        "        for (uint a = tid; a < na; a += tg_sz) {\n"
        "            uint dist = (a <= half_a) ? a : (na - a);\n"
        "            sm[swz16(a)] = (dist <= hw) ? row[(a + pk) & mask] : float2(0.0f);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        threadgroup float2 *cur = sm;\n"
        "        if (na <= 1024u) {\n"
        "            cur = tg_fft_1d_pp(sm, sm + na, na, tid, tg_sz, tw, false);\n"
        "        } else {\n"
        "            tg_fft_1d(sm, na, tid, tg_sz, tw, false);\n"
        "        }\n"
        "        if (m0 + 1u < na) PGA_ACC4(cur, m0, r0, i0);\n"
        "        if (m1 + 1u < na) PGA_ACC4(cur, m1, r1, i1);\n"
        "        if (m2 + 1u < na) PGA_ACC4(cur, m2, r2, i2);\n"
        "        if (m3 + 1u < na) PGA_ACC4(cur, m3, r3, i3);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "#undef PGA_ACC4\n"
        "    device float4 *my_c = part_cross + ulong(tgid) * ulong(na);\n"
        "    if (m0 < na) my_c[m0] = float4(r0.x, r0.y, i0.x, i0.y);\n"
        "    if (m1 < na) my_c[m1] = float4(r1.x, r1.y, i1.x, i1.y);\n"
        "    if (m2 < na) my_c[m2] = float4(r2.x, r2.y, i2.x, i2.y);\n"
        "    if (m3 < na) my_c[m3] = float4(r3.x, r3.y, i3.x, i3.y);\n"
        "}\n"
        "\n"
        "kernel void sar_pga_cross(\n"
        "    device const float2 *W [[buffer(0)]],\n"
        "    device const uint *peak_ix [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    device float4 *part_cross [[buffer(3)]],\n"
        "    device const SarState *st [[buffer(4)]],\n"
        "    constant PgaP &P [[buffer(5)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.n_part_tgs) return;\n"
        "    const uint na = P.n_az, half_a = na >> 1u, mask = na - 1u;\n"
        "    const uint hw = st->half_win;\n"
        "    const uint m0 = tid, m1 = tid + tg_sz, m2 = tid + 2u * tg_sz, m3 = tid + 3u * tg_sz;\n"
        "    const uint m4 = tid + 4u * tg_sz, m5 = tid + 5u * tg_sz, m6 = tid + 6u * tg_sz, m7 = tid + 7u * tg_sz;\n"
        "    float2 r0=0,i0=0, r1=0,i1=0, r2=0,i2=0, r3=0,i3=0;\n"
        "    float2 r4=0,i4=0, r5=0,i5=0, r6=0,i6=0, r7=0,i7=0;\n"
        "#define PGA_ACC(M, RR, II) do { \\\n"
        "        float2 g0 = sm[swz16(((M) + half_a) & mask)]; \\\n"
        "        float2 g1 = sm[swz16(((M) + 1u + half_a) & mask)]; \\\n"
        "        RR = df_add_f(RR, fma(g1.x, g0.x, g1.y * g0.y)); \\\n"
        "        II = df_add_f(II, fma(g1.y, g0.x, -g1.x * g0.y)); } while (0)\n"
        "    for (uint r = tgid; r < P.n_range; r += P.n_part_tgs) {\n"
        "        device const float2 *row = W + ulong(r) * ulong(na);\n"
        "        uint pk = peak_ix[r];\n"
        "        for (uint a = tid; a < na; a += tg_sz) {\n"
        "            uint dist = (a <= half_a) ? a : (na - a);\n"
        "            sm[swz16(a)] = (dist <= hw) ? row[(a + pk) & mask] : float2(0.0f);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_fft_1d(sm, na, tid, tg_sz, tw, false);\n"
        "        if (m0 + 1u < na) PGA_ACC(m0, r0, i0);\n"
        "        if (m1 + 1u < na) PGA_ACC(m1, r1, i1);\n"
        "        if (m2 + 1u < na) PGA_ACC(m2, r2, i2);\n"
        "        if (m3 + 1u < na) PGA_ACC(m3, r3, i3);\n"
        "        if (m4 + 1u < na) PGA_ACC(m4, r4, i4);\n"
        "        if (m5 + 1u < na) PGA_ACC(m5, r5, i5);\n"
        "        if (m6 + 1u < na) PGA_ACC(m6, r6, i6);\n"
        "        if (m7 + 1u < na) PGA_ACC(m7, r7, i7);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "#undef PGA_ACC\n"
        "    device float4 *my_c = part_cross + ulong(tgid) * ulong(na);\n"
        "    if (m0 < na) my_c[m0] = float4(r0.x, r0.y, i0.x, i0.y);\n"
        "    if (m1 < na) my_c[m1] = float4(r1.x, r1.y, i1.x, i1.y);\n"
        "    if (m2 < na) my_c[m2] = float4(r2.x, r2.y, i2.x, i2.y);\n"
        "    if (m3 < na) my_c[m3] = float4(r3.x, r3.y, i3.x, i3.y);\n"
        "    if (m4 < na) my_c[m4] = float4(r4.x, r4.y, i4.x, i4.y);\n"
        "    if (m5 < na) my_c[m5] = float4(r5.x, r5.y, i5.x, i5.y);\n"
        "    if (m6 < na) my_c[m6] = float4(r6.x, r6.y, i6.x, i6.y);\n"
        "    if (m7 < na) my_c[m7] = float4(r7.x, r7.y, i7.x, i7.y);\n"
        "}\n"
        "\n"
        "kernel void sar_pga_integrate(\n"
        "    device const float4 *part_cross [[buffer(0)]],\n"
        "    device float *phi_step [[buffer(1)]],\n"
        "    device float2 *phi_tot [[buffer(2)]],\n"
        "    device float2 *comp_cs [[buffer(3)]],\n"
        "    device SarState *st [[buffer(4)]],\n"
        "    constant PgaP &P [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    threadgroup float2 s_red[8];\n"
        "    threadgroup float s_scalar[2];\n"
        "    const uint na = P.n_az, half_a = na >> 1u, mask = na - 1u;\n"
        "    if (P.iter == 0u) {\n"
        "        for (uint m = tid; m < na; m += tg_sz) phi_tot[m] = float2(0.0f);\n"
        "    }\n"
        "    for (uint m = tid; m < na; m += tg_sz) {\n"
        "        float dphi = 0.0f;\n"
        "        if (m + 1u < na) {\n"
        "            float2 ar = float2(0.0f), ai = float2(0.0f);\n"
        "            for (uint t = 0u; t < P.n_part_tgs; t++) {\n"
        "                float4 c = part_cross[ulong(t) * ulong(na) + m];\n"
        "                ar = df_add(ar, c.xy);\n"
        "                ai = df_add(ai, c.zw);\n"
        "            }\n"
        "            float cr = df_to_f(ar), ci = df_to_f(ai);\n"
        "            dphi = (cr == 0.0f && ci == 0.0f) ? 0.0f : atan2(ci, cr);\n"
        "        }\n"
        "        phi_step[m] = dphi;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float2 cur = float2(0.0f);\n"
        "        float2 sum_p = float2(0.0f);\n"
        "        float prev_d = phi_step[0];\n"
        "        phi_step[0] = 0.0f;\n"
        "        for (uint m = 1u; m < na; m++) {\n"
        "            float next_d = phi_step[m];\n"
        "            cur = df_add_f(cur, prev_d);\n"
        "            float cv = df_to_f(cur);\n"
        "            phi_step[m] = cv;\n"
        "            sum_p = df_add_f(sum_p, cv);\n"
        "            prev_d = next_d;\n"
        "        }\n"
        "        s_scalar[0] = df_to_f(sum_p) * P.inv_na;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    const float mean_p = s_scalar[0];\n"
        "    float2 num_s = float2(0.0f);\n"
        "    for (uint m = tid; m < na; m += tg_sz) {\n"
        "        num_s = df_add_f(num_s, (float(m) - P.m_bar) * (phi_step[m] - mean_p));\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float2 o = float2(simd_shuffle_down(num_s.x, off), simd_shuffle_down(num_s.y, off));\n"
        "        num_s = df_add(num_s, o);\n"
        "    }\n"
        "    if ((tid & 31u) == 0u) s_red[tid >> 5u] = num_s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float2 g = s_red[0];\n"
        "        for (uint s = 1u; s < 8u; s++) g = df_add(g, s_red[s]);\n"
        "        s_scalar[1] = df_to_f(g) * P.inv_sum_dm2;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const float slope = s_scalar[1];\n"
        "    float2 sq = float2(0.0f);\n"
        "    bool bad = !isfinite(mean_p) || !isfinite(slope);\n"
        "    for (uint m = tid; m < na; m += tg_sz) {\n"
        "        float dp = (phi_step[m] - mean_p) - slope * (float(m) - P.m_bar);\n"
        "        if (!isfinite(dp)) bad = true;\n"
        "        sq = df_add_f(sq, dp * dp);\n"
        "        phi_tot[m] = df_add_f(phi_tot[m], dp);\n"
        "        float cs; float sn = sincos(-dp, cs);\n"
        "        uint k = (m + half_a) & mask;\n"
        "        comp_cs[k] = float2(cs * P.inv_na, sn * P.inv_na);\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float2 o = float2(simd_shuffle_down(sq.x, off), simd_shuffle_down(sq.y, off));\n"
        "        sq = df_add(sq, o);\n"
        "    }\n"
        "    if ((tid & 31u) == 0u) s_red[tid >> 5u] = sq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float2 g = s_red[0];\n"
        "        for (uint s = 1u; s < 8u; s++) g = df_add(g, s_red[s]);\n"
        "        float rms = sqrt(max(0.0f, df_to_f(g) * P.inv_na));\n"
        "        if (!isfinite(rms)) mark_nf(st);\n"
        "        st->final_rel_res = rms;\n"
        "        st->iters_used = P.iter + 1u;\n"
        "        st->converged = (rms < 0.05f) ? 1u : 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sar_pga_compensate(\n"
        "    device float2 *W [[buffer(0)]],\n"
        "    device const float2 *comp_cs [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    constant PgaP &P [[buffer(3)]],\n"
        "    threadgroup float2 *sm [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.n_range) return;\n"
        "    const uint na = P.n_az;\n"
        "    device float2 *row = W + ulong(tgid) * ulong(na);\n"
        "    for (uint a = tid; a < na; a += tg_sz) sm[swz16(a)] = row[a];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    threadgroup float2 *cur = sm;\n"
        "    if (na <= 1024u) {\n"
        "        threadgroup float2 *alt = sm + na;\n"
        "        cur = tg_fft_1d_pp(sm, alt, na, tid, tg_sz, tw, false);\n"
        "        for (uint k = tid; k < na; k += tg_sz) cur[swz16(k)] = cmul(cur[swz16(k)], comp_cs[k]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        cur = tg_fft_1d_pp(cur, (cur == sm) ? alt : sm, na, tid, tg_sz, tw, true);\n"
        "    } else {\n"
        "        tg_fft_1d(sm, na, tid, tg_sz, tw, false);\n"
        "        for (uint k = tid; k < na; k += tg_sz) sm[swz16(k)] = cmul(sm[swz16(k)], comp_cs[k]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_fft_1d(sm, na, tid, tg_sz, tw, true);\n"
        "    }\n"
        "    for (uint a = tid; a < na; a += tg_sz) row[a] = cur[swz16(a)];\n"
        "}\n"
        "\n"
        "kernel void sar_pga_copy_phase(\n"
        "    device const float2 *phi_tot [[buffer(0)]],\n"
        "    device float *phase_err_out [[buffer(1)]],\n"
        "    constant uint &na [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid >= na) return;\n"
        "    uint half_a = na >> 1u;\n"
        "    uint k = (gid + half_a) & (na - 1u);\n"
        "    phase_err_out[k] = df_to_f(phi_tot[gid]);\n"
        "}\n"
        "\n"
        "// ---------------- Pillar 5: InSAR Coherence, Goldstein & DCT-WLS ----------------\n"
        "static inline float wrap_ph(float d) {\n"
        "    return d - SAR_TWO_PI * rint(d * SAR_INV_2PI);\n"
        "}\n"
        "kernel void sar_insar_stage1(\n"
        "    device const float *slc1 [[buffer(0)]],\n"
        "    device const float *slc2 [[buffer(1)]],\n"
        "    device float *interf [[buffer(2)]],\n"
        "    device float *coh [[buffer(3)]],\n"
        "    device float *wrap [[buffer(4)]],\n"
        "    device SarState *st [[buffer(5)]],\n"
        "    constant InsarP &P [[buffer(6)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, ry = gid.y;\n"
        "    if (x >= P.nx || ry >= P.y_count) return;\n"
        "    uint y = P.y_start + ry;\n"
        "    ulong idx = ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    bool bad = false;\n"
        "    if (P.ml_ry == 0u && P.ml_rx == 0u) {\n"
        "        float2 a = ld_c32(slc1, idx), b = ld_c32(slc2, idx);\n"
        "        if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(b.x) || !isfinite(b.y)) bad = true;\n"
        "        float re = fma(a.x, b.x, a.y * b.y);\n"
        "        float im = fma(a.y, b.x, -a.x * b.y);\n"
        "        if (!isfinite(re) || !isfinite(im)) bad = true;\n"
        "        st_c32(interf, idx, float2(re, im));\n"
        "        float ma = max(fabs(a.x), fabs(a.y)), mb = max(fabs(b.x), fabs(b.y));\n"
        "        coh[idx] = (ma > 0.0f && mb > 0.0f) ? 1.0f : 0.0f;\n"
        "        if (P.has_wrap != 0u) wrap[idx] = (re == 0.0f && im == 0.0f) ? 0.0f : atan2(im, re);\n"
        "        if (bad) mark_nf(st);\n"
        "        return;\n"
        "    }\n"
        "    int ry_i = int(P.ml_ry), rx_i = int(P.ml_rx);\n"
        "    float2 s_re = float2(0.0f), s_im = float2(0.0f), s_p1 = float2(0.0f), s_p2 = float2(0.0f);\n"
        "    for (int dy = -ry_i; dy <= ry_i; dy++) {\n"
        "        uint yy = uint(clamp(int(y) + dy, 0, int(P.ny) - 1));\n"
        "        ulong rbase = ulong(yy) * ulong(P.nx);\n"
        "        for (int dx = -rx_i; dx <= rx_i; dx++) {\n"
        "            uint xx = uint(clamp(int(x) + dx, 0, int(P.nx) - 1));\n"
        "            float2 a = ld_c32(slc1, rbase + xx), b = ld_c32(slc2, rbase + xx);\n"
        "            if (!isfinite(a.x) || !isfinite(a.y) || !isfinite(b.x) || !isfinite(b.y)) bad = true;\n"
        "            s_re = df_add_f(s_re, fma(a.x, b.x, a.y * b.y));\n"
        "            s_im = df_add_f(s_im, fma(a.y, b.x, -a.x * b.y));\n"
        "            s_p1 = df_add_f(s_p1, fma(a.x, a.x, a.y * a.y));\n"
        "            s_p2 = df_add_f(s_p2, fma(b.x, b.x, b.y * b.y));\n"
        "        }\n"
        "    }\n"
        "    float fre = df_to_f(s_re), fim = df_to_f(s_im);\n"
        "    float fp1 = df_to_f(s_p1), fp2 = df_to_f(s_p2);\n"
        "    if (!isfinite(fre) || !isfinite(fim)) bad = true;\n"
        "    st_c32(interf, idx, float2(fre, fim));\n"
        "    float g = 0.0f;\n"
        "    if (!bad && (!isfinite(fp1) || !isfinite(fp2) ||\n"
        "                 ((fre != 0.0f || fim != 0.0f) && (fp1 == 0.0f || fp2 == 0.0f)))) {\n"
        "        float ma = 0.0f, mb = 0.0f;\n"
        "        for (int dy = -ry_i; dy <= ry_i; dy++) {\n"
        "            uint yy = uint(clamp(int(y) + dy, 0, int(P.ny) - 1));\n"
        "            ulong rbase = ulong(yy) * ulong(P.nx);\n"
        "            for (int dx = -rx_i; dx <= rx_i; dx++) {\n"
        "                uint xx = uint(clamp(int(x) + dx, 0, int(P.nx) - 1));\n"
        "                float2 a = ld_c32(slc1, rbase + xx), b = ld_c32(slc2, rbase + xx);\n"
        "                ma = max(ma, max(fabs(a.x), fabs(a.y)));\n"
        "                mb = max(mb, max(fabs(b.x), fabs(b.y)));\n"
        "            }\n"
        "        }\n"
        "        if (ma > 0.0f && mb > 0.0f) {\n"
        "            float inv_a = 1.0f / ma, inv_b = 1.0f / mb;\n"
        "            float2 q_re = float2(0.0f), q_im = float2(0.0f), q_p1 = float2(0.0f), q_p2 = float2(0.0f);\n"
        "            for (int dy = -ry_i; dy <= ry_i; dy++) {\n"
        "                uint yy = uint(clamp(int(y) + dy, 0, int(P.ny) - 1));\n"
        "                ulong rbase = ulong(yy) * ulong(P.nx);\n"
        "                for (int dx = -rx_i; dx <= rx_i; dx++) {\n"
        "                    uint xx = uint(clamp(int(x) + dx, 0, int(P.nx) - 1));\n"
        "                    float2 a = ld_c32(slc1, rbase + xx) * inv_a;\n"
        "                    float2 b = ld_c32(slc2, rbase + xx) * inv_b;\n"
        "                    q_re = df_add_f(q_re, fma(a.x, b.x, a.y * b.y));\n"
        "                    q_im = df_add_f(q_im, fma(a.y, b.x, -a.x * b.y));\n"
        "                    q_p1 = df_add_f(q_p1, fma(a.x, a.x, a.y * a.y));\n"
        "                    q_p2 = df_add_f(q_p2, fma(b.x, b.x, b.y * b.y));\n"
        "                }\n"
        "            }\n"
        "            float qre = df_to_f(q_re), qim = df_to_f(q_im);\n"
        "            float qp1 = df_to_f(q_p1), qp2 = df_to_f(q_p2);\n"
        "            if (qp1 > 0.0f && qp2 > 0.0f) {\n"
        "                float den = sqrt(qp1) * sqrt(qp2);\n"
        "                if (den > 0.0f) g = clamp(safe_hypot2(qre, qim) / den, 0.0f, 1.0f);\n"
        "            }\n"
        "        }\n"
        "    } else if (fp1 > 0.0f && fp2 > 0.0f) {\n"
        "        float den = sqrt(fp1) * sqrt(fp2);\n"
        "        if (den > 0.0f) g = clamp(safe_hypot2(fre, fim) / den, 0.0f, 1.0f);\n"
        "    }\n"
        "    coh[idx] = g;\n"
        "    if (P.has_wrap != 0u) wrap[idx] = (fre == 0.0f && fim == 0.0f) ? 0.0f : atan2(fim, fre);\n"
        "    if (bad) mark_nf(st);\n"
        "}\n"
        "\n"
        "static inline float gold_w1d(uint i, uint P) {\n"
        "    return 0.5f - 0.5f * precise::cos(SAR_TWO_PI * (float(i) + 0.5f) / float(P));\n"
        "}\n"
        "\n"
        "// 4-color 50%-overlap Goldstein filter (P in {16, 32}, 1 TG = 1 patch, 256 threads)\n"
        "kernel void sar_insar_goldstein_p16_32(\n"
        "    device const float *in_i [[buffer(0)]],\n"
        "    device float *out_i [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    constant InsarP &P [[buffer(3)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 tile[1024];\n"
        "    threadgroup float mag[1024];\n"
        "    threadgroup float sm_max[8];\n"
        "    const uint sz = P.patch, step = sz >> 1u, pm = sz - 1u;\n"
        "    const uint py = P.cy + 2u * tgid.y, px = P.cx + 2u * tgid.x;\n"
        "    if (py >= P.npy || px >= P.npx) return;\n"
        "    const uint y0 = py * step, x0 = px * step;\n"
        "    const uint n2 = sz * sz;\n"
        "    for (uint i = tid; i < n2; i += 256u) {\n"
        "        uint r = i / sz, c = i & pm;\n"
        "        float w = gold_w1d(r, sz) * gold_w1d(c, sz);\n"
        "        tile[i] = ld_c32(in_i, ulong(y0 + r) * P.nx + (x0 + c)) * w;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Row forward FFT: 1 thread per row (tid < sz) using small Stockham in registers?\n"
        "    // Even better: cooperative per-row butterfly (sz rows, 256/sz threads/row)\n"
        "    const uint tw_base = SAR_MAX_FFT / sz, tw_mask = SAR_MAX_FFT - 1u;\n"
        "    // Forward Row FFTs (radix-2 Stockham, log2(sz) = 4 or 5 stages)\n"
        "    for (uint m = 1u; m < sz; m <<= 1u) {\n"
        "        const uint hn = sz >> 1u;\n"
        "        float2 o0[2], o1[2]; uint i0[2], i1[2]; uint cnt = 0u;\n"
        "        for (uint id = tid; id < sz * hn; id += 256u) {\n"
        "            uint r = id / hn, b = id % hn;\n"
        "            uint j = b / m, k = b & (m - 1u);\n"
        "            float2 a = tile[r * sz + b], d = tile[r * sz + b + hn];\n"
        "            if (m > 1u && k > 0u) {\n"
        "                float2 w = tw[(k * (hn / m) * tw_base) & tw_mask];\n"
        "                d = cmul(d, w);\n"
        "            }\n"
        "            uint ob = r * sz + j * (2u * m) + k;\n"
        "            o0[cnt] = a + d; o1[cnt] = a - d; i0[cnt] = ob; i1[cnt] = ob + m; cnt++;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint u = 0u; u < cnt; u++) { tile[i0[u]] = o0[u]; tile[i1[u]] = o1[u]; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Forward Col FFTs\n"
        "    for (uint m = 1u; m < sz; m <<= 1u) {\n"
        "        const uint hn = sz >> 1u;\n"
        "        float2 o0[2], o1[2]; uint i0[2], i1[2]; uint cnt = 0u;\n"
        "        for (uint id = tid; id < sz * hn; id += 256u) {\n"
        "            uint c = id % sz, b = id / sz;\n"
        "            uint j = b / m, k = b & (m - 1u);\n"
        "            float2 a = tile[b * sz + c], d = tile[(b + hn) * sz + c];\n"
        "            if (m > 1u && k > 0u) {\n"
        "                float2 w = tw[(k * (hn / m) * tw_base) & tw_mask];\n"
        "                d = cmul(d, w);\n"
        "            }\n"
        "            uint ob = j * (2u * m) + k;\n"
        "            o0[cnt] = a + d; o1[cnt] = a - d;\n"
        "            i0[cnt] = ob * sz + c; i1[cnt] = (ob + m) * sz + c; cnt++;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint u = 0u; u < cnt; u++) { tile[i0[u]] = o0[u]; tile[i1[u]] = o1[u]; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint i = tid; i < n2; i += 256u) mag[i] = safe_hypot2(tile[i].x, tile[i].y);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float sm_v[4]; float lmx = 0.0f; uint cnt = 0u;\n"
        "    for (uint i = tid; i < n2; i += 256u) {\n"
        "        uint r = i / sz, c = i & pm;\n"
        "        uint rm = (r - 1u) & pm, rp = (r + 1u) & pm;\n"
        "        uint cm = (c - 1u) & pm, cp = (c + 1u) & pm;\n"
        "        float s = (mag[rm*sz+cm] + mag[rm*sz+c] + mag[rm*sz+cp]\n"
        "                 + mag[r*sz+cm]  + mag[r*sz+c]  + mag[r*sz+cp]\n"
        "                 + mag[rp*sz+cm] + mag[rp*sz+c] + mag[rp*sz+cp]) * (1.0f / 9.0f);\n"
        "        sm_v[cnt++] = s;\n"
        "        lmx = max(lmx, s);\n"
        "    }\n"
        "    float sg_m = simd_max(lmx);\n"
        "    if ((tid & 31u) == 0u) sm_max[tid >> 5u] = sg_m;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float gm = sm_max[0];\n"
        "        for (uint s = 1u; s < 8u; s++) gm = max(gm, sm_max[s]);\n"
        "        sm_max[0] = gm;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float smax = sm_max[0];\n"
        "    float inv_smax = (smax > 1.0e-30f) ? (1.0f / smax) : 0.0f;\n"
        "    float inv_p2 = 1.0f / float(n2);\n"
        "    cnt = 0u;\n"
        "    for (uint i = tid; i < n2; i += 256u) {\n"
        "        float ns = sm_v[cnt++] * inv_smax;\n"
        "        float gain = (ns > 0.0f) ? (pow(ns, P.gold_alpha) * inv_p2) : 0.0f;\n"
        "        tile[i] *= gain;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Inverse Col FFTs\n"
        "    for (uint m = 1u; m < sz; m <<= 1u) {\n"
        "        const uint hn = sz >> 1u;\n"
        "        float2 o0[2], o1[2]; uint i0[2], i1[2]; uint cc = 0u;\n"
        "        for (uint id = tid; id < sz * hn; id += 256u) {\n"
        "            uint c = id % sz, b = id / sz;\n"
        "            uint j = b / m, k = b & (m - 1u);\n"
        "            float2 a = tile[b * sz + c], d = tile[(b + hn) * sz + c];\n"
        "            if (m > 1u && k > 0u) {\n"
        "                float2 w = tw[(k * (hn / m) * tw_base) & tw_mask]; w.y = -w.y;\n"
        "                d = cmul(d, w);\n"
        "            }\n"
        "            uint ob = j * (2u * m) + k;\n"
        "            o0[cc] = a + d; o1[cc] = a - d;\n"
        "            i0[cc] = ob * sz + c; i1[cc] = (ob + m) * sz + c; cc++;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint u = 0u; u < cc; u++) { tile[i0[u]] = o0[u]; tile[i1[u]] = o1[u]; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Inverse Row FFTs\n"
        "    for (uint m = 1u; m < sz; m <<= 1u) {\n"
        "        const uint hn = sz >> 1u;\n"
        "        float2 o0[2], o1[2]; uint i0[2], i1[2]; uint cc = 0u;\n"
        "        for (uint id = tid; id < sz * hn; id += 256u) {\n"
        "            uint r = id / hn, b = id % hn;\n"
        "            uint j = b / m, k = b & (m - 1u);\n"
        "            float2 a = tile[r * sz + b], d = tile[r * sz + b + hn];\n"
        "            if (m > 1u && k > 0u) {\n"
        "                float2 w = tw[(k * (hn / m) * tw_base) & tw_mask]; w.y = -w.y;\n"
        "                d = cmul(d, w);\n"
        "            }\n"
        "            uint ob = r * sz + j * (2u * m) + k;\n"
        "            o0[cc] = a + d; o1[cc] = a - d; i0[cc] = ob; i1[cc] = ob + m; cc++;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint u = 0u; u < cc; u++) { tile[i0[u]] = o0[u]; tile[i1[u]] = o1[u]; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint i = tid; i < n2; i += 256u) {\n"
        "        uint r = i / sz, c = i & pm;\n"
        "        ulong idx = ulong(y0 + r) * P.nx + (x0 + c);\n"
        "        float2 cur = ld_c32(out_i, idx);\n"
        "        st_c32(out_i, idx, cur + tile[i]);\n"
        "    }\n"
        "}\n"
        "\n"
        "// 4-color 50%-overlap Goldstein filter for P = 64 (uses device tile scratch so TG <= 256 B)\n"
        "kernel void sar_insar_goldstein_p64(\n"
        "    device const float *in_i [[buffer(0)]],\n"
        "    device float *out_i [[buffer(1)]],\n"
        "    device float2 *g_tiles [[buffer(2)]],\n"
        "    device const float2 *tw [[buffer(3)]],\n"
        "    constant InsarP &P [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float sm_max[8];\n"
        "    const uint sz = 64u, step = 32u, pm = 63u, n2 = 4096u;\n"
        "    const uint py = P.cy + 2u * tgid.y, px = P.cx + 2u * tgid.x;\n"
        "    if (py >= P.npy || px >= P.npx) return;\n"
        "    const uint ncx = (P.npx > P.cx) ? ((P.npx - 1u - P.cx) / 2u + 1u) : 0u;\n"
        "    device float2 *tile = g_tiles + ulong(tgid.y * ncx + tgid.x) * ulong(n2);\n"
        "    const uint y0 = py * step, x0 = px * step;\n"
        "    for (uint i = tid; i < n2; i += 256u) {\n"
        "        uint r = i >> 6u, c = i & pm;\n"
        "        tile[i] = ld_c32(in_i, ulong(y0 + r) * P.nx + (x0 + c)) * (gold_w1d(r, sz) * gold_w1d(c, sz));\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    const uint tw_base = SAR_MAX_FFT / sz, tw_mask = SAR_MAX_FFT - 1u;\n"
        "    // Row FFTs: 64 rows, 4 threads/row via 6-stage radix-2 in tile\n"
        "    for (uint pass = 0u; pass < 2u; pass++) {\n"
        "        for (uint m = 1u; m < sz; m <<= 1u) {\n"
        "            const uint hn = 32u;\n"
        "            float2 o0[8], o1[8]; uint i0[8], i1[8]; uint cc = 0u;\n"
        "            for (uint id = tid; id < 2048u; id += 256u) {\n"
        "                uint r = (pass == 0u) ? (id >> 5u) : (id & 63u);\n"
        "                uint b = (pass == 0u) ? (id & 31u) : (id >> 6u);\n"
        "                uint j = b / m, k = b & (m - 1u);\n"
        "                uint a_ix = (pass == 0u) ? (r * 64u + b) : (b * 64u + r);\n"
        "                uint d_ix = (pass == 0u) ? (r * 64u + b + hn) : ((b + hn) * 64u + r);\n"
        "                float2 a = tile[a_ix], d = tile[d_ix];\n"
        "                if (m > 1u && k > 0u) {\n"
        "                    float2 w = tw[(k * (hn / m) * tw_base) & tw_mask];\n"
        "                    d = cmul(d, w);\n"
        "                }\n"
        "                uint ob = j * (2u * m) + k;\n"
        "                o0[cc] = a + d; o1[cc] = a - d;\n"
        "                i0[cc] = (pass == 0u) ? (r * 64u + ob) : (ob * 64u + r);\n"
        "                i1[cc] = (pass == 0u) ? (r * 64u + ob + m) : ((ob + m) * 64u + r);\n"
        "                cc++;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            for (uint u = 0u; u < cc; u++) { tile[i0[u]] = o0[u]; tile[i1[u]] = o1[u]; }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    float sm_v[16]; float lmx = 0.0f; uint cnt = 0u;\n"
        "    for (uint i = tid; i < n2; i += 256u) {\n"
        "        uint r = i >> 6u, c = i & pm;\n"
        "        uint rm = (r - 1u) & pm, rp = (r + 1u) & pm;\n"
        "        uint cm = (c - 1u) & pm, cp = (c + 1u) & pm;\n"
        "        float s = (safe_hypot2(tile[rm*64+cm].x, tile[rm*64+cm].y) + safe_hypot2(tile[rm*64+c].x, tile[rm*64+c].y) + safe_hypot2(tile[rm*64+cp].x, tile[rm*64+cp].y)\n"
        "                 + safe_hypot2(tile[r*64+cm].x, tile[r*64+cm].y)   + safe_hypot2(tile[r*64+c].x, tile[r*64+c].y)   + safe_hypot2(tile[r*64+cp].x, tile[r*64+cp].y)\n"
        "                 + safe_hypot2(tile[rp*64+cm].x, tile[rp*64+cm].y) + safe_hypot2(tile[rp*64+c].x, tile[rp*64+c].y) + safe_hypot2(tile[rp*64+cp].x, tile[rp*64+cp].y)) * (1.0f / 9.0f);\n"
        "        sm_v[cnt++] = s; lmx = max(lmx, s);\n"
        "    }\n"
        "    float sg_m = simd_max(lmx);\n"
        "    if ((tid & 31u) == 0u) sm_max[tid >> 5u] = sg_m;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float gm = sm_max[0]; for (uint s = 1u; s < 8u; s++) gm = max(gm, sm_max[s]);\n"
        "        sm_max[0] = gm;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    float inv_smax = (sm_max[0] > 1.0e-30f) ? (1.0f / sm_max[0]) : 0.0f;\n"
        "    float inv_p2 = 1.0f / 4096.0f;\n"
        "    cnt = 0u;\n"
        "    for (uint i = tid; i < n2; i += 256u) {\n"
        "        float ns = sm_v[cnt++] * inv_smax;\n"
        "        tile[i] *= (ns > 0.0f) ? (pow(ns, P.gold_alpha) * inv_p2) : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    for (uint pass = 0u; pass < 2u; pass++) {\n"
        "        uint do_col = (pass == 0u) ? 1u : 0u;\n"
        "        for (uint m = 1u; m < sz; m <<= 1u) {\n"
        "            const uint hn = 32u;\n"
        "            float2 o0[8], o1[8]; uint i0[8], i1[8]; uint cc = 0u;\n"
        "            for (uint id = tid; id < 2048u; id += 256u) {\n"
        "                uint r = (do_col == 0u) ? (id >> 5u) : (id & 63u);\n"
        "                uint b = (do_col == 0u) ? (id & 31u) : (id >> 6u);\n"
        "                uint j = b / m, k = b & (m - 1u);\n"
        "                uint a_ix = (do_col == 0u) ? (r * 64u + b) : (b * 64u + r);\n"
        "                uint d_ix = (do_col == 0u) ? (r * 64u + b + hn) : ((b + hn) * 64u + r);\n"
        "                float2 a = tile[a_ix], d = tile[d_ix];\n"
        "                if (m > 1u && k > 0u) {\n"
        "                    float2 w = tw[(k * (hn / m) * tw_base) & tw_mask]; w.y = -w.y;\n"
        "                    d = cmul(d, w);\n"
        "                }\n"
        "                uint ob = j * (2u * m) + k;\n"
        "                o0[cc] = a + d; o1[cc] = a - d;\n"
        "                i0[cc] = (do_col == 0u) ? (r * 64u + ob) : (ob * 64u + r);\n"
        "                i1[cc] = (do_col == 0u) ? (r * 64u + ob + m) : ((ob + m) * 64u + r);\n"
        "                cc++;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            for (uint u = 0u; u < cc; u++) { tile[i0[u]] = o0[u]; tile[i1[u]] = o1[u]; }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    for (uint i = tid; i < n2; i += 256u) {\n"
        "        uint r = i >> 6u, c = i & pm;\n"
        "        ulong idx = ulong(y0 + r) * P.nx + (x0 + c);\n"
        "        st_c32(out_i, idx, ld_c32(out_i, idx) + tile[i]);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sar_insar_goldstein_norm(\n"
        "    device float *interf [[buffer(0)]],\n"
        "    device float *wrap [[buffer(1)]],\n"
        "    device SarState *st [[buffer(2)]],\n"
        "    constant InsarP &P [[buffer(3)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y;\n"
        "    if (x >= P.nx || y >= P.ny) return;\n"
        "    const uint sz = P.patch, step = sz >> 1u;\n"
        "    float wy = (y < step) ? gold_w1d(y, sz) : ((y >= P.ny - step) ? gold_w1d(sz - (P.ny - y), sz) : 1.0f);\n"
        "    float wx = (x < step) ? gold_w1d(x, sz) : ((x >= P.nx - step) ? gold_w1d(sz - (P.nx - x), sz) : 1.0f);\n"
        "    float w = wy * wx;\n"
        "    float inv_w = (w > 1.0e-7f) ? (1.0f / w) : 0.0f;\n"
        "    ulong idx = ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    float2 v = ld_c32(interf, idx) * inv_w;\n"
        "    if (!isfinite(v.x) || !isfinite(v.y)) mark_nf(st);\n"
        "    st_c32(interf, idx, v);\n"
        "    wrap[idx] = (v.x == 0.0f && v.y == 0.0f) ? 0.0f : atan2(v.y, v.x);\n"
        "}\n"
        "\n"
        "kernel void sar_copy_f32(device const float *src [[buffer(0)]],\n"
        "                         device float *dst [[buffer(1)]],\n"
        "                         constant uint &cnt [[buffer(2)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < cnt) dst[gid] = src[gid];\n"
        "}\n"
        "\n"
        "kernel void sar_transpose_f32(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    constant TrP &P [[buffer(2)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 ltid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup float tile[16][17];\n"
        "    uint x = tgid.x * 16u + ltid.x, y = tgid.y * 16u + ltid.y;\n"
        "    if (y < P.h && x < P.w) tile[ltid.y][ltid.x] = src[ulong(y) * P.w + x];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint ox = tgid.y * 16u + ltid.x, oy = tgid.x * 16u + ltid.y;\n"
        "    if (oy < P.w && ox < P.h) dst[ulong(oy) * P.h + ox] = tile[ltid.x][ltid.y];\n"
        "}\n"
        "\n"
        "// Makhoul N/2-point FFT 1D Forward DCT-II in TG SRAM (N in 16..4096)\n"
        "static inline void tg_dct2_1d(threadgroup float2 *sm, uint N, uint tid, uint tg_sz,\n"
        "                              device const float2 *tw, device const float2 *tw_half,\n"
        "                              device const float2 *tw_dct, threadgroup float *out_r) {\n"
        "    const uint M = N >> 1u, mh = M >> 1u;\n"
        "    tg_fft_1d(sm, M, tid, tg_sz, tw, false);\n"
        "    if (tid == 0u) {\n"
        "        float2 dc = sm[swz16(0u)];\n"
        "        out_r[0] = dc.x + dc.y;\n"
        "        out_r[M] = (dc.x - dc.y) * SAR_SQRT1_2;\n"
        "        float2 zm = sm[swz16(mh)];\n"
        "        float2 d = tw_dct[mh];\n"
        "        float2 t = cmul(float2(zm.x, -zm.y), d);\n"
        "        out_r[mh] = t.x; out_r[N - mh] = -t.y;\n"
        "    }\n"
        "    for (uint k = 1u + tid; k < mh; k += tg_sz) {\n"
        "        uint mk = M - k;\n"
        "        float2 a = sm[swz16(k)], b = sm[swz16(mk)];\n"
        "        float2 e = float2(0.5f * (a.x + b.x), 0.5f * (a.y - b.y));\n"
        "        float2 o = float2(0.5f * (a.y + b.y), 0.5f * (b.x - a.x));\n"
        "        float2 w = cmul(tw_half[k], o);\n"
        "        float2 vk = e + w, vm = float2(e.x - w.x, -(e.y - w.y));\n"
        "        float2 t1 = cmul(vk, tw_dct[k]);\n"
        "        float2 t2 = cmul(vm, tw_dct[mk]);\n"
        "        out_r[k] = t1.x; out_r[N - k] = -t1.y;\n"
        "        out_r[mk] = t2.x; out_r[N - mk] = -t2.y;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "}\n"
        "\n"
        "static inline void tg_idct2_1d(threadgroup const float *in_r, threadgroup float2 *sm,\n"
        "                               uint N, uint tid, uint tg_sz,\n"
        "                               device const float2 *tw, device const float2 *tw_half,\n"
        "                               device const float2 *tw_dct) {\n"
        "    const uint M = N >> 1u, mh = M >> 1u;\n"
        "    if (tid == 0u) {\n"
        "        float v0 = in_r[0], vm = SAR_SQRT2 * in_r[M];\n"
        "        sm[swz16(0u)] = float2(v0 + vm, v0 - vm);\n"
        "        float2 d = tw_dct[mh]; d.y = -d.y;\n"
        "        float2 v = cmul(float2(in_r[mh], -in_r[N - mh]), d);\n"
        "        sm[swz16(mh)] = float2(2.0f * v.x, -2.0f * v.y);\n"
        "    }\n"
        "    for (uint k = 1u + tid; k < mh; k += tg_sz) {\n"
        "        uint mk = M - k;\n"
        "        float2 d1 = tw_dct[k]; d1.y = -d1.y;\n"
        "        float2 d2 = tw_dct[mk]; d2.y = -d2.y;\n"
        "        float2 a = cmul(float2(in_r[k], -in_r[N - k]), d1);\n"
        "        float2 b = cmul(float2(in_r[mk], -in_r[N - mk]), d2);\n"
        "        float2 e2 = float2(a.x + b.x, a.y - b.y);\n"
        "        float2 dd = float2(a.x - b.x, a.y + b.y);\n"
        "        float2 h = tw_half[k]; h.y = -h.y;\n"
        "        float2 o2 = cmul(h, dd);\n"
        "        sm[swz16(k)]  = float2(e2.x - o2.y,  e2.y + o2.x);\n"
        "        sm[swz16(mk)] = float2(e2.x + o2.y, -e2.y + o2.x);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_fft_1d(sm, M, tid, tg_sz, tw, true);\n"
        "}\n"
        "\n"
        "// Note: uses 2*N floats = 8*N bytes TG SRAM -> <= 32 KiB for N <= 4096!\n"
        "// Wait: sm[M] is N floats (4*N B) and buf_r[N] is N floats (4*N B) -> 8*N B total!\n"
        "kernel void sar_dct2_rows(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    device const float2 *tw_dct_all [[buffer(4)]],\n"
        "    constant InsarP &P [[buffer(5)]],\n"
        "    threadgroup float *tg_mem [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.ny) return;\n"
        "    const uint N = P.nx, M = N >> 1u, mh = M >> 1u;\n"
        "    threadgroup float2 *sm = (threadgroup float2 *)tg_mem;\n"
        "    threadgroup float *out_r = tg_mem + N;\n"
        "    device const float *row = src + ulong(tgid) * ulong(N);\n"
        "    device float *orow = dst + ulong(tgid) * ulong(N);\n"
        "    for (uint j = tid; j < mh; j += tg_sz) {\n"
        "        sm[swz16(j)] = float2(row[4u * j], row[4u * j + 2u]);\n"
        "        sm[swz16(M - 1u - j)] = float2(row[4u * j + 3u], row[4u * j + 1u]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_dct2_1d(sm, N, tid, tg_sz, tw, tw_half_all + P.dct_off, tw_dct_all + P.dct_off, out_r);\n"
        "    for (uint k = tid; k < N; k += tg_sz) orow[k] = out_r[k];\n"
        "}\n"
        "\n"
        "// Fused transposed-column DCT-II -> Neumann Poisson divide -> IDCT-II!\n"
        "// Input/Output layout is transposed [nx, ny] (each row v has length ny).\n"
        "kernel void sar_dct2_col_poisson(\n"
        "    device float *buf [[buffer(0)]],\n"
        "    device const float2 *tw [[buffer(1)]],\n"
        "    device const float2 *tw_half_all [[buffer(2)]],\n"
        "    device const float2 *tw_dct_all [[buffer(3)]],\n"
        "    constant InsarP &P [[buffer(4)]],\n"
        "    threadgroup float *tg_mem [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    const uint v = tgid;\n"
        "    if (v >= P.nx) return;\n"
        "    const uint N = P.ny, M = N >> 1u, mh = M >> 1u;\n"
        "    threadgroup float2 *sm = (threadgroup float2 *)tg_mem;\n"
        "    threadgroup float *spec_r = tg_mem + N;\n"
        "    device float *row = buf + ulong(v) * ulong(N);\n"
        "    for (uint j = tid; j < mh; j += tg_sz) {\n"
        "        sm[swz16(j)] = float2(row[4u * j], row[4u * j + 2u]);\n"
        "        sm[swz16(M - 1u - j)] = float2(row[4u * j + 3u], row[4u * j + 1u]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device const float2 *th = tw_half_all + P.dct_off;\n"
        "    device const float2 *td = tw_dct_all + P.dct_off;\n"
        "    tg_dct2_1d(sm, N, tid, tg_sz, tw, th, td, spec_r);\n"
        "    const float sv = precise::sin(SAR_PI * float(v) / (2.0f * float(P.nx)));\n"
        "    const float lv = 4.0f * sv * sv;\n"
        "    const float fy = SAR_PI / (2.0f * float(N));\n"
        "    for (uint u = tid; u < N; u += tg_sz) {\n"
        "        if (u == 0u && v == 0u) {\n"
        "            spec_r[0] = 0.0f;\n"
        "        } else {\n"
        "            float su = precise::sin(fy * float(u));\n"
        "            spec_r[u] = spec_r[u] / fma(4.0f * su, su, lv);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_idct2_1d(spec_r, sm, N, tid, tg_sz, tw, th, td);\n"
        "    const float inv_n = 1.0f / float(N);\n"
        "    for (uint j = tid; j < mh; j += tg_sz) {\n"
        "        float2 lo = sm[swz16(j)] * inv_n;\n"
        "        float2 hi = sm[swz16(M - 1u - j)] * inv_n;\n"
        "        row[4u * j] = lo.x; row[4u * j + 2u] = lo.y;\n"
        "        row[4u * j + 3u] = hi.x; row[4u * j + 1u] = hi.y;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sar_idct2_rows(\n"
        "    device const float *src [[buffer(0)]],\n"
        "    device float *dst [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    device const float2 *tw_half_all [[buffer(3)]],\n"
        "    device const float2 *tw_dct_all [[buffer(4)]],\n"
        "    constant InsarP &P [[buffer(5)]],\n"
        "    threadgroup float *tg_mem [[threadgroup(0)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint tg_sz [[threads_per_threadgroup]]) {\n"
        "    if (tgid >= P.ny) return;\n"
        "    const uint N = P.nx, M = N >> 1u, mh = M >> 1u;\n"
        "    threadgroup float2 *sm = (threadgroup float2 *)tg_mem;\n"
        "    threadgroup float *in_r = tg_mem + N;\n"
        "    device const float *row = src + ulong(tgid) * ulong(N);\n"
        "    device float *orow = dst + ulong(tgid) * ulong(N);\n"
        "    for (uint k = tid; k < N; k += tg_sz) in_r[k] = row[k];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_idct2_1d(in_r, sm, N, tid, tg_sz, tw, tw_half_all + P.dct_off, tw_dct_all + P.dct_off);\n"
        "    const float inv_n = 1.0f / float(N);\n"
        "    for (uint j = tid; j < mh; j += tg_sz) {\n"
        "        float2 lo = sm[swz16(j)] * inv_n;\n"
        "        float2 hi = sm[swz16(M - 1u - j)] * inv_n;\n"
        "        orow[4u * j] = lo.x; orow[4u * j + 2u] = lo.y;\n"
        "        orow[4u * j + 3u] = hi.x; orow[4u * j + 1u] = hi.y;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sar_insar_build_rhs(\n"
        "    device const float *wrap [[buffer(0)]],\n"
        "    device const float *coh [[buffer(1)]],\n"
        "    device float *rhs [[buffer(2)]],\n"
        "    device float *wx [[buffer(3)]],\n"
        "    device float *wy [[buffer(4)]],\n"
        "    device float *u_out [[buffer(5)]],\n"
        "    constant InsarP &P [[buffer(6)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint x = gid.x, y = gid.y;\n"
        "    if (x >= P.nx || y >= P.ny) return;\n"
        "    ulong idx = ulong(y) * ulong(P.nx) + ulong(x);\n"
        "    float pc = wrap[idx];\n"
        "    if (P.iter == 0u) {\n"
        "        // Unweighted Poisson RHS\n"
        "        float dx_r = (x + 1u < P.nx) ? wrap_ph(wrap[idx + 1ul] - pc) : 0.0f;\n"
        "        float dx_l = (x > 0u)        ? wrap_ph(pc - wrap[idx - 1ul]) : 0.0f;\n"
        "        float dy_d = (y + 1u < P.ny) ? wrap_ph(wrap[idx + P.nx] - pc) : 0.0f;\n"
        "        float dy_u = (y > 0u)        ? wrap_ph(pc - wrap[idx - P.nx]) : 0.0f;\n"
        "        rhs[idx] = -((dx_r - dx_l) + (dy_d - dy_u));\n"
        "        return;\n"
        "    }\n"
        "    float g0 = coh[idx] * coh[idx];\n"
        "    float wxr = 0.0f, wxl = 0.0f, wyd = 0.0f, wyu = 0.0f;\n"
        "    if (x + 1u < P.nx) { float g1 = coh[idx + 1ul] * coh[idx + 1ul]; wxr = max(P.w_floor, min(g0, g1)); }\n"
        "    if (x > 0u)        { float g1 = coh[idx - 1ul] * coh[idx - 1ul]; wxl = max(P.w_floor, min(g0, g1)); }\n"
        "    if (y + 1u < P.ny) { float g1 = coh[idx + P.nx] * coh[idx + P.nx]; wyd = max(P.w_floor, min(g0, g1)); }\n"
        "    if (y > 0u)        { float g1 = coh[idx - P.nx] * coh[idx - P.nx]; wyu = max(P.w_floor, min(g0, g1)); }\n"
        "    wx[idx] = wxr; wy[idx] = wyd;\n"
        "    float dx_r = (x + 1u < P.nx) ? wxr * wrap_ph(wrap[idx + 1ul] - pc) : 0.0f;\n"
        "    float dx_l = (x > 0u)        ? wxl * wrap_ph(pc - wrap[idx - 1ul]) : 0.0f;\n"
        "    float dy_d = (y + 1u < P.ny) ? wyd * wrap_ph(wrap[idx + P.nx] - pc) : 0.0f;\n"
        "    float dy_u = (y > 0u)        ? wyu * wrap_ph(pc - wrap[idx - P.nx]) : 0.0f;\n"
        "    rhs[idx] = -((dx_r - dx_l) + (dy_d - dy_u));\n"
        "    u_out[idx] = 0.0f;\n"
        "}\n"
        "\n"
        "// WLS-PCG Dot-Product Stage 1 (mode: 0=b_norm2, 1=rz, 2=Ap+pq, 3=r2, 4=mean_u)\n"
        "kernel void sar_insar_wls_reduce1(\n"
        "    device const float *a [[buffer(0)]],\n"
        "    device const float *b [[buffer(1)]],\n"
        "    device const float *wx [[buffer(2)]],\n"
        "    device const float *wy [[buffer(3)]],\n"
        "    device float *ap_out [[buffer(4)]],\n"
        "    device float2 *part [[buffer(5)]],\n"
        "    device const SarState *st [[buffer(6)]],\n"
        "    constant InsarP &P [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint n_tgs [[threadgroups_per_grid]]) {\n"
        "    threadgroup float2 s_hi[8];\n"
        "    const uint mode = P.cy;\n"
        "    const uint par = P.iter & 1u;\n"
        "    const uint n_pix = P.ny * P.nx;\n"
        "    float2 acc = float2(0.0f);\n"
        "    bool skip = ((mode == 1u || mode == 2u) && st->pcg_done[par] != 0u);\n"
        "    if (!skip) {\n"
        "        for (uint idx = tgid * SAR_RED_TG + tid; idx < n_pix; idx += n_tgs * SAR_RED_TG) {\n"
        "            if (mode == 0u || mode == 3u) {\n"
        "                float v = a[idx]; acc = df_add_f(acc, v * v);\n"
        "            } else if (mode == 1u) {\n"
        "                acc = df_add_f(acc, a[idx] * b[idx]);\n"
        "            } else if (mode == 4u) {\n"
        "                acc = df_add_f(acc, a[idx]);\n"
        "            } else {\n"
        "                uint y = idx / P.nx, x = idx - y * P.nx;\n"
        "                float pc = a[idx];\n"
        "                float v = 0.0f;\n"
        "                if (x + 1u < P.nx) v = fma(wx[idx], pc - a[idx + 1u], v);\n"
        "                if (x > 0u)        v = fma(wx[idx - 1u], pc - a[idx - 1u], v);\n"
        "                if (y + 1u < P.ny) v = fma(wy[idx], pc - a[idx + P.nx], v);\n"
        "                if (y > 0u)        v = fma(wy[idx - P.nx], pc - a[idx - P.nx], v);\n"
        "                ap_out[idx] = v;\n"
        "                acc = df_add_f(acc, pc * v);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float2 o = float2(simd_shuffle_down(acc.x, off), simd_shuffle_down(acc.y, off));\n"
        "        acc = df_add(acc, o);\n"
        "    }\n"
        "    if ((tid & 31u) == 0u) s_hi[tid >> 5u] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float2 g = s_hi[0];\n"
        "        for (uint s = 1u; s < 8u; s++) g = df_add(g, s_hi[s]);\n"
        "        part[tgid] = g;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sar_insar_wls_reduce2(\n"
        "    device const float2 *part [[buffer(0)]],\n"
        "    device SarState *st [[buffer(1)]],\n"
        "    constant InsarP &P [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 s_hi[8];\n"
        "    const uint n_tgs = P.cx;\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = tid; i < n_tgs; i += SAR_RED_TG) acc = df_add(acc, part[i]);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        float2 o = float2(simd_shuffle_down(acc.x, off), simd_shuffle_down(acc.y, off));\n"
        "        acc = df_add(acc, o);\n"
        "    }\n"
        "    if ((tid & 31u) == 0u) s_hi[tid >> 5u] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid != 0u) return;\n"
        "    float2 g = s_hi[0];\n"
        "    for (uint s = 1u; s < 8u; s++) g = df_add(g, s_hi[s]);\n"
        "    const uint mode = P.cy;\n"
        "    const uint par = P.iter & 1u, nxt = par ^ 1u;\n"
        "    if (mode == 0u) {\n"
        "        float bn = sqrt(max(0.0f, df_to_f(g)));\n"
        "        if (!isfinite(bn)) mark_nf(st);\n"
        "        st->b_norm = bn;\n"
        "        st->pcg_done[0] = (bn == 0.0f) ? 1u : 0u;\n"
        "        st->pcg_done[1] = st->pcg_done[0];\n"
        "        st->converged = (bn == 0.0f) ? 1u : 0u;\n"
        "        st->iters_used = 0u;\n"
        "        st->final_rel_res = 0.0f;\n"
        "    } else if (mode == 1u) {\n"
        "        if (st->pcg_done[par] != 0u) { st->pcg_beta[par] = 0.0f; return; }\n"
        "        float rz = df_to_f(g);\n"
        "        if (!isfinite(rz) || rz <= 0.0f) {\n"
        "            st->pcg_done[par] = 1u; st->pcg_done[nxt] = 1u;\n"
        "            st->pcg_alpha[par] = 0.0f; st->pcg_beta[par] = 0.0f;\n"
        "            if (st->converged == 0u) st->converged = (P.iter > 0u && st->final_rel_res <= P.wls_rtol) ? 1u : 2u;\n"
        "            if (P.fixed_it != 0u) st->iters_used = P.iter + 1u;\n"
        "            return;\n"
        "        }\n"
        "        st->pcg_rz_hi[par] = g.x; st->pcg_rz_lo[par] = g.y;\n"
        "        if (P.iter == 0u) {\n"
        "            st->pcg_beta[par] = 0.0f;\n"
        "        } else {\n"
        "            float2 prev = float2(st->pcg_rz_hi[nxt], st->pcg_rz_lo[nxt]);\n"
        "            st->pcg_beta[par] = df_div_f(g, prev);\n"
        "        }\n"
        "    } else if (mode == 2u) {\n"
        "        if (st->pcg_done[par] != 0u) { st->pcg_alpha[par] = 0.0f; st->pcg_done[nxt] = 1u; return; }\n"
        "        float pq = df_to_f(g);\n"
        "        if (!isfinite(pq) || pq <= 0.0f) {\n"
        "            st->pcg_done[par] = 1u; st->pcg_done[nxt] = 1u;\n"
        "            st->pcg_alpha[par] = 0.0f;\n"
        "            if (st->converged == 0u) st->converged = 2u;\n"
        "            if (P.fixed_it != 0u) st->iters_used = P.iter + 1u;\n"
        "            return;\n"
        "        }\n"
        "        float2 rz = float2(st->pcg_rz_hi[par], st->pcg_rz_lo[par]);\n"
        "        st->pcg_alpha[par] = df_div_f(rz, g);\n"
        "        st->pcg_done[nxt] = 0u;\n"
        "    } else if (mode == 3u) {\n"
        "        if (st->pcg_done[par] != 0u) {\n"
        "            st->pcg_done[nxt] = 1u;\n"
        "            if (P.fixed_it != 0u && st->b_norm > 0.0f) st->iters_used = P.iter + 1u;\n"
        "            return;\n"
        "        }\n"
        "        float rr = sqrt(max(0.0f, df_to_f(g))) / st->b_norm;\n"
        "        if (!isfinite(rr)) mark_nf(st);\n"
        "        st->final_rel_res = rr;\n"
        "        st->iters_used = P.iter + 1u;\n"
        "        if (rr <= P.wls_rtol) {\n"
        "            st->converged = 1u;\n"
        "            st->pcg_done[nxt] = 1u;\n"
        "        } else {\n"
        "            st->pcg_done[nxt] = 0u;\n"
        "        }\n"
        "    } else if (mode == 4u) {\n"
        "        float2 cnt = df_from_u32(P.ny * P.nx);\n"
        "        st->mean_u = df_div_f(g, cnt);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sar_insar_wls_upd_p(\n"
        "    device const float *z [[buffer(0)]],\n"
        "    device float *p [[buffer(1)]],\n"
        "    device const SarState *st [[buffer(2)]],\n"
        "    constant InsarP &P [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    const uint n_pix = P.ny * P.nx;\n"
        "    if (gid >= n_pix) return;\n"
        "    const uint par = P.iter & 1u;\n"
        "    if (st->pcg_done[par] != 0u) return;\n"
        "    p[gid] = (P.iter == 0u) ? z[gid] : fma(st->pcg_beta[par], p[gid], z[gid]);\n"
        "}\n"
        "\n"
        "kernel void sar_insar_wls_upd_xr(\n"
        "    device const float *p [[buffer(0)]],\n"
        "    device const float *ap [[buffer(1)]],\n"
        "    device float *u [[buffer(2)]],\n"
        "    device float *r [[buffer(3)]],\n"
        "    device const SarState *st [[buffer(4)]],\n"
        "    constant InsarP &P [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    const uint n_pix = P.ny * P.nx;\n"
        "    if (gid >= n_pix) return;\n"
        "    const uint par = P.iter & 1u;\n"
        "    if (st->pcg_done[par] != 0u) return;\n"
        "    float alpha = st->pcg_alpha[par];\n"
        "    u[gid] = fma(alpha, p[gid], u[gid]);\n"
        "    r[gid] = fma(-alpha, ap[gid], r[gid]);\n"
        "}\n"
        "\n"
        "kernel void sar_insar_sub_mean(\n"
        "    device float *u [[buffer(0)]],\n"
        "    device const SarState *st [[buffer(1)]],\n"
        "    constant uint &n_pix [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n_pix) u[gid] -= st->mean_u;\n"
        "}\n"
        "\n"
        "// ---------------- Overflow-Proof Scaled Summary Reductions ----------------\n"
        "kernel void sar_sum_max1(\n"
        "    device const float *buf [[buffer(0)]],\n"
        "    device float *part_mx [[buffer(1)]],\n"
        "    device SarState *st [[buffer(2)]],\n"
        "    constant SumP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint n_tgs [[threadgroups_per_grid]]) {\n"
        "    threadgroup float sm[8];\n"
        "    float mx = 0.0f; bool bad = false;\n"
        "    for (uint i = tgid * SAR_RED_TG + tid; i < P.count; i += n_tgs * SAR_RED_TG) {\n"
        "        float m;\n"
        "        if (P.is_cplx != 0u) {\n"
        "            float2 v = ld_c32(buf, i);\n"
        "            if (!isfinite(v.x) || !isfinite(v.y)) { bad = true; m = 0.0f; }\n"
        "            else m = safe_hypot2(v.x, v.y);\n"
        "        } else {\n"
        "            float v = buf[i];\n"
        "            if (!isfinite(v)) { bad = true; m = 0.0f; }\n"
        "            else m = fabs(v);\n"
        "        }\n"
        "        mx = max(mx, m);\n"
        "    }\n"
        "    if (bad) mark_nf(st);\n"
        "    float sgm = simd_max(mx);\n"
        "    if ((tid & 31u) == 0u) sm[tid >> 5u] = sgm;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float g = sm[0]; for (uint s = 1u; s < 8u; s++) g = max(g, sm[s]);\n"
        "        part_mx[tgid] = g;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sar_sum_max2(\n"
        "    device const float *part_mx [[buffer(0)]],\n"
        "    device SarState *st [[buffer(1)]],\n"
        "    constant SumP &P [[buffer(2)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float sm[8];\n"
        "    float mx = 0.0f;\n"
        "    for (uint i = tid; i < P.n_tgs; i += SAR_RED_TG) mx = max(mx, part_mx[i]);\n"
        "    float sgm = simd_max(mx);\n"
        "    if ((tid & 31u) == 0u) sm[tid >> 5u] = sgm;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float g = sm[0]; for (uint s = 1u; s < 8u; s++) g = max(g, sm[s]);\n"
        "        float sc = (g > 1.0e15f) ? g : 1.0f;\n"
        "        if (P.slot == 0u) st->in_scale = sc;\n"
        "        else if (P.slot == 1u) { st->out_scale = sc; st->peak_mag = g; }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sar_sum_sq1(\n"
        "    device const float *buf [[buffer(0)]],\n"
        "    device float2 *part_sq [[buffer(1)]],\n"
        "    device const SarState *st [[buffer(2)]],\n"
        "    constant SumP &P [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_index_in_threadgroup]],\n"
        "    uint n_tgs [[threadgroups_per_grid]]) {\n"
        "    threadgroup float2 sm[8];\n"
        "    float sc = (P.slot == 0u) ? st->in_scale : ((P.slot == 1u) ? st->out_scale : 1.0f);\n"
        "    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 1.0f;\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = tgid * SAR_RED_TG + tid; i < P.count; i += n_tgs * SAR_RED_TG) {\n"
        "        if (P.slot == 2u) {\n"
        "            float v = buf[i];\n"
        "            if (isfinite(v)) acc = df_add_f(acc, v);\n"
        "        } else if (P.is_cplx != 0u) {\n"
        "            float2 v = ld_c32(buf, i);\n"
        "            if (isfinite(v.x) && isfinite(v.y)) {\n"
        "                float rx = v.x * inv_sc, ry = v.y * inv_sc;\n"
        "                acc = df_add_f(acc, fma(rx, rx, ry * ry));\n"
        "            }\n"
        "        } else {\n"
        "            float v = buf[i];\n"
        "            if (isfinite(v)) { float rv = v * inv_sc; acc = df_add_f(acc, rv * rv); }\n"
        "        }\n"
        "    }\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        acc = df_add(acc, float2(simd_shuffle_down(acc.x, off), simd_shuffle_down(acc.y, off)));\n"
        "    }\n"
        "    if ((tid & 31u) == 0u) sm[tid >> 5u] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float2 g = sm[0]; for (uint s = 1u; s < 8u; s++) g = df_add(g, sm[s]);\n"
        "        part_sq[tgid] = g;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void sar_sum_sq2(\n"
        "    device const float2 *part_sq [[buffer(0)]],\n"
        "    device SarState *st [[buffer(1)]],\n"
        "    device float *summary_out [[buffer(2)]],\n"
        "    constant SumP &P [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float2 sm[8];\n"
        "    float2 acc = float2(0.0f);\n"
        "    for (uint i = tid; i < P.n_tgs; i += SAR_RED_TG) acc = df_add(acc, part_sq[i]);\n"
        "    for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "        acc = df_add(acc, float2(simd_shuffle_down(acc.x, off), simd_shuffle_down(acc.y, off)));\n"
        "    }\n"
        "    if ((tid & 31u) == 0u) sm[tid >> 5u] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid != 0u) return;\n"
        "    float2 g = sm[0]; for (uint s = 1u; s < 8u; s++) g = df_add(g, sm[s]);\n"
        "    if (P.slot == 0u) { st->in_sq_hi = g.x; st->in_sq_lo = g.y; }\n"
        "    else if (P.slot == 1u) { st->out_sq_hi = g.x; st->out_sq_lo = g.y; }\n"
        "    else { st->mean_coh_hi = g.x; st->mean_coh_lo = g.y; }\n"
        "    if (P.write_summary != 0u) {\n"
        "        float out_e = df_to_f(float2(st->out_sq_hi, st->out_sq_lo));\n"
        "        float sc = st->out_scale;\n"
        "        float rms = sc * sqrt(max(0.0f, out_e / max(1.0f, float(P.count))));\n"
        "        summary_out[0] = rms;\n"
        "        summary_out[1] = st->peak_mag;\n"
        "        summary_out[2] = float(st->iters_used);\n"
        "        uint ef = st->err_flags;\n"
        "        summary_out[3] = ((ef & 1u) != 0u) ? 1.0f : (((ef & 2u) != 0u) ? 2.0f : 0.0f);\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Per-Device Cached MTLLibrary & Compute Pipelines (ARC-Safe Cleanup)
// ---------------------------------------------------------------------------

typedef struct sar_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLBuffer> tw_c2c;
    id<MTLBuffer> tw_half;
    id<MTLBuffer> tw_dct;
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> copy_f32;
    id<MTLComputePipelineState> check_finite;
    id<MTLComputePipelineState> rc_prep_ref;
    id<MTLComputePipelineState> rc_fused_tg;
    id<MTLComputePipelineState> rc_fused_sg;
    id<MTLComputePipelineState> rc_big_load;
    id<MTLComputePipelineState> fft_global_stage;
    id<MTLComputePipelineState> rc_big_post;
    id<MTLComputePipelineState> bp_tiled;
    id<MTLComputePipelineState> transpose_c2c;
    id<MTLComputePipelineState> c2c_rows;
    id<MTLComputePipelineState> ok_rfm_stolt;
    id<MTLComputePipelineState> pga_peak_prof_4;
    id<MTLComputePipelineState> pga_peak_prof;
    id<MTLComputePipelineState> pga_choose_win;
    id<MTLComputePipelineState> pga_cross_4;
    id<MTLComputePipelineState> pga_cross;
    id<MTLComputePipelineState> pga_integrate;
    id<MTLComputePipelineState> pga_compensate;
    id<MTLComputePipelineState> pga_copy_phase;
    id<MTLComputePipelineState> insar_stage1;
    id<MTLComputePipelineState> insar_gold_p16_32;
    id<MTLComputePipelineState> insar_gold_p64;
    id<MTLComputePipelineState> insar_gold_norm;
    id<MTLComputePipelineState> transpose_f32;
    id<MTLComputePipelineState> dct2_rows;
    id<MTLComputePipelineState> dct2_col_poisson;
    id<MTLComputePipelineState> idct2_rows;
    id<MTLComputePipelineState> insar_build_rhs;
    id<MTLComputePipelineState> insar_wls_red1;
    id<MTLComputePipelineState> insar_wls_red2;
    id<MTLComputePipelineState> insar_wls_upd_p;
    id<MTLComputePipelineState> insar_wls_upd_xr;
    id<MTLComputePipelineState> insar_sub_mean;
    id<MTLComputePipelineState> sum_max1;
    id<MTLComputePipelineState> sum_max2;
    id<MTLComputePipelineState> sum_sq1;
    id<MTLComputePipelineState> sum_sq2;
} sar_gpu_cache;

static pthread_mutex_t g_sar_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static sar_gpu_cache *g_sar_caches[8];
static size_t g_sar_cache_count = 0u;

static void free_sar_cache(sar_gpu_cache *c)
{
    if (c == NULL) return;
    c->dev = nil;
    c->lib = nil;
    c->tw_c2c = nil;
    c->tw_half = nil;
    c->tw_dct = nil;
    c->zero_u32 = nil;
    c->copy_f32 = nil;
    c->check_finite = nil;
    c->rc_prep_ref = nil;
    c->rc_fused_tg = nil;
    c->rc_fused_sg = nil;
    c->rc_big_load = nil;
    c->fft_global_stage = nil;
    c->rc_big_post = nil;
    c->bp_tiled = nil;
    c->transpose_c2c = nil;
    c->c2c_rows = nil;
    c->ok_rfm_stolt = nil;
    c->pga_peak_prof_4 = nil;
    c->pga_peak_prof = nil;
    c->pga_choose_win = nil;
    c->pga_cross_4 = nil;
    c->pga_cross = nil;
    c->pga_integrate = nil;
    c->pga_compensate = nil;
    c->pga_copy_phase = nil;
    c->insar_stage1 = nil;
    c->insar_gold_p16_32 = nil;
    c->insar_gold_p64 = nil;
    c->insar_gold_norm = nil;
    c->transpose_f32 = nil;
    c->dct2_rows = nil;
    c->dct2_col_poisson = nil;
    c->idct2_rows = nil;
    c->insar_build_rhs = nil;
    c->insar_wls_red1 = nil;
    c->insar_wls_red2 = nil;
    c->insar_wls_upd_p = nil;
    c->insar_wls_upd_xr = nil;
    c->insar_sub_mean = nil;
    c->sum_max1 = nil;
    c->sum_max2 = nil;
    c->sum_sq1 = nil;
    c->sum_sq2 = nil;
    free(c);
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev,
                                            id<MTLLibrary> lib, NSString *name,
                                            char *msg, size_t msz)
{
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (fn == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "missing Metal function %s", name.UTF8String);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg && msz > 0u) {
        snprintf(msg, msz, "pipeline %s failed: %s", name.UTF8String,
                 err ? err.localizedDescription.UTF8String : "unknown");
    }
    return pso;
}

static sar_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                         size_t msz)
{
    pthread_mutex_lock(&g_sar_cache_lock);
    for (size_t i = 0u; i < g_sar_cache_count; i++) {
        if (g_sar_caches[i] != NULL && g_sar_caches[i]->dev == dev) {
            sar_gpu_cache *hit = g_sar_caches[i];
            pthread_mutex_unlock(&g_sar_cache_lock);
            return hit;
        }
    }

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSString *src =
        [NSString stringWithFormat:@"%@%@", sar_msl_part1(), sar_msl_part2()];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                           options:opts
                                             error:&err];
    if (lib == nil) {
        if (msg && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_sar_cache_lock);
        return NULL;
    }

    sar_gpu_cache *c = (sar_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for SAR GPU cache");
        pthread_mutex_unlock(&g_sar_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;

    // Upload exact double-precision twiddle tables once per device
    c->tw_c2c = [dev newBufferWithLength:BM_SAR_MAX_FFT * 8u
                                 options:MTLResourceStorageModeShared];
    c->tw_half = [dev newBufferWithLength:4096u * 8u
                                  options:MTLResourceStorageModeShared];
    c->tw_dct = [dev newBufferWithLength:4096u * 8u
                                 options:MTLResourceStorageModeShared];
    if (!c->tw_c2c || !c->tw_half || !c->tw_dct) {
        free_sar_cache(c);
        set_msg(msg, msz, "failed to allocate SAR twiddle buffers");
        pthread_mutex_unlock(&g_sar_cache_lock);
        return NULL;
    }
    float *t_c = (float *)c->tw_c2c.contents;
    for (uint32_t k = 0u; k < BM_SAR_MAX_FFT; k++) {
        const double ang =
            -SAR_GPU_TWO_PI * (double)k / (double)BM_SAR_MAX_FFT;
        t_c[2u * k] = (float)cos(ang);
        t_c[2u * k + 1u] = (float)sin(ang);
    }
    float *t_h = (float *)c->tw_half.contents;
    float *t_d = (float *)c->tw_dct.contents;
    memset(t_h, 0, 4096u * 8u);
    memset(t_d, 0, 4096u * 8u);
    for (uint32_t n = 16u; n <= BM_SAR_MAX_2D_FFT; n <<= 1u) {
        const uint32_t m = n >> 1u;
        const uint32_t off = sar_dct_tw_off(n);
        for (uint32_t k = 0u; k < m; k++) {
            const double ah = -SAR_GPU_TWO_PI * (double)k / (double)n;
            t_h[2u * (off + k)] = (float)cos(ah);
            t_h[2u * (off + k) + 1u] = (float)sin(ah);
            const double ad = -SAR_GPU_PI * (double)k / (2.0 * (double)n);
            t_d[2u * (off + k)] = (float)cos(ad);
            t_d[2u * (off + k) + 1u] = (float)sin(ad);
        }
    }

    c->zero_u32 = make_pso(dev, lib, @"sar_zero_u32", msg, msz);
    c->copy_f32 = make_pso(dev, lib, @"sar_copy_f32", msg, msz);
    c->check_finite = make_pso(dev, lib, @"sar_check_finite_f32", msg, msz);
    c->rc_prep_ref = make_pso(dev, lib, @"sar_rc_prep_ref", msg, msz);
    c->rc_fused_tg = make_pso(dev, lib, @"sar_rc_fused_tg", msg, msz);
    c->rc_fused_sg = make_pso(dev, lib, @"sar_rc_fused_sg", msg, msz);
    c->rc_big_load = make_pso(dev, lib, @"sar_rc_big_load", msg, msz);
    c->fft_global_stage = make_pso(dev, lib, @"sar_fft_global_stage", msg, msz);
    c->rc_big_post = make_pso(dev, lib, @"sar_rc_big_post", msg, msz);
    c->bp_tiled = make_pso(dev, lib, @"sar_bp_tiled", msg, msz);
    c->transpose_c2c = make_pso(dev, lib, @"sar_transpose_c2c", msg, msz);
    c->c2c_rows = make_pso(dev, lib, @"sar_c2c_rows", msg, msz);
    c->ok_rfm_stolt = make_pso(dev, lib, @"sar_ok_rfm_stolt_row_ifft", msg, msz);
    c->pga_peak_prof_4 = make_pso(dev, lib, @"sar_pga_peak_prof_4", msg, msz);
    c->pga_peak_prof = make_pso(dev, lib, @"sar_pga_peak_prof", msg, msz);
    c->pga_choose_win = make_pso(dev, lib, @"sar_pga_choose_win", msg, msz);
    c->pga_cross_4 = make_pso(dev, lib, @"sar_pga_cross_4", msg, msz);
    c->pga_cross = make_pso(dev, lib, @"sar_pga_cross", msg, msz);
    c->pga_integrate = make_pso(dev, lib, @"sar_pga_integrate", msg, msz);
    c->pga_compensate = make_pso(dev, lib, @"sar_pga_compensate", msg, msz);
    c->pga_copy_phase = make_pso(dev, lib, @"sar_pga_copy_phase", msg, msz);
    c->insar_stage1 = make_pso(dev, lib, @"sar_insar_stage1", msg, msz);
    c->insar_gold_p16_32 =
        make_pso(dev, lib, @"sar_insar_goldstein_p16_32", msg, msz);
    c->insar_gold_p64 = make_pso(dev, lib, @"sar_insar_goldstein_p64", msg, msz);
    c->insar_gold_norm =
        make_pso(dev, lib, @"sar_insar_goldstein_norm", msg, msz);
    c->transpose_f32 = make_pso(dev, lib, @"sar_transpose_f32", msg, msz);
    c->dct2_rows = make_pso(dev, lib, @"sar_dct2_rows", msg, msz);
    c->dct2_col_poisson = make_pso(dev, lib, @"sar_dct2_col_poisson", msg, msz);
    c->idct2_rows = make_pso(dev, lib, @"sar_idct2_rows", msg, msz);
    c->insar_build_rhs = make_pso(dev, lib, @"sar_insar_build_rhs", msg, msz);
    c->insar_wls_red1 = make_pso(dev, lib, @"sar_insar_wls_reduce1", msg, msz);
    c->insar_wls_red2 = make_pso(dev, lib, @"sar_insar_wls_reduce2", msg, msz);
    c->insar_wls_upd_p = make_pso(dev, lib, @"sar_insar_wls_upd_p", msg, msz);
    c->insar_wls_upd_xr = make_pso(dev, lib, @"sar_insar_wls_upd_xr", msg, msz);
    c->insar_sub_mean = make_pso(dev, lib, @"sar_insar_sub_mean", msg, msz);
    c->sum_max1 = make_pso(dev, lib, @"sar_sum_max1", msg, msz);
    c->sum_max2 = make_pso(dev, lib, @"sar_sum_max2", msg, msz);
    c->sum_sq1 = make_pso(dev, lib, @"sar_sum_sq1", msg, msz);
    c->sum_sq2 = make_pso(dev, lib, @"sar_sum_sq2", msg, msz);

    if (!c->zero_u32 || !c->copy_f32 || !c->check_finite || !c->rc_prep_ref ||
        !c->rc_fused_tg || !c->rc_fused_sg || !c->rc_big_load ||
        !c->fft_global_stage || !c->rc_big_post || !c->bp_tiled ||
        !c->transpose_c2c || !c->c2c_rows || !c->ok_rfm_stolt ||
        !c->pga_peak_prof_4 || !c->pga_peak_prof || !c->pga_choose_win ||
        !c->pga_cross_4 || !c->pga_cross ||
        !c->pga_integrate || !c->pga_compensate || !c->pga_copy_phase ||
        !c->insar_stage1 || !c->insar_gold_p16_32 || !c->insar_gold_p64 ||
        !c->insar_gold_norm || !c->transpose_f32 || !c->dct2_rows ||
        !c->dct2_col_poisson || !c->idct2_rows || !c->insar_build_rhs ||
        !c->insar_wls_red1 || !c->insar_wls_red2 || !c->insar_wls_upd_p ||
        !c->insar_wls_upd_xr || !c->insar_sub_mean || !c->sum_max1 ||
        !c->sum_max2 || !c->sum_sq1 || !c->sum_sq2) {
        free_sar_cache(c);
        pthread_mutex_unlock(&g_sar_cache_lock);
        return NULL;
    }

    if (g_sar_cache_count < 8u) g_sar_caches[g_sar_cache_count++] = c;
    pthread_mutex_unlock(&g_sar_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent-Gated Scratch Pool (ZERO addCompletedHandler!)
// ---------------------------------------------------------------------------

enum {
    SAR_SC_A0 = 0,
    SAR_SC_A1 = 1,
    SAR_SC_A2 = 2,
    SAR_SC_A3 = 3,
    SAR_SC_A4 = 4,
    SAR_SC_A5 = 5,
    SAR_SC_A6 = 6,
    SAR_SC_A7 = 7,
    SAR_SC_A8 = 8,
    SAR_SC_A9 = 9,
    SAR_SC_A10 = 10,
    SAR_SC_RED = 11,
    SAR_SC_DUMMY = 12,
    SAR_SC_PRIV_CNT = 13
};

enum {
    SAR_SC_SH_STATE = 0,
    SAR_SC_SH_INTERF = 1,
    SAR_SC_SH_COH = 2,
    SAR_SC_SH_WRAP = 3,
    SAR_SC_SH_CNT = 4
};

@interface BmSarScratch : NSObject {
@public
    id<MTLBuffer> _priv[SAR_SC_PRIV_CNT];
    id<MTLBuffer> _sh[SAR_SC_SH_CNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmSarScratch
@end

static int ensure_priv(BmSarScratch *sc, id<MTLDevice> dev, int idx,
                       size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) return 1;
    sc->_priv[idx] = [dev newBufferWithLength:bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx] != nil;
}

static int ensure_sh(BmSarScratch *sc, id<MTLDevice> dev, int idx, size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    if (sc->_sh[idx] != nil && sc->_sh[idx].length >= bytes) return 1;
    sc->_sh[idx] = [dev newBufferWithLength:bytes
                                    options:MTLResourceStorageModeShared];
    return sc->_sh[idx] != nil;
}

@interface BmSarScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmSarScratch *> *_slots;
}
- (BmSarScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmSarScratch *)sc;
@end

@implementation BmSarScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] initWithCapacity:8u];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmSarScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmSarScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmSarScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmSarScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmSarScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle Lifecycle & Adaptive Shape-Key-Aware Hetero Calibration
// ---------------------------------------------------------------------------

enum {
    SAR_OP_RC = 0,
    SAR_OP_BP = 1,
    SAR_OP_INSAR = 2,
    SAR_OP_COUNT = 3
};

typedef struct sar_hetero_state {
    double gpu_frac;
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
} sar_hetero_state;

struct bm_gpu_sar {
    bm_sar_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    sar_gpu_cache *cache;
    BmSarScratch *sync_scratch;
    BmSarScratchPool *encode_pool;
    float user_split_frac;
    sar_hetero_state hetero[SAR_OP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_sar_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static sar_gpu_cache *lazy_cache_build(bm_gpu_sar *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    sar_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_sar_build_lock);
    if (c->cache == NULL) {
        sar_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    sar_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_sar_build_lock);
    return out;
}

static sar_gpu_cache *lazy_cache_get(const bm_gpu_sar *ctx_in)
{
    return lazy_cache_build((bm_gpu_sar *)ctx_in, NULL, 0u);
}

static bm_status wait_event_spin(bm_gpu_sar *eng, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + SAR_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_sar *eng, id<MTLCommandBuffer> cb,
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

static inline bm_status state_err_to_status(uint32_t ef)
{
    if ((ef & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((ef & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    const double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * SAR_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = SAR_HETERO_RATE_WEIGHT * cur +
                (1.0 - SAR_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > SAR_HETERO_OH_CAP_NS) ns = SAR_HETERO_OH_CAP_NS;
    if (*slot <= 0.0 || (double)ns < *slot) {
        *slot = (double)ns;
    } else {
        *slot = 0.25 * (double)ns + 0.75 * (*slot);
    }
}

static int want_hetero_cal_wait(bm_gpu_sar *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return 0;
    sar_hetero_state *tr = &eng->hetero[op];
    return (tr->key != key || tr->calls < SAR_HETERO_CAL_CALLS ||
            tr->recal != 0u)
               ? 1
               : 0;
}

static double hetero_choose_frac(bm_gpu_sar *eng, int op, uint64_t key,
                                 double total_work, double init_frac)
{
    if (eng->user_split_frac > 0.0f) {
        double f = (double)eng->user_split_frac;
        if (f < 0.001) f = 0.001;
        if (f > 0.999) f = 0.999;
        return f;
    }
    sar_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = init_frac;
        return init_frac;
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0 && total_work > 0.0) {
        const double num = total_work / tr->cpu_rate - tr->gpu_launch_ns;
        const double den =
            total_work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double f = (den > 0.0) ? (num / den) : init_frac;
        if (f <= 0.0) {
            if (tr->recal != 0u) {
                tr->gpu_frac = SAR_HETERO_MIN_FRAC;
                return SAR_HETERO_MIN_FRAC;
            }
            tr->gpu_frac = 0.0;
            return 0.0;
        }
        if (f < SAR_HETERO_MIN_FRAC) f = SAR_HETERO_MIN_FRAC;
        if (f > SAR_HETERO_MAX_FRAC) f = SAR_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) >= SAR_HETERO_HYSTERESIS) tr->gpu_frac = f;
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
        if (d > 0.0 && d < (double)SAR_HETERO_OH_CAP_NS) return (uint64_t)d;
    }
    return 25000ull;
}

static void hetero_record(bm_gpu_sar *eng, int op, uint64_t key,
                          double gpu_work, double cpu_work, uint64_t gpu_ns,
                          uint64_t cpu_ns, uint64_t launch_ns, int used_wait_ts)
{
    if (eng->user_split_frac > 0.0f) return;
    sar_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    // Skip cold call 0 (verify) and call 1 (wake-up after idle GPU sleep)
    // so warm calls 2..CAL_CALLS-1 calibrate at steady-state GPU frequency.
    if (used_wait_ts && gpu_ns > 0ull && tr->calls >= 2u) {
        update_rate(&tr->gpu_rate, gpu_work, gpu_ns);
        update_rate(&tr->cpu_rate, cpu_work, cpu_ns);
        if (launch_ns > 0ull) update_latency(&tr->gpu_launch_ns, launch_ns);
    }
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static void hetero_record_cpu_fallback(bm_gpu_sar *eng, int op, uint64_t key)
{
    if (eng->user_split_frac > 0.0f) return;
    sar_hetero_state *tr = &eng->hetero[op];
    if (tr->key != key) return;
    tr->calls++;
    tr->recal = (tr->calls > 0u && (tr->calls & 63u) == 0u) ? 1u : 0u;
}

static uint32_t choose_hetero_gpu_items(uint32_t total, double frac,
                                        uint64_t step, uint32_t min_cpu)
{
    if (step == 0ull) step = 1ull;
    if (frac <= 0.0 || (uint64_t)total < step + (uint64_t)min_cpu) return 0u;
    uint64_t max_gpu = ((uint64_t)total - (uint64_t)min_cpu) / step * step;
    if (max_gpu < step) return 0u;
    uint64_t raw = (uint64_t)llround((double)total * frac);
    uint64_t g = ((raw + step / 2ull) / step) * step;
    if (g < step) g = step;
    if (g > max_gpu) g = max_gpu;
    return (uint32_t)g;
}

static bm_sar_mode resolve_sync_mode(bm_sar_mode req, int any_priv,
                                     uint64_t work, uint64_t min_gpu_work,
                                     uint64_t min_hetero_work)
{
    if (req == BM_SAR_GPU) return BM_SAR_GPU;
    if (req == BM_SAR_CPU) return BM_SAR_CPU;
    if (req == BM_SAR_HETERO) return BM_SAR_HETERO;
    if (any_priv) return BM_SAR_GPU;
    if (work < min_gpu_work) return BM_SAR_CPU;
    if (work >= min_hetero_work) return BM_SAR_HETERO;
    return BM_SAR_GPU;
}

static void finish_encode_scratch(bm_gpu_sar *eng, id<MTLCommandBuffer> cb,
                                  BmSarScratch *sc, bm_status st)
{
    if (st == BM_OK) {
        uint64_t next_sig = sc.doneSig + 1ull;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        sc.doneSig = next_sig;
    }
    [eng->encode_pool recycle:sc];
}

bm_status bm_gpu_sar_create(void *device, void *queue, bm_sar_mode mode,
                            bm_gpu_sar **out, char *message,
                            size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_sar_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size,
                    "command queue device does not match device");
            return BM_ERR_ARG;
        }
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                set_msg(message, message_size, "no Metal device available");
                return BM_ERR_METAL;
            }
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size,
                        "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        if (ev == nil) {
            set_msg(message, message_size,
                    "failed to create Metal shared event");
            return BM_ERR_METAL;
        }
        bm_gpu_sar *eng = (bm_gpu_sar *)calloc(1u, sizeof *eng);
        if (eng == NULL) {
            set_msg(message, message_size, "out of memory for bm_gpu_sar");
            return BM_ERR_MEMORY;
        }
        eng->mode = mode;
        eng->dev = dev;
        eng->queue = q;
        eng->event = ev;
        eng->sync_scratch = [[BmSarScratch alloc] init];
        eng->encode_pool = [[BmSarScratchPool alloc] init];
        if (eng->sync_scratch == nil || eng->encode_pool == nil) {
            eng->dev = nil;
            eng->queue = nil;
            eng->event = nil;
            eng->sync_scratch = nil;
            eng->encode_pool = nil;
            free(eng);
            set_msg(message, message_size, "out of memory for SAR scratch pool");
            return BM_ERR_MEMORY;
        }
        pthread_mutex_init(&eng->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_SAR_CPU && mode != BM_SAR_AUTO &&
        lazy_cache_build(eng, message, message_size) == NULL) {
        bm_gpu_sar_free(eng);
        return BM_ERR_METAL;
    }
        *out = eng;
        return BM_OK;
    }
}

void bm_gpu_sar_free(bm_gpu_sar *ctx)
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

bm_status bm_gpu_sar_set_split(bm_gpu_sar *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac) || gpu_frac < 0.0f || gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal Encoding Helpers (Zero-Wait Single-CB Composable Primitives)
// ---------------------------------------------------------------------------

static inline uint32_t fft_tg_threads(uint32_t n)
{
    if (n <= 128u) return 32u;
    if (n == 256u) return 64u;
    if (n == 512u) return 128u;
    if (n == 1024u) return 256u;
    return 512u;
}

static inline uint32_t choose_red_tgs(uint32_t count)
{
    uint32_t t = (count + SAR_RED_TG - 1u) / SAR_RED_TG;
    if (t < 1u) t = 1u;
    if (t > SAR_RED_MAX_TGS) t = SAR_RED_MAX_TGS;
    return t;
}

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc, sar_gpu_cache *c,
                         id<MTLBuffer> buf, size_t off, uint32_t cnt)
{
    [enc setComputePipelineState:c->zero_u32];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&cnt length:sizeof cnt atIndex:1];
    uint32_t nt = (cnt + SAR_RED_TG - 1u) / SAR_RED_TG;
    [enc dispatchThreadgroups:MTLSizeMake(nt > 0u ? nt : 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];
}

static void enc_zero_state(id<MTLComputeCommandEncoder> enc, sar_gpu_cache *c,
                           id<MTLBuffer> st_b)
{
    enc_zero_u32(enc, c, st_b, 0u,
                 (uint32_t)(sizeof(gpu_sar_state) / sizeof(uint32_t)));
}

static void enc_check_finite(id<MTLComputeCommandEncoder> enc, sar_gpu_cache *c,
                             id<MTLBuffer> buf, size_t off, id<MTLBuffer> st_b,
                             uint32_t cnt)
{
    [enc setComputePipelineState:c->check_finite];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBuffer:st_b offset:0u atIndex:1];
    [enc setBytes:&cnt length:sizeof cnt atIndex:2];
    uint32_t nt = choose_red_tgs(cnt);
    [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];
}

static void enc_scaled_summary(id<MTLComputeCommandEncoder> enc,
                               sar_gpu_cache *c, id<MTLBuffer> buf, size_t off,
                               id<MTLBuffer> red_b, id<MTLBuffer> st_b,
                               id<MTLBuffer> sum_b, size_t sum_off,
                               uint32_t count, uint32_t is_cplx, uint32_t slot,
                               uint32_t write_sum)
{
    uint32_t nt = choose_red_tgs(count);
    gpu_sar_sum_p sp = {count, is_cplx, slot, write_sum, nt, 0u, 0u, 0u};
    if (slot != 2u) {
        [enc setComputePipelineState:c->sum_max1];
        [enc setBuffer:buf offset:off atIndex:0];
        [enc setBuffer:red_b offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&sp length:sizeof sp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];

        [enc setComputePipelineState:c->sum_max2];
        [enc setBuffer:red_b offset:0u atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBytes:&sp length:sizeof sp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];
    }
    [enc setComputePipelineState:c->sum_sq1];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBuffer:red_b offset:0u atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&sp length:sizeof sp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];

    [enc setComputePipelineState:c->sum_sq2];
    [enc setBuffer:red_b offset:0u atIndex:0];
    [enc setBuffer:st_b offset:0u atIndex:1];
    [enc setBuffer:(sum_b != nil ? sum_b : red_b)
            offset:(sum_b != nil ? sum_off : 0u)
           atIndex:2];
    [enc setBytes:&sp length:sizeof sp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];
}

static void enc_transpose_c2c(id<MTLComputeCommandEncoder> enc,
                              sar_gpu_cache *c, id<MTLBuffer> src,
                              size_t src_off, id<MTLBuffer> dst, size_t dst_off,
                              id<MTLBuffer> st_b, uint32_t h, uint32_t w,
                              uint32_t chk_in, uint32_t chk_out)
{
    gpu_sar_tr_p tp = {h, w, chk_in, chk_out};
    [enc setComputePipelineState:c->transpose_c2c];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBuffer:st_b offset:0u atIndex:2];
    [enc setBytes:&tp length:sizeof tp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((w + 15u) / 16u, (h + 15u) / 16u, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
}

static void enc_transpose_f32(id<MTLComputeCommandEncoder> enc,
                              sar_gpu_cache *c, id<MTLBuffer> src,
                              size_t src_off, id<MTLBuffer> dst, size_t dst_off,
                              uint32_t h, uint32_t w)
{
    gpu_sar_tr_p tp = {h, w, 0u, 0u};
    [enc setComputePipelineState:c->transpose_f32];
    [enc setBuffer:src offset:src_off atIndex:0];
    [enc setBuffer:dst offset:dst_off atIndex:1];
    [enc setBytes:&tp length:sizeof tp atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((w + 15u) / 16u, (h + 15u) / 16u, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
}

static void enc_poisson_dct2d(id<MTLComputeCommandEncoder> enc,
                              sar_gpu_cache *c, id<MTLBuffer> rhs_b,
                              size_t rhs_off, id<MTLBuffer> dst_b,
                              size_t dst_off, id<MTLBuffer> t0_b,
                              id<MTLBuffer> t1_b, uint32_t ny, uint32_t nx)
{
    // 1. Row forward DCT-II: rhs[ny, nx] -> t0[ny, nx]
    gpu_sar_insar_p pr;
    memset(&pr, 0, sizeof pr);
    pr.ny = ny;
    pr.nx = nx;
    pr.dct_off = sar_dct_tw_off(nx);
    const uint32_t tx = fft_tg_threads(nx >> 1u);
    [enc setComputePipelineState:c->dct2_rows];
    [enc setBuffer:rhs_b offset:rhs_off atIndex:0];
    [enc setBuffer:t0_b offset:0u atIndex:1];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
    [enc setBuffer:c->tw_half offset:0u atIndex:3];
    [enc setBuffer:c->tw_dct offset:0u atIndex:4];
    [enc setBytes:&pr length:sizeof pr atIndex:5];
    [enc setThreadgroupMemoryLength:(NSUInteger)(2u * nx * sizeof(float))
                            atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(ny, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];

    // 2. Transpose t0[ny, nx] -> t1[nx, ny]
    enc_transpose_f32(enc, c, t0_b, 0u, t1_b, 0u, ny, nx);

    // 3. Fused Column DCT-II -> Neumann Poisson divide -> Column IDCT-II in t1[nx, ny]
    gpu_sar_insar_p pc;
    memset(&pc, 0, sizeof pc);
    pc.ny = ny;
    pc.nx = nx;
    pc.dct_off = sar_dct_tw_off(ny);
    const uint32_t ty = fft_tg_threads(ny >> 1u);
    [enc setComputePipelineState:c->dct2_col_poisson];
    [enc setBuffer:t1_b offset:0u atIndex:0];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
    [enc setBuffer:c->tw_half offset:0u atIndex:2];
    [enc setBuffer:c->tw_dct offset:0u atIndex:3];
    [enc setBytes:&pc length:sizeof pc atIndex:4];
    [enc setThreadgroupMemoryLength:(NSUInteger)(2u * ny * sizeof(float))
                            atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nx, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ty, 1u, 1u)];

    // 4. Transpose t1[nx, ny] -> t0[ny, nx]
    enc_transpose_f32(enc, c, t1_b, 0u, t0_b, 0u, nx, ny);

    // 5. Row inverse DCT-II: t0[ny, nx] -> dst[ny, nx]
    [enc setComputePipelineState:c->idct2_rows];
    [enc setBuffer:t0_b offset:0u atIndex:0];
    [enc setBuffer:dst_b offset:dst_off atIndex:1];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
    [enc setBuffer:c->tw_half offset:0u atIndex:3];
    [enc setBuffer:c->tw_dct offset:0u atIndex:4];
    [enc setBytes:&pr length:sizeof pr atIndex:5];
    [enc setThreadgroupMemoryLength:(NSUInteger)(2u * nx * sizeof(float))
                            atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(ny, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Internal Single-CB Encoders (Pre-Validate + Pre-Alloc Before Opening Encoder)
// ---------------------------------------------------------------------------

static bm_status enc_range_compress_impl(
    bm_gpu_sar *eng, id<MTLCommandBuffer> cb, BmSarScratch *sc,
    id<MTLBuffer> raw_b, size_t raw_off, id<MTLBuffer> ref_b, size_t ref_off,
    id<MTLBuffer> out_b, size_t out_off, id<MTLBuffer> sum_b, size_t sum_off,
    const bm_sar_range_compress_params *params, uint32_t a_start,
    uint32_t a_count, int want_stats)
{
    sar_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t n_fft = rc_resolve_nfft(params);
    const uint32_t out_len = rc_resolve_outlen(params);
    const uint32_t tg = fft_tg_threads(n_fft);
    const int use_sg = (n_fft <= 512u);
    const int use_big = (n_fft > 4096u);

    // Pre-validate PSO widths
    if (check_pso_tg(c->zero_u32, SAR_RED_TG) != BM_OK ||
        check_pso_tg(c->rc_prep_ref, tg) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    if (use_big) {
        if (check_pso_tg(c->rc_big_load, 256u) != BM_OK ||
            check_pso_tg(c->fft_global_stage, 256u) != BM_OK ||
            check_pso_tg(c->rc_big_post, 256u) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
    } else if (use_sg) {
        if (check_pso_tg(c->rc_fused_sg, 128u) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
    } else if (check_pso_tg(c->rc_fused_tg, tg) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    if (want_stats || sum_b != nil) {
        if (check_pso_tg(c->sum_max1, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_max2, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_sq1, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_sq2, SAR_RED_TG) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
    }

    // Pre-allocate ALL scratch BEFORE opening compute encoder
    if (!ensure_sh(sc, eng->dev, SAR_SC_SH_STATE, sizeof(gpu_sar_state)) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A0, (size_t)n_fft * 8u) ||
        !ensure_priv(sc, eng->dev, SAR_SC_RED, SAR_RED_MAX_TGS * 8u)) {
        return BM_ERR_MEMORY;
    }
    uint32_t big_chunk = 1u;
    if (use_big) {
        const size_t cap = (size_t)64u << 20;
        const size_t per_row = (size_t)n_fft * 16u;
        big_chunk = (uint32_t)(cap / per_row);
        if (big_chunk < 1u) big_chunk = 1u;
        if (big_chunk > a_count) big_chunk = a_count;
        if (!ensure_priv(sc, eng->dev, SAR_SC_A1,
                         (size_t)big_chunk * (size_t)n_fft * 8u) ||
            !ensure_priv(sc, eng->dev, SAR_SC_A2,
                         (size_t)big_chunk * (size_t)n_fft * 8u)) {
            return BM_ERR_MEMORY;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_b = sc->_sh[SAR_SC_SH_STATE];
    id<MTLBuffer> href_b = sc->_priv[SAR_SC_A0];
    enc_zero_state(enc, c, st_b);

    const int is_spec = (params->flags & BM_SAR_FLAG_REF_IS_SPECTRUM) != 0u;
    const int dechirp = (params->flags & BM_SAR_FLAG_DECHIRP) != 0u;

    if (want_stats) {
        enc_scaled_summary(enc, c, raw_b,
                           raw_off + (size_t)a_start * params->n_range * 8u,
                           sc->_priv[SAR_SC_RED], st_b, nil, 0u,
                           a_count * params->n_range, 1u, 0u, 0u);
    }

    // Prepare reference spectrum or dechirp weights
    gpu_sar_rc_p rp = {a_start,       a_count,     params->n_range,
                       params->ref_len, n_fft,      out_len,
                       (uint32_t)params->window,    params->flags,
                       0u,            0u,          0u,
                       0u};
    if (!use_big || is_spec || dechirp) {
        [enc setComputePipelineState:c->rc_prep_ref];
        [enc setBuffer:ref_b offset:ref_off atIndex:0];
        [enc setBuffer:href_b offset:0u atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&rp length:sizeof rp atIndex:4];
        [enc setThreadgroupMemoryLength:(NSUInteger)(use_big ? 64u : n_fft * 8u)
                                atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    } else {
        // Global FFT for ref when n_fft > 4096
        id<MTLBuffer> g0 = sc->_priv[SAR_SC_A1];
        id<MTLBuffer> g1 = sc->_priv[SAR_SC_A2];
        gpu_sar_rc_p lp = rp;
        lp.a_count = 1u;
        lp.stage_rad = 1u; // is_ref
        [enc setComputePipelineState:c->rc_big_load];
        [enc setBuffer:ref_b offset:ref_off atIndex:0];
        [enc setBuffer:href_b offset:0u atIndex:1];
        [enc setBuffer:g0 offset:0u atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&lp length:sizeof lp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n_fft + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        id<MTLBuffer> s0 = g0, s1 = g1;
        uint32_t m = 1u;
        while ((m << 2u) <= n_fft) {
            gpu_sar_rc_p sp = lp;
            sp.stage_m = m;
            sp.stage_rad = 4u;
            sp.stage_inv = 0u;
            [enc setComputePipelineState:c->fft_global_stage];
            [enc setBuffer:s0 offset:0u atIndex:0];
            [enc setBuffer:s1 offset:0u atIndex:1];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
            [enc setBytes:&sp length:sizeof sp atIndex:3];
            uint32_t nbf = n_fft >> 2u;
            [enc dispatchThreadgroups:MTLSizeMake((nbf + 255u) / 256u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            id<MTLBuffer> tmp = s0;
            s0 = s1;
            s1 = tmp;
            m <<= 2u;
        }
        if (m < n_fft) {
            gpu_sar_rc_p sp = lp;
            sp.stage_m = m;
            sp.stage_rad = 2u;
            sp.stage_inv = 0u;
            [enc setComputePipelineState:c->fft_global_stage];
            [enc setBuffer:s0 offset:0u atIndex:0];
            [enc setBuffer:s1 offset:0u atIndex:1];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
            [enc setBytes:&sp length:sizeof sp atIndex:3];
            uint32_t nbf = n_fft >> 1u;
            [enc dispatchThreadgroups:MTLSizeMake((nbf + 255u) / 256u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            id<MTLBuffer> tmp = s0;
            s0 = s1;
            s1 = tmp;
        }
        gpu_sar_rc_p pp = lp;
        pp.stage_rad = 0u; // conj / n_fft into s0, then copy to href_b
        [enc setComputePipelineState:c->rc_big_post];
        [enc setBuffer:s0 offset:0u atIndex:0];
        [enc setBuffer:href_b offset:0u atIndex:1];
        [enc setBuffer:out_b offset:out_off atIndex:2];
        [enc setBuffer:st_b offset:0u atIndex:3];
        [enc setBytes:&pp length:sizeof pp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((n_fft + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        // Copy s0 -> href_b (2*n_fft floats)
        uint32_t cnt_f = 2u * n_fft;
        [enc setComputePipelineState:c->copy_f32];
        [enc setBuffer:s0 offset:0u atIndex:0];
        [enc setBuffer:href_b offset:0u atIndex:1];
        [enc setBytes:&cnt_f length:sizeof cnt_f atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((cnt_f + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    // Run matched filter / dechirp across [a_start, a_start + a_count)
    if (!use_big) {
        if (use_sg) {
            [enc setComputePipelineState:c->rc_fused_sg];
            [enc setBuffer:raw_b offset:raw_off atIndex:0];
            [enc setBuffer:href_b offset:0u atIndex:1];
            [enc setBuffer:out_b offset:out_off atIndex:2];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:&rp length:sizeof rp atIndex:5];
            [enc setThreadgroupMemoryLength:(NSUInteger)(4u * n_fft * 8u)
                                    atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake((a_count + 3u) / 4u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            const int use_pp =
                (n_fft <= 2048u &&
                 (size_t)2u * (size_t)n_fft * 8u <=
                     (size_t)eng->dev.maxThreadgroupMemoryLength)
                    ? 1
                    : 0;
            gpu_sar_rc_p rp_tg = rp;
            if (use_pp) rp_tg.flags |= 4u;
            [enc setComputePipelineState:c->rc_fused_tg];
            [enc setBuffer:raw_b offset:raw_off atIndex:0];
            [enc setBuffer:href_b offset:0u atIndex:1];
            [enc setBuffer:out_b offset:out_off atIndex:2];
            [enc setBuffer:c->tw_c2c offset:0u atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:&rp_tg length:sizeof rp_tg atIndex:5];
            [enc setThreadgroupMemoryLength:(NSUInteger)((use_pp ? 2u : 1u) *
                                                         n_fft * 8u)
                                    atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(a_count, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        }
    } else {
        id<MTLBuffer> g0 = sc->_priv[SAR_SC_A1];
        id<MTLBuffer> g1 = sc->_priv[SAR_SC_A2];
        for (uint32_t off_a = 0u; off_a < a_count; off_a += big_chunk) {
            uint32_t cnt = a_count - off_a;
            if (cnt > big_chunk) cnt = big_chunk;
            gpu_sar_rc_p cp = rp;
            cp.a_start = a_start + off_a;
            cp.a_count = cnt;
            cp.stage_rad = 0u;
            [enc setComputePipelineState:c->rc_big_load];
            [enc setBuffer:raw_b offset:raw_off atIndex:0];
            [enc setBuffer:href_b offset:0u atIndex:1];
            [enc setBuffer:g0 offset:0u atIndex:2];
            [enc setBuffer:st_b offset:0u atIndex:3];
            [enc setBytes:&cp length:sizeof cp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((n_fft + 255u) / 256u, cnt,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            id<MTLBuffer> s0 = g0, s1 = g1;
            for (int pass = 0; pass < (dechirp ? 1 : 2); pass++) {
                uint32_t m = 1u;
                while ((m << 2u) <= n_fft) {
                    gpu_sar_rc_p sp = cp;
                    sp.stage_m = m;
                    sp.stage_rad = 4u;
                    sp.stage_inv = (uint32_t)pass;
                    [enc setComputePipelineState:c->fft_global_stage];
                    [enc setBuffer:s0 offset:0u atIndex:0];
                    [enc setBuffer:s1 offset:0u atIndex:1];
                    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
                    [enc setBytes:&sp length:sizeof sp atIndex:3];
                    uint32_t nbf = n_fft >> 2u;
                    [enc dispatchThreadgroups:MTLSizeMake((nbf + 255u) / 256u,
                                                          cnt, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    id<MTLBuffer> tmp = s0;
                    s0 = s1;
                    s1 = tmp;
                    m <<= 2u;
                }
                if (m < n_fft) {
                    gpu_sar_rc_p sp = cp;
                    sp.stage_m = m;
                    sp.stage_rad = 2u;
                    sp.stage_inv = (uint32_t)pass;
                    [enc setComputePipelineState:c->fft_global_stage];
                    [enc setBuffer:s0 offset:0u atIndex:0];
                    [enc setBuffer:s1 offset:0u atIndex:1];
                    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
                    [enc setBytes:&sp length:sizeof sp atIndex:3];
                    uint32_t nbf = n_fft >> 1u;
                    [enc dispatchThreadgroups:MTLSizeMake((nbf + 255u) / 256u,
                                                          cnt, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                    id<MTLBuffer> tmp = s0;
                    s0 = s1;
                    s1 = tmp;
                }
                if (pass == 0 && !dechirp) {
                    gpu_sar_rc_p mp = cp;
                    mp.stage_rad = 1u;
                    [enc setComputePipelineState:c->rc_big_post];
                    [enc setBuffer:s0 offset:0u atIndex:0];
                    [enc setBuffer:href_b offset:0u atIndex:1];
                    [enc setBuffer:out_b offset:out_off atIndex:2];
                    [enc setBuffer:st_b offset:0u atIndex:3];
                    [enc setBytes:&mp length:sizeof mp atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((n_fft + 255u) / 256u,
                                                          cnt, 1u)
                        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                }
            }
            gpu_sar_rc_p wp = cp;
            wp.stage_rad = 2u;
            [enc setComputePipelineState:c->rc_big_post];
            [enc setBuffer:s0 offset:0u atIndex:0];
            [enc setBuffer:href_b offset:0u atIndex:1];
            [enc setBuffer:out_b offset:out_off atIndex:2];
            [enc setBuffer:st_b offset:0u atIndex:3];
            [enc setBytes:&wp length:sizeof wp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((out_len + 255u) / 256u, cnt,
                                                  1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
    }

    if (want_stats || sum_b != nil) {
        enc_scaled_summary(enc, c, out_b,
                           out_off + (size_t)a_start * out_len * 8u,
                           sc->_priv[SAR_SC_RED], st_b, sum_b, sum_off,
                           a_count * out_len, 1u, 1u, sum_b != nil ? 1u : 0u);
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status enc_backproject_impl(
    bm_gpu_sar *eng, id<MTLCommandBuffer> cb, BmSarScratch *sc,
    id<MTLBuffer> rc_b, size_t rc_off, id<MTLBuffer> pos_b, size_t pos_off,
    id<MTLBuffer> dem_b, size_t dem_off, id<MTLBuffer> out_b, size_t out_off,
    id<MTLBuffer> sum_b, size_t sum_off,
    const bm_sar_backproject_params *params, uint32_t y_start, uint32_t y_count,
    int check_shared_inputs, int want_stats)
{
    sar_gpu_cache *c = lazy_cache_get(eng);
    if (check_pso_tg(c->zero_u32, SAR_RED_TG) != BM_OK ||
        check_pso_tg(c->check_finite, SAR_RED_TG) != BM_OK ||
        check_pso_tg(c->bp_tiled, 256u) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    if (want_stats || sum_b != nil) {
        if (check_pso_tg(c->sum_max1, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_max2, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_sq1, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_sq2, SAR_RED_TG) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
    }
    if (!ensure_sh(sc, eng->dev, SAR_SC_SH_STATE, sizeof(gpu_sar_state)) ||
        !ensure_priv(sc, eng->dev, SAR_SC_RED, SAR_RED_MAX_TGS * 8u) ||
        !ensure_priv(sc, eng->dev, SAR_SC_DUMMY, 64u)) {
        return BM_ERR_MEMORY;
    }

    const double cl =
        params->c_light == 0.0f ? (double)BM_SAR_C_LIGHT_DEFAULT
                                : (double)params->c_light;
    const double alpha = 2.0 * (double)params->f_carrier / cl;
    const float alpha_hi = (float)alpha;
    const float alpha_lo = (float)(alpha - (double)alpha_hi);
    const double ref_cyc = alpha * (double)params->r_ref;
    const float ref_cyc_mod1 = (float)(ref_cyc - rint(ref_cyc));

    gpu_sar_bp_p bp = {y_start,
                       y_count,
                       params->nx,
                       params->n_az,
                       params->n_range,
                       (uint32_t)params->interp,
                       dem_b != nil ? 1u : 0u,
                       params->f_carrier > 0.0f ? 1u : 0u,
                       params->x0,
                       params->y0,
                       params->z0,
                       params->dx,
                       params->dy,
                       params->r0,
                       1.0f / params->dr,
                       alpha_hi,
                       alpha_lo,
                       ref_cyc_mod1,
                       0.0f,
                       0.0f};

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_b = sc->_sh[SAR_SC_SH_STATE];
    enc_zero_state(enc, c, st_b);
    if (check_shared_inputs) {
        enc_check_finite(enc, c, rc_b, rc_off, st_b,
                         params->n_az * params->n_range * 2u);
        enc_check_finite(enc, c, pos_b, pos_off, st_b, params->n_az * 3u);
    }

    [enc setComputePipelineState:c->bp_tiled];
    [enc setBuffer:rc_b offset:rc_off atIndex:0];
    [enc setBuffer:pos_b offset:pos_off atIndex:1];
    [enc setBuffer:(dem_b != nil ? dem_b : sc->_priv[SAR_SC_DUMMY])
            offset:(dem_b != nil ? dem_off : 0u)
           atIndex:2];
    [enc setBuffer:out_b offset:out_off atIndex:3];
    [enc setBuffer:st_b offset:0u atIndex:4];
    [enc setBytes:&bp length:sizeof bp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((params->nx + 31u) / 32u,
                                          (y_count + 15u) / 16u, 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    if (want_stats || sum_b != nil) {
        enc_scaled_summary(enc, c, out_b,
                           out_off + (size_t)y_start * params->nx * 8u,
                           sc->_priv[SAR_SC_RED], st_b, sum_b, sum_off,
                           y_count * params->nx, 1u, 1u, sum_b != nil ? 1u : 0u);
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status enc_omega_k_impl(bm_gpu_sar *eng, id<MTLCommandBuffer> cb,
                                  BmSarScratch *sc, id<MTLBuffer> in_b,
                                  size_t in_off, id<MTLBuffer> out_b,
                                  size_t out_off, id<MTLBuffer> sum_b,
                                  size_t sum_off,
                                  const bm_sar_omega_k_params *params,
                                  int want_stats)
{
    sar_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t na = params->n_az, nr = params->n_range;
    const uint32_t tr = fft_tg_threads(nr), ta = fft_tg_threads(na);
    if (check_pso_tg(c->zero_u32, SAR_RED_TG) != BM_OK ||
        check_pso_tg(c->transpose_c2c, 256u) != BM_OK ||
        check_pso_tg(c->c2c_rows, tr) != BM_OK ||
        check_pso_tg(c->c2c_rows, ta) != BM_OK ||
        check_pso_tg(c->ok_rfm_stolt, tr) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    if (want_stats || sum_b != nil) {
        if (check_pso_tg(c->sum_max1, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_max2, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_sq1, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_sq2, SAR_RED_TG) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
    }

    const size_t c_bytes = (size_t)na * (size_t)nr * 8u;
    if (!ensure_sh(sc, eng->dev, SAR_SC_SH_STATE, sizeof(gpu_sar_state)) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A0, c_bytes) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A1, c_bytes) ||
        !ensure_priv(sc, eng->dev, SAR_SC_RED, SAR_RED_MAX_TGS * 8u)) {
        return BM_ERR_MEMORY;
    }

    const double cl =
        params->c_light == 0.0f ? (double)BM_SAR_C_LIGHT_DEFAULT
                                : (double)params->c_light;
    const double kr0 = 2.0 * SAR_GPU_TWO_PI * (double)params->f_carrier / cl;
    const double dkr = SAR_GPU_TWO_PI / ((double)nr * (double)params->dr);
    const double dkx = SAR_GPU_TWO_PI / ((double)na * (double)params->dx_az);
    const double r_ref =
        params->r_ref > 0.0f
            ? (double)params->r_ref
            : (double)params->r0 + 0.5 * (double)nr * (double)params->dr;
    const double sq = (double)params->squint_rad;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_b = sc->_sh[SAR_SC_SH_STATE];
    id<MTLBuffer> a0 = sc->_priv[SAR_SC_A0];
    id<MTLBuffer> a1 = sc->_priv[SAR_SC_A1];
    enc_zero_state(enc, c, st_b);

    if (want_stats) {
        enc_scaled_summary(enc, c, in_b, in_off, sc->_priv[SAR_SC_RED], st_b,
                           nil, 0u, na * nr, 1u, 0u, 0u);
    }

    // 1. Forward Range FFT: in[na, nr] -> a0[na, nr] (checks input finiteness)
    gpu_sar_ok_p p_rfwd;
    memset(&p_rfwd, 0, sizeof p_rfwd);
    p_rfwd.n_az = na;
    p_rfwd.n_range = nr;
    p_rfwd.inv_dir = 0u;
    p_rfwd.pad0 = 1u; // check finiteness
    p_rfwd.scale = 1.0f;
    [enc setComputePipelineState:c->c2c_rows];
    [enc setBuffer:in_b offset:in_off atIndex:0];
    [enc setBuffer:a0 offset:0u atIndex:1];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&p_rfwd length:sizeof p_rfwd atIndex:4];
    [enc setThreadgroupMemoryLength:(NSUInteger)((nr <= 1024u ? 2u : 1u) * nr * 8u)
                            atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(na, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tr, 1u, 1u)];

    // 2. Transpose a0[na, nr] -> a1[nr, na]
    enc_transpose_c2c(enc, c, a0, 0u, a1, 0u, st_b, na, nr, 0u, 0u);

    // 3. Forward Azimuth FFT in-place on a1[nr, na]
    gpu_sar_ok_p p_afwd;
    memset(&p_afwd, 0, sizeof p_afwd);
    p_afwd.n_az = nr;
    p_afwd.n_range = na;
    p_afwd.inv_dir = 0u;
    p_afwd.scale = 1.0f;
    [enc setComputePipelineState:c->c2c_rows];
    [enc setBuffer:a1 offset:0u atIndex:0];
    [enc setBuffer:a1 offset:0u atIndex:1];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&p_afwd length:sizeof p_afwd atIndex:4];
    [enc setThreadgroupMemoryLength:(NSUInteger)((na <= 1024u ? 2u : 1u) * na * 8u)
                            atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nr, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ta, 1u, 1u)];

    // 4. Transpose a1[nr, na] -> a0[na, nr]
    enc_transpose_c2c(enc, c, a1, 0u, a0, 0u, st_b, nr, na, 0u, 0u);

    // 5. FUSED RFM + Stolt Interpolation + Range IFFT in TG SRAM on a0[na, nr]!
    const double sin_half_sq = sin(0.5 * sq);
    const double ky0_minus_kr0 = -2.0 * kr0 * sin_half_sq * sin_half_sq;
    gpu_sar_ok_p p_ok = {na,
                         nr,
                         (uint32_t)params->interp,
                         (params->flags & BM_SAR_FLAG_OMEGA_K_RFM_ONLY) != 0u
                             ? 1u
                             : 0u,
                         1u,
                         0u,
                         (float)kr0,
                         (float)dkr,
                         (float)(1.0 / dkr),
                         (float)dkx,
                         (float)(kr0 * sin(sq)),
                         (float)(kr0 * cos(sq)),
                         (float)((double)na * dkx),
                         (float)(r_ref * (1.0 / SAR_GPU_TWO_PI)),
                         (float)((r_ref - (double)params->r0) /
                                 ((double)nr * (double)params->dr)),
                         1.0f,
                         (float)ky0_minus_kr0,
                         0.0f};
    [enc setComputePipelineState:c->ok_rfm_stolt];
    [enc setBuffer:a0 offset:0u atIndex:0];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:1];
    [enc setBytes:&p_ok length:sizeof p_ok atIndex:2];
    [enc setThreadgroupMemoryLength:(NSUInteger)((nr <= 1024u ? 2u : 1u) * nr * 8u)
                            atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(na, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tr, 1u, 1u)];

    // 6. Transpose a0[na, nr] -> a1[nr, na]
    enc_transpose_c2c(enc, c, a0, 0u, a1, 0u, st_b, na, nr, 0u, 0u);

    // 7. Inverse Azimuth FFT on a1[nr, na] with 1/(na*nr) scale
    gpu_sar_ok_p p_ainv;
    memset(&p_ainv, 0, sizeof p_ainv);
    p_ainv.n_az = nr;
    p_ainv.n_range = na;
    p_ainv.inv_dir = 1u;
    p_ainv.scale = (float)(1.0 / ((double)na * (double)nr));
    [enc setComputePipelineState:c->c2c_rows];
    [enc setBuffer:a1 offset:0u atIndex:0];
    [enc setBuffer:a1 offset:0u atIndex:1];
    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
    [enc setBuffer:st_b offset:0u atIndex:3];
    [enc setBytes:&p_ainv length:sizeof p_ainv atIndex:4];
    [enc setThreadgroupMemoryLength:(NSUInteger)((na <= 1024u ? 2u : 1u) * na * 8u)
                            atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(nr, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(ta, 1u, 1u)];

    // 8. Transpose a1[nr, na] -> out[na, nr] (checks output finiteness)
    enc_transpose_c2c(enc, c, a1, 0u, out_b, out_off, st_b, nr, na, 0u, 1u);

    if (want_stats || sum_b != nil) {
        enc_scaled_summary(enc, c, out_b, out_off, sc->_priv[SAR_SC_RED], st_b,
                           sum_b, sum_off, na * nr, 1u, 1u,
                           sum_b != nil ? 1u : 0u);
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status enc_pga_impl(bm_gpu_sar *eng, id<MTLCommandBuffer> cb,
                              BmSarScratch *sc, id<MTLBuffer> in_b,
                              size_t in_off, id<MTLBuffer> out_b,
                              size_t out_off, id<MTLBuffer> pe_b, size_t pe_off,
                              id<MTLBuffer> sum_b, size_t sum_off,
                              const bm_sar_pga_params *params, int want_stats)
{
    sar_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t na = params->n_az, nr = params->n_range;
    const uint32_t ta = fft_tg_threads(na);
    const int use_pga4 = (na <= (ta << 2u)) ? 1 : 0;
    id<MTLComputePipelineState> pso_peak =
        use_pga4 ? c->pga_peak_prof_4 : c->pga_peak_prof;
    id<MTLComputePipelineState> pso_cross =
        use_pga4 ? c->pga_cross_4 : c->pga_cross;
    if (check_pso_tg(c->zero_u32, SAR_RED_TG) != BM_OK ||
        check_pso_tg(c->transpose_c2c, 256u) != BM_OK ||
        check_pso_tg(pso_peak, ta) != BM_OK ||
        check_pso_tg(c->pga_choose_win, 256u) != BM_OK ||
        check_pso_tg(pso_cross, ta) != BM_OK ||
        check_pso_tg(c->pga_integrate, 256u) != BM_OK ||
        check_pso_tg(c->pga_compensate, ta) != BM_OK ||
        check_pso_tg(c->pga_copy_phase, 256u) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    if (want_stats || sum_b != nil) {
        if (check_pso_tg(c->sum_max1, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_max2, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_sq1, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_sq2, SAR_RED_TG) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
    }

    const uint32_t n_pt = nr < SAR_PGA_MAX_PART_TGS ? nr : SAR_PGA_MAX_PART_TGS;
    const size_t w_bytes = (size_t)na * (size_t)nr * 8u;
    if (!ensure_sh(sc, eng->dev, SAR_SC_SH_STATE, sizeof(gpu_sar_state)) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A0, w_bytes) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A1, (size_t)nr * 4u) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A2, (size_t)n_pt * na * 8u) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A3, (size_t)na * 4u) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A4, (size_t)n_pt * na * 16u) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A5, (size_t)na * 4u) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A6, (size_t)na * 8u) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A7, (size_t)na * 8u) ||
        !ensure_priv(sc, eng->dev, SAR_SC_RED, SAR_RED_MAX_TGS * 8u)) {
        return BM_ERR_MEMORY;
    }

    uint32_t init_h = 0u, min_h = 0u;
    float thr = 0.0f;
    pga_resolve_win(params, &init_h, &min_h, &thr);
    const double sum_dm2 =
        (double)na * ((double)na * (double)na - 1.0) / 12.0;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_b = sc->_sh[SAR_SC_SH_STATE];
    id<MTLBuffer> w_b = sc->_priv[SAR_SC_A0];
    id<MTLBuffer> pk_b = sc->_priv[SAR_SC_A1];
    id<MTLBuffer> pprof_b = sc->_priv[SAR_SC_A2];
    id<MTLBuffer> psum_b = sc->_priv[SAR_SC_A3];
    id<MTLBuffer> pcr_b = sc->_priv[SAR_SC_A4];
    id<MTLBuffer> pstep_b = sc->_priv[SAR_SC_A5];
    id<MTLBuffer> ptot_b = sc->_priv[SAR_SC_A6];
    id<MTLBuffer> ccs_b = sc->_priv[SAR_SC_A7];

    enc_zero_state(enc, c, st_b);
    if (want_stats) {
        enc_scaled_summary(enc, c, in_b, in_off, sc->_priv[SAR_SC_RED], st_b,
                           nil, 0u, na * nr, 1u, 0u, 0u);
    }

    // Transpose in[na, nr] -> W[nr, na] once (checks input finiteness)
    enc_transpose_c2c(enc, c, in_b, in_off, w_b, 0u, st_b, na, nr, 1u, 0u);

    gpu_sar_pga_p pp = {na,
                        nr,
                        0u,
                        init_h,
                        min_h,
                        (params->flags & BM_SAR_FLAG_PGA_GEOMETRIC_WIN) != 0u
                            ? 1u
                            : 0u,
                        n_pt,
                        0u,
                        thr,
                        1.0f / (float)na,
                        0.5f * (float)(na - 1u),
                        (float)(1.0 / sum_dm2)};

    for (uint32_t it = 0u; it < params->n_iters; it++) {
        pp.iter = it;

        // 1. Peak select + shifted power profile
        [enc setComputePipelineState:pso_peak];
        [enc setBuffer:w_b offset:0u atIndex:0];
        [enc setBuffer:pk_b offset:0u atIndex:1];
        [enc setBuffer:pprof_b offset:0u atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc setThreadgroupMemoryLength:(NSUInteger)(na * 4u) atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_pt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(ta, 1u, 1u)];

        // 2. Choose adaptive (or geometric) window half-width
        [enc setComputePipelineState:c->pga_choose_win];
        [enc setBuffer:pprof_b offset:0u atIndex:0];
        [enc setBuffer:psum_b offset:0u atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // 3. Windowed shifted FFT + Wahl-Eichel ML phase-gradient cross-corr
        [enc setComputePipelineState:pso_cross];
        [enc setBuffer:w_b offset:0u atIndex:0];
        [enc setBuffer:pk_b offset:0u atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBuffer:pcr_b offset:0u atIndex:3];
        [enc setBuffer:st_b offset:0u atIndex:4];
        [enc setBytes:&pp length:sizeof pp atIndex:5];
        [enc setThreadgroupMemoryLength:(NSUInteger)(((use_pga4 && na <= 1024u)
                                                          ? 2u
                                                          : 1u) *
                                                     na * 8u)
                                atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(n_pt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(ta, 1u, 1u)];

        // 4. Integrate phase gradient + linear-ramp detrending
        [enc setComputePipelineState:c->pga_integrate];
        [enc setBuffer:pcr_b offset:0u atIndex:0];
        [enc setBuffer:pstep_b offset:0u atIndex:1];
        [enc setBuffer:ptot_b offset:0u atIndex:2];
        [enc setBuffer:ccs_b offset:0u atIndex:3];
        [enc setBuffer:st_b offset:0u atIndex:4];
        [enc setBytes:&pp length:sizeof pp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // 5. Phase-error compensation in TG SRAM
        [enc setComputePipelineState:c->pga_compensate];
        [enc setBuffer:w_b offset:0u atIndex:0];
        [enc setBuffer:ccs_b offset:0u atIndex:1];
        [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
        [enc setBytes:&pp length:sizeof pp atIndex:3];
        [enc setThreadgroupMemoryLength:(NSUInteger)((na <= 1024u ? 2u : 1u) *
                                                     na * 8u)
                                atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(nr, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(ta, 1u, 1u)];
    }

    // Transpose W[nr, na] -> out[na, nr] once (checks output finiteness)
    enc_transpose_c2c(enc, c, w_b, 0u, out_b, out_off, st_b, nr, na, 0u, 1u);

    if (pe_b != nil) {
        [enc setComputePipelineState:c->pga_copy_phase];
        [enc setBuffer:ptot_b offset:0u atIndex:0];
        [enc setBuffer:pe_b offset:pe_off atIndex:1];
        [enc setBytes:&na length:sizeof na atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((na + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (want_stats || sum_b != nil) {
        enc_scaled_summary(enc, c, out_b, out_off, sc->_priv[SAR_SC_RED], st_b,
                           sum_b, sum_off, na * nr, 1u, 1u,
                           sum_b != nil ? 1u : 0u);
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status enc_insar_stage2_3_impl(
    bm_gpu_sar *eng, id<MTLCommandBuffer> cb, BmSarScratch *sc,
    id<MTLBuffer> interf_in_b, size_t interf_in_off, id<MTLBuffer> coh_in_b,
    size_t coh_in_off, id<MTLBuffer> wrap_in_b, size_t wrap_in_off,
    id<MTLBuffer> unw_b, size_t unw_off, id<MTLBuffer> coh_out_b,
    size_t coh_out_off, id<MTLBuffer> wrap_out_b, size_t wrap_out_off,
    id<MTLBuffer> interf_out_b, size_t interf_out_off, id<MTLBuffer> sum_b,
    size_t sum_off, const bm_sar_insar_params *params, int zero_state,
    int want_stats)
{
    sar_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t ny = params->ny, nx = params->nx;
    const uint32_t n_pix = ny * nx;
    const size_t r_bytes = (size_t)n_pix * 4u;
    const size_t c_bytes = (size_t)n_pix * 8u;
    const int do_gold = params->goldstein_alpha > 0.0f;
    const int do_wls = params->wls_iters > 0u;
    const uint32_t P =
        params->goldstein_patch == 0u ? 32u : params->goldstein_patch;
    const uint32_t tx = fft_tg_threads(nx >> 1u), ty = fft_tg_threads(ny >> 1u);

    if (check_pso_tg(c->zero_u32, SAR_RED_TG) != BM_OK ||
        check_pso_tg(c->copy_f32, 256u) != BM_OK ||
        check_pso_tg(c->check_finite, SAR_RED_TG) != BM_OK ||
        check_pso_tg(c->transpose_f32, 256u) != BM_OK ||
        check_pso_tg(c->dct2_rows, tx) != BM_OK ||
        check_pso_tg(c->dct2_col_poisson, ty) != BM_OK ||
        check_pso_tg(c->idct2_rows, tx) != BM_OK ||
        check_pso_tg(c->insar_build_rhs, 256u) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    if (do_gold) {
        if (check_pso_tg(P == 64u ? c->insar_gold_p64 : c->insar_gold_p16_32,
                         256u) != BM_OK ||
            check_pso_tg(c->insar_gold_norm, 256u) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
    }
    if (do_wls) {
        if (check_pso_tg(c->insar_wls_red1, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->insar_wls_red2, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->insar_wls_upd_p, 256u) != BM_OK ||
            check_pso_tg(c->insar_wls_upd_xr, 256u) != BM_OK ||
            check_pso_tg(c->insar_sub_mean, 256u) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
    }
    if (want_stats || sum_b != nil) {
        if (check_pso_tg(c->sum_max1, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_max2, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_sq1, SAR_RED_TG) != BM_OK ||
            check_pso_tg(c->sum_sq2, SAR_RED_TG) != BM_OK) {
            return BM_ERR_UNSUPPORTED;
        }
    }

    // Scratch slots: A3=rhs/r, A4=t0, A5=t1, A6=gold_out/wx, A7=gold_p64/wy,
    // A8=z, A9=p, A10=ap (Note: A0=interf_a, A1=coh, A2=wrap in full-GPU path)
    if (!ensure_sh(sc, eng->dev, SAR_SC_SH_STATE, sizeof(gpu_sar_state)) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A3, r_bytes) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A4, r_bytes) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A5, r_bytes) ||
        !ensure_priv(sc, eng->dev, SAR_SC_RED, SAR_RED_MAX_TGS * 8u) ||
        !ensure_priv(sc, eng->dev, SAR_SC_DUMMY, 64u)) {
        return BM_ERR_MEMORY;
    }
    if (do_gold) {
        if (!ensure_priv(sc, eng->dev, SAR_SC_A6, c_bytes)) return BM_ERR_MEMORY;
        if (P == 64u) {
            const uint32_t npy = (ny - P) / 32u + 1u;
            const uint32_t npx = (nx - P) / 32u + 1u;
            const size_t ntiles =
                (size_t)((npy + 1u) / 2u) * (size_t)((npx + 1u) / 2u);
            if (!ensure_priv(sc, eng->dev, SAR_SC_A7, ntiles * 4096u * 8u)) {
                return BM_ERR_MEMORY;
            }
        }
    }
    if (do_wls) {
        // Need separate wx/wy/z/p/ap: use A6 (wx, reused after goldstein copy!)
        // Wait: if do_gold && interf_out_b == nil, we copy interf_out BEFORE reusing A6!
        if (!ensure_priv(sc, eng->dev, SAR_SC_A6, c_bytes > r_bytes ? c_bytes : r_bytes) ||
            !ensure_priv(sc, eng->dev, SAR_SC_A7, r_bytes) ||
            !ensure_priv(sc, eng->dev, SAR_SC_A8, r_bytes) ||
            !ensure_priv(sc, eng->dev, SAR_SC_A9, r_bytes) ||
            !ensure_priv(sc, eng->dev, SAR_SC_A10, r_bytes)) {
            return BM_ERR_MEMORY;
        }
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_b = sc->_sh[SAR_SC_SH_STATE];
    if (zero_state) enc_zero_state(enc, c, st_b);

    id<MTLBuffer> final_i = interf_in_b;
    size_t final_i_off = interf_in_off;
    id<MTLBuffer> cur_wrap = wrap_in_b;
    size_t cur_wrap_off = wrap_in_off;

    // Stage 2: Optional 4-color 50%-overlapping Goldstein adaptive spectral filter
    if (do_gold) {
        id<MTLBuffer> gold_b = sc->_priv[SAR_SC_A6];
        enc_zero_u32(enc, c, gold_b, 0u, n_pix * 2u);
        const uint32_t step = P >> 1u;
        const uint32_t npy = (ny - P) / step + 1u;
        const uint32_t npx = (nx - P) / step + 1u;
        gpu_sar_insar_p gp;
        memset(&gp, 0, sizeof gp);
        gp.ny = ny;
        gp.nx = nx;
        gp.patch = P;
        gp.npy = npy;
        gp.npx = npx;
        gp.gold_alpha = params->goldstein_alpha;
        for (uint32_t cy = 0u; cy < 2u; cy++) {
            for (uint32_t cx = 0u; cx < 2u; cx++) {
                uint32_t ncy = (npy > cy) ? ((npy - 1u - cy) / 2u + 1u) : 0u;
                uint32_t ncx = (npx > cx) ? ((npx - 1u - cx) / 2u + 1u) : 0u;
                if (ncy == 0u || ncx == 0u) continue;
                gp.cy = cy;
                gp.cx = cx;
                if (P == 64u) {
                    [enc setComputePipelineState:c->insar_gold_p64];
                    [enc setBuffer:interf_in_b offset:interf_in_off atIndex:0];
                    [enc setBuffer:gold_b offset:0u atIndex:1];
                    [enc setBuffer:sc->_priv[SAR_SC_A7] offset:0u atIndex:2];
                    [enc setBuffer:c->tw_c2c offset:0u atIndex:3];
                    [enc setBytes:&gp length:sizeof gp atIndex:4];
                } else {
                    [enc setComputePipelineState:c->insar_gold_p16_32];
                    [enc setBuffer:interf_in_b offset:interf_in_off atIndex:0];
                    [enc setBuffer:gold_b offset:0u atIndex:1];
                    [enc setBuffer:c->tw_c2c offset:0u atIndex:2];
                    [enc setBytes:&gp length:sizeof gp atIndex:3];
                }
                [enc dispatchThreadgroups:MTLSizeMake(ncx, ncy, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
        }
        [enc setComputePipelineState:c->insar_gold_norm];
        [enc setBuffer:gold_b offset:0u atIndex:0];
        [enc setBuffer:cur_wrap offset:cur_wrap_off atIndex:1];
        [enc setBuffer:st_b offset:0u atIndex:2];
        [enc setBytes:&gp length:sizeof gp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((nx + 15u) / 16u,
                                              (ny + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        final_i = gold_b;
        final_i_off = 0u;
    }

    // Copy optional outputs BEFORE WLS reuses A6/A7!
    if (coh_out_b != nil && (coh_out_b != coh_in_b || coh_out_off != coh_in_off)) {
        [enc setComputePipelineState:c->copy_f32];
        [enc setBuffer:coh_in_b offset:coh_in_off atIndex:0];
        [enc setBuffer:coh_out_b offset:coh_out_off atIndex:1];
        [enc setBytes:&n_pix length:sizeof n_pix atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n_pix + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    if (wrap_out_b != nil &&
        (wrap_out_b != cur_wrap || wrap_out_off != cur_wrap_off)) {
        [enc setComputePipelineState:c->copy_f32];
        [enc setBuffer:cur_wrap offset:cur_wrap_off atIndex:0];
        [enc setBuffer:wrap_out_b offset:wrap_out_off atIndex:1];
        [enc setBytes:&n_pix length:sizeof n_pix atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((n_pix + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    if (interf_out_b != nil &&
        (interf_out_b != final_i || interf_out_off != final_i_off)) {
        uint32_t cnt2 = 2u * n_pix;
        [enc setComputePipelineState:c->copy_f32];
        [enc setBuffer:final_i offset:final_i_off atIndex:0];
        [enc setBuffer:interf_out_b offset:interf_out_off atIndex:1];
        [enc setBytes:&cnt2 length:sizeof cnt2 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((cnt2 + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    // Stage 3: 2D DCT-II Neumann Poisson or DCT-Preconditioned WLS-PCG
    id<MTLBuffer> rhs_b = sc->_priv[SAR_SC_A3];
    id<MTLBuffer> t0_b = sc->_priv[SAR_SC_A4];
    id<MTLBuffer> t1_b = sc->_priv[SAR_SC_A5];
    id<MTLBuffer> red_b = sc->_priv[SAR_SC_RED];

    if (!do_wls) {
        gpu_sar_insar_p bp;
        memset(&bp, 0, sizeof bp);
        bp.ny = ny;
        bp.nx = nx;
        bp.iter = 0u; // unweighted
        [enc setComputePipelineState:c->insar_build_rhs];
        [enc setBuffer:cur_wrap offset:cur_wrap_off atIndex:0];
        [enc setBuffer:coh_in_b offset:coh_in_off atIndex:1];
        [enc setBuffer:rhs_b offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SAR_SC_DUMMY] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SAR_SC_DUMMY] offset:0u atIndex:4];
        [enc setBuffer:unw_b offset:unw_off atIndex:5];
        [enc setBytes:&bp length:sizeof bp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((nx + 15u) / 16u,
                                              (ny + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        enc_poisson_dct2d(enc, c, rhs_b, 0u, unw_b, unw_off, t0_b, t1_b, ny,
                          nx);
    } else {
        id<MTLBuffer> wx_b = sc->_priv[SAR_SC_A6];
        id<MTLBuffer> wy_b = sc->_priv[SAR_SC_A7];
        id<MTLBuffer> z_b = sc->_priv[SAR_SC_A8];
        id<MTLBuffer> p_b = sc->_priv[SAR_SC_A9];
        id<MTLBuffer> ap_b = sc->_priv[SAR_SC_A10];
        const uint32_t nt = choose_red_tgs(n_pix);
        const float w_fl = params->weight_floor > 0.0f
                               ? params->weight_floor
                               : SAR_DEFAULT_WEIGHT_FLOOR;
        const float rtol = params->wls_rtol > 0.0f ? params->wls_rtol
                                                   : SAR_DEFAULT_WLS_RTOL;
        const uint32_t fix =
            (params->flags & BM_SAR_FLAG_INSAR_FIXED_ITERS) != 0u ? 1u : 0u;

        gpu_sar_insar_p wp;
        memset(&wp, 0, sizeof wp);
        wp.ny = ny;
        wp.nx = nx;
        wp.iter = 1u; // weighted
        wp.fixed_it = fix;
        wp.w_floor = w_fl;
        wp.wls_rtol = rtol;
        wp.cx = nt;
        [enc setComputePipelineState:c->insar_build_rhs];
        [enc setBuffer:cur_wrap offset:cur_wrap_off atIndex:0];
        [enc setBuffer:coh_in_b offset:coh_in_off atIndex:1];
        [enc setBuffer:rhs_b offset:0u atIndex:2];
        [enc setBuffer:wx_b offset:0u atIndex:3];
        [enc setBuffer:wy_b offset:0u atIndex:4];
        [enc setBuffer:unw_b offset:unw_off atIndex:5];
        [enc setBytes:&wp length:sizeof wp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((nx + 15u) / 16u,
                                              (ny + 15u) / 16u, 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

        // b_norm = ||r_0||_2
        wp.iter = 0u;
        wp.cy = 0u;
        [enc setComputePipelineState:c->insar_wls_red1];
        [enc setBuffer:rhs_b offset:0u atIndex:0];
        [enc setBuffer:rhs_b offset:0u atIndex:1];
        [enc setBuffer:wx_b offset:0u atIndex:2];
        [enc setBuffer:wy_b offset:0u atIndex:3];
        [enc setBuffer:ap_b offset:0u atIndex:4];
        [enc setBuffer:red_b offset:0u atIndex:5];
        [enc setBuffer:st_b offset:0u atIndex:6];
        [enc setBytes:&wp length:sizeof wp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];
        [enc setComputePipelineState:c->insar_wls_red2];
        [enc setBuffer:red_b offset:0u atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBytes:&wp length:sizeof wp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];

        const uint32_t nt_lin = (n_pix + 255u) / 256u;
        for (uint32_t it = 0u; it < params->wls_iters; it++) {
            wp.iter = it;
            // z = M^{-1} r (exact 2D DCT-II Poisson preconditioner)
            enc_poisson_dct2d(enc, c, rhs_b, 0u, z_b, 0u, t0_b, t1_b, ny, nx);

            // rz = dot(r, z) -> beta[par]
            wp.cy = 1u;
            [enc setComputePipelineState:c->insar_wls_red1];
            [enc setBuffer:rhs_b offset:0u atIndex:0];
            [enc setBuffer:z_b offset:0u atIndex:1];
            [enc setBuffer:wx_b offset:0u atIndex:2];
            [enc setBuffer:wy_b offset:0u atIndex:3];
            [enc setBuffer:ap_b offset:0u atIndex:4];
            [enc setBuffer:red_b offset:0u atIndex:5];
            [enc setBuffer:st_b offset:0u atIndex:6];
            [enc setBytes:&wp length:sizeof wp atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];
            [enc setComputePipelineState:c->insar_wls_red2];
            [enc setBuffer:red_b offset:0u atIndex:0];
            [enc setBuffer:st_b offset:0u atIndex:1];
            [enc setBytes:&wp length:sizeof wp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];

            // p = z + beta * p
            [enc setComputePipelineState:c->insar_wls_upd_p];
            [enc setBuffer:z_b offset:0u atIndex:0];
            [enc setBuffer:p_b offset:0u atIndex:1];
            [enc setBuffer:st_b offset:0u atIndex:2];
            [enc setBytes:&wp length:sizeof wp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(nt_lin, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            // Ap = A * p and pq = dot(p, Ap) -> alpha[par]
            wp.cy = 2u;
            [enc setComputePipelineState:c->insar_wls_red1];
            [enc setBuffer:p_b offset:0u atIndex:0];
            [enc setBuffer:p_b offset:0u atIndex:1];
            [enc setBuffer:wx_b offset:0u atIndex:2];
            [enc setBuffer:wy_b offset:0u atIndex:3];
            [enc setBuffer:ap_b offset:0u atIndex:4];
            [enc setBuffer:red_b offset:0u atIndex:5];
            [enc setBuffer:st_b offset:0u atIndex:6];
            [enc setBytes:&wp length:sizeof wp atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];
            [enc setComputePipelineState:c->insar_wls_red2];
            [enc setBuffer:red_b offset:0u atIndex:0];
            [enc setBuffer:st_b offset:0u atIndex:1];
            [enc setBytes:&wp length:sizeof wp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];

            // u += alpha * p, r -= alpha * Ap
            [enc setComputePipelineState:c->insar_wls_upd_xr];
            [enc setBuffer:p_b offset:0u atIndex:0];
            [enc setBuffer:ap_b offset:0u atIndex:1];
            [enc setBuffer:unw_b offset:unw_off atIndex:2];
            [enc setBuffer:rhs_b offset:0u atIndex:3];
            [enc setBuffer:st_b offset:0u atIndex:4];
            [enc setBytes:&wp length:sizeof wp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(nt_lin, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            // ||r||_2 / b_norm -> pcg_done[nxt]
            wp.cy = 3u;
            [enc setComputePipelineState:c->insar_wls_red1];
            [enc setBuffer:rhs_b offset:0u atIndex:0];
            [enc setBuffer:rhs_b offset:0u atIndex:1];
            [enc setBuffer:wx_b offset:0u atIndex:2];
            [enc setBuffer:wy_b offset:0u atIndex:3];
            [enc setBuffer:ap_b offset:0u atIndex:4];
            [enc setBuffer:red_b offset:0u atIndex:5];
            [enc setBuffer:st_b offset:0u atIndex:6];
            [enc setBytes:&wp length:sizeof wp atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];
            [enc setComputePipelineState:c->insar_wls_red2];
            [enc setBuffer:red_b offset:0u atIndex:0];
            [enc setBuffer:st_b offset:0u atIndex:1];
            [enc setBytes:&wp length:sizeof wp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];
        }

        // Enforce exact zero-mean canonical gauge on unwrapped_out
        wp.cy = 4u;
        [enc setComputePipelineState:c->insar_wls_red1];
        [enc setBuffer:unw_b offset:unw_off atIndex:0];
        [enc setBuffer:unw_b offset:unw_off atIndex:1];
        [enc setBuffer:wx_b offset:0u atIndex:2];
        [enc setBuffer:wy_b offset:0u atIndex:3];
        [enc setBuffer:ap_b offset:0u atIndex:4];
        [enc setBuffer:red_b offset:0u atIndex:5];
        [enc setBuffer:st_b offset:0u atIndex:6];
        [enc setBytes:&wp length:sizeof wp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(nt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];
        [enc setComputePipelineState:c->insar_wls_red2];
        [enc setBuffer:red_b offset:0u atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBytes:&wp length:sizeof wp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(SAR_RED_TG, 1u, 1u)];
        [enc setComputePipelineState:c->insar_sub_mean];
        [enc setBuffer:unw_b offset:unw_off atIndex:0];
        [enc setBuffer:st_b offset:0u atIndex:1];
        [enc setBytes:&n_pix length:sizeof n_pix atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(nt_lin, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (want_stats || sum_b != nil) {
        if (want_stats) {
            enc_scaled_summary(enc, c, coh_in_b, coh_in_off, red_b, st_b, nil,
                               0u, n_pix, 0u, 2u, 0u);
        }
        enc_scaled_summary(enc, c, unw_b, unw_off, red_b, st_b, sum_b, sum_off,
                           n_pix, 0u, 1u, sum_b != nil ? 1u : 0u);
    } else {
        enc_check_finite(enc, c, unw_b, unw_off, st_b, n_pix);
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status enc_insar_full_impl(
    bm_gpu_sar *eng, id<MTLCommandBuffer> cb, BmSarScratch *sc,
    id<MTLBuffer> s1_b, size_t s1_off, id<MTLBuffer> s2_b, size_t s2_off,
    id<MTLBuffer> unw_b, size_t unw_off, id<MTLBuffer> coh_out_b,
    size_t coh_out_off, id<MTLBuffer> wrap_out_b, size_t wrap_out_off,
    id<MTLBuffer> interf_out_b, size_t interf_out_off, id<MTLBuffer> sum_b,
    size_t sum_off, const bm_sar_insar_params *params, int want_stats)
{
    sar_gpu_cache *c = lazy_cache_get(eng);
    const uint32_t ny = params->ny, nx = params->nx;
    const size_t n_pix = (size_t)ny * (size_t)nx;
    const size_t r_bytes = n_pix * 4u, c_bytes = n_pix * 8u;
    if (check_pso_tg(c->zero_u32, SAR_RED_TG) != BM_OK ||
        check_pso_tg(c->insar_stage1, 256u) != BM_OK) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_sh(sc, eng->dev, SAR_SC_SH_STATE, sizeof(gpu_sar_state)) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A0, c_bytes) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A1, r_bytes) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A2, r_bytes)) {
        return BM_ERR_MEMORY;
    }

    id<MTLBuffer> st_b = sc->_sh[SAR_SC_SH_STATE];
    id<MTLBuffer> i_a = sc->_priv[SAR_SC_A0];
    id<MTLBuffer> coh_a = sc->_priv[SAR_SC_A1];
    id<MTLBuffer> wrap_a = sc->_priv[SAR_SC_A2];

    // Pre-validate stage2/3 PSOs & scratch before opening encoder 1
    // (Check P=64/goldstein/wls allocations up front!)
    const int do_gold = params->goldstein_alpha > 0.0f;
    const int do_wls = params->wls_iters > 0u;
    const uint32_t P =
        params->goldstein_patch == 0u ? 32u : params->goldstein_patch;
    const uint32_t tx = fft_tg_threads(nx >> 1u), ty = fft_tg_threads(ny >> 1u);
    if (check_pso_tg(c->copy_f32, 256u) != BM_OK ||
        check_pso_tg(c->check_finite, SAR_RED_TG) != BM_OK ||
        check_pso_tg(c->transpose_f32, 256u) != BM_OK ||
        check_pso_tg(c->dct2_rows, tx) != BM_OK ||
        check_pso_tg(c->dct2_col_poisson, ty) != BM_OK ||
        check_pso_tg(c->idct2_rows, tx) != BM_OK ||
        check_pso_tg(c->insar_build_rhs, 256u) != BM_OK ||
        (do_gold &&
         (check_pso_tg(P == 64u ? c->insar_gold_p64 : c->insar_gold_p16_32,
                       256u) != BM_OK ||
          check_pso_tg(c->insar_gold_norm, 256u) != BM_OK)) ||
        (do_wls && (check_pso_tg(c->insar_wls_red1, SAR_RED_TG) != BM_OK ||
                    check_pso_tg(c->insar_wls_red2, SAR_RED_TG) != BM_OK ||
                    check_pso_tg(c->insar_wls_upd_p, 256u) != BM_OK ||
                    check_pso_tg(c->insar_wls_upd_xr, 256u) != BM_OK ||
                    check_pso_tg(c->insar_sub_mean, 256u) != BM_OK))) {
        return BM_ERR_UNSUPPORTED;
    }
    if (!ensure_priv(sc, eng->dev, SAR_SC_A3, r_bytes) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A4, r_bytes) ||
        !ensure_priv(sc, eng->dev, SAR_SC_A5, r_bytes) ||
        !ensure_priv(sc, eng->dev, SAR_SC_RED, SAR_RED_MAX_TGS * 8u) ||
        !ensure_priv(sc, eng->dev, SAR_SC_DUMMY, 64u)) {
        return BM_ERR_MEMORY;
    }
    if (do_gold) {
        if (!ensure_priv(sc, eng->dev, SAR_SC_A6, c_bytes)) return BM_ERR_MEMORY;
        if (P == 64u) {
            const uint32_t npy = (ny - P) / 32u + 1u;
            const uint32_t npx = (nx - P) / 32u + 1u;
            const size_t nt =
                (size_t)((npy + 1u) / 2u) * (size_t)((npx + 1u) / 2u);
            if (!ensure_priv(sc, eng->dev, SAR_SC_A7, nt * 4096u * 8u)) {
                return BM_ERR_MEMORY;
            }
        }
    }
    if (do_wls) {
        if (!ensure_priv(sc, eng->dev, SAR_SC_A6, c_bytes > r_bytes ? c_bytes : r_bytes) ||
            !ensure_priv(sc, eng->dev, SAR_SC_A7, r_bytes) ||
            !ensure_priv(sc, eng->dev, SAR_SC_A8, r_bytes) ||
            !ensure_priv(sc, eng->dev, SAR_SC_A9, r_bytes) ||
            !ensure_priv(sc, eng->dev, SAR_SC_A10, r_bytes)) {
            return BM_ERR_MEMORY;
        }
    }

    // Stage 1 encoder
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero_state(enc, c, st_b);
    gpu_sar_insar_p s1p;
    memset(&s1p, 0, sizeof s1p);
    s1p.ny = ny;
    s1p.nx = nx;
    s1p.y_start = 0u;
    s1p.y_count = ny;
    s1p.ml_ry = params->ml_ry;
    s1p.ml_rx = params->ml_rx;
    s1p.has_wrap = do_gold ? 0u : 1u;
    [enc setComputePipelineState:c->insar_stage1];
    [enc setBuffer:s1_b offset:s1_off atIndex:0];
    [enc setBuffer:s2_b offset:s2_off atIndex:1];
    [enc setBuffer:i_a offset:0u atIndex:2];
    [enc setBuffer:coh_a offset:0u atIndex:3];
    [enc setBuffer:wrap_a offset:0u atIndex:4];
    [enc setBuffer:st_b offset:0u atIndex:5];
    [enc setBytes:&s1p length:sizeof s1p atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((nx + 15u) / 16u, (ny + 15u) / 16u,
                                          1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    [enc endEncoding];

    return enc_insar_stage2_3_impl(
        eng, cb, sc, i_a, 0u, coh_a, 0u, wrap_a, 0u, unw_b, unw_off, coh_out_b,
        coh_out_off, wrap_out_b, wrap_out_off, interf_out_b, interf_out_off,
        sum_b, sum_off, params, 0, want_stats);
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (off4 = 4u + 0xA5 Canary Safe)
// ---------------------------------------------------------------------------

bm_status bm_gpu_sar_range_compress_f32_encode(
    bm_gpu_sar *ctx, void *cb_v, void *raw_v, size_t raw_off, void *ref_v,
    size_t ref_off, void *out_v, size_t out_off, void *sum_v, size_t sum_off,
    const bm_sar_range_compress_params *params)
{
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_sar_range_compress_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        id<MTLBuffer> raw_b = (__bridge id<MTLBuffer>)raw_v;
        id<MTLBuffer> ref_b = (__bridge id<MTLBuffer>)ref_v;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)out_v;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;

        const uint32_t n_fft = rc_resolve_nfft(params);
        const uint32_t out_len = rc_resolve_outlen(params);
        const int is_spec = (params->flags & BM_SAR_FLAG_REF_IS_SPECTRUM) != 0u;
        const size_t raw_sz =
            (size_t)params->n_az * (size_t)params->n_range * 8u;
        const size_t ref_sz =
            (size_t)(is_spec ? n_fft : params->ref_len) * 8u;
        const size_t out_sz = (size_t)params->n_az * (size_t)out_len * 8u;
        const size_t sum_sz = BM_SAR_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(raw_b, raw_off, raw_sz) ||
            !check_range4(ref_b, ref_off, ref_sz) ||
            !check_range4(out_b, out_off, out_sz) ||
            (sum_b != nil && !check_range4(sum_b, sum_off, sum_sz))) {
            return BM_ERR_ARG;
        }
        if (out_len == params->n_range) {
            if (mtl_partial_overlap(raw_b, raw_off, out_b, out_off, raw_sz)) {
                return BM_ERR_ARG;
            }
            sar_mtl_range outs[2] = {{out_b, out_off, out_sz},
                                     {sum_b, sum_off, sum_b ? sum_sz : 0u}};
            sar_mtl_range ins[1] = {{ref_b, ref_off, ref_sz}};
            if (check_mtl_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;
            if (sum_b != nil &&
                mtl_ranges_overlap(outs[1], (sar_mtl_range){raw_b, raw_off, raw_sz})) {
                return BM_ERR_ARG;
            }
        } else {
            sar_mtl_range outs[2] = {{out_b, out_off, out_sz},
                                     {sum_b, sum_off, sum_b ? sum_sz : 0u}};
            sar_mtl_range ins[2] = {{raw_b, raw_off, raw_sz},
                                    {ref_b, ref_off, ref_sz}};
            if (check_mtl_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;
        }

        BmSarScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = enc_range_compress_impl(ctx, cb, sc, raw_b, raw_off, ref_b,
                                     ref_off, out_b, out_off, sum_b, sum_off,
                                     params, 0u, params->n_az, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_sar_backproject_f32_encode(
    bm_gpu_sar *ctx, void *cb_v, void *rc_v, size_t rc_off, void *pos_v,
    size_t pos_off, void *dem_v, size_t dem_off, void *out_v, size_t out_off,
    void *sum_v, size_t sum_off, const bm_sar_backproject_params *params)
{
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_sar_backproject_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        id<MTLBuffer> rc_b = (__bridge id<MTLBuffer>)rc_v;
        id<MTLBuffer> pos_b = (__bridge id<MTLBuffer>)pos_v;
        id<MTLBuffer> dem_b = (__bridge id<MTLBuffer>)dem_v;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)out_v;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;

        const size_t rc_sz =
            (size_t)params->n_az * (size_t)params->n_range * 8u;
        const size_t pos_sz = (size_t)params->n_az * 12u;
        const size_t dem_sz = (size_t)params->ny * (size_t)params->nx * 4u;
        const size_t out_sz = (size_t)params->ny * (size_t)params->nx * 8u;
        const size_t sum_sz = BM_SAR_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(rc_b, rc_off, rc_sz) ||
            !check_range4(pos_b, pos_off, pos_sz) ||
            (dem_b != nil && !check_range4(dem_b, dem_off, dem_sz)) ||
            !check_range4(out_b, out_off, out_sz) ||
            (sum_b != nil && !check_range4(sum_b, sum_off, sum_sz))) {
            return BM_ERR_ARG;
        }
        sar_mtl_range outs[2] = {{out_b, out_off, out_sz},
                                 {sum_b, sum_off, sum_b ? sum_sz : 0u}};
        sar_mtl_range ins[3] = {{rc_b, rc_off, rc_sz},
                                {pos_b, pos_off, pos_sz},
                                {dem_b, dem_off, dem_b ? dem_sz : 0u}};
        if (check_mtl_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

        BmSarScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = enc_backproject_impl(ctx, cb, sc, rc_b, rc_off, pos_b, pos_off,
                                  dem_b, dem_off, out_b, out_off, sum_b,
                                  sum_off, params, 0u, params->ny, 1, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_sar_omega_k_f32_encode(bm_gpu_sar *ctx, void *cb_v,
                                        void *in_v, size_t in_off, void *out_v,
                                        size_t out_off, void *sum_v,
                                        size_t sum_off,
                                        const bm_sar_omega_k_params *params)
{
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_sar_omega_k_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)in_v;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)out_v;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;

        const size_t sz = (size_t)params->n_az * (size_t)params->n_range * 8u;
        const size_t sum_sz = BM_SAR_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(in_b, in_off, sz) ||
            !check_range4(out_b, out_off, sz) ||
            (sum_b != nil && !check_range4(sum_b, sum_off, sum_sz))) {
            return BM_ERR_ARG;
        }
        if (mtl_partial_overlap(in_b, in_off, out_b, out_off, sz)) {
            return BM_ERR_ARG;
        }
        if (sum_b != nil) {
            sar_mtl_range sr = {sum_b, sum_off, sum_sz};
            if (mtl_ranges_overlap(sr, (sar_mtl_range){in_b, in_off, sz}) ||
                mtl_ranges_overlap(sr, (sar_mtl_range){out_b, out_off, sz})) {
                return BM_ERR_ARG;
            }
        }

        BmSarScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = enc_omega_k_impl(ctx, cb, sc, in_b, in_off, out_b, out_off, sum_b,
                              sum_off, params, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_sar_pga_autofocus_f32_encode(
    bm_gpu_sar *ctx, void *cb_v, void *in_v, size_t in_off, void *out_v,
    size_t out_off, void *pe_v, size_t pe_off, void *sum_v, size_t sum_off,
    const bm_sar_pga_params *params)
{
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_sar_pga_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)in_v;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)out_v;
        id<MTLBuffer> pe_b = (__bridge id<MTLBuffer>)pe_v;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;

        const size_t sz = (size_t)params->n_az * (size_t)params->n_range * 8u;
        const size_t pe_sz = (size_t)params->n_az * 4u;
        const size_t sum_sz = BM_SAR_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(in_b, in_off, sz) ||
            !check_range4(out_b, out_off, sz) ||
            (pe_b != nil && !check_range4(pe_b, pe_off, pe_sz)) ||
            (sum_b != nil && !check_range4(sum_b, sum_off, sum_sz))) {
            return BM_ERR_ARG;
        }
        if (mtl_partial_overlap(in_b, in_off, out_b, out_off, sz)) {
            return BM_ERR_ARG;
        }
        sar_mtl_range outs[3] = {{out_b, out_off, sz},
                                 {pe_b, pe_off, pe_b ? pe_sz : 0u},
                                 {sum_b, sum_off, sum_b ? sum_sz : 0u}};
        if (mtl_ranges_overlap(outs[0], outs[1]) ||
            mtl_ranges_overlap(outs[0], outs[2]) ||
            mtl_ranges_overlap(outs[1], outs[2])) {
            return BM_ERR_ARG;
        }
        sar_mtl_range ir = {in_b, in_off, sz};
        if (mtl_ranges_overlap(outs[1], ir) || mtl_ranges_overlap(outs[2], ir)) {
            return BM_ERR_ARG;
        }

        BmSarScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = enc_pga_impl(ctx, cb, sc, in_b, in_off, out_b, out_off, pe_b,
                          pe_off, sum_b, sum_off, params, 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

bm_status bm_gpu_sar_insar_unwrap_f32_encode(
    bm_gpu_sar *ctx, void *cb_v, void *s1_v, size_t s1_off, void *s2_v,
    size_t s2_off, void *unw_v, size_t unw_off, void *coh_v, size_t coh_off,
    void *wrap_v, size_t wrap_off, void *interf_v, size_t interf_off,
    void *sum_v, size_t sum_off, const bm_sar_insar_params *params)
{
    if (ctx == NULL || cb_v == NULL) return BM_ERR_ARG;
    bm_status st = bm_sar_insar_params_check(params);
    if (st != BM_OK) return st;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_v;
        id<MTLBuffer> s1_b = (__bridge id<MTLBuffer>)s1_v;
        id<MTLBuffer> s2_b = (__bridge id<MTLBuffer>)s2_v;
        id<MTLBuffer> unw_b = (__bridge id<MTLBuffer>)unw_v;
        id<MTLBuffer> coh_b = (__bridge id<MTLBuffer>)coh_v;
        id<MTLBuffer> wrap_b = (__bridge id<MTLBuffer>)wrap_v;
        id<MTLBuffer> interf_b = (__bridge id<MTLBuffer>)interf_v;
        id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)sum_v;
        if (cb.device != ctx->dev) return BM_ERR_ARG;

        const size_t n_pix = (size_t)params->ny * (size_t)params->nx;
        const size_t c_sz = n_pix * 8u, r_sz = n_pix * 4u;
        const size_t sum_sz = BM_SAR_SUMMARY_FLOATS * sizeof(float);
        if (!check_range4(s1_b, s1_off, c_sz) ||
            !check_range4(s2_b, s2_off, c_sz) ||
            !check_range4(unw_b, unw_off, r_sz) ||
            (coh_b != nil && !check_range4(coh_b, coh_off, r_sz)) ||
            (wrap_b != nil && !check_range4(wrap_b, wrap_off, r_sz)) ||
            (interf_b != nil && !check_range4(interf_b, interf_off, c_sz)) ||
            (sum_b != nil && !check_range4(sum_b, sum_off, sum_sz))) {
            return BM_ERR_ARG;
        }
        sar_mtl_range outs[5] = {{unw_b, unw_off, r_sz},
                                 {coh_b, coh_off, coh_b ? r_sz : 0u},
                                 {wrap_b, wrap_off, wrap_b ? r_sz : 0u},
                                 {interf_b, interf_off, interf_b ? c_sz : 0u},
                                 {sum_b, sum_off, sum_b ? sum_sz : 0u}};
        sar_mtl_range ins[2] = {{s1_b, s1_off, c_sz}, {s2_b, s2_off, c_sz}};
        if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

        BmSarScratch *sc = [ctx->encode_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        st = enc_insar_full_impl(ctx, cb, sc, s1_b, s1_off, s2_b, s2_off, unw_b,
                                 unw_off, coh_b, coh_off, wrap_b, wrap_off,
                                 interf_b, interf_off, sum_b, sum_off, params,
                                 0);
        finish_encode_scratch(ctx, cb, sc, st);
        return st;
    }
}

// ---------------------------------------------------------------------------
// Scaled State Energy Helper & Public Synchronous GPU / HETERO APIs
// ---------------------------------------------------------------------------

static inline double scaled_sq_to_f64(float scale, float sq_hi, float sq_lo)
{
    const double s = (double)scale;
    const double q = (double)sq_hi + (double)sq_lo;
    return (s * s) * q;
}

bm_status bm_gpu_sar_range_compress_f32(
    bm_gpu_sar *ctx, void *raw_v, void *ref_v, void *out_v,
    const bm_sar_range_compress_params *params, bm_sar_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_sar_range_compress_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> raw_b = (__bridge id<MTLBuffer>)raw_v;
        id<MTLBuffer> ref_b = (__bridge id<MTLBuffer>)ref_v;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)out_v;

        const uint32_t n_fft = rc_resolve_nfft(params);
        const uint32_t out_len = rc_resolve_outlen(params);
        const int is_spec = (params->flags & BM_SAR_FLAG_REF_IS_SPECTRUM) != 0u;
        const size_t raw_sz =
            (size_t)params->n_az * (size_t)params->n_range * 8u;
        const size_t ref_sz =
            (size_t)(is_spec ? n_fft : params->ref_len) * 8u;
        const size_t out_sz = (size_t)params->n_az * (size_t)out_len * 8u;
        if (!check_range4(raw_b, 0u, raw_sz) ||
            !check_range4(ref_b, 0u, ref_sz) ||
            !check_range4(out_b, 0u, out_sz)) {
            return BM_ERR_ARG;
        }
        if (out_b == ref_b) return BM_ERR_ARG;
        if (out_len != params->n_range && out_b == raw_b) return BM_ERR_ARG;

        const int any_priv = is_private_buf(raw_b) || is_private_buf(ref_b) ||
                             is_private_buf(out_b);
        if (any_priv &&
            (ctx->mode == BM_SAR_CPU || ctx->mode == BM_SAR_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)params->n_az * (uint64_t)n_fft;
        const bm_sar_mode eff = resolve_sync_mode(ctx->mode, any_priv, work,
                                                  65536ull, 524288ull);
        if (eff == BM_SAR_CPU) {
            return bm_cpu_sar_range_compress_f32(
                (const float *)raw_b.contents, (const float *)ref_b.contents,
                (float *)out_b.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_SAR_HETERO) {
            const uint64_t key =
                mix_key(params->n_az, params->n_range,
                        ((uint64_t)n_fft << 32) | out_len,
                        ((uint64_t)params->window << 16) | params->flags);
            const uint64_t step = cacheline_step_u64((uint64_t)out_len * 8ull);
            const double frac = hetero_choose_frac(
                ctx, SAR_OP_RC, key, (double)params->n_az, 0.80);
            const uint32_t g_a =
                choose_hetero_gpu_items(params->n_az, frac, step, 1u);
            if (g_a == 0u) {
                hetero_record_cpu_fallback(ctx, SAR_OP_RC, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_sar_range_compress_f32(
                    (const float *)raw_b.contents,
                    (const float *)ref_b.contents, (float *)out_b.contents,
                    params, info);
            }

            const int cal_wait = want_hetero_cal_wait(ctx, SAR_OP_RC, key);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = enc_range_compress_impl(ctx, cb, ctx->sync_scratch, raw_b, 0u,
                                         ref_b, 0u, out_b, 0u, nil, 0u, params,
                                         0u, g_a, info != NULL ? 1 : 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const int use_wait_ts = (cal_wait || info != NULL) ? 1 : 0;
            const uint64_t sig = use_wait_ts ? 0ull : ++ctx->signal;
            if (!use_wait_ts) [cb encodeSignalEvent:ctx->event value:sig];
            const uint64_t t0 = bm_cpu_now_ns();
            [cb commit];

            const uint64_t tc0 = bm_cpu_now_ns();
            double cpu_ie = 0.0, cpu_oe = 0.0, cpu_pk = 0.0;
            bm_status cst = bm_cpu_sar_range_compress_range(
                (const float *)raw_b.contents, (const float *)ref_b.contents,
                (float *)out_b.contents, params, g_a, params->n_az,
                info != NULL ? &cpu_ie : NULL, info != NULL ? &cpu_oe : NULL,
                info != NULL ? &cpu_pk : NULL);
            const uint64_t cpu_ns = bm_cpu_now_ns() - tc0;

            bm_status gst = BM_OK;
            uint64_t gpu_ns_u64 = 0ull;
            if (use_wait_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gst = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gpu_ns_u64 =
                        (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - t0;

            gpu_sar_state st_copy;
            memcpy(&st_copy, ctx->sync_scratch->_sh[SAR_SC_SH_STATE].contents,
                   sizeof st_copy);
            if (gst == BM_OK) gst = state_err_to_status(st_copy.err_flags);
            bm_status fst = merge_err(gst, cst);
            if (fst == BM_OK) {
                const uint64_t lns =
                    use_wait_ts
                        ? measure_gpu_launch_ns(cb, wall_ns, gpu_ns_u64, cpu_ns)
                        : 0ull;
                hetero_record(ctx, SAR_OP_RC, key, (double)g_a,
                              (double)(params->n_az - g_a), gpu_ns_u64, cpu_ns,
                              lns, use_wait_ts);
                if (info != NULL) {
                    const double gie = scaled_sq_to_f64(
                        st_copy.in_scale, st_copy.in_sq_hi, st_copy.in_sq_lo);
                    const double goe = scaled_sq_to_f64(st_copy.out_scale,
                                                        st_copy.out_sq_hi,
                                                        st_copy.out_sq_lo);
                    const double gpk = (double)st_copy.peak_mag;
                    info->gpu_items = g_a;
                    info->cpu_items = params->n_az - g_a;
                    info->input_energy = gie + cpu_ie;
                    info->output_energy = goe + cpu_oe;
                    info->peak_mag = gpk > cpu_pk ? gpk : cpu_pk;
                    info->gpu_ns = (double)gpu_ns_u64;
                    if (!isfinite(info->input_energy) ||
                        !isfinite(info->output_energy) ||
                        !isfinite(info->peak_mag)) {
                        fst = BM_ERR_NONFINITE;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Pure GPU path
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = enc_range_compress_impl(ctx, cb, ctx->sync_scratch, raw_b, 0u,
                                     ref_b, 0u, out_b, 0u, nil, 0u, params, 0u,
                                     params->n_az, info != NULL ? 1 : 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? 1 : 0,
                                    info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            gpu_sar_state st_copy;
            memcpy(&st_copy, ctx->sync_scratch->_sh[SAR_SC_SH_STATE].contents,
                   sizeof st_copy);
            st = state_err_to_status(st_copy.err_flags);
            if (st == BM_OK && info != NULL) {
                info->gpu_items = params->n_az;
                info->input_energy = scaled_sq_to_f64(
                    st_copy.in_scale, st_copy.in_sq_hi, st_copy.in_sq_lo);
                info->output_energy = scaled_sq_to_f64(
                    st_copy.out_scale, st_copy.out_sq_hi, st_copy.out_sq_lo);
                info->peak_mag = (double)st_copy.peak_mag;
                info->gpu_ns = gns;
                if (!isfinite(info->input_energy) ||
                    !isfinite(info->output_energy) ||
                    !isfinite(info->peak_mag)) {
                    st = BM_ERR_NONFINITE;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_sar_backproject_f32(
    bm_gpu_sar *ctx, void *rc_v, void *pos_v, void *dem_v, void *out_v,
    const bm_sar_backproject_params *params, bm_sar_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_sar_backproject_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> rc_b = (__bridge id<MTLBuffer>)rc_v;
        id<MTLBuffer> pos_b = (__bridge id<MTLBuffer>)pos_v;
        id<MTLBuffer> dem_b = (__bridge id<MTLBuffer>)dem_v;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)out_v;

        const size_t rc_sz =
            (size_t)params->n_az * (size_t)params->n_range * 8u;
        const size_t pos_sz = (size_t)params->n_az * 12u;
        const size_t dem_sz = (size_t)params->ny * (size_t)params->nx * 4u;
        const size_t out_sz = (size_t)params->ny * (size_t)params->nx * 8u;
        if (!check_range4(rc_b, 0u, rc_sz) ||
            !check_range4(pos_b, 0u, pos_sz) ||
            (dem_b != nil && !check_range4(dem_b, 0u, dem_sz)) ||
            !check_range4(out_b, 0u, out_sz)) {
            return BM_ERR_ARG;
        }
        if (out_b == rc_b || out_b == pos_b ||
            (dem_b != nil && out_b == dem_b)) {
            return BM_ERR_ARG;
        }

        const int any_priv = is_private_buf(rc_b) || is_private_buf(pos_b) ||
                             (dem_b != nil && is_private_buf(dem_b)) ||
                             is_private_buf(out_b);
        if (any_priv &&
            (ctx->mode == BM_SAR_CPU || ctx->mode == BM_SAR_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work =
            (uint64_t)params->ny * (uint64_t)params->nx * (uint64_t)params->n_az;
        const bm_sar_mode eff = resolve_sync_mode(ctx->mode, any_priv, work,
                                                  131072ull, 4194304ull);
        if (eff == BM_SAR_CPU) {
            return bm_cpu_sar_backproject_f32(
                (const float *)rc_b.contents, (const float *)pos_b.contents,
                dem_b != nil ? (const float *)dem_b.contents : NULL,
                (float *)out_b.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_SAR_HETERO) {
            const uint64_t key =
                mix_key(params->ny, params->nx,
                        ((uint64_t)params->n_az << 32) | params->n_range,
                        ((uint64_t)params->interp << 8) |
                            (dem_b != nil ? 1u : 0u) |
                            (params->f_carrier > 0.0f ? 2u : 0u));
            const uint64_t step =
                cacheline_step_u64((uint64_t)params->nx * 8ull);
            const double frac = hetero_choose_frac(
                ctx, SAR_OP_BP, key, (double)params->ny, 0.88);
            const uint32_t g_y =
                choose_hetero_gpu_items(params->ny, frac, step, 1u);
            if (g_y == 0u) {
                hetero_record_cpu_fallback(ctx, SAR_OP_BP, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_sar_backproject_f32(
                    (const float *)rc_b.contents, (const float *)pos_b.contents,
                    dem_b != nil ? (const float *)dem_b.contents : NULL,
                    (float *)out_b.contents, params, info);
            }

            const int cal_wait = want_hetero_cal_wait(ctx, SAR_OP_BP, key);
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = enc_backproject_impl(ctx, cb, ctx->sync_scratch, rc_b, 0u,
                                      pos_b, 0u, dem_b, 0u, out_b, 0u, nil, 0u,
                                      params, 0u, g_y, 1,
                                      info != NULL ? 1 : 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const int use_wait_ts = (cal_wait || info != NULL) ? 1 : 0;
            const uint64_t sig = use_wait_ts ? 0ull : ++ctx->signal;
            if (!use_wait_ts) [cb encodeSignalEvent:ctx->event value:sig];
            const uint64_t t0 = bm_cpu_now_ns();
            [cb commit];

            const uint64_t tc0 = bm_cpu_now_ns();
            double cpu_oe = 0.0, cpu_pk = 0.0;
            bm_status cst = bm_cpu_sar_backproject_row_range(
                (const float *)rc_b.contents, (const float *)pos_b.contents,
                dem_b != nil ? (const float *)dem_b.contents : NULL,
                (float *)out_b.contents, params, g_y, params->ny, 0,
                info != NULL ? &cpu_oe : NULL, info != NULL ? &cpu_pk : NULL);
            const uint64_t cpu_ns = bm_cpu_now_ns() - tc0;

            bm_status gst = BM_OK;
            uint64_t gpu_ns_u64 = 0ull;
            if (use_wait_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gst = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gpu_ns_u64 =
                        (uint64_t)((cb.GPUEndTime - cb.GPUStartTime) * 1e9);
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst == BM_OK && cb.status == MTLCommandBufferStatusError) {
                    gst = BM_ERR_GPU;
                }
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - t0;

            gpu_sar_state st_copy;
            memcpy(&st_copy, ctx->sync_scratch->_sh[SAR_SC_SH_STATE].contents,
                   sizeof st_copy);
            if (gst == BM_OK) gst = state_err_to_status(st_copy.err_flags);
            bm_status fst = merge_err(gst, cst);
            if (fst == BM_OK) {
                const uint64_t lns =
                    use_wait_ts
                        ? measure_gpu_launch_ns(cb, wall_ns, gpu_ns_u64, cpu_ns)
                        : 0ull;
                hetero_record(ctx, SAR_OP_BP, key, (double)g_y,
                              (double)(params->ny - g_y), gpu_ns_u64, cpu_ns,
                              lns, use_wait_ts);
                if (info != NULL) {
                    const double goe = scaled_sq_to_f64(st_copy.out_scale,
                                                        st_copy.out_sq_hi,
                                                        st_copy.out_sq_lo);
                    const double gpk = (double)st_copy.peak_mag;
                    info->gpu_items = g_y;
                    info->cpu_items = params->ny - g_y;
                    info->output_energy = goe + cpu_oe;
                    info->peak_mag = gpk > cpu_pk ? gpk : cpu_pk;
                    info->gpu_ns = (double)gpu_ns_u64;
                    if (!isfinite(info->output_energy) ||
                        !isfinite(info->peak_mag)) {
                        fst = BM_ERR_NONFINITE;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return fst;
        }

        // Pure GPU path
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = enc_backproject_impl(ctx, cb, ctx->sync_scratch, rc_b, 0u, pos_b,
                                  0u, dem_b, 0u, out_b, 0u, nil, 0u, params, 0u,
                                  params->ny, 1, info != NULL ? 1 : 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? 1 : 0,
                                    info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            gpu_sar_state st_copy;
            memcpy(&st_copy, ctx->sync_scratch->_sh[SAR_SC_SH_STATE].contents,
                   sizeof st_copy);
            st = state_err_to_status(st_copy.err_flags);
            if (st == BM_OK && info != NULL) {
                info->gpu_items = params->ny;
                info->output_energy = scaled_sq_to_f64(
                    st_copy.out_scale, st_copy.out_sq_hi, st_copy.out_sq_lo);
                info->peak_mag = (double)st_copy.peak_mag;
                info->gpu_ns = gns;
                if (!isfinite(info->output_energy) ||
                    !isfinite(info->peak_mag)) {
                    st = BM_ERR_NONFINITE;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_sar_omega_k_f32(bm_gpu_sar *ctx, void *in_v, void *out_v,
                                 const bm_sar_omega_k_params *params,
                                 bm_sar_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_sar_omega_k_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)in_v;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)out_v;
        const size_t sz = (size_t)params->n_az * (size_t)params->n_range * 8u;
        if (!check_range4(in_b, 0u, sz) || !check_range4(out_b, 0u, sz)) {
            return BM_ERR_ARG;
        }
        const int any_priv = is_private_buf(in_b) || is_private_buf(out_b);
        if (any_priv &&
            (ctx->mode == BM_SAR_CPU || ctx->mode == BM_SAR_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)params->n_az * (uint64_t)params->n_range;
        const bm_sar_mode eff = resolve_sync_mode(ctx->mode, any_priv, work,
                                                  16384ull, UINT64_MAX);
        if (eff == BM_SAR_CPU) {
            return bm_cpu_sar_omega_k_f32((const float *)in_b.contents,
                                          (float *)out_b.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = enc_omega_k_impl(ctx, cb, ctx->sync_scratch, in_b, 0u, out_b, 0u,
                              nil, 0u, params, info != NULL ? 1 : 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? 1 : 0,
                                    info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            gpu_sar_state st_copy;
            memcpy(&st_copy, ctx->sync_scratch->_sh[SAR_SC_SH_STATE].contents,
                   sizeof st_copy);
            st = state_err_to_status(st_copy.err_flags);
            if (st == BM_OK && info != NULL) {
                info->gpu_items = params->n_az;
                info->input_energy = scaled_sq_to_f64(
                    st_copy.in_scale, st_copy.in_sq_hi, st_copy.in_sq_lo);
                info->output_energy = scaled_sq_to_f64(
                    st_copy.out_scale, st_copy.out_sq_hi, st_copy.out_sq_lo);
                info->peak_mag = (double)st_copy.peak_mag;
                info->gpu_ns = gns;
                if (!isfinite(info->input_energy) ||
                    !isfinite(info->output_energy) ||
                    !isfinite(info->peak_mag)) {
                    st = BM_ERR_NONFINITE;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_sar_pga_autofocus_f32(bm_gpu_sar *ctx, void *in_v, void *out_v,
                                       void *pe_v,
                                       const bm_sar_pga_params *params,
                                       bm_sar_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_sar_pga_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)in_v;
        id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)out_v;
        id<MTLBuffer> pe_b = (__bridge id<MTLBuffer>)pe_v;
        const size_t sz = (size_t)params->n_az * (size_t)params->n_range * 8u;
        const size_t pe_sz = (size_t)params->n_az * 4u;
        if (!check_range4(in_b, 0u, sz) || !check_range4(out_b, 0u, sz) ||
            (pe_b != nil && !check_range4(pe_b, 0u, pe_sz))) {
            return BM_ERR_ARG;
        }
        if (pe_b != nil && (pe_b == in_b || pe_b == out_b)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(in_b) || is_private_buf(out_b) ||
                             (pe_b != nil && is_private_buf(pe_b));
        if (any_priv &&
            (ctx->mode == BM_SAR_CPU || ctx->mode == BM_SAR_HETERO)) {
            return BM_ERR_ARG;
        }
        const uint64_t work = (uint64_t)params->n_az *
                              (uint64_t)params->n_range *
                              (uint64_t)params->n_iters;
        const bm_sar_mode eff = resolve_sync_mode(ctx->mode, any_priv, work,
                                                  65536ull, UINT64_MAX);
        if (eff == BM_SAR_CPU) {
            return bm_cpu_sar_pga_autofocus_f32(
                (const float *)in_b.contents, (float *)out_b.contents,
                pe_b != nil ? (float *)pe_b.contents : NULL, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = enc_pga_impl(ctx, cb, ctx->sync_scratch, in_b, 0u, out_b, 0u, pe_b,
                          0u, nil, 0u, params, info != NULL ? 1 : 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? 1 : 0,
                                    info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            gpu_sar_state st_copy;
            memcpy(&st_copy, ctx->sync_scratch->_sh[SAR_SC_SH_STATE].contents,
                   sizeof st_copy);
            st = state_err_to_status(st_copy.err_flags);
            if (st == BM_OK && info != NULL) {
                info->gpu_items = params->n_range;
                info->iters_used = st_copy.iters_used;
                info->converged = st_copy.converged == 1u ? 1u : 0u;
                info->final_half_win = st_copy.half_win;
                info->input_energy = scaled_sq_to_f64(
                    st_copy.in_scale, st_copy.in_sq_hi, st_copy.in_sq_lo);
                info->output_energy = scaled_sq_to_f64(
                    st_copy.out_scale, st_copy.out_sq_hi, st_copy.out_sq_lo);
                info->peak_mag = (double)st_copy.peak_mag;
                info->final_rel_res = (double)st_copy.final_rel_res;
                info->gpu_ns = gns;
                if (!isfinite(info->input_energy) ||
                    !isfinite(info->output_energy) ||
                    !isfinite(info->peak_mag) ||
                    !isfinite(info->final_rel_res)) {
                    st = BM_ERR_NONFINITE;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

bm_status bm_gpu_sar_insar_unwrap_f32(bm_gpu_sar *ctx, void *s1_v, void *s2_v,
                                      void *unw_v, void *coh_v, void *wrap_v,
                                      void *interf_v,
                                      const bm_sar_insar_params *params,
                                      bm_sar_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL) return BM_ERR_ARG;
    bm_status st = bm_sar_insar_params_check(params);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> s1_b = (__bridge id<MTLBuffer>)s1_v;
        id<MTLBuffer> s2_b = (__bridge id<MTLBuffer>)s2_v;
        id<MTLBuffer> unw_b = (__bridge id<MTLBuffer>)unw_v;
        id<MTLBuffer> coh_b = (__bridge id<MTLBuffer>)coh_v;
        id<MTLBuffer> wrap_b = (__bridge id<MTLBuffer>)wrap_v;
        id<MTLBuffer> interf_b = (__bridge id<MTLBuffer>)interf_v;

        const uint32_t ny = params->ny, nx = params->nx;
        const size_t n_pix = (size_t)ny * (size_t)nx;
        const size_t c_sz = n_pix * 8u, r_sz = n_pix * 4u;
        if (!check_range4(s1_b, 0u, c_sz) || !check_range4(s2_b, 0u, c_sz) ||
            !check_range4(unw_b, 0u, r_sz) ||
            (coh_b != nil && !check_range4(coh_b, 0u, r_sz)) ||
            (wrap_b != nil && !check_range4(wrap_b, 0u, r_sz)) ||
            (interf_b != nil && !check_range4(interf_b, 0u, c_sz))) {
            return BM_ERR_ARG;
        }
        sar_mtl_range outs[4] = {{unw_b, 0u, r_sz},
                                 {coh_b, 0u, coh_b ? r_sz : 0u},
                                 {wrap_b, 0u, wrap_b ? r_sz : 0u},
                                 {interf_b, 0u, interf_b ? c_sz : 0u}};
        sar_mtl_range ins[2] = {{s1_b, 0u, c_sz}, {s2_b, 0u, c_sz}};
        if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

        const int any_priv = is_private_buf(s1_b) || is_private_buf(s2_b) ||
                             is_private_buf(unw_b) ||
                             (coh_b != nil && is_private_buf(coh_b)) ||
                             (wrap_b != nil && is_private_buf(wrap_b)) ||
                             (interf_b != nil && is_private_buf(interf_b));
        if (any_priv &&
            (ctx->mode == BM_SAR_CPU || ctx->mode == BM_SAR_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)n_pix;
        const bm_sar_mode eff = resolve_sync_mode(ctx->mode, any_priv, work,
                                                  16384ull, 131072ull);
        if (eff == BM_SAR_CPU) {
            return bm_cpu_sar_insar_unwrap_f32(
                (const float *)s1_b.contents, (const float *)s2_b.contents,
                (float *)unw_b.contents,
                coh_b != nil ? (float *)coh_b.contents : NULL,
                wrap_b != nil ? (float *)wrap_b.contents : NULL,
                interf_b != nil ? (float *)interf_b.contents : NULL, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_SAR_HETERO) {
            const int do_gold = params->goldstein_alpha > 0.0f;
            const uint32_t P =
                params->goldstein_patch == 0u ? 32u : params->goldstein_patch;
            const uint64_t key = mix_key(
                ny, nx,
                ((uint64_t)params->ml_ry << 16) | params->ml_rx |
                    ((uint64_t)params->wls_iters << 32),
                ((uint64_t)(do_gold ? 1u : 0u) << 16) | P | params->flags);
            const uint64_t step = lcm_u64(
                cacheline_step_u64((uint64_t)nx * 8ull),
                cacheline_step_u64((uint64_t)nx * 4ull));
            const double frac =
                hetero_choose_frac(ctx, SAR_OP_INSAR, key, (double)ny, 0.78);
            const uint32_t g_y = choose_hetero_gpu_items(ny, frac, step, 1u);
            if (g_y == 0u) {
                hetero_record_cpu_fallback(ctx, SAR_OP_INSAR, key);
                pthread_mutex_unlock(&ctx->lock);
                return bm_cpu_sar_insar_unwrap_f32(
                    (const float *)s1_b.contents, (const float *)s2_b.contents,
                    (float *)unw_b.contents,
                    coh_b != nil ? (float *)coh_b.contents : NULL,
                    wrap_b != nil ? (float *)wrap_b.contents : NULL,
                    interf_b != nil ? (float *)interf_b.contents : NULL, params,
                    info);
            }

            // Two-CB HETERO: Phase A splits Stage-1 multilook coherence +
            // interferogram across GPU [0, g_y) and 10-core NEON CPU [g_y, ny);
            // Phase B runs Goldstein + 2D DCT-II / WLS-PCG on GPU.
            BmSarScratch *sc = ctx->sync_scratch;
            if (!ensure_sh(sc, ctx->dev, SAR_SC_SH_STATE, sizeof(gpu_sar_state)) ||
                !ensure_sh(sc, ctx->dev, SAR_SC_SH_INTERF, c_sz) ||
                !ensure_sh(sc, ctx->dev, SAR_SC_SH_COH, r_sz) ||
                !ensure_sh(sc, ctx->dev, SAR_SC_SH_WRAP, r_sz)) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_MEMORY;
            }
            if (check_pso_tg(lazy_cache_get(ctx)->zero_u32, SAR_RED_TG) != BM_OK ||
                check_pso_tg(lazy_cache_get(ctx)->insar_stage1, 256u) != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_UNSUPPORTED;
            }

            id<MTLBuffer> sh_i =
                (!do_gold && interf_b != nil) ? interf_b : sc->_sh[SAR_SC_SH_INTERF];
            id<MTLBuffer> sh_c =
                (coh_b != nil) ? coh_b : sc->_sh[SAR_SC_SH_COH];
            id<MTLBuffer> sh_w =
                (!do_gold && wrap_b != nil) ? wrap_b : sc->_sh[SAR_SC_SH_WRAP];

            const int cal_wait = want_hetero_cal_wait(ctx, SAR_OP_INSAR, key);
            id<MTLCommandBuffer> cb1 = [ctx->queue commandBuffer];
            if (cb1 == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            id<MTLComputeCommandEncoder> enc1 = [cb1 computeCommandEncoder];
            if (enc1 == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            enc_zero_state(enc1, lazy_cache_get(ctx), sc->_sh[SAR_SC_SH_STATE]);
            gpu_sar_insar_p s1p;
            memset(&s1p, 0, sizeof s1p);
            s1p.ny = ny;
            s1p.nx = nx;
            s1p.y_start = 0u;
            s1p.y_count = g_y;
            s1p.ml_ry = params->ml_ry;
            s1p.ml_rx = params->ml_rx;
            s1p.has_wrap = do_gold ? 0u : 1u;
            [enc1 setComputePipelineState:lazy_cache_get(ctx)->insar_stage1];
            [enc1 setBuffer:s1_b offset:0u atIndex:0];
            [enc1 setBuffer:s2_b offset:0u atIndex:1];
            [enc1 setBuffer:sh_i offset:0u atIndex:2];
            [enc1 setBuffer:sh_c offset:0u atIndex:3];
            [enc1 setBuffer:sh_w offset:0u atIndex:4];
            [enc1 setBuffer:sc->_sh[SAR_SC_SH_STATE] offset:0u atIndex:5];
            [enc1 setBytes:&s1p length:sizeof s1p atIndex:6];
            [enc1 dispatchThreadgroups:MTLSizeMake((nx + 15u) / 16u,
                                                   (g_y + 15u) / 16u, 1u)
                threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
            [enc1 endEncoding];

            const int use_wait_ts = (cal_wait || info != NULL) ? 1 : 0;
            const uint64_t sig1 = use_wait_ts ? 0ull : ++ctx->signal;
            if (!use_wait_ts) [cb1 encodeSignalEvent:ctx->event value:sig1];
            const uint64_t t0 = bm_cpu_now_ns();
            [cb1 commit];

            const uint64_t tc0 = bm_cpu_now_ns();
            bm_status cst1 = bm_cpu_sar_insar_stage1_row_range(
                (const float *)s1_b.contents, (const float *)s2_b.contents,
                (float *)sh_i.contents, (float *)sh_c.contents,
                do_gold ? NULL : (float *)sh_w.contents, params, g_y, ny, NULL,
                NULL);
            const uint64_t cpu_ns = bm_cpu_now_ns() - tc0;

            bm_status gst1 = BM_OK;
            uint64_t d1_ns = 0ull;
            if (use_wait_ts) {
                [cb1 waitUntilCompleted];
                if (cb1.status != MTLCommandBufferStatusCompleted) {
                    gst1 = BM_ERR_GPU;
                } else if (cb1.GPUEndTime > cb1.GPUStartTime &&
                           cb1.GPUStartTime > 0.0) {
                    d1_ns = (uint64_t)((cb1.GPUEndTime - cb1.GPUStartTime) * 1e9);
                }
            } else {
                gst1 = wait_event_spin(ctx, sig1);
                if (gst1 == BM_OK && cb1.status == MTLCommandBufferStatusError) {
                    gst1 = BM_ERR_GPU;
                }
            }
            const uint64_t wall1 = bm_cpu_now_ns() - t0;

            gpu_sar_state st1;
            memcpy(&st1, sc->_sh[SAR_SC_SH_STATE].contents, sizeof st1);
            if (gst1 == BM_OK) gst1 = state_err_to_status(st1.err_flags);
            bm_status s1_err = merge_err(gst1, cst1);
            if (s1_err != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return s1_err;
            }
            const uint64_t lns =
                use_wait_ts ? measure_gpu_launch_ns(cb1, wall1, d1_ns, cpu_ns)
                            : 0ull;
            hetero_record(ctx, SAR_OP_INSAR, key, (double)g_y,
                          (double)(ny - g_y), d1_ns, cpu_ns, lns, use_wait_ts);

            // Phase B (cb2): Goldstein + 2D DCT-II Poisson / WLS-PCG
            id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
            if (cb2 == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            st = enc_insar_stage2_3_impl(
                ctx, cb2, sc, sh_i, 0u, sh_c, 0u, sh_w, 0u, unw_b, 0u, coh_b,
                0u, wrap_b, 0u, interf_b, 0u, nil, 0u, params, 0,
                info != NULL ? 1 : 0);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            double d2_ns = 0.0;
            st = commit_and_wait_locked(ctx, cb2, info != NULL ? 1 : 0,
                                        info != NULL ? &d2_ns : NULL);
            if (st == BM_OK) {
                gpu_sar_state st2;
                memcpy(&st2, sc->_sh[SAR_SC_SH_STATE].contents, sizeof st2);
                st = state_err_to_status(st2.err_flags);
                if (st == BM_OK && info != NULL) {
                    info->gpu_items = g_y;
                    info->cpu_items = ny - g_y;
                    info->iters_used =
                        params->wls_iters > 0u ? st2.iters_used : 1u;
                    info->converged = params->wls_iters > 0u
                                          ? (st2.converged == 1u ? 1u : 0u)
                                          : 1u;
                    info->output_energy = scaled_sq_to_f64(
                        st2.out_scale, st2.out_sq_hi, st2.out_sq_lo);
                    info->peak_mag = (double)st2.peak_mag;
                    info->mean_coherence =
                        ((double)st2.mean_coh_hi + (double)st2.mean_coh_lo) /
                        (double)n_pix;
                    info->final_rel_res = params->wls_iters > 0u
                                              ? (double)st2.final_rel_res
                                              : 0.0;
                    info->gpu_ns = (double)d1_ns + d2_ns;
                    if (!isfinite(info->output_energy) ||
                        !isfinite(info->peak_mag) ||
                        !isfinite(info->mean_coherence) ||
                        !isfinite(info->final_rel_res)) {
                        st = BM_ERR_NONFINITE;
                    }
                }
            }
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }

        // Pure GPU path (single CB)
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        st = enc_insar_full_impl(ctx, cb, ctx->sync_scratch, s1_b, 0u, s2_b, 0u,
                                 unw_b, 0u, coh_b, 0u, wrap_b, 0u, interf_b, 0u,
                                 nil, 0u, params, info != NULL ? 1 : 0);
        if (st != BM_OK) {
            pthread_mutex_unlock(&ctx->lock);
            return st;
        }
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL ? 1 : 0,
                                    info != NULL ? &gns : NULL);
        if (st == BM_OK) {
            gpu_sar_state st_copy;
            memcpy(&st_copy, ctx->sync_scratch->_sh[SAR_SC_SH_STATE].contents,
                   sizeof st_copy);
            st = state_err_to_status(st_copy.err_flags);
            if (st == BM_OK && info != NULL) {
                info->gpu_items = ny;
                info->iters_used =
                    params->wls_iters > 0u ? st_copy.iters_used : 1u;
                info->converged = params->wls_iters > 0u
                                      ? (st_copy.converged == 1u ? 1u : 0u)
                                      : 1u;
                info->output_energy = scaled_sq_to_f64(
                    st_copy.out_scale, st_copy.out_sq_hi, st_copy.out_sq_lo);
                info->peak_mag = (double)st_copy.peak_mag;
                info->mean_coherence = ((double)st_copy.mean_coh_hi +
                                        (double)st_copy.mean_coh_lo) /
                                       (double)n_pix;
                info->final_rel_res = params->wls_iters > 0u
                                          ? (double)st_copy.final_rel_res
                                          : 0.0;
                info->gpu_ns = gns;
                if (!isfinite(info->output_energy) ||
                    !isfinite(info->peak_mag) ||
                    !isfinite(info->mean_coherence) ||
                    !isfinite(info->final_rel_res)) {
                    st = BM_ERR_NONFINITE;
                }
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
