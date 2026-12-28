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

#include <baremetal/gr.h>
#include <baremetal/timing.h>

#define GR_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range workers and helpers from src/cpu_gr.c
GR_HIDDEN uint32_t bm_gr_pcores(void);
GR_HIDDEN void bm_gr_tov_eos_prep(const bm_gr_tov_params *p, double *p_div_out,
                                  double *a_off_out);
GR_HIDDEN bm_status bm_gr_cpu_kerr_ray_range(
    const float *rays_in, float *ray_out, uint32_t *status_out,
    const bm_gr_kerr_ray_params *params, uint32_t r0, uint32_t r1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t counts_out[4]);
GR_HIDDEN bm_status bm_gr_cpu_bssn_stats(
    const float *state, float *constraints_out, const bm_gr_bssn_params *params,
    double *h_rms_out, double *m_rms_out, double *sc_out, double *ss_out,
    double *pk_out);
GR_HIDDEN bm_status bm_gr_cpu_pn_waveform_range(
    const float *binaries_in, float *h_plus_out, float *h_cross_out,
    float *x_out, float *phase_out, const bm_gr_pn_waveform_params *params,
    uint32_t b0, uint32_t b1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out, uint32_t *isco_hits_out);
GR_HIDDEN bm_status bm_gr_cpu_matched_filter_range(
    const float *strain_fd, const float *templates_fd, const float *psd,
    float *triggers_out, uint32_t *peak_idx_out, float *snr_ts_out,
    const bm_gr_matched_filter_params *params, uint32_t k0, uint32_t k1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
GR_HIDDEN bm_status bm_gr_cpu_tov_range(
    const float *stars_in, float *tov_out, const bm_gr_tov_params *params,
    uint32_t s0, uint32_t s1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out);
GR_HIDDEN void bm_gr_cpu_hydro_stats(
    const float *cons, const float *prim, const bm_gr_hydro_params *params,
    double *mass_out, double *max_w_out, double *sc_out, double *ss_out,
    double *pk_out);

#define GR_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define GR_POOL_KEEP 8u
#define GR_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define GR_SUM_BYTES ((size_t)BM_GR_SUMMARY_WORDS * sizeof(uint32_t))
#define GR_ST_NONFINITE 1u
#define GR_ST_RANGE 2u
#define GR_ST_MEMORY 4u
#define GR_PI 3.14159265358979323846264338327950288
#define GR_TWO_PI 6.28318530717958647692528676655900577
#define GR_FOUR_PI 12.56637061435917295385057353311801154
#define GR_EULER_GAMMA 0.57721566490153286060651209008240243
#define GR_TW_TOTAL 8192u

#define GR_HETERO_CAL_CALLS 5u
#define GR_HETERO_WINDOW 64u
#define GR_HETERO_ALONE_TICK 32u
#define GR_HETERO_MIN_FRAC 0.15
#define GR_HETERO_MAX_FRAC 0.98
#define GR_HETERO_HYSTERESIS 0.03
#define GR_HETERO_RATE_ALPHA 0.50
#define GR_HETERO_SNAP_RATIO 1.25
#define GR_HETERO_OH_CAP_NS 80000ull

// AUTO CPU/GPU cut points. These four pillars pay a 70-600 us per-call GPU
// floor (command-buffer submit plus wait) while the CPU arm runs the same
// problem in 1-1000 us, so AUTO has to be able to choose the CPU. Each value is
// the largest measured shape for which the CPU arm beat the GPU (or HETERO)
// path; beyond it the previous GPU/HETERO arm is kept. See
// reports/10wh/10wh-aerogr.md for the sweeps.
//
// kerr_ray and tov are cut on the item count alone: measured across
// n_steps 200..16384 and 500..65536 the two engines' step terms move together,
// so steps are not what decides the route. tov in particular saturates - a
// 500, 8000 and 65536 step cap all cost the same 8 us on the CPU - because the
// star converges in far fewer steps than the cap, so n_steps must not appear in
// its cut.
// The bounds are set by behaviour at load ~20, not at load ~4. The CPU arm fans
// out over the core pool, and at load 20 the pool has nothing free, so a wide
// fan-out waits: tov (256,500) went from a 2x CPU win to a 1.26x CPU loss, pn
// (32,1024) from 2.9x to 1.42x and kerr (2048,200) from 1.3x to 1.11x. Every cut
// below only covers rows that still win on the CPU at that load.
#define GR_AUTO_KERR_MAX_RAYS_CPU 1024u
#define GR_AUTO_TOV_MAX_STARS_CPU 128u
#define GR_AUTO_PN_MAX_TEMPLATES_CPU 16u
// matched_filter is the one pillar the GPU genuinely wins, but not along either
// axis: the GPU's parallelism comes from templates, so it needs both a large K
// and a large n_fft. (64,16384) and (256,4096) are the same K*n_fft = 1.05e6 and
// land on opposite engines (1052 vs 2585 us, and 947 vs 329 us). The CPU is
// therefore taken for few templates at any length, and for short transforms up
// to 256 templates. K = 64 at 16384 points is CPU-favourable and still routed to
// the GPU: catching it needs a third term no load-20 measurement covers.
#define GR_AUTO_MF_MAX_TEMPLATES_CPU 8u
#define GR_AUTO_MF_MAX_NFFT_CPU 512u
#define GR_AUTO_MF_SHORT_TEMPLATES 256u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_gr_mode m)
{
    return m >= BM_GR_AUTO && m <= BM_GR_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct gr_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} gr_mtl_range;

static inline int mtl_ranges_overlap(gr_mtl_range a, gr_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const gr_mtl_range *outs, size_t n_outs,
                              const gr_mtl_range *ins, size_t n_ins)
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
    if (a == BM_ERR_GPU || b == BM_ERR_GPU) return BM_ERR_GPU;
    if (a == BM_ERR_METAL || b == BM_ERR_METAL) return BM_ERR_METAL;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & GR_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & GR_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & GR_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct gr_out_stride {
    bm_gr_buf buf;
    uint64_t item_bytes;
} gr_out_stride;

static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const gr_out_stride *outs,
                                           size_t n_outs)
{
    if (total <= 1u || frac <= 0.0 || frac >= 1.0) return 0u;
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

static inline const float *shared_f32_ro(bm_gr_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_gr_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

static inline uint32_t *shared_u32_rw(bm_gr_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint32_t *)((uint8_t *)mb.contents + b.off);
}

// Host/device shared status structure (64 bytes)
typedef struct GrSsq {
    float sc;
    float ss;
} GrSsq;

typedef struct GrStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t counts[4];
    uint32_t aux_u0;
    uint32_t aux_u1;
    float total;
    float aux;
    float peak;
    GrSsq ssq;
    uint32_t pad[3];
} GrStatHost;

// Host/MSL parameter structs
typedef struct GrKerrP {
    uint32_t n_rays, n_steps, r0, r1;
    uint32_t mask, retrograde, want_stats, pad0;
    float mass, spin, r_obs, sin_th;
    float cos_th, r_cap, r_isco, r_din;
    float r_dout, r_escape, step_size, pad1;
} GrKerrP;

typedef struct GrBssnP {
    uint32_t nx, ny, nz, n_steps;
    uint32_t bc, stage, mask, want_stats;
    float dx, dy, dz, dt;
    float eta, ko_sigma, pad0, pad1;
} GrBssnP;

typedef struct GrPnP {
    uint32_t n_templates, n_samples, pn_order, n_substeps;
    uint32_t b0, b1, mask, want_stats;
    float dt, x_isco, pad0, pad1;
} GrPnP;

typedef struct GrMfP {
    uint32_t n_templates, n_fft, k_min, k_max;
    uint32_t n_chisq_bins, k0, k1, mask;
    uint32_t want_stats, b_r, b_c, pad0;
    float df, pad1, pad2, pad3;
} GrMfP;

typedef struct GrTovP {
    uint32_t n_stars, n_steps, eos_mode, n_eos_segs;
    uint32_t s0, s1, mask, want_stats;
    float dr, pad0, pad1, pad2;
    float eos_k[BM_GR_MAX_TOV_EOS_SEGS];
    float eos_gamma[BM_GR_MAX_TOV_EOS_SEGS];
    float eos_inv_gam[BM_GR_MAX_TOV_EOS_SEGS];
    float eos_inv_gm1[BM_GR_MAX_TOV_EOS_SEGS];
    float eos_p_div[BM_GR_MAX_TOV_EOS_SEGS];
    float eos_a_off[BM_GR_MAX_TOV_EOS_SEGS];
    float eos_rho_div[BM_GR_MAX_TOV_EOS_SEGS];
} GrTovP;

typedef struct GrHydroP {
    uint32_t nx, ny, n_steps, op;
    uint32_t bc, stage, mask, want_stats;
    float dx, dy, dt, gamma_eos;
    float rho_floor, p_floor, pad0, pad1;
} GrHydroP;

typedef struct GrRedP {
    uint32_t count, stride, col_a, col_b;
    uint32_t mode, n_norm, pad0, pad1;
} GrRedP;

typedef struct GrSumP {
    uint32_t iterations, c0, c1, c2;
    uint32_t c3, div_tot, div_aux, use_counts;
    uint32_t rms_mode, pad0, pad1, pad2;
} GrSumP;

// ---------------------------------------------------------------------------
// MSL Part 1: Common Helpers, Exact Double-Float (df2), Stats & Summary
// ---------------------------------------------------------------------------

static NSString *gr_msl_part1(void)
{
    static const char s[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "#define GR_ST_NONFINITE 1u\n"
        "#define GR_ST_RANGE 2u\n"
        "#define GR_ST_MEMORY 4u\n"
        "#define GR_PI 3.14159265358979323846f\n"
        "#define GR_TWO_PI 6.28318530717958647692f\n"
        "#define GR_FOUR_PI 12.56637061435917295385f\n"
        "#define GR_EULER_GAMMA 0.57721566490153286061f\n"
        "\n"
        "struct GrSsq { float sc; float ss; };\n"
        "struct GrStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint counts[4];\n"
        "    atomic_uint aux_u0;\n"
        "    uint aux_u1;\n"
        "    float total;\n"
        "    float aux;\n"
        "    float peak;\n"
        "    GrSsq ssq;\n"
        "    uint pad[3];\n"
        "};\n"
        "struct GrKerrP {\n"
        "    uint n_rays, n_steps, r0, r1;\n"
        "    uint mask, retrograde, want_stats, pad0;\n"
        "    float mass, spin, r_obs, sin_th;\n"
        "    float cos_th, r_cap, r_isco, r_din;\n"
        "    float r_dout, r_escape, step_size, pad1;\n"
        "};\n"
        "struct GrBssnP {\n"
        "    uint nx, ny, nz, n_steps;\n"
        "    uint bc, stage, mask, want_stats;\n"
        "    float dx, dy, dz, dt;\n"
        "    float eta, ko_sigma, pad0, pad1;\n"
        "};\n"
        "struct GrPnP {\n"
        "    uint n_templates, n_samples, pn_order, n_substeps;\n"
        "    uint b0, b1, mask, want_stats;\n"
        "    float dt, x_isco, pad0, pad1;\n"
        "};\n"
        "struct GrMfP {\n"
        "    uint n_templates, n_fft, k_min, k_max;\n"
        "    uint n_chisq_bins, k0, k1, mask;\n"
        "    uint want_stats, b_r, b_c, pad0;\n"
        "    float df, pad1, pad2, pad3;\n"
        "};\n"
        "struct GrTovP {\n"
        "    uint n_stars, n_steps, eos_mode, n_eos_segs;\n"
        "    uint s0, s1, mask, want_stats;\n"
        "    float dr, pad0, pad1, pad2;\n"
        "    float eos_k[8];\n"
        "    float eos_gamma[8];\n"
        "    float eos_inv_gam[8];\n"
        "    float eos_inv_gm1[8];\n"
        "    float eos_p_div[8];\n"
        "    float eos_a_off[8];\n"
        "    float eos_rho_div[8];\n"
        "};\n"
        "struct GrHydroP {\n"
        "    uint nx, ny, n_steps, op;\n"
        "    uint bc, stage, mask, want_stats;\n"
        "    float dx, dy, dt, gamma_eos;\n"
        "    float rho_floor, p_floor, pad0, pad1;\n"
        "};\n"
        "struct GrRedP {\n"
        "    uint count, stride, col_a, col_b;\n"
        "    uint mode, n_norm, pad0, pad1;\n"
        "};\n"
        "struct GrSumP {\n"
        "    uint iterations, c0, c1, c2;\n"
        "    uint c3, div_tot, div_aux, use_counts;\n"
        "    uint rms_mode, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "static inline void gr_set_flag(device GrStat *st, uint bit) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bit, memory_order_relaxed);\n"
        "}\n"
        "static inline bool gr_has_err(device GrStat *st) {\n"
        "    return (atomic_load_explicit(&st->status_flags, memory_order_relaxed) &\n"
        "            (GR_ST_NONFINITE | GR_ST_RANGE | GR_ST_MEMORY)) != 0u;\n"
        "}\n"
        "static inline float gr_sqrt_exact(float v) {\n"
        "    if (!(v > 0.0f)) return (v == 0.0f) ? 0.0f : NAN;\n"
        "    float r = rsqrt(v);\n"
        "    float y = v * r;\n"
        "    return fma(fma(-y, y, v), 0.5f * r, y);\n"
        "}\n"
        "static inline float gr_cbrt_pos(float v) {\n"
        "    if (!(v > 0.0f)) return (v == 0.0f) ? 0.0f : NAN;\n"
        "    float y = exp(log(v) * (1.0f / 3.0f));\n"
        "    y = y - (y * y * y - v) / (3.0f * y * y);\n"
        "    y = y - (y * y * y - v) / (3.0f * y * y);\n"
        "    return y;\n"
        "}\n"
        "static inline float2 df_two_sum(float a, float b) {\n"
        "    float s = a + b;\n"
        "    float v = s - a;\n"
        "    float e = (a - (s - v)) + (b - v);\n"
        "    return float2(s, e);\n"
        "}\n"
        "static inline float2 df_add(float2 a, float2 b) {\n"
        "    float2 s = df_two_sum(a.x, b.x);\n"
        "    float2 t = df_two_sum(a.y, b.y);\n"
        "    s.y += t.x;\n"
        "    s = df_two_sum(s.x, s.y);\n"
        "    s.y += t.y;\n"
        "    return df_two_sum(s.x, s.y);\n"
        "}\n"
        "static inline float2 df_sub(float2 a, float2 b) {\n"
        "    return df_add(a, float2(-b.x, -b.y));\n"
        "}\n"
        "static inline float2 df_two_prod(float a, float b) {\n"
        "    float p = a * b;\n"
        "    float e = fma(a, b, -p);\n"
        "    return float2(p, e);\n"
        "}\n"
        "static inline float2 df_mul(float2 a, float2 b) {\n"
        "    float2 p = df_two_prod(a.x, b.x);\n"
        "    p.y += fma(a.x, b.y, a.y * b.x);\n"
        "    return df_two_sum(p.x, p.y);\n"
        "}\n"
        "static inline float2 df_div(float2 a, float2 b) {\n"
        "    float q1 = a.x / b.x;\n"
        "    float2 r = df_sub(a, df_mul(b, float2(q1, 0.0f)));\n"
        "    float q2 = r.x / b.x;\n"
        "    r = df_sub(r, df_mul(b, float2(q2, 0.0f)));\n"
        "    float q3 = r.x / b.x;\n"
        "    return df_add(df_two_sum(q1, q2), float2(q3, 0.0f));\n"
        "}\n"
        "static inline float2 df_sqrt(float2 a) {\n"
        "    if (!(a.x > 0.0f)) return float2(a.x == 0.0f ? 0.0f : NAN, 0.0f);\n"
        "    float x = gr_sqrt_exact(a.x);\n"
        "    float2 rem = df_sub(a, df_two_prod(x, x));\n"
        "    float2 y = df_two_sum(x, rem.x / (2.0f * x));\n"
        "    float2 rem2 = df_sub(a, df_mul(y, y));\n"
        "    return df_add(y, float2(rem2.x / (2.0f * y.x), 0.0f));\n"
        "}\n"
        "static inline float2 df_log_pos(float2 x) {\n"
        "    // Range reduce x = m * 2^e with m in [sqrt(0.5), sqrt(2)], then 2*atanh((m-1)/(m+1))\n"
        "    int ex = 0;\n"
        "    float mf = frexp(x.x, ex);\n"
        "    float2 m = float2(mf, ldexp(x.y, -ex));\n"
        "    if (m.x < 0.70710678f) { m = float2(m.x * 2.0f, m.y * 2.0f); ex -= 1; }\n"
        "    float2 u = df_div(df_sub(m, float2(1.0f, 0.0f)), df_add(m, float2(1.0f, 0.0f)));\n"
        "    float2 u2 = df_mul(u, u);\n"
        "    float2 term = u;\n"
        "    float2 sum = u;\n"
        "    for (int k = 1; k <= 8; k++) {\n"
        "        term = df_mul(term, u2);\n"
        "        sum = df_add(sum, df_div(term, float2(float(2 * k + 1), 0.0f)));\n"
        "    }\n"
        "    sum = float2(sum.x * 2.0f, sum.y * 2.0f);\n"
        "    const float2 ln2 = float2(0.6931471824645996f, -1.904654299957768e-9f);\n"
        "    return df_add(sum, df_mul(float2(float(ex), 0.0f), ln2));\n"
        "}\n"
        "static inline float2 ssq_add(float2 acc, float x) {\n"
        "    if (!isfinite(x)) return float2(NAN, 1.0f);\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return acc;\n"
        "    if (!isfinite(acc.x)) return acc;\n"
        "    if (acc.x == 0.0f) return float2(ax, 1.0f);\n"
        "    if (ax > acc.x) {\n"
        "        float r = acc.x / ax;\n"
        "        return float2(ax, acc.y * (r * r) + 1.0f);\n"
        "    }\n"
        "    float r = ax / acc.x;\n"
        "    return float2(acc.x, acc.y + r * r);\n"
        "}\n"
        "static inline float2 ssq_merge(float2 a, float2 b) {\n"
        "    if (!isfinite(a.x) || !isfinite(a.y)) return a;\n"
        "    if (!isfinite(b.x) || !isfinite(b.y)) return b;\n"
        "    if (b.x == 0.0f) return a;\n"
        "    if (a.x == 0.0f) return b;\n"
        "    if (b.x > a.x) {\n"
        "        float r = a.x / b.x;\n"
        "        return float2(b.x, b.y + a.y * (r * r));\n"
        "    }\n"
        "    float r = b.x / a.x;\n"
        "    return float2(a.x, a.y + b.y * (r * r));\n"
        "}\n"
        "\n"
        "kernel void gr_init_stat(device GrStat *st [[buffer(0)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    atomic_store_explicit(&st->status_flags, 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->max_iters, 0u, memory_order_relaxed);\n"
        "    for (uint i = 0u; i < 4u; i++)\n"
        "        atomic_store_explicit(&st->counts[i], 0u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->aux_u0, 0u, memory_order_relaxed);\n"
        "    st->aux_u1 = 0u;\n"
        "    st->total = 0.0f; st->aux = 0.0f; st->peak = 0.0f;\n"
        "    st->ssq = {0.0f, 0.0f};\n"
        "}\n"
        "\n"
        "kernel void gr_reduce_stats(\n"
        "    device const float *buf_a [[buffer(0)]],\n"
        "    device const float *buf_b [[buffer(1)]],\n"
        "    device GrStat *st [[buffer(2)]],\n"
        "    constant GrRedP &p [[buffer(3)]],\n"
        "    uint tid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = gr_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    float2 tot = float2(0.0f, 0.0f);\n"
        "    float2 aux = float2(0.0f, 0.0f);\n"
        "    float pk = 0.0f;\n"
        "    float2 ssq = float2(0.0f, 0.0f);\n"
        "    for (uint i = tid; i < p.count; i += 256u) {\n"
        "        if (p.mode == 0u) {\n"
        "            // Strided AoS table buf_a[i * stride + col_a / col_b]\n"
        "            float va = buf_a[i * p.stride + p.col_a];\n"
        "            float vb = buf_a[i * p.stride + p.col_b];\n"
        "            tot = df_add(tot, float2(va, 0.0f));\n"
        "            aux = df_add(aux, float2(vb, 0.0f));\n"
        "            float av = fabs(va);\n"
        "            if (av > pk) pk = av;\n"
        "            ssq = ssq_add(ssq, va);\n"
        "        } else if (p.mode == 1u) {\n"
        "            // PN waveform: buf_a = h_plus, buf_b = h_cross\n"
        "            float hp = buf_a[i], hc = buf_b[i];\n"
        "            tot = df_add(tot, df_add(df_two_prod(hp, hp), df_two_prod(hc, hc)));\n"
        "            float av = fabs(hp);\n"
        "            if (av > pk) pk = av;\n"
        "            ssq = ssq_add(ssq, hp);\n"
        "        } else if (p.mode == 2u) {\n"
        "            // BSSN: buf_a = state[24*N], buf_b = constraints[4*N]\n"
        "            uint N = p.count;\n"
        "            float H = buf_b[i];\n"
        "            float mx = buf_b[N + i], my = buf_b[2u * N + i], mz = buf_b[3u * N + i];\n"
        "            tot = df_add(tot, df_two_prod(H, H));\n"
        "            float m2 = fma(mx, mx, fma(my, my, mz * mz));\n"
        "            aux = df_add(aux, float2(m2, 0.0f));\n"
        "            for (uint f = 0u; f < 24u; f++) {\n"
        "                float v = buf_a[f * N + i];\n"
        "                float av = fabs(v);\n"
        "                if (av > pk) pk = av;\n"
        "                ssq = ssq_add(ssq, v);\n"
        "            }\n"
        "        } else if (p.mode == 3u) {\n"
        "            // Hydro: buf_a = cons[4*N], buf_b = prim[5*N], col_a holds dV bits\n"
        "            uint N = p.count;\n"
        "            float dV = as_type<float>(p.col_a);\n"
        "            float D = buf_a[i];\n"
        "            float rho = buf_b[i];\n"
        "            float W = buf_b[4u * N + i];\n"
        "            tot = df_add(tot, df_two_prod(D, dV));\n"
        "            if (W > aux.x) aux.x = W;\n"
        "            float av = fabs(rho);\n"
        "            if (av > pk) pk = av;\n"
        "            ssq = ssq_add(ssq, rho);\n"
        "        } else if (p.mode == 4u) {\n"
        "            // PN auxiliary: average final x across templates stored in buf_a\n"
        "            aux = df_add(aux, float2(buf_a[i], 0.0f));\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 s_tot[256];\n"
        "    threadgroup float2 s_aux[256];\n"
        "    threadgroup float s_pk[256];\n"
        "    threadgroup float2 s_ssq[256];\n"
        "    s_tot[tid] = tot;\n"
        "    s_aux[tid] = aux;\n"
        "    s_pk[tid] = pk;\n"
        "    s_ssq[tid] = ssq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            s_tot[tid] = df_add(s_tot[tid], s_tot[tid + s]);\n"
        "            if (p.mode == 3u) {\n"
        "                if (s_aux[tid + s].x > s_aux[tid].x) s_aux[tid].x = s_aux[tid + s].x;\n"
        "            } else {\n"
        "                s_aux[tid] = df_add(s_aux[tid], s_aux[tid + s]);\n"
        "            }\n"
        "            if (s_pk[tid + s] > s_pk[tid]) s_pk[tid] = s_pk[tid + s];\n"
        "            s_ssq[tid] = ssq_merge(s_ssq[tid], s_ssq[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (p.mode == 4u) {\n"
        "            st->aux = s_aux[0].x;\n"
        "        } else {\n"
        "            st->total = s_tot[0].x;\n"
        "            st->aux = (p.mode == 3u) ? (s_aux[0].x > 1.0f ? s_aux[0].x : 1.0f) : s_aux[0].x;\n"
        "            st->peak = s_pk[0];\n"
        "            st->ssq = {s_ssq[0].x, s_ssq[0].y};\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void gr_write_summary(\n"
        "    device const GrStat *st [[buffer(0)]],\n"
        "    device uint *sum_out [[buffer(1)]],\n"
        "    constant GrSumP &p [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u) return;\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float scode = 0.0f;\n"
        "    if ((fl & GR_ST_MEMORY) != 0u) scode = 3.0f;\n"
        "    else if ((fl & GR_ST_NONFINITE) != 0u) scode = 1.0f;\n"
        "    else if ((fl & GR_ST_RANGE) != 0u) scode = 2.0f;\n"
        "    float tot = st->total;\n"
        "    float aux = st->aux;\n"
        "    if (p.rms_mode != 0u) {\n"
        "        tot = p.div_tot > 0u ? gr_sqrt_exact(tot / float(p.div_tot)) : 0.0f;\n"
        "        aux = p.div_aux > 0u ? gr_sqrt_exact(aux / float(p.div_aux)) : 0.0f;\n"
        "    } else {\n"
        "        if (p.div_tot > 0u) tot /= float(p.div_tot);\n"
        "        if (p.div_aux > 0u) aux /= float(p.div_aux);\n"
        "    }\n"
        "    sum_out[0] = as_type<uint>(tot);\n"
        "    sum_out[1] = as_type<uint>(aux);\n"
        "    sum_out[2] = as_type<uint>(st->peak);\n"
        "    sum_out[3] = as_type<uint>(scode);\n"
        "    if (p.use_counts == 1u) {\n"
        "        for (uint i = 0u; i < 4u; i++)\n"
        "            sum_out[4u + i] = atomic_load_explicit(&st->counts[i], memory_order_relaxed);\n"
        "    } else if (p.use_counts == 2u) {\n"
        "        sum_out[4] = p.c0; sum_out[5] = p.c1;\n"
        "        sum_out[6] = atomic_load_explicit(&st->counts[2], memory_order_relaxed);\n"
        "        sum_out[7] = p.c3;\n"
        "    } else {\n"
        "        sum_out[4] = p.c0; sum_out[5] = p.c1;\n"
        "        sum_out[6] = p.c2; sum_out[7] = p.c3;\n"
        "    }\n"
        "    sum_out[8] = p.iterations;\n"
        "    sum_out[9] = as_type<uint>(st->ssq.sc);\n"
        "    sum_out[10] = as_type<uint>(st->ssq.ss);\n"
        "    sum_out[11] = fl;\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 2: Pillar 1 (Kerr Geodesics) & Pillar 2 (3+1 BSSNOK Evolution)
// ---------------------------------------------------------------------------

static NSString *gr_msl_part2(void)
{
    static const char s[] =
        "\n"
        "// --- Pillar 1: Kerr Black-Hole Null Geodesics ---\n"
        "static inline float kerr_dphi_dmino_u(float u, float mu, float m, float a,\n"
        "                                      float a2, float lz) {\n"
        "    float del_u = 1.0f + u * fma(a2, u, -2.0f * m);\n"
        "    float d_safe = del_u > 1e-5f ? del_u : 1e-5f;\n"
        "    float t1 = (a * u * fma(-a * lz, u, 2.0f * m)) / d_safe;\n"
        "    float s2 = fma(-mu, mu, 1.0f);\n"
        "    float t2 = lz == 0.0f ? 0.0f : (lz / (s2 > 1e-12f ? s2 : 1e-12f));\n"
        "    return t1 + t2;\n"
        "}\n"
        "static inline float hermite_eval(float y0, float m0, float y1, float m1, float t) {\n"
        "    float t2 = t * t, t3 = t2 * t;\n"
        "    return (2.0f * t3 - 3.0f * t2 + 1.0f) * y0 + (t3 - 2.0f * t2 + t) * m0 +\n"
        "           (-2.0f * t3 + 3.0f * t2) * y1 + (t3 - t2) * m1;\n"
        "}\n"
        "static inline float hermite_deriv(float y0, float m0, float y1, float m1, float t) {\n"
        "    float t2 = t * t;\n"
        "    return (6.0f * t2 - 6.0f * t) * y0 + (3.0f * t2 - 4.0f * t + 1.0f) * m0 +\n"
        "           (-6.0f * t2 + 6.0f * t) * y1 + (3.0f * t2 - 2.0f * t) * m1;\n"
        "}\n"
        "static inline float hermite_root(float y0, float m0, float y1, float m1, float target) {\n"
        "    float denom = y1 - y0;\n"
        "    float t = fabs(denom) > 1e-30f ? (target - y0) / denom : 0.5f;\n"
        "    if (t < 0.0f) t = 0.0f;\n"
        "    if (t > 1.0f) t = 1.0f;\n"
        "    for (int it = 0; it < 3; it++) {\n"
        "        float f = hermite_eval(y0, m0, y1, m1, t) - target;\n"
        "        float df = hermite_deriv(y0, m0, y1, m1, t);\n"
        "        if (fabs(df) > 1e-20f) {\n"
        "            float nt = t - f / df;\n"
        "            if (nt >= 0.0f && nt <= 1.0f) t = nt;\n"
        "        }\n"
        "    }\n"
        "    return t;\n"
        "}\n"
        "kernel void gr_kerr_ray_kernel(\n"
        "    device const float *rays_in [[buffer(0)]],\n"
        "    device float *ray_out [[buffer(1)]],\n"
        "    device uint *status_out [[buffer(2)]],\n"
        "    device GrStat *st [[buffer(3)]],\n"
        "    constant GrKerrP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint idx = p.r0 + gid;\n"
        "    if (idx >= p.r1) return;\n"
        "    float alpha = rays_in[2u * idx];\n"
        "    float beta = rays_in[2u * idx + 1u];\n"
        "    if (!isfinite(alpha) || !isfinite(beta)) {\n"
        "        gr_set_flag(st, GR_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    const float m = p.mass, a = p.spin, a2 = a * a;\n"
        "    const float u0 = 1.0f / p.r_obs, u_esc = 1.0f / p.r_escape, u_cap = 1.0f / p.r_cap;\n"
        "    const float ds = p.step_size;\n"
        "    const float s_orb = p.retrograde != 0u ? -1.0f : 1.0f;\n"
        "    const float sqrt_m = gr_sqrt_exact(m), m2 = m * m;\n"
        "    float lz = -alpha * p.sin_th;\n"
        "    float q = fma(beta, beta, p.cos_th * p.cos_th * fma(alpha, alpha, -a2));\n"
        "    float ap = alpha + a * p.sin_th;\n"
        "    float K = fma(ap, ap, beta * beta);\n"
        "    float Au = a * (a - lz);\n"
        "    float p_u0 = fma(Au, u0 * u0, 1.0f);\n"
        "    float del_u0 = 1.0f + u0 * fma(a2, u0, -2.0f * m);\n"
        "    float U0 = fma(p_u0, p_u0, -K * u0 * u0 * del_u0);\n"
        "    if (!isfinite(U0) || U0 < 0.0f) {\n"
        "        gr_set_flag(st, !isfinite(U0) ? GR_ST_NONFINITE : GR_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    float u = u0, vu = gr_sqrt_exact(U0);\n"
        "    float mu = p.cos_th, vmu = beta * p.sin_th, phi = 0.0f;\n"
        "    float c2 = a2 - q - lz * lz, a2_2 = 2.0f * a2;\n"
        "    float h_base = ds / gr_sqrt_exact(K + 4.0f * m2);\n"
        "    uint rstatus = 3u;\n"
        "    float redshift = 0.0f, intensity = 0.0f;\n"
        "    for (uint step = 0u; step < p.n_steps; step++) {\n"
        "        float u_prev = u, vu_prev = vu, mu_prev = mu, vmu_prev = vmu, phi_prev = phi;\n"
        "        float h = h_base / (1.0f + m * u);\n"
        "        float hh = 0.5f * h;\n"
        "        float ku1 = vu;\n"
        "        float kvu1 = u * (2.0f * Au * fma(Au, u * u, 1.0f) - K + u * fma(-a2_2 * K, u, 3.0f * m * K));\n"
        "        float km1 = vmu;\n"
        "        float kvm1 = mu * fma(-a2_2, mu * mu, c2);\n"
        "        float kp1 = kerr_dphi_dmino_u(u, mu, m, a, a2, lz);\n"
        "\n"
        "        float u2 = fma(hh, ku1, u), vu2 = fma(hh, kvu1, vu);\n"
        "        float mu2 = fma(hh, km1, mu), vmu2 = fma(hh, kvm1, vmu);\n"
        "        float ku2 = vu2;\n"
        "        float kvu2 = u2 * (2.0f * Au * fma(Au, u2 * u2, 1.0f) - K + u2 * fma(-a2_2 * K, u2, 3.0f * m * K));\n"
        "        float km2 = vmu2;\n"
        "        float kvm2 = mu2 * fma(-a2_2, mu2 * mu2, c2);\n"
        "        float kp2 = kerr_dphi_dmino_u(u2, mu2, m, a, a2, lz);\n"
        "\n"
        "        float u3 = fma(hh, ku2, u), vu3 = fma(hh, kvu2, vu);\n"
        "        float mu3 = fma(hh, km2, mu), vmu3 = fma(hh, kvm2, vmu);\n"
        "        float ku3 = vu3;\n"
        "        float kvu3 = u3 * (2.0f * Au * fma(Au, u3 * u3, 1.0f) - K + u3 * fma(-a2_2 * K, u3, 3.0f * m * K));\n"
        "        float km3 = vmu3;\n"
        "        float kvm3 = mu3 * fma(-a2_2, mu3 * mu3, c2);\n"
        "        float kp3 = kerr_dphi_dmino_u(u3, mu3, m, a, a2, lz);\n"
        "\n"
        "        float u4 = fma(h, ku3, u), vu4 = fma(h, kvu3, vu);\n"
        "        float mu4 = fma(h, km3, mu), vmu4 = fma(h, kvm3, vmu);\n"
        "        float ku4 = vu4;\n"
        "        float kvu4 = u4 * (2.0f * Au * fma(Au, u4 * u4, 1.0f) - K + u4 * fma(-a2_2 * K, u4, 3.0f * m * K));\n"
        "        float km4 = vmu4;\n"
        "        float kvm4 = mu4 * fma(-a2_2, mu4 * mu4, c2);\n"
        "        float kp4 = kerr_dphi_dmino_u(u4, mu4, m, a, a2, lz);\n"
        "\n"
        "        float h6 = h * (1.0f / 6.0f);\n"
        "        u = fma(h6, ku1 + 2.0f * (ku2 + ku3) + ku4, u);\n"
        "        vu = fma(h6, kvu1 + 2.0f * (kvu2 + kvu3) + kvu4, vu);\n"
        "        mu = fma(h6, km1 + 2.0f * (km2 + km3) + km4, mu);\n"
        "        vmu = fma(h6, kvm1 + 2.0f * (kvm2 + kvm3) + kvm4, vmu);\n"
        "        phi = fma(h6, kp1 + 2.0f * (kp2 + kp3) + kp4, phi);\n"
        "        if (!isfinite(u) || !isfinite(vu) || !isfinite(mu) || !isfinite(vmu) || !isfinite(phi)) {\n"
        "            gr_set_flag(st, GR_ST_NONFINITE);\n"
        "            return;\n"
        "        }\n"
        "        if (p.r_dout > 0.0f && ((mu_prev > 0.0f && mu <= 0.0f) || (mu_prev < 0.0f && mu >= 0.0f))) {\n"
        "            float tc = hermite_root(mu_prev, h * vmu_prev, mu, h * vmu, 0.0f);\n"
        "            float uc = hermite_eval(u_prev, h * vu_prev, u, h * vu, tc);\n"
        "            if (uc > 1e-12f) {\n"
        "                float rc = 1.0f / uc;\n"
        "                if (rc >= p.r_din && rc <= p.r_dout) {\n"
        "                    float vuc = hermite_deriv(u_prev, h * vu_prev, u, h * vu, tc) / h;\n"
        "                    float vmuc = hermite_deriv(mu_prev, h * vmu_prev, mu, h * vmu, tc) / h;\n"
        "                    float dphi_e = kerr_dphi_dmino_u(u, mu, m, a, a2, lz);\n"
        "                    float phic = hermite_eval(phi_prev, h * kp1, phi, h * dphi_e, tc);\n"
        "                    u = uc; vu = vuc; mu = 0.0f; vmu = vmuc; phi = phic;\n"
        "                    float inv_r = m * uc;\n"
        "                    float r32 = rc * gr_sqrt_exact(rc);\n"
        "                    float num_sq = 1.0f - 3.0f * inv_r + (2.0f * s_orb * a * sqrt_m) / r32;\n"
        "                    float den = 1.0f + (s_orb * sqrt_m * (a - lz)) / r32;\n"
        "                    if (num_sq > 0.0f && den > 1e-6f) {\n"
        "                        redshift = gr_sqrt_exact(num_sq) / den;\n"
        "                        float g2 = redshift * redshift;\n"
        "                        float g4 = g2 * g2;\n"
        "                        float rt = 1.0f - gr_sqrt_exact(p.r_isco * uc);\n"
        "                        float f_nt = (inv_r * inv_r * inv_r) * (rt > 0.0f ? rt : 0.0f);\n"
        "                        intensity = g4 * f_nt;\n"
        "                    }\n"
        "                    rstatus = 2u;\n"
        "                    break;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (u >= u_cap || u2 >= u_cap || u3 >= u_cap) {\n"
        "            rstatus = 1u;\n"
        "            break;\n"
        "        }\n"
        "        if (u <= u_esc && vu < 0.0f) {\n"
        "            float u_new = u, vu_new = vu, mu_new = mu, vmu_new = vmu, phi_new = phi;\n"
        "            float tc = hermite_root(u_prev, h * vu_prev, u_new, h * vu_new, u_esc);\n"
        "            float dphi_e = kerr_dphi_dmino_u(u_new, mu_new, m, a, a2, lz);\n"
        "            u = u_esc;\n"
        "            vu = hermite_deriv(u_prev, h * vu_prev, u_new, h * vu_new, tc) / h;\n"
        "            mu = hermite_eval(mu_prev, h * vmu_prev, mu_new, h * vmu_new, tc);\n"
        "            vmu = hermite_deriv(mu_prev, h * vmu_prev, mu_new, h * vmu_new, tc) / h;\n"
        "            phi = hermite_eval(phi_prev, h * kp1, phi_new, h * dphi_e, tc);\n"
        "            rstatus = 0u;\n"
        "            break;\n"
        "        }\n"
        "    }\n"
        "    float p_ue = fma(Au, u * u, 1.0f);\n"
        "    float del_ue = 1.0f + u * fma(a2, u, -2.0f * m);\n"
        "    float U_e = fma(p_ue, p_ue, -K * u * u * del_ue);\n"
        "    float mu2_e = mu * mu;\n"
        "    float Th_e = q + mu2_e * fma(-a2, mu2_e, c2);\n"
        "    float u_sc = p_ue * p_ue > 1.0f ? p_ue * p_ue : 1.0f;\n"
        "    float th_sc = K > m2 ? K : m2;\n"
        "    float ham_err = fabs(fma(vu, vu, -U_e)) / u_sc + fabs(fma(vmu, vmu, -Th_e)) / th_sc;\n"
        "    float om_mu2 = fma(-mu, mu, 1.0f);\n"
        "    float q_e = om_mu2 > 1e-6f ? ((vmu * vmu + mu2_e * lz * lz) / om_mu2 - a2 * mu2_e) : q;\n"
        "    float r_e = u > 1e-12f ? (1.0f / u) : p.r_escape;\n"
        "    if (!isfinite(r_e) || !isfinite(mu) || !isfinite(phi) || !isfinite(redshift) ||\n"
        "        !isfinite(intensity) || !isfinite(ham_err) || !isfinite(q_e) || !isfinite(lz)) {\n"
        "        gr_set_flag(st, GR_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    uint base = 8u * idx;\n"
        "    ray_out[base + 0u] = r_e; ray_out[base + 1u] = mu;\n"
        "    ray_out[base + 2u] = phi; ray_out[base + 3u] = redshift;\n"
        "    ray_out[base + 4u] = intensity; ray_out[base + 5u] = ham_err;\n"
        "    ray_out[base + 6u] = q_e; ray_out[base + 7u] = lz;\n"
        "    if ((p.mask & 1u) != 0u) status_out[idx] = rstatus;\n"
        "    if (p.want_stats != 0u) {\n"
        "        atomic_fetch_add_explicit(&st->counts[rstatus], 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// --- Pillar 2: 3D 3+1 BSSNOK Vacuum Einstein Evolution & Constraints ---\n"
        "static inline int bssn_idx_1d(int i, int n, uint bc) {\n"
        "    if (bc == 0u) {\n"
        "        if (i < 0) return i + n;\n"
        "        if (i >= n) return i - n;\n"
        "        return i;\n"
        "    }\n"
        "    return i < 0 ? 0 : (i >= n ? n - 1 : i);\n"
        "}\n"
        "struct BssnOff {\n"
        "    uint xm2, xm1, x0, xp1, xp2;\n"
        "    uint ym2, ym1, y0, yp1, yp2;\n"
        "    uint zm2, zm1, z0, zp1, zp2;\n"
        "};\n"
        "static inline BssnOff make_bssn_off(uint x, uint y, uint z, uint nx, uint ny, uint nz, uint bc) {\n"
        "    BssnOff o;\n"
        "    int ix = int(x), iy = int(y), iz = int(z);\n"
        "    int inx = int(nx), iny = int(ny), inz = int(nz);\n"
        "    uint plane = nx * ny;\n"
        "    o.xm2 = uint(bssn_idx_1d(ix - 2, inx, bc));\n"
        "    o.xm1 = uint(bssn_idx_1d(ix - 1, inx, bc));\n"
        "    o.x0  = x;\n"
        "    o.xp1 = uint(bssn_idx_1d(ix + 1, inx, bc));\n"
        "    o.xp2 = uint(bssn_idx_1d(ix + 2, inx, bc));\n"
        "    o.ym2 = uint(bssn_idx_1d(iy - 2, iny, bc)) * nx;\n"
        "    o.ym1 = uint(bssn_idx_1d(iy - 1, iny, bc)) * nx;\n"
        "    o.y0  = y * nx;\n"
        "    o.yp1 = uint(bssn_idx_1d(iy + 1, iny, bc)) * nx;\n"
        "    o.yp2 = uint(bssn_idx_1d(iy + 2, iny, bc)) * nx;\n"
        "    o.zm2 = uint(bssn_idx_1d(iz - 2, inz, bc)) * plane;\n"
        "    o.zm1 = uint(bssn_idx_1d(iz - 1, inz, bc)) * plane;\n"
        "    o.z0  = z * plane;\n"
        "    o.zp1 = uint(bssn_idx_1d(iz + 1, inz, bc)) * plane;\n"
        "    o.zp2 = uint(bssn_idx_1d(iz + 2, inz, bc)) * plane;\n"
        "    return o;\n"
        "}\n"
        "static inline float bs_d1x(device const float *f, BssnOff o, float inv12) {\n"
        "    uint b = o.z0 + o.y0;\n"
        "    return (f[b + o.xm2] - 8.0f * f[b + o.xm1] + 8.0f * f[b + o.xp1] - f[b + o.xp2]) * inv12;\n"
        "}\n"
        "static inline float bs_d1y(device const float *f, BssnOff o, float inv12) {\n"
        "    uint b = o.z0 + o.x0;\n"
        "    return (f[b + o.ym2] - 8.0f * f[b + o.ym1] + 8.0f * f[b + o.yp1] - f[b + o.yp2]) * inv12;\n"
        "}\n"
        "static inline float bs_d1z(device const float *f, BssnOff o, float inv12) {\n"
        "    uint b = o.y0 + o.x0;\n"
        "    return (f[b + o.zm2] - 8.0f * f[b + o.zm1] + 8.0f * f[b + o.zp1] - f[b + o.zp2]) * inv12;\n"
        "}\n"
        "static inline float bs_d2x(device const float *f, BssnOff o, float inv12h2) {\n"
        "    uint b = o.z0 + o.y0;\n"
        "    return (-f[b + o.xm2] + 16.0f * f[b + o.xm1] - 30.0f * f[b + o.x0] + 16.0f * f[b + o.xp1] - f[b + o.xp2]) * inv12h2;\n"
        "}\n"
        "static inline float bs_d2y(device const float *f, BssnOff o, float inv12h2) {\n"
        "    uint b = o.z0 + o.x0;\n"
        "    return (-f[b + o.ym2] + 16.0f * f[b + o.ym1] - 30.0f * f[b + o.y0] + 16.0f * f[b + o.yp1] - f[b + o.yp2]) * inv12h2;\n"
        "}\n"
        "static inline float bs_d2z(device const float *f, BssnOff o, float inv12h2) {\n"
        "    uint b = o.y0 + o.x0;\n"
        "    return (-f[b + o.zm2] + 16.0f * f[b + o.zm1] - 30.0f * f[b + o.z0] + 16.0f * f[b + o.zp1] - f[b + o.zp2]) * inv12h2;\n"
        "}\n"
        "static inline float bs_d2xy(device const float *f, BssnOff o, float inv144) {\n"
        "    uint z = o.z0;\n"
        "    float r0 = (f[z + o.ym2 + o.xm2] - 8.0f * f[z + o.ym2 + o.xm1] + 8.0f * f[z + o.ym2 + o.xp1] - f[z + o.ym2 + o.xp2]);\n"
        "    float r1 = (f[z + o.ym1 + o.xm2] - 8.0f * f[z + o.ym1 + o.xm1] + 8.0f * f[z + o.ym1 + o.xp1] - f[z + o.ym1 + o.xp2]);\n"
        "    float r2 = (f[z + o.yp1 + o.xm2] - 8.0f * f[z + o.yp1 + o.xm1] + 8.0f * f[z + o.yp1 + o.xp1] - f[z + o.yp1 + o.xp2]);\n"
        "    float r3 = (f[z + o.yp2 + o.xm2] - 8.0f * f[z + o.yp2 + o.xm1] + 8.0f * f[z + o.yp2 + o.xp1] - f[z + o.yp2 + o.xp2]);\n"
        "    return (r0 - 8.0f * r1 + 8.0f * r2 - r3) * inv144;\n"
        "}\n"
        "static inline float bs_d2xz(device const float *f, BssnOff o, float inv144) {\n"
        "    uint y = o.y0;\n"
        "    float r0 = (f[o.zm2 + y + o.xm2] - 8.0f * f[o.zm2 + y + o.xm1] + 8.0f * f[o.zm2 + y + o.xp1] - f[o.zm2 + y + o.xp2]);\n"
        "    float r1 = (f[o.zm1 + y + o.xm2] - 8.0f * f[o.zm1 + y + o.xm1] + 8.0f * f[o.zm1 + y + o.xp1] - f[o.zm1 + y + o.xp2]);\n"
        "    float r2 = (f[o.zp1 + y + o.xm2] - 8.0f * f[o.zp1 + y + o.xm1] + 8.0f * f[o.zp1 + y + o.xp1] - f[o.zp1 + y + o.xp2]);\n"
        "    float r3 = (f[o.zp2 + y + o.xm2] - 8.0f * f[o.zp2 + y + o.xm1] + 8.0f * f[o.zp2 + y + o.xp1] - f[o.zp2 + y + o.xp2]);\n"
        "    return (r0 - 8.0f * r1 + 8.0f * r2 - r3) * inv144;\n"
        "}\n"
        "static inline float bs_d2yz(device const float *f, BssnOff o, float inv144) {\n"
        "    uint x = o.x0;\n"
        "    float r0 = (f[o.zm2 + o.ym2 + x] - 8.0f * f[o.zm2 + o.ym1 + x] + 8.0f * f[o.zm2 + o.yp1 + x] - f[o.zm2 + o.yp2 + x]);\n"
        "    float r1 = (f[o.zm1 + o.ym2 + x] - 8.0f * f[o.zm1 + o.ym1 + x] + 8.0f * f[o.zm1 + o.yp1 + x] - f[o.zm1 + o.yp2 + x]);\n"
        "    float r2 = (f[o.zp1 + o.ym2 + x] - 8.0f * f[o.zp1 + o.ym1 + x] + 8.0f * f[o.zp1 + o.yp1 + x] - f[o.zp1 + o.yp2 + x]);\n"
        "    float r3 = (f[o.zp2 + o.ym2 + x] - 8.0f * f[o.zp2 + o.ym1 + x] + 8.0f * f[o.zp2 + o.yp1 + x] - f[o.zp2 + o.yp2 + x]);\n"
        "    return (r0 - 8.0f * r1 + 8.0f * r2 - r3) * inv144;\n"
        "}\n"
        "static inline float bs_ko(device const float *f, BssnOff o, float ix, float iy, float iz, float sig) {\n"
        "    if (sig == 0.0f) return 0.0f;\n"
        "    float f0 = f[o.z0 + o.y0 + o.x0];\n"
        "    uint bx = o.z0 + o.y0, by = o.z0 + o.x0, bz = o.y0 + o.x0;\n"
        "    float kx = (f[bx + o.xm2] - 4.0f * f[bx + o.xm1] + 6.0f * f0 - 4.0f * f[bx + o.xp1] + f[bx + o.xp2]) * ix;\n"
        "    float ky = (f[by + o.ym2] - 4.0f * f[by + o.ym1] + 6.0f * f0 - 4.0f * f[by + o.yp1] + f[by + o.yp2]) * iy;\n"
        "    float kz = (f[bz + o.zm2] - 4.0f * f[bz + o.zm1] + 6.0f * f0 - 4.0f * f[bz + o.zp1] + f[bz + o.zp2]) * iz;\n"
        "    return -sig * (kx + ky + kz);\n"
        "}\n"
        "static inline float sym3_det_g(thread const float g[6]) {\n"
        "    return g[0] * (g[3] * g[5] - g[4] * g[4]) -\n"
        "           g[1] * (g[1] * g[5] - g[4] * g[2]) +\n"
        "           g[2] * (g[1] * g[4] - g[3] * g[2]);\n"
        "}\n"
        "static inline bool sym3_inv_g(thread const float g[6], thread float gi[6], thread float &det_o) {\n"
        "    float c00 = g[3] * g[5] - g[4] * g[4];\n"
        "    float c01 = -(g[1] * g[5] - g[4] * g[2]);\n"
        "    float c02 = g[1] * g[4] - g[3] * g[2];\n"
        "    float c11 = g[0] * g[5] - g[2] * g[2];\n"
        "    float c12 = -(g[0] * g[4] - g[1] * g[2]);\n"
        "    float c22 = g[0] * g[3] - g[1] * g[1];\n"
        "    float det = g[0] * c00 + g[1] * c01 + g[2] * c02;\n"
        "    det_o = det;\n"
        "    if (!isfinite(det) || !(det > 1e-30f)) return false;\n"
        "    gi[0] = c00 / det; gi[1] = c01 / det; gi[2] = c02 / det;\n"
        "    gi[3] = c11 / det; gi[4] = c12 / det; gi[5] = c22 / det;\n"
        "    return true;\n"
        "}\n"
        "kernel void gr_bssn_validate(\n"
        "    device const float *u [[buffer(0)]],\n"
        "    device GrStat *st [[buffer(1)]],\n"
        "    constant GrBssnP &p [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint N = p.nx * p.ny * p.nz;\n"
        "    uint fl = 0u;\n"
        "    for (uint i = gid; i < N; i += gsz) {\n"
        "        for (uint f = 0u; f < 24u; f++) {\n"
        "            if (!isfinite(u[f * N + i])) fl |= GR_ST_NONFINITE;\n"
        "        }\n"
        "        float gt[6] = {u[1u*N+i], u[2u*N+i], u[3u*N+i], u[4u*N+i], u[5u*N+i], u[6u*N+i]};\n"
        "        float det = sym3_det_g(gt);\n"
        "        float alp = u[17u * N + i];\n"
        "        if (!isfinite(det) || !isfinite(alp)) fl |= GR_ST_NONFINITE;\n"
        "        else if (!(det > 1e-20f) || !(gt[0] > 0.0f) || !(gt[0]*gt[3] - gt[1]*gt[1] > 0.0f) || !(alp > 0.0f))\n"
        "            fl |= GR_ST_RANGE;\n"
        "    }\n"
        "    if (fl != 0u) gr_set_flag(st, fl);\n"
        "}\n"
        "constant int kSymMap[3][3] = {{0, 1, 2}, {1, 3, 4}, {2, 4, 5}};\n"
        "static inline void bssn_eval_gpu(\n"
        "    device const float *u_all, uint N, uint x, uint y, uint z,\n"
        "    constant GrBssnP &p, thread float rhs_out[24],\n"
        "    thread float &H_o, thread float M_o[3], bool do_rhs, bool do_cons,\n"
        "    thread uint &fl) {\n"
        "    const BssnOff o = make_bssn_off(x, y, z, p.nx, p.ny, p.nz, p.bc);\n"
        "    const uint pos = o.z0 + o.y0 + o.x0;\n"
        "    const float i12x = 1.0f / (12.0f * p.dx), i12y = 1.0f / (12.0f * p.dy), i12z = 1.0f / (12.0f * p.dz);\n"
        "    const float i12x2 = 1.0f / (12.0f * p.dx * p.dx), i12y2 = 1.0f / (12.0f * p.dy * p.dy), i12z2 = 1.0f / (12.0f * p.dz * p.dz);\n"
        "    const float i144xy = 1.0f / (144.0f * p.dx * p.dy), i144xz = 1.0f / (144.0f * p.dx * p.dz), i144yz = 1.0f / (144.0f * p.dy * p.dz);\n"
        "    float phi = u_all[pos];\n"
        "    float gt[6], At[6], Gam[3], beta[3], Bv[3];\n"
        "    #pragma unroll\n"
        "    for (uint a = 0u; a < 6u; a++) {\n"
        "        gt[a] = u_all[(1u + a) * N + pos];\n"
        "        At[a] = u_all[(8u + a) * N + pos];\n"
        "    }\n"
        "    float K = u_all[7u * N + pos];\n"
        "    #pragma unroll\n"
        "    for (uint i = 0u; i < 3u; i++) {\n"
        "        Gam[i] = u_all[(14u + i) * N + pos];\n"
        "        beta[i] = u_all[(18u + i) * N + pos];\n"
        "        Bv[i] = u_all[(21u + i) * N + pos];\n"
        "    }\n"
        "    float alpha = u_all[17u * N + pos];\n"
        "    float gi[6], det = 0.0f;\n"
        "    if (!sym3_inv_g(gt, gi, det)) { fl |= (!isfinite(det) ? GR_ST_NONFINITE : GR_ST_RANGE); return; }\n"
        "    if (!isfinite(alpha) || !(alpha > 0.0f)) { fl |= (!isfinite(alpha) ? GR_ST_NONFINITE : GR_ST_RANGE); return; }\n"
        "    float dphi[3] = { bs_d1x(u_all, o, i12x), bs_d1y(u_all, o, i12y), bs_d1z(u_all, o, i12z) };\n"
        "    float d2phi[6] = {\n"
        "        bs_d2x(u_all, o, i12x2), bs_d2xy(u_all, o, i144xy), bs_d2xz(u_all, o, i144xz),\n"
        "        bs_d2y(u_all, o, i12y2), bs_d2yz(u_all, o, i144yz), bs_d2z(u_all, o, i12z2)\n"
        "    };\n"
        "    float dgt[3][6], lap_gt[6];\n"
        "    #pragma unroll\n"
        "    for (uint a = 0u; a < 6u; a++) {\n"
        "        device const float *fg = u_all + (1u + a) * N;\n"
        "        dgt[0][a] = bs_d1x(fg, o, i12x);\n"
        "        dgt[1][a] = bs_d1y(fg, o, i12y);\n"
        "        dgt[2][a] = bs_d1z(fg, o, i12z);\n"
        "        float dxx = bs_d2x(fg, o, i12x2), dyy = bs_d2y(fg, o, i12y2), dzz = bs_d2z(fg, o, i12z2);\n"
        "        float dxy = bs_d2xy(fg, o, i144xy), dxz = bs_d2xz(fg, o, i144xz), dyz = bs_d2yz(fg, o, i144yz);\n"
        "        lap_gt[a] = gi[0]*dxx + gi[3]*dyy + gi[5]*dzz + 2.0f*(gi[1]*dxy + gi[2]*dxz + gi[4]*dyz);\n"
        "    }\n"
        "    float G_low[3][3][3], G_up[3][3][3];\n"
        "    #pragma unroll\n"
        "    for (int k = 0; k < 3; k++) {\n"
        "        #pragma unroll\n"
        "        for (int i = 0; i < 3; i++) {\n"
        "            #pragma unroll\n"
        "            for (int j = 0; j < 3; j++) {\n"
        "                G_low[k][i][j] = 0.5f * (dgt[i][kSymMap[j][k]] + dgt[j][kSymMap[i][k]] - dgt[k][kSymMap[i][j]]);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    #pragma unroll\n"
        "    for (int m = 0; m < 3; m++) {\n"
        "        #pragma unroll\n"
        "        for (int i = 0; i < 3; i++) {\n"
        "            #pragma unroll\n"
        "            for (int j = 0; j < 3; j++) {\n"
        "                G_up[m][i][j] = gi[kSymMap[m][0]]*G_low[0][i][j] + gi[kSymMap[m][1]]*G_low[1][i][j] + gi[kSymMap[m][2]]*G_low[2][i][j];\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float dGam[3][3];\n"
        "    #pragma unroll\n"
        "    for (uint c = 0u; c < 3u; c++) {\n"
        "        device const float *fG = u_all + (14u + c) * N;\n"
        "        dGam[0][c] = bs_d1x(fG, o, i12x); dGam[1][c] = bs_d1y(fG, o, i12y); dGam[2][c] = bs_d1z(fG, o, i12z);\n"
        "    }\n"
        "    float Rt[6];\n"
        "    #pragma unroll\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        #pragma unroll\n"
        "        for (int j = i; j < 3; j++) {\n"
        "            int a = kSymMap[i][j];\n"
        "            float t1 = -0.5f * lap_gt[a], t2 = 0.0f, t3 = 0.0f, t4 = 0.0f;\n"
        "            #pragma unroll\n"
        "            for (int k = 0; k < 3; k++) {\n"
        "                t2 += 0.5f * (gt[kSymMap[k][i]] * dGam[j][k] + gt[kSymMap[k][j]] * dGam[i][k]);\n"
        "                t3 += Gam[k] * 0.5f * (G_low[i][j][k] + G_low[j][i][k]);\n"
        "            }\n"
        "            #pragma unroll\n"
        "            for (int l = 0; l < 3; l++) {\n"
        "                #pragma unroll\n"
        "                for (int m = 0; m < 3; m++) {\n"
        "                    float glm = gi[kSymMap[l][m]], inn = 0.0f;\n"
        "                    #pragma unroll\n"
        "                    for (int k = 0; k < 3; k++)\n"
        "                        inn += G_up[k][l][i]*G_low[j][k][m] + G_up[k][l][j]*G_low[i][k][m] + G_up[k][i][m]*G_low[k][l][j];\n"
        "                    t4 += glm * inn;\n"
        "                }\n"
        "            }\n"
        "            Rt[a] = t1 + t2 + t3 + t4;\n"
        "        }\n"
        "    }\n"
        "    float D2phi[6];\n"
        "    #pragma unroll\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        #pragma unroll\n"
        "        for (int j = i; j < 3; j++) {\n"
        "            int a = kSymMap[i][j];\n"
        "            D2phi[a] = d2phi[a] - (G_up[0][i][j]*dphi[0] + G_up[1][i][j]*dphi[1] + G_up[2][i][j]*dphi[2]);\n"
        "        }\n"
        "    }\n"
        "    float tr_D2p = gi[0]*D2phi[0] + gi[3]*D2phi[3] + gi[5]*D2phi[5] + 2.0f*(gi[1]*D2phi[1] + gi[2]*D2phi[2] + gi[4]*D2phi[4]);\n"
        "    float dp2 = gi[0]*dphi[0]*dphi[0] + gi[3]*dphi[1]*dphi[1] + gi[5]*dphi[2]*dphi[2] +\n"
        "                2.0f*(gi[1]*dphi[0]*dphi[1] + gi[2]*dphi[0]*dphi[2] + gi[4]*dphi[1]*dphi[2]);\n"
        "    float R_phys[6];\n"
        "    #pragma unroll\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        #pragma unroll\n"
        "        for (int j = i; j < 3; j++) {\n"
        "            int a = kSymMap[i][j];\n"
        "            R_phys[a] = Rt[a] - 2.0f*D2phi[a] - 2.0f*gt[a]*tr_D2p + 4.0f*dphi[i]*dphi[j] - 4.0f*gt[a]*dp2;\n"
        "        }\n"
        "    }\n"
        "    float em4phi = exp(-4.0f * phi);\n"
        "    float R_scal = em4phi * (gi[0]*R_phys[0] + gi[3]*R_phys[3] + gi[5]*R_phys[5] + 2.0f*(gi[1]*R_phys[1] + gi[2]*R_phys[2] + gi[4]*R_phys[4]));\n"
        "    float At_mix[3][3], At_up[3][3];\n"
        "    #pragma unroll\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        #pragma unroll\n"
        "        for (int j = 0; j < 3; j++) {\n"
        "            At_mix[i][j] = gi[kSymMap[i][0]]*At[kSymMap[0][j]] + gi[kSymMap[i][1]]*At[kSymMap[1][j]] + gi[kSymMap[i][2]]*At[kSymMap[2][j]];\n"
        "        }\n"
        "    }\n"
        "    float At_sq = 0.0f;\n"
        "    #pragma unroll\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        #pragma unroll\n"
        "        for (int j = 0; j < 3; j++) {\n"
        "            At_up[i][j] = At_mix[i][0]*gi[kSymMap[0][j]] + At_mix[i][1]*gi[kSymMap[1][j]] + At_mix[i][2]*gi[kSymMap[2][j]];\n"
        "            At_sq += At_mix[i][j] * At_mix[j][i];\n"
        "        }\n"
        "    }\n"
        "    device const float *fK = u_all + 7u * N;\n"
        "    float dK[3] = { bs_d1x(fK, o, i12x), bs_d1y(fK, o, i12y), bs_d1z(fK, o, i12z) };\n"
        "    if (do_cons) {\n"
        "        H_o = R_scal + (2.0f / 3.0f) * K * K - At_sq;\n"
        "        float dAt[3][6];\n"
        "        #pragma unroll\n"
        "        for (uint a = 0u; a < 6u; a++) {\n"
        "            device const float *fA = u_all + (8u + a) * N;\n"
        "            dAt[0][a] = bs_d1x(fA, o, i12x); dAt[1][a] = bs_d1y(fA, o, i12y); dAt[2][a] = bs_d1z(fA, o, i12z);\n"
        "        }\n"
        "        #pragma unroll\n"
        "        for (int i = 0; i < 3; i++) {\n"
        "            float divA = 0.0f, pt = 0.0f;\n"
        "            #pragma unroll\n"
        "            for (int j = 0; j < 3; j++) {\n"
        "                pt += At_mix[j][i] * dphi[j];\n"
        "                #pragma unroll\n"
        "                for (int k = 0; k < 3; k++) {\n"
        "                    float cov = dAt[j][kSymMap[i][k]];\n"
        "                    #pragma unroll\n"
        "                    for (int l = 0; l < 3; l++)\n"
        "                        cov -= G_up[l][j][i]*At[kSymMap[l][k]] + G_up[l][j][k]*At[kSymMap[i][l]];\n"
        "                    divA += gi[kSymMap[j][k]] * cov;\n"
        "                }\n"
        "            }\n"
        "            M_o[i] = divA + 6.0f * pt - (2.0f / 3.0f) * dK[i];\n"
        "        }\n"
        "    }\n"
        "    if (!do_rhs) return;\n"
        "    if (p.bc == 1u && (x < 2u || x + 2u >= p.nx || y < 2u || y + 2u >= p.ny || z < 2u || z + 2u >= p.nz)) {\n"
        "        float cx = (float(x) - 0.5f * float(p.nx - 1u)) * p.dx;\n"
        "        float cy = (float(y) - 0.5f * float(p.ny - 1u)) * p.dy;\n"
        "        float cz = (float(z) - 0.5f * float(p.nz - 1u)) * p.dz;\n"
        "        float rad = gr_sqrt_exact(cx*cx + cy*cy + cz*cz);\n"
        "        float inv_r = rad > 1e-6f ? (1.0f / rad) : 0.0f;\n"
        "        float rx = cx * inv_r, ry = cy * inv_r, rz = cz * inv_r;\n"
        "        for (uint f = 0u; f < 24u; f++) {\n"
        "            device const float *fp = u_all + f * N;\n"
        "            float flv = (f == 1u || f == 4u || f == 6u || f == 17u) ? 1.0f : 0.0f;\n"
        "            rhs_out[f] = -(rx*bs_d1x(fp, o, i12x) + ry*bs_d1y(fp, o, i12y) + rz*bs_d1z(fp, o, i12z)) - (fp[pos] - flv)*inv_r;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    device const float *fa = u_all + 17u * N;\n"
        "    float da[3] = { bs_d1x(fa, o, i12x), bs_d1y(fa, o, i12y), bs_d1z(fa, o, i12z) };\n"
        "    float d2a[6] = {\n"
        "        bs_d2x(fa, o, i12x2), bs_d2xy(fa, o, i144xy), bs_d2xz(fa, o, i144xz),\n"
        "        bs_d2y(fa, o, i12y2), bs_d2yz(fa, o, i144yz), bs_d2z(fa, o, i12z2)\n"
        "    };\n"
        "    float dpda = 0.0f;\n"
        "    #pragma unroll\n"
        "    for (int k = 0; k < 3; k++) {\n"
        "        #pragma unroll\n"
        "        for (int l = 0; l < 3; l++) dpda += gi[kSymMap[k][l]] * dphi[k] * da[l];\n"
        "    }\n"
        "    float D2a[6];\n"
        "    #pragma unroll\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        #pragma unroll\n"
        "        for (int j = i; j < 3; j++) {\n"
        "            int a = kSymMap[i][j];\n"
        "            float gt_d = G_up[0][i][j]*da[0] + G_up[1][i][j]*da[1] + G_up[2][i][j]*da[2];\n"
        "            D2a[a] = d2a[a] - gt_d - 2.0f * (dphi[i]*da[j] + dphi[j]*da[i] - gt[a]*dpda);\n"
        "        }\n"
        "    }\n"
        "    float lap_a = em4phi * (gi[0]*D2a[0] + gi[3]*D2a[3] + gi[5]*D2a[5] + 2.0f*(gi[1]*D2a[1] + gi[2]*D2a[2] + gi[4]*D2a[4]));\n"
        "    float db[3][3], d2b[3][6];\n"
        "    #pragma unroll\n"
        "    for (uint c = 0u; c < 3u; c++) {\n"
        "        device const float *fb = u_all + (18u + c) * N;\n"
        "        db[0][c] = bs_d1x(fb, o, i12x); db[1][c] = bs_d1y(fb, o, i12y); db[2][c] = bs_d1z(fb, o, i12z);\n"
        "        d2b[c][0] = bs_d2x(fb, o, i12x2); d2b[c][1] = bs_d2xy(fb, o, i144xy); d2b[c][2] = bs_d2xz(fb, o, i144xz);\n"
        "        d2b[c][3] = bs_d2y(fb, o, i12y2); d2b[c][4] = bs_d2yz(fb, o, i144yz); d2b[c][5] = bs_d2z(fb, o, i12z2);\n"
        "    }\n"
        "    float div_b = db[0][0] + db[1][1] + db[2][2];\n"
        "    rhs_out[0] = -(1.0f / 6.0f) * alpha * K + (beta[0]*dphi[0] + beta[1]*dphi[1] + beta[2]*dphi[2]) + (1.0f / 6.0f) * div_b;\n"
        "    #pragma unroll\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        #pragma unroll\n"
        "        for (int j = i; j < 3; j++) {\n"
        "            int a = kSymMap[i][j];\n"
        "            float adv = beta[0]*dgt[0][a] + beta[1]*dgt[1][a] + beta[2]*dgt[2][a];\n"
        "            float lie = 0.0f;\n"
        "            #pragma unroll\n"
        "            for (int k = 0; k < 3; k++) lie += gt[kSymMap[i][k]]*db[j][k] + gt[kSymMap[j][k]]*db[i][k];\n"
        "            rhs_out[1 + a] = -2.0f * alpha * At[a] + adv + lie - (2.0f / 3.0f) * gt[a] * div_b;\n"
        "        }\n"
        "    }\n"
        "    rhs_out[7] = -lap_a + alpha * (At_sq + (1.0f / 3.0f) * K * K) + (beta[0]*dK[0] + beta[1]*dK[1] + beta[2]*dK[2]);\n"
        "    float M_tf[6];\n"
        "    #pragma unroll\n"
        "    for (int a = 0; a < 6; a++) M_tf[a] = -D2a[a] + alpha * R_phys[a];\n"
        "    float tr_M3 = (gi[0]*M_tf[0] + gi[3]*M_tf[3] + gi[5]*M_tf[5] + 2.0f*(gi[1]*M_tf[1] + gi[2]*M_tf[2] + gi[4]*M_tf[4])) * (1.0f / 3.0f);\n"
        "    #pragma unroll\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        #pragma unroll\n"
        "        for (int j = i; j < 3; j++) {\n"
        "            int a = kSymMap[i][j];\n"
        "            device const float *fA = u_all + uint(8 + a) * N;\n"
        "            float adv = beta[0]*bs_d1x(fA, o, i12x) + beta[1]*bs_d1y(fA, o, i12y) + beta[2]*bs_d1z(fA, o, i12z);\n"
        "            float AA = 0.0f, lie = 0.0f;\n"
        "            #pragma unroll\n"
        "            for (int l = 0; l < 3; l++) {\n"
        "                AA += At[kSymMap[i][l]] * At_mix[l][j];\n"
        "                lie += At[kSymMap[i][l]]*db[j][l] + At[kSymMap[j][l]]*db[i][l];\n"
        "            }\n"
        "            rhs_out[8 + a] = em4phi*(M_tf[a] - tr_M3*gt[a]) + alpha*(K*At[a] - 2.0f*AA) + adv + lie - (2.0f / 3.0f)*At[a]*div_b;\n"
        "        }\n"
        "    }\n"
        "    float d_div_b[3] = { d2b[0][0]+d2b[1][1]+d2b[2][2], d2b[0][1]+d2b[1][3]+d2b[2][4], d2b[0][2]+d2b[1][4]+d2b[2][5] };\n"
        "    #pragma unroll\n"
        "    for (int i = 0; i < 3; i++) {\n"
        "        float t_da = 0.0f, t_G = 0.0f, t_dK = 0.0f, t_dp = 0.0f, t_Gb = 0.0f, t_dv = 0.0f, t_lb = 0.0f;\n"
        "        float t_adv = beta[0]*dGam[0][i] + beta[1]*dGam[1][i] + beta[2]*dGam[2][i];\n"
        "        #pragma unroll\n"
        "        for (int j = 0; j < 3; j++) {\n"
        "            t_da += At_up[i][j] * da[j];\n"
        "            t_dK += gi[kSymMap[i][j]] * dK[j];\n"
        "            t_dp += At_up[i][j] * dphi[j];\n"
        "            t_Gb += Gam[j] * db[j][i];\n"
        "            t_dv += gi[kSymMap[i][j]] * d_div_b[j];\n"
        "            #pragma unroll\n"
        "            for (int k = 0; k < 3; k++) {\n"
        "                t_G += G_up[i][j][k] * At_up[j][k];\n"
        "                t_lb += gi[kSymMap[j][k]] * d2b[i][kSymMap[j][k]];\n"
        "            }\n"
        "        }\n"
        "        rhs_out[14 + i] = -2.0f*t_da + 2.0f*alpha*(t_G - (2.0f/3.0f)*t_dK + 6.0f*t_dp) +\n"
        "                          t_adv - t_Gb + (2.0f/3.0f)*Gam[i]*div_b + (1.0f/3.0f)*t_dv + t_lb;\n"
        "    }\n"
        "    rhs_out[17] = -2.0f * alpha * K + (beta[0]*da[0] + beta[1]*da[1] + beta[2]*da[2]);\n"
        "    #pragma unroll\n"
        "    for (uint i = 0u; i < 3u; i++) {\n"
        "        float adv_b = beta[0]*db[0][i] + beta[1]*db[1][i] + beta[2]*db[2][i];\n"
        "        device const float *fB = u_all + (21u + i) * N;\n"
        "        float adv_B = beta[0]*bs_d1x(fB, o, i12x) + beta[1]*bs_d1y(fB, o, i12y) + beta[2]*bs_d1z(fB, o, i12z);\n"
        "        rhs_out[18u + i] = 0.75f * Bv[i] + adv_b;\n"
        "        rhs_out[21u + i] = rhs_out[14u + i] - p.eta * Bv[i] + adv_B;\n"
        "    }\n"
        "    if (p.ko_sigma > 0.0f) {\n"
        "        float ix = 1.0f / (16.0f * p.dx), iy = 1.0f / (16.0f * p.dy), iz = 1.0f / (16.0f * p.dz);\n"
        "        for (uint f = 0u; f < 24u; f++)\n"
        "            rhs_out[f] += bs_ko(u_all + f * N, o, ix, iy, iz, p.ko_sigma);\n"
        "    }\n"
        "}\n"
        "kernel void gr_bssn_rk4_stage(\n"
        "    device const float *u_base [[buffer(0)]],\n"
        "    device const float *u_in [[buffer(1)]],\n"
        "    device float *u_acc [[buffer(2)]],\n"
        "    device float *u_next [[buffer(3)]],\n"
        "    device GrStat *st [[buffer(4)]],\n"
        "    constant GrBssnP &p [[buffer(5)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x >= p.nx || gid.y >= p.ny || gid.z >= p.nz) return;\n"
        "    if (gr_has_err(st)) return;\n"
        "    uint N = p.nx * p.ny * p.nz;\n"
        "    uint pos = (gid.z * p.ny + gid.y) * p.nx + gid.x;\n"
        "    float rhs[24], H_d = 0.0f, M_d[3] = {0.0f, 0.0f, 0.0f};\n"
        "    uint fl = 0u;\n"
        "    bssn_eval_gpu(u_in, N, gid.x, gid.y, gid.z, p, rhs, H_d, M_d, true, false, fl);\n"
        "    if (fl != 0u) { gr_set_flag(st, fl); return; }\n"
        "    float w_acc = (p.stage == 0u || p.stage == 3u) ? (p.dt / 6.0f) : (p.dt / 3.0f);\n"
        "    float w_stg = (p.stage < 2u) ? (0.5f * p.dt) : p.dt;\n"
        "    float un[24];\n"
        "    for (uint f = 0u; f < 24u; f++) {\n"
        "        if (!isfinite(rhs[f])) fl |= GR_ST_NONFINITE;\n"
        "        float bv = u_base[f * N + pos];\n"
        "        if (p.stage == 0u) {\n"
        "            u_acc[f * N + pos] = fma(w_acc, rhs[f], bv);\n"
        "            un[f] = fma(w_stg, rhs[f], bv);\n"
        "        } else if (p.stage < 3u) {\n"
        "            u_acc[f * N + pos] = fma(w_acc, rhs[f], u_acc[f * N + pos]);\n"
        "            un[f] = fma(w_stg, rhs[f], bv);\n"
        "        } else {\n"
        "            un[f] = fma(w_acc, rhs[f], u_acc[f * N + pos]);\n"
        "        }\n"
        "    }\n"
        "    float gt[6] = {un[1], un[2], un[3], un[4], un[5], un[6]};\n"
        "    float det = sym3_det_g(gt);\n"
        "    if (!isfinite(det)) fl |= GR_ST_NONFINITE;\n"
        "    else if (!(det > 1e-20f) || !(gt[0] > 0.0f) || !(gt[0]*gt[3] - gt[1]*gt[1] > 0.0f)) fl |= GR_ST_RANGE;\n"
        "    else {\n"
        "        float sc = 1.0f / gr_cbrt_pos(det);\n"
        "        for (uint a = 0u; a < 6u; a++) { gt[a] *= sc; un[1u + a] = gt[a]; }\n"
        "        float gi[6], d2 = 0.0f;\n"
        "        if (!sym3_inv_g(gt, gi, d2)) fl |= GR_ST_RANGE;\n"
        "        else {\n"
        "            float tr3 = (gi[0]*un[8] + gi[3]*un[11] + gi[5]*un[13] + 2.0f*(gi[1]*un[9] + gi[2]*un[10] + gi[4]*un[12])) * (1.0f / 3.0f);\n"
        "            for (uint a = 0u; a < 6u; a++) un[8u + a] -= tr3 * gt[a];\n"
        "        }\n"
        "    }\n"
        "    if (!isfinite(un[17])) fl |= GR_ST_NONFINITE;\n"
        "    else if (!(un[17] > 0.0f)) fl |= GR_ST_RANGE;\n"
        "    if (fl != 0u) { gr_set_flag(st, fl); return; }\n"
        "    for (uint f = 0u; f < 24u; f++) u_next[f * N + pos] = un[f];\n"
        "}\n"
        "kernel void gr_bssn_constraints(\n"
        "    device const float *u_state [[buffer(0)]],\n"
        "    device float *cons_out [[buffer(1)]],\n"
        "    device GrStat *st [[buffer(2)]],\n"
        "    constant GrBssnP &p [[buffer(3)]],\n"
        "    uint3 gid [[thread_position_in_grid]]) {\n"
        "    if (gid.x >= p.nx || gid.y >= p.ny || gid.z >= p.nz) return;\n"
        "    if (gr_has_err(st)) return;\n"
        "    uint N = p.nx * p.ny * p.nz;\n"
        "    uint pos = (gid.z * p.ny + gid.y) * p.nx + gid.x;\n"
        "    float rhs_d[24], H = 0.0f, M[3] = {0.0f, 0.0f, 0.0f};\n"
        "    uint fl = 0u;\n"
        "    bssn_eval_gpu(u_state, N, gid.x, gid.y, gid.z, p, rhs_d, H, M, false, true, fl);\n"
        "    if (fl != 0u) { gr_set_flag(st, fl); return; }\n"
        "    if (!isfinite(H) || !isfinite(M[0]) || !isfinite(M[1]) || !isfinite(M[2])) {\n"
        "        gr_set_flag(st, GR_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    cons_out[0u * N + pos] = H;\n"
        "    cons_out[1u * N + pos] = M[0];\n"
        "    cons_out[2u * N + pos] = M[1];\n"
        "    cons_out[3u * N + pos] = M[2];\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 3: Pillar 3 (3.5PN TaylorT4) & Pillar 4 (Matched Filter + Chi^2)
// ---------------------------------------------------------------------------

static NSString *gr_msl_part3(void)
{
    static const char s[] =
        "\n"
        "// --- Pillar 3: 3.5PN TaylorT4 Binary Inspiral Waveform Bank ---\n"
        "struct PnC {\n"
        "    float pref_x, inv_m, a2, a3, a4, a5, a6, a6l, a7;\n"
        "    float amp_scale, h0p, h0c;\n"
        "    float h05p1, h05p3, h05c1, h05c3;\n"
        "    float h1p2, h1p4, h1c2, h1c4;\n"
        "    uint pn_order;\n"
        "};\n"
        "static inline float pn_dxdt_g(float x, thread const PnC &c) {\n"
        "    float v = gr_sqrt_exact(x);\n"
        "    float x2 = x * x, x3 = x2 * x, x5 = x3 * x2;\n"
        "    float poly = 1.0f;\n"
        "    if (c.pn_order >= 2u) poly = fma(c.a2, x, poly);\n"
        "    if (c.pn_order >= 3u) poly = fma(c.a3, x * v, poly);\n"
        "    if (c.pn_order >= 4u) poly = fma(c.a4, x2, poly);\n"
        "    if (c.pn_order >= 5u) poly = fma(c.a5, x2 * v, poly);\n"
        "    if (c.pn_order >= 6u) poly = fma(fma(c.a6l, log(x), c.a6), x3, poly);\n"
        "    if (c.pn_order >= 7u) poly = fma(c.a7, x3 * v, poly);\n"
        "    return c.pref_x * x5 * poly;\n"
        "}\n"
        "kernel void gr_pn_waveform_kernel(\n"
        "    device const float *bin_in [[buffer(0)]],\n"
        "    device float *hp_out [[buffer(1)]],\n"
        "    device float *hc_out [[buffer(2)]],\n"
        "    device float *x_out [[buffer(3)]],\n"
        "    device float *ph_out [[buffer(4)]],\n"
        "    device float *xf_scratch [[buffer(5)]],\n"
        "    device GrStat *st [[buffer(6)]],\n"
        "    constant GrPnP &p [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint b = p.b0 + tgid * 32u + tid;\n"
        "    bool in_rng = (b < p.b1);\n"
        "    bool valid = in_rng;\n"
        "    PnC c;\n"
        "    c.pn_order = p.pn_order;\n"
        "    float x = 0.01f, phi = 0.0f;\n"
        "    if (in_rng) {\n"
        "        uint base = b * 8u;\n"
        "        float m1 = bin_in[base + 0u], m2 = bin_in[base + 1u];\n"
        "        float ch1 = bin_in[base + 2u], ch2 = bin_in[base + 3u];\n"
        "        float dl = bin_in[base + 4u], incl = bin_in[base + 5u];\n"
        "        x = bin_in[base + 6u]; phi = bin_in[base + 7u];\n"
        "        if (!isfinite(m1) || !isfinite(m2) || !isfinite(ch1) || !isfinite(ch2) ||\n"
        "            !isfinite(dl) || !isfinite(incl) || !isfinite(x) || !isfinite(phi)) {\n"
        "            gr_set_flag(st, GR_ST_NONFINITE);\n"
        "            valid = false;\n"
        "        } else if (!(m1 > 0.0f) || !(m2 > 0.0f) || fabs(ch1) > 1.0f || fabs(ch2) > 1.0f ||\n"
        "                   !(dl > 0.0f) || !(x > 0.0f) || !(x < p.x_isco)) {\n"
        "            gr_set_flag(st, GR_ST_RANGE);\n"
        "            valid = false;\n"
        "        } else {\n"
        "            float M = m1 + m2;\n"
        "            float f1 = m1 / M, f2 = m2 / M;\n"
        "            float nu = f1 * f2;\n"
        "            float delta = f1 - f2;\n"
        "            float chi_s = 0.5f * (ch1 + ch2), chi_a = 0.5f * (ch1 - ch2);\n"
        "            float pi2 = GR_PI * GR_PI;\n"
        "            c.pref_x = (64.0f * nu) / (5.0f * M);\n"
        "            c.inv_m = 1.0f / M;\n"
        "            c.a2 = p.pn_order >= 2u ? (-743.0f / 336.0f - 2.75f * nu) : 0.0f;\n"
        "            c.a3 = p.pn_order >= 3u ? (4.0f * GR_PI - (1.0f / 12.0f) * ((113.0f - 76.0f * nu) * chi_s + 113.0f * delta * chi_a)) : 0.0f;\n"
        "            c.a4 = p.pn_order >= 4u ? ((34103.0f / 18144.0f + (13661.0f / 2016.0f) * nu + (59.0f / 18.0f) * nu * nu) +\n"
        "                                       (81.0f / 16.0f) * (f1*f1*ch1*ch1 + f2*f2*ch2*ch2) + (79.0f / 8.0f) * nu * ch1 * ch2) : 0.0f;\n"
        "            c.a5 = p.pn_order >= 5u ? (-GR_PI * (4159.0f / 672.0f + (189.0f / 8.0f) * nu)) : 0.0f;\n"
        "            float a6_0 = 117.7257428744646f + (16.0f / 3.0f) * pi2 - (1712.0f / 105.0f) * GR_EULER_GAMMA - (856.0f / 105.0f) * 2.772588722239781f;\n"
        "            float a6_1 = (-258.1142021237507f + (451.0f / 48.0f) * pi2) * nu + (541.0f / 896.0f) * nu * nu - (5605.0f / 2592.0f) * nu * nu * nu;\n"
        "            c.a6 = p.pn_order >= 6u ? (a6_0 + a6_1) : 0.0f;\n"
        "            c.a6l = p.pn_order >= 6u ? (-856.0f / 105.0f) : 0.0f;\n"
        "            c.a7 = p.pn_order >= 7u ? (GR_PI * (-4415.0f / 4032.0f + (358675.0f / 6048.0f) * nu + (91495.0f / 1512.0f) * nu * nu)) : 0.0f;\n"
        "            float ci = cos(incl), si = sin(incl);\n"
        "            float ci2 = ci * ci, ci4 = ci2 * ci2, si2 = si * si;\n"
        "            c.amp_scale = (4.0f * (m1 * f2)) / dl;\n"
        "            if (!isfinite(M) || !(M > 0.0f) || !isfinite(c.pref_x) || !isfinite(c.inv_m) || !isfinite(c.amp_scale)) {\n"
        "                gr_set_flag(st, GR_ST_NONFINITE);\n"
        "                valid = false;\n"
        "            }\n"
        "            c.h0p = -0.5f * (1.0f + ci2);\n"
        "            c.h0c = -ci;\n"
        "            if (p.pn_order >= 1u) {\n"
        "                c.h05p1 = -(si * delta * 0.125f) * (5.0f + ci2);\n"
        "                c.h05p3 = (si * delta * 0.125f) * 9.0f * (1.0f + ci2);\n"
        "                c.h05c1 = -0.75f * si * ci * delta;\n"
        "                c.h05c3 = 2.25f * si * ci * delta;\n"
        "            } else { c.h05p1 = c.h05p3 = c.h05c1 = c.h05c3 = 0.0f; }\n"
        "            if (p.pn_order >= 2u) {\n"
        "                c.h1p2 = (19.0f + 9.0f * ci2 - 2.0f * ci4 - nu * (19.0f - 11.0f * ci2 - 6.0f * ci4)) / 12.0f;\n"
        "                c.h1p4 = -(4.0f / 3.0f) * si2 * (1.0f + ci2) * (1.0f - 3.0f * nu);\n"
        "                c.h1c2 = ci * (17.0f - 4.0f * ci2 - nu * (13.0f - 12.0f * ci2)) / 6.0f;\n"
        "                c.h1c4 = -(8.0f / 3.0f) * ci * si2 * (1.0f - 3.0f * nu);\n"
        "            } else { c.h1p2 = c.h1p4 = c.h1c2 = c.h1c4 = 0.0f; }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float tile_hp[32][17];\n"
        "    threadgroup float tile_hc[32][17];\n"
        "    threadgroup uint tile_ok[32];\n"
        "    tile_ok[tid] = valid ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint T = p.n_samples;\n"
        "    const float h_sub = p.dt / float(p.n_substeps);\n"
        "    const float hh = 0.5f * h_sub;\n"
        "    const float h6 = h_sub * (1.0f / 6.0f);\n"
        "    const float x_isco = p.x_isco;\n"
        "    bool ended = !valid;\n"
        "    uint hit_isco = 0u;\n"
        "    for (uint t0 = 0u; t0 < T; t0 += 16u) {\n"
        "        uint chunk = (t0 + 16u <= T) ? 16u : (T - t0);\n"
        "        for (uint k = 0u; k < chunk; k++) {\n"
        "            uint t = t0 + k;\n"
        "            float hp = 0.0f, hc = 0.0f;\n"
        "            if (valid) {\n"
        "                if (!ended) {\n"
        "                    float c1 = cos(phi), s1 = sin(phi);\n"
        "                    float c2 = fma(c1, c1, -s1 * s1), s2 = 2.0f * s1 * c1;\n"
        "                    hp = c.h0p * c2; hc = c.h0c * s2;\n"
        "                    if (c.pn_order >= 1u) {\n"
        "                        float v = gr_sqrt_exact(x);\n"
        "                        float c3 = fma(c2, c1, -s2 * s1), s3 = fma(s2, c1, c2 * s1);\n"
        "                        hp = fma(v, fma(c.h05p1, c1, c.h05p3 * c3), hp);\n"
        "                        hc = fma(v, fma(c.h05c1, s1, c.h05c3 * s3), hc);\n"
        "                    }\n"
        "                    if (c.pn_order >= 2u) {\n"
        "                        float c4 = fma(c2, c2, -s2 * s2), s4 = 2.0f * s2 * c2;\n"
        "                        hp = fma(x, fma(c.h1p2, c2, c.h1p4 * c4), hp);\n"
        "                        hc = fma(x, fma(c.h1c2, s2, c.h1c4 * s4), hc);\n"
        "                    }\n"
        "                    float amp = c.amp_scale * x;\n"
        "                    hp *= amp; hc *= amp;\n"
        "                    if (!isfinite(hp) || !isfinite(hc)) { gr_set_flag(st, GR_ST_NONFINITE); ended = true; hp = 0.0f; hc = 0.0f; }\n"
        "                }\n"
        "                if ((p.mask & 1u) != 0u) x_out[b * T + t] = ended ? x_isco : x;\n"
        "                if ((p.mask & 2u) != 0u) ph_out[b * T + t] = phi;\n"
        "                if (!ended && t + 1u < T) {\n"
        "                    for (uint sub = 0u; sub < p.n_substeps; sub++) {\n"
        "                        float kx1 = pn_dxdt_g(x, c);\n"
        "                        float kp1 = c.inv_m * x * gr_sqrt_exact(x);\n"
        "                        if (!isfinite(kx1) || !isfinite(kp1)) { gr_set_flag(st, GR_ST_NONFINITE); ended = true; break; }\n"
        "                        if (!(kx1 > 0.0f)) { ended = true; break; }\n"
        "                        float x2 = fma(hh, kx1, x);\n"
        "                        if (!isfinite(x2)) { gr_set_flag(st, GR_ST_NONFINITE); ended = true; break; }\n"
        "                        if (x2 >= x_isco || !(x2 > 0.0f)) { x = x_isco; ended = true; hit_isco = 1u; break; }\n"
        "                        float kx2 = pn_dxdt_g(x2, c), kp2 = c.inv_m * x2 * gr_sqrt_exact(x2);\n"
        "                        float x3 = fma(hh, kx2, x);\n"
        "                        if (!isfinite(x3)) { gr_set_flag(st, GR_ST_NONFINITE); ended = true; break; }\n"
        "                        if (x3 >= x_isco || !(x3 > 0.0f)) { x = x_isco; ended = true; hit_isco = 1u; break; }\n"
        "                        float kx3 = pn_dxdt_g(x3, c), kp3 = c.inv_m * x3 * gr_sqrt_exact(x3);\n"
        "                        float x4 = fma(h_sub, kx3, x);\n"
        "                        if (!isfinite(x4)) { gr_set_flag(st, GR_ST_NONFINITE); ended = true; break; }\n"
        "                        if (x4 >= x_isco || !(x4 > 0.0f)) { x = x_isco; ended = true; hit_isco = 1u; break; }\n"
        "                        float kx4 = pn_dxdt_g(x4, c), kp4 = c.inv_m * x4 * gr_sqrt_exact(x4);\n"
        "                        x = fma(h6, kx1 + 2.0f * (kx2 + kx3) + kx4, x);\n"
        "                        phi = fma(h6, kp1 + 2.0f * (kp2 + kp3) + kp4, phi);\n"
        "                        if (!isfinite(x) || !isfinite(phi)) { gr_set_flag(st, GR_ST_NONFINITE); ended = true; break; }\n"
        "                        if (x >= x_isco) { x = x_isco; ended = true; hit_isco = 1u; break; }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            tile_hp[tid][k] = hp;\n"
        "            tile_hc[tid][k] = hc;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint col = tid & 15u;\n"
        "        uint r_off = tid >> 4u;\n"
        "        if (col < chunk) {\n"
        "            for (uint r = 0u; r < 16u; r++) {\n"
        "                uint row = r * 2u + r_off;\n"
        "                if (tile_ok[row] != 0u) {\n"
        "                    uint dst = (p.b0 + tgid * 32u + row) * T + t0 + col;\n"
        "                    hp_out[dst] = tile_hp[row][col];\n"
        "                    hc_out[dst] = tile_hc[row][col];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (valid && p.want_stats != 0u) {\n"
        "        xf_scratch[b - p.b0] = x;\n"
        "        if (hit_isco != 0u) atomic_fetch_add_explicit(&st->counts[2], 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// --- Pillar 4: Batched LIGO/Virgo Matched-Filter SNR & Allen Chi^2 ---\n"
        "static inline float2 cmul_g(float2 a, float2 b) {\n"
        "    return float2(fma(a.x, b.x, -a.y * b.y), fma(a.x, b.y, a.y * b.x));\n"
        "}\n"
        "kernel void gr_mf_validate_shared(\n"
        "    device const float *strain [[buffer(0)]],\n"
        "    device const float *psd [[buffer(1)]],\n"
        "    device GrStat *st [[buffer(2)]],\n"
        "    constant GrMfP &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint stride_c = (p.n_fft >> 1u) + 1u;\n"
        "    uint fl = 0u;\n"
        "    for (uint m = gid; m < stride_c; m += gsz) {\n"
        "        float sr = strain[2u * m], si = strain[2u * m + 1u], sn = psd[m];\n"
        "        if (!isfinite(sr) || !isfinite(si) || !isfinite(sn)) fl |= GR_ST_NONFINITE;\n"
        "        else if (m >= p.k_min && m <= p.k_max && !(sn > 0.0f)) fl |= GR_ST_RANGE;\n"
        "    }\n"
        "    if (fl != 0u) gr_set_flag(st, fl);\n"
        "}\n"
        "static inline void tg_ifft_r48(threadgroup float2 *sbuf, device const float2 *tw,\n"
        "                               uint M, uint lg, uint tid) {\n"
        "    // Register-resident radix-8 for stages len = 2, 4, 8 (zero barriers, zero tw reads)\n"
        "    if (lg >= 3u) {\n"
        "        const float c8 = 0.7071067811865475244f;\n"
        "        uint ng8 = M >> 3u;\n"
        "        for (uint g = tid; g < ng8; g += 256u) {\n"
        "            uint b = g << 3u;\n"
        "            float2 x0 = sbuf[b+0u], x1 = sbuf[b+1u], x2 = sbuf[b+2u], x3 = sbuf[b+3u];\n"
        "            float2 x4 = sbuf[b+4u], x5 = sbuf[b+5u], x6 = sbuf[b+6u], x7 = sbuf[b+7u];\n"
        "            // 4-pt IFFT on (x0..x3) and (x4..x7)\n"
        "            float2 a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;\n"
        "            float2 y0 = a0 + a2, y2 = a0 - a2;\n"
        "            float2 a3i = float2(-a3.y, a3.x);\n"
        "            float2 y1 = a1 + a3i, y3 = a1 - a3i;\n"
        "            float2 b0 = x4 + x5, b1 = x4 - x5, b2 = x6 + x7, b3 = x6 - x7;\n"
        "            float2 y4 = b0 + b2, y6 = b0 - b2;\n"
        "            float2 b3i = float2(-b3.y, b3.x);\n"
        "            float2 y5 = b1 + b3i, y7 = b1 - b3i;\n"
        "            // Stage len = 8 (+2*pi*i*k/8)\n"
        "            float2 v5 = float2(c8 * (y5.x - y5.y), c8 * (y5.x + y5.y));\n"
        "            float2 v6 = float2(-y6.y, y6.x);\n"
        "            float2 v7 = float2(c8 * (-y7.x - y7.y), c8 * (y7.x - y7.y));\n"
        "            sbuf[b+0u] = y0 + y4; sbuf[b+4u] = y0 - y4;\n"
        "            sbuf[b+1u] = y1 + v5; sbuf[b+5u] = y1 - v5;\n"
        "            sbuf[b+2u] = y2 + v6; sbuf[b+6u] = y2 - v6;\n"
        "            sbuf[b+3u] = y3 + v7; sbuf[b+7u] = y3 - v7;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint hl = (lg >= 3u) ? 8u : 1u;\n"
        "    uint rem = (lg >= 3u) ? (lg - 3u) : lg;\n"
        "    if ((rem & 1u) != 0u) {\n"
        "        uint len = hl << 1u;\n"
        "        uint mask = hl - 1u;\n"
        "        uint sh_hl = ctz(hl);\n"
        "        uint half_m = M >> 1u;\n"
        "        for (uint b = tid; b < half_m; b += 256u) {\n"
        "            uint k = b & mask;\n"
        "            uint i0 = (b >> sh_hl) * len + k;\n"
        "            uint i1 = i0 + hl;\n"
        "            float2 u = sbuf[i0];\n"
        "            float2 v = cmul_g(sbuf[i1], tw[hl + k]);\n"
        "            sbuf[i0] = u + v; sbuf[i1] = u - v;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        hl <<= 1u;\n"
        "    }\n"
        "    // Fused radix-4 stages (2x fewer barriers and 2x less TG-SRAM traffic)\n"
        "    uint q_m = M >> 2u;\n"
        "    for (; hl < M; hl <<= 2u) {\n"
        "        uint hl2 = hl << 1u;\n"
        "        uint hl3 = hl + hl2;\n"
        "        uint len4 = hl << 2u;\n"
        "        uint mask = hl - 1u;\n"
        "        uint sh_hl = ctz(hl);\n"
        "        for (uint b = tid; b < q_m; b += 256u) {\n"
        "            uint k = b & mask;\n"
        "            uint g = (b >> sh_hl) * len4 + k;\n"
        "            float2 x0 = sbuf[g], x1 = sbuf[g + hl], x2 = sbuf[g + hl2], x3 = sbuf[g + hl3];\n"
        "            float2 w1 = tw[hl + k];\n"
        "            float2 wx1 = cmul_g(x1, w1), wx3 = cmul_g(x3, w1);\n"
        "            float2 t0 = x0 + wx1, t1 = x0 - wx1;\n"
        "            float2 t2 = x2 + wx3, t3 = x2 - wx3;\n"
        "            float2 w2 = tw[hl2 + k];\n"
        "            float2 v2 = cmul_g(t2, w2);\n"
        "            float2 u3 = cmul_g(t3, w2);\n"
        "            float2 v3 = float2(-u3.y, u3.x);\n"
        "            sbuf[g]       = t0 + v2;\n"
        "            sbuf[g + hl2] = t0 - v2;\n"
        "            sbuf[g + hl]  = t1 + v3;\n"
        "            sbuf[g + hl3] = t1 - v3;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "static inline void tg_ifft_unnorm(threadgroup float2 *sbuf, device const float2 *tw,\n"
        "                                  uint M, uint lg, uint tid) {\n"
        "    uint sh = 32u - lg;\n"
        "    for (uint i = tid; i < M; i += 256u) {\n"
        "        uint j = reverse_bits(i) >> sh;\n"
        "        if (i < j) { float2 tmp = sbuf[i]; sbuf[i] = sbuf[j]; sbuf[j] = tmp; }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_ifft_r48(sbuf, tw, M, lg, tid);\n"
        "}\n"
        "kernel void gr_mf_small_kernel(\n"
        "    device const float *strain [[buffer(0)]],\n"
        "    device const float *h_bank [[buffer(1)]],\n"
        "    device const float *psd [[buffer(2)]],\n"
        "    device const float2 *tw [[buffer(3)]],\n"
        "    device float *trig_out [[buffer(4)]],\n"
        "    device uint *pidx_out [[buffer(5)]],\n"
        "    device float *ts_out [[buffer(6)]],\n"
        "    device GrStat *st [[buffer(7)]],\n"
        "    constant GrMfP &p [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const uint k = p.k0 + tgid;\n"
        "    if (k >= p.k1) return;\n"
        "    const uint nfft = p.n_fft;\n"
        "    const uint half_n = nfft >> 1u;\n"
        "    const uint stride_c = half_n + 1u;\n"
        "    const uint lg = ctz(half_n);\n"
        "    const uint sh = 32u - lg;\n"
        "    const uint sg = tid >> 5u, ln = tid & 31u;\n"
        "    device const float *hk = h_bank + k * (2u * stride_c);\n"
        "    threadgroup float2 sbuf[2048];\n"
        "    threadgroup float sg_f[8];\n"
        "    threadgroup uint sg_u[8];\n"
        "    threadgroup float2 sg_z[8];\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Single-pass DRAM read: validate hk, compute wm & unscaled qv into registers\n"
        "    const float four_df = 4.0f * p.df;\n"
        "    const uint elems = (half_n + 255u) >> 8u;\n"
        "    float2 reg_q[8];\n"
        "    float reg_w[8];\n"
        "    uint lbad = 0u;\n"
        "    float s_sq = 0.0f;\n"
        "    for (uint e = 0u; e < elems; e++) {\n"
        "        uint m = tid + e * 256u;\n"
        "        float2 qv = float2(0.0f, 0.0f);\n"
        "        float wm = 0.0f;\n"
        "        if (m < half_n) {\n"
        "            float hr = hk[2u * m], hi = hk[2u * m + 1u];\n"
        "            if (!isfinite(hr) || !isfinite(hi)) {\n"
        "                lbad = 1u;\n"
        "            } else if (m >= p.k_min && m <= p.k_max) {\n"
        "                float sn = psd[m];\n"
        "                if (sn > 0.0f) {\n"
        "                    float sr = strain[2u * m], si = strain[2u * m + 1u];\n"
        "                    wm = (four_df * fma(hr, hr, hi * hi)) / sn;\n"
        "                    s_sq += wm;\n"
        "                    qv = float2(fma(sr, hr, si * hi) / sn, fma(si, hr, -sr * hi) / sn);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        reg_q[e] = qv;\n"
        "        reg_w[e] = wm;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (!isfinite(hk[2u * half_n]) || !isfinite(hk[2u * half_n + 1u])) lbad = 1u;\n"
        "    }\n"
        "    if (lbad != 0u) { gr_set_flag(st, GR_ST_NONFINITE); atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed); }\n"
        "    if (gr_has_err(st)) atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "    float sg_sum = simd_sum(s_sq);\n"
        "    if (ln == 0u) sg_f[sg] = sg_sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) return;\n"
        "    float sig_sq = (sg_f[0]+sg_f[1]) + (sg_f[2]+sg_f[3]) + (sg_f[4]+sg_f[5]) + (sg_f[6]+sg_f[7]);\n"
        "    if (!isfinite(sig_sq) || !(sig_sq > 0.0f)) {\n"
        "        if (tid == 0u) gr_set_flag(st, !isfinite(sig_sq) ? GR_ST_NONFINITE : GR_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    float sigma = gr_sqrt_exact(sig_sq);\n"
        "    float scale = four_df / sigma;\n"
        "    // Scale reg_q & write bit-reversed directly into sbuf for even half-IFFT\n"
        "    for (uint e = 0u; e < elems; e++) {\n"
        "        uint m = tid + e * 256u;\n"
        "        float2 qv = reg_q[e] * scale;\n"
        "        reg_q[e] = qv;\n"
        "        if (m < half_n) sbuf[reverse_bits(m) >> sh] = qv;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_ifft_r48(sbuf, tw, half_n, lg, tid);\n"
        "    float b_sq = -1.0f, b_re = 0.0f, b_im = 0.0f;\n"
        "    uint b_j = 0u, bad_out = 0u;\n"
        "    device float *ts_row = ((p.mask & 1u) != 0u) ? (ts_out + k * (2u * nfft)) : nullptr;\n"
        "    for (uint r = tid; r < half_n; r += 256u) {\n"
        "        float2 z = sbuf[r];\n"
        "        if (!isfinite(z.x) || !isfinite(z.y)) bad_out = 1u;\n"
        "        if (ts_row != nullptr) { ts_row[4u * r + 0u] = z.x; ts_row[4u * r + 1u] = z.y; }\n"
        "        float sq = fma(z.x, z.x, z.y * z.y);\n"
        "        if (sq > b_sq || (sq == b_sq && (2u * r) < b_j)) { b_sq = sq; b_j = 2u * r; b_re = z.x; b_im = z.y; }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Odd half-IFFT: write bit-reversed directly into sbuf\n"
        "    for (uint e = 0u; e < elems; e++) {\n"
        "        uint m = tid + e * 256u;\n"
        "        if (m < half_n) sbuf[reverse_bits(m) >> sh] = cmul_g(reg_q[e], tw[half_n + m]);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_ifft_r48(sbuf, tw, half_n, lg, tid);\n"
        "    for (uint r = tid; r < half_n; r += 256u) {\n"
        "        float2 z = sbuf[r];\n"
        "        if (!isfinite(z.x) || !isfinite(z.y)) bad_out = 1u;\n"
        "        if (ts_row != nullptr) { ts_row[4u * r + 2u] = z.x; ts_row[4u * r + 3u] = z.y; }\n"
        "        float sq = fma(z.x, z.x, z.y * z.y);\n"
        "        if (sq > b_sq || (sq == b_sq && (2u * r + 1u) < b_j)) { b_sq = sq; b_j = 2u * r + 1u; b_re = z.x; b_im = z.y; }\n"
        "    }\n"
        "    if (bad_out != 0u) { gr_set_flag(st, GR_ST_NONFINITE); atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed); }\n"
        "    // Simdgroup peak reduction (1 barrier instead of 8)\n"
        "    float smax = simd_max(b_sq);\n"
        "    uint win_j = simd_min((b_sq == smax) ? b_j : 0xFFFFFFFFu);\n"
        "    if (b_sq == smax && b_j == win_j) {\n"
        "        sg_f[sg] = b_sq; sg_u[sg] = b_j; sg_z[sg] = float2(b_re, b_im);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) return;\n"
        "    float best_sq = sg_f[0]; uint best_j = sg_u[0]; float2 best_z = sg_z[0];\n"
        "    for (uint s = 1u; s < 8u; s++) {\n"
        "        if (sg_f[s] > best_sq || (sg_f[s] == best_sq && sg_u[s] < best_j)) {\n"
        "            best_sq = sg_f[s]; best_j = sg_u[s]; best_z = sg_z[s];\n"
        "        }\n"
        "    }\n"
        "    // Zero-DRAM, zero-sin/cos, simd_sum Allen chi^2_r at peak sample best_j\n"
        "    float chisq_r = 0.0f;\n"
        "    if (p.n_chisq_bins >= 2u) {\n"
        "        for (uint e = 0u; e < elems; e++) {\n"
        "            uint m = tid + e * 256u;\n"
        "            if (m < half_n) sbuf[m] = float2(reg_w[e], 0.0f);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint chunk = (half_n >= 256u) ? (half_n >> 8u) : 1u;\n"
        "        uint m0 = tid * chunk;\n"
        "        float lw[8];\n"
        "        float csum = 0.0f;\n"
        "        if (m0 < half_n) {\n"
        "            for (uint e = 0u; e < chunk; e++) { float w = sbuf[m0 + e].x; lw[e] = w; csum += w; }\n"
        "        }\n"
        "        float sg_tot = simd_sum(csum);\n"
        "        float ln_pre = simd_prefix_exclusive_sum(csum);\n"
        "        if (ln == 0u) sg_f[sg] = sg_tot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float cum = ln_pre;\n"
        "        for (uint s = 0u; s < sg; s++) cum += sg_f[s];\n"
        "        for (uint e = 0u; e < elems; e++) {\n"
        "            uint m = tid + e * 256u;\n"
        "            if (m < half_n) sbuf[m] = reg_q[e];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        const uint p_bins = p.n_chisq_bins;\n"
        "        const uint nmask = nfft - 1u;\n"
        "        float2 lz[8];\n"
        "        uint lbi[8];\n"
        "        uint my_lo = p_bins, my_hi = 0u;\n"
        "        if (m0 < half_n) {\n"
        "            for (uint e = 0u; e < chunk; e++) {\n"
        "                uint m = m0 + e;\n"
        "                if (m >= p.k_min && m <= p.k_max) {\n"
        "                    float wm = lw[e];\n"
        "                    float frac = (cum + 0.5f * wm) / sig_sq;\n"
        "                    cum += wm;\n"
        "                    float bf = floor(frac * float(p_bins));\n"
        "                    uint bi = (bf <= 0.0f) ? 0u : ((bf >= float(p_bins)) ? (p_bins - 1u) : uint(bf));\n"
        "                    lbi[e] = bi;\n"
        "                    if (bi < my_lo) my_lo = bi;\n"
        "                    if (bi > my_hi) my_hi = bi;\n"
        "                    uint rot = (m * best_j) & nmask;\n"
        "                    float2 tw_r = (rot < half_n) ? tw[half_n + rot] : -tw[half_n + (rot - half_n)];\n"
        "                    lz[e] = cmul_g(sbuf[m], tw_r);\n"
        "                    lw[e] = wm / sig_sq;\n"
        "                } else {\n"
        "                    lbi[e] = p_bins; lz[e] = float2(0.0f, 0.0f); lw[e] = 0.0f;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < 1024u; idx += 256u) sbuf[idx] = float2(0.0f, 0.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sg_lo = simd_min(my_lo), sg_hi = simd_max(my_hi);\n"
        "        if (sg_lo < p_bins) {\n"
        "            for (uint b = sg_lo; b <= sg_hi; b++) {\n"
        "                float azr = 0.0f, azi = 0.0f, aw = 0.0f;\n"
        "                if (m0 < half_n) {\n"
        "                    for (uint e = 0u; e < chunk; e++) {\n"
        "                        if (lbi[e] == b) { azr += lz[e].x; azi += lz[e].y; aw += lw[e]; }\n"
        "                    }\n"
        "                }\n"
        "                float szr = simd_sum(azr), szi = simd_sum(azi), sw = simd_sum(aw);\n"
        "                if (ln == 0u) {\n"
        "                    sbuf[sg * 128u + b] = float2(szr, szi);\n"
        "                    sbuf[sg * 128u + 64u + b].x = sw;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float chi2 = 0.0f;\n"
        "            for (uint b = 0u; b < p_bins; b++) {\n"
        "                float2 zb = float2(0.0f, 0.0f); float bw = 0.0f;\n"
        "                for (uint s = 0u; s < 8u; s++) { zb += sbuf[s * 128u + b]; bw += sbuf[s * 128u + 64u + b].x; }\n"
        "                if (bw > 1e-12f) {\n"
        "                    float dr = zb.x - bw * best_z.x, di = zb.y - bw * best_z.y;\n"
        "                    chi2 += fma(dr, dr, di * di) / bw;\n"
        "                }\n"
        "            }\n"
        "            chisq_r = chi2 / float(2u * p_bins - 2u);\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float pk_snr = gr_sqrt_exact(best_sq > 0.0f ? best_sq : 0.0f);\n"
        "        float pk_ph = atan2(best_z.y, best_z.x);\n"
        "        if (!isfinite(sigma) || !isfinite(pk_snr) || !isfinite(pk_ph) || !isfinite(chisq_r)) {\n"
        "            gr_set_flag(st, GR_ST_NONFINITE);\n"
        "            return;\n"
        "        }\n"
        "        trig_out[4u * k + 0u] = sigma;\n"
        "        trig_out[4u * k + 1u] = pk_snr;\n"
        "        trig_out[4u * k + 2u] = pk_ph;\n"
        "        trig_out[4u * k + 3u] = chisq_r;\n"
        "        pidx_out[k] = best_j;\n"
        "    }\n"
        "}\n"
        "kernel void gr_mf_8k_kernel(\n"
        "    device const float *strain [[buffer(0)]],\n"
        "    device const float *h_bank [[buffer(1)]],\n"
        "    device const float *psd [[buffer(2)]],\n"
        "    device const float2 *tw [[buffer(3)]],\n"
        "    device float *trig_out [[buffer(4)]],\n"
        "    device uint *pidx_out [[buffer(5)]],\n"
        "    device float *ts_out [[buffer(6)]],\n"
        "    device GrStat *st [[buffer(7)]],\n"
        "    constant GrMfP &p [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_position_in_threadgroup]]) {\n"
        "    // N = 8192 via 4-way quarter-size (2048-pt) register radix-8 + fused radix-4 TG-SRAM IFFTs\n"
        "    const uint k = p.k0 + tgid;\n"
        "    if (k >= p.k1) return;\n"
        "    const uint nfft = 8192u, half_n = 4096u, qn = 2048u, stride_c = 4097u;\n"
        "    const uint sg = tid >> 5u, ln = tid & 31u;\n"
        "    device const float *hk = h_bank + k * (2u * stride_c);\n"
        "    threadgroup float2 sbuf[2048];\n"
        "    threadgroup float sg_f[8];\n"
        "    threadgroup uint sg_u[8];\n"
        "    threadgroup float2 sg_z[8];\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Single-pass DRAM read for all 4097 bins (8 pairs per thread)\n"
        "    const float four_df = 4.0f * p.df;\n"
        "    float2 qa[8], qb[8];\n"
        "    float wa[8], wb[8];\n"
        "    uint lbad = 0u;\n"
        "    float s_sq = 0.0f;\n"
        "    for (uint e = 0u; e < 8u; e++) {\n"
        "        uint m0 = tid + e * 256u, m1 = m0 + qn;\n"
        "        float hr0 = hk[2u*m0], hi0 = hk[2u*m0+1u];\n"
        "        float hr1 = hk[2u*m1], hi1 = hk[2u*m1+1u];\n"
        "        float2 v0 = float2(0.0f, 0.0f), v1 = float2(0.0f, 0.0f);\n"
        "        float w0 = 0.0f, w1 = 0.0f;\n"
        "        if (!isfinite(hr0) || !isfinite(hi0) || !isfinite(hr1) || !isfinite(hi1)) {\n"
        "            lbad = 1u;\n"
        "        } else {\n"
        "            if (m0 >= p.k_min && m0 <= p.k_max) {\n"
        "                float sn = psd[m0];\n"
        "                if (sn > 0.0f) {\n"
        "                    float sr = strain[2u*m0], si = strain[2u*m0+1u];\n"
        "                    w0 = (four_df * fma(hr0, hr0, hi0 * hi0)) / sn;\n"
        "                    s_sq += w0;\n"
        "                    v0 = float2(fma(sr, hr0, si * hi0) / sn, fma(si, hr0, -sr * hi0) / sn);\n"
        "                }\n"
        "            }\n"
        "            if (m1 >= p.k_min && m1 <= p.k_max) {\n"
        "                float sn = psd[m1];\n"
        "                if (sn > 0.0f) {\n"
        "                    float sr = strain[2u*m1], si = strain[2u*m1+1u];\n"
        "                    w1 = (four_df * fma(hr1, hr1, hi1 * hi1)) / sn;\n"
        "                    s_sq += w1;\n"
        "                    v1 = float2(fma(sr, hr1, si * hi1) / sn, fma(si, hr1, -sr * hi1) / sn);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        qa[e] = v0; qb[e] = v1; wa[e] = w0; wb[e] = w1;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (!isfinite(hk[2u * half_n]) || !isfinite(hk[2u * half_n + 1u])) lbad = 1u;\n"
        "    }\n"
        "    if (lbad != 0u) { gr_set_flag(st, GR_ST_NONFINITE); atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed); }\n"
        "    if (gr_has_err(st)) atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "    float sg_sum = simd_sum(s_sq);\n"
        "    if (ln == 0u) sg_f[sg] = sg_sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) return;\n"
        "    float sig_sq = (sg_f[0]+sg_f[1]) + (sg_f[2]+sg_f[3]) + (sg_f[4]+sg_f[5]) + (sg_f[6]+sg_f[7]);\n"
        "    if (!isfinite(sig_sq) || !(sig_sq > 0.0f)) {\n"
        "        if (tid == 0u) gr_set_flag(st, !isfinite(sig_sq) ? GR_ST_NONFINITE : GR_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    float sigma = gr_sqrt_exact(sig_sq), scale = four_df / sigma;\n"
        "    for (uint e = 0u; e < 8u; e++) { qa[e] *= scale; qb[e] *= scale; }\n"
        "    float b_sq = -1.0f, b_re = 0.0f, b_im = 0.0f;\n"
        "    uint b_j = 0u, bad_out = 0u;\n"
        "    device float *ts_row = ((p.mask & 1u) != 0u) ? (ts_out + k * (2u * nfft)) : nullptr;\n"
        "    for (uint q = 0u; q < 4u; q++) {\n"
        "        for (uint e = 0u; e < 8u; e++) {\n"
        "            uint m0 = tid + e * 256u;\n"
        "            float2 v0 = qa[e], v1 = qb[e], comb;\n"
        "            if (q == 0u) comb = v0 + v1;\n"
        "            else if (q == 1u) comb = float2(v0.x - v1.y, v0.y + v1.x);\n"
        "            else if (q == 2u) comb = v0 - v1;\n"
        "            else comb = float2(v0.x + v1.y, v0.y - v1.x);\n"
        "            if (q != 0u) {\n"
        "                float2 tw_q = tw[4096u + q * m0];\n"
        "                if (q * m0 >= 4096u) tw_q = -tw[4096u + (q * m0 - 4096u)];\n"
        "                comb = cmul_g(comb, tw_q);\n"
        "            }\n"
        "            sbuf[reverse_bits(m0) >> 21u] = comb;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_ifft_r48(sbuf, tw, qn, 11u, tid);\n"
        "        for (uint r = tid; r < qn; r += 256u) {\n"
        "            float2 z = sbuf[r];\n"
        "            if (!isfinite(z.x) || !isfinite(z.y)) bad_out = 1u;\n"
        "            uint j = 4u * r + q;\n"
        "            if (ts_row != nullptr) { ts_row[2u * j] = z.x; ts_row[2u * j + 1u] = z.y; }\n"
        "            float sq = fma(z.x, z.x, z.y * z.y);\n"
        "            if (sq > b_sq || (sq == b_sq && j < b_j)) { b_sq = sq; b_j = j; b_re = z.x; b_im = z.y; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (bad_out != 0u) { gr_set_flag(st, GR_ST_NONFINITE); atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed); }\n"
        "    float smax = simd_max(b_sq);\n"
        "    uint win_j = simd_min((b_sq == smax) ? b_j : 0xFFFFFFFFu);\n"
        "    if (b_sq == smax && b_j == win_j) {\n"
        "        sg_f[sg] = b_sq; sg_u[sg] = b_j; sg_z[sg] = float2(b_re, b_im);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) return;\n"
        "    float best_sq = sg_f[0]; uint best_j = sg_u[0]; float2 best_z = sg_z[0];\n"
        "    for (uint s = 1u; s < 8u; s++) {\n"
        "        if (sg_f[s] > best_sq || (sg_f[s] == best_sq && sg_u[s] < best_j)) {\n"
        "            best_sq = sg_f[s]; best_j = sg_u[s]; best_z = sg_z[s];\n"
        "        }\n"
        "    }\n"
        "    float chisq_r = 0.0f;\n"
        "    if (p.n_chisq_bins >= 2u) {\n"
        "        // Zero-DRAM, zero-sin/cos Allen chi^2_r using cached wa/wb & qa/qb via sbuf (2 halves of 2048)\n"
        "        for (uint e = 0u; e < 8u; e++) { uint m0 = tid + e * 256u; sbuf[m0] = float2(wa[e], wb[e]); }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float lw[16];\n"
        "        float csum = 0.0f;\n"
        "        uint m0 = tid * 16u;\n"
        "        if (tid < 128u) {\n"
        "            for (uint e = 0u; e < 16u; e++) { float w = sbuf[m0 + e].x; lw[e] = w; csum += w; }\n"
        "        } else {\n"
        "            uint base = (tid - 128u) * 16u;\n"
        "            for (uint e = 0u; e < 16u; e++) { float w = sbuf[base + e].y; lw[e] = w; csum += w; }\n"
        "        }\n"
        "        float sg_tot = simd_sum(csum);\n"
        "        float ln_pre = simd_prefix_exclusive_sum(csum);\n"
        "        if (ln == 0u) sg_f[sg] = sg_tot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float cum = ln_pre;\n"
        "        for (uint s = 0u; s < sg; s++) cum += sg_f[s];\n"
        "        // Gather contiguous lq[16] in two zero-DRAM passes over sbuf\n"
        "        float2 lq[16];\n"
        "        for (uint e = 0u; e < 8u; e++) sbuf[tid + e * 256u] = qa[e];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < 128u) { for (uint e = 0u; e < 16u; e++) lq[e] = sbuf[m0 + e]; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint e = 0u; e < 8u; e++) sbuf[tid + e * 256u] = qb[e];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid >= 128u) { uint base = (tid - 128u) * 16u; for (uint e = 0u; e < 16u; e++) lq[e] = sbuf[base + e]; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        const uint p_bins = p.n_chisq_bins;\n"
        "        uint lbi[16];\n"
        "        uint my_lo = p_bins, my_hi = 0u;\n"
        "        for (uint e = 0u; e < 16u; e++) {\n"
        "            uint m = m0 + e;\n"
        "            if (m >= p.k_min && m <= p.k_max) {\n"
        "                float wm = lw[e];\n"
        "                float frac = (cum + 0.5f * wm) / sig_sq;\n"
        "                cum += wm;\n"
        "                float bf = floor(frac * float(p_bins));\n"
        "                uint bi = (bf <= 0.0f) ? 0u : ((bf >= float(p_bins)) ? (p_bins - 1u) : uint(bf));\n"
        "                lbi[e] = bi;\n"
        "                if (bi < my_lo) my_lo = bi;\n"
        "                if (bi > my_hi) my_hi = bi;\n"
        "                uint rot = (m * best_j) & 8191u;\n"
        "                float2 tw_r = (rot < 4096u) ? tw[4096u + rot] : -tw[4096u + (rot - 4096u)];\n"
        "                lq[e] = cmul_g(lq[e], tw_r);\n"
        "                lw[e] = wm / sig_sq;\n"
        "            } else {\n"
        "                lbi[e] = p_bins; lq[e] = float2(0.0f, 0.0f); lw[e] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        for (uint idx = tid; idx < 1024u; idx += 256u) sbuf[idx] = float2(0.0f, 0.0f);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint sg_lo = simd_min(my_lo), sg_hi = simd_max(my_hi);\n"
        "        if (sg_lo < p_bins) {\n"
        "            for (uint b = sg_lo; b <= sg_hi; b++) {\n"
        "                float azr = 0.0f, azi = 0.0f, aw = 0.0f;\n"
        "                for (uint e = 0u; e < 16u; e++) {\n"
        "                    if (lbi[e] == b) { azr += lq[e].x; azi += lq[e].y; aw += lw[e]; }\n"
        "                }\n"
        "                float szr = simd_sum(azr), szi = simd_sum(azi), sw = simd_sum(aw);\n"
        "                if (ln == 0u) {\n"
        "                    sbuf[sg * 128u + b] = float2(szr, szi);\n"
        "                    sbuf[sg * 128u + 64u + b].x = sw;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float chi2 = 0.0f;\n"
        "            for (uint b = 0u; b < p_bins; b++) {\n"
        "                float2 zb = float2(0.0f, 0.0f); float bw = 0.0f;\n"
        "                for (uint s = 0u; s < 8u; s++) { zb += sbuf[s * 128u + b]; bw += sbuf[s * 128u + 64u + b].x; }\n"
        "                if (bw > 1e-12f) {\n"
        "                    float dr = zb.x - bw * best_z.x, di = zb.y - bw * best_z.y;\n"
        "                    chi2 += fma(dr, dr, di * di) / bw;\n"
        "                }\n"
        "            }\n"
        "            chisq_r = chi2 / float(2u * p_bins - 2u);\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float pk_snr = gr_sqrt_exact(best_sq > 0.0f ? best_sq : 0.0f);\n"
        "        float pk_ph = atan2(best_z.y, best_z.x);\n"
        "        if (!isfinite(sigma) || !isfinite(pk_snr) || !isfinite(pk_ph) || !isfinite(chisq_r)) {\n"
        "            gr_set_flag(st, GR_ST_NONFINITE);\n"
        "            return;\n"
        "        }\n"
        "        trig_out[4u * k + 0u] = sigma;\n"
        "        trig_out[4u * k + 1u] = pk_snr;\n"
        "        trig_out[4u * k + 2u] = pk_ph;\n"
        "        trig_out[4u * k + 3u] = chisq_r;\n"
        "        pidx_out[k] = best_j;\n"
        "    }\n"
        "}\n"
        "// Large FFT (N = 16384, 32768, 65536) Bailey 4-Step kernels (R = 256, C = half/256 <= 128)\n"
        "kernel void gr_mf_large_prep(\n"
        "    device const float *strain [[buffer(0)]],\n"
        "    device const float *h_bank [[buffer(1)]],\n"
        "    device const float *psd [[buffer(2)]],\n"
        "    device float2 *q_evod [[buffer(3)]],\n"
        "    device float *sigma_buf [[buffer(4)]],\n"
        "    device GrStat *st [[buffer(5)]],\n"
        "    constant GrMfP &p [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint k = p.k0 + tgid;\n"
        "    if (k >= p.k1) return;\n"
        "    uint nfft = p.n_fft, half_n = nfft >> 1u, stride_c = half_n + 1u;\n"
        "    device const float *hk = h_bank + k * (2u * stride_c);\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint lb = 0u;\n"
        "    for (uint m = tid; m < stride_c; m += 256u) {\n"
        "        if (!isfinite(hk[2u * m]) || !isfinite(hk[2u * m + 1u])) lb = 1u;\n"
        "    }\n"
        "    if (lb != 0u) { gr_set_flag(st, GR_ST_NONFINITE); atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed); }\n"
        "    if (gr_has_err(st)) atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) return;\n"
        "    float four_df = 4.0f * p.df;\n"
        "    float2 acc = float2(0.0f, 0.0f);\n"
        "    for (uint m = tid; m < half_n; m += 256u) {\n"
        "        if (m >= p.k_min && m <= p.k_max) {\n"
        "            float hr = hk[2u * m], hi = hk[2u * m + 1u];\n"
        "            acc = df_add(acc, float2((four_df * fma(hr, hr, hi * hi)) / psd[m], 0.0f));\n"
        "        }\n"
        "    }\n"
        "    threadgroup float2 red[256];\n"
        "    red[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) red[tid] = df_add(red[tid], red[tid + s]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    float sig_sq = red[0].x + red[0].y;\n"
        "    if (!isfinite(sig_sq) || !(sig_sq > 0.0f)) {\n"
        "        if (tid == 0u) gr_set_flag(st, !isfinite(sig_sq) ? GR_ST_NONFINITE : GR_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    float sigma = gr_sqrt_exact(sig_sq);\n"
        "    if (tid == 0u) sigma_buf[tgid] = sigma;\n"
        "    float scale = four_df / sigma;\n"
        "    float ang_step = GR_TWO_PI / float(nfft);\n"
        "    device float2 *ev = q_evod + (tgid * 2u + 0u) * half_n;\n"
        "    device float2 *od = q_evod + (tgid * 2u + 1u) * half_n;\n"
        "    for (uint m = tid; m < half_n; m += 256u) {\n"
        "        float2 qv = float2(0.0f, 0.0f);\n"
        "        if (m >= p.k_min && m <= p.k_max) {\n"
        "            float sr = strain[2u * m], si = strain[2u * m + 1u];\n"
        "            float hr = hk[2u * m], hi = hk[2u * m + 1u];\n"
        "            float sc_m = scale / psd[m];\n"
        "            qv = float2(sc_m * fma(sr, hr, si * hi), sc_m * fma(si, hr, -sr * hi));\n"
        "        }\n"
        "        ev[m] = qv;\n"
        "        float ang = float(m) * ang_step;\n"
        "        od[m] = cmul_g(qv, float2(cos(ang), sin(ang)));\n"
        "    }\n"
        "}\n"
        "kernel void gr_mf_bailey_col(\n"
        "    device const float2 *in_buf [[buffer(0)]],\n"
        "    device float2 *mid_buf [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    device GrStat *st [[buffer(3)]],\n"
        "    constant GrMfP &p [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
        "    uint tid = tid2.x;\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = gr_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint half_n = p.n_fft >> 1u;\n"
        "    uint R = p.b_r, C = p.b_c;\n"
        "    uint batch_idx = tgid.y; // 0 .. 2*(k1-k0)-1\n"
        "    uint r = tgid.x; // 0 .. R-1\n"
        "    device const float2 *src = in_buf + batch_idx * half_n;\n"
        "    device float2 *dst = mid_buf + batch_idx * half_n;\n"
        "    threadgroup float2 sbuf[256];\n"
        "    if (tid < C) sbuf[tid] = src[tid * R + r];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_ifft_unnorm(sbuf, tw, C, ctz(C), tid);\n"
        "    if (tid < C) {\n"
        "        float ang = (GR_TWO_PI * float(r * tid)) / float(half_n);\n"
        "        dst[tid * R + r] = cmul_g(sbuf[tid], float2(cos(ang), sin(ang)));\n"
        "    }\n"
        "}\n"
        "kernel void gr_mf_bailey_row(\n"
        "    device const float2 *mid_buf [[buffer(0)]],\n"
        "    device float2 *out_buf [[buffer(1)]],\n"
        "    device const float2 *tw [[buffer(2)]],\n"
        "    device GrStat *st [[buffer(3)]],\n"
        "    constant GrMfP &p [[buffer(4)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 tid2 [[thread_position_in_threadgroup]]) {\n"
        "    uint tid = tid2.x;\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = gr_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint half_n = p.n_fft >> 1u;\n"
        "    uint R = p.b_r, C = p.b_c;\n"
        "    uint batch_idx = tgid.y;\n"
        "    uint c = tgid.x;\n"
        "    device const float2 *src = mid_buf + batch_idx * half_n;\n"
        "    device float2 *dst = out_buf + batch_idx * half_n;\n"
        "    threadgroup float2 sbuf[256];\n"
        "    if (tid < R) sbuf[tid] = src[c * R + tid];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    tg_ifft_unnorm(sbuf, tw, R, ctz(R), tid);\n"
        "    if (tid < R) dst[tid * C + c] = sbuf[tid];\n"
        "}\n"
        "kernel void gr_mf_large_finish(\n"
        "    device const float *strain [[buffer(0)]],\n"
        "    device const float *h_bank [[buffer(1)]],\n"
        "    device const float *psd [[buffer(2)]],\n"
        "    device const float2 *z_evod [[buffer(3)]],\n"
        "    device const float *sigma_buf [[buffer(4)]],\n"
        "    device float *trig_out [[buffer(5)]],\n"
        "    device uint *pidx_out [[buffer(6)]],\n"
        "    device float *ts_out [[buffer(7)]],\n"
        "    device GrStat *st [[buffer(8)]],\n"
        "    constant GrMfP &p [[buffer(9)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_position_in_threadgroup]]) {\n"
        "    threadgroup uint tg_skip;\n"
        "    if (tid == 0u) tg_skip = gr_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    uint k = p.k0 + tgid;\n"
        "    if (k >= p.k1) return;\n"
        "    uint nfft = p.n_fft, half_n = nfft >> 1u, stride_c = half_n + 1u;\n"
        "    device const float2 *ev = z_evod + (tgid * 2u + 0u) * half_n;\n"
        "    device const float2 *od = z_evod + (tgid * 2u + 1u) * half_n;\n"
        "    device float *ts_row = ((p.mask & 1u) != 0u) ? (ts_out + k * (2u * nfft)) : nullptr;\n"
        "    float b_sq = -1.0f, b_re = 0.0f, b_im = 0.0f;\n"
        "    uint b_j = 0u, bad_o = 0u;\n"
        "    for (uint r = tid; r < half_n; r += 256u) {\n"
        "        float2 ze = ev[r], zo = od[r];\n"
        "        if (!isfinite(ze.x) || !isfinite(ze.y) || !isfinite(zo.x) || !isfinite(zo.y)) bad_o = 1u;\n"
        "        if (ts_row != nullptr) {\n"
        "            ts_row[4u * r + 0u] = ze.x; ts_row[4u * r + 1u] = ze.y;\n"
        "            ts_row[4u * r + 2u] = zo.x; ts_row[4u * r + 3u] = zo.y;\n"
        "        }\n"
        "        float esq = fma(ze.x, ze.x, ze.y * ze.y);\n"
        "        if (esq > b_sq || (esq == b_sq && 2u * r < b_j)) { b_sq = esq; b_j = 2u * r; b_re = ze.x; b_im = ze.y; }\n"
        "        float osq = fma(zo.x, zo.x, zo.y * zo.y);\n"
        "        if (osq > b_sq || (osq == b_sq && 2u * r + 1u < b_j)) { b_sq = osq; b_j = 2u * r + 1u; b_re = zo.x; b_im = zo.y; }\n"
        "    }\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (bad_o != 0u) { gr_set_flag(st, GR_ST_NONFINITE); atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) return;\n"
        "    threadgroup float pk_sq[256];\n"
        "    threadgroup uint pk_j[256];\n"
        "    threadgroup float2 pk_z[256];\n"
        "    pk_sq[tid] = b_sq; pk_j[tid] = b_j; pk_z[tid] = float2(b_re, b_im);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            float o_sq = pk_sq[tid + s]; uint o_j = pk_j[tid + s];\n"
        "            if (o_sq > pk_sq[tid] || (o_sq == pk_sq[tid] && o_j < pk_j[tid])) {\n"
        "                pk_sq[tid] = o_sq; pk_j[tid] = o_j; pk_z[tid] = pk_z[tid + s];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint best_j = pk_j[0];\n"
        "    float2 best_z = pk_z[0];\n"
        "    float sigma = sigma_buf[tgid];\n"
        "    float sig_sq = sigma * sigma;\n"
        "    if (!isfinite(sig_sq)) sig_sq = FLT_MAX;\n"
        "    float chisq_r = 0.0f;\n"
        "    if (p.n_chisq_bins >= 2u && tid == 0u) {\n"
        "        device const float *hk = h_bank + k * (2u * stride_c);\n"
        "        float bw[64], bzr[64], bzi[64];\n"
        "        uint pb = p.n_chisq_bins;\n"
        "        for (uint b = 0u; b < pb; b++) { bw[b] = 0.0f; bzr[b] = 0.0f; bzi[b] = 0.0f; }\n"
        "        float2 cum = float2(0.0f, 0.0f);\n"
        "        float four_df = 4.0f * p.df, scale = four_df / sigma;\n"
        "        uint nmask = nfft - 1u;\n"
        "        float ang_step = GR_TWO_PI / float(nfft);\n"
        "        for (uint m = p.k_min; m <= p.k_max; m++) {\n"
        "            float sr = strain[2u * m], si = strain[2u * m + 1u];\n"
        "            float hr = hk[2u * m], hi = hk[2u * m + 1u], sn = psd[m];\n"
        "            float wm = (four_df * fma(hr, hr, hi * hi)) / sn;\n"
        "            float frac = ((cum.x + cum.y) + 0.5f * wm) / sig_sq;\n"
        "            cum = df_add(cum, float2(wm, 0.0f));\n"
        "            float bf = floor(frac * float(pb));\n"
        "            uint bi = (bf <= 0.0f) ? 0u : ((bf >= float(pb)) ? (pb - 1u) : uint(bf));\n"
        "            bw[bi] += wm / sig_sq;\n"
        "            float sc_m = scale / sn;\n"
        "            float qr = sc_m * fma(sr, hr, si * hi), qi = sc_m * fma(si, hr, -sr * hi);\n"
        "            uint rot = (m * best_j) & nmask;\n"
        "            float ang = float(rot) * ang_step;\n"
        "            float ca = cos(ang), sa = sin(ang);\n"
        "            bzr[bi] += fma(qr, ca, -qi * sa);\n"
        "            bzi[bi] += fma(qr, sa, qi * ca);\n"
        "        }\n"
        "        float chi2 = 0.0f;\n"
        "        for (uint b = 0u; b < pb; b++) {\n"
        "            if (bw[b] > 1e-12f) {\n"
        "                float dr = bzr[b] - bw[b] * best_z.x;\n"
        "                float di = bzi[b] - bw[b] * best_z.y;\n"
        "                chi2 += fma(dr, dr, di * di) / bw[b];\n"
        "            }\n"
        "        }\n"
        "        chisq_r = chi2 / float(2u * pb - 2u);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float pk_snr = gr_sqrt_exact(pk_sq[0] > 0.0f ? pk_sq[0] : 0.0f);\n"
        "        float pk_ph = atan2(best_z.y, best_z.x);\n"
        "        if (!isfinite(sigma) || !isfinite(pk_snr) || !isfinite(pk_ph) || !isfinite(chisq_r)) {\n"
        "            gr_set_flag(st, GR_ST_NONFINITE);\n"
        "            return;\n"
        "        }\n"
        "        trig_out[4u * k + 0u] = sigma;\n"
        "        trig_out[4u * k + 1u] = pk_snr;\n"
        "        trig_out[4u * k + 2u] = pk_ph;\n"
        "        trig_out[4u * k + 3u] = chisq_r;\n"
        "        pidx_out[k] = best_j;\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// MSL Part 4: Pillar 5 (TOV + Tidal Love k_2) & Pillar 6 (Valencia GRHD)
// ---------------------------------------------------------------------------

static NSString *gr_msl_part4(void)
{
    static const char s[] =
        "\n"
        "// --- Pillar 5: TOV Relativistic Neutron-Star Structure & Tidal Love k_2 ---\n"
        "static inline void tov_eos_eval_g(constant GrTovP &p, float P,\n"
        "                                  thread float &eps, thread float &deps_dp) {\n"
        "    if (p.eos_mode == 1u) { eps = p.eos_k[0]; deps_dp = 0.0f; return; }\n"
        "    if (!(P > 0.0f)) { eps = 0.0f; deps_dp = 0.0f; return; }\n"
        "    uint seg = 0u;\n"
        "    for (uint i = 1u; i < p.n_eos_segs; i++) {\n"
        "        if (P >= p.eos_p_div[i]) seg = i;\n"
        "    }\n"
        "    float q = P / p.eos_k[seg];\n"
        "    float rho = (p.eos_gamma[seg] == 2.0f) ? gr_sqrt_exact(q) : pow(q, p.eos_inv_gam[seg]);\n"
        "    eps = (1.0f + p.eos_a_off[seg]) * rho + P * p.eos_inv_gm1[seg];\n"
        "    deps_dp = (eps + P) / (p.eos_gamma[seg] * P);\n"
        "}\n"
        "static inline bool tov_rhs_g(constant GrTovP &p, float r, float P, float m, float u,\n"
        "                             thread float &dP, thread float &dm, thread float &dnu, thread float &du) {\n"
        "    if (!(P > 0.0f) || !(r > 0.0f)) return false;\n"
        "    float metric = r - 2.0f * m;\n"
        "    if (!(metric > 1e-6f * r)) return false;\n"
        "    float eps = 0.0f, deps_dp = 0.0f;\n"
        "    tov_eos_eval_g(p, P, eps, deps_dp);\n"
        "    float r2 = r * r, r3 = r2 * r;\n"
        "    float fpi_r2 = GR_FOUR_PI * r2;\n"
        "    float num = m + GR_FOUR_PI * r3 * P;\n"
        "    float rm = r * metric;\n"
        "    float dnu_v = (2.0f * num) / rm;\n"
        "    dm = fpi_r2 * eps;\n"
        "    dP = -((eps + P) * num) / rm;\n"
        "    dnu = dnu_v;\n"
        "    float inv_f = r / metric;\n"
        "    float y = 2.0f + u;\n"
        "    float dy_num = ((-u * (5.0f + u) + (2.0f * m / r) * y * y + fpi_r2 * y * (eps - P)) * inv_f) / r;\n"
        "    float dy_src = -GR_FOUR_PI * r * (5.0f * eps + 9.0f * P + (eps + P) * deps_dp) * inv_f + r * dnu_v * dnu_v;\n"
        "    du = dy_num + dy_src;\n"
        "    return isfinite(dP) && isfinite(dm) && isfinite(dnu) && isfinite(du);\n"
        "}\n"
        "static inline bool tov_rk4_delta_g(constant GrTovP &p, float r, float h,\n"
        "                                   float P, float m, float u,\n"
        "                                   thread float &dP, thread float &dm, thread float &dnu, thread float &du) {\n"
        "    float kP1, km1, kn1, ku1;\n"
        "    if (!tov_rhs_g(p, r, P, m, u, kP1, km1, kn1, ku1)) return false;\n"
        "    float hh = 0.5f * h;\n"
        "    float kP2, km2, kn2, ku2;\n"
        "    if (!tov_rhs_g(p, r + hh, fma(hh, kP1, P), fma(hh, km1, m), fma(hh, ku1, u), kP2, km2, kn2, ku2)) return false;\n"
        "    float kP3, km3, kn3, ku3;\n"
        "    if (!tov_rhs_g(p, r + hh, fma(hh, kP2, P), fma(hh, km2, m), fma(hh, ku2, u), kP3, km3, kn3, ku3)) return false;\n"
        "    float kP4, km4, kn4, ku4;\n"
        "    if (!tov_rhs_g(p, r + h, fma(h, kP3, P), fma(h, km3, m), fma(h, ku3, u), kP4, km4, kn4, ku4)) return false;\n"
        "    float h6 = h * (1.0f / 6.0f);\n"
        "    dP = h6 * (kP1 + 2.0f * (kP2 + kP3) + kP4);\n"
        "    dm = h6 * (km1 + 2.0f * (km2 + km3) + km4);\n"
        "    dnu = h6 * (kn1 + 2.0f * (kn2 + kn3) + kn4);\n"
        "    du = h6 * (ku1 + 2.0f * (ku2 + ku3) + ku4);\n"
        "    return isfinite(dP) && isfinite(dm) && isfinite(dnu) && isfinite(du);\n"
        "}\n"
        "static inline void tov_k2_lambda_g(float Cf, float yRf, thread float &k2_o, thread float &lam_o) {\n"
        "    if (!(Cf > 0.0f) || Cf >= 0.499999f || !isfinite(Cf) || !isfinite(yRf)) { k2_o = 0.0f; lam_o = 0.0f; return; }\n"
        "    float om2c = 1.0f - 2.0f * Cf;\n"
        "    float num_f = 1.6f * om2c * om2c * (2.0f - yRf + 2.0f * Cf * (yRf - 1.0f));\n"
        "    float den_c5 = 0.0f;\n"
        "    if (Cf <= 0.08f) {\n"
        "        float A = 2.0f - yRf, B = 2.0f * (yRf - 1.0f);\n"
        "        float c0 = 3.0f * A, c1 = 3.0f * (B - 4.0f * A), c2 = 12.0f * (A - B), c3 = 12.0f * B;\n"
        "        float sum = 3.2f * (3.0f + yRf);\n"
        "        float pc = Cf, p2 = 64.0f;\n"
        "        for (int k = 6; k <= 14; k++) {\n"
        "            float dk = c0*(-p2/float(k)) + c1*(-0.5f*p2/float(k-1)) + c2*(-0.25f*p2/float(k-2)) + c3*(-0.125f*p2/float(k-3));\n"
        "            sum += dk * pc;\n"
        "            pc *= Cf; p2 *= 2.0f;\n"
        "        }\n"
        "        den_c5 = sum;\n"
        "    } else {\n"
        "        float2 C = float2(Cf, 0.0f), y = float2(yRf, 0.0f);\n"
        "        float2 one = float2(1.0f, 0.0f), two = float2(2.0f, 0.0f);\n"
        "        float2 C2 = df_mul(C, C), C3 = df_mul(C2, C), C5 = df_mul(C3, C2);\n"
        "        float2 om = df_sub(one, float2(2.0f * Cf, 0.0f));\n"
        "        float2 om2 = df_mul(om, om);\n"
        "        float2 t1_in = df_add(df_sub(float2(6.0f, 0.0f), df_mul(float2(3.0f, 0.0f), y)),\n"
        "                              df_mul(df_two_prod(3.0f, Cf), df_sub(df_mul(float2(5.0f, 0.0f), y), float2(8.0f, 0.0f))));\n"
        "        float2 t1 = df_mul(float2(2.0f * Cf, 0.0f), t1_in);\n"
        "        float2 t2_in = df_add(df_sub(float2(13.0f, 0.0f), df_mul(float2(11.0f, 0.0f), y)),\n"
        "                              df_add(df_mul(C, df_sub(df_mul(float2(3.0f, 0.0f), y), two)),\n"
        "                                     df_mul(float2(2.0f, 0.0f), df_mul(C2, df_add(one, y)))));\n"
        "        float2 t2 = df_mul(float2(4.0f, 0.0f), df_mul(C3, t2_in));\n"
        "        float2 br = df_add(df_sub(two, y), df_mul(float2(2.0f * Cf, 0.0f), df_sub(y, one)));\n"
        "        float2 t3 = df_mul(float2(3.0f, 0.0f), df_mul(om2, df_mul(br, df_log_pos(om))));\n"
        "        float2 D = df_add(df_add(t1, t2), t3);\n"
        "        float2 dc = df_div(D, C5);\n"
        "        den_c5 = dc.x + dc.y;\n"
        "    }\n"
        "    if (fabs(den_c5) < 1e-30f || !isfinite(den_c5)) { k2_o = 0.0f; lam_o = 0.0f; return; }\n"
        "    float k2_v = num_f / den_c5;\n"
        "    float C2 = Cf * Cf, C5 = C2 * C2 * Cf;\n"
        "    k2_o = k2_v;\n"
        "    lam_o = (2.0f / 3.0f) * k2_v / C5;\n"
        "}\n"
        "kernel void gr_tov_kernel(\n"
        "    device const float *stars_in [[buffer(0)]],\n"
        "    device float *tov_out [[buffer(1)]],\n"
        "    device GrStat *st [[buffer(2)]],\n"
        "    constant GrTovP &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint idx = p.s0 + gid;\n"
        "    if (idx >= p.s1) return;\n"
        "    float sin_v = stars_in[idx];\n"
        "    if (!isfinite(sin_v)) { gr_set_flag(st, GR_ST_NONFINITE); return; }\n"
        "    if (!(sin_v > 0.0f)) { gr_set_flag(st, GR_ST_RANGE); return; }\n"
        "    float Pc = sin_v;\n"
        "    if (p.eos_mode == 0u) {\n"
        "        uint seg = 0u;\n"
        "        for (uint i = 1u; i < p.n_eos_segs; i++) {\n"
        "            if (sin_v >= p.eos_rho_div[i]) seg = i;\n"
        "        }\n"
        "        Pc = p.eos_k[seg] * pow(sin_v, p.eos_gamma[seg]);\n"
        "    }\n"
        "    if (!isfinite(Pc)) { gr_set_flag(st, GR_ST_NONFINITE); return; }\n"
        "    if (!(Pc > 0.0f)) { gr_set_flag(st, GR_ST_RANGE); return; }\n"
        "    float eps_c = 0.0f, deps_c = 0.0f;\n"
        "    tov_eos_eval_g(p, Pc, eps_c, deps_c);\n"
        "    if (!isfinite(eps_c)) { gr_set_flag(st, GR_ST_NONFINITE); return; }\n"
        "    if (!(eps_c > 0.0f)) { gr_set_flag(st, GR_ST_RANGE); return; }\n"
        "    const float dr = p.dr;\n"
        "    float r0 = 0.02f * dr;\n"
        "    float r02 = r0 * r0;\n"
        "    float P = Pc - (2.0f * GR_PI / 3.0f) * (eps_c + Pc) * (eps_c + 3.0f * Pc) * r02;\n"
        "    bool do_ramp = true;\n"
        "    if (!(P > 0.5f * Pc)) {\n"
        "        r0 = 1e-4f * dr; r02 = r0 * r0;\n"
        "        P = Pc - (2.0f * GR_PI / 3.0f) * (eps_c + Pc) * (eps_c + 3.0f * Pc) * r02;\n"
        "        do_ramp = false;\n"
        "    }\n"
        "    float r = r0;\n"
        "    float m = (GR_FOUR_PI / 3.0f) * eps_c * r02 * r0;\n"
        "    float nu = (GR_FOUR_PI / 3.0f) * (eps_c + 3.0f * Pc) * r02;\n"
        "    float u = -(GR_FOUR_PI / 7.0f) * (eps_c * (1.0f / 3.0f) + 11.0f * Pc + (eps_c + Pc) * deps_c) * r02;\n"
        "    float2 Pf = float2(P, 0.0f), mf = float2(m, 0.0f), nuf = float2(nu, 0.0f), uf = float2(u, 0.0f);\n"
        "    const float P_tol = 1e-10f * Pc;\n"
        "    if (do_ramp) {\n"
        "        const float ramp_f[6] = {0.02f, 0.04f, 0.08f, 0.16f, 0.32f, 0.36f};\n"
        "        for (int rs = 0; rs < 6; rs++) {\n"
        "            float hr = ramp_f[rs] * dr;\n"
        "            float dP, dm, dnu, du;\n"
        "            if (!tov_rk4_delta_g(p, r, hr, Pf.x, mf.x, uf.x, dP, dm, dnu, du) || (Pf.x + dP) <= P_tol) break;\n"
        "            r += hr;\n"
        "            Pf = df_add(Pf, float2(dP, 0.0f));\n"
        "            mf = df_add(mf, float2(dm, 0.0f));\n"
        "            nuf = df_add(nuf, float2(dnu, 0.0f));\n"
        "            uf = df_add(uf, float2(du, 0.0f));\n"
        "        }\n"
        "    }\n"
        "    const float r_base = r;\n"
        "    for (uint step = 0u; step < p.n_steps; step++) {\n"
        "        r = fma(float(step), dr, r_base);\n"
        "        float dP, dm, dnu, du;\n"
        "        bool ok = tov_rk4_delta_g(p, r, dr, Pf.x, mf.x, uf.x, dP, dm, dnu, du);\n"
        "        float2 P_next = df_add(Pf, float2(dP, 0.0f));\n"
        "        if (!ok || P_next.x <= P_tol) {\n"
        "            float lo = 0.0f, hi = dr;\n"
        "            float Pb = Pf.x, mb = mf.x, nub = nuf.x, ub = uf.x, rb = r;\n"
        "            for (int bi = 0; bi < 16; bi++) {\n"
        "                float mid = 0.5f * (lo + hi);\n"
        "                float bP, bm, bn, bu;\n"
        "                if (tov_rk4_delta_g(p, r, mid, Pf.x, mf.x, uf.x, bP, bm, bn, bu)) {\n"
        "                    float Pt = df_add(Pf, float2(bP, 0.0f)).x;\n"
        "                    if (Pt > P_tol) {\n"
        "                        lo = mid; rb = r + mid; Pb = Pt;\n"
        "                        mb = df_add(mf, float2(bm, 0.0f)).x;\n"
        "                        nub = df_add(nuf, float2(bn, 0.0f)).x;\n"
        "                        ub = df_add(uf, float2(bu, 0.0f)).x;\n"
        "                    } else {\n"
        "                        hi = mid;\n"
        "                    }\n"
        "                } else {\n"
        "                    hi = mid;\n"
        "                }\n"
        "            }\n"
        "            r = rb; P = Pb; m = mb; nu = nub; u = ub;\n"
        "            float kP, km, kn, ku;\n"
        "            if (tov_rhs_g(p, r, P, m, u, kP, km, kn, ku) && kP < -1e-30f) {\n"
        "                float surf_fac = (p.eos_mode == 0u) ? (p.eos_gamma[0] / (p.eos_gamma[0] - 1.0f)) : 1.0f;\n"
        "                float dh = surf_fac * (-P / kP);\n"
        "                if (dh > 0.0f && dh < dr) {\n"
        "                    r += dh; m += dh * km; nu += dh * kn; u += dh * ku;\n"
        "                }\n"
        "            }\n"
        "            break;\n"
        "        }\n"
        "        Pf = P_next;\n"
        "        mf = df_add(mf, float2(dm, 0.0f));\n"
        "        nuf = df_add(nuf, float2(dnu, 0.0f));\n"
        "        uf = df_add(uf, float2(du, 0.0f));\n"
        "        P = Pf.x; m = mf.x; nu = nuf.x; u = uf.x;\n"
        "        if (step + 1u == p.n_steps) r = fma(float(p.n_steps), dr, r_base);\n"
        "    }\n"
        "    float R = r, M = m, C = (R > 0.0f) ? (M / R) : 0.0f;\n"
        "    if (!isfinite(M) || !isfinite(R) || !isfinite(C)) {\n"
        "        gr_set_flag(st, GR_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    if (!(R > 0.0f) || !(M > 0.0f) || C >= 0.5f) {\n"
        "        gr_set_flag(st, GR_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    float yR = 2.0f + u;\n"
        "    if (p.eos_mode == 1u) yR -= (GR_FOUR_PI * R * R * R * p.eos_k[0]) / M;\n"
        "    float k2 = 0.0f, lam = 0.0f;\n"
        "    tov_k2_lambda_g(C, yR, k2, lam);\n"
        "    float nu_R = log(1.0f - 2.0f * C);\n"
        "    float nu_0 = nu_R - nu;\n"
        "    if (!isfinite(k2) || !isfinite(lam) || !isfinite(nu_R) || !isfinite(nu_0) || !isfinite(yR)) {\n"
        "        gr_set_flag(st, GR_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    uint base = 8u * idx;\n"
        "    tov_out[base + 0u] = M; tov_out[base + 1u] = R;\n"
        "    tov_out[base + 2u] = C; tov_out[base + 3u] = k2;\n"
        "    tov_out[base + 4u] = lam; tov_out[base + 5u] = nu_R;\n"
        "    tov_out[base + 6u] = nu_0; tov_out[base + 7u] = yR;\n"
        "}\n"
        "\n"
        "// --- Pillar 6: 1D/2D Valencia GRHD Finite-Volume + df2 Bracketed C2P ---\n"
        "static inline float grhd_minmod_g(float a, float b) {\n"
        "    if (a * b <= 0.0f) return 0.0f;\n"
        "    return fabs(a) < fabs(b) ? a : b;\n"
        "}\n"
        "static inline uint grhd_c2p_df2(\n"
        "    float D_f, float Sx_f, float Sy_f, float tau_f, float psi4_f,\n"
        "    float gam_f, float rho_fl, float p_fl, bool strict_chk,\n"
        "    thread float &rho_o, thread float &vx_o, thread float &vy_o,\n"
        "    thread float &p_o, thread float &W_o) {\n"
        "    if (!isfinite(D_f) || !isfinite(Sx_f) || !isfinite(Sy_f) || !isfinite(tau_f) || !isfinite(psi4_f))\n"
        "        return GR_ST_NONFINITE;\n"
        "    if (!(psi4_f > 0.0f)) return GR_ST_RANGE;\n"
        "    float2 psi4 = float2(psi4_f, 0.0f);\n"
        "    float2 sg = df_mul(psi4, df_sqrt(psi4));\n"
        "    float2 Dt = df_div(float2(D_f, 0.0f), sg);\n"
        "    float2 Sxt = df_div(float2(Sx_f, 0.0f), sg);\n"
        "    float2 Syt = df_div(float2(Sy_f, 0.0f), sg);\n"
        "    float2 taut = df_div(float2(tau_f, 0.0f), sg);\n"
        "    float2 S2 = df_div(df_add(df_mul(Sxt, Sxt), df_mul(Syt, Syt)), psi4);\n"
        "    float2 S = df_sqrt(S2);\n"
        "    if (strict_chk) {\n"
        "        if (!(Dt.x > 0.0f) || !(taut.x > 0.0f)) return GR_ST_RANGE;\n"
        "        float2 E0 = df_add(taut, Dt);\n"
        "        float2 lhs = df_mul(taut, df_add(taut, float2(2.0f * Dt.x, 2.0f * Dt.y)));\n"
        "        float2 rhs = df_mul(S2, float2(1.0f - 1e-6f, 0.0f));\n"
        "        if (df_sub(E0, S).x <= 0.0f || df_sub(lhs, rhs).x < 0.0f) return GR_ST_RANGE;\n"
        "    }\n"
        "    if (!(Dt.x > rho_fl)) Dt = float2(rho_fl, 0.0f);\n"
        "    float2 E = df_add(taut, Dt);\n"
        "    float2 E_m_S = df_sub(E, S);\n"
        "    float2 p_lo = (df_sub(S, E).x > p_fl) ? df_sub(S, E) : float2(p_fl, 0.0f);\n"
        "    float2 gam = float2(gam_f, 0.0f);\n"
        "    float2 gm1 = df_sub(gam, float2(1.0f, 0.0f));\n"
        "    float2 gm1_g = df_div(gm1, gam);\n"
        "    float2 p_hi = df_mul(gm1, E);\n"
        "    if (df_sub(p_hi, p_lo).x <= 0.0f) p_hi = df_add(float2(2.0f * p_lo.x, 2.0f * p_lo.y), float2(p_fl, 0.0f));\n"
        "    for (int ex = 0; ex < 10; ex++) {\n"
        "        float2 Z = df_add(E, p_hi);\n"
        "        float2 dZ = df_add(E_m_S, p_hi);\n"
        "        float2 Z2S2 = df_mul(dZ, df_add(Z, S));\n"
        "        float2 invW = (Z2S2.x > 0.0f) ? df_div(df_sqrt(Z2S2), Z) : float2(0.0f, 0.0f);\n"
        "        float2 fv = df_sub(df_mul(gm1_g, df_sub(df_div(Z2S2, Z), df_mul(Dt, invW))), p_hi);\n"
        "        if (fv.x <= 0.0f) break;\n"
        "        p_hi = float2(p_hi.x * 2.0f, p_hi.y * 2.0f);\n"
        "    }\n"
        "    float2 p = float2(0.5f * (p_lo.x + p_hi.x), 0.5f * (p_lo.y + p_hi.y));\n"
        "    for (int it = 0; it < 24; it++) {\n"
        "        float2 Z = df_add(E, p);\n"
        "        float2 dZ = df_add(E_m_S, p);\n"
        "        if (!(dZ.x > 0.0f)) {\n"
        "            p_lo = p;\n"
        "            float2 s2 = df_add(p_lo, p_hi);\n"
        "            p = float2(0.5f * s2.x, 0.5f * s2.y);\n"
        "            continue;\n"
        "        }\n"
        "        float2 Z2S2 = df_mul(dZ, df_add(Z, S));\n"
        "        float2 invW = df_div(df_sqrt(Z2S2), Z);\n"
        "        float2 fv = df_sub(df_mul(gm1_g, df_sub(df_div(Z2S2, Z), df_mul(Dt, invW))), p);\n"
        "        if (fv.x > 0.0f) p_lo = p;\n"
        "        else p_hi = p;\n"
        "        float tol = 1e-9f * (p.x + p_fl);\n"
        "        if (fabs(fv.x) <= tol || (p_hi.x - p_lo.x) <= tol) break;\n"
        "        float Zf = Z.x;\n"
        "        float v2f = S2.x / (Zf * Zf);\n"
        "        float rhot = Dt.x * invW.x;\n"
        "        float ht = 1.0f + (gam_f / (gam_f - 1.0f)) * (p.x / rhot);\n"
        "        float cs2 = (gam_f * p.x) / (rhot * ht);\n"
        "        float dfv = (v2f * cs2 - 1.0f) / gam_f;\n"
        "        float2 np;\n"
        "        if (dfv < -1e-12f) {\n"
        "            np = df_sub(p, df_div(fv, float2(dfv, 0.0f)));\n"
        "        } else {\n"
        "            float2 s2 = df_add(p_lo, p_hi);\n"
        "            np = float2(0.5f * s2.x, 0.5f * s2.y);\n"
        "        }\n"
        "        if (!(df_sub(np, p_lo).x > 0.0f && df_sub(p_hi, np).x > 0.0f)) {\n"
        "            float2 s2 = df_add(p_lo, p_hi);\n"
        "            np = float2(0.5f * s2.x, 0.5f * s2.y);\n"
        "        }\n"
        "        p = np;\n"
        "    }\n"
        "    if (!(p.x > p_fl)) p = float2(p_fl, 0.0f);\n"
        "    float2 Z = df_add(E, p);\n"
        "    float2 dZ = df_add(E_m_S, p);\n"
        "    float2 p4Z = df_mul(psi4, Z);\n"
        "    float vx = df_div(Sxt, p4Z).x;\n"
        "    float vy = df_div(Syt, p4Z).x;\n"
        "    float2 Z2S2 = df_mul(dZ, df_add(Z, S));\n"
        "    float W;\n"
        "    float v2_raw = df_div(S2, df_mul(Z, Z)).x;\n"
        "    if (dZ.x > 0.0f && v2_raw < 1.0f - 1e-10f) {\n"
        "        W = df_div(Z, df_sqrt(Z2S2)).x;\n"
        "    } else {\n"
        "        float vmax = gr_sqrt_exact(1.0f - 1e-10f);\n"
        "        float vmag = gr_sqrt_exact(v2_raw);\n"
        "        float sc = vmag > 0.0f ? (vmax / vmag) : 0.0f;\n"
        "        vx *= sc; vy *= sc;\n"
        "        W = 1.0f / gr_sqrt_exact(1.0f - vmax * vmax);\n"
        "    }\n"
        "    if (W < 1.0f) W = 1.0f;\n"
        "    float rho = Dt.x / W;\n"
        "    if (!(rho > rho_fl)) rho = rho_fl;\n"
        "    if (!isfinite(rho) || !isfinite(vx) || !isfinite(vy) || !isfinite(p.x) || !isfinite(W))\n"
        "        return GR_ST_NONFINITE;\n"
        "    rho_o = rho; vx_o = vx; vy_o = vy; p_o = p.x; W_o = W;\n"
        "    return 0u;\n"
        "}\n"
        "kernel void gr_hydro_init_c2p(\n"
        "    device const float *cons_in [[buffer(0)]],\n"
        "    device const float *metric_in [[buffer(1)]],\n"
        "    device float *cons_out [[buffer(2)]],\n"
        "    device float *prim_out [[buffer(3)]],\n"
        "    device GrStat *st [[buffer(4)]],\n"
        "    constant GrHydroP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]],\n"
        "    uint gsz [[threads_per_grid]]) {\n"
        "    uint N = p.nx * p.ny;\n"
        "    bool has_m = (p.mask & 1u) != 0u;\n"
        "    bool copy_c = (p.op == 1u || p.n_steps == 0u);\n"
        "    uint fl = 0u;\n"
        "    for (uint i = gid; i < N; i += gsz) {\n"
        "        float D = cons_in[i], Sx = cons_in[N + i], Sy = cons_in[2u * N + i], tau = cons_in[3u * N + i];\n"
        "        float alp = has_m ? metric_in[i] : 1.0f;\n"
        "        float psi4 = has_m ? metric_in[N + i] : 1.0f;\n"
        "        if (!isfinite(D) || !isfinite(Sx) || !isfinite(Sy) || !isfinite(tau) || !isfinite(alp) || !isfinite(psi4)) {\n"
        "            fl |= GR_ST_NONFINITE;\n"
        "            continue;\n"
        "        }\n"
        "        if (!(alp > 0.0f) || !(psi4 > 0.0f)) { fl |= GR_ST_RANGE; continue; }\n"
        "        float ro, vxo, vyo, po, Wo;\n"
        "        uint ef = grhd_c2p_df2(D, Sx, Sy, tau, psi4, p.gamma_eos, p.rho_floor, p.p_floor, true, ro, vxo, vyo, po, Wo);\n"
        "        if (ef != 0u) { fl |= ef; continue; }\n"
        "        prim_out[i] = ro; prim_out[N + i] = vxo; prim_out[2u * N + i] = vyo;\n"
        "        prim_out[3u * N + i] = po; prim_out[4u * N + i] = Wo;\n"
        "        if (copy_c) {\n"
        "            cons_out[i] = D; cons_out[N + i] = Sx; cons_out[2u * N + i] = Sy; cons_out[3u * N + i] = tau;\n"
        "        }\n"
        "    }\n"
        "    if (fl != 0u) gr_set_flag(st, fl);\n"
        "}\n"
        "static inline int grhd_bc_idx_g(int i, int n, uint bc, thread bool &flip) {\n"
        "    flip = false;\n"
        "    if (n <= 1) return 0;\n"
        "    if (bc == 1u) { int r = i % n; return r < 0 ? r + n : r; }\n"
        "    if (bc == 2u) {\n"
        "        if (i < 0) { flip = true; int r = -1 - i; return r < n ? r : (n - 1); }\n"
        "        if (i >= n) { flip = true; int r = 2 * n - 1 - i; return r >= 0 ? r : 0; }\n"
        "        return i;\n"
        "    }\n"
        "    return i < 0 ? 0 : (i >= n ? n - 1 : i);\n"
        "}\n"
        "static inline void grhd_flux_1d_g(float4 q, float alpha, float psi4, float gam, uint dir,\n"
        "                                  thread float4 &U, thread float4 &F,\n"
        "                                  thread float &lm, thread float &lp) {\n"
        "    float rho = q.x, vx = q.y, vy = q.z, pr = q.w;\n"
        "    float v2 = psi4 * (vx * vx + vy * vy);\n"
        "    if (v2 > 1.0f - 1e-7f) v2 = 1.0f - 1e-7f;\n"
        "    float omv2 = 1.0f - v2;\n"
        "    float W = 1.0f / gr_sqrt_exact(omv2);\n"
        "    float sg = psi4 * gr_sqrt_exact(psi4);\n"
        "    float h = 1.0f + (gam / (gam - 1.0f)) * (pr / rho);\n"
        "    float rhW2 = rho * h * W * W;\n"
        "    float D = sg * rho * W;\n"
        "    float Sx = sg * rhW2 * psi4 * vx;\n"
        "    float Sy = sg * rhW2 * psi4 * vy;\n"
        "    float tau = sg * (rhW2 - pr - rho * W);\n"
        "    U = float4(D, Sx, Sy, tau);\n"
        "    float vn = (dir == 0u) ? vx : vy;\n"
        "    F = float4(alpha * D * vn,\n"
        "               alpha * (Sx * vn + (dir == 0u ? sg * pr : 0.0f)),\n"
        "               alpha * (Sy * vn + (dir == 1u ? sg * pr : 0.0f)),\n"
        "               alpha * (tau * vn + sg * pr * vn));\n"
        "    float cs2 = (gam * pr) / (rho * h);\n"
        "    if (cs2 < 0.0f) cs2 = 0.0f;\n"
        "    if (cs2 > 1.0f - 1e-7f) cs2 = 1.0f - 1e-7f;\n"
        "    float disc = cs2 * omv2 * ((1.0f - v2 * cs2) / psi4 - vn * vn * (1.0f - cs2));\n"
        "    float sd = disc > 0.0f ? gr_sqrt_exact(disc) : 0.0f;\n"
        "    float inv_d = alpha / (1.0f - v2 * cs2);\n"
        "    float mid = vn * (1.0f - cs2);\n"
        "    lm = (mid - sd) * inv_d;\n"
        "    lp = (mid + sd) * inv_d;\n"
        "}\n"
        "static inline float4 grhd_hlle_pair(float4 qm1, float4 q0, float4 q1, float4 q2,\n"
        "                                    float alpha, float psi4, float gam, float rho_fl, float p_fl, uint dir) {\n"
        "    float4 s0 = float4(grhd_minmod_g(q1.x - q0.x, q0.x - qm1.x),\n"
        "                       grhd_minmod_g(q1.y - q0.y, q0.y - qm1.y),\n"
        "                       grhd_minmod_g(q1.z - q0.z, q0.z - qm1.z),\n"
        "                       grhd_minmod_g(q1.w - q0.w, q0.w - qm1.w));\n"
        "    float4 s1 = float4(grhd_minmod_g(q2.x - q1.x, q1.x - q0.x),\n"
        "                       grhd_minmod_g(q2.y - q1.y, q1.y - q0.y),\n"
        "                       grhd_minmod_g(q2.z - q1.z, q1.z - q0.z),\n"
        "                       grhd_minmod_g(q2.w - q1.w, q1.w - q0.w));\n"
        "    float4 qL = q0 + 0.5f * s0;\n"
        "    float4 qR = q1 - 0.5f * s1;\n"
        "    if (!(qL.x > rho_fl) || !(qL.w > p_fl) || psi4 * (qL.y*qL.y + qL.z*qL.z) >= 1.0f - 1e-6f) qL = q0;\n"
        "    if (!(qR.x > rho_fl) || !(qR.w > p_fl) || psi4 * (qR.y*qR.y + qR.z*qR.z) >= 1.0f - 1e-6f) qR = q1;\n"
        "    float4 UL, FL, UR, FR;\n"
        "    float lmL, lpL, lmR, lpR;\n"
        "    grhd_flux_1d_g(qL, alpha, psi4, gam, dir, UL, FL, lmL, lpL);\n"
        "    grhd_flux_1d_g(qR, alpha, psi4, gam, dir, UR, FR, lmR, lpR);\n"
        "    float am = min(0.0f, min(lmL, lmR));\n"
        "    float ap = max(0.0f, max(lpL, lpR));\n"
        "    float den = ap - am;\n"
        "    if (den <= 1e-30f) return 0.5f * (FL + FR);\n"
        "    return (ap * FL - am * FR + ap * am * (UR - UL)) / den;\n"
        "}\n"
        "kernel void gr_hydro_stage_2d(\n"
        "    device const float *c_base [[buffer(0)]],\n"
        "    device const float *c_cur [[buffer(1)]],\n"
        "    device const float *p_cur [[buffer(2)]],\n"
        "    device const float *metric_in [[buffer(3)]],\n"
        "    device float *c_next [[buffer(4)]],\n"
        "    device float *p_next [[buffer(5)]],\n"
        "    device GrStat *st [[buffer(6)]],\n"
        "    constant GrHydroP &p [[buffer(7)]],\n"
        "    uint2 tgid [[threadgroup_position_in_grid]],\n"
        "    uint2 lid [[thread_position_in_threadgroup]]) {\n"
        "    uint flat = lid.y * 16u + lid.x;\n"
        "    threadgroup uint tg_skip;\n"
        "    if (flat == 0u) tg_skip = gr_has_err(st) ? 1u : 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tg_skip != 0u) return;\n"
        "    const int nx = int(p.nx), ny = int(p.ny);\n"
        "    const uint N = p.nx * p.ny;\n"
        "    const bool has_m = (p.mask & 1u) != 0u;\n"
        "    // Load 20x20 primitive tile (16x16 interior + 2-cell halo) into 6.4 KiB TG SRAM\n"
        "    threadgroup float4 tile[20][20];\n"
        "    int bx = int(tgid.x * 16u) - 2;\n"
        "    int by = int(tgid.y * 16u) - 2;\n"
        "    for (uint idx = flat; idx < 400u; idx += 256u) {\n"
        "        uint ty = idx / 20u, tx = idx - ty * 20u;\n"
        "        bool fx = false, fy = false;\n"
        "        int xi = grhd_bc_idx_g(bx + int(tx), nx, p.bc, fx);\n"
        "        int yi = grhd_bc_idx_g(by + int(ty), ny, p.bc, fy);\n"
        "        uint pos = uint(yi) * p.nx + uint(xi);\n"
        "        float rho = p_cur[pos];\n"
        "        float vx = (fx ? -1.0f : 1.0f) * p_cur[N + pos];\n"
        "        float vy = (fy ? -1.0f : 1.0f) * p_cur[2u * N + pos];\n"
        "        float pr = p_cur[3u * N + pos];\n"
        "        tile[ty][tx] = float4(rho, vx, vy, pr);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint gx = tgid.x * 16u + lid.x;\n"
        "    uint gy = tgid.y * 16u + lid.y;\n"
        "    if (gx >= p.nx || gy >= p.ny) return;\n"
        "    uint pos = gy * p.nx + gx;\n"
        "    uint tx = lid.x + 2u, ty = lid.y + 2u;\n"
        "    float alpha = has_m ? metric_in[pos] : 1.0f;\n"
        "    float psi4 = has_m ? metric_in[N + pos] : 1.0f;\n"
        "    float am_x = alpha, pm_x = psi4, ap_x = alpha, pp_x = psi4;\n"
        "    float am_y = alpha, pm_y = psi4, ap_y = alpha, pp_y = psi4;\n"
        "    if (has_m) {\n"
        "        bool f0 = false;\n"
        "        uint xm = gy * p.nx + uint(grhd_bc_idx_g(int(gx) - 1, nx, p.bc, f0));\n"
        "        uint xp = gy * p.nx + uint(grhd_bc_idx_g(int(gx) + 1, nx, p.bc, f0));\n"
        "        am_x = 0.5f * (alpha + metric_in[xm]); pm_x = 0.5f * (psi4 + metric_in[N + xm]);\n"
        "        ap_x = 0.5f * (alpha + metric_in[xp]); pp_x = 0.5f * (psi4 + metric_in[N + xp]);\n"
        "        if (ny > 1) {\n"
        "            uint ym = uint(grhd_bc_idx_g(int(gy) - 1, ny, p.bc, f0)) * p.nx + gx;\n"
        "            uint yp = uint(grhd_bc_idx_g(int(gy) + 1, ny, p.bc, f0)) * p.nx + gx;\n"
        "            am_y = 0.5f * (alpha + metric_in[ym]); pm_y = 0.5f * (psi4 + metric_in[N + ym]);\n"
        "            ap_y = 0.5f * (alpha + metric_in[yp]); pp_y = 0.5f * (psi4 + metric_in[N + yp]);\n"
        "        }\n"
        "    }\n"
        "    float4 Fm = grhd_hlle_pair(tile[ty][tx-2u], tile[ty][tx-1u], tile[ty][tx], tile[ty][tx+1u], am_x, pm_x, p.gamma_eos, p.rho_floor, p.p_floor, 0u);\n"
        "    float4 Fp = grhd_hlle_pair(tile[ty][tx-1u], tile[ty][tx], tile[ty][tx+1u], tile[ty][tx+2u], ap_x, pp_x, p.gamma_eos, p.rho_floor, p.p_floor, 0u);\n"
        "    float4 L = -(Fp - Fm) / p.dx;\n"
        "    if (ny > 1) {\n"
        "        float4 Gm = grhd_hlle_pair(tile[ty-2u][tx], tile[ty-1u][tx], tile[ty][tx], tile[ty+1u][tx], am_y, pm_y, p.gamma_eos, p.rho_floor, p.p_floor, 1u);\n"
        "        float4 Gp = grhd_hlle_pair(tile[ty-1u][tx], tile[ty][tx], tile[ty+1u][tx], tile[ty+2u][tx], ap_y, pp_y, p.gamma_eos, p.rho_floor, p.p_floor, 1u);\n"
        "        L -= (Gp - Gm) / p.dy;\n"
        "    }\n"
        "    if (has_m) {\n"
        "        bool f0 = false;\n"
        "        uint xm = gy * p.nx + uint(grhd_bc_idx_g(int(gx) - 1, nx, p.bc, f0));\n"
        "        uint xp = gy * p.nx + uint(grhd_bc_idx_g(int(gx) + 1, nx, p.bc, f0));\n"
        "        float dax = 0.5f * (metric_in[xp] - metric_in[xm]) / p.dx;\n"
        "        float dpx = 0.5f * (metric_in[N + xp] - metric_in[N + xm]) / p.dx;\n"
        "        float day = 0.0f, dpy = 0.0f;\n"
        "        if (ny > 1) {\n"
        "            uint ym = uint(grhd_bc_idx_g(int(gy) - 1, ny, p.bc, f0)) * p.nx + gx;\n"
        "            uint yp = uint(grhd_bc_idx_g(int(gy) + 1, ny, p.bc, f0)) * p.nx + gx;\n"
        "            day = 0.5f * (metric_in[yp] - metric_in[ym]) / p.dy;\n"
        "            dpy = 0.5f * (metric_in[N + yp] - metric_in[N + ym]) / p.dy;\n"
        "        }\n"
        "        float4 q0 = tile[ty][tx];\n"
        "        float W = p_cur[4u * N + pos];\n"
        "        float v2 = psi4 * (q0.y * q0.y + q0.z * q0.z);\n"
        "        float h = 1.0f + (p.gamma_eos / (p.gamma_eos - 1.0f)) * (q0.w / q0.x);\n"
        "        float rhW2 = q0.x * h * W * W;\n"
        "        float sg = psi4 * gr_sqrt_exact(psi4);\n"
        "        float c_psi = 0.5f * (rhW2 * v2 + 3.0f * q0.w) / psi4;\n"
        "        float c_alp = (rhW2 - q0.w) / alpha;\n"
        "        L.y += alpha * sg * (c_psi * dpx - c_alp * dax);\n"
        "        L.z += alpha * sg * (c_psi * dpy - c_alp * day);\n"
        "        L.w += -sg * rhW2 * (q0.y * dax + q0.z * day);\n"
        "    }\n"
        "    float4 U0 = float4(c_base[pos], c_base[N + pos], c_base[2u * N + pos], c_base[3u * N + pos]);\n"
        "    float4 Uc = float4(c_cur[pos], c_cur[N + pos], c_cur[2u * N + pos], c_cur[3u * N + pos]);\n"
        "    float4 Un = (p.stage == 0u) ? (U0 + p.dt * L) : (0.5f * (U0 + Uc + p.dt * L));\n"
        "    c_next[pos] = Un.x; c_next[N + pos] = Un.y;\n"
        "    c_next[2u * N + pos] = Un.z; c_next[3u * N + pos] = Un.w;\n"
        "    float ro, vxo, vyo, po, Wo;\n"
        "    uint ef = grhd_c2p_df2(Un.x, Un.y, Un.z, Un.w, psi4, p.gamma_eos, p.rho_floor, p.p_floor, false, ro, vxo, vyo, po, Wo);\n"
        "    if (ef != 0u) gr_set_flag(st, ef);\n"
        "    p_next[pos] = ro; p_next[N + pos] = vxo; p_next[2u * N + pos] = vyo;\n"
        "    p_next[3u * N + pos] = po; p_next[4u * N + pos] = Wo;\n"
        "}\n";
    return [NSString stringWithUTF8String:s];
}

// ---------------------------------------------------------------------------
// Runtime MSL Compilation & Device PSO Cache
// ---------------------------------------------------------------------------

enum {
    KP_INIT_STAT = 0,
    KP_REDUCE_STATS,
    KP_WRITE_SUMMARY,
    KP_KERR_RAY,
    KP_BSSN_VAL,
    KP_BSSN_RK4,
    KP_BSSN_CONS,
    KP_PN_WAVE,
    KP_MF_VAL_SH,
    KP_MF_SMALL,
    KP_MF_8K,
    KP_MF_LG_PREP,
    KP_MF_BAILEY_COL,
    KP_MF_BAILEY_ROW,
    KP_MF_LG_FIN,
    KP_TOV,
    KP_HYDRO_INIT,
    KP_HYDRO_STAGE,
    KP_COUNT
};

static const char *const kGrKernelNames[KP_COUNT] = {
    "gr_init_stat",
    "gr_reduce_stats",
    "gr_write_summary",
    "gr_kerr_ray_kernel",
    "gr_bssn_validate",
    "gr_bssn_rk4_stage",
    "gr_bssn_constraints",
    "gr_pn_waveform_kernel",
    "gr_mf_validate_shared",
    "gr_mf_small_kernel",
    "gr_mf_8k_kernel",
    "gr_mf_large_prep",
    "gr_mf_bailey_col",
    "gr_mf_bailey_row",
    "gr_mf_large_finish",
    "gr_tov_kernel",
    "gr_hydro_init_c2p",
    "gr_hydro_stage_2d",
};

typedef struct gr_gpu_cache {
    uint64_t reg_id;
    id<MTLComputePipelineState> pso[KP_COUNT];
    id<MTLBuffer> tw_buf;
    id<MTLBuffer> dummy_buf;
} gr_gpu_cache;

#define GR_MAX_DEV_CACHE 8u
static pthread_mutex_t g_gr_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static gr_gpu_cache *g_gr_caches[GR_MAX_DEV_CACHE];
static uint32_t g_gr_cache_count = 0u;

static gr_gpu_cache *get_gr_cache(id<MTLDevice> dev, char *msg, size_t msg_sz)
{
    uint64_t rid = dev.registryID;
    pthread_mutex_lock(&g_gr_cache_lock);
    for (uint32_t i = 0u; i < g_gr_cache_count; i++) {
        if (g_gr_caches[i]->reg_id == rid) {
            gr_gpu_cache *hit = g_gr_caches[i];
            pthread_mutex_unlock(&g_gr_cache_lock);
            return hit;
        }
    }
    pthread_mutex_unlock(&g_gr_cache_lock);

    @autoreleasepool {
        NSMutableString *src = [NSMutableString stringWithCapacity:48000u];
        [src appendString:gr_msl_part1()];
        [src appendString:gr_msl_part2()];
        [src appendString:gr_msl_part3()];
        [src appendString:gr_msl_part4()];

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = MTLLanguageVersion3_0;
        opts.mathMode = MTLMathModeSafe;

        NSError *err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src
                                               options:opts
                                                 error:&err];
        if (lib == nil) {
            set_msg(msg, msg_sz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "Metal shader compilation failed");
            return NULL;
        }

        gr_gpu_cache *c = (gr_gpu_cache *)calloc(1u, sizeof(gr_gpu_cache));
        if (c == NULL) {
            set_msg(msg, msg_sz, "out of memory allocating GR shader cache");
            return NULL;
        }
        c->reg_id = rid;
        for (uint32_t i = 0u; i < KP_COUNT; i++) {
            NSString *fn = [NSString stringWithUTF8String:kGrKernelNames[i]];
            id<MTLFunction> f = [lib newFunctionWithName:fn];
            if (f == nil) {
                set_msg(msg, msg_sz, "missing Metal kernel function in GR lib");
                free(c);
                return NULL;
            }
            id<MTLComputePipelineState> pso =
                [dev newComputePipelineStateWithFunction:f error:&err];
            if (pso == nil) {
                set_msg(msg, msg_sz,
                        err != nil ? err.localizedDescription.UTF8String
                                   : "failed to create Metal PSO");
                free(c);
                return NULL;
            }
            c->pso[i] = pso;
        }

        c->tw_buf = [dev newBufferWithLength:(size_t)GR_TW_TOTAL * 2u * sizeof(float)
                                     options:MTLResourceStorageModeShared];
        c->dummy_buf = [dev newBufferWithLength:256u
                                        options:MTLResourceStorageModeShared];
        if (c->tw_buf == nil || c->dummy_buf == nil) {
            set_msg(msg, msg_sz, "failed to allocate GR twiddle/dummy buffers");
            free(c);
            return NULL;
        }
        float *tw = (float *)c->tw_buf.contents;
        memset(tw, 0, (size_t)GR_TW_TOTAL * 2u * sizeof(float));
        tw[0] = 1.0f;
        tw[1] = 0.0f;
        for (uint32_t hl = 1u; hl <= 4096u; hl <<= 1u) {
            for (uint32_t k = 0u; k < hl; k++) {
                double ang = GR_TWO_PI * (double)k / (double)(2u * hl);
                tw[2u * (hl + k) + 0u] = (float)cos(ang);
                tw[2u * (hl + k) + 1u] = (float)sin(ang);
            }
        }
        memset(c->dummy_buf.contents, 0, 256u);

        pthread_mutex_lock(&g_gr_cache_lock);
        for (uint32_t i = 0u; i < g_gr_cache_count; i++) {
            if (g_gr_caches[i]->reg_id == rid) {
                gr_gpu_cache *hit = g_gr_caches[i];
                pthread_mutex_unlock(&g_gr_cache_lock);
                for (uint32_t k = 0u; k < KP_COUNT; k++) c->pso[k] = nil;
                c->tw_buf = nil;
                c->dummy_buf = nil;
                free(c);
                return hit;
            }
        }
        if (g_gr_cache_count < GR_MAX_DEV_CACHE) {
            g_gr_caches[g_gr_cache_count++] = c;
        }
        pthread_mutex_unlock(&g_gr_cache_lock);
        return c;
    }
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero addCompletedHandler)
// ---------------------------------------------------------------------------

enum {
    PV_A = 0,
    PV_B = 1,
    PV_C = 2,
    PV_D = 3,
    PV_COUNT = 4
};

enum {
    SH_STAT = 0,
    SH_COUNT = 1
};

@interface BmGrScratch : NSObject {
@public
    id<MTLBuffer> _pv[PV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
- (BOOL)ensurePrivSlot:(int)slot device:(id<MTLDevice>)dev bytes:(size_t)bytes;
- (BOOL)ensureSharedSlot:(int)slot device:(id<MTLDevice>)dev bytes:(size_t)bytes;
@end

@implementation BmGrScratch
- (BOOL)ensurePrivSlot:(int)slot device:(id<MTLDevice>)dev bytes:(size_t)bytes
{
    if (bytes == 0u) bytes = 64u;
    if (bytes > (size_t)UINT32_MAX) return NO;
    id<MTLBuffer> cur = _pv[slot];
    if (cur != nil && cur.length >= bytes) return YES;
    id<MTLBuffer> nb = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModePrivate];
    if (nb == nil) return NO;
    _pv[slot] = nb;
    return YES;
}
- (BOOL)ensureSharedSlot:(int)slot device:(id<MTLDevice>)dev bytes:(size_t)bytes
{
    if (bytes == 0u) bytes = 64u;
    if (bytes > (size_t)UINT32_MAX) return NO;
    id<MTLBuffer> cur = _sh[slot];
    if (cur != nil && cur.length >= bytes) return YES;
    id<MTLBuffer> nb = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    if (nb == nil) return NO;
    _sh[slot] = nb;
    return YES;
}
@end

@interface BmGrScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmGrScratch *> *_slots;
}
- (BmGrScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmGrScratch *)slot;
@end

@implementation BmGrScratchPool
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
- (BmGrScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmGrScratch *picked = nil;
    pthread_mutex_lock(&_lock);
    NSUInteger n = _slots.count;
    for (NSUInteger i = 0u; i < n; i++) {
        BmGrScratch *s = _slots[i];
        if (s.doneEvent.signaledValue >= s.doneSig) {
            picked = s;
            [_slots removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (picked != nil) return picked;

    BmGrScratch *fresh = [[BmGrScratch alloc] init];
    if (fresh == nil) return nil;
    fresh.doneEvent = [dev newSharedEvent];
    if (fresh.doneEvent == nil) return nil;
    fresh.doneSig = 0ull;
    if (![fresh ensureSharedSlot:SH_STAT device:dev bytes:sizeof(GrStatHost)]) {
        return nil;
    }
    return fresh;
}
- (void)recycle:(BmGrScratch *)slot
{
    if (slot == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < GR_POOL_KEEP) {
        [_slots addObject:slot];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Shape-Keyed Warm-Clock HETERO Calibration Table
// ---------------------------------------------------------------------------

enum {
    HOP_KERR = 0,
    HOP_BSSN = 1,
    HOP_PN = 2,
    HOP_MF = 3,
    HOP_TOV = 4,
    HOP_HYDRO = 5,
    HOP_COUNT = 6
};

#define GR_CAL_SLOTS 16u

typedef struct gr_hetero_track {
    uint64_t key;
    uint32_t calls;
    double frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double split_wall_ns;
} gr_hetero_track;

struct bm_gpu_gr {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    gr_gpu_cache *cache;
    BmGrScratchPool *pool;
    bm_gr_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    gr_hetero_track cal[HOP_COUNT][GR_CAL_SLOTS];
    uint32_t cal_rr[HOP_COUNT];
};

static uint64_t gr_shape_key(uint32_t op, uint64_t a, uint64_t b, uint64_t c,
                             uint64_t d)
{
    uint64_t h = ((uint64_t)op + 1ull) * 0x9E3779B97F4A7C15ull;
    h ^= a + 0xBF58476D1CE4E5B9ull + (h << 6) + (h >> 2);
    h ^= b + 0x94D049BB133111EBull + (h << 6) + (h >> 2);
    h ^= c + 0x517CC1B727220A95ull + (h << 6) + (h >> 2);
    h ^= d + 0x2545F4914F6CDD1Dull + (h << 6) + (h >> 2);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

static gr_hetero_track *hetero_find_locked(bm_gpu_gr *ctx, uint32_t op,
                                           uint64_t key, double init_frac)
{
    gr_hetero_track *tbl = ctx->cal[op];
    for (uint32_t i = 0u; i < GR_CAL_SLOTS; i++) {
        if (tbl[i].key == key) return &tbl[i];
    }
    for (uint32_t i = 0u; i < GR_CAL_SLOTS; i++) {
        if (tbl[i].key == 0ull) {
            memset(&tbl[i], 0, sizeof tbl[i]);
            tbl[i].key = key;
            tbl[i].frac = init_frac;
            return &tbl[i];
        }
    }
    uint32_t idx = ctx->cal_rr[op]++ & (GR_CAL_SLOTS - 1u);
    memset(&tbl[idx], 0, sizeof tbl[idx]);
    tbl[idx].key = key;
    tbl[idx].frac = init_frac;
    return &tbl[idx];
}

static double hetero_choose_frac(bm_gpu_gr *ctx, uint32_t op, uint64_t key,
                                 double init_frac, int *is_probe_out,
                                 int *has_override_out)
{
    *is_probe_out = 0;
    *has_override_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f) {
        *has_override_out = 1;
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    gr_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    uint32_t c = tr->calls++;
    double f = tr->frac;
    int cpu_strong = (tr->gpu_rate > 0.0 && tr->cpu_rate >= 0.35 * tr->gpu_rate);
    if (c == 0u) {
        *is_probe_out = 0;
        f = init_frac;
    } else if (c == 1u) {
        *is_probe_out = 1;
        f = init_frac;
    } else if (c == 2u) {
        if (tr->split_wall_ns <= 0.0 && tr->gpu_alone_ns > 0.0 &&
            tr->cpu_alone_ns <= 0.0 && cpu_strong) {
            *is_probe_out = 2;
            f = 0.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == 3u) {
        if (tr->split_wall_ns <= 0.0 && tr->gpu_alone_ns > 0.0 &&
            tr->cpu_alone_ns > 0.0) {
            *is_probe_out = 0;
            f = tr->frac;
        } else if (tr->gpu_alone_ns <= 0.0 || tr->frac >= 0.50 ||
                   (!cpu_strong && tr->frac >= 0.40)) {
            *is_probe_out = 2;
            f = 1.0;
        } else if (tr->frac > 0.0 && tr->frac <= 0.30) {
            *is_probe_out = 2;
            f = 0.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == GR_HETERO_CAL_CALLS - 1u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if ((c & (GR_HETERO_WINDOW - 1u)) == 0u) {
        *is_probe_out = 1;
        if (tr->split_wall_ns <= 0.0) {
            f = (f <= 0.0) ? 1.0 : (cpu_strong ? 0.0 : 1.0);
        } else if (f <= 0.0) {
            f = GR_HETERO_MIN_FRAC;
        } else if (f >= 1.0) {
            double pf = init_frac;
            if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
                pf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
            }
            if (pf < 0.85) pf = 0.85;
            if (pf > GR_HETERO_MAX_FRAC) pf = GR_HETERO_MAX_FRAC;
            f = pf;
        }
    } else if ((c & (GR_HETERO_WINDOW - 1u)) == GR_HETERO_ALONE_TICK) {
        if (tr->split_wall_ns > 0.0) {
            if (f >= 0.70 || (!cpu_strong && f >= 0.40)) {
                *is_probe_out = 2;
                f = 1.0;
            } else if (f > 0.0 && f <= 0.25 && cpu_strong) {
                *is_probe_out = 2;
                f = 0.0;
            }
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_gr *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    gr_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = tr->gpu_rate <= 0.0
                               ? r
                               : (1.0 - GR_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     GR_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->gpu_alone_ns <
                tr->split_wall_ns * (1.0 - GR_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
        } else if (tr->split_wall_ns <= 0.0 && tr->cpu_alone_ns > 0.0) {
            tr->frac = (tr->gpu_alone_ns <= tr->cpu_alone_ns) ? 1.0 : 0.0;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    if (c_items > 0u && g_items == 0u) {
        if (tr->cpu_alone_ns <= 0.0 || wall_ns < tr->cpu_alone_ns * 0.9) {
            tr->cpu_alone_ns = wall_ns;
        } else {
            tr->cpu_alone_ns = 0.5 * tr->cpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)c_items / wall_ns;
            tr->cpu_rate = tr->cpu_rate <= 0.0
                               ? r
                               : (1.0 - GR_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     GR_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->cpu_alone_ns <
                tr->split_wall_ns * (1.0 - GR_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        } else if (tr->split_wall_ns <= 0.0 && tr->gpu_alone_ns > 0.0) {
            tr->frac = (tr->cpu_alone_ns < tr->gpu_alone_ns) ? 0.0 : 1.0;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    if (tr->split_wall_ns <= 0.0 || wall_ns < tr->split_wall_ns * 0.9) {
        tr->split_wall_ns = wall_ns;
    } else {
        tr->split_wall_ns = 0.5 * tr->split_wall_ns + 0.5 * wall_ns;
    }
    double oh = (double)GR_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns + 0.7 * oh;
        if (wall_ns > c_ns * 1.05 && wall_ns > eff_g) eff_g = wall_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * GR_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * GR_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - GR_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           GR_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * GR_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * GR_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - GR_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           GR_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < GR_HETERO_MIN_FRAC) nf = GR_HETERO_MIN_FRAC;
        if (nf > GR_HETERO_MAX_FRAC) nf = GR_HETERO_MAX_FRAC;
        if (tr->gpu_alone_ns > 0.0 &&
            tr->gpu_alone_ns < wall_ns * (1.0 - GR_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   tr->cpu_alone_ns < wall_ns * (1.0 - GR_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        } else if (fabs(nf - tr->frac) >= GR_HETERO_HYSTERESIS) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static inline void bind_buf_or_dummy(id<MTLComputeCommandEncoder> enc,
                                     bm_gr_buf b, id<MTLBuffer> dummy,
                                     NSUInteger idx)
{
    if (b.buf != NULL) {
        [enc setBuffer:(__bridge id<MTLBuffer>)b.buf offset:b.off atIndex:idx];
    } else {
        [enc setBuffer:dummy offset:0u atIndex:idx];
    }
}

static inline void encode_init_stat(id<MTLComputeCommandEncoder> enc,
                                    gr_gpu_cache *cache, BmGrScratch *sc)
{
    [enc setComputePipelineState:cache->pso[KP_INIT_STAT]];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:0u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

static inline void encode_write_summary(id<MTLComputeCommandEncoder> enc,
                                        gr_gpu_cache *cache, BmGrScratch *sc,
                                        bm_gr_buf summary, const GrSumP *sp)
{
    if (summary.buf == NULL) return;
    [enc setComputePipelineState:cache->pso[KP_WRITE_SUMMARY]];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:0u];
    [enc setBuffer:(__bridge id<MTLBuffer>)summary.buf
            offset:summary.off
           atIndex:1u];
    [enc setBytes:sp length:sizeof *sp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// Context Create / Free / Split Override
// ---------------------------------------------------------------------------

bm_status bm_gpu_gr_create(void *device, void *queue, bm_gr_mode mode,
                           bm_gpu_gr **out, char *message, size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (device == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid device or GR mode");
        return BM_ERR_ARG;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q =
        queue != NULL ? (__bridge id<MTLCommandQueue>)queue
                      : [dev newCommandQueue];
    if (q == nil) {
        set_msg(message, message_size, "failed to create Metal command queue");
        return BM_ERR_METAL;
    }
    if (q.device != dev) {
        set_msg(message, message_size, "queue does not belong to device");
        return BM_ERR_ARG;
    }
    gr_gpu_cache *cache = get_gr_cache(dev, message, message_size);
    if (cache == NULL) return BM_ERR_METAL;

    BmGrScratchPool *pool = [[BmGrScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "out of memory creating scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_gr *ctx = (bm_gpu_gr *)calloc(1u, sizeof(bm_gpu_gr));
    if (ctx == NULL) {
        set_msg(message, message_size, "out of memory allocating GR context");
        return BM_ERR_MEMORY;
    }
    ctx->dev = dev;
    ctx->queue = q;
    ctx->cache = cache;
    ctx->pool = pool;
    ctx->mode = mode;
    ctx->split_override = 0.0f;
    pthread_mutex_init(&ctx->cal_lock, NULL);
    *out = ctx;
    return BM_OK;
}

void bm_gpu_gr_free(bm_gpu_gr *ctx)
{
    if (ctx == NULL) return;
    pthread_mutex_destroy(&ctx->cal_lock);
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_gr_set_split(bm_gpu_gr *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

// ===========================================================================
// PILLAR 1 GPU & HETERO: Kerr Black-Hole Null Geodesic Ray-Tracing
// ===========================================================================

static bm_status validate_kerr_bufs(bm_gpu_gr *ctx, bm_gr_buf rays_in,
                                    bm_gr_buf ray_out, bm_gr_buf status_out,
                                    bm_gr_buf summary,
                                    const bm_gr_kerr_ray_params *params,
                                    int *any_priv_out)
{
    bm_status st = bm_gr_kerr_ray_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const size_t sz_in = (size_t)params->n_rays * 2u * sizeof(float);
    const size_t sz_out = (size_t)params->n_rays * 8u * sizeof(float);
    const size_t sz_st = (size_t)params->n_rays * sizeof(uint32_t);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)rays_in.buf, rays_in.off,
                     sz_in) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)ray_out.buf, ray_out.off,
                     sz_out)) {
        return BM_ERR_ARG;
    }
    if (status_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)status_out.buf,
                     status_out.off, sz_st)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     GR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    gr_mtl_range ins[1] = {
        {(__bridge id<MTLBuffer>)rays_in.buf, rays_in.off, sz_in}};
    gr_mtl_range outs[3] = {
        {(__bridge id<MTLBuffer>)ray_out.buf, ray_out.off, sz_out},
        {(__bridge id<MTLBuffer>)status_out.buf, status_out.off,
         status_out.buf != NULL ? sz_st : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? GR_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)rays_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)ray_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)status_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status kerr_encode_core(bm_gpu_gr *ctx, id<MTLCommandBuffer> cb,
                                  BmGrScratch *sc, bm_gr_buf rays_in,
                                  bm_gr_buf ray_out, bm_gr_buf status_out,
                                  bm_gr_buf summary,
                                  const bm_gr_kerr_ray_params *params,
                                  uint32_t r0, uint32_t r1, int want_stats)
{
    double m = (double)params->mass, a = (double)params->spin;
    double rp = m + sqrt(fmax(0.0, m * m - a * a));
    double isco = bm_gr_kerr_isco(m, a, params->retrograde);
    double rdin = params->r_disk_in > 0.0f ? (double)params->r_disk_in : isco;

    GrKerrP kp;
    memset(&kp, 0, sizeof kp);
    kp.n_rays = params->n_rays;
    kp.n_steps = params->n_steps;
    kp.r0 = r0;
    kp.r1 = r1;
    kp.mask = status_out.buf != NULL ? 1u : 0u;
    kp.retrograde = params->retrograde;
    kp.want_stats = want_stats ? 1u : 0u;
    kp.mass = params->mass;
    kp.spin = params->spin;
    kp.r_obs = params->r_obs;
    kp.sin_th = (float)sin((double)params->theta_obs);
    kp.cos_th = (float)cos((double)params->theta_obs);
    kp.r_cap = (float)(rp + 0.005 * m);
    kp.r_isco = (float)isco;
    kp.r_din = (float)rdin;
    kp.r_dout = params->r_disk_out;
    kp.r_escape = params->r_escape;
    kp.step_size = params->step_size;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    encode_init_stat(enc, ctx->cache, sc);

    uint32_t cnt = r1 - r0;
    if (cnt > 0u) {
        [enc setComputePipelineState:ctx->cache->pso[KP_KERR_RAY]];
        [enc setBuffer:(__bridge id<MTLBuffer>)rays_in.buf
                offset:rays_in.off
               atIndex:0u];
        [enc setBuffer:(__bridge id<MTLBuffer>)ray_out.buf
                offset:ray_out.off
               atIndex:1u];
        bind_buf_or_dummy(enc, status_out, ctx->cache->dummy_buf, 2u);
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
        [enc setBytes:&kp length:sizeof kp atIndex:4u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (want_stats && cnt > 0u) {
        GrRedP rp_s;
        memset(&rp_s, 0, sizeof rp_s);
        rp_s.count = cnt;
        rp_s.stride = 8u;
        rp_s.col_a = 4u; // intensity
        rp_s.col_b = 5u; // ham_err
        rp_s.mode = 0u;
        [enc setComputePipelineState:ctx->cache->pso[KP_REDUCE_STATS]];
        [enc setBuffer:(__bridge id<MTLBuffer>)ray_out.buf
                offset:ray_out.off + (size_t)r0 * 8u * sizeof(float)
               atIndex:0u];
        [enc setBuffer:ctx->cache->dummy_buf offset:0u atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&rp_s length:sizeof rp_s atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (summary.buf != NULL) {
        GrSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->n_steps;
        sp.div_tot = 0u;
        sp.div_aux = cnt;
        sp.use_counts = 1u;
        encode_write_summary(enc, ctx->cache, sc, summary, &sp);
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_gr_kerr_ray_f32_encode(
    bm_gpu_gr *ctx, void *cb, bm_gr_buf rays_in, bm_gr_buf ray_out,
    bm_gr_buf status_out, bm_gr_buf summary,
    const bm_gr_kerr_ray_params *params)
{
    if (cb == NULL) return BM_ERR_ARG;
    bm_status st = validate_kerr_bufs(ctx, rays_in, ray_out, status_out,
                                      summary, params, NULL);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    BmGrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = kerr_encode_core(ctx, mcb, sc, rays_in, ray_out, status_out, summary,
                          params, 0u, params->n_rays, summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_gr_kerr_ray_f32(
    bm_gpu_gr *ctx, bm_gr_buf rays_in, bm_gr_buf ray_out, bm_gr_buf status_out,
    const bm_gr_kerr_ray_params *params, bm_gr_info *info)
{
    int any_priv = 0;
    bm_gr_buf null_buf = {NULL, 0u};
    bm_status st = validate_kerr_bufs(ctx, rays_in, ray_out, status_out,
                                      null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_GR_CPU || ctx->mode == BM_GR_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    bm_gr_mode eff = ctx->mode;
    if (eff == BM_GR_AUTO) {
        eff = any_priv ? BM_GR_GPU
                       : (params->n_rays <= GR_AUTO_KERR_MAX_RAYS_CPU
                              ? BM_GR_CPU
                              : (params->n_rays >= 4096u ? BM_GR_HETERO
                                                         : BM_GR_GPU));
    }
    if (eff == BM_GR_CPU) {
        return bm_cpu_gr_kerr_ray_f32(
            shared_f32_ro(rays_in), shared_f32_rw(ray_out),
            shared_u32_rw(status_out), params, info);
    }

    const uint32_t N = params->n_rays;
    uint32_t split = N;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.88;
    if (eff == BM_GR_HETERO) {
        key = gr_shape_key(HOP_KERR, N, params->n_steps,
                           params->r_disk_out > 0.0f ? 1u : 0u,
                           params->retrograde);
        double frac = hetero_choose_frac(ctx, HOP_KERR, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_gr_kerr_ray_f32(
                shared_f32_ro(rays_in), shared_f32_rw(ray_out),
                shared_u32_rw(status_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_KERR, key, 0u, N, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            gr_out_stride outs[2] = {{ray_out, 32ull}, {status_out, 4ull}};
            uint32_t s = choose_aligned_split_multi(N, frac, outs, 2u);
            split = (s > 0u && s < N) ? s : N;
        }
    }

    BmGrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = kerr_encode_core(ctx, cb, sc, rays_in, ray_out, status_out, null_buf,
                          params, 0u, split, info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    uint32_t ccnt[4] = {0u, 0u, 0u, 0u};
    if (split < N) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_gr_cpu_kerr_ray_range(
            shared_f32_ro(rays_in), shared_f32_rw(ray_out),
            shared_u32_rw(status_out), params, split, N,
            info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL, info != NULL ? ccnt : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > GR_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    GrStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_GR_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_KERR, key, split, N - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = N - split;
        info->iterations = params->n_steps;
        for (int c = 0; c < 4; c++) info->counts[c] = hs.counts[c] + ccnt[c];
        info->total_value = (double)hs.total + ctot;
        info->aux_value = ((double)hs.aux + caux) / (double)N;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, (size_t)N);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 2 GPU: Single-CB 3D 3+1 BSSNOK Vacuum Einstein Evolution
// ===========================================================================

static bm_status validate_bssn_bufs(bm_gpu_gr *ctx, bm_gr_buf state_in,
                                    bm_gr_buf state_out,
                                    bm_gr_buf constraints_out,
                                    bm_gr_buf summary,
                                    const bm_gr_bssn_params *params,
                                    int *any_priv_out)
{
    bm_status st = bm_gr_bssn_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t N =
        (uint64_t)params->nx * (uint64_t)params->ny * (uint64_t)params->nz;
    const size_t sz_st = (size_t)(N * BM_GR_BSSN_FIELDS * sizeof(float));
    const size_t sz_co = (size_t)(N * 4u * sizeof(float));

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)state_in.buf,
                     state_in.off, sz_st) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)state_out.buf,
                     state_out.off, sz_st)) {
        return BM_ERR_ARG;
    }
    if (constraints_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)constraints_out.buf,
                     constraints_out.off, sz_co)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     GR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    gr_mtl_range ins[1] = {
        {(__bridge id<MTLBuffer>)state_in.buf, state_in.off, sz_st}};
    gr_mtl_range outs[3] = {
        {(__bridge id<MTLBuffer>)state_out.buf, state_out.off, sz_st},
        {(__bridge id<MTLBuffer>)constraints_out.buf, constraints_out.off,
         constraints_out.buf != NULL ? sz_co : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? GR_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)state_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)state_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)constraints_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status bssn_encode_core(bm_gpu_gr *ctx, id<MTLCommandBuffer> cb,
                                  BmGrScratch *sc, bm_gr_buf state_in,
                                  bm_gr_buf state_out,
                                  bm_gr_buf constraints_out, bm_gr_buf summary,
                                  const bm_gr_bssn_params *params,
                                  int want_stats)
{
    const uint64_t N =
        (uint64_t)params->nx * (uint64_t)params->ny * (uint64_t)params->nz;
    const size_t sz_st = (size_t)(N * BM_GR_BSSN_FIELDS * sizeof(float));
    const size_t sz_co = (size_t)(N * 4u * sizeof(float));
    const int need_tmp_cons = (want_stats && constraints_out.buf == NULL);
    const size_t tot_sc = 3u * sz_st + (need_tmp_cons ? sz_co : 0u);
    if (tot_sc > GR_SCRATCH_MAX_TOTAL) return BM_ERR_MEMORY;

    if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:sz_st] ||
        ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:sz_st] ||
        ![sc ensurePrivSlot:PV_C device:ctx->dev bytes:sz_st]) {
        return BM_ERR_MEMORY;
    }
    if (need_tmp_cons &&
        ![sc ensurePrivSlot:PV_D device:ctx->dev bytes:sz_co]) {
        return BM_ERR_MEMORY;
    }

    GrBssnP bp;
    memset(&bp, 0, sizeof bp);
    bp.nx = params->nx;
    bp.ny = params->ny;
    bp.nz = params->nz;
    bp.n_steps = params->n_steps;
    bp.bc = (uint32_t)params->bc;
    bp.dx = params->dx;
    bp.dy = params->dy;
    bp.dz = params->dz;
    bp.dt = params->dt;
    bp.eta = params->eta;
    bp.ko_sigma = params->ko_sigma;
    bp.want_stats = want_stats ? 1u : 0u;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    encode_init_stat(enc, ctx->cache, sc);

    // Pass 1: Validate all 24*N inputs (NONFINITE > RANGE)
    uint32_t val_tgs = div_up((uint32_t)N, 256u);
    if (val_tgs > 256u) val_tgs = 256u;
    [enc setComputePipelineState:ctx->cache->pso[KP_BSSN_VAL]];
    [enc setBuffer:(__bridge id<MTLBuffer>)state_in.buf
            offset:state_in.off
           atIndex:0u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:1u];
    [enc setBytes:&bp length:sizeof bp atIndex:2u];
    [enc dispatchThreadgroups:MTLSizeMake(val_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    MTLSize grid = MTLSizeMake(div_up(params->nx, 8u), div_up(params->ny, 8u),
                               div_up(params->nz, 4u));
    MTLSize tg = MTLSizeMake(8u, 8u, 4u);

    id<MTLBuffer> in_b = (__bridge id<MTLBuffer>)state_in.buf;
    size_t in_off = state_in.off;
    id<MTLBuffer> out_b = (__bridge id<MTLBuffer>)state_out.buf;
    size_t out_off = state_out.off;
    id<MTLBuffer> u_acc = sc->_pv[PV_A];
    id<MTLBuffer> u_t0 = sc->_pv[PV_B];
    id<MTLBuffer> u_t1 = sc->_pv[PV_C];

    [enc setComputePipelineState:ctx->cache->pso[KP_BSSN_RK4]];
    for (uint32_t step = 0u; step < params->n_steps; step++) {
        id<MTLBuffer> base_b = (step == 0u) ? in_b : out_b;
        size_t base_off = (step == 0u) ? in_off : out_off;
        for (uint32_t sg = 0u; sg < 4u; sg++) {
            bp.stage = sg;
            id<MTLBuffer> stg_in =
                (sg == 0u) ? base_b : ((sg & 1u) ? u_t0 : u_t1);
            size_t stg_in_off = (sg == 0u) ? base_off : 0u;
            id<MTLBuffer> stg_out =
                (sg == 3u) ? out_b : ((sg & 1u) ? u_t1 : u_t0);
            size_t stg_out_off = (sg == 3u) ? out_off : 0u;
            [enc setBuffer:base_b offset:base_off atIndex:0u];
            [enc setBuffer:stg_in offset:stg_in_off atIndex:1u];
            [enc setBuffer:u_acc offset:0u atIndex:2u];
            [enc setBuffer:stg_out offset:stg_out_off atIndex:3u];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:4u];
            [enc setBytes:&bp length:sizeof bp atIndex:5u];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
    }

    if (constraints_out.buf != NULL || want_stats) {
        id<MTLBuffer> c_b = constraints_out.buf != NULL
                                ? (__bridge id<MTLBuffer>)constraints_out.buf
                                : sc->_pv[PV_D];
        size_t c_off = constraints_out.buf != NULL ? constraints_out.off : 0u;
        [enc setComputePipelineState:ctx->cache->pso[KP_BSSN_CONS]];
        [enc setBuffer:out_b offset:out_off atIndex:0u];
        [enc setBuffer:c_b offset:c_off atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&bp length:sizeof bp atIndex:3u];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        if (want_stats) {
            GrRedP rp_s;
            memset(&rp_s, 0, sizeof rp_s);
            rp_s.count = (uint32_t)N;
            rp_s.mode = 2u;
            [enc setComputePipelineState:ctx->cache->pso[KP_REDUCE_STATS]];
            [enc setBuffer:out_b offset:out_off atIndex:0u];
            [enc setBuffer:c_b offset:c_off atIndex:1u];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
            [enc setBytes:&rp_s length:sizeof rp_s atIndex:3u];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
    }

    if (summary.buf != NULL) {
        GrSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->n_steps;
        sp.c0 = params->nx;
        sp.c1 = params->ny;
        sp.c2 = params->nz;
        sp.c3 = BM_GR_BSSN_FIELDS;
        sp.div_tot = (uint32_t)N;
        sp.div_aux = (uint32_t)N;
        sp.rms_mode = 1u;
        encode_write_summary(enc, ctx->cache, sc, summary, &sp);
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_gr_bssn_f32_encode(
    bm_gpu_gr *ctx, void *cb, bm_gr_buf state_in, bm_gr_buf state_out,
    bm_gr_buf constraints_out, bm_gr_buf summary,
    const bm_gr_bssn_params *params)
{
    if (cb == NULL) return BM_ERR_ARG;
    bm_status st = validate_bssn_bufs(ctx, state_in, state_out, constraints_out,
                                      summary, params, NULL);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    BmGrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = bssn_encode_core(ctx, mcb, sc, state_in, state_out, constraints_out,
                          summary, params, summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_gr_bssn_f32(
    bm_gpu_gr *ctx, bm_gr_buf state_in, bm_gr_buf state_out,
    bm_gr_buf constraints_out, const bm_gr_bssn_params *params,
    bm_gr_info *info)
{
    int any_priv = 0;
    bm_gr_buf null_buf = {NULL, 0u};
    bm_status st = validate_bssn_bufs(ctx, state_in, state_out, constraints_out,
                                      null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_GR_CPU || ctx->mode == BM_GR_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_gr_mode eff = ctx->mode;
    if (eff == BM_GR_AUTO || eff == BM_GR_HETERO) eff = BM_GR_GPU;
    if (eff == BM_GR_CPU) {
        return bm_cpu_gr_bssn_f32(
            shared_f32_ro(state_in), shared_f32_rw(state_out),
            shared_f32_rw(constraints_out), params, info);
    }

    BmGrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    uint64_t wt0 = bm_cpu_now_ns();
    st = bssn_encode_core(ctx, cb, sc, state_in, state_out, constraints_out,
                          null_buf, params, info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > GR_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double gns = (double)(bm_cpu_now_ns() - wt0);
    if (info != NULL) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }
    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    GrStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    if (gst != BM_OK) return gst;

    if (info != NULL) {
        const size_t N =
            (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)N;
        info->iterations = params->n_steps;
        info->counts[0] = params->nx;
        info->counts[1] = params->ny;
        info->counts[2] = params->nz;
        info->counts[3] = BM_GR_BSSN_FIELDS;
        info->total_value = sqrt(fmax(0.0, (double)hs.total) / (double)N);
        info->aux_value = sqrt(fmax(0.0, (double)hs.aux) / (double)N);
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0,
                          (size_t)BM_GR_BSSN_FIELDS * N);
        info->output_peak = (double)hs.peak;
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 3 GPU & HETERO: 3.5PN TaylorT4 Binary Inspiral Waveform Bank
// ===========================================================================

static bm_status validate_pn_bufs(bm_gpu_gr *ctx, bm_gr_buf binaries_in,
                                  bm_gr_buf h_plus_out, bm_gr_buf h_cross_out,
                                  bm_gr_buf x_out, bm_gr_buf phase_out,
                                  bm_gr_buf summary,
                                  const bm_gr_pn_waveform_params *params,
                                  int *any_priv_out)
{
    bm_status st = bm_gr_pn_waveform_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const size_t sz_in = (size_t)params->n_templates * 8u * sizeof(float);
    const size_t sz_out =
        (size_t)params->n_templates * (size_t)params->n_samples * sizeof(float);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)binaries_in.buf,
                     binaries_in.off, sz_in) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)h_plus_out.buf,
                     h_plus_out.off, sz_out) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)h_cross_out.buf,
                     h_cross_out.off, sz_out)) {
        return BM_ERR_ARG;
    }
    if (x_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)x_out.buf, x_out.off,
                     sz_out)) {
        return BM_ERR_ARG;
    }
    if (phase_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)phase_out.buf,
                     phase_out.off, sz_out)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     GR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    gr_mtl_range ins[1] = {
        {(__bridge id<MTLBuffer>)binaries_in.buf, binaries_in.off, sz_in}};
    gr_mtl_range outs[5] = {
        {(__bridge id<MTLBuffer>)h_plus_out.buf, h_plus_out.off, sz_out},
        {(__bridge id<MTLBuffer>)h_cross_out.buf, h_cross_out.off, sz_out},
        {(__bridge id<MTLBuffer>)x_out.buf, x_out.off,
         x_out.buf != NULL ? sz_out : 0u},
        {(__bridge id<MTLBuffer>)phase_out.buf, phase_out.off,
         phase_out.buf != NULL ? sz_out : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? GR_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)binaries_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)h_plus_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)h_cross_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)x_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)phase_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status pn_encode_core(bm_gpu_gr *ctx, id<MTLCommandBuffer> cb,
                                BmGrScratch *sc, bm_gr_buf binaries_in,
                                bm_gr_buf h_plus_out, bm_gr_buf h_cross_out,
                                bm_gr_buf x_out, bm_gr_buf phase_out,
                                bm_gr_buf summary,
                                const bm_gr_pn_waveform_params *params,
                                uint32_t b0, uint32_t b1, int want_stats)
{
    uint32_t cnt = b1 - b0;
    if (want_stats && cnt > 0u) {
        if (![sc ensurePrivSlot:PV_A
                         device:ctx->dev
                          bytes:(size_t)cnt * sizeof(float)]) {
            return BM_ERR_MEMORY;
        }
    }

    GrPnP pp;
    memset(&pp, 0, sizeof pp);
    pp.n_templates = params->n_templates;
    pp.n_samples = params->n_samples;
    pp.pn_order = params->pn_order;
    pp.n_substeps = params->n_substeps;
    pp.b0 = b0;
    pp.b1 = b1;
    pp.mask = (x_out.buf != NULL ? 1u : 0u) | (phase_out.buf != NULL ? 2u : 0u);
    pp.want_stats = want_stats ? 1u : 0u;
    pp.dt = params->dt;
    pp.x_isco = params->x_isco;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    encode_init_stat(enc, ctx->cache, sc);

    if (cnt > 0u) {
        [enc setComputePipelineState:ctx->cache->pso[KP_PN_WAVE]];
        [enc setBuffer:(__bridge id<MTLBuffer>)binaries_in.buf
                offset:binaries_in.off
               atIndex:0u];
        [enc setBuffer:(__bridge id<MTLBuffer>)h_plus_out.buf
                offset:h_plus_out.off
               atIndex:1u];
        [enc setBuffer:(__bridge id<MTLBuffer>)h_cross_out.buf
                offset:h_cross_out.off
               atIndex:2u];
        bind_buf_or_dummy(enc, x_out, ctx->cache->dummy_buf, 3u);
        bind_buf_or_dummy(enc, phase_out, ctx->cache->dummy_buf, 4u);
        [enc setBuffer:(want_stats ? sc->_pv[PV_A] : ctx->cache->dummy_buf)
                offset:0u
               atIndex:5u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:6u];
        [enc setBytes:&pp length:sizeof pp atIndex:7u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 32u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    if (want_stats && cnt > 0u) {
        const size_t base_off =
            (size_t)b0 * (size_t)params->n_samples * sizeof(float);
        GrRedP r1;
        memset(&r1, 0, sizeof r1);
        r1.count = cnt * params->n_samples;
        r1.mode = 1u;
        [enc setComputePipelineState:ctx->cache->pso[KP_REDUCE_STATS]];
        [enc setBuffer:(__bridge id<MTLBuffer>)h_plus_out.buf
                offset:h_plus_out.off + base_off
               atIndex:0u];
        [enc setBuffer:(__bridge id<MTLBuffer>)h_cross_out.buf
                offset:h_cross_out.off + base_off
               atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&r1 length:sizeof r1 atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        GrRedP r4;
        memset(&r4, 0, sizeof r4);
        r4.count = cnt;
        r4.mode = 4u;
        [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
        [enc setBuffer:ctx->cache->dummy_buf offset:0u atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&r4 length:sizeof r4 atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (summary.buf != NULL) {
        GrSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->n_samples;
        sp.c0 = params->n_templates;
        sp.c1 = params->n_samples;
        sp.c3 = params->pn_order;
        sp.div_tot = 0u;
        sp.div_aux = cnt;
        sp.use_counts = 2u;
        encode_write_summary(enc, ctx->cache, sc, summary, &sp);
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_gr_pn_waveform_f32_encode(
    bm_gpu_gr *ctx, void *cb, bm_gr_buf binaries_in, bm_gr_buf h_plus_out,
    bm_gr_buf h_cross_out, bm_gr_buf x_out, bm_gr_buf phase_out,
    bm_gr_buf summary, const bm_gr_pn_waveform_params *params)
{
    if (cb == NULL) return BM_ERR_ARG;
    bm_status st = validate_pn_bufs(ctx, binaries_in, h_plus_out, h_cross_out,
                                    x_out, phase_out, summary, params, NULL);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    BmGrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = pn_encode_core(ctx, mcb, sc, binaries_in, h_plus_out, h_cross_out,
                        x_out, phase_out, summary, params, 0u,
                        params->n_templates, summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_gr_pn_waveform_f32(
    bm_gpu_gr *ctx, bm_gr_buf binaries_in, bm_gr_buf h_plus_out,
    bm_gr_buf h_cross_out, bm_gr_buf x_out, bm_gr_buf phase_out,
    const bm_gr_pn_waveform_params *params, bm_gr_info *info)
{
    int any_priv = 0;
    bm_gr_buf null_buf = {NULL, 0u};
    bm_status st = validate_pn_bufs(ctx, binaries_in, h_plus_out, h_cross_out,
                                    x_out, phase_out, null_buf, params,
                                    &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_GR_CPU || ctx->mode == BM_GR_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    bm_gr_mode eff = ctx->mode;
    if (eff == BM_GR_AUTO) {
        eff = any_priv ? BM_GR_GPU
                       : (params->n_templates <= GR_AUTO_PN_MAX_TEMPLATES_CPU
                              ? BM_GR_CPU
                              : (params->n_templates >= 256u ? BM_GR_HETERO
                                                             : BM_GR_GPU));
    }
    if (eff == BM_GR_CPU) {
        return bm_cpu_gr_pn_waveform_f32(
            shared_f32_ro(binaries_in), shared_f32_rw(h_plus_out),
            shared_f32_rw(h_cross_out), shared_f32_rw(x_out),
            shared_f32_rw(phase_out), params, info);
    }

    const uint32_t B = params->n_templates;
    const uint32_t T = params->n_samples;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.94;
    if (eff == BM_GR_HETERO) {
        key = gr_shape_key(HOP_PN, B, T, params->pn_order, params->n_substeps);
        double frac = hetero_choose_frac(ctx, HOP_PN, key, init_frac, &is_probe,
                                         &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_gr_pn_waveform_f32(
                shared_f32_ro(binaries_in), shared_f32_rw(h_plus_out),
                shared_f32_rw(h_cross_out), shared_f32_rw(x_out),
                shared_f32_rw(phase_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_PN, key, 0u, B, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            uint64_t row_b = (uint64_t)T * 4ull;
            gr_out_stride outs[4] = {
                {h_plus_out, row_b},
                {h_cross_out, row_b},
                {x_out, row_b},
                {phase_out, row_b},
            };
            uint32_t s = choose_aligned_split_multi(B, frac, outs, 4u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmGrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = pn_encode_core(ctx, cb, sc, binaries_in, h_plus_out, h_cross_out,
                        x_out, phase_out, null_buf, params, 0u, split,
                        info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    uint32_t c_isco = 0u;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_gr_cpu_pn_waveform_range(
            shared_f32_ro(binaries_in), shared_f32_rw(h_plus_out),
            shared_f32_rw(h_cross_out), shared_f32_rw(x_out),
            shared_f32_rw(phase_out), params, split, B,
            info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL, info != NULL ? &c_isco : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > GR_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    GrStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_GR_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_PN, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = T;
        info->counts[0] = B;
        info->counts[1] = T;
        info->counts[2] = hs.counts[2] + c_isco;
        info->counts[3] = params->pn_order;
        info->total_value = (double)hs.total + ctot;
        info->aux_value = ((double)hs.aux + caux) / (double)B;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, (size_t)B * T);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 4 GPU & HETERO: Batched LIGO/Virgo Matched-Filter & Allen Chi^2
// ===========================================================================

static bm_status validate_mf_bufs(bm_gpu_gr *ctx, bm_gr_buf strain_fd,
                                  bm_gr_buf templates_fd, bm_gr_buf psd,
                                  bm_gr_buf triggers_out,
                                  bm_gr_buf peak_idx_out, bm_gr_buf snr_ts_out,
                                  bm_gr_buf summary,
                                  const bm_gr_matched_filter_params *params,
                                  int *any_priv_out)
{
    bm_status st = bm_gr_matched_filter_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint32_t K = params->n_templates;
    const uint32_t nfft = params->n_fft;
    const size_t stride_c = (size_t)(nfft >> 1u) + 1u;
    const size_t sz_s = 2u * stride_c * sizeof(float);
    const size_t sz_h = (size_t)K * 2u * stride_c * sizeof(float);
    const size_t sz_psd = stride_c * sizeof(float);
    const size_t sz_tr = (size_t)K * 4u * sizeof(float);
    const size_t sz_pi = (size_t)K * sizeof(uint32_t);
    const size_t sz_ts = (size_t)K * 2u * (size_t)nfft * sizeof(float);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)strain_fd.buf,
                     strain_fd.off, sz_s) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)templates_fd.buf,
                     templates_fd.off, sz_h) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)psd.buf, psd.off,
                     sz_psd) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)triggers_out.buf,
                     triggers_out.off, sz_tr) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)peak_idx_out.buf,
                     peak_idx_out.off, sz_pi)) {
        return BM_ERR_ARG;
    }
    if (snr_ts_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)snr_ts_out.buf,
                     snr_ts_out.off, sz_ts)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     GR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    gr_mtl_range ins[3] = {
        {(__bridge id<MTLBuffer>)strain_fd.buf, strain_fd.off, sz_s},
        {(__bridge id<MTLBuffer>)templates_fd.buf, templates_fd.off, sz_h},
        {(__bridge id<MTLBuffer>)psd.buf, psd.off, sz_psd},
    };
    gr_mtl_range outs[4] = {
        {(__bridge id<MTLBuffer>)triggers_out.buf, triggers_out.off, sz_tr},
        {(__bridge id<MTLBuffer>)peak_idx_out.buf, peak_idx_out.off, sz_pi},
        {(__bridge id<MTLBuffer>)snr_ts_out.buf, snr_ts_out.off,
         snr_ts_out.buf != NULL ? sz_ts : 0u},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? GR_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)strain_fd.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)templates_fd.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)psd.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)triggers_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)peak_idx_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)snr_ts_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status mf_encode_core(bm_gpu_gr *ctx, id<MTLCommandBuffer> cb,
                                BmGrScratch *sc, bm_gr_buf strain_fd,
                                bm_gr_buf templates_fd, bm_gr_buf psd,
                                bm_gr_buf triggers_out, bm_gr_buf peak_idx_out,
                                bm_gr_buf snr_ts_out, bm_gr_buf summary,
                                const bm_gr_matched_filter_params *params,
                                uint32_t k0, uint32_t k1, int want_stats)
{
    const uint32_t cnt = k1 - k0;
    const uint32_t nfft = params->n_fft;
    const uint32_t half_n = nfft >> 1u;
    const int is_large = (nfft > 8192u);

    if (is_large && cnt > 0u) {
        uint64_t q_bytes = (uint64_t)cnt * 2ull * (uint64_t)half_n * 8ull;
        uint64_t s_bytes = (uint64_t)cnt * sizeof(float);
        if (q_bytes > (uint64_t)UINT32_MAX ||
            2ull * q_bytes + s_bytes > (uint64_t)GR_SCRATCH_MAX_TOTAL) {
            return BM_ERR_MEMORY;
        }
        if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:(size_t)q_bytes] ||
            ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:(size_t)q_bytes] ||
            ![sc ensurePrivSlot:PV_C device:ctx->dev bytes:(size_t)s_bytes]) {
            return BM_ERR_MEMORY;
        }
    }

    GrMfP mp;
    memset(&mp, 0, sizeof mp);
    mp.n_templates = params->n_templates;
    mp.n_fft = nfft;
    mp.k_min = params->k_min;
    mp.k_max = params->k_max;
    mp.n_chisq_bins = params->n_chisq_bins;
    mp.k0 = k0;
    mp.k1 = k1;
    mp.mask = snr_ts_out.buf != NULL ? 1u : 0u;
    mp.want_stats = want_stats ? 1u : 0u;
    mp.b_r = 256u;
    mp.b_c = half_n / 256u;
    mp.df = params->df;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    encode_init_stat(enc, ctx->cache, sc);

    // Pass 1: Validate shared strain_fd and psd
    uint32_t stride_c = half_n + 1u;
    uint32_t vtgs = div_up(stride_c, 256u);
    if (vtgs > 64u) vtgs = 64u;
    [enc setComputePipelineState:ctx->cache->pso[KP_MF_VAL_SH]];
    [enc setBuffer:(__bridge id<MTLBuffer>)strain_fd.buf
            offset:strain_fd.off
           atIndex:0u];
    [enc setBuffer:(__bridge id<MTLBuffer>)psd.buf offset:psd.off atIndex:1u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
    [enc setBytes:&mp length:sizeof mp atIndex:3u];
    [enc dispatchThreadgroups:MTLSizeMake(vtgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (cnt > 0u) {
        if (!is_large) {
            uint32_t pso_id = (nfft == 8192u) ? KP_MF_8K : KP_MF_SMALL;
            [enc setComputePipelineState:ctx->cache->pso[pso_id]];
            [enc setBuffer:(__bridge id<MTLBuffer>)strain_fd.buf
                    offset:strain_fd.off
                   atIndex:0u];
            [enc setBuffer:(__bridge id<MTLBuffer>)templates_fd.buf
                    offset:templates_fd.off
                   atIndex:1u];
            [enc setBuffer:(__bridge id<MTLBuffer>)psd.buf
                    offset:psd.off
                   atIndex:2u];
            [enc setBuffer:ctx->cache->tw_buf offset:0u atIndex:3u];
            [enc setBuffer:(__bridge id<MTLBuffer>)triggers_out.buf
                    offset:triggers_out.off
                   atIndex:4u];
            [enc setBuffer:(__bridge id<MTLBuffer>)peak_idx_out.buf
                    offset:peak_idx_out.off
                   atIndex:5u];
            bind_buf_or_dummy(enc, snr_ts_out, ctx->cache->dummy_buf, 6u);
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:7u];
            [enc setBytes:&mp length:sizeof mp atIndex:8u];
            [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            // Large FFT Bailey 4-Step path (N = 16384, 32768, 65536)
            [enc setComputePipelineState:ctx->cache->pso[KP_MF_LG_PREP]];
            [enc setBuffer:(__bridge id<MTLBuffer>)strain_fd.buf
                    offset:strain_fd.off
                   atIndex:0u];
            [enc setBuffer:(__bridge id<MTLBuffer>)templates_fd.buf
                    offset:templates_fd.off
                   atIndex:1u];
            [enc setBuffer:(__bridge id<MTLBuffer>)psd.buf
                    offset:psd.off
                   atIndex:2u];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:3u];
            [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:4u];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5u];
            [enc setBytes:&mp length:sizeof mp atIndex:6u];
            [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:ctx->cache->pso[KP_MF_BAILEY_COL]];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:0u];
            [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:1u];
            [enc setBuffer:ctx->cache->tw_buf offset:0u atIndex:2u];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
            [enc setBytes:&mp length:sizeof mp atIndex:4u];
            [enc dispatchThreadgroups:MTLSizeMake(mp.b_r, 2u * cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:ctx->cache->pso[KP_MF_BAILEY_ROW]];
            [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:0u];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:1u];
            [enc setBuffer:ctx->cache->tw_buf offset:0u atIndex:2u];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3u];
            [enc setBytes:&mp length:sizeof mp atIndex:4u];
            [enc dispatchThreadgroups:MTLSizeMake(mp.b_c, 2u * cnt, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

            [enc setComputePipelineState:ctx->cache->pso[KP_MF_LG_FIN]];
            [enc setBuffer:(__bridge id<MTLBuffer>)strain_fd.buf
                    offset:strain_fd.off
                   atIndex:0u];
            [enc setBuffer:(__bridge id<MTLBuffer>)templates_fd.buf
                    offset:templates_fd.off
                   atIndex:1u];
            [enc setBuffer:(__bridge id<MTLBuffer>)psd.buf
                    offset:psd.off
                   atIndex:2u];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:3u];
            [enc setBuffer:sc->_pv[PV_C] offset:0u atIndex:4u];
            [enc setBuffer:(__bridge id<MTLBuffer>)triggers_out.buf
                    offset:triggers_out.off
                   atIndex:5u];
            [enc setBuffer:(__bridge id<MTLBuffer>)peak_idx_out.buf
                    offset:peak_idx_out.off
                   atIndex:6u];
            bind_buf_or_dummy(enc, snr_ts_out, ctx->cache->dummy_buf, 7u);
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:8u];
            [enc setBytes:&mp length:sizeof mp atIndex:9u];
            [enc dispatchThreadgroups:MTLSizeMake(cnt, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
    }

    if (want_stats && cnt > 0u) {
        GrRedP rp_s;
        memset(&rp_s, 0, sizeof rp_s);
        rp_s.count = cnt;
        rp_s.stride = 4u;
        rp_s.col_a = 1u; // peak_snr
        rp_s.col_b = 3u; // chisq_r
        rp_s.mode = 0u;
        [enc setComputePipelineState:ctx->cache->pso[KP_REDUCE_STATS]];
        [enc setBuffer:(__bridge id<MTLBuffer>)triggers_out.buf
                offset:triggers_out.off + (size_t)k0 * 4u * sizeof(float)
               atIndex:0u];
        [enc setBuffer:ctx->cache->dummy_buf offset:0u atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&rp_s length:sizeof rp_s atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (summary.buf != NULL) {
        GrSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = nfft;
        sp.c0 = params->n_templates;
        sp.c1 = nfft;
        sp.c2 = params->n_chisq_bins;
        sp.c3 = params->k_max - params->k_min + 1u;
        sp.div_tot = cnt;
        sp.div_aux = cnt;
        encode_write_summary(enc, ctx->cache, sc, summary, &sp);
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_gr_matched_filter_f32_encode(
    bm_gpu_gr *ctx, void *cb, bm_gr_buf strain_fd, bm_gr_buf templates_fd,
    bm_gr_buf psd, bm_gr_buf triggers_out, bm_gr_buf peak_idx_out,
    bm_gr_buf snr_ts_out, bm_gr_buf summary,
    const bm_gr_matched_filter_params *params)
{
    if (cb == NULL) return BM_ERR_ARG;
    bm_status st =
        validate_mf_bufs(ctx, strain_fd, templates_fd, psd, triggers_out,
                         peak_idx_out, snr_ts_out, summary, params, NULL);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    BmGrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = mf_encode_core(ctx, mcb, sc, strain_fd, templates_fd, psd,
                        triggers_out, peak_idx_out, snr_ts_out, summary, params,
                        0u, params->n_templates, summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_gr_matched_filter_f32(
    bm_gpu_gr *ctx, bm_gr_buf strain_fd, bm_gr_buf templates_fd, bm_gr_buf psd,
    bm_gr_buf triggers_out, bm_gr_buf peak_idx_out, bm_gr_buf snr_ts_out,
    const bm_gr_matched_filter_params *params, bm_gr_info *info)
{
    int any_priv = 0;
    bm_gr_buf null_buf = {NULL, 0u};
    bm_status st =
        validate_mf_bufs(ctx, strain_fd, templates_fd, psd, triggers_out,
                         peak_idx_out, snr_ts_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_GR_CPU || ctx->mode == BM_GR_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    bm_gr_mode eff = ctx->mode;
    if (eff == BM_GR_AUTO) {
        eff = (any_priv ||
               (params->n_templates > GR_AUTO_MF_MAX_TEMPLATES_CPU &&
                (params->n_fft > GR_AUTO_MF_MAX_NFFT_CPU ||
                 params->n_templates > GR_AUTO_MF_SHORT_TEMPLATES)))
                  ? BM_GR_GPU
                  : BM_GR_CPU;
    }
    if (eff == BM_GR_CPU) {
        return bm_cpu_gr_matched_filter_f32(
            shared_f32_ro(strain_fd), shared_f32_ro(templates_fd),
            shared_f32_ro(psd), shared_f32_rw(triggers_out),
            shared_u32_rw(peak_idx_out), shared_f32_rw(snr_ts_out), params,
            info);
    }

    const uint32_t K = params->n_templates;
    uint32_t split = K;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.85;
    if (eff == BM_GR_HETERO) {
        key = gr_shape_key(HOP_MF, K, params->n_fft, params->n_chisq_bins,
                           snr_ts_out.buf != NULL ? 1u : 0u);
        double frac = hetero_choose_frac(ctx, HOP_MF, key, init_frac, &is_probe,
                                         &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_gr_matched_filter_f32(
                shared_f32_ro(strain_fd), shared_f32_ro(templates_fd),
                shared_f32_ro(psd), shared_f32_rw(triggers_out),
                shared_u32_rw(peak_idx_out), shared_f32_rw(snr_ts_out), params,
                info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_MF, key, 0u, K, 0.0, cns, cns, init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            gr_out_stride outs[3] = {
                {triggers_out, 16ull},
                {peak_idx_out, 4ull},
                {snr_ts_out, (uint64_t)params->n_fft * 8ull},
            };
            uint32_t s = choose_aligned_split_multi(K, frac, outs, 3u);
            split = (s > 0u && s < K) ? s : K;
        }
    }

    BmGrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = mf_encode_core(ctx, cb, sc, strain_fd, templates_fd, psd, triggers_out,
                        peak_idx_out, snr_ts_out, null_buf, params, 0u, split,
                        info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    if (split < K) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_gr_cpu_matched_filter_range(
            shared_f32_ro(strain_fd), shared_f32_ro(templates_fd),
            shared_f32_ro(psd), shared_f32_rw(triggers_out),
            shared_u32_rw(peak_idx_out), shared_f32_rw(snr_ts_out), params,
            split, K, info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > GR_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    GrStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_GR_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_MF, key, split, K - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = K - split;
        info->iterations = params->n_fft;
        info->counts[0] = K;
        info->counts[1] = params->n_fft;
        info->counts[2] = params->n_chisq_bins;
        info->counts[3] = params->k_max - params->k_min + 1u;
        info->total_value = ((double)hs.total + ctot) / (double)K;
        info->aux_value = ((double)hs.aux + caux) / (double)K;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, (size_t)K);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 5 GPU & HETERO: TOV Relativistic Neutron-Star Structure & Love k_2
// ===========================================================================

static bm_status validate_tov_bufs(bm_gpu_gr *ctx, bm_gr_buf stars_in,
                                   bm_gr_buf tov_out, bm_gr_buf summary,
                                   const bm_gr_tov_params *params,
                                   int *any_priv_out)
{
    bm_status st = bm_gr_tov_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const size_t sz_in = (size_t)params->n_stars * sizeof(float);
    const size_t sz_out = (size_t)params->n_stars * 8u * sizeof(float);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)stars_in.buf,
                     stars_in.off, sz_in) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)tov_out.buf, tov_out.off,
                     sz_out)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     GR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    gr_mtl_range ins[1] = {
        {(__bridge id<MTLBuffer>)stars_in.buf, stars_in.off, sz_in}};
    gr_mtl_range outs[2] = {
        {(__bridge id<MTLBuffer>)tov_out.buf, tov_out.off, sz_out},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? GR_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)stars_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)tov_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status tov_encode_core(bm_gpu_gr *ctx, id<MTLCommandBuffer> cb,
                                 BmGrScratch *sc, bm_gr_buf stars_in,
                                 bm_gr_buf tov_out, bm_gr_buf summary,
                                 const bm_gr_tov_params *params, uint32_t s0,
                                 uint32_t s1, int want_stats)
{
    GrTovP tp;
    memset(&tp, 0, sizeof tp);
    tp.n_stars = params->n_stars;
    tp.n_steps = params->n_steps;
    tp.eos_mode = (uint32_t)params->eos_mode;
    tp.n_eos_segs = params->n_eos_segs;
    tp.s0 = s0;
    tp.s1 = s1;
    tp.want_stats = want_stats ? 1u : 0u;
    tp.dr = params->dr;
    double p_div[BM_GR_MAX_TOV_EOS_SEGS], a_off[BM_GR_MAX_TOV_EOS_SEGS];
    bm_gr_tov_eos_prep(params, p_div, a_off);
    for (uint32_t i = 0u; i < params->n_eos_segs; i++) {
        tp.eos_k[i] = params->eos_k[i];
        tp.eos_gamma[i] = params->eos_gamma[i];
        tp.eos_inv_gam[i] = params->eos_mode == BM_GR_EOS_POLYTROPE
                                ? (1.0f / params->eos_gamma[i])
                                : 0.0f;
        tp.eos_inv_gm1[i] = params->eos_mode == BM_GR_EOS_POLYTROPE
                                ? (1.0f / (params->eos_gamma[i] - 1.0f))
                                : 0.0f;
        tp.eos_p_div[i] = (float)p_div[i];
        tp.eos_a_off[i] = (float)a_off[i];
        tp.eos_rho_div[i] = params->eos_rho_div[i];
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    encode_init_stat(enc, ctx->cache, sc);

    uint32_t cnt = s1 - s0;
    if (cnt > 0u) {
        [enc setComputePipelineState:ctx->cache->pso[KP_TOV]];
        [enc setBuffer:(__bridge id<MTLBuffer>)stars_in.buf
                offset:stars_in.off
               atIndex:0u];
        [enc setBuffer:(__bridge id<MTLBuffer>)tov_out.buf
                offset:tov_out.off
               atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&tp length:sizeof tp atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(cnt, 256u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (want_stats && cnt > 0u) {
        GrRedP rp_s;
        memset(&rp_s, 0, sizeof rp_s);
        rp_s.count = cnt;
        rp_s.stride = 8u;
        rp_s.col_a = 0u; // M
        rp_s.col_b = 1u; // R
        rp_s.mode = 0u;
        [enc setComputePipelineState:ctx->cache->pso[KP_REDUCE_STATS]];
        [enc setBuffer:(__bridge id<MTLBuffer>)tov_out.buf
                offset:tov_out.off + (size_t)s0 * 8u * sizeof(float)
               atIndex:0u];
        [enc setBuffer:ctx->cache->dummy_buf offset:0u atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&rp_s length:sizeof rp_s atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (summary.buf != NULL) {
        GrSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = params->n_steps;
        sp.c0 = params->n_stars;
        sp.c1 = params->n_steps;
        sp.c2 = params->n_eos_segs;
        sp.c3 = (uint32_t)params->eos_mode;
        sp.div_tot = cnt;
        sp.div_aux = cnt;
        encode_write_summary(enc, ctx->cache, sc, summary, &sp);
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_gr_tov_f32_encode(
    bm_gpu_gr *ctx, void *cb, bm_gr_buf stars_in, bm_gr_buf tov_out,
    bm_gr_buf summary, const bm_gr_tov_params *params)
{
    if (cb == NULL) return BM_ERR_ARG;
    bm_status st =
        validate_tov_bufs(ctx, stars_in, tov_out, summary, params, NULL);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    BmGrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = tov_encode_core(ctx, mcb, sc, stars_in, tov_out, summary, params, 0u,
                         params->n_stars, summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_gr_tov_f32(
    bm_gpu_gr *ctx, bm_gr_buf stars_in, bm_gr_buf tov_out,
    const bm_gr_tov_params *params, bm_gr_info *info)
{
    int any_priv = 0;
    bm_gr_buf null_buf = {NULL, 0u};
    bm_status st =
        validate_tov_bufs(ctx, stars_in, tov_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_GR_CPU || ctx->mode == BM_GR_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    bm_gr_mode eff = ctx->mode;
    if (eff == BM_GR_AUTO) {
        eff = any_priv ? BM_GR_GPU
                       : (params->n_stars <= GR_AUTO_TOV_MAX_STARS_CPU
                              ? BM_GR_CPU
                              : (params->n_stars >= 1024u ? BM_GR_HETERO
                                                          : BM_GR_GPU));
    }
    if (eff == BM_GR_CPU) {
        return bm_cpu_gr_tov_f32(shared_f32_ro(stars_in),
                                 shared_f32_rw(tov_out), params, info);
    }

    const uint32_t N = params->n_stars;
    uint32_t split = N;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.94;
    if (eff == BM_GR_HETERO) {
        key = gr_shape_key(HOP_TOV, N, params->n_steps, params->n_eos_segs,
                           (uint64_t)params->eos_mode);
        double frac = hetero_choose_frac(ctx, HOP_TOV, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_gr_tov_f32(shared_f32_ro(stars_in),
                                   shared_f32_rw(tov_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_TOV, key, 0u, N, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            gr_out_stride outs[1] = {{tov_out, 32ull}};
            uint32_t s = choose_aligned_split_multi(N, frac, outs, 1u);
            split = (s > 0u && s < N) ? s : N;
        }
    }

    BmGrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = tov_encode_core(ctx, cb, sc, stars_in, tov_out, null_buf, params, 0u,
                         split, info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    if (split < N) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_gr_cpu_tov_range(
            shared_f32_ro(stars_in), shared_f32_rw(tov_out), params, split, N,
            info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > GR_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    GrStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_GR_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_TOV, key, split, N - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = N - split;
        info->iterations = params->n_steps;
        info->counts[0] = N;
        info->counts[1] = params->n_steps;
        info->counts[2] = params->n_eos_segs;
        info->counts[3] = (uint32_t)params->eos_mode;
        info->total_value = ((double)hs.total + ctot) / (double)N;
        info->aux_value = ((double)hs.aux + caux) / (double)N;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, (size_t)N);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 6 GPU: Single-CB 1D/2D Valencia GRHD Finite-Volume + C2P
// ===========================================================================

static bm_status validate_hydro_bufs(bm_gpu_gr *ctx, bm_gr_buf cons_in,
                                     bm_gr_buf metric_in, bm_gr_buf cons_out,
                                     bm_gr_buf prim_out, bm_gr_buf summary,
                                     const bm_gr_hydro_params *params,
                                     int *any_priv_out)
{
    bm_status st = bm_gr_hydro_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const size_t N = (size_t)params->nx * (size_t)params->ny;
    const size_t sz_c = 4u * N * sizeof(float);
    const size_t sz_p = 5u * N * sizeof(float);
    const size_t sz_m = 2u * N * sizeof(float);

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)cons_in.buf, cons_in.off,
                     sz_c) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cons_out.buf,
                     cons_out.off, sz_c) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)prim_out.buf,
                     prim_out.off, sz_p)) {
        return BM_ERR_ARG;
    }
    if (metric_in.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)metric_in.buf,
                     metric_in.off, sz_m)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     GR_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    gr_mtl_range ins[2] = {
        {(__bridge id<MTLBuffer>)cons_in.buf, cons_in.off, sz_c},
        {(__bridge id<MTLBuffer>)metric_in.buf, metric_in.off,
         metric_in.buf != NULL ? sz_m : 0u},
    };
    gr_mtl_range outs[3] = {
        {(__bridge id<MTLBuffer>)cons_out.buf, cons_out.off, sz_c},
        {(__bridge id<MTLBuffer>)prim_out.buf, prim_out.off, sz_p},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off,
         summary.buf != NULL ? GR_SUM_BYTES : 0u},
    };
    if (check_mtl_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out =
            is_private_buf((__bridge id<MTLBuffer>)cons_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)metric_in.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)cons_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)prim_out.buf) ||
            is_private_buf((__bridge id<MTLBuffer>)summary.buf);
    }
    return BM_OK;
}

static bm_status hydro_encode_core(bm_gpu_gr *ctx, id<MTLCommandBuffer> cb,
                                   BmGrScratch *sc, bm_gr_buf cons_in,
                                   bm_gr_buf metric_in, bm_gr_buf cons_out,
                                   bm_gr_buf prim_out, bm_gr_buf summary,
                                   const bm_gr_hydro_params *params,
                                   int want_stats)
{
    const size_t N = (size_t)params->nx * (size_t)params->ny;
    const size_t sz_c = 4u * N * sizeof(float);
    const size_t sz_p = 5u * N * sizeof(float);
    const int do_evolve =
        (params->op == BM_GR_HYDRO_EVOLVE && params->n_steps > 0u);

    if (do_evolve) {
        if (sz_c + sz_p > GR_SCRATCH_MAX_TOTAL) return BM_ERR_MEMORY;
        if (![sc ensurePrivSlot:PV_A device:ctx->dev bytes:sz_c] ||
            ![sc ensurePrivSlot:PV_B device:ctx->dev bytes:sz_p]) {
            return BM_ERR_MEMORY;
        }
    }

    GrHydroP hp;
    memset(&hp, 0, sizeof hp);
    hp.nx = params->nx;
    hp.ny = params->ny;
    hp.n_steps = do_evolve ? params->n_steps : 0u;
    hp.op = (uint32_t)params->op;
    hp.bc = (uint32_t)params->bc;
    hp.mask = metric_in.buf != NULL ? 1u : 0u;
    hp.want_stats = want_stats ? 1u : 0u;
    hp.dx = params->dx;
    hp.dy = params->dy;
    hp.dt = params->dt;
    hp.gamma_eos = params->gamma_eos;
    hp.rho_floor = params->rho_floor;
    hp.p_floor = params->p_floor;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    encode_init_stat(enc, ctx->cache, sc);

    // Pass 1: Validate all inputs + initial C2P recovery
    uint32_t init_tgs = div_up((uint32_t)N, 256u);
    if (init_tgs > 256u) init_tgs = 256u;
    [enc setComputePipelineState:ctx->cache->pso[KP_HYDRO_INIT]];
    [enc setBuffer:(__bridge id<MTLBuffer>)cons_in.buf
            offset:cons_in.off
           atIndex:0u];
    bind_buf_or_dummy(enc, metric_in, ctx->cache->dummy_buf, 1u);
    [enc setBuffer:(__bridge id<MTLBuffer>)cons_out.buf
            offset:cons_out.off
           atIndex:2u];
    [enc setBuffer:(__bridge id<MTLBuffer>)prim_out.buf
            offset:prim_out.off
           atIndex:3u];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:4u];
    [enc setBytes:&hp length:sizeof hp atIndex:5u];
    [enc dispatchThreadgroups:MTLSizeMake(init_tgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (do_evolve) {
        MTLSize grid =
            MTLSizeMake(div_up(params->nx, 16u), div_up(params->ny, 16u), 1u);
        MTLSize tg = MTLSizeMake(16u, 16u, 1u);
        id<MTLBuffer> cin_b = (__bridge id<MTLBuffer>)cons_in.buf;
        size_t cin_off = cons_in.off;
        id<MTLBuffer> cout_b = (__bridge id<MTLBuffer>)cons_out.buf;
        size_t cout_off = cons_out.off;
        id<MTLBuffer> pout_b = (__bridge id<MTLBuffer>)prim_out.buf;
        size_t pout_off = prim_out.off;

        [enc setComputePipelineState:ctx->cache->pso[KP_HYDRO_STAGE]];
        for (uint32_t step = 0u; step < params->n_steps; step++) {
            id<MTLBuffer> cbase = (step == 0u) ? cin_b : cout_b;
            size_t cbase_off = (step == 0u) ? cin_off : cout_off;

            // SSP-RK2 Stage 0
            hp.stage = 0u;
            [enc setBuffer:cbase offset:cbase_off atIndex:0u];
            [enc setBuffer:cbase offset:cbase_off atIndex:1u];
            [enc setBuffer:pout_b offset:pout_off atIndex:2u];
            bind_buf_or_dummy(enc, metric_in, ctx->cache->dummy_buf, 3u);
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:4u];
            [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:5u];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:6u];
            [enc setBytes:&hp length:sizeof hp atIndex:7u];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

            // SSP-RK2 Stage 1
            hp.stage = 1u;
            [enc setBuffer:cbase offset:cbase_off atIndex:0u];
            [enc setBuffer:sc->_pv[PV_A] offset:0u atIndex:1u];
            [enc setBuffer:sc->_pv[PV_B] offset:0u atIndex:2u];
            bind_buf_or_dummy(enc, metric_in, ctx->cache->dummy_buf, 3u);
            [enc setBuffer:cout_b offset:cout_off atIndex:4u];
            [enc setBuffer:pout_b offset:pout_off atIndex:5u];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:6u];
            [enc setBytes:&hp length:sizeof hp atIndex:7u];
            [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        }
    }

    if (want_stats) {
        float dV = params->dx * (params->ny > 1u ? params->dy : 1.0f);
        uint32_t dV_bits = 0u;
        memcpy(&dV_bits, &dV, sizeof dV_bits);
        GrRedP rp_s;
        memset(&rp_s, 0, sizeof rp_s);
        rp_s.count = (uint32_t)N;
        rp_s.col_a = dV_bits;
        rp_s.mode = 3u;
        [enc setComputePipelineState:ctx->cache->pso[KP_REDUCE_STATS]];
        [enc setBuffer:(__bridge id<MTLBuffer>)cons_out.buf
                offset:cons_out.off
               atIndex:0u];
        [enc setBuffer:(__bridge id<MTLBuffer>)prim_out.buf
                offset:prim_out.off
               atIndex:1u];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2u];
        [enc setBytes:&rp_s length:sizeof rp_s atIndex:3u];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    if (summary.buf != NULL) {
        GrSumP sp;
        memset(&sp, 0, sizeof sp);
        sp.iterations = do_evolve ? params->n_steps : 0u;
        sp.c0 = params->nx;
        sp.c1 = params->ny;
        sp.c2 = (uint32_t)params->op;
        sp.c3 = (uint32_t)params->bc;
        encode_write_summary(enc, ctx->cache, sc, summary, &sp);
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_gr_hydro_f32_encode(
    bm_gpu_gr *ctx, void *cb, bm_gr_buf cons_in, bm_gr_buf metric_in,
    bm_gr_buf cons_out, bm_gr_buf prim_out, bm_gr_buf summary,
    const bm_gr_hydro_params *params)
{
    if (cb == NULL) return BM_ERR_ARG;
    bm_status st = validate_hydro_bufs(ctx, cons_in, metric_in, cons_out,
                                       prim_out, summary, params, NULL);
    if (st != BM_OK) return st;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    BmGrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = hydro_encode_core(ctx, mcb, sc, cons_in, metric_in, cons_out, prim_out,
                           summary, params, summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_gr_hydro_f32(
    bm_gpu_gr *ctx, bm_gr_buf cons_in, bm_gr_buf metric_in, bm_gr_buf cons_out,
    bm_gr_buf prim_out, const bm_gr_hydro_params *params, bm_gr_info *info)
{
    int any_priv = 0;
    bm_gr_buf null_buf = {NULL, 0u};
    bm_status st = validate_hydro_bufs(ctx, cons_in, metric_in, cons_out,
                                       prim_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_GR_CPU || ctx->mode == BM_GR_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }
    bm_gr_mode eff = ctx->mode;
    if (eff == BM_GR_AUTO || eff == BM_GR_HETERO) eff = BM_GR_GPU;
    if (eff == BM_GR_CPU) {
        return bm_cpu_gr_hydro_f32(
            shared_f32_ro(cons_in), shared_f32_ro(metric_in),
            shared_f32_rw(cons_out), shared_f32_rw(prim_out), params, info);
    }

    BmGrScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    uint64_t wt0 = bm_cpu_now_ns();
    st = hydro_encode_core(ctx, cb, sc, cons_in, metric_in, cons_out, prim_out,
                           null_buf, params, info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > GR_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double gns = (double)(bm_cpu_now_ns() - wt0);
    if (info != NULL) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }
    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    GrStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    if (gst != BM_OK) return gst;

    if (info != NULL) {
        const size_t N = (size_t)params->nx * (size_t)params->ny;
        const int do_evolve =
            (params->op == BM_GR_HYDRO_EVOLVE && params->n_steps > 0u);
        memset(info, 0, sizeof *info);
        info->gpu_items = (uint32_t)N;
        info->iterations = do_evolve ? params->n_steps : 0u;
        info->counts[0] = params->nx;
        info->counts[1] = params->ny;
        info->counts[2] = (uint32_t)params->op;
        info->counts[3] = (uint32_t)params->bc;
        info->total_value = (double)hs.total;
        info->aux_value = (double)hs.aux;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, N);
        info->output_peak = (double)hs.peak;
        info->gpu_ns = gns;
    }
    return BM_OK;
}
