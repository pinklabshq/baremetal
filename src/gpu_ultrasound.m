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
#include <time.h>

#include <baremetal/timing.h>
#include <baremetal/ultrasound.h>

#define US_HIDDEN __attribute__((visibility("hidden")))

typedef struct us_cpu_stats {
    double tot;
    double aux;
    double sc;
    double ss;
    double pk;
    uint32_t aux_count;
    uint32_t pad;
} us_cpu_stats;

// Range helpers from src/cpu_ultrasound.c. Each fills items [r0, r1) of the
// full output buffers, so the CPU share of a split writes in place.
US_HIDDEN uint32_t bm_ultrasound_pcores(void);
US_HIDDEN float bm_ultrasound_stolt_rho2(const bm_ultrasound_stolt_params *p);
US_HIDDEN void bm_ultrasound_wv_consts(const bm_ultrasound_westervelt_params *p,
                                       float k[8]);
US_HIDDEN uint32_t bm_ultrasound_doppler_basis(uint32_t n_pulses, uint32_t wall,
                                               float *basis);
US_HIDDEN void bm_ultrasound_doppler_consts(const bm_ultrasound_doppler_params *p,
                                            float k[5]);
US_HIDDEN bm_status bm_ultrasound_cpu_das_range(
    const float *iq, const float *ex, float *img, float *cf, float *bm,
    const bm_ultrasound_das_params *p, uint32_t r0, uint32_t r1,
    us_cpu_stats *out);
US_HIDDEN bm_status bm_ultrasound_cpu_cpwc_range(
    const float *iq, const float *ang, const float *ex, float *img,
    float *diag, const bm_ultrasound_cpwc_params *p, uint32_t r0, uint32_t r1,
    us_cpu_stats *out);
US_HIDDEN bm_status bm_ultrasound_cpu_stolt_range(
    const float *rf, float *img, const bm_ultrasound_stolt_params *p,
    uint32_t f0, uint32_t f1, us_cpu_stats *out);
US_HIDDEN bm_status bm_ultrasound_cpu_westervelt_range(
    const float *p_in, const float *pprev_in, const uint32_t *src_idx,
    const float *src_sig, const uint32_t *sens_idx, float *p_out,
    float *pprev_out, float *trace_out, float *diag_out,
    const bm_ultrasound_westervelt_params *p, uint32_t f0, uint32_t f1,
    us_cpu_stats *out);
US_HIDDEN bm_status bm_ultrasound_cpu_doppler_range(
    const float *iq, float *vel, float *var, float *pow, float *rr,
    const bm_ultrasound_doppler_params *p, uint32_t r0, uint32_t r1,
    us_cpu_stats *out);
US_HIDDEN bm_status bm_ultrasound_cpu_pat_range(
    const float *in, const float *xy, const float *wt, float *out,
    const bm_ultrasound_pat_params *p, uint32_t r0, uint32_t r1,
    us_cpu_stats *outst);

#define US_SPIN_TIMEOUT_NS 60000000000ull
#define US_POOL_KEEP 8u
#define US_SCRATCH_BUFS 6u
#define US_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define US_SUM_BYTES ((size_t)BM_ULTRASOUND_SUMMARY_WORDS * sizeof(uint32_t))
#define US_STAT_CHUNK 4096u
#define US_ST_NONFINITE 1u
#define US_ST_RANGE 2u

#define US_HETERO_WINDOW 64u
#define US_HETERO_ALONE_TICK 32u
#define US_HETERO_MIN_FRAC 0.10
#define US_HETERO_MAX_FRAC 0.98
#define US_HETERO_HYSTERESIS 0.03
#define US_HETERO_RATE_ALPHA 0.50
#define US_HETERO_SNAP_RATIO 1.25
#define US_HETERO_SLOTS 32u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// Device match, 4-byte alignment, bounds, and 32-bit offset wraparound.
static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

static inline int check_opt(id<MTLDevice> dev, bm_ultrasound_buf b, size_t need)
{
    if (b.buf == NULL) return 1;
    return check_range(dev, (__bridge id<MTLBuffer>)b.buf, b.off, need);
}

typedef struct us_mtl_range {
    void *buf;
    size_t off;
    size_t len;
} us_mtl_range;

static inline int mtl_overlap(us_mtl_range a, us_mtl_range b)
{
    if (a.buf == NULL || b.buf == NULL || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int any_overlap(const us_mtl_range *outs, size_t n_outs,
                       const us_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline us_mtl_range rng_of(bm_ultrasound_buf b, size_t len)
{
    us_mtl_range r = {b.buf, b.off, b.buf ? len : 0u};
    return r;
}

static inline int any_private(const bm_ultrasound_buf *b, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (b[i].buf != NULL && is_private_buf((__bridge id<MTLBuffer>)b[i].buf)) {
            return 1;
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
    if (a == BM_ERR_METAL || b == BM_ERR_METAL) return BM_ERR_METAL;
    if (a == BM_ERR_ARG || b == BM_ERR_ARG) return BM_ERR_ARG;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & US_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & US_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline double merge_ssq_rms(double a_sc, double a_ss, double c_sc,
                                   double c_ss, size_t total_n)
{
    if (total_n == 0u) return 0.0;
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

typedef struct us_out_stride {
    bm_ultrasound_buf buf;
    uint64_t item_bytes;
} us_out_stride;

// Closest interior split s in [1, total - 1] at which every active output
// starts on a 128-byte cache line, so the GPU and CPU shares never write the
// same line. 0 means none exists and the caller stays on the GPU.
static uint32_t choose_aligned_split(uint32_t total, double frac,
                                     const us_out_stride *outs, size_t n_outs)
{
    if (total <= 1u || frac <= 0.0 || frac >= 1.0) return 0u;
    for (size_t k = 0u; k < n_outs; k++) {
        if (outs[k].buf.buf == NULL || outs[k].item_bytes == 0ull) continue;
        if ((outs[k].buf.off & 127u) != 0u) return 0u;
    }
    uint32_t target = (uint32_t)(frac * (double)total + 0.5);
    if (target < 1u) target = 1u;
    if (target >= total) target = total - 1u;
    for (uint32_t dist = 0u; dist < total; dist++) {
        uint32_t cands[2] = {0u, 0u};
        uint32_t nc = 0u;
        if (dist == 0u) {
            cands[nc++] = target;
        } else {
            if (target + dist < total) cands[nc++] = target + dist;
            if (target > dist) cands[nc++] = target - dist;
        }
        if (nc == 0u) break;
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

static inline const float *f32_ro(bm_ultrasound_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline const uint32_t *u32_ro(bm_ultrasound_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const uint32_t *)((const uint8_t *)mb.contents + b.off);
}

static inline float *f32_rw(bm_ultrasound_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

static inline id<MTLBuffer> mb_of(bm_ultrasound_buf b)
{
    return (__bridge id<MTLBuffer>)b.buf;
}

// ---------------------------------------------------------------------------
// Kernel parameter blocks (mirrored in the Metal source)
// ---------------------------------------------------------------------------

typedef struct UsStatHost {
    uint32_t flags;
    uint32_t aux_bits;
    uint32_t aux_count;
    uint32_t steps;
    float tot;
    float sc;
    float ss;
    float pk;
    float pad[8];
} UsStatHost;

typedef struct StatK {
    uint32_t n_vals, cplx, n_parts, chunk;
} StatK;

typedef struct DasK {
    uint32_t r0, r1, n_elem, n_samp;
    uint32_t nz, nx, apod, interp;
    uint32_t flags, has_cf, has_bm, pad0;
    float c, fs, t0, f_demod;
    float z0, dz, x0, dx;
    float f_number, alpha, ref, dr;
} DasK;

typedef struct CpwcK {
    uint32_t r0, r1, n_angles, n_elem;
    uint32_t n_samp, nz, nx, apod;
    uint32_t interp, sub, has_diag, pad0;
    float c, fs, t0, f_demod;
    float z0, dz, x0, dx;
    float f_number, alpha, loading, pad1;
} CpwcK;

typedef struct StoltK {
    uint32_t f0, f1, nt, nx;
    uint32_t lt, lx, interp, flags;
    uint32_t rows, pad0, pad1, pad2;
    float rho2, scale, pad3, pad4;
} StoltK;

typedef struct WvK {
    uint32_t nz, nx, n_steps, n_src;
    uint32_t n_sens, sponge, step, has_delta;
    uint32_t f_count, has_trace, which, has_diag;
    float k[8];
    float sponge_strength, pad1, pad2, pad3;
} WvK;

typedef struct DopK {
    uint32_t p0, p1, n_pulses, nb;
    uint32_t has_var, has_pow, has_r, pad0;
    float k[5];
    float pad1[3];
} DopK;

typedef struct PatK {
    uint32_t r0, r1, n_sensors, n_t;
    uint32_t ny, nx, mode, has_w;
    float c, fs, t0, inv_c;
    float inv_fs, x0, dx, y0;
    float dy, pad0, pad1, pad2;
} PatK;

_Static_assert(sizeof(UsStatHost) == 64u, "UsStat layout");
_Static_assert(sizeof(DasK) == 96u, "DasK layout");
_Static_assert(sizeof(CpwcK) == 96u, "CpwcK layout");
_Static_assert(sizeof(StoltK) == 64u, "StoltK layout");
_Static_assert(sizeof(WvK) == 96u, "WvK layout");
_Static_assert(sizeof(DopK) == 64u, "DopK layout");
_Static_assert(sizeof(PatK) == 80u, "PatK layout");

// ---------------------------------------------------------------------------
// Metal source, compiled at run time with MTLMathModeSafe
// ---------------------------------------------------------------------------

static NSString *us_metal_source_a(void)
{
    return @""
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "#pragma clang fp contract(off)\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE = 2u;\n"
        "constant uint STAT_TG = 256u;\n"
        "constant uint STAT_CHUNK = 4096u;\n"
        "\n"
        "struct UsStat {\n"
        "    atomic_uint flags;\n"
        "    atomic_uint aux_bits;\n"
        "    atomic_uint aux_count;\n"
        "    uint steps;\n"
        "    float tot;\n"
        "    float sc;\n"
        "    float ss;\n"
        "    float pk;\n"
        "    float pad[8];\n"
        "};\n"
        "\n"
        "struct StatK {\n"
        "    uint n_vals, cplx, n_parts, chunk;\n"
        "};\n"
        "\n"
        "struct DasK {\n"
        "    uint r0, r1, n_elem, n_samp;\n"
        "    uint nz, nx, apod, interp;\n"
        "    uint flags, has_cf, has_bm, pad0;\n"
        "    float c, fs, t0, f_demod;\n"
        "    float z0, dz, x0, dx;\n"
        "    float f_number, alpha, ref, dr;\n"
        "};\n"
        "\n"
        "struct CpwcK {\n"
        "    uint r0, r1, n_angles, n_elem;\n"
        "    uint n_samp, nz, nx, apod;\n"
        "    uint interp, sub, has_diag, pad0;\n"
        "    float c, fs, t0, f_demod;\n"
        "    float z0, dz, x0, dx;\n"
        "    float f_number, alpha, loading, pad1;\n"
        "};\n"
        "\n"
        "struct StoltK {\n"
        "    uint f0, f1, nt, nx;\n"
        "    uint lt, lx, interp, flags;\n"
        "    uint rows, pad0, pad1, pad2;\n"
        "    float rho2, scale, pad3, pad4;\n"
        "};\n"
        "\n"
        "struct WvK {\n"
        "    uint nz, nx, n_steps, n_src;\n"
        "    uint n_sens, sponge, step, has_delta;\n"
        "    uint f_count, has_trace, which, has_diag;\n"
        "    float k0, k1, k2, k3, k4, k5, k6, k7;\n"
        "    float sponge_strength, pad1, pad2, pad3;\n"
        "};\n"
        "\n"
        "struct DopK {\n"
        "    uint p0, p1, n_pulses, nb;\n"
        "    uint has_var, has_pow, has_r, pad0;\n"
        "    float k0, k1, k2, k3;\n"
        "    float k4, pad1, pad2, pad3;\n"
        "};\n"
        "\n"
        "struct PatK {\n"
        "    uint r0, r1, n_sensors, n_t;\n"
        "    uint ny, nx, mode, has_w;\n"
        "    float c, fs, t0, inv_c;\n"
        "    float inv_fs, x0, dx, y0;\n"
        "    float dy, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "inline void st_flag(device UsStat *st, uint bit) {\n"
        "    atomic_fetch_or_explicit(&st->flags, bit, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "inline void st_aux_max(device UsStat *st, float v) {\n"
        "    if (v > 0.0f && isfinite(v)) {\n"
        "        atomic_fetch_max_explicit(&st->aux_bits, as_type<uint>(v), memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "inline void st_aux_count(device UsStat *st) {\n"
        "    atomic_fetch_add_explicit(&st->aux_count, 1u, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "inline void us_sincos_cyc(float cyc, thread float &s_out, thread float &c_out) {\n"
        "    float red = cyc - rint(cyc);\n"
        "    float q = rint(red * 4.0f);\n"
        "    float r = red - q * 0.25f;\n"
        "    float x = r * 6.28318530717958647692f;\n"
        "    float x2 = x * x;\n"
        "    float sp = -2.50521083854417187751e-8f;\n"
        "    sp = sp * x2 + 2.75573192239858906526e-6f;\n"
        "    sp = sp * x2 - 1.98412698412698412698e-4f;\n"
        "    sp = sp * x2 + 8.33333333333333333333e-3f;\n"
        "    sp = sp * x2 - 1.66666666666666666667e-1f;\n"
        "    float sn = x + (x * x2) * sp;\n"
        "    float cp = -2.75573192239858906526e-7f;\n"
        "    cp = cp * x2 + 2.48015873015873015873e-5f;\n"
        "    cp = cp * x2 - 1.38888888888888888889e-3f;\n"
        "    cp = cp * x2 + 4.16666666666666666667e-2f;\n"
        "    cp = cp * x2 - 0.5f;\n"
        "    float cs = 1.0f + x2 * cp;\n"
        "    int qi = isfinite(q) ? (int(q) & 3) : 0;\n"
        "    float so = sn, co = cs;\n"
        "    if (qi == 1) { so = cs; co = -sn; }\n"
        "    else if (qi == 2) { so = -sn; co = -cs; }\n"
        "    else if (qi == 3) { so = -cs; co = sn; }\n"
        "    s_out = so;\n"
        "    c_out = co;\n"
        "}\n"
        "\n"
        "inline float us_cabs(float re, float im) {\n"
        "    float ar = fabs(re), ai = fabs(im);\n"
        "    float m = ar > ai ? ar : ai;\n"
        "    if (!isfinite(re) || !isfinite(im)) return INFINITY;\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    float a = precise::divide(ar, m), b = precise::divide(ai, m);\n"
        "    return m * precise::sqrt(a * a + b * b);\n"
        "}\n"
        "\n"
        "inline void ssq_add(thread float &sc, thread float &ss, float v) {\n"
        "    float av = fabs(v);\n"
        "    if (av == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = av; ss = 1.0f; }\n"
        "    else if (av <= sc) { float r = precise::divide(av, sc); ss += r * r; }\n"
        "    else { float r = precise::divide(sc, av); ss = 1.0f + ss * (r * r); sc = av; }\n"
        "}\n"
        "\n"
        "inline void ssq_merge(thread float &sc, thread float &ss, float bsc, float bss) {\n"
        "    if (bsc == 0.0f) return;\n"
        "    if (sc == 0.0f) { sc = bsc; ss = bss; }\n"
        "    else if (bsc <= sc) { float r = precise::divide(bsc, sc); ss += bss * (r * r); }\n"
        "    else { float r = precise::divide(sc, bsc); ss = bss + ss * (r * r); sc = bsc; }\n"
        "}\n"
        "\n"
        "inline void us_neumaier(thread float &s, thread float &c, float v) {\n"
        "    float t = s + v;\n"
        "    if (fabs(s) >= fabs(v)) c = c + ((s - t) + v);\n"
        "    else c = c + ((v - t) + s);\n"
        "    s = t;\n"
        "}\n"
        "\n"
        "inline float us_apod_weight(uint apod, float u, float alpha) {\n"
        "    if (apod == 1u) {\n"
        "        float sn, cs;\n"
        "        us_sincos_cyc(0.5f * u, sn, cs);\n"
        "        return 0.5f + 0.5f * cs;\n"
        "    }\n"
        "    if (apod == 2u) {\n"
        "        float au = fabs(u);\n"
        "        float flat = 1.0f - alpha;\n"
        "        if (au <= flat || alpha == 0.0f) return 1.0f;\n"
        "        float sn, cs;\n"
        "        us_sincos_cyc(0.5f * precise::divide(au - flat, alpha), sn, cs);\n"
        "        return 0.5f + 0.5f * cs;\n"
        "    }\n"
        "    return 1.0f;\n"
        "}\n"
        "\n"
        "inline bool us_sample_iq(device const float *ch, uint n_samp, uint interp, float s,\n"
        "                         thread float &vr, thread float &vi) {\n"
        "    if (interp == 1u) {\n"
        "        if (!(s >= 1.0f) || !(s < float(n_samp - 2u))) return false;\n"
        "        float fl = floor(s);\n"
        "        uint i0 = uint(fl);\n"
        "        float f = s - fl;\n"
        "        float wm = ((-0.5f * f + 1.0f) * f - 0.5f) * f;\n"
        "        float w0 = (1.5f * f - 2.5f) * (f * f) + 1.0f;\n"
        "        float w1 = ((-1.5f * f + 2.0f) * f + 0.5f) * f;\n"
        "        float w2 = (0.5f * f - 0.5f) * (f * f);\n"
        "        device const float *q = ch + 2u * (i0 - 1u);\n"
        "        vr = ((wm * q[0] + w0 * q[2]) + w1 * q[4]) + w2 * q[6];\n"
        "        vi = ((wm * q[1] + w0 * q[3]) + w1 * q[5]) + w2 * q[7];\n"
        "        return true;\n"
        "    }\n"
        "    if (!(s >= 0.0f) || !(s < float(n_samp - 1u))) return false;\n"
        "    float fl = floor(s);\n"
        "    uint i0 = uint(fl);\n"
        "    float f = s - fl;\n"
        "    device const float *q = ch + 2u * i0;\n"
        "    vr = q[0] + f * (q[2] - q[0]);\n"
        "    vi = q[1] + f * (q[3] - q[1]);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "inline float us_db_clamp(float mag, float ref, float dr, float scale) {\n"
        "    if (!(mag > 0.0f)) return -dr;\n"
        "    float db = scale * precise::log10(precise::divide(mag, ref));\n"
        "    if (db < -dr) db = -dr;\n"
        "    return db;\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// Statistics over the primary output and the summary words\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "kernel void k_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                       constant uint &n [[buffer(1)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void k_copy_f32(device const float *src [[buffer(0)]],\n"
        "                       device float *dst [[buffer(1)]],\n"
        "                       constant uint &n [[buffer(2)]],\n"
        "                       uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) dst[gid] = src[gid];\n"
        "}\n"
        "\n"
        "kernel void k_stats_part(device const float *v [[buffer(0)]],\n"
        "                         device float *part [[buffer(1)]],\n"
        "                         constant StatK &p [[buffer(2)]],\n"
        "                         uint lid [[thread_position_in_threadgroup]],\n"
        "                         uint tg [[threadgroup_position_in_grid]],\n"
        "                         uint sl [[thread_index_in_simdgroup]],\n"
        "                         uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup atomic_uint tg_skip;\n"
        "    threadgroup float s_tot[8], s_pk[8], s_sc[STAT_TG], s_ss[STAT_TG];\n"
        "    if (lid == 0u) atomic_store_explicit(&tg_skip, (tg >= p.n_parts ? 1u : 0u), memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_skip, memory_order_relaxed) != 0u) return;\n"
        "    uint b0 = tg * p.chunk;\n"
        "    uint b1 = min(b0 + p.chunk, p.n_vals);\n"
        "    float tot = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint i = b0 + lid; i < b1; i += STAT_TG) {\n"
        "        float a;\n"
        "        if (p.cplx != 0u) {\n"
        "            float re = v[2u * i], im = v[2u * i + 1u];\n"
        "            a = us_cabs(re, im);\n"
        "            ssq_add(sc, ss, re);\n"
        "            ssq_add(sc, ss, im);\n"
        "        } else {\n"
        "            float re = v[i];\n"
        "            a = fabs(re);\n"
        "            ssq_add(sc, ss, re);\n"
        "        }\n"
        "        tot += a;\n"
        "        if (a > pk) pk = a;\n"
        "    }\n"
        "    float gt = simd_sum(tot);\n"
        "    float gp = simd_max(pk);\n"
        "    if (sl == 0u) { s_tot[sg] = gt; s_pk[sg] = gp; }\n"
        "    s_sc[lid] = sc;\n"
        "    s_ss[lid] = ss;\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float t = 0.0f, m = 0.0f, fsc = 0.0f, fss = 0.0f;\n"
        "        for (uint k = 0u; k < STAT_TG / 32u; k++) {\n"
        "            t += s_tot[k];\n"
        "            if (s_pk[k] > m) m = s_pk[k];\n"
        "        }\n"
        "        for (uint k = 0u; k < STAT_TG; k++) ssq_merge(fsc, fss, s_sc[k], s_ss[k]);\n"
        "        part[4u * tg] = t;\n"
        "        part[4u * tg + 1u] = fsc;\n"
        "        part[4u * tg + 2u] = fss;\n"
        "        part[4u * tg + 3u] = m;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stats_final(device const float *part [[buffer(0)]],\n"
        "                          device UsStat *st [[buffer(1)]],\n"
        "                          constant StatK &p [[buffer(2)]],\n"
        "                          uint lid [[thread_position_in_threadgroup]],\n"
        "                          uint sl [[thread_index_in_simdgroup]],\n"
        "                          uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float s_tot[8], s_pk[8], s_sc[STAT_TG], s_ss[STAT_TG];\n"
        "    float tot = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint i = lid; i < p.n_parts; i += STAT_TG) {\n"
        "        tot += part[4u * i];\n"
        "        ssq_merge(sc, ss, part[4u * i + 1u], part[4u * i + 2u]);\n"
        "        if (part[4u * i + 3u] > pk) pk = part[4u * i + 3u];\n"
        "    }\n"
        "    float gt = simd_sum(tot);\n"
        "    float gp = simd_max(pk);\n"
        "    if (sl == 0u) { s_tot[sg] = gt; s_pk[sg] = gp; }\n"
        "    s_sc[lid] = sc;\n"
        "    s_ss[lid] = ss;\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float t = 0.0f, m = 0.0f, fsc = 0.0f, fss = 0.0f;\n"
        "        for (uint k = 0u; k < STAT_TG / 32u; k++) {\n"
        "            t += s_tot[k];\n"
        "            if (s_pk[k] > m) m = s_pk[k];\n"
        "        }\n"
        "        for (uint k = 0u; k < STAT_TG; k++) ssq_merge(fsc, fss, s_sc[k], s_ss[k]);\n"
        "        st->tot = t;\n"
        "        st->sc = fsc;\n"
        "        st->ss = fss;\n"
        "        st->pk = m;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_write_summary(device UsStat *st [[buffer(0)]],\n"
        "                            device uint *summary [[buffer(1)]],\n"
        "                            constant uint2 &meta [[buffer(2)]]) {\n"
        "    uint fl = atomic_load_explicit(&st->flags, memory_order_relaxed);\n"
        "    float code = (fl & ST_NONFINITE) != 0u ? 1.0f : ((fl & ST_RANGE) != 0u ? 2.0f : 0.0f);\n"
        "    float rms = 0.0f;\n"
        "    if (meta.y > 0u && st->sc > 0.0f && isfinite(st->sc) && isfinite(st->ss)) {\n"
        "        rms = st->sc * precise::sqrt(precise::divide(st->ss, float(meta.y)));\n"
        "    }\n"
        "    summary[0] = as_type<uint>(st->tot);\n"
        "    summary[1] = atomic_load_explicit(&st->aux_bits, memory_order_relaxed);\n"
        "    summary[2] = as_type<uint>(st->pk);\n"
        "    summary[3] = as_type<uint>(code);\n"
        "    summary[4] = meta.x;\n"
        "    summary[5] = atomic_load_explicit(&st->aux_count, memory_order_relaxed);\n"
        "    summary[6] = st->steps;\n"
        "    summary[7] = 0u;\n"
        "    summary[8] = as_type<uint>(st->sc);\n"
        "    summary[9] = as_type<uint>(st->ss);\n"
        "    summary[10] = as_type<uint>(rms);\n"
        "    summary[11] = fl;\n"
        "}\n"
        "\n"
        "kernel void k_set_steps(device UsStat *st [[buffer(0)]],\n"
        "                        constant uint &steps [[buffer(1)]]) {\n"
        "    st->steps = steps;\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// 1. Delay-and-sum with coherence factor (one thread per pixel)\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "kernel void k_das(device const float *iq [[buffer(0)]],\n"
        "                  device const float *ex [[buffer(1)]],\n"
        "                  device float *img [[buffer(2)]],\n"
        "                  device float *cf_out [[buffer(3)]],\n"
        "                  device float *bm_out [[buffer(4)]],\n"
        "                  device UsStat *st [[buffer(5)]],\n"
        "                  constant DasK &p [[buffer(6)]],\n"
        "                  uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint ix = gid.x, row = p.r0 + gid.y;\n"
        "    if (ix >= p.nx || row >= p.r1) return;\n"
        "    uint f = row / p.nz, iz = row % p.nz;\n"
        "    device const float *iq_f = iq + size_t(f) * size_t(p.n_elem) * size_t(p.n_samp) * 2u;\n"
        "    float zf = p.z0 + float(iz) * p.dz;\n"
        "    float xf = p.x0 + float(ix) * p.dx;\n"
        "    float half_ap = p.f_number > 0.0f ? precise::divide(zf, 2.0f * p.f_number) : 0.0f;\n"
        "    float yr = 0.0f, yi = 0.0f, ws = 0.0f, cr = 0.0f, ci = 0.0f, pw = 0.0f;\n"
        "    uint m = 0u;\n"
        "    bool bad = false;\n"
        "    for (uint e = 0u; e < p.n_elem; e++) {\n"
        "        if (!isfinite(ex[e])) { bad = true; continue; }\n"
        "        float ddx = xf - ex[e];\n"
        "        float u = 0.0f;\n"
        "        if (p.f_number > 0.0f) {\n"
        "            if (fabs(ddx) > half_ap) continue;\n"
        "            u = half_ap > 0.0f ? precise::divide(ddx, half_ap) : 0.0f;\n"
        "        }\n"
        "        float r = precise::sqrt(ddx * ddx + zf * zf);\n"
        "        float tau = precise::divide(zf + r, p.c);\n"
        "        float s = (tau - p.t0) * p.fs;\n"
        "        if (!isfinite(s)) { bad = true; continue; }\n"
        "        float vr = 0.0f, vi = 0.0f;\n"
        "        if (!us_sample_iq(iq_f + size_t(e) * size_t(p.n_samp) * 2u, p.n_samp, p.interp, s, vr, vi)) continue;\n"
        "        if (!isfinite(vr) || !isfinite(vi)) { bad = true; continue; }\n"
        "        float sn, cs;\n"
        "        us_sincos_cyc(p.f_demod * tau, sn, cs);\n"
        "        float qr = vr * cs - vi * sn;\n"
        "        float qi = vr * sn + vi * cs;\n"
        "        float w = us_apod_weight(p.apod, u, p.alpha);\n"
        "        yr = yr + w * qr;\n"
        "        yi = yi + w * qi;\n"
        "        ws = ws + w;\n"
        "        cr = cr + qr;\n"
        "        ci = ci + qi;\n"
        "        pw = pw + (qr * qr + qi * qi);\n"
        "        m++;\n"
        "    }\n"
        "    float outr = 0.0f, outi = 0.0f, cf = 0.0f;\n"
        "    if (ws > 0.0f) {\n"
        "        outr = precise::divide(yr, ws);\n"
        "        outi = precise::divide(yi, ws);\n"
        "    }\n"
        "    if (m > 0u && pw > 0.0f) {\n"
        "        cf = precise::divide(cr * cr + ci * ci, float(m) * pw);\n"
        "        if (cf > 1.0f) cf = 1.0f;\n"
        "    }\n"
        "    if ((p.flags & 1u) != 0u) {\n"
        "        outr = outr * cf;\n"
        "        outi = outi * cf;\n"
        "    }\n"
        "    size_t o = size_t(row) * size_t(p.nx) + ix;\n"
        "    img[2u * o] = outr;\n"
        "    img[2u * o + 1u] = outi;\n"
        "    if (p.has_cf != 0u) cf_out[o] = cf;\n"
        "    if (p.has_bm != 0u) {\n"
        "        float bmv = us_db_clamp(us_cabs(outr, outi), p.ref, p.dr, 20.0f);\n"
        "        bm_out[o] = bmv;\n"
        "        if (!isfinite(bmv)) bad = true;\n"
        "    }\n"
        "    if (bad || !isfinite(outr) || !isfinite(outi) || !isfinite(cf)) st_flag(st, ST_NONFINITE);\n"
        "    if (m == 0u) st_aux_count(st);\n"
        "    st_aux_max(st, cf);\n"
        "}\n"
        "\n";
}

static NSString *us_metal_source_b(void)
{
    return @""
        "// ---------------------------------------------------------------------------\n"
        "// 2. Coherent plane-wave compounding\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "kernel void k_cpwc_das(device const float *iq [[buffer(0)]],\n"
        "                       device const float *ang [[buffer(1)]],\n"
        "                       device const float *ex [[buffer(2)]],\n"
        "                       device float *img [[buffer(3)]],\n"
        "                       device float *diag [[buffer(4)]],\n"
        "                       device UsStat *st [[buffer(5)]],\n"
        "                       constant CpwcK &p [[buffer(6)]],\n"
        "                       uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint ix = gid.x, row = p.r0 + gid.y;\n"
        "    if (ix >= p.nx || row >= p.r1) return;\n"
        "    uint f = row / p.nz, iz = row % p.nz;\n"
        "    size_t chs = size_t(p.n_samp) * 2u;\n"
        "    device const float *iq_f = iq + size_t(f) * size_t(p.n_angles) * size_t(p.n_elem) * chs;\n"
        "    float zf = p.z0 + float(iz) * p.dz;\n"
        "    float xf = p.x0 + float(ix) * p.dx;\n"
        "    float half_ap = p.f_number > 0.0f ? precise::divide(zf, 2.0f * p.f_number) : 0.0f;\n"
        "    float tr = 0.0f, ti = 0.0f;\n"
        "    uint m = 0u;\n"
        "    bool bad = false;\n"
        "    for (uint a = 0u; a < p.n_angles; a++) {\n"
        "        float sa, ca;\n"
        "        us_sincos_cyc(ang[a] * 0.159154943091895335769f, sa, ca);\n"
        "        if (!isfinite(ang[a])) bad = true;\n"
        "        else if (!(fabs(ang[a]) < 1.5707963f)) st_flag(st, ST_RANGE);\n"
        "        device const float *iq_a = iq_f + size_t(a) * size_t(p.n_elem) * chs;\n"
        "        float txd = zf * ca + xf * sa;\n"
        "        float yr = 0.0f, yi = 0.0f, ws = 0.0f;\n"
        "        for (uint e = 0u; e < p.n_elem; e++) {\n"
        "            if (!isfinite(ex[e])) { bad = true; continue; }\n"
        "            float ddx = xf - ex[e];\n"
        "            float u = 0.0f;\n"
        "            if (p.f_number > 0.0f) {\n"
        "                if (fabs(ddx) > half_ap) continue;\n"
        "                u = half_ap > 0.0f ? precise::divide(ddx, half_ap) : 0.0f;\n"
        "            }\n"
        "            float r = precise::sqrt(ddx * ddx + zf * zf);\n"
        "            float tau = precise::divide(txd + r, p.c);\n"
        "            float s = (tau - p.t0) * p.fs;\n"
        "            if (!isfinite(s)) { bad = true; continue; }\n"
        "            float vr = 0.0f, vi = 0.0f;\n"
        "            if (!us_sample_iq(iq_a + size_t(e) * chs, p.n_samp, p.interp, s, vr, vi)) continue;\n"
        "            if (!isfinite(vr) || !isfinite(vi)) { bad = true; continue; }\n"
        "            float sn, cs;\n"
        "            us_sincos_cyc(p.f_demod * tau, sn, cs);\n"
        "            float qr = vr * cs - vi * sn;\n"
        "            float qi = vr * sn + vi * cs;\n"
        "            float w = us_apod_weight(p.apod, u, p.alpha);\n"
        "            yr = yr + w * qr;\n"
        "            yi = yi + w * qi;\n"
        "            ws = ws + w;\n"
        "            m++;\n"
        "        }\n"
        "        if (ws > 0.0f) {\n"
        "            tr = tr + precise::divide(yr, ws);\n"
        "            ti = ti + precise::divide(yi, ws);\n"
        "        }\n"
        "    }\n"
        "    size_t o = size_t(row) * size_t(p.nx) + ix;\n"
        "    img[2u * o] = tr;\n"
        "    img[2u * o + 1u] = ti;\n"
        "    if (p.has_diag != 0u) {\n"
        "        diag[4u * o] = float(m);\n"
        "        diag[4u * o + 1u] = 0.0f;\n"
        "        diag[4u * o + 2u] = 0.0f;\n"
        "        diag[4u * o + 3u] = 0.0f;\n"
        "    }\n"
        "    if (bad) st_flag(st, ST_NONFINITE);\n"
        "    if (!isfinite(tr) || !isfinite(ti)) st_flag(st, ST_NONFINITE);\n"
        "    if (m == 0u) st_aux_count(st);\n"
        "}\n"
        "\n"
        "constant uint MV_TG = 4u;\n"
        "constant uint MV_X = 512u;\n"
        "constant uint MV_G = 512u;\n"
        "\n"
        "// Capon solve on the angle-summed channel vector held in threadgroup memory.\n"
        "inline bool mvdr_solve(threadgroup float *x, uint ne, uint L, float loading,\n"
        "                       threadgroup float *g, threadgroup float *wv,\n"
        "                       thread float &yr_o, thread float &yi_o, thread float4 &dg,\n"
        "                       thread bool &bad) {\n"
        "    uint K = ne - L + 1u;\n"
        "    float invk = precise::divide(1.0f, float(K));\n"
        "    for (uint jj = 0u; jj < L; jj++) {\n"
        "        float sr = 0.0f, si = 0.0f;\n"
        "        for (uint k = 0u; k < K; k++) {\n"
        "            float ar = x[2u * k], ai = x[2u * k + 1u];\n"
        "            float br = x[2u * (k + jj)], bi = x[2u * (k + jj) + 1u];\n"
        "            sr = sr + (ar * br + ai * bi);\n"
        "            si = si + (ai * br - ar * bi);\n"
        "        }\n"
        "        g[2u * jj] = sr;\n"
        "        g[2u * jj + 1u] = si;\n"
        "    }\n"
        "    for (uint i = 0u; i + 1u < L; i++) {\n"
        "        for (uint jj = i; jj + 1u < L; jj++) {\n"
        "            float xr = x[2u * i], xi = x[2u * i + 1u];\n"
        "            float yr = x[2u * jj], yi = x[2u * jj + 1u];\n"
        "            float ur = x[2u * (K + i)], ui = x[2u * (K + i) + 1u];\n"
        "            float vr = x[2u * (K + jj)], vi = x[2u * (K + jj) + 1u];\n"
        "            float dr = (ur * vr + ui * vi) - (xr * yr + xi * yi);\n"
        "            float di = (ui * vr - ur * vi) - (xi * yr - xr * yi);\n"
        "            uint s0 = i * L + jj, s1 = (i + 1u) * L + jj + 1u;\n"
        "            g[2u * s1] = g[2u * s0] + dr;\n"
        "            g[2u * s1 + 1u] = g[2u * s0 + 1u] + di;\n"
        "        }\n"
        "    }\n"
        "    float tr = 0.0f, sum_r = 0.0f;\n"
        "    for (uint i = 0u; i < L; i++) {\n"
        "        for (uint jj = i; jj < L; jj++) {\n"
        "            uint s = i * L + jj;\n"
        "            g[2u * s] = g[2u * s] * invk;\n"
        "            g[2u * s + 1u] = g[2u * s + 1u] * invk;\n"
        "            sum_r = sum_r + (jj == i ? g[2u * s] : 2.0f * g[2u * s]);\n"
        "        }\n"
        "        tr = tr + g[2u * (i * L + i)];\n"
        "    }\n"
        "    float sr = 0.0f, si = 0.0f;\n"
        "    for (uint k = 0u; k < K; k++) {\n"
        "        sr = sr + x[2u * k];\n"
        "        si = si + x[2u * k + 1u];\n"
        "    }\n"
        "    float lam = loading * precise::divide(tr, float(L));\n"
        "    if (!isfinite(tr) || !isfinite(sum_r)) bad = true;\n"
        "    bool ok = tr > 0.0f && isfinite(tr);\n"
        "    if (ok) {\n"
        "        for (uint i = 0u; i < L; i++) g[2u * (i * L + i)] += lam;\n"
        "        for (uint c = 0u; c < L && ok; c++) {\n"
        "            float d = g[2u * (c * L + c)];\n"
        "            for (uint k = 0u; k < c; k++) {\n"
        "                float gr = g[2u * (c * L + k)], gi = g[2u * (c * L + k) + 1u];\n"
        "                d = d - (gr * gr + gi * gi);\n"
        "            }\n"
        "            if (!(d > 0.0f) || !isfinite(d)) { ok = false; break; }\n"
        "            float gd = precise::sqrt(d);\n"
        "            g[2u * (c * L + c)] = gd;\n"
        "            g[2u * (c * L + c) + 1u] = 0.0f;\n"
        "            for (uint i = c + 1u; i < L; i++) {\n"
        "                float ar = g[2u * (c * L + i)], ai = -g[2u * (c * L + i) + 1u];\n"
        "                for (uint k = 0u; k < c; k++) {\n"
        "                    float pr = g[2u * (i * L + k)], pi = g[2u * (i * L + k) + 1u];\n"
        "                    float qr = g[2u * (c * L + k)], qi = g[2u * (c * L + k) + 1u];\n"
        "                    ar = ar - (pr * qr + pi * qi);\n"
        "                    ai = ai - (pi * qr - pr * qi);\n"
        "                }\n"
        "                g[2u * (i * L + c)] = precise::divide(ar, gd);\n"
        "                g[2u * (i * L + c) + 1u] = precise::divide(ai, gd);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float wsr = 0.0f, wsi = 0.0f, q1 = 0.0f, q2 = 0.0f;\n"
        "    if (ok) {\n"
        "        for (uint i = 0u; i < L; i++) {\n"
        "            float ar = 1.0f, ai = 0.0f;\n"
        "            for (uint k = 0u; k < i; k++) {\n"
        "                float gr = g[2u * (i * L + k)], gi = g[2u * (i * L + k) + 1u];\n"
        "                float ur = wv[2u * k], ui = wv[2u * k + 1u];\n"
        "                ar = ar - (gr * ur - gi * ui);\n"
        "                ai = ai - (gr * ui + gi * ur);\n"
        "            }\n"
        "            float gd = g[2u * (i * L + i)];\n"
        "            wv[2u * i] = precise::divide(ar, gd);\n"
        "            wv[2u * i + 1u] = precise::divide(ai, gd);\n"
        "        }\n"
        "        for (uint ii = L; ii-- > 0u;) {\n"
        "            float ar = wv[2u * ii], ai = wv[2u * ii + 1u];\n"
        "            for (uint k = ii + 1u; k < L; k++) {\n"
        "                float gr = g[2u * (k * L + ii)], gi = -g[2u * (k * L + ii) + 1u];\n"
        "                float ur = wv[2u * k], ui = wv[2u * k + 1u];\n"
        "                ar = ar - (gr * ur - gi * ui);\n"
        "                ai = ai - (gr * ui + gi * ur);\n"
        "            }\n"
        "            float gd = g[2u * (ii * L + ii)];\n"
        "            wv[2u * ii] = precise::divide(ar, gd);\n"
        "            wv[2u * ii + 1u] = precise::divide(ai, gd);\n"
        "        }\n"
        "        float dr = 0.0f, di = 0.0f;\n"
        "        for (uint i = 0u; i < L; i++) {\n"
        "            dr = dr + wv[2u * i];\n"
        "            di = di + wv[2u * i + 1u];\n"
        "        }\n"
        "        float den = dr * dr + di * di;\n"
        "        if (!(den > 0.0f) || !isfinite(den)) ok = false;\n"
        "        if (ok) {\n"
        "            for (uint i = 0u; i < L; i++) {\n"
        "                float ar = wv[2u * i], ai = wv[2u * i + 1u];\n"
        "                wv[2u * i] = precise::divide(ar * dr + ai * di, den);\n"
        "                wv[2u * i + 1u] = precise::divide(ai * dr - ar * di, den);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (!ok) {\n"
        "        for (uint i = 0u; i < L; i++) {\n"
        "            wv[2u * i] = precise::divide(1.0f, float(L));\n"
        "            wv[2u * i + 1u] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    {\n"
        "        float s0 = 0.0f, c0 = 0.0f, s1 = 0.0f, c1 = 0.0f;\n"
        "        for (uint i = 0u; i < L; i++) {\n"
        "            us_neumaier(s0, c0, wv[2u * i]);\n"
        "            us_neumaier(s1, c1, wv[2u * i + 1u]);\n"
        "        }\n"
        "        wv[0] = wv[0] - ((s0 + c0) - 1.0f);\n"
        "        wv[1] = wv[1] - (s1 + c1);\n"
        "        s0 = 0.0f; c0 = 0.0f; s1 = 0.0f; c1 = 0.0f;\n"
        "        for (uint i = 0u; i < L; i++) {\n"
        "            us_neumaier(s0, c0, wv[2u * i]);\n"
        "            us_neumaier(s1, c1, wv[2u * i + 1u]);\n"
        "        }\n"
        "        wsr = s0 + c0;\n"
        "        wsi = s1 + c1;\n"
        "    }\n"
        "    float yr = 0.0f, yi = 0.0f;\n"
        "    float pr = sr, pi = si;\n"
        "    for (uint i = 0u; i < L; i++) {\n"
        "        float ar = wv[2u * i], ai = wv[2u * i + 1u];\n"
        "        yr = yr + (ar * pr + ai * pi);\n"
        "        yi = yi + (ar * pi - ai * pr);\n"
        "        if (i + 1u < L) {\n"
        "            pr = (pr - x[2u * i]) + x[2u * (K + i)];\n"
        "            pi = (pi - x[2u * i + 1u]) + x[2u * (K + i) + 1u];\n"
        "        }\n"
        "    }\n"
        "    if (ok) {\n"
        "        float nw = 0.0f;\n"
        "        for (uint i = 0u; i < L; i++) {\n"
        "            float vr = 0.0f, vi = 0.0f;\n"
        "            for (uint k = i; k < L; k++) {\n"
        "                float gr = g[2u * (k * L + i)], gi = -g[2u * (k * L + i) + 1u];\n"
        "                float ar = wv[2u * k], ai = wv[2u * k + 1u];\n"
        "                vr = vr + (gr * ar - gi * ai);\n"
        "                vi = vi + (gr * ai + gi * ar);\n"
        "            }\n"
        "            q1 = q1 + (vr * vr + vi * vi);\n"
        "            nw = nw + (wv[2u * i] * wv[2u * i] + wv[2u * i + 1u] * wv[2u * i + 1u]);\n"
        "        }\n"
        "        q1 = q1 - lam * nw;\n"
        "        if (q1 < 0.0f) q1 = 0.0f;\n"
        "    } else {\n"
        "        q1 = precise::divide(sum_r, float(L * L));\n"
        "    }\n"
        "    q2 = precise::divide(sum_r, float(L * L));\n"
        "    yr_o = yr * invk;\n"
        "    yi_o = yi * invk;\n"
        "    dg = float4(wsr, wsi, q1, q2);\n"
        "    return ok;\n"
        "}\n"
        "\n"
        "kernel void k_cpwc_mvdr(device const float *iq [[buffer(0)]],\n"
        "                        device const float *ang [[buffer(1)]],\n"
        "                        device const float *ex [[buffer(2)]],\n"
        "                        device float *img [[buffer(3)]],\n"
        "                        device float *diag [[buffer(4)]],\n"
        "                        device UsStat *st [[buffer(5)]],\n"
        "                        constant CpwcK &p [[buffer(6)]],\n"
        "                        uint lid [[thread_position_in_threadgroup]],\n"
        "                        uint tg [[threadgroup_position_in_grid]]) {\n"
        "    threadgroup float tg_x[MV_TG * MV_X];\n"
        "    threadgroup float tg_g[MV_TG * MV_G];\n"
        "    threadgroup float tg_w[MV_TG * 32u];\n"
        "    uint pix = tg * MV_TG + lid;\n"
        "    uint npix = (p.r1 - p.r0) * p.nx;\n"
        "    if (pix >= npix) return;\n"
        "    uint row = p.r0 + pix / p.nx, ix = pix % p.nx;\n"
        "    uint f = row / p.nz, iz = row % p.nz;\n"
        "    size_t chs = size_t(p.n_samp) * 2u;\n"
        "    device const float *iq_f = iq + size_t(f) * size_t(p.n_angles) * size_t(p.n_elem) * chs;\n"
        "    float zf = p.z0 + float(iz) * p.dz;\n"
        "    float xf = p.x0 + float(ix) * p.dx;\n"
        "    threadgroup float *xv = tg_x + lid * MV_X;\n"
        "    threadgroup float *g = tg_g + lid * MV_G;\n"
        "    threadgroup float *wv = tg_w + lid * 32u;\n"
        "    bool bad = false;\n"
        "    for (uint e = 0u; e < p.n_elem; e++) {\n"
        "        if (!isfinite(ex[e])) {\n"
        "            bad = true;\n"
        "            xv[2u * e] = 0.0f;\n"
        "            xv[2u * e + 1u] = 0.0f;\n"
        "            continue;\n"
        "        }\n"
        "        float ddx = xf - ex[e];\n"
        "        float r = precise::sqrt(ddx * ddx + zf * zf);\n"
        "        float ar = 0.0f, ai = 0.0f;\n"
        "        for (uint a = 0u; a < p.n_angles; a++) {\n"
        "            float sa, ca;\n"
        "            us_sincos_cyc(ang[a] * 0.159154943091895335769f, sa, ca);\n"
        "            if (!isfinite(ang[a])) bad = true;\n"
        "            else if (!(fabs(ang[a]) < 1.5707963f)) st_flag(st, ST_RANGE);\n"
        "            float txd = zf * ca + xf * sa;\n"
        "            float tau = precise::divide(txd + r, p.c);\n"
        "            float s = (tau - p.t0) * p.fs;\n"
        "            if (!isfinite(s)) { bad = true; continue; }\n"
        "            float vr = 0.0f, vi = 0.0f;\n"
        "            device const float *ch = iq_f + (size_t(a) * size_t(p.n_elem) + e) * chs;\n"
        "            if (!us_sample_iq(ch, p.n_samp, p.interp, s, vr, vi)) continue;\n"
        "            if (!isfinite(vr) || !isfinite(vi)) { bad = true; continue; }\n"
        "            float sn, cs;\n"
        "            us_sincos_cyc(p.f_demod * tau, sn, cs);\n"
        "            ar = ar + (vr * cs - vi * sn);\n"
        "            ai = ai + (vr * sn + vi * cs);\n"
        "        }\n"
        "        xv[2u * e] = ar;\n"
        "        xv[2u * e + 1u] = ai;\n"
        "    }\n"
        "    float yr = 0.0f, yi = 0.0f;\n"
        "    float4 dg = float4(0.0f);\n"
        "    float ld = p.loading == 0.0f ? 0.01f : p.loading;\n"
        "    if (!mvdr_solve(xv, p.n_elem, p.sub, ld, g, wv, yr, yi, dg, bad)) st_aux_count(st);\n"
        "    float dev = us_cabs(dg.x - 1.0f, dg.y);\n"
        "    st_aux_max(st, dev);\n"
        "    size_t o = size_t(row) * size_t(p.nx) + ix;\n"
        "    img[2u * o] = yr;\n"
        "    img[2u * o + 1u] = yi;\n"
        "    if (p.has_diag != 0u) {\n"
        "        diag[4u * o] = dg.x;\n"
        "        diag[4u * o + 1u] = dg.y;\n"
        "        diag[4u * o + 2u] = dg.z;\n"
        "        diag[4u * o + 3u] = dg.w;\n"
        "    }\n"
        "    if (bad || !isfinite(yr) || !isfinite(yi) || !all(isfinite(dg))) st_flag(st, ST_NONFINITE);\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// 3. Stolt migration. Row FFTs over blocks of R rows write a [kx][t]\n"
        "// transpose in R-element runs; one threadgroup per kx then runs the temporal\n"
        "// FFT, the dispersion remap and the inverse on a contiguous row; inverse row\n"
        "// FFTs read the runs back. The values match the CPU's column order exactly.\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "inline uint us_bitrev(uint v, uint bits) {\n"
        "    return reverse_bits(v) >> (32u - bits);\n"
        "}\n"
        "\n"
        "// tw holds (cos, sin) of -2 pi k / n for k < n / 2, so stage span reads\n"
        "// index k * (n / span): the same cycle fraction k / span the CPU evaluates.\n"
        "inline void tg_twiddles(threadgroup float *tw, uint n, uint lid, uint nthr) {\n"
        "    float inv_n = precise::divide(1.0f, float(n));\n"
        "    for (uint k = lid; k < n / 2u; k += nthr) {\n"
        "        float sn, cs;\n"
        "        us_sincos_cyc(-(float(k) * inv_n), sn, cs);\n"
        "        tw[2u * k] = cs;\n"
        "        tw[2u * k + 1u] = sn;\n"
        "    }\n"
        "}\n"
        "\n"
        "// rows transforms of length n stored back to back in d.\n"
        "inline void tg_fft_rows(threadgroup float *d, threadgroup const float *tw, uint n,\n"
        "                        uint rows, float sign, uint lid, uint nthr) {\n"
        "    uint per = n / 2u;\n"
        "    for (uint half_n = 1u; half_n < n; half_n <<= 1) {\n"
        "        uint span = half_n << 1;\n"
        "        uint tstep = n / span;\n"
        "        for (uint i = lid; i < rows * per; i += nthr) {\n"
        "            uint r = i / per, b = i % per;\n"
        "            uint k = b % half_n;\n"
        "            uint b0 = r * n + (b / half_n) * span + k;\n"
        "            float cs = tw[2u * k * tstep];\n"
        "            float sn = sign < 0.0f ? tw[2u * k * tstep + 1u] : -tw[2u * k * tstep + 1u];\n"
        "            threadgroup float *a = d + 2u * b0;\n"
        "            threadgroup float *c = d + 2u * (b0 + half_n);\n"
        "            float tr = cs * c[0] - sn * c[1];\n"
        "            float ti = cs * c[1] + sn * c[0];\n"
        "            float ar = a[0], ai = a[1];\n"
        "            a[0] = ar + tr;\n"
        "            a[1] = ai + ti;\n"
        "            c[0] = ar - tr;\n"
        "            c[1] = ai - ti;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stolt_rows_fwd(device const float *rf [[buffer(0)]],\n"
        "                             device float *at [[buffer(1)]],\n"
        "                             device UsStat *st [[buffer(2)]],\n"
        "                             constant StoltK &p [[buffer(3)]],\n"
        "                             threadgroup float *sh [[threadgroup(0)]],\n"
        "                             uint2 lid2 [[thread_position_in_threadgroup]],\n"
        "                             uint2 ntg [[threads_per_threadgroup]],\n"
        "                             uint2 tg [[threadgroup_position_in_grid]]) {\n"
        "    uint lid = lid2.x, nthr = ntg.x;\n"
        "    threadgroup atomic_uint tg_skip;\n"
        "    uint R = p.rows, t0 = tg.x * R, f = p.f0 + tg.y;\n"
        "    threadgroup float *buf = sh;\n"
        "    threadgroup float *tw = sh + 2u * R * p.nx;\n"
        "    if (lid == 0u) atomic_store_explicit(&tg_skip, ((t0 >= p.nt || f >= p.f1) ? 1u : 0u), memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_skip, memory_order_relaxed) != 0u) return;\n"
        "    uint nx = p.nx, nt = p.nt;\n"
        "    tg_twiddles(tw, nx, lid, nthr);\n"
        "    device const float *src = rf + (size_t(f) * nt + t0) * nx;\n"
        "    bool bad = false;\n"
        "    for (uint i = lid; i < R * nx; i += nthr) {\n"
        "        float v = src[i];\n"
        "        if (!isfinite(v)) bad = true;\n"
        "        uint r = i / nx, x = i % nx;\n"
        "        uint d = r * nx + us_bitrev(x, p.lx);\n"
        "        buf[2u * d] = v;\n"
        "        buf[2u * d + 1u] = 0.0f;\n"
        "    }\n"
        "    if (bad) st_flag(st, ST_NONFINITE);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    tg_fft_rows(buf, tw, nx, R, -1.0f, lid, nthr);\n"
        "    device float *dst = at + size_t(f) * nx * nt * 2u;\n"
        "    for (uint i = lid; i < R * nx; i += nthr) {\n"
        "        uint kx = i / R, r = i % R;\n"
        "        size_t o = size_t(kx) * nt + t0 + r;\n"
        "        dst[2u * o] = buf[2u * (r * nx + kx)];\n"
        "        dst[2u * o + 1u] = buf[2u * (r * nx + kx) + 1u];\n"
        "    }\n"
        "}\n"
        "\n"
        "inline float stolt_cubic(threadgroup float *s, uint n, int i0, float f, uint comp) {\n"
        "    float wm = ((-0.5f * f + 1.0f) * f - 0.5f) * f;\n"
        "    float w0 = (1.5f * f - 2.5f) * (f * f) + 1.0f;\n"
        "    float w1 = ((-1.5f * f + 2.0f) * f + 0.5f) * f;\n"
        "    float w2 = (0.5f * f - 0.5f) * (f * f);\n"
        "    uint m = n - 1u;\n"
        "    float a = s[2u * (uint(i0 - 1) & m) + comp];\n"
        "    float b = s[2u * (uint(i0) & m) + comp];\n"
        "    float c = s[2u * (uint(i0 + 1) & m) + comp];\n"
        "    float d = s[2u * (uint(i0 + 2) & m) + comp];\n"
        "    return ((wm * a + w0 * b) + w1 * c) + w2 * d;\n"
        "}\n"
        "\n"
        "kernel void k_stolt_cols(device float *at [[buffer(0)]],\n"
        "                         constant StoltK &p [[buffer(1)]],\n"
        "                         threadgroup float *sh [[threadgroup(0)]],\n"
        "                         uint2 lid2 [[thread_position_in_threadgroup]],\n"
        "                         uint2 ntg [[threads_per_threadgroup]],\n"
        "                         uint2 tg [[threadgroup_position_in_grid]]) {\n"
        "    uint lid = lid2.x, nthr = ntg.x;\n"
        "    threadgroup atomic_uint tg_skip;\n"
        "    uint kx = tg.x, f = p.f0 + tg.y;\n"
        "    threadgroup float *b0 = sh;\n"
        "    threadgroup float *b1 = sh + 2u * p.nt;\n"
        "    threadgroup float *tw = sh + 4u * p.nt;\n"
        "    if (lid == 0u) atomic_store_explicit(&tg_skip, ((kx >= p.nx || f >= p.f1) ? 1u : 0u), memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_skip, memory_order_relaxed) != 0u) return;\n"
        "    uint nt = p.nt, nx = p.nx;\n"
        "    tg_twiddles(tw, nt, lid, nthr);\n"
        "    device float *row = at + (size_t(f) * nx + kx) * nt * 2u;\n"
        "    for (uint t = lid; t < nt; t += nthr) {\n"
        "        uint r = us_bitrev(t, p.lt);\n"
        "        b0[2u * r] = row[2u * t];\n"
        "        b0[2u * r + 1u] = row[2u * t + 1u];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    tg_fft_rows(b0, tw, nt, 1u, -1.0f, lid, nthr);\n"
        "    float jx = float(kx < nx / 2u ? int(kx) : int(kx) - int(nx));\n"
        "    float q = p.rho2 * (jx * jx);\n"
        "    float lim = float(nt / 2u) - 1.0f;\n"
        "    for (uint m = lid; m < nt; m += nthr) {\n"
        "        float mm = float(m < nt / 2u ? int(m) : int(m) - int(nt));\n"
        "        float vr = 0.0f, vi = 0.0f;\n"
        "        if (mm != 0.0f && mm * mm >= q) {\n"
        "            float bin = mm + precise::divide(q, mm);\n"
        "            if (fabs(bin) <= lim) {\n"
        "                float fl0 = floor(bin);\n"
        "                int i0 = int(fl0);\n"
        "                float fr = bin - fl0;\n"
        "                if (p.interp == 1u) {\n"
        "                    vr = stolt_cubic(b0, nt, i0, fr, 0u);\n"
        "                    vi = stolt_cubic(b0, nt, i0, fr, 1u);\n"
        "                } else {\n"
        "                    uint ia = uint(i0) & (nt - 1u);\n"
        "                    uint ib = uint(i0 + 1) & (nt - 1u);\n"
        "                    vr = b0[2u * ia] + fr * (b0[2u * ib] - b0[2u * ia]);\n"
        "                    vi = b0[2u * ia + 1u] + fr * (b0[2u * ib + 1u] - b0[2u * ia + 1u]);\n"
        "                }\n"
        "                if ((p.flags & 1u) == 0u) {\n"
        "                    float jac = 1.0f - precise::divide(q, mm * mm);\n"
        "                    vr = vr * jac;\n"
        "                    vi = vi * jac;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        uint r = us_bitrev(m, p.lt);\n"
        "        b1[2u * r] = vr;\n"
        "        b1[2u * r + 1u] = vi;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    tg_fft_rows(b1, tw, nt, 1u, 1.0f, lid, nthr);\n"
        "    for (uint t = lid; t < nt; t += nthr) {\n"
        "        row[2u * t] = b1[2u * t];\n"
        "        row[2u * t + 1u] = b1[2u * t + 1u];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_stolt_rows_inv(device const float *at [[buffer(0)]],\n"
        "                             device float *img [[buffer(1)]],\n"
        "                             device UsStat *st [[buffer(2)]],\n"
        "                             constant StoltK &p [[buffer(3)]],\n"
        "                             threadgroup float *sh [[threadgroup(0)]],\n"
        "                             uint2 lid2 [[thread_position_in_threadgroup]],\n"
        "                             uint2 ntg [[threads_per_threadgroup]],\n"
        "                             uint2 tg [[threadgroup_position_in_grid]]) {\n"
        "    uint lid = lid2.x, nthr = ntg.x;\n"
        "    threadgroup atomic_uint tg_skip;\n"
        "    uint R = p.rows, t0 = tg.x * R, f = p.f0 + tg.y;\n"
        "    threadgroup float *buf = sh;\n"
        "    threadgroup float *tw = sh + 2u * R * p.nx;\n"
        "    if (lid == 0u) atomic_store_explicit(&tg_skip, ((t0 >= p.nt || f >= p.f1) ? 1u : 0u), memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_skip, memory_order_relaxed) != 0u) return;\n"
        "    uint nx = p.nx, nt = p.nt;\n"
        "    tg_twiddles(tw, nx, lid, nthr);\n"
        "    device const float *src = at + size_t(f) * nx * nt * 2u;\n"
        "    for (uint i = lid; i < R * nx; i += nthr) {\n"
        "        uint kx = i / R, r = i % R;\n"
        "        size_t o = size_t(kx) * nt + t0 + r;\n"
        "        uint d = r * nx + us_bitrev(kx, p.lx);\n"
        "        buf[2u * d] = src[2u * o];\n"
        "        buf[2u * d + 1u] = src[2u * o + 1u];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    tg_fft_rows(buf, tw, nx, R, 1.0f, lid, nthr);\n"
        "    device float *dst = img + (size_t(f) * nt + t0) * nx * 2u;\n"
        "    bool bad = false;\n"
        "    for (uint i = lid; i < R * nx; i += nthr) {\n"
        "        float vr = buf[2u * i] * p.scale, vi = buf[2u * i + 1u] * p.scale;\n"
        "        dst[2u * i] = vr;\n"
        "        dst[2u * i + 1u] = vi;\n"
        "        if (!isfinite(vr) || !isfinite(vi)) bad = true;\n"
        "    }\n"
        "    if (bad) st_flag(st, ST_NONFINITE);\n"
        "}\n"
        "\n";
}

static NSString *us_metal_source_c(void)
{
    return @""
        "// ---------------------------------------------------------------------------\n"
        "// 4. Westervelt: one dispatch per step, then traces and sources\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "inline float wv_at(device const float *f, uint nx, uint nz, int iz, int ix) {\n"
        "    int nxi = int(nx), nzi = int(nz);\n"
        "    float sg = 1.0f;\n"
        "    if (ix == -1 || ix == nxi || iz == -1 || iz == nzi) return 0.0f;\n"
        "    if (ix == -2) { ix = 0; sg = -sg; }\n"
        "    else if (ix == nxi + 1) { ix = nxi - 1; sg = -sg; }\n"
        "    if (iz == -2) { iz = 0; sg = -sg; }\n"
        "    else if (iz == nzi + 1) { iz = nzi - 1; sg = -sg; }\n"
        "    float v = f[size_t(iz) * nx + uint(ix)];\n"
        "    return sg < 0.0f ? -v : v;\n"
        "}\n"
        "\n"
        "inline float wv_lap(device const float *f, uint nx, uint nz, int iz, int ix, float inv12h2) {\n"
        "    float c = f[size_t(iz) * nx + uint(ix)];\n"
        "    float a1 = wv_at(f, nx, nz, iz, ix - 1), b1 = wv_at(f, nx, nz, iz, ix + 1);\n"
        "    float a2 = wv_at(f, nx, nz, iz, ix - 2), b2 = wv_at(f, nx, nz, iz, ix + 2);\n"
        "    float sx = (16.0f * (a1 + b1) - (a2 + b2)) - 30.0f * c;\n"
        "    float u1 = wv_at(f, nx, nz, iz - 1, ix), d1 = wv_at(f, nx, nz, iz + 1, ix);\n"
        "    float u2 = wv_at(f, nx, nz, iz - 2, ix), d2 = wv_at(f, nx, nz, iz + 2, ix);\n"
        "    float sz = (16.0f * (u1 + d1) - (u2 + d2)) - 30.0f * c;\n"
        "    return (sx + sz) * inv12h2;\n"
        "}\n"
        "\n"
        "inline float wv_lap_in(device const float *f, uint nx, size_t o, float inv12h2) {\n"
        "    float c = f[o];\n"
        "    float sx = (16.0f * (f[o - 1u] + f[o + 1u]) - (f[o - 2u] + f[o + 2u])) - 30.0f * c;\n"
        "    float sz = (16.0f * (f[o - nx] + f[o + nx]) - (f[o - 2u * nx] + f[o + 2u * nx])) - 30.0f * c;\n"
        "    return (sx + sz) * inv12h2;\n"
        "}\n"
        "\n"
        "inline float wv_sponge(uint d, uint w, float strength) {\n"
        "    if (d >= w) return 1.0f;\n"
        "    float t = precise::divide(float(w - d), float(w));\n"
        "    return 1.0f - strength * (t * t);\n"
        "}\n"
        "\n"
        "kernel void k_wv_step(device const float *pm [[buffer(0)]],\n"
        "                      device const float *pc [[buffer(1)]],\n"
        "                      device float *pn [[buffer(2)]],\n"
        "                      device UsStat *st [[buffer(3)]],\n"
        "                      constant WvK &p [[buffer(4)]],\n"
        "                      uint3 gid [[thread_position_in_grid]]) {\n"
        "    uint ix = gid.x, iz = gid.y, f = gid.z;\n"
        "    if (ix >= p.nx || iz >= p.nz || f >= p.f_count) return;\n"
        "    size_t plane = size_t(p.nz) * p.nx;\n"
        "    device const float *fc = pc + size_t(f) * plane;\n"
        "    device const float *fm = pm + size_t(f) * plane;\n"
        "    size_t o = size_t(iz) * p.nx + ix;\n"
        "    uint dzd = iz < p.nz - 1u - iz ? iz : p.nz - 1u - iz;\n"
        "    uint dxd = ix < p.nx - 1u - ix ? ix : p.nx - 1u - ix;\n"
        "    float g = wv_sponge(dxd, p.sponge, p.sponge_strength) * wv_sponge(dzd, p.sponge, p.sponge_strength);\n"
        "    bool inner = ix >= 2u && ix + 2u < p.nx && iz >= 2u && iz + 2u < p.nz;\n"
        "    float lap = inner ? wv_lap_in(fc, p.nx, o, p.k5) : wv_lap(fc, p.nx, p.nz, int(iz), int(ix), p.k5);\n"
        "    float pv = fc[o], pmv = fm[o];\n"
        "    float v = (pv - pmv) * p.k3;\n"
        "    float acc = p.k0 * lap;\n"
        "    if (p.has_delta != 0u) {\n"
        "        float lapm = inner ? wv_lap_in(fm, p.nx, o, p.k5) : wv_lap(fm, p.nx, p.nz, int(iz), int(ix), p.k5);\n"
        "        float lapv = (lap - lapm) * p.k3;\n"
        "        acc = acc + p.k4 * lapv;\n"
        "    }\n"
        "    float den = 1.0f;\n"
        "    if (p.k1 != 0.0f) {\n"
        "        acc = acc + p.k1 * (v * v);\n"
        "        den = 1.0f - p.k1 * pv;\n"
        "        if (!(den >= 0.5f)) st_flag(st, ST_RANGE);\n"
        "    }\n"
        "    float pt = precise::divide(acc, den);\n"
        "    pn[size_t(f) * plane + o] = g * ((2.0f * pv - g * pmv) + p.k2 * pt);\n"
        "}\n"
        "\n"
        "kernel void k_wv_io(device const float *pc [[buffer(0)]],\n"
        "                    device float *pn [[buffer(1)]],\n"
        "                    device const uint *src_idx [[buffer(2)]],\n"
        "                    device const float *src_sig [[buffer(3)]],\n"
        "                    device const uint *sens_idx [[buffer(4)]],\n"
        "                    device float *trace [[buffer(5)]],\n"
        "                    device UsStat *st [[buffer(6)]],\n"
        "                    constant WvK &p [[buffer(7)]],\n"
        "                    uint f [[thread_position_in_grid]]) {\n"
        "    if (f >= p.f_count) return;\n"
        "    size_t plane = size_t(p.nz) * p.nx;\n"
        "    uint cells = p.nz * p.nx;\n"
        "    for (uint s = 0u; s < p.n_sens; s++) {\n"
        "        uint c = sens_idx[s];\n"
        "        if (c >= cells) { st_flag(st, ST_RANGE); continue; }\n"
        "        if (p.has_trace != 0u) {\n"
        "            float tv = pc[size_t(f) * plane + c];\n"
        "            if (!isfinite(tv)) st_flag(st, ST_NONFINITE);\n"
        "            trace[(size_t(f) * p.n_sens + s) * p.n_steps + p.step] = tv;\n"
        "        }\n"
        "    }\n"
        "    for (uint s = 0u; s < p.n_src; s++) {\n"
        "        uint c = src_idx[s];\n"
        "        float sv = src_sig[size_t(s) * p.n_steps + p.step];\n"
        "        if (!isfinite(sv)) { st_flag(st, ST_NONFINITE); continue; }\n"
        "        if (c >= cells) { st_flag(st, ST_RANGE); continue; }\n"
        "        size_t o = size_t(f) * plane + c;\n"
        "        pn[o] = pn[o] + p.k2 * sv;\n"
        "    }\n"
        "}\n"
        "\n"
        "// One threadgroup per field: energy of (cur, prev) into e[f * 4 + which];\n"
        "// which == 1 also stores max |cur| in e[f * 4 + 2].\n"
        "kernel void k_wv_energy(device const float *cur [[buffer(0)]],\n"
        "                        device const float *prev [[buffer(1)]],\n"
        "                        device float *e [[buffer(2)]],\n"
        "                        constant WvK &p [[buffer(3)]],\n"
        "                        uint lid [[thread_position_in_threadgroup]],\n"
        "                        uint tg [[threadgroup_position_in_grid]],\n"
        "                        uint sl [[thread_index_in_simdgroup]],\n"
        "                        uint sg [[simdgroup_index_in_threadgroup]]) {\n"
        "    threadgroup float s_e[8], s_m[8];\n"
        "    threadgroup atomic_uint tg_skip;\n"
        "    if (lid == 0u) atomic_store_explicit(&tg_skip, (tg >= p.f_count ? 1u : 0u), memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_skip, memory_order_relaxed) != 0u) return;\n"
        "    size_t plane = size_t(p.nz) * p.nx;\n"
        "    device const float *a = cur + size_t(tg) * plane;\n"
        "    device const float *b = prev + size_t(tg) * plane;\n"
        "    float acc = 0.0f, mx = 0.0f;\n"
        "    float inv_c = precise::sqrt(p.k6);\n"
        "    for (uint i = lid; i < uint(plane); i += STAT_TG) {\n"
        "        uint iz = i / p.nx, ix = i % p.nx;\n"
        "        float v = (a[i] - b[i]) * p.k3;\n"
        "        float vc = v * inv_c;\n"
        "        float lap = wv_lap(b, p.nx, p.nz, int(iz), int(ix), p.k5);\n"
        "        acc += vc * vc - a[i] * lap;\n"
        "        float m = fabs(a[i]);\n"
        "        if (m > mx) mx = m;\n"
        "    }\n"
        "    float gs = simd_sum(acc);\n"
        "    float gm = simd_max(mx);\n"
        "    if (sl == 0u) { s_e[sg] = gs; s_m[sg] = gm; }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u) {\n"
        "        float t = 0.0f, m = 0.0f;\n"
        "        for (uint k = 0u; k < STAT_TG / 32u; k++) {\n"
        "            t += s_e[k];\n"
        "            if (s_m[k] > m) m = s_m[k];\n"
        "        }\n"
        "        e[4u * tg + p.which] = 0.5f * t * p.k7;\n"
        "        if (p.which == 1u) e[4u * tg + 2u] = m;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_wv_finish(device const float *e [[buffer(0)]],\n"
        "                        device float *diag [[buffer(1)]],\n"
        "                        device UsStat *st [[buffer(2)]],\n"
        "                        constant WvK &p [[buffer(3)]],\n"
        "                        uint f [[thread_position_in_grid]]) {\n"
        "    if (f >= p.f_count) return;\n"
        "    float e0 = e[4u * f], e1 = e[4u * f + 1u], pk = e[4u * f + 2u];\n"
        "    if (!isfinite(e0) || !isfinite(e1)) st_flag(st, ST_NONFINITE);\n"
        "    st_aux_max(st, fabs(e1));\n"
        "    if (p.has_diag != 0u) {\n"
        "        float ratio = e0 != 0.0f ? precise::divide(e1, e0) : 0.0f;\n"
        "        diag[4u * f] = e1;\n"
        "        diag[4u * f + 1u] = e0;\n"
        "        diag[4u * f + 2u] = pk;\n"
        "        diag[4u * f + 3u] = ratio;\n"
        "        if (!isfinite(ratio)) st_flag(st, ST_NONFINITE);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void k_check_finite(device const float *v [[buffer(0)]],\n"
        "                           device UsStat *st [[buffer(1)]],\n"
        "                           constant uint &n [[buffer(2)]],\n"
        "                           uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n && !isfinite(v[gid])) st_flag(st, ST_NONFINITE);\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// 5. Kasai Doppler (one thread per pixel)\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "kernel void k_doppler(device const float *iq [[buffer(0)]],\n"
        "                      device float *vel [[buffer(1)]],\n"
        "                      device float *var_out [[buffer(2)]],\n"
        "                      device float *pow_out [[buffer(3)]],\n"
        "                      device float *r_out [[buffer(4)]],\n"
        "                      device UsStat *st [[buffer(5)]],\n"
        "                      constant DopK &p [[buffer(6)]],\n"
        "                      constant float *basis [[buffer(7)]],\n"
        "                      uint gid [[thread_position_in_grid]]) {\n"
        "    uint q = p.p0 + gid;\n"
        "    if (q >= p.p1) return;\n"
        "    uint np = p.n_pulses;\n"
        "    device const float *z = iq + size_t(q) * np * 2u;\n"
        "    float c0r = 0.0f, c0i = 0.0f, c1r = 0.0f, c1i = 0.0f, c2r = 0.0f, c2i = 0.0f;\n"
        "    if (p.nb > 0u) {\n"
        "        for (uint n = 0u; n < np; n++) {\n"
        "            float bv = basis[n];\n"
        "            c0r = c0r + bv * z[2u * n];\n"
        "            c0i = c0i + bv * z[2u * n + 1u];\n"
        "        }\n"
        "    }\n"
        "    if (p.nb > 1u) {\n"
        "        for (uint n = 0u; n < np; n++) {\n"
        "            float bv = basis[256u + n];\n"
        "            c1r = c1r + bv * z[2u * n];\n"
        "            c1i = c1i + bv * z[2u * n + 1u];\n"
        "        }\n"
        "    }\n"
        "    if (p.nb > 2u) {\n"
        "        for (uint n = 0u; n < np; n++) {\n"
        "            float bv = basis[512u + n];\n"
        "            c2r = c2r + bv * z[2u * n];\n"
        "            c2i = c2i + bv * z[2u * n + 1u];\n"
        "        }\n"
        "    }\n"
        "    float r1r = 0.0f, r1i = 0.0f, sa = 0.0f, sb = 0.0f, pr = 0.0f, pi = 0.0f;\n"
        "    for (uint n = 0u; n < np; n++) {\n"
        "        float rr = z[2u * n], ri = z[2u * n + 1u];\n"
        "        if (p.nb > 0u) {\n"
        "            float bv = basis[n];\n"
        "            rr = rr - c0r * bv;\n"
        "            ri = ri - c0i * bv;\n"
        "        }\n"
        "        if (p.nb > 1u) {\n"
        "            float bv = basis[256u + n];\n"
        "            rr = rr - c1r * bv;\n"
        "            ri = ri - c1i * bv;\n"
        "        }\n"
        "        if (p.nb > 2u) {\n"
        "            float bv = basis[512u + n];\n"
        "            rr = rr - c2r * bv;\n"
        "            ri = ri - c2i * bv;\n"
        "        }\n"
        "        float mag = rr * rr + ri * ri;\n"
        "        if (n > 0u) {\n"
        "            r1r = r1r + (rr * pr + ri * pi);\n"
        "            r1i = r1i + (ri * pr - rr * pi);\n"
        "            sb = sb + mag;\n"
        "        }\n"
        "        if (n + 1u < np) sa = sa + mag;\n"
        "        pr = rr;\n"
        "        pi = ri;\n"
        "    }\n"
        "    float r0 = 0.5f * (sa + sb);\n"
        "    float m1 = us_cabs(r1r, r1i);\n"
        "    float ratio = r0 > 0.0f ? precise::divide(m1, r0) : 0.0f;\n"
        "    if (ratio > 1.0f) ratio = 1.0f;\n"
        "    float v = p.k0 * precise::atan2(r1i, r1r);\n"
        "    float vv = p.k1 * (1.0f - ratio);\n"
        "    vel[q] = v;\n"
        "    if (p.has_var != 0u) var_out[q] = vv;\n"
        "    bool bad_pow = false;\n"
        "    if (p.has_pow != 0u) {\n"
        "        float pw = us_db_clamp(r0 * p.k2, 1.0f, p.k3, 10.0f);\n"
        "        pow_out[q] = pw;\n"
        "        if (!isfinite(pw)) bad_pow = true;\n"
        "    }\n"
        "    if (p.has_r != 0u) {\n"
        "        r_out[4u * size_t(q)] = r0;\n"
        "        r_out[4u * size_t(q) + 1u] = r1r;\n"
        "        r_out[4u * size_t(q) + 2u] = r1i;\n"
        "        r_out[4u * size_t(q) + 3u] = ratio;\n"
        "    }\n"
        "    if (!isfinite(v) || !isfinite(vv) || !isfinite(r0) || !isfinite(r1r) || !isfinite(r1i) || !isfinite(m1) || bad_pow) st_flag(st, ST_NONFINITE);\n"
        "    if (!(r0 > 0.0f)) st_aux_count(st);\n"
        "    st_aux_max(st, fabs(v));\n"
        "}\n"
        "\n"
        "// ---------------------------------------------------------------------------\n"
        "// 6. Photoacoustic back-projection and forward projection\n"
        "// ---------------------------------------------------------------------------\n"
        "\n"
        "kernel void k_pat_omega(device const float *xy [[buffer(0)]],\n"
        "                        device const float *wt [[buffer(1)]],\n"
        "                        device float *om [[buffer(2)]],\n"
        "                        device UsStat *st [[buffer(3)]],\n"
        "                        constant PatK &p [[buffer(4)]]) {\n"
        "    float s = 0.0f;\n"
        "    bool bad = false;\n"
        "    for (uint d = 0u; d < p.n_sensors; d++) {\n"
        "        float w = p.has_w != 0u ? wt[d] : 1.0f;\n"
        "        if (!isfinite(xy[2u * d]) || !isfinite(xy[2u * d + 1u]) || !isfinite(w)) bad = true;\n"
        "        s = s + w;\n"
        "    }\n"
        "    if (bad || !isfinite(s)) st_flag(st, ST_NONFINITE);\n"
        "    else if (!(s >= FLT_MIN)) st_flag(st, ST_RANGE);\n"
        "    om[0] = s;\n"
        "    st_aux_max(st, s);\n"
        "}\n"
        "\n"
        "kernel void k_pat_deriv(device const float *sig [[buffer(0)]],\n"
        "                        device float *bs [[buffer(1)]],\n"
        "                        constant PatK &p [[buffer(2)]],\n"
        "                        constant uint &frames [[buffer(3)]],\n"
        "                        uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint k = gid.x, line = gid.y;\n"
        "    uint nt = p.n_t;\n"
        "    if (k >= nt || line >= frames * p.n_sensors) return;\n"
        "    device const float *y = sig + size_t(line) * nt;\n"
        "    float dy;\n"
        "    if (k == 0u) dy = (y[1] - y[0]) * p.fs;\n"
        "    else if (k + 1u == nt) dy = (y[nt - 1u] - y[nt - 2u]) * p.fs;\n"
        "    else dy = (y[k + 1u] - y[k - 1u]) * (0.5f * p.fs);\n"
        "    float tk = p.t0 + float(k) * p.inv_fs;\n"
        "    bs[size_t(line) * nt + k] = 2.0f * y[k] - (2.0f * tk) * dy;\n"
        "}\n"
        "\n"
        "inline bool pat_delay(constant PatK &p, device const float *xy, float xf, float yf, uint d,\n"
        "                      thread float &f_out, thread uint &i_out, thread bool &bad) {\n"
        "    float dxs = xf - xy[2u * d], dys = yf - xy[2u * d + 1u];\n"
        "    float r = precise::sqrt(dxs * dxs + dys * dys);\n"
        "    float s = (r * p.inv_c - p.t0) * p.fs;\n"
        "    if (!isfinite(s)) { bad = true; return false; }\n"
        "    if (!(s >= 0.0f) || !(s < float(p.n_t - 1u))) return false;\n"
        "    float fl = floor(s);\n"
        "    i_out = uint(fl);\n"
        "    f_out = s - fl;\n"
        "    return true;\n"
        "}\n"
        "\n"
        "kernel void k_pat_bp(device const float *sig [[buffer(0)]],\n"
        "                     device const float *xy [[buffer(1)]],\n"
        "                     device const float *wt [[buffer(2)]],\n"
        "                     device const float *om [[buffer(3)]],\n"
        "                     device float *out [[buffer(4)]],\n"
        "                     device UsStat *st [[buffer(5)]],\n"
        "                     constant PatK &p [[buffer(6)]],\n"
        "                     uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint ix = gid.x, row = p.r0 + gid.y;\n"
        "    if (ix >= p.nx || row >= p.r1) return;\n"
        "    uint fr = row / p.ny, iy = row % p.ny;\n"
        "    float yf = p.y0 + float(iy) * p.dy;\n"
        "    float xf = p.x0 + float(ix) * p.dx;\n"
        "    device const float *sf = sig + size_t(fr) * p.n_sensors * p.n_t;\n"
        "    float acc = 0.0f;\n"
        "    bool bad = false;\n"
        "    for (uint d = 0u; d < p.n_sensors; d++) {\n"
        "        float f;\n"
        "        uint i0;\n"
        "        if (!pat_delay(p, xy, xf, yf, d, f, i0, bad)) continue;\n"
        "        device const float *y = sf + size_t(d) * p.n_t;\n"
        "        float v = y[i0] + f * (y[i0 + 1u] - y[i0]);\n"
        "        float wd = p.has_w != 0u ? wt[d] : 1.0f;\n"
        "        acc = acc + wd * v;\n"
        "    }\n"
        "    float omv = om[0];\n"
        "    float o = omv >= FLT_MIN ? precise::divide(acc, omv) : 0.0f;\n"
        "    out[size_t(row) * p.nx + ix] = o;\n"
        "    if (bad || (omv >= FLT_MIN && !isfinite(o))) st_flag(st, ST_NONFINITE);\n"
        "}\n"
        "\n"
        "kernel void k_pat_fwd(device const float *img [[buffer(0)]],\n"
        "                      device const float *xy [[buffer(1)]],\n"
        "                      device const float *wt [[buffer(2)]],\n"
        "                      device const float *om [[buffer(3)]],\n"
        "                      device atomic_float *out [[buffer(4)]],\n"
        "                      device UsStat *st [[buffer(5)]],\n"
        "                      constant PatK &p [[buffer(6)]],\n"
        "                      uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint pix = gid.x, row = p.r0 + gid.y;\n"
        "    if (pix >= p.nx * p.ny || row >= p.r1) return;\n"
        "    uint fr = row / p.n_sensors, d = row % p.n_sensors;\n"
        "    uint iy = pix / p.nx, ix = pix % p.nx;\n"
        "    float yf = p.y0 + float(iy) * p.dy;\n"
        "    float xf = p.x0 + float(ix) * p.dx;\n"
        "    float f;\n"
        "    uint i0;\n"
        "    bool bad = false;\n"
        "    if (!pat_delay(p, xy, xf, yf, d, f, i0, bad)) {\n"
        "        if (bad) st_flag(st, ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "    float omv = om[0];\n"
        "    if (!(omv >= FLT_MIN)) return;\n"
        "    float wd = p.has_w != 0u ? wt[d] : 1.0f;\n"
        "    float sc = precise::divide(wd, omv);\n"
        "    float v = sc * img[size_t(fr) * p.nx * p.ny + pix];\n"
        "    device atomic_float *tr = out + size_t(row) * p.n_t;\n"
        "    atomic_fetch_add_explicit(&tr[i0], v * (1.0f - f), memory_order_relaxed);\n"
        "    atomic_fetch_add_explicit(&tr[i0 + 1u], v * f, memory_order_relaxed);\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Pipelines, compiled once per device
// ---------------------------------------------------------------------------

enum {
    PSO_ZERO_U32 = 0,
    PSO_COPY_F32,
    PSO_STATS_PART,
    PSO_STATS_FINAL,
    PSO_WRITE_SUMMARY,
    PSO_SET_STEPS,
    PSO_CHECK_FINITE,
    PSO_DAS,
    PSO_CPWC_DAS,
    PSO_CPWC_MVDR,
    PSO_STOLT_ROWS_FWD,
    PSO_STOLT_COLS,
    PSO_STOLT_ROWS_INV,
    PSO_WV_STEP,
    PSO_WV_IO,
    PSO_WV_ENERGY,
    PSO_WV_FINISH,
    PSO_DOPPLER,
    PSO_PAT_OMEGA,
    PSO_PAT_DERIV,
    PSO_PAT_BP,
    PSO_PAT_FWD,
    PSO_COUNT
};

static const char *const k_us_fn_names[PSO_COUNT] = {
    "k_zero_u32",       "k_copy_f32",      "k_stats_part",
    "k_stats_final",    "k_write_summary", "k_set_steps",
    "k_check_finite",   "k_das",           "k_cpwc_das",
    "k_cpwc_mvdr",      "k_stolt_rows_fwd", "k_stolt_cols",
    "k_stolt_rows_inv", "k_wv_step",       "k_wv_io",
    "k_wv_energy",      "k_wv_finish",     "k_doppler",
    "k_pat_omega",      "k_pat_deriv",     "k_pat_bp",
    "k_pat_fwd",
};

@interface BmUsPsoCache : NSObject {
  @public
    __unsafe_unretained id<MTLDevice> dev;
    id<MTLComputePipelineState> pso[PSO_COUNT];
}
@end
@implementation BmUsPsoCache
@end

static pthread_mutex_t g_us_cache_mu = PTHREAD_MUTEX_INITIALIZER;
static NSMutableArray<BmUsPsoCache *> *g_us_caches;

static BmUsPsoCache *us_get_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_us_cache_mu);
    if (g_us_caches == nil) g_us_caches = [NSMutableArray new];
    for (BmUsPsoCache *c in g_us_caches) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_us_cache_mu);
            return c;
        }
    }
    pthread_mutex_unlock(&g_us_cache_mu);

    NSString *src = [NSString stringWithFormat:@"%@%@%@", us_metal_source_a(),
                                               us_metal_source_b(),
                                               us_metal_source_c()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err ? err.localizedDescription.UTF8String
                    : "ultrasound Metal library failed to compile");
        return nil;
    }
    BmUsPsoCache *nc = [BmUsPsoCache new];
    nc->dev = dev;
    for (int i = 0; i < PSO_COUNT; i++) {
        NSString *name = [NSString stringWithUTF8String:k_us_fn_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (fn == nil) {
            char buf[96];
            snprintf(buf, sizeof buf, "missing Metal kernel %s", k_us_fn_names[i]);
            set_msg(msg, msz, buf);
            return nil;
        }
        nc->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (nc->pso[i] == nil) {
            set_msg(msg, msz,
                    err ? err.localizedDescription.UTF8String
                        : "ultrasound pipeline creation failed");
            return nil;
        }
    }
    pthread_mutex_lock(&g_us_cache_mu);
    for (BmUsPsoCache *c in g_us_caches) {
        if (c->dev == dev) {
            pthread_mutex_unlock(&g_us_cache_mu);
            return c;
        }
    }
    [g_us_caches addObject:nc];
    pthread_mutex_unlock(&g_us_cache_mu);
    return nc;
}

// ---------------------------------------------------------------------------
// Scratch slots, each with its own shared event (no completion handlers)
// ---------------------------------------------------------------------------

@interface BmUsSlot : NSObject {
  @public
    id<MTLSharedEvent> ev;
    uint64_t ev_val;
    id<MTLBuffer> st_buf;
    id<MTLBuffer> bufs[US_SCRATCH_BUFS];
    size_t caps[US_SCRATCH_BUFS];
}
@end
@implementation BmUsSlot
@end

static inline int wait_event(id<MTLSharedEvent> ev, uint64_t target)
{
    if (ev.signaledValue >= target) return 1;
    uint64_t t0 = bm_cpu_now_ns();
    uint32_t spins = 0u;
    while (ev.signaledValue < target) {
        if (++spins < 4096u) {
            __asm__ volatile("yield");
        } else {
            if (bm_cpu_now_ns() - t0 > US_SPIN_TIMEOUT_NS) return 0;
            struct timespec ts = {0, 10000};
            nanosleep(&ts, NULL);
        }
    }
    return 1;
}

static BmUsSlot *pool_acquire(id<MTLDevice> dev, NSMutableArray<BmUsSlot *> *pool,
                              pthread_mutex_t *mu)
{
    pthread_mutex_lock(mu);
    for (NSUInteger i = 0; i < pool.count; i++) {
        BmUsSlot *s = pool[i];
        if (s->ev.signaledValue >= s->ev_val) {
            [pool removeObjectAtIndex:i];
            pthread_mutex_unlock(mu);
            return s;
        }
    }
    pthread_mutex_unlock(mu);
    BmUsSlot *ns = [BmUsSlot new];
    ns->ev = [dev newSharedEvent];
    if (ns->ev == nil) return nil;
    ns->ev_val = 0ull;
    ns->st_buf = [dev newBufferWithLength:sizeof(UsStatHost)
                                  options:MTLResourceStorageModeShared];
    if (ns->st_buf == nil) return nil;
    return ns;
}

static void pool_release(BmUsSlot *slot, NSMutableArray<BmUsSlot *> *pool,
                         pthread_mutex_t *mu)
{
    if (slot == nil) return;
    pthread_mutex_lock(mu);
    if (pool.count >= US_POOL_KEEP) {
        for (NSUInteger i = 0; i < pool.count; i++) {
            BmUsSlot *old = pool[i];
            if (old->ev.signaledValue >= old->ev_val) {
                [pool removeObjectAtIndex:i];
                break;
            }
        }
    }
    if (pool.count < US_POOL_KEEP || slot->ev.signaledValue < slot->ev_val) {
        [pool addObject:slot];
    }
    pthread_mutex_unlock(mu);
}

static bm_status sc_prepare(id<MTLDevice> dev, BmUsSlot *slot,
                            const size_t *needs, uint32_t count)
{
    if (count > US_SCRATCH_BUFS) return BM_ERR_ARG;
    size_t total = sizeof(UsStatHost);
    for (uint32_t i = 0u; i < count; i++) {
        if (needs[i] > (size_t)UINT32_MAX) return BM_ERR_MEMORY;
        if (needs[i] > US_SCRATCH_MAX_TOTAL - total) return BM_ERR_MEMORY;
        total += needs[i];
    }
    for (uint32_t i = 0u; i < count; i++) {
        size_t req = needs[i] > 0u ? needs[i] : 16u;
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
// HETERO calibration keyed by shape
// ---------------------------------------------------------------------------
//
// call 0 warms both sides at 75 % GPU; call 1 keeps at least 65 % on the GPU
// so its clock ramps while the CPU tail measures a warm CPU rate; call 2 times
// the warm GPU alone; call 3 runs the calibrated split; call 4 times the CPU
// alone only when it measured at least twice the GPU rate and holds at most
// 35 % of the work. A GPU rate that jumps by more than 1.25x drops the GPU-
// alone time measured before the jump. Every 64th call recalibrates.

typedef struct us_hetero_entry {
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
    int alone_mode;
} us_hetero_entry;

struct bm_gpu_ultrasound {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    BmUsPsoCache *cache;
    bm_ultrasound_mode mode;
    pthread_mutex_t pool_lock;
    pthread_mutex_t cal_lock;
    NSMutableArray<BmUsSlot *> *pool;
    float split_override;
    us_hetero_entry htab[US_HETERO_SLOTS];
    uint32_t hnext;
};

static pthread_mutex_t g_ultrasound_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static BmUsPsoCache *lazy_cache_build(bm_gpu_ultrasound *c, char *msg, size_t msg_sz)
{
    if (c == nil) return nil;
    void *raw = __atomic_load_n((void **)(void *)&c->cache, __ATOMIC_ACQUIRE);
    BmUsPsoCache *have = (__bridge BmUsPsoCache *)raw;
    if (have != nil) return have;
    pthread_mutex_lock(&g_ultrasound_build_lock);
    if (c->cache == nil) {
        BmUsPsoCache *built = us_get_cache(c->dev, msg, msg_sz);
        if (built != nil) {
            __atomic_store_n((void **)(void *)&c->cache, (__bridge void *)built,
                             __ATOMIC_RELEASE);
        }
    }
    BmUsPsoCache *out = (__bridge BmUsPsoCache *)__atomic_load_n((void **)(void *)&c->cache,
                                                   __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_ultrasound_build_lock);
    return out;
}

static BmUsPsoCache *lazy_cache_get(const bm_gpu_ultrasound *ctx_in)
{
    return lazy_cache_build((bm_gpu_ultrasound *)ctx_in, nil, 0u);
}

static inline uint64_t hetero_key(uint32_t pillar, uint64_t a, uint64_t b,
                                  uint64_t c)
{
    uint64_t k = ((uint64_t)pillar << 58) ^ (a * 0x9E3779B97F4A7C15ull) ^
                 (b * 0xC2B2AE3D27D4EB4Full) ^ (c * 0x165667B19E3779F9ull);
    return k == 0ull ? 1ull : k;
}

static us_hetero_entry *hetero_find_locked(bm_gpu_ultrasound *ctx, uint64_t key)
{
    for (uint32_t i = 0u; i < US_HETERO_SLOTS; i++) {
        if (ctx->htab[i].used && ctx->htab[i].key == key) return &ctx->htab[i];
    }
    uint32_t slot = US_HETERO_SLOTS;
    for (uint32_t i = 0u; i < US_HETERO_SLOTS; i++) {
        if (!ctx->htab[i].used) {
            slot = i;
            break;
        }
    }
    if (slot == US_HETERO_SLOTS) slot = ctx->hnext++ % US_HETERO_SLOTS;
    memset(&ctx->htab[slot], 0, sizeof ctx->htab[slot]);
    ctx->htab[slot].used = 1u;
    ctx->htab[slot].key = key;
    ctx->htab[slot].gpu_frac = 0.80;
    return &ctx->htab[slot];
}

static double hetero_choose(bm_gpu_ultrasound *ctx, uint64_t key, int *probe_out)
{
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f && ov < 1.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        *probe_out = 0;
        return (double)ov;
    }
    us_hetero_entry *e = hetero_find_locked(ctx, key);
    uint32_t call = e->calls++;
    double frac = e->gpu_frac;
    int probe = 0;
    if (call == 0u) {
        frac = 0.75;
    } else if (call == 1u) {
        frac = e->gpu_frac;
        if (frac < 0.65) frac = 0.65;
        if (frac > 0.92) frac = 0.92;
    } else if (call == 2u) {
        frac = 1.0;
        probe = 1;
    } else if (call == 3u) {
        frac = e->gpu_frac;
    } else if (call == 4u && e->gpu_rate > 0.0 &&
               e->cpu_rate >= 2.0 * e->gpu_rate && e->gpu_frac <= 0.35) {
        frac = 0.0;
        probe = 2;
    } else {
        uint32_t tk = ++e->tick;
        if (tk % US_HETERO_WINDOW == 0u) {
            frac = e->gpu_frac;
            if (frac < US_HETERO_MIN_FRAC) frac = US_HETERO_MIN_FRAC;
            if (frac > US_HETERO_MAX_FRAC) frac = US_HETERO_MAX_FRAC;
        } else if (tk % US_HETERO_WINDOW == US_HETERO_ALONE_TICK &&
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
    *probe_out = probe;
    return frac;
}

static void hetero_record(bm_gpu_ultrasound *ctx, uint64_t key, int probe,
                          uint32_t g_items, uint64_t g_ns, uint32_t c_items,
                          uint64_t c_ns, int gpu_already_done)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f && ctx->split_override < 1.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    us_hetero_entry *e = hetero_find_locked(ctx, key);
    int snapped = 0;
    if (g_items > 0u && g_ns > 0ull) {
        double r = (double)g_items / (double)g_ns;
        if (gpu_already_done && c_items > 0u) {
            if (e->gpu_rate <= 0.0 || r * 1.50 > e->gpu_rate) {
                if (e->gpu_rate > 0.0 &&
                    r * 1.50 > e->gpu_rate * US_HETERO_SNAP_RATIO) {
                    snapped = 1;
                }
                e->gpu_rate = r * 1.50;
            }
        } else if (e->gpu_rate <= 0.0 || probe == 1 || e->calls <= 2u ||
                   r > e->gpu_rate * US_HETERO_SNAP_RATIO ||
                   e->gpu_rate > r * US_HETERO_SNAP_RATIO) {
            if (e->gpu_rate > 0.0 && r > e->gpu_rate * US_HETERO_SNAP_RATIO) {
                snapped = 1;
            }
            e->gpu_rate = r;
        } else {
            e->gpu_rate = US_HETERO_RATE_ALPHA * r +
                          (1.0 - US_HETERO_RATE_ALPHA) * e->gpu_rate;
        }
    }
    if (c_items > 0u && c_ns > 0ull) {
        double r = (double)c_items / (double)c_ns;
        if (e->cpu_rate <= 0.0 || e->calls <= 4u ||
            r > e->cpu_rate * US_HETERO_SNAP_RATIO ||
            e->cpu_rate > r * US_HETERO_SNAP_RATIO) {
            e->cpu_rate = r;
        } else {
            e->cpu_rate = US_HETERO_RATE_ALPHA * r +
                          (1.0 - US_HETERO_RATE_ALPHA) * e->cpu_rate;
        }
    }
    if (snapped) e->gpu_solo_ns = 0.0;
    if (g_items > 0u && c_items > 0u) {
        double w = (double)(g_ns > c_ns ? g_ns : c_ns);
        if (e->split_ns <= 0.0 || e->calls <= 4u || snapped ||
            w > e->split_ns * US_HETERO_SNAP_RATIO ||
            e->split_ns > w * US_HETERO_SNAP_RATIO) {
            e->split_ns = w;
        } else {
            e->split_ns = US_HETERO_RATE_ALPHA * w +
                          (1.0 - US_HETERO_RATE_ALPHA) * e->split_ns;
        }
    } else if (g_items > 0u && c_items == 0u && g_ns > 0ull) {
        double w = (double)g_ns;
        e->gpu_solo_ns = (e->gpu_solo_ns <= 0.0 || probe == 1)
                             ? w
                             : (US_HETERO_RATE_ALPHA * w +
                                (1.0 - US_HETERO_RATE_ALPHA) * e->gpu_solo_ns);
    } else if (c_items > 0u && g_items == 0u && c_ns > 0ull) {
        double w = (double)c_ns;
        e->cpu_solo_ns = (e->cpu_solo_ns <= 0.0 || probe == 2)
                             ? w
                             : (US_HETERO_RATE_ALPHA * w +
                                (1.0 - US_HETERO_RATE_ALPHA) * e->cpu_solo_ns);
    }
    if (e->gpu_rate > 0.0 && e->cpu_rate > 0.0) {
        double opt = e->gpu_rate / (e->gpu_rate + e->cpu_rate);
        if (opt < US_HETERO_MIN_FRAC) opt = US_HETERO_MIN_FRAC;
        if (opt > US_HETERO_MAX_FRAC) opt = US_HETERO_MAX_FRAC;
        if (e->calls <= 4u || snapped ||
            fabs(opt - e->gpu_frac) > US_HETERO_HYSTERESIS) {
            e->gpu_frac = opt;
        }
        if (e->calls >= 4u) {
            int dec = 0;
            uint32_t tot = g_items + c_items;
            double actual = tot > 0u ? (double)g_items / (double)tot : 1.0;
            int coarse = g_items > 0u && c_items > 0u && e->gpu_frac >= 0.50 &&
                         fabs(actual - e->gpu_frac) > 0.10;
            int gpu_wins = (e->gpu_frac >= 0.85 || coarse) &&
                           e->gpu_solo_ns > 0.0 && e->split_ns > 0.0 &&
                           e->gpu_solo_ns <= e->split_ns * 0.96;
            int cpu_wins = e->gpu_frac <= 0.35 && e->cpu_solo_ns > 0.0 &&
                           e->split_ns > 0.0 &&
                           e->cpu_solo_ns <= e->split_ns * 0.95 &&
                           (e->gpu_solo_ns <= 0.0 ||
                            e->cpu_solo_ns <= e->gpu_solo_ns * 0.95);
            if (gpu_wins) {
                dec = 1;
            } else if (cpu_wins) {
                dec = 2;
            } else if (tot > 0u) {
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
// Context
// ---------------------------------------------------------------------------

bm_status bm_gpu_ultrasound_create(void *device, void *queue,
                                   bm_ultrasound_mode mode,
                                   bm_gpu_ultrasound **out, char *message,
                                   size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (mode < BM_ULTRASOUND_AUTO || mode > BM_ULTRASOUND_HETERO) {
        set_msg(message, message_size, "invalid bm_ultrasound_mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLDevice> dev = device ? (__bridge id<MTLDevice>)device
                                   : MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device");
            return BM_ERR_METAL;
        }
        id<MTLCommandQueue> q =
            queue ? (__bridge id<MTLCommandQueue>)queue : [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "Metal command queue unavailable");
            return BM_ERR_METAL;
        }
        if (q.device != dev) {
            set_msg(message, message_size, "queue belongs to another device");
            return BM_ERR_ARG;
        }
        bm_gpu_ultrasound *ctx = (bm_gpu_ultrasound *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->dev = dev;
        ctx->queue = q;
        ctx->mode = mode;
        pthread_mutex_init(&ctx->pool_lock, NULL);
        pthread_mutex_init(&ctx->cal_lock, NULL);
        ctx->pool = [NSMutableArray new];
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_ULTRASOUND_CPU && mode != BM_ULTRASOUND_AUTO &&
        lazy_cache_build(ctx, message, message_size) == nil) {
        bm_gpu_ultrasound_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        set_msg(message, message_size, "ok");
        return BM_OK;
    }
}

void bm_gpu_ultrasound_free(bm_gpu_ultrasound *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_lock(&ctx->pool_lock);
        for (BmUsSlot *s in ctx->pool) wait_event(s->ev, s->ev_val);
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

bm_status bm_gpu_ultrasound_set_split(bm_gpu_ultrasound *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shared encoder pieces
// ---------------------------------------------------------------------------

static void enc_zero(id<MTLComputeCommandEncoder> enc, BmUsPsoCache *cache,
                     id<MTLBuffer> buf, size_t off, uint32_t n_u32)
{
    if (n_u32 == 0u) return;
    [enc setComputePipelineState:cache->pso[PSO_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&n_u32 length:sizeof n_u32 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(n_u32, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_copy(id<MTLComputeCommandEncoder> enc, BmUsPsoCache *cache,
                     id<MTLBuffer> src, size_t soff, id<MTLBuffer> dst,
                     size_t doff, uint32_t n)
{
    if (n == 0u) return;
    [enc setComputePipelineState:cache->pso[PSO_COPY_F32]];
    [enc setBuffer:src offset:soff atIndex:0];
    [enc setBuffer:dst offset:doff atIndex:1];
    [enc setBytes:&n length:sizeof n atIndex:2];
    [enc dispatchThreads:MTLSizeMake(n, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static size_t stat_parts_bytes(uint64_t n_vals)
{
    uint64_t parts = (n_vals + US_STAT_CHUNK - 1u) / US_STAT_CHUNK;
    return (size_t)(parts > 0u ? parts : 1u) * 16u;
}

// Statistics over the first n_vals elements of out (complex pairs when cplx),
// then the summary words.
static void enc_tail(id<MTLComputeCommandEncoder> enc, BmUsPsoCache *cache,
                     BmUsSlot *slot, id<MTLBuffer> part_buf, id<MTLBuffer> out,
                     size_t out_off, uint32_t n_vals, uint32_t cplx,
                     bm_ultrasound_buf summary, uint32_t items,
                     uint32_t rms_denom, int need_met)
{
    if (need_met && n_vals > 0u) {
        StatK sk = {n_vals, cplx, div_up(n_vals, US_STAT_CHUNK), US_STAT_CHUNK};
        [enc setComputePipelineState:cache->pso[PSO_STATS_PART]];
        [enc setBuffer:out offset:out_off atIndex:0];
        [enc setBuffer:part_buf offset:0 atIndex:1];
        [enc setBytes:&sk length:sizeof sk atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(sk.n_parts, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc setComputePipelineState:cache->pso[PSO_STATS_FINAL]];
        [enc setBuffer:part_buf offset:0 atIndex:0];
        [enc setBuffer:slot->st_buf offset:0 atIndex:1];
        [enc setBytes:&sk length:sizeof sk atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    if (summary.buf != NULL) {
        uint32_t meta[2] = {items, rms_denom};
        [enc setComputePipelineState:cache->pso[PSO_WRITE_SUMMARY]];
        [enc setBuffer:slot->st_buf offset:0 atIndex:0];
        [enc setBuffer:mb_of(summary) offset:summary.off atIndex:1];
        [enc setBytes:meta length:sizeof meta atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    }
}

static inline int pso_ok(id<MTLComputePipelineState> ps, uint32_t tg)
{
    return ps != nil && ps.maxTotalThreadsPerThreadgroup >= tg &&
           ps.threadExecutionWidth == 32u;
}

// Outcome of one synchronous call, CPU share included.
typedef struct us_run {
    bm_status st;
    uint32_t split;
    uint32_t items;
    uint64_t g_ns;
    uint64_t c_ns;
    int gpu_done;
    us_cpu_stats cs;
    UsStatHost gs;
} us_run;

static void fill_info_split(bm_ultrasound_info *info, const us_run *r,
                            uint32_t steps, size_t n_values)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->gpu_items = r->split;
    info->cpu_items = r->items - r->split;
    info->steps = steps;
    info->aux_count = r->gs.aux_count + r->cs.aux_count;
    double gaux = 0.0;
    if (r->split > 0u) {
        float a = 0.0f;
        memcpy(&a, &r->gs.aux_bits, sizeof a);
        gaux = (double)a;
    }
    info->total_value = (r->split > 0u ? (double)r->gs.tot : 0.0) + r->cs.tot;
    info->aux_value = gaux > r->cs.aux ? gaux : r->cs.aux;
    info->output_rms =
        merge_ssq_rms(r->split > 0u ? (double)r->gs.sc : 0.0,
                      r->split > 0u ? (double)r->gs.ss : 0.0, r->cs.sc,
                      r->cs.ss, n_values);
    double gpk = r->split > 0u ? (double)r->gs.pk : 0.0;
    info->output_peak = gpk > r->cs.pk ? gpk : r->cs.pk;
    info->gpu_ns = (double)r->g_ns;
}

// Waits for the GPU share, merges status, and feeds the calibration.
static bm_status finish_run(bm_gpu_ultrasound *ctx, BmUsSlot *slot,
                            id<MTLCommandBuffer> cb, uint64_t ev_val,
                            uint64_t g0_t, us_run *r, bm_status cpu_st,
                            int hetero, uint64_t key, int probe)
{
    int waited = wait_event(slot->ev, ev_val);
    r->g_ns = bm_cpu_now_ns() - g0_t;
    bm_status gst = BM_OK;
    if (!waited || cb.status == MTLCommandBufferStatusError) {
        gst = BM_ERR_METAL;
    } else {
        memcpy(&r->gs, slot->st_buf.contents, sizeof r->gs);
        gst = flags_to_status(r->gs.flags);
    }
    bm_status st = merge_err(gst, cpu_st);
    if (st == BM_OK && hetero) {
        hetero_record(ctx, key, probe, r->split, r->g_ns, r->items - r->split,
                      r->c_ns, r->gpu_done);
    }
    return st;
}

typedef bm_status (^us_enc_fn)(id<MTLCommandBuffer> cb, BmUsSlot *slot,
                               uint32_t split, int need_met);
typedef bm_status (^us_cpu_fn)(uint32_t r0, uint32_t r1, us_cpu_stats *st);

// One synchronous call: GPU share [0, split) on the queue, CPU share
// [split, items) on the calling thread's pool, both writing in place.
static bm_status run_split(bm_gpu_ultrasound *ctx, int hetero, uint64_t key,
                           uint32_t items, const us_out_stride *outs,
                           size_t n_outs, int need_met, us_enc_fn enc,
                           us_cpu_fn cpu, us_run *r)
{
    memset(r, 0, sizeof *r);
    r->items = items;
    uint32_t split = items;
    int probe = 0;
    if (hetero) {
        double frac = hetero_choose(ctx, key, &probe);
        if (frac <= 0.0) {
            uint64_t c0 = bm_cpu_now_ns();
            bm_status st = cpu(0u, items, &r->cs);
            r->c_ns = bm_cpu_now_ns() - c0;
            r->split = 0u;
            if (st == BM_OK) {
                hetero_record(ctx, key, probe, 0u, 0ull, items, r->c_ns, 0);
            }
            return st;
        }
        if (frac < 1.0) {
            uint32_t s = choose_aligned_split(items, frac, outs, n_outs);
            if (s > 0u && s < items) split = s;
        }
    }
    r->split = split;
    BmUsSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
    if (slot == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBufferWithUnretainedReferences];
    if (cb == nil) {
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return BM_ERR_METAL;
    }
    bm_status st = enc(cb, slot, split, need_met);
    if (st != BM_OK) {
        pool_release(slot, ctx->pool, &ctx->pool_lock);
        return st;
    }
    uint64_t ev_val = ++slot->ev_val;
    [cb encodeSignalEvent:slot->ev value:ev_val];
    uint64_t g0 = bm_cpu_now_ns();
    [cb commit];
    bm_status cst = BM_OK;
    if (split < items) {
        uint64_t c0 = bm_cpu_now_ns();
        cst = cpu(split, items, &r->cs);
        r->c_ns = bm_cpu_now_ns() - c0;
        r->gpu_done = slot->ev.signaledValue >= ev_val ? 1 : 0;
    }
    st = finish_run(ctx, slot, cb, ev_val, g0, r, cst, hetero, key, probe);
    pool_release(slot, ctx->pool, &ctx->pool_lock);
    return st;
}

static bm_status run_encode(bm_gpu_ultrasound *ctx, void *cb_ptr, uint32_t items,
                            us_enc_fn enc, int need_met)
{
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
    BmUsSlot *slot = pool_acquire(ctx->dev, ctx->pool, &ctx->pool_lock);
    if (slot == nil) return BM_ERR_MEMORY;
    bm_status st = enc(cb, slot, items, need_met);
    if (st == BM_OK) {
        uint64_t v = ++slot->ev_val;
        [cb encodeSignalEvent:slot->ev value:v];
    }
    pool_release(slot, ctx->pool, &ctx->pool_lock);
    return st;
}

static int resolve_mode(bm_gpu_ultrasound *ctx, int any_priv, uint64_t work,
                        uint64_t cpu_below, bm_ultrasound_mode *eff)
{
    if ((ctx->mode == BM_ULTRASOUND_CPU || ctx->mode == BM_ULTRASOUND_HETERO) &&
        any_priv) {
        return 0;
    }
    bm_ultrasound_mode m = ctx->mode;
    if (m == BM_ULTRASOUND_AUTO) {
        if (any_priv) m = BM_ULTRASOUND_GPU;
        else if (work < cpu_below) m = BM_ULTRASOUND_CPU;
        else m = BM_ULTRASOUND_HETERO;
    }
    *eff = m;
    return 1;
}

static inline id<MTLBuffer> or_buf(bm_ultrasound_buf b, id<MTLBuffer> fb,
                                   size_t *off, size_t fb_off)
{
    if (b.buf != NULL) {
        *off = b.off;
        return mb_of(b);
    }
    *off = fb_off;
    return fb;
}

// ===========================================================================
// 1. Delay-and-sum with coherence factor
// ===========================================================================

static bm_status das_validate(id<MTLDevice> dev, bm_ultrasound_buf iq,
                              bm_ultrasound_buf ex, bm_ultrasound_buf img,
                              bm_ultrasound_buf cf, bm_ultrasound_buf bmo,
                              bm_ultrasound_buf sum,
                              const bm_ultrasound_das_params *p, int *priv)
{
    bm_status st = bm_ultrasound_das_params_check(p);
    if (st != BM_OK) return st;
    size_t n_iq = (size_t)p->n_frames * p->n_elem * p->n_samp * 8u;
    size_t npix = (size_t)p->n_frames * p->nz * p->nx;
    if (iq.buf == NULL || ex.buf == NULL || img.buf == NULL ||
        !check_opt(dev, iq, n_iq) || !check_opt(dev, ex, (size_t)p->n_elem * 4u) ||
        !check_opt(dev, img, npix * 8u) || !check_opt(dev, cf, npix * 4u) ||
        !check_opt(dev, bmo, npix * 4u) || !check_opt(dev, sum, US_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    us_mtl_range ins[2] = {rng_of(iq, n_iq), rng_of(ex, (size_t)p->n_elem * 4u)};
    us_mtl_range outs[4] = {rng_of(img, npix * 8u), rng_of(cf, npix * 4u),
                            rng_of(bmo, npix * 4u), rng_of(sum, US_SUM_BYTES)};
    if (any_overlap(outs, 4u, ins, 2u)) return BM_ERR_ARG;
    bm_ultrasound_buf all[6] = {iq, ex, img, cf, bmo, sum};
    if (priv != NULL) *priv = any_private(all, 6u);
    return BM_OK;
}

static bm_status das_encode_core(bm_gpu_ultrasound *ctx, id<MTLCommandBuffer> cb,
                                 BmUsSlot *slot, bm_ultrasound_buf iq,
                                 bm_ultrasound_buf ex, bm_ultrasound_buf img,
                                 bm_ultrasound_buf cf, bm_ultrasound_buf bmo,
                                 bm_ultrasound_buf sum,
                                 const bm_ultrasound_das_params *p,
                                 uint32_t rows, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmUsPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_ok(cache->pso[PSO_DAS], 128u) ||
        !pso_ok(cache->pso[PSO_STATS_PART], 256u)) {
        return BM_ERR_METAL;
    }
    uint64_t n_vals = (uint64_t)rows * p->nx;
    size_t needs[1] = {stat_parts_bytes(n_vals)};
    bm_status st = sc_prepare(ctx->dev, slot, needs, 1u);
    if (st != BM_OK) return st;
    DasK k;
    memset(&k, 0, sizeof k);
    k.r0 = 0u;
    k.r1 = rows;
    k.n_elem = p->n_elem;
    k.n_samp = p->n_samp;
    k.nz = p->nz;
    k.nx = p->nx;
    k.apod = p->apod;
    k.interp = p->interp;
    k.flags = p->flags;
    k.has_cf = cf.buf != NULL;
    k.has_bm = bmo.buf != NULL;
    k.c = p->c;
    k.fs = p->fs;
    k.t0 = p->t0;
    k.f_demod = p->f_demod;
    k.z0 = p->z0;
    k.dz = p->dz;
    k.x0 = p->x0;
    k.dx = p->dx;
    k.f_number = p->f_number;
    k.alpha = p->tukey_alpha;
    k.ref = p->ref_level == 0.0f ? 1.0f : p->ref_level;
    k.dr = p->dyn_range_db == 0.0f ? 60.0f : p->dyn_range_db;
    size_t o_cf = 0u, o_bm = 0u;
    id<MTLBuffer> b_cf = or_buf(cf, mb_of(img), &o_cf, img.off);
    id<MTLBuffer> b_bm = or_buf(bmo, mb_of(img), &o_bm, img.off);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, cache, slot->st_buf, 0u, (uint32_t)(sizeof(UsStatHost) / 4u));
    if (rows > 0u) {
        [enc setComputePipelineState:cache->pso[PSO_DAS]];
        [enc setBuffer:mb_of(iq) offset:iq.off atIndex:0];
        [enc setBuffer:mb_of(ex) offset:ex.off atIndex:1];
        [enc setBuffer:mb_of(img) offset:img.off atIndex:2];
        [enc setBuffer:b_cf offset:o_cf atIndex:3];
        [enc setBuffer:b_bm offset:o_bm atIndex:4];
        [enc setBuffer:slot->st_buf offset:0 atIndex:5];
        [enc setBytes:&k length:sizeof k atIndex:6];
        [enc dispatchThreads:MTLSizeMake(p->nx, rows, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];
    }
    enc_tail(enc, cache, slot, slot->bufs[0], mb_of(img), img.off,
             (uint32_t)n_vals, 1u, sum, rows, (uint32_t)n_vals, need_met);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_ultrasound_das_f32_encode(
    bm_gpu_ultrasound *ctx, void *cb, bm_ultrasound_buf iq_in,
    bm_ultrasound_buf elem_x_in, bm_ultrasound_buf img_out,
    bm_ultrasound_buf cf_out, bm_ultrasound_buf bmode_out,
    bm_ultrasound_buf summary, const bm_ultrasound_das_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        if (((__bridge id<MTLCommandBuffer>)cb).device != ctx->dev) return BM_ERR_ARG;
        bm_status st = das_validate(ctx->dev, iq_in, elem_x_in, img_out, cf_out,
                                    bmode_out, summary, params, NULL);
        if (st != BM_OK) return st;
        return run_encode(
            ctx, cb, params->n_frames * params->nz,
            ^bm_status(id<MTLCommandBuffer> c, BmUsSlot *s, uint32_t split, int nm) {
                return das_encode_core(ctx, c, s, iq_in, elem_x_in, img_out, cf_out,
                                       bmode_out, summary, params, split, nm);
            },
            summary.buf != NULL);
    }
}

bm_status bm_gpu_ultrasound_das_f32(bm_gpu_ultrasound *ctx,
                                    bm_ultrasound_buf iq_in,
                                    bm_ultrasound_buf elem_x_in,
                                    bm_ultrasound_buf img_out,
                                    bm_ultrasound_buf cf_out,
                                    bm_ultrasound_buf bmode_out,
                                    const bm_ultrasound_das_params *params,
                                    bm_ultrasound_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int priv = 0;
        bm_ultrasound_buf none = {NULL, 0u};
        bm_status st = das_validate(ctx->dev, iq_in, elem_x_in, img_out, cf_out,
                                    bmode_out, none, params, &priv);
        if (st != BM_OK) return st;
        const bm_ultrasound_das_params *p = params;
        uint64_t work = (uint64_t)p->n_frames * p->nz * p->nx * p->n_elem;
        bm_ultrasound_mode eff = BM_ULTRASOUND_GPU;
        if (!resolve_mode(ctx, priv, work, 262144ull, &eff)) return BM_ERR_ARG;
        if (eff == BM_ULTRASOUND_CPU) {
            return bm_cpu_ultrasound_das_f32(f32_ro(iq_in), f32_ro(elem_x_in),
                                             f32_rw(img_out), f32_rw(cf_out),
                                             f32_rw(bmode_out), p, info);
        }
        uint32_t items = p->n_frames * p->nz;
        us_out_stride outs[3] = {{img_out, (uint64_t)p->nx * 8u},
                                 {cf_out, (uint64_t)p->nx * 4u},
                                 {bmode_out, (uint64_t)p->nx * 4u}};
        uint64_t key = hetero_key(1u, ((uint64_t)p->n_frames << 32) | p->nz,
                                  ((uint64_t)p->nx << 32) | p->n_elem,
                                  ((uint64_t)p->n_samp << 16) |
                                      (p->apod << 8) | (p->interp << 4) |
                                      (p->flags << 2) | (p->f_number > 0.0f));
        us_run r;
        st = run_split(
            ctx, eff == BM_ULTRASOUND_HETERO, key, items, outs, 3u, info != NULL,
            ^bm_status(id<MTLCommandBuffer> c, BmUsSlot *s, uint32_t split, int nm) {
                return das_encode_core(ctx, c, s, iq_in, elem_x_in, img_out, cf_out,
                                       bmode_out, none, p, split, nm);
            },
            ^bm_status(uint32_t r0, uint32_t r1, us_cpu_stats *cs) {
                return bm_ultrasound_cpu_das_range(
                    f32_ro(iq_in), f32_ro(elem_x_in), f32_rw(img_out),
                    f32_rw(cf_out), f32_rw(bmode_out), p, r0, r1, cs);
            },
            &r);
        if (st != BM_OK) return st;
        fill_info_split(info, &r, 0u, (size_t)items * p->nx);
        return BM_OK;
    }
}

// ===========================================================================
// 2. Coherent plane-wave compounding
// ===========================================================================

static bm_status cpwc_validate(id<MTLDevice> dev, bm_ultrasound_buf iq,
                               bm_ultrasound_buf ang, bm_ultrasound_buf ex,
                               bm_ultrasound_buf img, bm_ultrasound_buf dg,
                               bm_ultrasound_buf sum,
                               const bm_ultrasound_cpwc_params *p, int *priv)
{
    bm_status st = bm_ultrasound_cpwc_params_check(p);
    if (st != BM_OK) return st;
    size_t n_iq = (size_t)p->n_frames * p->n_angles * p->n_elem * p->n_samp * 8u;
    size_t npix = (size_t)p->n_frames * p->nz * p->nx;
    if (iq.buf == NULL || ang.buf == NULL || ex.buf == NULL || img.buf == NULL ||
        !check_opt(dev, iq, n_iq) ||
        !check_opt(dev, ang, (size_t)p->n_angles * 4u) ||
        !check_opt(dev, ex, (size_t)p->n_elem * 4u) ||
        !check_opt(dev, img, npix * 8u) || !check_opt(dev, dg, npix * 16u) ||
        !check_opt(dev, sum, US_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    us_mtl_range ins[3] = {rng_of(iq, n_iq), rng_of(ang, (size_t)p->n_angles * 4u),
                           rng_of(ex, (size_t)p->n_elem * 4u)};
    us_mtl_range outs[3] = {rng_of(img, npix * 8u), rng_of(dg, npix * 16u),
                            rng_of(sum, US_SUM_BYTES)};
    if (any_overlap(outs, 3u, ins, 3u)) return BM_ERR_ARG;
    bm_ultrasound_buf all[6] = {iq, ang, ex, img, dg, sum};
    if (priv != NULL) *priv = any_private(all, 6u);
    return BM_OK;
}

static bm_status cpwc_encode_core(bm_gpu_ultrasound *ctx, id<MTLCommandBuffer> cb,
                                  BmUsSlot *slot, bm_ultrasound_buf iq,
                                  bm_ultrasound_buf ang, bm_ultrasound_buf ex,
                                  bm_ultrasound_buf img, bm_ultrasound_buf dg,
                                  bm_ultrasound_buf sum,
                                  const bm_ultrasound_cpwc_params *p,
                                  uint32_t rows, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmUsPsoCache *cache = lazy_cache_get(ctx);
    const int mvdr = p->beamformer == BM_ULTRASOUND_BF_MVDR;
    if (!pso_ok(cache->pso[mvdr ? PSO_CPWC_MVDR : PSO_CPWC_DAS], mvdr ? 4u : 128u) ||
        !pso_ok(cache->pso[PSO_STATS_PART], 256u)) {
        return BM_ERR_METAL;
    }
    uint64_t n_vals = (uint64_t)rows * p->nx;
    size_t needs[1] = {stat_parts_bytes(n_vals)};
    bm_status st = sc_prepare(ctx->dev, slot, needs, 1u);
    if (st != BM_OK) return st;
    CpwcK k;
    memset(&k, 0, sizeof k);
    k.r0 = 0u;
    k.r1 = rows;
    k.n_angles = p->n_angles;
    k.n_elem = p->n_elem;
    k.n_samp = p->n_samp;
    k.nz = p->nz;
    k.nx = p->nx;
    k.apod = p->apod;
    k.interp = p->interp;
    k.sub = p->mvdr_sub;
    k.has_diag = dg.buf != NULL;
    k.c = p->c;
    k.fs = p->fs;
    k.t0 = p->t0;
    k.f_demod = p->f_demod;
    k.z0 = p->z0;
    k.dz = p->dz;
    k.x0 = p->x0;
    k.dx = p->dx;
    k.f_number = p->f_number;
    k.alpha = p->tukey_alpha;
    k.loading = p->mvdr_loading;
    size_t o_dg = 0u;
    id<MTLBuffer> b_dg = or_buf(dg, mb_of(img), &o_dg, img.off);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, cache, slot->st_buf, 0u, (uint32_t)(sizeof(UsStatHost) / 4u));
    if (rows > 0u) {
        [enc setComputePipelineState:cache->pso[mvdr ? PSO_CPWC_MVDR : PSO_CPWC_DAS]];
        [enc setBuffer:mb_of(iq) offset:iq.off atIndex:0];
        [enc setBuffer:mb_of(ang) offset:ang.off atIndex:1];
        [enc setBuffer:mb_of(ex) offset:ex.off atIndex:2];
        [enc setBuffer:mb_of(img) offset:img.off atIndex:3];
        [enc setBuffer:b_dg offset:o_dg atIndex:4];
        [enc setBuffer:slot->st_buf offset:0 atIndex:5];
        [enc setBytes:&k length:sizeof k atIndex:6];
        if (mvdr) {
            [enc dispatchThreadgroups:MTLSizeMake(div_up((uint32_t)n_vals, 4u), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(4u, 1u, 1u)];
        } else {
            [enc dispatchThreads:MTLSizeMake(p->nx, rows, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];
        }
    }
    enc_tail(enc, cache, slot, slot->bufs[0], mb_of(img), img.off,
             (uint32_t)n_vals, 1u, sum, rows, (uint32_t)n_vals, need_met);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_ultrasound_cpwc_f32_encode(
    bm_gpu_ultrasound *ctx, void *cb, bm_ultrasound_buf iq_in,
    bm_ultrasound_buf angles_in, bm_ultrasound_buf elem_x_in,
    bm_ultrasound_buf img_out, bm_ultrasound_buf diag_out,
    bm_ultrasound_buf summary, const bm_ultrasound_cpwc_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        if (((__bridge id<MTLCommandBuffer>)cb).device != ctx->dev) return BM_ERR_ARG;
        bm_status st = cpwc_validate(ctx->dev, iq_in, angles_in, elem_x_in,
                                     img_out, diag_out, summary, params, NULL);
        if (st != BM_OK) return st;
        return run_encode(
            ctx, cb, params->n_frames * params->nz,
            ^bm_status(id<MTLCommandBuffer> c, BmUsSlot *s, uint32_t split, int nm) {
                return cpwc_encode_core(ctx, c, s, iq_in, angles_in, elem_x_in,
                                        img_out, diag_out, summary, params, split,
                                        nm);
            },
            summary.buf != NULL);
    }
}

static bm_status cpwc_host_check(const float *ang, uint32_t n)
{
    for (uint32_t a = 0u; a < n; a++) {
        if (!isfinite(ang[a])) return BM_ERR_NONFINITE;
    }
    for (uint32_t a = 0u; a < n; a++) {
        if (!(fabsf(ang[a]) < 1.5707963f)) return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gpu_ultrasound_cpwc_f32(bm_gpu_ultrasound *ctx,
                                     bm_ultrasound_buf iq_in,
                                     bm_ultrasound_buf angles_in,
                                     bm_ultrasound_buf elem_x_in,
                                     bm_ultrasound_buf img_out,
                                     bm_ultrasound_buf diag_out,
                                     const bm_ultrasound_cpwc_params *params,
                                     bm_ultrasound_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int priv = 0;
        bm_ultrasound_buf none = {NULL, 0u};
        bm_status st = cpwc_validate(ctx->dev, iq_in, angles_in, elem_x_in,
                                     img_out, diag_out, none, params, &priv);
        if (st != BM_OK) return st;
        const bm_ultrasound_cpwc_params *p = params;
        uint64_t work = (uint64_t)p->n_frames * p->nz * p->nx * p->n_elem *
                        p->n_angles;
        bm_ultrasound_mode eff = BM_ULTRASOUND_GPU;
        if (!resolve_mode(ctx, priv, work, 262144ull, &eff)) return BM_ERR_ARG;
        if (eff == BM_ULTRASOUND_CPU) {
            return bm_cpu_ultrasound_cpwc_f32(f32_ro(iq_in), f32_ro(angles_in),
                                              f32_ro(elem_x_in), f32_rw(img_out),
                                              f32_rw(diag_out), p, info);
        }
        if (eff == BM_ULTRASOUND_HETERO) {
            st = cpwc_host_check(f32_ro(angles_in), p->n_angles);
            if (st != BM_OK) return st;
        }
        uint32_t items = p->n_frames * p->nz;
        us_out_stride outs[2] = {{img_out, (uint64_t)p->nx * 8u},
                                 {diag_out, (uint64_t)p->nx * 16u}};
        uint64_t key = hetero_key(2u, ((uint64_t)p->n_frames << 32) | p->nz,
                                  ((uint64_t)p->nx << 32) |
                                      ((uint64_t)p->n_elem << 8) | p->n_angles,
                                  ((uint64_t)p->n_samp << 16) |
                                      (p->beamformer << 12) | (p->mvdr_sub << 6) |
                                      (p->apod << 3) | (p->interp << 1) |
                                      (p->f_number > 0.0f));
        us_run r;
        st = run_split(
            ctx, eff == BM_ULTRASOUND_HETERO, key, items, outs, 2u, info != NULL,
            ^bm_status(id<MTLCommandBuffer> c, BmUsSlot *s, uint32_t split, int nm) {
                return cpwc_encode_core(ctx, c, s, iq_in, angles_in, elem_x_in,
                                        img_out, diag_out, none, p, split, nm);
            },
            ^bm_status(uint32_t r0, uint32_t r1, us_cpu_stats *cs) {
                return bm_ultrasound_cpu_cpwc_range(
                    f32_ro(iq_in), f32_ro(angles_in), f32_ro(elem_x_in),
                    f32_rw(img_out), f32_rw(diag_out), p, r0, r1, cs);
            },
            &r);
        if (st != BM_OK) return st;
        fill_info_split(info, &r, 0u, (size_t)items * p->nx);
        return BM_OK;
    }
}

// ===========================================================================
// 3. Zero-angle Stolt migration
// ===========================================================================

static bm_status stolt_validate(id<MTLDevice> dev, bm_ultrasound_buf rf,
                                bm_ultrasound_buf img, bm_ultrasound_buf sum,
                                const bm_ultrasound_stolt_params *p, int *priv)
{
    bm_status st = bm_ultrasound_stolt_params_check(p);
    if (st != BM_OK) return st;
    size_t n = (size_t)p->n_frames * p->nt * p->nx;
    if (rf.buf == NULL || img.buf == NULL || !check_opt(dev, rf, n * 4u) ||
        !check_opt(dev, img, n * 8u) || !check_opt(dev, sum, US_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    us_mtl_range ins[1] = {rng_of(rf, n * 4u)};
    us_mtl_range outs[2] = {rng_of(img, n * 8u), rng_of(sum, US_SUM_BYTES)};
    if (any_overlap(outs, 2u, ins, 1u)) return BM_ERR_ARG;
    bm_ultrasound_buf all[3] = {rf, img, sum};
    if (priv != NULL) *priv = any_private(all, 3u);
    return BM_OK;
}

static uint32_t log2_u32(uint32_t v)
{
    uint32_t b = 0u;
    while ((1u << b) < v) b++;
    return b;
}

static bm_status stolt_encode_core(bm_gpu_ultrasound *ctx, id<MTLCommandBuffer> cb,
                                   BmUsSlot *slot, bm_ultrasound_buf rf,
                                   bm_ultrasound_buf img, bm_ultrasound_buf sum,
                                   const bm_ultrasound_stolt_params *p,
                                   uint32_t frames, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmUsPsoCache *cache = lazy_cache_get(ctx);
    uint32_t rows = 1024u / p->nx;
    if (rows > 8u) rows = 8u;
    if (rows > p->nt) rows = p->nt;
    const uint32_t tx = rows * p->nx / 2u, tt = p->nt / 2u;
    if (!pso_ok(cache->pso[PSO_STOLT_ROWS_FWD], tx) ||
        !pso_ok(cache->pso[PSO_STOLT_COLS], tt) ||
        !pso_ok(cache->pso[PSO_STOLT_ROWS_INV], tx) ||
        !pso_ok(cache->pso[PSO_STATS_PART], 256u)) {
        return BM_ERR_METAL;
    }
    uint64_t n_vals = (uint64_t)frames * p->nt * p->nx;
    size_t needs[2] = {(size_t)n_vals * 8u, stat_parts_bytes(n_vals)};
    bm_status st = sc_prepare(ctx->dev, slot, needs, 2u);
    if (st != BM_OK) return st;
    StoltK k;
    memset(&k, 0, sizeof k);
    k.f0 = 0u;
    k.f1 = frames;
    k.nt = p->nt;
    k.nx = p->nx;
    k.lt = log2_u32(p->nt);
    k.lx = log2_u32(p->nx);
    k.interp = p->interp;
    k.flags = p->flags;
    k.rows = rows;
    k.rho2 = bm_ultrasound_stolt_rho2(p);
    k.scale = 1.0f / ((float)p->nt * (float)p->nx);
    id<MTLBuffer> at = slot->bufs[0];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, cache, slot->st_buf, 0u, (uint32_t)(sizeof(UsStatHost) / 4u));
    if (frames > 0u) {
        const NSUInteger sh_rows = ((NSUInteger)(2u * rows * p->nx + p->nx) * 4u + 15u) & ~(NSUInteger)15u;
        const NSUInteger sh_cols = ((NSUInteger)(5u * p->nt) * 4u + 15u) & ~(NSUInteger)15u;
        [enc setComputePipelineState:cache->pso[PSO_STOLT_ROWS_FWD]];
        [enc setBuffer:mb_of(rf) offset:rf.off atIndex:0];
        [enc setBuffer:at offset:0 atIndex:1];
        [enc setBuffer:slot->st_buf offset:0 atIndex:2];
        [enc setBytes:&k length:sizeof k atIndex:3];
        [enc setThreadgroupMemoryLength:sh_rows atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(p->nt / rows, frames, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];
        [enc setComputePipelineState:cache->pso[PSO_STOLT_COLS]];
        [enc setBuffer:at offset:0 atIndex:0];
        [enc setBytes:&k length:sizeof k atIndex:1];
        [enc setThreadgroupMemoryLength:sh_cols atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(p->nx, frames, 1u)
            threadsPerThreadgroup:MTLSizeMake(tt, 1u, 1u)];
        [enc setComputePipelineState:cache->pso[PSO_STOLT_ROWS_INV]];
        [enc setBuffer:at offset:0 atIndex:0];
        [enc setBuffer:mb_of(img) offset:img.off atIndex:1];
        [enc setBuffer:slot->st_buf offset:0 atIndex:2];
        [enc setBytes:&k length:sizeof k atIndex:3];
        [enc setThreadgroupMemoryLength:sh_rows atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(p->nt / rows, frames, 1u)
            threadsPerThreadgroup:MTLSizeMake(tx, 1u, 1u)];
    }
    enc_tail(enc, cache, slot, slot->bufs[1], mb_of(img), img.off,
             (uint32_t)n_vals, 1u, sum, frames, (uint32_t)n_vals, need_met);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_ultrasound_stolt_f32_encode(
    bm_gpu_ultrasound *ctx, void *cb, bm_ultrasound_buf rf_in,
    bm_ultrasound_buf img_out, bm_ultrasound_buf summary,
    const bm_ultrasound_stolt_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        if (((__bridge id<MTLCommandBuffer>)cb).device != ctx->dev) return BM_ERR_ARG;
        bm_status st = stolt_validate(ctx->dev, rf_in, img_out, summary, params, NULL);
        if (st != BM_OK) return st;
        return run_encode(
            ctx, cb, params->n_frames,
            ^bm_status(id<MTLCommandBuffer> c, BmUsSlot *s, uint32_t split, int nm) {
                return stolt_encode_core(ctx, c, s, rf_in, img_out, summary, params,
                                         split, nm);
            },
            summary.buf != NULL);
    }
}

bm_status bm_gpu_ultrasound_stolt_f32(bm_gpu_ultrasound *ctx,
                                      bm_ultrasound_buf rf_in,
                                      bm_ultrasound_buf img_out,
                                      const bm_ultrasound_stolt_params *params,
                                      bm_ultrasound_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int priv = 0;
        bm_ultrasound_buf none = {NULL, 0u};
        bm_status st = stolt_validate(ctx->dev, rf_in, img_out, none, params, &priv);
        if (st != BM_OK) return st;
        const bm_ultrasound_stolt_params *p = params;
        uint64_t work = (uint64_t)p->n_frames * p->nt * p->nx;
        bm_ultrasound_mode eff = BM_ULTRASOUND_GPU;
        if (!resolve_mode(ctx, priv, work, 32768ull, &eff)) return BM_ERR_ARG;
        if (eff == BM_ULTRASOUND_CPU) {
            return bm_cpu_ultrasound_stolt_f32(f32_ro(rf_in), f32_rw(img_out), p,
                                               info);
        }
        uint32_t items = p->n_frames;
        us_out_stride outs[1] = {{img_out, (uint64_t)p->nt * p->nx * 8u}};
        uint64_t key = hetero_key(3u, p->n_frames,
                                  ((uint64_t)p->nt << 32) | p->nx,
                                  (p->interp << 1) | p->flags);
        us_run r;
        st = run_split(
            ctx, eff == BM_ULTRASOUND_HETERO, key, items, outs, 1u, info != NULL,
            ^bm_status(id<MTLCommandBuffer> c, BmUsSlot *s, uint32_t split, int nm) {
                return stolt_encode_core(ctx, c, s, rf_in, img_out, none, p, split,
                                         nm);
            },
            ^bm_status(uint32_t r0, uint32_t r1, us_cpu_stats *cs) {
                return bm_ultrasound_cpu_stolt_range(f32_ro(rf_in), f32_rw(img_out),
                                                     p, r0, r1, cs);
            },
            &r);
        if (st != BM_OK) return st;
        fill_info_split(info, &r, 0u, (size_t)items * p->nt * p->nx);
        return BM_OK;
    }
}

// ===========================================================================
// 4. Westervelt propagation
// ===========================================================================

static bm_status wv_validate(id<MTLDevice> dev, bm_ultrasound_buf p_in,
                             bm_ultrasound_buf pprev_in, bm_ultrasound_buf src_idx,
                             bm_ultrasound_buf src_sig, bm_ultrasound_buf sens_idx,
                             bm_ultrasound_buf p_out, bm_ultrasound_buf pprev_out,
                             bm_ultrasound_buf trace, bm_ultrasound_buf dg,
                             bm_ultrasound_buf sum,
                             const bm_ultrasound_westervelt_params *p, int *priv)
{
    bm_status st = bm_ultrasound_westervelt_params_check(p);
    if (st != BM_OK) return st;
    size_t field = (size_t)p->n_fields * p->nz * p->nx * 4u;
    size_t n_si = (size_t)p->n_src * 4u, n_ss = (size_t)p->n_src * p->n_steps * 4u;
    size_t n_se = (size_t)p->n_sensors * 4u;
    size_t n_tr = (size_t)p->n_fields * p->n_sensors * p->n_steps * 4u;
    size_t n_dg = (size_t)p->n_fields * 16u;
    if (p_in.buf == NULL || p_out.buf == NULL ||
        (p->n_src > 0u && (src_idx.buf == NULL || src_sig.buf == NULL)) ||
        (p->n_sensors > 0u && sens_idx.buf == NULL) ||
        (trace.buf != NULL && p->n_sensors == 0u) ||
        !check_opt(dev, p_in, field) || !check_opt(dev, pprev_in, field) ||
        !check_opt(dev, src_idx, n_si) || !check_opt(dev, src_sig, n_ss) ||
        !check_opt(dev, sens_idx, n_se) || !check_opt(dev, p_out, field) ||
        !check_opt(dev, pprev_out, field) || !check_opt(dev, trace, n_tr) ||
        !check_opt(dev, dg, n_dg) || !check_opt(dev, sum, US_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    us_mtl_range ins[5] = {rng_of(p_in, field), rng_of(pprev_in, field),
                           rng_of(src_idx, n_si), rng_of(src_sig, n_ss),
                           rng_of(sens_idx, n_se)};
    us_mtl_range outs[5] = {rng_of(p_out, field), rng_of(pprev_out, field),
                            rng_of(trace, n_tr), rng_of(dg, n_dg),
                            rng_of(sum, US_SUM_BYTES)};
    if (any_overlap(outs, 5u, ins, 5u)) return BM_ERR_ARG;
    bm_ultrasound_buf all[10] = {p_in, pprev_in, src_idx, src_sig, sens_idx,
                                 p_out, pprev_out, trace, dg, sum};
    if (priv != NULL) *priv = any_private(all, 10u);
    return BM_OK;
}

static bm_status wv_encode_core(bm_gpu_ultrasound *ctx, id<MTLCommandBuffer> cb,
                                BmUsSlot *slot, bm_ultrasound_buf p_in,
                                bm_ultrasound_buf pprev_in,
                                bm_ultrasound_buf src_idx,
                                bm_ultrasound_buf src_sig,
                                bm_ultrasound_buf sens_idx,
                                bm_ultrasound_buf p_out,
                                bm_ultrasound_buf pprev_out,
                                bm_ultrasound_buf trace, bm_ultrasound_buf dg,
                                bm_ultrasound_buf sum,
                                const bm_ultrasound_westervelt_params *p,
                                uint32_t fields, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmUsPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_ok(cache->pso[PSO_WV_STEP], 256u) ||
        !pso_ok(cache->pso[PSO_WV_ENERGY], 256u) ||
        !pso_ok(cache->pso[PSO_STATS_PART], 256u)) {
        return BM_ERR_METAL;
    }
    const size_t plane = (size_t)p->nz * p->nx;
    const size_t fbytes = (size_t)fields * plane * 4u;
    uint64_t n_vals = (uint64_t)fields * plane;
    size_t needs[5] = {fbytes, fbytes, fbytes, (size_t)(fields > 0u ? fields : 1u) * 16u,
                       stat_parts_bytes(n_vals)};
    bm_status st = sc_prepare(ctx->dev, slot, needs, 5u);
    if (st != BM_OK) return st;
    WvK k;
    memset(&k, 0, sizeof k);
    k.nz = p->nz;
    k.nx = p->nx;
    k.n_steps = p->n_steps;
    k.n_src = p->n_src;
    k.n_sens = p->n_sensors;
    k.sponge = p->sponge_width;
    k.has_delta = p->delta != 0.0f;
    k.f_count = fields;
    k.has_trace = trace.buf != NULL;
    k.has_diag = dg.buf != NULL;
    bm_ultrasound_wv_consts(p, k.k);
    k.sponge_strength = p->sponge_strength;
    id<MTLBuffer> planes[3] = {slot->bufs[0], slot->bufs[1], slot->bufs[2]};
    id<MTLBuffer> ebuf = slot->bufs[3];
    size_t o_si = 0u, o_ss = 0u, o_se = 0u, o_tr = 0u, o_dg = 0u;
    id<MTLBuffer> b_si = or_buf(src_idx, mb_of(p_in), &o_si, p_in.off);
    id<MTLBuffer> b_ss = or_buf(src_sig, mb_of(p_in), &o_ss, p_in.off);
    id<MTLBuffer> b_se = or_buf(sens_idx, mb_of(p_in), &o_se, p_in.off);
    id<MTLBuffer> b_tr = or_buf(trace, mb_of(p_out), &o_tr, p_out.off);
    id<MTLBuffer> b_dg = or_buf(dg, mb_of(p_out), &o_dg, p_out.off);
    const int io = p->n_src > 0u || p->n_sensors > 0u;
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, cache, slot->st_buf, 0u, (uint32_t)(sizeof(UsStatHost) / 4u));
    uint32_t steps = p->n_steps;
    [enc setComputePipelineState:cache->pso[PSO_SET_STEPS]];
    [enc setBuffer:slot->st_buf offset:0 atIndex:0];
    [enc setBytes:&steps length:sizeof steps atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    if (fields > 0u) {
        uint32_t nv = (uint32_t)n_vals;
        int pm = 0, pc = 1, pn = 2;
        enc_copy(enc, cache, mb_of(p_in), p_in.off, planes[pc], 0u, nv);
        if (pprev_in.buf != NULL) {
            enc_copy(enc, cache, mb_of(pprev_in), pprev_in.off, planes[pm], 0u, nv);
        } else {
            enc_copy(enc, cache, mb_of(p_in), p_in.off, planes[pm], 0u, nv);
        }
        k.which = 0u;
        [enc setComputePipelineState:cache->pso[PSO_WV_ENERGY]];
        [enc setBuffer:planes[pc] offset:0 atIndex:0];
        [enc setBuffer:planes[pm] offset:0 atIndex:1];
        [enc setBuffer:ebuf offset:0 atIndex:2];
        [enc setBytes:&k length:sizeof k atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(fields, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        for (uint32_t n = 0u; n < p->n_steps; n++) {
            k.step = n;
            [enc setComputePipelineState:cache->pso[PSO_WV_STEP]];
            [enc setBuffer:planes[pm] offset:0 atIndex:0];
            [enc setBuffer:planes[pc] offset:0 atIndex:1];
            [enc setBuffer:planes[pn] offset:0 atIndex:2];
            [enc setBuffer:slot->st_buf offset:0 atIndex:3];
            [enc setBytes:&k length:sizeof k atIndex:4];
            [enc dispatchThreads:MTLSizeMake(p->nx, p->nz, fields)
                threadsPerThreadgroup:MTLSizeMake(32u, 8u, 1u)];
            if (io) {
                [enc setComputePipelineState:cache->pso[PSO_WV_IO]];
                [enc setBuffer:planes[pc] offset:0 atIndex:0];
                [enc setBuffer:planes[pn] offset:0 atIndex:1];
                [enc setBuffer:b_si offset:o_si atIndex:2];
                [enc setBuffer:b_ss offset:o_ss atIndex:3];
                [enc setBuffer:b_se offset:o_se atIndex:4];
                [enc setBuffer:b_tr offset:o_tr atIndex:5];
                [enc setBuffer:slot->st_buf offset:0 atIndex:6];
                [enc setBytes:&k length:sizeof k atIndex:7];
                [enc dispatchThreads:MTLSizeMake(fields, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(fields < 32u ? fields : 32u, 1u, 1u)];
            }
            int t = pm;
            pm = pc;
            pc = pn;
            pn = t;
        }
        k.which = 1u;
        [enc setComputePipelineState:cache->pso[PSO_WV_ENERGY]];
        [enc setBuffer:planes[pc] offset:0 atIndex:0];
        [enc setBuffer:planes[pm] offset:0 atIndex:1];
        [enc setBuffer:ebuf offset:0 atIndex:2];
        [enc setBytes:&k length:sizeof k atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(fields, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc setComputePipelineState:cache->pso[PSO_WV_FINISH]];
        [enc setBuffer:ebuf offset:0 atIndex:0];
        [enc setBuffer:b_dg offset:o_dg atIndex:1];
        [enc setBuffer:slot->st_buf offset:0 atIndex:2];
        [enc setBytes:&k length:sizeof k atIndex:3];
        [enc dispatchThreads:MTLSizeMake(fields, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(fields < 32u ? fields : 32u, 1u, 1u)];
        enc_copy(enc, cache, planes[pc], 0u, mb_of(p_out), p_out.off, nv);
        if (pprev_out.buf != NULL) {
            enc_copy(enc, cache, planes[pm], 0u, mb_of(pprev_out), pprev_out.off, nv);
            [enc setComputePipelineState:cache->pso[PSO_CHECK_FINITE]];
            [enc setBuffer:planes[pm] offset:0 atIndex:0];
            [enc setBuffer:slot->st_buf offset:0 atIndex:1];
            [enc setBytes:&nv length:sizeof nv atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nv, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc setComputePipelineState:cache->pso[PSO_CHECK_FINITE]];
        [enc setBuffer:planes[pc] offset:0 atIndex:0];
        [enc setBuffer:slot->st_buf offset:0 atIndex:1];
        [enc setBytes:&nv length:sizeof nv atIndex:2];
        [enc dispatchThreads:MTLSizeMake(nv, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    enc_tail(enc, cache, slot, slot->bufs[4], mb_of(p_out), p_out.off,
             (uint32_t)n_vals, 0u, sum, fields, (uint32_t)n_vals, need_met);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_ultrasound_westervelt_f32_encode(
    bm_gpu_ultrasound *ctx, void *cb, bm_ultrasound_buf p_in,
    bm_ultrasound_buf pprev_in, bm_ultrasound_buf src_idx_in,
    bm_ultrasound_buf src_sig_in, bm_ultrasound_buf sens_idx_in,
    bm_ultrasound_buf p_out, bm_ultrasound_buf pprev_out,
    bm_ultrasound_buf trace_out, bm_ultrasound_buf diag_out,
    bm_ultrasound_buf summary, const bm_ultrasound_westervelt_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        if (((__bridge id<MTLCommandBuffer>)cb).device != ctx->dev) return BM_ERR_ARG;
        bm_status st = wv_validate(ctx->dev, p_in, pprev_in, src_idx_in, src_sig_in,
                                   sens_idx_in, p_out, pprev_out, trace_out,
                                   diag_out, summary, params, NULL);
        if (st != BM_OK) return st;
        return run_encode(
            ctx, cb, params->n_fields,
            ^bm_status(id<MTLCommandBuffer> c, BmUsSlot *s, uint32_t split, int nm) {
                return wv_encode_core(ctx, c, s, p_in, pprev_in, src_idx_in,
                                      src_sig_in, sens_idx_in, p_out, pprev_out,
                                      trace_out, diag_out, summary, params, split,
                                      nm);
            },
            summary.buf != NULL);
    }
}

static bm_status wv_host_check(const bm_ultrasound_westervelt_params *p,
                               const uint32_t *src, const float *sig,
                               const uint32_t *sens)
{
    const uint32_t cells = p->nz * p->nx;
    for (size_t i = 0u; i < (size_t)p->n_src * p->n_steps; i++) {
        if (!isfinite(sig[i])) return BM_ERR_NONFINITE;
    }
    for (uint32_t s = 0u; s < p->n_src; s++) {
        if (src[s] >= cells) return BM_ERR_RANGE;
    }
    for (uint32_t s = 0u; s < p->n_sensors; s++) {
        if (sens[s] >= cells) return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gpu_ultrasound_westervelt_f32(
    bm_gpu_ultrasound *ctx, bm_ultrasound_buf p_in, bm_ultrasound_buf pprev_in,
    bm_ultrasound_buf src_idx_in, bm_ultrasound_buf src_sig_in,
    bm_ultrasound_buf sens_idx_in, bm_ultrasound_buf p_out,
    bm_ultrasound_buf pprev_out, bm_ultrasound_buf trace_out,
    bm_ultrasound_buf diag_out, const bm_ultrasound_westervelt_params *params,
    bm_ultrasound_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int priv = 0;
        bm_ultrasound_buf none = {NULL, 0u};
        bm_status st = wv_validate(ctx->dev, p_in, pprev_in, src_idx_in, src_sig_in,
                                   sens_idx_in, p_out, pprev_out, trace_out,
                                   diag_out, none, params, &priv);
        if (st != BM_OK) return st;
        const bm_ultrasound_westervelt_params *p = params;
        uint64_t work = (uint64_t)p->n_fields * p->nz * p->nx * p->n_steps;
        bm_ultrasound_mode eff = BM_ULTRASOUND_GPU;
        if (!resolve_mode(ctx, priv, work, 1048576ull, &eff)) return BM_ERR_ARG;
        if (eff == BM_ULTRASOUND_CPU) {
            return bm_cpu_ultrasound_westervelt_f32(
                f32_ro(p_in), f32_ro(pprev_in), u32_ro(src_idx_in),
                f32_ro(src_sig_in), u32_ro(sens_idx_in), f32_rw(p_out),
                f32_rw(pprev_out), f32_rw(trace_out), f32_rw(diag_out), p, info);
        }
        if (eff == BM_ULTRASOUND_HETERO) {
            st = wv_host_check(p, u32_ro(src_idx_in), f32_ro(src_sig_in),
                               u32_ro(sens_idx_in));
            if (st != BM_OK) return st;
        }
        const size_t plane = (size_t)p->nz * p->nx;
        uint32_t items = p->n_fields;
        us_out_stride outs[4] = {
            {p_out, (uint64_t)plane * 4u},
            {pprev_out, (uint64_t)plane * 4u},
            {trace_out, (uint64_t)p->n_sensors * p->n_steps * 4u},
            {diag_out, 16u}};
        uint64_t key = hetero_key(4u, ((uint64_t)p->n_fields << 32) | p->n_steps,
                                  ((uint64_t)p->nz << 32) | p->nx,
                                  ((uint64_t)p->n_src << 16) |
                                      ((uint64_t)p->n_sensors << 8) |
                                      (p->delta != 0.0f));
        us_run r;
        st = run_split(
            ctx, eff == BM_ULTRASOUND_HETERO, key, items, outs, 4u, info != NULL,
            ^bm_status(id<MTLCommandBuffer> c, BmUsSlot *s, uint32_t split, int nm) {
                return wv_encode_core(ctx, c, s, p_in, pprev_in, src_idx_in,
                                      src_sig_in, sens_idx_in, p_out, pprev_out,
                                      trace_out, diag_out, none, p, split, nm);
            },
            ^bm_status(uint32_t r0, uint32_t r1, us_cpu_stats *cs) {
                return bm_ultrasound_cpu_westervelt_range(
                    f32_ro(p_in), f32_ro(pprev_in), u32_ro(src_idx_in),
                    f32_ro(src_sig_in), u32_ro(sens_idx_in), f32_rw(p_out),
                    f32_rw(pprev_out), f32_rw(trace_out), f32_rw(diag_out), p, r0,
                    r1, cs);
            },
            &r);
        if (st != BM_OK) return st;
        fill_info_split(info, &r, p->n_steps, (size_t)items * plane);
        return BM_OK;
    }
}

// ===========================================================================
// 5. Kasai Doppler
// ===========================================================================

static bm_status dop_validate(id<MTLDevice> dev, bm_ultrasound_buf iq,
                              bm_ultrasound_buf vel, bm_ultrasound_buf var,
                              bm_ultrasound_buf pw, bm_ultrasound_buf rr,
                              bm_ultrasound_buf sum,
                              const bm_ultrasound_doppler_params *p, int *priv)
{
    bm_status st = bm_ultrasound_doppler_params_check(p);
    if (st != BM_OK) return st;
    size_t n = p->n_pix, n_iq = n * p->n_pulses * 8u;
    if (iq.buf == NULL || vel.buf == NULL || !check_opt(dev, iq, n_iq) ||
        !check_opt(dev, vel, n * 4u) || !check_opt(dev, var, n * 4u) ||
        !check_opt(dev, pw, n * 4u) || !check_opt(dev, rr, n * 16u) ||
        !check_opt(dev, sum, US_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    us_mtl_range ins[1] = {rng_of(iq, n_iq)};
    us_mtl_range outs[5] = {rng_of(vel, n * 4u), rng_of(var, n * 4u),
                            rng_of(pw, n * 4u), rng_of(rr, n * 16u),
                            rng_of(sum, US_SUM_BYTES)};
    if (any_overlap(outs, 5u, ins, 1u)) return BM_ERR_ARG;
    bm_ultrasound_buf all[6] = {iq, vel, var, pw, rr, sum};
    if (priv != NULL) *priv = any_private(all, 6u);
    return BM_OK;
}

static bm_status dop_encode_core(bm_gpu_ultrasound *ctx, id<MTLCommandBuffer> cb,
                                 BmUsSlot *slot, bm_ultrasound_buf iq,
                                 bm_ultrasound_buf vel, bm_ultrasound_buf var,
                                 bm_ultrasound_buf pw, bm_ultrasound_buf rr,
                                 bm_ultrasound_buf sum,
                                 const bm_ultrasound_doppler_params *p,
                                 uint32_t pix, int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmUsPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_ok(cache->pso[PSO_DOPPLER], 128u) ||
        !pso_ok(cache->pso[PSO_STATS_PART], 256u)) {
        return BM_ERR_METAL;
    }
    size_t needs[1] = {stat_parts_bytes(pix)};
    bm_status st = sc_prepare(ctx->dev, slot, needs, 1u);
    if (st != BM_OK) return st;
    DopK k;
    memset(&k, 0, sizeof k);
    float basis[3u * BM_ULTRASOUND_DOP_MAX_PULSES];
    memset(basis, 0, sizeof basis);
    k.p0 = 0u;
    k.p1 = pix;
    k.n_pulses = p->n_pulses;
    k.nb = bm_ultrasound_doppler_basis(p->n_pulses, p->wall, basis);
    k.has_var = var.buf != NULL;
    k.has_pow = pw.buf != NULL;
    k.has_r = rr.buf != NULL;
    bm_ultrasound_doppler_consts(p, k.k);
    size_t o_var = 0u, o_pw = 0u, o_rr = 0u;
    id<MTLBuffer> b_var = or_buf(var, mb_of(vel), &o_var, vel.off);
    id<MTLBuffer> b_pw = or_buf(pw, mb_of(vel), &o_pw, vel.off);
    id<MTLBuffer> b_rr = or_buf(rr, mb_of(vel), &o_rr, vel.off);
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, cache, slot->st_buf, 0u, (uint32_t)(sizeof(UsStatHost) / 4u));
    if (pix > 0u) {
        [enc setComputePipelineState:cache->pso[PSO_DOPPLER]];
        [enc setBuffer:mb_of(iq) offset:iq.off atIndex:0];
        [enc setBuffer:mb_of(vel) offset:vel.off atIndex:1];
        [enc setBuffer:b_var offset:o_var atIndex:2];
        [enc setBuffer:b_pw offset:o_pw atIndex:3];
        [enc setBuffer:b_rr offset:o_rr atIndex:4];
        [enc setBuffer:slot->st_buf offset:0 atIndex:5];
        [enc setBytes:&k length:sizeof k atIndex:6];
        [enc setBytes:basis length:sizeof basis atIndex:7];
        [enc dispatchThreads:MTLSizeMake(pix, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }
    enc_tail(enc, cache, slot, slot->bufs[0], mb_of(vel), vel.off, pix, 0u, sum,
             pix, pix, need_met);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_ultrasound_doppler_f32_encode(
    bm_gpu_ultrasound *ctx, void *cb, bm_ultrasound_buf iq_in,
    bm_ultrasound_buf vel_out, bm_ultrasound_buf var_out,
    bm_ultrasound_buf pow_out, bm_ultrasound_buf r_out,
    bm_ultrasound_buf summary, const bm_ultrasound_doppler_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        if (((__bridge id<MTLCommandBuffer>)cb).device != ctx->dev) return BM_ERR_ARG;
        bm_status st = dop_validate(ctx->dev, iq_in, vel_out, var_out, pow_out, r_out,
                                    summary, params, NULL);
        if (st != BM_OK) return st;
        return run_encode(
            ctx, cb, params->n_pix,
            ^bm_status(id<MTLCommandBuffer> c, BmUsSlot *s, uint32_t split, int nm) {
                return dop_encode_core(ctx, c, s, iq_in, vel_out, var_out, pow_out,
                                       r_out, summary, params, split, nm);
            },
            summary.buf != NULL);
    }
}

bm_status bm_gpu_ultrasound_doppler_f32(
    bm_gpu_ultrasound *ctx, bm_ultrasound_buf iq_in, bm_ultrasound_buf vel_out,
    bm_ultrasound_buf var_out, bm_ultrasound_buf pow_out,
    bm_ultrasound_buf r_out, const bm_ultrasound_doppler_params *params,
    bm_ultrasound_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int priv = 0;
        bm_ultrasound_buf none = {NULL, 0u};
        bm_status st = dop_validate(ctx->dev, iq_in, vel_out, var_out, pow_out, r_out,
                                    none, params, &priv);
        if (st != BM_OK) return st;
        const bm_ultrasound_doppler_params *p = params;
        uint64_t work = (uint64_t)p->n_pix * p->n_pulses;
        bm_ultrasound_mode eff = BM_ULTRASOUND_GPU;
        if (!resolve_mode(ctx, priv, work, 65536ull, &eff)) return BM_ERR_ARG;
        if (eff == BM_ULTRASOUND_CPU) {
            return bm_cpu_ultrasound_doppler_f32(f32_ro(iq_in), f32_rw(vel_out),
                                                 f32_rw(var_out), f32_rw(pow_out),
                                                 f32_rw(r_out), p, info);
        }
        uint32_t items = p->n_pix;
        us_out_stride outs[4] = {{vel_out, 4u}, {var_out, 4u}, {pow_out, 4u},
                                 {r_out, 16u}};
        uint64_t key = hetero_key(5u, p->n_pix, p->n_pulses, p->wall);
        us_run r;
        st = run_split(
            ctx, eff == BM_ULTRASOUND_HETERO, key, items, outs, 4u, info != NULL,
            ^bm_status(id<MTLCommandBuffer> c, BmUsSlot *s, uint32_t split, int nm) {
                return dop_encode_core(ctx, c, s, iq_in, vel_out, var_out, pow_out,
                                       r_out, none, p, split, nm);
            },
            ^bm_status(uint32_t r0, uint32_t r1, us_cpu_stats *cs) {
                return bm_ultrasound_cpu_doppler_range(
                    f32_ro(iq_in), f32_rw(vel_out), f32_rw(var_out),
                    f32_rw(pow_out), f32_rw(r_out), p, r0, r1, cs);
            },
            &r);
        if (st != BM_OK) return st;
        fill_info_split(info, &r, 0u, items);
        return BM_OK;
    }
}

// ===========================================================================
// 6. Photoacoustic back-projection and forward projection
// ===========================================================================

static bm_status pat_validate(id<MTLDevice> dev, bm_ultrasound_buf in,
                              bm_ultrasound_buf xy, bm_ultrasound_buf wt,
                              bm_ultrasound_buf out, bm_ultrasound_buf sum,
                              const bm_ultrasound_pat_params *p, int *priv)
{
    bm_status st = bm_ultrasound_pat_params_check(p);
    if (st != BM_OK) return st;
    const int fwd = p->mode == BM_ULTRASOUND_PAT_FORWARD;
    size_t n_sig = (size_t)p->n_frames * p->n_sensors * p->n_t * 4u;
    size_t n_img = (size_t)p->n_frames * p->ny * p->nx * 4u;
    size_t n_in = fwd ? n_img : n_sig, n_out = fwd ? n_sig : n_img;
    if (in.buf == NULL || xy.buf == NULL || out.buf == NULL ||
        !check_opt(dev, in, n_in) ||
        !check_opt(dev, xy, (size_t)p->n_sensors * 8u) ||
        !check_opt(dev, wt, (size_t)p->n_sensors * 4u) ||
        !check_opt(dev, out, n_out) || !check_opt(dev, sum, US_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    us_mtl_range ins[3] = {rng_of(in, n_in), rng_of(xy, (size_t)p->n_sensors * 8u),
                           rng_of(wt, (size_t)p->n_sensors * 4u)};
    us_mtl_range outs[2] = {rng_of(out, n_out), rng_of(sum, US_SUM_BYTES)};
    if (any_overlap(outs, 2u, ins, 3u)) return BM_ERR_ARG;
    bm_ultrasound_buf all[5] = {in, xy, wt, out, sum};
    if (priv != NULL) *priv = any_private(all, 5u);
    return BM_OK;
}

static bm_status pat_encode_core(bm_gpu_ultrasound *ctx, id<MTLCommandBuffer> cb,
                                 BmUsSlot *slot, bm_ultrasound_buf in,
                                 bm_ultrasound_buf xy, bm_ultrasound_buf wt,
                                 bm_ultrasound_buf out, bm_ultrasound_buf sum,
                                 const bm_ultrasound_pat_params *p, uint32_t rows,
                                 int need_met)
{
    if (ctx != nil && lazy_cache_get(ctx) == nil) return BM_ERR_METAL;
    BmUsPsoCache *cache = lazy_cache_get(ctx);
    if (!pso_ok(cache->pso[PSO_PAT_BP], 128u) ||
        !pso_ok(cache->pso[PSO_PAT_FWD], 256u) ||
        !pso_ok(cache->pso[PSO_STATS_PART], 256u)) {
        return BM_ERR_METAL;
    }
    const int fwd = p->mode == BM_ULTRASOUND_PAT_FORWARD;
    const int ubp = p->mode == BM_ULTRASOUND_PAT_UBP;
    const uint32_t row_len = fwd ? p->n_t : p->nx;
    uint64_t n_vals = (uint64_t)rows * row_len;
    uint32_t frames = fwd ? 0u : (rows + p->ny - 1u) / p->ny;
    size_t bs_bytes = ubp ? (size_t)frames * p->n_sensors * p->n_t * 4u : 16u;
    size_t needs[3] = {16u, bs_bytes, stat_parts_bytes(n_vals)};
    bm_status st = sc_prepare(ctx->dev, slot, needs, 3u);
    if (st != BM_OK) return st;
    PatK k;
    memset(&k, 0, sizeof k);
    k.r0 = 0u;
    k.r1 = rows;
    k.n_sensors = p->n_sensors;
    k.n_t = p->n_t;
    k.ny = p->ny;
    k.nx = p->nx;
    k.mode = p->mode;
    k.has_w = wt.buf != NULL;
    k.c = p->c;
    k.fs = p->fs;
    k.t0 = p->t0;
    k.inv_c = (float)(1.0 / (double)p->c);
    k.inv_fs = (float)(1.0 / (double)p->fs);
    k.x0 = p->x0;
    k.dx = p->dx;
    k.y0 = p->y0;
    k.dy = p->dy;
    size_t o_wt = 0u;
    id<MTLBuffer> b_wt = or_buf(wt, mb_of(xy), &o_wt, xy.off);
    id<MTLBuffer> om = slot->bufs[0];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    enc_zero(enc, cache, slot->st_buf, 0u, (uint32_t)(sizeof(UsStatHost) / 4u));
    [enc setComputePipelineState:cache->pso[PSO_PAT_OMEGA]];
    [enc setBuffer:mb_of(xy) offset:xy.off atIndex:0];
    [enc setBuffer:b_wt offset:o_wt atIndex:1];
    [enc setBuffer:om offset:0 atIndex:2];
    [enc setBuffer:slot->st_buf offset:0 atIndex:3];
    [enc setBytes:&k length:sizeof k atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
    if (rows > 0u) {
        if (fwd) {
            enc_zero(enc, cache, mb_of(out), out.off, (uint32_t)n_vals);
            [enc setComputePipelineState:cache->pso[PSO_PAT_FWD]];
            [enc setBuffer:mb_of(in) offset:in.off atIndex:0];
            [enc setBuffer:mb_of(xy) offset:xy.off atIndex:1];
            [enc setBuffer:b_wt offset:o_wt atIndex:2];
            [enc setBuffer:om offset:0 atIndex:3];
            [enc setBuffer:mb_of(out) offset:out.off atIndex:4];
            [enc setBuffer:slot->st_buf offset:0 atIndex:5];
            [enc setBytes:&k length:sizeof k atIndex:6];
            [enc dispatchThreads:MTLSizeMake(p->nx * p->ny, rows, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            [enc setComputePipelineState:cache->pso[PSO_CHECK_FINITE]];
            uint32_t nv = (uint32_t)n_vals;
            [enc setBuffer:mb_of(out) offset:out.off atIndex:0];
            [enc setBuffer:slot->st_buf offset:0 atIndex:1];
            [enc setBytes:&nv length:sizeof nv atIndex:2];
            [enc dispatchThreads:MTLSizeMake(nv, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        } else {
            id<MTLBuffer> sig = mb_of(in);
            size_t sig_off = in.off;
            if (ubp) {
                [enc setComputePipelineState:cache->pso[PSO_PAT_DERIV]];
                [enc setBuffer:mb_of(in) offset:in.off atIndex:0];
                [enc setBuffer:slot->bufs[1] offset:0 atIndex:1];
                [enc setBytes:&k length:sizeof k atIndex:2];
                [enc setBytes:&frames length:sizeof frames atIndex:3];
                [enc dispatchThreads:MTLSizeMake(p->n_t, frames * p->n_sensors, 1u)
                    threadsPerThreadgroup:MTLSizeMake(64u, 4u, 1u)];
                sig = slot->bufs[1];
                sig_off = 0u;
            }
            [enc setComputePipelineState:cache->pso[PSO_PAT_BP]];
            [enc setBuffer:sig offset:sig_off atIndex:0];
            [enc setBuffer:mb_of(xy) offset:xy.off atIndex:1];
            [enc setBuffer:b_wt offset:o_wt atIndex:2];
            [enc setBuffer:om offset:0 atIndex:3];
            [enc setBuffer:mb_of(out) offset:out.off atIndex:4];
            [enc setBuffer:slot->st_buf offset:0 atIndex:5];
            [enc setBytes:&k length:sizeof k atIndex:6];
            [enc dispatchThreads:MTLSizeMake(p->nx, rows, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 4u, 1u)];
        }
    }
    enc_tail(enc, cache, slot, slot->bufs[2], mb_of(out), out.off,
             (uint32_t)n_vals, 0u, sum, rows, (uint32_t)n_vals, need_met);
    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_ultrasound_pat_f32_encode(
    bm_gpu_ultrasound *ctx, void *cb, bm_ultrasound_buf data_in,
    bm_ultrasound_buf sensor_xy_in, bm_ultrasound_buf weight_in,
    bm_ultrasound_buf data_out, bm_ultrasound_buf summary,
    const bm_ultrasound_pat_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        if (((__bridge id<MTLCommandBuffer>)cb).device != ctx->dev) return BM_ERR_ARG;
        bm_status st = pat_validate(ctx->dev, data_in, sensor_xy_in, weight_in,
                                    data_out, summary, params, NULL);
        if (st != BM_OK) return st;
        uint32_t rows = params->mode == BM_ULTRASOUND_PAT_FORWARD
                            ? params->n_frames * params->n_sensors
                            : params->n_frames * params->ny;
        return run_encode(
            ctx, cb, rows,
            ^bm_status(id<MTLCommandBuffer> c, BmUsSlot *s, uint32_t split, int nm) {
                return pat_encode_core(ctx, c, s, data_in, sensor_xy_in, weight_in,
                                       data_out, summary, params, split, nm);
            },
            summary.buf != NULL);
    }
}

static bm_status pat_host_check(const float *xy, const float *wt, uint32_t n)
{
    for (uint32_t d = 0u; d < n; d++) {
        if (!isfinite(xy[2u * d]) || !isfinite(xy[2u * d + 1u]) ||
            (wt != NULL && !isfinite(wt[d]))) {
            return BM_ERR_NONFINITE;
        }
    }
    return BM_OK;
}

bm_status bm_gpu_ultrasound_pat_f32(bm_gpu_ultrasound *ctx,
                                    bm_ultrasound_buf data_in,
                                    bm_ultrasound_buf sensor_xy_in,
                                    bm_ultrasound_buf weight_in,
                                    bm_ultrasound_buf data_out,
                                    const bm_ultrasound_pat_params *params,
                                    bm_ultrasound_info *info)
{
    if (ctx == NULL) return BM_ERR_ARG;
    @autoreleasepool {
        int priv = 0;
        bm_ultrasound_buf none = {NULL, 0u};
        bm_status st = pat_validate(ctx->dev, data_in, sensor_xy_in, weight_in,
                                    data_out, none, params, &priv);
        if (st != BM_OK) return st;
        const bm_ultrasound_pat_params *p = params;
        const int fwd = p->mode == BM_ULTRASOUND_PAT_FORWARD;
        uint64_t work = (uint64_t)p->n_frames * p->ny * p->nx * p->n_sensors;
        bm_ultrasound_mode eff = BM_ULTRASOUND_GPU;
        if (!resolve_mode(ctx, priv, work, 262144ull, &eff)) return BM_ERR_ARG;
        if (eff == BM_ULTRASOUND_CPU) {
            return bm_cpu_ultrasound_pat_f32(f32_ro(data_in), f32_ro(sensor_xy_in),
                                             f32_ro(weight_in), f32_rw(data_out),
                                             p, info);
        }
        if (eff == BM_ULTRASOUND_HETERO) {
            st = pat_host_check(f32_ro(sensor_xy_in), f32_ro(weight_in),
                                p->n_sensors);
            if (st != BM_OK) return st;
        }
        uint32_t items = fwd ? p->n_frames * p->n_sensors : p->n_frames * p->ny;
        uint32_t row_len = fwd ? p->n_t : p->nx;
        us_out_stride outs[1] = {{data_out, (uint64_t)row_len * 4u}};
        uint64_t key = hetero_key(6u, ((uint64_t)p->n_frames << 32) | p->n_sensors,
                                  ((uint64_t)p->ny << 32) | p->nx,
                                  ((uint64_t)p->n_t << 4) | p->mode);
        us_run r;
        st = run_split(
            ctx, eff == BM_ULTRASOUND_HETERO, key, items, outs, 1u, info != NULL,
            ^bm_status(id<MTLCommandBuffer> c, BmUsSlot *s, uint32_t split, int nm) {
                return pat_encode_core(ctx, c, s, data_in, sensor_xy_in, weight_in,
                                       data_out, none, p, split, nm);
            },
            ^bm_status(uint32_t r0, uint32_t r1, us_cpu_stats *cs) {
                return bm_ultrasound_cpu_pat_range(
                    f32_ro(data_in), f32_ro(sensor_xy_in), f32_ro(weight_in),
                    f32_rw(data_out), p, r0, r1, cs);
            },
            &r);
        if (st != BM_OK) return st;
        fill_info_split(info, &r, 0u, (size_t)items * row_len);
        return BM_OK;
    }
}
