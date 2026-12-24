// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/xray.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computational Crystallography, X-Ray/Neutron
// Diffraction, Debye PDF, Rietveld Refinement, 3D CDI Phase Retrieval,
// Dynamical Electron Diffraction, and SAXS/SANS engine. Zero SVE outside
// streaming mode; zero Apple compute frameworks.

#define BM_XRAY_HIDDEN __attribute__((visibility("hidden")))
#define XR_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define XR_ST_NONFINITE 1u
#define XR_ST_RANGE 2u
#define XR_ST_MEMORY 4u
#define XR_PI 3.14159265358979323846264338327950288
#define XR_TWO_PI 6.28318530717958647692528676655900577
#define XR_DEG2RAD (XR_PI / 180.0)
#define XR_RAD2DEG (180.0 / XR_PI)
#define XR_LN2 0.693147180559945309417232121458176568
#define XR_SQRT_LN2_PI 0.469718639349825666886122146350949328 // sqrt(ln2 / pi)

// ---------------------------------------------------------------------------
// Performance-Core Detection, Pool Wrapper & Per-Thread TLS Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_xr_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_xr_pcores = 1u;

static void detect_xr_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_XRAY_MAX_THREADS) cores = BM_XRAY_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_xr_pcores = cores;
}

BM_XRAY_HIDDEN uint32_t bm_xray_pcores(void)
{
    pthread_once(&g_xr_pcores_once, detect_xr_pcores);
    return g_xr_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_xray_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

typedef struct xr_pool_wrap {
    void (*fn)(void *, uint32_t, uint32_t);
    void *ctx;
    uint32_t parts;
} xr_pool_wrap;

static void xr_pool_tramp(void *raw, uint32_t idx)
{
    xr_pool_wrap *w = (xr_pool_wrap *)raw;
    w->fn(w->ctx, idx, w->parts);
}

static void xr_pool_run(void (*fn)(void *, uint32_t, uint32_t), void *ctx,
                        uint32_t parts)
{
    if (parts <= 1u) {
        fn(ctx, 0u, 1u);
        return;
    }
    xr_pool_wrap w = {fn, ctx, parts};
    bm_sme_pool_run(xr_pool_tramp, &w, parts);
}

#define XR_TLS_SLOTS 16u

typedef struct xr_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} xr_tls_slot;

typedef struct xr_tls_pool {
    xr_tls_slot slots[XR_TLS_SLOTS];
} xr_tls_pool;

static pthread_once_t g_xr_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_xr_tls_key;

static void xr_tls_destroy(void *p)
{
    xr_tls_pool *tp = (xr_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < XR_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void xr_tls_key_init(void)
{
    pthread_key_create(&g_xr_tls_key, xr_tls_destroy);
}

static void *xr_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_xr_tls_once, xr_tls_key_init);
        xr_tls_pool *tp = (xr_tls_pool *)pthread_getspecific(g_xr_tls_key);
        if (tp == NULL) {
            tp = (xr_tls_pool *)calloc(1u, sizeof(xr_tls_pool));
            if (tp != NULL) pthread_setspecific(g_xr_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < XR_TLS_SLOTS; i++) {
                if (!tp->slots[i].in_use) {
                    if (tp->slots[i].cap < bytes) {
                        void *np = realloc(tp->slots[i].ptr, bytes);
                        if (np == NULL) return NULL;
                        tp->slots[i].ptr = np;
                        tp->slots[i].cap = bytes;
                    }
                    tp->slots[i].in_use = 1;
                    *slot_out = (int)i;
                    return tp->slots[i].ptr;
                }
            }
        }
    }
    return malloc(bytes);
}

static void xr_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < XR_TLS_SLOTS) {
        xr_tls_pool *tp = (xr_tls_pool *)pthread_getspecific(g_xr_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap, Finiteness, Subnormal Parity, & Scaled SSQ Helpers
// ---------------------------------------------------------------------------

typedef struct xr_ptr_range {
    const void *ptr;
    size_t len;
} xr_ptr_range;

static inline int ptr_ranges_overlap(xr_ptr_range a, xr_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const xr_ptr_range *outs, size_t n_outs,
                              const xr_ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline bm_status flags_to_status(uint32_t fl)
{
    if ((fl & XR_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & XR_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & XR_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int is_pow2_u32(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
}

// Positive float32 guard matching Apple G16 FTZ threshold (FLT_MIN).
static inline int check_pos_f32(float v)
{
    if (!isfinite(v) || !(v >= FLT_MIN)) return 0;
    float inv = 1.0f / v;
    return isfinite(inv) && inv > 0.0f;
}

static inline int check_prod_pos_f32(float a, float b)
{
    if (!isfinite(a) || !isfinite(b)) return 0;
    float p = a * b;
    if (!isfinite(p) || !(p >= FLT_MIN)) return 0;
    float inv = 1.0f / p;
    return isfinite(inv) && inv > 0.0f;
}

static inline int scan_finite_f32(const float *a, size_t n)
{
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t v = vld1q_f32(a + i);
        float32x4_t d = vsubq_f32(v, v);
        uint32x4_t ok = vceqq_f32(d, vdupq_n_f32(0.0f));
        if (vminvq_u32(ok) == 0u) return 0;
    }
    for (; i < n; i++) {
        if (!isfinite(a[i])) return 0;
    }
    return 1;
}

static inline double safe_hypot2_d(double a, double b)
{
    double aa = fabs(a), ab = fabs(b);
    double mx = aa > ab ? aa : ab;
    if (mx == 0.0) return 0.0;
    double ra = a / mx, rb = b / mx;
    return mx * sqrt(ra * ra + rb * rb);
}

static inline double safe_hypot3_d(double a, double b, double c)
{
    double aa = fabs(a), ab = fabs(b), ac = fabs(c);
    double mx = aa > ab ? aa : ab;
    if (ac > mx) mx = ac;
    if (mx == 0.0) return 0.0;
    double ra = a / mx, rb = b / mx, rc = c / mx;
    return mx * sqrt(ra * ra + rb * rb + rc * rc);
}

static inline double safe_copysign_d(double mag, double sgn)
{
    return sgn < 0.0 ? -fabs(mag) : fabs(mag);
}

static inline void ssq_add_d(double *sc, double *ss, double x)
{
    double ax = fabs(x);
    if (ax == 0.0) return;
    if (!isfinite(ax)) {
        *sc = ax;
        *ss = 1.0;
        return;
    }
    if (!isfinite(*sc)) return;
    if (*sc == 0.0) {
        *sc = ax;
        *ss = 1.0;
    } else if (ax > *sc) {
        double r = *sc / ax;
        *ss = 1.0 + (*ss) * (r * r);
        *sc = ax;
    } else {
        double r = ax / (*sc);
        *ss += r * r;
    }
}

static inline void ssq_merge_d(double *sc, double *ss, double b_sc, double b_ss)
{
    if (b_sc == 0.0) return;
    if (!isfinite(b_sc) || !isfinite(b_ss)) {
        *sc = b_sc;
        *ss = b_ss;
        return;
    }
    if (!isfinite(*sc)) return;
    if (*sc == 0.0) {
        *sc = b_sc;
        *ss = b_ss;
    } else if (b_sc > *sc) {
        double r = *sc / b_sc;
        *ss = b_ss + (*ss) * (r * r);
        *sc = b_sc;
    } else {
        double r = b_sc / (*sc);
        *ss += b_ss * (r * r);
    }
}

// ---------------------------------------------------------------------------
// Fast Accurate Normal-Mode NEON Math (IEEE-Exact on Non-Finite Inputs)
// ---------------------------------------------------------------------------

// Accurate NEON expf(x) for x in [-88, 88], restoring exact IEEE expf on any
// non-finite or out-of-range element.
static inline float32x4_t xr_vexpq_f32(float32x4_t x)
{
    float32x4_t d = vsubq_f32(x, x);
    uint32x4_t fin = vceqq_f32(d, vdupq_n_f32(0.0f));
    if (vminvq_u32(fin) == 0u) {
        float tmp[4];
        vst1q_f32(tmp, x);
        for (int k = 0; k < 4; k++) tmp[k] = expf(tmp[k]);
        return vld1q_f32(tmp);
    }
    float32x4_t lo = vdupq_n_f32(-87.3f);
    float32x4_t hi = vdupq_n_f32(88.3f);
    uint32x4_t in_rng = vandq_u32(vcgeq_f32(x, lo), vcleq_f32(x, hi));
    if (vminvq_u32(in_rng) == 0u) {
        float tmp[4];
        vst1q_f32(tmp, x);
        for (int k = 0; k < 4; k++) tmp[k] = expf(tmp[k]);
        return vld1q_f32(tmp);
    }
    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    float32x4_t n_f = vrndnq_f32(vmulq_f32(x, inv_ln2));
    int32x4_t n_i = vcvtq_s32_f32(n_f);
    float32x4_t r = vfmsq_f32(x, n_f, ln2_hi);
    r = vfmsq_f32(r, n_f, ln2_lo);
    // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vfmaq_f32(r, p, vmulq_f32(r, r));
    p = vaddq_f32(p, vdupq_n_f32(1.0f));
    int32x4_t pow2_i = vshlq_n_s32(vaddq_s32(n_i, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2_i));
}

// Accurate NEON sincos(2*pi*u) where u is in cycles; reduces u to [-0.5, 0.5]
// exactly via nearest integer before multiplying by 2*pi, restoring exact IEEE
// on any non-finite input.
static inline void xr_vsincos_cycles_f32(float32x4_t u, float32x4_t *s_out,
                                         float32x4_t *c_out)
{
    float32x4_t d = vsubq_f32(u, u);
    uint32x4_t fin = vceqq_f32(d, vdupq_n_f32(0.0f));
    uint32x4_t small = vcleq_f32(vabsq_f32(u), vdupq_n_f32(65536.0f));
    if (vminvq_u32(vandq_u32(fin, small)) == 0u) {
        float ut[4], st[4], ct[4];
        vst1q_f32(ut, u);
        for (int k = 0; k < 4; k++) {
            double ud = (double)ut[k];
            double frac = isfinite(ud) ? (ud - rint(ud)) : ud;
            double a = XR_TWO_PI * frac;
            st[k] = (float)sin(a);
            ct[k] = (float)cos(a);
        }
        *s_out = vld1q_f32(st);
        *c_out = vld1q_f32(ct);
        return;
    }
    // Map cycles u -> quadrant q = nearest(4*u), r = 2*pi*(u - q/4) in [-pi/4, pi/4]
    float32x4_t u4 = vmulq_f32(u, vdupq_n_f32(4.0f));
    float32x4_t qf = vrndnq_f32(u4);
    int32x4_t qi = vcvtq_s32_f32(qf);
    float32x4_t du = vfmsq_f32(u, qf, vdupq_n_f32(0.25f));
    float32x4_t x = vmulq_f32(du, vdupq_n_f32((float)XR_TWO_PI));
    float32x4_t x2 = vmulq_f32(x, x);
    // sin(x) on [-pi/4, pi/4]
    float32x4_t sp = vdupq_n_f32(-1.9515295891e-4f);
    sp = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), sp, x2);
    sp = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), sp, x2);
    float32x4_t sv = vfmaq_f32(x, vmulq_f32(sp, x2), x);
    // cos(x) on [-pi/4, pi/4]
    float32x4_t cp = vdupq_n_f32(2.443315711809948e-5f);
    cp = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), cp, x2);
    cp = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), cp, x2);
    cp = vfmaq_f32(vdupq_n_f32(-0.5f), cp, x2);
    float32x4_t cv = vfmaq_f32(vdupq_n_f32(1.0f), cp, x2);

    uint32x4_t q1 = vtstq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(1u));
    uint32x4_t q2 = vtstq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(2u));
    float32x4_t s0 = vbslq_f32(q1, cv, sv);
    float32x4_t c0 = vbslq_f32(q1, vnegq_f32(sv), cv);
    *s_out = vbslq_f32(q2, vnegq_f32(s0), s0);
    *c_out = vbslq_f32(q2, vnegq_f32(c0), c0);
}

// Accurate NEON sincos(x) in radians using Cody-Waite reduction on |x| < 1e5.
static inline void xr_vsincos_rad_f32(float32x4_t x, float32x4_t *s_out,
                                      float32x4_t *c_out)
{
    float32x4_t d = vsubq_f32(x, x);
    uint32x4_t fin = vceqq_f32(d, vdupq_n_f32(0.0f));
    uint32x4_t small = vcleq_f32(vabsq_f32(x), vdupq_n_f32(65536.0f));
    if (vminvq_u32(vandq_u32(fin, small)) == 0u) {
        float xt[4], st[4], ct[4];
        vst1q_f32(xt, x);
        for (int k = 0; k < 4; k++) {
            st[k] = sinf(xt[k]);
            ct[k] = cosf(xt[k]);
        }
        *s_out = vld1q_f32(st);
        *c_out = vld1q_f32(ct);
        return;
    }
    const float32x4_t inv_pio2 = vdupq_n_f32(0.63661977236758134308f);
    const float32x4_t pio2_1 = vdupq_n_f32(1.5707962512969970703125f);
    const float32x4_t pio2_2 = vdupq_n_f32(7.54978941586159635335e-8f);
    const float32x4_t pio2_3 = vdupq_n_f32(5.39030252995776476554e-15f);
    float32x4_t qf = vrndnq_f32(vmulq_f32(x, inv_pio2));
    int32x4_t qi = vcvtq_s32_f32(qf);
    float32x4_t r = vfmsq_f32(x, qf, pio2_1);
    r = vfmsq_f32(r, qf, pio2_2);
    r = vfmsq_f32(r, qf, pio2_3);
    float32x4_t r2 = vmulq_f32(r, r);

    float32x4_t sp = vdupq_n_f32(-1.9515295891e-4f);
    sp = vfmaq_f32(vdupq_n_f32(8.3321608736e-3f), sp, r2);
    sp = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), sp, r2);
    float32x4_t sv = vfmaq_f32(r, vmulq_f32(sp, r2), r);

    float32x4_t cp = vdupq_n_f32(2.443315711809948e-5f);
    cp = vfmaq_f32(vdupq_n_f32(-1.388731625493765e-3f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), cp, r2);
    cp = vfmaq_f32(vdupq_n_f32(-0.5f), cp, r2);
    float32x4_t cv = vfmaq_f32(vdupq_n_f32(1.0f), cp, r2);

    uint32x4_t q1 = vtstq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(1u));
    uint32x4_t q2 = vtstq_u32(vreinterpretq_u32_s32(qi), vdupq_n_u32(2u));
    float32x4_t s0 = vbslq_f32(q1, cv, sv);
    float32x4_t c0 = vbslq_f32(q1, vnegq_f32(sv), cv);
    *s_out = vbslq_f32(q2, vnegq_f32(s0), s0);
    *c_out = vbslq_f32(q2, vnegq_f32(c0), c0);
}

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (ARG > NONFINITE > RANGE)
// ---------------------------------------------------------------------------

bm_xray_sfac_params bm_xray_sfac_params_default(uint32_t n_refl,
                                                uint32_t n_atoms,
                                                uint32_t n_types,
                                                float a_cubic)
{
    bm_xray_sfac_params p;
    memset(&p, 0, sizeof p);
    p.n_refl = n_refl;
    p.n_atoms = n_atoms;
    p.n_types = n_types;
    float inv_a2 = (isfinite(a_cubic) && a_cubic >= FLT_MIN)
                       ? (1.0f / (a_cubic * a_cubic))
                       : 0.0f;
    p.g_star[0] = inv_a2;
    p.g_star[1] = inv_a2;
    p.g_star[2] = inv_a2;
    p.f_scale = 1.0f;
    return p;
}

bm_xray_debye_params bm_xray_debye_params_default(uint32_t n_atoms,
                                                  uint32_t n_types,
                                                  uint32_t n_q, uint32_t n_r)
{
    bm_xray_debye_params p;
    memset(&p, 0, sizeof p);
    p.n_atoms = n_atoms;
    p.n_types = n_types;
    p.n_q = n_q;
    p.n_r = n_r;
    return p;
}

bm_xray_rietveld_params bm_xray_rietveld_params_default(uint32_t n_scans,
                                                        uint32_t n_pts,
                                                        uint32_t n_peaks,
                                                        uint32_t max_iters)
{
    bm_xray_rietveld_params p;
    memset(&p, 0, sizeof p);
    p.n_scans = n_scans;
    p.n_pts = n_pts;
    p.n_peaks = n_peaks;
    p.n_bg = 3u;
    p.max_iters = max_iters;
    p.refine_mask = (1u << (7u + p.n_bg)) - 1u;
    p.wavelength = 1.5406f;
    p.damping = 1e-3f;
    p.tol = 1e-6f;
    return p;
}

bm_xray_cdi3d_params bm_xray_cdi3d_params_default(uint32_t nx, uint32_t ny,
                                                  uint32_t nz, uint32_t n_iters,
                                                  bm_xray_cdi_algo algo,
                                                  float beta)
{
    bm_xray_cdi3d_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.nz = nz;
    p.n_iters = n_iters;
    p.algo = algo;
    p.beta = beta;
    return p;
}

bm_xray_bloch_params bm_xray_bloch_params_default(uint32_t n_tilts,
                                                  uint32_t n_beams,
                                                  uint32_t n_thick,
                                                  float k_mag)
{
    bm_xray_bloch_params p;
    memset(&p, 0, sizeof p);
    p.n_tilts = n_tilts;
    p.n_beams = n_beams;
    p.n_thick = n_thick;
    p.incident_beam = 0u;
    p.k_mag = k_mag;
    return p;
}

bm_xray_saxs_params bm_xray_saxs_params_default(uint32_t n_models, uint32_t n_q,
                                                bm_xray_saxs_shape shape,
                                                bm_xray_saxs_pd pd_dist)
{
    bm_xray_saxs_params p;
    memset(&p, 0, sizeof p);
    p.n_models = n_models;
    p.n_q = n_q;
    p.shape = shape;
    p.pd_dist = pd_dist;
    p.pd_pts = pd_dist != BM_XRAY_SAXS_PD_NONE ? 15u : 1u;
    return p;
}

bm_status bm_xray_sfac_params_check(const bm_xray_sfac_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_XRAY_MAX_THREADS ||
        p->n_refl == 0u || p->n_refl > BM_XRAY_SFAC_MAX_REFL ||
        p->n_atoms == 0u || p->n_atoms > BM_XRAY_SFAC_MAX_ATOMS ||
        p->n_types == 0u || p->n_types > BM_XRAY_SFAC_MAX_TYPES) {
        return BM_ERR_ARG;
    }
    for (int i = 0; i < 6; i++) {
        if (!isfinite(p->g_star[i])) return BM_ERR_NONFINITE;
    }
    if (!isfinite(p->f_scale)) return BM_ERR_NONFINITE;
    if (p->f_scale != 0.0f && !check_pos_f32(p->f_scale)) return BM_ERR_RANGE;

    // Sylvester positive-definiteness check for reciprocal metric tensor G*
    double g11 = (double)p->g_star[0];
    double g22 = (double)p->g_star[1];
    double g33 = (double)p->g_star[2];
    double g12 = (double)p->g_star[3];
    double g13 = (double)p->g_star[4];
    double g23 = (double)p->g_star[5];
    if (!check_pos_f32(p->g_star[0]) || !check_pos_f32(p->g_star[1]) ||
        !check_pos_f32(p->g_star[2]) ||
        !check_prod_pos_f32(p->g_star[0], p->g_star[1]) ||
        !check_prod_pos_f32(p->g_star[1], p->g_star[2]) ||
        !check_prod_pos_f32(p->g_star[0], p->g_star[2])) {
        return BM_ERR_RANGE;
    }
    double m2 = g11 * g22 - g12 * g12;
    double det = g11 * (g22 * g33 - g23 * g23) - g12 * (g12 * g33 - g23 * g13) +
                 g13 * (g12 * g23 - g22 * g13);
    if (!isfinite(m2) || !isfinite(det) || !(m2 >= (double)FLT_MIN) ||
        !(det >= (double)FLT_MIN)) {
        return BM_ERR_RANGE;
    }
    uint64_t out_bytes = (uint64_t)p->n_refl * BM_XRAY_SFAC_OUT_STRIDE * 4ull;
    uint64_t at_bytes = (uint64_t)p->n_atoms * BM_XRAY_SFAC_ATOM_STRIDE * 4ull;
    if (out_bytes > (uint64_t)UINT32_MAX || at_bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_xray_debye_params_check(const bm_xray_debye_params *p)
{
    if (p == NULL || (p->flags & ~BM_XRAY_DEBYE_FLAG_LORCH) != 0u ||
        p->threads > BM_XRAY_MAX_THREADS || p->n_atoms == 0u ||
        p->n_atoms > BM_XRAY_DEBYE_MAX_ATOMS || p->n_types == 0u ||
        p->n_types > BM_XRAY_DEBYE_MAX_TYPES || p->n_q == 0u ||
        p->n_q > BM_XRAY_DEBYE_MAX_Q || p->n_r > BM_XRAY_DEBYE_MAX_R) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_xray_rietveld_params_check(const bm_xray_rietveld_params *p)
{
    if (p == NULL || (p->flags & ~BM_XRAY_RIETVELD_FLAG_FIXED_ITERS) != 0u ||
        p->threads > BM_XRAY_MAX_THREADS || p->n_scans == 0u ||
        p->n_scans > BM_XRAY_RIETVELD_MAX_SCANS || p->n_pts == 0u ||
        p->n_pts > BM_XRAY_RIETVELD_MAX_PTS || p->n_peaks == 0u ||
        p->n_peaks > BM_XRAY_RIETVELD_MAX_PEAKS ||
        p->n_bg > BM_XRAY_RIETVELD_MAX_BG ||
        p->max_iters > BM_XRAY_RIETVELD_MAX_ITERS) {
        return BM_ERR_ARG;
    }
    uint32_t valid_mask = (1u << (7u + p->n_bg)) - 1u;
    if ((p->refine_mask & ~valid_mask) != 0u) return BM_ERR_ARG;
    if (!isfinite(p->wavelength) || !isfinite(p->damping) || !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (!check_pos_f32(p->wavelength) || p->damping < 0.0f || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (p->damping > 0.0f && !check_pos_f32(p->damping)) return BM_ERR_RANGE;
    uint64_t y_bytes = (uint64_t)p->n_scans * p->n_pts * 4ull;
    if (y_bytes > (uint64_t)UINT32_MAX || y_bytes * 4ull > XR_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_xray_cdi3d_params_check(const bm_xray_cdi3d_params *p)
{
    if (p == NULL || (p->flags & ~BM_XRAY_CDI_FLAG_REAL_POS) != 0u ||
        p->threads > BM_XRAY_MAX_THREADS || !is_pow2_u32(p->nx) ||
        !is_pow2_u32(p->ny) || !is_pow2_u32(p->nz) ||
        p->nx < BM_XRAY_CDI_MIN_N || p->nx > BM_XRAY_CDI_MAX_N ||
        p->ny < BM_XRAY_CDI_MIN_N || p->ny > BM_XRAY_CDI_MAX_N ||
        p->nz < BM_XRAY_CDI_MIN_N || p->nz > BM_XRAY_CDI_MAX_N ||
        p->n_iters == 0u || p->n_iters > BM_XRAY_CDI_MAX_ITERS ||
        (p->algo != BM_XRAY_CDI_ER && p->algo != BM_XRAY_CDI_HIO &&
         p->algo != BM_XRAY_CDI_RAAR)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->beta)) return BM_ERR_NONFINITE;
    if (!check_pos_f32(p->beta) || p->beta > 1.0f) return BM_ERR_RANGE;
    uint64_t vol = (uint64_t)p->nx * p->ny * p->nz;
    if (vol > BM_XRAY_CDI_MAX_VOL || vol * 8ull > (uint64_t)UINT32_MAX ||
        vol * 32ull > XR_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_xray_bloch_params_check(const bm_xray_bloch_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_XRAY_MAX_THREADS ||
        p->n_tilts == 0u || p->n_tilts > BM_XRAY_BLOCH_MAX_TILTS ||
        p->n_beams < BM_XRAY_BLOCH_MIN_BEAMS ||
        p->n_beams > BM_XRAY_BLOCH_MAX_BEAMS || p->n_thick == 0u ||
        p->n_thick > BM_XRAY_BLOCH_MAX_THICK ||
        p->incident_beam >= p->n_beams) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->k_mag)) return BM_ERR_NONFINITE;
    if (!check_pos_f32(p->k_mag) || !check_prod_pos_f32(2.0f, p->k_mag)) {
        return BM_ERR_RANGE;
    }
    uint64_t psi_bytes = (uint64_t)p->n_tilts * p->n_thick * p->n_beams * 8ull;
    if (psi_bytes > (uint64_t)UINT32_MAX || psi_bytes * 2ull > XR_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_xray_saxs_params_check(const bm_xray_saxs_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_XRAY_MAX_THREADS ||
        p->n_models == 0u || p->n_models > BM_XRAY_SAXS_MAX_MODELS ||
        p->n_q == 0u || p->n_q > BM_XRAY_SAXS_MAX_Q ||
        p->shape < BM_XRAY_SAXS_SPHERE || p->shape > BM_XRAY_SAXS_ELLIPSOID ||
        p->pd_dist < BM_XRAY_SAXS_PD_NONE ||
        p->pd_dist > BM_XRAY_SAXS_PD_LOGNORMAL ||
        p->pd_pts > BM_XRAY_SAXS_MAX_PD_PTS) {
        return BM_ERR_ARG;
    }
    uint64_t iq_bytes = (uint64_t)p->n_models * p->n_q * 4ull;
    if (iq_bytes > (uint64_t)UINT32_MAX || iq_bytes * 2ull > XR_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: Batched Bragg Structure-Factor & Anomalous Scattering (sfac)
// ---------------------------------------------------------------------------

static bm_status validate_cm_table(const float *cm_in, uint32_t n_types)
{
    uint32_t st_fl = 0u;
    for (uint32_t t = 0u; t < n_types; t++) {
        const float *c = cm_in + (size_t)t * BM_XRAY_SFAC_CM_STRIDE;
        for (int m = 0; m < 11; m++) {
            if (!isfinite(c[m])) return BM_ERR_NONFINITE;
        }
        for (int m = 4; m < 8; m++) {
            if (c[m] < 0.0f) st_fl |= XR_ST_RANGE;
        }
    }
    return flags_to_status(st_fl);
}

typedef struct sfac_work {
    const float *hkl_in;
    const float *atoms_in;
    const uint32_t *atom_types_in;
    const float *cm_in;
    const float *aniso_in;
    const float *f_obs_in;
    float *f_out;
    const bm_xray_sfac_params *p;
    uint32_t r0, r1;
    uint32_t part_fl[BM_XRAY_MAX_THREADS];
    double part_tot[BM_XRAY_MAX_THREADS];
    double part_rf_num[BM_XRAY_MAX_THREADS];
    double part_rf_den[BM_XRAY_MAX_THREADS];
    double part_sc[BM_XRAY_MAX_THREADS];
    double part_ss[BM_XRAY_MAX_THREADS];
    double part_pk[BM_XRAY_MAX_THREADS];
} sfac_work;

static void sfac_worker(void *raw, uint32_t part, uint32_t nparts)
{
    sfac_work *w = (sfac_work *)raw;
    const bm_xray_sfac_params *p = w->p;
    const uint32_t span = w->r1 - w->r0;
    const uint32_t chunk = (span + nparts - 1u) / nparts;
    const uint32_t i0 = w->r0 + part * chunk;
    uint32_t i1 = i0 + chunk;
    if (i1 > w->r1) i1 = w->r1;
    if (i0 >= i1) return;

    const float g11 = p->g_star[0], g22 = p->g_star[1], g33 = p->g_star[2];
    const float g12 = p->g_star[3], g13 = p->g_star[4], g23 = p->g_star[5];
    const uint32_t n_atoms = p->n_atoms;
    const uint32_t n_types = p->n_types;
    const float f_scale = p->f_scale > 0.0f ? p->f_scale : 1.0f;
    const int has_aniso = (w->aniso_in != NULL);
    const int has_obs = (w->f_obs_in != NULL);

    uint32_t fl = 0u;
    double tot = 0.0, rf_num = 0.0, rf_den = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    float ft_re[4][BM_XRAY_SFAC_MAX_TYPES];
    float ft_im[4][BM_XRAY_SFAC_MAX_TYPES];

    uint32_t r = i0;
    for (; r + 4u <= i1; r += 4u) {
        float hv[4], kv[4], lv[4], s2v[4];
        int blk_bad = 0;
        for (int b = 0; b < 4; b++) {
            const float *hk = w->hkl_in + (size_t)(r + (uint32_t)b) * 4u;
            float h = hk[0], k = hk[1], l = hk[2];
            if (!isfinite(h) || !isfinite(k) || !isfinite(l)) {
                fl |= XR_ST_NONFINITE;
                blk_bad = 1;
                hv[b] = kv[b] = lv[b] = s2v[b] = 0.0f;
                continue;
            }
            if (has_obs) {
                float fo = w->f_obs_in[r + (uint32_t)b];
                if (!isfinite(fo)) { fl |= XR_ST_NONFINITE; blk_bad = 1; }
                else if (fo < 0.0f) { fl |= XR_ST_RANGE; }
            }
            double q2 = (double)g11 * h * h + (double)g22 * k * k +
                        (double)g33 * l * l +
                        2.0 * ((double)g12 * h * k + (double)g13 * h * l +
                               (double)g23 * k * l);
            double s2 = 0.25 * q2;
            if (!isfinite(s2) || s2 < 0.0 || s2 > (double)FLT_MAX) {
                fl |= XR_ST_NONFINITE;
                blk_bad = 1;
                s2 = 0.0;
            }
            hv[b] = h; kv[b] = k; lv[b] = l; s2v[b] = (float)s2;
        }
        if (blk_bad) continue;

        float32x4_t vh = vld1q_f32(hv);
        float32x4_t vk = vld1q_f32(kv);
        float32x4_t vl = vld1q_f32(lv);
        float32x4_t vs2 = vld1q_f32(s2v);
        float32x4_t vneg_s2 = vnegq_f32(vs2);

        // Evaluate Cromer-Mann atomic form factors once per species for all 4 reflections
        for (uint32_t t = 0u; t < n_types; t++) {
            const float *cm = w->cm_in + (size_t)t * BM_XRAY_SFAC_CM_STRIDE;
            float32x4_t fsum = vdupq_n_f32(cm[8] + cm[9]); // c + f'
            for (int m = 0; m < 4; m++) {
                float32x4_t em = xr_vexpq_f32(vmulq_f32(vneg_s2, vdupq_n_f32(cm[4 + m])));
                fsum = vfmaq_f32(fsum, vdupq_n_f32(cm[m]), em);
            }
            float tmp[4];
            vst1q_f32(tmp, fsum);
            for (int b = 0; b < 4; b++) {
                ft_re[b][t] = tmp[b];
                ft_im[b][t] = cm[10]; // f''
            }
        }

        float32x4_t acc_re = vdupq_n_f32(0.0f);
        float32x4_t acc_im = vdupq_n_f32(0.0f);

        float32x4_t vh2 = vmulq_f32(vh, vh);
        float32x4_t vk2 = vmulq_f32(vk, vk);
        float32x4_t vl2 = vmulq_f32(vl, vl);
        float32x4_t v2hk = vmulq_f32(vdupq_n_f32(2.0f), vmulq_f32(vh, vk));
        float32x4_t v2hl = vmulq_f32(vdupq_n_f32(2.0f), vmulq_f32(vh, vl));
        float32x4_t v2kl = vmulq_f32(vdupq_n_f32(2.0f), vmulq_f32(vk, vl));

        for (uint32_t j = 0u; j < n_atoms; j++) {
            const float *at = w->atoms_in + (size_t)j * BM_XRAY_SFAC_ATOM_STRIDE;
            uint32_t tj = w->atom_types_in[j];
            float occ = at[3], b_iso = at[4];
            float32x4_t u = vmulq_f32(vh, vdupq_n_f32(at[0]));
            u = vfmaq_f32(u, vk, vdupq_n_f32(at[1]));
            u = vfmaq_f32(u, vl, vdupq_n_f32(at[2]));

            float32x4_t dw_exp = vmulq_f32(vneg_s2, vdupq_n_f32(b_iso));
            if (has_aniso) {
                const float *an = w->aniso_in + (size_t)j * BM_XRAY_SFAC_ANISO_STRIDE;
                float32x4_t q_an = vmulq_f32(vh2, vdupq_n_f32(an[0]));
                q_an = vfmaq_f32(q_an, vk2, vdupq_n_f32(an[1]));
                q_an = vfmaq_f32(q_an, vl2, vdupq_n_f32(an[2]));
                q_an = vfmaq_f32(q_an, v2hk, vdupq_n_f32(an[3]));
                q_an = vfmaq_f32(q_an, v2hl, vdupq_n_f32(an[4]));
                q_an = vfmaq_f32(q_an, v2kl, vdupq_n_f32(an[5]));
                dw_exp = vsubq_f32(dw_exp, q_an);
            }
            float32x4_t dw = vmulq_f32(vdupq_n_f32(occ), xr_vexpq_f32(dw_exp));
            float32x4_t sp, cp;
            xr_vsincos_cycles_f32(u, &sp, &cp);

            float fr_a[4] = {ft_re[0][tj], ft_re[1][tj], ft_re[2][tj], ft_re[3][tj]};
            float fi_a[4] = {ft_im[0][tj], ft_im[1][tj], ft_im[2][tj], ft_im[3][tj]};
            float32x4_t vfr = vmulq_f32(vld1q_f32(fr_a), dw);
            float32x4_t vfi = vmulq_f32(vld1q_f32(fi_a), dw);
            // (vfr + i vfi) * (cp + i sp)
            acc_re = vfmaq_f32(acc_re, vfr, cp);
            acc_re = vfmsq_f32(acc_re, vfi, sp);
            acc_im = vfmaq_f32(acc_im, vfr, sp);
            acc_im = vfmaq_f32(acc_im, vfi, cp);
        }

        float ore[4], oim[4];
        vst1q_f32(ore, acc_re);
        vst1q_f32(oim, acc_im);
        for (int b = 0; b < 4; b++) {
            float re = ore[b], im = oim[b];
            if (!isfinite(re) || !isfinite(im)) {
                fl |= XR_ST_NONFINITE;
                continue;
            }
            double mag = safe_hypot2_d((double)re, (double)im);
            double inten = mag * mag;
            if (!isfinite(inten) || inten > (double)FLT_MAX) {
                fl |= XR_ST_NONFINITE;
                continue;
            }
            float im_n = (im == 0.0f) ? 0.0f : im;
            float re_n = (re == 0.0f) ? 0.0f : re;
            float ph = (re_n == 0.0f && im_n == 0.0f) ? 0.0f : atan2f(im_n, re_n);
            float *dst = w->f_out + (size_t)(r + (uint32_t)b) * BM_XRAY_SFAC_OUT_STRIDE;
            dst[0] = re_n;
            dst[1] = im_n;
            dst[2] = (float)inten;
            dst[3] = ph;
            tot += inten;
            if (inten > pk) pk = inten;
            ssq_add_d(&sc, &ss, inten);
            if (has_obs) {
                double fo = (double)w->f_obs_in[r + (uint32_t)b];
                rf_num += fabs(fo - (double)f_scale * mag);
                rf_den += fo;
            }
        }
    }

    // Scalar tail
    for (; r < i1; r++) {
        const float *hk = w->hkl_in + (size_t)r * 4u;
        float h = hk[0], k = hk[1], l = hk[2];
        if (!isfinite(h) || !isfinite(k) || !isfinite(l)) {
            fl |= XR_ST_NONFINITE;
            continue;
        }
        if (has_obs) {
            float fo = w->f_obs_in[r];
            if (!isfinite(fo)) { fl |= XR_ST_NONFINITE; continue; }
            if (fo < 0.0f) fl |= XR_ST_RANGE;
        }
        double q2 = (double)g11 * h * h + (double)g22 * k * k +
                    (double)g33 * l * l +
                    2.0 * ((double)g12 * h * k + (double)g13 * h * l +
                           (double)g23 * k * l);
        double s2 = 0.25 * q2;
        if (!isfinite(s2) || s2 < 0.0 || s2 > (double)FLT_MAX) {
            fl |= XR_ST_NONFINITE;
            continue;
        }
        double f_re_t[BM_XRAY_SFAC_MAX_TYPES], f_im_t[BM_XRAY_SFAC_MAX_TYPES];
        for (uint32_t t = 0u; t < n_types; t++) {
            const float *cm = w->cm_in + (size_t)t * BM_XRAY_SFAC_CM_STRIDE;
            double fs = (double)cm[8] + (double)cm[9];
            for (int m = 0; m < 4; m++) {
                fs += (double)cm[m] * exp(-(double)cm[4 + m] * s2);
            }
            f_re_t[t] = fs;
            f_im_t[t] = (double)cm[10];
        }
        double ar = 0.0, ai = 0.0;
        for (uint32_t j = 0u; j < n_atoms; j++) {
            const float *at = w->atoms_in + (size_t)j * BM_XRAY_SFAC_ATOM_STRIDE;
            uint32_t tj = w->atom_types_in[j];
            double u = (double)h * at[0] + (double)k * at[1] + (double)l * at[2];
            double frac = u - rint(u);
            double ang = XR_TWO_PI * frac;
            double cp = cos(ang), sp = sin(ang);
            double dw_e = -(double)at[4] * s2;
            if (has_aniso) {
                const float *an = w->aniso_in + (size_t)j * BM_XRAY_SFAC_ANISO_STRIDE;
                dw_e -= (double)an[0] * h * h + (double)an[1] * k * k +
                        (double)an[2] * l * l +
                        2.0 * ((double)an[3] * h * k + (double)an[4] * h * l +
                               (double)an[5] * k * l);
            }
            double dw = (double)at[3] * exp(dw_e);
            double fr = f_re_t[tj] * dw;
            double fi = f_im_t[tj] * dw;
            ar += fr * cp - fi * sp;
            ai += fr * sp + fi * cp;
        }
        if (!isfinite(ar) || !isfinite(ai) || fabs(ar) > (double)FLT_MAX ||
            fabs(ai) > (double)FLT_MAX) {
            fl |= XR_ST_NONFINITE;
            continue;
        }
        double mag = safe_hypot2_d(ar, ai);
        double inten = mag * mag;
        if (!isfinite(inten) || inten > (double)FLT_MAX) {
            fl |= XR_ST_NONFINITE;
            continue;
        }
        float re_f = (float)ar;
        float im_f = (float)ai;
        if (re_f == 0.0f) re_f = 0.0f;
        if (im_f == 0.0f) im_f = 0.0f;
        float ph = (re_f == 0.0f && im_f == 0.0f) ? 0.0f : atan2f(im_f, re_f);
        float *dst = w->f_out + (size_t)r * BM_XRAY_SFAC_OUT_STRIDE;
        dst[0] = re_f;
        dst[1] = im_f;
        dst[2] = (float)inten;
        dst[3] = ph;
        tot += inten;
        if (inten > pk) pk = inten;
        ssq_add_d(&sc, &ss, inten);
        if (has_obs) {
            double fo = (double)w->f_obs_in[r];
            rf_num += fabs(fo - (double)f_scale * mag);
            rf_den += fo;
        }
    }

    w->part_fl[part] = fl;
    w->part_tot[part] = tot;
    w->part_rf_num[part] = rf_num;
    w->part_rf_den[part] = rf_den;
    w->part_sc[part] = sc;
    w->part_ss[part] = ss;
    w->part_pk[part] = pk;
}

BM_XRAY_HIDDEN bm_status bm_xray_cpu_sfac_range(
    const float *hkl_in, const float *atoms_in, const uint32_t *atom_types_in,
    const float *cm_in, const float *aniso_in, const float *f_obs_in,
    float *f_out, const bm_xray_sfac_params *p, uint32_t r0, uint32_t r1,
    double *tot_out, double *rf_num_out, double *rf_den_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    uint32_t st_fl = 0u;
    bm_status cm_st = validate_cm_table(cm_in, p->n_types);
    if (cm_st == BM_ERR_NONFINITE) st_fl |= XR_ST_NONFINITE;
    else if (cm_st == BM_ERR_RANGE) st_fl |= XR_ST_RANGE;

    for (uint32_t j = 0u; j < p->n_atoms; j++) {
        const float *at = atoms_in + (size_t)j * BM_XRAY_SFAC_ATOM_STRIDE;
        if (!isfinite(at[0]) || !isfinite(at[1]) || !isfinite(at[2]) ||
            !isfinite(at[3]) || !isfinite(at[4])) {
            st_fl |= XR_ST_NONFINITE;
        } else if (at[3] < 0.0f || at[4] < 0.0f) {
            st_fl |= XR_ST_RANGE;
        }
        if (atom_types_in[j] >= p->n_types) st_fl |= XR_ST_RANGE;
        if (aniso_in != NULL) {
            const float *an = aniso_in + (size_t)j * BM_XRAY_SFAC_ANISO_STRIDE;
            for (int m = 0; m < 6; m++) {
                if (!isfinite(an[m])) st_fl |= XR_ST_NONFINITE;
            }
        }
    }
    if ((st_fl & XR_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    // Scan hkl_in and f_obs_in for non-finite even if atoms had RANGE
    if (st_fl != 0u) {
        for (uint32_t r = r0; r < r1; r++) {
            const float *hk = hkl_in + (size_t)r * 4u;
            if (!isfinite(hk[0]) || !isfinite(hk[1]) || !isfinite(hk[2])) {
                return BM_ERR_NONFINITE;
            }
            if (f_obs_in != NULL && !isfinite(f_obs_in[r])) {
                return BM_ERR_NONFINITE;
            }
        }
        return flags_to_status(st_fl);
    }

    sfac_work w;
    memset(&w, 0, sizeof w);
    w.hkl_in = hkl_in;
    w.atoms_in = atoms_in;
    w.atom_types_in = atom_types_in;
    w.cm_in = cm_in;
    w.aniso_in = aniso_in;
    w.f_obs_in = f_obs_in;
    w.f_out = f_out;
    w.p = p;
    w.r0 = r0;
    w.r1 = r1;

    uint32_t nparts = resolve_threads(p->threads, r1 - r0, 16u);
    xr_pool_run(sfac_worker, &w, nparts);

    double tot = 0.0, rf_num = 0.0, rf_den = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nparts; t++) {
        st_fl |= w.part_fl[t];
        tot += w.part_tot[t];
        rf_num += w.part_rf_num[t];
        rf_den += w.part_rf_den[t];
        if (w.part_pk[t] > pk) pk = w.part_pk[t];
        ssq_merge_d(&sc, &ss, w.part_sc[t], w.part_ss[t]);
    }
    if (st_fl != 0u) return flags_to_status(st_fl);
    if (tot_out != NULL) *tot_out = tot;
    if (rf_num_out != NULL) *rf_num_out = rf_num;
    if (rf_den_out != NULL) *rf_den_out = rf_den;
    if (sc_out != NULL) *sc_out = sc;
    if (ss_out != NULL) *ss_out = ss;
    if (pk_out != NULL) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_xray_sfac_f32(const float *hkl_in, const float *atoms_in,
                               const uint32_t *atom_types_in,
                               const float *cm_in, const float *aniso_in,
                               const float *f_obs_in, float *f_out,
                               const bm_xray_sfac_params *params,
                               bm_xray_info *info)
{
    bm_status st = bm_xray_sfac_params_check(params);
    if (st != BM_OK) return st;
    if (hkl_in == NULL || atoms_in == NULL || atom_types_in == NULL ||
        cm_in == NULL || f_out == NULL) {
        return BM_ERR_ARG;
    }
    const xr_ptr_range outs[1] = {
        {f_out, (size_t)params->n_refl * BM_XRAY_SFAC_OUT_STRIDE * sizeof(float)},
    };
    const xr_ptr_range ins[6] = {
        {hkl_in, (size_t)params->n_refl * 4u * sizeof(float)},
        {atoms_in, (size_t)params->n_atoms * BM_XRAY_SFAC_ATOM_STRIDE * sizeof(float)},
        {atom_types_in, (size_t)params->n_atoms * sizeof(uint32_t)},
        {cm_in, (size_t)params->n_types * BM_XRAY_SFAC_CM_STRIDE * sizeof(float)},
        {aniso_in, aniso_in ? (size_t)params->n_atoms * BM_XRAY_SFAC_ANISO_STRIDE * sizeof(float) : 0u},
        {f_obs_in, f_obs_in ? (size_t)params->n_refl * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 1u, ins, 6u)) return BM_ERR_ARG;

    double tot = 0.0, rf_num = 0.0, rf_den = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_xray_cpu_sfac_range(hkl_in, atoms_in, atom_types_in, cm_in,
                                aniso_in, f_obs_in, f_out, params, 0u,
                                params->n_refl, &tot, &rf_num, &rf_den, &sc,
                                &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_refl;
        info->iters_used = params->n_atoms;
        info->total_value = tot;
        info->aux_value = (f_obs_in != NULL && rf_den > 0.0) ? (rf_num / rf_den) : 0.0;
        info->output_rms = sc * sqrt(ss / (double)params->n_refl);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched Debye Total-Scattering I(Q) & Reduced PDF G(r) (debye)
// ---------------------------------------------------------------------------

typedef struct debye_work {
    const float *atoms_in;
    const uint32_t *atom_types_in;
    const float *cm_in;
    const float *q_in;
    float *iq_out;
    float *sq_out;
    const bm_xray_debye_params *p;
    uint32_t q0, q1;
    int has_dw;
    int single_type;
    uint32_t part_fl[BM_XRAY_MAX_THREADS];
    double part_tot[BM_XRAY_MAX_THREADS];
    double part_sc[BM_XRAY_MAX_THREADS];
    double part_ss[BM_XRAY_MAX_THREADS];
    double part_pk[BM_XRAY_MAX_THREADS];
} debye_work;

static void debye_q_worker(void *raw, uint32_t part, uint32_t nparts)
{
    debye_work *w = (debye_work *)raw;
    const bm_xray_debye_params *p = w->p;
    const uint32_t q_span = w->q1 - w->q0;
    const uint32_t chunk = (q_span + nparts - 1u) / nparts;
    const uint32_t qa = w->q0 + part * chunk;
    uint32_t qb = qa + chunk;
    if (qb > w->q1) qb = w->q1;
    if (qa >= qb) return;

    const uint32_t n = p->n_atoms;
    const uint32_t nt = p->n_types;
    const int has_dw = w->has_dw;
    const int single_type = w->single_type;
    const uint32_t local_nq = qb - qa;

    // Precompute f_t(Q) for each local Q-bin and self-scattering sums
    int f_slot = -1;
    float *ft_buf = (float *)xr_scratch_alloc(
        (size_t)local_nq * (nt + 4u) * sizeof(float), &f_slot);
    if (ft_buf == NULL) {
        w->part_fl[part] = XR_ST_MEMORY;
        return;
    }
    float *f_self = ft_buf + (size_t)local_nq * nt;
    float *f_mean = f_self + local_nq;
    float *q_vals = f_mean + local_nq;
    float *q_half_sq = q_vals + local_nq;

    int acc_slot = -1;
    double *pair_acc = (double *)xr_scratch_alloc((size_t)local_nq * sizeof(double),
                                                  &acc_slot);
    if (pair_acc == NULL) {
        xr_scratch_free(ft_buf, f_slot);
        w->part_fl[part] = XR_ST_MEMORY;
        return;
    }
    memset(pair_acc, 0, (size_t)local_nq * sizeof(double));

    uint32_t type_counts[BM_XRAY_DEBYE_MAX_TYPES];
    memset(type_counts, 0, nt * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) type_counts[w->atom_types_in[i]]++;

    for (uint32_t m = 0u; m < local_nq; m++) {
        float q = w->q_in[qa + m];
        q_vals[m] = q;
        q_half_sq[m] = -0.5f * q * q;
        double s = (double)q / (4.0 * XR_PI);
        double s2 = s * s;
        double sum_f2 = 0.0, sum_f = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            const float *cm = w->cm_in + (size_t)t * BM_XRAY_SFAC_CM_STRIDE;
            double fv = (double)cm[8] + (double)cm[9];
            for (int k = 0; k < 4; k++) {
                fv += (double)cm[k] * exp(-(double)cm[4 + k] * s2);
            }
            ft_buf[(size_t)m * nt + t] = (float)fv;
            sum_f2 += (double)type_counts[t] * fv * fv;
            sum_f += (double)type_counts[t] * fv;
        }
        f_self[m] = (float)sum_f2;
        f_mean[m] = (float)(sum_f / (double)n);
    }

    // Check uniform Q spacing for fast Chebyshev rotation recurrence (re-synced every 16 bins)
    int uniform_q = (local_nq >= 8u);
    float dq = uniform_q ? (q_vals[1] - q_vals[0]) : 0.0f;
    if (uniform_q && dq > 0.0f) {
        for (uint32_t m = 1u; m + 1u < local_nq; m++) {
            if (fabsf((q_vals[m + 1u] - q_vals[m]) - dq) > 1e-5f * dq) {
                uniform_q = 0;
                break;
            }
        }
    } else {
        uniform_q = 0;
    }

    // Tiled pair accumulation in batches of 4 pairs at a time via NEON
    float r_buf[64], s2_buf[64];
    uint32_t ti_buf[64], tj_buf[64];
    uint32_t nbuf = 0u;

    for (uint32_t i = 0u; i < n; i++) {
        const float *ai = w->atoms_in + (size_t)i * 4u;
        float xi = ai[0], yi = ai[1], zi = ai[2], si = ai[3];
        float si2 = si * si;
        uint32_t ti = w->atom_types_in[i];
        for (uint32_t j = i + 1u; j < n; j++) {
            const float *aj = w->atoms_in + (size_t)j * 4u;
            double dx = (double)xi - (double)aj[0];
            double dy = (double)yi - (double)aj[1];
            double dz = (double)zi - (double)aj[2];
            r_buf[nbuf] = (float)safe_hypot3_d(dx, dy, dz);
            s2_buf[nbuf] = si2 + aj[3] * aj[3];
            ti_buf[nbuf] = ti;
            tj_buf[nbuf] = w->atom_types_in[j];
            nbuf++;

            if (nbuf == 64u || (i + 2u == n && j + 1u == n)) {
                if (uniform_q && !has_dw && single_type) {
                    // Ultra-fast 4-pair NEON rotation recurrence across uniform Q
                    for (uint32_t bp = 0u; bp < nbuf; bp += 4u) {
                        uint32_t rem = nbuf - bp;
                        float rv[4] = {0, 0, 0, 0};
                        float mv[4] = {0, 0, 0, 0};
                        for (uint32_t k = 0u; k < (rem < 4u ? rem : 4u); k++) {
                            rv[k] = r_buf[bp + k];
                            mv[k] = 1.0f;
                        }
                        float32x4_t vr = vld1q_f32(rv);
                        float32x4_t vmask = vld1q_f32(mv);
                        float32x4_t vdth = vmulq_f32(vdupq_n_f32(dq), vr);
                        float32x4_t sd, cd;
                        xr_vsincos_rad_f32(vdth, &sd, &cd);
                        for (uint32_t m0 = 0u; m0 < local_nq; m0 += 8u) {
                            uint32_t m1 = m0 + 8u;
                            if (m1 > local_nq) m1 = local_nq;
                            float32x4_t th = vmulq_f32(vdupq_n_f32(q_vals[m0]), vr);
                            float32x4_t sv, cv;
                            xr_vsincos_rad_f32(th, &sv, &cv);
                            for (uint32_t m = m0; m < m1; m++) {
                                float32x4_t x = vmulq_f32(vdupq_n_f32(q_vals[m]), vr);
                                uint32x4_t sm = vcltq_f32(x, vdupq_n_f32(1e-3f));
                                float32x4_t x2 = vmulq_f32(x, x);
                                float32x4_t taylor = vfmsq_f32(vdupq_n_f32(1.0f), x2,
                                                               vdupq_n_f32(1.0f / 6.0f));
                                float32x4_t safe_x = vbslq_f32(sm, vdupq_n_f32(1.0f), x);
                                float32x4_t sinc = vbslq_f32(sm, taylor, vdivq_f32(sv, safe_x));
                                sinc = vmulq_f32(sinc, vmask);
                                pair_acc[m] += (double)vaddvq_f32(sinc);
                                float32x4_t ns = vfmaq_f32(vmulq_f32(sv, cd), cv, sd);
                                float32x4_t nc = vfmsq_f32(vmulq_f32(cv, cd), sv, sd);
                                sv = ns; cv = nc;
                            }
                        }
                    }
                } else {
                    // General Q-grid, multi-type, optional DW: vectorize 4 pairs in NEON
                    for (uint32_t m = 0u; m < local_nq; m++) {
                        float q = q_vals[m];
                        float qhs = q_half_sq[m];
                        const float *fm = ft_buf + (size_t)m * nt;
                        float32x4_t vq = vdupq_n_f32(q);
                        float32x4_t vqhs = vdupq_n_f32(qhs);
                        float32x4_t vsum = vdupq_n_f32(0.0f);
                        uint32_t bp = 0u;
                        for (; bp + 4u <= nbuf; bp += 4u) {
                            float32x4_t vr = vld1q_f32(r_buf + bp);
                            float32x4_t x = vmulq_f32(vq, vr);
                            float32x4_t sv, cv;
                            xr_vsincos_rad_f32(x, &sv, &cv);
                            uint32x4_t sm = vcltq_f32(x, vdupq_n_f32(1e-3f));
                            float32x4_t x2 = vmulq_f32(x, x);
                            float32x4_t taylor = vfmsq_f32(vdupq_n_f32(1.0f), x2,
                                                           vdupq_n_f32(1.0f / 6.0f));
                            float32x4_t safe_x = vbslq_f32(sm, vdupq_n_f32(1.0f), x);
                            float32x4_t term = vbslq_f32(sm, taylor, vdivq_f32(sv, safe_x));
                            if (has_dw && q != 0.0f) {
                                float32x4_t vs2 = vld1q_f32(s2_buf + bp);
                                uint32x4_t z_s2 = vceqq_f32(vs2, vdupq_n_f32(0.0f));
                                float32x4_t dw_arg = vbslq_f32(z_s2, vdupq_n_f32(0.0f),
                                                               vmulq_f32(vqhs, vs2));
                                term = vmulq_f32(term, xr_vexpq_f32(dw_arg));
                            }
                            if (!single_type) {
                                float fp[4] = {
                                    fm[ti_buf[bp + 0u]] * fm[tj_buf[bp + 0u]],
                                    fm[ti_buf[bp + 1u]] * fm[tj_buf[bp + 1u]],
                                    fm[ti_buf[bp + 2u]] * fm[tj_buf[bp + 2u]],
                                    fm[ti_buf[bp + 3u]] * fm[tj_buf[bp + 3u]],
                                };
                                term = vmulq_f32(term, vld1q_f32(fp));
                            }
                            vsum = vaddq_f32(vsum, term);
                        }
                        double acc = (double)vaddvq_f32(vsum);
                        for (; bp < nbuf; bp++) {
                            double x = (double)q * (double)r_buf[bp];
                            double sinc = x < 1e-3 ? (1.0 - x * x / 6.0 + x * x * x * x / 120.0)
                                                   : (sin(x) / x);
                            double dw = (has_dw && q != 0.0f && s2_buf[bp] != 0.0f)
                                            ? exp((double)qhs * (double)s2_buf[bp])
                                            : 1.0;
                            double fp = single_type ? 1.0
                                                    : (double)fm[ti_buf[bp]] * (double)fm[tj_buf[bp]];
                            acc += fp * sinc * dw;
                        }
                        pair_acc[m] += acc;
                    }
                }
                nbuf = 0u;
            }
        }
    }

    uint32_t fl = 0u;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t m = 0u; m < local_nq; m++) {
        double psum = pair_acc[m];
        if (single_type) {
            double f0 = (double)ft_buf[(size_t)m * nt];
            psum *= f0 * f0;
        }
        double iq = (double)f_self[m] + 2.0 * psum;
        if (!isfinite(iq) || fabs(iq) > (double)FLT_MAX) {
            fl |= XR_ST_NONFINITE;
            continue;
        }
        w->iq_out[qa + m] = (float)iq;
        if (w->sq_out != NULL) {
            double fm = (double)f_mean[m];
            double denom = (double)n * fm * fm;
            if (!isfinite(denom) || !(denom >= (double)FLT_MIN)) {
                fl |= XR_ST_RANGE;
                continue;
            }
            double sq = 1.0 + (2.0 * psum) / denom;
            if (!isfinite(sq) || fabs(sq) > (double)FLT_MAX) {
                fl |= XR_ST_NONFINITE;
                continue;
            }
            w->sq_out[qa + m] = (float)sq;
        }
        tot += iq;
        double aiq = fabs(iq);
        if (aiq > pk) pk = aiq;
        ssq_add_d(&sc, &ss, iq);
    }

    xr_scratch_free(pair_acc, acc_slot);
    xr_scratch_free(ft_buf, f_slot);
    w->part_fl[part] = fl;
    w->part_tot[part] = tot;
    w->part_sc[part] = sc;
    w->part_ss[part] = ss;
    w->part_pk[part] = pk;
}

BM_XRAY_HIDDEN bm_status bm_xray_cpu_debye_gr(
    const float *q_in, const float *sq_in, const float *r_in, float *gr_out,
    uint32_t n_q, uint32_t n_r, uint32_t flags, double *gr_peak_out)
{
    if (n_q < 2u || n_r == 0u) return BM_ERR_RANGE;
    float q_max = q_in[n_q - 1u];
    if (!check_pos_f32(q_max)) return BM_ERR_RANGE;
    for (uint32_t m = 0u; m + 1u < n_q; m++) {
        if (!(q_in[m + 1u] > q_in[m])) return BM_ERR_RANGE;
    }
    const int use_lorch = (flags & BM_XRAY_DEBYE_FLAG_LORCH) != 0u;
    double pk = 0.0;
    for (uint32_t k = 0u; k < n_r; k++) {
        float r = r_in[k];
        if (!isfinite(r)) return BM_ERR_NONFINITE;
        if (r < 0.0f) return BM_ERR_RANGE;
        double integral = 0.0;
        double prev_f = 0.0;
        for (uint32_t m = 0u; m < n_q; m++) {
            double q = (double)q_in[m];
            double sq1 = (double)sq_in[m] - 1.0;
            double wl = 1.0;
            if (use_lorch && q > 0.0) {
                double a = XR_PI * q / (double)q_max;
                wl = sin(a) / a;
            }
            double fm = q * sq1 * wl * sin(q * (double)r);
            if (m > 0u) {
                double dq = q - (double)q_in[m - 1u];
                integral += 0.5 * dq * (prev_f + fm);
            }
            prev_f = fm;
        }
        double gr = (2.0 / XR_PI) * integral;
        if (!isfinite(gr) || fabs(gr) > (double)FLT_MAX) {
            return BM_ERR_NONFINITE;
        }
        gr_out[k] = (float)gr;
        if (fabs(gr) > pk) pk = fabs(gr);
    }
    if (gr_peak_out != NULL) *gr_peak_out = pk;
    return BM_OK;
}

BM_XRAY_HIDDEN bm_status bm_xray_cpu_debye_qrange(
    const float *atoms_in, const uint32_t *atom_types_in, const float *cm_in,
    const float *q_in, float *iq_out, float *sq_out,
    const bm_xray_debye_params *p, uint32_t q0, uint32_t q1, double *tot_out,
    double *sc_out, double *ss_out, double *pk_out)
{
    uint32_t st_fl = 0u;
    bm_status cm_st = validate_cm_table(cm_in, p->n_types);
    if (cm_st == BM_ERR_NONFINITE) st_fl |= XR_ST_NONFINITE;
    else if (cm_st == BM_ERR_RANGE) st_fl |= XR_ST_RANGE;

    int has_dw = 0;
    uint32_t first_t = atom_types_in[0];
    int single_type = 1;
    for (uint32_t i = 0u; i < p->n_atoms; i++) {
        const float *at = atoms_in + (size_t)i * 4u;
        if (!isfinite(at[0]) || !isfinite(at[1]) || !isfinite(at[2]) ||
            !isfinite(at[3])) {
            st_fl |= XR_ST_NONFINITE;
        } else if (at[3] < 0.0f) {
            st_fl |= XR_ST_RANGE;
        } else if (at[3] > 0.0f) {
            has_dw = 1;
        }
        if (atom_types_in[i] >= p->n_types) st_fl |= XR_ST_RANGE;
        else if (atom_types_in[i] != first_t) single_type = 0;
    }
    for (uint32_t m = q0; m < q1; m++) {
        if (!isfinite(q_in[m])) st_fl |= XR_ST_NONFINITE;
        else if (q_in[m] < 0.0f) st_fl |= XR_ST_RANGE;
    }
    if (st_fl != 0u) return flags_to_status(st_fl);

    debye_work w;
    memset(&w, 0, sizeof w);
    w.atoms_in = atoms_in;
    w.atom_types_in = atom_types_in;
    w.cm_in = cm_in;
    w.q_in = q_in;
    w.iq_out = iq_out;
    w.sq_out = sq_out;
    w.p = p;
    w.q0 = q0;
    w.q1 = q1;
    w.has_dw = has_dw;
    w.single_type = single_type;

    uint32_t nparts = resolve_threads(p->threads, q1 - q0, 4u);
    xr_pool_run(debye_q_worker, &w, nparts);

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nparts; t++) {
        st_fl |= w.part_fl[t];
        tot += w.part_tot[t];
        if (w.part_pk[t] > pk) pk = w.part_pk[t];
        ssq_merge_d(&sc, &ss, w.part_sc[t], w.part_ss[t]);
    }
    if (st_fl != 0u) return flags_to_status(st_fl);
    if (tot_out != NULL) *tot_out = tot;
    if (sc_out != NULL) *sc_out = sc;
    if (ss_out != NULL) *ss_out = ss;
    if (pk_out != NULL) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_xray_debye_f32(const float *atoms_in,
                                const uint32_t *atom_types_in,
                                const float *cm_in, const float *q_in,
                                const float *r_in, float *iq_out, float *sq_out,
                                float *gr_out,
                                const bm_xray_debye_params *params,
                                bm_xray_info *info)
{
    bm_status st = bm_xray_debye_params_check(params);
    if (st != BM_OK) return st;
    if (atoms_in == NULL || atom_types_in == NULL || cm_in == NULL ||
        q_in == NULL || iq_out == NULL) {
        return BM_ERR_ARG;
    }
    if (gr_out != NULL && (r_in == NULL || params->n_r == 0u)) {
        return BM_ERR_ARG;
    }
    if (gr_out == NULL && r_in != NULL && params->n_r == 0u) {
        return BM_ERR_ARG;
    }
    const xr_ptr_range outs[3] = {
        {iq_out, (size_t)params->n_q * sizeof(float)},
        {sq_out, sq_out ? (size_t)params->n_q * sizeof(float) : 0u},
        {gr_out, gr_out ? (size_t)params->n_r * sizeof(float) : 0u},
    };
    const xr_ptr_range ins[5] = {
        {atoms_in, (size_t)params->n_atoms * 4u * sizeof(float)},
        {atom_types_in, (size_t)params->n_atoms * sizeof(uint32_t)},
        {cm_in, (size_t)params->n_types * BM_XRAY_SFAC_CM_STRIDE * sizeof(float)},
        {q_in, (size_t)params->n_q * sizeof(float)},
        {r_in, (r_in && params->n_r > 0u) ? (size_t)params->n_r * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 5u)) return BM_ERR_ARG;

    // Validate r_in finiteness first so NONFINITE beats RANGE everywhere
    if (gr_out != NULL) {
        if (!scan_finite_f32(r_in, params->n_r)) return BM_ERR_NONFINITE;
    }

    int sq_tmp_slot = -1;
    float *sq_use = sq_out;
    if (gr_out != NULL && sq_use == NULL) {
        sq_use = (float *)xr_scratch_alloc((size_t)params->n_q * sizeof(float),
                                           &sq_tmp_slot);
        if (sq_use == NULL) return BM_ERR_MEMORY;
    }

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0, gr_pk = 0.0;
    st = bm_xray_cpu_debye_qrange(atoms_in, atom_types_in, cm_in, q_in, iq_out,
                                  sq_use, params, 0u, params->n_q, &tot, &sc,
                                  &ss, &pk);
    if (st == BM_OK && gr_out != NULL) {
        st = bm_xray_cpu_debye_gr(q_in, sq_use, r_in, gr_out, params->n_q,
                                  params->n_r, params->flags, &gr_pk);
    }
    if (sq_use != sq_out) xr_scratch_free(sq_use, sq_tmp_slot);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_q;
        info->iters_used = params->n_atoms;
        info->total_value = tot;
        info->aux_value = gr_pk;
        info->output_rms = sc * sqrt(ss / (double)params->n_q);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Powder XRD Profile Synthesis & Rietveld LM Refinement (rietveld)
// ---------------------------------------------------------------------------

typedef struct riet_peak_prep {
    double two_th_deg; // Bragg 2theta (before z0)
    double tan_th;
    double lp;
    double d_2th_da;
    double d_lp_da;
    double d_h_da;
    double h_fwhm;
    double amp; // S * mult_f2 * lp
    double mult_f2;
} riet_peak_prep;

static int riet_prepare_peaks(const float *peaks_in, uint32_t n_peaks,
                              double lam, const double prm[13],
                              riet_peak_prep *pk_out)
{
    double S = prm[0], U = prm[2], V = prm[3], W = prm[4], a = prm[6];
    if (!(S >= (double)FLT_MIN) || !(a >= (double)FLT_MIN) ||
        prm[5] < 0.0 || prm[5] > 1.0) {
        return 0;
    }
    for (uint32_t k = 0u; k < n_peaks; k++) {
        double q2 = (double)peaks_in[(size_t)k * 4u + 0u];
        double mf2 = (double)peaks_in[(size_t)k * 4u + 1u];
        double sth = (lam * sqrt(q2)) / (2.0 * a);
        if (!isfinite(sth) || sth < (double)FLT_MIN || sth >= 0.9999) return 0;
        double cth = sqrt(1.0 - sth * sth);
        double th = asin(sth);
        double two_th_rad = 2.0 * th;
        double two_th_deg = two_th_rad * XR_RAD2DEG;
        double tth = sth / cth;
        double c2 = cos(two_th_rad);
        double s2 = sin(two_th_rad);
        double lp_den = sth * sth * cth;
        if (!(lp_den >= (double)FLT_MIN)) return 0;
        double lp = (1.0 + c2 * c2) / lp_den;
        double h2 = U * tth * tth + V * tth + W;
        if (!isfinite(h2) || h2 < 1e-8) return 0;
        double H = sqrt(h2);
        // Exact analytical derivatives w.r.t. lattice parameter a
        double dth_da = -tth / a;
        double d_2th_da = 2.0 * XR_RAD2DEG * dth_da;
        double dlp_dth = (-4.0 * c2 * s2) / lp_den -
                         lp * (2.0 * cth / sth - sth / cth);
        double d_lp_da = dlp_dth * dth_da;
        double sec2 = 1.0 + tth * tth;
        double dh2_da = (2.0 * U * tth + V) * sec2 * dth_da;
        double d_h_da = dh2_da / (2.0 * H);

        pk_out[k].two_th_deg = two_th_deg;
        pk_out[k].tan_th = tth;
        pk_out[k].lp = lp;
        pk_out[k].d_2th_da = d_2th_da;
        pk_out[k].d_lp_da = d_lp_da;
        pk_out[k].d_h_da = d_h_da;
        pk_out[k].h_fwhm = H;
        pk_out[k].amp = S * mf2 * lp;
        pk_out[k].mult_f2 = mf2;
    }
    return 1;
}

static inline void eval_cheb_basis(double u, uint32_t n_bg, double T[6])
{
    if (n_bg == 0u) return;
    T[0] = 1.0;
    if (n_bg == 1u) return;
    T[1] = u;
    for (uint32_t c = 2u; c < n_bg; c++) {
        T[c] = 2.0 * u * T[c - 1u] - T[c - 2u];
    }
}

static int solve_sym_lu_d(uint32_t n, double *A, double *b, double *x)
{
    double M[13][14];
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) M[i][j] = A[i * n + j];
        M[i][n] = b[i];
    }
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t piv = k;
        double best = fabs(M[k][k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            double v = fabs(M[i][k]);
            if (v > best) { best = v; piv = i; }
        }
        if (!(best >= 1e-30) || !isfinite(best)) return 0;
        if (piv != k) {
            for (uint32_t j = k; j <= n; j++) {
                double t = M[k][j]; M[k][j] = M[piv][j]; M[piv][j] = t;
            }
        }
        double diag = M[k][k];
        for (uint32_t i = k + 1u; i < n; i++) {
            double f = M[i][k] / diag;
            M[i][k] = 0.0;
            for (uint32_t j = k + 1u; j <= n; j++) M[i][j] -= f * M[k][j];
        }
    }
    for (int i = (int)n - 1; i >= 0; i--) {
        double s = M[i][n];
        for (uint32_t j = (uint32_t)i + 1u; j < n; j++) s -= M[i][j] * x[j];
        x[i] = s / M[i][i];
        if (!isfinite(x[i])) return 0;
    }
    return 1;
}

typedef struct riet_work {
    const float *two_theta_in;
    const float *peaks_in;
    const float *init_params_in;
    const float *y_obs_in;
    const float *weights_in;
    float *y_calc_out;
    float *params_out;
    float *metrics_out;
    float *jac_out;
    const bm_xray_rietveld_params *p;
    uint32_t s0, s1;
    double tt_min, tt_span;
    uint32_t part_fl[BM_XRAY_MAX_THREADS];
    uint32_t part_max_it[BM_XRAY_MAX_THREADS];
    uint32_t part_conv[BM_XRAY_MAX_THREADS];
    double part_tot[BM_XRAY_MAX_THREADS];
    double part_rwp[BM_XRAY_MAX_THREADS];
    double part_sc[BM_XRAY_MAX_THREADS];
    double part_ss[BM_XRAY_MAX_THREADS];
    double part_pk[BM_XRAY_MAX_THREADS];
} riet_work;

static double eval_riet_profile_only(
    const float *tt, uint32_t n_pts, double tt_min, double tt_span,
    const riet_peak_prep *pk, uint32_t n_peaks, uint32_t n_bg,
    const double prm[13], const float *y_obs, const float *wt, float *y_calc)
{
    const double z0 = prm[1], eta = prm[5];
    const double c_g0 = 2.0 * XR_SQRT_LN2_PI;
    const double c_l0 = 2.0 / XR_PI;
    const double four_ln2 = 4.0 * XR_LN2;
    double phi_obj = 0.0;

    // Precompute per-peak constants for NEON evaluation
    float pos_a[BM_XRAY_RIETVELD_MAX_PEAKS];
    float inv_h_a[BM_XRAY_RIETVELD_MAX_PEAKS];
    float cg_a[BM_XRAY_RIETVELD_MAX_PEAKS];
    float cl_a[BM_XRAY_RIETVELD_MAX_PEAKS];
    for (uint32_t k = 0u; k < n_peaks; k++) {
        pos_a[k] = (float)(pk[k].two_th_deg + z0);
        double inv_h = 1.0 / pk[k].h_fwhm;
        inv_h_a[k] = (float)inv_h;
        cg_a[k] = (float)(pk[k].amp * (1.0 - eta) * c_g0 * inv_h);
        cl_a[k] = (float)(pk[k].amp * eta * c_l0 * inv_h);
    }

    uint32_t i = 0u;
    const float32x4_t v_m4ln2 = vdupq_n_f32((float)(-four_ln2));
    const float32x4_t v_4 = vdupq_n_f32(4.0f);
    const float32x4_t v_1 = vdupq_n_f32(1.0f);

    for (; i + 4u <= n_pts; i += 4u) {
        float32x4_t vtt = vld1q_f32(tt + i);
        float bg_a[4];
        for (int b = 0; b < 4; b++) {
            double u = tt_span > 0.0
                           ? (2.0 * ((double)tt[i + (uint32_t)b] - tt_min) / tt_span - 1.0)
                           : 0.0;
            double T[6];
            eval_cheb_basis(u, n_bg, T);
            double bg = 0.0;
            for (uint32_t c = 0u; c < n_bg; c++) bg += prm[7u + c] * T[c];
            bg_a[b] = (float)bg;
        }
        float32x4_t vy = vld1q_f32(bg_a);
        for (uint32_t k = 0u; k < n_peaks; k++) {
            float32x4_t dx = vsubq_f32(vtt, vdupq_n_f32(pos_a[k]));
            float32x4_t xh = vmulq_f32(dx, vdupq_n_f32(inv_h_a[k]));
            float32x4_t xh2 = vmulq_f32(xh, xh);
            float32x4_t eg = xr_vexpq_f32(vmulq_f32(v_m4ln2, xh2));
            float32x4_t el = vdivq_f32(v_1, vfmaq_f32(v_1, v_4, xh2));
            vy = vfmaq_f32(vy, vdupq_n_f32(cg_a[k]), eg);
            vy = vfmaq_f32(vy, vdupq_n_f32(cl_a[k]), el);
        }
        float yv[4];
        vst1q_f32(yv, vy);
        for (int b = 0; b < 4; b++) {
            uint32_t idx = i + (uint32_t)b;
            if (y_calc != NULL) y_calc[idx] = yv[b];
            if (y_obs != NULL) {
                double yo = (double)y_obs[idx];
                double wi = wt != NULL ? (double)wt[idx]
                                       : (1.0 / (yo > 1.0 ? yo : 1.0));
                double r = yo - (double)yv[b];
                phi_obj += wi * r * r;
            }
        }
    }
    for (; i < n_pts; i++) {
        double tti = (double)tt[i];
        double u = tt_span > 0.0 ? (2.0 * (tti - tt_min) / tt_span - 1.0) : 0.0;
        double T[6];
        eval_cheb_basis(u, n_bg, T);
        double y = 0.0;
        for (uint32_t c = 0u; c < n_bg; c++) y += prm[7u + c] * T[c];
        for (uint32_t k = 0u; k < n_peaks; k++) {
            double x = tti - (pk[k].two_th_deg + z0);
            double xh = x / pk[k].h_fwhm;
            double xh2 = xh * xh;
            double g = (c_g0 / pk[k].h_fwhm) * exp(-four_ln2 * xh2);
            double l = (c_l0 / pk[k].h_fwhm) / (1.0 + 4.0 * xh2);
            y += pk[k].amp * ((1.0 - eta) * g + eta * l);
        }
        if (y_calc != NULL) y_calc[i] = (float)y;
        if (y_obs != NULL) {
            double yo = (double)y_obs[i];
            double wi = wt != NULL ? (double)wt[i] : (1.0 / (yo > 1.0 ? yo : 1.0));
            double r = yo - y;
            phi_obj += wi * r * r;
        }
    }
    return phi_obj;
}

static double eval_riet_normal_eq(
    const float *tt, uint32_t n_pts, double tt_min, double tt_span,
    const riet_peak_prep *pk, uint32_t n_peaks, uint32_t n_bg,
    const double prm[13], const uint32_t active_idx[13], uint32_t n_free,
    const float *y_obs, const float *wt, double *jtj, double *jtr,
    float *y_calc, float *jac_scan)
{
    const double S = prm[0], z0 = prm[1], eta = prm[5];
    const double c_g0 = 2.0 * XR_SQRT_LN2_PI;
    const double c_l0 = 2.0 / XR_PI;
    const double four_ln2 = 4.0 * XR_LN2;
    const double eight_ln2 = 8.0 * XR_LN2;
    if (jtj != NULL) memset(jtj, 0, (size_t)n_free * n_free * sizeof(double));
    if (jtr != NULL) memset(jtr, 0, (size_t)n_free * sizeof(double));
    double phi_obj = 0.0;

    for (uint32_t i = 0u; i < n_pts; i++) {
        double tti = (double)tt[i];
        double u = tt_span > 0.0 ? (2.0 * (tti - tt_min) / tt_span - 1.0) : 0.0;
        double T[6];
        eval_cheb_basis(u, n_bg, T);
        double y = 0.0;
        double jfull[13];
        memset(jfull, 0, sizeof jfull);
        for (uint32_t c = 0u; c < n_bg; c++) {
            y += prm[7u + c] * T[c];
            jfull[7u + c] = T[c];
        }
        for (uint32_t k = 0u; k < n_peaks; k++) {
            double x = tti - (pk[k].two_th_deg + z0);
            double H = pk[k].h_fwhm;
            double xh = x / H;
            double xh2 = xh * xh;
            double g = (c_g0 / H) * exp(-four_ln2 * xh2);
            double l_den = 1.0 + 4.0 * xh2;
            double l = (c_l0 / H) / l_den;
            double pv = (1.0 - eta) * g + eta * l;
            double amp = pk[k].amp;
            y += amp * pv;

            double dg_dx = -g * (eight_ln2 * xh / H);
            double dl_dx = -l * (8.0 * xh / (H * l_den));
            double dpv_dx = (1.0 - eta) * dg_dx + eta * dl_dx;

            double dg_dh = g * (eight_ln2 * xh2 - 1.0) / H;
            double dl_dh = l * (4.0 * xh2 - 1.0) / (H * l_den);
            double dpv_dh = (1.0 - eta) * dg_dh + eta * dl_dh;

            double fac_h = amp * dpv_dh / (2.0 * H);
            double tth = pk[k].tan_th;

            jfull[0] += pk[k].mult_f2 * pk[k].lp * pv; // d/dS
            jfull[1] += -amp * dpv_dx;                 // d/dz0
            jfull[2] += fac_h * tth * tth;             // d/dU
            jfull[3] += fac_h * tth;                   // d/dV
            jfull[4] += fac_h;                         // d/dW
            jfull[5] += amp * (l - g);                 // d/deta
            jfull[6] += S * pk[k].mult_f2 * pk[k].d_lp_da * pv -
                        amp * dpv_dx * pk[k].d_2th_da +
                        amp * dpv_dh * pk[k].d_h_da;   // d/da_lat
        }
        if (y_calc != NULL) y_calc[i] = (float)y;
        if (jac_scan != NULL) {
            float *jd = jac_scan + (size_t)i * BM_XRAY_RIETVELD_PARAM_STRIDE;
            for (uint32_t m = 0u; m < 7u + n_bg; m++) jd[m] = (float)jfull[m];
            for (uint32_t m = 7u + n_bg; m < BM_XRAY_RIETVELD_PARAM_STRIDE; m++) {
                jd[m] = 0.0f;
            }
        }
        if (y_obs != NULL) {
            double yo = (double)y_obs[i];
            double wi = wt != NULL ? (double)wt[i] : (1.0 / (yo > 1.0 ? yo : 1.0));
            double res = yo - y;
            phi_obj += wi * res * res;
            if (jtj != NULL && jtr != NULL) {
                for (uint32_t a = 0u; a < n_free; a++) {
                    double ja = jfull[active_idx[a]];
                    double wja = wi * ja;
                    jtr[a] += wja * res;
                    for (uint32_t b = a; b < n_free; b++) {
                        jtj[a * n_free + b] += wja * jfull[active_idx[b]];
                    }
                }
            }
        }
    }
    if (jtj != NULL) {
        for (uint32_t a = 0u; a < n_free; a++) {
            for (uint32_t b = 0u; b < a; b++) {
                jtj[a * n_free + b] = jtj[b * n_free + a];
            }
        }
    }
    return phi_obj;
}

static void rietveld_worker(void *raw, uint32_t part, uint32_t nparts)
{
    riet_work *w = (riet_work *)raw;
    const bm_xray_rietveld_params *p = w->p;
    const uint32_t span = w->s1 - w->s0;
    const uint32_t chunk = (span + nparts - 1u) / nparts;
    const uint32_t sa = w->s0 + part * chunk;
    uint32_t sb = sa + chunk;
    if (sb > w->s1) sb = w->s1;
    if (sa >= sb) return;

    const uint32_t n_pts = p->n_pts;
    const uint32_t n_peaks = p->n_peaks;
    const uint32_t n_bg = p->n_bg;
    const uint32_t n_prm = 7u + n_bg;
    const double lam = (double)p->wavelength;
    const double tol = p->tol > 0.0f ? (double)p->tol : 1e-6;
    const double lam_init = p->damping > 0.0f ? (double)p->damping : 1e-3;
    const int fixed_it = (p->flags & BM_XRAY_RIETVELD_FLAG_FIXED_ITERS) != 0u;

    uint32_t active_idx[13];
    uint32_t n_free = 0u;
    for (uint32_t m = 0u; m < n_prm; m++) {
        if ((p->refine_mask & (1u << m)) != 0u) active_idx[n_free++] = m;
    }

    riet_peak_prep pk_cur[BM_XRAY_RIETVELD_MAX_PEAKS];
    riet_peak_prep pk_try[BM_XRAY_RIETVELD_MAX_PEAKS];

    uint32_t fl = 0u, max_it = 0u, conv_cnt = 0u;
    double tot = 0.0, rwp_sum = 0.0, sc = 0.0, ss = 0.0, pk_val = 0.0;

    for (uint32_t s = sa; s < sb; s++) {
        const float *pin = w->init_params_in + (size_t)s * BM_XRAY_RIETVELD_PARAM_STRIDE;
        const float *yo = w->y_obs_in ? (w->y_obs_in + (size_t)s * n_pts) : NULL;
        const float *wt = w->weights_in ? (w->weights_in + (size_t)s * n_pts) : NULL;
        float *yc = w->y_calc_out + (size_t)s * n_pts;
        float *po = w->params_out + (size_t)s * BM_XRAY_RIETVELD_PARAM_STRIDE;
        float *mo = w->metrics_out ? (w->metrics_out + (size_t)s * BM_XRAY_RIETVELD_METRICS_STRIDE) : NULL;
        float *jo = w->jac_out ? (w->jac_out + (size_t)s * n_pts * BM_XRAY_RIETVELD_PARAM_STRIDE) : NULL;

        uint32_t s_fl = 0u;
        double prm[13];
        memset(prm, 0, sizeof prm);
        for (uint32_t m = 0u; m < n_prm; m++) {
            if (!isfinite(pin[m])) s_fl |= XR_ST_NONFINITE;
            prm[m] = (double)pin[m];
        }
        if (yo != NULL && !scan_finite_f32(yo, n_pts)) s_fl |= XR_ST_NONFINITE;
        if (wt != NULL) {
            for (uint32_t i = 0u; i < n_pts; i++) {
                if (!isfinite(wt[i])) s_fl |= XR_ST_NONFINITE;
                else if (!check_pos_f32(wt[i])) s_fl |= XR_ST_RANGE;
            }
        }
        if ((s_fl & XR_ST_NONFINITE) != 0u) { fl |= XR_ST_NONFINITE; continue; }
        if (s_fl != 0u) { fl |= s_fl; continue; }
        if (!riet_prepare_peaks(w->peaks_in, n_peaks, lam, prm, pk_cur)) {
            fl |= XR_ST_RANGE;
            continue;
        }

        uint32_t it_used = 0u;
        int converged = (p->max_iters == 0u || n_free == 0u) ? 1 : 0;
        double phi_cur = 0.0;

        if (p->max_iters > 0u && n_free > 0u && yo != NULL) {
            double lm_lam = lam_init;
            double jtj[13 * 13], jtr[13], A_d[13 * 13], dp[13];
            phi_cur = eval_riet_profile_only(w->two_theta_in, n_pts, w->tt_min,
                                             w->tt_span, pk_cur, n_peaks, n_bg,
                                             prm, yo, wt, NULL);
            for (uint32_t it = 0u; it < p->max_iters; it++) {
                it_used = it + 1u;
                phi_cur = eval_riet_normal_eq(w->two_theta_in, n_pts, w->tt_min,
                                              w->tt_span, pk_cur, n_peaks, n_bg,
                                              prm, active_idx, n_free, yo, wt,
                                              jtj, jtr, NULL, NULL);
                double g_norm = 0.0;
                for (uint32_t a = 0u; a < n_free; a++) {
                    if (fabs(jtr[a]) > g_norm) g_norm = fabs(jtr[a]);
                }
                if (!fixed_it && (phi_cur <= tol * tol || g_norm <= 1e-12)) {
                    converged = 1;
                    break;
                }
                int accepted = 0;
                for (int sub = 0; sub < 6; sub++) {
                    for (uint32_t a = 0u; a < n_free; a++) {
                        for (uint32_t b = 0u; b < n_free; b++) {
                            A_d[a * n_free + b] = jtj[a * n_free + b];
                        }
                        double diag = jtj[a * n_free + a];
                        A_d[a * n_free + a] += lm_lam * (diag > 1e-12 ? diag : 1.0);
                    }
                    if (!solve_sym_lu_d(n_free, A_d, jtr, dp)) {
                        lm_lam = fmin(lm_lam * 10.0, 1e9);
                        continue;
                    }
                    double prm_try[13];
                    memcpy(prm_try, prm, sizeof prm_try);
                    double step_rel = 0.0;
                    for (uint32_t a = 0u; a < n_free; a++) {
                        uint32_t idx = active_idx[a];
                        prm_try[idx] += dp[a];
                        double denom = fabs(prm[idx]) > 1.0 ? fabs(prm[idx]) : 1.0;
                        double r = fabs(dp[a]) / denom;
                        if (r > step_rel) step_rel = r;
                    }
                    if (prm_try[5] < 0.0) prm_try[5] = 0.0;
                    if (prm_try[5] > 1.0) prm_try[5] = 1.0;
                    if (!riet_prepare_peaks(w->peaks_in, n_peaks, lam, prm_try, pk_try)) {
                        lm_lam = fmin(lm_lam * 10.0, 1e9);
                        continue;
                    }
                    double phi_try = eval_riet_profile_only(
                        w->two_theta_in, n_pts, w->tt_min, w->tt_span, pk_try,
                        n_peaks, n_bg, prm_try, yo, wt, NULL);
                    if (isfinite(phi_try) && phi_try <= phi_cur) {
                        double rel_impr = (phi_cur - phi_try) / (phi_cur > 1e-24 ? phi_cur : 1.0);
                        memcpy(prm, prm_try, sizeof prm);
                        memcpy(pk_cur, pk_try, n_peaks * sizeof(riet_peak_prep));
                        phi_cur = phi_try;
                        lm_lam = fmax(lm_lam * 0.3, 1e-7);
                        accepted = 1;
                        if (!fixed_it && (step_rel < tol || rel_impr < tol * 1e-2)) {
                            converged = 1;
                        }
                        break;
                    }
                    lm_lam = fmin(lm_lam * 10.0, 1e9);
                }
                if (!fixed_it && (converged || !accepted)) break;
            }
        }

        // Final profile (+ optional analytical Jacobian) evaluation
        if (jo != NULL) {
            phi_cur = eval_riet_normal_eq(w->two_theta_in, n_pts, w->tt_min,
                                          w->tt_span, pk_cur, n_peaks, n_bg,
                                          prm, active_idx, n_free, yo, wt,
                                          NULL, NULL, yc, jo);
        } else {
            phi_cur = eval_riet_profile_only(w->two_theta_in, n_pts, w->tt_min,
                                             w->tt_span, pk_cur, n_peaks, n_bg,
                                             prm, yo, wt, yc);
        }

        for (uint32_t m = 0u; m < n_prm; m++) {
            if (!isfinite(prm[m]) || fabs(prm[m]) > (double)FLT_MAX) {
                fl |= XR_ST_NONFINITE;
            }
            po[m] = (float)prm[m];
        }
        for (uint32_t m = n_prm; m < BM_XRAY_RIETVELD_PARAM_STRIDE; m++) po[m] = 0.0f;

        double y_obs_w2 = 0.0;
        for (uint32_t i = 0u; i < n_pts; i++) {
            float yv = yc[i];
            if (!isfinite(yv)) { fl |= XR_ST_NONFINITE; continue; }
            tot += (double)yv;
            double ay = fabs((double)yv);
            if (ay > pk_val) pk_val = ay;
            ssq_add_d(&sc, &ss, (double)yv);
            if (yo != NULL) {
                double yoi = (double)yo[i];
                double wi = wt != NULL ? (double)wt[i] : (1.0 / (yoi > 1.0 ? yoi : 1.0));
                y_obs_w2 += wi * yoi * yoi;
            }
        }
        if (jo != NULL && !scan_finite_f32(jo, (size_t)n_pts * BM_XRAY_RIETVELD_PARAM_STRIDE)) {
            fl |= XR_ST_NONFINITE;
        }
        double r_wp = (yo != NULL && y_obs_w2 > 0.0) ? sqrt(phi_cur / y_obs_w2) : 0.0;
        uint32_t dof = n_pts > n_free ? (n_pts - n_free) : 1u;
        double chi2 = yo != NULL ? (phi_cur / (double)dof) : 0.0;
        if (!isfinite(r_wp) || fabs(r_wp) > (double)FLT_MAX ||
            !isfinite(chi2) || fabs(chi2) > (double)FLT_MAX) {
            fl |= XR_ST_NONFINITE;
        }
        if (mo != NULL) {
            mo[0] = (float)r_wp;
            mo[1] = (float)chi2;
            mo[2] = (float)it_used;
            mo[3] = converged ? 1.0f : 0.0f;
        }
        if (it_used > max_it) max_it = it_used;
        if (converged) conv_cnt++;
        rwp_sum += r_wp;
    }

    w->part_fl[part] = fl;
    w->part_max_it[part] = max_it;
    w->part_conv[part] = conv_cnt;
    w->part_tot[part] = tot;
    w->part_rwp[part] = rwp_sum;
    w->part_sc[part] = sc;
    w->part_ss[part] = ss;
    w->part_pk[part] = pk_val;
}

BM_XRAY_HIDDEN bm_status bm_xray_cpu_rietveld_range(
    const float *two_theta_in, const float *peaks_in,
    const float *init_params_in, const float *y_obs_in, const float *weights_in,
    float *y_calc_out, float *params_out, float *metrics_out, float *jac_out,
    const bm_xray_rietveld_params *p, uint32_t s0, uint32_t s1,
    uint32_t *max_it_out, uint32_t *conv_out, double *tot_out, double *rwp_out,
    double *sc_out, double *ss_out, double *pk_out)
{
    uint32_t st_fl = 0u;
    double tt_min = 1e30, tt_max = -1e30;
    for (uint32_t i = 0u; i < p->n_pts; i++) {
        float t = two_theta_in[i];
        if (!isfinite(t)) st_fl |= XR_ST_NONFINITE;
        else if (!(t >= FLT_MIN) || t >= 180.0f) st_fl |= XR_ST_RANGE;
        else {
            if ((double)t < tt_min) tt_min = (double)t;
            if ((double)t > tt_max) tt_max = (double)t;
        }
    }
    for (uint32_t k = 0u; k < p->n_peaks; k++) {
        const float *pk = peaks_in + (size_t)k * 4u;
        if (!isfinite(pk[0]) || !isfinite(pk[1])) st_fl |= XR_ST_NONFINITE;
        else if (!check_pos_f32(pk[0]) || pk[1] < 0.0f) st_fl |= XR_ST_RANGE;
    }
    if ((st_fl & XR_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if (st_fl != 0u) {
        // Scan scan-specific inputs for non-finite so NONFINITE beats RANGE
        const uint32_t n_prm = 7u + p->n_bg;
        for (uint32_t s = s0; s < s1; s++) {
            const float *pin = init_params_in + (size_t)s * BM_XRAY_RIETVELD_PARAM_STRIDE;
            for (uint32_t m = 0u; m < n_prm; m++) {
                if (!isfinite(pin[m])) return BM_ERR_NONFINITE;
            }
            if (y_obs_in != NULL && !scan_finite_f32(y_obs_in + (size_t)s * p->n_pts, p->n_pts)) {
                return BM_ERR_NONFINITE;
            }
            if (weights_in != NULL && !scan_finite_f32(weights_in + (size_t)s * p->n_pts, p->n_pts)) {
                return BM_ERR_NONFINITE;
            }
        }
        return flags_to_status(st_fl);
    }

    riet_work w;
    memset(&w, 0, sizeof w);
    w.two_theta_in = two_theta_in;
    w.peaks_in = peaks_in;
    w.init_params_in = init_params_in;
    w.y_obs_in = y_obs_in;
    w.weights_in = weights_in;
    w.y_calc_out = y_calc_out;
    w.params_out = params_out;
    w.metrics_out = metrics_out;
    w.jac_out = jac_out;
    w.p = p;
    w.s0 = s0;
    w.s1 = s1;
    w.tt_min = tt_min;
    w.tt_span = tt_max - tt_min;

    uint32_t nparts = resolve_threads(p->threads, s1 - s0, 1u);
    xr_pool_run(rietveld_worker, &w, nparts);

    uint32_t max_it = 0u, conv_cnt = 0u;
    double tot = 0.0, rwp_sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nparts; t++) {
        st_fl |= w.part_fl[t];
        if (w.part_max_it[t] > max_it) max_it = w.part_max_it[t];
        conv_cnt += w.part_conv[t];
        tot += w.part_tot[t];
        rwp_sum += w.part_rwp[t];
        if (w.part_pk[t] > pk) pk = w.part_pk[t];
        ssq_merge_d(&sc, &ss, w.part_sc[t], w.part_ss[t]);
    }
    if (st_fl != 0u) return flags_to_status(st_fl);
    if (max_it_out != NULL) *max_it_out = max_it;
    if (conv_out != NULL) *conv_out = conv_cnt;
    if (tot_out != NULL) *tot_out = tot;
    if (rwp_out != NULL) *rwp_out = rwp_sum;
    if (sc_out != NULL) *sc_out = sc;
    if (ss_out != NULL) *ss_out = ss;
    if (pk_out != NULL) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_xray_rietveld_f32(const float *two_theta_in,
                                   const float *peaks_in,
                                   const float *init_params_in,
                                   const float *y_obs_in,
                                   const float *weights_in, float *y_calc_out,
                                   float *params_out, float *metrics_out,
                                   float *jac_out,
                                   const bm_xray_rietveld_params *params,
                                   bm_xray_info *info)
{
    bm_status st = bm_xray_rietveld_params_check(params);
    if (st != BM_OK) return st;
    if (two_theta_in == NULL || peaks_in == NULL || init_params_in == NULL ||
        y_calc_out == NULL || params_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->max_iters > 0u && y_obs_in == NULL) return BM_ERR_ARG;
    if (weights_in != NULL && y_obs_in == NULL) return BM_ERR_ARG;
    if (jac_out != NULL) {
        uint64_t jb = (uint64_t)params->n_scans * params->n_pts *
                      BM_XRAY_RIETVELD_PARAM_STRIDE * 4ull;
        if (jb > (uint64_t)UINT32_MAX || jb > XR_MAX_RAM_BYTES) {
            return BM_ERR_RANGE;
        }
    }

    const size_t y_bytes = (size_t)params->n_scans * params->n_pts * sizeof(float);
    const size_t prm_bytes = (size_t)params->n_scans * BM_XRAY_RIETVELD_PARAM_STRIDE * sizeof(float);
    const xr_ptr_range outs[4] = {
        {y_calc_out, y_bytes},
        {params_out, prm_bytes},
        {metrics_out, metrics_out ? (size_t)params->n_scans * BM_XRAY_RIETVELD_METRICS_STRIDE * sizeof(float) : 0u},
        {jac_out, jac_out ? (size_t)params->n_scans * params->n_pts * BM_XRAY_RIETVELD_PARAM_STRIDE * sizeof(float) : 0u},
    };
    const xr_ptr_range ins[5] = {
        {two_theta_in, (size_t)params->n_pts * sizeof(float)},
        {peaks_in, (size_t)params->n_peaks * 4u * sizeof(float)},
        {init_params_in, prm_bytes},
        {y_obs_in, y_obs_in ? y_bytes : 0u},
        {weights_in, weights_in ? y_bytes : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;

    uint32_t max_it = 0u, conv_cnt = 0u;
    double tot = 0.0, rwp_sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_xray_cpu_rietveld_range(two_theta_in, peaks_in, init_params_in,
                                    y_obs_in, weights_in, y_calc_out,
                                    params_out, metrics_out, jac_out, params,
                                    0u, params->n_scans, &max_it, &conv_cnt,
                                    &tot, &rwp_sum, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_scans;
        info->iters_used = max_it;
        info->aux_count = conv_cnt;
        info->total_value = tot / (double)((size_t)params->n_scans * params->n_pts);
        info->aux_value = rwp_sum / (double)params->n_scans;
        info->output_rms = sc * sqrt(ss / (double)((size_t)params->n_scans * params->n_pts));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: 3D Coherent Diffraction Imaging (CDI) Phase Retrieval (cdi3d)
// ---------------------------------------------------------------------------

static void fft1d_c2c_inplace(float *re, float *im, uint32_t n, int inv,
                              const double *tw_c, const double *tw_s)
{
    // Bit-reversal permutation
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t bit = n >> 1;
        while ((j & bit) != 0u) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const float sgn = inv ? 1.0f : -1.0f;
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        uint32_t half = len >> 1;
        uint32_t step = n / len;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t k = 0u; k < half; k++) {
                float wr = (float)tw_c[k * step];
                float wi = sgn * (float)tw_s[k * step];
                float ur = re[i + k], ui = im[i + k];
                float vr = re[i + k + half], vi = im[i + k + half];
                float tr = wr * vr - wi * vi;
                float ti = wr * vi + wi * vr;
                re[i + k] = ur + tr;
                im[i + k] = ui + ti;
                re[i + k + half] = ur - tr;
                im[i + k + half] = ui - ti;
            }
        }
    }
}

typedef struct cdi_fft_work {
    float *re;
    float *im;
    uint32_t nx, ny, nz;
    int inv;
    float scale;
    const double *tw_cx, *tw_sx;
    const double *tw_cy, *tw_sy;
    const double *tw_cz, *tw_sz;
} cdi_fft_work;

static void cdi_fft_xy_worker(void *raw, uint32_t part, uint32_t nparts)
{
    cdi_fft_work *w = (cdi_fft_work *)raw;
    const uint32_t nx = w->nx, ny = w->ny, nz = w->nz;
    const uint32_t chunk = (nz + nparts - 1u) / nparts;
    const uint32_t z0 = part * chunk;
    uint32_t z1 = z0 + chunk;
    if (z1 > nz) z1 = nz;
    if (z0 >= z1) return;

    float col_r[BM_XRAY_CDI_MAX_N], col_i[BM_XRAY_CDI_MAX_N];
    for (uint32_t z = z0; z < z1; z++) {
        size_t zoff = (size_t)z * ny * nx;
        // X-rows
        for (uint32_t y = 0u; y < ny; y++) {
            size_t roff = zoff + (size_t)y * nx;
            fft1d_c2c_inplace(w->re + roff, w->im + roff, nx, w->inv,
                              w->tw_cx, w->tw_sx);
        }
        // Y-columns (vectorize 4 adjacent x columns in NEON)
        uint32_t x = 0u;
        for (; x + 4u <= nx; x += 4u) {
            // Bit-reverse along Y for 4 columns
            uint32_t j = 0u;
            for (uint32_t i = 1u; i < ny; i++) {
                uint32_t bit = ny >> 1;
                while ((j & bit) != 0u) { j ^= bit; bit >>= 1; }
                j ^= bit;
                if (i < j) {
                    size_t oi = zoff + (size_t)i * nx + x;
                    size_t oj = zoff + (size_t)j * nx + x;
                    float32x4_t ri = vld1q_f32(w->re + oi), rj = vld1q_f32(w->re + oj);
                    float32x4_t ii = vld1q_f32(w->im + oi), ij = vld1q_f32(w->im + oj);
                    vst1q_f32(w->re + oi, rj); vst1q_f32(w->re + oj, ri);
                    vst1q_f32(w->im + oi, ij); vst1q_f32(w->im + oj, ii);
                }
            }
            const float sgn = w->inv ? 1.0f : -1.0f;
            for (uint32_t len = 2u; len <= ny; len <<= 1) {
                uint32_t half = len >> 1;
                uint32_t step = ny / len;
                for (uint32_t i = 0u; i < ny; i += len) {
                    for (uint32_t k = 0u; k < half; k++) {
                        float32x4_t wr = vdupq_n_f32((float)w->tw_cy[k * step]);
                        float32x4_t wi = vdupq_n_f32(sgn * (float)w->tw_sy[k * step]);
                        size_t o0 = zoff + (size_t)(i + k) * nx + x;
                        size_t o1 = zoff + (size_t)(i + k + half) * nx + x;
                        float32x4_t ur = vld1q_f32(w->re + o0), ui = vld1q_f32(w->im + o0);
                        float32x4_t vr = vld1q_f32(w->re + o1), vi = vld1q_f32(w->im + o1);
                        float32x4_t tr = vfmsq_f32(vmulq_f32(wr, vr), wi, vi);
                        float32x4_t ti = vfmaq_f32(vmulq_f32(wr, vi), wi, vr);
                        vst1q_f32(w->re + o0, vaddq_f32(ur, tr));
                        vst1q_f32(w->im + o0, vaddq_f32(ui, ti));
                        vst1q_f32(w->re + o1, vsubq_f32(ur, tr));
                        vst1q_f32(w->im + o1, vsubq_f32(ui, ti));
                    }
                }
            }
        }
        for (; x < nx; x++) {
            for (uint32_t y = 0u; y < ny; y++) {
                col_r[y] = w->re[zoff + (size_t)y * nx + x];
                col_i[y] = w->im[zoff + (size_t)y * nx + x];
            }
            fft1d_c2c_inplace(col_r, col_i, ny, w->inv, w->tw_cy, w->tw_sy);
            for (uint32_t y = 0u; y < ny; y++) {
                w->re[zoff + (size_t)y * nx + x] = col_r[y];
                w->im[zoff + (size_t)y * nx + x] = col_i[y];
            }
        }
    }
}

static void cdi_fft_z_worker(void *raw, uint32_t part, uint32_t nparts)
{
    cdi_fft_work *w = (cdi_fft_work *)raw;
    const uint32_t nx = w->nx, ny = w->ny, nz = w->nz;
    const size_t plane = (size_t)ny * nx;
    const uint32_t chunk = (ny + nparts - 1u) / nparts;
    const uint32_t y0 = part * chunk;
    uint32_t y1 = y0 + chunk;
    if (y1 > ny) y1 = ny;
    if (y0 >= y1) return;

    const float sgn = w->inv ? 1.0f : -1.0f;
    const float32x4_t vsc = vdupq_n_f32(w->scale);
    float col_r[BM_XRAY_CDI_MAX_N], col_i[BM_XRAY_CDI_MAX_N];

    for (uint32_t y = y0; y < y1; y++) {
        size_t yoff = (size_t)y * nx;
        uint32_t x = 0u;
        for (; x + 4u <= nx; x += 4u) {
            uint32_t j = 0u;
            for (uint32_t i = 1u; i < nz; i++) {
                uint32_t bit = nz >> 1;
                while ((j & bit) != 0u) { j ^= bit; bit >>= 1; }
                j ^= bit;
                if (i < j) {
                    size_t oi = (size_t)i * plane + yoff + x;
                    size_t oj = (size_t)j * plane + yoff + x;
                    float32x4_t ri = vld1q_f32(w->re + oi), rj = vld1q_f32(w->re + oj);
                    float32x4_t ii = vld1q_f32(w->im + oi), ij = vld1q_f32(w->im + oj);
                    vst1q_f32(w->re + oi, rj); vst1q_f32(w->re + oj, ri);
                    vst1q_f32(w->im + oi, ij); vst1q_f32(w->im + oj, ii);
                }
            }
            for (uint32_t len = 2u; len <= nz; len <<= 1) {
                uint32_t half = len >> 1;
                uint32_t step = nz / len;
                for (uint32_t i = 0u; i < nz; i += len) {
                    for (uint32_t k = 0u; k < half; k++) {
                        float32x4_t wr = vdupq_n_f32((float)w->tw_cz[k * step]);
                        float32x4_t wi = vdupq_n_f32(sgn * (float)w->tw_sz[k * step]);
                        size_t o0 = (size_t)(i + k) * plane + yoff + x;
                        size_t o1 = (size_t)(i + k + half) * plane + yoff + x;
                        float32x4_t ur = vld1q_f32(w->re + o0), ui = vld1q_f32(w->im + o0);
                        float32x4_t vr = vld1q_f32(w->re + o1), vi = vld1q_f32(w->im + o1);
                        float32x4_t tr = vfmsq_f32(vmulq_f32(wr, vr), wi, vi);
                        float32x4_t ti = vfmaq_f32(vmulq_f32(wr, vi), wi, vr);
                        vst1q_f32(w->re + o0, vaddq_f32(ur, tr));
                        vst1q_f32(w->im + o0, vaddq_f32(ui, ti));
                        vst1q_f32(w->re + o1, vsubq_f32(ur, tr));
                        vst1q_f32(w->im + o1, vsubq_f32(ui, ti));
                    }
                }
            }
            if (w->scale != 1.0f) {
                for (uint32_t z = 0u; z < nz; z++) {
                    size_t o = (size_t)z * plane + yoff + x;
                    vst1q_f32(w->re + o, vmulq_f32(vld1q_f32(w->re + o), vsc));
                    vst1q_f32(w->im + o, vmulq_f32(vld1q_f32(w->im + o), vsc));
                }
            }
        }
        for (; x < nx; x++) {
            for (uint32_t z = 0u; z < nz; z++) {
                size_t o = (size_t)z * plane + yoff + x;
                col_r[z] = w->re[o];
                col_i[z] = w->im[o];
            }
            fft1d_c2c_inplace(col_r, col_i, nz, w->inv, w->tw_cz, w->tw_sz);
            for (uint32_t z = 0u; z < nz; z++) {
                size_t o = (size_t)z * plane + yoff + x;
                w->re[o] = col_r[z] * w->scale;
                w->im[o] = col_i[z] * w->scale;
            }
        }
    }
}

bm_status bm_cpu_xray_cdi3d_f32(const float *amp_in, const uint32_t *support_in,
                                const float *rho_in, float *rho_out,
                                float *errors_out,
                                const bm_xray_cdi3d_params *params,
                                bm_xray_info *info)
{
    bm_status st = bm_xray_cdi3d_params_check(params);
    if (st != BM_OK) return st;
    if (amp_in == NULL || support_in == NULL || rho_in == NULL ||
        rho_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t vol = (size_t)params->nx * params->ny * params->nz;
    const xr_ptr_range outs[2] = {
        {rho_out, vol * 2u * sizeof(float)},
        {errors_out, errors_out ? (size_t)params->n_iters * 2u * sizeof(float) : 0u},
    };
    const xr_ptr_range ins[3] = {
        {amp_in, vol * sizeof(float)},
        {support_in, vol * sizeof(uint32_t)},
        {rho_in, vol * 2u * sizeof(float)},
    };
    if (check_cpu_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

    uint32_t st_fl = 0u;
    double amp_sq_sum = 0.0;
    for (size_t i = 0u; i < vol; i++) {
        float m = amp_in[i];
        if (!isfinite(m)) st_fl |= XR_ST_NONFINITE;
        else if (m < 0.0f) st_fl |= XR_ST_RANGE;
        else amp_sq_sum += (double)m * (double)m;
        if (support_in[i] > 1u) st_fl |= XR_ST_RANGE;
        float r0 = rho_in[2u * i], i0 = rho_in[2u * i + 1u];
        if (!isfinite(r0) || !isfinite(i0)) st_fl |= XR_ST_NONFINITE;
    }
    if (st_fl != 0u) return flags_to_status(st_fl);

    int slot = -1;
    float *buf = (float *)xr_scratch_alloc(vol * 4u * sizeof(float), &slot);
    if (buf == NULL) return BM_ERR_MEMORY;
    float *cur_r = buf;
    float *cur_i = cur_r + vol;
    float *wk_r = cur_i + vol;
    float *wk_i = wk_r + vol;

    for (size_t i = 0u; i < vol; i++) {
        cur_r[i] = rho_in[2u * i];
        cur_i[i] = rho_in[2u * i + 1u];
    }

    double tw_cx[BM_XRAY_CDI_MAX_N], tw_sx[BM_XRAY_CDI_MAX_N];
    double tw_cy[BM_XRAY_CDI_MAX_N], tw_sy[BM_XRAY_CDI_MAX_N];
    double tw_cz[BM_XRAY_CDI_MAX_N], tw_sz[BM_XRAY_CDI_MAX_N];
    for (uint32_t k = 0u; k < params->nx; k++) {
        double a = XR_TWO_PI * (double)k / (double)params->nx;
        tw_cx[k] = cos(a); tw_sx[k] = sin(a);
    }
    for (uint32_t k = 0u; k < params->ny; k++) {
        double a = XR_TWO_PI * (double)k / (double)params->ny;
        tw_cy[k] = cos(a); tw_sy[k] = sin(a);
    }
    for (uint32_t k = 0u; k < params->nz; k++) {
        double a = XR_TWO_PI * (double)k / (double)params->nz;
        tw_cz[k] = cos(a); tw_sz[k] = sin(a);
    }

    cdi_fft_work fw;
    fw.re = wk_r; fw.im = wk_i;
    fw.nx = params->nx; fw.ny = params->ny; fw.nz = params->nz;
    fw.tw_cx = tw_cx; fw.tw_sx = tw_sx;
    fw.tw_cy = tw_cy; fw.tw_sy = tw_sy;
    fw.tw_cz = tw_cz; fw.tw_sz = tw_sz;

    uint32_t p_xy = resolve_threads(params->threads, params->nz, 1u);
    uint32_t p_z = resolve_threads(params->threads, params->ny, 1u);
    const float inv_n = 1.0f / (float)vol;
    const float beta = params->beta;
    const int real_pos = (params->flags & BM_XRAY_CDI_FLAG_REAL_POS) != 0u;

    double last_ef = 0.0, last_es = 0.0;
    for (uint32_t it = 0u; it < params->n_iters; it++) {
        memcpy(wk_r, cur_r, vol * sizeof(float));
        memcpy(wk_i, cur_i, vol * sizeof(float));
        // Forward 3D FFT
        fw.inv = 0; fw.scale = 1.0f;
        xr_pool_run(cdi_fft_xy_worker, &fw, p_xy);
        xr_pool_run(cdi_fft_z_worker, &fw, p_z);

        // Fourier modulus projection + E_F error
        double ef_num = 0.0;
        for (size_t i = 0u; i < vol; i++) {
            float xr = wk_r[i], xi = wk_i[i];
            if (!isfinite(xr) || !isfinite(xi)) {
                xr_scratch_free(buf, slot);
                return BM_ERR_NONFINITE;
            }
            double mag = safe_hypot2_d((double)xr, (double)xi);
            double m = (double)amp_in[i];
            double diff = mag - m;
            ef_num += diff * diff;
            if (mag > 0.0) {
                double sc = m / mag;
                wk_r[i] = (float)((double)xr * sc);
                wk_i[i] = (float)((double)xi * sc);
            } else {
                wk_r[i] = (float)m;
                wk_i[i] = 0.0f;
            }
        }
        last_ef = amp_sq_sum > 0.0 ? sqrt(ef_num / amp_sq_sum) : sqrt(ef_num);

        // Inverse 3D FFT (scaled by 1 / N)
        fw.inv = 1; fw.scale = inv_n;
        xr_pool_run(cdi_fft_xy_worker, &fw, p_xy);
        xr_pool_run(cdi_fft_z_worker, &fw, p_z);

        // Support energy error E_S + real-space projection update (ER / HIO / RAAR)
        double es_num = 0.0, es_den = 0.0;
        for (size_t i = 0u; i < vol; i++) {
            float pr = wk_r[i], pi = wk_i[i];
            float cr = cur_r[i], ci = cur_i[i];
            double p2 = (double)pr * pr + (double)pi * pi;
            es_den += p2;
            uint32_t sup = support_in[i];
            if (sup == 0u) es_num += p2;

            if (params->algo == BM_XRAY_CDI_ER) {
                if (sup != 0u && (!real_pos || pr >= 0.0f)) {
                    cur_r[i] = pr;
                    cur_i[i] = real_pos ? 0.0f : pi;
                } else {
                    cur_r[i] = 0.0f;
                    cur_i[i] = 0.0f;
                }
            } else if (params->algo == BM_XRAY_CDI_HIO) {
                if (sup != 0u && (!real_pos || pr >= 0.0f)) {
                    cur_r[i] = pr;
                    cur_i[i] = real_pos ? 0.0f : pi;
                } else {
                    cur_r[i] = cr - beta * pr;
                    cur_i[i] = ci - beta * pi;
                }
            } else {
                // Luke RAAR: beta * P_S(2*rho' - rho) + (1 - 2*beta)*rho' + beta*rho
                float yr = 2.0f * pr - cr;
                float yi = 2.0f * pi - ci;
                float psr = 0.0f, psi = 0.0f;
                if (sup != 0u && (!real_pos || yr >= 0.0f)) {
                    psr = yr;
                    psi = real_pos ? 0.0f : yi;
                }
                cur_r[i] = beta * psr + (1.0f - 2.0f * beta) * pr + beta * cr;
                cur_i[i] = beta * psi + (1.0f - 2.0f * beta) * pi + beta * ci;
            }
        }
        last_es = es_den > 0.0 ? sqrt(es_num / es_den) : 0.0;
        if (!isfinite(last_ef) || fabs(last_ef) > (double)FLT_MAX ||
            !isfinite(last_es) || fabs(last_es) > (double)FLT_MAX) {
            xr_scratch_free(buf, slot);
            return BM_ERR_NONFINITE;
        }
        if (errors_out != NULL) {
            errors_out[2u * it] = (float)last_ef;
            errors_out[2u * it + 1u] = (float)last_es;
        }
    }

    double tot_e = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (size_t i = 0u; i < vol; i++) {
        float r = cur_r[i], im = cur_i[i];
        if (!isfinite(r) || !isfinite(im)) {
            xr_scratch_free(buf, slot);
            return BM_ERR_NONFINITE;
        }
        rho_out[2u * i] = r;
        rho_out[2u * i + 1u] = im;
        double mag = safe_hypot2_d((double)r, (double)im);
        tot_e += mag * mag;
        if (mag > pk) pk = mag;
        ssq_add_d(&sc, &ss, mag);
    }
    xr_scratch_free(buf, slot);
    if (!isfinite(tot_e)) return BM_ERR_NONFINITE;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)vol;
        info->iters_used = params->n_iters;
        info->total_value = tot_e;
        info->aux_value = last_ef;
        info->output_rms = sc * sqrt(ss / (double)vol);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Batched N-Beam Dynamical Electron Diffraction (Bloch-Wave)
// ---------------------------------------------------------------------------

// Real symmetric tridiagonal implicit QL (EISPACK tql2) updating real
// orthogonal matrix Z[row, col] with 2-wide NEON float64x2_t vectorization.
static void tql2_real_d(uint32_t m, double *d, double *e, double *Z)
{
    if (m <= 1u) return;
    for (uint32_t i = 1u; i < m; i++) e[i - 1u] = e[i];
    e[m - 1u] = 0.0;

    for (uint32_t l = 0u; l < m; l++) {
        uint32_t iter = 0u;
        for (;;) {
            uint32_t k = l;
            for (; k + 1u < m; k++) {
                double dd = fabs(d[k]) + fabs(d[k + 1u]);
                if (fabs(e[k]) <= 1e-15 * dd) break;
            }
            if (k == l || iter >= 64u) break;
            iter++;
            double g = (d[l + 1u] - d[l]) / (2.0 * e[l]);
            double r = safe_hypot2_d(g, 1.0);
            g = d[k] - d[l] + e[l] / (g + safe_copysign_d(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            uint32_t i = k;
            int broken = 0;
            while (i > l) {
                i--;
                double f = s * e[i];
                double b = c * e[i];
                r = safe_hypot2_d(f, g);
                e[i + 1u] = r;
                if (r == 0.0) {
                    d[i + 1u] -= p;
                    e[k] = 0.0;
                    broken = 1;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1u] - p;
                double rr = (d[i] - g) * s + 2.0 * c * b;
                p = s * rr;
                d[i + 1u] = g + p;
                g = c * rr - b;
                // Update columns i and i+1 of Z stored column-major: Z[col * m + row]
                double *zi = Z + (size_t)i * m;
                double *zi1 = Z + (size_t)(i + 1u) * m;
                float64x2_t vs = vdupq_n_f64(s), vc = vdupq_n_f64(c);
                uint32_t row = 0u;
                for (; row + 2u <= m; row += 2u) {
                    float64x2_t gv = vld1q_f64(zi + row);
                    float64x2_t fv = vld1q_f64(zi1 + row);
                    vst1q_f64(zi1 + row, vfmaq_f64(vmulq_f64(vs, gv), vc, fv));
                    vst1q_f64(zi + row, vfmsq_f64(vmulq_f64(vc, gv), vs, fv));
                }
                for (; row < m; row++) {
                    double gv = zi[row], fv = zi1[row];
                    zi1[row] = s * gv + c * fv;
                    zi[row] = c * gv - s * fv;
                }
            }
            if (!broken) {
                d[l] -= p;
                e[l] = g;
                e[k] = 0.0;
            }
        }
    }
}

typedef struct bloch_work {
    const float *sg_in;
    const double *ur_sym;
    const double *ui_sym;
    const float *thick_in;
    float *psi_out;
    float *intensity_out;
    float *gamma_out;
    const bm_xray_bloch_params *p;
    uint32_t b0, b1;
    uint32_t part_fl[BM_XRAY_MAX_THREADS];
    double part_tot[BM_XRAY_MAX_THREADS];
    double part_sc[BM_XRAY_MAX_THREADS];
    double part_ss[BM_XRAY_MAX_THREADS];
    double part_pk[BM_XRAY_MAX_THREADS];
} bloch_work;

static void bloch_worker(void *raw, uint32_t part, uint32_t nparts)
{
    bloch_work *w = (bloch_work *)raw;
    const bm_xray_bloch_params *p = w->p;
    const uint32_t span = w->b1 - w->b0;
    const uint32_t chunk = (span + nparts - 1u) / nparts;
    const uint32_t ba = w->b0 + part * chunk;
    uint32_t bb = ba + chunk;
    if (bb > w->b1) bb = w->b1;
    if (ba >= bb) return;

    const uint32_t m = p->n_beams;
    const uint32_t nt = p->n_thick;
    const uint32_t inc = p->incident_beam;
    const double two_k = 2.0 * (double)p->k_mag;

    double ar[BM_XRAY_BLOCH_MAX_BEAMS * BM_XRAY_BLOCH_MAX_BEAMS];
    double ai[BM_XRAY_BLOCH_MAX_BEAMS * BM_XRAY_BLOCH_MAX_BEAMS];
    double Z[BM_XRAY_BLOCH_MAX_BEAMS * BM_XRAY_BLOCH_MAX_BEAMS]; // col-major Z[col*m + row]
    double vr[BM_XRAY_BLOCH_MAX_BEAMS][BM_XRAY_BLOCH_MAX_BEAMS];
    double vi[BM_XRAY_BLOCH_MAX_BEAMS][BM_XRAY_BLOCH_MAX_BEAMS];
    double betas[BM_XRAY_BLOCH_MAX_BEAMS], d[BM_XRAY_BLOCH_MAX_BEAMS], e[BM_XRAY_BLOCH_MAX_BEAMS];
    double sub_r[BM_XRAY_BLOCH_MAX_BEAMS], sub_i[BM_XRAY_BLOCH_MAX_BEAMS];
    double ph_r[BM_XRAY_BLOCH_MAX_BEAMS], ph_i[BM_XRAY_BLOCH_MAX_BEAMS];
    double pr[BM_XRAY_BLOCH_MAX_BEAMS], pi[BM_XRAY_BLOCH_MAX_BEAMS];
    double wr[BM_XRAY_BLOCH_MAX_BEAMS], wi[BM_XRAY_BLOCH_MAX_BEAMS];

    uint32_t fl = 0u;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = ba; b < bb; b++) {
        const float *sg = w->sg_in + (size_t)b * m;
        int bad = 0;
        for (uint32_t i = 0u; i < m; i++) {
            if (!isfinite(sg[i])) { fl |= XR_ST_NONFINITE; bad = 1; }
        }
        if (bad) continue;

        // Build Hermitian structure matrix A = U + diag(2 K s_g)
        memcpy(ar, w->ur_sym, (size_t)m * m * sizeof(double));
        memcpy(ai, w->ui_sym, (size_t)m * m * sizeof(double));
        for (uint32_t i = 0u; i < m; i++) {
            double da = two_k * (double)sg[i];
            double diag_re = ar[(size_t)i * m + i] + da;
            if (!isfinite(da) || fabs(da) > (double)FLT_MAX ||
                !isfinite(diag_re) || fabs(diag_re) > (double)FLT_MAX) {
                fl |= XR_ST_NONFINITE;
                bad = 1;
            }
            ar[(size_t)i * m + i] = diag_re;
            ai[(size_t)i * m + i] = 0.0;
        }
        if (bad) continue;

        // Complex Hermitian Householder tridiagonalization A = Q_H D_ph T D_ph^H Q_H^H
        for (uint32_t k = 0u; k + 2u < m; k++) {
            double mx = 0.0;
            for (uint32_t i = k + 1u; i < m; i++) {
                double xr = fabs(ar[(size_t)i * m + k]);
                double xi = fabs(ai[(size_t)i * m + k]);
                if (xr > mx) mx = xr;
                if (xi > mx) mx = xi;
            }
            if (mx == 0.0) {
                betas[k] = 0.0;
                sub_r[k + 1u] = 0.0;
                sub_i[k + 1u] = 0.0;
                continue;
            }
            double norm2 = 0.0;
            for (uint32_t i = k + 1u; i < m; i++) {
                double xr = ar[(size_t)i * m + k] / mx;
                double xi = ai[(size_t)i * m + k] / mx;
                vr[k][i] = xr;
                vi[k][i] = xi;
                norm2 += xr * xr + xi * xi;
            }
            double s = sqrt(norm2);
            double x0r = vr[k][k + 1u], x0i = vi[k][k + 1u];
            double a0 = safe_hypot2_d(x0r, x0i);
            double phr = a0 > 0.0 ? x0r / a0 : 1.0;
            double phi = a0 > 0.0 ? x0i / a0 : 0.0;
            double ap = a0 + s;
            vr[k][k + 1u] = ap * phr;
            vi[k][k + 1u] = ap * phi;
            double beta = 1.0 / (s * ap);
            betas[k] = beta;
            sub_r[k + 1u] = -mx * s * phr;
            sub_i[k + 1u] = -mx * s * phi;

            const double *vkr = vr[k], *vki = vi[k];
            for (uint32_t i = k + 1u; i < m; i++) {
                const double *ari = ar + (size_t)i * m;
                const double *aii = ai + (size_t)i * m;
                float64x2_t vsr = vdupq_n_f64(0.0), vsi = vdupq_n_f64(0.0);
                uint32_t j = k + 1u;
                for (; j + 2u <= m; j += 2u) {
                    float64x2_t hr = vld1q_f64(ari + j), hi = vld1q_f64(aii + j);
                    float64x2_t jr = vld1q_f64(vkr + j), ji = vld1q_f64(vki + j);
                    vsr = vfmsq_f64(vfmaq_f64(vsr, hr, jr), hi, ji);
                    vsi = vfmaq_f64(vfmaq_f64(vsi, hr, ji), hi, jr);
                }
                double sr = vaddvq_f64(vsr), si = vaddvq_f64(vsi);
                for (; j < m; j++) {
                    sr += ari[j] * vkr[j] - aii[j] * vki[j];
                    si += ari[j] * vki[j] + aii[j] * vkr[j];
                }
                pr[i] = beta * sr;
                pi[i] = beta * si;
            }
            double dot_re = 0.0;
            for (uint32_t i = k + 1u; i < m; i++) {
                dot_re += vkr[i] * pr[i] + vki[i] * pi[i];
            }
            double gam = 0.5 * beta * dot_re;
            for (uint32_t i = k + 1u; i < m; i++) {
                wr[i] = pr[i] - gam * vkr[i];
                wi[i] = pi[i] - gam * vki[i];
            }
            for (uint32_t i = k + 1u; i < m; i++) {
                double vir = vkr[i], vii = vki[i], wir = wr[i], wii = wi[i];
                double *ari = ar + (size_t)i * m;
                double *aii = ai + (size_t)i * m;
                float64x2_t v_vir = vdupq_n_f64(vir), v_vii = vdupq_n_f64(vii);
                float64x2_t v_wir = vdupq_n_f64(wir), v_wii = vdupq_n_f64(wii);
                uint32_t j = k + 1u;
                for (; j + 2u <= m; j += 2u) {
                    float64x2_t jr = vld1q_f64(vkr + j), ji = vld1q_f64(vki + j);
                    float64x2_t qr0 = vld1q_f64(wr + j), qi0 = vld1q_f64(wi + j);
                    float64x2_t dr = vfmaq_f64(vfmaq_f64(vmulq_f64(v_vir, qr0), v_vii, qi0), v_wir, jr);
                    dr = vfmaq_f64(dr, v_wii, ji);
                    float64x2_t di = vfmaq_f64(vfmsq_f64(vmulq_f64(v_vii, qr0), v_vir, qi0), v_wii, jr);
                    di = vfmsq_f64(di, v_wir, ji);
                    vst1q_f64(ari + j, vsubq_f64(vld1q_f64(ari + j), dr));
                    vst1q_f64(aii + j, vsubq_f64(vld1q_f64(aii + j), di));
                }
                for (; j < m; j++) {
                    double vjr = vkr[j], vji = vki[j], wjr = wr[j], wji = wi[j];
                    ari[j] -= (vir * wjr + vii * wji) + (wir * vjr + wii * vji);
                    aii[j] -= (vii * wjr - vir * wji) + (wii * vjr - wir * vji);
                }
                aii[i] = 0.0;
            }
        }
        sub_r[m - 1u] = ar[(size_t)(m - 1u) * m + (m - 2u)];
        sub_i[m - 1u] = ai[(size_t)(m - 1u) * m + (m - 2u)];
        for (uint32_t i = 0u; i < m; i++) d[i] = ar[(size_t)i * m + i];

        ph_r[0] = 1.0; ph_i[0] = 0.0; e[0] = 0.0;
        for (uint32_t k = 1u; k < m; k++) {
            double mag = safe_hypot2_d(sub_r[k], sub_i[k]);
            e[k] = mag;
            if (mag > 0.0) {
                double ur = sub_r[k] / mag, ui = sub_i[k] / mag;
                ph_r[k] = ur * ph_r[k - 1u] - ui * ph_i[k - 1u];
                ph_i[k] = ur * ph_i[k - 1u] + ui * ph_r[k - 1u];
            } else {
                ph_r[k] = ph_r[k - 1u];
                ph_i[k] = ph_i[k - 1u];
            }
        }

        // Identity Z (column-major) -> real symmetric tridiagonal QL
        memset(Z, 0, (size_t)m * m * sizeof(double));
        for (uint32_t i = 0u; i < m; i++) Z[(size_t)i * m + i] = 1.0;
        tql2_real_d(m, d, e, Z);

        // Sort eigenvalues ascending for deterministic gamma_out
        if (w->gamma_out != NULL) {
            double d_sorted[BM_XRAY_BLOCH_MAX_BEAMS];
            memcpy(d_sorted, d, m * sizeof(double));
            for (uint32_t i = 0u; i + 1u < m; i++) {
                uint32_t best = i;
                for (uint32_t j = i + 1u; j < m; j++) {
                    if (d_sorted[j] < d_sorted[best]) best = j;
                }
                if (best != i) {
                    double tmp = d_sorted[i];
                    d_sorted[i] = d_sorted[best];
                    d_sorted[best] = tmp;
                }
            }
            float *go = w->gamma_out + (size_t)b * m;
            for (uint32_t j = 0u; j < m; j++) {
                double gj = d_sorted[j] / two_k;
                if (!isfinite(gj) || fabs(gj) > (double)FLT_MAX) fl |= XR_ST_NONFINITE;
                go[j] = (float)gj;
            }
        }

        // Fast O(N^2) propagation without forming O(N^3) complex Q_H:
        // q0 = D_ph^H * Q_H^H * e_inc, then c0_conj = Z^T * q0
        double q0r[BM_XRAY_BLOCH_MAX_BEAMS], q0i[BM_XRAY_BLOCH_MAX_BEAMS];
        memset(q0r, 0, m * sizeof(double));
        memset(q0i, 0, m * sizeof(double));
        q0r[inc] = 1.0;
        if (inc > 0u) {
            for (uint32_t k = 0u; k + 2u < m; k++) {
                double beta = betas[k];
                if (beta == 0.0) continue;
                double dr = 0.0, di = 0.0;
                for (uint32_t i = k + 1u; i < m; i++) {
                    dr += vr[k][i] * q0r[i] + vi[k][i] * q0i[i];
                    di += vr[k][i] * q0i[i] - vi[k][i] * q0r[i];
                }
                dr *= beta; di *= beta;
                for (uint32_t i = k + 1u; i < m; i++) {
                    q0r[i] -= vr[k][i] * dr - vi[k][i] * di;
                    q0i[i] -= vr[k][i] * di + vi[k][i] * dr;
                }
            }
            for (uint32_t i = 0u; i < m; i++) {
                double xr = q0r[i], xi = q0i[i];
                q0r[i] = xr * ph_r[i] + xi * ph_i[i];
                q0i[i] = xi * ph_r[i] - xr * ph_i[i];
            }
        }
        double c0r[BM_XRAY_BLOCH_MAX_BEAMS], c0i[BM_XRAY_BLOCH_MAX_BEAMS];
        for (uint32_t j = 0u; j < m; j++) {
            const double *zj = Z + (size_t)j * m;
            if (inc == 0u) {
                c0r[j] = zj[0];
                c0i[j] = 0.0;
            } else {
                double sr = 0.0, si = 0.0;
                for (uint32_t i = 0u; i < m; i++) {
                    sr += zj[i] * q0r[i];
                    si += zj[i] * q0i[i];
                }
                c0r[j] = sr;
                c0i[j] = si;
            }
        }

        // Propagate to each crystal thickness t_idx
        double gam_arr[BM_XRAY_BLOCH_MAX_BEAMS];
        for (uint32_t j = 0u; j < m; j++) gam_arr[j] = d[j] / two_k;

        for (uint32_t ti = 0u; ti < nt; ti++) {
            double t_ang = (double)w->thick_in[ti];
            double yr[BM_XRAY_BLOCH_MAX_BEAMS], yi[BM_XRAY_BLOCH_MAX_BEAMS];
            memset(yr, 0, m * sizeof(double));
            memset(yi, 0, m * sizeof(double));
            for (uint32_t j = 0u; j < m; j++) {
                double cyc = gam_arr[j] * t_ang;
                double ang = XR_TWO_PI * (cyc - rint(cyc));
                double ce = cos(ang), se = sin(ang);
                double ur = c0r[j] * ce - c0i[j] * se;
                double ui = c0r[j] * se + c0i[j] * ce;
                const double *zj = Z + (size_t)j * m;
                float64x2_t vur = vdupq_n_f64(ur), vui = vdupq_n_f64(ui);
                uint32_t i = 0u;
                for (; i + 2u <= m; i += 2u) {
                    float64x2_t zv = vld1q_f64(zj + i);
                    vst1q_f64(yr + i, vfmaq_f64(vld1q_f64(yr + i), zv, vur));
                    vst1q_f64(yi + i, vfmaq_f64(vld1q_f64(yi + i), zv, vui));
                }
                for (; i < m; i++) {
                    yr[i] += zj[i] * ur;
                    yi[i] += zj[i] * ui;
                }
            }
            // Apply D_ph then Q_H = H_0 ... H_{m-3}
            for (uint32_t i = 0u; i < m; i++) {
                double xr = yr[i], xi = yi[i];
                yr[i] = xr * ph_r[i] - xi * ph_i[i];
                yi[i] = xr * ph_i[i] + xi * ph_r[i];
            }
            for (int k = (int)m - 3; k >= 0; k--) {
                double beta = betas[k];
                if (beta == 0.0) continue;
                double dr = 0.0, di = 0.0;
                for (uint32_t i = (uint32_t)k + 1u; i < m; i++) {
                    dr += vr[k][i] * yr[i] + vi[k][i] * yi[i];
                    di += vr[k][i] * yi[i] - vi[k][i] * yr[i];
                }
                dr *= beta; di *= beta;
                for (uint32_t i = (uint32_t)k + 1u; i < m; i++) {
                    yr[i] -= vr[k][i] * dr - vi[k][i] * di;
                    yi[i] -= vr[k][i] * di + vi[k][i] * dr;
                }
            }
            size_t base_idx = ((size_t)b * nt + ti) * m;
            float *po = w->psi_out + base_idx * 2u;
            float *io = w->intensity_out ? (w->intensity_out + base_idx) : NULL;
            for (uint32_t i = 0u; i < m; i++) {
                if (!isfinite(yr[i]) || !isfinite(yi[i])) {
                    fl |= XR_ST_NONFINITE;
                    continue;
                }
                po[2u * i] = (float)yr[i];
                po[2u * i + 1u] = (float)yi[i];
                double mag = safe_hypot2_d(yr[i], yi[i]);
                double inten = mag * mag;
                if (!isfinite(inten) || inten > (double)FLT_MAX) {
                    fl |= XR_ST_NONFINITE;
                    continue;
                }
                if (io != NULL) io[i] = (float)inten;
                tot += inten;
                if (inten > pk) pk = inten;
                ssq_add_d(&sc, &ss, inten);
            }
        }
    }

    w->part_fl[part] = fl;
    w->part_tot[part] = tot;
    w->part_sc[part] = sc;
    w->part_ss[part] = ss;
    w->part_pk[part] = pk;
}

BM_XRAY_HIDDEN bm_status bm_xray_cpu_bloch_range(
    const float *sg_in, const float *u_mat_in, const float *thick_in,
    float *psi_out, float *intensity_out, float *gamma_out,
    const bm_xray_bloch_params *p, uint32_t b0, uint32_t b1, double *tot_out,
    double *sc_out, double *ss_out, double *pk_out)
{
    const uint32_t m = p->n_beams;
    uint32_t st_fl = 0u;
    double ur_sym[BM_XRAY_BLOCH_MAX_BEAMS * BM_XRAY_BLOCH_MAX_BEAMS];
    double ui_sym[BM_XRAY_BLOCH_MAX_BEAMS * BM_XRAY_BLOCH_MAX_BEAMS];

    for (uint32_t i = 0u; i < m; i++) {
        for (uint32_t j = 0u; j < m; j++) {
            float r0 = u_mat_in[((size_t)i * m + j) * 2u];
            float i0 = u_mat_in[((size_t)i * m + j) * 2u + 1u];
            if (!isfinite(r0) || !isfinite(i0)) st_fl |= XR_ST_NONFINITE;
        }
    }
    for (uint32_t t = 0u; t < p->n_thick; t++) {
        if (!isfinite(thick_in[t])) st_fl |= XR_ST_NONFINITE;
        else if (thick_in[t] < 0.0f) st_fl |= XR_ST_RANGE;
    }
    if ((st_fl & XR_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    // Check Hermiticity of u_mat_in
    for (uint32_t i = 0u; i < m; i++) {
        double dr = (double)u_mat_in[((size_t)i * m + i) * 2u];
        double di = (double)u_mat_in[((size_t)i * m + i) * 2u + 1u];
        if (fabs(di) > 1e-4 * (1.0 + fabs(dr))) st_fl |= XR_ST_RANGE;
        ur_sym[(size_t)i * m + i] = dr;
        ui_sym[(size_t)i * m + i] = 0.0;
        for (uint32_t j = i + 1u; j < m; j++) {
            double r_ij = (double)u_mat_in[((size_t)i * m + j) * 2u];
            double i_ij = (double)u_mat_in[((size_t)i * m + j) * 2u + 1u];
            double r_ji = (double)u_mat_in[((size_t)j * m + i) * 2u];
            double i_ji = (double)u_mat_in[((size_t)j * m + i) * 2u + 1u];
            double scale = 1.0 + safe_hypot2_d(r_ij, i_ij);
            if (fabs(r_ij - r_ji) > 1e-4 * scale || fabs(i_ij + i_ji) > 1e-4 * scale) {
                st_fl |= XR_ST_RANGE;
            }
            double mr = 0.5 * (r_ij + r_ji);
            double mi = 0.5 * (i_ij - i_ji);
            ur_sym[(size_t)i * m + j] = mr;
            ui_sym[(size_t)i * m + j] = mi;
            ur_sym[(size_t)j * m + i] = mr;
            ui_sym[(size_t)j * m + i] = -mi;
        }
    }
    if (st_fl != 0u) {
        if (!scan_finite_f32(sg_in + (size_t)b0 * m, (size_t)(b1 - b0) * m)) {
            return BM_ERR_NONFINITE;
        }
        return flags_to_status(st_fl);
    }

    bloch_work w;
    memset(&w, 0, sizeof w);
    w.sg_in = sg_in;
    w.ur_sym = ur_sym;
    w.ui_sym = ui_sym;
    w.thick_in = thick_in;
    w.psi_out = psi_out;
    w.intensity_out = intensity_out;
    w.gamma_out = gamma_out;
    w.p = p;
    w.b0 = b0;
    w.b1 = b1;

    uint32_t nparts = resolve_threads(p->threads, b1 - b0, 2u);
    xr_pool_run(bloch_worker, &w, nparts);

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nparts; t++) {
        st_fl |= w.part_fl[t];
        tot += w.part_tot[t];
        if (w.part_pk[t] > pk) pk = w.part_pk[t];
        ssq_merge_d(&sc, &ss, w.part_sc[t], w.part_ss[t]);
    }
    if (st_fl != 0u) return flags_to_status(st_fl);
    if (tot_out != NULL) *tot_out = tot;
    if (sc_out != NULL) *sc_out = sc;
    if (ss_out != NULL) *ss_out = ss;
    if (pk_out != NULL) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_xray_bloch_f32(const float *sg_in, const float *u_mat_in,
                                const float *thick_in, float *psi_out,
                                float *intensity_out, float *gamma_out,
                                const bm_xray_bloch_params *params,
                                bm_xray_info *info)
{
    bm_status st = bm_xray_bloch_params_check(params);
    if (st != BM_OK) return st;
    if (sg_in == NULL || u_mat_in == NULL || thick_in == NULL ||
        psi_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n_tb = (size_t)params->n_tilts * params->n_thick * params->n_beams;
    const xr_ptr_range outs[3] = {
        {psi_out, n_tb * 2u * sizeof(float)},
        {intensity_out, intensity_out ? n_tb * sizeof(float) : 0u},
        {gamma_out, gamma_out ? (size_t)params->n_tilts * params->n_beams * sizeof(float) : 0u},
    };
    const xr_ptr_range ins[3] = {
        {sg_in, (size_t)params->n_tilts * params->n_beams * sizeof(float)},
        {u_mat_in, (size_t)params->n_beams * params->n_beams * 2u * sizeof(float)},
        {thick_in, (size_t)params->n_thick * sizeof(float)},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_xray_cpu_bloch_range(sg_in, u_mat_in, thick_in, psi_out,
                                 intensity_out, gamma_out, params, 0u,
                                 params->n_tilts, &tot, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_tilts;
        info->iters_used = params->n_beams;
        info->total_value = tot / (double)((size_t)params->n_tilts * params->n_thick);
        info->output_rms = sc * sqrt(ss / (double)n_tb);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Small-Angle X-Ray / Neutron Scattering (SAXS / SANS) Engine
// ---------------------------------------------------------------------------

// 16-point Gauss-Legendre nodes and weights on [0, 1]
static const double k_gl16_x[16] = {
    0.005299532504175034, 0.027712488463383712, 0.067184398806084126,
    0.122297795822498480, 0.191061877798678123, 0.270991611171386308,
    0.359198224610370543, 0.452493745081181279, 0.547506254918818721,
    0.640801775389629457, 0.729008388828613692, 0.808938122201321877,
    0.877702204177501520, 0.932815601193915874, 0.972287511536616288,
    0.994700467495824966};
static const double k_gl16_w[16] = {
    0.013576229705877047, 0.031126761969323946, 0.047579255841246392,
    0.062314485627766936, 0.074797994408288367, 0.084578259697501269,
    0.091301707522461791, 0.094725305227534250, 0.094725305227534250,
    0.091301707522461791, 0.084578259697501269, 0.074797994408288367,
    0.062314485627766936, 0.047579255841246392, 0.031126761969323946,
    0.013576229705877047};

// 8-point Gauss-Legendre nodes and weights on [0, 1]
static const double k_gl8_x[8] = {
    0.019855071751231884, 0.101666761293186630, 0.237233795041835507,
    0.408282678752175098, 0.591717321247824902, 0.762766204958164493,
    0.898333238706813370, 0.980144928248768116};
static const double k_gl8_w[8] = {
    0.050614268145188130, 0.111190517226687235, 0.156853322938943644,
    0.181341891689180991, 0.181341891689180991, 0.156853322938943644,
    0.111190517226687235, 0.050614268145188130};

static inline double saxs_sphere_f1(double x)
{
    if (x < 0.05) {
        double x2 = x * x;
        return 1.0 - x2 * (0.1 - x2 * ((1.0 / 280.0) - x2 * (1.0 / 15120.0)));
    }
    return 3.0 * (sin(x) - x * cos(x)) / (x * x * x);
}

static inline double saxs_sinc(double x)
{
    if (x < 1e-3) {
        double x2 = x * x;
        return 1.0 - x2 * ((1.0 / 6.0) - x2 * (1.0 / 120.0));
    }
    return sin(x) / x;
}

// Accurate 2 * J_1(x) / x for x >= 0 (Abramowitz & Stegun 9.4.4 / 9.4.6)
static inline double saxs_2j1_over_x(double x)
{
    if (x < 0.25) {
        double x2 = x * x;
        return 1.0 - x2 * (0.125 - x2 * ((1.0 / 192.0) - x2 * (1.0 / 9216.0)));
    }
    if (x <= 3.0) {
        double t = x / 3.0;
        double t2 = t * t;
        double j1_over_x = 0.5 + t2 * (-0.56249985 +
            t2 * (0.21093573 + t2 * (-0.03954289 +
            t2 * (0.00443319 + t2 * (-0.00031761 + t2 * 0.00001109)))));
        return 2.0 * j1_over_x;
    }
    double t = 3.0 / x;
    double f1 = 0.79788456 + t * (0.00000156 + t * (0.01659667 +
        t * (0.00017105 + t * (-0.00249511 + t * (0.00113653 - t * 0.00020033)))));
    double th1 = x - 2.35619449 + t * (0.12499612 + t * (0.00005650 +
        t * (-0.00637879 + t * (0.00074348 + t * (0.00079824 - t * 0.00029166)))));
    return 2.0 * f1 * cos(th1) / (x * sqrt(x));
}

// Exact Wertheim-Thiele Percus-Yevick hard-sphere structure factor S_PY(q)
static inline double saxs_percus_yevick(double q, double eta, double r_hs)
{
    if (eta <= 0.0) return 1.0;
    double d = 1.0 - eta;
    double d4 = d * d * d * d;
    double alpha = ((1.0 + 2.0 * eta) * (1.0 + 2.0 * eta)) / d4;
    double beta = (-6.0 * eta * (1.0 + 0.5 * eta) * (1.0 + 0.5 * eta)) / d4;
    double gamma = 0.5 * eta * alpha;
    double A = 2.0 * q * r_hs;
    double g_over_a;
    if (A < 0.25) {
        double a2 = A * A;
        double t1 = (1.0 / 3.0) + a2 * (-1.0 / 30.0 + a2 * (1.0 / 840.0 - a2 / 45360.0));
        double t2 = 0.25 + a2 * (-1.0 / 36.0 + a2 * (1.0 / 960.0 - a2 / 50400.0));
        double t3 = (1.0 / 6.0) + a2 * (-1.0 / 48.0 + a2 * (1.0 / 1200.0 - a2 / 60480.0));
        g_over_a = alpha * t1 + beta * t2 + gamma * t3;
    } else {
        double sA = sin(A), cA = cos(A);
        double a2 = A * A, a3 = a2 * A, a4 = a2 * a2, a6 = a4 * a2;
        double t1 = (sA - A * cA) / a3;
        double t2 = (2.0 * A * sA + (2.0 - a2) * cA - 2.0) / a4;
        double t3 = (-a4 * cA + 4.0 * ((3.0 * a2 - 6.0) * cA + (a3 - 6.0 * A) * sA + 6.0)) / a6;
        g_over_a = alpha * t1 + beta * t2 + gamma * t3;
    }
    return 1.0 / (1.0 + 24.0 * eta * g_over_a);
}

static uint32_t saxs_build_pd_nodes(bm_xray_saxs_pd pd_dist, uint32_t pd_pts,
                                    double r_bar, double sigma,
                                    double r_nodes[BM_XRAY_SAXS_MAX_PD_PTS],
                                    double w_nodes[BM_XRAY_SAXS_MAX_PD_PTS])
{
    if (pd_dist == BM_XRAY_SAXS_PD_NONE || sigma <= 0.0) {
        r_nodes[0] = r_bar;
        w_nodes[0] = 1.0;
        return 1u;
    }
    uint32_t n = pd_pts == 0u ? 15u : pd_pts;
    if (n == 1u) {
        r_nodes[0] = r_bar;
        w_nodes[0] = 1.0;
        return 1u;
    }
    double wsum = 0.0;
    if (pd_dist == BM_XRAY_SAXS_PD_SCHULTZ) {
        double z = 1.0 / (sigma * sigma) - 1.0;
        double r_lo = r_bar * (1.0 - 4.0 * sigma);
        if (r_lo < 1e-3 * r_bar) r_lo = 1e-3 * r_bar;
        double r_hi = r_bar * (1.0 + 5.0 * sigma);
        double log_peak = z * log(z > 0.0 ? z / (z + 1.0) : 1e-6) - (z > 0.0 ? z : 0.0);
        for (uint32_t k = 0u; k < n; k++) {
            double u = ((double)k + 0.5) / (double)n;
            double rk = r_lo + u * (r_hi - r_lo);
            double x = rk / r_bar;
            double lw = z * log(x) - (z + 1.0) * x - log_peak;
            double wk = exp(lw);
            r_nodes[k] = rk;
            w_nodes[k] = wk;
            wsum += wk;
        }
    } else {
        double sig_ln = sqrt(log(1.0 + sigma * sigma));
        double mu_ln = log(r_bar) - 0.5 * sig_ln * sig_ln;
        for (uint32_t k = 0u; k < n; k++) {
            double t = -4.0 + 8.0 * (((double)k + 0.5) / (double)n);
            double rk = exp(mu_ln + sig_ln * t);
            double wk = exp(-0.5 * t * t);
            r_nodes[k] = rk;
            w_nodes[k] = wk;
            wsum += wk;
        }
    }
    if (wsum > 0.0) {
        for (uint32_t k = 0u; k < n; k++) w_nodes[k] /= wsum;
    } else {
        r_nodes[0] = r_bar; w_nodes[0] = 1.0; return 1u;
    }
    return n;
}

typedef struct saxs_work {
    const float *q_in;
    const float *models_in;
    const float *i_exp_in;
    const float *sigma_exp_in;
    float *iq_out;
    float *metrics_out;
    const bm_xray_saxs_params *p;
    uint32_t m0, m1;
    uint32_t part_fl[BM_XRAY_MAX_THREADS];
    double part_tot[BM_XRAY_MAX_THREADS];
    double part_chi2[BM_XRAY_MAX_THREADS];
    double part_sc[BM_XRAY_MAX_THREADS];
    double part_ss[BM_XRAY_MAX_THREADS];
    double part_pk[BM_XRAY_MAX_THREADS];
} saxs_work;

static void saxs_worker(void *raw, uint32_t part, uint32_t nparts)
{
    saxs_work *w = (saxs_work *)raw;
    const bm_xray_saxs_params *p = w->p;
    const uint32_t span = w->m1 - w->m0;
    const uint32_t chunk = (span + nparts - 1u) / nparts;
    const uint32_t ma = w->m0 + part * chunk;
    uint32_t mb = ma + chunk;
    if (mb > w->m1) mb = w->m1;
    if (ma >= mb) return;

    const uint32_t n_q = p->n_q;
    const bm_xray_saxs_shape shape = p->shape;
    const int has_exp = (w->i_exp_in != NULL && w->sigma_exp_in != NULL);
    const double four_pi_3 = (4.0 / 3.0) * XR_PI;

    uint32_t fl = 0u;
    double tot = 0.0, chi2_sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t mi = ma; mi < mb; mi++) {
        const float *md = w->models_in + (size_t)mi * BM_XRAY_SAXS_MODEL_STRIDE;
        uint32_t m_fl = 0u;
        for (int k = 0; k < 10; k++) {
            if (!isfinite(md[k])) m_fl |= XR_ST_NONFINITE;
        }
        if ((m_fl & XR_ST_NONFINITE) != 0u) { fl |= XR_ST_NONFINITE; continue; }

        float phi = md[0], drho = md[1], r1 = md[2], r2 = md[3], r3 = md[4];
        float sld_s = md[5], pd_sig = md[6], eta_hs = md[7], r_hs = md[8], i_bg = md[9];

        if (phi < 0.0f || !check_pos_f32(r1) || pd_sig < 0.0f || pd_sig > 0.8f ||
            eta_hs < 0.0f || eta_hs > 0.68f || (eta_hs > 0.0f && !check_pos_f32(r_hs))) {
            m_fl |= XR_ST_RANGE;
        }
        if (shape == BM_XRAY_SAXS_CORE_SHELL && r2 < 0.0f) m_fl |= XR_ST_RANGE;
        if (shape == BM_XRAY_SAXS_CYLINDER &&
            (!check_pos_f32(r2) || !check_prod_pos_f32(r1, r2))) {
            m_fl |= XR_ST_RANGE;
        }
        if (shape == BM_XRAY_SAXS_ELLIPSOID &&
            (!check_pos_f32(r2) || !check_pos_f32(r3) ||
             !check_prod_pos_f32(r1, r2) || !check_prod_pos_f32(r2, r3))) {
            m_fl |= XR_ST_RANGE;
        }
        if (m_fl != 0u) { fl |= m_fl; continue; }

        double r_nodes[BM_XRAY_SAXS_MAX_PD_PTS], w_nodes[BM_XRAY_SAXS_MAX_PD_PTS];
        uint32_t npd = saxs_build_pd_nodes(p->pd_dist, p->pd_pts, (double)r1,
                                           (double)pd_sig, r_nodes, w_nodes);

        double vol_mean = 0.0;
        double vol_k[BM_XRAY_SAXS_MAX_PD_PTS], vc_k[BM_XRAY_SAXS_MAX_PD_PTS];
        for (uint32_t k = 0u; k < npd; k++) {
            double rk = r_nodes[k];
            vc_k[k] = 0.0;
            if (shape == BM_XRAY_SAXS_SPHERE) {
                vol_k[k] = four_pi_3 * rk * rk * rk;
            } else if (shape == BM_XRAY_SAXS_CORE_SHELL) {
                double rs = rk + (double)r2;
                vc_k[k] = four_pi_3 * rk * rk * rk;
                vol_k[k] = four_pi_3 * rs * rs * rs;
            } else if (shape == BM_XRAY_SAXS_CYLINDER) {
                vol_k[k] = XR_PI * rk * rk * (double)r2;
            } else {
                vol_k[k] = four_pi_3 * rk * (double)r2 * (double)r3;
            }
            vol_mean += w_nodes[k] * vol_k[k];
        }
        if (!isfinite(vol_mean) || !(vol_mean >= (double)FLT_MIN) ||
            vol_mean > (double)FLT_MAX) {
            fl |= XR_ST_RANGE;
            continue;
        }

        // Exact Guinier R_g for the mean particle (overflow-free rescaled form)
        double rg = 0.0;
        if (shape == BM_XRAY_SAXS_SPHERE) {
            rg = sqrt(0.6) * (double)r1;
        } else if (shape == BM_XRAY_SAXS_CORE_SHELL) {
            double rc = (double)r1, rs = rc + (double)r2;
            double dc = (double)drho - (double)sld_s, ds = (double)sld_s;
            double qr = rs > 0.0 ? (rc / rs) : 0.0;
            double q3 = qr * qr * qr, q5 = q3 * qr * qr;
            double num = dc * q5 + ds;
            double den = dc * q3 + ds;
            double rg2 = fabs(den) > 1e-30 ? (0.6 * rs * rs * (num / den)) : 0.0;
            rg = rg2 > 0.0 ? sqrt(rg2) : 0.0;
        } else if (shape == BM_XRAY_SAXS_CYLINDER) {
            rg = sqrt(0.5 * (double)r1 * r1 + ((double)r2 * r2) / 12.0);
        } else {
            rg = sqrt(((double)r1 * r1 + (double)r2 * r2 + (double)r3 * r3) * 0.2);
        }

        float *dst = w->iq_out + (size_t)mi * n_q;
        double chi2 = 0.0;

        // Fast NEON path for Sphere & Core-Shell across 4 Q-bins simultaneously
        if (shape == BM_XRAY_SAXS_SPHERE || shape == BM_XRAY_SAXS_CORE_SHELL) {
            float wk_sc[BM_XRAY_SAXS_MAX_PD_PTS];
            float rk_f[BM_XRAY_SAXS_MAX_PD_PTS], rs_f[BM_XRAY_SAXS_MAX_PD_PTS];
            float ac_f[BM_XRAY_SAXS_MAX_PD_PTS], as_f[BM_XRAY_SAXS_MAX_PD_PTS];
            for (uint32_t k = 0u; k < npd; k++) {
                rk_f[k] = (float)r_nodes[k];
                double vr = vol_k[k] / vol_mean;
                wk_sc[k] = (float)(w_nodes[k] * vr * vr);
                if (shape == BM_XRAY_SAXS_CORE_SHELL) {
                    rs_f[k] = (float)(r_nodes[k] + (double)r2);
                    ac_f[k] = (float)(((double)drho - (double)sld_s) * (vc_k[k] / vol_mean));
                    as_f[k] = (float)((double)sld_s * vr);
                } else {
                    rs_f[k] = 0.0f;
                    ac_f[k] = 0.0f;
                    as_f[k] = 0.0f;
                }
            }
            const double pre_sp = (double)phi * (double)drho * (double)drho * vol_mean;
            const double pre_cs = (double)phi * vol_mean;

            uint32_t qi = 0u;
            for (; qi + 4u <= n_q; qi += 4u) {
                float32x4_t vq = vld1q_f32(w->q_in + qi);
                float32x4_t vsum = vdupq_n_f32(0.0f);
                for (uint32_t k = 0u; k < npd; k++) {
                    float32x4_t x = vmulq_f32(vq, vdupq_n_f32(rk_f[k]));
                    float32x4_t sx, cx;
                    xr_vsincos_rad_f32(x, &sx, &cx);
                    uint32x4_t sm = vcltq_f32(x, vdupq_n_f32(0.5f));
                    float32x4_t x2 = vmulq_f32(x, x);
                    float32x4_t tay = vfmsq_f32(vdupq_n_f32(1.0f), x2,
                        vfmsq_f32(vdupq_n_f32(0.1f), x2,
                        vfmsq_f32(vdupq_n_f32(1.0f / 280.0f), x2,
                        vfmsq_f32(vdupq_n_f32(1.0f / 15120.0f), x2,
                                  vdupq_n_f32(1.0f / 1330560.0f)))));
                    float32x4_t safe_x3 = vbslq_f32(sm, vdupq_n_f32(1.0f), vmulq_f32(x2, x));
                    float32x4_t f1 = vbslq_f32(sm, tay,
                        vdivq_f32(vmulq_f32(vdupq_n_f32(3.0f), vfmsq_f32(sx, x, cx)), safe_x3));
                    if (shape == BM_XRAY_SAXS_SPHERE) {
                        vsum = vfmaq_f32(vsum, vdupq_n_f32(wk_sc[k]), vmulq_f32(f1, f1));
                    } else {
                        float32x4_t xs = vmulq_f32(vq, vdupq_n_f32(rs_f[k]));
                        float32x4_t sxs, cxs;
                        xr_vsincos_rad_f32(xs, &sxs, &cxs);
                        uint32x4_t sms = vcltq_f32(xs, vdupq_n_f32(0.5f));
                        float32x4_t xs2 = vmulq_f32(xs, xs);
                        float32x4_t tays = vfmsq_f32(vdupq_n_f32(1.0f), xs2,
                            vfmsq_f32(vdupq_n_f32(0.1f), xs2,
                            vfmsq_f32(vdupq_n_f32(1.0f / 280.0f), xs2,
                            vfmsq_f32(vdupq_n_f32(1.0f / 15120.0f), xs2,
                                      vdupq_n_f32(1.0f / 1330560.0f)))));
                        float32x4_t safe_xs3 = vbslq_f32(sms, vdupq_n_f32(1.0f), vmulq_f32(xs2, xs));
                        float32x4_t f1s = vbslq_f32(sms, tays,
                            vdivq_f32(vmulq_f32(vdupq_n_f32(3.0f), vfmsq_f32(sxs, xs, cxs)), safe_xs3));
                        float32x4_t amp = vfmaq_f32(vmulq_f32(vdupq_n_f32(ac_f[k]), f1),
                                                    vdupq_n_f32(as_f[k]), f1s);
                        vsum = vfmaq_f32(vsum, vdupq_n_f32((float)w_nodes[k]), vmulq_f32(amp, amp));
                    }
                }
                float sv[4];
                vst1q_f32(sv, vsum);
                for (int b = 0; b < 4; b++) {
                    uint32_t idx = qi + (uint32_t)b;
                    double spy = saxs_percus_yevick((double)w->q_in[idx], (double)eta_hs, (double)r_hs);
                    double iq = (shape == BM_XRAY_SAXS_SPHERE ? pre_sp : pre_cs) * (double)sv[b] * spy + (double)i_bg;
                    if (!isfinite(iq) || fabs(iq) > (double)FLT_MAX) {
                        fl |= XR_ST_NONFINITE;
                        continue;
                    }
                    dst[idx] = (float)iq;
                    tot += iq;
                    if (fabs(iq) > pk) pk = fabs(iq);
                    ssq_add_d(&sc, &ss, iq);
                    if (has_exp) {
                        double res = (iq - (double)w->i_exp_in[idx]) / (double)w->sigma_exp_in[idx];
                        chi2 += res * res;
                    }
                }
            }
            for (; qi < n_q; qi++) {
                double q = (double)w->q_in[qi];
                double acc = 0.0;
                for (uint32_t k = 0u; k < npd; k++) {
                    double f1 = saxs_sphere_f1(q * r_nodes[k]);
                    double vr = vol_k[k] / vol_mean;
                    if (shape == BM_XRAY_SAXS_SPHERE) {
                        acc += w_nodes[k] * vr * vr * f1 * f1;
                    } else {
                        double f1s = saxs_sphere_f1(q * (r_nodes[k] + (double)r2));
                        double amp = ((double)drho - (double)sld_s) * (vc_k[k] / vol_mean) * f1 +
                                     (double)sld_s * vr * f1s;
                        acc += w_nodes[k] * amp * amp;
                    }
                }
                double spy = saxs_percus_yevick(q, (double)eta_hs, (double)r_hs);
                double iq = (shape == BM_XRAY_SAXS_SPHERE ? pre_sp : pre_cs) * acc * spy + (double)i_bg;
                if (!isfinite(iq) || fabs(iq) > (double)FLT_MAX) {
                    fl |= XR_ST_NONFINITE;
                    continue;
                }
                dst[qi] = (float)iq;
                tot += iq;
                if (fabs(iq) > pk) pk = fabs(iq);
                ssq_add_d(&sc, &ss, iq);
                if (has_exp) {
                    double res = (iq - (double)w->i_exp_in[qi]) / (double)w->sigma_exp_in[qi];
                    chi2 += res * res;
                }
            }
        } else {
            // Cylinder (16-pt GL) & Triaxial Ellipsoid (8x8 GL)
            const double pre = ((double)phi * (double)drho * (double)drho) / vol_mean;
            for (uint32_t qi = 0u; qi < n_q; qi++) {
                double q = (double)w->q_in[qi];
                double acc = 0.0;
                for (uint32_t k = 0u; k < npd; k++) {
                    double rk = r_nodes[k];
                    double pq = 0.0;
                    if (shape == BM_XRAY_SAXS_CYLINDER) {
                        double qR = q * rk, qLh = 0.5 * q * (double)r2;
                        for (int g = 0; g < 16; g++) {
                            double u = k_gl16_x[g];
                            double s_al = sqrt(1.0 - u * u);
                            double a = saxs_2j1_over_x(qR * s_al) * saxs_sinc(qLh * u);
                            pq += k_gl16_w[g] * a * a;
                        }
                    } else {
                        double ra2 = rk * rk, rb2 = (double)r2 * r2, rc2 = (double)r3 * r3;
                        for (int iu = 0; iu < 8; iu++) {
                            double u = k_gl8_x[iu], wu = k_gl8_w[iu];
                            double u2 = u * u, s2 = 1.0 - u2;
                            for (int ip = 0; ip < 8; ip++) {
                                double ang = 0.5 * XR_PI * k_gl8_x[ip];
                                double cp = cos(ang), sp = sin(ang);
                                double reff = sqrt((ra2 * cp * cp + rb2 * sp * sp) * s2 + rc2 * u2);
                                double f1 = saxs_sphere_f1(q * reff);
                                pq += wu * k_gl8_w[ip] * f1 * f1;
                            }
                        }
                    }
                    acc += w_nodes[k] * vol_k[k] * vol_k[k] * pq;
                }
                double spy = saxs_percus_yevick(q, (double)eta_hs, (double)r_hs);
                double iq = pre * acc * spy + (double)i_bg;
                if (!isfinite(iq) || fabs(iq) > (double)FLT_MAX) {
                    fl |= XR_ST_NONFINITE;
                    continue;
                }
                dst[qi] = (float)iq;
                tot += iq;
                if (fabs(iq) > pk) pk = fabs(iq);
                ssq_add_d(&sc, &ss, iq);
                if (has_exp) {
                    double res = (iq - (double)w->i_exp_in[qi]) / (double)w->sigma_exp_in[qi];
                    chi2 += res * res;
                }
            }
        }

        double chi2_red = has_exp ? (chi2 / (double)n_q) : 0.0;
        double spy0 = saxs_percus_yevick(0.0, (double)eta_hs, (double)r_hs);
        if (!isfinite(rg) || fabs(rg) > (double)FLT_MAX ||
            !isfinite(spy0) || fabs(spy0) > (double)FLT_MAX ||
            !isfinite(chi2_red) || fabs(chi2_red) > (double)FLT_MAX) {
            fl |= XR_ST_NONFINITE;
        }
        if (w->metrics_out != NULL) {
            float *mo = w->metrics_out + (size_t)mi * BM_XRAY_SAXS_METRICS_STRIDE;
            mo[0] = (float)rg;
            mo[1] = (float)vol_mean;
            mo[2] = (float)spy0;
            mo[3] = (float)chi2_red;
        }
        chi2_sum += chi2_red;
    }

    w->part_fl[part] = fl;
    w->part_tot[part] = tot;
    w->part_chi2[part] = chi2_sum;
    w->part_sc[part] = sc;
    w->part_ss[part] = ss;
    w->part_pk[part] = pk;
}

BM_XRAY_HIDDEN bm_status bm_xray_cpu_saxs_range(
    const float *q_in, const float *models_in, const float *i_exp_in,
    const float *sigma_exp_in, float *iq_out, float *metrics_out,
    const bm_xray_saxs_params *p, uint32_t m0, uint32_t m1, double *tot_out,
    double *chi2_out, double *sc_out, double *ss_out, double *pk_out)
{
    uint32_t st_fl = 0u;
    for (uint32_t i = 0u; i < p->n_q; i++) {
        if (!isfinite(q_in[i])) st_fl |= XR_ST_NONFINITE;
        else if (q_in[i] < 0.0f) st_fl |= XR_ST_RANGE;
        if (i_exp_in != NULL) {
            if (!isfinite(i_exp_in[i])) st_fl |= XR_ST_NONFINITE;
            if (!isfinite(sigma_exp_in[i])) st_fl |= XR_ST_NONFINITE;
            else if (!check_pos_f32(sigma_exp_in[i])) st_fl |= XR_ST_RANGE;
        }
    }
    if ((st_fl & XR_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if (st_fl != 0u) {
        if (!scan_finite_f32(models_in + (size_t)m0 * BM_XRAY_SAXS_MODEL_STRIDE,
                             (size_t)(m1 - m0) * BM_XRAY_SAXS_MODEL_STRIDE)) {
            return BM_ERR_NONFINITE;
        }
        return flags_to_status(st_fl);
    }

    saxs_work w;
    memset(&w, 0, sizeof w);
    w.q_in = q_in;
    w.models_in = models_in;
    w.i_exp_in = i_exp_in;
    w.sigma_exp_in = sigma_exp_in;
    w.iq_out = iq_out;
    w.metrics_out = metrics_out;
    w.p = p;
    w.m0 = m0;
    w.m1 = m1;

    uint32_t nparts = resolve_threads(p->threads, m1 - m0, 4u);
    xr_pool_run(saxs_worker, &w, nparts);

    double tot = 0.0, chi2_sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t t = 0u; t < nparts; t++) {
        st_fl |= w.part_fl[t];
        tot += w.part_tot[t];
        chi2_sum += w.part_chi2[t];
        if (w.part_pk[t] > pk) pk = w.part_pk[t];
        ssq_merge_d(&sc, &ss, w.part_sc[t], w.part_ss[t]);
    }
    if (st_fl != 0u) return flags_to_status(st_fl);
    if (tot_out != NULL) *tot_out = tot;
    if (chi2_out != NULL) *chi2_out = chi2_sum;
    if (sc_out != NULL) *sc_out = sc;
    if (ss_out != NULL) *ss_out = ss;
    if (pk_out != NULL) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_xray_saxs_f32(const float *q_in, const float *models_in,
                               const float *i_exp_in, const float *sigma_exp_in,
                               float *iq_out, float *metrics_out,
                               const bm_xray_saxs_params *params,
                               bm_xray_info *info)
{
    bm_status st = bm_xray_saxs_params_check(params);
    if (st != BM_OK) return st;
    if (q_in == NULL || models_in == NULL || iq_out == NULL) return BM_ERR_ARG;
    if ((i_exp_in != NULL) != (sigma_exp_in != NULL)) return BM_ERR_ARG;

    const size_t iq_bytes = (size_t)params->n_models * params->n_q * sizeof(float);
    const xr_ptr_range outs[2] = {
        {iq_out, iq_bytes},
        {metrics_out, metrics_out ? (size_t)params->n_models * BM_XRAY_SAXS_METRICS_STRIDE * sizeof(float) : 0u},
    };
    const xr_ptr_range ins[4] = {
        {q_in, (size_t)params->n_q * sizeof(float)},
        {models_in, (size_t)params->n_models * BM_XRAY_SAXS_MODEL_STRIDE * sizeof(float)},
        {i_exp_in, i_exp_in ? (size_t)params->n_q * sizeof(float) : 0u},
        {sigma_exp_in, sigma_exp_in ? (size_t)params->n_q * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;

    double tot = 0.0, chi2_sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_xray_cpu_saxs_range(q_in, models_in, i_exp_in, sigma_exp_in, iq_out,
                                metrics_out, params, 0u, params->n_models, &tot,
                                &chi2_sum, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_models;
        info->iters_used = params->n_q;
        info->total_value = tot / (double)((size_t)params->n_models * params->n_q);
        info->aux_value = chi2_sum / (double)params->n_models;
        info->output_rms = sc * sqrt(ss / (double)((size_t)params->n_models * params->n_q));
        info->output_peak = pk;
    }
    return BM_OK;
}
