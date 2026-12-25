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
#include <baremetal/ultrasound.h>

#include "sme_pool.h"

// Every float expression here has a twin in the Metal source of
// src/gpu_ultrasound.m with the same operands in the same order, and fused
// multiply-add is off on both sides, so a pixel computed on either processor
// gets the same bits. Sums over pixels or fields (output statistics, field
// energy) accumulate in double here and in float on the GPU.

#define US_HIDDEN __attribute__((visibility("hidden")))
#define US_ST_NONFINITE 1u
#define US_ST_RANGE 2u
#define US_ST_MEMORY 4u
#define US_MAX_BUFFER_BYTES ((uint64_t)UINT32_MAX)
#define US_TWO_PI 6.28318530717958647692
#define US_INV_TWO_PI_F 0.159154943091895335769f

typedef struct us_cpu_stats {
    double tot;
    double aux;
    double sc;
    double ss;
    double pk;
    uint32_t aux_count;
    uint32_t pad;
} us_cpu_stats;

// ---------------------------------------------------------------------------
// Threads
// ---------------------------------------------------------------------------

static pthread_once_t g_us_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_us_pcores = 1u;

static void detect_us_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_ULTRASOUND_MAX_THREADS) cores = BM_ULTRASOUND_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_us_pcores = cores;
}

US_HIDDEN uint32_t bm_ultrasound_pcores(void)
{
    pthread_once(&g_us_pcores_once, detect_us_pcores);
    return g_us_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t items)
{
    uint32_t n = requested == 0u ? bm_ultrasound_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (n > items) n = items;
    return n < 1u ? 1u : n;
}

static inline void chunk_of(uint32_t r0, uint32_t r1, uint32_t parts,
                            uint32_t idx, uint32_t *a, uint32_t *b)
{
    uint64_t n = (uint64_t)(r1 - r0);
    *a = r0 + (uint32_t)(n * idx / parts);
    *b = r0 + (uint32_t)(n * (idx + 1u) / parts);
}

// ---------------------------------------------------------------------------
// Shared numerics (mirrored in the Metal source)
// ---------------------------------------------------------------------------

static inline int f32_pos_ok(float x)
{
    return isfinite(x) && x >= FLT_MIN;
}

static inline int f32_nonneg_ok(float x)
{
    return isfinite(x) && (x == 0.0f || x >= FLT_MIN);
}

static inline int is_pow2(uint32_t v)
{
    return v != 0u && (v & (v - 1u)) == 0u;
}

// sin and cos of 2 pi cyc. cyc is first reduced to [-1/2, 1/2] cycles by
// removing the nearest integer, exact for every finite float, so large
// arguments lose nothing; a quarter-cycle reduction then leaves |x| <= pi / 4
// for odd and even Taylor polynomials through x^9 and x^10. NaN and infinite
// inputs give NaN.
static inline void us_sincos_cyc(float cyc, float *s_out, float *c_out)
{
    float red = cyc - rintf(cyc);
    float q = rintf(red * 4.0f);
    float r = red - q * 0.25f;
    float x = r * 6.28318530717958647692f;
    float x2 = x * x;
    float sp = -2.50521083854417187751e-8f;
    sp = sp * x2 + 2.75573192239858906526e-6f;
    sp = sp * x2 - 1.98412698412698412698e-4f;
    sp = sp * x2 + 8.33333333333333333333e-3f;
    sp = sp * x2 - 1.66666666666666666667e-1f;
    float sn = x + (x * x2) * sp;
    float cp = -2.75573192239858906526e-7f;
    cp = cp * x2 + 2.48015873015873015873e-5f;
    cp = cp * x2 - 1.38888888888888888889e-3f;
    cp = cp * x2 + 4.16666666666666666667e-2f;
    cp = cp * x2 - 0.5f;
    float cs = 1.0f + x2 * cp;
    int qi = isfinite(q) ? ((int)q & 3) : 0;
    float so = sn, co = cs;
    if (qi == 1) {
        so = cs;
        co = -sn;
    } else if (qi == 2) {
        so = -sn;
        co = -cs;
    } else if (qi == 3) {
        so = -cs;
        co = sn;
    }
    *s_out = so;
    *c_out = co;
}

static inline float us_cabs(float re, float im)
{
    float ar = fabsf(re), ai = fabsf(im);
    float m = ar > ai ? ar : ai;
    if (!isfinite(re) || !isfinite(im)) return INFINITY;
    if (m == 0.0f) return 0.0f;
    float a = ar / m, b = ai / m;
    return m * sqrtf(a * a + b * b);
}

static inline void us_neumaier(float *s, float *c, float v)
{
    float t = *s + v;
    if (fabsf(*s) >= fabsf(v)) {
        *c = *c + ((*s - t) + v);
    } else {
        *c = *c + ((v - t) + *s);
    }
    *s = t;
}

static inline void ssq_add(double *sc, double *ss, double v)
{
    double av = fabs(v);
    if (av == 0.0) return;
    if (*sc == 0.0) {
        *sc = av;
        *ss = 1.0;
    } else if (av <= *sc) {
        double r = av / *sc;
        *ss += r * r;
    } else {
        double r = *sc / av;
        *ss = 1.0 + (*ss) * (r * r);
        *sc = av;
    }
}

static inline void ssq_merge(double *sc, double *ss, double bsc, double bss)
{
    if (bsc == 0.0) return;
    if (*sc == 0.0) {
        *sc = bsc;
        *ss = bss;
    } else if (bsc <= *sc) {
        double r = bsc / *sc;
        *ss += bss * (r * r);
    } else {
        double r = *sc / bsc;
        *ss = bss + (*ss) * (r * r);
        *sc = bsc;
    }
}

static inline double ssq_rms(double sc, double ss, size_t n)
{
    if (n == 0u || sc == 0.0 || !isfinite(sc) || !isfinite(ss)) return 0.0;
    return sc * sqrt(ss / (double)n);
}

static inline void stats_real(us_cpu_stats *s, float v)
{
    float a = fabsf(v);
    s->tot += (double)a;
    ssq_add(&s->sc, &s->ss, (double)v);
    if ((double)a > s->pk) s->pk = (double)a;
}

static inline void stats_cplx(us_cpu_stats *s, float re, float im)
{
    float a = us_cabs(re, im);
    s->tot += (double)a;
    ssq_add(&s->sc, &s->ss, (double)re);
    ssq_add(&s->sc, &s->ss, (double)im);
    if ((double)a > s->pk) s->pk = (double)a;
}

static void stats_merge(us_cpu_stats *dst, const us_cpu_stats *src)
{
    dst->tot += src->tot;
    if (src->aux > dst->aux) dst->aux = src->aux;
    ssq_merge(&dst->sc, &dst->ss, src->sc, src->ss);
    if (src->pk > dst->pk) dst->pk = src->pk;
    dst->aux_count += src->aux_count;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & US_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & US_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & US_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

typedef struct us_ptr_range {
    const void *ptr;
    size_t len;
} us_ptr_range;

static inline int ptr_overlap(us_ptr_range a, us_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t pa = (uintptr_t)a.ptr, pb = (uintptr_t)b.ptr;
    if (pa < pb) return (pb - pa) < a.len;
    return (pa - pb) < b.len;
}

static int any_overlap(const us_ptr_range *outs, size_t n_outs,
                       const us_ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline int aligned4(const void *p)
{
    return ((uintptr_t)p & 3u) == 0u;
}

static void fill_info(bm_ultrasound_info *info, const us_cpu_stats *s,
                      uint32_t items, uint32_t steps, size_t n_values)
{
    if (info == NULL) return;
    memset(info, 0, sizeof *info);
    info->cpu_items = items;
    info->steps = steps;
    info->aux_count = s->aux_count;
    info->total_value = s->tot;
    info->aux_value = s->aux;
    info->output_rms = ssq_rms(s->sc, s->ss, n_values);
    info->output_peak = s->pk;
}

// Window weight at normalized aperture position u in [-1, 1].
static inline float us_apod_weight(uint32_t apod, float u, float alpha)
{
    if (apod == BM_ULTRASOUND_APOD_HANN) {
        float sn = 0.0f, cs = 0.0f;
        us_sincos_cyc(0.5f * u, &sn, &cs);
        return 0.5f + 0.5f * cs;
    }
    if (apod == BM_ULTRASOUND_APOD_TUKEY) {
        float au = fabsf(u);
        float flat = 1.0f - alpha;
        if (au <= flat || alpha == 0.0f) return 1.0f;
        float sn = 0.0f, cs = 0.0f;
        us_sincos_cyc(0.5f * ((au - flat) / alpha), &sn, &cs);
        return 0.5f + 0.5f * cs;
    }
    return 1.0f;
}

// Interpolated complex sample at fractional index s of one channel. Returns 0
// when the stencil leaves the record.
static inline int us_sample_iq(const float *ch, uint32_t n_samp,
                               uint32_t interp, float s, float *vr, float *vi)
{
    if (interp == BM_ULTRASOUND_INTERP_CUBIC) {
        if (!(s >= 1.0f) || !(s < (float)(n_samp - 2u))) return 0;
        float fl = floorf(s);
        uint32_t i0 = (uint32_t)fl;
        float f = s - fl;
        float wm = ((-0.5f * f + 1.0f) * f - 0.5f) * f;
        float w0 = (1.5f * f - 2.5f) * (f * f) + 1.0f;
        float w1 = ((-1.5f * f + 2.0f) * f + 0.5f) * f;
        float w2 = (0.5f * f - 0.5f) * (f * f);
        const float *q = ch + 2u * (i0 - 1u);
        *vr = ((wm * q[0] + w0 * q[2]) + w1 * q[4]) + w2 * q[6];
        *vi = ((wm * q[1] + w0 * q[3]) + w1 * q[5]) + w2 * q[7];
        return 1;
    }
    if (!(s >= 0.0f) || !(s < (float)(n_samp - 1u))) return 0;
    float fl = floorf(s);
    uint32_t i0 = (uint32_t)fl;
    float f = s - fl;
    const float *q = ch + 2u * i0;
    *vr = q[0] + f * (q[2] - q[0]);
    *vi = q[1] + f * (q[3] - q[1]);
    return 1;
}

static inline float us_db_clamp(float mag, float ref, float dr, float scale)
{
    if (!(mag > 0.0f)) return -dr;
    float db = scale * log10f(mag / ref);
    if (db < -dr) db = -dr;
    return db;
}

// ---------------------------------------------------------------------------
// Parameter defaults and checks (ARG, then NONFINITE, then RANGE)
// ---------------------------------------------------------------------------

bm_ultrasound_das_params bm_ultrasound_das_params_default(
    uint32_t n_frames, uint32_t n_elem, uint32_t n_samp, uint32_t nz,
    uint32_t nx)
{
    bm_ultrasound_das_params p;
    memset(&p, 0, sizeof p);
    p.n_frames = n_frames;
    p.n_elem = n_elem;
    p.n_samp = n_samp;
    p.nz = nz;
    p.nx = nx;
    p.c = 1540.0f;
    p.fs = 20.0e6f;
    p.t0 = 0.0f;
    p.f_demod = 5.0e6f;
    p.z0 = 5.0e-3f;
    p.dz = 1.0e-4f;
    p.x0 = -6.4e-3f;
    p.dx = 1.0e-4f;
    p.f_number = 1.5f;
    p.tukey_alpha = 0.5f;
    p.ref_level = 1.0f;
    p.dyn_range_db = 60.0f;
    p.apod = BM_ULTRASOUND_APOD_HANN;
    p.interp = BM_ULTRASOUND_INTERP_LINEAR;
    return p;
}

bm_ultrasound_cpwc_params bm_ultrasound_cpwc_params_default(
    uint32_t n_frames, uint32_t n_angles, uint32_t n_elem, uint32_t n_samp,
    uint32_t nz, uint32_t nx)
{
    bm_ultrasound_cpwc_params p;
    memset(&p, 0, sizeof p);
    p.n_frames = n_frames;
    p.n_angles = n_angles;
    p.n_elem = n_elem;
    p.n_samp = n_samp;
    p.nz = nz;
    p.nx = nx;
    p.c = 1540.0f;
    p.fs = 20.0e6f;
    p.f_demod = 5.0e6f;
    p.z0 = 5.0e-3f;
    p.dz = 1.0e-4f;
    p.x0 = -6.4e-3f;
    p.dx = 1.0e-4f;
    p.f_number = 1.5f;
    p.tukey_alpha = 0.5f;
    p.mvdr_loading = 0.01f;
    p.mvdr_sub = 8u;
    p.beamformer = BM_ULTRASOUND_BF_DAS;
    p.apod = BM_ULTRASOUND_APOD_HANN;
    p.interp = BM_ULTRASOUND_INTERP_LINEAR;
    return p;
}

bm_ultrasound_stolt_params bm_ultrasound_stolt_params_default(uint32_t n_frames,
                                                              uint32_t nt,
                                                              uint32_t nx)
{
    bm_ultrasound_stolt_params p;
    memset(&p, 0, sizeof p);
    p.n_frames = n_frames;
    p.nt = nt;
    p.nx = nx;
    p.c = 1540.0f;
    p.fs = 20.0e6f;
    p.dx = 3.0e-4f;
    p.interp = BM_ULTRASOUND_INTERP_LINEAR;
    return p;
}

bm_ultrasound_westervelt_params bm_ultrasound_westervelt_params_default(
    uint32_t n_fields, uint32_t nz, uint32_t nx, uint32_t n_steps)
{
    bm_ultrasound_westervelt_params p;
    memset(&p, 0, sizeof p);
    p.n_fields = n_fields;
    p.nz = nz;
    p.nx = nx;
    p.n_steps = n_steps;
    p.c = 1540.0f;
    p.rho = 1000.0f;
    p.beta = 3.5f;
    p.delta = 0.0f;
    p.h = 1.0e-4f;
    p.dt = 2.0e-8f;
    p.sponge_width = 0u;
    p.sponge_strength = 0.0f;
    return p;
}

bm_ultrasound_doppler_params bm_ultrasound_doppler_params_default(
    uint32_t n_pix, uint32_t n_pulses)
{
    bm_ultrasound_doppler_params p;
    memset(&p, 0, sizeof p);
    p.n_pix = n_pix;
    p.n_pulses = n_pulses;
    p.wall = BM_ULTRASOUND_WALL_MEAN;
    p.c = 1540.0f;
    p.prf = 5000.0f;
    p.f0 = 5.0e6f;
    p.ref_power = 1.0f;
    p.dyn_range_db = 60.0f;
    return p;
}

bm_ultrasound_pat_params bm_ultrasound_pat_params_default(uint32_t n_frames,
                                                          uint32_t n_sensors,
                                                          uint32_t n_t,
                                                          uint32_t ny,
                                                          uint32_t nx)
{
    bm_ultrasound_pat_params p;
    memset(&p, 0, sizeof p);
    p.n_frames = n_frames;
    p.n_sensors = n_sensors;
    p.n_t = n_t;
    p.ny = ny;
    p.nx = nx;
    p.c = 1500.0f;
    p.fs = 20.0e6f;
    p.t0 = 0.0f;
    p.x0 = -6.4e-3f;
    p.dx = 1.0e-4f;
    p.y0 = -6.4e-3f;
    p.dy = 1.0e-4f;
    p.mode = BM_ULTRASOUND_PAT_UBP;
    return p;
}

static int bytes_ok(uint64_t a, uint64_t b, uint64_t c, uint64_t d,
                    uint64_t elem_bytes)
{
    uint64_t n = a;
    if (b != 0u && n > US_MAX_BUFFER_BYTES / b) return 0;
    n *= b;
    if (c != 0u && n > US_MAX_BUFFER_BYTES / c) return 0;
    n *= c;
    if (d != 0u && n > US_MAX_BUFFER_BYTES / d) return 0;
    n *= d;
    return n <= US_MAX_BUFFER_BYTES / elem_bytes;
}

bm_status bm_ultrasound_das_params_check(const bm_ultrasound_das_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_frames == 0u || p->n_frames > BM_ULTRASOUND_MAX_FRAMES ||
        p->n_elem == 0u || p->n_elem > BM_ULTRASOUND_MAX_ELEMS ||
        p->n_samp < BM_ULTRASOUND_MIN_SAMPLES ||
        p->n_samp > BM_ULTRASOUND_MAX_SAMPLES || p->nz == 0u ||
        p->nz > BM_ULTRASOUND_MAX_GRID || p->nx == 0u ||
        p->nx > BM_ULTRASOUND_MAX_GRID ||
        p->apod > BM_ULTRASOUND_APOD_TUKEY ||
        p->interp > BM_ULTRASOUND_INTERP_CUBIC ||
        p->threads > BM_ULTRASOUND_MAX_THREADS ||
        (p->flags & ~BM_ULTRASOUND_DAS_FLAG_CF_WEIGHT) != 0u ||
        !bytes_ok(p->n_frames, p->n_elem, p->n_samp, 1u, 8u) ||
        !bytes_ok(p->n_frames, p->nz, p->nx, 1u, 8u)) {
        return BM_ERR_ARG;
    }
    const float v[13] = {p->c,       p->fs,       p->t0,          p->f_demod,
                         p->z0,      p->dz,       p->x0,          p->dx,
                         p->f_number, p->tukey_alpha, p->ref_level,
                         p->dyn_range_db, 0.0f};
    for (int i = 0; i < 12; i++) {
        if (!isfinite(v[i])) return BM_ERR_NONFINITE;
    }
    if (!f32_pos_ok(p->c) || !f32_pos_ok(p->fs) || !f32_pos_ok(p->dz) ||
        !f32_pos_ok(p->dx) || !f32_nonneg_ok(p->f_demod) ||
        !f32_nonneg_ok(p->z0) || !f32_nonneg_ok(p->f_number) ||
        !f32_nonneg_ok(p->tukey_alpha) || p->tukey_alpha > 1.0f ||
        !f32_nonneg_ok(p->ref_level) || !f32_nonneg_ok(p->dyn_range_db) ||
        (p->t0 != 0.0f && fabsf(p->t0) < FLT_MIN) ||
        (p->x0 != 0.0f && fabsf(p->x0) < FLT_MIN)) {
        return BM_ERR_RANGE;
    }
    float zmax = p->z0 + (float)(p->nz - 1u) * p->dz;
    float xa = fabsf(p->x0) + (float)(p->nx - 1u) * p->dx;
    if (!isfinite(zmax) || !isfinite(xa)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_ultrasound_cpwc_params_check(const bm_ultrasound_cpwc_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    int mvdr = p->beamformer == BM_ULTRASOUND_BF_MVDR;
    if (p->n_frames == 0u || p->n_frames > BM_ULTRASOUND_MAX_FRAMES ||
        p->n_angles == 0u || p->n_angles > BM_ULTRASOUND_MAX_ANGLES ||
        p->n_elem == 0u || p->n_elem > BM_ULTRASOUND_MAX_ELEMS ||
        p->n_samp < BM_ULTRASOUND_MIN_SAMPLES ||
        p->n_samp > BM_ULTRASOUND_MAX_SAMPLES || p->nz == 0u ||
        p->nz > BM_ULTRASOUND_MAX_GRID || p->nx == 0u ||
        p->nx > BM_ULTRASOUND_MAX_GRID ||
        p->beamformer > BM_ULTRASOUND_BF_MVDR ||
        p->apod > BM_ULTRASOUND_APOD_TUKEY ||
        p->interp > BM_ULTRASOUND_INTERP_CUBIC ||
        p->threads > BM_ULTRASOUND_MAX_THREADS || p->flags != 0u ||
        (mvdr && (p->n_elem < 2u || p->n_elem > BM_ULTRASOUND_MVDR_MAX_ELEMS ||
                  p->mvdr_sub == 0u ||
                  p->mvdr_sub > BM_ULTRASOUND_MVDR_MAX_SUB ||
                  p->mvdr_sub > p->n_elem)) ||
        !bytes_ok(p->n_frames, p->n_angles, p->n_elem, p->n_samp, 8u) ||
        !bytes_ok(p->n_frames, p->nz, p->nx, 1u, 16u)) {
        return BM_ERR_ARG;
    }
    const float v[11] = {p->c,  p->fs, p->t0, p->f_demod, p->z0, p->dz,
                         p->x0, p->dx, p->f_number, p->tukey_alpha,
                         p->mvdr_loading};
    for (int i = 0; i < 11; i++) {
        if (!isfinite(v[i])) return BM_ERR_NONFINITE;
    }
    if (!f32_pos_ok(p->c) || !f32_pos_ok(p->fs) || !f32_pos_ok(p->dz) ||
        !f32_pos_ok(p->dx) || !f32_nonneg_ok(p->f_demod) ||
        !f32_nonneg_ok(p->z0) || !f32_nonneg_ok(p->f_number) ||
        !f32_nonneg_ok(p->tukey_alpha) || p->tukey_alpha > 1.0f ||
        !f32_nonneg_ok(p->mvdr_loading) || p->mvdr_loading > 1.0e6f ||
        (p->t0 != 0.0f && fabsf(p->t0) < FLT_MIN) ||
        (p->x0 != 0.0f && fabsf(p->x0) < FLT_MIN)) {
        return BM_ERR_RANGE;
    }
    float zmax = p->z0 + (float)(p->nz - 1u) * p->dz;
    float xa = fabsf(p->x0) + (float)(p->nx - 1u) * p->dx;
    if (!isfinite(zmax) || !isfinite(xa)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_ultrasound_stolt_params_check(const bm_ultrasound_stolt_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_frames == 0u || p->n_frames > BM_ULTRASOUND_MAX_FRAMES ||
        !is_pow2(p->nt) || p->nt < BM_ULTRASOUND_STOLT_MIN_DIM ||
        p->nt > BM_ULTRASOUND_STOLT_MAX_DIM || !is_pow2(p->nx) ||
        p->nx < BM_ULTRASOUND_STOLT_MIN_DIM ||
        p->nx > BM_ULTRASOUND_STOLT_MAX_DIM ||
        p->interp > BM_ULTRASOUND_INTERP_CUBIC ||
        p->threads > BM_ULTRASOUND_MAX_THREADS ||
        (p->flags & ~BM_ULTRASOUND_STOLT_FLAG_NO_JACOBIAN) != 0u ||
        !bytes_ok(p->n_frames, p->nt, p->nx, 1u, 8u)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->c) || !isfinite(p->fs) || !isfinite(p->dx)) {
        return BM_ERR_NONFINITE;
    }
    if (!f32_pos_ok(p->c) || !f32_pos_ok(p->fs) || !f32_pos_ok(p->dx)) {
        return BM_ERR_RANGE;
    }
    double rho = (double)p->nt * (double)p->c /
                 (2.0 * (double)p->nx * (double)p->dx * (double)p->fs);
    double rho2 = rho * rho;
    if (!(rho2 >= (double)FLT_MIN) || !(rho2 <= 1.0e30)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_ultrasound_westervelt_params_check(
    const bm_ultrasound_westervelt_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_fields == 0u || p->n_fields > BM_ULTRASOUND_MAX_FRAMES ||
        p->nz < BM_ULTRASOUND_WV_MIN_DIM || p->nz > BM_ULTRASOUND_MAX_GRID ||
        p->nx < BM_ULTRASOUND_WV_MIN_DIM || p->nx > BM_ULTRASOUND_MAX_GRID ||
        p->n_steps == 0u || p->n_steps > BM_ULTRASOUND_WV_MAX_STEPS ||
        p->n_src > BM_ULTRASOUND_WV_MAX_SOURCES ||
        p->n_sensors > BM_ULTRASOUND_WV_MAX_SENSORS ||
        p->threads > BM_ULTRASOUND_MAX_THREADS || p->flags != 0u ||
        p->sponge_width > (p->nz < p->nx ? p->nz : p->nx) / 2u ||
        !bytes_ok(p->n_fields, p->nz, p->nx, 1u, 4u) ||
        !bytes_ok(p->n_fields, p->n_sensors, p->n_steps, 1u, 4u) ||
        !bytes_ok(p->n_src, p->n_steps, 1u, 1u, 4u)) {
        return BM_ERR_ARG;
    }
    const float v[7] = {p->c,  p->rho, p->beta,           p->delta,
                        p->dt, p->h,   p->sponge_strength};
    for (int i = 0; i < 7; i++) {
        if (!isfinite(v[i])) return BM_ERR_NONFINITE;
    }
    if (!f32_pos_ok(p->c) || !f32_pos_ok(p->rho) || !f32_nonneg_ok(p->beta) ||
        !f32_nonneg_ok(p->delta) || !f32_pos_ok(p->dt) || !f32_pos_ok(p->h) ||
        !f32_nonneg_ok(p->sponge_strength) || p->sponge_strength > 1.0f) {
        return BM_ERR_RANGE;
    }
    double cfl = (double)p->c * (double)p->dt / (double)p->h;
    if (!(cfl <= (double)BM_ULTRASOUND_WV_MAX_CFL)) return BM_ERR_RANGE;
    double c2 = (double)p->c * (double)p->c;
    double k2 = 2.0 * (double)p->beta / ((double)p->rho * c2);
    double dt2 = (double)p->dt * (double)p->dt;
    double ih = 1.0 / (12.0 * (double)p->h * (double)p->h);
    double dc = (double)p->delta / (double)p->dt;
    if (!(c2 <= (double)FLT_MAX) || !(k2 <= (double)FLT_MAX) ||
        !(dt2 >= (double)FLT_MIN) || !(ih <= (double)FLT_MAX) ||
        !(dc <= (double)FLT_MAX) || !(c2 * ih <= (double)FLT_MAX)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_ultrasound_doppler_params_check(
    const bm_ultrasound_doppler_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_pix == 0u || p->n_pix > BM_ULTRASOUND_DOP_MAX_PIXELS ||
        p->n_pulses < BM_ULTRASOUND_DOP_MIN_PULSES ||
        p->n_pulses > BM_ULTRASOUND_DOP_MAX_PULSES ||
        p->wall > BM_ULTRASOUND_WALL_QUADRATIC ||
        p->n_pulses <= p->wall + 1u ||
        p->threads > BM_ULTRASOUND_MAX_THREADS || p->flags != 0u ||
        !bytes_ok(p->n_pix, p->n_pulses, 1u, 1u, 8u)) {
        return BM_ERR_ARG;
    }
    const float v[5] = {p->c, p->prf, p->f0, p->ref_power, p->dyn_range_db};
    for (int i = 0; i < 5; i++) {
        if (!isfinite(v[i])) return BM_ERR_NONFINITE;
    }
    if (!f32_pos_ok(p->c) || !f32_pos_ok(p->prf) || !f32_pos_ok(p->f0) ||
        !f32_nonneg_ok(p->ref_power) || !f32_nonneg_ok(p->dyn_range_db)) {
        return BM_ERR_RANGE;
    }
    double vs = (double)p->c * (double)p->prf / (4.0 * M_PI * (double)p->f0);
    double var = 2.0 * (double)p->prf * (double)p->prf *
                 ((double)p->c / (4.0 * M_PI * (double)p->f0)) *
                 ((double)p->c / (4.0 * M_PI * (double)p->f0));
    double rp = p->ref_power == 0.0f ? 1.0 : (double)p->ref_power;
    double inv = 1.0 / ((double)(p->n_pulses - 1u) * rp);
    if (!(vs * M_PI <= (double)FLT_MAX) || !(vs >= (double)FLT_MIN) ||
        !(var <= (double)FLT_MAX) || !(inv <= (double)FLT_MAX) ||
        !(inv >= (double)FLT_MIN)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_ultrasound_pat_params_check(const bm_ultrasound_pat_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_frames == 0u || p->n_frames > BM_ULTRASOUND_MAX_FRAMES ||
        p->n_sensors == 0u || p->n_sensors > BM_ULTRASOUND_PAT_MAX_SENSORS ||
        p->n_t < BM_ULTRASOUND_MIN_SAMPLES ||
        p->n_t > BM_ULTRASOUND_MAX_SAMPLES || p->ny == 0u ||
        p->ny > BM_ULTRASOUND_MAX_GRID || p->nx == 0u ||
        p->nx > BM_ULTRASOUND_MAX_GRID || p->mode > BM_ULTRASOUND_PAT_FORWARD ||
        p->threads > BM_ULTRASOUND_MAX_THREADS || p->flags != 0u ||
        !bytes_ok(p->n_frames, p->n_sensors, p->n_t, 1u, 4u) ||
        !bytes_ok(p->n_frames, p->ny, p->nx, 1u, 4u)) {
        return BM_ERR_ARG;
    }
    const float v[7] = {p->c, p->fs, p->t0, p->x0, p->dx, p->y0, p->dy};
    for (int i = 0; i < 7; i++) {
        if (!isfinite(v[i])) return BM_ERR_NONFINITE;
    }
    if (!f32_pos_ok(p->c) || !f32_pos_ok(p->fs) || !f32_pos_ok(p->dx) ||
        !f32_pos_ok(p->dy) || (p->t0 != 0.0f && fabsf(p->t0) < FLT_MIN) ||
        (p->x0 != 0.0f && fabsf(p->x0) < FLT_MIN) ||
        (p->y0 != 0.0f && fabsf(p->y0) < FLT_MIN)) {
        return BM_ERR_RANGE;
    }
    double inv_c = 1.0 / (double)p->c;
    double inv_fs = 1.0 / (double)p->fs;
    if (!(inv_c >= (double)FLT_MIN) || !(inv_c <= (double)FLT_MAX) ||
        !(inv_fs >= (double)FLT_MIN) || !(inv_fs <= (double)FLT_MAX)) {
        return BM_ERR_RANGE;
    }
    float xa = fabsf(p->x0) + (float)(p->nx - 1u) * p->dx;
    float ya = fabsf(p->y0) + (float)(p->ny - 1u) * p->dy;
    if (!isfinite(xa) || !isfinite(ya)) return BM_ERR_RANGE;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Constants both back ends derive the same way from the parameters
// ---------------------------------------------------------------------------

US_HIDDEN float bm_ultrasound_stolt_rho2(const bm_ultrasound_stolt_params *p)
{
    double rho = (double)p->nt * (double)p->c /
                 (2.0 * (double)p->nx * (double)p->dx * (double)p->fs);
    return (float)(rho * rho);
}

// k[0..7] = {c^2, k2 = 2 beta / (rho c^2), dt^2, 1 / dt, delta,
//            1 / (12 h^2), 1 / c^2, h^2}
US_HIDDEN void bm_ultrasound_wv_consts(const bm_ultrasound_westervelt_params *p,
                                       float k[8])
{
    double c2 = (double)p->c * (double)p->c;
    k[0] = (float)c2;
    k[1] = (float)(2.0 * (double)p->beta / ((double)p->rho * c2));
    k[2] = (float)((double)p->dt * (double)p->dt);
    k[3] = (float)(1.0 / (double)p->dt);
    k[4] = p->delta;
    k[5] = (float)(1.0 / (12.0 * (double)p->h * (double)p->h));
    k[6] = (float)(1.0 / c2);
    k[7] = (float)((double)p->h * (double)p->h);
}

// Sponge factor at distance d (cells) from the nearest edge.
static inline float us_sponge(uint32_t d, uint32_t w, float strength)
{
    if (d >= w) return 1.0f;
    float t = (float)(w - d) / (float)w;
    return 1.0f - strength * (t * t);
}

// Orthonormal polynomial clutter basis by modified Gram-Schmidt in double.
// Returns the number of basis vectors (0 .. 3); basis is [3][256].
US_HIDDEN uint32_t bm_ultrasound_doppler_basis(uint32_t n_pulses, uint32_t wall,
                                               float *basis)
{
    uint32_t nb = wall;
    double q[3][BM_ULTRASOUND_DOP_MAX_PULSES];
    memset(q, 0, sizeof q);
    for (uint32_t k = 0u; k < nb; k++) {
        double mid = 0.5 * (double)(n_pulses - 1u);
        for (uint32_t n = 0u; n < n_pulses; n++) {
            double t = ((double)n - mid) / (mid > 0.0 ? mid : 1.0);
            q[k][n] = k == 0u ? 1.0 : (k == 1u ? t : t * t);
        }
        for (uint32_t pass = 0u; pass < 2u; pass++) {
            for (uint32_t j = 0u; j < k; j++) {
                double d = 0.0;
                for (uint32_t n = 0u; n < n_pulses; n++) d += q[j][n] * q[k][n];
                for (uint32_t n = 0u; n < n_pulses; n++) q[k][n] -= d * q[j][n];
            }
        }
        double nrm = 0.0;
        for (uint32_t n = 0u; n < n_pulses; n++) nrm += q[k][n] * q[k][n];
        nrm = sqrt(nrm);
        for (uint32_t n = 0u; n < n_pulses; n++) q[k][n] /= nrm;
    }
    memset(basis, 0, 3u * BM_ULTRASOUND_DOP_MAX_PULSES * sizeof(float));
    for (uint32_t k = 0u; k < nb; k++) {
        for (uint32_t n = 0u; n < n_pulses; n++) {
            basis[k * BM_ULTRASOUND_DOP_MAX_PULSES + n] = (float)q[k][n];
        }
    }
    return nb;
}

// k[0..4] = {v scale, var scale, 1 / ((N - 1) ref), dyn range, 0}
US_HIDDEN void bm_ultrasound_doppler_consts(const bm_ultrasound_doppler_params *p,
                                            float k[5])
{
    double lam = (double)p->c / (4.0 * M_PI * (double)p->f0);
    k[0] = (float)((double)p->prf * lam);
    k[1] = (float)(2.0 * (double)p->prf * (double)p->prf * lam * lam);
    double rp = p->ref_power == 0.0f ? 1.0 : (double)p->ref_power;
    k[2] = (float)(1.0 / ((double)(p->n_pulses - 1u) * rp));
    k[3] = p->dyn_range_db == 0.0f ? 60.0f : p->dyn_range_db;
    k[4] = 0.0f;
}

// ===========================================================================
// 1. Delay-and-sum with coherence factor
// ===========================================================================

typedef struct das_job {
    const float *iq;
    const float *ex;
    float *img;
    float *cf;
    float *bm;
    const bm_ultrasound_das_params *p;
    uint32_t r0, r1, parts;
    _Atomic uint32_t flags;
    us_cpu_stats part[BM_SME_MAX_THREADS];
} das_job;

static void das_pixel(const bm_ultrasound_das_params *p, const float *iq_f,
                      const float *ex, float xf, float zf, float *yr_o,
                      float *yi_o, float *cf_o, uint32_t *m_o, uint32_t *fl)
{
    const float half_ap = p->f_number > 0.0f ? zf / (2.0f * p->f_number) : 0.0f;
    float yr = 0.0f, yi = 0.0f, ws = 0.0f, cr = 0.0f, ci = 0.0f, pw = 0.0f;
    uint32_t m = 0u;
    for (uint32_t e = 0u; e < p->n_elem; e++) {
        if (!isfinite(ex[e])) {
            *fl |= US_ST_NONFINITE;
            continue;
        }
        float ddx = xf - ex[e];
        float u = 0.0f;
        if (p->f_number > 0.0f) {
            if (fabsf(ddx) > half_ap) continue;
            u = half_ap > 0.0f ? ddx / half_ap : 0.0f;
        }
        float r = sqrtf(ddx * ddx + zf * zf);
        float tau = (zf + r) / p->c;
        float s = (tau - p->t0) * p->fs;
        if (!isfinite(s)) {
            *fl |= US_ST_NONFINITE;
            continue;
        }
        float vr = 0.0f, vi = 0.0f;
        if (!us_sample_iq(iq_f + (size_t)e * p->n_samp * 2u, p->n_samp,
                          p->interp, s, &vr, &vi)) {
            continue;
        }
        if (!isfinite(vr) || !isfinite(vi)) {
            *fl |= US_ST_NONFINITE;
            continue;
        }
        float cyc = p->f_demod * tau;
        float sn = 0.0f, cs = 0.0f;
        us_sincos_cyc(cyc, &sn, &cs);
        float qr = vr * cs - vi * sn;
        float qi = vr * sn + vi * cs;
        float w = us_apod_weight(p->apod, u, p->tukey_alpha);
        yr = yr + w * qr;
        yi = yi + w * qi;
        ws = ws + w;
        cr = cr + qr;
        ci = ci + qi;
        pw = pw + (qr * qr + qi * qi);
        m++;
    }
    float outr = 0.0f, outi = 0.0f, cf = 0.0f;
    if (ws > 0.0f) {
        outr = yr / ws;
        outi = yi / ws;
    }
    if (m > 0u && pw > 0.0f) {
        cf = (cr * cr + ci * ci) / ((float)m * pw);
        if (cf > 1.0f) cf = 1.0f;
    }
    *yr_o = outr;
    *yi_o = outi;
    *cf_o = cf;
    *m_o = m;
}

static void das_part(void *arg, uint32_t idx)
{
    das_job *j = (das_job *)arg;
    const bm_ultrasound_das_params *p = j->p;
    uint32_t a = 0u, b = 0u;
    chunk_of(j->r0, j->r1, j->parts, idx, &a, &b);
    us_cpu_stats st;
    memset(&st, 0, sizeof st);
    uint32_t fl = 0u;
    const float ref = p->ref_level == 0.0f ? 1.0f : p->ref_level;
    const float dr = p->dyn_range_db == 0.0f ? 60.0f : p->dyn_range_db;
    for (uint32_t row = a; row < b; row++) {
        uint32_t f = row / p->nz, iz = row % p->nz;
        const float *iq_f = j->iq + (size_t)f * p->n_elem * p->n_samp * 2u;
        float zf = p->z0 + (float)iz * p->dz;
        for (uint32_t ix = 0u; ix < p->nx; ix++) {
            float xf = p->x0 + (float)ix * p->dx;
            float yr = 0.0f, yi = 0.0f, cf = 0.0f;
            uint32_t m = 0u;
            das_pixel(p, iq_f, j->ex, xf, zf, &yr, &yi, &cf, &m, &fl);
            if ((p->flags & BM_ULTRASOUND_DAS_FLAG_CF_WEIGHT) != 0u) {
                yr = yr * cf;
                yi = yi * cf;
            }
            size_t o = (size_t)row * p->nx + ix;
            j->img[2u * o] = yr;
            j->img[2u * o + 1u] = yi;
            if (!isfinite(yr) || !isfinite(yi) || !isfinite(cf)) {
                fl |= US_ST_NONFINITE;
            }
            if (j->cf != NULL) j->cf[o] = cf;
            if (j->bm != NULL) {
                float bmv = us_db_clamp(us_cabs(yr, yi), ref, dr, 20.0f);
                j->bm[o] = bmv;
                if (!isfinite(bmv)) fl |= US_ST_NONFINITE;
            }
            if (m == 0u) st.aux_count++;
            if ((double)cf > st.aux) st.aux = (double)cf;
            stats_cplx(&st, yr, yi);
        }
    }
    j->part[idx] = st;
    atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
}

US_HIDDEN bm_status bm_ultrasound_cpu_das_range(
    const float *iq, const float *ex, float *img, float *cf, float *bm,
    const bm_ultrasound_das_params *p, uint32_t r0, uint32_t r1,
    us_cpu_stats *out)
{
    us_cpu_stats tot;
    memset(&tot, 0, sizeof tot);
    if (r1 > r0) {
        das_job *j = (das_job *)calloc(1u, sizeof *j);
        if (j == NULL) return BM_ERR_MEMORY;
        j->iq = iq;
        j->ex = ex;
        j->img = img;
        j->cf = cf;
        j->bm = bm;
        j->p = p;
        j->r0 = r0;
        j->r1 = r1;
        j->parts = resolve_threads(p->threads, r1 - r0);
        atomic_init(&j->flags, 0u);
        if (j->parts == 1u) {
            das_part(j, 0u);
        } else {
            bm_sme_pool_run(das_part, j, j->parts);
        }
        for (uint32_t t = 0u; t < j->parts; t++) stats_merge(&tot, &j->part[t]);
        uint32_t fl = atomic_load_explicit(&j->flags, memory_order_relaxed);
        free(j);
        bm_status st = flags_to_status(fl);
        if (st != BM_OK) return st;
    }
    if (out != NULL) *out = tot;
    return BM_OK;
}

bm_status bm_cpu_ultrasound_das_f32(const float *iq_in, const float *elem_x_in,
                                    float *img_out, float *cf_out,
                                    float *bmode_out,
                                    const bm_ultrasound_das_params *params,
                                    bm_ultrasound_info *info)
{
    bm_status st = bm_ultrasound_das_params_check(params);
    if (st != BM_OK) return st;
    if (iq_in == NULL || elem_x_in == NULL || img_out == NULL ||
        !aligned4(iq_in) || !aligned4(elem_x_in) || !aligned4(img_out) ||
        !aligned4(cf_out) || !aligned4(bmode_out)) {
        return BM_ERR_ARG;
    }
    const bm_ultrasound_das_params *p = params;
    size_t npix = (size_t)p->n_frames * p->nz * p->nx;
    us_ptr_range ins[2] = {
        {iq_in, (size_t)p->n_frames * p->n_elem * p->n_samp * 8u},
        {elem_x_in, (size_t)p->n_elem * 4u},
    };
    us_ptr_range outs[3] = {
        {img_out, npix * 8u},
        {cf_out, cf_out ? npix * 4u : 0u},
        {bmode_out, bmode_out ? npix * 4u : 0u},
    };
    if (any_overlap(outs, 3u, ins, 2u)) return BM_ERR_ARG;
    us_cpu_stats s;
    memset(&s, 0, sizeof s);
    st = bm_ultrasound_cpu_das_range(iq_in, elem_x_in, img_out, cf_out,
                                     bmode_out, p, 0u, p->n_frames * p->nz, &s);
    if (st != BM_OK) return st;
    fill_info(info, &s, p->n_frames * p->nz, 0u, npix);
    return BM_OK;
}

// ===========================================================================
// 2. Coherent plane-wave compounding (DAS and MVDR)
// ===========================================================================

typedef struct cpwc_job {
    const float *iq;
    const float *ang;
    const float *ex;
    float *img;
    float *diag;
    const bm_ultrasound_cpwc_params *p;
    uint32_t r0, r1, parts;
    _Atomic uint32_t flags;
    float sa[BM_ULTRASOUND_MAX_ANGLES];
    float ca[BM_ULTRASOUND_MAX_ANGLES];
    us_cpu_stats part[BM_SME_MAX_THREADS];
} cpwc_job;

static void cpwc_das_pixel(const cpwc_job *j, const float *iq_f, float xf,
                           float zf, float *yr_o, float *yi_o, uint32_t *cnt,
                           uint32_t *fl)
{
    const bm_ultrasound_cpwc_params *p = j->p;
    const float half_ap = p->f_number > 0.0f ? zf / (2.0f * p->f_number) : 0.0f;
    const size_t ch_stride = (size_t)p->n_samp * 2u;
    float tr = 0.0f, ti = 0.0f;
    uint32_t m = 0u;
    for (uint32_t a = 0u; a < p->n_angles; a++) {
        const float *iq_a = iq_f + (size_t)a * p->n_elem * ch_stride;
        float txd = zf * j->ca[a] + xf * j->sa[a];
        float yr = 0.0f, yi = 0.0f, ws = 0.0f;
        for (uint32_t e = 0u; e < p->n_elem; e++) {
            if (!isfinite(j->ex[e])) {
                *fl |= US_ST_NONFINITE;
                continue;
            }
            float ddx = xf - j->ex[e];
            float u = 0.0f;
            if (p->f_number > 0.0f) {
                if (fabsf(ddx) > half_ap) continue;
                u = half_ap > 0.0f ? ddx / half_ap : 0.0f;
            }
            float r = sqrtf(ddx * ddx + zf * zf);
            float tau = (txd + r) / p->c;
            float s = (tau - p->t0) * p->fs;
            if (!isfinite(s)) {
                *fl |= US_ST_NONFINITE;
                continue;
            }
            float vr = 0.0f, vi = 0.0f;
            if (!us_sample_iq(iq_a + (size_t)e * ch_stride, p->n_samp,
                              p->interp, s, &vr, &vi)) {
                continue;
            }
            if (!isfinite(vr) || !isfinite(vi)) {
                *fl |= US_ST_NONFINITE;
                continue;
            }
            float sn = 0.0f, cs = 0.0f;
            us_sincos_cyc(p->f_demod * tau, &sn, &cs);
            float qr = vr * cs - vi * sn;
            float qi = vr * sn + vi * cs;
            float w = us_apod_weight(p->apod, u, p->tukey_alpha);
            yr = yr + w * qr;
            yi = yi + w * qi;
            ws = ws + w;
            m++;
        }
        if (ws > 0.0f) {
            tr = tr + yr / ws;
            ti = ti + yi / ws;
        }
    }
    *yr_o = tr;
    *yi_o = ti;
    *cnt = m;
}

// Capon weights on the angle-summed channel vector x[0 .. n_elem - 1]
// (interleaved complex). Returns 0 when the Cholesky factorization fails and
// the uniform weights were used instead.
static int mvdr_solve(const float *x, uint32_t ne, uint32_t sub, float loading,
                      float *g, float *wv, float *yr_o, float *yi_o,
                      float dg[4], uint32_t *fl)
{
    const uint32_t L = sub, K = ne - sub + 1u;
    const float invk = 1.0f / (float)K;
    for (uint32_t jj = 0u; jj < L; jj++) {
        float sr = 0.0f, si = 0.0f;
        for (uint32_t k = 0u; k < K; k++) {
            float ar = x[2u * k], ai = x[2u * k + 1u];
            float br = x[2u * (k + jj)], bi = x[2u * (k + jj) + 1u];
            sr = sr + (ar * br + ai * bi);
            si = si + (ai * br - ar * bi);
        }
        g[2u * jj] = sr;
        g[2u * jj + 1u] = si;
    }
    for (uint32_t i = 0u; i + 1u < L; i++) {
        for (uint32_t jj = i; jj + 1u < L; jj++) {
            float xr = x[2u * i], xi = x[2u * i + 1u];
            float yr = x[2u * jj], yi = x[2u * jj + 1u];
            float ur = x[2u * (K + i)], ui = x[2u * (K + i) + 1u];
            float vr = x[2u * (K + jj)], vi = x[2u * (K + jj) + 1u];
            float dr = (ur * vr + ui * vi) - (xr * yr + xi * yi);
            float di = (ui * vr - ur * vi) - (xi * yr - xr * yi);
            uint32_t s0 = i * L + jj, s1 = (i + 1u) * L + jj + 1u;
            g[2u * s1] = g[2u * s0] + dr;
            g[2u * s1 + 1u] = g[2u * s0 + 1u] + di;
        }
    }
    float tr = 0.0f, sum_r = 0.0f;
    for (uint32_t i = 0u; i < L; i++) {
        for (uint32_t jj = i; jj < L; jj++) {
            uint32_t s = i * L + jj;
            g[2u * s] = g[2u * s] * invk;
            g[2u * s + 1u] = g[2u * s + 1u] * invk;
            sum_r = sum_r + (jj == i ? g[2u * s] : 2.0f * g[2u * s]);
        }
        tr = tr + g[2u * (i * L + i)];
    }
    float sr = 0.0f, si = 0.0f;
    for (uint32_t k = 0u; k < K; k++) {
        sr = sr + x[2u * k];
        si = si + x[2u * k + 1u];
    }
    float lam = loading * (tr / (float)L);
    if (!isfinite(tr) || !isfinite(sum_r)) *fl |= US_ST_NONFINITE;
    int ok = tr > 0.0f && isfinite(tr);
    if (ok) {
        for (uint32_t i = 0u; i < L; i++) g[2u * (i * L + i)] += lam;
        for (uint32_t c = 0u; c < L && ok; c++) {
            float d = g[2u * (c * L + c)];
            for (uint32_t k = 0u; k < c; k++) {
                float gr = g[2u * (c * L + k)], gi = g[2u * (c * L + k) + 1u];
                d = d - (gr * gr + gi * gi);
            }
            if (!(d > 0.0f) || !isfinite(d)) {
                ok = 0;
                break;
            }
            float gd = sqrtf(d);
            g[2u * (c * L + c)] = gd;
            g[2u * (c * L + c) + 1u] = 0.0f;
            for (uint32_t i = c + 1u; i < L; i++) {
                float ar = g[2u * (c * L + i)], ai = -g[2u * (c * L + i) + 1u];
                for (uint32_t k = 0u; k < c; k++) {
                    float pr = g[2u * (i * L + k)], pi = g[2u * (i * L + k) + 1u];
                    float qr = g[2u * (c * L + k)], qi = g[2u * (c * L + k) + 1u];
                    ar = ar - (pr * qr + pi * qi);
                    ai = ai - (pi * qr - pr * qi);
                }
                g[2u * (i * L + c)] = ar / gd;
                g[2u * (i * L + c) + 1u] = ai / gd;
            }
        }
    }
    float wsr = 0.0f, wsi = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (ok) {
        for (uint32_t i = 0u; i < L; i++) {
            float ar = 1.0f, ai = 0.0f;
            for (uint32_t k = 0u; k < i; k++) {
                float gr = g[2u * (i * L + k)], gi = g[2u * (i * L + k) + 1u];
                float ur = wv[2u * k], ui = wv[2u * k + 1u];
                ar = ar - (gr * ur - gi * ui);
                ai = ai - (gr * ui + gi * ur);
            }
            float gd = g[2u * (i * L + i)];
            wv[2u * i] = ar / gd;
            wv[2u * i + 1u] = ai / gd;
        }
        for (uint32_t ii = L; ii-- > 0u;) {
            float ar = wv[2u * ii], ai = wv[2u * ii + 1u];
            for (uint32_t k = ii + 1u; k < L; k++) {
                float gr = g[2u * (k * L + ii)], gi = -g[2u * (k * L + ii) + 1u];
                float ur = wv[2u * k], ui = wv[2u * k + 1u];
                ar = ar - (gr * ur - gi * ui);
                ai = ai - (gr * ui + gi * ur);
            }
            float gd = g[2u * (ii * L + ii)];
            wv[2u * ii] = ar / gd;
            wv[2u * ii + 1u] = ai / gd;
        }
        float dr = 0.0f, di = 0.0f;
        for (uint32_t i = 0u; i < L; i++) {
            dr = dr + wv[2u * i];
            di = di + wv[2u * i + 1u];
        }
        float den = dr * dr + di * di;
        if (!(den > 0.0f) || !isfinite(den)) ok = 0;
        if (ok) {
            for (uint32_t i = 0u; i < L; i++) {
                float ar = wv[2u * i], ai = wv[2u * i + 1u];
                wv[2u * i] = (ar * dr + ai * di) / den;
                wv[2u * i + 1u] = (ai * dr - ar * di) / den;
            }
        }
    }
    if (!ok) {
        for (uint32_t i = 0u; i < L; i++) {
            wv[2u * i] = 1.0f / (float)L;
            wv[2u * i + 1u] = 0.0f;
        }
    }
    {
        float s0 = 0.0f, c0 = 0.0f, s1 = 0.0f, c1 = 0.0f;
        for (uint32_t i = 0u; i < L; i++) {
            us_neumaier(&s0, &c0, wv[2u * i]);
            us_neumaier(&s1, &c1, wv[2u * i + 1u]);
        }
        wv[0] = wv[0] - ((s0 + c0) - 1.0f);
        wv[1] = wv[1] - (s1 + c1);
        s0 = 0.0f;
        c0 = 0.0f;
        s1 = 0.0f;
        c1 = 0.0f;
        for (uint32_t i = 0u; i < L; i++) {
            us_neumaier(&s0, &c0, wv[2u * i]);
            us_neumaier(&s1, &c1, wv[2u * i + 1u]);
        }
        wsr = s0 + c0;
        wsi = s1 + c1;
    }
    float yr = 0.0f, yi = 0.0f;
    float pr = sr, pi = si;
    for (uint32_t i = 0u; i < L; i++) {
        float ar = wv[2u * i], ai = wv[2u * i + 1u];
        yr = yr + (ar * pr + ai * pi);
        yi = yi + (ar * pi - ai * pr);
        if (i + 1u < L) {
            pr = (pr - x[2u * i]) + x[2u * (K + i)];
            pi = (pi - x[2u * i + 1u]) + x[2u * (K + i) + 1u];
        }
    }
    if (ok) {
        float nw = 0.0f;
        for (uint32_t i = 0u; i < L; i++) {
            float vr = 0.0f, vi = 0.0f;
            for (uint32_t k = i; k < L; k++) {
                float gr = g[2u * (k * L + i)], gi = -g[2u * (k * L + i) + 1u];
                float ar = wv[2u * k], ai = wv[2u * k + 1u];
                vr = vr + (gr * ar - gi * ai);
                vi = vi + (gr * ai + gi * ar);
            }
            q1 = q1 + (vr * vr + vi * vi);
            nw = nw + (wv[2u * i] * wv[2u * i] + wv[2u * i + 1u] * wv[2u * i + 1u]);
        }
        q1 = q1 - lam * nw;
        if (q1 < 0.0f) q1 = 0.0f;
    } else {
        q1 = sum_r / (float)(L * L);
    }
    q2 = sum_r / (float)(L * L);
    *yr_o = yr * invk;
    *yi_o = yi * invk;
    dg[0] = wsr;
    dg[1] = wsi;
    dg[2] = q1;
    dg[3] = q2;
    return ok;
}

static void cpwc_part(void *arg, uint32_t idx)
{
    cpwc_job *j = (cpwc_job *)arg;
    const bm_ultrasound_cpwc_params *p = j->p;
    uint32_t a0 = 0u, b0 = 0u;
    chunk_of(j->r0, j->r1, j->parts, idx, &a0, &b0);
    us_cpu_stats st;
    memset(&st, 0, sizeof st);
    uint32_t fl = 0u;
    const int mvdr = p->beamformer == BM_ULTRASOUND_BF_MVDR;
    const size_t ch_stride = (size_t)p->n_samp * 2u;
    float xv[2u * BM_ULTRASOUND_MVDR_MAX_ELEMS] = {0.0f};
    float g[2u * BM_ULTRASOUND_MVDR_MAX_SUB * BM_ULTRASOUND_MVDR_MAX_SUB] = {0.0f};
    float wv[2u * BM_ULTRASOUND_MVDR_MAX_SUB] = {0.0f};
    for (uint32_t row = a0; row < b0; row++) {
        uint32_t f = row / p->nz, iz = row % p->nz;
        const float *iq_f =
            j->iq + (size_t)f * p->n_angles * p->n_elem * ch_stride;
        float zf = p->z0 + (float)iz * p->dz;
        for (uint32_t ix = 0u; ix < p->nx; ix++) {
            float xf = p->x0 + (float)ix * p->dx;
            float yr = 0.0f, yi = 0.0f;
            float dg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (!mvdr) {
                uint32_t cnt = 0u;
                cpwc_das_pixel(j, iq_f, xf, zf, &yr, &yi, &cnt, &fl);
                dg[0] = (float)cnt;
                if (cnt == 0u) st.aux_count++;
            } else {
                for (uint32_t e = 0u; e < p->n_elem; e++) {
                    if (!isfinite(j->ex[e])) {
                        fl |= US_ST_NONFINITE;
                        xv[2u * e] = 0.0f;
                        xv[2u * e + 1u] = 0.0f;
                        continue;
                    }
                    float ddx = xf - j->ex[e];
                    float r = sqrtf(ddx * ddx + zf * zf);
                    float ar = 0.0f, ai = 0.0f;
                    for (uint32_t a = 0u; a < p->n_angles; a++) {
                        float txd = zf * j->ca[a] + xf * j->sa[a];
                        float tau = (txd + r) / p->c;
                        float s = (tau - p->t0) * p->fs;
                        if (!isfinite(s)) {
                            fl |= US_ST_NONFINITE;
                            continue;
                        }
                        float vr = 0.0f, vi = 0.0f;
                        const float *ch = iq_f + ((size_t)a * p->n_elem + e) *
                                                     ch_stride;
                        if (!us_sample_iq(ch, p->n_samp, p->interp, s, &vr,
                                          &vi)) {
                            continue;
                        }
                        if (!isfinite(vr) || !isfinite(vi)) {
                            fl |= US_ST_NONFINITE;
                            continue;
                        }
                        float sn = 0.0f, cs = 0.0f;
                        us_sincos_cyc(p->f_demod * tau, &sn, &cs);
                        ar = ar + (vr * cs - vi * sn);
                        ai = ai + (vr * sn + vi * cs);
                    }
                    xv[2u * e] = ar;
                    xv[2u * e + 1u] = ai;
                }
                float ld = p->mvdr_loading == 0.0f ? 0.01f : p->mvdr_loading;
                if (!mvdr_solve(xv, p->n_elem, p->mvdr_sub, ld, g, wv, &yr,
                                &yi, dg, &fl)) {
                    st.aux_count++;
                }
                float dev = us_cabs(dg[0] - 1.0f, dg[1]);
                if ((double)dev > st.aux) st.aux = (double)dev;
            }
            size_t o = (size_t)row * p->nx + ix;
            j->img[2u * o] = yr;
            j->img[2u * o + 1u] = yi;
            if (!isfinite(yr) || !isfinite(yi) || !isfinite(dg[0]) ||
                !isfinite(dg[1]) || !isfinite(dg[2]) || !isfinite(dg[3])) {
                fl |= US_ST_NONFINITE;
            }
            if (j->diag != NULL) {
                for (int k = 0; k < 4; k++) {
                    j->diag[4u * o + (size_t)k] = dg[k];
                }
            }
            stats_cplx(&st, yr, yi);
        }
    }
    j->part[idx] = st;
    atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
}

US_HIDDEN bm_status bm_ultrasound_cpu_cpwc_range(
    const float *iq, const float *ang, const float *ex, float *img,
    float *diag, const bm_ultrasound_cpwc_params *p, uint32_t r0, uint32_t r1,
    us_cpu_stats *out)
{
    us_cpu_stats tot;
    memset(&tot, 0, sizeof tot);
    if (r1 > r0) {
        cpwc_job *j = (cpwc_job *)calloc(1u, sizeof *j);
        if (j == NULL) return BM_ERR_MEMORY;
        j->iq = iq;
        j->ang = ang;
        j->ex = ex;
        j->img = img;
        j->diag = diag;
        j->p = p;
        j->r0 = r0;
        j->r1 = r1;
        j->parts = resolve_threads(p->threads, r1 - r0);
        atomic_init(&j->flags, 0u);
        for (uint32_t a = 0u; a < p->n_angles; a++) {
            us_sincos_cyc(ang[a] * US_INV_TWO_PI_F, &j->sa[a], &j->ca[a]);
        }
        if (j->parts == 1u) {
            cpwc_part(j, 0u);
        } else {
            bm_sme_pool_run(cpwc_part, j, j->parts);
        }
        for (uint32_t t = 0u; t < j->parts; t++) stats_merge(&tot, &j->part[t]);
        uint32_t fl = atomic_load_explicit(&j->flags, memory_order_relaxed);
        free(j);
        bm_status st = flags_to_status(fl);
        if (st != BM_OK) return st;
    }
    if (out != NULL) *out = tot;
    return BM_OK;
}

bm_status bm_cpu_ultrasound_cpwc_f32(const float *iq_in, const float *angles_in,
                                     const float *elem_x_in, float *img_out,
                                     float *diag_out,
                                     const bm_ultrasound_cpwc_params *params,
                                     bm_ultrasound_info *info)
{
    bm_status st = bm_ultrasound_cpwc_params_check(params);
    if (st != BM_OK) return st;
    if (iq_in == NULL || angles_in == NULL || elem_x_in == NULL ||
        img_out == NULL || !aligned4(iq_in) || !aligned4(angles_in) ||
        !aligned4(elem_x_in) || !aligned4(img_out) || !aligned4(diag_out)) {
        return BM_ERR_ARG;
    }
    const bm_ultrasound_cpwc_params *p = params;
    size_t npix = (size_t)p->n_frames * p->nz * p->nx;
    us_ptr_range ins[3] = {
        {iq_in,
         (size_t)p->n_frames * p->n_angles * p->n_elem * p->n_samp * 8u},
        {angles_in, (size_t)p->n_angles * 4u},
        {elem_x_in, (size_t)p->n_elem * 4u},
    };
    us_ptr_range outs[2] = {
        {img_out, npix * 8u},
        {diag_out, diag_out ? npix * 16u : 0u},
    };
    if (any_overlap(outs, 2u, ins, 3u)) return BM_ERR_ARG;
    for (uint32_t a = 0u; a < p->n_angles; a++) {
        if (!isfinite(angles_in[a])) return BM_ERR_NONFINITE;
    }
    for (uint32_t a = 0u; a < p->n_angles; a++) {
        if (!(fabsf(angles_in[a]) < 1.5707963f)) return BM_ERR_RANGE;
    }
    us_cpu_stats s;
    memset(&s, 0, sizeof s);
    st = bm_ultrasound_cpu_cpwc_range(iq_in, angles_in, elem_x_in, img_out,
                                      diag_out, p, 0u, p->n_frames * p->nz, &s);
    if (st != BM_OK) return st;
    fill_info(info, &s, p->n_frames * p->nz, 0u, npix);
    return BM_OK;
}

// ===========================================================================
// 3. Zero-angle Stolt f-k migration
// ===========================================================================

static inline uint32_t bitrev(uint32_t v, uint32_t bits)
{
    uint32_t r = 0u;
    for (uint32_t b = 0u; b < bits; b++) {
        r = (r << 1) | (v & 1u);
        v >>= 1;
    }
    return r;
}

static inline uint32_t log2u(uint32_t v)
{
    uint32_t b = 0u;
    while ((1u << b) < v) b++;
    return b;
}

// In-place radix-2 decimation-in-time FFT on data already in bit-reversed
// order. sign = -1 forward, +1 inverse (unscaled). Twiddles come from
// us_sincos_cyc of the exact fraction k / span, as on the GPU.
static void fft_radix2(float *d, uint32_t n, float sign)
{
    for (uint32_t half = 1u; half < n; half <<= 1) {
        uint32_t span = half << 1;
        float inv_span = 1.0f / (float)span;
        for (uint32_t k = 0u; k < half; k++) {
            float sn = 0.0f, cs = 0.0f;
            us_sincos_cyc(sign * ((float)k * inv_span), &sn, &cs);
            for (uint32_t b0 = k; b0 < n; b0 += span) {
                float *a = d + 2u * b0;
                float *b = d + 2u * (b0 + half);
                float tr = cs * b[0] - sn * b[1];
                float ti = cs * b[1] + sn * b[0];
                float ar = a[0], ai = a[1];
                a[0] = ar + tr;
                a[1] = ai + ti;
                b[0] = ar - tr;
                b[1] = ai - ti;
            }
        }
    }
}

typedef struct stolt_job {
    const float *rf;
    float *img;
    const bm_ultrasound_stolt_params *p;
    uint32_t f0, f1, parts, phase;
    float rho2;
    float *work;
    size_t work_stride;
    _Atomic uint32_t flags;
    us_cpu_stats part[BM_SME_MAX_THREADS];
} stolt_job;

static inline float stolt_cubic(const float *s, uint32_t n, int32_t i0, float f,
                                int comp)
{
    float wm = ((-0.5f * f + 1.0f) * f - 0.5f) * f;
    float w0 = (1.5f * f - 2.5f) * (f * f) + 1.0f;
    float w1 = ((-1.5f * f + 2.0f) * f + 0.5f) * f;
    float w2 = (0.5f * f - 0.5f) * (f * f);
    uint32_t m = n - 1u;
    float a = s[2u * ((uint32_t)(i0 - 1) & m) + (uint32_t)comp];
    float b = s[2u * ((uint32_t)i0 & m) + (uint32_t)comp];
    float c = s[2u * ((uint32_t)(i0 + 1) & m) + (uint32_t)comp];
    float d = s[2u * ((uint32_t)(i0 + 2) & m) + (uint32_t)comp];
    return ((wm * a + w0 * b) + w1 * c) + w2 * d;
}

static void stolt_part(void *arg, uint32_t idx)
{
    stolt_job *j = (stolt_job *)arg;
    const bm_ultrasound_stolt_params *p = j->p;
    const uint32_t nt = p->nt, nx = p->nx;
    const uint32_t lt = log2u(nt), lx = log2u(nx);
    float *w0 = j->work + (size_t)idx * j->work_stride;
    float *w1 = w0 + 2u * (nt > nx ? nt : nx);
    uint32_t fl = 0u;
    uint32_t lines = j->phase == 1u ? nx : nt;
    uint32_t a = 0u, b = 0u;
    chunk_of(j->f0 * lines, j->f1 * lines, j->parts, idx, &a, &b);
    us_cpu_stats st;
    memset(&st, 0, sizeof st);
    for (uint32_t li = a; li < b; li++) {
        uint32_t f = li / lines, line = li % lines;
        float *img_f = j->img + (size_t)f * nt * nx * 2u;
        if (j->phase == 0u) {
            const float *row = j->rf + ((size_t)f * nt + line) * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                float v = row[x];
                if (!isfinite(v)) fl |= US_ST_NONFINITE;
                uint32_t r = bitrev(x, lx);
                w0[2u * r] = v;
                w0[2u * r + 1u] = 0.0f;
            }
            fft_radix2(w0, nx, -1.0f);
            memcpy(img_f + (size_t)line * nx * 2u, w0, (size_t)nx * 8u);
        } else if (j->phase == 1u) {
            uint32_t kx = line;
            for (uint32_t t = 0u; t < nt; t++) {
                uint32_t r = bitrev(t, lt);
                w0[2u * r] = img_f[2u * ((size_t)t * nx + kx)];
                w0[2u * r + 1u] = img_f[2u * ((size_t)t * nx + kx) + 1u];
            }
            fft_radix2(w0, nt, -1.0f);
            float jx = (float)(kx < nx / 2u ? (int32_t)kx
                                            : (int32_t)kx - (int32_t)nx);
            float q = j->rho2 * (jx * jx);
            float lim = (float)(nt / 2u) - 1.0f;
            for (uint32_t m = 0u; m < nt; m++) {
                float mm = (float)(m < nt / 2u ? (int32_t)m
                                               : (int32_t)m - (int32_t)nt);
                float vr = 0.0f, vi = 0.0f;
                if (mm != 0.0f && mm * mm >= q) {
                    float bin = mm + q / mm;
                    if (fabsf(bin) <= lim) {
                        float fl0 = floorf(bin);
                        int32_t i0 = (int32_t)fl0;
                        float fr = bin - fl0;
                        if (p->interp == BM_ULTRASOUND_INTERP_CUBIC) {
                            vr = stolt_cubic(w0, nt, i0, fr, 0);
                            vi = stolt_cubic(w0, nt, i0, fr, 1);
                        } else {
                            uint32_t ia = (uint32_t)i0 & (nt - 1u);
                            uint32_t ib = (uint32_t)(i0 + 1) & (nt - 1u);
                            vr = w0[2u * ia] + fr * (w0[2u * ib] - w0[2u * ia]);
                            vi = w0[2u * ia + 1u] +
                                 fr * (w0[2u * ib + 1u] - w0[2u * ia + 1u]);
                        }
                        if ((p->flags & BM_ULTRASOUND_STOLT_FLAG_NO_JACOBIAN) ==
                            0u) {
                            float jac = 1.0f - q / (mm * mm);
                            vr = vr * jac;
                            vi = vi * jac;
                        }
                    }
                }
                uint32_t r = bitrev(m, lt);
                w1[2u * r] = vr;
                w1[2u * r + 1u] = vi;
            }
            fft_radix2(w1, nt, 1.0f);
            for (uint32_t t = 0u; t < nt; t++) {
                img_f[2u * ((size_t)t * nx + kx)] = w1[2u * t];
                img_f[2u * ((size_t)t * nx + kx) + 1u] = w1[2u * t + 1u];
            }
        } else {
            float *row = img_f + (size_t)line * nx * 2u;
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t r = bitrev(x, lx);
                w0[2u * r] = row[2u * x];
                w0[2u * r + 1u] = row[2u * x + 1u];
            }
            fft_radix2(w0, nx, 1.0f);
            float sc = 1.0f / ((float)nt * (float)nx);
            for (uint32_t x = 0u; x < nx; x++) {
                float vr = w0[2u * x] * sc, vi = w0[2u * x + 1u] * sc;
                row[2u * x] = vr;
                row[2u * x + 1u] = vi;
                if (!isfinite(vr) || !isfinite(vi)) fl |= US_ST_NONFINITE;
                stats_cplx(&st, vr, vi);
            }
        }
    }
    j->part[idx] = st;
    atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
}

US_HIDDEN bm_status bm_ultrasound_cpu_stolt_range(
    const float *rf, float *img, const bm_ultrasound_stolt_params *p,
    uint32_t f0, uint32_t f1, us_cpu_stats *out)
{
    us_cpu_stats tot;
    memset(&tot, 0, sizeof tot);
    if (f1 > f0) {
        stolt_job *j = (stolt_job *)calloc(1u, sizeof *j);
        if (j == NULL) return BM_ERR_MEMORY;
        j->rf = rf;
        j->img = img;
        j->p = p;
        j->f0 = f0;
        j->f1 = f1;
        j->rho2 = bm_ultrasound_stolt_rho2(p);
        uint32_t lines = (f1 - f0) * (p->nt < p->nx ? p->nt : p->nx);
        j->parts = resolve_threads(p->threads, lines);
        uint32_t mx = p->nt > p->nx ? p->nt : p->nx;
        j->work_stride = (size_t)mx * 4u;
        j->work = (float *)calloc((size_t)j->parts * j->work_stride,
                                  sizeof(float));
        if (j->work == NULL) {
            free(j);
            return BM_ERR_MEMORY;
        }
        atomic_init(&j->flags, 0u);
        for (uint32_t ph = 0u; ph < 3u; ph++) {
            j->phase = ph;
            if (j->parts == 1u) {
                stolt_part(j, 0u);
            } else {
                bm_sme_pool_run(stolt_part, j, j->parts);
            }
        }
        for (uint32_t t = 0u; t < j->parts; t++) stats_merge(&tot, &j->part[t]);
        uint32_t fl = atomic_load_explicit(&j->flags, memory_order_relaxed);
        free(j->work);
        free(j);
        bm_status st = flags_to_status(fl);
        if (st != BM_OK) return st;
    }
    if (out != NULL) *out = tot;
    return BM_OK;
}

bm_status bm_cpu_ultrasound_stolt_f32(const float *rf_in, float *img_out,
                                      const bm_ultrasound_stolt_params *params,
                                      bm_ultrasound_info *info)
{
    bm_status st = bm_ultrasound_stolt_params_check(params);
    if (st != BM_OK) return st;
    if (rf_in == NULL || img_out == NULL || !aligned4(rf_in) ||
        !aligned4(img_out)) {
        return BM_ERR_ARG;
    }
    const bm_ultrasound_stolt_params *p = params;
    size_t n = (size_t)p->n_frames * p->nt * p->nx;
    us_ptr_range ins[1] = {{rf_in, n * 4u}};
    us_ptr_range outs[1] = {{img_out, n * 8u}};
    if (any_overlap(outs, 1u, ins, 1u)) return BM_ERR_ARG;
    us_cpu_stats s;
    memset(&s, 0, sizeof s);
    st = bm_ultrasound_cpu_stolt_range(rf_in, img_out, p, 0u, p->n_frames, &s);
    if (st != BM_OK) return st;
    fill_info(info, &s, p->n_frames, 0u, n);
    return BM_OK;
}

// ===========================================================================
// 4. 2D nonlinear Westervelt propagation
// ===========================================================================

typedef struct wv_job {
    const bm_ultrasound_westervelt_params *p;
    const float *pm;
    const float *pc;
    float *pn;
    float k[8];
    uint32_t parts;
    _Atomic uint32_t flags;
    double esum[BM_SME_MAX_THREADS];
    const float *ea;
    const float *eb;
} wv_job;

// Value of field f (nz x nx) at (iz, ix) with antisymmetric ghosts: zero one
// cell past an edge, minus the mirrored edge cell two cells past.
static inline float wv_at(const float *f, uint32_t nx, uint32_t nz, int32_t iz,
                          int32_t ix)
{
    int32_t nxi = (int32_t)nx, nzi = (int32_t)nz;
    float sg = 1.0f;
    if (ix == -1 || ix == nxi || iz == -1 || iz == nzi) return 0.0f;
    if (ix == -2) {
        ix = 0;
        sg = -sg;
    } else if (ix == nxi + 1) {
        ix = nxi - 1;
        sg = -sg;
    }
    if (iz == -2) {
        iz = 0;
        sg = -sg;
    } else if (iz == nzi + 1) {
        iz = nzi - 1;
        sg = -sg;
    }
    float v = f[(size_t)iz * nx + (uint32_t)ix];
    return sg < 0.0f ? -v : v;
}

static inline float wv_lap(const float *f, uint32_t nx, uint32_t nz, int32_t iz,
                           int32_t ix, float inv12h2)
{
    float c = f[(size_t)iz * nx + (uint32_t)ix];
    float a1 = wv_at(f, nx, nz, iz, ix - 1), b1 = wv_at(f, nx, nz, iz, ix + 1);
    float a2 = wv_at(f, nx, nz, iz, ix - 2), b2 = wv_at(f, nx, nz, iz, ix + 2);
    float sx = (16.0f * (a1 + b1) - (a2 + b2)) - 30.0f * c;
    float u1 = wv_at(f, nx, nz, iz - 1, ix), d1 = wv_at(f, nx, nz, iz + 1, ix);
    float u2 = wv_at(f, nx, nz, iz - 2, ix), d2 = wv_at(f, nx, nz, iz + 2, ix);
    float sz = (16.0f * (u1 + d1) - (u2 + d2)) - 30.0f * c;
    return (sx + sz) * inv12h2;
}

static inline float wv_update(const float *k, float pv, float pmv, float lap,
                              float lapm, float g, int has_delta, uint32_t *fl)
{
    float v = (pv - pmv) * k[3];
    float acc = k[0] * lap;
    if (has_delta) {
        float lapv = (lap - lapm) * k[3];
        acc = acc + k[4] * lapv;
    }
    float den = 1.0f;
    if (k[1] != 0.0f) {
        acc = acc + k[1] * (v * v);
        den = 1.0f - k[1] * pv;
        if (!(den >= 0.5f)) *fl |= US_ST_RANGE;
    }
    float pt = acc / den;
    return g * ((2.0f * pv - g * pmv) + k[2] * pt);
}

static void wv_part(void *arg, uint32_t idx)
{
    wv_job *j = (wv_job *)arg;
    const bm_ultrasound_westervelt_params *p = j->p;
    const uint32_t nx = p->nx, nz = p->nz;
    uint32_t a = 0u, b = 0u;
    chunk_of(0u, nz, j->parts, idx, &a, &b);
    uint32_t fl = 0u;
    const int has_delta = p->delta != 0.0f;
    const uint32_t w = p->sponge_width;
    const float ss = p->sponge_strength;
    const float *k = j->k;
    for (uint32_t iz = a; iz < b; iz++) {
        uint32_t dzd = iz < nz - 1u - iz ? iz : nz - 1u - iz;
        float gz = us_sponge(dzd, w, ss);
        const float *rc = j->pc + (size_t)iz * nx;
        const float *rm = j->pm + (size_t)iz * nx;
        float *rn = j->pn + (size_t)iz * nx;
        const uint32_t lo = w > 2u ? w : 2u;
        int interior_z = iz >= 2u && iz + 2u < nz && gz == 1.0f;
        uint32_t ix = 0u;
        while (ix < nx) {
            if (interior_z && ix >= lo && ix + 4u + lo <= nx) {
                const float32x4_t c16 = vdupq_n_f32(16.0f);
                const float32x4_t c30 = vdupq_n_f32(30.0f);
                const float32x4_t ih = vdupq_n_f32(k[5]);
                float32x4_t c = vld1q_f32(rc + ix);
                float32x4_t sx = vsubq_f32(
                    vsubq_f32(vmulq_f32(c16, vaddq_f32(vld1q_f32(rc + ix - 1u),
                                                       vld1q_f32(rc + ix + 1u))),
                              vaddq_f32(vld1q_f32(rc + ix - 2u),
                                        vld1q_f32(rc + ix + 2u))),
                    vmulq_f32(c30, c));
                float32x4_t sz = vsubq_f32(
                    vsubq_f32(
                        vmulq_f32(c16, vaddq_f32(vld1q_f32(rc + ix - nx),
                                                 vld1q_f32(rc + ix + nx))),
                        vaddq_f32(vld1q_f32(rc + ix - 2u * nx),
                                  vld1q_f32(rc + ix + 2u * nx))),
                    vmulq_f32(c30, c));
                float32x4_t lap = vmulq_f32(vaddq_f32(sx, sz), ih);
                float32x4_t pmv = vld1q_f32(rm + ix);
                float32x4_t vv = vmulq_f32(vsubq_f32(c, pmv), vdupq_n_f32(k[3]));
                float32x4_t acc = vmulq_f32(vdupq_n_f32(k[0]), lap);
                if (has_delta) {
                    float32x4_t mx = vsubq_f32(
                        vsubq_f32(
                            vmulq_f32(c16, vaddq_f32(vld1q_f32(rm + ix - 1u),
                                                     vld1q_f32(rm + ix + 1u))),
                            vaddq_f32(vld1q_f32(rm + ix - 2u),
                                      vld1q_f32(rm + ix + 2u))),
                        vmulq_f32(c30, pmv));
                    float32x4_t mz = vsubq_f32(
                        vsubq_f32(
                            vmulq_f32(c16, vaddq_f32(vld1q_f32(rm + ix - nx),
                                                     vld1q_f32(rm + ix + nx))),
                            vaddq_f32(vld1q_f32(rm + ix - 2u * nx),
                                      vld1q_f32(rm + ix + 2u * nx))),
                        vmulq_f32(c30, pmv));
                    float32x4_t lapm = vmulq_f32(vaddq_f32(mx, mz), ih);
                    float32x4_t lapv =
                        vmulq_f32(vsubq_f32(lap, lapm), vdupq_n_f32(k[3]));
                    acc = vaddq_f32(acc, vmulq_f32(vdupq_n_f32(k[4]), lapv));
                }
                float32x4_t den = vdupq_n_f32(1.0f);
                if (k[1] != 0.0f) {
                    acc = vaddq_f32(acc, vmulq_f32(vdupq_n_f32(k[1]),
                                                   vmulq_f32(vv, vv)));
                    den = vsubq_f32(vdupq_n_f32(1.0f),
                                    vmulq_f32(vdupq_n_f32(k[1]), c));
                    uint32x4_t okd = vcgeq_f32(den, vdupq_n_f32(0.5f));
                    if (vminvq_u32(okd) == 0u) fl |= US_ST_RANGE;
                }
                float32x4_t pt = vdivq_f32(acc, den);
                float32x4_t one = vdupq_n_f32(1.0f);
                float32x4_t nv = vmulq_f32(
                    one, vaddq_f32(vsubq_f32(vmulq_f32(vdupq_n_f32(2.0f), c),
                                             vmulq_f32(one, pmv)),
                                   vmulq_f32(vdupq_n_f32(k[2]), pt)));
                vst1q_f32(rn + ix, nv);
                ix += 4u;
                continue;
            }
            uint32_t dxd = ix < nx - 1u - ix ? ix : nx - 1u - ix;
            float g = us_sponge(dxd, w, ss) * gz;
            float lap = wv_lap(j->pc, nx, nz, (int32_t)iz, (int32_t)ix, k[5]);
            float lapm = has_delta ? wv_lap(j->pm, nx, nz, (int32_t)iz,
                                            (int32_t)ix, k[5])
                                   : 0.0f;
            rn[ix] = wv_update(k, rc[ix], rm[ix], lap, lapm, g, has_delta, &fl);
            ix++;
        }
    }
    atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
}

static void wv_energy_part(void *arg, uint32_t idx)
{
    wv_job *j = (wv_job *)arg;
    const bm_ultrasound_westervelt_params *p = j->p;
    uint32_t a = 0u, b = 0u;
    chunk_of(0u, p->nz, j->parts, idx, &a, &b);
    double e = 0.0;
    for (uint32_t iz = a; iz < b; iz++) {
        for (uint32_t ix = 0u; ix < p->nx; ix++) {
            size_t o = (size_t)iz * p->nx + ix;
            double v = ((double)j->ea[o] - (double)j->eb[o]) * (double)j->k[3];
            double lap = (double)wv_lap(j->eb, p->nx, p->nz, (int32_t)iz,
                                        (int32_t)ix, j->k[5]);
            e += v * v * (double)j->k[6] - (double)j->ea[o] * lap;
        }
    }
    j->esum[idx] = e;
}

static double wv_energy(wv_job *j, const float *cur, const float *prev)
{
    j->ea = cur;
    j->eb = prev;
    if (j->parts == 1u) {
        wv_energy_part(j, 0u);
    } else {
        bm_sme_pool_run(wv_energy_part, j, j->parts);
    }
    double e = 0.0;
    for (uint32_t t = 0u; t < j->parts; t++) e += j->esum[t];
    return 0.5 * e * (double)j->k[7];
}

US_HIDDEN bm_status bm_ultrasound_cpu_westervelt_range(
    const float *p_in, const float *pprev_in, const uint32_t *src_idx,
    const float *src_sig, const uint32_t *sens_idx, float *p_out,
    float *pprev_out, float *trace_out, float *diag_out,
    const bm_ultrasound_westervelt_params *p, uint32_t f0, uint32_t f1,
    us_cpu_stats *out)
{
    us_cpu_stats tot;
    memset(&tot, 0, sizeof tot);
    if (f1 <= f0) {
        if (out != NULL) *out = tot;
        return BM_OK;
    }
    const size_t plane = (size_t)p->nz * p->nx;
    float *buf = (float *)malloc(3u * plane * sizeof(float));
    wv_job *j = (wv_job *)calloc(1u, sizeof *j);
    if (buf == NULL || j == NULL) {
        free(buf);
        free(j);
        return BM_ERR_MEMORY;
    }
    j->p = p;
    bm_ultrasound_wv_consts(p, j->k);
    j->parts = resolve_threads(p->threads, p->nz);
    atomic_init(&j->flags, 0u);
    for (uint32_t f = f0; f < f1; f++) {
        float *pm = buf, *pc = buf + plane, *pn = buf + 2u * plane;
        memcpy(pc, p_in + (size_t)f * plane, plane * sizeof(float));
        memcpy(pm, pprev_in ? pprev_in + (size_t)f * plane : pc,
               plane * sizeof(float));
        double e0 = wv_energy(j, pc, pm);
        for (uint32_t n = 0u; n < p->n_steps; n++) {
            if (trace_out != NULL) {
                for (uint32_t s = 0u; s < p->n_sensors; s++) {
                    float tv = pc[sens_idx[s]];
                    if (!isfinite(tv)) {
                        atomic_fetch_or_explicit(&j->flags, US_ST_NONFINITE,
                                                 memory_order_relaxed);
                    }
                    trace_out[((size_t)f * p->n_sensors + s) * p->n_steps + n] =
                        tv;
                }
            }
            j->pm = pm;
            j->pc = pc;
            j->pn = pn;
            if (j->parts == 1u) {
                wv_part(j, 0u);
            } else {
                bm_sme_pool_run(wv_part, j, j->parts);
            }
            for (uint32_t s = 0u; s < p->n_src; s++) {
                uint32_t c = src_idx[s];
                pn[c] = pn[c] + j->k[2] * src_sig[(size_t)s * p->n_steps + n];
            }
            float *t = pm;
            pm = pc;
            pc = pn;
            pn = t;
        }
        double e1 = wv_energy(j, pc, pm);
        float *po = p_out + (size_t)f * plane;
        memcpy(po, pc, plane * sizeof(float));
        if (pprev_out != NULL) {
            float *ppo = pprev_out + (size_t)f * plane;
            memcpy(ppo, pm, plane * sizeof(float));
            for (size_t i = 0u; i < plane; i++) {
                if (!isfinite(ppo[i])) {
                    atomic_fetch_or_explicit(&j->flags, US_ST_NONFINITE,
                                             memory_order_relaxed);
                }
            }
        }
        float pk = 0.0f;
        for (size_t i = 0u; i < plane; i++) {
            float v = po[i];
            if (!isfinite(v)) {
                atomic_fetch_or_explicit(&j->flags, US_ST_NONFINITE,
                                         memory_order_relaxed);
            }
            if (fabsf(v) > pk) pk = fabsf(v);
            stats_real(&tot, v);
        }
        float e1f = (float)e1, e0f = (float)e0;
        if (!isfinite(e1f) || !isfinite(e0f)) {
            atomic_fetch_or_explicit(&j->flags, US_ST_NONFINITE,
                                     memory_order_relaxed);
        }
        if (fabs(e1) > tot.aux) tot.aux = fabs(e1);
        if (diag_out != NULL) {
            float *dg = diag_out + (size_t)f * 4u;
            float ratio = e0f != 0.0f ? e1f / e0f : 0.0f;
            dg[0] = e1f;
            dg[1] = e0f;
            dg[2] = pk;
            dg[3] = ratio;
            if (!isfinite(ratio)) {
                atomic_fetch_or_explicit(&j->flags, US_ST_NONFINITE,
                                         memory_order_relaxed);
            }
        }
    }
    uint32_t fl = atomic_load_explicit(&j->flags, memory_order_relaxed);
    free(j);
    free(buf);
    bm_status st = flags_to_status(fl);
    if (st != BM_OK) return st;
    if (out != NULL) *out = tot;
    return BM_OK;
}

bm_status bm_cpu_ultrasound_westervelt_f32(
    const float *p_in, const float *pprev_in, const uint32_t *src_idx_in,
    const float *src_sig_in, const uint32_t *sens_idx_in, float *p_out,
    float *pprev_out, float *trace_out, float *diag_out,
    const bm_ultrasound_westervelt_params *params, bm_ultrasound_info *info)
{
    bm_status st = bm_ultrasound_westervelt_params_check(params);
    if (st != BM_OK) return st;
    const bm_ultrasound_westervelt_params *p = params;
    if (p_in == NULL || p_out == NULL ||
        (p->n_src > 0u && (src_idx_in == NULL || src_sig_in == NULL)) ||
        (p->n_sensors > 0u && sens_idx_in == NULL) ||
        (trace_out != NULL && p->n_sensors == 0u) || !aligned4(p_in) ||
        !aligned4(pprev_in) || !aligned4(src_idx_in) || !aligned4(src_sig_in) ||
        !aligned4(sens_idx_in) || !aligned4(p_out) || !aligned4(pprev_out) ||
        !aligned4(trace_out) || !aligned4(diag_out)) {
        return BM_ERR_ARG;
    }
    size_t field = (size_t)p->n_fields * p->nz * p->nx * 4u;
    us_ptr_range ins[5] = {
        {p_in, field},
        {pprev_in, pprev_in ? field : 0u},
        {src_idx_in, (size_t)p->n_src * 4u},
        {src_sig_in, (size_t)p->n_src * p->n_steps * 4u},
        {sens_idx_in, (size_t)p->n_sensors * 4u},
    };
    us_ptr_range outs[4] = {
        {p_out, field},
        {pprev_out, pprev_out ? field : 0u},
        {trace_out,
         trace_out ? (size_t)p->n_fields * p->n_sensors * p->n_steps * 4u : 0u},
        {diag_out, diag_out ? (size_t)p->n_fields * 16u : 0u},
    };
    if (any_overlap(outs, 4u, ins, 5u)) return BM_ERR_ARG;
    const uint32_t cells = p->nz * p->nx;
    for (uint32_t s = 0u; s < p->n_src; s++) {
        for (uint32_t n = 0u; n < p->n_steps; n++) {
            if (!isfinite(src_sig_in[(size_t)s * p->n_steps + n])) {
                return BM_ERR_NONFINITE;
            }
        }
    }
    for (uint32_t s = 0u; s < p->n_src; s++) {
        if (src_idx_in[s] >= cells) return BM_ERR_RANGE;
    }
    for (uint32_t s = 0u; s < p->n_sensors; s++) {
        if (sens_idx_in[s] >= cells) return BM_ERR_RANGE;
    }
    us_cpu_stats s;
    memset(&s, 0, sizeof s);
    st = bm_ultrasound_cpu_westervelt_range(
        p_in, pprev_in, src_idx_in, src_sig_in, sens_idx_in, p_out, pprev_out,
        trace_out, diag_out, p, 0u, p->n_fields, &s);
    if (st != BM_OK) return st;
    fill_info(info, &s, p->n_fields, p->n_steps,
              (size_t)p->n_fields * p->nz * p->nx);
    return BM_OK;
}

// ===========================================================================
// 5. Kasai color-flow Doppler
// ===========================================================================

typedef struct dop_job {
    const float *iq;
    float *vel;
    float *var;
    float *pow;
    float *rr;
    const bm_ultrasound_doppler_params *p;
    uint32_t r0, r1, parts, nb;
    float k[5];
    float basis[3u * BM_ULTRASOUND_DOP_MAX_PULSES];
    _Atomic uint32_t flags;
    us_cpu_stats part[BM_SME_MAX_THREADS];
} dop_job;

// Four pixels side by side in NEON registers; each pixel follows the scalar
// order of the GPU thread for that pixel.
static void dop_quad(const dop_job *j, uint32_t px, uint32_t width,
                     float *o_r0, float *o_r1r, float *o_r1i)
{
    const uint32_t np = j->p->n_pulses;
    const float *base[4];
    for (uint32_t l = 0u; l < 4u; l++) {
        uint32_t q = l < width ? px + l : px;
        base[l] = j->iq + (size_t)q * np * 2u;
    }
    float32x4_t cr[3], ci[3];
    for (uint32_t k = 0u; k < 3u; k++) {
        cr[k] = vdupq_n_f32(0.0f);
        ci[k] = vdupq_n_f32(0.0f);
    }
    for (uint32_t k = 0u; k < j->nb; k++) {
        const float *bk = j->basis + k * BM_ULTRASOUND_DOP_MAX_PULSES;
        float32x4_t sr = vdupq_n_f32(0.0f), si = vdupq_n_f32(0.0f);
        for (uint32_t n = 0u; n < np; n++) {
            float32x4_t zr = {base[0][2u * n], base[1][2u * n],
                              base[2][2u * n], base[3][2u * n]};
            float32x4_t zi = {base[0][2u * n + 1u], base[1][2u * n + 1u],
                              base[2][2u * n + 1u], base[3][2u * n + 1u]};
            float32x4_t bv = vdupq_n_f32(bk[n]);
            sr = vaddq_f32(sr, vmulq_f32(bv, zr));
            si = vaddq_f32(si, vmulq_f32(bv, zi));
        }
        cr[k] = sr;
        ci[k] = si;
    }
    float32x4_t r1r = vdupq_n_f32(0.0f), r1i = vdupq_n_f32(0.0f);
    float32x4_t sa = vdupq_n_f32(0.0f), sb = vdupq_n_f32(0.0f);
    float32x4_t pr = vdupq_n_f32(0.0f), pi = vdupq_n_f32(0.0f);
    for (uint32_t n = 0u; n < np; n++) {
        float32x4_t rr = {base[0][2u * n], base[1][2u * n], base[2][2u * n],
                          base[3][2u * n]};
        float32x4_t ri = {base[0][2u * n + 1u], base[1][2u * n + 1u],
                          base[2][2u * n + 1u], base[3][2u * n + 1u]};
        for (uint32_t k = 0u; k < j->nb; k++) {
            float32x4_t bv =
                vdupq_n_f32(j->basis[k * BM_ULTRASOUND_DOP_MAX_PULSES + n]);
            rr = vsubq_f32(rr, vmulq_f32(cr[k], bv));
            ri = vsubq_f32(ri, vmulq_f32(ci[k], bv));
        }
        float32x4_t mag = vaddq_f32(vmulq_f32(rr, rr), vmulq_f32(ri, ri));
        if (n > 0u) {
            r1r = vaddq_f32(r1r, vaddq_f32(vmulq_f32(rr, pr), vmulq_f32(ri, pi)));
            r1i = vaddq_f32(r1i, vsubq_f32(vmulq_f32(ri, pr), vmulq_f32(rr, pi)));
            sb = vaddq_f32(sb, mag);
        }
        if (n + 1u < np) sa = vaddq_f32(sa, mag);
        pr = rr;
        pi = ri;
    }
    float32x4_t r0 = vmulq_f32(vdupq_n_f32(0.5f), vaddq_f32(sa, sb));
    vst1q_f32(o_r0, r0);
    vst1q_f32(o_r1r, r1r);
    vst1q_f32(o_r1i, r1i);
}

static void dop_part(void *arg, uint32_t idx)
{
    dop_job *j = (dop_job *)arg;
    uint32_t a = 0u, b = 0u;
    chunk_of(j->r0, j->r1, j->parts, idx, &a, &b);
    us_cpu_stats st;
    memset(&st, 0, sizeof st);
    uint32_t fl = 0u;
    for (uint32_t px = a; px < b; px += 4u) {
        uint32_t width = b - px < 4u ? b - px : 4u;
        float r0[4] = {0.0f}, r1r[4] = {0.0f}, r1i[4] = {0.0f};
        dop_quad(j, px, width, r0, r1r, r1i);
        for (uint32_t l = 0u; l < width; l++) {
            uint32_t q = px + l;
            float m1 = us_cabs(r1r[l], r1i[l]);
            float ratio = r0[l] > 0.0f ? m1 / r0[l] : 0.0f;
            if (ratio > 1.0f) ratio = 1.0f;
            float v = j->k[0] * atan2f(r1i[l], r1r[l]);
            float var = j->k[1] * (1.0f - ratio);
            float pw = us_db_clamp(r0[l] * j->k[2], 1.0f, j->k[3], 10.0f);
            if (!(r0[l] > 0.0f)) st.aux_count++;
            j->vel[q] = v;
            if (j->var != NULL) j->var[q] = var;
            if (j->pow != NULL) j->pow[q] = pw;
            if (j->rr != NULL) {
                j->rr[4u * (size_t)q] = r0[l];
                j->rr[4u * (size_t)q + 1u] = r1r[l];
                j->rr[4u * (size_t)q + 2u] = r1i[l];
                j->rr[4u * (size_t)q + 3u] = ratio;
            }
            if (!isfinite(v) || !isfinite(var) || !isfinite(r0[l]) ||
                !isfinite(r1r[l]) || !isfinite(r1i[l]) || !isfinite(m1) ||
                (j->pow != NULL && !isfinite(pw))) {
                fl |= US_ST_NONFINITE;
            }
            if ((double)fabsf(v) > st.aux) st.aux = (double)fabsf(v);
            stats_real(&st, v);
        }
    }
    j->part[idx] = st;
    atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
}

US_HIDDEN bm_status bm_ultrasound_cpu_doppler_range(
    const float *iq, float *vel, float *var, float *pow, float *rr,
    const bm_ultrasound_doppler_params *p, uint32_t r0, uint32_t r1,
    us_cpu_stats *out)
{
    us_cpu_stats tot;
    memset(&tot, 0, sizeof tot);
    if (r1 > r0) {
        dop_job *j = (dop_job *)calloc(1u, sizeof *j);
        if (j == NULL) return BM_ERR_MEMORY;
        j->iq = iq;
        j->vel = vel;
        j->var = var;
        j->pow = pow;
        j->rr = rr;
        j->p = p;
        j->r0 = r0;
        j->r1 = r1;
        j->nb = bm_ultrasound_doppler_basis(p->n_pulses, p->wall, j->basis);
        bm_ultrasound_doppler_consts(p, j->k);
        uint32_t quads = (r1 - r0 + 3u) / 4u;
        j->parts = resolve_threads(p->threads, quads);
        atomic_init(&j->flags, 0u);
        if (j->parts == 1u) {
            dop_part(j, 0u);
        } else {
            bm_sme_pool_run(dop_part, j, j->parts);
        }
        for (uint32_t t = 0u; t < j->parts; t++) stats_merge(&tot, &j->part[t]);
        uint32_t fl = atomic_load_explicit(&j->flags, memory_order_relaxed);
        free(j);
        bm_status st = flags_to_status(fl);
        if (st != BM_OK) return st;
    }
    if (out != NULL) *out = tot;
    return BM_OK;
}

bm_status bm_cpu_ultrasound_doppler_f32(
    const float *iq_in, float *vel_out, float *var_out, float *pow_out,
    float *r_out, const bm_ultrasound_doppler_params *params,
    bm_ultrasound_info *info)
{
    bm_status st = bm_ultrasound_doppler_params_check(params);
    if (st != BM_OK) return st;
    if (iq_in == NULL || vel_out == NULL || !aligned4(iq_in) ||
        !aligned4(vel_out) || !aligned4(var_out) || !aligned4(pow_out) ||
        !aligned4(r_out)) {
        return BM_ERR_ARG;
    }
    const bm_ultrasound_doppler_params *p = params;
    size_t n = p->n_pix;
    us_ptr_range ins[1] = {{iq_in, n * p->n_pulses * 8u}};
    us_ptr_range outs[4] = {
        {vel_out, n * 4u},
        {var_out, var_out ? n * 4u : 0u},
        {pow_out, pow_out ? n * 4u : 0u},
        {r_out, r_out ? n * 16u : 0u},
    };
    if (any_overlap(outs, 4u, ins, 1u)) return BM_ERR_ARG;
    us_cpu_stats s;
    memset(&s, 0, sizeof s);
    st = bm_ultrasound_cpu_doppler_range(iq_in, vel_out, var_out, pow_out,
                                         r_out, p, 0u, p->n_pix, &s);
    if (st != BM_OK) return st;
    fill_info(info, &s, p->n_pix, 0u, n);
    return BM_OK;
}

// ===========================================================================
// 6. Photoacoustic back-projection and forward projection
// ===========================================================================

typedef struct pat_job {
    const float *in;
    const float *xy;
    const float *wt;
    float *out;
    const bm_ultrasound_pat_params *p;
    float *bsig;
    uint32_t r0, r1, parts, phase, bf0;
    float omega;
    float inv_c, inv_fs;
    _Atomic uint32_t flags;
    us_cpu_stats part[BM_SME_MAX_THREADS];
} pat_job;

static inline int pat_delay(const pat_job *j, float xf, float yf, uint32_t d,
                            float *f_out, uint32_t *i_out, uint32_t *fl)
{
    const bm_ultrasound_pat_params *p = j->p;
    float dxs = xf - j->xy[2u * d], dys = yf - j->xy[2u * d + 1u];
    float r = sqrtf(dxs * dxs + dys * dys);
    float s = (r * j->inv_c - p->t0) * p->fs;
    if (!isfinite(s)) {
        *fl |= US_ST_NONFINITE;
        return 0;
    }
    if (!(s >= 0.0f) || !(s < (float)(p->n_t - 1u))) return 0;
    float fl0 = floorf(s);
    *i_out = (uint32_t)fl0;
    *f_out = s - fl0;
    return 1;
}

static void pat_part(void *arg, uint32_t idx)
{
    pat_job *j = (pat_job *)arg;
    const bm_ultrasound_pat_params *p = j->p;
    us_cpu_stats st;
    memset(&st, 0, sizeof st);
    uint32_t fl = 0u;
    if (j->phase == 0u) {
        uint32_t nfr = (j->r1 - j->r0);
        uint32_t a = 0u, b = 0u;
        chunk_of(0u, nfr * p->n_sensors, j->parts, idx, &a, &b);
        for (uint32_t li = a; li < b; li++) {
            uint32_t fr = j->r0 + li / p->n_sensors, d = li % p->n_sensors;
            const float *y = j->in + ((size_t)fr * p->n_sensors + d) * p->n_t;
            float *bs = j->bsig + ((size_t)li) * p->n_t;
            uint32_t nt = p->n_t;
            for (uint32_t k = 0u; k < nt; k++) {
                float dy;
                if (k == 0u) {
                    dy = (y[1] - y[0]) * p->fs;
                } else if (k + 1u == nt) {
                    dy = (y[nt - 1u] - y[nt - 2u]) * p->fs;
                } else {
                    dy = (y[k + 1u] - y[k - 1u]) * (0.5f * p->fs);
                }
                float tk = p->t0 + (float)k * j->inv_fs;
                bs[k] = 2.0f * y[k] - (2.0f * tk) * dy;
            }
        }
        j->part[idx] = st;
        return;
    }
    if (p->mode == BM_ULTRASOUND_PAT_FORWARD) {
        uint32_t a = 0u, b = 0u;
        chunk_of(j->r0, j->r1, j->parts, idx, &a, &b);
        for (uint32_t row = a; row < b; row++) {
            uint32_t fr = row / p->n_sensors, d = row % p->n_sensors;
            float *tr = j->out + (size_t)row * p->n_t;
            memset(tr, 0, (size_t)p->n_t * sizeof(float));
            float wd = j->wt ? j->wt[d] : 1.0f;
            float sc = wd / j->omega;
            const float *img = j->in + (size_t)fr * p->ny * p->nx;
            for (uint32_t iy = 0u; iy < p->ny; iy++) {
                float yf = p->y0 + (float)iy * p->dy;
                for (uint32_t ix = 0u; ix < p->nx; ix++) {
                    float xf = p->x0 + (float)ix * p->dx;
                    float f = 0.0f;
                    uint32_t i0 = 0u;
                    if (!pat_delay(j, xf, yf, d, &f, &i0, &fl)) continue;
                    float v = sc * img[(size_t)iy * p->nx + ix];
                    tr[i0] = tr[i0] + v * (1.0f - f);
                    tr[i0 + 1u] = tr[i0 + 1u] + v * f;
                }
            }
            for (uint32_t k = 0u; k < p->n_t; k++) {
                if (!isfinite(tr[k])) fl |= US_ST_NONFINITE;
                stats_real(&st, tr[k]);
            }
        }
    } else {
        uint32_t a = 0u, b = 0u;
        chunk_of(j->r0, j->r1, j->parts, idx, &a, &b);
        int ubp = p->mode == BM_ULTRASOUND_PAT_UBP;
        for (uint32_t row = a; row < b; row++) {
            uint32_t fr = row / p->ny, iy = row % p->ny;
            float yf = p->y0 + (float)iy * p->dy;
            const float *sig =
                ubp ? j->bsig + (size_t)(fr - j->bf0) * p->n_sensors * p->n_t
                    : j->in + (size_t)fr * p->n_sensors * p->n_t;
            for (uint32_t ix = 0u; ix < p->nx; ix++) {
                float xf = p->x0 + (float)ix * p->dx;
                float acc = 0.0f;
                for (uint32_t d = 0u; d < p->n_sensors; d++) {
                    float f = 0.0f;
                    uint32_t i0 = 0u;
                    if (!pat_delay(j, xf, yf, d, &f, &i0, &fl)) continue;
                    const float *y = sig + (size_t)d * p->n_t;
                    float v = y[i0] + f * (y[i0 + 1u] - y[i0]);
                    float wd = j->wt ? j->wt[d] : 1.0f;
                    acc = acc + wd * v;
                }
                float o = acc / j->omega;
                j->out[(size_t)row * p->nx + ix] = o;
                if (!isfinite(o)) fl |= US_ST_NONFINITE;
                stats_real(&st, o);
            }
        }
    }
    st.aux = (double)j->omega;
    j->part[idx] = st;
    atomic_fetch_or_explicit(&j->flags, fl, memory_order_relaxed);
}

// Rows are frame-major image rows for back-projection and frame-major sensor
// traces for the forward projection.
US_HIDDEN bm_status bm_ultrasound_cpu_pat_range(
    const float *in, const float *xy, const float *wt, float *out,
    const bm_ultrasound_pat_params *p, uint32_t r0, uint32_t r1,
    us_cpu_stats *outst)
{
    us_cpu_stats tot;
    memset(&tot, 0, sizeof tot);
    if (r1 <= r0) {
        if (outst != NULL) *outst = tot;
        return BM_OK;
    }
    float omega = 0.0f;
    for (uint32_t d = 0u; d < p->n_sensors; d++) {
        omega = omega + (wt ? wt[d] : 1.0f);
    }
    if (!isfinite(omega)) return BM_ERR_NONFINITE;
    if (!(omega >= FLT_MIN)) return BM_ERR_RANGE;
    pat_job *j = (pat_job *)calloc(1u, sizeof *j);
    if (j == NULL) return BM_ERR_MEMORY;
    j->in = in;
    j->xy = xy;
    j->wt = wt;
    j->out = out;
    j->p = p;
    j->omega = omega;
    j->inv_c = (float)(1.0 / (double)p->c);
    j->inv_fs = (float)(1.0 / (double)p->fs);
    atomic_init(&j->flags, 0u);
    if (p->mode == BM_ULTRASOUND_PAT_UBP) {
        uint32_t fa = r0 / p->ny, fb = (r1 - 1u) / p->ny + 1u;
        size_t n = (size_t)(fb - fa) * p->n_sensors * p->n_t;
        j->bsig = (float *)malloc(n * sizeof(float));
        if (j->bsig == NULL) {
            free(j);
            return BM_ERR_MEMORY;
        }
        j->r0 = fa;
        j->r1 = fb;
        j->bf0 = fa;
        j->phase = 0u;
        j->parts = resolve_threads(p->threads, (fb - fa) * p->n_sensors);
        if (j->parts == 1u) {
            pat_part(j, 0u);
        } else {
            bm_sme_pool_run(pat_part, j, j->parts);
        }
    }
    j->r0 = r0;
    j->r1 = r1;
    j->phase = 1u;
    j->parts = resolve_threads(p->threads, r1 - r0);
    if (j->parts == 1u) {
        pat_part(j, 0u);
    } else {
        bm_sme_pool_run(pat_part, j, j->parts);
    }
    for (uint32_t t = 0u; t < j->parts; t++) stats_merge(&tot, &j->part[t]);
    uint32_t fl = atomic_load_explicit(&j->flags, memory_order_relaxed);
    free(j->bsig);
    free(j);
    bm_status st = flags_to_status(fl);
    if (st != BM_OK) return st;
    if (outst != NULL) *outst = tot;
    return BM_OK;
}

bm_status bm_cpu_ultrasound_pat_f32(const float *data_in,
                                    const float *sensor_xy_in,
                                    const float *weight_in, float *data_out,
                                    const bm_ultrasound_pat_params *params,
                                    bm_ultrasound_info *info)
{
    bm_status st = bm_ultrasound_pat_params_check(params);
    if (st != BM_OK) return st;
    if (data_in == NULL || sensor_xy_in == NULL || data_out == NULL ||
        !aligned4(data_in) || !aligned4(sensor_xy_in) || !aligned4(weight_in) ||
        !aligned4(data_out)) {
        return BM_ERR_ARG;
    }
    const bm_ultrasound_pat_params *p = params;
    const int fwd = p->mode == BM_ULTRASOUND_PAT_FORWARD;
    size_t n_sig = (size_t)p->n_frames * p->n_sensors * p->n_t;
    size_t n_img = (size_t)p->n_frames * p->ny * p->nx;
    us_ptr_range ins[3] = {
        {data_in, (fwd ? n_img : n_sig) * 4u},
        {sensor_xy_in, (size_t)p->n_sensors * 8u},
        {weight_in, weight_in ? (size_t)p->n_sensors * 4u : 0u},
    };
    us_ptr_range outs[1] = {{data_out, (fwd ? n_sig : n_img) * 4u}};
    if (any_overlap(outs, 1u, ins, 3u)) return BM_ERR_ARG;
    for (uint32_t d = 0u; d < p->n_sensors; d++) {
        if (!isfinite(sensor_xy_in[2u * d]) ||
            !isfinite(sensor_xy_in[2u * d + 1u]) ||
            (weight_in != NULL && !isfinite(weight_in[d]))) {
            return BM_ERR_NONFINITE;
        }
    }
    uint32_t rows = fwd ? p->n_frames * p->n_sensors : p->n_frames * p->ny;
    us_cpu_stats s;
    memset(&s, 0, sizeof s);
    st = bm_ultrasound_cpu_pat_range(data_in, sensor_xy_in, weight_in, data_out,
                                     p, 0u, rows, &s);
    if (st != BM_OK) return st;
    fill_info(info, &s, rows, 0u, fwd ? n_sig : n_img);
    return BM_OK;
}
