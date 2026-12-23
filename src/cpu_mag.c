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

#include <baremetal/mag.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computational Micromagnetics & Spintronics
// engine. Zero SVE outside streaming mode; zero Apple compute frameworks.

#define BM_MAG_HIDDEN __attribute__((visibility("hidden")))
#define BM_MAG_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define BM_MAG_ST_NONFINITE 1u
#define BM_MAG_ST_RANGE 2u
#define BM_MAG_ST_MEMORY 4u
#define BM_MAG_PI 3.14159265358979323846264338327950288
#define BM_MAG_TWO_PI 6.28318530717958647692528676655900577
#define BM_MAG_FOUR_PI 12.56637061435917295385057353311801154
#define BM_MAG_MAX_DEMAG_PADDED 8388608ull

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_mag_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_mag_pcores = 1u;

static void detect_mag_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_MAG_MAX_THREADS) cores = BM_MAG_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_mag_pcores = cores;
}

BM_MAG_HIDDEN uint32_t bm_mag_pcores(void)
{
    pthread_once(&g_mag_pcores_once, detect_mag_pcores);
    return g_mag_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_mag_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

typedef struct mag_pool_wrap {
    void (*fn)(void *, uint32_t, uint32_t);
    void *ctx;
    uint32_t parts;
} mag_pool_wrap;

static void mag_pool_tramp(void *raw, uint32_t idx)
{
    mag_pool_wrap *w = (mag_pool_wrap *)raw;
    w->fn(w->ctx, idx, w->parts);
}

static void mag_pool_run(void (*fn)(void *, uint32_t, uint32_t), void *ctx,
                         uint32_t parts)
{
    if (parts <= 1u) {
        fn(ctx, 0u, 1u);
        return;
    }
    mag_pool_wrap w = {fn, ctx, parts};
    bm_sme_pool_run(mag_pool_tramp, &w, parts);
}

#define MAG_TLS_SLOTS 16u

typedef struct mag_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} mag_tls_slot;

typedef struct mag_tls_pool {
    mag_tls_slot slots[MAG_TLS_SLOTS];
} mag_tls_pool;

static pthread_once_t g_mag_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_mag_tls_key;

static void mag_tls_destroy(void *p)
{
    mag_tls_pool *tp = (mag_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < MAG_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void mag_tls_key_init(void)
{
    pthread_key_create(&g_mag_tls_key, mag_tls_destroy);
}

static void *mag_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_mag_tls_once, mag_tls_key_init);
        mag_tls_pool *tp = (mag_tls_pool *)pthread_getspecific(g_mag_tls_key);
        if (tp == NULL) {
            tp = (mag_tls_pool *)calloc(1u, sizeof(mag_tls_pool));
            if (tp != NULL) pthread_setspecific(g_mag_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < MAG_TLS_SLOTS; i++) {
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

static void mag_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < MAG_TLS_SLOTS) {
        mag_tls_pool *tp = (mag_tls_pool *)pthread_getspecific(g_mag_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap, Safe Normalization, Derived-Product & Scaled SSQ Helpers
// ---------------------------------------------------------------------------

typedef struct mag_ptr_range {
    const void *ptr;
    size_t len;
} mag_ptr_range;

static inline int ptr_ranges_overlap(mag_ptr_range a, mag_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const mag_ptr_range *outs, size_t n_outs,
                              const mag_ptr_range *ins, size_t n_ins)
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
    if ((fl & BM_MAG_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & BM_MAG_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & BM_MAG_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

// Strictly guards derived positive products against BOTH underflow (== 0) AND
// overflow (+Inf where 1.0f / +Inf == 0.0f would pass isfinite).
static inline int check_pos_f32(float v)
{
    if (!isfinite(v) || !(v >= FLT_MIN)) return 0;
    float inv = 1.0f / v;
    return isfinite(inv) && inv > 0.0f;
}

static inline int safe_norm3_f(float x, float y, float z, float *ux, float *uy,
                               float *uz)
{
    if (!isfinite(x) || !isfinite(y) || !isfinite(z)) return -1;
    float ax = fabsf(x), ay = fabsf(y), az = fabsf(z);
    float mx = ax > ay ? ax : ay;
    if (az > mx) mx = az;
    if (!(mx > 0.0f)) return 0;
    float sx = x / mx, sy = y / mx, sz = z / mx;
    float sn = sqrtf(sx * sx + sy * sy + sz * sz);
    if (!isfinite(sn) || !(sn > 0.0f)) return -1;
    *ux = sx / sn;
    *uy = sy / sn;
    *uz = sz / sn;
    return 1;
}

static inline int safe_norm3_d(double x, double y, double z, double *ux,
                               double *uy, double *uz)
{
    if (!isfinite(x) || !isfinite(y) || !isfinite(z)) return -1;
    double ax = fabs(x), ay = fabs(y), az = fabs(z);
    double mx = ax > ay ? ax : ay;
    if (az > mx) mx = az;
    if (!(mx > 0.0)) return 0;
    double sx = x / mx, sy = y / mx, sz = z / mx;
    double sn = sqrt(sx * sx + sy * sy + sz * sz);
    if (!isfinite(sn) || !(sn > 0.0)) return -1;
    *ux = sx / sn;
    *uy = sy / sn;
    *uz = sz / sn;
    return 1;
}

static inline int fast_renorm3_f(float x, float y, float z, float *ux,
                                 float *uy, float *uz)
{
    float r2 = x * x + y * y + z * z;
    if (r2 >= 1e-12f && r2 <= 1e12f) {
        float n = sqrtf(r2);
        *ux = x / n;
        *uy = y / n;
        *uz = z / n;
        return 1;
    }
    return safe_norm3_f(x, y, z, ux, uy, uz);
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
    } else if (b_sc >= *sc) {
        double r = (*sc) / b_sc;
        *ss = b_ss + (*ss) * (r * r);
        *sc = b_sc;
    } else {
        double r = b_sc / (*sc);
        *ss += b_ss * (r * r);
    }
}

static inline double ssq_rms_d(double sc, double ss, size_t n)
{
    if (n == 0u || sc == 0.0 || !isfinite(sc) || !isfinite(ss)) return 0.0;
    return sc * sqrt(ss / (double)n);
}

static inline int neon_all_finite_f32(float32x4_t v)
{
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t bits = vreinterpretq_u32_f32(v);
    uint32x4_t inf_nan = vceqq_u32(vandq_u32(bits, exp_mask), exp_mask);
    return vmaxvq_u32(inf_nan) == 0u;
}

static uint32_t next_pow2_u32(uint32_t v)
{
    if (v <= 1u) return 1u;
    v--;
    v |= v >> 1u;
    v |= v >> 2u;
    v |= v >> 4u;
    v |= v >> 8u;
    v |= v >> 16u;
    return v + 1u;
}

BM_MAG_HIDDEN void bm_mag_demag_pad_dims(uint32_t nx, uint32_t ny, uint32_t nz,
                                         uint32_t *px_out, uint32_t *py_out,
                                         uint32_t *pz_out)
{
    if (nx == 1u && ny == 1u && nz == 1u) {
        *px_out = 1u;
        *py_out = 1u;
        *pz_out = 1u;
        return;
    }
    uint32_t px = next_pow2_u32(nx > 1u ? (2u * nx - 1u) : 1u);
    uint32_t py = next_pow2_u32(ny > 1u ? (2u * ny - 1u) : 1u);
    uint32_t pz = (nz <= 1u) ? 1u : next_pow2_u32(2u * nz - 1u);
    if (px < 4u) px = 4u;
    if (py < 4u) py = 4u;
    if (nz > 1u && pz < 4u) pz = 4u;
    *px_out = px;
    *py_out = py;
    *pz_out = pz;
}

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_mag_llg_params bm_mag_llg_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, uint32_t n_steps, float dx, float dt)
{
    bm_mag_llg_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.nz = nz == 0u ? 1u : nz;
    p.n_steps = n_steps;
    p.bc = BM_MAG_BC_NEUMANN;
    p.integrator = BM_MAG_INT_RK4;
    p.dx = dx;
    p.dy = dx;
    p.dz = dx;
    p.dt = dt;
    p.mu0 = BM_MAG_MU0;
    p.gamma = BM_MAG_GAMMA0;
    p.alpha = 0.05f;
    p.m_s = 8.0e5f;
    p.a_ex = 1.3e-11f;
    p.k_u = 0.0f;
    p.u_ani[2] = 1.0f;
    p.p_spin[2] = 1.0f;
    return p;
}

bm_mag_demag_params bm_mag_demag_params_default(
    uint32_t nx, uint32_t ny, uint32_t nz, float dx, float dy, float dz)
{
    bm_mag_demag_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.nz = nz == 0u ? 1u : nz;
    p.dx = dx;
    p.dy = dy;
    p.dz = dz;
    p.mu0 = BM_MAG_MU0;
    p.m_s = 8.0e5f;
    return p;
}

bm_mag_skyrmion_params bm_mag_skyrmion_params_default(
    uint32_t nx, uint32_t ny, uint32_t n_steps, float dx, float dt)
{
    bm_mag_skyrmion_params p;
    memset(&p, 0, sizeof p);
    p.nx = nx;
    p.ny = ny;
    p.n_steps = n_steps;
    p.dmi_type = BM_MAG_DMI_INTERFACIAL;
    p.bc = BM_MAG_BC_PERIODIC;
    p.integrator = BM_MAG_INT_RK4;
    p.dx = dx;
    p.dy = dx;
    p.thickness = 1.0e-9f;
    p.dt = dt;
    p.mu0 = BM_MAG_MU0;
    p.gamma = BM_MAG_GAMMA0;
    p.alpha = 0.3f;
    p.m_s = 5.8e5f;
    p.a_ex = 1.5e-11f;
    p.k_u = 8.0e5f;
    p.d_dmi = 3.0e-3f;
    p.h_ext[2] = 0.0f;
    p.j_dir[0] = 1.0f;
    return p;
}

bm_mag_hysteresis_params bm_mag_hysteresis_params_default(
    uint32_t n_grains, uint32_t n_field_steps, float h_max)
{
    bm_mag_hysteresis_params p;
    memset(&p, 0, sizeof p);
    p.n_grains = n_grains;
    p.n_field_steps = n_field_steps;
    p.max_iters = 64u;
    p.h_max = h_max;
    p.mu0 = BM_MAG_MU0;
    p.tol = 1e-6f;
    return p;
}

bm_mag_gneb_params bm_mag_gneb_params_default(
    uint32_t n_systems, uint32_t n_images, uint32_t n_spins, uint32_t n_iters)
{
    bm_mag_gneb_params p;
    memset(&p, 0, sizeof p);
    p.n_systems = n_systems;
    p.n_images = n_images;
    p.n_spins = n_spins;
    p.n_iters = n_iters;
    p.climbing_image = 1u;
    p.mu0 = BM_MAG_MU0;
    p.spring_k = 1.0f;
    p.step_size = 0.18f;
    p.damping = 0.20f;
    p.tol = 1e-5f;
    return p;
}

bm_mag_thermal_params bm_mag_thermal_params_default(
    uint32_t n_spins, uint32_t n_steps, float dt, uint64_t seed)
{
    bm_mag_thermal_params p;
    memset(&p, 0, sizeof p);
    p.n_spins = n_spins;
    p.n_steps = n_steps;
    p.seed = seed;
    p.dt = dt;
    p.mu0 = BM_MAG_MU0;
    p.gamma = BM_MAG_GAMMA0;
    p.k_b = BM_MAG_KB;
    p.alpha = 0.1f;
    p.k_u = 1.0e5f;
    p.m_s = 8.0e5f;
    p.vol = 1.0e-24f;
    p.temp_k = 300.0f;
    p.u_ani[2] = 1.0f;
    return p;
}

bm_status bm_mag_llg_params_check(const bm_mag_llg_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_MAG_MAX_THREADS ||
        (p->bc != BM_MAG_BC_NEUMANN && p->bc != BM_MAG_BC_PERIODIC) ||
        (p->integrator != BM_MAG_INT_RK4 && p->integrator != BM_MAG_INT_HEUN)) {
        return BM_ERR_ARG;
    }
    const float fs[21] = {p->dx,        p->dy,        p->dz,        p->dt,
                          p->mu0,       p->gamma,     p->alpha,     p->m_s,
                          p->a_ex,      p->k_u,       p->u_ani[0],  p->u_ani[1],
                          p->u_ani[2],  p->h_ext[0],  p->h_ext[1],  p->h_ext[2],
                          p->stt_dl,    p->stt_fl,    p->p_spin[0], p->p_spin[1],
                          p->p_spin[2]};
    for (size_t i = 0u; i < 21u; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->nx < 1u || p->nx > BM_MAG_MAX_LLG_XY || p->ny < 1u ||
        p->ny > BM_MAG_MAX_LLG_XY || p->nz < 1u || p->nz > BM_MAG_MAX_LLG_Z ||
        p->n_steps < 1u || p->n_steps > BM_MAG_MAX_LLG_STEPS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dx > 0.0f) || !(p->dy > 0.0f) || !(p->dz > 0.0f) ||
        !(p->dt > 0.0f) || !(p->mu0 > 0.0f) || !(p->gamma > 0.0f) ||
        p->alpha < 0.0f || !(p->m_s > 0.0f) || p->a_ex < 0.0f) {
        return BM_ERR_RANGE;
    }
    float mu0_ms = p->mu0 * p->m_s;
    float a2p1 = 1.0f + p->alpha * p->alpha;
    float gp = p->gamma / a2p1;
    float vol_cell =
        (float)((double)p->dx * (double)p->dy * (double)p->dz);
    if (!check_pos_f32(mu0_ms) || !check_pos_f32(a2p1) || !check_pos_f32(gp) ||
        !check_pos_f32(vol_cell) || !isfinite(gp * p->dt)) {
        return BM_ERR_RANGE;
    }
    if (p->a_ex > 0.0f) {
        float c_ex = (2.0f * p->a_ex) / mu0_ms;
        float dx2 = p->dx * p->dx, dy2 = p->dy * p->dy, dz2 = p->dz * p->dz;
        if (!isfinite(c_ex) || !check_pos_f32(dx2) || !check_pos_f32(dy2) ||
            !check_pos_f32(dz2) || !isfinite(c_ex / dx2) ||
            !isfinite(c_ex / dy2) || !isfinite(c_ex / dz2)) {
            return BM_ERR_RANGE;
        }
    }
    if (p->k_u != 0.0f) {
        float ux, uy, uz;
        if (safe_norm3_f(p->u_ani[0], p->u_ani[1], p->u_ani[2], &ux, &uy,
                         &uz) <= 0) {
            return BM_ERR_RANGE;
        }
        float c_ani = (2.0f * p->k_u) / mu0_ms;
        if (!isfinite(c_ani)) return BM_ERR_RANGE;
    }
    if (p->stt_dl != 0.0f || p->stt_fl != 0.0f) {
        float px, py, pz;
        if (safe_norm3_f(p->p_spin[0], p->p_spin[1], p->p_spin[2], &px, &py,
                         &pz) <= 0) {
            return BM_ERR_RANGE;
        }
        float sdl = p->stt_dl - p->alpha * p->stt_fl;
        float sfl = p->stt_fl + p->alpha * p->stt_dl;
        if (!isfinite(sdl) || !isfinite(sfl) || !isfinite(gp * sdl) ||
            !isfinite(gp * sfl)) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t vox = (uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz;
    if (vox * 3ull * sizeof(float) > (uint64_t)UINT32_MAX ||
        vox * 24ull * sizeof(float) > BM_MAG_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mag_demag_params_check(const bm_mag_demag_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_MAG_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dx) || !isfinite(p->dy) || !isfinite(p->dz) ||
        !isfinite(p->mu0) || !isfinite(p->m_s)) {
        return BM_ERR_NONFINITE;
    }
    if (p->nx < 1u || p->nx > BM_MAG_MAX_DEMAG_XY || p->ny < 1u ||
        p->ny > BM_MAG_MAX_DEMAG_XY || p->nz < 1u ||
        p->nz > BM_MAG_MAX_DEMAG_Z) {
        return BM_ERR_RANGE;
    }
    if (!(p->dx > 0.0f) || !(p->dy > 0.0f) || !(p->dz > 0.0f) ||
        !(p->mu0 > 0.0f) || !(p->m_s > 0.0f)) {
        return BM_ERR_RANGE;
    }
    float mu0_ms = p->mu0 * p->m_s;
    float vol_cell =
        (float)((double)p->dx * (double)p->dy * (double)p->dz);
    if (!check_pos_f32(mu0_ms) || !check_pos_f32(vol_cell)) {
        return BM_ERR_RANGE;
    }
    float lmax = fmaxf(p->dx, fmaxf(p->dy, p->dz));
    if (!(p->dx / lmax > 1e-6f) || !(p->dy / lmax > 1e-6f) ||
        !(p->dz / lmax > 1e-6f)) {
        return BM_ERR_RANGE;
    }
    uint32_t px, py, pz;
    bm_mag_demag_pad_dims(p->nx, p->ny, p->nz, &px, &py, &pz);
    uint64_t pad_vox = (uint64_t)px * (uint64_t)py * (uint64_t)pz;
    if (pad_vox > BM_MAG_MAX_DEMAG_PADDED) return BM_ERR_RANGE;
    float scale_ms = (float)((double)p->m_s / (double)pad_vox);
    if (!check_pos_f32(scale_ms)) return BM_ERR_RANGE;
    uint64_t vox = (uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz;
    if (vox * 3ull * sizeof(float) > (uint64_t)UINT32_MAX) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_mag_skyrmion_params_check(const bm_mag_skyrmion_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_MAG_MAX_THREADS ||
        (p->dmi_type != BM_MAG_DMI_INTERFACIAL &&
         p->dmi_type != BM_MAG_DMI_BULK) ||
        (p->bc != BM_MAG_BC_NEUMANN && p->bc != BM_MAG_BC_PERIODIC) ||
        (p->integrator != BM_MAG_INT_RK4 && p->integrator != BM_MAG_INT_HEUN)) {
        return BM_ERR_ARG;
    }
    const float fs[21] = {p->dx,       p->dy,       p->thickness, p->dt,
                          p->mu0,      p->gamma,    p->alpha,     p->m_s,
                          p->a_ex,     p->k_u,      p->d_dmi,     p->h_ext[0],
                          p->h_ext[1], p->h_ext[2], p->sot_dl,    p->sot_fl,
                          p->j_dir[0], p->j_dir[1], p->u_zl[0],   p->u_zl[1],
                          p->beta_zl};
    for (size_t i = 0u; i < 21u; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->nx < 4u || p->nx > BM_MAG_MAX_SKYRMION_XY || p->ny < 4u ||
        p->ny > BM_MAG_MAX_SKYRMION_XY || p->n_steps < 1u ||
        p->n_steps > BM_MAG_MAX_SKYRMION_STEPS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dx > 0.0f) || !(p->dy > 0.0f) || !(p->thickness > 0.0f) ||
        !(p->dt > 0.0f) || !(p->mu0 > 0.0f) || !(p->gamma > 0.0f) ||
        p->alpha < 0.0f || !(p->m_s > 0.0f) || p->a_ex < 0.0f) {
        return BM_ERR_RANGE;
    }
    float mu0_ms = p->mu0 * p->m_s;
    float a2p1 = 1.0f + p->alpha * p->alpha;
    float gp = p->gamma / a2p1;
    float vol_cell =
        (float)((double)p->dx * (double)p->dy * (double)p->thickness);
    if (!check_pos_f32(mu0_ms) || !check_pos_f32(a2p1) || !check_pos_f32(gp) ||
        !check_pos_f32(vol_cell) || !isfinite(gp * p->dt)) {
        return BM_ERR_RANGE;
    }
    if (p->a_ex > 0.0f) {
        float c_ex = (2.0f * p->a_ex) / mu0_ms;
        float dx2 = p->dx * p->dx, dy2 = p->dy * p->dy;
        if (!isfinite(c_ex) || !check_pos_f32(dx2) || !check_pos_f32(dy2) ||
            !isfinite(c_ex / dx2) || !isfinite(c_ex / dy2)) {
            return BM_ERR_RANGE;
        }
    }
    if (p->k_u != 0.0f) {
        if (!isfinite((2.0f * p->k_u) / mu0_ms)) return BM_ERR_RANGE;
    }
    if (p->d_dmi != 0.0f) {
        float c_dmi = (2.0f * p->d_dmi) / mu0_ms;
        if (!isfinite(c_dmi) || !isfinite(c_dmi / p->dx) ||
            !isfinite(c_dmi / p->dy)) {
            return BM_ERR_RANGE;
        }
    }
    if (p->sot_dl != 0.0f || p->sot_fl != 0.0f) {
        float jx, jy, jz;
        if (safe_norm3_f(p->j_dir[0], p->j_dir[1], 0.0f, &jx, &jy, &jz) <= 0) {
            return BM_ERR_RANGE;
        }
        float sdl = p->sot_dl - p->alpha * p->sot_fl;
        float sfl = p->sot_fl + p->alpha * p->sot_dl;
        if (!isfinite(sdl) || !isfinite(sfl) || !isfinite(gp * sdl) ||
            !isfinite(gp * sfl)) {
            return BM_ERR_RANGE;
        }
    }
    if (p->u_zl[0] != 0.0f || p->u_zl[1] != 0.0f) {
        float ab = 1.0f + p->alpha * p->beta_zl;
        float ba = p->beta_zl - p->alpha;
        if (!isfinite(ab / a2p1) || !isfinite(ba / a2p1) ||
            !isfinite(p->u_zl[0] / p->dx) || !isfinite(p->u_zl[1] / p->dy)) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t n = (uint64_t)p->nx * (uint64_t)p->ny;
    if (n * 3ull * sizeof(float) > (uint64_t)UINT32_MAX ||
        n * 24ull * sizeof(float) > BM_MAG_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mag_hysteresis_params_check(const bm_mag_hysteresis_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_MAG_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->h_max) || !isfinite(p->mu0) || !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (p->n_grains < 1u || p->n_field_steps < 4u ||
        p->n_field_steps > BM_MAG_MAX_HYST_STEPS || p->max_iters < 8u ||
        p->max_iters > 256u) {
        return BM_ERR_RANGE;
    }
    if (!check_pos_f32(p->h_max) || !check_pos_f32(p->mu0) ||
        !(p->tol > 0.0f)) {
        return BM_ERR_RANGE;
    }
    uint64_t loop_floats =
        (uint64_t)p->n_grains * 2ull * (uint64_t)p->n_field_steps;
    if (loop_floats * sizeof(float) > (uint64_t)UINT32_MAX ||
        loop_floats * 2ull * sizeof(float) > BM_MAG_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mag_gneb_params_check(const bm_mag_gneb_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_MAG_MAX_THREADS ||
        p->climbing_image > 1u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->mu0) || !isfinite(p->spring_k) ||
        !isfinite(p->step_size) || !isfinite(p->damping) || !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (p->n_systems < 1u || p->n_images < 3u ||
        p->n_images > BM_MAG_MAX_GNEB_IMAGES || p->n_spins < 1u ||
        p->n_spins > BM_MAG_MAX_GNEB_SPINS || p->n_iters < 1u ||
        p->n_iters > BM_MAG_MAX_GNEB_ITERS) {
        return BM_ERR_RANGE;
    }
    if (!check_pos_f32(p->mu0) || !(p->spring_k > 0.0f) ||
        !(p->step_size > 0.0f) || p->step_size > 1.0f || !(p->damping > 0.0f) ||
        p->damping > 1.0f || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    uint64_t path_floats = (uint64_t)p->n_systems * (uint64_t)p->n_images *
                           (uint64_t)p->n_spins * 3ull;
    if (path_floats * sizeof(float) > (uint64_t)UINT32_MAX ||
        path_floats * 4ull * sizeof(float) > BM_MAG_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mag_thermal_params_check(const bm_mag_thermal_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_MAG_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    const float fs[15] = {p->dt,       p->mu0,      p->gamma,    p->k_b,
                          p->alpha,    p->k_u,      p->m_s,      p->vol,
                          p->temp_k,   p->u_ani[0], p->u_ani[1], p->u_ani[2],
                          p->h_ext[0], p->h_ext[1], p->h_ext[2]};
    for (size_t i = 0u; i < 15u; i++) {
        if (!isfinite(fs[i])) return BM_ERR_NONFINITE;
    }
    if (p->n_spins < 1u || p->n_steps < 1u ||
        p->n_steps > BM_MAG_MAX_THERMAL_STEPS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dt > 0.0f) || !(p->mu0 > 0.0f) || !(p->gamma > 0.0f) ||
        !(p->k_b > 0.0f) || p->alpha < 0.0f || !(p->m_s > 0.0f) ||
        !(p->vol > 0.0f) || p->temp_k < 0.0f) {
        return BM_ERR_RANGE;
    }
    float ux, uy, uz;
    if (safe_norm3_f(p->u_ani[0], p->u_ani[1], p->u_ani[2], &ux, &uy, &uz) <=
        0) {
        return BM_ERR_RANGE;
    }
    float mu0_ms = p->mu0 * p->m_s;
    float a2p1 = 1.0f + p->alpha * p->alpha;
    float gp = p->gamma / a2p1;
    float gam_dt = p->gamma * p->dt;
    if (!check_pos_f32(mu0_ms) || !check_pos_f32(a2p1) || !check_pos_f32(gp) ||
        !check_pos_f32(gam_dt)) {
        return BM_ERR_RANGE;
    }
    if (p->k_u != 0.0f && !isfinite((2.0f * p->k_u) / mu0_ms)) {
        return BM_ERR_RANGE;
    }
    if (p->temp_k > 0.0f && p->alpha > 0.0f) {
        float kb_v = p->k_b / p->vol;
        float kbt_v = kb_v * p->temp_k;
        float var_th = ((2.0f * p->alpha) * (kbt_v / mu0_ms)) / gam_dt;
        if (!isfinite(kb_v) || !isfinite(kbt_v) || !isfinite(var_th) ||
            var_th < 0.0f || !isfinite(sqrtf(var_th))) {
            return BM_ERR_RANGE;
        }
    }
    uint64_t spin_bytes = (uint64_t)p->n_spins * 8ull * sizeof(float);
    if (spin_bytes > (uint64_t)UINT32_MAX ||
        spin_bytes * 4ull > BM_MAG_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: 2D/3D LLG + Slonczewski STT Dynamics (10-Core ARM64 NEON)
// ---------------------------------------------------------------------------

typedef struct llg_stage_ctx {
    const float *m_src;
    const float *m_cur;
    float *m_acc;
    float *m_dst;
    const float *h_ext_in;
    const float *p_spin_in;
    uint32_t nx, ny, nz;
    bm_mag_bc bc;
    float c_ex_x, c_ex_y, c_ex_z;
    float c_ani, ux, uy, uz;
    float hx0, hy0, hz0;
    float gp, alpha;
    float stt_c_dl, stt_c_fl, px0, py0, pz0;
    int has_ex, has_ani, has_stt;
    float dt_stage, dt_acc;
    int stage_mode; // 0: init acc+dst, 1: mid acc+dst, 2: final renorm->dst
    _Atomic uint32_t flags;
} llg_stage_ctx;

static void llg_stage_worker(void *raw, uint32_t part, uint32_t parts)
{
    llg_stage_ctx *c = (llg_stage_ctx *)raw;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const size_t plane = (size_t)nx * ny;
    const size_t vox = plane * nz;
    const uint32_t rows = ny * nz;
    const uint32_t r0 = (uint32_t)(((uint64_t)rows * part) / parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)rows * (part + 1u)) / parts);
    const float *sx = c->m_src, *sy = c->m_src + vox, *sz = c->m_src + 2u * vox;
    const float *cx = c->m_cur, *cy = c->m_cur + vox, *cz = c->m_cur + 2u * vox;
    float *ax = c->m_acc, *ay = c->m_acc + vox, *az = c->m_acc + 2u * vox;
    float *dx = c->m_dst, *dy = c->m_dst + vox, *dz = c->m_dst + 2u * vox;
    const int periodic = (c->bc == BM_MAG_BC_PERIODIC);
    uint32_t lfl = 0u;

    for (uint32_t row = r0; row < r1; row++) {
        const uint32_t z = row / ny;
        const uint32_t y = row - z * ny;
        const uint32_t ym = y > 0u ? (y - 1u) : (periodic ? ny - 1u : 0u);
        const uint32_t yp = (y + 1u < ny) ? (y + 1u) : (periodic ? 0u : ny - 1u);
        const uint32_t zm = z > 0u ? (z - 1u) : (periodic ? nz - 1u : 0u);
        const uint32_t zp = (z + 1u < nz) ? (z + 1u) : (periodic ? 0u : nz - 1u);
        const size_t base = (size_t)z * plane + (size_t)y * nx;
        const size_t base_ym = (size_t)z * plane + (size_t)ym * nx;
        const size_t base_yp = (size_t)z * plane + (size_t)yp * nx;
        const size_t base_zm = (size_t)zm * plane + (size_t)y * nx;
        const size_t base_zp = (size_t)zp * plane + (size_t)y * nx;

        uint32_t x = 0u;
        // Interior 4-wide ARM64 NEON path for x in [1, nx - 5]
        if (nx >= 6u) {
            x = 1u;
            const float32x4_t v_cex = vdupq_n_f32(c->c_ex_x);
            const float32x4_t v_cey = vdupq_n_f32(c->c_ex_y);
            const float32x4_t v_cez = vdupq_n_f32(c->c_ex_z);
            const float32x4_t v_two = vdupq_n_f32(2.0f);
            const float32x4_t v_cani = vdupq_n_f32(c->c_ani);
            const float32x4_t v_ux = vdupq_n_f32(c->ux);
            const float32x4_t v_uy = vdupq_n_f32(c->uy);
            const float32x4_t v_uz = vdupq_n_f32(c->uz);
            const float32x4_t v_gp = vdupq_n_f32(c->gp);
            const float32x4_t v_al = vdupq_n_f32(c->alpha);
            const float32x4_t v_dts = vdupq_n_f32(c->dt_stage);
            const float32x4_t v_dta = vdupq_n_f32(c->dt_acc);
            const float32x4_t v_cdl = vdupq_n_f32(c->stt_c_dl);
            const float32x4_t v_cfl = vdupq_n_f32(c->stt_c_fl);

            for (; x + 4u <= nx - 1u; x += 4u) {
                const size_t idx = base + x;
                float32x4_t mx = vld1q_f32(sx + idx);
                float32x4_t my = vld1q_f32(sy + idx);
                float32x4_t mz = vld1q_f32(sz + idx);

                float32x4_t hx = c->h_ext_in != NULL
                                     ? vld1q_f32(c->h_ext_in + idx)
                                     : vdupq_n_f32(c->hx0);
                float32x4_t hy = c->h_ext_in != NULL
                                     ? vld1q_f32(c->h_ext_in + vox + idx)
                                     : vdupq_n_f32(c->hy0);
                float32x4_t hz = c->h_ext_in != NULL
                                     ? vld1q_f32(c->h_ext_in + 2u * vox + idx)
                                     : vdupq_n_f32(c->hz0);

                if (c->has_ex) {
                    float32x4_t lx = vsubq_f32(
                        vaddq_f32(vld1q_f32(sx + idx - 1u),
                                  vld1q_f32(sx + idx + 1u)),
                        vmulq_f32(v_two, mx));
                    float32x4_t ly = vsubq_f32(
                        vaddq_f32(vld1q_f32(sy + idx - 1u),
                                  vld1q_f32(sy + idx + 1u)),
                        vmulq_f32(v_two, my));
                    float32x4_t lz = vsubq_f32(
                        vaddq_f32(vld1q_f32(sz + idx - 1u),
                                  vld1q_f32(sz + idx + 1u)),
                        vmulq_f32(v_two, mz));
                    hx = vfmaq_f32(hx, v_cex, lx);
                    hy = vfmaq_f32(hy, v_cex, ly);
                    hz = vfmaq_f32(hz, v_cex, lz);

                    if (ny > 1u) {
                        float32x4_t dyx = vsubq_f32(
                            vaddq_f32(vld1q_f32(sx + base_ym + x),
                                      vld1q_f32(sx + base_yp + x)),
                            vmulq_f32(v_two, mx));
                        float32x4_t dyy = vsubq_f32(
                            vaddq_f32(vld1q_f32(sy + base_ym + x),
                                      vld1q_f32(sy + base_yp + x)),
                            vmulq_f32(v_two, my));
                        float32x4_t dyz = vsubq_f32(
                            vaddq_f32(vld1q_f32(sz + base_ym + x),
                                      vld1q_f32(sz + base_yp + x)),
                            vmulq_f32(v_two, mz));
                        hx = vfmaq_f32(hx, v_cey, dyx);
                        hy = vfmaq_f32(hy, v_cey, dyy);
                        hz = vfmaq_f32(hz, v_cey, dyz);
                    }
                    if (nz > 1u) {
                        float32x4_t dzx = vsubq_f32(
                            vaddq_f32(vld1q_f32(sx + base_zm + x),
                                      vld1q_f32(sx + base_zp + x)),
                            vmulq_f32(v_two, mx));
                        float32x4_t dzy = vsubq_f32(
                            vaddq_f32(vld1q_f32(sy + base_zm + x),
                                      vld1q_f32(sy + base_zp + x)),
                            vmulq_f32(v_two, my));
                        float32x4_t dzz = vsubq_f32(
                            vaddq_f32(vld1q_f32(sz + base_zm + x),
                                      vld1q_f32(sz + base_zp + x)),
                            vmulq_f32(v_two, mz));
                        hx = vfmaq_f32(hx, v_cez, dzx);
                        hy = vfmaq_f32(hy, v_cez, dzy);
                        hz = vfmaq_f32(hz, v_cez, dzz);
                    }
                }
                if (c->has_ani) {
                    float32x4_t md = vfmaq_f32(
                        vfmaq_f32(vmulq_f32(mx, v_ux), my, v_uy), mz, v_uz);
                    float32x4_t sc = vmulq_f32(v_cani, md);
                    hx = vfmaq_f32(hx, sc, v_ux);
                    hy = vfmaq_f32(hy, sc, v_uy);
                    hz = vfmaq_f32(hz, sc, v_uz);
                }

                // c1 = m x H, c2 = m x c1
                float32x4_t c1x = vfmsq_f32(vmulq_f32(my, hz), mz, hy);
                float32x4_t c1y = vfmsq_f32(vmulq_f32(mz, hx), mx, hz);
                float32x4_t c1z = vfmsq_f32(vmulq_f32(mx, hy), my, hx);
                float32x4_t c2x = vfmsq_f32(vmulq_f32(my, c1z), mz, c1y);
                float32x4_t c2y = vfmsq_f32(vmulq_f32(mz, c1x), mx, c1z);
                float32x4_t c2z = vfmsq_f32(vmulq_f32(mx, c1y), my, c1x);

                float32x4_t kx = vnegq_f32(vmulq_f32(v_gp, vfmaq_f32(c1x, v_al, c2x)));
                float32x4_t ky = vnegq_f32(vmulq_f32(v_gp, vfmaq_f32(c1y, v_al, c2y)));
                float32x4_t kz = vnegq_f32(vmulq_f32(v_gp, vfmaq_f32(c1z, v_al, c2z)));

                if (c->has_stt) {
                    float32x4_t px = c->p_spin_in != NULL
                                         ? vld1q_f32(c->p_spin_in + idx)
                                         : vdupq_n_f32(c->px0);
                    float32x4_t py = c->p_spin_in != NULL
                                         ? vld1q_f32(c->p_spin_in + vox + idx)
                                         : vdupq_n_f32(c->py0);
                    float32x4_t pz =
                        c->p_spin_in != NULL
                            ? vld1q_f32(c->p_spin_in + 2u * vox + idx)
                            : vdupq_n_f32(c->pz0);
                    float32x4_t q1x = vfmsq_f32(vmulq_f32(my, pz), mz, py);
                    float32x4_t q1y = vfmsq_f32(vmulq_f32(mz, px), mx, pz);
                    float32x4_t q1z = vfmsq_f32(vmulq_f32(mx, py), my, px);
                    float32x4_t q2x = vfmsq_f32(vmulq_f32(my, q1z), mz, q1y);
                    float32x4_t q2y = vfmsq_f32(vmulq_f32(mz, q1x), mx, q1z);
                    float32x4_t q2z = vfmsq_f32(vmulq_f32(mx, q1y), my, q1x);
                    kx = vfmaq_f32(vfmsq_f32(kx, v_cfl, q1x), v_cdl, q2x);
                    ky = vfmaq_f32(vfmsq_f32(ky, v_cfl, q1y), v_cdl, q2y);
                    kz = vfmaq_f32(vfmsq_f32(kz, v_cfl, q1z), v_cdl, q2z);
                }

                if (!neon_all_finite_f32(kx) || !neon_all_finite_f32(ky) ||
                    !neon_all_finite_f32(kz)) {
                    lfl |= BM_MAG_ST_NONFINITE;
                }

                if (c->stage_mode == 0) {
                    vst1q_f32(ax + idx, vfmaq_f32(mx, v_dta, kx));
                    vst1q_f32(ay + idx, vfmaq_f32(my, v_dta, ky));
                    vst1q_f32(az + idx, vfmaq_f32(mz, v_dta, kz));
                    vst1q_f32(dx + idx, vfmaq_f32(mx, v_dts, kx));
                    vst1q_f32(dy + idx, vfmaq_f32(my, v_dts, ky));
                    vst1q_f32(dz + idx, vfmaq_f32(mz, v_dts, kz));
                } else if (c->stage_mode == 1) {
                    float32x4_t m0x = vld1q_f32(cx + idx);
                    float32x4_t m0y = vld1q_f32(cy + idx);
                    float32x4_t m0z = vld1q_f32(cz + idx);
                    vst1q_f32(ax + idx,
                              vfmaq_f32(vld1q_f32(ax + idx), v_dta, kx));
                    vst1q_f32(ay + idx,
                              vfmaq_f32(vld1q_f32(ay + idx), v_dta, ky));
                    vst1q_f32(az + idx,
                              vfmaq_f32(vld1q_f32(az + idx), v_dta, kz));
                    vst1q_f32(dx + idx, vfmaq_f32(m0x, v_dts, kx));
                    vst1q_f32(dy + idx, vfmaq_f32(m0y, v_dts, ky));
                    vst1q_f32(dz + idx, vfmaq_f32(m0z, v_dts, kz));
                } else {
                    float32x4_t nxv = vfmaq_f32(vld1q_f32(ax + idx), v_dta, kx);
                    float32x4_t nyv = vfmaq_f32(vld1q_f32(ay + idx), v_dta, ky);
                    float32x4_t nzv = vfmaq_f32(vld1q_f32(az + idx), v_dta, kz);
                    float32x4_t r2 = vfmaq_f32(
                        vfmaq_f32(vmulq_f32(nxv, nxv), nyv, nyv), nzv, nzv);
                    float32x4_t nrm = vsqrtq_f32(r2);
                    if (!neon_all_finite_f32(nrm) ||
                        vminvq_f32(nrm) < 1e-6f || vmaxvq_f32(nrm) > 1e6f) {
                        float tnx[4], tny[4], tnz[4];
                        vst1q_f32(tnx, nxv);
                        vst1q_f32(tny, nyv);
                        vst1q_f32(tnz, nzv);
                        for (uint32_t k = 0u; k < 4u; k++) {
                            float ux, uy, uz;
                            int ok = safe_norm3_f(tnx[k], tny[k], tnz[k], &ux,
                                                  &uy, &uz);
                            if (ok <= 0) {
                                lfl |= BM_MAG_ST_NONFINITE;
                                ux = 0.0f;
                                uy = 0.0f;
                                uz = 1.0f;
                            }
                            dx[idx + k] = ux;
                            dy[idx + k] = uy;
                            dz[idx + k] = uz;
                        }
                    } else {
                        vst1q_f32(dx + idx, vdivq_f32(nxv, nrm));
                        vst1q_f32(dy + idx, vdivq_f32(nyv, nrm));
                        vst1q_f32(dz + idx, vdivq_f32(nzv, nrm));
                    }
                }
            }
        }

        // Scalar boundary + tail pass (x = 0 and x >= neon_end)
        for (uint32_t pass = 0u; pass < 2u; pass++) {
            uint32_t xs = (pass == 0u) ? 0u : (nx >= 6u ? x : 1u);
            uint32_t xe = (pass == 0u) ? (nx >= 6u ? 1u : (nx > 0u ? 1u : 0u))
                                       : nx;
            for (uint32_t xi = xs; xi < xe; xi++) {
                const uint32_t xm =
                    xi > 0u ? (xi - 1u) : (periodic ? nx - 1u : 0u);
                const uint32_t xp =
                    (xi + 1u < nx) ? (xi + 1u) : (periodic ? 0u : nx - 1u);
                const size_t idx = base + xi;
                const float mx = sx[idx], my = sy[idx], mz = sz[idx];
                float hx = c->h_ext_in != NULL ? c->h_ext_in[idx] : c->hx0;
                float hy =
                    c->h_ext_in != NULL ? c->h_ext_in[vox + idx] : c->hy0;
                float hz =
                    c->h_ext_in != NULL ? c->h_ext_in[2u * vox + idx] : c->hz0;

                if (c->has_ex) {
                    if (nx > 1u) {
                        hx += c->c_ex_x * (sx[base + xm] + sx[base + xp] - 2.0f * mx);
                        hy += c->c_ex_x * (sy[base + xm] + sy[base + xp] - 2.0f * my);
                        hz += c->c_ex_x * (sz[base + xm] + sz[base + xp] - 2.0f * mz);
                    }
                    if (ny > 1u) {
                        hx += c->c_ex_y * (sx[base_ym + xi] + sx[base_yp + xi] - 2.0f * mx);
                        hy += c->c_ex_y * (sy[base_ym + xi] + sy[base_yp + xi] - 2.0f * my);
                        hz += c->c_ex_y * (sz[base_ym + xi] + sz[base_yp + xi] - 2.0f * mz);
                    }
                    if (nz > 1u) {
                        hx += c->c_ex_z * (sx[base_zm + xi] + sx[base_zp + xi] - 2.0f * mx);
                        hy += c->c_ex_z * (sy[base_zm + xi] + sy[base_zp + xi] - 2.0f * my);
                        hz += c->c_ex_z * (sz[base_zm + xi] + sz[base_zp + xi] - 2.0f * mz);
                    }
                }
                if (c->has_ani) {
                    float md = mx * c->ux + my * c->uy + mz * c->uz;
                    float sc = c->c_ani * md;
                    hx += sc * c->ux;
                    hy += sc * c->uy;
                    hz += sc * c->uz;
                }
                float c1x = my * hz - mz * hy;
                float c1y = mz * hx - mx * hz;
                float c1z = mx * hy - my * hx;
                float c2x = my * c1z - mz * c1y;
                float c2y = mz * c1x - mx * c1z;
                float c2z = mx * c1y - my * c1x;
                float kx = -c->gp * (c1x + c->alpha * c2x);
                float ky = -c->gp * (c1y + c->alpha * c2y);
                float kz = -c->gp * (c1z + c->alpha * c2z);
                if (c->has_stt) {
                    float px = c->p_spin_in != NULL ? c->p_spin_in[idx] : c->px0;
                    float py =
                        c->p_spin_in != NULL ? c->p_spin_in[vox + idx] : c->py0;
                    float pz = c->p_spin_in != NULL
                                   ? c->p_spin_in[2u * vox + idx]
                                   : c->pz0;
                    float q1x = my * pz - mz * py;
                    float q1y = mz * px - mx * pz;
                    float q1z = mx * py - my * px;
                    float q2x = my * q1z - mz * q1y;
                    float q2y = mz * q1x - mx * q1z;
                    float q2z = mx * q1y - my * q1x;
                    kx += c->stt_c_dl * q2x - c->stt_c_fl * q1x;
                    ky += c->stt_c_dl * q2y - c->stt_c_fl * q1y;
                    kz += c->stt_c_dl * q2z - c->stt_c_fl * q1z;
                }
                if (!isfinite(kx) || !isfinite(ky) || !isfinite(kz)) {
                    lfl |= BM_MAG_ST_NONFINITE;
                }
                if (c->stage_mode == 0) {
                    ax[idx] = mx + c->dt_acc * kx;
                    ay[idx] = my + c->dt_acc * ky;
                    az[idx] = mz + c->dt_acc * kz;
                    dx[idx] = mx + c->dt_stage * kx;
                    dy[idx] = my + c->dt_stage * ky;
                    dz[idx] = mz + c->dt_stage * kz;
                } else if (c->stage_mode == 1) {
                    ax[idx] += c->dt_acc * kx;
                    ay[idx] += c->dt_acc * ky;
                    az[idx] += c->dt_acc * kz;
                    dx[idx] = cx[idx] + c->dt_stage * kx;
                    dy[idx] = cy[idx] + c->dt_stage * ky;
                    dz[idx] = cz[idx] + c->dt_stage * kz;
                } else {
                    float nxv = ax[idx] + c->dt_acc * kx;
                    float nyv = ay[idx] + c->dt_acc * ky;
                    float nzv = az[idx] + c->dt_acc * kz;
                    float ux, uy, uz;
                    if (fast_renorm3_f(nxv, nyv, nzv, &ux, &uy, &uz) <= 0) {
                        lfl |= BM_MAG_ST_NONFINITE;
                        ux = 0.0f;
                        uy = 0.0f;
                        uz = 1.0f;
                    }
                    dx[idx] = ux;
                    dy[idx] = uy;
                    dz[idx] = uz;
                }
            }
        }
    }
    if (lfl != 0u) atomic_fetch_or_explicit(&c->flags, lfl, memory_order_relaxed);
}

bm_status bm_cpu_mag_llg_f32(
    const float *m_in, const float *h_ext_in, const float *p_spin_in,
    float *m_out, float *heff_out, float *energy_out,
    const bm_mag_llg_params *params, bm_mag_info *info)
{
    bm_status st = bm_mag_llg_params_check(params);
    if (st != BM_OK) return st;
    if (m_in == NULL || m_out == NULL) return BM_ERR_ARG;

    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const size_t plane = (size_t)nx * ny;
    const size_t vox = plane * nz;
    const size_t b3 = vox * 3u * sizeof(float);
    const size_t b1 = vox * sizeof(float);
    const mag_ptr_range outs[3] = {
        {m_out, b3}, {heff_out, heff_out ? b3 : 0u},
        {energy_out, energy_out ? b1 : 0u}};
    const mag_ptr_range ins[3] = {
        {m_in, b3}, {h_ext_in, h_ext_in ? b3 : 0u},
        {p_spin_in, p_spin_in ? b3 : 0u}};
    if (check_cpu_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

    const int has_stt = (params->stt_dl != 0.0f || params->stt_fl != 0.0f);
    int sl_a = -1, sl_b = -1, sl_c = -1, sl_d = -1, sl_p = -1;
    float *buf_cur = (float *)mag_scratch_alloc(b3, &sl_a);
    float *buf_acc = (float *)mag_scratch_alloc(b3, &sl_b);
    float *buf_s0 = (float *)mag_scratch_alloc(b3, &sl_c);
    float *buf_s1 = (float *)mag_scratch_alloc(b3, &sl_d);
    float *p_norm = (has_stt && p_spin_in != NULL)
                        ? (float *)mag_scratch_alloc(b3, &sl_p)
                        : NULL;
    if (buf_cur == NULL || buf_acc == NULL || buf_s0 == NULL ||
        buf_s1 == NULL || (has_stt && p_spin_in != NULL && p_norm == NULL)) {
        mag_scratch_free(p_norm, sl_p);
        mag_scratch_free(buf_s1, sl_d);
        mag_scratch_free(buf_s0, sl_c);
        mag_scratch_free(buf_acc, sl_b);
        mag_scratch_free(buf_cur, sl_a);
        return BM_ERR_MEMORY;
    }

    // Validate all inputs (NONFINITE > RANGE) and normalize m_in & p_spin_in.
    uint32_t fl = 0u;
    for (size_t i = 0u; i < vox; i++) {
        float ux, uy, uz;
        int ok = safe_norm3_f(m_in[i], m_in[vox + i], m_in[2u * vox + i], &ux,
                              &uy, &uz);
        if (ok < 0) fl |= BM_MAG_ST_NONFINITE;
        else if (ok == 0) fl |= BM_MAG_ST_RANGE;
        else {
            buf_cur[i] = ux;
            buf_cur[vox + i] = uy;
            buf_cur[2u * vox + i] = uz;
        }
        if (h_ext_in != NULL) {
            if (!isfinite(h_ext_in[i]) || !isfinite(h_ext_in[vox + i]) ||
                !isfinite(h_ext_in[2u * vox + i])) {
                fl |= BM_MAG_ST_NONFINITE;
            }
        }
        if (p_spin_in != NULL) {
            float px, py, pz;
            int pok = safe_norm3_f(p_spin_in[i], p_spin_in[vox + i],
                                   p_spin_in[2u * vox + i], &px, &py, &pz);
            if (pok < 0) fl |= BM_MAG_ST_NONFINITE;
            else if (has_stt && pok == 0) fl |= BM_MAG_ST_RANGE;
            if (p_norm != NULL && pok > 0) {
                p_norm[i] = px;
                p_norm[vox + i] = py;
                p_norm[2u * vox + i] = pz;
            }
        }
    }
    if (fl != 0u) {
        mag_scratch_free(p_norm, sl_p);
        mag_scratch_free(buf_s1, sl_d);
        mag_scratch_free(buf_s0, sl_c);
        mag_scratch_free(buf_acc, sl_b);
        mag_scratch_free(buf_cur, sl_a);
        return flags_to_status(fl);
    }

    const float mu0_ms = params->mu0 * params->m_s;
    const float gp = params->gamma / (1.0f + params->alpha * params->alpha);
    llg_stage_ctx sc;
    memset(&sc, 0, sizeof sc);
    sc.nx = nx;
    sc.ny = ny;
    sc.nz = nz;
    sc.bc = params->bc;
    sc.h_ext_in = h_ext_in;
    sc.p_spin_in = p_norm;
    sc.hx0 = params->h_ext[0];
    sc.hy0 = params->h_ext[1];
    sc.hz0 = params->h_ext[2];
    sc.gp = gp;
    sc.alpha = params->alpha;
    sc.has_ex = (params->a_ex > 0.0f) && (nx > 1u || ny > 1u || nz > 1u);
    if (sc.has_ex) {
        float c_ex = (2.0f * params->a_ex) / mu0_ms;
        sc.c_ex_x = c_ex / (params->dx * params->dx);
        sc.c_ex_y = c_ex / (params->dy * params->dy);
        sc.c_ex_z = c_ex / (params->dz * params->dz);
    }
    sc.has_ani = (params->k_u != 0.0f);
    if (sc.has_ani) {
        sc.c_ani = (2.0f * params->k_u) / mu0_ms;
        safe_norm3_f(params->u_ani[0], params->u_ani[1], params->u_ani[2],
                     &sc.ux, &sc.uy, &sc.uz);
    }
    sc.has_stt = has_stt;
    if (has_stt) {
        sc.stt_c_dl = gp * (params->stt_dl - params->alpha * params->stt_fl);
        sc.stt_c_fl = gp * (params->stt_fl + params->alpha * params->stt_dl);
        safe_norm3_f(params->p_spin[0], params->p_spin[1], params->p_spin[2],
                     &sc.px0, &sc.py0, &sc.pz0);
    }
    atomic_init(&sc.flags, 0u);

    const uint32_t nt = resolve_threads(params->threads, ny * nz, 4u);
    const float dt = params->dt;
    float *cur = buf_cur;
    float *nxt = m_out;

    for (uint32_t step = 0u; step < params->n_steps; step++) {
        float *step_dst = (step + 1u == params->n_steps) ? m_out : nxt;
        if (params->integrator == BM_MAG_INT_RK4) {
            // Stage 0
            sc.m_src = cur;
            sc.m_cur = cur;
            sc.m_acc = buf_acc;
            sc.m_dst = buf_s0;
            sc.dt_acc = dt * (1.0f / 6.0f);
            sc.dt_stage = dt * 0.5f;
            sc.stage_mode = 0;
            mag_pool_run(llg_stage_worker, &sc, nt);
            // Stage 1
            sc.m_src = buf_s0;
            sc.m_dst = buf_s1;
            sc.dt_acc = dt * (1.0f / 3.0f);
            sc.dt_stage = dt * 0.5f;
            sc.stage_mode = 1;
            mag_pool_run(llg_stage_worker, &sc, nt);
            // Stage 2
            sc.m_src = buf_s1;
            sc.m_dst = buf_s0;
            sc.dt_acc = dt * (1.0f / 3.0f);
            sc.dt_stage = dt;
            sc.stage_mode = 1;
            mag_pool_run(llg_stage_worker, &sc, nt);
            // Stage 3
            sc.m_src = buf_s0;
            sc.m_dst = step_dst;
            sc.dt_acc = dt * (1.0f / 6.0f);
            sc.dt_stage = 0.0f;
            sc.stage_mode = 2;
            mag_pool_run(llg_stage_worker, &sc, nt);
        } else {
            // Heun 2-stage
            sc.m_src = cur;
            sc.m_cur = cur;
            sc.m_acc = buf_acc;
            sc.m_dst = buf_s0;
            sc.dt_acc = dt * 0.5f;
            sc.dt_stage = dt;
            sc.stage_mode = 0;
            mag_pool_run(llg_stage_worker, &sc, nt);
            sc.m_src = buf_s0;
            sc.m_dst = step_dst;
            sc.dt_acc = dt * 0.5f;
            sc.dt_stage = 0.0f;
            sc.stage_mode = 2;
            mag_pool_run(llg_stage_worker, &sc, nt);
        }
        uint32_t sfl = atomic_load_explicit(&sc.flags, memory_order_relaxed);
        if (sfl != 0u) {
            mag_scratch_free(p_norm, sl_p);
            mag_scratch_free(buf_s1, sl_d);
            mag_scratch_free(buf_s0, sl_c);
            mag_scratch_free(buf_acc, sl_b);
            mag_scratch_free(buf_cur, sl_a);
            return flags_to_status(sfl);
        }
        if (step + 1u < params->n_steps) {
            float *tmp = cur;
            cur = step_dst;
            nxt = tmp;
        }
    }

    // Optional final H_eff, energy density, and info diagnostics
    double tot_e = 0.0, sum_mz = 0.0, r_sc = 0.0, r_ss = 0.0, pk = 0.0;
    if (heff_out != NULL || energy_out != NULL || info != NULL) {
        const int periodic = (params->bc == BM_MAG_BC_PERIODIC);
        const double vol_cell =
            (double)params->dx * (double)params->dy * (double)params->dz;
        const float *ox = m_out, *oy = m_out + vox, *oz = m_out + 2u * vox;
        for (uint32_t z = 0u; z < nz; z++) {
            const uint32_t zm = z > 0u ? (z - 1u) : (periodic ? nz - 1u : 0u);
            const uint32_t zp =
                (z + 1u < nz) ? (z + 1u) : (periodic ? 0u : nz - 1u);
            for (uint32_t y = 0u; y < ny; y++) {
                const uint32_t ym =
                    y > 0u ? (y - 1u) : (periodic ? ny - 1u : 0u);
                const uint32_t yp =
                    (y + 1u < ny) ? (y + 1u) : (periodic ? 0u : ny - 1u);
                const size_t base = (size_t)z * plane + (size_t)y * nx;
                const size_t bym = (size_t)z * plane + (size_t)ym * nx;
                const size_t byp = (size_t)z * plane + (size_t)yp * nx;
                const size_t bzm = (size_t)zm * plane + (size_t)y * nx;
                const size_t bzp = (size_t)zp * plane + (size_t)y * nx;
                for (uint32_t x = 0u; x < nx; x++) {
                    const uint32_t xm =
                        x > 0u ? (x - 1u) : (periodic ? nx - 1u : 0u);
                    const uint32_t xp =
                        (x + 1u < nx) ? (x + 1u) : (periodic ? 0u : nx - 1u);
                    const size_t idx = base + x;
                    const float mx = ox[idx], my = oy[idx], mz = oz[idx];
                    float ex_x = 0.0f, ex_y = 0.0f, ex_z = 0.0f;
                    if (sc.has_ex) {
                        if (nx > 1u) {
                            ex_x += sc.c_ex_x * (ox[base + xm] + ox[base + xp] - 2.0f * mx);
                            ex_y += sc.c_ex_x * (oy[base + xm] + oy[base + xp] - 2.0f * my);
                            ex_z += sc.c_ex_x * (oz[base + xm] + oz[base + xp] - 2.0f * mz);
                        }
                        if (ny > 1u) {
                            ex_x += sc.c_ex_y * (ox[bym + x] + ox[byp + x] - 2.0f * mx);
                            ex_y += sc.c_ex_y * (oy[bym + x] + oy[byp + x] - 2.0f * my);
                            ex_z += sc.c_ex_y * (oz[bym + x] + oz[byp + x] - 2.0f * mz);
                        }
                        if (nz > 1u) {
                            ex_x += sc.c_ex_z * (ox[bzm + x] + ox[bzp + x] - 2.0f * mx);
                            ex_y += sc.c_ex_z * (oy[bzm + x] + oy[bzp + x] - 2.0f * my);
                            ex_z += sc.c_ex_z * (oz[bzm + x] + oz[bzp + x] - 2.0f * mz);
                        }
                    }
                    float ax_f = 0.0f, ay_f = 0.0f, az_f = 0.0f;
                    float md = 0.0f;
                    if (sc.has_ani) {
                        md = mx * sc.ux + my * sc.uy + mz * sc.uz;
                        float asc = sc.c_ani * md;
                        ax_f = asc * sc.ux;
                        ay_f = asc * sc.uy;
                        az_f = asc * sc.uz;
                    }
                    float zx = h_ext_in != NULL ? h_ext_in[idx] : sc.hx0;
                    float zy = h_ext_in != NULL ? h_ext_in[vox + idx] : sc.hy0;
                    float zz =
                        h_ext_in != NULL ? h_ext_in[2u * vox + idx] : sc.hz0;
                    float hx = ex_x + ax_f + zx;
                    float hy = ex_y + ay_f + zy;
                    float hz = ex_z + az_f + zz;
                    if (heff_out != NULL) {
                        if (!isfinite(hx) || !isfinite(hy) || !isfinite(hz)) {
                            fl |= BM_MAG_ST_NONFINITE;
                        }
                        heff_out[idx] = hx;
                        heff_out[vox + idx] = hy;
                        heff_out[2u * vox + idx] = hz;
                    }
                    double e_ex = sc.has_ex
                                      ? -0.5 * (double)mu0_ms *
                                            ((double)mx * ex_x +
                                             (double)my * ex_y +
                                             (double)mz * ex_z)
                                      : 0.0;
                    double e_ani =
                        sc.has_ani ? -(double)params->k_u * (double)md * md
                                   : 0.0;
                    double e_zee = -(double)mu0_ms *
                                   ((double)mx * zx + (double)my * zy +
                                    (double)mz * zz);
                    double e_loc = e_ex + e_ani + e_zee;
                    if (!isfinite(e_loc)) fl |= BM_MAG_ST_NONFINITE;
                    if (energy_out != NULL) {
                        float ef = (float)e_loc;
                        if (!isfinite(ef)) fl |= BM_MAG_ST_NONFINITE;
                        energy_out[idx] = ef;
                    }
                    tot_e += e_loc;
                    sum_mz += (double)mz;
                    ssq_add_d(&r_sc, &r_ss, (double)mx);
                    ssq_add_d(&r_sc, &r_ss, (double)my);
                    ssq_add_d(&r_sc, &r_ss, (double)mz);
                    pk = fmax(pk, fmax(fabs((double)mx),
                                       fmax(fabs((double)my), fabs((double)mz))));
                }
            }
        }
        tot_e *= vol_cell;
        if (!isfinite(tot_e)) fl |= BM_MAG_ST_NONFINITE;
    }

    mag_scratch_free(p_norm, sl_p);
    mag_scratch_free(buf_s1, sl_d);
    mag_scratch_free(buf_s0, sl_c);
    mag_scratch_free(buf_acc, sl_b);
    mag_scratch_free(buf_cur, sl_a);

    if (fl != 0u) return flags_to_status(fl);
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)vox;
        info->iterations = params->n_steps;
        info->total_value = tot_e;
        info->aux_value = sum_mz / (double)vox;
        info->output_rms = ssq_rms_d(r_sc, r_ss, vox * 3u);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Newell-Williams-Dunlop Demagnetization Tensor & Baremetal FFT
// ---------------------------------------------------------------------------

static double newell_f_d(double x, double y, double z)
{
    x = fabs(x);
    y = fabs(y);
    z = fabs(z);
    double r = sqrt(x * x + y * y + z * z);
    if (r == 0.0) return 0.0;
    double t1 = 0.0;
    double hxz = hypot(x, z);
    if (y > 0.0 && hxz > 0.0) {
        t1 = 0.5 * y * (z * z - x * x) * asinh(y / hxz);
    }
    double t2 = 0.0;
    double hxy = hypot(x, y);
    if (z > 0.0 && hxy > 0.0) {
        t2 = 0.5 * z * (y * y - x * x) * asinh(z / hxy);
    }
    double t3 = 0.0;
    if (x > 0.0 && y > 0.0 && z > 0.0) {
        t3 = -x * y * z * atan((y * z) / (x * r));
    }
    double t4 = (1.0 / 6.0) * (2.0 * x * x - y * y - z * z) * r;
    return t1 + t2 + t3 + t4;
}

static double newell_g_d(double x, double y, double z)
{
    if (x == 0.0 || y == 0.0) return 0.0;
    double az = fabs(z);
    double r = sqrt(x * x + y * y + az * az);
    double t1 = 0.0;
    if (az > 0.0) t1 = x * y * az * asinh(az / hypot(x, y));
    double t2 = (y / 6.0) * (3.0 * az * az - y * y) * asinh(x / hypot(y, az));
    double t3 = (x / 6.0) * (3.0 * az * az - x * x) * asinh(y / hypot(x, az));
    double t4 = 0.0, t5 = 0.0, t6 = 0.0;
    if (az > 0.0) {
        t4 = -(az * az * az / 6.0) * atan((x * y) / (az * r));
        t5 = -(az * y * y / 2.0) * atan((x * az) / (y * r));
        t6 = -(az * x * x / 2.0) * atan((y * az) / (x * r));
    }
    double t7 = -(x * y * r) / 3.0;
    return t1 + t2 + t3 + t4 + t5 + t6 + t7;
}

static double newell_diag_exact(double X, double Y, double Z, double a,
                                double b, double c)
{
    static const double w[3] = {1.0, -2.0, 1.0};
    double s = 0.0;
    for (int p = -1; p <= 1; p++) {
        for (int q = -1; q <= 1; q++) {
            double wpq = w[p + 1] * w[q + 1];
            for (int r = -1; r <= 1; r++) {
                s += wpq * w[r + 1] *
                     newell_f_d(X + p * a, Y + q * b, Z + r * c);
            }
        }
    }
    return -s / (BM_MAG_FOUR_PI * a * b * c);
}

static double newell_off_exact(double X, double Y, double Z, double a, double b,
                               double c)
{
    static const double w[3] = {1.0, -2.0, 1.0};
    double s = 0.0;
    for (int p = -1; p <= 1; p++) {
        for (int q = -1; q <= 1; q++) {
            double wpq = w[p + 1] * w[q + 1];
            for (int r = -1; r <= 1; r++) {
                s += wpq * w[r + 1] *
                     newell_g_d(X + p * a, Y + q * b, Z + r * c);
            }
        }
    }
    return -s / (BM_MAG_FOUR_PI * a * b * c);
}

BM_MAG_HIDDEN void bm_mag_newell_cell_d(int32_t i, int32_t j, int32_t k,
                                        double a, double b, double c,
                                        double out6[6])
{
    const double X = (double)i * a;
    const double Y = (double)j * b;
    const double Z = (double)k * c;
    const double lmax = fmax(a, fmax(b, c));
    const double dist = sqrt(X * X + Y * Y + Z * Z);
    if (dist > 12.0 * lmax) {
        // Exact degree-5 3x3x3 Gauss quadrature for triangular prism-difference PDF
        const double u = 0.6324555320336758664; // sqrt(2/5)
        const double pts[3] = {-u, 0.0, u};
        const double wts[3] = {5.0 / 24.0, 7.0 / 12.0, 5.0 / 24.0};
        double n0 = 0.0, n1 = 0.0, n2 = 0.0, n3 = 0.0, n4 = 0.0, n5 = 0.0;
        for (int px = 0; px < 3; px++) {
            double rx = X + pts[px] * a;
            for (int py = 0; py < 3; py++) {
                double ry = Y + pts[py] * b;
                double wxy = wts[px] * wts[py];
                for (int pz = 0; pz < 3; pz++) {
                    double rz = Z + pts[pz] * c;
                    double r2 = rx * rx + ry * ry + rz * rz;
                    double inv_r5 = 1.0 / (r2 * r2 * sqrt(r2));
                    double w = wxy * wts[pz] * inv_r5;
                    n0 += w * (r2 - 3.0 * rx * rx);
                    n1 += w * (r2 - 3.0 * ry * ry);
                    n2 += w * (r2 - 3.0 * rz * rz);
                    n3 += w * (-3.0 * rx * ry);
                    n4 += w * (-3.0 * rx * rz);
                    n5 += w * (-3.0 * ry * rz);
                }
            }
        }
        double sc = (a * b * c) / BM_MAG_FOUR_PI;
        out6[0] = sc * n0;
        out6[1] = sc * n1;
        out6[2] = sc * n2;
        out6[3] = sc * n3;
        out6[4] = sc * n4;
        out6[5] = sc * n5;
        return;
    }
    out6[0] = newell_diag_exact(X, Y, Z, a, b, c);
    out6[1] = newell_diag_exact(Y, Z, X, b, c, a);
    out6[2] = newell_diag_exact(Z, X, Y, c, a, b);
    out6[3] = newell_off_exact(X, Y, Z, a, b, c);
    out6[4] = newell_off_exact(X, Z, Y, a, c, b);
    out6[5] = newell_off_exact(Y, Z, X, b, c, a);
}

// Pure baremetal in-place radix-2 Cooley-Tukey C2C FFT (float64 & float32)
static void fft1d_c2c_d(double *re, double *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i], ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }
    const double sign = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        double ang = sign * (BM_MAG_TWO_PI / (double)len);
        double wlr = cos(ang), wli = sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0u; j < half; j++) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr;
                im[i + j] = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
                double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
}

static void fft1d_c2c_f(float *re, float *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            float tr = re[i], ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }
    const double sign = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        double ang = sign * (BM_MAG_TWO_PI / (double)len);
        double wlr = cos(ang), wli = sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0u; j < half; j++) {
                float ur = re[i + j], ui = im[i + j];
                float wrf = (float)wr, wif = (float)wi;
                float vr = re[i + j + half] * wrf - im[i + j + half] * wif;
                float vi = re[i + j + half] * wif + im[i + j + half] * wrf;
                re[i + j] = ur + vr;
                im[i + j] = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
                double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
}

typedef struct demag_kbuild_ctx {
    uint32_t nx, ny, nz, px, py, pz, pxh, ncomp;
    double a, b, c;
    double *raw; // [ncomp, nz, ny, nx] unique octant values
} demag_kbuild_ctx;

static void demag_octant_worker(void *raw, uint32_t part, uint32_t parts)
{
    demag_kbuild_ctx *ctx = (demag_kbuild_ctx *)raw;
    const uint32_t nx = ctx->nx, ny = ctx->ny, nz = ctx->nz;
    const size_t oct_n = (size_t)nx * ny * nz;
    const uint32_t rows = ny * nz;
    const uint32_t r0 = (uint32_t)(((uint64_t)rows * part) / parts);
    const uint32_t r1 = (uint32_t)(((uint64_t)rows * (part + 1u)) / parts);
    for (uint32_t row = r0; row < r1; row++) {
        uint32_t k = row / ny;
        uint32_t j = row - k * ny;
        size_t base = ((size_t)k * ny + j) * nx;
        for (uint32_t i = 0u; i < nx; i++) {
            double v6[6];
            bm_mag_newell_cell_d((int32_t)i, (int32_t)j, (int32_t)k, ctx->a,
                                 ctx->b, ctx->c, v6);
            for (uint32_t cc = 0u; cc < ctx->ncomp; cc++) {
                ctx->raw[(size_t)cc * oct_n + base + i] = v6[cc];
            }
        }
    }
}

typedef struct demag_kfft_ctx {
    uint32_t nx, ny, nz, px, py, pz, pxh, ncomp;
    const double *oct;
    float *khat; // [ncomp, pz, py, pxh]
    _Atomic uint32_t oom;
} demag_kfft_ctx;

static void demag_kfft_worker(void *raw, uint32_t part, uint32_t parts)
{
    demag_kfft_ctx *ctx = (demag_kfft_ctx *)raw;
    const uint32_t nx = ctx->nx, ny = ctx->ny, nz = ctx->nz;
    const uint32_t px = ctx->px, py = ctx->py, pz = ctx->pz, pxh = ctx->pxh;
    const size_t oct_n = (size_t)nx * ny * nz;
    const size_t spec_n = (size_t)pz * py * pxh;
    // Parity signs for negative displacement along x, y, z per tensor component:
    // 0:xx(+,+,+), 1:yy(+,+,+), 2:zz(+,+,+), 3:xy(-,-,+), 4:xz(-,+,-), 5:yz(+,-,-)
    static const double sx_tab[6] = {1.0, 1.0, 1.0, -1.0, -1.0, 1.0};
    static const double sy_tab[6] = {1.0, 1.0, 1.0, -1.0, 1.0, -1.0};
    static const double sz_tab[6] = {1.0, 1.0, 1.0, 1.0, -1.0, -1.0};

    uint32_t max_d = px > py ? px : py;
    if (pz > max_d) max_d = pz;
    double *re_buf = (double *)malloc((size_t)pz * py * pxh * sizeof(double));
    double *im_buf = (double *)malloc((size_t)pz * py * pxh * sizeof(double));
    double *lre = (double *)malloc((size_t)max_d * sizeof(double));
    double *lim = (double *)malloc((size_t)max_d * sizeof(double));
    if (!re_buf || !im_buf || !lre || !lim) {
        free(re_buf);
        free(im_buf);
        free(lre);
        free(lim);
        atomic_store_explicit(&ctx->oom, 1u, memory_order_relaxed);
        return;
    }

    for (uint32_t cc = part; cc < ctx->ncomp; cc += parts) {
        const double *src = ctx->oct + (size_t)cc * oct_n;
        const double sgn_x = sx_tab[cc], sgn_y = sy_tab[cc], sgn_z = sz_tab[cc];
        // 1. X-FFT for every (kz, ky)
        for (uint32_t kz = 0u; kz < pz; kz++) {
            uint32_t k_abs = (kz < nz) ? kz : (pz - kz);
            int k_valid = (kz < nz) || (kz > pz - nz);
            double zk = (kz < nz) ? 1.0 : sgn_z;
            for (uint32_t ky = 0u; ky < py; ky++) {
                uint32_t j_abs = (ky < ny) ? ky : (py - ky);
                int j_valid = (ky < ny) || (ky > py - ny);
                double yk = (ky < ny) ? 1.0 : sgn_y;
                size_t roff = ((size_t)kz * py + ky) * pxh;
                if (!k_valid || !j_valid) {
                    memset(re_buf + roff, 0, (size_t)pxh * sizeof(double));
                    memset(im_buf + roff, 0, (size_t)pxh * sizeof(double));
                    continue;
                }
                memset(lre, 0, (size_t)px * sizeof(double));
                memset(lim, 0, (size_t)px * sizeof(double));
                size_t ob = ((size_t)k_abs * ny + j_abs) * nx;
                double zyk = zk * yk;
                lre[0] = zyk * src[ob];
                for (uint32_t i = 1u; i < nx; i++) {
                    double v = zyk * src[ob + i];
                    lre[i] = v;
                    lre[px - i] = sgn_x * v;
                }
                fft1d_c2c_d(lre, lim, px, 0);
                memcpy(re_buf + roff, lre, (size_t)pxh * sizeof(double));
                memcpy(im_buf + roff, lim, (size_t)pxh * sizeof(double));
            }
        }
        // 2. Y-FFT for every (kz, kx)
        for (uint32_t kz = 0u; kz < pz; kz++) {
            for (uint32_t kx = 0u; kx < pxh; kx++) {
                for (uint32_t ky = 0u; ky < py; ky++) {
                    size_t idx = ((size_t)kz * py + ky) * pxh + kx;
                    lre[ky] = re_buf[idx];
                    lim[ky] = im_buf[idx];
                }
                fft1d_c2c_d(lre, lim, py, 0);
                for (uint32_t ky = 0u; ky < py; ky++) {
                    size_t idx = ((size_t)kz * py + ky) * pxh + kx;
                    re_buf[idx] = lre[ky];
                    im_buf[idx] = lim[ky];
                }
            }
        }
        // 3. Z-FFT if 3D
        if (pz > 1u) {
            for (uint32_t ky = 0u; ky < py; ky++) {
                for (uint32_t kx = 0u; kx < pxh; kx++) {
                    for (uint32_t kz = 0u; kz < pz; kz++) {
                        size_t idx = ((size_t)kz * py + ky) * pxh + kx;
                        lre[kz] = re_buf[idx];
                        lim[kz] = im_buf[idx];
                    }
                    fft1d_c2c_d(lre, lim, pz, 0);
                    for (uint32_t kz = 0u; kz < pz; kz++) {
                        size_t idx = ((size_t)kz * py + ky) * pxh + kx;
                        re_buf[idx] = lre[kz];
                    }
                }
            }
        }
        float *dst = ctx->khat + (size_t)cc * spec_n;
        for (size_t i = 0u; i < spec_n; i++) dst[i] = (float)re_buf[i];
    }

    free(re_buf);
    free(im_buf);
    free(lre);
    free(lim);
}

BM_MAG_HIDDEN bm_status bm_mag_build_demag_kernel_f32(
    uint32_t nx, uint32_t ny, uint32_t nz, float dx, float dy, float dz,
    float *khat_out, uint32_t *px_out, uint32_t *py_out, uint32_t *pz_out,
    double *self_trace_out)
{
    uint32_t px, py, pz;
    bm_mag_demag_pad_dims(nx, ny, nz, &px, &py, &pz);
    *px_out = px;
    *py_out = py;
    *pz_out = pz;
    const double lmax = fmax((double)dx, fmax((double)dy, (double)dz));
    const double a = (double)dx / lmax;
    const double b = (double)dy / lmax;
    const double c = (double)dz / lmax;

    if (nx == 1u && ny == 1u && nz == 1u) {
        double v6[6];
        bm_mag_newell_cell_d(0, 0, 0, a, b, c, v6);
        for (uint32_t cc = 0u; cc < 4u; cc++) khat_out[cc] = (float)v6[cc];
        if (self_trace_out != NULL) *self_trace_out = v6[0] + v6[1] + v6[2];
        return BM_OK;
    }

    const uint32_t ncomp = (nz == 1u) ? 4u : 6u;
    const uint32_t pxh = (px >> 1u) + 1u;
    const size_t oct_n = (size_t)nx * ny * nz;
    double *oct = (double *)malloc((size_t)ncomp * oct_n * sizeof(double));
    if (oct == NULL) return BM_ERR_MEMORY;

    demag_kbuild_ctx bctx = {nx, ny, nz, px, py, pz, pxh, ncomp, a, b, c, oct};
    uint32_t nt = resolve_threads(0u, ny * nz, 2u);
    mag_pool_run(demag_octant_worker, &bctx, nt);
    if (self_trace_out != NULL) {
        *self_trace_out = oct[0] + oct[oct_n] + oct[2u * oct_n];
    }

    demag_kfft_ctx fctx = {nx, ny, nz, px, py, pz, pxh, ncomp, oct, khat_out, 0};
    atomic_init(&fctx.oom, 0u);
    uint32_t nt_k = resolve_threads(0u, ncomp, 1u);
    mag_pool_run(demag_kfft_worker, &fctx, nt_k);
    free(oct);
    if (atomic_load_explicit(&fctx.oom, memory_order_relaxed) != 0u) {
        return BM_ERR_MEMORY;
    }
    return BM_OK;
}

typedef struct demag_cpu_fft_ctx {
    const float *m_in;
    float *hd_out;
    const float *khat;
    float *spec_re; // [3, pz, py, pxh]
    float *spec_im; // [3, pz, py, pxh]
    uint32_t nx, ny, nz, px, py, pz, pxh;
    float scale_neg_ms;
    int phase; // 0: X-fwd, 1: Y-fwd, 2: Z-fwd+mul+Z-inv (or 2D Y-mul+inv), 3: Y-inv, 4: X-inv
    _Atomic uint32_t oom;
} demag_cpu_fft_ctx;

static void demag_cpu_worker(void *raw, uint32_t part, uint32_t parts)
{
    demag_cpu_fft_ctx *c = (demag_cpu_fft_ctx *)raw;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const uint32_t px = c->px, py = c->py, pz = c->pz, pxh = c->pxh;
    const size_t vox = (size_t)nx * ny * nz;
    const size_t spec_n = (size_t)pz * py * pxh;
    uint32_t max_d = px > py ? px : py;
    if (pz > max_d) max_d = pz;
    float *lre = (float *)malloc((size_t)max_d * sizeof(float));
    float *lim = (float *)malloc((size_t)max_d * sizeof(float));
    if (!lre || !lim) {
        free(lre);
        free(lim);
        atomic_store_explicit(&c->oom, 1u, memory_order_relaxed);
        return;
    }

    if (c->phase == 0) {
        // Pruned X forward FFT on [0..nz-1] x [0..ny-1] x 3 components
        uint32_t total = 3u * nz * ny;
        uint32_t j0 = (uint32_t)(((uint64_t)total * part) / parts);
        uint32_t j1 = (uint32_t)(((uint64_t)total * (part + 1u)) / parts);
        for (uint32_t job = j0; job < j1; job++) {
            uint32_t cc = job / (nz * ny);
            uint32_t rem = job - cc * (nz * ny);
            uint32_t z = rem / ny, y = rem - z * ny;
            const float *src = c->m_in + (size_t)cc * vox + ((size_t)z * ny + y) * nx;
            memcpy(lre, src, (size_t)nx * sizeof(float));
            memset(lre + nx, 0, (size_t)(px - nx) * sizeof(float));
            memset(lim, 0, (size_t)px * sizeof(float));
            fft1d_c2c_f(lre, lim, px, 0);
            size_t doff = (size_t)cc * spec_n + ((size_t)z * py + y) * pxh;
            memcpy(c->spec_re + doff, lre, (size_t)pxh * sizeof(float));
            memcpy(c->spec_im + doff, lim, (size_t)pxh * sizeof(float));
        }
    } else if (c->phase == 1) {
        // 2D fused Y-fwd + 3x3 Newell multiply + Y-inv (for pz == 1)
        uint32_t x0 = (uint32_t)(((uint64_t)pxh * part) / parts);
        uint32_t x1 = (uint32_t)(((uint64_t)pxh * (part + 1u)) / parts);
        float *yre[3], *yim[3];
        yre[0] = lre;
        yim[0] = lim;
        yre[1] = (float *)malloc((size_t)py * sizeof(float));
        yim[1] = (float *)malloc((size_t)py * sizeof(float));
        yre[2] = (float *)malloc((size_t)py * sizeof(float));
        yim[2] = (float *)malloc((size_t)py * sizeof(float));
        if (!yre[1] || !yim[1] || !yre[2] || !yim[2]) {
            free(yre[1]); free(yim[1]); free(yre[2]); free(yim[2]);
            free(lre); free(lim);
            atomic_store_explicit(&c->oom, 1u, memory_order_relaxed);
            return;
        }
        for (uint32_t kx = x0; kx < x1; kx++) {
            for (uint32_t cc = 0u; cc < 3u; cc++) {
                float *sr = c->spec_re + (size_t)cc * spec_n;
                float *si = c->spec_im + (size_t)cc * spec_n;
                for (uint32_t y = 0u; y < ny; y++) {
                    yre[cc][y] = sr[(size_t)y * pxh + kx];
                    yim[cc][y] = si[(size_t)y * pxh + kx];
                }
                memset(yre[cc] + ny, 0, (size_t)(py - ny) * sizeof(float));
                memset(yim[cc] + ny, 0, (size_t)(py - ny) * sizeof(float));
                fft1d_c2c_f(yre[cc], yim[cc], py, 0);
            }
            for (uint32_t ky = 0u; ky < py; ky++) {
                size_t ki = (size_t)ky * pxh + kx;
                float nxx = c->khat[ki];
                float nyy = c->khat[spec_n + ki];
                float nzz = c->khat[2u * spec_n + ki];
                float nxy = c->khat[3u * spec_n + ki];
                float mxr = yre[0][ky], mxi = yim[0][ky];
                float myr = yre[1][ky], myi = yim[1][ky];
                float mzr = yre[2][ky], mzi = yim[2][ky];
                yre[0][ky] = nxx * mxr + nxy * myr;
                yim[0][ky] = nxx * mxi + nxy * myi;
                yre[1][ky] = nxy * mxr + nyy * myr;
                yim[1][ky] = nxy * mxi + nyy * myi;
                yre[2][ky] = nzz * mzr;
                yim[2][ky] = nzz * mzi;
            }
            for (uint32_t cc = 0u; cc < 3u; cc++) {
                fft1d_c2c_f(yre[cc], yim[cc], py, 1);
                float *sr = c->spec_re + (size_t)cc * spec_n;
                float *si = c->spec_im + (size_t)cc * spec_n;
                for (uint32_t y = 0u; y < ny; y++) {
                    sr[(size_t)y * pxh + kx] = yre[cc][y];
                    si[(size_t)y * pxh + kx] = yim[cc][y];
                }
            }
        }
        free(yre[1]); free(yim[1]); free(yre[2]); free(yim[2]);
    } else if (c->phase == 2) {
        // 3D pruned Y forward FFT on active z in [0..nz-1]
        uint32_t total = 3u * nz * pxh;
        uint32_t j0 = (uint32_t)(((uint64_t)total * part) / parts);
        uint32_t j1 = (uint32_t)(((uint64_t)total * (part + 1u)) / parts);
        for (uint32_t job = j0; job < j1; job++) {
            uint32_t cc = job / (nz * pxh);
            uint32_t rem = job - cc * (nz * pxh);
            uint32_t z = rem / pxh, kx = rem - z * pxh;
            float *sr = c->spec_re + (size_t)cc * spec_n + (size_t)z * py * pxh;
            float *si = c->spec_im + (size_t)cc * spec_n + (size_t)z * py * pxh;
            for (uint32_t y = 0u; y < ny; y++) {
                lre[y] = sr[(size_t)y * pxh + kx];
                lim[y] = si[(size_t)y * pxh + kx];
            }
            memset(lre + ny, 0, (size_t)(py - ny) * sizeof(float));
            memset(lim + ny, 0, (size_t)(py - ny) * sizeof(float));
            fft1d_c2c_f(lre, lim, py, 0);
            for (uint32_t ky = 0u; ky < py; ky++) {
                sr[(size_t)ky * pxh + kx] = lre[ky];
                si[(size_t)ky * pxh + kx] = lim[ky];
            }
        }
    } else if (c->phase == 3) {
        // 3D fused Z-fwd + 6-component Newell multiply + Z-inv
        uint32_t total = py * pxh;
        uint32_t j0 = (uint32_t)(((uint64_t)total * part) / parts);
        uint32_t j1 = (uint32_t)(((uint64_t)total * (part + 1u)) / parts);
        float zre[3][128], zim[3][128];
        for (uint32_t job = j0; job < j1; job++) {
            uint32_t ky = job / pxh, kx = job - ky * pxh;
            for (uint32_t cc = 0u; cc < 3u; cc++) {
                float *sr = c->spec_re + (size_t)cc * spec_n;
                float *si = c->spec_im + (size_t)cc * spec_n;
                for (uint32_t z = 0u; z < nz; z++) {
                    size_t idx = ((size_t)z * py + ky) * pxh + kx;
                    zre[cc][z] = sr[idx];
                    zim[cc][z] = si[idx];
                }
                memset(zre[cc] + nz, 0, (size_t)(pz - nz) * sizeof(float));
                memset(zim[cc] + nz, 0, (size_t)(pz - nz) * sizeof(float));
                fft1d_c2c_f(zre[cc], zim[cc], pz, 0);
            }
            for (uint32_t kz = 0u; kz < pz; kz++) {
                size_t ki = ((size_t)kz * py + ky) * pxh + kx;
                float nxx = c->khat[ki];
                float nyy = c->khat[spec_n + ki];
                float nzz = c->khat[2u * spec_n + ki];
                float nxy = c->khat[3u * spec_n + ki];
                float nxz = c->khat[4u * spec_n + ki];
                float nyz = c->khat[5u * spec_n + ki];
                float mxr = zre[0][kz], mxi = zim[0][kz];
                float myr = zre[1][kz], myi = zim[1][kz];
                float mzr = zre[2][kz], mzi = zim[2][kz];
                zre[0][kz] = nxx * mxr + nxy * myr + nxz * mzr;
                zim[0][kz] = nxx * mxi + nxy * myi + nxz * mzi;
                zre[1][kz] = nxy * mxr + nyy * myr + nyz * mzr;
                zim[1][kz] = nxy * mxi + nyy * myi + nyz * mzi;
                zre[2][kz] = nxz * mxr + nyz * myr + nzz * mzr;
                zim[2][kz] = nxz * mxi + nyz * myi + nzz * mzi;
            }
            for (uint32_t cc = 0u; cc < 3u; cc++) {
                fft1d_c2c_f(zre[cc], zim[cc], pz, 1);
                float *sr = c->spec_re + (size_t)cc * spec_n;
                float *si = c->spec_im + (size_t)cc * spec_n;
                for (uint32_t z = 0u; z < nz; z++) {
                    size_t idx = ((size_t)z * py + ky) * pxh + kx;
                    sr[idx] = zre[cc][z];
                    si[idx] = zim[cc][z];
                }
            }
        }
    } else if (c->phase == 4) {
        // 3D pruned Y inverse FFT on active z in [0..nz-1]
        uint32_t total = 3u * nz * pxh;
        uint32_t j0 = (uint32_t)(((uint64_t)total * part) / parts);
        uint32_t j1 = (uint32_t)(((uint64_t)total * (part + 1u)) / parts);
        for (uint32_t job = j0; job < j1; job++) {
            uint32_t cc = job / (nz * pxh);
            uint32_t rem = job - cc * (nz * pxh);
            uint32_t z = rem / pxh, kx = rem - z * pxh;
            float *sr = c->spec_re + (size_t)cc * spec_n + (size_t)z * py * pxh;
            float *si = c->spec_im + (size_t)cc * spec_n + (size_t)z * py * pxh;
            for (uint32_t ky = 0u; ky < py; ky++) {
                lre[ky] = sr[(size_t)ky * pxh + kx];
                lim[ky] = si[(size_t)ky * pxh + kx];
            }
            fft1d_c2c_f(lre, lim, py, 1);
            for (uint32_t y = 0u; y < ny; y++) {
                sr[(size_t)y * pxh + kx] = lre[y];
                si[(size_t)y * pxh + kx] = lim[y];
            }
        }
    } else {
        // Phase 5: pruned X inverse FFT -> hd_out scaled by -M_s / (px*py*pz)
        uint32_t total = 3u * nz * ny;
        uint32_t j0 = (uint32_t)(((uint64_t)total * part) / parts);
        uint32_t j1 = (uint32_t)(((uint64_t)total * (part + 1u)) / parts);
        for (uint32_t job = j0; job < j1; job++) {
            uint32_t cc = job / (nz * ny);
            uint32_t rem = job - cc * (nz * ny);
            uint32_t z = rem / ny, y = rem - z * ny;
            size_t soff = (size_t)cc * spec_n + ((size_t)z * py + y) * pxh;
            for (uint32_t k = 0u; k < pxh; k++) {
                lre[k] = c->spec_re[soff + k];
                lim[k] = c->spec_im[soff + k];
            }
            for (uint32_t k = 1u; k < px - pxh + 1u; k++) {
                lre[px - k] = lre[k];
                lim[px - k] = -lim[k];
            }
            fft1d_c2c_f(lre, lim, px, 1);
            float *dst = c->hd_out + (size_t)cc * vox + ((size_t)z * ny + y) * nx;
            for (uint32_t x = 0u; x < nx; x++) dst[x] = lre[x] * c->scale_neg_ms;
        }
    }
    free(lre);
    free(lim);
}

bm_status bm_cpu_mag_demag_f32(
    const float *m_in, float *hd_out, float *energy_out,
    const bm_mag_demag_params *params, bm_mag_info *info)
{
    bm_status st = bm_mag_demag_params_check(params);
    if (st != BM_OK) return st;
    if (m_in == NULL || hd_out == NULL) return BM_ERR_ARG;

    const uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    const size_t vox = (size_t)nx * ny * nz;
    const size_t b3 = vox * 3u * sizeof(float);
    const size_t b1 = vox * sizeof(float);
    const mag_ptr_range outs[2] = {
        {hd_out, b3}, {energy_out, energy_out ? b1 : 0u}};
    const mag_ptr_range ins[1] = {{m_in, b3}};
    if (check_cpu_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

    for (size_t i = 0u; i < vox * 3u; i++) {
        if (!isfinite(m_in[i])) return BM_ERR_NONFINITE;
    }

    uint32_t px, py, pz;
    bm_mag_demag_pad_dims(nx, ny, nz, &px, &py, &pz);
    const uint32_t ncomp = (nz == 1u) ? 4u : 6u;
    const uint32_t pxh = (nx == 1u && ny == 1u && nz == 1u) ? 1u : ((px >> 1u) + 1u);
    const size_t spec_n = (size_t)pz * py * pxh;

    int sl_k = -1, sl_r = -1, sl_i = -1;
    float *khat = (float *)mag_scratch_alloc((size_t)ncomp * spec_n * sizeof(float), &sl_k);
    if (khat == NULL) return BM_ERR_MEMORY;

    double self_trace = 1.0;
    st = bm_mag_build_demag_kernel_f32(nx, ny, nz, params->dx, params->dy,
                                       params->dz, khat, &px, &py, &pz,
                                       &self_trace);
    if (st != BM_OK) {
        mag_scratch_free(khat, sl_k);
        return st;
    }

    if (nx == 1u && ny == 1u && nz == 1u) {
        hd_out[0] = -params->m_s * khat[0] * m_in[0];
        hd_out[1] = -params->m_s * khat[1] * m_in[1];
        hd_out[2] = -params->m_s * khat[2] * m_in[2];
    } else {
        float *sre = (float *)mag_scratch_alloc(3u * spec_n * sizeof(float), &sl_r);
        float *sim = (float *)mag_scratch_alloc(3u * spec_n * sizeof(float), &sl_i);
        if (sre == NULL || sim == NULL) {
            mag_scratch_free(sim, sl_i);
            mag_scratch_free(sre, sl_r);
            mag_scratch_free(khat, sl_k);
            return BM_ERR_MEMORY;
        }
        demag_cpu_fft_ctx fctx;
        memset(&fctx, 0, sizeof fctx);
        fctx.m_in = m_in;
        fctx.hd_out = hd_out;
        fctx.khat = khat;
        fctx.spec_re = sre;
        fctx.spec_im = sim;
        fctx.nx = nx;
        fctx.ny = ny;
        fctx.nz = nz;
        fctx.px = px;
        fctx.py = py;
        fctx.pz = pz;
        fctx.pxh = pxh;
        fctx.scale_neg_ms =
            (float)(-(double)params->m_s / ((double)px * (double)py * (double)pz));
        atomic_init(&fctx.oom, 0u);

        uint32_t nt = resolve_threads(params->threads, 3u * ny * nz, 2u);
        fctx.phase = 0;
        mag_pool_run(demag_cpu_worker, &fctx, nt);
        if (pz == 1u) {
            fctx.phase = 1;
            mag_pool_run(demag_cpu_worker, &fctx,
                            resolve_threads(params->threads, pxh, 2u));
        } else {
            fctx.phase = 2;
            mag_pool_run(demag_cpu_worker, &fctx,
                            resolve_threads(params->threads, 3u * nz * pxh, 4u));
            fctx.phase = 3;
            mag_pool_run(demag_cpu_worker, &fctx,
                            resolve_threads(params->threads, py * pxh, 4u));
            fctx.phase = 4;
            mag_pool_run(demag_cpu_worker, &fctx,
                            resolve_threads(params->threads, 3u * nz * pxh, 4u));
        }
        fctx.phase = 5;
        mag_pool_run(demag_cpu_worker, &fctx, nt);
        uint32_t oom = atomic_load_explicit(&fctx.oom, memory_order_relaxed);
        mag_scratch_free(sim, sl_i);
        mag_scratch_free(sre, sl_r);
        if (oom != 0u) {
            mag_scratch_free(khat, sl_k);
            return BM_ERR_MEMORY;
        }
    }
    mag_scratch_free(khat, sl_k);

    const double half_mu0_ms = -0.5 * (double)params->mu0 * (double)params->m_s;
    const double vol_cell =
        (double)params->dx * (double)params->dy * (double)params->dz;
    double tot_ed = 0.0, r_sc = 0.0, r_ss = 0.0, pk = 0.0;
    for (size_t i = 0u; i < vox; i++) {
        float hx = hd_out[i], hy = hd_out[vox + i], hz = hd_out[2u * vox + i];
        if (!isfinite(hx) || !isfinite(hy) || !isfinite(hz)) {
            return BM_ERR_NONFINITE;
        }
        double ed = half_mu0_ms * ((double)m_in[i] * hx +
                                   (double)m_in[vox + i] * hy +
                                   (double)m_in[2u * vox + i] * hz);
        if (!isfinite(ed)) return BM_ERR_NONFINITE;
        if (energy_out != NULL) {
            float ef = (float)ed;
            if (!isfinite(ef)) return BM_ERR_NONFINITE;
            energy_out[i] = ef;
        }
        tot_ed += ed;
        ssq_add_d(&r_sc, &r_ss, (double)hx);
        ssq_add_d(&r_sc, &r_ss, (double)hy);
        ssq_add_d(&r_sc, &r_ss, (double)hz);
        pk = fmax(pk, fmax(fabs((double)hx),
                           fmax(fabs((double)hy), fabs((double)hz))));
    }
    tot_ed *= vol_cell;
    if (!isfinite(tot_ed)) return BM_ERR_NONFINITE;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)vox;
        info->iterations = 1u;
        info->total_value = tot_ed;
        info->aux_value = self_trace;
        info->output_rms = ssq_rms_d(r_sc, r_ss, vox * 3u);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: 2D Chiral DMI Skyrmion Dynamics & Berg-Luscher Topological Charge
// ---------------------------------------------------------------------------

typedef struct sky_stage_ctx {
    const float *m_src;
    const float *m_cur;
    float *m_acc;
    float *m_dst;
    uint32_t nx, ny;
    bm_mag_dmi_type dmi_type;
    bm_mag_bc bc;
    float c_ex_x, c_ex_y;
    float c_ani;
    float c_dmi_x, c_dmi_y;
    float hx0, hy0, hz0;
    float gp, alpha;
    float sot_c_dl, sot_c_fl, psx, psy;
    float zl_ux_dx, zl_uy_dy, zl_c1, zl_c2;
    int has_ex, has_ani, has_dmi, has_sot, has_zl;
    float dt_stage, dt_acc;
    int stage_mode;
    _Atomic uint32_t flags;
} sky_stage_ctx;

static void sky_stage_worker(void *raw, uint32_t part, uint32_t parts)
{
    sky_stage_ctx *c = (sky_stage_ctx *)raw;
    const uint32_t nx = c->nx, ny = c->ny;
    const size_t n = (size_t)nx * ny;
    const uint32_t y0 = (uint32_t)(((uint64_t)ny * part) / parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)ny * (part + 1u)) / parts);
    const float *sx = c->m_src, *sy = c->m_src + n, *sz = c->m_src + 2u * n;
    const float *cx = c->m_cur, *cy = c->m_cur + n, *cz = c->m_cur + 2u * n;
    float *ax = c->m_acc, *ay = c->m_acc + n, *az = c->m_acc + 2u * n;
    float *dx = c->m_dst, *dy = c->m_dst + n, *dz = c->m_dst + 2u * n;
    const int periodic = (c->bc == BM_MAG_BC_PERIODIC);
    const int is_int = (c->dmi_type == BM_MAG_DMI_INTERFACIAL);
    uint32_t lfl = 0u;

    const float32x4_t v_cex = vdupq_n_f32(c->c_ex_x);
    const float32x4_t v_cey = vdupq_n_f32(c->c_ex_y);
    const float32x4_t v_two = vdupq_n_f32(2.0f);
    const float32x4_t v_cani = vdupq_n_f32(c->c_ani);
    const float32x4_t v_cdx = vdupq_n_f32(c->c_dmi_x);
    const float32x4_t v_cdy = vdupq_n_f32(c->c_dmi_y);
    const float32x4_t v_hx0 = vdupq_n_f32(c->hx0);
    const float32x4_t v_hy0 = vdupq_n_f32(c->hy0);
    const float32x4_t v_hz0 = vdupq_n_f32(c->hz0);
    const float32x4_t v_gp = vdupq_n_f32(c->gp);
    const float32x4_t v_al = vdupq_n_f32(c->alpha);
    const float32x4_t v_dts = vdupq_n_f32(c->dt_stage);
    const float32x4_t v_dta = vdupq_n_f32(c->dt_acc);
    const float32x4_t v_sdl = vdupq_n_f32(c->sot_c_dl);
    const float32x4_t v_sfl = vdupq_n_f32(c->sot_c_fl);
    const float32x4_t v_psx = vdupq_n_f32(c->psx);
    const float32x4_t v_psy = vdupq_n_f32(c->psy);
    const float32x4_t v_ux = vdupq_n_f32(c->zl_ux_dx);
    const float32x4_t v_uy = vdupq_n_f32(c->zl_uy_dy);
    const float32x4_t v_zc1 = vdupq_n_f32(c->zl_c1);
    const float32x4_t v_zc2 = vdupq_n_f32(c->zl_c2);

    for (uint32_t y = y0; y < y1; y++) {
        const int has_ym = periodic || (y > 0u);
        const int has_yp = periodic || (y + 1u < ny);
        const uint32_t ym = y > 0u ? (y - 1u) : (periodic ? ny - 1u : 0u);
        const uint32_t yp = (y + 1u < ny) ? (y + 1u) : (periodic ? 0u : ny - 1u);
        const size_t base = (size_t)y * nx;
        const size_t bym = (size_t)ym * nx;
        const size_t byp = (size_t)yp * nx;

        uint32_t x = 0u;
        // 4-wide NEON interior path when both y-neighbors exist (all rows for periodic)
        if (has_ym && has_yp && nx >= 6u) {
            x = 1u;
            for (; x + 4u <= nx - 1u; x += 4u) {
                const size_t idx = base + x;
                float32x4_t mx = vld1q_f32(sx + idx);
                float32x4_t my = vld1q_f32(sy + idx);
                float32x4_t mz = vld1q_f32(sz + idx);

                float32x4_t mx_xm = vld1q_f32(sx + idx - 1u);
                float32x4_t mx_xp = vld1q_f32(sx + idx + 1u);
                float32x4_t my_xm = vld1q_f32(sy + idx - 1u);
                float32x4_t my_xp = vld1q_f32(sy + idx + 1u);
                float32x4_t mz_xm = vld1q_f32(sz + idx - 1u);
                float32x4_t mz_xp = vld1q_f32(sz + idx + 1u);

                float32x4_t mx_ym = vld1q_f32(sx + bym + x);
                float32x4_t mx_yp = vld1q_f32(sx + byp + x);
                float32x4_t my_ym = vld1q_f32(sy + bym + x);
                float32x4_t my_yp = vld1q_f32(sy + byp + x);
                float32x4_t mz_ym = vld1q_f32(sz + bym + x);
                float32x4_t mz_yp = vld1q_f32(sz + byp + x);

                float32x4_t hx = v_hx0, hy = v_hy0, hz = v_hz0;
                if (c->has_ex) {
                    hx = vfmaq_f32(hx, v_cex, vsubq_f32(vaddq_f32(mx_xm, mx_xp), vmulq_f32(v_two, mx)));
                    hy = vfmaq_f32(hy, v_cex, vsubq_f32(vaddq_f32(my_xm, my_xp), vmulq_f32(v_two, my)));
                    hz = vfmaq_f32(hz, v_cex, vsubq_f32(vaddq_f32(mz_xm, mz_xp), vmulq_f32(v_two, mz)));
                    hx = vfmaq_f32(hx, v_cey, vsubq_f32(vaddq_f32(mx_ym, mx_yp), vmulq_f32(v_two, mx)));
                    hy = vfmaq_f32(hy, v_cey, vsubq_f32(vaddq_f32(my_ym, my_yp), vmulq_f32(v_two, my)));
                    hz = vfmaq_f32(hz, v_cey, vsubq_f32(vaddq_f32(mz_ym, mz_yp), vmulq_f32(v_two, mz)));
                }
                if (c->has_ani) {
                    hz = vfmaq_f32(hz, v_cani, mz);
                }
                if (c->has_dmi) {
                    float32x4_t mz_dx = vsubq_f32(mz_xp, mz_xm);
                    float32x4_t mz_dy = vsubq_f32(mz_yp, mz_ym);
                    if (is_int) {
                        float32x4_t mx_dx = vsubq_f32(mx_xp, mx_xm);
                        float32x4_t my_dy = vsubq_f32(my_yp, my_ym);
                        hx = vfmaq_f32(hx, v_cdx, mz_dx);
                        hy = vfmaq_f32(hy, v_cdy, mz_dy);
                        hz = vfmsq_f32(vfmsq_f32(hz, v_cdx, mx_dx), v_cdy, my_dy);
                    } else {
                        float32x4_t my_dx = vsubq_f32(my_xp, my_xm);
                        float32x4_t mx_dy = vsubq_f32(mx_yp, mx_ym);
                        hx = vfmsq_f32(hx, v_cdy, mz_dy);
                        hy = vfmaq_f32(hy, v_cdx, mz_dx);
                        hz = vfmaq_f32(vfmsq_f32(hz, v_cdx, my_dx), v_cdy, mx_dy);
                    }
                }
                float32x4_t c1x = vfmsq_f32(vmulq_f32(my, hz), mz, hy);
                float32x4_t c1y = vfmsq_f32(vmulq_f32(mz, hx), mx, hz);
                float32x4_t c1z = vfmsq_f32(vmulq_f32(mx, hy), my, hx);
                float32x4_t c2x = vfmsq_f32(vmulq_f32(my, c1z), mz, c1y);
                float32x4_t c2y = vfmsq_f32(vmulq_f32(mz, c1x), mx, c1z);
                float32x4_t c2z = vfmsq_f32(vmulq_f32(mx, c1y), my, c1x);
                float32x4_t kx = vnegq_f32(vmulq_f32(v_gp, vfmaq_f32(c1x, v_al, c2x)));
                float32x4_t ky = vnegq_f32(vmulq_f32(v_gp, vfmaq_f32(c1y, v_al, c2y)));
                float32x4_t kz = vnegq_f32(vmulq_f32(v_gp, vfmaq_f32(c1z, v_al, c2z)));

                if (c->has_sot) {
                    // p = (psx, psy, 0)
                    float32x4_t q1x = vnegq_f32(vmulq_f32(mz, v_psy));
                    float32x4_t q1y = vmulq_f32(mz, v_psx);
                    float32x4_t q1z = vfmsq_f32(vmulq_f32(mx, v_psy), my, v_psx);
                    float32x4_t q2x = vfmsq_f32(vmulq_f32(my, q1z), mz, q1y);
                    float32x4_t q2y = vfmsq_f32(vmulq_f32(mz, q1x), mx, q1z);
                    float32x4_t q2z = vfmsq_f32(vmulq_f32(mx, q1y), my, q1x);
                    kx = vfmaq_f32(vfmsq_f32(kx, v_sfl, q1x), v_sdl, q2x);
                    ky = vfmaq_f32(vfmsq_f32(ky, v_sfl, q1y), v_sdl, q2y);
                    kz = vfmaq_f32(vfmsq_f32(kz, v_sfl, q1z), v_sdl, q2z);
                }
                if (c->has_zl) {
                    float32x4_t ux_x = vfmaq_f32(vmulq_f32(v_ux, vsubq_f32(mx_xp, mx_xm)), v_uy, vsubq_f32(mx_yp, mx_ym));
                    float32x4_t ux_y = vfmaq_f32(vmulq_f32(v_ux, vsubq_f32(my_xp, my_xm)), v_uy, vsubq_f32(my_yp, my_ym));
                    float32x4_t ux_z = vfmaq_f32(vmulq_f32(v_ux, vsubq_f32(mz_xp, mz_xm)), v_uy, vsubq_f32(mz_yp, mz_ym));
                    float32x4_t z1x = vfmsq_f32(vmulq_f32(my, ux_z), mz, ux_y);
                    float32x4_t z1y = vfmsq_f32(vmulq_f32(mz, ux_x), mx, ux_z);
                    float32x4_t z1z = vfmsq_f32(vmulq_f32(mx, ux_y), my, ux_x);
                    float32x4_t z2x = vfmsq_f32(vmulq_f32(my, z1z), mz, z1y);
                    float32x4_t z2y = vfmsq_f32(vmulq_f32(mz, z1x), mx, z1z);
                    float32x4_t z2z = vfmsq_f32(vmulq_f32(mx, z1y), my, z1x);
                    kx = vfmaq_f32(vfmaq_f32(kx, v_zc1, z2x), v_zc2, z1x);
                    ky = vfmaq_f32(vfmaq_f32(ky, v_zc1, z2y), v_zc2, z1y);
                    kz = vfmaq_f32(vfmaq_f32(kz, v_zc1, z2z), v_zc2, z1z);
                }

                if (!neon_all_finite_f32(kx) || !neon_all_finite_f32(ky) ||
                    !neon_all_finite_f32(kz)) {
                    lfl |= BM_MAG_ST_NONFINITE;
                }
                if (c->stage_mode == 0) {
                    vst1q_f32(ax + idx, vfmaq_f32(mx, v_dta, kx));
                    vst1q_f32(ay + idx, vfmaq_f32(my, v_dta, ky));
                    vst1q_f32(az + idx, vfmaq_f32(mz, v_dta, kz));
                    vst1q_f32(dx + idx, vfmaq_f32(mx, v_dts, kx));
                    vst1q_f32(dy + idx, vfmaq_f32(my, v_dts, ky));
                    vst1q_f32(dz + idx, vfmaq_f32(mz, v_dts, kz));
                } else if (c->stage_mode == 1) {
                    vst1q_f32(ax + idx, vfmaq_f32(vld1q_f32(ax + idx), v_dta, kx));
                    vst1q_f32(ay + idx, vfmaq_f32(vld1q_f32(ay + idx), v_dta, ky));
                    vst1q_f32(az + idx, vfmaq_f32(vld1q_f32(az + idx), v_dta, kz));
                    vst1q_f32(dx + idx, vfmaq_f32(vld1q_f32(cx + idx), v_dts, kx));
                    vst1q_f32(dy + idx, vfmaq_f32(vld1q_f32(cy + idx), v_dts, ky));
                    vst1q_f32(dz + idx, vfmaq_f32(vld1q_f32(cz + idx), v_dts, kz));
                } else {
                    float32x4_t nxv = vfmaq_f32(vld1q_f32(ax + idx), v_dta, kx);
                    float32x4_t nyv = vfmaq_f32(vld1q_f32(ay + idx), v_dta, ky);
                    float32x4_t nzv = vfmaq_f32(vld1q_f32(az + idx), v_dta, kz);
                    float32x4_t r2 = vfmaq_f32(
                        vfmaq_f32(vmulq_f32(nxv, nxv), nyv, nyv), nzv, nzv);
                    float32x4_t nrm = vsqrtq_f32(r2);
                    if (!neon_all_finite_f32(nrm) ||
                        vminvq_f32(nrm) < 1e-6f || vmaxvq_f32(nrm) > 1e6f) {
                        float tnx[4], tny[4], tnz[4];
                        vst1q_f32(tnx, nxv);
                        vst1q_f32(tny, nyv);
                        vst1q_f32(tnz, nzv);
                        for (uint32_t k = 0u; k < 4u; k++) {
                            float ux, uy, uz;
                            if (safe_norm3_f(tnx[k], tny[k], tnz[k], &ux, &uy, &uz) <= 0) {
                                lfl |= BM_MAG_ST_NONFINITE;
                                ux = 0.0f; uy = 0.0f; uz = 1.0f;
                            }
                            dx[idx + k] = ux; dy[idx + k] = uy; dz[idx + k] = uz;
                        }
                    } else {
                        vst1q_f32(dx + idx, vdivq_f32(nxv, nrm));
                        vst1q_f32(dy + idx, vdivq_f32(nyv, nrm));
                        vst1q_f32(dz + idx, vdivq_f32(nzv, nrm));
                    }
                }
            }
        }

        // Scalar boundary / tail loop
        uint32_t n_passes = (has_ym && has_yp && nx >= 6u) ? 2u : 1u;
        for (uint32_t pass = 0u; pass < n_passes; pass++) {
            uint32_t xs = (n_passes == 1u) ? 0u : (pass == 0u ? 0u : x);
            uint32_t xe = (n_passes == 1u) ? nx : (pass == 0u ? 1u : nx);
            for (uint32_t xi = xs; xi < xe; xi++) {
                const int has_xm = periodic || (xi > 0u);
                const int has_xp = periodic || (xi + 1u < nx);
                const uint32_t xm = xi > 0u ? (xi - 1u) : (periodic ? nx - 1u : 0u);
                const uint32_t xp = (xi + 1u < nx) ? (xi + 1u) : (periodic ? 0u : nx - 1u);
                const size_t idx = base + xi;
                const float mx = sx[idx], my = sy[idx], mz = sz[idx];
                float hx = c->hx0, hy = c->hy0, hz = c->hz0;
                if (c->has_ex) {
                    hx += c->c_ex_x * (sx[base + xm] + sx[base + xp] - 2.0f * mx) +
                          c->c_ex_y * (sx[bym + xi] + sx[byp + xi] - 2.0f * mx);
                    hy += c->c_ex_x * (sy[base + xm] + sy[base + xp] - 2.0f * my) +
                          c->c_ex_y * (sy[bym + xi] + sy[byp + xi] - 2.0f * my);
                    hz += c->c_ex_x * (sz[base + xm] + sz[base + xp] - 2.0f * mz) +
                          c->c_ex_y * (sz[bym + xi] + sz[byp + xi] - 2.0f * mz);
                }
                if (c->has_ani) hz += c->c_ani * mz;
                if (c->has_dmi) {
                    float mz_dx = (has_xp ? sz[base + xp] : 0.0f) - (has_xm ? sz[base + xm] : 0.0f);
                    float mz_dy = (has_yp ? sz[byp + xi] : 0.0f) - (has_ym ? sz[bym + xi] : 0.0f);
                    if (is_int) {
                        float mx_dx = (has_xp ? sx[base + xp] : 0.0f) - (has_xm ? sx[base + xm] : 0.0f);
                        float my_dy = (has_yp ? sy[byp + xi] : 0.0f) - (has_ym ? sy[bym + xi] : 0.0f);
                        hx += c->c_dmi_x * mz_dx;
                        hy += c->c_dmi_y * mz_dy;
                        hz -= c->c_dmi_x * mx_dx + c->c_dmi_y * my_dy;
                    } else {
                        float my_dx = (has_xp ? sy[base + xp] : 0.0f) - (has_xm ? sy[base + xm] : 0.0f);
                        float mx_dy = (has_yp ? sx[byp + xi] : 0.0f) - (has_ym ? sx[bym + xi] : 0.0f);
                        hx -= c->c_dmi_y * mz_dy;
                        hy += c->c_dmi_x * mz_dx;
                        hz += c->c_dmi_y * mx_dy - c->c_dmi_x * my_dx;
                    }
                }
                float c1x = my * hz - mz * hy;
                float c1y = mz * hx - mx * hz;
                float c1z = mx * hy - my * hx;
                float c2x = my * c1z - mz * c1y;
                float c2y = mz * c1x - mx * c1z;
                float c2z = mx * c1y - my * c1x;
                float kx = -c->gp * (c1x + c->alpha * c2x);
                float ky = -c->gp * (c1y + c->alpha * c2y);
                float kz = -c->gp * (c1z + c->alpha * c2z);
                if (c->has_sot) {
                    float q1x = -mz * c->psy;
                    float q1y = mz * c->psx;
                    float q1z = mx * c->psy - my * c->psx;
                    float q2x = my * q1z - mz * q1y;
                    float q2y = mz * q1x - mx * q1z;
                    float q2z = mx * q1y - my * q1x;
                    kx += c->sot_c_dl * q2x - c->sot_c_fl * q1x;
                    ky += c->sot_c_dl * q2y - c->sot_c_fl * q1y;
                    kz += c->sot_c_dl * q2z - c->sot_c_fl * q1z;
                }
                if (c->has_zl) {
                    float ux_x = c->zl_ux_dx * (sx[base + xp] - sx[base + xm]) +
                                 c->zl_uy_dy * (sx[byp + xi] - sx[bym + xi]);
                    float ux_y = c->zl_ux_dx * (sy[base + xp] - sy[base + xm]) +
                                 c->zl_uy_dy * (sy[byp + xi] - sy[bym + xi]);
                    float ux_z = c->zl_ux_dx * (sz[base + xp] - sz[base + xm]) +
                                 c->zl_uy_dy * (sz[byp + xi] - sz[bym + xi]);
                    float z1x = my * ux_z - mz * ux_y;
                    float z1y = mz * ux_x - mx * ux_z;
                    float z1z = mx * ux_y - my * ux_x;
                    float z2x = my * z1z - mz * z1y;
                    float z2y = mz * z1x - mx * z1z;
                    float z2z = mx * z1y - my * z1x;
                    kx += c->zl_c1 * z2x + c->zl_c2 * z1x;
                    ky += c->zl_c1 * z2y + c->zl_c2 * z1y;
                    kz += c->zl_c1 * z2z + c->zl_c2 * z1z;
                }
                if (!isfinite(kx) || !isfinite(ky) || !isfinite(kz)) {
                    lfl |= BM_MAG_ST_NONFINITE;
                }
                if (c->stage_mode == 0) {
                    ax[idx] = mx + c->dt_acc * kx;
                    ay[idx] = my + c->dt_acc * ky;
                    az[idx] = mz + c->dt_acc * kz;
                    dx[idx] = mx + c->dt_stage * kx;
                    dy[idx] = my + c->dt_stage * ky;
                    dz[idx] = mz + c->dt_stage * kz;
                } else if (c->stage_mode == 1) {
                    ax[idx] += c->dt_acc * kx;
                    ay[idx] += c->dt_acc * ky;
                    az[idx] += c->dt_acc * kz;
                    dx[idx] = cx[idx] + c->dt_stage * kx;
                    dy[idx] = cy[idx] + c->dt_stage * ky;
                    dz[idx] = cz[idx] + c->dt_stage * kz;
                } else {
                    float ux, uy, uz;
                    if (fast_renorm3_f(ax[idx] + c->dt_acc * kx,
                                       ay[idx] + c->dt_acc * ky,
                                       az[idx] + c->dt_acc * kz, &ux, &uy,
                                       &uz) <= 0) {
                        lfl |= BM_MAG_ST_NONFINITE;
                        ux = 0.0f; uy = 0.0f; uz = 1.0f;
                    }
                    dx[idx] = ux; dy[idx] = uy; dz[idx] = uz;
                }
            }
        }
    }
    if (lfl != 0u) atomic_fetch_or_explicit(&c->flags, lfl, memory_order_relaxed);
}

static inline double berg_luscher_tri_d(double x1, double y1, double z1,
                                        double x2, double y2, double z2,
                                        double x3, double y3, double z3)
{
    double cx = y2 * z3 - z2 * y3;
    double cy = z2 * x3 - x2 * z3;
    double cz = x2 * y3 - y2 * x3;
    double num = x1 * cx + y1 * cy + z1 * cz;
    double d12 = x1 * x2 + y1 * y2 + z1 * z2;
    double d23 = x2 * x3 + y2 * y3 + z2 * z3;
    double d31 = x3 * x1 + y3 * y1 + z3 * z1;
    double den = 1.0 + d12 + d23 + d31;
    if (num == 0.0 && den == 0.0) return 0.0;
    return 2.0 * atan2(num, den);
}

bm_status bm_cpu_mag_skyrmion_f32(
    const float *m_in, float *m_out, float *q_density_out, float *energy_out,
    float *metrics_out, const bm_mag_skyrmion_params *params, bm_mag_info *info)
{
    bm_status st = bm_mag_skyrmion_params_check(params);
    if (st != BM_OK) return st;
    if (m_in == NULL || m_out == NULL) return BM_ERR_ARG;

    const uint32_t nx = params->nx, ny = params->ny;
    const size_t n = (size_t)nx * ny;
    const size_t b3 = n * 3u * sizeof(float);
    const size_t b1 = n * sizeof(float);
    const mag_ptr_range outs[4] = {
        {m_out, b3}, {q_density_out, q_density_out ? b1 : 0u},
        {energy_out, energy_out ? b1 : 0u},
        {metrics_out, metrics_out ? 4u * sizeof(float) : 0u}};
    const mag_ptr_range ins[1] = {{m_in, b3}};
    if (check_cpu_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

    int sl_a = -1, sl_b = -1, sl_c = -1, sl_d = -1;
    float *buf_cur = (float *)mag_scratch_alloc(b3, &sl_a);
    float *buf_acc = (float *)mag_scratch_alloc(b3, &sl_b);
    float *buf_s0 = (float *)mag_scratch_alloc(b3, &sl_c);
    float *buf_s1 = (float *)mag_scratch_alloc(b3, &sl_d);
    if (!buf_cur || !buf_acc || !buf_s0 || !buf_s1) {
        mag_scratch_free(buf_s1, sl_d);
        mag_scratch_free(buf_s0, sl_c);
        mag_scratch_free(buf_acc, sl_b);
        mag_scratch_free(buf_cur, sl_a);
        return BM_ERR_MEMORY;
    }

    uint32_t fl = 0u;
    for (size_t i = 0u; i < n; i++) {
        float ux, uy, uz;
        int ok = safe_norm3_f(m_in[i], m_in[n + i], m_in[2u * n + i], &ux, &uy,
                              &uz);
        if (ok < 0) fl |= BM_MAG_ST_NONFINITE;
        else if (ok == 0) fl |= BM_MAG_ST_RANGE;
        else {
            buf_cur[i] = ux;
            buf_cur[n + i] = uy;
            buf_cur[2u * n + i] = uz;
        }
    }
    if (fl != 0u) {
        mag_scratch_free(buf_s1, sl_d);
        mag_scratch_free(buf_s0, sl_c);
        mag_scratch_free(buf_acc, sl_b);
        mag_scratch_free(buf_cur, sl_a);
        return flags_to_status(fl);
    }

    const float mu0_ms = params->mu0 * params->m_s;
    const float a2p1 = 1.0f + params->alpha * params->alpha;
    const float gp = params->gamma / a2p1;
    sky_stage_ctx sc;
    memset(&sc, 0, sizeof sc);
    sc.nx = nx;
    sc.ny = ny;
    sc.dmi_type = params->dmi_type;
    sc.bc = params->bc;
    sc.hx0 = params->h_ext[0];
    sc.hy0 = params->h_ext[1];
    sc.hz0 = params->h_ext[2];
    sc.gp = gp;
    sc.alpha = params->alpha;
    sc.has_ex = (params->a_ex > 0.0f);
    if (sc.has_ex) {
        float c_ex = (2.0f * params->a_ex) / mu0_ms;
        sc.c_ex_x = c_ex / (params->dx * params->dx);
        sc.c_ex_y = c_ex / (params->dy * params->dy);
    }
    sc.has_ani = (params->k_u != 0.0f);
    if (sc.has_ani) sc.c_ani = (2.0f * params->k_u) / mu0_ms;
    sc.has_dmi = (params->d_dmi != 0.0f);
    if (sc.has_dmi) {
        // Exact bond-sum prefactor: D / (mu0 * Ms * h) = (2D/(mu0*Ms)) / (2h)
        float cd = params->d_dmi / mu0_ms;
        sc.c_dmi_x = cd / params->dx;
        sc.c_dmi_y = cd / params->dy;
    }
    sc.has_sot = (params->sot_dl != 0.0f || params->sot_fl != 0.0f);
    if (sc.has_sot) {
        float jx, jy, jz;
        safe_norm3_f(params->j_dir[0], params->j_dir[1], 0.0f, &jx, &jy, &jz);
        // p_SOT = z_hat x J_hat = (-jy, jx, 0)
        sc.psx = -jy;
        sc.psy = jx;
        sc.sot_c_dl = gp * (params->sot_dl - params->alpha * params->sot_fl);
        sc.sot_c_fl = gp * (params->sot_fl + params->alpha * params->sot_dl);
    }
    sc.has_zl = (params->u_zl[0] != 0.0f || params->u_zl[1] != 0.0f);
    if (sc.has_zl) {
        sc.zl_ux_dx = 0.5f * (params->u_zl[0] / params->dx);
        sc.zl_uy_dy = 0.5f * (params->u_zl[1] / params->dy);
        sc.zl_c1 = (1.0f + params->alpha * params->beta_zl) / a2p1;
        sc.zl_c2 = (params->beta_zl - params->alpha) / a2p1;
    }
    atomic_init(&sc.flags, 0u);

    const uint32_t nt = resolve_threads(params->threads, ny, 4u);
    const float dt = params->dt;
    float *cur = buf_cur;
    float *nxt = m_out;

    for (uint32_t step = 0u; step < params->n_steps; step++) {
        float *step_dst = (step + 1u == params->n_steps) ? m_out : nxt;
        if (params->integrator == BM_MAG_INT_RK4) {
            sc.m_src = cur; sc.m_cur = cur; sc.m_acc = buf_acc; sc.m_dst = buf_s0;
            sc.dt_acc = dt * (1.0f / 6.0f); sc.dt_stage = dt * 0.5f; sc.stage_mode = 0;
            mag_pool_run(sky_stage_worker, &sc, nt);
            sc.m_src = buf_s0; sc.m_dst = buf_s1;
            sc.dt_acc = dt * (1.0f / 3.0f); sc.dt_stage = dt * 0.5f; sc.stage_mode = 1;
            mag_pool_run(sky_stage_worker, &sc, nt);
            sc.m_src = buf_s1; sc.m_dst = buf_s0;
            sc.dt_acc = dt * (1.0f / 3.0f); sc.dt_stage = dt; sc.stage_mode = 1;
            mag_pool_run(sky_stage_worker, &sc, nt);
            sc.m_src = buf_s0; sc.m_dst = step_dst;
            sc.dt_acc = dt * (1.0f / 6.0f); sc.dt_stage = 0.0f; sc.stage_mode = 2;
            mag_pool_run(sky_stage_worker, &sc, nt);
        } else {
            sc.m_src = cur; sc.m_cur = cur; sc.m_acc = buf_acc; sc.m_dst = buf_s0;
            sc.dt_acc = dt * 0.5f; sc.dt_stage = dt; sc.stage_mode = 0;
            mag_pool_run(sky_stage_worker, &sc, nt);
            sc.m_src = buf_s0; sc.m_dst = step_dst;
            sc.dt_acc = dt * 0.5f; sc.dt_stage = 0.0f; sc.stage_mode = 2;
            mag_pool_run(sky_stage_worker, &sc, nt);
        }
        uint32_t sfl = atomic_load_explicit(&sc.flags, memory_order_relaxed);
        if (sfl != 0u) {
            mag_scratch_free(buf_s1, sl_d);
            mag_scratch_free(buf_s0, sl_c);
            mag_scratch_free(buf_acc, sl_b);
            mag_scratch_free(buf_cur, sl_a);
            return flags_to_status(sfl);
        }
        if (step + 1u < params->n_steps) {
            float *tmp = cur;
            cur = step_dst;
            nxt = tmp;
        }
    }

    mag_scratch_free(buf_s1, sl_d);
    mag_scratch_free(buf_s0, sl_c);
    mag_scratch_free(buf_acc, sl_b);
    mag_scratch_free(buf_cur, sl_a);

    // Compute Berg-Luscher Q, guiding center (X_c, Y_c), energy, and info
    const int periodic = (params->bc == BM_MAG_BC_PERIODIC);
    const int is_int = (params->dmi_type == BM_MAG_DMI_INTERFACIAL);
    const float *ox = m_out, *oy = m_out + n, *oz = m_out + 2u * n;
    const double vol_cell =
        (double)params->dx * (double)params->dy * (double)params->thickness;
    double q_sum = 0.0, q_abs = 0.0;
    double cx_s = 0.0, cy_s = 0.0, cx_a = 0.0, cy_a = 0.0;
    double sx_cos = 0.0, sx_sin = 0.0, sy_cos = 0.0, sy_sin = 0.0;
    double tot_e = 0.0, r_sc = 0.0, r_ss = 0.0, pk = 0.0;

    if (q_density_out != NULL || energy_out != NULL || metrics_out != NULL ||
        info != NULL) {
        for (uint32_t y = 0u; y < ny; y++) {
            const int has_ym = periodic || (y > 0u);
            const int has_yp = periodic || (y + 1u < ny);
            const uint32_t ym = y > 0u ? (y - 1u) : (periodic ? ny - 1u : 0u);
            const uint32_t yp =
                (y + 1u < ny) ? (y + 1u) : (periodic ? 0u : ny - 1u);
            const size_t base = (size_t)y * nx;
            const size_t bym = (size_t)ym * nx;
            const size_t byp = (size_t)yp * nx;
            const double ang_y =
                BM_MAG_TWO_PI * ((double)y + 0.5) / (double)ny;
            const double cay = cos(ang_y), say = sin(ang_y);

            for (uint32_t x = 0u; x < nx; x++) {
                const int has_xm = periodic || (x > 0u);
                const int has_xp = periodic || (x + 1u < nx);
                const uint32_t xm =
                    x > 0u ? (x - 1u) : (periodic ? nx - 1u : 0u);
                const uint32_t xp =
                    (x + 1u < nx) ? (x + 1u) : (periodic ? 0u : nx - 1u);
                const size_t idx = base + x;
                const float mx = ox[idx], my = oy[idx], mz = oz[idx];

                double q_loc = 0.0;
                if (has_xp && has_yp) {
                    const size_t i10 = base + xp;
                    const size_t i11 = byp + xp;
                    const size_t i01 = byp + x;
                    double w1 = berg_luscher_tri_d(
                        mx, my, mz, ox[i10], oy[i10], oz[i10], ox[i11],
                        oy[i11], oz[i11]);
                    double w2 = berg_luscher_tri_d(
                        mx, my, mz, ox[i11], oy[i11], oz[i11], ox[i01],
                        oy[i01], oz[i01]);
                    q_loc = (w1 + w2) / BM_MAG_FOUR_PI;
                    double aq = fabs(q_loc);
                    q_sum += q_loc;
                    q_abs += aq;
                    double px_pos = ((double)x + 0.5) * (double)params->dx;
                    double py_pos = ((double)y + 0.5) * (double)params->dy;
                    cx_s += px_pos * q_loc;
                    cy_s += py_pos * q_loc;
                    cx_a += px_pos * aq;
                    cy_a += py_pos * aq;
                    if (periodic) {
                        double ang_x =
                            BM_MAG_TWO_PI * ((double)x + 0.5) / (double)nx;
                        sx_cos += q_loc * cos(ang_x);
                        sx_sin += q_loc * sin(ang_x);
                        sy_cos += q_loc * cay;
                        sy_sin += q_loc * say;
                    }
                }
                if (q_density_out != NULL) q_density_out[idx] = (float)q_loc;

                double h_ex_x = 0.0, h_ex_y = 0.0, h_ex_z = 0.0;
                if (sc.has_ex) {
                    h_ex_x = (double)sc.c_ex_x * (ox[base + xm] + ox[base + xp] - 2.0 * mx) +
                             (double)sc.c_ex_y * (ox[bym + x] + ox[byp + x] - 2.0 * mx);
                    h_ex_y = (double)sc.c_ex_x * (oy[base + xm] + oy[base + xp] - 2.0 * my) +
                             (double)sc.c_ex_y * (oy[bym + x] + oy[byp + x] - 2.0 * my);
                    h_ex_z = (double)sc.c_ex_x * (oz[base + xm] + oz[base + xp] - 2.0 * mz) +
                             (double)sc.c_ex_y * (oz[bym + x] + oz[byp + x] - 2.0 * mz);
                }
                double h_dm_x = 0.0, h_dm_y = 0.0, h_dm_z = 0.0;
                if (sc.has_dmi) {
                    double mz_dx = (has_xp ? oz[base + xp] : 0.0) - (has_xm ? oz[base + xm] : 0.0);
                    double mz_dy = (has_yp ? oz[byp + x] : 0.0) - (has_ym ? oz[bym + x] : 0.0);
                    if (is_int) {
                        double mx_dx = (has_xp ? ox[base + xp] : 0.0) - (has_xm ? ox[base + xm] : 0.0);
                        double my_dy = (has_yp ? oy[byp + x] : 0.0) - (has_ym ? oy[bym + x] : 0.0);
                        h_dm_x = (double)sc.c_dmi_x * mz_dx;
                        h_dm_y = (double)sc.c_dmi_y * mz_dy;
                        h_dm_z = -(double)sc.c_dmi_x * mx_dx - (double)sc.c_dmi_y * my_dy;
                    } else {
                        double my_dx = (has_xp ? oy[base + xp] : 0.0) - (has_xm ? oy[base + xm] : 0.0);
                        double mx_dy = (has_yp ? ox[byp + x] : 0.0) - (has_ym ? ox[bym + x] : 0.0);
                        h_dm_x = -(double)sc.c_dmi_y * mz_dy;
                        h_dm_y = (double)sc.c_dmi_x * mz_dx;
                        h_dm_z = (double)sc.c_dmi_y * mx_dy - (double)sc.c_dmi_x * my_dx;
                    }
                }
                double e_loc =
                    -0.5 * (double)mu0_ms *
                        ((double)mx * (h_ex_x + h_dm_x) +
                         (double)my * (h_ex_y + h_dm_y) +
                         (double)mz * (h_ex_z + h_dm_z)) -
                    (double)params->k_u * (double)mz * (double)mz -
                    (double)mu0_ms *
                        ((double)mx * sc.hx0 + (double)my * sc.hy0 +
                         (double)mz * sc.hz0);
                if (!isfinite(e_loc)) fl |= BM_MAG_ST_NONFINITE;
                if (energy_out != NULL) {
                    float ef = (float)e_loc;
                    if (!isfinite(ef)) fl |= BM_MAG_ST_NONFINITE;
                    energy_out[idx] = ef;
                }
                tot_e += e_loc;
                ssq_add_d(&r_sc, &r_ss, (double)mx);
                ssq_add_d(&r_sc, &r_ss, (double)my);
                ssq_add_d(&r_sc, &r_ss, (double)mz);
                pk = fmax(pk, fmax(fabs((double)mx),
                                   fmax(fabs((double)my), fabs((double)mz))));
            }
        }
        tot_e *= vol_cell;
        if (!isfinite(tot_e) || !isfinite(q_sum)) fl |= BM_MAG_ST_NONFINITE;
        if (metrics_out != NULL) {
            double xc = 0.5 * (double)nx * (double)params->dx;
            double yc = 0.5 * (double)ny * (double)params->dy;
            if (periodic && fabs(q_sum) > 1e-4) {
                double sgn = q_sum >= 0.0 ? 1.0 : -1.0;
                double tx = atan2(sgn * sx_sin, sgn * sx_cos);
                double ty = atan2(sgn * sy_sin, sgn * sy_cos);
                if (tx < 0.0) tx += BM_MAG_TWO_PI;
                if (ty < 0.0) ty += BM_MAG_TWO_PI;
                xc = (tx / BM_MAG_TWO_PI) * (double)nx * (double)params->dx;
                yc = (ty / BM_MAG_TWO_PI) * (double)ny * (double)params->dy;
            } else if (fabs(q_sum) > 1e-4) {
                xc = cx_s / q_sum;
                yc = cy_s / q_sum;
            } else if (q_abs > 1e-6) {
                xc = cx_a / q_abs;
                yc = cy_a / q_abs;
            }
            metrics_out[0] = (float)q_sum;
            metrics_out[1] = (float)xc;
            metrics_out[2] = (float)yc;
            metrics_out[3] = (float)tot_e;
            if (!isfinite(metrics_out[0]) || !isfinite(metrics_out[1]) ||
                !isfinite(metrics_out[2]) || !isfinite(metrics_out[3])) {
                fl |= BM_MAG_ST_NONFINITE;
            }
        }
    }

    if (fl != 0u) return flags_to_status(fl);
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)n;
        info->iterations = params->n_steps;
        info->total_value = tot_e;
        info->aux_value = q_sum;
        info->output_rms = ssq_rms_d(r_sc, r_ss, n * 3u);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Stoner-Wohlfarth Single-Domain Hysteresis Loops
// ---------------------------------------------------------------------------

static inline double sw_energy_d(double th, double psi, double hk, double hc,
                                 double h)
{
    double phi = th - psi;
    double s1 = sin(phi);
    double e = 0.5 * hk * s1 * s1 - h * cos(th);
    if (hc != 0.0) {
        double s2 = sin(2.0 * phi);
        e += 0.125 * hc * s2 * s2;
    }
    return e;
}

static double sw_solve_step_d(double th, double psi, double hk, double hc,
                              double h, uint32_t max_iters, double tol)
{
    double hsc = fmax(fabs(hk) + fabs(hc), fmax(fabs(h), 1e-30));
    for (uint32_t it = 0u; it < max_iters; it++) {
        double phi = th - psi;
        double g = 0.5 * hk * sin(2.0 * phi) + h * sin(th);
        double curv = hk * cos(2.0 * phi) + h * cos(th);
        if (hc != 0.0) {
            g += 0.25 * hc * sin(4.0 * phi);
            curv += hc * cos(4.0 * phi);
        }
        g /= hsc;
        curv /= hsc;
        if (fabs(g) <= tol && curv > 1e-7) break;
        double e0 = sw_energy_d(th, psi, hk, hc, h);
        if (curv > 1e-4 && fabs(g) < 0.5 * curv) {
            double d = -g / curv;
            if (d > 0.5) d = 0.5;
            if (d < -0.5) d = -0.5;
            if (sw_energy_d(th + d, psi, hk, hc, h) <= e0 + 1e-10 * hsc) {
                th += d;
                continue;
            }
        }
        double sgn = (g > 1e-8) ? -1.0 : 1.0;
        if (fabs(g) <= 1e-7 && curv < 0.0) {
            if (sw_energy_d(th + 1e-3, psi, hk, hc, h) > e0) sgn = -1.0;
        }
        double step = (curv <= 1e-4) ? 0.25 : fmin(0.5, fmax(0.05, fabs(g)));
        int moved = 0;
        for (int ls = 0; ls < 12; ls++) {
            if (sw_energy_d(th + sgn * step, psi, hk, hc, h) <
                e0 - 1e-12 * hsc) {
                th += sgn * step;
                moved = 1;
                break;
            }
            step *= 0.5;
        }
        if (!moved) {
            if (fabs(g) <= tol && curv >= -1e-6) break;
            th += sgn * 1e-4;
        }
    }
    return th;
}

typedef struct hyst_cpu_ctx {
    const float *grains_in;
    float *loop_out;
    float *metrics_out;
    float *theta_out;
    const bm_mag_hysteresis_params *params;
    uint32_t g0, g1;
    int want_stats;
    _Atomic uint32_t flags;
    double tot_p[BM_MAG_MAX_THREADS];
    double aux_p[BM_MAG_MAX_THREADS];
    double sc_p[BM_MAG_MAX_THREADS];
    double ss_p[BM_MAG_MAX_THREADS];
    double pk_p[BM_MAG_MAX_THREADS];
} hyst_cpu_ctx;

static void hyst_cpu_worker(void *raw, uint32_t part, uint32_t parts)
{
    hyst_cpu_ctx *c = (hyst_cpu_ctx *)raw;
    const uint32_t total = c->g1 - c->g0;
    const uint32_t b0 = c->g0 + (uint32_t)(((uint64_t)total * part) / parts);
    const uint32_t b1 =
        c->g0 + (uint32_t)(((uint64_t)total * (part + 1u)) / parts);
    const uint32_t nf = c->params->n_field_steps;
    const uint32_t n2 = 2u * nf;
    const uint32_t max_it = c->params->max_iters;
    const double hmax = (double)c->params->h_max;
    const double mu0 = (double)c->params->mu0;
    const double tol = (double)c->params->tol;
    const double inv_nfm1 = 1.0 / (double)(nf - 1u);
    const double dh = 2.0 * hmax * inv_nfm1;

    uint32_t lfl = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t g = b0; g < b1; g++) {
        const float *gp = c->grains_in + (size_t)g * 4u;
        float psi_f = gp[0], ku_f = gp[1], ms_f = gp[2], kc_f = gp[3];
        if (!isfinite(psi_f) || !isfinite(ku_f) || !isfinite(ms_f) ||
            !isfinite(kc_f)) {
            lfl |= BM_MAG_ST_NONFINITE;
            continue;
        }
        float mu0_ms_f = c->params->mu0 * ms_f;
        if (ku_f < 0.0f || !(ms_f > 0.0f) || !check_pos_f32(mu0_ms_f)) {
            lfl |= BM_MAG_ST_RANGE;
            continue;
        }
        float hk_f = ku_f > 0.0f ? (2.0f * ku_f) / mu0_ms_f : 0.0f;
        float hc_f = kc_f != 0.0f ? (2.0f * kc_f) / mu0_ms_f : 0.0f;
        if (!isfinite(hk_f) || !isfinite(hc_f)) {
            lfl |= BM_MAG_ST_RANGE;
            continue;
        }
        const double psi = (double)psi_f;
        const double hk = (double)hk_f;
        const double hc = (double)hc_f;
        const double mu0_ms = mu0 * (double)ms_f;
        float *lout = c->loop_out + (size_t)g * n2;
        float *tout =
            c->theta_out != NULL ? (c->theta_out + (size_t)g * n2) : NULL;

        // Down branch (+hmax -> -hmax) & symmetric up branch (-hmax -> +hmax)
        double th_d = 0.0;
        double th_u = BM_MAG_PI;
        double prev_th_d = 0.0;
        double best_jump = 0.0;
        uint32_t best_j = 0u;
        double best_th_hi = 0.0;

        for (uint32_t k = 0u; k < nf; k++) {
            double h_d = hmax * (1.0 - 2.0 * (double)k * inv_nfm1);
            th_d = sw_solve_step_d(th_d, psi, hk, hc, h_d, max_it, tol);
            th_u = sw_solve_step_d(th_u, psi, hk, hc, -h_d, max_it, tol);
            float md = (float)cos(th_d);
            float mu = (float)cos(th_u);
            if (!isfinite(md) || !isfinite(mu)) lfl |= BM_MAG_ST_NONFINITE;
            lout[k] = md;
            lout[nf + k] = mu;
            if (tout != NULL) {
                tout[k] = (float)th_d;
                tout[nf + k] = (float)th_u;
            }
            if (k > 0u) {
                double jmp = fabs((double)md - (double)lout[k - 1u]) +
                             fabs(th_d - prev_th_d);
                if (jmp > best_jump) {
                    best_jump = jmp;
                    best_j = k - 1u;
                    best_th_hi = prev_th_d;
                }
            }
            prev_th_d = th_d;
            if (c->want_stats) {
                ssq_add_d(&sc, &ss, (double)md);
                ssq_add_d(&sc, &ss, (double)mu);
                pk = fmax(pk, fmax(fabs((double)md), fabs((double)mu)));
            }
        }

        // Compute remanence M_r/M_s, coercivity H_c, energy loss, and H_sw
        double rev_err = 0.0;
        double loss = 0.0;
        for (uint32_t k = 0u; k < nf; k++) {
            double diff = (double)lout[k] - (double)lout[n2 - 1u - k];
            if (fabs(diff) > rev_err) rev_err = fabs(diff);
            if (k + 1u < nf) {
                double diff1 =
                    (double)lout[k + 1u] - (double)lout[n2 - 2u - k];
                loss += 0.5 * (diff + diff1) * dh;
            }
        }
        loss *= mu0_ms;
        if (loss < 0.0 && fabs(loss) < 1e-6 * mu0_ms * hmax) loss = 0.0;

        // Remanence M_r/M_s at H = 0 (index (nf - 1) / 2.0)
        double mr = 0.0;
        if ((nf & 1u) != 0u) {
            mr = (double)lout[(nf - 1u) >> 1u];
        } else {
            uint32_t k0 = (nf >> 1u) - 1u;
            mr = 0.5 * ((double)lout[k0] + (double)lout[k0 + 1u]);
        }

        // Switching field H_sw via bisection on irreversible jump bracket
        double h_sw = 0.0;
        if (rev_err > 1e-3 && best_jump > 0.15) {
            double hi = hmax * (1.0 - 2.0 * (double)best_j * inv_nfm1);
            double lo = hmax * (1.0 - 2.0 * (double)(best_j + 1u) * inv_nfm1);
            double th_hi = best_th_hi;
            for (int bi = 0; bi < 22; bi++) {
                double mid = 0.5 * (lo + hi);
                double tm = sw_solve_step_d(th_hi, psi, hk, hc, mid, max_it, tol);
                if (fabs(tm - th_hi) > 0.2) {
                    lo = mid;
                } else {
                    hi = mid;
                    th_hi = tm;
                }
            }
            h_sw = fabs(0.5 * (lo + hi));
        }

        // Coercivity H_c: first zero crossing of m_down(H)
        double h_c = 0.0;
        for (uint32_t k = 0u; k + 1u < nf; k++) {
            double m0 = (double)lout[k], m1 = (double)lout[k + 1u];
            if (m0 >= 0.0 && m1 <= 0.0) {
                double h0 = hmax * (1.0 - 2.0 * (double)k * inv_nfm1);
                double h1 = hmax * (1.0 - 2.0 * (double)(k + 1u) * inv_nfm1);
                if (k == best_j && h_sw > 0.0 && fabs(m0 - m1) > 0.3) {
                    h_c = h_sw;
                } else if (m0 - m1 > 1e-12) {
                    double frac = m0 / (m0 - m1);
                    h_c = fabs(h0 + frac * (h1 - h0));
                } else {
                    h_c = fabs(0.5 * (h0 + h1));
                }
                break;
            }
        }

        float *mout = c->metrics_out + (size_t)g * 4u;
        mout[0] = (float)h_c;
        mout[1] = (float)mr;
        mout[2] = (float)loss;
        mout[3] = (float)h_sw;
        if (!isfinite(mout[0]) || !isfinite(mout[1]) || !isfinite(mout[2]) ||
            !isfinite(mout[3])) {
            lfl |= BM_MAG_ST_NONFINITE;
        }
        tot += loss;
        aux += h_c;
    }

    if (lfl != 0u) atomic_fetch_or_explicit(&c->flags, lfl, memory_order_relaxed);
    c->tot_p[part] = tot;
    c->aux_p[part] = aux;
    c->sc_p[part] = sc;
    c->ss_p[part] = ss;
    c->pk_p[part] = pk;
}

BM_MAG_HIDDEN bm_status bm_mag_cpu_hysteresis_range(
    const float *grains_in, float *loop_out, float *metrics_out,
    float *theta_out, const bm_mag_hysteresis_params *params, uint32_t g0,
    uint32_t g1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (g0 >= g1) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    hyst_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.grains_in = grains_in;
    ctx.loop_out = loop_out;
    ctx.metrics_out = metrics_out;
    ctx.theta_out = theta_out;
    ctx.params = params;
    ctx.g0 = g0;
    ctx.g1 = g1;
    ctx.want_stats = (sc_out != NULL);
    atomic_init(&ctx.flags, 0u);

    uint32_t nt = resolve_threads(params->threads, g1 - g0, 4u);
    mag_pool_run(hyst_cpu_worker, &ctx, nt);
    uint32_t fl = atomic_load_explicit(&ctx.flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t p = 0u; p < nt; p++) {
        tot += ctx.tot_p[p];
        aux += ctx.aux_p[p];
        ssq_merge_d(&sc, &ss, ctx.sc_p[p], ctx.ss_p[p]);
        if (ctx.pk_p[p] > pk) pk = ctx.pk_p[p];
    }
    if (!isfinite(tot) || !isfinite(aux)) return BM_ERR_NONFINITE;
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_mag_hysteresis_f32(
    const float *grains_in, float *loop_out, float *metrics_out,
    float *theta_out, const bm_mag_hysteresis_params *params, bm_mag_info *info)
{
    bm_status st = bm_mag_hysteresis_params_check(params);
    if (st != BM_OK) return st;
    if (grains_in == NULL || loop_out == NULL || metrics_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->n_grains;
    const size_t n2 = 2u * (size_t)params->n_field_steps;
    const size_t b_g = (size_t)B * 4u * sizeof(float);
    const size_t b_l = (size_t)B * n2 * sizeof(float);
    const mag_ptr_range outs[3] = {
        {loop_out, b_l}, {metrics_out, b_g},
        {theta_out, theta_out ? b_l : 0u}};
    const mag_ptr_range ins[1] = {{grains_in, b_g}};
    if (check_cpu_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_mag_cpu_hysteresis_range(
        grains_in, loop_out, metrics_out, theta_out, params, 0u, B,
        info ? &tot : NULL, info ? &aux : NULL, info ? &sc : NULL,
        info ? &ss : NULL, info ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iterations = (uint32_t)n2;
        info->total_value = tot / (double)B;
        info->aux_value = aux / (double)B;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)B * n2);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Batched Climbing-Image Geodesic Nudged Elastic Band (CI-GNEB)
// ---------------------------------------------------------------------------

static inline double gneb_energy_d(const double m[BM_MAG_MAX_GNEB_SPINS][3],
                                   uint32_t ns, double ux, double uy, double uz,
                                   double kuv, double mu0_ms_v, double hx,
                                   double hy, double hz, double jex)
{
    double e = 0.0;
    for (uint32_t s = 0u; s < ns; s++) {
        double md = m[s][0] * ux + m[s][1] * uy + m[s][2] * uz;
        if (kuv != 0.0) e += kuv * (1.0 - md * md);
        e -= mu0_ms_v * (m[s][0] * hx + m[s][1] * hy + m[s][2] * hz);
        if (jex != 0.0 && s + 1u < ns) {
            double d = m[s][0] * m[s + 1u][0] + m[s][1] * m[s + 1u][1] +
                       m[s][2] * m[s + 1u][2];
            e += jex * (1.0 - d);
        }
    }
    return e;
}

static inline void gneb_grad_tangent_d(
    const double m[BM_MAG_MAX_GNEB_SPINS][3], uint32_t ns, double ux,
    double uy, double uz, double kuv, double mu0_ms_v, double hx, double hy,
    double hz, double jex, double inv_esc,
    double fg[BM_MAG_MAX_GNEB_SPINS][3])
{
    for (uint32_t s = 0u; s < ns; s++) {
        double md = m[s][0] * ux + m[s][1] * uy + m[s][2] * uz;
        double gx = mu0_ms_v * hx;
        double gy = mu0_ms_v * hy;
        double gz = mu0_ms_v * hz;
        if (kuv != 0.0) {
            double sc = 2.0 * kuv * md;
            gx += sc * ux;
            gy += sc * uy;
            gz += sc * uz;
        }
        if (jex != 0.0) {
            if (s > 0u) {
                gx += jex * m[s - 1u][0];
                gy += jex * m[s - 1u][1];
                gz += jex * m[s - 1u][2];
            }
            if (s + 1u < ns) {
                gx += jex * m[s + 1u][0];
                gy += jex * m[s + 1u][1];
                gz += jex * m[s + 1u][2];
            }
        }
        gx *= inv_esc;
        gy *= inv_esc;
        gz *= inv_esc;
        double dot = gx * m[s][0] + gy * m[s][1] + gz * m[s][2];
        fg[s][0] = gx - dot * m[s][0];
        fg[s][1] = gy - dot * m[s][1];
        fg[s][2] = gz - dot * m[s][2];
    }
}

static inline double geo_dist_spin_d(const double a[3], const double b[3])
{
    double dx = b[0] - a[0], dy = b[1] - a[1], dz = b[2] - a[2];
    double sx = b[0] + a[0], sy = b[1] + a[1], sz = b[2] + a[2];
    return 2.0 * atan2(sqrt(dx * dx + dy * dy + dz * dz),
                       sqrt(sx * sx + sy * sy + sz * sz));
}

typedef struct gneb_cpu_ctx {
    const float *systems_in;
    const float *path_in;
    float *path_out;
    float *energies_out;
    float *barriers_out;
    float *tangents_out;
    const bm_mag_gneb_params *params;
    uint32_t s0, s1;
    int want_stats;
    _Atomic uint32_t flags;
    double tot_p[BM_MAG_MAX_THREADS];
    double aux_p[BM_MAG_MAX_THREADS];
    double sc_p[BM_MAG_MAX_THREADS];
    double ss_p[BM_MAG_MAX_THREADS];
    double pk_p[BM_MAG_MAX_THREADS];
    uint32_t conv_p[BM_MAG_MAX_THREADS];
} gneb_cpu_ctx;

static void gneb_cpu_worker(void *raw, uint32_t part, uint32_t parts)
{
    gneb_cpu_ctx *c = (gneb_cpu_ctx *)raw;
    const uint32_t total = c->s1 - c->s0;
    const uint32_t b0 = c->s0 + (uint32_t)(((uint64_t)total * part) / parts);
    const uint32_t b1 =
        c->s0 + (uint32_t)(((uint64_t)total * (part + 1u)) / parts);
    const uint32_t P = c->params->n_images;
    const uint32_t Ns = c->params->n_spins;
    const uint32_t n_iters = c->params->n_iters;
    const uint32_t ci_en = c->params->climbing_image;
    const uint32_t ci_start = (n_iters / 4u > 1u) ? (n_iters / 4u) : 1u;
    const double mu0 = (double)c->params->mu0;
    const double spk = (double)c->params->spring_k;
    const double dt = (double)c->params->step_size;
    const double damp = (double)c->params->damping;
    const double tol = (double)c->params->tol;

    uint32_t lfl = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t conv = 0u;

    double m[BM_MAG_MAX_GNEB_IMAGES][BM_MAG_MAX_GNEB_SPINS][3];
    double vel[BM_MAG_MAX_GNEB_IMAGES][BM_MAG_MAX_GNEB_SPINS][3];
    double force[BM_MAG_MAX_GNEB_IMAGES][BM_MAG_MAX_GNEB_SPINS][3];
    double tau_all[BM_MAG_MAX_GNEB_IMAGES][BM_MAG_MAX_GNEB_SPINS][3];
    double E[BM_MAG_MAX_GNEB_IMAGES];

    for (uint32_t sys = b0; sys < b1; sys++) {
        const float *sp = c->systems_in + (size_t)sys * 10u;
        int bad_nf = 0, bad_rg = 0;
        for (uint32_t k = 0u; k < 10u; k++) {
            if (!isfinite(sp[k])) bad_nf = 1;
        }
        const float *pin =
            c->path_in + (size_t)sys * P * Ns * 3u;
        for (uint32_t k = 0u; k < P; k++) {
            for (uint32_t s = 0u; s < Ns; s++) {
                const float *mv = pin + ((size_t)k * Ns + s) * 3u;
                double ux, uy, uz;
                int ok = safe_norm3_d(mv[0], mv[1], mv[2], &ux, &uy, &uz);
                if (ok < 0) bad_nf = 1;
                else if (ok == 0) bad_rg = 1;
                else {
                    m[k][s][0] = ux;
                    m[k][s][1] = uy;
                    m[k][s][2] = uz;
                }
                vel[k][s][0] = 0.0;
                vel[k][s][1] = 0.0;
                vel[k][s][2] = 0.0;
            }
        }
        if (bad_nf) {
            lfl |= BM_MAG_ST_NONFINITE;
            continue;
        }
        double ux = 0.0, uy = 0.0, uz = 1.0;
        float ku_f = sp[3], ms_f = sp[4], vol_f = sp[5];
        float hx_f = sp[6], hy_f = sp[7], hz_f = sp[8], jex_f = sp[9];
        int uok = safe_norm3_d(sp[0], sp[1], sp[2], &ux, &uy, &uz);
        if (ku_f == 0.0f && uok == 0) {
            ux = 0.0; uy = 0.0; uz = 1.0; uok = 1;
        }
        float mu0_ms_f = c->params->mu0 * ms_f;
        if (uok <= 0 || ku_f < 0.0f || !(ms_f > 0.0f) || !(vol_f > 0.0f) ||
            !check_pos_f32(mu0_ms_f)) {
            bad_rg = 1;
        }
        if (bad_rg) {
            lfl |= BM_MAG_ST_RANGE;
            continue;
        }

        const float kuv_f = ku_f * vol_f;
        const float mmv_f = mu0_ms_f * vol_f;
        const float hmx_f = fmaxf(fabsf(hx_f), fmaxf(fabsf(hy_f), fabsf(hz_f)));
        float zsc_f = 0.0f;
        if (hmx_f > 0.0f) {
            float rhx = hx_f / hmx_f, rhy = hy_f / hmx_f, rhz = hz_f / hmx_f;
            zsc_f = (mmv_f * hmx_f) * sqrtf(rhx * rhx + rhy * rhy + rhz * rhz);
        }
        const float esc_f = fmaxf(kuv_f, fmaxf(zsc_f, fabsf(jex_f)));
        if (!isfinite(kuv_f) || !isfinite(mmv_f) || !isfinite(zsc_f) ||
            !isfinite(esc_f) || !(esc_f > 0.0f)) {
            lfl |= BM_MAG_ST_RANGE;
            continue;
        }
        const double kuv = (double)ku_f * (double)vol_f;
        const double mu0_ms_v = mu0 * (double)ms_f * (double)vol_f;
        const double hx = (double)hx_f, hy = (double)hy_f, hz = (double)hz_f;
        const double jex = (double)jex_f;
        const double h_norm = sqrt(hx * hx + hy * hy + hz * hz);
        const double esc = fmax(kuv, fmax(mu0_ms_v * h_norm, fabs(jex)));
        if (!isfinite(kuv) || !isfinite(mu0_ms_v) || !isfinite(esc) ||
            !(esc > 0.0)) {
            lfl |= BM_MAG_ST_RANGE;
            continue;
        }
        const double inv_esc = 1.0 / esc;

        for (uint32_t it = 0u; it < n_iters; it++) {
            for (uint32_t k = 0u; k < P; k++) {
                E[k] = gneb_energy_d(m[k], Ns, ux, uy, uz, kuv, mu0_ms_v, hx,
                                     hy, hz, jex);
            }
            uint32_t k_ci = 1u;
            for (uint32_t k = 2u; k + 1u < P; k++) {
                if (E[k] > E[k_ci]) k_ci = k;
            }
            for (uint32_t k = 1u; k + 1u < P; k++) {
                double lp2 = 0.0, lm2 = 0.0;
                double tp[BM_MAG_MAX_GNEB_SPINS][3];
                double tm[BM_MAG_MAX_GNEB_SPINS][3];
                for (uint32_t s = 0u; s < Ns; s++) {
                    double lps = geo_dist_spin_d(m[k][s], m[k + 1u][s]);
                    double lms = geo_dist_spin_d(m[k - 1u][s], m[k][s]);
                    lp2 += lps * lps;
                    lm2 += lms * lms;
                    double dp = m[k + 1u][s][0] * m[k][s][0] +
                                m[k + 1u][s][1] * m[k][s][1] +
                                m[k + 1u][s][2] * m[k][s][2];
                    double tpx = m[k + 1u][s][0] - dp * m[k][s][0];
                    double tpy = m[k + 1u][s][1] - dp * m[k][s][1];
                    double tpz = m[k + 1u][s][2] - dp * m[k][s][2];
                    double ntp = sqrt(tpx * tpx + tpy * tpy + tpz * tpz);
                    if (ntp > 1e-10) {
                        double sc_p = lps / ntp;
                        tp[s][0] = tpx * sc_p;
                        tp[s][1] = tpy * sc_p;
                        tp[s][2] = tpz * sc_p;
                    } else {
                        tp[s][0] = tp[s][1] = tp[s][2] = 0.0;
                    }
                    double dm = m[k - 1u][s][0] * m[k][s][0] +
                                m[k - 1u][s][1] * m[k][s][1] +
                                m[k - 1u][s][2] * m[k][s][2];
                    double tmx = -(m[k - 1u][s][0] - dm * m[k][s][0]);
                    double tmy = -(m[k - 1u][s][1] - dm * m[k][s][1]);
                    double tmz = -(m[k - 1u][s][2] - dm * m[k][s][2]);
                    double ntm = sqrt(tmx * tmx + tmy * tmy + tmz * tmz);
                    if (ntm > 1e-10) {
                        double sc_m = lms / ntm;
                        tm[s][0] = tmx * sc_m;
                        tm[s][1] = tmy * sc_m;
                        tm[s][2] = tmz * sc_m;
                    } else {
                        tm[s][0] = tm[s][1] = tm[s][2] = 0.0;
                    }
                }
                double lp = sqrt(lp2), lm = sqrt(lm2);
                double w_p = 1.0, w_m = 0.0;
                if (E[k + 1u] > E[k] && E[k] > E[k - 1u]) {
                    w_p = 1.0; w_m = 0.0;
                } else if (E[k + 1u] < E[k] && E[k] < E[k - 1u]) {
                    w_p = 0.0; w_m = 1.0;
                } else {
                    double dmax = fmax(fabs(E[k + 1u] - E[k]),
                                       fabs(E[k - 1u] - E[k]));
                    double dmin = fmin(fabs(E[k + 1u] - E[k]),
                                       fabs(E[k - 1u] - E[k]));
                    if (dmax > 0.0) {
                        double r = dmin / dmax;
                        if (E[k + 1u] > E[k - 1u]) { w_p = 1.0; w_m = r; }
                        else { w_p = r; w_m = 1.0; }
                    } else {
                        w_p = 1.0; w_m = 1.0;
                    }
                }
                double tau_n2 = 0.0;
                for (uint32_t s = 0u; s < Ns; s++) {
                    double tx = w_p * tp[s][0] + w_m * tm[s][0];
                    double ty = w_p * tp[s][1] + w_m * tm[s][1];
                    double tz = w_p * tp[s][2] + w_m * tm[s][2];
                    double d = tx * m[k][s][0] + ty * m[k][s][1] + tz * m[k][s][2];
                    tx -= d * m[k][s][0];
                    ty -= d * m[k][s][1];
                    tz -= d * m[k][s][2];
                    tau_all[k][s][0] = tx;
                    tau_all[k][s][1] = ty;
                    tau_all[k][s][2] = tz;
                    tau_n2 += tx * tx + ty * ty + tz * tz;
                }
                if (tau_n2 > 1e-24) {
                    double inv_tn = 1.0 / sqrt(tau_n2);
                    for (uint32_t s = 0u; s < Ns; s++) {
                        tau_all[k][s][0] *= inv_tn;
                        tau_all[k][s][1] *= inv_tn;
                        tau_all[k][s][2] *= inv_tn;
                    }
                }
                double fg[BM_MAG_MAX_GNEB_SPINS][3];
                gneb_grad_tangent_d(m[k], Ns, ux, uy, uz, kuv, mu0_ms_v, hx,
                                    hy, hz, jex, inv_esc, fg);
                double fpar = 0.0;
                for (uint32_t s = 0u; s < Ns; s++) {
                    fpar += fg[s][0] * tau_all[k][s][0] +
                            fg[s][1] * tau_all[k][s][1] +
                            fg[s][2] * tau_all[k][s][2];
                }
                int is_ci = (ci_en != 0u && it >= ci_start && k == k_ci);
                double par_coeff = is_ci ? (-2.0 * fpar)
                                         : (spk * (lp - lm) - fpar);
                for (uint32_t s = 0u; s < Ns; s++) {
                    force[k][s][0] = fg[s][0] + par_coeff * tau_all[k][s][0];
                    force[k][s][1] = fg[s][1] + par_coeff * tau_all[k][s][1];
                    force[k][s][2] = fg[s][2] + par_coeff * tau_all[k][s][2];
                }
            }

            // Damped FIRE Velocity-Verlet + exact geodesic exponential map
            for (uint32_t k = 1u; k + 1u < P; k++) {
                double pv = 0.0, v2 = 0.0, f2 = 0.0;
                for (uint32_t s = 0u; s < Ns; s++) {
                    pv += vel[k][s][0] * force[k][s][0] +
                          vel[k][s][1] * force[k][s][1] +
                          vel[k][s][2] * force[k][s][2];
                    v2 += vel[k][s][0] * vel[k][s][0] +
                          vel[k][s][1] * vel[k][s][1] +
                          vel[k][s][2] * vel[k][s][2];
                    f2 += force[k][s][0] * force[k][s][0] +
                          force[k][s][1] * force[k][s][1] +
                          force[k][s][2] * force[k][s][2];
                }
                if (pv > 0.0 && f2 > 1e-24) {
                    double blend = damp * sqrt(v2 / f2);
                    for (uint32_t s = 0u; s < Ns; s++) {
                        vel[k][s][0] = (1.0 - damp) * vel[k][s][0] + blend * force[k][s][0];
                        vel[k][s][1] = (1.0 - damp) * vel[k][s][1] + blend * force[k][s][1];
                        vel[k][s][2] = (1.0 - damp) * vel[k][s][2] + blend * force[k][s][2];
                    }
                } else {
                    for (uint32_t s = 0u; s < Ns; s++) {
                        vel[k][s][0] = vel[k][s][1] = vel[k][s][2] = 0.0;
                    }
                }
                for (uint32_t s = 0u; s < Ns; s++) {
                    vel[k][s][0] += dt * force[k][s][0];
                    vel[k][s][1] += dt * force[k][s][1];
                    vel[k][s][2] += dt * force[k][s][2];
                    double dmx = dt * vel[k][s][0];
                    double dmy = dt * vel[k][s][1];
                    double dmz = dt * vel[k][s][2];
                    double th = sqrt(dmx * dmx + dmy * dmy + dmz * dmz);
                    if (th > 0.25) {
                        double cap = 0.25 / th;
                        dmx *= cap; dmy *= cap; dmz *= cap;
                        th = 0.25;
                    }
                    if (th > 1e-10) {
                        double dirx = dmx / th, diry = dmy / th, dirz = dmz / th;
                        double ct = cos(th), st_v = sin(th);
                        double mnx = ct * m[k][s][0] + st_v * dirx;
                        double mny = ct * m[k][s][1] + st_v * diry;
                        double mnz = ct * m[k][s][2] + st_v * dirz;
                        double rux, ruy, ruz;
                        if (safe_norm3_d(mnx, mny, mnz, &rux, &ruy, &ruz) <= 0) {
                            lfl |= BM_MAG_ST_NONFINITE;
                            rux = 0.0; ruy = 0.0; ruz = 1.0;
                        }
                        double vu = vel[k][s][0] * dirx + vel[k][s][1] * diry +
                                    vel[k][s][2] * dirz;
                        double vnx = vel[k][s][0] - (st_v * m[k][s][0] + (1.0 - ct) * dirx) * vu;
                        double vny = vel[k][s][1] - (st_v * m[k][s][1] + (1.0 - ct) * diry) * vu;
                        double vnz = vel[k][s][2] - (st_v * m[k][s][2] + (1.0 - ct) * dirz) * vu;
                        double vm = vnx * rux + vny * ruy + vnz * ruz;
                        vel[k][s][0] = vnx - vm * rux;
                        vel[k][s][1] = vny - vm * ruy;
                        vel[k][s][2] = vnz - vm * ruz;
                        m[k][s][0] = rux;
                        m[k][s][1] = ruy;
                        m[k][s][2] = ruz;
                    }
                }
            }
        }

        // Final energies, tangents, saddle barrier & gradient norm
        for (uint32_t k = 0u; k < P; k++) {
            E[k] = gneb_energy_d(m[k], Ns, ux, uy, uz, kuv, mu0_ms_v, hx, hy,
                                 hz, jex);
        }
        uint32_t k_ci = 1u;
        for (uint32_t k = 2u; k + 1u < P; k++) {
            if (E[k] > E[k_ci]) k_ci = k;
        }
        double fg_ci[BM_MAG_MAX_GNEB_SPINS][3];
        gneb_grad_tangent_d(m[k_ci], Ns, ux, uy, uz, kuv, mu0_ms_v, hx, hy, hz,
                            jex, inv_esc, fg_ci);
        double ci_g2 = 0.0;
        for (uint32_t s = 0u; s < Ns; s++) {
            ci_g2 += fg_ci[s][0] * fg_ci[s][0] + fg_ci[s][1] * fg_ci[s][1] +
                     fg_ci[s][2] * fg_ci[s][2];
        }
        double ci_gnorm = sqrt(ci_g2);
        double de_fwd = E[k_ci] - E[0];
        double de_rev = E[k_ci] - E[P - 1u];

        float *pout = c->path_out + (size_t)sys * P * Ns * 3u;
        float *eout = c->energies_out + (size_t)sys * P;
        float *bout = c->barriers_out + (size_t)sys * 4u;
        float *tout = c->tangents_out != NULL
                          ? (c->tangents_out + (size_t)sys * P * Ns * 3u)
                          : NULL;

        for (uint32_t k = 0u; k < P; k++) {
            eout[k] = (float)E[k];
            if (!isfinite(eout[k])) lfl |= BM_MAG_ST_NONFINITE;
            if (c->want_stats) {
                ssq_add_d(&sc, &ss, (double)eout[k]);
                pk = fmax(pk, fabs((double)eout[k]));
            }
            for (uint32_t s = 0u; s < Ns; s++) {
                float *dst = pout + ((size_t)k * Ns + s) * 3u;
                dst[0] = (float)m[k][s][0];
                dst[1] = (float)m[k][s][1];
                dst[2] = (float)m[k][s][2];
                if (!isfinite(dst[0]) || !isfinite(dst[1]) || !isfinite(dst[2])) {
                    lfl |= BM_MAG_ST_NONFINITE;
                }
            }
        }
        if (tout != NULL) {
            for (uint32_t k = 0u; k < P; k++) {
                double t_loc[BM_MAG_MAX_GNEB_SPINS][3];
                double tn2 = 0.0;
                for (uint32_t s = 0u; s < Ns; s++) {
                    double tx = 0.0, ty = 0.0, tz = 0.0;
                    if (k == 0u) {
                        double dp = m[1][s][0] * m[0][s][0] + m[1][s][1] * m[0][s][1] + m[1][s][2] * m[0][s][2];
                        tx = m[1][s][0] - dp * m[0][s][0];
                        ty = m[1][s][1] - dp * m[0][s][1];
                        tz = m[1][s][2] - dp * m[0][s][2];
                    } else if (k + 1u == P) {
                        double dm = m[k - 1u][s][0] * m[k][s][0] + m[k - 1u][s][1] * m[k][s][1] + m[k - 1u][s][2] * m[k][s][2];
                        tx = -(m[k - 1u][s][0] - dm * m[k][s][0]);
                        ty = -(m[k - 1u][s][1] - dm * m[k][s][1]);
                        tz = -(m[k - 1u][s][2] - dm * m[k][s][2]);
                    } else {
                        double lps = geo_dist_spin_d(m[k][s], m[k + 1u][s]);
                        double lms = geo_dist_spin_d(m[k - 1u][s], m[k][s]);
                        double dp = m[k + 1u][s][0] * m[k][s][0] + m[k + 1u][s][1] * m[k][s][1] + m[k + 1u][s][2] * m[k][s][2];
                        double tpx = m[k + 1u][s][0] - dp * m[k][s][0];
                        double tpy = m[k + 1u][s][1] - dp * m[k][s][1];
                        double tpz = m[k + 1u][s][2] - dp * m[k][s][2];
                        double ntp = sqrt(tpx * tpx + tpy * tpy + tpz * tpz);
                        if (ntp > 1e-10) { tpx *= lps / ntp; tpy *= lps / ntp; tpz *= lps / ntp; }
                        else { tpx = tpy = tpz = 0.0; }
                        double dm = m[k - 1u][s][0] * m[k][s][0] + m[k - 1u][s][1] * m[k][s][1] + m[k - 1u][s][2] * m[k][s][2];
                        double tmx = -(m[k - 1u][s][0] - dm * m[k][s][0]);
                        double tmy = -(m[k - 1u][s][1] - dm * m[k][s][1]);
                        double tmz = -(m[k - 1u][s][2] - dm * m[k][s][2]);
                        double ntm = sqrt(tmx * tmx + tmy * tmy + tmz * tmz);
                        if (ntm > 1e-10) { tmx *= lms / ntm; tmy *= lms / ntm; tmz *= lms / ntm; }
                        else { tmx = tmy = tmz = 0.0; }
                        double wp = 1.0, wm = 1.0;
                        if (E[k + 1u] > E[k] && E[k] > E[k - 1u]) { wp = 1.0; wm = 0.0; }
                        else if (E[k + 1u] < E[k] && E[k] < E[k - 1u]) { wp = 0.0; wm = 1.0; }
                        else {
                            double dmax = fmax(fabs(E[k + 1u] - E[k]), fabs(E[k - 1u] - E[k]));
                            double dmin = fmin(fabs(E[k + 1u] - E[k]), fabs(E[k - 1u] - E[k]));
                            if (dmax > 0.0) {
                                double r = dmin / dmax;
                                wp = (E[k + 1u] > E[k - 1u]) ? 1.0 : r;
                                wm = (E[k + 1u] > E[k - 1u]) ? r : 1.0;
                            }
                        }
                        tx = wp * tpx + wm * tmx;
                        ty = wp * tpy + wm * tmy;
                        tz = wp * tpz + wm * tmz;
                    }
                    double d = tx * m[k][s][0] + ty * m[k][s][1] + tz * m[k][s][2];
                    t_loc[s][0] = tx - d * m[k][s][0];
                    t_loc[s][1] = ty - d * m[k][s][1];
                    t_loc[s][2] = tz - d * m[k][s][2];
                    tn2 += t_loc[s][0] * t_loc[s][0] + t_loc[s][1] * t_loc[s][1] +
                           t_loc[s][2] * t_loc[s][2];
                }
                double inv_tn = tn2 > 1e-24 ? (1.0 / sqrt(tn2)) : 0.0;
                for (uint32_t s = 0u; s < Ns; s++) {
                    float *td = tout + ((size_t)k * Ns + s) * 3u;
                    td[0] = (float)(t_loc[s][0] * inv_tn);
                    td[1] = (float)(t_loc[s][1] * inv_tn);
                    td[2] = (float)(t_loc[s][2] * inv_tn);
                }
            }
        }
        bout[0] = (float)de_fwd;
        bout[1] = (float)de_rev;
        bout[2] = (float)ci_gnorm;
        bout[3] = (float)k_ci;
        if (!isfinite(bout[0]) || !isfinite(bout[1]) || !isfinite(bout[2])) {
            lfl |= BM_MAG_ST_NONFINITE;
        }
        tot += de_fwd;
        aux += ci_gnorm;
        if (ci_gnorm <= tol) conv++;
    }

    if (lfl != 0u) atomic_fetch_or_explicit(&c->flags, lfl, memory_order_relaxed);
    c->tot_p[part] = tot;
    c->aux_p[part] = aux;
    c->sc_p[part] = sc;
    c->ss_p[part] = ss;
    c->pk_p[part] = pk;
    c->conv_p[part] = conv;
}

BM_MAG_HIDDEN bm_status bm_mag_cpu_gneb_range(
    const float *systems_in, const float *path_in, float *path_out,
    float *energies_out, float *barriers_out, float *tangents_out,
    const bm_mag_gneb_params *params, uint32_t s0, uint32_t s1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *conv_out)
{
    if (s0 >= s1) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        if (conv_out) *conv_out = 0u;
        return BM_OK;
    }
    gneb_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.systems_in = systems_in;
    ctx.path_in = path_in;
    ctx.path_out = path_out;
    ctx.energies_out = energies_out;
    ctx.barriers_out = barriers_out;
    ctx.tangents_out = tangents_out;
    ctx.params = params;
    ctx.s0 = s0;
    ctx.s1 = s1;
    ctx.want_stats = (sc_out != NULL);
    atomic_init(&ctx.flags, 0u);

    uint32_t nt = resolve_threads(params->threads, s1 - s0, 2u);
    mag_pool_run(gneb_cpu_worker, &ctx, nt);
    uint32_t fl = atomic_load_explicit(&ctx.flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t conv = 0u;
    for (uint32_t p = 0u; p < nt; p++) {
        tot += ctx.tot_p[p];
        aux += ctx.aux_p[p];
        ssq_merge_d(&sc, &ss, ctx.sc_p[p], ctx.ss_p[p]);
        if (ctx.pk_p[p] > pk) pk = ctx.pk_p[p];
        conv += ctx.conv_p[p];
    }
    if (!isfinite(tot) || !isfinite(aux)) return BM_ERR_NONFINITE;
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    if (conv_out) *conv_out = conv;
    return BM_OK;
}

bm_status bm_cpu_mag_gneb_f32(
    const float *systems_in, const float *path_in, float *path_out,
    float *energies_out, float *barriers_out, float *tangents_out,
    const bm_mag_gneb_params *params, bm_mag_info *info)
{
    bm_status st = bm_mag_gneb_params_check(params);
    if (st != BM_OK) return st;
    if (!systems_in || !path_in || !path_out || !energies_out ||
        !barriers_out) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->n_systems;
    const size_t b_sys = (size_t)B * 10u * sizeof(float);
    const size_t b_p =
        (size_t)B * params->n_images * params->n_spins * 3u * sizeof(float);
    const size_t b_e = (size_t)B * params->n_images * sizeof(float);
    const size_t b_b = (size_t)B * 4u * sizeof(float);
    const mag_ptr_range outs[4] = {
        {path_out, b_p}, {energies_out, b_e}, {barriers_out, b_b},
        {tangents_out, tangents_out ? b_p : 0u}};
    const mag_ptr_range ins[2] = {{systems_in, b_sys}, {path_in, b_p}};
    if (check_cpu_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t conv = 0u;
    st = bm_mag_cpu_gneb_range(
        systems_in, path_in, path_out, energies_out, barriers_out,
        tangents_out, params, 0u, B, info ? &tot : NULL, info ? &aux : NULL,
        info ? &sc : NULL, info ? &ss : NULL, info ? &pk : NULL,
        info ? &conv : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iterations = params->n_iters;
        info->counts[0] = conv;
        info->total_value = tot / (double)B;
        info->aux_value = aux / (double)B;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)B * params->n_images);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Batched Stochastic Thermal Brown-LLG (Stratonovich Heun + Philox)
// ---------------------------------------------------------------------------

#define MAG_PHILOX_M0 0xD2511F53u
#define MAG_PHILOX_M1 0xCD9E8D57u
#define MAG_PHILOX_W0 0x9E3779B9u
#define MAG_PHILOX_W1 0xBB67AE85u
#define MAG_PHILOX_TAG 0x4D414754u

static inline void mag_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                     uint32_t c3, uint32_t k0, uint32_t k1,
                                     uint32_t out[4])
{
    for (int pass = 0; pass < 10; pass++) {
        uint64_t p0 = (uint64_t)MAG_PHILOX_M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)MAG_PHILOX_M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        uint32_t lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += MAG_PHILOX_W0;
        k1 += MAG_PHILOX_W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

// 4-wide NEON Philox-4x32-10 for 4 consecutive spin IDs
static inline void mag_philox4x32_10_neon(
    uint32x4_t c0, uint32x4_t c1, uint32x4_t c2, uint32x4_t c3,
    uint32_t k0_init, uint32_t k1_init, uint32x4_t *o0, uint32x4_t *o1,
    uint32x4_t *o2, uint32x4_t *o3)
{
    const uint32x2_t m0 = vdup_n_u32(MAG_PHILOX_M0);
    const uint32x2_t m1 = vdup_n_u32(MAG_PHILOX_M1);
    uint32_t k0 = k0_init, k1 = k1_init;
    for (int pass = 0; pass < 10; pass++) {
        uint64x2_t p0_lo = vmull_u32(vget_low_u32(c0), m0);
        uint64x2_t p0_hi = vmull_u32(vget_high_u32(c0), m0);
        uint64x2_t p1_lo = vmull_u32(vget_low_u32(c2), m1);
        uint64x2_t p1_hi = vmull_u32(vget_high_u32(c2), m1);
        uint32x4x2_t s0 = vuzpq_u32(vreinterpretq_u32_u64(p0_lo),
                                    vreinterpretq_u32_u64(p0_hi));
        uint32x4x2_t s1 = vuzpq_u32(vreinterpretq_u32_u64(p1_lo),
                                    vreinterpretq_u32_u64(p1_hi));
        // s0.val[0] = lo0, s0.val[1] = hi0; s1.val[0] = lo1, s1.val[1] = hi1
        c0 = veorq_u32(veorq_u32(s1.val[1], c1), vdupq_n_u32(k0));
        c1 = s1.val[0];
        c2 = veorq_u32(veorq_u32(s0.val[1], c3), vdupq_n_u32(k1));
        c3 = s0.val[0];
        k0 += MAG_PHILOX_W0;
        k1 += MAG_PHILOX_W1;
    }
    *o0 = c0;
    *o1 = c1;
    *o2 = c2;
    *o3 = c3;
}

// Accurate 4-wide NEON logf for strictly positive normal u in (0, 1)
static inline float32x4_t neon_logf4_pos(float32x4_t x)
{
    int32x4_t xi = vreinterpretq_s32_f32(x);
    int32x4_t e = vsubq_s32(vshrq_n_s32(xi, 23), vdupq_n_s32(127));
    uint32x4_t m_bits =
        vorrq_u32(vandq_u32(vreinterpretq_u32_s32(xi), vdupq_n_u32(0x007FFFFFu)),
                  vdupq_n_u32(0x3F800000u));
    float32x4_t m = vreinterpretq_f32_u32(m_bits);
    uint32x4_t big = vcgtq_f32(m, vdupq_n_f32(1.4142135623730951f));
    m = vbslq_f32(big, vmulq_f32(m, vdupq_n_f32(0.5f)), m);
    e = vsubq_s32(e, vreinterpretq_s32_u32(big)); // big is -1 where true, so +1
    float32x4_t f = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t f2 = vmulq_f32(f, f);
    float32x4_t p = vdupq_n_f32(7.0376836292e-2f);
    p = vfmaq_f32(vdupq_n_f32(-1.1514610310e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.1676998740e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(-1.2420140846e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.4249322787e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(-1.6668057665e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(2.0000714765e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(-2.4999993993e-1f), p, f);
    p = vfmaq_f32(vdupq_n_f32(3.3333331174e-1f), p, f);
    float32x4_t r = vfmaq_f32(vfmaq_f32(f, vdupq_n_f32(-0.5f), f2),
                              vmulq_f32(f2, f), p);
    float32x4_t ef = vcvtq_f32_s32(e);
    r = vfmaq_f32(r, ef, vdupq_n_f32(0.6931471805599453f));
    return r;
}

// Accurate 4-wide NEON sincosf for u in (0, 1) -> angle 2*pi*u in (0, 2*pi)
static inline void neon_sincos_u01_f4(float32x4_t u, float32x4_t *sin_out,
                                      float32x4_t *cos_out)
{
    // q = floor(4*u + 0.5) in {0, 1, 2, 3, 4}, r = (4*u - q) * (pi/2) in [-pi/4, pi/4]
    float32x4_t u4 = vmulq_f32(u, vdupq_n_f32(4.0f));
    int32x4_t q = vcvtnq_s32_f32(u4);
    float32x4_t r =
        vmulq_f32(vsubq_f32(u4, vcvtq_f32_s32(q)),
                  vdupq_n_f32(1.5707963267948966f));
    float32x4_t r2 = vmulq_f32(r, r);
    // Cephes minimax polynomials on [-pi/4, pi/4]
    float32x4_t sp = vfmaq_f32(
        vdupq_n_f32(8.3321608736e-3f),
        vdupq_n_f32(-1.9515295891e-4f), r2);
    sp = vfmaq_f32(vdupq_n_f32(-1.6666654611e-1f), sp, r2);
    float32x4_t sv = vfmaq_f32(r, vmulq_f32(r2, r), sp);

    float32x4_t cp = vfmaq_f32(
        vdupq_n_f32(-1.388731625493765e-3f),
        vdupq_n_f32(2.443315711809948e-5f), r2);
    cp = vfmaq_f32(vdupq_n_f32(4.166664568298827e-2f), cp, r2);
    float32x4_t cv = vfmaq_f32(
        vfmaq_f32(vdupq_n_f32(1.0f), vdupq_n_f32(-0.5f), r2),
        vmulq_f32(r2, r2), cp);

    uint32x4_t qu = vreinterpretq_u32_s32(q);
    uint32x4_t swap = vtstq_u32(qu, vdupq_n_u32(1u));
    uint32x4_t neg_s = vtstq_u32(qu, vdupq_n_u32(2u));
    uint32x4_t neg_c = vtstq_u32(vaddq_u32(qu, vdupq_n_u32(1u)), vdupq_n_u32(2u));
    float32x4_t s_res = vbslq_f32(swap, cv, sv);
    float32x4_t c_res = vbslq_f32(swap, sv, cv);
    *sin_out = vbslq_f32(neg_s, vnegq_f32(s_res), s_res);
    *cos_out = vbslq_f32(neg_c, vnegq_f32(c_res), c_res);
}

typedef struct thermal_cpu_ctx {
    const float *m_in;
    const float *spins_in;
    float *m_out;
    float *avg_out;
    const bm_mag_thermal_params *params;
    float ux, uy, uz;
    uint32_t s0, s1;
    int want_stats;
    _Atomic uint32_t flags;
    double tot_p[BM_MAG_MAX_THREADS];
    double aux_p[BM_MAG_MAX_THREADS];
    double sc_p[BM_MAG_MAX_THREADS];
    double ss_p[BM_MAG_MAX_THREADS];
    double pk_p[BM_MAG_MAX_THREADS];
} thermal_cpu_ctx;

static void thermal_cpu_worker(void *raw, uint32_t part, uint32_t parts)
{
    thermal_cpu_ctx *c = (thermal_cpu_ctx *)raw;
    const uint32_t total = c->s1 - c->s0;
    const uint32_t total4 = total >> 2u;
    const uint32_t b0 = c->s0 + 4u * (uint32_t)(((uint64_t)total4 * part) / parts);
    const uint32_t b1 =
        (part + 1u == parts)
            ? c->s1
            : (c->s0 + 4u * (uint32_t)(((uint64_t)total4 * (part + 1u)) / parts));
    const bm_mag_thermal_params *p = c->params;
    const uint32_t n_steps = p->n_steps;
    const uint32_t k0 = (uint32_t)(p->seed & 0xFFFFFFFFu);
    const uint32_t k1 = (uint32_t)(p->seed >> 32);
    const float dt = p->dt, hdt = 0.5f * dt;
    const float ux = c->ux, uy = c->uy, uz = c->uz;
    const float gam_dt = p->gamma * dt;

    uint32_t lfl = 0u;
    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    // 4-wide NEON batch path when spins are valid normal vectors
    uint32_t s = b0;
    for (; s + 4u <= b1; s += 4u) {
        float mx_a[4], my_a[4], mz_a[4];
        float cani_a[4], gp_a[4], al_a[4], sig_a[4];
        float hx_a[4], hy_a[4], hz_a[4], ku_a[4], mu0ms_a[4], vol_a[4];
        int any_bad = 0;
        for (uint32_t j = 0u; j < 4u; j++) {
            uint32_t id = s + j;
            const float *mi = c->m_in + (size_t)id * 3u;
            int ok = safe_norm3_f(mi[0], mi[1], mi[2], &mx_a[j], &my_a[j],
                                  &mz_a[j]);
            if (ok < 0) { lfl |= BM_MAG_ST_NONFINITE; any_bad = 1; }
            else if (ok == 0) { lfl |= BM_MAG_ST_RANGE; any_bad = 1; }

            float ku = p->k_u, ms = p->m_s, vol = p->vol, al = p->alpha;
            float hx = p->h_ext[0], hy = p->h_ext[1], hz = p->h_ext[2];
            float tk = p->temp_k;
            if (c->spins_in != NULL) {
                const float *sp = c->spins_in + (size_t)id * 8u;
                ku = sp[0]; ms = sp[1]; vol = sp[2]; al = sp[3];
                hx = sp[4]; hy = sp[5]; hz = sp[6]; tk = sp[7];
                if (!isfinite(ku) || !isfinite(ms) || !isfinite(vol) ||
                    !isfinite(al) || !isfinite(hx) || !isfinite(hy) ||
                    !isfinite(hz) || !isfinite(tk)) {
                    lfl |= BM_MAG_ST_NONFINITE;
                    any_bad = 1;
                    continue;
                }
                if (!(ms > 0.0f) || !(vol > 0.0f) || al < 0.0f || tk < 0.0f) {
                    lfl |= BM_MAG_ST_RANGE;
                    any_bad = 1;
                    continue;
                }
            }
            float mu0_ms = p->mu0 * ms;
            float a2p1 = 1.0f + al * al;
            float gp = p->gamma / a2p1;
            if (!check_pos_f32(mu0_ms) || !check_pos_f32(a2p1) ||
                !check_pos_f32(gp)) {
                lfl |= BM_MAG_ST_RANGE;
                any_bad = 1;
                continue;
            }
            float cani = ku != 0.0f ? (2.0f * ku) / mu0_ms : 0.0f;
            float sig = 0.0f;
            if (tk > 0.0f && al > 0.0f) {
                float kb_v = p->k_b / vol;
                float kbt_v = kb_v * tk;
                float vth = ((2.0f * al) * (kbt_v / mu0_ms)) / gam_dt;
                if (!isfinite(kb_v) || !isfinite(kbt_v) || !isfinite(vth) ||
                    vth < 0.0f || !isfinite(sqrtf(vth))) {
                    lfl |= BM_MAG_ST_RANGE;
                    any_bad = 1;
                    continue;
                }
                sig = sqrtf(vth);
            }
            if (!isfinite(cani)) {
                lfl |= BM_MAG_ST_RANGE;
                any_bad = 1;
                continue;
            }
            cani_a[j] = cani;
            gp_a[j] = gp;
            al_a[j] = al;
            sig_a[j] = sig;
            hx_a[j] = hx;
            hy_a[j] = hy;
            hz_a[j] = hz;
            ku_a[j] = ku;
            mu0ms_a[j] = mu0_ms;
            vol_a[j] = vol;
        }
        if (any_bad) continue;

        float32x4_t mx = vld1q_f32(mx_a);
        float32x4_t my = vld1q_f32(my_a);
        float32x4_t mz = vld1q_f32(mz_a);
        const float32x4_t v_cani = vld1q_f32(cani_a);
        const float32x4_t v_gp = vld1q_f32(gp_a);
        const float32x4_t v_al = vld1q_f32(al_a);
        const float32x4_t v_sig = vld1q_f32(sig_a);
        const float32x4_t v_hx = vld1q_f32(hx_a);
        const float32x4_t v_hy = vld1q_f32(hy_a);
        const float32x4_t v_hz = vld1q_f32(hz_a);
        const float32x4_t v_ux = vdupq_n_f32(ux);
        const float32x4_t v_uy = vdupq_n_f32(uy);
        const float32x4_t v_uz = vdupq_n_f32(uz);
        const float32x4_t v_dt = vdupq_n_f32(dt);
        const float32x4_t v_hdt = vdupq_n_f32(hdt);
        const float32x4_t v_u_sc = vdupq_n_f32(1.0f / 4294967296.0f);
        const float32x4_t v_half = vdupq_n_f32(0.5f);
        const float32x4_t v_m2 = vdupq_n_f32(-2.0f);
        const uint32_t ids_arr[4] = {s, s + 1u, s + 2u, s + 3u};
        const uint32x4_t v_ids = vld1q_u32(ids_arr);
        const uint32x4_t v_tag = vdupq_n_u32(MAG_PHILOX_TAG);
        const uint32x4_t v_z0 = vdupq_n_u32(0u);
        const int any_noise = (vmaxvq_f32(v_sig) > 0.0f);

        float32x4_t smx = vdupq_n_f32(0.0f);
        float32x4_t smy = vdupq_n_f32(0.0f);
        float32x4_t smz = vdupq_n_f32(0.0f);

        for (uint32_t step = 0u; step < n_steps; step++) {
            float32x4_t htx = v_hx, hty = v_hy, htz = v_hz;
            if (any_noise) {
                uint32x4_t r0, r1, r2, r3;
                mag_philox4x32_10_neon(v_ids, vdupq_n_u32(step), v_tag, v_z0,
                                       k0, k1, &r0, &r1, &r2, &r3);
                float32x4_t u0 = vmulq_f32(vaddq_f32(vcvtq_f32_u32(r0), v_half), v_u_sc);
                float32x4_t u1 = vmulq_f32(vaddq_f32(vcvtq_f32_u32(r1), v_half), v_u_sc);
                float32x4_t u2 = vmulq_f32(vaddq_f32(vcvtq_f32_u32(r2), v_half), v_u_sc);
                float32x4_t u3 = vmulq_f32(vaddq_f32(vcvtq_f32_u32(r3), v_half), v_u_sc);
                float32x4_t rad0 = vsqrtq_f32(vmulq_f32(v_m2, neon_logf4_pos(u0)));
                float32x4_t rad1 = vsqrtq_f32(vmulq_f32(v_m2, neon_logf4_pos(u2)));
                float32x4_t sn0, cs0, sn1, cs1;
                neon_sincos_u01_f4(u1, &sn0, &cs0);
                neon_sincos_u01_f4(u3, &sn1, &cs1);
                htx = vfmaq_f32(htx, v_sig, vmulq_f32(rad0, cs0));
                hty = vfmaq_f32(hty, v_sig, vmulq_f32(rad0, sn0));
                htz = vfmaq_f32(htz, v_sig, vmulq_f32(rad1, cs1));
            }
            // Predictor (stage 1)
            float32x4_t md1 = vfmaq_f32(vfmaq_f32(vmulq_f32(mx, v_ux), my, v_uy), mz, v_uz);
            float32x4_t s1 = vmulq_f32(v_cani, md1);
            float32x4_t h1x = vfmaq_f32(htx, s1, v_ux);
            float32x4_t h1y = vfmaq_f32(hty, s1, v_uy);
            float32x4_t h1z = vfmaq_f32(htz, s1, v_uz);
            float32x4_t c1x = vfmsq_f32(vmulq_f32(my, h1z), mz, h1y);
            float32x4_t c1y = vfmsq_f32(vmulq_f32(mz, h1x), mx, h1z);
            float32x4_t c1z = vfmsq_f32(vmulq_f32(mx, h1y), my, h1x);
            float32x4_t d1x = vfmsq_f32(vmulq_f32(my, c1z), mz, c1y);
            float32x4_t d1y = vfmsq_f32(vmulq_f32(mz, c1x), mx, c1z);
            float32x4_t d1z = vfmsq_f32(vmulq_f32(mx, c1y), my, c1x);
            float32x4_t k1x = vnegq_f32(vmulq_f32(v_gp, vfmaq_f32(c1x, v_al, d1x)));
            float32x4_t k1y = vnegq_f32(vmulq_f32(v_gp, vfmaq_f32(c1y, v_al, d1y)));
            float32x4_t k1z = vnegq_f32(vmulq_f32(v_gp, vfmaq_f32(c1z, v_al, d1z)));

            float32x4_t mpx = vfmaq_f32(mx, v_dt, k1x);
            float32x4_t mpy = vfmaq_f32(my, v_dt, k1y);
            float32x4_t mpz = vfmaq_f32(mz, v_dt, k1z);
            float32x4_t nrmp = vsqrtq_f32(
                vfmaq_f32(vfmaq_f32(vmulq_f32(mpx, mpx), mpy, mpy), mpz, mpz));
            if (!neon_all_finite_f32(nrmp) || vminvq_f32(nrmp) < 1e-6f ||
                vmaxvq_f32(nrmp) > 1e6f) {
                float rpx[4], rpy[4], rpz[4];
                vst1q_f32(rpx, mpx);
                vst1q_f32(rpy, mpy);
                vst1q_f32(rpz, mpz);
                int bad_p = 0;
                for (int j = 0; j < 4; j++) {
                    if (safe_norm3_f(rpx[j], rpy[j], rpz[j], &rpx[j], &rpy[j],
                                     &rpz[j]) <= 0) {
                        bad_p = 1;
                    }
                }
                if (bad_p) {
                    lfl |= BM_MAG_ST_NONFINITE;
                    break;
                }
                mpx = vld1q_f32(rpx);
                mpy = vld1q_f32(rpy);
                mpz = vld1q_f32(rpz);
            } else {
                mpx = vdivq_f32(mpx, nrmp);
                mpy = vdivq_f32(mpy, nrmp);
                mpz = vdivq_f32(mpz, nrmp);
            }

            // Corrector (stage 2, same Stratonovich thermal field htx, hty, htz)
            float32x4_t md2 = vfmaq_f32(vfmaq_f32(vmulq_f32(mpx, v_ux), mpy, v_uy), mpz, v_uz);
            float32x4_t s2 = vmulq_f32(v_cani, md2);
            float32x4_t h2x = vfmaq_f32(htx, s2, v_ux);
            float32x4_t h2y = vfmaq_f32(hty, s2, v_uy);
            float32x4_t h2z = vfmaq_f32(htz, s2, v_uz);
            float32x4_t c2x = vfmsq_f32(vmulq_f32(mpy, h2z), mpz, h2y);
            float32x4_t c2y = vfmsq_f32(vmulq_f32(mpz, h2x), mpx, h2z);
            float32x4_t c2z = vfmsq_f32(vmulq_f32(mpx, h2y), mpy, h2x);
            float32x4_t d2x = vfmsq_f32(vmulq_f32(mpy, c2z), mpz, c2y);
            float32x4_t d2y = vfmsq_f32(vmulq_f32(mpz, c2x), mpx, c2z);
            float32x4_t d2z = vfmsq_f32(vmulq_f32(mpx, c2y), mpy, c2x);
            float32x4_t k2x = vnegq_f32(vmulq_f32(v_gp, vfmaq_f32(c2x, v_al, d2x)));
            float32x4_t k2y = vnegq_f32(vmulq_f32(v_gp, vfmaq_f32(c2y, v_al, d2y)));
            float32x4_t k2z = vnegq_f32(vmulq_f32(v_gp, vfmaq_f32(c2z, v_al, d2z)));

            mx = vfmaq_f32(mx, v_hdt, vaddq_f32(k1x, k2x));
            my = vfmaq_f32(my, v_hdt, vaddq_f32(k1y, k2y));
            mz = vfmaq_f32(mz, v_hdt, vaddq_f32(k1z, k2z));
            float32x4_t nrm = vsqrtq_f32(
                vfmaq_f32(vfmaq_f32(vmulq_f32(mx, mx), my, my), mz, mz));
            if (!neon_all_finite_f32(nrm) || vminvq_f32(nrm) < 1e-6f ||
                vmaxvq_f32(nrm) > 1e6f) {
                float rnx[4], rny[4], rnz[4];
                vst1q_f32(rnx, mx);
                vst1q_f32(rny, my);
                vst1q_f32(rnz, mz);
                int bad_c = 0;
                for (int j = 0; j < 4; j++) {
                    if (safe_norm3_f(rnx[j], rny[j], rnz[j], &rnx[j], &rny[j],
                                     &rnz[j]) <= 0) {
                        bad_c = 1;
                    }
                }
                if (bad_c) {
                    lfl |= BM_MAG_ST_NONFINITE;
                    break;
                }
                mx = vld1q_f32(rnx);
                my = vld1q_f32(rny);
                mz = vld1q_f32(rnz);
            } else {
                mx = vdivq_f32(mx, nrm);
                my = vdivq_f32(my, nrm);
                mz = vdivq_f32(mz, nrm);
            }
            if (c->avg_out != NULL) {
                smx = vaddq_f32(smx, mx);
                smy = vaddq_f32(smy, my);
                smz = vaddq_f32(smz, mz);
            }
        }

        float omx[4], omy[4], omz[4], amx[4], amy[4], amz[4];
        vst1q_f32(omx, mx);
        vst1q_f32(omy, my);
        vst1q_f32(omz, mz);
        if (c->avg_out != NULL) {
            float inv_ns = 1.0f / (float)n_steps;
            vst1q_f32(amx, vmulq_f32(smx, vdupq_n_f32(inv_ns)));
            vst1q_f32(amy, vmulq_f32(smy, vdupq_n_f32(inv_ns)));
            vst1q_f32(amz, vmulq_f32(smz, vdupq_n_f32(inv_ns)));
        }
        for (uint32_t j = 0u; j < 4u; j++) {
            uint32_t id = s + j;
            float *mo = c->m_out + (size_t)id * 3u;
            mo[0] = omx[j];
            mo[1] = omy[j];
            mo[2] = omz[j];
            if (!isfinite(omx[j]) || !isfinite(omy[j]) || !isfinite(omz[j])) {
                lfl |= BM_MAG_ST_NONFINITE;
            }
            if (c->avg_out != NULL) {
                float *ao = c->avg_out + (size_t)id * 4u;
                double md = (double)omx[j] * ux + (double)omy[j] * uy +
                            (double)omz[j] * uz;
                double ef = ((double)ku_a[j] * (1.0 - md * md) -
                             (double)mu0ms_a[j] *
                                 ((double)omx[j] * hx_a[j] +
                                  (double)omy[j] * hy_a[j] +
                                  (double)omz[j] * hz_a[j])) *
                            (double)vol_a[j];
                ao[0] = amx[j];
                ao[1] = amy[j];
                ao[2] = amz[j];
                ao[3] = (float)ef;
                if (!isfinite(ao[0]) || !isfinite(ao[1]) || !isfinite(ao[2]) ||
                    !isfinite(ao[3])) {
                    lfl |= BM_MAG_ST_NONFINITE;
                }
            }
            tot += (double)omz[j];
            aux += (double)omz[j] * (double)omz[j];
            if (c->want_stats) {
                ssq_add_d(&sc, &ss, (double)omx[j]);
                ssq_add_d(&sc, &ss, (double)omy[j]);
                ssq_add_d(&sc, &ss, (double)omz[j]);
                pk = fmax(pk, fmax(fabs((double)omx[j]),
                                   fmax(fabs((double)omy[j]),
                                        fabs((double)omz[j]))));
            }
        }
    }

    // Scalar tail for remaining < 4 spins
    for (; s < b1; s++) {
        const float *mi = c->m_in + (size_t)s * 3u;
        float mx, my, mz;
        int ok = safe_norm3_f(mi[0], mi[1], mi[2], &mx, &my, &mz);
        if (ok < 0) { lfl |= BM_MAG_ST_NONFINITE; continue; }
        if (ok == 0) { lfl |= BM_MAG_ST_RANGE; continue; }

        float ku = p->k_u, ms = p->m_s, vol = p->vol, al = p->alpha;
        float hx = p->h_ext[0], hy = p->h_ext[1], hz = p->h_ext[2];
        float tk = p->temp_k;
        if (c->spins_in != NULL) {
            const float *sp = c->spins_in + (size_t)s * 8u;
            ku = sp[0]; ms = sp[1]; vol = sp[2]; al = sp[3];
            hx = sp[4]; hy = sp[5]; hz = sp[6]; tk = sp[7];
            if (!isfinite(ku) || !isfinite(ms) || !isfinite(vol) ||
                !isfinite(al) || !isfinite(hx) || !isfinite(hy) ||
                !isfinite(hz) || !isfinite(tk)) {
                lfl |= BM_MAG_ST_NONFINITE;
                continue;
            }
            if (!(ms > 0.0f) || !(vol > 0.0f) || al < 0.0f || tk < 0.0f) {
                lfl |= BM_MAG_ST_RANGE;
                continue;
            }
        }
        float mu0_ms = p->mu0 * ms;
        float a2p1 = 1.0f + al * al;
        float gp = p->gamma / a2p1;
        if (!check_pos_f32(mu0_ms) || !check_pos_f32(a2p1) ||
            !check_pos_f32(gp)) {
            lfl |= BM_MAG_ST_RANGE;
            continue;
        }
        float cani = ku != 0.0f ? (2.0f * ku) / mu0_ms : 0.0f;
        float sig = 0.0f;
        if (tk > 0.0f && al > 0.0f) {
            float kb_v = p->k_b / vol;
            float kbt_v = kb_v * tk;
            float vth = ((2.0f * al) * (kbt_v / mu0_ms)) / gam_dt;
            if (!isfinite(kb_v) || !isfinite(kbt_v) || !isfinite(vth) ||
                vth < 0.0f || !isfinite(sqrtf(vth))) {
                lfl |= BM_MAG_ST_RANGE;
                continue;
            }
            sig = sqrtf(vth);
        }
        if (!isfinite(cani)) { lfl |= BM_MAG_ST_RANGE; continue; }

        double smx = 0.0, smy = 0.0, smz = 0.0;
        for (uint32_t step = 0u; step < n_steps; step++) {
            float htx = hx, hty = hy, htz = hz;
            if (sig > 0.0f) {
                uint32_t r[4];
                mag_philox4x32_10(s, step, MAG_PHILOX_TAG, 0u, k0, k1, r);
                float u0 = ((float)r[0] + 0.5f) * (1.0f / 4294967296.0f);
                float u1 = ((float)r[1] + 0.5f) * (1.0f / 4294967296.0f);
                float u2 = ((float)r[2] + 0.5f) * (1.0f / 4294967296.0f);
                float u3 = ((float)r[3] + 0.5f) * (1.0f / 4294967296.0f);
                float rad0 = sqrtf(-2.0f * logf(u0));
                float ang0 = (float)BM_MAG_TWO_PI * u1;
                float rad1 = sqrtf(-2.0f * logf(u2));
                float ang1 = (float)BM_MAG_TWO_PI * u3;
                htx += sig * (rad0 * cosf(ang0));
                hty += sig * (rad0 * sinf(ang0));
                htz += sig * (rad1 * cosf(ang1));
            }
            float md1 = mx * ux + my * uy + mz * uz;
            float s1 = cani * md1;
            float h1x = htx + s1 * ux, h1y = hty + s1 * uy, h1z = htz + s1 * uz;
            float c1x = my * h1z - mz * h1y;
            float c1y = mz * h1x - mx * h1z;
            float c1z = mx * h1y - my * h1x;
            float d1x = my * c1z - mz * c1y;
            float d1y = mz * c1x - mx * c1z;
            float d1z = mx * c1y - my * c1x;
            float k1x = -gp * (c1x + al * d1x);
            float k1y = -gp * (c1y + al * d1y);
            float k1z = -gp * (c1z + al * d1z);
            float mpx, mpy, mpz;
            if (fast_renorm3_f(mx + dt * k1x, my + dt * k1y, mz + dt * k1z,
                               &mpx, &mpy, &mpz) <= 0) {
                lfl |= BM_MAG_ST_NONFINITE;
                break;
            }
            float md2 = mpx * ux + mpy * uy + mpz * uz;
            float s2 = cani * md2;
            float h2x = htx + s2 * ux, h2y = hty + s2 * uy, h2z = htz + s2 * uz;
            float c2x = mpy * h2z - mpz * h2y;
            float c2y = mpz * h2x - mpx * h2z;
            float c2z = mpx * h2y - mpy * h2x;
            float d2x = mpy * c2z - mpz * c2y;
            float d2y = mpz * c2x - mpx * c2z;
            float d2z = mpx * c2y - mpy * c2x;
            float k2x = -gp * (c2x + al * d2x);
            float k2y = -gp * (c2y + al * d2y);
            float k2z = -gp * (c2z + al * d2z);
            if (fast_renorm3_f(mx + hdt * (k1x + k2x), my + hdt * (k1y + k2y),
                               mz + hdt * (k1z + k2z), &mx, &my, &mz) <= 0) {
                lfl |= BM_MAG_ST_NONFINITE;
                break;
            }
            if (c->avg_out != NULL) {
                smx += (double)mx;
                smy += (double)my;
                smz += (double)mz;
            }
        }
        float *mo = c->m_out + (size_t)s * 3u;
        mo[0] = mx; mo[1] = my; mo[2] = mz;
        if (!isfinite(mx) || !isfinite(my) || !isfinite(mz)) {
            lfl |= BM_MAG_ST_NONFINITE;
        }
        if (c->avg_out != NULL) {
            float *ao = c->avg_out + (size_t)s * 4u;
            double md = (double)mx * ux + (double)my * uy + (double)mz * uz;
            double ef = ((double)ku * (1.0 - md * md) -
                         (double)mu0_ms * ((double)mx * hx + (double)my * hy +
                                           (double)mz * hz)) *
                        (double)vol;
            ao[0] = (float)(smx / (double)n_steps);
            ao[1] = (float)(smy / (double)n_steps);
            ao[2] = (float)(smz / (double)n_steps);
            ao[3] = (float)ef;
            if (!isfinite(ao[0]) || !isfinite(ao[1]) || !isfinite(ao[2]) ||
                !isfinite(ao[3])) {
                lfl |= BM_MAG_ST_NONFINITE;
            }
        }
        tot += (double)mz;
        aux += (double)mz * (double)mz;
        if (c->want_stats) {
            ssq_add_d(&sc, &ss, (double)mx);
            ssq_add_d(&sc, &ss, (double)my);
            ssq_add_d(&sc, &ss, (double)mz);
            pk = fmax(pk, fmax(fabs((double)mx),
                               fmax(fabs((double)my), fabs((double)mz))));
        }
    }

    if (lfl != 0u) atomic_fetch_or_explicit(&c->flags, lfl, memory_order_relaxed);
    c->tot_p[part] = tot;
    c->aux_p[part] = aux;
    c->sc_p[part] = sc;
    c->ss_p[part] = ss;
    c->pk_p[part] = pk;
}

BM_MAG_HIDDEN bm_status bm_mag_cpu_thermal_range(
    const float *m_in, const float *spins_in, float *m_out, float *avg_out,
    const bm_mag_thermal_params *params, uint32_t s0, uint32_t s1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (s0 >= s1) {
        if (tot_out) *tot_out = 0.0;
        if (aux_out) *aux_out = 0.0;
        if (sc_out) *sc_out = 0.0;
        if (ss_out) *ss_out = 0.0;
        if (pk_out) *pk_out = 0.0;
        return BM_OK;
    }
    thermal_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.m_in = m_in;
    ctx.spins_in = spins_in;
    ctx.m_out = m_out;
    ctx.avg_out = avg_out;
    ctx.params = params;
    safe_norm3_f(params->u_ani[0], params->u_ani[1], params->u_ani[2], &ctx.ux,
                 &ctx.uy, &ctx.uz);
    ctx.s0 = s0;
    ctx.s1 = s1;
    ctx.want_stats = (sc_out != NULL);
    atomic_init(&ctx.flags, 0u);

    uint32_t nt = resolve_threads(params->threads, s1 - s0, 8u);
    mag_pool_run(thermal_cpu_worker, &ctx, nt);
    uint32_t fl = atomic_load_explicit(&ctx.flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t p = 0u; p < nt; p++) {
        tot += ctx.tot_p[p];
        aux += ctx.aux_p[p];
        ssq_merge_d(&sc, &ss, ctx.sc_p[p], ctx.ss_p[p]);
        if (ctx.pk_p[p] > pk) pk = ctx.pk_p[p];
    }
    if (!isfinite(tot) || !isfinite(aux)) return BM_ERR_NONFINITE;
    if (tot_out) *tot_out = tot;
    if (aux_out) *aux_out = aux;
    if (sc_out) *sc_out = sc;
    if (ss_out) *ss_out = ss;
    if (pk_out) *pk_out = pk;
    return BM_OK;
}

bm_status bm_cpu_mag_thermal_f32(
    const float *m_in, const float *spins_in, float *m_out, float *avg_out,
    const bm_mag_thermal_params *params, bm_mag_info *info)
{
    bm_status st = bm_mag_thermal_params_check(params);
    if (st != BM_OK) return st;
    if (m_in == NULL || m_out == NULL) return BM_ERR_ARG;

    const uint32_t B = params->n_spins;
    const size_t b3 = (size_t)B * 3u * sizeof(float);
    const size_t b4 = (size_t)B * 4u * sizeof(float);
    const size_t b8 = (size_t)B * 8u * sizeof(float);
    const mag_ptr_range outs[2] = {
        {m_out, b3}, {avg_out, avg_out ? b4 : 0u}};
    const mag_ptr_range ins[2] = {
        {m_in, b3}, {spins_in, spins_in ? b8 : 0u}};
    if (check_cpu_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_mag_cpu_thermal_range(
        m_in, spins_in, m_out, avg_out, params, 0u, B,
        info ? &tot : NULL, info ? &aux : NULL, info ? &sc : NULL,
        info ? &ss : NULL, info ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iterations = params->n_steps;
        info->total_value = tot / (double)B;
        info->aux_value = aux / (double)B;
        info->output_rms = ssq_rms_d(sc, ss, (size_t)B * 3u);
        info->output_peak = pk;
    }
    return BM_OK;
}
