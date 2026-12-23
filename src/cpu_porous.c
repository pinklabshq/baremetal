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

#include "linalg_pool.h"
#include <baremetal/porous.h>
#include <baremetal/sme.h>

#define HIDDEN __attribute__((visibility("hidden")))
#define POROUS_PI 3.14159265358979323846264338327950288
#define POROUS_TWO_PI 6.28318530717958647692528676655900577
#define POROUS_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define POROUS_MAX_BUF_BYTES ((size_t)UINT32_MAX)
#define POROUS_MG_MAX_LEVELS 10u

// ---------------------------------------------------------------------------
// Common Utilities, Overlap Checks, Error Priority (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

static inline int mul_ovf_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int mul_ovf_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

typedef struct ptr_span {
    const void *ptr;
    size_t len;
} ptr_span;

static inline int ptr_overlap(const void *a, size_t na, const void *b,
                              size_t nb)
{
    if (a == NULL || b == NULL || na == 0u || nb == 0u) return 0;
    const uintptr_t ua = (uintptr_t)a;
    const uintptr_t ub = (uintptr_t)b;
    if (ua < ub) return (size_t)(ub - ua) < na;
    return (size_t)(ua - ub) < nb;
}

static int check_ptr_overlaps(const ptr_span *outs, size_t n_outs,
                              const ptr_span *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_overlap(outs[i].ptr, outs[i].len, outs[j].ptr, outs[j].len))
                return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_overlap(outs[i].ptr, outs[i].len, ins[j].ptr, ins[j].len))
                return 1;
        }
    }
    return 0;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline void atomic_record_err(_Atomic int *dst, bm_status st)
{
    if (st == BM_OK) return;
    int cur = atomic_load_explicit(dst, memory_order_relaxed);
    for (;;) {
        bm_status nxt = merge_err((bm_status)cur, st);
        if ((int)nxt == cur) return;
        if (atomic_compare_exchange_weak_explicit(
                dst, &cur, (int)nxt, memory_order_relaxed,
                memory_order_relaxed)) {
            return;
        }
    }
}

static uint32_t resolve_threads(const bm_porous_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    const size_t cap =
        work > (1ull << 30) ? (size_t)(1ull << 30) : (size_t)work;
    uint32_t nt = bm_linalg_parts_for(cap);
    if (nt == 0u) nt = 1u;
    if (nt > BM_POROUS_MAX_THREADS) nt = BM_POROUS_MAX_THREADS;
    return nt;
}

static inline uint32_t pick_chunks(uint32_t threads, uint64_t items)
{
    if (threads <= 1u || items <= 1u) return 1u;
    uint64_t ch = (uint64_t)threads * 2ull;
    if (ch > items) ch = items;
    if (ch > BM_POOL_MAX_CHUNKS) ch = BM_POOL_MAX_CHUNKS;
    return (uint32_t)ch;
}

static int check_finite_f32(const float *p, size_t n)
{
    if (p == NULL) return 1;
    size_t i = 0u;
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(p + i));
        uint32x4_t bad = vceqq_u32(vandq_u32(u, exp_m), exp_m);
        if (vmaxvq_u32(bad) != 0u) return 0;
    }
    for (; i < n; i++) {
        if (!isfinite(p[i])) return 0;
    }
    return 1;
}

static bm_status check_pos_f32(const float *p, size_t n, int strict_pos)
{
    bm_status err = BM_OK;
    for (size_t i = 0u; i < n; i++) {
        const float v = p[i];
        if (!isfinite(v)) return BM_ERR_NONFINITE;
        if (strict_pos ? (v <= 0.0f) : (v < 0.0f)) err = BM_ERR_RANGE;
    }
    return err;
}

static void vec_rms_peak(const float *a, size_t n, double *rms_out,
                         double *peak_out)
{
    double pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double v = fabs((double)a[i]);
        if (v > pk) pk = v;
    }
    double rms = 0.0;
    if (pk > 0.0 && n > 0u) {
        double ssq = 0.0;
        for (size_t i = 0u; i < n; i++) {
            const double q = (double)a[i] / pk;
            ssq += q * q;
        }
        rms = pk * sqrt(ssq / (double)n);
    }
    *rms_out = rms;
    *peak_out = pk;
}

// Scale-free harmonic mean immune to float32 overflow and G16 FTZ:
// 2*ka*kb / (ka + kb) = lo / (0.5 + 0.5*(lo/hi)) for ka, kb > 0.
static inline float harm_k_f32(float ka, float kb)
{
    const float lo = ka < kb ? ka : kb;
    const float hi = ka < kb ? kb : ka;
    if (hi <= 0.0f) return 0.0f;
    const float r = lo / hi;
    return lo / (0.5f + 0.5f * r);
}

static inline float norm3_safe_f32(float x, float y, float z)
{
    const float ax = fabsf(x), ay = fabsf(y), az = fabsf(z);
    float m = ax > ay ? ax : ay;
    if (az > m) m = az;
    if (m <= 0.0f) return 0.0f;
    const float rx = ax / m, ry = ay / m, rz = az / m;
    return m * sqrtf(rx * rx + ry * ry + rz * rz);
}

static inline float fast_pow_pos_f32(float x, float p)
{
    if (x <= 0.0f) return 0.0f;
    if (p == 1.0f) return x;
    if (p == 2.0f) return x * x;
    if (p == 3.0f) return x * x * x;
    if (p == 0.0f) return 1.0f;
    return powf(x, p);
}

// Exact bit-identical uncontracted float32 Philox4x32-10 + Box-Muller helpers
// matching the MSL implementation under MTLMathModeSafe to 0 ULP.
static inline void philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                 uint32_t c3, uint32_t k0, uint32_t k1,
                                 uint32_t out[4])
{
    for (int r = 0; r < 10; r++) {
        const uint64_t prod0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        const uint64_t prod1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        const uint32_t hi0 = (uint32_t)(prod0 >> 32u);
        const uint32_t lo0 = (uint32_t)prod0;
        const uint32_t hi1 = (uint32_t)(prod1 >> 32u);
        const uint32_t lo1 = (uint32_t)prod1;
        const uint32_t n0 = hi1 ^ c1 ^ k0;
        const uint32_t n1 = lo1;
        const uint32_t n2 = hi0 ^ c3 ^ k1;
        const uint32_t n3 = lo0;
        c0 = n0;
        c1 = n1;
        c2 = n2;
        c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline float exact_logf_u01(float x)
{
    uint32_t bits = 0u;
    memcpy(&bits, &x, sizeof bits);
    int32_t e = (int32_t)(bits >> 23u) - 127;
    uint32_t mb = (bits & 0x007FFFFFu) | 0x3F800000u;
    float m = 0.0f;
    memcpy(&m, &mb, sizeof m);
    if (m > 1.4142135623730951f) {
        m = m * 0.5f;
        e += 1;
    }
    const float f = m - 1.0f;
    const float f2 = f * f;
    float p = 7.0376836292e-2f;
    p = p * f - 1.1514610310e-1f;
    p = p * f + 1.1676998740e-1f;
    p = p * f - 1.2420140846e-1f;
    p = p * f + 1.4249322787e-1f;
    p = p * f - 1.6668057665e-1f;
    p = p * f + 2.0000714765e-1f;
    p = p * f - 2.4999993993e-1f;
    p = p * f + 3.3333331174e-1f;
    const float ef = (float)e;
    const float poly = ((p * (f2 * f)) - (0.5f * f2)) + f;
    return (poly + (ef * -2.12194440e-4f)) + (ef * 0.693359375f);
}

static inline void exact_sincos_turn(float u, float *s_out, float *c_out)
{
    const float x = u * 8.0f;
    const uint32_t oct = (uint32_t)x & 7u;
    const float frac = x - (float)((uint32_t)x);
    const float t = (((oct & 1u) != 0u) ? (1.0f - frac) : frac) * 0.7853981634f;
    const float t2 = t * t;
    const float sp =
        t * (1.0f + t2 * (-1.66666657e-1f +
                          t2 * (8.33330210e-3f + t2 * -1.98074187e-4f)));
    const float cp =
        1.0f + t2 * (-0.5f + t2 * (4.16666418e-2f + t2 * -1.38873163e-3f));
    const float a = ((oct == 0u || oct == 3u || oct == 4u || oct == 7u) ? sp : cp);
    const float b = ((oct == 0u || oct == 3u || oct == 4u || oct == 7u) ? cp : sp);
    *s_out = (oct >= 4u) ? -a : a;
    *c_out = (oct >= 2u && oct <= 5u) ? -b : b;
}

static inline void philox_normal4(uint32_t c0, uint32_t c1, uint32_t c2,
                                  uint32_t c3, uint32_t k0, uint32_t k1,
                                  float z[4])
{
    uint32_t r[4];
    philox4x32_10(c0, c1, c2, c3, k0, k1, r);
    const float inv24 = 1.0f / 16777216.0f;
    const float u0 = ((float)(r[0] >> 8u) + 0.5f) * inv24;
    const float u1 = ((float)(r[1] >> 8u) + 0.5f) * inv24;
    const float u2 = ((float)(r[2] >> 8u) + 0.5f) * inv24;
    const float u3 = ((float)(r[3] >> 8u) + 0.5f) * inv24;
    const float rad0 = sqrtf(-2.0f * exact_logf_u01(u0));
    const float rad1 = sqrtf(-2.0f * exact_logf_u01(u2));
    float s0 = 0.0f, c_0 = 0.0f, s1 = 0.0f, c_1 = 0.0f;
    exact_sincos_turn(u1, &s0, &c_0);
    exact_sincos_turn(u3, &s1, &c_1);
    z[0] = rad0 * c_0;
    z[1] = rad0 * s0;
    z[2] = rad1 * c_1;
    z[3] = rad1 * s1;
}

// ---------------------------------------------------------------------------
// Descriptor Defaults and Validation (Strict NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_porous_darcy3d_desc bm_porous_darcy3d_desc_default(uint32_t batch,
                                                      uint32_t nz, uint32_t ny,
                                                      uint32_t nx,
                                                      bm_porous_darcy_bc bc)
{
    bm_porous_darcy3d_desc d;
    memset(&d, 0, sizeof d);
    d.batch = batch;
    d.nz = nz;
    d.ny = ny;
    d.nx = nx;
    d.max_iters = 64u;
    d.bc = bc;
    d.tol = 1e-6f;
    d.mu = 1.0f;
    d.dx = 1.0f;
    d.dy = 1.0f;
    d.dz = 1.0f;
    d.p_left = 1.0f;
    d.p_right = 0.0f;
    d.flags = 0u;
    return d;
}

bm_porous_impes_desc bm_porous_impes_desc_default(uint32_t nz, uint32_t ny,
                                                  uint32_t nx,
                                                  uint32_t n_steps,
                                                  bm_porous_impes_bc bc)
{
    bm_porous_impes_desc d;
    memset(&d, 0, sizeof d);
    d.nz = nz;
    d.ny = ny;
    d.nx = nx;
    d.n_steps = n_steps;
    d.n_substeps = 4u;
    d.p_iters = 24u;
    d.bc = bc;
    d.dt = 0.05f;
    d.dx = 1.0f;
    d.dy = 1.0f;
    d.dz = 1.0f;
    d.mu_w = 1.0f;
    d.mu_o = 2.0f;
    d.swr = 0.2f;
    d.sor = 0.2f;
    d.krw_max = 1.0f;
    d.kro_max = 1.0f;
    d.nw = 2.0f;
    d.no = 2.0f;
    d.pc_entry = 0.0f;
    d.nc = 2.0f;
    d.u_inj = 0.2f;
    d.p_out = 0.0f;
    d.p_tol = 1e-5f;
    d.flags = 0u;
    return d;
}

bm_porous_biot_desc bm_porous_biot_desc_default(uint32_t nz, uint32_t ny,
                                                uint32_t nx, uint32_t n_steps,
                                                bm_porous_biot_bc bc)
{
    bm_porous_biot_desc d;
    memset(&d, 0, sizeof d);
    d.nz = nz;
    d.ny = ny;
    d.nx = nx;
    d.n_steps = n_steps;
    d.n_fs_iters = 4u;
    d.lin_iters = 24u;
    d.bc = bc;
    d.dt = 0.01f;
    d.dx = 1.0f;
    d.dy = 1.0f;
    d.dz = 1.0f;
    d.lame_lambda = 1.0f;
    d.lame_mu = 1.0f;
    d.alpha = 1.0f;
    d.biot_m = 5.0f;
    d.kappa = 0.1f;
    d.sigma_top = 1.0f;
    d.p_top = 0.0f;
    d.tol = 1e-6f;
    d.flags = 0u;
    return d;
}

bm_porous_dual_poro_desc bm_porous_dual_poro_desc_default(
    uint32_t batch, uint32_t ny, uint32_t nx, uint32_t n_steps,
    bm_porous_dp_bc bc)
{
    bm_porous_dual_poro_desc d;
    memset(&d, 0, sizeof d);
    d.batch = batch;
    d.ny = ny;
    d.nx = nx;
    d.n_steps = n_steps;
    d.bc = bc;
    d.dt = 0.05f;
    d.dx = 1.0f;
    d.dy = 1.0f;
    d.theta = 0.5f;
    d.mu = 1.0f;
    d.sigma = 0.25f;
    d.km = 0.1f;
    d.k_mat_flow = 0.0f;
    d.p_bc = 0.0f;
    d.flags = 0u;
    return d;
}

bm_porous_transport_desc bm_porous_transport_desc_default(
    uint32_t nz, uint32_t ny, uint32_t nx, uint32_t n_steps,
    bm_porous_tvd_limiter limiter, bm_porous_sorption sorption,
    bm_porous_trans_bc bc)
{
    bm_porous_transport_desc d;
    memset(&d, 0, sizeof d);
    d.nz = nz;
    d.ny = ny;
    d.nx = nx;
    d.n_steps = n_steps;
    d.limiter = limiter;
    d.sorption = sorption;
    d.bc = bc;
    d.dt = 0.1f;
    d.dx = 1.0f;
    d.dy = 1.0f;
    d.dz = 1.0f;
    d.vx0 = 1.0f;
    d.vy0 = 0.0f;
    d.vz0 = 0.0f;
    d.d_mol = 0.05f;
    d.alpha_l = 0.1f;
    d.alpha_t = 0.02f;
    d.kd_linear = 0.0f;
    d.q_max = 0.0f;
    d.k_langmuir = 0.0f;
    d.decay_lambda = 0.0f;
    d.c_inlet = 1.0f;
    d.flags = 0u;
    return d;
}

bm_porous_esmda_desc bm_porous_esmda_desc_default(uint32_t batch,
                                                  uint32_t n_params,
                                                  uint32_t n_ens,
                                                  uint32_t n_obs,
                                                  uint32_t n_assim,
                                                  bm_porous_esmda_obs obs_mode)
{
    bm_porous_esmda_desc d;
    memset(&d, 0, sizeof d);
    d.batch = batch;
    d.n_params = n_params;
    d.n_ens = n_ens;
    d.n_obs = n_obs;
    d.n_assim = n_assim;
    d.obs_mode = obs_mode;
    d.k_ref = 1.0f;
    d.mu = 1.0f;
    d.seed_lo = 0x17700001u;
    d.seed_hi = 0x9E3779B9u;
    d.flags = 0u;
    return d;
}

bm_status bm_porous_params_check(const bm_porous_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->flags != 0u) return BM_ERR_ARG;
    if (params->threads > BM_POROUS_MAX_THREADS) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_porous_darcy3d_desc_check(const bm_porous_darcy3d_desc *d)
{
    if (d == NULL) return BM_ERR_ARG;
    if (d->flags != 0u ||
        (d->bc != BM_POROUS_DARCY_DIRICHLET_X &&
         d->bc != BM_POROUS_DARCY_DIRICHLET_ALL &&
         d->bc != BM_POROUS_DARCY_NEUMANN_WELLS)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->tol) || !isfinite(d->mu) || !isfinite(d->dx) ||
        !isfinite(d->dy) || !isfinite(d->dz) || !isfinite(d->p_left) ||
        !isfinite(d->p_right)) {
        return BM_ERR_NONFINITE;
    }
    if (d->batch == 0u || d->batch > BM_POROUS_MAX_BATCH || d->nx == 0u ||
        d->ny == 0u || d->nz == 0u || d->nx > BM_POROUS_MAX_DIM ||
        d->ny > BM_POROUS_MAX_DIM || d->nz > BM_POROUS_MAX_DIM ||
        d->max_iters == 0u || d->max_iters > BM_POROUS_MAX_ITERS ||
        d->tol <= 0.0f || d->tol >= 1.0f || d->mu <= 0.0f || d->dx <= 0.0f ||
        d->dy <= 0.0f || d->dz <= 0.0f) {
        return BM_ERR_RANGE;
    }
    const uint64_t ncell = (uint64_t)d->nx * d->ny * d->nz;
    uint64_t tot = 0ull;
    if (ncell > BM_POROUS_MAX_GRID_CELLS ||
        mul_ovf_u64(ncell, d->batch, &tot) ||
        tot > BM_POROUS_MAX_GRID_CELLS) {
        return BM_ERR_RANGE;
    }
    const uint64_t fx = (uint64_t)d->batch * d->nz * d->ny * (d->nx + 1u) * 4ull;
    const uint64_t fy = (uint64_t)d->batch * d->nz * (d->ny + 1u) * d->nx * 4ull;
    const uint64_t fz = (uint64_t)d->batch * (d->nz + 1u) * d->ny * d->nx * 4ull;
    if (fx > POROUS_MAX_BUF_BYTES || fy > POROUS_MAX_BUF_BYTES ||
        fz > POROUS_MAX_BUF_BYTES) {
        return BM_ERR_RANGE;
    }
    const float h_max = fmaxf(d->dx, fmaxf(d->dy, d->dz));
    const float rx = h_max / d->dx, ry = h_max / d->dy, rz = h_max / d->dz;
    if (!isfinite(rx * rx) || !isfinite(ry * ry) || !isfinite(rz * rz)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_porous_impes_desc_check(const bm_porous_impes_desc *d)
{
    if (d == NULL) return BM_ERR_ARG;
    if (d->flags != 0u ||
        (d->bc != BM_POROUS_IMPES_FLUX_X && d->bc != BM_POROUS_IMPES_WELLS)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->dt) || !isfinite(d->dx) || !isfinite(d->dy) ||
        !isfinite(d->dz) || !isfinite(d->mu_w) || !isfinite(d->mu_o) ||
        !isfinite(d->swr) || !isfinite(d->sor) || !isfinite(d->krw_max) ||
        !isfinite(d->kro_max) || !isfinite(d->nw) || !isfinite(d->no) ||
        !isfinite(d->pc_entry) || !isfinite(d->nc) || !isfinite(d->u_inj) ||
        !isfinite(d->p_out) || !isfinite(d->p_tol)) {
        return BM_ERR_NONFINITE;
    }
    if (d->nx == 0u || d->ny == 0u || d->nz == 0u ||
        d->nx > BM_POROUS_MAX_DIM || d->ny > BM_POROUS_MAX_DIM ||
        d->nz > BM_POROUS_MAX_DIM || d->n_steps == 0u ||
        d->n_steps > BM_POROUS_MAX_STEPS || d->n_substeps == 0u ||
        d->n_substeps > BM_POROUS_MAX_SUBSTEPS || d->p_iters == 0u ||
        d->p_iters > BM_POROUS_MAX_ITERS || d->dt <= 0.0f || d->dx <= 0.0f ||
        d->dy <= 0.0f || d->dz <= 0.0f || d->mu_w <= 0.0f || d->mu_o <= 0.0f ||
        d->swr < 0.0f || d->sor < 0.0f || d->swr + d->sor >= 1.0f ||
        d->krw_max <= 0.0f || d->kro_max <= 0.0f || d->nw <= 0.0f ||
        d->no <= 0.0f || d->pc_entry < 0.0f || d->nc <= 0.0f ||
        d->u_inj < 0.0f || d->p_tol <= 0.0f || d->p_tol >= 1.0f) {
        return BM_ERR_RANGE;
    }
    const uint64_t ncell = (uint64_t)d->nx * d->ny * d->nz;
    if (ncell > BM_POROUS_MAX_GRID_CELLS ||
        ncell * 4ull > POROUS_MAX_BUF_BYTES) {
        return BM_ERR_RANGE;
    }
    const float h_max = fmaxf(d->dx, fmaxf(d->dy, d->dz));
    const float rx = h_max / d->dx, ry = h_max / d->dy, rz = h_max / d->dz;
    if (!isfinite(rx * rx) || !isfinite(ry * ry) || !isfinite(rz * rz) ||
        !isfinite(d->krw_max / d->mu_w) || !isfinite(d->kro_max / d->mu_o)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_porous_biot_desc_check(const bm_porous_biot_desc *d)
{
    if (d == NULL) return BM_ERR_ARG;
    if (d->flags != 0u ||
        (d->bc != BM_POROUS_BIOT_CONSOLIDATION &&
         d->bc != BM_POROUS_BIOT_UNDRAINED)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->dt) || !isfinite(d->dx) || !isfinite(d->dy) ||
        !isfinite(d->dz) || !isfinite(d->lame_lambda) ||
        !isfinite(d->lame_mu) || !isfinite(d->alpha) || !isfinite(d->biot_m) ||
        !isfinite(d->kappa) || !isfinite(d->sigma_top) ||
        !isfinite(d->p_top) || !isfinite(d->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (d->nx == 0u || d->ny == 0u || d->nz == 0u ||
        d->nx > BM_POROUS_MAX_DIM || d->ny > BM_POROUS_MAX_DIM ||
        d->nz > BM_POROUS_MAX_DIM || d->n_steps == 0u ||
        d->n_steps > BM_POROUS_MAX_STEPS || d->n_fs_iters == 0u ||
        d->n_fs_iters > 128u || d->lin_iters == 0u ||
        d->lin_iters > BM_POROUS_MAX_ITERS || d->dt <= 0.0f || d->dx <= 0.0f ||
        d->dy <= 0.0f || d->dz <= 0.0f || d->lame_lambda < 0.0f ||
        d->lame_mu <= 0.0f || d->alpha <= 0.0f || d->alpha > 1.0f ||
        d->biot_m <= 0.0f || d->kappa < 0.0f || d->tol <= 0.0f ||
        d->tol >= 1.0f) {
        return BM_ERR_RANGE;
    }
    const uint64_t ncell = (uint64_t)d->nx * d->ny * d->nz;
    const uint64_t ns = d->nz > 1u ? 6ull : 3ull;
    if (ncell > BM_POROUS_MAX_GRID_CELLS ||
        ncell * ns * 4ull > POROUS_MAX_BUF_BYTES) {
        return BM_ERR_RANGE;
    }
    const float h_mod = d->lame_lambda + 2.0f * d->lame_mu;
    const float inv_m = 1.0f / d->biot_m;
    const float beta_fs = (d->alpha * d->alpha) / h_mod;
    const float tk_x = ((d->dt * d->kappa) / d->dx) / d->dx;
    const float tk_y = ((d->dt * d->kappa) / d->dy) / d->dy;
    const float tk_z = ((d->dt * d->kappa) / d->dz) / d->dz;
    if (!isfinite(h_mod) || h_mod <= 0.0f || !isfinite(inv_m) ||
        !isfinite(beta_fs) || !isfinite(inv_m + beta_fs) ||
        !isfinite(tk_x) || !isfinite(tk_y) || !isfinite(tk_z) ||
        !isfinite(h_mod / d->dx) || !isfinite(h_mod / d->dy) ||
        (d->nz > 1u && !isfinite(h_mod / d->dz))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_porous_dual_poro_desc_check(const bm_porous_dual_poro_desc *d)
{
    if (d == NULL) return BM_ERR_ARG;
    if (d->flags != 0u ||
        (d->bc != BM_POROUS_DP_NEUMANN &&
         d->bc != BM_POROUS_DP_DIRICHLET_RIGHT &&
         d->bc != BM_POROUS_DP_DIRICHLET_BOTH)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->dt) || !isfinite(d->dx) || !isfinite(d->dy) ||
        !isfinite(d->theta) || !isfinite(d->mu) || !isfinite(d->sigma) ||
        !isfinite(d->km) || !isfinite(d->k_mat_flow) || !isfinite(d->p_bc)) {
        return BM_ERR_NONFINITE;
    }
    if (d->batch == 0u || d->batch > BM_POROUS_MAX_BATCH || d->nx == 0u ||
        d->ny == 0u || d->n_steps == 0u || d->n_steps > BM_POROUS_MAX_STEPS ||
        d->dt <= 0.0f || d->dx <= 0.0f || d->dy <= 0.0f || d->theta < 0.5f ||
        d->theta > 1.0f || d->mu <= 0.0f || d->sigma < 0.0f || d->km < 0.0f ||
        d->k_mat_flow < 0.0f) {
        return BM_ERR_RANGE;
    }
    const uint64_t ncell = (uint64_t)d->nx * d->ny;
    uint64_t tot = 0ull;
    if (ncell > BM_POROUS_MAX_DP_CELLS ||
        mul_ovf_u64(ncell, d->batch, &tot) ||
        tot * 4ull > POROUS_MAX_BUF_BYTES || tot > BM_POROUS_MAX_GRID_CELLS) {
        return BM_ERR_RANGE;
    }
    const float gam = (d->sigma * d->km) / d->mu;
    const float tmx = ((d->k_mat_flow / d->mu) / d->dx) / d->dx;
    const float tmy =
        d->ny > 1u ? (((d->k_mat_flow / d->mu) / d->dy) / d->dy) : 0.0f;
    if (!isfinite(gam) || !isfinite(tmx) || !isfinite(tmy)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_porous_transport_desc_check(const bm_porous_transport_desc *d)
{
    if (d == NULL) return BM_ERR_ARG;
    if ((d->flags & ~BM_POROUS_TRANS_SSPRK2) != 0u ||
        (d->limiter != BM_POROUS_TVD_VAN_LEER &&
         d->limiter != BM_POROUS_TVD_SUPERBEE &&
         d->limiter != BM_POROUS_TVD_UPWIND) ||
        (d->sorption != BM_POROUS_SORP_LINEAR &&
         d->sorption != BM_POROUS_SORP_LANGMUIR) ||
        (d->bc != BM_POROUS_TRANS_INLET_X &&
         d->bc != BM_POROUS_TRANS_CLOSED &&
         d->bc != BM_POROUS_TRANS_PERIODIC)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->dt) || !isfinite(d->dx) || !isfinite(d->dy) ||
        !isfinite(d->dz) || !isfinite(d->vx0) || !isfinite(d->vy0) ||
        !isfinite(d->vz0) || !isfinite(d->d_mol) || !isfinite(d->alpha_l) ||
        !isfinite(d->alpha_t) || !isfinite(d->kd_linear) ||
        !isfinite(d->q_max) || !isfinite(d->k_langmuir) ||
        !isfinite(d->decay_lambda) || !isfinite(d->c_inlet)) {
        return BM_ERR_NONFINITE;
    }
    if (d->nx == 0u || d->ny == 0u || d->nz == 0u ||
        d->nx > BM_POROUS_MAX_DIM || d->ny > BM_POROUS_MAX_DIM ||
        d->nz > BM_POROUS_MAX_DIM || d->n_steps == 0u ||
        d->n_steps > BM_POROUS_MAX_STEPS || d->dt <= 0.0f || d->dx <= 0.0f ||
        d->dy <= 0.0f || d->dz <= 0.0f || d->d_mol < 0.0f ||
        d->alpha_l < 0.0f || d->alpha_t < 0.0f || d->kd_linear < 0.0f ||
        d->q_max < 0.0f || d->k_langmuir < 0.0f || d->decay_lambda < 0.0f ||
        d->c_inlet < 0.0f) {
        return BM_ERR_RANGE;
    }
    const uint64_t ncell = (uint64_t)d->nx * d->ny * d->nz;
    if (ncell > BM_POROUS_MAX_GRID_CELLS ||
        ncell * 4ull > POROUS_MAX_BUF_BYTES) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(1.0f / d->dx) || !isfinite(1.0f / d->dy) ||
        !isfinite(1.0f / d->dz) || !isfinite(d->dt * d->decay_lambda) ||
        (d->sorption == BM_POROUS_SORP_LANGMUIR &&
         !isfinite(d->q_max * d->k_langmuir))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_porous_esmda_desc_check(const bm_porous_esmda_desc *d)
{
    if (d == NULL) return BM_ERR_ARG;
    if ((d->flags & ~BM_POROUS_ESMDA_EXACT_COV) != 0u ||
        (d->obs_mode != BM_POROUS_ESMDA_PEACEMAN &&
         d->obs_mode != BM_POROUS_ESMDA_LINEAR)) {
        return BM_ERR_ARG;
    }
    if (!isfinite(d->k_ref) || !isfinite(d->mu)) return BM_ERR_NONFINITE;
    if (d->batch == 0u || d->batch > BM_POROUS_MAX_BATCH || d->n_params == 0u ||
        d->n_params > BM_POROUS_MAX_ESMDA_PARAMS || d->n_ens < 2u ||
        d->n_ens > BM_POROUS_MAX_ESMDA_ENS || d->n_obs == 0u ||
        d->n_obs > BM_POROUS_MAX_ESMDA_OBS || d->n_assim == 0u ||
        d->n_assim > BM_POROUS_MAX_ESMDA_ASSIM || d->k_ref <= 0.0f ||
        d->mu <= 0.0f) {
        return BM_ERR_RANGE;
    }
    uint64_t mn = 0ull, tot = 0ull;
    if (mul_ovf_u64(d->n_params, d->n_ens, &mn) ||
        mul_ovf_u64(mn, d->batch, &tot) ||
        tot * 4ull > POROUS_MAX_BUF_BYTES ||
        tot * 16ull > POROUS_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shared 3D/2D Cell-Centered Exact-Galerkin Multigrid PCG Engine
// ---------------------------------------------------------------------------

typedef struct mg_level {
    uint32_t nx, ny, nz;
    size_t n;
    float *tx;   // [n] east face (i, i+1)
    float *ty;   // [n] north face (j, j+1)
    float *tz;   // [n] top face (k, k+1)
    float *dbc;  // [n] boundary/well diagonal
    float *diag; // [n] total diagonal
    float *r;    // [n] level RHS
    float *z;    // [n] level solution
    float *res;  // [n] fine residual scratch
} mg_level;

typedef struct mg_hier {
    uint32_t n_levels;
    mg_level lv[POROUS_MG_MAX_LEVELS];
    float *buf_raw; // single contiguous allocation for all levels
} mg_hier;

static void mg_hier_free(mg_hier *h)
{
    free(h->buf_raw);
    memset(h, 0, sizeof *h);
}

static bm_status mg_hier_alloc(mg_hier *h, uint32_t nx, uint32_t ny,
                               uint32_t nz)
{
    memset(h, 0, sizeof *h);
    uint32_t l = 0u;
    uint32_t cx = nx, cy = ny, cz = nz;
    size_t tot_floats = 0u;
    for (;;) {
        const size_t n = (size_t)cx * cy * cz;
        h->lv[l].nx = cx;
        h->lv[l].ny = cy;
        h->lv[l].nz = cz;
        h->lv[l].n = n;
        // 8 arrays per level: tx, ty, tz, dbc, diag, r, z, res
        size_t need = 0u;
        if (mul_ovf_sz(n, 8u, &need) || tot_floats > SIZE_MAX - need) {
            return BM_ERR_MEMORY;
        }
        tot_floats += need;
        l++;
        if (l >= POROUS_MG_MAX_LEVELS || (cx <= 4u && cy <= 4u && cz <= 4u)) {
            break;
        }
        const uint32_t nx2 = cx > 1u ? (cx + 1u) >> 1u : 1u;
        const uint32_t ny2 = cy > 1u ? (cy + 1u) >> 1u : 1u;
        const uint32_t nz2 = cz > 1u ? (cz + 1u) >> 1u : 1u;
        if (nx2 == cx && ny2 == cy && nz2 == cz) break;
        cx = nx2;
        cy = ny2;
        cz = nz2;
    }
    h->n_levels = l;
    size_t bytes = 0u;
    if (mul_ovf_sz(tot_floats, sizeof(float), &bytes) ||
        bytes > POROUS_MAX_RAM_BYTES / 2ull) {
        return BM_ERR_MEMORY;
    }
    h->buf_raw = (float *)malloc(bytes > 0u ? bytes : 64u);
    if (h->buf_raw == NULL) return BM_ERR_MEMORY;
    float *cur = h->buf_raw;
    for (uint32_t k = 0u; k < l; k++) {
        const size_t n = h->lv[k].n;
        h->lv[k].tx = cur; cur += n;
        h->lv[k].ty = cur; cur += n;
        h->lv[k].tz = cur; cur += n;
        h->lv[k].dbc = cur; cur += n;
        h->lv[k].diag = cur; cur += n;
        h->lv[k].r = cur; cur += n;
        h->lv[k].z = cur; cur += n;
        h->lv[k].res = cur; cur += n;
    }
    return BM_OK;
}

static void mg_compute_diag(mg_level *lv)
{
    const uint32_t nx = lv->nx, ny = lv->ny, nz = lv->nz;
    const size_t sxy = (size_t)nx * ny;
    for (uint32_t k = 0u; k < nz; k++) {
        for (uint32_t j = 0u; j < ny; j++) {
            const size_t row = (size_t)k * sxy + (size_t)j * nx;
            for (uint32_t i = 0u; i < nx; i++) {
                const size_t idx = row + i;
                float d = lv->dbc[idx] + lv->tx[idx] + lv->ty[idx] + lv->tz[idx];
                if (i > 0u) d += lv->tx[idx - 1u];
                if (j > 0u) d += lv->ty[idx - nx];
                if (k > 0u) d += lv->tz[idx - sxy];
                lv->diag[idx] = d;
            }
        }
    }
}

// Exact finite-volume Galerkin coarsening: A_{l+1} = P^T A_l P.
static void mg_coarsen_all(mg_hier *h)
{
    mg_compute_diag(&h->lv[0]);
    for (uint32_t l = 0u; l + 1u < h->n_levels; l++) {
        const mg_level *f = &h->lv[l];
        mg_level *c = &h->lv[l + 1u];
        const uint32_t fnx = f->nx, fny = f->ny, fnz = f->nz;
        const size_t fsxy = (size_t)fnx * fny;
        const uint32_t cnx = c->nx, cny = c->ny, cnz = c->nz;
        const size_t csxy = (size_t)cnx * cny;
        for (uint32_t ck = 0u; ck < cnz; ck++) {
            const uint32_t fk0 = ck * 2u;
            const uint32_t fk1 = (fk0 + 1u < fnz) ? (fk0 + 1u) : fk0;
            const int has_z1 = (fk0 + 1u < fnz);
            for (uint32_t cj = 0u; cj < cny; cj++) {
                const uint32_t fj0 = cj * 2u;
                const uint32_t fj1 = (fj0 + 1u < fny) ? (fj0 + 1u) : fj0;
                const int has_y1 = (fj0 + 1u < fny);
                for (uint32_t ci = 0u; ci < cnx; ci++) {
                    const uint32_t fi0 = ci * 2u;
                    const uint32_t fi1 = (fi0 + 1u < fnx) ? (fi0 + 1u) : fi0;
                    const int has_x1 = (fi0 + 1u < fnx);
                    const size_t cidx =
                        (size_t)ck * csxy + (size_t)cj * cnx + ci;
                    float dbc_s = 0.0f;
                    for (uint32_t fk = fk0; fk <= fk1; fk++) {
                        for (uint32_t fj = fj0; fj <= fj1; fj++) {
                            const size_t frow = (size_t)fk * fsxy + (size_t)fj * fnx;
                            dbc_s += f->dbc[frow + fi0];
                            if (has_x1) dbc_s += f->dbc[frow + fi1];
                        }
                    }
                    c->dbc[cidx] = dbc_s;

                    float tx_s = 0.0f;
                    if (ci + 1u < cnx && has_x1) {
                        for (uint32_t fk = fk0; fk <= fk1; fk++) {
                            for (uint32_t fj = fj0; fj <= fj1; fj++) {
                                tx_s += f->tx[(size_t)fk * fsxy +
                                              (size_t)fj * fnx + fi1];
                            }
                        }
                    }
                    c->tx[cidx] = tx_s;

                    float ty_s = 0.0f;
                    if (cj + 1u < cny && has_y1) {
                        for (uint32_t fk = fk0; fk <= fk1; fk++) {
                            const size_t frow = (size_t)fk * fsxy + (size_t)fj1 * fnx;
                            ty_s += f->ty[frow + fi0];
                            if (has_x1) ty_s += f->ty[frow + fi1];
                        }
                    }
                    c->ty[cidx] = ty_s;

                    float tz_s = 0.0f;
                    if (ck + 1u < cnz && has_z1) {
                        for (uint32_t fj = fj0; fj <= fj1; fj++) {
                            const size_t frow = (size_t)fk1 * fsxy + (size_t)fj * fnx;
                            tz_s += f->tz[frow + fi0];
                            if (has_x1) tz_s += f->tz[frow + fi1];
                        }
                    }
                    c->tz[cidx] = tz_s;
                }
            }
        }
        mg_compute_diag(c);
    }
}

typedef struct mg_spmv_ctx {
    const mg_level *lv;
    const float *x;
    float *y;
    const float *r; // when non-NULL, computes y = r - A*x
} mg_spmv_ctx;

static void mg_spmv_worker(void *vctx, uint32_t ch, uint32_t chunks)
{
    const mg_spmv_ctx *c = (const mg_spmv_ctx *)vctx;
    const mg_level *lv = c->lv;
    const uint32_t nx = lv->nx, ny = lv->ny, nz = lv->nz;
    const size_t sxy = (size_t)nx * ny;
    const uint32_t tot_rows = nz * ny;
    const uint32_t r0 = (uint32_t)(((uint64_t)tot_rows * ch) / chunks);
    const uint32_t r1 = (uint32_t)(((uint64_t)tot_rows * (ch + 1u)) / chunks);
    const float *tx = lv->tx, *ty = lv->ty, *tz = lv->tz, *dg = lv->diag;
    const float *x = c->x, *rhs = c->r;
    float *y = c->y;
    for (uint32_t gr = r0; gr < r1; gr++) {
        const uint32_t k = gr / ny;
        const uint32_t j = gr - k * ny;
        const size_t row = (size_t)gr * nx;
        const int has_ym = (j > 0u), has_yp = (j + 1u < ny);
        const int has_zm = (k > 0u), has_zp = (k + 1u < nz);
        for (uint32_t i = 0u; i < nx; i++) {
            const size_t idx = row + i;
            float ax = dg[idx] * x[idx];
            if (i > 0u) ax -= tx[idx - 1u] * x[idx - 1u];
            if (i + 1u < nx) ax -= tx[idx] * x[idx + 1u];
            if (has_ym) ax -= ty[idx - nx] * x[idx - nx];
            if (has_yp) ax -= ty[idx] * x[idx + nx];
            if (has_zm) ax -= tz[idx - sxy] * x[idx - sxy];
            if (has_zp) ax -= tz[idx] * x[idx + sxy];
            y[idx] = rhs != NULL ? (rhs[idx] - ax) : ax;
        }
    }
}

static void mg_apply_a(const mg_level *lv, const float *x, float *y,
                       const float *r_minus, uint32_t threads)
{
    mg_spmv_ctx ctx = {lv, x, y, r_minus};
    const uint32_t tot_rows = lv->nz * lv->ny;
    const uint32_t ch =
        (threads > 1u && lv->n >= 8192u) ? pick_chunks(threads, tot_rows) : 1u;
    if (ch <= 1u) {
        mg_spmv_worker(&ctx, 0u, 1u);
    } else {
        bm_pool_run(mg_spmv_worker, &ctx, threads, ch);
    }
}

typedef struct mg_rbgs_ctx {
    const mg_level *lv;
    const float *r;
    float *z;
    uint32_t color;
} mg_rbgs_ctx;

static void mg_rbgs_worker(void *vctx, uint32_t ch, uint32_t chunks)
{
    const mg_rbgs_ctx *c = (const mg_rbgs_ctx *)vctx;
    const mg_level *lv = c->lv;
    const uint32_t nx = lv->nx, ny = lv->ny, nz = lv->nz;
    const size_t sxy = (size_t)nx * ny;
    const uint32_t tot_rows = nz * ny;
    const uint32_t r0 = (uint32_t)(((uint64_t)tot_rows * ch) / chunks);
    const uint32_t r1 = (uint32_t)(((uint64_t)tot_rows * (ch + 1u)) / chunks);
    const float *tx = lv->tx, *ty = lv->ty, *tz = lv->tz, *dg = lv->diag;
    const float *rhs = c->r;
    float *z = c->z;
    const uint32_t col = c->color;
    for (uint32_t gr = r0; gr < r1; gr++) {
        const uint32_t k = gr / ny;
        const uint32_t j = gr - k * ny;
        const size_t row = (size_t)gr * nx;
        const uint32_t i_start = (k + j + col) & 1u;
        const int has_ym = (j > 0u), has_yp = (j + 1u < ny);
        const int has_zm = (k > 0u), has_zp = (k + 1u < nz);
        for (uint32_t i = i_start; i < nx; i += 2u) {
            const size_t idx = row + i;
            const float d = dg[idx];
            if (d <= 0.0f) continue;
            float s = rhs[idx];
            if (i > 0u) s += tx[idx - 1u] * z[idx - 1u];
            if (i + 1u < nx) s += tx[idx] * z[idx + 1u];
            if (has_ym) s += ty[idx - nx] * z[idx - nx];
            if (has_yp) s += ty[idx] * z[idx + nx];
            if (has_zm) s += tz[idx - sxy] * z[idx - sxy];
            if (has_zp) s += tz[idx] * z[idx + sxy];
            z[idx] = s / d;
        }
    }
}

static void mg_rbgs_color(const mg_level *lv, const float *r, float *z,
                          uint32_t color, uint32_t threads)
{
    mg_rbgs_ctx ctx = {lv, r, z, color};
    const uint32_t tot_rows = lv->nz * lv->ny;
    const uint32_t ch =
        (threads > 1u && lv->n >= 8192u) ? pick_chunks(threads, tot_rows) : 1u;
    if (ch <= 1u) {
        mg_rbgs_worker(&ctx, 0u, 1u);
    } else {
        bm_pool_run(mg_rbgs_worker, &ctx, threads, ch);
    }
}

static void mg_restrict(const mg_level *f, const mg_level *c, const float *fr,
                        float *cr)
{
    const uint32_t fnx = f->nx, fny = f->ny, fnz = f->nz;
    const size_t fsxy = (size_t)fnx * fny;
    const uint32_t cnx = c->nx, cny = c->ny, cnz = c->nz;
    const size_t csxy = (size_t)cnx * cny;
    for (uint32_t ck = 0u; ck < cnz; ck++) {
        const uint32_t fk0 = ck * 2u;
        const uint32_t fk1 = (fk0 + 1u < fnz) ? (fk0 + 1u) : fk0;
        for (uint32_t cj = 0u; cj < cny; cj++) {
            const uint32_t fj0 = cj * 2u;
            const uint32_t fj1 = (fj0 + 1u < fny) ? (fj0 + 1u) : fj0;
            for (uint32_t ci = 0u; ci < cnx; ci++) {
                const uint32_t fi0 = ci * 2u;
                const int has_x1 = (fi0 + 1u < fnx);
                float sum = 0.0f;
                for (uint32_t fk = fk0; fk <= fk1; fk++) {
                    for (uint32_t fj = fj0; fj <= fj1; fj++) {
                        const size_t frow = (size_t)fk * fsxy + (size_t)fj * fnx;
                        sum += fr[frow + fi0];
                        if (has_x1) sum += fr[frow + fi0 + 1u];
                    }
                }
                cr[(size_t)ck * csxy + (size_t)cj * cnx + ci] = sum;
            }
        }
    }
}

static void mg_prolong_add(const mg_level *c, const mg_level *f,
                           const float *cz, float *fz)
{
    const uint32_t fnx = f->nx, fny = f->ny, fnz = f->nz;
    const size_t fsxy = (size_t)fnx * fny;
    const uint32_t cnx = c->nx, cny = c->ny;
    const size_t csxy = (size_t)cnx * cny;
    for (uint32_t fk = 0u; fk < fnz; fk++) {
        const uint32_t ck = fk >> 1u;
        for (uint32_t fj = 0u; fj < fny; fj++) {
            const uint32_t cj = fj >> 1u;
            const size_t frow = (size_t)fk * fsxy + (size_t)fj * fnx;
            const size_t crow = (size_t)ck * csxy + (size_t)cj * cnx;
            for (uint32_t fi = 0u; fi < fnx; fi++) {
                fz[frow + fi] += cz[crow + (fi >> 1u)];
            }
        }
    }
}

// Symmetric V-cycle preconditioner M^{-1} r -> z.
static void mg_vcycle(mg_hier *h, uint32_t l, const float *r, float *z,
                      uint32_t threads)
{
    mg_level *lv = &h->lv[l];
    memset(z, 0, lv->n * sizeof(float));
    if (l + 1u == h->n_levels) {
        for (int s = 0; s < 10; s++) {
            mg_rbgs_color(lv, r, z, 0u, 1u);
            mg_rbgs_color(lv, r, z, 1u, 1u);
        }
        for (int s = 0; s < 10; s++) {
            mg_rbgs_color(lv, r, z, 1u, 1u);
            mg_rbgs_color(lv, r, z, 0u, 1u);
        }
        return;
    }
    // Pre-smooth (Red then Black, 2 sweeps)
    for (int s = 0; s < 2; s++) {
        mg_rbgs_color(lv, r, z, 0u, threads);
        mg_rbgs_color(lv, r, z, 1u, threads);
    }
    // Residual & exact Galerkin restriction
    mg_apply_a(lv, z, lv->res, r, threads);
    mg_level *c = &h->lv[l + 1u];
    mg_restrict(lv, c, lv->res, c->r);
    mg_vcycle(h, l + 1u, c->r, c->z, threads);
    mg_prolong_add(c, lv, c->z, z);
    // Post-smooth (Black then Red, 2 sweeps — exact adjoint)
    for (int s = 0; s < 2; s++) {
        mg_rbgs_color(lv, r, z, 1u, threads);
        mg_rbgs_color(lv, r, z, 0u, threads);
    }
}

static double vec_dot_neon(const float *a, const float *b, size_t n)
{
    double acc = 0.0;
    size_t i = 0u;
    for (; i + 4u <= n; i += 4u) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        float64x2_t p0 = vmulq_f64(vcvt_f64_f32(vget_low_f32(va)),
                                   vcvt_f64_f32(vget_low_f32(vb)));
        float64x2_t p1 = vmulq_f64(vcvt_f64_f32(vget_high_f32(va)),
                                   vcvt_f64_f32(vget_high_f32(vb)));
        float64x2_t s = vaddq_f64(p0, p1);
        acc += vgetq_lane_f64(s, 0) + vgetq_lane_f64(s, 1);
    }
    for (; i < n; i++) acc += (double)a[i] * (double)b[i];
    return acc;
}

static void vec_axpy_neon(float *y, float a, const float *x, size_t n)
{
    size_t i = 0u;
    const float32x4_t va = vdupq_n_f32(a);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vy = vld1q_f32(y + i);
        float32x4_t vx = vld1q_f32(x + i);
        vst1q_f32(y + i, vaddq_f32(vy, vmulq_f32(va, vx)));
    }
    for (; i < n; i++) y[i] += a * x[i];
}

static void vec_xpay_neon(float *d, const float *z, float beta, size_t n)
{
    size_t i = 0u;
    const float32x4_t vb = vdupq_n_f32(beta);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vd = vld1q_f32(d + i);
        float32x4_t vz = vld1q_f32(z + i);
        vst1q_f32(d + i, vaddq_f32(vz, vmulq_f32(vb, vd)));
    }
    for (; i < n; i++) d[i] = z[i] + beta * d[i];
}

// Solves A x = b using MG-PCG with RHS infinity-norm scaling (warm-startable
// if warm_start != 0). Returns iterations used and relative residual.
static bm_status mg_pcg_solve(mg_hier *h, const float *b, float *x,
                              int warm_start, uint32_t max_iters, float tol,
                              uint32_t threads, uint32_t *iters_out,
                              double *rel_res_out)
{
    const size_t n = h->lv[0].n;
    double b_max = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double v = fabs((double)b[i]);
        if (v > b_max) b_max = v;
    }
    if (b_max == 0.0) {
        memset(x, 0, n * sizeof(float));
        if (iters_out != NULL) *iters_out = 0u;
        if (rel_res_out != NULL) *rel_res_out = 0.0;
        return BM_OK;
    }
    float *r = (float *)malloc(n * sizeof(float) * 4u);
    if (r == NULL) return BM_ERR_MEMORY;
    float *z = r + n;
    float *d = z + n;
    float *q = d + n;

    const float b_sc = (float)b_max;
    double b_ssq = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const float bh = b[i] / b_sc;
        r[i] = bh;
        b_ssq += (double)bh * (double)bh;
    }
    const double b_norm = sqrt(b_ssq);

    if (warm_start) {
        for (size_t i = 0u; i < n; i++) x[i] = x[i] / b_sc;
        mg_apply_a(&h->lv[0], x, q, NULL, threads);
        for (size_t i = 0u; i < n; i++) r[i] -= q[i];
    } else {
        memset(x, 0, n * sizeof(float));
    }

    double r_norm = sqrt(vec_dot_neon(r, r, n));
    uint32_t it = 0u;
    if (r_norm > (double)tol * b_norm) {
        mg_vcycle(h, 0u, r, z, threads);
        memcpy(d, z, n * sizeof(float));
        double rz = vec_dot_neon(r, z, n);
        for (; it < max_iters; it++) {
            mg_apply_a(&h->lv[0], d, q, NULL, threads);
            const double dq = vec_dot_neon(d, q, n);
            if (!isfinite(dq) || dq <= 0.0) break;
            const float alpha = (float)(rz / dq);
            if (!isfinite(alpha)) break;
            vec_axpy_neon(x, alpha, d, n);
            vec_axpy_neon(r, -alpha, q, n);
            r_norm = sqrt(vec_dot_neon(r, r, n));
            if (r_norm <= (double)tol * b_norm) {
                it++;
                break;
            }
            mg_vcycle(h, 0u, r, z, threads);
            const double rz_new = vec_dot_neon(r, z, n);
            if (!isfinite(rz_new) || rz_new <= 0.0 || rz <= 0.0) {
                it++;
                break;
            }
            const float beta = (float)(rz_new / rz);
            if (!isfinite(beta)) {
                it++;
                break;
            }
            vec_xpay_neon(d, z, beta, n);
            rz = rz_new;
        }
    }

    bm_status st = BM_OK;
    for (size_t i = 0u; i < n; i++) {
        const float v = x[i] * b_sc;
        if (!isfinite(v)) st = BM_ERR_RANGE;
        x[i] = v;
    }
    free(r);
    if (iters_out != NULL) *iters_out = it;
    if (rel_res_out != NULL) {
        *rel_res_out = b_norm > 0.0 ? (r_norm / b_norm) : 0.0;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 1: 3D Heterogeneous Permeability TPFA Darcy Elliptic Solver
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_porous_validate_darcy3d_range(
    const bm_porous_darcy3d_desc *d, const float *perm, const float *rhs,
    const float *well_idx, const float *well_bhp, uint32_t b_lo, uint32_t b_hi)
{
    const size_t ncell = (size_t)d->nx * d->ny * d->nz;
    const size_t off = (size_t)b_lo * ncell;
    const size_t cnt = (size_t)(b_hi - b_lo) * ncell;
    if (!check_finite_f32(perm + off, cnt) ||
        !check_finite_f32(rhs + off, cnt) ||
        (well_idx != NULL && !check_finite_f32(well_idx + off, cnt)) ||
        (well_bhp != NULL && !check_finite_f32(well_bhp + off, cnt))) {
        return BM_ERR_NONFINITE;
    }
    bm_status st = check_pos_f32(perm + off, cnt, 1);
    if (st != BM_OK) return st;
    if (well_idx != NULL) {
        st = check_pos_f32(well_idx + off, cnt, 0);
        if (st != BM_OK) return st;
        if (d->bc == BM_POROUS_DARCY_NEUMANN_WELLS) {
            for (uint32_t b = b_lo; b < b_hi; b++) {
                int has_pos = 0;
                const float *wb = well_idx + (size_t)b * ncell;
                for (size_t i = 0u; i < ncell; i++) {
                    if (wb[i] > 0.0f) {
                        has_pos = 1;
                        break;
                    }
                }
                if (!has_pos) return BM_ERR_RANGE;
            }
        }
    }
    return BM_OK;
}

HIDDEN void bm_porous_darcy3d_host_diag(
    const bm_porous_darcy3d_desc *d, const float *perm, const float *rhs,
    const float *well_idx, const float *well_bhp, const float *p_out,
    uint32_t b_lo, uint32_t b_hi, double *max_div_out, double *keff_out)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t sxy = (size_t)nx * ny;
    const size_t ncell = sxy * nz;
    const int dir_x = (d->bc == BM_POROUS_DARCY_DIRICHLET_X ||
                       d->bc == BM_POROUS_DARCY_DIRICHLET_ALL);
    const int dir_yz = (d->bc == BM_POROUS_DARCY_DIRICHLET_ALL);
    const double dp = (double)d->p_left - (double)d->p_right;

    double max_div = 0.0;
    double sum_keff = 0.0;
    for (uint32_t b = b_lo; b < b_hi; b++) {
        const float *pb = perm + (size_t)b * ncell;
        const float *rb = rhs + (size_t)b * ncell;
        const float *wib = well_idx ? (well_idx + (size_t)b * ncell) : NULL;
        const float *wbb = well_bhp ? (well_bhp + (size_t)b * ncell) : NULL;
        const float *sol = p_out + (size_t)b * ncell;
        double sum_ux_right = 0.0;
        for (uint32_t k = 0u; k < nz; k++) {
            for (uint32_t j = 0u; j < ny; j++) {
                const size_t crow = (size_t)k * sxy + (size_t)j * nx;
                for (uint32_t i = 0u; i < nx; i++) {
                    const size_t idx = crow + i;
                    const double ux_l =
                        (i == 0u)
                            ? (dir_x ? (-2.0 * ((double)pb[idx] / d->mu) *
                                        ((double)sol[idx] - d->p_left) / d->dx)
                                     : 0.0)
                            : (-((double)harm_k_f32(pb[idx - 1u], pb[idx]) /
                                 d->mu) *
                               ((double)sol[idx] - sol[idx - 1u]) / d->dx);
                    const double ux_r =
                        (i + 1u == nx)
                            ? (dir_x ? (-2.0 * ((double)pb[idx] / d->mu) *
                                        ((double)d->p_right - sol[idx]) / d->dx)
                                     : 0.0)
                            : (-((double)harm_k_f32(pb[idx], pb[idx + 1u]) /
                                 d->mu) *
                               ((double)sol[idx + 1u] - sol[idx]) / d->dx);
                    if (i + 1u == nx) sum_ux_right += ux_r;
                    const double uy_l =
                        (j == 0u)
                            ? (dir_yz ? (-2.0 * ((double)pb[idx] / d->mu) *
                                         ((double)sol[idx] - d->p_left) / d->dy)
                                      : 0.0)
                            : (-((double)harm_k_f32(pb[idx - nx], pb[idx]) /
                                 d->mu) *
                               ((double)sol[idx] - sol[idx - nx]) / d->dy);
                    const double uy_r =
                        (j + 1u == ny)
                            ? (dir_yz ? (-2.0 * ((double)pb[idx] / d->mu) *
                                         ((double)d->p_left - sol[idx]) / d->dy)
                                      : 0.0)
                            : (-((double)harm_k_f32(pb[idx], pb[idx + nx]) /
                                 d->mu) *
                               ((double)sol[idx + nx] - sol[idx]) / d->dy);
                    const double uz_l =
                        (k == 0u)
                            ? ((dir_yz && nz > 1u)
                                   ? (-2.0 * ((double)pb[idx] / d->mu) *
                                      ((double)sol[idx] - d->p_left) / d->dz)
                                   : 0.0)
                            : (-((double)harm_k_f32(pb[idx - sxy], pb[idx]) /
                                 d->mu) *
                               ((double)sol[idx] - sol[idx - sxy]) / d->dz);
                    const double uz_r =
                        (k + 1u == nz)
                            ? ((dir_yz && nz > 1u)
                                   ? (-2.0 * ((double)pb[idx] / d->mu) *
                                      ((double)d->p_left - sol[idx]) / d->dz)
                                   : 0.0)
                            : (-((double)harm_k_f32(pb[idx], pb[idx + sxy]) /
                                 d->mu) *
                               ((double)sol[idx + sxy] - sol[idx]) / d->dz);
                    const double div_u = (ux_r - ux_l) / d->dx +
                                         (uy_r - uy_l) / d->dy +
                                         (uz_r - uz_l) / d->dz;
                    double q_eff = (double)rb[idx];
                    if (wib != NULL) {
                        q_eff -= (double)wib[idx] *
                                 ((double)sol[idx] - wbb[idx]);
                    }
                    const double err = fabs(div_u - q_eff);
                    if (err > max_div) max_div = err;
                }
            }
        }
        if (d->bc == BM_POROUS_DARCY_DIRICHLET_X && fabs(dp) > 1e-30) {
            const double mean_ux = sum_ux_right / ((double)ny * (double)nz);
            sum_keff += mean_ux * (double)d->mu * ((double)nx * d->dx) / dp;
        }
    }
    if (max_div_out != NULL) *max_div_out = max_div;
    if (keff_out != NULL) {
        *keff_out = (b_hi > b_lo) ? (sum_keff / (double)(b_hi - b_lo)) : 0.0;
    }
}

static bm_status darcy3d_solve_one(const bm_porous_darcy3d_desc *d,
                                   const float *perm, const float *rhs,
                                   const float *well_idx, const float *well_bhp,
                                   float *p_out, float *ux_out, float *uy_out,
                                   float *uz_out, uint32_t threads,
                                   mg_hier *hier, float *b_buf,
                                   uint32_t *iters_out, double *rel_res_out,
                                   double *max_div_out, double *keff_out)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t n = (size_t)nx * ny * nz;
    const size_t sxy = (size_t)nx * ny;

    float k_max = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        if (perm[i] > k_max) k_max = perm[i];
    }
    if (k_max <= 0.0f || !isfinite(k_max)) return BM_ERR_RANGE;

    const float h_max =
        fmaxf(d->dx, fmaxf(d->dy, d->dz));
    const float rx = h_max / d->dx, ry = h_max / d->dy, rz = h_max / d->dz;
    const float ax = rx * rx, ay = ry * ry, az = rz * rz;
    const float sa = sqrtf(d->mu) / sqrtf(k_max);

    mg_level *f = &hier->lv[0];
    const int dir_x = (d->bc == BM_POROUS_DARCY_DIRICHLET_X ||
                       d->bc == BM_POROUS_DARCY_DIRICHLET_ALL);
    const int dir_yz = (d->bc == BM_POROUS_DARCY_DIRICHLET_ALL);

    for (uint32_t k = 0u; k < nz; k++) {
        for (uint32_t j = 0u; j < ny; j++) {
            const size_t row = (size_t)k * sxy + (size_t)j * nx;
            for (uint32_t i = 0u; i < nx; i++) {
                const size_t idx = row + i;
                const float kh = perm[idx] / k_max;
                f->tx[idx] = (i + 1u < nx)
                                 ? harm_k_f32(kh, perm[idx + 1u] / k_max) * ax
                                 : 0.0f;
                f->ty[idx] = (j + 1u < ny)
                                 ? harm_k_f32(kh, perm[idx + nx] / k_max) * ay
                                 : 0.0f;
                f->tz[idx] = (k + 1u < nz)
                                 ? harm_k_f32(kh, perm[idx + sxy] / k_max) * az
                                 : 0.0f;
                float dbc = 0.0f;
                float bi = (((rhs[idx] * h_max) * sa) * sa) * h_max;
                if (well_idx != NULL) {
                    const float wn =
                        (((well_idx[idx] * h_max) * sa) * sa) * h_max;
                    dbc += wn;
                    bi += wn * well_bhp[idx];
                }
                if (dir_x) {
                    if (i == 0u) {
                        const float tl = 2.0f * kh * ax;
                        dbc += tl;
                        bi += tl * d->p_left;
                    }
                    if (i + 1u == nx) {
                        const float tr = 2.0f * kh * ax;
                        dbc += tr;
                        bi += tr * d->p_right;
                    }
                }
                if (dir_yz) {
                    if (j == 0u) {
                        const float t = 2.0f * kh * ay;
                        dbc += t;
                        bi += t * d->p_left;
                    }
                    if (j + 1u == ny) {
                        const float t = 2.0f * kh * ay;
                        dbc += t;
                        bi += t * d->p_left;
                    }
                    if (k == 0u && nz > 1u) {
                        const float t = 2.0f * kh * az;
                        dbc += t;
                        bi += t * d->p_left;
                    }
                    if (k + 1u == nz && nz > 1u) {
                        const float t = 2.0f * kh * az;
                        dbc += t;
                        bi += t * d->p_left;
                    }
                }
                if (!isfinite(f->tx[idx]) || !isfinite(f->ty[idx]) ||
                    !isfinite(f->tz[idx]) || !isfinite(dbc) || !isfinite(bi)) {
                    return BM_ERR_RANGE;
                }
                f->dbc[idx] = dbc;
                b_buf[idx] = bi;
            }
        }
    }

    mg_coarsen_all(hier);
    bm_status st = mg_pcg_solve(hier, b_buf, p_out, 0, d->max_iters, d->tol,
                                threads, iters_out, rel_res_out);
    if (st != BM_OK) return st;

    // Conservative face Darcy fluxes: u = -(K_harm / mu) * dp / h
    if (ux_out != NULL) {
        const size_t xrow_s = (size_t)(nx + 1u);
        for (uint32_t k = 0u; k < nz; k++) {
            for (uint32_t j = 0u; j < ny; j++) {
                const size_t crow = (size_t)k * sxy + (size_t)j * nx;
                const size_t frow = ((size_t)k * ny + j) * xrow_s;
                const float v0 =
                    dir_x ? (-2.0f * (perm[crow] / d->mu) *
                             (p_out[crow] - d->p_left) / d->dx)
                          : 0.0f;
                if (!isfinite(v0)) return BM_ERR_RANGE;
                ux_out[frow] = v0;
                for (uint32_t i = 1u; i < nx; i++) {
                    const float kh =
                        harm_k_f32(perm[crow + i - 1u], perm[crow + i]);
                    const float vi =
                        -(kh / d->mu) * (p_out[crow + i] - p_out[crow + i - 1u]) /
                        d->dx;
                    if (!isfinite(vi)) return BM_ERR_RANGE;
                    ux_out[frow + i] = vi;
                }
                const float vn =
                    dir_x ? (-2.0f * (perm[crow + nx - 1u] / d->mu) *
                             (d->p_right - p_out[crow + nx - 1u]) / d->dx)
                          : 0.0f;
                if (!isfinite(vn)) return BM_ERR_RANGE;
                ux_out[frow + nx] = vn;
            }
        }
    }
    if (uy_out != NULL) {
        const size_t yplane = (size_t)(ny + 1u) * nx;
        for (uint32_t k = 0u; k < nz; k++) {
            for (uint32_t j = 0u; j <= ny; j++) {
                const size_t frow = (size_t)k * yplane + (size_t)j * nx;
                if (j == 0u) {
                    const size_t c0 = (size_t)k * sxy;
                    for (uint32_t i = 0u; i < nx; i++) {
                        const float v =
                            dir_yz ? (-2.0f * (perm[c0 + i] / d->mu) *
                                      (p_out[c0 + i] - d->p_left) / d->dy)
                                   : 0.0f;
                        if (!isfinite(v)) return BM_ERR_RANGE;
                        uy_out[frow + i] = v;
                    }
                } else if (j == ny) {
                    const size_t c1 = (size_t)k * sxy + (size_t)(ny - 1u) * nx;
                    for (uint32_t i = 0u; i < nx; i++) {
                        const float v =
                            dir_yz ? (-2.0f * (perm[c1 + i] / d->mu) *
                                      (d->p_left - p_out[c1 + i]) / d->dy)
                                   : 0.0f;
                        if (!isfinite(v)) return BM_ERR_RANGE;
                        uy_out[frow + i] = v;
                    }
                } else {
                    const size_t cm = (size_t)k * sxy + (size_t)(j - 1u) * nx;
                    const size_t cp = (size_t)k * sxy + (size_t)j * nx;
                    for (uint32_t i = 0u; i < nx; i++) {
                        const float kh = harm_k_f32(perm[cm + i], perm[cp + i]);
                        const float v =
                            -(kh / d->mu) * (p_out[cp + i] - p_out[cm + i]) /
                            d->dy;
                        if (!isfinite(v)) return BM_ERR_RANGE;
                        uy_out[frow + i] = v;
                    }
                }
            }
        }
    }
    if (uz_out != NULL) {
        for (uint32_t k = 0u; k <= nz; k++) {
            const size_t fplane = (size_t)k * sxy;
            if (k == 0u) {
                for (size_t q = 0u; q < sxy; q++) {
                    const float v =
                        (dir_yz && nz > 1u)
                            ? (-2.0f * (perm[q] / d->mu) *
                               (p_out[q] - d->p_left) / d->dz)
                            : 0.0f;
                    if (!isfinite(v)) return BM_ERR_RANGE;
                    uz_out[fplane + q] = v;
                }
            } else if (k == nz) {
                const size_t c1 = (size_t)(nz - 1u) * sxy;
                for (size_t q = 0u; q < sxy; q++) {
                    const float v =
                        (dir_yz && nz > 1u)
                            ? (-2.0f * (perm[c1 + q] / d->mu) *
                               (d->p_left - p_out[c1 + q]) / d->dz)
                            : 0.0f;
                    if (!isfinite(v)) return BM_ERR_RANGE;
                    uz_out[fplane + q] = v;
                }
            } else {
                const size_t cm = (size_t)(k - 1u) * sxy;
                const size_t cp = (size_t)k * sxy;
                for (size_t q = 0u; q < sxy; q++) {
                    const float kh = harm_k_f32(perm[cm + q], perm[cp + q]);
                    const float v =
                        -(kh / d->mu) * (p_out[cp + q] - p_out[cm + q]) / d->dz;
                    if (!isfinite(v)) return BM_ERR_RANGE;
                    uz_out[fplane + q] = v;
                }
            }
        }
    }

    if (max_div_out != NULL || keff_out != NULL) {
        bm_porous_darcy3d_host_diag(d, perm, rhs, well_idx, well_bhp, p_out, 0u,
                                    1u, max_div_out, keff_out);
    }
    return BM_OK;
}

HIDDEN bm_status bm_porous_cpu_darcy3d_range(
    const bm_porous_darcy3d_desc *d, const float *perm, const float *rhs,
    const float *well_idx, const float *well_bhp, float *p_out, float *ux_out,
    float *uy_out, float *uz_out, uint32_t b_lo, uint32_t b_hi,
    uint32_t threads, bm_porous_info *info_opt)
{
    bm_status st = bm_porous_validate_darcy3d_range(d, perm, rhs, well_idx,
                                                    well_bhp, b_lo, b_hi);
    if (st != BM_OK) return st;

    const size_t ncell = (size_t)d->nx * d->ny * d->nz;
    const size_t nfx = (size_t)d->nz * d->ny * (d->nx + 1u);
    const size_t nfy = (size_t)d->nz * (d->ny + 1u) * d->nx;
    const size_t nfz = (size_t)(d->nz + 1u) * d->ny * d->nx;

    mg_hier hier;
    st = mg_hier_alloc(&hier, d->nx, d->ny, d->nz);
    if (st != BM_OK) return st;
    float *b_buf = (float *)malloc(ncell * sizeof(float));
    if (b_buf == NULL) {
        mg_hier_free(&hier);
        return BM_ERR_MEMORY;
    }

    double max_rel = 0.0, max_div = 0.0, sum_keff = 0.0;
    uint32_t max_it = 0u;
    for (uint32_t b = b_lo; b < b_hi; b++) {
        uint32_t it = 0u;
        double rel = 0.0, div_e = 0.0, keff = 0.0;
        st = darcy3d_solve_one(
            d, perm + (size_t)b * ncell, rhs + (size_t)b * ncell,
            well_idx ? (well_idx + (size_t)b * ncell) : NULL,
            well_bhp ? (well_bhp + (size_t)b * ncell) : NULL,
            p_out + (size_t)b * ncell,
            ux_out ? (ux_out + (size_t)b * nfx) : NULL,
            uy_out ? (uy_out + (size_t)b * nfy) : NULL,
            uz_out ? (uz_out + (size_t)b * nfz) : NULL, threads, &hier, b_buf,
            &it, info_opt ? &rel : NULL, info_opt ? &div_e : NULL,
            info_opt ? &keff : NULL);
        if (st != BM_OK) break;
        if (it > max_it) max_it = it;
        if (rel > max_rel) max_rel = rel;
        if (div_e > max_div) max_div = div_e;
        sum_keff += keff;
    }
    free(b_buf);
    mg_hier_free(&hier);
    if (st != BM_OK) return st;

    if (info_opt != NULL) {
        info_opt->iters_used = max_it;
        info_opt->rel_residual = max_rel;
        info_opt->max_div_err = max_div;
        info_opt->eff_perm_x =
            (b_hi > b_lo) ? (sum_keff / (double)(b_hi - b_lo)) : 0.0;
    }
    return BM_OK;
}

bm_status bm_cpu_porous_darcy3d_f32(
    const bm_porous_darcy3d_desc *desc, const float *perm, const float *rhs,
    const float *well_idx, const float *well_bhp, float *p_out, float *ux_out,
    float *uy_out, float *uz_out, const bm_porous_params *params,
    bm_porous_info *info)
{
    bm_status st = bm_porous_params_check(params);
    if (st != BM_OK) return st;
    st = bm_porous_darcy3d_desc_check(desc);
    if (st != BM_OK) return st;
    if (perm == NULL || rhs == NULL || p_out == NULL) return BM_ERR_ARG;
    if ((well_idx == NULL) != (well_bhp == NULL)) return BM_ERR_ARG;
    if (desc->bc == BM_POROUS_DARCY_NEUMANN_WELLS && well_idx == NULL) {
        return BM_ERR_ARG;
    }

    const size_t nb = (size_t)desc->batch * desc->nx * desc->ny * desc->nz * 4u;
    const size_t nfx =
        (size_t)desc->batch * desc->nz * desc->ny * (desc->nx + 1u) * 4u;
    const size_t nfy =
        (size_t)desc->batch * desc->nz * (desc->ny + 1u) * desc->nx * 4u;
    const size_t nfz =
        (size_t)desc->batch * (desc->nz + 1u) * desc->ny * desc->nx * 4u;
    const ptr_span outs[4] = {{p_out, nb},
                              {ux_out, ux_out ? nfx : 0u},
                              {uy_out, uy_out ? nfy : 0u},
                              {uz_out, uz_out ? nfz : 0u}};
    const ptr_span ins[4] = {{perm, nb},
                             {rhs, nb},
                             {well_idx, well_idx ? nb : 0u},
                             {well_bhp, well_bhp ? nb : 0u}};
    if (check_ptr_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    const uint32_t threads = resolve_threads(params, (uint64_t)nb * 4ull);
    bm_porous_info loc;
    memset(&loc, 0, sizeof loc);
    st = bm_porous_cpu_darcy3d_range(desc, perm, rhs, well_idx, well_bhp, p_out,
                                     ux_out, uy_out, uz_out, 0u, desc->batch,
                                     threads, info ? &loc : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->batch;
        info->iters_used = loc.iters_used;
        info->rel_residual = loc.rel_residual;
        info->max_div_err = loc.max_div_err;
        info->eff_perm_x = loc.eff_perm_x;
        vec_rms_peak(p_out, nb / 4u, &info->output_rms, &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Two-Phase Immiscible Oil-Water IMPES & Buckley-Leverett Simulator
// ---------------------------------------------------------------------------

static inline void corey_mob_f32(const bm_porous_impes_desc *d, float sw,
                                 float *lw_o, float *lo_o, float *lt_o,
                                 float *fw_o, float *pc_o)
{
    const float span = 1.0f - d->swr - d->sor;
    float se = (sw - d->swr) / span;
    if (se < 0.0f) se = 0.0f;
    if (se > 1.0f) se = 1.0f;
    const float om = 1.0f - se;
    const float krw = d->krw_max * fast_pow_pos_f32(se, d->nw);
    const float kro = d->kro_max * fast_pow_pos_f32(om, d->no);
    const float lw = krw / d->mu_w;
    const float lo = kro / d->mu_o;
    const float lt = lw + lo;
    *lw_o = lw;
    *lo_o = lo;
    *lt_o = lt;
    *fw_o = lt > 0.0f ? (lw / lt) : 0.0f;
    *pc_o = d->pc_entry > 0.0f
                ? (d->pc_entry * fast_pow_pos_f32(om, d->nc))
                : 0.0f;
}

HIDDEN bm_status bm_porous_validate_impes(const bm_porous_impes_desc *d,
                                          const float *perm, const float *phi,
                                          const float *sw_in,
                                          const float *q_rate)
{
    const size_t n = (size_t)d->nx * d->ny * d->nz;
    if (!check_finite_f32(perm, n) || !check_finite_f32(phi, n) ||
        !check_finite_f32(sw_in, n) ||
        (q_rate != NULL && !check_finite_f32(q_rate, n))) {
        return BM_ERR_NONFINITE;
    }
    const float sw_hi = 1.0f - d->sor;
    for (size_t i = 0u; i < n; i++) {
        if (perm[i] <= 0.0f || phi[i] <= 0.0f || phi[i] > 1.0f ||
            sw_in[i] < d->swr - 1e-6f || sw_in[i] > sw_hi + 1e-6f) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_cpu_porous_impes_f32(const bm_porous_impes_desc *desc,
                                  const float *perm, const float *phi,
                                  const float *sw_in, const float *q_rate,
                                  float *p_out, float *sw_out,
                                  const bm_porous_params *params,
                                  bm_porous_info *info)
{
    bm_status st = bm_porous_params_check(params);
    if (st != BM_OK) return st;
    st = bm_porous_impes_desc_check(desc);
    if (st != BM_OK) return st;
    if (perm == NULL || phi == NULL || sw_in == NULL || p_out == NULL ||
        sw_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t nx = desc->nx, ny = desc->ny, nz = desc->nz;
    const size_t n = (size_t)nx * ny * nz;
    const size_t sxy = (size_t)nx * ny;
    const size_t nb = n * sizeof(float);
    const ptr_span outs[2] = {{p_out, nb}, {sw_out, nb}};
    const ptr_span ins[4] = {{perm, nb},
                             {phi, nb},
                             {sw_in, nb},
                             {q_rate, q_rate ? nb : 0u}};
    if (check_ptr_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;

    st = bm_porous_validate_impes(desc, perm, phi, sw_in, q_rate);
    if (st != BM_OK) return st;

    const uint32_t threads = resolve_threads(params, (uint64_t)nb * 8ull);
    mg_hier hier;
    st = mg_hier_alloc(&hier, nx, ny, nz);
    if (st != BM_OK) return st;

    // Scratch: keff, lw, lo, lt, fw, pc, b_rhs, sw_tmp, utx, uty, utz
    float *sc = (float *)malloc(n * sizeof(float) * 11u);
    if (sc == NULL) {
        mg_hier_free(&hier);
        return BM_ERR_MEMORY;
    }
    float *keff = sc;
    float *lw_a = keff + n;
    float *lo_a = lw_a + n;
    float *lt_a = lo_a + n;
    float *fw_a = lt_a + n;
    float *pc_a = fw_a + n;
    float *b_rhs = pc_a + n;
    float *sw_tmp = b_rhs + n;
    float *utx = sw_tmp + n;
    float *uty = utx + n;
    float *utz = uty + n;

    memcpy(sw_out, sw_in, nb);
    for (size_t i = 0u; i < n; i++) p_out[i] = desc->p_out;

    const double cell_vol = (double)desc->dx * desc->dy * desc->dz;
    double wvol_init = 0.0;
    for (size_t i = 0u; i < n; i++) {
        wvol_init += (double)phi[i] * cell_vol * (double)sw_in[i];
    }

    const float h_max = fmaxf(desc->dx, fmaxf(desc->dy, desc->dz));
    const float rx = h_max / desc->dx, ry = h_max / desc->dy,
                rz = h_max / desc->dz;
    const float ax = rx * rx, ay = ry * ry, az = rz * rz;
    const float dt_sub = desc->dt / (float)desc->n_substeps;
    const float sw_lo = desc->swr, sw_hi = 1.0f - desc->sor;
    const int is_flux_x = (desc->bc == BM_POROUS_IMPES_FLUX_X);
    double net_water_flux = 0.0;
    double last_rel = 0.0;
    uint32_t tot_p_iters = 0u;

    for (uint32_t step = 0u; step < desc->n_steps; step++) {
        float k_max = 0.0f;
        for (size_t i = 0u; i < n; i++) {
            corey_mob_f32(desc, sw_out[i], &lw_a[i], &lo_a[i], &lt_a[i],
                          &fw_a[i], &pc_a[i]);
            const float ke = perm[i] * lt_a[i];
            if (!isfinite(ke) || ke <= 0.0f) {
                st = BM_ERR_RANGE;
                goto impes_done;
            }
            keff[i] = ke;
            if (ke > k_max) k_max = ke;
        }

        const float sa = 1.0f / sqrtf(k_max);
        mg_level *f = &hier.lv[0];
        for (uint32_t k = 0u; k < nz; k++) {
            for (uint32_t j = 0u; j < ny; j++) {
                const size_t row = (size_t)k * sxy + (size_t)j * nx;
                for (uint32_t i = 0u; i < nx; i++) {
                    const size_t idx = row + i;
                    const float kh = keff[idx] / k_max;
                    f->tx[idx] =
                        (i + 1u < nx)
                            ? harm_k_f32(kh, keff[idx + 1u] / k_max) * ax
                            : 0.0f;
                    f->ty[idx] =
                        (j + 1u < ny)
                            ? harm_k_f32(kh, keff[idx + nx] / k_max) * ay
                            : 0.0f;
                    f->tz[idx] =
                        (k + 1u < nz)
                            ? harm_k_f32(kh, keff[idx + sxy] / k_max) * az
                            : 0.0f;

                    float q_i = q_rate != NULL ? q_rate[idx] : 0.0f;
                    if (is_flux_x && i == 0u) q_i += desc->u_inj / desc->dx;

                    // Capillary pressure RHS: -div(K * lw * grad(pc))
                    float cap_div = 0.0f;
                    if (desc->pc_entry > 0.0f) {
                        if (i + 1u < nx) {
                            const float khx =
                                harm_k_f32(perm[idx], perm[idx + 1u]);
                            const float lwx =
                                0.5f * (lw_a[idx] + lw_a[idx + 1u]);
                            cap_div += ((khx * lwx * (pc_a[idx + 1u] - pc_a[idx])) /
                                        desc->dx) /
                                       desc->dx;
                        }
                        if (i > 0u) {
                            const float khx =
                                harm_k_f32(perm[idx - 1u], perm[idx]);
                            const float lwx =
                                0.5f * (lw_a[idx - 1u] + lw_a[idx]);
                            cap_div -= ((khx * lwx * (pc_a[idx] - pc_a[idx - 1u])) /
                                        desc->dx) /
                                       desc->dx;
                        }
                        if (j + 1u < ny) {
                            const float khy =
                                harm_k_f32(perm[idx], perm[idx + nx]);
                            const float lwy =
                                0.5f * (lw_a[idx] + lw_a[idx + nx]);
                            cap_div += ((khy * lwy * (pc_a[idx + nx] - pc_a[idx])) /
                                        desc->dy) /
                                       desc->dy;
                        }
                        if (j > 0u) {
                            const float khy =
                                harm_k_f32(perm[idx - nx], perm[idx]);
                            const float lwy =
                                0.5f * (lw_a[idx - nx] + lw_a[idx]);
                            cap_div -= ((khy * lwy * (pc_a[idx] - pc_a[idx - nx])) /
                                        desc->dy) /
                                       desc->dy;
                        }
                        if (k + 1u < nz) {
                            const float khz =
                                harm_k_f32(perm[idx], perm[idx + sxy]);
                            const float lwz =
                                0.5f * (lw_a[idx] + lw_a[idx + sxy]);
                            cap_div +=
                                ((khz * lwz * (pc_a[idx + sxy] - pc_a[idx])) /
                                 desc->dz) /
                                desc->dz;
                        }
                        if (k > 0u) {
                            const float khz =
                                harm_k_f32(perm[idx - sxy], perm[idx]);
                            const float lwz =
                                0.5f * (lw_a[idx - sxy] + lw_a[idx]);
                            cap_div -=
                                ((khz * lwz * (pc_a[idx] - pc_a[idx - sxy])) /
                                 desc->dz) /
                                desc->dz;
                        }
                    }

                    float dbc = 0.0f;
                    float bi =
                        ((((q_i - cap_div) * h_max) * sa) * sa) * h_max;
                    if (i + 1u == nx) {
                        const float tr = 2.0f * kh * ax;
                        dbc += tr;
                        bi += tr * desc->p_out;
                    }
                    if (!isfinite(f->tx[idx]) || !isfinite(f->ty[idx]) ||
                        !isfinite(f->tz[idx]) || !isfinite(dbc) ||
                        !isfinite(bi)) {
                        st = BM_ERR_RANGE;
                        goto impes_done;
                    }
                    f->dbc[idx] = dbc;
                    b_rhs[idx] = bi;
                }
            }
        }

        mg_coarsen_all(&hier);
        uint32_t it = 0u;
        st = mg_pcg_solve(&hier, b_rhs, p_out, step > 0u ? 1 : 0, desc->p_iters,
                          desc->p_tol, threads, &it, &last_rel);
        if (st != BM_OK) goto impes_done;
        tot_p_iters += it;

        // Compute conservative total Darcy velocities on interior + right faces.
        for (uint32_t k = 0u; k < nz; k++) {
            for (uint32_t j = 0u; j < ny; j++) {
                const size_t row = (size_t)k * sxy + (size_t)j * nx;
                for (uint32_t i = 0u; i < nx; i++) {
                    const size_t idx = row + i;
                    if (i + 1u < nx) {
                        const float kh = harm_k_f32(keff[idx], keff[idx + 1u]);
                        float ut = -kh * (p_out[idx + 1u] - p_out[idx]) / desc->dx;
                        if (desc->pc_entry > 0.0f) {
                            const float kp = harm_k_f32(perm[idx], perm[idx + 1u]);
                            const float lw = 0.5f * (lw_a[idx] + lw_a[idx + 1u]);
                            ut += kp * lw * (pc_a[idx + 1u] - pc_a[idx]) / desc->dx;
                        }
                        utx[idx] = ut;
                    } else {
                        utx[idx] =
                            -2.0f * keff[idx] * (desc->p_out - p_out[idx]) /
                            desc->dx;
                    }
                    if (j + 1u < ny) {
                        const float kh = harm_k_f32(keff[idx], keff[idx + nx]);
                        float ut = -kh * (p_out[idx + nx] - p_out[idx]) / desc->dy;
                        if (desc->pc_entry > 0.0f) {
                            const float kp = harm_k_f32(perm[idx], perm[idx + nx]);
                            const float lw = 0.5f * (lw_a[idx] + lw_a[idx + nx]);
                            ut += kp * lw * (pc_a[idx + nx] - pc_a[idx]) / desc->dy;
                        }
                        uty[idx] = ut;
                    } else {
                        uty[idx] = 0.0f;
                    }
                    if (k + 1u < nz) {
                        const float kh = harm_k_f32(keff[idx], keff[idx + sxy]);
                        float ut =
                            -kh * (p_out[idx + sxy] - p_out[idx]) / desc->dz;
                        if (desc->pc_entry > 0.0f) {
                            const float kp =
                                harm_k_f32(perm[idx], perm[idx + sxy]);
                            const float lw =
                                0.5f * (lw_a[idx] + lw_a[idx + sxy]);
                            ut +=
                                kp * lw * (pc_a[idx + sxy] - pc_a[idx]) / desc->dz;
                        }
                        utz[idx] = ut;
                    } else {
                        utz[idx] = 0.0f;
                    }
                }
            }
        }

        // Substepped strictly conservative upstream-weighted saturation update.
        for (uint32_t sub = 0u; sub < desc->n_substeps; sub++) {
            if (sub > 0u) {
                for (size_t i = 0u; i < n; i++) {
                    corey_mob_f32(desc, sw_out[i], &lw_a[i], &lo_a[i], &lt_a[i],
                                  &fw_a[i], &pc_a[i]);
                }
            }
            for (uint32_t k = 0u; k < nz; k++) {
                for (uint32_t j = 0u; j < ny; j++) {
                    const size_t row = (size_t)k * sxy + (size_t)j * nx;
                    for (uint32_t i = 0u; i < nx; i++) {
                        const size_t idx = row + i;
                        float fx_l = 0.0f;
                        if (i == 0u) {
                            fx_l = is_flux_x ? desc->u_inj : 0.0f;
                        } else {
                            const float ut = utx[idx - 1u];
                            fx_l = ut * (ut >= 0.0f ? fw_a[idx - 1u] : fw_a[idx]);
                            if (desc->pc_entry > 0.0f) {
                                const float kp =
                                    harm_k_f32(perm[idx - 1u], perm[idx]);
                                const float mob_c =
                                    0.5f * (lw_a[idx - 1u] * lo_a[idx - 1u] /
                                                lt_a[idx - 1u] +
                                            lw_a[idx] * lo_a[idx] / lt_a[idx]);
                                fx_l += kp * mob_c *
                                        (pc_a[idx] - pc_a[idx - 1u]) / desc->dx;
                            }
                        }
                        float fx_r = 0.0f;
                        if (i + 1u == nx) {
                            const float ut = utx[idx];
                            fx_r = ut * (ut >= 0.0f ? fw_a[idx] : 0.0f);
                        } else {
                            const float ut = utx[idx];
                            fx_r = ut * (ut >= 0.0f ? fw_a[idx] : fw_a[idx + 1u]);
                            if (desc->pc_entry > 0.0f) {
                                const float kp =
                                    harm_k_f32(perm[idx], perm[idx + 1u]);
                                const float mob_c =
                                    0.5f * (lw_a[idx] * lo_a[idx] / lt_a[idx] +
                                            lw_a[idx + 1u] * lo_a[idx + 1u] /
                                                lt_a[idx + 1u]);
                                fx_r += kp * mob_c *
                                        (pc_a[idx + 1u] - pc_a[idx]) / desc->dx;
                            }
                        }
                        float fy_l = 0.0f, fy_r = 0.0f;
                        if (j > 0u) {
                            const float ut = uty[idx - nx];
                            fy_l = ut * (ut >= 0.0f ? fw_a[idx - nx] : fw_a[idx]);
                            if (desc->pc_entry > 0.0f) {
                                const float kp =
                                    harm_k_f32(perm[idx - nx], perm[idx]);
                                const float mob_c =
                                    0.5f * (lw_a[idx - nx] * lo_a[idx - nx] /
                                                lt_a[idx - nx] +
                                            lw_a[idx] * lo_a[idx] / lt_a[idx]);
                                fy_l += kp * mob_c *
                                        (pc_a[idx] - pc_a[idx - nx]) / desc->dy;
                            }
                        }
                        if (j + 1u < ny) {
                            const float ut = uty[idx];
                            fy_r = ut * (ut >= 0.0f ? fw_a[idx] : fw_a[idx + nx]);
                            if (desc->pc_entry > 0.0f) {
                                const float kp =
                                    harm_k_f32(perm[idx], perm[idx + nx]);
                                const float mob_c =
                                    0.5f * (lw_a[idx] * lo_a[idx] / lt_a[idx] +
                                            lw_a[idx + nx] * lo_a[idx + nx] /
                                                lt_a[idx + nx]);
                                fy_r += kp * mob_c *
                                        (pc_a[idx + nx] - pc_a[idx]) / desc->dy;
                            }
                        }
                        float fz_l = 0.0f, fz_r = 0.0f;
                        if (k > 0u) {
                            const float ut = utz[idx - sxy];
                            fz_l =
                                ut * (ut >= 0.0f ? fw_a[idx - sxy] : fw_a[idx]);
                            if (desc->pc_entry > 0.0f) {
                                const float kp =
                                    harm_k_f32(perm[idx - sxy], perm[idx]);
                                const float mob_c =
                                    0.5f * (lw_a[idx - sxy] * lo_a[idx - sxy] /
                                                lt_a[idx - sxy] +
                                            lw_a[idx] * lo_a[idx] / lt_a[idx]);
                                fz_l += kp * mob_c *
                                        (pc_a[idx] - pc_a[idx - sxy]) / desc->dz;
                            }
                        }
                        if (k + 1u < nz) {
                            const float ut = utz[idx];
                            fz_r =
                                ut * (ut >= 0.0f ? fw_a[idx] : fw_a[idx + sxy]);
                            if (desc->pc_entry > 0.0f) {
                                const float kp =
                                    harm_k_f32(perm[idx], perm[idx + sxy]);
                                const float mob_c =
                                    0.5f * (lw_a[idx] * lo_a[idx] / lt_a[idx] +
                                            lw_a[idx + sxy] * lo_a[idx + sxy] /
                                                lt_a[idx + sxy]);
                                fz_r += kp * mob_c *
                                        (pc_a[idx + sxy] - pc_a[idx]) / desc->dz;
                            }
                        }
                        float qw = 0.0f;
                        if (q_rate != NULL) {
                            const float qi = q_rate[idx];
                            qw = qi >= 0.0f ? qi : (qi * fw_a[idx]);
                        }
                        if (i == 0u && is_flux_x) {
                            net_water_flux +=
                                (double)dt_sub * (double)fx_l * desc->dy * desc->dz;
                        }
                        if (i + 1u == nx) {
                            net_water_flux -=
                                (double)dt_sub * (double)fx_r * desc->dy * desc->dz;
                        }
                        if (q_rate != NULL) {
                            net_water_flux += (double)dt_sub * (double)qw * cell_vol;
                        }
                        const float div_fw = (fx_r - fx_l) / desc->dx +
                                             (fy_r - fy_l) / desc->dy +
                                             (fz_r - fz_l) / desc->dz;
                        float swn =
                            sw_out[idx] - (dt_sub / phi[idx]) * (div_fw - qw);
                        if (!isfinite(swn)) {
                            st = BM_ERR_NONFINITE;
                            goto impes_done;
                        }
                        if (swn < sw_lo) swn = sw_lo;
                        if (swn > sw_hi) swn = sw_hi;
                        sw_tmp[idx] = swn;
                    }
                }
            }
            memcpy(sw_out, sw_tmp, nb);
        }
    }

impes_done:
    free(sc);
    mg_hier_free(&hier);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint64_t)n * desc->n_steps;
        info->iters_used = tot_p_iters;
        info->rel_residual = last_rel;
        info->water_vol_init = wvol_init;
        info->water_vol_net_flux = net_water_flux;
        double wvf = 0.0, mn = DBL_MAX, mx = -DBL_MAX;
        for (size_t i = 0u; i < n; i++) {
            const double v = (double)sw_out[i];
            wvf += (double)phi[i] * cell_vol * v;
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        info->water_vol_final = wvf;
        info->min_sw = mn;
        info->max_sw = mx;
        vec_rms_peak(sw_out, n, &info->output_rms, &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Coupled Biot Poroelastic Consolidation (Fixed-Stress MG-PCG)
// ---------------------------------------------------------------------------

typedef struct biot_el_lv {
    uint32_t nx, ny, nz, dim;
    float dx, dy, dz;
    float vol_scale;
    size_t n;
    float *r;   // [dim * n]
    float *z;   // [dim * n]
    float *res; // [dim * n]
    float *tmp; // [dim * n]
} biot_el_lv;

typedef struct biot_el_hier {
    uint32_t n_levels;
    float lam, mu, h_mod, eig_hi, eig_lo;
    biot_el_lv lv[POROUS_MG_MAX_LEVELS];
    float *raw;
} biot_el_hier;

static void biot_el_free(biot_el_hier *eh)
{
    free(eh->raw);
    memset(eh, 0, sizeof *eh);
}

static bm_status biot_el_alloc(biot_el_hier *eh, const bm_porous_biot_desc *d)
{
    memset(eh, 0, sizeof *eh);
    const uint32_t dim = d->nz > 1u ? 3u : 2u;
    eh->lam = d->lame_lambda;
    eh->mu = d->lame_mu;
    eh->h_mod = d->lame_lambda + 2.0f * d->lame_mu;
    // Exact upper bound on lambda_max(D^{-1} A) for MAC staggered elasticity.
    eh->eig_hi =
        2.05f * ((float)dim * d->lame_lambda + 2.0f * d->lame_mu) / eh->h_mod;
    if (eh->eig_hi < 2.05f) eh->eig_hi = 2.05f;
    eh->eig_lo = 0.20f * eh->eig_hi;

    uint32_t cx = d->nx, cy = d->ny, cz = d->nz;
    float cdx = d->dx, cdy = d->dy, cdz = d->dz;
    uint32_t l = 0u;
    size_t tot = 0u;
    for (;;) {
        const size_t n = (size_t)cx * cy * cz;
        eh->lv[l].nx = cx;
        eh->lv[l].ny = cy;
        eh->lv[l].nz = cz;
        eh->lv[l].dim = dim;
        eh->lv[l].dx = cdx;
        eh->lv[l].dy = cdy;
        eh->lv[l].dz = cdz;
        eh->lv[l].n = n;
        eh->lv[l].vol_scale =
            (cdx / d->dx) * (cdy / d->dy) * (cdz / d->dz);
        size_t need = 0u;
        if (mul_ovf_sz(n, (size_t)dim * 4u, &need) || tot > SIZE_MAX - need) {
            return BM_ERR_MEMORY;
        }
        tot += need;
        l++;
        const int can_x = (cx >= 4u);
        const int can_y = (cy >= 4u);
        const int can_z = (dim == 3u && cz >= 4u);
        if (l >= POROUS_MG_MAX_LEVELS || n <= 256u ||
            (!can_x && !can_y && !can_z)) {
            break;
        }
        if (can_x) {
            const uint32_t nx2 = (cx + 1u) >> 1u;
            cdx *= (float)cx / (float)nx2;
            cx = nx2;
        }
        if (can_y) {
            const uint32_t ny2 = (cy + 1u) >> 1u;
            cdy *= (float)cy / (float)ny2;
            cy = ny2;
        }
        if (can_z) {
            const uint32_t nz2 = (cz + 1u) >> 1u;
            cdz *= (float)cz / (float)nz2;
            cz = nz2;
        }
    }
    eh->n_levels = l;
    size_t bytes = 0u;
    if (mul_ovf_sz(tot, sizeof(float), &bytes) ||
        bytes > POROUS_MAX_RAM_BYTES / 2ull) {
        return BM_ERR_MEMORY;
    }
    eh->raw = (float *)malloc(bytes > 0u ? bytes : 64u);
    if (eh->raw == NULL) return BM_ERR_MEMORY;
    float *cur = eh->raw;
    for (uint32_t k = 0u; k < l; k++) {
        const size_t dn = eh->lv[k].n * dim;
        eh->lv[k].r = cur; cur += dn;
        eh->lv[k].z = cur; cur += dn;
        eh->lv[k].res = cur; cur += dn;
        eh->lv[k].tmp = cur; cur += dn;
    }
    return BM_OK;
}

typedef struct biot_au_ctx {
    const biot_el_hier *eh;
    const biot_el_lv *lv;
    const float *u;
    float *y;
    const float *r_minus;
} biot_au_ctx;

// Computes y = A_u * u (or r_minus - A_u * u) on MAC staggered 2D/3D grid.
static void biot_au_worker(void *vctx, uint32_t ch, uint32_t chunks)
{
    const biot_au_ctx *c = (const biot_au_ctx *)vctx;
    const biot_el_hier *eh = c->eh;
    const biot_el_lv *lv = c->lv;
    const uint32_t nx = lv->nx, ny = lv->ny, nz = lv->nz, dim = lv->dim;
    const size_t n = lv->n, sxy = (size_t)nx * ny;
    const float lam = eh->lam, mu = eh->mu, hm = eh->h_mod;
    const float idx_x = 1.0f / lv->dx, idx_y = 1.0f / lv->dy,
                idx_z = 1.0f / lv->dz;
    const float vs = lv->vol_scale;
    const float *ux = c->u;
    const float *uy = ux + n;
    const float *uz = dim == 3u ? (uy + n) : NULL;
    float *yx = c->y;
    float *yy = yx + n;
    float *yz = dim == 3u ? (yy + n) : NULL;
    const float *rx = c->r_minus;
    const float *ry = rx ? (rx + n) : NULL;
    const float *rz = (rx && dim == 3u) ? (ry + n) : NULL;

    const uint32_t tot_rows = nz * ny;
    const uint32_t r0 = (uint32_t)(((uint64_t)tot_rows * ch) / chunks);
    const uint32_t r1 = (uint32_t)(((uint64_t)tot_rows * (ch + 1u)) / chunks);

    for (uint32_t gr = r0; gr < r1; gr++) {
        const uint32_t k = gr / ny;
        const uint32_t j = gr - k * ny;
        const size_t row = (size_t)gr * nx;
        for (uint32_t i = 0u; i < nx; i++) {
            const size_t id = row + i;
            // Helper macro for cell normal stresses at (ci, cj, ck)
#define CELL_DIV_EX(ci, cj, ck)                                                \
    ((((ci) + 1u < nx ? ux[(size_t)(ck) * sxy + (size_t)(cj) * nx + (ci)]      \
                      : 0.0f) -                                                \
      ((ci) > 0u ? ux[(size_t)(ck) * sxy + (size_t)(cj) * nx + ((ci) - 1u)]    \
                 : 0.0f)) *                                                    \
     idx_x)
#define CELL_DIV_EY(ci, cj, ck)                                                \
    ((((dim == 2u || (cj) + 1u < ny)                                           \
           ? uy[(size_t)(ck) * sxy + (size_t)(cj) * nx + (ci)]                 \
           : 0.0f) -                                                           \
      ((cj) > 0u ? uy[(size_t)(ck) * sxy + (size_t)((cj) - 1u) * nx + (ci)]    \
                 : 0.0f)) *                                                    \
     idx_y)
#define CELL_DIV_EZ(ci, cj, ck)                                                \
    (dim == 3u                                                                 \
         ? ((uz[(size_t)(ck) * sxy + (size_t)(cj) * nx + (ci)] -               \
             ((ck) > 0u ? uz[(size_t)((ck) - 1u) * sxy + (size_t)(cj) * nx +   \
                             (ci)]                                             \
                        : 0.0f)) *                                             \
            idx_z)                                                             \
         : 0.0f)

            const float ex0 = CELL_DIV_EX(i, j, k);
            const float ey0 = CELL_DIV_EY(i, j, k);
            const float ez0 = CELL_DIV_EZ(i, j, k);
            const float sxx0 = hm * ex0 + lam * (ey0 + ez0);
            const float syy0 = hm * ey0 + lam * (ex0 + ez0);
            const float szz0 = dim == 3u ? (hm * ez0 + lam * (ex0 + ey0)) : 0.0f;

            // X-component (fixed roller ux = 0 at i == nx - 1)
            if (i + 1u < nx) {
                const float ex1 = CELL_DIV_EX(i + 1u, j, k);
                const float ey1 = CELL_DIV_EY(i + 1u, j, k);
                const float ez1 = CELL_DIV_EZ(i + 1u, j, k);
                const float sxx1 = hm * ex1 + lam * (ey1 + ez1);
                float ax = (sxx0 - sxx1) * idx_x;
                // Shear tau_xy at (i, j) and (i, j-1)
                if (j + 1u < ny) {
                    const float t_p =
                        mu * ((ux[id + nx] - ux[id]) * idx_y +
                              (uy[id + 1u] - uy[id]) * idx_x);
                    ax -= t_p * idx_y;
                }
                if (j > 0u) {
                    const float t_m =
                        mu * ((ux[id] - ux[id - nx]) * idx_y +
                              (uy[id - nx + 1u] - uy[id - nx]) * idx_x);
                    ax += t_m * idx_y;
                }
                if (dim == 3u) {
                    if (k + 1u < nz) {
                        const float t_p =
                            mu * ((ux[id + sxy] - ux[id]) * idx_z +
                                  (uz[id + 1u] - uz[id]) * idx_x);
                        ax -= t_p * idx_z;
                    }
                    if (k > 0u) {
                        const float t_m =
                            mu * ((ux[id] - ux[id - sxy]) * idx_z +
                                  (uz[id - sxy + 1u] - uz[id - sxy]) * idx_x);
                        ax += t_m * idx_z;
                    }
                }
                ax *= vs;
                yx[id] = rx ? (rx[id] - ax) : ax;
            } else {
                yx[id] = 0.0f;
            }

            // Y-component (free loaded top in 2D; fixed roller at j == ny - 1 in 3D)
            if (dim == 2u || j + 1u < ny) {
                float syy1 = 0.0f;
                if (j + 1u < ny) {
                    const float ex1 = CELL_DIV_EX(i, j + 1u, k);
                    const float ey1 = CELL_DIV_EY(i, j + 1u, k);
                    const float ez1 = CELL_DIV_EZ(i, j + 1u, k);
                    syy1 = hm * ey1 + lam * (ex1 + ez1);
                }
                float ay = (syy0 - syy1) * idx_y;
                // Shear tau_xy at (i, j) and (i-1, j) (only for interior j < ny - 1)
                if (j + 1u < ny) {
                    if (i + 1u < nx) {
                        const float t_p =
                            mu * ((ux[id + nx] - ux[id]) * idx_y +
                                  (uy[id + 1u] - uy[id]) * idx_x);
                        ay -= t_p * idx_x;
                    }
                    if (i > 0u) {
                        const float t_m =
                            mu * ((ux[id + nx - 1u] - ux[id - 1u]) * idx_y +
                                  (uy[id] - uy[id - 1u]) * idx_x);
                        ay += t_m * idx_x;
                    }
                }
                if (dim == 3u) {
                    if (k + 1u < nz) {
                        const float t_p =
                            mu * ((uy[id + sxy] - uy[id]) * idx_z +
                                  (uz[id + nx] - uz[id]) * idx_y);
                        ay -= t_p * idx_z;
                    }
                    if (k > 0u) {
                        const float t_m =
                            mu * ((uy[id] - uy[id - sxy]) * idx_z +
                                  (uz[id - sxy + nx] - uz[id - sxy]) * idx_y);
                        ay += t_m * idx_z;
                    }
                }
                ay *= vs;
                yy[id] = ry ? (ry[id] - ay) : ay;
            } else {
                yy[id] = 0.0f;
            }

            // Z-component in 3D (free loaded top at k == nz - 1)
            if (dim == 3u) {
                float szz1 = 0.0f;
                if (k + 1u < nz) {
                    const float ex1 = CELL_DIV_EX(i, j, k + 1u);
                    const float ey1 = CELL_DIV_EY(i, j, k + 1u);
                    const float ez1 = CELL_DIV_EZ(i, j, k + 1u);
                    szz1 = hm * ez1 + lam * (ex1 + ey1);
                }
                float az = (szz0 - szz1) * idx_z;
                if (k + 1u < nz) {
                    if (i + 1u < nx) {
                        const float t_p =
                            mu * ((ux[id + sxy] - ux[id]) * idx_z +
                                  (uz[id + 1u] - uz[id]) * idx_x);
                        az -= t_p * idx_x;
                    }
                    if (i > 0u) {
                        const float t_m =
                            mu * ((ux[id + sxy - 1u] - ux[id - 1u]) * idx_z +
                                  (uz[id] - uz[id - 1u]) * idx_x);
                        az += t_m * idx_x;
                    }
                    if (j + 1u < ny) {
                        const float t_p =
                            mu * ((uy[id + sxy] - uy[id]) * idx_z +
                                  (uz[id + nx] - uz[id]) * idx_y);
                        az -= t_p * idx_y;
                    }
                    if (j > 0u) {
                        const float t_m =
                            mu * ((uy[id + sxy - nx] - uy[id - nx]) * idx_z +
                                  (uz[id] - uz[id - nx]) * idx_y);
                        az += t_m * idx_y;
                    }
                }
                az *= vs;
                yz[id] = rz ? (rz[id] - az) : az;
            }
#undef CELL_DIV_EX
#undef CELL_DIV_EY
#undef CELL_DIV_EZ
        }
    }
}

static void biot_apply_au(const biot_el_hier *eh, const biot_el_lv *lv,
                          const float *u, float *y, const float *r_minus,
                          uint32_t threads)
{
    biot_au_ctx ctx = {eh, lv, u, y, r_minus};
    const uint32_t tot_rows = lv->nz * lv->ny;
    const uint32_t ch =
        (threads > 1u && lv->n >= 8192u) ? pick_chunks(threads, tot_rows) : 1u;
    if (ch <= 1u) {
        biot_au_worker(&ctx, 0u, 1u);
    } else {
        bm_pool_run(biot_au_worker, &ctx, threads, ch);
    }
}

static void biot_apply_inv_diag(const biot_el_hier *eh, const biot_el_lv *lv,
                                const float *in, float *out, float scale)
{
    const uint32_t nx = lv->nx, ny = lv->ny, nz = lv->nz, dim = lv->dim;
    const size_t n = lv->n, sxy = (size_t)nx * ny;
    const float hm = eh->h_mod, mu = eh->mu, vs = lv->vol_scale;
    const float ixx = 1.0f / (lv->dx * lv->dx);
    const float iyy = 1.0f / (lv->dy * lv->dy);
    const float izz = 1.0f / (lv->dz * lv->dz);

    const float *ix = in, *iy = in + n, *iz = dim == 3u ? (iy + n) : NULL;
    float *ox = out, *oy = out + n, *oz = dim == 3u ? (oy + n) : NULL;

    for (uint32_t k = 0u; k < nz; k++) {
        for (uint32_t j = 0u; j < ny; j++) {
            const size_t row = (size_t)k * sxy + (size_t)j * nx;
            for (uint32_t i = 0u; i < nx; i++) {
                const size_t id = row + i;
                if (i + 1u < nx) {
                    float d = 2.0f * hm * ixx +
                              mu * iyy * ((j > 0u ? 1.0f : 0.0f) +
                                          (j + 1u < ny ? 1.0f : 0.0f));
                    if (dim == 3u) {
                        d += mu * izz * ((k > 0u ? 1.0f : 0.0f) +
                                         (k + 1u < nz ? 1.0f : 0.0f));
                    }
                    ox[id] = (scale * ix[id]) / (d * vs);
                } else {
                    ox[id] = 0.0f;
                }
                if (dim == 2u || j + 1u < ny) {
                    float d = hm * iyy * (1.0f + (j + 1u < ny ? 1.0f : 0.0f));
                    if (j + 1u < ny) {
                        d += mu * ixx * ((i > 0u ? 1.0f : 0.0f) +
                                         (i + 1u < nx ? 1.0f : 0.0f));
                    }
                    if (dim == 3u) {
                        d += mu * izz * ((k > 0u ? 1.0f : 0.0f) +
                                         (k + 1u < nz ? 1.0f : 0.0f));
                    }
                    oy[id] = (scale * iy[id]) / (d * vs);
                } else {
                    oy[id] = 0.0f;
                }
                if (dim == 3u) {
                    float d = hm * izz * (1.0f + (k + 1u < nz ? 1.0f : 0.0f));
                    if (k + 1u < nz) {
                        d += mu * ixx * ((i > 0u ? 1.0f : 0.0f) +
                                         (i + 1u < nx ? 1.0f : 0.0f));
                        d += mu * iyy * ((j > 0u ? 1.0f : 0.0f) +
                                         (j + 1u < ny ? 1.0f : 0.0f));
                    }
                    oz[id] = (scale * iz[id]) / (d * vs);
                }
            }
        }
    }
}

// Symmetric degree-k Chebyshev polynomial smoother on D^{-1} A_u.
// Strictly symmetric positive definite for any degree and Poisson ratio.
static void biot_cheb_smooth(const biot_el_hier *eh, biot_el_lv *lv,
                             const float *r, float *z, int deg, int zero_init,
                             uint32_t threads)
{
    const size_t dn = lv->n * lv->dim;
    const float c_mid = 0.5f * (eh->eig_hi + eh->eig_lo);
    const float c_rad = 0.5f * (eh->eig_hi - eh->eig_lo);
    for (int s = 0; s < deg; s++) {
        const float th =
            (float)POROUS_PI * ((float)s + 0.5f) / (float)deg;
        const float root = c_mid + c_rad * cosf(th);
        const float w = 1.0f / root;
        if (zero_init && s == 0) {
            biot_apply_inv_diag(eh, lv, r, z, w);
        } else {
            biot_apply_au(eh, lv, z, lv->res, r, threads);
            biot_apply_inv_diag(eh, lv, lv->res, lv->tmp, w);
            vec_axpy_neon(z, 1.0f, lv->tmp, dn);
        }
    }
}

// Exact linear normal + constant tangential prolongation P and exact transpose
// restriction R = P^T for MAC staggered displacement vectors.
static void biot_prolong_add(const biot_el_lv *c, const biot_el_lv *f,
                             const float *cz, float *fz)
{
    const uint32_t fnx = f->nx, fny = f->ny, fnz = f->nz, dim = f->dim;
    const uint32_t cnx = c->nx, cny = c->ny, cnz = c->nz;
    const size_t fsxy = (size_t)fnx * fny, csxy = (size_t)cnx * cny;
    const int cx_h = (fnx != cnx), cy_h = (fny != cny), cz_h = (fnz != cnz);

    for (uint32_t comp = 0u; comp < dim; comp++) {
        const float *cs = cz + (size_t)comp * c->n;
        float *fd = fz + (size_t)comp * f->n;
        for (uint32_t fk = 0u; fk < fnz; fk++) {
            const uint32_t ck0 = cz_h ? (fk >> 1u) : fk;
            for (uint32_t fj = 0u; fj < fny; fj++) {
                const uint32_t cj0 = cy_h ? (fj >> 1u) : fj;
                for (uint32_t fi = 0u; fi < fnx; fi++) {
                    const uint32_t ci0 = cx_h ? (fi >> 1u) : fi;
                    const size_t fid = (size_t)fk * fsxy + (size_t)fj * fnx + fi;
                    float val = 0.0f;
                    if (comp == 0u) {
                        if (fi + 1u == fnx) continue;
                        if (!cx_h || (fi & 1u) != 0u) {
                            val = cs[(size_t)ck0 * csxy + (size_t)cj0 * cnx + ci0];
                        } else {
                            val = 0.5f * cs[(size_t)ck0 * csxy +
                                            (size_t)cj0 * cnx + ci0];
                            if (ci0 > 0u) {
                                val += 0.5f * cs[(size_t)ck0 * csxy +
                                                 (size_t)cj0 * cnx + (ci0 - 1u)];
                            }
                        }
                    } else if (comp == 1u) {
                        if (dim == 3u && fj + 1u == fny) continue;
                        if (!cy_h || (fj & 1u) != 0u ||
                            (dim == 2u && fj + 1u == fny)) {
                            val = cs[(size_t)ck0 * csxy + (size_t)cj0 * cnx + ci0];
                        } else {
                            val = 0.5f * cs[(size_t)ck0 * csxy +
                                            (size_t)cj0 * cnx + ci0];
                            if (cj0 > 0u) {
                                val += 0.5f * cs[(size_t)ck0 * csxy +
                                                 (size_t)(cj0 - 1u) * cnx + ci0];
                            }
                        }
                    } else {
                        if (!cz_h || (fk & 1u) != 0u || fk + 1u == fnz) {
                            val = cs[(size_t)ck0 * csxy + (size_t)cj0 * cnx + ci0];
                        } else {
                            val = 0.5f * cs[(size_t)ck0 * csxy +
                                            (size_t)cj0 * cnx + ci0];
                            if (ck0 > 0u) {
                                val += 0.5f * cs[(size_t)(ck0 - 1u) * csxy +
                                                 (size_t)cj0 * cnx + ci0];
                            }
                        }
                    }
                    fd[fid] += val;
                }
            }
        }
    }
}

static void biot_restrict(const biot_el_lv *f, const biot_el_lv *c,
                          const float *fr, float *cr)
{
    const uint32_t fnx = f->nx, fny = f->ny, fnz = f->nz, dim = f->dim;
    const uint32_t cnx = c->nx, cny = c->ny, cnz = c->nz;
    const size_t fsxy = (size_t)fnx * fny, csxy = (size_t)cnx * cny;
    const int cx_h = (fnx != cnx), cy_h = (fny != cny), cz_h = (fnz != cnz);

    memset(cr, 0, c->n * dim * sizeof(float));
    for (uint32_t comp = 0u; comp < dim; comp++) {
        const float *fs = fr + (size_t)comp * f->n;
        float *cd = cr + (size_t)comp * c->n;
        for (uint32_t fk = 0u; fk < fnz; fk++) {
            const uint32_t ck0 = cz_h ? (fk >> 1u) : fk;
            for (uint32_t fj = 0u; fj < fny; fj++) {
                const uint32_t cj0 = cy_h ? (fj >> 1u) : fj;
                for (uint32_t fi = 0u; fi < fnx; fi++) {
                    const uint32_t ci0 = cx_h ? (fi >> 1u) : fi;
                    const float rv =
                        fs[(size_t)fk * fsxy + (size_t)fj * fnx + fi];
                    if (comp == 0u) {
                        if (fi + 1u == fnx) continue;
                        if (!cx_h || (fi & 1u) != 0u) {
                            cd[(size_t)ck0 * csxy + (size_t)cj0 * cnx + ci0] +=
                                rv;
                        } else {
                            cd[(size_t)ck0 * csxy + (size_t)cj0 * cnx + ci0] +=
                                0.5f * rv;
                            if (ci0 > 0u) {
                                cd[(size_t)ck0 * csxy + (size_t)cj0 * cnx +
                                   (ci0 - 1u)] += 0.5f * rv;
                            }
                        }
                    } else if (comp == 1u) {
                        if (dim == 3u && fj + 1u == fny) continue;
                        if (!cy_h || (fj & 1u) != 0u ||
                            (dim == 2u && fj + 1u == fny)) {
                            cd[(size_t)ck0 * csxy + (size_t)cj0 * cnx + ci0] +=
                                rv;
                        } else {
                            cd[(size_t)ck0 * csxy + (size_t)cj0 * cnx + ci0] +=
                                0.5f * rv;
                            if (cj0 > 0u) {
                                cd[(size_t)ck0 * csxy +
                                   (size_t)(cj0 - 1u) * cnx + ci0] += 0.5f * rv;
                            }
                        }
                    } else {
                        if (!cz_h || (fk & 1u) != 0u || fk + 1u == fnz) {
                            cd[(size_t)ck0 * csxy + (size_t)cj0 * cnx + ci0] +=
                                rv;
                        } else {
                            cd[(size_t)ck0 * csxy + (size_t)cj0 * cnx + ci0] +=
                                0.5f * rv;
                            if (ck0 > 0u) {
                                cd[(size_t)(ck0 - 1u) * csxy +
                                   (size_t)cj0 * cnx + ci0] += 0.5f * rv;
                            }
                        }
                    }
                }
            }
        }
    }
}

static void biot_el_vcycle(biot_el_hier *eh, uint32_t l, const float *r,
                           float *z, uint32_t threads)
{
    biot_el_lv *lv = &eh->lv[l];
    if (l + 1u == eh->n_levels) {
        biot_cheb_smooth(eh, lv, r, z, 8, 1, 1u);
        biot_cheb_smooth(eh, lv, r, z, 8, 0, 1u);
        return;
    }
    biot_cheb_smooth(eh, lv, r, z, 3, 1, threads);
    biot_apply_au(eh, lv, z, lv->res, r, threads);
    biot_el_lv *c = &eh->lv[l + 1u];
    biot_restrict(lv, c, lv->res, c->r);
    biot_el_vcycle(eh, l + 1u, c->r, c->z, threads);
    biot_prolong_add(c, lv, c->z, z);
    biot_cheb_smooth(eh, lv, r, z, 3, 0, threads);
}

static bm_status biot_el_pcg_solve(biot_el_hier *eh, const float *b, float *u,
                                   int warm_start, uint32_t max_iters,
                                   float tol, uint32_t threads, float *cg_buf,
                                   uint32_t *iters_out)
{
    const size_t dn = eh->lv[0].n * eh->lv[0].dim;
    double b_max = 0.0;
    for (size_t i = 0u; i < dn; i++) {
        const double v = fabs((double)b[i]);
        if (v > b_max) b_max = v;
    }
    if (b_max == 0.0) {
        memset(u, 0, dn * sizeof(float));
        if (iters_out) *iters_out = 0u;
        return BM_OK;
    }
    float *r = cg_buf;
    float *z = r + dn;
    float *d = z + dn;
    float *q = d + dn;
    const float b_sc = (float)b_max;
    double b_ssq = 0.0;
    for (size_t i = 0u; i < dn; i++) {
        const float bh = b[i] / b_sc;
        r[i] = bh;
        b_ssq += (double)bh * (double)bh;
    }
    const double b_norm = sqrt(b_ssq);
    if (warm_start) {
        for (size_t i = 0u; i < dn; i++) u[i] = u[i] / b_sc;
        biot_apply_au(eh, &eh->lv[0], u, q, NULL, threads);
        for (size_t i = 0u; i < dn; i++) r[i] -= q[i];
    } else {
        memset(u, 0, dn * sizeof(float));
    }
    double r_norm = sqrt(vec_dot_neon(r, r, dn));
    uint32_t it = 0u;
    if (r_norm > (double)tol * b_norm) {
        biot_el_vcycle(eh, 0u, r, z, threads);
        memcpy(d, z, dn * sizeof(float));
        double rz = vec_dot_neon(r, z, dn);
        for (; it < max_iters; it++) {
            biot_apply_au(eh, &eh->lv[0], d, q, NULL, threads);
            const double dq = vec_dot_neon(d, q, dn);
            if (!isfinite(dq) || dq <= 0.0) break;
            const float alpha = (float)(rz / dq);
            if (!isfinite(alpha)) break;
            vec_axpy_neon(u, alpha, d, dn);
            vec_axpy_neon(r, -alpha, q, dn);
            r_norm = sqrt(vec_dot_neon(r, r, dn));
            if (r_norm <= (double)tol * b_norm) {
                it++;
                break;
            }
            biot_el_vcycle(eh, 0u, r, z, threads);
            const double rz_new = vec_dot_neon(r, z, dn);
            if (!isfinite(rz_new) || rz_new <= 0.0 || rz <= 0.0) {
                it++;
                break;
            }
            const float beta = (float)(rz_new / rz);
            if (!isfinite(beta)) {
                it++;
                break;
            }
            vec_xpay_neon(d, z, beta, dn);
            rz = rz_new;
        }
    }
    bm_status st = BM_OK;
    for (size_t i = 0u; i < dn; i++) {
        const float v = u[i] * b_sc;
        if (!isfinite(v)) st = BM_ERR_RANGE;
        u[i] = v;
    }
    if (iters_out) *iters_out = it;
    return st;
}

static void biot_compute_div_u(const bm_porous_biot_desc *d, const float *u,
                               float *div_out)
{
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const uint32_t dim = nz > 1u ? 3u : 2u;
    const size_t n = (size_t)nx * ny * nz, sxy = (size_t)nx * ny;
    const float *ux = u, *uy = u + n, *uz = dim == 3u ? (uy + n) : NULL;
    const float idx_x = 1.0f / d->dx, idx_y = 1.0f / d->dy,
                idx_z = 1.0f / d->dz;
    for (uint32_t k = 0u; k < nz; k++) {
        for (uint32_t j = 0u; j < ny; j++) {
            const size_t row = (size_t)k * sxy + (size_t)j * nx;
            for (uint32_t i = 0u; i < nx; i++) {
                const size_t id = row + i;
                const float ex =
                    ((i + 1u < nx ? ux[id] : 0.0f) - (i > 0u ? ux[id - 1u] : 0.0f)) *
                    idx_x;
                const float ey =
                    (((dim == 2u || j + 1u < ny) ? uy[id] : 0.0f) -
                     (j > 0u ? uy[id - nx] : 0.0f)) *
                    idx_y;
                const float ez =
                    dim == 3u
                        ? ((uz[id] - (k > 0u ? uz[id - sxy] : 0.0f)) * idx_z)
                        : 0.0f;
                div_out[id] = ex + ey + ez;
            }
        }
    }
}

bm_status bm_cpu_porous_biot_f32(
    const bm_porous_biot_desc *desc, const float *p_in, const float *u_in,
    const float *body_f, const float *fluid_g, float *u_out, float *p_out,
    float *tot_stress_out, float *eff_stress_out,
    const bm_porous_params *params, bm_porous_info *info)
{
    bm_status st = bm_porous_params_check(params);
    if (st != BM_OK) return st;
    st = bm_porous_biot_desc_check(desc);
    if (st != BM_OK) return st;
    if (p_in == NULL || u_out == NULL || p_out == NULL) return BM_ERR_ARG;

    const uint32_t nx = desc->nx, ny = desc->ny, nz = desc->nz;
    const uint32_t dim = nz > 1u ? 3u : 2u;
    const uint32_t n_s = nz > 1u ? 6u : 3u;
    const size_t n = (size_t)nx * ny * nz;
    const size_t sxy = (size_t)nx * ny;
    const size_t nb = n * sizeof(float);
    const size_t ub = n * dim * sizeof(float);
    const size_t sb = n * n_s * sizeof(float);

    const ptr_span outs[4] = {{u_out, ub},
                              {p_out, nb},
                              {tot_stress_out, tot_stress_out ? sb : 0u},
                              {eff_stress_out, eff_stress_out ? sb : 0u}};
    const ptr_span ins[4] = {{p_in, nb},
                             {u_in, u_in ? ub : 0u},
                             {body_f, body_f ? ub : 0u},
                             {fluid_g, fluid_g ? nb : 0u}};
    if (check_ptr_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    if (!check_finite_f32(p_in, n) ||
        (u_in != NULL && !check_finite_f32(u_in, n * dim)) ||
        (body_f != NULL && !check_finite_f32(body_f, n * dim)) ||
        (fluid_g != NULL && !check_finite_f32(fluid_g, n))) {
        return BM_ERR_NONFINITE;
    }

    const uint32_t threads = resolve_threads(params, (uint64_t)ub * 8ull);
    mg_hier p_hier;
    biot_el_hier el_hier;
    st = mg_hier_alloc(&p_hier, nx, ny, nz);
    if (st != BM_OK) return st;
    st = biot_el_alloc(&el_hier, desc);
    if (st != BM_OK) {
        mg_hier_free(&p_hier);
        return st;
    }

    const size_t dn = n * dim;
    float *sc = (float *)malloc((5u * dn + 4u * n) * sizeof(float));
    if (sc == NULL) {
        biot_el_free(&el_hier);
        mg_hier_free(&p_hier);
        return BM_ERR_MEMORY;
    }
    float *bu = sc;
    float *cg_u = bu + dn; // 4 * dn
    float *bp = cg_u + 4u * dn;
    float *p_prev = bp + n;
    float *div_prev = p_prev + n;
    float *div_cur = div_prev + n;

    // Constant SPD pressure matrix: (1/M + alpha^2 / H) I - dt * kappa * lap
    const float h_mod = desc->lame_lambda + 2.0f * desc->lame_mu;
    const float inv_m = 1.0f / desc->biot_m;
    const float beta_fs = (desc->alpha * desc->alpha) / h_mod;
    const float stor_tot = inv_m + beta_fs;
    const float tk_x = ((desc->dt * desc->kappa) / desc->dx) / desc->dx;
    const float tk_y = ((desc->dt * desc->kappa) / desc->dy) / desc->dy;
    const float tk_z = ((desc->dt * desc->kappa) / desc->dz) / desc->dz;
    const int drained_top = (desc->bc == BM_POROUS_BIOT_CONSOLIDATION);

    mg_level *pf = &p_hier.lv[0];
    for (uint32_t k = 0u; k < nz; k++) {
        for (uint32_t j = 0u; j < ny; j++) {
            const size_t row = (size_t)k * sxy + (size_t)j * nx;
            for (uint32_t i = 0u; i < nx; i++) {
                const size_t id = row + i;
                pf->tx[id] = (i + 1u < nx) ? tk_x : 0.0f;
                pf->ty[id] = (j + 1u < ny) ? tk_y : 0.0f;
                pf->tz[id] = (k + 1u < nz) ? tk_z : 0.0f;
                float dbc = stor_tot;
                if (drained_top) {
                    if (dim == 2u && j + 1u == ny) dbc += 2.0f * tk_y;
                    if (dim == 3u && k + 1u == nz) dbc += 2.0f * tk_z;
                }
                pf->dbc[id] = dbc;
            }
        }
    }
    mg_coarsen_all(&p_hier);

    memcpy(p_out, p_in, nb);
    if (u_in != NULL) {
        memcpy(u_out, u_in, ub);
    } else {
        memset(u_out, 0, ub);
    }

    const float idx_x = 1.0f / desc->dx, idx_y = 1.0f / desc->dy,
                idx_z = 1.0f / desc->dz;
    uint32_t tot_iters = 0u;
    double last_p_rel = 0.0;

    for (uint32_t step = 0u; step < desc->n_steps; step++) {
        memcpy(p_prev, p_out, nb);
        biot_compute_div_u(desc, u_out, div_prev);

        for (uint32_t fs = 0u; fs < desc->n_fs_iters; fs++) {
            // 1. Mechanics solve: A_u u = body_f - alpha * grad(p) + top traction
            float *bx = bu;
            float *by = bu + n;
            float *bz = dim == 3u ? (by + n) : NULL;
            for (uint32_t k = 0u; k < nz; k++) {
                for (uint32_t j = 0u; j < ny; j++) {
                    const size_t row = (size_t)k * sxy + (size_t)j * nx;
                    for (uint32_t i = 0u; i < nx; i++) {
                        const size_t id = row + i;
                        if (i + 1u < nx) {
                            const float fx = body_f ? body_f[id] : 0.0f;
                            bx[id] =
                                fx + desc->alpha * (p_out[id] - p_out[id + 1u]) *
                                         idx_x;
                        } else {
                            bx[id] = 0.0f;
                        }
                        if (dim == 2u) {
                            const float fy = body_f ? body_f[n + id] : 0.0f;
                            const float p_up =
                                (j + 1u < ny) ? p_out[id + nx] : 0.0f;
                            const float tr =
                                (j + 1u == ny) ? (-desc->sigma_top * idx_y)
                                               : 0.0f;
                            by[id] =
                                fy + desc->alpha * (p_out[id] - p_up) * idx_y +
                                tr;
                        } else {
                            if (j + 1u < ny) {
                                const float fy = body_f ? body_f[n + id] : 0.0f;
                                by[id] =
                                    fy + desc->alpha *
                                             (p_out[id] - p_out[id + nx]) *
                                             idx_y;
                            } else {
                                by[id] = 0.0f;
                            }
                            const float fz = body_f ? body_f[2u * n + id] : 0.0f;
                            const float p_up =
                                (k + 1u < nz) ? p_out[id + sxy] : 0.0f;
                            const float tr =
                                (k + 1u == nz) ? (-desc->sigma_top * idx_z)
                                               : 0.0f;
                            bz[id] =
                                fz + desc->alpha * (p_out[id] - p_up) * idx_z +
                                tr;
                        }
                    }
                }
            }
            uint32_t iu = 0u;
            st = biot_el_pcg_solve(&el_hier, bu, u_out, (step > 0u || fs > 0u),
                                   desc->lin_iters, desc->tol, threads, cg_u,
                                   &iu);
            if (st != BM_OK) goto biot_done;
            tot_iters += iu;

            // 2. Fixed-stress stabilized fluid solve
            biot_compute_div_u(desc, u_out, div_cur);
            for (uint32_t k = 0u; k < nz; k++) {
                for (uint32_t j = 0u; j < ny; j++) {
                    const size_t row = (size_t)k * sxy + (size_t)j * nx;
                    for (uint32_t i = 0u; i < nx; i++) {
                        const size_t id = row + i;
                        float rhs = inv_m * p_prev[id] + beta_fs * p_out[id] -
                                    desc->alpha * (div_cur[id] - div_prev[id]) +
                                    (fluid_g ? (desc->dt * fluid_g[id]) : 0.0f);
                        if (drained_top) {
                            if (dim == 2u && j + 1u == ny) {
                                rhs += 2.0f * tk_y * desc->p_top;
                            } else if (dim == 3u && k + 1u == nz) {
                                rhs += 2.0f * tk_z * desc->p_top;
                            }
                        }
                        bp[id] = rhs;
                    }
                }
            }
            if (desc->kappa == 0.0f) {
                for (size_t i = 0u; i < n; i++) {
                    const float pv = bp[i] / stor_tot;
                    if (!isfinite(pv)) {
                        st = BM_ERR_RANGE;
                        goto biot_done;
                    }
                    p_out[i] = pv;
                }
                last_p_rel = 0.0;
            } else {
                uint32_t ip = 0u;
                st = mg_pcg_solve(&p_hier, bp, p_out, 1, desc->lin_iters,
                                  desc->tol, threads, &ip, &last_p_rel);
                if (st != BM_OK) goto biot_done;
                tot_iters += ip;
            }
        }
    }

    // Compute optional effective & total Cauchy stresses at cell centers.
    if (tot_stress_out != NULL || eff_stress_out != NULL) {
        const float *ux = u_out, *uy = u_out + n,
                    *uz = dim == 3u ? (uy + n) : NULL;
        const float lam = desc->lame_lambda, mu = desc->lame_mu;
        for (uint32_t k = 0u; k < nz; k++) {
            for (uint32_t j = 0u; j < ny; j++) {
                const size_t row = (size_t)k * sxy + (size_t)j * nx;
                for (uint32_t i = 0u; i < nx; i++) {
                    const size_t id = row + i;
                    const float ex = ((i + 1u < nx ? ux[id] : 0.0f) -
                                      (i > 0u ? ux[id - 1u] : 0.0f)) *
                                     idx_x;
                    const float ey = (((dim == 2u || j + 1u < ny) ? uy[id] : 0.0f) -
                                      (j > 0u ? uy[id - nx] : 0.0f)) *
                                     idx_y;
                    const float ez =
                        dim == 3u
                            ? ((uz[id] - (k > 0u ? uz[id - sxy] : 0.0f)) * idx_z)
                            : 0.0f;
                    const float exx = h_mod * ex + lam * (ey + ez);
                    const float eyy = h_mod * ey + lam * (ex + ez);
                    const float ap = desc->alpha * p_out[id];

                    // Average surrounding corner tau_xy onto cell center
                    float txy = 0.0f;
                    int cnt = 0;
                    for (int dj = -1; dj <= 0; dj++) {
                        const int cj = (int)j + dj;
                        if (cj < 0 || cj + 1 >= (int)ny) continue;
                        for (int di = -1; di <= 0; di++) {
                            const int ci = (int)i + di;
                            if (ci < 0 || ci + 1 >= (int)nx) continue;
                            const size_t cid =
                                (size_t)k * sxy + (size_t)cj * nx + (size_t)ci;
                            txy += mu * ((ux[cid + nx] - ux[cid]) * idx_y +
                                         (uy[cid + 1u] - uy[cid]) * idx_x);
                            cnt++;
                        }
                    }
                    if (cnt > 0) txy /= (float)cnt;

                    if (dim == 2u) {
                        if (!isfinite(exx) || !isfinite(eyy) ||
                            !isfinite(txy) || !isfinite(exx - ap) ||
                            !isfinite(eyy - ap)) {
                            st = BM_ERR_RANGE;
                            goto biot_done;
                        }
                        if (eff_stress_out) {
                            eff_stress_out[0u * n + id] = exx;
                            eff_stress_out[1u * n + id] = eyy;
                            eff_stress_out[2u * n + id] = txy;
                        }
                        if (tot_stress_out) {
                            tot_stress_out[0u * n + id] = exx - ap;
                            tot_stress_out[1u * n + id] = eyy - ap;
                            tot_stress_out[2u * n + id] = txy;
                        }
                    } else {
                        const float ezz = h_mod * ez + lam * (ex + ey);
                        float tyz = 0.0f, txz = 0.0f;
                        int cyz = 0, cxz = 0;
                        for (int dk = -1; dk <= 0; dk++) {
                            const int ck = (int)k + dk;
                            if (ck < 0 || ck + 1 >= (int)nz) continue;
                            for (int dj = -1; dj <= 0; dj++) {
                                const int cj = (int)j + dj;
                                if (cj < 0 || cj + 1 >= (int)ny) continue;
                                const size_t cid = (size_t)ck * sxy +
                                                   (size_t)cj * nx + i;
                                tyz += mu * ((uy[cid + sxy] - uy[cid]) * idx_z +
                                             (uz[cid + nx] - uz[cid]) * idx_y);
                                cyz++;
                            }
                            for (int di = -1; di <= 0; di++) {
                                const int ci = (int)i + di;
                                if (ci < 0 || ci + 1 >= (int)nx) continue;
                                const size_t cid = (size_t)ck * sxy +
                                                   (size_t)j * nx + (size_t)ci;
                                txz += mu * ((ux[cid + sxy] - ux[cid]) * idx_z +
                                             (uz[cid + 1u] - uz[cid]) * idx_x);
                                cxz++;
                            }
                        }
                        if (cyz > 0) tyz /= (float)cyz;
                        if (cxz > 0) txz /= (float)cxz;
                        if (!isfinite(exx) || !isfinite(eyy) ||
                            !isfinite(ezz) || !isfinite(tyz) ||
                            !isfinite(txz) || !isfinite(txy) ||
                            !isfinite(exx - ap) || !isfinite(eyy - ap) ||
                            !isfinite(ezz - ap)) {
                            st = BM_ERR_RANGE;
                            goto biot_done;
                        }
                        if (eff_stress_out) {
                            eff_stress_out[0u * n + id] = exx;
                            eff_stress_out[1u * n + id] = eyy;
                            eff_stress_out[2u * n + id] = ezz;
                            eff_stress_out[3u * n + id] = tyz;
                            eff_stress_out[4u * n + id] = txz;
                            eff_stress_out[5u * n + id] = txy;
                        }
                        if (tot_stress_out) {
                            tot_stress_out[0u * n + id] = exx - ap;
                            tot_stress_out[1u * n + id] = eyy - ap;
                            tot_stress_out[2u * n + id] = ezz - ap;
                            tot_stress_out[3u * n + id] = tyz;
                            tot_stress_out[4u * n + id] = txz;
                            tot_stress_out[5u * n + id] = txy;
                        }
                    }
                }
            }
        }
    }

biot_done:
    free(sc);
    biot_el_free(&el_hier);
    mg_hier_free(&p_hier);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint64_t)n * desc->n_steps;
        info->iters_used = tot_iters;
        info->rel_residual = last_p_rel;
        double mp = 0.0;
        for (size_t i = 0u; i < n; i++) mp += (double)p_out[i];
        info->mean_pore_pressure = mp / (double)n;
        double sett = 0.0;
        if (dim == 2u) {
            const float *uy = u_out + n;
            const size_t top_row = (size_t)(ny - 1u) * nx;
            for (uint32_t i = 0u; i < nx; i++) sett += -(double)uy[top_row + i];
            info->surface_settlement = sett / (double)nx;
        } else {
            const float *uz = u_out + 2u * n;
            const size_t top_plane = (size_t)(nz - 1u) * sxy;
            for (size_t q = 0u; q < sxy; q++) sett += -(double)uz[top_plane + q];
            info->surface_settlement = sett / (double)sxy;
        }
        vec_rms_peak(p_out, n, &info->output_rms, &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Warren-Root Dual-Porosity / Dual-Permeability Transient
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_porous_validate_dp_range(
    const bm_porous_dual_poro_desc *d, const float *pf_in, const float *pm_in,
    const float *kf, const float *sf, const float *sm, const float *q_src,
    uint32_t b_lo, uint32_t b_hi)
{
    const size_t ncell = (size_t)d->nx * d->ny;
    const size_t off = (size_t)b_lo * ncell;
    const size_t cnt = (size_t)(b_hi - b_lo) * ncell;
    if (!check_finite_f32(pf_in + off, cnt) ||
        !check_finite_f32(pm_in + off, cnt) ||
        !check_finite_f32(kf + off, cnt) || !check_finite_f32(sf + off, cnt) ||
        !check_finite_f32(sm + off, cnt) ||
        (q_src != NULL && !check_finite_f32(q_src + off, cnt))) {
        return BM_ERR_NONFINITE;
    }
    bm_status st = check_pos_f32(kf + off, cnt, 1);
    if (st != BM_OK) return st;
    st = check_pos_f32(sf + off, cnt, 1);
    if (st != BM_OK) return st;
    return check_pos_f32(sm + off, cnt, 1);
}

// Exact 1D scalar dual-porosity Crank-Nicolson / theta solver on 1 batch.
static bm_status dp_solve_1d_scalar(const bm_porous_dual_poro_desc *d,
                                    const float *pf_in, const float *pm_in,
                                    const float *kf, const float *sf,
                                    const float *sm, const float *q_src,
                                    float *pf_out, float *pm_out, float *ws)
{
    const uint32_t n = d->nx;
    const float dt = d->dt, th = d->theta, om = 1.0f - th;
    const float gam = (d->sigma * d->km) / d->mu;
    const int dir_l = (d->bc == BM_POROUS_DP_DIRICHLET_BOTH);
    const int dir_r = (d->bc == BM_POROUS_DP_DIRICHLET_RIGHT ||
                       d->bc == BM_POROUS_DP_DIRICHLET_BOTH);

    float *tx = ws;
    float *c_prime = tx + n;
    float *d_prime = c_prime + n;
    float *rm_a = d_prime + n;

    for (uint32_t i = 0u; i < n; i++) {
        tx[i] = (i + 1u < n)
                    ? (((harm_k_f32(kf[i], kf[i + 1u]) / d->mu) / d->dx) / d->dx)
                    : 0.0f;
        pf_out[i] = pf_in[i];
        pm_out[i] = pm_in[i];
    }

    const float tl_bc0 = ((2.0f * kf[0] / d->mu) / d->dx) / d->dx;
    const float tr_bcn = ((2.0f * kf[n - 1u] / d->mu) / d->dx) / d->dx;

    for (uint32_t step = 0u; step < d->n_steps; step++) {
        for (uint32_t i = 0u; i < n; i++) {
            const float sfi = sf[i] / dt;
            const float smi = sm[i] / dt;
            const float am = smi + th * gam;
            const float eta = (th * gam) / am;
            const float rm =
                ((smi - om * gam) * pm_out[i] + (om * gam) * pf_out[i]) / am;
            rm_a[i] = rm;

            const float t_l = i > 0u ? tx[i - 1u] : 0.0f;
            const float t_r = i + 1u < n ? tx[i] : 0.0f;
            float dbc = 0.0f;
            float rhs_bc = 0.0f;
            if (dir_l && i == 0u) {
                dbc += tl_bc0;
                rhs_bc += tl_bc0 * d->p_bc;
            }
            if (dir_r && i + 1u == n) {
                dbc += tr_bcn;
                rhs_bc += tr_bcn * d->p_bc;
            }
            const float lap_n =
                (t_l + t_r + dbc) * pf_out[i] -
                (i > 0u ? t_l * pf_out[i - 1u] : 0.0f) -
                (i + 1u < n ? t_r * pf_out[i + 1u] : 0.0f) - rhs_bc;

            const float diag =
                sfi + th * (t_l + t_r + dbc) + th * gam * (1.0f - eta);
            const float a_i = i > 0u ? (-th * t_l) : 0.0f;
            const float c_i = i + 1u < n ? (-th * t_r) : 0.0f;
            const float rhs =
                sfi * pf_out[i] + (q_src ? q_src[i] : 0.0f) - om * lap_n +
                th * rhs_bc - om * gam * (pf_out[i] - pm_out[i]) +
                th * gam * rm;

            if (i == 0u) {
                c_prime[0] = c_i / diag;
                d_prime[0] = rhs / diag;
            } else {
                const float den = diag - a_i * c_prime[i - 1u];
                c_prime[i] = c_i / den;
                d_prime[i] = (rhs - a_i * d_prime[i - 1u]) / den;
            }
        }
        pf_out[n - 1u] = d_prime[n - 1u];
        for (int i = (int)n - 2; i >= 0; i--) {
            pf_out[i] = d_prime[i] - c_prime[i] * pf_out[i + 1];
        }
        for (uint32_t i = 0u; i < n; i++) {
            const float smi = sm[i] / dt;
            const float eta = (th * gam) / (smi + th * gam);
            pm_out[i] = eta * pf_out[i] + rm_a[i];
            if (!isfinite(pf_out[i]) || !isfinite(pm_out[i])) {
                return BM_ERR_RANGE;
            }
        }
    }
    return BM_OK;
}

// 4-batch NEON float32x4_t SIMD Thomas solver for 1D dual-porosity.
static bm_status dp_solve_1d_neon4(const bm_porous_dual_poro_desc *d,
                                   const float *pf_in, const float *pm_in,
                                   const float *kf, const float *sf,
                                   const float *sm, const float *q_src,
                                   float *pf_out, float *pm_out, float *ws)
{
    const uint32_t n = d->nx;
    const float dt = d->dt, th = d->theta, om = 1.0f - th;
    const float gam = (d->sigma * d->km) / d->mu;
    const int dir_l = (d->bc == BM_POROUS_DP_DIRICHLET_BOTH);
    const int dir_r = (d->bc == BM_POROUS_DP_DIRICHLET_RIGHT ||
                       d->bc == BM_POROUS_DP_DIRICHLET_BOTH);

    // Interleaved [n * 4] arrays: tx, pf, pm, sfi, smi, qv, cp, dp, rm
    float *tx4 = ws;
    float *pf4 = tx4 + 4u * n;
    float *pm4 = pf4 + 4u * n;
    float *sf4 = pm4 + 4u * n;
    float *sm4 = sf4 + 4u * n;
    float *q4 = sm4 + 4u * n;
    float *cp4 = q4 + 4u * n;
    float *dp4 = cp4 + 4u * n;
    float *rm4 = dp4 + 4u * n;

    float k0_4[4], kn_4[4];
    for (int elem = 0; elem < 4; elem++) {
        const size_t off = (size_t)elem * n;
        k0_4[elem] = ((2.0f * kf[off] / d->mu) / d->dx) / d->dx;
        kn_4[elem] = ((2.0f * kf[off + n - 1u] / d->mu) / d->dx) / d->dx;
        for (uint32_t i = 0u; i < n; i++) {
            tx4[4u * i + (uint32_t)elem] =
                (i + 1u < n)
                    ? (((harm_k_f32(kf[off + i], kf[off + i + 1u]) / d->mu) /
                        d->dx) /
                       d->dx)
                    : 0.0f;
            pf4[4u * i + (uint32_t)elem] = pf_in[off + i];
            pm4[4u * i + (uint32_t)elem] = pm_in[off + i];
            sf4[4u * i + (uint32_t)elem] = sf[off + i] / dt;
            sm4[4u * i + (uint32_t)elem] = sm[off + i] / dt;
            q4[4u * i + (uint32_t)elem] = q_src ? q_src[off + i] : 0.0f;
        }
    }

    const float32x4_t v_th = vdupq_n_f32(th);
    const float32x4_t v_om = vdupq_n_f32(om);
    const float32x4_t v_thg = vdupq_n_f32(th * gam);
    const float32x4_t v_omg = vdupq_n_f32(om * gam);
    const float32x4_t v_pbc = vdupq_n_f32(d->p_bc);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_tl0 = dir_l ? vld1q_f32(k0_4) : v_zero;
    const float32x4_t v_trn = dir_r ? vld1q_f32(kn_4) : v_zero;

    for (uint32_t step = 0u; step < d->n_steps; step++) {
        float32x4_t prev_cp = v_zero;
        float32x4_t prev_dp = v_zero;
        float32x4_t prev_pf = v_zero;
        float32x4_t prev_tx = v_zero;
        for (uint32_t i = 0u; i < n; i++) {
            const float32x4_t pf_i = vld1q_f32(pf4 + 4u * i);
            const float32x4_t pm_i = vld1q_f32(pm4 + 4u * i);
            const float32x4_t sfi = vld1q_f32(sf4 + 4u * i);
            const float32x4_t smi = vld1q_f32(sm4 + 4u * i);
            const float32x4_t qi = vld1q_f32(q4 + 4u * i);
            const float32x4_t t_l = prev_tx;
            const float32x4_t t_r =
                (i + 1u < n) ? vld1q_f32(tx4 + 4u * i) : v_zero;
            const float32x4_t pf_r =
                (i + 1u < n) ? vld1q_f32(pf4 + 4u * (i + 1u)) : v_zero;

            const float32x4_t am = vaddq_f32(smi, v_thg);
            const float32x4_t eta = vdivq_f32(v_thg, am);
            const float32x4_t rm = vdivq_f32(
                vaddq_f32(vmulq_f32(vsubq_f32(smi, v_omg), pm_i),
                          vmulq_f32(v_omg, pf_i)),
                am);
            vst1q_f32(rm4 + 4u * i, rm);

            float32x4_t dbc = v_zero;
            if (dir_l && i == 0u) dbc = vaddq_f32(dbc, v_tl0);
            if (dir_r && i + 1u == n) dbc = vaddq_f32(dbc, v_trn);
            const float32x4_t rhs_bc = vmulq_f32(dbc, v_pbc);

            const float32x4_t sum_t = vaddq_f32(vaddq_f32(t_l, t_r), dbc);
            float32x4_t lap_n = vsubq_f32(vmulq_f32(sum_t, pf_i), rhs_bc);
            if (i > 0u) lap_n = vsubq_f32(lap_n, vmulq_f32(t_l, prev_pf));
            if (i + 1u < n) lap_n = vsubq_f32(lap_n, vmulq_f32(t_r, pf_r));

            const float32x4_t diag = vaddq_f32(
                vaddq_f32(sfi, vmulq_f32(v_th, sum_t)),
                vmulq_f32(v_thg, vsubq_f32(v_one, eta)));
            const float32x4_t a_i =
                i > 0u ? vnegq_f32(vmulq_f32(v_th, t_l)) : v_zero;
            const float32x4_t c_i =
                i + 1u < n ? vnegq_f32(vmulq_f32(v_th, t_r)) : v_zero;
            const float32x4_t rhs = vaddq_f32(
                vsubq_f32(
                    vaddq_f32(vsubq_f32(vaddq_f32(vmulq_f32(sfi, pf_i), qi),
                                        vmulq_f32(v_om, lap_n)),
                              vmulq_f32(v_th, rhs_bc)),
                    vmulq_f32(v_omg, vsubq_f32(pf_i, pm_i))),
                vmulq_f32(v_thg, rm));

            float32x4_t cp, dp;
            if (i == 0u) {
                cp = vdivq_f32(c_i, diag);
                dp = vdivq_f32(rhs, diag);
            } else {
                const float32x4_t den =
                    vsubq_f32(diag, vmulq_f32(a_i, prev_cp));
                cp = vdivq_f32(c_i, den);
                dp = vdivq_f32(vsubq_f32(rhs, vmulq_f32(a_i, prev_dp)), den);
            }
            vst1q_f32(cp4 + 4u * i, cp);
            vst1q_f32(dp4 + 4u * i, dp);
            prev_cp = cp;
            prev_dp = dp;
            prev_pf = pf_i;
            prev_tx = t_r;
        }

        float32x4_t next_pf = vld1q_f32(dp4 + 4u * (n - 1u));
        vst1q_f32(pf4 + 4u * (n - 1u), next_pf);
        for (int i = (int)n - 2; i >= 0; i--) {
            const float32x4_t cp = vld1q_f32(cp4 + 4u * (uint32_t)i);
            const float32x4_t dp = vld1q_f32(dp4 + 4u * (uint32_t)i);
            next_pf = vsubq_f32(dp, vmulq_f32(cp, next_pf));
            vst1q_f32(pf4 + 4u * (uint32_t)i, next_pf);
        }
        for (uint32_t i = 0u; i < n; i++) {
            const float32x4_t pfi = vld1q_f32(pf4 + 4u * i);
            const float32x4_t smi = vld1q_f32(sm4 + 4u * i);
            const float32x4_t rmi = vld1q_f32(rm4 + 4u * i);
            const float32x4_t eta = vdivq_f32(v_thg, vaddq_f32(smi, v_thg));
            const float32x4_t pmi = vaddq_f32(vmulq_f32(eta, pfi), rmi);
            vst1q_f32(pm4 + 4u * i, pmi);
        }
    }

    for (int elem = 0; elem < 4; elem++) {
        const size_t off = (size_t)elem * n;
        for (uint32_t i = 0u; i < n; i++) {
            const float vf = pf4[4u * i + (uint32_t)elem];
            const float vm = pm4[4u * i + (uint32_t)elem];
            if (!isfinite(vf) || !isfinite(vm)) return BM_ERR_RANGE;
            pf_out[off + i] = vf;
            pm_out[off + i] = vm;
        }
    }
    return BM_OK;
}

// Exact 1D 2x2 block-Thomas for dual-permeability (k_mat_flow > 0).
static bm_status dp_solve_1d_dual_perm(const bm_porous_dual_poro_desc *d,
                                       const float *pf_in, const float *pm_in,
                                       const float *kf, const float *sf,
                                       const float *sm, const float *q_src,
                                       float *pf_out, float *pm_out, float *ws)
{
    const uint32_t n = d->nx;
    const float dt = d->dt, th = d->theta, om = 1.0f - th;
    const float gam = (d->sigma * d->km) / d->mu;
    const float tm_c = ((d->k_mat_flow / d->mu) / d->dx) / d->dx;
    const int dir_l = (d->bc == BM_POROUS_DP_DIRICHLET_BOTH);
    const int dir_r = (d->bc == BM_POROUS_DP_DIRICHLET_RIGHT ||
                       d->bc == BM_POROUS_DP_DIRICHLET_BOTH);

    float *tx = ws;
    float *cp = tx + n;     // [4 * n] 2x2 blocks
    float *dp = cp + 4u * n; // [2 * n] 2-vectors
    for (uint32_t i = 0u; i < n; i++) {
        tx[i] = (i + 1u < n)
                    ? (((harm_k_f32(kf[i], kf[i + 1u]) / d->mu) / d->dx) / d->dx)
                    : 0.0f;
        pf_out[i] = pf_in[i];
        pm_out[i] = pm_in[i];
    }
    const float tl_bc0 = ((2.0f * kf[0] / d->mu) / d->dx) / d->dx;
    const float tr_bcn = ((2.0f * kf[n - 1u] / d->mu) / d->dx) / d->dx;

    for (uint32_t step = 0u; step < d->n_steps; step++) {
        for (uint32_t i = 0u; i < n; i++) {
            const float sfi = sf[i] / dt, smi = sm[i] / dt;
            const float t_l = i > 0u ? tx[i - 1u] : 0.0f;
            const float t_r = i + 1u < n ? tx[i] : 0.0f;
            const float tm_l = i > 0u ? tm_c : 0.0f;
            const float tm_r = i + 1u < n ? tm_c : 0.0f;
            float dbcf = 0.0f, dbcm = 0.0f;
            if (dir_l && i == 0u) {
                dbcf += tl_bc0;
                dbcm += 2.0f * tm_c;
            }
            if (dir_r && i + 1u == n) {
                dbcf += tr_bcn;
                dbcm += 2.0f * tm_c;
            }

            const float lap_f = (t_l + t_r + dbcf) * pf_out[i] -
                                (i > 0u ? t_l * pf_out[i - 1u] : 0.0f) -
                                (i + 1u < n ? t_r * pf_out[i + 1u] : 0.0f) -
                                dbcf * d->p_bc;
            const float lap_m = (tm_l + tm_r + dbcm) * pm_out[i] -
                                (i > 0u ? tm_l * pm_out[i - 1u] : 0.0f) -
                                (i + 1u < n ? tm_r * pm_out[i + 1u] : 0.0f) -
                                dbcm * d->p_bc;

            // 2x2 diagonal block B_i, off-diags A_i = diag(-th*t_l, -th*tm_l),
            // C_i = diag(-th*t_r, -th*tm_r)
            float b00 = sfi + th * (t_l + t_r + dbcf) + th * gam;
            float b01 = -th * gam;
            float b10 = -th * gam;
            float b11 = smi + th * (tm_l + tm_r + dbcm) + th * gam;
            float r0 = sfi * pf_out[i] + (q_src ? q_src[i] : 0.0f) -
                       om * lap_f + th * dbcf * d->p_bc -
                       om * gam * (pf_out[i] - pm_out[i]);
            float r1 = smi * pm_out[i] - om * lap_m + th * dbcm * d->p_bc +
                       om * gam * (pf_out[i] - pm_out[i]);

            if (i > 0u) {
                const float af = -th * t_l, am = -th * tm_l;
                const float *pc = cp + 4u * (i - 1u);
                const float *pd = dp + 2u * (i - 1u);
                b00 -= af * pc[0];
                b01 -= af * pc[1];
                b10 -= am * pc[2];
                b11 -= am * pc[3];
                r0 -= af * pd[0];
                r1 -= am * pd[1];
            }
            const float det = b00 * b11 - b01 * b10;
            if (!isfinite(det) || det <= 0.0f) return BM_ERR_RANGE;
            const float cf = i + 1u < n ? (-th * t_r) : 0.0f;
            const float cm = i + 1u < n ? (-th * tm_r) : 0.0f;
            float *ci = cp + 4u * i;
            float *di = dp + 2u * i;
            ci[0] = (b11 * cf) / det;
            ci[1] = (-b01 * cm) / det;
            ci[2] = (-b10 * cf) / det;
            ci[3] = (b00 * cm) / det;
            di[0] = (b11 * r0 - b01 * r1) / det;
            di[1] = (-b10 * r0 + b00 * r1) / det;
        }
        pf_out[n - 1u] = dp[2u * (n - 1u)];
        pm_out[n - 1u] = dp[2u * (n - 1u) + 1u];
        for (int i = (int)n - 2; i >= 0; i--) {
            const float *ci = cp + 4u * (uint32_t)i;
            const float *di = dp + 2u * (uint32_t)i;
            pf_out[i] = di[0] - (ci[0] * pf_out[i + 1] + ci[1] * pm_out[i + 1]);
            pm_out[i] = di[1] - (ci[2] * pf_out[i + 1] + ci[3] * pm_out[i + 1]);
        }
        for (uint32_t i = 0u; i < n; i++) {
            if (!isfinite(pf_out[i]) || !isfinite(pm_out[i])) {
                return BM_ERR_RANGE;
            }
        }
    }
    return BM_OK;
}

// Exact 2D coupled dual-porosity / dual-permeability solver via Jacobi-PCG.
static bm_status dp_solve_2d_one(const bm_porous_dual_poro_desc *d,
                                 const float *pf_in, const float *pm_in,
                                 const float *kf, const float *sf,
                                 const float *sm, const float *q_src,
                                 float *pf_out, float *pm_out)
{
    const uint32_t nx = d->nx, ny = d->ny;
    const size_t n = (size_t)nx * ny;
    const float dt = d->dt, th = d->theta, om = 1.0f - th;
    const float gam = (d->sigma * d->km) / d->mu;
    const float tmx = ((d->k_mat_flow / d->mu) / d->dx) / d->dx;
    const float tmy = ((d->k_mat_flow / d->mu) / d->dy) / d->dy;
    const int dir_l = (d->bc == BM_POROUS_DP_DIRICHLET_BOTH);
    const int dir_r = (d->bc == BM_POROUS_DP_DIRICHLET_RIGHT ||
                       d->bc == BM_POROUS_DP_DIRICHLET_BOTH);
    const int dual_perm = (d->k_mat_flow > 0.0f);

    const size_t ndof = dual_perm ? (2u * n) : n;
    float *ws = (float *)malloc((2u * n + 5u * ndof + n) * sizeof(float));
    if (ws == NULL) return BM_ERR_MEMORY;
    float *tx = ws;
    float *ty = tx + n;
    float *rm_a = ty + n;
    float *rhs = rm_a + n;
    float *r = rhs + ndof;
    float *z = r + ndof;
    float *p = z + ndof;
    float *ap = p + ndof;

    for (uint32_t j = 0u; j < ny; j++) {
        for (uint32_t i = 0u; i < nx; i++) {
            const size_t id = (size_t)j * nx + i;
            tx[id] =
                (i + 1u < nx)
                    ? (((harm_k_f32(kf[id], kf[id + 1u]) / d->mu) / d->dx) /
                       d->dx)
                    : 0.0f;
            ty[id] =
                (j + 1u < ny)
                    ? (((harm_k_f32(kf[id], kf[id + nx]) / d->mu) / d->dy) /
                       d->dy)
                    : 0.0f;
            pf_out[id] = pf_in[id];
            pm_out[id] = pm_in[id];
        }
    }

    for (uint32_t step = 0u; step < d->n_steps; step++) {
        // Build RHS
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                const size_t id = (size_t)j * nx + i;
                const float sfi = sf[id] / dt, smi = sm[id] / dt;
                const float tl = i > 0u ? tx[id - 1u] : 0.0f;
                const float tr = i + 1u < nx ? tx[id] : 0.0f;
                const float tb = j > 0u ? ty[id - nx] : 0.0f;
                const float tt = j + 1u < ny ? ty[id] : 0.0f;
                float dbcf = 0.0f;
                if (dir_l && i == 0u) {
                    dbcf += ((2.0f * kf[id] / d->mu) / d->dx) / d->dx;
                }
                if (dir_r && i + 1u == nx) {
                    dbcf += ((2.0f * kf[id] / d->mu) / d->dx) / d->dx;
                }
                const float lap_f = (tl + tr + tb + tt + dbcf) * pf_out[id] -
                                    (i > 0u ? tl * pf_out[id - 1u] : 0.0f) -
                                    (i + 1u < nx ? tr * pf_out[id + 1u] : 0.0f) -
                                    (j > 0u ? tb * pf_out[id - nx] : 0.0f) -
                                    (j + 1u < ny ? tt * pf_out[id + nx] : 0.0f) -
                                    dbcf * d->p_bc;
                if (!dual_perm) {
                    const float am = smi + th * gam;
                    const float rm = ((smi - om * gam) * pm_out[id] +
                                      (om * gam) * pf_out[id]) /
                                     am;
                    rm_a[id] = rm;
                    rhs[id] = sfi * pf_out[id] + (q_src ? q_src[id] : 0.0f) -
                              om * lap_f + th * dbcf * d->p_bc -
                              om * gam * (pf_out[id] - pm_out[id]) +
                              th * gam * rm;
                } else {
                    const float m_l = i > 0u ? tmx : 0.0f;
                    const float m_r = i + 1u < nx ? tmx : 0.0f;
                    const float m_b = j > 0u ? tmy : 0.0f;
                    const float m_t = j + 1u < ny ? tmy : 0.0f;
                    float dbcm = 0.0f;
                    if (dir_l && i == 0u) dbcm += 2.0f * tmx;
                    if (dir_r && i + 1u == nx) dbcm += 2.0f * tmx;
                    const float lap_m =
                        (m_l + m_r + m_b + m_t + dbcm) * pm_out[id] -
                        (i > 0u ? m_l * pm_out[id - 1u] : 0.0f) -
                        (i + 1u < nx ? m_r * pm_out[id + 1u] : 0.0f) -
                        (j > 0u ? m_b * pm_out[id - nx] : 0.0f) -
                        (j + 1u < ny ? m_t * pm_out[id + nx] : 0.0f) -
                        dbcm * d->p_bc;
                    rhs[id] = sfi * pf_out[id] + (q_src ? q_src[id] : 0.0f) -
                              om * lap_f + th * dbcf * d->p_bc -
                              om * gam * (pf_out[id] - pm_out[id]);
                    rhs[n + id] = smi * pm_out[id] - om * lap_m +
                                  th * dbcm * d->p_bc +
                                  om * gam * (pf_out[id] - pm_out[id]);
                }
            }
        }

        // Warm-started Jacobi-PCG over ndof unknowns
        float *x_cur = (float *)malloc(ndof * sizeof(float));
        if (x_cur == NULL) {
            free(ws);
            return BM_ERR_MEMORY;
        }
        memcpy(x_cur, pf_out, n * sizeof(float));
        if (dual_perm) memcpy(x_cur + n, pm_out, n * sizeof(float));

        // Initial residual r = rhs - A * x_cur
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                const size_t id = (size_t)j * nx + i;
                const float sfi = sf[id] / dt, smi = sm[id] / dt;
                const float tl = i > 0u ? tx[id - 1u] : 0.0f;
                const float tr = i + 1u < nx ? tx[id] : 0.0f;
                const float tb = j > 0u ? ty[id - nx] : 0.0f;
                const float tt = j + 1u < ny ? ty[id] : 0.0f;
                float dbcf = 0.0f;
                if (dir_l && i == 0u) {
                    dbcf += ((2.0f * kf[id] / d->mu) / d->dx) / d->dx;
                }
                if (dir_r && i + 1u == nx) {
                    dbcf += ((2.0f * kf[id] / d->mu) / d->dx) / d->dx;
                }
                const float eta = (th * gam) / (smi + th * gam);
                const float diag_f =
                    sfi + th * (tl + tr + tb + tt + dbcf) +
                    (dual_perm ? (th * gam) : (th * gam * (1.0f - eta)));
                float af = diag_f * x_cur[id] -
                           (i > 0u ? th * tl * x_cur[id - 1u] : 0.0f) -
                           (i + 1u < nx ? th * tr * x_cur[id + 1u] : 0.0f) -
                           (j > 0u ? th * tb * x_cur[id - nx] : 0.0f) -
                           (j + 1u < ny ? th * tt * x_cur[id + nx] : 0.0f);
                if (dual_perm) {
                    af -= th * gam * x_cur[n + id];
                    const float m_l = i > 0u ? tmx : 0.0f;
                    const float m_r = i + 1u < nx ? tmx : 0.0f;
                    const float m_b = j > 0u ? tmy : 0.0f;
                    const float m_t = j + 1u < ny ? tmy : 0.0f;
                    float dbcm = 0.0f;
                    if (dir_l && i == 0u) dbcm += 2.0f * tmx;
                    if (dir_r && i + 1u == nx) dbcm += 2.0f * tmx;
                    const float diag_m =
                        smi + th * (m_l + m_r + m_b + m_t + dbcm) + th * gam;
                    const float amv =
                        diag_m * x_cur[n + id] - th * gam * x_cur[id] -
                        (i > 0u ? th * m_l * x_cur[n + id - 1u] : 0.0f) -
                        (i + 1u < nx ? th * m_r * x_cur[n + id + 1u] : 0.0f) -
                        (j > 0u ? th * m_b * x_cur[n + id - nx] : 0.0f) -
                        (j + 1u < ny ? th * m_t * x_cur[n + id + nx] : 0.0f);
                    r[n + id] = rhs[n + id] - amv;
                    z[n + id] = r[n + id] / diag_m;
                }
                r[id] = rhs[id] - af;
                z[id] = r[id] / diag_f;
            }
        }
        memcpy(p, z, ndof * sizeof(float));
        double rz = vec_dot_neon(r, z, ndof);
        const double bnorm = sqrt(vec_dot_neon(rhs, rhs, ndof));
        for (int it = 0; it < 128; it++) {
            if (sqrt(vec_dot_neon(r, r, ndof)) <= 1e-6 * (bnorm + 1e-30)) break;
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    const size_t id = (size_t)j * nx + i;
                    const float sfi = sf[id] / dt, smi = sm[id] / dt;
                    const float tl = i > 0u ? tx[id - 1u] : 0.0f;
                    const float tr = i + 1u < nx ? tx[id] : 0.0f;
                    const float tb = j > 0u ? ty[id - nx] : 0.0f;
                    const float tt = j + 1u < ny ? ty[id] : 0.0f;
                    float dbcf = 0.0f;
                    if (dir_l && i == 0u) {
                        dbcf += ((2.0f * kf[id] / d->mu) / d->dx) / d->dx;
                    }
                    if (dir_r && i + 1u == nx) {
                        dbcf += ((2.0f * kf[id] / d->mu) / d->dx) / d->dx;
                    }
                    const float eta = (th * gam) / (smi + th * gam);
                    const float diag_f =
                        sfi + th * (tl + tr + tb + tt + dbcf) +
                        (dual_perm ? (th * gam) : (th * gam * (1.0f - eta)));
                    float af = diag_f * p[id] -
                               (i > 0u ? th * tl * p[id - 1u] : 0.0f) -
                               (i + 1u < nx ? th * tr * p[id + 1u] : 0.0f) -
                               (j > 0u ? th * tb * p[id - nx] : 0.0f) -
                               (j + 1u < ny ? th * tt * p[id + nx] : 0.0f);
                    if (dual_perm) {
                        af -= th * gam * p[n + id];
                        const float m_l = i > 0u ? tmx : 0.0f;
                        const float m_r = i + 1u < nx ? tmx : 0.0f;
                        const float m_b = j > 0u ? tmy : 0.0f;
                        const float m_t = j + 1u < ny ? tmy : 0.0f;
                        float dbcm = 0.0f;
                        if (dir_l && i == 0u) dbcm += 2.0f * tmx;
                        if (dir_r && i + 1u == nx) dbcm += 2.0f * tmx;
                        const float diag_m =
                            smi + th * (m_l + m_r + m_b + m_t + dbcm) + th * gam;
                        ap[n + id] =
                            diag_m * p[n + id] - th * gam * p[id] -
                            (i > 0u ? th * m_l * p[n + id - 1u] : 0.0f) -
                            (i + 1u < nx ? th * m_r * p[n + id + 1u] : 0.0f) -
                            (j > 0u ? th * m_b * p[n + id - nx] : 0.0f) -
                            (j + 1u < ny ? th * m_t * p[n + id + nx] : 0.0f);
                    }
                    ap[id] = af;
                }
            }
            const double pap = vec_dot_neon(p, ap, ndof);
            if (!isfinite(pap) || pap <= 0.0) break;
            const float alpha = (float)(rz / pap);
            if (!isfinite(alpha)) break;
            vec_axpy_neon(x_cur, alpha, p, ndof);
            vec_axpy_neon(r, -alpha, ap, ndof);
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    const size_t id = (size_t)j * nx + i;
                    const float sfi = sf[id] / dt, smi = sm[id] / dt;
                    const float tl = i > 0u ? tx[id - 1u] : 0.0f;
                    const float tr = i + 1u < nx ? tx[id] : 0.0f;
                    const float tb = j > 0u ? ty[id - nx] : 0.0f;
                    const float tt = j + 1u < ny ? ty[id] : 0.0f;
                    float dbcf = 0.0f;
                    if (dir_l && i == 0u) {
                        dbcf += ((2.0f * kf[id] / d->mu) / d->dx) / d->dx;
                    }
                    if (dir_r && i + 1u == nx) {
                        dbcf += ((2.0f * kf[id] / d->mu) / d->dx) / d->dx;
                    }
                    const float eta = (th * gam) / (smi + th * gam);
                    const float diag_f =
                        sfi + th * (tl + tr + tb + tt + dbcf) +
                        (dual_perm ? (th * gam) : (th * gam * (1.0f - eta)));
                    z[id] = r[id] / diag_f;
                    if (dual_perm) {
                        const float m_l = i > 0u ? tmx : 0.0f;
                        const float m_r = i + 1u < nx ? tmx : 0.0f;
                        const float m_b = j > 0u ? tmy : 0.0f;
                        const float m_t = j + 1u < ny ? tmy : 0.0f;
                        float dbcm = 0.0f;
                        if (dir_l && i == 0u) dbcm += 2.0f * tmx;
                        if (dir_r && i + 1u == nx) dbcm += 2.0f * tmx;
                        const float diag_m =
                            smi + th * (m_l + m_r + m_b + m_t + dbcm) + th * gam;
                        z[n + id] = r[n + id] / diag_m;
                    }
                }
            }
            const double rz_new = vec_dot_neon(r, z, ndof);
            if (!isfinite(rz_new) || rz_new <= 0.0 || rz <= 0.0) break;
            const float beta = (float)(rz_new / rz);
            if (!isfinite(beta)) break;
            vec_xpay_neon(p, z, beta, ndof);
            rz = rz_new;
        }
        memcpy(pf_out, x_cur, n * sizeof(float));
        if (dual_perm) {
            memcpy(pm_out, x_cur + n, n * sizeof(float));
        } else {
            for (size_t i = 0u; i < n; i++) {
                const float smi = sm[i] / dt;
                const float eta = (th * gam) / (smi + th * gam);
                pm_out[i] = eta * pf_out[i] + rm_a[i];
            }
        }
        free(x_cur);
        for (size_t i = 0u; i < n; i++) {
            if (!isfinite(pf_out[i]) || !isfinite(pm_out[i])) {
                free(ws);
                return BM_ERR_RANGE;
            }
        }
    }
    free(ws);
    return BM_OK;
}

typedef struct dp_pool_ctx {
    const bm_porous_dual_poro_desc *d;
    const float *pf_in, *pm_in, *kf, *sf, *sm, *q_src;
    float *pf_out, *pm_out;
    uint32_t b_lo, b_hi;
    _Atomic int err;
} dp_pool_ctx;

static void dp_pool_worker(void *vctx, uint32_t ch, uint32_t chunks)
{
    dp_pool_ctx *c = (dp_pool_ctx *)vctx;
    const bm_porous_dual_poro_desc *d = c->d;
    const uint32_t tot = c->b_hi - c->b_lo;
    const uint32_t lo = c->b_lo + (uint32_t)(((uint64_t)tot * ch) / chunks);
    const uint32_t hi =
        c->b_lo + (uint32_t)(((uint64_t)tot * (ch + 1u)) / chunks);
    const size_t n = (size_t)d->nx * d->ny;

    if (d->ny == 1u) {
        const size_t ws_f = d->k_mat_flow > 0.0f ? (7u * n) : (36u * n);
        float *ws = (float *)malloc(ws_f * sizeof(float));
        if (ws == NULL) {
            atomic_record_err(&c->err, BM_ERR_MEMORY);
            return;
        }
        uint32_t b = lo;
        if (d->k_mat_flow == 0.0f) {
            for (; b + 4u <= hi; b += 4u) {
                const size_t off = (size_t)b * n;
                bm_status st = dp_solve_1d_neon4(
                    d, c->pf_in + off, c->pm_in + off, c->kf + off, c->sf + off,
                    c->sm + off, c->q_src ? (c->q_src + off) : NULL,
                    c->pf_out + off, c->pm_out + off, ws);
                if (st != BM_OK) {
                    atomic_record_err(&c->err, st);
                    free(ws);
                    return;
                }
            }
        }
        for (; b < hi; b++) {
            const size_t off = (size_t)b * n;
            bm_status st =
                d->k_mat_flow > 0.0f
                    ? dp_solve_1d_dual_perm(
                          d, c->pf_in + off, c->pm_in + off, c->kf + off,
                          c->sf + off, c->sm + off,
                          c->q_src ? (c->q_src + off) : NULL, c->pf_out + off,
                          c->pm_out + off, ws)
                    : dp_solve_1d_scalar(
                          d, c->pf_in + off, c->pm_in + off, c->kf + off,
                          c->sf + off, c->sm + off,
                          c->q_src ? (c->q_src + off) : NULL, c->pf_out + off,
                          c->pm_out + off, ws);
            if (st != BM_OK) {
                atomic_record_err(&c->err, st);
                free(ws);
                return;
            }
        }
        free(ws);
    } else {
        for (uint32_t b = lo; b < hi; b++) {
            const size_t off = (size_t)b * n;
            bm_status st = dp_solve_2d_one(
                d, c->pf_in + off, c->pm_in + off, c->kf + off, c->sf + off,
                c->sm + off, c->q_src ? (c->q_src + off) : NULL,
                c->pf_out + off, c->pm_out + off);
            if (st != BM_OK) {
                atomic_record_err(&c->err, st);
                return;
            }
        }
    }
}

HIDDEN bm_status bm_porous_cpu_dual_poro_range(
    const bm_porous_dual_poro_desc *d, const float *pf_in, const float *pm_in,
    const float *kf, const float *sf, const float *sm, const float *q_src,
    float *pf_out, float *pm_out, uint32_t b_lo, uint32_t b_hi,
    uint32_t threads)
{
    bm_status st = bm_porous_validate_dp_range(d, pf_in, pm_in, kf, sf, sm,
                                               q_src, b_lo, b_hi);
    if (st != BM_OK) return st;
    if (b_lo >= b_hi) return BM_OK;
    dp_pool_ctx ctx = {d,     pf_in, pm_in,  kf,   sf,   sm,
                       q_src, pf_out, pm_out, b_lo, b_hi, 0};
    const uint32_t ch = pick_chunks(threads, b_hi - b_lo);
    if (ch <= 1u) {
        dp_pool_worker(&ctx, 0u, 1u);
    } else {
        bm_pool_run(dp_pool_worker, &ctx, threads, ch);
    }
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

bm_status bm_cpu_porous_dual_poro_f32(
    const bm_porous_dual_poro_desc *desc, const float *pf_in,
    const float *pm_in, const float *kf, const float *sf, const float *sm,
    const float *q_src, float *pf_out, float *pm_out,
    const bm_porous_params *params, bm_porous_info *info)
{
    bm_status st = bm_porous_params_check(params);
    if (st != BM_OK) return st;
    st = bm_porous_dual_poro_desc_check(desc);
    if (st != BM_OK) return st;
    if (pf_in == NULL || pm_in == NULL || kf == NULL || sf == NULL ||
        sm == NULL || pf_out == NULL || pm_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t tot = (size_t)desc->batch * desc->nx * desc->ny;
    const size_t nb = tot * sizeof(float);
    const ptr_span outs[2] = {{pf_out, nb}, {pm_out, nb}};
    const ptr_span ins[6] = {{pf_in, nb}, {pm_in, nb}, {kf, nb},
                             {sf, nb},    {sm, nb},    {q_src, q_src ? nb : 0u}};
    if (check_ptr_overlaps(outs, 2u, ins, 6u)) return BM_ERR_ARG;

    const uint32_t threads =
        resolve_threads(params, (uint64_t)nb * desc->n_steps);
    st = bm_porous_cpu_dual_poro_range(desc, pf_in, pm_in, kf, sf, sm, q_src,
                                       pf_out, pm_out, 0u, desc->batch,
                                       threads);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->batch;
        double mass = 0.0, dp_sum = 0.0;
        const double cell_a =
            (double)desc->dx * (desc->ny > 1u ? (double)desc->dy : 1.0);
        for (size_t i = 0u; i < tot; i++) {
            mass += ((double)sf[i] * pf_out[i] + (double)sm[i] * pm_out[i]) *
                    cell_a;
            dp_sum += fabs((double)pf_out[i] - (double)pm_out[i]);
        }
        info->total_fluid_mass = mass;
        info->mean_dp_fm = dp_sum / (double)tot;
        vec_rms_peak(pf_out, tot, &info->output_rms, &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: 3D Advection-Dispersion-Reaction (ADR) Reactive Solute Transport
// ---------------------------------------------------------------------------

static inline float tvd_slope_f32(float dc_up, float dc_dn,
                                  bm_porous_tvd_limiter lim)
{
    if (lim == BM_POROUS_TVD_UPWIND) return 0.0f;
    if ((dc_up > 0.0f && dc_dn > 0.0f) || (dc_up < 0.0f && dc_dn < 0.0f)) {
        const float a = fabsf(dc_up), b = fabsf(dc_dn);
        const float sgn = dc_dn >= 0.0f ? 1.0f : -1.0f;
        if (lim == BM_POROUS_TVD_VAN_LEER) {
            return sgn * harm_k_f32(a, b);
        }
        // Superbee: max(min(2a, b), min(a, 2b))
        const float m1 = (2.0f * a < b) ? (2.0f * a) : b;
        const float m2 = (a < 2.0f * b) ? a : (2.0f * b);
        return sgn * (m1 > m2 ? m1 : m2);
    }
    return 0.0f;
}

static inline float sorp_mass_of_c(const bm_porous_transport_desc *d, float c)
{
    if (d->sorption == BM_POROUS_SORP_LINEAR) {
        return (1.0f + d->kd_linear) * c;
    }
    if (d->q_max == 0.0f || d->k_langmuir == 0.0f) return c;
    const float kc = d->k_langmuir * c;
    if (!isfinite(kc)) return c + d->q_max;
    return c + d->q_max * (kc / (1.0f + kc));
}

// Cancellation-free inversion of M(c) + dt_dec * c = m_tot for c >= 0.
static inline float sorp_c_of_mass(const bm_porous_transport_desc *d,
                                   float m_tot, float dt_dec)
{
    if (!isfinite(m_tot)) return m_tot;
    if (m_tot <= 0.0f) return 0.0f;
    if (d->sorption == BM_POROUS_SORP_LINEAR) {
        return m_tot / (1.0f + d->kd_linear + dt_dec);
    }
    const float kl = d->k_langmuir;
    const float qm = d->q_max;
    const float a = 1.0f + dt_dec;
    if (qm == 0.0f || kl == 0.0f) return m_tot / a;
    // Quadratic: (a * kl) c^2 + (a + qm * kl - kl * m_tot) c - m_tot = 0
    const float b = a + qm * kl - kl * m_tot;
    const float disc_sq = b * b + 4.0f * a * kl * m_tot;
    float disc;
    if (isfinite(disc_sq)) {
        disc = sqrtf(disc_sq);
    } else {
        const float s4 = 2.0f * sqrtf(a) * sqrtf(kl) * sqrtf(m_tot);
        const float ab = fabsf(b);
        const float sc = fmaxf(ab, s4);
        if (sc == 0.0f) return 0.0f;
        const float rb = ab / sc, rs = s4 / sc;
        disc = sc * sqrtf(rb * rb + rs * rs);
    }
    if (b >= 0.0f) {
        const float denom = b + disc;
        return isfinite(denom) ? ((2.0f * m_tot) / denom)
                               : (m_tot / (0.5f * b + 0.5f * disc));
    }
    const float num = disc - b;
    const float denom = 2.0f * a * kl;
    return (isfinite(num) && isfinite(denom))
               ? (num / denom)
               : (((0.5f * disc - 0.5f * b) / a) / kl);
}

static inline void disp_tensor_f32(const bm_porous_transport_desc *d, float vx,
                                   float vy, float vz, float *dxx, float *dyy,
                                   float *dzz)
{
    const float spd = norm3_safe_f32(vx, vy, vz);
    if (spd <= 0.0f) {
        *dxx = d->d_mol;
        *dyy = d->d_mol;
        *dzz = d->d_mol;
        return;
    }
    const float rx = vx / spd, ry = vy / spd, rz = vz / spd;
    const float rx2 = rx * rx, ry2 = ry * ry, rz2 = rz * rz;
    *dxx = d->d_mol + spd * (d->alpha_l * rx2 + d->alpha_t * (ry2 + rz2));
    *dyy = d->d_mol + spd * (d->alpha_l * ry2 + d->alpha_t * (rx2 + rz2));
    *dzz = d->d_mol + spd * (d->alpha_l * rz2 + d->alpha_t * (rx2 + ry2));
}

static inline float trans_get_c(const float *c, int i, int j, int k,
                                uint32_t nx, uint32_t ny, uint32_t nz,
                                bm_porous_trans_bc bc, float c_inlet)
{
    const size_t sxy = (size_t)nx * ny;
    if (bc == BM_POROUS_TRANS_PERIODIC) {
        int ii = i % (int)nx;
        if (ii < 0) ii += (int)nx;
        int jj = j % (int)ny;
        if (jj < 0) jj += (int)ny;
        int kk = k % (int)nz;
        if (kk < 0) kk += (int)nz;
        return c[(size_t)kk * sxy + (size_t)jj * nx + (size_t)ii];
    }
    if (bc == BM_POROUS_TRANS_INLET_X && i < 0) return c_inlet;
    int ii = i < 0 ? 0 : (i >= (int)nx ? (int)nx - 1 : i);
    int jj = j < 0 ? 0 : (j >= (int)ny ? (int)ny - 1 : j);
    int kk = k < 0 ? 0 : (k >= (int)nz ? (int)nz - 1 : k);
    return c[(size_t)kk * sxy + (size_t)jj * nx + (size_t)ii];
}

static inline float trans_face_flux(float cm1, float c0, float c1, float c2,
                                    float vf, float df, float inv_h,
                                    bm_porous_tvd_limiter lim)
{
    float cf;
    if (vf >= 0.0f) {
        cf = c0 + 0.5f * tvd_slope_f32(c0 - cm1, c1 - c0, lim);
    } else {
        cf = c1 - 0.5f * tvd_slope_f32(c2 - c1, c1 - c0, lim);
    }
    return vf * cf - df * (c1 - c0) * inv_h;
}

typedef struct trans_step_ctx {
    const bm_porous_transport_desc *d;
    const float *c_cur;
    const float *c_base; // NULL for Euler/stage 1; c^n for SSP-RK2 stage 2
    const float *vx_in, *vy_in, *vz_in, *src_in;
    float *c_dst;
    uint32_t z_lo, z_hi;
    float dxx0, dyy0, dzz0;
    _Atomic int err;
} trans_step_ctx;

static void trans_step_worker(void *vctx, uint32_t ch, uint32_t chunks)
{
    trans_step_ctx *tc = (trans_step_ctx *)vctx;
    const bm_porous_transport_desc *d = tc->d;
    const uint32_t nx = d->nx, ny = d->ny, nz = d->nz;
    const size_t sxy = (size_t)nx * ny;
    const uint32_t tot_rows = (tc->z_hi - tc->z_lo) * ny;
    const uint32_t r0 = (uint32_t)(((uint64_t)tot_rows * ch) / chunks);
    const uint32_t r1 = (uint32_t)(((uint64_t)tot_rows * (ch + 1u)) / chunks);

    const float idx_x = 1.0f / d->dx, idx_y = 1.0f / d->dy,
                idx_z = 1.0f / d->dz;
    const float dt = d->dt;
    const float dt_dec = dt * d->decay_lambda;
    const int unif_v = (tc->vx_in == NULL);
    const bm_porous_tvd_limiter lim = d->limiter;
    const bm_porous_trans_bc bc = d->bc;
    const float *c = tc->c_cur;

    for (uint32_t gr = r0; gr < r1; gr++) {
        const uint32_t k = tc->z_lo + gr / ny;
        const uint32_t j = gr % ny;
        const size_t row = (size_t)k * sxy + (size_t)j * nx;
        const int ki = (int)k, ji = (int)j;
        for (uint32_t i = 0u; i < nx; i++) {
            const size_t id = row + i;
            const int ii = (int)i;
            const float c0 = c[id];

            float vx_l = d->vx0, vx_r = d->vx0;
            float vy_l = d->vy0, vy_r = d->vy0;
            float vz_l = d->vz0, vz_r = d->vz0;
            float dxx_l = tc->dxx0, dxx_r = tc->dxx0;
            float dyy_l = tc->dyy0, dyy_r = tc->dyy0;
            float dzz_l = tc->dzz0, dzz_r = tc->dzz0;
            if (!unif_v) {
                const float vxc = tc->vx_in[id], vyc = tc->vy_in[id],
                            vzc = tc->vz_in[id];
                const int im =
                    (i > 0u) ? (int)i - 1
                             : (bc == BM_POROUS_TRANS_PERIODIC ? (int)nx - 1 : 0);
                const int ip =
                    (i + 1u < nx) ? (int)i + 1
                                  : (bc == BM_POROUS_TRANS_PERIODIC ? 0
                                                                    : (int)nx - 1);
                const int jm =
                    (j > 0u) ? (int)j - 1
                             : (bc == BM_POROUS_TRANS_PERIODIC ? (int)ny - 1 : 0);
                const int jp =
                    (j + 1u < ny) ? (int)j + 1
                                  : (bc == BM_POROUS_TRANS_PERIODIC ? 0
                                                                    : (int)ny - 1);
                const int km =
                    (k > 0u) ? (int)k - 1
                             : (bc == BM_POROUS_TRANS_PERIODIC ? (int)nz - 1 : 0);
                const int kp =
                    (k + 1u < nz) ? (int)k + 1
                                  : (bc == BM_POROUS_TRANS_PERIODIC ? 0
                                                                    : (int)nz - 1);
                const size_t id_xm = (size_t)k * sxy + (size_t)j * nx + (size_t)im;
                const size_t id_xp = (size_t)k * sxy + (size_t)j * nx + (size_t)ip;
                const size_t id_ym = (size_t)k * sxy + (size_t)jm * nx + i;
                const size_t id_yp = (size_t)k * sxy + (size_t)jp * nx + i;
                const size_t id_zm = (size_t)km * sxy + (size_t)j * nx + i;
                const size_t id_zp = (size_t)kp * sxy + (size_t)j * nx + i;

                vx_l = 0.5f * (tc->vx_in[id_xm] + vxc);
                vx_r = 0.5f * (vxc + tc->vx_in[id_xp]);
                vy_l = 0.5f * (tc->vy_in[id_ym] + vyc);
                vy_r = 0.5f * (vyc + tc->vy_in[id_yp]);
                vz_l = 0.5f * (tc->vz_in[id_zm] + vzc);
                vz_r = 0.5f * (vzc + tc->vz_in[id_zp]);

                float t0, t1;
                disp_tensor_f32(d, vx_l, 0.5f * (tc->vy_in[id_xm] + vyc),
                                0.5f * (tc->vz_in[id_xm] + vzc), &dxx_l, &t0,
                                &t1);
                disp_tensor_f32(d, vx_r, 0.5f * (vyc + tc->vy_in[id_xp]),
                                0.5f * (vzc + tc->vz_in[id_xp]), &dxx_r, &t0,
                                &t1);
                disp_tensor_f32(d, 0.5f * (tc->vx_in[id_ym] + vxc), vy_l,
                                0.5f * (tc->vz_in[id_ym] + vzc), &t0, &dyy_l,
                                &t1);
                disp_tensor_f32(d, 0.5f * (vxc + tc->vx_in[id_yp]), vy_r,
                                0.5f * (vzc + tc->vz_in[id_yp]), &t0, &dyy_r,
                                &t1);
                disp_tensor_f32(d, 0.5f * (tc->vx_in[id_zm] + vxc),
                                0.5f * (tc->vy_in[id_zm] + vyc), vz_l, &t0, &t1,
                                &dzz_l);
                disp_tensor_f32(d, 0.5f * (vxc + tc->vx_in[id_zp]),
                                0.5f * (vyc + tc->vy_in[id_zp]), vz_r, &t0, &t1,
                                &dzz_r);
            }

            // X-faces
            float fx_l = 0.0f, fx_r = 0.0f;
            if (i == 0u && bc == BM_POROUS_TRANS_CLOSED) {
                fx_l = 0.0f;
            } else if (i == 0u && bc == BM_POROUS_TRANS_INLET_X) {
                const float c_in_v = vx_l >= 0.0f ? d->c_inlet : c0;
                fx_l = vx_l * c_in_v -
                       2.0f * dxx_l * (c0 - d->c_inlet) * idx_x;
            } else {
                const float cm2 =
                    trans_get_c(c, ii - 2, ji, ki, nx, ny, nz, bc, d->c_inlet);
                const float cm1 =
                    trans_get_c(c, ii - 1, ji, ki, nx, ny, nz, bc, d->c_inlet);
                const float cp1 =
                    trans_get_c(c, ii + 1, ji, ki, nx, ny, nz, bc, d->c_inlet);
                fx_l = trans_face_flux(cm2, cm1, c0, cp1, vx_l, dxx_l, idx_x,
                                       lim);
            }
            if (i + 1u == nx && bc == BM_POROUS_TRANS_CLOSED) {
                fx_r = 0.0f;
            } else if (i + 1u == nx && bc == BM_POROUS_TRANS_INLET_X) {
                fx_r = vx_r >= 0.0f ? (vx_r * c0) : 0.0f;
            } else {
                const float cm1 =
                    trans_get_c(c, ii - 1, ji, ki, nx, ny, nz, bc, d->c_inlet);
                const float cp1 =
                    trans_get_c(c, ii + 1, ji, ki, nx, ny, nz, bc, d->c_inlet);
                const float cp2 =
                    trans_get_c(c, ii + 2, ji, ki, nx, ny, nz, bc, d->c_inlet);
                fx_r = trans_face_flux(cm1, c0, cp1, cp2, vx_r, dxx_r, idx_x,
                                       lim);
            }

            // Y-faces
            float fy_l = 0.0f, fy_r = 0.0f;
            if (ny > 1u) {
                if (j > 0u || bc == BM_POROUS_TRANS_PERIODIC) {
                    const float cm2 = trans_get_c(c, ii, ji - 2, ki, nx, ny, nz,
                                                  bc, d->c_inlet);
                    const float cm1 = trans_get_c(c, ii, ji - 1, ki, nx, ny, nz,
                                                  bc, d->c_inlet);
                    const float cp1 = trans_get_c(c, ii, ji + 1, ki, nx, ny, nz,
                                                  bc, d->c_inlet);
                    fy_l = trans_face_flux(cm2, cm1, c0, cp1, vy_l, dyy_l,
                                           idx_y, lim);
                }
                if (j + 1u < ny || bc == BM_POROUS_TRANS_PERIODIC) {
                    const float cm1 = trans_get_c(c, ii, ji - 1, ki, nx, ny, nz,
                                                  bc, d->c_inlet);
                    const float cp1 = trans_get_c(c, ii, ji + 1, ki, nx, ny, nz,
                                                  bc, d->c_inlet);
                    const float cp2 = trans_get_c(c, ii, ji + 2, ki, nx, ny, nz,
                                                  bc, d->c_inlet);
                    fy_r = trans_face_flux(cm1, c0, cp1, cp2, vy_r, dyy_r,
                                           idx_y, lim);
                }
            }

            // Z-faces
            float fz_l = 0.0f, fz_r = 0.0f;
            if (nz > 1u) {
                if (k > 0u || bc == BM_POROUS_TRANS_PERIODIC) {
                    const float cm2 = trans_get_c(c, ii, ji, ki - 2, nx, ny, nz,
                                                  bc, d->c_inlet);
                    const float cm1 = trans_get_c(c, ii, ji, ki - 1, nx, ny, nz,
                                                  bc, d->c_inlet);
                    const float cp1 = trans_get_c(c, ii, ji, ki + 1, nx, ny, nz,
                                                  bc, d->c_inlet);
                    fz_l = trans_face_flux(cm2, cm1, c0, cp1, vz_l, dzz_l,
                                           idx_z, lim);
                }
                if (k + 1u < nz || bc == BM_POROUS_TRANS_PERIODIC) {
                    const float cm1 = trans_get_c(c, ii, ji, ki - 1, nx, ny, nz,
                                                  bc, d->c_inlet);
                    const float cp1 = trans_get_c(c, ii, ji, ki + 1, nx, ny, nz,
                                                  bc, d->c_inlet);
                    const float cp2 = trans_get_c(c, ii, ji, ki + 2, nx, ny, nz,
                                                  bc, d->c_inlet);
                    fz_r = trans_face_flux(cm1, c0, cp1, cp2, vz_r, dzz_r,
                                           idx_z, lim);
                }
            }

            const float div_f = (fx_r - fx_l) * idx_x + (fy_r - fy_l) * idx_y +
                                (fz_r - fz_l) * idx_z;
            const float src = tc->src_in ? tc->src_in[id] : 0.0f;
            const float m_cur = sorp_mass_of_c(d, c0);
            float m_upd = m_cur + dt * (src - div_f);
            if (!isfinite(m_upd)) {
                atomic_record_err(&tc->err, BM_ERR_NONFINITE);
                return;
            }
            float c_new;
            if (tc->c_base == NULL) {
                c_new = sorp_c_of_mass(d, m_upd, dt_dec);
            } else {
                const float m_b = sorp_mass_of_c(d, tc->c_base[id]);
                // Implicit decay applied conservatively on final convex blend:
                const float m_blend = 0.5f * m_b + 0.5f * m_upd;
                c_new = sorp_c_of_mass(d, m_blend, 0.5f * dt_dec);
            }
            if (!isfinite(c_new)) {
                atomic_record_err(&tc->err, BM_ERR_NONFINITE);
                return;
            }
            if (c_new < 0.0f) c_new = 0.0f;
            tc->c_dst[id] = c_new;
        }
    }
}

HIDDEN bm_status bm_porous_validate_transport(
    const bm_porous_transport_desc *d, const float *c_in, const float *vx_in,
    const float *vy_in, const float *vz_in, const float *src_in)
{
    const size_t n = (size_t)d->nx * d->ny * d->nz;
    if (!check_finite_f32(c_in, n) ||
        (vx_in != NULL && (!check_finite_f32(vx_in, n) ||
                           !check_finite_f32(vy_in, n) ||
                           !check_finite_f32(vz_in, n))) ||
        (src_in != NULL && !check_finite_f32(src_in, n))) {
        return BM_ERR_NONFINITE;
    }
    bm_status st = check_pos_f32(c_in, n, 0);
    if (st != BM_OK) return st;
    if (src_in != NULL) {
        st = check_pos_f32(src_in, n, 0);
        if (st != BM_OK) return st;
    }
    return BM_OK;
}

HIDDEN bm_status bm_porous_cpu_transport_step_zrange(
    const bm_porous_transport_desc *d, const float *c_in, const float *vx_in,
    const float *vy_in, const float *vz_in, const float *src_in, float *c_out,
    uint32_t z_lo, uint32_t z_hi, uint32_t threads)
{
    if (z_lo >= z_hi) return BM_OK;
    float dxx0 = 0.0f, dyy0 = 0.0f, dzz0 = 0.0f;
    disp_tensor_f32(d, d->vx0, d->vy0, d->vz0, &dxx0, &dyy0, &dzz0);
    trans_step_ctx ctx = {d,     c_in, NULL, vx_in, vy_in, vz_in, src_in,
                          c_out, z_lo, z_hi, dxx0,  dyy0,  dzz0,  0};
    const uint32_t ch = pick_chunks(threads, (z_hi - z_lo) * d->ny);
    if (ch <= 1u) {
        trans_step_worker(&ctx, 0u, 1u);
    } else {
        bm_pool_run(trans_step_worker, &ctx, threads, ch);
    }
    return (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
}

bm_status bm_cpu_porous_transport_f32(
    const bm_porous_transport_desc *desc, const float *c_in, const float *vx_in,
    const float *vy_in, const float *vz_in, const float *src_in, float *c_out,
    const bm_porous_params *params, bm_porous_info *info)
{
    bm_status st = bm_porous_params_check(params);
    if (st != BM_OK) return st;
    st = bm_porous_transport_desc_check(desc);
    if (st != BM_OK) return st;
    if (c_in == NULL || c_out == NULL) return BM_ERR_ARG;
    const int has_v = (vx_in != NULL || vy_in != NULL || vz_in != NULL);
    if (has_v && (vx_in == NULL || vy_in == NULL || vz_in == NULL)) {
        return BM_ERR_ARG;
    }

    const size_t n = (size_t)desc->nx * desc->ny * desc->nz;
    const size_t nb = n * sizeof(float);
    const ptr_span outs[1] = {{c_out, nb}};
    const ptr_span ins[5] = {{c_in, nb},
                             {vx_in, has_v ? nb : 0u},
                             {vy_in, has_v ? nb : 0u},
                             {vz_in, has_v ? nb : 0u},
                             {src_in, src_in ? nb : 0u}};
    if (check_ptr_overlaps(outs, 1u, ins, 5u)) return BM_ERR_ARG;

    st = bm_porous_validate_transport(desc, c_in, vx_in, vy_in, vz_in, src_in);
    if (st != BM_OK) return st;

    const uint32_t threads =
        resolve_threads(params, (uint64_t)nb * desc->n_steps);
    const int ssprk2 = (desc->flags & BM_POROUS_TRANS_SSPRK2) != 0u;

    float dxx0 = 0.0f, dyy0 = 0.0f, dzz0 = 0.0f;
    disp_tensor_f32(desc, desc->vx0, desc->vy0, desc->vz0, &dxx0, &dyy0, &dzz0);

    float *ping = NULL;
    float *stage = NULL;
    if (desc->n_steps > 1u || ssprk2) {
        ping = (float *)malloc(nb);
        if (ping == NULL) return BM_ERR_MEMORY;
    }
    if (ssprk2) {
        stage = (float *)malloc(nb);
        if (stage == NULL) {
            free(ping);
            return BM_ERR_MEMORY;
        }
    }

    const float *cur = c_in;
    float *dst = (desc->n_steps & 1u) ? c_out : ping;
    if (ssprk2) {
        memcpy(ping, c_in, nb);
        cur = ping;
        dst = c_out;
    }

    for (uint32_t step = 0u; step < desc->n_steps; step++) {
        if (!ssprk2) {
            trans_step_ctx ctx = {desc, cur,  NULL,     vx_in, vy_in,
                                  vz_in, src_in, dst,   0u,    desc->nz,
                                  dxx0,  dyy0,   dzz0,  0};
            const uint32_t ch = pick_chunks(threads, desc->nz * desc->ny);
            if (ch <= 1u) {
                trans_step_worker(&ctx, 0u, 1u);
            } else {
                bm_pool_run(trans_step_worker, &ctx, threads, ch);
            }
            st = (bm_status)atomic_load_explicit(&ctx.err, memory_order_relaxed);
            if (st != BM_OK) break;
            cur = dst;
            dst = (dst == c_out) ? ping : c_out;
        } else {
            // Stage 1: stage = Euler(cur)
            trans_step_ctx c1 = {desc,  cur,    NULL,  vx_in, vy_in,
                                 vz_in, src_in, stage, 0u,    desc->nz,
                                 dxx0,  dyy0,   dzz0,  0};
            const uint32_t ch = pick_chunks(threads, desc->nz * desc->ny);
            if (ch <= 1u) {
                trans_step_worker(&c1, 0u, 1u);
            } else {
                bm_pool_run(trans_step_worker, &c1, threads, ch);
            }
            st = (bm_status)atomic_load_explicit(&c1.err, memory_order_relaxed);
            if (st != BM_OK) break;

            // Stage 2: dst = 0.5 * M(cur) + 0.5 * M_euler(stage)
            trans_step_ctx c2 = {desc,  stage,  cur,  vx_in, vy_in,
                                 vz_in, src_in, dst,  0u,    desc->nz,
                                 dxx0,  dyy0,   dzz0, 0};
            if (ch <= 1u) {
                trans_step_worker(&c2, 0u, 1u);
            } else {
                bm_pool_run(trans_step_worker, &c2, threads, ch);
            }
            st = (bm_status)atomic_load_explicit(&c2.err, memory_order_relaxed);
            if (st != BM_OK) break;

            if (step + 1u < desc->n_steps) {
                memcpy(ping, dst, nb);
                cur = ping;
            }
        }
    }

    free(stage);
    free(ping);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint64_t)n * desc->n_steps;
        const double vol = (double)desc->dx * desc->dy * desc->dz;
        double mass = 0.0, mn = DBL_MAX, mx = -DBL_MAX;
        for (size_t i = 0u; i < n; i++) {
            const float cv = c_out[i];
            mass += (double)sorp_mass_of_c(desc, cv) * vol;
            if ((double)cv < mn) mn = (double)cv;
            if ((double)cv > mx) mx = (double)cv;
        }
        info->solute_mass_total = mass;
        info->min_conc = mn;
        info->max_conc = mx;
        vec_rms_peak(c_out, n, &info->output_rms, &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Batched Peaceman Wellbore Productivity & ES-MDA History Matching
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_porous_peaceman_r0_coeff(const float *geom7, float mu,
                                             float *r0_out, float *cw_out)
{
    for (int i = 0; i < 7; i++) {
        if (!isfinite(geom7[i])) return BM_ERR_NONFINITE;
    }
    const float dx = geom7[0], dy = geom7[1], dz = geom7[2];
    const float aniso = geom7[3], rw = geom7[4], skin = geom7[5], dp = geom7[6];
    if (dx <= 0.0f || dy <= 0.0f || dz <= 0.0f || aniso <= 0.0f || rw <= 0.0f) {
        return BM_ERR_RANGE;
    }
    const float sa = sqrtf(aniso);
    const float qa = sqrtf(sa);
    const float hm = dx > dy ? dx : dy;
    const float rx = dx / hm, ry = dy / hm;
    const float num = hm * sqrtf(sa * rx * rx + (ry * ry) / sa);
    const float den = qa + 1.0f / qa;
    const float r0 = 0.28f * (num / den);
    if (!isfinite(r0) || r0 <= 0.0f) return BM_ERR_RANGE;
    const float denom_w = logf(r0 / rw) + skin;
    if (!isfinite(denom_w) || denom_w <= 0.0f) return BM_ERR_RANGE;
    const float cw =
        ((2.0f * (float)POROUS_PI * sa * dz * dp) / mu) / denom_w;
    if (!isfinite(cw)) return BM_ERR_RANGE;
    if (r0_out) *r0_out = r0;
    if (cw_out) *cw_out = cw;
    return BM_OK;
}

HIDDEN bm_status bm_porous_validate_esmda_range(
    const bm_porous_esmda_desc *d, const float *m_in, const float *d_obs,
    const float *obs_std, const float *alpha, const uint32_t *well_cell,
    const float *well_geom, const float *obs_mat, uint32_t b_lo, uint32_t b_hi)
{
    const size_t mn = (size_t)d->n_params * d->n_ens;
    const size_t b_cnt = (size_t)(b_hi - b_lo);
    if (!check_finite_f32(m_in + (size_t)b_lo * mn, b_cnt * mn) ||
        !check_finite_f32(d_obs + (size_t)b_lo * d->n_obs, b_cnt * d->n_obs) ||
        !check_finite_f32(obs_std + (size_t)b_lo * d->n_obs,
                          b_cnt * d->n_obs) ||
        (alpha != NULL && !check_finite_f32(alpha, d->n_assim))) {
        return BM_ERR_NONFINITE;
    }
    if (d->obs_mode == BM_POROUS_ESMDA_PEACEMAN) {
        if (!check_finite_f32(well_geom,
                              (size_t)d->n_obs * BM_POROUS_WELL_GEOM_STRIDE)) {
            return BM_ERR_NONFINITE;
        }
    } else {
        if (!check_finite_f32(obs_mat, (size_t)d->n_obs * d->n_params)) {
            return BM_ERR_NONFINITE;
        }
    }

    // Range checks strictly after all finiteness checks (NONFINITE > RANGE).
    bm_status st =
        check_pos_f32(obs_std + (size_t)b_lo * d->n_obs, b_cnt * d->n_obs, 1);
    if (st != BM_OK) return st;
    if (alpha != NULL) {
        st = check_pos_f32(alpha, d->n_assim, 1);
        if (st != BM_OK) return st;
    }
    if (d->obs_mode == BM_POROUS_ESMDA_PEACEMAN) {
        for (uint32_t w = 0u; w < d->n_obs; w++) {
            if (well_cell[w] >= d->n_params) return BM_ERR_RANGE;
            st = bm_porous_peaceman_r0_coeff(
                well_geom + (size_t)w * BM_POROUS_WELL_GEOM_STRIDE, d->mu, NULL,
                NULL);
            if (st != BM_OK) return st;
        }
    }
    return BM_OK;
}

// Dense float32 row-major GEMM: C[m, n] = alpha * A[m, k] * B[k, n] + beta * C.
// Uses baremetal bm_sme_sgemm when available, pure NEON fallback otherwise.
static bm_status porous_gemm_f32(uint32_t m, uint32_t n, uint32_t k,
                                 const float *a, const float *b, float *c,
                                 float alpha, float beta, uint32_t threads,
                                 float *tmp_c)
{
    if (bm_sme_present() && (uint64_t)m * n * k >= 32768ull) {
        float *dst = (beta == 0.0f && alpha == 1.0f) ? c : tmp_c;
        bm_status st = bm_sme_sgemm(m, n, k, a, b, dst, threads);
        if (st != BM_OK) return st;
        if (dst != c) {
            const size_t tot = (size_t)m * n;
            const float32x4_t va = vdupq_n_f32(alpha);
            const float32x4_t vb = vdupq_n_f32(beta);
            size_t i = 0u;
            if (beta == 0.0f) {
                for (; i + 4u <= tot; i += 4u) {
                    vst1q_f32(c + i, vmulq_f32(va, vld1q_f32(dst + i)));
                }
                for (; i < tot; i++) c[i] = alpha * dst[i];
            } else {
                for (; i + 4u <= tot; i += 4u) {
                    vst1q_f32(c + i,
                              vaddq_f32(vmulq_f32(vb, vld1q_f32(c + i)),
                                        vmulq_f32(va, vld1q_f32(dst + i))));
                }
                for (; i < tot; i++) c[i] = beta * c[i] + alpha * dst[i];
            }
        }
        return BM_OK;
    }
    for (uint32_t i = 0u; i < m; i++) {
        float *ci = c + (size_t)i * n;
        if (beta == 0.0f) {
            memset(ci, 0, (size_t)n * sizeof(float));
        } else if (beta != 1.0f) {
            for (uint32_t j = 0u; j < n; j++) ci[j] *= beta;
        }
        const float *ai = a + (size_t)i * k;
        for (uint32_t p = 0u; p < k; p++) {
            const float av = alpha * ai[p];
            const float *bp = b + (size_t)p * n;
            uint32_t j = 0u;
            const float32x4_t vav = vdupq_n_f32(av);
            for (; j + 4u <= n; j += 4u) {
                vst1q_f32(ci + j,
                          vaddq_f32(vld1q_f32(ci + j),
                                    vmulq_f32(vav, vld1q_f32(bp + j))));
            }
            for (; j < n; j++) ci[j] += av * bp[j];
        }
    }
    return BM_OK;
}

// Lower-triangular Cholesky L * L^T = S (in-place in S[n, n]) using direct
// division and strict SPD checks.
static bm_status chol_factor_f32(float *s, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double sum = (double)s[(size_t)i * n + j];
            for (uint32_t k = 0u; k < j; k++) {
                sum -= (double)s[(size_t)i * n + k] *
                       (double)s[(size_t)j * n + k];
            }
            if (i == j) {
                if (!isfinite(sum) || sum <= 0.0) return BM_ERR_RANGE;
                s[(size_t)i * n + i] = (float)sqrt(sum);
            } else {
                const float ljj = s[(size_t)j * n + j];
                s[(size_t)i * n + j] = (float)(sum / (double)ljj);
            }
        }
        for (uint32_t j = i + 1u; j < n; j++) s[(size_t)i * n + j] = 0.0f;
    }
    return BM_OK;
}

// Solves L * L^T * X = Y where L is [n, n] lower-triangular and X, Y are [n, nrhs].
static void chol_solve_f32(const float *l, const float *y, float *x, uint32_t n,
                           uint32_t nrhs)
{
    // Forward: L * Z = Y
    for (uint32_t i = 0u; i < n; i++) {
        const float lii = l[(size_t)i * n + i];
        for (uint32_t e = 0u; e < nrhs; e++) {
            double sum = (double)y[(size_t)i * nrhs + e];
            for (uint32_t k = 0u; k < i; k++) {
                sum -= (double)l[(size_t)i * n + k] *
                       (double)x[(size_t)k * nrhs + e];
            }
            x[(size_t)i * nrhs + e] = (float)(sum / (double)lii);
        }
    }
    // Backward: L^T * X = Z
    for (int i = (int)n - 1; i >= 0; i--) {
        const uint32_t ui = (uint32_t)i;
        const float lii = l[(size_t)ui * n + ui];
        for (uint32_t e = 0u; e < nrhs; e++) {
            double sum = (double)x[(size_t)ui * nrhs + e];
            for (uint32_t k = ui + 1u; k < n; k++) {
                sum -= (double)l[(size_t)k * n + ui] *
                       (double)x[(size_t)k * nrhs + e];
            }
            x[(size_t)ui * nrhs + e] = (float)(sum / (double)lii);
        }
    }
}

// Exact-covariance perturbation conditioning: center E, orthogonalize against
// dM rows when M + Nd + 1 < Ne, and whiten to exact (1/(Ne-1)) E E^T = I.
static bm_status esmda_condition_perturb(float *e_mat, const float *dm,
                                         uint32_t m, uint32_t nd, uint32_t ne)
{
    // 1. Zero row means
    for (uint32_t j = 0u; j < nd; j++) {
        float *ej = e_mat + (size_t)j * ne;
        double mean = 0.0;
        for (uint32_t e = 0u; e < ne; e++) mean += (double)ej[e];
        mean /= (double)ne;
        for (uint32_t e = 0u; e < ne; e++) ej[e] = (float)((double)ej[e] - mean);
    }

    // 2. Orthogonalize E against row-space of dM when subspace fits
    if (m + nd + 1u < ne) {
        float *q = (float *)malloc((size_t)m * ne * sizeof(float));
        if (q == NULL) return BM_ERR_MEMORY;
        uint32_t rank = 0u;
        for (uint32_t r = 0u; r < m; r++) {
            float *qr = q + (size_t)rank * ne;
            memcpy(qr, dm + (size_t)r * ne, (size_t)ne * sizeof(float));
            // Two-pass Modified Gram-Schmidt for full float32 orthogonality
            for (int pass = 0; pass < 2; pass++) {
                for (uint32_t p = 0u; p < rank; p++) {
                    const float *qp = q + (size_t)p * ne;
                    const double dot = vec_dot_neon(qr, qp, ne);
                    for (uint32_t e = 0u; e < ne; e++) {
                        qr[e] = (float)((double)qr[e] - dot * (double)qp[e]);
                    }
                }
            }
            const double nrm = sqrt(vec_dot_neon(qr, qr, ne));
            if (nrm > 1e-12) {
                for (uint32_t e = 0u; e < ne; e++) {
                    qr[e] = (float)((double)qr[e] / nrm);
                }
                rank++;
            }
        }
        for (uint32_t j = 0u; j < nd; j++) {
            float *ej = e_mat + (size_t)j * ne;
            for (int pass = 0; pass < 2; pass++) {
                for (uint32_t p = 0u; p < rank; p++) {
                    const float *qp = q + (size_t)p * ne;
                    const double dot = vec_dot_neon(ej, qp, ne);
                    for (uint32_t e = 0u; e < ne; e++) {
                        ej[e] = (float)((double)ej[e] - dot * (double)qp[e]);
                    }
                }
            }
            // Re-center
            double mean = 0.0;
            for (uint32_t e = 0u; e < ne; e++) mean += (double)ej[e];
            mean /= (double)ne;
            for (uint32_t e = 0u; e < ne; e++) {
                ej[e] = (float)((double)ej[e] - mean);
            }
        }
        free(q);
    }

    // 3. Whiten: C_E = (1/(Ne-1)) E E^T = L L^T -> E <- L^{-1} E
    float *ce = (float *)malloc((size_t)nd * nd * sizeof(float));
    if (ce == NULL) return BM_ERR_MEMORY;
    const double inv_nm1 = 1.0 / (double)(ne - 1u);
    for (uint32_t i = 0u; i < nd; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            const double d =
                vec_dot_neon(e_mat + (size_t)i * ne, e_mat + (size_t)j * ne, ne) *
                inv_nm1;
            ce[(size_t)i * nd + j] = (float)d;
            ce[(size_t)j * nd + i] = (float)d;
        }
    }
    bm_status st = chol_factor_f32(ce, nd);
    if (st != BM_OK) {
        free(ce);
        return st;
    }
    for (uint32_t i = 0u; i < nd; i++) {
        const float lii = ce[(size_t)i * nd + i];
        for (uint32_t e = 0u; e < ne; e++) {
            double sum = (double)e_mat[(size_t)i * ne + e];
            for (uint32_t k = 0u; k < i; k++) {
                sum -= (double)ce[(size_t)i * nd + k] *
                       (double)e_mat[(size_t)k * ne + e];
            }
            e_mat[(size_t)i * ne + e] = (float)(sum / (double)lii);
        }
    }
    free(ce);
    return BM_OK;
}

static bm_status esmda_eval_df(const bm_porous_esmda_desc *d,
                               const float *m_cur, const uint32_t *well_cell,
                               const float *cw, const float *obs_mat,
                               float *df_out, uint32_t threads, float *tmp_df)
{
    const uint32_t M = d->n_params, Ne = d->n_ens, Nd = d->n_obs;
    if (d->obs_mode == BM_POROUS_ESMDA_PEACEMAN) {
        for (uint32_t w = 0u; w < Nd; w++) {
            const float *mw = m_cur + (size_t)well_cell[w] * Ne;
            float *dw = df_out + (size_t)w * Ne;
            const float fac = cw[w] * d->k_ref;
            for (uint32_t e = 0u; e < Ne; e++) {
                const float v = fac * expf(mw[e]);
                if (!isfinite(v)) return BM_ERR_RANGE;
                dw[e] = v;
            }
        }
        return BM_OK;
    }
    bm_status st = porous_gemm_f32(Nd, Ne, M, obs_mat, m_cur, df_out, 1.0f,
                                   0.0f, threads, tmp_df);
    if (st != BM_OK) return st;
    if (!check_finite_f32(df_out, (size_t)Nd * Ne)) return BM_ERR_RANGE;
    return BM_OK;
}

static double esmda_mean_misfit(const float *df, const float *d_obs,
                                const float *obs_std, uint32_t nd, uint32_t ne)
{
    double mis = 0.0;
    for (uint32_t j = 0u; j < nd; j++) {
        const float *dj = df + (size_t)j * ne;
        double dm = 0.0;
        for (uint32_t e = 0u; e < ne; e++) dm += (double)dj[e];
        dm /= (double)ne;
        const double z = (dm - (double)d_obs[j]) / (double)obs_std[j];
        mis += z * z;
    }
    return mis / (double)nd;
}

typedef struct esmda_batch_ctx {
    const bm_porous_esmda_desc *d;
    const float *m_in, *d_obs, *obs_std, *alpha;
    const uint32_t *well_cell;
    const float *obs_mat;
    const float *cw_arr;
    float *m_out, *d_out, *misfit_out;
    uint32_t b_lo, b_hi, gemm_t;
    int want_post;
    double prior_sum[BM_POOL_MAX_CHUNKS];
    double post_sum[BM_POOL_MAX_CHUNKS];
    _Atomic int err;
} esmda_batch_ctx;

static void esmda_batch_worker(void *vctx, uint32_t ch, uint32_t chunks)
{
    esmda_batch_ctx *ec = (esmda_batch_ctx *)vctx;
    const bm_porous_esmda_desc *d = ec->d;
    const uint32_t b_cnt = ec->b_hi - ec->b_lo;
    const uint32_t b0 =
        ec->b_lo + (uint32_t)(((uint64_t)b_cnt * ch) / chunks);
    const uint32_t b1 =
        ec->b_lo + (uint32_t)(((uint64_t)b_cnt * (ch + 1u)) / chunks);
    if (b0 >= b1) return;

    const uint32_t M = d->n_params, Ne = d->n_ens, Nd = d->n_obs,
                   Na = d->n_assim;
    const size_t mn = (size_t)M * Ne;
    const size_t nd_ne = (size_t)Nd * Ne;
    const int exact_cov = (d->flags & BM_POROUS_ESMDA_EXACT_COV) != 0u;
    const int need_full_dm = (exact_cov && M + Nd + 1u < Ne);
    const uint32_t m_blk = (!need_full_dm && M > 256u) ? 256u : M;
    const size_t blk_mn = (size_t)m_blk * Ne;
    const size_t blk_mnd = (size_t)m_blk * Nd;

    size_t tmp_sz = blk_mn > blk_mnd ? blk_mn : blk_mnd;
    if (nd_ne > tmp_sz) tmp_sz = nd_ne;
    const size_t ws_floats =
        blk_mn + tmp_sz + blk_mnd + 6u * nd_ne + (size_t)Nd * Nd;
    float *ws = (float *)malloc(ws_floats * sizeof(float));
    if (ws == NULL) {
        atomic_record_err(&ec->err, BM_ERR_MEMORY);
        return;
    }
    float *dm = ws;
    float *tmp_c = dm + blk_mn;
    float *cmd = tmp_c + tmp_sz;
    float *df = cmd + blk_mnd;
    float *dd = df + nd_ne;
    float *ddt = dd + nd_ne;
    float *eps = ddt + nd_ne;
    float *y_mat = eps + nd_ne;
    float *x_mat = y_mat + nd_ne;
    float *s_mat = x_mat + nd_ne;

    const float inv_nm1 = 1.0f / (float)(Ne - 1u);
    double sum_prior = 0.0, sum_post = 0.0;
    bm_status st = BM_OK;

    for (uint32_t b = b0; b < b1; b++) {
        if (atomic_load_explicit(&ec->err, memory_order_relaxed) != BM_OK) {
            break;
        }
        const float *mb_in = ec->m_in + (size_t)b * mn;
        float *mb_out = ec->m_out + (size_t)b * mn;
        const float *obs_b = ec->d_obs + (size_t)b * Nd;
        const float *std_b = ec->obs_std + (size_t)b * Nd;
        float *mis_b =
            ec->misfit_out ? (ec->misfit_out + (size_t)b * (Na + 1u)) : NULL;

        memcpy(mb_out, mb_in, mn * sizeof(float));

        for (uint32_t k = 0u; k < Na; k++) {
            const float ak = ec->alpha ? ec->alpha[k] : (float)Na;
            const float sq_ak = sqrtf(ak);

            st = esmda_eval_df(d, mb_out, ec->well_cell, ec->cw_arr,
                               ec->obs_mat, df, ec->gemm_t, tmp_c);
            if (st != BM_OK) goto worker_fail;

            const double mk = esmda_mean_misfit(df, obs_b, std_b, Nd, Ne);
            if (k == 0u) sum_prior += mk;
            if (mis_b != NULL) mis_b[k] = (float)mk;

            if (need_full_dm) {
                for (uint32_t i = 0u; i < M; i++) {
                    const float *mi = mb_out + (size_t)i * Ne;
                    float *dmi = dm + (size_t)i * Ne;
                    double sm = 0.0;
                    for (uint32_t e = 0u; e < Ne; e++) sm += (double)mi[e];
                    const float mu_i = (float)(sm / (double)Ne);
                    uint32_t e = 0u;
                    const float32x4_t vmu = vdupq_n_f32(mu_i);
                    for (; e + 4u <= Ne; e += 4u) {
                        vst1q_f32(dmi + e, vsubq_f32(vld1q_f32(mi + e), vmu));
                    }
                    for (; e < Ne; e++) dmi[e] = mi[e] - mu_i;
                }
            }
            for (uint32_t j = 0u; j < Nd; j++) {
                const float *dj = df + (size_t)j * Ne;
                float *ddj = dd + (size_t)j * Ne;
                double sm = 0.0;
                for (uint32_t e = 0u; e < Ne; e++) sm += (double)dj[e];
                const float mu_j = (float)(sm / (double)Ne);
                for (uint32_t e = 0u; e < Ne; e++) {
                    const float v = dj[e] - mu_j;
                    ddj[e] = v;
                    ddt[(size_t)e * Nd + j] = v;
                }
            }

            const size_t n_quads = (nd_ne + 3u) >> 2u;
            for (size_t q = 0u; q < n_quads; q++) {
                float z4[4];
                philox_normal4(b, k, (uint32_t)q, 0u, d->seed_lo, d->seed_hi,
                               z4);
                const size_t base = q << 2u;
                for (size_t t = 0u; t < 4u && base + t < nd_ne; t++) {
                    eps[base + t] = z4[t];
                }
            }
            if (exact_cov) {
                st = esmda_condition_perturb(eps, dm, M, Nd, Ne);
                if (st != BM_OK) goto worker_fail;
            }

            for (uint32_t i = 0u; i < Nd; i++) {
                for (uint32_t j = 0u; j <= i; j++) {
                    double dot = vec_dot_neon(dd + (size_t)i * Ne,
                                              dd + (size_t)j * Ne, Ne) *
                                 (double)inv_nm1;
                    if (i == j) {
                        const double sd = (double)std_b[i];
                        dot += (double)ak * sd * sd;
                    }
                    s_mat[(size_t)i * Nd + j] = (float)dot;
                    s_mat[(size_t)j * Nd + i] = (float)dot;
                }
            }
            st = chol_factor_f32(s_mat, Nd);
            if (st != BM_OK) goto worker_fail;

            for (uint32_t j = 0u; j < Nd; j++) {
                const float ob = obs_b[j];
                const float sc_n = sq_ak * std_b[j];
                const float *ej = eps + (size_t)j * Ne;
                const float *dfj = df + (size_t)j * Ne;
                float *yj = y_mat + (size_t)j * Ne;
                for (uint32_t e = 0u; e < Ne; e++) {
                    yj[e] = ob + sc_n * ej[e] - dfj[e];
                }
            }
            chol_solve_f32(s_mat, y_mat, x_mat, Nd, Ne);
            if (!check_finite_f32(x_mat, nd_ne)) {
                st = BM_ERR_RANGE;
                goto worker_fail;
            }

            // L2-cache-resident row-strip Kalman update: M_out += C_MD * X
            for (uint32_t r0 = 0u; r0 < M; r0 += m_blk) {
                const uint32_t mr = (r0 + m_blk <= M) ? m_blk : (M - r0);
                float *mb_strip = mb_out + (size_t)r0 * Ne;
                if (!need_full_dm) {
                    for (uint32_t i = 0u; i < mr; i++) {
                        const float *mi = mb_strip + (size_t)i * Ne;
                        float *dmi = dm + (size_t)i * Ne;
                        float32x4_t vs = vdupq_n_f32(0.0f);
                        uint32_t e = 0u;
                        for (; e + 4u <= Ne; e += 4u) {
                            vs = vaddq_f32(vs, vld1q_f32(mi + e));
                        }
                        float sm = vaddvq_f32(vs);
                        for (; e < Ne; e++) sm += mi[e];
                        const float mu_i = sm / (float)Ne;
                        const float32x4_t vmu = vdupq_n_f32(mu_i);
                        e = 0u;
                        for (; e + 4u <= Ne; e += 4u) {
                            vst1q_f32(dmi + e,
                                      vsubq_f32(vld1q_f32(mi + e), vmu));
                        }
                        for (; e < Ne; e++) dmi[e] = mi[e] - mu_i;
                    }
                }
                st = porous_gemm_f32(mr, Nd, Ne, dm, ddt, cmd, inv_nm1, 0.0f,
                                     ec->gemm_t, tmp_c);
                if (st != BM_OK) goto worker_fail;
                st = porous_gemm_f32(mr, Ne, Nd, cmd, x_mat, mb_strip, 1.0f,
                                     1.0f, ec->gemm_t, tmp_c);
                if (st != BM_OK) goto worker_fail;
                if (!check_finite_f32(mb_strip, (size_t)mr * Ne)) {
                    st = BM_ERR_RANGE;
                    goto worker_fail;
                }
            }
        }

        if (ec->d_out != NULL || mis_b != NULL || ec->want_post) {
            float *df_dst = ec->d_out ? (ec->d_out + (size_t)b * nd_ne) : df;
            st = esmda_eval_df(d, mb_out, ec->well_cell, ec->cw_arr,
                               ec->obs_mat, df_dst, ec->gemm_t, tmp_c);
            if (st != BM_OK) goto worker_fail;
            const double mp = esmda_mean_misfit(df_dst, obs_b, std_b, Nd, Ne);
            sum_post += mp;
            if (mis_b != NULL) mis_b[Na] = (float)mp;
        }
    }

    ec->prior_sum[ch] = sum_prior;
    ec->post_sum[ch] = sum_post;
    free(ws);
    return;

worker_fail:
    free(ws);
    atomic_record_err(&ec->err, st);
}

HIDDEN bm_status bm_porous_cpu_esmda_range(
    const bm_porous_esmda_desc *d, const float *m_in, const float *d_obs,
    const float *obs_std, const float *alpha, const uint32_t *well_cell,
    const float *well_geom, const float *obs_mat, float *m_out, float *d_out,
    float *r0_out, float *misfit_out, uint32_t b_lo, uint32_t b_hi,
    uint32_t threads, double *prior_mis_out, double *post_mis_out)
{
    bm_status st = bm_porous_validate_esmda_range(
        d, m_in, d_obs, obs_std, alpha, well_cell, well_geom, obs_mat, b_lo,
        b_hi);
    if (st != BM_OK) return st;

    const uint32_t Nd = d->n_obs;
    float cw_arr[BM_POROUS_MAX_ESMDA_OBS];
    float r0_arr[BM_POROUS_MAX_ESMDA_OBS];
    if (d->obs_mode == BM_POROUS_ESMDA_PEACEMAN) {
        for (uint32_t w = 0u; w < Nd; w++) {
            st = bm_porous_peaceman_r0_coeff(
                well_geom + (size_t)w * BM_POROUS_WELL_GEOM_STRIDE, d->mu,
                &r0_arr[w], &cw_arr[w]);
            if (st != BM_OK) return st;
        }
        if (r0_out != NULL && b_lo == 0u) {
            memcpy(r0_out, r0_arr, (size_t)Nd * sizeof(float));
        }
    } else if (r0_out != NULL && b_lo == 0u) {
        memset(r0_out, 0, (size_t)Nd * sizeof(float));
    }
    if (b_lo >= b_hi) return BM_OK;

    const uint32_t b_cnt = b_hi - b_lo;
    uint32_t chunks = (threads > 1u && b_cnt > 1u)
                          ? (threads < b_cnt ? threads : b_cnt)
                          : 1u;
    if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;

    esmda_batch_ctx ec;
    memset(&ec, 0, sizeof ec);
    ec.d = d;
    ec.m_in = m_in; ec.d_obs = d_obs; ec.obs_std = obs_std; ec.alpha = alpha;
    ec.well_cell = well_cell; ec.obs_mat = obs_mat; ec.cw_arr = cw_arr;
    ec.m_out = m_out; ec.d_out = d_out; ec.misfit_out = misfit_out;
    ec.b_lo = b_lo; ec.b_hi = b_hi;
    ec.gemm_t = (chunks > 1u) ? 1u : (threads > 2u ? 2u : threads);
    ec.want_post = (post_mis_out != NULL);
    atomic_store_explicit(&ec.err, BM_OK, memory_order_relaxed);

    if (chunks <= 1u) {
        esmda_batch_worker(&ec, 0u, 1u);
    } else {
        bm_pool_run(esmda_batch_worker, &ec, chunks, chunks);
    }
    st = (bm_status)atomic_load_explicit(&ec.err, memory_order_relaxed);
    if (st != BM_OK) return st;

    double sum_prior = 0.0, sum_post = 0.0;
    for (uint32_t c = 0u; c < chunks; c++) {
        sum_prior += ec.prior_sum[c];
        sum_post += ec.post_sum[c];
    }
    if (prior_mis_out != NULL) *prior_mis_out = sum_prior / (double)b_cnt;
    if (post_mis_out != NULL) *post_mis_out = sum_post / (double)b_cnt;
    return BM_OK;
}

bm_status bm_cpu_porous_esmda_f32(
    const bm_porous_esmda_desc *desc, const float *m_in, const float *d_obs,
    const float *obs_std, const float *alpha, const uint32_t *well_cell,
    const float *well_geom, const float *obs_mat, float *m_out, float *d_out,
    float *r0_out, float *misfit_out, const bm_porous_params *params,
    bm_porous_info *info)
{
    bm_status st = bm_porous_params_check(params);
    if (st != BM_OK) return st;
    st = bm_porous_esmda_desc_check(desc);
    if (st != BM_OK) return st;
    if (m_in == NULL || d_obs == NULL || obs_std == NULL || m_out == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->obs_mode == BM_POROUS_ESMDA_PEACEMAN &&
        (well_cell == NULL || well_geom == NULL)) {
        return BM_ERR_ARG;
    }
    if (desc->obs_mode == BM_POROUS_ESMDA_LINEAR && obs_mat == NULL) {
        return BM_ERR_ARG;
    }

    const size_t mb =
        (size_t)desc->batch * desc->n_params * desc->n_ens * sizeof(float);
    const size_t ob = (size_t)desc->batch * desc->n_obs * sizeof(float);
    const size_t db =
        (size_t)desc->batch * desc->n_obs * desc->n_ens * sizeof(float);
    const size_t r0b = (size_t)desc->n_obs * sizeof(float);
    const size_t msb =
        (size_t)desc->batch * (desc->n_assim + 1u) * sizeof(float);
    const size_t ab = (size_t)desc->n_assim * sizeof(float);
    const size_t wcb = (size_t)desc->n_obs * sizeof(uint32_t);
    const size_t wgb =
        (size_t)desc->n_obs * BM_POROUS_WELL_GEOM_STRIDE * sizeof(float);
    const size_t hmb = (size_t)desc->n_obs * desc->n_params * sizeof(float);

    const ptr_span outs[4] = {{m_out, mb},
                              {d_out, d_out ? db : 0u},
                              {r0_out, r0_out ? r0b : 0u},
                              {misfit_out, misfit_out ? msb : 0u}};
    const ptr_span ins[7] = {
        {m_in, mb},
        {d_obs, ob},
        {obs_std, ob},
        {alpha, alpha ? ab : 0u},
        {well_cell, desc->obs_mode == BM_POROUS_ESMDA_PEACEMAN ? wcb : 0u},
        {well_geom, desc->obs_mode == BM_POROUS_ESMDA_PEACEMAN ? wgb : 0u},
        {obs_mat, desc->obs_mode == BM_POROUS_ESMDA_LINEAR ? hmb : 0u}};
    if (check_ptr_overlaps(outs, 4u, ins, 7u)) return BM_ERR_ARG;

    const uint32_t threads =
        resolve_threads(params, (uint64_t)mb * desc->n_obs * desc->n_assim);
    double prior_m = 0.0, post_m = 0.0;
    st = bm_porous_cpu_esmda_range(
        desc, m_in, d_obs, obs_std, alpha, well_cell, well_geom, obs_mat, m_out,
        d_out, r0_out, misfit_out, 0u, desc->batch, threads,
        info ? &prior_m : NULL, info ? &post_m : NULL);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = desc->batch;
        info->prior_misfit = prior_m;
        info->posterior_misfit = post_m;
        vec_rms_peak(m_out, mb / sizeof(float), &info->output_rms,
                     &info->output_peak);
    }
    return BM_OK;
}
