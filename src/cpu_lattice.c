// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/lattice.h>

#define LAT_TWO_PI 6.28318530717958647692528676655900577
#define LAT_M0 0xD2511F53u
#define LAT_M1 0xCD9E8D57u
#define LAT_W0 0x9E3779B9u
#define LAT_W1 0xBB67AE85u
#define LAT_TBL 40u
#define LAT_ROW_BLOCK 64u
#define LAT_ALWAYS 0xFFFFFFFFu
#define LAT_UNIT_TOL 1.0e-3f
#define LAT_KP_ALPHA 2.0f
#define LAT_VM_GAUSS_MIN 1.0e5f
#define LAT_VM_ALIGN_MIN 1.0e14f
#define LAT_INV_TWO_PI 0.15915494f

#define HIDDEN __attribute__((visibility("hidden")))

enum { LAT_OK = 0, LAT_NF = 1, LAT_RG = 2 };

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

static inline int mul_ovf_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0u && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int ptr_overlap(const void *a, size_t alen, const void *b,
                              size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    const uintptr_t ua = (uintptr_t)a;
    const uintptr_t ub = (uintptr_t)b;
    if (ua < ub) return (ub - ua) < alen;
    return (ua - ub) < blen;
}

static inline uint32_t resolve_threads(const bm_lattice_params *params)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    uint32_t nt = bm_linalg_parts_for((size_t)1u << 24);
    if (nt == 0u) nt = 1u;
    if (nt > BM_LATTICE_MAX_THREADS) nt = BM_LATTICE_MAX_THREADS;
    return nt;
}

static inline uint32_t pick_chunks(uint64_t units, uint32_t nt)
{
    uint64_t c = (uint64_t)nt * 4u;
    if (c > BM_POOL_MAX_CHUNKS) c = BM_POOL_MAX_CHUNKS;
    if (c > units) c = units;
    if (c == 0u) c = 1u;
    return (uint32_t)c;
}

static inline bm_status flags_to_status(int f)
{
    if ((f & LAT_NF) != 0) return BM_ERR_NONFINITE;
    if ((f & LAT_RG) != 0) return BM_ERR_RANGE;
    return BM_OK;
}

static inline float uni_f(uint32_t w)
{
    return (float)((w >> 8) | 1u) * 0x1p-24f;
}

// Transcendentals for the samplers, built only from exact reductions, fused
// multiply-adds and correctly rounded division, written op-for-op like the
// Metal kernels so both produce the same bits.
static inline float bits_f(uint32_t b)
{
    float f;
    memcpy(&f, &b, sizeof f);
    return f;
}

static inline uint32_t f_bits(float f)
{
    uint32_t b;
    memcpy(&b, &f, sizeof b);
    return b;
}

// cos and sin of 2 pi u for u in turns.
static inline void lat_sincos_turn(float u, float *sn, float *cs)
{
    const float x = 4.0f * u;
    const float q = rintf(x);
    const float f = x - q;
    const float f2 = f * f;
    float p = 1.604411848e-04f;
    p = fmaf(p, f2, -4.681754135e-03f);
    p = fmaf(p, f2, 7.969262625e-02f);
    p = fmaf(p, f2, -6.459640975e-01f);
    p = fmaf(p, f2, 1.570796327e+00f);
    const float sp = f * p;
    float c = -2.520204237e-05f;
    c = fmaf(c, f2, 9.192602748e-04f);
    c = fmaf(c, f2, -2.086348076e-02f);
    c = fmaf(c, f2, 2.536695079e-01f);
    c = fmaf(c, f2, -1.233700550e+00f);
    c = fmaf(c, f2, 1.0f);
    switch ((int)q & 3) {
    case 0: *sn = sp; *cs = c; break;
    case 1: *sn = c; *cs = -sp; break;
    case 2: *sn = -sp; *cs = -c; break;
    default: *sn = -c; *cs = sp; break;
    }
}

static inline float lat_logf(float x)
{
    if (!(x >= FLT_MIN)) return x == 0.0f || x > 0.0f ? -INFINITY : NAN;
    if (x > FLT_MAX) return x;
    const uint32_t b = f_bits(x);
    int e = (int)(b >> 23) - 127;
    uint32_t mb = (b & 0x007FFFFFu) | 0x3F800000u;
    if (mb > 0x3FB504F3u) {
        mb -= 0x00800000u;
        e += 1;
    }
    const float m = bits_f(mb);
    const float s = (m - 1.0f) / (m + 1.0f);
    const float s2 = s * s;
    float p = 9.090909091e-02f;
    p = fmaf(p, s2, 1.111111111e-01f);
    p = fmaf(p, s2, 1.428571429e-01f);
    p = fmaf(p, s2, 2.000000000e-01f);
    p = fmaf(p, s2, 3.333333333e-01f);
    const float t = 2.0f * s;
    const float lm = fmaf(t * s2, p, t);
    const float fe = (float)e;
    return fmaf(fe, 6.93145751953125e-01f, fmaf(fe, 1.428606820e-06f, lm));
}

static inline float lat_expf(float x)
{
    if (x != x) return x;
    if (x < -86.0f) return 0.0f;
    if (x > 88.0f) return INFINITY;
    const float k = rintf(x * 1.442695041e+00f);
    const float r =
        fmaf(-k, 1.428606820e-06f, fmaf(-k, 6.93145751953125e-01f, x));
    float p = 2.480158730e-05f;
    p = fmaf(p, r, 1.984126984e-04f);
    p = fmaf(p, r, 1.388888889e-03f);
    p = fmaf(p, r, 8.333333333e-03f);
    p = fmaf(p, r, 4.166666667e-02f);
    p = fmaf(p, r, 1.666666667e-01f);
    p = fmaf(p, r, 5.000000000e-01f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    return p * bits_f((uint32_t)((int)k + 127) << 23);
}

// Kahan's accurate expm1 and log1p on top of lat_expf / lat_logf.
static inline float lat_expm1f(float x)
{
    const float u = lat_expf(x);
    if (u == 1.0f) return x;
    const float um1 = u - 1.0f;
    if (um1 == -1.0f) return -1.0f;
    return um1 * (x / lat_logf(u));
}

static inline float lat_log1pf(float x)
{
    const float u = 1.0f + x;
    if (u == 1.0f) return x;
    return lat_logf(u) * (x / (u - 1.0f));
}

static inline uint32_t mulhi_u32(uint32_t a, uint32_t b)
{
    return (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32);
}

static inline int thr_accept(uint32_t w, uint32_t t)
{
    return t == LAT_ALWAYS || w < t;
}

// ---------------------------------------------------------------------------
// Philox-4x32-10
// ---------------------------------------------------------------------------

static inline void philox10(uint32_t c0, uint32_t c1, uint32_t c2,
                            uint32_t c3, uint32_t k0, uint32_t k1,
                            uint32_t out[4])
{
    for (int i = 0; i < 10; i++) {
        const uint64_t p0 = (uint64_t)LAT_M0 * (uint64_t)c0;
        const uint64_t p1 = (uint64_t)LAT_M1 * (uint64_t)c2;
        const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        c1 = (uint32_t)p1;
        c3 = (uint32_t)p0;
        c0 = n0;
        c2 = n2;
        k0 += LAT_W0;
        k1 += LAT_W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

void bm_lattice_philox4x32_10(const uint32_t ctr[4], const uint32_t key[2],
                              uint32_t out[4])
{
    if (ctr == NULL || key == NULL || out == NULL) return;
    philox10(ctr[0], ctr[1], ctr[2], ctr[3], key[0], key[1], out);
}

// Four Philox blocks with counters {g0 + i, c1, c2, 0}, i = 0..3, written
// group-major to out[16].
static inline void philox10_x4(uint32_t g0, uint32_t c1, uint32_t c2,
                               uint32_t k0, uint32_t k1, uint32_t *out)
{
    const uint32_t base[4] = {g0, g0 + 1u, g0 + 2u, g0 + 3u};
    uint32x4_t x0 = vld1q_u32(base);
    uint32x4_t x1 = vdupq_n_u32(c1);
    uint32x4_t x2 = vdupq_n_u32(c2);
    uint32x4_t x3 = vdupq_n_u32(0u);
    for (int i = 0; i < 10; i++) {
        const uint64x2_t a_lo = vmull_n_u32(vget_low_u32(x0), LAT_M0);
        const uint64x2_t a_hi = vmull_high_n_u32(x0, LAT_M0);
        const uint64x2_t b_lo = vmull_n_u32(vget_low_u32(x2), LAT_M1);
        const uint64x2_t b_hi = vmull_high_n_u32(x2, LAT_M1);
        const uint32x4_t lo0 = vuzp1q_u32(vreinterpretq_u32_u64(a_lo),
                                          vreinterpretq_u32_u64(a_hi));
        const uint32x4_t hi0 = vuzp2q_u32(vreinterpretq_u32_u64(a_lo),
                                          vreinterpretq_u32_u64(a_hi));
        const uint32x4_t lo1 = vuzp1q_u32(vreinterpretq_u32_u64(b_lo),
                                          vreinterpretq_u32_u64(b_hi));
        const uint32x4_t hi1 = vuzp2q_u32(vreinterpretq_u32_u64(b_lo),
                                          vreinterpretq_u32_u64(b_hi));
        const uint32x4_t n0 = veorq_u32(veorq_u32(hi1, x1), vdupq_n_u32(k0));
        const uint32x4_t n2 = veorq_u32(veorq_u32(hi0, x3), vdupq_n_u32(k1));
        x0 = n0;
        x1 = lo1;
        x2 = n2;
        x3 = lo0;
        k0 += LAT_W0;
        k1 += LAT_W1;
    }
    uint32x4x4_t t = {{x0, x1, x2, x3}};
    vst4q_u32(out, t);
}

// Words of groups [g_lo, g_lo + n_groups) into out (group-major).
static void fill_words(uint64_t g_lo, uint64_t n_groups, uint32_t c1,
                       uint32_t c2, uint32_t k0, uint32_t k1, uint32_t *out)
{
    uint64_t g = 0u;
    for (; g + 4u <= n_groups; g += 4u) {
        philox10_x4((uint32_t)(g_lo + g), c1, c2, k0, k1, out + 4u * g);
    }
    for (; g < n_groups; g++) {
        philox10((uint32_t)(g_lo + g), c1, c2, 0u, k0, k1, out + 4u * g);
    }
}

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

bm_status bm_lattice_params_check(const bm_lattice_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->threads > BM_LATTICE_MAX_THREADS) return BM_ERR_ARG;
    if (params->flags != 0u) return BM_ERR_ARG;
    return BM_OK;
}

static int extent_ok(uint32_t n)
{
    return n >= 2u && n <= BM_LATTICE_MAX_EXTENT && (n & 1u) == 0u;
}

static bm_status spin_geom_check(uint32_t replicas, uint32_t nx, uint32_t ny,
                                 uint32_t nz, uint32_t comps)
{
    if (replicas < 1u || replicas > BM_LATTICE_MAX_REPLICAS) return BM_ERR_ARG;
    if (!extent_ok(nx)) return BM_ERR_ARG;
    if (ny != 1u && !extent_ok(ny)) return BM_ERR_ARG;
    if (nz != 1u && !extent_ok(nz)) return BM_ERR_ARG;
    if (ny == 1u && nz != 1u) return BM_ERR_ARG;
    const uint64_t n = (uint64_t)nx * ny * nz;
    if (n > BM_LATTICE_MAX_SITES) return BM_ERR_RANGE;
    uint64_t e = 0u;
    if (mul_ovf_u64(n * comps, replicas, &e) || e > BM_LATTICE_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status gauge_geom_check(uint32_t replicas, uint32_t nx, uint32_t ny,
                                  uint32_t nz, uint32_t nt, uint32_t floats)
{
    if (replicas < 1u || replicas > BM_LATTICE_MAX_REPLICAS) return BM_ERR_ARG;
    if (!extent_ok(nx) || !extent_ok(ny) || !extent_ok(nz) || !extent_ok(nt)) {
        return BM_ERR_ARG;
    }
    const uint64_t v = (uint64_t)nx * ny * nz * nt;
    if (v > BM_LATTICE_MAX_SITES) return BM_ERR_RANGE;
    uint64_t e = 0u;
    if (mul_ovf_u64(v * 4u * floats, replicas, &e) ||
        e > BM_LATTICE_MAX_ELEMS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static int sweep_counter_ok(uint32_t n_sweeps, uint32_t offset)
{
    if (n_sweeps < 1u || n_sweeps > BM_LATTICE_MAX_SWEEPS) return 0;
    return (uint64_t)offset + n_sweeps <= BM_LATTICE_MAX_SWEEP_COUNTER;
}

bm_status bm_lattice_ising_desc_check(const bm_lattice_ising_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (!sweep_counter_ok(desc->n_sweeps, desc->sweep_offset)) {
        return BM_ERR_ARG;
    }
    if (desc->model == BM_LATTICE_ISING) {
        if (desc->q != 2u) return BM_ERR_ARG;
    } else if (desc->model == BM_LATTICE_POTTS) {
        if (desc->q < 2u || desc->q > BM_LATTICE_MAX_POTTS_Q) return BM_ERR_ARG;
    } else {
        return BM_ERR_ARG;
    }
    if (desc->update != BM_LATTICE_METROPOLIS &&
        desc->update != BM_LATTICE_HEATBATH) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->coupling)) return BM_ERR_ARG;
    if (desc->flags != 0u) return BM_ERR_ARG;
    return spin_geom_check(desc->replicas, desc->nx, desc->ny, desc->nz, 1u);
}

bm_status bm_lattice_heisenberg_desc_check(
    const bm_lattice_heisenberg_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->n_comp != 2u && desc->n_comp != 3u) return BM_ERR_ARG;
    if (!sweep_counter_ok(desc->n_sweeps, desc->sweep_offset)) {
        return BM_ERR_ARG;
    }
    if (desc->n_overrelax > BM_LATTICE_MAX_OVERRELAX) return BM_ERR_ARG;
    if (desc->update != BM_LATTICE_METROPOLIS &&
        desc->update != BM_LATTICE_HEATBATH &&
        desc->update != BM_LATTICE_UPDATE_NONE) {
        return BM_ERR_ARG;
    }
    if (desc->update == BM_LATTICE_UPDATE_NONE && desc->n_overrelax == 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->coupling)) return BM_ERR_ARG;
    if (desc->update == BM_LATTICE_METROPOLIS &&
        (!isfinite(desc->metro_step) || desc->metro_step <= 0.0f ||
         desc->metro_step > 2.0f)) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) return BM_ERR_ARG;
    return spin_geom_check(desc->replicas, desc->nx, desc->ny, desc->nz,
                           desc->n_comp);
}

static bm_status gauge_desc_check(const bm_lattice_gauge_desc *desc,
                                  uint32_t floats)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (!sweep_counter_ok(desc->n_sweeps, desc->sweep_offset)) {
        return BM_ERR_ARG;
    }
    if (desc->n_overrelax > BM_LATTICE_MAX_OVERRELAX) return BM_ERR_ARG;
    if (desc->update != BM_LATTICE_HEATBATH &&
        desc->update != BM_LATTICE_UPDATE_NONE) {
        return BM_ERR_ARG;
    }
    if (desc->update == BM_LATTICE_UPDATE_NONE && desc->n_overrelax == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->flags != 0u) return BM_ERR_ARG;
    return gauge_geom_check(desc->replicas, desc->nx, desc->ny, desc->nz,
                            desc->nt, floats);
}

bm_status bm_lattice_gauge_desc_check(const bm_lattice_gauge_desc *desc)
{
    return gauge_desc_check(desc, 4u);
}

static uint32_t min_used_extent(uint32_t nx, uint32_t ny, uint32_t nz)
{
    uint32_t m = nx;
    if (ny > 1u && ny < m) m = ny;
    if (nz > 1u && nz < m) m = nz;
    return m;
}

static int field_is_gauge(bm_lattice_field f)
{
    return f == BM_LATTICE_FIELD_SU2 || f == BM_LATTICE_FIELD_SU3;
}

bm_status bm_lattice_measure_desc_check(const bm_lattice_measure_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->field < BM_LATTICE_FIELD_ISING ||
        desc->field > BM_LATTICE_FIELD_SU3) {
        return BM_ERR_ARG;
    }
    if (field_is_gauge(desc->field)) {
        if (desc->q != 0u || desc->coupling != 0.0f) return BM_ERR_ARG;
        const uint32_t floats = desc->field == BM_LATTICE_FIELD_SU2 ? 4u : 18u;
        bm_status st = gauge_geom_check(desc->replicas, desc->nx, desc->ny,
                                        desc->nz, desc->nt, floats);
        if (st != BM_OK) return st;
        uint32_t ms = desc->nx;
        if (desc->ny < ms) ms = desc->ny;
        if (desc->nz < ms) ms = desc->nz;
        if (desc->r_max > BM_LATTICE_MAX_LOOP || desc->r_max > ms ||
            desc->t_max > BM_LATTICE_MAX_LOOP || desc->t_max > desc->nt ||
            (desc->r_max == 0u) != (desc->t_max == 0u)) {
            return BM_ERR_ARG;
        }
        if (desc->n_smear > BM_LATTICE_MAX_SMEAR) return BM_ERR_ARG;
        if (desc->n_smear > 0u) {
            if (!isfinite(desc->smear_rho) || desc->smear_rho <= 0.0f ||
                desc->smear_rho > 1.0f) {
                return BM_ERR_ARG;
            }
            if ((desc->flags & ~(uint32_t)BM_LATTICE_SMEAR_SPATIAL) != 0u) {
                return BM_ERR_ARG;
            }
        } else if (desc->smear_rho != 0.0f || desc->flags != 0u) {
            return BM_ERR_ARG;
        }
        return BM_OK;
    }
    if (desc->nt != 1u || desc->t_max != 0u || desc->n_smear != 0u ||
        desc->smear_rho != 0.0f || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->field == BM_LATTICE_FIELD_POTTS) {
        if (desc->q < 2u || desc->q > BM_LATTICE_MAX_POTTS_Q) return BM_ERR_ARG;
    } else if (desc->q != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->coupling)) return BM_ERR_ARG;
    const uint32_t comps = desc->field == BM_LATTICE_FIELD_XY           ? 2u
                           : desc->field == BM_LATTICE_FIELD_HEISENBERG ? 3u
                                                                        : 1u;
    bm_status st = spin_geom_check(desc->replicas, desc->nx, desc->ny,
                                   desc->nz, comps);
    if (st != BM_OK) return st;
    uint32_t rcap = min_used_extent(desc->nx, desc->ny, desc->nz) / 2u;
    if (rcap > BM_LATTICE_MAX_CORR) rcap = BM_LATTICE_MAX_CORR;
    if (desc->r_max > rcap) return BM_ERR_ARG;
    return BM_OK;
}

uint32_t bm_lattice_measure_count(const bm_lattice_measure_desc *desc)
{
    if (bm_lattice_measure_desc_check(desc) != BM_OK) return 0u;
    if (field_is_gauge(desc->field)) {
        return BM_LATTICE_GAUGE_OBS_HEAD + desc->r_max * desc->t_max;
    }
    return BM_LATTICE_SPIN_OBS_HEAD + desc->r_max + 1u;
}

// ---------------------------------------------------------------------------
// Acceptance tables (double precision; shared with the GPU engine)
// ---------------------------------------------------------------------------

static uint32_t prob_thr(double p)
{
    if (!(p > 0.0)) return 0u;
    if (p >= 1.0 - 0x1p-32) return LAT_ALWAYS;
    return (uint32_t)floor(p * 4294967296.0);
}

static uint32_t spin_dim(uint32_t ny, uint32_t nz)
{
    return nz > 1u ? 3u : (ny > 1u ? 2u : 1u);
}

HIDDEN int bm_lattice_check_beta_field(const float *beta, const float *field,
                                       uint32_t r_begin, uint32_t r_end)
{
    int f = LAT_OK;
    for (uint32_t r = r_begin; r < r_end; r++) {
        if (!isfinite(beta[r])) f |= LAT_NF;
        else if (beta[r] < 0.0f) f |= LAT_RG;
        if (field != NULL && !isfinite(field[r])) f |= LAT_NF;
    }
    return f;
}

HIDDEN void bm_lattice_spin_table(const bm_lattice_ising_desc *d, float beta,
                                  float field, uint32_t *tbl)
{
    const int dim = (int)spin_dim(d->ny, d->nz);
    const double b = (double)beta, J = (double)d->coupling, h = (double)field;
    memset(tbl, 0, LAT_TBL * sizeof(uint32_t));
    if (d->model == BM_LATTICE_ISING) {
        for (int n = -2 * dim; n <= 2 * dim; n += 2) {
            const int idx = (n + 2 * dim) / 2;
            if (d->update == BM_LATTICE_METROPOLIS) {
                for (int si = 0; si < 2; si++) {
                    const double s = si == 0 ? -1.0 : 1.0;
                    const double de = 2.0 * s * (J * (double)n + h);
                    tbl[si * (2 * dim + 1) + idx] = prob_thr(exp(-b * de));
                }
            } else {
                const double x = -2.0 * b * (J * (double)n + h);
                tbl[idx] = prob_thr(1.0 / (1.0 + exp(x)));
            }
        }
        return;
    }
    if (d->update == BM_LATTICE_METROPOLIS) {
        for (int dn = -2 * dim; dn <= 2 * dim; dn++) {
            for (int dh = -1; dh <= 1; dh++) {
                const double de = -J * (double)dn - h * (double)dh;
                tbl[(dn + 2 * dim) * 3 + (dh + 1)] = prob_thr(exp(-b * de));
            }
        }
        return;
    }
    double c = -INFINITY;
    for (int dn = -2 * dim; dn <= 0; dn++) {
        for (int dl = 0; dl < 2; dl++) {
            const double e = b * (J * (double)dn + h * (double)dl);
            if (e > c) c = e;
        }
    }
    for (int dn = -2 * dim; dn <= 0; dn++) {
        for (int dl = 0; dl < 2; dl++) {
            const double e = b * (J * (double)dn + h * (double)dl);
            tbl[(dn + 2 * dim) * 2 + dl] =
                (uint32_t)floor(exp(e - c) * 16777216.0);
        }
    }
}

HIDDEN void bm_lattice_potts_phi(uint32_t q, double *cs, double *sn)
{
    for (uint32_t k = 0u; k < q; k++) {
        const double a = LAT_TWO_PI * (double)k / (double)q;
        cs[k] = cos(a);
        sn[k] = sin(a);
    }
}

// Per-replica O(n) couplings with direct division by c = max(|J|, |h|) so the
// local field stays O(1): h_true = c (cj sum s_nb + ch e0), bk = beta c.
HIDDEN void bm_lattice_vec_coupling(float coupling, float beta, float field,
                                    float out[4])
{
    const double J = (double)coupling, h = (double)field;
    double c = fabs(J) > fabs(h) ? fabs(J) : fabs(h);
    if (c == 0.0) {
        out[0] = 0.0f;
        out[1] = 0.0f;
        out[2] = 0.0f;
    } else {
        out[0] = (float)(J / c);
        out[1] = (float)(h / c);
        out[2] = (float)((double)beta * c);
    }
    out[3] = 0.0f;
}

// ---------------------------------------------------------------------------
// Data validation (parallel)
// ---------------------------------------------------------------------------

typedef struct check_job {
    int kind; // 0 ising, 1 potts, 2 vec, 3 su2, 4 su3
    const void *data;
    uint64_t begin; // element index (site or link)
    uint64_t count;
    uint32_t q;
    uint32_t comps;
    int flags[BM_POOL_MAX_CHUNKS];
} check_job;

static int check_su3_link(const float *u)
{
    for (int i = 0; i < 18; i++) {
        if (!isfinite(u[i])) return LAT_NF;
    }
    for (int i = 0; i < 3; i++) {
        for (int j = i; j < 3; j++) {
            float re = 0.0f, im = 0.0f;
            for (int k = 0; k < 3; k++) {
                const float ar = u[2 * (3 * i + k)], ai = u[2 * (3 * i + k) + 1];
                const float br = u[2 * (3 * j + k)], bi = u[2 * (3 * j + k) + 1];
                re += ar * br + ai * bi;
                im += ar * bi - ai * br;
            }
            if (i == j) re -= 1.0f;
            if (!(fabsf(re) <= LAT_UNIT_TOL) || !(fabsf(im) <= LAT_UNIT_TOL)) {
                return LAT_RG;
            }
        }
    }
    const float *a = u, *b = u + 6, *c = u + 12;
    float dr = 0.0f, di = 0.0f;
    for (int k = 0; k < 3; k++) {
        const int k1 = (k + 1) % 3, k2 = (k + 2) % 3;
        const float xr = b[2 * k1] * c[2 * k2] - b[2 * k1 + 1] * c[2 * k2 + 1] -
                         (b[2 * k2] * c[2 * k1] - b[2 * k2 + 1] * c[2 * k1 + 1]);
        const float xi = b[2 * k1] * c[2 * k2 + 1] + b[2 * k1 + 1] * c[2 * k2] -
                         (b[2 * k2] * c[2 * k1 + 1] + b[2 * k2 + 1] * c[2 * k1]);
        dr += a[2 * k] * xr - a[2 * k + 1] * xi;
        di += a[2 * k] * xi + a[2 * k + 1] * xr;
    }
    if (!(fabsf(dr - 1.0f) <= LAT_UNIT_TOL) || !(fabsf(di) <= LAT_UNIT_TOL)) {
        return LAT_RG;
    }
    return LAT_OK;
}

static void check_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    check_job *jb = (check_job *)vctx;
    const uint64_t lo = jb->begin + jb->count * idx / chunks;
    const uint64_t hi = jb->begin + jb->count * (idx + 1u) / chunks;
    int f = LAT_OK;
    switch (jb->kind) {
    case 0: {
        const int8_t *s = (const int8_t *)jb->data;
        for (uint64_t i = lo; i < hi; i++) {
            if (s[i] != 1 && s[i] != -1) f |= LAT_RG;
        }
        break;
    }
    case 1: {
        const int8_t *s = (const int8_t *)jb->data;
        for (uint64_t i = lo; i < hi; i++) {
            if (s[i] < 0 || (uint32_t)s[i] >= jb->q) f |= LAT_RG;
        }
        break;
    }
    case 2: {
        const float *s = (const float *)jb->data;
        for (uint64_t i = lo; i < hi; i++) {
            const float *p = s + i * jb->comps;
            float n2 = 0.0f;
            int bad = 0;
            for (uint32_t c = 0u; c < jb->comps; c++) {
                if (!isfinite(p[c])) bad = 1;
                n2 += p[c] * p[c];
            }
            if (bad) f |= LAT_NF;
            else if (!(fabsf(n2 - 1.0f) <= LAT_UNIT_TOL)) f |= LAT_RG;
        }
        break;
    }
    case 3: {
        const float *s = (const float *)jb->data;
        for (uint64_t i = lo; i < hi; i++) {
            const float *p = s + i * 4u;
            if (!isfinite(p[0]) || !isfinite(p[1]) || !isfinite(p[2]) ||
                !isfinite(p[3])) {
                f |= LAT_NF;
                continue;
            }
            const float n2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3];
            if (!(fabsf(n2 - 1.0f) <= LAT_UNIT_TOL)) f |= LAT_RG;
        }
        break;
    }
    default: {
        const float *s = (const float *)jb->data;
        for (uint64_t i = lo; i < hi; i++) f |= check_su3_link(s + i * 18u);
        break;
    }
    }
    jb->flags[idx] = f;
}

static int run_check(int kind, const void *data, uint64_t begin,
                     uint64_t count, uint32_t q, uint32_t comps, uint32_t nt)
{
    check_job jb;
    memset(&jb, 0, sizeof jb);
    jb.kind = kind;
    jb.data = data;
    jb.begin = begin;
    jb.count = count;
    jb.q = q;
    jb.comps = comps;
    const uint32_t chunks = pick_chunks(count, nt);
    bm_pool_run(check_part, &jb, nt, chunks);
    int f = LAT_OK;
    for (uint32_t i = 0u; i < chunks; i++) f |= jb.flags[i];
    return f;
}

// ---------------------------------------------------------------------------
// Spin geometry & observables (shared by sweeps and measure)
// ---------------------------------------------------------------------------

typedef struct spin_geo {
    uint32_t nx, ny, nz, dim;
    uint64_t n;    // sites per replica
    uint64_t rows; // ny * nz
} spin_geo;

static spin_geo make_spin_geo(uint32_t nx, uint32_t ny, uint32_t nz)
{
    spin_geo g;
    g.nx = nx;
    g.ny = ny;
    g.nz = nz;
    g.dim = spin_dim(ny, nz);
    g.rows = (uint64_t)ny * nz;
    g.n = g.rows * nx;
    return g;
}

// Accumulator layout per replica: [0] bond, [1] field term, [2..4] m,
// [5..7] staggered m, [8 + r] correlation sums for r = 0..r_max.
#define SPIN_ACC_HEAD 8u

typedef struct spin_obs_job {
    int kind; // 0 ising, 1 potts, 2 vec
    const void *cfg;
    spin_geo g;
    uint32_t comps, q, r_max, n_acc;
    const double *pc, *ps;
    uint32_t r_begin;
    uint32_t upr; // units per replica
    uint64_t unit0;
    double *partial; // [chunks][n_acc]
} spin_obs_job;

static inline uint64_t wrap_add(uint32_t c, uint32_t d, uint32_t n)
{
    uint32_t t = c + d;
    while (t >= n) t -= n;
    return t;
}

static void spin_obs_rows(const spin_obs_job *jb, uint32_t r, uint64_t row_lo,
                          uint64_t row_hi, double *acc)
{
    const spin_geo *g = &jb->g;
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz, dim = g->dim;
    const uint32_t rm = jb->r_max;
    const uint32_t dmax = rm > 1u ? rm : 1u;
    for (uint64_t row = row_lo; row < row_hi; row++) {
        const uint32_t y = (uint32_t)(row % ny), z = (uint32_t)(row / ny);
        for (uint32_t x = 0u; x < nx; x++) {
            const uint64_t v = row * nx + x;
            const double sg = ((x + y + z) & 1u) ? -1.0 : 1.0;
            for (uint32_t d = 0u; d <= dmax; d++) {
                double sum = 0.0;
                for (uint32_t a = 0u; a < dim; a++) {
                    uint64_t w;
                    if (a == 0u) {
                        w = row * nx + wrap_add(x, d, nx);
                    } else if (a == 1u) {
                        w = ((uint64_t)z * ny + wrap_add(y, d, ny)) * nx + x;
                    } else {
                        w = (wrap_add(z, d, nz) * ny + y) * nx + x;
                    }
                    if (jb->kind == 0) {
                        const int8_t *s = (const int8_t *)jb->cfg +
                                          (uint64_t)r * g->n;
                        sum += (double)(s[v] * s[w]);
                    } else if (jb->kind == 1) {
                        const int8_t *s = (const int8_t *)jb->cfg +
                                          (uint64_t)r * g->n;
                        sum += s[v] == s[w] ? 1.0 : 0.0;
                    } else {
                        const float *s = (const float *)jb->cfg +
                                         (uint64_t)r * g->n * jb->comps;
                        double dot = 0.0;
                        for (uint32_t c = 0u; c < jb->comps; c++) {
                            dot += (double)s[v * jb->comps + c] *
                                   (double)s[w * jb->comps + c];
                        }
                        sum += dot;
                    }
                }
                if (d == 1u) acc[0] += sum;
                if (d <= rm) acc[SPIN_ACC_HEAD + d] += sum;
            }
            double ph[3] = {0.0, 0.0, 0.0}, fld = 0.0;
            if (jb->kind == 0) {
                const int8_t s =
                    ((const int8_t *)jb->cfg)[(uint64_t)r * g->n + v];
                ph[0] = (double)s;
                fld = (double)s;
            } else if (jb->kind == 1) {
                const int8_t s =
                    ((const int8_t *)jb->cfg)[(uint64_t)r * g->n + v];
                ph[0] = jb->pc[(uint32_t)s];
                ph[1] = jb->ps[(uint32_t)s];
                fld = s == 0 ? 1.0 : 0.0;
            } else {
                const float *s = (const float *)jb->cfg +
                                 ((uint64_t)r * g->n + v) * jb->comps;
                for (uint32_t c = 0u; c < jb->comps; c++) ph[c] = (double)s[c];
                fld = (double)s[0];
            }
            acc[1] += fld;
            for (int c = 0; c < 3; c++) {
                acc[2 + c] += ph[c];
                acc[5 + c] += sg * ph[c];
            }
        }
    }
}

static void spin_obs_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    (void)chunks;
    spin_obs_job *jb = (spin_obs_job *)vctx;
    const uint64_t u = jb->unit0 + idx;
    const uint32_t r = jb->r_begin + (uint32_t)(u / jb->upr);
    const uint32_t sl = (uint32_t)(u % jb->upr);
    const uint64_t rows = jb->g.rows;
    double *acc = jb->partial + (size_t)idx * jb->n_acc;
    memset(acc, 0, jb->n_acc * sizeof(double));
    spin_obs_rows(jb, r, rows * sl / jb->upr, rows * (sl + 1u) / jb->upr, acc);
}

// Final per-replica observables from accumulated sums. Returns LAT_RG when
// the energy is not representable in float32.
static int spin_finish(int kind, const spin_geo *g, uint32_t q, double J,
                       double h, uint32_t r_max, const double *acc,
                       double *head /*[6 + r_max + 1]*/)
{
    const double n = (double)g->n;
    const double e = (-J * acc[0] - h * acc[1]) / n;
    head[0] = e;
    head[1] = acc[2] / n;
    head[2] = acc[3] / n;
    head[3] = acc[4] / n;
    head[4] = sqrt(acc[2] * acc[2] + acc[3] * acc[3] + acc[4] * acc[4]) / n;
    head[5] = sqrt(acc[5] * acc[5] + acc[6] * acc[6] + acc[7] * acc[7]) / n;
    const double nd = n * (double)g->dim;
    for (uint32_t d = 0u; d <= r_max; d++) {
        double c = acc[SPIN_ACC_HEAD + d] / nd;
        if (kind == 1) c = ((double)q * c - 1.0) / ((double)q - 1.0);
        head[BM_LATTICE_SPIN_OBS_HEAD + d] = c;
    }
    return fabs(e) > (double)FLT_MAX ? LAT_RG : LAT_OK;
}

// Computes spin observables for replicas [r_begin, r_end). obs_full gets
// either the sweep subset (sweep_layout) or the measurement layout.
static int spin_obs_run(int kind, const void *cfg, const spin_geo *g,
                        uint32_t comps, uint32_t q, double J,
                        const float *field, uint32_t r_max, uint32_t r_begin,
                        uint32_t r_end, int sweep_layout, float *obs_full,
                        uint32_t obs_stride, double *sum_e, double *sum_m,
                        uint32_t nt)
{
    double pc[BM_LATTICE_MAX_POTTS_Q], ps[BM_LATTICE_MAX_POTTS_Q];
    if (kind == 1) bm_lattice_potts_phi(q, pc, ps);
    const uint32_t n_acc = SPIN_ACC_HEAD + r_max + 1u;
    const uint32_t nrep = r_end - r_begin;
    uint32_t upr = 1u;
    if (nrep < nt) {
        upr = (2u * nt + nrep - 1u) / nrep;
        if (upr > g->rows) upr = (uint32_t)g->rows;
        if (upr == 0u) upr = 1u;
    }
    double *partial = (double *)malloc((size_t)BM_POOL_MAX_CHUNKS * n_acc *
                                       sizeof(double));
    double *racc = (double *)calloc((size_t)n_acc, sizeof(double));
    double *head = (double *)malloc(
        (size_t)(BM_LATTICE_SPIN_OBS_HEAD + r_max + 1u) * sizeof(double));
    if (partial == NULL || racc == NULL || head == NULL) {
        free(partial);
        free(racc);
        free(head);
        return -1;
    }
    spin_obs_job jb;
    memset(&jb, 0, sizeof jb);
    jb.kind = kind;
    jb.cfg = cfg;
    jb.g = *g;
    jb.comps = comps;
    jb.q = q;
    jb.r_max = r_max;
    jb.n_acc = n_acc;
    jb.pc = pc;
    jb.ps = ps;
    jb.r_begin = r_begin;
    jb.upr = upr;
    jb.partial = partial;
    int f = LAT_OK;
    const uint64_t total = (uint64_t)nrep * upr;
    for (uint64_t u0 = 0u; u0 < total; u0 += BM_POOL_MAX_CHUNKS) {
        uint64_t batch = total - u0;
        if (batch > BM_POOL_MAX_CHUNKS) batch = BM_POOL_MAX_CHUNKS;
        jb.unit0 = u0;
        bm_pool_run(spin_obs_part, &jb, nt, (uint32_t)batch);
        for (uint64_t b = 0u; b < batch; b++) {
            const uint64_t u = u0 + b;
            const double *pa = partial + (size_t)b * n_acc;
            for (uint32_t k = 0u; k < n_acc; k++) racc[k] += pa[k];
            if ((u % upr) != upr - 1u) continue;
            const uint32_t r = r_begin + (uint32_t)(u / upr);
            const double h = field != NULL ? (double)field[r] : 0.0;
            f |= spin_finish(kind, g, q, J, h, r_max, racc, head);
            if (sum_e != NULL) *sum_e += head[0];
            if (sum_m != NULL) *sum_m += head[4];
            if (obs_full != NULL) {
                float *o = obs_full + (size_t)r * obs_stride;
                if (sweep_layout) {
                    o[0] = (float)head[0];
                    o[1] = (float)head[1];
                    o[2] = (float)head[4];
                    o[3] = (float)head[5];
                } else {
                    for (uint32_t k = 0u; k < obs_stride; k++) {
                        o[k] = (float)head[k];
                    }
                }
            }
            memset(racc, 0, n_acc * sizeof(double));
        }
    }
    free(partial);
    free(racc);
    free(head);
    return f;
}

// ---------------------------------------------------------------------------
// Copy helper (parallel)
// ---------------------------------------------------------------------------

typedef struct copy_job {
    const uint8_t *src;
    uint8_t *dst;
    uint64_t bytes;
} copy_job;

static void copy_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    copy_job *jb = (copy_job *)vctx;
    const uint64_t lo = jb->bytes * idx / chunks;
    const uint64_t hi = jb->bytes * (idx + 1u) / chunks;
    memcpy(jb->dst + lo, jb->src + lo, (size_t)(hi - lo));
}

static void par_copy(const void *src, void *dst, uint64_t bytes, uint32_t nt)
{
    copy_job jb = {(const uint8_t *)src, (uint8_t *)dst, bytes};
    uint32_t chunks = pick_chunks(bytes >> 16, nt);
    bm_pool_run(copy_part, &jb, nt, chunks);
}

// ---------------------------------------------------------------------------
// 1. Ising / Potts sweeps
// ---------------------------------------------------------------------------

typedef struct ising_job {
    const bm_lattice_ising_desc *d;
    spin_geo g;
    int8_t *spins;
    const uint32_t *tbl; // [r_end - r_begin][LAT_TBL]
    uint32_t r_begin;
    uint32_t color;
    uint32_t c2;
    uint32_t k0, k1;
    uint32_t w;
    uint64_t total_rows;
} ising_job;

static void ising_row(const ising_job *jb, uint32_t r, uint64_t rr)
{
    const spin_geo *g = &jb->g;
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz, dim = g->dim;
    const uint32_t y = (uint32_t)(rr % ny), z = (uint32_t)(rr / ny);
    int8_t *rep = jb->spins + (uint64_t)r * g->n;
    int8_t *cur = rep + rr * nx;
    const int8_t *ym = cur, *yp = cur, *zm = cur, *zp = cur;
    if (dim >= 2u) {
        ym = rep + ((uint64_t)z * ny + (y == 0u ? ny - 1u : y - 1u)) * nx;
        yp = rep + ((uint64_t)z * ny + (y + 1u == ny ? 0u : y + 1u)) * nx;
    }
    if (dim == 3u) {
        zm = rep + ((uint64_t)(z == 0u ? nz - 1u : z - 1u) * ny + y) * nx;
        zp = rep + ((uint64_t)(z + 1u == nz ? 0u : z + 1u) * ny + y) * nx;
    }
    const uint32_t K = nx / 2u;
    const uint32_t off = (jb->color + y + z) & 1u;
    const uint64_t j0 = (uint64_t)K * rr;
    const uint32_t *tb = jb->tbl + (size_t)(r - jb->r_begin) * LAT_TBL;
    const uint32_t w = jb->w;
    const int two_d = 2 * (int)dim;
    const uint32_t q = jb->d->q;
    const int potts = jb->d->model == BM_LATTICE_POTTS;
    const int metro = jb->d->update == BM_LATTICE_METROPOLIS;
    uint32_t wbuf[LAT_ROW_BLOCK * 2u + 8u];
    for (uint32_t kb = 0u; kb < K; kb += LAT_ROW_BLOCK) {
        const uint32_t cnt = (K - kb) < LAT_ROW_BLOCK ? (K - kb) : LAT_ROW_BLOCK;
        const uint64_t m_lo = (j0 + kb) * w;
        const uint64_t m_hi = (j0 + kb + cnt) * w;
        const uint64_t g_lo = m_lo >> 2, g_hi = (m_hi - 1u) >> 2;
        fill_words(g_lo, g_hi - g_lo + 1u, r, jb->c2, jb->k0, jb->k1, wbuf);
        for (uint32_t k = 0u; k < cnt; k++) {
            const uint32_t x = 2u * (kb + k) + off;
            const uint32_t xl = x == 0u ? nx - 1u : x - 1u;
            const uint32_t xr = x + 1u == nx ? 0u : x + 1u;
            const uint64_t m = (j0 + kb + k) * w - 4u * g_lo;
            const uint32_t w0 = wbuf[m];
            const int s = cur[x];
            if (!potts) {
                int n = cur[xl] + cur[xr];
                if (dim >= 2u) n += ym[x] + yp[x];
                if (dim == 3u) n += zm[x] + zp[x];
                const int idx = (n + two_d) / 2;
                if (metro) {
                    const uint32_t t = tb[(s > 0 ? two_d + 1 : 0) + idx];
                    if (thr_accept(w0, t)) cur[x] = (int8_t)-s;
                } else {
                    cur[x] = thr_accept(w0, tb[idx]) ? 1 : -1;
                }
                continue;
            }
            int nb[6];
            nb[0] = cur[xl];
            nb[1] = cur[xr];
            int nn = 2;
            if (dim >= 2u) {
                nb[nn++] = ym[x];
                nb[nn++] = yp[x];
            }
            if (dim == 3u) {
                nb[nn++] = zm[x];
                nb[nn++] = zp[x];
            }
            if (metro) {
                const uint32_t w1 = wbuf[m + 1u];
                int sp = s + 1 + (int)mulhi_u32(w0, q - 1u);
                if (sp >= (int)q) sp -= (int)q;
                int ns = 0, nsp = 0;
                for (int i = 0; i < nn; i++) {
                    ns += nb[i] == s;
                    nsp += nb[i] == sp;
                }
                const int dh = (sp == 0) - (s == 0);
                const uint32_t t = tb[(nsp - ns + two_d) * 3 + dh + 1];
                if (thr_accept(w1, t)) cur[x] = (int8_t)sp;
                continue;
            }
            int nmax = 0;
            for (int i = 0; i < nn; i++) {
                int c = 0;
                for (int j = 0; j < nn; j++) c += nb[j] == nb[i];
                if (c > nmax) nmax = c;
            }
            uint64_t total = 0u;
            for (uint32_t kk = 0u; kk < q; kk++) {
                int c = 0;
                for (int j = 0; j < nn; j++) c += nb[j] == (int)kk;
                total += tb[(c - nmax + two_d) * 2 + (kk == 0u)];
            }
            if (total == 0u) continue;
            const uint64_t target = ((uint64_t)w0 * total) >> 32;
            uint64_t cum = 0u;
            for (uint32_t kk = 0u; kk < q; kk++) {
                int c = 0;
                for (int j = 0; j < nn; j++) c += nb[j] == (int)kk;
                cum += tb[(c - nmax + two_d) * 2 + (kk == 0u)];
                if (cum > target) {
                    cur[x] = (int8_t)kk;
                    break;
                }
            }
        }
    }
}

static void ising_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    const ising_job *jb = (const ising_job *)vctx;
    const uint64_t lo = jb->total_rows * idx / chunks;
    const uint64_t hi = jb->total_rows * (idx + 1u) / chunks;
    for (uint64_t row = lo; row < hi; row++) {
        const uint32_t r = jb->r_begin + (uint32_t)(row / jb->g.rows);
        ising_row(jb, r, row % jb->g.rows);
    }
}

HIDDEN bm_status bm_cpu_lattice_ising_range_f32(
    const bm_lattice_ising_desc *d, const int8_t *spins_in, int8_t *spins_out,
    const float *beta, const float *field, float *obs_out, uint32_t r_begin,
    uint32_t r_end, uint32_t nt, double *sum_e, double *sum_m)
{
    if (r_end <= r_begin) return BM_OK;
    const spin_geo g = make_spin_geo(d->nx, d->ny, d->nz);
    const uint32_t nrep = r_end - r_begin;
    int f = bm_lattice_check_beta_field(beta, field, r_begin, r_end);
    f |= run_check(d->model == BM_LATTICE_ISING ? 0 : 1, spins_in,
                   (uint64_t)r_begin * g.n, (uint64_t)nrep * g.n, d->q, 1u, nt);
    if (f != LAT_OK) return flags_to_status(f);

    uint32_t *tbl = (uint32_t *)malloc((size_t)nrep * LAT_TBL * sizeof(uint32_t));
    if (tbl == NULL) return BM_ERR_MEMORY;
    for (uint32_t r = r_begin; r < r_end; r++) {
        bm_lattice_spin_table(d, beta[r], field != NULL ? field[r] : 0.0f,
                              tbl + (size_t)(r - r_begin) * LAT_TBL);
    }
    par_copy(spins_in + (uint64_t)r_begin * g.n,
             spins_out + (uint64_t)r_begin * g.n, (uint64_t)nrep * g.n, nt);

    ising_job jb;
    memset(&jb, 0, sizeof jb);
    jb.d = d;
    jb.g = g;
    jb.spins = spins_out;
    jb.tbl = tbl;
    jb.r_begin = r_begin;
    jb.k0 = (uint32_t)d->seed;
    jb.k1 = (uint32_t)(d->seed >> 32);
    jb.w = (d->model == BM_LATTICE_POTTS && d->update == BM_LATTICE_METROPOLIS)
               ? 2u
               : 1u;
    jb.total_rows = (uint64_t)nrep * g.rows;
    const uint32_t chunks = pick_chunks(jb.total_rows, nt);
    for (uint32_t s = 0u; s < d->n_sweeps; s++) {
        for (uint32_t c = 0u; c < 2u; c++) {
            jb.color = c;
            jb.c2 = 2u * (d->sweep_offset + s) + c;
            bm_pool_run(ising_part, &jb, nt, chunks);
        }
    }
    free(tbl);
    if (obs_out == NULL && sum_e == NULL && sum_m == NULL) return BM_OK;
    const int of = spin_obs_run(
        d->model == BM_LATTICE_ISING ? 0 : 1, spins_out, &g, 1u, d->q,
        (double)d->coupling, field, 0u, r_begin, r_end, 1, obs_out,
        BM_LATTICE_SWEEP_OBS, sum_e, sum_m, nt);
    if (of < 0) return BM_ERR_MEMORY;
    return flags_to_status(of);
}

static bm_status finish_info(bm_lattice_info *info, double se, double sm,
                             uint32_t replicas)
{
    if (info == NULL) return BM_OK;
    const double e = se / (double)replicas, m = sm / (double)replicas;
    if (!isfinite(e) || !isfinite(m)) return BM_ERR_NONFINITE;
    info->mean_energy = e;
    info->mean_order = m;
    info->gpu_ns = 0.0;
    return BM_OK;
}

bm_status bm_cpu_lattice_ising_sweep_f32(const bm_lattice_ising_desc *desc,
                                         const int8_t *spins_in,
                                         int8_t *spins_out, const float *beta,
                                         const float *field, float *obs_out,
                                         const bm_lattice_params *params,
                                         bm_lattice_info *info)
{
    bm_status st = bm_lattice_ising_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_lattice_params_check(params);
    if (st != BM_OK) return st;
    if (spins_in == NULL || spins_out == NULL || beta == NULL) return BM_ERR_ARG;
    const uint64_t n = (uint64_t)desc->nx * desc->ny * desc->nz * desc->replicas;
    const size_t ob = (size_t)desc->replicas * BM_LATTICE_SWEEP_OBS * 4u;
    if (ptr_overlap(spins_in, n, spins_out, n) ||
        ptr_overlap(obs_out, ob, spins_out, n) ||
        ptr_overlap(obs_out, ob, spins_in, n)) {
        return BM_ERR_ARG;
    }
    double se = 0.0, sm = 0.0;
    st = bm_cpu_lattice_ising_range_f32(
        desc, spins_in, spins_out, beta, field, obs_out, 0u, desc->replicas,
        resolve_threads(params), info != NULL ? &se : NULL,
        info != NULL ? &sm : NULL);
    if (st != BM_OK) return st;
    return finish_info(info, se, sm, desc->replicas);
}

// ---------------------------------------------------------------------------
// 2. XY / Heisenberg sweeps
// ---------------------------------------------------------------------------

typedef struct vec_job {
    const bm_lattice_heisenberg_desc *d;
    spin_geo g;
    float *spins;
    const float *cpl; // [nrep][4] {cj, ch, bk, 0}
    uint32_t r_begin;
    uint32_t color;
    uint32_t c2;
    int pass; // 0 overrelaxation, 1 heatbath/metropolis
    uint32_t k0, k1;
    uint64_t total_rows;
} vec_job;

static void vec_normalize(float *s, uint32_t nc)
{
    float n2 = 0.0f;
    for (uint32_t c = 0u; c < nc; c++) n2 += s[c] * s[c];
    if (n2 > 0.0f) {
        const float inv = 1.0f / sqrtf(n2);
        for (uint32_t c = 0u; c < nc; c++) s[c] *= inv;
    }
}

static void vec_site(const vec_job *jb, uint32_t r, uint64_t v, float *s,
                     const float *h /* scaled local field */)
{
    const uint32_t nc = jb->d->n_comp;
    const float *cp = jb->cpl + (size_t)(r - jb->r_begin) * 4u;
    float hh2 = 0.0f;
    for (uint32_t c = 0u; c < nc; c++) hh2 += h[c] * h[c];
    if (jb->pass == 0) {
        if (!(hh2 > 0.0f)) return;
        float sh = 0.0f;
        for (uint32_t c = 0u; c < nc; c++) sh += s[c] * h[c];
        const float f = 2.0f * sh / hh2;
        for (uint32_t c = 0u; c < nc; c++) s[c] = f * h[c] - s[c];
        vec_normalize(s, nc);
        return;
    }
    const float bk = cp[2];
    if (jb->d->update == BM_LATTICE_METROPOLIS) {
        uint32_t wd[4];
        philox10((uint32_t)v, r, jb->c2, 0u, jb->k0, jb->k1, wd);
        float dir[3] = {0.0f, 0.0f, 0.0f};
        if (nc == 3u) {
            const float gz = 2.0f * uni_f(wd[0]) - 1.0f;
            float sn, cs;
            lat_sincos_turn(uni_f(wd[1]), &sn, &cs);
            const float gr = sqrtf(fmaxf(0.0f, (1.0f - gz) * (1.0f + gz)));
            dir[0] = gr * cs;
            dir[1] = gr * sn;
            dir[2] = gz;
        } else {
            lat_sincos_turn(uni_f(wd[0]), &dir[1], &dir[0]);
        }
        const float rad = jb->d->metro_step * uni_f(wd[2]);
        float sp[3];
        for (uint32_t c = 0u; c < nc; c++) sp[c] = s[c] + rad * dir[c];
        float n2 = 0.0f;
        for (uint32_t c = 0u; c < nc; c++) n2 += sp[c] * sp[c];
        if (!(n2 > 0.0f)) return;
        vec_normalize(sp, nc);
        float de = 0.0f;
        for (uint32_t c = 0u; c < nc; c++) de -= (sp[c] - s[c]) * h[c];
        if (de <= 0.0f || uni_f(wd[3]) < lat_expf(-bk * de)) {
            for (uint32_t c = 0u; c < nc; c++) s[c] = sp[c];
        }
        return;
    }
    const float hh = sqrtf(hh2);
    const float a = bk * hh;
    float n[3] = {0.0f, 0.0f, 0.0f};
    if (hh > 0.0f) {
        for (uint32_t c = 0u; c < nc; c++) n[c] = h[c] / hh;
    }
    if (nc == 3u) {
        uint32_t wd[4];
        philox10((uint32_t)v, r, jb->c2, 0u, jb->k0, jb->k1, wd);
        const float u1 = uni_f(wd[0]);
        float omc;
        if (a > 0.0f) {
            const float em = -lat_expm1f(-2.0f * a);
            omc = -lat_log1pf(-(1.0f - u1) * em) / a;
        } else {
            omc = 2.0f * (1.0f - u1);
        }
        if (omc > 2.0f) omc = 2.0f;
        const float gz = 2.0f * uni_f(wd[1]) - 1.0f;
        float sn, cs;
        lat_sincos_turn(uni_f(wd[2]), &sn, &cs);
        const float gr = sqrtf(fmaxf(0.0f, (1.0f - gz) * (1.0f + gz)));
        float gv[3] = {gr * cs, gr * sn, gz};
        if (!(hh > 0.0f)) {
            s[0] = gv[0];
            s[1] = gv[1];
            s[2] = gv[2];
            vec_normalize(s, 3u);
            return;
        }
        const float gn = gv[0] * n[0] + gv[1] * n[1] + gv[2] * n[2];
        float t[3] = {gv[0] - gn * n[0], gv[1] - gn * n[1], gv[2] - gn * n[2]};
        float tn2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
        if (!(tn2 > 0.0f)) {
            const float e[3] = {fabsf(n[0]) < 0.5f ? 1.0f : 0.0f,
                                fabsf(n[0]) < 0.5f ? 0.0f : 1.0f, 0.0f};
            t[0] = e[1] * n[2] - e[2] * n[1];
            t[1] = e[2] * n[0] - e[0] * n[2];
            t[2] = e[0] * n[1] - e[1] * n[0];
            tn2 = t[0] * t[0] + t[1] * t[1] + t[2] * t[2];
        }
        const float ti = 1.0f / sqrtf(tn2);
        const float c0 = 1.0f - omc;
        const float c1 = sqrtf(fmaxf(0.0f, omc * (2.0f - omc)));
        for (int c = 0; c < 3; c++) s[c] = c0 * n[c] + c1 * t[c] * ti;
        vec_normalize(s, 3u);
        return;
    }
    // O(2): Best-Fisher von Mises sampling of the angle to n; above
    // LAT_VM_GAUSS_MIN where float32 (1 - rho)^2 loses precision, use the
    // small-angle Gaussian limit (and exact T -> 0 alignment above
    // LAT_VM_ALIGN_MIN, including +INFINITY).
    if (!(a > 0.0f)) {
        uint32_t wd[4];
        philox10((uint32_t)v, r, jb->c2, 0u, jb->k0, jb->k1, wd);
        lat_sincos_turn(uni_f(wd[0]), &s[1], &s[0]);
        vec_normalize(s, 2u);
        return;
    }
    if (a >= LAT_VM_ALIGN_MIN) {
        s[0] = n[0];
        s[1] = n[1];
        vec_normalize(s, 2u);
        return;
    }
    if (a >= LAT_VM_GAUSS_MIN) {
        uint32_t wd[4];
        philox10((uint32_t)v, r, jb->c2, 0u, jb->k0, jb->k1, wd);
        const float u1 = uni_f(wd[0]), u2 = uni_f(wd[1]);
        float sc_s, sc_c;
        lat_sincos_turn(u2, &sc_s, &sc_c);
        const float theta =
            sqrtf(fmaxf(0.0f, -2.0f * lat_logf(u1))) * sc_c / sqrtf(a);
        float sth, cth;
        lat_sincos_turn(theta * LAT_INV_TWO_PI, &sth, &cth);
        const float o0 = cth * n[0] - sth * n[1];
        const float o1 = cth * n[1] + sth * n[0];
        s[0] = o0;
        s[1] = o1;
        vec_normalize(s, 2u);
        return;
    }
    const float s4 = sqrtf(1.0f + 4.0f * a * a);
    const float tau = 1.0f + s4;
    const float rho = 2.0f * a * tau / ((s4 + 1.0f) * (tau + sqrtf(2.0f * tau)));
    const float inv_r = 2.0f * rho / (1.0f + rho * rho);
    const float kr = a * (1.0f + rho * rho) / (2.0f * rho);
    for (uint32_t t = 0u; t < BM_LATTICE_MAX_TRIALS; t++) {
        uint32_t wd[4];
        philox10((uint32_t)v, r, jb->c2, t, jb->k0, jb->k1, wd);
        const float u1 = uni_f(wd[0]), u2 = uni_f(wd[1]), u3 = uni_f(wd[2]);
        float zs, z;
        lat_sincos_turn(0.5f * u1, &zs, &z);
        const float f = (inv_r + z) / (1.0f + inv_r * z);
        const float c = kr - a * f;
        if (c * (2.0f - c) - u2 > 0.0f || lat_logf(c / u2) + 1.0f - c >= 0.0f) {
            const float cth = f;
            float sth = sqrtf(fmaxf(0.0f, (1.0f - f) * (1.0f + f)));
            if (u3 < 0.5f) sth = -sth;
            const float o0 = cth * n[0] - sth * n[1];
            const float o1 = cth * n[1] + sth * n[0];
            s[0] = o0;
            s[1] = o1;
            vec_normalize(s, 2u);
            return;
        }
    }
}

static void vec_row(const vec_job *jb, uint32_t r, uint64_t rr)
{
    const spin_geo *g = &jb->g;
    const uint32_t nx = g->nx, ny = g->ny, nz = g->nz, dim = g->dim;
    const uint32_t nc = jb->d->n_comp;
    const uint32_t y = (uint32_t)(rr % ny), z = (uint32_t)(rr / ny);
    float *rep = jb->spins + (uint64_t)r * g->n * nc;
    float *cur = rep + rr * nx * nc;
    const float *ym = cur, *yp = cur, *zm = cur, *zp = cur;
    if (dim >= 2u) {
        ym = rep + ((uint64_t)z * ny + (y == 0u ? ny - 1u : y - 1u)) * nx * nc;
        yp = rep + ((uint64_t)z * ny + (y + 1u == ny ? 0u : y + 1u)) * nx * nc;
    }
    if (dim == 3u) {
        zm = rep + ((uint64_t)(z == 0u ? nz - 1u : z - 1u) * ny + y) * nx * nc;
        zp = rep + ((uint64_t)(z + 1u == nz ? 0u : z + 1u) * ny + y) * nx * nc;
    }
    const float *cp = jb->cpl + (size_t)(r - jb->r_begin) * 4u;
    const uint32_t off = (jb->color + y + z) & 1u;
    for (uint32_t x = off; x < nx; x += 2u) {
        const uint32_t xl = x == 0u ? nx - 1u : x - 1u;
        const uint32_t xr = x + 1u == nx ? 0u : x + 1u;
        float sum[3] = {0.0f, 0.0f, 0.0f};
        for (uint32_t c = 0u; c < nc; c++) {
            float t = cur[xl * nc + c] + cur[xr * nc + c];
            if (dim >= 2u) t += ym[x * nc + c] + yp[x * nc + c];
            if (dim == 3u) t += zm[x * nc + c] + zp[x * nc + c];
            sum[c] = t;
        }
        float h[3];
        for (uint32_t c = 0u; c < nc; c++) h[c] = cp[0] * sum[c];
        h[0] += cp[1];
        vec_site(jb, r, rr * nx + x, cur + x * nc, h);
    }
}

static void vec_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    const vec_job *jb = (const vec_job *)vctx;
    const uint64_t lo = jb->total_rows * idx / chunks;
    const uint64_t hi = jb->total_rows * (idx + 1u) / chunks;
    for (uint64_t row = lo; row < hi; row++) {
        const uint32_t r = jb->r_begin + (uint32_t)(row / jb->g.rows);
        vec_row(jb, r, row % jb->g.rows);
    }
}

HIDDEN bm_status bm_cpu_lattice_heisenberg_range_f32(
    const bm_lattice_heisenberg_desc *d, const float *spins_in,
    float *spins_out, const float *beta, const float *field, float *obs_out,
    uint32_t r_begin, uint32_t r_end, uint32_t nt, double *sum_e,
    double *sum_m)
{
    if (r_end <= r_begin) return BM_OK;
    const spin_geo g = make_spin_geo(d->nx, d->ny, d->nz);
    const uint32_t nrep = r_end - r_begin, nc = d->n_comp;
    int f = bm_lattice_check_beta_field(beta, field, r_begin, r_end);
    f |= run_check(2, spins_in, (uint64_t)r_begin * g.n,
                   (uint64_t)nrep * g.n, 0u, nc, nt);
    if (f != LAT_OK) return flags_to_status(f);
    float *cpl = (float *)malloc((size_t)nrep * 4u * sizeof(float));
    if (cpl == NULL) return BM_ERR_MEMORY;
    for (uint32_t r = r_begin; r < r_end; r++) {
        bm_lattice_vec_coupling(d->coupling, beta[r],
                                field != NULL ? field[r] : 0.0f,
                                cpl + (size_t)(r - r_begin) * 4u);
    }
    par_copy(spins_in + (uint64_t)r_begin * g.n * nc,
             spins_out + (uint64_t)r_begin * g.n * nc,
             (uint64_t)nrep * g.n * nc * sizeof(float), nt);
    vec_job jb;
    memset(&jb, 0, sizeof jb);
    jb.d = d;
    jb.g = g;
    jb.spins = spins_out;
    jb.cpl = cpl;
    jb.r_begin = r_begin;
    jb.k0 = (uint32_t)d->seed;
    jb.k1 = (uint32_t)(d->seed >> 32);
    jb.total_rows = (uint64_t)nrep * g.rows;
    const uint32_t chunks = pick_chunks(jb.total_rows, nt);
    for (uint32_t s = 0u; s < d->n_sweeps; s++) {
        jb.c2 = d->sweep_offset + s;
        for (uint32_t o = 0u; o < d->n_overrelax; o++) {
            jb.pass = 0;
            for (uint32_t c = 0u; c < 2u; c++) {
                jb.color = c;
                bm_pool_run(vec_part, &jb, nt, chunks);
            }
        }
        if (d->update != BM_LATTICE_UPDATE_NONE) {
            jb.pass = 1;
            for (uint32_t c = 0u; c < 2u; c++) {
                jb.color = c;
                bm_pool_run(vec_part, &jb, nt, chunks);
            }
        }
    }
    free(cpl);
    if (obs_out == NULL && sum_e == NULL && sum_m == NULL) return BM_OK;
    const int of = spin_obs_run(2, spins_out, &g, nc, 0u, (double)d->coupling,
                                field, 0u, r_begin, r_end, 1, obs_out,
                                BM_LATTICE_SWEEP_OBS, sum_e, sum_m, nt);
    if (of < 0) return BM_ERR_MEMORY;
    return flags_to_status(of);
}

bm_status bm_cpu_lattice_heisenberg_sweep_f32(
    const bm_lattice_heisenberg_desc *desc, const float *spins_in,
    float *spins_out, const float *beta, const float *field, float *obs_out,
    const bm_lattice_params *params, bm_lattice_info *info)
{
    bm_status st = bm_lattice_heisenberg_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_lattice_params_check(params);
    if (st != BM_OK) return st;
    if (spins_in == NULL || spins_out == NULL || beta == NULL) return BM_ERR_ARG;
    const uint64_t n = (uint64_t)desc->nx * desc->ny * desc->nz *
                       desc->replicas * desc->n_comp * 4u;
    const size_t ob = (size_t)desc->replicas * BM_LATTICE_SWEEP_OBS * 4u;
    if (ptr_overlap(spins_in, n, spins_out, n) ||
        ptr_overlap(obs_out, ob, spins_out, n) ||
        ptr_overlap(obs_out, ob, spins_in, n)) {
        return BM_ERR_ARG;
    }
    double se = 0.0, sm = 0.0;
    st = bm_cpu_lattice_heisenberg_range_f32(
        desc, spins_in, spins_out, beta, field, obs_out, 0u, desc->replicas,
        resolve_threads(params), info != NULL ? &se : NULL,
        info != NULL ? &sm : NULL);
    if (st != BM_OK) return st;
    return finish_info(info, se, sm, desc->replicas);
}

// ---------------------------------------------------------------------------
// Gauge geometry & SU(2)/SU(3) algebra
// ---------------------------------------------------------------------------

typedef struct gauge_geo {
    uint32_t L[4];
    uint64_t st[4];
    uint64_t V;
} gauge_geo;

static gauge_geo make_gauge_geo(uint32_t nx, uint32_t ny, uint32_t nz,
                                uint32_t nt)
{
    gauge_geo g;
    g.L[0] = nx;
    g.L[1] = ny;
    g.L[2] = nz;
    g.L[3] = nt;
    g.st[0] = 1u;
    g.st[1] = nx;
    g.st[2] = (uint64_t)nx * ny;
    g.st[3] = (uint64_t)nx * ny * nz;
    g.V = g.st[3] * nt;
    return g;
}

static inline void site_coords(const gauge_geo *g, uint64_t v, uint32_t c[4])
{
    c[0] = (uint32_t)(v % g->L[0]);
    c[1] = (uint32_t)((v / g->st[1]) % g->L[1]);
    c[2] = (uint32_t)((v / g->st[2]) % g->L[2]);
    c[3] = (uint32_t)(v / g->st[3]);
}

static inline uint64_t shift_up(const gauge_geo *g, uint64_t v, uint32_t cm,
                                int mu)
{
    return cm + 1u == g->L[mu] ? v - (uint64_t)(g->L[mu] - 1u) * g->st[mu]
                               : v + g->st[mu];
}

static inline uint64_t shift_dn(const gauge_geo *g, uint64_t v, uint32_t cm,
                                int mu)
{
    return cm == 0u ? v + (uint64_t)(g->L[mu] - 1u) * g->st[mu]
                    : v - g->st[mu];
}

// Site reached from coords c by k steps along mu (k >= 0), any k.
static inline uint64_t shift_k(const gauge_geo *g, uint64_t v, uint32_t cm,
                               int mu, uint32_t k)
{
    const uint32_t L = g->L[mu];
    const uint32_t kk = k % L;
    const uint32_t nc = cm + kk;
    if (nc >= L) return v + (uint64_t)kk * g->st[mu] - (uint64_t)L * g->st[mu];
    return v + (uint64_t)kk * g->st[mu];
}

// Quaternion a0 + i a.sigma.
static inline void q_mul(const float *a, const float *b, float *c)
{
    const float r0 = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3];
    const float r1 = a[0] * b[1] + b[0] * a[1] - (a[2] * b[3] - a[3] * b[2]);
    const float r2 = a[0] * b[2] + b[0] * a[2] - (a[3] * b[1] - a[1] * b[3]);
    const float r3 = a[0] * b[3] + b[0] * a[3] - (a[1] * b[2] - a[2] * b[1]);
    c[0] = r0;
    c[1] = r1;
    c[2] = r2;
    c[3] = r3;
}

static inline void q_conj(const float *a, float *c)
{
    c[0] = a[0];
    c[1] = -a[1];
    c[2] = -a[2];
    c[3] = -a[3];
}

static inline void q_normalize(float *q)
{
    const float n2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if (n2 > 0.0f) {
        const float inv = 1.0f / sqrtf(n2);
        for (int i = 0; i < 4; i++) q[i] *= inv;
    }
}

// 3x3 complex row-major interleaved.
static inline void m3_mul_nn(const float *a, const float *b, float *c)
{
    float t[18];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            float re = 0.0f, im = 0.0f;
            for (int k = 0; k < 3; k++) {
                const float ar = a[2 * (3 * i + k)], ai = a[2 * (3 * i + k) + 1];
                const float br = b[2 * (3 * k + j)], bi = b[2 * (3 * k + j) + 1];
                re += ar * br - ai * bi;
                im += ar * bi + ai * br;
            }
            t[2 * (3 * i + j)] = re;
            t[2 * (3 * i + j) + 1] = im;
        }
    }
    memcpy(c, t, sizeof t);
}

// c = a * b^dagger
static inline void m3_mul_nd(const float *a, const float *b, float *c)
{
    float t[18];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            float re = 0.0f, im = 0.0f;
            for (int k = 0; k < 3; k++) {
                const float ar = a[2 * (3 * i + k)], ai = a[2 * (3 * i + k) + 1];
                const float br = b[2 * (3 * j + k)], bi = -b[2 * (3 * j + k) + 1];
                re += ar * br - ai * bi;
                im += ar * bi + ai * br;
            }
            t[2 * (3 * i + j)] = re;
            t[2 * (3 * i + j) + 1] = im;
        }
    }
    memcpy(c, t, sizeof t);
}

// c = a^dagger * b
static inline void m3_mul_dn(const float *a, const float *b, float *c)
{
    float t[18];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            float re = 0.0f, im = 0.0f;
            for (int k = 0; k < 3; k++) {
                const float ar = a[2 * (3 * k + i)], ai = -a[2 * (3 * k + i) + 1];
                const float br = b[2 * (3 * k + j)], bi = b[2 * (3 * k + j) + 1];
                re += ar * br - ai * bi;
                im += ar * bi + ai * br;
            }
            t[2 * (3 * i + j)] = re;
            t[2 * (3 * i + j) + 1] = im;
        }
    }
    memcpy(c, t, sizeof t);
}

// Re Tr(a b^dagger) = sum a_ij conj(b_ij), real part.
static inline float m3_retr_nd(const float *a, const float *b)
{
    float s = 0.0f;
    for (int i = 0; i < 18; i++) s += a[i] * b[i];
    return s;
}

static inline void m3_identity(float *u)
{
    memset(u, 0, 18u * sizeof(float));
    u[0] = 1.0f;
    u[8] = 1.0f;
    u[16] = 1.0f;
}

static void m3_reunit(float *u)
{
    float *a = u, *b = u + 6, *c = u + 12;
    float n = 0.0f;
    for (int k = 0; k < 6; k++) n += a[k] * a[k];
    float inv = 1.0f / sqrtf(n);
    for (int k = 0; k < 6; k++) a[k] *= inv;
    float dr = 0.0f, di = 0.0f;
    for (int k = 0; k < 3; k++) {
        dr += a[2 * k] * b[2 * k] + a[2 * k + 1] * b[2 * k + 1];
        di += a[2 * k] * b[2 * k + 1] - a[2 * k + 1] * b[2 * k];
    }
    for (int k = 0; k < 3; k++) {
        b[2 * k] -= dr * a[2 * k] - di * a[2 * k + 1];
        b[2 * k + 1] -= dr * a[2 * k + 1] + di * a[2 * k];
    }
    n = 0.0f;
    for (int k = 0; k < 6; k++) n += b[k] * b[k];
    inv = 1.0f / sqrtf(n);
    for (int k = 0; k < 6; k++) b[k] *= inv;
    for (int k = 0; k < 3; k++) {
        const int k1 = (k + 1) % 3, k2 = (k + 2) % 3;
        const float xr = a[2 * k1] * b[2 * k2] - a[2 * k1 + 1] * b[2 * k2 + 1] -
                         (a[2 * k2] * b[2 * k1] - a[2 * k2 + 1] * b[2 * k1 + 1]);
        const float xi = a[2 * k1] * b[2 * k2 + 1] + a[2 * k1 + 1] * b[2 * k2] -
                         (a[2 * k2] * b[2 * k1 + 1] + a[2 * k2 + 1] * b[2 * k1]);
        c[2 * k] = xr;
        c[2 * k + 1] = -xi;
    }
}

// SU(2) element with x0 drawn from sqrt(1 - x0^2) exp(alpha x0): Kennedy-
// Pendleton for alpha >= 2, Creutz below. Returns 0 when every trial was
// rejected (the caller keeps its link).
static int su2_sample(float alpha, uint32_t v, uint32_t r, uint32_t c2,
                      uint32_t k0, uint32_t k1, float *x)
{
    float omc = -1.0f;
    for (uint32_t t = 0u; t < BM_LATTICE_MAX_TRIALS; t++) {
        uint32_t wd[4];
        philox10(v, r, c2, t, k0, k1, wd);
        if (alpha >= LAT_KP_ALPHA) {
            const float r1 = uni_f(wd[0]), r2 = uni_f(wd[1]);
            const float r3 = uni_f(wd[2]), r4 = uni_f(wd[3]);
            float sn, cc;
            lat_sincos_turn(r2, &sn, &cc);
            const float dl = -(lat_logf(r1) + cc * cc * lat_logf(r3)) / alpha;
            if (r4 * r4 <= 1.0f - 0.5f * dl) {
                omc = dl;
                break;
            }
        } else {
            const float u = uni_f(wd[0]), ra = uni_f(wd[1]);
            float o;
            if (alpha > 0.0f) {
                const float em = -lat_expm1f(-2.0f * alpha);
                o = -lat_log1pf(-(1.0f - u) * em) / alpha;
            } else {
                o = 2.0f * (1.0f - u);
            }
            if (o > 2.0f) o = 2.0f;
            if (ra * ra <= o * (2.0f - o)) {
                omc = o;
                break;
            }
        }
    }
    if (omc < 0.0f) return 0;
    uint32_t wd[4];
    philox10(v, r, c2, BM_LATTICE_MAX_TRIALS, k0, k1, wd);
    const float z = 2.0f * uni_f(wd[0]) - 1.0f;
    float sn, cs;
    lat_sincos_turn(uni_f(wd[1]), &sn, &cs);
    const float rz = sqrtf(fmaxf(0.0f, (1.0f - z) * (1.0f + z)));
    const float sx = sqrtf(fmaxf(0.0f, omc * (2.0f - omc)));
    x[0] = 1.0f - omc;
    x[1] = sx * rz * cs;
    x[2] = sx * rz * sn;
    x[3] = sx * z;
    return 1;
}

typedef struct gauge_job {
    int su3;
    gauge_geo g;
    float *links;
    const float *beta; // full array, global replica index
    uint32_t r_begin;
    uint32_t mu;
    uint32_t parity;
    int pass; // 0 overrelaxation, 1 heatbath
    uint32_t c2base; // 16 (sweep_offset + s)
    uint32_t k0, k1;
    uint64_t total_rows;
    uint64_t rows; // V / nx
} gauge_job;

static inline const float *lnk(const gauge_job *jb, uint32_t r, int mu,
                               uint64_t v)
{
    const uint32_t nf = jb->su3 ? 18u : 4u;
    return jb->links + ((((uint64_t)r * 4u + (uint64_t)mu) * jb->g.V) + v) * nf;
}

static void su2_staple(const gauge_job *jb, uint32_t r, int mu, uint64_t v,
                       const uint32_t c[4], float *A)
{
    const gauge_geo *g = &jb->g;
    A[0] = A[1] = A[2] = A[3] = 0.0f;
    const uint64_t vpm = shift_up(g, v, c[mu], mu);
    for (int nu = 0; nu < 4; nu++) {
        if (nu == mu) continue;
        const uint64_t vpn = shift_up(g, v, c[nu], nu);
        const uint64_t vmn = shift_dn(g, v, c[nu], nu);
        const uint64_t vpmmn = shift_dn(g, vpm, c[nu], nu);
        float t[4], u[4], w[4];
        // U_nu(x+mu) U_mu(x+nu)^+ U_nu(x)^+
        q_conj(lnk(jb, r, mu, vpn), u);
        q_mul(lnk(jb, r, nu, vpm), u, t);
        q_conj(lnk(jb, r, nu, v), u);
        q_mul(t, u, w);
        for (int i = 0; i < 4; i++) A[i] += w[i];
        // U_nu(x+mu-nu)^+ U_mu(x-nu)^+ U_nu(x-nu)
        q_mul(lnk(jb, r, mu, vmn), lnk(jb, r, nu, vpmmn), t);
        q_conj(t, u);
        q_mul(u, lnk(jb, r, nu, vmn), w);
        for (int i = 0; i < 4; i++) A[i] += w[i];
    }
}

static void su3_staple(const gauge_job *jb, uint32_t r, int mu, uint64_t v,
                       const uint32_t c[4], float *A, int spatial_only)
{
    const gauge_geo *g = &jb->g;
    memset(A, 0, 18u * sizeof(float));
    const uint64_t vpm = shift_up(g, v, c[mu], mu);
    for (int nu = 0; nu < 4; nu++) {
        if (nu == mu || (spatial_only && nu == 3)) continue;
        const uint64_t vpn = shift_up(g, v, c[nu], nu);
        const uint64_t vmn = shift_dn(g, v, c[nu], nu);
        const uint64_t vpmmn = shift_dn(g, vpm, c[nu], nu);
        float t[18], w[18];
        m3_mul_nd(lnk(jb, r, nu, vpm), lnk(jb, r, mu, vpn), t);
        m3_mul_nd(t, lnk(jb, r, nu, v), w);
        for (int i = 0; i < 18; i++) A[i] += w[i];
        m3_mul_nn(lnk(jb, r, mu, vmn), lnk(jb, r, nu, vpmmn), t);
        m3_mul_dn(t, lnk(jb, r, nu, vmn), w);
        for (int i = 0; i < 18; i++) A[i] += w[i];
    }
}

static void su2_update_link(const gauge_job *jb, uint32_t r, uint64_t v,
                            const uint32_t c[4])
{
    const int mu = (int)jb->mu;
    float A[4];
    su2_staple(jb, r, mu, v, c, A);
    float *U = (float *)lnk(jb, r, mu, v);
    const float k = sqrtf(A[0] * A[0] + A[1] * A[1] + A[2] * A[2] + A[3] * A[3]);
    float Vd[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    if (k > 0.0f) {
        Vd[0] = A[0] / k;
        Vd[1] = -A[1] / k;
        Vd[2] = -A[2] / k;
        Vd[3] = -A[3] / k;
    }
    float out[4];
    if (jb->pass == 0) {
        if (!(k > 0.0f)) return;
        float uc[4], t[4];
        q_conj(U, uc);
        q_mul(Vd, uc, t);
        q_mul(t, Vd, out);
    } else {
        float x[4];
        const float alpha = jb->beta[r] * k;
        if (!su2_sample(alpha, (uint32_t)v, r, jb->c2base + 4u * jb->mu,
                        jb->k0, jb->k1, x)) {
            return;
        }
        q_mul(x, Vd, out);
    }
    q_normalize(out);
    memcpy(U, out, sizeof out);
}

static const int k_sub[3][2] = {{0, 1}, {1, 2}, {0, 2}};

static inline void apply_sub(float *m, int i, int j, const float *r)
{
    // rows i, j <- [[r0 + i r3, r2 + i r1], [-r2 + i r1, r0 - i r3]] rows
    for (int k = 0; k < 3; k++) {
        const float ar = m[2 * (3 * i + k)], ai = m[2 * (3 * i + k) + 1];
        const float br = m[2 * (3 * j + k)], bi = m[2 * (3 * j + k) + 1];
        m[2 * (3 * i + k)] = r[0] * ar - r[3] * ai + r[2] * br - r[1] * bi;
        m[2 * (3 * i + k) + 1] = r[0] * ai + r[3] * ar + r[2] * bi + r[1] * br;
        m[2 * (3 * j + k)] = -r[2] * ar - r[1] * ai + r[0] * br + r[3] * bi;
        m[2 * (3 * j + k) + 1] = -r[2] * ai + r[1] * ar + r[0] * bi - r[3] * br;
    }
}

static void su3_update_link(const gauge_job *jb, uint32_t r, uint64_t v,
                            const uint32_t c[4])
{
    const int mu = (int)jb->mu;
    float A[18], W[18];
    su3_staple(jb, r, mu, v, c, A, 0);
    float *U = (float *)lnk(jb, r, mu, v);
    float Ul[18];
    memcpy(Ul, U, sizeof Ul);
    m3_mul_nn(Ul, A, W);
    for (int gi = 0; gi < 3; gi++) {
        const int i = k_sub[gi][0], j = k_sub[gi][1];
        const float ar = W[2 * (3 * i + i)], ai = W[2 * (3 * i + i) + 1];
        const float br = W[2 * (3 * i + j)], bi = W[2 * (3 * i + j) + 1];
        const float cr = W[2 * (3 * j + i)], ci = W[2 * (3 * j + i) + 1];
        const float dr = W[2 * (3 * j + j)], di = W[2 * (3 * j + j) + 1];
        const float q[4] = {0.5f * (ar + dr), 0.5f * (bi + ci),
                            0.5f * (br - cr), 0.5f * (ai - di)};
        const float k = sqrtf(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
        float Vd[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        if (k > 0.0f) {
            Vd[0] = q[0] / k;
            Vd[1] = -q[1] / k;
            Vd[2] = -q[2] / k;
            Vd[3] = -q[3] / k;
        }
        float rr[4];
        if (jb->pass == 0) {
            if (!(k > 0.0f)) continue;
            q_mul(Vd, Vd, rr);
        } else {
            float x[4];
            const float alpha = 2.0f * jb->beta[r] * k / 3.0f;
            if (!su2_sample(alpha, (uint32_t)v, r,
                            jb->c2base + 4u * jb->mu + (uint32_t)gi, jb->k0,
                            jb->k1, x)) {
                continue;
            }
            q_mul(x, Vd, rr);
        }
        apply_sub(Ul, i, j, rr);
        apply_sub(W, i, j, rr);
    }
    m3_reunit(Ul);
    memcpy(U, Ul, sizeof Ul);
}

static void gauge_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    const gauge_job *jb = (const gauge_job *)vctx;
    const uint64_t lo = jb->total_rows * idx / chunks;
    const uint64_t hi = jb->total_rows * (idx + 1u) / chunks;
    const uint32_t nx = jb->g.L[0];
    for (uint64_t row = lo; row < hi; row++) {
        const uint32_t r = jb->r_begin + (uint32_t)(row / jb->rows);
        const uint64_t rr = row % jb->rows;
        const uint64_t v0 = rr * nx;
        uint32_t c[4];
        site_coords(&jb->g, v0, c);
        const uint32_t off = (jb->parity + c[1] + c[2] + c[3]) & 1u;
        for (uint32_t x = off; x < nx; x += 2u) {
            c[0] = x;
            if (jb->su3) su3_update_link(jb, r, v0 + x, c);
            else su2_update_link(jb, r, v0 + x, c);
        }
    }
}

// Gauge observables per replica: accumulator channels.
enum {
    GA_P = 0,
    GA_PS = 1,
    GA_PT = 2,
    GA_RECT = 3,
    GA_LRE = 4,
    GA_LIM = 5,
    GA_P0 = 6,
    GA_LINK = 7,
    GA_HEAD = 8
};

typedef struct gobs_job {
    int su3;
    gauge_geo g;
    const float *links; // one replica [4][V][nf]
    uint32_t r_max, t_max;
    int plaq_only;      // unsmeared plaquette pass: write channel GA_P0 only
    int sweep_layout;   // only P, Polyakov, link
    uint32_t n_acc;
    double *partial; // [chunks][n_acc]
} gobs_job;

static inline const float *glnk(const gobs_job *jb, int mu, uint64_t v)
{
    const uint32_t nf = jb->su3 ? 18u : 4u;
    return jb->links + ((uint64_t)mu * jb->g.V + v) * nf;
}

// Running product helpers for loops.
static inline void gmul(int su3, const float *a, const float *b, float *c)
{
    if (su3) m3_mul_nn(a, b, c);
    else q_mul(a, b, c);
}

static inline void gident(int su3, float *u)
{
    if (su3) {
        m3_identity(u);
    } else {
        u[0] = 1.0f;
        u[1] = u[2] = u[3] = 0.0f;
    }
}

// Re Tr(a b^dagger) / N.
static inline double gretr_nd(int su3, const float *a, const float *b)
{
    if (su3) return (double)m3_retr_nd(a, b) / 3.0;
    return (double)(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]);
}

static void gobs_site(const gobs_job *jb, uint64_t v, double *acc)
{
    const gauge_geo *g = &jb->g;
    const int su3 = jb->su3;
    uint32_t c[4];
    site_coords(g, v, c);
    float a[18], b[18], t[18];
    for (int mu = 0; mu < 4; mu++) {
        const uint64_t vpm = shift_up(g, v, c[mu], mu);
        if (!jb->plaq_only) {
            const float *u = glnk(jb, mu, v);
            acc[GA_LINK] += su3 ? (double)(u[0] + u[8] + u[16]) / 3.0
                                : (double)u[0];
        }
        for (int nu = mu + 1; nu < 4; nu++) {
            const uint64_t vpn = shift_up(g, v, c[nu], nu);
            // U_mu(x) U_nu(x+mu) vs U_nu(x) U_mu(x+nu)
            gmul(su3, glnk(jb, mu, v), glnk(jb, nu, vpm), a);
            gmul(su3, glnk(jb, nu, v), glnk(jb, mu, vpn), b);
            const double p = gretr_nd(su3, a, b);
            if (jb->plaq_only) {
                acc[GA_P0] += p;
                continue;
            }
            acc[GA_P] += p;
            acc[nu == 3 ? GA_PT : GA_PS] += p;
            if (jb->sweep_layout) continue;
            // 2 mu x 1 nu: U_mu(x) U_mu(x+mu) U_nu(x+2mu) vs
            // U_nu(x) U_mu(x+nu) U_mu(x+mu+nu)
            const uint64_t vp2m = shift_up(g, vpm, (c[mu] + 1u) % g->L[mu], mu);
            const uint64_t vpmn = shift_up(g, vpm, c[nu], nu);
            gmul(su3, glnk(jb, mu, v), glnk(jb, mu, vpm), a);
            gmul(su3, a, glnk(jb, nu, vp2m), t);
            gmul(su3, glnk(jb, nu, v), glnk(jb, mu, vpn), a);
            gmul(su3, a, glnk(jb, mu, vpmn), b);
            acc[GA_RECT] += gretr_nd(su3, t, b);
            // 1 mu x 2 nu: U_mu(x) U_nu(x+mu) U_nu(x+mu+nu) vs
            // U_nu(x) U_nu(x+nu) U_mu(x+2nu)
            const uint64_t vp2n = shift_up(g, vpn, (c[nu] + 1u) % g->L[nu], nu);
            gmul(su3, glnk(jb, mu, v), glnk(jb, nu, vpm), a);
            gmul(su3, a, glnk(jb, nu, vpmn), t);
            gmul(su3, glnk(jb, nu, v), glnk(jb, nu, vpn), a);
            gmul(su3, a, glnk(jb, mu, vp2n), b);
            acc[GA_RECT] += gretr_nd(su3, t, b);
        }
    }
    if (jb->plaq_only) return;
    if (c[3] == 0u) {
        float p[18];
        gident(su3, p);
        uint64_t w = v;
        for (uint32_t tt = 0u; tt < g->L[3]; tt++) {
            gmul(su3, p, glnk(jb, 3, w), t);
            memcpy(p, t, (su3 ? 18u : 4u) * sizeof(float));
            w += g->st[3];
        }
        if (su3) {
            acc[GA_LRE] += (double)(p[0] + p[8] + p[16]) / 3.0;
            acc[GA_LIM] += (double)(p[1] + p[9] + p[17]) / 3.0;
        } else {
            acc[GA_LRE] += (double)p[0];
        }
    }
    if (jb->sweep_layout || jb->r_max == 0u) return;
    float s0[18], tl[18], tr[18], stp[18], m1[18], m2[18];
    const uint32_t nf = su3 ? 18u : 4u;
    for (int i = 0; i < 3; i++) {
        for (uint32_t R = 1u; R <= jb->r_max; R++) {
            gident(su3, s0);
            for (uint32_t k = 0u; k < R; k++) {
                const uint64_t w = shift_k(g, v, c[i], i, k);
                gmul(su3, s0, glnk(jb, i, w), t);
                memcpy(s0, t, nf * sizeof(float));
            }
            const uint64_t vR = shift_k(g, v, c[i], i, R);
            uint32_t cR[4] = {c[0], c[1], c[2], c[3]};
            cR[i] = (c[i] + R) % g->L[i];
            gident(su3, tl);
            gident(su3, tr);
            for (uint32_t T = 1u; T <= jb->t_max; T++) {
                const uint64_t wl = shift_k(g, v, c[3], 3, T - 1u);
                const uint64_t wr = shift_k(g, vR, cR[3], 3, T - 1u);
                gmul(su3, tl, glnk(jb, 3, wl), t);
                memcpy(tl, t, nf * sizeof(float));
                gmul(su3, tr, glnk(jb, 3, wr), t);
                memcpy(tr, t, nf * sizeof(float));
                const uint64_t vT = shift_k(g, v, c[3], 3, T);
                uint32_t cT[4] = {c[0], c[1], c[2], (c[3] + T) % g->L[3]};
                gident(su3, stp);
                for (uint32_t k = 0u; k < R; k++) {
                    const uint64_t w = shift_k(g, vT, cT[i], i, k);
                    gmul(su3, stp, glnk(jb, i, w), t);
                    memcpy(stp, t, nf * sizeof(float));
                }
                gmul(su3, s0, tr, m1);
                gmul(su3, tl, stp, m2);
                acc[GA_HEAD + (R - 1u) * jb->t_max + (T - 1u)] +=
                    gretr_nd(su3, m1, m2);
            }
        }
    }
}

static void gobs_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    gobs_job *jb = (gobs_job *)vctx;
    const uint64_t lo = jb->g.V * idx / chunks;
    const uint64_t hi = jb->g.V * (idx + 1u) / chunks;
    double *acc = jb->partial + (size_t)idx * jb->n_acc;
    memset(acc, 0, jb->n_acc * sizeof(double));
    for (uint64_t v = lo; v < hi; v++) gobs_site(jb, v, acc);
}

// Stout smearing of one replica: dst from src.
typedef struct smear_job {
    int su3;
    gauge_geo g;
    const float *src;
    float *dst;
    float rho;
    int spatial;
} smear_job;

static void m3_expm_ah(const float *X, float *E)
{
    float n2 = 0.0f;
    for (int i = 0; i < 18; i++) n2 += X[i] * X[i];
    float nrm = sqrtf(n2);
    int s = 0;
    while (nrm > 0.5f && s < 40) {
        nrm *= 0.5f;
        s++;
    }
    const float sc = ldexpf(1.0f, -s);
    float Y[18], T[18];
    for (int i = 0; i < 18; i++) Y[i] = X[i] * sc;
    m3_identity(E);
    for (int k = 10; k >= 1; k--) {
        m3_mul_nn(Y, E, T);
        const float inv = 1.0f / (float)k;
        m3_identity(E);
        for (int i = 0; i < 18; i++) E[i] += T[i] * inv;
    }
    for (int i = 0; i < s; i++) {
        m3_mul_nn(E, E, T);
        memcpy(E, T, sizeof T);
    }
}

static void smear_part(void *vctx, uint32_t idx, uint32_t chunks)
{
    const smear_job *sj = (const smear_job *)vctx;
    const uint64_t V = sj->g.V;
    const uint64_t lo = V * idx / chunks, hi = V * (idx + 1u) / chunks;
    gauge_job jb;
    memset(&jb, 0, sizeof jb);
    jb.su3 = sj->su3;
    jb.g = sj->g;
    jb.links = (float *)sj->src;
    const uint32_t nf = sj->su3 ? 18u : 4u;
    for (uint64_t v = lo; v < hi; v++) {
        uint32_t c[4];
        site_coords(&sj->g, v, c);
        for (int mu = 0; mu < 4; mu++) {
            const float *u = lnk(&jb, 0u, mu, v);
            float *o = sj->dst + ((uint64_t)mu * V + v) * nf;
            if (sj->spatial && mu == 3) {
                memcpy(o, u, nf * sizeof(float));
                continue;
            }
            if (sj->su3) {
                float A[18], W[18], X[18], E[18];
                su3_staple(&jb, 0u, mu, v, c, A, sj->spatial);
                m3_mul_nn(u, A, W);
                // X = rho * TA(W^dagger) = rho/2 (W^+ - W) - trace part
                for (int i = 0; i < 3; i++) {
                    for (int j = 0; j < 3; j++) {
                        const float wr = W[2 * (3 * j + i)];
                        const float wi = -W[2 * (3 * j + i) + 1];
                        const float vr = W[2 * (3 * i + j)];
                        const float vi = W[2 * (3 * i + j) + 1];
                        X[2 * (3 * i + j)] = 0.5f * sj->rho * (wr - vr);
                        X[2 * (3 * i + j) + 1] = 0.5f * sj->rho * (wi - vi);
                    }
                }
                const float tr = (X[1] + X[9] + X[17]) / 3.0f;
                X[1] -= tr;
                X[9] -= tr;
                X[17] -= tr;
                m3_expm_ah(X, E);
                m3_mul_nn(E, u, o);
                m3_reunit(o);
            } else {
                float A[4], W[4];
                if (sj->spatial) {
                    A[0] = A[1] = A[2] = A[3] = 0.0f;
                    const uint64_t vpm = shift_up(&sj->g, v, c[mu], mu);
                    for (int nu = 0; nu < 3; nu++) {
                        if (nu == mu) continue;
                        const uint64_t vpn = shift_up(&sj->g, v, c[nu], nu);
                        const uint64_t vmn = shift_dn(&sj->g, v, c[nu], nu);
                        const uint64_t vpmmn = shift_dn(&sj->g, vpm, c[nu], nu);
                        float t[4], uu[4], w[4];
                        q_conj(lnk(&jb, 0u, mu, vpn), uu);
                        q_mul(lnk(&jb, 0u, nu, vpm), uu, t);
                        q_conj(lnk(&jb, 0u, nu, v), uu);
                        q_mul(t, uu, w);
                        for (int i = 0; i < 4; i++) A[i] += w[i];
                        q_mul(lnk(&jb, 0u, mu, vmn), lnk(&jb, 0u, nu, vpmmn), t);
                        q_conj(t, uu);
                        q_mul(uu, lnk(&jb, 0u, nu, vmn), w);
                        for (int i = 0; i < 4; i++) A[i] += w[i];
                    }
                } else {
                    su2_staple(&jb, 0u, mu, v, c, A);
                }
                q_mul(u, A, W);
                // TA(rho W^dagger) = i omega.sigma, omega = -rho vec(W)
                const float om[3] = {-sj->rho * W[1], -sj->rho * W[2],
                                     -sj->rho * W[3]};
                const float th = sqrtf(om[0] * om[0] + om[1] * om[1] + om[2] * om[2]);
                const float sc = th > 1.0e-4f ? sinf(th) / th
                                              : 1.0f - th * th / 6.0f;
                const float e[4] = {cosf(th), sc * om[0], sc * om[1], sc * om[2]};
                q_mul(e, u, o);
                q_normalize(o);
            }
        }
    }
}

// Measures replicas [r_begin, r_end) of a gauge field. Optional stout
// smearing per replica into temporary storage.
static int gauge_obs_run(int su3, const float *links, const gauge_geo *g,
                         uint32_t r_max, uint32_t t_max, uint32_t n_smear,
                         float rho, int spatial, int sweep_layout,
                         uint32_t r_begin, uint32_t r_end, float *obs_full,
                         uint32_t obs_stride, double *sum_e, double *sum_m,
                         uint32_t nt)
{
    const uint32_t nf = su3 ? 18u : 4u;
    const uint64_t rep_floats = 4u * g->V * nf;
    const uint32_t n_acc = GA_HEAD + r_max * t_max;
    double *partial = (double *)malloc((size_t)BM_POOL_MAX_CHUNKS * n_acc *
                                       sizeof(double));
    double *acc = (double *)malloc((size_t)n_acc * sizeof(double));
    float *tmp0 = NULL, *tmp1 = NULL;
    if (n_smear > 0u) {
        tmp0 = (float *)malloc((size_t)rep_floats * sizeof(float));
        tmp1 = (float *)malloc((size_t)rep_floats * sizeof(float));
    }
    if (partial == NULL || acc == NULL ||
        (n_smear > 0u && (tmp0 == NULL || tmp1 == NULL))) {
        free(partial);
        free(acc);
        free(tmp0);
        free(tmp1);
        return -1;
    }
    const uint32_t chunks = pick_chunks(g->V, nt);
    for (uint32_t r = r_begin; r < r_end; r++) {
        const float *rep = links + (uint64_t)r * rep_floats;
        memset(acc, 0, n_acc * sizeof(double));
        gobs_job jb;
        memset(&jb, 0, sizeof jb);
        jb.su3 = su3;
        jb.g = *g;
        jb.r_max = r_max;
        jb.t_max = t_max;
        jb.n_acc = n_acc;
        jb.partial = partial;
        jb.sweep_layout = sweep_layout;
        const float *meas = rep;
        if (n_smear > 0u) {
            jb.links = rep;
            jb.plaq_only = 1;
            bm_pool_run(gobs_part, &jb, nt, chunks);
            for (uint32_t c = 0u; c < chunks; c++) {
                acc[GA_P0] += partial[(size_t)c * n_acc + GA_P0];
            }
            const float *src = rep;
            for (uint32_t s = 0u; s < n_smear; s++) {
                float *dst = (s & 1u) == 0u ? tmp0 : tmp1;
                smear_job sj = {su3, *g, src, dst, rho, spatial};
                bm_pool_run(smear_part, &sj, nt, chunks);
                src = dst;
            }
            meas = src;
        }
        jb.links = meas;
        jb.plaq_only = 0;
        bm_pool_run(gobs_part, &jb, nt, chunks);
        for (uint32_t c = 0u; c < chunks; c++) {
            const double *pa = partial + (size_t)c * n_acc;
            for (uint32_t k = 0u; k < n_acc; k++) {
                if (k == GA_P0 && n_smear > 0u) continue;
                acc[k] += pa[k];
            }
        }
        if (n_smear == 0u) acc[GA_P0] = acc[GA_P];
        const double V = (double)g->V, Vs = V / (double)g->L[3];
        double head[GA_HEAD];
        head[GA_P] = acc[GA_P] / (6.0 * V);
        head[GA_PS] = acc[GA_PS] / (3.0 * V);
        head[GA_PT] = acc[GA_PT] / (3.0 * V);
        head[GA_RECT] = acc[GA_RECT] / (12.0 * V);
        head[GA_LRE] = acc[GA_LRE] / Vs;
        head[GA_LIM] = acc[GA_LIM] / Vs;
        head[GA_P0] = acc[GA_P0] / (6.0 * V);
        head[GA_LINK] = acc[GA_LINK] / (4.0 * V);
        if (sum_e != NULL) *sum_e += head[GA_P];
        if (sum_m != NULL) {
            *sum_m += sqrt(head[GA_LRE] * head[GA_LRE] +
                           head[GA_LIM] * head[GA_LIM]);
        }
        if (obs_full == NULL) continue;
        float *o = obs_full + (size_t)r * obs_stride;
        if (sweep_layout) {
            o[0] = (float)head[GA_P];
            o[1] = (float)head[GA_LRE];
            o[2] = (float)head[GA_LIM];
            o[3] = (float)head[GA_LINK];
            continue;
        }
        for (uint32_t k = 0u; k < GA_HEAD; k++) o[k] = (float)head[k];
        for (uint32_t k = 0u; k < r_max * t_max; k++) {
            o[GA_HEAD + k] = (float)(acc[GA_HEAD + k] / (3.0 * V));
        }
    }
    free(partial);
    free(acc);
    free(tmp0);
    free(tmp1);
    return LAT_OK;
}

// ---------------------------------------------------------------------------
// 3/4. SU(2) / SU(3) sweeps
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_cpu_lattice_gauge_range_f32(
    int su3, const bm_lattice_gauge_desc *d, const float *links_in,
    float *links_out, const float *beta, float *obs_out, uint32_t r_begin,
    uint32_t r_end, uint32_t nt, double *sum_e, double *sum_m)
{
    if (r_end <= r_begin) return BM_OK;
    const gauge_geo g = make_gauge_geo(d->nx, d->ny, d->nz, d->nt);
    const uint32_t nf = su3 ? 18u : 4u;
    const uint32_t nrep = r_end - r_begin;
    int f = bm_lattice_check_beta_field(beta, NULL, r_begin, r_end);
    f |= run_check(su3 ? 4 : 3, links_in, (uint64_t)r_begin * 4u * g.V,
                   (uint64_t)nrep * 4u * g.V, 0u, nf, nt);
    if (f != LAT_OK) return flags_to_status(f);
    const uint64_t rep_floats = 4u * g.V * nf;
    par_copy(links_in + (uint64_t)r_begin * rep_floats,
             links_out + (uint64_t)r_begin * rep_floats,
             (uint64_t)nrep * rep_floats * sizeof(float), nt);
    gauge_job jb;
    memset(&jb, 0, sizeof jb);
    jb.su3 = su3;
    jb.g = g;
    jb.links = links_out;
    jb.beta = beta;
    jb.r_begin = r_begin;
    jb.k0 = (uint32_t)d->seed;
    jb.k1 = (uint32_t)(d->seed >> 32);
    jb.rows = g.V / g.L[0];
    jb.total_rows = (uint64_t)nrep * jb.rows;
    const uint32_t chunks = pick_chunks(jb.total_rows, nt);
    for (uint32_t s = 0u; s < d->n_sweeps; s++) {
        jb.c2base = 16u * (d->sweep_offset + s);
        const uint32_t passes = d->n_overrelax +
                                (d->update == BM_LATTICE_HEATBATH ? 1u : 0u);
        for (uint32_t p = 0u; p < passes; p++) {
            jb.pass = (d->update == BM_LATTICE_HEATBATH && p == 0u) ? 1 : 0;
            for (uint32_t mu = 0u; mu < 4u; mu++) {
                for (uint32_t par = 0u; par < 2u; par++) {
                    jb.mu = mu;
                    jb.parity = par;
                    bm_pool_run(gauge_part, &jb, nt, chunks);
                }
            }
        }
    }
    if (obs_out == NULL && sum_e == NULL && sum_m == NULL) return BM_OK;
    const int of = gauge_obs_run(su3, links_out, &g, 0u, 0u, 0u, 0.0f, 0, 1,
                                 r_begin, r_end, obs_out, BM_LATTICE_SWEEP_OBS,
                                 sum_e, sum_m, nt);
    return of < 0 ? BM_ERR_MEMORY : BM_OK;
}

static bm_status cpu_gauge_sweep(int su3, const bm_lattice_gauge_desc *desc,
                                 const float *links_in, float *links_out,
                                 const float *beta, float *obs_out,
                                 const bm_lattice_params *params,
                                 bm_lattice_info *info)
{
    bm_status st = gauge_desc_check(desc, su3 ? 18u : 4u);
    if (st != BM_OK) return st;
    st = bm_lattice_params_check(params);
    if (st != BM_OK) return st;
    if (links_in == NULL || links_out == NULL || beta == NULL) return BM_ERR_ARG;
    const uint64_t n = (uint64_t)desc->nx * desc->ny * desc->nz * desc->nt *
                       4u * (su3 ? 18u : 4u) * desc->replicas * 4u;
    const size_t ob = (size_t)desc->replicas * BM_LATTICE_SWEEP_OBS * 4u;
    if (ptr_overlap(links_in, n, links_out, n) ||
        ptr_overlap(obs_out, ob, links_out, n) ||
        ptr_overlap(obs_out, ob, links_in, n)) {
        return BM_ERR_ARG;
    }
    double se = 0.0, sm = 0.0;
    st = bm_cpu_lattice_gauge_range_f32(
        su3, desc, links_in, links_out, beta, obs_out, 0u, desc->replicas,
        resolve_threads(params), info != NULL ? &se : NULL,
        info != NULL ? &sm : NULL);
    if (st != BM_OK) return st;
    return finish_info(info, se, sm, desc->replicas);
}

bm_status bm_cpu_lattice_su2_sweep_f32(const bm_lattice_gauge_desc *desc,
                                       const float *links_in,
                                       float *links_out, const float *beta,
                                       float *obs_out,
                                       const bm_lattice_params *params,
                                       bm_lattice_info *info)
{
    return cpu_gauge_sweep(0, desc, links_in, links_out, beta, obs_out, params,
                           info);
}

bm_status bm_cpu_lattice_su3_sweep_f32(const bm_lattice_gauge_desc *desc,
                                       const float *links_in,
                                       float *links_out, const float *beta,
                                       float *obs_out,
                                       const bm_lattice_params *params,
                                       bm_lattice_info *info)
{
    return cpu_gauge_sweep(1, desc, links_in, links_out, beta, obs_out, params,
                           info);
}

// ---------------------------------------------------------------------------
// 5. Measure
// ---------------------------------------------------------------------------

HIDDEN uint64_t bm_lattice_config_bytes(const bm_lattice_measure_desc *d)
{
    const uint64_t r = d->replicas;
    switch (d->field) {
    case BM_LATTICE_FIELD_ISING:
    case BM_LATTICE_FIELD_POTTS:
        return r * d->nx * d->ny * d->nz;
    case BM_LATTICE_FIELD_XY:
        return r * d->nx * d->ny * d->nz * 8u;
    case BM_LATTICE_FIELD_HEISENBERG:
        return r * d->nx * d->ny * d->nz * 12u;
    case BM_LATTICE_FIELD_SU2:
        return r * 4u * d->nx * d->ny * d->nz * d->nt * 16u;
    default:
        return r * 4u * d->nx * d->ny * d->nz * d->nt * 72u;
    }
}

HIDDEN bm_status bm_cpu_lattice_measure_range_f32(
    const bm_lattice_measure_desc *d, const void *config, const float *field,
    float *obs_out, uint32_t r_begin, uint32_t r_end, uint32_t nt,
    double *sum_e, double *sum_m)
{
    if (r_end <= r_begin) return BM_OK;
    const uint32_t stride = bm_lattice_measure_count(d);
    const uint32_t nrep = r_end - r_begin;
    if (field_is_gauge(d->field)) {
        const int su3 = d->field == BM_LATTICE_FIELD_SU3;
        const gauge_geo g = make_gauge_geo(d->nx, d->ny, d->nz, d->nt);
        int f = run_check(su3 ? 4 : 3, config, (uint64_t)r_begin * 4u * g.V,
                          (uint64_t)nrep * 4u * g.V, 0u, 0u, nt);
        if (f != LAT_OK) return flags_to_status(f);
        const int of = gauge_obs_run(
            su3, (const float *)config, &g, d->r_max, d->t_max, d->n_smear,
            d->smear_rho, (d->flags & BM_LATTICE_SMEAR_SPATIAL) != 0u, 0,
            r_begin, r_end, obs_out, stride, sum_e, sum_m, nt);
        return of < 0 ? BM_ERR_MEMORY : BM_OK;
    }
    const spin_geo g = make_spin_geo(d->nx, d->ny, d->nz);
    int kind = 2;
    uint32_t comps = 1u;
    if (d->field == BM_LATTICE_FIELD_ISING) kind = 0;
    else if (d->field == BM_LATTICE_FIELD_POTTS) kind = 1;
    else comps = d->field == BM_LATTICE_FIELD_XY ? 2u : 3u;
    int f = LAT_OK;
    if (field != NULL) {
        for (uint32_t r = r_begin; r < r_end; r++) {
            if (!isfinite(field[r])) f |= LAT_NF;
        }
    }
    f |= run_check(kind, config, (uint64_t)r_begin * g.n, (uint64_t)nrep * g.n,
                   d->q, comps, nt);
    if (f != LAT_OK) return flags_to_status(f);
    const int of = spin_obs_run(kind, config, &g, comps, d->q,
                                (double)d->coupling, field, d->r_max, r_begin,
                                r_end, 0, obs_out, stride, sum_e, sum_m, nt);
    if (of < 0) return BM_ERR_MEMORY;
    return flags_to_status(of);
}

bm_status bm_cpu_lattice_measure_f32(const bm_lattice_measure_desc *desc,
                                     const void *config, const float *field,
                                     float *obs_out,
                                     const bm_lattice_params *params,
                                     bm_lattice_info *info)
{
    bm_status st = bm_lattice_measure_desc_check(desc);
    if (st != BM_OK) return st;
    st = bm_lattice_params_check(params);
    if (st != BM_OK) return st;
    if (config == NULL || obs_out == NULL) return BM_ERR_ARG;
    if (field != NULL && field_is_gauge(desc->field)) return BM_ERR_ARG;
    const uint64_t cb = bm_lattice_config_bytes(desc);
    const size_t ob = (size_t)desc->replicas * bm_lattice_measure_count(desc) *
                      sizeof(float);
    if (ptr_overlap(config, cb, obs_out, ob)) return BM_ERR_ARG;
    double se = 0.0, sm = 0.0;
    st = bm_cpu_lattice_measure_range_f32(desc, config, field, obs_out, 0u,
                                          desc->replicas,
                                          resolve_threads(params),
                                          info != NULL ? &se : NULL,
                                          info != NULL ? &sm : NULL);
    if (st != BM_OK) return st;
    return finish_info(info, se, sm, desc->replicas);
}
