// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/mol.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON biomolecular electrostatics, solvation, docking,
// and trajectory engine. Emits zero SVE instructions outside streaming mode
// and contains zero Apple compute framework calls.

#define MOL_HIDDEN __attribute__((visibility("hidden")))
#define MOL_PI 3.14159265358979323846264338327950288
#define MOL_GOLDEN_ANGLE 2.39996322972865332223155550663361385
#define MOL_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define MOL_ST_NONFINITE 1u
#define MOL_ST_RANGE 2u

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch (pthread_key_t cleanup)
// ---------------------------------------------------------------------------

static pthread_once_t g_mol_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_mol_pcores = 1u;

static void detect_mol_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_MOL_MAX_THREADS) cores = BM_MOL_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_mol_pcores = cores;
}

MOL_HIDDEN uint32_t bm_mol_pcores(void)
{
    pthread_once(&g_mol_pcores_once, detect_mol_pcores);
    return g_mol_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_mol_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define MOL_TLS_SLOTS 6u

typedef struct mol_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} mol_tls_slot;

typedef struct mol_tls_pool {
    mol_tls_slot slots[MOL_TLS_SLOTS];
} mol_tls_pool;

static pthread_once_t g_mol_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_mol_tls_key;

static void mol_tls_destroy(void *p)
{
    mol_tls_pool *tp = (mol_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < MOL_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void mol_tls_key_init(void)
{
    pthread_key_create(&g_mol_tls_key, mol_tls_destroy);
}

static void *mol_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_mol_tls_once, mol_tls_key_init);
        mol_tls_pool *tp = (mol_tls_pool *)pthread_getspecific(g_mol_tls_key);
        if (tp == NULL) {
            tp = (mol_tls_pool *)calloc(1u, sizeof(mol_tls_pool));
            if (tp != NULL) pthread_setspecific(g_mol_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < MOL_TLS_SLOTS; i++) {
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

static void mol_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < MOL_TLS_SLOTS) {
        mol_tls_pool *tp = (mol_tls_pool *)pthread_getspecific(g_mol_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

static inline size_t align_up_64(size_t x)
{
    return (x + 63u) & ~(size_t)63u;
}

static inline int is_pow2_u32(uint32_t v)
{
    return v != 0u && (v & (v - 1u)) == 0u;
}

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & MOL_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & MOL_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

typedef struct mol_ptr_range {
    const void *ptr;
    size_t len;
} mol_ptr_range;

static inline int ptr_ranges_overlap(mol_ptr_range a, mol_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const mol_ptr_range *outs, size_t n_outs,
                              const mol_ptr_range *ins, size_t n_ins)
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

// ---------------------------------------------------------------------------
// Overflow/Underflow-Safe Scalar & NEON Math Helpers
// ---------------------------------------------------------------------------

static inline float norm3_safe_f32(float x, float y, float z)
{
    float ax = fabsf(x), ay = fabsf(y), az = fabsf(z);
    float m = ax > ay ? ax : ay;
    if (az > m) m = az;
    if (m == 0.0f) return 0.0f;
    if (!isfinite(m)) return m;
    float sx = x / m, sy = y / m, sz = z / m;
    return m * sqrtf(sx * sx + sy * sy + sz * sz);
}

// Harmonic mean of positive dielectrics a, b without a * b overflow.
static inline float harmonic_mean_f32(float a, float b)
{
    if (a >= b) return (2.0f * b) / (1.0f + b / a);
    return (2.0f * a) / (1.0f + a / b);
}

// Fast pure-NEON expf(x) for x in [-88, 88] (< 1.5 ULP minimax degree-5).
// Strictly clamps underflow to 0 and overflow to +inf cleanly.
static inline float32x4_t neon_expf4(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-87.33654475f);
    const float32x4_t hi = vdupq_n_f32(88.72283935f);
    const uint32x4_t under = vcltq_f32(x, lo);
    const uint32x4_t over = vcgtq_f32(x, hi);
    float32x4_t xc = vmaxq_f32(vminq_f32(x, hi), lo);

    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187045e-6f);

    float32x4_t kf = vrndnq_f32(vmulq_f32(xc, inv_ln2));
    int32x4_t ki = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(xc, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);

    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0000000e+0f), p, r);

    // Scale by 2^ki via exponent bias (split for ki < -126)
    int32x4_t k1 = vshrq_n_s32(ki, 1);
    int32x4_t k2 = vsubq_s32(ki, k1);
    float32x4_t s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k1, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(k2, vdupq_n_s32(127)), 23));
    float32x4_t res = vmulq_f32(vmulq_f32(p, s1), s2);
    res = vbslq_f32(under, vdupq_n_f32(0.0f), res);
    res = vbslq_f32(over, vdupq_n_f32(INFINITY), res);
    return res;
}

static inline float32x4_t neon_sigmoidf4(float32x4_t z)
{
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one = vdupq_n_f32(1.0f);
    const uint32x4_t neg = vcltq_f32(z, zero);
    float32x4_t az = vabsq_f32(z);
    float32x4_t e = neon_expf4(vnegq_f32(az));
    float32x4_t inv = vdivq_f32(one, vaddq_f32(one, e));
    return vbslq_f32(neg, vmulq_f32(e, inv), inv);
}

// Overflow/underflow-safe HCT descreening integral H(r, a, b) where a = rho_i,
// b = s_j * rho_j. Uses exact 5-term Taylor polynomial for non-overlapping
// pairs with t = b / r < 0.25 (zero logf, zero cancellation).
static inline float hct_eval_f32(float r, float a, float b)
{
    if (r + b <= a || r <= 0.0f || b <= 0.0f) return 0.0f;
    if (r >= a + b) {
        float t = b / r;
        if (t < 0.25f) {
            float t2 = t * t;
            float poly = 0.33333334f +
                         t2 * (0.40000001f +
                               t2 * (0.42857143f +
                                     t2 * (0.44444445f + t2 * 0.45454547f)));
            return ((t * t2) / r) * poly;
        }
    }
    float s = r > a ? r : a;
    if (b > s) s = b;
    float rs = r / s, as = a / s, bs = b / s;
    float U = rs + bs;
    float dr = fabsf(rs - bs);
    float L = as > dr ? as : dr;
    float invL = 1.0f / L;
    float invU = 1.0f / U;
    float term = (invL - invU) +
                 0.25f * (rs - (bs * bs) / rs) * (invU * invU - invL * invL) +
                 (0.5f / rs) * logf(L / U);
    float h = 0.5f * term;
    if (as < bs - rs) h += (1.0f / as - invL);
    return h / s;
}

// Exact analytical radial derivative dH(r, a, b)/dr matching hct_eval_f32.
static inline float hct_deriv_f32(float r, float a, float b)
{
    if (r + b <= a || r <= 0.0f || b <= 0.0f) return 0.0f;
    if (r >= a + b) {
        float t = b / r;
        if (t < 0.25f) {
            float t2 = t * t;
            float poly = 1.33333337f +
                         t2 * (2.40000010f +
                               t2 * (3.42857146f +
                                     t2 * (4.44444466f + t2 * 5.45454550f)));
            return -(((t * t2) / r) / r) * poly;
        }
    }
    float s = r > a ? r : a;
    if (b > s) s = b;
    float rs = r / s, as = a / s, bs = b / s;
    float U = rs + bs;
    float dr = fabsf(rs - bs);
    float L = as > dr ? as : dr;
    float invL = 1.0f / L;
    float invU = 1.0f / U;
    float br = bs / rs;
    float dh = 0.125f * (1.0f + br * br) * (invU * invU - invL * invL) -
               (0.25f / (rs * rs)) * logf(L / U);
    return (dh / s) / s;
}

// ---------------------------------------------------------------------------
// Pure Helpers, Analytical Constructors & Parameter Validators
// ---------------------------------------------------------------------------

bm_mol_gbsa_params bm_mol_gbsa_params_default(uint32_t n)
{
    bm_mol_gbsa_params p;
    memset(&p, 0, sizeof p);
    p.n = n;
    p.eps_in = 1.0f;
    p.eps_out = 78.5f;
    p.coulomb_const = 1.0f;
    p.radius_offset = 0.09f;
    p.obc_alpha = 1.0f;
    p.obc_beta = 0.8f;
    p.obc_gamma = 4.85f;
    p.threads = 0u;
    p.flags = 0u;
    return p;
}

bm_status bm_mol_fibonacci_sphere(uint32_t m, float *pts_xyz4)
{
    if (pts_xyz4 == NULL) return BM_ERR_ARG;
    if (m < BM_MOL_SASA_MIN_PTS || m > BM_MOL_SASA_MAX_PTS) return BM_ERR_RANGE;
    const double inv_m = 1.0 / (double)m;
    for (uint32_t k = 0u; k < m; k++) {
        double z = 1.0 - (2.0 * (double)k + 1.0) * inv_m;
        double r2 = 1.0 - z * z;
        double rxy = r2 > 0.0 ? sqrt(r2) : 0.0;
        double th = MOL_GOLDEN_ANGLE * (double)k;
        pts_xyz4[k * 4u + 0u] = (float)(rxy * cos(th));
        pts_xyz4[k * 4u + 1u] = (float)(rxy * sin(th));
        pts_xyz4[k * 4u + 2u] = (float)z;
        pts_xyz4[k * 4u + 3u] = 0.0f;
    }
    return BM_OK;
}

bm_status bm_mol_sasa_params_check(const bm_mol_sasa_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(p->probe_radius)) return BM_ERR_NONFINITE;
    if (p->n == 0u || p->n_sphere_pts < BM_MOL_SASA_MIN_PTS ||
        p->n_sphere_pts > BM_MOL_SASA_MAX_PTS || p->probe_radius < 0.0f ||
        p->threads > BM_MOL_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->n, 16ull, &bytes) || bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mol_gbsa_params_check(const bm_mol_gbsa_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(p->eps_in) || !isfinite(p->eps_out) ||
        !isfinite(p->coulomb_const) || !isfinite(p->radius_offset) ||
        !isfinite(p->obc_alpha) || !isfinite(p->obc_beta) ||
        !isfinite(p->obc_gamma)) {
        return BM_ERR_NONFINITE;
    }
    if (p->n == 0u || p->eps_in <= 0.0f || p->eps_out <= 0.0f ||
        p->coulomb_const <= 0.0f || p->radius_offset < 0.0f ||
        p->threads > BM_MOL_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->n, 16ull, &bytes) || bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mol_pb_params_check(const bm_mol_pb_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->eq_type != BM_MOL_PB_LINEAR && p->eq_type != BM_MOL_PB_NONLINEAR) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->h) || !isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->nx < BM_MOL_PB_MIN_AXIS || p->nx > BM_MOL_PB_MAX_AXIS ||
        p->ny < BM_MOL_PB_MIN_AXIS || p->ny > BM_MOL_PB_MAX_AXIS ||
        p->nz < BM_MOL_PB_MIN_AXIS || p->nz > BM_MOL_PB_MAX_AXIS ||
        p->h <= 0.0f || p->tol < 0.0f || p->n_vcycles == 0u ||
        p->n_vcycles > BM_MOL_PB_MAX_VCYCLES ||
        p->nu1 > BM_MOL_PB_MAX_SWEEPS || p->nu2 > BM_MOL_PB_MAX_SWEEPS ||
        p->coarse_iters > BM_MOL_PB_MAX_COARSE_ITERS ||
        p->threads > BM_MOL_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    float inv_h = 1.0f / p->h;
    float inv_h2 = inv_h * inv_h;
    float h3 = (p->h * p->h) * p->h;
    if (!isfinite(inv_h2) || inv_h2 <= 0.0f || !isfinite(h3)) {
        return BM_ERR_RANGE;
    }
    uint64_t xy = (uint64_t)p->nx * (uint64_t)p->ny;
    uint64_t vox = 0ull;
    if (mul_u64_ovf(xy, p->nz, &vox) || vox * 4ull > (uint64_t)UINT32_MAX ||
        vox * 24ull > MOL_MAX_RAM_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mol_fft_dock_params_check(const bm_mol_fft_dock_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(p->h) || !isfinite(p->origin_x) || !isfinite(p->origin_y) ||
        !isfinite(p->origin_z)) {
        return BM_ERR_NONFINITE;
    }
    if (!is_pow2_u32(p->nx) || !is_pow2_u32(p->ny) || !is_pow2_u32(p->nz) ||
        p->nx < BM_MOL_DOCK_MIN_AXIS || p->nx > BM_MOL_DOCK_MAX_AXIS ||
        p->ny < BM_MOL_DOCK_MIN_AXIS || p->ny > BM_MOL_DOCK_MAX_AXIS ||
        p->nz < BM_MOL_DOCK_MIN_AXIS || p->nz > BM_MOL_DOCK_MAX_AXIS ||
        p->n_lig_atoms == 0u || p->n_orientations == 0u || p->top_k == 0u ||
        p->top_k > BM_MOL_DOCK_MAX_TOPK || p->h <= 0.0f ||
        p->threads > BM_MOL_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint64_t vox = (uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz;
    if (p->top_k > vox || vox * 8ull > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    uint64_t poses = 0ull, atoms_b = 0ull, rots_b = 0ull;
    if (mul_u64_ovf(p->n_orientations, (uint64_t)p->top_k * 16ull, &poses) ||
        mul_u64_ovf(p->n_lig_atoms, 16ull, &atoms_b) ||
        mul_u64_ovf(p->n_orientations, 36ull, &rots_b) ||
        poses > (uint64_t)UINT32_MAX || atoms_b > (uint64_t)UINT32_MAX ||
        rots_b > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mol_kabsch_params_check(const bm_mol_kabsch_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->batch == 0u || p->n_atoms == 0u || p->threads > BM_MOL_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint64_t tot = 0ull, bytes = 0ull, rot_b = 0ull;
    if (mul_u64_ovf(p->batch, p->n_atoms, &tot) ||
        mul_u64_ovf(tot, 16ull, &bytes) ||
        mul_u64_ovf(p->batch, 36ull, &rot_b) ||
        bytes > (uint64_t)UINT32_MAX || rot_b > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mol_contact_params_check(const bm_mol_contact_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(p->r0) || !isfinite(p->beta) || !isfinite(p->rdf_r_max) ||
        !isfinite(p->box_x) || !isfinite(p->box_y) || !isfinite(p->box_z)) {
        return BM_ERR_NONFINITE;
    }
    if (p->batch == 0u || p->n_atoms < 2u || p->r0 <= 0.0f ||
        p->beta < 0.0f || p->n_bins > BM_MOL_RDF_MAX_BINS ||
        (p->n_bins > 0u && p->rdf_r_max <= 0.0f) ||
        (p->n_bins == 0u && p->rdf_r_max < 0.0f) ||
        p->box_x < 0.0f || p->box_y < 0.0f || p->box_z < 0.0f ||
        p->threads > BM_MOL_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    uint64_t nn = 0ull, mat_b = 0ull, c_b = 0ull;
    if (mul_u64_ovf(p->n_atoms, p->n_atoms, &nn) ||
        mul_u64_ovf(p->batch, nn * 4ull, &mat_b) ||
        mul_u64_ovf(p->batch, (uint64_t)p->n_atoms * 16ull, &c_b) ||
        mat_b > (uint64_t)UINT32_MAX || c_b > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mol_pb_setup_atoms_f32(
    const float *pos_rad, const float *charges, uint32_t n_atoms, uint32_t nx,
    uint32_t ny, uint32_t nz, float h, float origin_x, float origin_y,
    float origin_z, float eps_in, float eps_out, float kappa_solvent,
    float ion_radius, float *eps_map_out, float *kappa2_map_out, float *rho_out,
    float *phi_init_out)
{
    if (pos_rad == NULL || charges == NULL || eps_map_out == NULL ||
        kappa2_map_out == NULL || rho_out == NULL || phi_init_out == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(h) || !isfinite(origin_x) || !isfinite(origin_y) ||
        !isfinite(origin_z) || !isfinite(eps_in) || !isfinite(eps_out) ||
        !isfinite(kappa_solvent) || !isfinite(ion_radius)) {
        return BM_ERR_NONFINITE;
    }
    if (n_atoms == 0u || nx < BM_MOL_PB_MIN_AXIS || nx > BM_MOL_PB_MAX_AXIS ||
        ny < BM_MOL_PB_MIN_AXIS || ny > BM_MOL_PB_MAX_AXIS ||
        nz < BM_MOL_PB_MIN_AXIS || nz > BM_MOL_PB_MAX_AXIS || h <= 0.0f ||
        eps_in <= 0.0f || eps_out <= 0.0f || kappa_solvent < 0.0f ||
        ion_radius < 0.0f) {
        return BM_ERR_RANGE;
    }
    uint32_t ast = 0u;
    for (uint32_t a = 0u; a < n_atoms; a++) {
        float ax = pos_rad[a * 4u + 0u], ay = pos_rad[a * 4u + 1u];
        float az = pos_rad[a * 4u + 2u], ar = pos_rad[a * 4u + 3u];
        if (!isfinite(ax) || !isfinite(ay) || !isfinite(az) || !isfinite(ar) ||
            !isfinite(charges[a])) {
            ast |= MOL_ST_NONFINITE;
        } else if (ar < 0.0f) {
            ast |= MOL_ST_RANGE;
        }
    }
    {
        bm_status rv = flags_to_status(ast);
        if (rv != BM_OK) return rv;
    }
    {
        float inv_h_f = 1.0f / h;
        float inv_h2_f = inv_h_f * inv_h_f;
        float h3_f = (h * h) * h;
        if (!isfinite(inv_h2_f) || inv_h2_f <= 0.0f || !isfinite(h3_f)) {
            return BM_ERR_RANGE;
        }
    }

    const size_t n_vox = (size_t)nx * (size_t)ny * (size_t)nz;
    const double kbar2 = (double)eps_out * (double)kappa_solvent *
                         (double)kappa_solvent;
    const double inv_h = 1.0 / (double)h;
    const double inv_h3 = inv_h * inv_h * inv_h;
    const double four_pi_eps_out = 4.0 * MOL_PI * (double)eps_out;

    for (size_t idx = 0u; idx < n_vox; idx++) {
        eps_map_out[idx] = eps_out;
        kappa2_map_out[idx] = (float)kbar2;
        rho_out[idx] = 0.0f;
        phi_init_out[idx] = 0.0f;
    }

    // Stamp solute cavity (eps_in) and ion-exclusion shell (kappa2 = 0)
    for (uint32_t a = 0u; a < n_atoms; a++) {
        double ax = (double)pos_rad[a * 4u + 0u];
        double ay = (double)pos_rad[a * 4u + 1u];
        double az = (double)pos_rad[a * 4u + 2u];
        double ar = (double)pos_rad[a * 4u + 3u];
        double r_ion = ar + (double)ion_radius;
        double r2_cav = ar * ar;
        double r2_ion = r_ion * r_ion;

        int ix0 = (int)floor((ax - r_ion - (double)origin_x) * inv_h);
        int ix1 = (int)ceil((ax + r_ion - (double)origin_x) * inv_h);
        int iy0 = (int)floor((ay - r_ion - (double)origin_y) * inv_h);
        int iy1 = (int)ceil((ay + r_ion - (double)origin_y) * inv_h);
        int iz0 = (int)floor((az - r_ion - (double)origin_z) * inv_h);
        int iz1 = (int)ceil((az + r_ion - (double)origin_z) * inv_h);
        if (ix0 < 0) ix0 = 0;
        if (iy0 < 0) iy0 = 0;
        if (iz0 < 0) iz0 = 0;
        if (ix1 >= (int)nx) ix1 = (int)nx - 1;
        if (iy1 >= (int)ny) iy1 = (int)ny - 1;
        if (iz1 >= (int)nz) iz1 = (int)nz - 1;

        for (int z = iz0; z <= iz1; z++) {
            double dz = (double)origin_z + (double)z * (double)h - az;
            for (int y = iy0; y <= iy1; y++) {
                double dy = (double)origin_y + (double)y * (double)h - ay;
                size_t row = ((size_t)z * ny + (size_t)y) * nx;
                for (int x = ix0; x <= ix1; x++) {
                    double dx = (double)origin_x + (double)x * (double)h - ax;
                    double d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 <= r2_cav) eps_map_out[row + (size_t)x] = eps_in;
                    if (d2 <= r2_ion) kappa2_map_out[row + (size_t)x] = 0.0f;
                }
            }
        }

        // Trilinear charge spreading onto interior grid voxels
        double gx = (ax - (double)origin_x) * inv_h;
        double gy = (ay - (double)origin_y) * inv_h;
        double gz = (az - (double)origin_z) * inv_h;
        int bx = (int)floor(gx), by = (int)floor(gy), bz = (int)floor(gz);
        double fx = gx - (double)bx, fy = gy - (double)by, fz = gz - (double)bz;
        double qd = (double)charges[a] * inv_h3;
        for (int dz = 0; dz <= 1; dz++) {
            int zz = bz + dz;
            if (zz <= 0 || zz >= (int)nz - 1) continue;
            double wz = dz ? fz : (1.0 - fz);
            for (int dy = 0; dy <= 1; dy++) {
                int yy = by + dy;
                if (yy <= 0 || yy >= (int)ny - 1) continue;
                double wyz = wz * (dy ? fy : (1.0 - fy));
                for (int dx = 0; dx <= 1; dx++) {
                    int xx = bx + dx;
                    if (xx <= 0 || xx >= (int)nx - 1) continue;
                    double w = wyz * (dx ? fx : (1.0 - fx));
                    size_t idx = ((size_t)zz * ny + (size_t)yy) * nx + (size_t)xx;
                    rho_out[idx] = (float)((double)rho_out[idx] + qd * w);
                }
            }
        }
    }

    // Exact Debye-Huckel Dirichlet boundary condition on the 6 outer faces
    for (uint32_t z = 0u; z < nz; z++) {
        double pz = (double)origin_z + (double)z * (double)h;
        for (uint32_t y = 0u; y < ny; y++) {
            double py = (double)origin_y + (double)y * (double)h;
            int yz_face = (z == 0u || z + 1u == nz || y == 0u || y + 1u == ny);
            size_t row = ((size_t)z * ny + (size_t)y) * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                if (!yz_face && x > 0u && x + 1u < nx) continue;
                double px = (double)origin_x + (double)x * (double)h;
                double phi = 0.0;
                for (uint32_t a = 0u; a < n_atoms; a++) {
                    double dx = px - (double)pos_rad[a * 4u + 0u];
                    double dy = py - (double)pos_rad[a * 4u + 1u];
                    double dz = pz - (double)pos_rad[a * 4u + 2u];
                    double r = sqrt(dx * dx + dy * dy + dz * dz);
                    double ra = (double)pos_rad[a * 4u + 3u];
                    if (r < 1e-6) r = 1e-6;
                    double kr = (double)kappa_solvent * (r - ra);
                    if (kr < 0.0) kr = 0.0;
                    double ka = (double)kappa_solvent * ra;
                    phi += ((double)charges[a] / (four_pi_eps_out * r)) *
                           exp(-kr) / (1.0 + ka);
                }
                phi_init_out[row + x] = (float)phi;
            }
        }
    }
    return BM_OK;
}

static inline uint32_t dock_wrap_index_u32(float f0, uint32_t dim)
{
    float r = fmodf(f0, (float)dim);
    if (r < 0.0f) r += (float)dim;
    return ((uint32_t)r) & (dim - 1u);
}

bm_status bm_mol_dock_voxelize_grid_f32(const float *pos_rad,
                                        const float *vals_re_im,
                                        uint32_t n_atoms, uint32_t nx,
                                        uint32_t ny, uint32_t nz, float h,
                                        float origin_x, float origin_y,
                                        float origin_z, float *grid_out)
{
    if (pos_rad == NULL || vals_re_im == NULL || grid_out == NULL) {
        return BM_ERR_ARG;
    }
    if (!isfinite(h) || !isfinite(origin_x) || !isfinite(origin_y) ||
        !isfinite(origin_z)) {
        return BM_ERR_NONFINITE;
    }
    if (n_atoms == 0u || !is_pow2_u32(nx) || !is_pow2_u32(ny) ||
        !is_pow2_u32(nz) || nx < BM_MOL_DOCK_MIN_AXIS ||
        nx > BM_MOL_DOCK_MAX_AXIS || ny < BM_MOL_DOCK_MIN_AXIS ||
        ny > BM_MOL_DOCK_MAX_AXIS || nz < BM_MOL_DOCK_MIN_AXIS ||
        nz > BM_MOL_DOCK_MAX_AXIS || h <= 0.0f) {
        return BM_ERR_RANGE;
    }
    uint32_t vst = 0u;
    for (uint32_t a = 0u; a < n_atoms; a++) {
        float px = pos_rad[a * 4u + 0u];
        float py = pos_rad[a * 4u + 1u];
        float pz = pos_rad[a * 4u + 2u];
        float vr = vals_re_im[a * 2u + 0u];
        float vi = vals_re_im[a * 2u + 1u];
        if (!isfinite(px) || !isfinite(py) || !isfinite(pz) || !isfinite(vr) ||
            !isfinite(vi)) {
            vst |= MOL_ST_NONFINITE;
        } else {
            float gx = (px + origin_x) / h;
            float gy = (py + origin_y) / h;
            float gz = (pz + origin_z) / h;
            if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz)) {
                vst |= MOL_ST_RANGE;
            }
        }
    }
    {
        bm_status rv = flags_to_status(vst);
        if (rv != BM_OK) return rv;
    }
    const size_t n_vox = (size_t)nx * (size_t)ny * (size_t)nz;
    memset(grid_out, 0, n_vox * 2u * sizeof(float));
    const uint32_t mx = nx - 1u, my = ny - 1u, mz = nz - 1u;

    for (uint32_t a = 0u; a < n_atoms; a++) {
        float px = pos_rad[a * 4u + 0u];
        float py = pos_rad[a * 4u + 1u];
        float pz = pos_rad[a * 4u + 2u];
        float vr = vals_re_im[a * 2u + 0u];
        float vi = vals_re_im[a * 2u + 1u];
        float gx = (px + origin_x) / h;
        float gy = (py + origin_y) / h;
        float gz = (pz + origin_z) / h;
        float fx0 = floorf(gx), fy0 = floorf(gy), fz0 = floorf(gz);
        float fx = gx - fx0, fy = gy - fy0, fz = gz - fz0;
        uint32_t x0 = dock_wrap_index_u32(fx0, nx);
        uint32_t y0 = dock_wrap_index_u32(fy0, ny);
        uint32_t z0 = dock_wrap_index_u32(fz0, nz);
        uint32_t x1 = (x0 + 1u) & mx;
        uint32_t y1 = (y0 + 1u) & my;
        uint32_t z1 = (z0 + 1u) & mz;
        float wx0 = 1.0f - fx, wy0 = 1.0f - fy, wz0 = 1.0f - fz;
        const uint32_t xs[2] = {x0, x1};
        const uint32_t ys[2] = {y0, y1};
        const uint32_t zs[2] = {z0, z1};
        const float wxs[2] = {wx0, fx};
        const float wys[2] = {wy0, fy};
        const float wzs[2] = {wz0, fz};
        for (int dz = 0; dz < 2; dz++) {
            for (int dy = 0; dy < 2; dy++) {
                float wyz = wzs[dz] * wys[dy];
                size_t row = ((size_t)zs[dz] * ny + (size_t)ys[dy]) * nx;
                for (int dx = 0; dx < 2; dx++) {
                    float w = wyz * wxs[dx];
                    if (w == 0.0f) continue;
                    size_t idx = (row + xs[dx]) * 2u;
                    grid_out[idx + 0u] += vr * w;
                    grid_out[idx + 1u] += vi * w;
                }
            }
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1. Shrake-Rupley SASA & Nonpolar Solvation Energy (10-Core NEON CPU)
// ---------------------------------------------------------------------------

#define SASA_MAX_GRID_AXIS 64u

typedef struct mol_sasa_grid {
    double ox, oy, oz;
    double cell_size;
    uint32_t nx, ny, nz, n_cells;
} mol_sasa_grid;

static bm_status sasa_validate_and_bbox(const float *pos_rad,
                                        const float *gamma, uint32_t n,
                                        float probe_radius,
                                        mol_sasa_grid *grid_out,
                                        double *r_max_out)
{
    double xmin = DBL_MAX, ymin = DBL_MAX, zmin = DBL_MAX;
    double xmax = -DBL_MAX, ymax = -DBL_MAX, zmax = -DBL_MAX;
    double r_max = 0.0;
    uint32_t st = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        float x = pos_rad[i * 4u + 0u];
        float y = pos_rad[i * 4u + 1u];
        float z = pos_rad[i * 4u + 2u];
        float r = pos_rad[i * 4u + 3u];
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(r)) {
            st |= MOL_ST_NONFINITE;
        } else if (r < 0.0f) {
            st |= MOL_ST_RANGE;
        } else {
            double dx = (double)x, dy = (double)y, dz = (double)z;
            double rad = (double)r + (double)probe_radius;
            if (dx < xmin) xmin = dx;
            if (dx > xmax) xmax = dx;
            if (dy < ymin) ymin = dy;
            if (dy > ymax) ymax = dy;
            if (dz < zmin) zmin = dz;
            if (dz > zmax) zmax = dz;
            if (rad > r_max) r_max = rad;
        }
        if (gamma != NULL && !isfinite(gamma[i])) st |= MOL_ST_NONFINITE;
    }
    bm_status rv = flags_to_status(st);
    if (rv != BM_OK) return rv;

    double span_x = xmax - xmin;
    double span_y = ymax - ymin;
    double span_z = zmax - zmin;
    double max_span = span_x > span_y ? span_x : span_y;
    if (span_z > max_span) max_span = span_z;

    // Exact 27-cell recall invariant: cell_size >= 2 * (r_max + probe_radius).
    double cs = 2.0 * r_max * (1.0 + 1e-4);
    if (cs <= 0.0) cs = max_span > 0.0 ? max_span : 1.0;
    double min_cs = max_span / (double)(SASA_MAX_GRID_AXIS - 1u);
    if (min_cs > cs) cs = min_cs;
    if (!isfinite(cs) || cs <= 0.0) cs = 1.0;

    uint32_t nx = (uint32_t)floor(span_x / cs) + 1u;
    uint32_t ny = (uint32_t)floor(span_y / cs) + 1u;
    uint32_t nz = (uint32_t)floor(span_z / cs) + 1u;
    if (nx < 1u) nx = 1u;
    if (ny < 1u) ny = 1u;
    if (nz < 1u) nz = 1u;
    if (nx > SASA_MAX_GRID_AXIS) nx = SASA_MAX_GRID_AXIS;
    if (ny > SASA_MAX_GRID_AXIS) ny = SASA_MAX_GRID_AXIS;
    if (nz > SASA_MAX_GRID_AXIS) nz = SASA_MAX_GRID_AXIS;

    grid_out->ox = xmin;
    grid_out->oy = ymin;
    grid_out->oz = zmin;
    grid_out->cell_size = cs;
    grid_out->nx = nx;
    grid_out->ny = ny;
    grid_out->nz = nz;
    grid_out->n_cells = nx * ny * nz;
    *r_max_out = r_max;
    return BM_OK;
}

static inline uint32_t sasa_cell_of(const mol_sasa_grid *g, float x, float y,
                                    float z, uint32_t *cx_o, uint32_t *cy_o,
                                    uint32_t *cz_o)
{
    double fx = floor(((double)x - g->ox) / g->cell_size);
    double fy = floor(((double)y - g->oy) / g->cell_size);
    double fz = floor(((double)z - g->oz) / g->cell_size);
    int64_t ix = (int64_t)fx;
    int64_t iy = (int64_t)fy;
    int64_t iz = (int64_t)fz;
    if (ix < 0) ix = 0;
    if (iy < 0) iy = 0;
    if (iz < 0) iz = 0;
    if (ix >= (int64_t)g->nx) ix = (int64_t)g->nx - 1;
    if (iy >= (int64_t)g->ny) iy = (int64_t)g->ny - 1;
    if (iz >= (int64_t)g->nz) iz = (int64_t)g->nz - 1;
    *cx_o = (uint32_t)ix;
    *cy_o = (uint32_t)iy;
    *cz_o = (uint32_t)iz;
    return ((uint32_t)iz * g->ny + (uint32_t)iy) * g->nx + (uint32_t)ix;
}

typedef struct sasa_worker_ctx {
    const float *pos_rad;
    const float *gamma;
    const float *sorted_pr;
    const uint32_t *cell_off;
    const uint32_t *cell_atoms;
    const float *sx;
    const float *sy;
    const float *sz;
    float *area_out;
    uint32_t *exposed_out;
    mol_sasa_grid g;
    float probe_radius;
    uint32_t n_pts;
    uint32_t i0;
    uint32_t i1;
    uint32_t n_parts;
    double part_area[BM_MOL_MAX_THREADS];
    double part_energy[BM_MOL_MAX_THREADS];
    double part_ssq[BM_MOL_MAX_THREADS];
    double part_peak[BM_MOL_MAX_THREADS];
    uint32_t part_status[BM_MOL_MAX_THREADS];
} sasa_worker_ctx;

// Tests a batch of nb_cnt spherical-cap occluders (nx, ny, nz, t) against
// currently alive sphere points in alive_mask[] (1 bit per point, m <= 1024).
static void sasa_cull_batch_neon(const float *sx, const float *sy,
                                 const float *sz, uint32_t m,
                                 const float *nb_nx, const float *nb_ny,
                                 const float *nb_nz, const float *nb_t,
                                 uint32_t nb_cnt, uint32_t *alive_words)
{
    uint32_t k = 0u;
    for (; k + 4u <= m; k += 4u) {
        uint32_t w = k >> 5;
        uint32_t bit = k & 31u;
        uint32_t nib = (alive_words[w] >> bit) & 15u;
        if (nib == 0u) continue;
        float32x4_t ux = vld1q_f32(&sx[k]);
        float32x4_t uy = vld1q_f32(&sy[k]);
        float32x4_t uz = vld1q_f32(&sz[k]);
        uint32_t m0 = (nib & 1u) ? 0xFFFFFFFFu : 0u;
        uint32_t m1 = (nib & 2u) ? 0xFFFFFFFFu : 0u;
        uint32_t m2 = (nib & 4u) ? 0xFFFFFFFFu : 0u;
        uint32_t m3 = (nib & 8u) ? 0xFFFFFFFFu : 0u;
        uint32_t init_arr[4] = {m0, m1, m2, m3};
        uint32x4_t alive = vld1q_u32(init_arr);
        for (uint32_t j = 0u; j < nb_cnt; j++) {
            float32x4_t dot = vmulq_f32(ux, vdupq_n_f32(nb_nx[j]));
            dot = vmlaq_f32(dot, uy, vdupq_n_f32(nb_ny[j]));
            dot = vmlaq_f32(dot, uz, vdupq_n_f32(nb_nz[j]));
            uint32x4_t buried = vcgtq_f32(dot, vdupq_n_f32(nb_t[j]));
            alive = vbicq_u32(alive, buried);
            if (vmaxvq_u32(alive) == 0u) break;
        }
        uint32_t out_arr[4];
        vst1q_u32(out_arr, alive);
        uint32_t new_nib = ((out_arr[0] & 1u) << 0) | ((out_arr[1] & 1u) << 1) |
                           ((out_arr[2] & 1u) << 2) | ((out_arr[3] & 1u) << 3);
        alive_words[w] = (alive_words[w] & ~(15u << bit)) | (new_nib << bit);
    }
    for (; k < m; k++) {
        uint32_t w = k >> 5;
        uint32_t bit = k & 31u;
        if (((alive_words[w] >> bit) & 1u) == 0u) continue;
        float ux = sx[k], uy = sy[k], uz = sz[k];
        for (uint32_t j = 0u; j < nb_cnt; j++) {
            float dot = ux * nb_nx[j] + uy * nb_ny[j] + uz * nb_nz[j];
            if (dot > nb_t[j]) {
                alive_words[w] &= ~(1u << bit);
                break;
            }
        }
    }
}

static void sasa_worker(void *vctx, uint32_t part)
{
    sasa_worker_ctx *c = (sasa_worker_ctx *)vctx;
    uint32_t span = c->i1 - c->i0;
    uint32_t a0 = c->i0 + (uint32_t)(((uint64_t)span * part) / c->n_parts);
    uint32_t a1 =
        c->i0 + (uint32_t)(((uint64_t)span * (part + 1u)) / c->n_parts);
    const uint32_t m = c->n_pts;
    const uint32_t n_words = (m + 31u) >> 5;
    const double four_pi_inv_m = (4.0 * MOL_PI) / (double)m;

    double sum_a = 0.0, sum_e = 0.0, sum_ssq = 0.0, peak = 0.0;
    uint32_t st = 0u;

    float nb_nx[128], nb_ny[128], nb_nz[128], nb_t[128];
    uint32_t alive[32];

    for (uint32_t i = a0; i < a1; i++) {
        float xi = c->pos_rad[i * 4u + 0u];
        float yi = c->pos_rad[i * 4u + 1u];
        float zi = c->pos_rad[i * 4u + 2u];
        float ri = c->pos_rad[i * 4u + 3u] + c->probe_radius;
        if (!isfinite(ri)) {
            st |= MOL_ST_RANGE;
            c->area_out[i] = 0.0f;
            if (c->exposed_out != NULL) c->exposed_out[i] = 0u;
            continue;
        }
        if (ri <= 0.0f) {
            c->area_out[i] = 0.0f;
            if (c->exposed_out != NULL) c->exposed_out[i] = 0u;
            continue;
        }
        uint32_t cx = 0u, cy = 0u, cz = 0u;
        (void)sasa_cell_of(&c->g, xi, yi, zi, &cx, &cy, &cz);
        uint32_t xlo = cx > 0u ? cx - 1u : 0u;
        uint32_t xhi = cx + 1u < c->g.nx ? cx + 1u : c->g.nx - 1u;
        uint32_t ylo = cy > 0u ? cy - 1u : 0u;
        uint32_t yhi = cy + 1u < c->g.ny ? cy + 1u : c->g.ny - 1u;
        uint32_t zlo = cz > 0u ? cz - 1u : 0u;
        uint32_t zhi = cz + 1u < c->g.nz ? cz + 1u : c->g.nz - 1u;

        for (uint32_t w = 0u; w < n_words; w++) alive[w] = 0xFFFFFFFFu;
        if ((m & 31u) != 0u) alive[n_words - 1u] = (1u << (m & 31u)) - 1u;

        int buried_all = 0;
        uint32_t nb_cnt = 0u;

        for (uint32_t zz = zlo; zz <= zhi && !buried_all; zz++) {
            for (uint32_t yy = ylo; yy <= yhi && !buried_all; yy++) {
                uint32_t base_c = (zz * c->g.ny + yy) * c->g.nx;
                for (uint32_t xx = xlo; xx <= xhi && !buried_all; xx++) {
                    uint32_t cid = base_c + xx;
                    uint32_t s = c->cell_off[cid];
                    uint32_t e = c->cell_off[cid + 1u];
                    for (uint32_t p = s; p < e; p++) {
                        uint32_t j = c->cell_atoms[p];
                        if (j == i) continue;
                        float xj = c->sorted_pr[p * 4u + 0u];
                        float yj = c->sorted_pr[p * 4u + 1u];
                        float zj = c->sorted_pr[p * 4u + 2u];
                        float rj = c->sorted_pr[p * 4u + 3u];
                        if (!isfinite(rj) || rj <= 0.0f) continue;
                        double dx_d = (double)xj - (double)xi;
                        double dy_d = (double)yj - (double)yi;
                        double dz_d = (double)zj - (double)zi;
                        double adx = fabs(dx_d), ady = fabs(dy_d), adz = fabs(dz_d);
                        double dm = adx > ady ? adx : ady;
                        if (adz > dm) dm = adz;
                        double d_d = 0.0;
                        if (dm > 0.0) {
                            double sx = dx_d / dm, sy = dy_d / dm, sz = dz_d / dm;
                            d_d = dm * sqrt(sx * sx + sy * sy + sz * sz);
                        }
                        double ri_d = (double)ri, rj_d = (double)rj;
                        if (d_d >= ri_d + rj_d) continue;
                        if (d_d == 0.0) {
                            if (rj_d > ri_d) {
                                buried_all = 1;
                                break;
                            }
                            continue;
                        }
                        if (rj_d > d_d + ri_d) {
                            buried_all = 1;
                            break;
                        }
                        if (ri_d >= d_d + rj_d) continue;
                        float nx = (float)(dx_d / d_d);
                        float ny = (float)(dy_d / d_d);
                        float nz = (float)(dz_d / d_d);
                        // Scale-normalized spherical-cap threshold t = (d^2+ri^2-rj^2)/(2*ri*d)
                        double sc = d_d > ri_d ? d_d : ri_d;
                        if (rj_d > sc) sc = rj_d;
                        double ds = d_d / sc, ris = ri_d / sc, rjs = rj_d / sc;
                        float t = (float)((ds / (2.0 * ris)) +
                                          ((ris - rjs) / (2.0 * ris)) *
                                              ((ris + rjs) / ds));
                        nb_nx[nb_cnt] = nx;
                        nb_ny[nb_cnt] = ny;
                        nb_nz[nb_cnt] = nz;
                        nb_t[nb_cnt] = t;
                        nb_cnt++;
                        if (nb_cnt == 128u) {
                            sasa_cull_batch_neon(c->sx, c->sy, c->sz, m, nb_nx,
                                                 nb_ny, nb_nz, nb_t, nb_cnt,
                                                 alive);
                            nb_cnt = 0u;
                            uint32_t any = 0u;
                            for (uint32_t w = 0u; w < n_words; w++) {
                                any |= alive[w];
                            }
                            if (any == 0u) {
                                buried_all = 1;
                                break;
                            }
                        }
                    }
                }
            }
        }

        uint32_t exp_cnt = 0u;
        if (!buried_all) {
            if (nb_cnt > 0u) {
                // Move largest-cap occluders (smallest t) into slots 0..3 for
                // fastest early exit on partially/mostly buried atoms.
                uint32_t lim = nb_cnt < 4u ? nb_cnt : 4u;
                for (uint32_t a = 0u; a < lim; a++) {
                    uint32_t best = a;
                    for (uint32_t b = a + 1u; b < nb_cnt; b++) {
                        if (nb_t[b] < nb_t[best]) best = b;
                    }
                    if (best != a) {
                        float tmp;
                        tmp = nb_nx[a]; nb_nx[a] = nb_nx[best]; nb_nx[best] = tmp;
                        tmp = nb_ny[a]; nb_ny[a] = nb_ny[best]; nb_ny[best] = tmp;
                        tmp = nb_nz[a]; nb_nz[a] = nb_nz[best]; nb_nz[best] = tmp;
                        tmp = nb_t[a];  nb_t[a]  = nb_t[best];  nb_t[best]  = tmp;
                    }
                }
                sasa_cull_batch_neon(c->sx, c->sy, c->sz, m, nb_nx, nb_ny,
                                     nb_nz, nb_t, nb_cnt, alive);
            }
            for (uint32_t w = 0u; w < n_words; w++) {
                exp_cnt += (uint32_t)__builtin_popcount(alive[w]);
            }
        }

        double area_d = (exp_cnt == 0u)
                            ? 0.0
                            : (four_pi_inv_m * (double)ri * (double)ri *
                               (double)exp_cnt);
        float area_f = (float)area_d;
        if (!isfinite(area_f)) st |= MOL_ST_RANGE;
        c->area_out[i] = area_f;
        if (c->exposed_out != NULL) c->exposed_out[i] = exp_cnt;
        sum_a += (double)area_f;
        if (c->gamma != NULL) sum_e += (double)c->gamma[i] * (double)area_f;
        sum_ssq += (double)area_f * (double)area_f;
        if ((double)area_f > peak) peak = (double)area_f;
    }

    c->part_area[part] = sum_a;
    c->part_energy[part] = sum_e;
    c->part_ssq[part] = sum_ssq;
    c->part_peak[part] = peak;
    c->part_status[part] = st;
}

MOL_HIDDEN bm_status bm_mol_cpu_sasa_range(
    const float *pos_rad, const float *gamma, float *area_out,
    uint32_t *exposed_out, const bm_mol_sasa_params *params, uint32_t i0,
    uint32_t i1, double *area_sum_out, double *energy_sum_out, double *ssq_out,
    double *peak_out)
{
    const uint32_t n = params->n;
    mol_sasa_grid g;
    double r_max = 0.0;
    bm_status st = sasa_validate_and_bbox(pos_rad, gamma, n,
                                          params->probe_radius, &g, &r_max);
    if (st != BM_OK) return st;

    const size_t cnt_b = align_up_64((size_t)(g.n_cells + 1u) * sizeof(uint32_t));
    const size_t cur_b = align_up_64((size_t)g.n_cells * sizeof(uint32_t));
    const size_t cid_b = align_up_64((size_t)n * sizeof(uint32_t));
    const size_t cat_b = align_up_64((size_t)n * sizeof(uint32_t));
    const size_t spr_b = align_up_64((size_t)n * 4u * sizeof(float));
    int slot = -1;
    uint8_t *mem = (uint8_t *)mol_scratch_alloc(
        cnt_b + cur_b + cid_b + cat_b + spr_b, &slot);
    if (mem == NULL) return BM_ERR_MEMORY;

    uint32_t *cell_off = (uint32_t *)mem;
    uint32_t *cell_cur = (uint32_t *)(mem + cnt_b);
    uint32_t *atom_cid = (uint32_t *)(mem + cnt_b + cur_b);
    uint32_t *cell_atoms = (uint32_t *)(mem + cnt_b + cur_b + cid_b);
    float *sorted_pr = (float *)(mem + cnt_b + cur_b + cid_b + cat_b);

    memset(cell_off, 0, (size_t)(g.n_cells + 1u) * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t cx, cy, cz;
        uint32_t cid = sasa_cell_of(&g, pos_rad[i * 4u + 0u],
                                    pos_rad[i * 4u + 1u], pos_rad[i * 4u + 2u],
                                    &cx, &cy, &cz);
        atom_cid[i] = cid;
        cell_off[cid + 1u]++;
    }
    uint32_t acc = 0u;
    for (uint32_t c = 0u; c < g.n_cells; c++) {
        acc += cell_off[c + 1u];
        cell_off[c + 1u] = acc;
        cell_cur[c] = cell_off[c];
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t cid = atom_cid[i];
        uint32_t dst = cell_cur[cid]++;
        cell_atoms[dst] = i;
        sorted_pr[dst * 4u + 0u] = pos_rad[i * 4u + 0u];
        sorted_pr[dst * 4u + 1u] = pos_rad[i * 4u + 1u];
        sorted_pr[dst * 4u + 2u] = pos_rad[i * 4u + 2u];
        sorted_pr[dst * 4u + 3u] = pos_rad[i * 4u + 3u] + params->probe_radius;
    }

    float pts4[BM_MOL_SASA_MAX_PTS * 4u];
    float sx[BM_MOL_SASA_MAX_PTS], sy[BM_MOL_SASA_MAX_PTS],
        sz[BM_MOL_SASA_MAX_PTS];
    bm_mol_fibonacci_sphere(params->n_sphere_pts, pts4);
    for (uint32_t k = 0u; k < params->n_sphere_pts; k++) {
        sx[k] = pts4[k * 4u + 0u];
        sy[k] = pts4[k * 4u + 1u];
        sz[k] = pts4[k * 4u + 2u];
    }

    uint32_t span = i1 > i0 ? (i1 - i0) : 0u;
    uint32_t parts = resolve_threads(params->threads, span, 64u);
    sasa_worker_ctx wctx;
    memset(&wctx, 0, sizeof wctx);
    wctx.pos_rad = pos_rad;
    wctx.gamma = gamma;
    wctx.sorted_pr = sorted_pr;
    wctx.cell_off = cell_off;
    wctx.cell_atoms = cell_atoms;
    wctx.sx = sx;
    wctx.sy = sy;
    wctx.sz = sz;
    wctx.area_out = area_out;
    wctx.exposed_out = exposed_out;
    wctx.g = g;
    wctx.probe_radius = params->probe_radius;
    wctx.n_pts = params->n_sphere_pts;
    wctx.i0 = i0;
    wctx.i1 = i1;
    wctx.n_parts = parts;

    if (span > 0u) {
        if (parts == 1u) sasa_worker(&wctx, 0u);
        else bm_sme_pool_run(sasa_worker, &wctx, parts);
    }

    double tot_a = 0.0, tot_e = 0.0, tot_ssq = 0.0, peak = 0.0;
    uint32_t wst = 0u;
    for (uint32_t p = 0u; p < parts; p++) {
        tot_a += wctx.part_area[p];
        tot_e += wctx.part_energy[p];
        tot_ssq += wctx.part_ssq[p];
        if (wctx.part_peak[p] > peak) peak = wctx.part_peak[p];
        wst |= wctx.part_status[p];
    }
    mol_scratch_free(mem, slot);

    bm_status res = flags_to_status(wst);
    if (res != BM_OK) return res;
    if (area_sum_out != NULL) *area_sum_out = tot_a;
    if (energy_sum_out != NULL) *energy_sum_out = tot_e;
    if (ssq_out != NULL) *ssq_out = tot_ssq;
    if (peak_out != NULL) *peak_out = peak;
    return BM_OK;
}

bm_status bm_cpu_mol_sasa_f32(const float *pos_rad, const float *gamma,
                              float *area_out, uint32_t *exposed_out,
                              double *total_area_out, double *total_energy_out,
                              const bm_mol_sasa_params *params,
                              bm_mol_info *info)
{
    bm_status st = bm_mol_sasa_params_check(params);
    if (st != BM_OK) return st;
    if (pos_rad == NULL || area_out == NULL) return BM_ERR_ARG;

    const size_t n = params->n;
    mol_ptr_range outs[2] = {
        {area_out, n * sizeof(float)},
        {exposed_out, exposed_out != NULL ? n * sizeof(uint32_t) : 0u},
    };
    mol_ptr_range ins[2] = {
        {pos_rad, n * 4u * sizeof(float)},
        {gamma, gamma != NULL ? n * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 2u, ins, 2u)) return BM_ERR_ARG;

    double tot_a = 0.0, tot_e = 0.0, ssq = 0.0, peak = 0.0;
    st = bm_mol_cpu_sasa_range(pos_rad, gamma, area_out, exposed_out, params,
                               0u, params->n, &tot_a, &tot_e, &ssq, &peak);
    if (st != BM_OK) return st;

    if (total_area_out != NULL) *total_area_out = tot_a;
    if (total_energy_out != NULL) *total_energy_out = tot_e;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n;
        info->total_value = tot_a;
        info->aux_value = tot_e;
        info->output_rms = sqrt(ssq / (double)params->n);
        info->output_peak = peak;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. OBC-II Generalized Born (GBSA) Radii, Energy & Exact Chain-Rule Forces
// ---------------------------------------------------------------------------

typedef struct gbsa_pass1_ctx {
    const float *px, *py, *pz, *r_raw, *rho, *srho;
    float *born_rad;
    float *dR_dI;
    uint32_t n;
    uint32_t i0, i1, n_parts;
    float alpha, beta, gamma;
    float offset;
    uint32_t part_status[BM_MOL_MAX_THREADS];
} gbsa_pass1_ctx;

static void gbsa_pass1_worker(void *vctx, uint32_t part)
{
    gbsa_pass1_ctx *c = (gbsa_pass1_ctx *)vctx;
    uint32_t span = c->i1 - c->i0;
    uint32_t a0 = c->i0 + (uint32_t)(((uint64_t)span * part) / c->n_parts);
    uint32_t a1 =
        c->i0 + (uint32_t)(((uint64_t)span * (part + 1u)) / c->n_parts);
    const uint32_t n = c->n;
    const float32x4_t c0 = vdupq_n_f32(0.33333334f);
    const float32x4_t c1 = vdupq_n_f32(0.40000001f);
    const float32x4_t c2 = vdupq_n_f32(0.42857143f);
    const float32x4_t c3 = vdupq_n_f32(0.44444445f);
    const float32x4_t c4 = vdupq_n_f32(0.45454547f);
    const float32x4_t q25 = vdupq_n_f32(0.25f);
    const float32x4_t rlo = vdupq_n_f32(1e-15f);
    const float32x4_t rhi = vdupq_n_f32(1e15f);

    uint32_t st = 0u;
    for (uint32_t i = a0; i < a1; i++) {
        float xi = c->px[i], yi = c->py[i], zi = c->pz[i];
        float ai = c->rho[i], rraw = c->r_raw[i];
        float32x4_t vxi = vdupq_n_f32(xi);
        float32x4_t vyi = vdupq_n_f32(yi);
        float32x4_t vzi = vdupq_n_f32(zi);
        float32x4_t vai = vdupq_n_f32(ai);
        float32x4_t vacc = vdupq_n_f32(0.0f);
        double I_slow = 0.0;

        uint32_t j = 0u;
        for (; j + 4u <= n; j += 4u) {
            if (i >= j && i < j + 4u) {
                for (uint32_t jj = j; jj < j + 4u; jj++) {
                    if (jj == i) continue;
                    float d = norm3_safe_f32(xi - c->px[jj], yi - c->py[jj],
                                             zi - c->pz[jj]);
                    if (d > 0.0f) I_slow += (double)hct_eval_f32(d, ai, c->srho[jj]);
                }
                continue;
            }
            float32x4_t dx = vsubq_f32(vxi, vld1q_f32(&c->px[j]));
            float32x4_t dy = vsubq_f32(vyi, vld1q_f32(&c->py[j]));
            float32x4_t dz = vsubq_f32(vzi, vld1q_f32(&c->pz[j]));
            float32x4_t bj = vld1q_f32(&c->srho[j]);
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            float32x4_t r = vsqrtq_f32(d2);
            // Fast pure-FMA non-overlapping Taylor branch (handles >99% of pairs)
            uint32x4_t ok = vandq_u32(vcgtq_f32(r, rlo), vcltq_f32(r, rhi));
            ok = vandq_u32(ok, vcgeq_f32(r, vaddq_f32(vai, bj)));
            ok = vandq_u32(ok, vcltq_f32(bj, vmulq_f32(q25, r)));
            if (vminvq_u32(ok) != 0u) {
                float32x4_t t = vdivq_f32(bj, r);
                float32x4_t t2 = vmulq_f32(t, t);
                float32x4_t poly = vfmaq_f32(c3, c4, t2);
                poly = vfmaq_f32(c2, poly, t2);
                poly = vfmaq_f32(c1, poly, t2);
                poly = vfmaq_f32(c0, poly, t2);
                float32x4_t h = vmulq_f32(vdivq_f32(vmulq_f32(t, t2), r), poly);
                vacc = vaddq_f32(vacc, h);
            } else {
                for (uint32_t jj = j; jj < j + 4u; jj++) {
                    float d = norm3_safe_f32(xi - c->px[jj], yi - c->py[jj],
                                             zi - c->pz[jj]);
                    if (d > 0.0f) I_slow += (double)hct_eval_f32(d, ai, c->srho[jj]);
                }
            }
        }
        for (; j < n; j++) {
            if (j == i) continue;
            float d = norm3_safe_f32(xi - c->px[j], yi - c->py[j], zi - c->pz[j]);
            if (d > 0.0f) I_slow += (double)hct_eval_f32(d, ai, c->srho[j]);
        }

        double I_val = I_slow + (double)vaddvq_f32(vacc);
        double psi = (double)ai * I_val;
        double u = ((double)c->gamma * psi - (double)c->beta) * psi * psi +
                   (double)c->alpha * psi;
        double du_dpsi = (double)c->alpha - 2.0 * (double)c->beta * psi +
                         3.0 * (double)c->gamma * psi * psi;
        double th = tanh(u);
        double au = fabs(u);
        double e_m2 = exp(-2.0 * au);
        double sech = (2.0 * exp(-au)) / (1.0 + e_m2);
        double sech2 = sech * sech;
        double inv_R;
        if (c->offset == 0.0f && u > 0.0) {
            double one_minus_th = (2.0 * e_m2) / (1.0 + e_m2);
            inv_R = one_minus_th / (double)rraw;
        } else {
            inv_R = 1.0 / (double)ai - th / (double)rraw;
        }
        if (!(inv_R > 0.0) || !isfinite(inv_R)) {
            st |= MOL_ST_RANGE;
            c->born_rad[i] = ai;
            c->dR_dI[i] = 0.0f;
            continue;
        }
        double R = 1.0 / inv_R;
        // Store dimensionless K_i = (dR_i / dI_i) / R_i^2 so Pass 2 cancels
        // R_i^2 algebraically against 1/R_i^2 (immune to 1e-20f..1e20f overflow/FTZ).
        double dR_k = (au > 360.0)
                          ? 0.0
                          : (((double)ai / (double)rraw) * sech2 * du_dpsi);
        float Rf = (float)R, dRf = (float)dR_k;
        if (!isfinite(Rf) || !isfinite(dRf)) st |= MOL_ST_RANGE;
        c->born_rad[i] = Rf;
        c->dR_dI[i] = dRf;
    }
    c->part_status[part] = st;
}

typedef struct gbsa_pass2_ctx {
    const float *px, *py, *pz, *q, *R, *dR_dI;
    float *force_out;
    float *B_out;
    uint32_t n;
    uint32_t i0, i1, n_parts;
    float tau;
    int want_forces;
    double part_energy[BM_MOL_MAX_THREADS];
    uint32_t part_status[BM_MOL_MAX_THREADS];
} gbsa_pass2_ctx;

static void gbsa_pass2_worker(void *vctx, uint32_t part)
{
    gbsa_pass2_ctx *c = (gbsa_pass2_ctx *)vctx;
    uint32_t span = c->i1 - c->i0;
    uint32_t a0 = c->i0 + (uint32_t)(((uint64_t)span * part) / c->n_parts);
    uint32_t a1 =
        c->i0 + (uint32_t)(((uint64_t)span * (part + 1u)) / c->n_parts);
    const uint32_t n = c->n;
    const float tau = c->tau;
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_q25 = vdupq_n_f32(0.25f);
    const float32x4_t v_neg_q25 = vdupq_n_f32(-0.25f);
    const float32x4_t v_lo = vdupq_n_f32(1e-14f);
    const float32x4_t v_hi = vdupq_n_f32(1e14f);

    double tot_e = 0.0;
    uint32_t st = 0u;

    for (uint32_t i = a0; i < a1; i++) {
        float xi = c->px[i], yi = c->py[i], zi = c->pz[i];
        float qi = c->q[i], Ri = c->R[i];
        double e_sum = -0.5 * (double)tau * ((double)qi * (double)qi / (double)Ri);
        double b_sum = 0.5 * (double)tau * ((double)qi * (double)qi);
        double fx = 0.0, fy = 0.0, fz = 0.0;

        float32x4_t vxi = vdupq_n_f32(xi);
        float32x4_t vyi = vdupq_n_f32(yi);
        float32x4_t vzi = vdupq_n_f32(zi);
        float32x4_t vRi = vdupq_n_f32(Ri);
        float32x4_t vqi = vdupq_n_f32(qi);
        float32x4_t ve = vdupq_n_f32(0.0f);
        float32x4_t vb = vdupq_n_f32(0.0f);
        float32x4_t vfx = vdupq_n_f32(0.0f);
        float32x4_t vfy = vdupq_n_f32(0.0f);
        float32x4_t vfz = vdupq_n_f32(0.0f);
        int ri_normal = (Ri > 1e-14f && Ri < 1e14f);

        uint32_t j = 0u;
        for (; j + 4u <= n; j += 4u) {
            int has_self = (i >= j && i < j + 4u);
            float32x4_t dx = vsubq_f32(vxi, vld1q_f32(&c->px[j]));
            float32x4_t dy = vsubq_f32(vyi, vld1q_f32(&c->py[j]));
            float32x4_t dz = vsubq_f32(vzi, vld1q_f32(&c->pz[j]));
            float32x4_t qj = vld1q_f32(&c->q[j]);
            float32x4_t Rj = vld1q_f32(&c->R[j]);
            float32x4_t d2 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            uint32x4_t ok = vandq_u32(vcgtq_f32(Rj, v_lo), vcltq_f32(Rj, v_hi));
            ok = vandq_u32(ok, vcltq_f32(d2, vdupq_n_f32(1e28f)));
            if (!has_self && ri_normal && vminvq_u32(ok) != 0u) {
                float32x4_t RR = vmulq_f32(vRi, Rj);
                float32x4_t D = vmulq_f32(v_q25, vdivq_f32(d2, RR));
                uint32x4_t d_ok = vcltq_f32(D, vdupq_n_f32(88.0f));
                float32x4_t D_cl = vminq_f32(D, vdupq_n_f32(88.0f));
                float32x4_t expD =
                    vbslq_f32(d_ok, neon_expf4(vnegq_f32(D_cl)),
                              vdupq_n_f32(0.0f));
                float32x4_t f2 = vfmaq_f32(d2, RR, expD);
                float32x4_t f = vsqrtq_f32(f2);
                float32x4_t qiqj = vmulq_f32(vqi, qj);
                float32x4_t q_f = vdivq_f32(qiqj, f);
                ve = vaddq_f32(ve, q_f);
                if (c->want_forces) {
                    float32x4_t q_f3 = vdivq_f32(q_f, f2);
                    float32x4_t dir_c = vmulq_f32(
                        q_f3, vfmaq_f32(v_one, v_neg_q25, expD));
                    vfx = vfmaq_f32(vfx, dir_c, dx);
                    vfy = vfmaq_f32(vfy, dir_c, dy);
                    vfz = vfmaq_f32(vfz, dir_c, dz);
                    float32x4_t expD_1pD = vbslq_f32(
                        d_ok, vmulq_f32(expD, vaddq_f32(v_one, D_cl)),
                        vdupq_n_f32(0.0f));
                    float32x4_t ri_f = vdivq_f32(vRi, f);
                    float32x4_t rr_f2 = vdivq_f32(RR, f2);
                    float32x4_t b_term = vmulq_f32(
                        vmulq_f32(qiqj, ri_f), vmulq_f32(rr_f2, expD_1pD));
                    vb = vaddq_f32(vb, b_term);
                }
            } else {
                for (uint32_t jj = j; jj < j + 4u; jj++) {
                    if (jj == i) continue;
                    double d = (double)norm3_safe_f32(xi - c->px[jj],
                                                      yi - c->py[jj],
                                                      zi - c->pz[jj]);
                    double rj_d = (double)c->R[jj];
                    double ri_d = (double)Ri;
                    double qq = (double)qi * (double)c->q[jj];
                    double s = d > ri_d ? d : ri_d;
                    if (rj_d > s) s = rj_d;
                    double ds = d / s, ris = ri_d / s, rjs = rj_d / s;
                    double rrs = ris * rjs;
                    double D = (rrs > 0.0) ? ((ds * ds) / (4.0 * rrs)) : 1000.0;
                    double expD = (D < 700.0) ? exp(-D) : 0.0;
                    double expD_1pD = (D < 700.0) ? (expD * (1.0 + D)) : 0.0;
                    double fs = sqrt(ds * ds + rrs * expD);
                    double f = fs * s;
                    e_sum += -0.5 * (double)tau * (qq / f);
                    if (c->want_forces) {
                        double q_f3 = ((qq / f) / f) / f;
                        double dir_c = -(double)tau * q_f3 * (1.0 - 0.25 * expD);
                        fx += dir_c * ((double)xi - (double)c->px[jj]);
                        fy += dir_c * ((double)yi - (double)c->py[jj]);
                        fz += dir_c * ((double)zi - (double)c->pz[jj]);
                        b_sum += 0.5 * (double)tau * qq * (ris / fs) *
                                 ((rrs / (fs * fs)) * expD_1pD);
                    }
                }
            }
        }
        for (; j < n; j++) {
            if (j == i) continue;
            double d = (double)norm3_safe_f32(xi - c->px[j], yi - c->py[j],
                                              zi - c->pz[j]);
            double rj_d = (double)c->R[j];
            double ri_d = (double)Ri;
            double qq = (double)qi * (double)c->q[j];
            double s = d > ri_d ? d : ri_d;
            if (rj_d > s) s = rj_d;
            double ds = d / s, ris = ri_d / s, rjs = rj_d / s;
            double rrs = ris * rjs;
            double D = (rrs > 0.0) ? ((ds * ds) / (4.0 * rrs)) : 1000.0;
            double expD = (D < 700.0) ? exp(-D) : 0.0;
            double expD_1pD = (D < 700.0) ? (expD * (1.0 + D)) : 0.0;
            double fs = sqrt(ds * ds + rrs * expD);
            double f = fs * s;
            e_sum += -0.5 * (double)tau * (qq / f);
            if (c->want_forces) {
                double q_f3 = ((qq / f) / f) / f;
                double dir_c = -(double)tau * q_f3 * (1.0 - 0.25 * expD);
                fx += dir_c * ((double)xi - (double)c->px[j]);
                fy += dir_c * ((double)yi - (double)c->py[j]);
                fz += dir_c * ((double)zi - (double)c->pz[j]);
                b_sum += 0.5 * (double)tau * qq * (ris / fs) *
                         ((rrs / (fs * fs)) * expD_1pD);
            }
        }

        e_sum += -0.5 * (double)tau * (double)vaddvq_f32(ve);
        if (!isfinite(e_sum)) st |= MOL_ST_RANGE;
        tot_e += e_sum;
        if (c->want_forces) {
            fx += -(double)tau * (double)vaddvq_f32(vfx);
            fy += -(double)tau * (double)vaddvq_f32(vfy);
            fz += -(double)tau * (double)vaddvq_f32(vfz);
            b_sum += 0.5 * (double)tau * (double)vaddvq_f32(vb);
            double B_val = (double)c->dR_dI[i] * b_sum;
            float Bf = (float)B_val;
            float fxf = (float)fx, fyf = (float)fy, fzf = (float)fz;
            if (!isfinite(Bf) || !isfinite(fxf) || !isfinite(fyf) ||
                !isfinite(fzf)) {
                st |= MOL_ST_RANGE;
            }
            c->B_out[i] = Bf;
            c->force_out[i * 4u + 0u] = fxf;
            c->force_out[i * 4u + 1u] = fyf;
            c->force_out[i * 4u + 2u] = fzf;
            c->force_out[i * 4u + 3u] = 0.0f;
        }
    }
    c->part_energy[part] = tot_e;
    c->part_status[part] = st;
}

typedef struct gbsa_pass3_ctx {
    const float *px, *py, *pz, *rho, *srho, *B;
    float *force_out;
    uint32_t n;
    uint32_t i0, i1, n_parts;
    double part_ssq[BM_MOL_MAX_THREADS];
    double part_peak[BM_MOL_MAX_THREADS];
    uint32_t part_status[BM_MOL_MAX_THREADS];
} gbsa_pass3_ctx;

static void gbsa_pass3_worker(void *vctx, uint32_t part)
{
    gbsa_pass3_ctx *c = (gbsa_pass3_ctx *)vctx;
    uint32_t span = c->i1 - c->i0;
    uint32_t a0 = c->i0 + (uint32_t)(((uint64_t)span * part) / c->n_parts);
    uint32_t a1 =
        c->i0 + (uint32_t)(((uint64_t)span * (part + 1u)) / c->n_parts);
    const uint32_t n = c->n;
    const float32x4_t d0 = vdupq_n_f32(1.33333337f);
    const float32x4_t d1 = vdupq_n_f32(2.40000010f);
    const float32x4_t d2 = vdupq_n_f32(3.42857146f);
    const float32x4_t d3 = vdupq_n_f32(4.44444466f);
    const float32x4_t d4 = vdupq_n_f32(5.45454550f);
    const float32x4_t q25 = vdupq_n_f32(0.25f);
    const float32x4_t rlo = vdupq_n_f32(1e-15f);
    const float32x4_t rhi = vdupq_n_f32(1e15f);

    double ssq = 0.0, peak = 0.0;
    uint32_t st = 0u;

    for (uint32_t i = a0; i < a1; i++) {
        float xi = c->px[i], yi = c->py[i], zi = c->pz[i];
        float ai = c->rho[i], bi = c->srho[i], Bi = c->B[i];
        float32x4_t vxi = vdupq_n_f32(xi);
        float32x4_t vyi = vdupq_n_f32(yi);
        float32x4_t vzi = vdupq_n_f32(zi);
        float32x4_t vai = vdupq_n_f32(ai);
        float32x4_t vbi = vdupq_n_f32(bi);
        float32x4_t vBi = vdupq_n_f32(Bi);
        float32x4_t vfx = vdupq_n_f32(0.0f);
        float32x4_t vfy = vdupq_n_f32(0.0f);
        float32x4_t vfz = vdupq_n_f32(0.0f);
        double fx_s = 0.0, fy_s = 0.0, fz_s = 0.0;

        uint32_t j = 0u;
        for (; j + 4u <= n; j += 4u) {
            int has_self = (i >= j && i < j + 4u);
            float32x4_t dx = vsubq_f32(vxi, vld1q_f32(&c->px[j]));
            float32x4_t dy = vsubq_f32(vyi, vld1q_f32(&c->py[j]));
            float32x4_t dz = vsubq_f32(vzi, vld1q_f32(&c->pz[j]));
            float32x4_t aj = vld1q_f32(&c->rho[j]);
            float32x4_t bj = vld1q_f32(&c->srho[j]);
            float32x4_t Bj = vld1q_f32(&c->B[j]);
            float32x4_t d2v = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
            float32x4_t r = vsqrtq_f32(d2v);
            uint32x4_t ok = vandq_u32(vcgtq_f32(r, rlo), vcltq_f32(r, rhi));
            ok = vandq_u32(ok, vcgeq_f32(r, vaddq_f32(vai, bj)));
            ok = vandq_u32(ok, vcgeq_f32(r, vaddq_f32(aj, vbi)));
            ok = vandq_u32(ok, vcltq_f32(vmaxq_f32(bj, vbi), vmulq_f32(q25, r)));
            if (!has_self && vminvq_u32(ok) != 0u) {
                float32x4_t t_ij = vdivq_f32(bj, r);
                float32x4_t t2_ij = vmulq_f32(t_ij, t_ij);
                float32x4_t p_ij = vfmaq_f32(d3, d4, t2_ij);
                p_ij = vfmaq_f32(d2, p_ij, t2_ij);
                p_ij = vfmaq_f32(d1, p_ij, t2_ij);
                p_ij = vfmaq_f32(d0, p_ij, t2_ij);

                float32x4_t t_ji = vdivq_f32(vbi, r);
                float32x4_t t2_ji = vmulq_f32(t_ji, t_ji);
                float32x4_t p_ji = vfmaq_f32(d3, d4, t2_ji);
                p_ji = vfmaq_f32(d2, p_ji, t2_ji);
                p_ji = vfmaq_f32(d1, p_ji, t2_ji);
                p_ji = vfmaq_f32(d0, p_ji, t2_ji);

                // Force coef = -(Bi*dHij + Bj*dHji)/r = +((Bi*t_ij^3*p_ij + Bj*t_ji^3*p_ji) / r^3)
                float32x4_t num = vfmaq_f32(
                    vmulq_f32(vBi, vmulq_f32(vmulq_f32(t_ij, t2_ij), p_ij)),
                    Bj, vmulq_f32(vmulq_f32(t_ji, t2_ji), p_ji));
                float32x4_t coef = vdivq_f32(vdivq_f32(num, d2v), r);
                vfx = vfmaq_f32(vfx, coef, dx);
                vfy = vfmaq_f32(vfy, coef, dy);
                vfz = vfmaq_f32(vfz, coef, dz);
            } else {
                for (uint32_t jj = j; jj < j + 4u; jj++) {
                    if (jj == i) continue;
                    float rx = xi - c->px[jj];
                    float ry = yi - c->py[jj];
                    float rz = zi - c->pz[jj];
                    float d = norm3_safe_f32(rx, ry, rz);
                    if (d <= 0.0f) continue;
                    float dh_ij = hct_deriv_f32(d, ai, c->srho[jj]);
                    float dh_ji = hct_deriv_f32(d, c->rho[jj], bi);
                    double coef = -((double)Bi * (double)dh_ij +
                                    (double)c->B[jj] * (double)dh_ji) /
                                  (double)d;
                    fx_s += coef * (double)rx;
                    fy_s += coef * (double)ry;
                    fz_s += coef * (double)rz;
                }
            }
        }
        for (; j < n; j++) {
            if (j == i) continue;
            float rx = xi - c->px[j], ry = yi - c->py[j], rz = zi - c->pz[j];
            float d = norm3_safe_f32(rx, ry, rz);
            if (d <= 0.0f) continue;
            float dh_ij = hct_deriv_f32(d, ai, c->srho[j]);
            float dh_ji = hct_deriv_f32(d, c->rho[j], bi);
            double coef = -((double)Bi * (double)dh_ij +
                            (double)c->B[j] * (double)dh_ji) /
                          (double)d;
            fx_s += coef * (double)rx;
            fy_s += coef * (double)ry;
            fz_s += coef * (double)rz;
        }

        float fx = (float)((double)c->force_out[i * 4u + 0u] + fx_s +
                           (double)vaddvq_f32(vfx));
        float fy = (float)((double)c->force_out[i * 4u + 1u] + fy_s +
                           (double)vaddvq_f32(vfy));
        float fz = (float)((double)c->force_out[i * 4u + 2u] + fz_s +
                           (double)vaddvq_f32(vfz));
        if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) st |= MOL_ST_RANGE;
        c->force_out[i * 4u + 0u] = fx;
        c->force_out[i * 4u + 1u] = fy;
        c->force_out[i * 4u + 2u] = fz;
        c->force_out[i * 4u + 3u] = 0.0f;
        double f2 = (double)fx * fx + (double)fy * fy + (double)fz * fz;
        ssq += f2;
        double fm = sqrt(f2);
        if (fm > peak) peak = fm;
    }
    c->part_ssq[part] = ssq;
    c->part_peak[part] = peak;
    c->part_status[part] = st;
}

static bm_status gbsa_pack_soa(const float *pos_rad, const float *charges,
                               const float *scales, uint32_t n, float offset,
                               float *px, float *py, float *pz, float *r_raw,
                               float *rho, float *srho)
{
    uint32_t st = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        float x = pos_rad[i * 4u + 0u];
        float y = pos_rad[i * 4u + 1u];
        float z = pos_rad[i * 4u + 2u];
        float r = pos_rad[i * 4u + 3u];
        float q = charges[i];
        float sc = scales != NULL ? scales[i] : 0.85f;
        if (!isfinite(x) || !isfinite(y) || !isfinite(z) || !isfinite(r) ||
            !isfinite(q) || !isfinite(sc)) {
            st |= MOL_ST_NONFINITE;
        } else if (r <= offset || sc <= 0.0f) {
            st |= MOL_ST_RANGE;
        } else {
            float rh = r - offset;
            float srh = sc * rh;
            if (!isfinite(rh) || !isfinite(srh)) {
                st |= MOL_ST_RANGE;
            } else {
                px[i] = x;
                py[i] = y;
                pz[i] = z;
                r_raw[i] = r;
                rho[i] = rh;
                srho[i] = srh;
            }
        }
    }
    return flags_to_status(st);
}

MOL_HIDDEN bm_status bm_mol_cpu_gbsa_pass1_range(
    const float *pos_rad, const float *charges, const float *scales,
    float *born_rad_out, float *dR_dI_out, const bm_mol_gbsa_params *params,
    uint32_t i0, uint32_t i1)
{
    const uint32_t n = params->n;
    const size_t arr_b = align_up_64((size_t)n * sizeof(float));
    int slot = -1;
    uint8_t *mem = (uint8_t *)mol_scratch_alloc(arr_b * 6u, &slot);
    if (mem == NULL) return BM_ERR_MEMORY;
    float *px = (float *)(mem + arr_b * 0u);
    float *py = (float *)(mem + arr_b * 1u);
    float *pz = (float *)(mem + arr_b * 2u);
    float *r_raw = (float *)(mem + arr_b * 3u);
    float *rho = (float *)(mem + arr_b * 4u);
    float *srho = (float *)(mem + arr_b * 5u);

    bm_status st = gbsa_pack_soa(pos_rad, charges, scales, n,
                                 params->radius_offset, px, py, pz, r_raw, rho,
                                 srho);
    if (st != BM_OK) {
        mol_scratch_free(mem, slot);
        return st;
    }

    uint32_t span = i1 > i0 ? (i1 - i0) : 0u;
    uint32_t parts = resolve_threads(params->threads, span, 32u);
    gbsa_pass1_ctx p1;
    memset(&p1, 0, sizeof p1);
    p1.px = px;
    p1.py = py;
    p1.pz = pz;
    p1.r_raw = r_raw;
    p1.rho = rho;
    p1.srho = srho;
    p1.born_rad = born_rad_out;
    p1.dR_dI = dR_dI_out;
    p1.n = n;
    p1.i0 = i0;
    p1.i1 = i1;
    p1.n_parts = parts;
    p1.alpha = params->obc_alpha;
    p1.beta = params->obc_beta;
    p1.gamma = params->obc_gamma;
    p1.offset = params->radius_offset;
    if (span > 0u) {
        if (parts == 1u) gbsa_pass1_worker(&p1, 0u);
        else bm_sme_pool_run(gbsa_pass1_worker, &p1, parts);
    }
    uint32_t wst = 0u;
    for (uint32_t p = 0u; p < parts; p++) wst |= p1.part_status[p];
    mol_scratch_free(mem, slot);
    return flags_to_status(wst);
}

MOL_HIDDEN bm_status bm_mol_cpu_gbsa_pass2_range(
    const float *pos_rad, const float *charges, const float *born_rad,
    const float *dR_dI, float *force_out, float *B_out,
    const bm_mol_gbsa_params *params, uint32_t i0, uint32_t i1,
    double *energy_out)
{
    const uint32_t n = params->n;
    const size_t arr_b = align_up_64((size_t)n * sizeof(float));
    int slot = -1;
    uint8_t *mem = (uint8_t *)mol_scratch_alloc(arr_b * 3u, &slot);
    if (mem == NULL) return BM_ERR_MEMORY;
    float *px = (float *)(mem + arr_b * 0u);
    float *py = (float *)(mem + arr_b * 1u);
    float *pz = (float *)(mem + arr_b * 2u);
    for (uint32_t i = 0u; i < n; i++) {
        px[i] = pos_rad[i * 4u + 0u];
        py[i] = pos_rad[i * 4u + 1u];
        pz[i] = pos_rad[i * 4u + 2u];
    }

    float tau = (float)((double)params->coulomb_const *
                        (1.0 / (double)params->eps_in -
                         1.0 / (double)params->eps_out));
    uint32_t span = i1 > i0 ? (i1 - i0) : 0u;
    uint32_t parts = resolve_threads(params->threads, span, 32u);
    gbsa_pass2_ctx p2;
    memset(&p2, 0, sizeof p2);
    p2.px = px;
    p2.py = py;
    p2.pz = pz;
    p2.q = charges;
    p2.R = born_rad;
    p2.dR_dI = dR_dI;
    p2.force_out = force_out;
    p2.B_out = B_out;
    p2.n = n;
    p2.i0 = i0;
    p2.i1 = i1;
    p2.n_parts = parts;
    p2.tau = tau;
    p2.want_forces = force_out != NULL ? 1 : 0;
    if (span > 0u) {
        if (parts == 1u) gbsa_pass2_worker(&p2, 0u);
        else bm_sme_pool_run(gbsa_pass2_worker, &p2, parts);
    }
    double tot_e = 0.0;
    uint32_t wst = 0u;
    for (uint32_t p = 0u; p < parts; p++) {
        tot_e += p2.part_energy[p];
        wst |= p2.part_status[p];
    }
    mol_scratch_free(mem, slot);
    if (energy_out != NULL) *energy_out = tot_e;
    return flags_to_status(wst);
}

MOL_HIDDEN bm_status bm_mol_cpu_gbsa_pass3_range(
    const float *pos_rad, const float *charges, const float *scales,
    const float *B_in, float *force_out, const bm_mol_gbsa_params *params,
    uint32_t i0, uint32_t i1, double *ssq_out, double *peak_out)
{
    const uint32_t n = params->n;
    const size_t arr_b = align_up_64((size_t)n * sizeof(float));
    int slot = -1;
    uint8_t *mem = (uint8_t *)mol_scratch_alloc(arr_b * 6u, &slot);
    if (mem == NULL) return BM_ERR_MEMORY;
    float *px = (float *)(mem + arr_b * 0u);
    float *py = (float *)(mem + arr_b * 1u);
    float *pz = (float *)(mem + arr_b * 2u);
    float *r_raw = (float *)(mem + arr_b * 3u);
    float *rho = (float *)(mem + arr_b * 4u);
    float *srho = (float *)(mem + arr_b * 5u);
    bm_status st = gbsa_pack_soa(pos_rad, charges, scales, n,
                                 params->radius_offset, px, py, pz, r_raw, rho,
                                 srho);
    if (st != BM_OK) {
        mol_scratch_free(mem, slot);
        return st;
    }

    uint32_t span = i1 > i0 ? (i1 - i0) : 0u;
    uint32_t parts = resolve_threads(params->threads, span, 32u);
    gbsa_pass3_ctx p3;
    memset(&p3, 0, sizeof p3);
    p3.px = px;
    p3.py = py;
    p3.pz = pz;
    p3.rho = rho;
    p3.srho = srho;
    p3.B = B_in;
    p3.force_out = force_out;
    p3.n = n;
    p3.i0 = i0;
    p3.i1 = i1;
    p3.n_parts = parts;
    if (span > 0u) {
        if (parts == 1u) gbsa_pass3_worker(&p3, 0u);
        else bm_sme_pool_run(gbsa_pass3_worker, &p3, parts);
    }
    double ssq = 0.0, peak = 0.0;
    uint32_t wst = 0u;
    for (uint32_t p = 0u; p < parts; p++) {
        ssq += p3.part_ssq[p];
        if (p3.part_peak[p] > peak) peak = p3.part_peak[p];
        wst |= p3.part_status[p];
    }
    mol_scratch_free(mem, slot);
    if (ssq_out != NULL) *ssq_out = ssq;
    if (peak_out != NULL) *peak_out = peak;
    return flags_to_status(wst);
}

bm_status bm_cpu_mol_gbsa_f32(const float *pos_rad, const float *charges,
                              const float *scales, float *born_rad_out,
                              float *force_out, double *energy_out,
                              const bm_mol_gbsa_params *params,
                              bm_mol_info *info)
{
    bm_status st = bm_mol_gbsa_params_check(params);
    if (st != BM_OK) return st;
    if (pos_rad == NULL || charges == NULL || born_rad_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t n = params->n;
    mol_ptr_range outs[2] = {
        {born_rad_out, n * sizeof(float)},
        {force_out, force_out != NULL ? n * 4u * sizeof(float) : 0u},
    };
    mol_ptr_range ins[3] = {
        {pos_rad, n * 4u * sizeof(float)},
        {charges, n * sizeof(float)},
        {scales, scales != NULL ? n * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

    const size_t arr_b = align_up_64(n * sizeof(float));
    int slot = -1;
    uint8_t *mem = (uint8_t *)mol_scratch_alloc(arr_b * 8u, &slot);
    if (mem == NULL) return BM_ERR_MEMORY;

    float *px = (float *)(mem + arr_b * 0u);
    float *py = (float *)(mem + arr_b * 1u);
    float *pz = (float *)(mem + arr_b * 2u);
    float *r_raw = (float *)(mem + arr_b * 3u);
    float *rho = (float *)(mem + arr_b * 4u);
    float *srho = (float *)(mem + arr_b * 5u);
    float *dR_dI = (float *)(mem + arr_b * 6u);
    float *B_arr = (float *)(mem + arr_b * 7u);

    st = gbsa_pack_soa(pos_rad, charges, scales, params->n,
                       params->radius_offset, px, py, pz, r_raw, rho, srho);
    if (st != BM_OK) {
        mol_scratch_free(mem, slot);
        return st;
    }

    uint32_t parts = resolve_threads(params->threads, params->n, 32u);
    gbsa_pass1_ctx p1;
    memset(&p1, 0, sizeof p1);
    p1.px = px; p1.py = py; p1.pz = pz;
    p1.r_raw = r_raw; p1.rho = rho; p1.srho = srho;
    p1.born_rad = born_rad_out; p1.dR_dI = dR_dI;
    p1.n = params->n; p1.i0 = 0u; p1.i1 = params->n; p1.n_parts = parts;
    p1.alpha = params->obc_alpha;
    p1.beta = params->obc_beta;
    p1.gamma = params->obc_gamma;
    p1.offset = params->radius_offset;
    if (parts == 1u) gbsa_pass1_worker(&p1, 0u);
    else bm_sme_pool_run(gbsa_pass1_worker, &p1, parts);
    uint32_t wst = 0u;
    for (uint32_t p = 0u; p < parts; p++) wst |= p1.part_status[p];
    st = flags_to_status(wst);
    if (st != BM_OK) {
        mol_scratch_free(mem, slot);
        return st;
    }

    float tau = (float)((double)params->coulomb_const *
                        (1.0 / (double)params->eps_in -
                         1.0 / (double)params->eps_out));
    gbsa_pass2_ctx p2;
    memset(&p2, 0, sizeof p2);
    p2.px = px; p2.py = py; p2.pz = pz;
    p2.q = charges; p2.R = born_rad_out; p2.dR_dI = dR_dI;
    p2.force_out = force_out; p2.B_out = B_arr;
    p2.n = params->n; p2.i0 = 0u; p2.i1 = params->n; p2.n_parts = parts;
    p2.tau = tau;
    p2.want_forces = force_out != NULL ? 1 : 0;
    if (parts == 1u) gbsa_pass2_worker(&p2, 0u);
    else bm_sme_pool_run(gbsa_pass2_worker, &p2, parts);
    double tot_e = 0.0;
    wst = 0u;
    for (uint32_t p = 0u; p < parts; p++) {
        tot_e += p2.part_energy[p];
        wst |= p2.part_status[p];
    }
    st = flags_to_status(wst);
    if (st != BM_OK) {
        mol_scratch_free(mem, slot);
        return st;
    }

    double ssq = 0.0, peak = 0.0;
    if (force_out != NULL) {
        gbsa_pass3_ctx p3;
        memset(&p3, 0, sizeof p3);
        p3.px = px; p3.py = py; p3.pz = pz;
        p3.rho = rho; p3.srho = srho; p3.B = B_arr;
        p3.force_out = force_out;
        p3.n = params->n; p3.i0 = 0u; p3.i1 = params->n; p3.n_parts = parts;
        if (parts == 1u) gbsa_pass3_worker(&p3, 0u);
        else bm_sme_pool_run(gbsa_pass3_worker, &p3, parts);
        wst = 0u;
        for (uint32_t p = 0u; p < parts; p++) {
            ssq += p3.part_ssq[p];
            if (p3.part_peak[p] > peak) peak = p3.part_peak[p];
            wst |= p3.part_status[p];
        }
        st = flags_to_status(wst);
        if (st != BM_OK) {
            mol_scratch_free(mem, slot);
            return st;
        }
    } else {
        for (uint32_t i = 0u; i < params->n; i++) {
            double r = (double)born_rad_out[i];
            ssq += r * r;
            if (r > peak) peak = r;
        }
    }

    mol_scratch_free(mem, slot);
    if (energy_out != NULL) *energy_out = tot_e;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n;
        info->total_value = tot_e;
        info->output_rms = sqrt(ssq / (double)params->n);
        info->output_peak = peak;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. 3D Linearized & Nonlinear Poisson-Boltzmann Multigrid Solver (CPU)
// ---------------------------------------------------------------------------

#define PB_MAX_LEVELS 10u

typedef struct pb_level_desc {
    uint32_t nx, ny, nz;
    size_t n_vox;
    float h;
    float inv_h2;
    int is_vertex; // 1 = vertex-centered (odd 2^k+1), 0 = cell-centered (even)
} pb_level_desc;

static uint32_t pb_build_levels(uint32_t nx, uint32_t ny, uint32_t nz, float h,
                                pb_level_desc levels[PB_MAX_LEVELS])
{
    uint32_t L = 0u;
    levels[0].nx = nx;
    levels[0].ny = ny;
    levels[0].nz = nz;
    levels[0].n_vox = (size_t)nx * ny * nz;
    levels[0].h = h;
    levels[0].inv_h2 = (1.0f / h) / h;
    levels[0].is_vertex = 1; // Level 0 always keeps outer faces Dirichlet
    L = 1u;

    while (L < PB_MAX_LEVELS) {
        uint32_t ax = levels[L - 1u].nx;
        uint32_t ay = levels[L - 1u].ny;
        uint32_t az = levels[L - 1u].nz;
        if (ax >= 8u && ay >= 8u && az >= 8u && ((ax & 1u) == 0u) &&
            ((ay & 1u) == 0u) && ((az & 1u) == 0u)) {
            levels[L].nx = ax >> 1;
            levels[L].ny = ay >> 1;
            levels[L].nz = az >> 1;
            levels[L].n_vox = (size_t)levels[L].nx * levels[L].ny * levels[L].nz;
            levels[L].h = levels[L - 1u].h * 2.0f;
            levels[L].inv_h2 = (1.0f / levels[L].h) / levels[L].h;
            levels[L].is_vertex = 0;
            L++;
        } else if (ax >= 9u && ay >= 9u && az >= 9u && ((ax & 1u) == 1u) &&
                   ((ay & 1u) == 1u) && ((az & 1u) == 1u)) {
            levels[L].nx = (ax + 1u) >> 1;
            levels[L].ny = (ay + 1u) >> 1;
            levels[L].nz = (az + 1u) >> 1;
            levels[L].n_vox = (size_t)levels[L].nx * levels[L].ny * levels[L].nz;
            levels[L].h = levels[L - 1u].h * 2.0f;
            levels[L].inv_h2 = (1.0f / levels[L].h) / levels[L].h;
            levels[L].is_vertex = 1;
            L++;
        } else {
            break;
        }
        if (levels[L - 1u].n_vox <= 512u) break;
    }
    return L;
}

// Overflow-safe sinh(u) / cosh(u) damped Newton-GS scalar update.
static inline float pb_newton_step_f32(float u, float s_diag, float s_nb,
                                       float k2, float rhs, int nonlinear)
{
    if (!nonlinear || k2 <= 0.0f) {
        float den = s_diag + k2;
        return den > 0.0f ? (rhs + s_nb) / den : 0.0f;
    }
    for (int it = 0; it < 2; it++) {
        float au = fabsf(u);
        float delta;
        if (au <= 40.0f) {
            float sh = sinhf(u);
            float ch = coshf(u);
            float g = s_diag * u - s_nb + k2 * sh - rhs;
            float gp = s_diag + k2 * ch;
            delta = (gp > 0.0f && isfinite(g) && isfinite(gp)) ? (-g / gp)
                                                               : 0.0f;
        } else {
            // Asymptotic log-domain step: prevents sinh(u) overflow into +Inf
            float lin_rhs = rhs + s_nb - s_diag * u;
            float ar = fabsf(lin_rhs) / k2;
            if (ar > 1.0f && isfinite(ar)) {
                float target = copysignf(logf(2.0f * ar), lin_rhs);
                delta = target - u;
            } else {
                delta = -copysignf(4.0f, u);
            }
        }
        if (delta > 4.0f) delta = 4.0f;
        if (delta < -4.0f) delta = -4.0f;
        u += delta;
        if (fabsf(delta) < 1e-6f) break;
    }
    return u;
}

static inline float pb_sinh_safe_f32(float u)
{
    float uc = u;
    if (uc > 80.0f) uc = 80.0f;
    if (uc < -80.0f) uc = -80.0f;
    return sinhf(uc);
}

static inline float pb_cosh_safe_f32(float u)
{
    float au = fabsf(u);
    if (au > 40.0f) au = 40.0f;
    return coshf(au);
}

typedef struct pb_rbgs_ctx {
    float *phi;
    const float *eps;
    const float *k2;
    const float *rhs;
    pb_level_desc lv;
    int nonlinear;
    int fixed_bc; // 1 = keep outer boundary fixed (level 0 or vertex coarse)
    uint32_t color;
    uint32_t n_parts;
} pb_rbgs_ctx;

static void pb_rbgs_worker(void *vctx, uint32_t part)
{
    pb_rbgs_ctx *c = (pb_rbgs_ctx *)vctx;
    const uint32_t nx = c->lv.nx, ny = c->lv.ny, nz = c->lv.nz;
    const size_t plane = (size_t)nx * ny;
    const float inv_h2 = c->lv.inv_h2;
    const uint32_t z_lo = c->fixed_bc ? 1u : 0u;
    const uint32_t z_hi = c->fixed_bc ? (nz - 1u) : nz;
    const uint32_t y_lo = c->fixed_bc ? 1u : 0u;
    const uint32_t y_hi = c->fixed_bc ? (ny - 1u) : ny;
    const uint32_t x_lo = c->fixed_bc ? 1u : 0u;
    const uint32_t x_hi = c->fixed_bc ? (nx - 1u) : nx;
    const uint32_t z_span = z_hi > z_lo ? (z_hi - z_lo) : 0u;
    const uint32_t zs = z_lo + (uint32_t)(((uint64_t)z_span * part) / c->n_parts);
    const uint32_t ze =
        z_lo + (uint32_t)(((uint64_t)z_span * (part + 1u)) / c->n_parts);

    for (uint32_t z = zs; z < ze; z++) {
        for (uint32_t y = y_lo; y < y_hi; y++) {
            size_t row = (size_t)z * plane + (size_t)y * nx;
            uint32_t x = x_lo;
            if (((x + y + z) & 1u) != c->color) x++;
            for (; x < x_hi; x += 2u) {
                size_t idx = row + x;
                float ec = c->eps[idx];
                float exm = x > 0u ? harmonic_mean_f32(ec, c->eps[idx - 1u])
                                   : (2.0f * ec);
                float exp_ = x + 1u < nx
                                 ? harmonic_mean_f32(ec, c->eps[idx + 1u])
                                 : (2.0f * ec);
                float eym = y > 0u ? harmonic_mean_f32(ec, c->eps[idx - nx])
                                   : (2.0f * ec);
                float eyp = y + 1u < ny ? harmonic_mean_f32(ec, c->eps[idx + nx])
                                        : (2.0f * ec);
                float ezm = z > 0u ? harmonic_mean_f32(ec, c->eps[idx - plane])
                                   : (2.0f * ec);
                float ezp = z + 1u < nz
                                ? harmonic_mean_f32(ec, c->eps[idx + plane])
                                : (2.0f * ec);

                float pxm = x > 0u ? c->phi[idx - 1u] : 0.0f;
                float pxp = x + 1u < nx ? c->phi[idx + 1u] : 0.0f;
                float pym = y > 0u ? c->phi[idx - nx] : 0.0f;
                float pyp = y + 1u < ny ? c->phi[idx + nx] : 0.0f;
                float pzm = z > 0u ? c->phi[idx - plane] : 0.0f;
                float pzp = z + 1u < nz ? c->phi[idx + plane] : 0.0f;

                float s_diag = (exm + exp_ + eym + eyp + ezm + ezp) * inv_h2;
                float s_nb = (exm * pxm + exp_ * pxp + eym * pym + eyp * pyp +
                              ezm * pzm + ezp * pzp) *
                             inv_h2;
                c->phi[idx] = pb_newton_step_f32(c->phi[idx], s_diag, s_nb,
                                                 c->k2[idx], c->rhs[idx],
                                                 c->nonlinear);
            }
        }
    }
}

static void pb_run_rbgs(float *phi, const float *eps, const float *k2,
                        const float *rhs, pb_level_desc lv, int nonlinear,
                        int fixed_bc, uint32_t sweeps, uint32_t threads)
{
    uint32_t z_cnt = fixed_bc ? (lv.nz - 2u) : lv.nz;
    uint32_t parts = resolve_threads(threads, z_cnt, 2u);
    if (lv.n_vox < 4096u) parts = 1u;
    pb_rbgs_ctx ctx;
    ctx.phi = phi;
    ctx.eps = eps;
    ctx.k2 = k2;
    ctx.rhs = rhs;
    ctx.lv = lv;
    ctx.nonlinear = nonlinear;
    ctx.fixed_bc = fixed_bc;
    ctx.n_parts = parts;
    for (uint32_t s = 0u; s < sweeps; s++) {
        for (uint32_t col = 0u; col < 2u; col++) {
            ctx.color = col;
            if (parts == 1u) pb_rbgs_worker(&ctx, 0u);
            else bm_sme_pool_run(pb_rbgs_worker, &ctx, parts);
        }
    }
}

typedef struct pb_resid_ctx {
    const float *phi, *eps, *k2, *rhs;
    float *r_out;
    float *keff_out;
    pb_level_desc lv;
    int nonlinear;
    int fixed_bc;
    uint32_t n_parts;
    double part_r2[BM_MOL_MAX_THREADS];
    double part_b2[BM_MOL_MAX_THREADS];
} pb_resid_ctx;

static void pb_resid_worker(void *vctx, uint32_t part)
{
    pb_resid_ctx *c = (pb_resid_ctx *)vctx;
    const uint32_t nx = c->lv.nx, ny = c->lv.ny, nz = c->lv.nz;
    const size_t plane = (size_t)nx * ny;
    const float inv_h2 = c->lv.inv_h2;
    const uint32_t zs = (uint32_t)(((uint64_t)nz * part) / c->n_parts);
    const uint32_t ze = (uint32_t)(((uint64_t)nz * (part + 1u)) / c->n_parts);
    double r2 = 0.0, b2 = 0.0;

    for (uint32_t z = zs; z < ze; z++) {
        int zb = c->fixed_bc && (z == 0u || z + 1u == nz);
        for (uint32_t y = 0u; y < ny; y++) {
            int yb = zb || (c->fixed_bc && (y == 0u || y + 1u == ny));
            size_t row = (size_t)z * plane + (size_t)y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                size_t idx = row + x;
                if (yb || (c->fixed_bc && (x == 0u || x + 1u == nx))) {
                    if (c->r_out != NULL) c->r_out[idx] = 0.0f;
                    if (c->keff_out != NULL) c->keff_out[idx] = c->k2[idx];
                    continue;
                }
                float ec = c->eps[idx];
                float pc = c->phi[idx];
                float exm = x > 0u ? harmonic_mean_f32(ec, c->eps[idx - 1u])
                                   : (2.0f * ec);
                float exp_ = x + 1u < nx
                                 ? harmonic_mean_f32(ec, c->eps[idx + 1u])
                                 : (2.0f * ec);
                float eym = y > 0u ? harmonic_mean_f32(ec, c->eps[idx - nx])
                                   : (2.0f * ec);
                float eyp = y + 1u < ny ? harmonic_mean_f32(ec, c->eps[idx + nx])
                                        : (2.0f * ec);
                float ezm = z > 0u ? harmonic_mean_f32(ec, c->eps[idx - plane])
                                   : (2.0f * ec);
                float ezp = z + 1u < nz
                                ? harmonic_mean_f32(ec, c->eps[idx + plane])
                                : (2.0f * ec);

                float pxm = x > 0u ? c->phi[idx - 1u] : 0.0f;
                float pxp = x + 1u < nx ? c->phi[idx + 1u] : 0.0f;
                float pym = y > 0u ? c->phi[idx - nx] : 0.0f;
                float pyp = y + 1u < ny ? c->phi[idx + nx] : 0.0f;
                float pzm = z > 0u ? c->phi[idx - plane] : 0.0f;
                float pzp = z + 1u < nz ? c->phi[idx + plane] : 0.0f;

                float lap = (exm * (pc - pxm) + exp_ * (pc - pxp) +
                             eym * (pc - pym) + eyp * (pc - pyp) +
                             ezm * (pc - pzm) + ezp * (pc - pzp)) *
                            inv_h2;
                float k2c = c->k2[idx];
                float nl = c->nonlinear
                               ? (k2c > 0.0f ? k2c * pb_sinh_safe_f32(pc) : 0.0f)
                               : (k2c * pc);
                float rv = c->rhs[idx] - (lap + nl);
                if (c->r_out != NULL) c->r_out[idx] = rv;
                if (c->keff_out != NULL) {
                    float ke = c->nonlinear
                                   ? (k2c > 0.0f ? k2c * pb_cosh_safe_f32(pc)
                                                 : 0.0f)
                                   : k2c;
                    if (ke > 1e18f) ke = 1e18f;
                    c->keff_out[idx] = ke;
                }
                r2 += (double)rv * (double)rv;
                b2 += (double)c->rhs[idx] * (double)c->rhs[idx];
            }
        }
    }
    c->part_r2[part] = r2;
    c->part_b2[part] = b2;
}

static void pb_compute_resid(const float *phi, const float *eps,
                             const float *k2, const float *rhs, float *r_out,
                             float *keff_out, pb_level_desc lv, int nonlinear,
                             int fixed_bc, uint32_t threads, double *r2_out,
                             double *b2_out)
{
    uint32_t parts = resolve_threads(threads, lv.nz, 2u);
    if (lv.n_vox < 4096u) parts = 1u;
    pb_resid_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.phi = phi;
    ctx.eps = eps;
    ctx.k2 = k2;
    ctx.rhs = rhs;
    ctx.r_out = r_out;
    ctx.keff_out = keff_out;
    ctx.lv = lv;
    ctx.nonlinear = nonlinear;
    ctx.fixed_bc = fixed_bc;
    ctx.n_parts = parts;
    if (parts == 1u) pb_resid_worker(&ctx, 0u);
    else bm_sme_pool_run(pb_resid_worker, &ctx, parts);
    double r2 = 0.0, b2 = 0.0;
    for (uint32_t p = 0u; p < parts; p++) {
        r2 += ctx.part_r2[p];
        b2 += ctx.part_b2[p];
    }
    if (r2_out != NULL) *r2_out = r2;
    if (b2_out != NULL) *b2_out = b2;
}

typedef struct pb_transfer_ctx {
    const float *src0, *src1, *src2;
    float *dst0, *dst1, *dst2;
    pb_level_desc fine, coarse;
    int clamp_step;
    int fixed_fine_bc;
    uint32_t n_parts;
} pb_transfer_ctx;

static void pb_restrict_worker(void *vctx, uint32_t part)
{
    pb_transfer_ctx *c = (pb_transfer_ctx *)vctx;
    const uint32_t cnx = c->coarse.nx, cny = c->coarse.ny, cnz = c->coarse.nz;
    const uint32_t fnx = c->fine.nx, fny = c->fine.ny;
    const size_t fplane = (size_t)fnx * fny;
    const size_t cplane = (size_t)cnx * cny;
    const uint32_t zs = (uint32_t)(((uint64_t)cnz * part) / c->n_parts);
    const uint32_t ze = (uint32_t)(((uint64_t)cnz * (part + 1u)) / c->n_parts);

    if (!c->coarse.is_vertex) {
        // Cell-centered 2x2x2 averaging for r, eps, and k_eff^2
        for (uint32_t cz = zs; cz < ze; cz++) {
            size_t fz = (size_t)(cz << 1) * fplane;
            for (uint32_t cy = 0u; cy < cny; cy++) {
                size_t fy = fz + (size_t)(cy << 1) * fnx;
                size_t crow = (size_t)cz * cplane + (size_t)cy * cnx;
                for (uint32_t cx = 0u; cx < cnx; cx++) {
                    size_t b0 = fy + (size_t)(cx << 1);
                    size_t b1 = b0 + fplane;
                    float r = 0.125f * ((c->src0[b0] + c->src0[b0 + 1u] +
                                         c->src0[b0 + fnx] +
                                         c->src0[b0 + fnx + 1u]) +
                                        (c->src0[b1] + c->src0[b1 + 1u] +
                                         c->src0[b1 + fnx] +
                                         c->src0[b1 + fnx + 1u]));
                    c->dst0[crow + cx] = r;
                    if (c->dst1 != NULL) {
                        float e = 0.125f * ((c->src1[b0] + c->src1[b0 + 1u] +
                                             c->src1[b0 + fnx] +
                                             c->src1[b0 + fnx + 1u]) +
                                            (c->src1[b1] + c->src1[b1 + 1u] +
                                             c->src1[b1 + fnx] +
                                             c->src1[b1 + fnx + 1u]));
                        c->dst1[crow + cx] = e;
                    }
                    if (c->dst2 != NULL) {
                        float k = 0.125f * ((c->src2[b0] + c->src2[b0 + 1u] +
                                             c->src2[b0 + fnx] +
                                             c->src2[b0 + fnx + 1u]) +
                                            (c->src2[b1] + c->src2[b1 + 1u] +
                                             c->src2[b1 + fnx] +
                                             c->src2[b1 + fnx + 1u]));
                        c->dst2[crow + cx] = k;
                    }
                }
            }
        }
    } else {
        // Vertex-centered 27-point full-weighting restriction (odd 2^k+1 grids)
        for (uint32_t cz = zs; cz < ze; cz++) {
            for (uint32_t cy = 0u; cy < cny; cy++) {
                size_t crow = (size_t)cz * cplane + (size_t)cy * cnx;
                for (uint32_t cx = 0u; cx < cnx; cx++) {
                    size_t fidx = (size_t)(cz << 1) * fplane +
                                  (size_t)(cy << 1) * fnx + (size_t)(cx << 1);
                    if (cz == 0u || cz + 1u == cnz || cy == 0u ||
                        cy + 1u == cny || cx == 0u || cx + 1u == cnx) {
                        c->dst0[crow + cx] = 0.0f;
                        if (c->dst1 != NULL) c->dst1[crow + cx] = c->src1[fidx];
                        if (c->dst2 != NULL) c->dst2[crow + cx] = c->src2[fidx];
                        continue;
                    }
                    float rs = 0.0f, es = 0.0f, ks = 0.0f;
                    for (int dz = -1; dz <= 1; dz++) {
                        float wz = dz == 0 ? 0.5f : 0.25f;
                        for (int dy = -1; dy <= 1; dy++) {
                            float wyz = wz * (dy == 0 ? 0.5f : 0.25f);
                            size_t rbase = (size_t)((int)(cz << 1) + dz) * fplane +
                                           (size_t)((int)(cy << 1) + dy) * fnx +
                                           (size_t)(cx << 1);
                            for (int dx = -1; dx <= 1; dx++) {
                                float w = wyz * (dx == 0 ? 0.5f : 0.25f);
                                size_t fi = (size_t)((int)rbase + dx);
                                rs += w * c->src0[fi];
                                if (c->dst1 != NULL) es += w * c->src1[fi];
                                if (c->dst2 != NULL) ks += w * c->src2[fi];
                            }
                        }
                    }
                    c->dst0[crow + cx] = rs;
                    if (c->dst1 != NULL) c->dst1[crow + cx] = es;
                    if (c->dst2 != NULL) c->dst2[crow + cx] = ks;
                }
            }
        }
    }
}

static inline float pb_c_ld_mirror(const float *e, size_t plane, uint32_t nx,
                                   uint32_t ny, uint32_t nz, int x, int y,
                                   int z)
{
    float sgn = 1.0f;
    if (x < 0) { x = 0; sgn = -sgn; }
    else if (x >= (int)nx) { x = (int)nx - 1; sgn = -sgn; }
    if (y < 0) { y = 0; sgn = -sgn; }
    else if (y >= (int)ny) { y = (int)ny - 1; sgn = -sgn; }
    if (z < 0) { z = 0; sgn = -sgn; }
    else if (z >= (int)nz) { z = (int)nz - 1; sgn = -sgn; }
    return sgn * e[(size_t)z * plane + (size_t)y * nx + (size_t)x];
}

static void pb_prolong_worker(void *vctx, uint32_t part)
{
    pb_transfer_ctx *c = (pb_transfer_ctx *)vctx;
    const uint32_t fnx = c->fine.nx, fny = c->fine.ny, fnz = c->fine.nz;
    const uint32_t cnx = c->coarse.nx, cny = c->coarse.ny, cnz = c->coarse.nz;
    const size_t fplane = (size_t)fnx * fny;
    const size_t cplane = (size_t)cnx * cny;
    const uint32_t z_lo = c->fixed_fine_bc ? 1u : 0u;
    const uint32_t z_hi = c->fixed_fine_bc ? (fnz - 1u) : fnz;
    const uint32_t y_lo = c->fixed_fine_bc ? 1u : 0u;
    const uint32_t y_hi = c->fixed_fine_bc ? (fny - 1u) : fny;
    const uint32_t x_lo = c->fixed_fine_bc ? 1u : 0u;
    const uint32_t x_hi = c->fixed_fine_bc ? (fnx - 1u) : fnx;
    const uint32_t z_span = z_hi > z_lo ? (z_hi - z_lo) : 0u;
    const uint32_t zs = z_lo + (uint32_t)(((uint64_t)z_span * part) / c->n_parts);
    const uint32_t ze =
        z_lo + (uint32_t)(((uint64_t)z_span * (part + 1u)) / c->n_parts);

    if (!c->coarse.is_vertex) {
        for (uint32_t fz = zs; fz < ze; fz++) {
            int cz0 = (int)(fz >> 1);
            int cz1 = cz0 + ((fz & 1u) ? 1 : -1);
            for (uint32_t fy = y_lo; fy < y_hi; fy++) {
                int cy0 = (int)(fy >> 1);
                int cy1 = cy0 + ((fy & 1u) ? 1 : -1);
                size_t frow = (size_t)fz * fplane + (size_t)fy * fnx;
                for (uint32_t fx = x_lo; fx < x_hi; fx++) {
                    int cx0 = (int)(fx >> 1);
                    int cx1 = cx0 + ((fx & 1u) ? 1 : -1);
                    float v000 = pb_c_ld_mirror(c->src0, cplane, cnx, cny, cnz, cx0, cy0, cz0);
                    float v100 = pb_c_ld_mirror(c->src0, cplane, cnx, cny, cnz, cx1, cy0, cz0);
                    float v010 = pb_c_ld_mirror(c->src0, cplane, cnx, cny, cnz, cx0, cy1, cz0);
                    float v110 = pb_c_ld_mirror(c->src0, cplane, cnx, cny, cnz, cx1, cy1, cz0);
                    float v001 = pb_c_ld_mirror(c->src0, cplane, cnx, cny, cnz, cx0, cy0, cz1);
                    float v101 = pb_c_ld_mirror(c->src0, cplane, cnx, cny, cnz, cx1, cy0, cz1);
                    float v011 = pb_c_ld_mirror(c->src0, cplane, cnx, cny, cnz, cx0, cy1, cz1);
                    float v111 = pb_c_ld_mirror(c->src0, cplane, cnx, cny, cnz, cx1, cy1, cz1);
                    float c00 = 0.75f * v000 + 0.25f * v100;
                    float c10 = 0.75f * v010 + 0.25f * v110;
                    float c01 = 0.75f * v001 + 0.25f * v101;
                    float c11 = 0.75f * v011 + 0.25f * v111;
                    float corr = 0.75f * (0.75f * c00 + 0.25f * c10) +
                                 0.25f * (0.75f * c01 + 0.25f * c11);
                    if (c->clamp_step) {
                        if (corr > 8.0f) corr = 8.0f;
                        if (corr < -8.0f) corr = -8.0f;
                    }
                    c->dst0[frow + fx] += corr;
                }
            }
        }
    } else {
        for (uint32_t fz = zs; fz < ze; fz++) {
            uint32_t cz0 = fz >> 1;
            uint32_t cz1 = (fz & 1u) ? (cz0 + 1u) : cz0;
            for (uint32_t fy = y_lo; fy < y_hi; fy++) {
                uint32_t cy0 = fy >> 1;
                uint32_t cy1 = (fy & 1u) ? (cy0 + 1u) : cy0;
                size_t frow = (size_t)fz * fplane + (size_t)fy * fnx;
                for (uint32_t fx = x_lo; fx < x_hi; fx++) {
                    uint32_t cx0 = fx >> 1;
                    uint32_t cx1 = (fx & 1u) ? (cx0 + 1u) : cx0;
                    float corr = 0.125f * (
                        c->src0[(size_t)cz0 * cplane + (size_t)cy0 * cnx + cx0] +
                        c->src0[(size_t)cz0 * cplane + (size_t)cy0 * cnx + cx1] +
                        c->src0[(size_t)cz0 * cplane + (size_t)cy1 * cnx + cx0] +
                        c->src0[(size_t)cz0 * cplane + (size_t)cy1 * cnx + cx1] +
                        c->src0[(size_t)cz1 * cplane + (size_t)cy0 * cnx + cx0] +
                        c->src0[(size_t)cz1 * cplane + (size_t)cy0 * cnx + cx1] +
                        c->src0[(size_t)cz1 * cplane + (size_t)cy1 * cnx + cx0] +
                        c->src0[(size_t)cz1 * cplane + (size_t)cy1 * cnx + cx1]);
                    if (c->clamp_step) {
                        if (corr > 8.0f) corr = 8.0f;
                        if (corr < -8.0f) corr = -8.0f;
                    }
                    c->dst0[frow + fx] += corr;
                }
            }
        }
    }
}

bm_status bm_cpu_mol_pb_solve_f32(const float *eps_map, const float *kappa2_map,
                                  const float *rho, const float *phi_init,
                                  float *phi_out, double *rel_resid_out,
                                  const bm_mol_pb_params *params,
                                  bm_mol_info *info)
{
    bm_status st = bm_mol_pb_params_check(params);
    if (st != BM_OK) return st;
    if (eps_map == NULL || kappa2_map == NULL || rho == NULL ||
        phi_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t n_vox = (size_t)params->nx * params->ny * params->nz;
    const size_t bytes = n_vox * sizeof(float);
    mol_ptr_range outs[1] = {{phi_out, bytes}};
    mol_ptr_range ins[4] = {
        {eps_map, bytes},
        {kappa2_map, bytes},
        {rho, bytes},
        {phi_init, phi_init != NULL ? bytes : 0u},
    };
    if (check_cpu_overlaps(outs, 1u, ins, 4u)) return BM_ERR_ARG;

    uint32_t vst = 0u;
    for (size_t i = 0u; i < n_vox; i++) {
        float e = eps_map[i], k = kappa2_map[i], r = rho[i];
        float p0 = phi_init != NULL ? phi_init[i] : 0.0f;
        if (!isfinite(e) || !isfinite(k) || !isfinite(r) || !isfinite(p0)) {
            vst |= MOL_ST_NONFINITE;
        } else if (e <= 0.0f || k < 0.0f) {
            vst |= MOL_ST_RANGE;
        }
        phi_out[i] = p0;
    }
    st = flags_to_status(vst);
    if (st != BM_OK) return st;

    pb_level_desc levels[PB_MAX_LEVELS];
    const uint32_t L =
        pb_build_levels(params->nx, params->ny, params->nz, params->h, levels);
    const uint32_t nu1 = params->nu1 == 0u ? 2u : params->nu1;
    const uint32_t nu2 = params->nu2 == 0u ? 2u : params->nu2;
    const uint32_t c_iters =
        params->coarse_iters == 0u ? 32u : params->coarse_iters;
    const int nonlinear = (params->eq_type == BM_MOL_PB_NONLINEAR);

    // Allocate workspace for all levels:
    // Level 0: r0, keff0 (when nonlinear)
    // Levels 1..L-1: e_l, r_l, rhs_l, eps_l, k2_l
    size_t total_floats = n_vox * (nonlinear ? 2u : 1u);
    for (uint32_t l = 1u; l < L; l++) total_floats += levels[l].n_vox * 5u;
    int slot = -1;
    float *ws = (float *)mol_scratch_alloc(total_floats * sizeof(float), &slot);
    if (ws == NULL) return BM_ERR_MEMORY;

    float *r_lv[PB_MAX_LEVELS];
    float *e_lv[PB_MAX_LEVELS];
    float *rhs_lv[PB_MAX_LEVELS];
    float *eps_lv[PB_MAX_LEVELS];
    float *k2_lv[PB_MAX_LEVELS];
    size_t off = 0u;
    r_lv[0] = ws + off; off += n_vox;
    e_lv[0] = phi_out;
    rhs_lv[0] = NULL;
    eps_lv[0] = NULL;
    k2_lv[0] = nonlinear ? (ws + off) : NULL;
    if (nonlinear) off += n_vox;

    for (uint32_t l = 1u; l < L; l++) {
        size_t nv = levels[l].n_vox;
        e_lv[l] = ws + off;   off += nv;
        r_lv[l] = ws + off;   off += nv;
        rhs_lv[l] = ws + off; off += nv;
        eps_lv[l] = ws + off; off += nv;
        k2_lv[l] = ws + off;  off += nv;
    }

    // Pre-restrict static eps hierarchy once (and k2 once for LPBE)
    for (uint32_t l = 0u; l + 1u < L; l++) {
        pb_transfer_ctx tc;
        memset(&tc, 0, sizeof tc);
        tc.src0 = r_lv[l]; // dummy
        tc.src1 = (l == 0u) ? eps_map : eps_lv[l];
        tc.src2 = (!nonlinear) ? ((l == 0u) ? kappa2_map : k2_lv[l]) : NULL;
        tc.dst0 = rhs_lv[l + 1u];
        tc.dst1 = eps_lv[l + 1u];
        tc.dst2 = (!nonlinear) ? k2_lv[l + 1u] : NULL;
        tc.fine = levels[l];
        tc.coarse = levels[l + 1u];
        memset(r_lv[l], 0, levels[l].n_vox * sizeof(float));
        uint32_t parts = resolve_threads(params->threads, tc.coarse.nz, 2u);
        if (tc.coarse.n_vox < 4096u) parts = 1u;
        tc.n_parts = parts;
        if (parts == 1u) pb_restrict_worker(&tc, 0u);
        else bm_sme_pool_run(pb_restrict_worker, &tc, parts);
    }

    uint32_t iters_used = 0u;
    double rel_res = 0.0;
    uint32_t converged = 0u;

    for (uint32_t vc = 0u; vc < params->n_vcycles; vc++) {
        // 1. Pre-smooth level 0
        pb_run_rbgs(phi_out, eps_map, kappa2_map, rho, levels[0], nonlinear, 1,
                    nu1, params->threads);

        if (L > 1u) {
            // 2. Compute level-0 residual and (for NPBE) linearized Jacobian k_eff^2
            pb_compute_resid(phi_out, eps_map, kappa2_map, rho, r_lv[0],
                             nonlinear ? k2_lv[0] : NULL, levels[0], nonlinear,
                             1, params->threads, NULL, NULL);

            // 3. Restrict down V-cycle
            for (uint32_t l = 0u; l + 1u < L; l++) {
                pb_transfer_ctx tc;
                memset(&tc, 0, sizeof tc);
                tc.src0 = r_lv[l];
                tc.dst0 = rhs_lv[l + 1u];
                if (nonlinear) {
                    tc.src2 = k2_lv[l];
                    tc.dst2 = k2_lv[l + 1u];
                }
                tc.fine = levels[l];
                tc.coarse = levels[l + 1u];
                uint32_t parts =
                    resolve_threads(params->threads, tc.coarse.nz, 2u);
                if (tc.coarse.n_vox < 4096u) parts = 1u;
                tc.n_parts = parts;
                if (parts == 1u) pb_restrict_worker(&tc, 0u);
                else bm_sme_pool_run(pb_restrict_worker, &tc, parts);

                memset(e_lv[l + 1u], 0, levels[l + 1u].n_vox * sizeof(float));
                if (l + 2u < L) {
                    pb_run_rbgs(e_lv[l + 1u], eps_lv[l + 1u], k2_lv[l + 1u],
                                rhs_lv[l + 1u], levels[l + 1u], 0,
                                levels[l + 1u].is_vertex, nu1, params->threads);
                    pb_compute_resid(e_lv[l + 1u], eps_lv[l + 1u],
                                     k2_lv[l + 1u], rhs_lv[l + 1u],
                                     r_lv[l + 1u], NULL, levels[l + 1u], 0,
                                     levels[l + 1u].is_vertex, params->threads,
                                     NULL, NULL);
                }
            }

            // 4. Coarsest-level solve
            pb_run_rbgs(e_lv[L - 1u], eps_lv[L - 1u], k2_lv[L - 1u],
                        rhs_lv[L - 1u], levels[L - 1u], 0,
                        levels[L - 1u].is_vertex, c_iters, 1u);

            // 5. Prolongate & post-smooth up V-cycle
            for (int l = (int)L - 2; l >= 0; l--) {
                pb_transfer_ctx tc;
                memset(&tc, 0, sizeof tc);
                tc.src0 = e_lv[l + 1];
                tc.dst0 = e_lv[l];
                tc.fine = levels[l];
                tc.coarse = levels[l + 1];
                tc.clamp_step = (l == 0 && nonlinear) ? 1 : 0;
                tc.fixed_fine_bc = (l == 0 || levels[l].is_vertex) ? 1 : 0;
                uint32_t z_cnt = tc.fixed_fine_bc ? (tc.fine.nz - 2u) : tc.fine.nz;
                uint32_t parts = resolve_threads(params->threads, z_cnt, 2u);
                if (tc.fine.n_vox < 4096u) parts = 1u;
                tc.n_parts = parts;
                if (parts == 1u) pb_prolong_worker(&tc, 0u);
                else bm_sme_pool_run(pb_prolong_worker, &tc, parts);

                if (l > 0) {
                    pb_run_rbgs(e_lv[l], eps_lv[l], k2_lv[l], rhs_lv[l],
                                levels[l], 0, levels[l].is_vertex, nu2,
                                params->threads);
                } else {
                    pb_run_rbgs(phi_out, eps_map, kappa2_map, rho, levels[0],
                                nonlinear, 1, nu2, params->threads);
                }
            }
        } else {
            pb_run_rbgs(phi_out, eps_map, kappa2_map, rho, levels[0], nonlinear,
                        1, nu2, params->threads);
        }

        iters_used = vc + 1u;
        if (params->tol > 0.0f) {
            double r2 = 0.0, b2 = 0.0;
            pb_compute_resid(phi_out, eps_map, kappa2_map, rho, NULL, NULL,
                             levels[0], nonlinear, 1, params->threads, &r2,
                             &b2);
            double bn = sqrt(b2);
            rel_res = bn > 0.0 ? (sqrt(r2) / bn) : sqrt(r2);
            if (rel_res <= (double)params->tol) {
                converged = 1u;
                break;
            }
        }
    }

    if (params->tol == 0.0f || !converged) {
        double r2 = 0.0, b2 = 0.0;
        pb_compute_resid(phi_out, eps_map, kappa2_map, rho, NULL, NULL,
                         levels[0], nonlinear, 1, params->threads, &r2, &b2);
        double bn = sqrt(b2);
        rel_res = bn > 0.0 ? (sqrt(r2) / bn) : sqrt(r2);
        converged = (params->tol > 0.0f) ? (rel_res <= (double)params->tol) : 1u;
    }

    double ssq = 0.0, peak = 0.0, elec_e = 0.0;
    uint32_t ost = 0u;
    for (size_t i = 0u; i < n_vox; i++) {
        float p = phi_out[i];
        if (!isfinite(p)) ost |= MOL_ST_RANGE;
        double ap = fabs((double)p);
        ssq += ap * ap;
        if (ap > peak) peak = ap;
        elec_e += 0.5 * (double)rho[i] * (double)p;
    }
    mol_scratch_free(ws, slot);

    st = flags_to_status(ost);
    if (st != BM_OK) return st;
    if (rel_resid_out != NULL) *rel_resid_out = rel_res;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)n_vox;
        info->iters_used = iters_used;
        info->converged = converged;
        info->total_value = elec_e * (double)params->h * (double)params->h *
                            (double)params->h;
        info->aux_value = rel_res;
        info->output_rms = sqrt(ssq / (double)n_vox);
        info->output_peak = peak;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 4. 3D FFT Rigid-Body Protein-Protein Docking (Self-Contained Pure CPU FFT)
// ---------------------------------------------------------------------------

// In-place radix-2 Cooley-Tukey 1D complex FFT (n power of 2 in [8, 256]).
// dir = -1 for forward exp(-i*2*pi*k*n/N), +1 for inverse exp(+i*2*pi*k*n/N).
static void mol_fft1d_inplace(float *re, float *im, uint32_t n, int dir,
                              float scale)
{
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t bit = n >> 1;
        while (j & bit) {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if (i < j) {
            float tr = re[i]; re[i] = re[j]; re[j] = tr;
            float ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        uint32_t half = len >> 1;
        double step = (double)dir * (MOL_PI / (double)half);
        for (uint32_t k = 0u; k < half; k++) {
            float wr = (float)cos(step * (double)k);
            float wi = (float)sin(step * (double)k);
            for (uint32_t i = 0u; i < n; i += len) {
                uint32_t u = i + k;
                uint32_t v = u + half;
                float vr = re[v] * wr - im[v] * wi;
                float vi = re[v] * wi + im[v] * wr;
                float ur = re[u], ui = im[u];
                re[u] = ur + vr;
                im[u] = ui + vi;
                re[v] = ur - vr;
                im[v] = ui - vi;
            }
        }
    }
    if (scale != 1.0f) {
        for (uint32_t i = 0u; i < n; i++) {
            re[i] *= scale;
            im[i] *= scale;
        }
    }
}

static void mol_fft3d_inplace(float *grid, uint32_t nx, uint32_t ny,
                              uint32_t nz, int dir, float scale)
{
    float re[BM_MOL_DOCK_MAX_AXIS], im[BM_MOL_DOCK_MAX_AXIS];
    const size_t plane = (size_t)nx * ny;

    // X-axis
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            size_t base = ((size_t)z * plane + (size_t)y * nx) * 2u;
            for (uint32_t x = 0u; x < nx; x++) {
                re[x] = grid[base + x * 2u + 0u];
                im[x] = grid[base + x * 2u + 1u];
            }
            mol_fft1d_inplace(re, im, nx, dir, 1.0f);
            for (uint32_t x = 0u; x < nx; x++) {
                grid[base + x * 2u + 0u] = re[x];
                grid[base + x * 2u + 1u] = im[x];
            }
        }
    }
    // Y-axis
    for (uint32_t z = 0u; z < nz; z++) {
        size_t zbase = (size_t)z * plane;
        for (uint32_t x = 0u; x < nx; x++) {
            for (uint32_t y = 0u; y < ny; y++) {
                size_t idx = (zbase + (size_t)y * nx + x) * 2u;
                re[y] = grid[idx + 0u];
                im[y] = grid[idx + 1u];
            }
            mol_fft1d_inplace(re, im, ny, dir, 1.0f);
            for (uint32_t y = 0u; y < ny; y++) {
                size_t idx = (zbase + (size_t)y * nx + x) * 2u;
                grid[idx + 0u] = re[y];
                grid[idx + 1u] = im[y];
            }
        }
    }
    // Z-axis
    for (uint32_t y = 0u; y < ny; y++) {
        size_t ybase = (size_t)y * nx;
        for (uint32_t x = 0u; x < nx; x++) {
            for (uint32_t z = 0u; z < nz; z++) {
                size_t idx = ((size_t)z * plane + ybase + x) * 2u;
                re[z] = grid[idx + 0u];
                im[z] = grid[idx + 1u];
            }
            mol_fft1d_inplace(re, im, nz, dir, scale);
            for (uint32_t z = 0u; z < nz; z++) {
                size_t idx = ((size_t)z * plane + ybase + x) * 2u;
                grid[idx + 0u] = re[z];
                grid[idx + 1u] = im[z];
            }
        }
    }
}

typedef struct dock_rec_fft_ctx {
    float *grid;
    uint32_t nx, ny, nz;
    uint32_t n_parts;
    int axis; // 0=X, 1=Y, 2=Z
} dock_rec_fft_ctx;

static void dock_rec_fft_worker(void *vctx, uint32_t part)
{
    dock_rec_fft_ctx *c = (dock_rec_fft_ctx *)vctx;
    const uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    const size_t plane = (size_t)nx * ny;
    float re[BM_MOL_DOCK_MAX_AXIS], im[BM_MOL_DOCK_MAX_AXIS];

    if (c->axis == 0) {
        uint32_t zs = (uint32_t)(((uint64_t)nz * part) / c->n_parts);
        uint32_t ze = (uint32_t)(((uint64_t)nz * (part + 1u)) / c->n_parts);
        for (uint32_t z = zs; z < ze; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                size_t base = ((size_t)z * plane + (size_t)y * nx) * 2u;
                for (uint32_t x = 0u; x < nx; x++) {
                    re[x] = c->grid[base + x * 2u + 0u];
                    im[x] = c->grid[base + x * 2u + 1u];
                }
                mol_fft1d_inplace(re, im, nx, -1, 1.0f);
                for (uint32_t x = 0u; x < nx; x++) {
                    c->grid[base + x * 2u + 0u] = re[x];
                    c->grid[base + x * 2u + 1u] = im[x];
                }
            }
        }
    } else if (c->axis == 1) {
        uint32_t zs = (uint32_t)(((uint64_t)nz * part) / c->n_parts);
        uint32_t ze = (uint32_t)(((uint64_t)nz * (part + 1u)) / c->n_parts);
        for (uint32_t z = zs; z < ze; z++) {
            size_t zbase = (size_t)z * plane;
            for (uint32_t x = 0u; x < nx; x++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    size_t idx = (zbase + (size_t)y * nx + x) * 2u;
                    re[y] = c->grid[idx + 0u];
                    im[y] = c->grid[idx + 1u];
                }
                mol_fft1d_inplace(re, im, ny, -1, 1.0f);
                for (uint32_t y = 0u; y < ny; y++) {
                    size_t idx = (zbase + (size_t)y * nx + x) * 2u;
                    c->grid[idx + 0u] = re[y];
                    c->grid[idx + 1u] = im[y];
                }
            }
        }
    } else {
        uint32_t ys = (uint32_t)(((uint64_t)ny * part) / c->n_parts);
        uint32_t ye = (uint32_t)(((uint64_t)ny * (part + 1u)) / c->n_parts);
        for (uint32_t y = ys; y < ye; y++) {
            size_t ybase = (size_t)y * nx;
            for (uint32_t x = 0u; x < nx; x++) {
                for (uint32_t z = 0u; z < nz; z++) {
                    size_t idx = ((size_t)z * plane + ybase + x) * 2u;
                    re[z] = c->grid[idx + 0u];
                    im[z] = c->grid[idx + 1u];
                }
                mol_fft1d_inplace(re, im, nz, -1, 1.0f);
                for (uint32_t z = 0u; z < nz; z++) {
                    size_t idx = ((size_t)z * plane + ybase + x) * 2u;
                    c->grid[idx + 0u] = re[z];
                    c->grid[idx + 1u] = im[z];
                }
            }
        }
    }
}

static inline int dock_pose_better(float s_a, uint32_t idx_a, float s_b,
                                   uint32_t idx_b)
{
    if (s_a != s_b) return s_a > s_b;
    return idx_a < idx_b;
}

typedef struct dock_orient_ctx {
    const float *rec_hat;
    const float *lig_pos;
    const float *lig_vals;
    const float *rotations;
    bm_mol_dock_pose *top_poses;
    float *corr_out;
    bm_mol_fft_dock_params p;
    uint32_t n_parts;
    double part_max_score[BM_MOL_MAX_THREADS];
    double part_ssq[BM_MOL_MAX_THREADS];
    uint32_t part_status[BM_MOL_MAX_THREADS];
} dock_orient_ctx;

static void dock_orient_worker(void *vctx, uint32_t part)
{
    dock_orient_ctx *c = (dock_orient_ctx *)vctx;
    const uint32_t nx = c->p.nx, ny = c->p.ny, nz = c->p.nz;
    const size_t n_vox = (size_t)nx * ny * nz;
    const uint32_t mx = nx - 1u, my = ny - 1u, mz = nz - 1u;
    const uint32_t K = c->p.top_k;
    const float inv_n = 1.0f / (float)n_vox;

    uint32_t b0 = (uint32_t)(((uint64_t)c->p.n_orientations * part) / c->n_parts);
    uint32_t b1 =
        (uint32_t)(((uint64_t)c->p.n_orientations * (part + 1u)) / c->n_parts);
    if (b0 >= b1) return;

    int slot = -1;
    float *buf = (float *)mol_scratch_alloc(n_vox * 2u * sizeof(float), &slot);
    if (buf == NULL) {
        c->part_status[part] = 0x80000000u;
        return;
    }

    double best_all = -DBL_MAX, ssq = 0.0;
    uint32_t st = 0u;
    float top_s[BM_MOL_DOCK_MAX_TOPK];
    uint32_t top_i[BM_MOL_DOCK_MAX_TOPK];

    for (uint32_t b = b0; b < b1; b++) {
        memset(buf, 0, n_vox * 2u * sizeof(float));
        const float *R = &c->rotations[b * 9u];
        for (uint32_t a = 0u; a < c->p.n_lig_atoms; a++) {
            float x = c->lig_pos[a * 4u + 0u];
            float y = c->lig_pos[a * 4u + 1u];
            float z = c->lig_pos[a * 4u + 2u];
            float vr = c->lig_vals[a * 2u + 0u];
            float vi = c->lig_vals[a * 2u + 1u];
            float rx = R[0] * x + R[1] * y + R[2] * z;
            float ry = R[3] * x + R[4] * y + R[5] * z;
            float rz = R[6] * x + R[7] * y + R[8] * z;
            float gx = (rx + c->p.origin_x) / c->p.h;
            float gy = (ry + c->p.origin_y) / c->p.h;
            float gz = (rz + c->p.origin_z) / c->p.h;
            if (!isfinite(gx) || !isfinite(gy) || !isfinite(gz)) {
                st |= MOL_ST_RANGE;
                continue;
            }
            float fx0 = floorf(gx), fy0 = floorf(gy), fz0 = floorf(gz);
            float fx = gx - fx0, fy = gy - fy0, fz = gz - fz0;
            uint32_t x0 = dock_wrap_index_u32(fx0, nx);
            uint32_t y0 = dock_wrap_index_u32(fy0, ny);
            uint32_t z0 = dock_wrap_index_u32(fz0, nz);
            uint32_t x1 = (x0 + 1u) & mx;
            uint32_t y1 = (y0 + 1u) & my;
            uint32_t z1 = (z0 + 1u) & mz;
            const uint32_t xs[2] = {x0, x1};
            const uint32_t ys[2] = {y0, y1};
            const uint32_t zs[2] = {z0, z1};
            const float wxs[2] = {1.0f - fx, fx};
            const float wys[2] = {1.0f - fy, fy};
            const float wzs[2] = {1.0f - fz, fz};
            for (int dz = 0; dz < 2; dz++) {
                for (int dy = 0; dy < 2; dy++) {
                    float wyz = wzs[dz] * wys[dy];
                    size_t row = ((size_t)zs[dz] * ny + (size_t)ys[dy]) * nx;
                    for (int dx = 0; dx < 2; dx++) {
                        float w = wyz * wxs[dx];
                        if (w == 0.0f) continue;
                        size_t idx = (row + xs[dx]) * 2u;
                        buf[idx + 0u] += vr * w;
                        buf[idx + 1u] += vi * w;
                    }
                }
            }
        }

        // Forward 3D FFT of ligand grid
        mol_fft3d_inplace(buf, nx, ny, nz, -1, 1.0f);

        // Pointwise receptor-conjugate spectral multiply: conj(R_hat) * L_hat
        for (size_t i = 0u; i < n_vox; i++) {
            float rr = c->rec_hat[i * 2u + 0u];
            float ri = c->rec_hat[i * 2u + 1u];
            float lr = buf[i * 2u + 0u];
            float li = buf[i * 2u + 1u];
            buf[i * 2u + 0u] = rr * lr + ri * li;
            buf[i * 2u + 1u] = rr * li - ri * lr;
        }

        // Inverse 3D FFT scaled by 1 / (nx*ny*nz)
        mol_fft3d_inplace(buf, nx, ny, nz, +1, inv_n);

        // Extract deterministic Top-K (higher score first; lower index breaks ties)
        for (uint32_t k = 0u; k < K; k++) {
            top_s[k] = -FLT_MAX;
            top_i[k] = UINT32_MAX;
        }
        float *cout =
            c->corr_out != NULL ? (c->corr_out + (size_t)b * n_vox) : NULL;
        for (uint32_t idx = 0u; idx < (uint32_t)n_vox; idx++) {
            float sc = buf[(size_t)idx * 2u];
            if (!isfinite(sc)) {
                st |= MOL_ST_RANGE;
                sc = 0.0f;
            }
            if (cout != NULL) cout[idx] = sc;
            if (dock_pose_better(sc, idx, top_s[K - 1u], top_i[K - 1u])) {
                uint32_t pos = K - 1u;
                while (pos > 0u &&
                       dock_pose_better(sc, idx, top_s[pos - 1u],
                                        top_i[pos - 1u])) {
                    top_s[pos] = top_s[pos - 1u];
                    top_i[pos] = top_i[pos - 1u];
                    pos--;
                }
                top_s[pos] = sc;
                top_i[pos] = idx;
            }
        }

        bm_mol_dock_pose *dst = &c->top_poses[(size_t)b * K];
        const uint32_t plane_u = nx * ny;
        for (uint32_t k = 0u; k < K; k++) {
            uint32_t idx = top_i[k];
            uint32_t tz = idx / plane_u;
            uint32_t rem = idx - tz * plane_u;
            uint32_t ty = rem / nx;
            uint32_t tx = rem - ty * nx;
            dst[k].tx = tx;
            dst[k].ty = ty;
            dst[k].tz = tz;
            dst[k].score = top_s[k];
            ssq += (double)top_s[k] * (double)top_s[k];
            if ((double)top_s[k] > best_all) best_all = (double)top_s[k];
        }
    }

    mol_scratch_free(buf, slot);
    c->part_max_score[part] = best_all;
    c->part_ssq[part] = ssq;
    c->part_status[part] = st;
}

bm_status bm_cpu_mol_fft_dock_f32(const float *rec_grid, const float *lig_pos,
                                  const float *lig_vals, const float *rotations,
                                  bm_mol_dock_pose *top_poses_out,
                                  float *corr_out,
                                  const bm_mol_fft_dock_params *params,
                                  bm_mol_info *info)
{
    bm_status st = bm_mol_fft_dock_params_check(params);
    if (st != BM_OK) return st;
    if (rec_grid == NULL || lig_pos == NULL || lig_vals == NULL ||
        rotations == NULL || top_poses_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t n_vox = (size_t)params->nx * params->ny * params->nz;
    const size_t B = params->n_orientations;
    const size_t corr_b = corr_out != NULL ? (B * n_vox * sizeof(float)) : 0u;
    if (corr_out != NULL &&
        (B * n_vox * 4ull > (uint64_t)UINT32_MAX || corr_b > MOL_MAX_RAM_BYTES)) {
        return BM_ERR_RANGE;
    }

    mol_ptr_range outs[2] = {
        {top_poses_out, B * params->top_k * sizeof(bm_mol_dock_pose)},
        {corr_out, corr_b},
    };
    mol_ptr_range ins[4] = {
        {rec_grid, n_vox * 2u * sizeof(float)},
        {lig_pos, (size_t)params->n_lig_atoms * 4u * sizeof(float)},
        {lig_vals, (size_t)params->n_lig_atoms * 2u * sizeof(float)},
        {rotations, B * 9u * sizeof(float)},
    };
    if (check_cpu_overlaps(outs, 2u, ins, 4u)) return BM_ERR_ARG;

    uint32_t vst = 0u;
    for (size_t i = 0u; i < n_vox * 2u; i++) {
        if (!isfinite(rec_grid[i])) {
            vst |= MOL_ST_NONFINITE;
            break;
        }
    }
    for (uint32_t a = 0u; a < params->n_lig_atoms; a++) {
        if (!isfinite(lig_pos[a * 4u + 0u]) ||
            !isfinite(lig_pos[a * 4u + 1u]) ||
            !isfinite(lig_pos[a * 4u + 2u]) ||
            !isfinite(lig_vals[a * 2u + 0u]) ||
            !isfinite(lig_vals[a * 2u + 1u])) {
            vst |= MOL_ST_NONFINITE;
            break;
        }
    }
    for (size_t i = 0u; i < B * 9u; i++) {
        if (!isfinite(rotations[i])) {
            vst |= MOL_ST_NONFINITE;
            break;
        }
    }
    st = flags_to_status(vst);
    if (st != BM_OK) return st;

    int rslot = -1;
    float *rec_hat =
        (float *)mol_scratch_alloc(n_vox * 2u * sizeof(float), &rslot);
    if (rec_hat == NULL) return BM_ERR_MEMORY;
    memcpy(rec_hat, rec_grid, n_vox * 2u * sizeof(float));

    // Parallel 3D Forward FFT of stationary receptor grid once
    uint32_t rparts = resolve_threads(params->threads, params->nz, 2u);
    dock_rec_fft_ctx rctx;
    rctx.grid = rec_hat;
    rctx.nx = params->nx;
    rctx.ny = params->ny;
    rctx.nz = params->nz;
    rctx.n_parts = rparts;
    for (int ax = 0; ax < 3; ax++) {
        rctx.axis = ax;
        if (rparts == 1u) dock_rec_fft_worker(&rctx, 0u);
        else bm_sme_pool_run(dock_rec_fft_worker, &rctx, rparts);
    }

    uint32_t bparts = resolve_threads(params->threads, params->n_orientations, 1u);
    dock_orient_ctx octx;
    memset(&octx, 0, sizeof octx);
    octx.rec_hat = rec_hat;
    octx.lig_pos = lig_pos;
    octx.lig_vals = lig_vals;
    octx.rotations = rotations;
    octx.top_poses = top_poses_out;
    octx.corr_out = corr_out;
    octx.p = *params;
    octx.n_parts = bparts;
    for (uint32_t p = 0u; p < bparts; p++) octx.part_max_score[p] = -DBL_MAX;

    if (bparts == 1u) dock_orient_worker(&octx, 0u);
    else bm_sme_pool_run(dock_orient_worker, &octx, bparts);

    mol_scratch_free(rec_hat, rslot);

    double best_score = -DBL_MAX, ssq = 0.0;
    uint32_t ost = 0u;
    for (uint32_t p = 0u; p < bparts; p++) {
        if ((octx.part_status[p] & 0x80000000u) != 0u) return BM_ERR_MEMORY;
        ost |= octx.part_status[p];
        if (octx.part_max_score[p] > best_score) {
            best_score = octx.part_max_score[p];
        }
        ssq += octx.part_ssq[p];
    }
    st = flags_to_status(ost);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_orientations;
        info->total_value = best_score;
        info->output_rms =
            sqrt(ssq / (double)((size_t)B * (size_t)params->top_k));
        info->output_peak = fabs(best_score);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 5. Batched Horn Quaternion Kabsch SO(3) Superposition & RMSD (CPU NEON)
// ---------------------------------------------------------------------------

// Exact 4x4 symmetric Jacobi eigensolver returning the normalized eigenvector
// corresponding to the maximum eigenvalue of symmetric matrix K (double).
static double horn_max_eigenvec_4x4(const double K_in[4][4], double q_out[4])
{
    double A[4][4], V[4][4];
    double k_max = 0.0;
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) {
            A[r][c] = K_in[r][c];
            V[r][c] = (r == c) ? 1.0 : 0.0;
            double v = fabs(K_in[r][c]);
            if (v > k_max) k_max = v;
        }
    }
    if (k_max == 0.0 || !isfinite(k_max)) {
        q_out[0] = 1.0; q_out[1] = 0.0; q_out[2] = 0.0; q_out[3] = 0.0;
        return 0.0;
    }
    for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 4; c++) A[r][c] /= k_max;
    }

    for (int sweep = 0; sweep < 20; sweep++) {
        double off = 0.0;
        for (int p = 0; p < 3; p++) {
            for (int q = p + 1; q < 4; q++) off += fabs(A[p][q]);
        }
        if (off < 1e-14) break;
        for (int p = 0; p < 3; p++) {
            for (int q = p + 1; q < 4; q++) {
                double apq = A[p][q];
                if (fabs(apq) < 1e-15) continue;
                double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (tau >= 0.0)
                               ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                               : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double cs = 1.0 / sqrt(1.0 + t * t);
                double sn = t * cs;
                double app = A[p][p] - t * apq;
                double aqq = A[q][q] + t * apq;
                A[p][p] = app;
                A[q][q] = aqq;
                A[p][q] = 0.0;
                A[q][p] = 0.0;
                for (int r = 0; r < 4; r++) {
                    if (r == p || r == q) continue;
                    double arp = A[r][p], arq = A[r][q];
                    A[r][p] = cs * arp - sn * arq;
                    A[p][r] = A[r][p];
                    A[r][q] = sn * arp + cs * arq;
                    A[q][r] = A[r][q];
                }
                for (int r = 0; r < 4; r++) {
                    double vrp = V[r][p], vrq = V[r][q];
                    V[r][p] = cs * vrp - sn * vrq;
                    V[r][q] = sn * vrp + cs * vrq;
                }
            }
        }
    }

    int best = 0;
    for (int i = 1; i < 4; i++) {
        if (A[i][i] > A[best][best]) best = i;
    }
    double nrm = sqrt(V[0][best] * V[0][best] + V[1][best] * V[1][best] +
                      V[2][best] * V[2][best] + V[3][best] * V[3][best]);
    if (nrm == 0.0) {
        q_out[0] = 1.0; q_out[1] = 0.0; q_out[2] = 0.0; q_out[3] = 0.0;
    } else {
        for (int i = 0; i < 4; i++) q_out[i] = V[i][best] / nrm;
    }
    return A[best][best] * k_max;
}

static inline void quat_to_rot3(const double q[4], double R[9])
{
    double w = q[0], x = q[1], y = q[2], z = q[3];
    R[0] = w * w + x * x - y * y - z * z;
    R[1] = 2.0 * (x * y - w * z);
    R[2] = 2.0 * (x * z + w * y);
    R[3] = 2.0 * (x * y + w * z);
    R[4] = w * w - x * x + y * y - z * z;
    R[5] = 2.0 * (y * z - w * x);
    R[6] = 2.0 * (x * z - w * y);
    R[7] = 2.0 * (y * z + w * x);
    R[8] = w * w - x * x - y * y + z * z;
}

typedef struct kabsch_worker_ctx {
    const float *mobile;
    const float *ref;
    const float *ref_centered; // [N, 4] scaled by 1/s_y
    const float *weights;
    float *rot_out;
    float *trans_out;
    float *rmsd_out;
    float *aligned_out;
    double ref_mean[3]; // unscaled ref centroid
    double s_y;
    double eq_scaled; // (1/W) sum w_i |q_i|^2
    double w_sum;
    uint32_t n_atoms;
    uint32_t b0, b1, n_parts;
    double part_sum_rmsd[BM_MOL_MAX_THREADS];
    double part_ssq[BM_MOL_MAX_THREADS];
    double part_peak[BM_MOL_MAX_THREADS];
    uint32_t part_status[BM_MOL_MAX_THREADS];
} kabsch_worker_ctx;

static void kabsch_worker(void *vctx, uint32_t part)
{
    kabsch_worker_ctx *c = (kabsch_worker_ctx *)vctx;
    const uint32_t span = c->b1 - c->b0;
    const uint32_t f0 = c->b0 + (uint32_t)(((uint64_t)span * part) / c->n_parts);
    const uint32_t f1 =
        c->b0 + (uint32_t)(((uint64_t)span * (part + 1u)) / c->n_parts);
    const uint32_t N = c->n_atoms;
    const double inv_W = 1.0 / c->w_sum;
    const float *rc = c->ref_centered;
    const float *w = c->weights;
    const double sy = c->s_y;

    double sum_r = 0.0, ssq = 0.0, peak = 0.0;
    uint32_t st = 0u;

    for (uint32_t b = f0; b < f1; b++) {
        const float *mob = c->mobile + (size_t)b * N * 4u;

        // First scan: find scale s_x and check finiteness; simultaneously do
        // shifted fast single-pass covariance if coordinates stay in normal range.
        float x0 = mob[0], y0 = mob[1], z0 = mob[2];
        if (!isfinite(x0) || !isfinite(y0) || !isfinite(z0)) {
            st |= MOL_ST_NONFINITE;
            continue;
        }
        float max_abs = fmaxf(fabsf(x0), fmaxf(fabsf(y0), fabsf(z0)));
        double mx = 0.0, my = 0.0, mz = 0.0;
        double ep = 0.0;
        double S[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        int need_scaled = 0;

        if (max_abs > 1e14f || (max_abs > 0.0f && max_abs < 1e-14f) ||
            sy > 1e14 || (sy > 0.0 && sy < 1e-14)) {
            need_scaled = 1;
        }

        if (!need_scaled) {
            float32x4_t v_max = vdupq_n_f32(max_abs);
            const float32x4_t v_lim = vdupq_n_f32(1e14f);
            float32x4_t v_x0 = vdupq_n_f32(x0);
            float32x4_t v_y0 = vdupq_n_f32(y0);
            float32x4_t v_z0 = vdupq_n_f32(z0);
            float32x4_t v_mx = vdupq_n_f32(0.0f), v_my = vdupq_n_f32(0.0f),
                        v_mz = vdupq_n_f32(0.0f), v_ep = vdupq_n_f32(0.0f);
            float32x4_t vs0 = vdupq_n_f32(0.0f), vs1 = vdupq_n_f32(0.0f),
                        vs2 = vdupq_n_f32(0.0f), vs3 = vdupq_n_f32(0.0f),
                        vs4 = vdupq_n_f32(0.0f), vs5 = vdupq_n_f32(0.0f),
                        vs6 = vdupq_n_f32(0.0f), vs7 = vdupq_n_f32(0.0f),
                        vs8 = vdupq_n_f32(0.0f);

            uint32_t i = 0u;
            for (; i + 4u <= N; i += 4u) {
                float32x4x4_t m4 = vld4q_f32(&mob[i * 4u]);
                float32x4x4_t r4 = vld4q_f32(&rc[i * 4u]);
                float32x4_t ax = vabsq_f32(m4.val[0]);
                float32x4_t ay = vabsq_f32(m4.val[1]);
                float32x4_t az = vabsq_f32(m4.val[2]);
                uint32x4_t ok = vandq_u32(
                    vcltq_f32(ax, v_lim),
                    vandq_u32(vcltq_f32(ay, v_lim), vcltq_f32(az, v_lim)));
                if (vminvq_u32(ok) == 0u) {
                    need_scaled = 1;
                    break;
                }
                v_max = vmaxq_f32(v_max, vmaxq_f32(ax, vmaxq_f32(ay, az)));
                float32x4_t dx = vsubq_f32(m4.val[0], v_x0);
                float32x4_t dy = vsubq_f32(m4.val[1], v_y0);
                float32x4_t dz = vsubq_f32(m4.val[2], v_z0);
                float32x4_t wi = w != NULL ? vld1q_f32(&w[i]) : vdupq_n_f32(1.0f);
                float32x4_t wdx = vmulq_f32(wi, dx);
                float32x4_t wdy = vmulq_f32(wi, dy);
                float32x4_t wdz = vmulq_f32(wi, dz);
                v_mx = vaddq_f32(v_mx, wdx);
                v_my = vaddq_f32(v_my, wdy);
                v_mz = vaddq_f32(v_mz, wdz);
                v_ep = vfmaq_f32(vfmaq_f32(vfmaq_f32(v_ep, wdx, dx), wdy, dy),
                                 wdz, dz);
                vs0 = vfmaq_f32(vs0, wdx, r4.val[0]);
                vs1 = vfmaq_f32(vs1, wdx, r4.val[1]);
                vs2 = vfmaq_f32(vs2, wdx, r4.val[2]);
                vs3 = vfmaq_f32(vs3, wdy, r4.val[0]);
                vs4 = vfmaq_f32(vs4, wdy, r4.val[1]);
                vs5 = vfmaq_f32(vs5, wdy, r4.val[2]);
                vs6 = vfmaq_f32(vs6, wdz, r4.val[0]);
                vs7 = vfmaq_f32(vs7, wdz, r4.val[1]);
                vs8 = vfmaq_f32(vs8, wdz, r4.val[2]);
            }
            if (!need_scaled) {
                max_abs = vmaxvq_f32(v_max);
                mx = (double)vaddvq_f32(v_mx);
                my = (double)vaddvq_f32(v_my);
                mz = (double)vaddvq_f32(v_mz);
                ep = (double)vaddvq_f32(v_ep);
                S[0] = (double)vaddvq_f32(vs0);
                S[1] = (double)vaddvq_f32(vs1);
                S[2] = (double)vaddvq_f32(vs2);
                S[3] = (double)vaddvq_f32(vs3);
                S[4] = (double)vaddvq_f32(vs4);
                S[5] = (double)vaddvq_f32(vs5);
                S[6] = (double)vaddvq_f32(vs6);
                S[7] = (double)vaddvq_f32(vs7);
                S[8] = (double)vaddvq_f32(vs8);
                for (; i < N; i++) {
                    float xi = mob[i * 4u + 0u];
                    float yi = mob[i * 4u + 1u];
                    float zi = mob[i * 4u + 2u];
                    if (!isfinite(xi) || !isfinite(yi) || !isfinite(zi)) {
                        st |= MOL_ST_NONFINITE;
                        need_scaled = 2;
                        break;
                    }
                    float am = fmaxf(fabsf(xi), fmaxf(fabsf(yi), fabsf(zi)));
                    if (am > max_abs) max_abs = am;
                    if (am > 1e14f) {
                        need_scaled = 1;
                        break;
                    }
                    double dx = (double)xi - (double)x0;
                    double dy = (double)yi - (double)y0;
                    double dz = (double)zi - (double)z0;
                    double wi = w != NULL ? (double)w[i] : 1.0;
                    mx += wi * dx; my += wi * dy; mz += wi * dz;
                    ep += wi * (dx * dx + dy * dy + dz * dz);
                    double qx = (double)rc[i * 4u + 0u];
                    double qy = (double)rc[i * 4u + 1u];
                    double qz = (double)rc[i * 4u + 2u];
                    S[0] += wi * dx * qx; S[1] += wi * dx * qy; S[2] += wi * dx * qz;
                    S[3] += wi * dy * qx; S[4] += wi * dy * qy; S[5] += wi * dy * qz;
                    S[6] += wi * dz * qx; S[7] += wi * dz * qy; S[8] += wi * dz * qz;
                }
                if (need_scaled == 0 && max_abs > 0.0f && max_abs < 1e-14f) {
                    need_scaled = 1;
                }
            }
            if (need_scaled == 2) continue;
        }

        double bar_x[3] = {0.0, 0.0, 0.0};
        double sx = 1.0;
        double ep_norm = 0.0;

        if (!need_scaled) {
            double mdx = mx * inv_W, mdy = my * inv_W, mdz = mz * inv_W;
            bar_x[0] = (double)x0 + mdx;
            bar_x[1] = (double)y0 + mdy;
            bar_x[2] = (double)z0 + mdz;
            ep_norm = ep * inv_W - (mdx * mdx + mdy * mdy + mdz * mdz);
            if (ep_norm < 0.0) ep_norm = 0.0;
            // S currently holds sum w_i (x_i - x0) (q_i_scaled)^T; scale by sy * inv_W
            for (int k = 0; k < 9; k++) S[k] = S[k] * inv_W * sy;
        } else {
            // Overflow/underflow-proof double-scaled exact path (handles 1e-35f..1e35f)
            double sm = 0.0;
            int bad = 0;
            for (uint32_t i = 0u; i < N; i++) {
                float xi = mob[i * 4u + 0u];
                float yi = mob[i * 4u + 1u];
                float zi = mob[i * 4u + 2u];
                if (!isfinite(xi) || !isfinite(yi) || !isfinite(zi)) {
                    st |= MOL_ST_NONFINITE;
                    bad = 1;
                    break;
                }
                double am = fmax(fabs((double)xi),
                                 fmax(fabs((double)yi), fabs((double)zi)));
                if (am > sm) sm = am;
            }
            if (bad) continue;
            sx = sm > 0.0 ? sm : 1.0;
            double btx = 0.0, bty = 0.0, btz = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                double wi = w != NULL ? (double)w[i] : 1.0;
                btx += wi * ((double)mob[i * 4u + 0u] / sx);
                bty += wi * ((double)mob[i * 4u + 1u] / sx);
                btz += wi * ((double)mob[i * 4u + 2u] / sx);
            }
            btx *= inv_W; bty *= inv_W; btz *= inv_W;
            bar_x[0] = btx * sx; bar_x[1] = bty * sx; bar_x[2] = btz * sx;
            memset(S, 0, sizeof S);
            for (uint32_t i = 0u; i < N; i++) {
                double wi = w != NULL ? (double)w[i] : 1.0;
                double px = ((double)mob[i * 4u + 0u] / sx) - btx;
                double py = ((double)mob[i * 4u + 1u] / sx) - bty;
                double pz = ((double)mob[i * 4u + 2u] / sx) - btz;
                double qx = (double)rc[i * 4u + 0u];
                double qy = (double)rc[i * 4u + 1u];
                double qz = (double)rc[i * 4u + 2u];
                S[0] += wi * px * qx; S[1] += wi * px * qy; S[2] += wi * px * qz;
                S[3] += wi * py * qx; S[4] += wi * py * qy; S[5] += wi * py * qz;
                S[6] += wi * pz * qx; S[7] += wi * pz * qy; S[8] += wi * pz * qz;
            }
            for (int k = 0; k < 9; k++) S[k] *= inv_W;
        }

        // Build Horn's 4x4 symmetric Davenport matrix K
        double K[4][4];
        K[0][0] = S[0] + S[4] + S[8];
        K[1][1] = S[0] - S[4] - S[8];
        K[2][2] = -S[0] + S[4] - S[8];
        K[3][3] = -S[0] - S[4] + S[8];
        K[0][1] = K[1][0] = S[5] - S[7];
        K[0][2] = K[2][0] = S[6] - S[2];
        K[0][3] = K[3][0] = S[1] - S[3];
        K[1][2] = K[2][1] = S[1] + S[3];
        K[1][3] = K[3][1] = S[2] + S[6];
        K[2][3] = K[3][2] = S[5] + S[7];

        double quat[4], R[9];
        double lam_max = horn_max_eigenvec_4x4(K, quat);
        quat_to_rot3(quat, R);

        double t[3];
        t[0] = c->ref_mean[0] -
               (R[0] * bar_x[0] + R[1] * bar_x[1] + R[2] * bar_x[2]);
        t[1] = c->ref_mean[1] -
               (R[3] * bar_x[0] + R[4] * bar_x[1] + R[5] * bar_x[2]);
        t[2] = c->ref_mean[2] -
               (R[6] * bar_x[0] + R[7] * bar_x[1] + R[8] * bar_x[2]);

        double rmsd = 0.0;
        double eq_unscaled = c->eq_scaled * sy * sy;
        double fast_msd = ep_norm + eq_unscaled - 2.0 * lam_max;
        int need_direct = need_scaled || (c->aligned_out != NULL) ||
                          (fast_msd <= 1e-4 * (ep_norm + eq_unscaled));

        if (!need_direct) {
            rmsd = fast_msd > 0.0 ? sqrt(fast_msd) : 0.0;
        } else {
            double sc_r = sx > sy ? sx : sy;
            if (sc_r == 0.0) sc_r = 1.0;
            double msd_s = 0.0;
            float *aout = c->aligned_out != NULL
                              ? (c->aligned_out + (size_t)b * N * 4u)
                              : NULL;
            for (uint32_t i = 0u; i < N; i++) {
                double wi = w != NULL ? (double)w[i] : 1.0;
                double px = ((double)mob[i * 4u + 0u] - bar_x[0]) / sc_r;
                double py = ((double)mob[i * 4u + 1u] - bar_x[1]) / sc_r;
                double pz = ((double)mob[i * 4u + 2u] - bar_x[2]) / sc_r;
                double qx = ((double)c->ref[i * 4u + 0u] - c->ref_mean[0]) / sc_r;
                double qy = ((double)c->ref[i * 4u + 1u] - c->ref_mean[1]) / sc_r;
                double qz = ((double)c->ref[i * 4u + 2u] - c->ref_mean[2]) / sc_r;
                double rx = R[0] * px + R[1] * py + R[2] * pz;
                double ry = R[3] * px + R[4] * py + R[5] * pz;
                double rz = R[6] * px + R[7] * py + R[8] * pz;
                double dx = rx - qx, dy = ry - qy, dz = rz - qz;
                msd_s += wi * (dx * dx + dy * dy + dz * dz);
                if (aout != NULL) {
                    double ax = R[0] * (double)mob[i * 4u + 0u] +
                                R[1] * (double)mob[i * 4u + 1u] +
                                R[2] * (double)mob[i * 4u + 2u] + t[0];
                    double ay = R[3] * (double)mob[i * 4u + 0u] +
                                R[4] * (double)mob[i * 4u + 1u] +
                                R[5] * (double)mob[i * 4u + 2u] + t[1];
                    double az = R[6] * (double)mob[i * 4u + 0u] +
                                R[7] * (double)mob[i * 4u + 1u] +
                                R[8] * (double)mob[i * 4u + 2u] + t[2];
                    if (!isfinite((float)ax) || !isfinite((float)ay) ||
                        !isfinite((float)az)) {
                        st |= MOL_ST_RANGE;
                    }
                    aout[i * 4u + 0u] = (float)ax;
                    aout[i * 4u + 1u] = (float)ay;
                    aout[i * 4u + 2u] = (float)az;
                    aout[i * 4u + 3u] = 0.0f;
                }
            }
            rmsd = sc_r * sqrt(msd_s * inv_W);
        }

        float *ro = &c->rot_out[(size_t)b * 9u];
        for (int k = 0; k < 9; k++) ro[k] = (float)R[k];
        float *to = &c->trans_out[(size_t)b * 4u];
        to[0] = (float)t[0]; to[1] = (float)t[1]; to[2] = (float)t[2]; to[3] = 0.0f;
        float rf = (float)rmsd;
        if (!isfinite(rf) || !isfinite(to[0]) || !isfinite(to[1]) ||
            !isfinite(to[2])) {
            st |= MOL_ST_RANGE;
        }
        c->rmsd_out[b] = rf;
        sum_r += rmsd;
        ssq += rmsd * rmsd;
        if (rmsd > peak) peak = rmsd;
    }

    c->part_sum_rmsd[part] = sum_r;
    c->part_ssq[part] = ssq;
    c->part_peak[part] = peak;
    c->part_status[part] = st;
}

MOL_HIDDEN bm_status bm_mol_cpu_kabsch_range(
    const float *mobile, const float *ref, const float *weights, float *rot_out,
    float *trans_out, float *rmsd_out, float *aligned_out,
    const bm_mol_kabsch_params *params, uint32_t b0, uint32_t b1,
    double *sum_rmsd_out, double *ssq_out, double *peak_out)
{
    const uint32_t N = params->n_atoms;
    uint32_t vst = 0u;
    double w_max = 0.0;
    double s_y = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        float rx = ref[i * 4u + 0u];
        float ry = ref[i * 4u + 1u];
        float rz = ref[i * 4u + 2u];
        float wi = weights != NULL ? weights[i] : 1.0f;
        if (!isfinite(rx) || !isfinite(ry) || !isfinite(rz) || !isfinite(wi)) {
            vst |= MOL_ST_NONFINITE;
        } else if (wi < 0.0f) {
            vst |= MOL_ST_RANGE;
        } else {
            if ((double)wi > w_max) w_max = (double)wi;
            double am = fmax(fabs((double)rx),
                             fmax(fabs((double)ry), fabs((double)rz)));
            if (am > s_y) s_y = am;
        }
    }
    if (vst == 0u && !(w_max > 0.0)) vst |= MOL_ST_RANGE;
    // Enforce cross-input NONFINITE > RANGE when ref/weights hit RANGE
    if (vst == MOL_ST_RANGE) {
        for (uint32_t b = b0; b < b1 && (vst & MOL_ST_NONFINITE) == 0u; b++) {
            const float *mob = mobile + (size_t)b * N * 4u;
            for (uint32_t i = 0u; i < N; i++) {
                if (!isfinite(mob[i * 4u + 0u]) ||
                    !isfinite(mob[i * 4u + 1u]) ||
                    !isfinite(mob[i * 4u + 2u])) {
                    vst |= MOL_ST_NONFINITE;
                    break;
                }
            }
        }
    }
    bm_status st = flags_to_status(vst);
    if (st != BM_OK) return st;

    const size_t rc_bytes = align_up_64((size_t)N * 4u * sizeof(float));
    const size_t wn_bytes =
        weights != NULL ? align_up_64((size_t)N * sizeof(float)) : 0u;
    int slot = -1;
    uint8_t *buf = (uint8_t *)mol_scratch_alloc(rc_bytes + wn_bytes, &slot);
    if (buf == NULL) return BM_ERR_MEMORY;
    float *rc = (float *)buf;
    float *w_norm = weights != NULL ? (float *)(buf + rc_bytes) : NULL;

    double w_sum = 0.0;
    if (w_norm != NULL) {
        for (uint32_t i = 0u; i < N; i++) {
            float wn = (float)((double)weights[i] / w_max);
            w_norm[i] = wn;
            w_sum += (double)wn;
        }
    } else {
        w_sum = (double)N;
    }

    const double sy = s_y > 0.0 ? s_y : 1.0;
    double bty[3] = {0.0, 0.0, 0.0};
    for (uint32_t i = 0u; i < N; i++) {
        double wi = w_norm != NULL ? (double)w_norm[i] : 1.0;
        bty[0] += wi * ((double)ref[i * 4u + 0u] / sy);
        bty[1] += wi * ((double)ref[i * 4u + 1u] / sy);
        bty[2] += wi * ((double)ref[i * 4u + 2u] / sy);
    }
    bty[0] /= w_sum; bty[1] /= w_sum; bty[2] /= w_sum;

    double eq_scaled = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        double wi = w_norm != NULL ? (double)w_norm[i] : 1.0;
        double qx = ((double)ref[i * 4u + 0u] / sy) - bty[0];
        double qy = ((double)ref[i * 4u + 1u] / sy) - bty[1];
        double qz = ((double)ref[i * 4u + 2u] / sy) - bty[2];
        rc[i * 4u + 0u] = (float)qx;
        rc[i * 4u + 1u] = (float)qy;
        rc[i * 4u + 2u] = (float)qz;
        rc[i * 4u + 3u] = 0.0f;
        eq_scaled += wi * (qx * qx + qy * qy + qz * qz);
    }
    eq_scaled /= w_sum;

    uint32_t span = b1 > b0 ? (b1 - b0) : 0u;
    uint32_t parts = resolve_threads(params->threads, span, 4u);
    kabsch_worker_ctx wctx;
    memset(&wctx, 0, sizeof wctx);
    wctx.mobile = mobile;
    wctx.ref = ref;
    wctx.ref_centered = rc;
    wctx.weights = w_norm;
    wctx.rot_out = rot_out;
    wctx.trans_out = trans_out;
    wctx.rmsd_out = rmsd_out;
    wctx.aligned_out = aligned_out;
    wctx.ref_mean[0] = bty[0] * sy;
    wctx.ref_mean[1] = bty[1] * sy;
    wctx.ref_mean[2] = bty[2] * sy;
    wctx.s_y = sy;
    wctx.eq_scaled = eq_scaled;
    wctx.w_sum = w_sum;
    wctx.n_atoms = N;
    wctx.b0 = b0;
    wctx.b1 = b1;
    wctx.n_parts = parts;

    if (span > 0u) {
        if (parts == 1u) kabsch_worker(&wctx, 0u);
        else bm_sme_pool_run(kabsch_worker, &wctx, parts);
    }
    mol_scratch_free(buf, slot);

    double sum_r = 0.0, ssq = 0.0, peak = 0.0;
    uint32_t ost = 0u;
    for (uint32_t p = 0u; p < parts; p++) {
        sum_r += wctx.part_sum_rmsd[p];
        ssq += wctx.part_ssq[p];
        if (wctx.part_peak[p] > peak) peak = wctx.part_peak[p];
        ost |= wctx.part_status[p];
    }
    st = flags_to_status(ost);
    if (st != BM_OK) return st;
    if (sum_rmsd_out != NULL) *sum_rmsd_out = sum_r;
    if (ssq_out != NULL) *ssq_out = ssq;
    if (peak_out != NULL) *peak_out = peak;
    return BM_OK;
}

bm_status bm_cpu_mol_kabsch_rmsd_f32(const float *mobile, const float *ref,
                                     const float *weights, float *rot_out,
                                     float *trans_out, float *rmsd_out,
                                     float *aligned_out,
                                     const bm_mol_kabsch_params *params,
                                     bm_mol_info *info)
{
    bm_status st = bm_mol_kabsch_params_check(params);
    if (st != BM_OK) return st;
    if (mobile == NULL || ref == NULL || rot_out == NULL ||
        trans_out == NULL || rmsd_out == NULL) {
        return BM_ERR_ARG;
    }

    const size_t B = params->batch, N = params->n_atoms;
    mol_ptr_range outs[4] = {
        {rot_out, B * 9u * sizeof(float)},
        {trans_out, B * 4u * sizeof(float)},
        {rmsd_out, B * sizeof(float)},
        {aligned_out, aligned_out != NULL ? B * N * 4u * sizeof(float) : 0u},
    };
    mol_ptr_range ins[3] = {
        {mobile, B * N * 4u * sizeof(float)},
        {ref, N * 4u * sizeof(float)},
        {weights, weights != NULL ? N * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    double sum_r = 0.0, ssq = 0.0, peak = 0.0;
    st = bm_mol_cpu_kabsch_range(mobile, ref, weights, rot_out, trans_out,
                                 rmsd_out, aligned_out, params, 0u,
                                 params->batch, &sum_r, &ssq, &peak);
    if (st != BM_OK) return st;

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->total_value = sum_r / (double)params->batch;
        info->output_rms = sqrt(ssq / (double)params->batch);
        info->output_peak = peak;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 6. Batched Trajectory Contact Maps, Distance Matrix, Q(b) & RDF g(r) (CPU)
// ---------------------------------------------------------------------------

typedef struct contact_worker_ctx {
    const float *coords;
    const float *native_mask;
    float *dist_out;
    float *contact_out;
    float *q_out;
    bm_mol_contact_params p;
    double native_denom;
    uint32_t b0, b1, n_parts;
    uint32_t part_hist[BM_MOL_MAX_THREADS][BM_MOL_RDF_MAX_BINS];
    double part_sum_q[BM_MOL_MAX_THREADS];
    double part_ssq[BM_MOL_MAX_THREADS];
    double part_peak[BM_MOL_MAX_THREADS];
    uint32_t part_status[BM_MOL_MAX_THREADS];
} contact_worker_ctx;

static inline float min_image_f32(float d, float L)
{
    if (L <= 0.0f) return d;
    return d - L * rintf(d / L);
}

static void contact_worker(void *vctx, uint32_t part)
{
    contact_worker_ctx *c = (contact_worker_ctx *)vctx;
    const uint32_t span = c->b1 - c->b0;
    const uint32_t f0 = c->b0 + (uint32_t)(((uint64_t)span * part) / c->n_parts);
    const uint32_t f1 =
        c->b0 + (uint32_t)(((uint64_t)span * (part + 1u)) / c->n_parts);
    const uint32_t N = c->p.n_atoms;
    const size_t nn = (size_t)N * N;
    const float r0 = c->p.r0, beta = c->p.beta;
    const float bx = c->p.box_x, by = c->p.box_y, bz = c->p.box_z;
    const int periodic = (bx > 0.0f || by > 0.0f || bz > 0.0f);
    const uint32_t nbins = c->p.n_bins;
    const float rmax = c->p.rdf_r_max;
    uint32_t *hist = c->part_hist[part];
    if (nbins > 0u) memset(hist, 0, (size_t)nbins * sizeof(uint32_t));

    const float32x4_t v_r0 = vdupq_n_f32(r0);
    const float32x4_t v_beta = vdupq_n_f32(beta);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_bx = vdupq_n_f32(bx);
    const float32x4_t v_by = vdupq_n_f32(by);
    const float32x4_t v_bz = vdupq_n_f32(bz);

    double sum_q = 0.0, ssq = 0.0, peak = 0.0;
    uint32_t st = 0u;

    for (uint32_t b = f0; b < f1; b++) {
        const float *xyz = c->coords + (size_t)b * N * 4u;
        float *dout = c->dist_out != NULL ? (c->dist_out + (size_t)b * nn) : NULL;
        float *cout =
            c->contact_out != NULL ? (c->contact_out + (size_t)b * nn) : NULL;

        // Check finiteness & extreme coordinate range for this frame
        int bad = 0, extreme = 0;
        for (uint32_t i = 0u; i < N; i++) {
            float x = xyz[i * 4u + 0u];
            float y = xyz[i * 4u + 1u];
            float z = xyz[i * 4u + 2u];
            if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
                st |= MOL_ST_NONFINITE;
                bad = 1;
                break;
            }
            float am = fmaxf(fabsf(x), fmaxf(fabsf(y), fabsf(z)));
            if (am > 1e14f || (am > 0.0f && am < 1e-14f)) extreme = 1;
        }
        if (bad) continue;

        double q_num = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            if (dout != NULL) dout[(size_t)i * N + i] = 0.0f;
            if (cout != NULL) cout[(size_t)i * N + i] = 0.0f;
            float xi = xyz[i * 4u + 0u];
            float yi = xyz[i * 4u + 1u];
            float zi = xyz[i * 4u + 2u];
            float32x4_t vxi = vdupq_n_f32(xi);
            float32x4_t vyi = vdupq_n_f32(yi);
            float32x4_t vzi = vdupq_n_f32(zi);
            const float *mrow =
                c->native_mask != NULL ? (c->native_mask + (size_t)i * N) : NULL;

            uint32_t j = i + 1u;
            if (!extreme) {
                for (; j + 4u <= N; j += 4u) {
                    float32x4x4_t p4 = vld4q_f32(&xyz[j * 4u]);
                    float32x4_t dx = vsubq_f32(vxi, p4.val[0]);
                    float32x4_t dy = vsubq_f32(vyi, p4.val[1]);
                    float32x4_t dz = vsubq_f32(vzi, p4.val[2]);
                    if (periodic) {
                        if (bx > 0.0f) {
                            dx = vfmsq_f32(dx, v_bx, vrndnq_f32(vdivq_f32(dx, v_bx)));
                        }
                        if (by > 0.0f) {
                            dy = vfmsq_f32(dy, v_by, vrndnq_f32(vdivq_f32(dy, v_by)));
                        }
                        if (bz > 0.0f) {
                            dz = vfmsq_f32(dz, v_bz, vrndnq_f32(vdivq_f32(dz, v_bz)));
                        }
                    }
                    float32x4_t d2 =
                        vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
                    float32x4_t d = vsqrtq_f32(d2);
                    float32x4_t cv;
                    if (beta == 0.0f) {
                        cv = vbslq_f32(vcltq_f32(d, v_r0), v_one, v_zero);
                    } else {
                        cv = neon_sigmoidf4(vmulq_f32(v_beta, vsubq_f32(v_r0, d)));
                    }
                    float d_arr[4], c_arr[4];
                    vst1q_f32(d_arr, d);
                    vst1q_f32(c_arr, cv);
                    if (dout != NULL) {
                        vst1q_f32(&dout[(size_t)i * N + j], d);
                        for (uint32_t k = 0u; k < 4u; k++) {
                            dout[(size_t)(j + k) * N + i] = d_arr[k];
                        }
                    }
                    if (cout != NULL) {
                        vst1q_f32(&cout[(size_t)i * N + j], cv);
                        for (uint32_t k = 0u; k < 4u; k++) {
                            cout[(size_t)(j + k) * N + i] = c_arr[k];
                        }
                    }
                    for (uint32_t k = 0u; k < 4u; k++) {
                        float dk = d_arr[k], ck = c_arr[k];
                        if (nbins > 0u && dk < rmax) {
                            uint32_t bin = (uint32_t)((dk / rmax) * (float)nbins);
                            if (bin >= nbins) bin = nbins - 1u;
                            hist[bin]++;
                        }
                        if (mrow == NULL || mrow[j + k] > 0.5f) q_num += (double)ck;
                    }
                }
            }

            for (; j < N; j++) {
                float dx = min_image_f32(xi - xyz[j * 4u + 0u], bx);
                float dy = min_image_f32(yi - xyz[j * 4u + 1u], by);
                float dz = min_image_f32(zi - xyz[j * 4u + 2u], bz);
                float d = norm3_safe_f32(dx, dy, dz);
                if (!isfinite(d)) {
                    st |= MOL_ST_RANGE;
                    d = 0.0f;
                }
                float cv;
                if (beta == 0.0f) {
                    cv = d < r0 ? 1.0f : 0.0f;
                } else {
                    float z = beta * (r0 - d);
                    if (z >= 0.0f) {
                        float e = expf(-z);
                        cv = 1.0f / (1.0f + e);
                    } else {
                        float e = expf(z);
                        cv = e / (1.0f + e);
                    }
                }
                if (dout != NULL) {
                    dout[(size_t)i * N + j] = d;
                    dout[(size_t)j * N + i] = d;
                }
                if (cout != NULL) {
                    cout[(size_t)i * N + j] = cv;
                    cout[(size_t)j * N + i] = cv;
                }
                if (nbins > 0u && d < rmax) {
                    uint32_t bin = (uint32_t)((d / rmax) * (float)nbins);
                    if (bin >= nbins) bin = nbins - 1u;
                    hist[bin]++;
                }
                if (mrow == NULL || mrow[j] > 0.5f) q_num += (double)cv;
            }
        }

        double qv = c->native_denom > 0.0 ? (q_num / c->native_denom) : 0.0;
        if (c->q_out != NULL) c->q_out[b] = (float)qv;
        sum_q += qv;
        ssq += qv * qv;
        if (qv > peak) peak = qv;
    }

    c->part_sum_q[part] = sum_q;
    c->part_ssq[part] = ssq;
    c->part_peak[part] = peak;
    c->part_status[part] = st;
}

MOL_HIDDEN void bm_mol_rdf_normalize(const uint32_t *counts, float *gr_out,
                                     const bm_mol_contact_params *p)
{
    if (gr_out == NULL || counts == NULL || p->n_bins == 0u) return;
    // Algebraically cancel rdf_r_max^3 so extreme r_max (1e-35f..1e35f) never
    // overflows or underflows volume or shell volume.
    const double nb = (double)p->n_bins;
    const double nb3 = nb * nb * nb;
    const double rmax = (double)p->rdf_r_max;
    const double vol_ratio =
        (p->box_x > 0.0f && p->box_y > 0.0f && p->box_z > 0.0f)
            ? ((((double)p->box_x / rmax) * ((double)p->box_y / rmax) *
                ((double)p->box_z / rmax)) *
               (3.0 / (4.0 * MOL_PI)))
            : 1.0;
    const double base_pre =
        (2.0 * vol_ratio * nb3) /
        ((double)p->batch * (double)p->n_atoms * (double)p->n_atoms);
    for (uint32_t k = 0u; k < p->n_bins; k++) {
        double kd = (double)k;
        double shell_n = 3.0 * kd * kd + 3.0 * kd + 1.0;
        gr_out[k] = (float)((double)counts[k] * base_pre / shell_n);
    }
}

MOL_HIDDEN bm_status bm_mol_cpu_contact_range(
    const float *coords, const float *native_mask, float *dist_out,
    float *contact_out, float *q_out, uint32_t *rdf_counts_out,
    const bm_mol_contact_params *params, uint32_t b0, uint32_t b1,
    double *sum_q_out, double *ssq_out, double *peak_out)
{
    const uint32_t N = params->n_atoms;
    double native_denom = 0.0;
    if (native_mask != NULL) {
        for (uint32_t i = 0u; i < N; i++) {
            for (uint32_t j = i + 1u; j < N; j++) {
                float m = native_mask[(size_t)i * N + j];
                if (!isfinite(m)) return BM_ERR_NONFINITE;
                if (m > 0.5f) native_denom += 1.0;
            }
        }
    } else {
        native_denom = 0.5 * (double)N * (double)(N - 1u);
    }

    uint32_t span = b1 > b0 ? (b1 - b0) : 0u;
    uint32_t parts = resolve_threads(params->threads, span, 1u);
    contact_worker_ctx wctx;
    memset(&wctx, 0, sizeof wctx);
    wctx.coords = coords;
    wctx.native_mask = native_mask;
    wctx.dist_out = dist_out;
    wctx.contact_out = contact_out;
    wctx.q_out = q_out;
    wctx.p = *params;
    wctx.native_denom = native_denom;
    wctx.b0 = b0;
    wctx.b1 = b1;
    wctx.n_parts = parts;

    if (span > 0u) {
        if (parts == 1u) contact_worker(&wctx, 0u);
        else bm_sme_pool_run(contact_worker, &wctx, parts);
    }

    uint32_t ost = 0u;
    double sum_q = 0.0, ssq = 0.0, peak = 0.0;
    if (rdf_counts_out != NULL && params->n_bins > 0u) {
        memset(rdf_counts_out, 0, (size_t)params->n_bins * sizeof(uint32_t));
    }
    for (uint32_t p = 0u; p < parts; p++) {
        ost |= wctx.part_status[p];
        sum_q += wctx.part_sum_q[p];
        ssq += wctx.part_ssq[p];
        if (wctx.part_peak[p] > peak) peak = wctx.part_peak[p];
        if (rdf_counts_out != NULL && params->n_bins > 0u) {
            for (uint32_t k = 0u; k < params->n_bins; k++) {
                rdf_counts_out[k] += wctx.part_hist[p][k];
            }
        }
    }
    bm_status st = flags_to_status(ost);
    if (st != BM_OK) return st;
    if (sum_q_out != NULL) *sum_q_out = sum_q;
    if (ssq_out != NULL) *ssq_out = ssq;
    if (peak_out != NULL) *peak_out = peak;
    return BM_OK;
}

bm_status bm_cpu_mol_contact_map_f32(const float *coords,
                                     const float *native_mask, float *dist_out,
                                     float *contact_out, float *q_out,
                                     uint32_t *rdf_counts_out,
                                     float *rdf_gr_out,
                                     const bm_mol_contact_params *params,
                                     bm_mol_info *info)
{
    bm_status st = bm_mol_contact_params_check(params);
    if (st != BM_OK) return st;
    if (coords == NULL) return BM_ERR_ARG;
    if (dist_out == NULL && contact_out == NULL && q_out == NULL &&
        rdf_counts_out == NULL && rdf_gr_out == NULL) {
        return BM_ERR_ARG;
    }
    if ((rdf_counts_out != NULL || rdf_gr_out != NULL) && params->n_bins == 0u) {
        return BM_ERR_ARG;
    }

    const size_t B = params->batch, N = params->n_atoms;
    const size_t mat_b = B * N * N * sizeof(float);
    const size_t bin_b = (size_t)params->n_bins * sizeof(uint32_t);
    mol_ptr_range outs[5] = {
        {dist_out, dist_out != NULL ? mat_b : 0u},
        {contact_out, contact_out != NULL ? mat_b : 0u},
        {q_out, q_out != NULL ? B * sizeof(float) : 0u},
        {rdf_counts_out, rdf_counts_out != NULL ? bin_b : 0u},
        {rdf_gr_out, rdf_gr_out != NULL ? bin_b : 0u},
    };
    mol_ptr_range ins[2] = {
        {coords, B * N * 4u * sizeof(float)},
        {native_mask, native_mask != NULL ? N * N * sizeof(float) : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

    uint32_t tmp_hist[BM_MOL_RDF_MAX_BINS];
    uint32_t *hist_ptr = rdf_counts_out != NULL
                             ? rdf_counts_out
                             : (rdf_gr_out != NULL ? tmp_hist : NULL);

    double sum_q = 0.0, ssq = 0.0, peak = 0.0;
    st = bm_mol_cpu_contact_range(coords, native_mask, dist_out, contact_out,
                                  q_out, hist_ptr, params, 0u, params->batch,
                                  &sum_q, &ssq, &peak);
    if (st != BM_OK) return st;

    uint64_t tot_pairs = 0ull;
    if (hist_ptr != NULL && params->n_bins > 0u) {
        for (uint32_t k = 0u; k < params->n_bins; k++) tot_pairs += hist_ptr[k];
        if (rdf_gr_out != NULL) bm_mol_rdf_normalize(hist_ptr, rdf_gr_out, params);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->total_value = sum_q / (double)params->batch;
        info->aux_value = (double)tot_pairs;
        info->output_rms = sqrt(ssq / (double)params->batch);
        info->output_peak = peak;
    }
    return BM_OK;
}
