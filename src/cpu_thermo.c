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
#include <baremetal/thermo.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON computational thermodynamics engine.
// Emits zero SVE instructions and contains zero Apple compute framework calls.

#define TH_HIDDEN __attribute__((visibility("hidden")))
#define TH_NOINLINE __attribute__((noinline))

#define TH_RU 8.31446261815324
#define TH_PREF_DEFAULT 101325.0
#define TH_SIGMA 5.670374419e-8
#define TH_PI 3.14159265358979323846264338327950288
#define TH_SQRT2 1.41421356237309504880168872420969808
#define TH_INV_LN10 0.43429448190325182765112891891660508
#define TH_LN10 2.30258509299404568401799145468436421

// Exact Chapman-Enskog constants (SI: kg/mol, K, Pa, Angstrom):
// C_mu = (5/16) * sqrt(k_B / (pi * N_A)) / 1e-20
#define TH_C_MU 8.44107268023071e-5
// C_D  = (3/8) * sqrt(k_B^3 * N_A / pi) / 1e-20
#define TH_C_D 8.42281353683416e-4

// Cubic EOS constants
#define TH_PR_OMEGA_A 0.4572355289213822
#define TH_PR_OMEGA_B 0.07779607390388846
#define TH_PR_D1 2.4142135623730950488
#define TH_PR_D2 (-0.4142135623730950488)
#define TH_SRK_OMEGA_A 0.4274802335403414
#define TH_SRK_OMEGA_B 0.08664034996495773

// Verwer ROS2 L-stable gamma = 1 - 1 / sqrt(2)
#define TH_ROS2_GAMMA 0.29289321881345247560

#define TH_ST_NONFINITE 1u
#define TH_ST_RANGE 2u
#define TH_ST_MEMORY 4u

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch (pthread_key_t cleanup)
// ---------------------------------------------------------------------------

static pthread_once_t g_th_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_th_pcores = 1u;

static void detect_th_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_THERMO_MAX_THREADS) cores = BM_THERMO_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_th_pcores = cores;
}

TH_HIDDEN uint32_t bm_thermo_pcores(void)
{
    pthread_once(&g_th_pcores_once, detect_th_pcores);
    return g_th_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_thermo_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define TH_TLS_SLOTS 8u

typedef struct th_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} th_tls_slot;

typedef struct th_tls_pool {
    th_tls_slot slots[TH_TLS_SLOTS];
} th_tls_pool;

static pthread_once_t g_th_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_th_tls_key;

static void th_tls_destroy(void *p)
{
    th_tls_pool *tp = (th_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < TH_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void th_tls_key_init(void)
{
    pthread_key_create(&g_th_tls_key, th_tls_destroy);
}

static void *th_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_th_tls_once, th_tls_key_init);
        th_tls_pool *tp = (th_tls_pool *)pthread_getspecific(g_th_tls_key);
        if (tp == NULL) {
            tp = (th_tls_pool *)calloc(1u, sizeof(th_tls_pool));
            if (tp != NULL) pthread_setspecific(g_th_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < TH_TLS_SLOTS; i++) {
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

static void th_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < TH_TLS_SLOTS) {
        th_tls_pool *tp = (th_tls_pool *)pthread_getspecific(g_th_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & TH_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & TH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & TH_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

typedef struct th_ptr_range {
    const void *ptr;
    size_t len;
} th_ptr_range;

static inline int ptr_ranges_overlap(th_ptr_range a, th_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const th_ptr_range *outs, size_t n_outs,
                              const th_ptr_range *ins, size_t n_ins)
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

// Overflow/underflow-safe scaled sum-of-squares accumulator in double.
typedef struct th_ssq_d {
    double sc;
    double ss;
    double peak;
} th_ssq_d;

static inline void ssq_add_d(th_ssq_d *a, double x)
{
    double ax = fabs(x);
    if (!isfinite(ax)) return;
    if (ax > a->peak) a->peak = ax;
    if (ax == 0.0) return;
    if (a->sc == 0.0) {
        a->sc = ax;
        a->ss = 1.0;
    } else if (ax > a->sc) {
        double r = a->sc / ax;
        a->ss = a->ss * (r * r) + 1.0;
        a->sc = ax;
    } else {
        double r = ax / a->sc;
        a->ss += r * r;
    }
}

static inline void ssq_merge_d(th_ssq_d *dst, const th_ssq_d *src)
{
    if (src->peak > dst->peak) dst->peak = src->peak;
    if (src->sc == 0.0) return;
    if (dst->sc == 0.0) {
        dst->sc = src->sc;
        dst->ss = src->ss;
    } else if (src->sc > dst->sc) {
        double r = dst->sc / src->sc;
        dst->ss = src->ss + dst->ss * (r * r);
        dst->sc = src->sc;
    } else {
        double r = src->sc / dst->sc;
        dst->ss += src->ss * (r * r);
    }
}

static inline double ssq_rms_d(const th_ssq_d *a, uint64_t count)
{
    if (count == 0ull || a->sc == 0.0) return 0.0;
    return a->sc * sqrt(a->ss / (double)count);
}

static uint32_t scan_f32_finite(const float *arr, size_t n)
{
    size_t i = 0u;
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    for (; i + 4u <= n; i += 4u) {
        uint32x4_t v = vld1q_u32((const uint32_t *)(arr + i));
        uint32x4_t eq = vceqq_u32(vandq_u32(v, exp_mask), exp_mask);
        if (vmaxvq_u32(eq) != 0u) return TH_ST_NONFINITE;
    }
    for (; i < n; i++) {
        if (!isfinite(arr[i])) return TH_ST_NONFINITE;
    }
    return 0u;
}

static uint32_t scan_f32_pos(const float *arr, size_t n)
{
    uint32_t st = scan_f32_finite(arr, n);
    if (st != 0u) return st;
    for (size_t i = 0u; i < n; i++) {
        if (!(arr[i] > 0.0f)) return TH_ST_RANGE;
    }
    return 0u;
}

static uint32_t scan_f32_nonneg(const float *arr, size_t n)
{
    uint32_t st = scan_f32_finite(arr, n);
    if (st != 0u) return st;
    for (size_t i = 0u; i < n; i++) {
        if (arr[i] < 0.0f) return TH_ST_RANGE;
    }
    return 0u;
}

// ---------------------------------------------------------------------------
// Strict Parameter Validators (NONFINITE > RANGE priority)
// ---------------------------------------------------------------------------

bm_status bm_thermo_vle_params_check(const bm_thermo_vle_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_THERMO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->eos != BM_THERMO_EOS_PR && p->eos != BM_THERMO_EOS_SRK) {
        return BM_ERR_RANGE;
    }
    if (p->batch == 0u || p->n_comp == 0u ||
        p->n_comp > BM_THERMO_MAX_SPECIES) {
        return BM_ERR_RANGE;
    }
    if (p->max_iters > BM_THERMO_MAX_ITERS) return BM_ERR_RANGE;
    if (p->tol < 0.0f || p->tol > 0.1f) return BM_ERR_RANGE;
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)p->n_comp * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_thermo_chem_params_check(const bm_thermo_chem_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->p_ref)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_THERMO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->batch == 0u || p->n_species == 0u ||
        p->n_species > BM_THERMO_MAX_SPECIES || p->n_rxns == 0u ||
        p->n_rxns > BM_THERMO_MAX_RXNS) {
        return BM_ERR_RANGE;
    }
    if (p->p_ref < 0.0f) return BM_ERR_RANGE;
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)p->n_species * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (mul_u64_ovf(p->batch, (uint64_t)p->n_rxns * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_thermo_reactor_params_check(const bm_thermo_reactor_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->dt) || !isfinite(p->p_ref)) return BM_ERR_NONFINITE;
    if ((p->flags & ~BM_THERMO_REACTOR_FLAG_ADAPTIVE) != 0u ||
        p->threads > BM_THERMO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->mode != BM_THERMO_REACTOR_CONST_P &&
        p->mode != BM_THERMO_REACTOR_CONST_V) {
        return BM_ERR_RANGE;
    }
    if (p->batch == 0u || p->n_species == 0u ||
        p->n_species > BM_THERMO_MAX_SPECIES || p->n_rxns == 0u ||
        p->n_rxns > BM_THERMO_MAX_RXNS || p->n_sub == 0u ||
        p->n_sub > BM_THERMO_MAX_SUBSTEPS) {
        return BM_ERR_RANGE;
    }
    if (!(p->dt > 0.0f) || p->p_ref < 0.0f) return BM_ERR_RANGE;
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)p->n_species * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_thermo_transport_params_check(const bm_thermo_transport_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u || p->threads > BM_THERMO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->cond_rule != BM_THERMO_COND_MATHUR &&
        p->cond_rule != BM_THERMO_COND_WASSILJEWA) {
        return BM_ERR_RANGE;
    }
    if (p->batch == 0u || p->n_species == 0u ||
        p->n_species > BM_THERMO_MAX_SPECIES) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->batch,
                    (uint64_t)p->n_species * (uint64_t)p->n_species * 4ull,
                    &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_thermo_gibbs_params_check(const bm_thermo_gibbs_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->tol) || !isfinite(p->p_ref)) return BM_ERR_NONFINITE;
    if (p->flags != 0u || p->threads > BM_THERMO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->mode != BM_THERMO_GIBBS_TP && p->mode != BM_THERMO_GIBBS_HP) {
        return BM_ERR_RANGE;
    }
    if (p->batch == 0u || p->n_species < 2u ||
        p->n_species > BM_THERMO_MAX_SPECIES || p->n_elems == 0u ||
        p->n_elems > BM_THERMO_MAX_ELEMS || p->n_elems > p->n_species) {
        return BM_ERR_RANGE;
    }
    if (p->max_iters > BM_THERMO_MAX_ITERS) return BM_ERR_RANGE;
    if (p->tol < 0.0f || p->tol > 0.1f || p->p_ref < 0.0f) {
        return BM_ERR_RANGE;
    }
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(p->batch, (uint64_t)p->n_species * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_thermo_rad_params_check(const bm_thermo_rad_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->tol)) return BM_ERR_NONFINITE;
    if ((p->flags & ~BM_THERMO_RAD_FLAG_SHARED_VF) != 0u ||
        p->threads > BM_THERMO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->batch == 0u || p->n_surf < 2u ||
        p->n_surf > BM_THERMO_MAX_SURFACES) {
        return BM_ERR_RANGE;
    }
    if (p->max_iters > 200u) return BM_ERR_RANGE;
    if (p->tol < 0.0f || p->tol > 0.1f) return BM_ERR_RANGE;
    uint64_t vf_batches = (p->flags & BM_THERMO_RAD_FLAG_SHARED_VF) ? 1ull
                                                                    : p->batch;
    uint64_t bytes = 0ull;
    if (mul_u64_ovf(vf_batches, (uint64_t)p->n_surf * p->n_surf * 4ull,
                    &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    if (mul_u64_ovf(p->batch, (uint64_t)p->n_surf * 4ull, &bytes) ||
        bytes > (uint64_t)UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: Peng-Robinson & SRK Cubic EOS + Isothermal Rachford-Rice VLE Flash
// ---------------------------------------------------------------------------

static inline double eos_gibbs_d(double Z, double A, double B, int is_pr)
{
    double zm = Z - B;
    if (!(zm > 1e-15)) return 1e300;
    double term;
    if (is_pr) {
        double d1 = TH_PR_D1, d2 = TH_PR_D2;
        double den = Z + d2 * B;
        if (!(den > 1e-15)) return 1e300;
        double ratio = (d1 - d2) * B / den;
        term = (B > 1e-15) ? (A / ((d1 - d2) * B)) * log1p(ratio)
                           : A / (Z + B);
    } else {
        double ratio = B / Z;
        term = (B > 1e-15) ? (A / B) * log1p(ratio) : A / Z;
    }
    return (Z - 1.0) - log(zm) - term;
}

static inline double polish_cubic_root(double z, double c2, double c1,
                                       double c0, double B)
{
    if (!(z > B + 1e-14)) z = B + 1e-12;
    for (int it = 0; it < 4; it++) {
        double f = ((z + c2) * z + c1) * z + c0;
        double df = (3.0 * z + 2.0 * c2) * z + c1;
        if (fabs(df) < 1e-18) break;
        double dz = f / df;
        double zn = z - dz;
        if (zn <= B + 1e-14) zn = 0.5 * (z + B + 1e-14);
        z = zn;
        if (fabs(dz) <= 1e-13 * (1.0 + fabs(z))) break;
    }
    return z;
}

// Solves Z^3 + c2*Z^2 + c1*Z + c0 = 0 for Z > B and selects the minimum Gibbs
// energy root. prefer_vapor breaks exact Gibbs ties (0 -> liquid, 1 -> vapor).
static double solve_cubic_eos(double A, double B, int is_pr, int prefer_vapor)
{
    double c2, c1, c0;
    if (is_pr) {
        c2 = B - 1.0;
        c1 = A - 3.0 * B * B - 2.0 * B;
        c0 = -(A * B - B * B - B * B * B);
    } else {
        c2 = -1.0;
        c1 = A - B - B * B;
        c0 = -A * B;
    }
    double p = c1 - (c2 * c2) / 3.0;
    double q = (2.0 * c2 * c2 * c2) / 27.0 - (c2 * c1) / 3.0 + c0;
    double half_q = 0.5 * q;
    double p3 = p / 3.0;
    double disc = half_q * half_q + p3 * p3 * p3;
    double shift = c2 / 3.0;

    if (disc > 0.0) {
        double sd = sqrt(disc);
        double t = cbrt(-half_q + sd) + cbrt(-half_q - sd);
        double z = t - shift;
        return polish_cubic_root(z, c2, c1, c0, B);
    }
    double r = 2.0 * sqrt(p < 0.0 ? (-p / 3.0) : 0.0);
    double arg = (r > 1e-18) ? ((3.0 * q) / (p * r)) : 0.0;
    if (arg > 1.0) arg = 1.0;
    if (arg < -1.0) arg = -1.0;
    double theta = acos(arg) / 3.0;
    double roots[3];
    roots[0] = r * cos(theta) - shift;
    roots[1] = r * cos(theta - 2.0 * TH_PI / 3.0) - shift;
    roots[2] = r * cos(theta - 4.0 * TH_PI / 3.0) - shift;

    double best_z = B + 1e-6;
    double best_g = 1e300;
    int have = 0;
    for (int k = 0; k < 3; k++) {
        if (roots[k] <= B + 1e-12) continue;
        double zk = polish_cubic_root(roots[k], c2, c1, c0, B);
        if (zk <= B + 1e-14) continue;
        double gk = eos_gibbs_d(zk, A, B, is_pr);
        if (!have || gk < best_g - 1e-12 ||
            (fabs(gk - best_g) <= 1e-12 &&
             (prefer_vapor ? (zk > best_z) : (zk < best_z)))) {
            best_g = gk;
            best_z = zk;
            have = 1;
        }
    }
    if (!have) {
        double zmax = roots[0];
        if (roots[1] > zmax) zmax = roots[1];
        if (roots[2] > zmax) zmax = roots[2];
        best_z = polish_cubic_root(zmax > B + 1e-6 ? zmax : B + 1e-3, c2, c1,
                                   c0, B);
    }
    return best_z;
}

static void eos_fugacity(uint32_t C, const double *comp, const double *sqrtA,
                         const double *Bi, const double *m_kij, int is_pr,
                         int prefer_vapor, double *z_out, double *ln_phi)
{
    double u[BM_THERMO_MAX_SPECIES];
    double B = 0.0;
    for (uint32_t i = 0u; i < C; i++) {
        u[i] = comp[i] * sqrtA[i];
        B += comp[i] * Bi[i];
    }
    double S[BM_THERMO_MAX_SPECIES];
    double A = 0.0;
    for (uint32_t i = 0u; i < C; i++) {
        const double *row = m_kij + (size_t)i * C;
        double sum = 0.0;
        for (uint32_t j = 0u; j < C; j++) sum += row[j] * u[j];
        S[i] = sqrtA[i] * sum;
        A += comp[i] * S[i];
    }
    double Z = solve_cubic_eos(A, B, is_pr, prefer_vapor);
    *z_out = Z;

    double zm = Z - B;
    if (!(zm > 1e-15)) zm = 1e-15;
    double log_zm = log(zm);
    double inv_B = (B > 1e-30) ? (1.0 / B) : 0.0;
    double log_fac;
    if (is_pr) {
        double d1 = TH_PR_D1, d2 = TH_PR_D2;
        double den = Z + d2 * B;
        if (!(den > 1e-15)) den = 1e-15;
        log_fac = (B > 1e-15) ? (log1p((d1 - d2) * B / den) / ((d1 - d2) * B))
                              : (1.0 / (Z + B));
    } else {
        log_fac = (B > 1e-15) ? (log1p(B / Z) / B) : (1.0 / Z);
    }
    for (uint32_t i = 0u; i < C; i++) {
        double bi_over_b = Bi[i] * inv_B;
        ln_phi[i] = bi_over_b * (Z - 1.0) - log_zm -
                    (2.0 * S[i] - A * bi_over_b) * log_fac;
    }
}

static double solve_rachford_rice(uint32_t C, const double *z, const double *K)
{
    double g0 = 0.0, g1 = 0.0;
    for (uint32_t i = 0u; i < C; i++) {
        if (z[i] <= 0.0) continue;
        g0 += z[i] * (K[i] - 1.0);
        g1 += z[i] * (1.0 - 1.0 / K[i]);
    }
    if (g0 <= 0.0) return 0.0;
    if (g1 >= 0.0) return 1.0;

    double lo = 0.0, hi = 1.0;
    double beta = 0.5;
    for (int it = 0; it < 32; it++) {
        double f = 0.0, df = 0.0;
        for (uint32_t i = 0u; i < C; i++) {
            if (z[i] <= 0.0) continue;
            double km1 = K[i] - 1.0;
            double d = 1.0 + beta * km1;
            if (d < 1e-15) d = 1e-15;
            double q = km1 / d;
            f += z[i] * q;
            df -= z[i] * q * q;
        }
        if (f > 0.0) lo = beta;
        else hi = beta;
        if (fabs(f) < 1e-12 || (hi - lo) < 1e-12) break;
        double bn = (fabs(df) > 1e-30) ? (beta - f / df) : 0.5 * (lo + hi);
        if (!(bn > lo && bn < hi)) bn = 0.5 * (lo + hi);
        beta = bn;
    }
    return beta;
}

static int tpd_stability_trial(uint32_t C, const double *z,
                               const double *ln_fz, const double *sqrtA,
                               const double *Bi, const double *m_kij, int is_pr,
                               const double *K0, int vapor_like,
                               double *K_out)
{
    double W[BM_THERMO_MAX_SPECIES];
    double w[BM_THERMO_MAX_SPECIES];
    double ln_phi[BM_THERMO_MAX_SPECIES];
    double sumW = 0.0;
    for (uint32_t i = 0u; i < C; i++) {
        W[i] = vapor_like ? (z[i] * K0[i]) : (z[i] / K0[i]);
        sumW += W[i];
    }
    if (!(sumW > 1e-30)) return 0;
    for (int it = 0; it < 28; it++) {
        double invS = 1.0 / sumW;
        for (uint32_t i = 0u; i < C; i++) w[i] = W[i] * invS;
        double zw = 0.0;
        eos_fugacity(C, w, sqrtA, Bi, m_kij, is_pr, vapor_like, &zw, ln_phi);
        double newS = 0.0, triv = 0.0, res = 0.0;
        double lnS = log(sumW);
        for (uint32_t i = 0u; i < C; i++) {
            if (z[i] <= 0.0) {
                W[i] = 0.0;
                continue;
            }
            double lnw = ln_fz[i] - ln_phi[i];
            if (lnw > 40.0) lnw = 40.0;
            if (lnw < -40.0) lnw = -40.0;
            double r = fabs(log(w[i] > 1e-30 ? w[i] : 1e-30) + ln_phi[i] -
                            ln_fz[i] + lnS);
            if (r > res) res = r;
            double d = log((W[i] > 1e-30 ? W[i] : 1e-30) / z[i]);
            triv += d * d;
            W[i] = exp(lnw);
            newS += W[i];
        }
        sumW = newS;
        if (!(sumW > 1e-30)) return 0;
        if (triv < 1e-7 && it >= 3) return 0;
        if (sumW > 1.0 + 1e-5 && (res < 1e-4 || it >= 6)) {
            double invN = 1.0 / sumW;
            for (uint32_t i = 0u; i < C; i++) {
                double wi = W[i] * invN;
                if (z[i] > 1e-30 && wi > 1e-30) {
                    K_out[i] = vapor_like ? (wi / z[i]) : (z[i] / wi);
                } else {
                    K_out[i] = K0[i];
                }
                if (K_out[i] < 1e-12) K_out[i] = 1e-12;
                if (K_out[i] > 1e12) K_out[i] = 1e12;
            }
            return 1;
        }
        if (res < 1e-6) break;
    }
    if (sumW > 1.0 + 1e-5) {
        double invN = 1.0 / sumW;
        for (uint32_t i = 0u; i < C; i++) {
            double wi = W[i] * invN;
            K_out[i] = (z[i] > 1e-30 && wi > 1e-30)
                           ? (vapor_like ? (wi / z[i]) : (z[i] / wi))
                           : K0[i];
            if (K_out[i] < 1e-12) K_out[i] = 1e-12;
            if (K_out[i] > 1e12) K_out[i] = 1e12;
        }
        return 1;
    }
    return 0;
}

typedef struct vle_job {
    const float *tc, *pc, *omega;
    const double *m_kij, *kappa;
    const float *temp, *pres, *z_feed;
    float *beta_out, *x_out, *y_out, *z_l_out, *z_v_out, *fug_err_out;
    uint32_t b0, b1, C, max_iters, parts;
    int is_pr;
    double tol;
    _Atomic uint32_t status_flags;
    double beta_sum[BM_SME_MAX_THREADS];
    uint32_t max_it_used[BM_SME_MAX_THREADS];
    th_ssq_d ssq[BM_SME_MAX_THREADS];
} vle_job;

static TH_NOINLINE void vle_worker(void *vctx, uint32_t tid)
{
    vle_job *job = (vle_job *)vctx;
    const uint32_t span = job->b1 - job->b0;
    const uint32_t s0 = job->b0 + (uint32_t)(((uint64_t)span * tid) / job->parts);
    const uint32_t s1 =
        job->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->parts);
    const uint32_t C = job->C;
    const int is_pr = job->is_pr;
    const double om_a = is_pr ? TH_PR_OMEGA_A : TH_SRK_OMEGA_A;
    const double om_b = is_pr ? TH_PR_OMEGA_B : TH_SRK_OMEGA_B;
    uint32_t loc_flags = 0u;
    uint32_t loc_max_it = 0u;
    double loc_bsum = 0.0;
    th_ssq_d loc_ssq = {0.0, 0.0, 0.0};

    double z[BM_THERMO_MAX_SPECIES];
    double sqrtA[BM_THERMO_MAX_SPECIES], Bi[BM_THERMO_MAX_SPECIES];
    double K[BM_THERMO_MAX_SPECIES], lnK[BM_THERMO_MAX_SPECIES];
    double x[BM_THERMO_MAX_SPECIES], y[BM_THERMO_MAX_SPECIES];
    double ln_phi_z[BM_THERMO_MAX_SPECIES], ln_fz[BM_THERMO_MAX_SPECIES];
    double ln_phi_l[BM_THERMO_MAX_SPECIES], ln_phi_v[BM_THERMO_MAX_SPECIES];
    double du_prev[BM_THERMO_MAX_SPECIES];

    for (uint32_t b = s0; b < s1; b++) {
        float Tf = job->temp[b], Pf = job->pres[b];
        uint32_t row_f = 0u;
        if (!isfinite(Tf) || !isfinite(Pf)) row_f |= TH_ST_NONFINITE;
        else if (!(Tf > 0.0f) || !(Pf > 0.0f)) row_f |= TH_ST_RANGE;
        const float *zb = job->z_feed + (size_t)b * C;
        double zsum = 0.0;
        for (uint32_t i = 0u; i < C; i++) {
            float zi = zb[i];
            if (!isfinite(zi)) {
                row_f |= TH_ST_NONFINITE;
            } else if (zi < 0.0f) {
                row_f |= TH_ST_RANGE;
            } else {
                z[i] = (double)zi;
                zsum += (double)zi;
            }
        }
        if (row_f != 0u) {
            loc_flags |= row_f;
            continue;
        }
        if (!(zsum > 0.0)) {
            loc_flags |= TH_ST_RANGE;
            continue;
        }
        double inv_zsum = 1.0 / zsum;
        uint32_t active_cnt = 0u;
        for (uint32_t i = 0u; i < C; i++) {
            z[i] *= inv_zsum;
            if (z[i] > 0.0) active_cnt++;
        }

        const double T = (double)Tf, P = (double)Pf;
        int eos_ovf = 0;
        for (uint32_t i = 0u; i < C; i++) {
            double tci = (double)job->tc[i];
            double pci = (double)job->pc[i];
            double Tr = T / tci;
            double Pr = P / pci;
            double rt = 1.0 + job->kappa[i] * (1.0 - sqrt(Tr));
            double ai = om_a * Pr / (Tr * Tr) * (rt * rt);
            sqrtA[i] = sqrt(ai > 0.0 ? ai : 0.0);
            Bi[i] = om_b * Pr / Tr;
            if (!isfinite(sqrtA[i]) || !isfinite(Bi[i]) ||
                !isfinite((float)sqrtA[i]) || !isfinite((float)Bi[i])) {
                eos_ovf = 1;
            }
            double lnK0 = log(pci / P) +
                          5.373 * (1.0 + (double)job->omega[i]) *
                              (1.0 - tci / T);
            if (lnK0 > 30.0) lnK0 = 30.0;
            if (lnK0 < -30.0) lnK0 = -30.0;
            lnK[i] = lnK0;
            K[i] = exp(lnK0);
        }
        if (eos_ovf) {
            loc_flags |= TH_ST_RANGE;
            continue;
        }

        double Zz = 1.0;
        eos_fugacity(C, z, sqrtA, Bi, job->m_kij, is_pr, 0, &Zz, ln_phi_z);

        // Pure component (C == 1 or single nonzero component)
        if (active_cnt <= 1u) {
            double Zl = 1.0, Zv = 1.0;
            double lpl[BM_THERMO_MAX_SPECIES], lpv[BM_THERMO_MAX_SPECIES];
            eos_fugacity(C, z, sqrtA, Bi, job->m_kij, is_pr, 0, &Zl, lpl);
            eos_fugacity(C, z, sqrtA, Bi, job->m_kij, is_pr, 1, &Zv, lpv);
            double beta = 0.0;
            if (fabs(Zv - Zl) > 1e-6) {
                // Exact phase coexistence: both roots have identical Gibbs energy
                beta = 0.5;
            } else {
                // Single root: compare T against boiling / critical indicator
                double g0 = 0.0;
                for (uint32_t i = 0u; i < C; i++) g0 += z[i] * (K[i] - 1.0);
                beta = (g0 > 0.0) ? 1.0 : 0.0;
            }
            float bf = (float)beta, zlf = (float)Zl, zvf = (float)Zv;
            if (!isfinite(bf) || !isfinite(zlf) || !isfinite(zvf)) {
                loc_flags |= TH_ST_RANGE;
            }
            job->beta_out[b] = bf;
            float *xo = job->x_out + (size_t)b * C;
            float *yo = job->y_out + (size_t)b * C;
            for (uint32_t i = 0u; i < C; i++) {
                xo[i] = (float)z[i];
                yo[i] = (float)z[i];
            }
            if (job->z_l_out != NULL) job->z_l_out[b] = zlf;
            if (job->z_v_out != NULL) job->z_v_out[b] = zvf;
            if (job->fug_err_out != NULL) job->fug_err_out[b] = 0.0f;
            loc_bsum += beta;
            ssq_add_d(&loc_ssq, beta);
            continue;
        }

        for (uint32_t i = 0u; i < C; i++) {
            ln_fz[i] = (z[i] > 0.0) ? (log(z[i]) + ln_phi_z[i]) : -1e30;
        }

        // Wilson two-phase bracket + Michelsen TPD stability check
        double g0_w = 0.0, g1_w = 0.0;
        for (uint32_t i = 0u; i < C; i++) {
            if (z[i] <= 0.0) continue;
            g0_w += z[i] * (K[i] - 1.0);
            g1_w += z[i] * (1.0 - 1.0 / K[i]);
        }
        double Kt[BM_THERMO_MAX_SPECIES];
        int unstable = 0;
        if (tpd_stability_trial(C, z, ln_fz, sqrtA, Bi, job->m_kij, is_pr, K,
                                1, Kt)) {
            unstable = 1;
            for (uint32_t i = 0u; i < C; i++) {
                K[i] = Kt[i];
                lnK[i] = log(K[i]);
            }
        } else if (tpd_stability_trial(C, z, ln_fz, sqrtA, Bi, job->m_kij,
                                       is_pr, K, 0, Kt)) {
            unstable = 1;
            for (uint32_t i = 0u; i < C; i++) {
                K[i] = Kt[i];
                lnK[i] = log(K[i]);
            }
        } else if (g0_w > 0.0 && g1_w < 0.0) {
            unstable = 1;
        }

        if (!unstable) {
            double beta = (g0_w <= 0.0) ? 0.0 : 1.0;
            float bf = (float)beta, zzf = (float)Zz;
            if (!isfinite(bf) || !isfinite(zzf)) loc_flags |= TH_ST_RANGE;
            job->beta_out[b] = bf;
            float *xo = job->x_out + (size_t)b * C;
            float *yo = job->y_out + (size_t)b * C;
            for (uint32_t i = 0u; i < C; i++) {
                xo[i] = (float)z[i];
                yo[i] = (float)z[i];
            }
            if (job->z_l_out != NULL) job->z_l_out[b] = zzf;
            if (job->z_v_out != NULL) job->z_v_out[b] = zzf;
            if (job->fug_err_out != NULL) job->fug_err_out[b] = 0.0f;
            loc_bsum += beta;
            ssq_add_d(&loc_ssq, beta);
            continue;
        }

        // Two-phase flash: safeguarded Rachford-Rice + SS/GDEM
        double beta = 0.5, Zl = Zz, Zv = Zz, fug_err = 0.0;
        int single_phase = 0;
        uint32_t it_used = 0u;
        for (uint32_t i = 0u; i < C; i++) du_prev[i] = 0.0;

        for (uint32_t it = 0u; it < job->max_iters; it++) {
            it_used = it + 1u;
            beta = solve_rachford_rice(C, z, K);
            if (beta <= 0.0) {
                double sy = 0.0;
                for (uint32_t i = 0u; i < C; i++) {
                    x[i] = z[i];
                    y[i] = z[i] * K[i];
                    sy += y[i];
                }
                if (sy > 1e-30) {
                    for (uint32_t i = 0u; i < C; i++) y[i] /= sy;
                } else {
                    for (uint32_t i = 0u; i < C; i++) y[i] = z[i];
                }
            } else if (beta >= 1.0) {
                double sx = 0.0;
                for (uint32_t i = 0u; i < C; i++) {
                    y[i] = z[i];
                    x[i] = z[i] / K[i];
                    sx += x[i];
                }
                if (sx > 1e-30) {
                    for (uint32_t i = 0u; i < C; i++) x[i] /= sx;
                } else {
                    for (uint32_t i = 0u; i < C; i++) x[i] = z[i];
                }
            } else {
                for (uint32_t i = 0u; i < C; i++) {
                    double d = 1.0 + beta * (K[i] - 1.0);
                    if (d < 1e-15) d = 1e-15;
                    x[i] = z[i] / d;
                    y[i] = K[i] * x[i];
                }
            }

            eos_fugacity(C, x, sqrtA, Bi, job->m_kij, is_pr, 0, &Zl, ln_phi_l);
            eos_fugacity(C, y, sqrtA, Bi, job->m_kij, is_pr, 1, &Zv, ln_phi_v);

            double max_r = 0.0, max_lnk = 0.0;
            double du_dot = 0.0, du_norm2 = 0.0;
            double du[BM_THERMO_MAX_SPECIES];
            for (uint32_t i = 0u; i < C; i++) {
                double r = ln_phi_l[i] - ln_phi_v[i] - lnK[i];
                du[i] = r;
                if (z[i] > 1e-12) {
                    double ar = fabs(r);
                    if (ar > max_r) max_r = ar;
                    double ak = fabs(lnK[i]);
                    if (ak > max_lnk) max_lnk = ak;
                    du_dot += r * du_prev[i];
                    du_norm2 += du_prev[i] * du_prev[i];
                }
            }
            fug_err = max_r;
            if (max_lnk < 1e-6 && it >= 5u) {
                single_phase = 1;
                break;
            }
            if (max_r < job->tol && beta > 0.0 && beta < 1.0) break;
            if ((beta <= 0.0 || beta >= 1.0) && max_r < job->tol && it >= 3u) {
                single_phase = 1;
                break;
            }

            double gdem = 0.0;
            if (it >= 5u && (it % 5u) == 0u && du_norm2 > 1e-24 &&
                du_dot > 0.0) {
                double lam = du_dot / du_norm2;
                if (lam > 0.0 && lam < 0.90) gdem = lam / (1.0 - lam);
            }
            for (uint32_t i = 0u; i < C; i++) {
                double step = du[i] * (1.0 + gdem);
                if (step > 4.0) step = 4.0;
                if (step < -4.0) step = -4.0;
                lnK[i] += step;
                if (lnK[i] > 30.0) lnK[i] = 30.0;
                if (lnK[i] < -30.0) lnK[i] = -30.0;
                K[i] = exp(lnK[i]);
                du_prev[i] = du[i];
            }
        }
        if (it_used > loc_max_it) loc_max_it = it_used;

        if (single_phase || beta <= 1e-9 || beta >= 1.0 - 1e-9) {
            beta = (beta >= 0.5) ? 1.0 : 0.0;
            Zl = Zz;
            Zv = Zz;
            fug_err = 0.0;
            for (uint32_t i = 0u; i < C; i++) {
                x[i] = z[i];
                y[i] = z[i];
            }
        } else {
            // Recompute exact consistent (x, y, Zl, Zv, fug_err) from final K
            beta = solve_rachford_rice(C, z, K);
            if (beta <= 1e-9 || beta >= 1.0 - 1e-9) {
                beta = (beta >= 0.5) ? 1.0 : 0.0;
                Zl = Zz;
                Zv = Zz;
                fug_err = 0.0;
                for (uint32_t i = 0u; i < C; i++) {
                    x[i] = z[i];
                    y[i] = z[i];
                }
            } else {
                for (uint32_t i = 0u; i < C; i++) {
                    double d = 1.0 + beta * (K[i] - 1.0);
                    x[i] = z[i] / d;
                    y[i] = K[i] * x[i];
                }
                eos_fugacity(C, x, sqrtA, Bi, job->m_kij, is_pr, 0, &Zl,
                             ln_phi_l);
                eos_fugacity(C, y, sqrtA, Bi, job->m_kij, is_pr, 1, &Zv,
                             ln_phi_v);
                fug_err = 0.0;
                for (uint32_t i = 0u; i < C; i++) {
                    if (z[i] > 1e-12 && x[i] > 1e-30 && y[i] > 1e-30) {
                        double r = fabs((log(x[i]) + ln_phi_l[i]) -
                                        (log(y[i]) + ln_phi_v[i]));
                        if (r > fug_err) fug_err = r;
                    }
                }
            }
        }

        float bf = (float)beta, zlf = (float)Zl, zvf = (float)Zv;
        float fef = (float)fug_err;
        if (!isfinite(bf) || !isfinite(zlf) || !isfinite(zvf) ||
            !isfinite(fef)) {
            loc_flags |= TH_ST_RANGE;
        }
        job->beta_out[b] = bf;
        float *xo = job->x_out + (size_t)b * C;
        float *yo = job->y_out + (size_t)b * C;
        for (uint32_t i = 0u; i < C; i++) {
            float xf = (float)x[i], yf = (float)y[i];
            if (!isfinite(xf) || !isfinite(yf)) loc_flags |= TH_ST_RANGE;
            xo[i] = xf;
            yo[i] = yf;
        }
        if (job->z_l_out != NULL) job->z_l_out[b] = zlf;
        if (job->z_v_out != NULL) job->z_v_out[b] = zvf;
        if (job->fug_err_out != NULL) job->fug_err_out[b] = fef;
        loc_bsum += beta;
        ssq_add_d(&loc_ssq, beta);
    }

    if (loc_flags != 0u) {
        atomic_fetch_or_explicit(&job->status_flags, loc_flags,
                                 memory_order_relaxed);
    }
    job->beta_sum[tid] = loc_bsum;
    job->max_it_used[tid] = loc_max_it;
    job->ssq[tid] = loc_ssq;
}

TH_HIDDEN bm_status bm_thermo_cpu_vle_range(
    const float *tc, const float *pc, const float *omega, const float *kij,
    const float *temp, const float *pres, const float *z_feed, float *beta_out,
    float *x_out, float *y_out, float *z_l_out, float *z_v_out,
    float *fug_err_out, const bm_thermo_vle_params *params, uint32_t b0,
    uint32_t b1, double *beta_sum_out, uint32_t *iters_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    const uint32_t C = params->n_comp;
    const int is_pr = (params->eos == BM_THERMO_EOS_PR);
    uint32_t sf = scan_f32_pos(tc, C) | scan_f32_pos(pc, C) |
                  scan_f32_finite(omega, C);
    if (kij != NULL) sf |= scan_f32_finite(kij, (size_t)C * C);
    if (sf != 0u) {
        if ((sf & TH_ST_NONFINITE) == 0u) {
            const uint32_t span = b1 - b0;
            sf |= scan_f32_finite(temp + b0, span) |
                  scan_f32_finite(pres + b0, span) |
                  scan_f32_finite(z_feed + (size_t)b0 * C, (size_t)span * C);
        }
        return flags_to_status(sf);
    }

    double m_kij[BM_THERMO_MAX_SPECIES * BM_THERMO_MAX_SPECIES];
    double kappa[BM_THERMO_MAX_SPECIES];
    for (uint32_t i = 0u; i < C; i++) {
        double w = (double)omega[i];
        kappa[i] = is_pr ? (0.37464 + 1.54226 * w - 0.26992 * w * w)
                         : (0.480 + 1.574 * w - 0.176 * w * w);
        for (uint32_t j = 0u; j < C; j++) {
            double k = (kij != NULL) ? (double)kij[(size_t)i * C + j] : 0.0;
            m_kij[(size_t)i * C + j] = 1.0 - k;
        }
    }

    const uint32_t span = b1 - b0;
    const uint32_t parts = resolve_threads(params->threads, span, 4u);
    vle_job job;
    memset(&job, 0, sizeof job);
    job.tc = tc;
    job.pc = pc;
    job.omega = omega;
    job.m_kij = m_kij;
    job.kappa = kappa;
    job.temp = temp;
    job.pres = pres;
    job.z_feed = z_feed;
    job.beta_out = beta_out;
    job.x_out = x_out;
    job.y_out = y_out;
    job.z_l_out = z_l_out;
    job.z_v_out = z_v_out;
    job.fug_err_out = fug_err_out;
    job.b0 = b0;
    job.b1 = b1;
    job.C = C;
    job.max_iters = params->max_iters > 0u ? params->max_iters : 100u;
    job.tol = params->tol > 0.0f ? (double)params->tol : 1e-5;
    job.is_pr = is_pr;
    job.parts = parts;
    atomic_init(&job.status_flags, 0u);

    if (parts <= 1u) vle_worker(&job, 0u);
    else bm_sme_pool_run(vle_worker, &job, parts);

    uint32_t stf = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (stf != 0u) return flags_to_status(stf);

    double bsum = 0.0;
    uint32_t mit = 0u;
    th_ssq_d merged = {0.0, 0.0, 0.0};
    for (uint32_t t = 0u; t < parts; t++) {
        bsum += job.beta_sum[t];
        if (job.max_it_used[t] > mit) mit = job.max_it_used[t];
        ssq_merge_d(&merged, &job.ssq[t]);
    }
    if (beta_sum_out != NULL) *beta_sum_out = bsum;
    if (iters_out != NULL) *iters_out = mit;
    if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
    if (peak_out != NULL) *peak_out = merged.peak;
    return BM_OK;
}

bm_status bm_cpu_thermo_vle_flash_f32(
    const float *tc, const float *pc, const float *omega, const float *kij,
    const float *temp, const float *pres, const float *z_feed, float *beta_out,
    float *x_out, float *y_out, float *z_l_out, float *z_v_out,
    float *fug_err_out, const bm_thermo_vle_params *params,
    bm_thermo_info *info)
{
    bm_status st = bm_thermo_vle_params_check(params);
    if (st != BM_OK) return st;
    if (tc == NULL || pc == NULL || omega == NULL || temp == NULL ||
        pres == NULL || z_feed == NULL || beta_out == NULL || x_out == NULL ||
        y_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, C = params->n_comp;
    const size_t b4 = (size_t)B * 4u, bc4 = (size_t)B * C * 4u;
    const size_t c4 = (size_t)C * 4u, cc4 = (size_t)C * C * 4u;
    th_ptr_range outs[6] = {
        {beta_out, b4},
        {x_out, bc4},
        {y_out, bc4},
        {z_l_out, z_l_out != NULL ? b4 : 0u},
        {z_v_out, z_v_out != NULL ? b4 : 0u},
        {fug_err_out, fug_err_out != NULL ? b4 : 0u},
    };
    th_ptr_range ins[7] = {
        {tc, c4}, {pc, c4}, {omega, c4}, {kij, kij != NULL ? cc4 : 0u},
        {temp, b4}, {pres, b4}, {z_feed, bc4},
    };
    if (check_cpu_overlaps(outs, 6u, ins, 7u)) return BM_ERR_ARG;

    double bsum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t mit = 0u;
    st = bm_thermo_cpu_vle_range(tc, pc, omega, kij, temp, pres, z_feed,
                                 beta_out, x_out, y_out, z_l_out, z_v_out,
                                 fug_err_out, params, 0u, B, &bsum, &mit, &sc,
                                 &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = mit;
        info->total_value = bsum;
        th_ssq_d sq = {sc, ss, pk};
        info->output_rms = ssq_rms_d(&sq, B);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shared NASA-7 & Compact Reaction Representation (Pillars 2, 3, 5)
// ---------------------------------------------------------------------------

typedef struct th_rxn_compact {
    uint32_t rtype;
    uint32_t n_fwd;
    uint32_t n_rev;
    uint32_t n_net;
    uint8_t fwd_sp[BM_THERMO_MAX_SPECIES];
    uint8_t rev_sp[BM_THERMO_MAX_SPECIES];
    uint8_t net_sp[BM_THERMO_MAX_SPECIES];
    double fwd_nu[BM_THERMO_MAX_SPECIES];
    double rev_nu[BM_THERMO_MAX_SPECIES];
    double net_nu[BM_THERMO_MAX_SPECIES];
    double sum_net_nu;
    double lnA, b, Ta;
    double lnA0, b0, Ta0;
    double a_troe, T3, T1, T2;
    int has_troe;
    double tb_eff[BM_THERMO_MAX_SPECIES];
} th_rxn_compact;

static inline void eval_nasa7_one(const float *n7, double T, double *cp_r,
                                  double *h_rt, double *s_r, double *g_rt,
                                  double *dcp_dt_r)
{
    const float *a = (T <= (double)n7[0]) ? (n7 + 1) : (n7 + 8);
    double a0 = (double)a[0], a1 = (double)a[1], a2 = (double)a[2];
    double a3 = (double)a[3], a4 = (double)a[4], a5 = (double)a[5];
    double a6 = (double)a[6];
    double cp = (((a4 * T + a3) * T + a2) * T + a1) * T + a0;
    double h = ((((a4 * 0.2 * T + a3 * 0.25) * T + a2 / 3.0) * T + a1 * 0.5) *
                    T +
                a0) +
               a5 / T;
    double s = (((a4 * 0.25 * T + a3 / 3.0) * T + a2 * 0.5) * T + a1) * T +
               a0 * log(T) + a6;
    if (cp_r != NULL) *cp_r = cp;
    if (h_rt != NULL) *h_rt = h;
    if (s_r != NULL) *s_r = s;
    if (g_rt != NULL) *g_rt = h - s;
    if (dcp_dt_r != NULL) {
        *dcp_dt_r = ((4.0 * a4 * T + 3.0 * a3) * T + 2.0 * a2) * T + a1;
    }
}

static uint32_t build_compact_rxns(uint32_t K, uint32_t R, const float *nasa7,
                                   const float *mw, const float *nu_fwd,
                                   const float *nu_rev, const float *arrh,
                                   const uint32_t *rxn_type,
                                   const float *tb_eff, const float *arrh_low,
                                   const float *troe, th_rxn_compact *out)
{
    uint32_t sf = scan_f32_finite(nasa7, (size_t)K * BM_THERMO_NASA7_STRIDE) |
                  scan_f32_pos(mw, K) |
                  scan_f32_nonneg(nu_fwd, (size_t)R * K) |
                  scan_f32_nonneg(nu_rev, (size_t)R * K) |
                  scan_f32_finite(arrh, (size_t)R * 3u);
    if (tb_eff != NULL) sf |= scan_f32_nonneg(tb_eff, (size_t)R * K);
    if (arrh_low != NULL) sf |= scan_f32_finite(arrh_low, (size_t)R * 3u);
    if (troe != NULL) sf |= scan_f32_finite(troe, (size_t)R * 4u);
    if (sf != 0u) return sf;

    for (uint32_t k = 0u; k < K; k++) {
        if (!(nasa7[(size_t)k * BM_THERMO_NASA7_STRIDE] > 0.0f)) {
            return TH_ST_RANGE;
        }
    }

    for (uint32_t r = 0u; r < R; r++) {
        uint32_t rt = rxn_type != NULL ? rxn_type[r] : BM_THERMO_RXN_ELEM;
        if (rt > BM_THERMO_RXN_TROE) return TH_ST_RANGE;
        float A = arrh[(size_t)r * 3u + 0u];
        if (!(A > 0.0f)) return TH_ST_RANGE;
        th_rxn_compact *rc = &out[r];
        memset(rc, 0, sizeof *rc);
        rc->rtype = rt;
        rc->lnA = log((double)A);
        rc->b = (double)arrh[(size_t)r * 3u + 1u];
        rc->Ta = (double)arrh[(size_t)r * 3u + 2u];
        if (rt == BM_THERMO_RXN_TROE) {
            if (arrh_low == NULL) return TH_ST_RANGE;
            float A0 = arrh_low[(size_t)r * 3u + 0u];
            if (!(A0 > 0.0f)) return TH_ST_RANGE;
            rc->lnA0 = log((double)A0);
            rc->b0 = (double)arrh_low[(size_t)r * 3u + 1u];
            rc->Ta0 = (double)arrh_low[(size_t)r * 3u + 2u];
            if (troe != NULL) {
                double at = (double)troe[(size_t)r * 4u + 0u];
                double t3 = (double)troe[(size_t)r * 4u + 1u];
                double t1 = (double)troe[(size_t)r * 4u + 2u];
                double t2 = (double)troe[(size_t)r * 4u + 3u];
                if (t3 < 0.0 || t1 < 0.0 || t2 < 0.0) return TH_ST_RANGE;
                if (t3 > 0.0 && t1 > 0.0) {
                    rc->has_troe = 1;
                    rc->a_troe = at;
                    rc->T3 = t3;
                    rc->T1 = t1;
                    rc->T2 = t2;
                }
            }
        }
        double snet = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            double nf = (double)nu_fwd[(size_t)r * K + k];
            double nr = (double)nu_rev[(size_t)r * K + k];
            if (nf > 0.0) {
                rc->fwd_sp[rc->n_fwd] = (uint8_t)k;
                rc->fwd_nu[rc->n_fwd] = nf;
                rc->n_fwd++;
            }
            if (nr > 0.0) {
                rc->rev_sp[rc->n_rev] = (uint8_t)k;
                rc->rev_nu[rc->n_rev] = nr;
                rc->n_rev++;
            }
            double dn = nr - nf;
            if (dn != 0.0) {
                rc->net_sp[rc->n_net] = (uint8_t)k;
                rc->net_nu[rc->n_net] = dn;
                rc->n_net++;
                snet += dn;
            }
            rc->tb_eff[k] =
                (tb_eff != NULL) ? (double)tb_eff[(size_t)r * K + k] : 1.0;
        }
        rc->sum_net_nu = snet;
    }
    return 0u;
}

static inline double pow_stoich(double c, double nu)
{
    if (nu == 1.0) return c;
    if (nu == 2.0) return c * c;
    if (nu == 3.0) return c * c * c;
    if (c <= 0.0) return 0.0;
    return pow(c, nu);
}

static inline double eval_rxn_kf(const th_rxn_compact *rc, double T,
                                 double lnT, double M_tb, double *dkf_dT_ratio)
{
    double ln_kinf = rc->lnA + rc->b * lnT - rc->Ta / T;
    if (ln_kinf > 200.0) ln_kinf = 200.0;
    if (ln_kinf < -300.0) ln_kinf = -300.0;
    double kinf = exp(ln_kinf);
    double dln_kinf_dT = rc->b / T + rc->Ta / (T * T);
    if (rc->rtype == BM_THERMO_RXN_ELEM) {
        if (dkf_dT_ratio != NULL) *dkf_dT_ratio = dln_kinf_dT;
        return kinf;
    }
    if (rc->rtype == BM_THERMO_RXN_THREE_BODY) {
        if (dkf_dT_ratio != NULL) *dkf_dT_ratio = dln_kinf_dT;
        return kinf * M_tb;
    }
    // Troe / Lindemann falloff
    double ln_k0 = rc->lnA0 + rc->b0 * lnT - rc->Ta0 / T;
    if (ln_k0 > 200.0) ln_k0 = 200.0;
    if (ln_k0 < -300.0) ln_k0 = -300.0;
    double k0 = exp(ln_k0);
    double dln_k0_dT = rc->b0 / T + rc->Ta0 / (T * T);
    double Pr = (kinf > 0.0) ? ((k0 * M_tb) / kinf) : 0.0;
    double lind = Pr / (1.0 + Pr);
    double F = 1.0;
    if (rc->has_troe && Pr > 0.0) {
        double Fc = (1.0 - rc->a_troe) * exp(-T / rc->T3) +
                    rc->a_troe * exp(-T / rc->T1) +
                    (rc->T2 > 0.0 ? exp(-rc->T2 / T) : 0.0);
        if (Fc < 1e-30) Fc = 1e-30;
        double logFc = log(Fc) * TH_INV_LN10;
        double c = -0.4 - 0.67 * logFc;
        double n = 0.75 - 1.27 * logFc;
        double logPr = log(Pr > 1e-30 ? Pr : 1e-30) * TH_INV_LN10;
        double x = logPr + c;
        double den = n - 0.14 * x;
        double ratio = (fabs(den) > 1e-12) ? (x / den) : 0.0;
        double logF = logFc / (1.0 + ratio * ratio);
        F = exp(logF * TH_LN10);
    }
    if (dkf_dT_ratio != NULL) {
        // Leading Lindemann derivative wrt T (accurate for Jacobian)
        *dkf_dT_ratio = (dln_k0_dT + Pr * dln_kinf_dT) / (1.0 + Pr);
    }
    return kinf * lind * F;
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched NASA-7 Thermochemistry & Arrhenius/Troe Chemical Rates
// ---------------------------------------------------------------------------

typedef struct chem_job {
    const float *nasa7, *mw;
    const th_rxn_compact *rxns;
    const float *temp, *pres, *y_mass;
    float *wdot_out, *cp_out, *h_out, *s_out, *g_out, *qdot_out;
    uint32_t b0, b1, K, R, parts;
    double p_ref;
    _Atomic uint32_t status_flags;
    double sum_abs_wdot[BM_SME_MAX_THREADS];
    th_ssq_d ssq[BM_SME_MAX_THREADS];
} chem_job;

static TH_NOINLINE void chem_worker(void *vctx, uint32_t tid)
{
    chem_job *job = (chem_job *)vctx;
    const uint32_t span = job->b1 - job->b0;
    const uint32_t s0 = job->b0 + (uint32_t)(((uint64_t)span * tid) / job->parts);
    const uint32_t s1 =
        job->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->parts);
    const uint32_t K = job->K, R = job->R;
    uint32_t loc_flags = 0u;
    double loc_sum = 0.0;
    th_ssq_d loc_ssq = {0.0, 0.0, 0.0};

    double g_rt[BM_THERMO_MAX_SPECIES];
    double C_mol[BM_THERMO_MAX_SPECIES];
    double wdot[BM_THERMO_MAX_SPECIES];

    for (uint32_t b = s0; b < s1; b++) {
        float Tf = job->temp[b], Pf = job->pres[b];
        uint32_t row_f = 0u;
        if (!isfinite(Tf) || !isfinite(Pf)) row_f |= TH_ST_NONFINITE;
        else if (!(Tf > 0.0f) || !(Pf > 0.0f)) row_f |= TH_ST_RANGE;
        const float *yb = job->y_mass + (size_t)b * K;
        double sum_yw = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            float yk = yb[k];
            if (!isfinite(yk)) row_f |= TH_ST_NONFINITE;
            else if (yk < 0.0f) row_f |= TH_ST_RANGE;
            else sum_yw += (double)yk / (double)job->mw[k];
        }
        if (row_f != 0u) {
            loc_flags |= row_f;
            continue;
        }
        if (!(sum_yw > 0.0)) {
            loc_flags |= TH_ST_RANGE;
            continue;
        }

        const double T = (double)Tf, P = (double)Pf;
        const double lnT = log(T);
        const double c_tot = P / (TH_RU * T);
        const double inv_sum_yw = 1.0 / sum_yw;
        for (uint32_t k = 0u; k < K; k++) {
            C_mol[k] = c_tot * (((double)yb[k] / (double)job->mw[k]) * inv_sum_yw);
            double cp, h, s, g;
            eval_nasa7_one(job->nasa7 + (size_t)k * BM_THERMO_NASA7_STRIDE, T,
                           &cp, &h, &s, &g, NULL);
            g_rt[k] = g;
            if (job->cp_out != NULL) {
                float v = (float)cp;
                if (!isfinite(v)) loc_flags |= TH_ST_RANGE;
                job->cp_out[(size_t)b * K + k] = v;
            }
            if (job->h_out != NULL) {
                float v = (float)h;
                if (!isfinite(v)) loc_flags |= TH_ST_RANGE;
                job->h_out[(size_t)b * K + k] = v;
            }
            if (job->s_out != NULL) {
                float v = (float)s;
                if (!isfinite(v)) loc_flags |= TH_ST_RANGE;
                job->s_out[(size_t)b * K + k] = v;
            }
            if (job->g_out != NULL) {
                float v = (float)g;
                if (!isfinite(v)) loc_flags |= TH_ST_RANGE;
                job->g_out[(size_t)b * K + k] = v;
            }
            wdot[k] = 0.0;
        }

        const double ln_c_ref = log(job->p_ref / (TH_RU * T));
        float *qo =
            (job->qdot_out != NULL) ? (job->qdot_out + (size_t)b * R) : NULL;

        for (uint32_t r = 0u; r < R; r++) {
            const th_rxn_compact *rc = &job->rxns[r];
            double M_tb = 1.0;
            if (rc->rtype != BM_THERMO_RXN_ELEM) {
                M_tb = 0.0;
                for (uint32_t k = 0u; k < K; k++) M_tb += rc->tb_eff[k] * C_mol[k];
            }
            double kf = eval_rxn_kf(rc, T, lnT, M_tb, NULL);
            double dg = 0.0;
            for (uint32_t i = 0u; i < rc->n_net; i++) {
                dg += rc->net_nu[i] * g_rt[rc->net_sp[i]];
            }
            double ln_inv_kc = dg - rc->sum_net_nu * ln_c_ref;
            if (ln_inv_kc > 300.0) ln_inv_kc = 300.0;
            if (ln_inv_kc < -300.0) ln_inv_kc = -300.0;
            double inv_kc = exp(ln_inv_kc);

            double pf = 1.0;
            for (uint32_t i = 0u; i < rc->n_fwd; i++) {
                pf *= pow_stoich(C_mol[rc->fwd_sp[i]], rc->fwd_nu[i]);
            }
            double pr = 1.0;
            for (uint32_t i = 0u; i < rc->n_rev; i++) {
                pr *= pow_stoich(C_mol[rc->rev_sp[i]], rc->rev_nu[i]);
            }
            double qf = kf * pf;
            double qb = (kf * inv_kc) * pr;
            double qr;
            if (qf > 0.0 && qb > 0.0) {
                double lrat = log(qb / qf);
                qr = (fabs(lrat) < 1e-2) ? (-qf * expm1(lrat)) : (qf - qb);
            } else {
                qr = qf - qb;
            }
            if (!isfinite(qr)) {
                loc_flags |= TH_ST_RANGE;
                qr = 0.0;
            }
            if (qo != NULL) qo[r] = (float)qr;
            for (uint32_t i = 0u; i < rc->n_net; i++) {
                wdot[rc->net_sp[i]] += rc->net_nu[i] * qr;
            }
        }

        float *wo = job->wdot_out + (size_t)b * K;
        for (uint32_t k = 0u; k < K; k++) {
            float wf = (float)wdot[k];
            if (!isfinite(wf)) loc_flags |= TH_ST_RANGE;
            wo[k] = wf;
            loc_sum += fabs(wdot[k]);
            ssq_add_d(&loc_ssq, wdot[k]);
        }
    }

    if (loc_flags != 0u) {
        atomic_fetch_or_explicit(&job->status_flags, loc_flags,
                                 memory_order_relaxed);
    }
    job->sum_abs_wdot[tid] = loc_sum;
    job->ssq[tid] = loc_ssq;
}

TH_HIDDEN bm_status bm_thermo_cpu_chem_range(
    const float *nasa7, const float *mw, const float *nu_fwd,
    const float *nu_rev, const float *arrh, const uint32_t *rxn_type,
    const float *tb_eff, const float *arrh_low, const float *troe,
    const float *temp, const float *pres, const float *y_mass, float *wdot_out,
    float *cp_out, float *h_out, float *s_out, float *g_out, float *qdot_out,
    const bm_thermo_chem_params *params, uint32_t b0, uint32_t b1,
    double *sum_abs_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out)
{
    const uint32_t K = params->n_species, R = params->n_rxns;
    int rxn_slot = -1;
    th_rxn_compact *rxns = (th_rxn_compact *)th_scratch_alloc(
        (size_t)R * sizeof(th_rxn_compact), &rxn_slot);
    if (rxns == NULL) return BM_ERR_MEMORY;

    uint32_t sf = build_compact_rxns(K, R, nasa7, mw, nu_fwd, nu_rev, arrh,
                                     rxn_type, tb_eff, arrh_low, troe, rxns);
    if (sf != 0u) {
        th_scratch_free(rxns, rxn_slot);
        if ((sf & TH_ST_NONFINITE) == 0u) {
            const uint32_t span = b1 - b0;
            sf |= scan_f32_finite(temp + b0, span) |
                  scan_f32_finite(pres + b0, span) |
                  scan_f32_finite(y_mass + (size_t)b0 * K, (size_t)span * K);
        }
        return flags_to_status(sf);
    }

    const uint32_t span = b1 - b0;
    const uint32_t parts = resolve_threads(params->threads, span, 8u);
    chem_job job;
    memset(&job, 0, sizeof job);
    job.nasa7 = nasa7;
    job.mw = mw;
    job.rxns = rxns;
    job.temp = temp;
    job.pres = pres;
    job.y_mass = y_mass;
    job.wdot_out = wdot_out;
    job.cp_out = cp_out;
    job.h_out = h_out;
    job.s_out = s_out;
    job.g_out = g_out;
    job.qdot_out = qdot_out;
    job.b0 = b0;
    job.b1 = b1;
    job.K = K;
    job.R = R;
    job.parts = parts;
    job.p_ref = params->p_ref > 0.0f ? (double)params->p_ref : TH_PREF_DEFAULT;
    atomic_init(&job.status_flags, 0u);

    if (parts <= 1u) chem_worker(&job, 0u);
    else bm_sme_pool_run(chem_worker, &job, parts);

    th_scratch_free(rxns, rxn_slot);

    uint32_t stf = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (stf != 0u) return flags_to_status(stf);

    double tot = 0.0;
    th_ssq_d merged = {0.0, 0.0, 0.0};
    for (uint32_t t = 0u; t < parts; t++) {
        tot += job.sum_abs_wdot[t];
        ssq_merge_d(&merged, &job.ssq[t]);
    }
    if (sum_abs_out != NULL) *sum_abs_out = tot;
    if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
    if (peak_out != NULL) *peak_out = merged.peak;
    return BM_OK;
}

bm_status bm_cpu_thermo_chem_rates_f32(
    const float *nasa7, const float *mw, const float *nu_fwd,
    const float *nu_rev, const float *arrh, const uint32_t *rxn_type,
    const float *tb_eff, const float *arrh_low, const float *troe,
    const float *temp, const float *pres, const float *y_mass, float *wdot_out,
    float *cp_out, float *h_out, float *s_out, float *g_out, float *qdot_out,
    const bm_thermo_chem_params *params, bm_thermo_info *info)
{
    bm_status st = bm_thermo_chem_params_check(params);
    if (st != BM_OK) return st;
    if (nasa7 == NULL || mw == NULL || nu_fwd == NULL || nu_rev == NULL ||
        arrh == NULL || temp == NULL || pres == NULL || y_mass == NULL ||
        wdot_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, K = params->n_species, R = params->n_rxns;
    const size_t bk4 = (size_t)B * K * 4u, br4 = (size_t)B * R * 4u;
    const size_t b4 = (size_t)B * 4u, rk4 = (size_t)R * K * 4u;
    th_ptr_range outs[6] = {
        {wdot_out, bk4},
        {cp_out, cp_out != NULL ? bk4 : 0u},
        {h_out, h_out != NULL ? bk4 : 0u},
        {s_out, s_out != NULL ? bk4 : 0u},
        {g_out, g_out != NULL ? bk4 : 0u},
        {qdot_out, qdot_out != NULL ? br4 : 0u},
    };
    th_ptr_range ins[12] = {
        {nasa7, (size_t)K * BM_THERMO_NASA7_STRIDE * 4u},
        {mw, (size_t)K * 4u},
        {nu_fwd, rk4},
        {nu_rev, rk4},
        {arrh, (size_t)R * 3u * 4u},
        {rxn_type, rxn_type != NULL ? (size_t)R * 4u : 0u},
        {tb_eff, tb_eff != NULL ? rk4 : 0u},
        {arrh_low, arrh_low != NULL ? (size_t)R * 3u * 4u : 0u},
        {troe, troe != NULL ? (size_t)R * 4u * 4u : 0u},
        {temp, b4},
        {pres, b4},
        {y_mass, bk4},
    };
    if (check_cpu_overlaps(outs, 6u, ins, 12u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_thermo_cpu_chem_range(nasa7, mw, nu_fwd, nu_rev, arrh, rxn_type,
                                  tb_eff, arrh_low, troe, temp, pres, y_mass,
                                  wdot_out, cp_out, h_out, s_out, g_out,
                                  qdot_out, params, 0u, B, &tot, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->total_value = tot;
        th_ssq_d sq = {sc, ss, pk};
        info->output_rms = ssq_rms_d(&sq, (uint64_t)B * K);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Stiff 0D Implicit Rosenbrock-2 Autoignition Reactor Integrator
// ---------------------------------------------------------------------------

static void reactor_eval_rhs_jac(uint32_t K, uint32_t R, const float *nasa7,
                                 const float *mw, const th_rxn_compact *rxns,
                                 double p_ref, int const_v, double P_or_rho0,
                                 const double *y_st, double *rhs, double *jac)
{
    const uint32_t M = K + 1u;
    const double T = y_st[K] > 50.0 ? y_st[K] : 50.0;
    const double lnT = log(T);

    double inv_mw[BM_THERMO_MAX_SPECIES];
    double y_pos[BM_THERMO_MAX_SPECIES];
    double sum_yw = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        inv_mw[k] = 1.0 / (double)mw[k];
        y_pos[k] = y_st[k] > 0.0 ? y_st[k] : 0.0;
        sum_yw += y_pos[k] * inv_mw[k];
    }
    if (!(sum_yw > 1e-30)) sum_yw = 1e-30;
    const double Wbar = 1.0 / sum_yw;
    double rho, P;
    if (const_v) {
        rho = P_or_rho0;
        P = rho * TH_RU * T * sum_yw;
    } else {
        P = P_or_rho0;
        rho = P / (TH_RU * T * sum_yw);
    }

    double C_mol[BM_THERMO_MAX_SPECIES];
    double cp_spec[BM_THERMO_MAX_SPECIES];
    double dcp_spec[BM_THERMO_MAX_SPECIES];
    double e_spec[BM_THERMO_MAX_SPECIES];
    double h_rt[BM_THERMO_MAX_SPECIES];
    double g_rt[BM_THERMO_MAX_SPECIES];
    double cp_mix = 0.0, dcp_mix = 0.0;

    for (uint32_t k = 0u; k < K; k++) {
        C_mol[k] = rho * y_pos[k] * inv_mw[k];
        double cp_r, h_r, s_r, g_r, dcp_r;
        eval_nasa7_one(nasa7 + (size_t)k * BM_THERMO_NASA7_STRIDE, T, &cp_r,
                       &h_r, &s_r, &g_r, &dcp_r);
        h_rt[k] = h_r;
        g_rt[k] = g_r;
        double Ru_W = TH_RU * inv_mw[k];
        if (const_v) {
            cp_spec[k] = (cp_r - 1.0) * Ru_W;
            e_spec[k] = (h_r - 1.0) * Ru_W * T;
        } else {
            cp_spec[k] = cp_r * Ru_W;
            e_spec[k] = h_r * Ru_W * T;
        }
        dcp_spec[k] = dcp_r * Ru_W;
        cp_mix += y_pos[k] * cp_spec[k];
        dcp_mix += y_pos[k] * dcp_spec[k];
    }
    if (!(cp_mix > 1.0)) cp_mix = 1.0;

    double wdot[BM_THERMO_MAX_SPECIES];
    double dw_dC[BM_THERMO_MAX_SPECIES * BM_THERMO_MAX_SPECIES];
    double dw_dT[BM_THERMO_MAX_SPECIES];
    for (uint32_t k = 0u; k < K; k++) {
        wdot[k] = 0.0;
        dw_dT[k] = 0.0;
    }
    if (jac != NULL) {
        memset(dw_dC, 0, (size_t)K * K * sizeof(double));
    }

    const double ln_c_ref = log(p_ref / (TH_RU * T));

    for (uint32_t r = 0u; r < R; r++) {
        const th_rxn_compact *rc = &rxns[r];
        double M_tb = 1.0;
        if (rc->rtype != BM_THERMO_RXN_ELEM) {
            M_tb = 0.0;
            for (uint32_t k = 0u; k < K; k++) M_tb += rc->tb_eff[k] * C_mol[k];
        }
        double dln_kf_dT = 0.0;
        double kf = eval_rxn_kf(rc, T, lnT, M_tb, jac != NULL ? &dln_kf_dT : NULL);

        double dg = 0.0, dh = 0.0;
        for (uint32_t i = 0u; i < rc->n_net; i++) {
            uint8_t sp = rc->net_sp[i];
            dg += rc->net_nu[i] * g_rt[sp];
            dh += rc->net_nu[i] * h_rt[sp];
        }
        double ln_inv_kc = dg - rc->sum_net_nu * ln_c_ref;
        if (ln_inv_kc > 300.0) ln_inv_kc = 300.0;
        if (ln_inv_kc < -300.0) ln_inv_kc = -300.0;
        double inv_kc = exp(ln_inv_kc);

        double pf = 1.0;
        for (uint32_t i = 0u; i < rc->n_fwd; i++) {
            pf *= pow_stoich(C_mol[rc->fwd_sp[i]], rc->fwd_nu[i]);
        }
        double pr = 1.0;
        for (uint32_t i = 0u; i < rc->n_rev; i++) {
            pr *= pow_stoich(C_mol[rc->rev_sp[i]], rc->rev_nu[i]);
        }
        double qf = kf * pf;
        double qb = (kf * inv_kc) * pr;
        double qr = qf - qb;
        for (uint32_t i = 0u; i < rc->n_net; i++) {
            wdot[rc->net_sp[i]] += rc->net_nu[i] * qr;
        }

        if (jac != NULL) {
            // Exact d(inv_kc)/dT / inv_kc = (-dh + sum_net_nu) / T (van 't Hoff)
            double dln_inv_kc_dT = (-dh + rc->sum_net_nu) / T;
            double dqr_dT = qf * dln_kf_dT - qb * (dln_kf_dT + dln_inv_kc_dT);
            for (uint32_t i = 0u; i < rc->n_net; i++) {
                dw_dT[rc->net_sp[i]] += rc->net_nu[i] * dqr_dT;
            }
            // Exact d(qr)/dC_j without dividing by C_j == 0
            for (uint32_t a = 0u; a < rc->n_fwd; a++) {
                uint8_t sp_j = rc->fwd_sp[a];
                double nu_j = rc->fwd_nu[a];
                double prod = kf * nu_j *
                              (nu_j > 1.0 ? pow_stoich(C_mol[sp_j], nu_j - 1.0)
                                          : 1.0);
                for (uint32_t b2 = 0u; b2 < rc->n_fwd; b2++) {
                    if (b2 == a) continue;
                    prod *= pow_stoich(C_mol[rc->fwd_sp[b2]], rc->fwd_nu[b2]);
                }
                for (uint32_t i = 0u; i < rc->n_net; i++) {
                    dw_dC[(size_t)rc->net_sp[i] * K + sp_j] +=
                        rc->net_nu[i] * prod;
                }
            }
            for (uint32_t a = 0u; a < rc->n_rev; a++) {
                uint8_t sp_j = rc->rev_sp[a];
                double nu_j = rc->rev_nu[a];
                double prod = (kf * inv_kc) * nu_j *
                              (nu_j > 1.0 ? pow_stoich(C_mol[sp_j], nu_j - 1.0)
                                          : 1.0);
                for (uint32_t b2 = 0u; b2 < rc->n_rev; b2++) {
                    if (b2 == a) continue;
                    prod *= pow_stoich(C_mol[rc->rev_sp[b2]], rc->rev_nu[b2]);
                }
                for (uint32_t i = 0u; i < rc->n_net; i++) {
                    dw_dC[(size_t)rc->net_sp[i] * K + sp_j] -=
                        rc->net_nu[i] * prod;
                }
            }
            if (rc->rtype == BM_THERMO_RXN_THREE_BODY && M_tb > 1e-30) {
                double q_over_M = qr / M_tb;
                for (uint32_t i = 0u; i < rc->n_net; i++) {
                    double fac = rc->net_nu[i] * q_over_M;
                    double *row = dw_dC + (size_t)rc->net_sp[i] * K;
                    for (uint32_t j = 0u; j < K; j++) row[j] += fac * rc->tb_eff[j];
                }
            }
        }
    }

    const double inv_rho = 1.0 / rho;
    double q_heat = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        double fk = (double)mw[k] * wdot[k] * inv_rho;
        rhs[k] = fk;
        q_heat += e_spec[k] * fk;
    }
    rhs[K] = -q_heat / cp_mix;

    if (jac != NULL) {
        for (uint32_t k = 0u; k < K; k++) {
            double wk_rho = (double)mw[k] * inv_rho;
            double *jrow = jac + (size_t)k * M;
            // dC_m / dY_j = rho/W_m delta_{mj} - (const_p ? C_m * Wbar / W_j : 0)
            double sum_dw_C = 0.0;
            if (!const_v) {
                for (uint32_t m = 0u; m < K; m++) {
                    sum_dw_C += dw_dC[(size_t)k * K + m] * C_mol[m];
                }
            }
            for (uint32_t j = 0u; j < K; j++) {
                double dw_dYj = dw_dC[(size_t)k * K + j] * (rho * inv_mw[j]);
                if (!const_v) {
                    dw_dYj -= sum_dw_C * (Wbar * inv_mw[j]);
                    // Plus d(1/rho)/dY_j * W_k * wdot_k = (Wbar/W_j) * rhs[k]
                    jrow[j] = wk_rho * dw_dYj + rhs[k] * (Wbar * inv_mw[j]);
                } else {
                    jrow[j] = wk_rho * dw_dYj;
                }
            }
            double dw_dTk = dw_dT[k];
            if (!const_v) {
                dw_dTk -= sum_dw_C / T;
                jrow[K] = wk_rho * dw_dTk + rhs[k] / T;
            } else {
                jrow[K] = wk_rho * dw_dTk;
            }
        }
        // Row K: d(dT/dt)/dY_j and d(dT/dt)/dT
        double *trow = jac + (size_t)K * M;
        const double inv_cp = 1.0 / cp_mix;
        for (uint32_t j = 0u; j < K; j++) {
            double sum = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                sum += e_spec[k] * jac[(size_t)k * M + j];
            }
            trow[j] = (-sum - rhs[K] * cp_spec[j]) * inv_cp;
        }
        double sumT = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            sumT += cp_spec[k] * rhs[k] + e_spec[k] * jac[(size_t)k * M + K];
        }
        trow[K] = (-sumT - rhs[K] * dcp_mix) * inv_cp;
    }
}

static int lu_factor_small(uint32_t n, double *A, uint32_t *piv)
{
    for (uint32_t i = 0u; i < n; i++) piv[i] = i;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t p = k;
        double mx = fabs(A[(size_t)k * n + k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            double v = fabs(A[(size_t)i * n + k]);
            if (v > mx) {
                mx = v;
                p = i;
            }
        }
        if (!(mx > 1e-30) || !isfinite(mx)) return 0;
        if (p != k) {
            uint32_t tp = piv[k];
            piv[k] = piv[p];
            piv[p] = tp;
            double *rk = A + (size_t)k * n;
            double *rp = A + (size_t)p * n;
            for (uint32_t j = 0u; j < n; j++) {
                double t = rk[j];
                rk[j] = rp[j];
                rp[j] = t;
            }
        }
        double inv_akk = 1.0 / A[(size_t)k * n + k];
        for (uint32_t i = k + 1u; i < n; i++) {
            double factor = A[(size_t)i * n + k] * inv_akk;
            A[(size_t)i * n + k] = factor;
            double *ri = A + (size_t)i * n;
            const double *rk = A + (size_t)k * n;
            for (uint32_t j = k + 1u; j < n; j++) ri[j] -= factor * rk[j];
        }
    }
    return 1;
}

static void lu_solve_small(uint32_t n, const double *LU, const uint32_t *piv,
                           const double *b, double *x)
{
    for (uint32_t i = 0u; i < n; i++) {
        double sum = b[piv[i]];
        const double *ri = LU + (size_t)i * n;
        for (uint32_t j = 0u; j < i; j++) sum -= ri[j] * x[j];
        x[i] = sum;
    }
    for (uint32_t ii = n; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        double sum = x[i];
        const double *ri = LU + (size_t)i * n;
        for (uint32_t j = i + 1u; j < n; j++) sum -= ri[j] * x[j];
        x[i] = sum / ri[i];
    }
}

static double eval_mix_energy(uint32_t K, const float *nasa7, const float *mw,
                              const double *y, double T, int const_v,
                              double *cp_out)
{
    double E = 0.0, cp = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        double cp_r, h_r;
        eval_nasa7_one(nasa7 + (size_t)k * BM_THERMO_NASA7_STRIDE, T, &cp_r,
                       &h_r, NULL, NULL, NULL);
        double Ru_W = TH_RU / (double)mw[k];
        if (const_v) {
            E += y[k] * (h_r - 1.0) * Ru_W * T;
            cp += y[k] * (cp_r - 1.0) * Ru_W;
        } else {
            E += y[k] * h_r * Ru_W * T;
            cp += y[k] * cp_r * Ru_W;
        }
    }
    if (cp_out != NULL) *cp_out = cp;
    return E;
}

typedef struct reactor_job {
    const float *nasa7, *mw;
    const th_rxn_compact *rxns;
    const float *temp_in, *pres_in, *y_in;
    float *temp_out, *pres_out, *y_out, *h_err_out;
    uint32_t b0, b1, K, R, n_sub, parts;
    int const_v, adaptive;
    double dt, p_ref;
    _Atomic uint32_t status_flags;
    double temp_sum[BM_SME_MAX_THREADS];
    uint32_t max_steps_used[BM_SME_MAX_THREADS];
    th_ssq_d ssq[BM_SME_MAX_THREADS];
} reactor_job;

static TH_NOINLINE void reactor_worker(void *vctx, uint32_t tid)
{
    reactor_job *job = (reactor_job *)vctx;
    const uint32_t span = job->b1 - job->b0;
    const uint32_t s0 = job->b0 + (uint32_t)(((uint64_t)span * tid) / job->parts);
    const uint32_t s1 =
        job->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->parts);
    const uint32_t K = job->K, R = job->R, M = K + 1u;
    const int const_v = job->const_v;
    uint32_t loc_flags = 0u;
    uint32_t loc_max_st = 0u;
    double loc_tsum = 0.0;
    th_ssq_d loc_ssq = {0.0, 0.0, 0.0};

    int ws_slot = -1;
    const size_t mat_d = (size_t)M * M;
    double *ws = (double *)th_scratch_alloc(
        (2u * mat_d + 6u * (size_t)M) * sizeof(double), &ws_slot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&job->status_flags, TH_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }
    double *J = ws;
    double *W = ws + mat_d;
    double *y_st = W + mat_d;
    double *y_tmp = y_st + M;
    double *f0 = y_tmp + M;
    double *f1 = f0 + M;
    double *k1 = f1 + M;
    double *k2 = k1 + M;
    uint32_t piv[BM_THERMO_MAX_SPECIES + 1u];

    for (uint32_t b = s0; b < s1; b++) {
        float Tf = job->temp_in[b], Pf = job->pres_in[b];
        uint32_t row_f = 0u;
        if (!isfinite(Tf) || !isfinite(Pf)) row_f |= TH_ST_NONFINITE;
        else if (!(Tf > 0.0f) || !(Pf > 0.0f)) row_f |= TH_ST_RANGE;
        const float *yb = job->y_in + (size_t)b * K;
        double ysum = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            float yk = yb[k];
            if (!isfinite(yk)) row_f |= TH_ST_NONFINITE;
            else if (yk < 0.0f) row_f |= TH_ST_RANGE;
            else {
                y_st[k] = (double)yk;
                ysum += (double)yk;
            }
        }
        if (row_f != 0u) {
            loc_flags |= row_f;
            continue;
        }
        if (!(ysum > 0.0)) {
            loc_flags |= TH_ST_RANGE;
            continue;
        }
        for (uint32_t k = 0u; k < K; k++) y_st[k] /= ysum;
        y_st[K] = (double)Tf;

        double sum_yw0 = 0.0;
        for (uint32_t k = 0u; k < K; k++) sum_yw0 += y_st[k] / (double)job->mw[k];
        double P0 = (double)Pf;
        double rho0 = P0 / (TH_RU * y_st[K] * sum_yw0);
        double P_or_rho0 = const_v ? rho0 : P0;
        double E0 =
            eval_mix_energy(K, job->nasa7, job->mw, y_st, y_st[K], const_v, NULL);

        double h_base = job->dt / (double)job->n_sub;
        double t_cur = 0.0;
        double h = h_base;
        uint32_t steps_done = 0u;
        const uint32_t max_steps = job->adaptive ? (job->n_sub * 16u) : job->n_sub;

        while (steps_done < max_steps) {
            if (!job->adaptive) {
                h = h_base;
            } else {
                double rem = job->dt - t_cur;
                if (rem <= 1e-15 * job->dt) break;
                if (h > rem) h = rem;
            }

            reactor_eval_rhs_jac(K, R, job->nasa7, job->mw, job->rxns,
                                 job->p_ref, const_v, P_or_rho0, y_st, f0, J);
            const double gh = TH_ROS2_GAMMA * h;
            for (uint32_t i = 0u; i < M; i++) {
                for (uint32_t j = 0u; j < M; j++) {
                    W[(size_t)i * M + j] =
                        (i == j ? 1.0 : 0.0) - gh * J[(size_t)i * M + j];
                }
            }
            if (!lu_factor_small(M, W, piv)) {
                loc_flags |= TH_ST_RANGE;
                break;
            }
            lu_solve_small(M, W, piv, f0, k1);

            for (uint32_t i = 0u; i < M; i++) y_tmp[i] = y_st[i] + h * k1[i];
            if (y_tmp[K] < 50.0) y_tmp[K] = 50.0;
            if (y_tmp[K] > 6000.0) y_tmp[K] = 6000.0;
            double yt_sum = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                if (y_tmp[k] < 0.0) y_tmp[k] = 0.0;
                yt_sum += y_tmp[k];
            }
            if (!(yt_sum > 1e-12)) {
                for (uint32_t k = 0u; k < K; k++) y_tmp[k] = y_st[k];
            } else {
                for (uint32_t k = 0u; k < K; k++) y_tmp[k] /= yt_sum;
            }
            reactor_eval_rhs_jac(K, R, job->nasa7, job->mw, job->rxns,
                                 job->p_ref, const_v, P_or_rho0, y_tmp, f1,
                                 NULL);
            for (uint32_t i = 0u; i < M; i++) f1[i] -= 2.0 * k1[i];
            lu_solve_small(M, W, piv, f1, k2);

            double dT_step = h * (1.5 * k1[K] + 0.5 * k2[K]);
            double min_y = 1.0;
            for (uint32_t k = 0u; k < K; k++) {
                double yn = y_st[k] + h * (1.5 * k1[k] + 0.5 * k2[k]);
                if (yn < min_y) min_y = yn;
            }
            if (job->adaptive && steps_done + 1u < max_steps &&
                (fabs(dT_step) > 80.0 || min_y < -1e-6 ||
                 y_st[K] + dT_step < 100.0) &&
                h > 1e-6 * h_base) {
                h *= 0.5;
                continue;
            }

            double y_new_sum = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                double yn = y_st[k] + h * (1.5 * k1[k] + 0.5 * k2[k]);
                if (yn < 0.0) yn = 0.0;
                y_st[k] = yn;
                y_new_sum += yn;
            }
            if (y_new_sum > 1e-30) {
                for (uint32_t k = 0u; k < K; k++) y_st[k] /= y_new_sum;
            }
            y_st[K] += dT_step;
            if (y_st[K] < 50.0) y_st[K] = 50.0;
            if (y_st[K] > 6000.0) y_st[K] = 6000.0;

            // Exact First-Law enthalpy / internal-energy Newton polish on T
            for (int it = 0; it < 3; it++) {
                double cp_c = 1.0;
                double Ec = eval_mix_energy(K, job->nasa7, job->mw, y_st,
                                            y_st[K], const_v, &cp_c);
                if (!(cp_c > 1.0)) break;
                double dT = (E0 - Ec) / cp_c;
                if (dT > 400.0) dT = 400.0;
                if (dT < -400.0) dT = -400.0;
                y_st[K] += dT;
                if (y_st[K] < 50.0) y_st[K] = 50.0;
                if (fabs(dT) < 1e-9 * y_st[K]) break;
            }

            t_cur += h;
            steps_done++;
            if (job->adaptive && fabs(dT_step) < 30.0 && h < h_base) {
                h *= 1.5;
                if (h > h_base) h = h_base;
            }
        }
        if (steps_done > loc_max_st) loc_max_st = steps_done;

        double Ef =
            eval_mix_energy(K, job->nasa7, job->mw, y_st, y_st[K], const_v, NULL);
        double h_err = fabs(Ef - E0) / (fabs(E0) + 1e3);
        double P_fin = P0;
        if (const_v) {
            double sw = 0.0;
            for (uint32_t k = 0u; k < K; k++) sw += y_st[k] / (double)job->mw[k];
            P_fin = rho0 * TH_RU * y_st[K] * sw;
        }

        float tf_out = (float)y_st[K], pf_out = (float)P_fin;
        float he_out = (float)h_err;
        if (!isfinite(tf_out) || !isfinite(pf_out) ||
            (job->h_err_out != NULL && !isfinite(he_out))) {
            loc_flags |= TH_ST_RANGE;
        }
        job->temp_out[b] = tf_out;
        if (job->pres_out != NULL) job->pres_out[b] = pf_out;
        if (job->h_err_out != NULL) job->h_err_out[b] = he_out;
        float *yo = job->y_out + (size_t)b * K;
        for (uint32_t k = 0u; k < K; k++) {
            yo[k] = (float)y_st[k];
            if (!isfinite(yo[k])) loc_flags |= TH_ST_RANGE;
        }
        loc_tsum += y_st[K];
        ssq_add_d(&loc_ssq, y_st[K]);
    }

    th_scratch_free(ws, ws_slot);
    if (loc_flags != 0u) {
        atomic_fetch_or_explicit(&job->status_flags, loc_flags,
                                 memory_order_relaxed);
    }
    job->temp_sum[tid] = loc_tsum;
    job->max_steps_used[tid] = loc_max_st;
    job->ssq[tid] = loc_ssq;
}

TH_HIDDEN bm_status bm_thermo_cpu_reactor_range(
    const float *nasa7, const float *mw, const float *nu_fwd,
    const float *nu_rev, const float *arrh, const uint32_t *rxn_type,
    const float *tb_eff, const float *arrh_low, const float *troe,
    const float *temp_in, const float *pres_in, const float *y_in,
    float *temp_out, float *pres_out, float *y_out, float *h_err_out,
    const bm_thermo_reactor_params *params, uint32_t b0, uint32_t b1,
    double *tsum_out, uint32_t *steps_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    const uint32_t K = params->n_species, R = params->n_rxns;
    int rxn_slot = -1;
    th_rxn_compact *rxns = (th_rxn_compact *)th_scratch_alloc(
        (size_t)R * sizeof(th_rxn_compact), &rxn_slot);
    if (rxns == NULL) return BM_ERR_MEMORY;

    uint32_t sf = build_compact_rxns(K, R, nasa7, mw, nu_fwd, nu_rev, arrh,
                                     rxn_type, tb_eff, arrh_low, troe, rxns);
    if (sf != 0u) {
        th_scratch_free(rxns, rxn_slot);
        if ((sf & TH_ST_NONFINITE) == 0u) {
            const uint32_t span = b1 - b0;
            sf |= scan_f32_finite(temp_in + b0, span) |
                  scan_f32_finite(pres_in + b0, span) |
                  scan_f32_finite(y_in + (size_t)b0 * K, (size_t)span * K);
        }
        return flags_to_status(sf);
    }

    const uint32_t span = b1 - b0;
    const uint32_t parts = resolve_threads(params->threads, span, 2u);
    reactor_job job;
    memset(&job, 0, sizeof job);
    job.nasa7 = nasa7;
    job.mw = mw;
    job.rxns = rxns;
    job.temp_in = temp_in;
    job.pres_in = pres_in;
    job.y_in = y_in;
    job.temp_out = temp_out;
    job.pres_out = pres_out;
    job.y_out = y_out;
    job.h_err_out = h_err_out;
    job.b0 = b0;
    job.b1 = b1;
    job.K = K;
    job.R = R;
    job.n_sub = params->n_sub;
    job.parts = parts;
    job.const_v = (params->mode == BM_THERMO_REACTOR_CONST_V);
    job.adaptive = (params->flags & BM_THERMO_REACTOR_FLAG_ADAPTIVE) != 0u;
    job.dt = (double)params->dt;
    job.p_ref = params->p_ref > 0.0f ? (double)params->p_ref : TH_PREF_DEFAULT;
    atomic_init(&job.status_flags, 0u);

    if (parts <= 1u) reactor_worker(&job, 0u);
    else bm_sme_pool_run(reactor_worker, &job, parts);

    th_scratch_free(rxns, rxn_slot);

    uint32_t stf = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (stf != 0u) return flags_to_status(stf);

    double tsum = 0.0;
    uint32_t mst = 0u;
    th_ssq_d merged = {0.0, 0.0, 0.0};
    for (uint32_t t = 0u; t < parts; t++) {
        tsum += job.temp_sum[t];
        if (job.max_steps_used[t] > mst) mst = job.max_steps_used[t];
        ssq_merge_d(&merged, &job.ssq[t]);
    }
    if (tsum_out != NULL) *tsum_out = tsum;
    if (steps_out != NULL) *steps_out = mst;
    if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
    if (peak_out != NULL) *peak_out = merged.peak;
    return BM_OK;
}

bm_status bm_cpu_thermo_reactor_f32(
    const float *nasa7, const float *mw, const float *nu_fwd,
    const float *nu_rev, const float *arrh, const uint32_t *rxn_type,
    const float *tb_eff, const float *arrh_low, const float *troe,
    const float *temp_in, const float *pres_in, const float *y_in,
    float *temp_out, float *pres_out, float *y_out, float *h_err_out,
    const bm_thermo_reactor_params *params, bm_thermo_info *info)
{
    bm_status st = bm_thermo_reactor_params_check(params);
    if (st != BM_OK) return st;
    if (nasa7 == NULL || mw == NULL || nu_fwd == NULL || nu_rev == NULL ||
        arrh == NULL || temp_in == NULL || pres_in == NULL || y_in == NULL ||
        temp_out == NULL || y_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, K = params->n_species, R = params->n_rxns;
    const size_t bk4 = (size_t)B * K * 4u, b4 = (size_t)B * 4u;
    const size_t rk4 = (size_t)R * K * 4u;
    th_ptr_range outs[4] = {
        {temp_out, b4},
        {pres_out, pres_out != NULL ? b4 : 0u},
        {y_out, bk4},
        {h_err_out, h_err_out != NULL ? b4 : 0u},
    };
    th_ptr_range ins[12] = {
        {nasa7, (size_t)K * BM_THERMO_NASA7_STRIDE * 4u},
        {mw, (size_t)K * 4u},
        {nu_fwd, rk4},
        {nu_rev, rk4},
        {arrh, (size_t)R * 3u * 4u},
        {rxn_type, rxn_type != NULL ? (size_t)R * 4u : 0u},
        {tb_eff, tb_eff != NULL ? rk4 : 0u},
        {arrh_low, arrh_low != NULL ? (size_t)R * 3u * 4u : 0u},
        {troe, troe != NULL ? (size_t)R * 4u * 4u : 0u},
        {temp_in, b4},
        {pres_in, b4},
        {y_in, bk4},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 12u)) return BM_ERR_ARG;

    double tsum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t mst = 0u;
    st = bm_thermo_cpu_reactor_range(
        nasa7, mw, nu_fwd, nu_rev, arrh, rxn_type, tb_eff, arrh_low, troe,
        temp_in, pres_in, y_in, temp_out, pres_out, y_out, h_err_out, params,
        0u, B, &tsum, &mst, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = mst;
        info->total_value = tsum;
        th_ssq_d sq = {sc, ss, pk};
        info->output_rms = ssq_rms_d(&sq, B);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Chapman-Enskog Multi-Component Mixture-Averaged Transport
// ---------------------------------------------------------------------------

static inline double omega22_nja(double Tstar)
{
    if (Tstar < 1e-8) Tstar = 1e-8;
    double p = exp(-0.14874 * log(Tstar));
    double e1 = (Tstar < 800.0) ? exp(-0.77320 * Tstar) : 0.0;
    double e2 = (Tstar < 300.0) ? exp(-2.43787 * Tstar) : 0.0;
    return 1.16145 * p + 0.52487 * e1 + 2.16178 * e2;
}

static inline double omega11_nja(double Tstar)
{
    if (Tstar < 1e-8) Tstar = 1e-8;
    double p = exp(-0.15610 * log(Tstar));
    double e1 = (Tstar < 1200.0) ? exp(-0.47635 * Tstar) : 0.0;
    double e2 = (Tstar < 450.0) ? exp(-1.52996 * Tstar) : 0.0;
    double e3 = (Tstar < 180.0) ? exp(-3.89411 * Tstar) : 0.0;
    return 1.06036 * p + 0.19300 * e1 + 1.03587 * e2 + 1.76474 * e3;
}

typedef struct trans_tables {
    double inv_eps[BM_THERMO_MAX_SPECIES];
    double mu_pref[BM_THERMO_MAX_SPECIES];
    double lam_fac[BM_THERMO_MAX_SPECIES];
    double inv_eps_pair[BM_THERMO_MAX_SPECIES * BM_THERMO_MAX_SPECIES];
    double d_pref_pair[BM_THERMO_MAX_SPECIES * BM_THERMO_MAX_SPECIES];
    double w_phi_fac[BM_THERMO_MAX_SPECIES * BM_THERMO_MAX_SPECIES];
    double w_ratio_q[BM_THERMO_MAX_SPECIES * BM_THERMO_MAX_SPECIES];
} trans_tables;

typedef struct trans_job {
    const trans_tables *tbl;
    const float *mw;
    const float *temp, *pres, *x_mole, *grad_x;
    float *mu_out, *lambda_out, *dkm_out, *dij_out, *flux_out;
    uint32_t b0, b1, K, parts;
    int wassiljewa;
    _Atomic uint32_t status_flags;
    double mu_sum[BM_SME_MAX_THREADS];
    th_ssq_d ssq[BM_SME_MAX_THREADS];
} trans_job;

static TH_NOINLINE void transport_worker(void *vctx, uint32_t tid)
{
    trans_job *job = (trans_job *)vctx;
    const uint32_t span = job->b1 - job->b0;
    const uint32_t s0 = job->b0 + (uint32_t)(((uint64_t)span * tid) / job->parts);
    const uint32_t s1 =
        job->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->parts);
    const uint32_t K = job->K;
    const trans_tables *tbl = job->tbl;
    uint32_t loc_flags = 0u;
    double loc_msum = 0.0;
    th_ssq_d loc_ssq = {0.0, 0.0, 0.0};

    double X[BM_THERMO_MAX_SPECIES], Y[BM_THERMO_MAX_SPECIES];
    double mu_k[BM_THERMO_MAX_SPECIES], sqrt_mu[BM_THERMO_MAX_SPECIES];
    double inv_sqrt_mu[BM_THERMO_MAX_SPECIES];
    double lam_k[BM_THERMO_MAX_SPECIES];
    double D_mat[BM_THERMO_MAX_SPECIES * BM_THERMO_MAX_SPECIES];
    double D_km[BM_THERMO_MAX_SPECIES];
    double gx[BM_THERMO_MAX_SPECIES];

    for (uint32_t b = s0; b < s1; b++) {
        float Tf = job->temp[b], Pf = job->pres[b];
        uint32_t row_f = 0u;
        if (!isfinite(Tf) || !isfinite(Pf)) row_f |= TH_ST_NONFINITE;
        else if (!(Tf > 0.0f) || !(Pf > 0.0f)) row_f |= TH_ST_RANGE;
        const float *xb = job->x_mole + (size_t)b * K;
        double xsum = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            float xk = xb[k];
            if (!isfinite(xk)) row_f |= TH_ST_NONFINITE;
            else if (xk < 0.0f) row_f |= TH_ST_RANGE;
            else {
                X[k] = (double)xk;
                xsum += (double)xk;
            }
        }
        if (job->grad_x != NULL) {
            const float *gb = job->grad_x + (size_t)b * K;
            for (uint32_t k = 0u; k < K; k++) {
                float gk = gb[k];
                if (!isfinite(gk)) row_f |= TH_ST_NONFINITE;
                gx[k] = (double)gk;
            }
        }
        if (row_f != 0u) {
            loc_flags |= row_f;
            continue;
        }
        if (!(xsum > 0.0)) {
            loc_flags |= TH_ST_RANGE;
            continue;
        }
        double inv_xs = 1.0 / xsum;
        double Wbar = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            X[k] *= inv_xs;
            Wbar += X[k] * (double)job->mw[k];
        }
        double inv_Wbar = 1.0 / Wbar;
        for (uint32_t k = 0u; k < K; k++) {
            Y[k] = X[k] * (double)job->mw[k] * inv_Wbar;
        }

        const double T = (double)Tf, P = (double)Pf;
        const double sqrtT = sqrt(T);
        const double T32_over_P = (T * sqrtT) / P;

        for (uint32_t k = 0u; k < K; k++) {
            double om22 = omega22_nja(T * tbl->inv_eps[k]);
            double mk = tbl->mu_pref[k] * sqrtT / om22;
            mu_k[k] = mk;
            sqrt_mu[k] = sqrt(mk);
            inv_sqrt_mu[k] = 1.0 / sqrt_mu[k];
            lam_k[k] = mk * tbl->lam_fac[k];
        }

        // Wilke mixture viscosity and Mathur / Wassiljewa thermal conductivity
        double mu_mix = 0.0;
        double lam_mix = 0.0;
        if (!job->wassiljewa) {
            double s_lin = 0.0, s_inv = 0.0;
            for (uint32_t j = 0u; j < K; j++) {
                double denom = 0.0;
                const double *wf = tbl->w_phi_fac + (size_t)j * K;
                const double *wr = tbl->w_ratio_q + (size_t)j * K;
                double smj = sqrt_mu[j];
                for (uint32_t k = 0u; k < K; k++) {
                    double t = 1.0 + smj * inv_sqrt_mu[k] * wr[k];
                    denom += X[k] * wf[k] * t * t;
                }
                if (X[j] > 0.0 && denom > 0.0) mu_mix += X[j] * mu_k[j] / denom;
                s_lin += X[j] * lam_k[j];
                s_inv += X[j] / lam_k[j];
            }
            lam_mix = 0.5 * (s_lin + 1.0 / s_inv);
        } else {
            for (uint32_t j = 0u; j < K; j++) {
                double denom = 0.0;
                const double *wf = tbl->w_phi_fac + (size_t)j * K;
                const double *wr = tbl->w_ratio_q + (size_t)j * K;
                double smj = sqrt_mu[j];
                for (uint32_t k = 0u; k < K; k++) {
                    double t = 1.0 + smj * inv_sqrt_mu[k] * wr[k];
                    denom += X[k] * wf[k] * t * t;
                }
                if (X[j] > 0.0 && denom > 0.0) {
                    double wj = X[j] / denom;
                    mu_mix += wj * mu_k[j];
                    lam_mix += wj * lam_k[j];
                }
            }
        }

        // Exact symmetric binary diffusion matrix D_jk = D_kj (upper triangle)
        for (uint32_t j = 0u; j < K; j++) {
            for (uint32_t k = j; k < K; k++) {
                size_t idx = (size_t)j * K + k;
                double om11 = omega11_nja(T * tbl->inv_eps_pair[idx]);
                double djk = tbl->d_pref_pair[idx] * T32_over_P / om11;
                if (!isfinite((float)djk) || !((float)djk > 0.0f)) {
                    loc_flags |= TH_ST_RANGE;
                }
                D_mat[idx] = djk;
                D_mat[(size_t)k * K + j] = djk;
            }
        }
        if (job->dij_out != NULL) {
            float *do_b = job->dij_out + (size_t)b * K * K;
            for (uint32_t j = 0u; j < K; j++) {
                for (uint32_t k = j; k < K; k++) {
                    float df = (float)D_mat[(size_t)j * K + k];
                    do_b[(size_t)j * K + k] = df;
                    do_b[(size_t)k * K + j] = df;
                }
            }
        }

        // Cancellation-free Hirschfelder-Curtiss mixture-averaged D_{k,m}
        float *dkmo = job->dkm_out + (size_t)b * K;
        for (uint32_t k = 0u; k < K; k++) {
            double num = 0.0, den = 0.0;
            const double *drow = D_mat + (size_t)k * K;
            for (uint32_t j = 0u; j < K; j++) {
                if (j == k) continue;
                num += X[j] * (double)job->mw[j];
                den += X[j] / drow[j];
            }
            double dkm = (den > 0.0 && num > 0.0) ? (num / (Wbar * den))
                                                  : D_mat[(size_t)k * K + k];
            float dkmf = (float)dkm;
            if (!isfinite(dkmf) || !(dkmf > 0.0f)) loc_flags |= TH_ST_RANGE;
            D_km[k] = dkm;
            dkmo[k] = dkmf;
        }

        // Optional Stefan-Maxwell zero-sum corrected diffusive mass flux
        if (job->flux_out != NULL && job->grad_x != NULL) {
            double rho = (P * Wbar) / (TH_RU * T);
            double jraw[BM_THERMO_MAX_SPECIES];
            double jsum = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                jraw[k] = -rho * ((double)job->mw[k] * inv_Wbar) * D_km[k] * gx[k];
                jsum += jraw[k];
            }
            float *fo = job->flux_out + (size_t)b * K;
            for (uint32_t k = 0u; k < K; k++) {
                float fk = (float)(jraw[k] - Y[k] * jsum);
                if (!isfinite(fk)) loc_flags |= TH_ST_RANGE;
                fo[k] = fk;
            }
        }

        float muf = (float)mu_mix, lamf = (float)lam_mix;
        if (!isfinite(muf) || !isfinite(lamf) || !(muf > 0.0f) ||
            !(lamf > 0.0f)) {
            loc_flags |= TH_ST_RANGE;
        }
        job->mu_out[b] = muf;
        job->lambda_out[b] = lamf;
        loc_msum += mu_mix;
        ssq_add_d(&loc_ssq, mu_mix);
    }

    if (loc_flags != 0u) {
        atomic_fetch_or_explicit(&job->status_flags, loc_flags,
                                 memory_order_relaxed);
    }
    job->mu_sum[tid] = loc_msum;
    job->ssq[tid] = loc_ssq;
}

TH_HIDDEN bm_status bm_thermo_cpu_transport_range(
    const float *mw, const float *sigma, const float *eps_kb,
    const float *cp_over_r, const float *temp, const float *pres,
    const float *x_mole, const float *grad_x, float *mu_out, float *lambda_out,
    float *dkm_out, float *dij_out, float *flux_out,
    const bm_thermo_transport_params *params, uint32_t b0, uint32_t b1,
    double *mu_sum_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out)
{
    const uint32_t K = params->n_species;
    uint32_t sf = scan_f32_pos(mw, K) | scan_f32_pos(sigma, K) |
                  scan_f32_pos(eps_kb, K);
    if (cp_over_r != NULL) {
        sf |= scan_f32_finite(cp_over_r, K);
        if (sf == 0u) {
            for (uint32_t k = 0u; k < K; k++) {
                if (cp_over_r[k] < 1.5f) {
                    sf |= TH_ST_RANGE;
                    break;
                }
            }
        }
    }
    if (sf != 0u) {
        if ((sf & TH_ST_NONFINITE) == 0u) {
            const uint32_t span = b1 - b0;
            sf |= scan_f32_finite(temp + b0, span) |
                  scan_f32_finite(pres + b0, span) |
                  scan_f32_finite(x_mole + (size_t)b0 * K, (size_t)span * K);
            if (grad_x != NULL) {
                sf |= scan_f32_finite(grad_x + (size_t)b0 * K, (size_t)span * K);
            }
        }
        return flags_to_status(sf);
    }

    trans_tables tbl;
    memset(&tbl, 0, sizeof tbl);
    const double inv_sqrt8 = 1.0 / sqrt(8.0);
    for (uint32_t j = 0u; j < K; j++) {
        double wj = (double)mw[j], sj = (double)sigma[j], ej = (double)eps_kb[j];
        double cpr = (cp_over_r != NULL) ? (double)cp_over_r[j] : 2.5;
        tbl.inv_eps[j] = 1.0 / ej;
        tbl.mu_pref[j] = (TH_C_MU * sqrt(wj)) / (sj * sj);
        tbl.lam_fac[j] = (TH_RU / wj) * (1.32 * cpr + 0.45);
        for (uint32_t k = 0u; k < K; k++) {
            double wk = (double)mw[k], sk = (double)sigma[k],
                   ek = (double)eps_kb[k];
            size_t idx = (size_t)j * K + k;
            double sjk = 0.5 * (sj + sk);
            double ejk = sqrt(ej * ek);
            double wjk = (2.0 * wj * wk) / (wj + wk);
            tbl.inv_eps_pair[idx] = 1.0 / ejk;
            tbl.d_pref_pair[idx] = TH_C_D / (sjk * sjk * sqrt(wjk));
            tbl.w_phi_fac[idx] = inv_sqrt8 / sqrt(1.0 + wj / wk);
            tbl.w_ratio_q[idx] = sqrt(sqrt(wk / wj));
        }
    }

    const uint32_t span = b1 - b0;
    const uint32_t parts = resolve_threads(params->threads, span, 8u);
    trans_job job;
    memset(&job, 0, sizeof job);
    job.tbl = &tbl;
    job.mw = mw;
    job.temp = temp;
    job.pres = pres;
    job.x_mole = x_mole;
    job.grad_x = grad_x;
    job.mu_out = mu_out;
    job.lambda_out = lambda_out;
    job.dkm_out = dkm_out;
    job.dij_out = dij_out;
    job.flux_out = flux_out;
    job.b0 = b0;
    job.b1 = b1;
    job.K = K;
    job.parts = parts;
    job.wassiljewa = (params->cond_rule == BM_THERMO_COND_WASSILJEWA);
    atomic_init(&job.status_flags, 0u);

    if (parts <= 1u) transport_worker(&job, 0u);
    else bm_sme_pool_run(transport_worker, &job, parts);

    uint32_t stf = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (stf != 0u) return flags_to_status(stf);

    double msum = 0.0;
    th_ssq_d merged = {0.0, 0.0, 0.0};
    for (uint32_t t = 0u; t < parts; t++) {
        msum += job.mu_sum[t];
        ssq_merge_d(&merged, &job.ssq[t]);
    }
    if (mu_sum_out != NULL) *mu_sum_out = msum;
    if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
    if (peak_out != NULL) *peak_out = merged.peak;
    return BM_OK;
}

bm_status bm_cpu_thermo_transport_f32(
    const float *mw, const float *sigma, const float *eps_kb,
    const float *cp_over_r, const float *temp, const float *pres,
    const float *x_mole, const float *grad_x, float *mu_out, float *lambda_out,
    float *dkm_out, float *dij_out, float *flux_out,
    const bm_thermo_transport_params *params, bm_thermo_info *info)
{
    bm_status st = bm_thermo_transport_params_check(params);
    if (st != BM_OK) return st;
    if (mw == NULL || sigma == NULL || eps_kb == NULL || temp == NULL ||
        pres == NULL || x_mole == NULL || mu_out == NULL ||
        lambda_out == NULL || dkm_out == NULL) {
        return BM_ERR_ARG;
    }
    if (flux_out != NULL && grad_x == NULL) return BM_ERR_ARG;

    const uint32_t B = params->batch, K = params->n_species;
    const size_t k4 = (size_t)K * 4u, b4 = (size_t)B * 4u;
    const size_t bk4 = (size_t)B * K * 4u, bkk4 = (size_t)B * K * K * 4u;
    th_ptr_range outs[5] = {
        {mu_out, b4},
        {lambda_out, b4},
        {dkm_out, bk4},
        {dij_out, dij_out != NULL ? bkk4 : 0u},
        {flux_out, flux_out != NULL ? bk4 : 0u},
    };
    th_ptr_range ins[8] = {
        {mw, k4},
        {sigma, k4},
        {eps_kb, k4},
        {cp_over_r, cp_over_r != NULL ? k4 : 0u},
        {temp, b4},
        {pres, b4},
        {x_mole, bk4},
        {grad_x, grad_x != NULL ? bk4 : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 8u)) return BM_ERR_ARG;

    double msum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_thermo_cpu_transport_range(mw, sigma, eps_kb, cp_over_r, temp, pres,
                                       x_mole, grad_x, mu_out, lambda_out,
                                       dkm_out, dij_out, flux_out, params, 0u,
                                       B, &msum, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->total_value = msum;
        th_ssq_d sq = {sc, ss, pk};
        info->output_rms = ssq_rms_d(&sq, B);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: NASA CEA Element-Potential Gibbs Free Energy Equilibrium Solver
// ---------------------------------------------------------------------------

typedef struct gibbs_job {
    const float *nasa7, *elem_mat;
    const float *temp_in, *pres, *b_elem, *h_target;
    float *n_out, *temp_out, *gibbs_out, *pi_out;
    uint32_t *iters_out;
    uint32_t b0, b1, K, E, max_iters, parts;
    int hp_mode;
    double tol, p_ref;
    _Atomic uint32_t status_flags;
    double g_sum[BM_SME_MAX_THREADS];
    uint32_t max_it_used[BM_SME_MAX_THREADS];
    th_ssq_d ssq[BM_SME_MAX_THREADS];
} gibbs_job;

static TH_NOINLINE void gibbs_worker(void *vctx, uint32_t tid)
{
    gibbs_job *job = (gibbs_job *)vctx;
    const uint32_t span = job->b1 - job->b0;
    const uint32_t s0 = job->b0 + (uint32_t)(((uint64_t)span * tid) / job->parts);
    const uint32_t s1 =
        job->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->parts);
    const uint32_t K = job->K, E = job->E;
    const int hp_mode = job->hp_mode;
    const uint32_t M = E + (hp_mode ? 2u : 1u);
    uint32_t loc_flags = 0u;
    uint32_t loc_max_it = 0u;
    double loc_gsum = 0.0;
    th_ssq_d loc_ssq = {0.0, 0.0, 0.0};

    double b_val[BM_THERMO_MAX_ELEMS];
    uint8_t sp_act[BM_THERMO_MAX_SPECIES];
    uint8_t sp_ne[BM_THERMO_MAX_SPECIES];
    uint8_t sp_ei[BM_THERMO_MAX_SPECIES][BM_THERMO_MAX_ELEMS];
    double sp_ev[BM_THERMO_MAX_SPECIES][BM_THERMO_MAX_ELEMS];
    for (uint32_t k = 0u; k < K; k++) {
        uint8_t ne = 0u;
        for (uint32_t e = 0u; e < E; e++) {
            float aek = job->elem_mat[(size_t)e * K + k];
            if (aek > 0.0f) {
                sp_ei[k][ne] = (uint8_t)e;
                sp_ev[k][ne] = (double)aek;
                ne++;
            }
        }
        sp_ne[k] = ne;
    }
    double ln_n[BM_THERMO_MAX_SPECIES], n_sp[BM_THERMO_MAX_SPECIES];
    double g0_rt[BM_THERMO_MAX_SPECIES], h0_rt[BM_THERMO_MAX_SPECIES];
    double cp0_r[BM_THERMO_MAX_SPECIES], mu_hat[BM_THERMO_MAX_SPECIES];
    double dln_n[BM_THERMO_MAX_SPECIES];
    double re_v[BM_THERMO_MAX_ELEMS], rmu_v[BM_THERMO_MAX_ELEMS], rh_v[BM_THERMO_MAX_ELEMS];
    double mat[(BM_THERMO_MAX_ELEMS + 2u) * (BM_THERMO_MAX_ELEMS + 2u)];
    double rhs[BM_THERMO_MAX_ELEMS + 2u], sol[BM_THERMO_MAX_ELEMS + 2u];
    uint32_t piv[BM_THERMO_MAX_ELEMS + 2u];

    for (uint32_t b = s0; b < s1; b++) {
        float Tf = job->temp_in[b], Pf = job->pres[b];
        uint32_t row_f = 0u;
        if (!isfinite(Tf) || !isfinite(Pf)) row_f |= TH_ST_NONFINITE;
        else if (!(Tf > 0.0f) || !(Pf > 0.0f)) row_f |= TH_ST_RANGE;
        double H_tgt = 0.0;
        if (hp_mode) {
            float Hf = job->h_target[b];
            if (!isfinite(Hf)) row_f |= TH_ST_NONFINITE;
            else H_tgt = (double)Hf;
        }
        const float *bb = job->b_elem + (size_t)b * E;
        double b_sum = 0.0, b_max = 0.0;
        for (uint32_t e = 0u; e < E; e++) {
            float be = bb[e];
            if (!isfinite(be)) row_f |= TH_ST_NONFINITE;
            else if (be < 0.0f) row_f |= TH_ST_RANGE;
            else {
                b_val[e] = (double)be;
                b_sum += (double)be;
                if ((double)be > b_max) b_max = (double)be;
            }
        }
        if (row_f != 0u) {
            loc_flags |= row_f;
            continue;
        }
        if (!(b_sum > 0.0)) {
            loc_flags |= TH_ST_RANGE;
            continue;
        }

        // Identify active species (zero out any species containing a 0-mole element)
        uint32_t n_act = 0u;
        for (uint32_t k = 0u; k < K; k++) {
            int ok = 1;
            const uint8_t ne = sp_ne[k];
            for (uint8_t ii = 0u; ii < ne; ii++) {
                if (b_val[sp_ei[k][ii]] == 0.0) {
                    ok = 0;
                    break;
                }
            }
            sp_act[k] = (uint8_t)ok;
            if (ok) n_act++;
        }
        if (n_act == 0u) {
            loc_flags |= TH_ST_RANGE;
            continue;
        }

        double T = (double)Tf;
        const double ln_p_rat = log((double)Pf / job->p_ref);
        double n_tot = 0.5 * b_sum;
        double ln_ntot = log(n_tot);
        for (uint32_t k = 0u; k < K; k++) {
            if (sp_act[k]) {
                n_sp[k] = n_tot / (double)n_act;
                ln_n[k] = log(n_sp[k]);
            } else {
                n_sp[k] = 0.0;
                ln_n[k] = -100.0;
            }
        }

        // Evaluate NASA-7 once for TP mode (re-evaluated each step for HP)
        if (!hp_mode) {
            for (uint32_t k = 0u; k < K; k++) {
                eval_nasa7_one(job->nasa7 + (size_t)k * BM_THERMO_NASA7_STRIDE,
                               T, &cp0_r[k], &h0_rt[k], NULL, &g0_rt[k], NULL);
            }
        }

        double pi_last[BM_THERMO_MAX_ELEMS];
        for (uint32_t e = 0u; e < E; e++) pi_last[e] = 0.0;

        uint32_t it_used = 0u;
        for (uint32_t it = 0u; it < job->max_iters; it++) {
            it_used = it + 1u;
            if (hp_mode) {
                for (uint32_t k = 0u; k < K; k++) {
                    eval_nasa7_one(
                        job->nasa7 + (size_t)k * BM_THERMO_NASA7_STRIDE, T,
                        &cp0_r[k], &h0_rt[k], NULL, &g0_rt[k], NULL);
                }
            }

            // Sparse outer-k assembly of symmetric (E+1)x(E+1) or (E+2)x(E+2) Newton matrix
            memset(mat, 0, (size_t)M * M * sizeof(double));
            for (uint32_t e = 0u; e < E; e++) {
                re_v[e] = 0.0;
                rmu_v[e] = 0.0;
                rh_v[e] = 0.0;
            }
            double sum_n = 0.0, sum_n_mu = 0.0, sum_n_h = 0.0;
            double sum_n_h_mu = 0.0, sum_n_cph2 = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                if (!sp_act[k]) {
                    mu_hat[k] = 0.0;
                    continue;
                }
                double mk = g0_rt[k] + (ln_n[k] - ln_ntot) + ln_p_rat;
                mu_hat[k] = mk;
                double nk = n_sp[k];
                sum_n += nk;
                sum_n_mu += nk * mk;
                double hk = 0.0;
                if (hp_mode) {
                    hk = h0_rt[k];
                    sum_n_h += nk * hk;
                    sum_n_h_mu += nk * hk * mk;
                    sum_n_cph2 += nk * (cp0_r[k] + hk * hk);
                }
                const uint8_t ne = sp_ne[k];
                for (uint8_t i = 0u; i < ne; i++) {
                    uint32_t ei = sp_ei[k][i];
                    double ai = sp_ev[k][i];
                    double an = ai * nk;
                    re_v[ei] += an;
                    rmu_v[ei] += an * mk;
                    if (hp_mode) rh_v[ei] += an * hk;
                    mat[(size_t)ei * M + ei] += an * ai;
                    for (uint8_t j = i + 1u; j < ne; j++) {
                        uint32_t ej = sp_ei[k][j];
                        mat[(size_t)ei * M + ej] += an * sp_ev[k][j];
                    }
                }
            }
            double diag_tr = 0.0;
            for (uint32_t e = 0u; e < E; e++) {
                if (b_val[e] == 0.0) {
                    mat[(size_t)e * M + e] = 1.0;
                    rhs[e] = 0.0;
                    continue;
                }
                for (uint32_t f = e + 1u; f < E; f++) {
                    mat[(size_t)f * M + e] = mat[(size_t)e * M + f];
                }
                diag_tr += mat[(size_t)e * M + e];
                mat[(size_t)e * M + E] = re_v[e];
                mat[(size_t)E * M + e] = re_v[e];
                rhs[e] = b_val[e] - re_v[e] + rmu_v[e];
                if (hp_mode) {
                    mat[(size_t)e * M + (E + 1u)] = rh_v[e];
                    mat[(size_t)(E + 1u) * M + e] = rh_v[e];
                }
            }
            mat[(size_t)E * M + E] = sum_n - n_tot;
            rhs[E] = n_tot - sum_n + sum_n_mu;
            if (hp_mode) {
                mat[(size_t)E * M + (E + 1u)] = sum_n_h;
                mat[(size_t)(E + 1u) * M + E] = sum_n_h;
                mat[(size_t)(E + 1u) * M + (E + 1u)] = sum_n_cph2;
                rhs[E + 1u] = (H_tgt / T) - sum_n_h + sum_n_h_mu;
            }

            // Tiny Tikhonov safeguard only if matrix is nearly rank-deficient
            double eps_reg = 1e-18 * (diag_tr / (double)E + 1.0);
            if (!lu_factor_small(M, mat, piv)) {
                for (uint32_t i = 0u; i < M; i++) mat[(size_t)i * M + i] += eps_reg;
                if (!lu_factor_small(M, mat, piv)) {
                    loc_flags |= TH_ST_RANGE;
                    break;
                }
            }
            lu_solve_small(M, mat, piv, rhs, sol);

            double dln_ntot = sol[E];
            double dln_T = hp_mode ? sol[E + 1u] : 0.0;
            for (uint32_t e = 0u; e < E; e++) pi_last[e] = sol[e];

            // Compute delta(ln n_k) and Gordon-McBride under-relaxation lambda
            double max_maj = fabs(dln_ntot);
            if (5.0 * fabs(dln_T) > max_maj) max_maj = 5.0 * fabs(dln_T);
            double lam2 = 1.0;
            double max_kkt = 0.0;
            for (uint32_t k = 0u; k < K; k++) {
                if (!sp_act[k]) {
                    dln_n[k] = 0.0;
                    continue;
                }
                double pi_dot = 0.0;
                const uint8_t ne = sp_ne[k];
                for (uint8_t i = 0u; i < ne; i++) {
                    pi_dot += sp_ev[k][i] * sol[sp_ei[k][i]];
                }
                double dk = pi_dot + dln_ntot +
                            (hp_mode ? h0_rt[k] * dln_T : 0.0) - mu_hat[k];
                dln_n[k] = dk;
                double xk = n_sp[k] / n_tot;
                if (xk > 1e-8) {
                    if (fabs(dk) > max_maj) max_maj = fabs(dk);
                } else if (dk > 0.0) {
                    double den = dk - dln_ntot;
                    if (den > 1e-12) {
                        double c2 = fabs((-log(xk > 1e-30 ? xk : 1e-30) - 9.21034) /
                                         den);
                        if (c2 < lam2) lam2 = c2;
                    }
                }
                if (xk > 1e-10) {
                    double ak = fabs(mu_hat[k] - pi_dot);
                    if (ak > max_kkt) max_kkt = ak;
                }
            }

            // Check convergence before step (reuse already-accumulated re_v)
            double max_eb = 0.0;
            for (uint32_t e = 0u; e < E; e++) {
                if (b_val[e] == 0.0) continue;
                double err = fabs(re_v[e] - b_val[e]) / (b_max + 1e-12);
                if (err > max_eb) max_eb = err;
            }
            double mole_err = fabs(sum_n - n_tot) / (n_tot + 1e-30);
            double h_err = 0.0;
            if (hp_mode) {
                h_err = fabs(sum_n_h * T - H_tgt) /
                        (fabs(H_tgt) + n_tot * T + 1.0);
            }
            if (max_eb < job->tol && mole_err < job->tol &&
                max_kkt < job->tol && (!hp_mode || (h_err < job->tol && fabs(dln_T) < job->tol)) &&
                fabs(dln_ntot) < job->tol) {
                break;
            }

            double lam1 = (max_maj > 2.0) ? (2.0 / max_maj) : 1.0;
            double lam = lam1 < lam2 ? lam1 : lam2;
            if (lam < 1e-4) lam = 1e-4;
            if (lam > 1.0) lam = 1.0;

            ln_ntot += lam * dln_ntot;
            if (ln_ntot > 50.0) ln_ntot = 50.0;
            if (ln_ntot < -50.0) ln_ntot = -50.0;
            n_tot = exp(ln_ntot);
            if (hp_mode) {
                double lT = log(T) + lam * dln_T;
                if (lT < log(100.0)) lT = log(100.0);
                if (lT > log(20000.0)) lT = log(20000.0);
                T = exp(lT);
            }
            double min_ln = ln_ntot - 42.0;
            for (uint32_t k = 0u; k < K; k++) {
                if (!sp_act[k]) continue;
                double lnk = ln_n[k] + lam * dln_n[k];
                if (lnk < min_ln) lnk = min_ln;
                if (lnk > ln_ntot + 2.0) lnk = ln_ntot + 2.0;
                ln_n[k] = lnk;
                n_sp[k] = exp(lnk);
            }
        }
        if (it_used > loc_max_it) loc_max_it = it_used;

        // Recompute final total Gibbs energy G/(R_u T)
        if (hp_mode) {
            for (uint32_t k = 0u; k < K; k++) {
                eval_nasa7_one(job->nasa7 + (size_t)k * BM_THERMO_NASA7_STRIDE,
                               T, NULL, NULL, NULL, &g0_rt[k], NULL);
            }
        }
        double n_fin_tot = 0.0;
        for (uint32_t k = 0u; k < K; k++) n_fin_tot += n_sp[k];
        double G_tot = 0.0;
        float *no = job->n_out + (size_t)b * K;
        for (uint32_t k = 0u; k < K; k++) {
            float nf = (float)n_sp[k];
            if (!isfinite(nf)) loc_flags |= TH_ST_RANGE;
            no[k] = nf;
            if (sp_act[k] && n_sp[k] > 1e-30 && n_fin_tot > 1e-30) {
                G_tot += n_sp[k] *
                         (g0_rt[k] + log(n_sp[k] / n_fin_tot) + ln_p_rat);
            }
            ssq_add_d(&loc_ssq, n_sp[k]);
        }
        float tf_g = (float)T, gf_g = (float)G_tot;
        if (!isfinite(tf_g) || !isfinite(gf_g)) loc_flags |= TH_ST_RANGE;
        if (job->temp_out != NULL) job->temp_out[b] = tf_g;
        if (job->gibbs_out != NULL) job->gibbs_out[b] = gf_g;
        if (job->pi_out != NULL) {
            float *po = job->pi_out + (size_t)b * E;
            for (uint32_t e = 0u; e < E; e++) {
                float pef = (float)pi_last[e];
                if (!isfinite(pef)) loc_flags |= TH_ST_RANGE;
                po[e] = pef;
            }
        }
        if (job->iters_out != NULL) job->iters_out[b] = it_used;
        loc_gsum += G_tot;
    }

    if (loc_flags != 0u) {
        atomic_fetch_or_explicit(&job->status_flags, loc_flags,
                                 memory_order_relaxed);
    }
    job->g_sum[tid] = loc_gsum;
    job->max_it_used[tid] = loc_max_it;
    job->ssq[tid] = loc_ssq;
}

TH_HIDDEN bm_status bm_thermo_cpu_gibbs_range(
    const float *nasa7, const float *elem_mat, const float *temp_in,
    const float *pres, const float *b_elem, const float *h_target, float *n_out,
    float *temp_out, float *gibbs_out, float *pi_out, uint32_t *iters_out,
    const bm_thermo_gibbs_params *params, uint32_t b0, uint32_t b1,
    double *gsum_out, uint32_t *iters_max_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    const uint32_t K = params->n_species, E = params->n_elems;
    uint32_t sf = scan_f32_finite(nasa7, (size_t)K * BM_THERMO_NASA7_STRIDE) |
                  scan_f32_nonneg(elem_mat, (size_t)E * K);
    if (sf == 0u) {
        for (uint32_t k = 0u; k < K; k++) {
            if (!(nasa7[(size_t)k * BM_THERMO_NASA7_STRIDE] > 0.0f)) {
                sf |= TH_ST_RANGE;
                break;
            }
        }
    }
    if (sf != 0u) {
        if ((sf & TH_ST_NONFINITE) == 0u) {
            const uint32_t span = b1 - b0;
            sf |= scan_f32_finite(temp_in + b0, span) |
                  scan_f32_finite(pres + b0, span) |
                  scan_f32_finite(b_elem + (size_t)b0 * E, (size_t)span * E);
            if (params->mode == BM_THERMO_GIBBS_HP && h_target != NULL) {
                sf |= scan_f32_finite(h_target + b0, span);
            }
        }
        return flags_to_status(sf);
    }

    const uint32_t span = b1 - b0;
    const uint32_t parts = resolve_threads(params->threads, span, 4u);
    gibbs_job job;
    memset(&job, 0, sizeof job);
    job.nasa7 = nasa7;
    job.elem_mat = elem_mat;
    job.temp_in = temp_in;
    job.pres = pres;
    job.b_elem = b_elem;
    job.h_target = h_target;
    job.n_out = n_out;
    job.temp_out = temp_out;
    job.gibbs_out = gibbs_out;
    job.pi_out = pi_out;
    job.iters_out = iters_out;
    job.b0 = b0;
    job.b1 = b1;
    job.K = K;
    job.E = E;
    job.max_iters = params->max_iters > 0u ? params->max_iters : 80u;
    job.parts = parts;
    job.hp_mode = (params->mode == BM_THERMO_GIBBS_HP);
    job.tol = params->tol > 0.0f ? (double)params->tol : 1e-5;
    job.p_ref = params->p_ref > 0.0f ? (double)params->p_ref : TH_PREF_DEFAULT;
    atomic_init(&job.status_flags, 0u);

    if (parts <= 1u) gibbs_worker(&job, 0u);
    else bm_sme_pool_run(gibbs_worker, &job, parts);

    uint32_t stf = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (stf != 0u) return flags_to_status(stf);

    double gsum = 0.0;
    uint32_t mit = 0u;
    th_ssq_d merged = {0.0, 0.0, 0.0};
    for (uint32_t t = 0u; t < parts; t++) {
        gsum += job.g_sum[t];
        if (job.max_it_used[t] > mit) mit = job.max_it_used[t];
        ssq_merge_d(&merged, &job.ssq[t]);
    }
    if (gsum_out != NULL) *gsum_out = gsum;
    if (iters_max_out != NULL) *iters_max_out = mit;
    if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
    if (peak_out != NULL) *peak_out = merged.peak;
    return BM_OK;
}

bm_status bm_cpu_thermo_gibbs_eq_f32(
    const float *nasa7, const float *elem_mat, const float *temp_in,
    const float *pres, const float *b_elem, const float *h_target, float *n_out,
    float *temp_out, float *gibbs_out, float *pi_out, uint32_t *iters_out,
    const bm_thermo_gibbs_params *params, bm_thermo_info *info)
{
    bm_status st = bm_thermo_gibbs_params_check(params);
    if (st != BM_OK) return st;
    if (nasa7 == NULL || elem_mat == NULL || temp_in == NULL || pres == NULL ||
        b_elem == NULL || n_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->mode == BM_THERMO_GIBBS_HP && h_target == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, K = params->n_species, E = params->n_elems;
    const size_t b4 = (size_t)B * 4u, bk4 = (size_t)B * K * 4u;
    const size_t be4 = (size_t)B * E * 4u;
    th_ptr_range outs[5] = {
        {n_out, bk4},
        {temp_out, temp_out != NULL ? b4 : 0u},
        {gibbs_out, gibbs_out != NULL ? b4 : 0u},
        {pi_out, pi_out != NULL ? be4 : 0u},
        {iters_out, iters_out != NULL ? b4 : 0u},
    };
    th_ptr_range ins[6] = {
        {nasa7, (size_t)K * BM_THERMO_NASA7_STRIDE * 4u},
        {elem_mat, (size_t)E * K * 4u},
        {temp_in, b4},
        {pres, b4},
        {b_elem, be4},
        {h_target,
         (params->mode == BM_THERMO_GIBBS_HP && h_target != NULL) ? b4 : 0u},
    };
    if (check_cpu_overlaps(outs, 5u, ins, 6u)) return BM_ERR_ARG;

    double gsum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t mit = 0u;
    st = bm_thermo_cpu_gibbs_range(nasa7, elem_mat, temp_in, pres, b_elem,
                                   h_target, n_out, temp_out, gibbs_out, pi_out,
                                   iters_out, params, 0u, B, &gsum, &mit, &sc,
                                   &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = mit;
        info->total_value = gsum;
        th_ssq_d sq = {sc, ss, pk};
        info->output_rms = ssq_rms_d(&sq, (uint64_t)B * K);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Gray Diffuse Enclosure Radiosity & Radiative-Convective Equilibrium
// ---------------------------------------------------------------------------

// Right-looking NEON-accelerated float32 partial-pivoted LU for N <= 512.
static int lu_factor_f32_neon(uint32_t N, float *A, uint32_t *piv)
{
    for (uint32_t i = 0u; i < N; i++) piv[i] = i;
    const uint32_t BP = 32u;
    for (uint32_t k0 = 0u; k0 < N; k0 += BP) {
        uint32_t kb = (k0 + BP <= N) ? BP : (N - k0);
        uint32_t k1 = k0 + kb;
        // Factor panel columns [k0, k1)
        for (uint32_t k = k0; k < k1; k++) {
            uint32_t p = k;
            float mx = fabsf(A[(size_t)k * N + k]);
            for (uint32_t i = k + 1u; i < N; i++) {
                float v = fabsf(A[(size_t)i * N + k]);
                if (v > mx) {
                    mx = v;
                    p = i;
                }
            }
            if (!(mx > 1e-24f) || !isfinite(mx)) return 0;
            if (p != k) {
                uint32_t tp = piv[k];
                piv[k] = piv[p];
                piv[p] = tp;
                float *rk = A + (size_t)k * N;
                float *rp = A + (size_t)p * N;
                uint32_t j = 0u;
                for (; j + 4u <= N; j += 4u) {
                    float32x4_t vk = vld1q_f32(rk + j);
                    float32x4_t vp = vld1q_f32(rp + j);
                    vst1q_f32(rk + j, vp);
                    vst1q_f32(rp + j, vk);
                }
                for (; j < N; j++) {
                    float t = rk[j];
                    rk[j] = rp[j];
                    rp[j] = t;
                }
            }
            float akk = A[(size_t)k * N + k];
            float *rk = A + (size_t)k * N;
            for (uint32_t i = k + 1u; i < N; i++) {
                float *ri = A + (size_t)i * N;
                float fac = ri[k] / akk;
                ri[k] = fac;
                uint32_t j = k + 1u;
                float32x4_t vf = vdupq_n_f32(fac);
                for (; j + 4u <= k1; j += 4u) {
                    vst1q_f32(ri + j, vfmsq_f32(vld1q_f32(ri + j), vf, vld1q_f32(rk + j)));
                }
                for (; j < k1; j++) ri[j] -= fac * rk[j];
            }
        }
        if (k1 >= N) break;
        // Update U12 block: solve L11 * U12 = A12
        for (uint32_t i = k0 + 1u; i < k1; i++) {
            float *ri = A + (size_t)i * N;
            for (uint32_t kk = k0; kk < i; kk++) {
                float fac = ri[kk];
                const float *rk = A + (size_t)kk * N;
                float32x4_t vf = vdupq_n_f32(fac);
                uint32_t j = k1;
                for (; j + 16u <= N; j += 16u) {
                    vst1q_f32(ri + j,       vfmsq_f32(vld1q_f32(ri + j),       vf, vld1q_f32(rk + j)));
                    vst1q_f32(ri + j + 4u,  vfmsq_f32(vld1q_f32(ri + j + 4u),  vf, vld1q_f32(rk + j + 4u)));
                    vst1q_f32(ri + j + 8u,  vfmsq_f32(vld1q_f32(ri + j + 8u),  vf, vld1q_f32(rk + j + 8u)));
                    vst1q_f32(ri + j + 12u, vfmsq_f32(vld1q_f32(ri + j + 12u), vf, vld1q_f32(rk + j + 12u)));
                }
                for (; j + 4u <= N; j += 4u) {
                    vst1q_f32(ri + j, vfmsq_f32(vld1q_f32(ri + j), vf, vld1q_f32(rk + j)));
                }
                for (; j < N; j++) ri[j] -= fac * rk[j];
            }
        }
        // Trailing GEMM A22 -= L21 * U12 (4x16 element-indexed NEON microkernel)
        uint32_t i = k1;
        for (; i + 4u <= N; i += 4u) {
            float *r0 = A + (size_t)(i + 0u) * N;
            float *r1 = A + (size_t)(i + 1u) * N;
            float *r2 = A + (size_t)(i + 2u) * N;
            float *r3 = A + (size_t)(i + 3u) * N;
            uint32_t j = k1;
            for (; j + 16u <= N; j += 16u) {
                float32x4_t c00 = vld1q_f32(r0 + j),       c01 = vld1q_f32(r0 + j + 4u);
                float32x4_t c02 = vld1q_f32(r0 + j + 8u),  c03 = vld1q_f32(r0 + j + 12u);
                float32x4_t c10 = vld1q_f32(r1 + j),       c11 = vld1q_f32(r1 + j + 4u);
                float32x4_t c12 = vld1q_f32(r1 + j + 8u),  c13 = vld1q_f32(r1 + j + 12u);
                float32x4_t c20 = vld1q_f32(r2 + j),       c21 = vld1q_f32(r2 + j + 4u);
                float32x4_t c22 = vld1q_f32(r2 + j + 8u),  c23 = vld1q_f32(r2 + j + 12u);
                float32x4_t c30 = vld1q_f32(r3 + j),       c31 = vld1q_f32(r3 + j + 4u);
                float32x4_t c32 = vld1q_f32(r3 + j + 8u),  c33 = vld1q_f32(r3 + j + 12u);
                uint32_t kk = k0;
                for (; kk + 4u <= k1; kk += 4u) {
                    float32x4_t l0 = vld1q_f32(r0 + kk);
                    float32x4_t l1 = vld1q_f32(r1 + kk);
                    float32x4_t l2 = vld1q_f32(r2 + kk);
                    float32x4_t l3 = vld1q_f32(r3 + kk);
#define TH_LU_STEP4(IDX, OFF) do { \
    const float *uk_ = A + (size_t)(kk + (OFF)) * N + j; \
    float32x4_t u0_ = vld1q_f32(uk_),       u1_ = vld1q_f32(uk_ + 4u); \
    float32x4_t u2_ = vld1q_f32(uk_ + 8u),  u3_ = vld1q_f32(uk_ + 12u); \
    c00 = vfmsq_laneq_f32(c00, u0_, l0, IDX); c01 = vfmsq_laneq_f32(c01, u1_, l0, IDX); \
    c02 = vfmsq_laneq_f32(c02, u2_, l0, IDX); c03 = vfmsq_laneq_f32(c03, u3_, l0, IDX); \
    c10 = vfmsq_laneq_f32(c10, u0_, l1, IDX); c11 = vfmsq_laneq_f32(c11, u1_, l1, IDX); \
    c12 = vfmsq_laneq_f32(c12, u2_, l1, IDX); c13 = vfmsq_laneq_f32(c13, u3_, l1, IDX); \
    c20 = vfmsq_laneq_f32(c20, u0_, l2, IDX); c21 = vfmsq_laneq_f32(c21, u1_, l2, IDX); \
    c22 = vfmsq_laneq_f32(c22, u2_, l2, IDX); c23 = vfmsq_laneq_f32(c23, u3_, l2, IDX); \
    c30 = vfmsq_laneq_f32(c30, u0_, l3, IDX); c31 = vfmsq_laneq_f32(c31, u1_, l3, IDX); \
    c32 = vfmsq_laneq_f32(c32, u2_, l3, IDX); c33 = vfmsq_laneq_f32(c33, u3_, l3, IDX); \
} while (0)
                    TH_LU_STEP4(0, 0u);
                    TH_LU_STEP4(1, 1u);
                    TH_LU_STEP4(2, 2u);
                    TH_LU_STEP4(3, 3u);
#undef TH_LU_STEP4
                }
                for (; kk < k1; kk++) {
                    const float *uk = A + (size_t)kk * N + j;
                    float32x4_t u0 = vld1q_f32(uk),       u1 = vld1q_f32(uk + 4u);
                    float32x4_t u2 = vld1q_f32(uk + 8u),  u3 = vld1q_f32(uk + 12u);
                    float32x4_t l0 = vdupq_n_f32(r0[kk]), l1 = vdupq_n_f32(r1[kk]);
                    float32x4_t l2 = vdupq_n_f32(r2[kk]), l3 = vdupq_n_f32(r3[kk]);
                    c00 = vfmsq_f32(c00, l0, u0); c01 = vfmsq_f32(c01, l0, u1);
                    c02 = vfmsq_f32(c02, l0, u2); c03 = vfmsq_f32(c03, l0, u3);
                    c10 = vfmsq_f32(c10, l1, u0); c11 = vfmsq_f32(c11, l1, u1);
                    c12 = vfmsq_f32(c12, l1, u2); c13 = vfmsq_f32(c13, l1, u3);
                    c20 = vfmsq_f32(c20, l2, u0); c21 = vfmsq_f32(c21, l2, u1);
                    c22 = vfmsq_f32(c22, l2, u2); c23 = vfmsq_f32(c23, l2, u3);
                    c30 = vfmsq_f32(c30, l3, u0); c31 = vfmsq_f32(c31, l3, u1);
                    c32 = vfmsq_f32(c32, l3, u2); c33 = vfmsq_f32(c33, l3, u3);
                }
                vst1q_f32(r0 + j, c00); vst1q_f32(r0 + j + 4u, c01);
                vst1q_f32(r0 + j + 8u, c02); vst1q_f32(r0 + j + 12u, c03);
                vst1q_f32(r1 + j, c10); vst1q_f32(r1 + j + 4u, c11);
                vst1q_f32(r1 + j + 8u, c12); vst1q_f32(r1 + j + 12u, c13);
                vst1q_f32(r2 + j, c20); vst1q_f32(r2 + j + 4u, c21);
                vst1q_f32(r2 + j + 8u, c22); vst1q_f32(r2 + j + 12u, c23);
                vst1q_f32(r3 + j, c30); vst1q_f32(r3 + j + 4u, c31);
                vst1q_f32(r3 + j + 8u, c32); vst1q_f32(r3 + j + 12u, c33);
            }
            for (; j + 8u <= N; j += 8u) {
                float32x4_t c00 = vld1q_f32(r0 + j), c01 = vld1q_f32(r0 + j + 4u);
                float32x4_t c10 = vld1q_f32(r1 + j), c11 = vld1q_f32(r1 + j + 4u);
                float32x4_t c20 = vld1q_f32(r2 + j), c21 = vld1q_f32(r2 + j + 4u);
                float32x4_t c30 = vld1q_f32(r3 + j), c31 = vld1q_f32(r3 + j + 4u);
                for (uint32_t kk = k0; kk < k1; kk++) {
                    const float *uk = A + (size_t)kk * N + j;
                    float32x4_t u0 = vld1q_f32(uk), u1 = vld1q_f32(uk + 4u);
                    float32x4_t l0 = vdupq_n_f32(r0[kk]), l1 = vdupq_n_f32(r1[kk]);
                    float32x4_t l2 = vdupq_n_f32(r2[kk]), l3 = vdupq_n_f32(r3[kk]);
                    c00 = vfmsq_f32(c00, l0, u0); c01 = vfmsq_f32(c01, l0, u1);
                    c10 = vfmsq_f32(c10, l1, u0); c11 = vfmsq_f32(c11, l1, u1);
                    c20 = vfmsq_f32(c20, l2, u0); c21 = vfmsq_f32(c21, l2, u1);
                    c30 = vfmsq_f32(c30, l3, u0); c31 = vfmsq_f32(c31, l3, u1);
                }
                vst1q_f32(r0 + j, c00); vst1q_f32(r0 + j + 4u, c01);
                vst1q_f32(r1 + j, c10); vst1q_f32(r1 + j + 4u, c11);
                vst1q_f32(r2 + j, c20); vst1q_f32(r2 + j + 4u, c21);
                vst1q_f32(r3 + j, c30); vst1q_f32(r3 + j + 4u, c31);
            }
            for (; j < N; j++) {
                float s0 = r0[j], s1 = r1[j], s2 = r2[j], s3 = r3[j];
                for (uint32_t kk = k0; kk < k1; kk++) {
                    float u = A[(size_t)kk * N + j];
                    s0 -= r0[kk] * u;
                    s1 -= r1[kk] * u;
                    s2 -= r2[kk] * u;
                    s3 -= r3[kk] * u;
                }
                r0[j] = s0; r1[j] = s1; r2[j] = s2; r3[j] = s3;
            }
        }
        for (; i < N; i++) {
            float *ri = A + (size_t)i * N;
            for (uint32_t kk = k0; kk < k1; kk++) {
                float fac = ri[kk];
                const float *uk = A + (size_t)kk * N;
                float32x4_t vf = vdupq_n_f32(fac);
                uint32_t j = k1;
                for (; j + 4u <= N; j += 4u) {
                    float32x4_t c0 = vld1q_f32(ri + j);
                    vst1q_f32(ri + j, vfmsq_f32(c0, vf, vld1q_f32(uk + j)));
                }
                for (; j < N; j++) ri[j] -= fac * uk[j];
            }
        }
    }
    return 1;
}

static void lu_solve_f32(uint32_t N, const float *LU, const uint32_t *piv,
                         const float *b, float *x)
{
    for (uint32_t i = 0u; i < N; i++) {
        double sum = (double)b[piv[i]];
        const float *ri = LU + (size_t)i * N;
        for (uint32_t j = 0u; j < i; j++) sum -= (double)ri[j] * (double)x[j];
        x[i] = (float)sum;
    }
    for (uint32_t ii = N; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        double sum = (double)x[i];
        const float *ri = LU + (size_t)i * N;
        for (uint32_t j = i + 1u; j < N; j++) sum -= (double)ri[j] * (double)x[j];
        x[i] = (float)(sum / (double)ri[i]);
    }
}

// Solves eps * tau^4 + h_tilde * tau = rhs_tilde for unique positive tau > 0.
static double solve_conv_quartic(double eps, double h_tilde, double rhs_tilde,
                                 double tau_init)
{
    double tau = tau_init > 1e-6 ? tau_init : 1.0;
    for (int it = 0; it < 16; it++) {
        double t2 = tau * tau;
        double t3 = t2 * tau;
        double f = eps * t3 * tau + h_tilde * tau - rhs_tilde;
        double df = 4.0 * eps * t3 + h_tilde;
        if (!(df > 1e-30)) break;
        double dt = f / df;
        double tn = tau - dt;
        if (tn <= 1e-9) tn = 0.5 * tau;
        tau = tn;
        if (fabs(dt) <= 1e-12 * (1.0 + tau)) break;
    }
    return tau;
}

typedef struct rad_job {
    const float *vf, *area, *eps;
    const uint32_t *bc_type;
    const float *bc_val, *h_conv, *t_inf;
    float *j_out, *q_out, *t_out, *g_out;
    uint32_t b0, b1, N, max_iters, parts;
    int shared_vf;
    double tol;
    _Atomic uint32_t status_flags;
    double abs_q_sum[BM_SME_MAX_THREADS];
    uint32_t max_it_used[BM_SME_MAX_THREADS];
    th_ssq_d ssq[BM_SME_MAX_THREADS];
} rad_job;

static TH_NOINLINE void rad_worker(void *vctx, uint32_t tid)
{
    rad_job *job = (rad_job *)vctx;
    const uint32_t span = job->b1 - job->b0;
    const uint32_t s0 = job->b0 + (uint32_t)(((uint64_t)span * tid) / job->parts);
    const uint32_t s1 =
        job->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->parts);
    const uint32_t N = job->N;
    uint32_t loc_flags = 0u;
    uint32_t loc_max_it = 0u;
    double loc_qsum = 0.0;
    th_ssq_d loc_ssq = {0.0, 0.0, 0.0};

    int ws_slot = -1;
    const size_t n2 = (size_t)N * N;
    float *ws = (float *)th_scratch_alloc(
        (n2 + 7u * (size_t)N) * sizeof(float) + (size_t)N * sizeof(uint32_t),
        &ws_slot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&job->status_flags, TH_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }
    float *M = ws;
    float *J_cur = M + n2;
    float *G_cur = J_cur + N;
    float *rhs = G_cur + N;
    float *dJ = rhs + N;
    float *tau = dJ + N;
    float *rho_eff = tau + N;
    float *eps_loc = rho_eff + N;
    uint32_t *piv = (uint32_t *)(eps_loc + N);

    for (uint32_t b = s0; b < s1; b++) {
        const float *Fb = job->vf + (job->shared_vf ? 0u : (size_t)b * n2);
        const float *Ab = job->area + (size_t)b * N;
        const float *Eb = job->eps + (size_t)b * N;
        const uint32_t *Btb =
            (job->bc_type != NULL) ? (job->bc_type + (size_t)b * N) : NULL;
        const float *Bvb = job->bc_val + (size_t)b * N;
        const float *Hcb =
            (job->h_conv != NULL) ? (job->h_conv + (size_t)b * N) : NULL;
        const float *Tib =
            (job->t_inf != NULL) ? (job->t_inf + (size_t)b * N) : NULL;

        uint32_t row_f = 0u;
        if (!job->shared_vf) row_f |= scan_f32_nonneg(Fb, n2);
        row_f |= scan_f32_pos(Ab, N) | scan_f32_finite(Eb, N) |
                 scan_f32_finite(Bvb, N);
        if (Hcb != NULL) row_f |= scan_f32_finite(Hcb, N);
        if (Tib != NULL) row_f |= scan_f32_finite(Tib, N);
        int has_conv = 0;
        double t_ref_sum = 0.0;
        uint32_t t_ref_cnt = 0u;

        for (uint32_t i = 0u; i < N; i++) {
            if (isfinite(Eb[i]) && (!(Eb[i] > 0.0f) || Eb[i] > 1.0f)) {
                row_f |= TH_ST_RANGE;
            }
            uint32_t bt = Btb != NULL ? Btb[i] : BM_THERMO_RAD_SPEC_T;
            if (bt > BM_THERMO_RAD_CONV) {
                row_f |= TH_ST_RANGE;
            } else if (bt == BM_THERMO_RAD_SPEC_T) {
                if (isfinite(Bvb[i])) {
                    if (!(Bvb[i] > 0.0f)) row_f |= TH_ST_RANGE;
                    else {
                        t_ref_sum += (double)Bvb[i];
                        t_ref_cnt++;
                    }
                }
            } else if (bt == BM_THERMO_RAD_CONV) {
                has_conv = 1;
                if (Hcb == NULL || Tib == NULL) {
                    row_f |= TH_ST_RANGE;
                } else {
                    if (!isfinite(Hcb[i]) || !isfinite(Tib[i])) {
                        row_f |= TH_ST_NONFINITE;
                    } else if (Hcb[i] < 0.0f || !(Tib[i] > 0.0f)) {
                        row_f |= TH_ST_RANGE;
                    } else {
                        t_ref_sum += (double)Tib[i];
                        t_ref_cnt++;
                    }
                }
            }
        }
        if (row_f != 0u) {
            loc_flags |= row_f;
            continue;
        }

        double T_ref = (t_ref_cnt > 0u) ? (t_ref_sum / (double)t_ref_cnt) : 300.0;
        if (!(T_ref > 1e-6)) T_ref = 1.0;
        double T2 = T_ref * T_ref;
        double E_ref = TH_SIGMA * (T2 * T2);
        if (!isfinite(E_ref) || !(E_ref > 0.0) || !isfinite((float)E_ref) ||
            !((float)E_ref > 0.0f)) {
            loc_flags |= TH_ST_RANGE;
            continue;
        }
        double inv_Eref = 1.0 / E_ref;
        for (uint32_t i = 0u; i < N; i++) eps_loc[i] = Eb[i];

        if (!has_conv) {
            // Exact single linear solve in dimensionless J_tilde = J / E_ref
            for (uint32_t i = 0u; i < N; i++) {
                uint32_t bt = Btb != NULL ? Btb[i] : BM_THERMO_RAD_SPEC_T;
                float rho_i =
                    (bt == BM_THERMO_RAD_SPEC_T) ? (1.0f - eps_loc[i]) : 1.0f;
                const float *Fi = Fb + (size_t)i * N;
                float *Mi = M + (size_t)i * N;
                float32x4_t vr = vdupq_n_f32(-rho_i);
                uint32_t j = 0u;
                for (; j + 4u <= N; j += 4u) {
                    vst1q_f32(Mi + j, vmulq_f32(vr, vld1q_f32(Fi + j)));
                }
                for (; j < N; j++) Mi[j] = -rho_i * Fi[j];
                Mi[i] += 1.0f;
                if (bt == BM_THERMO_RAD_SPEC_T) {
                    double ti = (double)Bvb[i] / T_ref;
                    double ti2 = ti * ti;
                    rhs[i] = (float)((double)eps_loc[i] * ti2 * ti2);
                } else {
                    rhs[i] = (float)((double)Bvb[i] * inv_Eref);
                }
            }
            if (!lu_factor_f32_neon(N, M, piv)) {
                loc_flags |= TH_ST_RANGE;
                continue;
            }
            lu_solve_f32(N, M, piv, rhs, J_cur);
            if (1u > loc_max_it) loc_max_it = 1u;
        } else {
            // Coupled nonlinear T^4 + h*(T - T_inf) Newton-Raphson in J_tilde
            for (uint32_t i = 0u; i < N; i++) {
                uint32_t bt = Btb != NULL ? Btb[i] : BM_THERMO_RAD_SPEC_T;
                if (bt == BM_THERMO_RAD_SPEC_T) {
                    double ti = (double)Bvb[i] / T_ref;
                    tau[i] = (float)ti;
                    double ti2 = ti * ti;
                    J_cur[i] = (float)(ti2 * ti2);
                } else if (bt == BM_THERMO_RAD_CONV) {
                    double ti = (double)Tib[i] / T_ref;
                    tau[i] = (float)ti;
                    double ti2 = ti * ti;
                    J_cur[i] = (float)(ti2 * ti2);
                } else {
                    tau[i] = 1.0f;
                    J_cur[i] = 1.0f;
                }
            }
            uint32_t it_used = 0u;
            for (uint32_t it = 0u; it < job->max_iters; it++) {
                it_used = it + 1u;
                // G_cur = F * J_cur (NEON dot)
                for (uint32_t i = 0u; i < N; i++) {
                    const float *Fi = Fb + (size_t)i * N;
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    uint32_t j = 0u;
                    for (; j + 4u <= N; j += 4u) {
                        acc = vfmaq_f32(acc, vld1q_f32(Fi + j),
                                        vld1q_f32(J_cur + j));
                    }
                    double g = (double)vaddvq_f32(acc);
                    for (; j < N; j++) g += (double)Fi[j] * (double)J_cur[j];
                    G_cur[i] = (float)g;
                }

                double max_res = 0.0, scale_j = 1.0;
                for (uint32_t i = 0u; i < N; i++) {
                    if (fabs((double)J_cur[i]) > scale_j) {
                        scale_j = fabs((double)J_cur[i]);
                    }
                    uint32_t bt = Btb != NULL ? Btb[i] : BM_THERMO_RAD_SPEC_T;
                    double ei = (double)eps_loc[i];
                    if (bt == BM_THERMO_RAD_SPEC_T) {
                        double ti = (double)Bvb[i] / T_ref;
                        double ti2 = ti * ti;
                        double eb = ti2 * ti2;
                        double r = (double)J_cur[i] -
                                   (ei * eb + (1.0 - ei) * (double)G_cur[i]);
                        rhs[i] = (float)(-r);
                        rho_eff[i] = (float)(1.0 - ei);
                        if (fabs(r) > max_res) max_res = fabs(r);
                    } else if (bt == BM_THERMO_RAD_SPEC_Q) {
                        double qt = (double)Bvb[i] * inv_Eref;
                        double r = (double)J_cur[i] - (double)G_cur[i] - qt;
                        rhs[i] = (float)(-r);
                        rho_eff[i] = 1.0f;
                        if (fabs(r) > max_res) max_res = fabs(r);
                    } else {
                        double h_t = (double)Hcb[i] * T_ref * inv_Eref;
                        double tinf_t = (double)Tib[i] / T_ref;
                        double qg_t = (double)Bvb[i] * inv_Eref;
                        double rhs_q = ei * (double)G_cur[i] + h_t * tinf_t +
                                       qg_t;
                        if (rhs_q <= 0.0) {
                            loc_flags |= TH_ST_RANGE;
                            rhs_q = 1e-12;
                        }
                        double ti = solve_conv_quartic(ei, h_t, rhs_q,
                                                       (double)tau[i]);
                        tau[i] = (float)ti;
                        double ti2 = ti * ti;
                        double ti3 = ti2 * ti;
                        double eb = ti2 * ti2;
                        double r = (double)J_cur[i] -
                                   (ei * eb + (1.0 - ei) * (double)G_cur[i]);
                        rhs[i] = (float)(-r);
                        double theta = (4.0 * ei * ti3) / (4.0 * ei * ti3 + h_t);
                        rho_eff[i] = (float)(1.0 - ei * (1.0 - theta));
                        if (fabs(r) > max_res) max_res = fabs(r);
                    }
                }
                if (max_res < job->tol * scale_j) break;

                for (uint32_t i = 0u; i < N; i++) {
                    const float *Fi = Fb + (size_t)i * N;
                    float *Mi = M + (size_t)i * N;
                    float32x4_t vr = vdupq_n_f32(-rho_eff[i]);
                    uint32_t j = 0u;
                    for (; j + 4u <= N; j += 4u) {
                        vst1q_f32(Mi + j, vmulq_f32(vr, vld1q_f32(Fi + j)));
                    }
                    for (; j < N; j++) Mi[j] = -rho_eff[i] * Fi[j];
                    Mi[i] += 1.0f;
                }
                if (!lu_factor_f32_neon(N, M, piv)) {
                    loc_flags |= TH_ST_RANGE;
                    break;
                }
                lu_solve_f32(N, M, piv, rhs, dJ);
                double max_dj = 0.0;
                for (uint32_t i = 0u; i < N; i++) {
                    J_cur[i] += dJ[i];
                    if (fabs((double)dJ[i]) > max_dj) {
                        max_dj = fabs((double)dJ[i]);
                    }
                }
                if (max_dj < job->tol * scale_j) break;
            }
            if (it_used > loc_max_it) loc_max_it = it_used;
        }

        // Compute final G, q, T, J in SI values
        float *jo = job->j_out + (size_t)b * N;
        float *qo = job->q_out + (size_t)b * N;
        float *to = job->t_out + (size_t)b * N;
        float *go = (job->g_out != NULL) ? (job->g_out + (size_t)b * N) : NULL;
        for (uint32_t i = 0u; i < N; i++) {
            const float *Fi = Fb + (size_t)i * N;
            double g_t = 0.0;
            for (uint32_t j = 0u; j < N; j++) {
                g_t += (double)Fi[j] * (double)J_cur[j];
            }
            double j_phys = (double)J_cur[i] * E_ref;
            double g_phys = g_t * E_ref;
            double q_phys = j_phys - g_phys;
            double T_phys;
            uint32_t bt = Btb != NULL ? Btb[i] : BM_THERMO_RAD_SPEC_T;
            if (bt == BM_THERMO_RAD_SPEC_T) {
                T_phys = (double)Bvb[i];
            } else if (bt == BM_THERMO_RAD_SPEC_Q) {
                double eb_t = (double)J_cur[i] +
                              ((1.0 - (double)eps_loc[i]) / (double)eps_loc[i]) *
                                  ((double)Bvb[i] * inv_Eref);
                if (!(eb_t > 0.0)) {
                    loc_flags |= TH_ST_RANGE;
                    T_phys = 0.0;
                } else {
                    T_phys = T_ref * sqrt(sqrt(eb_t));
                }
            } else {
                double h_t = (double)Hcb[i] * T_ref * inv_Eref;
                double tinf_t = (double)Tib[i] / T_ref;
                double qg_t = (double)Bvb[i] * inv_Eref;
                double rhs_q =
                    (double)eps_loc[i] * g_t + h_t * tinf_t + qg_t;
                if (!(rhs_q > 0.0)) {
                    loc_flags |= TH_ST_RANGE;
                    T_phys = 0.0;
                } else {
                    double ti = solve_conv_quartic((double)eps_loc[i], h_t,
                                                   rhs_q, (double)tau[i]);
                    T_phys = T_ref * ti;
                }
            }
            float jf = (float)j_phys, qf = (float)q_phys, tf = (float)T_phys;
            float gf = (float)g_phys;
            if (!isfinite(jf) || !isfinite(qf) || !isfinite(tf) ||
                (go != NULL && !isfinite(gf))) {
                loc_flags |= TH_ST_RANGE;
            }
            jo[i] = jf;
            qo[i] = qf;
            to[i] = tf;
            if (go != NULL) go[i] = gf;
            loc_qsum += fabs(q_phys) * (double)Ab[i];
            ssq_add_d(&loc_ssq, q_phys);
        }
    }

    th_scratch_free(ws, ws_slot);
    if (loc_flags != 0u) {
        atomic_fetch_or_explicit(&job->status_flags, loc_flags,
                                 memory_order_relaxed);
    }
    job->abs_q_sum[tid] = loc_qsum;
    job->max_it_used[tid] = loc_max_it;
    job->ssq[tid] = loc_ssq;
}

TH_HIDDEN bm_status bm_thermo_cpu_rad_range(
    const float *view_factors, const float *area, const float *emissivity,
    const uint32_t *bc_type, const float *bc_val, const float *h_conv,
    const float *t_inf, float *j_out, float *q_out, float *t_out, float *g_out,
    const bm_thermo_rad_params *params, uint32_t b0, uint32_t b1,
    double *qsum_out, uint32_t *iters_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    const uint32_t N = params->n_surf;
    const int shared_vf = (params->flags & BM_THERMO_RAD_FLAG_SHARED_VF) != 0u;
    if (shared_vf) {
        uint32_t sf = scan_f32_nonneg(view_factors, (size_t)N * N);
        if (sf != 0u) {
            if ((sf & TH_ST_NONFINITE) == 0u) {
                const uint32_t span = b1 - b0;
                const size_t sn = (size_t)span * N;
                sf |= scan_f32_finite(area + (size_t)b0 * N, sn) |
                      scan_f32_finite(emissivity + (size_t)b0 * N, sn) |
                      scan_f32_finite(bc_val + (size_t)b0 * N, sn);
                if (h_conv != NULL) sf |= scan_f32_finite(h_conv + (size_t)b0 * N, sn);
                if (t_inf != NULL) sf |= scan_f32_finite(t_inf + (size_t)b0 * N, sn);
            }
            return flags_to_status(sf);
        }
    }

    const uint32_t span = b1 - b0;
    const uint32_t parts = resolve_threads(params->threads, span, 1u);
    rad_job job;
    memset(&job, 0, sizeof job);
    job.vf = view_factors;
    job.area = area;
    job.eps = emissivity;
    job.bc_type = bc_type;
    job.bc_val = bc_val;
    job.h_conv = h_conv;
    job.t_inf = t_inf;
    job.j_out = j_out;
    job.q_out = q_out;
    job.t_out = t_out;
    job.g_out = g_out;
    job.b0 = b0;
    job.b1 = b1;
    job.N = N;
    job.max_iters = params->max_iters > 0u ? params->max_iters : 40u;
    job.parts = parts;
    job.shared_vf = shared_vf;
    job.tol = params->tol > 0.0f ? (double)params->tol : 1e-5;
    atomic_init(&job.status_flags, 0u);

    if (parts <= 1u) rad_worker(&job, 0u);
    else bm_sme_pool_run(rad_worker, &job, parts);

    uint32_t stf = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (stf != 0u) return flags_to_status(stf);

    double qsum = 0.0;
    uint32_t mit = 0u;
    th_ssq_d merged = {0.0, 0.0, 0.0};
    for (uint32_t t = 0u; t < parts; t++) {
        qsum += job.abs_q_sum[t];
        if (job.max_it_used[t] > mit) mit = job.max_it_used[t];
        ssq_merge_d(&merged, &job.ssq[t]);
    }
    if (qsum_out != NULL) *qsum_out = qsum;
    if (iters_out != NULL) *iters_out = mit;
    if (ssq_sc_out != NULL) *ssq_sc_out = merged.sc;
    if (ssq_ss_out != NULL) *ssq_ss_out = merged.ss;
    if (peak_out != NULL) *peak_out = merged.peak;
    return BM_OK;
}

bm_status bm_cpu_thermo_radiosity_f32(
    const float *view_factors, const float *area, const float *emissivity,
    const uint32_t *bc_type, const float *bc_val, const float *h_conv,
    const float *t_inf, float *j_out, float *q_out, float *t_out, float *g_out,
    const bm_thermo_rad_params *params, bm_thermo_info *info)
{
    bm_status st = bm_thermo_rad_params_check(params);
    if (st != BM_OK) return st;
    if (view_factors == NULL || area == NULL || emissivity == NULL ||
        bc_val == NULL || j_out == NULL || q_out == NULL || t_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, N = params->n_surf;
    const int shared_vf = (params->flags & BM_THERMO_RAD_FLAG_SHARED_VF) != 0u;
    const size_t vf4 = (size_t)(shared_vf ? 1u : B) * N * N * 4u;
    const size_t bn4 = (size_t)B * N * 4u;
    th_ptr_range outs[4] = {
        {j_out, bn4},
        {q_out, bn4},
        {t_out, bn4},
        {g_out, g_out != NULL ? bn4 : 0u},
    };
    th_ptr_range ins[7] = {
        {view_factors, vf4},
        {area, bn4},
        {emissivity, bn4},
        {bc_type, bc_type != NULL ? bn4 : 0u},
        {bc_val, bn4},
        {h_conv, h_conv != NULL ? bn4 : 0u},
        {t_inf, t_inf != NULL ? bn4 : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 7u)) return BM_ERR_ARG;

    double qsum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t mit = 0u;
    st = bm_thermo_cpu_rad_range(view_factors, area, emissivity, bc_type,
                                 bc_val, h_conv, t_inf, j_out, q_out, t_out,
                                 g_out, params, 0u, B, &qsum, &mit, &sc, &ss,
                                 &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = mit;
        info->total_value = qsum;
        th_ssq_d sq = {sc, ss, pk};
        info->output_rms = ssq_rms_d(&sq, (uint64_t)B * N);
        info->output_peak = pk;
    }
    return BM_OK;
}
