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

#include <baremetal/combust.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON Computational Combustion & Chemical Kinetics
// engine. Emits zero SVE instructions outside streaming mode and makes zero
// Apple compute framework calls.

#define CMB_HIDDEN __attribute__((visibility("hidden")))
#define CMB_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define CMB_ST_NONFINITE 1u
#define CMB_ST_RANGE 2u
#define CMB_ST_MEMORY 4u

#define CMB_RU_F32 8.3144626f
#define CMB_PREF_DEF 101325.0f
#define CMB_LOG10E_F32 0.4342944819f
#define CMB_LN10_F32 2.3025850930f
#define CMB_PI_F32 3.1415926536f
#define CMB_ROS2_GAMMA 1.7071067812f

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_cmb_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_cmb_pcores = 1u;

static void detect_cmb_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_COMBUST_MAX_THREADS) cores = BM_COMBUST_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_cmb_pcores = cores;
}

CMB_HIDDEN uint32_t bm_combust_pcores(void)
{
    pthread_once(&g_cmb_pcores_once, detect_cmb_pcores);
    return g_cmb_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_combust_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define CMB_TLS_SLOTS 16u

typedef struct cmb_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} cmb_tls_slot;

typedef struct cmb_tls_pool {
    cmb_tls_slot slots[CMB_TLS_SLOTS];
} cmb_tls_pool;

static pthread_once_t g_cmb_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_cmb_tls_key;

static void cmb_tls_destroy(void *p)
{
    cmb_tls_pool *tp = (cmb_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < CMB_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void cmb_tls_key_init(void)
{
    pthread_key_create(&g_cmb_tls_key, cmb_tls_destroy);
}

static void *cmb_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 64u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_cmb_tls_once, cmb_tls_key_init);
        cmb_tls_pool *tp = (cmb_tls_pool *)pthread_getspecific(g_cmb_tls_key);
        if (tp == NULL) {
            tp = (cmb_tls_pool *)calloc(1u, sizeof(cmb_tls_pool));
            if (tp != NULL) pthread_setspecific(g_cmb_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < CMB_TLS_SLOTS; i++) {
                if (!tp->slots[i].in_use) {
                    if (tp->slots[i].cap < bytes) {
                        void *np = NULL;
                        size_t alc = (bytes + 63u) & ~(size_t)63u;
                        if (posix_memalign(&np, 64u, alc) != 0) return NULL;
                        free(tp->slots[i].ptr);
                        tp->slots[i].ptr = np;
                        tp->slots[i].cap = alc;
                    }
                    tp->slots[i].in_use = 1;
                    *slot_out = (int)i;
                    return tp->slots[i].ptr;
                }
            }
        }
    }
    void *np = NULL;
    size_t alc = (bytes + 63u) & ~(size_t)63u;
    if (posix_memalign(&np, 64u, alc) != 0) return NULL;
    return np;
}

static void cmb_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && slot < (int)CMB_TLS_SLOTS) {
        cmb_tls_pool *tp = (cmb_tls_pool *)pthread_getspecific(g_cmb_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer Overlap, Overflow-Safe Math, SSQ & Pure Normal-Mode NEON Helpers
// ---------------------------------------------------------------------------

typedef struct cmb_ptr_range {
    const void *ptr;
    size_t len;
} cmb_ptr_range;

static inline int ptr_ranges_overlap(cmb_ptr_range a, cmb_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t pa = (uintptr_t)a.ptr, pb = (uintptr_t)b.ptr;
    if (pa < pb) return (pb - pa) < a.len;
    return (pa - pb) < b.len;
}

static int check_ptr_overlaps(const cmb_ptr_range *outs, size_t n_outs,
                              const cmb_ptr_range *ins, size_t n_ins)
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

static inline int f32_pos_derived_ok(float x)
{
    return isfinite(x) && (x >= FLT_MIN) && isfinite(1.0f / x);
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & CMB_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & CMB_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & CMB_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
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

static inline void ssq_merge(double *sc, double *ss, double b_sc, double b_ss)
{
    if (b_sc == 0.0) return;
    if (*sc == 0.0) {
        *sc = b_sc;
        *ss = b_ss;
    } else if (b_sc <= *sc) {
        double r = b_sc / *sc;
        *ss += b_ss * (r * r);
    } else {
        double r = *sc / b_sc;
        *ss = b_ss + (*ss) * (r * r);
        *sc = b_sc;
    }
}

static inline double ssq_rms(double sc, double ss, size_t n)
{
    if (n == 0u || sc == 0.0 || !isfinite(sc) || !isfinite(ss)) return 0.0;
    return sc * sqrt(ss / (double)n);
}

static inline int neon_all_finite(float32x4_t v)
{
    uint32x4_t abs_bits = vandq_u32(vreinterpretq_u32_f32(v), vdupq_n_u32(0x7FFFFFFFu));
    uint32x4_t ok = vcltq_u32(abs_bits, vdupq_n_u32(0x7F800000u));
    return vminvq_u32(ok) != 0u;
}

// Pure normal-mode ARM64 NEON expf (Cody-Waite reduction, degree-6 minimax,
// split 2^n scaling for full float32 normal range). Preserves NaN and +/-Inf.
static inline float32x4_t neon_exp_f32(float32x4_t x)
{
    const float32x4_t hi = vdupq_n_f32(88.722839f);
    const float32x4_t lo = vdupq_n_f32(-87.336544f);
    uint32x4_t is_nan = vmvnq_u32(vceqq_f32(x, x));
    uint32x4_t under = vcltq_f32(x, lo);
    uint32x4_t over = vcgtq_f32(x, hi);
    float32x4_t xc = vminq_f32(vmaxq_f32(x, lo), hi);
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);

    float32x4_t fn = vrndnq_f32(vmulq_f32(xc, log2e));
    float32x4_t r = vmlsq_f32(xc, fn, ln2_hi);
    r = vmlsq_f32(r, fn, ln2_lo);

    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vmlaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
    p = vmlaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vmlaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vmlaq_f32(vdupq_n_f32(1.0f), p, r);

    int32x4_t ni = vcvtq_s32_f32(fn);
    int32x4_t n1 = vshrq_n_s32(ni, 1);
    int32x4_t n2 = vsubq_s32(ni, n1);
    float32x4_t s1 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n1, vdupq_n_s32(127)), 23));
    float32x4_t s2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(n2, vdupq_n_s32(127)), 23));
    float32x4_t res = vmulq_f32(vmulq_f32(p, s1), s2);
    res = vbslq_f32(under, vdupq_n_f32(0.0f), res);
    res = vbslq_f32(over, vdupq_n_f32(INFINITY), res);
    return vbslq_f32(is_nan, x, res);
}

// Pure normal-mode ARM64 NEON logf for strictly positive finite normal x >= FLT_MIN.
// Uses u = (m - 1)/(m + 1) on [sqrt(0.5), sqrt(2)] for < 1 ULP accuracy; preserves
// IEEE-754 special values (NaN, +/-Inf, 0, negative).
static inline float32x4_t neon_log_f32(float32x4_t x)
{
    uint32x4_t is_nan = vmvnq_u32(vceqq_f32(x, x));
    uint32x4_t is_inf = vceqq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x7F800000u));
    uint32x4_t is_neg = vcltq_f32(x, vdupq_n_f32(0.0f));
    uint32x4_t is_zero = vceqq_f32(x, vdupq_n_f32(0.0f));

    int32x4_t xi = vreinterpretq_s32_f32(x);
    int32x4_t exp_i = vsubq_s32(vshrq_n_s32(xi, 23), vdupq_n_s32(127));
    int32x4_t mant_i = vorrq_s32(vandq_s32(xi, vdupq_n_s32(0x007FFFFF)),
                                 vdupq_n_s32(0x3F800000));
    float32x4_t m = vreinterpretq_f32_s32(mant_i);

    uint32x4_t big = vcgtq_f32(m, vdupq_n_f32(1.4142135624f));
    m = vbslq_f32(big, vmulq_f32(m, vdupq_n_f32(0.5f)), m);
    exp_i = vbslq_s32(big, vaddq_s32(exp_i, vdupq_n_s32(1)), exp_i);

    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t u = vdivq_f32(vsubq_f32(m, one), vaddq_f32(m, one));
    float32x4_t u2 = vmulq_f32(u, u);
    float32x4_t q = vdupq_n_f32(1.0f / 9.0f);
    q = vmlaq_f32(vdupq_n_f32(1.0f / 7.0f), q, u2);
    q = vmlaq_f32(vdupq_n_f32(1.0f / 5.0f), q, u2);
    q = vmlaq_f32(vdupq_n_f32(1.0f / 3.0f), q, u2);
    q = vmlaq_f32(one, q, u2);
    float32x4_t lnm = vmulq_f32(vmulq_f32(vdupq_n_f32(2.0f), u), q);
    float32x4_t res = vmlaq_f32(lnm, vcvtq_f32_s32(exp_i), vdupq_n_f32(0.6931471806f));
    res = vbslq_f32(is_zero, vdupq_n_f32(-INFINITY), res);
    res = vbslq_f32(is_inf, vdupq_n_f32(INFINITY), res);
    return vbslq_f32(vorrq_u32(is_nan, is_neg), vdupq_n_f32(NAN), res);
}

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (ARG -> NONFINITE -> RANGE)
// ---------------------------------------------------------------------------

bm_combust_kinetics_params
bm_combust_kinetics_params_default(uint32_t n_cells, uint32_t n_species,
                                   uint32_t n_rxns)
{
    bm_combust_kinetics_params p;
    memset(&p, 0, sizeof p);
    p.n_cells = n_cells;
    p.n_species = n_species;
    p.n_rxns = n_rxns;
    p.p_ref = CMB_PREF_DEF;
    return p;
}

bm_combust_ignite_params
bm_combust_ignite_params_default(uint32_t n_cells, uint32_t n_species,
                                 uint32_t n_rxns, uint32_t n_steps, float dt)
{
    bm_combust_ignite_params p;
    memset(&p, 0, sizeof p);
    p.n_cells = n_cells;
    p.n_species = n_species;
    p.n_rxns = n_rxns;
    p.n_steps = n_steps;
    p.max_substeps = 0u;
    p.dt = dt;
    p.rtol = 1.0e-4f;
    p.atol = 1.0e-8f;
    p.p_ref = CMB_PREF_DEF;
    p.reactor_mode = BM_COMBUST_IGNITE_HP;
    return p;
}

bm_combust_equil_params bm_combust_equil_params_default(uint32_t n_states,
                                                        uint32_t n_species,
                                                        uint32_t n_elems)
{
    bm_combust_equil_params p;
    memset(&p, 0, sizeof p);
    p.n_states = n_states;
    p.n_species = n_species;
    p.n_elems = n_elems;
    p.max_iters = 40u;
    p.tol = 1.0e-6f;
    p.p_ref = CMB_PREF_DEF;
    p.t_min = 150.0f;
    p.t_max = 10000.0f;
    p.equil_mode = BM_COMBUST_EQUIL_TP;
    return p;
}

bm_combust_flame1d_params
bm_combust_flame1d_params_default(uint32_t n_flames, uint32_t n_cells,
                                  uint32_t n_steps, float dx, float dt)
{
    bm_combust_flame1d_params p;
    memset(&p, 0, sizeof p);
    p.n_flames = n_flames;
    p.n_cells = n_cells;
    p.n_steps = n_steps;
    p.dx = dx;
    p.dt = dt;
    p.lewis_f = 1.0f;
    p.lewis_o = 1.0f;
    p.lewis_p = 1.0f;
    p.flame_mode = BM_COMBUST_FLAME1D_FLAMELET;
    return p;
}

bm_combust_detonation_params
bm_combust_detonation_params_default(uint32_t n_tubes, uint32_t n_cells,
                                     uint32_t n_steps, float dx, float dt)
{
    bm_combust_detonation_params p;
    memset(&p, 0, sizeof p);
    p.n_tubes = n_tubes;
    p.n_cells = n_cells;
    p.n_steps = n_steps;
    p.dx = dx;
    p.dt = dt;
    p.bc_mode = BM_COMBUST_DET_BC_WALL;
    return p;
}

bm_combust_spray_params bm_combust_spray_params_default(uint32_t n_drops,
                                                        uint32_t n_steps,
                                                        float dt)
{
    bm_combust_spray_params p;
    memset(&p, 0, sizeof p);
    p.n_drops = n_drops;
    p.n_steps = n_steps;
    p.dt = dt;
    p.rho_l = 700.0f;
    p.cp_l = 2200.0f;
    p.lv_heat = 3.2e5f;
    p.t_boil = 371.6f;
    p.p_ref = CMB_PREF_DEF;
    p.w_vap = 0.1002f;
    p.w_gas = 0.02897f;
    p.cp_vap = 2000.0f;
    p.cp_gas = 1100.0f;
    p.k_gas = 0.06f;
    p.schmidt = 0.75f;
    p.prandtl = 0.72f;
    p.beta_coag = 0.0f;
    p.k_nuc = 0.0f;
    p.m_nuc = 1.0e-22f;
    p.k_sg = 0.0f;
    p.k_ox = 0.0f;
    return p;
}

bm_status bm_combust_kinetics_params_check(const bm_combust_kinetics_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_cells < 1u || p->n_cells > BM_COMBUST_KIN_MAX_CELLS ||
        p->n_species < 1u || p->n_species > BM_COMBUST_KIN_MAX_SPECIES ||
        p->n_rxns < 1u || p->n_rxns > BM_COMBUST_KIN_MAX_RXNS ||
        p->threads > BM_COMBUST_MAX_THREADS || p->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->p_ref)) return BM_ERR_NONFINITE;
    float pref = p->p_ref == 0.0f ? CMB_PREF_DEF : p->p_ref;
    if (p->p_ref < 0.0f || !f32_pos_derived_ok(pref) ||
        !f32_pos_derived_ok(pref / CMB_RU_F32)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_combust_ignite_params_check(const bm_combust_ignite_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_cells < 1u || p->n_cells > BM_COMBUST_IGN_MAX_CELLS ||
        p->n_species < BM_COMBUST_IGN_MIN_SPECIES ||
        p->n_species > BM_COMBUST_IGN_MAX_SPECIES || p->n_rxns < 1u ||
        p->n_rxns > BM_COMBUST_IGN_MAX_RXNS || p->n_steps < 1u ||
        p->n_steps > BM_COMBUST_IGN_MAX_STEPS ||
        p->max_substeps > BM_COMBUST_IGN_MAX_SUBSTEPS ||
        p->reactor_mode > BM_COMBUST_IGNITE_UV ||
        p->threads > BM_COMBUST_MAX_THREADS ||
        (p->flags & ~(BM_COMBUST_IGN_FLAG_ADAPTIVE |
                      BM_COMBUST_IGN_FLAG_ENERGY_PROJ)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt) || !isfinite(p->rtol) || !isfinite(p->atol) ||
        !isfinite(p->p_ref)) {
        return BM_ERR_NONFINITE;
    }
    float pref = p->p_ref == 0.0f ? CMB_PREF_DEF : p->p_ref;
    if (!f32_pos_derived_ok(p->dt) || p->rtol < 0.0f || p->atol < 0.0f ||
        p->p_ref < 0.0f || !f32_pos_derived_ok(pref) ||
        !f32_pos_derived_ok(pref / CMB_RU_F32) ||
        !isfinite(p->dt * (float)p->n_steps)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_combust_equil_params_check(const bm_combust_equil_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_states < 1u || p->n_states > BM_COMBUST_EQ_MAX_STATES ||
        p->n_species < BM_COMBUST_EQ_MIN_SPECIES ||
        p->n_species > BM_COMBUST_EQ_MAX_SPECIES ||
        p->n_elems < BM_COMBUST_EQ_MIN_ELEMS ||
        p->n_elems > BM_COMBUST_EQ_MAX_ELEMS || p->n_elems > p->n_species ||
        p->max_iters > BM_COMBUST_EQ_MAX_ITERS ||
        p->equil_mode > BM_COMBUST_EQUIL_HP ||
        p->threads > BM_COMBUST_MAX_THREADS ||
        (p->flags & ~BM_COMBUST_EQ_FLAG_FIXED_ITERS) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->tol) || !isfinite(p->p_ref) || !isfinite(p->t_min) ||
        !isfinite(p->t_max)) {
        return BM_ERR_NONFINITE;
    }
    float pref = p->p_ref == 0.0f ? CMB_PREF_DEF : p->p_ref;
    float tmin = p->t_min == 0.0f ? 150.0f : p->t_min;
    float tmax = p->t_max == 0.0f ? 10000.0f : p->t_max;
    if (p->tol < 0.0f || p->p_ref < 0.0f || p->t_min < 0.0f ||
        p->t_max < 0.0f || !f32_pos_derived_ok(pref) ||
        !f32_pos_derived_ok(tmin) || !f32_pos_derived_ok(tmax) ||
        tmin >= tmax || !isfinite(tmax * CMB_RU_F32)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_combust_flame1d_params_check(const bm_combust_flame1d_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_flames < 1u || p->n_flames > BM_COMBUST_FLAME_MAX_FLAMES ||
        p->n_cells < BM_COMBUST_FLAME_MIN_CELLS ||
        p->n_cells > BM_COMBUST_FLAME_MAX_CELLS ||
        (uint64_t)p->n_flames * (uint64_t)p->n_cells >
            BM_COMBUST_FLAME_MAX_TOTAL ||
        p->n_steps < 1u || p->n_steps > BM_COMBUST_FLAME_MAX_STEPS ||
        p->flame_mode > BM_COMBUST_FLAME1D_PREMIXED ||
        p->threads > BM_COMBUST_MAX_THREADS ||
        (p->flags & ~(BM_COMBUST_FLAME_FLAG_UNIMOL |
                      BM_COMBUST_FLAME_FLAG_FROZEN |
                      BM_COMBUST_FLAME_FLAG_CONST_CHI |
                      BM_COMBUST_FLAME_FLAG_CONST_RHO)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dx) || !isfinite(p->dt) || !isfinite(p->lewis_f) ||
        !isfinite(p->lewis_o) || !isfinite(p->lewis_p)) {
        return BM_ERR_NONFINITE;
    }
    float dx = p->dx;
    if (p->flame_mode == BM_COMBUST_FLAME1D_FLAMELET && dx == 0.0f) {
        dx = 1.0f / (float)(p->n_cells - 1u);
    }
    float lef = p->lewis_f == 0.0f ? 1.0f : p->lewis_f;
    float leo = p->lewis_o == 0.0f ? 1.0f : p->lewis_o;
    float lep = p->lewis_p == 0.0f ? 1.0f : p->lewis_p;
    if (p->dx < 0.0f || p->lewis_f < 0.0f || p->lewis_o < 0.0f ||
        p->lewis_p < 0.0f || !f32_pos_derived_ok(dx) ||
        !f32_pos_derived_ok(dx * dx) || !isfinite((1.0f / dx) / dx) ||
        !f32_pos_derived_ok(p->dt) || !isfinite(p->dt / dx) ||
        !isfinite((p->dt / dx) / dx) || !f32_pos_derived_ok(lef) ||
        !f32_pos_derived_ok(leo) || !f32_pos_derived_ok(lep)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status
bm_combust_detonation_params_check(const bm_combust_detonation_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_tubes < 1u || p->n_tubes > BM_COMBUST_DET_MAX_TUBES ||
        p->n_cells < BM_COMBUST_DET_MIN_CELLS ||
        p->n_cells > BM_COMBUST_DET_MAX_CELLS ||
        (uint64_t)p->n_tubes * (uint64_t)p->n_cells >
            BM_COMBUST_DET_MAX_TOTAL ||
        p->n_steps < 1u || p->n_steps > BM_COMBUST_DET_MAX_STEPS ||
        p->bc_mode > BM_COMBUST_DET_BC_PERIODIC ||
        p->threads > BM_COMBUST_MAX_THREADS ||
        (p->flags & ~(BM_COMBUST_DET_FLAG_FIRST_ORDER |
                      BM_COMBUST_DET_FLAG_VAN_LEER |
                      BM_COMBUST_DET_FLAG_ORDER2_RXN)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dx) || !isfinite(p->dt)) return BM_ERR_NONFINITE;
    if (!f32_pos_derived_ok(p->dx) || !f32_pos_derived_ok(p->dt) ||
        !isfinite(p->dt / p->dx)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_combust_spray_params_check(const bm_combust_spray_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_drops < 1u || p->n_drops > BM_COMBUST_SPRAY_MAX_DROPS ||
        p->n_steps < 1u || p->n_steps > BM_COMBUST_SPRAY_MAX_STEPS ||
        p->threads > BM_COMBUST_MAX_THREADS ||
        (p->flags & ~(BM_COMBUST_SPRAY_FLAG_STOKES |
                      BM_COMBUST_SPRAY_FLAG_ISOTHERMAL |
                      BM_COMBUST_SPRAY_FLAG_NO_EVAP)) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt) || !isfinite(p->rho_l) || !isfinite(p->cp_l) ||
        !isfinite(p->lv_heat) || !isfinite(p->t_boil) || !isfinite(p->p_ref) ||
        !isfinite(p->w_vap) || !isfinite(p->w_gas) || !isfinite(p->cp_vap) ||
        !isfinite(p->cp_gas) || !isfinite(p->k_gas) || !isfinite(p->schmidt) ||
        !isfinite(p->prandtl) || !isfinite(p->beta_coag) ||
        !isfinite(p->k_nuc) || !isfinite(p->m_nuc) || !isfinite(p->k_sg) ||
        !isfinite(p->k_ox)) {
        return BM_ERR_NONFINITE;
    }
    float pref = p->p_ref == 0.0f ? CMB_PREF_DEF : p->p_ref;
    if (p->p_ref < 0.0f || !f32_pos_derived_ok(p->dt) ||
        !f32_pos_derived_ok(p->rho_l) || !f32_pos_derived_ok(p->cp_l) ||
        !f32_pos_derived_ok(p->lv_heat) || !f32_pos_derived_ok(p->t_boil) ||
        !f32_pos_derived_ok(pref) || !f32_pos_derived_ok(p->w_vap) ||
        !f32_pos_derived_ok(p->w_gas) || !f32_pos_derived_ok(p->cp_vap) ||
        !f32_pos_derived_ok(p->cp_gas) || !f32_pos_derived_ok(p->k_gas) ||
        !f32_pos_derived_ok(p->schmidt) || !f32_pos_derived_ok(p->prandtl) ||
        p->beta_coag < 0.0f || p->k_nuc < 0.0f || p->m_nuc < 0.0f ||
        p->k_sg < 0.0f || p->k_ox < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (p->k_nuc > 0.0f && !f32_pos_derived_ok(p->m_nuc)) return BM_ERR_RANGE;
    if (!isfinite(p->rho_l * p->cp_l) || !isfinite(p->lv_heat * p->w_vap) ||
        !isfinite((p->lv_heat * p->w_vap) / CMB_RU_F32) ||
        !isfinite(p->rho_l * p->schmidt) ||
        !f32_pos_derived_ok(p->rho_l * p->schmidt) ||
        !isfinite(p->cp_vap / p->cp_gas) ||
        !isfinite(p->prandtl / p->schmidt) ||
        !isfinite(p->beta_coag * p->dt)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shared Thermochemistry, Reaction Table Validation & Dense LU Helpers
// ---------------------------------------------------------------------------

typedef struct cmb_sp_entry {
    uint8_t idx;
    float nu;
} cmb_sp_entry;

#define CMB_MAX_SPARSE_TERMS 8u

typedef struct cmb_rxn_compact {
    float a_inf, b_inf, ea_r_inf;
    float a_0, b_0, ea_r_0;
    float alpha_t, t3, t1, t2;
    uint8_t rxn_type;
    uint8_t reversible;
    uint8_t n_fwd;
    uint8_t n_rev;
    uint8_t is_sparse;
    float dnu_sum;
    cmb_sp_entry fwd[CMB_MAX_SPARSE_TERMS];
    cmb_sp_entry rev[CMB_MAX_SPARSE_TERMS];
} cmb_rxn_compact;

static uint32_t validate_nasa7_table(const float *nasa7, uint32_t ns)
{
    uint32_t st = 0u;
    for (uint32_t k = 0u; k < ns; k++) {
        const float *nk = nasa7 + (size_t)k * BM_COMBUST_NASA7_STRIDE;
        for (uint32_t j = 0u; j < BM_COMBUST_NASA7_STRIDE; j++) {
            if (!isfinite(nk[j])) st |= CMB_ST_NONFINITE;
        }
        if ((st & CMB_ST_NONFINITE) == 0u) {
            if (!f32_pos_derived_ok(nk[0]) || !f32_pos_derived_ok(nk[1])) {
                st |= CMB_ST_RANGE;
            }
        }
    }
    return st;
}

static uint32_t validate_and_compact_rxns(const float *rxn_cfg,
                                          const float *nu_fwd,
                                          const float *nu_rev,
                                          const float *tb_eff, uint32_t ns,
                                          uint32_t nr, cmb_rxn_compact *out)
{
    uint32_t st = 0u;
    for (uint32_t r = 0u; r < nr; r++) {
        const float *rc = rxn_cfg + (size_t)r * BM_COMBUST_RXN_STRIDE;
        for (uint32_t j = 0u; j < BM_COMBUST_RXN_STRIDE; j++) {
            if (!isfinite(rc[j])) st |= CMB_ST_NONFINITE;
        }
        const float *nf = nu_fwd + (size_t)r * ns;
        const float *nrv = nu_rev + (size_t)r * ns;
        const float *tb = tb_eff != NULL ? tb_eff + (size_t)r * ns : NULL;
        for (uint32_t k = 0u; k < ns; k++) {
            if (!isfinite(nf[k]) || !isfinite(nrv[k])) st |= CMB_ST_NONFINITE;
            if (tb != NULL && !isfinite(tb[k])) st |= CMB_ST_NONFINITE;
        }
        if ((st & CMB_ST_NONFINITE) != 0u) continue;

        float rtype_f = rc[10];
        float rev_f = rc[11];
        int rtype = (int)rtype_f;
        int rev = (int)rev_f;
        if ((float)rtype != rtype_f || rtype < 0 || rtype > 3 ||
            (float)rev != rev_f || (rev != 0 && rev != 1)) {
            st |= CMB_ST_RANGE;
            continue;
        }
        float a_inf = rc[0], b_inf = rc[1], ea_inf = rc[2];
        float a_0 = rc[3], b_0 = rc[4], ea_0 = rc[5];
        float al_t = rc[6], t3 = rc[7], t1 = rc[8], t2 = rc[9];
        if (a_inf < 0.0f || !isfinite(ea_inf / CMB_RU_F32)) {
            st |= CMB_ST_RANGE;
        }
        if (rtype == BM_COMBUST_RXN_LINDEMANN || rtype == BM_COMBUST_RXN_TROE) {
            if (!f32_pos_derived_ok(a_inf) || a_0 < 0.0f ||
                !isfinite(ea_0 / CMB_RU_F32)) {
                st |= CMB_ST_RANGE;
            }
        }
        if (rtype == BM_COMBUST_RXN_TROE) {
            if (al_t < 0.0f || al_t > 1.0f || !f32_pos_derived_ok(t3) ||
                !f32_pos_derived_ok(t1) || t2 < 0.0f) {
                st |= CMB_ST_RANGE;
            }
        }
        uint8_t cf = 0u, cr = 0u, sparse_ok = 1u;
        float dnu_sum = 0.0f;
        for (uint32_t k = 0u; k < ns; k++) {
            if (nf[k] < 0.0f || nrv[k] < 0.0f) st |= CMB_ST_RANGE;
            if (tb != NULL && tb[k] < 0.0f) st |= CMB_ST_RANGE;
            dnu_sum += nrv[k] - nf[k];
            if (nf[k] > 0.0f) {
                if (cf < CMB_MAX_SPARSE_TERMS) {
                    out[r].fwd[cf].idx = (uint8_t)k;
                    out[r].fwd[cf].nu = nf[k];
                    cf++;
                } else {
                    sparse_ok = 0u;
                }
            }
            if (nrv[k] > 0.0f) {
                if (cr < CMB_MAX_SPARSE_TERMS) {
                    out[r].rev[cr].idx = (uint8_t)k;
                    out[r].rev[cr].nu = nrv[k];
                    cr++;
                } else {
                    sparse_ok = 0u;
                }
            }
        }
        out[r].a_inf = a_inf;
        out[r].b_inf = b_inf;
        out[r].ea_r_inf = ea_inf / CMB_RU_F32;
        out[r].a_0 = a_0;
        out[r].b_0 = b_0;
        out[r].ea_r_0 = ea_0 / CMB_RU_F32;
        out[r].alpha_t = al_t;
        out[r].t3 = t3;
        out[r].t1 = t1;
        out[r].t2 = t2;
        out[r].rxn_type = (uint8_t)rtype;
        out[r].reversible = (uint8_t)rev;
        out[r].n_fwd = cf;
        out[r].n_rev = cr;
        out[r].is_sparse = sparse_ok;
        out[r].dnu_sum = dnu_sum;
    }
    return st;
}

static inline float cmb_pow_nu(float c, float nu)
{
    if (nu == 1.0f) return c;
    if (nu == 2.0f) return c * c;
    if (nu == 3.0f) return (c * c) * c;
    if (c <= 0.0f) return 0.0f;
    return powf(c, nu);
}

static inline void nasa7_eval_scalar(const float *nk, float T, float lnT,
                                     float *cp_r, float *h_rt, float *s_r,
                                     float *g_rt)
{
    const float *a = (T < nk[0]) ? (nk + 2) : (nk + 9);
    float T2 = T * T;
    float T3 = T2 * T;
    float T4 = T2 * T2;
    float cp = a[0] + T * (a[1] + T * (a[2] + T * (a[3] + T * a[4])));
    float h = a[0] + 0.5f * a[1] * T + (1.0f / 3.0f) * a[2] * T2 +
              0.25f * a[3] * T3 + 0.2f * a[4] * T4 + a[5] / T;
    float s = a[0] * lnT + a[1] * T + 0.5f * a[2] * T2 +
              (1.0f / 3.0f) * a[3] * T3 + 0.25f * a[4] * T4 + a[6];
    *cp_r = cp;
    *h_rt = h;
    *s_r = s;
    *g_rt = h - s;
}

// Partial-pivoting Gaussian elimination on small dense M x M matrix A (row-major).
// Factorizes A in-place and stores pivot permutation piv[0..M-1].
static int dense_lu_factor(float *A, uint32_t M, uint8_t *piv)
{
    for (uint32_t k = 0u; k < M; k++) {
        uint32_t p = k;
        float mx = fabsf(A[k * M + k]);
        for (uint32_t i = k + 1u; i < M; i++) {
            float v = fabsf(A[i * M + k]);
            if (v > mx) {
                mx = v;
                p = i;
            }
        }
        piv[k] = (uint8_t)p;
        if (!isfinite(mx)) return 0;
        if (p != k) {
            for (uint32_t j = 0u; j < M; j++) {
                float t = A[k * M + j];
                A[k * M + j] = A[p * M + j];
                A[p * M + j] = t;
            }
        }
        float diag = A[k * M + k];
        if (fabsf(diag) < 1.0e-30f) {
            diag = diag < 0.0f ? -1.0e-30f : 1.0e-30f;
            A[k * M + k] = diag;
        }
        for (uint32_t i = k + 1u; i < M; i++) {
            float f = A[i * M + k] / diag;
            A[i * M + k] = f;
            for (uint32_t j = k + 1u; j < M; j++) {
                A[i * M + j] -= f * A[k * M + j];
            }
        }
    }
    return 1;
}

static void dense_lu_solve(const float *LU, const uint8_t *piv, uint32_t M,
                           const float *b, float *x)
{
    for (uint32_t i = 0u; i < M; i++) x[i] = b[i];
    for (uint32_t k = 0u; k < M; k++) {
        uint32_t p = piv[k];
        if (p != k) {
            float t = x[k];
            x[k] = x[p];
            x[p] = t;
        }
    }
    for (uint32_t k = 0u; k < M; k++) {
        for (uint32_t i = k + 1u; i < M; i++) {
            x[i] -= LU[i * M + k] * x[k];
        }
    }
    for (int i = (int)M - 1; i >= 0; i--) {
        float sum = x[i];
        for (uint32_t j = (uint32_t)i + 1u; j < M; j++) {
            sum -= LU[(uint32_t)i * M + j] * x[j];
        }
        x[i] = sum / LU[(uint32_t)i * M + (uint32_t)i];
    }
}

// ===========================================================================
// PILLAR 1: Batched Detailed Gas-Phase Chemical Kinetics & NASA-7 Thermo
// ===========================================================================

static inline void eval_troe_falloff(const cmb_rxn_compact *rc, float T,
                                     float lnT, float m_conc, float *kf_out,
                                     float *dkf_dM_out, float *dlnkf_dT_out)
{
    float k_inf = rc->a_inf * expf(rc->b_inf * lnT - rc->ea_r_inf / T);
    float dln_kinf = rc->b_inf / T + rc->ea_r_inf / (T * T);
    if (rc->rxn_type == BM_COMBUST_RXN_ELEMENTARY) {
        *kf_out = k_inf;
        if (dkf_dM_out) *dkf_dM_out = 0.0f;
        if (dlnkf_dT_out) *dlnkf_dT_out = dln_kinf;
        return;
    }
    if (rc->rxn_type == BM_COMBUST_RXN_THIRDBODY) {
        *kf_out = k_inf * m_conc;
        if (dkf_dM_out) *dkf_dM_out = k_inf;
        if (dlnkf_dT_out) *dlnkf_dT_out = dln_kinf;
        return;
    }
    // Lindemann (2) or Troe (3)
    float k_0 = rc->a_0 * expf(rc->b_0 * lnT - rc->ea_r_0 / T);
    float dln_k0 = rc->b_0 / T + rc->ea_r_0 / (T * T);
    if (m_conc <= 0.0f || k_0 <= 0.0f || k_inf <= 0.0f) {
        *kf_out = 0.0f;
        if (dkf_dM_out) *dkf_dM_out = k_0;
        if (dlnkf_dT_out) *dlnkf_dT_out = dln_k0;
        return;
    }
    float pr = (k_0 * m_conc) / k_inf;
    if (!isfinite(pr)) {
        if (isinf(pr) && pr > 0.0f && isfinite(k_inf) && isfinite(k_0) &&
            isfinite(m_conc)) {
            *kf_out = k_inf;
            if (dkf_dM_out) *dkf_dM_out = 0.0f;
            if (dlnkf_dT_out) *dlnkf_dT_out = dln_kinf;
            return;
        }
        *kf_out = NAN;
        if (dkf_dM_out) *dkf_dM_out = NAN;
        if (dlnkf_dT_out) *dlnkf_dT_out = NAN;
        return;
    }
    float op = 1.0f + pr;
    float lind = pr / op; // Pr / (1 + Pr)
    float dln_lind_dPr = 1.0f / (pr * op);
    float F = 1.0f;
    float dlnF_dPr = 0.0f;
    float dlnF_dT_direct = 0.0f;

    if (rc->rxn_type == BM_COMBUST_RXN_TROE) {
        float e3 = expf(-T / rc->t3);
        float e1 = expf(-T / rc->t1);
        float e2 = (rc->t2 > 0.0f) ? expf(-rc->t2 / T) : 0.0f;
        float fcent = (1.0f - rc->alpha_t) * e3 + rc->alpha_t * e1 + e2;
        float fcent_cl = fcent < 1.0e-30f ? 1.0e-30f : fcent;
        float log10_fc = logf(fcent_cl) * CMB_LOG10E_F32;
        float cc = -0.4f - 0.67f * log10_fc;
        float nn = 0.75f - 1.27f * log10_fc;
        const float dd = 0.14f;
        float log10_pr = logf(pr) * CMB_LOG10E_F32;
        float x = log10_pr + cc;
        float den = nn - dd * x;
        float u = (fabsf(den) > 1.0e-12f) ? (x / den) : 0.0f;
        float denom_f = 1.0f + u * u;
        float log10_F = (fabsf(den) > 1.0e-12f) ? (log10_fc / denom_f) : 0.0f;
        F = expf(log10_F * CMB_LN10_F32);
        if (dkf_dM_out || dlnkf_dT_out) {
            if (fabsf(den) > 1.0e-12f) {
                float du_dx = nn / (den * den);
                float dlog10F_dx =
                    (-2.0f * log10_fc * u * du_dx) / (denom_f * denom_f);
                dlnF_dPr = dlog10F_dx / pr; // (LN10 * LOG10E) == 1
                if (dlnkf_dT_out && fcent > 1.0e-30f) {
                    float dfcent_dT =
                        -((1.0f - rc->alpha_t) * e3) / rc->t3 -
                        (rc->alpha_t * e1) / rc->t1 +
                        ((rc->t2 > 0.0f) ? (e2 * rc->t2) / (T * T) : 0.0f);
                    float dlog10fc_dT = (dfcent_dT / fcent) * CMB_LOG10E_F32;
                    float dc_dT = -0.67f * dlog10fc_dT;
                    float dn_dT = -1.27f * dlog10fc_dT;
                    float du_dT = (dc_dT * nn - x * dn_dT) / (den * den);
                    float dlog10F_dT =
                        (dlog10fc_dT * denom_f - 2.0f * log10_fc * u * du_dT) /
                        (denom_f * denom_f);
                    dlnF_dT_direct = dlog10F_dT * CMB_LN10_F32;
                }
            }
        }
    }
    float kf = k_inf * lind * F;
    *kf_out = kf;
    if (dkf_dM_out) {
        float dPr_dM = k_0 / k_inf;
        *dkf_dM_out = kf * (dln_lind_dPr + dlnF_dPr) * dPr_dM;
    }
    if (dlnkf_dT_out) {
        float dlnPr_dT = dln_k0 - dln_kinf;
        *dlnkf_dT_out = dln_kinf + pr * (dln_lind_dPr + dlnF_dPr) * dlnPr_dT +
                        dlnF_dT_direct;
    }
}

typedef struct kin_worker_ctx {
    const float *t_in, *p_in, *y_in, *nasa7_in, *nu_fwd_in, *nu_rev_in,
        *tb_eff_in;
    const cmb_rxn_compact *rxns;
    float *omega_out, *thermo_out, *sp_thermo_out, *jac_out;
    uint32_t c0, c1, ns, nr, parts;
    float p_ref;
    int need_met, all_sparse;
    _Atomic uint32_t st_flags;
    double tot_q[BM_COMBUST_MAX_THREADS];
    double max_t[BM_COMBUST_MAX_THREADS];
    double ssq_sc[BM_COMBUST_MAX_THREADS];
    double ssq_ss[BM_COMBUST_MAX_THREADS];
    double peak_w[BM_COMBUST_MAX_THREADS];
} kin_worker_ctx;

static void kinetics_eval_cell_scalar(const kin_worker_ctx *c, uint32_t idx,
                                      uint32_t *lflags, double *tot_q,
                                      double *max_t, double *sc, double *ss,
                                      double *pk)
{
    const uint32_t ns = c->ns, nr = c->nr;
    float T = c->t_in[idx];
    float P = c->p_in[idx];
    const float *yk = c->y_in + (size_t)idx * ns;
    if (!isfinite(T) || !isfinite(P)) {
        *lflags |= CMB_ST_NONFINITE;
        return;
    }
    uint32_t cell_bad = 0u;
    for (uint32_t k = 0u; k < ns; k++) {
        if (!isfinite(yk[k])) cell_bad |= CMB_ST_NONFINITE;
        else if (yk[k] < 0.0f) cell_bad |= CMB_ST_RANGE;
    }
    if ((cell_bad & CMB_ST_NONFINITE) != 0u) {
        *lflags |= CMB_ST_NONFINITE;
        return;
    }
    if (!f32_pos_derived_ok(T) || !f32_pos_derived_ok(P) ||
        !f32_pos_derived_ok(CMB_RU_F32 * T) || cell_bad != 0u) {
        *lflags |= CMB_ST_RANGE;
        return;
    }

    float lnT = logf(T);
    float rt = CMB_RU_F32 * T;
    float inv_w_sum = 0.0f;
    float cp_k[BM_COMBUST_KIN_MAX_SPECIES];
    float h_k[BM_COMBUST_KIN_MAX_SPECIES];
    float g_rt[BM_COMBUST_KIN_MAX_SPECIES];
    float conc[BM_COMBUST_KIN_MAX_SPECIES];
    float omega[BM_COMBUST_KIN_MAX_SPECIES];

    float *sp_out = c->sp_thermo_out != NULL
                        ? (c->sp_thermo_out +
                           (size_t)idx * ns * BM_COMBUST_SP_THERMO_STRIDE)
                        : NULL;

    for (uint32_t k = 0u; k < ns; k++) {
        const float *nk = c->nasa7_in + (size_t)k * BM_COMBUST_NASA7_STRIDE;
        float wk = nk[1];
        inv_w_sum += yk[k] / wk;
        float cpr, hrt, sr, grt;
        nasa7_eval_scalar(nk, T, lnT, &cpr, &hrt, &sr, &grt);
        cp_k[k] = cpr * CMB_RU_F32;
        h_k[k] = hrt * rt;
        g_rt[k] = grt;
        omega[k] = 0.0f;
        if (sp_out != NULL) {
            sp_out[k * 4u + 0u] = cp_k[k];
            sp_out[k * 4u + 1u] = h_k[k];
            sp_out[k * 4u + 2u] = sr * CMB_RU_F32;
            sp_out[k * 4u + 3u] = grt * rt;
        }
    }
    if (!isfinite(inv_w_sum)) {
        *lflags |= CMB_ST_NONFINITE;
        return;
    }
    if (!f32_pos_derived_ok(inv_w_sum)) {
        *lflags |= CMB_ST_RANGE;
        return;
    }
    float w_mean = 1.0f / inv_w_sum;
    float c_tot = P / rt;
    float rho = c_tot * w_mean;
    float cp_mix = 0.0f;
    for (uint32_t k = 0u; k < ns; k++) {
        float wk = c->nasa7_in[(size_t)k * BM_COMBUST_NASA7_STRIDE + 1u];
        conc[k] = (rho * yk[k]) / wk;
        cp_mix += yk[k] * (cp_k[k] / wk);
    }

    float *jac = c->jac_out != NULL
                     ? (c->jac_out + (size_t)idx * ns * ns)
                     : NULL;
    if (jac != NULL) memset(jac, 0, (size_t)ns * ns * sizeof(float));

    float ln_c_std = logf(c->p_ref) - logf(rt);
    for (uint32_t r = 0u; r < nr; r++) {
        const cmb_rxn_compact *rc = &c->rxns[r];
        const float *nf = c->nu_fwd_in + (size_t)r * ns;
        const float *nrv = c->nu_rev_in + (size_t)r * ns;
        const float *tb =
            c->tb_eff_in != NULL ? (c->tb_eff_in + (size_t)r * ns) : NULL;

        float m_conc = c_tot;
        if (rc->rxn_type != BM_COMBUST_RXN_ELEMENTARY && tb != NULL) {
            m_conc = 0.0f;
            for (uint32_t k = 0u; k < ns; k++) m_conc += tb[k] * conc[k];
        }
        float kf = 0.0f, dkf_dM = 0.0f;
        eval_troe_falloff(rc, T, lnT, m_conc, &kf, jac ? &dkf_dM : NULL, NULL);

        float inv_kc = 0.0f;
        if (rc->reversible) {
            float dg = 0.0f;
            if (rc->is_sparse) {
                for (uint32_t j = 0u; j < rc->n_rev; j++) {
                    dg += rc->rev[j].nu * g_rt[rc->rev[j].idx];
                }
                for (uint32_t j = 0u; j < rc->n_fwd; j++) {
                    dg -= rc->fwd[j].nu * g_rt[rc->fwd[j].idx];
                }
            } else {
                for (uint32_t k = 0u; k < ns; k++) {
                    dg += (nrv[k] - nf[k]) * g_rt[k];
                }
            }
            float ln_kc = -dg + rc->dnu_sum * ln_c_std;
            float neg_ln_kc = -ln_kc;
            if (neg_ln_kc > 80.0f) neg_ln_kc = 80.0f;
            if (neg_ln_kc < -80.0f) neg_ln_kc = -80.0f;
            inv_kc = expf(neg_ln_kc);
        }
        float kr = rc->reversible ? (kf * inv_kc) : 0.0f;

        float prod_f = 1.0f, prod_r = 1.0f;
        if (rc->is_sparse) {
            for (uint32_t j = 0u; j < rc->n_fwd; j++) {
                prod_f *= cmb_pow_nu(conc[rc->fwd[j].idx], rc->fwd[j].nu);
            }
            if (rc->reversible) {
                for (uint32_t j = 0u; j < rc->n_rev; j++) {
                    prod_r *= cmb_pow_nu(conc[rc->rev[j].idx], rc->rev[j].nu);
                }
            }
        } else {
            for (uint32_t k = 0u; k < ns; k++) {
                if (nf[k] > 0.0f) prod_f *= cmb_pow_nu(conc[k], nf[k]);
                if (rc->reversible && nrv[k] > 0.0f) {
                    prod_r *= cmb_pow_nu(conc[k], nrv[k]);
                }
            }
        }

        float qf = kf * prod_f;
        float qr = rc->reversible ? (kr * prod_r) : 0.0f;
        float qnet = qf - qr;

        if (rc->is_sparse) {
            for (uint32_t j = 0u; j < rc->n_rev; j++) {
                omega[rc->rev[j].idx] += rc->rev[j].nu * qnet;
            }
            for (uint32_t j = 0u; j < rc->n_fwd; j++) {
                omega[rc->fwd[j].idx] -= rc->fwd[j].nu * qnet;
            }
        } else {
            for (uint32_t k = 0u; k < ns; k++) {
                float dnu = nrv[k] - nf[k];
                if (dnu != 0.0f) omega[k] += dnu * qnet;
            }
        }

        if (jac != NULL) {
            // Exact d(qnet)/dC_j for every j
            float dq_dC[BM_COMBUST_KIN_MAX_SPECIES];
            float dkr_dM = rc->reversible ? (dkf_dM * inv_kc) : 0.0f;
            float m_term = dkf_dM * prod_f - dkr_dM * prod_r;
            for (uint32_t j = 0u; j < ns; j++) {
                float dqf = 0.0f, dqr = 0.0f;
                if (nf[j] > 0.0f) {
                    float pf_j = 1.0f;
                    for (uint32_t m = 0u; m < ns; m++) {
                        if (m == j) {
                            if (nf[j] > 1.0f) {
                                pf_j *= cmb_pow_nu(conc[j], nf[j] - 1.0f);
                            } else if (nf[j] < 1.0f) {
                                pf_j *= (conc[j] > 0.0f)
                                            ? powf(conc[j], nf[j] - 1.0f)
                                            : 0.0f;
                            }
                        } else if (nf[m] > 0.0f) {
                            pf_j *= cmb_pow_nu(conc[m], nf[m]);
                        }
                    }
                    dqf = kf * nf[j] * pf_j;
                }
                if (rc->reversible && nrv[j] > 0.0f) {
                    float pr_j = 1.0f;
                    for (uint32_t m = 0u; m < ns; m++) {
                        if (m == j) {
                            if (nrv[j] > 1.0f) {
                                pr_j *= cmb_pow_nu(conc[j], nrv[j] - 1.0f);
                            } else if (nrv[j] < 1.0f) {
                                pr_j *= (conc[j] > 0.0f)
                                            ? powf(conc[j], nrv[j] - 1.0f)
                                            : 0.0f;
                            }
                        } else if (nrv[m] > 0.0f) {
                            pr_j *= cmb_pow_nu(conc[m], nrv[m]);
                        }
                    }
                    dqr = kr * nrv[j] * pr_j;
                }
                float eff_j = (rc->rxn_type != BM_COMBUST_RXN_ELEMENTARY)
                                  ? (tb != NULL ? tb[j] : 1.0f)
                                  : 0.0f;
                dq_dC[j] = (dqf - dqr) + m_term * eff_j;
            }
            for (uint32_t i = 0u; i < ns; i++) {
                float dnu_i = nrv[i] - nf[i];
                if (dnu_i == 0.0f) continue;
                float *jrow = jac + (size_t)i * ns;
                for (uint32_t j = 0u; j < ns; j++) {
                    jrow[j] += dnu_i * dq_dC[j];
                }
            }
        }
    }

    float q_dot = 0.0f;
    float *wout = c->omega_out + (size_t)idx * ns;
    for (uint32_t k = 0u; k < ns; k++) {
        if (!isfinite(omega[k])) *lflags |= CMB_ST_NONFINITE;
        wout[k] = omega[k];
        q_dot -= h_k[k] * omega[k];
        if (c->need_met && isfinite(omega[k])) {
            ssq_add(sc, ss, (double)omega[k]);
            double av = fabs((double)omega[k]);
            if (av > *pk) *pk = av;
        }
    }
    if (!isfinite(rho) || !isfinite(w_mean) || !isfinite(cp_mix) ||
        !isfinite(q_dot)) {
        *lflags |= CMB_ST_NONFINITE;
    }
    if (c->thermo_out != NULL) {
        float *to = c->thermo_out + (size_t)idx * BM_COMBUST_THERMO_STRIDE;
        to[0] = rho;
        to[1] = w_mean;
        to[2] = cp_mix;
        to[3] = q_dot;
    }
    if (sp_out != NULL) {
        for (uint32_t j = 0u; j < ns * 4u; j++) {
            if (!isfinite(sp_out[j])) *lflags |= CMB_ST_NONFINITE;
        }
    }
    if (jac != NULL) {
        for (uint32_t j = 0u; j < ns * ns; j++) {
            if (!isfinite(jac[j])) *lflags |= CMB_ST_NONFINITE;
        }
    }
    if (c->need_met && isfinite(q_dot)) {
        *tot_q += (double)q_dot;
        if ((double)T > *max_t) *max_t = (double)T;
    }
}

static inline float32x4_t neon_pow_nu(float32x4_t c, float nu)
{
    if (nu == 1.0f) return c;
    if (nu == 2.0f) return vmulq_f32(c, c);
    if (nu == 3.0f) return vmulq_f32(vmulq_f32(c, c), c);
    float tmp[4];
    vst1q_f32(tmp, c);
    for (int i = 0; i < 4; i++) tmp[i] = cmb_pow_nu(tmp[i], nu);
    return vld1q_f32(tmp);
}

static void kinetics_worker(void *vctx, uint32_t pid)
{
    kin_worker_ctx *c = (kin_worker_ctx *)vctx;
    const uint32_t total = c->c1 - c->c0;
    const uint32_t b0 = c->c0 + (uint32_t)(((uint64_t)total * pid) / c->parts);
    const uint32_t b1 =
        c->c0 + (uint32_t)(((uint64_t)total * (pid + 1u)) / c->parts);
    const uint32_t ns = c->ns, nr = c->nr;

    uint32_t lflags = 0u;
    double tot_q = 0.0, max_t = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    const int can_neon =
        (c->sp_thermo_out == NULL && c->jac_out == NULL && c->all_sparse);

    uint32_t idx = b0;
    if (can_neon) {
        for (; idx + 4u <= b1; idx += 4u) {
            float32x4_t Tv = vld1q_f32(c->t_in + idx);
            float32x4_t Pv = vld1q_f32(c->p_in + idx);
            if (!neon_all_finite(Tv) || !neon_all_finite(Pv)) {
                for (uint32_t q = 0u; q < 4u; q++) {
                    kinetics_eval_cell_scalar(c, idx + q, &lflags, &tot_q,
                                              &max_t, &sc, &ss, &pk);
                }
                continue;
            }
            uint32x4_t t_ok = vcgeq_f32(Tv, vdupq_n_f32(FLT_MIN));
            uint32x4_t p_ok = vcgeq_f32(Pv, vdupq_n_f32(FLT_MIN));
            float32x4_t rt = vmulq_f32(Tv, vdupq_n_f32(CMB_RU_F32));
            if (vminvq_u32(vandq_u32(t_ok, p_ok)) == 0u ||
                !neon_all_finite(rt) ||
                !neon_all_finite(vdivq_f32(vdupq_n_f32(1.0f), Tv)) ||
                !neon_all_finite(vdivq_f32(vdupq_n_f32(1.0f), Pv)) ||
                !neon_all_finite(vdivq_f32(vdupq_n_f32(1.0f), rt))) {
                for (uint32_t q = 0u; q < 4u; q++) {
                    kinetics_eval_cell_scalar(c, idx + q, &lflags, &tot_q,
                                              &max_t, &sc, &ss, &pk);
                }
                continue;
            }

            float32x4_t yv[BM_COMBUST_KIN_MAX_SPECIES];
            int y_bad = 0;
            for (uint32_t k = 0u; k < ns; k++) {
                float tmp[4] = {c->y_in[(size_t)(idx + 0u) * ns + k],
                                c->y_in[(size_t)(idx + 1u) * ns + k],
                                c->y_in[(size_t)(idx + 2u) * ns + k],
                                c->y_in[(size_t)(idx + 3u) * ns + k]};
                float32x4_t vk = vld1q_f32(tmp);
                if (!neon_all_finite(vk) ||
                    vminvq_u32(vcgeq_f32(vk, vdupq_n_f32(0.0f))) == 0u) {
                    y_bad = 1;
                    break;
                }
                yv[k] = vk;
            }
            if (y_bad) {
                for (uint32_t q = 0u; q < 4u; q++) {
                    kinetics_eval_cell_scalar(c, idx + q, &lflags, &tot_q,
                                              &max_t, &sc, &ss, &pk);
                }
                continue;
            }

            float32x4_t lnT = neon_log_f32(Tv);
            float32x4_t T2 = vmulq_f32(Tv, Tv);
            float32x4_t T3 = vmulq_f32(T2, Tv);
            float32x4_t T4 = vmulq_f32(T2, T2);
            float32x4_t invT = vdivq_f32(vdupq_n_f32(1.0f), Tv);

            float32x4_t inv_w = vdupq_n_f32(0.0f);
            float32x4_t cp_k[BM_COMBUST_KIN_MAX_SPECIES];
            float32x4_t h_k[BM_COMBUST_KIN_MAX_SPECIES];
            float32x4_t g_rt[BM_COMBUST_KIN_MAX_SPECIES];
            float32x4_t conc[BM_COMBUST_KIN_MAX_SPECIES];
            float32x4_t om[BM_COMBUST_KIN_MAX_SPECIES];

            for (uint32_t k = 0u; k < ns; k++) {
                const float *nk =
                    c->nasa7_in + (size_t)k * BM_COMBUST_NASA7_STRIDE;
                uint32x4_t lo_m = vcltq_f32(Tv, vdupq_n_f32(nk[0]));
                float32x4_t a0 =
                    vbslq_f32(lo_m, vdupq_n_f32(nk[2]), vdupq_n_f32(nk[9]));
                float32x4_t a1 =
                    vbslq_f32(lo_m, vdupq_n_f32(nk[3]), vdupq_n_f32(nk[10]));
                float32x4_t a2 =
                    vbslq_f32(lo_m, vdupq_n_f32(nk[4]), vdupq_n_f32(nk[11]));
                float32x4_t a3 =
                    vbslq_f32(lo_m, vdupq_n_f32(nk[5]), vdupq_n_f32(nk[12]));
                float32x4_t a4 =
                    vbslq_f32(lo_m, vdupq_n_f32(nk[6]), vdupq_n_f32(nk[13]));
                float32x4_t a5 =
                    vbslq_f32(lo_m, vdupq_n_f32(nk[7]), vdupq_n_f32(nk[14]));
                float32x4_t a6 =
                    vbslq_f32(lo_m, vdupq_n_f32(nk[8]), vdupq_n_f32(nk[15]));

                float32x4_t cpr = vmlaq_f32(a3, a4, Tv);
                cpr = vmlaq_f32(a2, cpr, Tv);
                cpr = vmlaq_f32(a1, cpr, Tv);
                cpr = vmlaq_f32(a0, cpr, Tv);

                float32x4_t hrt = vmlaq_f32(a0, vdupq_n_f32(0.5f), vmulq_f32(a1, Tv));
                hrt = vmlaq_f32(hrt, vdupq_n_f32(1.0f / 3.0f), vmulq_f32(a2, T2));
                hrt = vmlaq_f32(hrt, vdupq_n_f32(0.25f), vmulq_f32(a3, T3));
                hrt = vmlaq_f32(hrt, vdupq_n_f32(0.2f), vmulq_f32(a4, T4));
                hrt = vmlaq_f32(hrt, a5, invT);

                float32x4_t sr = vmlaq_f32(a6, a0, lnT);
                sr = vmlaq_f32(sr, a1, Tv);
                sr = vmlaq_f32(sr, vdupq_n_f32(0.5f), vmulq_f32(a2, T2));
                sr = vmlaq_f32(sr, vdupq_n_f32(1.0f / 3.0f), vmulq_f32(a3, T3));
                sr = vmlaq_f32(sr, vdupq_n_f32(0.25f), vmulq_f32(a4, T4));

                cp_k[k] = vmulq_f32(cpr, vdupq_n_f32(CMB_RU_F32));
                h_k[k] = vmulq_f32(hrt, rt);
                g_rt[k] = vsubq_f32(hrt, sr);
                inv_w = vaddq_f32(inv_w, vdivq_f32(yv[k], vdupq_n_f32(nk[1])));
                om[k] = vdupq_n_f32(0.0f);
            }

            if (!neon_all_finite(inv_w) ||
                vminvq_u32(vcgeq_f32(inv_w, vdupq_n_f32(FLT_MIN))) == 0u) {
                for (uint32_t q = 0u; q < 4u; q++) {
                    kinetics_eval_cell_scalar(c, idx + q, &lflags, &tot_q,
                                              &max_t, &sc, &ss, &pk);
                }
                continue;
            }
            float32x4_t w_mean = vdivq_f32(vdupq_n_f32(1.0f), inv_w);
            float32x4_t c_tot = vdivq_f32(Pv, rt);
            float32x4_t rho = vmulq_f32(c_tot, w_mean);
            float32x4_t cp_mix = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < ns; k++) {
                float wk = c->nasa7_in[(size_t)k * BM_COMBUST_NASA7_STRIDE + 1u];
                float32x4_t wkv = vdupq_n_f32(wk);
                conc[k] = vdivq_f32(vmulq_f32(rho, yv[k]), wkv);
                cp_mix = vmlaq_f32(cp_mix, yv[k], vdivq_f32(cp_k[k], wkv));
            }

            float32x4_t ln_c_std =
                vsubq_f32(vdupq_n_f32(logf(c->p_ref)), neon_log_f32(rt));
            for (uint32_t r = 0u; r < nr; r++) {
                const cmb_rxn_compact *rc = &c->rxns[r];
                float32x4_t kf;
                if (rc->rxn_type == BM_COMBUST_RXN_ELEMENTARY) {
                    float32x4_t ex = vsubq_f32(vmulq_f32(vdupq_n_f32(rc->b_inf), lnT),
                                               vmulq_f32(vdupq_n_f32(rc->ea_r_inf), invT));
                    kf = vmulq_f32(vdupq_n_f32(rc->a_inf), neon_exp_f32(ex));
                } else {
                    float32x4_t mv = c_tot;
                    if (c->tb_eff_in != NULL) {
                        const float *tb = c->tb_eff_in + (size_t)r * ns;
                        mv = vdupq_n_f32(0.0f);
                        for (uint32_t k = 0u; k < ns; k++) {
                            if (tb[k] != 0.0f) {
                                mv = vmlaq_f32(mv, vdupq_n_f32(tb[k]), conc[k]);
                            }
                        }
                    }
                    if (rc->rxn_type == BM_COMBUST_RXN_THIRDBODY) {
                        float32x4_t ex =
                            vsubq_f32(vmulq_f32(vdupq_n_f32(rc->b_inf), lnT),
                                      vmulq_f32(vdupq_n_f32(rc->ea_r_inf), invT));
                        kf = vmulq_f32(vmulq_f32(vdupq_n_f32(rc->a_inf),
                                                 neon_exp_f32(ex)),
                                       mv);
                    } else {
                        float t_a[4], lnt_a[4], m_a[4], kf_a[4];
                        vst1q_f32(t_a, Tv);
                        vst1q_f32(lnt_a, lnT);
                        vst1q_f32(m_a, mv);
                        for (int q = 0; q < 4; q++) {
                            eval_troe_falloff(rc, t_a[q], lnt_a[q], m_a[q],
                                              &kf_a[q], NULL, NULL);
                        }
                        kf = vld1q_f32(kf_a);
                    }
                }

                float32x4_t prod_f = vdupq_n_f32(1.0f);
                for (uint32_t j = 0u; j < rc->n_fwd; j++) {
                    prod_f = vmulq_f32(prod_f,
                                       neon_pow_nu(conc[rc->fwd[j].idx],
                                                   rc->fwd[j].nu));
                }
                float32x4_t qnet = vmulq_f32(kf, prod_f);
                if (rc->reversible) {
                    float32x4_t dg = vdupq_n_f32(0.0f);
                    for (uint32_t j = 0u; j < rc->n_rev; j++) {
                        dg = vmlaq_f32(dg, vdupq_n_f32(rc->rev[j].nu),
                                       g_rt[rc->rev[j].idx]);
                    }
                    for (uint32_t j = 0u; j < rc->n_fwd; j++) {
                        dg = vmlsq_f32(dg, vdupq_n_f32(rc->fwd[j].nu),
                                       g_rt[rc->fwd[j].idx]);
                    }
                    float32x4_t raw_nl =
                        vsubq_f32(dg, vmulq_f32(vdupq_n_f32(rc->dnu_sum),
                                                ln_c_std));
                    uint32x4_t nl_fin = vcltq_u32(
                        vandq_u32(vreinterpretq_u32_f32(raw_nl),
                                  vdupq_n_u32(0x7FFFFFFFu)),
                        vdupq_n_u32(0x7F800000u));
                    float32x4_t neg_lnkc = vbslq_f32(
                        nl_fin,
                        vminq_f32(vmaxq_f32(raw_nl, vdupq_n_f32(-80.0f)),
                                  vdupq_n_f32(80.0f)),
                        raw_nl);
                    float32x4_t kr = vmulq_f32(kf, neon_exp_f32(neg_lnkc));
                    float32x4_t prod_r = vdupq_n_f32(1.0f);
                    for (uint32_t j = 0u; j < rc->n_rev; j++) {
                        prod_r = vmulq_f32(prod_r,
                                           neon_pow_nu(conc[rc->rev[j].idx],
                                                       rc->rev[j].nu));
                    }
                    qnet = vmlsq_f32(qnet, kr, prod_r);
                }

                for (uint32_t j = 0u; j < rc->n_rev; j++) {
                    om[rc->rev[j].idx] =
                        vmlaq_f32(om[rc->rev[j].idx],
                                  vdupq_n_f32(rc->rev[j].nu), qnet);
                }
                for (uint32_t j = 0u; j < rc->n_fwd; j++) {
                    om[rc->fwd[j].idx] =
                        vmlsq_f32(om[rc->fwd[j].idx],
                                  vdupq_n_f32(rc->fwd[j].nu), qnet);
                }
            }

            float32x4_t qdot_v = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < ns; k++) {
                if (!neon_all_finite(om[k])) lflags |= CMB_ST_NONFINITE;
                qdot_v = vmlsq_f32(qdot_v, h_k[k], om[k]);
                float tmp[4];
                vst1q_f32(tmp, om[k]);
                for (uint32_t q = 0u; q < 4u; q++) {
                    c->omega_out[(size_t)(idx + q) * ns + k] = tmp[q];
                    if (c->need_met && isfinite(tmp[q])) {
                        ssq_add(&sc, &ss, (double)tmp[q]);
                        double av = fabs((double)tmp[q]);
                        if (av > pk) pk = av;
                    }
                }
            }
            if (!neon_all_finite(rho) || !neon_all_finite(w_mean) ||
                !neon_all_finite(cp_mix) || !neon_all_finite(qdot_v)) {
                lflags |= CMB_ST_NONFINITE;
            }
            if (c->thermo_out != NULL) {
                float ra[4], wa[4], ca[4], qa[4];
                vst1q_f32(ra, rho);
                vst1q_f32(wa, w_mean);
                vst1q_f32(ca, cp_mix);
                vst1q_f32(qa, qdot_v);
                for (uint32_t q = 0u; q < 4u; q++) {
                    float *to =
                        c->thermo_out + (size_t)(idx + q) * BM_COMBUST_THERMO_STRIDE;
                    to[0] = ra[q];
                    to[1] = wa[q];
                    to[2] = ca[q];
                    to[3] = qa[q];
                }
            }
            if (c->need_met) {
                float qa[4], ta[4];
                vst1q_f32(qa, qdot_v);
                vst1q_f32(ta, Tv);
                for (uint32_t q = 0u; q < 4u; q++) {
                    if (isfinite(qa[q])) tot_q += (double)qa[q];
                    if ((double)ta[q] > max_t) max_t = (double)ta[q];
                }
            }
        }
    }

    for (; idx < b1; idx++) {
        kinetics_eval_cell_scalar(c, idx, &lflags, &tot_q, &max_t, &sc, &ss,
                                  &pk);
    }

    if (lflags != 0u) {
        atomic_fetch_or_explicit(&c->st_flags, lflags, memory_order_relaxed);
    }
    if (c->need_met) {
        c->tot_q[pid] = tot_q;
        c->max_t[pid] = max_t;
        c->ssq_sc[pid] = sc;
        c->ssq_ss[pid] = ss;
        c->peak_w[pid] = pk;
    }
}

CMB_HIDDEN bm_status bm_combust_cpu_kinetics_range(
    const float *t_in, const float *p_in, const float *y_in,
    const float *nasa7_in, const float *rxn_cfg_in, const float *nu_fwd_in,
    const float *nu_rev_in, const float *tb_eff_in, float *omega_out,
    float *thermo_out, float *sp_thermo_out, float *jac_out,
    const bm_combust_kinetics_params *params, uint32_t c0, uint32_t c1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (c0 >= c1) return BM_OK;
    const uint32_t ns = params->n_species, nr = params->n_rxns;
    cmb_rxn_compact rxns[BM_COMBUST_KIN_MAX_RXNS];
    uint32_t tab_st = validate_nasa7_table(nasa7_in, ns) |
                      validate_and_compact_rxns(rxn_cfg_in, nu_fwd_in,
                                                nu_rev_in, tb_eff_in, ns, nr,
                                                rxns);
    if ((tab_st & CMB_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((tab_st & CMB_ST_RANGE) != 0u) {
        // Still scan cells for NONFINITE > RANGE priority
        for (uint32_t i = c0; i < c1; i++) {
            if (!isfinite(t_in[i]) || !isfinite(p_in[i])) return BM_ERR_NONFINITE;
            const float *yk = y_in + (size_t)i * ns;
            for (uint32_t k = 0u; k < ns; k++) {
                if (!isfinite(yk[k])) return BM_ERR_NONFINITE;
            }
        }
        return BM_ERR_RANGE;
    }

    int all_sparse = 1;
    for (uint32_t r = 0u; r < nr; r++) {
        if (!rxns[r].is_sparse) {
            all_sparse = 0;
            break;
        }
    }

    const uint32_t cnt = c1 - c0;
    const uint32_t parts = resolve_threads(params->threads, cnt, 32u);
    kin_worker_ctx wc;
    memset(&wc, 0, sizeof wc);
    wc.t_in = t_in;
    wc.p_in = p_in;
    wc.y_in = y_in;
    wc.nasa7_in = nasa7_in;
    wc.nu_fwd_in = nu_fwd_in;
    wc.nu_rev_in = nu_rev_in;
    wc.tb_eff_in = tb_eff_in;
    wc.rxns = rxns;
    wc.omega_out = omega_out;
    wc.thermo_out = thermo_out;
    wc.sp_thermo_out = sp_thermo_out;
    wc.jac_out = jac_out;
    wc.c0 = c0;
    wc.c1 = c1;
    wc.ns = ns;
    wc.nr = nr;
    wc.parts = parts;
    wc.p_ref = params->p_ref == 0.0f ? CMB_PREF_DEF : params->p_ref;
    wc.need_met = (tot_out != NULL);
    wc.all_sparse = all_sparse;
    atomic_init(&wc.st_flags, 0u);

    if (parts <= 1u) {
        kinetics_worker(&wc, 0u);
    } else {
        bm_sme_pool_run(kinetics_worker, &wc, parts);
    }
    bm_status st =
        flags_to_status(atomic_load_explicit(&wc.st_flags, memory_order_relaxed));
    if (st == BM_OK && tot_out != NULL) {
        double tq = 0.0, mt = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t p = 0u; p < parts; p++) {
            tq += wc.tot_q[p];
            if (wc.max_t[p] > mt) mt = wc.max_t[p];
            ssq_merge(&sc, &ss, wc.ssq_sc[p], wc.ssq_ss[p]);
            if (wc.peak_w[p] > pk) pk = wc.peak_w[p];
        }
        *tot_out = tq;
        *aux_out = mt;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return st;
}

bm_status bm_cpu_combust_kinetics_f32(
    const float *t_in, const float *p_in, const float *y_in,
    const float *nasa7_in, const float *rxn_cfg_in, const float *nu_fwd_in,
    const float *nu_rev_in, const float *tb_eff_in, float *omega_out,
    float *thermo_out, float *sp_thermo_out, float *jac_out,
    const bm_combust_kinetics_params *params, bm_combust_info *info)
{
    bm_status st = bm_combust_kinetics_params_check(params);
    if (st != BM_OK) return st;
    if (t_in == NULL || p_in == NULL || y_in == NULL || nasa7_in == NULL ||
        rxn_cfg_in == NULL || nu_fwd_in == NULL || nu_rev_in == NULL ||
        omega_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nc = params->n_cells, ns = params->n_species, nr = params->n_rxns;
    cmb_ptr_range ins[8] = {
        {t_in, nc * 4u},
        {p_in, nc * 4u},
        {y_in, nc * ns * 4u},
        {nasa7_in, ns * BM_COMBUST_NASA7_STRIDE * 4u},
        {rxn_cfg_in, nr * BM_COMBUST_RXN_STRIDE * 4u},
        {nu_fwd_in, nr * ns * 4u},
        {nu_rev_in, nr * ns * 4u},
        {tb_eff_in, tb_eff_in ? nr * ns * 4u : 0u},
    };
    cmb_ptr_range outs[4] = {
        {omega_out, nc * ns * 4u},
        {thermo_out, thermo_out ? nc * BM_COMBUST_THERMO_STRIDE * 4u : 0u},
        {sp_thermo_out,
         sp_thermo_out ? nc * ns * BM_COMBUST_SP_THERMO_STRIDE * 4u : 0u},
        {jac_out, jac_out ? nc * ns * ns * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 8u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_combust_cpu_kinetics_range(
        t_in, p_in, y_in, nasa7_in, rxn_cfg_in, nu_fwd_in, nu_rev_in, tb_eff_in,
        omega_out, thermo_out, sp_thermo_out, jac_out, params, 0u,
        params->n_cells, info ? &tot : NULL, info ? &aux : NULL,
        info ? &sc : NULL, info ? &ss : NULL, info ? &pk : NULL);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_cells;
        info->iters_used = 1u;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, nc * ns);
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 2: Batched Stiff 0D Autoignition ODE Integrator (L-Stable ROS2)
// ===========================================================================

static float ignite_mix_energy(const float *nasa7, uint32_t ns, const float *y,
                               float T, int is_uv, float *cx_out)
{
    float lnT = logf(T);
    float rt = CMB_RU_F32 * T;
    float e_sum = 0.0f, cx_sum = 0.0f;
    for (uint32_t k = 0u; k < ns; k++) {
        const float *nk = nasa7 + (size_t)k * BM_COMBUST_NASA7_STRIDE;
        float wk = nk[1];
        float cpr, hrt, sr, grt;
        nasa7_eval_scalar(nk, T, lnT, &cpr, &hrt, &sr, &grt);
        float cpk_m = (cpr * CMB_RU_F32) / wk;
        float hk_m = (hrt * rt) / wk;
        if (is_uv) {
            float rk = CMB_RU_F32 / wk;
            e_sum += y[k] * (hk_m - rk * T);
            cx_sum += y[k] * (cpk_m - rk);
        } else {
            e_sum += y[k] * hk_m;
            cx_sum += y[k] * cpk_m;
        }
    }
    if (cx_out != NULL) *cx_out = cx_sum;
    return e_sum;
}

static int ignite_eval_rhs_jac(const float *nasa7, const cmb_rxn_compact *rxns,
                               const float *nu_fwd, const float *nu_rev,
                               const float *tb_eff, uint32_t ns, uint32_t nr,
                               float p_ref, int is_uv, float p0_or_rho0,
                               const float *z, float *f, float *J,
                               float *qdot_out)
{
    const uint32_t M = ns + 1u;
    float T = z[ns];
    if (!isfinite(T) || T < 50.0f || T > 30000.0f) return 0;
    float lnT = logf(T);
    float rt = CMB_RU_F32 * T;

    float y[BM_COMBUST_IGN_MAX_SPECIES];
    float wk[BM_COMBUST_IGN_MAX_SPECIES];
    float cpk_m[BM_COMBUST_IGN_MAX_SPECIES];
    float ek_m[BM_COMBUST_IGN_MAX_SPECIES];
    float h_mol[BM_COMBUST_IGN_MAX_SPECIES];
    float g_rt[BM_COMBUST_IGN_MAX_SPECIES];
    float conc[BM_COMBUST_IGN_MAX_SPECIES];
    float omega[BM_COMBUST_IGN_MAX_SPECIES];

    float inv_w = 0.0f;
    for (uint32_t k = 0u; k < ns; k++) {
        if (!isfinite(z[k])) return 0;
        y[k] = z[k] > 0.0f ? z[k] : 0.0f;
        const float *nk = nasa7 + (size_t)k * BM_COMBUST_NASA7_STRIDE;
        wk[k] = nk[1];
        inv_w += y[k] / wk[k];
        float cpr, hrt, sr, grt;
        nasa7_eval_scalar(nk, T, lnT, &cpr, &hrt, &sr, &grt);
        h_mol[k] = hrt * rt;
        g_rt[k] = grt;
        float cp_mass = (cpr * CMB_RU_F32) / wk[k];
        float h_mass = h_mol[k] / wk[k];
        if (is_uv) {
            float rk = CMB_RU_F32 / wk[k];
            cpk_m[k] = cp_mass - rk;
            ek_m[k] = h_mass - rk * T;
        } else {
            cpk_m[k] = cp_mass;
            ek_m[k] = h_mass;
        }
        omega[k] = 0.0f;
    }
    if (!f32_pos_derived_ok(inv_w)) return 0;
    float w_mean = 1.0f / inv_w;
    float rho = is_uv ? p0_or_rho0 : ((p0_or_rho0 * w_mean) / rt);
    if (!f32_pos_derived_ok(rho)) return 0;

    float c_tot = 0.0f, cx_mix = 0.0f;
    for (uint32_t k = 0u; k < ns; k++) {
        conc[k] = (rho * y[k]) / wk[k];
        c_tot += conc[k];
        cx_mix += y[k] * cpk_m[k];
    }
    if (!f32_pos_derived_ok(cx_mix)) return 0;

    float dw_dC[BM_COMBUST_IGN_MAX_SPECIES * BM_COMBUST_IGN_MAX_SPECIES];
    float dw_dT[BM_COMBUST_IGN_MAX_SPECIES];
    if (J != NULL) {
        memset(dw_dC, 0, (size_t)ns * ns * sizeof(float));
        memset(dw_dT, 0, (size_t)ns * sizeof(float));
    }

    float ln_c_std = logf(p_ref) - logf(rt);
    for (uint32_t r = 0u; r < nr; r++) {
        const cmb_rxn_compact *rc = &rxns[r];
        const float *nf = nu_fwd + (size_t)r * ns;
        const float *nrv = nu_rev + (size_t)r * ns;
        const float *tb = tb_eff != NULL ? (tb_eff + (size_t)r * ns) : NULL;

        float m_conc = c_tot;
        if (rc->rxn_type != BM_COMBUST_RXN_ELEMENTARY && tb != NULL) {
            m_conc = 0.0f;
            for (uint32_t k = 0u; k < ns; k++) m_conc += tb[k] * conc[k];
        }
        float kf = 0.0f, dkf_dM = 0.0f, dlnkf_dT = 0.0f;
        eval_troe_falloff(rc, T, lnT, m_conc, &kf, J ? &dkf_dM : NULL,
                          J ? &dlnkf_dT : NULL);

        float inv_kc = 0.0f, dh_r = 0.0f;
        if (rc->reversible) {
            float dg = 0.0f;
            for (uint32_t k = 0u; k < ns; k++) {
                float dnu = nrv[k] - nf[k];
                if (dnu != 0.0f) {
                    dg += dnu * g_rt[k];
                    if (J != NULL) dh_r += dnu * h_mol[k];
                }
            }
            float ln_kc = -dg + rc->dnu_sum * ln_c_std;
            float neg_ln_kc = -ln_kc;
            if (neg_ln_kc > 80.0f) neg_ln_kc = 80.0f;
            if (neg_ln_kc < -80.0f) neg_ln_kc = -80.0f;
            inv_kc = expf(neg_ln_kc);
        }
        float kr = rc->reversible ? (kf * inv_kc) : 0.0f;

        float prod_f = 1.0f, prod_r = 1.0f;
        for (uint32_t j = 0u; j < rc->n_fwd; j++) {
            prod_f *= cmb_pow_nu(conc[rc->fwd[j].idx], rc->fwd[j].nu);
        }
        if (rc->reversible) {
            for (uint32_t j = 0u; j < rc->n_rev; j++) {
                prod_r *= cmb_pow_nu(conc[rc->rev[j].idx], rc->rev[j].nu);
            }
        }
        if (!rc->is_sparse) {
            prod_f = 1.0f;
            prod_r = 1.0f;
            for (uint32_t k = 0u; k < ns; k++) {
                if (nf[k] > 0.0f) prod_f *= cmb_pow_nu(conc[k], nf[k]);
                if (rc->reversible && nrv[k] > 0.0f) {
                    prod_r *= cmb_pow_nu(conc[k], nrv[k]);
                }
            }
        }
        float qf = kf * prod_f;
        float qr = rc->reversible ? (kr * prod_r) : 0.0f;
        float qnet = qf - qr;

        for (uint32_t k = 0u; k < ns; k++) {
            float dnu = nrv[k] - nf[k];
            if (dnu != 0.0f) omega[k] += dnu * qnet;
        }

        if (J != NULL) {
            float dlnkr_dT =
                rc->reversible
                    ? (dlnkf_dT - dh_r / (rt * T) + rc->dnu_sum / T)
                    : 0.0f;
            float dq_dT = qf * dlnkf_dT - qr * dlnkr_dT;
            float dkr_dM = rc->reversible ? (dkf_dM * inv_kc) : 0.0f;
            float m_term = dkf_dM * prod_f - dkr_dM * prod_r;

            float dq_dC[BM_COMBUST_IGN_MAX_SPECIES];
            for (uint32_t j = 0u; j < ns; j++) {
                float dqf = 0.0f, dqr = 0.0f;
                if (nf[j] > 0.0f) {
                    float pf_j = 1.0f;
                    for (uint32_t m = 0u; m < ns; m++) {
                        if (m == j) {
                            if (nf[j] > 1.0f) {
                                pf_j *= cmb_pow_nu(conc[j], nf[j] - 1.0f);
                            } else if (nf[j] < 1.0f) {
                                pf_j *= (conc[j] > 0.0f)
                                            ? powf(conc[j], nf[j] - 1.0f)
                                            : 0.0f;
                            }
                        } else if (nf[m] > 0.0f) {
                            pf_j *= cmb_pow_nu(conc[m], nf[m]);
                        }
                    }
                    dqf = kf * nf[j] * pf_j;
                }
                if (rc->reversible && nrv[j] > 0.0f) {
                    float pr_j = 1.0f;
                    for (uint32_t m = 0u; m < ns; m++) {
                        if (m == j) {
                            if (nrv[j] > 1.0f) {
                                pr_j *= cmb_pow_nu(conc[j], nrv[j] - 1.0f);
                            } else if (nrv[j] < 1.0f) {
                                pr_j *= (conc[j] > 0.0f)
                                            ? powf(conc[j], nrv[j] - 1.0f)
                                            : 0.0f;
                            }
                        } else if (nrv[m] > 0.0f) {
                            pr_j *= cmb_pow_nu(conc[m], nrv[m]);
                        }
                    }
                    dqr = kr * nrv[j] * pr_j;
                }
                float eff_j = (rc->rxn_type != BM_COMBUST_RXN_ELEMENTARY)
                                  ? (tb != NULL ? tb[j] : 1.0f)
                                  : 0.0f;
                dq_dC[j] = (dqf - dqr) + m_term * eff_j;
            }
            for (uint32_t i = 0u; i < ns; i++) {
                float dnu_i = nrv[i] - nf[i];
                if (dnu_i == 0.0f) continue;
                dw_dT[i] += dnu_i * dq_dT;
                for (uint32_t j = 0u; j < ns; j++) {
                    dw_dC[i * ns + j] += dnu_i * dq_dC[j];
                }
            }
        }
    }

    float q_dot_e = 0.0f, q_dot_h = 0.0f;
    for (uint32_t k = 0u; k < ns; k++) {
        float fk = (omega[k] * wk[k]) / rho;
        f[k] = fk;
        q_dot_e -= ek_m[k] * omega[k] * wk[k];
        q_dot_h -= h_mol[k] * omega[k];
    }
    float fT = q_dot_e / (rho * cx_mix);
    f[ns] = fT;
    if (qdot_out != NULL) *qdot_out = q_dot_h;

    for (uint32_t i = 0u; i < M; i++) {
        if (!isfinite(f[i])) return 0;
    }

    if (J != NULL) {
        memset(J, 0, (size_t)M * M * sizeof(float));
        // Convert d(omega_i)/dC_m -> d(f_i)/dY_j and d(f_i)/dT
        // UV: rho const => dC_m/dY_j = (rho/W_m) delta_mj, dC_m/dT = 0
        // HP: rho = P W_mean / (R T) =>
        //     d(ln rho)/dY_j = -W_mean / W_j, d(ln rho)/dT = -1 / T
        float sum_dwC_C[BM_COMBUST_IGN_MAX_SPECIES];
        if (!is_uv) {
            for (uint32_t i = 0u; i < ns; i++) {
                float s = 0.0f;
                for (uint32_t m = 0u; m < ns; m++) {
                    s += dw_dC[i * ns + m] * conc[m];
                }
                sum_dwC_C[i] = s;
            }
        }
        for (uint32_t i = 0u; i < ns; i++) {
            float scale_i = wk[i] / rho;
            for (uint32_t j = 0u; j < ns; j++) {
                float dwi_dYj = dw_dC[i * ns + j] * (rho / wk[j]);
                float dfi_dYj;
                if (is_uv) {
                    dfi_dYj = scale_i * dwi_dYj;
                } else {
                    float dlnr_dYj = -w_mean / wk[j];
                    dfi_dYj =
                        scale_i * (dwi_dYj + sum_dwC_C[i] * dlnr_dYj) -
                        f[i] * dlnr_dYj;
                }
                J[i * M + j] = dfi_dYj;
            }
            float dfi_dT;
            if (is_uv) {
                dfi_dT = scale_i * dw_dT[i];
            } else {
                dfi_dT =
                    scale_i * (dw_dT[i] - sum_dwC_C[i] / T) + f[i] / T;
            }
            J[i * M + ns] = dfi_dT;
        }
        // Thermal row fT = -(1/cx_mix) * sum_i ek_m[i] * f[i]
        for (uint32_t j = 0u; j < ns; j++) {
            float s = 0.0f;
            for (uint32_t i = 0u; i < ns; i++) s += ek_m[i] * J[i * M + j];
            J[ns * M + j] = (-s - fT * cpk_m[j]) / cx_mix;
        }
        {
            float s = 0.0f;
            for (uint32_t i = 0u; i < ns; i++) {
                s += ek_m[i] * J[i * M + ns] + cpk_m[i] * f[i];
            }
            J[ns * M + ns] = -s / cx_mix;
        }
        for (uint32_t i = 0u; i < M * M; i++) {
            if (!isfinite(J[i])) return 0;
        }
    }
    return 1;
}

typedef struct ign_worker_ctx {
    const float *t_in, *p_in, *y_in, *nasa7_in, *nu_fwd_in, *nu_rev_in,
        *tb_eff_in;
    const cmb_rxn_compact *rxns;
    float *y_out, *t_out, *p_out, *diag_out;
    uint32_t c0, c1, ns, nr, n_steps, max_substeps, parts, flags;
    int is_uv, need_met;
    float dt, rtol, atol, p_ref;
    _Atomic uint32_t st_flags;
    double tot_t[BM_COMBUST_MAX_THREADS];
    double max_q[BM_COMBUST_MAX_THREADS];
    double ssq_sc[BM_COMBUST_MAX_THREADS];
    double ssq_ss[BM_COMBUST_MAX_THREADS];
    double peak_t[BM_COMBUST_MAX_THREADS];
} ign_worker_ctx;

static void ignite_worker(void *vctx, uint32_t pid)
{
    ign_worker_ctx *c = (ign_worker_ctx *)vctx;
    const uint32_t total = c->c1 - c->c0;
    const uint32_t b0 = c->c0 + (uint32_t)(((uint64_t)total * pid) / c->parts);
    const uint32_t b1 =
        c->c0 + (uint32_t)(((uint64_t)total * (pid + 1u)) / c->parts);
    const uint32_t ns = c->ns, nr = c->nr, M = ns + 1u;
    const int adaptive = (c->flags & BM_COMBUST_IGN_FLAG_ADAPTIVE) != 0u;
    const int e_proj = (c->flags & BM_COMBUST_IGN_FLAG_ENERGY_PROJ) != 0u;

    uint32_t lflags = 0u;
    double tot_t = 0.0, max_q = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    float z[BM_COMBUST_IGN_MAX_SPECIES + 1u];
    float z1[BM_COMBUST_IGN_MAX_SPECIES + 1u];
    float znew[BM_COMBUST_IGN_MAX_SPECIES + 1u];
    float f0[BM_COMBUST_IGN_MAX_SPECIES + 1u];
    float f1[BM_COMBUST_IGN_MAX_SPECIES + 1u];
    float rhs[BM_COMBUST_IGN_MAX_SPECIES + 1u];
    float k1[BM_COMBUST_IGN_MAX_SPECIES + 1u];
    float k2[BM_COMBUST_IGN_MAX_SPECIES + 1u];
    float J[(BM_COMBUST_IGN_MAX_SPECIES + 1u) * (BM_COMBUST_IGN_MAX_SPECIES + 1u)];
    float A[(BM_COMBUST_IGN_MAX_SPECIES + 1u) * (BM_COMBUST_IGN_MAX_SPECIES + 1u)];
    uint8_t piv[BM_COMBUST_IGN_MAX_SPECIES + 1u];

    for (uint32_t idx = b0; idx < b1; idx++) {
        float T0 = c->t_in[idx];
        float P0 = c->p_in[idx];
        const float *yi = c->y_in + (size_t)idx * ns;
        if (!isfinite(T0) || !isfinite(P0)) {
            lflags |= CMB_ST_NONFINITE;
            continue;
        }
        uint32_t bad = 0u;
        for (uint32_t k = 0u; k < ns; k++) {
            if (!isfinite(yi[k])) bad |= CMB_ST_NONFINITE;
            else if (yi[k] < 0.0f) bad |= CMB_ST_RANGE;
        }
        if ((bad & CMB_ST_NONFINITE) != 0u) {
            lflags |= CMB_ST_NONFINITE;
            continue;
        }
        if (!f32_pos_derived_ok(T0) || !f32_pos_derived_ok(P0) ||
            T0 < 100.0f || T0 > 20000.0f || bad != 0u) {
            lflags |= CMB_ST_RANGE;
            continue;
        }
        float inv_w0 = 0.0f;
        for (uint32_t k = 0u; k < ns; k++) {
            z[k] = yi[k];
            inv_w0 += yi[k] / c->nasa7_in[(size_t)k * BM_COMBUST_NASA7_STRIDE + 1u];
        }
        if (!f32_pos_derived_ok(inv_w0)) {
            lflags |= CMB_ST_RANGE;
            continue;
        }
        z[ns] = T0;
        float w_mean0 = 1.0f / inv_w0;
        float rho0 = (P0 * w_mean0) / (CMB_RU_F32 * T0);
        float p0_or_rho0 = c->is_uv ? rho0 : P0;
        float cx0 = 0.0f;
        float e0 = ignite_mix_energy(c->nasa7_in, ns, z, T0, c->is_uv, &cx0);
        if (!isfinite(e0) || !f32_pos_derived_ok(cx0) ||
            !f32_pos_derived_ok(rho0)) {
            lflags |= CMB_ST_NONFINITE;
            continue;
        }

        float t_cur = 0.0f;
        float tau_ign = 0.0f;
        float dTdt_pk = -1.0e30f;
        float qdot_pk = 0.0f;
        int cell_ok = 1;

        for (uint32_t step = 0u; step < c->n_steps; step++) {
            float t_target = (float)(step + 1u) * c->dt;
            float h = c->dt / (float)(adaptive ? 1u : c->max_substeps);
            uint32_t sub = 0u;
            uint32_t sub_lim = adaptive ? c->max_substeps : c->max_substeps;

            while (sub < sub_lim) {
                float rem = t_target - t_cur;
                if (rem <= 1.0e-12f * c->dt) break;
                if (!adaptive) {
                    h = (sub + 1u == sub_lim) ? rem : (c->dt / (float)sub_lim);
                } else if (h > rem) {
                    h = rem;
                }

                float qd = 0.0f;
                if (!ignite_eval_rhs_jac(c->nasa7_in, c->rxns, c->nu_fwd_in,
                                         c->nu_rev_in, c->tb_eff_in, ns, nr,
                                         c->p_ref, c->is_uv, p0_or_rho0, z, f0,
                                         J, &qd)) {
                    cell_ok = 0;
                    break;
                }
                if (f0[ns] > dTdt_pk) {
                    dTdt_pk = f0[ns];
                    tau_ign = t_cur;
                }
                if (fabsf(qd) > qdot_pk) qdot_pk = fabsf(qd);

                // Form A = I - gamma * h * J
                float gh = CMB_ROS2_GAMMA * h;
                for (uint32_t i = 0u; i < M; i++) {
                    for (uint32_t j = 0u; j < M; j++) {
                        A[i * M + j] = (i == j ? 1.0f : 0.0f) - gh * J[i * M + j];
                    }
                    rhs[i] = h * f0[i];
                }
                if (!dense_lu_factor(A, M, piv)) {
                    cell_ok = 0;
                    break;
                }
                dense_lu_solve(A, piv, M, rhs, k1);

                for (uint32_t i = 0u; i < M; i++) z1[i] = z[i] + k1[i];
                if (z1[ns] < 50.0f) z1[ns] = 50.0f;
                if (z1[ns] > 25000.0f) z1[ns] = 25000.0f;

                float qd1 = 0.0f;
                int f1_ok = ignite_eval_rhs_jac(
                    c->nasa7_in, c->rxns, c->nu_fwd_in, c->nu_rev_in,
                    c->tb_eff_in, ns, nr, c->p_ref, c->is_uv, p0_or_rho0, z1,
                    f1, NULL, &qd1);
                int bad_upd = !f1_ok;
                int oob_upd = 0;
                if (f1_ok) {
                    for (uint32_t i = 0u; i < M; i++) rhs[i] = h * f1[i] - 2.0f * k1[i];
                    dense_lu_solve(A, piv, M, rhs, k2);
                    for (uint32_t i = 0u; i < M; i++) {
                        znew[i] = z[i] + 1.5f * k1[i] + 0.5f * k2[i];
                        if (!isfinite(znew[i])) bad_upd = 1;
                        if (i < ns && znew[i] < -0.25f) oob_upd = 1;
                    }
                }
                if (bad_upd || oob_upd || znew[ns] < 50.0f || znew[ns] > 25000.0f) {
                    if (adaptive && sub + 1u < sub_lim) {
                        h *= 0.25f;
                        sub++;
                        continue;
                    }
                    int k1_bad = 0;
                    float max_inv = 1.0f;
                    for (uint32_t i = 0u; i < M; i++) {
                        if (!isfinite(k1[i])) { k1_bad = 1; break; }
                        float inv_a = 1.0f;
                        if (i < ns && k1[i] < 0.0f && z[i] + k1[i] < 0.0f) {
                            float den = 0.9f * fmaxf(0.0f, z[i]);
                            inv_a = den > 1.0e-12f ? ((-k1[i]) / den) : 1.0e6f;
                        } else if (i == ns && fabsf(k1[i]) > 0.25f * z[i]) {
                            inv_a = fabsf(k1[i]) / (0.25f * z[i]);
                        }
                        if (inv_a > max_inv) max_inv = inv_a;
                    }
                    if (k1_bad) {
                        cell_ok = 0;
                        break;
                    }
                    float alpha = 1.0f / fmaxf(1.0f, max_inv);
                    for (uint32_t i = 0u; i < M; i++) {
                        znew[i] = z[i] + alpha * k1[i];
                        if (!isfinite(znew[i])) { k1_bad = 1; break; }
                    }
                    if (k1_bad || znew[ns] < 50.0f || znew[ns] > 25000.0f) {
                        cell_ok = 0;
                        break;
                    }
                }

                if (adaptive && sub + 1u < sub_lim) {
                    float err_max = 0.0f;
                    for (uint32_t i = 0u; i < M; i++) {
                        float ei = 0.5f * fabsf(k1[i] + k2[i]);
                        float sc_i = c->atol +
                                     c->rtol * fmaxf(fabsf(z[i]), fabsf(znew[i]));
                        float r_i = ei / sc_i;
                        if (r_i > err_max) err_max = r_i;
                    }
                    if (err_max > 1.0f) {
                        float fac = 0.85f / sqrtf(err_max);
                        if (fac < 0.2f) fac = 0.2f;
                        if (fac > 0.7f) fac = 0.7f;
                        h *= fac;
                        sub++;
                        continue;
                    }
                    // Accept step and adapt h
                    for (uint32_t i = 0u; i < M; i++) z[i] = znew[i];
                    t_cur += h;
                    float fac =
                        err_max > 1.0e-6f ? (0.9f / sqrtf(err_max)) : 2.5f;
                    if (fac > 2.5f) fac = 2.5f;
                    if (fac < 0.5f) fac = 0.5f;
                    h *= fac;
                } else {
                    for (uint32_t i = 0u; i < M; i++) z[i] = znew[i];
                    t_cur += h;
                }

                // Project species onto physical mass-fraction simplex
                float ysum = 0.0f;
                for (uint32_t k = 0u; k < ns; k++) {
                    if (z[k] < 0.0f) z[k] = 0.0f;
                    ysum += z[k];
                }
                if (ysum > 0.0f) {
                    for (uint32_t k = 0u; k < ns; k++) z[k] /= ysum;
                }

                if (e_proj) {
                    float T_p = z[ns];
                    for (int it = 0; it < 8; it++) {
                        float cx_p = 0.0f;
                        float ep = ignite_mix_energy(c->nasa7_in, ns, z, T_p,
                                                     c->is_uv, &cx_p);
                        if (!isfinite(ep) || !f32_pos_derived_ok(cx_p)) break;
                        float dT = (e0 - ep) / cx_p;
                        if (fabsf(dT) > 500.0f) dT = dT > 0.0f ? 500.0f : -500.0f;
                        T_p += dT;
                        if (T_p < 50.0f) T_p = 50.0f;
                        if (T_p > 25000.0f) T_p = 25000.0f;
                        if (fabsf(dT) < 1.0e-5f * T_p) break;
                    }
                    z[ns] = T_p;
                }
                sub++;
            }
            if (!cell_ok) break;
            t_cur = t_target;
        }

        if (!cell_ok) {
            lflags |= CMB_ST_NONFINITE;
            continue;
        }

        float inv_wf = 0.0f;
        float *yo = c->y_out + (size_t)idx * ns;
        for (uint32_t k = 0u; k < ns; k++) {
            if (!isfinite(z[k])) lflags |= CMB_ST_NONFINITE;
            yo[k] = z[k];
            inv_wf +=
                (z[k] > 0.0f ? z[k] : 0.0f) /
                c->nasa7_in[(size_t)k * BM_COMBUST_NASA7_STRIDE + 1u];
        }
        float Tf = z[ns];
        float Pf = c->is_uv ? (rho0 * CMB_RU_F32 * Tf * inv_wf) : P0;
        if (!isfinite(Tf) || !isfinite(Pf)) {
            lflags |= CMB_ST_NONFINITE;
            continue;
        }
        c->t_out[idx] = Tf;
        c->p_out[idx] = Pf;

        float cxf = 0.0f;
        float ef = ignite_mix_energy(c->nasa7_in, ns, z, Tf, c->is_uv, &cxf);
        float e_scale = fabsf(e0) + fabsf(cx0 * T0) + 1.0f;
        float e_rel = fabsf(ef - e0) / e_scale;
        if (!isfinite(e_rel)) lflags |= CMB_ST_NONFINITE;
        if (c->diag_out != NULL) {
            float *dg = c->diag_out + (size_t)idx * BM_COMBUST_IGN_DIAG_STRIDE;
            dg[0] = tau_ign;
            dg[1] = dTdt_pk > -1.0e29f ? dTdt_pk : 0.0f;
            dg[2] = qdot_pk;
            dg[3] = e_rel;
        }
        if (c->need_met) {
            tot_t += (double)Tf;
            if ((double)qdot_pk > max_q) max_q = (double)qdot_pk;
            ssq_add(&sc, &ss, (double)Tf);
            if ((double)Tf > pk) pk = (double)Tf;
        }
    }

    if (lflags != 0u) {
        atomic_fetch_or_explicit(&c->st_flags, lflags, memory_order_relaxed);
    }
    if (c->need_met) {
        c->tot_t[pid] = tot_t;
        c->max_q[pid] = max_q;
        c->ssq_sc[pid] = sc;
        c->ssq_ss[pid] = ss;
        c->peak_t[pid] = pk;
    }
}

CMB_HIDDEN bm_status bm_combust_cpu_ignite_range(
    const float *t_in, const float *p_in, const float *y_in,
    const float *nasa7_in, const float *rxn_cfg_in, const float *nu_fwd_in,
    const float *nu_rev_in, const float *tb_eff_in, float *y_out, float *t_out,
    float *p_out, float *diag_out, const bm_combust_ignite_params *params,
    uint32_t c0, uint32_t c1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (c0 >= c1) return BM_OK;
    const uint32_t ns = params->n_species, nr = params->n_rxns;
    cmb_rxn_compact rxns[BM_COMBUST_IGN_MAX_RXNS];
    uint32_t tab_st = validate_nasa7_table(nasa7_in, ns) |
                      validate_and_compact_rxns(rxn_cfg_in, nu_fwd_in,
                                                nu_rev_in, tb_eff_in, ns, nr,
                                                rxns);
    if ((tab_st & CMB_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((tab_st & CMB_ST_RANGE) != 0u) {
        for (uint32_t i = c0; i < c1; i++) {
            if (!isfinite(t_in[i]) || !isfinite(p_in[i])) return BM_ERR_NONFINITE;
            const float *yk = y_in + (size_t)i * ns;
            for (uint32_t k = 0u; k < ns; k++) {
                if (!isfinite(yk[k])) return BM_ERR_NONFINITE;
            }
        }
        return BM_ERR_RANGE;
    }

    const uint32_t cnt = c1 - c0;
    const uint32_t parts = resolve_threads(params->threads, cnt, 8u);
    ign_worker_ctx wc;
    memset(&wc, 0, sizeof wc);
    wc.t_in = t_in;
    wc.p_in = p_in;
    wc.y_in = y_in;
    wc.nasa7_in = nasa7_in;
    wc.nu_fwd_in = nu_fwd_in;
    wc.nu_rev_in = nu_rev_in;
    wc.tb_eff_in = tb_eff_in;
    wc.rxns = rxns;
    wc.y_out = y_out;
    wc.t_out = t_out;
    wc.p_out = p_out;
    wc.diag_out = diag_out;
    wc.c0 = c0;
    wc.c1 = c1;
    wc.ns = ns;
    wc.nr = nr;
    wc.n_steps = params->n_steps;
    wc.flags = params->flags;
    wc.is_uv = (params->reactor_mode == BM_COMBUST_IGNITE_UV);
    wc.max_substeps =
        params->max_substeps == 0u
            ? ((params->flags & BM_COMBUST_IGN_FLAG_ADAPTIVE) ? 16u : 1u)
            : params->max_substeps;
    wc.dt = params->dt;
    wc.rtol = params->rtol == 0.0f ? 1.0e-4f : params->rtol;
    wc.atol = params->atol == 0.0f ? 1.0e-8f : params->atol;
    wc.p_ref = params->p_ref == 0.0f ? CMB_PREF_DEF : params->p_ref;
    wc.parts = parts;
    wc.need_met = (tot_out != NULL);
    atomic_init(&wc.st_flags, 0u);

    if (parts <= 1u) {
        ignite_worker(&wc, 0u);
    } else {
        bm_sme_pool_run(ignite_worker, &wc, parts);
    }
    bm_status st =
        flags_to_status(atomic_load_explicit(&wc.st_flags, memory_order_relaxed));
    if (st == BM_OK && tot_out != NULL) {
        double tt = 0.0, mq = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t p = 0u; p < parts; p++) {
            tt += wc.tot_t[p];
            if (wc.max_q[p] > mq) mq = wc.max_q[p];
            ssq_merge(&sc, &ss, wc.ssq_sc[p], wc.ssq_ss[p]);
            if (wc.peak_t[p] > pk) pk = wc.peak_t[p];
        }
        *tot_out = tt;
        *aux_out = mq;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return st;
}

bm_status bm_cpu_combust_ignite_f32(
    const float *t_in, const float *p_in, const float *y_in,
    const float *nasa7_in, const float *rxn_cfg_in, const float *nu_fwd_in,
    const float *nu_rev_in, const float *tb_eff_in, float *y_out, float *t_out,
    float *p_out, float *diag_out, const bm_combust_ignite_params *params,
    bm_combust_info *info)
{
    bm_status st = bm_combust_ignite_params_check(params);
    if (st != BM_OK) return st;
    if (t_in == NULL || p_in == NULL || y_in == NULL || nasa7_in == NULL ||
        rxn_cfg_in == NULL || nu_fwd_in == NULL || nu_rev_in == NULL ||
        y_out == NULL || t_out == NULL || p_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nc = params->n_cells, ns = params->n_species, nr = params->n_rxns;
    cmb_ptr_range ins[8] = {
        {t_in, nc * 4u},
        {p_in, nc * 4u},
        {y_in, nc * ns * 4u},
        {nasa7_in, ns * BM_COMBUST_NASA7_STRIDE * 4u},
        {rxn_cfg_in, nr * BM_COMBUST_RXN_STRIDE * 4u},
        {nu_fwd_in, nr * ns * 4u},
        {nu_rev_in, nr * ns * 4u},
        {tb_eff_in, tb_eff_in ? nr * ns * 4u : 0u},
    };
    cmb_ptr_range outs[4] = {
        {y_out, nc * ns * 4u},
        {t_out, nc * 4u},
        {p_out, nc * 4u},
        {diag_out, diag_out ? nc * BM_COMBUST_IGN_DIAG_STRIDE * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 8u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_combust_cpu_ignite_range(
        t_in, p_in, y_in, nasa7_in, rxn_cfg_in, nu_fwd_in, nu_rev_in, tb_eff_in,
        y_out, t_out, p_out, diag_out, params, 0u, params->n_cells,
        info ? &tot : NULL, info ? &aux : NULL, info ? &sc : NULL,
        info ? &ss : NULL, info ? &pk : NULL);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_cells;
        info->iters_used = params->n_steps;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, nc);
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 3: Batched Gibbs Free-Energy Minimization Equilibrium (NASA CEA)
// ===========================================================================

typedef struct eq_worker_ctx {
    const float *t_in, *p_in, *n0_in, *nasa7_in, *elem_mat_in;
    float *x_eq_out, *t_eq_out, *n_eq_out, *diag_out;
    uint32_t s0, s1, ns, ne, max_iters, parts, flags;
    int is_hp, need_met;
    float tol, p_ref, t_min, t_max;
    _Atomic uint32_t st_flags;
    double tot_t[BM_COMBUST_MAX_THREADS];
    double max_err[BM_COMBUST_MAX_THREADS];
    double ssq_sc[BM_COMBUST_MAX_THREADS];
    double ssq_ss[BM_COMBUST_MAX_THREADS];
    double peak_t[BM_COMBUST_MAX_THREADS];
    uint32_t max_it[BM_COMBUST_MAX_THREADS];
} eq_worker_ctx;

static void equil_worker(void *vctx, uint32_t pid)
{
    eq_worker_ctx *c = (eq_worker_ctx *)vctx;
    const uint32_t total = c->s1 - c->s0;
    const uint32_t b0 = c->s0 + (uint32_t)(((uint64_t)total * pid) / c->parts);
    const uint32_t b1 =
        c->s0 + (uint32_t)(((uint64_t)total * (pid + 1u)) / c->parts);
    const uint32_t ns = c->ns, ne = c->ne;
    const int fixed_it = (c->flags & BM_COMBUST_EQ_FLAG_FIXED_ITERS) != 0u;

    uint32_t lflags = 0u;
    double tot_t = 0.0, max_err = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t max_it_used = 0u;

    float b_vec[BM_COMBUST_EQ_MAX_ELEMS];
    uint8_t active_e[BM_COMBUST_EQ_MAX_ELEMS];
    uint8_t active_sp[BM_COMBUST_EQ_MAX_SPECIES];
    float ln_nk[BM_COMBUST_EQ_MAX_SPECIES];
    float nk[BM_COMBUST_EQ_MAX_SPECIES];
    float cpr[BM_COMBUST_EQ_MAX_SPECIES];
    float hrt[BM_COMBUST_EQ_MAX_SPECIES];
    float grt[BM_COMBUST_EQ_MAX_SPECIES];
    float mu_rt[BM_COMBUST_EQ_MAX_SPECIES];
    float dln_nk[BM_COMBUST_EQ_MAX_SPECIES];

    const uint32_t Mmax = BM_COMBUST_EQ_MAX_ELEMS + 2u;
    float A[10u * 10u];
    float rhs[10u];
    float sol[10u];
    uint8_t piv[10u];
    (void)Mmax;

    for (uint32_t idx = b0; idx < b1; idx++) {
        float T0 = c->t_in[idx];
        float P = c->p_in[idx];
        const float *n0 = c->n0_in + (size_t)idx * ns;
        if (!isfinite(T0) || !isfinite(P)) {
            lflags |= CMB_ST_NONFINITE;
            continue;
        }
        uint32_t bad = 0u;
        float n0_sum = 0.0f;
        for (uint32_t k = 0u; k < ns; k++) {
            if (!isfinite(n0[k])) bad |= CMB_ST_NONFINITE;
            else if (n0[k] < 0.0f) bad |= CMB_ST_RANGE;
            else n0_sum += n0[k];
        }
        if ((bad & CMB_ST_NONFINITE) != 0u) {
            lflags |= CMB_ST_NONFINITE;
            continue;
        }
        if (!f32_pos_derived_ok(T0) || !f32_pos_derived_ok(P) ||
            !f32_pos_derived_ok(n0_sum) || T0 < c->t_min || T0 > c->t_max ||
            bad != 0u) {
            lflags |= CMB_ST_RANGE;
            continue;
        }

        // Compute elemental abundances b_e and target enthalpy H0 (in HP mode)
        uint32_t na_e = 0u;
        int b_nonfin = 0;
        for (uint32_t e = 0u; e < ne; e++) {
            float s = 0.0f;
            const float *erow = c->elem_mat_in + (size_t)e * ns;
            for (uint32_t k = 0u; k < ns; k++) s += erow[k] * n0[k];
            if (!isfinite(s)) b_nonfin = 1;
            b_vec[e] = s;
            if (s > 0.0f) active_e[na_e++] = (uint8_t)e;
        }
        if (b_nonfin) {
            lflags |= CMB_ST_NONFINITE;
            continue;
        }
        if (na_e == 0u) {
            lflags |= CMB_ST_RANGE;
            continue;
        }
        uint32_t n_act_sp = 0u;
        for (uint32_t k = 0u; k < ns; k++) {
            uint8_t ok = 1u;
            for (uint32_t e = 0u; e < ne; e++) {
                if (b_vec[e] <= 0.0f && c->elem_mat_in[(size_t)e * ns + k] > 0.0f) {
                    ok = 0u;
                    break;
                }
            }
            active_sp[k] = ok;
            if (ok) n_act_sp++;
        }
        if (n_act_sp == 0u) {
            lflags |= CMB_ST_RANGE;
            continue;
        }

        float H0 = 0.0f;
        if (c->is_hp) {
            float lnT0 = logf(T0);
            float rt0 = CMB_RU_F32 * T0;
            for (uint32_t k = 0u; k < ns; k++) {
                if (n0[k] > 0.0f) {
                    float cp_, h_, s_, g_;
                    nasa7_eval_scalar(
                        c->nasa7_in + (size_t)k * BM_COMBUST_NASA7_STRIDE, T0,
                        lnT0, &cp_, &h_, &s_, &g_);
                    H0 += n0[k] * (h_ * rt0);
                }
            }
            if (!isfinite(H0)) {
                lflags |= CMB_ST_NONFINITE;
                continue;
            }
        }

        // Positive strictly-interior initial guess
        float n_tot = 0.0f;
        float seed_floor = (0.1f * n0_sum) / (float)n_act_sp;
        for (uint32_t k = 0u; k < ns; k++) {
            if (active_sp[k]) {
                float v = n0[k] > seed_floor ? n0[k] : seed_floor;
                nk[k] = v;
                ln_nk[k] = logf(v);
                n_tot += v;
            } else {
                nk[k] = 0.0f;
                ln_nk[k] = -80.0f;
            }
        }
        float ln_n = logf(n_tot);
        float T = T0;
        if (c->is_hp && T < 2000.0f) {
            T = 2000.0f;
            if (T > c->t_max) T = c->t_max;
            if (T < c->t_min) T = c->t_min;
        }
        float lnT = logf(T);
        float ln_p_ratio = logf(P) - logf(c->p_ref);
        const uint32_t M = na_e + 1u + (c->is_hp ? 1u : 0u);
        uint32_t it_used = 0u;
        int ok_state = 1;

        for (uint32_t it = 0u; it < c->max_iters; it++) {
            it_used = it + 1u;
            float rt = CMB_RU_F32 * T;
            float sum_n = 0.0f;
            for (uint32_t k = 0u; k < ns; k++) {
                if (!active_sp[k]) continue;
                float s_;
                nasa7_eval_scalar(
                    c->nasa7_in + (size_t)k * BM_COMBUST_NASA7_STRIDE, T, lnT,
                    &cpr[k], &hrt[k], &s_, &grt[k]);
                mu_rt[k] = grt[k] + (ln_nk[k] - ln_n) + ln_p_ratio;
                sum_n += nk[k];
            }

            // Assemble Gordon-McBride symmetric M x M Newton system
            memset(A, 0, (size_t)M * M * sizeof(float));
            memset(rhs, 0, (size_t)M * sizeof(float));

            // Elemental rows 0..na_e-1
            for (uint32_t ii = 0u; ii < na_e; ii++) {
                uint32_t ei = active_e[ii];
                const float *eri = c->elem_mat_in + (size_t)ei * ns;
                float sum_en = 0.0f, sum_eng = 0.0f, sum_enh = 0.0f;
                for (uint32_t jj = ii; jj < na_e; jj++) {
                    uint32_t ej = active_e[jj];
                    const float *erj = c->elem_mat_in + (size_t)ej * ns;
                    float aij = 0.0f;
                    for (uint32_t k = 0u; k < ns; k++) {
                        if (active_sp[k]) aij += eri[k] * erj[k] * nk[k];
                    }
                    A[ii * M + jj] = aij;
                    A[jj * M + ii] = aij;
                }
                for (uint32_t k = 0u; k < ns; k++) {
                    if (!active_sp[k]) continue;
                    float en = eri[k] * nk[k];
                    sum_en += en;
                    sum_eng += en * mu_rt[k];
                    if (c->is_hp) sum_enh += en * hrt[k];
                }
                A[ii * M + na_e] = sum_en;
                A[na_e * M + ii] = sum_en;
                rhs[ii] = (b_vec[ei] - sum_en) + sum_eng;
                if (c->is_hp) {
                    A[ii * M + (na_e + 1u)] = sum_enh;
                    A[(na_e + 1u) * M + ii] = sum_enh;
                }
            }

            // Total-moles row (index na_e)
            float sum_ng = 0.0f, sum_nh = 0.0f, sum_nhg = 0.0f, sum_ncph2 = 0.0f;
            for (uint32_t k = 0u; k < ns; k++) {
                if (!active_sp[k]) continue;
                sum_ng += nk[k] * mu_rt[k];
                if (c->is_hp) {
                    float nh = nk[k] * hrt[k];
                    sum_nh += nh;
                    sum_nhg += nh * mu_rt[k];
                    sum_ncph2 += nk[k] * (cpr[k] + hrt[k] * hrt[k]);
                }
            }
            A[na_e * M + na_e] = sum_n - n_tot;
            rhs[na_e] = (n_tot - sum_n) + sum_ng;

            if (c->is_hp) {
                uint32_t hi = na_e + 1u;
                A[na_e * M + hi] = sum_nh;
                A[hi * M + na_e] = sum_nh;
                A[hi * M + hi] = sum_ncph2;
                rhs[hi] = (H0 / rt - sum_nh) + sum_nhg;
            }

            if (!dense_lu_factor(A, M, piv)) {
                ok_state = 0;
                break;
            }
            dense_lu_solve(A, piv, M, rhs, sol);

            float dln_n = sol[na_e];
            float dln_T = c->is_hp ? sol[na_e + 1u] : 0.0f;
            if (!isfinite(dln_n) || !isfinite(dln_T)) {
                ok_state = 0;
                break;
            }

            float max_step = 0.0f;
            float lam = 1.0f;
            if (fabsf(dln_T) > 0.4f) {
                float lt = 0.4f / fabsf(dln_T);
                if (lt < lam) lam = lt;
            }
            if (fabsf(dln_n) > 2.0f) {
                float ln_lim = 2.0f / fabsf(dln_n);
                if (ln_lim < lam) lam = ln_lim;
            }

            for (uint32_t k = 0u; k < ns; k++) {
                if (!active_sp[k]) {
                    dln_nk[k] = 0.0f;
                    continue;
                }
                float pi_e = 0.0f;
                for (uint32_t ii = 0u; ii < na_e; ii++) {
                    uint32_t ei = active_e[ii];
                    pi_e += c->elem_mat_in[(size_t)ei * ns + k] * sol[ii];
                }
                float dk = pi_e + dln_n + hrt[k] * dln_T - mu_rt[k];
                if (!isfinite(dk)) {
                    ok_state = 0;
                    break;
                }
                dln_nk[k] = dk;
                float xk = nk[k] / n_tot;
                if (xk > 1.0e-8f) {
                    if (fabsf(dk) > 2.0f) {
                        float lk = 2.0f / fabsf(dk);
                        if (lk < lam) lam = lk;
                    }
                    float wt = xk * fabsf(dk);
                    if (wt > max_step) max_step = wt;
                } else if (dk > 0.0f) {
                    float gap = (ln_n - ln_nk[k] - 9.21034f); // ln(1e-4)
                    float lim = gap > 2.0f ? gap : 2.0f;
                    if (dk > lim) {
                        float lk = lim / dk;
                        if (lk < lam) lam = lk;
                    }
                }
            }
            if (!ok_state) break;

            ln_n += lam * dln_n;
            if (ln_n < -60.0f) ln_n = -60.0f;
            if (ln_n > 60.0f) ln_n = 60.0f;
            n_tot = expf(ln_n);

            if (c->is_hp) {
                lnT += lam * dln_T;
                float T_new = expf(lnT);
                if (T_new < c->t_min) {
                    T_new = c->t_min;
                    lnT = logf(T_new);
                } else if (T_new > c->t_max) {
                    T_new = c->t_max;
                    lnT = logf(T_new);
                }
                T = T_new;
            }

            float min_ln = ln_n - 42.0f;
            for (uint32_t k = 0u; k < ns; k++) {
                if (!active_sp[k]) continue;
                float v = ln_nk[k] + lam * dln_nk[k];
                if (v < min_ln) v = min_ln;
                if (v > ln_n + 2.0f) v = ln_n + 2.0f;
                ln_nk[k] = v;
                nk[k] = expf(v);
            }

            if (!fixed_it) {
                float e_err = 0.0f;
                for (uint32_t ii = 0u; ii < na_e; ii++) {
                    uint32_t ei = active_e[ii];
                    const float *er = c->elem_mat_in + (size_t)ei * ns;
                    float s = 0.0f;
                    for (uint32_t k = 0u; k < ns; k++) s += er[k] * nk[k];
                    float re = fabsf(s - b_vec[ei]) / (b_vec[ei] + 1.0e-12f);
                    if (re > e_err) e_err = re;
                }
                float sn = 0.0f;
                for (uint32_t k = 0u; k < ns; k++) sn += nk[k];
                float n_err = fabsf(sn - n_tot) / (n_tot + 1.0e-12f);
                if (e_err < c->tol && n_err < c->tol && max_step < c->tol &&
                    fabsf(dln_T) < c->tol && fabsf(dln_n) < c->tol) {
                    break;
                }
            }
        }

        if (!ok_state || !isfinite(T) || !isfinite(n_tot) || n_tot <= 0.0f) {
            lflags |= CMB_ST_NONFINITE;
            continue;
        }

        float sum_final = 0.0f;
        for (uint32_t k = 0u; k < ns; k++) {
            if (!isfinite(nk[k])) lflags |= CMB_ST_NONFINITE;
            sum_final += nk[k];
        }
        if (!f32_pos_derived_ok(sum_final)) {
            lflags |= CMB_ST_NONFINITE;
            continue;
        }

        float *xo = c->x_eq_out + (size_t)idx * ns;
        float *no =
            c->n_eq_out != NULL ? (c->n_eq_out + (size_t)idx * ns) : NULL;
        float g_fin = 0.0f, h_fin = 0.0f;
        float rt_f = CMB_RU_F32 * T;
        float lnTf = logf(T);
        for (uint32_t k = 0u; k < ns; k++) {
            float xk = nk[k] / sum_final;
            xo[k] = xk;
            if (no != NULL) no[k] = nk[k];
            if (c->diag_out != NULL && nk[k] > 0.0f) {
                float cp_, h_, s_, g_;
                nasa7_eval_scalar(
                    c->nasa7_in + (size_t)k * BM_COMBUST_NASA7_STRIDE, T, lnTf,
                    &cp_, &h_, &s_, &g_);
                h_fin += nk[k] * (h_ * rt_f);
                g_fin += nk[k] * rt_f * (g_ + logf(xk) + ln_p_ratio);
            }
        }
        c->t_eq_out[idx] = T;

        float elem_err = 0.0f;
        for (uint32_t ii = 0u; ii < na_e; ii++) {
            uint32_t ei = active_e[ii];
            const float *er = c->elem_mat_in + (size_t)ei * ns;
            float s = 0.0f;
            for (uint32_t k = 0u; k < ns; k++) s += er[k] * nk[k];
            float re = fabsf(s - b_vec[ei]) / (b_vec[ei] + 1.0e-12f);
            if (re > elem_err) elem_err = re;
        }
        if (c->diag_out != NULL) {
            float *dg = c->diag_out + (size_t)idx * BM_COMBUST_EQ_DIAG_STRIDE;
            dg[0] = g_fin;
            dg[1] = h_fin;
            dg[2] = elem_err;
            dg[3] = (float)it_used;
            if (!isfinite(g_fin) || !isfinite(h_fin) || !isfinite(elem_err)) {
                lflags |= CMB_ST_NONFINITE;
            }
        }
        if (it_used > max_it_used) max_it_used = it_used;
        if (c->need_met) {
            tot_t += (double)T;
            if ((double)elem_err > max_err) max_err = (double)elem_err;
            for (uint32_t k = 0u; k < ns; k++) ssq_add(&sc, &ss, (double)xo[k]);
            if ((double)T > pk) pk = (double)T;
        }
    }

    if (lflags != 0u) {
        atomic_fetch_or_explicit(&c->st_flags, lflags, memory_order_relaxed);
    }
    if (c->need_met) {
        c->tot_t[pid] = tot_t;
        c->max_err[pid] = max_err;
        c->ssq_sc[pid] = sc;
        c->ssq_ss[pid] = ss;
        c->peak_t[pid] = pk;
        c->max_it[pid] = max_it_used;
    }
}

CMB_HIDDEN bm_status bm_combust_cpu_equil_range(
    const float *t_in, const float *p_in, const float *n0_in,
    const float *nasa7_in, const float *elem_mat_in, float *x_eq_out,
    float *t_eq_out, float *n_eq_out, float *diag_out,
    const bm_combust_equil_params *params, uint32_t s0, uint32_t s1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out, uint32_t *it_out)
{
    if (s0 >= s1) return BM_OK;
    const uint32_t ns = params->n_species, ne = params->n_elems;
    uint32_t tab_st = validate_nasa7_table(nasa7_in, ns);
    for (uint32_t e = 0u; e < ne * ns; e++) {
        if (!isfinite(elem_mat_in[e])) tab_st |= CMB_ST_NONFINITE;
        else if (elem_mat_in[e] < 0.0f) tab_st |= CMB_ST_RANGE;
    }
    if ((tab_st & CMB_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((tab_st & CMB_ST_RANGE) != 0u) {
        for (uint32_t i = s0; i < s1; i++) {
            if (!isfinite(t_in[i]) || !isfinite(p_in[i])) return BM_ERR_NONFINITE;
            const float *n0 = n0_in + (size_t)i * ns;
            for (uint32_t k = 0u; k < ns; k++) {
                if (!isfinite(n0[k])) return BM_ERR_NONFINITE;
            }
        }
        return BM_ERR_RANGE;
    }

    const uint32_t cnt = s1 - s0;
    const uint32_t parts = resolve_threads(params->threads, cnt, 16u);
    eq_worker_ctx wc;
    memset(&wc, 0, sizeof wc);
    wc.t_in = t_in;
    wc.p_in = p_in;
    wc.n0_in = n0_in;
    wc.nasa7_in = nasa7_in;
    wc.elem_mat_in = elem_mat_in;
    wc.x_eq_out = x_eq_out;
    wc.t_eq_out = t_eq_out;
    wc.n_eq_out = n_eq_out;
    wc.diag_out = diag_out;
    wc.s0 = s0;
    wc.s1 = s1;
    wc.ns = ns;
    wc.ne = ne;
    wc.max_iters = params->max_iters == 0u ? 40u : params->max_iters;
    wc.tol = params->tol == 0.0f ? 1.0e-6f : params->tol;
    wc.p_ref = params->p_ref == 0.0f ? CMB_PREF_DEF : params->p_ref;
    wc.t_min = params->t_min == 0.0f ? 150.0f : params->t_min;
    wc.t_max = params->t_max == 0.0f ? 10000.0f : params->t_max;
    wc.is_hp = (params->equil_mode == BM_COMBUST_EQUIL_HP);
    wc.flags = params->flags;
    wc.parts = parts;
    wc.need_met = (tot_out != NULL);
    atomic_init(&wc.st_flags, 0u);

    if (parts <= 1u) {
        equil_worker(&wc, 0u);
    } else {
        bm_sme_pool_run(equil_worker, &wc, parts);
    }
    bm_status st =
        flags_to_status(atomic_load_explicit(&wc.st_flags, memory_order_relaxed));
    if (st == BM_OK && tot_out != NULL) {
        double tt = 0.0, me = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        uint32_t mit = 0u;
        for (uint32_t p = 0u; p < parts; p++) {
            tt += wc.tot_t[p];
            if (wc.max_err[p] > me) me = wc.max_err[p];
            ssq_merge(&sc, &ss, wc.ssq_sc[p], wc.ssq_ss[p]);
            if (wc.peak_t[p] > pk) pk = wc.peak_t[p];
            if (wc.max_it[p] > mit) mit = wc.max_it[p];
        }
        *tot_out = tt;
        *aux_out = me;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
        if (it_out != NULL) *it_out = mit;
    }
    return st;
}

bm_status bm_cpu_combust_equil_f32(const float *t_in, const float *p_in,
                                   const float *n0_in, const float *nasa7_in,
                                   const float *elem_mat_in, float *x_eq_out,
                                   float *t_eq_out, float *n_eq_out,
                                   float *diag_out,
                                   const bm_combust_equil_params *params,
                                   bm_combust_info *info)
{
    bm_status st = bm_combust_equil_params_check(params);
    if (st != BM_OK) return st;
    if (t_in == NULL || p_in == NULL || n0_in == NULL || nasa7_in == NULL ||
        elem_mat_in == NULL || x_eq_out == NULL || t_eq_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nst = params->n_states, ns = params->n_species,
                 ne = params->n_elems;
    cmb_ptr_range ins[5] = {
        {t_in, nst * 4u},
        {p_in, nst * 4u},
        {n0_in, nst * ns * 4u},
        {nasa7_in, ns * BM_COMBUST_NASA7_STRIDE * 4u},
        {elem_mat_in, ne * ns * 4u},
    };
    cmb_ptr_range outs[4] = {
        {x_eq_out, nst * ns * 4u},
        {t_eq_out, nst * 4u},
        {n_eq_out, n_eq_out ? nst * ns * 4u : 0u},
        {diag_out, diag_out ? nst * BM_COMBUST_EQ_DIAG_STRIDE * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    uint32_t mit = 0u;
    st = bm_combust_cpu_equil_range(
        t_in, p_in, n0_in, nasa7_in, elem_mat_in, x_eq_out, t_eq_out, n_eq_out,
        diag_out, params, 0u, params->n_states, info ? &tot : NULL,
        info ? &aux : NULL, info ? &sc : NULL, info ? &ss : NULL,
        info ? &pk : NULL, info ? &mit : NULL);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_states;
        info->iters_used = mit;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, nst * ns);
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 4: Batched 1D Laminar Premixed Flames & Peters Counterflow Flamelets
// ===========================================================================

static inline float flame_implicit_chem_xi(float yf, float yo, float T,
                                           float dt_h, float A_pre, float T_act,
                                           float stoich_s, float q_over_cp,
                                           int unimol)
{
    if (A_pre <= 0.0f || yf <= 0.0f) return 0.0f;
    float xi_max = yf;
    if (stoich_s > 0.0f) {
        float lim_o = yo / stoich_s;
        if (lim_o < xi_max) xi_max = lim_o;
    }
    if (xi_max <= 0.0f) return 0.0f;

    // Solve G(xi) = xi - dt_h * A_pre * (yf - xi) * (unimol ? 1 : (yo - s*xi))
    //                    * exp(-T_act / (T + q_over_cp * xi)) = 0 on [0, xi_max]
    float lo = 0.0f, hi = xi_max;
    float dtA = dt_h * A_pre;
    // Initial guess from linearized step
    float e0 = (T_act > 0.0f) ? expf(-T_act / T) : 1.0f;
    float r0 = dtA * yf * (unimol ? 1.0f : yo) * e0;
    float xi = r0 / (1.0f + dtA * (unimol ? 1.0f : (yo + stoich_s * yf)) * e0);
    if (xi < lo) xi = lo;
    if (xi > hi) xi = hi;

    for (int it = 0; it < 12; it++) {
        float fy = yf - xi;
        float oy = unimol ? 1.0f : (yo - stoich_s * xi);
        float Ti = T + q_over_cp * xi;
        float ex = (T_act > 0.0f) ? expf(-T_act / Ti) : 1.0f;
        float rate = dtA * fy * oy * ex;
        float g = xi - rate;
        if (g < 0.0f) lo = xi;
        else hi = xi;
        if (fabsf(g) <= 1.0e-7f * (xi_max + 1.0e-12f) ||
            (hi - lo) <= 1.0e-7f * (xi_max + 1.0e-12f)) {
            break;
        }
        // Derivative dG/dxi
        float dfy = -1.0f;
        float doy = unimol ? 0.0f : -stoich_s;
        float dln_ex = (T_act > 0.0f) ? ((T_act * q_over_cp) / (Ti * Ti)) : 0.0f;
        float drate =
            dtA * ex * (dfy * oy + fy * doy + fy * oy * dln_ex);
        float dg = 1.0f - drate;
        float next_xi = 0.5f * (lo + hi);
        if (fabsf(dg) > 1.0e-12f && isfinite(dg)) {
            float cand = xi - g / dg;
            if (cand > lo && cand < hi) next_xi = cand;
        }
        xi = next_xi;
    }
    if (xi < 0.0f) xi = 0.0f;
    if (xi > xi_max) xi = xi_max;
    return xi;
}

static void thomas_solve(const float *a, const float *b, const float *c,
                         const float *d, float *cp_tmp, float *dp_tmp,
                         float *x, uint32_t N)
{
    cp_tmp[0] = c[0] / b[0];
    dp_tmp[0] = d[0] / b[0];
    for (uint32_t i = 1u; i < N; i++) {
        float denom = b[i] - a[i] * cp_tmp[i - 1u];
        cp_tmp[i] = (i + 1u < N) ? (c[i] / denom) : 0.0f;
        dp_tmp[i] = (d[i] - a[i] * dp_tmp[i - 1u]) / denom;
    }
    x[N - 1u] = dp_tmp[N - 1u];
    for (int i = (int)N - 2; i >= 0; i--) {
        x[i] = dp_tmp[i] - cp_tmp[i] * x[i + 1];
    }
}

typedef struct flame_worker_ctx {
    const float *yf_in, *yo_in, *yp_in, *t_in, *cfg_in, *chi_in;
    float *yf_out, *yo_out, *yp_out, *t_out, *stats_out;
    uint32_t f0, f1, nx, n_steps, parts, flame_mode, flags;
    float dx, dt, lef, leo, lep;
    int need_met;
    _Atomic uint32_t st_flags;
    double tot_t[BM_COMBUST_MAX_THREADS];
    double max_sl[BM_COMBUST_MAX_THREADS];
    double ssq_sc[BM_COMBUST_MAX_THREADS];
    double ssq_ss[BM_COMBUST_MAX_THREADS];
    double peak_t[BM_COMBUST_MAX_THREADS];
} flame_worker_ctx;

static void flame1d_worker(void *vctx, uint32_t pid)
{
    flame_worker_ctx *c = (flame_worker_ctx *)vctx;
    const uint32_t total = c->f1 - c->f0;
    const uint32_t b0 = c->f0 + (uint32_t)(((uint64_t)total * pid) / c->parts);
    const uint32_t b1 =
        c->f0 + (uint32_t)(((uint64_t)total * (pid + 1u)) / c->parts);
    const uint32_t N = c->nx;
    const int is_premixed = (c->flame_mode == BM_COMBUST_FLAME1D_PREMIXED);
    const int unimol = (c->flags & BM_COMBUST_FLAME_FLAG_UNIMOL) != 0u;
    const int frozen = (c->flags & BM_COMBUST_FLAME_FLAG_FROZEN) != 0u;
    const int const_chi = (c->flags & BM_COMBUST_FLAME_FLAG_CONST_CHI) != 0u;
    const int const_rho = (c->flags & BM_COMBUST_FLAME_FLAG_CONST_RHO) != 0u;

    int ws_slot = -1;
    float *ws = (float *)cmb_scratch_alloc((size_t)N * 11u * sizeof(float), &ws_slot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&c->st_flags, CMB_ST_MEMORY, memory_order_relaxed);
        return;
    }
    float *yf = ws;
    float *yo = ws + (size_t)N * 1u;
    float *yp = ws + (size_t)N * 2u;
    float *T = ws + (size_t)N * 3u;
    float *chi = ws + (size_t)N * 4u;
    float *ta = ws + (size_t)N * 5u;
    float *tb = ws + (size_t)N * 6u;
    float *tc = ws + (size_t)N * 7u;
    float *td = ws + (size_t)N * 8u;
    float *cp_w = ws + (size_t)N * 9u;
    float *dp_w = ws + (size_t)N * 10u;

    const float lew[4] = {c->lef, c->leo, c->lep, 1.0f};
    const float dx = c->dx;
    const float inv_dx = 1.0f / dx;
    const float inv_dx2 = inv_dx * inv_dx;

    uint32_t lflags = 0u;
    double tot_t = 0.0, max_sl = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t f = b0; f < b1; f++) {
        const float *cf = c->cfg_in + (size_t)f * BM_COMBUST_FLAME_CFG_STRIDE;
        uint32_t bad = 0u;
        for (uint32_t j = 0u; j < BM_COMBUST_FLAME_CFG_STRIDE; j++) {
            if (!isfinite(cf[j])) bad |= CMB_ST_NONFINITE;
        }
        const size_t base = (size_t)f * N;
        for (uint32_t i = 0u; i < N; i++) {
            float v0 = c->yf_in[base + i], v1 = c->yo_in[base + i];
            float v2 = c->yp_in[base + i], v3 = c->t_in[base + i];
            if (!isfinite(v0) || !isfinite(v1) || !isfinite(v2) || !isfinite(v3)) {
                bad |= CMB_ST_NONFINITE;
            } else if (v0 < 0.0f || v1 < 0.0f || v2 < 0.0f ||
                       !f32_pos_derived_ok(v3)) {
                bad |= CMB_ST_RANGE;
            }
            if (c->chi_in != NULL) {
                float cv = c->chi_in[base + i];
                if (!isfinite(cv)) bad |= CMB_ST_NONFINITE;
                else if (cv < 0.0f) bad |= CMB_ST_RANGE;
            }
        }
        if ((bad & CMB_ST_NONFINITE) != 0u) {
            lflags |= CMB_ST_NONFINITE;
            continue;
        }
        float p0 = cf[0], d_diff = cf[1], stoich_s = cf[2], heat_q = cf[3];
        float cp_v = cf[4], a_pre = cf[5], t_act = cf[6], rho_ref = cf[7];
        float bc0[4] = {cf[8], cf[9], cf[10], cf[11]};
        float bc1[4] = {cf[12], cf[13], cf[14], cf[15]};

        if (bad != 0u || !f32_pos_derived_ok(stoich_s) || heat_q < 0.0f ||
            !f32_pos_derived_ok(cp_v) || a_pre < 0.0f || t_act < 0.0f ||
            !f32_pos_derived_ok(rho_ref) || bc0[0] < 0.0f || bc0[1] < 0.0f ||
            bc0[2] < 0.0f || !f32_pos_derived_ok(bc0[3]) ||
            !isfinite(heat_q / cp_v)) {
            lflags |= CMB_ST_RANGE;
            continue;
        }
        if (!is_premixed) {
            if (p0 < 0.0f || bc1[0] < 0.0f || bc1[1] < 0.0f || bc1[2] < 0.0f ||
                !f32_pos_derived_ok(bc1[3]) ||
                !isfinite(p0 * c->dt * inv_dx2)) {
                lflags |= CMB_ST_RANGE;
                continue;
            }
        } else {
            if (p0 < 0.0f || !f32_pos_derived_ok(d_diff) ||
                !isfinite((d_diff / rho_ref) * c->dt * inv_dx2) ||
                !isfinite((p0 / rho_ref) * c->dt * inv_dx)) {
                lflags |= CMB_ST_RANGE;
                continue;
            }
        }

        for (uint32_t i = 0u; i < N; i++) {
            yf[i] = c->yf_in[base + i];
            yo[i] = c->yo_in[base + i];
            yp[i] = c->yp_in[base + i];
            T[i] = c->t_in[base + i];
            if (!is_premixed) {
                if (c->chi_in != NULL) {
                    chi[i] = c->chi_in[base + i];
                } else if (const_chi) {
                    chi[i] = p0;
                } else {
                    float z = (float)i / (float)(N - 1u);
                    float sz = sinf(CMB_PI_F32 * z);
                    chi[i] = p0 * (sz * sz);
                }
            } else {
                chi[i] = d_diff;
            }
        }

        float *fields[4] = {yf, yo, yp, T};
        const float q_over_cp = heat_q / cp_v;
        const float dt_h = 0.5f * c->dt;
        const uint32_t chem_end = is_premixed ? N : (N - 1u);

        for (uint32_t step = 0u; step < c->n_steps; step++) {
            // Strang Step 1: half-step implicit chemistry
            if (!frozen && a_pre > 0.0f) {
                for (uint32_t i = 1u; i < chem_end; i++) {
                    float xi = flame_implicit_chem_xi(
                        yf[i], yo[i], T[i], dt_h, a_pre, t_act, stoich_s,
                        q_over_cp, unimol);
                    yf[i] -= xi;
                    yo[i] -= stoich_s * xi;
                    yp[i] += (1.0f + stoich_s) * xi;
                    T[i] += q_over_cp * xi;
                }
            }

            // Strang Step 2: full-step Crank-Nicolson tridiagonal diffusion (+ advection)
            for (uint32_t m = 0u; m < 4u; m++) {
                float *u = fields[m];
                ta[0] = 0.0f;
                tb[0] = 1.0f;
                tc[0] = 0.0f;
                td[0] = bc0[m];
                if (!is_premixed) {
                    for (uint32_t i = 1u; i + 1u < N; i++) {
                        float r = (0.25f * c->dt * (chi[i] / lew[m])) * inv_dx2;
                        ta[i] = -r;
                        tb[i] = 1.0f + 2.0f * r;
                        tc[i] = -r;
                        td[i] = r * u[i - 1u] + (1.0f - 2.0f * r) * u[i] +
                                r * u[i + 1u];
                    }
                    ta[N - 1u] = 0.0f;
                    tb[N - 1u] = 1.0f;
                    tc[N - 1u] = 0.0f;
                    td[N - 1u] = bc1[m];
                } else {
                    float dm = d_diff / lew[m];
                    for (uint32_t i = 1u; i < N; i++) {
                        float rho_i = const_rho ? rho_ref
                                                : (rho_ref * (bc0[3] / T[i]));
                        float rd = (0.5f * c->dt * dm / rho_i) * inv_dx2;
                        float ra = (0.5f * c->dt * p0 / rho_i) * inv_dx;
                        if (i + 1u < N) {
                            ta[i] = -(rd + ra);
                            tb[i] = 1.0f + 2.0f * rd + ra;
                            tc[i] = -rd;
                            td[i] = (rd + ra) * u[i - 1u] +
                                    (1.0f - 2.0f * rd - ra) * u[i] +
                                    rd * u[i + 1u];
                        } else {
                            ta[i] = -(rd + ra);
                            tb[i] = 1.0f + rd + ra;
                            tc[i] = 0.0f;
                            td[i] = (rd + ra) * u[i - 1u] +
                                    (1.0f - rd - ra) * u[i];
                        }
                    }
                }
                thomas_solve(ta, tb, tc, td, cp_w, dp_w, u, N);
            }

            // Strang Step 3: half-step implicit chemistry
            if (!frozen && a_pre > 0.0f) {
                for (uint32_t i = 1u; i < chem_end; i++) {
                    float xi = flame_implicit_chem_xi(
                        yf[i], yo[i], T[i], dt_h, a_pre, t_act, stoich_s,
                        q_over_cp, unimol);
                    yf[i] -= xi;
                    yo[i] -= stoich_s * xi;
                    yp[i] += (1.0f + stoich_s) * xi;
                    T[i] += q_over_cp * xi;
                }
            }
        }

        // Write outputs, check finiteness, compute diagnostics
        float t_max = 0.0f, pos_pk = 0.0f, sl_val = 0.0f;
        float h_ref = cp_v * bc0[3] + heat_q * bc0[0];
        float h_err = 0.0f, elem_err = 0.0f;
        float z_ref0 = bc0[0] - bc0[1] / stoich_s;
        float z_ref1 = bc1[0] - bc1[1] / stoich_s;

        for (uint32_t i = 0u; i < N; i++) {
            if (!isfinite(yf[i]) || !isfinite(yo[i]) || !isfinite(yp[i]) ||
                !isfinite(T[i])) {
                lflags |= CMB_ST_NONFINITE;
            }
            c->yf_out[base + i] = yf[i];
            c->yo_out[base + i] = yo[i];
            c->yp_out[base + i] = yp[i];
            c->t_out[base + i] = T[i];
            if (T[i] > t_max) {
                t_max = T[i];
                pos_pk = is_premixed ? ((float)i * dx)
                                     : ((float)i / (float)(N - 1u));
            }
            if (!frozen && a_pre > 0.0f && i >= 1u && i < chem_end) {
                float rho_i = (is_premixed && !const_rho)
                                  ? (rho_ref * (bc0[3] / T[i]))
                                  : rho_ref;
                float ex = (t_act > 0.0f) ? expf(-t_act / T[i]) : 1.0f;
                float r_i = a_pre * fmaxf(0.0f, yf[i]) *
                            (unimol ? 1.0f : fmaxf(0.0f, yo[i])) * ex;
                sl_val += rho_i * r_i * dx;
            }
            if (is_premixed) {
                float hi = cp_v * T[i] + heat_q * yf[i];
                float he = fabsf(hi - h_ref) / (fabsf(h_ref) + 1.0f);
                if (he > h_err) h_err = he;
                float e_i = yf[i] - yo[i] / stoich_s;
                float ee = fabsf(e_i - z_ref0) / (fabsf(z_ref0) + 1.0f);
                if (ee > elem_err) elem_err = ee;
            } else {
                float z = (float)i / (float)(N - 1u);
                float h_lin = (1.0f - z) * (cp_v * bc0[3] + heat_q * bc0[0]) +
                              z * (cp_v * bc1[3] + heat_q * bc1[0]);
                float hi = cp_v * T[i] + heat_q * yf[i];
                float he = fabsf(hi - h_lin) / (fabsf(h_lin) + 1.0f);
                if (he > h_err) h_err = he;
                float z_lin = (1.0f - z) * z_ref0 + z * z_ref1;
                float e_i = yf[i] - yo[i] / stoich_s;
                float ee = fabsf(e_i - z_lin) / (fabsf(z_ref1 - z_ref0) + 1.0f);
                if (ee > elem_err) elem_err = ee;
            }
            if (c->need_met && isfinite(T[i])) {
                ssq_add(&sc, &ss, (double)T[i]);
                if ((double)T[i] > pk) pk = (double)T[i];
            }
        }
        if (is_premixed && bc0[0] > 0.0f) {
            sl_val = sl_val / (rho_ref * bc0[0]);
        }
        if (c->stats_out != NULL) {
            float *so = c->stats_out + (size_t)f * BM_COMBUST_FLAME_STATS_STRIDE;
            so[0] = t_max;
            so[1] = pos_pk;
            so[2] = sl_val;
            so[3] = h_err;
            so[4] = elem_err;
            so[5] = yf[N / 2u];
            so[6] = yo[N / 2u];
            so[7] = 0.0f;
            if (!isfinite(t_max) || !isfinite(sl_val) || !isfinite(h_err) ||
                !isfinite(elem_err)) {
                lflags |= CMB_ST_NONFINITE;
            }
        }
        if (c->need_met) {
            if (!isfinite(t_max) || !isfinite(sl_val)) {
                lflags |= CMB_ST_NONFINITE;
            }
            tot_t += (double)t_max;
            if ((double)sl_val > max_sl) max_sl = (double)sl_val;
        }
    }

    cmb_scratch_free(ws, ws_slot);
    if (lflags != 0u) {
        atomic_fetch_or_explicit(&c->st_flags, lflags, memory_order_relaxed);
    }
    if (c->need_met) {
        c->tot_t[pid] = tot_t;
        c->max_sl[pid] = max_sl;
        c->ssq_sc[pid] = sc;
        c->ssq_ss[pid] = ss;
        c->peak_t[pid] = pk;
    }
}

CMB_HIDDEN bm_status bm_combust_cpu_flame1d_range(
    const float *yf_in, const float *yo_in, const float *yp_in,
    const float *t_in, const float *flame_cfg_in, const float *chi_in,
    float *yf_out, float *yo_out, float *yp_out, float *t_out,
    float *flame_stats_out, const bm_combust_flame1d_params *params,
    uint32_t f0, uint32_t f1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (f0 >= f1) return BM_OK;
    const uint32_t cnt = f1 - f0;
    const uint32_t parts = resolve_threads(params->threads, cnt, 2u);
    flame_worker_ctx wc;
    memset(&wc, 0, sizeof wc);
    wc.yf_in = yf_in;
    wc.yo_in = yo_in;
    wc.yp_in = yp_in;
    wc.t_in = t_in;
    wc.cfg_in = flame_cfg_in;
    wc.chi_in = chi_in;
    wc.yf_out = yf_out;
    wc.yo_out = yo_out;
    wc.yp_out = yp_out;
    wc.t_out = t_out;
    wc.stats_out = flame_stats_out;
    wc.f0 = f0;
    wc.f1 = f1;
    wc.nx = params->n_cells;
    wc.n_steps = params->n_steps;
    wc.flame_mode = params->flame_mode;
    wc.flags = params->flags;
    wc.dx = (params->flame_mode == BM_COMBUST_FLAME1D_FLAMELET &&
             params->dx == 0.0f)
                ? (1.0f / (float)(params->n_cells - 1u))
                : params->dx;
    wc.dt = params->dt;
    wc.lef = params->lewis_f == 0.0f ? 1.0f : params->lewis_f;
    wc.leo = params->lewis_o == 0.0f ? 1.0f : params->lewis_o;
    wc.lep = params->lewis_p == 0.0f ? 1.0f : params->lewis_p;
    wc.parts = parts;
    wc.need_met = (tot_out != NULL);
    atomic_init(&wc.st_flags, 0u);

    if (parts <= 1u) {
        flame1d_worker(&wc, 0u);
    } else {
        bm_sme_pool_run(flame1d_worker, &wc, parts);
    }
    bm_status st =
        flags_to_status(atomic_load_explicit(&wc.st_flags, memory_order_relaxed));
    if (st == BM_OK && tot_out != NULL) {
        double tt = 0.0, ms = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t p = 0u; p < parts; p++) {
            tt += wc.tot_t[p];
            if (wc.max_sl[p] > ms) ms = wc.max_sl[p];
            ssq_merge(&sc, &ss, wc.ssq_sc[p], wc.ssq_ss[p]);
            if (wc.peak_t[p] > pk) pk = wc.peak_t[p];
        }
        *tot_out = tt;
        *aux_out = ms;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return st;
}

bm_status bm_cpu_combust_flame1d_f32(
    const float *yf_in, const float *yo_in, const float *yp_in,
    const float *t_in, const float *flame_cfg_in, const float *chi_in,
    float *yf_out, float *yo_out, float *yp_out, float *t_out,
    float *flame_stats_out, const bm_combust_flame1d_params *params,
    bm_combust_info *info)
{
    bm_status st = bm_combust_flame1d_params_check(params);
    if (st != BM_OK) return st;
    if (yf_in == NULL || yo_in == NULL || yp_in == NULL || t_in == NULL ||
        flame_cfg_in == NULL || yf_out == NULL || yo_out == NULL ||
        yp_out == NULL || t_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nf = params->n_flames, nx = params->n_cells;
    const size_t nb = nf * nx * 4u;
    cmb_ptr_range ins[6] = {
        {yf_in, nb},
        {yo_in, nb},
        {yp_in, nb},
        {t_in, nb},
        {flame_cfg_in, nf * BM_COMBUST_FLAME_CFG_STRIDE * 4u},
        {chi_in, chi_in ? nb : 0u},
    };
    cmb_ptr_range outs[5] = {
        {yf_out, nb},
        {yo_out, nb},
        {yp_out, nb},
        {t_out, nb},
        {flame_stats_out,
         flame_stats_out ? nf * BM_COMBUST_FLAME_STATS_STRIDE * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 6u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_combust_cpu_flame1d_range(
        yf_in, yo_in, yp_in, t_in, flame_cfg_in, chi_in, yf_out, yo_out, yp_out,
        t_out, flame_stats_out, params, 0u, params->n_flames,
        info ? &tot : NULL, info ? &aux : NULL, info ? &sc : NULL,
        info ? &ss : NULL, info ? &pk : NULL);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_flames;
        info->iters_used = params->n_steps;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, nf * nx);
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 5: 1D Reactive Compressible Euler Detonation & Analytical CJ/ZND
// ===========================================================================

static inline float det_slope_lim(float a, float b, int van_leer)
{
    if (a * b <= 0.0f) return 0.0f;
    if (van_leer) {
        float denom = a + b;
        if (denom == 0.0f) return 0.0f;
        float num = 2.0f * a * b;
        if (!isfinite(num)) {
            float mn = fabsf(a) < fabsf(b) ? a : b;
            float mx = fabsf(a) < fabsf(b) ? b : a;
            return (2.0f * mn) / (1.0f + mn / mx);
        }
        return num / denom;
    }
    return fabsf(a) < fabsf(b) ? a : b;
}

static inline void det_hllc_flux(float rL, float uL, float pL, float lL,
                                 float rR, float uR, float pR, float lR,
                                 float gam, float q_heat, float *f0, float *f1,
                                 float *f2, float *f3)
{
    const float gm1 = gam - 1.0f;
    float cL = sqrtf(fmaxf(1.0e-12f, (gam * pL) / rL));
    float cR = sqrtf(fmaxf(1.0e-12f, (gam * pR) / rR));
    float sL = fminf(uL - cL, uR - cR);
    float sR = fmaxf(uL + cL, uR + cR);

    float EL = pL / gm1 + 0.5f * rL * uL * uL + rL * q_heat * (1.0f - lL);
    float ER = pR / gm1 + 0.5f * rR * uR * uR + rR * q_heat * (1.0f - lR);

    float fL0 = rL * uL;
    float fL1 = rL * uL * uL + pL;
    float fL2 = (EL + pL) * uL;
    float fL3 = rL * uL * lL;

    if (sL >= 0.0f) {
        *f0 = fL0; *f1 = fL1; *f2 = fL2; *f3 = fL3;
        return;
    }
    float fR0 = rR * uR;
    float fR1 = rR * uR * uR + pR;
    float fR2 = (ER + pR) * uR;
    float fR3 = rR * uR * lR;

    if (sR <= 0.0f) {
        *f0 = fR0; *f1 = fR1; *f2 = fR2; *f3 = fR3;
        return;
    }
    float num_s = pR - pL + rL * uL * (sL - uL) - rR * uR * (sR - uR);
    float den_s = rL * (sL - uL) - rR * (sR - uR);
    float sM = (fabsf(den_s) > 1.0e-20f) ? (num_s / den_s) : 0.5f * (uL + uR);

    if (sM >= 0.0f) {
        float denom = sL - sM;
        float fac = (fabsf(denom) > 1.0e-20f) ? (rL * (sL - uL) / denom) : rL;
        float uS0 = fac;
        float uS1 = fac * sM;
        float uS2 = fac * (EL / rL + (sM - uL) * (sM + pL / (rL * (sL - uL))));
        float uS3 = fac * lL;
        *f0 = fL0 + sL * (uS0 - rL);
        *f1 = fL1 + sL * (uS1 - rL * uL);
        *f2 = fL2 + sL * (uS2 - EL);
        *f3 = fL3 + sL * (uS3 - rL * lL);
    } else {
        float denom = sR - sM;
        float fac = (fabsf(denom) > 1.0e-20f) ? (rR * (sR - uR) / denom) : rR;
        float uS0 = fac;
        float uS1 = fac * sM;
        float uS2 = fac * (ER / rR + (sM - uR) * (sM + pR / (rR * (sR - uR))));
        float uS3 = fac * lR;
        *f0 = fR0 + sR * (uS0 - rR);
        *f1 = fR1 + sR * (uS1 - rR * uR);
        *f2 = fR2 + sR * (uS2 - ER);
        *f3 = fR3 + sR * (uS3 - rR * lR);
    }
}

static inline float det_implicit_burn(float lam0, float e_th0, float gam,
                                      float q_heat, float r_spec, float k_arrh,
                                      float t_act, float t_ign, float dt_h,
                                      int ord2)
{
    if (k_arrh <= 0.0f || lam0 >= 1.0f) return lam0 > 1.0f ? 1.0f : lam0;
    const float gm1_r = (gam - 1.0f) / r_spec;
    float T0 = gm1_r * e_th0;
    if (T0 <= 1.0e-6f || (t_ign > 0.0f && T0 < t_ign)) return lam0;

    float lo = lam0, hi = 1.0f;
    float lam = lam0;
    float dtk = dt_h * k_arrh;
    float ex0 = (t_act > 0.0f) ? expf(-t_act / T0) : 1.0f;
    float rem0 = 1.0f - lam0;
    float r0 = dtk * (ord2 ? (rem0 * rem0) : rem0) * ex0;
    lam = lam0 + r0 / (1.0f + dtk * (ord2 ? (2.0f * rem0) : 1.0f) * ex0);
    if (lam > 1.0f) lam = 1.0f;

    for (int it = 0; it < 10; it++) {
        float rem = 1.0f - lam;
        float Ti = gm1_r * (e_th0 + q_heat * (lam - lam0));
        float ex = (t_act > 0.0f && Ti > 1.0e-6f) ? expf(-t_act / Ti) : 1.0f;
        float p_rem = ord2 ? (rem * rem) : rem;
        float rate = dtk * p_rem * ex;
        float g = (lam - lam0) - rate;
        if (g < 0.0f) lo = lam;
        else hi = lam;
        if (fabsf(g) <= 1.0e-7f || (hi - lo) <= 1.0e-7f) break;
        float dp_rem = ord2 ? (-2.0f * rem) : -1.0f;
        float dln_ex =
            (t_act > 0.0f && Ti > 1.0e-6f)
                ? ((t_act * gm1_r * q_heat) / (Ti * Ti))
                : 0.0f;
        float dg = 1.0f - dtk * ex * (dp_rem + p_rem * dln_ex);
        float nxt = 0.5f * (lo + hi);
        if (fabsf(dg) > 1.0e-12f && isfinite(dg)) {
            float cand = lam - g / dg;
            if (cand > lo && cand < hi) nxt = cand;
        }
        lam = nxt;
    }
    if (lam < lam0) lam = lam0;
    if (lam > 1.0f) lam = 1.0f;
    return lam;
}

static void det_compute_cj_znd(float gam, float q_heat, float r_spec,
                               float k_arrh, float t_act, float rho0, float p0,
                               int ord2, float *out16)
{
    float c0 = sqrtf((gam * p0) / rho0);
    float hq = 0.5f * (gam * gam - 1.0f) * q_heat;
    float d_cj = sqrtf(c0 * c0 + hq) + sqrtf(hq);
    float m_cj = d_cj / c0;
    float m2 = m_cj * m_cj;

    float p_cj = p0 * ((1.0f + gam * m2) / (gam + 1.0f));
    float rho_cj = rho0 * (((gam + 1.0f) * m2) / (1.0f + gam * m2));
    float u_cj = d_cj * (1.0f - rho0 / rho_cj);
    float t_cj = p_cj / (rho_cj * r_spec);
    float c_cj = sqrtf((gam * p_cj) / rho_cj);
    float ma_cj = (d_cj - u_cj) / c_cj;

    float p_vn = p0 * (1.0f + ((2.0f * gam) / (gam + 1.0f)) * (m2 - 1.0f));
    float rho_vn = rho0 * (((gam + 1.0f) * m2) / ((gam - 1.0f) * m2 + 2.0f));
    float u_vn = d_cj * (1.0f - rho0 / rho_vn);
    float t_vn = p_vn / (rho_vn * r_spec);

    // ZND reaction zone quadrature along exact steady CJ Rayleigh line
    float l_ind = 0.0f, l_half = 0.0f;
    if (k_arrh > 0.0f && q_heat > 0.0f) {
        const uint32_t NQ = 64u;
        const float lmax = 0.99f;
        const float dl = lmax / (float)NQ;
        float x_cur = 0.0f, max_dldx = -1.0f;
        for (uint32_t q = 0u; q < NQ; q++) {
            float lam = ((float)q + 0.5f) * dl;
            float delta = sqrtf(fmaxf(0.0f, 1.0f - lam));
            float pl = p0 * ((1.0f + gam * m2) / (gam + 1.0f) +
                             ((gam * (m2 - 1.0f)) / (gam + 1.0f)) * delta);
            float v_rat = (1.0f + gam * m2 - (m2 - 1.0f) * delta) /
                          ((gam + 1.0f) * m2);
            float rl = rho0 / v_rat;
            float wl = d_cj * v_rat;
            float tl = pl / (rl * r_spec);
            float rem = 1.0f - lam;
            float rdot = k_arrh * (ord2 ? (rem * rem) : rem) *
                         ((t_act > 0.0f) ? expf(-t_act / tl) : 1.0f);
            if (rdot > 1.0e-30f) {
                float dldx = rdot / wl;
                float dx_seg = (wl / rdot) * dl;
                if (dldx > max_dldx) {
                    max_dldx = dldx;
                    l_ind = x_cur + 0.5f * dx_seg;
                }
                if (lam < 0.5f) {
                    float w_frac = (lam + 0.5f * dl <= 0.5f)
                                       ? 1.0f
                                       : ((0.5f - (lam - 0.5f * dl)) / dl);
                    if (w_frac > 0.0f) l_half += dx_seg * w_frac;
                }
                x_cur += dx_seg;
            }
        }
    }

    out16[0] = d_cj;
    out16[1] = m_cj;
    out16[2] = p_cj;
    out16[3] = rho_cj;
    out16[4] = u_cj;
    out16[5] = t_cj;
    out16[6] = ma_cj;
    out16[7] = p_vn;
    out16[8] = rho_vn;
    out16[9] = u_vn;
    out16[10] = t_vn;
    out16[11] = l_ind;
    out16[12] = l_half;
}

typedef struct det_worker_ctx {
    const float *rho_in, *u_in, *p_in, *lam_in, *cfg_in;
    float *rho_out, *u_out, *p_out, *lam_out, *cj_out;
    uint32_t t0, t1, nx, n_steps, bc_mode, flags, parts;
    float dx, dt;
    int need_met;
    _Atomic uint32_t st_flags;
    double tot_p[BM_COMBUST_MAX_THREADS];
    double max_dcj[BM_COMBUST_MAX_THREADS];
    double ssq_sc[BM_COMBUST_MAX_THREADS];
    double ssq_ss[BM_COMBUST_MAX_THREADS];
    double peak_p[BM_COMBUST_MAX_THREADS];
} det_worker_ctx;

static inline void det_get_ghost(uint32_t idx, uint32_t N, uint32_t bc_mode,
                                 const float *U, int side, float *r, float *u,
                                 float *p, float *l, float gam, float q_heat)
{
    uint32_t src = idx;
    float sign_u = 1.0f;
    if (side < 0) {
        if (bc_mode == BM_COMBUST_DET_BC_PERIODIC) src = N - 1u;
        else {
            src = 0u;
            if (bc_mode == BM_COMBUST_DET_BC_WALL) sign_u = -1.0f;
        }
    } else if (side > 0) {
        if (bc_mode == BM_COMBUST_DET_BC_PERIODIC) src = 0u;
        else {
            src = N - 1u;
            if (bc_mode == BM_COMBUST_DET_BC_WALL) sign_u = -1.0f;
        }
    }
    float rv = U[src * 4u + 0u];
    float uv = (U[src * 4u + 1u] / rv) * sign_u;
    float lv = U[src * 4u + 3u] / rv;
    if (lv < 0.0f) lv = 0.0f;
    if (lv > 1.0f) lv = 1.0f;
    float ev = U[src * 4u + 2u] / rv - 0.5f * uv * uv - q_heat * (1.0f - lv);
    float pv = fmaxf(1.0e-10f, (gam - 1.0f) * rv * ev);
    *r = rv;
    *u = uv;
    *p = pv;
    *l = lv;
}

static void det_hydro_stage(const float *Uin, float *Uout, float *Pbuf,
                            float *Sbuf, float *Fbuf, uint32_t N,
                            uint32_t bc_mode, float gam, float q_heat,
                            float dtdx, int first_ord, int van_leer,
                            int blend_heun, const float *Ubase)
{
    // 1. Convert conserved Uin -> primitive Pbuf[i*4 + 0..3] = (r, u, p, l)
    for (uint32_t i = 0u; i < N; i++) {
        float rv = fmaxf(1.0e-12f, Uin[i * 4u + 0u]);
        float uv = Uin[i * 4u + 1u] / rv;
        float lv = Uin[i * 4u + 3u] / rv;
        if (lv < 0.0f) lv = 0.0f;
        if (lv > 1.0f) lv = 1.0f;
        float eth = Uin[i * 4u + 2u] / rv - 0.5f * uv * uv - q_heat * (1.0f - lv);
        float pv = fmaxf(1.0e-10f, (gam - 1.0f) * rv * eth);
        Pbuf[i * 4u + 0u] = rv;
        Pbuf[i * 4u + 1u] = uv;
        Pbuf[i * 4u + 2u] = pv;
        Pbuf[i * 4u + 3u] = lv;
    }

    float gL[4], gR[4];
    det_get_ghost(0u, N, bc_mode, Uin, -1, &gL[0], &gL[1], &gL[2], &gL[3], gam,
                  q_heat);
    det_get_ghost(N - 1u, N, bc_mode, Uin, 1, &gR[0], &gR[1], &gR[2], &gR[3],
                  gam, q_heat);

    // 2. MUSCL limited slopes Sbuf[i*4 + 0..3]
    if (!first_ord) {
        for (uint32_t i = 0u; i < N; i++) {
            const float *pL = (i == 0u) ? gL : (Pbuf + (i - 1u) * 4u);
            const float *pC = Pbuf + i * 4u;
            const float *pR = (i + 1u == N) ? gR : (Pbuf + (i + 1u) * 4u);
            for (uint32_t m = 0u; m < 4u; m++) {
                Sbuf[i * 4u + m] =
                    det_slope_lim(pC[m] - pL[m], pR[m] - pC[m], van_leer);
            }
        }
    } else {
        memset(Sbuf, 0, (size_t)N * 4u * sizeof(float));
    }

    // 3. Single HLLC flux per interface j = 0..N
    for (uint32_t j = 0u; j <= N; j++) {
        if (j == N && bc_mode == BM_COMBUST_DET_BC_PERIODIC) {
            for (uint32_t m = 0u; m < 4u; m++) {
                Fbuf[N * 4u + m] = Fbuf[m];
            }
            continue;
        }
        float rL, uL, pL, lL, rR, uR, pR, lR;
        if (j == 0u) {
            if (bc_mode == BM_COMBUST_DET_BC_PERIODIC) {
                uint32_t iL = N - 1u;
                rL = Pbuf[iL * 4u + 0u] + 0.5f * Sbuf[iL * 4u + 0u];
                uL = Pbuf[iL * 4u + 1u] + 0.5f * Sbuf[iL * 4u + 1u];
                pL = Pbuf[iL * 4u + 2u] + 0.5f * Sbuf[iL * 4u + 2u];
                lL = Pbuf[iL * 4u + 3u] + 0.5f * Sbuf[iL * 4u + 3u];
            } else {
                rL = gL[0]; uL = gL[1]; pL = gL[2]; lL = gL[3];
            }
            rR = Pbuf[0] - 0.5f * Sbuf[0];
            uR = Pbuf[1] - 0.5f * Sbuf[1];
            pR = Pbuf[2] - 0.5f * Sbuf[2];
            lR = Pbuf[3] - 0.5f * Sbuf[3];
        } else if (j == N) {
            uint32_t i = N - 1u;
            rL = Pbuf[i * 4u + 0u] + 0.5f * Sbuf[i * 4u + 0u];
            uL = Pbuf[i * 4u + 1u] + 0.5f * Sbuf[i * 4u + 1u];
            pL = Pbuf[i * 4u + 2u] + 0.5f * Sbuf[i * 4u + 2u];
            lL = Pbuf[i * 4u + 3u] + 0.5f * Sbuf[i * 4u + 3u];
            rR = gR[0]; uR = gR[1]; pR = gR[2]; lR = gR[3];
        } else {
            uint32_t iL = j - 1u, iR = j;
            rL = Pbuf[iL * 4u + 0u] + 0.5f * Sbuf[iL * 4u + 0u];
            uL = Pbuf[iL * 4u + 1u] + 0.5f * Sbuf[iL * 4u + 1u];
            pL = Pbuf[iL * 4u + 2u] + 0.5f * Sbuf[iL * 4u + 2u];
            lL = Pbuf[iL * 4u + 3u] + 0.5f * Sbuf[iL * 4u + 3u];
            rR = Pbuf[iR * 4u + 0u] - 0.5f * Sbuf[iR * 4u + 0u];
            uR = Pbuf[iR * 4u + 1u] - 0.5f * Sbuf[iR * 4u + 1u];
            pR = Pbuf[iR * 4u + 2u] - 0.5f * Sbuf[iR * 4u + 2u];
            lR = Pbuf[iR * 4u + 3u] - 0.5f * Sbuf[iR * 4u + 3u];
        }
        if (rL < 1.0e-12f) rL = 1.0e-12f;
        if (rR < 1.0e-12f) rR = 1.0e-12f;
        if (pL < 1.0e-10f) pL = 1.0e-10f;
        if (pR < 1.0e-10f) pR = 1.0e-10f;
        if (lL < 0.0f) lL = 0.0f; else if (lL > 1.0f) lL = 1.0f;
        if (lR < 0.0f) lR = 0.0f; else if (lR > 1.0f) lR = 1.0f;
        det_hllc_flux(rL, uL, pL, lL, rR, uR, pR, lR, gam, q_heat,
                      &Fbuf[j * 4u + 0u], &Fbuf[j * 4u + 1u],
                      &Fbuf[j * 4u + 2u], &Fbuf[j * 4u + 3u]);
    }

    // 4. Conservative update
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t m = 0u; m < 4u; m++) {
            float df = dtdx * (Fbuf[(i + 1u) * 4u + m] - Fbuf[i * 4u + m]);
            if (!blend_heun) {
                Uout[i * 4u + m] = Uin[i * 4u + m] - df;
            } else {
                Uout[i * 4u + m] =
                    0.5f * (Ubase[i * 4u + m] + (Uin[i * 4u + m] - df));
            }
        }
    }
}

static void detonation_worker(void *vctx, uint32_t pid)
{
    det_worker_ctx *c = (det_worker_ctx *)vctx;
    const uint32_t total = c->t1 - c->t0;
    const uint32_t b0 = c->t0 + (uint32_t)(((uint64_t)total * pid) / c->parts);
    const uint32_t b1 =
        c->t0 + (uint32_t)(((uint64_t)total * (pid + 1u)) / c->parts);
    const uint32_t N = c->nx;
    const int first_ord = (c->flags & BM_COMBUST_DET_FLAG_FIRST_ORDER) != 0u;
    const int van_leer = (c->flags & BM_COMBUST_DET_FLAG_VAN_LEER) != 0u;
    const int ord2 = (c->flags & BM_COMBUST_DET_FLAG_ORDER2_RXN) != 0u;
    const float dtdx = c->dt / c->dx;
    const float dt_h = 0.5f * c->dt;

    int ws_slot = -1;
    size_t ws_floats = (size_t)(5u * N + 1u) * 4u;
    float *ws = (float *)cmb_scratch_alloc(ws_floats * sizeof(float), &ws_slot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&c->st_flags, CMB_ST_MEMORY, memory_order_relaxed);
        return;
    }
    float *U0 = ws;
    float *U1 = ws + (size_t)N * 4u;
    float *Pbuf = ws + (size_t)N * 8u;
    float *Sbuf = ws + (size_t)N * 12u;
    float *Fbuf = ws + (size_t)N * 16u;

    uint32_t lflags = 0u;
    double tot_p = 0.0, max_dcj = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = b0; b < b1; b++) {
        const float *cf = c->cfg_in + (size_t)b * BM_COMBUST_DET_CFG_STRIDE;
        uint32_t bad = 0u;
        for (uint32_t j = 0u; j < BM_COMBUST_DET_CFG_STRIDE; j++) {
            if (!isfinite(cf[j])) bad |= CMB_ST_NONFINITE;
        }
        const size_t base = (size_t)b * N;
        for (uint32_t i = 0u; i < N; i++) {
            float r = c->rho_in[base + i], u = c->u_in[base + i];
            float p = c->p_in[base + i], l = c->lam_in[base + i];
            if (!isfinite(r) || !isfinite(u) || !isfinite(p) || !isfinite(l)) {
                bad |= CMB_ST_NONFINITE;
            } else if (!f32_pos_derived_ok(r) || !f32_pos_derived_ok(p) ||
                       l < 0.0f || l > 1.0f) {
                bad |= CMB_ST_RANGE;
            }
        }
        if ((bad & CMB_ST_NONFINITE) != 0u) {
            lflags |= CMB_ST_NONFINITE;
            continue;
        }
        float gam = cf[0], q_heat = cf[1], r_spec = cf[2], k_arrh = cf[3];
        float t_act = cf[4], t_ign = cf[5], rho0 = cf[6], p0 = cf[7];
        if (bad != 0u || gam <= 1.0f || !f32_pos_derived_ok(gam - 1.0f) ||
            q_heat < 0.0f || !f32_pos_derived_ok(r_spec) || k_arrh < 0.0f ||
            t_act < 0.0f || t_ign < 0.0f || !f32_pos_derived_ok(rho0) ||
            !f32_pos_derived_ok(p0) || !isfinite((gam * p0) / rho0) ||
            !isfinite((gam * gam - 1.0f) * q_heat)) {
            lflags |= CMB_ST_RANGE;
            continue;
        }

        double m_init = 0.0, mom_init = 0.0, e_init = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            float r = c->rho_in[base + i], u = c->u_in[base + i];
            float p = c->p_in[base + i], l = c->lam_in[base + i];
            float E = p / (gam - 1.0f) + 0.5f * r * u * u +
                      r * q_heat * (1.0f - l);
            U0[i * 4u + 0u] = r;
            U0[i * 4u + 1u] = r * u;
            U0[i * 4u + 2u] = E;
            U0[i * 4u + 3u] = r * l;
            m_init += (double)r;
            mom_init += (double)(r * u);
            e_init += (double)E;
        }

        for (uint32_t step = 0u; step < c->n_steps; step++) {
            // Strang Step 1: half-step implicit Arrhenius burn
            if (k_arrh > 0.0f) {
                for (uint32_t i = 0u; i < N; i++) {
                    float r = fmaxf(1.0e-12f, U0[i * 4u + 0u]);
                    float u = U0[i * 4u + 1u] / r;
                    float l = U0[i * 4u + 3u] / r;
                    if (l < 0.0f) l = 0.0f; else if (l > 1.0f) l = 1.0f;
                    float eth =
                        U0[i * 4u + 2u] / r - 0.5f * u * u - q_heat * (1.0f - l);
                    float ln = det_implicit_burn(l, eth, gam, q_heat, r_spec,
                                                 k_arrh, t_act, t_ign, dt_h, ord2);
                    U0[i * 4u + 3u] = r * ln;
                }
            }
            // Strang Step 2: SSP-RK2 MUSCL-HLLC
            det_hydro_stage(U0, U1, Pbuf, Sbuf, Fbuf, N, c->bc_mode, gam, q_heat,
                            dtdx, first_ord, van_leer, 0, U0);
            det_hydro_stage(U1, U0, Pbuf, Sbuf, Fbuf, N, c->bc_mode, gam, q_heat,
                            dtdx, first_ord, van_leer, 1, U0);

            // Strang Step 3: half-step implicit Arrhenius burn
            if (k_arrh > 0.0f) {
                for (uint32_t i = 0u; i < N; i++) {
                    float r = fmaxf(1.0e-12f, U0[i * 4u + 0u]);
                    float u = U0[i * 4u + 1u] / r;
                    float l = U0[i * 4u + 3u] / r;
                    if (l < 0.0f) l = 0.0f; else if (l > 1.0f) l = 1.0f;
                    float eth =
                        U0[i * 4u + 2u] / r - 0.5f * u * u - q_heat * (1.0f - l);
                    float ln = det_implicit_burn(l, eth, gam, q_heat, r_spec,
                                                 k_arrh, t_act, t_ign, dt_h, ord2);
                    U0[i * 4u + 3u] = r * ln;
                }
            }
        }

        double m_fin = 0.0, mom_fin = 0.0, e_fin = 0.0;
        float p_max = 0.0f;
        for (uint32_t i = 0u; i < N; i++) {
            float r = U0[i * 4u + 0u];
            float m = U0[i * 4u + 1u];
            float E = U0[i * 4u + 2u];
            float rl = U0[i * 4u + 3u];
            if (!isfinite(r) || !isfinite(m) || !isfinite(E) || !isfinite(rl) ||
                r <= 0.0f) {
                lflags |= CMB_ST_NONFINITE;
                continue;
            }
            float u = m / r;
            float l = rl / r;
            if (l < 0.0f) l = 0.0f;
            if (l > 1.0f) l = 1.0f;
            float eth = E / r - 0.5f * u * u - q_heat * (1.0f - l);
            float p = (gam - 1.0f) * r * eth;
            if (!isfinite(p)) {
                lflags |= CMB_ST_NONFINITE;
                continue;
            }
            if (p < 1.0e-10f) p = 1.0e-10f;
            c->rho_out[base + i] = r;
            c->u_out[base + i] = u;
            c->p_out[base + i] = p;
            c->lam_out[base + i] = l;
            m_fin += (double)r;
            mom_fin += (double)m;
            e_fin += (double)E;
            if (p > p_max) p_max = p;
            if (c->need_met) {
                ssq_add(&sc, &ss, (double)p);
                if ((double)p > pk) pk = (double)p;
            }
        }

        float cj16[16];
        det_compute_cj_znd(gam, q_heat, r_spec, k_arrh, t_act, rho0, p0, ord2,
                           cj16);
        cj16[13] = (float)(fabs(m_fin - m_init) / (fabs(m_init) + 1.0e-12));
        cj16[14] = (float)(fabs(mom_fin - mom_init) /
                           (fabs(mom_init) + fabs(m_init) * (double)cj16[0] + 1.0e-12));
        cj16[15] = (float)(fabs(e_fin - e_init) / (fabs(e_init) + 1.0e-12));
        if (c->cj_out != NULL) {
            float *co = c->cj_out + (size_t)b * BM_COMBUST_DET_CJ_STRIDE;
            for (uint32_t j = 0u; j < 16u; j++) {
                co[j] = cj16[j];
                if (!isfinite(cj16[j])) lflags |= CMB_ST_NONFINITE;
            }
        }
        if (c->need_met) {
            if (!isfinite(p_max) || !isfinite(cj16[0])) {
                lflags |= CMB_ST_NONFINITE;
            }
            tot_p += (double)p_max;
            if ((double)cj16[0] > max_dcj) max_dcj = (double)cj16[0];
        }
    }

    cmb_scratch_free(ws, ws_slot);
    if (lflags != 0u) {
        atomic_fetch_or_explicit(&c->st_flags, lflags, memory_order_relaxed);
    }
    if (c->need_met) {
        c->tot_p[pid] = tot_p;
        c->max_dcj[pid] = max_dcj;
        c->ssq_sc[pid] = sc;
        c->ssq_ss[pid] = ss;
        c->peak_p[pid] = pk;
    }
}

CMB_HIDDEN bm_status bm_combust_cpu_detonation_range(
    const float *rho_in, const float *u_in, const float *p_in,
    const float *lam_in, const float *tube_cfg_in, float *rho_out, float *u_out,
    float *p_out, float *lam_out, float *cj_znd_out,
    const bm_combust_detonation_params *params, uint32_t t0, uint32_t t1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    if (t0 >= t1) return BM_OK;
    const uint32_t cnt = t1 - t0;
    const uint32_t parts = resolve_threads(params->threads, cnt, 2u);
    det_worker_ctx wc;
    memset(&wc, 0, sizeof wc);
    wc.rho_in = rho_in;
    wc.u_in = u_in;
    wc.p_in = p_in;
    wc.lam_in = lam_in;
    wc.cfg_in = tube_cfg_in;
    wc.rho_out = rho_out;
    wc.u_out = u_out;
    wc.p_out = p_out;
    wc.lam_out = lam_out;
    wc.cj_out = cj_znd_out;
    wc.t0 = t0;
    wc.t1 = t1;
    wc.nx = params->n_cells;
    wc.n_steps = params->n_steps;
    wc.bc_mode = params->bc_mode;
    wc.flags = params->flags;
    wc.dx = params->dx;
    wc.dt = params->dt;
    wc.parts = parts;
    wc.need_met = (tot_out != NULL);
    atomic_init(&wc.st_flags, 0u);

    if (parts <= 1u) {
        detonation_worker(&wc, 0u);
    } else {
        bm_sme_pool_run(detonation_worker, &wc, parts);
    }
    bm_status st =
        flags_to_status(atomic_load_explicit(&wc.st_flags, memory_order_relaxed));
    if (st == BM_OK && tot_out != NULL) {
        double tp = 0.0, md = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t p = 0u; p < parts; p++) {
            tp += wc.tot_p[p];
            if (wc.max_dcj[p] > md) md = wc.max_dcj[p];
            ssq_merge(&sc, &ss, wc.ssq_sc[p], wc.ssq_ss[p]);
            if (wc.peak_p[p] > pk) pk = wc.peak_p[p];
        }
        *tot_out = tp;
        *aux_out = md;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return st;
}

bm_status bm_cpu_combust_detonation_f32(
    const float *rho_in, const float *u_in, const float *p_in,
    const float *lam_in, const float *tube_cfg_in, float *rho_out, float *u_out,
    float *p_out, float *lam_out, float *cj_znd_out,
    const bm_combust_detonation_params *params, bm_combust_info *info)
{
    bm_status st = bm_combust_detonation_params_check(params);
    if (st != BM_OK) return st;
    if (rho_in == NULL || u_in == NULL || p_in == NULL || lam_in == NULL ||
        tube_cfg_in == NULL || rho_out == NULL || u_out == NULL ||
        p_out == NULL || lam_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nt = params->n_tubes, nx = params->n_cells;
    const size_t nb = nt * nx * 4u;
    cmb_ptr_range ins[5] = {
        {rho_in, nb},
        {u_in, nb},
        {p_in, nb},
        {lam_in, nb},
        {tube_cfg_in, nt * BM_COMBUST_DET_CFG_STRIDE * 4u},
    };
    cmb_ptr_range outs[5] = {
        {rho_out, nb},
        {u_out, nb},
        {p_out, nb},
        {lam_out, nb},
        {cj_znd_out, cj_znd_out ? nt * BM_COMBUST_DET_CJ_STRIDE * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_combust_cpu_detonation_range(
        rho_in, u_in, p_in, lam_in, tube_cfg_in, rho_out, u_out, p_out, lam_out,
        cj_znd_out, params, 0u, params->n_tubes, info ? &tot : NULL,
        info ? &aux : NULL, info ? &sc : NULL, info ? &ss : NULL,
        info ? &pk : NULL);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_tubes;
        info->iters_used = params->n_steps;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, nt * nx);
        info->output_peak = pk;
    }
    return st;
}

// ===========================================================================
// PILLAR 6: Batched Evaporating Fuel Spray Droplets & MOMIC Soot Moments
// ===========================================================================

typedef struct spray_worker_ctx {
    const float *drop_in, *gas_in, *soot_in;
    float *drop_out, *soot_out;
    uint32_t d0, d1, n_steps, parts, flags;
    bm_combust_spray_params p;
    float p_ref, cc_coeff, sc_cbrt, pr_cbrt, phi_base, pi_rho_6;
    int need_met;
    _Atomic uint32_t st_flags;
    double tot_mvap[BM_COMBUST_MAX_THREADS];
    double max_td[BM_COMBUST_MAX_THREADS];
    double ssq_sc[BM_COMBUST_MAX_THREADS];
    double ssq_ss[BM_COMBUST_MAX_THREADS];
    double peak_d[BM_COMBUST_MAX_THREADS];
} spray_worker_ctx;

static inline void soot_momic_half_step(float *m0, float *m1, float *m2,
                                        float dt_h, float soot_src, float k_nuc,
                                        float m_nuc, float k_sg, float k_ox)
{
    float r_nuc = k_nuc * soot_src;
    if (r_nuc > 0.0f) {
        float dm0 = r_nuc * dt_h;
        *m0 += dm0;
        *m1 += m_nuc * dm0;
        *m2 += (m_nuc * m_nuc) * dm0;
    }
    float k_surf = (k_sg - k_ox) * soot_src;
    if (k_surf != 0.0f && *m0 > 1.0e-30f && *m1 > 1.0e-38f && *m2 > 1.0e-38f) {
        float l0 = logf(*m0), l1 = logf(*m1), l2 = logf(*m2);
        float m23 = expf((2.0f / 9.0f) * l0 + (8.0f / 9.0f) * l1 -
                         (1.0f / 9.0f) * l2);
        float m53 = expf((-1.0f / 9.0f) * l0 + (5.0f / 9.0f) * l1 +
                         (5.0f / 9.0f) * l2);
        float n1 = *m1 + k_surf * m23 * dt_h;
        float n2 = *m2 + 2.0f * k_surf * m53 * dt_h;
        if (n1 < 0.0f) n1 = 0.0f;
        if (n2 < 0.0f) n2 = 0.0f;
        *m1 = n1;
        *m2 = n2;
    }
}

static void spray_eval_scalar(const spray_worker_ctx *c, uint32_t d,
                              uint32_t *lflags, double *tot_mvap,
                              double *max_td, double *sc, double *ss,
                              double *pk)
{
    const float *di = c->drop_in + (size_t)d * BM_COMBUST_SPRAY_DROP_STRIDE;
    const float *gi = c->gas_in + (size_t)d * BM_COMBUST_SPRAY_GAS_STRIDE;
    const float *si =
        c->soot_in ? (c->soot_in + (size_t)d * BM_COMBUST_SPRAY_SOOT_STRIDE) : NULL;

    uint32_t bad = 0u;
    for (uint32_t j = 0u; j < 8u; j++) {
        if (!isfinite(di[j]) || !isfinite(gi[j])) bad |= CMB_ST_NONFINITE;
    }
    if (si != NULL) {
        for (uint32_t j = 0u; j < 4u; j++) {
            if (!isfinite(si[j])) bad |= CMB_ST_NONFINITE;
        }
    }
    if ((bad & CMB_ST_NONFINITE) != 0u) {
        *lflags |= CMB_ST_NONFINITE;
        return;
    }

    float x = di[0], y = di[1], vx = di[2], vy = di[3];
    float D = di[4], Td = di[5], mvap = di[6], qgas = di[7];
    float vgx = gi[0], vgy = gi[1], Tg = gi[2], Pg = gi[3];
    float rhog = gi[4], mug = gi[5], yv_inf = gi[6], ssrc = gi[7];

    if (D < 0.0f || !f32_pos_derived_ok(Td) || mvap < 0.0f ||
        !f32_pos_derived_ok(Tg) || !f32_pos_derived_ok(Pg) ||
        !f32_pos_derived_ok(rhog) || !f32_pos_derived_ok(mug) ||
        yv_inf < 0.0f || yv_inf >= 1.0f || ssrc < 0.0f) {
        *lflags |= CMB_ST_RANGE;
        return;
    }
    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f;
    if (si != NULL) {
        m0 = si[0]; m1 = si[1]; m2 = si[2];
        if (m0 < 0.0f || m1 < 0.0f || m2 < 0.0f) {
            *lflags |= CMB_ST_RANGE;
            return;
        }
    }

    const int stokes = (c->flags & BM_COMBUST_SPRAY_FLAG_STOKES) != 0u;
    const int iso_t = (c->flags & BM_COMBUST_SPRAY_FLAG_ISOTHERMAL) != 0u;
    const int no_evap = (c->flags & BM_COMBUST_SPRAY_FLAG_NO_EVAP) != 0u;
    const float dt = c->p.dt;
    const float dt_h = 0.5f * dt;
    const float inv_tboil = 1.0f / c->p.t_boil;
    const float kevap_fac = (4.0f * mug) / (c->p.rho_l * c->p.schmidt);
    const float d_min = 1.0e-9f;

    float D2 = D * D;
    for (uint32_t step = 0u; step < c->n_steps; step++) {
        if (D > d_min) {
            float rvx = vx - vgx, rvy = vy - vgy;
            float vrel = sqrtf(rvx * rvx + rvy * rvy);
            float Re = (rhog * vrel * D) / mug;
            float fD = 1.0f;
            if (!stokes) {
                if (Re <= 1000.0f) fD = 1.0f + 0.15f * powf(Re, 0.687f);
                else fD = (0.44f * Re) / 24.0f;
            }
            float tau_p = (c->p.rho_l * D2) / (18.0f * mug);
            float decay = (tau_p > 1.0e-20f) ? expf(-(fD * dt) / tau_p) : 0.0f;
            float vx_new = vgx + rvx * decay;
            float vy_new = vgy + rvy * decay;
            x += 0.5f * (vx + vx_new) * dt;
            y += 0.5f * (vy + vy_new) * dt;
            vx = vx_new;
            vy = vy_new;

            if (!no_evap) {
                float sqRe = sqrtf(Re);
                float Sh = 2.0f + 0.6f * sqRe * c->sc_cbrt;
                float Nu = 2.0f + 0.6f * sqRe * c->pr_cbrt;
                float cc_arg = c->cc_coeff * (inv_tboil - 1.0f / Td);
                if (cc_arg > 40.0f) cc_arg = 40.0f;
                if (cc_arg < -60.0f) cc_arg = -60.0f;
                float psat = c->p_ref * expf(cc_arg);
                float xvs = psat / Pg;
                if (xvs > 0.999999f) xvs = 0.999999f;
                float yvs = (xvs * c->p.w_vap) /
                            (xvs * c->p.w_vap + (1.0f - xvs) * c->p.w_gas);
                float bm = (yvs > yv_inf) ? ((yvs - yv_inf) / (1.0f - yvs)) : 0.0f;
                float ln1bm = logf(1.0f + bm);
                float kevap = kevap_fac * Sh * ln1bm;

                float D_old = D;
                float D2_new = D2 - kevap * dt;
                if (D2_new < 0.0f) D2_new = 0.0f;
                float D_new = sqrtf(D2_new);
                float m_old = c->pi_rho_6 * (D_old * D2);
                float m_new = c->pi_rho_6 * (D_new * D2_new);
                float dm_evap = m_old - m_new;
                if (dm_evap < 0.0f) dm_evap = 0.0f;
                mvap += dm_evap;

                if (!iso_t && m_old > 1.0e-30f) {
                    float phi = c->phi_base * (Sh / Nu);
                    float ln1bt = phi * ln1bm;
                    float bt = expf(ln1bt) - 1.0f;
                    float fT = (bt > 1.0e-5f) ? (ln1bt / bt) : (1.0f - 0.5f * bt);
                    float d_mid = 0.5f * (D_old + D_new);
                    float h_cond = CMB_PI_F32 * c->p.k_gas * d_mid * Nu * fT;
                    float mcp = m_old * c->p.cp_l;
                    float alpha_t = (h_cond * dt) / mcp;
                    float lat_dT = (dm_evap * c->p.lv_heat) / mcp;
                    float Td_new = (Td + alpha_t * Tg - lat_dT) / (1.0f + alpha_t);
                    if (Td_new < 100.0f) Td_new = 100.0f;
                    if (Td_new > c->p.t_boil) Td_new = c->p.t_boil;
                    qgas += h_cond * (Tg - Td_new) * dt;
                    Td = Td_new;
                }
                D2 = D2_new;
                D = D_new;
            }
        } else {
            x += vx * dt;
            y += vy * dt;
        }

        if (si != NULL) {
            soot_momic_half_step(&m0, &m1, &m2, dt_h, ssrc, c->p.k_nuc,
                                 c->p.m_nuc, c->p.k_sg, c->p.k_ox);
            if (c->p.beta_coag > 0.0f) {
                float bdt = c->p.beta_coag * dt;
                m0 = m0 / (1.0f + 0.5f * bdt * m0);
                m2 = m2 + bdt * (m1 * m1);
            }
            soot_momic_half_step(&m0, &m1, &m2, dt_h, ssrc, c->p.k_nuc,
                                 c->p.m_nuc, c->p.k_sg, c->p.k_ox);
        }
    }

    if (!isfinite(x) || !isfinite(y) || !isfinite(vx) || !isfinite(vy) ||
        !isfinite(D) || !isfinite(Td) || !isfinite(mvap) || !isfinite(qgas) ||
        !isfinite(m0) || !isfinite(m1) || !isfinite(m2)) {
        *lflags |= CMB_ST_NONFINITE;
        return;
    }

    float *dout = c->drop_out + (size_t)d * BM_COMBUST_SPRAY_DROP_STRIDE;
    dout[0] = x; dout[1] = y; dout[2] = vx; dout[3] = vy;
    dout[4] = D; dout[5] = Td; dout[6] = mvap; dout[7] = qgas;
    if (c->soot_out != NULL) {
        float *sout = c->soot_out + (size_t)d * BM_COMBUST_SPRAY_SOOT_STRIDE;
        sout[0] = m0; sout[1] = m1; sout[2] = m2; sout[3] = 0.0f;
    }
    if (c->need_met) {
        *tot_mvap += (double)mvap;
        if ((double)Td > *max_td) *max_td = (double)Td;
        ssq_add(sc, ss, (double)D);
        if ((double)D > *pk) *pk = (double)D;
    }
}

static void spray_worker(void *vctx, uint32_t pid)
{
    spray_worker_ctx *c = (spray_worker_ctx *)vctx;
    const uint32_t total = c->d1 - c->d0;
    const uint32_t b0 = c->d0 + (uint32_t)(((uint64_t)total * pid) / c->parts);
    const uint32_t b1 =
        c->d0 + (uint32_t)(((uint64_t)total * (pid + 1u)) / c->parts);

    uint32_t lflags = 0u;
    double tot_mvap = 0.0, max_td = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    const int stokes = (c->flags & BM_COMBUST_SPRAY_FLAG_STOKES) != 0u;
    const int iso_t = (c->flags & BM_COMBUST_SPRAY_FLAG_ISOTHERMAL) != 0u;
    const int no_evap = (c->flags & BM_COMBUST_SPRAY_FLAG_NO_EVAP) != 0u;

    // Fast 4-droplet pure ARM64 NEON path for the hot spray-evaporation loop
    uint32_t d = b0;
    if (!no_evap) {
        const float32x4_t v_dt = vdupq_n_f32(c->p.dt);
        const float32x4_t v_dth = vdupq_n_f32(0.5f * c->p.dt);
        const float32x4_t v_rhol = vdupq_n_f32(c->p.rho_l);
        const float32x4_t v_inv_tb = vdupq_n_f32(1.0f / c->p.t_boil);
        const float32x4_t v_cc = vdupq_n_f32(c->cc_coeff);
        const float32x4_t v_pref = vdupq_n_f32(c->p_ref);
        const float32x4_t v_wv = vdupq_n_f32(c->p.w_vap);
        const float32x4_t v_wg = vdupq_n_f32(c->p.w_gas);
        const float32x4_t v_kevap_d = vdupq_n_f32(4.0f / (c->p.rho_l * c->p.schmidt));
        const float32x4_t v_sc3 = vdupq_n_f32(0.6f * c->sc_cbrt);
        const float32x4_t v_pr3 = vdupq_n_f32(0.6f * c->pr_cbrt);
        const float32x4_t v_pi_r6 = vdupq_n_f32(c->pi_rho_6);
        const float32x4_t v_cpl = vdupq_n_f32(c->p.cp_l);
        const float32x4_t v_lv = vdupq_n_f32(c->p.lv_heat);
        const float32x4_t v_pik = vdupq_n_f32(CMB_PI_F32 * c->p.k_gas);
        const float32x4_t v_phib = vdupq_n_f32(c->phi_base);
        const float32x4_t v_tb = vdupq_n_f32(c->p.t_boil);
        const float32x4_t v_dmin = vdupq_n_f32(1.0e-9f);
        const float32x4_t v_one = vdupq_n_f32(1.0f);
        const float32x4_t v_zero = vdupq_n_f32(0.0f);

        for (; d + 4u <= b1; d += 4u) {
            float ax[4], ay[4], avx[4], avy[4], aD[4], aTd[4], amv[4], aqg[4];
            float avgx[4], avgy[4], aTg[4], aPg[4], arg[4], amug[4], ayi[4], ass[4];
            float am0[4] = {0}, am1[4] = {0}, am2[4] = {0};
            int need_scalar = 0;
            for (uint32_t q = 0u; q < 4u; q++) {
                const float *di =
                    c->drop_in + (size_t)(d + q) * BM_COMBUST_SPRAY_DROP_STRIDE;
                const float *gi =
                    c->gas_in + (size_t)(d + q) * BM_COMBUST_SPRAY_GAS_STRIDE;
                ax[q] = di[0]; ay[q] = di[1]; avx[q] = di[2]; avy[q] = di[3];
                aD[q] = di[4]; aTd[q] = di[5]; amv[q] = di[6]; aqg[q] = di[7];
                avgx[q] = gi[0]; avgy[q] = gi[1]; aTg[q] = gi[2]; aPg[q] = gi[3];
                arg[q] = gi[4]; amug[q] = gi[5]; ayi[q] = gi[6]; ass[q] = gi[7];
                if (!isfinite(ax[q]) || !isfinite(ay[q]) || !isfinite(avx[q]) ||
                    !isfinite(avy[q]) || !isfinite(aD[q]) || !isfinite(aTd[q]) ||
                    !isfinite(amv[q]) || !isfinite(aqg[q]) || !isfinite(avgx[q]) ||
                    !isfinite(avgy[q]) || !isfinite(aTg[q]) || !isfinite(aPg[q]) ||
                    !isfinite(arg[q]) || !isfinite(amug[q]) || !isfinite(ayi[q]) ||
                    !isfinite(ass[q]) || aD[q] <= 1.0e-9f ||
                    !f32_pos_derived_ok(aTd[q]) || amv[q] < 0.0f ||
                    !f32_pos_derived_ok(aTg[q]) || !f32_pos_derived_ok(aPg[q]) ||
                    !f32_pos_derived_ok(arg[q]) || !f32_pos_derived_ok(amug[q]) ||
                    ayi[q] < 0.0f || ayi[q] >= 1.0f || ass[q] < 0.0f) {
                    need_scalar = 1;
                    break;
                }
                if (c->soot_in != NULL) {
                    const float *si =
                        c->soot_in + (size_t)(d + q) * BM_COMBUST_SPRAY_SOOT_STRIDE;
                    am0[q] = si[0]; am1[q] = si[1]; am2[q] = si[2];
                    if (!isfinite(si[0]) || !isfinite(si[1]) ||
                        !isfinite(si[2]) || !isfinite(si[3]) || si[0] < 0.0f ||
                        si[1] < 0.0f || si[2] < 0.0f) {
                        need_scalar = 1;
                        break;
                    }
                }
            }
            if (need_scalar) {
                for (uint32_t q = 0u; q < 4u; q++) {
                    spray_eval_scalar(c, d + q, &lflags, &tot_mvap, &max_td,
                                      &sc, &ss, &pk);
                }
                continue;
            }

            float32x4_t vx = vld1q_f32(avx), vy = vld1q_f32(avy);
            float32x4_t x = vld1q_f32(ax), y = vld1q_f32(ay);
            float32x4_t D = vld1q_f32(aD), Td = vld1q_f32(aTd);
            float32x4_t mv = vld1q_f32(amv), qg = vld1q_f32(aqg);
            float32x4_t vgx = vld1q_f32(avgx), vgy = vld1q_f32(avgy);
            float32x4_t Tg = vld1q_f32(aTg), Pg = vld1q_f32(aPg);
            float32x4_t rhog = vld1q_f32(arg), mug = vld1q_f32(amug);
            float32x4_t yvi = vld1q_f32(ayi), ssrc = vld1q_f32(ass);
            float32x4_t m0 = vld1q_f32(am0), m1 = vld1q_f32(am1),
                        m2 = vld1q_f32(am2);
            float32x4_t D2 = vmulq_f32(D, D);
            float32x4_t kevap_fac = vmulq_f32(v_kevap_d, mug);
            float32x4_t inv18mu = vdivq_f32(v_rhol, vmulq_f32(vdupq_n_f32(18.0f), mug));

            for (uint32_t step = 0u; step < c->n_steps; step++) {
                uint32x4_t alive = vcgtq_f32(D, v_dmin);
                float32x4_t rvx = vsubq_f32(vx, vgx);
                float32x4_t rvy = vsubq_f32(vy, vgy);
                float32x4_t vrel = vsqrtq_f32(vmlaq_f32(vmulq_f32(rvx, rvx), rvy, rvy));
                float32x4_t Re = vdivq_f32(vmulq_f32(vmulq_f32(rhog, vrel), D), mug);
                float32x4_t fD = v_one;
                if (!stokes) {
                    uint32x4_t lo_re = vcleq_f32(Re, vdupq_n_f32(1000.0f));
                    uint32x4_t pos_re = vcgtq_f32(Re, vdupq_n_f32(1.0e-20f));
                    float32x4_t re_safe = vbslq_f32(pos_re, Re, v_one);
                    float32x4_t re_pow =
                        vbslq_f32(pos_re,
                                  neon_exp_f32(vmulq_f32(vdupq_n_f32(0.687f),
                                                         neon_log_f32(re_safe))),
                                  v_zero);
                    float32x4_t fd_lo = vmlaq_f32(v_one, vdupq_n_f32(0.15f), re_pow);
                    float32x4_t fd_hi = vmulq_f32(Re, vdupq_n_f32(0.44f / 24.0f));
                    fD = vbslq_f32(lo_re, fd_lo, fd_hi);
                }
                float32x4_t tau_p = vmulq_f32(inv18mu, D2);
                uint32x4_t tp_ok = vcgtq_f32(tau_p, vdupq_n_f32(1.0e-20f));
                float32x4_t dec = vbslq_f32(
                    tp_ok,
                    neon_exp_f32(vnegq_f32(vdivq_f32(vmulq_f32(fD, v_dt),
                                                     vbslq_f32(tp_ok, tau_p, v_one)))),
                    v_zero);
                float32x4_t vxn = vbslq_f32(alive, vmlaq_f32(vgx, rvx, dec), vx);
                float32x4_t vyn = vbslq_f32(alive, vmlaq_f32(vgy, rvy, dec), vy);
                x = vmlaq_f32(x, vaddq_f32(vx, vxn), v_dth);
                y = vmlaq_f32(y, vaddq_f32(vy, vyn), v_dth);
                vx = vxn;
                vy = vyn;

                float32x4_t sqRe = vsqrtq_f32(Re);
                float32x4_t Sh = vmlaq_f32(vdupq_n_f32(2.0f), v_sc3, sqRe);
                float32x4_t Nu = vmlaq_f32(vdupq_n_f32(2.0f), v_pr3, sqRe);
                float32x4_t cc_raw =
                    vmulq_f32(v_cc, vsubq_f32(v_inv_tb, vdivq_f32(v_one, Td)));
                uint32x4_t cc_fin = vcltq_u32(
                    vandq_u32(vreinterpretq_u32_f32(cc_raw),
                              vdupq_n_u32(0x7FFFFFFFu)),
                    vdupq_n_u32(0x7F800000u));
                float32x4_t cc_arg = vbslq_f32(
                    cc_fin,
                    vminq_f32(vmaxq_f32(cc_raw, vdupq_n_f32(-60.0f)),
                              vdupq_n_f32(40.0f)),
                    cc_raw);
                float32x4_t psat = vmulq_f32(v_pref, neon_exp_f32(cc_arg));
                float32x4_t xvs = vdivq_f32(psat, Pg);
                xvs = vbslq_f32(vcgtq_f32(xvs, vdupq_n_f32(0.999999f)),
                                vdupq_n_f32(0.999999f), xvs);
                float32x4_t xw = vmulq_f32(xvs, v_wv);
                float32x4_t yvs =
                    vdivq_f32(xw, vmlaq_f32(xw, vsubq_f32(v_one, xvs), v_wg));
                float32x4_t bm_raw =
                    vdivq_f32(vsubq_f32(yvs, yvi), vsubq_f32(v_one, yvs));
                float32x4_t bm = vbslq_f32(
                    vcltq_f32(bm_raw, v_zero), v_zero, bm_raw);
                float32x4_t ln1bm = neon_log_f32(vaddq_f32(v_one, bm));
                float32x4_t kevap = vmulq_f32(vmulq_f32(kevap_fac, Sh), ln1bm);

                float32x4_t d2_raw = vmlsq_f32(D2, kevap, v_dt);
                float32x4_t D2_new = vbslq_f32(
                    alive, vbslq_f32(vcltq_f32(d2_raw, v_zero), v_zero, d2_raw),
                    D2);
                float32x4_t D_new = vsqrtq_f32(D2_new);
                float32x4_t m_old = vmulq_f32(v_pi_r6, vmulq_f32(D, D2));
                float32x4_t m_new = vmulq_f32(v_pi_r6, vmulq_f32(D_new, D2_new));
                float32x4_t dm_raw = vsubq_f32(m_old, m_new);
                float32x4_t dm = vbslq_f32(
                    alive, vbslq_f32(vcltq_f32(dm_raw, v_zero), v_zero, dm_raw),
                    v_zero);
                mv = vaddq_f32(mv, dm);

                if (!iso_t) {
                    uint32x4_t m_ok = vandq_u32(alive, vcgtq_f32(m_old, vdupq_n_f32(1.0e-30f)));
                    float32x4_t phi = vmulq_f32(v_phib, vdivq_f32(Sh, Nu));
                    float32x4_t ln1bt = vmulq_f32(phi, ln1bm);
                    float32x4_t bt = vsubq_f32(neon_exp_f32(ln1bt), v_one);
                    uint32x4_t bt_hi = vcgtq_f32(bt, vdupq_n_f32(1.0e-5f));
                    float32x4_t fT = vbslq_f32(
                        bt_hi,
                        vdivq_f32(ln1bt, vbslq_f32(bt_hi, bt, v_one)),
                        vmlsq_f32(v_one, vdupq_n_f32(0.5f), bt));
                    float32x4_t dmid = vmulq_f32(vdupq_n_f32(0.5f), vaddq_f32(D, D_new));
                    float32x4_t hc = vmulq_f32(vmulq_f32(v_pik, dmid), vmulq_f32(Nu, fT));
                    float32x4_t mcp = vbslq_f32(m_ok, vmulq_f32(m_old, v_cpl), v_one);
                    float32x4_t al = vdivq_f32(vmulq_f32(hc, v_dt), mcp);
                    float32x4_t ldT = vdivq_f32(vmulq_f32(dm, v_lv), mcp);
                    float32x4_t Tdn =
                        vdivq_f32(vsubq_f32(vmlaq_f32(Td, al, Tg), ldT),
                                  vaddq_f32(v_one, al));
                    Tdn = vbslq_f32(vcltq_f32(Tdn, vdupq_n_f32(100.0f)),
                                    vdupq_n_f32(100.0f), Tdn);
                    Tdn = vbslq_f32(vcgtq_f32(Tdn, v_tb), v_tb, Tdn);
                    qg = vbslq_f32(m_ok,
                                   vmlaq_f32(qg, vmulq_f32(hc, vsubq_f32(Tg, Tdn)), v_dt),
                                   qg);
                    Td = vbslq_f32(m_ok, Tdn, Td);
                }
                D2 = D2_new;
                D = D_new;

                if (c->soot_in != NULL) {
                    // Half-step nucleation + HACA, full-step Riccati coagulation, half-step
                    for (int half = 0; half < 2; half++) {
                        if (c->p.k_nuc > 0.0f) {
                            float32x4_t dm0 =
                                vmulq_f32(vmulq_f32(vdupq_n_f32(c->p.k_nuc), ssrc),
                                          v_dth);
                            m0 = vaddq_f32(m0, dm0);
                            m1 = vmlaq_f32(m1, vdupq_n_f32(c->p.m_nuc), dm0);
                            m2 = vmlaq_f32(m2, vdupq_n_f32(c->p.m_nuc * c->p.m_nuc),
                                           dm0);
                        }
                        if (c->p.k_sg != c->p.k_ox) {
                            uint32x4_t sok =
                                vandq_u32(vcgtq_f32(m0, vdupq_n_f32(1.0e-30f)),
                                          vandq_u32(vcgtq_f32(m1, vdupq_n_f32(1.0e-38f)),
                                                    vcgtq_f32(m2, vdupq_n_f32(1.0e-38f))));
                            float32x4_t l0 = neon_log_f32(vbslq_f32(sok, m0, v_one));
                            float32x4_t l1 = neon_log_f32(vbslq_f32(sok, m1, v_one));
                            float32x4_t l2 = neon_log_f32(vbslq_f32(sok, m2, v_one));
                            float32x4_t m23 = neon_exp_f32(vmlsq_f32(
                                vmlaq_f32(vmulq_f32(vdupq_n_f32(2.0f / 9.0f), l0),
                                          vdupq_n_f32(8.0f / 9.0f), l1),
                                vdupq_n_f32(1.0f / 9.0f), l2));
                            float32x4_t m53 = neon_exp_f32(vmlaq_f32(
                                vmlaq_f32(vmulq_f32(vdupq_n_f32(-1.0f / 9.0f), l0),
                                          vdupq_n_f32(5.0f / 9.0f), l1),
                                vdupq_n_f32(5.0f / 9.0f), l2));
                            float32x4_t ks = vmulq_f32(
                                vmulq_f32(vdupq_n_f32(c->p.k_sg - c->p.k_ox), ssrc),
                                v_dth);
                            float32x4_t n1 = vmlaq_f32(m1, ks, m23);
                            float32x4_t n2 = vmlaq_f32(
                                m2, vmulq_f32(vdupq_n_f32(2.0f), ks), m53);
                            n1 = vbslq_f32(vcltq_f32(n1, v_zero), v_zero, n1);
                            n2 = vbslq_f32(vcltq_f32(n2, v_zero), v_zero, n2);
                            m1 = vbslq_f32(sok, n1, m1);
                            m2 = vbslq_f32(sok, n2, m2);
                        }
                        if (half == 0 && c->p.beta_coag > 0.0f) {
                            float32x4_t bdt = vdupq_n_f32(c->p.beta_coag * c->p.dt);
                            m0 = vdivq_f32(m0, vmlaq_f32(v_one, vmulq_f32(vdupq_n_f32(0.5f), bdt), m0));
                            m2 = vmlaq_f32(m2, bdt, vmulq_f32(m1, m1));
                        }
                    }
                }
            }

            if (!neon_all_finite(x) || !neon_all_finite(y) ||
                !neon_all_finite(vx) || !neon_all_finite(vy) ||
                !neon_all_finite(D) || !neon_all_finite(Td) ||
                !neon_all_finite(mv) || !neon_all_finite(qg) ||
                !neon_all_finite(m0) || !neon_all_finite(m1) ||
                !neon_all_finite(m2)) {
                lflags |= CMB_ST_NONFINITE;
                continue;
            }

            vst1q_f32(ax, x); vst1q_f32(ay, y); vst1q_f32(avx, vx); vst1q_f32(avy, vy);
            vst1q_f32(aD, D); vst1q_f32(aTd, Td); vst1q_f32(amv, mv); vst1q_f32(aqg, qg);
            if (c->soot_out != NULL) {
                vst1q_f32(am0, m0); vst1q_f32(am1, m1); vst1q_f32(am2, m2);
            }
            for (uint32_t q = 0u; q < 4u; q++) {
                float *dout =
                    c->drop_out + (size_t)(d + q) * BM_COMBUST_SPRAY_DROP_STRIDE;
                dout[0] = ax[q]; dout[1] = ay[q]; dout[2] = avx[q]; dout[3] = avy[q];
                dout[4] = aD[q]; dout[5] = aTd[q]; dout[6] = amv[q]; dout[7] = aqg[q];
                if (c->soot_out != NULL) {
                    float *sout =
                        c->soot_out + (size_t)(d + q) * BM_COMBUST_SPRAY_SOOT_STRIDE;
                    sout[0] = am0[q]; sout[1] = am1[q]; sout[2] = am2[q]; sout[3] = 0.0f;
                }
                if (c->need_met) {
                    tot_mvap += (double)amv[q];
                    if ((double)aTd[q] > max_td) max_td = (double)aTd[q];
                    ssq_add(&sc, &ss, (double)aD[q]);
                    if ((double)aD[q] > pk) pk = (double)aD[q];
                }
            }
        }
    }

    for (; d < b1; d++) {
        spray_eval_scalar(c, d, &lflags, &tot_mvap, &max_td, &sc, &ss, &pk);
    }

    if (lflags != 0u) {
        atomic_fetch_or_explicit(&c->st_flags, lflags, memory_order_relaxed);
    }
    if (c->need_met) {
        c->tot_mvap[pid] = tot_mvap;
        c->max_td[pid] = max_td;
        c->ssq_sc[pid] = sc;
        c->ssq_ss[pid] = ss;
        c->peak_d[pid] = pk;
    }
}

CMB_HIDDEN bm_status bm_combust_cpu_spray_range(
    const float *drop_in, const float *gas_in, const float *soot_in,
    float *drop_out, float *soot_out, const bm_combust_spray_params *params,
    uint32_t d0, uint32_t d1, double *tot_out, double *aux_out, double *sc_out,
    double *ss_out, double *pk_out)
{
    if (d0 >= d1) return BM_OK;
    const uint32_t cnt = d1 - d0;
    const uint32_t parts = resolve_threads(params->threads, cnt, 32u);
    spray_worker_ctx wc;
    memset(&wc, 0, sizeof wc);
    wc.drop_in = drop_in;
    wc.gas_in = gas_in;
    wc.soot_in = soot_in;
    wc.drop_out = drop_out;
    wc.soot_out = soot_out;
    wc.d0 = d0;
    wc.d1 = d1;
    wc.n_steps = params->n_steps;
    wc.flags = params->flags;
    wc.p = *params;
    wc.p_ref = params->p_ref == 0.0f ? CMB_PREF_DEF : params->p_ref;
    wc.cc_coeff = (params->lv_heat * params->w_vap) / CMB_RU_F32;
    wc.sc_cbrt = cbrtf(params->schmidt);
    wc.pr_cbrt = cbrtf(params->prandtl);
    wc.phi_base = (params->cp_vap / params->cp_gas) *
                  (params->prandtl / params->schmidt);
    wc.pi_rho_6 = (CMB_PI_F32 / 6.0f) * params->rho_l;
    wc.parts = parts;
    wc.need_met = (tot_out != NULL);
    atomic_init(&wc.st_flags, 0u);

    if (parts <= 1u) {
        spray_worker(&wc, 0u);
    } else {
        bm_sme_pool_run(spray_worker, &wc, parts);
    }
    bm_status st =
        flags_to_status(atomic_load_explicit(&wc.st_flags, memory_order_relaxed));
    if (st == BM_OK && tot_out != NULL) {
        double tm = 0.0, mt = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t p = 0u; p < parts; p++) {
            tm += wc.tot_mvap[p];
            if (wc.max_td[p] > mt) mt = wc.max_td[p];
            ssq_merge(&sc, &ss, wc.ssq_sc[p], wc.ssq_ss[p]);
            if (wc.peak_d[p] > pk) pk = wc.peak_d[p];
        }
        *tot_out = tm;
        *aux_out = mt;
        *sc_out = sc;
        *ss_out = ss;
        *pk_out = pk;
    }
    return st;
}

bm_status bm_cpu_combust_spray_f32(const float *drop_in, const float *gas_in,
                                   const float *soot_in, float *drop_out,
                                   float *soot_out,
                                   const bm_combust_spray_params *params,
                                   bm_combust_info *info)
{
    bm_status st = bm_combust_spray_params_check(params);
    if (st != BM_OK) return st;
    if (drop_in == NULL || gas_in == NULL || drop_out == NULL) return BM_ERR_ARG;
    if (soot_out != NULL && soot_in == NULL) return BM_ERR_ARG;

    const size_t nd = params->n_drops;
    cmb_ptr_range ins[3] = {
        {drop_in, nd * BM_COMBUST_SPRAY_DROP_STRIDE * 4u},
        {gas_in, nd * BM_COMBUST_SPRAY_GAS_STRIDE * 4u},
        {soot_in, soot_in ? nd * BM_COMBUST_SPRAY_SOOT_STRIDE * 4u : 0u},
    };
    cmb_ptr_range outs[2] = {
        {drop_out, nd * BM_COMBUST_SPRAY_DROP_STRIDE * 4u},
        {soot_out, soot_out ? nd * BM_COMBUST_SPRAY_SOOT_STRIDE * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 2u, ins, 3u)) return BM_ERR_ARG;

    double tot = 0.0, aux = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_combust_cpu_spray_range(
        drop_in, gas_in, soot_in, drop_out, soot_out, params, 0u,
        params->n_drops, info ? &tot : NULL, info ? &aux : NULL,
        info ? &sc : NULL, info ? &ss : NULL, info ? &pk : NULL);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_drops;
        info->iters_used = params->n_steps;
        info->total_value = tot;
        info->aux_value = aux;
        info->output_rms = ssq_rms(sc, ss, nd);
        info->output_peak = pk;
    }
    return st;
}
