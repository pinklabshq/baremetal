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

#include <baremetal/ctrl.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON control theory engine. Emits zero SVE
// instructions outside streaming mode and makes zero Apple compute framework
// calls.

#define CTRL_HIDDEN __attribute__((visibility("hidden")))
#define CTRL_MAX_RAM_BYTES ((uint64_t)6ull << 30)
#define CTRL_ST_NONFINITE 1u
#define CTRL_ST_RANGE 2u
#define CTRL_ST_MEMORY 4u
#define CTRL_MPPI_CHUNK 64u

// ---------------------------------------------------------------------------
// Performance-Core Detection & Per-Thread TLS Scratch (pthread_key_t cleanup)
// ---------------------------------------------------------------------------

static pthread_once_t g_ctrl_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_ctrl_pcores = 1u;

static void detect_ctrl_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_CTRL_MAX_THREADS) cores = BM_CTRL_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_ctrl_pcores = cores;
}

CTRL_HIDDEN uint32_t bm_ctrl_pcores(void)
{
    pthread_once(&g_ctrl_pcores_once, detect_ctrl_pcores);
    return g_ctrl_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_ctrl_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

#define CTRL_TLS_SLOTS 16u

typedef struct ctrl_tls_slot {
    void *ptr;
    size_t cap;
    int in_use;
} ctrl_tls_slot;

typedef struct ctrl_tls_pool {
    ctrl_tls_slot slots[CTRL_TLS_SLOTS];
} ctrl_tls_pool;

static pthread_once_t g_ctrl_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_ctrl_tls_key;

static void ctrl_tls_destroy(void *p)
{
    ctrl_tls_pool *tp = (ctrl_tls_pool *)p;
    if (tp != NULL) {
        for (uint32_t i = 0u; i < CTRL_TLS_SLOTS; i++) free(tp->slots[i].ptr);
        free(tp);
    }
}

static void ctrl_tls_key_init(void)
{
    pthread_key_create(&g_ctrl_tls_key, ctrl_tls_destroy);
}

static void *ctrl_scratch_alloc(size_t bytes, int *slot_out)
{
    const size_t tls_cap = 32u * 1024u * 1024u;
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= tls_cap) {
        pthread_once(&g_ctrl_tls_once, ctrl_tls_key_init);
        ctrl_tls_pool *tp = (ctrl_tls_pool *)pthread_getspecific(g_ctrl_tls_key);
        if (tp == NULL) {
            tp = (ctrl_tls_pool *)calloc(1u, sizeof(ctrl_tls_pool));
            if (tp != NULL) pthread_setspecific(g_ctrl_tls_key, tp);
        }
        if (tp != NULL) {
            for (uint32_t i = 0u; i < CTRL_TLS_SLOTS; i++) {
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

static void ctrl_scratch_free(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < CTRL_TLS_SLOTS) {
        ctrl_tls_pool *tp = (ctrl_tls_pool *)pthread_getspecific(g_ctrl_tls_key);
        if (tp != NULL) {
            tp->slots[slot].in_use = 0;
            return;
        }
    }
    free(ptr);
}

// ---------------------------------------------------------------------------
// Pointer-Overlap & Overflow/FTZ-Safe Arithmetic Helpers
// ---------------------------------------------------------------------------

typedef struct ctrl_ptr_range {
    const void *ptr;
    size_t len;
} ctrl_ptr_range;

static inline int ptr_ranges_overlap(ctrl_ptr_range a, ctrl_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    uintptr_t a0 = (uintptr_t)a.ptr;
    uintptr_t b0 = (uintptr_t)b.ptr;
    if (a0 < b0) return (b0 - a0) < a.len;
    return (a0 - b0) < b.len;
}

static int check_cpu_overlaps(const ctrl_ptr_range *outs, size_t n_outs,
                              const ctrl_ptr_range *ins, size_t n_ins)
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
    if ((fl & CTRL_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((fl & CTRL_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((fl & CTRL_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline float hypot_safe_f(float a, float b)
{
    float aa = fabsf(a), bb = fabsf(b);
    float m = aa > bb ? aa : bb;
    if (m == 0.0f) return 0.0f;
    if (!isfinite(m)) return m;
    float ra = a / m, rb = b / m;
    return m * sqrtf(fmaf(ra, ra, rb * rb));
}

static inline float vec_max_abs(const float *x, size_t n, int *has_nonfinite)
{
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        float v = x[i];
        if (!isfinite(v)) {
            if (has_nonfinite != NULL) *has_nonfinite = 1;
            return NAN;
        }
        float av = fabsf(v);
        if (av > mx) mx = av;
    }
    return mx;
}

static inline float vec_frob_norm(const float *x, size_t n)
{
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        float av = fabsf(x[i]);
        if (!isfinite(av)) return NAN;
        if (av > mx) mx = av;
    }
    if (mx == 0.0f) return 0.0f;
    float ss = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        float r = x[i] / mx;
        ss = fmaf(r, r, ss);
    }
    return mx * sqrtf(ss);
}

typedef struct ctrl_ssq {
    double sc;
    double ss;
} ctrl_ssq;

static inline ctrl_ssq ssq_add_d(ctrl_ssq q, double x)
{
    double ax = fabs(x);
    if (ax == 0.0 || !isfinite(ax)) return q;
    if (q.sc == 0.0) {
        q.sc = ax;
        q.ss = 1.0;
        return q;
    }
    if (ax <= q.sc) {
        double r = ax / q.sc;
        q.ss += r * r;
    } else {
        double r = q.sc / ax;
        q.ss = q.ss * (r * r) + 1.0;
        q.sc = ax;
    }
    return q;
}

static inline ctrl_ssq ssq_merge_d(ctrl_ssq a, ctrl_ssq b)
{
    if (a.sc == 0.0) return b;
    if (b.sc == 0.0) return a;
    if (a.sc >= b.sc) {
        double r = b.sc / a.sc;
        a.ss += b.ss * (r * r);
        return a;
    }
    double r = a.sc / b.sc;
    b.ss += a.ss * (r * r);
    return b;
}

static inline double ssq_rms_d(ctrl_ssq q, size_t n)
{
    if (n == 0u || q.sc == 0.0) return 0.0;
    return q.sc * sqrt(q.ss / (double)n);
}

static inline int bytes_fit_u32(uint64_t count, uint64_t elem_bytes)
{
    if (elem_bytes == 0ull) return 1;
    return count <= ((uint64_t)UINT32_MAX / elem_bytes);
}

// ---------------------------------------------------------------------------
// Default Parameter Constructors & Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_ctrl_riccati_params bm_ctrl_riccati_params_default(uint32_t batch,
                                                      uint32_t n, uint32_t m,
                                                      bm_ctrl_time_kind kind)
{
    bm_ctrl_riccati_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n = n;
    p.m = m;
    p.kind = kind;
    p.max_iters = 32u;
    p.tol = 1.0e-6f;
    p.cayley_gamma = 0.0f;
    return p;
}

bm_ctrl_lyap_params bm_ctrl_lyap_params_default(uint32_t batch, uint32_t n,
                                                uint32_t m,
                                                bm_ctrl_lyap_kind kind)
{
    bm_ctrl_lyap_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n = n;
    p.m = m;
    p.kind = kind;
    p.max_iters = 32u;
    p.tol = 1.0e-6f;
    p.cayley_gamma = 0.0f;
    return p;
}

bm_ctrl_mpc_params bm_ctrl_mpc_params_default(uint32_t batch, uint32_t horizon,
                                              uint32_t n, uint32_t m)
{
    bm_ctrl_mpc_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.horizon = horizon;
    p.n = n;
    p.m = m;
    p.max_iters = 100u;
    p.rho = 0.0f;
    p.alpha = 1.6f;
    p.eps_abs = 1.0e-5f;
    p.eps_rel = 1.0e-5f;
    return p;
}

bm_ctrl_balred_params bm_ctrl_balred_params_default(uint32_t batch, uint32_t n,
                                                    uint32_t p_in,
                                                    uint32_t q_out, uint32_t r,
                                                    bm_ctrl_time_kind kind)
{
    bm_ctrl_balred_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n = n;
    p.p = p_in;
    p.q = q_out;
    p.r = r;
    p.kind = kind;
    p.max_iters = 32u;
    p.tol = 1.0e-6f;
    return p;
}

bm_ctrl_zonotope_params bm_ctrl_zonotope_params_default(uint32_t batch,
                                                        uint32_t horizon,
                                                        uint32_t n, uint32_t m,
                                                        uint32_t g0,
                                                        uint32_t max_gens)
{
    bm_ctrl_zonotope_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.horizon = horizon;
    p.n = n;
    p.m = m;
    p.g0 = g0;
    p.max_gens = max_gens;
    return p;
}

bm_ctrl_mppi_params bm_ctrl_mppi_params_default(uint32_t batch,
                                                uint32_t n_samples,
                                                uint32_t horizon, uint32_t n,
                                                uint32_t m)
{
    bm_ctrl_mppi_params p;
    memset(&p, 0, sizeof p);
    p.batch = batch;
    p.n_samples = n_samples;
    p.horizon = horizon;
    p.n = n;
    p.m = m;
    p.n_iters = 1u;
    p.lambda = 1.0f;
    p.noise_std = 0.0f;
    p.seed = 0x5170C7B100000001ull;
    return p;
}

bm_status bm_ctrl_riccati_params_check(const bm_ctrl_riccati_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->tol) || !isfinite(p->cayley_gamma)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u ||
        (p->kind != BM_CTRL_TIME_DISCRETE &&
         p->kind != BM_CTRL_TIME_CONTINUOUS)) {
        return BM_ERR_ARG;
    }
    if (p->batch == 0u || p->n == 0u || p->n > BM_CTRL_MAX_N || p->m == 0u ||
        p->m > BM_CTRL_MAX_M || p->max_iters > 128u ||
        p->threads > BM_CTRL_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->tol < 0.0f || p->tol >= 1.0f || p->cayley_gamma < 0.0f) {
        return BM_ERR_RANGE;
    }
    uint64_t nn = (uint64_t)p->batch * (uint64_t)p->n * (uint64_t)p->n;
    uint64_t nm = (uint64_t)p->batch * (uint64_t)p->n * (uint64_t)p->m;
    uint64_t mm = (uint64_t)p->batch * (uint64_t)p->m * (uint64_t)p->m;
    if (!bytes_fit_u32(nn, 4ull) || !bytes_fit_u32(nm, 4ull) ||
        !bytes_fit_u32(mm, 4ull)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_ctrl_lyap_params_check(const bm_ctrl_lyap_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->tol) || !isfinite(p->cayley_gamma)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u ||
        (p->kind != BM_CTRL_LYAP_DISCRETE &&
         p->kind != BM_CTRL_LYAP_CONTINUOUS &&
         p->kind != BM_CTRL_SYLVESTER)) {
        return BM_ERR_ARG;
    }
    if (p->batch == 0u || p->n == 0u || p->n > BM_CTRL_MAX_N || p->m == 0u ||
        p->m > BM_CTRL_MAX_N || p->max_iters > 128u ||
        p->threads > BM_CTRL_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->kind != BM_CTRL_SYLVESTER && p->m != p->n) return BM_ERR_RANGE;
    if (p->tol < 0.0f || p->tol >= 1.0f || p->cayley_gamma < 0.0f) {
        return BM_ERR_RANGE;
    }
    uint64_t d = p->n > p->m ? (uint64_t)p->n : (uint64_t)p->m;
    if (!bytes_fit_u32((uint64_t)p->batch * d * d, 4ull)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_ctrl_mpc_params_check(const bm_ctrl_mpc_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->rho) || !isfinite(p->alpha) || !isfinite(p->eps_abs) ||
        !isfinite(p->eps_rel)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->batch == 0u || p->horizon == 0u ||
        p->horizon > BM_CTRL_MAX_MPC_HORIZON || p->n == 0u ||
        p->n > BM_CTRL_MAX_N || p->m == 0u || p->m > BM_CTRL_MAX_M ||
        p->max_iters > 2000u || p->threads > BM_CTRL_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->rho < 0.0f || (p->alpha != 0.0f && (p->alpha < 1.0f || p->alpha > 1.9f)) ||
        p->eps_abs < 0.0f || p->eps_abs >= 1.0f || p->eps_rel < 0.0f ||
        p->eps_rel >= 1.0f) {
        return BM_ERR_RANGE;
    }
    uint64_t x_el = (uint64_t)p->batch * ((uint64_t)p->horizon + 1ull) *
                    (uint64_t)p->n;
    uint64_t u_el =
        (uint64_t)p->batch * (uint64_t)p->horizon * (uint64_t)p->m;
    uint64_t a_el = (uint64_t)p->batch * (uint64_t)p->n * (uint64_t)p->n;
    uint64_t nm_el = (uint64_t)p->batch * (uint64_t)p->n * (uint64_t)p->m;
    uint64_t mm_el = (uint64_t)p->batch * (uint64_t)p->m * (uint64_t)p->m;
    if (!bytes_fit_u32(x_el, 4ull) || !bytes_fit_u32(u_el, 4ull) ||
        !bytes_fit_u32(a_el, 4ull) || !bytes_fit_u32(nm_el, 4ull) ||
        !bytes_fit_u32(mm_el, 4ull)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_ctrl_balred_params_check(const bm_ctrl_balred_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->tol)) return BM_ERR_NONFINITE;
    if (p->flags != 0u ||
        (p->kind != BM_CTRL_TIME_DISCRETE &&
         p->kind != BM_CTRL_TIME_CONTINUOUS)) {
        return BM_ERR_ARG;
    }
    if (p->batch == 0u || p->n == 0u || p->n > BM_CTRL_MAX_N || p->p == 0u ||
        p->p > BM_CTRL_MAX_N || p->q == 0u || p->q > BM_CTRL_MAX_N ||
        p->r == 0u || p->r > p->n || p->max_iters > 128u ||
        p->threads > BM_CTRL_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->tol < 0.0f || p->tol >= 1.0f) return BM_ERR_RANGE;
    uint64_t mx = (uint64_t)p->n * (uint64_t)p->n;
    if ((uint64_t)p->n * p->p > mx) mx = (uint64_t)p->n * p->p;
    if ((uint64_t)p->q * p->n > mx) mx = (uint64_t)p->q * p->n;
    if (!bytes_fit_u32((uint64_t)p->batch * mx, 4ull)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_ctrl_zonotope_params_check(const bm_ctrl_zonotope_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->batch == 0u || p->horizon == 0u ||
        p->horizon > BM_CTRL_MAX_ZONO_HORIZON || p->n == 0u ||
        p->n > BM_CTRL_MAX_N || p->m > BM_CTRL_MAX_M || p->g0 == 0u ||
        p->g0 > BM_CTRL_MAX_ZONO_GENS || p->gu > BM_CTRL_MAX_ZONO_AUX_GENS ||
        p->gw > BM_CTRL_MAX_ZONO_AUX_GENS || p->max_gens < p->n ||
        p->max_gens > BM_CTRL_MAX_ZONO_GENS ||
        p->n_halfspaces > BM_CTRL_MAX_ZONO_HALFSPACES ||
        p->threads > BM_CTRL_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->m == 0u && p->gu != 0u) return BM_ERR_RANGE;
    uint64_t g_el = (uint64_t)p->batch * ((uint64_t)p->horizon + 1ull) *
                    (uint64_t)p->n * (uint64_t)p->max_gens;
    uint64_t m_el = (uint64_t)p->batch * ((uint64_t)p->horizon + 1ull) *
                    (uint64_t)(p->n_halfspaces > 0u ? p->n_halfspaces : 1u);
    uint64_t a_el = (uint64_t)p->batch * (uint64_t)p->n * (uint64_t)p->n;
    uint64_t b_el = (uint64_t)p->batch * (uint64_t)p->n * (uint64_t)p->m;
    uint64_t g0_el = (uint64_t)p->batch * (uint64_t)p->n * (uint64_t)p->g0;
    uint64_t gu_el = (uint64_t)p->batch * (uint64_t)p->m * (uint64_t)p->gu;
    uint64_t gw_el = (uint64_t)p->batch * (uint64_t)p->n * (uint64_t)p->gw;
    uint64_t h_el =
        (uint64_t)p->batch * (uint64_t)p->n_halfspaces * (uint64_t)p->n;
    if (!bytes_fit_u32(g_el, 4ull) || !bytes_fit_u32(m_el, 4ull) ||
        !bytes_fit_u32(a_el, 4ull) || !bytes_fit_u32(b_el, 4ull) ||
        !bytes_fit_u32(g0_el, 4ull) || !bytes_fit_u32(gu_el, 4ull) ||
        !bytes_fit_u32(gw_el, 4ull) || !bytes_fit_u32(h_el, 4ull)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_ctrl_mppi_params_check(const bm_ctrl_mppi_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (!isfinite(p->lambda) || !isfinite(p->noise_std)) {
        return BM_ERR_NONFINITE;
    }
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->batch == 0u || p->n_samples == 0u ||
        p->n_samples > BM_CTRL_MAX_MPPI_SAMPLES || p->horizon == 0u ||
        p->horizon > BM_CTRL_MAX_MPPI_HORIZON || p->n == 0u ||
        p->n > BM_CTRL_MAX_N || p->m == 0u || p->m > BM_CTRL_MAX_M ||
        p->n_obstacles > BM_CTRL_MAX_MPPI_OBSTACLES ||
        p->n_iters > BM_CTRL_MAX_MPPI_ITERS ||
        p->threads > BM_CTRL_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (p->lambda <= 0.0f || p->noise_std < 0.0f) return BM_ERR_RANGE;
    uint64_t x_el = (uint64_t)p->batch * ((uint64_t)p->horizon + 1ull) *
                    (uint64_t)p->n;
    uint64_t u_el =
        (uint64_t)p->batch * (uint64_t)p->horizon * (uint64_t)p->m;
    uint64_t a_el = (uint64_t)p->batch * (uint64_t)p->n * (uint64_t)p->n;
    uint64_t nm_el = (uint64_t)p->batch * (uint64_t)p->n * (uint64_t)p->m;
    uint64_t mm_el = (uint64_t)p->batch * (uint64_t)p->m * (uint64_t)p->m;
    uint64_t obs_el =
        (uint64_t)p->batch * (uint64_t)p->n_obstacles * 4ull;
    uint64_t bk = (uint64_t)p->batch * (uint64_t)p->n_samples;
    if (!bytes_fit_u32(x_el, 4ull) || !bytes_fit_u32(u_el, 4ull) ||
        !bytes_fit_u32(a_el, 4ull) || !bytes_fit_u32(nm_el, 4ull) ||
        !bytes_fit_u32(mm_el, 4ull) || !bytes_fit_u32(obs_el, 4ull) ||
        !bytes_fit_u32(bk, 4ull)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pure Normal-Mode ARM64 NEON Small-Matrix Linear Algebra (n, m <= 32)
// ---------------------------------------------------------------------------

// C (M x N) = A (M x K) * B (K x N) — 4x8 register-blocked pure NEON microkernel
static void neon_gemm_nn(uint32_t M, uint32_t N, uint32_t K, const float *A,
                         uint32_t lda, const float *B, uint32_t ldb, float *C,
                         uint32_t ldc)
{
    uint32_t i = 0u;
    for (; i + 4u <= M; i += 4u) {
        const float *a0 = A + (size_t)(i + 0u) * lda;
        const float *a1 = A + (size_t)(i + 1u) * lda;
        const float *a2 = A + (size_t)(i + 2u) * lda;
        const float *a3 = A + (size_t)(i + 3u) * lda;
        float *c0 = C + (size_t)(i + 0u) * ldc;
        float *c1 = C + (size_t)(i + 1u) * ldc;
        float *c2 = C + (size_t)(i + 2u) * ldc;
        float *c3 = C + (size_t)(i + 3u) * ldc;
        uint32_t j = 0u;
        for (; j + 8u <= N; j += 8u) {
            float32x4_t acc00 = vdupq_n_f32(0.0f), acc01 = vdupq_n_f32(0.0f);
            float32x4_t acc10 = vdupq_n_f32(0.0f), acc11 = vdupq_n_f32(0.0f);
            float32x4_t acc20 = vdupq_n_f32(0.0f), acc21 = vdupq_n_f32(0.0f);
            float32x4_t acc30 = vdupq_n_f32(0.0f), acc31 = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < K; k++) {
                const float *bk = B + (size_t)k * ldb + j;
                float32x4_t b0 = vld1q_f32(bk);
                float32x4_t b1 = vld1q_f32(bk + 4u);
                float32x4_t v0 = vdupq_n_f32(a0[k]);
                float32x4_t v1 = vdupq_n_f32(a1[k]);
                float32x4_t v2 = vdupq_n_f32(a2[k]);
                float32x4_t v3 = vdupq_n_f32(a3[k]);
                acc00 = vfmaq_f32(acc00, v0, b0);
                acc01 = vfmaq_f32(acc01, v0, b1);
                acc10 = vfmaq_f32(acc10, v1, b0);
                acc11 = vfmaq_f32(acc11, v1, b1);
                acc20 = vfmaq_f32(acc20, v2, b0);
                acc21 = vfmaq_f32(acc21, v2, b1);
                acc30 = vfmaq_f32(acc30, v3, b0);
                acc31 = vfmaq_f32(acc31, v3, b1);
            }
            vst1q_f32(c0 + j, acc00); vst1q_f32(c0 + j + 4u, acc01);
            vst1q_f32(c1 + j, acc10); vst1q_f32(c1 + j + 4u, acc11);
            vst1q_f32(c2 + j, acc20); vst1q_f32(c2 + j + 4u, acc21);
            vst1q_f32(c3 + j, acc30); vst1q_f32(c3 + j + 4u, acc31);
        }
        for (; j + 4u <= N; j += 4u) {
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < K; k++) {
                float32x4_t b0 = vld1q_f32(B + (size_t)k * ldb + j);
                acc0 = vfmaq_f32(acc0, vdupq_n_f32(a0[k]), b0);
                acc1 = vfmaq_f32(acc1, vdupq_n_f32(a1[k]), b0);
                acc2 = vfmaq_f32(acc2, vdupq_n_f32(a2[k]), b0);
                acc3 = vfmaq_f32(acc3, vdupq_n_f32(a3[k]), b0);
            }
            vst1q_f32(c0 + j, acc0); vst1q_f32(c1 + j, acc1);
            vst1q_f32(c2 + j, acc2); vst1q_f32(c3 + j, acc3);
        }
        for (; j < N; j++) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                float bkj = B[(size_t)k * ldb + j];
                s0 = fmaf(a0[k], bkj, s0);
                s1 = fmaf(a1[k], bkj, s1);
                s2 = fmaf(a2[k], bkj, s2);
                s3 = fmaf(a3[k], bkj, s3);
            }
            c0[j] = s0; c1[j] = s1; c2[j] = s2; c3[j] = s3;
        }
    }
    for (; i < M; i++) {
        float *ci = C + (size_t)i * ldc;
        const float *ai = A + (size_t)i * lda;
        uint32_t j = 0u;
        for (; j + 8u <= N; j += 8u) {
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < K; k++) {
                float32x4_t av = vdupq_n_f32(ai[k]);
                const float *bk = B + (size_t)k * ldb + j;
                acc0 = vfmaq_f32(acc0, av, vld1q_f32(bk));
                acc1 = vfmaq_f32(acc1, av, vld1q_f32(bk + 4u));
            }
            vst1q_f32(ci + j, acc0);
            vst1q_f32(ci + j + 4u, acc1);
        }
        for (; j + 4u <= N; j += 4u) {
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (uint32_t k = 0u; k < K; k++) {
                acc = vfmaq_f32(acc, vdupq_n_f32(ai[k]),
                                vld1q_f32(B + (size_t)k * ldb + j));
            }
            vst1q_f32(ci + j, acc);
        }
        for (; j < N; j++) {
            float s = 0.0f;
            for (uint32_t k = 0u; k < K; k++) {
                s = fmaf(ai[k], B[(size_t)k * ldb + j], s);
            }
            ci[j] = s;
        }
    }
}

// C (M x N) = A (M x K) * B^T (N x K)
static void neon_gemm_nt(uint32_t M, uint32_t N, uint32_t K, const float *A,
                         uint32_t lda, const float *B, uint32_t ldb, float *C,
                         uint32_t ldc)
{
    if ((size_t)N * K <= 1024u) {
        float Bt[1024];
        for (uint32_t j = 0u; j < N; j++) {
            const float *bj = B + (size_t)j * ldb;
            for (uint32_t k = 0u; k < K; k++) Bt[(size_t)k * N + j] = bj[k];
        }
        neon_gemm_nn(M, N, K, A, lda, Bt, N, C, ldc);
        return;
    }
    for (uint32_t i = 0u; i < M; i++) {
        const float *ai = A + (size_t)i * lda;
        float *ci = C + (size_t)i * ldc;
        for (uint32_t j = 0u; j < N; j++) {
            const float *bj = B + (size_t)j * ldb;
            float32x4_t acc = vdupq_n_f32(0.0f);
            uint32_t k = 0u;
            for (; k + 4u <= K; k += 4u) {
                acc = vfmaq_f32(acc, vld1q_f32(ai + k), vld1q_f32(bj + k));
            }
            float s = vaddvq_f32(acc);
            for (; k < K; k++) s = fmaf(ai[k], bj[k], s);
            ci[j] = s;
        }
    }
}

// C (M x N) = A^T (K x M) * B (K x N)
static void neon_gemm_tn(uint32_t M, uint32_t N, uint32_t K, const float *A,
                         uint32_t lda, const float *B, uint32_t ldb, float *C,
                         uint32_t ldc)
{
    if ((size_t)M * K <= 1024u) {
        float At[1024];
        for (uint32_t k = 0u; k < K; k++) {
            const float *ak = A + (size_t)k * lda;
            for (uint32_t i = 0u; i < M; i++) At[(size_t)i * K + k] = ak[i];
        }
        neon_gemm_nn(M, N, K, At, K, B, ldb, C, ldc);
        return;
    }
    for (uint32_t i = 0u; i < M; i++) {
        float *ci = C + (size_t)i * ldc;
        for (uint32_t j = 0u; j < N; j++) ci[j] = 0.0f;
    }
    for (uint32_t k = 0u; k < K; k++) {
        const float *ak = A + (size_t)k * lda;
        const float *bk = B + (size_t)k * ldb;
        for (uint32_t i = 0u; i < M; i++) {
            float *ci = C + (size_t)i * ldc;
            float32x4_t av = vdupq_n_f32(ak[i]);
            uint32_t j = 0u;
            for (; j + 4u <= N; j += 4u) {
                float32x4_t cv = vld1q_f32(ci + j);
                cv = vfmaq_f32(cv, av, vld1q_f32(bk + j));
                vst1q_f32(ci + j, cv);
            }
            for (; j < N; j++) ci[j] = fmaf(ak[i], bk[j], ci[j]);
        }
    }
}

static void mat_symmetrize(float *A, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i + 1u; j < n; j++) {
            float v = 0.5f * A[(size_t)i * n + j] +
                      0.5f * A[(size_t)j * n + i];
            A[(size_t)i * n + j] = v;
            A[(size_t)j * n + i] = v;
        }
    }
}

// Lower-triangular Cholesky A = L * L^T (n <= 32). Returns 1 on SPD success.
static int chol_factor_f32(const float *A, float *L, uint32_t n)
{
    float mx = 0.0f;
    for (uint32_t i = 0u; i < n * n; i++) {
        float av = fabsf(A[i]);
        if (!isfinite(av)) return 0;
        if (av > mx) mx = av;
    }
    if (mx == 0.0f) return 0;
    float s = sqrtf(mx);
    memset(L, 0, (size_t)n * n * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            float sum = A[(size_t)i * n + j] / mx;
            for (uint32_t k = 0u; k < j; k++) {
                sum = fmaf(-L[(size_t)i * n + k], L[(size_t)j * n + k], sum);
            }
            if (i == j) {
                if (!(sum > 0.0f) || !isfinite(sum)) return 0;
                L[(size_t)i * n + j] = sqrtf(sum);
            } else {
                L[(size_t)i * n + j] = sum / L[(size_t)j * n + j];
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            L[(size_t)i * n + j] *= s;
            if (!isfinite(L[(size_t)i * n + j])) return 0;
        }
    }
    return 1;
}

// Solve L * y = b (lower triangular n x n)
static void trsv_lower_f32(const float *L, const float *b, float *y, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        float s = b[i];
        for (uint32_t k = 0u; k < i; k++) s = fmaf(-L[(size_t)i * n + k], y[k], s);
        y[i] = s / L[(size_t)i * n + i];
    }
}

// Solve L^T * x = y (transpose of lower triangular n x n)
static void trsv_lower_t_f32(const float *L, const float *y, float *x, uint32_t n)
{
    for (int i = (int)n - 1; i >= 0; i--) {
        float s = y[i];
        for (uint32_t k = (uint32_t)i + 1u; k < n; k++) {
            s = fmaf(-L[(size_t)k * n + (uint32_t)i], x[k], s);
        }
        x[i] = s / L[(size_t)i * n + (uint32_t)i];
    }
}

// Solve L * X = B for X (n x nrhs), row-major
static void trsm_lower_f32(const float *L, const float *B, float *X, uint32_t n,
                           uint32_t nrhs)
{
    for (uint32_t i = 0u; i < n; i++) {
        float *xi = X + (size_t)i * nrhs;
        memcpy(xi, B + (size_t)i * nrhs, (size_t)nrhs * sizeof(float));
        for (uint32_t k = 0u; k < i; k++) {
            float lk = L[(size_t)i * n + k];
            const float *xk = X + (size_t)k * nrhs;
            float32x4_t lv = vdupq_n_f32(-lk);
            uint32_t c = 0u;
            for (; c + 8u <= nrhs; c += 8u) {
                vst1q_f32(xi + c, vfmaq_f32(vld1q_f32(xi + c), lv, vld1q_f32(xk + c)));
                vst1q_f32(xi + c + 4u, vfmaq_f32(vld1q_f32(xi + c + 4u), lv, vld1q_f32(xk + c + 4u)));
            }
            for (; c + 4u <= nrhs; c += 4u) {
                vst1q_f32(xi + c, vfmaq_f32(vld1q_f32(xi + c), lv, vld1q_f32(xk + c)));
            }
            for (; c < nrhs; c++) xi[c] = fmaf(-lk, xk[c], xi[c]);
        }
        float diag = L[(size_t)i * n + i];
        float32x4_t dv = vdupq_n_f32(diag);
        uint32_t c = 0u;
        for (; c + 4u <= nrhs; c += 4u) {
            vst1q_f32(xi + c, vdivq_f32(vld1q_f32(xi + c), dv));
        }
        for (; c < nrhs; c++) xi[c] /= diag;
    }
}

// Solve L^T * X = B for X (n x nrhs), row-major
static void trsm_lower_t_f32(const float *L, const float *B, float *X,
                             uint32_t n, uint32_t nrhs)
{
    for (int i = (int)n - 1; i >= 0; i--) {
        float *xi = X + (size_t)(uint32_t)i * nrhs;
        memcpy(xi, B + (size_t)(uint32_t)i * nrhs, (size_t)nrhs * sizeof(float));
        for (uint32_t k = (uint32_t)i + 1u; k < n; k++) {
            float lk = L[(size_t)k * n + (uint32_t)i];
            const float *xk = X + (size_t)k * nrhs;
            float32x4_t lv = vdupq_n_f32(-lk);
            uint32_t c = 0u;
            for (; c + 8u <= nrhs; c += 8u) {
                vst1q_f32(xi + c, vfmaq_f32(vld1q_f32(xi + c), lv, vld1q_f32(xk + c)));
                vst1q_f32(xi + c + 4u, vfmaq_f32(vld1q_f32(xi + c + 4u), lv, vld1q_f32(xk + c + 4u)));
            }
            for (; c + 4u <= nrhs; c += 4u) {
                vst1q_f32(xi + c, vfmaq_f32(vld1q_f32(xi + c), lv, vld1q_f32(xk + c)));
            }
            for (; c < nrhs; c++) xi[c] = fmaf(-lk, xk[c], xi[c]);
        }
        float diag = L[(size_t)(uint32_t)i * n + (uint32_t)i];
        float32x4_t dv = vdupq_n_f32(diag);
        uint32_t c = 0u;
        for (; c + 4u <= nrhs; c += 4u) {
            vst1q_f32(xi + c, vdivq_f32(vld1q_f32(xi + c), dv));
        }
        for (; c < nrhs; c++) xi[c] /= diag;
    }
}

// Validate symmetry and PSD (or SPD) of symmetric matrix M (n x n).
// Returns 0 = OK, CTRL_ST_NONFINITE, or CTRL_ST_RANGE.
static uint32_t validate_sym_mat(const float *M, uint32_t n, int require_spd,
                                 float *sym_out, float *L_out)
{
    int nf = 0;
    float mx = vec_max_abs(M, (size_t)n * n, &nf);
    if (nf) return CTRL_ST_NONFINITE;
    if (mx == 0.0f) {
        if (require_spd) return CTRL_ST_RANGE;
        if (sym_out != NULL) memset(sym_out, 0, (size_t)n * n * sizeof(float));
        return 0u;
    }
    float tmp[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float *S = sym_out != NULL ? sym_out : tmp;
    float asym = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        S[(size_t)i * n + i] = M[(size_t)i * n + i];
        for (uint32_t j = i + 1u; j < n; j++) {
            float a = M[(size_t)i * n + j], b = M[(size_t)j * n + i];
            float d = fabsf(0.5f * a - 0.5f * b);
            if (d > asym) asym = d;
            float avg = 0.5f * a + 0.5f * b;
            S[(size_t)i * n + j] = avg;
            S[(size_t)j * n + i] = avg;
        }
    }
    if (asym > 0.5e-3f * mx) return CTRL_ST_RANGE;
    float Lbuf[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float *L = L_out != NULL ? L_out : Lbuf;
    if (require_spd) {
        if (!chol_factor_f32(S, L, n)) return CTRL_ST_RANGE;
        return 0u;
    }
    // PSD check via tiny-shifted Cholesky (1e-5 * mx * I)
    float Sh[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    memcpy(Sh, S, (size_t)n * n * sizeof(float));
    float eps = 1.0e-5f * mx;
    for (uint32_t i = 0u; i < n; i++) Sh[(size_t)i * n + i] += eps;
    if (!chol_factor_f32(Sh, L, n)) return CTRL_ST_RANGE;
    return 0u;
}

// LU factorization with partial pivoting: P * A = L * U (in-place in LU).
// Returns 1 if nonsingular and finite, 0 otherwise.
static int lu_factor_f32(float *LU, uint32_t *piv, uint32_t n)
{
    float mx = 0.0f;
    for (uint32_t i = 0u; i < n * n; i++) {
        float av = fabsf(LU[i]);
        if (!isfinite(av)) return 0;
        if (av > mx) mx = av;
    }
    if (mx == 0.0f) return 0;
    float min_piv = 1.0e-12f * mx;
    for (uint32_t i = 0u; i < n; i++) piv[i] = i;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t p = k;
        float best = fabsf(LU[(size_t)k * n + k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            float v = fabsf(LU[(size_t)i * n + k]);
            if (v > best) {
                best = v;
                p = i;
            }
        }
        if (!(best > min_piv) || !isfinite(best)) return 0;
        if (p != k) {
            uint32_t tp = piv[k];
            piv[k] = piv[p];
            piv[p] = tp;
            for (uint32_t j = 0u; j < n; j++) {
                float tv = LU[(size_t)k * n + j];
                LU[(size_t)k * n + j] = LU[(size_t)p * n + j];
                LU[(size_t)p * n + j] = tv;
            }
        }
        float diag = LU[(size_t)k * n + k];
        for (uint32_t i = k + 1u; i < n; i++) {
            float mult = LU[(size_t)i * n + k] / diag;
            LU[(size_t)i * n + k] = mult;
            float *ri = LU + (size_t)i * n;
            const float *rk = LU + (size_t)k * n;
            uint32_t j = k + 1u;
            float32x4_t mv = vdupq_n_f32(-mult);
            for (; j + 4u <= n; j += 4u) {
                vst1q_f32(ri + j, vfmaq_f32(vld1q_f32(ri + j), mv,
                                            vld1q_f32(rk + j)));
            }
            for (; j < n; j++) ri[j] = fmaf(-mult, rk[j], ri[j]);
        }
    }
    return 1;
}

// Solve A * X = B using LU factorization (P * A = L * U), X (n x nrhs)
static int lu_solve_mat_f32(const float *LU, const uint32_t *piv,
                            const float *B, float *X, uint32_t n, uint32_t nrhs)
{
    for (uint32_t i = 0u; i < n; i++) {
        const float *br = B + (size_t)piv[i] * nrhs;
        float *xr = X + (size_t)i * nrhs;
        memcpy(xr, br, (size_t)nrhs * sizeof(float));
    }
    for (uint32_t i = 1u; i < n; i++) {
        float *xi = X + (size_t)i * nrhs;
        for (uint32_t k = 0u; k < i; k++) {
            float lk = LU[(size_t)i * n + k];
            const float *xk = X + (size_t)k * nrhs;
            uint32_t c = 0u;
            float32x4_t lv = vdupq_n_f32(-lk);
            for (; c + 8u <= nrhs; c += 8u) {
                vst1q_f32(xi + c, vfmaq_f32(vld1q_f32(xi + c), lv,
                                            vld1q_f32(xk + c)));
                vst1q_f32(xi + c + 4u, vfmaq_f32(vld1q_f32(xi + c + 4u), lv,
                                                 vld1q_f32(xk + c + 4u)));
            }
            for (; c + 4u <= nrhs; c += 4u) {
                vst1q_f32(xi + c, vfmaq_f32(vld1q_f32(xi + c), lv,
                                            vld1q_f32(xk + c)));
            }
            for (; c < nrhs; c++) xi[c] = fmaf(-lk, xk[c], xi[c]);
        }
    }
    for (int i = (int)n - 1; i >= 0; i--) {
        float *xi = X + (size_t)(uint32_t)i * nrhs;
        float diag = LU[(size_t)(uint32_t)i * n + (uint32_t)i];
        for (uint32_t k = (uint32_t)i + 1u; k < n; k++) {
            float uk = LU[(size_t)(uint32_t)i * n + k];
            const float *xk = X + (size_t)k * nrhs;
            uint32_t c = 0u;
            float32x4_t uv = vdupq_n_f32(-uk);
            for (; c + 8u <= nrhs; c += 8u) {
                vst1q_f32(xi + c, vfmaq_f32(vld1q_f32(xi + c), uv,
                                            vld1q_f32(xk + c)));
                vst1q_f32(xi + c + 4u, vfmaq_f32(vld1q_f32(xi + c + 4u), uv,
                                                 vld1q_f32(xk + c + 4u)));
            }
            for (; c + 4u <= nrhs; c += 4u) {
                vst1q_f32(xi + c, vfmaq_f32(vld1q_f32(xi + c), uv,
                                            vld1q_f32(xk + c)));
            }
            for (; c < nrhs; c++) xi[c] = fmaf(-uk, xk[c], xi[c]);
        }
        float32x4_t dv = vdupq_n_f32(diag);
        uint32_t c = 0u;
        for (; c + 4u <= nrhs; c += 4u) {
            float32x4_t qv = vdivq_f32(vld1q_f32(xi + c), dv);
            vst1q_f32(xi + c, qv);
        }
        for (; c < nrhs; c++) xi[c] /= diag;
        for (uint32_t j = 0u; j < nrhs; j++) {
            if (!isfinite(xi[j])) return 0;
        }
    }
    return 1;
}

// Solve A^T * X = B using LU of A (U^T * L^T * P * X = B), X (n x nrhs)
static int lu_solve_t_mat_f32(const float *LU, const uint32_t *piv,
                              const float *B, float *X, uint32_t n,
                              uint32_t nrhs)
{
    float Y[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    memcpy(Y, B, (size_t)n * nrhs * sizeof(float));
    // U^T * Z = B
    for (uint32_t i = 0u; i < n; i++) {
        float *yi = Y + (size_t)i * nrhs;
        for (uint32_t k = 0u; k < i; k++) {
            float uk = LU[(size_t)k * n + i];
            const float *yk = Y + (size_t)k * nrhs;
            for (uint32_t c = 0u; c < nrhs; c++) {
                yi[c] = fmaf(-uk, yk[c], yi[c]);
            }
        }
        float diag = LU[(size_t)i * n + i];
        for (uint32_t c = 0u; c < nrhs; c++) {
            yi[c] /= diag;
            if (!isfinite(yi[c])) return 0;
        }
    }
    // L^T * W = Z
    for (int i = (int)n - 1; i >= 0; i--) {
        float *yi = Y + (size_t)i * nrhs;
        for (uint32_t k = (uint32_t)i + 1u; k < n; k++) {
            float lk = LU[(size_t)k * n + (uint32_t)i];
            const float *yk = Y + (size_t)k * nrhs;
            for (uint32_t c = 0u; c < nrhs; c++) {
                yi[c] = fmaf(-lk, yk[c], yi[c]);
            }
        }
    }
    // X[piv[i], :] = W[i, :]
    for (uint32_t i = 0u; i < n; i++) {
        memcpy(X + (size_t)piv[i] * nrhs, Y + (size_t)i * nrhs,
               (size_t)nrhs * sizeof(float));
    }
    return 1;
}

// Symmetric Jacobi eigendecomposition A = V * diag(w) * V^T (n <= 32).
// Used for PSD Gramian square-root fallback when Cholesky hits zero modes.
static int jacobi_sym_eig_f32(const float *A_in, float *V, float *w, uint32_t n)
{
    float A[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float mx = 0.0f;
    for (uint32_t i = 0u; i < n * n; i++) {
        float av = fabsf(A_in[i]);
        if (!isfinite(av)) return 0;
        if (av > mx) mx = av;
    }
    memset(V, 0, (size_t)n * n * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) V[(size_t)i * n + i] = 1.0f;
    if (mx == 0.0f) {
        memset(w, 0, (size_t)n * sizeof(float));
        return 1;
    }
    for (uint32_t i = 0u; i < n * n; i++) A[i] = A_in[i] / mx;
    mat_symmetrize(A, n);

    for (uint32_t sweep = 0u; sweep < 24u; sweep++) {
        float off = 0.0f;
        for (uint32_t p = 0u; p < n; p++) {
            for (uint32_t q = p + 1u; q < n; q++) {
                float apq = fabsf(A[(size_t)p * n + q]);
                if (apq > off) off = apq;
            }
        }
        if (off <= 1.0e-7f) break;
        for (uint32_t p = 0u; p < n; p++) {
            for (uint32_t q = p + 1u; q < n; q++) {
                float apq = A[(size_t)p * n + q];
                if (fabsf(apq) <= 1.0e-8f) continue;
                float app = A[(size_t)p * n + p];
                float aqq = A[(size_t)q * n + q];
                float tau = (aqq - app) / (2.0f * apq);
                float t = (tau >= 0.0f)
                              ? (1.0f / (tau + hypot_safe_f(1.0f, tau)))
                              : (-1.0f / (-tau + hypot_safe_f(1.0f, tau)));
                float c = 1.0f / sqrtf(fmaf(t, t, 1.0f));
                float s = t * c;
                A[(size_t)p * n + p] = app - t * apq;
                A[(size_t)q * n + q] = aqq + t * apq;
                A[(size_t)p * n + q] = 0.0f;
                A[(size_t)q * n + p] = 0.0f;
                for (uint32_t k = 0u; k < n; k++) {
                    if (k == p || k == q) continue;
                    float akp = A[(size_t)k * n + p];
                    float akq = A[(size_t)k * n + q];
                    float np = fmaf(c, akp, -s * akq);
                    float nq = fmaf(s, akp, c * akq);
                    A[(size_t)k * n + p] = np;
                    A[(size_t)p * n + k] = np;
                    A[(size_t)k * n + q] = nq;
                    A[(size_t)q * n + k] = nq;
                }
                for (uint32_t k = 0u; k < n; k++) {
                    float vkp = V[(size_t)k * n + p];
                    float vkq = V[(size_t)k * n + q];
                    V[(size_t)k * n + p] = fmaf(c, vkp, -s * vkq);
                    V[(size_t)k * n + q] = fmaf(s, vkp, c * vkq);
                }
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        w[i] = A[(size_t)i * n + i] * mx;
        if (!isfinite(w[i])) return 0;
    }
    return 1;
}

// Compute square-root factor L (n x n) such that W = L * L^T for symmetric PSD W.
static int psd_sqrt_factor_f32(const float *W, float *L, uint32_t n)
{
    if (chol_factor_f32(W, L, n)) return 1;
    float V[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float w[BM_CTRL_MAX_N];
    if (!jacobi_sym_eig_f32(W, V, w, n)) return 0;
    float wmax = 0.0f;
    for (uint32_t i = 0u; i < n; i++) {
        if (w[i] > wmax) wmax = w[i];
    }
    float neg_tol = -1.0e-3f * (wmax > 0.0f ? wmax : 1.0f);
    for (uint32_t j = 0u; j < n; j++) {
        if (w[j] < neg_tol) return 0;
        float sj = w[j] > 0.0f ? sqrtf(w[j]) : 0.0f;
        for (uint32_t i = 0u; i < n; i++) {
            L[(size_t)i * n + j] = V[(size_t)i * n + j] * sj;
        }
    }
    return 1;
}

// Householder reduction to upper Hessenberg + Francis implicit double-shift QR
// Real Schur decomposition: A = U * H * U^T (n <= 32).
// H is quasi-upper-triangular (1x1 and 2x2 diagonal blocks); U is orthogonal.
static int real_schur_f32(const float *A_in, float *H, float *U, uint32_t n)
{
    float mx = 0.0f;
    for (uint32_t i = 0u; i < n * n; i++) {
        float av = fabsf(A_in[i]);
        if (!isfinite(av)) return 0;
        if (av > mx) mx = av;
    }
    memset(U, 0, (size_t)n * n * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) U[(size_t)i * n + i] = 1.0f;
    if (mx == 0.0f) {
        memset(H, 0, (size_t)n * n * sizeof(float));
        return 1;
    }
    for (uint32_t i = 0u; i < n * n; i++) H[i] = A_in[i] / mx;

    // 1. Householder Hessenberg reduction: U^T * A * U = H
    for (uint32_t k = 0u; k + 2u < n; k++) {
        float col_mx = 0.0f;
        for (uint32_t i = k + 1u; i < n; i++) {
            float av = fabsf(H[(size_t)i * n + k]);
            if (av > col_mx) col_mx = av;
        }
        if (col_mx == 0.0f) continue;
        float v[BM_CTRL_MAX_N];
        float ss = 0.0f;
        for (uint32_t i = k + 1u; i < n; i++) {
            v[i] = H[(size_t)i * n + k] / col_mx;
            ss = fmaf(v[i], v[i], ss);
        }
        float nrm = sqrtf(ss);
        float sgn = v[k + 1u] >= 0.0f ? 1.0f : -1.0f;
        float v0 = v[k + 1u] + sgn * nrm;
        if (v0 == 0.0f) continue;
        v[k + 1u] = 1.0f;
        float v2 = 1.0f;
        for (uint32_t i = k + 2u; i < n; i++) {
            v[i] /= v0;
            v2 = fmaf(v[i], v[i], v2);
        }
        float beta = 2.0f / v2;
        // Left: H[k+1:n, k:n] -= beta * v * (v^T * H[k+1:n, k:n])
        for (uint32_t j = k; j < n; j++) {
            float dot = 0.0f;
            for (uint32_t i = k + 1u; i < n; i++) {
                dot = fmaf(v[i], H[(size_t)i * n + j], dot);
            }
            float s = beta * dot;
            for (uint32_t i = k + 1u; i < n; i++) {
                H[(size_t)i * n + j] = fmaf(-s, v[i], H[(size_t)i * n + j]);
            }
        }
        for (uint32_t i = k + 2u; i < n; i++) H[(size_t)i * n + k] = 0.0f;
        // Right: H[0:n, k+1:n] -= beta * (H[0:n, k+1:n] * v) * v^T
        for (uint32_t i = 0u; i < n; i++) {
            float dot = 0.0f;
            for (uint32_t j = k + 1u; j < n; j++) {
                dot = fmaf(H[(size_t)i * n + j], v[j], dot);
            }
            float s = beta * dot;
            for (uint32_t j = k + 1u; j < n; j++) {
                H[(size_t)i * n + j] = fmaf(-s, v[j], H[(size_t)i * n + j]);
            }
        }
        // Accumulate U[0:n, k+1:n] -= beta * (U[0:n, k+1:n] * v) * v^T
        for (uint32_t i = 0u; i < n; i++) {
            float dot = 0.0f;
            for (uint32_t j = k + 1u; j < n; j++) {
                dot = fmaf(U[(size_t)i * n + j], v[j], dot);
            }
            float s = beta * dot;
            for (uint32_t j = k + 1u; j < n; j++) {
                U[(size_t)i * n + j] = fmaf(-s, v[j], U[(size_t)i * n + j]);
            }
        }
    }

    // 2. Francis implicit double-shift QR with Wilkinson shifts
    const float eps = 1.1920929e-7f;
    int hi = (int)n - 1;
    uint32_t total_it = 0u;
    uint32_t block_it = 0u;
    const uint32_t max_total = 60u * n + 64u;
    while (hi > 0 && total_it < max_total) {
        // Deflate tiny subdiagonals
        int lo = hi;
        while (lo > 0) {
            float s = fabsf(H[(size_t)(lo - 1) * n + (size_t)(lo - 1)]) +
                      fabsf(H[(size_t)lo * n + (size_t)lo]);
            if (s == 0.0f) s = 1.0f;
            if (fabsf(H[(size_t)lo * n + (size_t)(lo - 1)]) <= eps * s) {
                H[(size_t)lo * n + (size_t)(lo - 1)] = 0.0f;
                break;
            }
            lo--;
        }
        if (lo == hi) {
            hi--;
            block_it = 0u;
            continue;
        }
        if (lo == hi - 1) {
            // 2x2 block: standardize if real eigenvalues (reduce to upper tri)
            float a = H[(size_t)lo * n + (size_t)lo];
            float b = H[(size_t)lo * n + (size_t)hi];
            float c = H[(size_t)hi * n + (size_t)lo];
            float d = H[(size_t)hi * n + (size_t)hi];
            float p = 0.5f * (a - d);
            float disc = fmaf(p, p, b * c);
            if (disc >= 0.0f && c != 0.0f) {
                float z = p + (p >= 0.0f ? sqrtf(disc) : -sqrtf(disc));
                float r = hypot_safe_f(z, c);
                if (r > 0.0f) {
                    float cs = z / r, sn = c / r;
                    for (uint32_t j = (uint32_t)lo; j < n; j++) {
                        float t0 = H[(size_t)lo * n + j];
                        float t1 = H[(size_t)hi * n + j];
                        H[(size_t)lo * n + j] = fmaf(cs, t0, sn * t1);
                        H[(size_t)hi * n + j] = fmaf(-sn, t0, cs * t1);
                    }
                    for (uint32_t i = 0u; i <= (uint32_t)hi; i++) {
                        float t0 = H[(size_t)i * n + (size_t)lo];
                        float t1 = H[(size_t)i * n + (size_t)hi];
                        H[(size_t)i * n + (size_t)lo] = fmaf(cs, t0, sn * t1);
                        H[(size_t)i * n + (size_t)hi] = fmaf(-sn, t0, cs * t1);
                    }
                    for (uint32_t i = 0u; i < n; i++) {
                        float t0 = U[(size_t)i * n + (size_t)lo];
                        float t1 = U[(size_t)i * n + (size_t)hi];
                        U[(size_t)i * n + (size_t)lo] = fmaf(cs, t0, sn * t1);
                        U[(size_t)i * n + (size_t)hi] = fmaf(-sn, t0, cs * t1);
                    }
                    H[(size_t)hi * n + (size_t)lo] = 0.0f;
                }
            }
            hi -= 2;
            block_it = 0u;
            continue;
        }

        block_it++;
        total_it++;
        float s_tr, t_det;
        if (block_it == 10u || block_it == 20u || (block_it % 15u) == 0u) {
            // Exceptional shift to break periodic/symmetric cycles
            float sc = fabsf(H[(size_t)hi * n + (size_t)(hi - 1)]) +
                       fabsf(H[(size_t)(hi - 1) * n + (size_t)(hi - 2)]);
            s_tr = 1.5f * sc;
            t_det = 0.75f * sc * sc;
        } else {
            float h11 = H[(size_t)(hi - 1) * n + (size_t)(hi - 1)];
            float h12 = H[(size_t)(hi - 1) * n + (size_t)hi];
            float h21 = H[(size_t)hi * n + (size_t)(hi - 1)];
            float h22 = H[(size_t)hi * n + (size_t)hi];
            s_tr = h11 + h22;
            t_det = fmaf(h11, h22, -h12 * h21);
        }

        // First column of M = H^2 - s_tr * H + t_det * I at index lo
        float h00 = H[(size_t)lo * n + (size_t)lo];
        float h01 = H[(size_t)lo * n + (size_t)(lo + 1)];
        float h10 = H[(size_t)(lo + 1) * n + (size_t)lo];
        float h11 = H[(size_t)(lo + 1) * n + (size_t)(lo + 1)];
        float h21 = H[(size_t)(lo + 2) * n + (size_t)(lo + 1)];
        float x = fmaf(h00, h00 - s_tr, fmaf(h01, h10, t_det));
        float y = h10 * (h00 + h11 - s_tr);
        float z = h10 * h21;

        for (int k = lo; k <= hi - 1; k++) {
            int nr = (k < hi - 1) ? 3 : 2;
            float sc = fabsf(x) + fabsf(y) + (nr == 3 ? fabsf(z) : 0.0f);
            if (sc == 0.0f) {
                if (k + 1 <= hi - 1) {
                    x = H[(size_t)(k + 1) * n + (size_t)k];
                    y = H[(size_t)(k + 2) * n + (size_t)k];
                    z = (k + 3 <= hi) ? H[(size_t)(k + 3) * n + (size_t)k] : 0.0f;
                }
                continue;
            }
            float xs = x / sc, ys = y / sc, zs = nr == 3 ? (z / sc) : 0.0f;
            float nrm = sqrtf(fmaf(xs, xs, fmaf(ys, ys, zs * zs)));
            if (xs < 0.0f) nrm = -nrm;
            float v0 = xs + nrm;
            if (v0 == 0.0f) continue;
            float v1 = ys / v0;
            float v2 = nr == 3 ? (zs / v0) : 0.0f;
            float beta = 2.0f / fmaf(v1, v1, fmaf(v2, v2, 1.0f));
            int c0 = k > lo ? k - 1 : lo;
            // Left apply to rows k..k+nr-1, cols c0..n-1
            for (uint32_t j = (uint32_t)c0; j < n; j++) {
                float dot = H[(size_t)k * n + j] +
                            v1 * H[(size_t)(k + 1) * n + j] +
                            (nr == 3 ? v2 * H[(size_t)(k + 2) * n + j] : 0.0f);
                float d = beta * dot;
                H[(size_t)k * n + j] -= d;
                H[(size_t)(k + 1) * n + j] = fmaf(-d, v1, H[(size_t)(k + 1) * n + j]);
                if (nr == 3) {
                    H[(size_t)(k + 2) * n + j] =
                        fmaf(-d, v2, H[(size_t)(k + 2) * n + j]);
                }
            }
            if (k > lo) {
                H[(size_t)(k + 1) * n + (size_t)(k - 1)] = 0.0f;
                if (nr == 3) H[(size_t)(k + 2) * n + (size_t)(k - 1)] = 0.0f;
            }
            // Right apply to cols k..k+nr-1, rows 0..min(k+3, hi)
            int r1 = k + 3 < hi ? k + 3 : hi;
            for (int i = 0; i <= r1; i++) {
                float dot = H[(size_t)i * n + (size_t)k] +
                            v1 * H[(size_t)i * n + (size_t)(k + 1)] +
                            (nr == 3 ? v2 * H[(size_t)i * n + (size_t)(k + 2)] : 0.0f);
                float d = beta * dot;
                H[(size_t)i * n + (size_t)k] -= d;
                H[(size_t)i * n + (size_t)(k + 1)] =
                    fmaf(-d, v1, H[(size_t)i * n + (size_t)(k + 1)]);
                if (nr == 3) {
                    H[(size_t)i * n + (size_t)(k + 2)] =
                        fmaf(-d, v2, H[(size_t)i * n + (size_t)(k + 2)]);
                }
            }
            // Accumulate U
            for (uint32_t i = 0u; i < n; i++) {
                float dot = U[(size_t)i * n + (size_t)k] +
                            v1 * U[(size_t)i * n + (size_t)(k + 1)] +
                            (nr == 3 ? v2 * U[(size_t)i * n + (size_t)(k + 2)] : 0.0f);
                float d = beta * dot;
                U[(size_t)i * n + (size_t)k] -= d;
                U[(size_t)i * n + (size_t)(k + 1)] =
                    fmaf(-d, v1, U[(size_t)i * n + (size_t)(k + 1)]);
                if (nr == 3) {
                    U[(size_t)i * n + (size_t)(k + 2)] =
                        fmaf(-d, v2, U[(size_t)i * n + (size_t)(k + 2)]);
                }
            }
            if (k + 1 <= hi - 1) {
                x = H[(size_t)(k + 1) * n + (size_t)k];
                y = H[(size_t)(k + 2) * n + (size_t)k];
                z = (k + 3 <= hi) ? H[(size_t)(k + 3) * n + (size_t)k] : 0.0f;
            }
        }
    }

    if (hi > 0) return 0;
    for (uint32_t i = 0u; i < n * n; i++) {
        H[i] *= mx;
        if (!isfinite(H[i]) || !isfinite(U[i])) return 0;
    }
    return 1;
}

// Compute spectral radius (discrete) or spectral abscissa (continuous) from
// Real Schur form H of A_cl.
static int schur_spectral_metric(const float *A_cl, uint32_t n,
                                 bm_ctrl_time_kind kind, float *metric_out,
                                 uint32_t *stable_out)
{
    float H[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float U[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    if (!real_schur_f32(A_cl, H, U, n)) return 0;
    float metric = (kind == BM_CTRL_TIME_DISCRETE) ? 0.0f : -FLT_MAX;
    uint32_t i = 0u;
    while (i < n) {
        if (i + 1u < n && H[(size_t)(i + 1u) * n + i] != 0.0f) {
            float a = H[(size_t)i * n + i];
            float b = H[(size_t)i * n + (i + 1u)];
            float c = H[(size_t)(i + 1u) * n + i];
            float d = H[(size_t)(i + 1u) * n + (i + 1u)];
            float re = 0.5f * (a + d);
            float p = 0.5f * (a - d);
            float disc = fmaf(p, p, b * c);
            if (disc < 0.0f) {
                float im = sqrtf(-disc);
                float val = (kind == BM_CTRL_TIME_DISCRETE)
                                ? hypot_safe_f(re, im)
                                : re;
                if (val > metric) metric = val;
            } else {
                float sd = sqrtf(disc);
                float l0 = re + sd, l1 = re - sd;
                float v0 = (kind == BM_CTRL_TIME_DISCRETE) ? fabsf(l0) : l0;
                float v1 = (kind == BM_CTRL_TIME_DISCRETE) ? fabsf(l1) : l1;
                if (v0 > metric) metric = v0;
                if (v1 > metric) metric = v1;
            }
            i += 2u;
        } else {
            float lam = H[(size_t)i * n + i];
            float val = (kind == BM_CTRL_TIME_DISCRETE) ? fabsf(lam) : lam;
            if (val > metric) metric = val;
            i += 1u;
        }
    }
    if (!isfinite(metric)) return 0;
    if (metric_out != NULL) *metric_out = metric;
    if (stable_out != NULL) {
        *stable_out = (kind == BM_CTRL_TIME_DISCRETE)
                          ? (metric < 1.0f ? 1u : 0u)
                          : (metric < 0.0f ? 1u : 0u);
    }
    return 1;
}

// Tiny dense k x k (k <= 4) linear solve with complete pivoting.
static int solve_tiny_cp_f32(float M[4][4], float rhs[4], float x[4],
                             uint32_t k, float ref_scale)
{
    uint32_t col_perm[4] = {0u, 1u, 2u, 3u};
    float piv_tol = 1.0e-7f * (ref_scale > 0.0f ? ref_scale : 1.0f);
    for (uint32_t p = 0u; p < k; p++) {
        uint32_t br = p, bc = p;
        float best = 0.0f;
        for (uint32_t r = p; r < k; r++) {
            for (uint32_t c = p; c < k; c++) {
                float av = fabsf(M[r][c]);
                if (!isfinite(av)) return 0;
                if (av > best) {
                    best = av;
                    br = r;
                    bc = c;
                }
            }
        }
        if (!(best > piv_tol) || !isfinite(best)) return 0;
        if (br != p) {
            for (uint32_t c = 0u; c < k; c++) {
                float t = M[p][c]; M[p][c] = M[br][c]; M[br][c] = t;
            }
            float tr = rhs[p]; rhs[p] = rhs[br]; rhs[br] = tr;
        }
        if (bc != p) {
            for (uint32_t r = 0u; r < k; r++) {
                float t = M[r][p]; M[r][p] = M[r][bc]; M[r][bc] = t;
            }
            uint32_t tc = col_perm[p]; col_perm[p] = col_perm[bc]; col_perm[bc] = tc;
        }
        float diag = M[p][p];
        for (uint32_t r = p + 1u; r < k; r++) {
            float mult = M[r][p] / diag;
            M[r][p] = 0.0f;
            for (uint32_t c = p + 1u; c < k; c++) {
                M[r][c] = fmaf(-mult, M[p][c], M[r][c]);
            }
            rhs[r] = fmaf(-mult, rhs[p], rhs[r]);
        }
    }
    float xp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int r = (int)k - 1; r >= 0; r--) {
        float s = rhs[r];
        for (uint32_t c = (uint32_t)r + 1u; c < k; c++) {
            s = fmaf(-M[r][c], xp[c], s);
        }
        xp[r] = s / M[r][r];
        if (!isfinite(xp[r])) return 0;
    }
    for (uint32_t c = 0u; c < k; c++) x[col_perm[c]] = xp[c];
    return 1;
}

// Bartels-Stewart solver for general Sylvester A*X + X*B + C = 0 (A: n x n,
// B: m x m, C/X: n x m). Uses Real Schur decompositions + block back-sub.
static int bartels_stewart_sylvester_f32(const float *A_in, const float *B_in,
                                         const float *C_in, float *X_out,
                                         uint32_t n, uint32_t m)
{
    int nf = 0;
    float sA = vec_max_abs(A_in, (size_t)n * n, &nf);
    float sB = vec_max_abs(B_in, (size_t)m * m, &nf);
    float sC = vec_max_abs(C_in, (size_t)n * m, &nf);
    if (nf) return -1;
    float sAB = sA > sB ? sA : sB;
    if (sAB == 0.0f) return 0; // singular operator 0*X + X*0 = -C
    if (sC == 0.0f) {
        // Still verify operator nonsingularity by checking Schur below
    }
    float As[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Bs[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Cs[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    for (uint32_t i = 0u; i < n * n; i++) As[i] = A_in[i] / sAB;
    for (uint32_t i = 0u; i < m * m; i++) Bs[i] = B_in[i] / sAB;
    float c_norm = sC > 0.0f ? sC : 1.0f;
    for (uint32_t i = 0u; i < n * m; i++) Cs[i] = -(C_in[i] / c_norm);

    float R[BM_CTRL_MAX_N * BM_CTRL_MAX_N], U[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float S[BM_CTRL_MAX_N * BM_CTRL_MAX_N], V[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    if (!real_schur_f32(As, R, U, n)) return 0;
    if (!real_schur_f32(Bs, S, V, m)) return 0;

    // F = U^T * (-C/c_norm) * V
    float T[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Y[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    neon_gemm_tn(n, m, n, U, n, Cs, m, T, m);
    neon_gemm_nn(n, m, m, T, m, V, m, Y, m);

    // Solve R * Y + Y * S = F in quasi-triangular blocks
    // Outer loop l forward (cols of S), inner loop k backward (rows of R)
    uint32_t l = 0u;
    while (l < m) {
        uint32_t dl = (l + 1u < m && S[(size_t)(l + 1u) * m + l] != 0.0f) ? 2u : 1u;
        int k_end = (int)n - 1;
        while (k_end >= 0) {
            uint32_t dk = (k_end > 0 &&
                           R[(size_t)k_end * n + (size_t)(k_end - 1)] != 0.0f)
                              ? 2u
                              : 1u;
            uint32_t k = (uint32_t)k_end + 1u - dk;

            float rhs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t a = 0u; a < dk; a++) {
                for (uint32_t b = 0u; b < dl; b++) {
                    float val = Y[(size_t)(k + a) * m + (l + b)];
                    for (uint32_t i = k + dk; i < n; i++) {
                        val = fmaf(-R[(size_t)(k + a) * n + i],
                                   Y[(size_t)i * m + (l + b)], val);
                    }
                    for (uint32_t j = 0u; j < l; j++) {
                        val = fmaf(-Y[(size_t)(k + a) * m + j],
                                   S[(size_t)j * m + (l + b)], val);
                    }
                    // vec ordering: col-major inside (dk x dl): idx = b * dk + a
                    rhs[b * dk + a] = val;
                }
            }

            float M4[4][4];
            memset(M4, 0, sizeof M4);
            // (I_dl kron R_kk + S_ll^T kron I_dk) * vec(Y_kl) = vec(rhs)
            for (uint32_t b = 0u; b < dl; b++) {
                for (uint32_t a = 0u; a < dk; a++) {
                    for (uint32_t a2 = 0u; a2 < dk; a2++) {
                        M4[b * dk + a][b * dk + a2] +=
                            R[(size_t)(k + a) * n + (k + a2)];
                    }
                    for (uint32_t b2 = 0u; b2 < dl; b2++) {
                        M4[b * dk + a][b2 * dk + a] +=
                            S[(size_t)(l + b2) * m + (l + b)];
                    }
                }
            }

            float sol[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (!solve_tiny_cp_f32(M4, rhs, sol, dk * dl, 1.0f)) return 0;
            for (uint32_t a = 0u; a < dk; a++) {
                for (uint32_t b = 0u; b < dl; b++) {
                    Y[(size_t)(k + a) * m + (l + b)] = sol[b * dk + a];
                }
            }
            k_end -= (int)dk;
        }
        l += dl;
    }

    // X = (U * Y * V^T) * (sC / sAB)
    neon_gemm_nn(n, m, n, U, n, Y, m, T, m);
    neon_gemm_nt(n, m, m, T, m, V, m, X_out, m);
    if (sC == 0.0f) {
        memset(X_out, 0, (size_t)n * m * sizeof(float));
        return 1;
    }
    for (uint32_t i = 0u; i < n * m; i++) {
        float v = (X_out[i] * sC) / sAB;
        if (!isfinite(v)) return -1;
        X_out[i] = v;
    }
    return 1;
}

// Discrete Bartels-Stewart fallback for A*X*A^T - X + Q = 0 (handles non-Schur
// nonsingular systems where lambda_i * lambda_j != 1).
static int bartels_stewart_dlyap_f32(const float *A_in, const float *Q_in,
                                     float *X_out, uint32_t n)
{
    int nf = 0;
    float sQ = vec_max_abs(Q_in, (size_t)n * n, &nf);
    float sA = vec_max_abs(A_in, (size_t)n * n, &nf);
    if (nf) return -1;
    float ref_scale = 1.0f;
    if (sA > 1.0f) {
        float s2 = sA * sA;
        ref_scale = isfinite(s2) ? s2 : FLT_MAX;
    }
    float R[BM_CTRL_MAX_N * BM_CTRL_MAX_N], U[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    if (!real_schur_f32(A_in, R, U, n)) return 0;

    float q_norm = sQ > 0.0f ? sQ : 1.0f;
    float Qs[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    for (uint32_t i = 0u; i < n * n; i++) Qs[i] = -(Q_in[i] / q_norm);
    float T[BM_CTRL_MAX_N * BM_CTRL_MAX_N], Y[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    neon_gemm_tn(n, n, n, U, n, Qs, n, T, n);
    neon_gemm_nn(n, n, n, T, n, U, n, Y, n);

    // Solve R * Y * R^T - Y = -Q_tilde; both k and l walk backward n-1 .. 0
    int l_end = (int)n - 1;
    while (l_end >= 0) {
        uint32_t dl = (l_end > 0 &&
                       R[(size_t)l_end * n + (size_t)(l_end - 1)] != 0.0f)
                          ? 2u
                          : 1u;
        uint32_t l = (uint32_t)l_end + 1u - dl;
        int k_end = (int)n - 1;
        while (k_end >= 0) {
            uint32_t dk = (k_end > 0 &&
                           R[(size_t)k_end * n + (size_t)(k_end - 1)] != 0.0f)
                              ? 2u
                              : 1u;
            uint32_t k = (uint32_t)k_end + 1u - dk;
            float rhs[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t a = 0u; a < dk; a++) {
                for (uint32_t b = 0u; b < dl; b++) {
                    float val = Y[(size_t)(k + a) * n + (l + b)];
                    // Subtract sum_{(p,q) != (k..k+dk-1, l..l+dl-1)} R[k+a,p] * Y[p,q] * R[l+b,q]
                    for (uint32_t p = k; p < n; p++) {
                        float r_ap = R[(size_t)(k + a) * n + p];
                        if (r_ap == 0.0f) continue;
                        uint32_t q_start = (p < k + dk) ? (l + dl) : l;
                        for (uint32_t q = q_start; q < n; q++) {
                            val = fmaf(-r_ap * Y[(size_t)p * n + q],
                                       R[(size_t)(l + b) * n + q], val);
                        }
                    }
                    rhs[b * dk + a] = val;
                }
            }
            float M4[4][4];
            memset(M4, 0, sizeof M4);
            for (uint32_t b = 0u; b < dl; b++) {
                for (uint32_t a = 0u; a < dk; a++) {
                    for (uint32_t b2 = 0u; b2 < dl; b2++) {
                        for (uint32_t a2 = 0u; a2 < dk; a2++) {
                            M4[b * dk + a][b2 * dk + a2] =
                                R[(size_t)(k + a) * n + (k + a2)] *
                                R[(size_t)(l + b) * n + (l + b2)];
                        }
                    }
                    M4[b * dk + a][b * dk + a] -= 1.0f;
                }
            }
            float sol[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (!solve_tiny_cp_f32(M4, rhs, sol, dk * dl, ref_scale)) return 0;
            for (uint32_t a = 0u; a < dk; a++) {
                for (uint32_t b = 0u; b < dl; b++) {
                    Y[(size_t)(k + a) * n + (l + b)] = sol[b * dk + a];
                }
            }
            k_end -= (int)dk;
        }
        l_end -= (int)dl;
    }
    neon_gemm_nn(n, n, n, U, n, Y, n, T, n);
    neon_gemm_nt(n, n, n, T, n, U, n, X_out, n);
    if (sQ == 0.0f) {
        memset(X_out, 0, (size_t)n * n * sizeof(float));
        return 1;
    }
    for (uint32_t i = 0u; i < n * n; i++) {
        float v = X_out[i] * sQ;
        if (!isfinite(v)) return -1;
        X_out[i] = v;
    }
    return 1;
}

// One-Sided Hestenes-Jacobi SVD of square Z (n x n) -> U * diag(sigma) * V^T
// Sorted descending: sigma[0] >= sigma[1] >= ... >= sigma[n-1] >= 0.
// Transposed row-major column storage enables contiguous 4-wide NEON SIMD.
static int onesided_jacobi_svd_f32(const float *Z_in, float *U_out,
                                   float *sigma_out, float *V_out, uint32_t n)
{
    float Wt[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Vt[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float mx = 0.0f;
    for (uint32_t i = 0u; i < n * n; i++) {
        float av = fabsf(Z_in[i]);
        if (!isfinite(av)) return 0;
        if (av > mx) mx = av;
    }
    memset(Vt, 0, (size_t)n * n * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) Vt[(size_t)i * n + i] = 1.0f;
    if (mx == 0.0f) {
        memcpy(U_out, Vt, (size_t)n * n * sizeof(float));
        memcpy(V_out, Vt, (size_t)n * n * sizeof(float));
        memset(sigma_out, 0, (size_t)n * sizeof(float));
        return 1;
    }
    for (uint32_t r = 0u; r < n; r++) {
        for (uint32_t c = 0u; c < n; c++) {
            Wt[(size_t)c * n + r] = Z_in[(size_t)r * n + c] / mx;
        }
    }

    for (uint32_t sweep = 0u; sweep < 20u; sweep++) {
        int rotated = 0;
        for (uint32_t p = 0u; p < n; p++) {
            float *wp_row = Wt + (size_t)p * n;
            float *vp_row = Vt + (size_t)p * n;
            for (uint32_t q = p + 1u; q < n; q++) {
                float *wq_row = Wt + (size_t)q * n;
                float *vq_row = Vt + (size_t)q * n;
                float32x4_t vpp = vdupq_n_f32(0.0f);
                float32x4_t vqq = vdupq_n_f32(0.0f);
                float32x4_t vpq = vdupq_n_f32(0.0f);
                uint32_t i = 0u;
                for (; i + 4u <= n; i += 4u) {
                    float32x4_t a = vld1q_f32(wp_row + i);
                    float32x4_t b = vld1q_f32(wq_row + i);
                    vpp = vfmaq_f32(vpp, a, a);
                    vqq = vfmaq_f32(vqq, b, b);
                    vpq = vfmaq_f32(vpq, a, b);
                }
                float gpp = vaddvq_f32(vpp);
                float gqq = vaddvq_f32(vqq);
                float gpq = vaddvq_f32(vpq);
                for (; i < n; i++) {
                    float wp = wp_row[i], wq = wq_row[i];
                    gpp = fmaf(wp, wp, gpp);
                    gqq = fmaf(wq, wq, gqq);
                    gpq = fmaf(wp, wq, gpq);
                }
                float denom = sqrtf(gpp) * sqrtf(gqq);
                if (denom == 0.0f || fabsf(gpq) <= 1.0e-7f * denom) continue;
                rotated = 1;
                float tau = (gqq - gpp) / (2.0f * gpq);
                float t = (tau >= 0.0f)
                              ? (1.0f / (tau + hypot_safe_f(1.0f, tau)))
                              : (-1.0f / (-tau + hypot_safe_f(1.0f, tau)));
                float c = 1.0f / sqrtf(fmaf(t, t, 1.0f));
                float s = t * c;
                float32x4_t vc = vdupq_n_f32(c);
                float32x4_t vs = vdupq_n_f32(s);
                float32x4_t vns = vdupq_n_f32(-s);
                i = 0u;
                for (; i + 4u <= n; i += 4u) {
                    float32x4_t aw = vld1q_f32(wp_row + i);
                    float32x4_t bw = vld1q_f32(wq_row + i);
                    vst1q_f32(wp_row + i, vfmaq_f32(vmulq_f32(vc, aw), vns, bw));
                    vst1q_f32(wq_row + i, vfmaq_f32(vmulq_f32(vs, aw), vc, bw));
                    float32x4_t av = vld1q_f32(vp_row + i);
                    float32x4_t bv = vld1q_f32(vq_row + i);
                    vst1q_f32(vp_row + i, vfmaq_f32(vmulq_f32(vc, av), vns, bv));
                    vst1q_f32(vq_row + i, vfmaq_f32(vmulq_f32(vs, av), vc, bv));
                }
                for (; i < n; i++) {
                    float wp = wp_row[i], wq = wq_row[i];
                    wp_row[i] = fmaf(c, wp, -s * wq);
                    wq_row[i] = fmaf(s, wp, c * wq);
                    float vp = vp_row[i], vq = vq_row[i];
                    vp_row[i] = fmaf(c, vp, -s * vq);
                    vq_row[i] = fmaf(s, vp, c * vq);
                }
            }
        }
        if (!rotated) break;
    }

    float sig[BM_CTRL_MAX_N];
    uint32_t perm[BM_CTRL_MAX_N];
    for (uint32_t j = 0u; j < n; j++) {
        const float *wj = Wt + (size_t)j * n;
        float col_mx = 0.0f;
        for (uint32_t i = 0u; i < n; i++) {
            float av = fabsf(wj[i]);
            if (av > col_mx) col_mx = av;
        }
        float ss = 0.0f;
        if (col_mx > 0.0f) {
            for (uint32_t i = 0u; i < n; i++) {
                float r = wj[i] / col_mx;
                ss = fmaf(r, r, ss);
            }
        }
        sig[j] = col_mx * sqrtf(ss);
        perm[j] = j;
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < n; j++) {
            if (sig[perm[j]] > sig[perm[best]]) best = j;
        }
        uint32_t t = perm[i];
        perm[i] = perm[best];
        perm[best] = t;
    }
    for (uint32_t j = 0u; j < n; j++) {
        uint32_t src = perm[j];
        float sj = sig[src];
        float scaled = sj * mx;
        if (!isfinite(scaled)) return 0;
        sigma_out[j] = scaled;
        const float *ws = Wt + (size_t)src * n;
        const float *vs = Vt + (size_t)src * n;
        for (uint32_t i = 0u; i < n; i++) {
            V_out[(size_t)i * n + j] = vs[i];
            U_out[(size_t)i * n + j] =
                sj > 0.0f ? (ws[i] / sj) : (i == j ? 1.0f : 0.0f);
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Shared Bit-Exact Pure-Float32 Philox4x32-10 & Minimax Box-Muller / Exp
// Identical op-for-op to Metal GPU kernels under MTLMathModeSafe.
// ---------------------------------------------------------------------------

static inline uint32_t ctrl_f2u(float x)
{
    uint32_t u;
    memcpy(&u, &x, sizeof u);
    return u;
}

static inline float ctrl_u2f(uint32_t u)
{
    float x;
    memcpy(&x, &u, sizeof x);
    return x;
}

static inline void ctrl_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                      uint32_t c3, uint32_t k0, uint32_t k1,
                                      uint32_t out[4])
{
    const uint32_t M0 = 0xD2511F53u;
    const uint32_t M1 = 0xCD9E8D57u;
    const uint32_t W0 = 0x9E3779B9u;
    const uint32_t W1 = 0xBB67AE85u;
    for (uint32_t it = 0u; it < 10u; it++) {
        uint64_t p0 = (uint64_t)M0 * (uint64_t)c0;
        uint64_t p1 = (uint64_t)M1 * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32);
        uint32_t lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32);
        uint32_t lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

// Bit-identical float32 log(x) for normal x in [2^-25, 1.0f]
static inline float ctrl_logf(float x)
{
    uint32_t ix = ctrl_f2u(x);
    int e = (int)(ix >> 23) - 127;
    uint32_t im = (ix & 0x007FFFFFu) | 0x3F800000u;
    if (im > 0x3FB504F3u) {
        im -= 0x00800000u;
        e += 1;
    }
    float m = ctrl_u2f(im);
    float t = (m - 1.0f) / (m + 1.0f);
    float t2 = t * t;
    float p = fmaf(t2, 0.11111111f, 0.14285714f);
    p = fmaf(t2, p, 0.2f);
    p = fmaf(t2, p, 0.33333334f);
    float t2x = 2.0f * t;
    float lm = fmaf(t2x * t2, p, t2x);
    float ef = (float)e;
    return fmaf(ef, 0.693145751953125f, fmaf(ef, 1.4286068203094172e-6f, lm));
}

// Bit-identical float32 exp(x) with strict -87.0f FTZ clamp (no subnormals)
static inline float ctrl_expf(float x)
{
    if (x <= -87.0f) return 0.0f;
    if (x >= 88.0f) return 3.4028234e38f;
    float nf = floorf(fmaf(x, 1.4426950408889634f, 0.5f));
    int n = (int)nf;
    float r = fmaf(nf, -0.693145751953125f, x);
    r = fmaf(nf, -1.4286068203094172e-6f, r);
    float p = fmaf(r, 1.98412698e-4f, 1.38888889e-3f);
    p = fmaf(r, p, 8.33333333e-3f);
    p = fmaf(r, p, 4.16666667e-2f);
    p = fmaf(r, p, 1.66666667e-1f);
    p = fmaf(r, p, 0.5f);
    p = fmaf(r, p, 1.0f);
    p = fmaf(r, p, 1.0f);
    float pow2 = ctrl_u2f((uint32_t)(n + 127) << 23);
    return p * pow2;
}

// Bit-identical sin(2*pi*u) and cos(2*pi*u) for u in (0, 1)
static inline void ctrl_sincos_turn(float u, float *s_out, float *c_out)
{
    float qf = floorf(fmaf(4.0f, u, 0.5f));
    uint32_t q = (uint32_t)(int)qf;
    float r = (fmaf(4.0f, u, -qf)) * 1.5707963267948966f;
    float r2 = r * r;
    float sp = fmaf(r2, 2.75573192e-6f, -1.98412698e-4f);
    sp = fmaf(r2, sp, 8.33333333e-3f);
    sp = fmaf(r2, sp, -1.66666667e-1f);
    float sr = fmaf(r * r2, sp, r);
    float cp = fmaf(r2, 2.48015873e-5f, -1.38888889e-3f);
    cp = fmaf(r2, cp, 4.16666667e-2f);
    cp = fmaf(r2, cp, -0.5f);
    float cr = fmaf(r2, cp, 1.0f);
    switch (q & 3u) {
    case 0u: *s_out = sr;  *c_out = cr;  break;
    case 1u: *s_out = cr;  *c_out = -sr; break;
    case 2u: *s_out = -sr; *c_out = -cr; break;
    default: *s_out = -cr; *c_out = sr;  break;
    }
}

static inline void ctrl_box_muller(uint32_t r0, uint32_t r1, float *z0,
                                   float *z1)
{
    float u0 = ((float)(r0 >> 8) + 0.5f) * 5.9604644775390625e-8f;
    float u1 = ((float)(r1 >> 8) + 0.5f) * 5.9604644775390625e-8f;
    float rad = sqrtf(-2.0f * ctrl_logf(u0));
    float sn, cs;
    ctrl_sincos_turn(u1, &sn, &cs);
    *z0 = rad * cs;
    *z1 = rad * sn;
}

// ---------------------------------------------------------------------------
// Operation 1: Batched DARE / CARE via Structure-Preserving Doubling (SDA)
// ---------------------------------------------------------------------------

static uint32_t solve_riccati_one(const float *A_in, const float *B_in,
                                  const float *Q_in, const float *R_in,
                                  float *P_out, float *K_out, float *rho_out,
                                  uint32_t *stable_out,
                                  const bm_ctrl_riccati_params *params,
                                  uint32_t *iters_used_out)
{
    const uint32_t n = params->n;
    const uint32_t m = params->m;
    const uint32_t nn = n * n;
    const uint32_t nm = n * m;
    const uint32_t mm = m * m;
    const uint32_t max_it = params->max_iters == 0u ? 32u : params->max_iters;
    const float tol = params->tol == 0.0f ? 1.0e-6f : params->tol;

    int nf = 0;
    float sA = vec_max_abs(A_in, nn, &nf);
    float sB = vec_max_abs(B_in, nm, &nf);
    float sQ = vec_max_abs(Q_in, nn, &nf);
    float sR = vec_max_abs(R_in, mm, &nf);
    if (nf) return CTRL_ST_NONFINITE;
    (void)sA;
    (void)sB;
    (void)sR;

    float Qs[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Rs[BM_CTRL_MAX_M * BM_CTRL_MAX_M];
    float LR[BM_CTRL_MAX_M * BM_CTRL_MAX_M];
    uint32_t qst = validate_sym_mat(Q_in, n, 0, Qs, NULL);
    if (qst != 0u) return qst;
    uint32_t rst = validate_sym_mat(R_in, m, 1, Rs, LR);
    if (rst != 0u) return rst;

    // G0 = B * R^{-1} * B^T = Y^T * Y where L_R * Y = B^T (Y is m x n)
    float Bt[BM_CTRL_MAX_M * BM_CTRL_MAX_N];
    float Y[BM_CTRL_MAX_M * BM_CTRL_MAX_N];
    float G0[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < m; j++) {
            Bt[(size_t)j * n + i] = B_in[(size_t)i * m + j];
        }
    }
    trsm_lower_f32(LR, Bt, Y, m, n);
    for (uint32_t i = 0u; i < nm; i++) {
        if (!isfinite(Y[i])) return CTRL_ST_NONFINITE;
    }
    neon_gemm_tn(n, n, m, Y, n, Y, n, G0, n);
    mat_symmetrize(G0, n);

    float sG = vec_max_abs(G0, nn, &nf);
    if (nf) return CTRL_ST_NONFINITE;

    // Balance H0 = Q / p_scale, G0_s = p_scale * G0 to prevent FTZ / overflow
    float p_scale = 1.0f;
    if (sQ > 0.0f && sG > 0.0f) {
        double ratio = (double)sQ / (double)sG;
        if (ratio > 1.0e6 || ratio < 1.0e-6) {
            p_scale = (float)sqrt(ratio);
            if (!isfinite(p_scale) || p_scale == 0.0f) p_scale = 1.0f;
        }
    } else if (sQ > 1.0e10f || (sQ > 0.0f && sQ < 1.0e-10f)) {
        p_scale = sQ;
    }

    float Ak[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Gk[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Hk[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float M[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float W[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Ym[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float T[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float A_next[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float G_next[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float H_next[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    uint32_t piv[BM_CTRL_MAX_N];

    for (uint32_t i = 0u; i < nn; i++) {
        Hk[i] = Qs[i] / p_scale;
        Gk[i] = G0[i] * p_scale;
        if (!isfinite(Hk[i]) || !isfinite(Gk[i])) return CTRL_ST_NONFINITE;
    }

    if (params->kind == BM_CTRL_TIME_DISCRETE) {
        memcpy(Ak, A_in, (size_t)nn * sizeof(float));
    } else {
        // CARE -> SDA via exact Cayley transform with shift gamma > 0
        float a_frob = vec_frob_norm(A_in, nn);
        float h_frob = vec_frob_norm(Hk, nn);
        float g_frob = vec_frob_norm(Gk, nn);
        float g_base = params->cayley_gamma;
        if (g_base == 0.0f) {
            float g1 = a_frob / sqrtf((float)n);
            float g2 = sqrtf(h_frob * g_frob) / sqrtf((float)n);
            g_base = g1 > g2 ? g1 : g2;
            if (g_base < 1.0e-3f) g_base = 1.0f;
        }
        static const float k_mult[5] = {1.0f, 1.73f, 0.57f, 3.17f, 0.31f};
        int ok_cayley = 0;
        float Ag[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
        float Ag_lu[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
        float Cmat[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
        uint32_t piv_a[BM_CTRL_MAX_N], piv_c[BM_CTRL_MAX_N];
        for (int tries = 0; tries < 5; tries++) {
            float gam = g_base * k_mult[tries];
            if (params->cayley_gamma > 0.0f && tries > 0) break;
            memcpy(Ag, A_in, (size_t)nn * sizeof(float));
            for (uint32_t i = 0u; i < n; i++) Ag[(size_t)i * n + i] -= gam;
            memcpy(Ag_lu, Ag, (size_t)nn * sizeof(float));
            if (!lu_factor_f32(Ag_lu, piv_a, n)) continue;
            // W = Ag^{-1} * Gk
            if (!lu_solve_mat_f32(Ag_lu, piv_a, Gk, W, n, n)) continue;
            // C = Ag^T + Hk * W
            neon_gemm_nn(n, n, n, Hk, n, W, n, Cmat, n);
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    Cmat[(size_t)i * n + j] += Ag[(size_t)j * n + i];
                }
            }
            if (!lu_factor_f32(Cmat, piv_c, n)) continue;
            // A0 = I + 2*gam * C^{-T}
            memset(T, 0, (size_t)nn * sizeof(float));
            for (uint32_t i = 0u; i < n; i++) T[(size_t)i * n + i] = 1.0f;
            if (!lu_solve_t_mat_f32(Cmat, piv_c, T, Ak, n, n)) continue;
            for (uint32_t i = 0u; i < nn; i++) Ak[i] *= (2.0f * gam);
            for (uint32_t i = 0u; i < n; i++) Ak[(size_t)i * n + i] += 1.0f;
            // G0_c = 2*gam * W * C^{-1} -> solve C^T * Z = W^T, G0_c = 2*gam*Z^T
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    T[(size_t)j * n + i] = W[(size_t)i * n + j];
                }
            }
            if (!lu_solve_t_mat_f32(Cmat, piv_c, T, Ym, n, n)) continue;
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    G_next[(size_t)i * n + j] =
                        2.0f * gam * Ym[(size_t)j * n + i];
                }
            }
            mat_symmetrize(G_next, n);
            // H0_c = 2*gam * C^{-1} * Hk * Ag^{-1}:
            // first solve Ag^T * U = Hk -> U^T = Hk * Ag^{-1}
            if (!lu_solve_t_mat_f32(Ag_lu, piv_a, Hk, Ym, n, n)) continue;
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    T[(size_t)i * n + j] = Ym[(size_t)j * n + i];
                }
            }
            if (!lu_solve_mat_f32(Cmat, piv_c, T, H_next, n, n)) continue;
            for (uint32_t i = 0u; i < nn; i++) H_next[i] *= (2.0f * gam);
            mat_symmetrize(H_next, n);
            memcpy(Gk, G_next, (size_t)nn * sizeof(float));
            memcpy(Hk, H_next, (size_t)nn * sizeof(float));
            ok_cayley = 1;
            break;
        }
        if (!ok_cayley) return CTRL_ST_RANGE;
    }

    uint32_t it_used = 0u;
    int converged = 0;
    for (uint32_t it = 0u; it < max_it; it++) {
        it_used = it + 1u;
        float a_norm = vec_frob_norm(Ak, nn);
        if (!isfinite(a_norm)) return CTRL_ST_RANGE;
        if (a_norm <= 1.0e-7f) {
            converged = 1;
            break;
        }
        // M = I + Gk * Hk
        neon_gemm_nn(n, n, n, Gk, n, Hk, n, M, n);
        for (uint32_t i = 0u; i < n; i++) M[(size_t)i * n + i] += 1.0f;
        if (!lu_factor_f32(M, piv, n)) return CTRL_ST_RANGE;
        // W = M^{-1} * Ak, Ym = M^{-T} * Ak^T
        if (!lu_solve_mat_f32(M, piv, Ak, W, n, n)) return CTRL_ST_RANGE;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                T[(size_t)j * n + i] = Ak[(size_t)i * n + j];
            }
        }
        if (!lu_solve_t_mat_f32(M, piv, T, Ym, n, n)) return CTRL_ST_RANGE;

        // A_next = Ak * W
        neon_gemm_nn(n, n, n, Ak, n, W, n, A_next, n);
        // H_next = Hk + Ak^T * (Hk * W)
        neon_gemm_nn(n, n, n, Hk, n, W, n, T, n);
        neon_gemm_tn(n, n, n, Ak, n, T, n, H_next, n);
        for (uint32_t i = 0u; i < nn; i++) H_next[i] += Hk[i];
        mat_symmetrize(H_next, n);
        // G_next = Gk + Ak * (Gk * Ym)
        neon_gemm_nn(n, n, n, Gk, n, Ym, n, T, n);
        neon_gemm_nn(n, n, n, Ak, n, T, n, G_next, n);
        for (uint32_t i = 0u; i < nn; i++) G_next[i] += Gk[i];
        mat_symmetrize(G_next, n);

        float diff = 0.0f, h_norm = 0.0f;
        for (uint32_t i = 0u; i < nn; i++) {
            if (!isfinite(H_next[i]) || !isfinite(G_next[i]) ||
                !isfinite(A_next[i])) {
                return CTRL_ST_RANGE;
            }
            float d = fabsf(H_next[i] - Hk[i]);
            float h = fabsf(H_next[i]);
            if (d > diff) diff = d;
            if (h > h_norm) h_norm = h;
        }
        memcpy(Ak, A_next, (size_t)nn * sizeof(float));
        memcpy(Gk, G_next, (size_t)nn * sizeof(float));
        memcpy(Hk, H_next, (size_t)nn * sizeof(float));

        float a_next_norm = vec_frob_norm(Ak, nn);
        if (diff <= tol * (h_norm + 1.0e-12f) && a_next_norm <= 1.0e-3f) {
            converged = 1;
            break;
        }
    }
    if (!converged) {
        // Check if final A_k is small enough despite tol tightness
        if (vec_frob_norm(Ak, nn) > 1.0e-2f) return CTRL_ST_RANGE;
    }

    // Unscale P = p_scale * Hk
    for (uint32_t i = 0u; i < nn; i++) {
        float v = Hk[i] * p_scale;
        if (!isfinite(v)) return CTRL_ST_NONFINITE;
        P_out[i] = v;
    }
    mat_symmetrize(P_out, n);

    // Optimal LQR gain K (needed if K_out, rho_out, or stable_out requested)
    if (K_out != NULL || rho_out != NULL || stable_out != NULL) {
        float Ktmp[BM_CTRL_MAX_M * BM_CTRL_MAX_N];
        float *Kdst = K_out != NULL ? K_out : Ktmp;
        float PB[BM_CTRL_MAX_N * BM_CTRL_MAX_M];
        neon_gemm_nn(n, m, n, P_out, n, B_in, m, PB, m);
        if (params->kind == BM_CTRL_TIME_DISCRETE) {
            // S = R + B^T * P * B, rhs = B^T * P * A
            float S[BM_CTRL_MAX_M * BM_CTRL_MAX_M];
            float LS[BM_CTRL_MAX_M * BM_CTRL_MAX_M];
            float BtPA[BM_CTRL_MAX_M * BM_CTRL_MAX_N];
            neon_gemm_tn(m, m, n, B_in, m, PB, m, S, m);
            for (uint32_t i = 0u; i < mm; i++) S[i] += Rs[i];
            mat_symmetrize(S, m);
            if (!chol_factor_f32(S, LS, m)) return CTRL_ST_RANGE;
            neon_gemm_tn(m, n, n, PB, m, A_in, n, BtPA, n);
            trsm_lower_f32(LS, BtPA, Y, m, n);
            trsm_lower_t_f32(LS, Y, Kdst, m, n);
        } else {
            // CARE: K = R^{-1} * B^T * P = L_R^{-T} * L_R^{-1} * (PB)^T
            float BtP[BM_CTRL_MAX_M * BM_CTRL_MAX_N];
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = 0u; j < m; j++) {
                    BtP[(size_t)j * n + i] = PB[(size_t)i * m + j];
                }
            }
            trsm_lower_f32(LR, BtP, Y, m, n);
            trsm_lower_t_f32(LR, Y, Kdst, m, n);
        }
        for (uint32_t i = 0u; i < nm; i++) {
            if (!isfinite(Kdst[i])) return CTRL_ST_NONFINITE;
        }
        if (rho_out != NULL || stable_out != NULL) {
            float Acl[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
            neon_gemm_nn(n, n, m, B_in, m, Kdst, n, T, n);
            for (uint32_t i = 0u; i < nn; i++) Acl[i] = A_in[i] - T[i];
            if (!schur_spectral_metric(Acl, n, params->kind, rho_out,
                                       stable_out)) {
                return CTRL_ST_RANGE;
            }
        }
    }
    if (iters_used_out != NULL) *iters_used_out = it_used;
    return 0u;
}

typedef struct riccati_job {
    const float *A, *B, *Q, *R;
    float *P, *K, *rho;
    uint32_t *stable;
    const bm_ctrl_riccati_params *p;
    uint32_t b0, b1, nt;
    _Atomic uint32_t status_flags;
    _Atomic uint32_t max_iters;
    _Atomic uint32_t stable_cnt;
    double part_sum[BM_CTRL_MAX_THREADS];
    ctrl_ssq part_ssq[BM_CTRL_MAX_THREADS];
    double part_peak[BM_CTRL_MAX_THREADS];
} riccati_job;

static void riccati_worker(void *vctx, uint32_t tid)
{
    riccati_job *j = (riccati_job *)vctx;
    uint32_t tot = j->b1 - j->b0;
    uint32_t s = j->b0 + (uint32_t)(((uint64_t)tot * tid) / j->nt);
    uint32_t e = j->b0 + (uint32_t)(((uint64_t)tot * (tid + 1u)) / j->nt);
    const size_t nn = (size_t)j->p->n * j->p->n;
    const size_t nm = (size_t)j->p->n * j->p->m;
    const size_t mm = (size_t)j->p->m * j->p->m;
    uint32_t fl = 0u, mx_it = 0u, st_cnt = 0u;
    double psum = 0.0, ppk = 0.0;
    ctrl_ssq pssq = {0.0, 0.0};

    for (uint32_t b = s; b < e; b++) {
        uint32_t it_b = 0u, st_local = 1u;
        float *p_dst = j->P + (size_t)b * nn;
        float *k_dst = j->K != NULL ? (j->K + (size_t)b * nm) : NULL;
        float *r_dst = j->rho != NULL ? (j->rho + b) : NULL;
        uint32_t *st_dst = j->stable != NULL ? (j->stable + b) : NULL;
        uint32_t *st_arg = st_dst != NULL ? st_dst : (r_dst != NULL ? &st_local : NULL);
        uint32_t f = solve_riccati_one(
            j->A + (size_t)b * nn, j->B + (size_t)b * nm,
            j->Q + (size_t)b * nn, j->R + (size_t)b * mm, p_dst, k_dst, r_dst,
            st_arg, j->p, &it_b);
        if (f != 0u) {
            fl |= f;
            continue;
        }
        if (it_b > mx_it) mx_it = it_b;
        if (st_arg != NULL) {
            if (*st_arg != 0u) st_cnt++;
        } else {
            st_cnt++;
        }
        for (size_t i = 0u; i < nn; i++) {
            double v = (double)p_dst[i];
            if (i % (j->p->n + 1u) == 0u) psum += v;
            double av = fabs(v);
            if (av > ppk) ppk = av;
            pssq = ssq_add_d(pssq, v);
        }
    }
    atomic_fetch_or_explicit(&j->status_flags, fl, memory_order_relaxed);
    uint32_t cur = atomic_load_explicit(&j->max_iters, memory_order_relaxed);
    while (mx_it > cur && !atomic_compare_exchange_weak_explicit(
                              &j->max_iters, &cur, mx_it, memory_order_relaxed,
                              memory_order_relaxed)) {
    }
    atomic_fetch_add_explicit(&j->stable_cnt, st_cnt, memory_order_relaxed);
    j->part_sum[tid] = psum;
    j->part_ssq[tid] = pssq;
    j->part_peak[tid] = ppk;
}

CTRL_HIDDEN bm_status bm_ctrl_cpu_riccati_range(
    const float *A, const float *B_mat, const float *Q, const float *R,
    float *P_out, float *K_out, float *rho_out, uint32_t *stable_out,
    const bm_ctrl_riccati_params *params, uint32_t b0, uint32_t b1,
    uint32_t *max_it_out, uint32_t *stable_cnt_out, double *sum_out,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    if (b1 <= b0) {
        if (max_it_out) *max_it_out = 0u;
        if (stable_cnt_out) *stable_cnt_out = 0u;
        if (sum_out) *sum_out = 0.0;
        if (ssq_sc_out) *ssq_sc_out = 0.0;
        if (ssq_ss_out) *ssq_ss_out = 0.0;
        if (peak_out) *peak_out = 0.0;
        return BM_OK;
    }
    riccati_job job;
    memset(&job, 0, sizeof job);
    job.A = A; job.B = B_mat; job.Q = Q; job.R = R;
    job.P = P_out; job.K = K_out; job.rho = rho_out; job.stable = stable_out;
    job.p = params;
    job.b0 = b0; job.b1 = b1;
    job.nt = resolve_threads(params->threads, b1 - b0, 1u);
    if (job.nt == 1u) riccati_worker(&job, 0u);
    else bm_sme_pool_run(riccati_worker, &job, job.nt);

    uint32_t fl = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);
    double sum = 0.0, pk = 0.0;
    ctrl_ssq ssq = {0.0, 0.0};
    for (uint32_t t = 0u; t < job.nt; t++) {
        sum += job.part_sum[t];
        if (job.part_peak[t] > pk) pk = job.part_peak[t];
        ssq = ssq_merge_d(ssq, job.part_ssq[t]);
    }
    if (max_it_out) *max_it_out = atomic_load_explicit(&job.max_iters, memory_order_relaxed);
    if (stable_cnt_out) *stable_cnt_out = atomic_load_explicit(&job.stable_cnt, memory_order_relaxed);
    if (sum_out) *sum_out = sum;
    if (ssq_sc_out) *ssq_sc_out = ssq.sc;
    if (ssq_ss_out) *ssq_ss_out = ssq.ss;
    if (peak_out) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_ctrl_riccati_f32(const float *A, const float *B_mat,
                                  const float *Q, const float *R, float *P_out,
                                  float *K_out, float *rho_out,
                                  uint32_t *stable_out,
                                  const bm_ctrl_riccati_params *params,
                                  bm_ctrl_info *info)
{
    bm_status st = bm_ctrl_riccati_params_check(params);
    if (st != BM_OK) return st;
    if (A == NULL || B_mat == NULL || Q == NULL || R == NULL || P_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = params->batch;
    const size_t nn_b = B * params->n * params->n * 4u;
    const size_t nm_b = B * params->n * params->m * 4u;
    const size_t mm_b = B * params->m * params->m * 4u;
    ctrl_ptr_range outs[4] = {
        {P_out, nn_b},
        {K_out, K_out != NULL ? nm_b : 0u},
        {rho_out, rho_out != NULL ? B * 4u : 0u},
        {stable_out, stable_out != NULL ? B * 4u : 0u},
    };
    ctrl_ptr_range ins[4] = {
        {A, nn_b}, {B_mat, nm_b}, {Q, nn_b}, {R, mm_b},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    uint32_t mx_it = 0u, st_cnt = 0u;
    double sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_ctrl_cpu_riccati_range(A, B_mat, Q, R, P_out, K_out, rho_out,
                                   stable_out, params, 0u, params->batch,
                                   &mx_it, &st_cnt, &sum, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = mx_it;
        info->counts[0] = params->batch;
        info->counts[1] = st_cnt;
        info->total_value = sum;
        info->aux_value = pk;
        info->output_peak = pk;
        info->output_rms =
            ssq_rms_d((ctrl_ssq){sc, ss}, B * params->n * params->n);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Operation 2: Batched Lyapunov (Smith / Cayley Doubling) & General Sylvester
// ---------------------------------------------------------------------------

static uint32_t solve_lyap_one(const float *A_in, const float *B_in,
                               const float *C_in, float *X_out,
                               const bm_ctrl_lyap_params *params,
                               uint32_t *iters_used_out)
{
    const uint32_t n = params->n;
    const uint32_t m = params->m;
    const uint32_t nn = n * n;
    const uint32_t max_it = params->max_iters == 0u ? 32u : params->max_iters;
    const float tol = params->tol == 0.0f ? 1.0e-6f : params->tol;

    int nf = 0;
    float sA = vec_max_abs(A_in, nn, &nf);
    float sB = (params->kind == BM_CTRL_SYLVESTER)
                   ? vec_max_abs(B_in, (size_t)m * m, &nf)
                   : 0.0f;
    float sC = vec_max_abs(C_in, (size_t)n * m, &nf);
    if (nf) return CTRL_ST_NONFINITE;
    (void)sB;

    if (params->kind == BM_CTRL_SYLVESTER) {
        int r = bartels_stewart_sylvester_f32(A_in, B_in, C_in, X_out, n, m);
        if (iters_used_out) *iters_used_out = 1u;
        if (r < 0) return CTRL_ST_NONFINITE;
        return r > 0 ? 0u : CTRL_ST_RANGE;
    }

    float Ak[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Xk[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float T[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float A_next[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float X_next[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float q_scale = sC > 0.0f ? sC : 1.0f;

    if (params->kind == BM_CTRL_LYAP_DISCRETE) {
        memcpy(Ak, A_in, (size_t)nn * sizeof(float));
        for (uint32_t i = 0u; i < nn; i++) Xk[i] = C_in[i] / q_scale;
    } else {
        // Continuous Lyapunov: exact Cayley transform to discrete Smith doubling
        float a_frob = vec_frob_norm(A_in, nn);
        float gam = params->cayley_gamma > 0.0f
                        ? params->cayley_gamma
                        : (a_frob > 0.0f ? a_frob / sqrtf((float)n) : 1.0f);
        float Ag[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
        float Ap[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
        uint32_t piv[BM_CTRL_MAX_N];
        memcpy(Ag, A_in, (size_t)nn * sizeof(float));
        memcpy(Ap, A_in, (size_t)nn * sizeof(float));
        for (uint32_t i = 0u; i < n; i++) {
            Ag[(size_t)i * n + i] -= gam;
            Ap[(size_t)i * n + i] += gam;
        }
        if (sA == 0.0f || !lu_factor_f32(Ag, piv, n) ||
            !lu_solve_mat_f32(Ag, piv, Ap, Ak, n, n)) {
            // Fallback to Bartels-Stewart
            float At[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
            for (uint32_t i = 0u; i < n; i++)
                for (uint32_t j = 0u; j < n; j++)
                    At[(size_t)i * n + j] = A_in[(size_t)j * n + i];
            int r = bartels_stewart_sylvester_f32(A_in, At, C_in, X_out, n, n);
            if (iters_used_out) *iters_used_out = 1u;
            if (r < 0) return CTRL_ST_NONFINITE;
            return r > 0 ? 0u : CTRL_ST_RANGE;
        }
        // Qd = 2 * gam * Ag^{-1} * (Q / q_scale) * Ag^{-T}
        for (uint32_t i = 0u; i < nn; i++) T[i] = C_in[i] / q_scale;
        if (!lu_solve_mat_f32(Ag, piv, T, X_next, n, n)) return CTRL_ST_RANGE;
        // Now solve Ag * Z = X_next^T -> Z^T = X_next * Ag^{-T}
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                T[(size_t)j * n + i] = X_next[(size_t)i * n + j];
            }
        }
        if (!lu_solve_mat_f32(Ag, piv, T, X_next, n, n)) return CTRL_ST_RANGE;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < n; j++) {
                Xk[(size_t)i * n + j] = 2.0f * gam * X_next[(size_t)j * n + i];
            }
        }
    }

    uint32_t it_used = 0u;
    int converged = 0;
    for (uint32_t it = 0u; it < max_it; it++) {
        it_used = it + 1u;
        float an = vec_frob_norm(Ak, nn);
        if (!isfinite(an) || an > 1.0e5f) break;
        if (an <= 1.0e-7f) {
            converged = 1;
            break;
        }
        neon_gemm_nn(n, n, n, Ak, n, Xk, n, T, n);
        neon_gemm_nt(n, n, n, T, n, Ak, n, X_next, n);
        float diff = 0.0f, xmx = 0.0f;
        for (uint32_t i = 0u; i < nn; i++) {
            float d = fabsf(X_next[i]);
            float v = Xk[i] + X_next[i];
            if (!isfinite(v)) {
                converged = 0;
                goto fallback;
            }
            if (d > diff) diff = d;
            if (fabsf(v) > xmx) xmx = fabsf(v);
            Xk[i] = v;
        }
        neon_gemm_nn(n, n, n, Ak, n, Ak, n, A_next, n);
        memcpy(Ak, A_next, (size_t)nn * sizeof(float));
        if (diff <= tol * (xmx + 1.0e-12f) && vec_frob_norm(Ak, nn) <= 1.0e-3f) {
            converged = 1;
            break;
        }
    }

    if (converged) {
        if (sC == 0.0f) {
            memset(X_out, 0, (size_t)nn * sizeof(float));
        } else {
            for (uint32_t i = 0u; i < nn; i++) {
                float v = Xk[i] * q_scale;
                if (!isfinite(v)) return CTRL_ST_NONFINITE;
                X_out[i] = v;
            }
        }
        if (iters_used_out) *iters_used_out = it_used;
        return 0u;
    }

fallback:
    if (params->kind == BM_CTRL_LYAP_CONTINUOUS) {
        float At[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
        for (uint32_t i = 0u; i < n; i++)
            for (uint32_t j = 0u; j < n; j++)
                At[(size_t)i * n + j] = A_in[(size_t)j * n + i];
        int r = bartels_stewart_sylvester_f32(A_in, At, C_in, X_out, n, n);
        if (iters_used_out) *iters_used_out = it_used;
        if (r < 0) return CTRL_ST_NONFINITE;
        return r > 0 ? 0u : CTRL_ST_RANGE;
    }
    int r = bartels_stewart_dlyap_f32(A_in, C_in, X_out, n);
    if (iters_used_out) *iters_used_out = it_used;
    if (r < 0) return CTRL_ST_NONFINITE;
    return r > 0 ? 0u : CTRL_ST_RANGE;
}

typedef struct lyap_job {
    const float *A, *B, *C;
    float *X;
    const bm_ctrl_lyap_params *p;
    uint32_t b0, b1, nt;
    _Atomic uint32_t status_flags;
    _Atomic uint32_t max_iters;
    double part_sum[BM_CTRL_MAX_THREADS];
    ctrl_ssq part_ssq[BM_CTRL_MAX_THREADS];
    double part_peak[BM_CTRL_MAX_THREADS];
} lyap_job;

static void lyap_worker(void *vctx, uint32_t tid)
{
    lyap_job *j = (lyap_job *)vctx;
    uint32_t tot = j->b1 - j->b0;
    uint32_t s = j->b0 + (uint32_t)(((uint64_t)tot * tid) / j->nt);
    uint32_t e = j->b0 + (uint32_t)(((uint64_t)tot * (tid + 1u)) / j->nt);
    const size_t nn = (size_t)j->p->n * j->p->n;
    const size_t mm = (size_t)j->p->m * j->p->m;
    const size_t nm = (size_t)j->p->n * j->p->m;
    uint32_t fl = 0u, mx_it = 0u;
    double psum = 0.0, ppk = 0.0;
    ctrl_ssq pssq = {0.0, 0.0};

    for (uint32_t b = s; b < e; b++) {
        uint32_t it_b = 0u;
        float *x_dst = j->X + (size_t)b * nm;
        const float *b_src = j->B != NULL ? (j->B + (size_t)b * mm) : NULL;
        uint32_t f = solve_lyap_one(j->A + (size_t)b * nn, b_src,
                                    j->C + (size_t)b * nm, x_dst, j->p, &it_b);
        if (f != 0u) {
            fl |= f;
            continue;
        }
        if (it_b > mx_it) mx_it = it_b;
        for (size_t i = 0u; i < nm; i++) {
            double v = (double)x_dst[i];
            psum += v;
            double av = fabs(v);
            if (av > ppk) ppk = av;
            pssq = ssq_add_d(pssq, v);
        }
    }
    atomic_fetch_or_explicit(&j->status_flags, fl, memory_order_relaxed);
    uint32_t cur = atomic_load_explicit(&j->max_iters, memory_order_relaxed);
    while (mx_it > cur && !atomic_compare_exchange_weak_explicit(
                              &j->max_iters, &cur, mx_it, memory_order_relaxed,
                              memory_order_relaxed)) {
    }
    j->part_sum[tid] = psum;
    j->part_ssq[tid] = pssq;
    j->part_peak[tid] = ppk;
}

CTRL_HIDDEN bm_status bm_ctrl_cpu_lyapunov_range(
    const float *A, const float *B_mat, const float *C_mat, float *X_out,
    const bm_ctrl_lyap_params *params, uint32_t b0, uint32_t b1,
    uint32_t *max_it_out, double *sum_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    if (b1 <= b0) {
        if (max_it_out) *max_it_out = 0u;
        if (sum_out) *sum_out = 0.0;
        if (ssq_sc_out) *ssq_sc_out = 0.0;
        if (ssq_ss_out) *ssq_ss_out = 0.0;
        if (peak_out) *peak_out = 0.0;
        return BM_OK;
    }
    lyap_job job;
    memset(&job, 0, sizeof job);
    job.A = A; job.B = B_mat; job.C = C_mat; job.X = X_out;
    job.p = params; job.b0 = b0; job.b1 = b1;
    job.nt = resolve_threads(params->threads, b1 - b0, 1u);
    if (job.nt == 1u) lyap_worker(&job, 0u);
    else bm_sme_pool_run(lyap_worker, &job, job.nt);

    uint32_t fl = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);
    double sum = 0.0, pk = 0.0;
    ctrl_ssq ssq = {0.0, 0.0};
    for (uint32_t t = 0u; t < job.nt; t++) {
        sum += job.part_sum[t];
        if (job.part_peak[t] > pk) pk = job.part_peak[t];
        ssq = ssq_merge_d(ssq, job.part_ssq[t]);
    }
    if (max_it_out) *max_it_out = atomic_load_explicit(&job.max_iters, memory_order_relaxed);
    if (sum_out) *sum_out = sum;
    if (ssq_sc_out) *ssq_sc_out = ssq.sc;
    if (ssq_ss_out) *ssq_ss_out = ssq.ss;
    if (peak_out) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_ctrl_lyapunov_f32(const float *A, const float *B_mat,
                                   const float *C_mat, float *X_out,
                                   const bm_ctrl_lyap_params *params,
                                   bm_ctrl_info *info)
{
    bm_status st = bm_ctrl_lyap_params_check(params);
    if (st != BM_OK) return st;
    if (A == NULL || C_mat == NULL || X_out == NULL) return BM_ERR_ARG;
    if (params->kind == BM_CTRL_SYLVESTER && B_mat == NULL) return BM_ERR_ARG;
    if (params->kind != BM_CTRL_SYLVESTER && B_mat != NULL) return BM_ERR_ARG;

    const size_t B = params->batch;
    const size_t nn_b = B * params->n * params->n * 4u;
    const size_t mm_b = B * params->m * params->m * 4u;
    const size_t nm_b = B * params->n * params->m * 4u;
    ctrl_ptr_range outs[1] = {{X_out, nm_b}};
    ctrl_ptr_range ins[3] = {
        {A, nn_b}, {B_mat, B_mat != NULL ? mm_b : 0u}, {C_mat, nm_b},
    };
    if (check_cpu_overlaps(outs, 1u, ins, 3u)) return BM_ERR_ARG;

    uint32_t mx_it = 0u;
    double sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_ctrl_cpu_lyapunov_range(A, B_mat, C_mat, X_out, params, 0u,
                                    params->batch, &mx_it, &sum, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = mx_it;
        info->counts[0] = params->batch;
        info->total_value = sum;
        info->aux_value = pk;
        info->output_peak = pk;
        info->output_rms =
            ssq_rms_d((ctrl_ssq){sc, ss}, B * params->n * params->m);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Operation 3: Stage-Wise Riccati-Factorized Receding-Horizon Linear MPC
// ---------------------------------------------------------------------------

static uint32_t solve_mpc_one(
    const float *A_in, const float *B_in, const float *c_in, const float *Q_in,
    const float *R_in, const float *Qf_in, const float *q_in, const float *r_in,
    const float *qf_in, const float *x0_in, const float *xmin_in,
    const float *xmax_in, const float *umin_in, const float *umax_in,
    float *X_out, float *U_out, float *cost_out, uint32_t *iters_out,
    const bm_ctrl_mpc_params *params, float *ws, uint32_t *iters_used_out)
{
    const uint32_t T = params->horizon;
    const uint32_t n = params->n;
    const uint32_t m = params->m;
    const uint32_t nn = n * n, nm = n * m, mm = m * m;
    const uint32_t max_it = params->max_iters == 0u ? 100u : params->max_iters;
    const float alpha = params->alpha == 0.0f ? 1.6f : params->alpha;
    const float eps_abs = params->eps_abs == 0.0f ? 1.0e-5f : params->eps_abs;
    const float eps_rel = params->eps_rel == 0.0f ? 1.0e-5f : params->eps_rel;

    // 1. Validate finiteness FIRST across all active inputs (NONFINITE > RANGE)
    int nf = 0;
    vec_max_abs(A_in, nn, &nf);
    vec_max_abs(B_in, nm, &nf);
    float sQ = vec_max_abs(Q_in, nn, &nf);
    float sR = vec_max_abs(R_in, mm, &nf);
    if (Qf_in != NULL) vec_max_abs(Qf_in, nn, &nf);
    if (c_in != NULL) vec_max_abs(c_in, (size_t)T * n, &nf);
    if (q_in != NULL) vec_max_abs(q_in, (size_t)T * n, &nf);
    if (r_in != NULL) vec_max_abs(r_in, (size_t)T * m, &nf);
    if (qf_in != NULL) vec_max_abs(qf_in, n, &nf);
    vec_max_abs(x0_in, n, &nf);
    if (xmin_in != NULL) vec_max_abs(xmin_in, n, &nf);
    if (xmax_in != NULL) vec_max_abs(xmax_in, n, &nf);
    if (umin_in != NULL) vec_max_abs(umin_in, m, &nf);
    if (umax_in != NULL) vec_max_abs(umax_in, m, &nf);
    if (nf) return CTRL_ST_NONFINITE;

    // 2. Validate Q/Qf PSD, R SPD, and box bound ordering
    float Qs[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Qfs[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Rs[BM_CTRL_MAX_M * BM_CTRL_MAX_M];
    uint32_t st = validate_sym_mat(Q_in, n, 0, Qs, NULL);
    if (st != 0u) return st;
    if (Qf_in != NULL) {
        st = validate_sym_mat(Qf_in, n, 0, Qfs, NULL);
        if (st != 0u) return st;
    } else {
        memcpy(Qfs, Qs, (size_t)nn * sizeof(float));
    }
    st = validate_sym_mat(R_in, m, 1, Rs, NULL);
    if (st != 0u) return st;

    if (xmin_in != NULL && xmax_in != NULL) {
        for (uint32_t i = 0u; i < n; i++) {
            if (xmin_in[i] > xmax_in[i]) return CTRL_ST_RANGE;
        }
    }
    if (umin_in != NULL && umax_in != NULL) {
        for (uint32_t j = 0u; j < m; j++) {
            if (umin_in[j] > umax_in[j]) return CTRL_ST_RANGE;
        }
    }

    const int has_x_bnd = (xmin_in != NULL || xmax_in != NULL);
    const int has_u_bnd = (umin_in != NULL || umax_in != NULL);
    const int constrained = has_x_bnd || has_u_bnd;

    float rho = params->rho;
    if (rho == 0.0f) {
        float sc = sQ > 0.0f ? (sqrtf(sQ) * sqrtf(sR)) : sR;
        if (sc < 1.0e-2f) sc = 1.0e-2f;
        if (sc > 1.0e3f) sc = 1.0e3f;
        rho = sc;
    }
    const float rho_x = has_x_bnd ? rho : 0.0f;
    const float rho_u = has_u_bnd ? rho : 0.0f;

    // Workspace layout (sized for T stages):
    //   K_all:  T * m * n
    //   L_all:  T * m * m
    //   Pc_all: T * n
    //   d_all:  T * m
    //   zx:     (T+1) * n
    //   yx:     (T+1) * n
    //   zu:     T * m
    //   yu:     T * m
    float *K_all = ws;
    float *L_all = K_all + (size_t)T * nm;
    float *Pc_all = L_all + (size_t)T * mm;
    float *d_all = Pc_all + (size_t)T * n;
    float *zx = d_all + (size_t)T * m;
    float *yx = zx + (size_t)(T + 1u) * n;
    float *zu = yx + (size_t)(T + 1u) * n;
    float *yu = zu + (size_t)T * m;

    // 3. ONCE-PER-SOLVE Backward Riccati Matrix Factorization
    float P[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float PA[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float PB[BM_CTRL_MAX_N * BM_CTRL_MAX_M];
    float Mk[BM_CTRL_MAX_M * BM_CTRL_MAX_N];
    float Sk[BM_CTRL_MAX_M * BM_CTRL_MAX_M];
    float tmp[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float y_m[BM_CTRL_MAX_M * BM_CTRL_MAX_N];

    memcpy(P, Qfs, (size_t)nn * sizeof(float));
    if (rho_x > 0.0f) {
        for (uint32_t i = 0u; i < n; i++) P[(size_t)i * n + i] += rho_x;
    }

    for (int k = (int)T - 1; k >= 0; k--) {
        float *Lk = L_all + (size_t)k * mm;
        float *Kk = K_all + (size_t)k * nm;
        float *Pck = Pc_all + (size_t)k * n;

        if (c_in != NULL) {
            const float *ck = c_in + (size_t)k * n;
            for (uint32_t i = 0u; i < n; i++) {
                float s = 0.0f;
                for (uint32_t j = 0u; j < n; j++) {
                    s = fmaf(P[(size_t)i * n + j], ck[j], s);
                }
                Pck[i] = s;
            }
        } else {
            memset(Pck, 0, (size_t)n * sizeof(float));
        }

        neon_gemm_nn(n, m, n, P, n, B_in, m, PB, m);
        neon_gemm_tn(m, m, n, B_in, m, PB, m, Sk, m);
        for (uint32_t i = 0u; i < mm; i++) Sk[i] += Rs[i];
        if (rho_u > 0.0f) {
            for (uint32_t i = 0u; i < m; i++) Sk[(size_t)i * m + i] += rho_u;
        }
        mat_symmetrize(Sk, m);
        if (!chol_factor_f32(Sk, Lk, m)) return CTRL_ST_RANGE;

        neon_gemm_nn(n, n, n, P, n, A_in, n, PA, n);
        neon_gemm_tn(m, n, n, B_in, m, PA, n, Mk, n);
        trsm_lower_f32(Lk, Mk, y_m, m, n);
        trsm_lower_t_f32(Lk, y_m, Kk, m, n);

        // P_k = Q_tilde_k + A^T * PA - Mk^T * Kk
        neon_gemm_tn(n, n, n, A_in, n, PA, n, P, n);
        neon_gemm_tn(n, n, m, Mk, n, Kk, n, tmp, n);
        for (uint32_t i = 0u; i < nn; i++) P[i] = Qs[i] + P[i] - tmp[i];
        if (k > 0 && rho_x > 0.0f) {
            for (uint32_t i = 0u; i < n; i++) P[(size_t)i * n + i] += rho_x;
        }
        mat_symmetrize(P, n);
    }

    if (constrained) {
        memset(zx, 0, (size_t)(T + 1u) * n * sizeof(float));
        memset(yx, 0, (size_t)(T + 1u) * n * sizeof(float));
        memset(zu, 0, (size_t)T * m * sizeof(float));
        memset(yu, 0, (size_t)T * m * sizeof(float));
    }

    // 4. Stage-Wise ADMM Loop (1 exact pass when unconstrained)
    uint32_t it_used = 0u;
    const uint32_t n_loop = constrained ? max_it : 1u;
    float pk_vec[BM_CTRL_MAX_N];
    float vk_vec[BM_CTRL_MAX_N];
    float wk_vec[BM_CTRL_MAX_M];
    float yv_vec[BM_CTRL_MAX_M];

    for (uint32_t it = 0u; it < n_loop; it++) {
        it_used = it + 1u;
        // Backward linear pass: p_T = qf - rho_x * (zx_T - yx_T)
        const float *zxT = zx + (size_t)T * n;
        const float *yxT = yx + (size_t)T * n;
        for (uint32_t i = 0u; i < n; i++) {
            float qfi = qf_in != NULL ? qf_in[i] : 0.0f;
            pk_vec[i] = has_x_bnd ? fmaf(-rho_x, zxT[i] - yxT[i], qfi) : qfi;
        }
        for (int k = (int)T - 1; k >= 0; k--) {
            const float *Lk = L_all + (size_t)k * mm;
            const float *Kk = K_all + (size_t)k * nm;
            const float *Pck = Pc_all + (size_t)k * n;
            float *dk = d_all + (size_t)k * m;
            uint32_t ii = 0u;
            for (; ii + 4u <= n; ii += 4u) {
                vst1q_f32(vk_vec + ii,
                          vaddq_f32(vld1q_f32(pk_vec + ii), vld1q_f32(Pck + ii)));
            }
            for (; ii < n; ii++) vk_vec[ii] = pk_vec[ii] + Pck[ii];
            const float *rk = r_in != NULL ? (r_in + (size_t)k * m) : NULL;
            const float *zuk = zu + (size_t)k * m;
            const float *yuk = yu + (size_t)k * m;
            for (uint32_t j = 0u; j < m; j++) {
                float rj = rk != NULL ? rk[j] : 0.0f;
                wk_vec[j] = has_u_bnd ? fmaf(-rho_u, zuk[j] - yuk[j], rj) : rj;
            }
            for (uint32_t i = 0u; i < n; i++) {
                const float *bi = B_in + (size_t)i * m;
                float vi = vk_vec[i];
                uint32_t j = 0u;
                float32x4_t vv = vdupq_n_f32(vi);
                for (; j + 4u <= m; j += 4u) {
                    vst1q_f32(wk_vec + j,
                              vfmaq_f32(vld1q_f32(wk_vec + j), vv, vld1q_f32(bi + j)));
                }
                for (; j < m; j++) wk_vec[j] = fmaf(bi[j], vi, wk_vec[j]);
            }
            trsv_lower_f32(Lk, wk_vec, yv_vec, m);
            trsv_lower_t_f32(Lk, yv_vec, dk, m);

            if (k > 0) {
                const float *qk = q_in != NULL ? (q_in + (size_t)k * n) : NULL;
                const float *zxk = zx + (size_t)k * n;
                const float *yxk = yx + (size_t)k * n;
                for (uint32_t i = 0u; i < n; i++) {
                    float qi = qk != NULL ? qk[i] : 0.0f;
                    pk_vec[i] = has_x_bnd ? fmaf(-rho_x, zxk[i] - yxk[i], qi) : qi;
                }
                // Contiguous row-wise NEON: pk += A^T * vk - Kk^T * wk
                for (uint32_t l = 0u; l < n; l++) {
                    const float *al = A_in + (size_t)l * n;
                    float vl = vk_vec[l];
                    float32x4_t vvl = vdupq_n_f32(vl);
                    uint32_t i = 0u;
                    for (; i + 4u <= n; i += 4u) {
                        vst1q_f32(pk_vec + i,
                                  vfmaq_f32(vld1q_f32(pk_vec + i), vvl, vld1q_f32(al + i)));
                    }
                    for (; i < n; i++) pk_vec[i] = fmaf(al[i], vl, pk_vec[i]);
                }
                for (uint32_t j = 0u; j < m; j++) {
                    const float *kj = Kk + (size_t)j * n;
                    float nw = -wk_vec[j];
                    float32x4_t vnw = vdupq_n_f32(nw);
                    uint32_t i = 0u;
                    for (; i + 4u <= n; i += 4u) {
                        vst1q_f32(pk_vec + i,
                                  vfmaq_f32(vld1q_f32(pk_vec + i), vnw, vld1q_f32(kj + i)));
                    }
                    for (; i < n; i++) pk_vec[i] = fmaf(nw, kj[i], pk_vec[i]);
                }
            }
        }

        // Exact forward dynamics rollout: x_0 = x0_in, x_{k+1} = A x_k + B u_k + c_k
        memcpy(X_out, x0_in, (size_t)n * sizeof(float));
        for (uint32_t k = 0u; k < T; k++) {
            const float *xk = X_out + (size_t)k * n;
            float *xnext = X_out + (size_t)(k + 1u) * n;
            float *uk = U_out + (size_t)k * m;
            const float *Kk = K_all + (size_t)k * nm;
            const float *dk = d_all + (size_t)k * m;
            const float *ck = c_in != NULL ? (c_in + (size_t)k * n) : NULL;
            for (uint32_t j = 0u; j < m; j++) {
                const float *kj = Kk + (size_t)j * n;
                float32x4_t acc = vdupq_n_f32(0.0f);
                uint32_t i = 0u;
                for (; i + 4u <= n; i += 4u) {
                    acc = vfmaq_f32(acc, vld1q_f32(kj + i), vld1q_f32(xk + i));
                }
                float s = -dk[j] - vaddvq_f32(acc);
                for (; i < n; i++) s = fmaf(-kj[i], xk[i], s);
                if (!isfinite(s)) return CTRL_ST_NONFINITE;
                uk[j] = s;
            }
            for (uint32_t i = 0u; i < n; i++) {
                const float *ai = A_in + (size_t)i * n;
                const float *bi = B_in + (size_t)i * m;
                float32x4_t acc = vdupq_n_f32(0.0f);
                uint32_t l = 0u;
                for (; l + 4u <= n; l += 4u) {
                    acc = vfmaq_f32(acc, vld1q_f32(ai + l), vld1q_f32(xk + l));
                }
                float s = (ck != NULL ? ck[i] : 0.0f) + vaddvq_f32(acc);
                for (; l < n; l++) s = fmaf(ai[l], xk[l], s);
                for (uint32_t j = 0u; j < m; j++) s = fmaf(bi[j], uk[j], s);
                if (!isfinite(s)) return CTRL_ST_NONFINITE;
                xnext[i] = s;
            }
        }

        if (!constrained) break;

        // Box projection & dual update with over-relaxation alpha
        float r_p = 0.0f, r_d = 0.0f, nrm_x = 0.0f, nrm_z = 0.0f, nrm_y = 0.0f;
        if (has_u_bnd) {
            for (uint32_t k = 0u; k < T; k++) {
                const float *uk = U_out + (size_t)k * m;
                float *zuk = zu + (size_t)k * m;
                float *yuk = yu + (size_t)k * m;
                for (uint32_t j = 0u; j < m; j++) {
                    float uval = uk[j], zold = zuk[j];
                    float uhat = fmaf(alpha, uval, (1.0f - alpha) * zold);
                    float znew = uhat + yuk[j];
                    if (umin_in != NULL && znew < umin_in[j]) znew = umin_in[j];
                    if (umax_in != NULL && znew > umax_in[j]) znew = umax_in[j];
                    yuk[j] += uhat - znew;
                    zuk[j] = znew;
                    float dp = fabsf(uval - znew);
                    float dd = rho_u * fabsf(znew - zold);
                    if (dp > r_p) r_p = dp;
                    if (dd > r_d) r_d = dd;
                    if (fabsf(uval) > nrm_x) nrm_x = fabsf(uval);
                    if (fabsf(znew) > nrm_z) nrm_z = fabsf(znew);
                    float ry = rho_u * fabsf(yuk[j]);
                    if (ry > nrm_y) nrm_y = ry;
                }
            }
        }
        if (has_x_bnd) {
            for (uint32_t k = 1u; k <= T; k++) {
                const float *xk = X_out + (size_t)k * n;
                float *zxk = zx + (size_t)k * n;
                float *yxk = yx + (size_t)k * n;
                for (uint32_t i = 0u; i < n; i++) {
                    float xval = xk[i], zold = zxk[i];
                    float xhat = fmaf(alpha, xval, (1.0f - alpha) * zold);
                    float znew = xhat + yxk[i];
                    if (xmin_in != NULL && znew < xmin_in[i]) znew = xmin_in[i];
                    if (xmax_in != NULL && znew > xmax_in[i]) znew = xmax_in[i];
                    yxk[i] += xhat - znew;
                    zxk[i] = znew;
                    float dp = fabsf(xval - znew);
                    float dd = rho_x * fabsf(znew - zold);
                    if (dp > r_p) r_p = dp;
                    if (dd > r_d) r_d = dd;
                    if (fabsf(xval) > nrm_x) nrm_x = fabsf(xval);
                    if (fabsf(znew) > nrm_z) nrm_z = fabsf(znew);
                    float ry = rho_x * fabsf(yxk[i]);
                    if (ry > nrm_y) nrm_y = ry;
                }
            }
        }
        float p_lim = eps_abs + eps_rel * (nrm_x > nrm_z ? nrm_x : nrm_z);
        float d_lim = eps_abs + eps_rel * nrm_y;
        if (r_p <= p_lim && r_d <= d_lim) break;
    }

    if (iters_out != NULL) *iters_out = it_used;
    if (iters_used_out != NULL) *iters_used_out = it_used;
    if (cost_out != NULL) {
        double cost = 0.0;
        for (uint32_t k = 0u; k < T; k++) {
            const float *xk = X_out + (size_t)k * n;
            const float *uk = U_out + (size_t)k * m;
            const float *qk = q_in != NULL ? (q_in + (size_t)k * n) : NULL;
            const float *rk = r_in != NULL ? (r_in + (size_t)k * m) : NULL;
            for (uint32_t i = 0u; i < n; i++) {
                double s = 0.0;
                for (uint32_t j = 0u; j < n; j++) {
                    s += (double)Qs[(size_t)i * n + j] * (double)xk[j];
                }
                cost += 0.5 * (double)xk[i] * s;
                if (qk != NULL) cost += (double)qk[i] * (double)xk[i];
            }
            for (uint32_t i = 0u; i < m; i++) {
                double s = 0.0;
                for (uint32_t j = 0u; j < m; j++) {
                    s += (double)Rs[(size_t)i * m + j] * (double)uk[j];
                }
                cost += 0.5 * (double)uk[i] * s;
                if (rk != NULL) cost += (double)rk[i] * (double)uk[i];
            }
        }
        const float *xT = X_out + (size_t)T * n;
        for (uint32_t i = 0u; i < n; i++) {
            double s = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                s += (double)Qfs[(size_t)i * n + j] * (double)xT[j];
            }
            cost += 0.5 * (double)xT[i] * s;
            if (qf_in != NULL) cost += (double)qf_in[i] * (double)xT[i];
        }
        if (!isfinite((float)cost)) return CTRL_ST_NONFINITE;
        *cost_out = (float)cost;
    }
    return 0u;
}

typedef struct mpc_job {
    const float *A, *B, *c_drift, *Q, *R, *Qf, *q_lin, *r_lin, *qf_lin, *x0;
    const float *x_min, *x_max, *u_min, *u_max;
    float *X_out, *U_out, *cost_out;
    uint32_t *iters_out;
    const bm_ctrl_mpc_params *p;
    uint32_t b0, b1, nt;
    _Atomic uint32_t status_flags;
    _Atomic uint32_t max_iters;
    double part_sum[BM_CTRL_MAX_THREADS];
    ctrl_ssq part_ssq[BM_CTRL_MAX_THREADS];
    double part_peak[BM_CTRL_MAX_THREADS];
} mpc_job;

static void mpc_worker(void *vctx, uint32_t tid)
{
    mpc_job *j = (mpc_job *)vctx;
    uint32_t tot = j->b1 - j->b0;
    uint32_t s = j->b0 + (uint32_t)(((uint64_t)tot * tid) / j->nt);
    uint32_t e = j->b0 + (uint32_t)(((uint64_t)tot * (tid + 1u)) / j->nt);
    const uint32_t T = j->p->horizon, n = j->p->n, m = j->p->m;
    const size_t nn = (size_t)n * n, nm = (size_t)n * m, mm = (size_t)m * m;
    const size_t tn = (size_t)T * n, tm = (size_t)T * m;
    const size_t x_sz = (size_t)(T + 1u) * n;

    size_t ws_floats = (size_t)T * (nm + mm + n + 3u * m) + 2u * x_sz;
    int slot = -1;
    float *ws = (float *)ctrl_scratch_alloc(ws_floats * sizeof(float), &slot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&j->status_flags, CTRL_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }

    uint32_t fl = 0u, mx_it = 0u;
    double psum = 0.0, ppk = 0.0;
    ctrl_ssq pssq = {0.0, 0.0};
    for (uint32_t b = s; b < e; b++) {
        uint32_t it_b = 0u;
        float *xd = j->X_out + (size_t)b * x_sz;
        float *ud = j->U_out + (size_t)b * tm;
        float *cd = j->cost_out != NULL ? (j->cost_out + b) : NULL;
        uint32_t *id = j->iters_out != NULL ? (j->iters_out + b) : NULL;
        uint32_t f = solve_mpc_one(
            j->A + (size_t)b * nn, j->B + (size_t)b * nm,
            j->c_drift != NULL ? (j->c_drift + (size_t)b * tn) : NULL,
            j->Q + (size_t)b * nn, j->R + (size_t)b * mm,
            j->Qf != NULL ? (j->Qf + (size_t)b * nn) : NULL,
            j->q_lin != NULL ? (j->q_lin + (size_t)b * tn) : NULL,
            j->r_lin != NULL ? (j->r_lin + (size_t)b * tm) : NULL,
            j->qf_lin != NULL ? (j->qf_lin + (size_t)b * n) : NULL,
            j->x0 + (size_t)b * n,
            j->x_min != NULL ? (j->x_min + (size_t)b * n) : NULL,
            j->x_max != NULL ? (j->x_max + (size_t)b * n) : NULL,
            j->u_min != NULL ? (j->u_min + (size_t)b * m) : NULL,
            j->u_max != NULL ? (j->u_max + (size_t)b * m) : NULL,
            xd, ud, cd, id, j->p, ws, &it_b);
        if (f != 0u) {
            fl |= f;
            continue;
        }
        if (it_b > mx_it) mx_it = it_b;
        for (size_t i = 0u; i < tm; i++) {
            double v = (double)ud[i];
            psum += v;
            double av = fabs(v);
            if (av > ppk) ppk = av;
            pssq = ssq_add_d(pssq, v);
        }
    }
    ctrl_scratch_free(ws, slot);
    atomic_fetch_or_explicit(&j->status_flags, fl, memory_order_relaxed);
    uint32_t cur = atomic_load_explicit(&j->max_iters, memory_order_relaxed);
    while (mx_it > cur && !atomic_compare_exchange_weak_explicit(
                              &j->max_iters, &cur, mx_it, memory_order_relaxed,
                              memory_order_relaxed)) {
    }
    j->part_sum[tid] = psum;
    j->part_ssq[tid] = pssq;
    j->part_peak[tid] = ppk;
}

CTRL_HIDDEN bm_status bm_ctrl_cpu_mpc_range(
    const float *A, const float *B_mat, const float *c_drift, const float *Q,
    const float *R, const float *Qf, const float *q_lin, const float *r_lin,
    const float *qf_lin, const float *x0, const float *x_min,
    const float *x_max, const float *u_min, const float *u_max, float *X_out,
    float *U_out, float *cost_out, uint32_t *iters_out,
    const bm_ctrl_mpc_params *params, uint32_t b0, uint32_t b1,
    uint32_t *max_it_out, double *sum_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    if (b1 <= b0) {
        if (max_it_out) *max_it_out = 0u;
        if (sum_out) *sum_out = 0.0;
        if (ssq_sc_out) *ssq_sc_out = 0.0;
        if (ssq_ss_out) *ssq_ss_out = 0.0;
        if (peak_out) *peak_out = 0.0;
        return BM_OK;
    }
    mpc_job job;
    memset(&job, 0, sizeof job);
    job.A = A; job.B = B_mat; job.c_drift = c_drift;
    job.Q = Q; job.R = R; job.Qf = Qf;
    job.q_lin = q_lin; job.r_lin = r_lin; job.qf_lin = qf_lin;
    job.x0 = x0; job.x_min = x_min; job.x_max = x_max;
    job.u_min = u_min; job.u_max = u_max;
    job.X_out = X_out; job.U_out = U_out;
    job.cost_out = cost_out; job.iters_out = iters_out;
    job.p = params; job.b0 = b0; job.b1 = b1;
    job.nt = resolve_threads(params->threads, b1 - b0, 1u);
    if (job.nt == 1u) mpc_worker(&job, 0u);
    else bm_sme_pool_run(mpc_worker, &job, job.nt);

    uint32_t fl = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);
    double sum = 0.0, pk = 0.0;
    ctrl_ssq ssq = {0.0, 0.0};
    for (uint32_t t = 0u; t < job.nt; t++) {
        sum += job.part_sum[t];
        if (job.part_peak[t] > pk) pk = job.part_peak[t];
        ssq = ssq_merge_d(ssq, job.part_ssq[t]);
    }
    if (max_it_out) *max_it_out = atomic_load_explicit(&job.max_iters, memory_order_relaxed);
    if (sum_out) *sum_out = sum;
    if (ssq_sc_out) *ssq_sc_out = ssq.sc;
    if (ssq_ss_out) *ssq_ss_out = ssq.ss;
    if (peak_out) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_ctrl_mpc_solve_f32(
    const float *A, const float *B_mat, const float *c_drift, const float *Q,
    const float *R, const float *Qf, const float *q_lin, const float *r_lin,
    const float *qf_lin, const float *x0, const float *x_min,
    const float *x_max, const float *u_min, const float *u_max, float *X_out,
    float *U_out, float *cost_out, uint32_t *iters_out,
    const bm_ctrl_mpc_params *params, bm_ctrl_info *info)
{
    bm_status st = bm_ctrl_mpc_params_check(params);
    if (st != BM_OK) return st;
    if (A == NULL || B_mat == NULL || Q == NULL || R == NULL || x0 == NULL ||
        X_out == NULL || U_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = params->batch, T = params->horizon;
    const size_t n = params->n, m = params->m;
    const size_t nn_b = B * n * n * 4u, nm_b = B * n * m * 4u;
    const size_t mm_b = B * m * m * 4u, tn_b = B * T * n * 4u;
    const size_t tm_b = B * T * m * 4u, bn_b = B * n * 4u, bm_b = B * m * 4u;
    const size_t xo_b = B * (T + 1u) * n * 4u;

    ctrl_ptr_range outs[4] = {
        {X_out, xo_b},
        {U_out, tm_b},
        {cost_out, cost_out != NULL ? B * 4u : 0u},
        {iters_out, iters_out != NULL ? B * 4u : 0u},
    };
    ctrl_ptr_range ins[14] = {
        {A, nn_b},
        {B_mat, nm_b},
        {c_drift, c_drift != NULL ? tn_b : 0u},
        {Q, nn_b},
        {R, mm_b},
        {Qf, Qf != NULL ? nn_b : 0u},
        {q_lin, q_lin != NULL ? tn_b : 0u},
        {r_lin, r_lin != NULL ? tm_b : 0u},
        {qf_lin, qf_lin != NULL ? bn_b : 0u},
        {x0, bn_b},
        {x_min, x_min != NULL ? bn_b : 0u},
        {x_max, x_max != NULL ? bn_b : 0u},
        {u_min, u_min != NULL ? bm_b : 0u},
        {u_max, u_max != NULL ? bm_b : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 14u)) return BM_ERR_ARG;

    uint32_t mx_it = 0u;
    double sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_ctrl_cpu_mpc_range(A, B_mat, c_drift, Q, R, Qf, q_lin, r_lin,
                               qf_lin, x0, x_min, x_max, u_min, u_max, X_out,
                               U_out, cost_out, iters_out, params, 0u,
                               params->batch, &mx_it, &sum, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = mx_it;
        info->counts[0] = params->batch;
        info->total_value = sum;
        info->aux_value = pk;
        info->output_peak = pk;
        info->output_rms = ssq_rms_d((ctrl_ssq){sc, ss}, B * T * m);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Operation 4: Batched Balanced Truncation Model Order Reduction (MOR)
// ---------------------------------------------------------------------------

static uint32_t solve_balred_one(const float *A_in, const float *B_in,
                                 const float *C_in, float *Ar_out,
                                 float *Br_out, float *Cr_out, float *hsv_out,
                                 const bm_ctrl_balred_params *params,
                                 uint32_t *iters_used_out)
{
    const uint32_t n = params->n;
    const uint32_t p = params->p;
    const uint32_t q = params->q;
    const uint32_t r = params->r;
    const uint32_t nn = n * n;

    int nf = 0;
    vec_max_abs(A_in, nn, &nf);
    vec_max_abs(B_in, (size_t)n * p, &nf);
    vec_max_abs(C_in, (size_t)q * n, &nf);
    if (nf) return CTRL_ST_NONFINITE;

    // 1. Form Qc = B * B^T and Qo = C^T * C
    float Qc[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Qo[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float At[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Wc[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Wo[BM_CTRL_MAX_N * BM_CTRL_MAX_N];

    neon_gemm_nt(n, n, p, B_in, p, B_in, p, Qc, n);
    mat_symmetrize(Qc, n);
    neon_gemm_tn(n, n, q, C_in, n, C_in, n, Qo, n);
    mat_symmetrize(Qo, n);
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            At[(size_t)i * n + j] = A_in[(size_t)j * n + i];
        }
    }

    bm_ctrl_lyap_params lp = bm_ctrl_lyap_params_default(
        1u, n, n,
        params->kind == BM_CTRL_TIME_DISCRETE ? BM_CTRL_LYAP_DISCRETE
                                              : BM_CTRL_LYAP_CONTINUOUS);
    lp.max_iters = params->max_iters;
    lp.tol = params->tol;

    uint32_t it_c = 0u, it_o = 0u;
    uint32_t st = solve_lyap_one(A_in, NULL, Qc, Wc, &lp, &it_c);
    if (st != 0u) return st;
    st = solve_lyap_one(At, NULL, Qo, Wo, &lp, &it_o);
    if (st != 0u) return st;
    mat_symmetrize(Wc, n);
    mat_symmetrize(Wo, n);

    // 2. Square-root PSD factors Wc = Lc * Lc^T, Wo = Lo * Lo^T
    float Lc[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Lo[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    if (!psd_sqrt_factor_f32(Wc, Lc, n)) return CTRL_ST_RANGE;
    if (!psd_sqrt_factor_f32(Wo, Lo, n)) return CTRL_ST_RANGE;

    // 3. SVD of Z = Lo^T * Lc = U * diag(sigma) * V^T
    float Z[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float U[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float V[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float sig[BM_CTRL_MAX_N];
    neon_gemm_tn(n, n, n, Lo, n, Lc, n, Z, n);
    if (!onesided_jacobi_svd_f32(Z, U, sig, V, n)) return CTRL_ST_RANGE;
    if (hsv_out != NULL) memcpy(hsv_out, sig, (size_t)n * sizeof(float));

    // Must have positive Hankel singular values for kept modes 0..r-1
    float s0 = sig[0];
    if (!(s0 > 0.0f) || !(sig[r - 1u] > 1.0e-12f * s0)) return CTRL_ST_RANGE;

    // 4. Balancing transformations:
    //    TL (r x n) = Sigma_r^{-1/2} * U_r^T * Lo^T
    //    TR (n x r) = Lc * V_r * Sigma_r^{-1/2}
    float UrT[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Vr[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float TL[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float TR[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float tmp[BM_CTRL_MAX_N * BM_CTRL_MAX_N];

    for (uint32_t k = 0u; k < r; k++) {
        float sr = sqrtf(sig[k]);
        for (uint32_t i = 0u; i < n; i++) {
            UrT[(size_t)k * n + i] = U[(size_t)i * n + k] / sr;
            Vr[(size_t)i * r + k] = V[(size_t)i * n + k] / sr;
        }
    }
    neon_gemm_nt(r, n, n, UrT, n, Lo, n, TL, n);
    neon_gemm_nn(n, r, n, Lc, n, Vr, r, TR, r);

    // 5. Reduced realization: Ar = TL * A * TR, Br = TL * B, Cr = C * TR
    neon_gemm_nn(r, n, n, TL, n, A_in, n, tmp, n);
    neon_gemm_nn(r, r, n, tmp, n, TR, r, Ar_out, r);
    neon_gemm_nn(r, p, n, TL, n, B_in, p, Br_out, p);
    neon_gemm_nn(q, r, n, C_in, n, TR, r, Cr_out, r);

    for (uint32_t i = 0u; i < r * r; i++)
        if (!isfinite(Ar_out[i])) return CTRL_ST_NONFINITE;
    for (uint32_t i = 0u; i < r * p; i++)
        if (!isfinite(Br_out[i])) return CTRL_ST_NONFINITE;
    for (uint32_t i = 0u; i < q * r; i++)
        if (!isfinite(Cr_out[i])) return CTRL_ST_NONFINITE;

    if (iters_used_out) *iters_used_out = it_c > it_o ? it_c : it_o;
    return 0u;
}

typedef struct balred_job {
    const float *A, *B, *C;
    float *Ar, *Br, *Cr, *hsv;
    const bm_ctrl_balred_params *p;
    uint32_t b0, b1, nt;
    _Atomic uint32_t status_flags;
    _Atomic uint32_t max_iters;
    double part_sum[BM_CTRL_MAX_THREADS];
    ctrl_ssq part_ssq[BM_CTRL_MAX_THREADS];
    double part_peak[BM_CTRL_MAX_THREADS];
} balred_job;

static void balred_worker(void *vctx, uint32_t tid)
{
    balred_job *j = (balred_job *)vctx;
    uint32_t tot = j->b1 - j->b0;
    uint32_t s = j->b0 + (uint32_t)(((uint64_t)tot * tid) / j->nt);
    uint32_t e = j->b0 + (uint32_t)(((uint64_t)tot * (tid + 1u)) / j->nt);
    const size_t n = j->p->n, p = j->p->p, q = j->p->q, r = j->p->r;
    uint32_t fl = 0u, mx_it = 0u;
    double psum = 0.0, ppk = 0.0;
    ctrl_ssq pssq = {0.0, 0.0};

    for (uint32_t b = s; b < e; b++) {
        uint32_t it_b = 0u;
        float *ar = j->Ar + (size_t)b * r * r;
        float *br = j->Br + (size_t)b * r * p;
        float *cr = j->Cr + (size_t)b * q * r;
        float *hs = j->hsv != NULL ? (j->hsv + (size_t)b * n) : NULL;
        uint32_t f = solve_balred_one(j->A + (size_t)b * n * n,
                                      j->B + (size_t)b * n * p,
                                      j->C + (size_t)b * q * n, ar, br, cr, hs,
                                      j->p, &it_b);
        if (f != 0u) {
            fl |= f;
            continue;
        }
        if (it_b > mx_it) mx_it = it_b;
        for (size_t i = 0u; i < r * r; i++) {
            double v = (double)ar[i];
            psum += v;
            double av = fabs(v);
            if (av > ppk) ppk = av;
            pssq = ssq_add_d(pssq, v);
        }
    }
    atomic_fetch_or_explicit(&j->status_flags, fl, memory_order_relaxed);
    uint32_t cur = atomic_load_explicit(&j->max_iters, memory_order_relaxed);
    while (mx_it > cur && !atomic_compare_exchange_weak_explicit(
                              &j->max_iters, &cur, mx_it, memory_order_relaxed,
                              memory_order_relaxed)) {
    }
    j->part_sum[tid] = psum;
    j->part_ssq[tid] = pssq;
    j->part_peak[tid] = ppk;
}

CTRL_HIDDEN bm_status bm_ctrl_cpu_balred_range(
    const float *A, const float *B_mat, const float *C_mat, float *Ar_out,
    float *Br_out, float *Cr_out, float *hsv_out,
    const bm_ctrl_balred_params *params, uint32_t b0, uint32_t b1,
    uint32_t *max_it_out, double *sum_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    if (b1 <= b0) {
        if (max_it_out) *max_it_out = 0u;
        if (sum_out) *sum_out = 0.0;
        if (ssq_sc_out) *ssq_sc_out = 0.0;
        if (ssq_ss_out) *ssq_ss_out = 0.0;
        if (peak_out) *peak_out = 0.0;
        return BM_OK;
    }
    balred_job job;
    memset(&job, 0, sizeof job);
    job.A = A; job.B = B_mat; job.C = C_mat;
    job.Ar = Ar_out; job.Br = Br_out; job.Cr = Cr_out; job.hsv = hsv_out;
    job.p = params; job.b0 = b0; job.b1 = b1;
    job.nt = resolve_threads(params->threads, b1 - b0, 1u);
    if (job.nt == 1u) balred_worker(&job, 0u);
    else bm_sme_pool_run(balred_worker, &job, job.nt);

    uint32_t fl = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);
    double sum = 0.0, pk = 0.0;
    ctrl_ssq ssq = {0.0, 0.0};
    for (uint32_t t = 0u; t < job.nt; t++) {
        sum += job.part_sum[t];
        if (job.part_peak[t] > pk) pk = job.part_peak[t];
        ssq = ssq_merge_d(ssq, job.part_ssq[t]);
    }
    if (max_it_out) *max_it_out = atomic_load_explicit(&job.max_iters, memory_order_relaxed);
    if (sum_out) *sum_out = sum;
    if (ssq_sc_out) *ssq_sc_out = ssq.sc;
    if (ssq_ss_out) *ssq_ss_out = ssq.ss;
    if (peak_out) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_ctrl_balred_f32(const float *A, const float *B_mat,
                                 const float *C_mat, float *Ar_out,
                                 float *Br_out, float *Cr_out, float *hsv_out,
                                 const bm_ctrl_balred_params *params,
                                 bm_ctrl_info *info)
{
    bm_status st = bm_ctrl_balred_params_check(params);
    if (st != BM_OK) return st;
    if (A == NULL || B_mat == NULL || C_mat == NULL || Ar_out == NULL ||
        Br_out == NULL || Cr_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t B = params->batch;
    const size_t n = params->n, p = params->p, q = params->q, r = params->r;
    ctrl_ptr_range outs[4] = {
        {Ar_out, B * r * r * 4u},
        {Br_out, B * r * p * 4u},
        {Cr_out, B * q * r * 4u},
        {hsv_out, hsv_out != NULL ? B * n * 4u : 0u},
    };
    ctrl_ptr_range ins[3] = {
        {A, B * n * n * 4u},
        {B_mat, B * n * p * 4u},
        {C_mat, B * q * n * 4u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    uint32_t mx_it = 0u;
    double sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_ctrl_cpu_balred_range(A, B_mat, C_mat, Ar_out, Br_out, Cr_out,
                                  hsv_out, params, 0u, params->batch, &mx_it,
                                  &sum, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = mx_it;
        info->counts[0] = params->batch;
        info->total_value = sum;
        info->aux_value = pk;
        info->output_peak = pk;
        info->output_rms = ssq_rms_d((ctrl_ssq){sc, ss}, B * r * r);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Operation 5: Zonotope Reachability & Polytopic Safety Tube Propagation
// ---------------------------------------------------------------------------

// Deterministic Girard order reduction:
// G_in (n x g_in, row-major) -> G_out (n x max_gens, row-major, zero-padded).
// Keeps top (max_gens - n) generators by (||g||_1 - ||g||_inf, ||g||_1, -idx),
// wraps remaining generators into an exact axis-aligned interval-hull box.
static void zonotope_girard_reduce(const float *G_in, uint32_t g_in, uint32_t n,
                                   uint32_t max_gens, float *G_out)
{
    if (g_in <= max_gens) {
        for (uint32_t i = 0u; i < n; i++) {
            float *dst = G_out + (size_t)i * max_gens;
            const float *src = G_in + (size_t)i * g_in;
            memcpy(dst, src, (size_t)g_in * sizeof(float));
            if (g_in < max_gens) {
                memset(dst + g_in, 0, (size_t)(max_gens - g_in) * sizeof(float));
            }
        }
        return;
    }

    float sc[BM_CTRL_MAX_ZONO_GENS + 2u * BM_CTRL_MAX_ZONO_AUX_GENS];
    float l1[BM_CTRL_MAX_ZONO_GENS + 2u * BM_CTRL_MAX_ZONO_AUX_GENS];
    uint32_t idx[BM_CTRL_MAX_ZONO_GENS + 2u * BM_CTRL_MAX_ZONO_AUX_GENS];
    for (uint32_t j = 0u; j < g_in; j++) {
        float s1 = 0.0f, si = 0.0f;
        for (uint32_t i = 0u; i < n; i++) {
            float av = fabsf(G_in[(size_t)i * g_in + j]);
            s1 += av;
            if (av > si) si = av;
        }
        l1[j] = s1;
        sc[j] = s1 - si;
        idx[j] = j;
    }

    const uint32_t keep = max_gens - n;
    // Partial selection of top `keep` columns in exact canonical descending order
    for (uint32_t a = 0u; a < keep; a++) {
        uint32_t best = a;
        float b_sc = sc[idx[a]], b_l1 = l1[idx[a]];
        uint32_t b_id = idx[a];
        for (uint32_t b = a + 1u; b < g_in; b++) {
            uint32_t cid = idx[b];
            float c_sc = sc[cid], c_l1 = l1[cid];
            if (c_sc > b_sc || (c_sc == b_sc && c_l1 > b_l1) ||
                (c_sc == b_sc && c_l1 == b_l1 && cid < b_id)) {
                best = b;
                b_sc = c_sc;
                b_l1 = c_l1;
                b_id = cid;
            }
        }
        if (best != a) {
            uint32_t t = idx[a];
            idx[a] = idx[best];
            idx[best] = t;
        }
    }

    for (uint32_t i = 0u; i < n; i++) {
        float *dst = G_out + (size_t)i * max_gens;
        const float *src = G_in + (size_t)i * g_in;
        for (uint32_t k = 0u; k < keep; k++) dst[k] = src[idx[k]];
        float box_i = 0.0f;
        for (uint32_t k = keep; k < g_in; k++) box_i += fabsf(src[idx[k]]);
        for (uint32_t k = 0u; k < n; k++) dst[keep + k] = (k == i) ? box_i : 0.0f;
    }
}

static uint32_t solve_zonotope_one(
    const float *A_in, const float *B_in, const float *c0_in,
    const float *G0_in, const float *cu_in, const float *Gu_in,
    const float *cw_in, const float *Gw_in, const float *H_in,
    const float *h_in, float *c_out, float *G_out, float *margin_out,
    uint32_t *safe_out, const bm_ctrl_zonotope_params *params, float *G_raw,
    uint32_t *is_safe_out, float *min_margin_out)
{
    const uint32_t T = params->horizon, n = params->n, m = params->m;
    const uint32_t g0 = params->g0, gu = params->gu, gw = params->gw;
    const uint32_t mg = params->max_gens, nh = params->n_halfspaces;

    int nf = 0;
    vec_max_abs(A_in, (size_t)n * n, &nf);
    if (m > 0u) vec_max_abs(B_in, (size_t)n * m, &nf);
    vec_max_abs(c0_in, n, &nf);
    vec_max_abs(G0_in, (size_t)n * g0, &nf);
    if (cu_in != NULL) vec_max_abs(cu_in, m, &nf);
    if (gu > 0u) vec_max_abs(Gu_in, (size_t)m * gu, &nf);
    if (cw_in != NULL) vec_max_abs(cw_in, n, &nf);
    if (gw > 0u) vec_max_abs(Gw_in, (size_t)n * gw, &nf);
    if (nh > 0u) {
        vec_max_abs(H_in, (size_t)nh * n, &nf);
        vec_max_abs(h_in, nh, &nf);
    }
    if (nf) return CTRL_ST_NONFINITE;

    // Precompute affine center offset u_c = B*cu + cw and additive generators
    // G_add = [B*Gu | Gw] (n x (gu + gw))
    float c_add[BM_CTRL_MAX_N];
    for (uint32_t i = 0u; i < n; i++) {
        float s = cw_in != NULL ? cw_in[i] : 0.0f;
        if (m > 0u && cu_in != NULL) {
            for (uint32_t j = 0u; j < m; j++) {
                s = fmaf(B_in[(size_t)i * m + j], cu_in[j], s);
            }
        }
        if (!isfinite(s)) return CTRL_ST_NONFINITE;
        c_add[i] = s;
    }

    const uint32_t g_add = gu + gw;
    float G_add[BM_CTRL_MAX_N * (2u * BM_CTRL_MAX_ZONO_AUX_GENS)];
    if (gu > 0u) {
        float BGu[BM_CTRL_MAX_N * BM_CTRL_MAX_ZONO_AUX_GENS];
        neon_gemm_nn(n, gu, m, B_in, m, Gu_in, gu, BGu, gu);
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < gu; j++) {
                float v = BGu[(size_t)i * gu + j];
                if (!isfinite(v)) return CTRL_ST_NONFINITE;
                G_add[(size_t)i * g_add + j] = v;
            }
        }
    }
    if (gw > 0u) {
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < gw; j++) {
                G_add[(size_t)i * g_add + (gu + j)] = Gw_in[(size_t)i * gw + j];
            }
        }
    }

    // Step k = 0
    memcpy(c_out, c0_in, (size_t)n * sizeof(float));
    zonotope_girard_reduce(G0_in, g0, n, mg, G_out);
    uint32_t g_cur = g0 < mg ? g0 : mg;

    uint32_t safe = 1u;
    float min_m = FLT_MAX;
    for (uint32_t k = 0u; k <= T; k++) {
        const float *ck = c_out + (size_t)k * n;
        const float *Gk = G_out + (size_t)k * n * mg;
        if (nh > 0u) {
            float *mk = margin_out != NULL ? (margin_out + (size_t)k * nh) : NULL;
            for (uint32_t r = 0u; r < nh; r++) {
                const float *hr = H_in + (size_t)r * n;
                float hc = 0.0f;
                for (uint32_t i = 0u; i < n; i++) hc = fmaf(hr[i], ck[i], hc);
                // Vectorized ||G_k^T * hr||_1 across generators j = 0..g_cur-1
                float hG_l1 = 0.0f;
                uint32_t j = 0u;
                for (; j + 4u <= g_cur; j += 4u) {
                    float32x4_t acc = vdupq_n_f32(0.0f);
                    for (uint32_t i = 0u; i < n; i++) {
                        acc = vfmaq_f32(acc, vdupq_n_f32(hr[i]),
                                        vld1q_f32(Gk + (size_t)i * mg + j));
                    }
                    hG_l1 += vaddvq_f32(vabsq_f32(acc));
                }
                for (; j < g_cur; j++) {
                    float d = 0.0f;
                    for (uint32_t i = 0u; i < n; i++) {
                        d = fmaf(hr[i], Gk[(size_t)i * mg + j], d);
                    }
                    hG_l1 += fabsf(d);
                }
                float marg = h_in[r] - (hc + hG_l1);
                if (!isfinite(marg)) return CTRL_ST_NONFINITE;
                if (mk != NULL) mk[r] = marg;
                if (marg < 0.0f) safe = 0u;
                if (marg < min_m) min_m = marg;
            }
        }
        if (k == T) break;

        // Propagate k -> k + 1
        float *c_next = c_out + (size_t)(k + 1u) * n;
        float *G_next = G_out + (size_t)(k + 1u) * n * mg;
        for (uint32_t i = 0u; i < n; i++) {
            float s = c_add[i];
            const float *ai = A_in + (size_t)i * n;
            for (uint32_t l = 0u; l < n; l++) s = fmaf(ai[l], ck[l], s);
            if (!isfinite(s)) return CTRL_ST_NONFINITE;
            c_next[i] = s;
        }
        const uint32_t g_tot = g_cur + g_add;
        // G_raw[:, 0..g_cur-1] = A * G_k[:, 0..g_cur-1]
        neon_gemm_nn(n, g_cur, n, A_in, n, Gk, mg, G_raw, g_tot);
        if (g_add > 0u) {
            for (uint32_t i = 0u; i < n; i++) {
                memcpy(G_raw + (size_t)i * g_tot + g_cur,
                       G_add + (size_t)i * g_add,
                       (size_t)g_add * sizeof(float));
            }
        }
        for (uint32_t i = 0u; i < n * g_tot; i++) {
            if (!isfinite(G_raw[i])) return CTRL_ST_NONFINITE;
        }
        zonotope_girard_reduce(G_raw, g_tot, n, mg, G_next);
        g_cur = g_tot < mg ? g_tot : mg;
    }

    if (safe_out != NULL) *safe_out = safe;
    if (is_safe_out != NULL) *is_safe_out = safe;
    if (min_margin_out != NULL) *min_margin_out = nh > 0u ? min_m : 0.0f;
    return 0u;
}

typedef struct zono_job {
    const float *A, *B, *c0, *G0, *cu, *Gu, *cw, *Gw, *H, *h;
    float *c_out, *G_out, *margin_out;
    uint32_t *safe_out;
    const bm_ctrl_zonotope_params *p;
    uint32_t b0, b1, nt;
    _Atomic uint32_t status_flags;
    _Atomic uint32_t safe_cnt;
    double part_sum[BM_CTRL_MAX_THREADS];
    ctrl_ssq part_ssq[BM_CTRL_MAX_THREADS];
    double part_peak[BM_CTRL_MAX_THREADS];
} zono_job;

static void zono_worker(void *vctx, uint32_t tid)
{
    zono_job *j = (zono_job *)vctx;
    uint32_t tot = j->b1 - j->b0;
    uint32_t s = j->b0 + (uint32_t)(((uint64_t)tot * tid) / j->nt);
    uint32_t e = j->b0 + (uint32_t)(((uint64_t)tot * (tid + 1u)) / j->nt);
    const uint32_t T = j->p->horizon, n = j->p->n, m = j->p->m;
    const uint32_t g0 = j->p->g0, gu = j->p->gu, gw = j->p->gw;
    const uint32_t mg = j->p->max_gens, nh = j->p->n_halfspaces;
    const size_t c_sz = (size_t)(T + 1u) * n;
    const size_t G_sz = (size_t)(T + 1u) * n * mg;
    const size_t m_sz = (size_t)(T + 1u) * nh;

    const size_t raw_floats = (size_t)n * (mg + gu + gw);
    int slot = -1;
    float *G_raw = (float *)ctrl_scratch_alloc(raw_floats * sizeof(float), &slot);
    if (G_raw == NULL) {
        atomic_fetch_or_explicit(&j->status_flags, CTRL_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }

    uint32_t fl = 0u, scnt = 0u;
    double psum = 0.0, ppk = 0.0;
    ctrl_ssq pssq = {0.0, 0.0};
    for (uint32_t b = s; b < e; b++) {
        uint32_t is_sf = 0u;
        float min_m = 0.0f;
        float *cd = j->c_out + (size_t)b * c_sz;
        float *Gd = j->G_out + (size_t)b * G_sz;
        float *md = j->margin_out != NULL ? (j->margin_out + (size_t)b * m_sz) : NULL;
        uint32_t *sd = j->safe_out != NULL ? (j->safe_out + b) : NULL;
        uint32_t f = solve_zonotope_one(
            j->A + (size_t)b * n * n,
            m > 0u ? (j->B + (size_t)b * n * m) : NULL,
            j->c0 + (size_t)b * n, j->G0 + (size_t)b * n * g0,
            j->cu != NULL ? (j->cu + (size_t)b * m) : NULL,
            gu > 0u ? (j->Gu + (size_t)b * m * gu) : NULL,
            j->cw != NULL ? (j->cw + (size_t)b * n) : NULL,
            gw > 0u ? (j->Gw + (size_t)b * n * gw) : NULL,
            nh > 0u ? (j->H + (size_t)b * nh * n) : NULL,
            nh > 0u ? (j->h + (size_t)b * nh) : NULL,
            cd, Gd, md, sd, j->p, G_raw, &is_sf, &min_m);
        if (f != 0u) {
            fl |= f;
            continue;
        }
        if (is_sf) scnt++;
        for (size_t i = 0u; i < c_sz; i++) {
            double v = (double)cd[i];
            psum += v;
            double av = fabs(v);
            if (av > ppk) ppk = av;
            pssq = ssq_add_d(pssq, v);
        }
    }
    ctrl_scratch_free(G_raw, slot);
    atomic_fetch_or_explicit(&j->status_flags, fl, memory_order_relaxed);
    atomic_fetch_add_explicit(&j->safe_cnt, scnt, memory_order_relaxed);
    j->part_sum[tid] = psum;
    j->part_ssq[tid] = pssq;
    j->part_peak[tid] = ppk;
}

CTRL_HIDDEN bm_status bm_ctrl_cpu_zonotope_range(
    const float *A, const float *B_mat, const float *c0, const float *G0,
    const float *cu, const float *Gu, const float *cw, const float *Gw,
    const float *H_mat, const float *h_vec, float *c_out, float *G_out,
    float *margin_out, uint32_t *safe_out,
    const bm_ctrl_zonotope_params *params, uint32_t b0, uint32_t b1,
    uint32_t *safe_cnt_out, double *sum_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out)
{
    if (b1 <= b0) {
        if (safe_cnt_out) *safe_cnt_out = 0u;
        if (sum_out) *sum_out = 0.0;
        if (ssq_sc_out) *ssq_sc_out = 0.0;
        if (ssq_ss_out) *ssq_ss_out = 0.0;
        if (peak_out) *peak_out = 0.0;
        return BM_OK;
    }
    zono_job job;
    memset(&job, 0, sizeof job);
    job.A = A; job.B = B_mat; job.c0 = c0; job.G0 = G0;
    job.cu = cu; job.Gu = Gu; job.cw = cw; job.Gw = Gw;
    job.H = H_mat; job.h = h_vec;
    job.c_out = c_out; job.G_out = G_out;
    job.margin_out = margin_out; job.safe_out = safe_out;
    job.p = params; job.b0 = b0; job.b1 = b1;
    job.nt = resolve_threads(params->threads, b1 - b0, 1u);
    if (job.nt == 1u) zono_worker(&job, 0u);
    else bm_sme_pool_run(zono_worker, &job, job.nt);

    uint32_t fl = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);
    double sum = 0.0, pk = 0.0;
    ctrl_ssq ssq = {0.0, 0.0};
    for (uint32_t t = 0u; t < job.nt; t++) {
        sum += job.part_sum[t];
        if (job.part_peak[t] > pk) pk = job.part_peak[t];
        ssq = ssq_merge_d(ssq, job.part_ssq[t]);
    }
    if (safe_cnt_out) *safe_cnt_out = atomic_load_explicit(&job.safe_cnt, memory_order_relaxed);
    if (sum_out) *sum_out = sum;
    if (ssq_sc_out) *ssq_sc_out = ssq.sc;
    if (ssq_ss_out) *ssq_ss_out = ssq.ss;
    if (peak_out) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_ctrl_zonotope_reach_f32(
    const float *A, const float *B_mat, const float *c0, const float *G0,
    const float *cu, const float *Gu, const float *cw, const float *Gw,
    const float *H_mat, const float *h_vec, float *c_out, float *G_out,
    float *margin_out, uint32_t *safe_out,
    const bm_ctrl_zonotope_params *params, bm_ctrl_info *info)
{
    bm_status st = bm_ctrl_zonotope_params_check(params);
    if (st != BM_OK) return st;
    if (A == NULL || c0 == NULL || G0 == NULL || c_out == NULL || G_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->m > 0u && B_mat == NULL) return BM_ERR_ARG;
    if (params->m == 0u && (B_mat != NULL || cu != NULL || Gu != NULL)) {
        return BM_ERR_ARG;
    }
    if (params->gu > 0u && Gu == NULL) return BM_ERR_ARG;
    if (params->gu == 0u && Gu != NULL) return BM_ERR_ARG;
    if (params->gw > 0u && Gw == NULL) return BM_ERR_ARG;
    if (params->gw == 0u && Gw != NULL) return BM_ERR_ARG;
    if (params->n_halfspaces > 0u && (H_mat == NULL || h_vec == NULL)) {
        return BM_ERR_ARG;
    }
    if (params->n_halfspaces == 0u &&
        (H_mat != NULL || h_vec != NULL || margin_out != NULL ||
         safe_out != NULL)) {
        return BM_ERR_ARG;
    }

    const size_t B = params->batch, T = params->horizon;
    const size_t n = params->n, m = params->m;
    const size_t g0 = params->g0, gu = params->gu, gw = params->gw;
    const size_t mg = params->max_gens, nh = params->n_halfspaces;
    ctrl_ptr_range outs[4] = {
        {c_out, B * (T + 1u) * n * 4u},
        {G_out, B * (T + 1u) * n * mg * 4u},
        {margin_out, margin_out != NULL ? B * (T + 1u) * nh * 4u : 0u},
        {safe_out, safe_out != NULL ? B * 4u : 0u},
    };
    ctrl_ptr_range ins[10] = {
        {A, B * n * n * 4u},
        {B_mat, B_mat != NULL ? B * n * m * 4u : 0u},
        {c0, B * n * 4u},
        {G0, B * n * g0 * 4u},
        {cu, cu != NULL ? B * m * 4u : 0u},
        {Gu, Gu != NULL ? B * m * gu * 4u : 0u},
        {cw, cw != NULL ? B * n * 4u : 0u},
        {Gw, Gw != NULL ? B * n * gw * 4u : 0u},
        {H_mat, H_mat != NULL ? B * nh * n * 4u : 0u},
        {h_vec, h_vec != NULL ? B * nh * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 4u, ins, 10u)) return BM_ERR_ARG;

    uint32_t scnt = 0u;
    double sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_ctrl_cpu_zonotope_range(A, B_mat, c0, G0, cu, Gu, cw, Gw, H_mat,
                                    h_vec, c_out, G_out, margin_out, safe_out,
                                    params, 0u, params->batch, &scnt, &sum, &sc,
                                    &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = params->horizon;
        info->counts[0] = params->batch;
        info->counts[1] = scnt;
        info->total_value = sum;
        info->aux_value = pk;
        info->output_peak = pk;
        info->output_rms = ssq_rms_d((ctrl_ssq){sc, ss}, B * (T + 1u) * n);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Operation 6: Bit-Identical Batched MPPI Stochastic Optimal Control
// Exact 64-slot tree reduction per chunk matching Metal GPU bit-for-bit.
// ---------------------------------------------------------------------------

static inline void mppi_sample_eps(uint32_t batch_id, uint32_t k_idx,
                                   uint32_t iter_step, uint32_t m,
                                   uint32_t seed_lo, uint32_t seed_hi,
                                   float noise_std, const float *E_mat,
                                   float *eps_out)
{
    float z[BM_CTRL_MAX_M];
    for (uint32_t blk = 0u; blk * 4u < m; blk++) {
        uint32_t r[4];
        ctrl_philox4x32_10(batch_id, k_idx, iter_step, blk, seed_lo, seed_hi, r);
        float z0, z1, z2, z3;
        ctrl_box_muller(r[0], r[1], &z0, &z1);
        ctrl_box_muller(r[2], r[3], &z2, &z3);
        uint32_t base = blk * 4u;
        if (base + 0u < m) z[base + 0u] = z0;
        if (base + 1u < m) z[base + 1u] = z1;
        if (base + 2u < m) z[base + 2u] = z2;
        if (base + 3u < m) z[base + 3u] = z3;
    }
    if (noise_std > 0.0f) {
        for (uint32_t j = 0u; j < m; j++) eps_out[j] = noise_std * z[j];
    } else {
        // eps = E * z where E is upper-triangular sqrt(lambda) * L_R^{-T}
        for (uint32_t i = 0u; i < m; i++) {
            float s = 0.0f;
            for (uint32_t j = i; j < m; j++) {
                s = fmaf(E_mat[(size_t)i * m + j], z[j], s);
            }
            eps_out[i] = s;
        }
    }
}

static inline float mppi_obs_cost(const float *x, uint32_t n,
                                  const float *obs, uint32_t n_obs)
{
    float c = 0.0f;
    float x0 = x[0];
    float x1 = n > 1u ? x[1] : 0.0f;
    for (uint32_t o = 0u; o < n_obs; o++) {
        float cx = obs[4u * o + 0u];
        float cy = obs[4u * o + 1u];
        float rad = obs[4u * o + 2u];
        float wt = obs[4u * o + 3u];
        float d = hypot_safe_f(x0 - cx, n > 1u ? (x1 - cy) : 0.0f);
        if (d < rad) {
            float pen = 1.0f - (d / rad);
            c = fmaf(wt, pen * pen, c);
        }
    }
    return c;
}

static inline float tree_sum_64(float vals[CTRL_MPPI_CHUNK])
{
    for (uint32_t s = 32u; s > 0u; s >>= 1) {
        for (uint32_t i = 0u; i < s; i++) vals[i] += vals[i + s];
    }
    return vals[0];
}

static uint32_t solve_mppi_one(
    uint32_t batch_id, const float *A_in, const float *B_in,
    const float *c_in, const float *Q_in, const float *R_in,
    const float *Qf_in, const float *x0_in, const float *xref_in,
    const float *unom_in, const float *umin_in, const float *umax_in,
    const float *obs_in, float *U_out, float *X_out, float *cost_out,
    const bm_ctrl_mppi_params *params, float *J_buf, float *num_buf)
{
    const uint32_t K = params->n_samples;
    const uint32_t T = params->horizon;
    const uint32_t n = params->n, m = params->m;
    const uint32_t nn = n * n, nm = n * m, mm = m * m, tm = T * m;
    const uint32_t n_obs = params->n_obstacles;
    const uint32_t n_iters = params->n_iters == 0u ? 1u : params->n_iters;
    const float lambda = params->lambda;
    const float noise_std = params->noise_std;
    const uint32_t seed_lo = (uint32_t)params->seed;
    const uint32_t seed_hi = (uint32_t)(params->seed >> 32);

    // 1. Validate finiteness FIRST across all active inputs (NONFINITE > RANGE)
    int nf = 0;
    vec_max_abs(A_in, nn, &nf);
    vec_max_abs(B_in, nm, &nf);
    if (c_in != NULL) vec_max_abs(c_in, (size_t)T * n, &nf);
    vec_max_abs(Q_in, nn, &nf);
    vec_max_abs(R_in, mm, &nf);
    if (Qf_in != NULL) vec_max_abs(Qf_in, nn, &nf);
    vec_max_abs(x0_in, n, &nf);
    if (xref_in != NULL) vec_max_abs(xref_in, (size_t)(T + 1u) * n, &nf);
    if (unom_in != NULL) vec_max_abs(unom_in, tm, &nf);
    if (umin_in != NULL) vec_max_abs(umin_in, m, &nf);
    if (umax_in != NULL) vec_max_abs(umax_in, m, &nf);
    if (n_obs > 0u) vec_max_abs(obs_in, (size_t)n_obs * 4u, &nf);
    if (nf) return CTRL_ST_NONFINITE;

    // 2. Validate Q/Qf PSD, R SPD, bounds, and obstacle radius/weight
    float Qs[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Qfs[BM_CTRL_MAX_N * BM_CTRL_MAX_N];
    float Rs[BM_CTRL_MAX_M * BM_CTRL_MAX_M];
    float LR[BM_CTRL_MAX_M * BM_CTRL_MAX_M];
    uint32_t st = validate_sym_mat(Q_in, n, 0, Qs, NULL);
    if (st != 0u) return st;
    if (Qf_in != NULL) {
        st = validate_sym_mat(Qf_in, n, 0, Qfs, NULL);
        if (st != 0u) return st;
    } else {
        memcpy(Qfs, Qs, (size_t)nn * sizeof(float));
    }
    st = validate_sym_mat(R_in, m, 1, Rs, LR);
    if (st != 0u) return st;

    if (umin_in != NULL && umax_in != NULL) {
        for (uint32_t j = 0u; j < m; j++) {
            if (umin_in[j] > umax_in[j]) return CTRL_ST_RANGE;
        }
    }
    for (uint32_t o = 0u; o < n_obs; o++) {
        if (!(obs_in[4u * o + 2u] > 0.0f) || obs_in[4u * o + 3u] < 0.0f) {
            return CTRL_ST_RANGE;
        }
    }

    // Exact LQR-matched noise factor E = sqrt(lambda) * L_R^{-T} (upper tri)
    float E_mat[BM_CTRL_MAX_M * BM_CTRL_MAX_M];
    memset(E_mat, 0, sizeof E_mat);
    if (noise_std == 0.0f) {
        float rhs[BM_CTRL_MAX_M * BM_CTRL_MAX_M];
        memset(rhs, 0, (size_t)mm * sizeof(float));
        float sl = sqrtf(lambda);
        for (uint32_t i = 0u; i < m; i++) rhs[(size_t)i * m + i] = sl;
        trsm_lower_t_f32(LR, rhs, E_mat, m, m);
        for (uint32_t i = 0u; i < mm; i++) {
            if (!isfinite(E_mat[i])) return CTRL_ST_NONFINITE;
        }
    }

    // Initialize nominal controls U_out
    if (unom_in != NULL) {
        memcpy(U_out, unom_in, (size_t)tm * sizeof(float));
    } else {
        memset(U_out, 0, (size_t)tm * sizeof(float));
    }
    if (umin_in != NULL || umax_in != NULL) {
        for (uint32_t t = 0u; t < T; t++) {
            for (uint32_t j = 0u; j < m; j++) {
                float u = U_out[(size_t)t * m + j];
                if (umin_in != NULL && u < umin_in[j]) u = umin_in[j];
                if (umax_in != NULL && u > umax_in[j]) u = umax_in[j];
                U_out[(size_t)t * m + j] = u;
            }
        }
    }

    const uint32_t n_chunks = (K + CTRL_MPPI_CHUNK - 1u) / CTRL_MPPI_CHUNK;

    for (uint32_t it = 0u; it < n_iters; it++) {
        // Precompute R * u_nom[t] and 0.5 * u_nom[t]^T R u_nom[t] per stage
        float Ru_all[BM_CTRL_MAX_MPPI_HORIZON * BM_CTRL_MAX_M];
        float uRu_all[BM_CTRL_MAX_MPPI_HORIZON];
        for (uint32_t t = 0u; t < T; t++) {
            const float *ut = U_out + (size_t)t * m;
            float *Rut = Ru_all + (size_t)t * m;
            float q_u = 0.0f;
            for (uint32_t i = 0u; i < m; i++) {
                float s = 0.0f;
                for (uint32_t j = 0u; j < m; j++) {
                    s = fmaf(Rs[(size_t)i * m + j], ut[j], s);
                }
                Rut[i] = s;
                q_u = fmaf(ut[i], s, q_u);
            }
            uRu_all[t] = 0.5f * q_u;
        }

        // Pass 1: Roll out all K stochastic trajectories
        float J_min = FLT_MAX;
        for (uint32_t k = 0u; k < K; k++) {
            float x[BM_CTRL_MAX_N], xn[BM_CTRL_MAX_N];
            float eps[BM_CTRL_MAX_M], v[BM_CTRL_MAX_M];
            memcpy(x, x0_in, (size_t)n * sizeof(float));
            float J = 0.0f;
            for (uint32_t t = 0u; t < T; t++) {
                const float *ut = U_out + (size_t)t * m;
                const float *Rut = Ru_all + (size_t)t * m;
                const float *xr =
                    xref_in != NULL ? (xref_in + (size_t)t * n) : NULL;
                const float *ct = c_in != NULL ? (c_in + (size_t)t * n) : NULL;

                // Stage state quadratic cost: 0.5 * dx^T Q dx
                float dx[BM_CTRL_MAX_N];
                for (uint32_t i = 0u; i < n; i++) {
                    dx[i] = xr != NULL ? (x[i] - xr[i]) : x[i];
                }
                float qx = 0.0f;
                for (uint32_t i = 0u; i < n; i++) {
                    float s = 0.0f;
                    const float *qi = Qs + (size_t)i * n;
                    for (uint32_t l = 0u; l < n; l++) s = fmaf(qi[l], dx[l], s);
                    qx = fmaf(dx[i], s, qx);
                }
                J += 0.5f * qx;

                // Sample noise eps and form applied control v = clip(u + eps)
                uint32_t is_key = (it << 16) | t;
                mppi_sample_eps(batch_id, k, is_key, m, seed_lo, seed_hi,
                                noise_std, E_mat, eps);
                float uRe = 0.0f;
                for (uint32_t j = 0u; j < m; j++) {
                    float vj = ut[j] + eps[j];
                    if (umin_in != NULL && vj < umin_in[j]) vj = umin_in[j];
                    if (umax_in != NULL && vj > umax_in[j]) vj = umax_in[j];
                    v[j] = vj;
                    float eff = vj - ut[j];
                    uRe = fmaf(Rut[j], eff, uRe);
                }
                J += uRu_all[t] + uRe;

                // Step dynamics x_{t+1} = A x_t + B v_t + c_t
                for (uint32_t i = 0u; i < n; i++) {
                    float s = ct != NULL ? ct[i] : 0.0f;
                    const float *ai = A_in + (size_t)i * n;
                    const float *bi = B_in + (size_t)i * m;
                    for (uint32_t l = 0u; l < n; l++) s = fmaf(ai[l], x[l], s);
                    for (uint32_t j = 0u; j < m; j++) s = fmaf(bi[j], v[j], s);
                    xn[i] = s;
                }
                memcpy(x, xn, (size_t)n * sizeof(float));
                if (n_obs > 0u) J += mppi_obs_cost(x, n, obs_in, n_obs);
            }
            // Terminal quadratic cost: 0.5 * dx_T^T Qf dx_T
            const float *xrT =
                xref_in != NULL ? (xref_in + (size_t)T * n) : NULL;
            float dxT[BM_CTRL_MAX_N];
            for (uint32_t i = 0u; i < n; i++) {
                dxT[i] = xrT != NULL ? (x[i] - xrT[i]) : x[i];
            }
            float qf_v = 0.0f;
            for (uint32_t i = 0u; i < n; i++) {
                float s = 0.0f;
                const float *qfi = Qfs + (size_t)i * n;
                for (uint32_t l = 0u; l < n; l++) s = fmaf(qfi[l], dxT[l], s);
                qf_v = fmaf(dxT[i], s, qf_v);
            }
            J += 0.5f * qf_v;
            if (!isfinite(J)) return CTRL_ST_NONFINITE;
            J_buf[k] = J;
            if (J < J_min) J_min = J;
        }

        // Pass 2: Canonical 64-slot tree reduction per chunk, summed over chunks
        float Z_total = 0.0f;
        memset(num_buf, 0, (size_t)tm * sizeof(float));

        for (uint32_t ch = 0u; ch < n_chunks; ch++) {
            const uint32_t k0 = ch * CTRL_MPPI_CHUNK;
            float w_loc[CTRL_MPPI_CHUNK];
            float w_sum[CTRL_MPPI_CHUNK];
            for (uint32_t lid = 0u; lid < CTRL_MPPI_CHUNK; lid++) {
                uint32_t k = k0 + lid;
                float wk = 0.0f;
                if (k < K) {
                    float dJ = J_buf[k] - J_min;
                    wk = ctrl_expf(-(dJ / lambda));
                }
                w_loc[lid] = wk;
                w_sum[lid] = wk;
            }
            Z_total += tree_sum_64(w_sum);

            for (uint32_t t = 0u; t < T; t++) {
                const float *ut = U_out + (size_t)t * m;
                uint32_t is_key = (it << 16) | t;
                float we[BM_CTRL_MAX_M][CTRL_MPPI_CHUNK];
                for (uint32_t lid = 0u; lid < CTRL_MPPI_CHUNK; lid++) {
                    uint32_t k = k0 + lid;
                    float wk = w_loc[lid];
                    if (k < K && wk != 0.0f) {
                        float eps[BM_CTRL_MAX_M];
                        mppi_sample_eps(batch_id, k, is_key, m, seed_lo,
                                        seed_hi, noise_std, E_mat, eps);
                        for (uint32_t j = 0u; j < m; j++) {
                            float vj = ut[j] + eps[j];
                            if (umin_in != NULL && vj < umin_in[j]) vj = umin_in[j];
                            if (umax_in != NULL && vj > umax_in[j]) vj = umax_in[j];
                            we[j][lid] = wk * (vj - ut[j]);
                        }
                    } else {
                        for (uint32_t j = 0u; j < m; j++) we[j][lid] = 0.0f;
                    }
                }
                for (uint32_t j = 0u; j < m; j++) {
                    num_buf[(size_t)t * m + j] += tree_sum_64(we[j]);
                }
            }
        }

        if (!(Z_total > 0.0f) || !isfinite(Z_total)) return CTRL_ST_NONFINITE;
        for (uint32_t t = 0u; t < T; t++) {
            for (uint32_t j = 0u; j < m; j++) {
                float u = U_out[(size_t)t * m + j] +
                          (num_buf[(size_t)t * m + j] / Z_total);
                if (umin_in != NULL && u < umin_in[j]) u = umin_in[j];
                if (umax_in != NULL && u > umax_in[j]) u = umax_in[j];
                if (!isfinite(u)) return CTRL_ST_NONFINITE;
                U_out[(size_t)t * m + j] = u;
            }
        }
    }

    // Deterministic closed-loop trajectory & cost evaluation under final U_out
    if (X_out != NULL || cost_out != NULL) {
        float x[BM_CTRL_MAX_N], xn[BM_CTRL_MAX_N];
        memcpy(x, x0_in, (size_t)n * sizeof(float));
        if (X_out != NULL) memcpy(X_out, x, (size_t)n * sizeof(float));
        float total_c = 0.0f;
        for (uint32_t t = 0u; t < T; t++) {
            const float *ut = U_out + (size_t)t * m;
            const float *xr =
                xref_in != NULL ? (xref_in + (size_t)t * n) : NULL;
            const float *ct = c_in != NULL ? (c_in + (size_t)t * n) : NULL;
            if (cost_out != NULL) {
                float dx[BM_CTRL_MAX_N];
                for (uint32_t i = 0u; i < n; i++) {
                    dx[i] = xr != NULL ? (x[i] - xr[i]) : x[i];
                }
                float qx = 0.0f;
                for (uint32_t i = 0u; i < n; i++) {
                    float s = 0.0f;
                    for (uint32_t l = 0u; l < n; l++) {
                        s = fmaf(Qs[(size_t)i * n + l], dx[l], s);
                    }
                    qx = fmaf(dx[i], s, qx);
                }
                float qu = 0.0f;
                for (uint32_t i = 0u; i < m; i++) {
                    float s = 0.0f;
                    for (uint32_t j = 0u; j < m; j++) {
                        s = fmaf(Rs[(size_t)i * m + j], ut[j], s);
                    }
                    qu = fmaf(ut[i], s, qu);
                }
                total_c += 0.5f * qx + 0.5f * qu;
            }
            for (uint32_t i = 0u; i < n; i++) {
                float s = ct != NULL ? ct[i] : 0.0f;
                for (uint32_t l = 0u; l < n; l++) {
                    s = fmaf(A_in[(size_t)i * n + l], x[l], s);
                }
                for (uint32_t j = 0u; j < m; j++) {
                    s = fmaf(B_in[(size_t)i * m + j], ut[j], s);
                }
                if (!isfinite(s)) return CTRL_ST_NONFINITE;
                xn[i] = s;
            }
            memcpy(x, xn, (size_t)n * sizeof(float));
            if (X_out != NULL) {
                memcpy(X_out + (size_t)(t + 1u) * n, x, (size_t)n * sizeof(float));
            }
            if (cost_out != NULL && n_obs > 0u) {
                total_c += mppi_obs_cost(x, n, obs_in, n_obs);
            }
        }
        if (cost_out != NULL) {
            const float *xrT =
                xref_in != NULL ? (xref_in + (size_t)T * n) : NULL;
            float dxT[BM_CTRL_MAX_N];
            for (uint32_t i = 0u; i < n; i++) {
                dxT[i] = xrT != NULL ? (x[i] - xrT[i]) : x[i];
            }
            float qf_v = 0.0f;
            for (uint32_t i = 0u; i < n; i++) {
                float s = 0.0f;
                for (uint32_t l = 0u; l < n; l++) {
                    s = fmaf(Qfs[(size_t)i * n + l], dxT[l], s);
                }
                qf_v = fmaf(dxT[i], s, qf_v);
            }
            total_c += 0.5f * qf_v;
            if (!isfinite(total_c)) return CTRL_ST_NONFINITE;
            *cost_out = total_c;
        }
    }
    return 0u;
}

typedef struct mppi_job {
    const float *A, *B, *c_drift, *Q, *R, *Qf, *x0, *x_ref, *u_nom;
    const float *u_min, *u_max, *obstacles;
    float *U_out, *X_out, *cost_out;
    const bm_ctrl_mppi_params *p;
    uint32_t b0, b1, nt;
    _Atomic uint32_t status_flags;
    double part_sum[BM_CTRL_MAX_THREADS];
    ctrl_ssq part_ssq[BM_CTRL_MAX_THREADS];
    double part_peak[BM_CTRL_MAX_THREADS];
} mppi_job;

static void mppi_worker(void *vctx, uint32_t tid)
{
    mppi_job *j = (mppi_job *)vctx;
    uint32_t tot = j->b1 - j->b0;
    uint32_t s = j->b0 + (uint32_t)(((uint64_t)tot * tid) / j->nt);
    uint32_t e = j->b0 + (uint32_t)(((uint64_t)tot * (tid + 1u)) / j->nt);
    const uint32_t K = j->p->n_samples, T = j->p->horizon;
    const uint32_t n = j->p->n, m = j->p->m, nobs = j->p->n_obstacles;
    const size_t nn = (size_t)n * n, nm = (size_t)n * m, mm = (size_t)m * m;
    const size_t tn = (size_t)T * n, tm = (size_t)T * m;
    const size_t x_sz = (size_t)(T + 1u) * n;

    int slot = -1;
    float *ws = (float *)ctrl_scratch_alloc(((size_t)K + tm) * sizeof(float), &slot);
    if (ws == NULL) {
        atomic_fetch_or_explicit(&j->status_flags, CTRL_ST_MEMORY,
                                 memory_order_relaxed);
        return;
    }
    float *J_buf = ws;
    float *num_buf = ws + K;

    uint32_t fl = 0u;
    double psum = 0.0, ppk = 0.0;
    ctrl_ssq pssq = {0.0, 0.0};
    for (uint32_t b = s; b < e; b++) {
        float *ud = j->U_out + (size_t)b * tm;
        float *xd = j->X_out != NULL ? (j->X_out + (size_t)b * x_sz) : NULL;
        float *cd = j->cost_out != NULL ? (j->cost_out + b) : NULL;
        uint32_t f = solve_mppi_one(
            b, j->A + (size_t)b * nn, j->B + (size_t)b * nm,
            j->c_drift != NULL ? (j->c_drift + (size_t)b * tn) : NULL,
            j->Q + (size_t)b * nn, j->R + (size_t)b * mm,
            j->Qf != NULL ? (j->Qf + (size_t)b * nn) : NULL,
            j->x0 + (size_t)b * n,
            j->x_ref != NULL ? (j->x_ref + (size_t)b * x_sz) : NULL,
            j->u_nom != NULL ? (j->u_nom + (size_t)b * tm) : NULL,
            j->u_min != NULL ? (j->u_min + (size_t)b * m) : NULL,
            j->u_max != NULL ? (j->u_max + (size_t)b * m) : NULL,
            nobs > 0u ? (j->obstacles + (size_t)b * nobs * 4u) : NULL,
            ud, xd, cd, j->p, J_buf, num_buf);
        if (f != 0u) {
            fl |= f;
            continue;
        }
        for (size_t i = 0u; i < tm; i++) {
            double v = (double)ud[i];
            psum += v;
            double av = fabs(v);
            if (av > ppk) ppk = av;
            pssq = ssq_add_d(pssq, v);
        }
    }
    ctrl_scratch_free(ws, slot);
    atomic_fetch_or_explicit(&j->status_flags, fl, memory_order_relaxed);
    j->part_sum[tid] = psum;
    j->part_ssq[tid] = pssq;
    j->part_peak[tid] = ppk;
}

CTRL_HIDDEN bm_status bm_ctrl_cpu_mppi_range(
    const float *A, const float *B_mat, const float *c_drift, const float *Q,
    const float *R, const float *Qf, const float *x0, const float *x_ref,
    const float *u_nom, const float *u_min, const float *u_max,
    const float *obstacles, float *U_out, float *X_out, float *cost_out,
    const bm_ctrl_mppi_params *params, uint32_t b0, uint32_t b1,
    double *sum_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out)
{
    if (b1 <= b0) {
        if (sum_out) *sum_out = 0.0;
        if (ssq_sc_out) *ssq_sc_out = 0.0;
        if (ssq_ss_out) *ssq_ss_out = 0.0;
        if (peak_out) *peak_out = 0.0;
        return BM_OK;
    }
    mppi_job job;
    memset(&job, 0, sizeof job);
    job.A = A; job.B = B_mat; job.c_drift = c_drift;
    job.Q = Q; job.R = R; job.Qf = Qf;
    job.x0 = x0; job.x_ref = x_ref; job.u_nom = u_nom;
    job.u_min = u_min; job.u_max = u_max; job.obstacles = obstacles;
    job.U_out = U_out; job.X_out = X_out; job.cost_out = cost_out;
    job.p = params; job.b0 = b0; job.b1 = b1;
    job.nt = resolve_threads(params->threads, b1 - b0, 1u);
    if (job.nt == 1u) mppi_worker(&job, 0u);
    else bm_sme_pool_run(mppi_worker, &job, job.nt);

    uint32_t fl = atomic_load_explicit(&job.status_flags, memory_order_relaxed);
    if (fl != 0u) return flags_to_status(fl);
    double sum = 0.0, pk = 0.0;
    ctrl_ssq ssq = {0.0, 0.0};
    for (uint32_t t = 0u; t < job.nt; t++) {
        sum += job.part_sum[t];
        if (job.part_peak[t] > pk) pk = job.part_peak[t];
        ssq = ssq_merge_d(ssq, job.part_ssq[t]);
    }
    if (sum_out) *sum_out = sum;
    if (ssq_sc_out) *ssq_sc_out = ssq.sc;
    if (ssq_ss_out) *ssq_ss_out = ssq.ss;
    if (peak_out) *peak_out = pk;
    return BM_OK;
}

bm_status bm_cpu_ctrl_mppi_f32(
    const float *A, const float *B_mat, const float *c_drift, const float *Q,
    const float *R, const float *Qf, const float *x0, const float *x_ref,
    const float *u_nom, const float *u_min, const float *u_max,
    const float *obstacles, float *U_out, float *X_out, float *cost_out,
    const bm_ctrl_mppi_params *params, bm_ctrl_info *info)
{
    bm_status st = bm_ctrl_mppi_params_check(params);
    if (st != BM_OK) return st;
    if (A == NULL || B_mat == NULL || Q == NULL || R == NULL || x0 == NULL ||
        U_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->n_obstacles > 0u && obstacles == NULL) return BM_ERR_ARG;
    if (params->n_obstacles == 0u && obstacles != NULL) return BM_ERR_ARG;

    const size_t B = params->batch, T = params->horizon;
    const size_t n = params->n, m = params->m, nobs = params->n_obstacles;
    ctrl_ptr_range outs[3] = {
        {U_out, B * T * m * 4u},
        {X_out, X_out != NULL ? B * (T + 1u) * n * 4u : 0u},
        {cost_out, cost_out != NULL ? B * 4u : 0u},
    };
    ctrl_ptr_range ins[12] = {
        {A, B * n * n * 4u},
        {B_mat, B * n * m * 4u},
        {c_drift, c_drift != NULL ? B * T * n * 4u : 0u},
        {Q, B * n * n * 4u},
        {R, B * m * m * 4u},
        {Qf, Qf != NULL ? B * n * n * 4u : 0u},
        {x0, B * n * 4u},
        {x_ref, x_ref != NULL ? B * (T + 1u) * n * 4u : 0u},
        {u_nom, u_nom != NULL ? B * T * m * 4u : 0u},
        {u_min, u_min != NULL ? B * m * 4u : 0u},
        {u_max, u_max != NULL ? B * m * 4u : 0u},
        {obstacles, obstacles != NULL ? B * nobs * 4u * 4u : 0u},
    };
    if (check_cpu_overlaps(outs, 3u, ins, 12u)) return BM_ERR_ARG;

    double sum = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_ctrl_cpu_mppi_range(A, B_mat, c_drift, Q, R, Qf, x0, x_ref, u_nom,
                                u_min, u_max, obstacles, U_out, X_out, cost_out,
                                params, 0u, params->batch, &sum, &sc, &ss, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->iterations = params->n_iters == 0u ? 1u : params->n_iters;
        info->counts[0] = params->batch;
        info->counts[1] = params->n_samples;
        info->total_value = sum;
        info->aux_value = pk;
        info->output_peak = pk;
        info->output_rms = ssq_rms_d((ctrl_ssq){sc, ss}, B * T * m);
    }
    return BM_OK;
}
