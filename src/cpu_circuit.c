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

#include <baremetal/circuit.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON analog SPICE circuit simulation engine. Emits
// zero SVE/SME instructions and links zero Apple compute frameworks.

#define CKT_PI 3.14159265358979323846
#define CKT_TWO_PI 6.28318530717958647692
#define CKT_SQRT2 1.41421356237309504880
#define CKT_TRBDF2_GAMMA 0.58578643762690495120  // 2 - sqrt(2)
#define CKT_TRBDF2_ALPHA 3.41421356237309504880  // 2 + sqrt(2) = 2/gamma = (2-gamma)/(1-gamma)
#define CKT_TRBDF2_BG    4.12132034355964257320  // 1 / (gamma * (1 - gamma))
#define CKT_TRBDF2_BN    0.70710678118654752440  // (1 - gamma) / gamma = 1 / sqrt(2)
#define CKT_CHEB_INV_C   0.97560975609756097561f // 1 / 1.025
#define CKT_CHEB_W2      1.82616420739405870000f
#define CKT_CHEB_W3      1.70370623344303380000f
#define CKT_SCRATCH_SLOTS 6u
#define CKT_SCRATCH_CAP_BYTES ((size_t)1u << 30)

// ---------------------------------------------------------------------------
// Performance-Core Detection, Thread Resolution & Bounded Scratch Pool
// ---------------------------------------------------------------------------

static pthread_once_t g_ckt_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_ckt_pcores = 1u;

static void detect_ckt_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_CIRCUIT_MAX_THREADS) cores = BM_CIRCUIT_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_ckt_pcores = cores;
}

static uint32_t ckt_pcores(void)
{
    pthread_once(&g_ckt_pcores_once, detect_ckt_pcores);
    return g_ckt_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint64_t n = requested == 0u ? ckt_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : (uint32_t)n;
}

typedef struct ckt_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} ckt_scratch_slot;

static pthread_mutex_t g_ckt_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static ckt_scratch_slot g_ckt_scratch[CKT_SCRATCH_SLOTS];
static size_t g_ckt_scratch_total = 0u;

static void *ckt_scratch_get(size_t bytes, int *slot_out)
{
    *slot_out = -1;
    if (bytes == 0u) bytes = 64u;
    if (bytes > SIZE_MAX - 64u) return NULL;
    bytes = (bytes + 63u) & ~(size_t)63u;
    if (bytes <= CKT_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_ckt_scratch_lock);
        for (uint32_t i = 0u; i < CKT_SCRATCH_SLOTS; i++) {
            if (!g_ckt_scratch[i].in_use && g_ckt_scratch[i].cap >= bytes) {
                g_ckt_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_ckt_scratch[i].ptr;
                pthread_mutex_unlock(&g_ckt_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < CKT_SCRATCH_SLOTS; i++) {
            if (g_ckt_scratch[i].in_use) continue;
            size_t new_cap = bytes < 262144u ? 262144u : bytes;
            size_t cur_cap = g_ckt_scratch[i].cap;
            if (g_ckt_scratch_total - cur_cap + new_cap > CKT_SCRATCH_CAP_BYTES) {
                continue;
            }
            void *np = NULL;
            if (posix_memalign(&np, 64u, new_cap) != 0) np = NULL;
            if (np == NULL) break;
            free(g_ckt_scratch[i].ptr);
            g_ckt_scratch_total = g_ckt_scratch_total - cur_cap + new_cap;
            g_ckt_scratch[i].ptr = np;
            g_ckt_scratch[i].cap = new_cap;
            g_ckt_scratch[i].in_use = 1;
            *slot_out = (int)i;
            pthread_mutex_unlock(&g_ckt_scratch_lock);
            return np;
        }
        pthread_mutex_unlock(&g_ckt_scratch_lock);
    }
    void *p = NULL;
    if (posix_memalign(&p, 64u, bytes) != 0) return NULL;
    return p;
}

static void ckt_scratch_put(void *ptr, int slot)
{
    if (ptr == NULL) return;
    if (slot >= 0 && (uint32_t)slot < CKT_SCRATCH_SLOTS) {
        pthread_mutex_lock(&g_ckt_scratch_lock);
        g_ckt_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_ckt_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void ckt_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_ckt_scratch_lock);
    for (uint32_t i = 0u; i < CKT_SCRATCH_SLOTS; i++) {
        free(g_ckt_scratch[i].ptr);
        g_ckt_scratch[i].ptr = NULL;
        g_ckt_scratch[i].cap = 0u;
        g_ckt_scratch[i].in_use = 0;
    }
    g_ckt_scratch_total = 0u;
    pthread_mutex_unlock(&g_ckt_scratch_lock);
}

// Error flags: bit0 = NONFINITE (1), bit1 = RANGE (2). NONFINITE > RANGE.
static inline bm_status err_bits_to_status(uint32_t bits)
{
    if ((bits & 1u) != 0u) return BM_ERR_NONFINITE;
    if ((bits & 2u) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int ptr_ranges_overlap(const void *a, size_t alen, const void *b,
                                     size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    const uintptr_t pa = (uintptr_t)a;
    const uintptr_t pb = (uintptr_t)b;
    if (pa < pb) return (pb - pa) < alen;
    return (pa - pb) < blen;
}

// Overflow-proof full-range [FLT_MIN, FLT_MAX] componentwise L_inf summary.
__attribute__((visibility("hidden"))) bm_status
bm_circuit_stats_f32(const float *v, size_t count, int cpx, double *rms_out,
                     double *peak_out)
{
    const size_t nf = cpx ? 2u * count : count;
    float sc = 0.0f;
    for (size_t i = 0u; i < nf; i++) {
        const float x = v[i];
        if (!isfinite(x)) return BM_ERR_NONFINITE;
        const float ax = fabsf(x);
        if (ax > sc) sc = ax;
    }
    if (count == 0u || sc == 0.0f) {
        if (rms_out != NULL) *rms_out = 0.0;
        if (peak_out != NULL) *peak_out = 0.0;
        return BM_OK;
    }
    double sum_s = 0.0;
    double pk_s = 0.0;
    if (cpx) {
        for (size_t i = 0u; i < count; i++) {
            const double xr = (double)(v[2u * i] / sc);
            const double xi = (double)(v[2u * i + 1u] / sc);
            const double m2 = xr * xr + xi * xi;
            sum_s += m2;
            if (m2 > pk_s) pk_s = m2;
        }
    } else {
        for (size_t i = 0u; i < count; i++) {
            const double x = (double)(v[i] / sc);
            const double m2 = x * x;
            sum_s += m2;
        }
        pk_s = 1.0;
    }
    const double rms = (double)sc * sqrt(sum_s / (double)count);
    const double pk = (double)sc * sqrt(pk_s);
    if (!isfinite(rms) || !isfinite(pk)) return BM_ERR_NONFINITE;
    if (rms_out != NULL) *rms_out = rms;
    if (peak_out != NULL) *peak_out = pk;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Parameter Validators
// ---------------------------------------------------------------------------

bm_status bm_circuit_device_params_check(const bm_circuit_device_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_dev == 0u || p->n_dev > BM_CIRCUIT_MAX_DEVICES) return BM_ERR_ARG;
    if (p->threads > BM_CIRCUIT_MAX_THREADS) return BM_ERR_ARG;
    if ((p->flags & ~BM_CIRCUIT_FLAG_PNJLIM) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_circuit_dc_params_check(const bm_circuit_dc_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_ckt == 0u || p->n_ckt > BM_CIRCUIT_MAX_CIRCUITS) return BM_ERR_ARG;
    if (p->n_mna == 0u || p->n_mna > BM_CIRCUIT_MAX_MNA) return BM_ERR_ARG;
    if (p->n_nl > BM_CIRCUIT_MAX_CKT_DEVS) return BM_ERR_ARG;
    if (p->n_vnodes > p->n_mna) return BM_ERR_ARG;
    if (p->max_iters > BM_CIRCUIT_MAX_NR_ITERS) return BM_ERR_ARG;
    if (!isfinite(p->vtol) || p->vtol < 0.0f || p->vtol >= 1.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->itol) || p->itol < 0.0f || p->itol >= 1.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->vstep_max) || p->vstep_max < 0.0f ||
        p->vstep_max > 1.0e6f) {
        return BM_ERR_ARG;
    }
    if (p->threads > BM_CIRCUIT_MAX_THREADS) return BM_ERR_ARG;
    const uint32_t allowed = BM_CIRCUIT_FLAG_PNJLIM | BM_CIRCUIT_FLAG_GMIN_STEP |
                             BM_CIRCUIT_FLAG_SHARED_TOPO;
    if ((p->flags & ~allowed) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_circuit_transient_params_check(
    const bm_circuit_transient_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_ckt == 0u || p->n_ckt > BM_CIRCUIT_MAX_CIRCUITS) return BM_ERR_ARG;
    if (p->n_mna == 0u || p->n_mna > BM_CIRCUIT_MAX_MNA) return BM_ERR_ARG;
    if (p->n_nl > BM_CIRCUIT_MAX_CKT_DEVS) return BM_ERR_ARG;
    if (p->n_steps == 0u || p->n_steps > BM_CIRCUIT_MAX_STEPS) {
        return BM_ERR_ARG;
    }
    if (p->integrator != BM_CIRCUIT_INTEG_TRBDF2 &&
        p->integrator != BM_CIRCUIT_INTEG_BE) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt) || p->dt <= 0.0f) return BM_ERR_ARG;
    if (!isfinite(p->omega_src) || !isfinite(p->phi_src)) return BM_ERR_ARG;
    if (p->max_nr_iters > BM_CIRCUIT_MAX_NR_ITERS) return BM_ERR_ARG;
    if (!isfinite(p->vtol) || p->vtol < 0.0f || p->vtol >= 1.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->itol) || p->itol < 0.0f || p->itol >= 1.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->vstep_max) || p->vstep_max < 0.0f ||
        p->vstep_max > 1.0e6f) {
        return BM_ERR_ARG;
    }
    if (p->probe_node >= p->n_mna) return BM_ERR_ARG;
    if (p->threads > BM_CIRCUIT_MAX_THREADS) return BM_ERR_ARG;
    const uint32_t allowed =
        BM_CIRCUIT_FLAG_PNJLIM | BM_CIRCUIT_FLAG_SHARED_TOPO;
    if ((p->flags & ~allowed) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_circuit_ac_params_check(const bm_circuit_ac_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->n_ckt == 0u || p->n_ckt > BM_CIRCUIT_MAX_CIRCUITS) return BM_ERR_ARG;
    if (p->n_freq == 0u || p->n_freq > BM_CIRCUIT_MAX_FREQS) return BM_ERR_ARG;
    if (p->n_mna == 0u || p->n_mna > BM_CIRCUIT_MAX_MNA) return BM_ERR_ARG;
    if ((uint64_t)p->n_ckt * (uint64_t)p->n_freq > 16777216ull) {
        return BM_ERR_ARG;
    }
    if (p->probe_node >= p->n_mna) return BM_ERR_ARG;
    if (p->threads > BM_CIRCUIT_MAX_THREADS) return BM_ERR_ARG;
    if ((p->flags & ~BM_CIRCUIT_FLAG_UNWRAP_PHASE) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_circuit_pdn_params_check(const bm_circuit_pdn_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->ny < 2u || p->ny > BM_CIRCUIT_MAX_PDN_DIM) return BM_ERR_ARG;
    if (p->nx < 2u || p->nx > BM_CIRCUIT_MAX_PDN_DIM) return BM_ERR_ARG;
    if ((uint64_t)p->ny * (uint64_t)p->nx > BM_CIRCUIT_MAX_PDN_NODES) {
        return BM_ERR_ARG;
    }
    if (p->max_iters == 0u || p->max_iters > BM_CIRCUIT_MAX_PDN_ITERS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->rtol) || p->rtol < 0.0f || p->rtol >= 1.0f) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt) || p->dt < 0.0f) return BM_ERR_ARG;
    if (p->threads > BM_CIRCUIT_MAX_THREADS) return BM_ERR_ARG;
    const uint32_t allowed =
        BM_CIRCUIT_FLAG_FIXED_ITERS | BM_CIRCUIT_FLAG_PDN_CHEBYSHEV;
    if ((p->flags & ~allowed) != 0u) return BM_ERR_ARG;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Scalar & NEON Compact Semiconductor Physics (Diode, EKV MOSFET, Ebers-Moll)
// ---------------------------------------------------------------------------

static inline float safe_hypot2(float a, float b)
{
    const float aa = fabsf(a);
    const float bb = fabsf(b);
    const float mx = aa > bb ? aa : bb;
    if (mx == 0.0f) return 0.0f;
    if (mx > 1.0e18f || mx < 1.0e-18f) {
        const float ra = aa / mx;
        const float rb = bb / mx;
        return mx * sqrtf(ra * ra + rb * rb);
    }
    return sqrtf(aa * aa + bb * bb);
}

static inline float spice_pnjlim(float vnew, float vold, float nvt, float vcrit)
{
    if (vnew > vcrit && fabsf(vnew - vold) > 2.0f * nvt) {
        if (vold > 0.0f) {
            const float arg = 1.0f + (vnew - vold) / nvt;
            if (arg > 0.0f) {
                return vold + nvt * logf(arg);
            }
            return vcrit;
        }
        return nvt * logf(fmaxf(vnew / nvt, 1.0e-30f));
    }
    return vnew;
}

static inline void diode_exp_lin(float v, float isat, float nvt, float vmax,
                                 float *i_out, float *g_out)
{
    const float x_lim = fminf(vmax / nvt, 60.0f);
    const float x = v / nvt;
    if (x <= -60.0f) {
        *i_out = -isat;
        *g_out = 0.0f;
    } else if (x <= x_lim) {
        float ex, em1;
        if (fabsf(x) < 1.0e-3f) {
            em1 = x * (1.0f + x * (0.5f + x * (0.16666667f + x * 0.041666668f)));
            ex = 1.0f + em1;
        } else {
            ex = expf(x);
            em1 = ex - 1.0f;
        }
        *i_out = isat * em1;
        *g_out = (isat / nvt) * ex;
    } else {
        const float ex = expf(x_lim);
        *i_out = isat * (ex * (1.0f + (x - x_lim)) - 1.0f);
        *g_out = (isat / nvt) * ex;
    }
}

static inline void ekv_q_sig(float x, float *q_out, float *sig_out)
{
    if (x > 20.0f) {
        *q_out = x;
        *sig_out = 1.0f;
    } else if (x < -20.0f) {
        const float ex = (x < -80.0f) ? 0.0f : expf(x);
        *q_out = ex;
        *sig_out = ex;
    } else {
        const float ex = expf(x);
        *q_out = log1pf(ex);
        *sig_out = ex / (1.0f + ex);
    }
}

static inline float diode_dep_cap(float vd, float cj0, float vj, float mj)
{
    if (cj0 <= 0.0f) return 0.0f;
    const float u = vd / vj;
    if (u <= 0.5f) {
        return cj0 * expf(-mj * logf(1.0f - u));
    }
    const float f1 = expf(-(1.0f + mj) * (-0.6931471805599453f));
    return cj0 * f1 * (0.5f * (1.0f - mj) + mj * u);
}

// Returns error bits: 0 OK, 1 NONFINITE, 2 RANGE.
static inline uint32_t eval_one_device(uint32_t type, const float v[4],
                                       const float p[8], int use_pnjlim,
                                       float out[8])
{
    uint32_t nf = 0u;
    for (int k = 0; k < 4; k++) nf |= (uint32_t)(!isfinite(v[k]));
    for (int k = 0; k < 8; k++) nf |= (uint32_t)(!isfinite(p[k]));
    if (nf != 0u) return 1u;

    if (type == BM_CIRCUIT_DEV_DIODE) {
        const float isat = p[0], nvt = p[1], gmin = p[2], vmax = p[3];
        const float cj0 = p[4], vj = p[5], mj = p[6], tau_t = p[7];
        if (!(isat > 0.0f) || !(nvt > 0.0f) || !(gmin >= 0.0f) ||
            !(vmax > 0.0f) || !(cj0 >= 0.0f) || !(vj > 0.0f) || !(mj > 0.0f) ||
            !(mj <= 0.9f) || !(tau_t >= 0.0f)) {
            return 2u;
        }
        float vd = v[0];
        if (use_pnjlim) {
            const float arg = nvt / ((float)CKT_SQRT2 * isat);
            const float vcrit = nvt * logf(arg > 1.0f ? arg : 1.0f);
            vd = spice_pnjlim(vd, v[1], nvt, vcrit);
        }
        float id_e, gd_e;
        diode_exp_lin(vd, isat, nvt, vmax, &id_e, &gd_e);
        const float id = id_e + gmin * vd;
        const float gd = gd_e + gmin;
        const float cj = diode_dep_cap(vd, cj0, vj, mj) + tau_t * gd;
        if (!isfinite(id) || !isfinite(gd) || !isfinite(cj) || !isfinite(vd)) {
            return 1u;
        }
        out[0] = id;
        out[1] = gd;
        out[2] = cj;
        out[3] = vd;
        out[4] = 0.0f;
        out[5] = 0.0f;
        out[6] = 0.0f;
        out[7] = 0.0f;
        return 0u;
    }

    if (type == BM_CIRCUIT_DEV_NMOS || type == BM_CIRCUIT_DEV_PMOS) {
        const float kp = p[0], vth0 = p[1], lam = p[2], gam = p[3];
        const float phi2 = p[4], u_sub = p[5], cox = p[6], gmin = p[7];
        if (!(kp > 0.0f) || !(vth0 > 0.0f) || !(lam >= 0.0f) ||
            !(gam >= 0.0f) || !(phi2 > 0.0f) || !(u_sub > 0.0f) ||
            !(cox >= 0.0f) || !(gmin >= 0.0f)) {
            return 2u;
        }
        const float s = (type == BM_CIRCUIT_DEV_NMOS) ? 1.0f : -1.0f;
        const float vgs = s * (v[0] - v[2]);
        const float vds = s * (v[1] - v[2]);
        const float vbs = s * (v[3] - v[2]);

        const float cb = 0.1f * phi2;
        const float ub = phi2 - vbs;
        const float rb = safe_hypot2(ub, cb);
        const float sb =
            (ub >= 0.0f) ? (0.5f * (ub + rb)) : (0.5f * cb * cb / (rb - ub));
        const float dsb = 0.5f * (1.0f + ub / rb);
        const float rb0 = safe_hypot2(phi2, cb);
        const float sb0 = 0.5f * (phi2 + rb0);
        const float sq_sb = sqrtf(sb);
        const float sq_sb0 = sqrtf(sb0);
        const float vth = vth0 + gam * (sq_sb - sq_sb0);
        const float dvth_dvbs = -gam * dsb / (2.0f * sq_sb);

        const float inv_2u = 0.5f / u_sub;
        const float xf = (vgs - vth) * inv_2u;
        const float xr = (vgs - vds - vth) * inv_2u;
        float qf, sigf, qr, sigr;
        ekv_q_sig(xf, &qf, &sigf);
        ekv_q_sig(xr, &qr, &sigr);

        const float if_n = qf * qf;
        const float ir_n = qr * qr;
        const float dif = 2.0f * qf * sigf;
        const float dir = 2.0f * qr * sigr;

        const float dc = 0.01f;
        const float rc = safe_hypot2(vds, dc);
        const float clm = 1.0f + lam * (rc - dc);
        const float dclm = lam * (vds / rc);

        const float ispec = 2.0f * kp * u_sub * u_sub;
        const float sc_g = kp * u_sub;
        const float id_diff = if_n - ir_n;
        const float i_norm = ispec * id_diff * clm + gmin * vds;
        const float ids = s * i_norm;
        const float gm = sc_g * (dif - dir) * clm;
        const float gds = sc_g * dir * clm + ispec * id_diff * dclm + gmin;
        const float gmb = -gm * dvth_dvbs;

        const float u2 = 2.0f * u_sub;
        const float a = u2 * qf;
        const float b = u2 * qr;
        const float ab = a + b;
        const float ab2 = ab * ab;
        const float w_ch = ab2 / (ab2 + u2 * u2);
        const float ra = (ab > 1.0e-30f) ? (a / ab) : 0.5f;
        const float rb_m = (ab > 1.0e-30f) ? (b / ab) : 0.5f;
        const float cgs = w_ch * (2.0f / 3.0f) * cox * (1.0f - rb_m * rb_m);
        const float cgd = w_ch * (2.0f / 3.0f) * cox * (1.0f - ra * ra);
        const float cgb = (1.0f - w_ch) * cox;

        if (!isfinite(ids) || !isfinite(gm) || !isfinite(gds) ||
            !isfinite(gmb) || !isfinite(cgs) || !isfinite(cgd) ||
            !isfinite(cgb) || !isfinite(vth)) {
            return 1u;
        }
        out[0] = ids;
        out[1] = gm;
        out[2] = gds;
        out[3] = gmb;
        out[4] = cgs;
        out[5] = cgd;
        out[6] = cgb;
        out[7] = vth;
        return 0u;
    }

    if (type == BM_CIRCUIT_DEV_NPN || type == BM_CIRCUIT_DEV_PNP) {
        const float isat = p[0], bf = p[1], br = p[2], nvt = p[3];
        const float vaf = p[4], vmax = p[5], gmin = p[6], cje = p[7];
        if (!(isat > 0.0f) || !(bf > 0.0f) || !(br > 0.0f) || !(nvt > 0.0f) ||
            !(vaf >= 0.0f) || !(vmax > 0.0f) || !(gmin >= 0.0f) ||
            !(cje >= 0.0f)) {
            return 2u;
        }
        const float s = (type == BM_CIRCUIT_DEV_NPN) ? 1.0f : -1.0f;
        const float vbe = s * (v[1] - v[2]);
        const float vbc = s * (v[1] - v[0]);
        const float vce = vbe - vbc;

        float i_f, g_f, i_r, g_r;
        diode_exp_lin(vbe, isat, nvt, vmax, &i_f, &g_f);
        diode_exp_lin(vbc, isat, nvt, vmax, &i_r, &g_r);

        float early = 1.0f;
        float dearly = 0.0f;
        if (vaf > 0.0f) {
            const float t = (1.0f + vce / vaf) - 0.25f;
            const float r = safe_hypot2(t, 0.1f);
            early = 0.25f +
                    ((t >= 0.0f) ? (0.5f * (t + r)) : (0.005f / (r - t)));
            dearly = 0.5f * (1.0f + t / r) / vaf;
        }

        const float inv_bf = 1.0f / bf;
        const float inv_br = 1.0f / br;
        const float ic_norm = (i_f - i_r) * early - i_r * inv_br - gmin * vbc;
        const float ib_norm = i_f * inv_bf + i_r * inv_br + gmin * (vbe + vbc);
        const float ic = s * ic_norm;
        const float ib = s * ib_norm;
        const float ie = -(ic + ib);
        const float gm = (g_f - g_r) * early - g_r * inv_br - gmin;
        const float gpi = g_f * inv_bf + g_r * inv_br + 2.0f * gmin;
        const float go =
            g_r * early + (i_f - i_r) * dearly + g_r * inv_br + gmin;
        const float gmu = g_r * inv_br + gmin;
        const float cbe =
            (cje > 0.0f) ? diode_dep_cap(vbe, cje, 0.7f, 0.33333334f) : 0.0f;

        if (!isfinite(ic) || !isfinite(ib) || !isfinite(gpi) || !isfinite(gm) ||
            !isfinite(go) || !isfinite(gmu) || !isfinite(ie) ||
            !isfinite(cbe)) {
            return 1u;
        }
        out[0] = ic;
        out[1] = ib;
        out[2] = gpi;
        out[3] = gm;
        out[4] = go;
        out[5] = gmu;
        out[6] = ie;
        out[7] = cbe;
        return 0u;
    }

    return 2u;
}

// Fast normal-mode NEON expf (max error < 1 ULP over [-87, 88]).
static inline float32x4_t neon_exp_f32(float32x4_t x)
{
    const float32x4_t inv_ln2 = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    const float32x4_t kf = vrndnq_f32(vmulq_f32(x, inv_ln2));
    const int32x4_t ki = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(x, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.3888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.3333338e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1666668e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t ebits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(ebits));
}

static inline float32x4_t neon_log1p_exp_f32(float32x4_t x, float32x4_t *sig)
{
    const uint32x4_t hi_m = vcgtq_f32(x, vdupq_n_f32(20.0f));
    const uint32x4_t lo_m = vcltq_f32(x, vdupq_n_f32(-20.0f));
    const uint32x4_t z_m = vcltq_f32(x, vdupq_n_f32(-80.0f));
    const float32x4_t xc =
        vmaxq_f32(vminq_f32(x, vdupq_n_f32(20.0f)), vdupq_n_f32(-80.0f));
    const float32x4_t ex = vbslq_f32(z_m, vdupq_n_f32(0.0f), neon_exp_f32(xc));
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t denom = vaddq_f32(one, ex);
    const float32x4_t s_mid = vdivq_f32(ex, denom);
    float lbuf[4];
    float dbuf[4];
    vst1q_f32(dbuf, ex);
    lbuf[0] = log1pf(dbuf[0]);
    lbuf[1] = log1pf(dbuf[1]);
    lbuf[2] = log1pf(dbuf[2]);
    lbuf[3] = log1pf(dbuf[3]);
    float32x4_t q = vld1q_f32(lbuf);
    q = vbslq_f32(hi_m, x, vbslq_f32(lo_m, ex, q));
    *sig = vbslq_f32(hi_m, one, vbslq_f32(lo_m, ex, s_mid));
    return q;
}

// ---------------------------------------------------------------------------
// Pillar 1: Batched Nonlinear Device Evaluation
// ---------------------------------------------------------------------------

typedef struct dev_eval_ctx {
    const uint32_t *types;
    const float *voltages;
    const float *model;
    float *out;
    uint32_t d0;
    uint32_t d1;
    uint32_t parts;
    int use_pnjlim;
    _Atomic uint32_t err_bits;
} dev_eval_ctx;

static void dev_eval_part(void *vctx, uint32_t idx)
{
    dev_eval_ctx *ctx = (dev_eval_ctx *)vctx;
    const uint32_t total = ctx->d1 - ctx->d0;
    const uint32_t s =
        ctx->d0 + (uint32_t)(((uint64_t)total * idx) / ctx->parts);
    const uint32_t e =
        ctx->d0 + (uint32_t)(((uint64_t)total * (idx + 1u)) / ctx->parts);
    uint32_t local_err = 0u;
    uint32_t i = s;

    // 4-wide NEON fast path for homogeneous NMOS/PMOS quads with moderate
    // finite voltages/parameters (falls back to scalar on any edge/error).
    while (i + 4u <= e) {
        const uint32_t t0 = ctx->types[i];
        if ((t0 == BM_CIRCUIT_DEV_NMOS || t0 == BM_CIRCUIT_DEV_PMOS) &&
            ctx->types[i + 1u] == t0 && ctx->types[i + 2u] == t0 &&
            ctx->types[i + 3u] == t0) {
            const float *vp = ctx->voltages + (size_t)i * 4u;
            const float *mp = ctx->model + (size_t)i * 8u;
            float32x4x4_t vv = vld4q_f32(vp);
            float32x4_t vg = vv.val[0], vd = vv.val[1], vs = vv.val[2],
                        vb = vv.val[3];
            // Check finiteness & normal range before NEON path.
            float32x4_t m0 = vld1q_f32(mp);
            float32x4_t m1 = vld1q_f32(mp + 4u);
            float32x4_t m2 = vld1q_f32(mp + 8u);
            float32x4_t m3 = vld1q_f32(mp + 12u);
            float32x4_t m4 = vld1q_f32(mp + 16u);
            float32x4_t m5 = vld1q_f32(mp + 20u);
            float32x4_t m6 = vld1q_f32(mp + 24u);
            float32x4_t m7 = vld1q_f32(mp + 28u);
            // Transpose two 4x4 blocks: [p0..p3] and [p4..p7] across 4 devs.
            float32x4x2_t a01 = vtrnq_f32(m0, m2);
            float32x4x2_t a23 = vtrnq_f32(m4, m6);
            float32x4_t kp = vcombine_f32(vget_low_f32(a01.val[0]),
                                          vget_low_f32(a23.val[0]));
            float32x4_t vth0 = vcombine_f32(vget_low_f32(a01.val[1]),
                                            vget_low_f32(a23.val[1]));
            float32x4_t lam = vcombine_f32(vget_high_f32(a01.val[0]),
                                           vget_high_f32(a23.val[0]));
            float32x4_t gam = vcombine_f32(vget_high_f32(a01.val[1]),
                                           vget_high_f32(a23.val[1]));
            float32x4x2_t b01 = vtrnq_f32(m1, m3);
            float32x4x2_t b23 = vtrnq_f32(m5, m7);
            float32x4_t phi2 = vcombine_f32(vget_low_f32(b01.val[0]),
                                            vget_low_f32(b23.val[0]));
            float32x4_t u_sub = vcombine_f32(vget_low_f32(b01.val[1]),
                                             vget_low_f32(b23.val[1]));
            float32x4_t cox = vcombine_f32(vget_high_f32(b01.val[0]),
                                           vget_high_f32(b23.val[0]));
            float32x4_t gmin = vcombine_f32(vget_high_f32(b01.val[1]),
                                            vget_high_f32(b23.val[1]));

            const float32x4_t lim = vdupq_n_f32(1.0e15f);
            const float32x4_t zero = vdupq_n_f32(0.0f);
            uint32x4_t ok = vandq_u32(
                vandq_u32(vcltq_f32(vabsq_f32(vg), lim),
                          vcltq_f32(vabsq_f32(vd), lim)),
                vandq_u32(vcltq_f32(vabsq_f32(vs), lim),
                          vcltq_f32(vabsq_f32(vb), lim)));
            ok = vandq_u32(
                ok, vandq_u32(vandq_u32(vcgtq_f32(kp, zero),
                                        vcgtq_f32(vth0, zero)),
                              vandq_u32(vcgeq_f32(lam, zero),
                                        vcgeq_f32(gam, zero))));
            ok = vandq_u32(
                ok, vandq_u32(vandq_u32(vcgtq_f32(phi2, zero),
                                        vcgtq_f32(u_sub, zero)),
                              vandq_u32(vcgeq_f32(cox, zero),
                                        vcgeq_f32(gmin, zero))));
            ok = vandq_u32(
                ok, vandq_u32(vandq_u32(vcltq_f32(kp, lim),
                                        vcltq_f32(vth0, lim)),
                              vandq_u32(vcltq_f32(lam, lim),
                                        vcltq_f32(gam, lim))));
            ok = vandq_u32(
                ok, vandq_u32(vandq_u32(vcltq_f32(phi2, lim),
                                        vcltq_f32(u_sub, lim)),
                              vandq_u32(vcltq_f32(cox, lim),
                                        vcltq_f32(gmin, lim))));
            ok = vandq_u32(ok, vcgtq_f32(phi2, vdupq_n_f32(1.0e-15f)));
            if (vminvq_u32(ok) != 0u) {
                const float32x4_t sv =
                    vdupq_n_f32(t0 == BM_CIRCUIT_DEV_NMOS ? 1.0f : -1.0f);
                const float32x4_t vgs = vmulq_f32(sv, vsubq_f32(vg, vs));
                const float32x4_t vds = vmulq_f32(sv, vsubq_f32(vd, vs));
                const float32x4_t vbs = vmulq_f32(sv, vsubq_f32(vb, vs));

                const float32x4_t cb = vmulq_f32(vdupq_n_f32(0.1f), phi2);
                const float32x4_t ub = vsubq_f32(phi2, vbs);
                const float32x4_t rb =
                    vsqrtq_f32(vfmaq_f32(vmulq_f32(cb, cb), ub, ub));
                const float32x4_t sb_pos =
                    vmulq_f32(vdupq_n_f32(0.5f), vaddq_f32(ub, rb));
                const float32x4_t sb_neg = vdivq_f32(
                    vmulq_f32(vdupq_n_f32(0.5f), vmulq_f32(cb, cb)),
                    vsubq_f32(rb, ub));
                const float32x4_t sb =
                    vbslq_f32(vcgeq_f32(ub, zero), sb_pos, sb_neg);
                const float32x4_t dsb = vmulq_f32(
                    vdupq_n_f32(0.5f),
                    vaddq_f32(vdupq_n_f32(1.0f), vdivq_f32(ub, rb)));
                const float32x4_t rb0 =
                    vsqrtq_f32(vfmaq_f32(vmulq_f32(cb, cb), phi2, phi2));
                const float32x4_t sb0 =
                    vmulq_f32(vdupq_n_f32(0.5f), vaddq_f32(phi2, rb0));
                const float32x4_t sq_sb = vsqrtq_f32(sb);
                const float32x4_t sq_sb0 = vsqrtq_f32(sb0);
                const float32x4_t vth =
                    vfmaq_f32(vth0, gam, vsubq_f32(sq_sb, sq_sb0));
                const float32x4_t dvth = vdivq_f32(
                    vnegq_f32(vmulq_f32(gam, dsb)),
                    vmulq_f32(vdupq_n_f32(2.0f), sq_sb));

                const float32x4_t inv_2u = vdivq_f32(vdupq_n_f32(0.5f), u_sub);
                const float32x4_t xf = vmulq_f32(vsubq_f32(vgs, vth), inv_2u);
                const float32x4_t xr =
                    vmulq_f32(vsubq_f32(vsubq_f32(vgs, vds), vth), inv_2u);
                float32x4_t sigf, sigr;
                const float32x4_t qf = neon_log1p_exp_f32(xf, &sigf);
                const float32x4_t qr = neon_log1p_exp_f32(xr, &sigr);

                const float32x4_t if_n = vmulq_f32(qf, qf);
                const float32x4_t ir_n = vmulq_f32(qr, qr);
                const float32x4_t dif =
                    vmulq_f32(vdupq_n_f32(2.0f), vmulq_f32(qf, sigf));
                const float32x4_t dir =
                    vmulq_f32(vdupq_n_f32(2.0f), vmulq_f32(qr, sigr));

                const float32x4_t dc = vdupq_n_f32(0.01f);
                const float32x4_t rc =
                    vsqrtq_f32(vfmaq_f32(vdupq_n_f32(1.0e-4f), vds, vds));
                const float32x4_t clm =
                    vfmaq_f32(vdupq_n_f32(1.0f), lam, vsubq_f32(rc, dc));
                const float32x4_t dclm = vmulq_f32(lam, vdivq_f32(vds, rc));

                const float32x4_t sc_g = vmulq_f32(kp, u_sub);
                const float32x4_t ispec =
                    vmulq_f32(vdupq_n_f32(2.0f), vmulq_f32(sc_g, u_sub));
                const float32x4_t id_diff = vsubq_f32(if_n, ir_n);
                const float32x4_t i_norm =
                    vfmaq_f32(vmulq_f32(gmin, vds), vmulq_f32(ispec, id_diff),
                              clm);
                const float32x4_t ids = vmulq_f32(sv, i_norm);
                const float32x4_t gm =
                    vmulq_f32(vmulq_f32(sc_g, vsubq_f32(dif, dir)), clm);
                const float32x4_t gds = vfmaq_f32(
                    vfmaq_f32(gmin, vmulq_f32(sc_g, dir), clm),
                    vmulq_f32(ispec, id_diff), dclm);
                const float32x4_t gmb = vnegq_f32(vmulq_f32(gm, dvth));

                const float32x4_t u2 = vmulq_f32(vdupq_n_f32(2.0f), u_sub);
                const float32x4_t a = vmulq_f32(u2, qf);
                const float32x4_t b = vmulq_f32(u2, qr);
                const float32x4_t ab = vaddq_f32(a, b);
                const float32x4_t ab2 = vmulq_f32(ab, ab);
                const float32x4_t w_ch =
                    vdivq_f32(ab2, vfmaq_f32(ab2, u2, u2));
                const uint32x4_t ab_gt = vcgtq_f32(ab, vdupq_n_f32(1.0e-30f));
                const float32x4_t ra = vbslq_f32(ab_gt, vdivq_f32(a, ab),
                                                 vdupq_n_f32(0.5f));
                const float32x4_t rbm = vbslq_f32(ab_gt, vdivq_f32(b, ab),
                                                  vdupq_n_f32(0.5f));
                const float32x4_t c23 =
                    vmulq_f32(vdupq_n_f32(2.0f / 3.0f), vmulq_f32(w_ch, cox));
                const float32x4_t one = vdupq_n_f32(1.0f);
                const float32x4_t cgs =
                    vmulq_f32(c23, vfmsq_f32(one, rbm, rbm));
                const float32x4_t cgd =
                    vmulq_f32(c23, vfmsq_f32(one, ra, ra));
                const float32x4_t cgb = vmulq_f32(vsubq_f32(one, w_ch), cox);

                // Verify all 8 outputs finite before storing.
                const float32x4_t fin_chk = vaddq_f32(
                    vaddq_f32(vaddq_f32(ids, gm), vaddq_f32(gds, gmb)),
                    vaddq_f32(vaddq_f32(cgs, cgd), vaddq_f32(cgb, vth)));
                const uint32x4_t inf_mask = vdupq_n_u32(0x7F800000u);
                const uint32x4_t is_nf = vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(fin_chk), inf_mask),
                    inf_mask);
                if (vmaxvq_u32(is_nf) == 0u) {
                    // Transpose back and store 4 devices x 8 floats.
                    float32x4x2_t r01 = vtrnq_f32(ids, gm);
                    float32x4x2_t r23 = vtrnq_f32(gds, gmb);
                    float32x4_t d0_lo = vcombine_f32(vget_low_f32(r01.val[0]),
                                                     vget_low_f32(r23.val[0]));
                    float32x4_t d1_lo = vcombine_f32(vget_low_f32(r01.val[1]),
                                                     vget_low_f32(r23.val[1]));
                    float32x4_t d2_lo = vcombine_f32(vget_high_f32(r01.val[0]),
                                                     vget_high_f32(r23.val[0]));
                    float32x4_t d3_lo = vcombine_f32(vget_high_f32(r01.val[1]),
                                                     vget_high_f32(r23.val[1]));
                    float32x4x2_t s01 = vtrnq_f32(cgs, cgd);
                    float32x4x2_t s23 = vtrnq_f32(cgb, vth);
                    float32x4_t d0_hi = vcombine_f32(vget_low_f32(s01.val[0]),
                                                     vget_low_f32(s23.val[0]));
                    float32x4_t d1_hi = vcombine_f32(vget_low_f32(s01.val[1]),
                                                     vget_low_f32(s23.val[1]));
                    float32x4_t d2_hi = vcombine_f32(vget_high_f32(s01.val[0]),
                                                     vget_high_f32(s23.val[0]));
                    float32x4_t d3_hi = vcombine_f32(vget_high_f32(s01.val[1]),
                                                     vget_high_f32(s23.val[1]));
                    float *op = ctx->out + (size_t)i * 8u;
                    vst1q_f32(op + 0u, d0_lo);
                    vst1q_f32(op + 4u, d0_hi);
                    vst1q_f32(op + 8u, d1_lo);
                    vst1q_f32(op + 12u, d1_hi);
                    vst1q_f32(op + 16u, d2_lo);
                    vst1q_f32(op + 20u, d2_hi);
                    vst1q_f32(op + 24u, d3_lo);
                    vst1q_f32(op + 28u, d3_hi);
                    i += 4u;
                    continue;
                }
            }
        }
        // Scalar fallback for mixed types, diodes, BJTs, or edge/error cases.
        for (uint32_t k = 0u; k < 4u; k++, i++) {
            float tmp[8];
            const uint32_t eb =
                eval_one_device(ctx->types[i], ctx->voltages + (size_t)i * 4u,
                                ctx->model + (size_t)i * 8u, ctx->use_pnjlim,
                                tmp);
            local_err |= eb;
            if (eb == 0u) memcpy(ctx->out + (size_t)i * 8u, tmp, sizeof tmp);
            if ((local_err & 1u) != 0u) break;
        }
        if ((local_err & 1u) != 0u) break;
    }
    for (; i < e && (local_err & 1u) == 0u; i++) {
        float tmp[8];
        const uint32_t eb = eval_one_device(
            ctx->types[i], ctx->voltages + (size_t)i * 4u,
            ctx->model + (size_t)i * 8u, ctx->use_pnjlim, tmp);
        local_err |= eb;
        if (eb == 0u) memcpy(ctx->out + (size_t)i * 8u, tmp, sizeof tmp);
    }
    if (local_err != 0u) {
        atomic_fetch_or_explicit(&ctx->err_bits, local_err,
                                 memory_order_relaxed);
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_circuit_cpu_device_eval_range(const uint32_t *types, const float *voltages,
                                 const float *model, float *out,
                                 const bm_circuit_device_params *p, uint32_t d0,
                                 uint32_t d1)
{
    if (d0 >= d1) return BM_OK;
    const uint32_t count = d1 - d0;
    const uint32_t nt = resolve_threads(p->threads, count, 1024u);
    dev_eval_ctx ctx;
    ctx.types = types;
    ctx.voltages = voltages;
    ctx.model = model;
    ctx.out = out;
    ctx.d0 = d0;
    ctx.d1 = d1;
    ctx.parts = nt;
    ctx.use_pnjlim = (p->flags & BM_CIRCUIT_FLAG_PNJLIM) != 0u ? 1 : 0;
    atomic_init(&ctx.err_bits, 0u);
    if (nt == 1u) {
        dev_eval_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(dev_eval_part, &ctx, nt);
    }
    return err_bits_to_status(
        atomic_load_explicit(&ctx.err_bits, memory_order_relaxed));
}

bm_status bm_cpu_circuit_device_eval_f32(
    const uint32_t *types, const float *voltages, const float *model,
    float *out, const bm_circuit_device_params *params, bm_circuit_info *info)
{
    bm_status st = bm_circuit_device_params_check(params);
    if (st != BM_OK) return st;
    if (types == NULL || voltages == NULL || model == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t n = params->n_dev;
    if (ptr_ranges_overlap(out, n * 32u, types, n * 4u) ||
        ptr_ranges_overlap(out, n * 32u, voltages, n * 16u) ||
        ptr_ranges_overlap(out, n * 32u, model, n * 32u)) {
        return BM_ERR_ARG;
    }
    st = bm_circuit_cpu_device_eval_range(types, voltages, model, out, params,
                                          0u, params->n_dev);
    if (st != BM_OK) return st;
    double rms = 0.0, pk = 0.0;
    st = bm_circuit_stats_f32(out, n * 8u, 0, &rms, &pk);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_dev;
        info->output_rms = rms;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Dense Small MNA Partial-Pivoted LU Factorization & Solve (N <= 48)
// ---------------------------------------------------------------------------

// Solves A * x = b in-place (A is [n, n] row-major, b is [n], x written to x).
// Returns error bits: 0 OK, 1 NONFINITE, 2 SINGULAR (RANGE).
static uint32_t lu_solve_real(float *A, float *rhs, float *x, uint32_t n)
{
    uint32_t perm[BM_CIRCUIT_MAX_MNA];
    for (uint32_t i = 0u; i < n; i++) perm[i] = i;

    for (uint32_t k = 0u; k < n; k++) {
        uint32_t piv = k;
        float mx = -1.0f;
        for (uint32_t i = k; i < n; i++) {
            const float v = A[i * n + k];
            if (!isfinite(v)) return 1u;
            const float av = fabsf(v);
            if (av > mx) {
                mx = av;
                piv = i;
            }
        }
        if (!(mx > BM_CIRCUIT_MIN_PIVOT)) return 2u;
        if (piv != k) {
            const uint32_t tp = perm[k];
            perm[k] = perm[piv];
            perm[piv] = tp;
            float *rk = A + k * n;
            float *rp = A + piv * n;
            for (uint32_t j = 0u; j < n; j++) {
                const float t = rk[j];
                rk[j] = rp[j];
                rp[j] = t;
            }
            const float tb = rhs[k];
            rhs[k] = rhs[piv];
            rhs[piv] = tb;
        }
        const float diag = A[k * n + k];
        const float inv_d = 1.0f / diag;
        if (!isfinite(inv_d)) return 1u;
        const float *rk = A + k * n;
        for (uint32_t i = k + 1u; i < n; i++) {
            float *ri = A + i * n;
            const float mult = ri[k] * inv_d;
            if (!isfinite(mult)) return 1u;
            ri[k] = mult;
            uint32_t j = k + 1u;
            const float32x4_t vm = vdupq_n_f32(mult);
            for (; j + 4u <= n; j += 4u) {
                float32x4_t aij = vld1q_f32(ri + j);
                float32x4_t akj = vld1q_f32(rk + j);
                vst1q_f32(ri + j, vfmsq_f32(aij, vm, akj));
            }
            for (; j < n; j++) ri[j] -= mult * rk[j];
            rhs[i] -= mult * rhs[k];
        }
    }

    for (int i = (int)n - 1; i >= 0; i--) {
        const uint32_t ui = (uint32_t)i;
        const float *ri = A + ui * n;
        float s = rhs[ui];
        for (uint32_t j = ui + 1u; j < n; j++) s -= ri[j] * x[j];
        const float xi = s / ri[ui];
        if (!isfinite(xi)) return 1u;
        x[ui] = xi;
    }
    return 0u;
}

// Factor-only LU (for linear transient reuse) + back-solve helper.
static uint32_t lu_factor_real(float *A, uint32_t *perm, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) perm[i] = i;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t piv = k;
        float mx = -1.0f;
        for (uint32_t i = k; i < n; i++) {
            const float v = A[i * n + k];
            if (!isfinite(v)) return 1u;
            const float av = fabsf(v);
            if (av > mx) {
                mx = av;
                piv = i;
            }
        }
        if (!(mx > BM_CIRCUIT_MIN_PIVOT)) return 2u;
        if (piv != k) {
            const uint32_t tp = perm[k];
            perm[k] = perm[piv];
            perm[piv] = tp;
            float *rk = A + k * n;
            float *rp = A + piv * n;
            for (uint32_t j = 0u; j < n; j++) {
                const float t = rk[j];
                rk[j] = rp[j];
                rp[j] = t;
            }
        }
        const float inv_d = 1.0f / A[k * n + k];
        if (!isfinite(inv_d)) return 1u;
        const float *rk = A + k * n;
        for (uint32_t i = k + 1u; i < n; i++) {
            float *ri = A + i * n;
            const float mult = ri[k] * inv_d;
            if (!isfinite(mult)) return 1u;
            ri[k] = mult;
            uint32_t j = k + 1u;
            const float32x4_t vm = vdupq_n_f32(mult);
            for (; j + 4u <= n; j += 4u) {
                vst1q_f32(ri + j,
                          vfmsq_f32(vld1q_f32(ri + j), vm, vld1q_f32(rk + j)));
            }
            for (; j < n; j++) ri[j] -= mult * rk[j];
        }
    }
    return 0u;
}

static uint32_t lu_backsolve_real(const float *LU, const uint32_t *perm,
                                  const float *rhs, float *x, uint32_t n)
{
    float y[BM_CIRCUIT_MAX_MNA];
    for (uint32_t i = 0u; i < n; i++) {
        float s = rhs[perm[i]];
        const float *ri = LU + i * n;
        for (uint32_t j = 0u; j < i; j++) s -= ri[j] * y[j];
        if (!isfinite(s)) return 1u;
        y[i] = s;
    }
    for (int i = (int)n - 1; i >= 0; i--) {
        const uint32_t ui = (uint32_t)i;
        const float *ri = LU + ui * n;
        float s = y[ui];
        for (uint32_t j = ui + 1u; j < n; j++) s -= ri[j] * x[j];
        const float xi = s / ri[ui];
        if (!isfinite(xi)) return 1u;
        x[ui] = xi;
    }
    return 0u;
}

// Validate nonlinear topology & parameters for one circuit.
// Preserves NONFINITE > RANGE priority strictly!
static uint32_t validate_ckt_nl(const bm_circuit_nl_topo *topo,
                                const float *nl_params, uint32_t n_nl,
                                uint32_t n_mna)
{
    uint32_t eb = 0u;
    for (uint32_t d = 0u; d < n_nl; d++) {
        const float *p = nl_params + (size_t)d * 8u;
        for (int k = 0; k < 8; k++) {
            if (!isfinite(p[k])) return 1u;
        }
        const bm_circuit_nl_topo t = topo[d];
        const int32_t lim = (int32_t)n_mna;
        if (t.type > BM_CIRCUIT_DEV_PNP) {
            eb |= 2u;
            continue;
        }
        if (t.n0 < -1 || t.n0 >= lim || t.n1 < -1 || t.n1 >= lim ||
            t.n2 < -1 || t.n2 >= lim || t.n3 < -1 || t.n3 >= lim) {
            eb |= 2u;
            continue;
        }
        float z4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float tmp[8];
        eb |= eval_one_device(t.type, z4, p, 0, tmp);
    }
    return eb;
}

// Stamp nonlinear devices into residual f[n_mna] and (if J != NULL) Jacobian J[n_mna*n_mna].
static uint32_t stamp_nl_devices(const bm_circuit_nl_topo *topo,
                                 const float *nl_params, uint32_t n_nl,
                                 const float *v, float *f, float *J,
                                 uint32_t n_mna)
{
    for (uint32_t d = 0u; d < n_nl; d++) {
        const bm_circuit_nl_topo t = topo[d];
        const float *p = nl_params + (size_t)d * 8u;
        float tv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float out[8];
        if (t.type == BM_CIRCUIT_DEV_DIODE) {
            const float va = (t.n0 >= 0) ? v[t.n0] : 0.0f;
            const float vc = (t.n1 >= 0) ? v[t.n1] : 0.0f;
            tv[0] = va - vc;
            const uint32_t eb = eval_one_device(t.type, tv, p, 0, out);
            if (eb != 0u) return eb;
            const float id = out[0], gd = out[1];
            if (t.n0 >= 0) f[t.n0] += id;
            if (t.n1 >= 0) f[t.n1] -= id;
            if (J != NULL) {
                if (t.n0 >= 0) {
                    J[(uint32_t)t.n0 * n_mna + (uint32_t)t.n0] += gd;
                    if (t.n1 >= 0) {
                        J[(uint32_t)t.n0 * n_mna + (uint32_t)t.n1] -= gd;
                    }
                }
                if (t.n1 >= 0) {
                    J[(uint32_t)t.n1 * n_mna + (uint32_t)t.n1] += gd;
                    if (t.n0 >= 0) {
                        J[(uint32_t)t.n1 * n_mna + (uint32_t)t.n0] -= gd;
                    }
                }
            }
        } else if (t.type == BM_CIRCUIT_DEV_NMOS ||
                   t.type == BM_CIRCUIT_DEV_PMOS) {
            tv[0] = (t.n0 >= 0) ? v[t.n0] : 0.0f; // G
            tv[1] = (t.n1 >= 0) ? v[t.n1] : 0.0f; // D
            tv[2] = (t.n2 >= 0) ? v[t.n2] : 0.0f; // S
            tv[3] = (t.n3 >= 0) ? v[t.n3] : 0.0f; // B
            const uint32_t eb = eval_one_device(t.type, tv, p, 0, out);
            if (eb != 0u) return eb;
            const float ids = out[0], gm = out[1], gds = out[2], gmb = out[3];
            const float gs = -(gm + gds + gmb);
            if (t.n1 >= 0) f[t.n1] += ids;
            if (t.n2 >= 0) f[t.n2] -= ids;
            if (J != NULL) {
                if (t.n1 >= 0) {
                    float *rd = J + (uint32_t)t.n1 * n_mna;
                    if (t.n0 >= 0) rd[t.n0] += gm;
                    rd[t.n1] += gds;
                    if (t.n2 >= 0) rd[t.n2] += gs;
                    if (t.n3 >= 0) rd[t.n3] += gmb;
                }
                if (t.n2 >= 0) {
                    float *rs = J + (uint32_t)t.n2 * n_mna;
                    if (t.n0 >= 0) rs[t.n0] -= gm;
                    if (t.n1 >= 0) rs[t.n1] -= gds;
                    rs[t.n2] -= gs;
                    if (t.n3 >= 0) rs[t.n3] -= gmb;
                }
            }
        } else { // NPN / PNP
            tv[0] = (t.n0 >= 0) ? v[t.n0] : 0.0f; // C
            tv[1] = (t.n1 >= 0) ? v[t.n1] : 0.0f; // B
            tv[2] = (t.n2 >= 0) ? v[t.n2] : 0.0f; // E
            const uint32_t eb = eval_one_device(t.type, tv, p, 0, out);
            if (eb != 0u) return eb;
            const float ic = out[0], ib = out[1], gpi = out[2], gm = out[3];
            const float go = out[4], gmu = out[5], ie = out[6];
            if (t.n0 >= 0) f[t.n0] += ic;
            if (t.n1 >= 0) f[t.n1] += ib;
            if (t.n2 >= 0) f[t.n2] += ie;
            if (J != NULL) {
                if (t.n0 >= 0) {
                    float *rc = J + (uint32_t)t.n0 * n_mna;
                    rc[t.n0] += go;
                    if (t.n1 >= 0) rc[t.n1] += gm;
                    if (t.n2 >= 0) rc[t.n2] -= (gm + go);
                }
                if (t.n1 >= 0) {
                    float *rb = J + (uint32_t)t.n1 * n_mna;
                    if (t.n0 >= 0) rb[t.n0] -= gmu;
                    rb[t.n1] += gpi;
                    if (t.n2 >= 0) rb[t.n2] -= (gpi - gmu);
                }
                if (t.n2 >= 0) {
                    float *re = J + (uint32_t)t.n2 * n_mna;
                    if (t.n0 >= 0) re[t.n0] -= (go - gmu);
                    if (t.n1 >= 0) re[t.n1] -= (gm + gpi);
                    re[t.n2] += (gm + go + gpi - gmu);
                }
            }
        }
    }
    return 0u;
}

// Step damping via max voltage change + optional SPICE pnjlim step scaling.
static float compute_nr_damping(const bm_circuit_nl_topo *topo,
                                const float *nl_params, uint32_t n_nl,
                                const float *v, const float *dv, uint32_t n_mna,
                                float vstep_max, int use_pnjlim)
{
    float dv_max = 0.0f;
    for (uint32_t i = 0u; i < n_mna; i++) {
        const float a = fabsf(dv[i]);
        if (a > dv_max) dv_max = a;
    }
    float alpha = (dv_max > vstep_max && dv_max > 0.0f)
                      ? (vstep_max / dv_max)
                      : 1.0f;
    if (use_pnjlim && n_nl > 0u) {
        for (uint32_t d = 0u; d < n_nl; d++) {
            const bm_circuit_nl_topo t = topo[d];
            const float *p = nl_params + (size_t)d * 8u;
            if (t.type == BM_CIRCUIT_DEV_DIODE) {
                const float isat = p[0], nvt = p[1];
                const float arg = nvt / ((float)CKT_SQRT2 * isat);
                const float vcrit = nvt * logf(arg > 1.0f ? arg : 1.0f);
                const float va0 = (t.n0 >= 0) ? v[t.n0] : 0.0f;
                const float vc0 = (t.n1 >= 0) ? v[t.n1] : 0.0f;
                const float dva = (t.n0 >= 0) ? dv[t.n0] : 0.0f;
                const float dvc = (t.n1 >= 0) ? dv[t.n1] : 0.0f;
                const float vd0 = va0 - vc0;
                const float dvd = dva - dvc;
                const float vd_try = vd0 + alpha * dvd;
                const float vd_lim = spice_pnjlim(vd_try, vd0, nvt, vcrit);
                if (fabsf(dvd) > 1.0e-12f && fabsf(vd_lim - vd_try) > 1.0e-9f) {
                    const float a_d = (vd_lim - vd0) / dvd;
                    if (a_d > 0.01f && a_d < alpha) alpha = a_d;
                }
            } else if (t.type == BM_CIRCUIT_DEV_NPN ||
                       t.type == BM_CIRCUIT_DEV_PNP) {
                const float s = (t.type == BM_CIRCUIT_DEV_NPN) ? 1.0f : -1.0f;
                const float isat = p[0], nvt = p[3];
                const float arg = nvt / ((float)CKT_SQRT2 * isat);
                const float vcrit = nvt * logf(arg > 1.0f ? arg : 1.0f);
                const float vb0 = (t.n1 >= 0) ? v[t.n1] : 0.0f;
                const float ve0 = (t.n2 >= 0) ? v[t.n2] : 0.0f;
                const float dvb = (t.n1 >= 0) ? dv[t.n1] : 0.0f;
                const float dve = (t.n2 >= 0) ? dv[t.n2] : 0.0f;
                const float vbe0 = s * (vb0 - ve0);
                const float dvbe = s * (dvb - dve);
                const float vbe_try = vbe0 + alpha * dvbe;
                const float vbe_lim = spice_pnjlim(vbe_try, vbe0, nvt, vcrit);
                if (fabsf(dvbe) > 1.0e-12f &&
                    fabsf(vbe_lim - vbe_try) > 1.0e-9f) {
                    const float a_d = (vbe_lim - vbe0) / dvbe;
                    if (a_d > 0.01f && a_d < alpha) alpha = a_d;
                }
            }
        }
    }
    return alpha;
}

// ---------------------------------------------------------------------------
// Pillar 2: Batched Nonlinear DC Operating-Point Newton-Raphson MNA Solver
// ---------------------------------------------------------------------------

typedef struct dc_solve_ctx {
    const float *g_lin;
    const float *i_src;
    const bm_circuit_nl_topo *nl_topo;
    const float *nl_params;
    const float *v_init;
    float *v_out;
    uint32_t c0;
    uint32_t c1;
    uint32_t n_mna;
    uint32_t n_nl;
    uint32_t n_vnodes;
    uint32_t max_iters;
    float vtol;
    float itol;
    float vstep_max;
    int use_pnjlim;
    int use_gmin;
    int shared_topo;
    uint32_t parts;
    _Atomic uint32_t err_bits;
    _Atomic uint32_t max_iters_used;
    _Atomic uint32_t converged_count;
    _Atomic uint32_t total_nr_iters;
    double part_max_res[BM_CIRCUIT_MAX_THREADS];
} dc_solve_ctx;

static uint32_t dc_nr_loop(const float *G, const float *Isrc,
                           const bm_circuit_nl_topo *topo, const float *nlp,
                           uint32_t n_mna, uint32_t n_nl, uint32_t n_vnodes,
                           uint32_t max_iters, float vtol, float itol,
                           float vstep_max, int use_pnjlim, float gmin_shunt,
                           float *v, uint32_t *iters_out, int *conv_out,
                           float *res_out)
{
    float J[BM_CIRCUIT_MAX_MNA * BM_CIRCUIT_MAX_MNA];
    float f[BM_CIRCUIT_MAX_MNA];
    float rhs[BM_CIRCUIT_MAX_MNA];
    float dv[BM_CIRCUIT_MAX_MNA];
    uint32_t it = 0u;
    int conv = 0;
    float final_res = 0.0f;

    for (; it < max_iters; it++) {
        memcpy(J, G, (size_t)n_mna * n_mna * sizeof(float));
        for (uint32_t i = 0u; i < n_mna; i++) {
            const float *gi = G + i * n_mna;
            float s = -Isrc[i];
            for (uint32_t j = 0u; j < n_mna; j++) s += gi[j] * v[j];
            if (gmin_shunt > 0.0f && i < n_vnodes) {
                s += gmin_shunt * v[i];
                J[i * n_mna + i] += gmin_shunt;
            }
            f[i] = s;
        }
        if (n_nl > 0u) {
            const uint32_t eb =
                stamp_nl_devices(topo, nlp, n_nl, v, f, J, n_mna);
            if (eb != 0u) return eb;
        }
        float res_inf = 0.0f;
        for (uint32_t i = 0u; i < n_mna; i++) {
            if (!isfinite(f[i])) return 1u;
            const float af = fabsf(f[i]);
            if (af > res_inf) res_inf = af;
            rhs[i] = -f[i];
        }
        final_res = res_inf;
        if (res_inf == 0.0f) {
            conv = 1;
            break;
        }
        const uint32_t lue = lu_solve_real(J, rhs, dv, n_mna);
        if (lue != 0u) return lue;

        const float alpha = compute_nr_damping(topo, nlp, n_nl, v, dv, n_mna,
                                               vstep_max, use_pnjlim);
        float dv_inf = 0.0f;
        float v_inf = 0.0f;
        for (uint32_t i = 0u; i < n_mna; i++) {
            const float step = alpha * dv[i];
            v[i] += step;
            if (!isfinite(v[i])) return 1u;
            const float as = fabsf(step);
            const float av = fabsf(v[i]);
            if (as > dv_inf) dv_inf = as;
            if (av > v_inf) v_inf = av;
        }

        if (n_nl == 0u || dv_inf <= vtol * (1.0f + v_inf)) {
            // Re-evaluate residual at updated v to certify exact convergence.
            float res_new = 0.0f;
            for (uint32_t i = 0u; i < n_mna; i++) {
                const float *gi = G + i * n_mna;
                float s = -Isrc[i];
                for (uint32_t j = 0u; j < n_mna; j++) s += gi[j] * v[j];
                if (gmin_shunt > 0.0f && i < n_vnodes) s += gmin_shunt * v[i];
                f[i] = s;
            }
            if (n_nl > 0u) {
                const uint32_t eb =
                    stamp_nl_devices(topo, nlp, n_nl, v, f, NULL, n_mna);
                if (eb != 0u) return eb;
            }
            for (uint32_t i = 0u; i < n_mna; i++) {
                if (!isfinite(f[i])) return 1u;
                const float af = fabsf(f[i]);
                if (af > res_new) res_new = af;
            }
            final_res = res_new;
            if (res_new <= itol) {
                it++;
                conv = 1;
                break;
            }
        }
    }
    *iters_out = it;
    *conv_out = conv;
    *res_out = final_res;
    return 0u;
}

static void dc_solve_part(void *vctx, uint32_t idx)
{
    dc_solve_ctx *ctx = (dc_solve_ctx *)vctx;
    const uint32_t total = ctx->c1 - ctx->c0;
    const uint32_t s =
        ctx->c0 + (uint32_t)(((uint64_t)total * idx) / ctx->parts);
    const uint32_t e =
        ctx->c0 + (uint32_t)(((uint64_t)total * (idx + 1u)) / ctx->parts);
    const uint32_t n = ctx->n_mna;
    const size_t n2 = (size_t)n * n;
    uint32_t local_err = 0u;
    uint32_t l_max_it = 0u, l_conv = 0u, l_tot_it = 0u;
    double l_max_res = 0.0;

    for (uint32_t c = s; c < e && (local_err & 1u) == 0u; c++) {
        const float *G = ctx->g_lin + (size_t)c * n2;
        const float *Isrc = ctx->i_src + (size_t)c * n;
        const bm_circuit_nl_topo *topo =
            (ctx->n_nl > 0u)
                ? (ctx->shared_topo ? ctx->nl_topo
                                    : ctx->nl_topo + (size_t)c * ctx->n_nl)
                : NULL;
        const float *nlp =
            (ctx->n_nl > 0u) ? (ctx->nl_params + (size_t)c * ctx->n_nl * 8u)
                             : NULL;

        // Validate ALL inputs for NONFINITE first!
        uint32_t c_err = 0u;
        for (size_t k = 0u; k < n2; k++) {
            if (!isfinite(G[k])) {
                c_err |= 1u;
                break;
            }
        }
        if ((c_err & 1u) == 0u) {
            for (uint32_t k = 0u; k < n; k++) {
                if (!isfinite(Isrc[k])) {
                    c_err |= 1u;
                    break;
                }
            }
        }
        if ((c_err & 1u) == 0u && ctx->v_init != NULL) {
            const float *vi = ctx->v_init + (size_t)c * n;
            for (uint32_t k = 0u; k < n; k++) {
                if (!isfinite(vi[k])) {
                    c_err |= 1u;
                    break;
                }
            }
        }
        if ((c_err & 1u) == 0u && ctx->n_nl > 0u) {
            c_err |= validate_ckt_nl(topo, nlp, ctx->n_nl, n);
        }
        if (c_err != 0u) {
            local_err |= c_err;
            continue;
        }

        float v[BM_CIRCUIT_MAX_MNA];
        if (ctx->v_init != NULL) {
            memcpy(v, ctx->v_init + (size_t)c * n, n * sizeof(float));
        } else {
            memset(v, 0, n * sizeof(float));
        }
        uint32_t it = 0u;
        int conv = 0;
        float res = 0.0f;
        uint32_t eb = dc_nr_loop(
            G, Isrc, topo, nlp, n, ctx->n_nl, ctx->n_vnodes, ctx->max_iters,
            ctx->vtol, ctx->itol, ctx->vstep_max, ctx->use_pnjlim, 0.0f, v, &it,
            &conv, &res);

        // Optional Gmin continuation stepping if direct Newton stalled/failed.
        if (ctx->use_gmin && (eb == 2u || (eb == 0u && !conv))) {
            static const float k_gmins[4] = {1.0e-2f, 1.0e-4f, 1.0e-6f, 0.0f};
            if (ctx->v_init != NULL) {
                memcpy(v, ctx->v_init + (size_t)c * n, n * sizeof(float));
            } else {
                memset(v, 0, n * sizeof(float));
            }
            uint32_t g_tot = 0u;
            eb = 0u;
            for (int gs = 0; gs < 4; gs++) {
                uint32_t git = 0u;
                eb = dc_nr_loop(G, Isrc, topo, nlp, n, ctx->n_nl, ctx->n_vnodes,
                                ctx->max_iters, ctx->vtol, ctx->itol,
                                ctx->vstep_max, ctx->use_pnjlim, k_gmins[gs], v,
                                &git, &conv, &res);
                g_tot += git;
                if (eb != 0u) break;
            }
            it = g_tot;
        }
        if (eb != 0u) {
            local_err |= eb;
            continue;
        }
        memcpy(ctx->v_out + (size_t)c * n, v, n * sizeof(float));
        if (it > l_max_it) l_max_it = it;
        if (conv) l_conv++;
        l_tot_it += it;
        if ((double)res > l_max_res) l_max_res = (double)res;
    }

    ctx->part_max_res[idx] = l_max_res;
    if (local_err != 0u) {
        atomic_fetch_or_explicit(&ctx->err_bits, local_err,
                                 memory_order_relaxed);
    }
    uint32_t prev =
        atomic_load_explicit(&ctx->max_iters_used, memory_order_relaxed);
    while (l_max_it > prev &&
           !atomic_compare_exchange_weak_explicit(
               &ctx->max_iters_used, &prev, l_max_it, memory_order_relaxed,
               memory_order_relaxed)) {
    }
    atomic_fetch_add_explicit(&ctx->converged_count, l_conv,
                              memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->total_nr_iters, l_tot_it,
                              memory_order_relaxed);
}

__attribute__((visibility("hidden"))) bm_status
bm_circuit_cpu_dc_solve_range(const float *g_lin, const float *i_src,
                              const bm_circuit_nl_topo *nl_topo,
                              const float *nl_params, const float *v_init,
                              float *v_out, const bm_circuit_dc_params *p,
                              uint32_t c0, uint32_t c1, uint32_t *max_iters_out,
                              uint32_t *conv_out, uint32_t *tot_iters_out,
                              double *max_res_out)
{
    if (c0 >= c1) return BM_OK;
    const uint32_t count = c1 - c0;
    const uint32_t nt = resolve_threads(p->threads, count, 8u);
    dc_solve_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.g_lin = g_lin;
    ctx.i_src = i_src;
    ctx.nl_topo = nl_topo;
    ctx.nl_params = nl_params;
    ctx.v_init = v_init;
    ctx.v_out = v_out;
    ctx.c0 = c0;
    ctx.c1 = c1;
    ctx.n_mna = p->n_mna;
    ctx.n_nl = p->n_nl;
    ctx.n_vnodes = p->n_vnodes == 0u ? p->n_mna : p->n_vnodes;
    ctx.max_iters = p->max_iters == 0u ? BM_CIRCUIT_DEFAULT_NR_ITERS
                                       : p->max_iters;
    ctx.vtol = p->vtol == 0.0f ? BM_CIRCUIT_DEFAULT_VTOL : p->vtol;
    ctx.itol = p->itol == 0.0f ? BM_CIRCUIT_DEFAULT_ITOL : p->itol;
    ctx.vstep_max =
        p->vstep_max == 0.0f ? BM_CIRCUIT_DEFAULT_VSTEP_MAX : p->vstep_max;
    ctx.use_pnjlim = (p->flags & BM_CIRCUIT_FLAG_PNJLIM) != 0u ? 1 : 0;
    ctx.use_gmin = (p->flags & BM_CIRCUIT_FLAG_GMIN_STEP) != 0u ? 1 : 0;
    ctx.shared_topo = (p->flags & BM_CIRCUIT_FLAG_SHARED_TOPO) != 0u ? 1 : 0;
    ctx.parts = nt;
    atomic_init(&ctx.err_bits, 0u);
    atomic_init(&ctx.max_iters_used, 0u);
    atomic_init(&ctx.converged_count, 0u);
    atomic_init(&ctx.total_nr_iters, 0u);

    if (nt == 1u) {
        dc_solve_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(dc_solve_part, &ctx, nt);
    }
    const bm_status st = err_bits_to_status(
        atomic_load_explicit(&ctx.err_bits, memory_order_relaxed));
    if (st != BM_OK) return st;
    if (max_iters_out != NULL) {
        *max_iters_out =
            atomic_load_explicit(&ctx.max_iters_used, memory_order_relaxed);
    }
    if (conv_out != NULL) {
        *conv_out =
            atomic_load_explicit(&ctx.converged_count, memory_order_relaxed);
    }
    if (tot_iters_out != NULL) {
        *tot_iters_out =
            atomic_load_explicit(&ctx.total_nr_iters, memory_order_relaxed);
    }
    if (max_res_out != NULL) {
        double mr = 0.0;
        for (uint32_t i = 0u; i < nt; i++) {
            if (ctx.part_max_res[i] > mr) mr = ctx.part_max_res[i];
        }
        *max_res_out = mr;
    }
    return BM_OK;
}

bm_status bm_cpu_circuit_dc_solve_f32(
    const float *g_lin, const float *i_src, const bm_circuit_nl_topo *nl_topo,
    const float *nl_params, const float *v_init, float *v_out,
    const bm_circuit_dc_params *params, bm_circuit_info *info)
{
    bm_status st = bm_circuit_dc_params_check(params);
    if (st != BM_OK) return st;
    if (g_lin == NULL || i_src == NULL || v_out == NULL) return BM_ERR_ARG;
    if (params->n_nl > 0u && (nl_topo == NULL || nl_params == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t nc = params->n_ckt, n = params->n_mna;
    const size_t vbytes = nc * n * sizeof(float);
    const size_t gbytes = nc * n * n * sizeof(float);
    const size_t tbytes = ((params->flags & BM_CIRCUIT_FLAG_SHARED_TOPO) != 0u
                               ? (size_t)params->n_nl
                               : nc * params->n_nl) *
                          sizeof(bm_circuit_nl_topo);
    const size_t pbytes = nc * params->n_nl * 8u * sizeof(float);
    if (ptr_ranges_overlap(v_out, vbytes, g_lin, gbytes) ||
        ptr_ranges_overlap(v_out, vbytes, i_src, vbytes) ||
        ptr_ranges_overlap(v_out, vbytes, v_init, vbytes) ||
        (params->n_nl > 0u &&
         (ptr_ranges_overlap(v_out, vbytes, nl_topo, tbytes) ||
          ptr_ranges_overlap(v_out, vbytes, nl_params, pbytes)))) {
        return BM_ERR_ARG;
    }
    uint32_t max_it = 0u, conv = 0u, tot_it = 0u;
    double max_res = 0.0;
    st = bm_circuit_cpu_dc_solve_range(g_lin, i_src, nl_topo, nl_params, v_init,
                                       v_out, params, 0u, params->n_ckt,
                                       &max_it, &conv, &tot_it, &max_res);
    if (st != BM_OK) return st;
    double rms = 0.0, pk = 0.0;
    st = bm_circuit_stats_f32(v_out, nc * n, 0, &rms, &pk);
    if (st != BM_OK) return st;
    if (!isfinite(max_res)) return BM_ERR_NONFINITE;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_ckt;
        info->iters_used = max_it;
        info->converged_count = conv;
        info->total_nr_iters = tot_it;
        info->final_rel_res = max_res;
        info->output_rms = rms;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Multi-Step Nonlinear L-Stable TR-BDF2 & Backward-Euler Transient
// ---------------------------------------------------------------------------

typedef struct transient_ctx {
    const float *g_lin;
    const float *c_mat;
    const float *u_dc;
    const float *u_ac;
    const bm_circuit_nl_topo *nl_topo;
    const float *nl_params;
    const float *x0;
    float *x_out;
    float *probe_out;
    uint32_t c0;
    uint32_t c1;
    uint32_t n_mna;
    uint32_t n_nl;
    uint32_t n_steps;
    bm_circuit_integrator integrator;
    float dt;
    float omega_src;
    float phi_src;
    uint32_t max_nr_iters;
    float vtol;
    float itol;
    float vstep_max;
    uint32_t probe_node;
    int use_pnjlim;
    int shared_topo;
    uint32_t parts;
    _Atomic uint32_t err_bits;
    _Atomic uint32_t max_iters_used;
    _Atomic uint32_t converged_count;
    _Atomic uint32_t total_nr_iters;
} transient_ctx;

// Solve nonlinear stage: alpha_c * C * x + G * x + i_nl(x) = rhs_eff.
static uint32_t transient_stage_nr(
    const float *G, const float *C, const bm_circuit_nl_topo *topo,
    const float *nlp, uint32_t n, uint32_t n_nl, float alpha_c,
    const float *rhs_eff, uint32_t max_nr, float vtol, float itol,
    float vstep_max, int use_pnjlim, float *x, uint32_t *it_out, int *conv_out)
{
    float J[BM_CIRCUIT_MAX_MNA * BM_CIRCUIT_MAX_MNA];
    float f[BM_CIRCUIT_MAX_MNA];
    float rhs[BM_CIRCUIT_MAX_MNA];
    float dv[BM_CIRCUIT_MAX_MNA];
    uint32_t it = 0u;
    int conv = 0;

    for (; it < max_nr; it++) {
        for (uint32_t i = 0u; i < n; i++) {
            const float *gi = G + i * n;
            const float *ci = C + i * n;
            float *ji = J + i * n;
            float s = -rhs_eff[i];
            for (uint32_t j = 0u; j < n; j++) {
                const float aij = gi[j] + alpha_c * ci[j];
                ji[j] = aij;
                s += aij * x[j];
            }
            f[i] = s;
        }
        if (n_nl > 0u) {
            const uint32_t eb = stamp_nl_devices(topo, nlp, n_nl, x, f, J, n);
            if (eb != 0u) return eb;
        }
        float res_inf = 0.0f;
        for (uint32_t i = 0u; i < n; i++) {
            if (!isfinite(f[i])) return 1u;
            const float af = fabsf(f[i]);
            if (af > res_inf) res_inf = af;
            rhs[i] = -f[i];
        }
        if (res_inf == 0.0f) {
            conv = 1;
            break;
        }
        const uint32_t lue = lu_solve_real(J, rhs, dv, n);
        if (lue != 0u) return lue;
        const float alpha = compute_nr_damping(topo, nlp, n_nl, x, dv, n,
                                               vstep_max, use_pnjlim);
        float dv_inf = 0.0f, x_inf = 0.0f;
        for (uint32_t i = 0u; i < n; i++) {
            const float step = alpha * dv[i];
            x[i] += step;
            if (!isfinite(x[i])) return 1u;
            const float as = fabsf(step);
            const float ax = fabsf(x[i]);
            if (as > dv_inf) dv_inf = as;
            if (ax > x_inf) x_inf = ax;
        }
        if (dv_inf <= vtol * (1.0f + x_inf)) {
            // Certify residual at updated x.
            float rn = 0.0f;
            for (uint32_t i = 0u; i < n; i++) {
                const float *gi = G + i * n;
                const float *ci = C + i * n;
                float s = -rhs_eff[i];
                for (uint32_t j = 0u; j < n; j++) {
                    s += (gi[j] + alpha_c * ci[j]) * x[j];
                }
                f[i] = s;
            }
            if (n_nl > 0u) {
                const uint32_t eb =
                    stamp_nl_devices(topo, nlp, n_nl, x, f, NULL, n);
                if (eb != 0u) return eb;
            }
            for (uint32_t i = 0u; i < n; i++) {
                if (!isfinite(f[i])) return 1u;
                const float af = fabsf(f[i]);
                if (af > rn) rn = af;
            }
            if (rn <= itol) {
                it++;
                conv = 1;
                break;
            }
        }
    }
    *it_out = it;
    *conv_out = conv;
    return 0u;
}

static void transient_part(void *vctx, uint32_t idx)
{
    transient_ctx *ctx = (transient_ctx *)vctx;
    const uint32_t total = ctx->c1 - ctx->c0;
    const uint32_t s =
        ctx->c0 + (uint32_t)(((uint64_t)total * idx) / ctx->parts);
    const uint32_t e =
        ctx->c0 + (uint32_t)(((uint64_t)total * (idx + 1u)) / ctx->parts);
    const uint32_t n = ctx->n_mna;
    const size_t n2 = (size_t)n * n;
    uint32_t local_err = 0u;
    uint32_t l_max_it = 0u, l_conv = 0u, l_tot_it = 0u;

    const float h = ctx->dt;
    const float inv_h = 1.0f / h;
    const float gam = (float)CKT_TRBDF2_GAMMA;
    const float alpha_tr = (float)CKT_TRBDF2_ALPHA * inv_h;
    const float bg = (float)CKT_TRBDF2_BG * inv_h;
    const float bn = (float)CKT_TRBDF2_BN * inv_h;

    for (uint32_t c = s; c < e && (local_err & 1u) == 0u; c++) {
        const float *G = ctx->g_lin + (size_t)c * n2;
        const float *C = ctx->c_mat + (size_t)c * n2;
        const float *udc = ctx->u_dc + (size_t)c * n;
        const float *uac =
            (ctx->u_ac != NULL) ? (ctx->u_ac + (size_t)c * n) : NULL;
        const float *x0c = ctx->x0 + (size_t)c * n;
        const bm_circuit_nl_topo *topo =
            (ctx->n_nl > 0u)
                ? (ctx->shared_topo ? ctx->nl_topo
                                    : ctx->nl_topo + (size_t)c * ctx->n_nl)
                : NULL;
        const float *nlp =
            (ctx->n_nl > 0u) ? (ctx->nl_params + (size_t)c * ctx->n_nl * 8u)
                             : NULL;

        uint32_t c_err = 0u;
        for (size_t k = 0u; k < n2; k++) {
            if (!isfinite(G[k]) || !isfinite(C[k])) {
                c_err |= 1u;
                break;
            }
        }
        if ((c_err & 1u) == 0u) {
            for (uint32_t k = 0u; k < n; k++) {
                if (!isfinite(udc[k]) || !isfinite(x0c[k]) ||
                    (uac != NULL && !isfinite(uac[k]))) {
                    c_err |= 1u;
                    break;
                }
            }
        }
        if ((c_err & 1u) == 0u && ctx->n_nl > 0u) {
            c_err |= validate_ckt_nl(topo, nlp, ctx->n_nl, n);
        }
        if (c_err != 0u) {
            local_err |= c_err;
            continue;
        }

        // Dynamic-row mask (row i of C has any nonzero entry -> carries charge/flux).
        uint8_t dyn_row[BM_CIRCUIT_MAX_MNA];
        for (uint32_t i = 0u; i < n; i++) {
            int has_c = 0;
            const float *ci = C + i * n;
            for (uint32_t j = 0u; j < n; j++) {
                if (ci[j] != 0.0f) {
                    has_c = 1;
                    break;
                }
            }
            dyn_row[i] = (uint8_t)has_c;
        }

        float x[BM_CIRCUIT_MAX_MNA];
        float xg[BM_CIRCUIT_MAX_MNA];
        float q[BM_CIRCUIT_MAX_MNA];
        float qg[BM_CIRCUIT_MAX_MNA];
        float qd[BM_CIRCUIT_MAX_MNA];
        float rhs[BM_CIRCUIT_MAX_MNA];
        float f0[BM_CIRCUIT_MAX_MNA];
        memcpy(x, x0c, n * sizeof(float));

        // Linear fast path: factor (alpha_c * C + G) ONCE for all steps!
        float LU_lin[BM_CIRCUIT_MAX_MNA * BM_CIRCUIT_MAX_MNA];
        uint32_t perm_lin[BM_CIRCUIT_MAX_MNA];
        const float alpha_c =
            (ctx->integrator == BM_CIRCUIT_INTEG_TRBDF2) ? alpha_tr : inv_h;
        if (ctx->n_nl == 0u) {
            for (size_t k = 0u; k < n2; k++) {
                LU_lin[k] = G[k] + alpha_c * C[k];
            }
            const uint32_t fe = lu_factor_real(LU_lin, perm_lin, n);
            if (fe != 0u) {
                local_err |= fe;
                continue;
            }
        }

        // Initialize q = C * x and q_dot = -F(x0, 0) on dynamic rows for TR-BDF2.
        for (uint32_t i = 0u; i < n; i++) {
            const float *ci = C + i * n;
            float sq = 0.0f;
            for (uint32_t j = 0u; j < n; j++) sq += ci[j] * x[j];
            q[i] = sq;
        }
        if (ctx->integrator == BM_CIRCUIT_INTEG_TRBDF2) {
            const float s0 =
                (uac != NULL) ? sinf(ctx->phi_src) : 0.0f;
            for (uint32_t i = 0u; i < n; i++) {
                const float *gi = G + i * n;
                const float ui = udc[i] + (uac != NULL ? uac[i] * s0 : 0.0f);
                float sf = -ui;
                for (uint32_t j = 0u; j < n; j++) sf += gi[j] * x[j];
                f0[i] = sf;
            }
            if (ctx->n_nl > 0u) {
                const uint32_t eb =
                    stamp_nl_devices(topo, nlp, ctx->n_nl, x, f0, NULL, n);
                if (eb != 0u) {
                    local_err |= eb;
                    continue;
                }
            }
            for (uint32_t i = 0u; i < n; i++) {
                qd[i] = dyn_row[i] ? (-f0[i]) : 0.0f;
                if (!isfinite(qd[i]) || !isfinite(q[i])) {
                    c_err |= 1u;
                    break;
                }
            }
            if (c_err != 0u) {
                local_err |= c_err;
                continue;
            }
        }

        int all_conv = 1;
        uint32_t c_eb = 0u;
        for (uint32_t step = 0u; step < ctx->n_steps; step++) {
            const double t_n = (double)step * (double)h;
            if (ctx->integrator == BM_CIRCUIT_INTEG_TRBDF2) {
                // Stage 1: TR to t_{n + gamma}
                const float sg =
                    (uac != NULL)
                        ? sinf((float)((double)ctx->omega_src *
                                           (t_n + (double)gam * (double)h) +
                                       (double)ctx->phi_src))
                        : 0.0f;
                for (uint32_t i = 0u; i < n; i++) {
                    const float ui =
                        udc[i] + (uac != NULL ? uac[i] * sg : 0.0f);
                    rhs[i] = ui + alpha_tr * q[i] + qd[i];
                }
                memcpy(xg, x, n * sizeof(float));
                if (ctx->n_nl == 0u) {
                    c_eb = lu_backsolve_real(LU_lin, perm_lin, rhs, xg, n);
                    l_tot_it++;
                    if (1u > l_max_it) l_max_it = 1u;
                } else {
                    uint32_t it1 = 0u;
                    int cv1 = 0;
                    c_eb = transient_stage_nr(
                        G, C, topo, nlp, n, ctx->n_nl, alpha_tr, rhs,
                        ctx->max_nr_iters, ctx->vtol, ctx->itol, ctx->vstep_max,
                        ctx->use_pnjlim, xg, &it1, &cv1);
                    if (it1 > l_max_it) l_max_it = it1;
                    l_tot_it += it1;
                    if (!cv1) all_conv = 0;
                }
                if (c_eb != 0u) break;

                for (uint32_t i = 0u; i < n; i++) {
                    const float *ci = C + i * n;
                    float sq = 0.0f;
                    for (uint32_t j = 0u; j < n; j++) sq += ci[j] * xg[j];
                    qg[i] = sq;
                }

                // Stage 2: BDF2 to t_{n + 1}
                const float s1 =
                    (uac != NULL)
                        ? sinf((float)((double)ctx->omega_src *
                                           ((double)(step + 1u) * (double)h) +
                                       (double)ctx->phi_src))
                        : 0.0f;
                for (uint32_t i = 0u; i < n; i++) {
                    const float ui =
                        udc[i] + (uac != NULL ? uac[i] * s1 : 0.0f);
                    rhs[i] = ui + bg * qg[i] - bn * q[i];
                }
                memcpy(x, xg, n * sizeof(float));
                if (ctx->n_nl == 0u) {
                    c_eb = lu_backsolve_real(LU_lin, perm_lin, rhs, x, n);
                    l_tot_it++;
                    if (1u > l_max_it) l_max_it = 1u;
                } else {
                    uint32_t it2 = 0u;
                    int cv2 = 0;
                    c_eb = transient_stage_nr(
                        G, C, topo, nlp, n, ctx->n_nl, alpha_tr, rhs,
                        ctx->max_nr_iters, ctx->vtol, ctx->itol, ctx->vstep_max,
                        ctx->use_pnjlim, x, &it2, &cv2);
                    if (it2 > l_max_it) l_max_it = it2;
                    l_tot_it += it2;
                    if (!cv2) all_conv = 0;
                }
                if (c_eb != 0u) break;

                for (uint32_t i = 0u; i < n; i++) {
                    const float *ci = C + i * n;
                    float sq = 0.0f;
                    for (uint32_t j = 0u; j < n; j++) sq += ci[j] * x[j];
                    const float qnew = sq;
                    const float qd_new =
                        dyn_row[i] ? (alpha_tr * qnew - bg * qg[i] + bn * q[i])
                                   : 0.0f;
                    if (!isfinite(qnew) || !isfinite(qd_new)) {
                        c_eb = 1u;
                        break;
                    }
                    q[i] = qnew;
                    qd[i] = qd_new;
                }
                if (c_eb != 0u) break;
            } else {
                // Backward Euler step to t_{n + 1}
                const float s1 =
                    (uac != NULL)
                        ? sinf((float)((double)ctx->omega_src *
                                           ((double)(step + 1u) * (double)h) +
                                       (double)ctx->phi_src))
                        : 0.0f;
                for (uint32_t i = 0u; i < n; i++) {
                    const float ui =
                        udc[i] + (uac != NULL ? uac[i] * s1 : 0.0f);
                    rhs[i] = ui + inv_h * q[i];
                }
                if (ctx->n_nl == 0u) {
                    c_eb = lu_backsolve_real(LU_lin, perm_lin, rhs, x, n);
                    l_tot_it++;
                    if (1u > l_max_it) l_max_it = 1u;
                } else {
                    uint32_t it1 = 0u;
                    int cv1 = 0;
                    c_eb = transient_stage_nr(
                        G, C, topo, nlp, n, ctx->n_nl, inv_h, rhs,
                        ctx->max_nr_iters, ctx->vtol, ctx->itol, ctx->vstep_max,
                        ctx->use_pnjlim, x, &it1, &cv1);
                    if (it1 > l_max_it) l_max_it = it1;
                    l_tot_it += it1;
                    if (!cv1) all_conv = 0;
                }
                if (c_eb != 0u) break;
                for (uint32_t i = 0u; i < n; i++) {
                    const float *ci = C + i * n;
                    float sq = 0.0f;
                    for (uint32_t j = 0u; j < n; j++) sq += ci[j] * x[j];
                    if (!isfinite(sq)) {
                        c_eb = 1u;
                        break;
                    }
                    q[i] = sq;
                }
                if (c_eb != 0u) break;
            }
            if (ctx->probe_out != NULL) {
                ctx->probe_out[(size_t)c * ctx->n_steps + step] =
                    x[ctx->probe_node];
            }
        }

        if (c_eb != 0u) {
            local_err |= c_eb;
            continue;
        }
        memcpy(ctx->x_out + (size_t)c * n, x, n * sizeof(float));
        if (all_conv) l_conv++;
    }

    if (local_err != 0u) {
        atomic_fetch_or_explicit(&ctx->err_bits, local_err,
                                 memory_order_relaxed);
    }
    uint32_t prev =
        atomic_load_explicit(&ctx->max_iters_used, memory_order_relaxed);
    while (l_max_it > prev &&
           !atomic_compare_exchange_weak_explicit(
               &ctx->max_iters_used, &prev, l_max_it, memory_order_relaxed,
               memory_order_relaxed)) {
    }
    atomic_fetch_add_explicit(&ctx->converged_count, l_conv,
                              memory_order_relaxed);
    atomic_fetch_add_explicit(&ctx->total_nr_iters, l_tot_it,
                              memory_order_relaxed);
}

__attribute__((visibility("hidden"))) bm_status
bm_circuit_cpu_transient_range(
    const float *g_lin, const float *c_mat, const float *u_dc,
    const float *u_ac, const bm_circuit_nl_topo *nl_topo,
    const float *nl_params, const float *x0, float *x_out, float *probe_out,
    const bm_circuit_transient_params *p, uint32_t c0, uint32_t c1,
    uint32_t *max_iters_out, uint32_t *conv_out, uint32_t *tot_iters_out)
{
    if (c0 >= c1) return BM_OK;
    const uint32_t count = c1 - c0;
    const uint32_t nt = resolve_threads(p->threads, count, 4u);
    transient_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.g_lin = g_lin;
    ctx.c_mat = c_mat;
    ctx.u_dc = u_dc;
    ctx.u_ac = u_ac;
    ctx.nl_topo = nl_topo;
    ctx.nl_params = nl_params;
    ctx.x0 = x0;
    ctx.x_out = x_out;
    ctx.probe_out = probe_out;
    ctx.c0 = c0;
    ctx.c1 = c1;
    ctx.n_mna = p->n_mna;
    ctx.n_nl = p->n_nl;
    ctx.n_steps = p->n_steps;
    ctx.integrator = p->integrator;
    ctx.dt = p->dt;
    ctx.omega_src = p->omega_src;
    ctx.phi_src = p->phi_src;
    ctx.max_nr_iters = p->max_nr_iters == 0u ? BM_CIRCUIT_DEFAULT_TR_NR_ITERS
                                             : p->max_nr_iters;
    ctx.vtol = p->vtol == 0.0f ? BM_CIRCUIT_DEFAULT_VTOL : p->vtol;
    ctx.itol = p->itol == 0.0f ? BM_CIRCUIT_DEFAULT_ITOL : p->itol;
    ctx.vstep_max =
        p->vstep_max == 0.0f ? BM_CIRCUIT_DEFAULT_VSTEP_MAX : p->vstep_max;
    ctx.probe_node = p->probe_node;
    ctx.use_pnjlim = (p->flags & BM_CIRCUIT_FLAG_PNJLIM) != 0u ? 1 : 0;
    ctx.shared_topo = (p->flags & BM_CIRCUIT_FLAG_SHARED_TOPO) != 0u ? 1 : 0;
    ctx.parts = nt;
    atomic_init(&ctx.err_bits, 0u);
    atomic_init(&ctx.max_iters_used, 0u);
    atomic_init(&ctx.converged_count, 0u);
    atomic_init(&ctx.total_nr_iters, 0u);

    if (nt == 1u) {
        transient_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(transient_part, &ctx, nt);
    }
    const bm_status st = err_bits_to_status(
        atomic_load_explicit(&ctx.err_bits, memory_order_relaxed));
    if (st != BM_OK) return st;
    if (max_iters_out != NULL) {
        *max_iters_out =
            atomic_load_explicit(&ctx.max_iters_used, memory_order_relaxed);
    }
    if (conv_out != NULL) {
        *conv_out =
            atomic_load_explicit(&ctx.converged_count, memory_order_relaxed);
    }
    if (tot_iters_out != NULL) {
        *tot_iters_out =
            atomic_load_explicit(&ctx.total_nr_iters, memory_order_relaxed);
    }
    return BM_OK;
}

bm_status bm_cpu_circuit_transient_f32(
    const float *g_lin, const float *c_mat, const float *u_dc,
    const float *u_ac, const bm_circuit_nl_topo *nl_topo,
    const float *nl_params, const float *x0, float *x_out, float *probe_out,
    const bm_circuit_transient_params *params, bm_circuit_info *info)
{
    bm_status st = bm_circuit_transient_params_check(params);
    if (st != BM_OK) return st;
    if (g_lin == NULL || c_mat == NULL || u_dc == NULL || x0 == NULL ||
        x_out == NULL) {
        return BM_ERR_ARG;
    }
    if (params->n_nl > 0u && (nl_topo == NULL || nl_params == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t nc = params->n_ckt, n = params->n_mna;
    const size_t xbytes = nc * n * sizeof(float);
    const size_t gbytes = nc * n * n * sizeof(float);
    const size_t prbytes = nc * params->n_steps * sizeof(float);
    const size_t tbytes = ((params->flags & BM_CIRCUIT_FLAG_SHARED_TOPO) != 0u
                               ? (size_t)params->n_nl
                               : nc * params->n_nl) *
                          sizeof(bm_circuit_nl_topo);
    const size_t pbytes = nc * params->n_nl * 8u * sizeof(float);
    if (ptr_ranges_overlap(x_out, xbytes, g_lin, gbytes) ||
        ptr_ranges_overlap(x_out, xbytes, c_mat, gbytes) ||
        ptr_ranges_overlap(x_out, xbytes, u_dc, xbytes) ||
        ptr_ranges_overlap(x_out, xbytes, u_ac, xbytes) ||
        ptr_ranges_overlap(x_out, xbytes, x0, xbytes) ||
        ptr_ranges_overlap(x_out, xbytes, probe_out, prbytes) ||
        (params->n_nl > 0u &&
         (ptr_ranges_overlap(x_out, xbytes, nl_topo, tbytes) ||
          ptr_ranges_overlap(x_out, xbytes, nl_params, pbytes)))) {
        return BM_ERR_ARG;
    }
    if (probe_out != NULL) {
        if (ptr_ranges_overlap(probe_out, prbytes, g_lin, gbytes) ||
            ptr_ranges_overlap(probe_out, prbytes, c_mat, gbytes) ||
            ptr_ranges_overlap(probe_out, prbytes, u_dc, xbytes) ||
            ptr_ranges_overlap(probe_out, prbytes, u_ac, xbytes) ||
            ptr_ranges_overlap(probe_out, prbytes, x0, xbytes) ||
            (params->n_nl > 0u &&
             (ptr_ranges_overlap(probe_out, prbytes, nl_topo, tbytes) ||
              ptr_ranges_overlap(probe_out, prbytes, nl_params, pbytes)))) {
            return BM_ERR_ARG;
        }
    }
    uint32_t max_it = 0u, conv = 0u, tot_it = 0u;
    st = bm_circuit_cpu_transient_range(
        g_lin, c_mat, u_dc, u_ac, nl_topo, nl_params, x0, x_out, probe_out,
        params, 0u, params->n_ckt, &max_it, &conv, &tot_it);
    if (st != BM_OK) return st;
    double rms = 0.0, pk = 0.0;
    st = bm_circuit_stats_f32(x_out, nc * n, 0, &rms, &pk);
    if (st != BM_OK) return st;
    if (probe_out != NULL) {
        st = bm_circuit_stats_f32(probe_out, nc * params->n_steps, 0, NULL,
                                  NULL);
        if (st != BM_OK) return st;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_ckt;
        info->iters_used = max_it;
        info->converged_count = conv;
        info->total_nr_iters = tot_it;
        info->output_rms = rms;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Multi-Frequency Complex Small-Signal AC MNA Sweep
// ---------------------------------------------------------------------------

static inline void cdiv_safe(float ar, float ai, float br, float bi, float *qr,
                             float *qi)
{
    const float s = fmaxf(fabsf(br), fabsf(bi));
    if (!(s > 0.0f)) {
        *qr = NAN;
        *qi = NAN;
        return;
    }
    const float bsr = br / s, bsi = bi / s;
    const float m2 = bsr * bsr + bsi * bsi;
    const float asr = ar / s, asi = ai / s;
    *qr = (asr * bsr + asi * bsi) / m2;
    *qi = (asi * bsr - asr * bsi) / m2;
}

// Solves (G + j * w * C) * V = I via complex partial-pivoted LU.
static uint32_t lu_solve_complex(const float *G, const float *C, float omega,
                                 const float *irhs, float *vout, uint32_t n)
{
    float Ar[BM_CIRCUIT_MAX_MNA * BM_CIRCUIT_MAX_MNA];
    float Ai[BM_CIRCUIT_MAX_MNA * BM_CIRCUIT_MAX_MNA];
    float br[BM_CIRCUIT_MAX_MNA];
    float bi[BM_CIRCUIT_MAX_MNA];
    float xr[BM_CIRCUIT_MAX_MNA];
    float xi[BM_CIRCUIT_MAX_MNA];

    const size_t n2 = (size_t)n * n;
    for (size_t k = 0u; k < n2; k++) {
        Ar[k] = G[k];
        const float im = omega * C[k];
        if (!isfinite(Ar[k]) || !isfinite(im)) return 1u;
        Ai[k] = im;
    }
    for (uint32_t i = 0u; i < n; i++) {
        br[i] = irhs[2u * i];
        bi[i] = irhs[2u * i + 1u];
        if (!isfinite(br[i]) || !isfinite(bi[i])) return 1u;
    }

    for (uint32_t k = 0u; k < n; k++) {
        uint32_t piv = k;
        float mx = -1.0f;
        for (uint32_t i = k; i < n; i++) {
            const float re = Ar[i * n + k], im = Ai[i * n + k];
            if (!isfinite(re) || !isfinite(im)) return 1u;
            const float am = safe_hypot2(re, im);
            if (am > mx) {
                mx = am;
                piv = i;
            }
        }
        if (!(mx > BM_CIRCUIT_MIN_PIVOT)) return 2u;
        if (piv != k) {
            float *rkr = Ar + k * n, *rpr = Ar + piv * n;
            float *rki = Ai + k * n, *rpi = Ai + piv * n;
            for (uint32_t j = 0u; j < n; j++) {
                float tr = rkr[j];
                rkr[j] = rpr[j];
                rpr[j] = tr;
                float ti = rki[j];
                rki[j] = rpi[j];
                rpi[j] = ti;
            }
            const float tbr = br[k];
            br[k] = br[piv];
            br[piv] = tbr;
            const float tbi = bi[k];
            bi[k] = bi[piv];
            bi[piv] = tbi;
        }
        const float dr = Ar[k * n + k], di = Ai[k * n + k];
        const float *rkr = Ar + k * n, *rki = Ai + k * n;
        for (uint32_t i = k + 1u; i < n; i++) {
            float *rir = Ar + i * n, *rii = Ai + i * n;
            float mr, mi;
            cdiv_safe(rir[k], rii[k], dr, di, &mr, &mi);
            if (!isfinite(mr) || !isfinite(mi)) return 1u;
            uint32_t j = k + 1u;
            const float32x4_t vmr = vdupq_n_f32(mr);
            const float32x4_t vmi = vdupq_n_f32(mi);
            for (; j + 4u <= n; j += 4u) {
                float32x4_t ajr = vld1q_f32(rir + j);
                float32x4_t aji = vld1q_f32(rii + j);
                float32x4_t kr = vld1q_f32(rkr + j);
                float32x4_t ki = vld1q_f32(rki + j);
                // a -= (mr + j mi) * (kr + j ki)
                ajr = vfmaq_f32(vfmsq_f32(ajr, vmr, kr), vmi, ki);
                aji = vfmsq_f32(vfmsq_f32(aji, vmr, ki), vmi, kr);
                vst1q_f32(rir + j, ajr);
                vst1q_f32(rii + j, aji);
            }
            for (; j < n; j++) {
                const float kr = rkr[j], ki = rki[j];
                rir[j] -= (mr * kr - mi * ki);
                rii[j] -= (mr * ki + mi * kr);
            }
            br[i] -= (mr * br[k] - mi * bi[k]);
            bi[i] -= (mr * bi[k] + mi * br[k]);
        }
    }

    for (int i = (int)n - 1; i >= 0; i--) {
        const uint32_t ui = (uint32_t)i;
        const float *rir = Ar + ui * n, *rii = Ai + ui * n;
        float sr = br[ui], si = bi[ui];
        for (uint32_t j = ui + 1u; j < n; j++) {
            sr -= (rir[j] * xr[j] - rii[j] * xi[j]);
            si -= (rir[j] * xi[j] + rii[j] * xr[j]);
        }
        float qr, qi;
        cdiv_safe(sr, si, rir[ui], rii[ui], &qr, &qi);
        if (!isfinite(qr) || !isfinite(qi)) return 1u;
        xr[ui] = qr;
        xi[ui] = qi;
    }

    for (uint32_t i = 0u; i < n; i++) {
        vout[2u * i] = xr[i];
        vout[2u * i + 1u] = xi[i];
    }
    return 0u;
}

typedef struct ac_sweep_ctx {
    const float *g_mat;
    const float *c_mat;
    const float *i_rhs;
    const float *freqs_hz;
    float *v_out;
    float *bode_out;
    uint32_t c0;
    uint32_t c1;
    uint32_t k0;
    uint32_t k1;
    uint32_t n_freq;
    uint32_t n_mna;
    uint32_t probe_node;
    int unwrap_phase;
    uint32_t parts;
    _Atomic uint32_t err_bits;
} ac_sweep_ctx;

static void ac_sweep_part(void *vctx, uint32_t idx)
{
    ac_sweep_ctx *ctx = (ac_sweep_ctx *)vctx;
    const uint32_t nc = ctx->c1 - ctx->c0;
    const uint32_t nf = ctx->k1 - ctx->k0;
    const uint32_t n = ctx->n_mna;
    const size_t n2 = (size_t)n * n;
    uint32_t local_err = 0u;

    // Partition over circuits when nc >= parts, else over (c, k) items.
    if (nc >= ctx->parts || (ctx->bode_out != NULL && ctx->unwrap_phase)) {
        const uint32_t cs =
            ctx->c0 + (uint32_t)(((uint64_t)nc * idx) / ctx->parts);
        const uint32_t ce =
            ctx->c0 + (uint32_t)(((uint64_t)nc * (idx + 1u)) / ctx->parts);
        for (uint32_t c = cs; c < ce && (local_err & 1u) == 0u; c++) {
            const float *G = ctx->g_mat + (size_t)c * n2;
            const float *C = ctx->c_mat + (size_t)c * n2;
            const float *Ir = ctx->i_rhs + (size_t)c * 2u * n;
            uint32_t c_err = 0u;
            for (size_t k = 0u; k < n2; k++) {
                if (!isfinite(G[k]) || !isfinite(C[k])) {
                    c_err |= 1u;
                    break;
                }
            }
            if ((c_err & 1u) == 0u) {
                for (uint32_t k = 0u; k < 2u * n; k++) {
                    if (!isfinite(Ir[k])) {
                        c_err |= 1u;
                        break;
                    }
                }
            }
            if (c_err != 0u) {
                local_err |= c_err;
                continue;
            }
            float prev_ph = 0.0f;
            float offset_ph = 0.0f;
            for (uint32_t k = ctx->k0; k < ctx->k1 && (local_err & 1u) == 0u;
                 k++) {
                const float fhz = ctx->freqs_hz[k];
                if (!isfinite(fhz)) {
                    local_err |= 1u;
                    break;
                }
                if (fhz < 0.0f) {
                    local_err |= 2u;
                    continue;
                }
                const float omega = (float)((double)CKT_TWO_PI * (double)fhz);
                if (!isfinite(omega)) {
                    local_err |= 1u;
                    break;
                }
                float *vo = ctx->v_out +
                            (((size_t)c * ctx->n_freq + k) * n) * 2u;
                const uint32_t eb = lu_solve_complex(G, C, omega, Ir, vo, n);
                if (eb != 0u) {
                    local_err |= eb;
                    continue;
                }
                if (ctx->bode_out != NULL) {
                    const float pr = vo[2u * ctx->probe_node];
                    const float pi = vo[2u * ctx->probe_node + 1u];
                    if (!isfinite(pr) || !isfinite(pi)) {
                        local_err |= 1u;
                        break;
                    }
                    const float mag = safe_hypot2(pr, pi);
                    const float mag_db =
                        20.0f * log10f(mag > 1.0e-30f ? mag : 1.0e-30f);
                    float ph = atan2f(pi, pr);
                    if (ctx->unwrap_phase && k > ctx->k0) {
                        const float diff = ph - prev_ph;
                        if (diff > (float)CKT_PI) {
                            offset_ph -= (float)CKT_TWO_PI;
                        } else if (diff < -(float)CKT_PI) {
                            offset_ph += (float)CKT_TWO_PI;
                        }
                    }
                    prev_ph = ph;
                    float *bo =
                        ctx->bode_out + ((size_t)c * ctx->n_freq + k) * 2u;
                    bo[0] = mag_db;
                    bo[1] = ph + offset_ph;
                    if (!isfinite(bo[0]) || !isfinite(bo[1])) {
                        local_err |= 1u;
                        break;
                    }
                }
            }
        }
    } else {
        const uint64_t tot = (uint64_t)nc * nf;
        const uint64_t is = (tot * idx) / ctx->parts;
        const uint64_t ie = (tot * (idx + 1u)) / ctx->parts;
        for (uint64_t u = is; u < ie && (local_err & 1u) == 0u; u++) {
            const uint32_t c = ctx->c0 + (uint32_t)(u / nf);
            const uint32_t k = ctx->k0 + (uint32_t)(u % nf);
            const float fhz = ctx->freqs_hz[k];
            if (!isfinite(fhz)) {
                local_err |= 1u;
                break;
            }
            const float *G = ctx->g_mat + (size_t)c * n2;
            const float *C = ctx->c_mat + (size_t)c * n2;
            const float *Ir = ctx->i_rhs + (size_t)c * 2u * n;
            uint32_t c_err = 0u;
            for (size_t j = 0u; j < n2; j++) {
                if (!isfinite(G[j]) || !isfinite(C[j])) {
                    c_err |= 1u;
                    break;
                }
            }
            if ((c_err & 1u) == 0u) {
                for (uint32_t j = 0u; j < 2u * n; j++) {
                    if (!isfinite(Ir[j])) {
                        c_err |= 1u;
                        break;
                    }
                }
            }
            if (c_err != 0u) {
                local_err |= c_err;
                continue;
            }
            if (fhz < 0.0f) {
                local_err |= 2u;
                continue;
            }
            const float omega = (float)((double)CKT_TWO_PI * (double)fhz);
            if (!isfinite(omega)) {
                local_err |= 1u;
                break;
            }
            float *vo =
                ctx->v_out + (((size_t)c * ctx->n_freq + k) * n) * 2u;
            const uint32_t eb = lu_solve_complex(G, C, omega, Ir, vo, n);
            if (eb != 0u) {
                local_err |= eb;
                continue;
            }
            if (ctx->bode_out != NULL) {
                const float pr = vo[2u * ctx->probe_node];
                const float pi = vo[2u * ctx->probe_node + 1u];
                if (!isfinite(pr) || !isfinite(pi)) {
                    local_err |= 1u;
                    break;
                }
                const float mag = safe_hypot2(pr, pi);
                float *bo = ctx->bode_out + ((size_t)c * ctx->n_freq + k) * 2u;
                bo[0] = 20.0f * log10f(mag > 1.0e-30f ? mag : 1.0e-30f);
                bo[1] = atan2f(pi, pr);
                if (!isfinite(bo[0]) || !isfinite(bo[1])) {
                    local_err |= 1u;
                    break;
                }
            }
        }
    }

    if (local_err != 0u) {
        atomic_fetch_or_explicit(&ctx->err_bits, local_err,
                                 memory_order_relaxed);
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_circuit_cpu_ac_sweep_range(const float *g_mat, const float *c_mat,
                              const float *i_rhs, const float *freqs_hz,
                              float *v_out, float *bode_out,
                              const bm_circuit_ac_params *p, uint32_t c0,
                              uint32_t c1, uint32_t k0, uint32_t k1)
{
    if (c0 >= c1 || k0 >= k1) return BM_OK;
    const uint64_t items = (uint64_t)(c1 - c0) * (uint64_t)(k1 - k0);
    const int unwrap = (p->flags & BM_CIRCUIT_FLAG_UNWRAP_PHASE) != 0u ? 1 : 0;
    const uint64_t par_items =
        (bode_out != NULL && unwrap) ? (uint64_t)(c1 - c0) : items;
    const uint32_t nt = resolve_threads(p->threads, par_items, 1u);
    ac_sweep_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.g_mat = g_mat;
    ctx.c_mat = c_mat;
    ctx.i_rhs = i_rhs;
    ctx.freqs_hz = freqs_hz;
    ctx.v_out = v_out;
    ctx.bode_out = bode_out;
    ctx.c0 = c0;
    ctx.c1 = c1;
    ctx.k0 = k0;
    ctx.k1 = k1;
    ctx.n_freq = p->n_freq;
    ctx.n_mna = p->n_mna;
    ctx.probe_node = p->probe_node;
    ctx.unwrap_phase = unwrap;
    ctx.parts = nt;
    atomic_init(&ctx.err_bits, 0u);
    if (nt == 1u) {
        ac_sweep_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(ac_sweep_part, &ctx, nt);
    }
    return err_bits_to_status(
        atomic_load_explicit(&ctx.err_bits, memory_order_relaxed));
}

bm_status bm_cpu_circuit_ac_sweep_f32(
    const float *g_mat, const float *c_mat, const float *i_rhs,
    const float *freqs_hz, float *v_out, float *bode_out,
    const bm_circuit_ac_params *params, bm_circuit_info *info)
{
    bm_status st = bm_circuit_ac_params_check(params);
    if (st != BM_OK) return st;
    if (g_mat == NULL || c_mat == NULL || i_rhs == NULL || freqs_hz == NULL ||
        v_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t nc = params->n_ckt, nf = params->n_freq, n = params->n_mna;
    const size_t gbytes = nc * n * n * sizeof(float);
    const size_t ibytes = nc * n * 2u * sizeof(float);
    const size_t fbytes = nf * sizeof(float);
    const size_t vbytes = nc * nf * n * 2u * sizeof(float);
    const size_t bbytes = nc * nf * 2u * sizeof(float);
    if (ptr_ranges_overlap(v_out, vbytes, g_mat, gbytes) ||
        ptr_ranges_overlap(v_out, vbytes, c_mat, gbytes) ||
        ptr_ranges_overlap(v_out, vbytes, i_rhs, ibytes) ||
        ptr_ranges_overlap(v_out, vbytes, freqs_hz, fbytes) ||
        ptr_ranges_overlap(v_out, vbytes, bode_out, bbytes)) {
        return BM_ERR_ARG;
    }
    if (bode_out != NULL) {
        if (ptr_ranges_overlap(bode_out, bbytes, g_mat, gbytes) ||
            ptr_ranges_overlap(bode_out, bbytes, c_mat, gbytes) ||
            ptr_ranges_overlap(bode_out, bbytes, i_rhs, ibytes) ||
            ptr_ranges_overlap(bode_out, bbytes, freqs_hz, fbytes)) {
            return BM_ERR_ARG;
        }
    }
    st = bm_circuit_cpu_ac_sweep_range(g_mat, c_mat, i_rhs, freqs_hz, v_out,
                                       bode_out, params, 0u, params->n_ckt, 0u,
                                       params->n_freq);
    if (st != BM_OK) return st;
    double rms = 0.0, pk = 0.0;
    st = bm_circuit_stats_f32(v_out, nc * nf * n, 1, &rms, &pk);
    if (st != BM_OK) return st;
    if (bode_out != NULL) {
        st = bm_circuit_stats_f32(bode_out, nc * nf * 2u, 0, NULL, NULL);
        if (st != BM_OK) return st;
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_ckt * params->n_freq;
        info->output_rms = rms;
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: 2D On-Chip PDN IR-Drop & Implicit Transient RC-Grid PCG Solver
// ---------------------------------------------------------------------------

typedef struct pdn_cpu_ctx {
    uint32_t ny, nx, parts;
    const float *gx, *gy, *gtap, *vtap, *iload;
    const float *cnode, *vprev, *vprev2;
    float *d_eff, *inv_d, *gx_s, *gy_s;
    float *x, *r, *z, *p, *q, *w1, *w2;
    float *v_out;
    float alpha_c, b_c1, b_c2;
    float g_scale, b_scale;
    float alpha, beta;
    int is_tr, is_bdf2;
    _Atomic uint32_t err_bits;
    double part_d0[BM_CIRCUIT_MAX_THREADS];
    double part_d1[BM_CIRCUIT_MAX_THREADS];
    float part_f0[BM_CIRCUIT_MAX_THREADS];
    float part_f1[BM_CIRCUIT_MAX_THREADS];
} pdn_cpu_ctx;

// Pass 1: validate all inputs, compute raw d_eff and b, find g_scale & b_scale.
static void pdn_setup1_part(void *vctx, uint32_t idx)
{
    pdn_cpu_ctx *ctx = (pdn_cpu_ctx *)vctx;
    const uint32_t ny = ctx->ny, nx = ctx->nx;
    const uint32_t y0 = (uint32_t)(((uint64_t)ny * idx) / ctx->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)ny * (idx + 1u)) / ctx->parts);
    uint32_t local_err = 0u;
    float gmx = 0.0f, bmx = 0.0f;

    for (uint32_t y = y0; y < y1 && (local_err & 1u) == 0u; y++) {
        const size_t row = (size_t)y * nx;
        for (uint32_t x = 0u; x < nx; x++) {
            const size_t i = row + x;
            const float gx_r = ctx->gx[i];
            const float gy_d = ctx->gy[i];
            const float gt = ctx->gtap[i];
            const float vt = ctx->vtap[i];
            const float il = ctx->iload[i];
            if (!isfinite(gx_r) || !isfinite(gy_d) || !isfinite(gt) ||
                !isfinite(vt) || !isfinite(il)) {
                local_err |= 1u;
                break;
            }
            float cn = 0.0f, vp = 0.0f, vp2 = 0.0f;
            if (ctx->is_tr) {
                cn = ctx->cnode[i];
                vp = ctx->vprev[i];
                vp2 = ctx->is_bdf2 ? ctx->vprev2[i] : 0.0f;
                if (!isfinite(cn) || !isfinite(vp) || !isfinite(vp2)) {
                    local_err |= 1u;
                    break;
                }
            }
            if (gx_r < 0.0f || gy_d < 0.0f || gt < 0.0f || cn < 0.0f) {
                local_err |= 2u;
                continue;
            }
            const float gx_l = (x > 0u) ? ctx->gx[i - 1u] : 0.0f;
            const float gy_u = (y > 0u) ? ctx->gy[i - nx] : 0.0f;
            const float gx_e = (x + 1u < nx) ? gx_r : 0.0f;
            const float gy_e = (y + 1u < ny) ? gy_d : 0.0f;
            if (!isfinite(gx_l) || !isfinite(gy_u)) {
                local_err |= 1u;
                break;
            }
            if (gx_l < 0.0f || gy_u < 0.0f) {
                local_err |= 2u;
                continue;
            }
            const float d =
                gx_l + gx_e + gy_u + gy_e + gt + ctx->alpha_c * cn;
            float bi = gt * vt - il;
            if (ctx->is_tr) {
                bi += cn * (ctx->b_c1 * vp + ctx->b_c2 * vp2);
            }
            if (!isfinite(d) || !isfinite(bi)) {
                local_err |= 1u;
                break;
            }
            if (!(d > BM_CIRCUIT_MIN_PIVOT)) {
                local_err |= 2u;
                continue;
            }
            ctx->d_eff[i] = d;
            ctx->r[i] = bi;
            if (d > gmx) gmx = d;
            const float ab = fabsf(bi);
            if (ab > bmx) bmx = ab;
        }
    }
    ctx->part_f0[idx] = gmx;
    ctx->part_f1[idx] = bmx;
    if (local_err != 0u) {
        atomic_fetch_or_explicit(&ctx->err_bits, local_err,
                                 memory_order_relaxed);
    }
}

// Pass 2: normalize A_s = A / g_scale and b_s = b / b_scale, compute b2 = ||b_s||^2.
static void pdn_setup2_part(void *vctx, uint32_t idx)
{
    pdn_cpu_ctx *ctx = (pdn_cpu_ctx *)vctx;
    const uint32_t ny = ctx->ny, nx = ctx->nx;
    const uint32_t y0 = (uint32_t)(((uint64_t)ny * idx) / ctx->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)ny * (idx + 1u)) / ctx->parts);
    const float gs = ctx->g_scale;
    const float bs = ctx->b_scale;
    double b2 = 0.0;

    for (uint32_t y = y0; y < y1; y++) {
        const size_t row = (size_t)y * nx;
        for (uint32_t x = 0u; x < nx; x++) {
            const size_t i = row + x;
            const float ds = ctx->d_eff[i] / gs;
            ctx->d_eff[i] = ds;
            ctx->inv_d[i] = 1.0f / ds;
            ctx->gx_s[i] = (x + 1u < nx) ? (ctx->gx[i] / gs) : 0.0f;
            ctx->gy_s[i] = (y + 1u < ny) ? (ctx->gy[i] / gs) : 0.0f;
            const float bi = (bs > 0.0f) ? (ctx->r[i] / bs) : 0.0f;
            ctx->r[i] = bi;
            ctx->x[i] = 0.0f;
            b2 += (double)bi * (double)bi;
        }
    }
    ctx->part_d0[idx] = b2;
}

// 5-point stencil SpMV: dst = A_s * src; if compute_dot, returns dot(src, dst).
static void pdn_spmv_part(void *vctx, uint32_t idx)
{
    pdn_cpu_ctx *ctx = (pdn_cpu_ctx *)vctx;
    const uint32_t ny = ctx->ny, nx = ctx->nx;
    const uint32_t y0 = (uint32_t)(((uint64_t)ny * idx) / ctx->parts);
    const uint32_t y1 = (uint32_t)(((uint64_t)ny * (idx + 1u)) / ctx->parts);
    const float *src = ctx->p;
    float *dst = ctx->q;
    double dot = 0.0;

    for (uint32_t y = y0; y < y1; y++) {
        const size_t row = (size_t)y * nx;
        const float *gx_r = ctx->gx_s + row;
        const float *gy_d = ctx->gy_s + row;
        const float *gy_u = (y > 0u) ? (ctx->gy_s + row - nx) : NULL;
        const float *de = ctx->d_eff + row;
        const float *sc = src + row;
        const float *su = (y > 0u) ? (src + row - nx) : NULL;
        const float *sd = (y + 1u < ny) ? (src + row + nx) : NULL;
        float *dc = dst + row;

        // Left boundary x = 0.
        {
            float v = de[0] * sc[0] - gx_r[0] * sc[1];
            if (su != NULL) v -= gy_u[0] * su[0];
            if (sd != NULL) v -= gy_d[0] * sd[0];
            dc[0] = v;
            dot += (double)sc[0] * (double)v;
        }
        // Interior x in [1, nx - 1): 4-wide NEON.
        uint32_t x = 1u;
        for (; x + 4u < nx; x += 4u) {
            float32x4_t vc = vld1q_f32(sc + x);
            float32x4_t acc = vmulq_f32(vld1q_f32(de + x), vc);
            acc = vfmsq_f32(acc, vld1q_f32(gx_r + x - 1u),
                            vld1q_f32(sc + x - 1u));
            acc = vfmsq_f32(acc, vld1q_f32(gx_r + x), vld1q_f32(sc + x + 1u));
            if (su != NULL) {
                acc = vfmsq_f32(acc, vld1q_f32(gy_u + x), vld1q_f32(su + x));
            }
            if (sd != NULL) {
                acc = vfmsq_f32(acc, vld1q_f32(gy_d + x), vld1q_f32(sd + x));
            }
            vst1q_f32(dc + x, acc);
            float32x4_t pr = vmulq_f32(vc, acc);
            dot += (double)vgetq_lane_f32(pr, 0) +
                   (double)vgetq_lane_f32(pr, 1) +
                   (double)vgetq_lane_f32(pr, 2) +
                   (double)vgetq_lane_f32(pr, 3);
        }
        for (; x < nx; x++) {
            float v = de[x] * sc[x] - gx_r[x - 1u] * sc[x - 1u];
            if (x + 1u < nx) v -= gx_r[x] * sc[x + 1u];
            if (su != NULL) v -= gy_u[x] * su[x];
            if (sd != NULL) v -= gy_d[x] * sd[x];
            dc[x] = v;
            dot += (double)sc[x] * (double)v;
        }
    }
    ctx->part_d0[idx] = dot;
}

// Chebyshev preconditioner steps: z1 = inv_c * inv_d * r;
// z2 = w2 * (z1 + inv_c * inv_d * (r - A z1));
// z3 = w3 * (z2 + inv_c * inv_d * (r - A z2)) + (1 - w3) * z1.
static void pdn_cheb_step1_part(void *vctx, uint32_t idx)
{
    pdn_cpu_ctx *ctx = (pdn_cpu_ctx *)vctx;
    const size_t n = (size_t)ctx->ny * ctx->nx;
    const size_t s = (n * idx) / ctx->parts;
    const size_t e = (n * (idx + 1u)) / ctx->parts;
    size_t i = s;
    const float32x4_t ic = vdupq_n_f32(CKT_CHEB_INV_C);
    for (; i + 4u <= e; i += 4u) {
        vst1q_f32(ctx->w1 + i,
                  vmulq_f32(ic, vmulq_f32(vld1q_f32(ctx->inv_d + i),
                                          vld1q_f32(ctx->r + i))));
    }
    for (; i < e; i++) ctx->w1[i] = CKT_CHEB_INV_C * ctx->inv_d[i] * ctx->r[i];
}

static void pdn_cheb_step2_part(void *vctx, uint32_t idx)
{
    pdn_cpu_ctx *ctx = (pdn_cpu_ctx *)vctx;
    const size_t n = (size_t)ctx->ny * ctx->nx;
    const size_t s = (n * idx) / ctx->parts;
    const size_t e = (n * (idx + 1u)) / ctx->parts;
    for (size_t i = s; i < e; i++) {
        ctx->w2[i] =
            CKT_CHEB_W2 *
            (ctx->w1[i] +
             CKT_CHEB_INV_C * ctx->inv_d[i] * (ctx->r[i] - ctx->q[i]));
    }
}

static void pdn_cheb_step3_part(void *vctx, uint32_t idx)
{
    pdn_cpu_ctx *ctx = (pdn_cpu_ctx *)vctx;
    const size_t n = (size_t)ctx->ny * ctx->nx;
    const size_t s = (n * idx) / ctx->parts;
    const size_t e = (n * (idx + 1u)) / ctx->parts;
    double rz = 0.0;
    const float omw3 = 1.0f - CKT_CHEB_W3;
    for (size_t i = s; i < e; i++) {
        const float zi =
            CKT_CHEB_W3 *
                (ctx->w2[i] +
                 CKT_CHEB_INV_C * ctx->inv_d[i] * (ctx->r[i] - ctx->q[i])) +
            omw3 * ctx->w1[i];
        ctx->z[i] = zi;
        rz += (double)ctx->r[i] * (double)zi;
    }
    ctx->part_d0[idx] = rz;
}

static void pdn_jacobi_z_part(void *vctx, uint32_t idx)
{
    pdn_cpu_ctx *ctx = (pdn_cpu_ctx *)vctx;
    const size_t n = (size_t)ctx->ny * ctx->nx;
    const size_t s = (n * idx) / ctx->parts;
    const size_t e = (n * (idx + 1u)) / ctx->parts;
    double rz = 0.0;
    for (size_t i = s; i < e; i++) {
        const float zi = ctx->inv_d[i] * ctx->r[i];
        ctx->z[i] = zi;
        ctx->p[i] = zi;
        rz += (double)ctx->r[i] * (double)zi;
    }
    ctx->part_d0[idx] = rz;
}

static void pdn_xr_part(void *vctx, uint32_t idx)
{
    pdn_cpu_ctx *ctx = (pdn_cpu_ctx *)vctx;
    const size_t n = (size_t)ctx->ny * ctx->nx;
    const size_t s = (n * idx) / ctx->parts;
    const size_t e = (n * (idx + 1u)) / ctx->parts;
    const float a = ctx->alpha;
    const float32x4_t va = vdupq_n_f32(a);
    double r2 = 0.0, rz = 0.0;
    const int do_jac = (ctx->z != NULL);

    size_t i = s;
    for (; i + 4u <= e; i += 4u) {
        float32x4_t vx = vfmaq_f32(vld1q_f32(ctx->x + i), va, vld1q_f32(ctx->p + i));
        float32x4_t vr = vfmsq_f32(vld1q_f32(ctx->r + i), va, vld1q_f32(ctx->q + i));
        vst1q_f32(ctx->x + i, vx);
        vst1q_f32(ctx->r + i, vr);
        float32x4_t vr2 = vmulq_f32(vr, vr);
        r2 += (double)vgetq_lane_f32(vr2, 0) + (double)vgetq_lane_f32(vr2, 1) +
              (double)vgetq_lane_f32(vr2, 2) + (double)vgetq_lane_f32(vr2, 3);
        if (do_jac) {
            float32x4_t vz = vmulq_f32(vld1q_f32(ctx->inv_d + i), vr);
            vst1q_f32(ctx->z + i, vz);
            float32x4_t vrz = vmulq_f32(vr, vz);
            rz += (double)vgetq_lane_f32(vrz, 0) +
                  (double)vgetq_lane_f32(vrz, 1) +
                  (double)vgetq_lane_f32(vrz, 2) +
                  (double)vgetq_lane_f32(vrz, 3);
        }
    }
    for (; i < e; i++) {
        ctx->x[i] += a * ctx->p[i];
        const float ri = ctx->r[i] - a * ctx->q[i];
        ctx->r[i] = ri;
        r2 += (double)ri * (double)ri;
        if (do_jac) {
            const float zi = ctx->inv_d[i] * ri;
            ctx->z[i] = zi;
            rz += (double)ri * (double)zi;
        }
    }
    ctx->part_d0[idx] = r2;
    ctx->part_d1[idx] = rz;
}

static void pdn_updp_part(void *vctx, uint32_t idx)
{
    pdn_cpu_ctx *ctx = (pdn_cpu_ctx *)vctx;
    const size_t n = (size_t)ctx->ny * ctx->nx;
    const size_t s = (n * idx) / ctx->parts;
    const size_t e = (n * (idx + 1u)) / ctx->parts;
    const float32x4_t vb = vdupq_n_f32(ctx->beta);
    size_t i = s;
    for (; i + 4u <= e; i += 4u) {
        vst1q_f32(ctx->p + i,
                  vfmaq_f32(vld1q_f32(ctx->z + i), vb, vld1q_f32(ctx->p + i)));
    }
    for (; i < e; i++) ctx->p[i] = ctx->z[i] + ctx->beta * ctx->p[i];
}

static double pdn_run_cheb(pdn_cpu_ctx *ctx)
{
    float *save_p = ctx->p;
    if (ctx->parts == 1u) {
        pdn_cheb_step1_part(ctx, 0u);
    } else {
        bm_sme_pool_run(pdn_cheb_step1_part, ctx, ctx->parts);
    }
    ctx->p = ctx->w1;
    if (ctx->parts == 1u) {
        pdn_spmv_part(ctx, 0u);
    } else {
        bm_sme_pool_run(pdn_spmv_part, ctx, ctx->parts);
    }
    if (ctx->parts == 1u) {
        pdn_cheb_step2_part(ctx, 0u);
    } else {
        bm_sme_pool_run(pdn_cheb_step2_part, ctx, ctx->parts);
    }
    ctx->p = ctx->w2;
    if (ctx->parts == 1u) {
        pdn_spmv_part(ctx, 0u);
    } else {
        bm_sme_pool_run(pdn_spmv_part, ctx, ctx->parts);
    }
    ctx->p = save_p;
    if (ctx->parts == 1u) {
        pdn_cheb_step3_part(ctx, 0u);
    } else {
        bm_sme_pool_run(pdn_cheb_step3_part, ctx, ctx->parts);
    }
    double rz = 0.0;
    for (uint32_t t = 0u; t < ctx->parts; t++) rz += ctx->part_d0[t];
    return rz;
}

bm_status bm_cpu_circuit_pdn_solve_f32(
    const float *g_x, const float *g_y, const float *g_tap, const float *v_tap,
    const float *i_load, const float *c_node, const float *v_prev,
    const float *v_prev2, float *v_out, const bm_circuit_pdn_params *params,
    bm_circuit_info *info)
{
    bm_status st = bm_circuit_pdn_params_check(params);
    if (st != BM_OK) return st;
    if (g_x == NULL || g_y == NULL || g_tap == NULL || v_tap == NULL ||
        i_load == NULL || v_out == NULL) {
        return BM_ERR_ARG;
    }
    const int is_tr = (params->dt > 0.0f);
    if (is_tr) {
        if (c_node == NULL || v_prev == NULL) return BM_ERR_ARG;
    } else {
        if (c_node != NULL || v_prev != NULL || v_prev2 != NULL) {
            return BM_ERR_ARG;
        }
    }
    const size_t n = (size_t)params->ny * (size_t)params->nx;
    const size_t nbytes = n * sizeof(float);
    if (ptr_ranges_overlap(v_out, nbytes, g_x, nbytes) ||
        ptr_ranges_overlap(v_out, nbytes, g_y, nbytes) ||
        ptr_ranges_overlap(v_out, nbytes, g_tap, nbytes) ||
        ptr_ranges_overlap(v_out, nbytes, v_tap, nbytes) ||
        ptr_ranges_overlap(v_out, nbytes, i_load, nbytes) ||
        ptr_ranges_overlap(v_out, nbytes, c_node, nbytes) ||
        ptr_ranges_overlap(v_out, nbytes, v_prev, nbytes) ||
        ptr_ranges_overlap(v_out, nbytes, v_prev2, nbytes)) {
        return BM_ERR_ARG;
    }

    const int use_cheb = (params->flags & BM_CIRCUIT_FLAG_PDN_CHEBYSHEV) != 0u;
    const int fixed_it = (params->flags & BM_CIRCUIT_FLAG_FIXED_ITERS) != 0u;
    const size_t n_vecs = use_cheb ? 11u : 9u;
    int slot = -1;
    float *scratch = (float *)ckt_scratch_get(n_vecs * nbytes, &slot);
    if (scratch == NULL) return BM_ERR_MEMORY;

    const uint32_t nt = resolve_threads(params->threads, params->ny, 8u);
    pdn_cpu_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.ny = params->ny;
    ctx.nx = params->nx;
    ctx.parts = nt;
    ctx.gx = g_x;
    ctx.gy = g_y;
    ctx.gtap = g_tap;
    ctx.vtap = v_tap;
    ctx.iload = i_load;
    ctx.cnode = c_node;
    ctx.vprev = v_prev;
    ctx.vprev2 = v_prev2;
    ctx.d_eff = scratch + 0u * n;
    ctx.inv_d = scratch + 1u * n;
    ctx.gx_s = scratch + 2u * n;
    ctx.gy_s = scratch + 3u * n;
    ctx.x = scratch + 4u * n;
    ctx.r = scratch + 5u * n;
    ctx.z = scratch + 6u * n;
    ctx.p = scratch + 7u * n;
    ctx.q = scratch + 8u * n;
    ctx.w1 = use_cheb ? (scratch + 9u * n) : NULL;
    ctx.w2 = use_cheb ? (scratch + 10u * n) : NULL;
    ctx.v_out = v_out;
    ctx.is_tr = is_tr;
    ctx.is_bdf2 = (is_tr && v_prev2 != NULL) ? 1 : 0;
    if (is_tr) {
        if (ctx.is_bdf2) {
            ctx.alpha_c = 1.5f / params->dt;
            ctx.b_c1 = 2.0f / params->dt;
            ctx.b_c2 = -0.5f / params->dt;
        } else {
            ctx.alpha_c = 1.0f / params->dt;
            ctx.b_c1 = 1.0f / params->dt;
            ctx.b_c2 = 0.0f;
        }
    }
    atomic_init(&ctx.err_bits, 0u);

    if (nt == 1u) {
        pdn_setup1_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(pdn_setup1_part, &ctx, nt);
    }
    st = err_bits_to_status(
        atomic_load_explicit(&ctx.err_bits, memory_order_relaxed));
    if (st != BM_OK) {
        ckt_scratch_put(scratch, slot);
        return st;
    }

    float gmx = 0.0f, bmx = 0.0f;
    for (uint32_t t = 0u; t < nt; t++) {
        if (ctx.part_f0[t] > gmx) gmx = ctx.part_f0[t];
        if (ctx.part_f1[t] > bmx) bmx = ctx.part_f1[t];
    }
    if (!(gmx > BM_CIRCUIT_MIN_PIVOT)) {
        ckt_scratch_put(scratch, slot);
        return BM_ERR_RANGE;
    }
    ctx.g_scale = gmx;
    ctx.b_scale = bmx;

    if (nt == 1u) {
        pdn_setup2_part(&ctx, 0u);
    } else {
        bm_sme_pool_run(pdn_setup2_part, &ctx, nt);
    }
    double b2 = 0.0;
    for (uint32_t t = 0u; t < nt; t++) b2 += ctx.part_d0[t];
    if (!isfinite(b2)) {
        ckt_scratch_put(scratch, slot);
        return BM_ERR_NONFINITE;
    }

    uint32_t iters_used = 0u;
    uint32_t converged = 0u;
    double final_rel = 0.0;

    if (b2 == 0.0) {
        memset(v_out, 0, nbytes);
        converged = 1u;
    } else {
        const double rtol = (double)(params->rtol == 0.0f
                                         ? BM_CIRCUIT_DEFAULT_PDN_RTOL
                                         : params->rtol);
        const double tol2 = rtol * rtol * b2;
        double rz = 0.0;
        if (use_cheb) {
            rz = pdn_run_cheb(&ctx);
            memcpy(ctx.p, ctx.z, nbytes);
        } else {
            if (nt == 1u) {
                pdn_jacobi_z_part(&ctx, 0u);
            } else {
                bm_sme_pool_run(pdn_jacobi_z_part, &ctx, nt);
            }
            for (uint32_t t = 0u; t < nt; t++) rz += ctx.part_d0[t];
        }
        if (!isfinite(rz)) {
            ckt_scratch_put(scratch, slot);
            return BM_ERR_NONFINITE;
        }
        double r2 = b2;
        int frozen = 0;

        for (uint32_t k = 0u; k < params->max_iters; k++) {
            if (!frozen) {
                if (nt == 1u) {
                    pdn_spmv_part(&ctx, 0u);
                } else {
                    bm_sme_pool_run(pdn_spmv_part, &ctx, nt);
                }
                double pq = 0.0;
                for (uint32_t t = 0u; t < nt; t++) pq += ctx.part_d0[t];
                if (!isfinite(pq)) {
                    ckt_scratch_put(scratch, slot);
                    return BM_ERR_NONFINITE;
                }
                if (!(pq > 0.0)) {
                    if (r2 <= tol2) {
                        converged = 1u;
                        frozen = 1;
                        if (!fixed_it) break;
                        iters_used = k + 1u;
                        continue;
                    }
                    ckt_scratch_put(scratch, slot);
                    return BM_ERR_RANGE;
                }
                const double alpha_d = rz / pq;
                if (!isfinite(alpha_d)) {
                    ckt_scratch_put(scratch, slot);
                    return BM_ERR_NONFINITE;
                }
                ctx.alpha = (float)alpha_d;
                float *save_z = ctx.z;
                if (use_cheb) ctx.z = NULL;
                if (nt == 1u) {
                    pdn_xr_part(&ctx, 0u);
                } else {
                    bm_sme_pool_run(pdn_xr_part, &ctx, nt);
                }
                ctx.z = save_z;
                r2 = 0.0;
                double rz_new = 0.0;
                for (uint32_t t = 0u; t < nt; t++) {
                    r2 += ctx.part_d0[t];
                    rz_new += ctx.part_d1[t];
                }
                if (!isfinite(r2)) {
                    ckt_scratch_put(scratch, slot);
                    return BM_ERR_NONFINITE;
                }
                iters_used = k + 1u;
                if (r2 <= tol2) {
                    converged = 1u;
                    frozen = 1;
                    if (!fixed_it) break;
                    continue;
                }
                if (use_cheb) {
                    rz_new = pdn_run_cheb(&ctx);
                }
                if (!isfinite(rz_new)) {
                    ckt_scratch_put(scratch, slot);
                    return BM_ERR_NONFINITE;
                }
                if (rz_new <= 0.0 || rz <= 0.0) {
                    frozen = 1;
                    if (!fixed_it) break;
                    continue;
                }
                const double beta_d = rz_new / rz;
                if (!isfinite(beta_d)) {
                    ckt_scratch_put(scratch, slot);
                    return BM_ERR_NONFINITE;
                }
                ctx.beta = (float)beta_d;
                rz = rz_new;
                if (nt == 1u) {
                    pdn_updp_part(&ctx, 0u);
                } else {
                    bm_sme_pool_run(pdn_updp_part, &ctx, nt);
                }
            } else {
                iters_used = k + 1u;
            }
        }
        final_rel = sqrt(r2 / b2);
        const double sol_scale = (double)bmx / (double)gmx;
        for (size_t i = 0u; i < n; i++) {
            const float vi = (float)((double)ctx.x[i] * sol_scale);
            if (!isfinite(vi)) {
                ckt_scratch_put(scratch, slot);
                return BM_ERR_NONFINITE;
            }
            v_out[i] = vi;
        }
    }

    ckt_scratch_put(scratch, slot);
    double rms = 0.0, pk = 0.0;
    st = bm_circuit_stats_f32(v_out, n, 0, &rms, &pk);
    if (st != BM_OK) return st;
    if (!isfinite(final_rel)) return BM_ERR_NONFINITE;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)n;
        info->iters_used = iters_used;
        info->converged_count = converged;
        info->final_rel_res = final_rel;
        info->output_rms = rms;
        info->output_peak = pk;
    }
    return BM_OK;
}
