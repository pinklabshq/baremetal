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

#include <baremetal/mech.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON computational structural mechanics engine across
// 3D Timoshenko space frames, Mindlin-Reissner MITC4 plates, nonlinear HHT-a +
// Bouc-Wen seismic dynamics, geometric/modal buckling eigenanalysis, 2D/3D SIMP
// topology optimization, and Nigam-Jennings response spectra + CQC/SRSS. Emits
// zero SVE instructions and contains zero Apple compute framework calls.

#define MECH_HIDDEN __attribute__((visibility("hidden")))

#define MECH_ST_NONFINITE 1u
#define MECH_ST_RANGE 2u
#define MECH_ST_MEMORY 4u

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---------------------------------------------------------------------------
// Performance-Core Detection, Status, Overlap & Norm Helpers
// ---------------------------------------------------------------------------

static pthread_once_t g_mech_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_mech_pcores = 1u;

static void detect_mech_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_MECH_MAX_THREADS) cores = BM_MECH_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_mech_pcores = cores;
}

MECH_HIDDEN uint32_t bm_mech_pcores(void)
{
    pthread_once(&g_mech_pcores_once, detect_mech_pcores);
    return g_mech_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? bm_mech_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

static inline void st_or_atomic(_Atomic uint32_t *st, uint32_t bits)
{
    atomic_fetch_or_explicit(st, bits, memory_order_relaxed);
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & MECH_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & MECH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & MECH_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int valid_pos_f32(float x)
{
    return isfinite(x) && x > 0.0f && isfinite(1.0f / x);
}

static inline int ptr_ranges_overlap(const void *a, size_t alen, const void *b,
                                     size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    uintptr_t ua = (uintptr_t)a, ub = (uintptr_t)b;
    if (ua < ub) return (ub - ua) < alen;
    return (ua - ub) < blen;
}

typedef struct mech_ptr_range {
    const void *ptr;
    size_t len;
} mech_ptr_range;

static int check_ptr_overlaps(const mech_ptr_range *outs, size_t n_outs,
                              const mech_ptr_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].ptr == NULL || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (ptr_ranges_overlap(outs[i].ptr, outs[i].len, outs[j].ptr,
                                   outs[j].len)) {
                return 1;
            }
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (ptr_ranges_overlap(outs[i].ptr, outs[i].len, ins[j].ptr,
                                   ins[j].len)) {
                return 1;
            }
        }
    }
    return 0;
}

static void ssq_add_d(double *sc, double *ss, double v)
{
    double av = fabs(v);
    if (av == 0.0 || !isfinite(av)) return;
    if (*sc == 0.0) {
        *sc = av;
        *ss = 1.0;
        return;
    }
    if (av > *sc) {
        double r = *sc / av;
        *ss = (*ss) * r * r + 1.0;
        *sc = av;
    } else {
        double r = av / *sc;
        *ss += r * r;
    }
}

static void ssq_merge_d(double *sc, double *ss, double sc1, double ss1)
{
    if (sc1 == 0.0) return;
    if (*sc == 0.0) {
        *sc = sc1;
        *ss = ss1;
        return;
    }
    if (*sc >= sc1) {
        double r = sc1 / *sc;
        *ss += ss1 * r * r;
    } else {
        double r = *sc / sc1;
        *ss = (*ss) * r * r + ss1;
        *sc = sc1;
    }
}

// NEON finite check (strictly pre-checks NaN/Inf before any vminq/vmaxq).
static inline uint32_t neon_check_finite_arr(const float *a, size_t n)
{
    size_t i = 0u;
    float32x4_t v_inf = vdupq_n_f32(INFINITY);
    for (; i + 4u <= n; i += 4u) {
        float32x4_t vx = vld1q_f32(a + i);
        uint32x4_t not_nan = vceqq_f32(vx, vx);
        uint32x4_t not_inf = vcltq_f32(vabsq_f32(vx), v_inf);
        uint32x4_t ok = vandq_u32(not_nan, not_inf);
        if (vminvq_u32(ok) == 0u) return MECH_ST_NONFINITE;
    }
    for (; i < n; i++) {
        if (!isfinite(a[i])) return MECH_ST_NONFINITE;
    }
    return 0u;
}

static inline uint32_t check_bc_mask_u32(const uint32_t *m, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (m[i] > 1u) return MECH_ST_RANGE;
    }
    return 0u;
}

// ---------------------------------------------------------------------------
// Parameter Validators (Strict ARG -> NONFINITE -> RANGE Precedence)
// ---------------------------------------------------------------------------

bm_status bm_mech_frame3d_params_check(const bm_mech_frame3d_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_MECH_FRAME3D_FLAG_SHARED_TOPO) != 0u) return BM_ERR_ARG;
    if (p->batch == 0u || p->batch > BM_MECH_FRAME3D_MAX_BATCH ||
        p->n_nodes < BM_MECH_FRAME3D_MIN_NODES ||
        p->n_nodes > BM_MECH_FRAME3D_MAX_NODES || p->n_elems == 0u ||
        p->n_elems > BM_MECH_FRAME3D_MAX_ELEMS ||
        p->threads > BM_MECH_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_mech_plate_params_check(const bm_mech_plate_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~(BM_MECH_PLATE_FLAG_MG | BM_MECH_PLATE_FLAG_FIXED_ITERS)) !=
        0u) {
        return BM_ERR_ARG;
    }
    if (p->nx < BM_MECH_PLATE_MIN_N || p->nx > BM_MECH_PLATE_MAX_N ||
        p->ny < BM_MECH_PLATE_MIN_N || p->ny > BM_MECH_PLATE_MAX_N ||
        p->max_iters == 0u || p->max_iters > BM_MECH_PLATE_MAX_ITERS ||
        p->threads > BM_MECH_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    for (int e = 0; e < 4; e++) {
        if (p->bc_edges[e] > (uint32_t)BM_MECH_PLATE_BC_FREE) return BM_ERR_ARG;
    }
    if (!isfinite(p->lx) || !isfinite(p->ly) || !isfinite(p->thickness) ||
        !isfinite(p->young_e) || !isfinite(p->poisson_nu) ||
        !isfinite(p->shear_kappa) || !isfinite(p->tol)) {
        return BM_ERR_NONFINITE;
    }
    if (!valid_pos_f32(p->lx) || !valid_pos_f32(p->ly) ||
        !valid_pos_f32(p->thickness) || !valid_pos_f32(p->young_e) ||
        p->poisson_nu < 0.0f || p->poisson_nu > 0.499f ||
        p->shear_kappa < 0.0f || p->tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    float kappa = p->shear_kappa == 0.0f ? (5.0f / 6.0f) : p->shear_kappa;
    if (!valid_pos_f32(kappa)) return BM_ERR_RANGE;
    // Require non-singular boundary support: at least one clamped edge or at
    // least two supported (SS/clamped) edges.
    int n_clamped = 0, n_supp = 0;
    for (int e = 0; e < 4; e++) {
        if (p->bc_edges[e] == BM_MECH_PLATE_BC_CLAMPED) n_clamped++;
        if (p->bc_edges[e] != BM_MECH_PLATE_BC_FREE) n_supp++;
    }
    if (n_clamped == 0 && n_supp < 2) return BM_ERR_RANGE;

    double hx = (double)p->lx / (double)(p->nx - 1u);
    double hy = (double)p->ly / (double)(p->ny - 1u);
    double nu = (double)p->poisson_nu;
    double h = (double)p->thickness;
    double E = (double)p->young_e;
    double D = E * h * h * h / (12.0 * (1.0 - nu * nu));
    double G = E / (2.0 * (1.0 + nu));
    double S = (double)kappa * G * h;
    float Df = (float)D, Sf = (float)S, hxf = (float)hx, hyf = (float)hy;
    if (!valid_pos_f32(Df) || !valid_pos_f32(Sf) || !valid_pos_f32(hxf) ||
        !valid_pos_f32(hyf) || !valid_pos_f32((float)(hx * hy)) ||
        !valid_pos_f32((float)(D / (hx * hx))) ||
        !valid_pos_f32((float)(D / (hy * hy))) ||
        !valid_pos_f32((float)(S * hx / hy)) ||
        !valid_pos_f32((float)(S * hy / hx)) ||
        !valid_pos_f32((float)(S * hx * hy))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mech_seismic_params_check(const bm_mech_seismic_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~(BM_MECH_SEISMIC_FLAG_SHARED_AG |
                      BM_MECH_SEISMIC_FLAG_FIXED_NEWTON)) != 0u) {
        return BM_ERR_ARG;
    }
    if (p->batch == 0u || p->batch > BM_MECH_SEISMIC_MAX_BATCH ||
        p->n_stories == 0u || p->n_stories > BM_MECH_SEISMIC_MAX_STORIES ||
        p->n_steps == 0u || p->n_steps > BM_MECH_SEISMIC_MAX_STEPS ||
        p->max_newton > BM_MECH_SEISMIC_MAX_NEWTON ||
        p->threads > BM_MECH_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt) || !isfinite(p->rayleigh_m) ||
        !isfinite(p->rayleigh_k) || !isfinite(p->hht_alpha) ||
        !isfinite(p->newton_tol)) {
        return BM_ERR_NONFINITE;
    }
    if (!valid_pos_f32(p->dt) || p->rayleigh_m < 0.0f ||
        p->rayleigh_k < 0.0f || p->hht_alpha < -(1.0f / 3.0f) - 1e-6f ||
        p->hht_alpha > 0.0f || p->newton_tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    double a = (double)p->hht_alpha;
    double gam = 0.5 * (1.0 - 2.0 * a);
    double bet = 0.25 * (1.0 - a) * (1.0 - a);
    double dt = (double)p->dt;
    float c0 = (float)(1.0 / (bet * dt * dt));
    float c1 = (float)(gam / (bet * dt));
    if (!valid_pos_f32(c0) || !valid_pos_f32(c1)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_mech_buckling_params_check(const bm_mech_buckling_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->mode != BM_MECH_BUCKLING_GEOMETRIC &&
        p->mode != BM_MECH_BUCKLING_MODAL) {
        return BM_ERR_ARG;
    }
    if (p->batch == 0u || p->batch > BM_MECH_BUCKLING_MAX_BATCH ||
        p->n_dofs < BM_MECH_BUCKLING_MIN_DOFS ||
        p->n_dofs > BM_MECH_BUCKLING_MAX_DOFS || p->n_modes > p->n_dofs ||
        p->threads > BM_MECH_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_mech_topopt_params_check(const bm_mech_topopt_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~(BM_MECH_TOPOPT_FLAG_FIXED_CG |
                      BM_MECH_TOPOPT_FLAG_NO_UPDATE)) != 0u) {
        return BM_ERR_ARG;
    }
    if (p->nx < BM_MECH_TOPOPT_MIN_N || p->nx > BM_MECH_TOPOPT_MAX_N ||
        p->ny < BM_MECH_TOPOPT_MIN_N || p->ny > BM_MECH_TOPOPT_MAX_N ||
        p->nz == 0u || p->nz > BM_MECH_TOPOPT_MAX_NZ || p->n_iters == 0u ||
        p->n_iters > BM_MECH_TOPOPT_MAX_ITERS ||
        p->cg_iters > BM_MECH_TOPOPT_MAX_CG ||
        p->threads > BM_MECH_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    uint64_t ne = (uint64_t)p->nx * (uint64_t)p->ny * (uint64_t)p->nz;
    uint64_t nn = (uint64_t)(p->nx + 1u) * (uint64_t)(p->ny + 1u) *
                  (uint64_t)(p->nz == 1u ? 1u : p->nz + 1u);
    uint64_t ndof = nn * (p->nz == 1u ? 2ull : 3ull);
    if (ne > 16777216ull || ndof * 4ull > (uint64_t)UINT32_MAX) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->young_e0) || !isfinite(p->young_emin) ||
        !isfinite(p->poisson_nu) || !isfinite(p->penal) ||
        !isfinite(p->volfrac) || !isfinite(p->rho_min) || !isfinite(p->r_min) ||
        !isfinite(p->move_limit) || !isfinite(p->cg_tol)) {
        return BM_ERR_NONFINITE;
    }
    float rmin = p->rho_min == 0.0f ? 1e-3f : p->rho_min;
    float mv = p->move_limit == 0.0f ? 0.2f : p->move_limit;
    if (!valid_pos_f32(p->young_e0) || !valid_pos_f32(p->young_emin) ||
        !(p->young_emin < p->young_e0) ||
        !valid_pos_f32(p->young_e0 - p->young_emin) || p->poisson_nu < 0.0f ||
        p->poisson_nu > 0.49f || p->penal < 1.0f || p->penal > 10.0f ||
        rmin <= 0.0f || rmin > 0.5f || !(p->volfrac > rmin) ||
        !(p->volfrac < 1.0f) || p->r_min < 0.0f || p->r_min > 16.0f ||
        mv <= 0.0f || mv > 1.0f || p->cg_tol < 0.0f) {
        return BM_ERR_RANGE;
    }
    double nu_d = (double)p->poisson_nu;
    double max_inc = p->nz == 1u ? 4.0 : 8.0;
    double k_diag_hi = p->nz == 1u
                           ? (1.0 / (1.0 - nu_d * nu_d))
                           : (1.0 / ((1.0 + nu_d) * (1.0 - 2.0 * nu_d)));
    double k_diag_lo = 0.25 / (1.0 + nu_d);
    if (!valid_pos_f32((float)(max_inc * (double)p->young_e0 * k_diag_hi)) ||
        !valid_pos_f32((float)((double)p->young_emin * k_diag_lo))) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mech_resp_spec_params_check(const bm_mech_resp_spec_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if ((p->flags & ~BM_MECH_RESP_SPEC_FLAG_SHARED_MODES) != 0u) {
        return BM_ERR_ARG;
    }
    if (p->batch == 0u || p->batch > BM_MECH_RESP_SPEC_MAX_BATCH ||
        p->n_steps < BM_MECH_RESP_SPEC_MIN_STEPS ||
        p->n_steps > BM_MECH_RESP_SPEC_MAX_STEPS || p->n_periods == 0u ||
        p->n_periods > BM_MECH_RESP_SPEC_MAX_PERIODS ||
        p->n_modes > BM_MECH_RESP_SPEC_MAX_MODES ||
        p->n_modes > p->n_periods || p->threads > BM_MECH_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (!isfinite(p->dt) || !isfinite(p->default_damping)) {
        return BM_ERR_NONFINITE;
    }
    if (!valid_pos_f32(p->dt) || p->default_damping < 0.0f ||
        p->default_damping > 0.999f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shared Element Matrix Builders (Used by CPU & GPU Encoders)
// ---------------------------------------------------------------------------

// Builds the exact 12x12 Mindlin-Reissner MITC4 element stiffness matrix Ke,
// the pre-summed interior 9-point 3x3 stencil W_int[9][3][3], and the 9
// boundary-variant 3x3 block-diagonal inverses Minv[9][3][3].
// Boundary code bcode = by * 3 + bx where bx/by in {0=min, 1=interior, 2=max}.
MECH_HIDDEN void bm_mech_build_plate_mitc4(
    double hx, double hy, double E, double nu, double h, double kappa,
    const uint32_t bc_edges[4], float ke_out[144], float w_int_out[81],
    float minv_out[81])
{
    double D = E * h * h * h / (12.0 * (1.0 - nu * nu));
    double G = E / (2.0 * (1.0 + nu));
    double S = kappa * G * h;
    double Ke[12][12];
    memset(Ke, 0, sizeof Ke);

    // 1. Exact 2x2 Gauss-integrated bending stiffness
    const double gp[2] = {-0.57735026918962576451, 0.57735026918962576451};
    const double xi_n[4] = {-1.0, 1.0, 1.0, -1.0};
    const double et_n[4] = {-1.0, -1.0, 1.0, 1.0};
    double db00 = D, db01 = D * nu, db22 = D * 0.5 * (1.0 - nu);
    double jac = 0.25 * hx * hy;

    for (int gx = 0; gx < 2; gx++) {
        for (int gy = 0; gy < 2; gy++) {
            double xi = gp[gx], et = gp[gy];
            double dNx[4], dNy[4];
            for (int a = 0; a < 4; a++) {
                dNx[a] = 0.5 * xi_n[a] * (1.0 + et_n[a] * et) / hx;
                dNy[a] = 0.5 * et_n[a] * (1.0 + xi_n[a] * xi) / hy;
            }
            for (int a = 0; a < 4; a++) {
                int ia_tx = 3 * a + 1, ia_ty = 3 * a + 2;
                for (int b = 0; b < 4; b++) {
                    int ib_tx = 3 * b + 1, ib_ty = 3 * b + 2;
                    Ke[ia_tx][ib_tx] +=
                        jac * (db00 * dNx[a] * dNx[b] + db22 * dNy[a] * dNy[b]);
                    Ke[ia_tx][ib_ty] +=
                        jac * (db01 * dNx[a] * dNy[b] + db22 * dNy[a] * dNx[b]);
                    Ke[ia_ty][ib_tx] +=
                        jac * (db01 * dNy[a] * dNx[b] + db22 * dNx[a] * dNy[b]);
                    Ke[ia_ty][ib_ty] +=
                        jac * (db00 * dNy[a] * dNy[b] + db22 * dNx[a] * dNx[b]);
                }
            }
        }
    }

    // 2. Exact analytical MITC4 shear stiffness (zero locking, zero hourglass)
    // gamma_xz: bottom edge (nodes 0, 1) and top edge (nodes 3, 2)
    double bB[12] = {0}, bT[12] = {0}, bL[12] = {0}, bR[12] = {0};
    bB[0] = -1.0 / hx; bB[3] = 1.0 / hx; bB[1] = -0.5; bB[4] = -0.5;
    bT[9] = -1.0 / hx; bT[6] = 1.0 / hx; bT[10] = -0.5; bT[7] = -0.5;
    // gamma_yz: left edge (nodes 0, 3) and right edge (nodes 1, 2)
    bL[0] = -1.0 / hy; bL[9] = 1.0 / hy; bL[2] = -0.5; bL[11] = -0.5;
    bR[3] = -1.0 / hy; bR[6] = 1.0 / hy; bR[5] = -0.5; bR[8] = -0.5;

    double sf = S * hx * hy / 3.0;
    for (int i = 0; i < 12; i++) {
        for (int j = 0; j < 12; j++) {
            Ke[i][j] += sf * (bB[i] * bB[j] +
                              0.5 * (bB[i] * bT[j] + bT[i] * bB[j]) +
                              bT[i] * bT[j] + bL[i] * bL[j] +
                              0.5 * (bL[i] * bR[j] + bR[i] * bL[j]) +
                              bR[i] * bR[j]);
        }
    }

    for (int i = 0; i < 12; i++) {
        for (int j = 0; j < 12; j++) {
            ke_out[i * 12 + j] = (float)Ke[i][j];
        }
    }

    // 3. Pre-summed interior 9-point 3x3 stencil W_int[(dj+1)*3 + (di+1)][r][c]
    // Element q relative to center node (i,j):
    //   q=0 (SW elem, center is node 2 NE): offsets of nodes 0..3 are (-1,-1),(0,-1),(0,0),(-1,0)
    //   q=1 (SE elem, center is node 3 NW): offsets are (0,-1),(1,-1),(1,0),(0,0)
    //   q=2 (NW elem, center is node 1 SE): offsets are (-1,0),(0,0),(0,1),(-1,1)
    //   q=3 (NE elem, center is node 0 SW): offsets are (0,0),(1,0),(1,1),(0,1)
    const int c_node[4] = {2, 3, 1, 0};
    const int ex_off[4] = {-1, 0, -1, 0};
    const int ey_off[4] = {-1, -1, 0, 0};
    const int nx_loc[4] = {0, 1, 1, 0};
    const int ny_loc[4] = {0, 0, 1, 1};

    double W[9][3][3];
    memset(W, 0, sizeof W);
    for (int q = 0; q < 4; q++) {
        int cn = c_node[q];
        for (int b = 0; b < 4; b++) {
            int di = ex_off[q] + nx_loc[b];
            int dj = ey_off[q] + ny_loc[b];
            int slot = (dj + 1) * 3 + (di + 1);
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    W[slot][r][c] += Ke[3 * cn + r][3 * b + c];
                }
            }
        }
    }
    for (int s = 0; s < 9; s++) {
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) {
                w_int_out[s * 9 + r * 3 + c] = (float)W[s][r][c];
            }
        }
    }

    // 4. Exact 3x3 diagonal block inverses for all 9 (by, bx) boundary types
    for (int by = 0; by < 3; by++) {
        for (int bx = 0; bx < 3; bx++) {
            int has_q[4] = {
                (bx > 0 && by > 0), // SW
                (bx < 2 && by > 0), // SE
                (bx > 0 && by < 2), // NW
                (bx < 2 && by < 2)  // NE
            };
            // Determine fixed DOF mask at this boundary location
            int fix[3] = {0, 0, 0};
            if (bx == 0) { // left edge (x = 0)
                if (bc_edges[0] == BM_MECH_PLATE_BC_CLAMPED) {
                    fix[0] = fix[1] = fix[2] = 1;
                } else if (bc_edges[0] == BM_MECH_PLATE_BC_SIMPLY_SUPPORTED) {
                    fix[0] = 1;
                    fix[2] = 1; // theta_y = 0 along x = 0
                }
            }
            if (bx == 2) { // right edge (x = lx)
                if (bc_edges[1] == BM_MECH_PLATE_BC_CLAMPED) {
                    fix[0] = fix[1] = fix[2] = 1;
                } else if (bc_edges[1] == BM_MECH_PLATE_BC_SIMPLY_SUPPORTED) {
                    fix[0] = 1;
                    fix[2] = 1;
                }
            }
            if (by == 0) { // bottom edge (y = 0)
                if (bc_edges[2] == BM_MECH_PLATE_BC_CLAMPED) {
                    fix[0] = fix[1] = fix[2] = 1;
                } else if (bc_edges[2] == BM_MECH_PLATE_BC_SIMPLY_SUPPORTED) {
                    fix[0] = 1;
                    fix[1] = 1; // theta_x = 0 along y = 0
                }
            }
            if (by == 2) { // top edge (y = ly)
                if (bc_edges[3] == BM_MECH_PLATE_BC_CLAMPED) {
                    fix[0] = fix[1] = fix[2] = 1;
                } else if (bc_edges[3] == BM_MECH_PLATE_BC_SIMPLY_SUPPORTED) {
                    fix[0] = 1;
                    fix[1] = 1;
                }
            }
            double A[3][3] = {{0}};
            for (int q = 0; q < 4; q++) {
                if (!has_q[q]) continue;
                int cn = c_node[q];
                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 3; c++) {
                        A[r][c] += Ke[3 * cn + r][3 * cn + c];
                    }
                }
            }
            for (int r = 0; r < 3; r++) {
                if (fix[r]) {
                    for (int c = 0; c < 3; c++) A[r][c] = A[c][r] = 0.0;
                    A[r][r] = 1.0;
                }
            }
            // Exact 3x3 inverse via cofactors (A is SPD)
            double det =
                A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
            double inv[3][3] = {{0}};
            if (det > 0.0 && isfinite(det)) {
                inv[0][0] = (A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det;
                inv[0][1] = (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det;
                inv[0][2] = (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det;
                inv[1][0] = inv[0][1];
                inv[1][1] = (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det;
                inv[1][2] = (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det;
                inv[2][0] = inv[0][2];
                inv[2][1] = inv[1][2];
                inv[2][2] = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det;
            }
            for (int r = 0; r < 3; r++) {
                if (fix[r]) {
                    for (int c = 0; c < 3; c++) inv[r][c] = inv[c][r] = 0.0;
                }
            }
            int code = by * 3 + bx;
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    minv_out[code * 9 + r * 3 + c] = (float)inv[r][c];
                }
            }
        }
    }
}

// Builds exact E=1 8x8 Q4 plane-stress stiffness matrix (2D) for SIMP.
// Nodes: 0=(0,0), 1=(1,0), 2=(1,1), 3=(0,1); DOF order: [u0,v0,u1,v1,u2,v2,u3,v3].
MECH_HIDDEN void bm_mech_build_q4_k0(double nu, float k0_out[64])
{
    double K[8][8];
    memset(K, 0, sizeof K);
    const double gp[2] = {-0.57735026918962576451, 0.57735026918962576451};
    const double xi_n[4] = {-1.0, 1.0, 1.0, -1.0};
    const double et_n[4] = {-1.0, -1.0, 1.0, 1.0};
    double c = 1.0 / (1.0 - nu * nu);
    double D00 = c, D01 = c * nu, D22 = c * 0.5 * (1.0 - nu);

    for (int gx = 0; gx < 2; gx++) {
        for (int gy = 0; gy < 2; gy++) {
            double xi = gp[gx], et = gp[gy];
            double dNx[4], dNy[4];
            for (int a = 0; a < 4; a++) {
                dNx[a] = 0.5 * xi_n[a] * (1.0 + et_n[a] * et);
                dNy[a] = 0.5 * et_n[a] * (1.0 + xi_n[a] * xi);
            }
            // Jacobian det for reference [0,1]^2 element is 1/4
            double w = 0.25;
            for (int a = 0; a < 4; a++) {
                for (int b = 0; b < 4; b++) {
                    K[2 * a][2 * b] +=
                        w * (D00 * dNx[a] * dNx[b] + D22 * dNy[a] * dNy[b]);
                    K[2 * a][2 * b + 1] +=
                        w * (D01 * dNx[a] * dNy[b] + D22 * dNy[a] * dNx[b]);
                    K[2 * a + 1][2 * b] +=
                        w * (D01 * dNy[a] * dNx[b] + D22 * dNx[a] * dNy[b]);
                    K[2 * a + 1][2 * b + 1] +=
                        w * (D00 * dNy[a] * dNy[b] + D22 * dNx[a] * dNx[b]);
                }
            }
        }
    }
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) k0_out[i * 8 + j] = (float)K[i][j];
    }
}

// Builds exact E=1 24x24 H8 3D hexahedral elasticity matrix for SIMP.
// Nodes: idx = iz*4 + iy*2 + ix (ix,iy,iz in {0,1}); DOF order: [u,v,w] per node.
MECH_HIDDEN void bm_mech_build_h8_k0(double nu, float k0_out[576])
{
    double K[24][24];
    memset(K, 0, sizeof K);
    const double gp[2] = {-0.57735026918962576451, 0.57735026918962576451};
    double lam = nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    double mu = 0.5 / (1.0 + nu);
    double c11 = lam + 2.0 * mu, c12 = lam, c44 = mu;
    double w = 0.125; // det(J) = 1/8 on [0,1]^3

    for (int gx = 0; gx < 2; gx++) {
        for (int gy = 0; gy < 2; gy++) {
            for (int gz = 0; gz < 2; gz++) {
                double xi = gp[gx], et = gp[gy], ze = gp[gz];
                double dNx[8], dNy[8], dNz[8];
                for (int a = 0; a < 8; a++) {
                    double sx = (a & 1) ? 1.0 : -1.0;
                    double sy = (a & 2) ? 1.0 : -1.0;
                    double sz = (a & 4) ? 1.0 : -1.0;
                    dNx[a] = 0.25 * sx * (1.0 + sy * et) * (1.0 + sz * ze);
                    dNy[a] = 0.25 * sy * (1.0 + sx * xi) * (1.0 + sz * ze);
                    dNz[a] = 0.25 * sz * (1.0 + sx * xi) * (1.0 + sy * et);
                }
                for (int a = 0; a < 8; a++) {
                    for (int b = 0; b < 8; b++) {
                        int ra = 3 * a, cb = 3 * b;
                        K[ra][cb] += w * (c11 * dNx[a] * dNx[b] +
                                          c44 * (dNy[a] * dNy[b] + dNz[a] * dNz[b]));
                        K[ra][cb + 1] +=
                            w * (c12 * dNx[a] * dNy[b] + c44 * dNy[a] * dNx[b]);
                        K[ra][cb + 2] +=
                            w * (c12 * dNx[a] * dNz[b] + c44 * dNz[a] * dNx[b]);
                        K[ra + 1][cb] +=
                            w * (c12 * dNy[a] * dNx[b] + c44 * dNx[a] * dNy[b]);
                        K[ra + 1][cb + 1] +=
                            w * (c11 * dNy[a] * dNy[b] +
                                 c44 * (dNx[a] * dNx[b] + dNz[a] * dNz[b]));
                        K[ra + 1][cb + 2] +=
                            w * (c12 * dNy[a] * dNz[b] + c44 * dNz[a] * dNy[b]);
                        K[ra + 2][cb] +=
                            w * (c12 * dNz[a] * dNx[b] + c44 * dNx[a] * dNz[b]);
                        K[ra + 2][cb + 1] +=
                            w * (c12 * dNz[a] * dNy[b] + c44 * dNy[a] * dNz[b]);
                        K[ra + 2][cb + 2] +=
                            w * (c11 * dNz[a] * dNz[b] +
                                 c44 * (dNx[a] * dNx[b] + dNy[a] * dNy[b]));
                    }
                }
            }
        }
    }
    for (int i = 0; i < 24; i++) {
        for (int j = 0; j < 24; j++) k0_out[i * 24 + j] = (float)K[i][j];
    }
}

// ---------------------------------------------------------------------------
// Pillar 1: Batched 3D Timoshenko Beam-Column Space-Frame & Truss Solver
// ---------------------------------------------------------------------------

typedef struct frame3d_elem_geo {
    double R[9]; // 3x3 global->local rotation rows [ex; ey; ez]
    double L, ka, kt, cz, cy, phi_y, phi_z;
    double A, Iy, Iz, J, cy_f, cz_f, rt;
    uint32_t n0, n1;
} frame3d_elem_geo;

static uint32_t frame3d_build_elem(const float *xyz, uint32_t n_nodes,
                                   uint32_t n0, uint32_t n1, const float *pr,
                                   frame3d_elem_geo *g)
{
    if (n0 >= n_nodes || n1 >= n_nodes || n0 == n1) return MECH_ST_RANGE;
    double E = (double)pr[0], G = (double)pr[1], A = (double)pr[2];
    double Iy = (double)pr[3], Iz = (double)pr[4], J = (double)pr[5];
    double ky = (double)pr[6], kz = (double)pr[7];
    double cy_f = (double)pr[8], cz_f = (double)pr[9];
    double roll = (double)pr[10], rt = (double)pr[11];

    if (!valid_pos_f32(pr[0]) || !valid_pos_f32(pr[1]) ||
        !valid_pos_f32(pr[2]) || !valid_pos_f32(pr[3]) ||
        !valid_pos_f32(pr[4]) || !valid_pos_f32(pr[5]) || ky < 0.0 ||
        kz < 0.0 || cy_f < 0.0 || cz_f < 0.0 || rt < 0.0) {
        return MECH_ST_RANGE;
    }

    double dx = (double)xyz[n1 * 3u + 0u] - (double)xyz[n0 * 3u + 0u];
    double dy = (double)xyz[n1 * 3u + 1u] - (double)xyz[n0 * 3u + 1u];
    double dz = (double)xyz[n1 * 3u + 2u] - (double)xyz[n0 * 3u + 2u];
    double mx = fabs(dx);
    if (fabs(dy) > mx) mx = fabs(dy);
    if (fabs(dz) > mx) mx = fabs(dz);
    if (!(mx > 0.0) || !isfinite(mx)) return MECH_ST_RANGE;
    double sx = dx / mx, sy = dy / mx, sz = dz / mx;
    double L = mx * sqrt(sx * sx + sy * sy + sz * sz);
    if (!valid_pos_f32((float)L)) return MECH_ST_RANGE;

    double ex[3] = {dx / L, dy / L, dz / L};
    double ref[3] = {0.0, 0.0, 1.0};
    if (fabs(ex[2]) >= 0.99) {
        ref[0] = 0.0; ref[1] = 1.0; ref[2] = 0.0;
    }
    // ey0 = normalize(ref x ex)
    double ey0[3] = {ref[1] * ex[2] - ref[2] * ex[1],
                     ref[2] * ex[0] - ref[0] * ex[2],
                     ref[0] * ex[1] - ref[1] * ex[0]};
    double eyn = sqrt(ey0[0] * ey0[0] + ey0[1] * ey0[1] + ey0[2] * ey0[2]);
    if (!(eyn > 0.0) || !isfinite(eyn)) return MECH_ST_RANGE;
    ey0[0] /= eyn; ey0[1] /= eyn; ey0[2] /= eyn;
    // ez0 = ex x ey0
    double ez0[3] = {ex[1] * ey0[2] - ex[2] * ey0[1],
                     ex[2] * ey0[0] - ex[0] * ey0[2],
                     ex[0] * ey0[1] - ex[1] * ey0[0]};
    double cr = cos(roll), sr = sin(roll);
    g->R[0] = ex[0]; g->R[1] = ex[1]; g->R[2] = ex[2];
    g->R[3] = cr * ey0[0] + sr * ez0[0];
    g->R[4] = cr * ey0[1] + sr * ez0[1];
    g->R[5] = cr * ey0[2] + sr * ez0[2];
    g->R[6] = -sr * ey0[0] + cr * ez0[0];
    g->R[7] = -sr * ey0[1] + cr * ez0[1];
    g->R[8] = -sr * ey0[2] + cr * ez0[2];

    double phi_y = 0.0, phi_z = 0.0;
    if (ky > 0.0) {
        double den = ky * G * A * L * L;
        if (!(den > 0.0) || !isfinite(den)) return MECH_ST_RANGE;
        phi_y = (12.0 * E * Iz) / den;
        if (!isfinite(phi_y) || !isfinite((float)phi_y)) return MECH_ST_RANGE;
    }
    if (kz > 0.0) {
        double den = kz * G * A * L * L;
        if (!(den > 0.0) || !isfinite(den)) return MECH_ST_RANGE;
        phi_z = (12.0 * E * Iy) / den;
        if (!isfinite(phi_z) || !isfinite((float)phi_z)) return MECH_ST_RANGE;
    }
    double ka = (E * A) / L;
    double kt = (G * J) / L;
    double L2 = L * L, L3 = L2 * L;
    double cz = (E * Iz) / ((1.0 + phi_y) * L3);
    double cy = (E * Iy) / ((1.0 + phi_z) * L3);
    if (!valid_pos_f32((float)ka) || !valid_pos_f32((float)kt) ||
        !valid_pos_f32((float)cz) || !valid_pos_f32((float)cy) ||
        !isfinite((float)(12.0 * cz)) || !isfinite((float)(12.0 * cy)) ||
        !isfinite((float)((4.0 + phi_y) * L2 * cz)) ||
        !isfinite((float)((4.0 + phi_z) * L2 * cy))) {
        return MECH_ST_RANGE;
    }
    g->L = L; g->ka = ka; g->kt = kt; g->cz = cz; g->cy = cy;
    g->phi_y = phi_y; g->phi_z = phi_z;
    g->A = A; g->Iy = Iy; g->Iz = Iz; g->J = J;
    g->cy_f = cy_f; g->cz_f = cz_f; g->rt = rt;
    g->n0 = n0; g->n1 = n1;
    return 0u;
}

static void frame3d_kloc(const frame3d_elem_geo *g, double Kl[12][12])
{
    memset(Kl, 0, sizeof(double) * 144u);
    double L = g->L, L2 = L * L;
    double ka = g->ka, kt = g->kt, cz = g->cz, cy = g->cy;
    double py = g->phi_y, pz = g->phi_z;

    Kl[0][0] = ka;  Kl[0][6] = -ka; Kl[6][0] = -ka; Kl[6][6] = ka;
    Kl[3][3] = kt;  Kl[3][9] = -kt; Kl[9][3] = -kt; Kl[9][9] = kt;

    // x-y bending: (1: uy0, 5: tz0, 7: uy1, 11: tz1), du_y/dx = +theta_z
    double z12 = 12.0 * cz, z6 = 6.0 * L * cz;
    double z4 = (4.0 + py) * L2 * cz, z2 = (2.0 - py) * L2 * cz;
    Kl[1][1] = z12;  Kl[1][5] = z6;   Kl[1][7] = -z12; Kl[1][11] = z6;
    Kl[5][1] = z6;   Kl[5][5] = z4;   Kl[5][7] = -z6;  Kl[5][11] = z2;
    Kl[7][1] = -z12; Kl[7][5] = -z6;  Kl[7][7] = z12;  Kl[7][11] = -z6;
    Kl[11][1] = z6;  Kl[11][5] = z2;  Kl[11][7] = -z6; Kl[11][11] = z4;

    // x-z bending: (2: uz0, 4: ty0, 8: uz1, 10: ty1), du_z/dx = -theta_y
    double y12 = 12.0 * cy, y6 = 6.0 * L * cy;
    double y4 = (4.0 + pz) * L2 * cy, y2 = (2.0 - pz) * L2 * cy;
    Kl[2][2] = y12;  Kl[2][4] = -y6;  Kl[2][8] = -y12; Kl[2][10] = -y6;
    Kl[4][2] = -y6;  Kl[4][4] = y4;   Kl[4][8] = y6;   Kl[4][10] = y2;
    Kl[8][2] = -y12; Kl[8][4] = y6;   Kl[8][8] = y12;  Kl[8][10] = y6;
    Kl[10][2] = -y6; Kl[10][4] = y2;  Kl[10][8] = y6;  Kl[10][10] = y4;
}

static uint32_t frame3d_solve_one(
    const float *xyz, const uint32_t *enodes, const float *eprops,
    const uint32_t *bcm, const float *loads, uint32_t N, uint32_t M,
    float *disp, float *eforces, float *estress, float *reac,
    double *ws_K, double *ws_vec, frame3d_elem_geo *ws_geo,
    double *tot_out, double *sc_out, double *ss_out, double *pk_out)
{
    uint32_t D = 6u * N;
    uint32_t bw_nodes = 0u;
    for (uint32_t e = 0u; e < M; e++) {
        uint32_t n0 = enodes[e * 2u], n1 = enodes[e * 2u + 1u];
        uint32_t st =
            frame3d_build_elem(xyz, N, n0, n1, eprops + (size_t)e * 12u, &ws_geo[e]);
        if (st != 0u) return st;
        uint32_t dn = n0 > n1 ? (n0 - n1) : (n1 - n0);
        if (dn > bw_nodes) bw_nodes = dn;
    }

    uint32_t bw = 6u * (bw_nodes + 1u) - 1u;
    if (bw >= D) bw = D - 1u;
    uint32_t stride = bw + 1u;
    // Lower-banded storage: K_band[i * stride + (i - j)] for max(0, i-bw) <= j <= i.
    // If bw == D - 1, this seamlessly covers the entire lower triangle.
    memset(ws_K, 0, (size_t)D * stride * sizeof(double));

    for (uint32_t e = 0u; e < M; e++) {
        const frame3d_elem_geo *g = &ws_geo[e];
        double Kl[12][12], Tmp[12][12], Kg[12][12];
        frame3d_kloc(g, Kl);
        // Tmp = Kl * T (block 3x3 right-multiply by R)
        for (int r = 0; r < 12; r++) {
            for (int blk = 0; blk < 4; blk++) {
                int c0 = blk * 3;
                double a0 = Kl[r][c0], a1 = Kl[r][c0 + 1], a2 = Kl[r][c0 + 2];
                for (int c = 0; c < 3; c++) {
                    Tmp[r][c0 + c] =
                        a0 * g->R[0 + c] + a1 * g->R[3 + c] + a2 * g->R[6 + c];
                }
            }
        }
        // Kg = T^T * Tmp (block 3x3 left-multiply by R^T)
        for (int blk = 0; blk < 4; blk++) {
            int r0 = blk * 3;
            for (int c = 0; c < 12; c++) {
                double t0 = Tmp[r0][c], t1 = Tmp[r0 + 1][c], t2 = Tmp[r0 + 2][c];
                for (int r = 0; r < 3; r++) {
                    Kg[r0 + r][c] =
                        g->R[0 + r] * t0 + g->R[3 + r] * t1 + g->R[6 + r] * t2;
                }
            }
        }
        uint32_t map[12];
        for (uint32_t k = 0u; k < 6u; k++) {
            map[k] = g->n0 * 6u + k;
            map[6u + k] = g->n1 * 6u + k;
        }
        for (int a = 0; a < 12; a++) {
            uint32_t gi = map[a];
            for (int b = 0; b < 12; b++) {
                uint32_t gj = map[b];
                if (gj <= gi) {
                    ws_K[(size_t)gi * stride + (gi - gj)] += Kg[a][b];
                }
            }
        }
    }

    double *rhs = ws_vec;
    double *scl = ws_vec + D;
    double *u_d = ws_vec + 2u * D;
    for (uint32_t i = 0u; i < D; i++) {
        if (bcm[i] != 0u) {
            uint32_t j_lo = i > bw ? i - bw : 0u;
            for (uint32_t j = j_lo; j < i; j++) {
                ws_K[(size_t)i * stride + (i - j)] = 0.0;
            }
            uint32_t i_hi = i + bw < D ? i + bw : D - 1u;
            for (uint32_t ii = i + 1u; ii <= i_hi; ii++) {
                ws_K[(size_t)ii * stride + (ii - i)] = 0.0;
            }
            ws_K[(size_t)i * stride] = 1.0;
            rhs[i] = 0.0;
        } else {
            rhs[i] = (double)loads[i];
        }
    }

    // Diagonal equilibration S K S for optimal numerical conditioning
    for (uint32_t i = 0u; i < D; i++) {
        double di = ws_K[(size_t)i * stride];
        if (!(di > 0.0) || !isfinite(di)) return MECH_ST_RANGE;
        scl[i] = 1.0 / sqrt(di);
    }
    for (uint32_t i = 0u; i < D; i++) {
        double si = scl[i];
        uint32_t j_lo = i > bw ? i - bw : 0u;
        for (uint32_t j = j_lo; j <= i; j++) {
            ws_K[(size_t)i * stride + (i - j)] *= si * scl[j];
        }
        rhs[i] *= si;
    }

    // Banded Cholesky L L^T = S K S (in-place in lower band, NEON f64 vectorized)
    double col_rev[384];
    for (uint32_t k = 0u; k < D; k++) {
        double d = ws_K[(size_t)k * stride];
        if (!(d > 1e-13) || !isfinite(d)) return MECH_ST_RANGE;
        double lkk = sqrt(d);
        double inv_lkk = 1.0 / lkk;
        ws_K[(size_t)k * stride] = lkk;
        uint32_t i_hi = k + bw < D ? k + bw : D - 1u;
        uint32_t m_rem = i_hi - k;
        for (uint32_t off = 1u; off <= m_rem; off++) {
            double v = ws_K[(size_t)(k + off) * stride + off] * inv_lkk;
            ws_K[(size_t)(k + off) * stride + off] = v;
            col_rev[m_rem - off] = v;
        }
        for (uint32_t off = 1u; off <= m_rem; off++) {
            double lik = col_rev[m_rem - off];
            if (lik == 0.0) continue;
            double *row_i = ws_K + (size_t)(k + off) * stride;
            const double *cr = col_rev + (m_rem - off);
            uint32_t c = 0u;
            float64x2_t vlik = vdupq_n_f64(lik);
            for (; c + 4u <= off; c += 4u) {
                float64x2_t r0 = vld1q_f64(row_i + c);
                float64x2_t r1 = vld1q_f64(row_i + c + 2u);
                float64x2_t l0 = vld1q_f64(cr + c);
                float64x2_t l1 = vld1q_f64(cr + c + 2u);
                vst1q_f64(row_i + c, vfmsq_f64(r0, vlik, l0));
                vst1q_f64(row_i + c + 2u, vfmsq_f64(r1, vlik, l1));
            }
            for (; c + 2u <= off; c += 2u) {
                float64x2_t r0 = vld1q_f64(row_i + c);
                float64x2_t l0 = vld1q_f64(cr + c);
                vst1q_f64(row_i + c, vfmsq_f64(r0, vlik, l0));
            }
            for (; c < off; c++) row_i[c] -= lik * cr[c];
        }
    }

    // Forward solve L y = rhs
    for (uint32_t i = 0u; i < D; i++) {
        double s = rhs[i];
        uint32_t j_lo = i > bw ? i - bw : 0u;
        const double *row_i = ws_K + (size_t)i * stride;
        for (uint32_t j = j_lo; j < i; j++) s -= row_i[i - j] * u_d[j];
        u_d[i] = s / row_i[0];
    }
    // Back solve L^T z = y
    for (uint32_t i = D; i-- > 0u;) {
        double s = u_d[i];
        uint32_t k_hi = i + bw < D ? i + bw : D - 1u;
        for (uint32_t k = i + 1u; k <= k_hi; k++) {
            s -= ws_K[(size_t)k * stride + (k - i)] * u_d[k];
        }
        u_d[i] = s / ws_K[(size_t)i * stride];
    }
    for (uint32_t i = 0u; i < D; i++) {
        u_d[i] = bcm[i] != 0u ? 0.0 : (u_d[i] * scl[i]);
        float uf = (float)u_d[i];
        if (!isfinite(uf)) return MECH_ST_RANGE;
        disp[i] = uf;
        if (tot_out != NULL) *tot_out += (double)uf;
        if (sc_out != NULL) ssq_add_d(sc_out, ss_out, (double)uf);
        if (pk_out != NULL && fabs((double)uf) > *pk_out) {
            *pk_out = fabs((double)uf);
        }
    }

    // Optional recovery: local end forces, max von Mises stress, and reactions
    if (eforces != NULL || estress != NULL || reac != NULL) {
        double *r_acc = reac != NULL ? rhs : NULL;
        if (r_acc != NULL) {
            for (uint32_t i = 0u; i < D; i++) r_acc[i] = -(double)loads[i];
        }
        for (uint32_t e = 0u; e < M; e++) {
            const frame3d_elem_geo *g = &ws_geo[e];
            double ug[12], ul[12], fl[12];
            for (uint32_t k = 0u; k < 6u; k++) {
                ug[k] = u_d[g->n0 * 6u + k];
                ug[6u + k] = u_d[g->n1 * 6u + k];
            }
            for (int blk = 0; blk < 4; blk++) {
                int o = blk * 3;
                for (int r = 0; r < 3; r++) {
                    ul[o + r] = g->R[r * 3 + 0] * ug[o + 0] +
                                g->R[r * 3 + 1] * ug[o + 1] +
                                g->R[r * 3 + 2] * ug[o + 2];
                }
            }
            double L = g->L, L2 = L * L;
            double z12 = 12.0 * g->cz, z6 = 6.0 * L * g->cz;
            double z4 = (4.0 + g->phi_y) * L2 * g->cz;
            double z2 = (2.0 - g->phi_y) * L2 * g->cz;
            double y12 = 12.0 * g->cy, y6 = 6.0 * L * g->cy;
            double y4 = (4.0 + g->phi_z) * L2 * g->cy;
            double y2 = (2.0 - g->phi_z) * L2 * g->cy;
            fl[0] = g->ka * (ul[0] - ul[6]); fl[6] = -fl[0];
            fl[3] = g->kt * (ul[3] - ul[9]); fl[9] = -fl[3];
            fl[1] = z12 * (ul[1] - ul[7]) + z6 * (ul[5] + ul[11]); fl[7] = -fl[1];
            fl[5] = z6 * (ul[1] - ul[7]) + z4 * ul[5] + z2 * ul[11];
            fl[11] = z6 * (ul[1] - ul[7]) + z2 * ul[5] + z4 * ul[11];
            fl[2] = y12 * (ul[2] - ul[8]) - y6 * (ul[4] + ul[10]); fl[8] = -fl[2];
            fl[4] = -y6 * (ul[2] - ul[8]) + y4 * ul[4] + y2 * ul[10];
            fl[10] = -y6 * (ul[2] - ul[8]) + y2 * ul[4] + y4 * ul[10];
            if (eforces != NULL) {
                for (int r = 0; r < 12; r++) {
                    float ff = (float)fl[r];
                    if (!isfinite(ff)) return MECH_ST_RANGE;
                    eforces[(size_t)e * 12u + (size_t)r] = ff;
                }
            }
            if (estress != NULL) {
                double n_max = fmax(fabs(fl[0]), fabs(fl[6]));
                double vy_max = fmax(fabs(fl[1]), fabs(fl[7]));
                double vz_max = fmax(fabs(fl[2]), fabs(fl[8]));
                double tx_max = fmax(fabs(fl[3]), fabs(fl[9]));
                double my_max = fmax(fabs(fl[4]), fabs(fl[10]));
                double mz_max = fmax(fabs(fl[5]), fabs(fl[11]));
                double s_ax = n_max / g->A;
                double s_b = (mz_max * g->cy_f) / g->Iz +
                             (my_max * g->cz_f) / g->Iy;
                double tau = (vy_max + vz_max) / g->A + (tx_max * g->rt) / g->J;
                double sn = s_ax + s_b;
                double vm = hypot(sn, sqrt(3.0) * tau);
                float vmf = (float)vm;
                if (!isfinite(vmf)) return MECH_ST_RANGE;
                estress[e] = vmf;
            }
            if (r_acc != NULL) {
                uint32_t nodes[2] = {g->n0, g->n1};
                for (int end = 0; end < 2; end++) {
                    for (int sub = 0; sub < 2; sub++) {
                        int lo = end * 6 + sub * 3;
                        uint32_t go = nodes[end] * 6u + (uint32_t)(sub * 3);
                        for (int c = 0; c < 3; c++) {
                            r_acc[go + (uint32_t)c] +=
                                g->R[0 * 3 + c] * fl[lo + 0] +
                                g->R[1 * 3 + c] * fl[lo + 1] +
                                g->R[2 * 3 + c] * fl[lo + 2];
                        }
                    }
                }
            }
        }
        if (reac != NULL) {
            for (uint32_t i = 0u; i < D; i++) {
                float rf = bcm[i] != 0u ? (float)r_acc[i] : 0.0f;
                if (!isfinite(rf)) return MECH_ST_RANGE;
                reac[i] = rf;
            }
        }
    }
    return 0u;
}

typedef struct frame3d_job {
    const float *xyz, *eprops, *loads;
    const uint32_t *enodes, *bcm;
    float *disp, *eforces, *estress, *reac;
    uint32_t b0, b1, N, M, shared_topo, parts;
    int want_info;
    _Atomic uint32_t status;
    double tot[BM_SME_MAX_THREADS], sc[BM_SME_MAX_THREADS],
        ss[BM_SME_MAX_THREADS], pk[BM_SME_MAX_THREADS];
} frame3d_job;

static void frame3d_worker(void *vctx, uint32_t tid)
{
    frame3d_job *j = (frame3d_job *)vctx;
    uint32_t span = j->b1 - j->b0;
    uint32_t s0 = j->b0 + (uint32_t)(((uint64_t)span * tid) / j->parts);
    uint32_t s1 = j->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->parts);
    if (s0 >= s1) return;

    uint32_t N = j->N, M = j->M, D = 6u * N;
    double *ws_K = (double *)malloc((size_t)D * D * sizeof(double));
    double *ws_vec = (double *)malloc((size_t)3u * D * sizeof(double));
    frame3d_elem_geo *ws_geo =
        (frame3d_elem_geo *)malloc((size_t)M * sizeof(frame3d_elem_geo));
    if (ws_K == NULL || ws_vec == NULL || ws_geo == NULL) {
        free(ws_K); free(ws_vec); free(ws_geo);
        st_or_atomic(&j->status, MECH_ST_MEMORY);
        return;
    }

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    for (uint32_t b = s0; b < s1; b++) {
        const float *xyz_b =
            j->shared_topo ? j->xyz : j->xyz + (size_t)b * N * 3u;
        const uint32_t *en_b =
            j->shared_topo ? j->enodes : j->enodes + (size_t)b * M * 2u;
        const float *ep_b =
            j->shared_topo ? j->eprops : j->eprops + (size_t)b * M * 12u;
        const uint32_t *bc_b =
            j->shared_topo ? j->bcm : j->bcm + (size_t)b * D;
        const float *ld_b = j->loads + (size_t)b * D;

        // Validate finiteness strictly before range!
        uint32_t vst = neon_check_finite_arr(ld_b, D);
        if (!j->shared_topo) {
            vst |= neon_check_finite_arr(xyz_b, (size_t)N * 3u);
            vst |= neon_check_finite_arr(ep_b, (size_t)M * 12u);
        }
        if ((vst & MECH_ST_NONFINITE) != 0u) {
            st_or_atomic(&j->status, MECH_ST_NONFINITE);
            continue;
        }
        if (!j->shared_topo) vst |= check_bc_mask_u32(bc_b, D);
        if (vst != 0u) {
            st_or_atomic(&j->status, vst);
            continue;
        }
        if ((atomic_load_explicit(&j->status, memory_order_relaxed) &
             (MECH_ST_NONFINITE | MECH_ST_RANGE | MECH_ST_MEMORY)) != 0u) {
            continue;
        }
        uint32_t rst = frame3d_solve_one(
            xyz_b, en_b, ep_b, bc_b, ld_b, N, M, j->disp + (size_t)b * D,
            j->eforces ? j->eforces + (size_t)b * M * 12u : NULL,
            j->estress ? j->estress + (size_t)b * M : NULL,
            j->reac ? j->reac + (size_t)b * D : NULL, ws_K, ws_vec, ws_geo,
            j->want_info ? &tot : NULL, j->want_info ? &sc : NULL,
            j->want_info ? &ss : NULL, j->want_info ? &pk : NULL);
        if (rst != 0u) st_or_atomic(&j->status, rst);
    }

    j->tot[tid] = tot; j->sc[tid] = sc; j->ss[tid] = ss; j->pk[tid] = pk;
    free(ws_K); free(ws_vec); free(ws_geo);
}

MECH_HIDDEN bm_status bm_mech_cpu_frame3d_range(
    const float *node_xyz_in, const uint32_t *elem_nodes_in,
    const float *elem_props_in, const uint32_t *bc_mask_in,
    const float *loads_in, float *disp_out, float *elem_forces_out,
    float *elem_stress_out, float *reactions_out,
    const bm_mech_frame3d_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *sc_out, double *ss_out, double *pk_out)
{
    uint32_t span = b1 - b0, N = params->n_nodes, M = params->n_elems;
    uint32_t D = 6u * N;
    uint32_t shared_topo =
        (params->flags & BM_MECH_FRAME3D_FLAG_SHARED_TOPO) != 0u ? 1u : 0u;

    // Validate shared topology inputs first, scanning all for NONFINITE before RANGE
    uint32_t pre_st = 0u;
    if (shared_topo) {
        pre_st |= neon_check_finite_arr(node_xyz_in, (size_t)N * 3u);
        pre_st |= neon_check_finite_arr(elem_props_in, (size_t)M * 12u);
        if ((pre_st & MECH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
        pre_st |= check_bc_mask_u32(bc_mask_in, D);
    }

    uint32_t parts = resolve_threads(params->threads, span, 1u);
    frame3d_job job;
    memset(&job, 0, sizeof job);
    job.xyz = node_xyz_in; job.enodes = elem_nodes_in;
    job.eprops = elem_props_in; job.bcm = bc_mask_in; job.loads = loads_in;
    job.disp = disp_out; job.eforces = elem_forces_out;
    job.estress = elem_stress_out; job.reac = reactions_out;
    job.b0 = b0; job.b1 = b1; job.N = N; job.M = M;
    job.shared_topo = shared_topo; job.parts = parts;
    job.want_info = (tot_out != NULL || sc_out != NULL);
    atomic_init(&job.status, pre_st);

    if (parts == 1u) frame3d_worker(&job, 0u);
    else bm_sme_pool_run(frame3d_worker, &job, parts);

    uint32_t f = atomic_load_explicit(&job.status, memory_order_relaxed);
    if (f != 0u) return flags_to_status(f);

    if (job.want_info) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += job.tot[t];
            ssq_merge_d(&sc, &ss, job.sc[t], job.ss[t]);
            if (job.pk[t] > pk) pk = job.pk[t];
        }
        if (tot_out) *tot_out = tot;
        if (sc_out) *sc_out = sc;
        if (ss_out) *ss_out = ss;
        if (pk_out) *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_mech_frame3d_f32(
    const float *node_xyz_in, const uint32_t *elem_nodes_in,
    const float *elem_props_in, const uint32_t *bc_mask_in,
    const float *loads_in, float *disp_out, float *elem_forces_out,
    float *elem_stress_out, float *reactions_out,
    const bm_mech_frame3d_params *params, bm_mech_info *info)
{
    bm_status st = bm_mech_frame3d_params_check(params);
    if (st != BM_OK) return st;
    if (!node_xyz_in || !elem_nodes_in || !elem_props_in || !bc_mask_in ||
        !loads_in || !disp_out) {
        return BM_ERR_ARG;
    }
    uint32_t B = params->batch, N = params->n_nodes, M = params->n_elems;
    uint32_t D = 6u * N;
    int sh = (params->flags & BM_MECH_FRAME3D_FLAG_SHARED_TOPO) != 0u;
    size_t tB = sh ? 1u : (size_t)B;
    const mech_ptr_range outs[] = {
        {disp_out, (size_t)B * D * 4u},
        {elem_forces_out, elem_forces_out ? (size_t)B * M * 48u : 0u},
        {elem_stress_out, elem_stress_out ? (size_t)B * M * 4u : 0u},
        {reactions_out, reactions_out ? (size_t)B * D * 4u : 0u},
    };
    const mech_ptr_range ins[] = {
        {node_xyz_in, tB * N * 12u},
        {elem_nodes_in, tB * M * 8u},
        {elem_props_in, tB * M * 48u},
        {bc_mask_in, tB * D * 4u},
        {loads_in, (size_t)B * D * 4u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 5u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_mech_cpu_frame3d_range(
        node_xyz_in, elem_nodes_in, elem_props_in, bc_mask_in, loads_in,
        disp_out, elem_forces_out, elem_stress_out, reactions_out, params, 0u,
        B, info ? &tot : NULL, info ? &sc : NULL, info ? &ss : NULL,
        info ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->total_value = tot;
        info->output_rms = sc * sqrt(ss / ((double)B * (double)D));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Mindlin-Reissner Shear-Deformable Plate Bending Solver (MITC4)
// ---------------------------------------------------------------------------

typedef struct plate_level {
    uint32_t nx, ny;
    float hx, hy;
    float ke[144];
    float w_int[81];
    float minv[81];
    uint32_t bc_edges[4];
} plate_level;

static inline int plate_dof_fixed(uint32_t ix, uint32_t iy, uint32_t nx,
                                  uint32_t ny, const uint32_t bc[4], int dof)
{
    if (ix == 0u) {
        if (bc[0] == BM_MECH_PLATE_BC_CLAMPED) return 1;
        if (bc[0] == BM_MECH_PLATE_BC_SIMPLY_SUPPORTED && (dof == 0 || dof == 2))
            return 1;
    }
    if (ix == nx - 1u) {
        if (bc[1] == BM_MECH_PLATE_BC_CLAMPED) return 1;
        if (bc[1] == BM_MECH_PLATE_BC_SIMPLY_SUPPORTED && (dof == 0 || dof == 2))
            return 1;
    }
    if (iy == 0u) {
        if (bc[2] == BM_MECH_PLATE_BC_CLAMPED) return 1;
        if (bc[2] == BM_MECH_PLATE_BC_SIMPLY_SUPPORTED && (dof == 0 || dof == 1))
            return 1;
    }
    if (iy == ny - 1u) {
        if (bc[3] == BM_MECH_PLATE_BC_CLAMPED) return 1;
        if (bc[3] == BM_MECH_PLATE_BC_SIMPLY_SUPPORTED && (dof == 0 || dof == 1))
            return 1;
    }
    return 0;
}

static inline uint32_t plate_bcode(uint32_t ix, uint32_t iy, uint32_t nx,
                                   uint32_t ny)
{
    uint32_t bx = ix == 0u ? 0u : (ix == nx - 1u ? 2u : 1u);
    uint32_t by = iy == 0u ? 0u : (iy == ny - 1u ? 2u : 1u);
    return by * 3u + bx;
}

typedef struct plate_ap_job {
    const plate_level *lv;
    const float *x;
    float *y;
    uint32_t parts;
    double dot[BM_SME_MAX_THREADS];
    int want_dot;
} plate_ap_job;

static void plate_apply_row(const plate_level *lv, const float *x, float *y,
                            uint32_t iy, double *dot_acc, int want_dot)
{
    uint32_t nx = lv->nx, ny = lv->ny;
    size_t nn = (size_t)nx * ny;
    const float *xw = x, *xtx = x + nn, *xty = x + 2u * nn;
    float *yw = y, *ytx = y + nn, *yty = y + 2u * nn;
    double d_local = 0.0;

    int interior_y = (iy > 0u && iy < ny - 1u);
    if (interior_y) {
        const float *W = lv->w_int;
        size_t r0 = (size_t)(iy - 1u) * nx;
        size_t r1 = (size_t)iy * nx;
        size_t r2 = (size_t)(iy + 1u) * nx;
        uint32_t ix = 1u;
        // 4-wide NEON interior stencil
        for (; ix + 4u <= nx - 1u; ix += 4u) {
            float32x4_t ow = vdupq_n_f32(0.0f);
            float32x4_t otx = vdupq_n_f32(0.0f);
            float32x4_t oty = vdupq_n_f32(0.0f);
            const size_t rows[3] = {r0, r1, r2};
            for (int dj = 0; dj < 3; dj++) {
                size_t rb = rows[dj];
                for (int di = 0; di < 3; di++) {
                    size_t idx = rb + (size_t)(ix + (uint32_t)di - 1u);
                    float32x4_t vw = vld1q_f32(xw + idx);
                    float32x4_t vtx = vld1q_f32(xtx + idx);
                    float32x4_t vty = vld1q_f32(xty + idx);
                    const float *w = W + ((size_t)(dj * 3 + di)) * 9u;
                    ow = vfmaq_n_f32(ow, vw, w[0]);
                    ow = vfmaq_n_f32(ow, vtx, w[1]);
                    ow = vfmaq_n_f32(ow, vty, w[2]);
                    otx = vfmaq_n_f32(otx, vw, w[3]);
                    otx = vfmaq_n_f32(otx, vtx, w[4]);
                    otx = vfmaq_n_f32(otx, vty, w[5]);
                    oty = vfmaq_n_f32(oty, vw, w[6]);
                    oty = vfmaq_n_f32(oty, vtx, w[7]);
                    oty = vfmaq_n_f32(oty, vty, w[8]);
                }
            }
            size_t cidx = r1 + ix;
            vst1q_f32(yw + cidx, ow);
            vst1q_f32(ytx + cidx, otx);
            vst1q_f32(yty + cidx, oty);
            if (want_dot) {
                float32x4_t dp = vmulq_f32(vld1q_f32(xw + cidx), ow);
                dp = vfmaq_f32(dp, vld1q_f32(xtx + cidx), otx);
                dp = vfmaq_f32(dp, vld1q_f32(xty + cidx), oty);
                d_local += (double)vgetq_lane_f32(dp, 0) +
                           (double)vgetq_lane_f32(dp, 1) +
                           (double)vgetq_lane_f32(dp, 2) +
                           (double)vgetq_lane_f32(dp, 3);
            }
        }
        for (; ix < nx - 1u; ix++) {
            float ow = 0.0f, otx = 0.0f, oty = 0.0f;
            const size_t rows[3] = {r0, r1, r2};
            for (int dj = 0; dj < 3; dj++) {
                size_t rb = rows[dj];
                for (int di = 0; di < 3; di++) {
                    size_t idx = rb + (size_t)(ix + (uint32_t)di - 1u);
                    float vw = xw[idx], vtx = xtx[idx], vty = xty[idx];
                    const float *w = W + ((size_t)(dj * 3 + di)) * 9u;
                    ow += w[0] * vw + w[1] * vtx + w[2] * vty;
                    otx += w[3] * vw + w[4] * vtx + w[5] * vty;
                    oty += w[6] * vw + w[7] * vtx + w[8] * vty;
                }
            }
            size_t cidx = r1 + ix;
            yw[cidx] = ow; ytx[cidx] = otx; yty[cidx] = oty;
            if (want_dot) {
                d_local += (double)xw[cidx] * (double)ow +
                           (double)xtx[cidx] * (double)otx +
                           (double)xty[cidx] * (double)oty;
            }
        }
    }

    // Boundary nodes on row iy (full row if iy == 0 || iy == ny - 1, else endpoints)
    const int c_node[4] = {2, 3, 1, 0};
    const int ex_off[4] = {-1, 0, -1, 0};
    const int ey_off[4] = {-1, -1, 0, 0};
    const int nx_loc[4] = {0, 1, 1, 0};
    const int ny_loc[4] = {0, 0, 1, 1};
    uint32_t step_x = interior_y ? (nx - 1u) : 1u;
    for (uint32_t ix = 0u; ix < nx; ix += step_x) {
        size_t cidx = (size_t)iy * nx + ix;
        int fix[3] = {plate_dof_fixed(ix, iy, nx, ny, lv->bc_edges, 0),
                      plate_dof_fixed(ix, iy, nx, ny, lv->bc_edges, 1),
                      plate_dof_fixed(ix, iy, nx, ny, lv->bc_edges, 2)};
        float o[3] = {0.0f, 0.0f, 0.0f};
        int has_q[4] = {(ix > 0u && iy > 0u), (ix + 1u < nx && iy > 0u),
                        (ix > 0u && iy + 1u < ny),
                        (ix + 1u < nx && iy + 1u < ny)};
        for (int q = 0; q < 4; q++) {
            if (!has_q[q]) continue;
            int cn = c_node[q];
            for (int b = 0; b < 4; b++) {
                uint32_t nix = (uint32_t)((int)ix + ex_off[q] + nx_loc[b]);
                uint32_t niy = (uint32_t)((int)iy + ey_off[q] + ny_loc[b]);
                size_t nidx = (size_t)niy * nx + nix;
                float vx[3] = {xw[nidx], xtx[nidx], xty[nidx]};
                for (int r = 0; r < 3; r++) {
                    if (fix[r]) continue;
                    const float *kr = lv->ke + (size_t)(3 * cn + r) * 12u +
                                      (size_t)(3 * b);
                    o[r] += kr[0] * vx[0] + kr[1] * vx[1] + kr[2] * vx[2];
                }
            }
        }
        yw[cidx] = fix[0] ? 0.0f : o[0];
        ytx[cidx] = fix[1] ? 0.0f : o[1];
        yty[cidx] = fix[2] ? 0.0f : o[2];
        if (want_dot) {
            d_local += (double)xw[cidx] * (double)yw[cidx] +
                       (double)xtx[cidx] * (double)ytx[cidx] +
                       (double)xty[cidx] * (double)yty[cidx];
        }
        if (step_x == 0u) break;
    }
    if (want_dot) *dot_acc += d_local;
}

static void plate_ap_worker(void *vctx, uint32_t tid)
{
    plate_ap_job *j = (plate_ap_job *)vctx;
    uint32_t y0 = (uint32_t)(((uint64_t)j->lv->ny * tid) / j->parts);
    uint32_t y1 = (uint32_t)(((uint64_t)j->lv->ny * (tid + 1u)) / j->parts);
    double d = 0.0;
    for (uint32_t iy = y0; iy < y1; iy++) {
        plate_apply_row(j->lv, j->x, j->y, iy, &d, j->want_dot);
    }
    j->dot[tid] = d;
}

static double plate_apply_K(const plate_level *lv, const float *x, float *y,
                            uint32_t parts, int want_dot)
{
    plate_ap_job job;
    memset(&job, 0, sizeof job);
    job.lv = lv; job.x = x; job.y = y; job.parts = parts;
    job.want_dot = want_dot;
    if (parts == 1u) plate_ap_worker(&job, 0u);
    else bm_sme_pool_run(plate_ap_worker, &job, parts);
    double s = 0.0;
    if (want_dot) {
        for (uint32_t t = 0u; t < parts; t++) s += job.dot[t];
    }
    return s;
}

static void plate_apply_minv(const plate_level *lv, const float *r, float *z)
{
    uint32_t nx = lv->nx, ny = lv->ny;
    size_t nn = (size_t)nx * ny;
    const float *rw = r, *rtx = r + nn, *rty = r + 2u * nn;
    float *zw = z, *ztx = z + nn, *zty = z + 2u * nn;
    for (uint32_t iy = 0u; iy < ny; iy++) {
        for (uint32_t ix = 0u; ix < nx; ix++) {
            size_t idx = (size_t)iy * nx + ix;
            const float *m = lv->minv + (size_t)plate_bcode(ix, iy, nx, ny) * 9u;
            float a = rw[idx], b = rtx[idx], c = rty[idx];
            zw[idx] = m[0] * a + m[1] * b + m[2] * c;
            ztx[idx] = m[3] * a + m[4] * b + m[5] * c;
            zty[idx] = m[6] * a + m[7] * b + m[8] * c;
        }
    }
}

// Geometric Multigrid V-cycle preconditioner (damped 3x3 block-Jacobi smoother,
// full-weighting restriction, bilinear prolongation).
static void plate_mg_vcycle(const plate_level *lvs, int lvl, int n_lvs,
                            float **u_a, float **f_a, float **tmp_a,
                            uint32_t parts)
{
    const plate_level *lv = &lvs[lvl];
    uint32_t nx = lv->nx, ny = lv->ny;
    size_t nn = (size_t)nx * ny, nd = 3u * nn;
    float *u = u_a[lvl], *f = f_a[lvl], *tmp = tmp_a[lvl];
    memset(u, 0, nd * sizeof(float));

    const float omega = 0.55f;
    if (lvl == n_lvs - 1) {
        // Coarsest grid: 16 damped 3x3 block-Jacobi sweeps (or small exact CG)
        for (int s = 0; s < 24; s++) {
            plate_apply_K(lv, u, tmp, 1u, 0);
            for (uint32_t iy = 0u; iy < ny; iy++) {
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t idx = (size_t)iy * nx + ix;
                    const float *m =
                        lv->minv + (size_t)plate_bcode(ix, iy, nx, ny) * 9u;
                    float r0 = f[idx] - tmp[idx];
                    float r1 = f[nn + idx] - tmp[nn + idx];
                    float r2 = f[2u * nn + idx] - tmp[2u * nn + idx];
                    u[idx] += omega * (m[0] * r0 + m[1] * r1 + m[2] * r2);
                    u[nn + idx] += omega * (m[3] * r0 + m[4] * r1 + m[5] * r2);
                    u[2u * nn + idx] +=
                        omega * (m[6] * r0 + m[7] * r1 + m[8] * r2);
                }
            }
        }
        return;
    }

    uint32_t lp = (nn >= 4096u) ? parts : 1u;
    // Pre-smooth (2 damped 3x3 block-Jacobi sweeps)
    for (int s = 0; s < 2; s++) {
        plate_apply_K(lv, u, tmp, lp, 0);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                size_t idx = (size_t)iy * nx + ix;
                const float *m =
                    lv->minv + (size_t)plate_bcode(ix, iy, nx, ny) * 9u;
                float r0 = f[idx] - tmp[idx];
                float r1 = f[nn + idx] - tmp[nn + idx];
                float r2 = f[2u * nn + idx] - tmp[2u * nn + idx];
                u[idx] += omega * (m[0] * r0 + m[1] * r1 + m[2] * r2);
                u[nn + idx] += omega * (m[3] * r0 + m[4] * r1 + m[5] * r2);
                u[2u * nn + idx] += omega * (m[6] * r0 + m[7] * r1 + m[8] * r2);
            }
        }
    }

    // Residual tmp = f - K u
    plate_apply_K(lv, u, tmp, lp, 0);
    for (size_t i = 0u; i < nd; i++) tmp[i] = f[i] - tmp[i];

    // Adjoint bilinear restriction (exact P^T so V-cycle is strictly symmetric!)
    const plate_level *clv = &lvs[lvl + 1];
    uint32_t cnx = clv->nx, cny = clv->ny;
    size_t cnn = (size_t)cnx * cny;
    float *fc = f_a[lvl + 1];
    memset(fc, 0, 3u * cnn * sizeof(float));
    for (int ch = 0; ch < 3; ch++) {
        const float *rf = tmp + (size_t)ch * nn;
        float *rc = fc + (size_t)ch * cnn;
        for (uint32_t cy = 0u; cy < cny; cy++) {
            uint32_t fy = 2u * cy;
            for (uint32_t cx = 0u; cx < cnx; cx++) {
                if (plate_dof_fixed(cx, cy, cnx, cny, clv->bc_edges, ch)) {
                    rc[(size_t)cy * cnx + cx] = 0.0f;
                    continue;
                }
                uint32_t fx = 2u * cx;
                float acc = rf[(size_t)fy * nx + fx];
                if (fx > 0u) acc += 0.5f * rf[(size_t)fy * nx + (fx - 1u)];
                if (fx + 1u < nx) acc += 0.5f * rf[(size_t)fy * nx + (fx + 1u)];
                if (fy > 0u) {
                    acc += 0.5f * rf[(size_t)(fy - 1u) * nx + fx];
                    if (fx > 0u)
                        acc += 0.25f * rf[(size_t)(fy - 1u) * nx + (fx - 1u)];
                    if (fx + 1u < nx)
                        acc += 0.25f * rf[(size_t)(fy - 1u) * nx + (fx + 1u)];
                }
                if (fy + 1u < ny) {
                    acc += 0.5f * rf[(size_t)(fy + 1u) * nx + fx];
                    if (fx > 0u)
                        acc += 0.25f * rf[(size_t)(fy + 1u) * nx + (fx - 1u)];
                    if (fx + 1u < nx)
                        acc += 0.25f * rf[(size_t)(fy + 1u) * nx + (fx + 1u)];
                }
                rc[(size_t)cy * cnx + cx] = acc;
            }
        }
    }

    plate_mg_vcycle(lvs, lvl + 1, n_lvs, u_a, f_a, tmp_a, parts);

    // Bilinear prolongation u += P u_c (exact transpose of restriction)
    const float *uc = u_a[lvl + 1];
    for (int ch = 0; ch < 3; ch++) {
        float *uf = u + (size_t)ch * nn;
        const float *ucc = uc + (size_t)ch * cnn;
        for (uint32_t iy = 0u; iy < ny; iy++) {
            uint32_t cy = iy >> 1;
            int odd_y = (iy & 1u) != 0u;
            for (uint32_t ix = 0u; ix < nx; ix++) {
                if (plate_dof_fixed(ix, iy, nx, ny, lv->bc_edges, ch)) continue;
                uint32_t cx = ix >> 1;
                int odd_x = (ix & 1u) != 0u;
                float val = 0.0f;
                if (!odd_x && !odd_y) {
                    val = ucc[(size_t)cy * cnx + cx];
                } else if (odd_x && !odd_y) {
                    val = 0.5f * (ucc[(size_t)cy * cnx + cx] +
                                  ucc[(size_t)cy * cnx + (cx + 1u)]);
                } else if (!odd_x && odd_y) {
                    val = 0.5f * (ucc[(size_t)cy * cnx + cx] +
                                  ucc[(size_t)(cy + 1u) * cnx + cx]);
                } else {
                    val = 0.25f * (ucc[(size_t)cy * cnx + cx] +
                                   ucc[(size_t)cy * cnx + (cx + 1u)] +
                                   ucc[(size_t)(cy + 1u) * cnx + cx] +
                                   ucc[(size_t)(cy + 1u) * cnx + (cx + 1u)]);
                }
                uf[(size_t)iy * nx + ix] += val;
            }
        }
    }

    // Post-smooth (2 damped 3x3 block-Jacobi sweeps)
    for (int s = 0; s < 2; s++) {
        plate_apply_K(lv, u, tmp, lp, 0);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                size_t idx = (size_t)iy * nx + ix;
                const float *m =
                    lv->minv + (size_t)plate_bcode(ix, iy, nx, ny) * 9u;
                float r0 = f[idx] - tmp[idx];
                float r1 = f[nn + idx] - tmp[nn + idx];
                float r2 = f[2u * nn + idx] - tmp[2u * nn + idx];
                u[idx] += omega * (m[0] * r0 + m[1] * r1 + m[2] * r2);
                u[nn + idx] += omega * (m[3] * r0 + m[4] * r1 + m[5] * r2);
                u[2u * nn + idx] += omega * (m[6] * r0 + m[7] * r1 + m[8] * r2);
            }
        }
    }
}

bm_status bm_cpu_mech_plate_f32(
    const float *pressure_in, float *disp_out, float *moments_out,
    float *shears_out, const bm_mech_plate_params *params, bm_mech_info *info)
{
    bm_status st = bm_mech_plate_params_check(params);
    if (st != BM_OK) return st;
    if (!pressure_in || !disp_out) return BM_ERR_ARG;

    uint32_t nx = params->nx, ny = params->ny;
    size_t nn = (size_t)nx * ny, nd = 3u * nn;
    const mech_ptr_range outs[] = {
        {disp_out, nd * 4u},
        {moments_out, moments_out ? nd * 4u : 0u},
        {shears_out, shears_out ? 2u * nn * 4u : 0u},
    };
    const mech_ptr_range ins[] = {{pressure_in, nn * 4u}};
    if (check_ptr_overlaps(outs, 3u, ins, 1u)) return BM_ERR_ARG;

    if (neon_check_finite_arr(pressure_in, nn) != 0u) return BM_ERR_NONFINITE;

    double kappa =
        params->shear_kappa == 0.0f ? (5.0 / 6.0) : (double)params->shear_kappa;
    double hx = (double)params->lx / (double)(nx - 1u);
    double hy = (double)params->ly / (double)(ny - 1u);
    double E = (double)params->young_e, nu = (double)params->poisson_nu;
    double h = (double)params->thickness;

    int use_mg = (params->flags & BM_MECH_PLATE_FLAG_MG) != 0u;
    int fixed_it = (params->flags & BM_MECH_PLATE_FLAG_FIXED_ITERS) != 0u;
    double tol = params->tol == 0.0f ? 1e-6 : (double)params->tol;

    plate_level lvs[12];
    int n_lvs = 1;
    lvs[0].nx = nx; lvs[0].ny = ny;
    lvs[0].hx = (float)hx; lvs[0].hy = (float)hy;
    memcpy(lvs[0].bc_edges, params->bc_edges, sizeof lvs[0].bc_edges);
    bm_mech_build_plate_mitc4(hx, hy, E, nu, h, kappa, params->bc_edges,
                              lvs[0].ke, lvs[0].w_int, lvs[0].minv);
    if (use_mg) {
        while (n_lvs < 12) {
            uint32_t ex = lvs[n_lvs - 1].nx - 1u;
            uint32_t ey = lvs[n_lvs - 1].ny - 1u;
            if ((ex & 1u) != 0u || (ey & 1u) != 0u || ex < 4u || ey < 4u) break;
            uint32_t cnx = ex / 2u + 1u, cny = ey / 2u + 1u;
            lvs[n_lvs].nx = cnx; lvs[n_lvs].ny = cny;
            double chx = (double)params->lx / (double)(cnx - 1u);
            double chy = (double)params->ly / (double)(cny - 1u);
            lvs[n_lvs].hx = (float)chx; lvs[n_lvs].hy = (float)chy;
            memcpy(lvs[n_lvs].bc_edges, params->bc_edges,
                   sizeof lvs[n_lvs].bc_edges);
            bm_mech_build_plate_mitc4(chx, chy, E, nu, h, kappa,
                                      params->bc_edges, lvs[n_lvs].ke,
                                      lvs[n_lvs].w_int, lvs[n_lvs].minv);
            n_lvs++;
        }
        if (n_lvs == 1) use_mg = 0;
    }

    float *r = (float *)malloc(nd * sizeof(float));
    float *z = (float *)malloc(nd * sizeof(float));
    float *p = (float *)malloc(nd * sizeof(float));
    float *ap = (float *)malloc(nd * sizeof(float));
    float *mg_u[12] = {0}, *mg_f[12] = {0}, *mg_t[12] = {0};
    int oom = (!r || !z || !p || !ap);
    if (!oom && use_mg) {
        mg_u[0] = z; mg_f[0] = r; mg_t[0] = ap;
        for (int l = 1; l < n_lvs; l++) {
            size_t lnd = 3u * (size_t)lvs[l].nx * lvs[l].ny;
            mg_u[l] = (float *)malloc(lnd * sizeof(float));
            mg_f[l] = (float *)malloc(lnd * sizeof(float));
            mg_t[l] = (float *)malloc(lnd * sizeof(float));
            if (!mg_u[l] || !mg_f[l] || !mg_t[l]) { oom = 1; break; }
        }
    }
    if (oom) {
        free(r); free(z); free(p); free(ap);
        for (int l = 1; l < n_lvs; l++) {
            free(mg_u[l]); free(mg_f[l]); free(mg_t[l]);
        }
        return BM_ERR_MEMORY;
    }

    memset(disp_out, 0, nd * sizeof(float));
    memset(r, 0, nd * sizeof(float));
    double area = hx * hy;
    double rhs_norm2 = 0.0;
    for (uint32_t iy = 0u; iy < ny; iy++) {
        double wy = (iy == 0u || iy == ny - 1u) ? 0.5 : 1.0;
        for (uint32_t ix = 0u; ix < nx; ix++) {
            if (plate_dof_fixed(ix, iy, nx, ny, params->bc_edges, 0)) continue;
            double wx = (ix == 0u || ix == nx - 1u) ? 0.5 : 1.0;
            double fv = (double)pressure_in[(size_t)iy * nx + ix] * area * wx * wy;
            float fvf = (float)fv;
            if (!isfinite(fvf)) {
                free(r); free(z); free(p); free(ap);
                for (int l = 1; l < n_lvs; l++) {
                    free(mg_u[l]); free(mg_f[l]); free(mg_t[l]);
                }
                return BM_ERR_RANGE;
            }
            r[(size_t)iy * nx + ix] = fvf;
            rhs_norm2 += (double)fvf * (double)fvf;
        }
    }

    uint32_t parts = resolve_threads(params->threads, ny, 8u);
    uint32_t it_used = 0u;
    double final_rel = 0.0;

    if (rhs_norm2 > 0.0) {
        if (use_mg) plate_mg_vcycle(lvs, 0, n_lvs, mg_u, mg_f, mg_t, parts);
        else plate_apply_minv(&lvs[0], r, z);
        memcpy(p, z, nd * sizeof(float));
        double rz = 0.0;
        for (size_t i = 0u; i < nd; i++) rz += (double)r[i] * (double)z[i];
        double tol2 = tol * tol * rhs_norm2;

        for (uint32_t it = 0u; it < params->max_iters; it++) {
            it_used = it + 1u;
            double pAp = plate_apply_K(&lvs[0], p, ap, parts, 1);
            if (!(pAp > 0.0) || !isfinite(pAp) || !isfinite(rz)) break;
            double alpha_d = rz / pAp;
            float alpha = (float)alpha_d;
            if (!isfinite(alpha)) {
                free(r); free(z); free(p); free(ap);
                for (int l = 1; l < n_lvs; l++) {
                    free(mg_u[l]); free(mg_f[l]); free(mg_t[l]);
                }
                return BM_ERR_RANGE;
            }
            double rr = 0.0;
            size_t i = 0u;
            float32x4_t va = vdupq_n_f32(alpha);
            for (; i + 4u <= nd; i += 4u) {
                float32x4_t vu = vld1q_f32(disp_out + i);
                float32x4_t vp = vld1q_f32(p + i);
                float32x4_t vr = vld1q_f32(r + i);
                float32x4_t vap = vld1q_f32(ap + i);
                vu = vfmaq_f32(vu, va, vp);
                vr = vfmsq_f32(vr, va, vap);
                vst1q_f32(disp_out + i, vu);
                vst1q_f32(r + i, vr);
                float32x4_t r2 = vmulq_f32(vr, vr);
                rr += (double)vgetq_lane_f32(r2, 0) +
                      (double)vgetq_lane_f32(r2, 1) +
                      (double)vgetq_lane_f32(r2, 2) +
                      (double)vgetq_lane_f32(r2, 3);
            }
            for (; i < nd; i++) {
                disp_out[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
                rr += (double)r[i] * (double)r[i];
            }
            final_rel = sqrt(rr / rhs_norm2);
            if (!fixed_it && rr <= tol2) break;
            if (it + 1u == params->max_iters) break;

            if (use_mg) plate_mg_vcycle(lvs, 0, n_lvs, mg_u, mg_f, mg_t, parts);
            else plate_apply_minv(&lvs[0], r, z);

            double rz_new = 0.0;
            for (size_t k = 0u; k < nd; k++) {
                rz_new += (double)r[k] * (double)z[k];
            }
            if (!(rz_new > 0.0) || !isfinite(rz_new)) break;
            float beta = (float)(rz_new / rz);
            rz = rz_new;
            size_t k = 0u;
            float32x4_t vb = vdupq_n_f32(beta);
            for (; k + 4u <= nd; k += 4u) {
                float32x4_t vz = vld1q_f32(z + k);
                float32x4_t vp = vld1q_f32(p + k);
                vst1q_f32(p + k, vfmaq_f32(vz, vb, vp));
            }
            for (; k < nd; k++) p[k] = z[k] + beta * p[k];
        }
    }

    free(r); free(z); free(p); free(ap);
    for (int l = 1; l < n_lvs; l++) {
        free(mg_u[l]); free(mg_f[l]); free(mg_t[l]);
    }

    if (neon_check_finite_arr(disp_out, nd) != 0u) return BM_ERR_RANGE;

    // Optional nodal bending moment (Mxx, Myy, Mxy) & shear (Qx, Qy) recovery
    if (moments_out != NULL || shears_out != NULL) {
        double D = E * h * h * h / (12.0 * (1.0 - nu * nu));
        double G = E / (2.0 * (1.0 + nu));
        double S = kappa * G * h;
        const float *w = disp_out, *tx = disp_out + nn, *ty = disp_out + 2u * nn;
        for (uint32_t iy = 0u; iy < ny; iy++) {
            uint32_t ym = iy > 0u ? iy - 1u : 0u;
            uint32_t yp = iy + 1u < ny ? iy + 1u : ny - 1u;
            double dy = (double)(yp - ym) * hy;
            for (uint32_t ix = 0u; ix < nx; ix++) {
                uint32_t xm = ix > 0u ? ix - 1u : 0u;
                uint32_t xp = ix + 1u < nx ? ix + 1u : nx - 1u;
                double dx = (double)(xp - xm) * hx;
                size_t idx = (size_t)iy * nx + ix;
                size_t i_xm = (size_t)iy * nx + xm, i_xp = (size_t)iy * nx + xp;
                size_t i_ym = (size_t)ym * nx + ix, i_yp = (size_t)yp * nx + ix;
                if (moments_out != NULL) {
                    double kxx = ((double)tx[i_xp] - (double)tx[i_xm]) / dx;
                    double kyy = ((double)ty[i_yp] - (double)ty[i_ym]) / dy;
                    double kxy = ((double)tx[i_yp] - (double)tx[i_ym]) / dy +
                                 ((double)ty[i_xp] - (double)ty[i_xm]) / dx;
                    float mxx = (float)(D * (kxx + nu * kyy));
                    float myy = (float)(D * (kyy + nu * kxx));
                    float mxy = (float)(D * 0.5 * (1.0 - nu) * kxy);
                    if (!isfinite(mxx) || !isfinite(myy) || !isfinite(mxy)) {
                        return BM_ERR_RANGE;
                    }
                    moments_out[idx] = mxx;
                    moments_out[nn + idx] = myy;
                    moments_out[2u * nn + idx] = mxy;
                }
                if (shears_out != NULL) {
                    double dwdx = ((double)w[i_xp] - (double)w[i_xm]) / dx;
                    double dwdy = ((double)w[i_yp] - (double)w[i_ym]) / dy;
                    float qx = (float)(S * (dwdx - (double)tx[idx]));
                    float qy = (float)(S * (dwdy - (double)ty[idx]));
                    if (!isfinite(qx) || !isfinite(qy)) return BM_ERR_RANGE;
                    shears_out[idx] = qx;
                    shears_out[nn + idx] = qy;
                }
            }
        }
    }

    if (info != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (size_t i = 0u; i < nn; i++) {
            double v = (double)disp_out[i];
            tot += v;
            ssq_add_d(&sc, &ss, v);
            if (fabs(v) > pk) pk = fabs(v);
        }
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nn;
        info->iters_used = it_used;
        info->total_value = tot;
        info->aux_value = final_rel;
        info->output_rms = sc * sqrt(ss / (double)nn);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Batched Nonlinear Seismic Dynamics (HHT-alpha + Bouc-Wen)
// ---------------------------------------------------------------------------

static inline double bw_pow_nm1(double az, double n)
{
    if (n == 1.0) return 1.0;
    if (n == 2.0) return az;
    if (n == 3.0) return az * az;
    return az > 0.0 ? pow(az, n - 1.0) : 0.0;
}

static inline void bw_implicit_step(double z_prev, double dd, double A,
                                    double beta, double gamma, double n,
                                    double z_max, double *z_out,
                                    double *dz_dd_out)
{
    if (fabs(dd) < 1e-30) {
        double az = fabs(z_prev);
        double zn = az > 0.0 ? az * bw_pow_nm1(az, n) : 0.0;
        double phi = A - gamma * zn;
        if (phi < 0.0) phi = 0.0;
        *z_out = z_prev;
        *dz_dd_out = phi;
        return;
    }
    double z = z_prev;
    double ad = fabs(dd);
    double sgn_d = dd > 0.0 ? 1.0 : -1.0;
    double lo = -z_max, hi = z_max;
    double tol = 1e-11 * (z_max > 1.0 ? z_max : 1.0);

    for (int it = 0; it < 16; it++) {
        double az = fabs(z);
        double sgn_z = z >= 0.0 ? 1.0 : -1.0;
        double znm1 = bw_pow_nm1(az, n);
        double zn = az * znm1;
        double s_dz = sgn_d * sgn_z;
        double phi = A - (beta * s_dz + gamma) * zn;
        double g = z - z_prev - dd * phi;
        if (g < 0.0 && z > lo) lo = z;
        if (g > 0.0 && z < hi) hi = z;
        if (fabs(g) <= tol) break;
        double dg = 1.0 + n * znm1 * (beta * ad + gamma * dd * sgn_z);
        double znxt;
        if (dg > 1e-9) {
            znxt = z - g / dg;
            if (znxt <= lo || znxt >= hi || !isfinite(znxt)) {
                znxt = 0.5 * (lo + hi);
            }
        } else {
            znxt = 0.5 * (lo + hi);
        }
        z = znxt;
    }
    if (z > z_max) z = z_max;
    if (z < -z_max) z = -z_max;

    double az = fabs(z);
    double sgn_z = z >= 0.0 ? 1.0 : -1.0;
    double znm1 = bw_pow_nm1(az, n);
    double zn = az * znm1;
    double phi = A - (beta * sgn_d * sgn_z + gamma) * zn;
    double dg = 1.0 + n * znm1 * (beta * ad + gamma * dd * sgn_z);
    double dz_dd = dg > 1e-9 ? (phi / dg) : 0.0;
    if (dz_dd < 0.0) dz_dd = 0.0;
    *z_out = z;
    *dz_dd_out = dz_dd;
}

static uint32_t seismic_solve_one(
    const float *props, const float *ag, const float *init_st,
    const bm_mech_seismic_params *params, float *sum_out, float *fdisp_out,
    float *fvel_out, float *pdrift_out, float *energy_out, uint32_t *it_max_out,
    double *tot_out, double *sc_out, double *ss_out, double *pk_out)
{
    uint32_t Ns = params->n_stories, Nt = params->n_steps;
    double dt = (double)params->dt;
    double a0 = (double)params->rayleigh_m, a1 = (double)params->rayleigh_k;
    double hht = (double)params->hht_alpha;
    double op_a = 1.0 + hht;
    double gam_n = 0.5 * (1.0 - 2.0 * hht);
    double bet_n = 0.25 * (1.0 - hht) * (1.0 - hht);
    double c0 = 1.0 / (bet_n * dt * dt);
    double c1 = gam_n / (bet_n * dt);
    uint32_t max_nw = params->max_newton == 0u ? 8u : params->max_newton;
    double nw_tol =
        params->newton_tol == 0.0f ? 1e-6 : (double)params->newton_tol;
    int fixed_nw = (params->flags & BM_MECH_SEISMIC_FLAG_FIXED_NEWTON) != 0u;

    double m[BM_MECH_SEISMIC_MAX_STORIES], k[BM_MECH_SEISMIC_MAX_STORIES];
    double abw[BM_MECH_SEISMIC_MAX_STORIES], Abw[BM_MECH_SEISMIC_MAX_STORIES];
    double bbw[BM_MECH_SEISMIC_MAX_STORIES], gbw[BM_MECH_SEISMIC_MAX_STORIES];
    double nbw[BM_MECH_SEISMIC_MAX_STORIES], uy[BM_MECH_SEISMIC_MAX_STORIES];
    double zmax[BM_MECH_SEISMIC_MAX_STORIES];

    for (uint32_t s = 0u; s < Ns; s++) {
        const float *p = props + (size_t)s * 8u;
        if (!valid_pos_f32(p[0]) || !valid_pos_f32(p[1]) || !(p[2] > 0.0f) ||
            p[2] > 1.0f || !valid_pos_f32(p[3]) || p[6] < 1.0f ||
            p[6] > 10.0f || !valid_pos_f32(p[7])) {
            return MECH_ST_RANGE;
        }
        double bg = (double)p[4] + (double)p[5];
        if (!(bg > 0.0) || !isfinite(bg) || !valid_pos_f32((float)bg)) {
            return MECH_ST_RANGE;
        }
        double zm = pow((double)p[3] / bg, 1.0 / (double)p[6]);
        if (!valid_pos_f32((float)zm)) return MECH_ST_RANGE;
        m[s] = (double)p[0]; k[s] = (double)p[1]; abw[s] = (double)p[2];
        Abw[s] = (double)p[3]; bbw[s] = (double)p[4]; gbw[s] = (double)p[5];
        nbw[s] = (double)p[6]; uy[s] = (double)p[7]; zmax[s] = zm;
    }

    double u[BM_MECH_SEISMIC_MAX_STORIES], v[BM_MECH_SEISMIC_MAX_STORIES];
    double a[BM_MECH_SEISMIC_MAX_STORIES], z[BM_MECH_SEISMIC_MAX_STORIES];
    double f_s[BM_MECH_SEISMIC_MAX_STORIES], R_prev[BM_MECH_SEISMIC_MAX_STORIES];
    double Cv_prev[BM_MECH_SEISMIC_MAX_STORIES], F_prev[BM_MECH_SEISMIC_MAX_STORIES];
    double pk_d[BM_MECH_SEISMIC_MAX_STORIES];

    for (uint32_t s = 0u; s < Ns; s++) {
        u[s] = init_st ? (double)init_st[s * 2u] : 0.0;
        v[s] = init_st ? (double)init_st[s * 2u + 1u] : 0.0;
        pk_d[s] = 0.0;
    }
    double ag0 = (double)ag[0];
    for (uint32_t s = 0u; s < Ns; s++) {
        double d0 = s == 0u ? u[0] : (u[s] - u[s - 1u]);
        double z0 = d0;
        if (abw[s] < 1.0) {
            if (z0 > zmax[s]) z0 = zmax[s];
            if (z0 < -zmax[s]) z0 = -zmax[s];
        }
        z[s] = z0;
        f_s[s] = abw[s] * k[s] * d0 + (1.0 - abw[s]) * k[s] * z0;
        if (fabs(d0) > pk_d[s]) pk_d[s] = fabs(d0);
    }
    for (uint32_t s = 0u; s < Ns; s++) {
        R_prev[s] = f_s[s] - (s + 1u < Ns ? f_s[s + 1u] : 0.0);
        double dv_s = s == 0u ? v[0] : (v[s] - v[s - 1u]);
        double dv_n = s + 1u < Ns ? (v[s + 1u] - v[s]) : 0.0;
        Cv_prev[s] = a0 * m[s] * v[s] +
                     a1 * (k[s] * dv_s - (s + 1u < Ns ? k[s + 1u] * dv_n : 0.0));
        F_prev[s] = -m[s] * ag0;
        a[s] = (F_prev[s] - Cv_prev[s] - R_prev[s]) / m[s];
    }

    double E_in = 0.0, E_d = 0.0, E_h = 0.0;
    double peak_base_shear = fabs(f_s[0]);
    uint32_t max_it = 0u;

    double u_pred[BM_MECH_SEISMIC_MAX_STORIES], v_pred[BM_MECH_SEISMIC_MAX_STORIES];
    double u_cur[BM_MECH_SEISMIC_MAX_STORIES], v_cur[BM_MECH_SEISMIC_MAX_STORIES];
    double z_cur[BM_MECH_SEISMIC_MAX_STORIES], f_cur[BM_MECH_SEISMIC_MAX_STORIES];
    double kt_cur[BM_MECH_SEISMIC_MAX_STORIES], R_cur[BM_MECH_SEISMIC_MAX_STORIES];
    double Cv_cur[BM_MECH_SEISMIC_MAX_STORIES], F_cur[BM_MECH_SEISMIC_MAX_STORIES];
    double diag[BM_MECH_SEISMIC_MAX_STORIES], off[BM_MECH_SEISMIC_MAX_STORIES];
    double res[BM_MECH_SEISMIC_MAX_STORIES], du[BM_MECH_SEISMIC_MAX_STORIES];

    for (uint32_t step = 0u; step < Nt; step++) {
        // ag[0] is at t=0; step k advances t_k -> t_{k+1} using ag[min(k+1, Nt-1)]
        // or if step == 0 and Nt >= 1, advance using ag[step] for t_1..t_Nt.
        // Convention: ag[step] drives step `step` (t = (step+1)*dt), with
        // F_prev initialized from ag[0] at step 0 (so continuous pulse starting
        // at ag[0] = 0 works cleanly for both Nt = 1 and long records!).
        double ag_next = (double)ag[step];
        for (uint32_t s = 0u; s < Ns; s++) {
            u_pred[s] = u[s] + dt * v[s] + (0.5 - bet_n) * dt * dt * a[s];
            v_pred[s] = v[s] + (1.0 - gam_n) * dt * a[s];
            u_cur[s] = u_pred[s];
            F_cur[s] = -m[s] * ag_next;
        }

        for (uint32_t nw = 0u; nw < max_nw; nw++) {
            if (nw + 1u > max_it) max_it = nw + 1u;
            for (uint32_t s = 0u; s < Ns; s++) {
                v_cur[s] = v_pred[s] + c1 * (u_cur[s] - u_pred[s]);
            }
            for (uint32_t s = 0u; s < Ns; s++) {
                double d_prev = s == 0u ? u[0] : (u[s] - u[s - 1u]);
                double d_new = s == 0u ? u_cur[0] : (u_cur[s] - u_cur[s - 1u]);
                double dd = d_new - d_prev;
                if (abw[s] >= 1.0) {
                    z_cur[s] = d_new;
                    f_cur[s] = k[s] * d_new;
                    kt_cur[s] = k[s];
                } else {
                    double zn, dzdd;
                    bw_implicit_step(z[s], dd, Abw[s], bbw[s], gbw[s], nbw[s],
                                     zmax[s], &zn, &dzdd);
                    z_cur[s] = zn;
                    f_cur[s] =
                        abw[s] * k[s] * d_new + (1.0 - abw[s]) * k[s] * zn;
                    kt_cur[s] =
                        abw[s] * k[s] + (1.0 - abw[s]) * k[s] * dzdd;
                }
            }
            double res_inf = 0.0, scale_inf = 1.0;
            for (uint32_t s = 0u; s < Ns; s++) {
                R_cur[s] = f_cur[s] - (s + 1u < Ns ? f_cur[s + 1u] : 0.0);
                double dv_s = s == 0u ? v_cur[0] : (v_cur[s] - v_cur[s - 1u]);
                double dv_n = s + 1u < Ns ? (v_cur[s + 1u] - v_cur[s]) : 0.0;
                Cv_cur[s] =
                    a0 * m[s] * v_cur[s] +
                    a1 * (k[s] * dv_s - (s + 1u < Ns ? k[s + 1u] * dv_n : 0.0));
                double a_cur = c0 * (u_cur[s] - u_pred[s]);
                double rhs_s = op_a * F_cur[s] - hht * F_prev[s];
                double lhs_s = m[s] * a_cur + op_a * (Cv_cur[s] + R_cur[s]) -
                               hht * (Cv_prev[s] + R_prev[s]);
                res[s] = rhs_s - lhs_s;
                if (fabs(res[s]) > res_inf) res_inf = fabs(res[s]);
                double sc_s = fabs(rhs_s) + fabs(m[s] * a_cur) + fabs(R_cur[s]);
                if (sc_s > scale_inf) scale_inf = sc_s;

                double ks_eff =
                    op_a * (c1 * a1 * k[s] + kt_cur[s]);
                double kn_eff =
                    (s + 1u < Ns)
                        ? op_a * (c1 * a1 * k[s + 1u] + kt_cur[s + 1u])
                        : 0.0;
                diag[s] = m[s] * (c0 + op_a * c1 * a0) + ks_eff + kn_eff;
                if (s + 1u < Ns) off[s] = -kn_eff;
            }
            if (!fixed_nw && res_inf <= nw_tol * scale_inf) break;

            // Symmetric tridiagonal Thomas solve
            for (uint32_t s = 1u; s < Ns; s++) {
                double dprev = diag[s - 1u];
                if (!(dprev > 0.0) || !isfinite(dprev)) return MECH_ST_RANGE;
                double w = off[s - 1u] / dprev;
                diag[s] -= w * off[s - 1u];
                res[s] -= w * res[s - 1u];
            }
            if (!(diag[Ns - 1u] > 0.0) || !isfinite(diag[Ns - 1u])) {
                return MECH_ST_RANGE;
            }
            du[Ns - 1u] = res[Ns - 1u] / diag[Ns - 1u];
            for (uint32_t s = Ns - 1u; s-- > 0u;) {
                du[s] = (res[s] - off[s] * du[s + 1u]) / diag[s];
            }
            double du_inf = 0.0, u_inf = 1e-12;
            for (uint32_t s = 0u; s < Ns; s++) {
                u_cur[s] += du[s];
                if (!isfinite(u_cur[s])) return MECH_ST_RANGE;
                if (fabs(du[s]) > du_inf) du_inf = fabs(du[s]);
                if (fabs(u_cur[s]) > u_inf) u_inf = fabs(u_cur[s]);
            }
            if ((!fixed_nw && du_inf <= nw_tol * u_inf && nw > 0u) ||
                nw + 1u == max_nw) {
                // Re-evaluate final consistent z_cur, f_cur, Cv_cur, R_cur
                for (uint32_t s = 0u; s < Ns; s++) {
                    v_cur[s] = v_pred[s] + c1 * (u_cur[s] - u_pred[s]);
                }
                for (uint32_t s = 0u; s < Ns; s++) {
                    double d_prev = s == 0u ? u[0] : (u[s] - u[s - 1u]);
                    double d_new = s == 0u ? u_cur[0] : (u_cur[s] - u_cur[s - 1u]);
                    if (abw[s] >= 1.0) {
                        z_cur[s] = d_new;
                        f_cur[s] = k[s] * d_new;
                    } else {
                        double zn, dzdd;
                        bw_implicit_step(z[s], d_new - d_prev, Abw[s], bbw[s],
                                         gbw[s], nbw[s], zmax[s], &zn, &dzdd);
                        z_cur[s] = zn;
                        f_cur[s] = abw[s] * k[s] * d_new +
                                   (1.0 - abw[s]) * k[s] * zn;
                    }
                }
                for (uint32_t s = 0u; s < Ns; s++) {
                    R_cur[s] = f_cur[s] - (s + 1u < Ns ? f_cur[s + 1u] : 0.0);
                    double dv_s = s == 0u ? v_cur[0] : (v_cur[s] - v_cur[s - 1u]);
                    double dv_n = s + 1u < Ns ? (v_cur[s + 1u] - v_cur[s]) : 0.0;
                    Cv_cur[s] = a0 * m[s] * v_cur[s] +
                                a1 * (k[s] * dv_s -
                                      (s + 1u < Ns ? k[s + 1u] * dv_n : 0.0));
                }
                break;
            }
        }

        // Exact trapezoidal energy accounting & peak tracking
        for (uint32_t s = 0u; s < Ns; s++) {
            double du_s = u_cur[s] - u[s];
            E_in += du_s * 0.5 * (F_prev[s] + F_cur[s]);
            E_d += du_s * 0.5 * (Cv_prev[s] + Cv_cur[s]);
            double d_prev = s == 0u ? u[0] : (u[s] - u[s - 1u]);
            double d_new = s == 0u ? u_cur[0] : (u_cur[s] - u_cur[s - 1u]);
            double dd = d_new - d_prev;
            double dz = z_cur[s] - z[s];
            if (abw[s] < 1.0) {
                E_h += (1.0 - abw[s]) * k[s] * 0.5 * (z[s] + z_cur[s]) *
                       (dd - dz);
            }
            if (fabs(d_new) > pk_d[s]) pk_d[s] = fabs(d_new);
        }
        if (fabs(f_cur[0]) > peak_base_shear) peak_base_shear = fabs(f_cur[0]);

        for (uint32_t s = 0u; s < Ns; s++) {
            a[s] = c0 * (u_cur[s] - u_pred[s]);
            v[s] = v_cur[s];
            u[s] = u_cur[s];
            z[s] = z_cur[s];
            R_prev[s] = R_cur[s];
            Cv_prev[s] = Cv_cur[s];
            F_prev[s] = F_cur[s];
        }
    }

    double E_k = 0.0, E_e = 0.0, pk_drift = 0.0, pk_duct = 0.0;
    for (uint32_t s = 0u; s < Ns; s++) {
        E_k += 0.5 * m[s] * v[s] * v[s];
        double ds = s == 0u ? u[0] : (u[s] - u[s - 1u]);
        E_e += 0.5 * abw[s] * k[s] * ds * ds +
               0.5 * (1.0 - abw[s]) * k[s] * z[s] * z[s];
        if (pk_d[s] > pk_drift) pk_drift = pk_d[s];
        double duct = pk_d[s] / uy[s];
        if (duct > pk_duct) pk_duct = duct;
        if (fdisp_out) {
            float uf = (float)u[s];
            if (!isfinite(uf)) return MECH_ST_RANGE;
            fdisp_out[s] = uf;
        }
        if (fvel_out) {
            float vf = (float)v[s];
            if (!isfinite(vf)) return MECH_ST_RANGE;
            fvel_out[s] = vf;
        }
        if (pdrift_out) {
            float df = (float)pk_d[s];
            if (!isfinite(df)) return MECH_ST_RANGE;
            pdrift_out[s] = df;
        }
    }
    float s0 = (float)pk_drift, s1 = (float)peak_base_shear;
    float s2 = (float)pk_duct, s3 = (float)E_h;
    if (!isfinite(s0) || !isfinite(s1) || !isfinite(s2) || !isfinite(s3)) {
        return MECH_ST_RANGE;
    }
    sum_out[0] = s0; sum_out[1] = s1; sum_out[2] = s2; sum_out[3] = s3;
    if (energy_out) {
        float e0 = (float)E_in, e1 = (float)E_k, e2 = (float)E_e;
        float e3 = (float)E_d, e4 = (float)E_h;
        if (!isfinite(e0) || !isfinite(e1) || !isfinite(e2) || !isfinite(e3) ||
            !isfinite(e4)) {
            return MECH_ST_RANGE;
        }
        energy_out[0] = e0; energy_out[1] = e1; energy_out[2] = e2;
        energy_out[3] = e3; energy_out[4] = e4;
    }
    if (it_max_out && max_it > *it_max_out) *it_max_out = max_it;
    if (tot_out) *tot_out += (double)s0 + (double)s1 + (double)s2 + (double)s3;
    if (sc_out) {
        ssq_add_d(sc_out, ss_out, (double)s0);
        ssq_add_d(sc_out, ss_out, (double)s1);
        ssq_add_d(sc_out, ss_out, (double)s2);
        ssq_add_d(sc_out, ss_out, (double)s3);
    }
    if (pk_out) {
        double pkv = fmax(fmax(fabs((double)s0), fabs((double)s1)),
                          fmax(fabs((double)s2), fabs((double)s3)));
        if (pkv > *pk_out) *pk_out = pkv;
    }
    return 0u;
}

typedef struct seismic_job {
    const float *props, *ag, *init_st;
    float *sum_out, *fdisp_out, *fvel_out, *pdrift_out, *energy_out;
    const bm_mech_seismic_params *params;
    uint32_t b0, b1, parts;
    int shared_ag, want_info;
    _Atomic uint32_t status;
    uint32_t it_max[BM_SME_MAX_THREADS];
    double tot[BM_SME_MAX_THREADS], sc[BM_SME_MAX_THREADS],
        ss[BM_SME_MAX_THREADS], pk[BM_SME_MAX_THREADS];
} seismic_job;

static void seismic_worker(void *vctx, uint32_t tid)
{
    seismic_job *j = (seismic_job *)vctx;
    uint32_t span = j->b1 - j->b0;
    uint32_t s0 = j->b0 + (uint32_t)(((uint64_t)span * tid) / j->parts);
    uint32_t s1 = j->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->parts);
    uint32_t Ns = j->params->n_stories, Nt = j->params->n_steps;
    uint32_t it_m = 0u;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = s0; b < s1; b++) {
        const float *pr_b = j->props + (size_t)b * Ns * 8u;
        const float *ag_b = j->shared_ag ? j->ag : j->ag + (size_t)b * Nt;
        const float *in_b =
            j->init_st ? j->init_st + (size_t)b * Ns * 2u : NULL;
        uint32_t vst = neon_check_finite_arr(pr_b, (size_t)Ns * 8u);
        if (!j->shared_ag) vst |= neon_check_finite_arr(ag_b, Nt);
        if (in_b) vst |= neon_check_finite_arr(in_b, (size_t)Ns * 2u);
        if ((vst & MECH_ST_NONFINITE) != 0u) {
            st_or_atomic(&j->status, MECH_ST_NONFINITE);
            continue;
        }
        if ((atomic_load_explicit(&j->status, memory_order_relaxed) &
             (MECH_ST_NONFINITE | MECH_ST_RANGE)) != 0u) {
            continue;
        }
        uint32_t rst = seismic_solve_one(
            pr_b, ag_b, in_b, j->params, j->sum_out + (size_t)b * 4u,
            j->fdisp_out ? j->fdisp_out + (size_t)b * Ns : NULL,
            j->fvel_out ? j->fvel_out + (size_t)b * Ns : NULL,
            j->pdrift_out ? j->pdrift_out + (size_t)b * Ns : NULL,
            j->energy_out ? j->energy_out + (size_t)b * 5u : NULL, &it_m,
            j->want_info ? &tot : NULL, j->want_info ? &sc : NULL,
            j->want_info ? &ss : NULL, j->want_info ? &pk : NULL);
        if (rst != 0u) st_or_atomic(&j->status, rst);
    }
    j->it_max[tid] = it_m;
    j->tot[tid] = tot; j->sc[tid] = sc; j->ss[tid] = ss; j->pk[tid] = pk;
}

MECH_HIDDEN bm_status bm_mech_cpu_seismic_range(
    const float *story_props_in, const float *ag_in, const float *init_state_in,
    float *summary_out, float *final_disp_out, float *final_vel_out,
    float *peak_story_drift_out, float *energy_out,
    const bm_mech_seismic_params *params, uint32_t b0, uint32_t b1,
    uint32_t *iters_out, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    int shared_ag = (params->flags & BM_MECH_SEISMIC_FLAG_SHARED_AG) != 0u;
    if (shared_ag && neon_check_finite_arr(ag_in, params->n_steps) != 0u) {
        return BM_ERR_NONFINITE;
    }
    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, span, 1u);
    seismic_job job;
    memset(&job, 0, sizeof job);
    job.props = story_props_in; job.ag = ag_in; job.init_st = init_state_in;
    job.sum_out = summary_out; job.fdisp_out = final_disp_out;
    job.fvel_out = final_vel_out; job.pdrift_out = peak_story_drift_out;
    job.energy_out = energy_out; job.params = params;
    job.b0 = b0; job.b1 = b1; job.parts = parts; job.shared_ag = shared_ag;
    job.want_info = (tot_out != NULL || sc_out != NULL);
    atomic_init(&job.status, 0u);

    if (parts == 1u) seismic_worker(&job, 0u);
    else bm_sme_pool_run(seismic_worker, &job, parts);

    uint32_t f = atomic_load_explicit(&job.status, memory_order_relaxed);
    if (f != 0u) return flags_to_status(f);

    if (iters_out || job.want_info) {
        uint32_t it_m = 0u;
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            if (job.it_max[t] > it_m) it_m = job.it_max[t];
            tot += job.tot[t];
            ssq_merge_d(&sc, &ss, job.sc[t], job.ss[t]);
            if (job.pk[t] > pk) pk = job.pk[t];
        }
        if (iters_out) *iters_out = it_m;
        if (tot_out) *tot_out = tot;
        if (sc_out) *sc_out = sc;
        if (ss_out) *ss_out = ss;
        if (pk_out) *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_mech_seismic_f32(
    const float *story_props_in, const float *ag_in, const float *init_state_in,
    float *summary_out, float *final_disp_out, float *final_vel_out,
    float *peak_story_drift_out, float *energy_out,
    const bm_mech_seismic_params *params, bm_mech_info *info)
{
    bm_status st = bm_mech_seismic_params_check(params);
    if (st != BM_OK) return st;
    if (!story_props_in || !ag_in || !summary_out) return BM_ERR_ARG;

    uint32_t B = params->batch, Ns = params->n_stories, Nt = params->n_steps;
    int sh = (params->flags & BM_MECH_SEISMIC_FLAG_SHARED_AG) != 0u;
    const mech_ptr_range outs[] = {
        {summary_out, (size_t)B * 16u},
        {final_disp_out, final_disp_out ? (size_t)B * Ns * 4u : 0u},
        {final_vel_out, final_vel_out ? (size_t)B * Ns * 4u : 0u},
        {peak_story_drift_out, peak_story_drift_out ? (size_t)B * Ns * 4u : 0u},
        {energy_out, energy_out ? (size_t)B * 20u : 0u},
    };
    const mech_ptr_range ins[] = {
        {story_props_in, (size_t)B * Ns * 32u},
        {ag_in, (sh ? (size_t)Nt : (size_t)B * Nt) * 4u},
        {init_state_in, init_state_in ? (size_t)B * Ns * 8u : 0u},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

    uint32_t it_u = 0u;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_mech_cpu_seismic_range(
        story_props_in, ag_in, init_state_in, summary_out, final_disp_out,
        final_vel_out, peak_story_drift_out, energy_out, params, 0u, B,
        info ? &it_u : NULL, info ? &tot : NULL, info ? &sc : NULL,
        info ? &ss : NULL, info ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->iters_used = it_u;
        info->total_value = tot;
        info->output_rms = sc * sqrt(ss / ((double)B * 4.0));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched Structural Linear & Geometric Buckling Eigenanalysis
// ---------------------------------------------------------------------------

static uint32_t check_sym_and_load(const float *src, uint32_t N, double *dst)
{
    uint32_t fst = neon_check_finite_arr(src, (size_t)N * N);
    if (fst != 0u) return fst;
    for (uint32_t i = 0u; i < N; i++) {
        dst[(size_t)i * N + i] = (double)src[(size_t)i * N + i];
        for (uint32_t j = i + 1u; j < N; j++) {
            double a = (double)src[(size_t)i * N + j];
            double b = (double)src[(size_t)j * N + i];
            double mx = fmax(fabs(a), fabs(b));
            if (fabs(0.5 * a - 0.5 * b) > 1e-3 * fmax(mx, 1e-30)) {
                return MECH_ST_RANGE;
            }
            double s = 0.5 * a + 0.5 * b;
            dst[(size_t)i * N + j] = s;
            dst[(size_t)j * N + i] = s;
        }
    }
    return 0u;
}

static uint32_t buckling_solve_one(
    const float *ke_f, const float *kg_f, uint32_t N, uint32_t Nm,
    bm_mech_buckling_mode mode, float *lam_out, float *modes_out,
    float *resid_out, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    double Ke[BM_MECH_BUCKLING_MAX_DOFS * BM_MECH_BUCKLING_MAX_DOFS];
    double Kg[BM_MECH_BUCKLING_MAX_DOFS * BM_MECH_BUCKLING_MAX_DOFS];
    double L[BM_MECH_BUCKLING_MAX_DOFS * BM_MECH_BUCKLING_MAX_DOFS];
    double A[BM_MECH_BUCKLING_MAX_DOFS * BM_MECH_BUCKLING_MAX_DOFS];
    double Q[BM_MECH_BUCKLING_MAX_DOFS * BM_MECH_BUCKLING_MAX_DOFS];
    double d[BM_MECH_BUCKLING_MAX_DOFS], e[BM_MECH_BUCKLING_MAX_DOFS];

    uint32_t st0 = check_sym_and_load(ke_f, N, Ke);
    uint32_t st1 = check_sym_and_load(kg_f, N, Kg);
    if (((st0 | st1) & MECH_ST_NONFINITE) != 0u) return MECH_ST_NONFINITE;
    if ((st0 | st1) != 0u) return MECH_ST_RANGE;

    // Select SPD matrix to Cholesky-factor: Ke in GEOMETRIC mode, Kg(=M) in MODAL
    const double *S_mat = (mode == BM_MECH_BUCKLING_GEOMETRIC) ? Ke : Kg;
    const double *R_mat = (mode == BM_MECH_BUCKLING_GEOMETRIC) ? Kg : Ke;

    // Scale S_mat and R_mat by max diagonal / Frobenius norm to avoid overflow
    double s_scale = 0.0, r_scale = 0.0;
    for (uint32_t i = 0u; i < N * N; i++) {
        if (fabs(S_mat[i]) > s_scale) s_scale = fabs(S_mat[i]);
        if (fabs(R_mat[i]) > r_scale) r_scale = fabs(R_mat[i]);
    }
    if (!(s_scale > 0.0) || !isfinite(s_scale)) return MECH_ST_RANGE;
    if (r_scale == 0.0) r_scale = 1.0;

    for (uint32_t i = 0u; i < N * N; i++) L[i] = S_mat[i] / s_scale;

    // Cholesky L L^T = S_mat / s_scale (stored in lower triangle of L)
    for (uint32_t k = 0u; k < N; k++) {
        double piv = L[(size_t)k * N + k];
        for (uint32_t j = 0u; j < k; j++) {
            double v = L[(size_t)k * N + j];
            piv -= v * v;
        }
        if (!(piv > 1e-13) || !isfinite(piv)) return MECH_ST_RANGE;
        double lkk = sqrt(piv);
        L[(size_t)k * N + k] = lkk;
        for (uint32_t i = k + 1u; i < N; i++) {
            double s = L[(size_t)i * N + k];
            for (uint32_t j = 0u; j < k; j++) {
                s -= L[(size_t)i * N + j] * L[(size_t)k * N + j];
            }
            L[(size_t)i * N + k] = s / lkk;
        }
    }

    // Two-sided reduction: W = L^{-1} (R_mat / r_scale), then A = W L^{-T}
    for (uint32_t c = 0u; c < N; c++) {
        for (uint32_t r = 0u; r < N; r++) {
            double s = R_mat[(size_t)r * N + c] / r_scale;
            for (uint32_t j = 0u; j < r; j++) {
                s -= L[(size_t)r * N + j] * Q[(size_t)j * N + c];
            }
            Q[(size_t)r * N + c] = s / L[(size_t)r * N + r];
        }
    }
    for (uint32_t r = 0u; r < N; r++) {
        for (uint32_t c = 0u; c < N; c++) {
            double s = Q[(size_t)r * N + c];
            for (uint32_t j = 0u; j < c; j++) {
                s -= A[(size_t)r * N + j] * L[(size_t)c * N + j];
            }
            A[(size_t)r * N + c] = s / L[(size_t)c * N + c];
        }
    }
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = i + 1u; j < N; j++) {
            double s = 0.5 * (A[(size_t)i * N + j] + A[(size_t)j * N + i]);
            A[(size_t)i * N + j] = s;
            A[(size_t)j * N + i] = s;
        }
    }

    // Householder tridiagonalization (tred2) -> Q orthogonal, d diag, e subdiag
    memcpy(Q, A, (size_t)N * N * sizeof(double));
    for (uint32_t i = N - 1u; i >= 1u; i--) {
        double h = 0.0, scale = 0.0;
        if (i > 1u) {
            for (uint32_t k = 0u; k < i; k++) {
                scale += fabs(Q[(size_t)i * N + k]);
            }
            if (scale == 0.0) {
                e[i] = Q[(size_t)i * N + (i - 1u)];
            } else {
                for (uint32_t k = 0u; k < i; k++) {
                    Q[(size_t)i * N + k] /= scale;
                    h += Q[(size_t)i * N + k] * Q[(size_t)i * N + k];
                }
                double f = Q[(size_t)i * N + (i - 1u)];
                double g = f >= 0.0 ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                Q[(size_t)i * N + (i - 1u)] = f - g;
                f = 0.0;
                for (uint32_t j = 0u; j < i; j++) {
                    Q[(size_t)j * N + i] = Q[(size_t)i * N + j] / h;
                    g = 0.0;
                    for (uint32_t k = 0u; k <= j; k++) {
                        g += Q[(size_t)j * N + k] * Q[(size_t)i * N + k];
                    }
                    for (uint32_t k = j + 1u; k < i; k++) {
                        g += Q[(size_t)k * N + j] * Q[(size_t)i * N + k];
                    }
                    e[j] = g / h;
                    f += e[j] * Q[(size_t)i * N + j];
                }
                double hh = f / (h + h);
                for (uint32_t j = 0u; j < i; j++) {
                    f = Q[(size_t)i * N + j];
                    e[j] = g = e[j] - hh * f;
                    for (uint32_t k = 0u; k <= j; k++) {
                        Q[(size_t)j * N + k] -=
                            f * e[k] + g * Q[(size_t)i * N + k];
                    }
                }
            }
        } else {
            e[i] = Q[(size_t)i * N + (i - 1u)];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        if (d[i] != 0.0) {
            for (uint32_t j = 0u; j < i; j++) {
                double g = 0.0;
                for (uint32_t k = 0u; k < i; k++) {
                    g += Q[(size_t)i * N + k] * Q[(size_t)k * N + j];
                }
                for (uint32_t k = 0u; k < i; k++) {
                    Q[(size_t)k * N + j] -= g * Q[(size_t)k * N + i];
                }
            }
        }
        d[i] = Q[(size_t)i * N + i];
        Q[(size_t)i * N + i] = 1.0;
        for (uint32_t j = 0u; j < i; j++) {
            Q[(size_t)i * N + j] = 0.0;
            Q[(size_t)j * N + i] = 0.0;
        }
    }

    // Implicit Wilkinson-shift symmetric tridiagonal QR (tql2)
    for (uint32_t i = 1u; i < N; i++) e[i - 1u] = e[i];
    e[N - 1u] = 0.0;
    for (uint32_t l = 0u; l < N; l++) {
        uint32_t iter = 0u;
        for (;;) {
            uint32_t m = l;
            for (; m + 1u < N; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1u]);
                if (fabs(e[m]) <= 1e-15 * dd) break;
            }
            if (m == l) break;
            if (++iter > 60u) return MECH_ST_RANGE;
            double g = (d[l + 1u] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            double s = 1.0, c = 1.0, p = 0.0;
            for (uint32_t i = m; i-- > l;) {
                double f = s * e[i];
                double b = c * e[i];
                r = hypot(f, g);
                e[i + 1u] = r;
                if (r == 0.0) {
                    d[i + 1u] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1u] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1u] = g + p;
                g = c * r - b;
                for (uint32_t k = 0u; k < N; k++) {
                    double q0 = Q[(size_t)k * N + i];
                    double q1 = Q[(size_t)k * N + (i + 1u)];
                    Q[(size_t)k * N + (i + 1u)] = s * q0 + c * q1;
                    Q[(size_t)k * N + i] = c * q0 - s * q1;
                }
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }

    // Map eigenvalues back to physical scale & build sort order
    double phys_lam[BM_MECH_BUCKLING_MAX_DOFS];
    double mu_phys[BM_MECH_BUCKLING_MAX_DOFS];
    uint32_t order[BM_MECH_BUCKLING_MAX_DOFS];
    double max_abs_d = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        if (fabs(d[i]) > max_abs_d) max_abs_d = fabs(d[i]);
        order[i] = i;
    }
    for (uint32_t i = 0u; i < N; i++) {
        if (mode == BM_MECH_BUCKLING_GEOMETRIC) {
            double mu = d[i] * (r_scale / s_scale);
            mu_phys[i] = mu;
            if (fabs(d[i]) > 1e-12 * fmax(max_abs_d, 1e-30)) {
                phys_lam[i] = 1.0 / mu;
            } else {
                phys_lam[i] = 0.0;
            }
        } else {
            phys_lam[i] = d[i] * (r_scale / s_scale);
            mu_phys[i] = 1.0;
        }
    }

    // Sort: GEOMETRIC -> positive lambda ascending first, then non-positive;
    //       MODAL     -> ascending lambda (omega^2)
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < N; j++) {
            uint32_t oi = order[best], oj = order[j];
            int swap = 0;
            if (mode == BM_MECH_BUCKLING_GEOMETRIC) {
                int pi = phys_lam[oi] > 0.0, pj = phys_lam[oj] > 0.0;
                if (pj && !pi) swap = 1;
                else if (pi && pj && phys_lam[oj] < phys_lam[oi]) swap = 1;
                else if (!pi && !pj && phys_lam[oj] < phys_lam[oi]) swap = 1;
            } else {
                if (phys_lam[oj] < phys_lam[oi]) swap = 1;
            }
            if (swap) best = j;
        }
        uint32_t tmp = order[i];
        order[i] = order[best];
        order[best] = tmp;
    }

    double ke_fn = 0.0, kg_fn = 0.0;
    if (resid_out != NULL) {
        for (uint32_t i = 0u; i < N * N; i++) {
            ke_fn += Ke[i] * Ke[i];
            kg_fn += Kg[i] * Kg[i];
        }
        ke_fn = sqrt(ke_fn);
        kg_fn = sqrt(kg_fn);
    }

    double inv_sqrt_s = 1.0 / sqrt(s_scale);
    for (uint32_t m = 0u; m < Nm; m++) {
        uint32_t idx = order[m];
        float lf = (float)phys_lam[idx];
        if (!isfinite(lf)) return MECH_ST_RANGE;
        lam_out[m] = lf;
        if (tot_out) *tot_out += (double)lf;
        if (sc_out) ssq_add_d(sc_out, ss_out, (double)lf);
        if (pk_out && fabs((double)lf) > *pk_out) *pk_out = fabs((double)lf);

        if (modes_out != NULL || resid_out != NULL) {
            // Back-solve L^T phi = Q[:, idx] / sqrt(s_scale)
            double phi[BM_MECH_BUCKLING_MAX_DOFS];
            for (uint32_t i = N; i-- > 0u;) {
                double s = Q[(size_t)i * N + idx] * inv_sqrt_s;
                for (uint32_t k = i + 1u; k < N; k++) {
                    s -= L[(size_t)k * N + i] * phi[k];
                }
                phi[i] = s / L[(size_t)i * N + i];
            }
            // Normalize so phi^T Kg phi = 1 (when mu_phys > 0 in GEOMETRIC, or always in MODAL)
            if (mode == BM_MECH_BUCKLING_GEOMETRIC && fabs(mu_phys[idx]) > 0.0) {
                double nf = 1.0 / sqrt(fabs(mu_phys[idx]));
                for (uint32_t i = 0u; i < N; i++) phi[i] *= nf;
            }
            // Canonicalize sign: largest-magnitude component positive
            uint32_t imax = 0u;
            for (uint32_t i = 1u; i < N; i++) {
                if (fabs(phi[i]) > fabs(phi[imax])) imax = i;
            }
            if (phi[imax] < 0.0) {
                for (uint32_t i = 0u; i < N; i++) phi[i] = -phi[i];
            }
            if (modes_out != NULL) {
                for (uint32_t i = 0u; i < N; i++) {
                    float pf = (float)phi[i];
                    if (!isfinite(pf)) return MECH_ST_RANGE;
                    modes_out[(size_t)m * N + i] = pf;
                }
            }
            if (resid_out != NULL) {
                double r2 = 0.0, p2 = 0.0;
                for (uint32_t i = 0u; i < N; i++) {
                    double a_i = 0.0, b_i = 0.0;
                    for (uint32_t j = 0u; j < N; j++) {
                        a_i += Ke[(size_t)i * N + j] * phi[j];
                        b_i += Kg[(size_t)i * N + j] * phi[j];
                    }
                    double ri = a_i - phys_lam[idx] * b_i;
                    r2 += ri * ri;
                    p2 += phi[i] * phi[i];
                }
                double den =
                    (ke_fn + fabs(phys_lam[idx]) * kg_fn) * sqrt(fmax(p2, 1e-30));
                float rf = (float)(den > 0.0 ? sqrt(r2) / den : 0.0);
                if (!isfinite(rf)) return MECH_ST_RANGE;
                resid_out[m] = rf;
            }
        }
    }
    return 0u;
}

typedef struct buckling_job {
    const float *ke, *kg;
    float *lam, *modes, *resid;
    uint32_t b0, b1, N, Nm, parts;
    bm_mech_buckling_mode mode;
    int want_info;
    _Atomic uint32_t status;
    double tot[BM_SME_MAX_THREADS], sc[BM_SME_MAX_THREADS],
        ss[BM_SME_MAX_THREADS], pk[BM_SME_MAX_THREADS];
} buckling_job;

static void buckling_worker(void *vctx, uint32_t tid)
{
    buckling_job *j = (buckling_job *)vctx;
    uint32_t span = j->b1 - j->b0;
    uint32_t s0 = j->b0 + (uint32_t)(((uint64_t)span * tid) / j->parts);
    uint32_t s1 = j->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->parts);
    uint32_t N = j->N, Nm = j->Nm;
    size_t n2 = (size_t)N * N;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;

    for (uint32_t b = s0; b < s1; b++) {
        const float *ke_b = j->ke + (size_t)b * n2;
        const float *kg_b = j->kg + (size_t)b * n2;
        uint32_t fst = neon_check_finite_arr(ke_b, n2) |
                       neon_check_finite_arr(kg_b, n2);
        if ((fst & MECH_ST_NONFINITE) != 0u) {
            st_or_atomic(&j->status, MECH_ST_NONFINITE);
            continue;
        }
        if ((atomic_load_explicit(&j->status, memory_order_relaxed) &
             (MECH_ST_NONFINITE | MECH_ST_RANGE)) != 0u) {
            continue;
        }
        uint32_t rst = buckling_solve_one(
            ke_b, kg_b, N, Nm, j->mode, j->lam + (size_t)b * Nm,
            j->modes ? j->modes + (size_t)b * Nm * N : NULL,
            j->resid ? j->resid + (size_t)b * Nm : NULL,
            j->want_info ? &tot : NULL, j->want_info ? &sc : NULL,
            j->want_info ? &ss : NULL, j->want_info ? &pk : NULL);
        if (rst != 0u) st_or_atomic(&j->status, rst);
    }
    j->tot[tid] = tot; j->sc[tid] = sc; j->ss[tid] = ss; j->pk[tid] = pk;
}

MECH_HIDDEN bm_status bm_mech_cpu_buckling_range(
    const float *ke_in, const float *kg_in, float *lambda_out, float *modes_out,
    float *resid_out, const bm_mech_buckling_params *params, uint32_t b0,
    uint32_t b1, double *tot_out, double *sc_out, double *ss_out,
    double *pk_out)
{
    uint32_t span = b1 - b0, N = params->n_dofs;
    uint32_t Nm = params->n_modes == 0u ? N : params->n_modes;
    uint32_t parts = resolve_threads(params->threads, span, 1u);
    buckling_job job;
    memset(&job, 0, sizeof job);
    job.ke = ke_in; job.kg = kg_in; job.lam = lambda_out;
    job.modes = modes_out; job.resid = resid_out;
    job.b0 = b0; job.b1 = b1; job.N = N; job.Nm = Nm; job.parts = parts;
    job.mode = params->mode; job.want_info = (tot_out != NULL || sc_out != NULL);
    atomic_init(&job.status, 0u);

    if (parts == 1u) buckling_worker(&job, 0u);
    else bm_sme_pool_run(buckling_worker, &job, parts);

    uint32_t f = atomic_load_explicit(&job.status, memory_order_relaxed);
    if (f != 0u) return flags_to_status(f);
    if (job.want_info) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += job.tot[t];
            ssq_merge_d(&sc, &ss, job.sc[t], job.ss[t]);
            if (job.pk[t] > pk) pk = job.pk[t];
        }
        if (tot_out) *tot_out = tot;
        if (sc_out) *sc_out = sc;
        if (ss_out) *ss_out = ss;
        if (pk_out) *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_mech_buckling_f32(
    const float *ke_in, const float *kg_in, float *lambda_out, float *modes_out,
    float *resid_out, const bm_mech_buckling_params *params,
    bm_mech_info *info)
{
    bm_status st = bm_mech_buckling_params_check(params);
    if (st != BM_OK) return st;
    if (!ke_in || !kg_in || !lambda_out) return BM_ERR_ARG;
    uint32_t B = params->batch, N = params->n_dofs;
    uint32_t Nm = params->n_modes == 0u ? N : params->n_modes;
    size_t bn2 = (size_t)B * N * N;
    const mech_ptr_range outs[] = {
        {lambda_out, (size_t)B * Nm * 4u},
        {modes_out, modes_out ? (size_t)B * Nm * N * 4u : 0u},
        {resid_out, resid_out ? (size_t)B * Nm * 4u : 0u},
    };
    const mech_ptr_range ins[] = {{ke_in, bn2 * 4u}, {kg_in, bn2 * 4u}};
    if (check_ptr_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_mech_cpu_buckling_range(
        ke_in, kg_in, lambda_out, modes_out, resid_out, params, 0u, B,
        info ? &tot : NULL, info ? &sc : NULL, info ? &ss : NULL,
        info ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->total_value = tot;
        info->output_rms = sc * sqrt(ss / ((double)B * (double)Nm));
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: 2D/3D SIMP Minimum-Compliance Topology Optimization Engine
// ---------------------------------------------------------------------------

typedef struct topopt_ctx {
    uint32_t nx, ny, nz, dim;
    size_t ne, nn, nd;
    const uint32_t *bcm;
    const float *k0; // 64 (2D) or 576 (3D)
    const float *e_mat; // E(rho_e) [ne]
    const float *x;
    float *y;
    float *diag;
    uint32_t parts;
    int want_dot;
    _Atomic uint32_t diag_bad;
    double dot[BM_SME_MAX_THREADS];
} topopt_ctx;

static void topopt_diag_worker(void *vctx, uint32_t tid)
{
    topopt_ctx *c = (topopt_ctx *)vctx;
    uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    uint32_t nnx = nx + 1u, nny = ny + 1u;
    size_t nn = c->nn;
    if (c->dim == 2u) {
        uint32_t y0 = (uint32_t)(((uint64_t)nny * tid) / c->parts);
        uint32_t y1 = (uint32_t)(((uint64_t)nny * (tid + 1u)) / c->parts);
        const int c_node[4] = {2, 3, 1, 0};
        const int ex_off[4] = {-1, 0, -1, 0};
        const int ey_off[4] = {-1, -1, 0, 0};
        float kd0[4], kd1[4];
        for (int q = 0; q < 4; q++) {
            int cn = c_node[q];
            kd0[q] = c->k0[(size_t)(2 * cn) * 8u + (size_t)(2 * cn)];
            kd1[q] = c->k0[(size_t)(2 * cn + 1) * 8u + (size_t)(2 * cn + 1)];
        }
        for (uint32_t iy = y0; iy < y1; iy++) {
            for (uint32_t ix = 0u; ix < nnx; ix++) {
                size_t nidx = (size_t)iy * nnx + ix;
                float d0 = 0.0f, d1 = 0.0f;
                for (int q = 0; q < 4; q++) {
                    int ex = (int)ix + ex_off[q];
                    int ey = (int)iy + ey_off[q];
                    if (ex < 0 || ex >= (int)nx || ey < 0 || ey >= (int)ny)
                        continue;
                    float ee = c->e_mat[(size_t)ey * nx + (size_t)ex];
                    d0 += ee * kd0[q];
                    d1 += ee * kd1[q];
                }
                if (c->bcm[nidx] == 0u) {
                    if (!valid_pos_f32(d0)) {
                        st_or_atomic(&c->diag_bad, MECH_ST_RANGE);
                        c->diag[nidx] = 0.0f;
                    } else {
                        c->diag[nidx] = 1.0f / d0;
                    }
                } else {
                    c->diag[nidx] = 0.0f;
                }
                if (c->bcm[nn + nidx] == 0u) {
                    if (!valid_pos_f32(d1)) {
                        st_or_atomic(&c->diag_bad, MECH_ST_RANGE);
                        c->diag[nn + nidx] = 0.0f;
                    } else {
                        c->diag[nn + nidx] = 1.0f / d1;
                    }
                } else {
                    c->diag[nn + nidx] = 0.0f;
                }
            }
        }
    } else {
        uint32_t nnz = nz + 1u;
        uint32_t z0 = (uint32_t)(((uint64_t)nnz * tid) / c->parts);
        uint32_t z1 = (uint32_t)(((uint64_t)nnz * (tid + 1u)) / c->parts);
        for (uint32_t iz = z0; iz < z1; iz++) {
            for (uint32_t iy = 0u; iy < nny; iy++) {
                for (uint32_t ix = 0u; ix < nnx; ix++) {
                    size_t nidx = ((size_t)iz * nny + iy) * nnx + ix;
                    float d[3] = {0.0f, 0.0f, 0.0f};
                    for (int dz = -1; dz <= 0; dz++) {
                        int ez = (int)iz + dz;
                        if (ez < 0 || ez >= (int)nz) continue;
                        for (int dy = -1; dy <= 0; dy++) {
                            int ey = (int)iy + dy;
                            if (ey < 0 || ey >= (int)ny) continue;
                            for (int dx = -1; dx <= 0; dx++) {
                                int ex = (int)ix + dx;
                                if (ex < 0 || ex >= (int)nx) continue;
                                int lx = (dx == -1) ? 1 : 0;
                                int ly = (dy == -1) ? 1 : 0;
                                int lz = (dz == -1) ? 1 : 0;
                                int cn = lz * 4 + ly * 2 + lx;
                                float ee =
                                    c->e_mat[((size_t)ez * ny + (size_t)ey) * nx +
                                             (size_t)ex];
                                for (int ch = 0; ch < 3; ch++) {
                                    int r = 3 * cn + ch;
                                    d[ch] += ee * c->k0[(size_t)r * 24u + (size_t)r];
                                }
                            }
                        }
                    }
                    for (int ch = 0; ch < 3; ch++) {
                        size_t didx = (size_t)ch * nn + nidx;
                        if (c->bcm[didx] == 0u) {
                            if (!valid_pos_f32(d[ch])) {
                                st_or_atomic(&c->diag_bad, MECH_ST_RANGE);
                                c->diag[didx] = 0.0f;
                            } else {
                                c->diag[didx] = 1.0f / d[ch];
                            }
                        } else {
                            c->diag[didx] = 0.0f;
                        }
                    }
                }
            }
        }
    }
}

static void topopt_ap_worker(void *vctx, uint32_t tid)
{
    topopt_ctx *c = (topopt_ctx *)vctx;
    uint32_t nx = c->nx, ny = c->ny, nz = c->nz;
    uint32_t nnx = nx + 1u, nny = ny + 1u;
    size_t nn = c->nn;
    double dot = 0.0;

    if (c->dim == 2u) {
        uint32_t y0 = (uint32_t)(((uint64_t)nny * tid) / c->parts);
        uint32_t y1 = (uint32_t)(((uint64_t)nny * (tid + 1u)) / c->parts);
        const float *xu = c->x, *xv = c->x + nn;
        float *yu = c->y, *yv = c->y + nn;
        const int c_node[4] = {2, 3, 1, 0};
        const int ex_off[4] = {-1, 0, -1, 0};
        const int ey_off[4] = {-1, -1, 0, 0};
        const int nx_loc[4] = {0, 1, 1, 0};
        const int ny_loc[4] = {0, 0, 1, 1};
        for (uint32_t iy = y0; iy < y1; iy++) {
            for (uint32_t ix = 0u; ix < nnx; ix++) {
                size_t nidx = (size_t)iy * nnx + ix;
                uint32_t f0 = c->bcm[nidx], f1 = c->bcm[nn + nidx];
                float ou = 0.0f, ov = 0.0f;
                if (f0 == 0u || f1 == 0u) {
                    for (int q = 0; q < 4; q++) {
                        int ex = (int)ix + ex_off[q];
                        int ey = (int)iy + ey_off[q];
                        if (ex < 0 || ex >= (int)nx || ey < 0 || ey >= (int)ny)
                            continue;
                        float ee = c->e_mat[(size_t)ey * nx + (size_t)ex];
                        int cn = c_node[q];
                        const float *kr0 = c->k0 + (size_t)(2 * cn) * 8u;
                        const float *kr1 = c->k0 + (size_t)(2 * cn + 1) * 8u;
                        float su = 0.0f, sv = 0.0f;
                        for (int b = 0; b < 4; b++) {
                            size_t nb = (size_t)(ey + ny_loc[b]) * nnx +
                                        (size_t)(ex + nx_loc[b]);
                            float bu = xu[nb], bv = xv[nb];
                            su += kr0[2 * b] * bu + kr0[2 * b + 1] * bv;
                            sv += kr1[2 * b] * bu + kr1[2 * b + 1] * bv;
                        }
                        ou += ee * su;
                        ov += ee * sv;
                    }
                }
                yu[nidx] = f0 == 0u ? ou : 0.0f;
                yv[nidx] = f1 == 0u ? ov : 0.0f;
                if (c->want_dot) {
                    dot += (double)xu[nidx] * (double)yu[nidx] +
                           (double)xv[nidx] * (double)yv[nidx];
                }
            }
        }
    } else {
        uint32_t nnz = nz + 1u;
        uint32_t z0 = (uint32_t)(((uint64_t)nnz * tid) / c->parts);
        uint32_t z1 = (uint32_t)(((uint64_t)nnz * (tid + 1u)) / c->parts);
        const float *x0 = c->x, *x1 = c->x + nn, *x2 = c->x + 2u * nn;
        float *y0 = c->y, *y1 = c->y + nn, *y2 = c->y + 2u * nn;
        for (uint32_t iz = z0; iz < z1; iz++) {
            for (uint32_t iy = 0u; iy < nny; iy++) {
                for (uint32_t ix = 0u; ix < nnx; ix++) {
                    size_t nidx = ((size_t)iz * nny + iy) * nnx + ix;
                    uint32_t f0 = c->bcm[nidx], f1 = c->bcm[nn + nidx],
                             f2 = c->bcm[2u * nn + nidx];
                    float o[3] = {0.0f, 0.0f, 0.0f};
                    if (f0 == 0u || f1 == 0u || f2 == 0u) {
                        for (int dz = -1; dz <= 0; dz++) {
                            int ez = (int)iz + dz;
                            if (ez < 0 || ez >= (int)nz) continue;
                            for (int dy = -1; dy <= 0; dy++) {
                                int ey = (int)iy + dy;
                                if (ey < 0 || ey >= (int)ny) continue;
                                for (int dx = -1; dx <= 0; dx++) {
                                    int ex = (int)ix + dx;
                                    if (ex < 0 || ex >= (int)nx) continue;
                                    int lx = (dx == -1) ? 1 : 0;
                                    int ly = (dy == -1) ? 1 : 0;
                                    int lz = (dz == -1) ? 1 : 0;
                                    int cn = lz * 4 + ly * 2 + lx;
                                    float ee =
                                        c->e_mat[((size_t)ez * ny + (size_t)ey) *
                                                     nx +
                                                 (size_t)ex];
                                    const float *kr0 =
                                        c->k0 + (size_t)(3 * cn) * 24u;
                                    const float *kr1 =
                                        c->k0 + (size_t)(3 * cn + 1) * 24u;
                                    const float *kr2 =
                                        c->k0 + (size_t)(3 * cn + 2) * 24u;
                                    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                                    for (int b = 0; b < 8; b++) {
                                        size_t nb =
                                            ((size_t)(ez + ((b >> 2) & 1)) * nny +
                                             (size_t)(ey + ((b >> 1) & 1))) *
                                                nnx +
                                            (size_t)(ex + (b & 1));
                                        float u0 = x0[nb], u1 = x1[nb],
                                              u2 = x2[nb];
                                        s0 += kr0[3 * b] * u0 +
                                              kr0[3 * b + 1] * u1 +
                                              kr0[3 * b + 2] * u2;
                                        s1 += kr1[3 * b] * u0 +
                                              kr1[3 * b + 1] * u1 +
                                              kr1[3 * b + 2] * u2;
                                        s2 += kr2[3 * b] * u0 +
                                              kr2[3 * b + 1] * u1 +
                                              kr2[3 * b + 2] * u2;
                                    }
                                    o[0] += ee * s0;
                                    o[1] += ee * s1;
                                    o[2] += ee * s2;
                                }
                            }
                        }
                    }
                    y0[nidx] = f0 == 0u ? o[0] : 0.0f;
                    y1[nidx] = f1 == 0u ? o[1] : 0.0f;
                    y2[nidx] = f2 == 0u ? o[2] : 0.0f;
                    if (c->want_dot) {
                        dot += (double)x0[nidx] * (double)y0[nidx] +
                               (double)x1[nidx] * (double)y1[nidx] +
                               (double)x2[nidx] * (double)y2[nidx];
                    }
                }
            }
        }
    }
    c->dot[tid] = dot;
}

static double topopt_apply_K(topopt_ctx *c, const float *x, float *y,
                             int want_dot)
{
    c->x = x; c->y = y; c->want_dot = want_dot;
    if (c->parts == 1u) topopt_ap_worker(c, 0u);
    else bm_sme_pool_run(topopt_ap_worker, c, c->parts);
    double s = 0.0;
    if (want_dot) {
        for (uint32_t t = 0u; t < c->parts; t++) s += c->dot[t];
    }
    return s;
}

bm_status bm_cpu_mech_topopt_f32(
    const uint32_t *bc_mask_in, const float *loads_in, const float *rho_init_in,
    float *rho_out, float *disp_out, float *sens_out, float *comp_history_out,
    const bm_mech_topopt_params *params, bm_mech_info *info)
{
    bm_status st = bm_mech_topopt_params_check(params);
    if (st != BM_OK) return st;
    if (!bc_mask_in || !loads_in || !rho_out) return BM_ERR_ARG;

    uint32_t nx = params->nx, ny = params->ny, nz = params->nz;
    uint32_t dim = nz == 1u ? 2u : 3u;
    uint32_t nnx = nx + 1u, nny = ny + 1u, nnz = nz == 1u ? 1u : nz + 1u;
    size_t ne = (size_t)nx * ny * nz;
    size_t nn = (size_t)nnx * nny * nnz;
    size_t nd = (size_t)dim * nn;

    const mech_ptr_range outs[] = {
        {rho_out, ne * 4u},
        {disp_out, disp_out ? nd * 4u : 0u},
        {sens_out, sens_out ? ne * 4u : 0u},
        {comp_history_out, comp_history_out ? (size_t)params->n_iters * 4u : 0u},
    };
    const mech_ptr_range ins[] = {
        {bc_mask_in, nd * 4u},
        {loads_in, nd * 4u},
        {rho_init_in, rho_init_in ? ne * 4u : 0u},
    };
    if (check_ptr_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    // Strict NONFINITE > RANGE validation
    uint32_t vst = neon_check_finite_arr(loads_in, nd);
    if (rho_init_in) vst |= neon_check_finite_arr(rho_init_in, ne);
    if ((vst & MECH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    vst |= check_bc_mask_u32(bc_mask_in, nd);
    float rho_min = params->rho_min == 0.0f ? 1e-3f : params->rho_min;
    if (rho_init_in) {
        for (size_t e = 0u; e < ne; e++) {
            if (rho_init_in[e] < rho_min || rho_init_in[e] > 1.0f) {
                vst |= MECH_ST_RANGE;
                break;
            }
        }
    }
    if (vst != 0u) return flags_to_status(vst);

    float k0[576];
    if (dim == 2u) bm_mech_build_q4_k0((double)params->poisson_nu, k0);
    else bm_mech_build_h8_k0((double)params->poisson_nu, k0);

    float *u = disp_out ? disp_out : (float *)malloc(nd * sizeof(float));
    float *r = (float *)malloc(nd * sizeof(float));
    float *p = (float *)malloc(nd * sizeof(float));
    float *ap = (float *)malloc(nd * sizeof(float));
    float *diag = (float *)malloc(nd * sizeof(float));
    float *e_mat = (float *)malloc(ne * sizeof(float));
    float *dc_raw = (float *)malloc(ne * sizeof(float));
    float *dc_flt = (float *)malloc(ne * sizeof(float));
    float *oc_a = (float *)malloc(ne * sizeof(float));
    if (!u || !r || !p || !ap || !diag || !e_mat || !dc_raw || !dc_flt ||
        !oc_a) {
        if (!disp_out) free(u);
        free(r); free(p); free(ap); free(diag); free(e_mat);
        free(dc_raw); free(dc_flt); free(oc_a);
        return BM_ERR_MEMORY;
    }

    if (rho_init_in) memcpy(rho_out, rho_init_in, ne * sizeof(float));
    else {
        for (size_t e = 0u; e < ne; e++) rho_out[e] = params->volfrac;
    }
    memset(u, 0, nd * sizeof(float));

    double e0 = (double)params->young_e0, emin = (double)params->young_emin;
    double de = e0 - emin;
    double penal = (double)params->penal;
    float move = params->move_limit == 0.0f ? 0.2f : params->move_limit;
    uint32_t cg_max = params->cg_iters == 0u ? 40u : params->cg_iters;
    double cg_tol = params->cg_tol == 0.0f ? 1e-5 : (double)params->cg_tol;
    int fixed_cg = (params->flags & BM_MECH_TOPOPT_FLAG_FIXED_CG) != 0u;
    int no_upd = (params->flags & BM_MECH_TOPOPT_FLAG_NO_UPDATE) != 0u;
    uint32_t parts = resolve_threads(params->threads, dim == 2u ? nny : nnz, 2u);

    topopt_ctx tc;
    memset(&tc, 0, sizeof tc);
    tc.nx = nx; tc.ny = ny; tc.nz = nz; tc.dim = dim;
    tc.ne = ne; tc.nn = nn; tc.nd = nd;
    tc.bcm = bc_mask_in; tc.k0 = k0; tc.e_mat = e_mat; tc.diag = diag;
    tc.parts = parts;

    double f_norm2 = 0.0;
    for (size_t i = 0u; i < nd; i++) {
        if (bc_mask_in[i] == 0u) {
            f_norm2 += (double)loads_in[i] * (double)loads_in[i];
        }
    }

    double last_comp = 0.0;
    uint32_t total_cg = 0u;
    bm_status err = BM_OK;

    for (uint32_t iter = 0u; iter < params->n_iters; iter++) {
        for (size_t e = 0u; e < ne; e++) {
            double re = (double)rho_out[e];
            double rp = penal == 3.0 ? (re * re * re) : pow(re, penal);
            e_mat[e] = (float)(emin + rp * de);
        }

        atomic_store_explicit(&tc.diag_bad, 0u, memory_order_relaxed);
        if (parts == 1u) topopt_diag_worker(&tc, 0u);
        else bm_sme_pool_run(topopt_diag_worker, &tc, parts);
        if (atomic_load_explicit(&tc.diag_bad, memory_order_relaxed) != 0u) {
            err = BM_ERR_RANGE;
            break;
        }

        // Residual r = f - K u (warm-started u across SIMP outer steps)
        if (f_norm2 > 0.0) {
            if (iter == 0u) {
                for (size_t i = 0u; i < nd; i++) {
                    r[i] = bc_mask_in[i] == 0u ? loads_in[i] : 0.0f;
                }
            } else {
                topopt_apply_K(&tc, u, ap, 0);
                for (size_t i = 0u; i < nd; i++) {
                    r[i] = bc_mask_in[i] == 0u ? (loads_in[i] - ap[i]) : 0.0f;
                }
            }
            double rz = 0.0;
            for (size_t i = 0u; i < nd; i++) {
                float zi = diag[i] * r[i];
                p[i] = zi;
                rz += (double)r[i] * (double)zi;
            }
            double tol2 = cg_tol * cg_tol * f_norm2;
            for (uint32_t cg = 0u; cg < cg_max; cg++) {
                total_cg++;
                double pAp = topopt_apply_K(&tc, p, ap, 1);
                if (!(pAp > 0.0) || !isfinite(pAp) || !isfinite(rz)) break;
                float alpha = (float)(rz / pAp);
                if (!isfinite(alpha)) { err = BM_ERR_RANGE; break; }
                double rr = 0.0, rz_new = 0.0;
                size_t i = 0u;
                float32x4_t va = vdupq_n_f32(alpha);
                for (; i + 4u <= nd; i += 4u) {
                    float32x4_t vu = vld1q_f32(u + i);
                    float32x4_t vp = vld1q_f32(p + i);
                    float32x4_t vr = vld1q_f32(r + i);
                    float32x4_t vap = vld1q_f32(ap + i);
                    float32x4_t vd = vld1q_f32(diag + i);
                    vu = vfmaq_f32(vu, va, vp);
                    vr = vfmsq_f32(vr, va, vap);
                    vst1q_f32(u + i, vu);
                    vst1q_f32(r + i, vr);
                    float32x4_t r2 = vmulq_f32(vr, vr);
                    float32x4_t rz4 = vmulq_f32(r2, vd);
                    rr += (double)vgetq_lane_f32(r2, 0) +
                          (double)vgetq_lane_f32(r2, 1) +
                          (double)vgetq_lane_f32(r2, 2) +
                          (double)vgetq_lane_f32(r2, 3);
                    rz_new += (double)vgetq_lane_f32(rz4, 0) +
                              (double)vgetq_lane_f32(rz4, 1) +
                              (double)vgetq_lane_f32(rz4, 2) +
                              (double)vgetq_lane_f32(rz4, 3);
                }
                for (; i < nd; i++) {
                    u[i] += alpha * p[i];
                    r[i] -= alpha * ap[i];
                    double ri = (double)r[i];
                    rr += ri * ri;
                    rz_new += ri * ri * (double)diag[i];
                }
                if (!fixed_cg && rr <= tol2) break;
                if (cg + 1u == cg_max || !(rz_new > 0.0) || !isfinite(rz_new))
                    break;
                float beta = (float)(rz_new / rz);
                rz = rz_new;
                size_t k = 0u;
                float32x4_t vb = vdupq_n_f32(beta);
                for (; k + 4u <= nd; k += 4u) {
                    float32x4_t vz =
                        vmulq_f32(vld1q_f32(diag + k), vld1q_f32(r + k));
                    float32x4_t vp = vld1q_f32(p + k);
                    vst1q_f32(p + k, vfmaq_f32(vz, vb, vp));
                }
                for (; k < nd; k++) p[k] = diag[k] * r[k] + beta * p[k];
            }
            if (err != BM_OK) break;
        }

        // Exact element strain energy ce = u_e^T k0 u_e, compliance, and sensitivity
        double comp = 0.0;
        if (dim == 2u) {
            const float *uu = u, *uv = u + nn;
            for (uint32_t ey = 0u; ey < ny; ey++) {
                for (uint32_t ex = 0u; ex < nx; ex++) {
                    size_t n0 = (size_t)ey * nnx + ex;
                    size_t n1 = n0 + 1u;
                    size_t n3 = n0 + nnx;
                    size_t n2 = n3 + 1u;
                    float ue[8] = {uu[n0], uv[n0], uu[n1], uv[n1],
                                   uu[n2], uv[n2], uu[n3], uv[n3]};
                    double ce = 0.0;
                    for (int a = 0; a < 8; a++) {
                        double s = 0.0;
                        for (int b = 0; b < 8; b++) {
                            s += (double)k0[a * 8 + b] * (double)ue[b];
                        }
                        ce += (double)ue[a] * s;
                    }
                    if (ce < 0.0) ce = 0.0;
                    size_t e = (size_t)ey * nx + ex;
                    double re = (double)rho_out[e];
                    double rpm1 =
                        penal == 3.0 ? (re * re) : pow(re, penal - 1.0);
                    comp += (double)e_mat[e] * ce;
                    dc_raw[e] = (float)(-penal * rpm1 * de * ce);
                }
            }
        } else {
            const float *u0 = u, *u1 = u + nn, *u2 = u + 2u * nn;
            for (uint32_t ez = 0u; ez < nz; ez++) {
                for (uint32_t ey = 0u; ey < ny; ey++) {
                    for (uint32_t ex = 0u; ex < nx; ex++) {
                        float ue[24];
                        for (int b = 0; b < 8; b++) {
                            size_t nb =
                                ((size_t)(ez + ((b >> 2) & 1)) * nny +
                                 (size_t)(ey + ((b >> 1) & 1))) *
                                    nnx +
                                (size_t)(ex + (b & 1));
                            ue[3 * b + 0] = u0[nb];
                            ue[3 * b + 1] = u1[nb];
                            ue[3 * b + 2] = u2[nb];
                        }
                        double ce = 0.0;
                        for (int a = 0; a < 24; a++) {
                            double s = 0.0;
                            for (int b = 0; b < 24; b++) {
                                s += (double)k0[a * 24 + b] * (double)ue[b];
                            }
                            ce += (double)ue[a] * s;
                        }
                        if (ce < 0.0) ce = 0.0;
                        size_t e = ((size_t)ez * ny + ey) * nx + ex;
                        double re = (double)rho_out[e];
                        double rpm1 =
                            penal == 3.0 ? (re * re) : pow(re, penal - 1.0);
                        comp += (double)e_mat[e] * ce;
                        dc_raw[e] = (float)(-penal * rpm1 * de * ce);
                    }
                }
            }
        }
        if (!isfinite((float)comp)) { err = BM_ERR_RANGE; break; }
        last_comp = comp;
        if (comp_history_out) comp_history_out[iter] = (float)comp;

        // Optional cone sensitivity filter
        const float *dc_use = dc_raw;
        if (params->r_min > 0.0f) {
            int rad = (int)ceilf(params->r_min);
            float rm = params->r_min;
            if (dim == 2u) {
                for (uint32_t ey = 0u; ey < ny; ey++) {
                    int y_lo = (int)ey - rad < 0 ? 0 : (int)ey - rad;
                    int y_hi = (int)ey + rad >= (int)ny ? (int)ny - 1
                                                        : (int)ey + rad;
                    for (uint32_t ex = 0u; ex < nx; ex++) {
                        int x_lo = (int)ex - rad < 0 ? 0 : (int)ex - rad;
                        int x_hi = (int)ex + rad >= (int)nx ? (int)nx - 1
                                                            : (int)ex + rad;
                        double num = 0.0, den = 0.0;
                        for (int jy = y_lo; jy <= y_hi; jy++) {
                            double dy = (double)(jy - (int)ey);
                            for (int jx = x_lo; jx <= x_hi; jx++) {
                                double dx = (double)(jx - (int)ex);
                                double w = (double)rm - sqrt(dx * dx + dy * dy);
                                if (w > 0.0) {
                                    size_t je = (size_t)jy * nx + (size_t)jx;
                                    num += w * (double)rho_out[je] *
                                           (double)dc_raw[je];
                                    den += w;
                                }
                            }
                        }
                        size_t e = (size_t)ey * nx + ex;
                        double re = fmax((double)rho_out[e], 1e-6);
                        dc_flt[e] =
                            den > 0.0 ? (float)(num / (re * den)) : dc_raw[e];
                    }
                }
            } else {
                for (uint32_t ez = 0u; ez < nz; ez++) {
                    int z_lo = (int)ez - rad < 0 ? 0 : (int)ez - rad;
                    int z_hi = (int)ez + rad >= (int)nz ? (int)nz - 1
                                                        : (int)ez + rad;
                    for (uint32_t ey = 0u; ey < ny; ey++) {
                        int y_lo = (int)ey - rad < 0 ? 0 : (int)ey - rad;
                        int y_hi = (int)ey + rad >= (int)ny ? (int)ny - 1
                                                            : (int)ey + rad;
                        for (uint32_t ex = 0u; ex < nx; ex++) {
                            int x_lo = (int)ex - rad < 0 ? 0 : (int)ex - rad;
                            int x_hi = (int)ex + rad >= (int)nx ? (int)nx - 1
                                                                : (int)ex + rad;
                            double num = 0.0, den = 0.0;
                            for (int jz = z_lo; jz <= z_hi; jz++) {
                                double dz = (double)(jz - (int)ez);
                                for (int jy = y_lo; jy <= y_hi; jy++) {
                                    double dy = (double)(jy - (int)ey);
                                    for (int jx = x_lo; jx <= x_hi; jx++) {
                                        double dx = (double)(jx - (int)ex);
                                        double w =
                                            (double)rm -
                                            sqrt(dx * dx + dy * dy + dz * dz);
                                        if (w > 0.0) {
                                            size_t je =
                                                ((size_t)jz * ny + (size_t)jy) *
                                                    nx +
                                                (size_t)jx;
                                            num += w * (double)rho_out[je] *
                                                   (double)dc_raw[je];
                                            den += w;
                                        }
                                    }
                                }
                            }
                            size_t e = ((size_t)ez * ny + ey) * nx + ex;
                            double re = fmax((double)rho_out[e], 1e-6);
                            dc_flt[e] = den > 0.0 ? (float)(num / (re * den))
                                                  : dc_raw[e];
                        }
                    }
                }
            }
            dc_use = dc_flt;
        }
        if (sens_out && iter + 1u == params->n_iters) {
            memcpy(sens_out, dc_use, ne * sizeof(float));
        }

        // Volume-preserving Optimality Criteria (OC) bisection in s = 1/sqrt(lam)
        if (!no_upd) {
            double max_a = 0.0, min_pos_a = DBL_MAX;
            for (size_t e = 0u; e < ne; e++) {
                double ndc = -(double)dc_use[e];
                double ae = ndc > 0.0 ? (double)rho_out[e] * sqrt(ndc) : 0.0;
                oc_a[e] = (float)ae;
                if (ae > max_a) max_a = ae;
                if (ae > 0.0 && ae < min_pos_a) min_pos_a = ae;
            }
            if (max_a > 0.0) {
                double target = (double)params->volfrac * (double)ne;
                double s_lo = 0.0;
                double s_hi = 1.0 / fmax(max_a, 1e-30);
                // Expand s_hi until sum(rho(s_hi)) >= target
                for (int ex = 0; ex < 80; ex++) {
                    double vsum = 0.0;
                    for (size_t e = 0u; e < ne; e++) {
                        double re = (double)rho_out[e];
                        double lo = fmax((double)rho_min, re - (double)move);
                        double hi = fmin(1.0, re + (double)move);
                        double val = (double)oc_a[e] * s_hi;
                        if (val < lo) val = lo;
                        if (val > hi) val = hi;
                        vsum += val;
                    }
                    if (vsum >= target) break;
                    s_hi *= 4.0;
                }
                for (int bi = 0; bi < 48; bi++) {
                    double s_mid = 0.5 * (s_lo + s_hi);
                    double vsum = 0.0;
                    for (size_t e = 0u; e < ne; e++) {
                        double re = (double)rho_out[e];
                        double lo = fmax((double)rho_min, re - (double)move);
                        double hi = fmin(1.0, re + (double)move);
                        double val = (double)oc_a[e] * s_mid;
                        if (val < lo) val = lo;
                        if (val > hi) val = hi;
                        vsum += val;
                    }
                    if (vsum < target) s_lo = s_mid;
                    else s_hi = s_mid;
                }
                double s_star = 0.5 * (s_lo + s_hi);
                for (size_t e = 0u; e < ne; e++) {
                    double re = (double)rho_out[e];
                    double lo = fmax((double)rho_min, re - (double)move);
                    double hi = fmin(1.0, re + (double)move);
                    double val = (double)oc_a[e] * s_star;
                    if (val < lo) val = lo;
                    if (val > hi) val = hi;
                    rho_out[e] = (float)val;
                }
            }
        }
    }

    if (err == BM_OK && (neon_check_finite_arr(rho_out, ne) != 0u ||
                         neon_check_finite_arr(u, nd) != 0u ||
                         (sens_out && neon_check_finite_arr(sens_out, ne) != 0u))) {
        err = BM_ERR_RANGE;
    }

    if (!disp_out) free(u);
    free(r); free(p); free(ap); free(diag); free(e_mat);
    free(dc_raw); free(dc_flt); free(oc_a);

    if (err != BM_OK) return err;
    if (info != NULL) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (size_t e = 0u; e < ne; e++) {
            double v = (double)rho_out[e];
            tot += v;
            ssq_add_d(&sc, &ss, v);
            if (fabs(v) > pk) pk = fabs(v);
        }
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)ne;
        info->iters_used = total_cg;
        info->total_value = last_comp;
        info->aux_value = tot / (double)ne; // final volume fraction
        info->output_rms = sc * sqrt(ss / (double)ne);
        info->output_peak = pk;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Batched Seismic Response-Spectrum & CQC/SRSS Modal Dynamics
// ---------------------------------------------------------------------------

typedef struct nj_coeffs {
    float a11, a12, a21, a22;
    float b11, b12, b21, b22;
    float w2, c_damp;
} nj_coeffs;

// Exact cancellation-free Nigam-Jennings piecewise-linear Duhamel coefficients.
static uint32_t build_nj_coeffs(float T_f, float z_f, float dt_f, nj_coeffs *c)
{
    if (!valid_pos_f32(T_f) || z_f < 0.0f || z_f > 0.999f) return MECH_ST_RANGE;
    double T = (double)T_f, zeta = (double)z_f, dt = (double)dt_f;
    double w = (2.0 * M_PI) / T;
    if (!valid_pos_f32((float)w) || !isfinite((float)(w * w))) {
        return MECH_ST_RANGE;
    }
    double th = w * dt;
    if (!isfinite(th)) return MECH_ST_RANGE;
    double sq = sqrt(1.0 - zeta * zeta);
    double wd = w * sq;
    double th_d = wd * dt;
    double ex = exp(-zeta * th);
    double sn = sin(th_d), cs = cos(th_d);
    double sinc_d = fabs(th_d) < 1e-4
                        ? (1.0 - (th_d * th_d) / 6.0 +
                           (th_d * th_d * th_d * th_d) / 120.0)
                        : (sn / th_d);

    double a11 = ex * (cs + (zeta / sq) * sn);
    double a12 = dt * ex * sinc_d;
    double a21 = -w * w * dt * ex * sinc_d;
    double a22 = ex * (cs - (zeta / sq) * sn);

    double b11, b12, b21, b22;
    if (th <= 0.2) {
        // Exact 12-term Taylor recurrence for x'' + 2 z w x' + w^2 x = -a(t):
        // zero subtractive cancellation down to T -> +Inf!
        double p0_m2 = -0.5, p1_m2 = 0.0;
        double p0_m1 = (1.0 + 2.0 * zeta * th) / 6.0, p1_m1 = -1.0 / 6.0;
        double s10 = p0_m2 + p0_m1, s11 = p1_m2 + p1_m1;
        double s20 = 2.0 * p0_m2 + 3.0 * p0_m1, s21 = 2.0 * p1_m2 + 3.0 * p1_m1;
        double th2 = th * th, z2th = 2.0 * zeta * th;
        for (int m = 4; m <= 12; m++) {
            double dm = (double)m;
            double c1 = -z2th / dm;
            double c2 = -th2 / (dm * (dm - 1.0));
            double p0 = c1 * p0_m1 + c2 * p0_m2;
            double p1 = c1 * p1_m1 + c2 * p1_m2;
            s10 += p0; s11 += p1;
            s20 += dm * p0; s21 += dm * p1;
            p0_m2 = p0_m1; p1_m2 = p1_m1;
            p0_m1 = p0; p1_m1 = p1;
        }
        b11 = dt * dt * s10;
        b12 = dt * dt * s11;
        b21 = dt * s20;
        b22 = dt * s21;
    } else {
        double iw2 = 1.0 / (w * w);
        double iw2dt = iw2 / dt;
        double z2w3dt = (2.0 * zeta) / (w * w * w * dt);
        b11 = a11 * (iw2 + z2w3dt) - a12 * iw2dt - z2w3dt;
        b12 = -a11 * z2w3dt + a12 * iw2dt - iw2 + z2w3dt;
        b21 = a21 * (iw2 + z2w3dt) - a22 * iw2dt + iw2dt;
        b22 = -a21 * z2w3dt + a22 * iw2dt - iw2dt;
    }

    c->a11 = (float)a11; c->a12 = (float)a12;
    c->a21 = (float)a21; c->a22 = (float)a22;
    c->b11 = (float)b11; c->b12 = (float)b12;
    c->b21 = (float)b21; c->b22 = (float)b22;
    c->w2 = (float)(w * w);
    c->c_damp = (float)(2.0 * zeta * w);
    if (!isfinite(c->a11) || !isfinite(c->a12) || !isfinite(c->a21) ||
        !isfinite(c->a22) || !isfinite(c->b11) || !isfinite(c->b12) ||
        !isfinite(c->b21) || !isfinite(c->b22) || !isfinite(c->w2) ||
        !isfinite(c->c_damp)) {
        return MECH_ST_RANGE;
    }
    return 0u;
}

// Exact symmetric Der Kiureghian CQC cross-correlation coefficient.
// Orders (Ta <= Tb) so r = Ta / Tb in (0, 1] — completely overflow-free!
static inline double cqc_rho_exact(double Ti, double zi, double Tj, double zj)
{
    if (Ti == Tj && zi == zj) return 1.0;
    if (zi <= 0.0 || zj <= 0.0) return 0.0;
    double Ta = Ti, za = zi, Tb = Tj, zb = zj;
    if (Ta > Tb) {
        Ta = Tj; za = zj; Tb = Ti; zb = zi;
    }
    double r = Ta / Tb; // r in (0, 1]
    double r2 = r * r;
    double omr2 = 1.0 - r2;
    double num = 8.0 * sqrt(za * zb) * (za + r * zb) * r * sqrt(r);
    double den = omr2 * omr2 + 4.0 * za * zb * r * (1.0 + r2) +
                 4.0 * (za * za + zb * zb) * r2;
    if (!(den > 0.0)) return (Ti == Tj) ? 1.0 : 0.0;
    double rho = num / den;
    if (rho > 1.0) rho = 1.0;
    if (rho < 0.0) rho = 0.0;
    return rho;
}

typedef struct resp_job {
    const float *ag, *mweights;
    const nj_coeffs *nj;
    const uint32_t *midx;
    const double *cqc_rho;
    float *sa, *sv, *sd, *mcomb;
    uint32_t b0, b1, Nt, Np, Nm, shared_modes, parts;
    int want_info;
    _Atomic uint32_t status;
    double tot[BM_SME_MAX_THREADS], sc[BM_SME_MAX_THREADS],
        ss[BM_SME_MAX_THREADS], pk[BM_SME_MAX_THREADS];
} resp_job;

static void resp_spec_worker(void *vctx, uint32_t tid)
{
    resp_job *j = (resp_job *)vctx;
    uint32_t span = j->b1 - j->b0;
    uint32_t s0 = j->b0 + (uint32_t)(((uint64_t)span * tid) / j->parts);
    uint32_t s1 = j->b0 + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->parts);
    uint32_t Nt = j->Nt, Np = j->Np, Nm = j->Nm;
    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    float32x4_t v_inf = vdupq_n_f32(INFINITY);

    for (uint32_t b = s0; b < s1; b++) {
        const float *ag_b = j->ag + (size_t)b * Nt;
        if (neon_check_finite_arr(ag_b, Nt) != 0u) {
            st_or_atomic(&j->status, MECH_ST_NONFINITE);
            continue;
        }
        if ((atomic_load_explicit(&j->status, memory_order_relaxed) &
             (MECH_ST_NONFINITE | MECH_ST_RANGE)) != 0u) {
            continue;
        }

        float *sa_b = j->sa + (size_t)b * Np;
        float *sv_b = j->sv ? j->sv + (size_t)b * Np : NULL;
        float *sd_b = j->sd ? j->sd + (size_t)b * Np : NULL;

        // 4-wide NEON across 4 oscillator periods sharing ag_b[k], ag_b[k+1]
        uint32_t p = 0u;
        for (; p + 4u <= Np; p += 4u) {
            const float a11a[4] = {j->nj[p].a11, j->nj[p + 1].a11,
                                   j->nj[p + 2].a11, j->nj[p + 3].a11};
            const float a12a[4] = {j->nj[p].a12, j->nj[p + 1].a12,
                                   j->nj[p + 2].a12, j->nj[p + 3].a12};
            const float a21a[4] = {j->nj[p].a21, j->nj[p + 1].a21,
                                   j->nj[p + 2].a21, j->nj[p + 3].a21};
            const float a22a[4] = {j->nj[p].a22, j->nj[p + 1].a22,
                                   j->nj[p + 2].a22, j->nj[p + 3].a22};
            const float b11a[4] = {j->nj[p].b11, j->nj[p + 1].b11,
                                   j->nj[p + 2].b11, j->nj[p + 3].b11};
            const float b12a[4] = {j->nj[p].b12, j->nj[p + 1].b12,
                                   j->nj[p + 2].b12, j->nj[p + 3].b12};
            const float b21a[4] = {j->nj[p].b21, j->nj[p + 1].b21,
                                   j->nj[p + 2].b21, j->nj[p + 3].b21};
            const float b22a[4] = {j->nj[p].b22, j->nj[p + 1].b22,
                                   j->nj[p + 2].b22, j->nj[p + 3].b22};
            const float w2a[4] = {j->nj[p].w2, j->nj[p + 1].w2, j->nj[p + 2].w2,
                                  j->nj[p + 3].w2};
            const float cda[4] = {j->nj[p].c_damp, j->nj[p + 1].c_damp,
                                  j->nj[p + 2].c_damp, j->nj[p + 3].c_damp};

            float32x4_t va11 = vld1q_f32(a11a), va12 = vld1q_f32(a12a);
            float32x4_t va21 = vld1q_f32(a21a), va22 = vld1q_f32(a22a);
            float32x4_t vb11 = vld1q_f32(b11a), vb12 = vld1q_f32(b12a);
            float32x4_t vb21 = vld1q_f32(b21a), vb22 = vld1q_f32(b22a);
            float32x4_t vw2 = vld1q_f32(w2a), vcd = vld1q_f32(cda);

            float32x4_t vx = vdupq_n_f32(0.0f), vv = vdupq_n_f32(0.0f);
            float32x4_t vsd = vdupq_n_f32(0.0f), vsv = vdupq_n_f32(0.0f);
            float32x4_t vsa = vdupq_n_f32(0.0f);
            uint32_t bad = 0u;

            float ak = ag_b[0];
            for (uint32_t k = 0u; k + 1u < Nt; k++) {
                float ak1 = ag_b[k + 1u];
                float32x4_t nx = vfmaq_n_f32(
                    vfmaq_n_f32(vfmaq_f32(vmulq_f32(va11, vx), va12, vv), vb11,
                                ak),
                    vb12, ak1);
                float32x4_t nv = vfmaq_n_f32(
                    vfmaq_n_f32(vfmaq_f32(vmulq_f32(va21, vx), va22, vv), vb21,
                                ak),
                    vb22, ak1);
                vx = nx; vv = nv; ak = ak1;

                float32x4_t ax = vabsq_f32(vx);
                float32x4_t av = vabsq_f32(vv);
                float32x4_t aa = vabsq_f32(vfmaq_f32(vmulq_f32(vw2, vx), vcd, vv));
                // Pre-check finiteness before vmaxq_f32 (fmaxnm suppresses NaN!)
                uint32x4_t ok = vandq_u32(
                    vandq_u32(vceqq_f32(aa, aa), vcltq_f32(aa, v_inf)),
                    vandq_u32(vcltq_f32(ax, v_inf), vcltq_f32(av, v_inf)));
                if (vminvq_u32(ok) == 0u) { bad = 1u; break; }
                vsd = vmaxq_f32(vsd, ax);
                vsv = vmaxq_f32(vsv, av);
                vsa = vmaxq_f32(vsa, aa);
            }
            if (bad) {
                st_or_atomic(&j->status, MECH_ST_RANGE);
                break;
            }
            vst1q_f32(sa_b + p, vsa);
            if (sv_b) vst1q_f32(sv_b + p, vsv);
            if (sd_b) vst1q_f32(sd_b + p, vsd);
            if (j->want_info) {
                float tmp[4];
                vst1q_f32(tmp, vsa);
                for (int l = 0; l < 4; l++) {
                    tot += (double)tmp[l];
                    ssq_add_d(&sc, &ss, (double)tmp[l]);
                    if (fabs((double)tmp[l]) > pk) pk = fabs((double)tmp[l]);
                }
            }
        }
        // Scalar tail
        for (; p < Np; p++) {
            const nj_coeffs *c = &j->nj[p];
            float x = 0.0f, v = 0.0f, sd = 0.0f, sv = 0.0f, sa = 0.0f;
            float ak = ag_b[0];
            uint32_t bad = 0u;
            for (uint32_t k = 0u; k + 1u < Nt; k++) {
                float ak1 = ag_b[k + 1u];
                float nx = c->a11 * x + c->a12 * v + c->b11 * ak + c->b12 * ak1;
                float nv = c->a21 * x + c->a22 * v + c->b21 * ak + c->b22 * ak1;
                x = nx; v = nv; ak = ak1;
                float ax = fabsf(x), av = fabsf(v);
                float aa = fabsf(c->w2 * x + c->c_damp * v);
                if (!isfinite(ax) || !isfinite(av) || !isfinite(aa)) {
                    bad = 1u;
                    break;
                }
                if (ax > sd) sd = ax;
                if (av > sv) sv = av;
                if (aa > sa) sa = aa;
            }
            if (bad) {
                st_or_atomic(&j->status, MECH_ST_RANGE);
                break;
            }
            sa_b[p] = sa;
            if (sv_b) sv_b[p] = sv;
            if (sd_b) sd_b[p] = sd;
            if (j->want_info) {
                tot += (double)sa;
                ssq_add_d(&sc, &ss, (double)sa);
                if (fabs((double)sa) > pk) pk = fabs((double)sa);
            }
        }

        // Optional CQC & SRSS modal combination
        if (Nm > 0u && j->mcomb != NULL &&
            atomic_load_explicit(&j->status, memory_order_relaxed) == 0u) {
            const float *wb =
                j->mweights
                    ? (j->shared_modes ? j->mweights : j->mweights + (size_t)b * Nm)
                    : NULL;
            double R[BM_MECH_RESP_SPEC_MAX_MODES];
            double srss2 = 0.0;
            for (uint32_t i = 0u; i < Nm; i++) {
                uint32_t pi = j->midx ? j->midx[i] : i;
                double wi = wb ? (double)wb[i] : 1.0;
                R[i] = wi * (double)sa_b[pi];
                srss2 += R[i] * R[i];
            }
            double cqc2 = 0.0;
            for (uint32_t i = 0u; i < Nm; i++) {
                double ri = R[i];
                for (uint32_t k = 0u; k < Nm; k++) {
                    cqc2 += j->cqc_rho[(size_t)i * Nm + k] * ri * R[k];
                }
            }
            if (cqc2 < 0.0) cqc2 = 0.0;
            float cf = (float)sqrt(cqc2), sf = (float)sqrt(srss2);
            if (!isfinite(cf) || !isfinite(sf)) {
                st_or_atomic(&j->status, MECH_ST_RANGE);
            } else {
                j->mcomb[(size_t)b * 2u + 0u] = cf;
                j->mcomb[(size_t)b * 2u + 1u] = sf;
            }
        }
    }
    j->tot[tid] = tot; j->sc[tid] = sc; j->ss[tid] = ss; j->pk[tid] = pk;
}

MECH_HIDDEN bm_status bm_mech_cpu_resp_spec_range(
    const float *ag_in, const float *periods_in, const float *damping_in,
    const uint32_t *mode_idx_in, const float *mode_weights_in, float *sa_out,
    float *sv_out, float *sd_out, float *cqc_rho_out, float *modal_comb_out,
    const bm_mech_resp_spec_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *sc_out, double *ss_out, double *pk_out)
{
    uint32_t Np = params->n_periods, Nm = params->n_modes;
    uint32_t shared_m =
        (params->flags & BM_MECH_RESP_SPEC_FLAG_SHARED_MODES) != 0u ? 1u : 0u;

    // Strict NONFINITE > RANGE scan on shared inputs before building coeffs
    uint32_t vst = neon_check_finite_arr(periods_in, Np);
    if (damping_in) vst |= neon_check_finite_arr(damping_in, Np);
    if (Nm > 0u && mode_weights_in) {
        size_t wlen = shared_m ? (size_t)Nm : (size_t)(b1 - b0) * Nm;
        const float *wptr =
            shared_m ? mode_weights_in : mode_weights_in + (size_t)b0 * Nm;
        vst |= neon_check_finite_arr(wptr, wlen);
    }
    if ((vst & MECH_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    nj_coeffs *nj = (nj_coeffs *)malloc((size_t)Np * sizeof(nj_coeffs));
    if (!nj) return BM_ERR_MEMORY;
    for (uint32_t p = 0u; p < Np; p++) {
        float z = damping_in ? damping_in[p] : params->default_damping;
        vst |= build_nj_coeffs(periods_in[p], z, params->dt, &nj[p]);
    }
    if (Nm > 0u && mode_idx_in) {
        for (uint32_t i = 0u; i < Nm; i++) {
            if (mode_idx_in[i] >= Np) vst |= MECH_ST_RANGE;
        }
    }
    // Check ag_in for NONFINITE even if periods/damping hit RANGE (priority!)
    if (vst != 0u) {
        for (uint32_t b = b0; b < b1; b++) {
            if (neon_check_finite_arr(ag_in + (size_t)b * params->n_steps,
                                      params->n_steps) != 0u) {
                free(nj);
                return BM_ERR_NONFINITE;
            }
        }
        free(nj);
        return flags_to_status(vst);
    }

    double cqc_rho[BM_MECH_RESP_SPEC_MAX_MODES * BM_MECH_RESP_SPEC_MAX_MODES];
    if (Nm > 0u) {
        for (uint32_t i = 0u; i < Nm; i++) {
            uint32_t pi = mode_idx_in ? mode_idx_in[i] : i;
            double Ti = (double)periods_in[pi];
            double zi =
                (double)(damping_in ? damping_in[pi] : params->default_damping);
            for (uint32_t k = 0u; k < Nm; k++) {
                uint32_t pk_i = mode_idx_in ? mode_idx_in[k] : k;
                double Tk = (double)periods_in[pk_i];
                double zk = (double)(damping_in ? damping_in[pk_i]
                                                : params->default_damping);
                double r = (i == k) ? 1.0 : cqc_rho_exact(Ti, zi, Tk, zk);
                cqc_rho[(size_t)i * Nm + k] = r;
                if (cqc_rho_out != NULL && b0 == 0u) {
                    cqc_rho_out[(size_t)i * Nm + k] = (float)r;
                }
            }
        }
    }

    uint32_t span = b1 - b0;
    uint32_t parts = resolve_threads(params->threads, span, 1u);
    resp_job job;
    memset(&job, 0, sizeof job);
    job.ag = ag_in; job.mweights = mode_weights_in; job.nj = nj;
    job.midx = mode_idx_in; job.cqc_rho = cqc_rho;
    job.sa = sa_out; job.sv = sv_out; job.sd = sd_out;
    job.mcomb = modal_comb_out;
    job.b0 = b0; job.b1 = b1; job.Nt = params->n_steps; job.Np = Np;
    job.Nm = Nm; job.shared_modes = shared_m; job.parts = parts;
    job.want_info = (tot_out != NULL || sc_out != NULL);
    atomic_init(&job.status, 0u);

    if (parts == 1u) resp_spec_worker(&job, 0u);
    else bm_sme_pool_run(resp_spec_worker, &job, parts);

    free(nj);
    uint32_t f = atomic_load_explicit(&job.status, memory_order_relaxed);
    if (f != 0u) return flags_to_status(f);
    if (job.want_info) {
        double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
        for (uint32_t t = 0u; t < parts; t++) {
            tot += job.tot[t];
            ssq_merge_d(&sc, &ss, job.sc[t], job.ss[t]);
            if (job.pk[t] > pk) pk = job.pk[t];
        }
        if (tot_out) *tot_out = tot;
        if (sc_out) *sc_out = sc;
        if (ss_out) *ss_out = ss;
        if (pk_out) *pk_out = pk;
    }
    return BM_OK;
}

bm_status bm_cpu_mech_resp_spec_f32(
    const float *ag_in, const float *periods_in, const float *damping_in,
    const uint32_t *mode_idx_in, const float *mode_weights_in, float *sa_out,
    float *sv_out, float *sd_out, float *cqc_rho_out, float *modal_comb_out,
    const bm_mech_resp_spec_params *params, bm_mech_info *info)
{
    bm_status st = bm_mech_resp_spec_params_check(params);
    if (st != BM_OK) return st;
    if (!ag_in || !periods_in || !sa_out) return BM_ERR_ARG;

    uint32_t B = params->batch, Nt = params->n_steps, Np = params->n_periods;
    uint32_t Nm = params->n_modes;
    int sh = (params->flags & BM_MECH_RESP_SPEC_FLAG_SHARED_MODES) != 0u;
    size_t bnp = (size_t)B * Np;
    const mech_ptr_range outs[] = {
        {sa_out, bnp * 4u},
        {sv_out, sv_out ? bnp * 4u : 0u},
        {sd_out, sd_out ? bnp * 4u : 0u},
        {cqc_rho_out, (Nm > 0u && cqc_rho_out) ? (size_t)Nm * Nm * 4u : 0u},
        {modal_comb_out, (Nm > 0u && modal_comb_out) ? (size_t)B * 8u : 0u},
    };
    const mech_ptr_range ins[] = {
        {ag_in, (size_t)B * Nt * 4u},
        {periods_in, (size_t)Np * 4u},
        {damping_in, damping_in ? (size_t)Np * 4u : 0u},
        {mode_idx_in, (Nm > 0u && mode_idx_in) ? (size_t)Nm * 4u : 0u},
        {mode_weights_in,
         (Nm > 0u && mode_weights_in)
             ? ((sh ? (size_t)Nm : (size_t)B * Nm) * 4u)
             : 0u},
    };
    if (check_ptr_overlaps(outs, 5u, ins, 5u)) return BM_ERR_ARG;

    double tot = 0.0, sc = 0.0, ss = 0.0, pk = 0.0;
    st = bm_mech_cpu_resp_spec_range(
        ag_in, periods_in, damping_in, mode_idx_in, mode_weights_in, sa_out,
        sv_out, sd_out, cqc_rho_out, modal_comb_out, params, 0u, B,
        info ? &tot : NULL, info ? &sc : NULL, info ? &ss : NULL,
        info ? &pk : NULL);
    if (st != BM_OK) return st;
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = B;
        info->total_value = tot;
        info->output_rms = sc * sqrt(ss / ((double)B * (double)Np));
        info->output_peak = pk;
    }
    return BM_OK;
}
