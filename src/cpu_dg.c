// SPDX-License-Identifier: Apache-2.0
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/dg.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Normal-mode NEON DG-SEM kernels. Every operator runs element by element
// with the polynomial order fixed at compile time (one specialization per p),
// so the sum-factorized contractions unroll into NEON register arithmetic;
// elements split evenly across the performance cores.

#define DG_SCRATCH_SLOTS 16u
#define DG_SCRATCH_CAP_BYTES ((size_t)3u << 30)
#define DG_MIN_ELEMS_PER_THREAD 4u
#define DG_PI 3.14159265358979323846
#define DG_AI static inline __attribute__((always_inline))
#define DG_LEN_MIN 1.0e-6f
#define DG_LEN_MAX 1.0e6f
#define DG_PEN_MIN 1.0f
#define DG_PEN_MAX 1.0e4f
#define DG_TOL_MIN 1.0e-7f
#define DG_AV_MAX 1.0e6f
#define DG_AV_STAB 2.5
#define DG_ALPHA_MAX 1.0e3f
#define DG_ORDER_MIN 1.0f
#define DG_ORDER_MAX 64.0f

enum { F_NF = 1u, F_RG = 2u };

#define CHK(expr)                                                              \
    do {                                                                       \
        const bm_status chk_st_ = (expr);                                      \
        if (chk_st_ != BM_OK) return chk_st_;                                  \
    } while (0)

// ---------------------------------------------------------------------------
// Threads, scratch, flags
// ---------------------------------------------------------------------------

static pthread_once_t g_dg_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_dg_pcores = 1u;

static void detect_dg_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_DG_MAX_THREADS) cores = BM_DG_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_dg_pcores = cores;
}

static uint32_t dg_threads(uint32_t requested, uint64_t work, uint64_t per)
{
    pthread_once(&g_dg_pcores_once, detect_dg_pcores);
    uint32_t n = requested == 0u ? g_dg_pcores : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (n > BM_DG_MAX_THREADS) n = BM_DG_MAX_THREADS;
    uint64_t cap = work / (per > 0u ? per : 1u);
    if (cap < 1u) cap = 1u;
    if ((uint64_t)n > cap) n = (uint32_t)cap;
    return n < 1u ? 1u : n;
}

static void dg_run(void (*part)(void *, uint32_t), void *ctx, uint32_t parts)
{
    if (parts <= 1u) {
        part(ctx, 0u);
    } else {
        bm_sme_pool_run(part, ctx, parts);
    }
}

typedef struct dg_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} dg_scratch_slot;

static pthread_mutex_t g_dg_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static dg_scratch_slot g_dg_scratch[DG_SCRATCH_SLOTS];
static size_t g_dg_scratch_total = 0u;

static void *scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= DG_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_dg_scratch_lock);
        for (uint32_t i = 0u; i < DG_SCRATCH_SLOTS; i++) {
            if (!g_dg_scratch[i].in_use && g_dg_scratch[i].cap >= bytes) {
                g_dg_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *p = g_dg_scratch[i].ptr;
                pthread_mutex_unlock(&g_dg_scratch_lock);
                return p;
            }
        }
        for (uint32_t i = 0u; i < DG_SCRATCH_SLOTS; i++) {
            if (g_dg_scratch[i].in_use) continue;
            const size_t want = bytes < 262144u ? 262144u : bytes;
            const size_t cur = g_dg_scratch[i].cap;
            if (g_dg_scratch_total - cur + want > DG_SCRATCH_CAP_BYTES) {
                continue;
            }
            void *np = realloc(g_dg_scratch[i].ptr, want);
            if (np == NULL) break;
            g_dg_scratch_total = g_dg_scratch_total - cur + want;
            g_dg_scratch[i].ptr = np;
            g_dg_scratch[i].cap = want;
            g_dg_scratch[i].in_use = 1;
            *slot_out = (int)i;
            pthread_mutex_unlock(&g_dg_scratch_lock);
            return np;
        }
        pthread_mutex_unlock(&g_dg_scratch_lock);
    }
    return malloc(bytes);
}

static void scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_dg_scratch_lock);
        g_dg_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_dg_scratch_lock);
    } else {
        free(ptr);
    }
}

__attribute__((destructor)) static void cpu_dg_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_dg_scratch_lock);
    for (uint32_t i = 0u; i < DG_SCRATCH_SLOTS; i++) {
        free(g_dg_scratch[i].ptr);
        g_dg_scratch[i].ptr = NULL;
        g_dg_scratch[i].cap = 0u;
        g_dg_scratch[i].in_use = 0;
    }
    g_dg_scratch_total = 0u;
    pthread_mutex_unlock(&g_dg_scratch_lock);
}

static inline bm_status flag_status(uint32_t f)
{
    if (f & F_NF) return BM_ERR_NONFINITE;
    if (f & F_RG) return BM_ERR_RANGE;
    return BM_OK;
}

// Input flags decide the status when any is set; otherwise the flags of
// computed values do.
static inline bm_status flags_status(uint32_t fin_, uint32_t fout)
{
    return fin_ != 0u ? flag_status(fin_) : flag_status(fout);
}

static inline int fin(float x) { return fabsf(x) <= FLT_MAX; }

static inline uint32_t val_flags(float v, float lo, float hi)
{
    if (!fin(v)) return F_NF;
    return (v >= lo && v <= hi) ? 0u : F_RG;
}

static inline uint32_t abs_flags(float v, float hi)
{
    if (!fin(v)) return F_NF;
    return fabsf(v) <= hi ? 0u : F_RG;
}

static inline uint32_t out_flags(float v) { return fin(v) ? 0u : F_NF; }

static inline int overlap(const void *a, size_t alen, const void *b,
                          size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x < y + blen && y < x + alen;
}

// Every output pair is disjoint; an output meets an input only as the exact
// in-place pair same[o] (an input index, or -1).
static int alias_bad(void *const *outs, const size_t *ol, const int *same,
                     int no, const void *const *ins, const size_t *il, int ni)
{
    for (int o = 0; o < no; o++) {
        for (int q = o + 1; q < no; q++) {
            if (overlap(outs[o], ol[o], outs[q], ol[q])) return 1;
        }
        for (int i = 0; i < ni; i++) {
            if (!overlap(outs[o], ol[o], ins[i], il[i])) continue;
            if (same != NULL && same[o] == i && outs[o] == ins[i] &&
                ol[o] == il[i]) {
                continue;
            }
            return 1;
        }
    }
    return 0;
}

// Per-part accumulators, one cache line pair apart.
typedef struct dg_acc {
    uint32_t fin, fout, events, pad;
    double t[8];
    double mx[2];
    double mn[2];
} __attribute__((aligned(128))) dg_acc;

static void acc_clear(dg_acc *a, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        memset(&a[i], 0, sizeof a[i]);
        a[i].mn[0] = INFINITY;
        a[i].mn[1] = INFINITY;
    }
}

static void acc_merge(dg_acc *dst, const dg_acc *src, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        dst->fin |= src[i].fin;
        dst->fout |= src[i].fout;
        dst->events += src[i].events;
        for (int k = 0; k < 8; k++) dst->t[k] += src[i].t[k];
        for (int k = 0; k < 2; k++) {
            if (src[i].mx[k] > dst->mx[k]) dst->mx[k] = src[i].mx[k];
            if (src[i].mn[k] < dst->mn[k]) dst->mn[k] = src[i].mn[k];
        }
    }
}

static void info_clear(bm_dg_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
}

static bm_status info_finite_status(const bm_dg_info *info)
{
    if (!isfinite(info->residual) || !isfinite(info->gpu_ns)) {
        return BM_ERR_NONFINITE;
    }
    for (int i = 0; i < 8; i++) {
        if (!isfinite(info->totals[i])) return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Basis
// ---------------------------------------------------------------------------

typedef struct dg_basis {
    int np1, nn;
    float D[8][8];   // l_j'(xi_i), rows summing to zero
    float Dt[8][8];  // D transposed
    float w[8];      // GLL weights
    float V[8][8];   // P_k(xi_i)
    float Vt[8][8];  // V transposed
    float Vi[8][8];  // V^-1
    float Vit[8][8]; // V^-1 transposed
    float DD[8];     // sum_i' w_i' D[i'][i]^2
    float W3[512];   // w_i w_j w_k
    float lam3[512]; // sum over axes of k (k + 1)
    double gam3[512]; // Legendre norms (2 / (2 k + 1)) per axis, multiplied
    uint8_t high[512]; // max(k_x, k_y, k_z) == p
    double Dd[8][8], wd[8], Vd[8][8], Vid[8][8];
} dg_basis;

static dg_basis g_basis[BM_DG_MAX_P + 1u];
static pthread_once_t g_basis_once = PTHREAD_ONCE_INIT;

static void legendre_at(int n, double x, double *pn, double *pn1)
{
    double p0 = 1.0, p1 = x;
    if (n == 0) {
        *pn = 1.0;
        *pn1 = 0.0;
        return;
    }
    for (int k = 2; k <= n; k++) {
        const double p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
        p0 = p1;
        p1 = p2;
    }
    *pn = p1;
    *pn1 = p0;
}

static void gll_build(int N, double *x, double *w, double D[8][8])
{
    for (int i = 0; i <= N; i++) x[i] = -cos(DG_PI * i / N);
    for (int it = 0; it < 200; it++) {
        double dmax = 0.0;
        for (int i = 0; i <= N; i++) {
            double pn, pn1;
            legendre_at(N, x[i], &pn, &pn1);
            const double xo = x[i];
            x[i] = xo - (xo * pn - pn1) / ((N + 1.0) * pn);
            const double d = fabs(x[i] - xo);
            if (d > dmax) dmax = d;
        }
        if (dmax < 1e-16) break;
    }
    x[0] = -1.0;
    x[N] = 1.0;
    for (int i = 1; i < N; i++) {
        if (i < N - i) {
            const double m = 0.5 * (x[N - i] - x[i]);
            x[i] = -m;
            x[N - i] = m;
        } else if (i == N - i) {
            x[i] = 0.0;
        }
    }
    double pnx[8];
    for (int i = 0; i <= N; i++) {
        double pn, pn1;
        legendre_at(N, x[i], &pn, &pn1);
        pnx[i] = pn;
        w[i] = 2.0 / (N * (N + 1.0) * pn * pn);
    }
    for (int i = 0; i <= N; i++) {
        double s = 0.0;
        for (int j = 0; j <= N; j++) {
            if (j == i) continue;
            D[i][j] = pnx[i] / (pnx[j] * (x[i] - x[j]));
            s += D[i][j];
        }
        D[i][i] = -s;
    }
}

static int invert_small(int n, double a[8][8], double inv[8][8])
{
    double m[8][16];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            m[i][j] = a[i][j];
            m[i][n + j] = (i == j) ? 1.0 : 0.0;
        }
    }
    for (int c = 0; c < n; c++) {
        int piv = c;
        for (int r = c + 1; r < n; r++) {
            if (fabs(m[r][c]) > fabs(m[piv][c])) piv = r;
        }
        if (fabs(m[piv][c]) < 1e-300) return 0;
        if (piv != c) {
            for (int j = 0; j < 2 * n; j++) {
                const double t = m[c][j];
                m[c][j] = m[piv][j];
                m[piv][j] = t;
            }
        }
        const double d = m[c][c];
        for (int j = 0; j < 2 * n; j++) m[c][j] /= d;
        for (int r = 0; r < n; r++) {
            if (r == c) continue;
            const double f = m[r][c];
            if (f == 0.0) continue;
            for (int j = 0; j < 2 * n; j++) m[r][j] -= f * m[c][j];
        }
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) inv[i][j] = m[i][n + j];
    }
    return 1;
}

static void basis_build_all(void)
{
    for (uint32_t p = BM_DG_MIN_P; p <= BM_DG_MAX_P; p++) {
        dg_basis *B = &g_basis[p];
        memset(B, 0, sizeof *B);
        const int N = (int)p, n1 = N + 1;
        B->np1 = n1;
        B->nn = n1 * n1 * n1;
        double x[8];
        gll_build(N, x, B->wd, B->Dd);
        for (int i = 0; i < n1; i++) {
            for (int k = 0; k < n1; k++) {
                double pk, pk1;
                legendre_at(k, x[i], &pk, &pk1);
                B->Vd[i][k] = pk;
            }
        }
        invert_small(n1, B->Vd, B->Vid);
        for (int i = 0; i < n1; i++) {
            B->w[i] = (float)B->wd[i];
            double s = 0.0;
            for (int j = 0; j < n1; j++) {
                B->V[i][j] = (float)B->Vd[i][j];
                B->Vi[i][j] = (float)B->Vid[i][j];
                if (j != i) {
                    B->D[i][j] = (float)B->Dd[i][j];
                    s += (double)B->D[i][j];
                }
            }
            B->D[i][i] = (float)(-s);
        }
        for (int i = 0; i < n1; i++) {
            double dd = 0.0;
            for (int j = 0; j < n1; j++) {
                B->Dt[i][j] = B->D[j][i];
                B->Vt[i][j] = B->V[j][i];
                B->Vit[i][j] = B->Vi[j][i];
                dd += B->wd[j] * (double)B->D[j][i] * (double)B->D[j][i];
            }
            B->DD[i] = (float)dd;
        }
        for (int k = 0; k < n1; k++) {
            for (int j = 0; j < n1; j++) {
                for (int i = 0; i < n1; i++) {
                    const int n = (k * n1 + j) * n1 + i;
                    B->W3[n] = (float)(B->wd[i] * B->wd[j] * B->wd[k]);
                    B->lam3[n] = (float)(i * (i + 1) + j * (j + 1) +
                                         k * (k + 1));
                    B->gam3[n] = 8.0 / ((2.0 * i + 1.0) * (2.0 * j + 1.0) *
                                        (2.0 * k + 1.0));
                    B->high[n] = (uint8_t)(i == N || j == N || k == N);
                }
            }
        }
    }
}

static const dg_basis *basis_of(uint32_t p)
{
    pthread_once(&g_basis_once, basis_build_all);
    return &g_basis[p];
}

bm_status bm_dg_gll_f64(uint32_t p, double *nodes, double *weights,
                        double *deriv)
{
    if (p < BM_DG_MIN_P || p > BM_DG_MAX_P) return BM_ERR_RANGE;
    const dg_basis *B = basis_of(p);
    const int n1 = B->np1;
    double x[8], w[8], D[8][8];
    gll_build((int)p, x, w, D);
    for (int i = 0; i < n1; i++) {
        if (nodes != NULL) nodes[i] = x[i];
        if (weights != NULL) weights[i] = w[i];
        for (int j = 0; j < n1 && deriv != NULL; j++) {
            deriv[i * n1 + j] = D[i][j];
        }
    }
    return BM_OK;
}

bm_status bm_dg_legendre_f64(uint32_t p, double *vander, double *vander_inv)
{
    if (p < BM_DG_MIN_P || p > BM_DG_MAX_P) return BM_ERR_RANGE;
    const dg_basis *B = basis_of(p);
    const int n1 = B->np1;
    for (int i = 0; i < n1; i++) {
        for (int j = 0; j < n1; j++) {
            if (vander != NULL) vander[i * n1 + j] = B->Vd[i][j];
            if (vander_inv != NULL) vander_inv[i * n1 + j] = B->Vid[i][j];
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

static inline size_t nodes_of(uint32_t p)
{
    return (size_t)(p + 1u) * (p + 1u) * (p + 1u);
}

static inline size_t elems_of(const bm_dg_mesh *m)
{
    return (size_t)m->nex * m->ney * m->nez;
}

static int threads_ok(uint32_t t) { return t <= BM_DG_MAX_THREADS; }

static int entries_ok(uint64_t n_elem, uint64_t comps, uint32_t p)
{
    return n_elem * comps * nodes_of(p) <= (uint64_t)BM_DG_MAX_ENTRIES;
}

bm_status bm_dg_mesh_check(const bm_dg_mesh *m)
{
    if (m == NULL) return BM_ERR_ARG;
    if (m->p < BM_DG_MIN_P || m->p > BM_DG_MAX_P) return BM_ERR_RANGE;
    const uint32_t n[3] = {m->nex, m->ney, m->nez};
    for (int a = 0; a < 3; a++) {
        if (n[a] < 1u || n[a] > BM_DG_MAX_MESH_DIM) return BM_ERR_RANGE;
    }
    if (elems_of(m) > BM_DG_MAX_ELEMS) return BM_ERR_RANGE;
    return BM_OK;
}

static uint32_t vec_flags(const float *v, int n, float lo, float hi)
{
    uint32_t f = 0u;
    for (int i = 0; i < n; i++) f |= val_flags(v[i], lo, hi);
    return f;
}

bm_status bm_dg_volume_params_check(const bm_dg_volume_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->p < BM_DG_MIN_P || p->p > BM_DG_MAX_P) return BM_ERR_RANGE;
    if (p->n_comp < 1u || p->n_comp > BM_DG_MAX_COMPS) return BM_ERR_RANGE;
    if (!threads_ok(p->threads)) return BM_ERR_RANGE;
    return flag_status(
        vec_flags(p->velocity, 3, -BM_DG_MAX_SPEED, BM_DG_MAX_SPEED));
}

bm_status bm_dg_sipg_params_check(const bm_dg_sipg_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    CHK(bm_dg_mesh_check(&p->mesh));
    const uint32_t ne[3] = {p->mesh.nex, p->mesh.ney, p->mesh.nez};
    int all_per = 1;
    for (int a = 0; a < 3; a++) {
        if (p->bc[a] != BM_DG_BC_PERIODIC && p->bc[a] != BM_DG_BC_DIRICHLET) {
            return BM_ERR_ARG;
        }
    }
    if (!threads_ok(p->threads)) return BM_ERR_RANGE;
    if (p->max_iters < 1u || p->max_iters > BM_DG_MAX_ITERS) {
        return BM_ERR_RANGE;
    }
    uint32_t f = vec_flags(p->length, 3, DG_LEN_MIN, DG_LEN_MAX);
    f |= val_flags(p->lambda, 0.0f, BM_DG_MAX_LAMBDA);
    f |= val_flags(p->penalty, DG_PEN_MIN, DG_PEN_MAX);
    if (!fin(p->tol)) {
        f |= F_NF;
    } else if (p->tol != 0.0f && !(p->tol >= DG_TOL_MIN && p->tol < 1.0f)) {
        f |= F_RG;
    }
    CHK(flag_status(f));
    for (int a = 0; a < 3; a++) {
        if (p->bc[a] == BM_DG_BC_PERIODIC) {
            if (ne[a] < 2u) return BM_ERR_RANGE;
        } else {
            all_per = 0;
        }
    }
    if (all_per && p->lambda == 0.0f) return BM_ERR_RANGE;
    if (!entries_ok(elems_of(&p->mesh), 1u, p->mesh.p)) return BM_ERR_RANGE;
    return BM_OK;
}

static bm_status dt_steps_check(float dt, uint32_t n_steps)
{
    if (n_steps < 1u || n_steps > BM_DG_MAX_STEPS) return BM_ERR_RANGE;
    if (!fin(dt)) return BM_ERR_NONFINITE;
    if (!(dt > 0.0f && dt <= BM_DG_MAX_DT)) return BM_ERR_RANGE;
    return BM_OK;
}

static bm_status acoustic_check(const bm_dg_acoustic_params *p, int rhs_only)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    CHK(bm_dg_mesh_check(&p->mesh));
    for (int a = 0; a < 3; a++) {
        if (p->bc[a] != BM_DG_BC_PERIODIC && p->bc[a] != BM_DG_BC_FREE &&
            p->bc[a] != BM_DG_BC_RIGID && p->bc[a] != BM_DG_BC_ABSORBING) {
            return BM_ERR_ARG;
        }
    }
    if (p->flux != BM_DG_FLUX_CENTRAL && p->flux != BM_DG_FLUX_UPWIND) {
        return BM_ERR_ARG;
    }
    if (!threads_ok(p->threads)) return BM_ERR_RANGE;
    if (!rhs_only) CHK(dt_steps_check(p->dt, p->n_steps));
    if (!entries_ok(elems_of(&p->mesh), 4u, p->mesh.p)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_dg_acoustic_params_check(const bm_dg_acoustic_params *p)
{
    return acoustic_check(p, 0);
}

static bm_status euler_check(const bm_dg_euler_params *p, int rhs_only)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    CHK(bm_dg_mesh_check(&p->mesh));
    for (int a = 0; a < 3; a++) {
        if (p->bc[a] != BM_DG_BC_PERIODIC && p->bc[a] != BM_DG_BC_RIGID &&
            p->bc[a] != BM_DG_BC_ABSORBING) {
            return BM_ERR_ARG;
        }
    }
    if (p->split != BM_DG_SPLIT_KG && p->split != BM_DG_SPLIT_PIROZZOLI) {
        return BM_ERR_ARG;
    }
    if (p->flux != BM_DG_FLUX_RUSANOV && p->flux != BM_DG_FLUX_HLL) {
        return BM_ERR_ARG;
    }
    if (!threads_ok(p->threads)) return BM_ERR_RANGE;
    uint32_t f = 0u;
    if (!fin(p->gamma)) {
        f |= F_NF;
    } else if (!(p->gamma > 1.0f && p->gamma <= 3.0f)) {
        f |= F_RG;
    }
    if (!fin(p->av_max)) {
        f |= F_NF;
    } else if (!(p->av_max == 0.0f ||
                 (p->av_max > 0.0f && p->av_max <= DG_AV_MAX))) {
        f |= F_RG;
    }
    f |= val_flags(p->sensor_s0, -20.0f, 0.0f);
    if (!fin(p->sensor_kappa)) {
        f |= F_NF;
    } else if (!(p->sensor_kappa > 0.0f && p->sensor_kappa <= 10.0f)) {
        f |= F_RG;
    }
    CHK(flag_status(f));
    if (!rhs_only) {
        CHK(dt_steps_check(p->dt, p->n_steps));
        const double pp = (double)p->mesh.p;
        if ((double)p->dt * (double)p->av_max * 3.0 * pp * (pp + 1.0) >
            DG_AV_STAB) {
            return BM_ERR_RANGE;
        }
    }
    if (!entries_ok(elems_of(&p->mesh), 5u, p->mesh.p)) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_dg_euler_params_check(const bm_dg_euler_params *p)
{
    return euler_check(p, 0);
}

bm_status bm_dg_filter_params_check(const bm_dg_filter_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    if (p->flags != 0u) return BM_ERR_ARG;
    if (p->p < BM_DG_MIN_P || p->p > BM_DG_MAX_P) return BM_ERR_RANGE;
    if (p->n_comp < 1u || p->n_comp > BM_DG_MAX_COMPS) return BM_ERR_RANGE;
    if (p->cutoff >= p->p) return BM_ERR_RANGE;
    if (p->sensor_comp >= p->n_comp) return BM_ERR_RANGE;
    if (!threads_ok(p->threads)) return BM_ERR_RANGE;
    uint32_t f = val_flags(p->alpha, 0.0f, DG_ALPHA_MAX);
    f |= val_flags(p->order, DG_ORDER_MIN, DG_ORDER_MAX);
    return flag_status(f);
}

// ---------------------------------------------------------------------------
// Element helpers. NP is a compile-time constant in every caller.
// ---------------------------------------------------------------------------

#define IDX(i, j, k) (((k) * NP + (j)) * NP + (i))

// out[k][j][i] = sum_m M[i][m] f[k][j][m], with Mt = M transposed.
DG_AI void ax0(const float Mt[8][8], const float *f, float *out, const int NP)
{
    for (int kj = 0; kj < NP * NP; kj++) {
        float acc[8] = {0};
        for (int m = 0; m < NP; m++) {
            const float x = f[kj * NP + m];
            for (int i = 0; i < NP; i++) acc[i] += Mt[m][i] * x;
        }
        for (int i = 0; i < NP; i++) out[kj * NP + i] = acc[i];
    }
}

// out[k][j][i] = sum_m M[j][m] f[k][m][i].
DG_AI void ax1(const float M[8][8], const float *f, float *out, const int NP)
{
    for (int k = 0; k < NP; k++) {
        for (int j = 0; j < NP; j++) {
            float acc[8] = {0};
            for (int m = 0; m < NP; m++) {
                const float c = M[j][m];
                const float *fl = f + (k * NP + m) * NP;
                for (int i = 0; i < NP; i++) acc[i] += c * fl[i];
            }
            for (int i = 0; i < NP; i++) out[(k * NP + j) * NP + i] = acc[i];
        }
    }
}

// out[k][j][i] = sum_m M[k][m] f[m][j][i].
DG_AI void ax2(const float M[8][8], const float *f, float *out, const int NP)
{
    for (int k = 0; k < NP; k++) {
        for (int j = 0; j < NP; j++) {
            float acc[8] = {0};
            for (int m = 0; m < NP; m++) {
                const float c = M[k][m];
                const float *fl = f + (m * NP + j) * NP;
                for (int i = 0; i < NP; i++) acc[i] += c * fl[i];
            }
            for (int i = 0; i < NP; i++) out[(k * NP + j) * NP + i] = acc[i];
        }
    }
}

// out = D_xi f0 + D_eta f1 + D_zeta f2.
DG_AI void deriv_sum3(const dg_basis *B, const float *f0, const float *f1,
                      const float *f2, float *out, const int NP)
{
    for (int k = 0; k < NP; k++) {
        for (int j = 0; j < NP; j++) {
            float acc[8] = {0};
            for (int m = 0; m < NP; m++) {
                const float x0 = f0[(k * NP + j) * NP + m];
                const float c1 = B->D[j][m], c2 = B->D[k][m];
                const float *l1 = f1 + (k * NP + m) * NP;
                const float *l2 = f2 + (m * NP + j) * NP;
                for (int i = 0; i < NP; i++) {
                    acc[i] += B->Dt[m][i] * x0 + c1 * l1[i] + c2 * l2[i];
                }
            }
            for (int i = 0; i < NP; i++) out[(k * NP + j) * NP + i] = acc[i];
        }
    }
}

// out = D_a f along reference axis a.
DG_AI void deriv_axis(const dg_basis *B, const float *f, float *out, int a,
                      const int NP)
{
    if (a == 0) {
        ax0(B->Dt, f, out, NP);
    } else if (a == 1) {
        ax1(B->D, f, out, NP);
    } else {
        ax2(B->D, f, out, NP);
    }
}

// out = D_a^T f along reference axis a.
DG_AI void deriv_axis_t(const dg_basis *B, const float *f, float *out, int a,
                        const int NP)
{
    if (a == 0) {
        ax0(B->D, f, out, NP);
    } else if (a == 1) {
        ax1(B->Dt, f, out, NP);
    } else {
        ax2(B->Dt, f, out, NP);
    }
}

// out = (M x M x M) f for M = V^-1 (inverse = 1) or V; t holds one
// intermediate, out may not be f.
DG_AI void modal3(const dg_basis *B, int inverse, const float *f, float *out,
                  float *t, const int NP)
{
    if (inverse) {
        ax0(B->Vit, f, out, NP);
        ax1(B->Vi, out, t, NP);
        ax2(B->Vi, t, out, NP);
    } else {
        ax0(B->Vt, f, out, NP);
        ax1(B->V, out, t, NP);
        ax2(B->V, t, out, NP);
    }
}

// Geometry of one element: flags for the metric terms and J, plus 1/J.
DG_AI uint32_t geom_flags(const float *g, float *inv_j, const int NP)
{
    const int NN = NP * NP * NP;
    uint32_t f = 0u;
    for (int r = 0; r < 9; r++) {
        for (int n = 0; n < NN; n++) {
            f |= abs_flags(g[r * NN + n], BM_DG_MAX_GEOM);
        }
    }
    for (int n = 0; n < NN; n++) {
        const float J = g[9 * NN + n];
        f |= val_flags(J, BM_DG_MIN_JAC, BM_DG_MAX_JAC);
        inv_j[n] = 1.0f / J;
    }
    return f;
}

// Brick topology: the neighbor of element (ex, ey, ez) across face (a, s),
// s = 0 lower and 1 upper, or -1 at a wall.
typedef struct dg_topo {
    uint32_t ne[3];
    int per[3];
} dg_topo;

static void topo_init(dg_topo *t, const bm_dg_mesh *m, const bm_dg_bc *bc)
{
    t->ne[0] = m->nex;
    t->ne[1] = m->ney;
    t->ne[2] = m->nez;
    for (int a = 0; a < 3; a++) t->per[a] = bc[a] == BM_DG_BC_PERIODIC;
}

static inline void elem_xyz(const dg_topo *t, uint32_t e, uint32_t *c)
{
    c[0] = e % t->ne[0];
    c[1] = (e / t->ne[0]) % t->ne[1];
    c[2] = e / (t->ne[0] * t->ne[1]);
}

static inline int64_t neighbor(const dg_topo *t, const uint32_t *c, int a,
                               int s)
{
    uint32_t d[3] = {c[0], c[1], c[2]};
    if (s == 1) {
        if (d[a] + 1u < t->ne[a]) {
            d[a]++;
        } else if (t->per[a]) {
            d[a] = 0u;
        } else {
            return -1;
        }
    } else {
        if (d[a] > 0u) {
            d[a]--;
        } else if (t->per[a]) {
            d[a] = t->ne[a] - 1u;
        } else {
            return -1;
        }
    }
    return (int64_t)((d[2] * t->ne[1] + d[1]) * t->ne[0] + d[0]);
}

// Node at position (along axis a) idx and face coordinates (t1, t2).
DG_AI int face_node(int a, int idx, int t1, int t2, const int NP)
{
    if (a == 0) return IDX(idx, t1, t2);
    if (a == 1) return IDX(t1, idx, t2);
    return IDX(t1, t2, idx);
}

DG_AI int axis_stride(int a, const int NP)
{
    return a == 0 ? 1 : (a == 1 ? NP : NP * NP);
}

#define DG_NOINLINE __attribute__((noinline))
#define DG_DEF_NP_SPEC(prefix, job_t, elem_fn)                                 \
    static DG_NOINLINE void prefix##_np2(const job_t *jb, uint32_t a,          \
                                         uint32_t b, dg_acc *acc)              \
    {                                                                          \
        elem_fn(jb, a, b, acc, 2);                                             \
    }                                                                          \
    static DG_NOINLINE void prefix##_np3(const job_t *jb, uint32_t a,          \
                                         uint32_t b, dg_acc *acc)              \
    {                                                                          \
        elem_fn(jb, a, b, acc, 3);                                             \
    }                                                                          \
    static DG_NOINLINE void prefix##_np4(const job_t *jb, uint32_t a,          \
                                         uint32_t b, dg_acc *acc)              \
    {                                                                          \
        elem_fn(jb, a, b, acc, 4);                                             \
    }                                                                          \
    static DG_NOINLINE void prefix##_np5(const job_t *jb, uint32_t a,          \
                                         uint32_t b, dg_acc *acc)              \
    {                                                                          \
        elem_fn(jb, a, b, acc, 5);                                             \
    }                                                                          \
    static DG_NOINLINE void prefix##_np6(const job_t *jb, uint32_t a,          \
                                         uint32_t b, dg_acc *acc)              \
    {                                                                          \
        elem_fn(jb, a, b, acc, 6);                                             \
    }                                                                          \
    static DG_NOINLINE void prefix##_np7(const job_t *jb, uint32_t a,          \
                                         uint32_t b, dg_acc *acc)              \
    {                                                                          \
        elem_fn(jb, a, b, acc, 7);                                             \
    }                                                                          \
    static DG_NOINLINE void prefix##_np8(const job_t *jb, uint32_t a,          \
                                         uint32_t b, dg_acc *acc)              \
    {                                                                          \
        elem_fn(jb, a, b, acc, 8);                                             \
    }

#define NP_CALL_SPEC(np, prefix, jb, a, b, acc)                                \
    switch (np) {                                                              \
    case 2: prefix##_np2(jb, a, b, acc); break;                                \
    case 3: prefix##_np3(jb, a, b, acc); break;                                \
    case 4: prefix##_np4(jb, a, b, acc); break;                                \
    case 5: prefix##_np5(jb, a, b, acc); break;                                \
    case 6: prefix##_np6(jb, a, b, acc); break;                                \
    case 7: prefix##_np7(jb, a, b, acc); break;                                \
    default: prefix##_np8(jb, a, b, acc); break;                               \
    }

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------

typedef struct geo_job {
    const dg_basis *B;
    const float *xyz;
    float *geom;
    uint32_t n_elem, parts;
    dg_acc *acc;
} geo_job;

DG_AI void dd_axis(const dg_basis *B, const double *f, double *out, int a,
                   const int NP)
{
    for (int k = 0; k < NP; k++) {
        for (int j = 0; j < NP; j++) {
            for (int i = 0; i < NP; i++) {
                double s = 0.0;
                for (int m = 0; m < NP; m++) {
                    if (a == 0) {
                        s += B->Dd[i][m] * f[IDX(m, j, k)];
                    } else if (a == 1) {
                        s += B->Dd[j][m] * f[IDX(i, m, k)];
                    } else {
                        s += B->Dd[k][m] * f[IDX(i, j, m)];
                    }
                }
                out[IDX(i, j, k)] = s;
            }
        }
    }
}

DG_AI void geo_elems(const geo_job *jb, uint32_t e0, uint32_t e1, dg_acc *acc,
                     const int NP)
{
    const int NN = NP * NP * NP;
    const dg_basis *B = jb->B;
    double X[3][512], dX[3][3][512], Vt[512], dV[512];
    for (uint32_t e = e0; e < e1; e++) {
        const float *xe = jb->xyz + (size_t)e * 3u * NN;
        float *ge = jb->geom + (size_t)e * BM_DG_GEOM_ROWS * NN;
        uint32_t f = 0u;
        for (int c = 0; c < 3; c++) {
            for (int n = 0; n < NN; n++) {
                f |= abs_flags(xe[c * NN + n], BM_DG_MAX_ABS);
                X[c][n] = (double)xe[c * NN + n];
            }
        }
        acc->fin |= f;
        for (int c = 0; c < 3; c++) {
            for (int a = 0; a < 3; a++) dd_axis(B, X[c], dX[c][a], a, NP);
        }
        uint32_t fo = 0u;
        for (int b = 0; b < 3; b++) {
            const int m = (b + 1) % 3, l = (b + 2) % 3;
            double Vv[3][512];
            for (int a = 0; a < 3; a++) {
                for (int n = 0; n < NN; n++) Vv[a][n] = X[l][n] * dX[m][a][n];
            }
            // J a^0_b = d_zeta V1 - d_eta V2, J a^1_b = d_xi V2 - d_zeta V0,
            // J a^2_b = d_eta V0 - d_xi V1.
            for (int a = 0; a < 3; a++) {
                const int p1 = (a + 1) % 3, p2 = (a + 2) % 3;
                dd_axis(B, Vv[p1], Vt, p2, NP);
                dd_axis(B, Vv[p2], dV, p1, NP);
                for (int n = 0; n < NN; n++) {
                    const float v = (float)(Vt[n] - dV[n]);
                    ge[(3 * a + b) * NN + n] = v;
                    fo |= abs_flags(v, BM_DG_MAX_GEOM);
                }
            }
        }
        for (int n = 0; n < NN; n++) {
            const double x0 = dX[0][0][n], y0 = dX[1][0][n], z0 = dX[2][0][n];
            const double x1 = dX[0][1][n], y1 = dX[1][1][n], z1 = dX[2][1][n];
            const double x2 = dX[0][2][n], y2 = dX[1][2][n], z2 = dX[2][2][n];
            const double J = x0 * (y1 * z2 - z1 * y2) -
                             y0 * (x1 * z2 - z1 * x2) +
                             z0 * (x1 * y2 - y1 * x2);
            const float jf = (float)J;
            ge[9 * NN + n] = jf;
            fo |= val_flags(jf, BM_DG_MIN_JAC, BM_DG_MAX_JAC);
        }
        acc->fout |= fo;
    }
}

DG_DEF_NP_SPEC(geo, geo_job, geo_elems)

static void geo_part(void *ctx, uint32_t t)
{
    const geo_job *jb = (const geo_job *)ctx;
    const uint32_t e0 = (uint32_t)((uint64_t)jb->n_elem * t / jb->parts);
    const uint32_t e1 = (uint32_t)((uint64_t)jb->n_elem * (t + 1u) / jb->parts);
    NP_CALL_SPEC(jb->B->np1, geo, jb, e0, e1, &jb->acc[t])
}

bm_status bm_dg_geometry_f32(uint32_t p, uint32_t n_elem, const float *xyz,
                             float *geom, uint32_t threads)
{
    if (p < BM_DG_MIN_P || p > BM_DG_MAX_P) return BM_ERR_RANGE;
    if (n_elem > BM_DG_MAX_ELEMS || !threads_ok(threads)) return BM_ERR_RANGE;
    if (!entries_ok(n_elem, BM_DG_GEOM_ROWS, p)) return BM_ERR_RANGE;
    if (n_elem == 0u) return BM_OK;
    if (xyz == NULL || geom == NULL) return BM_ERR_ARG;
    const size_t nn = nodes_of(p);
    if (overlap(xyz, (size_t)n_elem * 3u * nn * 4u, geom,
                (size_t)n_elem * BM_DG_GEOM_ROWS * nn * 4u)) {
        return BM_ERR_ARG;
    }
    geo_job jb;
    jb.B = basis_of(p);
    jb.xyz = xyz;
    jb.geom = geom;
    jb.n_elem = n_elem;
    jb.parts = dg_threads(threads, n_elem, DG_MIN_ELEMS_PER_THREAD);
    dg_acc acc[BM_DG_MAX_THREADS];
    acc_clear(acc, jb.parts);
    jb.acc = acc;
    dg_run(geo_part, &jb, jb.parts);
    dg_acc tot;
    acc_clear(&tot, 1u);
    acc_merge(&tot, acc, jb.parts);
    return flags_status(tot.fin, tot.fout);
}

// ---------------------------------------------------------------------------
// Element-range jobs
// ---------------------------------------------------------------------------

typedef struct dg_range {
    uint32_t e0, e1, parts;
    dg_acc *acc;
} dg_range;

static inline void range_part(const dg_range *r, uint32_t t, uint32_t *a,
                              uint32_t *b)
{
    const uint64_t n = (uint64_t)(r->e1 - r->e0);
    *a = r->e0 + (uint32_t)(n * t / r->parts);
    *b = r->e0 + (uint32_t)(n * (t + 1u) / r->parts);
}

static void range_init(dg_range *r, uint32_t e0, uint32_t e1,
                       uint32_t threads, dg_acc *acc)
{
    r->e0 = e0;
    r->e1 = e1;
    r->parts = dg_threads(threads, e1 - e0, DG_MIN_ELEMS_PER_THREAD);
    r->acc = acc;
    acc_clear(acc, r->parts);
}

// ---------------------------------------------------------------------------
// 1. Volume operator
// ---------------------------------------------------------------------------

typedef struct vol_job {
    dg_range rg;
    const dg_basis *B;
    const float *u, *geom;
    float *r;
    uint32_t nc;
    float vel[3];
} vol_job;

DG_AI void vol_elems(const vol_job *jb, uint32_t e0, uint32_t e1, dg_acc *acc,
                     const int NP)
{
    const int NN = NP * NP * NP;
    const dg_basis *B = jb->B;
    float C[3][512], f[3][512], out[512], invj[512];
    double s0 = 0.0, mx = 0.0;
    uint32_t fi = 0u, fo = 0u;
    for (uint32_t e = e0; e < e1; e++) {
        const float *g = jb->geom + (size_t)e * BM_DG_GEOM_ROWS * NN;
        fi |= geom_flags(g, invj, NP);
        for (int a = 0; a < 3; a++) {
            for (int n = 0; n < NN; n++) {
                C[a][n] = g[(3 * a) * NN + n] * jb->vel[0] +
                          g[(3 * a + 1) * NN + n] * jb->vel[1] +
                          g[(3 * a + 2) * NN + n] * jb->vel[2];
            }
        }
        for (uint32_t c = 0u; c < jb->nc; c++) {
            const size_t off = ((size_t)e * jb->nc + c) * NN;
            const float *ue = jb->u + off;
            for (int n = 0; n < NN; n++) {
                fi |= abs_flags(ue[n], BM_DG_MAX_ABS);
                f[0][n] = C[0][n] * ue[n];
                f[1][n] = C[1][n] * ue[n];
                f[2][n] = C[2][n] * ue[n];
            }
            deriv_sum3(B, f[0], f[1], f[2], out, NP);
            float *re = jb->r + off;
            for (int n = 0; n < NN; n++) {
                const float x = -out[n] * invj[n];
                re[n] = x;
                fo |= out_flags(x);
                s0 += (double)g[9 * NN + n] * (double)B->W3[n] * (double)x;
                const double ax = fabs((double)x);
                if (ax > mx) mx = ax;
            }
        }
    }
    acc->fin |= fi;
    acc->fout |= fo;
    acc->t[0] += s0;
    if (mx > acc->mx[0]) acc->mx[0] = mx;
}

DG_DEF_NP_SPEC(vol, vol_job, vol_elems)

static void vol_part(void *ctx, uint32_t t)
{
    const vol_job *jb = (const vol_job *)ctx;
    uint32_t a, b;
    range_part(&jb->rg, t, &a, &b);
    NP_CALL_SPEC(jb->B->np1, vol, jb, a, b, &jb->rg.acc[t])
}

static void vol_range_run(const float *u, const float *geom, float *r,
                          const bm_dg_volume_params *p, uint32_t e0,
                          uint32_t e1, uint32_t threads, dg_acc *tot)
{
    dg_acc acc[BM_DG_MAX_THREADS];
    vol_job jb;
    range_init(&jb.rg, e0, e1, threads, acc);
    jb.B = basis_of(p->p);
    jb.u = u;
    jb.geom = geom;
    jb.r = r;
    jb.nc = p->n_comp;
    for (int a = 0; a < 3; a++) jb.vel[a] = p->velocity[a];
    if (e1 > e0) dg_run(vol_part, &jb, jb.rg.parts);
    acc_merge(tot, acc, jb.rg.parts);
}

static bm_status vol_args(uint32_t n_elem, const float *u, const float *geom,
                          const float *r, const bm_dg_volume_params *p)
{
    CHK(bm_dg_volume_params_check(p));
    if (n_elem > BM_DG_MAX_ELEMS) return BM_ERR_RANGE;
    if (!entries_ok(n_elem, p->n_comp, p->p) ||
        !entries_ok(n_elem, BM_DG_GEOM_ROWS, p->p)) {
        return BM_ERR_RANGE;
    }
    if (n_elem == 0u) return BM_OK;
    if (u == NULL || geom == NULL || r == NULL) return BM_ERR_ARG;
    const size_t nn = nodes_of(p->p);
    const size_t fb = (size_t)n_elem * p->n_comp * nn * 4u;
    const size_t gb = (size_t)n_elem * BM_DG_GEOM_ROWS * nn * 4u;
    void *outs[1] = {(void *)r};
    const size_t ol[1] = {fb};
    const void *ins[2] = {u, geom};
    const size_t il[2] = {fb, gb};
    if (alias_bad(outs, ol, NULL, 1, ins, il, 2)) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_cpu_dg_volume_rhs_f32(uint32_t n_elem, const float *u,
                                   const float *geom, float *r,
                                   const bm_dg_volume_params *params,
                                   bm_dg_info *info)
{
    info_clear(info);
    CHK(vol_args(n_elem, u, geom, r, params));
    if (n_elem == 0u) return BM_OK;
    dg_acc tot;
    acc_clear(&tot, 1u);
    vol_range_run(u, geom, r, params, 0u, n_elem, params->threads, &tot);
    const bm_status st = flags_status(tot.fin, tot.fout);
    if (info != NULL) {
        info->cpu_elems = n_elem;
        info->totals[0] = tot.t[0];
        info->totals[1] = tot.mx[0];
        if (st == BM_OK) return info_finite_status(info);
    }
    return st;
}

// ---------------------------------------------------------------------------
// 5. Modal filter and smoothness indicator
// ---------------------------------------------------------------------------

// The Persson-Peraire indicator from Legendre-weighted total and high-mode
// energies; flags a non-finite ratio before the floor clamp.
static inline float sensor_value(double total, double high, uint32_t *fo)
{
    if (!(total > 0.0)) return BM_DG_SENSOR_FLOOR;
    const double ratio = high / total;
    if (!isfinite(ratio)) {
        *fo |= F_NF;
        return NAN;
    }
    if (!(ratio > 0.0)) return BM_DG_SENSOR_FLOOR;
    const double s = log10(ratio);
    return s > (double)BM_DG_SENSOR_FLOOR ? (float)s : BM_DG_SENSOR_FLOOR;
}

typedef struct filt_job {
    dg_range rg;
    const dg_basis *B;
    const float *u;
    float *out, *sensor;
    uint32_t nc, sc;
    float sig[8];
} filt_job;

DG_AI void filt_elems(const filt_job *jb, uint32_t e0, uint32_t e1,
                      dg_acc *acc, const int NP)
{
    const int NN = NP * NP * NP;
    const dg_basis *B = jb->B;
    float hat[512], t[512], sig3[512];
    for (int k = 0; k < NP; k++) {
        for (int j = 0; j < NP; j++) {
            for (int i = 0; i < NP; i++) {
                sig3[(k * NP + j) * NP + i] =
                    jb->sig[i] * jb->sig[j] * jb->sig[k];
            }
        }
    }
    double eb = 0.0, ea = 0.0, ssum = 0.0, smax = -INFINITY;
    uint32_t fi = 0u, fo = 0u, ev = 0u;
    for (uint32_t e = e0; e < e1; e++) {
        for (uint32_t c = 0u; c < jb->nc; c++) {
            const size_t off = ((size_t)e * jb->nc + c) * NN;
            const float *ue = jb->u + off;
            for (int n = 0; n < NN; n++) fi |= abs_flags(ue[n], BM_DG_MAX_ABS);
            modal3(B, 1, ue, hat, t, NP);
            double tot = 0.0, high = 0.0, after = 0.0;
            for (int n = 0; n < NN; n++) {
                const double h2 = (double)hat[n] * (double)hat[n] * B->gam3[n];
                tot += h2;
                if (B->high[n]) high += h2;
                hat[n] *= sig3[n];
                after += (double)hat[n] * (double)hat[n] * B->gam3[n];
            }
            eb += tot;
            ea += after;
            if (c == jb->sc) {
                const float sv = sensor_value(tot, high, &fo);
                if (jb->sensor != NULL) jb->sensor[e] = sv;
                fo |= out_flags(sv);
                ssum += (double)sv;
                if ((double)sv > smax) smax = (double)sv;
                if (sv > BM_DG_SENSOR_FLOOR) ev++;
            }
            float *oe = jb->out + off;
            modal3(B, 0, hat, oe, t, NP);
            for (int n = 0; n < NN; n++) fo |= out_flags(oe[n]);
        }
    }
    acc->fin |= fi;
    acc->fout |= fo;
    acc->events += ev;
    acc->t[0] += eb;
    acc->t[1] += ea;
    acc->t[2] += ssum;
    if (smax > acc->mx[0]) acc->mx[0] = smax;
}

DG_DEF_NP_SPEC(filt, filt_job, filt_elems)

static void filt_part(void *ctx, uint32_t t)
{
    const filt_job *jb = (const filt_job *)ctx;
    uint32_t a, b;
    range_part(&jb->rg, t, &a, &b);
    NP_CALL_SPEC(jb->B->np1, filt, jb, a, b, &jb->rg.acc[t])
}

static void filter_sigma(const bm_dg_filter_params *p, float *sig)
{
    for (uint32_t k = 0u; k <= p->p; k++) {
        if (k <= p->cutoff) {
            sig[k] = 1.0f;
        } else {
            const double x =
                (double)(k - p->cutoff) / (double)(p->p - p->cutoff);
            sig[k] = (float)exp(-(double)p->alpha * pow(x, (double)p->order));
        }
    }
}

static void filt_range_run(const float *u, float *out, float *sensor,
                           const bm_dg_filter_params *p, uint32_t e0,
                           uint32_t e1, uint32_t threads, dg_acc *tot)
{
    dg_acc acc[BM_DG_MAX_THREADS];
    filt_job jb;
    range_init(&jb.rg, e0, e1, threads, acc);
    for (uint32_t i = 0u; i < jb.rg.parts; i++) acc[i].mx[0] = -INFINITY;
    jb.B = basis_of(p->p);
    jb.u = u;
    jb.out = out;
    jb.sensor = sensor;
    jb.nc = p->n_comp;
    jb.sc = p->sensor_comp;
    memset(jb.sig, 0, sizeof jb.sig);
    filter_sigma(p, jb.sig);
    if (e1 > e0) dg_run(filt_part, &jb, jb.rg.parts);
    acc_merge(tot, acc, jb.rg.parts);
}

static bm_status filt_args(uint32_t n_elem, const float *u, const float *out,
                           const float *sensor, const bm_dg_filter_params *p)
{
    CHK(bm_dg_filter_params_check(p));
    if (n_elem > BM_DG_MAX_ELEMS) return BM_ERR_RANGE;
    if (!entries_ok(n_elem, p->n_comp, p->p)) return BM_ERR_RANGE;
    if (n_elem == 0u) return BM_OK;
    if (u == NULL || out == NULL) return BM_ERR_ARG;
    const size_t fb = (size_t)n_elem * p->n_comp * nodes_of(p->p) * 4u;
    void *outs[2] = {(void *)out, (void *)sensor};
    const size_t ol[2] = {fb, sensor != NULL ? (size_t)n_elem * 4u : 0u};
    const int same[2] = {0, -1};
    const void *ins[1] = {u};
    const size_t il[1] = {fb};
    if (alias_bad(outs, ol, same, 2, ins, il, 1)) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_cpu_dg_modal_filter_f32(uint32_t n_elem, const float *u,
                                     float *u_out, float *sensor,
                                     const bm_dg_filter_params *params,
                                     bm_dg_info *info)
{
    info_clear(info);
    CHK(filt_args(n_elem, u, u_out, sensor, params));
    if (n_elem == 0u) return BM_OK;
    dg_acc tot;
    acc_clear(&tot, 1u);
    tot.mx[0] = -INFINITY;
    filt_range_run(u, u_out, sensor, params, 0u, n_elem, params->threads,
                   &tot);
    const bm_status st = flags_status(tot.fin, tot.fout);
    if (info != NULL) {
        info->cpu_elems = n_elem;
        info->events = tot.events;
        info->totals[0] = tot.t[0];
        info->totals[1] = tot.t[1];
        info->totals[2] = tot.t[2] / (double)n_elem;
        info->totals[3] = tot.mx[0];
        if (st == BM_OK) return info_finite_status(info);
    }
    return st;
}

// ---------------------------------------------------------------------------
// 2. SIPG operator and Jacobi PCG
// ---------------------------------------------------------------------------

typedef struct sipg_geo {
    const dg_basis *B;
    dg_topo topo;
    float h[3], s[3], area[3];
    float J, lam, pen;
    const float *kappa;
} sipg_geo;

static void sipg_geo_init(sipg_geo *g, const bm_dg_sipg_params *p,
                          const float *kappa)
{
    g->B = basis_of(p->mesh.p);
    topo_init(&g->topo, &p->mesh, p->bc);
    for (int a = 0; a < 3; a++) {
        const double h = (double)p->length[a] / (double)g->topo.ne[a];
        g->h[a] = (float)h;
        g->s[a] = (float)(2.0 / h);
    }
    for (int a = 0; a < 3; a++) {
        const int b = (a + 1) % 3, c = (a + 2) % 3;
        g->area[a] = (float)(0.25 * (double)g->h[b] * (double)g->h[c]);
    }
    g->J = (float)((double)g->h[0] * g->h[1] * g->h[2] / 8.0);
    g->lam = p->lambda;
    const double np1 = (double)p->mesh.p + 1.0;
    g->pen = (float)((double)p->penalty * np1 * np1);
    g->kappa = kappa;
}

// au_e = (A u) restricted to element e.
DG_AI void sipg_elem(const sipg_geo *G, const float *u, uint32_t e,
                     float *au_e, const int NP)
{
    const int NN = NP * NP * NP, P = NP - 1;
    const dg_basis *B = G->B;
    const float *ue = u + (size_t)e * NN;
    const float k = G->kappa[e];
    float out[512], gd[512], t[512];
    const float lj = G->lam * G->J;
    for (int n = 0; n < NN; n++) out[n] = lj * B->W3[n] * ue[n];
    for (int a = 0; a < 3; a++) {
        deriv_axis(B, ue, gd, a, NP);
        for (int n = 0; n < NN; n++) gd[n] *= B->W3[n];
        deriv_axis_t(B, gd, t, a, NP);
        const float coef = k * G->J * G->s[a] * G->s[a];
        for (int n = 0; n < NN; n++) out[n] += coef * t[n];
    }
    uint32_t cx[3];
    elem_xyz(&G->topo, e, cx);
    for (int a = 0; a < 3; a++) {
        const int st = axis_stride(a, NP);
        const float s = G->s[a], ks = k * s;
        for (int side = 0; side < 2; side++) {
            const int64_t nb = neighbor(&G->topo, cx, a, side);
            const float *un = nb >= 0 ? u + (size_t)nb * NN : NULL;
            const float kn = nb >= 0 ? G->kappa[nb] : k;
            const float sigma = G->pen * (kn > k ? kn : k) / G->h[a];
            const float *Dl = B->D[side ? P : 0];
            const float *Dn = B->D[side ? 0 : P];
            for (int t2 = 0; t2 < NP; t2++) {
                for (int t1 = 0; t1 < NP; t1++) {
                    const int base = face_node(a, 0, t1, t2, NP);
                    const float Wf = B->w[t1] * B->w[t2] * G->area[a];
                    float dn_o = 0.0f;
                    for (int m = 0; m < NP; m++) dn_o += Dl[m] * ue[base + m * st];
                    const int end = base + (side ? P : 0) * st;
                    if (nb >= 0) {
                        float dn_n = 0.0f;
                        for (int m = 0; m < NP; m++) {
                            dn_n += Dn[m] * un[base + m * st];
                        }
                        const float uo = ue[end];
                        const float uv = un[base + (side ? 0 : P) * st];
                        const float avg = 0.5f * (ks * dn_o + kn * s * dn_n);
                        const float ju = side ? uo - uv : uv - uo;
                        out[end] += side ? Wf * (sigma * ju - avg)
                                         : Wf * (avg - sigma * ju);
                        const float c = -Wf * 0.5f * ks * ju;
                        for (int m = 0; m < NP; m++) {
                            out[base + m * st] += c * Dl[m];
                        }
                    } else {
                        const float uo = ue[end];
                        out[end] += side ? Wf * (sigma * uo - ks * dn_o)
                                         : Wf * (sigma * uo + ks * dn_o);
                        const float c = side ? -Wf * ks * uo : Wf * ks * uo;
                        for (int m = 0; m < NP; m++) {
                            out[base + m * st] += c * Dl[m];
                        }
                    }
                }
            }
        }
    }
    for (int n = 0; n < NN; n++) au_e[n] = out[n];
}

DG_AI void sipg_diag_elem(const sipg_geo *G, uint32_t e, float *d,
                          const int NP)
{
    const int NN = NP * NP * NP, P = NP - 1;
    const dg_basis *B = G->B;
    const float k = G->kappa[e];
    for (int kk = 0; kk < NP; kk++) {
        for (int j = 0; j < NP; j++) {
            for (int i = 0; i < NP; i++) {
                const int n = (kk * NP + j) * NP + i;
                float v = G->lam * G->J * B->W3[n];
                const float kj = k * G->J;
                v += kj * G->s[0] * G->s[0] * B->w[j] * B->w[kk] * B->DD[i];
                v += kj * G->s[1] * G->s[1] * B->w[i] * B->w[kk] * B->DD[j];
                v += kj * G->s[2] * G->s[2] * B->w[i] * B->w[j] * B->DD[kk];
                d[n] = v;
            }
        }
    }
    (void)NN;
    uint32_t cx[3];
    elem_xyz(&G->topo, e, cx);
    for (int a = 0; a < 3; a++) {
        const int st = axis_stride(a, NP);
        const float ks = k * G->s[a];
        for (int side = 0; side < 2; side++) {
            const int64_t nb = neighbor(&G->topo, cx, a, side);
            const float kn = nb >= 0 ? G->kappa[nb] : k;
            const float sigma = G->pen * (kn > k ? kn : k) / G->h[a];
            const float dee = side ? -B->D[P][P] : B->D[0][0];
            const float mul = nb >= 0 ? 1.0f : 2.0f;
            for (int t2 = 0; t2 < NP; t2++) {
                for (int t1 = 0; t1 < NP; t1++) {
                    const int end = face_node(a, 0, t1, t2, NP) +
                                    (side ? P : 0) * st;
                    const float Wf = B->w[t1] * B->w[t2] * G->area[a];
                    d[end] += Wf * (sigma + mul * ks * dee);
                }
            }
        }
    }
}

enum {
    PH_CHECK = 0, // inputs, diagonal, |M f|^2
    PH_APPLY,     // q = A p, p . q
    PH_INIT,      // r = M f - A u, z = r / d, p = z, r.r, r.z
    PH_UPDATE,    // u += alpha p, r -= alpha q, r.r, r.z
    PH_DIR,       // p = r / d + beta p
    PH_FINAL,     // u finite, u . M f
    PH_ZERO       // u = 0
};

typedef struct sipg_job {
    dg_range rg;
    sipg_geo G;
    const float *f;
    float *u, *r, *p, *q, *d;
    float alpha, beta;
    int phase;
} sipg_job;

DG_AI void sipg_elems(const sipg_job *jb, uint32_t e0, uint32_t e1,
                      dg_acc *acc, const int NP)
{
    const int NN = NP * NP * NP;
    const sipg_geo *G = &jb->G;
    const dg_basis *B = G->B;
    const float jw = G->J;
    double t0 = 0.0, t1 = 0.0, t2 = 0.0;
    uint32_t fi = 0u, fo = 0u;
    float tmp[512];
    for (uint32_t e = e0; e < e1; e++) {
        const size_t off = (size_t)e * NN;
        const float *fe = jb->f + off;
        float *ue = jb->u + off;
        switch (jb->phase) {
        case PH_CHECK: {
            fi |= val_flags(G->kappa[e], BM_DG_MIN_COEF, BM_DG_MAX_COEF);
            for (int n = 0; n < NN; n++) {
                fi |= abs_flags(fe[n], BM_DG_MAX_ABS);
                fi |= abs_flags(ue[n], BM_DG_MAX_ABS);
            }
            break;
        }
        case PH_APPLY: {
            sipg_elem(G, jb->p, e, jb->q + off, NP);
            const float *pe = jb->p + off, *qe = jb->q + off;
            for (int n = 0; n < NN; n++) t0 += (double)pe[n] * (double)qe[n];
            break;
        }
        case PH_INIT: {
            float *de = jb->d + off;
            sipg_diag_elem(G, e, de, NP);
            sipg_elem(G, jb->u, e, tmp, NP);
            float *re = jb->r + off, *pe = jb->p + off;
            for (int n = 0; n < NN; n++) {
                const float dv = de[n];
                if (!fin(dv)) {
                    fo |= F_NF;
                } else if (!(dv > 0.0f)) {
                    fo |= F_RG;
                }
                const float b = jw * B->W3[n] * fe[n];
                const float rv = b - tmp[n];
                re[n] = rv;
                pe[n] = rv / dv;
                fo |= out_flags(b) | out_flags(rv);
                t0 += (double)b * (double)b;
                t1 += (double)rv * (double)rv;
                t2 += (double)rv * (double)rv / (double)dv;
            }
            break;
        }
        case PH_UPDATE: {
            float *re = jb->r + off;
            const float *pe = jb->p + off, *qe = jb->q + off,
                        *de = jb->d + off;
            const float al = jb->alpha;
            for (int n = 0; n < NN; n++) {
                ue[n] += al * pe[n];
                const float rv = re[n] - al * qe[n];
                re[n] = rv;
                t1 += (double)rv * (double)rv;
                t2 += (double)rv * (double)rv / (double)de[n];
            }
            break;
        }
        case PH_DIR: {
            const float *re = jb->r + off, *de = jb->d + off;
            float *pe = jb->p + off;
            const float be = jb->beta;
            for (int n = 0; n < NN; n++) pe[n] = re[n] / de[n] + be * pe[n];
            break;
        }
        case PH_FINAL: {
            for (int n = 0; n < NN; n++) {
                fo |= out_flags(ue[n]);
                t2 += (double)ue[n] * (double)(jw * B->W3[n] * fe[n]);
            }
            break;
        }
        default:
            for (int n = 0; n < NN; n++) ue[n] = 0.0f;
            break;
        }
    }
    acc->fin |= fi;
    acc->fout |= fo;
    acc->t[0] += t0;
    acc->t[1] += t1;
    acc->t[2] += t2;
}

DG_DEF_NP_SPEC(sipg, sipg_job, sipg_elems)

static void sipg_part(void *ctx, uint32_t t)
{
    const sipg_job *jb = (const sipg_job *)ctx;
    uint32_t a, b;
    range_part(&jb->rg, t, &a, &b);
    NP_CALL_SPEC(jb->G.B->np1, sipg, jb, a, b, &jb->rg.acc[t])
}

static void sipg_pass(sipg_job *jb, int phase, dg_acc *tot)
{
    dg_acc acc[BM_DG_MAX_THREADS];
    jb->phase = phase;
    jb->rg.acc = acc;
    acc_clear(acc, jb->rg.parts);
    dg_run(sipg_part, jb, jb->rg.parts);
    acc_clear(tot, 1u);
    acc_merge(tot, acc, jb->rg.parts);
}

static bm_status sipg_args(const float *kappa, const float *f, const float *u,
                           const float *out, const bm_dg_sipg_params *p,
                           int solve)
{
    CHK(bm_dg_sipg_params_check(p));
    if (kappa == NULL || f == NULL || u == NULL) return BM_ERR_ARG;
    const size_t ne = elems_of(&p->mesh);
    const size_t vb = ne * nodes_of(p->mesh.p) * 4u;
    if (solve) {
        void *outs[1] = {(void *)u};
        const size_t ol[1] = {vb};
        const void *ins[2] = {kappa, f};
        const size_t il[2] = {ne * 4u, vb};
        if (alias_bad(outs, ol, NULL, 1, ins, il, 2)) return BM_ERR_ARG;
    } else {
        if (out == NULL) return BM_ERR_ARG;
        void *outs[1] = {(void *)out};
        const size_t ol[1] = {vb};
        const void *ins[2] = {kappa, u};
        const size_t il[2] = {ne * 4u, vb};
        if (alias_bad(outs, ol, NULL, 1, ins, il, 2)) return BM_ERR_ARG;
    }
    return BM_OK;
}

typedef struct sipg_apply_job {
    dg_range rg;
    sipg_geo G;
    const float *u;
    float *au;
} sipg_apply_job;

DG_AI void sipg_apply_elems(const sipg_apply_job *jb, uint32_t e0, uint32_t e1,
                            dg_acc *acc, const int NP)
{
    const int NN = NP * NP * NP;
    uint32_t fi = 0u, fo = 0u;
    for (uint32_t e = e0; e < e1; e++) {
        const float *ue = jb->u + (size_t)e * NN;
        fi |= val_flags(jb->G.kappa[e], BM_DG_MIN_COEF, BM_DG_MAX_COEF);
        for (int n = 0; n < NN; n++) fi |= abs_flags(ue[n], BM_DG_MAX_ABS);
        float *ae = jb->au + (size_t)e * NN;
        sipg_elem(&jb->G, jb->u, e, ae, NP);
        for (int n = 0; n < NN; n++) fo |= out_flags(ae[n]);
    }
    acc->fin |= fi;
    acc->fout |= fo;
}

DG_DEF_NP_SPEC(sipg_apply, sipg_apply_job, sipg_apply_elems)

static void sipg_apply_part(void *ctx, uint32_t t)
{
    const sipg_apply_job *jb = (const sipg_apply_job *)ctx;
    uint32_t a, b;
    range_part(&jb->rg, t, &a, &b);
    NP_CALL_SPEC(jb->G.B->np1, sipg_apply, jb, a, b, &jb->rg.acc[t])
}

bm_status bm_cpu_dg_sipg_apply_f32(const float *kappa, const float *u,
                                   float *au, const bm_dg_sipg_params *params)
{
    CHK(sipg_args(kappa, u, u, au, params, 0));
    const uint32_t ne = (uint32_t)elems_of(&params->mesh);
    dg_acc acc[BM_DG_MAX_THREADS];
    sipg_apply_job jb;
    range_init(&jb.rg, 0u, ne, params->threads, acc);
    sipg_geo_init(&jb.G, params, kappa);
    jb.u = u;
    jb.au = au;
    dg_run(sipg_apply_part, &jb, jb.rg.parts);
    dg_acc tot;
    acc_clear(&tot, 1u);
    acc_merge(&tot, acc, jb.rg.parts);
    return flags_status(tot.fin, tot.fout);
}

bm_status bm_cpu_dg_sipg_solve_f32(const float *kappa, const float *f,
                                   float *u, const bm_dg_sipg_params *params,
                                   bm_dg_info *info)
{
    info_clear(info);
    CHK(sipg_args(kappa, f, u, NULL, params, 1));
    const uint32_t ne = (uint32_t)elems_of(&params->mesh);
    const size_t nv = (size_t)ne * nodes_of(params->mesh.p);
    sipg_job jb;
    memset(&jb, 0, sizeof jb);
    dg_acc init_acc[BM_DG_MAX_THREADS];
    range_init(&jb.rg, 0u, ne, params->threads, init_acc);
    sipg_geo_init(&jb.G, params, kappa);
    jb.f = f;
    jb.u = u;
    dg_acc tot;
    sipg_pass(&jb, PH_CHECK, &tot);
    if (tot.fin != 0u) return flag_status(tot.fin);

    int slot = -1;
    float *scr = (float *)scratch_borrow(nv * 4u * sizeof(float), &slot);
    if (scr == NULL) return BM_ERR_MEMORY;
    jb.r = scr;
    jb.p = scr + nv;
    jb.q = scr + 2u * nv;
    jb.d = scr + 3u * nv;

    sipg_pass(&jb, PH_INIT, &tot);
    uint32_t fl = tot.fout;
    const double bb = tot.t[0];
    double rr = tot.t[1], rz = tot.t[2];
    const double tol2 = (double)params->tol * (double)params->tol;
    uint32_t it = 0u;
    int conv = 0;
    if (fl == 0u && !(isfinite(bb) && isfinite(rr) && isfinite(rz))) {
        fl |= F_NF;
    }
    if (fl == 0u && bb == 0.0) {
        sipg_pass(&jb, PH_ZERO, &tot);
        rr = 0.0;
        conv = 1;
    } else if (fl == 0u) {
        conv = rz == 0.0 || (params->tol > 0.0f && rr <= tol2 * bb);
        while (!conv && it < params->max_iters) {
            sipg_pass(&jb, PH_APPLY, &tot);
            const double pq = tot.t[0];
            if (!(pq > 0.0)) {
                fl |= isfinite(pq) ? F_RG : F_NF;
                break;
            }
            jb.alpha = (float)(rz / pq);
            sipg_pass(&jb, PH_UPDATE, &tot);
            it++;
            rr = tot.t[1];
            const double rz_new = tot.t[2];
            if (!isfinite(rr) || !isfinite(rz_new) || !fin(jb.alpha)) {
                fl |= F_NF;
                break;
            }
            if (rz_new == 0.0 || (params->tol > 0.0f && rr <= tol2 * bb)) {
                conv = 1;
                break;
            }
            jb.beta = (float)(rz_new / rz);
            rz = rz_new;
            sipg_pass(&jb, PH_DIR, &tot);
        }
    }
    double ub = 0.0;
    if (fl == 0u) {
        sipg_pass(&jb, PH_FINAL, &tot);
        fl |= tot.fout;
        ub = tot.t[2];
    }
    scratch_release(slot, scr);
    const bm_status st = flag_status(fl);
    if (info != NULL) {
        info->cpu_elems = ne;
        info->iterations = it;
        info->events = conv ? 1u : 0u;
        info->residual = bb > 0.0 ? (float)sqrt(rr / bb) : 0.0f;
        info->totals[0] = bb;
        info->totals[1] = rr;
        info->totals[2] = ub;
        if (st == BM_OK) return info_finite_status(info);
    }
    return st;
}

// ---------------------------------------------------------------------------
// Shared face geometry for the hyperbolic operators
// ---------------------------------------------------------------------------

// The face-node scaled normal N (oriented +xi_a) shared by the element
// pair: the mean of both elements' J a^a, lower element first, so both sides
// see the same bits.
static inline void face_normal(const float *gl, const float *gr, int a,
                               size_t nn, int nl, int nr, float *N)
{
    for (int b = 0; b < 3; b++) {
        N[b] = 0.5f * (gl[(size_t)(3 * a + b) * nn + nl] +
                       gr[(size_t)(3 * a + b) * nn + nr]);
    }
}

// ---------------------------------------------------------------------------
// 3. Acoustics
// ---------------------------------------------------------------------------

// rk4a, rk4b of Carpenter and Kennedy (1994), five stages, fourth order.
static const double g_rk4a[5] = {
    0.0, -567301805773.0 / 1357537059087.0,
    -2404267990393.0 / 2016746695238.0, -3550918686646.0 / 2091501179385.0,
    -1275806237668.0 / 842570457699.0};
static const double g_rk4b[5] = {
    1432997174477.0 / 9575080441755.0, 5161836677717.0 / 13612068292357.0,
    1720146321549.0 / 2090206949498.0, 3134564353537.0 / 4481467310338.0,
    2277821191437.0 / 14882151754819.0};

enum { AC_RHS = 0, AC_STAGE, AC_CHECK, AC_ENERGY };

typedef struct ac_job {
    dg_range rg;
    const dg_basis *B;
    dg_topo topo;
    int bc[3], upwind;
    const float *q, *mat, *geom;
    float *rhs;      // AC_RHS
    float *res, *qn; // AC_STAGE: res = a res + dt L, qn = q + b res
    float ra, rb, dt;
    int mode;
} ac_job;

// Exact Riemann (upwind) or central face state along n from the left
// state (pl, vl) and right state (pr, vr).
static inline void ac_riemann(int upwind, float pl, float vl, float zl,
                              float pr, float vr, float zr, float *ps,
                              float *vs)
{
    if (upwind) {
        const float iz = 1.0f / (zl + zr);
        *ps = (zr * pl + zl * pr + zl * zr * (vl - vr)) * iz;
        *vs = (zl * vl + zr * vr + pl - pr) * iz;
    } else {
        *ps = 0.5f * (pl + pr);
        *vs = 0.5f * (vl + vr);
    }
}

DG_AI void ac_elem(const ac_job *jb, uint32_t e, float L[4][512],
                   float *invj, uint32_t *fi, double *en, const int NP)
{
    const int NN = NP * NP * NP, P = NP - 1;
    const dg_basis *B = jb->B;
    const float *g = jb->geom + (size_t)e * BM_DG_GEOM_ROWS * NN;
    const float *qe = jb->q + (size_t)e * 4u * NN;
    const float rho = jb->mat[2u * e], cs = jb->mat[2u * e + 1u];
    uint32_t f = geom_flags(g, invj, NP);
    f |= val_flags(rho, BM_DG_MIN_COEF, BM_DG_MAX_COEF);
    f |= val_flags(cs, BM_DG_MIN_COEF, BM_DG_MAX_COEF);
    for (int n = 0; n < 4 * NN; n++) f |= abs_flags(qe[n], BM_DG_MAX_ABS);
    *fi |= f;
    const float K = rho * cs * cs, Z = rho * cs, ir = 1.0f / rho;
    const float *pp = qe, *vx = qe + NN, *vy = qe + 2 * NN, *vz = qe + 3 * NN;
    if (en != NULL) {
        const double iK = 1.0 / ((double)rho * (double)cs * (double)cs);
        double s = 0.0;
        for (int n = 0; n < NN; n++) {
            const double jw = (double)g[9 * NN + n] * (double)B->W3[n];
            const double v2 = (double)vx[n] * vx[n] + (double)vy[n] * vy[n] +
                              (double)vz[n] * vz[n];
            s += jw * ((double)pp[n] * pp[n] * iK + (double)rho * v2);
        }
        *en += 0.5 * s;
    }
    float F[3][512], out[512];
    for (int a = 0; a < 3; a++) {
        const float *j0 = g + (3 * a) * NN, *j1 = g + (3 * a + 1) * NN,
                    *j2 = g + (3 * a + 2) * NN;
        for (int n = 0; n < NN; n++) {
            F[a][n] = K * (j0[n] * vx[n] + j1[n] * vy[n] + j2[n] * vz[n]);
        }
    }
    deriv_sum3(B, F[0], F[1], F[2], out, NP);
    for (int n = 0; n < NN; n++) L[0][n] = -out[n];
    for (int c = 0; c < 3; c++) {
        for (int a = 0; a < 3; a++) {
            const float *jc = g + (3 * a + c) * NN;
            for (int n = 0; n < NN; n++) F[a][n] = pp[n] * ir * jc[n];
        }
        deriv_sum3(B, F[0], F[1], F[2], out, NP);
        for (int n = 0; n < NN; n++) L[1 + c][n] = -out[n];
    }
    uint32_t cx[3];
    elem_xyz(&jb->topo, e, cx);
    const float iw = 1.0f / B->w[0];
    for (int a = 0; a < 3; a++) {
        for (int side = 0; side < 2; side++) {
            const int64_t nb = neighbor(&jb->topo, cx, a, side);
            if (nb < 0 && jb->bc[a] == BM_DG_BC_PERIODIC) continue;
            const float *gn =
                nb >= 0 ? jb->geom + (size_t)nb * BM_DG_GEOM_ROWS * NN : g;
            const float *qn = nb >= 0 ? jb->q + (size_t)nb * 4u * NN : qe;
            const float Zn = nb >= 0 ? jb->mat[2u * nb] * jb->mat[2u * nb + 1u]
                                     : Z;
            for (int t2 = 0; t2 < NP; t2++) {
                for (int t1 = 0; t1 < NP; t1++) {
                    const int no = face_node(a, side ? P : 0, t1, t2, NP);
                    float N[3];
                    float pl, vnl, zl, pr, vnr, zr, ps, vs;
                    const float po = pp[no];
                    const float vo[3] = {vx[no], vy[no], vz[no]};
                    float nh[3], sgn;
                    if (nb >= 0) {
                        const int nn_ = face_node(a, side ? 0 : P, t1, t2, NP);
                        if (side) {
                            face_normal(g, gn, a, (size_t)NN, no, nn_, N);
                        } else {
                            face_normal(gn, g, a, (size_t)NN, nn_, no, N);
                        }
                        const float sm =
                            sqrtf(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
                        if (!(sm > 0.0f)) continue;
                        for (int b = 0; b < 3; b++) nh[b] = N[b] / sm;
                        const float pn = qn[nn_];
                        const float vn3 = qn[NN + nn_] * nh[0] +
                                          qn[2 * NN + nn_] * nh[1] +
                                          qn[3 * NN + nn_] * nh[2];
                        const float vo3 =
                            vo[0] * nh[0] + vo[1] * nh[1] + vo[2] * nh[2];
                        if (side) {
                            pl = po, vnl = vo3, zl = Z;
                            pr = pn, vnr = vn3, zr = Zn;
                        } else {
                            pl = pn, vnl = vn3, zl = Zn;
                            pr = po, vnr = vo3, zr = Z;
                        }
                        ac_riemann(jb->upwind, pl, vnl, zl, pr, vnr, zr, &ps,
                                   &vs);
                        sgn = side ? 1.0f : -1.0f;
                        const float fac = sm * iw;
                        const float vout = sgn * vs, vown = sgn * vo3;
                        L[0][no] -= fac * K * (vout - vown);
                        const float dp = fac * ir * (ps - po) * sgn;
                        for (int b = 0; b < 3; b++) L[1 + b][no] -= dp * nh[b];
                    } else {
                        sgn = side ? 1.0f : -1.0f;
                        for (int b = 0; b < 3; b++) {
                            N[b] = sgn * g[(3 * a + b) * NN + no];
                        }
                        const float sm =
                            sqrtf(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
                        if (!(sm > 0.0f)) continue;
                        for (int b = 0; b < 3; b++) nh[b] = N[b] / sm;
                        const float vo3 =
                            vo[0] * nh[0] + vo[1] * nh[1] + vo[2] * nh[2];
                        int up = jb->upwind;
                        if (jb->bc[a] == BM_DG_BC_FREE) {
                            pr = -po, vnr = vo3;
                        } else if (jb->bc[a] == BM_DG_BC_RIGID) {
                            pr = po, vnr = -vo3;
                        } else {
                            pr = 0.0f, vnr = 0.0f, up = 1;
                        }
                        ac_riemann(up, po, vo3, Z, pr, vnr, Z, &ps, &vs);
                        const float fac = sm * iw;
                        L[0][no] -= fac * K * (vs - vo3);
                        const float dp = fac * ir * (ps - po);
                        for (int b = 0; b < 3; b++) L[1 + b][no] -= dp * nh[b];
                    }
                }
            }
        }
    }
    for (int c = 0; c < 4; c++) {
        for (int n = 0; n < NN; n++) L[c][n] *= invj[n];
    }
}

DG_AI void ac_elems(const ac_job *jb, uint32_t e0, uint32_t e1, dg_acc *acc,
                    const int NP)
{
    const int NN = NP * NP * NP;
    const dg_basis *B = jb->B;
    float L[4][512], invj[512];
    uint32_t fi = 0u, fo = 0u;
    double en = 0.0, rate = 0.0;
    for (uint32_t e = e0; e < e1; e++) {
        const size_t off = (size_t)e * 4u * NN;
        if (jb->mode == AC_CHECK || jb->mode == AC_ENERGY) {
            const float *g = jb->geom + (size_t)e * BM_DG_GEOM_ROWS * NN;
            const float *qe = jb->q + off;
            const float rho = jb->mat[2u * e], cs = jb->mat[2u * e + 1u];
            uint32_t f = 0u;
            if (jb->mode == AC_CHECK) {
                f |= geom_flags(g, invj, NP);
                f |= val_flags(rho, BM_DG_MIN_COEF, BM_DG_MAX_COEF);
                f |= val_flags(cs, BM_DG_MIN_COEF, BM_DG_MAX_COEF);
                for (int n = 0; n < 4 * NN; n++) {
                    f |= abs_flags(qe[n], BM_DG_MAX_ABS);
                }
                fi |= f;
            } else {
                for (int n = 0; n < 4 * NN; n++) fo |= out_flags(qe[n]);
            }
            const double iK = 1.0 / ((double)rho * (double)cs * (double)cs);
            double s = 0.0;
            for (int n = 0; n < NN; n++) {
                const double jw = (double)g[9 * NN + n] * (double)B->W3[n];
                const double v2 = (double)qe[NN + n] * qe[NN + n] +
                                  (double)qe[2 * NN + n] * qe[2 * NN + n] +
                                  (double)qe[3 * NN + n] * qe[3 * NN + n];
                s += jw * ((double)qe[n] * qe[n] * iK + (double)rho * v2);
            }
            en += 0.5 * s;
            continue;
        }
        uint32_t fe = 0u;
        ac_elem(jb, e, L, invj, &fe, jb->mode == AC_RHS ? &en : NULL, NP);
        if (jb->mode == AC_RHS) {
            fi |= fe;
            const float *g = jb->geom + (size_t)e * BM_DG_GEOM_ROWS * NN;
            const float *qe = jb->q + off;
            const float rho = jb->mat[2u * e], cs = jb->mat[2u * e + 1u];
            const double iK = 1.0 / ((double)rho * (double)cs * (double)cs);
            float *re = jb->rhs + off;
            for (int n = 0; n < NN; n++) {
                const double jw = (double)g[9 * NN + n] * (double)B->W3[n];
                double s = (double)qe[n] * L[0][n] * iK;
                for (int c = 1; c < 4; c++) {
                    s += (double)rho * qe[c * NN + n] * L[c][n];
                }
                rate += jw * s;
            }
            for (int c = 0; c < 4; c++) {
                for (int n = 0; n < NN; n++) {
                    re[c * NN + n] = L[c][n];
                    fo |= out_flags(L[c][n]);
                }
            }
        } else {
            const float *qe = jb->q + off;
            float *rs = jb->res + off, *qo = jb->qn + off;
            for (int c = 0; c < 4; c++) {
                for (int n = 0; n < NN; n++) {
                    const int i = c * NN + n;
                    const float r = jb->ra * rs[i] + jb->dt * L[c][n];
                    rs[i] = r;
                    const float x = qe[i] + jb->rb * r;
                    qo[i] = x;
                    fo |= abs_flags(x, BM_DG_MAX_ABS);
                }
            }
        }
    }
    acc->fin |= fi;
    acc->fout |= fo;
    acc->t[0] += en;
    acc->t[1] += rate;
}

DG_DEF_NP_SPEC(ac, ac_job, ac_elems)

static void ac_part(void *ctx, uint32_t t)
{
    const ac_job *jb = (const ac_job *)ctx;
    uint32_t a, b;
    range_part(&jb->rg, t, &a, &b);
    NP_CALL_SPEC(jb->B->np1, ac, jb, a, b, &jb->rg.acc[t])
}

static void ac_job_init(ac_job *jb, const bm_dg_acoustic_params *p,
                        const float *q, const float *mat, const float *geom)
{
    memset(jb, 0, sizeof *jb);
    jb->B = basis_of(p->mesh.p);
    topo_init(&jb->topo, &p->mesh, p->bc);
    for (int a = 0; a < 3; a++) jb->bc[a] = (int)p->bc[a];
    jb->upwind = p->flux == BM_DG_FLUX_UPWIND;
    jb->q = q;
    jb->mat = mat;
    jb->geom = geom;
}

static void ac_pass(ac_job *jb, int mode, uint32_t e0, uint32_t e1,
                    uint32_t threads, dg_acc *tot)
{
    dg_acc acc[BM_DG_MAX_THREADS];
    range_init(&jb->rg, e0, e1, threads, acc);
    jb->mode = mode;
    if (e1 > e0) dg_run(ac_part, jb, jb->rg.parts);
    acc_merge(tot, acc, jb->rg.parts);
}

static bm_status ac_args(const float *q, const float *mat, const float *geom,
                         const float *rhs, const bm_dg_acoustic_params *p,
                         int rhs_call)
{
    CHK(acoustic_check(p, rhs_call));
    if (!entries_ok(elems_of(&p->mesh), BM_DG_GEOM_ROWS, p->mesh.p)) {
        return BM_ERR_RANGE;
    }
    if (q == NULL || mat == NULL || geom == NULL) return BM_ERR_ARG;
    if (rhs_call && rhs == NULL) return BM_ERR_ARG;
    const size_t ne = elems_of(&p->mesh), nn = nodes_of(p->mesh.p);
    const size_t qb = ne * 4u * nn * 4u;
    void *outs[1] = {rhs_call ? (void *)rhs : (void *)q};
    const size_t ol[1] = {qb};
    const void *ins[3] = {rhs_call ? q : NULL, mat, geom};
    const size_t il[3] = {qb, ne * 8u, ne * BM_DG_GEOM_ROWS * nn * 4u};
    if (alias_bad(outs, ol, NULL, 1, ins, il, 3)) return BM_ERR_ARG;
    return BM_OK;
}

bm_status bm_cpu_dg_acoustic_rhs_f32(const float *q, const float *material,
                                     const float *geom, float *rhs,
                                     const bm_dg_acoustic_params *params,
                                     bm_dg_info *info)
{
    info_clear(info);
    CHK(ac_args(q, material, geom, rhs, params, 1));
    const uint32_t ne = (uint32_t)elems_of(&params->mesh);
    ac_job jb;
    ac_job_init(&jb, params, q, material, geom);
    jb.rhs = rhs;
    dg_acc tot;
    acc_clear(&tot, 1u);
    ac_pass(&jb, AC_RHS, 0u, ne, params->threads, &tot);
    const bm_status st = flags_status(tot.fin, tot.fout);
    if (info != NULL) {
        info->cpu_elems = ne;
        info->totals[0] = tot.t[0];
        info->totals[1] = tot.t[1];
        if (st == BM_OK) return info_finite_status(info);
    }
    return st;
}

bm_status bm_cpu_dg_acoustic_step_f32(float *q, const float *material,
                                      const float *geom,
                                      const bm_dg_acoustic_params *params,
                                      bm_dg_info *info)
{
    info_clear(info);
    CHK(ac_args(q, material, geom, NULL, params, 0));
    const uint32_t ne = (uint32_t)elems_of(&params->mesh);
    const size_t nq = (size_t)ne * 4u * nodes_of(params->mesh.p);
    ac_job jb;
    ac_job_init(&jb, params, q, material, geom);
    dg_acc tot;
    acc_clear(&tot, 1u);
    ac_pass(&jb, AC_CHECK, 0u, ne, params->threads, &tot);
    if (tot.fin != 0u) return flag_status(tot.fin);
    const double e_before = tot.t[0];
    int slot = -1;
    float *scr = (float *)scratch_borrow(nq * 2u * sizeof(float), &slot);
    if (scr == NULL) return BM_ERR_MEMORY;
    float *res = scr, *alt = scr + nq;
    memset(res, 0, nq * sizeof(float));
    float *cur = q, *nxt = alt;
    uint32_t fl = 0u, steps = 0u;
    jb.res = res;
    jb.dt = params->dt;
    for (uint32_t s = 0u; s < params->n_steps && fl == 0u; s++) {
        for (int k = 0; k < 5 && fl == 0u; k++) {
            jb.q = cur;
            jb.qn = nxt;
            jb.ra = (float)g_rk4a[k];
            jb.rb = (float)g_rk4b[k];
            acc_clear(&tot, 1u);
            ac_pass(&jb, AC_STAGE, 0u, ne, params->threads, &tot);
            fl |= tot.fout;
            float *t = cur;
            cur = nxt;
            nxt = t;
        }
        if (fl == 0u) steps++;
    }
    double e_after = 0.0;
    if (fl == 0u) {
        if (cur != q) memcpy(q, cur, nq * sizeof(float));
        jb.q = q;
        acc_clear(&tot, 1u);
        ac_pass(&jb, AC_ENERGY, 0u, ne, params->threads, &tot);
        fl |= tot.fout;
        e_after = tot.t[0];
    }
    scratch_release(slot, scr);
    const bm_status st = flag_status(fl);
    if (info != NULL) {
        info->cpu_elems = ne;
        info->iterations = steps;
        info->totals[0] = e_before;
        info->totals[1] = e_after;
        if (st == BM_OK) return info_finite_status(info);
    }
    return st;
}

// ---------------------------------------------------------------------------
// 4. Compressible Euler
// ---------------------------------------------------------------------------

enum { EU_RHS = 0, EU_STAGE, EU_CHECK, EU_FINAL };

typedef struct eu_job {
    dg_range rg;
    const dg_basis *B;
    dg_topo topo;
    int bc[3], pir, hll;
    float gm1, gamma, av_max, s0, skap;
    const float *src, *geom;
    const float *u0;  // EU_STAGE: the step's start state
    float *dst;       // EU_RHS: rhs; EU_STAGE: the stage result
    float ca, cb, dt; // EU_STAGE: dst = ca u0 + cb (src + dt L)
    int mode;
} eu_job;

typedef struct eu_pt {
    float r, v[3], p, x, E, m[3];
} eu_pt;

// Primitive state at one node. Density and pressure must be normal floats
// (the GPU flushes subnormals to zero), so a density below FLT_MIN is out of
// range before 1 / rho can overflow; a non-finite derived value is flagged
// before the pressure test. Callers flag the raw components separately.
static inline uint32_t eu_prim(const float *U, size_t nn, int n, float gm1,
                               int pir, eu_pt *s)
{
    s->r = U[n];
    s->m[0] = U[nn + n];
    s->m[1] = U[2 * nn + n];
    s->m[2] = U[3 * nn + n];
    s->E = U[4 * nn + n];
    if (!(s->r >= FLT_MIN)) {
        s->v[0] = s->v[1] = s->v[2] = 0.0f;
        s->p = 0.0f;
        s->x = 0.0f;
        return F_RG;
    }
    const float ir = 1.0f / s->r;
    for (int b = 0; b < 3; b++) s->v[b] = s->m[b] * ir;
    s->p = gm1 * (s->E - 0.5f * (s->m[0] * s->v[0] + s->m[1] * s->v[1] +
                                 s->m[2] * s->v[2]));
    s->x = pir ? (s->E + s->p) * ir : s->E * ir;
    if (!fin(s->p) || !fin(s->x) || !fin(s->v[0]) || !fin(s->v[1]) ||
        !fin(s->v[2])) {
        return F_NF;
    }
    return s->p >= FLT_MIN ? 0u : F_RG;
}

// Physical flux dotted with the scaled normal N.
static inline void eu_flux_n(const eu_pt *s, const float *N, float *f)
{
    const float vn = s->v[0] * N[0] + s->v[1] * N[1] + s->v[2] * N[2];
    f[0] = s->r * vn;
    for (int b = 0; b < 3; b++) f[1 + b] = s->m[b] * vn + s->p * N[b];
    f[4] = (s->E + s->p) * vn;
}

// Symmetric two-point volume flux along the averaged metric N.
static inline void eu_flux_2pt(const eu_pt *a, const eu_pt *b, const float *N,
                               int pir, float *f)
{
    const float rb = 0.5f * (a->r + b->r), pb = 0.5f * (a->p + b->p);
    float vb[3];
    for (int k = 0; k < 3; k++) vb[k] = 0.5f * (a->v[k] + b->v[k]);
    const float vN = vb[0] * N[0] + vb[1] * N[1] + vb[2] * N[2];
    const float xb = 0.5f * (a->x + b->x);
    const float mf = rb * vN;
    f[0] = mf;
    for (int k = 0; k < 3; k++) f[1 + k] = mf * vb[k] + pb * N[k];
    f[4] = pir ? mf * xb : mf * xb + pb * vN;
}

// Rusanov or HLL flux from left to right along the scaled normal N.
static inline void eu_riemann(const eu_pt *l, const eu_pt *r, const float *N,
                              float gamma, int hll, float *f)
{
    float fl[5], fr[5];
    eu_flux_n(l, N, fl);
    eu_flux_n(r, N, fr);
    const float sm = sqrtf(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
    const float cl = sqrtf(gamma * l->p / l->r) * sm;
    const float cr = sqrtf(gamma * r->p / r->r) * sm;
    const float vl = l->v[0] * N[0] + l->v[1] * N[1] + l->v[2] * N[2];
    const float vr = r->v[0] * N[0] + r->v[1] * N[1] + r->v[2] * N[2];
    const float ul[5] = {l->r, l->m[0], l->m[1], l->m[2], l->E};
    const float ur[5] = {r->r, r->m[0], r->m[1], r->m[2], r->E};
    if (!hll) {
        const float al = fabsf(vl) + cl, ar = fabsf(vr) + cr;
        const float lam = al > ar ? al : ar;
        for (int c = 0; c < 5; c++) {
            f[c] = 0.5f * (fl[c] + fr[c]) - 0.5f * lam * (ur[c] - ul[c]);
        }
        return;
    }
    const float a1 = vl - cl, a2 = vr - cr, b1 = vl + cl, b2 = vr + cr;
    const float sl = a1 < a2 ? a1 : a2, sr = b1 > b2 ? b1 : b2;
    if (sl >= 0.0f) {
        for (int c = 0; c < 5; c++) f[c] = fl[c];
    } else if (sr <= 0.0f) {
        for (int c = 0; c < 5; c++) f[c] = fr[c];
    } else {
        const float id = 1.0f / (sr - sl);
        for (int c = 0; c < 5; c++) {
            f[c] = (sr * fl[c] - sl * fr[c] + sl * sr * (ur[c] - ul[c])) * id;
        }
    }
}

static inline float eu_eps(float s, float av_max, float s0, float kap)
{
    if (av_max == 0.0f) return 0.0f;
    if (s <= s0 - kap) return 0.0f;
    if (s >= s0 + kap) return av_max;
    const double x = DG_PI * ((double)s - s0) / (2.0 * (double)kap);
    return (float)(0.5 * (double)av_max * (1.0 + sin(x)));
}

typedef struct eu_out {
    uint32_t fs, fo; // state flags, computed-value flags
    float eps;
} eu_out;

DG_AI void eu_elem(const eu_job *jb, uint32_t e, float L[5][512],
                   float *invj, eu_pt *S, eu_out *o, const int NP)
{
    const int NN = NP * NP * NP, P = NP - 1;
    const size_t nn = (size_t)NN;
    const dg_basis *B = jb->B;
    const float *g = jb->geom + (size_t)e * BM_DG_GEOM_ROWS * NN;
    const float *U = jb->src + (size_t)e * 5u * NN;
    uint32_t fs = geom_flags(g, invj, NP), fo = 0u;
    for (int n = 0; n < 5 * NN; n++) fs |= abs_flags(U[n], BM_DG_MAX_ABS);
    for (int n = 0; n < NN; n++) {
        fs |= eu_prim(U, nn, n, jb->gm1, jb->pir, &S[n]);
    }
    for (int c = 0; c < 5; c++) {
        for (int n = 0; n < NN; n++) L[c][n] = 0.0f;
    }
    for (int a = 0; a < 3; a++) {
        const int st = axis_stride(a, NP);
        const float *ja = g + (size_t)(3 * a) * nn;
        for (int t2 = 0; t2 < NP; t2++) {
            for (int t1 = 0; t1 < NP; t1++) {
                const int base = face_node(a, 0, t1, t2, NP);
                for (int i = 0; i < NP; i++) {
                    const int ni = base + i * st;
                    for (int m = i; m < NP; m++) {
                        const int nm = base + m * st;
                        float N[3], f[5];
                        for (int b = 0; b < 3; b++) {
                            N[b] = 0.5f * (ja[(size_t)b * nn + ni] +
                                           ja[(size_t)b * nn + nm]);
                        }
                        eu_flux_2pt(&S[ni], &S[nm], N, jb->pir, f);
                        const float di = 2.0f * B->D[i][m];
                        for (int c = 0; c < 5; c++) L[c][ni] -= di * f[c];
                        if (m != i) {
                            const float dm = 2.0f * B->D[m][i];
                            for (int c = 0; c < 5; c++) L[c][nm] -= dm * f[c];
                        }
                    }
                }
            }
        }
    }
    uint32_t cx[3];
    elem_xyz(&jb->topo, e, cx);
    const float iw = 1.0f / B->w[0];
    for (int a = 0; a < 3; a++) {
        for (int side = 0; side < 2; side++) {
            const int64_t nb = neighbor(&jb->topo, cx, a, side);
            if (nb < 0 && jb->bc[a] == BM_DG_BC_ABSORBING) continue;
            const float *gn =
                nb >= 0 ? jb->geom + (size_t)nb * BM_DG_GEOM_ROWS * NN : g;
            const float *Un = nb >= 0 ? jb->src + (size_t)nb * 5u * NN : U;
            for (int t2 = 0; t2 < NP; t2++) {
                for (int t1 = 0; t1 < NP; t1++) {
                    const int no = face_node(a, side ? P : 0, t1, t2, NP);
                    const eu_pt *so = &S[no];
                    float N[3], fs_[5], fown[5];
                    if (nb >= 0) {
                        const int nn_ = face_node(a, side ? 0 : P, t1, t2, NP);
                        eu_pt sn;
                        (void)eu_prim(Un, nn, nn_, jb->gm1, jb->pir, &sn);
                        if (side) {
                            face_normal(g, gn, a, nn, no, nn_, N);
                            eu_riemann(so, &sn, N, jb->gamma, jb->hll, fs_);
                        } else {
                            face_normal(gn, g, a, nn, nn_, no, N);
                            eu_riemann(&sn, so, N, jb->gamma, jb->hll, fs_);
                        }
                        eu_flux_n(so, N, fown);
                        const float sg = side ? 1.0f : -1.0f;
                        for (int c = 0; c < 5; c++) {
                            L[c][no] -= iw * sg * (fs_[c] - fown[c]);
                        }
                    } else {
                        const float sg = side ? 1.0f : -1.0f;
                        for (int b = 0; b < 3; b++) {
                            N[b] = sg * g[(size_t)(3 * a + b) * nn + no];
                        }
                        const float n2 = N[0] * N[0] + N[1] * N[1] + N[2] * N[2];
                        if (!(n2 > 0.0f)) continue;
                        eu_pt gh = *so;
                        const float vn =
                            (so->v[0] * N[0] + so->v[1] * N[1] +
                             so->v[2] * N[2]) / n2;
                        for (int b = 0; b < 3; b++) {
                            gh.v[b] = so->v[b] - 2.0f * vn * N[b];
                            gh.m[b] = so->r * gh.v[b];
                        }
                        eu_riemann(so, &gh, N, jb->gamma, jb->hll, fs_);
                        eu_flux_n(so, N, fown);
                        for (int c = 0; c < 5; c++) {
                            L[c][no] -= iw * (fs_[c] - fown[c]);
                        }
                    }
                }
            }
        }
    }
    float eps = 0.0f;
    if (jb->av_max > 0.0f) {
        float hat[512], t[512], w[512];
        modal3(B, 1, U, hat, t, NP);
        double tot = 0.0, high = 0.0;
        for (int n = 0; n < NN; n++) {
            const double h2 = (double)hat[n] * (double)hat[n] * B->gam3[n];
            tot += h2;
            if (B->high[n]) high += h2;
        }
        const float sv = sensor_value(tot, high, &fo);
        if (fin(sv)) eps = eu_eps(sv, jb->av_max, jb->s0, jb->skap);
        if (eps > 0.0f) {
            for (int c = 0; c < 5; c++) {
                for (int n = 0; n < NN; n++) {
                    w[n] = g[9 * NN + n] * U[(size_t)c * nn + n];
                }
                modal3(B, 1, w, hat, t, NP);
                for (int n = 0; n < NN; n++) hat[n] *= -B->lam3[n];
                modal3(B, 0, hat, w, t, NP);
                for (int n = 0; n < NN; n++) L[c][n] += eps * w[n];
            }
        }
    }
    for (int c = 0; c < 5; c++) {
        for (int n = 0; n < NN; n++) L[c][n] *= invj[n];
    }
    o->fs = fs;
    o->fo = fo;
    o->eps = eps;
}

DG_AI void eu_elems(const eu_job *jb, uint32_t e0, uint32_t e1, dg_acc *acc,
                    const int NP)
{
    const int NN = NP * NP * NP;
    const size_t nn = (size_t)NN;
    const dg_basis *B = jb->B;
    float L[5][512], invj[512];
    eu_pt S[512];
    uint32_t fs = 0u, fo = 0u, ev = 0u;
    double t[5] = {0, 0, 0, 0, 0}, emax = 0.0;
    double rmin = INFINITY, pmin = INFINITY;
    for (uint32_t e = e0; e < e1; e++) {
        const size_t off = (size_t)e * 5u * NN;
        const float *g = jb->geom + (size_t)e * BM_DG_GEOM_ROWS * NN;
        if (jb->mode == EU_CHECK || jb->mode == EU_FINAL) {
            const float *U = jb->src + off;
            if (jb->mode == EU_CHECK) fs |= geom_flags(g, invj, NP);
            for (int n = 0; n < 5 * NN; n++) {
                fs |= abs_flags(U[n], BM_DG_MAX_ABS);
            }
            for (int n = 0; n < NN; n++) {
                eu_pt s;
                fs |= eu_prim(U, nn, n, jb->gm1, jb->pir, &s);
                if ((double)s.r < rmin) rmin = (double)s.r;
                if ((double)s.p < pmin) pmin = (double)s.p;
                const double jw = (double)g[9 * NN + n] * (double)B->W3[n];
                for (int c = 0; c < 5; c++) t[c] += jw * U[(size_t)c * nn + n];
            }
            continue;
        }
        eu_out o;
        eu_elem(jb, e, L, invj, S, &o, NP);
        fs |= o.fs;
        fo |= o.fo;
        if (o.eps > 0.0f) ev++;
        if ((double)o.eps > emax) emax = (double)o.eps;
        if (jb->mode == EU_RHS) {
            for (int n = 0; n < NN; n++) {
                if ((double)S[n].r < rmin) rmin = (double)S[n].r;
                if ((double)S[n].p < pmin) pmin = (double)S[n].p;
            }
            float *re = jb->dst + off;
            for (int c = 0; c < 5; c++) {
                for (int n = 0; n < NN; n++) {
                    const float x = L[c][n];
                    re[(size_t)c * nn + n] = x;
                    fo |= out_flags(x);
                    t[c] += (double)g[9 * NN + n] * (double)B->W3[n] * x;
                }
            }
        } else {
            const float *u0 = jb->u0 + off, *sr = jb->src + off;
            float *de = jb->dst + off;
            for (int c = 0; c < 5; c++) {
                for (int n = 0; n < NN; n++) {
                    const size_t i = (size_t)c * nn + n;
                    const float y = sr[i] + jb->dt * L[c][n];
                    const float x = jb->ca == 0.0f ? y : jb->ca * u0[i] + jb->cb * y;
                    de[i] = x;
                    fo |= out_flags(x);
                }
            }
        }
    }
    acc->fin |= fs;
    acc->fout |= fo;
    acc->events += ev;
    for (int c = 0; c < 5; c++) acc->t[c] += t[c];
    if (emax > acc->mx[0]) acc->mx[0] = emax;
    if (rmin < acc->mn[0]) acc->mn[0] = rmin;
    if (pmin < acc->mn[1]) acc->mn[1] = pmin;
}

DG_DEF_NP_SPEC(eu, eu_job, eu_elems)

static void eu_part(void *ctx, uint32_t t)
{
    const eu_job *jb = (const eu_job *)ctx;
    uint32_t a, b;
    range_part(&jb->rg, t, &a, &b);
    NP_CALL_SPEC(jb->B->np1, eu, jb, a, b, &jb->rg.acc[t])
}

static void eu_job_init(eu_job *jb, const bm_dg_euler_params *p,
                        const float *u, const float *geom)
{
    memset(jb, 0, sizeof *jb);
    jb->B = basis_of(p->mesh.p);
    topo_init(&jb->topo, &p->mesh, p->bc);
    for (int a = 0; a < 3; a++) jb->bc[a] = (int)p->bc[a];
    jb->pir = p->split == BM_DG_SPLIT_PIROZZOLI;
    jb->hll = p->flux == BM_DG_FLUX_HLL;
    jb->gamma = p->gamma;
    jb->gm1 = p->gamma - 1.0f;
    jb->av_max = p->av_max;
    jb->s0 = p->sensor_s0;
    jb->skap = p->sensor_kappa;
    jb->src = u;
    jb->geom = geom;
}

static void eu_pass(eu_job *jb, int mode, uint32_t e0, uint32_t e1,
                    uint32_t threads, dg_acc *tot)
{
    dg_acc acc[BM_DG_MAX_THREADS];
    range_init(&jb->rg, e0, e1, threads, acc);
    jb->mode = mode;
    if (e1 > e0) dg_run(eu_part, jb, jb->rg.parts);
    acc_merge(tot, acc, jb->rg.parts);
}

static bm_status eu_args(const float *u, const float *geom, const float *rhs,
                         const bm_dg_euler_params *p, int rhs_call)
{
    CHK(euler_check(p, rhs_call));
    if (!entries_ok(elems_of(&p->mesh), BM_DG_GEOM_ROWS, p->mesh.p)) {
        return BM_ERR_RANGE;
    }
    if (u == NULL || geom == NULL) return BM_ERR_ARG;
    if (rhs_call && rhs == NULL) return BM_ERR_ARG;
    const size_t ne = elems_of(&p->mesh), nn = nodes_of(p->mesh.p);
    const size_t ub = ne * 5u * nn * 4u;
    void *outs[1] = {rhs_call ? (void *)rhs : (void *)u};
    const size_t ol[1] = {ub};
    const void *ins[2] = {rhs_call ? u : NULL, geom};
    const size_t il[2] = {ub, ne * BM_DG_GEOM_ROWS * nn * 4u};
    if (alias_bad(outs, ol, NULL, 1, ins, il, 2)) return BM_ERR_ARG;
    return BM_OK;
}

static void eu_info(bm_dg_info *info, const dg_acc *tot, uint32_t ne)
{
    info->cpu_elems = ne;
    info->events = tot->events;
    for (int c = 0; c < 5; c++) info->totals[c] = tot->t[c];
    info->totals[5] = tot->mn[0];
    info->totals[6] = tot->mn[1];
    info->totals[7] = tot->mx[0];
}

bm_status bm_cpu_dg_euler_rhs_f32(const float *u, const float *geom,
                                  float *rhs, const bm_dg_euler_params *params,
                                  bm_dg_info *info)
{
    info_clear(info);
    CHK(eu_args(u, geom, rhs, params, 1));
    const uint32_t ne = (uint32_t)elems_of(&params->mesh);
    eu_job jb;
    eu_job_init(&jb, params, u, geom);
    jb.dst = rhs;
    dg_acc tot;
    acc_clear(&tot, 1u);
    eu_pass(&jb, EU_RHS, 0u, ne, params->threads, &tot);
    const bm_status st = flags_status(tot.fin, tot.fout);
    if (info != NULL) {
        eu_info(info, &tot, ne);
        if (st == BM_OK) return info_finite_status(info);
    }
    return st;
}

bm_status bm_cpu_dg_euler_step_f32(float *u, const float *geom,
                                   const bm_dg_euler_params *params,
                                   bm_dg_info *info)
{
    info_clear(info);
    CHK(eu_args(u, geom, NULL, params, 0));
    const uint32_t ne = (uint32_t)elems_of(&params->mesh);
    const size_t nq = (size_t)ne * 5u * nodes_of(params->mesh.p);
    eu_job jb;
    eu_job_init(&jb, params, u, geom);
    dg_acc tot;
    acc_clear(&tot, 1u);
    eu_pass(&jb, EU_CHECK, 0u, ne, params->threads, &tot);
    if (tot.fin != 0u) return flag_status(tot.fin);
    int slot = -1;
    float *scr = (float *)scratch_borrow(nq * 2u * sizeof(float), &slot);
    if (scr == NULL) return BM_ERR_MEMORY;
    float *u1 = scr, *u2 = scr + nq;
    const float ca[3] = {0.0f, 0.75f, 1.0f / 3.0f};
    const float cb[3] = {1.0f, 0.25f, 2.0f / 3.0f};
    float *const srcs[3] = {u, u1, u2};
    float *const dsts[3] = {u1, u2, u};
    uint32_t fin_ = 0u, fout = 0u, steps = 0u, ev = 0u;
    double emax = 0.0;
    jb.u0 = u;
    jb.dt = params->dt;
    for (uint32_t s = 0u; s < params->n_steps; s++) {
        for (int k = 0; k < 3; k++) {
            jb.src = srcs[k];
            jb.dst = dsts[k];
            jb.ca = ca[k];
            jb.cb = cb[k];
            acc_clear(&tot, 1u);
            eu_pass(&jb, EU_STAGE, 0u, ne, params->threads, &tot);
            fin_ = tot.fin;
            fout = tot.fout;
            ev = tot.events;
            emax = tot.mx[0];
            if (fin_ != 0u || fout != 0u) break;
        }
        if (fin_ != 0u || fout != 0u) break;
        steps++;
    }
    bm_status st = flags_status(fin_, fout);
    if (st == BM_OK) {
        jb.src = u;
        acc_clear(&tot, 1u);
        eu_pass(&jb, EU_FINAL, 0u, ne, params->threads, &tot);
        st = flag_status(tot.fin);
    }
    scratch_release(slot, scr);
    if (info != NULL) {
        eu_info(info, &tot, ne);
        info->iterations = steps;
        info->events = ev;
        info->totals[7] = emax;
        if (st == BM_OK) return info_finite_status(info);
    }
    return st;
}

// ---------------------------------------------------------------------------
// Library-internal entry points for the whole-machine engine
// ---------------------------------------------------------------------------

#define DG_HIDDEN __attribute__((visibility("hidden")))

// Float basis tables in the GPU's constant layout: D [8][8] at 0, V [8][8]
// at 64, V^-1 [8][8] at 128, w [8] at 192, sum_i' w_i' D[i'][i]^2 [8] at
// 200, Legendre norms 2 / (2 k + 1) [8] at 208; 216 floats in all.
DG_HIDDEN void bm_dg_basis_tables(uint32_t p, float *out)
{
    const dg_basis *B = basis_of(p);
    memset(out, 0, 216u * sizeof(float));
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 8; j++) {
            out[i * 8 + j] = B->D[i][j];
            out[64 + i * 8 + j] = B->V[i][j];
            out[128 + i * 8 + j] = B->Vi[i][j];
        }
        out[192 + i] = B->w[i];
        out[200 + i] = B->DD[i];
        out[208 + i] = (float)(2.0 / (2.0 * i + 1.0));
    }
}

DG_HIDDEN void bm_dg_filter_sigma(const bm_dg_filter_params *p, float *sig)
{
    memset(sig, 0, 8u * sizeof(float));
    filter_sigma(p, sig);
}

// One operator over elements [e0, e1) on the CPU, parameters checked by the
// caller. op 0 volume (a u, b geom, o1 r), 1 filter (a u, o1 u_out, o2
// sensor), 2 acoustic rhs (a q, b material, c geom, o1 rhs), 3 Euler rhs (a
// u, b geom, o1 rhs). flags receives input flags, computed-value flags and
// events; t the range's partial totals (sums, and for the maxima and minima
// of bm_dg_info the range's own extreme; the filter's [2] is a sum of S_e).
DG_HIDDEN void bm_dg_cpu_range(int op, const void *params, const float *a,
                               const float *b, const float *c, float *o1,
                               float *o2, uint32_t e0, uint32_t e1,
                               uint32_t threads, uint32_t *flags, double *t)
{
    dg_acc tot;
    acc_clear(&tot, 1u);
    for (int i = 0; i < 8; i++) t[i] = 0.0;
    switch (op) {
    case 0:
        vol_range_run(a, b, o1, (const bm_dg_volume_params *)params, e0, e1,
                      threads, &tot);
        t[0] = tot.t[0];
        t[1] = tot.mx[0];
        break;
    case 1:
        tot.mx[0] = -INFINITY;
        filt_range_run(a, o1, o2, (const bm_dg_filter_params *)params, e0, e1,
                       threads, &tot);
        for (int i = 0; i < 3; i++) t[i] = tot.t[i];
        t[3] = tot.mx[0];
        break;
    case 2: {
        const bm_dg_acoustic_params *p = (const bm_dg_acoustic_params *)params;
        ac_job jb;
        ac_job_init(&jb, p, a, b, c);
        jb.rhs = o1;
        ac_pass(&jb, AC_RHS, e0, e1, threads, &tot);
        t[0] = tot.t[0];
        t[1] = tot.t[1];
        break;
    }
    default: {
        const bm_dg_euler_params *p = (const bm_dg_euler_params *)params;
        eu_job jb;
        eu_job_init(&jb, p, a, b);
        jb.dst = o1;
        eu_pass(&jb, EU_RHS, e0, e1, threads, &tot);
        for (int i = 0; i < 5; i++) t[i] = tot.t[i];
        t[5] = tot.mn[0];
        t[6] = tot.mn[1];
        t[7] = tot.mx[0];
        break;
    }
    }
    flags[0] = tot.fin;
    flags[1] = tot.fout;
    flags[2] = tot.events;
}
