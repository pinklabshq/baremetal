// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/mpm.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Normal-mode NEON MLS-MPM kernels. Four particles share one pass of the SVD
// (one per vector element); the transfers keep a grid node in one vector.

#define MPM_CPU_SCRATCH_SLOTS 4u
#define MPM_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define MPM_MIN_PARTICLES_PER_THREAD 2048u
#define MPM_MIN_NODES_PER_THREAD 16384u
// A grid-update node costs several times a cleared or scanned one, so a
// thread pays for itself on fewer of them.
#define MPM_MIN_GRID_OP_NODES_PER_THREAD 4096u
#define MPM_SVD_SWEEPS 4
#define MPM_MAX_STRIPS (2u * BM_MPM_MAX_THREADS)

enum { MPM_F_NONFINITE = 1u, MPM_F_RANGE = 2u };

typedef float32x4_t v4;

// ---------------------------------------------------------------------------
// Threads, scratch, and flags
// ---------------------------------------------------------------------------

static pthread_once_t g_mpm_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_mpm_pcores = 1u;

static void detect_mpm_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_MPM_MAX_THREADS) cores = BM_MPM_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_mpm_pcores = cores;
}

static uint32_t mpm_threads(uint32_t requested, uint64_t work, uint64_t per)
{
    pthread_once(&g_mpm_pcores_once, detect_mpm_pcores);
    uint32_t n = requested == 0u ? g_mpm_pcores : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    uint64_t cap = work / per;
    if (cap < 1u) cap = 1u;
    if ((uint64_t)n > cap) n = (uint32_t)cap;
    return n < 1u ? 1u : n;
}

typedef struct mpm_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} mpm_scratch_slot;

static pthread_mutex_t g_mpm_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static mpm_scratch_slot g_mpm_scratch[MPM_CPU_SCRATCH_SLOTS];
static size_t g_mpm_scratch_total = 0u;

static void *scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= MPM_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_mpm_scratch_lock);
        for (uint32_t i = 0u; i < MPM_CPU_SCRATCH_SLOTS; i++) {
            if (!g_mpm_scratch[i].in_use && g_mpm_scratch[i].cap >= bytes) {
                g_mpm_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *p = g_mpm_scratch[i].ptr;
                pthread_mutex_unlock(&g_mpm_scratch_lock);
                return p;
            }
        }
        for (uint32_t i = 0u; i < MPM_CPU_SCRATCH_SLOTS; i++) {
            if (g_mpm_scratch[i].in_use) continue;
            const size_t want = bytes < 262144u ? 262144u : bytes;
            const size_t cur = g_mpm_scratch[i].cap;
            if (g_mpm_scratch_total - cur + want > MPM_CPU_SCRATCH_CAP_BYTES) {
                continue;
            }
            void *np = realloc(g_mpm_scratch[i].ptr, want);
            if (np == NULL) break;
            g_mpm_scratch_total = g_mpm_scratch_total - cur + want;
            g_mpm_scratch[i].ptr = np;
            g_mpm_scratch[i].cap = want;
            g_mpm_scratch[i].in_use = 1;
            *slot_out = (int)i;
            pthread_mutex_unlock(&g_mpm_scratch_lock);
            return np;
        }
        pthread_mutex_unlock(&g_mpm_scratch_lock);
    }
    return malloc(bytes);
}

static void scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_mpm_scratch_lock);
        g_mpm_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_mpm_scratch_lock);
    } else {
        free(ptr);
    }
}

__attribute__((destructor)) static void cpu_mpm_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_mpm_scratch_lock);
    for (uint32_t i = 0u; i < MPM_CPU_SCRATCH_SLOTS; i++) {
        free(g_mpm_scratch[i].ptr);
        g_mpm_scratch[i].ptr = NULL;
        g_mpm_scratch[i].cap = 0u;
        g_mpm_scratch[i].in_use = 0;
    }
    g_mpm_scratch_total = 0u;
    pthread_mutex_unlock(&g_mpm_scratch_lock);
}

static inline bm_status flag_status(uint32_t f)
{
    if (f & MPM_F_NONFINITE) return BM_ERR_NONFINITE;
    if (f & MPM_F_RANGE) return BM_ERR_RANGE;
    return BM_OK;
}

static inline uint32_t val_flags(float x)
{
    const float a = fabsf(x);
    if (!(a <= FLT_MAX)) return MPM_F_NONFINITE;
    return a <= BM_MPM_MAX_ABS ? 0u : MPM_F_RANGE;
}

static inline uint32_t vals_flags(const float *p, uint32_t n)
{
    uint32_t f = 0u;
    for (uint32_t i = 0u; i < n; i++) f |= val_flags(p[i]);
    return f;
}

static inline int mul_ov(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int overlap(const void *a, size_t alen, const void *b,
                          size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x < y + blen && y < x + alen;
}

// An output that overlaps an input is an error unless both are the same
// array (the in-place forms the API names).
static inline int bad_alias(const void *o, size_t ol, const void *i,
                            size_t il, int same_ok)
{
    if (!overlap(o, ol, i, il)) return 0;
    return !(same_ok && o == i && ol == il);
}

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

static inline bm_status in_range(float v, float lo, float hi)
{
    if (!isfinite(v)) return BM_ERR_NONFINITE;
    return (v >= lo && v <= hi) ? BM_OK : BM_ERR_RANGE;
}

#define CHK(expr)                                                              \
    do {                                                                       \
        const bm_status chk_st_ = (expr);                                      \
        if (chk_st_ != BM_OK) return chk_st_;                                  \
    } while (0)

bm_status bm_mpm_material_check(const bm_mpm_material *m)
{
    if (m == NULL) return BM_ERR_ARG;
    if ((int)m->model < (int)BM_MPM_FIXED_COROTATED ||
        (int)m->model > (int)BM_MPM_FLUID) {
        return BM_ERR_ARG;
    }
    if (m->model != BM_MPM_FLUID) {
        CHK(in_range(m->mu, 0.0f, BM_MPM_MAX_MODULUS));
        CHK(in_range(m->lambda, 0.0f, BM_MPM_MAX_MODULUS));
    }
    switch (m->model) {
    case BM_MPM_SNOW:
        CHK(in_range(m->theta_c, 0.0f, 1.0f));
        CHK(in_range(m->theta_s, 0.0f, 10.0f));
        CHK(in_range(m->hardening, 0.0f, 100.0f));
        if (m->theta_c <= 0.0f || m->theta_c >= 1.0f || m->theta_s <= 0.0f) {
            return BM_ERR_RANGE;
        }
        break;
    case BM_MPM_SAND:
        CHK(in_range(m->friction_deg, 0.0f, 90.0f));
        if (m->friction_deg >= 90.0f || m->mu <= 0.0f) return BM_ERR_RANGE;
        break;
    case BM_MPM_FLUID:
        CHK(in_range(m->bulk, 0.0f, BM_MPM_MAX_MODULUS));
        CHK(in_range(m->gamma, 1.0f, 16.0f));
        break;
    default: break;
    }
    return BM_OK;
}

bm_status bm_mpm_grid_check(const bm_mpm_grid *g)
{
    if (g == NULL) return BM_ERR_ARG;
    const uint32_t d[3] = {g->nx, g->ny, g->nz};
    for (int a = 0; a < 3; a++) {
        if (d[a] < BM_MPM_MIN_GRID_DIM || d[a] > BM_MPM_MAX_GRID_DIM) {
            return BM_ERR_RANGE;
        }
    }
    const uint64_t nodes = (uint64_t)g->nx * g->ny * g->nz;
    if (nodes > BM_MPM_MAX_NODES) return BM_ERR_RANGE;
    return in_range(g->dx, BM_MPM_MIN_DX, BM_MPM_MAX_DX);
}

static bm_status dt_check(float dt)
{
    CHK(in_range(dt, 0.0f, BM_MPM_MAX_DT));
    return dt > 0.0f ? BM_OK : BM_ERR_RANGE;
}

static bm_status pos_check(float v)
{
    CHK(in_range(v, 0.0f, BM_MPM_MAX_ABS));
    return v > 0.0f ? BM_OK : BM_ERR_RANGE;
}

bm_status bm_mpm_constitutive_params_check(const bm_mpm_constitutive_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_MPM_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    return bm_mpm_material_check(&p->mat);
}

bm_status bm_mpm_p2g_params_check(const bm_mpm_p2g_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_MPM_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    CHK(bm_mpm_grid_check(&p->grid));
    CHK(pos_check(p->p_mass));
    CHK(pos_check(p->p_vol));
    return dt_check(p->dt);
}

static uint32_t min_dim(const bm_mpm_grid *g)
{
    uint32_t m = g->nx < g->ny ? g->nx : g->ny;
    return m < g->nz ? m : g->nz;
}

static bm_status vec3_check(const float *v, float lo, float hi)
{
    for (int a = 0; a < 3; a++) CHK(in_range(v[a], lo, hi));
    return BM_OK;
}

static bm_status collider_check(const bm_mpm_collider *c)
{
    if ((int)c->kind < (int)BM_MPM_COLLIDER_SPHERE ||
        (int)c->kind > (int)BM_MPM_COLLIDER_PLANE) {
        return BM_ERR_ARG;
    }
    if ((int)c->boundary < (int)BM_MPM_BC_STICKY ||
        (int)c->boundary > (int)BM_MPM_BC_FRICTION) {
        return BM_ERR_ARG;
    }
    CHK(vec3_check(c->center, -BM_MPM_MAX_ABS, BM_MPM_MAX_ABS));
    CHK(vec3_check(c->velocity, -BM_MPM_MAX_ABS, BM_MPM_MAX_ABS));
    CHK(in_range(c->friction, 0.0f, 100.0f));
    if (c->kind == BM_MPM_COLLIDER_SPHERE) {
        CHK(in_range(c->radius, 0.0f, BM_MPM_MAX_ABS));
    } else if (c->kind == BM_MPM_COLLIDER_BOX) {
        CHK(vec3_check(c->half, 0.0f, BM_MPM_MAX_ABS));
    } else {
        CHK(vec3_check(c->normal, -2.0f, 2.0f));
        const double l = sqrt((double)c->normal[0] * c->normal[0] +
                              (double)c->normal[1] * c->normal[1] +
                              (double)c->normal[2] * c->normal[2]);
        if (fabs(l - 1.0) > 1e-3) return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_mpm_grid_params_check(const bm_mpm_grid_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_MPM_MAX_THREADS ||
        p->n_colliders > BM_MPM_MAX_COLLIDERS) {
        return BM_ERR_ARG;
    }
    if ((int)p->wall < (int)BM_MPM_BC_STICKY ||
        (int)p->wall > (int)BM_MPM_BC_FRICTION) {
        return BM_ERR_ARG;
    }
    CHK(bm_mpm_grid_check(&p->grid));
    CHK(dt_check(p->dt));
    CHK(vec3_check(p->gravity, -BM_MPM_MAX_ABS, BM_MPM_MAX_ABS));
    CHK(in_range(p->damping, 0.0f, BM_MPM_MAX_ABS));
    CHK(in_range(p->wall_friction, 0.0f, 100.0f));
    if ((uint64_t)p->pad * 2u >= min_dim(&p->grid)) return BM_ERR_RANGE;
    for (uint32_t i = 0u; i < p->n_colliders; i++) {
        CHK(collider_check(&p->colliders[i]));
    }
    return BM_OK;
}

bm_status bm_mpm_g2p_params_check(const bm_mpm_g2p_params *p)
{
    if (p == NULL || (p->flags & ~BM_MPM_G2P_PROJECT) != 0u ||
        p->threads > BM_MPM_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    CHK(bm_mpm_grid_check(&p->grid));
    CHK(dt_check(p->dt));
    if (p->pad < 1u || (uint64_t)p->pad * 2u >= min_dim(&p->grid)) {
        return BM_ERR_RANGE;
    }
    if (p->flags & BM_MPM_G2P_PROJECT) CHK(bm_mpm_material_check(&p->mat));
    return BM_OK;
}

bm_status bm_mpm_step_params_check(const bm_mpm_step_params *p)
{
    if (p == NULL || p->flags != 0u || p->threads > BM_MPM_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    if (p->n_substeps < 1u || p->n_substeps > BM_MPM_MAX_SUBSTEPS) {
        return BM_ERR_RANGE;
    }
    CHK(bm_mpm_material_check(&p->mat));
    CHK(bm_mpm_grid_params_check(&p->grid_op));
    if (p->grid_op.pad < 1u) return BM_ERR_RANGE;
    CHK(pos_check(p->p_mass));
    return pos_check(p->p_vol);
}

// Drucker-Prager cone slope in log-strain space, (3 la + 2 mu) / (2 mu) alpha.
__attribute__((visibility("hidden"))) float
bm_mpm_sand_cdp(const bm_mpm_material *m)
{
    if (m->model != BM_MPM_SAND || m->mu <= 0.0f) return 0.0f;
    const double sp = sin((double)m->friction_deg * (M_PI / 180.0));
    const double alpha = sqrt(2.0 / 3.0) * 2.0 * sp / (3.0 - sp);
    return (float)((3.0 * (double)m->lambda + 2.0 * (double)m->mu) /
                   (2.0 * (double)m->mu) * alpha);
}

// ---------------------------------------------------------------------------
// Four-wide polar SVD: cyclic Jacobi on F^T F (exact rotations), columns of
// F V sorted by norm with sign-keeping swaps, then Givens QR of F V. U and V
// are products of rotations, so det = +1 in every element.
// ---------------------------------------------------------------------------

static inline void jac_rot(v4 *spp, v4 *sqq, v4 *spq, v4 *spr, v4 *sqr,
                           v4 *a0, v4 *b0, v4 *a1, v4 *b1, v4 *a2, v4 *b2)
{
    const v4 zero = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f);
    const v4 apq = *spq;
    const uint32x4_t nz = vmvnq_u32(vceqq_f32(apq, zero));
    const v4 den = vbslq_f32(nz, vaddq_f32(apq, apq), one);
    const v4 th = vdivq_f32(vsubq_f32(*sqq, *spp), den);
    v4 t = vdivq_f32(
        one, vaddq_f32(vabsq_f32(th), vsqrtq_f32(vfmaq_f32(one, th, th))));
    t = vbslq_f32(vcltq_f32(th, zero), vnegq_f32(t), t);
    t = vbslq_f32(nz, t, zero);
    const v4 c = vdivq_f32(one, vsqrtq_f32(vfmaq_f32(one, t, t)));
    const v4 s = vmulq_f32(t, c);
    *spp = vfmsq_f32(*spp, t, apq);
    *sqq = vfmaq_f32(*sqq, t, apq);
    *spq = zero;
    const v4 pr = *spr, qr = *sqr;
    *spr = vfmsq_f32(vmulq_f32(c, pr), s, qr);
    *sqr = vfmaq_f32(vmulq_f32(s, pr), c, qr);
    v4 *pa[3] = {a0, a1, a2}, *pb[3] = {b0, b1, b2};
    for (int r = 0; r < 3; r++) {
        const v4 x = *pa[r], y = *pb[r];
        *pa[r] = vfmsq_f32(vmulq_f32(c, x), s, y);
        *pb[r] = vfmaq_f32(vmulq_f32(s, x), c, y);
    }
}

// Swaps columns i and j where m is set, negating the new column j.
static inline void col_swap(uint32x4_t m, v4 *x, v4 *y, int i, int j)
{
    for (int r = 0; r < 3; r++) {
        const v4 xi = x[r * 3 + i], xj = x[r * 3 + j];
        x[r * 3 + i] = vbslq_f32(m, xj, xi);
        x[r * 3 + j] = vbslq_f32(m, vnegq_f32(xi), xj);
        const v4 yi = y[r * 3 + i], yj = y[r * 3 + j];
        y[r * 3 + i] = vbslq_f32(m, yj, yi);
        y[r * 3 + j] = vbslq_f32(m, vnegq_f32(yi), yj);
    }
}

static inline void givens(v4 a, v4 b, v4 *c, v4 *s)
{
    const v4 zero = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f);
    const v4 r2 = vfmaq_f32(vmulq_f32(a, a), b, b);
    const uint32x4_t pos = vcgtq_f32(r2, zero);
    const v4 r = vbslq_f32(pos, vsqrtq_f32(r2), one);
    *c = vbslq_f32(pos, vdivq_f32(a, r), one);
    *s = vbslq_f32(pos, vdivq_f32(b, r), zero);
}

// Rotates rows i and j of b (left by G^T) and columns i and j of u (right by
// G), G = [[c, -s], [s, c]] in the (i, j) plane.
static inline void qr_step(v4 *b, v4 *u, int i, int j)
{
    v4 c, s;
    givens(b[i * 3 + i], b[j * 3 + i], &c, &s);
    for (int k = 0; k < 3; k++) {
        const v4 x = b[i * 3 + k], y = b[j * 3 + k];
        b[i * 3 + k] = vfmaq_f32(vmulq_f32(c, x), s, y);
        b[j * 3 + k] = vfmsq_f32(vmulq_f32(c, y), s, x);
        const v4 p = u[k * 3 + i], q = u[k * 3 + j];
        u[k * 3 + i] = vfmaq_f32(vmulq_f32(c, p), s, q);
        u[k * 3 + j] = vfmsq_f32(vmulq_f32(c, q), s, p);
    }
}

static void svd_x4(const v4 *a, v4 *u, v4 *sig, v4 *v)
{
    const v4 zero = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f);
    v4 s00 = zero, s01 = zero, s02 = zero, s11 = zero, s12 = zero, s22 = zero;
    for (int k = 0; k < 3; k++) {
        const v4 x = a[k * 3 + 0], y = a[k * 3 + 1], z = a[k * 3 + 2];
        s00 = vfmaq_f32(s00, x, x);
        s01 = vfmaq_f32(s01, x, y);
        s02 = vfmaq_f32(s02, x, z);
        s11 = vfmaq_f32(s11, y, y);
        s12 = vfmaq_f32(s12, y, z);
        s22 = vfmaq_f32(s22, z, z);
    }
    v4 v00 = one, v01 = zero, v02 = zero, v10 = zero, v11 = one, v12 = zero,
       v20 = zero, v21 = zero, v22 = one;
    for (int sw = 0; sw < MPM_SVD_SWEEPS; sw++) {
        jac_rot(&s00, &s11, &s01, &s02, &s12, &v00, &v01, &v10, &v11, &v20,
                &v21);
        jac_rot(&s00, &s22, &s02, &s01, &s12, &v00, &v02, &v10, &v12, &v20,
                &v22);
        jac_rot(&s11, &s22, &s12, &s01, &s02, &v01, &v02, &v11, &v12, &v21,
                &v22);
    }
    v[0] = v00;
    v[1] = v01;
    v[2] = v02;
    v[3] = v10;
    v[4] = v11;
    v[5] = v12;
    v[6] = v20;
    v[7] = v21;
    v[8] = v22;
    v4 b[9];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            v4 acc = vmulq_f32(a[r * 3 + 0], v[0 * 3 + c]);
            acc = vfmaq_f32(acc, a[r * 3 + 1], v[1 * 3 + c]);
            b[r * 3 + c] = vfmaq_f32(acc, a[r * 3 + 2], v[2 * 3 + c]);
        }
    }
    v4 nrm[3];
    for (int c = 0; c < 3; c++) {
        nrm[c] = vfmaq_f32(
            vfmaq_f32(vmulq_f32(b[c], b[c]), b[3 + c], b[3 + c]), b[6 + c],
            b[6 + c]);
    }
    static const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int k = 0; k < 3; k++) {
        const int i = pairs[k][0], j = pairs[k][1];
        const uint32x4_t m = vcltq_f32(nrm[i], nrm[j]);
        col_swap(m, b, v, i, j);
        const v4 ni = nrm[i];
        nrm[i] = vbslq_f32(m, nrm[j], ni);
        nrm[j] = vbslq_f32(m, ni, nrm[j]);
    }
    for (int k = 0; k < 9; k++) u[k] = (k % 4 == 0) ? one : zero;
    qr_step(b, u, 0, 1);
    qr_step(b, u, 0, 2);
    qr_step(b, u, 1, 2);
    sig[0] = b[0];
    sig[1] = b[4];
    sig[2] = b[8];
}

bm_status bm_mpm_svd3_f32(const float f[9], float u[9], float sigma[3],
                          float v[9])
{
    if (f == NULL || u == NULL || sigma == NULL || v == NULL) return BM_ERR_ARG;
    for (int k = 0; k < 9; k++) {
        if (!isfinite(f[k])) return BM_ERR_NONFINITE;
    }
    v4 a[9], uu[9], ss[3], vv[9];
    for (int k = 0; k < 9; k++) a[k] = vdupq_n_f32(f[k]);
    svd_x4(a, uu, ss, vv);
    for (int k = 0; k < 9; k++) {
        u[k] = vgetq_lane_f32(uu[k], 0);
        v[k] = vgetq_lane_f32(vv[k], 0);
    }
    for (int k = 0; k < 3; k++) sigma[k] = vgetq_lane_f32(ss[k], 0);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Constitutive models on four particles
// ---------------------------------------------------------------------------

typedef struct mat_x4 {
    int model;
    float mu, la, lo, hi, hard, cdp, bulk, gamma;
} mat_x4;

static void mat_x4_init(mat_x4 *ml, const bm_mpm_material *m)
{
    ml->model = (int)m->model;
    ml->mu = m->mu;
    ml->la = m->lambda;
    ml->lo = 1.0f - m->theta_c;
    ml->hi = 1.0f + m->theta_s;
    ml->hard = m->hardening;
    ml->cdp = bm_mpm_sand_cdp(m);
    ml->bulk = m->bulk;
    ml->gamma = m->gamma;
}

static inline v4 map_x4(v4 a, float (*fn)(float))
{
    float t[4];
    vst1q_f32(t, a);
    for (int i = 0; i < 4; i++) t[i] = fn(t[i]);
    return vld1q_f32(t);
}

static inline v4 pow_x4(v4 a, float e)
{
    float t[4];
    vst1q_f32(t, a);
    for (int i = 0; i < 4; i++) t[i] = powf(t[i], e);
    return vld1q_f32(t);
}

// out = U diag(d) W^T
static inline void udw(const v4 *u, const v4 *d, const v4 *w, v4 *out)
{
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            v4 acc = vmulq_f32(vmulq_f32(u[r * 3 + 0], d[0]), w[c * 3 + 0]);
            acc = vfmaq_f32(acc, vmulq_f32(u[r * 3 + 1], d[1]), w[c * 3 + 1]);
            out[r * 3 + c] =
                vfmaq_f32(acc, vmulq_f32(u[r * 3 + 2], d[2]), w[c * 3 + 2]);
        }
    }
}

static inline v4 det3(const v4 *f)
{
    const v4 c0 = vfmsq_f32(vmulq_f32(f[4], f[8]), f[5], f[7]);
    const v4 c1 = vfmsq_f32(vmulq_f32(f[3], f[8]), f[5], f[6]);
    const v4 c2 = vfmsq_f32(vmulq_f32(f[3], f[7]), f[4], f[6]);
    return vfmaq_f32(vfmsq_f32(vmulq_f32(f[0], c0), f[1], c1), f[2], c2);
}

// Return mapping and Kirchhoff stress of four particles.
static void model_x4(const mat_x4 *ml, const v4 *f, v4 pl, v4 *fo,
                        v4 *plo, v4 *tau)
{
    const v4 zero = vdupq_n_f32(0.0f), one = vdupq_n_f32(1.0f);
    if (ml->model == BM_MPM_FLUID) {
        const v4 j = vmaxq_f32(det3(f), vdupq_n_f32(BM_MPM_FLUID_MIN_J));
        const v4 p = vmulq_n_f32(vsubq_f32(pow_x4(j, -ml->gamma), one),
                                 ml->bulk);
        const v4 d = vnegq_f32(vmulq_f32(j, p));
        const v4 cr = map_x4(j, cbrtf);
        for (int k = 0; k < 9; k++) {
            tau[k] = (k % 4 == 0) ? d : zero;
            fo[k] = (k % 4 == 0) ? cr : zero;
        }
        *plo = j;
        return;
    }
    v4 u[9], s[3], w[9], d[3];
    svd_x4(f, u, s, w);
    const v4 mu2 = vdupq_n_f32(2.0f * ml->mu);
    if (ml->model == BM_MPM_FIXED_COROTATED) {
        const v4 j = vmulq_f32(vmulq_f32(s[0], s[1]), s[2]);
        const v4 vol = vmulq_n_f32(vmulq_f32(vsubq_f32(j, one), j), ml->la);
        for (int k = 0; k < 3; k++) {
            d[k] = vfmaq_f32(vol, mu2, vfmsq_f32(vmulq_f32(s[k], s[k]), one,
                                                 s[k]));
        }
        for (int k = 0; k < 9; k++) fo[k] = f[k];
        *plo = pl;
    } else if (ml->model == BM_MPM_SNOW) {
        const v4 lo = vdupq_n_f32(ml->lo), hi = vdupq_n_f32(ml->hi);
        v4 sc[3];
        for (int k = 0; k < 3; k++) sc[k] = vminq_f32(vmaxq_f32(s[k], lo), hi);
        const v4 jo = vmulq_f32(vmulq_f32(s[0], s[1]), s[2]);
        const v4 jn = vmulq_f32(vmulq_f32(sc[0], sc[1]), sc[2]);
        const v4 jp = vmulq_f32(pl, vdivq_f32(jo, jn));
        v4 e = vmulq_n_f32(vsubq_f32(one, jp), ml->hard);
        e = vminq_f32(vmaxq_f32(e, vdupq_n_f32(-BM_MPM_HARDEN_CAP)),
                      vdupq_n_f32(BM_MPM_HARDEN_CAP));
        const v4 h = map_x4(e, expf);
        const v4 mu2h = vmulq_f32(mu2, h);
        const v4 vol =
            vmulq_f32(vmulq_n_f32(h, ml->la), vmulq_f32(vsubq_f32(jn, one), jn));
        for (int k = 0; k < 3; k++) {
            d[k] = vfmaq_f32(vol, mu2h,
                             vfmsq_f32(vmulq_f32(sc[k], sc[k]), one, sc[k]));
        }
        udw(u, sc, w, fo);
        *plo = jp;
    } else {
        const v4 msv = vdupq_n_f32(BM_MPM_SAND_MIN_SV);
        v4 e[3], hh[3];
        for (int k = 0; k < 3; k++) e[k] = map_x4(vmaxq_f32(s[k], msv), logf);
        const v4 tr = vaddq_f32(vaddq_f32(e[0], e[1]), e[2]);
        const v4 mean = vmulq_n_f32(tr, 1.0f / 3.0f);
        for (int k = 0; k < 3; k++) hh[k] = vsubq_f32(e[k], mean);
        const v4 nrm = vsqrtq_f32(vfmaq_f32(
            vfmaq_f32(vmulq_f32(hh[0], hh[0]), hh[1], hh[1]), hh[2], hh[2]));
        const v4 enrm = vsqrtq_f32(vfmaq_f32(
            vfmaq_f32(vmulq_f32(e[0], e[0]), e[1], e[1]), e[2], e[2]));
        const v4 dg = vfmaq_n_f32(nrm, tr, ml->cdp);
        const uint32x4_t tip = vcgeq_f32(tr, zero);
        const uint32x4_t proj = vandq_u32(vmvnq_u32(tip), vcgtq_f32(dg, zero));
        const v4 safe = vbslq_f32(proj, nrm, one);
        const v4 sc = vbslq_f32(proj, vdivq_f32(dg, safe), zero);
        v4 en[3], ex[3];
        for (int k = 0; k < 3; k++) {
            en[k] = vbslq_f32(tip, zero, vfmsq_f32(e[k], sc, hh[k]));
            ex[k] = map_x4(en[k], expf);
        }
        const v4 dq = vbslq_f32(tip, enrm, vbslq_f32(proj, dg, zero));
        const v4 trn = vaddq_f32(vaddq_f32(en[0], en[1]), en[2]);
        const v4 vol = vmulq_n_f32(trn, ml->la);
        for (int k = 0; k < 3; k++) d[k] = vfmaq_f32(vol, mu2, en[k]);
        udw(u, ex, w, fo);
        *plo = vaddq_f32(pl, dq);
    }
    udw(u, d, u, tau);
}

// Non-finite and range flags over the elements whose mask bit is set.
static inline uint32_t flags_x4(const v4 *x, int n, uint32x4_t live)
{
    uint32x4_t nf = vdupq_n_u32(0u), rg = vdupq_n_u32(0u);
    const v4 fm = vdupq_n_f32(FLT_MAX), cap = vdupq_n_f32(BM_MPM_MAX_ABS);
    for (int k = 0; k < n; k++) {
        const v4 a = vabsq_f32(x[k]);
        const uint32x4_t fin = vcleq_f32(a, fm);
        nf = vorrq_u32(nf, vmvnq_u32(fin));
        rg = vorrq_u32(rg, vandq_u32(fin, vmvnq_u32(vcleq_f32(a, cap))));
    }
    nf = vandq_u32(nf, live);
    rg = vandq_u32(rg, live);
    uint32_t f = 0u;
    if (vmaxvq_u32(nf) != 0u) f |= MPM_F_NONFINITE;
    if (vmaxvq_u32(rg) != 0u) f |= MPM_F_RANGE;
    return f;
}

static inline uint32_t finite_x4(const v4 *x, int n, uint32x4_t live)
{
    uint32x4_t bad = vdupq_n_u32(0u);
    const v4 fm = vdupq_n_f32(FLT_MAX);
    for (int k = 0; k < n; k++) {
        bad = vorrq_u32(bad, vmvnq_u32(vcleq_f32(vabsq_f32(x[k]), fm)));
    }
    return vmaxvq_u32(vandq_u32(bad, live)) != 0u ? MPM_F_NONFINITE : 0u;
}

static inline uint32x4_t live_mask(uint32_t cnt)
{
    const uint32_t m[4] = {cnt > 0u ? ~0u : 0u, cnt > 1u ? ~0u : 0u,
                           cnt > 2u ? ~0u : 0u, cnt > 3u ? ~0u : 0u};
    return vld1q_u32(m);
}

// Loads 9 floats of up to four particles (ids) into vectors, repeating the
// last.
static inline void load9(const float *src, const uint32_t *ids, uint32_t cnt,
                         v4 *out)
{
    float t[9][4];
    for (uint32_t l = 0u; l < 4u; l++) {
        const float *p = src + (size_t)ids[l < cnt ? l : cnt - 1u] * 9u;
        for (int k = 0; k < 9; k++) t[k][l] = p[k];
    }
    for (int k = 0; k < 9; k++) out[k] = vld1q_f32(t[k]);
}

static inline void store9(float *dst, const uint32_t *ids, uint32_t cnt,
                          const v4 *in)
{
    float t[9][4];
    for (int k = 0; k < 9; k++) vst1q_f32(t[k], in[k]);
    for (uint32_t l = 0u; l < cnt; l++) {
        float *p = dst + (size_t)ids[l] * 9u;
        for (int k = 0; k < 9; k++) p[k] = t[k][l];
    }
}

static inline v4 load1(const float *src, const uint32_t *ids, uint32_t cnt,
                       float dflt)
{
    float t[4];
    for (uint32_t l = 0u; l < 4u; l++) {
        t[l] = src != NULL ? src[ids[l < cnt ? l : cnt - 1u]] : dflt;
    }
    return vld1q_f32(t);
}

static inline void store1(float *dst, const uint32_t *ids, uint32_t cnt, v4 x)
{
    if (dst == NULL) return;
    float t[4];
    vst1q_f32(t, x);
    for (uint32_t l = 0u; l < cnt; l++) dst[ids[l]] = t[l];
}

// Runs the return mapping (and stress) of up to four particles. tau_x4
// may be NULL; f_out, plastic_out NULL skip their stores.
static uint32_t group_model(const mat_x4 *ml, const float *f,
                            const float *pin, float *fo, float *pout,
                            const uint32_t *ids, uint32_t cnt, v4 *tau_x4)
{
    v4 fl[9], fol[9], tl[9], plo;
    load9(f, ids, cnt, fl);
    const v4 pl = load1(pin, ids, cnt, 1.0f);
    const uint32x4_t live = live_mask(cnt);
    uint32_t flags = flags_x4(fl, 9, live);
    if (pin != NULL) flags |= flags_x4(&pl, 1, live);
    if (flags != 0u) return flags;
    model_x4(ml, fl, pl, fol, &plo, tl);
    flags |= finite_x4(fol, 9, live) | finite_x4(tl, 9, live) |
             finite_x4(&plo, 1, live);
    if (fo != NULL) store9(fo, ids, cnt, fol);
    store1(pout, ids, cnt, plo);
    if (tau_x4 != NULL) {
        for (int k = 0; k < 9; k++) tau_x4[k] = tl[k];
    }
    return flags;
}

// ---------------------------------------------------------------------------
// Constitutive update
// ---------------------------------------------------------------------------

typedef struct cons_job {
    const float *f, *pin;
    float *fo, *pout, *tau;
    mat_x4 ml;
    uint32_t p0, p1, parts;
    _Atomic uint32_t flags;
} cons_job;

static void cons_part(void *ctx, uint32_t t)
{
    cons_job *j = (cons_job *)ctx;
    const uint64_t span = (uint64_t)(j->p1 - j->p0);
    const uint32_t a = j->p0 + (uint32_t)(span * t / j->parts);
    const uint32_t b = j->p0 + (uint32_t)(span * (t + 1u) / j->parts);
    uint32_t flags = 0u;
    for (uint32_t p = a; p < b; p += 4u) {
        const uint32_t cnt = (b - p) < 4u ? (b - p) : 4u;
        const uint32_t ids[4] = {p, p + 1u, p + 2u, p + 3u};
        v4 tl[9];
        const uint32_t gf = group_model(&j->ml, j->f, j->pin, j->fo, j->pout,
                                        ids, cnt, tl);
        flags |= gf;
        if ((flags & MPM_F_NONFINITE) != 0u) break;
        if (gf != 0u) continue;
        store9(j->tau, ids, cnt, tl);
    }
    if (flags != 0u) atomic_fetch_or(&j->flags, flags);
}

static int plastic_needed(bm_mpm_model m)
{
    return m == BM_MPM_SNOW || m == BM_MPM_SAND;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mpm_constitutive_range(const float *f, const float *pin, float *fo,
                              float *pout, float *tau,
                              const bm_mpm_material *mat, uint32_t threads,
                              uint32_t p0, uint32_t p1)
{
    if (p1 <= p0) return BM_OK;
    cons_job j = {.f = f, .pin = pin, .fo = fo, .pout = pout, .tau = tau,
                  .p0 = p0, .p1 = p1};
    mat_x4_init(&j.ml, mat);
    if (mat->model == BM_MPM_FIXED_COROTATED && pout == NULL) j.pin = NULL;
    j.parts = mpm_threads(threads, (uint64_t)(p1 - p0),
                          MPM_MIN_PARTICLES_PER_THREAD);
    atomic_init(&j.flags, 0u);
    if (j.parts == 1u) {
        cons_part(&j, 0u);
    } else {
        bm_sme_pool_run(cons_part, &j, j.parts);
    }
    return flag_status(atomic_load(&j.flags));
}

bm_status bm_cpu_mpm_constitutive_f32(uint32_t n, const float *f,
                                      const float *pin, float *fo, float *pout,
                                      float *tau,
                                      const bm_mpm_constitutive_params *p)
{
    CHK(bm_mpm_constitutive_params_check(p));
    if (n > BM_MPM_MAX_PARTICLES) return BM_ERR_RANGE;
    if (n == 0u) return BM_OK;
    if (f == NULL || fo == NULL || tau == NULL) return BM_ERR_ARG;
    if (plastic_needed(p->mat.model) && (pin == NULL || pout == NULL)) {
        return BM_ERR_ARG;
    }
    if (p->mat.model == BM_MPM_FIXED_COROTATED && pout != NULL && pin == NULL) {
        return BM_ERR_ARG;
    }
    const size_t m9 = (size_t)n * 36u, m1 = (size_t)n * 4u;
    const float *ins[2] = {f, pin};
    const size_t inl[2] = {m9, m1};
    float *outs[3] = {fo, pout, tau};
    const size_t outl[3] = {m9, m1, m9};
    for (int o = 0; o < 3; o++) {
        for (int i = 0; i < 2; i++) {
            const int same = (o == 0 && i == 0) || (o == 1 && i == 1);
            if (bad_alias(outs[o], outl[o], ins[i], inl[i], same)) {
                return BM_ERR_ARG;
            }
        }
        for (int q = o + 1; q < 3; q++) {
            if (overlap(outs[o], outl[o], outs[q], outl[q])) return BM_ERR_ARG;
        }
    }
    return bm_cpu_mpm_constitutive_range(f, pin, fo, pout, tau, &p->mat,
                                         p->threads, 0u, n);
}

// ---------------------------------------------------------------------------
// Transfer helpers
// ---------------------------------------------------------------------------

typedef struct grid_geo {
    uint32_t n[3];
    float dx, inv_dx;
} grid_geo;

static void geo_init(grid_geo *g, const bm_mpm_grid *grid)
{
    g->n[0] = grid->nx;
    g->n[1] = grid->ny;
    g->n[2] = grid->nz;
    g->dx = grid->dx;
    g->inv_dx = 1.0f / grid->dx;
}

// Base node and fractional offset per axis; MPM_F_* flags when the particle
// is non-finite or outside the stencil domain.
static inline uint32_t stencil(const float *xp, const grid_geo *g,
                               uint32_t *b, float *fx)
{
    uint32_t f = 0u;
    for (int a = 0; a < 3; a++) {
        if (!isfinite(xp[a])) return MPM_F_NONFINITE;
        const float t = fmaf(xp[a], g->inv_dx, -0.5f);
        if (!(t >= 0.0f && t < (float)(g->n[a] - 2u))) {
            f |= MPM_F_RANGE;
            continue;
        }
        const float bf = floorf(t);
        b[a] = (uint32_t)bf;
        fx[a] = fmaf(xp[a], g->inv_dx, -bf);
    }
    return f;
}

static inline void weights(float fx, float *w, float *d, float dx)
{
    const float a = 1.5f - fx, b = fx - 1.0f, c = fx - 0.5f;
    w[0] = 0.5f * a * a;
    w[1] = 0.75f - b * b;
    w[2] = 0.5f * c * c;
    d[0] = (0.0f - fx) * dx;
    d[1] = (1.0f - fx) * dx;
    d[2] = (2.0f - fx) * dx;
}

// ---------------------------------------------------------------------------
// P2G: particles counting-sorted by base z, then two colors of z-strips at
// least two planes wide, so no two strips running at once touch one node.
// ---------------------------------------------------------------------------

typedef struct p2g_job {
    const float *x, *v, *c, *tau, *fin, *pin;
    float *fo, *pout;
    float *grid, *halo;
    int mode; // 0 no stress, 1 tau array, 2 fused return mapping and stress
    mat_x4 ml;
    grid_geo g;
    float mass, coef;
    uint32_t n, zlo, nzb, parts;
    size_t plane;
    uint32_t *hist, *sidx, *zoff;
    uint32_t nstrips, phase, z0, z1;
    uint32_t bnd[MPM_MAX_STRIPS + 1u];
    _Atomic uint32_t flags;
} p2g_job;

static void p2g_hist_part(void *ctx, uint32_t t)
{
    p2g_job *j = (p2g_job *)ctx;
    const uint32_t a = (uint32_t)((uint64_t)j->n * t / j->parts);
    const uint32_t b = (uint32_t)((uint64_t)j->n * (t + 1u) / j->parts);
    uint32_t *h = j->hist + (size_t)t * j->nzb;
    memset(h, 0, (size_t)j->nzb * sizeof(uint32_t));
    uint32_t flags = 0u;
    for (uint32_t p = a; p < b; p++) {
        uint32_t bb[3] = {0u, 0u, 0u};
        float fx[3];
        const uint32_t f = stencil(j->x + (size_t)p * 3u, &j->g, bb, fx);
        if (f != 0u) {
            flags |= f;
            continue;
        }
        if (bb[2] >= j->zlo) h[bb[2] - j->zlo]++;
    }
    if (flags != 0u) atomic_fetch_or(&j->flags, flags);
}

static void p2g_scatter_part(void *ctx, uint32_t t)
{
    p2g_job *j = (p2g_job *)ctx;
    const uint32_t a = (uint32_t)((uint64_t)j->n * t / j->parts);
    const uint32_t b = (uint32_t)((uint64_t)j->n * (t + 1u) / j->parts);
    uint32_t *h = j->hist + (size_t)t * j->nzb;
    for (uint32_t p = a; p < b; p++) {
        uint32_t bb[3] = {0u, 0u, 0u};
        float fx[3];
        if (stencil(j->x + (size_t)p * 3u, &j->g, bb, fx) != 0u) continue;
        if (bb[2] >= j->zlo) j->sidx[h[bb[2] - j->zlo]++] = p;
    }
}

static void zero_part(void *ctx, uint32_t t)
{
    p2g_job *j = (p2g_job *)ctx;
    const uint32_t planes = j->z1 - j->z0;
    const uint32_t a = j->z0 + planes * t / j->parts;
    const uint32_t b = j->z0 + planes * (t + 1u) / j->parts;
    for (uint32_t z = a; z < b; z++) {
        float *dst = (j->halo != NULL && z < j->zlo + 2u)
                         ? j->halo + (size_t)(z - j->zlo) * j->plane * 4u
                         : j->grid + (size_t)z * j->plane * 4u;
        memset(dst, 0, j->plane * 4u * sizeof(float));
    }
}

static inline float *node_ptr(const p2g_job *j, uint32_t z)
{
    if (j->halo != NULL && z < j->zlo + 2u) {
        return j->halo + (size_t)(z - j->zlo) * j->plane * 4u;
    }
    return j->grid + (size_t)z * j->plane * 4u;
}

static void p2g_scatter_one(const p2g_job *j, uint32_t p, const float *tau)
{
    uint32_t b[3];
    float fx[3], wx[3], wy[3], wz[3], dxs[3], dys[3], dzs[3];
    stencil(j->x + (size_t)p * 3u, &j->g, b, fx);
    weights(fx[0], wx, dxs, j->g.dx);
    weights(fx[1], wy, dys, j->g.dx);
    weights(fx[2], wz, dzs, j->g.dx);
    const float *vp = j->v + (size_t)p * 3u, *cp = j->c + (size_t)p * 9u;
    const float m = j->mass;
    float acol[3][4];
    for (int c = 0; c < 3; c++) {
        for (int r = 0; r < 3; r++) {
            float a = m * cp[r * 3 + c];
            if (tau != NULL) a = fmaf(j->coef, tau[r * 3 + c], a);
            acol[c][r] = a;
        }
        acol[c][3] = 0.0f;
    }
    const float mvm[4] = {m * vp[0], m * vp[1], m * vp[2], m};
    const v4 a0 = vld1q_f32(acol[0]), a1 = vld1q_f32(acol[1]),
             a2 = vld1q_f32(acol[2]), base = vld1q_f32(mvm);
    const uint32_t nx = j->g.n[0];
    for (uint32_t k = 0u; k < 3u; k++) {
        float *pl = node_ptr(j, b[2] + k);
        const v4 tk = vfmaq_n_f32(base, a2, dzs[k]);
        for (uint32_t jj = 0u; jj < 3u; jj++) {
            const v4 tj = vfmaq_n_f32(tk, a1, dys[jj]);
            const float wjk = wy[jj] * wz[k];
            float *row = pl + ((size_t)(b[1] + jj) * nx + b[0]) * 4u;
            for (uint32_t i = 0u; i < 3u; i++) {
                const v4 contrib =
                    vmulq_n_f32(vfmaq_n_f32(tj, a0, dxs[i]), wx[i] * wjk);
                vst1q_f32(row + i * 4u, vaddq_f32(vld1q_f32(row + i * 4u),
                                                  contrib));
            }
        }
    }
}

static void p2g_strip_part(void *ctx, uint32_t t)
{
    p2g_job *j = (p2g_job *)ctx;
    const uint32_t s = 2u * t + j->phase;
    if (s >= j->nstrips) return;
    const uint32_t beg = j->zoff[j->bnd[s]], end = j->zoff[j->bnd[s + 1u]];
    uint32_t flags = 0u;
    for (uint32_t q = beg; q < end; q += 4u) {
        const uint32_t cnt = (end - q) < 4u ? (end - q) : 4u;
        const uint32_t *ids = j->sidx + q;
        uint32_t idb[4];
        for (uint32_t l = 0u; l < 4u; l++) idb[l] = ids[l < cnt ? l : cnt - 1u];
        float tau4[4][9];
        uint32_t mf = 0u;
        if (j->mode == 2) {
            v4 tl[9];
            mf = group_model(&j->ml, j->fin, j->pin, j->fo, j->pout, idb, cnt,
                             tl);
            flags |= mf;
            if (mf == 0u) {
                float tt[9][4];
                for (int k = 0; k < 9; k++) vst1q_f32(tt[k], tl[k]);
                for (uint32_t l = 0u; l < 4u; l++) {
                    for (int k = 0; k < 9; k++) tau4[l][k] = tt[k][l];
                }
            }
        }
        for (uint32_t l = 0u; l < cnt; l++) {
            const uint32_t p = idb[l];
            uint32_t f = vals_flags(j->v + (size_t)p * 3u, 3u) |
                         vals_flags(j->c + (size_t)p * 9u, 9u);
            const float *tp = NULL;
            if (j->mode == 1) {
                tp = j->tau + (size_t)p * 9u;
                f |= vals_flags(tp, 9u);
            } else if (j->mode == 2) {
                tp = tau4[l];
            }
            flags |= f;
            if ((flags & MPM_F_NONFINITE) != 0u) break;
            if (mf != 0u || f != 0u) continue;
            p2g_scatter_one(j, p, tp);
        }
        if ((flags & MPM_F_NONFINITE) != 0u) break;
    }
    if (flags != 0u) atomic_fetch_or(&j->flags, flags);
}

// Splits base planes [0, nzb) into strips of at least two planes with even
// particle counts: 2 S strips for S <= want parallel ones, or a single one.
static uint32_t choose_strips(const uint32_t *zoff, uint32_t nzb,
                              uint32_t want, uint32_t *bnd)
{
    uint32_t S = want;
    if (S * 4u > nzb) S = nzb / 4u;
    if (S < 1u) {
        bnd[0] = 0u;
        bnd[1] = nzb;
        return 1u;
    }
    const uint32_t ns = 2u * S;
    const uint64_t total = zoff[nzb];
    bnd[0] = 0u;
    for (uint32_t s = 1u; s < ns; s++) {
        const uint64_t target = total * s / ns;
        const uint32_t lo = bnd[s - 1u] + 2u, hi = nzb - 2u * (ns - s);
        uint32_t z = lo;
        while (z < hi && zoff[z] < target) z++;
        bnd[s] = z;
    }
    bnd[ns] = nzb;
    return ns;
}

// Sorts the particles with base z >= j->zlo, zeroes planes [z0, z1), and
// scatters them. Scratch holds the sort and survives for the caller.
static bm_status p2g_run(p2g_job *j, uint32_t threads, uint32_t z0,
                         uint32_t z1)
{
    atomic_init(&j->flags, 0u);
    j->plane = (size_t)j->g.n[0] * j->g.n[1];
    j->nzb = j->g.n[2] - 2u - j->zlo;
    j->parts = mpm_threads(threads, j->n, MPM_MIN_PARTICLES_PER_THREAD);
    if (j->parts == 1u) {
        p2g_hist_part(j, 0u);
    } else {
        bm_sme_pool_run(p2g_hist_part, j, j->parts);
    }
    bm_status st = flag_status(atomic_load(&j->flags));
    if (st != BM_OK) return st;
    uint32_t run = 0u;
    for (uint32_t z = 0u; z < j->nzb; z++) {
        j->zoff[z] = run;
        for (uint32_t t = 0u; t < j->parts; t++) {
            uint32_t *h = j->hist + (size_t)t * j->nzb + z;
            const uint32_t c = *h;
            *h = run;
            run += c;
        }
    }
    j->zoff[j->nzb] = run;
    if (j->parts == 1u) {
        p2g_scatter_part(j, 0u);
    } else {
        bm_sme_pool_run(p2g_scatter_part, j, j->parts);
    }
    const uint32_t zp = mpm_threads(threads, (uint64_t)(z1 - z0) * j->plane,
                                    MPM_MIN_NODES_PER_THREAD);
    j->z0 = z0;
    j->z1 = z1;
    const uint32_t save = j->parts;
    j->parts = zp;
    if (zp == 1u) {
        zero_part(j, 0u);
    } else {
        bm_sme_pool_run(zero_part, j, zp);
    }
    const uint32_t sp = mpm_threads(threads, run, MPM_MIN_PARTICLES_PER_THREAD);
    j->nstrips = choose_strips(j->zoff, j->nzb, sp, j->bnd);
    const uint32_t tasks = (j->nstrips + 1u) / 2u;
    for (uint32_t ph = 0u; ph < (j->nstrips > 1u ? 2u : 1u); ph++) {
        j->phase = ph;
        if (tasks == 1u) {
            p2g_strip_part(j, 0u);
        } else {
            bm_sme_pool_run(p2g_strip_part, j, tasks);
        }
    }
    j->parts = save;
    return flag_status(atomic_load(&j->flags));
}

static size_t p2g_scratch_bytes(uint32_t n, uint32_t nz, uint32_t threads)
{
    const uint32_t T = mpm_threads(threads, n, MPM_MIN_PARTICLES_PER_THREAD);
    return ((size_t)n + (size_t)T * nz + (size_t)nz + 1u) * sizeof(uint32_t);
}

static void p2g_scratch_bind(p2g_job *j, void *scr, uint32_t threads)
{
    const uint32_t T = mpm_threads(threads, j->n, MPM_MIN_PARTICLES_PER_THREAD);
    uint32_t *w = (uint32_t *)scr;
    j->sidx = w;
    j->hist = w + j->n;
    j->zoff = j->hist + (size_t)T * j->g.n[2];
}

// Upper bound of one particle's largest grid contribution; when n of them
// stay below FLT_MAX / 4 no accumulated node can overflow.
static int p2g_bounded(uint32_t n, float mass, float coef, float dx,
                       int has_tau)
{
    const double cap = BM_MPM_MAX_ABS;
    const double a = (double)mass * cap + (has_tau ? fabs((double)coef) * cap
                                                   : 0.0);
    const double per = (double)mass * cap + a * 3.0 * 2.0 * (double)dx +
                       (double)mass;
    return per * (double)n < (double)FLT_MAX / 4.0;
}

static void finite_part(void *ctx, uint32_t t)
{
    p2g_job *j = (p2g_job *)ctx;
    const uint32_t planes = j->z1 - j->z0;
    const uint32_t a = j->z0 + planes * t / j->parts;
    const uint32_t b = j->z0 + planes * (t + 1u) / j->parts;
    uint32x4_t bad = vdupq_n_u32(0u);
    const v4 fm = vdupq_n_f32(FLT_MAX);
    for (uint32_t z = a; z < b; z++) {
        const float *pl = node_ptr(j, z);
        for (size_t i = 0u; i < j->plane; i++) {
            bad = vorrq_u32(bad, vmvnq_u32(vcleq_f32(
                                     vabsq_f32(vld1q_f32(pl + i * 4u)), fm)));
        }
    }
    if (vmaxvq_u32(bad) != 0u) atomic_fetch_or(&j->flags, MPM_F_NONFINITE);
}

static bm_status p2g_finite_check(p2g_job *j, uint32_t threads, uint32_t z0,
                                  uint32_t z1)
{
    j->z0 = z0;
    j->z1 = z1;
    const uint32_t save = j->parts;
    j->parts = mpm_threads(threads, (uint64_t)(z1 - z0) * j->plane,
                           MPM_MIN_NODES_PER_THREAD);
    if (j->parts == 1u) {
        finite_part(j, 0u);
    } else {
        bm_sme_pool_run(finite_part, j, j->parts);
    }
    j->parts = save;
    return flag_status(atomic_load(&j->flags));
}

static void p2g_job_init(p2g_job *j, uint32_t n, const float *x,
                         const float *v, const float *c, const float *tau,
                         float *grid, const bm_mpm_p2g_params *p)
{
    memset(j, 0, sizeof *j);
    j->n = n;
    j->x = x;
    j->v = v;
    j->c = c;
    j->tau = tau;
    j->grid = grid;
    j->mode = tau != NULL ? 1 : 0;
    geo_init(&j->g, &p->grid);
    j->mass = p->p_mass;
    j->coef = -p->dt * p->p_vol * 4.0f * j->g.inv_dx * j->g.inv_dx;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mpm_p2g_zpart(uint32_t n, const float *x, const float *v,
                     const float *c, const float *tau, float *grid, float *halo,
                     const bm_mpm_p2g_params *p, uint32_t zs)
{
    p2g_job j;
    p2g_job_init(&j, n, x, v, c, tau, grid, p);
    j.zlo = zs;
    j.halo = halo;
    int slot = -1;
    void *scr = scratch_borrow(p2g_scratch_bytes(n, p->grid.nz, p->threads),
                               &slot);
    if (scr == NULL) return BM_ERR_MEMORY;
    p2g_scratch_bind(&j, scr, p->threads);
    bm_status st = p2g_run(&j, p->threads, zs, p->grid.nz);
    if (st == BM_OK &&
        !p2g_bounded(n, p->p_mass, j.coef, p->grid.dx, tau != NULL)) {
        st = p2g_finite_check(&j, p->threads, zs, p->grid.nz);
    }
    scratch_release(slot, scr);
    return st;
}

__attribute__((visibility("hidden"))) void
bm_cpu_mpm_halo_add(float *grid, const float *halo, const bm_mpm_grid *g,
                    uint32_t zs)
{
    const size_t cnt = (size_t)g->nx * g->ny * 4u * 2u;
    float *dst = grid + (size_t)zs * g->nx * g->ny * 4u;
    for (size_t i = 0u; i < cnt; i += 4u) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(halo + i)));
    }
}

// Base-z histogram of every stride-th particle (out-of-domain ones skipped).
__attribute__((visibility("hidden"))) void
bm_cpu_mpm_zhist(uint32_t n, const float *x, const bm_mpm_grid *grid,
                 uint32_t stride, uint32_t *hist)
{
    grid_geo g;
    geo_init(&g, grid);
    memset(hist, 0, (size_t)(grid->nz - 2u) * sizeof(uint32_t));
    for (uint32_t p = 0u; p < n; p += stride) {
        uint32_t b[3];
        float fx[3];
        if (stencil(x + (size_t)p * 3u, &g, b, fx) == 0u) hist[b[2]]++;
    }
}

static int p2g_alias_bad(uint32_t n, const float *x, const float *v,
                         const float *c, const float *tau, const float *grid,
                         size_t grid_bytes)
{
    const float *ins[4] = {x, v, c, tau};
    const size_t inl[4] = {(size_t)n * 12u, (size_t)n * 12u, (size_t)n * 36u,
                           (size_t)n * 36u};
    for (int i = 0; i < 4; i++) {
        if (overlap(grid, grid_bytes, ins[i], inl[i])) return 1;
    }
    return 0;
}

bm_status bm_cpu_mpm_p2g_f32(uint32_t n, const float *x, const float *v,
                             const float *c, const float *tau, float *grid,
                             const bm_mpm_p2g_params *p)
{
    CHK(bm_mpm_p2g_params_check(p));
    if (n > BM_MPM_MAX_PARTICLES) return BM_ERR_RANGE;
    if (grid == NULL || (n > 0u && (x == NULL || v == NULL || c == NULL))) {
        return BM_ERR_ARG;
    }
    size_t gb = 0u;
    const uint64_t nodes = (uint64_t)p->grid.nx * p->grid.ny * p->grid.nz;
    if (mul_ov((size_t)nodes, 16u, &gb)) return BM_ERR_RANGE;
    if (p2g_alias_bad(n, x, v, c, tau, grid, gb)) return BM_ERR_ARG;
    return bm_cpu_mpm_p2g_zpart(n, x, v, c, tau, grid, NULL, p, 0u);
}

// ---------------------------------------------------------------------------
// Grid update
// ---------------------------------------------------------------------------

typedef struct gop_coll {
    int kind, bc;
    float c[3], r, r2_reject, h[3], nrm[3], vel[3], mu;
} gop_coll;

typedef struct gop_job {
    const float *gin;
    float *gout;
    uint32_t n[3], pad, ncoll, parts, z0, z1;
    int wall;
    float dx, dt, g[3], damp, wmu;
    gop_coll coll[BM_MPM_MAX_COLLIDERS];
    float part_max[BM_MPM_MAX_THREADS];
    _Atomic uint32_t flags;
} gop_job;

static inline void apply_bc(float *v, const float *nrm, int bc, float mu)
{
    if (bc == BM_MPM_BC_STICKY) {
        v[0] = v[1] = v[2] = 0.0f;
        return;
    }
    const float vn = v[0] * nrm[0] + v[1] * nrm[1] + v[2] * nrm[2];
    if (!(vn < 0.0f)) return;
    float t[3];
    for (int a = 0; a < 3; a++) t[a] = v[a] - vn * nrm[a];
    if (bc == BM_MPM_BC_SLIP) {
        for (int a = 0; a < 3; a++) v[a] = t[a];
        return;
    }
    const float lt = sqrtf(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    if (lt + mu * vn <= 0.0f) {
        v[0] = v[1] = v[2] = 0.0f;
        return;
    }
    const float sc = 1.0f + mu * vn / lt;
    for (int a = 0; a < 3; a++) v[a] = t[a] * sc;
}

static inline int coll_inside(const gop_coll *c, const float *xg, float *nrm)
{
    float d[3];
    for (int a = 0; a < 3; a++) d[a] = xg[a] - c->c[a];
    if (c->kind == BM_MPM_COLLIDER_SPHERE) {
        const float l2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (!(l2 < c->r2_reject)) return 0;
        const float l = sqrtf(l2);
        if (!(l < c->r)) return 0;
        if (l > 0.0f) {
            for (int a = 0; a < 3; a++) nrm[a] = d[a] / l;
        } else {
            nrm[0] = nrm[1] = 0.0f;
            nrm[2] = 1.0f;
        }
        return 1;
    }
    if (c->kind == BM_MPM_COLLIDER_BOX) {
        float q[3];
        for (int a = 0; a < 3; a++) {
            q[a] = fabsf(d[a]) - c->h[a];
            if (!(q[a] < 0.0f)) return 0;
        }
        int ax = 0;
        if (q[1] > q[ax]) ax = 1;
        if (q[2] > q[ax]) ax = 2;
        nrm[0] = nrm[1] = nrm[2] = 0.0f;
        nrm[ax] = d[ax] < 0.0f ? -1.0f : 1.0f;
        return 1;
    }
    const float phi = d[0] * c->nrm[0] + d[1] * c->nrm[1] + d[2] * c->nrm[2];
    if (!(phi < 0.0f)) return 0;
    for (int a = 0; a < 3; a++) nrm[a] = c->nrm[a];
    return 1;
}

static void gop_part(void *ctx, uint32_t t)
{
    gop_job *j = (gop_job *)ctx;
    const uint32_t planes = j->z1 - j->z0;
    const uint32_t za = j->z0 + planes * t / j->parts;
    const uint32_t zb = j->z0 + planes * (t + 1u) / j->parts;
    const uint32_t nx = j->n[0], ny = j->n[1];
    float vmax = 0.0f;
    uint32_t flags = 0u;
    for (uint32_t k = za; k < zb; k++) {
        for (uint32_t jj = 0u; jj < ny; jj++) {
            const size_t row = ((size_t)k * ny + jj) * nx;
            for (uint32_t i = 0u; i < nx; i++) {
                const float *gi = j->gin + (row + i) * 4u;
                float *go = j->gout + (row + i) * 4u;
                const float px = gi[0], py = gi[1], pz = gi[2], m = gi[3];
                if (!isfinite(px) || !isfinite(py) || !isfinite(pz) ||
                    !isfinite(m)) {
                    flags |= MPM_F_NONFINITE;
                    go[0] = go[1] = go[2] = go[3] = 0.0f;
                    continue;
                }
                if (m < 0.0f) flags |= MPM_F_RANGE;
                if (!(m > 0.0f)) {
                    go[0] = go[1] = go[2] = go[3] = 0.0f;
                    continue;
                }
                float vx, vy, vz;
                if (m >= 1.0e-30f) {
                    const float inv = 1.0f / m;
                    vx = px * inv;
                    vy = py * inv;
                    vz = pz * inv;
                } else {
                    vx = px / m;
                    vy = py / m;
                    vz = pz / m;
                }
                float v[3] = {(vx + j->dt * j->g[0]) * j->damp,
                              (vy + j->dt * j->g[1]) * j->damp,
                              (vz + j->dt * j->g[2]) * j->damp};
                const uint32_t idx[3] = {i, jj, k};
                for (int a = 0; a < 3; a++) {
                    float nrm[3] = {0.0f, 0.0f, 0.0f};
                    if (idx[a] < j->pad) {
                        nrm[a] = 1.0f;
                        apply_bc(v, nrm, j->wall, j->wmu);
                    }
                    if (idx[a] >= j->n[a] - j->pad) {
                        nrm[a] = -1.0f;
                        apply_bc(v, nrm, j->wall, j->wmu);
                    }
                }
                if (j->ncoll > 0u) {
                    const float xg[3] = {(float)i * j->dx, (float)jj * j->dx,
                                         (float)k * j->dx};
                    for (uint32_t ci = 0u; ci < j->ncoll; ci++) {
                        const gop_coll *c = &j->coll[ci];
                        float nrm[3];
                        if (!coll_inside(c, xg, nrm)) continue;
                        float rel[3] = {v[0] - c->vel[0], v[1] - c->vel[1],
                                        v[2] - c->vel[2]};
                        apply_bc(rel, nrm, c->bc, c->mu);
                        for (int a = 0; a < 3; a++) v[a] = rel[a] + c->vel[a];
                    }
                }
                const float am =
                    fmaxf(fabsf(v[0]), fmaxf(fabsf(v[1]), fabsf(v[2])));
                float sp = 0.0f;
                if (!isfinite(am)) {
                    flags |= MPM_F_NONFINITE;
                } else if (am > 1.0e18f) {
                    const float r0 = v[0] / am, r1 = v[1] / am, r2 = v[2] / am;
                    sp = am * sqrtf(r0 * r0 + r1 * r1 + r2 * r2);
                    if (!isfinite(sp)) {
                        flags |= MPM_F_NONFINITE;
                    } else if (sp > vmax) {
                        vmax = sp;
                    }
                } else if (am > 0.0f) {
                    sp = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
                    if (sp > vmax) vmax = sp;
                }
                go[0] = v[0];
                go[1] = v[1];
                go[2] = v[2];
                go[3] = m;
            }
        }
    }
    j->part_max[t] = vmax;
    if (flags != 0u) atomic_fetch_or(&j->flags, flags);
}

static void gop_init(gop_job *j, const bm_mpm_grid_params *p)
{
    memset(j, 0, sizeof *j);
    j->n[0] = p->grid.nx;
    j->n[1] = p->grid.ny;
    j->n[2] = p->grid.nz;
    j->pad = p->pad;
    j->wall = (int)p->wall;
    j->wmu = p->wall_friction;
    j->dx = p->grid.dx;
    j->dt = p->dt;
    for (int a = 0; a < 3; a++) j->g[a] = p->gravity[a];
    j->damp = expf(-p->damping * p->dt);
    j->ncoll = p->n_colliders;
    for (uint32_t i = 0u; i < p->n_colliders; i++) {
        const bm_mpm_collider *s = &p->colliders[i];
        gop_coll *c = &j->coll[i];
        c->kind = (int)s->kind;
        c->bc = (int)s->boundary;
        c->r = s->radius;
        // Past (r (1 + 2^-10))^2 the rounded root is >= r, so the squared
        // test rejects only nodes the exact test would.
        const float rr = s->radius * (1.0f + 0x1p-10f);
        c->r2_reject = rr * rr;
        c->mu = s->friction;
        const float l = sqrtf(s->normal[0] * s->normal[0] +
                              s->normal[1] * s->normal[1] +
                              s->normal[2] * s->normal[2]);
        for (int a = 0; a < 3; a++) {
            c->c[a] = s->center[a];
            c->h[a] = s->half[a];
            c->vel[a] = s->velocity[a];
            c->nrm[a] = l > 0.0f ? s->normal[a] / l : 0.0f;
        }
    }
    atomic_init(&j->flags, 0u);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mpm_grid_op_planes(const float *gin, float *gout,
                          const bm_mpm_grid_params *p, uint32_t threads,
                          uint32_t z0, uint32_t z1, float *max_speed)
{
    gop_job j;
    gop_init(&j, p);
    j.gin = gin;
    j.gout = gout;
    j.z0 = z0;
    j.z1 = z1;
    float vmax = 0.0f;
    if (z1 > z0) {
        j.parts = mpm_threads(threads,
                              (uint64_t)(z1 - z0) * p->grid.nx * p->grid.ny,
                              MPM_MIN_GRID_OP_NODES_PER_THREAD);
        if (j.parts > z1 - z0) j.parts = z1 - z0;
        if (j.parts == 1u) {
            gop_part(&j, 0u);
        } else {
            bm_sme_pool_run(gop_part, &j, j.parts);
        }
        for (uint32_t t = 0u; t < j.parts; t++) {
            if (j.part_max[t] > vmax) vmax = j.part_max[t];
        }
    }
    if (max_speed != NULL) *max_speed = vmax;
    return flag_status(atomic_load(&j.flags));
}

bm_status bm_cpu_mpm_grid_op_f32(const float *gin, float *gout,
                                 const bm_mpm_grid_params *p,
                                 bm_mpm_info *info)
{
    CHK(bm_mpm_grid_params_check(p));
    if (gin == NULL || gout == NULL) return BM_ERR_ARG;
    const uint64_t nodes = (uint64_t)p->grid.nx * p->grid.ny * p->grid.nz;
    size_t gb = 0u;
    if (mul_ov((size_t)nodes, 16u, &gb)) return BM_ERR_RANGE;
    if (bad_alias(gout, gb, gin, gb, 1)) return BM_ERR_ARG;
    float vmax = 0.0f;
    const bm_status st = bm_cpu_mpm_grid_op_planes(gin, gout, p, p->threads,
                                                   0u, p->grid.nz, &vmax);
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = (uint32_t)nodes;
        info->max_speed = vmax;
        info->cfl = vmax * p->dt / p->grid.dx;
    }
    return st;
}

// ---------------------------------------------------------------------------
// G2P
// ---------------------------------------------------------------------------

typedef struct g2p_job {
    const float *grid, *x, *f, *pin;
    float *xo, *vo, *co, *fo, *pout;
    const uint32_t *order;
    grid_geo g;
    float dt, c4, lo[3], hi[3];
    int project;
    mat_x4 ml;
    uint32_t p0, p1, parts;
    _Atomic uint32_t flags;
} g2p_job;

// Gathers one particle; writes v, C, F' (= (I + dt C) F), and x'.
static uint32_t g2p_one(const g2p_job *j, uint32_t p, float *vv, float *cc,
                        float *ff, float *xx)
{
    const float *xp = j->x + (size_t)p * 3u, *fp = j->f + (size_t)p * 9u;
    uint32_t b[3] = {0u, 0u, 0u};
    float fx[3];
    uint32_t flags = stencil(xp, &j->g, b, fx) | vals_flags(fp, 9u);
    if (flags != 0u) return flags;
    float wx[3], wy[3], wz[3], dxs[3], dys[3], dzs[3];
    weights(fx[0], wx, dxs, j->g.dx);
    weights(fx[1], wy, dys, j->g.dx);
    weights(fx[2], wz, dzs, j->g.dx);
    const uint32_t nx = j->g.n[0], ny = j->g.n[1];
    v4 vacc = vdupq_n_f32(0.0f), b0 = vacc, b1 = vacc, b2 = vacc;
    for (uint32_t k = 0u; k < 3u; k++) {
        for (uint32_t jj = 0u; jj < 3u; jj++) {
            const float *row =
                j->grid +
                (((size_t)(b[2] + k) * ny + (b[1] + jj)) * nx + b[0]) * 4u;
            const float wjk = wy[jj] * wz[k];
            for (uint32_t i = 0u; i < 3u; i++) {
                const v4 wg = vmulq_n_f32(vld1q_f32(row + i * 4u), wx[i] * wjk);
                vacc = vaddq_f32(vacc, wg);
                b0 = vfmaq_n_f32(b0, wg, dxs[i]);
                b1 = vfmaq_n_f32(b1, wg, dys[jj]);
                b2 = vfmaq_n_f32(b2, wg, dzs[k]);
            }
        }
    }
    float va[4], c0[4], c1[4], c2[4];
    vst1q_f32(va, vacc);
    vst1q_f32(c0, vmulq_n_f32(b0, j->c4));
    vst1q_f32(c1, vmulq_n_f32(b1, j->c4));
    vst1q_f32(c2, vmulq_n_f32(b2, j->c4));
    for (int r = 0; r < 3; r++) {
        vv[r] = va[r];
        cc[r * 3 + 0] = c0[r];
        cc[r * 3 + 1] = c1[r];
        cc[r * 3 + 2] = c2[r];
    }
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            float acc = fp[r * 3 + c];
            for (int k = 0; k < 3; k++) {
                acc = fmaf(j->dt * cc[r * 3 + k], fp[k * 3 + c], acc);
            }
            ff[r * 3 + c] = acc;
        }
    }
    for (int a = 0; a < 3; a++) {
        const float xn = fmaf(j->dt, vv[a], xp[a]);
        xx[a] = fminf(fmaxf(xn, j->lo[a]), j->hi[a]);
        if (!isfinite(xn)) flags |= MPM_F_NONFINITE;
    }
    for (int k = 0; k < 3; k++) {
        if (!isfinite(vv[k])) flags |= MPM_F_NONFINITE;
    }
    for (int k = 0; k < 9; k++) {
        if (!isfinite(cc[k]) || !isfinite(ff[k])) flags |= MPM_F_NONFINITE;
    }
    return flags;
}

static void g2p_part(void *ctx, uint32_t t)
{
    g2p_job *j = (g2p_job *)ctx;
    const uint64_t span = (uint64_t)(j->p1 - j->p0);
    const uint32_t a = j->p0 + (uint32_t)(span * t / j->parts);
    const uint32_t b = j->p0 + (uint32_t)(span * (t + 1u) / j->parts);
    uint32_t flags = 0u;
    for (uint32_t q = a; q < b && (flags & MPM_F_NONFINITE) == 0u; q += 4u) {
        const uint32_t cnt = (b - q) < 4u ? (b - q) : 4u;
        uint32_t ids[4];
        for (uint32_t l = 0u; l < 4u; l++) {
            const uint32_t s = q + (l < cnt ? l : cnt - 1u);
            ids[l] = j->order != NULL ? j->order[s] : s;
        }
        float vv[4][3], cc[4][9], ff[4][9], xx[4][3];
        uint32_t gf = 0u;
        for (uint32_t l = 0u; l < cnt; l++) {
            gf |= g2p_one(j, ids[l], vv[l], cc[l], ff[l], xx[l]);
        }
        flags |= gf;
        if (gf != 0u) continue;
        if (j->project) {
            float tt[9][4];
            for (uint32_t l = 0u; l < 4u; l++) {
                const uint32_t s = l < cnt ? l : cnt - 1u;
                for (int k = 0; k < 9; k++) tt[k][l] = ff[s][k];
            }
            v4 fl[9], fol[9], tl[9], plo;
            for (int k = 0; k < 9; k++) fl[k] = vld1q_f32(tt[k]);
            const v4 pl = load1(j->pin, ids, cnt, 1.0f);
            const uint32x4_t live = live_mask(cnt);
            gf |= flags_x4(fl, 9, live);
            if (j->pin != NULL) gf |= flags_x4(&pl, 1, live);
            flags |= gf;
            if (gf != 0u) continue;
            model_x4(&j->ml, fl, pl, fol, &plo, tl);
            flags |= finite_x4(fol, 9, live) | finite_x4(&plo, 1, live);
            for (int k = 0; k < 9; k++) vst1q_f32(tt[k], fol[k]);
            for (uint32_t l = 0u; l < cnt; l++) {
                for (int k = 0; k < 9; k++) ff[l][k] = tt[k][l];
            }
            store1(j->pout, ids, cnt, plo);
        }
        for (uint32_t l = 0u; l < cnt; l++) {
            const size_t p = ids[l];
            memcpy(j->vo + p * 3u, vv[l], sizeof vv[l]);
            memcpy(j->co + p * 9u, cc[l], sizeof cc[l]);
            memcpy(j->fo + p * 9u, ff[l], sizeof ff[l]);
            memcpy(j->xo + p * 3u, xx[l], sizeof xx[l]);
        }
    }
    if (flags != 0u) atomic_fetch_or(&j->flags, flags);
}

static void g2p_init(g2p_job *j, const bm_mpm_grid *grid, float dt,
                     uint32_t pad)
{
    memset(j, 0, sizeof *j);
    geo_init(&j->g, grid);
    j->dt = dt;
    j->c4 = 4.0f * j->g.inv_dx * j->g.inv_dx;
    for (int a = 0; a < 3; a++) {
        j->lo[a] = (float)pad * grid->dx;
        j->hi[a] = (float)(j->g.n[a] - 1u - pad) * grid->dx;
    }
    atomic_init(&j->flags, 0u);
}

static bm_status g2p_run(g2p_job *j, uint32_t threads)
{
    if (j->p1 <= j->p0) return BM_OK;
    j->parts = mpm_threads(threads, (uint64_t)(j->p1 - j->p0),
                           MPM_MIN_PARTICLES_PER_THREAD);
    if (j->parts == 1u) {
        g2p_part(j, 0u);
    } else {
        bm_sme_pool_run(g2p_part, j, j->parts);
    }
    return flag_status(atomic_load(&j->flags));
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_mpm_g2p_range(const float *grid, const float *x, const float *f,
                     const float *pin, float *xo, float *vo, float *co,
                     float *fo, float *pout, const bm_mpm_g2p_params *p,
                     uint32_t p0, uint32_t p1)
{
    g2p_job j;
    g2p_init(&j, &p->grid, p->dt, p->pad);
    j.grid = grid;
    j.x = x;
    j.f = f;
    j.pin = pin;
    j.xo = xo;
    j.vo = vo;
    j.co = co;
    j.fo = fo;
    j.pout = pout;
    j.p0 = p0;
    j.p1 = p1;
    j.project = (p->flags & BM_MPM_G2P_PROJECT) != 0u;
    if (j.project) {
        mat_x4_init(&j.ml, &p->mat);
        if (p->mat.model == BM_MPM_FIXED_COROTATED && pout == NULL) {
            j.pin = NULL;
        }
    }
    return g2p_run(&j, p->threads);
}

static bm_status g2p_args_check(uint32_t n, const float *grid, const float *x,
                                const float *f, const float *pin, float *xo,
                                float *vo, float *co, float *fo, float *pout,
                                const bm_mpm_g2p_params *p)
{
    if (n > BM_MPM_MAX_PARTICLES) return BM_ERR_RANGE;
    if (grid == NULL) return BM_ERR_ARG;
    if (n == 0u) return BM_OK;
    if (x == NULL || f == NULL || xo == NULL || vo == NULL || co == NULL ||
        fo == NULL) {
        return BM_ERR_ARG;
    }
    const int proj = (p->flags & BM_MPM_G2P_PROJECT) != 0u;
    if (!proj && (pin != NULL || pout != NULL)) return BM_ERR_ARG;
    if (proj && plastic_needed(p->mat.model) && (pin == NULL || pout == NULL)) {
        return BM_ERR_ARG;
    }
    if (proj && p->mat.model == BM_MPM_FIXED_COROTATED && pout != NULL &&
        pin == NULL) {
        return BM_ERR_ARG;
    }
    size_t gb = 0u;
    const uint64_t nodes = (uint64_t)p->grid.nx * p->grid.ny * p->grid.nz;
    if (mul_ov((size_t)nodes, 16u, &gb)) return BM_ERR_RANGE;
    const size_t m3 = (size_t)n * 12u, m9 = (size_t)n * 36u,
                 m1 = (size_t)n * 4u;
    const float *ins[4] = {grid, x, f, pin};
    const size_t inl[4] = {gb, m3, m9, m1};
    float *outs[5] = {xo, vo, co, fo, pout};
    const size_t outl[5] = {m3, m3, m9, m9, m1};
    for (int o = 0; o < 5; o++) {
        for (int i = 0; i < 4; i++) {
            const int same = (o == 0 && i == 1) || (o == 3 && i == 2) ||
                             (o == 4 && i == 3);
            if (bad_alias(outs[o], outl[o], ins[i], inl[i], same)) {
                return BM_ERR_ARG;
            }
        }
        for (int q = o + 1; q < 5; q++) {
            if (overlap(outs[o], outl[o], outs[q], outl[q])) return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

bm_status bm_cpu_mpm_g2p_f32(uint32_t n, const float *grid, const float *x,
                             const float *f, const float *pin, float *xo,
                             float *vo, float *co, float *fo, float *pout,
                             const bm_mpm_g2p_params *p)
{
    CHK(bm_mpm_g2p_params_check(p));
    CHK(g2p_args_check(n, grid, x, f, pin, xo, vo, co, fo, pout, p));
    if (n == 0u) return BM_OK;
    return bm_cpu_mpm_g2p_range(grid, x, f, pin, xo, vo, co, fo, pout, p, 0u,
                                n);
}

// ---------------------------------------------------------------------------
// Substep loop
// ---------------------------------------------------------------------------

static bm_status
bm_mpm_step_args_check(uint32_t n, const float *x, const float *v,
                       const float *c, const float *f, const float *pl,
                       const float *grid, const bm_mpm_step_params *p)
{
    if (n > BM_MPM_MAX_PARTICLES) return BM_ERR_RANGE;
    if (grid == NULL) return BM_ERR_ARG;
    if (n == 0u) return BM_OK;
    if (x == NULL || v == NULL || c == NULL || f == NULL) return BM_ERR_ARG;
    if (plastic_needed(p->mat.model) && pl == NULL) return BM_ERR_ARG;
    size_t gb = 0u;
    const uint64_t nodes = (uint64_t)p->grid_op.grid.nx * p->grid_op.grid.ny *
                           p->grid_op.grid.nz;
    if (mul_ov((size_t)nodes, 16u, &gb)) return BM_ERR_RANGE;
    const float *arr[6] = {x, v, c, f, pl, grid};
    const size_t len[6] = {(size_t)n * 12u, (size_t)n * 12u, (size_t)n * 36u,
                           (size_t)n * 36u, (size_t)n * 4u, gb};
    for (int a = 0; a < 6; a++) {
        for (int b = a + 1; b < 6; b++) {
            if (overlap(arr[a], len[a], arr[b], len[b])) return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

bm_status bm_cpu_mpm_step_f32(uint32_t n, float *x, float *v, float *c,
                              float *f, float *pl, float *grid,
                              const bm_mpm_step_params *p, bm_mpm_info *info)
{
    CHK(bm_mpm_step_params_check(p));
    CHK(bm_mpm_step_args_check(n, x, v, c, f, pl, grid, p));
    const bm_mpm_grid *gr = &p->grid_op.grid;
    bm_mpm_p2g_params pp = {*gr, p->p_mass, p->p_vol, p->grid_op.dt,
                            p->threads, 0u};
    bm_mpm_grid_params gp = p->grid_op;
    gp.threads = p->threads;
    int slot = -1;
    void *scr = scratch_borrow(p2g_scratch_bytes(n, gr->nz, p->threads),
                               &slot);
    if (scr == NULL) return BM_ERR_MEMORY;
    float vmax = 0.0f;
    bm_status st = BM_OK;
    const float *pin = p->mat.model == BM_MPM_FIXED_COROTATED ? NULL : pl;
    for (uint32_t s = 0u; s < p->n_substeps && st == BM_OK; s++) {
        p2g_job j;
        p2g_job_init(&j, n, x, v, c, NULL, grid, &pp);
        j.mode = 2;
        mat_x4_init(&j.ml, &p->mat);
        j.fin = f;
        j.fo = f;
        j.pin = pin;
        j.pout = pin != NULL ? pl : NULL;
        if (p->mat.model == BM_MPM_FLUID) j.pout = pl;
        p2g_scratch_bind(&j, scr, p->threads);
        st = p2g_run(&j, p->threads, 0u, gr->nz);
        if (st == BM_OK &&
            !p2g_bounded(n, p->p_mass, j.coef, gr->dx, 1)) {
            st = p2g_finite_check(&j, p->threads, 0u, gr->nz);
        }
        float sm = 0.0f;
        if (st == BM_OK) {
            st = bm_cpu_mpm_grid_op_planes(grid, grid, &gp, p->threads, 0u,
                                           gr->nz, &sm);
        }
        if (sm > vmax) vmax = sm;
        if (st == BM_OK && n > 0u) {
            g2p_job g;
            g2p_init(&g, gr, p->grid_op.dt, p->grid_op.pad);
            g.grid = grid;
            g.x = x;
            g.f = f;
            g.xo = x;
            g.vo = v;
            g.co = c;
            g.fo = f;
            g.order = j.sidx;
            g.p0 = 0u;
            g.p1 = n;
            st = g2p_run(&g, p->threads);
        }
    }
    scratch_release(slot, scr);
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = n;
        info->max_speed = vmax;
        info->cfl = vmax * p->grid_op.dt / gr->dx;
    }
    return st;
}
