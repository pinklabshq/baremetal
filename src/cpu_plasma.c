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

#include <baremetal/grid3d.h>
#include <baremetal/plasma.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Normal-mode NEON particle-in-cell kernels. The pushers run four particles
// per vector (vld3q splits x, y, z); the gather, deposition, and collisions
// run one particle per vector element of a thread.

#define PL_CPU_SCRATCH_SLOTS 4u
#define PL_CPU_SCRATCH_CAP_BYTES ((size_t)512u << 20)
#define PL_MIN_PARTICLES_PER_THREAD 4096u
#define PL_MIN_CELLS_PER_THREAD 16384u
#define PL_PI 3.14159265358979323846
#define PL_BIG_NORM 1.0e18f
#define PL_VAR_CAP 1.0e30f
#define PL_NO_CELL 0xFFFFFFFFu

enum { PL_F_NONFINITE = 1u, PL_F_RANGE = 2u };

typedef float32x4_t v4;

// ---------------------------------------------------------------------------
// Threads, scratch, and flags
// ---------------------------------------------------------------------------

static pthread_once_t g_pl_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_pl_pcores = 1u;

static void detect_pl_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_PLASMA_MAX_THREADS) cores = BM_PLASMA_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_pl_pcores = cores;
}

static uint32_t pl_threads(uint32_t requested, uint64_t work, uint64_t per)
{
    pthread_once(&g_pl_pcores_once, detect_pl_pcores);
    uint32_t n = requested == 0u ? g_pl_pcores : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    uint64_t cap = work / per;
    if (cap < 1u) cap = 1u;
    if ((uint64_t)n > cap) n = (uint32_t)cap;
    return n < 1u ? 1u : n;
}

static void pl_run(void (*part)(void *, uint32_t), void *ctx, uint32_t parts)
{
    if (parts <= 1u) {
        part(ctx, 0u);
    } else {
        bm_sme_pool_run(part, ctx, parts);
    }
}

typedef struct pl_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} pl_scratch_slot;

static pthread_mutex_t g_pl_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static pl_scratch_slot g_pl_scratch[PL_CPU_SCRATCH_SLOTS];
static size_t g_pl_scratch_total = 0u;

static void *scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= PL_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_pl_scratch_lock);
        for (uint32_t i = 0u; i < PL_CPU_SCRATCH_SLOTS; i++) {
            if (!g_pl_scratch[i].in_use && g_pl_scratch[i].cap >= bytes) {
                g_pl_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *p = g_pl_scratch[i].ptr;
                pthread_mutex_unlock(&g_pl_scratch_lock);
                return p;
            }
        }
        for (uint32_t i = 0u; i < PL_CPU_SCRATCH_SLOTS; i++) {
            if (g_pl_scratch[i].in_use) continue;
            const size_t want = bytes < 262144u ? 262144u : bytes;
            const size_t cur = g_pl_scratch[i].cap;
            if (g_pl_scratch_total - cur + want > PL_CPU_SCRATCH_CAP_BYTES) {
                continue;
            }
            void *np = realloc(g_pl_scratch[i].ptr, want);
            if (np == NULL) break;
            g_pl_scratch_total = g_pl_scratch_total - cur + want;
            g_pl_scratch[i].ptr = np;
            g_pl_scratch[i].cap = want;
            g_pl_scratch[i].in_use = 1;
            *slot_out = (int)i;
            pthread_mutex_unlock(&g_pl_scratch_lock);
            return np;
        }
        pthread_mutex_unlock(&g_pl_scratch_lock);
    }
    return malloc(bytes);
}

static void scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_pl_scratch_lock);
        g_pl_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_pl_scratch_lock);
    } else {
        free(ptr);
    }
}

__attribute__((destructor)) static void cpu_plasma_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_pl_scratch_lock);
    for (uint32_t i = 0u; i < PL_CPU_SCRATCH_SLOTS; i++) {
        free(g_pl_scratch[i].ptr);
        g_pl_scratch[i].ptr = NULL;
        g_pl_scratch[i].cap = 0u;
        g_pl_scratch[i].in_use = 0;
    }
    g_pl_scratch_total = 0u;
    pthread_mutex_unlock(&g_pl_scratch_lock);
}

static inline bm_status flag_status(uint32_t f)
{
    if (f & PL_F_NONFINITE) return BM_ERR_NONFINITE;
    if (f & PL_F_RANGE) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int fin(float x) { return fabsf(x) <= FLT_MAX; }

static inline uint32_t fin3(const float *v)
{
    return (fin(v[0]) && fin(v[1]) && fin(v[2])) ? 0u : PL_F_NONFINITE;
}

static inline int overlap(const void *a, size_t alen, const void *b,
                          size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) return 0;
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x < y + blen && y < x + alen;
}

static inline int bad_alias(const void *o, size_t ol, const void *i,
                            size_t il, int same_ok)
{
    if (!overlap(o, ol, i, il)) return 0;
    return !(same_ok && o == i && ol == il);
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
            const int ok = same != NULL && same[o] == i;
            if (bad_alias(outs[o], ol[o], ins[i], il[i], ok)) return 1;
        }
    }
    return 0;
}

// Overflow-proof |v|.
static inline float hypot3f(float a, float b, float c)
{
    const float m = fmaxf(fabsf(a), fmaxf(fabsf(b), fabsf(c)));
    if (m > PL_BIG_NORM) {
        const float x = a / m, y = b / m, z = c / m;
        return m * sqrtf(x * x + y * y + z * z);
    }
    return sqrtf(a * a + b * b + c * c);
}

static inline void fmax_into(float *slot, float v)
{
    if (v > *slot || !(v == v)) *slot = v;
}

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

#define CHK(expr)                                                              \
    do {                                                                       \
        const bm_status chk_st_ = (expr);                                      \
        if (chk_st_ != BM_OK) return chk_st_;                                  \
    } while (0)

static inline bm_status in_range(float v, float lo, float hi)
{
    if (!isfinite(v)) return BM_ERR_NONFINITE;
    return (v >= lo && v <= hi) ? BM_OK : BM_ERR_RANGE;
}

static inline bm_status pos_check(float v, float hi)
{
    if (!isfinite(v)) return BM_ERR_NONFINITE;
    return (v > 0.0f && v <= hi) ? BM_OK : BM_ERR_RANGE;
}

static inline bm_status coef_check(double v)
{
    if (!isfinite(v)) return BM_ERR_RANGE;
    return fabs(v) <= (double)FLT_MAX ? BM_OK : BM_ERR_RANGE;
}

bm_status bm_plasma_grid_check(const bm_plasma_grid *g)
{
    if (g == NULL) return BM_ERR_ARG;
    if (g->bc != BM_PLASMA_PERIODIC && g->bc != BM_PLASMA_REFLECT) {
        return BM_ERR_ARG;
    }
    CHK(in_range(g->dx, BM_PLASMA_MIN_CELL, BM_PLASMA_MAX_CELL));
    CHK(in_range(g->dy, BM_PLASMA_MIN_CELL, BM_PLASMA_MAX_CELL));
    CHK(in_range(g->dz, BM_PLASMA_MIN_CELL, BM_PLASMA_MAX_CELL));
    const uint32_t d[3] = {g->nx, g->ny, g->nz};
    for (int a = 0; a < 3; a++) {
        if (d[a] < BM_PLASMA_MIN_GRID_DIM || d[a] > BM_PLASMA_MAX_GRID_DIM) {
            return BM_ERR_RANGE;
        }
    }
    if ((uint64_t)g->nx * g->ny * g->nz > BM_PLASMA_MAX_CELLS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status common_check(const bm_plasma_grid *g, bm_plasma_shape s,
                              uint32_t threads)
{
    CHK(bm_plasma_grid_check(g));
    if (s != BM_PLASMA_CIC && s != BM_PLASMA_TSC) return BM_ERR_ARG;
    return threads > BM_PLASMA_MAX_THREADS ? BM_ERR_RANGE : BM_OK;
}

static bm_status species_check(float q, float m, float dt, float c,
                               bm_plasma_pusher pusher)
{
    if (pusher != BM_PLASMA_BORIS && pusher != BM_PLASMA_VAY) {
        return BM_ERR_ARG;
    }
    CHK(in_range(q, -BM_PLASMA_MAX_ABS, BM_PLASMA_MAX_ABS));
    CHK(pos_check(m, BM_PLASMA_MAX_ABS));
    CHK(pos_check(dt, BM_PLASMA_MAX_ABS));
    CHK(in_range(c, 0.0f, BM_PLASMA_MAX_ABS));
    CHK(coef_check((double)q * dt / (2.0 * m)));
    if (c > 0.0f) CHK(coef_check(1.0 / ((double)c * c)));
    return BM_OK;
}

bm_status bm_plasma_gather_params_check(const bm_plasma_gather_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    CHK(common_check(&p->grid, p->shape, p->threads));
    return p->flags == 0u ? BM_OK : BM_ERR_ARG;
}

bm_status bm_plasma_push_params_check(const bm_plasma_push_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    CHK(common_check(&p->grid, p->shape, p->threads));
    CHK(species_check(p->q, p->m, p->dt, p->c, p->pusher));
    return (p->flags & ~BM_PLASMA_PUSH_GATHER) == 0u ? BM_OK : BM_ERR_ARG;
}

static bm_status deposit_coef_check(const bm_plasma_grid *g, float q,
                                    float dt)
{
    const double dv = (double)g->dx * g->dy * g->dz;
    CHK(coef_check(q / dv));
    CHK(coef_check(q / ((double)g->dy * g->dz * dt)));
    CHK(coef_check(q / ((double)g->dx * g->dz * dt)));
    return coef_check(q / ((double)g->dx * g->dy * dt));
}

bm_status bm_plasma_deposit_params_check(const bm_plasma_deposit_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    CHK(common_check(&p->grid, p->shape, p->threads));
    if (p->grid.bc != BM_PLASMA_PERIODIC || p->flags != 0u) return BM_ERR_ARG;
    CHK(in_range(p->q, -BM_PLASMA_MAX_ABS, BM_PLASMA_MAX_ABS));
    CHK(pos_check(p->dt, BM_PLASMA_MAX_ABS));
    return deposit_coef_check(&p->grid, p->q, p->dt);
}

bm_status bm_plasma_em_params_check(const bm_plasma_em_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    CHK(common_check(&p->grid, p->shape, p->threads));
    if (p->grid.bc != BM_PLASMA_PERIODIC || p->flags != 0u) return BM_ERR_ARG;
    CHK(species_check(p->q, p->m, p->dt, p->c, p->pusher));
    CHK(pos_check(p->eps0, BM_PLASMA_MAX_ABS));
    if (p->c <= 0.0f) return BM_ERR_RANGE;
    if (p->n_substeps < 1u || p->n_substeps > BM_PLASMA_MAX_SUBSTEPS) {
        return BM_ERR_RANGE;
    }
    const bm_plasma_grid *g = &p->grid;
    const double cfl =
        (double)p->c * p->dt *
        sqrt(1.0 / ((double)g->dx * g->dx) + 1.0 / ((double)g->dy * g->dy) +
             1.0 / ((double)g->dz * g->dz));
    if (!(cfl < 1.0)) return BM_ERR_RANGE;
    CHK(coef_check((double)p->dt / p->eps0));
    CHK(coef_check((double)p->dt * p->c * p->c / g->dx));
    CHK(coef_check((double)p->dt * p->c * p->c / g->dy));
    CHK(coef_check((double)p->dt * p->c * p->c / g->dz));
    return deposit_coef_check(g, p->q, p->dt);
}

static int pow2(uint32_t v) { return v != 0u && (v & (v - 1u)) == 0u; }

bm_status bm_plasma_es_params_check(const bm_plasma_es_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    CHK(common_check(&p->grid, p->shape, p->threads));
    if (p->grid.bc != BM_PLASMA_PERIODIC || p->flags != 0u) return BM_ERR_ARG;
    CHK(species_check(p->q, p->m, p->dt, p->c, p->pusher));
    CHK(pos_check(p->eps0, BM_PLASMA_MAX_ABS));
    for (int a = 0; a < 3; a++) {
        CHK(in_range(p->b_ext[a], -BM_PLASMA_MAX_ABS, BM_PLASMA_MAX_ABS));
    }
    const bm_plasma_grid *g = &p->grid;
    const uint32_t d[3] = {g->nx, g->ny, g->nz};
    for (int a = 0; a < 3; a++) {
        if (!pow2(d[a]) || d[a] > BM_PLASMA_ES_MAX_DIM) return BM_ERR_RANGE;
    }
    if (p->n_substeps < 1u || p->n_substeps > BM_PLASMA_MAX_SUBSTEPS) {
        return BM_ERR_RANGE;
    }
    CHK(coef_check(p->q / ((double)g->dx * g->dy * g->dz)));
    return coef_check(1.0 / p->eps0);
}

// Host constants of the Takizuka-Abe variance and the Debye logarithm:
// variance = k0 N lnL / |g|^3 and lnL = c0 + 1.5 ln<|du|^2> - 0.5 ln N.
static void collide_consts(const bm_plasma_collide_params *p, double *k0,
                           double *c0)
{
    const bm_plasma_grid *g = &p->grid;
    const double dv = (double)g->dx * g->dy * g->dz;
    const double q = fabs((double)p->q), m = p->m, e = p->eps0;
    *k0 = q * q * q * q * p->weight * p->dt / (2.0 * PL_PI * e * e * m * m * dv);
    *c0 = log(12.0 * PL_PI) + 1.5 * log(e) + 1.5 * log(m / 3.0) -
          3.0 * log(q) - 0.5 * log((double)p->weight / dv);
}

bm_status bm_plasma_collide_params_check(const bm_plasma_collide_params *p)
{
    if (p == NULL) return BM_ERR_ARG;
    CHK(bm_plasma_grid_check(&p->grid));
    if (p->threads > BM_PLASMA_MAX_THREADS) return BM_ERR_RANGE;
    if (p->flags != 0u) return BM_ERR_ARG;
    CHK(in_range(p->q, -BM_PLASMA_MAX_ABS, BM_PLASMA_MAX_ABS));
    if (p->q == 0.0f) return BM_ERR_RANGE;
    CHK(pos_check(p->m, BM_PLASMA_MAX_ABS));
    CHK(pos_check(p->weight, BM_PLASMA_MAX_ABS));
    CHK(pos_check(p->dt, BM_PLASMA_MAX_ABS));
    CHK(pos_check(p->eps0, BM_PLASMA_MAX_ABS));
    if (!isfinite(p->coulomb_log)) return BM_ERR_NONFINITE;
    if (p->coulomb_log != 0.0f &&
        !(p->coulomb_log >= BM_PLASMA_MIN_COULOMB_LOG &&
          p->coulomb_log <= 1.0e3f)) {
        return BM_ERR_RANGE;
    }
    double k0 = 0.0, c0 = 0.0;
    collide_consts(p, &k0, &c0);
    if (!isfinite(k0) || k0 > (double)PL_VAR_CAP || !isfinite(c0) ||
        fabs(c0) > 1.0e30) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Geometry, shapes, and the Yee gather
// ---------------------------------------------------------------------------

typedef struct geo {
    int32_t n[3];
    float inv[3], len[3], inv_len[3], d[3];
    int tsc, periodic;
} geo;

static void geo_init(geo *g, const bm_plasma_grid *grid, bm_plasma_shape s)
{
    g->n[0] = (int32_t)grid->nx;
    g->n[1] = (int32_t)grid->ny;
    g->n[2] = (int32_t)grid->nz;
    g->d[0] = grid->dx;
    g->d[1] = grid->dy;
    g->d[2] = grid->dz;
    for (int a = 0; a < 3; a++) {
        g->inv[a] = (float)(1.0 / (double)g->d[a]);
        const double l = (double)g->n[a] * g->d[a];
        g->len[a] = (float)l;
        g->inv_len[a] = (float)(1.0 / l);
    }
    g->tsc = s == BM_PLASMA_TSC;
    g->periodic = grid->bc == BM_PLASMA_PERIODIC;
}

static inline int width_of(int tsc) { return tsc ? 3 : 2; }

// 1D weights of a quantity at grid coordinate s: nodes b, b + 1 (CIC) or
// b .. b + 2 (TSC).
static inline int32_t shape_w(float s, int tsc, float *w)
{
    if (!tsc) {
        const float fl = floorf(s);
        const float f = s - fl;
        w[0] = 1.0f - f;
        w[1] = f;
        return (int32_t)fl;
    }
    const float r = floorf(s + 0.5f);
    const float f = s - r;
    const float a = 0.5f - f, c = 0.5f + f;
    w[0] = 0.5f * a * a;
    w[1] = 0.75f - f * f;
    w[2] = 0.5f * c * c;
    return (int32_t)r - 1;
}

static inline int32_t wrap_i(int32_t i, int32_t n)
{
    return i < 0 ? i + n : (i >= n ? i - n : i);
}

static inline int32_t clamp_i(int32_t i, int32_t n)
{
    return i < 0 ? 0 : (i >= n ? n - 1 : i);
}

static inline uint32_t pos_flags(const geo *g, const float *x)
{
    uint32_t f = 0u;
    for (int a = 0; a < 3; a++) {
        if (!fin(x[a])) return PL_F_NONFINITE;
        if (!(x[a] >= 0.0f && x[a] <= g->len[a])) f |= PL_F_RANGE;
    }
    return f;
}

static inline uint32_t vel_flags(const float *u)
{
    uint32_t f = 0u;
    for (int a = 0; a < 3; a++) {
        if (!fin(u[a])) return PL_F_NONFINITE;
        if (fabsf(u[a]) > BM_PLASMA_MAX_ABS) f |= PL_F_RANGE;
    }
    return f;
}

// Weights and grid offsets of one particle on each axis, integer and
// half-staggered: x offsets are indices, y offsets are indices times nx and
// z offsets indices times nx ny, so a node is f[ox + oy + oz].
typedef struct stencil6 {
    float w[2][3][3]; // [stagger][axis][point]
    int32_t o[2][3][3];
} stencil6;

static void stencil_make(const geo *g, const float *x, stencil6 *st)
{
    const int w = width_of(g->tsc);
    const int32_t mul[3] = {1, g->n[0], g->n[0] * g->n[1]};
    for (int a = 0; a < 3; a++) {
        const float s = x[a] * g->inv[a];
        for (int h = 0; h < 2; h++) {
            const int32_t b = shape_w(h ? s - 0.5f : s, g->tsc, st->w[h][a]);
            for (int t = 0; t < w; t++) {
                const int32_t i = g->periodic ? wrap_i(b + t, g->n[a])
                                              : clamp_i(b + t, g->n[a]);
                st->o[h][a][t] = i * mul[a];
            }
        }
    }
}

// One component at staggers (hx, hy, hz) on a W-point stencil.
static inline __attribute__((always_inline)) float
comp(const stencil6 *st, const float *f, int hx, int hy, int hz, const int w)
{
    const float *wx = st->w[hx][0], *wy = st->w[hy][1], *wz = st->w[hz][2];
    const int32_t *ox = st->o[hx][0], *oy = st->o[hy][1], *oz = st->o[hz][2];
    float acc = 0.0f;
    for (int k = 0; k < w; k++) {
        float az = 0.0f;
        for (int j = 0; j < w; j++) {
            const float *row = f + oz[k] + oy[j];
            float ax = wx[0] * row[ox[0]] + wx[1] * row[ox[1]];
            if (w == 3) ax += wx[2] * row[ox[2]];
            az += wy[j] * ax;
        }
        acc += wz[k] * az;
    }
    return acc;
}

static inline __attribute__((always_inline)) void
fields_w(const stencil6 *st, size_t cells, const float *e, const float *b,
         const float *b_uni, float *ep, float *bp, const int w)
{
    ep[0] = comp(st, e, 1, 0, 0, w);
    ep[1] = comp(st, e + cells, 0, 1, 0, w);
    ep[2] = comp(st, e + 2u * cells, 0, 0, 1, w);
    if (b == NULL) {
        bp[0] = b_uni[0];
        bp[1] = b_uni[1];
        bp[2] = b_uni[2];
        return;
    }
    bp[0] = comp(st, b, 0, 1, 1, w);
    bp[1] = comp(st, b + cells, 1, 0, 1, w);
    bp[2] = comp(st, b + 2u * cells, 1, 1, 0, w);
}

// E and B at a valid position; b == NULL takes the uniform b_uni. Each
// stencil width has its own fully unrolled copy.
static void fields_at(const geo *g, const float *x, const float *e,
                      const float *b, const float *b_uni, float *ep,
                      float *bp)
{
    stencil6 st;
    stencil_make(g, x, &st);
    const size_t cells = (size_t)g->n[0] * g->n[1] * g->n[2];
    if (g->tsc) {
        fields_w(&st, cells, e, b, b_uni, ep, bp, 3);
    } else {
        fields_w(&st, cells, e, b, b_uni, ep, bp, 2);
    }
}

// ---------------------------------------------------------------------------
// Gather
// ---------------------------------------------------------------------------

typedef struct part_stats {
    uint32_t flags;
    float mu, me, mb;
} part_stats;

typedef struct gather_job {
    geo g;
    const float *x, *e, *b;
    float *ep, *bp;
    uint32_t p0, p1, parts;
    part_stats st[BM_PLASMA_MAX_THREADS];
} gather_job;

static void gather_part(void *ctx, uint32_t t)
{
    gather_job *j = (gather_job *)ctx;
    const uint64_t span = (uint64_t)(j->p1 - j->p0);
    const uint32_t a = j->p0 + (uint32_t)(span * t / j->parts);
    const uint32_t b = j->p0 + (uint32_t)(span * (t + 1u) / j->parts);
    part_stats s = {0u, 0.0f, 0.0f, 0.0f};
    for (uint32_t p = a; p < b; p++) {
        const float *xp = j->x + (size_t)p * 3u;
        const uint32_t pf = pos_flags(&j->g, xp);
        s.flags |= pf;
        if ((s.flags & PL_F_NONFINITE) != 0u) break;
        if (pf != 0u) continue;
        float ev[3], bv[3];
        fields_at(&j->g, xp, j->e, j->b, NULL, ev, bv);
        const uint32_t of = fin3(ev) | fin3(bv);
        s.flags |= of;
        if (of != 0u) break;
        memcpy(j->ep + (size_t)p * 3u, ev, sizeof ev);
        memcpy(j->bp + (size_t)p * 3u, bv, sizeof bv);
        fmax_into(&s.me, hypot3f(ev[0], ev[1], ev[2]));
        fmax_into(&s.mb, hypot3f(bv[0], bv[1], bv[2]));
    }
    j->st[t] = s;
}

static part_stats stats_merge(const part_stats *s, uint32_t parts)
{
    part_stats r = {0u, 0.0f, 0.0f, 0.0f};
    for (uint32_t t = 0u; t < parts; t++) {
        r.flags |= s[t].flags;
        fmax_into(&r.mu, s[t].mu);
        fmax_into(&r.me, s[t].me);
        fmax_into(&r.mb, s[t].mb);
    }
    return r;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_plasma_gather_range(const float *x, const float *e, const float *b,
                           float *ep, float *bp,
                           const bm_plasma_gather_params *p, uint32_t p0,
                           uint32_t p1, float *stats)
{
    stats[0] = stats[1] = stats[2] = 0.0f;
    if (p1 <= p0) return BM_OK;
    gather_job j;
    memset(&j, 0, sizeof j);
    geo_init(&j.g, &p->grid, p->shape);
    j.x = x;
    j.e = e;
    j.b = b;
    j.ep = ep;
    j.bp = bp;
    j.p0 = p0;
    j.p1 = p1;
    j.parts = pl_threads(p->threads, (uint64_t)(p1 - p0),
                         PL_MIN_PARTICLES_PER_THREAD);
    pl_run(gather_part, &j, j.parts);
    const part_stats r = stats_merge(j.st, j.parts);
    stats[1] = r.me;
    stats[2] = r.mb;
    return flag_status(r.flags);
}

static inline size_t cells_of(const bm_plasma_grid *g)
{
    return (size_t)g->nx * g->ny * g->nz;
}

bm_status bm_cpu_plasma_gather_fields_f32(uint32_t n, const float *x,
                                          const float *e, const float *b,
                                          float *ep, float *bp,
                                          const bm_plasma_gather_params *p,
                                          bm_plasma_info *info)
{
    CHK(bm_plasma_gather_params_check(p));
    if (n > BM_PLASMA_MAX_PARTICLES) return BM_ERR_RANGE;
    if (info != NULL) memset(info, 0, sizeof *info);
    if (n == 0u) return BM_OK;
    if (x == NULL || e == NULL || b == NULL || ep == NULL || bp == NULL) {
        return BM_ERR_ARG;
    }
    const size_t m3 = (size_t)n * 12u, g3 = cells_of(&p->grid) * 12u;
    void *const outs[2] = {ep, bp};
    const size_t ol[2] = {m3, m3};
    const void *const ins[3] = {x, e, b};
    const size_t il[3] = {m3, g3, g3};
    if (alias_bad(outs, ol, NULL, 2, ins, il, 3)) return BM_ERR_ARG;
    float s[3];
    const bm_status st =
        bm_cpu_plasma_gather_range(x, e, b, ep, bp, p, 0u, n, s);
    if (st == BM_OK && info != NULL) {
        info->cpu_items = n;
        info->max_e = s[1];
        info->max_b = s[2];
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pushers, four particles per vector
// ---------------------------------------------------------------------------

typedef struct push_k {
    float h2, dt, inv_c;
    int classical, vay;
} push_k;

static void push_k_init(push_k *k, float q, float m, float dt, float c,
                        bm_plasma_pusher pusher)
{
    k->h2 = (float)((double)q * dt / (2.0 * m));
    k->dt = dt;
    k->classical = c <= 0.0f;
    k->inv_c = k->classical ? 0.0f : (float)(1.0 / (double)c);
    k->vay = pusher == BM_PLASMA_VAY;
}

static inline v4 vd(float a) { return vdupq_n_f32(a); }

static inline v4 dot4(const v4 *a, const v4 *b)
{
    return vfmaq_f32(vfmaq_f32(vmulq_f32(a[0], b[0]), a[1], b[1]), a[2], b[2]);
}

static inline void cross4(const v4 *a, const v4 *b, v4 *o)
{
    o[0] = vfmsq_f32(vmulq_f32(a[1], b[2]), a[2], b[1]);
    o[1] = vfmsq_f32(vmulq_f32(a[2], b[0]), a[0], b[2]);
    o[2] = vfmsq_f32(vmulq_f32(a[0], b[1]), a[1], b[0]);
}

// Overflow-proof |v| per vector element.
static inline v4 norm4(const v4 *v)
{
    const v4 m = vmaxq_f32(vmaxq_f32(vabsq_f32(v[0]), vabsq_f32(v[1])),
                           vabsq_f32(v[2]));
    const uint32x4_t big = vcgtq_f32(m, vd(PL_BIG_NORM));
    const v4 plain = vsqrtq_f32(dot4(v, v));
    const v4 im = vdivq_f32(vd(1.0f), m);
    const v4 s[3] = {vmulq_f32(v[0], im), vmulq_f32(v[1], im),
                     vmulq_f32(v[2], im)};
    return vbslq_f32(big, vmulq_f32(m, vsqrtq_f32(dot4(s, s))), plain);
}

// gamma = sqrt(1 + |u / c|^2), overflow-proof; 1 when classical.
static inline v4 gamma4(const push_k *k, const v4 *u)
{
    if (k->classical) return vd(1.0f);
    const v4 ic = vd(k->inv_c);
    const v4 w[3] = {vmulq_f32(u[0], ic), vmulq_f32(u[1], ic),
                     vmulq_f32(u[2], ic)};
    const v4 m = vmaxq_f32(vmaxq_f32(vabsq_f32(w[0]), vabsq_f32(w[1])),
                           vabsq_f32(w[2]));
    const uint32x4_t big = vcgtq_f32(m, vd(PL_BIG_NORM));
    const v4 plain = vsqrtq_f32(vaddq_f32(vd(1.0f), dot4(w, w)));
    return vbslq_f32(big, norm4(w), plain);
}

// u <- u^(n+1/2) from u^(n-1/2) and the fields; returns gamma(u^(n+1/2)).
static v4 push4(const push_k *k, v4 *u, const v4 *e, const v4 *b)
{
    const v4 h2 = vd(k->h2);
    if (!k->vay) {
        v4 um[3], t[3], s[3], w[3], c1[3], c2[3];
        for (int a = 0; a < 3; a++) um[a] = vfmaq_f32(u[a], e[a], h2);
        const v4 th = vdivq_f32(h2, gamma4(k, um));
        for (int a = 0; a < 3; a++) t[a] = vmulq_f32(b[a], th);
        const v4 sf = vdivq_f32(vd(2.0f), vaddq_f32(vd(1.0f), dot4(t, t)));
        for (int a = 0; a < 3; a++) s[a] = vmulq_f32(t[a], sf);
        cross4(um, t, c1);
        for (int a = 0; a < 3; a++) w[a] = vaddq_f32(um[a], c1[a]);
        cross4(w, s, c2);
        for (int a = 0; a < 3; a++) {
            u[a] = vfmaq_f32(vaddq_f32(um[a], c2[a]), e[a], h2);
        }
        return gamma4(k, u);
    }
    v4 v[3], vb[3], w[3], tau[3], t[3], wt[3], c[3], ts[3], ct[3];
    const v4 ig = vdivq_f32(vd(1.0f), gamma4(k, u));
    for (int a = 0; a < 3; a++) v[a] = vmulq_f32(u[a], ig);
    cross4(v, b, vb);
    const v4 h = vd(2.0f * k->h2);
    for (int a = 0; a < 3; a++) {
        w[a] = vfmaq_f32(vfmaq_f32(u[a], e[a], h), vb[a], h2);
        tau[a] = vmulq_f32(b[a], h2);
    }
    const v4 tau2 = dot4(tau, tau);
    v4 gn = vd(1.0f);
    if (!k->classical) {
        const v4 gw = gamma4(k, w);
        const v4 sigma = vfmsq_f32(vmulq_f32(gw, gw), vd(1.0f), tau2);
        const v4 ws = vmulq_f32(dot4(w, tau), vd(k->inv_c));
        const v4 x4 = vmulq_f32(vd(4.0f), vfmaq_f32(tau2, ws, ws));
        const v4 as = vabsq_f32(sigma);
        const uint32x4_t big = vcgtq_f32(as, vd(1.0e15f));
        const v4 r_plain = vsqrtq_f32(vfmaq_f32(x4, sigma, sigma));
        const v4 q = vdivq_f32(vdivq_f32(x4, as), as);
        const v4 r_big = vmulq_f32(as, vsqrtq_f32(vaddq_f32(vd(1.0f), q)));
        const v4 r = vbslq_f32(big, r_big, r_plain);
        const uint32x4_t pos = vcgeq_f32(sigma, vd(0.0f));
        const v4 g_pos = vmulq_f32(vd(0.5f), vaddq_f32(sigma, r));
        const v4 g_neg = vdivq_f32(vmulq_f32(vd(0.5f), x4), vsubq_f32(r, sigma));
        gn = vsqrtq_f32(vbslq_f32(pos, g_pos, g_neg));
    }
    const v4 ign = vdivq_f32(vd(1.0f), gn);
    for (int a = 0; a < 3; a++) t[a] = vmulq_f32(tau[a], ign);
    // u' = (w + (w . t) t + w x t) / (1 + |t|^2) evaluated as
    // w + (w + w x t) x t / (1 + |t|^2): the correction to w is O(t), so a
    // pure-B rotation keeps |u| to a few ulps over thousands of steps.
    const v4 sc = vdivq_f32(vd(1.0f), vaddq_f32(vd(1.0f), dot4(t, t)));
    cross4(w, t, wt);
    for (int a = 0; a < 3; a++) {
        c[a] = vaddq_f32(w[a], wt[a]);
        ts[a] = vmulq_f32(t[a], sc);
    }
    cross4(c, ts, ct);
    for (int a = 0; a < 3; a++) u[a] = vaddq_f32(w[a], ct[a]);
    return gamma4(k, u);
}

typedef struct push_job {
    geo g;
    push_k k;
    int mode; // 0: per-particle fields, 1: Yee grids, 2: Yee E + uniform B
    const float *x, *u, *e, *b;
    float *xo, *uo;
    float b_uni[3];
    uint32_t p0, p1, parts;
    part_stats st[BM_PLASMA_MAX_THREADS];
} push_job;

static void push_part(void *ctx, uint32_t t)
{
    push_job *j = (push_job *)ctx;
    const uint64_t span = (uint64_t)(j->p1 - j->p0);
    const uint32_t a = j->p0 + (uint32_t)(span * t / j->parts);
    const uint32_t b = j->p0 + (uint32_t)(span * (t + 1u) / j->parts);
    part_stats s = {0u, 0.0f, 0.0f, 0.0f};
    const geo *g = &j->g;
    for (uint32_t p = a; p < b; p += 4u) {
        const uint32_t cnt = (b - p) < 4u ? (b - p) : 4u;
        float xb[12] = {0}, ub[12] = {0}, eb[12] = {0}, bb[12] = {0};
        uint32_t lf[4] = {0u, 0u, 0u, 0u};
        for (uint32_t l = 0u; l < cnt; l++) {
            const size_t o = (size_t)(p + l) * 3u;
            memcpy(xb + 3u * l, j->x + o, 12u);
            memcpy(ub + 3u * l, j->u + o, 12u);
            const uint32_t pf = pos_flags(g, xb + 3u * l);
            lf[l] = pf | vel_flags(ub + 3u * l);
            if (j->mode == 0) {
                memcpy(eb + 3u * l, j->e + o, 12u);
                memcpy(bb + 3u * l, j->b + o, 12u);
                lf[l] |= fin3(eb + 3u * l) | fin3(bb + 3u * l);
            } else if (pf == 0u && (lf[l] & PL_F_NONFINITE) == 0u) {
                fields_at(g, xb + 3u * l, j->e, j->mode == 1 ? j->b : NULL,
                          j->b_uni, eb + 3u * l, bb + 3u * l);
                lf[l] |= fin3(eb + 3u * l) | fin3(bb + 3u * l);
            }
            if (lf[l] != 0u) {
                memset(xb + 3u * l, 0, 12u);
                memset(ub + 3u * l, 0, 12u);
                memset(eb + 3u * l, 0, 12u);
                memset(bb + 3u * l, 0, 12u);
            }
        }
        const float32x4x3_t X = vld3q_f32(xb), U = vld3q_f32(ub);
        const float32x4x3_t E = vld3q_f32(eb), B = vld3q_f32(bb);
        v4 x[3] = {X.val[0], X.val[1], X.val[2]};
        v4 u[3] = {U.val[0], U.val[1], U.val[2]};
        const v4 e[3] = {E.val[0], E.val[1], E.val[2]};
        const v4 bf[3] = {B.val[0], B.val[1], B.val[2]};
        const v4 gm = push4(&j->k, u, e, bf);
        const v4 f = vdivq_f32(vd(j->k.dt), gm);
        uint32x4_t nf = vmvnq_u32(vcleq_f32(vabsq_f32(gm), vd(FLT_MAX)));
        uint32x4_t rg = vdupq_n_u32(0u);
        for (int ax = 0; ax < 3; ax++) {
            x[ax] = vfmaq_f32(x[ax], u[ax], f);
            nf = vorrq_u32(nf, vmvnq_u32(vcleq_f32(vabsq_f32(u[ax]),
                                                    vd(FLT_MAX))));
            nf = vorrq_u32(nf, vmvnq_u32(vcleq_f32(vabsq_f32(x[ax]),
                                                    vd(FLT_MAX))));
            const v4 L = vd(g->len[ax]);
            if (g->periodic) {
                const v4 q = vmulq_f32(x[ax], vd(g->inv_len[ax]));
                nf = vorrq_u32(nf, vmvnq_u32(vcleq_f32(vabsq_f32(q),
                                                       vd(FLT_MAX))));
                v4 w = vfmsq_f32(x[ax], L, vrndmq_f32(q));
                const uint32x4_t out = vorrq_u32(vcgeq_f32(w, L),
                                                 vcltq_f32(w, vd(0.0f)));
                x[ax] = vbslq_f32(out, vd(0.0f), w);
            } else {
                const uint32x4_t lo = vcltq_f32(x[ax], vd(0.0f));
                x[ax] = vbslq_f32(lo, vnegq_f32(x[ax]), x[ax]);
                u[ax] = vbslq_f32(lo, vnegq_f32(u[ax]), u[ax]);
                const uint32x4_t hi = vcgtq_f32(x[ax], L);
                x[ax] = vbslq_f32(hi, vfmsq_f32(x[ax], vd(2.0f), L), x[ax]);
                x[ax] = vbslq_f32(hi, vnegq_f32(x[ax]), x[ax]);
                u[ax] = vbslq_f32(hi, vnegq_f32(u[ax]), u[ax]);
                rg = vorrq_u32(rg, vorrq_u32(vcltq_f32(x[ax], vd(0.0f)),
                                             vcgtq_f32(x[ax], L)));
            }
        }
        const v4 un = norm4(u);
        float32x4x3_t XO, UO;
        for (int ax = 0; ax < 3; ax++) {
            XO.val[ax] = x[ax];
            UO.val[ax] = u[ax];
        }
        float xs[12], us[12], nu[4];
        uint32_t nfl[4], rgl[4];
        vst3q_f32(xs, XO);
        vst3q_f32(us, UO);
        vst1q_f32(nu, un);
        vst1q_u32(nfl, nf);
        vst1q_u32(rgl, rg);
        for (uint32_t l = 0u; l < cnt; l++) {
            uint32_t fl = lf[l];
            if (fl == 0u) {
                if (nfl[l] != 0u) fl |= PL_F_NONFINITE;
                if (rgl[l] != 0u) fl |= PL_F_RANGE;
            }
            s.flags |= fl;
            if (fl != 0u) continue;
            const size_t o = (size_t)(p + l) * 3u;
            memcpy(j->xo + o, xs + 3u * l, 12u);
            memcpy(j->uo + o, us + 3u * l, 12u);
            fmax_into(&s.mu, nu[l]);
        }
        if ((s.flags & PL_F_NONFINITE) != 0u) break;
    }
    j->st[t] = s;
}

static void push_job_init(push_job *j, const bm_plasma_grid *grid,
                          bm_plasma_shape shape, bm_plasma_pusher pusher,
                          float q, float m, float dt, float c)
{
    memset(j, 0, sizeof *j);
    geo_init(&j->g, grid, shape);
    push_k_init(&j->k, q, m, dt, c, pusher);
}

static part_stats push_run(push_job *j, uint32_t threads)
{
    j->parts = pl_threads(threads, (uint64_t)(j->p1 - j->p0),
                          PL_MIN_PARTICLES_PER_THREAD);
    pl_run(push_part, j, j->parts);
    return stats_merge(j->st, j->parts);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_plasma_push_range(const float *x, const float *u, const float *e,
                         const float *b, float *xo, float *uo,
                         const bm_plasma_push_params *p, uint32_t p0,
                         uint32_t p1, float *stats)
{
    stats[0] = stats[1] = stats[2] = 0.0f;
    if (p1 <= p0) return BM_OK;
    push_job j;
    push_job_init(&j, &p->grid, p->shape, p->pusher, p->q, p->m, p->dt,
                  p->c);
    j.mode = (p->flags & BM_PLASMA_PUSH_GATHER) != 0u ? 1 : 0;
    j.x = x;
    j.u = u;
    j.e = e;
    j.b = b;
    j.xo = xo;
    j.uo = uo;
    j.p0 = p0;
    j.p1 = p1;
    const part_stats r = push_run(&j, p->threads);
    stats[0] = r.mu;
    return flag_status(r.flags);
}

bm_status bm_cpu_plasma_boris_push_f32(uint32_t n, const float *x,
                                       const float *u, const float *e,
                                       const float *b, float *xo, float *uo,
                                       const bm_plasma_push_params *p,
                                       bm_plasma_info *info)
{
    CHK(bm_plasma_push_params_check(p));
    if (n > BM_PLASMA_MAX_PARTICLES) return BM_ERR_RANGE;
    if (info != NULL) memset(info, 0, sizeof *info);
    if (n == 0u) return BM_OK;
    if (x == NULL || u == NULL || e == NULL || b == NULL || xo == NULL ||
        uo == NULL) {
        return BM_ERR_ARG;
    }
    const size_t m3 = (size_t)n * 12u;
    const size_t f3 = (p->flags & BM_PLASMA_PUSH_GATHER) != 0u
                          ? cells_of(&p->grid) * 12u
                          : m3;
    void *const outs[2] = {xo, uo};
    const size_t ol[2] = {m3, m3};
    const int same[2] = {0, 1};
    const void *const ins[4] = {x, u, e, b};
    const size_t il[4] = {m3, m3, f3, f3};
    if (alias_bad(outs, ol, same, 2, ins, il, 4)) return BM_ERR_ARG;
    float s[3];
    const bm_status st =
        bm_cpu_plasma_push_range(x, u, e, b, xo, uo, p, 0u, n, s);
    if (st == BM_OK && info != NULL) {
        info->cpu_items = n;
        info->max_u = s[0];
    }
    return st;
}

// ---------------------------------------------------------------------------
// Charge and Esirkepov current deposition
// ---------------------------------------------------------------------------

// Shape arrays of one particle on a common base per axis: the new position's
// weights (rho) and, with a current, both positions' weights on b .. b + 3.
typedef struct dep_st {
    int32_t b[3];      // common base (unwrapped) of the current stencil
    int32_t b1[3];     // base of the new position's weights
    float w1[3][3];    // new position's weights
    float s0[3][4];    // old weights on the common base
    float s1[3][4];    // new weights on the common base
} dep_st;

typedef struct dep_k {
    geo g;
    float qr, qj[3];
    int ext; // current stencil width per axis: 3 (CIC) or 4 (TSC)
    int want_j;
} dep_k;

static void dep_k_init(dep_k *k, const bm_plasma_grid *g,
                       bm_plasma_shape shape, float q, float dt, int want_j)
{
    memset(k, 0, sizeof *k);
    geo_init(&k->g, g, shape);
    const double dv = (double)g->dx * g->dy * g->dz;
    k->qr = (float)(q / dv);
    k->qj[0] = (float)(-(double)q / ((double)g->dy * g->dz * dt));
    k->qj[1] = (float)(-(double)q / ((double)g->dx * g->dz * dt));
    k->qj[2] = (float)(-(double)q / ((double)g->dx * g->dy * dt));
    k->ext = k->g.tsc ? 4 : 3;
    k->want_j = want_j;
}

// Stencil of one particle; returns flags (non-zero: skip the particle).
static uint32_t dep_stencil(const dep_k *k, const float *x0, const float *x1,
                            dep_st *st)
{
    const geo *g = &k->g;
    uint32_t f = pos_flags(g, x1);
    if (k->want_j) f |= pos_flags(g, x0);
    if (f != 0u) return f;
    const int w = width_of(g->tsc);
    for (int a = 0; a < 3; a++) {
        st->b1[a] = shape_w(x1[a] * g->inv[a], g->tsc, st->w1[a]);
        if (!k->want_j) {
            st->b[a] = st->b1[a];
            continue;
        }
        float w0[3];
        int32_t b0 = shape_w(x0[a] * g->inv[a], g->tsc, w0);
        const float dlt = x1[a] - x0[a];
        if (dlt < -0.5f * g->len[a]) b0 -= g->n[a];
        if (dlt > 0.5f * g->len[a]) b0 += g->n[a];
        const int32_t df = st->b1[a] - b0;
        if (df < -1 || df > 1) return PL_F_RANGE;
        const int32_t b = b0 < st->b1[a] ? b0 : st->b1[a];
        st->b[a] = b;
        for (int t = 0; t < 4; t++) st->s0[a][t] = st->s1[a][t] = 0.0f;
        for (int t = 0; t < w; t++) {
            st->s0[a][b0 - b + t] = w0[t];
            st->s1[a][st->b1[a] - b + t] = st->w1[a][t];
        }
    }
    return 0u;
}

static void dep_rho(const dep_k *k, const dep_st *st, float *rho)
{
    const geo *g = &k->g;
    const int w = width_of(g->tsc);
    int32_t ix[3], iy[3], iz[3];
    for (int t = 0; t < w; t++) {
        ix[t] = wrap_i(st->b1[0] + t, g->n[0]);
        iy[t] = wrap_i(st->b1[1] + t, g->n[1]);
        iz[t] = wrap_i(st->b1[2] + t, g->n[2]);
    }
    const size_t nx = (size_t)g->n[0], ny = (size_t)g->n[1];
    for (int kk = 0; kk < w; kk++) {
        const float wz = k->qr * st->w1[2][kk];
        for (int jj = 0; jj < w; jj++) {
            const float wyz = wz * st->w1[1][jj];
            float *row = rho + ((size_t)iz[kk] * ny + (size_t)iy[jj]) * nx;
            for (int ii = 0; ii < w; ii++) row[ix[ii]] += wyz * st->w1[0][ii];
        }
    }
}

// The Esirkepov current of one particle into j [3, cells].
static void dep_j(const dep_k *k, const dep_st *st, float *j)
{
    const geo *g = &k->g;
    const int E = k->ext;
    const size_t nx = (size_t)g->n[0], ny = (size_t)g->n[1];
    const size_t cells = nx * ny * (size_t)g->n[2];
    int32_t id[3][4];
    float ds[3][4], pc[3][4];
    for (int a = 0; a < 3; a++) {
        float acc = 0.0f;
        for (int t = 0; t < E; t++) {
            id[a][t] = wrap_i(st->b[a] + t, g->n[a]);
            ds[a][t] = st->s1[a][t] - st->s0[a][t];
            acc += ds[a][t];
            pc[a][t] = acc;
        }
    }
    const float third = 1.0f / 3.0f;
    for (int kk = 0; kk < E; kk++) {
        for (int jj = 0; jj < E; jj++) {
            const size_t row = ((size_t)id[2][kk] * ny + (size_t)id[1][jj]) *
                               nx;
            // Jx: P_x(i) A_yz(j, k).
            const float ayz =
                st->s0[1][jj] * st->s0[2][kk] +
                0.5f * (ds[1][jj] * st->s0[2][kk] + st->s0[1][jj] * ds[2][kk]) +
                third * ds[1][jj] * ds[2][kk];
            const float cx = k->qj[0] * ayz;
            for (int ii = 0; ii < E; ii++) {
                j[row + (size_t)id[0][ii]] += cx * pc[0][ii];
            }
            // Jy: P_y(j) A_xz(i, k); Jz: P_z(k) A_xy(i, j).
            for (int ii = 0; ii < E; ii++) {
                const float axz =
                    st->s0[0][ii] * st->s0[2][kk] +
                    0.5f * (ds[0][ii] * st->s0[2][kk] +
                            st->s0[0][ii] * ds[2][kk]) +
                    third * ds[0][ii] * ds[2][kk];
                const float axy =
                    st->s0[0][ii] * st->s0[1][jj] +
                    0.5f * (ds[0][ii] * st->s0[1][jj] +
                            st->s0[0][ii] * ds[1][jj]) +
                    third * ds[0][ii] * ds[1][jj];
                const size_t c = row + (size_t)id[0][ii];
                j[cells + c] += k->qj[1] * axz * pc[1][jj];
                j[2u * cells + c] += k->qj[2] * axy * pc[2][kk];
            }
        }
    }
}

// Particles bin by the wrapped z of their stencil base. Strips of whole
// z-planes run in two phases (even strips, then odd), so strips of one
// phase never write the same plane: a strip writes its planes and the next
// strip's first ext - 1, and every strip is at least ext planes wide.
typedef struct dep_job {
    dep_k k;
    uint32_t n;
    const float *x0, *x1;
    float *rho, *j;
    uint32_t parts, nz, nstrips, phase;
    uint32_t *home, *idx, *hist, *zoff;
    uint32_t strip_z[2u * BM_PLASMA_MAX_THREADS + 1u];
    uint32_t pflags[BM_PLASMA_MAX_THREADS];
} dep_job;

static void dep_hist_part(void *ctx, uint32_t t)
{
    dep_job *j = (dep_job *)ctx;
    const uint32_t a = (uint32_t)((uint64_t)j->n * t / j->parts);
    const uint32_t b = (uint32_t)((uint64_t)j->n * (t + 1u) / j->parts);
    uint32_t *h = j->hist + (size_t)t * j->nz;
    memset(h, 0, (size_t)j->nz * sizeof(uint32_t));
    uint32_t flags = 0u;
    for (uint32_t p = a; p < b; p++) {
        dep_st st;
        const float *x0 = j->x0 != NULL ? j->x0 + (size_t)p * 3u : NULL;
        const uint32_t f = dep_stencil(&j->k, x0, j->x1 + (size_t)p * 3u, &st);
        flags |= f;
        if (f != 0u) {
            j->home[p] = PL_NO_CELL;
            continue;
        }
        const uint32_t z = (uint32_t)wrap_i(st.b[2], j->k.g.n[2]);
        j->home[p] = z;
        h[z]++;
    }
    j->pflags[t] = flags;
}

static void dep_scatter_part(void *ctx, uint32_t t)
{
    dep_job *j = (dep_job *)ctx;
    const uint32_t a = (uint32_t)((uint64_t)j->n * t / j->parts);
    const uint32_t b = (uint32_t)((uint64_t)j->n * (t + 1u) / j->parts);
    uint32_t *h = j->hist + (size_t)t * j->nz;
    for (uint32_t p = a; p < b; p++) {
        const uint32_t z = j->home[p];
        if (z != PL_NO_CELL) j->idx[h[z]++] = p;
    }
}

static void dep_strip_part(void *ctx, uint32_t t)
{
    dep_job *j = (dep_job *)ctx;
    const uint32_t s = 2u * t + j->phase;
    if (s >= j->nstrips) return;
    const uint32_t q0 = j->zoff[j->strip_z[s]];
    const uint32_t q1 = j->zoff[j->strip_z[s + 1u]];
    for (uint32_t q = q0; q < q1; q++) {
        const uint32_t p = j->idx[q];
        dep_st st;
        const float *x0 = j->x0 != NULL ? j->x0 + (size_t)p * 3u : NULL;
        (void)dep_stencil(&j->k, x0, j->x1 + (size_t)p * 3u, &st);
        if (j->rho != NULL) dep_rho(&j->k, &st, j->rho);
        if (j->j != NULL) dep_j(&j->k, &st, j->j);
    }
}

typedef struct zero_job {
    float *a, *b;
    size_t na, nb;
    uint32_t parts;
} zero_job;

static void zero_part(void *ctx, uint32_t t)
{
    zero_job *z = (zero_job *)ctx;
    if (z->a != NULL) {
        const size_t lo = z->na * t / z->parts, hi = z->na * (t + 1u) / z->parts;
        memset(z->a + lo, 0, (hi - lo) * sizeof(float));
    }
    if (z->b != NULL) {
        const size_t lo = z->nb * t / z->parts, hi = z->nb * (t + 1u) / z->parts;
        memset(z->b + lo, 0, (hi - lo) * sizeof(float));
    }
}

static void zero_grids(float *a, size_t na, float *b, size_t nb,
                       uint32_t threads)
{
    zero_job z = {a, b, na, nb, 1u};
    z.parts = pl_threads(threads, (uint64_t)(na + nb), PL_MIN_CELLS_PER_THREAD);
    pl_run(zero_part, &z, z.parts);
}

typedef struct finite_job {
    const float *a;
    size_t na;
    uint32_t parts;
    uint32_t bad[BM_PLASMA_MAX_THREADS];
} finite_job;

static void finite_part(void *ctx, uint32_t t)
{
    finite_job *f = (finite_job *)ctx;
    const size_t lo = f->na * t / f->parts, hi = f->na * (t + 1u) / f->parts;
    uint32_t bad = 0u;
    for (size_t i = lo; i < hi; i++) bad |= fin(f->a[i]) ? 0u : 1u;
    f->bad[t] = bad;
}

static int grid_finite(const float *a, size_t na, uint32_t threads)
{
    finite_job f;
    memset(&f, 0, sizeof f);
    f.a = a;
    f.na = na;
    f.parts = pl_threads(threads, (uint64_t)na, PL_MIN_CELLS_PER_THREAD);
    pl_run(finite_part, &f, f.parts);
    for (uint32_t t = 0u; t < f.parts; t++) {
        if (f.bad[t] != 0u) return 0;
    }
    return 1;
}

static size_t dep_scratch_bytes(uint32_t n, uint32_t nz)
{
    return (size_t)n * 8u +
           ((size_t)BM_PLASMA_MAX_THREADS * nz + nz + 1u) * sizeof(uint32_t);
}

// Largest single-particle contribution to any cell times n, against
// FLT_MAX / 4: below it no accumulated value can overflow.
static int dep_bounded(const dep_k *k, uint32_t n)
{
    double m = fabs((double)k->qr);
    for (int a = 0; a < 3; a++) {
        const double v = fabs((double)k->qj[a]);
        if (k->want_j && v > m) m = v;
    }
    return m * (double)n * 4.0 < (double)FLT_MAX / 4.0;
}

// rho and/or j (either may be NULL) from n particles; x0 is required with j.
static bm_status deposit_run(uint32_t n, const float *x0, const float *x1,
                             float *rho, float *j,
                             const bm_plasma_grid *grid,
                             bm_plasma_shape shape, float q, float dt,
                             uint32_t threads, void *scr)
{
    dep_job jb;
    memset(&jb, 0, sizeof jb);
    dep_k_init(&jb.k, grid, shape, q, dt, j != NULL);
    jb.n = n;
    jb.x0 = j != NULL ? x0 : NULL;
    jb.x1 = x1;
    jb.rho = rho;
    jb.j = j;
    jb.nz = grid->nz;
    const size_t cells = cells_of(grid);
    zero_grids(rho, rho != NULL ? cells : 0u, j, j != NULL ? 3u * cells : 0u,
               threads);
    if (n == 0u) return BM_OK;
    const uint32_t ext = (uint32_t)jb.k.ext;
    jb.parts = pl_threads(threads, n, PL_MIN_PARTICLES_PER_THREAD);
    uint32_t strips = 2u * jb.parts;
    if (strips > jb.nz / ext) strips = jb.nz / ext;
    strips &= ~1u;
    uint32_t flags = 0u;
    if (jb.parts == 1u || strips < 2u) {
        for (uint32_t p = 0u; p < n; p++) {
            dep_st st;
            const float *xo = jb.x0 != NULL ? jb.x0 + (size_t)p * 3u : NULL;
            const uint32_t f = dep_stencil(&jb.k, xo, x1 + (size_t)p * 3u, &st);
            flags |= f;
            if ((flags & PL_F_NONFINITE) != 0u) break;
            if (f != 0u) continue;
            if (rho != NULL) dep_rho(&jb.k, &st, rho);
            if (j != NULL) dep_j(&jb.k, &st, j);
        }
    } else {
        uint32_t *u32 = (uint32_t *)scr;
        jb.home = u32;
        jb.idx = u32 + n;
        jb.hist = jb.idx + n;
        jb.zoff = jb.hist + (size_t)BM_PLASMA_MAX_THREADS * jb.nz;
        pl_run(dep_hist_part, &jb, jb.parts);
        for (uint32_t t = 0u; t < jb.parts; t++) flags |= jb.pflags[t];
        if ((flags & PL_F_NONFINITE) == 0u) {
            uint32_t run = 0u;
            for (uint32_t z = 0u; z < jb.nz; z++) {
                jb.zoff[z] = run;
                for (uint32_t t = 0u; t < jb.parts; t++) {
                    uint32_t *h = jb.hist + (size_t)t * jb.nz + z;
                    const uint32_t c = *h;
                    *h = run;
                    run += c;
                }
            }
            jb.zoff[jb.nz] = run;
            pl_run(dep_scatter_part, &jb, jb.parts);
            jb.nstrips = strips;
            for (uint32_t s = 0u; s <= strips; s++) {
                jb.strip_z[s] = (uint32_t)((uint64_t)jb.nz * s / strips);
            }
            for (jb.phase = 0u; jb.phase < 2u; jb.phase++) {
                pl_run(dep_strip_part, &jb, strips / 2u);
            }
        }
    }
    if ((flags & PL_F_NONFINITE) == 0u && !dep_bounded(&jb.k, n)) {
        if ((rho != NULL && !grid_finite(rho, cells, threads)) ||
            (j != NULL && !grid_finite(j, 3u * cells, threads))) {
            flags |= PL_F_NONFINITE;
        }
    }
    return flag_status(flags);
}

bm_status bm_cpu_plasma_deposit_f32(uint32_t n, const float *x0,
                                    const float *x1, float *rho, float *j,
                                    const bm_plasma_deposit_params *p)
{
    CHK(bm_plasma_deposit_params_check(p));
    if (n > BM_PLASMA_MAX_PARTICLES) return BM_ERR_RANGE;
    if (rho == NULL && j == NULL) return BM_ERR_ARG;
    if (n > 0u && (x1 == NULL || (j != NULL && x0 == NULL))) {
        return BM_ERR_ARG;
    }
    const size_t m3 = (size_t)n * 12u, cells = cells_of(&p->grid);
    void *const outs[2] = {rho, j};
    const size_t ol[2] = {cells * 4u, cells * 12u};
    const void *const ins[2] = {j != NULL ? x0 : NULL, x1};
    const size_t il[2] = {m3, m3};
    if (alias_bad(outs, ol, NULL, 2, ins, il, 2)) return BM_ERR_ARG;
    int slot = -1;
    void *scr = scratch_borrow(dep_scratch_bytes(n, p->grid.nz), &slot);
    if (scr == NULL) return BM_ERR_MEMORY;
    const bm_status st = deposit_run(n, x0, x1, rho, j, &p->grid, p->shape,
                                     p->q, p->dt, p->threads, scr);
    scratch_release(slot, scr);
    return st;
}

// ---------------------------------------------------------------------------
// Yee field updates and diagnostics
// ---------------------------------------------------------------------------

typedef struct yee_job {
    uint32_t nx, ny, nz, parts;
    float *e, *b;
    const float *j;
    float cb[3];     // B -= cb[a] * difference along axis a
    float ce[3], cj; // E += ce[a] * difference - cj * J
    int which;       // 0: B half-step, 1: E step
    uint32_t bad[BM_PLASMA_MAX_THREADS];
} yee_job;

static void yee_part(void *ctx, uint32_t t)
{
    yee_job *y = (yee_job *)ctx;
    const uint32_t z0 = (uint32_t)((uint64_t)y->nz * t / y->parts);
    const uint32_t z1 = (uint32_t)((uint64_t)y->nz * (t + 1u) / y->parts);
    const size_t nx = y->nx, ny = y->ny, cells = nx * ny * y->nz;
    float *ex = y->e, *ey = y->e + cells, *ez = y->e + 2u * cells;
    float *bx = y->b, *by = y->b + cells, *bz = y->b + 2u * cells;
    uint32_t bad = 0u;
    for (uint32_t k = z0; k < z1; k++) {
        const uint32_t kp = k + 1u == y->nz ? 0u : k + 1u;
        const uint32_t km = k == 0u ? y->nz - 1u : k - 1u;
        for (uint32_t jj = 0u; jj < y->ny; jj++) {
            const uint32_t jp = jj + 1u == y->ny ? 0u : jj + 1u;
            const uint32_t jm = jj == 0u ? y->ny - 1u : jj - 1u;
            const size_t r = ((size_t)k * ny + jj) * nx;
            const size_t rjp = ((size_t)k * ny + jp) * nx;
            const size_t rjm = ((size_t)k * ny + jm) * nx;
            const size_t rkp = ((size_t)kp * ny + jj) * nx;
            const size_t rkm = ((size_t)km * ny + jj) * nx;
            for (uint32_t i = 0u; i < y->nx; i++) {
                const uint32_t ip = i + 1u == y->nx ? 0u : i + 1u;
                const uint32_t im = i == 0u ? y->nx - 1u : i - 1u;
                const size_t c = r + i;
                if (y->which == 0) {
                    const float cx = y->cb[1] * (ez[rjp + i] - ez[c]) -
                                     y->cb[2] * (ey[rkp + i] - ey[c]);
                    const float cy = y->cb[2] * (ex[rkp + i] - ex[c]) -
                                     y->cb[0] * (ez[r + ip] - ez[c]);
                    const float cz = y->cb[0] * (ey[r + ip] - ey[c]) -
                                     y->cb[1] * (ex[rjp + i] - ex[c]);
                    bx[c] -= cx;
                    by[c] -= cy;
                    bz[c] -= cz;
                    bad |= (fin(bx[c]) && fin(by[c]) && fin(bz[c])) ? 0u : 1u;
                } else {
                    const float cx = y->ce[1] * (bz[c] - bz[rjm + i]) -
                                     y->ce[2] * (by[c] - by[rkm + i]);
                    const float cy = y->ce[2] * (bx[c] - bx[rkm + i]) -
                                     y->ce[0] * (bz[c] - bz[r + im]);
                    const float cz = y->ce[0] * (by[c] - by[r + im]) -
                                     y->ce[1] * (bx[c] - bx[rjm + i]);
                    ex[c] += cx - y->cj * y->j[c];
                    ey[c] += cy - y->cj * y->j[cells + c];
                    ez[c] += cz - y->cj * y->j[2u * cells + c];
                    bad |= (fin(ex[c]) && fin(ey[c]) && fin(ez[c])) ? 0u : 1u;
                }
            }
        }
    }
    y->bad[t] = bad;
}

// Writes into a z-plane read only neighbors' old values of the other field,
// so planes update independently.
static uint32_t yee_run(yee_job *y)
{
    pl_run(yee_part, y, y->parts);
    uint32_t bad = 0u;
    for (uint32_t t = 0u; t < y->parts; t++) bad |= y->bad[t];
    return bad ? PL_F_NONFINITE : 0u;
}

typedef struct energy_job {
    const float *a, *b; // particle u [n, 3] or grid E and B [3, cells]
    size_t n;
    double c2;
    float inv_c;
    uint32_t parts;
    double sum[BM_PLASMA_MAX_THREADS], sum2[BM_PLASMA_MAX_THREADS];
    float mx[BM_PLASMA_MAX_THREADS], mx2[BM_PLASMA_MAX_THREADS];
} energy_job;

// Particles: sum |u|^2 / (gamma + 1) and max |u|.
static void ke_part(void *ctx, uint32_t t)
{
    energy_job *e = (energy_job *)ctx;
    const size_t lo = e->n * t / e->parts, hi = e->n * (t + 1u) / e->parts;
    double s = 0.0;
    float mx = 0.0f;
    for (size_t p = lo; p < hi; p++) {
        const double x = e->a[3u * p], y = e->a[3u * p + 1u],
                     z = e->a[3u * p + 2u];
        const double u2 = x * x + y * y + z * z;
        const double g = sqrt(1.0 + u2 * e->c2);
        s += u2 / (g + 1.0);
        fmax_into(&mx, hypot3f(e->a[3u * p], e->a[3u * p + 1u],
                               e->a[3u * p + 2u]));
    }
    e->sum[t] = s;
    e->mx[t] = mx;
}

// Grid: sum |E|^2, sum |B|^2, max |E|, max |B| (b optional).
static void fe_part(void *ctx, uint32_t t)
{
    energy_job *e = (energy_job *)ctx;
    const size_t lo = e->n * t / e->parts, hi = e->n * (t + 1u) / e->parts;
    double se = 0.0, sb = 0.0;
    float me = 0.0f, mb = 0.0f;
    const size_t n = e->n;
    for (size_t c = lo; c < hi; c++) {
        const float x = e->a[c], y = e->a[n + c], z = e->a[2u * n + c];
        se += (double)x * x + (double)y * y + (double)z * z;
        fmax_into(&me, hypot3f(x, y, z));
        if (e->b != NULL) {
            const float u = e->b[c], v = e->b[n + c], w = e->b[2u * n + c];
            sb += (double)u * u + (double)v * v + (double)w * w;
            fmax_into(&mb, hypot3f(u, v, w));
        }
    }
    e->sum[t] = se;
    e->sum2[t] = sb;
    e->mx[t] = me;
    e->mx2[t] = mb;
}

static void particle_energy(uint32_t n, const float *u, float m, float c,
                            uint32_t threads, double *ke, float *mu)
{
    energy_job e;
    memset(&e, 0, sizeof e);
    e.a = u;
    e.n = n;
    e.c2 = c > 0.0f ? 1.0 / ((double)c * c) : 0.0;
    e.parts = pl_threads(threads, n, PL_MIN_PARTICLES_PER_THREAD);
    pl_run(ke_part, &e, e.parts);
    double s = 0.0;
    float mx = 0.0f;
    for (uint32_t t = 0u; t < e.parts; t++) {
        s += e.sum[t];
        fmax_into(&mx, e.mx[t]);
    }
    *ke = (double)m * s;
    *mu = mx;
}

static void grid_energy(const bm_plasma_grid *g, const float *ef,
                        const float *bf, float eps0, float c,
                        uint32_t threads, double *fe, float *me, float *mb)
{
    energy_job e;
    memset(&e, 0, sizeof e);
    e.a = ef;
    e.b = bf;
    e.n = cells_of(g);
    e.parts = pl_threads(threads, e.n, PL_MIN_CELLS_PER_THREAD);
    pl_run(fe_part, &e, e.parts);
    double se = 0.0, sb = 0.0;
    float mxe = 0.0f, mxb = 0.0f;
    for (uint32_t t = 0u; t < e.parts; t++) {
        se += e.sum[t];
        sb += e.sum2[t];
        fmax_into(&mxe, e.mx[t]);
        fmax_into(&mxb, e.mx2[t]);
    }
    const double dv = (double)g->dx * g->dy * g->dz;
    *fe = 0.5 * (double)eps0 * dv * (se + (double)c * c * sb);
    *me = mxe;
    *mb = mxb;
}

static int info_finite(const bm_plasma_info *info)
{
    return isfinite(info->max_u) && isfinite(info->max_e) &&
           isfinite(info->max_b) && isfinite(info->kinetic_energy) &&
           isfinite(info->field_energy);
}

// ---------------------------------------------------------------------------
// Electromagnetic PIC step
// ---------------------------------------------------------------------------

static bm_status steps_alias(void *const *outs, const size_t *ol, int no)
{
    for (int o = 0; o < no; o++) {
        for (int q = o + 1; q < no; q++) {
            if (overlap(outs[o], ol[o], outs[q], ol[q])) return BM_ERR_ARG;
        }
    }
    return BM_OK;
}

bm_status bm_cpu_plasma_em_pic_step_f32(uint32_t n, float *x, float *u,
                                        float *e, float *b, float *j,
                                        const bm_plasma_em_params *p,
                                        bm_plasma_info *info)
{
    CHK(bm_plasma_em_params_check(p));
    if (n > BM_PLASMA_MAX_PARTICLES) return BM_ERR_RANGE;
    if (info != NULL) memset(info, 0, sizeof *info);
    if (e == NULL || b == NULL || j == NULL) return BM_ERR_ARG;
    if (n > 0u && (x == NULL || u == NULL)) return BM_ERR_ARG;
    const bm_plasma_grid *g = &p->grid;
    const size_t m3 = (size_t)n * 12u, cells = cells_of(g);
    void *const outs[5] = {x, u, e, b, j};
    const size_t ol[5] = {m3, m3, cells * 12u, cells * 12u, cells * 12u};
    CHK(steps_alias(outs, ol, 5));
    int slot = -1;
    const size_t xo_b = ((size_t)n * 12u + 63u) & ~(size_t)63u;
    void *scr = scratch_borrow(xo_b + dep_scratch_bytes(n, g->nz), &slot);
    if (scr == NULL) return BM_ERR_MEMORY;
    float *xo = (float *)scr;
    void *dscr = (char *)scr + xo_b;
    push_job pj;
    push_job_init(&pj, g, p->shape, p->pusher, p->q, p->m, p->dt, p->c);
    pj.mode = 1;
    pj.x = xo;
    pj.u = u;
    pj.e = e;
    pj.b = b;
    pj.xo = x;
    pj.uo = u;
    pj.p0 = 0u;
    pj.p1 = n;
    yee_job yb, ye;
    memset(&yb, 0, sizeof yb);
    yb.nx = g->nx;
    yb.ny = g->ny;
    yb.nz = g->nz;
    yb.e = e;
    yb.b = b;
    yb.j = j;
    yb.parts = pl_threads(p->threads, cells, PL_MIN_CELLS_PER_THREAD);
    ye = yb;
    const double hdt = 0.5 * p->dt, c2dt = (double)p->c * p->c * p->dt;
    const double dd[3] = {g->dx, g->dy, g->dz};
    for (int a = 0; a < 3; a++) {
        yb.cb[a] = (float)(hdt / dd[a]);
        ye.ce[a] = (float)(c2dt / dd[a]);
    }
    ye.cj = (float)((double)p->dt / p->eps0);
    yb.which = 0;
    ye.which = 1;
    uint32_t flags = 0u;
    for (uint32_t s = 0u; s < p->n_substeps; s++) {
        if (n > 0u) {
            memcpy(xo, x, (size_t)n * 12u);
            flags |= push_run(&pj, p->threads).flags;
            if ((flags & PL_F_NONFINITE) != 0u) break;
        }
        const bm_status ds = deposit_run(n, xo, x, NULL, j, g, p->shape, p->q,
                                         p->dt, p->threads, dscr);
        if (ds == BM_ERR_NONFINITE) flags |= PL_F_NONFINITE;
        if (ds == BM_ERR_RANGE) flags |= PL_F_RANGE;
        flags |= yee_run(&yb);
        flags |= yee_run(&ye);
        flags |= yee_run(&yb);
        if ((flags & PL_F_NONFINITE) != 0u) break;
    }
    scratch_release(slot, scr);
    bm_status st = flag_status(flags);
    if (st == BM_OK && info != NULL) {
        info->cpu_items = n;
        particle_energy(n, u, p->m, p->c, p->threads, &info->kinetic_energy,
                        &info->max_u);
        grid_energy(g, e, b, p->eps0, p->c, p->threads, &info->field_energy,
                    &info->max_e, &info->max_b);
        if (!info_finite(info)) st = BM_ERR_NONFINITE;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Electrostatic PIC step
// ---------------------------------------------------------------------------

// 1 / (eps0 K^2) per axis term of the 7-point eigenvalue, by wave number.
static void es_kterms(const bm_plasma_grid *g, float *kx, float *ky,
                      float *kz)
{
    const uint32_t n[3] = {g->nx, g->ny, g->nz};
    const double d[3] = {g->dx, g->dy, g->dz};
    float *out[3] = {kx, ky, kz};
    const uint32_t cnt[3] = {g->nx / 2u + 1u, g->ny, g->nz};
    for (int a = 0; a < 3; a++) {
        for (uint32_t k = 0u; k < cnt[a]; k++) {
            const double s = 2.0 * sin(PL_PI * (double)k / n[a]) / d[a];
            out[a][k] = (float)(s * s);
        }
    }
}

typedef struct pois_job {
    bm_cfloat *rh;
    const float *kx, *ky, *kz;
    uint32_t hx, ny, nz, parts;
    float inv_eps0;
} pois_job;

static void pois_part(void *ctx, uint32_t t)
{
    pois_job *p = (pois_job *)ctx;
    const uint32_t z0 = (uint32_t)((uint64_t)p->nz * t / p->parts);
    const uint32_t z1 = (uint32_t)((uint64_t)p->nz * (t + 1u) / p->parts);
    for (uint32_t k = z0; k < z1; k++) {
        for (uint32_t jj = 0u; jj < p->ny; jj++) {
            bm_cfloat *row = p->rh + ((size_t)k * p->ny + jj) * p->hx;
            const float kyz = p->ky[jj] + p->kz[k];
            for (uint32_t i = 0u; i < p->hx; i++) {
                const float k2 = p->kx[i] + kyz;
                const float s = k2 > 0.0f ? p->inv_eps0 / k2 : 0.0f;
                row[i].re *= s;
                row[i].im *= s;
            }
        }
    }
}

typedef struct grad_job {
    const float *phi;
    float *e;
    uint32_t nx, ny, nz, parts;
    float inv[3];
    uint32_t bad[BM_PLASMA_MAX_THREADS];
} grad_job;

static void grad_part(void *ctx, uint32_t t)
{
    grad_job *g = (grad_job *)ctx;
    const uint32_t z0 = (uint32_t)((uint64_t)g->nz * t / g->parts);
    const uint32_t z1 = (uint32_t)((uint64_t)g->nz * (t + 1u) / g->parts);
    const size_t nx = g->nx, ny = g->ny, cells = nx * ny * g->nz;
    uint32_t bad = 0u;
    for (uint32_t k = z0; k < z1; k++) {
        const uint32_t kp = k + 1u == g->nz ? 0u : k + 1u;
        for (uint32_t jj = 0u; jj < g->ny; jj++) {
            const uint32_t jp = jj + 1u == g->ny ? 0u : jj + 1u;
            const size_t r = ((size_t)k * ny + jj) * nx;
            const size_t rjp = ((size_t)k * ny + jp) * nx;
            const size_t rkp = ((size_t)kp * ny + jj) * nx;
            for (uint32_t i = 0u; i < g->nx; i++) {
                const uint32_t ip = i + 1u == g->nx ? 0u : i + 1u;
                const size_t c = r + i;
                const float p0 = g->phi[c];
                const float ex = (p0 - g->phi[r + ip]) * g->inv[0];
                const float ey = (p0 - g->phi[rjp + i]) * g->inv[1];
                const float ez = (p0 - g->phi[rkp + i]) * g->inv[2];
                g->e[c] = ex;
                g->e[cells + c] = ey;
                g->e[2u * cells + c] = ez;
                bad |= (fin(ex) && fin(ey) && fin(ez)) ? 0u : 1u;
            }
        }
    }
    g->bad[t] = bad;
}

bm_status bm_cpu_plasma_es_pic_step_f32(uint32_t n, float *x, float *u,
                                        float *rho, float *phi, float *e,
                                        const bm_plasma_es_params *p,
                                        bm_plasma_info *info)
{
    CHK(bm_plasma_es_params_check(p));
    if (n > BM_PLASMA_MAX_PARTICLES) return BM_ERR_RANGE;
    if (info != NULL) memset(info, 0, sizeof *info);
    if (rho == NULL || phi == NULL || e == NULL) return BM_ERR_ARG;
    if (n > 0u && (x == NULL || u == NULL)) return BM_ERR_ARG;
    const bm_plasma_grid *g = &p->grid;
    const size_t m3 = (size_t)n * 12u, cells = cells_of(g);
    void *const outs[5] = {x, u, rho, phi, e};
    const size_t ol[5] = {m3, m3, cells * 4u, cells * 4u, cells * 12u};
    CHK(steps_alias(outs, ol, 5));
    const uint32_t hx = g->nx / 2u + 1u;
    const size_t spec_b =
        (((size_t)g->nz * g->ny * hx * sizeof(bm_cfloat)) + 63u) & ~(size_t)63u;
    const size_t k_b =
        (((size_t)hx + g->ny + g->nz) * sizeof(float) + 63u) & ~(size_t)63u;
    int slot = -1;
    void *scr = scratch_borrow(spec_b + k_b + dep_scratch_bytes(n, g->nz),
                               &slot);
    if (scr == NULL) return BM_ERR_MEMORY;
    bm_cfloat *spec = (bm_cfloat *)scr;
    float *kx = (float *)((char *)scr + spec_b);
    float *ky = kx + hx, *kz = ky + g->ny;
    void *dscr = (char *)scr + spec_b + k_b;
    es_kterms(g, kx, ky, kz);
    const bm_grid3d_fft_desc fwd = {g->nz, g->ny, g->nx, BM_GRID3D_FFT_FORWARD,
                                    BM_GRID3D_FFT_SCALE_NONE};
    const bm_grid3d_fft_desc inv = {g->nz, g->ny, g->nx, BM_GRID3D_FFT_INVERSE,
                                    BM_GRID3D_FFT_SCALE_INV_N};
    pois_job pj = {spec, kx, ky, kz, hx, g->ny, g->nz, 1u,
                   (float)(1.0 / (double)p->eps0)};
    pj.parts = pl_threads(p->threads, (uint64_t)hx * g->ny * g->nz,
                          PL_MIN_CELLS_PER_THREAD);
    grad_job gj;
    memset(&gj, 0, sizeof gj);
    gj.phi = phi;
    gj.e = e;
    gj.nx = g->nx;
    gj.ny = g->ny;
    gj.nz = g->nz;
    gj.inv[0] = (float)(1.0 / (double)g->dx);
    gj.inv[1] = (float)(1.0 / (double)g->dy);
    gj.inv[2] = (float)(1.0 / (double)g->dz);
    gj.parts = pl_threads(p->threads, cells, PL_MIN_CELLS_PER_THREAD);
    push_job pu;
    push_job_init(&pu, g, p->shape, p->pusher, p->q, p->m, p->dt, p->c);
    pu.mode = 2;
    pu.x = x;
    pu.u = u;
    pu.e = e;
    pu.xo = x;
    pu.uo = u;
    memcpy(pu.b_uni, p->b_ext, sizeof pu.b_uni);
    pu.p0 = 0u;
    pu.p1 = n;
    uint32_t flags = 0u;
    bm_status st = BM_OK;
    for (uint32_t s = 0u; s < p->n_substeps && st == BM_OK; s++) {
        const bm_status ds = deposit_run(n, NULL, x, rho, NULL, g, p->shape,
                                         p->q, p->dt, p->threads, dscr);
        if (ds == BM_ERR_NONFINITE) flags |= PL_F_NONFINITE;
        if (ds == BM_ERR_RANGE) flags |= PL_F_RANGE;
        st = bm_cpu_grid3d_fft_r2c(&fwd, rho, spec, p->threads);
        if (st != BM_OK) break;
        pl_run(pois_part, &pj, pj.parts);
        st = bm_cpu_grid3d_fft_c2r(&inv, spec, phi, p->threads);
        if (st != BM_OK) break;
        pl_run(grad_part, &gj, gj.parts);
        for (uint32_t t = 0u; t < gj.parts; t++) {
            if (gj.bad[t] != 0u) flags |= PL_F_NONFINITE;
        }
        if (n > 0u && (flags & PL_F_NONFINITE) == 0u) {
            flags |= push_run(&pu, p->threads).flags;
        }
        if ((flags & PL_F_NONFINITE) != 0u) break;
    }
    scratch_release(slot, scr);
    if (st != BM_OK) return st;
    st = flag_status(flags);
    if (st == BM_OK && info != NULL) {
        info->cpu_items = n;
        particle_energy(n, u, p->m, p->c, p->threads, &info->kinetic_energy,
                        &info->max_u);
        grid_energy(g, e, NULL, p->eps0, 0.0f, p->threads, &info->field_energy,
                    &info->max_e, &info->max_b);
        info->max_b = hypot3f(p->b_ext[0], p->b_ext[1], p->b_ext[2]);
        if (!info_finite(info)) st = BM_ERR_NONFINITE;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Takizuka-Abe binary collisions
// ---------------------------------------------------------------------------

static inline void philox4x32(const uint32_t *ctr, const uint32_t *key,
                              uint32_t *out)
{
    uint32_t c0 = ctr[0], c1 = ctr[1], c2 = ctr[2], c3 = ctr[3];
    uint32_t k0 = key[0], k1 = key[1];
    for (int r = 0; r < 10; r++) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * c2;
        const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        c1 = (uint32_t)p1;
        c3 = (uint32_t)p0;
        c0 = n0;
        c2 = n2;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static uint32_t gcd_u32(uint32_t a, uint32_t b)
{
    while (b != 0u) {
        const uint32_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

typedef struct col_k {
    geo g;
    uint32_t key[2];
    uint32_t step;
    float k0, c0, fixed_log;
} col_k;

static void col_k_init(col_k *k, const bm_plasma_collide_params *p)
{
    memset(k, 0, sizeof *k);
    geo_init(&k->g, &p->grid, BM_PLASMA_CIC);
    k->key[0] = (uint32_t)p->seed;
    k->key[1] = (uint32_t)(p->seed >> 32);
    k->step = p->step;
    double k0 = 0.0, c0 = 0.0;
    collide_consts(p, &k0, &c0);
    k->k0 = (float)k0;
    k->c0 = (float)c0;
    k->fixed_log = p->coulomb_log;
}

// Cell of a position, or PL_NO_CELL with flags for an invalid one.
static inline uint32_t cell_of(const geo *g, const float *x, uint32_t *f)
{
    const uint32_t pf = pos_flags(g, x);
    if (pf != 0u) {
        *f |= pf;
        return PL_NO_CELL;
    }
    uint32_t c[3];
    for (int a = 0; a < 3; a++) {
        const int32_t i = (int32_t)floorf(x[a] * g->inv[a]);
        c[a] = (uint32_t)(i >= g->n[a] ? g->n[a] - 1 : (i < 0 ? 0 : i));
    }
    return (c[2] * (uint32_t)g->n[1] + c[1]) * (uint32_t)g->n[0] + c[0];
}

// Philox4x32-10 of the four counters {c, pair[l], step, 0}; the first three
// output words of each go to r[0..2].
static inline void philox4w(uint32x4_t c0, uint32x4_t c1, uint32_t step,
                            const uint32_t *key, uint32x4_t *r)
{
    uint32x4_t c2 = vdupq_n_u32(step), c3 = vdupq_n_u32(0u);
    uint32_t k0 = key[0], k1 = key[1];
    for (int i = 0; i < 10; i++) {
        const uint32x4_t p0a =
            vreinterpretq_u32_u64(vmull_n_u32(vget_low_u32(c0), 0xD2511F53u));
        const uint32x4_t p0b =
            vreinterpretq_u32_u64(vmull_high_n_u32(c0, 0xD2511F53u));
        const uint32x4_t p1a =
            vreinterpretq_u32_u64(vmull_n_u32(vget_low_u32(c2), 0xCD9E8D57u));
        const uint32x4_t p1b =
            vreinterpretq_u32_u64(vmull_high_n_u32(c2, 0xCD9E8D57u));
        c0 = veorq_u32(veorq_u32(vuzp2q_u32(p1a, p1b), c1), vdupq_n_u32(k0));
        c2 = veorq_u32(veorq_u32(vuzp2q_u32(p0a, p0b), c3), vdupq_n_u32(k1));
        c1 = vuzp1q_u32(p1a, p1b);
        c3 = vuzp1q_u32(p0a, p0b);
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    r[0] = c0;
    r[1] = c1;
    r[2] = c2;
}

// ln x for x in [2^-24, 1]: Cephes logf on the mantissa in [sqrt(1/2),
// sqrt(2)), within 2 ulp.
static inline v4 log4(v4 x)
{
    const int32x4_t xi = vreinterpretq_s32_f32(x);
    int32x4_t e = vsubq_s32(vshrq_n_s32(xi, 23), vdupq_n_s32(126));
    const v4 m = vreinterpretq_f32_s32(vorrq_s32(
        vandq_s32(xi, vdupq_n_s32(0x007FFFFF)), vdupq_n_s32(0x3F000000)));
    const uint32x4_t lo = vcltq_f32(m, vd(0.70710678118654752f));
    e = vaddq_s32(e, vreinterpretq_s32_u32(lo));
    v4 f = vsubq_f32(vaddq_f32(m, vbslq_f32(lo, m, vd(0.0f))), vd(1.0f));
    const v4 fe = vcvtq_f32_s32(e);
    const v4 z = vmulq_f32(f, f);
    v4 y = vd(7.0376836292e-2f);
    y = vfmaq_f32(vd(-1.1514610310e-1f), y, f);
    y = vfmaq_f32(vd(1.1676998740e-1f), y, f);
    y = vfmaq_f32(vd(-1.2420140846e-1f), y, f);
    y = vfmaq_f32(vd(1.4249322787e-1f), y, f);
    y = vfmaq_f32(vd(-1.6668057665e-1f), y, f);
    y = vfmaq_f32(vd(2.0000714765e-1f), y, f);
    y = vfmaq_f32(vd(-2.4999993993e-1f), y, f);
    y = vfmaq_f32(vd(3.3333331174e-1f), y, f);
    y = vmulq_f32(vmulq_f32(y, f), z);
    y = vfmaq_f32(y, fe, vd(-2.12194440e-4f));
    y = vfmsq_f32(y, z, vd(0.5f));
    f = vaddq_f32(f, y);
    return vfmaq_f32(f, fe, vd(0.693359375f));
}

// sin and cos of 2 pi u for u in [0, 1): the quadrant q, 4u to the
// nearest integer, is exact, and the rest, 2 pi (u - q/4) in
// [-pi/4, pi/4], takes the Cephes sinf and cosf polynomials.
static inline void sincos2pi4(v4 u, v4 *s, v4 *c)
{
    const v4 qf = vrndnq_f32(vmulq_f32(u, vd(4.0f)));
    const uint32x4_t q = vcvtq_u32_f32(qf);
    const v4 x =
        vmulq_f32(vfmsq_f32(u, qf, vd(0.25f)), vd(6.28318530717958647692f));
    const v4 z = vmulq_f32(x, x);
    v4 ps = vd(-1.9515295891e-4f);
    ps = vfmaq_f32(vd(8.3321608736e-3f), ps, z);
    ps = vfmaq_f32(vd(-1.6666654611e-1f), ps, z);
    ps = vfmaq_f32(x, vmulq_f32(ps, z), x);
    v4 pc = vd(2.443315711809948e-5f);
    pc = vfmaq_f32(vd(-1.388731625493765e-3f), pc, z);
    pc = vfmaq_f32(vd(4.166664568298827e-2f), pc, z);
    pc = vfmaq_f32(vfmsq_f32(vd(1.0f), z, vd(0.5f)), vmulq_f32(pc, z), z);
    // Quadrants 1 and 3 swap sin and cos; sin is negated in 2 and 3, cos in
    // 1 and 2.
    const uint32x4_t swap = vtstq_u32(q, vdupq_n_u32(1u));
    const uint32x4_t ns = vtstq_u32(q, vdupq_n_u32(2u));
    const uint32x4_t nc =
        vtstq_u32(vaddq_u32(q, vdupq_n_u32(1u)), vdupq_n_u32(2u));
    const v4 ss = vbslq_f32(swap, pc, ps), cc = vbslq_f32(swap, ps, pc);
    *s = vbslq_f32(ns, vnegq_f32(ss), ss);
    *c = vbslq_f32(nc, vnegq_f32(cc), cc);
}

// Takizuka-Abe scattering of the first cnt (at most four) of the disjoint
// pairs (pa[l], pb[l]) with Philox words r: a Box-Muller normal draw for the
// tangent of half the scattering angle, a uniform azimuth, and equal and
// opposite velocity changes. A pair with zero relative velocity is left.
// Returns PL_F_NONFINITE if a velocity it writes is not finite.
static uint32_t ta_pair4(float *const *pa, float *const *pb, v4 vs,
                         const uint32x4_t *r, uint32_t cnt)
{
    float av[3][4] = {{0.0f}}, bv[3][4] = {{0.0f}};
    for (uint32_t l = 0u; l < cnt; l++) {
        for (int k = 0; k < 3; k++) {
            av[k][l] = pa[l][k];
            bv[k][l] = pb[l][k];
        }
    }
    const v4 gx = vsubq_f32(vld1q_f32(av[0]), vld1q_f32(bv[0]));
    const v4 gy = vsubq_f32(vld1q_f32(av[1]), vld1q_f32(bv[1]));
    const v4 gz = vsubq_f32(vld1q_f32(av[2]), vld1q_f32(bv[2]));
    const v4 gp2 = vfmaq_f32(vmulq_f32(gx, gx), gy, gy);
    const v4 g2 = vfmaq_f32(gp2, gz, gz);
    const v4 g = vsqrtq_f32(g2);
    const uint32x4_t live = vcgtq_f32(g, vd(0.0f));
    v4 var = vdivq_f32(vdivq_f32(vdivq_f32(vs, g), g), g);
    var = vbslq_f32(vcleq_f32(var, vd(PL_VAR_CAP)), var, vd(PL_VAR_CAP));
    const v4 sc24 = vd(0x1.0p-24f);
    const v4 u1 = vmulq_f32(
        vcvtq_f32_u32(vaddq_u32(vshrq_n_u32(r[0], 8), vdupq_n_u32(1u))), sc24);
    const v4 u2 = vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(r[1], 8)), sc24);
    const v4 u3 = vmulq_f32(vcvtq_f32_u32(vshrq_n_u32(r[2], 8)), sc24);
    v4 s2, c2, s3, c3;
    sincos2pi4(u2, &s2, &c2);
    sincos2pi4(u3, &s3, &c3);
    const v4 z = vmulq_f32(vsqrtq_f32(vmulq_f32(vd(-2.0f), log4(u1))), c2);
    const v4 dl = vmulq_f32(z, vsqrtq_f32(var));
    const v4 d2 = vmulq_f32(dl, dl);
    const v4 h = vdivq_f32(vd(2.0f), vaddq_f32(vd(1.0f), d2));
    const v4 st = vmulq_f32(dl, h), omc = vmulq_f32(d2, h);
    const v4 sc = vmulq_f32(st, c3), ss = vmulq_f32(st, s3);
    const v4 gp = vsqrtq_f32(gp2);
    const uint32x4_t tilt = vcgtq_f32(gp, vd(0.0f));
    const v4 igp = vdivq_f32(vd(1.0f), gp);
    const v4 zs = vmulq_f32(vmulq_f32(gz, igp), sc);
    const v4 gs = vmulq_f32(vmulq_f32(g, igp), ss);
    const v4 dx = vfmsq_f32(vfmsq_f32(vmulq_f32(gx, zs), gy, gs), gx, omc);
    const v4 dy = vfmsq_f32(vfmaq_f32(vmulq_f32(gy, zs), gx, gs), gy, omc);
    const v4 dz = vfmsq_f32(vnegq_f32(vmulq_f32(gp, sc)), gz, omc);
    const v4 hd[3] = {
        vmulq_f32(vd(0.5f), vbslq_f32(tilt, dx, vmulq_f32(g, sc))),
        vmulq_f32(vd(0.5f), vbslq_f32(tilt, dy, vmulq_f32(g, ss))),
        vmulq_f32(vd(0.5f), vbslq_f32(tilt, dz, vnegq_f32(vmulq_f32(g, omc))))};
    uint32x4_t ok = vdupq_n_u32(0xFFFFFFFFu);
    for (int k = 0; k < 3; k++) {
        const v4 na = vaddq_f32(vld1q_f32(av[k]), hd[k]);
        const v4 nb = vsubq_f32(vld1q_f32(bv[k]), hd[k]);
        ok = vandq_u32(ok, vcaleq_f32(na, vd(FLT_MAX)));
        ok = vandq_u32(ok, vcaleq_f32(nb, vd(FLT_MAX)));
        vst1q_f32(av[k], na);
        vst1q_f32(bv[k], nb);
    }
    uint32_t lv[4], okv[4], f = 0u;
    vst1q_u32(lv, live);
    vst1q_u32(okv, ok);
    for (uint32_t l = 0u; l < cnt; l++) {
        if (lv[l] == 0u) continue;
        if (okv[l] == 0u) {
            f = PL_F_NONFINITE;
            continue;
        }
        for (int k = 0; k < 3; k++) {
            pa[l][k] = av[k][l];
            pb[l][k] = bv[k][l];
        }
    }
    return f;
}

// Debye-screened Coulomb logarithm of a cell's velocities: the mean, the
// largest deviation and the scaled mean square, four particles per vector.
static float cell_log(const col_k *k, const float *u, uint32_t cnt)
{
    if (k->fixed_log > 0.0f) return k->fixed_log;
    const uint32_t c4 = cnt & ~3u;
    v4 s0 = vd(0.0f), s1 = vd(0.0f), s2 = vd(0.0f);
    for (uint32_t i = 0u; i < c4; i += 4u) {
        const float32x4x3_t v = vld3q_f32(u + 3u * i);
        s0 = vaddq_f32(s0, v.val[0]);
        s1 = vaddq_f32(s1, v.val[1]);
        s2 = vaddq_f32(s2, v.val[2]);
    }
    float m[3] = {vaddvq_f32(s0), vaddvq_f32(s1), vaddvq_f32(s2)};
    for (uint32_t i = c4; i < cnt; i++) {
        for (int a = 0; a < 3; a++) m[a] += u[3u * i + a];
    }
    const float inv = 1.0f / (float)cnt;
    for (int a = 0; a < 3; a++) m[a] *= inv;
    const v4 m0 = vd(m[0]), m1 = vd(m[1]), m2 = vd(m[2]);
    v4 x4 = vd(0.0f);
    for (uint32_t i = 0u; i < c4; i += 4u) {
        const float32x4x3_t v = vld3q_f32(u + 3u * i);
        x4 = vmaxq_f32(x4, vabdq_f32(v.val[0], m0));
        x4 = vmaxq_f32(x4, vabdq_f32(v.val[1], m1));
        x4 = vmaxq_f32(x4, vabdq_f32(v.val[2], m2));
    }
    float mx = vmaxvq_f32(x4);
    for (uint32_t i = c4; i < cnt; i++) {
        for (int a = 0; a < 3; a++) {
            mx = fmaxf(mx, fabsf(u[3u * i + a] - m[a]));
        }
    }
    float ln = BM_PLASMA_MIN_COULOMB_LOG;
    if (mx > 0.0f) {
        const float im = 1.0f / mx;
        const v4 im4 = vd(im);
        v4 q4 = vd(0.0f);
        for (uint32_t i = 0u; i < c4; i += 4u) {
            const float32x4x3_t v = vld3q_f32(u + 3u * i);
            const v4 d0 = vmulq_f32(vsubq_f32(v.val[0], m0), im4);
            const v4 d1 = vmulq_f32(vsubq_f32(v.val[1], m1), im4);
            const v4 d2 = vmulq_f32(vsubq_f32(v.val[2], m2), im4);
            q4 = vfmaq_f32(vfmaq_f32(vfmaq_f32(q4, d0, d0), d1, d1), d2, d2);
        }
        float s = vaddvq_f32(q4);
        for (uint32_t i = c4; i < cnt; i++) {
            for (int a = 0; a < 3; a++) {
                const float d = (u[3u * i + a] - m[a]) * im;
                s += d * d;
            }
        }
        const float lv2 = 2.0f * logf(mx) + logf(s * inv);
        ln = k->c0 + 1.5f * lv2 - 0.5f * logf((float)cnt);
        if (!(ln >= BM_PLASMA_MIN_COULOMB_LOG)) ln = BM_PLASMA_MIN_COULOMB_LOG;
    }
    return ln;
}

// Collides the cnt particles of cell c held in uo (already copied from u):
// an odd cell's triplet first (three collisions in turn, as they share
// particles), then the disjoint pairs four at a time. Rank q is particle
// (a q + b) mod cnt, stepped by a from one rank to the next. Returns
// PL_F_NONFINITE if a collision gave a velocity that is not finite.
static uint32_t collide_cell(const col_k *k, uint32_t c, float *uo,
                             uint32_t cnt)
{
    if (cnt < 2u) return 0u;
    const float vs = k->k0 * (float)cnt * cell_log(k, uo, cnt);
    uint32_t r[4];
    const uint32_t pc[4] = {c, 0xFFFFFFFFu, k->step, 0u};
    philox4x32(pc, k->key, r);
    uint32_t a = 1u + r[0] % (cnt - 1u);
    while (gcd_u32(a, cnt) != 1u) a = a + 1u == cnt ? 1u : a + 1u;
    const uint32_t wrap = cnt - a;
#define NEXT(v) ((v) >= wrap ? (v) - wrap : (v) + a)
    uint32_t v = r[1] % cnt, f = 0u;
    const uint32x4_t cv = vdupq_n_u32(c);
    float *pa[4], *pb[4];
    uint32x4_t rv[3];
    uint32_t pair = 0u, rank = 0u;
    if ((cnt & 1u) != 0u) {
        static const uint32_t tp[4] = {0u, 1u, 2u, 2u};
        uint32_t rt[3][4], q[3];
        philox4w(cv, vld1q_u32(tp), k->step, k->key, rv);
        for (int i = 0; i < 3; i++) vst1q_u32(rt[i], rv[i]);
        for (int i = 0; i < 3; i++) {
            q[i] = v;
            v = NEXT(v);
        }
        for (uint32_t t = 0u; t < 3u; t++) {
            const uint32x4_t r1[3] = {vdupq_n_u32(rt[0][t]),
                                      vdupq_n_u32(rt[1][t]),
                                      vdupq_n_u32(rt[2][t])};
            pa[0] = uo + 3u * q[t];
            pb[0] = uo + 3u * q[t == 2u ? 0u : t + 1u];
            f |= ta_pair4(pa, pb, vd(0.5f * vs), r1, 1u);
        }
        pair = 3u;
        rank = 3u;
    }
    while (rank + 1u < cnt) {
        uint32_t pv[4], m = 0u;
        for (; m < 4u && rank + 1u < cnt; m++, rank += 2u) {
            pa[m] = uo + 3u * v;
            v = NEXT(v);
            pb[m] = uo + 3u * v;
            v = NEXT(v);
            pv[m] = pair++;
        }
        for (uint32_t l = m; l < 4u; l++) pv[l] = pv[0];
        philox4w(cv, vld1q_u32(pv), k->step, k->key, rv);
        f |= ta_pair4(pa, pb, vd(vs), rv, m);
    }
#undef NEXT
    return f;
}

typedef struct col_job {
    col_k k;
    uint32_t n, p0, p1, parts;
    const float *x, *u;
    float *uo;
    uint32_t flags[BM_PLASMA_MAX_THREADS];
} col_job;

// The first particle at or after q that is not in cell c (an invalid
// position counts as another cell), or n: four positions per vector with
// the tests of cell_of.
static uint32_t cell_end(const geo *g, const float *x, uint32_t q, uint32_t n,
                         uint32_t c)
{
    const uint32x4_t cv = vdupq_n_u32(c);
    while (q + 4u <= n) {
        const float32x4x3_t p = vld3q_f32(x + (size_t)q * 3u);
        uint32x4_t same = vdupq_n_u32(0xFFFFFFFFu), ci[3];
        for (int a = 0; a < 3; a++) {
            const v4 v = p.val[a];
            same = vandq_u32(same, vandq_u32(vcgeq_f32(v, vd(0.0f)),
                                             vcleq_f32(v, vd(g->len[a]))));
            int32x4_t i = vcvtmq_s32_f32(vmulq_f32(v, vd(g->inv[a])));
            i = vmaxq_s32(vminq_s32(i, vdupq_n_s32(g->n[a] - 1)),
                          vdupq_n_s32(0));
            ci[a] = vreinterpretq_u32_s32(i);
        }
        const uint32x4_t idx = vmlaq_n_u32(
            ci[0], vmlaq_n_u32(ci[1], ci[2], (uint32_t)g->n[1]),
            (uint32_t)g->n[0]);
        same = vandq_u32(same, vceqq_u32(idx, cv));
        if (vminvq_u32(same) == 0u) {
            uint32_t sv[4], l = 0u;
            vst1q_u32(sv, same);
            while (sv[l] != 0u) l++;
            return q + l;
        }
        q += 4u;
    }
    for (; q < n; q++) {
        uint32_t ff = 0u;
        if (cell_of(g, x + (size_t)q * 3u, &ff) != c) break;
    }
    return q;
}

// vel_flags over particles [h, e): four at a time while all are clean.
static uint32_t vel_flags_run(const float *u, uint32_t h, uint32_t e)
{
    const v4 cap = vd(BM_PLASMA_MAX_ABS);
    uint32_t q = h, f = 0u;
    for (; q + 4u <= e; q += 4u) {
        const float32x4x3_t v = vld3q_f32(u + (size_t)q * 3u);
        const uint32x4_t ok =
            vandq_u32(vandq_u32(vcaleq_f32(v.val[0], cap),
                                vcaleq_f32(v.val[1], cap)),
                      vcaleq_f32(v.val[2], cap));
        if (vminvq_u32(ok) == 0u) break;
    }
    for (; q < e; q++) f |= vel_flags(u + (size_t)q * 3u);
    return f;
}

// Processes the cell whose first particle is h; returns its end.
static uint32_t col_one(const col_job *j, uint32_t h, uint32_t c,
                        uint32_t *flags, int bounded)
{
    const uint32_t e = cell_end(&j->k.g, j->x, h + 1u, j->n, c);
    if (bounded && e > j->p1) return e;
    const uint32_t vf = vel_flags_run(j->u, h, e);
    if (vf != 0u) {
        *flags |= vf;
        return e;
    }
    float *uo = j->uo + (size_t)h * 3u;
    if (uo != j->u + (size_t)h * 3u) {
        memcpy(uo, j->u + (size_t)h * 3u, (size_t)(e - h) * 12u);
    }
    // Velocities passed vel_flags, so only a collision can make one
    // non-finite.
    *flags |= collide_cell(&j->k, c, uo, e - h);
    return e;
}

static void col_part(void *ctx, uint32_t t)
{
    col_job *j = (col_job *)ctx;
    const uint64_t span = (uint64_t)(j->p1 - j->p0);
    const uint32_t a = j->p0 + (uint32_t)(span * t / j->parts);
    const uint32_t b = j->p0 + (uint32_t)(span * (t + 1u) / j->parts);
    uint32_t flags = 0u;
    uint32_t prev = PL_NO_CELL;
    if (a > 0u) prev = cell_of(&j->k.g, j->x + (size_t)(a - 1u) * 3u, &flags);
    for (uint32_t p = a; p < b; p++) {
        const uint32_t c = cell_of(&j->k.g, j->x + (size_t)p * 3u, &flags);
        if (c != PL_NO_CELL && prev != PL_NO_CELL && prev > c) {
            flags |= PL_F_RANGE;
        }
        const int head = p == 0u || prev != c;
        prev = c;
        if (c == PL_NO_CELL) {
            flags |= vel_flags(j->u + (size_t)p * 3u);
            continue;
        }
        if (!head) continue;
        const uint32_t e = col_one(j, p, c, &flags, 1);
        if ((flags & PL_F_NONFINITE) != 0u) break;
        // Particles p + 1 .. e - 1 lie in cell c too.
        p = e - 1u;
    }
    j->flags[t] = flags;
}

static void col_job_init(col_job *j, const bm_plasma_collide_params *p,
                         uint32_t n, const float *x, const float *u,
                         float *uo)
{
    memset(j, 0, sizeof *j);
    col_k_init(&j->k, p);
    j->n = n;
    j->x = x;
    j->u = u;
    j->uo = uo;
}

// Cells wholly inside [p0, p1); the cells that cross p0 or p1 are left.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_plasma_collide_range(uint32_t n, const float *x, const float *u,
                            float *uo, const bm_plasma_collide_params *p,
                            uint32_t p0, uint32_t p1)
{
    if (p1 <= p0) return BM_OK;
    col_job j;
    col_job_init(&j, p, n, x, u, uo);
    j.p0 = p0;
    j.p1 = p1;
    j.parts = pl_threads(p->threads, (uint64_t)(p1 - p0),
                         PL_MIN_PARTICLES_PER_THREAD);
    pl_run(col_part, &j, j.parts);
    uint32_t f = 0u;
    for (uint32_t t = 0u; t < j.parts; t++) f |= j.flags[t];
    return flag_status(f);
}

// The cell that holds particles s - 1 and s, if they share one.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_plasma_collide_seam(uint32_t n, const float *x, const float *u,
                           float *uo, const bm_plasma_collide_params *p,
                           uint32_t s)
{
    if (s == 0u || s >= n) return BM_OK;
    col_job j;
    col_job_init(&j, p, n, x, u, uo);
    j.p0 = 0u;
    j.p1 = n;
    uint32_t f = 0u;
    const uint32_t c = cell_of(&j.k.g, x + (size_t)s * 3u, &f);
    if (c == PL_NO_CELL ||
        cell_of(&j.k.g, x + (size_t)(s - 1u) * 3u, &f) != c) {
        return flag_status(f);
    }
    uint32_t h = s - 1u;
    while (h > 0u) {
        uint32_t ff = 0u;
        if (cell_of(&j.k.g, x + (size_t)(h - 1u) * 3u, &ff) != c) break;
        h--;
    }
    (void)col_one(&j, h, c, &f, 0);
    return flag_status(f);
}

bm_status bm_cpu_plasma_coulomb_collide_f32(uint32_t n, const float *x,
                                            const float *u, float *uo,
                                            const bm_plasma_collide_params *p,
                                            bm_plasma_info *info)
{
    CHK(bm_plasma_collide_params_check(p));
    if (n > BM_PLASMA_MAX_PARTICLES) return BM_ERR_RANGE;
    if (info != NULL) memset(info, 0, sizeof *info);
    if (n == 0u) return BM_OK;
    if (x == NULL || u == NULL || uo == NULL) return BM_ERR_ARG;
    const size_t m3 = (size_t)n * 12u;
    void *const outs[1] = {uo};
    const size_t ol[1] = {m3};
    const int same[1] = {1};
    const void *const ins[2] = {x, u};
    const size_t il[2] = {m3, m3};
    if (alias_bad(outs, ol, same, 1, ins, il, 2)) return BM_ERR_ARG;
    bm_status st = bm_cpu_plasma_collide_range(n, x, u, uo, p, 0u, n);
    if (st == BM_OK && info != NULL) {
        info->cpu_items = n;
        particle_energy(n, uo, p->m, 0.0f, p->threads, &info->kinetic_energy,
                        &info->max_u);
        if (!info_finite(info)) st = BM_ERR_NONFINITE;
    }
    return st;
}
