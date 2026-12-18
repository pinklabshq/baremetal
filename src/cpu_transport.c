// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/transport.h>

#include "sme_pool.h"

// Normal-mode NEON transport kernels. Rays, photons and neutron histories run
// one per thread iteration (their walks branch on every voxel); S_N sweeps
// run four directions of one octant per vector; diffusion runs cell loops.

#define TR_SCRATCH_SLOTS 24u
#define TR_SCRATCH_CAP_BYTES ((size_t)1u << 30)
#define TR_PRIVATE_GRID_CAP ((size_t)1u << 30)
#define TR_MIN_ITEMS_PER_THREAD 1024u
#define TR_MIN_CELLS_PER_THREAD 16384u
#define TR_TENTATIVE_CAP (1u << 20)
#define TR_BOUNCE_CAP 4096u
#define TR_PI 3.14159265358979323846
#define TR_INV_4PI 0.0795774715459476679f
#define TR_EMIT_LEVELS 1048576.0f
#define TR_SITE_SCALE 1024.0f
#define TR_SITE_QMAX 2147483648.0f
#define TR_RATIO_FLOOR 1.0e-30f
#define TR_SIGMA_FLD_MIN 1.0e-6f
#define TR_FLD_MAX_C 1.0e12f
#define TR_MC_POWER_MIN 1.0e-12f
#define TR_MC_POWER_MAX 1.0e12f
#define TR_G_MAX 0.99f

enum { TR_F_NONFINITE = 1u, TR_F_RANGE = 2u };

// Philox stream tags (counter word 3).
#define TR_TAG_RAY 0x52415931u
#define TR_TAG_PHOTON 0x50484f31u
#define TR_TAG_KEFF 0x4b454631u
#define TR_TAG_COMB 0x434f4d31u

// ---------------------------------------------------------------------------
// Threads, scratch, and flags
// ---------------------------------------------------------------------------

static pthread_once_t g_tr_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_tr_pcores = 1u;

static void detect_tr_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_TRANSPORT_MAX_THREADS) cores = BM_TRANSPORT_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_tr_pcores = cores;
}

static uint32_t tr_threads(uint32_t requested, uint64_t work, uint64_t per)
{
    pthread_once(&g_tr_pcores_once, detect_tr_pcores);
    uint32_t n = requested == 0u ? g_tr_pcores : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (n > BM_TRANSPORT_MAX_THREADS) n = BM_TRANSPORT_MAX_THREADS;
    uint64_t cap = work / per;
    if (cap < 1u) cap = 1u;
    if ((uint64_t)n > cap) n = (uint32_t)cap;
    return n < 1u ? 1u : n;
}

static void tr_run(void (*part)(void *, uint32_t), void *ctx, uint32_t parts)
{
    if (parts <= 1u) {
        part(ctx, 0u);
    } else {
        bm_sme_pool_run(part, ctx, parts);
    }
}

typedef struct tr_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} tr_scratch_slot;

static pthread_mutex_t g_tr_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static tr_scratch_slot g_tr_scratch[TR_SCRATCH_SLOTS];
static size_t g_tr_scratch_total = 0u;

static void *scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= TR_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_tr_scratch_lock);
        for (uint32_t i = 0u; i < TR_SCRATCH_SLOTS; i++) {
            if (!g_tr_scratch[i].in_use && g_tr_scratch[i].cap >= bytes) {
                g_tr_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *p = g_tr_scratch[i].ptr;
                pthread_mutex_unlock(&g_tr_scratch_lock);
                return p;
            }
        }
        for (uint32_t i = 0u; i < TR_SCRATCH_SLOTS; i++) {
            if (g_tr_scratch[i].in_use) continue;
            const size_t want = bytes < 262144u ? 262144u : bytes;
            const size_t cur = g_tr_scratch[i].cap;
            if (g_tr_scratch_total - cur + want > TR_SCRATCH_CAP_BYTES) {
                continue;
            }
            void *np = realloc(g_tr_scratch[i].ptr, want);
            if (np == NULL) break;
            g_tr_scratch_total = g_tr_scratch_total - cur + want;
            g_tr_scratch[i].ptr = np;
            g_tr_scratch[i].cap = want;
            g_tr_scratch[i].in_use = 1;
            *slot_out = (int)i;
            pthread_mutex_unlock(&g_tr_scratch_lock);
            return np;
        }
        pthread_mutex_unlock(&g_tr_scratch_lock);
    }
    return malloc(bytes);
}

static void scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_tr_scratch_lock);
        g_tr_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_tr_scratch_lock);
    } else {
        free(ptr);
    }
}

__attribute__((destructor)) static void cpu_transport_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_tr_scratch_lock);
    for (uint32_t i = 0u; i < TR_SCRATCH_SLOTS; i++) {
        free(g_tr_scratch[i].ptr);
        g_tr_scratch[i].ptr = NULL;
        g_tr_scratch[i].cap = 0u;
        g_tr_scratch[i].in_use = 0;
    }
    g_tr_scratch_total = 0u;
    pthread_mutex_unlock(&g_tr_scratch_lock);
}

static inline bm_status flag_status(uint32_t f)
{
    if (f & TR_F_NONFINITE) return BM_ERR_NONFINITE;
    if (f & TR_F_RANGE) return BM_ERR_RANGE;
    return BM_OK;
}

static inline int fin(float x) { return fabsf(x) <= FLT_MAX; }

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

// Two-sum accumulation: hi + lo carries the sum to about 48 bits.
static inline void two_add(float *hi, float *lo, float v)
{
    const float s = *hi + v;
    const float bb = s - *hi;
    const float err = (*hi - (s - bb)) + (v - bb);
    *hi = s;
    *lo += err;
}

static void pair_store(float *dst, double v)
{
    const float hi = (float)v;
    dst[0] = hi;
    dst[1] = (float)(v - (double)hi);
}

// ---------------------------------------------------------------------------
// Validators
// ---------------------------------------------------------------------------

#define CHK(expr)                                                              \
    do {                                                                       \
        const bm_status chk_st_ = (expr);                                      \
        if (chk_st_ != BM_OK) return chk_st_;                                  \
    } while (0)

static inline uint32_t val_flags(float v, float lo, float hi)
{
    if (!fin(v)) return TR_F_NONFINITE;
    return (v >= lo && v <= hi) ? 0u : TR_F_RANGE;
}

static bm_status vals_status(const float *v, int n, float lo, float hi)
{
    uint32_t f = 0u;
    for (int i = 0; i < n; i++) f |= val_flags(v[i], lo, hi);
    return flag_status(f);
}

static inline size_t cells_of(const bm_transport_grid *g)
{
    return (size_t)g->nx * g->ny * g->nz;
}

static double box_diag(const bm_transport_grid *g)
{
    const double x = (double)g->nx * g->dx, y = (double)g->ny * g->dy;
    const double z = (double)g->nz * g->dz;
    return sqrt(x * x + y * y + z * z);
}

bm_status bm_transport_grid_check(const bm_transport_grid *g)
{
    if (g == NULL) return BM_ERR_ARG;
    const uint32_t n[3] = {g->nx, g->ny, g->nz};
    for (int a = 0; a < 3; a++) {
        if (n[a] < 1u || n[a] > BM_TRANSPORT_MAX_GRID_DIM) return BM_ERR_RANGE;
    }
    if (cells_of(g) > BM_TRANSPORT_MAX_CELLS) return BM_ERR_RANGE;
    const float d[3] = {g->dx, g->dy, g->dz};
    return vals_status(d, 3, BM_TRANSPORT_MIN_CELL, BM_TRANSPORT_MAX_CELL);
}

static int threads_ok(uint32_t t) { return t <= BM_TRANSPORT_MAX_THREADS; }

static bm_status major_check(float maj, const bm_transport_grid *g)
{
    if (!fin(maj)) return BM_ERR_NONFINITE;
    if (!(maj > 0.0f && maj <= BM_TRANSPORT_MAX_SIGMA)) return BM_ERR_RANGE;
    if ((double)maj * box_diag(g) > (double)BM_TRANSPORT_MAX_MEAN_EVENTS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_transport_ray_params_check(const bm_transport_ray_params *p)
{
    if (p == NULL || !threads_ok(p->threads) ||
        (p->flags & ~BM_TRANSPORT_RAY_TRACK) != 0u) {
        return BM_ERR_ARG;
    }
    CHK(bm_transport_grid_check(&p->grid));
    if ((p->flags & BM_TRANSPORT_RAY_TRACK) != 0u) {
        CHK(major_check(p->sigma_major, &p->grid));
    }
    return BM_OK;
}

static int pos_inside(const bm_transport_grid *g, const float *x)
{
    const double len[3] = {(double)g->nx * g->dx, (double)g->ny * g->dy,
                           (double)g->nz * g->dz};
    for (int a = 0; a < 3; a++) {
        if (!(x[a] >= 0.0f && (double)x[a] <= len[a])) return 0;
    }
    return 1;
}

bm_status bm_transport_mc_params_check(const bm_transport_mc_params *p)
{
    if (p == NULL || !threads_ok(p->threads) ||
        (p->flags & ~BM_TRANSPORT_MC_NEE) != 0u ||
        (p->source_kind != BM_TRANSPORT_SOURCE_POINT &&
         p->source_kind != BM_TRANSPORT_SOURCE_BEAM &&
         p->source_kind != BM_TRANSPORT_SOURCE_VOLUME)) {
        return BM_ERR_ARG;
    }
    CHK(bm_transport_grid_check(&p->grid));
    const int src = p->source_kind != BM_TRANSPORT_SOURCE_VOLUME;
    const int beam = p->source_kind == BM_TRANSPORT_SOURCE_BEAM;
    const int nee = (p->flags & BM_TRANSPORT_MC_NEE) != 0u;
    uint32_t f = 0u;
    for (int a = 0; a < 3; a++) {
        if (src && !fin(p->source[a])) f |= TR_F_NONFINITE;
        if (beam && !fin(p->beam_dir[a])) f |= TR_F_NONFINITE;
        if (nee) {
            f |= val_flags(p->detector[a], -BM_TRANSPORT_MAX_ABS,
                           BM_TRANSPORT_MAX_ABS);
        }
    }
    f |= val_flags(p->power, TR_MC_POWER_MIN, TR_MC_POWER_MAX);
    if (!fin(p->rr_weight)) {
        f |= TR_F_NONFINITE;
    } else if (p->rr_weight != 0.0f &&
               !(p->rr_weight >= 1.0e-6f && p->rr_weight < 1.0f)) {
        f |= TR_F_RANGE;
    }
    const bm_status ms = major_check(p->sigma_major, &p->grid);
    if (ms == BM_ERR_NONFINITE) f |= TR_F_NONFINITE;
    if (ms == BM_ERR_RANGE) f |= TR_F_RANGE;
    if ((f & TR_F_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if (src && !pos_inside(&p->grid, p->source)) f |= TR_F_RANGE;
    if (beam) {
        const double b0 = p->beam_dir[0], b1 = p->beam_dir[1];
        const double b2 = p->beam_dir[2];
        if (!(b0 * b0 + b1 * b1 + b2 * b2 > 1.0e-20)) f |= TR_F_RANGE;
    }
    if (p->max_events < 1u || p->max_events > BM_TRANSPORT_MAX_EVENTS) {
        f |= TR_F_RANGE;
    }
    return flag_status(f);
}

bm_status bm_transport_keff_params_check(const bm_transport_keff_params *p)
{
    if (p == NULL || !threads_ok(p->threads) || p->flags != 0u ||
        (p->bc != BM_TRANSPORT_VACUUM && p->bc != BM_TRANSPORT_REFLECT)) {
        return BM_ERR_ARG;
    }
    CHK(bm_transport_grid_check(&p->grid));
    if (p->n_groups < 1u || p->n_groups > BM_TRANSPORT_MAX_GROUPS ||
        p->n_materials < 1u || p->n_materials > BM_TRANSPORT_MAX_MATERIALS ||
        p->n_gen < 1u || p->n_gen > BM_TRANSPORT_MAX_GENERATIONS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_transport_sn_params_check(const bm_transport_sn_params *p)
{
    if (p == NULL || !threads_ok(p->threads) ||
        (p->flags & ~BM_TRANSPORT_SN_ANISO) != 0u ||
        (p->scheme != BM_TRANSPORT_SN_DD && p->scheme != BM_TRANSPORT_SN_STEP)) {
        return BM_ERR_ARG;
    }
    CHK(bm_transport_grid_check(&p->grid));
    if (!fin(p->tol)) return BM_ERR_NONFINITE;
    if ((p->order != 2u && p->order != 4u && p->order != 6u &&
         p->order != 8u) ||
        p->n_iters < 1u || p->n_iters > BM_TRANSPORT_MAX_ITERS ||
        !(p->tol == 0.0f || (p->tol > 0.0f && p->tol < 1.0f))) {
        return BM_ERR_RANGE;
    }
    const uint64_t na = (uint64_t)p->order * (p->order + 2u);
    if ((uint64_t)cells_of(&p->grid) * na > BM_TRANSPORT_SN_MAX_ENTRIES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_transport_fld_params_check(const bm_transport_fld_params *p)
{
    if (p == NULL || !threads_ok(p->threads) || p->flags != 0u ||
        (p->limiter != BM_TRANSPORT_LIMITER_NONE &&
         p->limiter != BM_TRANSPORT_LIMITER_LP &&
         p->limiter != BM_TRANSPORT_LIMITER_LARSEN) ||
        (p->bc != BM_TRANSPORT_REFLECT && p->bc != BM_TRANSPORT_PERIODIC)) {
        return BM_ERR_ARG;
    }
    CHK(bm_transport_grid_check(&p->grid));
    const float v[3] = {p->c, p->dt, p->tol};
    for (int i = 0; i < 3; i++) {
        if (!fin(v[i])) return BM_ERR_NONFINITE;
    }
    if (p->n_groups < 1u || p->n_groups > BM_TRANSPORT_MAX_GROUPS ||
        p->n_steps < 1u || p->n_steps > BM_TRANSPORT_MAX_STEPS ||
        p->max_iters < 1u || p->max_iters > BM_TRANSPORT_MAX_ITERS ||
        !(p->c > 0.0f && p->c <= TR_FLD_MAX_C) ||
        !(p->dt > 0.0f && p->dt <= TR_FLD_MAX_C) ||
        !(p->tol >= 1.0e-7f && p->tol < 1.0f) ||
        (uint64_t)cells_of(&p->grid) * p->n_groups >
            BM_TRANSPORT_FLD_MAX_ENTRIES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Philox-4x32-10
// ---------------------------------------------------------------------------

static inline void philox(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                          uint32_t k0, uint32_t k1, uint32_t *out)
{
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

typedef struct rng {
    uint32_t k0, k1, c0, c2, c3, ctr, used;
    uint32_t buf[4];
} rng;

static inline void rng_init(rng *r, uint64_t seed, uint32_t index,
                            uint32_t aux, uint32_t tag)
{
    r->k0 = (uint32_t)seed;
    r->k1 = (uint32_t)(seed >> 32);
    r->c0 = index;
    r->c2 = aux;
    r->c3 = tag;
    r->ctr = 0u;
    r->used = 4u;
}

static inline uint32_t rng_u32(rng *r)
{
    if (r->used >= 4u) {
        philox(r->c0, r->ctr, r->c2, r->c3, r->k0, r->k1, r->buf);
        r->ctr++;
        r->used = 0u;
    }
    return r->buf[r->used++];
}

// (0, 1] and [0, 1) at 24 bits.
static inline float u_open(uint32_t x)
{
    return (float)((x >> 8) + 1u) * 5.9604644775390625e-8f;
}

static inline float u_half(uint32_t x)
{
    return (float)(x >> 8) * 5.9604644775390625e-8f;
}

static inline float exp_draw(rng *r) { return -logf(u_open(rng_u32(r))); }

// floor(x24 * step / 2^24) without 64-bit overflow.
static inline uint64_t comb_off(uint32_t x24, uint64_t step)
{
    return (uint64_t)x24 * (step >> 24) +
           (((uint64_t)x24 * (step & 0xFFFFFFull)) >> 24);
}

static inline uint64_t comb_at(uint64_t j, uint64_t step, uint64_t rem,
                               uint64_t n, uint64_t off)
{
    return j * step + (j * rem) / n + off;
}

// Largest i < cnt with pre[i] <= t (pre exclusive, pre[0] = 0).
static inline uint32_t prefix_find(const uint64_t *pre, uint32_t cnt,
                                   uint64_t t)
{
    uint32_t lo = 0u, hi = cnt;
    while (hi - lo > 1u) {
        const uint32_t mid = lo + (hi - lo) / 2u;
        if (pre[mid] <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// ---------------------------------------------------------------------------
// Geometry and voxel walks
// ---------------------------------------------------------------------------

typedef struct tgeo {
    int32_t n[3];
    float h[3], invh[3], len[3];
    size_t nx, nxy, cells;
    float inv_vol, hmin;
} tgeo;

static void tgeo_init(tgeo *g, const bm_transport_grid *grid)
{
    const uint32_t n[3] = {grid->nx, grid->ny, grid->nz};
    const float h[3] = {grid->dx, grid->dy, grid->dz};
    for (int a = 0; a < 3; a++) {
        g->n[a] = (int32_t)n[a];
        g->h[a] = h[a];
        g->invh[a] = (float)(1.0 / (double)h[a]);
        g->len[a] = (float)((double)n[a] * h[a]);
    }
    g->nx = grid->nx;
    g->nxy = (size_t)grid->nx * grid->ny;
    g->cells = cells_of(grid);
    g->inv_vol = (float)(1.0 / ((double)h[0] * h[1] * h[2]));
    g->hmin = fminf(h[0], fminf(h[1], h[2]));
}

static inline int32_t axis_cell(const tgeo *g, int a, float p)
{
    float f = floorf(p * g->invh[a]);
    f = fmaxf(f, 0.0f);
    f = fminf(f, (float)(g->n[a] - 1));
    return (int32_t)f;
}

static inline size_t cell_at(const tgeo *g, const float *x)
{
    return ((size_t)axis_cell(g, 2, x[2]) * g->nxy) +
           (size_t)axis_cell(g, 1, x[1]) * g->nx +
           (size_t)axis_cell(g, 0, x[0]);
}

// A walk along o + t d (|d| = 1) through the voxels: the distance
// to the next face on axis a is fma(i + up, h, -o) / d.
typedef struct dda {
    int32_t i[3], st[3], up[3];
    float inv[3], org[3];
} dda;

static inline void dda_init(dda *w, const tgeo *g, const float *org,
                            const float *d, const float *p)
{
    for (int a = 0; a < 3; a++) {
        w->i[a] = axis_cell(g, a, p[a]);
        w->org[a] = org[a];
        w->st[a] = d[a] > 0.0f ? 1 : (d[a] < 0.0f ? -1 : 0);
        w->up[a] = d[a] > 0.0f ? 1 : 0;
        w->inv[a] = w->st[a] != 0 ? 1.0f / d[a] : 0.0f;
    }
}

// Distance from org to the next face, and its axis (-1 when lim is nearer).
static inline float dda_next(const dda *w, const tgeo *g, float lim, int *ax)
{
    float tn = lim;
    *ax = -1;
    for (int a = 0; a < 3; a++) {
        if (w->st[a] == 0) continue;
        const float tb = fmaf((float)(w->i[a] + w->up[a]), g->h[a],
                              -w->org[a]) *
                         w->inv[a];
        if (tb < tn) {
            tn = tb;
            *ax = a;
        }
    }
    return tn;
}

static inline size_t dda_cell(const dda *w, const tgeo *g)
{
    return (size_t)w->i[2] * g->nxy + (size_t)w->i[1] * g->nx +
           (size_t)w->i[0];
}

// Steps across the face on axis ax; 0 when the walk leaves the box.
static inline int dda_step(dda *w, const tgeo *g, int ax)
{
    w->i[ax] += w->st[ax];
    return w->i[ax] >= 0 && w->i[ax] < g->n[ax];
}

// Clips o + t d, t in [t0, t1], to the box.
static int clip_box(const tgeo *g, const float *o, const float *d, float *t0,
                    float *t1)
{
    float a = *t0, b = *t1;
    for (int ax = 0; ax < 3; ax++) {
        if (d[ax] != 0.0f) {
            const float inv = 1.0f / d[ax];
            float ta = (0.0f - o[ax]) * inv, tb = (g->len[ax] - o[ax]) * inv;
            if (ta > tb) {
                const float s = ta;
                ta = tb;
                tb = s;
            }
            a = fmaxf(a, ta);
            b = fminf(b, tb);
        } else if (o[ax] < 0.0f || o[ax] > g->len[ax]) {
            return 0;
        }
    }
    *t0 = a;
    *t1 = b;
    return a < b;
}

// Integral of sig[stride * cell + o0] (+ o1 when two) over o + t d, t in
// [t0, t1] clipped to the box.
static float tau_walk(const tgeo *g, const float *sig, size_t stride,
                      int two, const float *o, const float *d, float t0,
                      float t1)
{
    if (!clip_box(g, o, d, &t0, &t1)) return 0.0f;
    float p[3];
    for (int a = 0; a < 3; a++) p[a] = fmaf(t0, d[a], o[a]);
    dda w;
    dda_init(&w, g, o, d, p);
    float hi = 0.0f, lo = 0.0f, t = t0;
    for (;;) {
        int ax;
        const float tn = dda_next(&w, g, t1, &ax);
        const size_t c = dda_cell(&w, g) * stride;
        const float s = two ? sig[c] + sig[c + 1u] : sig[c];
        if (tn > t) two_add(&hi, &lo, s * (tn - t));
        if (ax < 0 || !dda_step(&w, g, ax)) break;
        t = fmaxf(t, tn);
    }
    return hi + lo;
}

// ---------------------------------------------------------------------------
// 1. Ray optical depth
// ---------------------------------------------------------------------------

static inline uint32_t ray_flags(const float *r)
{
    uint32_t f = 0u;
    for (int i = 0; i < 8; i++) {
        if (!fin(r[i])) return TR_F_NONFINITE;
    }
    for (int a = 0; a < 3; a++) {
        if (fabsf(r[a]) > BM_TRANSPORT_MAX_ABS ||
            fabsf(r[4 + a]) > BM_TRANSPORT_MAX_ABS) {
            f |= TR_F_RANGE;
        }
    }
    if (!(r[3] >= 0.0f && r[3] <= r[7] && r[7] <= BM_TRANSPORT_MAX_ABS)) {
        f |= TR_F_RANGE;
    }
    const float m = fmaxf(fabsf(r[4]), fmaxf(fabsf(r[5]), fabsf(r[6])));
    if (!(m > 0.0f)) f |= TR_F_RANGE;
    return f;
}

static inline void normalize3(const float *v, float *d)
{
    const float m = fmaxf(fabsf(v[0]), fmaxf(fabsf(v[1]), fabsf(v[2])));
    const float x = v[0] / m, y = v[1] / m, z = v[2] / m;
    const float inv = 1.0f / sqrtf(x * x + y * y + z * z);
    d[0] = x * inv;
    d[1] = y * inv;
    d[2] = z * inv;
}

typedef struct ray_k {
    tgeo g;
    float maj, inv_maj;
    int track;
    uint64_t seed;
} ray_k;

// One ray: out[0..3], and 1 when it has a real collision.
static int ray_one(const ray_k *k, const float *sig, const float *r,
                   uint32_t index, float *out)
{
    float d[3];
    normalize3(r + 4, d);
    float t0 = r[3], t1 = r[7];
    const float tau = tau_walk(&k->g, sig, 1u, 0, r, d, t0, t1);
    const float tr = expf(-tau);
    out[0] = tau;
    out[1] = tr;
    out[2] = tr;
    out[3] = -1.0f;
    if (!k->track) return 0;
    float ratio = 1.0f, hit = -1.0f;
    if (clip_box(&k->g, r, d, &t0, &t1)) {
        rng R;
        rng_init(&R, k->seed, index, 0u, TR_TAG_RAY);
        float t = t0;
        for (uint32_t ev = 0u; ev < TR_TENTATIVE_CAP; ev++) {
            t += exp_draw(&R) * k->inv_maj;
            const float v = u_half(rng_u32(&R));
            if (!(t < t1)) break;
            float p[3];
            for (int a = 0; a < 3; a++) p[a] = fmaf(t, d[a], r[a]);
            const float s = sig[cell_at(&k->g, p)];
            if (hit < 0.0f && v * k->maj < s) hit = t;
            ratio *= (k->maj - s) * k->inv_maj;
            if (ratio < TR_RATIO_FLOOR) {
                ratio = 0.0f;
                if (hit >= 0.0f) break;
            }
        }
    }
    out[2] = ratio;
    out[3] = hit;
    return hit >= 0.0f;
}

typedef struct ray_job {
    ray_k k;
    const float *rays, *sig;
    float *out;
    uint32_t r0, r1, parts;
    int scan_only;
    uint32_t flags[BM_TRANSPORT_MAX_THREADS];
    double sum[BM_TRANSPORT_MAX_THREADS][4];
} ray_job;

static void ray_part(void *ctx, uint32_t t)
{
    ray_job *j = (ray_job *)ctx;
    const uint64_t span = (uint64_t)(j->r1 - j->r0);
    const uint32_t a = j->r0 + (uint32_t)(span * t / j->parts);
    const uint32_t b = j->r0 + (uint32_t)(span * (t + 1u) / j->parts);
    uint32_t f = 0u;
    double s[4] = {0.0, 0.0, 0.0, 0.0};
    for (uint32_t i = a; i < b; i++) {
        const float *r = j->rays + (size_t)i * 8u;
        const uint32_t rf = ray_flags(r);
        f |= rf;
        if ((f & TR_F_NONFINITE) != 0u) break;
        if (rf != 0u || j->scan_only) continue;
        float *o = j->out + (size_t)i * 4u;
        const int hit = ray_one(&j->k, j->sig, r, i, o);
        s[0] += o[0];
        s[1] += o[1];
        s[2] += o[2];
        s[3] += hit;
    }
    j->flags[t] = f;
    memcpy(j->sum[t], s, sizeof s);
}

typedef struct cellcheck_job {
    const float *v;
    size_t stride, count;
    float lo[4], hi[4];
    uint32_t fields, parts;
    uint32_t flags[BM_TRANSPORT_MAX_THREADS];
} cellcheck_job;

static void cellcheck_part(void *ctx, uint32_t t)
{
    cellcheck_job *j = (cellcheck_job *)ctx;
    const size_t a = j->count * t / j->parts;
    const size_t b = j->count * (t + 1u) / j->parts;
    uint32_t f = 0u;
    for (size_t c = a; c < b && (f & TR_F_NONFINITE) == 0u; c++) {
        const float *v = j->v + c * j->stride;
        for (uint32_t q = 0u; q < j->fields; q++) {
            f |= val_flags(v[q], j->lo[q], j->hi[q]);
        }
    }
    j->flags[t] = f;
}

// Flags of count records of `fields` floats (stride apart), field q in
// [lo[q], hi[q]].
static uint32_t cells_flags(const float *v, size_t count, size_t stride,
                            uint32_t fields, const float *lo, const float *hi,
                            uint32_t threads)
{
    cellcheck_job j;
    memset(&j, 0, sizeof j);
    j.v = v;
    j.count = count;
    j.stride = stride;
    j.fields = fields;
    memcpy(j.lo, lo, fields * sizeof(float));
    memcpy(j.hi, hi, fields * sizeof(float));
    j.parts = tr_threads(threads, count, TR_MIN_CELLS_PER_THREAD);
    tr_run(cellcheck_part, &j, j.parts);
    uint32_t f = 0u;
    for (uint32_t t = 0u; t < j.parts; t++) f |= j.flags[t];
    return f;
}

static uint32_t ray_grid_flags(const float *sig,
                               const bm_transport_ray_params *p)
{
    const int track = (p->flags & BM_TRANSPORT_RAY_TRACK) != 0u;
    const float lo = 0.0f;
    const float hi = track ? p->sigma_major : BM_TRANSPORT_MAX_SIGMA;
    return cells_flags(sig, cells_of(&p->grid), 1u, 1u, &lo, &hi, p->threads);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_transport_ray_range(const float *rays, const float *sig, float *out,
                           const bm_transport_ray_params *p, uint32_t r0,
                           uint32_t r1, int check_grid, double *sums)
{
    for (int i = 0; i < 4; i++) sums[i] = 0.0;
    uint32_t gf = check_grid ? ray_grid_flags(sig, p) : 0u;
    if ((gf & TR_F_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if (r1 <= r0) return flag_status(gf);
    ray_job *j = (ray_job *)calloc(1u, sizeof *j);
    if (j == NULL) return BM_ERR_MEMORY;
    tgeo_init(&j->k.g, &p->grid);
    j->k.track = (p->flags & BM_TRANSPORT_RAY_TRACK) != 0u;
    j->k.maj = j->k.track ? p->sigma_major : 1.0f;
    j->k.inv_maj = 1.0f / j->k.maj;
    j->k.seed = p->seed;
    j->rays = rays;
    j->sig = sig;
    j->out = out;
    j->r0 = r0;
    j->r1 = r1;
    j->scan_only = gf != 0u;
    j->parts = tr_threads(p->threads, (uint64_t)(r1 - r0),
                          TR_MIN_ITEMS_PER_THREAD);
    tr_run(ray_part, j, j->parts);
    uint32_t f = gf;
    for (uint32_t t = 0u; t < j->parts; t++) {
        f |= j->flags[t];
        for (int i = 0; i < 4; i++) sums[i] += j->sum[t][i];
    }
    free(j);
    return flag_status(f);
}

static void info_clear(bm_transport_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
}

static bm_status info_finite_status(const bm_transport_info *info)
{
    if (!isfinite(info->residual) || !isfinite(info->gpu_ns)) {
        return BM_ERR_NONFINITE;
    }
    for (int i = 0; i < 8; i++) {
        if (!isfinite(info->totals[i])) return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

bm_status bm_cpu_transport_ray_tau_f32(uint32_t n, const float *rays,
                                       const float *sigma_t, float *out,
                                       const bm_transport_ray_params *p,
                                       bm_transport_info *info)
{
    CHK(bm_transport_ray_params_check(p));
    if (n > BM_TRANSPORT_MAX_ITEMS) return BM_ERR_RANGE;
    info_clear(info);
    if (sigma_t == NULL) return BM_ERR_ARG;
    if (n > 0u && (rays == NULL || out == NULL)) return BM_ERR_ARG;
    void *const outs[1] = {out};
    const size_t ol[1] = {(size_t)n * 16u};
    const void *const ins[2] = {rays, sigma_t};
    const size_t il[2] = {(size_t)n * 32u, cells_of(&p->grid) * 4u};
    if (alias_bad(outs, ol, NULL, 1, ins, il, 2)) return BM_ERR_ARG;
    double s[4];
    const bm_status st =
        bm_cpu_transport_ray_range(rays, sigma_t, out, p, 0u, n, 1, s);
    if (st == BM_OK && info != NULL) {
        info->cpu_items = n;
        info->events = (uint32_t)s[3];
        for (int i = 0; i < 3; i++) info->totals[i] = s[i];
        return info_finite_status(info);
    }
    return st;
}

// ---------------------------------------------------------------------------
// 2. Monte Carlo photon transport
// ---------------------------------------------------------------------------

typedef struct mc_k {
    tgeo g;
    const float *med;
    float maj, inv_maj, w0, w_rr, rr_p;
    int nee, kind;
    float src[3], beam[3], det[3];
    uint32_t max_events, n;
    uint64_t seed;
    const uint64_t *pre; // VOLUME: exclusive prefix of emission levels
    uint64_t step, rem, off;
} mc_k;

typedef struct mc_acc {
    double t[8];
    uint32_t truncated;
} mc_acc;

static inline void iso_dir(rng *R, float *d)
{
    const float mu = 1.0f - 2.0f * u_half(rng_u32(R));
    const float ph = 6.28318530717958647692f * u_half(rng_u32(R));
    const float s = sqrtf(fmaxf(0.0f, 1.0f - mu * mu));
    d[0] = s * cosf(ph);
    d[1] = s * sinf(ph);
    d[2] = mu;
}

static inline float hg_cos(float g, float xi)
{
    if (fabsf(g) < 1.0e-3f) return 1.0f - 2.0f * xi;
    const float s = (1.0f - g * g) / (1.0f - g + 2.0f * g * xi);
    const float c = (1.0f + g * g - s * s) / (2.0f * g);
    return fminf(1.0f, fmaxf(-1.0f, c));
}

static inline float hg_pdf(float g, float mu)
{
    const float den = 1.0f + g * g - 2.0f * g * mu;
    return TR_INV_4PI * (1.0f - g * g) / (den * sqrtf(den));
}

// Turns d by polar cosine ct and azimuth ph.
static inline void rotate_dir(float *d, float ct, float ph)
{
    const float st = sqrtf(fmaxf(0.0f, 1.0f - ct * ct));
    const float cp = cosf(ph), sp = sinf(ph);
    float n[3];
    if (fabsf(d[2]) > 0.99999f) {
        n[0] = st * cp;
        n[1] = st * sp;
        n[2] = d[2] > 0.0f ? ct : -ct;
    } else {
        const float t = sqrtf(1.0f - d[2] * d[2]);
        n[0] = st * (d[0] * d[2] * cp - d[1] * sp) / t + d[0] * ct;
        n[1] = st * (d[1] * d[2] * cp + d[0] * sp) / t + d[1] * ct;
        n[2] = -st * cp * t + d[2] * ct;
    }
    const float inv = 1.0f / sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    d[0] = n[0] * inv;
    d[1] = n[1] * inv;
    d[2] = n[2] * inv;
}

// Walks from x along d up to s, adding wv * length to the cells of flux;
// returns 1 when the photon leaves the box.
static int walk_tally(const tgeo *g, const float *x, const float *d, float s,
                      float wv, float *flux)
{
    dda w;
    dda_init(&w, g, x, d, x);
    float t = 0.0f;
    for (;;) {
        int ax;
        const float tn = dda_next(&w, g, s, &ax);
        if (tn > t) flux[dda_cell(&w, g)] += wv * (tn - t);
        if (ax < 0) return 0;
        if (!dda_step(&w, g, ax)) return 1;
        t = fmaxf(t, tn);
    }
}

// The next-event contribution of a packet of weight w at x with phase
// value pv toward the detector.
static float nee_term(const mc_k *k, const float *x, float w, float pv)
{
    float v[3];
    for (int a = 0; a < 3; a++) v[a] = k->det[a] - x[a];
    const float m = fmaxf(fabsf(v[0]), fmaxf(fabsf(v[1]), fabsf(v[2])));
    if (!(m > 0.0f)) return w * pv * 4.0f / (k->g.hmin * k->g.hmin);
    float d[3];
    normalize3(v, d);
    const float r = sqrtf(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    const float tau = tau_walk(&k->g, k->med, 4u, 1, x, d, 0.0f, r);
    const float re = fmaxf(r, 0.5f * k->g.hmin);
    return w * pv * expf(-tau) / (re * re);
}

static inline void det_dir(const mc_k *k, const float *x, float *d)
{
    float v[3];
    for (int a = 0; a < 3; a++) v[a] = k->det[a] - x[a];
    const float m = fmaxf(fabsf(v[0]), fmaxf(fabsf(v[1]), fabsf(v[2])));
    if (!(m > 0.0f)) {
        d[0] = 0.0f;
        d[1] = 0.0f;
        d[2] = 1.0f;
        return;
    }
    normalize3(v, d);
}

static void photon_start(const mc_k *k, rng *R, uint32_t i, float *x,
                         float *d)
{
    if (k->kind == BM_TRANSPORT_SOURCE_VOLUME) {
        const uint64_t t = comb_at(i, k->step, k->rem, k->n, k->off);
        const uint32_t c =
            prefix_find(k->pre, (uint32_t)k->g.cells, t);
        const uint32_t ix = c % (uint32_t)k->g.n[0];
        const uint32_t iy = (c / (uint32_t)k->g.n[0]) % (uint32_t)k->g.n[1];
        const uint32_t iz = c / (uint32_t)k->g.nxy;
        const uint32_t ii[3] = {ix, iy, iz};
        for (int a = 0; a < 3; a++) {
            x[a] = ((float)ii[a] + u_half(rng_u32(R))) * k->g.h[a];
        }
        iso_dir(R, d);
        return;
    }
    memcpy(x, k->src, 3u * sizeof(float));
    if (k->kind == BM_TRANSPORT_SOURCE_BEAM) {
        memcpy(d, k->beam, 3u * sizeof(float));
    } else {
        iso_dir(R, d);
    }
}

static void photon_run(const mc_k *k, uint32_t i, float *flux, mc_acc *acc)
{
    rng R;
    rng_init(&R, k->seed, i, 0u, TR_TAG_PHOTON);
    float x[3], d[3];
    photon_start(k, &R, i, x, d);
    float w = k->w0;
    acc->t[0] += w;
    if (k->nee && k->kind != BM_TRANSPORT_SOURCE_BEAM) {
        acc->t[5] += nee_term(k, x, w, TR_INV_4PI);
    }
    uint32_t real = 0u;
    for (uint32_t ev = 0u;; ev++) {
        if (ev >= TR_TENTATIVE_CAP) {
            acc->t[3] += w;
            acc->truncated++;
            return;
        }
        const float s = exp_draw(&R) * k->inv_maj;
        const float v = u_half(rng_u32(&R));
        if (walk_tally(&k->g, x, d, s, w * k->g.inv_vol, flux)) {
            acc->t[2] += w;
            return;
        }
        for (int a = 0; a < 3; a++) x[a] = fmaf(s, d[a], x[a]);
        const float *m = k->med + cell_at(&k->g, x) * 4u;
        const float sa = m[0], ss = m[1], g = m[2];
        const float st = sa + ss;
        if (!(v * k->maj < st)) continue;
        real++;
        const float wn = w * (ss / st);
        acc->t[1] += (double)w - (double)wn;
        w = wn;
        if (!(w > 0.0f)) return;
        if (k->nee) {
            float dd[3];
            det_dir(k, x, dd);
            const float mu = d[0] * dd[0] + d[1] * dd[1] + d[2] * dd[2];
            acc->t[5] += nee_term(k, x, w, hg_pdf(g, mu));
        }
        const float ct = hg_cos(g, u_half(rng_u32(&R)));
        const float ph = 6.28318530717958647692f * u_half(rng_u32(&R));
        rotate_dir(d, ct, ph);
        acc->t[6] += ct;
        acc->t[7] += 1.0;
        if (k->w_rr > 0.0f && w < k->w_rr) {
            const float u = u_half(rng_u32(&R));
            if (u * k->w_rr < w) {
                acc->t[4] += (double)k->w_rr - (double)w;
                w = k->w_rr;
            } else {
                acc->t[4] -= (double)w;
                return;
            }
        }
        if (real >= k->max_events) {
            acc->t[3] += w;
            acc->truncated++;
            return;
        }
    }
}

typedef struct mc_job {
    mc_k k;
    float *grids[BM_TRANSPORT_MAX_THREADS];
    uint32_t p0, p1, parts;
    mc_acc acc[BM_TRANSPORT_MAX_THREADS];
} mc_job;

static void mc_part(void *ctx, uint32_t t)
{
    mc_job *j = (mc_job *)ctx;
    const uint64_t span = (uint64_t)(j->p1 - j->p0);
    const uint32_t a = j->p0 + (uint32_t)(span * t / j->parts);
    const uint32_t b = j->p0 + (uint32_t)(span * (t + 1u) / j->parts);
    float *grid = j->grids[t];
    memset(grid, 0, j->k.g.cells * sizeof(float));
    mc_acc acc;
    memset(&acc, 0, sizeof acc);
    for (uint32_t i = a; i < b; i++) photon_run(&j->k, i, grid, &acc);
    j->acc[t] = acc;
}

typedef struct sumgrid_job {
    float *dst;
    float *const *src;
    uint32_t nsrc, parts;
    size_t count;
    int add;
} sumgrid_job;

static void sumgrid_part(void *ctx, uint32_t t)
{
    sumgrid_job *j = (sumgrid_job *)ctx;
    const size_t a = j->count * t / j->parts;
    const size_t b = j->count * (t + 1u) / j->parts;
    for (size_t c = a; c < b; c++) {
        float s = j->add ? j->dst[c] : 0.0f;
        for (uint32_t q = 0u; q < j->nsrc; q++) s += j->src[q][c];
        j->dst[c] = s;
    }
}

// dst = (add ? dst : 0) + sum of the nsrc grids, in a fixed order.
static void sum_grids(float *dst, float *const *src, uint32_t nsrc,
                      size_t count, int add, uint32_t threads)
{
    sumgrid_job j = {dst, src, nsrc, 0u, count, add};
    j.parts = tr_threads(threads, count, TR_MIN_CELLS_PER_THREAD);
    tr_run(sumgrid_part, &j, j.parts);
}

static uint32_t medium_flags(const float *med, const bm_transport_mc_params *p)
{
    const float lo[4] = {0.0f, 0.0f, -TR_G_MAX, 0.0f};
    const float hi[4] = {BM_TRANSPORT_MAX_SIGMA, BM_TRANSPORT_MAX_SIGMA,
                         TR_G_MAX, BM_TRANSPORT_MAX_VALUE};
    const size_t cells = cells_of(&p->grid);
    uint32_t f = cells_flags(med, cells, 4u, 4u, lo, hi, p->threads);
    if (f != 0u) return f;
    for (size_t c = 0u; c < cells; c++) {
        if (med[4u * c] + med[4u * c + 1u] > p->sigma_major) return TR_F_RANGE;
    }
    return 0u;
}

// Exclusive prefix of emission levels floor(2^20 eta / max eta + 1/2) into
// pre[cells + 1]; 0 when nothing emits.
static uint64_t emission_prefix(const float *med, size_t cells, uint64_t *pre)
{
    float mx = 0.0f;
    for (size_t c = 0u; c < cells; c++) mx = fmaxf(mx, med[4u * c + 3u]);
    if (!(mx > 0.0f)) return 0u;
    const float scale = TR_EMIT_LEVELS / mx;
    uint64_t s = 0u;
    for (size_t c = 0u; c < cells; c++) {
        pre[c] = s;
        s += (uint64_t)floorf(med[4u * c + 3u] * scale + 0.5f);
    }
    pre[cells] = s;
    return s;
}

static void mc_kernel_init(mc_k *k, const float *med,
                           const bm_transport_mc_params *p, uint32_t n)
{
    memset(k, 0, sizeof *k);
    tgeo_init(&k->g, &p->grid);
    k->med = med;
    k->maj = p->sigma_major;
    k->inv_maj = 1.0f / p->sigma_major;
    k->w0 = (float)((double)p->power / (double)n);
    k->w_rr = p->rr_weight > 0.0f ? p->rr_weight * k->w0 : 0.0f;
    k->nee = (p->flags & BM_TRANSPORT_MC_NEE) != 0u;
    k->kind = (int)p->source_kind;
    memcpy(k->src, p->source, sizeof k->src);
    memcpy(k->det, p->detector, sizeof k->det);
    if (p->source_kind == BM_TRANSPORT_SOURCE_BEAM) normalize3(p->beam_dir, k->beam);
    k->max_events = p->max_events;
    k->n = n;
    k->seed = p->seed;
}

// Photons [i0, i1) of n: their flux into acc (overwritten), their tallies
// into t[8]. check_medium validates the medium first.
__attribute__((visibility("hidden"))) bm_status
bm_cpu_transport_mc_range(uint32_t n, const float *med, float *acc,
                          const bm_transport_mc_params *p, uint32_t i0,
                          uint32_t i1, int check_medium, double *t,
                          uint32_t *truncated)
{
    for (int q = 0; q < 8; q++) t[q] = 0.0;
    *truncated = 0u;
    const size_t cells = cells_of(&p->grid);
    if (check_medium) {
        const uint32_t f = medium_flags(med, p);
        if (f != 0u) return flag_status(f);
    }
    mc_job *j = (mc_job *)calloc(1u, sizeof *j);
    if (j == NULL) return BM_ERR_MEMORY;
    mc_kernel_init(&j->k, med, p, n);
    uint64_t *pre = NULL;
    int pre_slot = -1;
    bm_status st = BM_OK;
    if (p->source_kind == BM_TRANSPORT_SOURCE_VOLUME) {
        pre = (uint64_t *)scratch_borrow((cells + 1u) * sizeof(uint64_t),
                                         &pre_slot);
        if (pre == NULL) {
            free(j);
            return BM_ERR_MEMORY;
        }
        const uint64_t q = emission_prefix(med, cells, pre);
        if (q == 0u) {
            st = BM_ERR_RANGE;
        } else {
            uint32_t r[4];
            philox(0u, 0u, 0u, TR_TAG_COMB, (uint32_t)p->seed,
                   (uint32_t)(p->seed >> 32), r);
            j->k.pre = pre;
            j->k.step = q / n;
            j->k.rem = q % n;
            j->k.off = comb_off(r[0] >> 8, j->k.step);
        }
    }
    if (st == BM_OK && i1 > i0) {
        uint32_t parts = tr_threads(p->threads, (uint64_t)(i1 - i0), 256u);
        while (parts > 1u && (size_t)parts * cells * 4u > TR_PRIVATE_GRID_CAP) {
            parts--;
        }
        int slots[BM_TRANSPORT_MAX_THREADS];
        void *bufs[BM_TRANSPORT_MAX_THREADS];
        j->grids[0] = acc;
        uint32_t got = 1u;
        for (uint32_t q = 1u; q < parts; q++) {
            bufs[q] = scratch_borrow(cells * sizeof(float), &slots[q]);
            if (bufs[q] == NULL) break;
            j->grids[q] = (float *)bufs[q];
            got++;
        }
        j->parts = got;
        j->p0 = i0;
        j->p1 = i1;
        tr_run(mc_part, j, j->parts);
        if (j->parts > 1u) {
            sum_grids(acc, j->grids + 1, j->parts - 1u, cells, 1, p->threads);
        }
        for (uint32_t q = 0u; q < j->parts; q++) {
            for (int a = 0; a < 8; a++) t[a] += j->acc[q].t[a];
            *truncated += j->acc[q].truncated;
        }
        for (uint32_t q = 1u; q < got; q++) scratch_release(slots[q], bufs[q]);
    } else if (st == BM_OK) {
        memset(acc, 0, cells * sizeof(float));
    }
    if (pre != NULL) scratch_release(pre_slot, pre);
    free(j);
    return st;
}

static void tally_store(float *tally, const double *t)
{
    for (int q = 0; q < 8; q++) pair_store(tally + 2 * q, t[q]);
}

bm_status bm_cpu_transport_mc_radiative_f32(
    uint32_t n, const float *medium, float *flux, float *tally,
    const bm_transport_mc_params *p, bm_transport_info *info)
{
    CHK(bm_transport_mc_params_check(p));
    if (n > BM_TRANSPORT_MAX_ITEMS) return BM_ERR_RANGE;
    info_clear(info);
    if (medium == NULL || flux == NULL || tally == NULL) return BM_ERR_ARG;
    const size_t cells = cells_of(&p->grid);
    void *const outs[2] = {flux, tally};
    const size_t ol[2] = {cells * 4u, BM_TRANSPORT_TALLY_FLOATS * 4u};
    const void *const ins[1] = {medium};
    const size_t il[1] = {cells * 16u};
    if (alias_bad(outs, ol, NULL, 2, ins, il, 1)) return BM_ERR_ARG;
    double t[8];
    uint32_t trunc = 0u;
    bm_status st = BM_OK;
    if (n == 0u) {
        const uint32_t f = medium_flags(medium, p);
        st = flag_status(f);
        if (st == BM_OK) {
            memset(flux, 0, cells * sizeof(float));
            memset(t, 0, sizeof t);
        }
    } else {
        st = bm_cpu_transport_mc_range(n, medium, flux, p, 0u, n, 1, t,
                                       &trunc);
    }
    if (st != BM_OK) return st;
    tally_store(tally, t);
    for (int q = 0; q < 8; q++) {
        if (!isfinite(t[q])) return BM_ERR_NONFINITE;
    }
    for (size_t c = 0u; c < cells; c++) {
        if (!(fabsf(flux[c]) <= FLT_MAX)) return BM_ERR_NONFINITE;
    }
    if (info != NULL) {
        info->cpu_items = n;
        info->events = trunc;
        memcpy(info->totals, t, sizeof t);
        return info_finite_status(info);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. Monte Carlo k-eigenvalue
// ---------------------------------------------------------------------------

typedef struct keff_k {
    tgeo g;
    const uint32_t *mat;
    const float *xs;
    uint32_t G, row, reflect, n, gen;
    float maj[BM_TRANSPORT_MAX_GROUPS], inv_maj[BM_TRANSPORT_MAX_GROUPS];
    uint64_t seed;
} keff_k;

typedef struct hist_acc {
    double kc, kt;
    uint32_t leaks, truncated;
} hist_acc;

static inline const float *mat_row(const keff_k *k, uint32_t m)
{
    return k->xs + (size_t)m * k->row;
}

// Group drawn from chi of the material at x (group 0 when chi sums to 0).
static uint32_t sample_chi(const keff_k *k, const float *row, float xi)
{
    const float *chi = row + 2u * k->G;
    float tot = 0.0f;
    for (uint32_t g = 0u; g < k->G; g++) tot += chi[g];
    if (!(tot > 0.0f)) return 0u;
    const float target = xi * tot;
    float cum = 0.0f;
    uint32_t last = 0u;
    for (uint32_t g = 0u; g < k->G; g++) {
        if (chi[g] > 0.0f) last = g;
        cum += chi[g];
        if (target < cum) return g;
    }
    return last;
}

static uint32_t sample_scatter(const keff_k *k, const float *row, uint32_t g,
                               float tot, float xi)
{
    const float *ss = row + 3u * k->G + (size_t)g * k->G;
    const float target = xi * tot;
    float cum = 0.0f;
    uint32_t last = g;
    for (uint32_t h = 0u; h < k->G; h++) {
        if (ss[h] > 0.0f) last = h;
        cum += ss[h];
        if (target < cum) return h;
    }
    return last;
}

static inline float scat_total(const keff_k *k, const float *row, uint32_t g)
{
    const float *ss = row + 3u * k->G + (size_t)g * k->G;
    float s = 0.0f;
    for (uint32_t h = 0u; h < k->G; h++) s += ss[h];
    return s;
}

// Moves x along d by s, mirroring at REFLECT walls and adding nu_sigma_f
// times path length into *kt; returns 1 when the history leaks, 2 when it
// passes the bounce cap.
static int keff_fly(const keff_k *k, float *x, float *d, float s, uint32_t g,
                    double *kt)
{
    const tgeo *G = &k->g;
    for (uint32_t b = 0u; b < TR_BOUNCE_CAP; b++) {
        dda w;
        dda_init(&w, G, x, d, x);
        float t = 0.0f, acc = 0.0f;
        int left = 0, wall = -1;
        float tw = s;
        for (;;) {
            int ax;
            const float tn = dda_next(&w, G, s, &ax);
            if (tn > t) {
                const float *row = mat_row(k, k->mat[dda_cell(&w, G)]);
                acc = fmaf(row[k->G + g], tn - t, acc);
            }
            if (ax < 0) break;
            if (!dda_step(&w, G, ax)) {
                left = 1;
                wall = ax;
                tw = tn;
                break;
            }
            t = fmaxf(t, tn);
        }
        *kt += acc;
        if (!left) {
            for (int a = 0; a < 3; a++) {
                x[a] = fminf(fmaxf(fmaf(s, d[a], x[a]), 0.0f), G->len[a]);
            }
            return 0;
        }
        if (!k->reflect) return 1;
        for (int a = 0; a < 3; a++) {
            x[a] = fminf(fmaxf(fmaf(tw, d[a], x[a]), 0.0f), G->len[a]);
        }
        x[wall] = d[wall] > 0.0f ? G->len[wall] : 0.0f;
        d[wall] = -d[wall];
        s -= tw;
        if (!(s > 0.0f)) return 0;
    }
    return 2;
}

// One history from site x0: its fission weight, site and estimator sums.
static void history_run(const keff_k *k, uint32_t i, const float *x0,
                        float *site, uint32_t *q, hist_acc *acc)
{
    rng R;
    rng_init(&R, k->seed, i, k->gen, TR_TAG_KEFF);
    float x[3] = {x0[0], x0[1], x0[2]}, d[3];
    const float *row = mat_row(k, k->mat[cell_at(&k->g, x)]);
    uint32_t g = sample_chi(k, row, u_half(rng_u32(&R)));
    iso_dir(&R, d);
    float W = 0.0f;
    site[0] = x[0];
    site[1] = x[1];
    site[2] = x[2];
    double kt = 0.0;
    uint32_t real = 0u, ev = 0u;
    for (;;) {
        if (ev++ >= TR_TENTATIVE_CAP) {
            acc->truncated++;
            break;
        }
        const float s = exp_draw(&R) * k->inv_maj[g];
        const float v = u_half(rng_u32(&R));
        const int fl = keff_fly(k, x, d, s, g, &kt);
        if (fl == 1) {
            acc->leaks++;
            break;
        }
        if (fl == 2) {
            acc->truncated++;
            break;
        }
        row = mat_row(k, k->mat[cell_at(&k->g, x)]);
        const float st = row[g];
        if (!(v * k->maj[g] < st)) continue;
        const float f = row[k->G + g] / st;
        if (f > 0.0f) {
            W += f;
            if (u_half(rng_u32(&R)) * W < f) {
                site[0] = x[0];
                site[1] = x[1];
                site[2] = x[2];
            }
        }
        const float sst = scat_total(k, row, g);
        if (!(u_half(rng_u32(&R)) * st < sst)) break;
        g = sample_scatter(k, row, g, sst, u_half(rng_u32(&R)));
        iso_dir(&R, d);
        if (++real >= BM_TRANSPORT_MAX_EVENTS) {
            acc->truncated++;
            break;
        }
    }
    acc->kc += W;
    acc->kt += kt;
    const float qf = fminf(floorf(W * TR_SITE_SCALE + u_half(rng_u32(&R))),
                           TR_SITE_QMAX);
    *q = (uint32_t)qf;
}

typedef struct keff_job {
    keff_k k;
    const float *src;
    float *sites;
    uint32_t *q;
    uint64_t *pre;
    float *next;
    uint64_t step, rem, off;
    uint32_t parts, phase;
    hist_acc acc[BM_TRANSPORT_MAX_THREADS];
    uint64_t chunk[BM_TRANSPORT_MAX_THREADS + 1];
} keff_job;

static void keff_part(void *ctx, uint32_t t)
{
    keff_job *j = (keff_job *)ctx;
    const uint32_t n = j->k.n;
    const uint32_t a = (uint32_t)((uint64_t)n * t / j->parts);
    const uint32_t b = (uint32_t)((uint64_t)n * (t + 1u) / j->parts);
    if (j->phase == 0u) {
        hist_acc acc = {0.0, 0.0, 0u, 0u};
        for (uint32_t i = a; i < b; i++) {
            history_run(&j->k, i, j->src + 3u * (size_t)i,
                        j->sites + 3u * (size_t)i, j->q + i, &acc);
        }
        j->acc[t] = acc;
        uint64_t s = 0u;
        for (uint32_t i = a; i < b; i++) s += j->q[i];
        j->chunk[t] = s;
    } else if (j->phase == 1u) {
        uint64_t s = j->chunk[t];
        for (uint32_t i = a; i < b; i++) {
            j->pre[i] = s;
            s += j->q[i];
        }
    } else {
        for (uint32_t i = a; i < b; i++) {
            const uint64_t tt = comb_at(i, j->step, j->rem, n, j->off);
            const uint32_t h = prefix_find(j->pre, n, tt);
            memcpy(j->next + 3u * (size_t)i, j->sites + 3u * (size_t)h,
                   3u * sizeof(float));
        }
    }
}

static float site_entropy(const tgeo *g, const float *s, uint32_t n,
                          uint32_t *bins)
{
    uint32_t nb[3];
    for (int a = 0; a < 3; a++) {
        nb[a] = (uint32_t)g->n[a] < BM_TRANSPORT_ENTROPY_BINS
                    ? (uint32_t)g->n[a]
                    : BM_TRANSPORT_ENTROPY_BINS;
    }
    const uint32_t tot = nb[0] * nb[1] * nb[2];
    memset(bins, 0, tot * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t b[3];
        for (int a = 0; a < 3; a++) {
            float f = floorf(s[3u * i + a] / g->len[a] * (float)nb[a]);
            f = fminf(fmaxf(f, 0.0f), (float)(nb[a] - 1u));
            b[a] = (uint32_t)f;
        }
        bins[(b[2] * nb[1] + b[1]) * nb[0] + b[0]]++;
    }
    double h = 0.0;
    for (uint32_t q = 0u; q < tot; q++) {
        if (bins[q] == 0u) continue;
        const double pr = (double)bins[q] / (double)n;
        h -= pr * log2(pr);
    }
    return (float)h;
}

// Material table checks and the group majorants.
static uint32_t xs_flags(const float *xs, uint32_t nm, uint32_t G, float *maj)
{
    const uint32_t row = 3u * G + G * G;
    uint32_t f = 0u;
    for (uint32_t g = 0u; g < G; g++) maj[g] = 0.0f;
    for (uint32_t m = 0u; m < nm; m++) {
        const float *r = xs + (size_t)m * row;
        for (uint32_t i = 0u; i < row; i++) {
            f |= val_flags(r[i], 0.0f, BM_TRANSPORT_MAX_SIGMA);
        }
        if ((f & TR_F_NONFINITE) != 0u) return f;
        for (uint32_t g = 0u; g < G; g++) {
            double s = 0.0;
            for (uint32_t h = 0u; h < G; h++) s += r[3u * G + g * G + h];
            if (s > (double)r[g]) f |= TR_F_RANGE;
            maj[g] = fmaxf(maj[g], r[g]);
        }
    }
    for (uint32_t g = 0u; g < G; g++) {
        if (!(maj[g] > 0.0f)) f |= TR_F_RANGE;
    }
    return f;
}

typedef struct matcheck_job {
    const uint32_t *mat;
    size_t count;
    uint32_t nm, parts;
    uint32_t flags[BM_TRANSPORT_MAX_THREADS];
} matcheck_job;

static void matcheck_part(void *ctx, uint32_t t)
{
    matcheck_job *j = (matcheck_job *)ctx;
    const size_t a = j->count * t / j->parts;
    const size_t b = j->count * (t + 1u) / j->parts;
    uint32_t f = 0u;
    for (size_t c = a; c < b; c++) {
        if (j->mat[c] >= j->nm) f |= TR_F_RANGE;
    }
    j->flags[t] = f;
}

static uint32_t sites_flags(const tgeo *g, const float *s, uint32_t n)
{
    uint32_t f = 0u;
    for (uint32_t i = 0u; i < 3u * n; i++) {
        if (!fin(s[i])) return TR_F_NONFINITE;
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (int a = 0; a < 3; a++) {
            const float v = s[3u * i + a];
            if (!(v >= 0.0f && v <= g->len[a])) f |= TR_F_RANGE;
        }
    }
    return f;
}

bm_status bm_cpu_transport_mc_keff_f32(uint32_t n, const uint32_t *mat,
                                       const float *xs, float *src,
                                       float *gen_out,
                                       const bm_transport_keff_params *p,
                                       bm_transport_info *info)
{
    CHK(bm_transport_keff_params_check(p));
    if (n < 1u || n > BM_TRANSPORT_MAX_ITEMS) return BM_ERR_RANGE;
    info_clear(info);
    if (mat == NULL || xs == NULL || src == NULL || gen_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t cells = cells_of(&p->grid);
    const uint32_t G = p->n_groups;
    const size_t row = 3u * G + (size_t)G * G;
    void *const outs[2] = {src, gen_out};
    const size_t ol[2] = {(size_t)n * 12u, (size_t)p->n_gen * 16u};
    const int same[2] = {2, -1};
    const void *const ins[3] = {mat, xs, src};
    const size_t il[3] = {cells * 4u, (size_t)p->n_materials * row * 4u,
                          (size_t)n * 12u};
    if (alias_bad(outs, ol, same, 2, ins, il, 3)) return BM_ERR_ARG;

    keff_job *j = (keff_job *)calloc(1u, sizeof *j);
    if (j == NULL) return BM_ERR_MEMORY;
    tgeo_init(&j->k.g, &p->grid);
    uint32_t f = xs_flags(xs, p->n_materials, G, j->k.maj);
    if ((f & TR_F_NONFINITE) == 0u) {
        matcheck_job mj;
        memset(&mj, 0, sizeof mj);
        mj.mat = mat;
        mj.count = cells;
        mj.nm = p->n_materials;
        mj.parts = tr_threads(p->threads, cells, TR_MIN_CELLS_PER_THREAD);
        tr_run(matcheck_part, &mj, mj.parts);
        for (uint32_t t = 0u; t < mj.parts; t++) f |= mj.flags[t];
        f |= sites_flags(&j->k.g, src, n);
    }
    if (f != 0u) {
        free(j);
        return flag_status(f);
    }
    for (uint32_t g = 0u; g < G; g++) j->k.inv_maj[g] = 1.0f / j->k.maj[g];
    j->k.mat = mat;
    j->k.xs = xs;
    j->k.G = G;
    j->k.row = (uint32_t)row;
    j->k.reflect = p->bc == BM_TRANSPORT_REFLECT;
    j->k.n = n;
    j->k.seed = p->seed;

    const size_t bytes = (size_t)n * (3u * 4u * 3u + 4u + 8u) + 8u +
                         BM_TRANSPORT_ENTROPY_BINS * BM_TRANSPORT_ENTROPY_BINS *
                             BM_TRANSPORT_ENTROPY_BINS * 4u;
    int slot = -1;
    uint8_t *mem = (uint8_t *)scratch_borrow(bytes, &slot);
    if (mem == NULL) {
        free(j);
        return BM_ERR_MEMORY;
    }
    uint64_t *pre = (uint64_t *)mem;
    float *cur = (float *)(mem + (size_t)n * 8u + 8u);
    float *nxt = cur + 3u * (size_t)n;
    float *sites = nxt + 3u * (size_t)n;
    uint32_t *q = (uint32_t *)(sites + 3u * (size_t)n);
    uint32_t *bins = q + n;
    memcpy(cur, src, (size_t)n * 12u);
    j->sites = sites;
    j->q = q;
    j->pre = pre;
    j->parts = tr_threads(p->threads, n, 256u);
    double kc_sum = 0.0, kt_sum = 0.0;
    bm_status st = BM_OK;
    uint32_t trunc = 0u;
    for (uint32_t gen = 0u; gen < p->n_gen && st == BM_OK; gen++) {
        const float H = site_entropy(&j->k.g, cur, n, bins);
        j->k.gen = gen;
        j->src = cur;
        j->next = nxt;
        j->phase = 0u;
        tr_run(keff_part, j, j->parts);
        double kc = 0.0, kt = 0.0;
        uint32_t leaks = 0u;
        uint64_t total = 0u;
        for (uint32_t t = 0u; t < j->parts; t++) {
            kc += j->acc[t].kc;
            kt += j->acc[t].kt;
            leaks += j->acc[t].leaks;
            trunc += j->acc[t].truncated;
            const uint64_t c = j->chunk[t];
            j->chunk[t] = total;
            total += c;
        }
        float *row_out = gen_out + 4u * (size_t)gen;
        row_out[0] = (float)(kc / n);
        row_out[1] = (float)(kt / n);
        row_out[2] = H;
        row_out[3] = (float)((double)leaks / n);
        kc_sum += kc / n;
        kt_sum += kt / n;
        if (!isfinite(row_out[0]) || !isfinite(row_out[1])) {
            st = BM_ERR_NONFINITE;
            break;
        }
        if (total == 0u) {
            st = BM_ERR_RANGE;
            break;
        }
        j->phase = 1u;
        tr_run(keff_part, j, j->parts);
        uint32_t r[4];
        philox(0xFFFFFFFFu, 0u, gen, TR_TAG_COMB, (uint32_t)p->seed,
               (uint32_t)(p->seed >> 32), r);
        j->step = total / n;
        j->rem = total % n;
        j->off = comb_off(r[0] >> 8, j->step);
        j->phase = 2u;
        tr_run(keff_part, j, j->parts);
        float *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    if (st == BM_OK) {
        memcpy(src, cur, (size_t)n * 12u);
        if (info != NULL) {
            const float *last = gen_out + 4u * (size_t)(p->n_gen - 1u);
            info->cpu_items = n;
            info->iterations = p->n_gen;
            info->events = trunc;
            for (int c = 0; c < 4; c++) info->totals[c] = last[c];
            info->totals[4] = kc_sum / p->n_gen;
            info->totals[5] = kt_sum / p->n_gen;
            st = info_finite_status(info);
        }
    }
    scratch_release(slot, mem);
    free(j);
    return st;
}

// ---------------------------------------------------------------------------
// 4. Discrete ordinates
// ---------------------------------------------------------------------------

static const double g_sn_mu1sq[5] = {0.0, 1.0 / 3.0, 0.1225148, 0.0710935,
                                     1.0 / 21.0};

// Solves the small dense system a x = b (n <= 3) by Gaussian elimination.
static void solve_small(double a[3][3], double *b, int n)
{
    for (int c = 0; c < n; c++) {
        int pv = c;
        for (int r = c + 1; r < n; r++) {
            if (fabs(a[r][c]) > fabs(a[pv][c])) pv = r;
        }
        for (int k = 0; k < n; k++) {
            const double s = a[c][k];
            a[c][k] = a[pv][k];
            a[pv][k] = s;
        }
        const double sb = b[c];
        b[c] = b[pv];
        b[pv] = sb;
        for (int r = c + 1; r < n; r++) {
            const double f = a[r][c] / a[c][c];
            for (int k = c; k < n; k++) a[r][k] -= f * a[c][k];
            b[r] -= f * b[c];
        }
    }
    for (int r = n - 1; r >= 0; r--) {
        double s = b[r];
        for (int k = r + 1; k < n; k++) s -= a[r][k] * b[k];
        b[r] = s / a[r][r];
    }
}

bm_status bm_transport_sn_quadrature(uint32_t order, float *dirs,
                                     uint32_t *n_angles)
{
    if (n_angles == NULL) return BM_ERR_ARG;
    if (order != 2u && order != 4u && order != 6u && order != 8u) {
        return BM_ERR_RANGE;
    }
    const int L = (int)order / 2;
    const uint32_t per_oct = (uint32_t)(L * (L + 1) / 2);
    *n_angles = 8u * per_oct;
    if (dirs == NULL) return BM_OK;
    double mu[5];
    const double m1 = g_sn_mu1sq[L];
    const double del = L > 1 ? 2.0 * (1.0 - 3.0 * m1) / (double)(order - 2u)
                             : 0.0;
    for (int i = 1; i <= L; i++) mu[i] = sqrt(m1 + (double)(i - 1) * del);
    // Point classes: sorted level triples; their weights match the even
    // moments 1, 1/5, 1/7 of mu_x over the octant.
    int lev[10][3], cls[10];
    int cnt = 0, ncls = 0, key[4][3];
    for (int i = 1; i <= L; i++) {
        for (int j = 1; j <= L; j++) {
            const int k = L + 2 - i - j;
            if (k < 1) continue;
            lev[cnt][0] = i;
            lev[cnt][1] = j;
            lev[cnt][2] = k;
            int s[3] = {i, j, k};
            for (int x = 0; x < 2; x++) {
                for (int y = 0; y < 2 - x; y++) {
                    if (s[y] > s[y + 1]) {
                        const int tmp = s[y];
                        s[y] = s[y + 1];
                        s[y + 1] = tmp;
                    }
                }
            }
            int c = -1;
            for (int q = 0; q < ncls; q++) {
                if (key[q][0] == s[0] && key[q][1] == s[1] &&
                    key[q][2] == s[2]) {
                    c = q;
                }
            }
            if (c < 0) {
                c = ncls++;
                memcpy(key[c], s, sizeof s);
            }
            cls[cnt++] = c;
        }
    }
    double a[3][3] = {{0}}, w[3] = {0};
    const int mom[3] = {0, 4, 6};
    const double rhs[3] = {1.0, 0.2, 1.0 / 7.0};
    for (int e = 0; e < ncls; e++) {
        for (int p = 0; p < cnt; p++) {
            a[e][cls[p]] += pow(mu[lev[p][0]], mom[e]);
        }
        w[e] = rhs[e];
    }
    solve_small(a, w, ncls);
    for (uint32_t o = 0u; o < 8u; o++) {
        for (int p = 0; p < cnt; p++) {
            float *d = dirs + 4u * (o * per_oct + (uint32_t)p);
            d[0] = (float)((o & 1u) ? -mu[lev[p][0]] : mu[lev[p][0]]);
            d[1] = (float)((o & 2u) ? -mu[lev[p][1]] : mu[lev[p][1]]);
            d[2] = (float)((o & 4u) ? -mu[lev[p][2]] : mu[lev[p][2]]);
            d[3] = (float)(w[cls[p]] / 8.0);
        }
    }
    return BM_OK;
}

typedef struct sn_k {
    tgeo g;
    const float *sigt, *sigs, *q, *phi_old;
    float *psi;
    const float *dirs;
    uint32_t per_oct, n_angles;
    int aniso, dd;
} sn_k;

// Sweeps directions a0 .. a0 + width - 1 (width <= 4, one octant), adding
// sum_m w_m psi_m into acc and the wall outflow into *leak.
static void sn_sweep4(const sn_k *k, uint32_t a0, uint32_t width, float *acc,
                      float *yrow, float *zpl, double *leak)
{
    const tgeo *g = &k->g;
    const uint32_t oct = a0 / k->per_oct;
    const int nx = g->n[0], ny = g->n[1], nz = g->n[2];
    const float cf = k->dd ? 2.0f : 1.0f;
    // Spare vector elements carry weight 0 and a normalized direction, which keeps
    // their denominators positive.
    float mu[4], et[4], xi[4], wt[4] = {0};
    for (uint32_t l = 0u; l < 4u; l++) {
        mu[l] = 0.57735026918962576f;
        et[l] = mu[l];
        xi[l] = mu[l];
    }
    for (uint32_t l = 0u; l < width; l++) {
        const float *d = k->dirs + 4u * (a0 + l);
        mu[l] = fabsf(d[0]);
        et[l] = fabsf(d[1]);
        xi[l] = fabsf(d[2]);
        wt[l] = d[3];
    }
    const float32x4_t vw = vld1q_f32(wt);
    const float32x4_t cx = vmulq_n_f32(vld1q_f32(mu), cf * g->invh[0]);
    const float32x4_t cy = vmulq_n_f32(vld1q_f32(et), cf * g->invh[1]);
    const float32x4_t cz = vmulq_n_f32(vld1q_f32(xi), cf * g->invh[2]);
    const float32x4_t cs = vaddq_f32(cx, vaddq_f32(cy, cz));
    const float32x4_t two = vdupq_n_f32(2.0f);
    memset(yrow, 0, (size_t)nx * 4u * sizeof(float));
    memset(zpl, 0, (size_t)nx * ny * 4u * sizeof(float));
    const int sx = (oct & 1u) ? -1 : 1, sy = (oct & 2u) ? -1 : 1;
    const int sz = (oct & 4u) ? -1 : 1;
    const size_t cells = g->cells;
    float32x4_t lx = vdupq_n_f32(0.0f), ly = vdupq_n_f32(0.0f);
    for (int kk = 0; kk < nz; kk++) {
        const int kz = sz > 0 ? kk : nz - 1 - kk;
        for (int jj = 0; jj < ny; jj++) {
            const int jy = sy > 0 ? jj : ny - 1 - jj;
            float32x4_t xin = vdupq_n_f32(0.0f);
            const size_t rowc = ((size_t)kz * ny + jy) * nx;
            float *zr = zpl + (size_t)jy * nx * 4u;
            for (int ii = 0; ii < nx; ii++) {
                const int ix = sx > 0 ? ii : nx - 1 - ii;
                const size_t c = rowc + (size_t)ix;
                float32x4_t qv;
                if (k->aniso) {
                    float qa[4] = {0};
                    for (uint32_t l = 0u; l < width; l++) {
                        qa[l] = k->q[(size_t)(a0 + l) * cells + c];
                    }
                    qv = vaddq_f32(vld1q_f32(qa),
                                   vdupq_n_f32(k->sigs[c] * k->phi_old[c]));
                } else {
                    qv = vdupq_n_f32(fmaf(k->sigs[c], k->phi_old[c], k->q[c]));
                }
                float32x4_t yin = vld1q_f32(yrow + 4u * (size_t)ix);
                float32x4_t zin = vld1q_f32(zr + 4u * (size_t)ix);
                float32x4_t num = vfmaq_f32(qv, cx, xin);
                num = vfmaq_f32(num, cy, yin);
                num = vfmaq_f32(num, cz, zin);
                const float32x4_t den = vaddq_f32(vdupq_n_f32(k->sigt[c]), cs);
                const float32x4_t ps = vdivq_f32(num, den);
                if (k->dd) {
                    xin = vfmaq_f32(vnegq_f32(xin), two, ps);
                    yin = vfmaq_f32(vnegq_f32(yin), two, ps);
                    zin = vfmaq_f32(vnegq_f32(zin), two, ps);
                } else {
                    xin = ps;
                    yin = ps;
                    zin = ps;
                }
                vst1q_f32(yrow + 4u * (size_t)ix, yin);
                vst1q_f32(zr + 4u * (size_t)ix, zin);
                acc[c] += vaddvq_f32(vmulq_f32(vw, ps));
                if (k->psi != NULL) {
                    float pv[4];
                    vst1q_f32(pv, ps);
                    for (uint32_t l = 0u; l < width; l++) {
                        k->psi[(size_t)(a0 + l) * cells + c] = pv[l];
                    }
                }
            }
            lx = vaddq_f32(lx, xin);
        }
        for (int ii = 0; ii < nx; ii++) {
            ly = vaddq_f32(ly, vld1q_f32(yrow + 4u * (size_t)ii));
        }
        memset(yrow, 0, (size_t)nx * 4u * sizeof(float));
    }
    float32x4_t lz = vdupq_n_f32(0.0f);
    for (size_t c = 0u; c < (size_t)nx * ny; c++) {
        lz = vaddq_f32(lz, vld1q_f32(zpl + 4u * c));
    }
    float vx[4], vy[4], vz[4];
    vst1q_f32(vx, lx);
    vst1q_f32(vy, ly);
    vst1q_f32(vz, lz);
    const double ax = (double)g->h[1] * g->h[2], ay = (double)g->h[0] * g->h[2];
    const double az = (double)g->h[0] * g->h[1];
    double s = 0.0;
    for (uint32_t l = 0u; l < width; l++) {
        s += (double)wt[l] * ((double)mu[l] * ax * vx[l] +
                              (double)et[l] * ay * vy[l] +
                              (double)xi[l] * az * vz[l]);
    }
    *leak += s;
}

// The vector tasks of directions [a0, a1): runs of up to four directions in
// one octant.
static uint32_t sn_tasks(uint32_t a0, uint32_t a1, uint32_t per_oct,
                         uint32_t *start, uint32_t *width)
{
    uint32_t n = 0u, a = a0;
    while (a < a1) {
        const uint32_t oct_end = (a / per_oct + 1u) * per_oct;
        uint32_t l = a1 - a;
        if (l > 4u) l = 4u;
        if (a + l > oct_end) l = oct_end - a;
        start[n] = a;
        width[n] = l;
        n++;
        a += l;
    }
    return n;
}

typedef struct sn_job {
    sn_k k;
    uint32_t ntask, parts;
    uint32_t start[BM_TRANSPORT_MAX_ANGLES], width[BM_TRANSPORT_MAX_ANGLES];
    float *acc[BM_TRANSPORT_MAX_THREADS];
    float *face[BM_TRANSPORT_MAX_THREADS];
    double leak[BM_TRANSPORT_MAX_THREADS];
} sn_job;

static void sn_part(void *ctx, uint32_t t)
{
    sn_job *j = (sn_job *)ctx;
    float *acc = j->acc[t];
    memset(acc, 0, j->k.g.cells * sizeof(float));
    float *yrow = j->face[t];
    float *zpl = yrow + 4u * (size_t)j->k.g.n[0];
    double leak = 0.0;
    for (uint32_t q = t; q < j->ntask; q += j->parts) {
        sn_sweep4(&j->k, j->start[q], j->width[q], acc, yrow, zpl, &leak);
    }
    j->leak[t] = leak;
}

typedef struct sn_ws {
    float *mem;
    int slot;
} sn_ws;

// Sweeps directions [a0, a1) from phi_old into acc (cells, overwritten);
// returns the wall outflow in *leak.
static bm_status sn_sweep_range(const sn_k *k, uint32_t a0, uint32_t a1,
                                uint32_t threads, float *acc, double *leak)
{
    *leak = 0.0;
    const size_t cells = k->g.cells;
    sn_job *j = (sn_job *)calloc(1u, sizeof *j);
    if (j == NULL) return BM_ERR_MEMORY;
    j->k = *k;
    j->ntask = sn_tasks(a0, a1, k->per_oct, j->start, j->width);
    if (j->ntask == 0u) {
        memset(acc, 0, cells * sizeof(float));
        free(j);
        return BM_OK;
    }
    uint32_t parts = tr_threads(threads, (uint64_t)j->ntask, 1u);
    const size_t face = 4u * ((size_t)k->g.n[0] +
                              (size_t)k->g.n[0] * k->g.n[1]);
    while (parts > 1u && (size_t)parts * cells * 4u > TR_PRIVATE_GRID_CAP) {
        parts--;
    }
    const size_t per = (parts > 1u ? cells : 0u) + face + 16u;
    int slot = -1;
    float *mem = (float *)scratch_borrow((size_t)parts * per * sizeof(float),
                                         &slot);
    if (mem == NULL) {
        free(j);
        return BM_ERR_MEMORY;
    }
    for (uint32_t t = 0u; t < parts; t++) {
        float *base = mem + (size_t)t * per;
        j->acc[t] = (t == 0u) ? acc : base;
        j->face[t] = (t == 0u) ? base : base + cells;
    }
    j->parts = parts;
    tr_run(sn_part, j, parts);
    if (parts > 1u) sum_grids(acc, j->acc + 1, parts - 1u, cells, 1, threads);
    for (uint32_t t = 0u; t < parts; t++) *leak += j->leak[t];
    scratch_release(slot, mem);
    free(j);
    return BM_OK;
}

static uint32_t sn_flags(const float *sigt, const float *sigs, const float *q,
                         const float *phi, const bm_transport_sn_params *p,
                         uint32_t n_angles)
{
    const size_t cells = cells_of(&p->grid);
    const float lo0 = 0.0f, hi0 = BM_TRANSPORT_MAX_SIGMA;
    const float lov = -BM_TRANSPORT_MAX_VALUE, hiv = BM_TRANSPORT_MAX_VALUE;
    uint32_t f = cells_flags(sigt, cells, 1u, 1u, &lo0, &hi0, p->threads);
    f |= cells_flags(sigs, cells, 1u, 1u, &lo0, &hi0, p->threads);
    const size_t nq =
        (p->flags & BM_TRANSPORT_SN_ANISO) != 0u ? cells * n_angles : cells;
    f |= cells_flags(q, nq, 1u, 1u, &lov, &hiv, p->threads);
    f |= cells_flags(phi, cells, 1u, 1u, &lov, &hiv, p->threads);
    if ((f & TR_F_NONFINITE) != 0u) return f;
    for (size_t c = 0u; c < cells; c++) {
        if (sigs[c] > sigt[c]) return f | TR_F_RANGE;
    }
    return f;
}

static void sn_k_init(sn_k *k, const float *sigt, const float *sigs,
                      const float *q, const float *phi_old, float *psi,
                      const float *dirs, uint32_t n_angles,
                      const bm_transport_sn_params *p)
{
    memset(k, 0, sizeof *k);
    tgeo_init(&k->g, &p->grid);
    k->sigt = sigt;
    k->sigs = sigs;
    k->q = q;
    k->phi_old = phi_old;
    k->psi = psi;
    k->dirs = dirs;
    k->n_angles = n_angles;
    k->per_oct = n_angles / 8u;
    k->aniso = (p->flags & BM_TRANSPORT_SN_ANISO) != 0u;
    k->dd = p->scheme == BM_TRANSPORT_SN_DD;
}

// The CPU's share of one source iteration: directions [a0, a1).
__attribute__((visibility("hidden"))) bm_status
bm_cpu_transport_sn_range(const float *sigt, const float *sigs, const float *q,
                          const float *phi_old, float *psi,
                          const bm_transport_sn_params *p, uint32_t a0,
                          uint32_t a1, float *acc, double *leak)
{
    float dirs[4u * BM_TRANSPORT_MAX_ANGLES];
    uint32_t na = 0u;
    CHK(bm_transport_sn_quadrature(p->order, dirs, &na));
    sn_k k;
    sn_k_init(&k, sigt, sigs, q, phi_old, psi, dirs, na, p);
    return sn_sweep_range(&k, a0, a1, p->threads, acc, leak);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_transport_sn_check(const float *sigt, const float *sigs, const float *q,
                          const float *phi, const bm_transport_sn_params *p)
{
    uint32_t na = 0u;
    CHK(bm_transport_sn_quadrature(p->order, NULL, &na));
    return flag_status(sn_flags(sigt, sigs, q, phi, p, na));
}

// Sums of (sigma_t - sigma_s) phi V, Q V and sigma_s (prev - phi) V.
__attribute__((visibility("hidden"))) void
bm_cpu_transport_sn_balance(const float *sigt, const float *sigs,
                            const float *q, const float *phi,
                            const float *prev, const bm_transport_sn_params *p,
                            double *out)
{
    const size_t cells = cells_of(&p->grid);
    const double v = (double)p->grid.dx * p->grid.dy * p->grid.dz;
    double ab = 0.0, src = 0.0, imb = 0.0;
    float dirs[4u * BM_TRANSPORT_MAX_ANGLES];
    uint32_t na = 0u;
    bm_transport_sn_quadrature(p->order, dirs, &na);
    const int aniso = (p->flags & BM_TRANSPORT_SN_ANISO) != 0u;
    for (size_t c = 0u; c < cells; c++) {
        ab += ((double)sigt[c] - sigs[c]) * phi[c];
        imb += (double)sigs[c] * ((double)prev[c] - phi[c]);
        if (aniso) {
            for (uint32_t a = 0u; a < na; a++) {
                src += (double)dirs[4u * a + 3u] * q[(size_t)a * cells + c];
            }
        } else {
            src += q[c];
        }
    }
    out[0] = ab * v;
    out[1] = src * v;
    out[2] = imb * v;
}

bm_status bm_cpu_transport_sn_sweep_f32(const float *sigt, const float *sigs,
                                        const float *q, float *phi,
                                        float *psi,
                                        const bm_transport_sn_params *p,
                                        bm_transport_info *info)
{
    CHK(bm_transport_sn_params_check(p));
    info_clear(info);
    if (sigt == NULL || sigs == NULL || q == NULL || phi == NULL) {
        return BM_ERR_ARG;
    }
    float dirs[4u * BM_TRANSPORT_MAX_ANGLES];
    uint32_t na = 0u;
    CHK(bm_transport_sn_quadrature(p->order, dirs, &na));
    const size_t cells = cells_of(&p->grid);
    const size_t qn =
        (p->flags & BM_TRANSPORT_SN_ANISO) != 0u ? cells * na : cells;
    void *const outs[2] = {phi, psi};
    const size_t ol[2] = {cells * 4u, psi != NULL ? cells * na * 4u : 0u};
    const void *const ins[3] = {sigt, sigs, q};
    const size_t il[3] = {cells * 4u, cells * 4u, qn * 4u};
    if (alias_bad(outs, ol, NULL, 2, ins, il, 3)) return BM_ERR_ARG;
    CHK(flag_status(sn_flags(sigt, sigs, q, phi, p, na)));
    int slot = -1;
    float *mem = (float *)scratch_borrow(2u * cells * sizeof(float), &slot);
    if (mem == NULL) return BM_ERR_MEMORY;
    float *acc = mem, *prev = mem + cells;
    sn_k k;
    sn_k_init(&k, sigt, sigs, q, phi, NULL, dirs, na, p);
    bm_status st = BM_OK;
    double leak = 0.0;
    float res = 0.0f;
    uint32_t it = 0u;
    while (it < p->n_iters) {
        k.psi = psi;
        st = sn_sweep_range(&k, 0u, na, p->threads, acc, &leak);
        if (st != BM_OK) break;
        it++;
        float dmax = 0.0f, pmax = 0.0f;
        for (size_t c = 0u; c < cells; c++) {
            dmax = fmaxf(dmax, fabsf(acc[c] - phi[c]));
            pmax = fmaxf(pmax, fabsf(acc[c]));
        }
        res = pmax > 0.0f ? dmax / pmax : 0.0f;
        memcpy(prev, phi, cells * sizeof(float));
        memcpy(phi, acc, cells * sizeof(float));
        if (p->tol > 0.0f && dmax <= p->tol * pmax) break;
    }
    uint32_t f = 0u;
    for (size_t c = 0u; c < cells && st == BM_OK; c++) {
        if (!fin(phi[c])) f |= TR_F_NONFINITE;
    }
    if (st == BM_OK) st = flag_status(f);
    if (st == BM_OK && info != NULL) {
        double b[3];
        bm_cpu_transport_sn_balance(sigt, sigs, q, phi, prev, p, b);
        info->cpu_items = na;
        info->iterations = it;
        info->residual = res;
        info->totals[0] = leak;
        info->totals[1] = b[0];
        info->totals[2] = b[1];
        info->totals[3] = b[2];
        st = info_finite_status(info);
    }
    scratch_release(slot, mem);
    return st;
}

// ---------------------------------------------------------------------------
// 5. Flux-limited diffusion
// ---------------------------------------------------------------------------

// scale * lambda / sigma on a face from the two cells' sigma_t and E: kappa
// = dt D / h^2 for scale = c dt / h^2, D / h for scale = c / h.
static inline float fld_kappa(int lim, float scale, float s0, float s1,
                              float e0, float e1, float h)
{
    const float sf = 0.5f * (s0 + s1);
    const float ef = 0.5f * (e0 + e1);
    const float de = fabsf(e1 - e0);
    const float gr = (de > 0.0f && ef > 0.0f) ? de / (h * ef) : 0.0f;
    float lam;
    if (lim == BM_TRANSPORT_LIMITER_LARSEN) {
        return scale / sqrtf(9.0f * sf * sf + gr * gr);
    } else if (lim == BM_TRANSPORT_LIMITER_LP) {
        const float r = gr / sf;
        if (r < 0.5f) {
            const float r2 = r * r;
            lam = 1.0f / 3.0f +
                  r2 * (-1.0f / 45.0f +
                        r2 * (2.0f / 945.0f +
                              r2 * (-1.0f / 4725.0f + r2 * (2.0f / 93555.0f))));
        } else if (r > 20.0f) {
            lam = (1.0f - 1.0f / r) / r;
        } else {
            const float ct = 1.0f + 2.0f / expm1f(2.0f * r);
            lam = (ct - 1.0f / r) / r;
        }
    } else {
        lam = 1.0f / 3.0f;
    }
    return scale * (lam / sf);
}

typedef struct fld_k {
    tgeo g;
    uint32_t G, lim, periodic, iters;
    float c, dt;
    float *e;
    const float *sa, *st, *q;
    float *kap, *x, *r, *z, *p, *ap, *scal;
    float c_dt_h2[3], c_h[3];
} fld_k;

enum {
    FLD_COEF = 0u,   // face coefficients and the scale's partial maxima
    FLD_GUESS = 1u,  // x = E / s
    FLD_START = 2u,  // r = b - A x, z = M^-1 r, p = z
    FLD_SPMV = 3u,   // A p and p.Ap
    FLD_UPDATE = 4u, // x, r, z and r.z
    FLD_DIR = 5u,    // p = z + beta p
    FLD_FINISH = 6u  // E = max(s x, 0)
};

typedef struct fld_job {
    fld_k k;
    uint32_t phase, parts;
    uint32_t flags[BM_TRANSPORT_MAX_THREADS];
    double d[BM_TRANSPORT_MAX_THREADS][BM_TRANSPORT_MAX_GROUPS][2];
    float mx[BM_TRANSPORT_MAX_THREADS][BM_TRANSPORT_MAX_GROUPS];
    double alpha[BM_TRANSPORT_MAX_GROUPS], beta[BM_TRANSPORT_MAX_GROUPS];
    int active[BM_TRANSPORT_MAX_GROUPS];
} fld_job;

static inline int64_t fld_nb(const fld_k *k, int a, int dir, const int *ijk,
                             size_t c)
{
    const int n = k->g.n[a];
    const int64_t stride = a == 0 ? 1 : (a == 1 ? (int64_t)k->g.nx
                                                : (int64_t)k->g.nxy);
    const int v = ijk[a] + dir;
    if (v >= 0 && v < n) return (int64_t)c + dir * stride;
    if (!k->periodic) return -1;
    return (int64_t)c + (dir > 0 ? -(int64_t)(n - 1) : (int64_t)(n - 1)) *
                            stride;
}

// sum_f kappa_f (v_c - v_nb) over the six faces, and the diagonal.
static inline float fld_lap(const fld_k *k, const float *kap, const float *v,
                            size_t c, const int *ijk, float *diag)
{
    const size_t cells = k->g.cells;
    float s = 0.0f, dg = 0.0f;
    for (int a = 0; a < 3; a++) {
        const int64_t up = fld_nb(k, a, 1, ijk, c);
        const int64_t dn = fld_nb(k, a, -1, ijk, c);
        if (up >= 0) {
            const float kf = kap[(size_t)a * cells + c];
            s = fmaf(kf, v[c] - v[up], s);
            dg += kf;
        }
        if (dn >= 0) {
            const float kf = kap[(size_t)a * cells + (size_t)dn];
            s = fmaf(kf, v[c] - v[dn], s);
            dg += kf;
        }
    }
    *diag = dg;
    return s;
}

static inline float fld_diag(const fld_k *k, const float *kap, size_t c,
                             const int *ijk)
{
    const size_t cells = k->g.cells;
    float dg = 0.0f;
    for (int a = 0; a < 3; a++) {
        const int64_t up = fld_nb(k, a, 1, ijk, c);
        const int64_t dn = fld_nb(k, a, -1, ijk, c);
        if (up >= 0) dg += kap[(size_t)a * cells + c];
        if (dn >= 0) dg += kap[(size_t)a * cells + (size_t)dn];
    }
    return dg;
}

static inline void cell_ijk(const tgeo *g, size_t c, int *ijk)
{
    ijk[0] = (int)(c % g->nx);
    ijk[1] = (int)((c / g->nx) % (size_t)g->n[1]);
    ijk[2] = (int)(c / g->nxy);
}

static void fld_part(void *ctx, uint32_t t)
{
    fld_job *j = (fld_job *)ctx;
    fld_k *k = &j->k;
    const size_t cells = k->g.cells;
    const size_t a = cells * t / j->parts, b = cells * (t + 1u) / j->parts;
    uint32_t f = 0u;
    for (uint32_t g = 0u; g < k->G; g++) {
        j->d[t][g][0] = 0.0;
        j->d[t][g][1] = 0.0;
        j->mx[t][g] = 0.0f;
        if (j->phase >= FLD_SPMV && !j->active[g]) continue;
        const size_t o = (size_t)g * cells;
        const float *sa = k->sa + o, *sg = k->st + o;
        const float *q = k->q != NULL ? k->q + o : NULL;
        float *e = k->e + o;
        float *kap = k->kap + 3u * o;
        float *x = k->x + o, *r = k->r + o, *z = k->z + o, *p = k->p + o;
        float *ap = k->ap + o;
        const float s = k->scal[g];
        const float inv_s = s > 0.0f ? 1.0f / s : 0.0f;
        double d0 = 0.0, d1 = 0.0;
        float mx = 0.0f;
        for (size_t c = a; c < b; c++) {
            int ijk[3];
            cell_ijk(&k->g, c, ijk);
            const float dtcs = k->dt * k->c * sa[c];
            if (j->phase == FLD_COEF) {
                for (int ax = 0; ax < 3; ax++) {
                    const int64_t up = fld_nb(k, ax, 1, ijk, c);
                    float kv = 0.0f;
                    if (up >= 0) {
                        kv = fld_kappa((int)k->lim, k->c_dt_h2[ax], sg[c],
                                       sg[up], e[c], e[up], k->g.h[ax]);
                        if (!(kv <= BM_TRANSPORT_FLD_MAX_KAPPA)) f |= TR_F_RANGE;
                    }
                    kap[(size_t)ax * cells + c] = kv;
                }
                if (!(dtcs <= BM_TRANSPORT_FLD_MAX_KAPPA)) f |= TR_F_RANGE;
                const float bb = q != NULL ? fmaf(k->dt, q[c], e[c]) : e[c];
                mx = fmaxf(mx, bb);
            } else if (j->phase == FLD_GUESS) {
                x[c] = e[c] * inv_s;
            } else if (j->phase == FLD_START) {
                const float bb = (q != NULL ? fmaf(k->dt, q[c], e[c]) : e[c]) *
                                 inv_s;
                float dg;
                const float lx = fld_lap(k, kap, x, c, ijk, &dg);
                const float dia = 1.0f + dtcs + dg;
                const float rv = bb - ((1.0f + dtcs) * x[c] + lx);
                r[c] = rv;
                z[c] = rv / dia;
                p[c] = z[c];
                d0 += (double)rv * z[c];
                d1 += (double)bb * bb / dia;
            } else if (j->phase == FLD_SPMV) {
                float dg;
                const float lp = fld_lap(k, kap, p, c, ijk, &dg);
                ap[c] = (1.0f + dtcs) * p[c] + lp;
                d0 += (double)p[c] * ap[c];
            } else if (j->phase == FLD_UPDATE) {
                const float al = (float)j->alpha[g];
                x[c] = fmaf(al, p[c], x[c]);
                r[c] = fmaf(-al, ap[c], r[c]);
                z[c] = r[c] / (1.0f + dtcs + fld_diag(k, kap, c, ijk));
                d0 += (double)r[c] * z[c];
            } else if (j->phase == FLD_DIR) {
                p[c] = fmaf((float)j->beta[g], p[c], z[c]);
            } else {
                const float sx = s * x[c];
                if (!fin(sx)) f |= TR_F_NONFINITE;
                e[c] = sx > 0.0f ? sx : 0.0f;
            }
        }
        j->d[t][g][0] = d0;
        j->d[t][g][1] = d1;
        j->mx[t][g] = mx;
    }
    j->flags[t] = f;
}

static void fld_phase(fld_job *j, uint32_t phase)
{
    j->phase = phase;
    tr_run(fld_part, j, j->parts);
}

static void fld_reduce(const fld_job *j, uint32_t g, double *d0, double *d1)
{
    *d0 = 0.0;
    *d1 = 0.0;
    for (uint32_t t = 0u; t < j->parts; t++) {
        *d0 += j->d[t][g][0];
        *d1 += j->d[t][g][1];
    }
}

// F on the +x, +y, +z faces from the final E.
static bm_status fld_flux_out(const fld_k *k, float *flux)
{
    const size_t cells = k->g.cells;
    int bad = 0;
    for (uint32_t g = 0u; g < k->G; g++) {
        const size_t o = (size_t)g * cells;
        const float *sg = k->st + o, *e = k->e + o;
        for (size_t c = 0u; c < cells; c++) {
            int ijk[3];
            cell_ijk(&k->g, c, ijk);
            for (int ax = 0; ax < 3; ax++) {
                const int64_t up = fld_nb(k, ax, 1, ijk, c);
                float fv = 0.0f;
                if (up >= 0) {
                    const float dh = fld_kappa((int)k->lim, k->c_h[ax], sg[c],
                                               sg[up], e[c], e[up],
                                               k->g.h[ax]);
                    fv = -dh * (e[up] - e[c]);
                    if (!fin(fv)) bad = 1;
                }
                flux[3u * o + (size_t)ax * cells + c] = fv;
            }
        }
    }
    return bad ? BM_ERR_NONFINITE : BM_OK;
}

static double fld_energy(const float *e, size_t n, double v)
{
    double s = 0.0;
    for (size_t i = 0u; i < n; i++) s += e[i];
    return s * v;
}

bm_status bm_cpu_transport_fld_step_f32(float *e, const float *sigma_a,
                                        const float *sigma_t, const float *q,
                                        float *flux,
                                        const bm_transport_fld_params *p,
                                        bm_transport_info *info)
{
    CHK(bm_transport_fld_params_check(p));
    info_clear(info);
    if (e == NULL || sigma_a == NULL || sigma_t == NULL) return BM_ERR_ARG;
    const size_t cells = cells_of(&p->grid);
    const size_t gc = cells * p->n_groups;
    void *const outs[2] = {e, flux};
    const size_t ol[2] = {gc * 4u, flux != NULL ? gc * 12u : 0u};
    const int same[2] = {0, -1};
    const void *const ins[4] = {e, sigma_a, sigma_t, q};
    const size_t il[4] = {gc * 4u, gc * 4u, gc * 4u, q != NULL ? gc * 4u : 0u};
    if (alias_bad(outs, ol, same, 2, ins, il, 4)) return BM_ERR_ARG;
    {
        const float lo = 0.0f, hi = BM_TRANSPORT_MAX_VALUE;
        const float hs = BM_TRANSPORT_MAX_SIGMA;
        uint32_t f = cells_flags(e, gc, 1u, 1u, &lo, &hi, p->threads);
        f |= cells_flags(sigma_a, gc, 1u, 1u, &lo, &hs, p->threads);
        const float los = TR_SIGMA_FLD_MIN;
        f |= cells_flags(sigma_t, gc, 1u, 1u, &los, &hs, p->threads);
        if (q != NULL) f |= cells_flags(q, gc, 1u, 1u, &lo, &hi, p->threads);
        if ((f & TR_F_NONFINITE) == 0u) {
            for (size_t i = 0u; i < gc; i++) {
                if (sigma_a[i] > sigma_t[i]) {
                    f |= TR_F_RANGE;
                    break;
                }
            }
        }
        CHK(flag_status(f));
    }
    const double vol = (double)p->grid.dx * p->grid.dy * p->grid.dz;
    const double e_before = fld_energy(e, gc, vol);
    fld_job *j = (fld_job *)calloc(1u, sizeof *j);
    if (j == NULL) return BM_ERR_MEMORY;
    int slot = -1;
    float *mem = (float *)scratch_borrow((3u + 5u) * gc * sizeof(float) + 64u,
                                         &slot);
    if (mem == NULL) {
        free(j);
        return BM_ERR_MEMORY;
    }
    fld_k *k = &j->k;
    tgeo_init(&k->g, &p->grid);
    k->G = p->n_groups;
    k->lim = (uint32_t)p->limiter;
    k->periodic = p->bc == BM_TRANSPORT_PERIODIC;
    k->c = p->c;
    k->dt = p->dt;
    k->e = e;
    k->sa = sigma_a;
    k->st = sigma_t;
    k->q = q;
    k->kap = mem;
    k->x = mem + 3u * gc;
    k->r = k->x + gc;
    k->z = k->r + gc;
    k->p = k->z + gc;
    k->ap = k->p + gc;
    float scal[BM_TRANSPORT_MAX_GROUPS];
    k->scal = scal;
    const double dtc = (double)p->dt * p->c;
    for (int a = 0; a < 3; a++) {
        k->c_dt_h2[a] = (float)(dtc / ((double)k->g.h[a] * k->g.h[a]));
        k->c_h[a] = (float)((double)p->c / k->g.h[a]);
    }
    j->parts = tr_threads(p->threads, cells, TR_MIN_CELLS_PER_THREAD);
    const double tol2 = (double)p->tol * p->tol;
    bm_status st = BM_OK;
    uint32_t iters = 0u, capped = 0u;
    double worst = 0.0;
    for (uint32_t step = 0u; step < p->n_steps && st == BM_OK; step++) {
        for (uint32_t g = 0u; g < k->G; g++) scal[g] = 0.0f;
        fld_phase(j, FLD_COEF);
        uint32_t f = 0u;
        for (uint32_t t = 0u; t < j->parts; t++) f |= j->flags[t];
        if (f != 0u) {
            st = flag_status(f);
            break;
        }
        for (uint32_t g = 0u; g < k->G; g++) {
            float m = 0.0f;
            for (uint32_t t = 0u; t < j->parts; t++) m = fmaxf(m, j->mx[t][g]);
            scal[g] = m;
        }
        fld_phase(j, FLD_GUESS);
        fld_phase(j, FLD_START);
        double rz[BM_TRANSPORT_MAX_GROUPS], bn[BM_TRANSPORT_MAX_GROUPS];
        int any = 0;
        for (uint32_t g = 0u; g < k->G; g++) {
            fld_reduce(j, g, &rz[g], &bn[g]);
            j->active[g] = scal[g] > 0.0f && rz[g] > tol2 * bn[g];
            any |= j->active[g];
        }
        uint32_t it = 0u;
        while (any && it < p->max_iters) {
            fld_phase(j, FLD_SPMV);
            for (uint32_t g = 0u; g < k->G; g++) {
                if (!j->active[g]) continue;
                double pap, unused;
                fld_reduce(j, g, &pap, &unused);
                j->alpha[g] = pap > 0.0 ? rz[g] / pap : 0.0;
            }
            fld_phase(j, FLD_UPDATE);
            any = 0;
            for (uint32_t g = 0u; g < k->G; g++) {
                if (!j->active[g]) continue;
                double rzn, unused;
                fld_reduce(j, g, &rzn, &unused);
                j->beta[g] = rz[g] > 0.0 ? rzn / rz[g] : 0.0;
                rz[g] = rzn;
                if (!(rzn > tol2 * bn[g]) || !(j->alpha[g] > 0.0)) {
                    j->active[g] = 0;
                } else {
                    any = 1;
                }
            }
            it++;
            if (any) fld_phase(j, FLD_DIR);
        }
        iters += it;
        if (any) capped++;
        worst = 0.0;
        for (uint32_t g = 0u; g < k->G; g++) {
            if (scal[g] > 0.0f && bn[g] > 0.0) {
                worst = fmax(worst, sqrt(fmax(rz[g], 0.0) / bn[g]));
            }
            j->active[g] = 1;
        }
        fld_phase(j, FLD_FINISH);
        uint32_t ff = 0u;
        for (uint32_t t = 0u; t < j->parts; t++) ff |= j->flags[t];
        if (ff != 0u) {
            st = flag_status(ff);
            break;
        }
    }
    if (st == BM_OK) {
        uint32_t f = 0u;
        for (size_t i = 0u; i < gc; i++) {
            if (!fin(e[i])) f |= TR_F_NONFINITE;
        }
        st = flag_status(f);
    }
    if (st == BM_OK && flux != NULL) st = fld_flux_out(k, flux);
    if (st == BM_OK && info != NULL) {
        info->cpu_items = (uint32_t)cells;
        info->iterations = iters;
        info->events = capped;
        info->residual = (float)worst;
        info->totals[0] = fld_energy(e, gc, vol);
        info->totals[1] = e_before;
        st = info_finite_status(info);
    }
    scratch_release(slot, mem);
    free(j);
    return st;
}
