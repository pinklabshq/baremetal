// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/eda.h>

#pragma clang fp contract(off)

#define HIDDEN __attribute__((visibility("hidden")))

#define EDA_PI 3.14159265358979323846264338327950288
#define EDA_TWO_PI 6.28318530717958647692528676655900577
#define EDA_ROUTE_BASE_COST 16u
#define EDA_ROUTE_MAX_EDGE_COST 1000000u
#define EDA_ROUTE_PHASES 8u

// ---------------------------------------------------------------------------
// Per-thread scratch with pthread_key_t destructor (zero thread-exit leaks)
// ---------------------------------------------------------------------------

typedef struct eda_tls_buf {
    void *ptr;
    size_t cap;
} eda_tls_buf;

static pthread_once_t g_eda_tls_once = PTHREAD_ONCE_INIT;
static pthread_key_t g_eda_tls_key;

static void eda_tls_dtor(void *p)
{
    eda_tls_buf *b = (eda_tls_buf *)p;
    if (b != NULL) {
        free(b->ptr);
        free(b);
    }
}

static void eda_tls_init(void)
{
    (void)pthread_key_create(&g_eda_tls_key, eda_tls_dtor);
}

static void *eda_tls_get(size_t bytes)
{
    if (bytes < 64u) bytes = 64u;
    pthread_once(&g_eda_tls_once, eda_tls_init);
    eda_tls_buf *b = (eda_tls_buf *)pthread_getspecific(g_eda_tls_key);
    if (b == NULL) {
        b = (eda_tls_buf *)calloc(1u, sizeof *b);
        if (b == NULL) return NULL;
        if (pthread_setspecific(g_eda_tls_key, b) != 0) {
            free(b);
            return NULL;
        }
    }
    if (b->cap < bytes) {
        void *np = realloc(b->ptr, bytes);
        if (np == NULL) return NULL;
        b->ptr = np;
        b->cap = bytes;
    }
    return b->ptr;
}

// ---------------------------------------------------------------------------
// Common helpers, overlap checks, and status merging (NONFINITE > RANGE)
// ---------------------------------------------------------------------------

static inline int is_pow2_u32(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline void atomic_record_err(_Atomic int *slot, bm_status st)
{
    if (st == BM_OK) return;
    int cur = atomic_load_explicit(slot, memory_order_relaxed);
    for (;;) {
        bm_status m = merge_err((bm_status)cur, st);
        if ((int)m == cur) break;
        if (atomic_compare_exchange_weak_explicit(
                slot, &cur, (int)m, memory_order_relaxed,
                memory_order_relaxed)) {
            break;
        }
    }
}

typedef struct eda_ptr_range {
    const void *ptr;
    size_t len;
} eda_ptr_range;

static inline int ptr_ranges_overlap(eda_ptr_range a, eda_ptr_range b)
{
    if (a.ptr == NULL || b.ptr == NULL || a.len == 0u || b.len == 0u) return 0;
    const uintptr_t ua = (uintptr_t)a.ptr;
    const uintptr_t ub = (uintptr_t)b.ptr;
    if (ua < ub) return (ub - ua) < a.len;
    return (ua - ub) < b.len;
}

static int check_ptr_overlaps(const eda_ptr_range *outs, size_t n_outs,
                              const eda_ptr_range *ins, size_t n_ins)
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

static uint32_t resolve_threads(const bm_eda_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    const size_t cap = work > (1ull << 30) ? (size_t)(1ull << 30) : (size_t)work;
    uint32_t nt = bm_linalg_parts_for(cap);
    if (nt == 0u) nt = 1u;
    if (nt > BM_EDA_MAX_THREADS) nt = BM_EDA_MAX_THREADS;
    return nt;
}

static void vec_stats_f32(const float *a, size_t n, double *rms_out,
                          double *peak_out)
{
    double pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double v = fabs((double)a[i]);
        if (v > pk) pk = v;
    }
    double rms = 0.0;
    if (pk > 0.0 && n > 0u) {
        double ssq = 0.0;
        for (size_t i = 0u; i < n; i++) {
            const double q = (double)a[i] / pk;
            ssq += q * q;
        }
        rms = pk * sqrt(ssq / (double)n);
    }
    *rms_out = rms;
    *peak_out = pk;
}

static void pair_stats_f32(const float *a, const float *b, size_t n,
                           double *rms_out, double *peak_out)
{
    double pk = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double va = fabs((double)a[i]);
        const double vb = fabs((double)b[i]);
        if (va > pk) pk = va;
        if (vb > pk) pk = vb;
    }
    double rms = 0.0;
    if (pk > 0.0 && n > 0u) {
        double ssq = 0.0;
        for (size_t i = 0u; i < n; i++) {
            const double qa = (double)a[i] / pk;
            const double qb = (double)b[i] / pk;
            ssq += qa * qa + qb * qb;
        }
        rms = pk * sqrt(ssq / (2.0 * (double)n));
    }
    *rms_out = rms;
    *peak_out = pk;
}

static inline float atomic_add_f32(_Atomic uint32_t *dst, float val)
{
    if (val == 0.0f) return 0.0f;
    uint32_t old_bits = atomic_load_explicit(dst, memory_order_relaxed);
    for (;;) {
        float cur;
        memcpy(&cur, &old_bits, sizeof cur);
        float nxt = cur + val;
        uint32_t new_bits;
        memcpy(&new_bits, &nxt, sizeof new_bits);
        if (atomic_compare_exchange_weak_explicit(
                dst, &old_bits, new_bits, memory_order_relaxed,
                memory_order_relaxed)) {
            return nxt;
        }
    }
}

// Fast normal-mode ARM64 NEON expf for non-positive arguments x in [-88, 0]
// (accurate to < 1.5 ULP; returns 0.0f for x <= -88.0f).
static inline float32x4_t neon_exp_neg_f32(float32x4_t x)
{
    const float32x4_t lo = vdupq_n_f32(-88.0f);
    const uint32x4_t alive = vcgtq_f32(x, lo);
    const float32x4_t xc = vmaxq_f32(x, lo);
    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.428606765330187e-6f);
    const float32x4_t kf = vrndnq_f32(vmulq_f32(xc, inv_ln2));
    const int32x4_t ki = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(xc, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);
    float32x4_t p = vdupq_n_f32(1.38888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.33333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.66666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.00000000e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    const int32x4_t ebits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    const float32x4_t sc = vreinterpretq_f32_s32(ebits);
    const float32x4_t y = vmulq_f32(p, sc);
    return vbslq_f32(alive, y, vdupq_n_f32(0.0f));
}

// ---------------------------------------------------------------------------
// Public Descriptor Validators
// ---------------------------------------------------------------------------

bm_status bm_eda_params_check(const bm_eda_params *params)
{
    if (params == NULL) return BM_OK;
    if (params->flags != 0u) return BM_ERR_ARG;
    if (params->threads > BM_EDA_MAX_THREADS) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_eda_hpwl_desc_check(const bm_eda_hpwl_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->gamma)) return BM_ERR_NONFINITE;
    if (desc->n_cells == 0u || desc->n_cells > BM_EDA_MAX_CELLS ||
        desc->n_nets == 0u || desc->n_nets > BM_EDA_MAX_NETS ||
        desc->n_pins == 0u || desc->n_pins > BM_EDA_MAX_PINS) {
        return BM_ERR_RANGE;
    }
    if (desc->model != BM_EDA_WL_WA && desc->model != BM_EDA_WL_LSE) {
        return BM_ERR_ARG;
    }
    if (desc->gamma <= 0.0f) return BM_ERR_RANGE;
    return BM_OK;
}

bm_status bm_eda_density_desc_check(const bm_eda_density_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~BM_EDA_DENSITY_SIGNED_FIXED) != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->die_w) || !isfinite(desc->die_h) ||
        !isfinite(desc->target_density)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->n_cells > BM_EDA_MAX_CELLS) return BM_ERR_RANGE;
    if (!is_pow2_u32(desc->mx) || !is_pow2_u32(desc->my) ||
        desc->mx < BM_EDA_MIN_GRID || desc->mx > BM_EDA_MAX_GRID ||
        desc->my < BM_EDA_MIN_GRID || desc->my > BM_EDA_MAX_GRID ||
        (uint64_t)desc->mx * desc->my > BM_EDA_MAX_GRID_BINS) {
        return BM_ERR_RANGE;
    }
    if (desc->die_w <= 0.0f || desc->die_h <= 0.0f ||
        desc->target_density <= 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_eda_place_desc_check(const bm_eda_place_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if ((desc->flags & ~BM_EDA_DENSITY_SIGNED_FIXED) != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->die_w) || !isfinite(desc->die_h) ||
        !isfinite(desc->gamma) || !isfinite(desc->target_density) ||
        !isfinite(desc->init_lambda) || !isfinite(desc->lambda_mult) ||
        !isfinite(desc->init_step) || !isfinite(desc->min_step) ||
        !isfinite(desc->max_step)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->model != BM_EDA_WL_WA && desc->model != BM_EDA_WL_LSE) {
        return BM_ERR_ARG;
    }
    if (desc->n_cells == 0u || desc->n_cells > BM_EDA_MAX_CELLS ||
        desc->n_nets == 0u || desc->n_nets > BM_EDA_MAX_NETS ||
        desc->n_pins == 0u || desc->n_pins > BM_EDA_MAX_PINS ||
        desc->n_iters == 0u || desc->n_iters > BM_EDA_MAX_PLACE_ITERS) {
        return BM_ERR_RANGE;
    }
    if (!is_pow2_u32(desc->mx) || !is_pow2_u32(desc->my) ||
        desc->mx < BM_EDA_MIN_GRID || desc->mx > BM_EDA_MAX_GRID ||
        desc->my < BM_EDA_MIN_GRID || desc->my > BM_EDA_MAX_GRID ||
        (uint64_t)desc->mx * desc->my > BM_EDA_MAX_GRID_BINS) {
        return BM_ERR_RANGE;
    }
    if (desc->die_w <= 0.0f || desc->die_h <= 0.0f || desc->gamma <= 0.0f ||
        desc->target_density <= 0.0f || desc->init_lambda < 0.0f ||
        desc->lambda_mult < 1.0f || desc->init_step <= 0.0f ||
        desc->min_step <= 0.0f || desc->max_step < desc->min_step) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_eda_legalize_desc_check(const bm_eda_legalize_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u) return BM_ERR_ARG;
    if (!isfinite(desc->x_min) || !isfinite(desc->x_max) ||
        !isfinite(desc->site_width)) {
        return BM_ERR_NONFINITE;
    }
    if (desc->n_rows == 0u || desc->n_rows > BM_EDA_MAX_ROWS ||
        desc->n_cells == 0u || desc->n_cells > BM_EDA_MAX_LEGALIZE_CELLS) {
        return BM_ERR_RANGE;
    }
    if (desc->x_max <= desc->x_min || desc->site_width < 0.0f) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_eda_sta_desc_check(const bm_eda_sta_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u) return BM_ERR_ARG;
    if (desc->n_pins == 0u || desc->n_pins > BM_EDA_MAX_STA_PINS ||
        desc->n_edges > BM_EDA_MAX_STA_EDGES || desc->n_levels == 0u ||
        desc->n_levels > desc->n_pins || desc->n_corners == 0u ||
        desc->n_corners > BM_EDA_MAX_STA_CORNERS) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_eda_route_desc_check(const bm_eda_route_desc *desc)
{
    if (desc == NULL) return BM_ERR_ARG;
    if (desc->flags != 0u) return BM_ERR_ARG;
    if (desc->gx < 2u || desc->gx > BM_EDA_MAX_ROUTE_GRID || desc->gy < 2u ||
        desc->gy > BM_EDA_MAX_ROUTE_GRID ||
        (uint64_t)desc->gx * desc->gy > BM_EDA_MAX_ROUTE_CELLS ||
        desc->n_layers == 0u || desc->n_layers > BM_EDA_MAX_ROUTE_LAYERS ||
        desc->n_nets == 0u || desc->n_nets > BM_EDA_MAX_ROUTE_NETS ||
        desc->n_iters == 0u || desc->n_iters > BM_EDA_MAX_ROUTE_ITERS ||
        desc->detour_radius > BM_EDA_MAX_ROUTE_DETOUR ||
        desc->max_z_samples > BM_EDA_MAX_ROUTE_Z_SAMPLES ||
        desc->via_cost >= EDA_ROUTE_BASE_COST) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// STA Graph Helpers: Reverse CSR & Kahn Topological Levelization
// ---------------------------------------------------------------------------

bm_status bm_eda_sta_build_rev_csr(uint32_t n_pins, uint32_t n_edges,
                                   const uint32_t *in_ptr,
                                   const uint32_t *in_src, uint32_t *out_ptr,
                                   uint32_t *out_dst, uint32_t *out_eid)
{
    if (in_ptr == NULL || out_ptr == NULL ||
        (n_edges > 0u && (in_src == NULL || out_dst == NULL || out_eid == NULL))) {
        return BM_ERR_ARG;
    }
    if (n_pins == 0u || n_pins > BM_EDA_MAX_STA_PINS ||
        n_edges > BM_EDA_MAX_STA_EDGES) {
        return BM_ERR_RANGE;
    }
    const eda_ptr_range outs[3] = {
        {out_ptr, ((size_t)n_pins + 1u) * sizeof(uint32_t)},
        {out_dst, (size_t)n_edges * sizeof(uint32_t)},
        {out_eid, (size_t)n_edges * sizeof(uint32_t)}};
    const eda_ptr_range ins[2] = {
        {in_ptr, ((size_t)n_pins + 1u) * sizeof(uint32_t)},
        {in_src, (size_t)n_edges * sizeof(uint32_t)}};
    if (check_ptr_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;
    if (in_ptr[0] != 0u || in_ptr[n_pins] != n_edges) return BM_ERR_RANGE;
    for (uint32_t v = 0u; v < n_pins; v++) {
        if (in_ptr[v] > in_ptr[v + 1u]) return BM_ERR_RANGE;
    }
    memset(out_ptr, 0, ((size_t)n_pins + 1u) * sizeof(uint32_t));
    for (uint32_t e = 0u; e < n_edges; e++) {
        const uint32_t u = in_src[e];
        if (u >= n_pins) return BM_ERR_RANGE;
        out_ptr[u + 1u]++;
    }
    for (uint32_t u = 0u; u < n_pins; u++) {
        out_ptr[u + 1u] += out_ptr[u];
    }
    uint32_t *cur = (uint32_t *)malloc((size_t)n_pins * sizeof(uint32_t));
    if (cur == NULL) return BM_ERR_MEMORY;
    memcpy(cur, out_ptr, (size_t)n_pins * sizeof(uint32_t));
    for (uint32_t v = 0u; v < n_pins; v++) {
        for (uint32_t e = in_ptr[v]; e < in_ptr[v + 1u]; e++) {
            const uint32_t u = in_src[e];
            const uint32_t pos = cur[u]++;
            out_dst[pos] = v;
            out_eid[pos] = e;
        }
    }
    free(cur);
    return BM_OK;
}

bm_status bm_eda_sta_toposort_levels(uint32_t n_pins, uint32_t n_edges,
                                     const uint32_t *in_ptr,
                                     const uint32_t *in_src,
                                     uint32_t *n_levels_out,
                                     uint32_t *level_ptr_out,
                                     uint32_t *level_pins_out)
{
    if (in_ptr == NULL || n_levels_out == NULL || level_ptr_out == NULL ||
        level_pins_out == NULL || (n_edges > 0u && in_src == NULL)) {
        return BM_ERR_ARG;
    }
    if (n_pins == 0u || n_pins > BM_EDA_MAX_STA_PINS ||
        n_edges > BM_EDA_MAX_STA_EDGES) {
        return BM_ERR_RANGE;
    }
    const eda_ptr_range outs[3] = {
        {n_levels_out, sizeof(uint32_t)},
        {level_ptr_out, ((size_t)n_pins + 1u) * sizeof(uint32_t)},
        {level_pins_out, (size_t)n_pins * sizeof(uint32_t)}};
    const eda_ptr_range ins[2] = {
        {in_ptr, ((size_t)n_pins + 1u) * sizeof(uint32_t)},
        {in_src, (size_t)n_edges * sizeof(uint32_t)}};
    if (check_ptr_overlaps(outs, 3u, ins, 2u)) return BM_ERR_ARG;
    uint32_t *out_ptr =
        (uint32_t *)malloc(((size_t)n_pins + 1u) * sizeof(uint32_t));
    uint32_t *out_dst =
        (uint32_t *)malloc(((size_t)n_edges + 1u) * sizeof(uint32_t));
    uint32_t *out_eid =
        (uint32_t *)malloc(((size_t)n_edges + 1u) * sizeof(uint32_t));
    uint32_t *indeg = (uint32_t *)malloc((size_t)n_pins * sizeof(uint32_t));
    if (out_ptr == NULL || out_dst == NULL || out_eid == NULL ||
        indeg == NULL) {
        free(out_ptr);
        free(out_dst);
        free(out_eid);
        free(indeg);
        return BM_ERR_MEMORY;
    }
    bm_status st = bm_eda_sta_build_rev_csr(n_pins, n_edges, in_ptr, in_src,
                                            out_ptr, out_dst, out_eid);
    if (st != BM_OK) {
        free(out_ptr);
        free(out_dst);
        free(out_eid);
        free(indeg);
        return st;
    }
    uint32_t head = 0u, tail = 0u, lvl = 0u;
    level_ptr_out[0] = 0u;
    for (uint32_t v = 0u; v < n_pins; v++) {
        indeg[v] = in_ptr[v + 1u] - in_ptr[v];
        if (indeg[v] == 0u) level_pins_out[tail++] = v;
    }
    while (head < tail) {
        const uint32_t next_head = tail;
        lvl++;
        level_ptr_out[lvl] = next_head;
        for (uint32_t k = head; k < next_head; k++) {
            const uint32_t u = level_pins_out[k];
            for (uint32_t j = out_ptr[u]; j < out_ptr[u + 1u]; j++) {
                const uint32_t v = out_dst[j];
                if (--indeg[v] == 0u) level_pins_out[tail++] = v;
            }
        }
        head = next_head;
    }
    free(out_ptr);
    free(out_dst);
    free(out_eid);
    free(indeg);
    if (tail != n_pins) return BM_ERR_RANGE;
    *n_levels_out = lvl;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: Exact HPWL & Smooth WA/LSE Wirelength Gradient
// ---------------------------------------------------------------------------

typedef struct eda_val_hpwl_job {
    const bm_eda_hpwl_desc *desc;
    const uint32_t *net_ptr;
    const uint32_t *pin_cell;
    const float *pin_ox;
    const float *pin_oy;
    const float *net_weight;
    const float *cell_x;
    const float *cell_y;
    _Atomic int err;
} eda_val_hpwl_job;

static void eda_val_hpwl_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_val_hpwl_job *j = (eda_val_hpwl_job *)ctx;
    const bm_eda_hpwl_desc *d = j->desc;
    bm_status st = BM_OK;
    const uint32_t c0 = (uint32_t)(((uint64_t)d->n_cells * idx) / chunks);
    const uint32_t c1 = (uint32_t)(((uint64_t)d->n_cells * (idx + 1u)) / chunks);
    for (uint32_t i = c0; i < c1; i++) {
        if (!isfinite(j->cell_x[i]) || !isfinite(j->cell_y[i])) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
    }
    const uint32_t p0 = (uint32_t)(((uint64_t)d->n_pins * idx) / chunks);
    const uint32_t p1 = (uint32_t)(((uint64_t)d->n_pins * (idx + 1u)) / chunks);
    if (j->pin_ox != NULL) {
        for (uint32_t p = p0; p < p1; p++) {
            if (!isfinite(j->pin_ox[p])) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
        }
    }
    if (j->pin_oy != NULL) {
        for (uint32_t p = p0; p < p1; p++) {
            if (!isfinite(j->pin_oy[p])) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
        }
    }
    const uint32_t e0 = (uint32_t)(((uint64_t)d->n_nets * idx) / chunks);
    const uint32_t e1 = (uint32_t)(((uint64_t)d->n_nets * (idx + 1u)) / chunks);
    if (j->net_weight != NULL) {
        for (uint32_t e = e0; e < e1; e++) {
            const float w = j->net_weight[e];
            if (!isfinite(w)) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
            if (w < 0.0f) st = merge_err(st, BM_ERR_RANGE);
        }
    }
    if (idx == 0u &&
        (j->net_ptr[0] != 0u || j->net_ptr[d->n_nets] != d->n_pins)) {
        st = merge_err(st, BM_ERR_RANGE);
    }
    for (uint32_t e = e0; e < e1; e++) {
        if (j->net_ptr[e] > j->net_ptr[e + 1u]) st = merge_err(st, BM_ERR_RANGE);
    }
    for (uint32_t p = p0; p < p1; p++) {
        if (j->pin_cell[p] >= d->n_cells) st = merge_err(st, BM_ERR_RANGE);
    }
    if (st != BM_OK) atomic_record_err(&j->err, st);
}

HIDDEN bm_status bm_eda_validate_hpwl(const bm_eda_hpwl_desc *desc,
                                      const uint32_t *net_ptr,
                                      const uint32_t *pin_cell,
                                      const float *pin_ox, const float *pin_oy,
                                      const float *net_weight,
                                      const float *cell_x, const float *cell_y)
{
    eda_val_hpwl_job job = {desc,     net_ptr,    pin_cell, pin_ox, pin_oy,
                            net_weight, cell_x,   cell_y,   0};
    atomic_init(&job.err, BM_OK);
    uint32_t nt = 1u;
    if (desc->n_pins >= 16384u || desc->n_cells >= 16384u) {
        nt = resolve_threads(NULL, (uint64_t)desc->n_pins * 16ull);
    }
    if (nt <= 1u) {
        eda_val_hpwl_worker(&job, 0u, 1u);
    } else {
        bm_pool_run(eda_val_hpwl_worker, &job, nt, nt);
    }
    return (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
}

typedef struct eda_hpwl_job {
    const bm_eda_hpwl_desc *desc;
    const uint32_t *net_ptr;
    const uint32_t *pin_cell;
    const float *pin_ox;
    const float *pin_oy;
    const float *net_weight;
    const float *cell_x;
    const float *cell_y;
    uint32_t net_lo;
    uint32_t net_hi;
    uint32_t pin_lo;
    uint32_t pin_hi;
    int validate_range;
    float *grad_x;
    float *grad_y;
    float *net_hpwl;
    float *net_smooth;
    double part_hpwl[BM_POOL_MAX_CHUNKS];
    double part_smooth[BM_POOL_MAX_CHUNKS];
    int use_atomic;
    float *chunk_gx[BM_POOL_MAX_CHUNKS];
    float *chunk_gy[BM_POOL_MAX_CHUNKS];
    _Atomic int err;
} eda_hpwl_job;

static void eda_hpwl_eval_net(const eda_hpwl_job *j, uint32_t e, float *gx_dst,
                              float *gy_dst, int use_atomic, double *hpwl_acc,
                              double *smooth_acc)
{
    const uint32_t p0 = j->net_ptr[e];
    const uint32_t p1 = j->net_ptr[e + 1u];
    const uint32_t deg = p1 - p0;
    const float we = j->net_weight != NULL ? j->net_weight[e] : 1.0f;
    if (deg <= 1u || we == 0.0f) {
        if (j->net_hpwl != NULL) j->net_hpwl[e] = 0.0f;
        if (j->net_smooth != NULL) j->net_smooth[e] = 0.0f;
        return;
    }
    const float *cx = j->cell_x;
    const float *cy = j->cell_y;
    const float *ox = j->pin_ox;
    const float *oy = j->pin_oy;
    const uint32_t *pc = j->pin_cell;
    const float gamma = j->desc->gamma;
    const int is_wa = (j->desc->model == BM_EDA_WL_WA);

    // Fast exact 2-pin net path (1 NEON exp call total instead of 8 scalar expf).
    if (deg == 2u) {
        const uint32_t c0 = pc[p0], c1 = pc[p0 + 1u];
        const float x0 = ox ? cx[c0] + ox[p0] : cx[c0];
        const float x1 = ox ? cx[c1] + ox[p0 + 1u] : cx[c1];
        const float y0 = oy ? cy[c0] + oy[p0] : cy[c0];
        const float y1 = oy ? cy[c1] + oy[p0 + 1u] : cy[c1];
        const float hx = fabsf(x1 - x0);
        const float hy = fabsf(y1 - y0);
        if (!isfinite(hx) || !isfinite(hy)) {
            atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
            return;
        }
        const float args[4] = {-hx / gamma, -hy / gamma, 0.0f, 0.0f};
        float ev[4];
        vst1q_f32(ev, neon_exp_neg_f32(vld1q_f32(args)));
        const double ex = (double)ev[0], ey = (double)ev[1];
        const double dgam = (double)gamma;
        const double sx = 1.0 + ex, sy = 1.0 + ey;
        double wx, wy, gx_mag, gy_mag;
        if (is_wa) {
            const double rx = (1.0 - ex) / sx;
            const double ry = (1.0 - ey) / sy;
            wx = (double)hx * rx;
            wy = (double)hy * ry;
            gx_mag = hx == 0.0f
                         ? 0.0
                         : (rx + (2.0 * (double)hx * ex) / (dgam * sx * sx));
            gy_mag = hy == 0.0f
                         ? 0.0
                         : (ry + (2.0 * (double)hy * ey) / (dgam * sy * sy));
        } else {
            wx = (double)hx + 2.0 * dgam * log(sx);
            wy = (double)hy + 2.0 * dgam * log(sy);
            gx_mag = hx == 0.0f ? 0.0 : (1.0 - ex) / sx;
            gy_mag = hy == 0.0f ? 0.0 : (1.0 - ey) / sy;
        }
        const double w_hpwl = (double)we * ((double)hx + (double)hy);
        const double w_sm = (double)we * (wx + wy);
        if (!isfinite(w_hpwl) || !isfinite(w_sm)) {
            atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
            return;
        }
        *hpwl_acc += w_hpwl;
        *smooth_acc += w_sm;
        if (j->net_hpwl != NULL) j->net_hpwl[e] = (float)w_hpwl;
        if (j->net_smooth != NULL) j->net_smooth[e] = (float)w_sm;
        if (c0 != c1) {
            const float fgx =
                (float)((double)we * (x1 >= x0 ? gx_mag : -gx_mag));
            const float fgy =
                (float)((double)we * (y1 >= y0 ? gy_mag : -gy_mag));
            if (!isfinite(fgx) || !isfinite(fgy)) {
                atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
                return;
            }
            if (use_atomic) {
                const float gx1 =
                    atomic_add_f32((_Atomic uint32_t *)(gx_dst + c1), fgx);
                const float gx0 =
                    atomic_add_f32((_Atomic uint32_t *)(gx_dst + c0), -fgx);
                const float gy1 =
                    atomic_add_f32((_Atomic uint32_t *)(gy_dst + c1), fgy);
                const float gy0 =
                    atomic_add_f32((_Atomic uint32_t *)(gy_dst + c0), -fgy);
                if (!isfinite(gx1) || !isfinite(gx0) || !isfinite(gy1) ||
                    !isfinite(gy0)) {
                    atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
                }
            } else {
                gx_dst[c1] += fgx;
                gx_dst[c0] -= fgx;
                gy_dst[c1] += fgy;
                gy_dst[c0] -= fgy;
                if (!isfinite(gx_dst[c1]) || !isfinite(gx_dst[c0]) ||
                    !isfinite(gy_dst[c1]) || !isfinite(gy_dst[c0])) {
                    atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
                }
            }
        }
        return;
    }

    // Fast small-net path (3 <= deg <= 64): single gather + 1 NEON exp per pin.
    if (deg <= 64u) {
        uint32_t cid_a[64];
        float px_a[64], py_a[64];
        float ev_a[64 * 4];
        float xmin = FLT_MAX, xmax = -FLT_MAX;
        float ymin = FLT_MAX, ymax = -FLT_MAX;
        for (uint32_t k = 0u; k < deg; k++) {
            const uint32_t p = p0 + k;
            const uint32_t c = pc[p];
            cid_a[k] = c;
            const float xp = ox ? cx[c] + ox[p] : cx[c];
            const float yp = oy ? cy[c] + oy[p] : cy[c];
            px_a[k] = xp;
            py_a[k] = yp;
            if (xp < xmin) xmin = xp;
            if (xp > xmax) xmax = xp;
            if (yp < ymin) ymin = yp;
            if (yp > ymax) ymax = yp;
        }
        const float hx = xmax - xmin;
        const float hy = ymax - ymin;
        if (!isfinite(hx) || !isfinite(hy)) {
            atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
            return;
        }
        const int has_inv = (gamma > 1.0e-20f && gamma < 1.0e20f);
        const float32x4_t vscale =
            vdupq_n_f32(has_inv ? (1.0f / gamma) : gamma);
        double sxp = 0.0, sxm = 0.0, nxp = 0.0, nxm = 0.0;
        double syp = 0.0, sym = 0.0, nyp = 0.0, nym = 0.0;
        for (uint32_t m = 0u; m < deg; m++) {
            const float xp = px_a[m], yp = py_a[m];
            const float args[4] = {xp - xmax, xmin - xp, yp - ymax, ymin - yp};
            float32x4_t va = vld1q_f32(args);
            va = has_inv ? vmulq_f32(va, vscale) : vdivq_f32(va, vscale);
            const float32x4_t ve = neon_exp_neg_f32(va);
            vst1q_f32(ev_a + 4u * m, ve);
            const double ep_x = (double)ev_a[4u * m + 0u];
            const double em_x = (double)ev_a[4u * m + 1u];
            const double ep_y = (double)ev_a[4u * m + 2u];
            const double em_y = (double)ev_a[4u * m + 3u];
            sxp += ep_x;
            sxm += em_x;
            syp += ep_y;
            sym += em_y;
            if (is_wa) {
                if (ep_x != 0.0) nxp += ((double)xp - (double)xmax) * ep_x;
                if (em_x != 0.0) nxm += ((double)xp - (double)xmin) * em_x;
                if (ep_y != 0.0) nyp += ((double)yp - (double)ymax) * ep_y;
                if (em_y != 0.0) nym += ((double)yp - (double)ymin) * em_y;
            }
        }
        const double w_hpwl = (double)we * ((double)hx + (double)hy);
        double w_sm = 0.0;
        double muxp = 0.0, muxm = 0.0, muyp = 0.0, muym = 0.0;
        if (is_wa) {
            muxp = nxp / sxp;
            muxm = nxm / sxm;
            muyp = nyp / syp;
            muym = nym / sym;
            w_sm = (double)we * (((double)hx + muxp - muxm) +
                                 ((double)hy + muyp - muym));
        } else {
            w_sm = (double)we *
                   (((double)hx + (double)gamma * (log(sxp) + log(sxm))) +
                    ((double)hy + (double)gamma * (log(syp) + log(sym))));
        }
        if (!isfinite(w_hpwl) || !isfinite(w_sm)) {
            atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
            return;
        }
        *hpwl_acc += w_hpwl;
        *smooth_acc += w_sm;
        if (j->net_hpwl != NULL) j->net_hpwl[e] = (float)w_hpwl;
        if (j->net_smooth != NULL) j->net_smooth[e] = (float)w_sm;

        const double dgam = (double)gamma;
        const double inv_sxp = 1.0 / sxp, inv_sxm = 1.0 / sxm;
        const double inv_syp = 1.0 / syp, inv_sym = 1.0 / sym;
        for (uint32_t m = 0u; m < deg; m++) {
            const uint32_t c = cid_a[m];
            double gx = 0.0, gy = 0.0;
            const double ep_x = (double)ev_a[4u * m + 0u];
            const double em_x = (double)ev_a[4u * m + 1u];
            const double ep_y = (double)ev_a[4u * m + 2u];
            const double em_y = (double)ev_a[4u * m + 3u];
            if (is_wa) {
                if (ep_x != 0.0) {
                    gx += (ep_x * inv_sxp) *
                          (1.0 + (((double)px_a[m] - (double)xmax) - muxp) / dgam);
                }
                if (em_x != 0.0) {
                    gx -= (em_x * inv_sxm) *
                          (1.0 - (((double)px_a[m] - (double)xmin) - muxm) / dgam);
                }
                if (ep_y != 0.0) {
                    gy += (ep_y * inv_syp) *
                          (1.0 + (((double)py_a[m] - (double)ymax) - muyp) / dgam);
                }
                if (em_y != 0.0) {
                    gy -= (em_y * inv_sym) *
                          (1.0 - (((double)py_a[m] - (double)ymin) - muym) / dgam);
                }
            } else {
                gx = ep_x * inv_sxp - em_x * inv_sxm;
                gy = ep_y * inv_syp - em_y * inv_sym;
            }
            const float fgx = (float)((double)we * gx);
            const float fgy = (float)((double)we * gy);
            if (!isfinite(fgx) || !isfinite(fgy)) {
                atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
                continue;
            }
            if (use_atomic) {
                const float nx =
                    atomic_add_f32((_Atomic uint32_t *)(gx_dst + c), fgx);
                const float ny =
                    atomic_add_f32((_Atomic uint32_t *)(gy_dst + c), fgy);
                if (!isfinite(nx) || !isfinite(ny)) {
                    atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
                }
            } else {
                gx_dst[c] += fgx;
                gy_dst[c] += fgy;
                if (!isfinite(gx_dst[c]) || !isfinite(gy_dst[c])) {
                    atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
                }
            }
        }
        return;
    }

    // Large / giant clock net path (deg > 64): streaming 2-pass double reduction
    float xmin = FLT_MAX, xmax = -FLT_MAX;
    float ymin = FLT_MAX, ymax = -FLT_MAX;
    for (uint32_t p = p0; p < p1; p++) {
        const uint32_t c = pc[p];
        const float xp = ox ? cx[c] + ox[p] : cx[c];
        const float yp = oy ? cy[c] + oy[p] : cy[c];
        if (xp < xmin) xmin = xp;
        if (xp > xmax) xmax = xp;
        if (yp < ymin) ymin = yp;
        if (yp > ymax) ymax = yp;
    }
    const float hx = xmax - xmin;
    const float hy = ymax - ymin;
    if (!isfinite(hx) || !isfinite(hy)) {
        atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
        return;
    }
    double sxp = 0.0, sxm = 0.0, nxp = 0.0, nxm = 0.0;
    double syp = 0.0, sym = 0.0, nyp = 0.0, nym = 0.0;
    for (uint32_t p = p0; p < p1; p++) {
        const uint32_t c = pc[p];
        const float xp = ox ? cx[c] + ox[p] : cx[c];
        const float yp = oy ? cy[c] + oy[p] : cy[c];
        const float axp = (xp - xmax) / gamma;
        const float axm = (xmin - xp) / gamma;
        const float ayp = (yp - ymax) / gamma;
        const float aym = (ymin - yp) / gamma;
        const double ep_x = axp > -88.0f ? (double)expf(axp) : 0.0;
        const double em_x = axm > -88.0f ? (double)expf(axm) : 0.0;
        const double ep_y = ayp > -88.0f ? (double)expf(ayp) : 0.0;
        const double em_y = aym > -88.0f ? (double)expf(aym) : 0.0;
        sxp += ep_x;
        sxm += em_x;
        syp += ep_y;
        sym += em_y;
        if (is_wa) {
            if (ep_x != 0.0) nxp += ((double)xp - (double)xmax) * ep_x;
            if (em_x != 0.0) nxm += ((double)xp - (double)xmin) * em_x;
            if (ep_y != 0.0) nyp += ((double)yp - (double)ymax) * ep_y;
            if (em_y != 0.0) nym += ((double)yp - (double)ymin) * em_y;
        }
    }
    const double w_hpwl = (double)we * ((double)hx + (double)hy);
    double w_sm = 0.0;
    double muxp = 0.0, muxm = 0.0, muyp = 0.0, muym = 0.0;
    if (is_wa) {
        muxp = nxp / sxp;
        muxm = nxm / sxm;
        muyp = nyp / syp;
        muym = nym / sym;
        w_sm = (double)we *
               (((double)hx + muxp - muxm) + ((double)hy + muyp - muym));
    } else {
        w_sm = (double)we *
               (((double)hx + (double)gamma * (log(sxp) + log(sxm))) +
                ((double)hy + (double)gamma * (log(syp) + log(sym))));
    }
    if (!isfinite(w_hpwl) || !isfinite(w_sm)) {
        atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
        return;
    }
    *hpwl_acc += w_hpwl;
    *smooth_acc += w_sm;
    if (j->net_hpwl != NULL) j->net_hpwl[e] = (float)w_hpwl;
    if (j->net_smooth != NULL) j->net_smooth[e] = (float)w_sm;

    const double dgam = (double)gamma;
    for (uint32_t p = p0; p < p1; p++) {
        const uint32_t c = pc[p];
        const float xp = ox ? cx[c] + ox[p] : cx[c];
        const float yp = oy ? cy[c] + oy[p] : cy[c];
        const float axp = (xp - xmax) / gamma;
        const float axm = (xmin - xp) / gamma;
        const float ayp = (yp - ymax) / gamma;
        const float aym = (ymin - yp) / gamma;
        const double ep_x = axp > -88.0f ? (double)expf(axp) : 0.0;
        const double em_x = axm > -88.0f ? (double)expf(axm) : 0.0;
        const double ep_y = ayp > -88.0f ? (double)expf(ayp) : 0.0;
        const double em_y = aym > -88.0f ? (double)expf(aym) : 0.0;
        double gx = 0.0, gy = 0.0;
        if (is_wa) {
            if (ep_x != 0.0) {
                gx += (ep_x / sxp) *
                      (1.0 + (((double)xp - (double)xmax) - muxp) / dgam);
            }
            if (em_x != 0.0) {
                gx -= (em_x / sxm) *
                      (1.0 - (((double)xp - (double)xmin) - muxm) / dgam);
            }
            if (ep_y != 0.0) {
                gy += (ep_y / syp) *
                      (1.0 + (((double)yp - (double)ymax) - muyp) / dgam);
            }
            if (em_y != 0.0) {
                gy -= (em_y / sym) *
                      (1.0 - (((double)yp - (double)ymin) - muym) / dgam);
            }
        } else {
            gx = ep_x / sxp - em_x / sxm;
            gy = ep_y / syp - em_y / sym;
        }
        const float fgx = (float)((double)we * gx);
        const float fgy = (float)((double)we * gy);
        if (!isfinite(fgx) || !isfinite(fgy)) {
            atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
            continue;
        }
        if (use_atomic) {
            const float nx =
                atomic_add_f32((_Atomic uint32_t *)(gx_dst + c), fgx);
            const float ny =
                atomic_add_f32((_Atomic uint32_t *)(gy_dst + c), fgy);
            if (!isfinite(nx) || !isfinite(ny)) {
                atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
            }
        } else {
            gx_dst[c] += fgx;
            gy_dst[c] += fgy;
            if (!isfinite(gx_dst[c]) || !isfinite(gy_dst[c])) {
                atomic_record_err((_Atomic int *)&j->err, BM_ERR_NONFINITE);
            }
        }
    }
}

typedef struct eda_zero_pair_job {
    float *a;
    float *b;
    uint32_t n;
} eda_zero_pair_job;

static void eda_zero_pair_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    const eda_zero_pair_job *z = (const eda_zero_pair_job *)ctx;
    const uint32_t lo = (uint32_t)(((uint64_t)z->n * idx) / chunks);
    const uint32_t hi = (uint32_t)(((uint64_t)z->n * (idx + 1u)) / chunks);
    memset(z->a + lo, 0, (size_t)(hi - lo) * sizeof(float));
    memset(z->b + lo, 0, (size_t)(hi - lo) * sizeof(float));
}

static void eda_hpwl_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_hpwl_job *j = (eda_hpwl_job *)ctx;
    const uint32_t span = j->net_hi - j->net_lo;
    const uint32_t lo = j->net_lo + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t hi =
        j->net_lo + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    if (j->validate_range) {
        bm_status lst = BM_OK;
        int mono_ok = 1;
        for (uint32_t e = lo; e < hi; e++) {
            if (j->net_ptr[e] > j->net_ptr[e + 1u] ||
                j->net_ptr[e + 1u] > j->desc->n_pins) {
                mono_ok = 0;
                lst = merge_err(lst, BM_ERR_RANGE);
            }
        }
        const uint32_t p_lo_safe =
            j->pin_lo <= j->desc->n_pins ? j->pin_lo : 0u;
        const uint32_t p_hi_safe =
            (j->pin_hi >= p_lo_safe && j->pin_hi <= j->desc->n_pins)
                ? j->pin_hi
                : j->desc->n_pins;
        const uint32_t pspan = p_hi_safe - p_lo_safe;
        const uint32_t plo =
            mono_ok ? j->net_ptr[lo]
                    : (p_lo_safe +
                       (uint32_t)(((uint64_t)pspan * idx) / chunks));
        const uint32_t phi =
            mono_ok ? j->net_ptr[hi]
                    : (p_lo_safe +
                       (uint32_t)(((uint64_t)pspan * (idx + 1u)) / chunks));
        if (j->pin_ox != NULL) {
            for (uint32_t p = plo; p < phi; p++) {
                if (!isfinite(j->pin_ox[p])) {
                    lst = BM_ERR_NONFINITE;
                    break;
                }
            }
        }
        if (lst != BM_ERR_NONFINITE && j->pin_oy != NULL) {
            for (uint32_t p = plo; p < phi; p++) {
                if (!isfinite(j->pin_oy[p])) {
                    lst = BM_ERR_NONFINITE;
                    break;
                }
            }
        }
        if (lst != BM_ERR_NONFINITE && j->net_weight != NULL) {
            for (uint32_t e = lo; e < hi; e++) {
                const float w = j->net_weight[e];
                if (!isfinite(w)) {
                    lst = BM_ERR_NONFINITE;
                    break;
                }
                if (w < 0.0f) lst = merge_err(lst, BM_ERR_RANGE);
            }
        }
        if (lst != BM_ERR_NONFINITE) {
            for (uint32_t p = plo; p < phi; p++) {
                const uint32_t c = j->pin_cell[p];
                if (c >= j->desc->n_cells) {
                    lst = merge_err(lst, BM_ERR_RANGE);
                } else if (!isfinite(j->cell_x[c]) || !isfinite(j->cell_y[c])) {
                    lst = BM_ERR_NONFINITE;
                    break;
                }
            }
        }
        if (lst != BM_OK) {
            atomic_record_err(&j->err, lst);
            j->part_hpwl[idx] = 0.0;
            j->part_smooth[idx] = 0.0;
            return;
        }
    }
    float *gx_dst = j->use_atomic ? j->grad_x : j->chunk_gx[idx];
    float *gy_dst = j->use_atomic ? j->grad_y : j->chunk_gy[idx];
    if (!j->use_atomic && idx > 0u) {
        memset(gx_dst, 0, (size_t)j->desc->n_cells * sizeof(float));
        memset(gy_dst, 0, (size_t)j->desc->n_cells * sizeof(float));
    }
    double hp = 0.0, sm = 0.0;
    for (uint32_t e = lo; e < hi; e++) {
        eda_hpwl_eval_net(j, e, gx_dst, gy_dst, j->use_atomic, &hp, &sm);
    }
    j->part_hpwl[idx] = hp;
    j->part_smooth[idx] = sm;
}

typedef struct eda_merge_job {
    float *gx_out;
    float *gy_out;
    float *const *src_gx;
    float *const *src_gy;
    uint32_t n_cells;
    uint32_t n_src;
    _Atomic int err;
} eda_merge_job;

static void eda_merge_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_merge_job *m = (eda_merge_job *)ctx;
    const uint32_t lo = (uint32_t)(((uint64_t)m->n_cells * idx) / chunks);
    const uint32_t hi =
        (uint32_t)(((uint64_t)m->n_cells * (idx + 1u)) / chunks);
    const float32x4_t vmax = vdupq_n_f32(FLT_MAX);
    uint32x4_t fin_ok = vdupq_n_u32(0xFFFFFFFFu);
    int bad = 0;
    for (uint32_t k = 0u; k < m->n_src; k++) {
        const float *sx = m->src_gx[k];
        const float *sy = m->src_gy[k];
        const int is_last = (k + 1u == m->n_src);
        uint32_t i = lo;
        for (; i + 4u <= hi; i += 4u) {
            const float32x4_t vx =
                vaddq_f32(vld1q_f32(m->gx_out + i), vld1q_f32(sx + i));
            const float32x4_t vy =
                vaddq_f32(vld1q_f32(m->gy_out + i), vld1q_f32(sy + i));
            vst1q_f32(m->gx_out + i, vx);
            vst1q_f32(m->gy_out + i, vy);
            if (is_last) {
                fin_ok = vandq_u32(fin_ok, vcleq_f32(vabsq_f32(vx), vmax));
                fin_ok = vandq_u32(fin_ok, vcleq_f32(vabsq_f32(vy), vmax));
            }
        }
        for (; i < hi; i++) {
            m->gx_out[i] += sx[i];
            m->gy_out[i] += sy[i];
            if (is_last &&
                (!isfinite(m->gx_out[i]) || !isfinite(m->gy_out[i]))) {
                bad = 1;
            }
        }
    }
    if (bad || vminvq_u32(fin_ok) == 0u) {
        atomic_record_err(&m->err, BM_ERR_NONFINITE);
    }
}

HIDDEN bm_status bm_eda_cpu_hpwl_range(
    const bm_eda_hpwl_desc *desc, const uint32_t *net_ptr,
    const uint32_t *pin_cell, const float *pin_ox, const float *pin_oy,
    const float *net_weight, const float *cell_x, const float *cell_y,
    uint32_t net_lo, uint32_t net_hi, int validate_range, float *grad_x_out,
    float *grad_y_out, float *net_hpwl_out, float *net_smooth_out,
    double *hpwl_out, double *smooth_out, uint32_t threads)
{
    uint32_t nt = threads < 1u ? 1u : threads;
    if (nt > BM_EDA_MAX_THREADS) nt = BM_EDA_MAX_THREADS;
    if (desc->n_cells >= 32768u && nt > 1u) {
        eda_zero_pair_job zj = {grad_x_out, grad_y_out, desc->n_cells};
        bm_pool_run(eda_zero_pair_worker, &zj, nt, nt);
    } else {
        memset(grad_x_out, 0, (size_t)desc->n_cells * sizeof(float));
        memset(grad_y_out, 0, (size_t)desc->n_cells * sizeof(float));
    }
    if (net_lo >= net_hi) {
        *hpwl_out = 0.0;
        *smooth_out = 0.0;
        return BM_OK;
    }

    eda_hpwl_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.net_ptr = net_ptr;
    job.pin_cell = pin_cell;
    job.pin_ox = pin_ox;
    job.pin_oy = pin_oy;
    job.net_weight = net_weight;
    job.cell_x = cell_x;
    job.cell_y = cell_y;
    job.net_lo = net_lo;
    job.net_hi = net_hi;
    job.pin_lo = net_ptr[net_lo];
    job.pin_hi = net_ptr[net_hi];
    job.validate_range = validate_range;
    job.grad_x = grad_x_out;
    job.grad_y = grad_y_out;
    job.net_hpwl = net_hpwl_out;
    job.net_smooth = net_smooth_out;
    atomic_init(&job.err, BM_OK);

    const uint32_t span = net_hi - net_lo;
    if (nt > span) nt = span;

    if (nt == 1u) {
        job.use_atomic = 0;
        job.chunk_gx[0] = grad_x_out;
        job.chunk_gy[0] = grad_y_out;
        eda_hpwl_worker(&job, 0u, 1u);
        *hpwl_out = job.part_hpwl[0];
        *smooth_out = job.part_smooth[0];
        return (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
    }

    const uint64_t priv_bytes =
        (uint64_t)(nt - 1u) * (uint64_t)desc->n_cells * 8ull;
    float *slab = NULL;
    if (priv_bytes <= (16ull << 20) && (uint64_t)span * 2ull >= desc->n_cells) {
        slab = (float *)eda_tls_get((size_t)priv_bytes);
    }
    if (slab != NULL) {
        job.use_atomic = 0;
        job.chunk_gx[0] = grad_x_out;
        job.chunk_gy[0] = grad_y_out;
        for (uint32_t t = 1u; t < nt; t++) {
            job.chunk_gx[t] = slab + (size_t)(t - 1u) * 2u * desc->n_cells;
            job.chunk_gy[t] = job.chunk_gx[t] + desc->n_cells;
        }
        bm_pool_run(eda_hpwl_worker, &job, nt, nt);
        bm_status st =
            (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
        if (st != BM_OK) return st;
        eda_merge_job mj = {grad_x_out, grad_y_out, &job.chunk_gx[1],
                            &job.chunk_gy[1], desc->n_cells, nt - 1u, 0};
        atomic_init(&mj.err, BM_OK);
        bm_pool_run(eda_merge_worker, &mj, nt, nt);
        st = (bm_status)atomic_load_explicit(&mj.err, memory_order_relaxed);
        if (st != BM_OK) return st;
    } else {
        job.use_atomic = 1;
        uint32_t chunks = nt * 2u;
        if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
        if (chunks > span) chunks = span;
        bm_pool_run(eda_hpwl_worker, &job, nt, chunks);
        double th = 0.0, ts = 0.0;
        for (uint32_t c = 0u; c < chunks; c++) {
            th += job.part_hpwl[c];
            ts += job.part_smooth[c];
        }
        *hpwl_out = th;
        *smooth_out = ts;
        return (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
    }

    double th = 0.0, ts = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        th += job.part_hpwl[t];
        ts += job.part_smooth[t];
    }
    *hpwl_out = th;
    *smooth_out = ts;
    return (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
}

bm_status bm_cpu_eda_hpwl_grad_f32(
    const bm_eda_hpwl_desc *desc, const uint32_t *net_ptr,
    const uint32_t *pin_cell, const float *pin_ox, const float *pin_oy,
    const float *net_weight, const float *cell_x, const float *cell_y,
    float *grad_x_out, float *grad_y_out, float *net_hpwl_out,
    float *net_smooth_out, float *totals_out, const bm_eda_params *params,
    bm_eda_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || net_ptr == NULL || pin_cell == NULL || cell_x == NULL ||
        cell_y == NULL || grad_x_out == NULL || grad_y_out == NULL ||
        totals_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_params_check(params);
    if (st != BM_OK) return st;
    st = bm_eda_hpwl_desc_check(desc);
    if (st != BM_OK) return st;

    const size_t nc_b = (size_t)desc->n_cells * sizeof(float);
    const size_t nn_b = (size_t)desc->n_nets * sizeof(float);
    const size_t np_b = (size_t)desc->n_pins * sizeof(float);
    const eda_ptr_range outs[5] = {
        {grad_x_out, nc_b},
        {grad_y_out, nc_b},
        {net_hpwl_out, net_hpwl_out ? nn_b : 0u},
        {net_smooth_out, net_smooth_out ? nn_b : 0u},
        {totals_out, 2u * sizeof(float)}};
    const eda_ptr_range ins[7] = {
        {net_ptr, ((size_t)desc->n_nets + 1u) * sizeof(uint32_t)},
        {pin_cell, (size_t)desc->n_pins * sizeof(uint32_t)},
        {pin_ox, pin_ox ? np_b : 0u},
        {pin_oy, pin_oy ? np_b : 0u},
        {net_weight, net_weight ? nn_b : 0u},
        {cell_x, nc_b},
        {cell_y, nc_b}};
    if (check_ptr_overlaps(outs, 5u, ins, 7u)) return BM_ERR_ARG;

    st = bm_eda_validate_hpwl(desc, net_ptr, pin_cell, pin_ox, pin_oy,
                              net_weight, cell_x, cell_y);
    if (st != BM_OK) return st;

    const uint32_t nt =
        resolve_threads(params, (uint64_t)desc->n_pins * 48ull);
    double hpwl = 0.0, sm = 0.0;
    st = bm_eda_cpu_hpwl_range(desc, net_ptr, pin_cell, pin_ox, pin_oy,
                               net_weight, cell_x, cell_y, 0u, desc->n_nets, 0,
                               grad_x_out, grad_y_out, net_hpwl_out,
                               net_smooth_out, &hpwl, &sm, nt);
    if (st != BM_OK) return st;

    totals_out[0] = (float)hpwl;
    totals_out[1] = (float)sm;
    if (!isfinite(totals_out[0]) || !isfinite(totals_out[1])) {
        return BM_ERR_NONFINITE;
    }
    if (info != NULL) {
        info->cpu_items = desc->n_nets;
        info->total_hpwl = hpwl;
        info->total_smooth_wl = sm;
        pair_stats_f32(grad_x_out, grad_y_out, desc->n_cells, &info->output_rms,
                       &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Self-Contained 1D FFT, DCT-II, IDCT-II (DCT-III), & Spectral DST-I (8..2048)
// ---------------------------------------------------------------------------

typedef struct eda_fft_plan {
    uint32_t n;
    uint32_t log2n;
    uint16_t bitrev[BM_EDA_MAX_GRID];
    float fft_cos[BM_EDA_MAX_GRID];
    float fft_sin[BM_EDA_MAX_GRID];
    float dct_cos[BM_EDA_MAX_GRID];
    float dct_sin[BM_EDA_MAX_GRID];
    float half_sin[BM_EDA_MAX_GRID];
    float half_cos[BM_EDA_MAX_GRID];
} eda_fft_plan;

static pthread_once_t g_eda_fft_once = PTHREAD_ONCE_INIT;
static eda_fft_plan g_eda_fft_plans[9]; // log2n = 3..11 (N = 8..2048)

static void eda_fft_plans_init(void)
{
    for (uint32_t idx = 0u; idx < 9u; idx++) {
        eda_fft_plan *pl = &g_eda_fft_plans[idx];
        const uint32_t log2n = idx + 3u;
        const uint32_t n = 1u << log2n;
        pl->n = n;
        pl->log2n = log2n;
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t r = 0u, x = i;
            for (uint32_t b = 0u; b < log2n; b++) {
                r = (r << 1u) | (x & 1u);
                x >>= 1u;
            }
            pl->bitrev[i] = (uint16_t)r;
            const double ang_f = -EDA_TWO_PI * (double)i / (double)n;
            pl->fft_cos[i] = (float)cos(ang_f);
            pl->fft_sin[i] = (float)sin(ang_f);
            const double ang_d = EDA_PI * (double)i / (2.0 * (double)n);
            pl->dct_cos[i] = (float)cos(ang_d);
            pl->dct_sin[i] = (float)sin(ang_d);
            pl->half_cos[i] = pl->dct_cos[i];
            pl->half_sin[i] = pl->dct_sin[i];
        }
    }
}

static const eda_fft_plan *eda_get_fft_plan(uint32_t n)
{
    pthread_once(&g_eda_fft_once, eda_fft_plans_init);
    uint32_t log2n = 0u;
    uint32_t t = n;
    while (t > 1u) {
        t >>= 1u;
        log2n++;
    }
    return &g_eda_fft_plans[log2n - 3u];
}

// In-place radix-2 Cooley-Tukey C2C FFT; inverse == 0 -> forward, 1 -> inverse
// (scaled by 1/N).
static void eda_fft1d_c2c(const eda_fft_plan *pl, float *re, float *im,
                          int inverse)
{
    const uint32_t n = pl->n;
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t j = pl->bitrev[i];
        if (i < j) {
            const float tr = re[i], ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }
    const float sgn = inverse ? -1.0f : 1.0f;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        const uint32_t half = len >> 1u;
        const uint32_t step = n / len;
        if (half >= 4u) {
            for (uint32_t base = 0u; base < n; base += len) {
                for (uint32_t k = 0u; k < half; k += 4u) {
                    const float wr0 = pl->fft_cos[k * step];
                    const float wi0 = sgn * pl->fft_sin[k * step];
                    const float wr1 = pl->fft_cos[(k + 1u) * step];
                    const float wi1 = sgn * pl->fft_sin[(k + 1u) * step];
                    const float wr2 = pl->fft_cos[(k + 2u) * step];
                    const float wi2 = sgn * pl->fft_sin[(k + 2u) * step];
                    const float wr3 = pl->fft_cos[(k + 3u) * step];
                    const float wi3 = sgn * pl->fft_sin[(k + 3u) * step];
                    const float wr_a[4] = {wr0, wr1, wr2, wr3};
                    const float wi_a[4] = {wi0, wi1, wi2, wi3};
                    const float32x4_t vwr = vld1q_f32(wr_a);
                    const float32x4_t vwi = vld1q_f32(wi_a);
                    const float32x4_t ur = vld1q_f32(re + base + k);
                    const float32x4_t ui = vld1q_f32(im + base + k);
                    const float32x4_t vr = vld1q_f32(re + base + k + half);
                    const float32x4_t vi = vld1q_f32(im + base + k + half);
                    const float32x4_t tr =
                        vfmsq_f32(vmulq_f32(vr, vwr), vi, vwi);
                    const float32x4_t ti =
                        vfmaq_f32(vmulq_f32(vi, vwr), vr, vwi);
                    vst1q_f32(re + base + k, vaddq_f32(ur, tr));
                    vst1q_f32(im + base + k, vaddq_f32(ui, ti));
                    vst1q_f32(re + base + k + half, vsubq_f32(ur, tr));
                    vst1q_f32(im + base + k + half, vsubq_f32(ui, ti));
                }
            }
        } else {
            for (uint32_t base = 0u; base < n; base += len) {
                for (uint32_t k = 0u; k < half; k++) {
                    const float wr = pl->fft_cos[k * step];
                    const float wi = sgn * pl->fft_sin[k * step];
                    const float ur = re[base + k], ui = im[base + k];
                    const float vr = re[base + k + half];
                    const float vi = im[base + k + half];
                    const float tr = vr * wr - vi * wi;
                    const float ti = vr * wi + vi * wr;
                    re[base + k] = ur + tr;
                    im[base + k] = ui + ti;
                    re[base + k + half] = ur - tr;
                    im[base + k + half] = ui - ti;
                }
            }
        }
    }
    if (inverse) {
        const float nf = (float)n;
        for (uint32_t i = 0u; i < n; i++) {
            re[i] /= nf;
            im[i] /= nf;
        }
    }
}

// Forward unnormalized 1D DCT-II: X[k] = sum_n x[n] cos(pi*k*(n+0.5)/N)
static void eda_dct2_1d(const eda_fft_plan *pl, const float *in, float *out,
                        float *re, float *im)
{
    const uint32_t n = pl->n;
    const uint32_t h = n >> 1u;
    for (uint32_t i = 0u; i < h; i++) {
        re[i] = in[2u * i];
        re[n - 1u - i] = in[2u * i + 1u];
        im[i] = 0.0f;
        im[n - 1u - i] = 0.0f;
    }
    eda_fft1d_c2c(pl, re, im, 0);
    for (uint32_t k = 0u; k < n; k++) {
        out[k] = re[k] * pl->dct_cos[k] + im[k] * pl->dct_sin[k];
    }
}

// Inverse 1D DCT-II (DCT-III): x[n] = (1/N) X[0] + (2/N) sum_{k=1}^{N-1} X[k]
// cos(pi*k*(n+0.5)/N)
static void eda_idct2_1d(const eda_fft_plan *pl, const float *in, float *out,
                         float *re, float *im)
{
    const uint32_t n = pl->n;
    const uint32_t h = n >> 1u;
    re[0] = in[0];
    im[0] = 0.0f;
    for (uint32_t k = 1u; k < n; k++) {
        const float a = in[k];
        const float b = -in[n - k];
        const float c = pl->dct_cos[k];
        const float s = pl->dct_sin[k];
        re[k] = a * c - b * s;
        im[k] = a * s + b * c;
    }
    eda_fft1d_c2c(pl, re, im, 1);
    for (uint32_t i = 0u; i < h; i++) {
        out[2u * i] = re[i];
        out[2u * i + 1u] = re[n - 1u - i];
    }
}

// Exact spectral DST-I via one complex length-N IFFT:
// E[u] = (2/N) sum_{k=1}^{N-1} g[k] sin(pi*k*(u+1)/N), u = 0..N-2, E[N-1] = 0.
static void eda_dst1_1d(const eda_fft_plan *pl, const float *g, float *out,
                        float *re, float *im)
{
    const uint32_t n = pl->n;
    const uint32_t h = n >> 1u;
    re[0] = 0.0f;
    im[0] = 0.0f;
    for (uint32_t k = 1u; k < n; k++) {
        const uint32_t nk = n - k;
        const float ck = pl->half_cos[k], sk = pl->half_sin[k];
        const float cnk = pl->half_cos[nk], snk = pl->half_sin[nk];
        const float ak = g[k] * ck, bk = g[k] * sk;
        const float ank = g[nk] * cnk, bnk = g[nk] * snk;
        // V_B[k] = (bk - i*bnk) * e^{+i*pi*k/(2N)}
        // V_A[k] = (ank - i*ak) * e^{+i*pi*k/(2N)}
        // Z[k]   = V_B[k] + i * V_A[k] = ((bk + ak) + i*(ank - bnk)) * e^{+i*pi*k/(2N)}
        const float zr = bk + ak;
        const float zi = ank - bnk;
        re[k] = zr * ck - zi * sk;
        im[k] = zr * sk + zi * ck;
    }
    eda_fft1d_c2c(pl, re, im, 1);
    for (uint32_t i = 0u; i < h; i++) {
        out[2u * i] = re[i] + im[i];
        out[2u * i + 1u] = re[n - 1u - i] - im[n - 1u - i];
    }
    out[n - 1u] = 0.0f;
}

// ---------------------------------------------------------------------------
// Pillar 2: 2D Smooth Density, Neumann Poisson Potential & Spectral eField
// ---------------------------------------------------------------------------

// Exact C^1 hat-basis integration of interval [x_lo, x_hi] onto M bins of
// width b. Writes bin indices [u0, u0 + count) and weights wx[0..count-1]
// summing to (x_hi - x_lo), plus staggered face overlaps qx[0..count-1] where
// qx[k] corresponds to face u0 + k (valid for u0 + k < M - 1).
static inline uint32_t eda_hat_weights_1d(float x_lo, float x_hi, float b,
                                          float scale, uint32_t m,
                                          uint32_t *u0_out, float *wx,
                                          float *qx, uint32_t max_bins)
{
    float tL = x_lo / b;
    float tR = x_hi / b;
    if (tL < 0.0f) tL = 0.0f;
    if (tR > (float)m) tR = (float)m;
    if (tR <= tL) {
        *u0_out = 0u;
        return 0u;
    }
    int j0 = (int)floorf(tL - 0.5f);
    int j1 = (int)floorf(tR - 0.5f);
    if (j0 < 0) j0 = 0;
    if (j1 > (int)m - 2) j1 = (int)m - 2;
    uint32_t u_min = (tL < 0.5f) ? 0u : (uint32_t)j0;
    uint32_t u_max =
        (tR > (float)m - 0.5f) ? (m - 1u) : (uint32_t)(j1 + 1);
    if (u_max >= m) u_max = m - 1u;
    uint32_t cnt = u_max - u_min + 1u;
    if (cnt > max_bins) cnt = max_bins;
    *u0_out = u_min;
    for (uint32_t k = 0u; k < cnt; k++) {
        wx[k] = 0.0f;
        if (qx != NULL) qx[k] = 0.0f;
    }
    if (tL < 0.5f) {
        const float b_hi = tR < 0.5f ? tR : 0.5f;
        if (b_hi > tL) wx[0] += (b_hi - tL) * scale;
    }
    for (int j = j0; j <= j1; j++) {
        const float f0 = (float)j + 0.5f;
        const float f1 = f0 + 1.0f;
        const float a = (tL > f0 ? tL : f0) - f0;
        const float bb = (tR < f1 ? tR : f1) - f0;
        if (bb > a) {
            const float d = bb - a;
            const float mid = 0.5f * (a + bb);
            const uint32_t idx = (uint32_t)j - u_min;
            if (idx < cnt) {
                wx[idx] += d * (1.0f - mid) * scale;
                if (qx != NULL) qx[idx] += d * scale;
            }
            if (idx + 1u < cnt) wx[idx + 1u] += d * mid * scale;
        }
    }
    const float r_wall = (float)m - 0.5f;
    if (tR > r_wall) {
        const float a_lo = tL > r_wall ? tL : r_wall;
        if (tR > a_lo && (m - 1u - u_min) < cnt) {
            wx[m - 1u - u_min] += (tR - a_lo) * scale;
        }
    }
    return cnt;
}

static void eda_deposit_cell_rho(float x_lo, float x_hi, float y_lo, float y_hi,
                                 float bx, float by, uint32_t mx, uint32_t my,
                                 float *rho, int use_atomic)
{
    float wx[BM_EDA_MAX_GRID + 4u], wy[BM_EDA_MAX_GRID + 4u];
    uint32_t u0 = 0u, v0 = 0u;
    const uint32_t cx = eda_hat_weights_1d(x_lo, x_hi, bx, 1.0f, mx, &u0, wx,
                                           NULL, BM_EDA_MAX_GRID + 4u);
    const uint32_t cy = eda_hat_weights_1d(y_lo, y_hi, by, 1.0f, my, &v0, wy,
                                           NULL, BM_EDA_MAX_GRID + 4u);
    for (uint32_t kv = 0u; kv < cy; kv++) {
        const float wys = wy[kv];
        if (wys == 0.0f) continue;
        float *row = rho + (size_t)(v0 + kv) * mx + u0;
        if (use_atomic) {
            for (uint32_t ku = 0u; ku < cx; ku++) {
                const float add = wys * wx[ku];
                if (add != 0.0f) {
                    (void)atomic_add_f32((_Atomic uint32_t *)(row + ku), add);
                }
            }
        } else {
            for (uint32_t ku = 0u; ku < cx; ku++) row[ku] += wys * wx[ku];
        }
    }
}

static void eda_gather_cell_force(float x_lo, float x_hi, float y_lo,
                                  float y_hi, float bx, float by, uint32_t mx,
                                  uint32_t my, const float *ex, const float *ey,
                                  float *fx_out, float *fy_out)
{
    float wx[BM_EDA_MAX_GRID + 4u], qx[BM_EDA_MAX_GRID + 4u];
    float wy[BM_EDA_MAX_GRID + 4u], qy[BM_EDA_MAX_GRID + 4u];
    uint32_t u0 = 0u, v0 = 0u;
    const uint32_t cx = eda_hat_weights_1d(x_lo, x_hi, bx, bx, mx, &u0, wx, qx,
                                           BM_EDA_MAX_GRID + 4u);
    const uint32_t cy = eda_hat_weights_1d(y_lo, y_hi, by, by, my, &v0, wy, qy,
                                           BM_EDA_MAX_GRID + 4u);
    double fx = 0.0, fy = 0.0;
    for (uint32_t kv = 0u; kv < cy; kv++) {
        const uint32_t v = v0 + kv;
        const float wv = wy[kv];
        const float qv = qy[kv];
        const float *ex_row = ex + (size_t)v * mx + u0;
        const float *ey_row = ey + (size_t)v * mx + u0;
        if (wv != 0.0f) {
            double rx = 0.0;
            for (uint32_t ku = 0u; ku < cx; ku++) {
                if (qx[ku] != 0.0f) rx += (double)qx[ku] * (double)ex_row[ku];
            }
            fx += (double)wv * rx;
        }
        if (qv != 0.0f && v + 1u < my) {
            double ry = 0.0;
            for (uint32_t ku = 0u; ku < cx; ku++) {
                if (wx[ku] != 0.0f) ry += (double)wx[ku] * (double)ey_row[ku];
            }
            fy += (double)qv * ry;
        }
    }
    *fx_out = (float)fx;
    *fy_out = (float)fy;
}

typedef struct eda_dens_dep_job {
    const float *cx, *cy, *cw, *ch;
    uint32_t n_cells, mx, my;
    float bx, by;
    float *rho_main;
    float *chunk_rho[BM_POOL_MAX_CHUNKS];
    int use_atomic;
} eda_dens_dep_job;

static void eda_dens_dep_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    const eda_dens_dep_job *j = (const eda_dens_dep_job *)ctx;
    const uint32_t lo = (uint32_t)(((uint64_t)j->n_cells * idx) / chunks);
    const uint32_t hi =
        (uint32_t)(((uint64_t)j->n_cells * (idx + 1u)) / chunks);
    float *dst = j->use_atomic ? j->rho_main : j->chunk_rho[idx];
    for (uint32_t i = lo; i < hi; i++) {
        eda_deposit_cell_rho(j->cx[i], j->cx[i] + j->cw[i], j->cy[i],
                             j->cy[i] + j->ch[i], j->bx, j->by, j->mx, j->my,
                             dst, j->use_atomic);
    }
}

typedef struct eda_dens_merge_job {
    float *dst;
    float *const *srcs;
    uint32_t n_bins;
    uint32_t n_src;
} eda_dens_merge_job;

static void eda_dens_merge_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    const eda_dens_merge_job *j = (const eda_dens_merge_job *)ctx;
    const uint32_t lo = (uint32_t)(((uint64_t)j->n_bins * idx) / chunks);
    const uint32_t hi = (uint32_t)(((uint64_t)j->n_bins * (idx + 1u)) / chunks);
    for (uint32_t s = 0u; s < j->n_src; s++) {
        const float *src = j->srcs[s];
        uint32_t k = lo;
        for (; k + 4u <= hi; k += 4u) {
            vst1q_f32(j->dst + k,
                      vaddq_f32(vld1q_f32(j->dst + k), vld1q_f32(src + k)));
        }
        for (; k < hi; k++) j->dst[k] += src[k];
    }
}

typedef struct eda_dct_job {
    const eda_fft_plan *px;
    const eda_fft_plan *py;
    uint32_t mx, my;
    float bx, by;
    const float *rho;
    float *tmp_a; // [my * mx]
    float *tmp_b; // [my * mx]
    float *phi;
    float *ex;
    float *ey;
    int stage; // 0 = row DCT-II, 1 = col DCT-II + solve + col IDCT/DST, 2 = row IDCT/DST
} eda_dct_job;

static void eda_dct_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    const eda_dct_job *j = (const eda_dct_job *)ctx;
    const uint32_t mx = j->mx, my = j->my;
    float re[BM_EDA_MAX_GRID], im[BM_EDA_MAX_GRID];
    float col_in[BM_EDA_MAX_GRID], col_sp[BM_EDA_MAX_GRID];
    float col_g[BM_EDA_MAX_GRID], col_out[BM_EDA_MAX_GRID];

    if (j->stage == 0) {
        const uint32_t lo = (uint32_t)(((uint64_t)my * idx) / chunks);
        const uint32_t hi = (uint32_t)(((uint64_t)my * (idx + 1u)) / chunks);
        for (uint32_t v = lo; v < hi; v++) {
            eda_dct2_1d(j->px, j->rho + (size_t)v * mx,
                        j->tmp_a + (size_t)v * mx, re, im);
        }
    } else if (j->stage == 1) {
        const uint32_t lo = (uint32_t)(((uint64_t)mx * idx) / chunks);
        const uint32_t hi = (uint32_t)(((uint64_t)mx * (idx + 1u)) / chunks);
        const double inv_bx2 = 4.0 / ((double)j->bx * (double)j->bx);
        const double inv_by2 = 4.0 / ((double)j->by * (double)j->by);
        const double two_by = 2.0 / (double)j->by;
        for (uint32_t kx = lo; kx < hi; kx++) {
            for (uint32_t v = 0u; v < my; v++) {
                col_in[v] = j->tmp_a[(size_t)v * mx + kx];
            }
            eda_dct2_1d(j->py, col_in, col_sp, re, im);
            const double sx = (double)j->px->half_sin[kx];
            const double lam_x = inv_bx2 * sx * sx;
            for (uint32_t ky = 0u; ky < my; ky++) {
                if (kx == 0u && ky == 0u) {
                    col_sp[0] = 0.0f;
                    col_g[0] = 0.0f;
                } else {
                    const double sy = (double)j->py->half_sin[ky];
                    const double lam = lam_x + inv_by2 * sy * sy;
                    const double ph = (double)col_sp[ky] / lam;
                    col_sp[ky] = (float)ph;
                    col_g[ky] = (float)(two_by * sy * ph);
                }
            }
            eda_idct2_1d(j->py, col_sp, col_out, re, im);
            for (uint32_t v = 0u; v < my; v++) {
                j->tmp_a[(size_t)v * mx + kx] = col_out[v];
            }
            eda_dst1_1d(j->py, col_g, col_out, re, im);
            for (uint32_t v = 0u; v < my; v++) {
                j->tmp_b[(size_t)v * mx + kx] = col_out[v];
            }
        }
    } else {
        const uint32_t lo = (uint32_t)(((uint64_t)my * idx) / chunks);
        const uint32_t hi = (uint32_t)(((uint64_t)my * (idx + 1u)) / chunks);
        const double two_bx = 2.0 / (double)j->bx;
        for (uint32_t v = lo; v < hi; v++) {
            const float *ph_row = j->tmp_a + (size_t)v * mx;
            const float *ey_row = j->tmp_b + (size_t)v * mx;
            eda_idct2_1d(j->px, ph_row, j->phi + (size_t)v * mx, re, im);
            col_g[0] = 0.0f;
            for (uint32_t kx = 1u; kx < mx; kx++) {
                col_g[kx] = (float)(two_bx * (double)j->px->half_sin[kx] *
                                    (double)ph_row[kx]);
            }
            eda_dst1_1d(j->px, col_g, j->ex + (size_t)v * mx, re, im);
            eda_idct2_1d(j->px, ey_row, j->ey + (size_t)v * mx, re, im);
        }
    }
}

typedef struct eda_force_job {
    const float *cx, *cy, *cw, *ch;
    const float *ex, *ey;
    float *fx, *fy;
    uint32_t n_cells, mx, my;
    float bx, by;
    _Atomic int err;
} eda_force_job;

static void eda_force_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_force_job *j = (eda_force_job *)ctx;
    const uint32_t lo = (uint32_t)(((uint64_t)j->n_cells * idx) / chunks);
    const uint32_t hi =
        (uint32_t)(((uint64_t)j->n_cells * (idx + 1u)) / chunks);
    int bad = 0;
    for (uint32_t i = lo; i < hi; i++) {
        eda_gather_cell_force(j->cx[i], j->cx[i] + j->cw[i], j->cy[i],
                              j->cy[i] + j->ch[i], j->bx, j->by, j->mx, j->my,
                              j->ex, j->ey, &j->fx[i], &j->fy[i]);
        if (!isfinite(j->fx[i]) || !isfinite(j->fy[i])) bad = 1;
    }
    if (bad) atomic_record_err(&j->err, BM_ERR_NONFINITE);
}

static bm_status eda_cpu_density_core(
    const bm_eda_density_desc *desc, const float *cell_x, const float *cell_y,
    const float *cell_w, const float *cell_h, const float *fixed_density,
    float *rho_buf, float *tmp_a, float *tmp_b, float *phi_buf, float *ex_buf,
    float *ey_buf, float *fx_out, float *fy_out, double *energy_out,
    double *ovf_area_out, double *ovf_ratio_out, double *max_rho_out,
    uint32_t threads)
{
    const uint32_t mx = desc->mx, my = desc->my;
    const uint32_t n_bins = mx * my;
    const float bx = desc->die_w / (float)mx;
    const float by = desc->die_h / (float)my;
    if (fixed_density != NULL) {
        memcpy(rho_buf, fixed_density, (size_t)n_bins * sizeof(float));
    } else {
        memset(rho_buf, 0, (size_t)n_bins * sizeof(float));
    }

    double movable_bins = 0.0;
    if (desc->n_cells > 0u) {
        for (uint32_t i = 0u; i < desc->n_cells; i++) {
            movable_bins +=
                ((double)cell_w[i] / (double)bx) *
                ((double)cell_h[i] / (double)by);
        }
        uint32_t nt = threads < 1u ? 1u : threads;
        if (nt > desc->n_cells) nt = desc->n_cells;
        if (nt > BM_EDA_MAX_THREADS) nt = BM_EDA_MAX_THREADS;

        eda_dens_dep_job dj;
        memset(&dj, 0, sizeof dj);
        dj.cx = cell_x;
        dj.cy = cell_y;
        dj.cw = cell_w;
        dj.ch = cell_h;
        dj.n_cells = desc->n_cells;
        dj.mx = mx;
        dj.my = my;
        dj.bx = bx;
        dj.by = by;
        dj.rho_main = rho_buf;

        if (nt == 1u) {
            dj.use_atomic = 0;
            dj.chunk_rho[0] = rho_buf;
            eda_dens_dep_worker(&dj, 0u, 1u);
        } else {
            const uint64_t slab_b = (uint64_t)(nt - 1u) * n_bins * 4ull;
            float *slab = slab_b <= (32ull << 20)
                              ? (float *)eda_tls_get((size_t)slab_b)
                              : NULL;
            if (slab != NULL) {
                memset(slab, 0, (size_t)slab_b);
                dj.use_atomic = 0;
                dj.chunk_rho[0] = rho_buf;
                for (uint32_t t = 1u; t < nt; t++) {
                    dj.chunk_rho[t] = slab + (size_t)(t - 1u) * n_bins;
                }
                bm_pool_run(eda_dens_dep_worker, &dj, nt, nt);
                eda_dens_merge_job mj = {rho_buf, &dj.chunk_rho[1], n_bins,
                                         nt - 1u};
                bm_pool_run(eda_dens_merge_worker, &mj, nt, nt);
            } else {
                dj.use_atomic = 1;
                bm_pool_run(eda_dens_dep_worker, &dj, nt, nt);
            }
        }
    }

    // Overflow & max density metrics
    const double bin_area = (double)bx * (double)by;
    const double td = (double)desc->target_density;
    double ovf_bins = 0.0, max_r = 0.0;
    for (uint32_t k = 0u; k < n_bins; k++) {
        const double r = (double)rho_buf[k];
        if (!isfinite(r)) return BM_ERR_NONFINITE;
        if (r > max_r) max_r = r;
        if (r > td) ovf_bins += (r - td);
    }
    const double ovf_area = ovf_bins * bin_area;
    const double ovf_ratio =
        movable_bins > 0.0 ? (ovf_bins / movable_bins) : 0.0;
    if (!isfinite((float)ovf_area) || !isfinite((float)ovf_ratio) ||
        !isfinite((float)max_r)) {
        return BM_ERR_NONFINITE;
    }

    // 2D DCT-II -> Neumann Poisson solve -> 2D IDCT-II (phi) & Spectral DST/DCT (Ex, Ey)
    eda_dct_job sj = {eda_get_fft_plan(mx), eda_get_fft_plan(my),
                      mx, my, bx, by, rho_buf, tmp_a, tmp_b, phi_buf, ex_buf,
                      ey_buf, 0};
    uint32_t nt_g = threads < 1u ? 1u : threads;
    if (nt_g > BM_EDA_MAX_THREADS) nt_g = BM_EDA_MAX_THREADS;
    sj.stage = 0;
    bm_pool_run(eda_dct_worker, &sj, nt_g < my ? nt_g : my,
                nt_g < my ? nt_g : my);
    sj.stage = 1;
    bm_pool_run(eda_dct_worker, &sj, nt_g < mx ? nt_g : mx,
                nt_g < mx ? nt_g : mx);
    sj.stage = 2;
    bm_pool_run(eda_dct_worker, &sj, nt_g < my ? nt_g : my,
                nt_g < my ? nt_g : my);

    // Exact electrostatic energy E_elec = 0.5 * bx * by * sum rho * phi
    double e_sum = 0.0;
    for (uint32_t k = 0u; k < n_bins; k++) {
        const double p = (double)phi_buf[k];
        if (!isfinite(p) || !isfinite(ex_buf[k]) || !isfinite(ey_buf[k])) {
            return BM_ERR_NONFINITE;
        }
        e_sum += (double)rho_buf[k] * p;
    }
    const double energy = 0.5 * bin_area * e_sum;
    if (!isfinite((float)energy)) return BM_ERR_NONFINITE;

    if (desc->n_cells > 0u && fx_out != NULL && fy_out != NULL) {
        eda_force_job fj = {cell_x, cell_y, cell_w, cell_h, ex_buf,
                            ey_buf, fx_out, fy_out, desc->n_cells,
                            mx,     my,     bx,     by,     0};
        atomic_init(&fj.err, BM_OK);
        uint32_t nt_f = threads < 1u ? 1u : threads;
        if (nt_f > desc->n_cells) nt_f = desc->n_cells;
        bm_pool_run(eda_force_worker, &fj, nt_f, nt_f);
        bm_status fst =
            (bm_status)atomic_load_explicit(&fj.err, memory_order_relaxed);
        if (fst != BM_OK) return fst;
    }

    *energy_out = energy;
    *ovf_area_out = ovf_area;
    *ovf_ratio_out = ovf_ratio;
    *max_rho_out = max_r;
    return BM_OK;
}

HIDDEN bm_status bm_eda_validate_density(const bm_eda_density_desc *desc,
                                         const float *cell_x,
                                         const float *cell_y,
                                         const float *cell_w,
                                         const float *cell_h,
                                         const float *fixed_density)
{
    bm_status st = BM_OK;
    for (uint32_t i = 0u; i < desc->n_cells; i++) {
        const float x = cell_x[i], y = cell_y[i];
        const float w = cell_w[i], h = cell_h[i];
        if (!isfinite(x) || !isfinite(y) || !isfinite(w) || !isfinite(h)) {
            return BM_ERR_NONFINITE;
        }
        if (w <= 0.0f || h <= 0.0f || w > desc->die_w || h > desc->die_h ||
            x < 0.0f || y < 0.0f || x > desc->die_w || y > desc->die_h) {
            st = merge_err(st, BM_ERR_RANGE);
        }
    }
    if (fixed_density != NULL) {
        const uint32_t nb = desc->mx * desc->my;
        const int allow_signed =
            (desc->flags & BM_EDA_DENSITY_SIGNED_FIXED) != 0u;
        for (uint32_t k = 0u; k < nb; k++) {
            const float f = fixed_density[k];
            if (!isfinite(f)) return BM_ERR_NONFINITE;
            if (!allow_signed && f < 0.0f) st = merge_err(st, BM_ERR_RANGE);
        }
    }
    return st;
}

bm_status bm_cpu_eda_density_efield_f32(
    const bm_eda_density_desc *desc, const float *cell_x, const float *cell_y,
    const float *cell_w, const float *cell_h, const float *fixed_density,
    float *density_out, float *phi_out, float *ex_out, float *ey_out,
    float *force_x_out, float *force_y_out, float *totals_out,
    const bm_eda_params *params, bm_eda_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || totals_out == NULL) return BM_ERR_ARG;
    bm_status st = bm_eda_params_check(params);
    if (st != BM_OK) return st;
    st = bm_eda_density_desc_check(desc);
    if (st != BM_OK) return st;
    if (desc->n_cells > 0u) {
        if (cell_x == NULL || cell_y == NULL || cell_w == NULL ||
            cell_h == NULL || force_x_out == NULL || force_y_out == NULL) {
            return BM_ERR_ARG;
        }
    } else if (fixed_density == NULL) {
        return BM_ERR_ARG;
    }

    const size_t nc_b = (size_t)desc->n_cells * sizeof(float);
    const size_t nb_b = (size_t)desc->mx * desc->my * sizeof(float);
    const eda_ptr_range outs[7] = {
        {density_out, density_out ? nb_b : 0u},
        {phi_out, phi_out ? nb_b : 0u},
        {ex_out, ex_out ? nb_b : 0u},
        {ey_out, ey_out ? nb_b : 0u},
        {force_x_out, force_x_out ? nc_b : 0u},
        {force_y_out, force_y_out ? nc_b : 0u},
        {totals_out, 4u * sizeof(float)}};
    const eda_ptr_range ins[5] = {
        {cell_x, nc_b},
        {cell_y, nc_b},
        {cell_w, nc_b},
        {cell_h, nc_b},
        {fixed_density, fixed_density ? nb_b : 0u}};
    if (check_ptr_overlaps(outs, 7u, ins, 5u)) return BM_ERR_ARG;

    st = bm_eda_validate_density(desc, cell_x, cell_y, cell_w, cell_h,
                                 fixed_density);
    if (st != BM_OK) return st;

    const size_t n_bins = (size_t)desc->mx * desc->my;
    float *tmp_a = (float *)malloc(n_bins * sizeof(float));
    float *tmp_b = (float *)malloc(n_bins * sizeof(float));
    float *rho_loc = density_out ? NULL : (float *)malloc(n_bins * sizeof(float));
    float *phi_loc = phi_out ? NULL : (float *)malloc(n_bins * sizeof(float));
    float *ex_loc = ex_out ? NULL : (float *)malloc(n_bins * sizeof(float));
    float *ey_loc = ey_out ? NULL : (float *)malloc(n_bins * sizeof(float));
    if (tmp_a == NULL || tmp_b == NULL ||
        (density_out == NULL && rho_loc == NULL) ||
        (phi_out == NULL && phi_loc == NULL) ||
        (ex_out == NULL && ex_loc == NULL) ||
        (ey_out == NULL && ey_loc == NULL)) {
        free(tmp_a);
        free(tmp_b);
        free(rho_loc);
        free(phi_loc);
        free(ex_loc);
        free(ey_loc);
        return BM_ERR_MEMORY;
    }

    float *rho = density_out ? density_out : rho_loc;
    float *phi = phi_out ? phi_out : phi_loc;
    float *ex = ex_out ? ex_out : ex_loc;
    float *ey = ey_out ? ey_out : ey_loc;
    const uint32_t nt = resolve_threads(
        params, (uint64_t)desc->n_cells * 32ull + (uint64_t)n_bins * 64ull);

    double energy = 0.0, ovf_a = 0.0, ovf_r = 0.0, max_r = 0.0;
    st = eda_cpu_density_core(desc, cell_x, cell_y, cell_w, cell_h,
                              fixed_density, rho, tmp_a, tmp_b, phi, ex, ey,
                              force_x_out, force_y_out, &energy, &ovf_a, &ovf_r,
                              &max_r, nt);
    if (st == BM_OK) {
        totals_out[0] = (float)energy;
        totals_out[1] = (float)ovf_a;
        totals_out[2] = (float)ovf_r;
        totals_out[3] = (float)max_r;
        if (!isfinite(totals_out[0]) || !isfinite(totals_out[1]) ||
            !isfinite(totals_out[2]) || !isfinite(totals_out[3])) {
            st = BM_ERR_NONFINITE;
        }
    }
    if (st == BM_OK && info != NULL) {
        info->cpu_items = desc->n_cells > 0u ? desc->n_cells : n_bins;
        info->elec_energy = energy;
        info->overflow_ratio = ovf_r;
        if (desc->n_cells > 0u) {
            pair_stats_f32(force_x_out, force_y_out, desc->n_cells,
                           &info->output_rms, &info->output_peak);
        } else {
            vec_stats_f32(phi, n_bins, &info->output_rms, &info->output_peak);
        }
    }

    free(tmp_a);
    free(tmp_b);
    free(rho_loc);
    free(phi_loc);
    free(ex_loc);
    free(ey_loc);
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 3: Multi-Step Nesterov ePlace Analytical Global Placement
// ---------------------------------------------------------------------------

static inline float eda_clampf(float x, float lo, float hi)
{
    return x < lo ? lo : (x > hi ? hi : x);
}

bm_status bm_cpu_eda_place_step_f32(
    const bm_eda_place_desc *desc, const uint32_t *net_ptr,
    const uint32_t *pin_cell, const float *pin_ox, const float *pin_oy,
    const float *net_weight, const float *cell_x_in, const float *cell_y_in,
    const float *cell_w, const float *cell_h, const float *fixed_density,
    float *cell_x_out, float *cell_y_out, float *metrics_out,
    const bm_eda_params *params, bm_eda_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || net_ptr == NULL || pin_cell == NULL ||
        cell_x_in == NULL || cell_y_in == NULL || cell_w == NULL ||
        cell_h == NULL || cell_x_out == NULL || cell_y_out == NULL ||
        metrics_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_params_check(params);
    if (st != BM_OK) return st;
    st = bm_eda_place_desc_check(desc);
    if (st != BM_OK) return st;

    const size_t nc_b = (size_t)desc->n_cells * sizeof(float);
    const size_t nn_b = (size_t)desc->n_nets * sizeof(float);
    const size_t np_b = (size_t)desc->n_pins * sizeof(float);
    const size_t nb_b = (size_t)desc->mx * desc->my * sizeof(float);
    const eda_ptr_range outs[3] = {{cell_x_out, nc_b},
                                   {cell_y_out, nc_b},
                                   {metrics_out, 4u * sizeof(float)}};
    const eda_ptr_range ins[10] = {
        {net_ptr, ((size_t)desc->n_nets + 1u) * sizeof(uint32_t)},
        {pin_cell, (size_t)desc->n_pins * sizeof(uint32_t)},
        {pin_ox, pin_ox ? np_b : 0u},
        {pin_oy, pin_oy ? np_b : 0u},
        {net_weight, net_weight ? nn_b : 0u},
        {cell_x_in, nc_b},
        {cell_y_in, nc_b},
        {cell_w, nc_b},
        {cell_h, nc_b},
        {fixed_density, fixed_density ? nb_b : 0u}};
    if (check_ptr_overlaps(outs, 3u, ins, 10u)) return BM_ERR_ARG;

    bm_eda_hpwl_desc hd = {desc->n_cells, desc->n_nets, desc->n_pins,
                           desc->model,   desc->gamma,  0u};
    bm_eda_density_desc dd = {desc->n_cells, desc->mx,
                              desc->my,      desc->die_w,
                              desc->die_h,   desc->target_density,
                              desc->flags};
    bm_status st1 = bm_eda_validate_hpwl(&hd, net_ptr, pin_cell, pin_ox, pin_oy,
                                         net_weight, cell_x_in, cell_y_in);
    bm_status st2 = bm_eda_validate_density(&dd, cell_x_in, cell_y_in, cell_w,
                                            cell_h, fixed_density);
    st = merge_err(st1, st2);
    if (st != BM_OK) return st;

    const uint32_t nc = desc->n_cells;
    const size_t n_bins = (size_t)desc->mx * desc->my;
    float *ux = (float *)malloc((size_t)nc * sizeof(float));
    float *uy = (float *)malloc((size_t)nc * sizeof(float));
    float *pux = (float *)malloc((size_t)nc * sizeof(float));
    float *puy = (float *)malloc((size_t)nc * sizeof(float));
    float *gx = (float *)malloc((size_t)nc * sizeof(float));
    float *gy = (float *)malloc((size_t)nc * sizeof(float));
    float *pgx = (float *)malloc((size_t)nc * sizeof(float));
    float *pgy = (float *)malloc((size_t)nc * sizeof(float));
    float *fx = (float *)malloc((size_t)nc * sizeof(float));
    float *fy = (float *)malloc((size_t)nc * sizeof(float));
    float *rho = (float *)malloc(n_bins * sizeof(float));
    float *tmp_a = (float *)malloc(n_bins * sizeof(float));
    float *tmp_b = (float *)malloc(n_bins * sizeof(float));
    float *phi = (float *)malloc(n_bins * sizeof(float));
    float *ex = (float *)malloc(n_bins * sizeof(float));
    float *ey = (float *)malloc(n_bins * sizeof(float));
    if (!ux || !uy || !pux || !puy || !gx || !gy || !pgx || !pgy || !fx ||
        !fy || !rho || !tmp_a || !tmp_b || !phi || !ex || !ey) {
        free(ux); free(uy); free(pux); free(puy); free(gx); free(gy);
        free(pgx); free(pgy); free(fx); free(fy); free(rho); free(tmp_a);
        free(tmp_b); free(phi); free(ex); free(ey);
        return BM_ERR_MEMORY;
    }

    const uint32_t nt = resolve_threads(
        params, (uint64_t)desc->n_pins * 48ull + (uint64_t)n_bins * 64ull);

    for (uint32_t i = 0u; i < nc; i++) {
        const float vx = eda_clampf(cell_x_in[i], 0.0f, desc->die_w - cell_w[i]);
        const float vy = eda_clampf(cell_y_in[i], 0.0f, desc->die_h - cell_h[i]);
        cell_x_out[i] = vx;
        cell_y_out[i] = vy;
        ux[i] = vx;
        uy[i] = vy;
    }

    double ak = 1.0;
    double lam = (double)desc->init_lambda;
    double alpha =
        (double)eda_clampf(desc->init_step, desc->min_step, desc->max_step);
    double prev_hpwl = 0.0;
    double last_energy = 0.0;

    for (uint32_t iter = 0u; iter < desc->n_iters; iter++) {
        double hpwl = 0.0, sm = 0.0;
        st = bm_eda_cpu_hpwl_range(&hd, net_ptr, pin_cell, pin_ox, pin_oy,
                                   net_weight, ux, uy, 0u, desc->n_nets, 0, gx,
                                   gy, NULL, NULL, &hpwl, &sm, nt);
        if (st != BM_OK) break;

        double energy = 0.0, ovf_a = 0.0, ovf_r = 0.0, max_r = 0.0;
        st = eda_cpu_density_core(&dd, ux, uy, cell_w, cell_h, fixed_density,
                                  rho, tmp_a, tmp_b, phi, ex, ey, fx, fy,
                                  &energy, &ovf_a, &ovf_r, &max_r, nt);
        if (st != BM_OK) break;
        last_energy = energy;

        const float fl = (float)lam;
        if (!isfinite(fl)) {
            st = BM_ERR_NONFINITE;
            break;
        }
        for (uint32_t i = 0u; i < nc; i++) {
            const float nx = gx[i] - fl * fx[i];
            const float ny = gy[i] - fl * fy[i];
            if (!isfinite(nx) || !isfinite(ny)) {
                st = BM_ERR_NONFINITE;
                break;
            }
            gx[i] = nx;
            gy[i] = ny;
        }
        if (st != BM_OK) break;

        if (iter > 0u) {
            double s2 = 0.0, y2 = 0.0;
            for (uint32_t i = 0u; i < nc; i++) {
                const double sx = (double)ux[i] - (double)pux[i];
                const double sy = (double)uy[i] - (double)puy[i];
                const double dx = (double)gx[i] - (double)pgx[i];
                const double dy = (double)gy[i] - (double)pgy[i];
                s2 += sx * sx + sy * sy;
                y2 += dx * dx + dy * dy;
            }
            const double sn = sqrt(s2), yn = sqrt(y2);
            if (sn > 0.0 && yn > 1.0e-12 * sn) {
                double ar = sn / yn;
                if (ar > 2.0 * alpha) ar = 2.0 * alpha;
                if (ar < (double)desc->min_step) ar = (double)desc->min_step;
                if (ar > (double)desc->max_step) ar = (double)desc->max_step;
                alpha = ar;
            }
        }

        const double ak_next = 0.5 * (1.0 + sqrt(1.0 + 4.0 * ak * ak));
        const double beta = (ak - 1.0) / ak_next;
        const float f_alpha = (float)alpha;
        const float f_beta = (float)beta;

        for (uint32_t i = 0u; i < nc; i++) {
            pux[i] = ux[i];
            puy[i] = uy[i];
            pgx[i] = gx[i];
            pgy[i] = gy[i];
            const float x_lim = desc->die_w - cell_w[i];
            const float y_lim = desc->die_h - cell_h[i];
            const float vx_old = cell_x_out[i];
            const float vy_old = cell_y_out[i];
            const float rx = ux[i] - f_alpha * gx[i];
            const float ry = uy[i] - f_alpha * gy[i];
            if (!isfinite(rx) || !isfinite(ry)) {
                st = BM_ERR_NONFINITE;
                break;
            }
            const float vx_new = eda_clampf(rx, 0.0f, x_lim);
            const float vy_new = eda_clampf(ry, 0.0f, y_lim);
            cell_x_out[i] = vx_new;
            cell_y_out[i] = vy_new;
            ux[i] = eda_clampf(vx_new + f_beta * (vx_new - vx_old), 0.0f, x_lim);
            uy[i] = eda_clampf(vy_new + f_beta * (vy_new - vy_old), 0.0f, y_lim);
        }
        if (st != BM_OK) break;

        ak = ak_next;
        double mu = (double)desc->lambda_mult;
        if (iter > 0u && mu > 1.0) {
            const double dhpwl = hpwl - prev_hpwl;
            if (dhpwl > 0.0) {
                double frac = dhpwl / (prev_hpwl + 1.0e-6);
                if (frac > 0.95) frac = 0.95;
                mu = pow(mu, 1.0 - frac);
            }
        }
        lam *= mu;
        if (!isfinite((float)lam)) {
            st = BM_ERR_NONFINITE;
            break;
        }
        prev_hpwl = hpwl;
    }

    // Final exact metrics at cell_x_out, cell_y_out
    if (st == BM_OK) {
        double f_hpwl = 0.0, f_sm = 0.0;
        st = bm_eda_cpu_hpwl_range(&hd, net_ptr, pin_cell, pin_ox, pin_oy,
                                   net_weight, cell_x_out, cell_y_out, 0u,
                                   desc->n_nets, 0, gx, gy, NULL, NULL, &f_hpwl,
                                   &f_sm, nt);
        if (st == BM_OK) {
            double f_e = 0.0, f_oa = 0.0, f_or = 0.0, f_mr = 0.0;
            st = eda_cpu_density_core(&dd, cell_x_out, cell_y_out, cell_w,
                                      cell_h, fixed_density, rho, tmp_a, tmp_b,
                                      phi, ex, ey, NULL, NULL, &f_e, &f_oa,
                                      &f_or, &f_mr, nt);
            if (st == BM_OK) {
                last_energy = f_e;
                metrics_out[0] = (float)f_hpwl;
                metrics_out[1] = (float)f_sm;
                metrics_out[2] = (float)f_or;
                metrics_out[3] = (float)lam;
                if (!isfinite(metrics_out[0]) || !isfinite(metrics_out[1]) ||
                    !isfinite(metrics_out[2]) || !isfinite(metrics_out[3])) {
                    st = BM_ERR_NONFINITE;
                } else if (info != NULL) {
                    info->cpu_items = (uint64_t)nc * desc->n_iters;
                    info->total_hpwl = f_hpwl;
                    info->total_smooth_wl = f_sm;
                    info->elec_energy = last_energy;
                    info->overflow_ratio = f_or;
                    pair_stats_f32(cell_x_out, cell_y_out, nc,
                                   &info->output_rms, &info->output_peak);
                }
            }
        }
    }

    free(ux); free(uy); free(pux); free(puy); free(gx); free(gy);
    free(pgx); free(pgy); free(fx); free(fy); free(rho); free(tmp_a);
    free(tmp_b); free(phi); free(ex); free(ey);
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4: Parallel Optimal Row Legalization (Abacus Quadratic Legalizer)
// ---------------------------------------------------------------------------

typedef struct eda_val_leg_job {
    const bm_eda_legalize_desc *desc;
    const uint32_t *row_ptr;
    const float *row_bounds;
    const float *cell_x_init;
    const float *cell_w;
    const float *cell_weight;
    _Atomic int err;
} eda_val_leg_job;

static void eda_val_leg_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_val_leg_job *j = (eda_val_leg_job *)ctx;
    const bm_eda_legalize_desc *d = j->desc;
    bm_status st = BM_OK;
    const uint32_t r0 = (uint32_t)(((uint64_t)d->n_rows * idx) / chunks);
    const uint32_t r1 = (uint32_t)(((uint64_t)d->n_rows * (idx + 1u)) / chunks);
    if (j->row_bounds != NULL) {
        for (uint32_t r = r0; r < r1; r++) {
            const float x0 = j->row_bounds[2u * r];
            const float x1 = j->row_bounds[2u * r + 1u];
            if (!isfinite(x0) || !isfinite(x1)) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
            if (x1 <= x0) st = merge_err(st, BM_ERR_RANGE);
        }
    }
    const uint32_t c0 = (uint32_t)(((uint64_t)d->n_cells * idx) / chunks);
    const uint32_t c1 = (uint32_t)(((uint64_t)d->n_cells * (idx + 1u)) / chunks);
    for (uint32_t i = c0; i < c1; i++) {
        const float x = j->cell_x_init[i];
        const float w = j->cell_w[i];
        if (!isfinite(x) || !isfinite(w)) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
        if (w <= 0.0f) st = merge_err(st, BM_ERR_RANGE);
    }
    if (j->cell_weight != NULL) {
        for (uint32_t i = c0; i < c1; i++) {
            const float wt = j->cell_weight[i];
            if (!isfinite(wt)) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
            if (wt <= 0.0f) st = merge_err(st, BM_ERR_RANGE);
        }
    }
    if (idx == 0u &&
        (j->row_ptr[0] != 0u || j->row_ptr[d->n_rows] != d->n_cells)) {
        st = merge_err(st, BM_ERR_RANGE);
    }
    for (uint32_t r = r0; r < r1; r++) {
        if (j->row_ptr[r] > j->row_ptr[r + 1u]) st = merge_err(st, BM_ERR_RANGE);
    }
    if (st != BM_OK) atomic_record_err(&j->err, st);
}

HIDDEN bm_status bm_eda_validate_legalize(const bm_eda_legalize_desc *desc,
                                          const uint32_t *row_ptr,
                                          const float *row_bounds,
                                          const float *cell_x_init,
                                          const float *cell_w,
                                          const float *cell_weight)
{
    eda_val_leg_job job = {desc,        row_ptr, row_bounds, cell_x_init,
                           cell_w,      cell_weight, 0};
    atomic_init(&job.err, BM_OK);
    uint32_t nt = 1u;
    if (desc->n_cells >= 16384u) {
        nt = resolve_threads(NULL, (uint64_t)desc->n_cells * 16ull);
    }
    if (nt <= 1u) {
        eda_val_leg_worker(&job, 0u, 1u);
    } else {
        bm_pool_run(eda_val_leg_worker, &job, nt, nt);
    }
    return (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
}

typedef struct eda_abacus_cl {
    uint32_t first;
    uint32_t last;
    double e;
    double q;
    double w;
    double x;
} eda_abacus_cl;

static bm_status eda_legalize_one_row(uint32_t c0, uint32_t c1, double r_xmin,
                                      double r_xmax, double sw,
                                      const float *x_init, const float *cw,
                                      const float *cwt, float *x_out,
                                      double *l1_acc, double *quad_acc,
                                      double *max_d_acc)
{
    const uint32_t m = c1 - c0;
    if (m == 0u) return BM_OK;
    const double row_cap = r_xmax - r_xmin;

    double w_tot = 0.0;
    for (uint32_t k = 0u; k < m; k++) w_tot += (double)cw[c0 + k];
    if (w_tot > row_cap) return BM_ERR_RANGE;

    eda_abacus_cl st_buf[256];
    eda_abacus_cl *cl =
        m <= 256u ? st_buf : (eda_abacus_cl *)eda_tls_get((size_t)m * sizeof *cl);
    if (cl == NULL) return BM_ERR_MEMORY;

    uint32_t sp = 0u;
    if (sw == 0.0) {
        // Exact continuous Abacus via weighted PAVA + box clamp.
        double pref = 0.0;
        for (uint32_t k = 0u; k < m; k++) {
            const uint32_t i = c0 + k;
            const double wt = cwt ? (double)cwt[i] : 1.0;
            const double zi = (double)x_init[i] - pref;
            cl[sp].first = k;
            cl[sp].last = k;
            cl[sp].e = wt;
            cl[sp].q = wt * zi;
            cl[sp].w = (double)cw[i];
            cl[sp].x = zi;
            if (!isfinite(cl[sp].q) || !isfinite(cl[sp].x)) {
                return BM_ERR_NONFINITE;
            }
            sp++;
            while (sp >= 2u && cl[sp - 2u].x > cl[sp - 1u].x) {
                cl[sp - 2u].last = cl[sp - 1u].last;
                cl[sp - 2u].e += cl[sp - 1u].e;
                cl[sp - 2u].q += cl[sp - 1u].q;
                cl[sp - 2u].w += cl[sp - 1u].w;
                cl[sp - 2u].x = cl[sp - 2u].q / cl[sp - 2u].e;
                if (!isfinite(cl[sp - 2u].x)) return BM_ERR_NONFINITE;
                sp--;
            }
            pref += (double)cw[i];
        }
        const double y_hi = r_xmax - w_tot;
        double pref_out = 0.0;
        for (uint32_t c = 0u; c < sp; c++) {
            double yc = cl[c].x;
            if (yc < r_xmin) yc = r_xmin;
            if (yc > y_hi) yc = y_hi;
            for (uint32_t k = cl[c].first; k <= cl[c].last; k++) {
                const uint32_t i = c0 + k;
                float xf = (float)(yc + pref_out);
                if (xf < (float)r_xmin) xf = (float)r_xmin;
                const float hi_f = (float)(r_xmax - (double)cw[i]);
                if (xf > hi_f) xf = hi_f;
                x_out[i] = xf;
                pref_out += (double)cw[i];
            }
        }
    } else {
        // Site-grid snapped Abacus cluster merging.
        for (uint32_t k = 0u; k < m; k++) {
            const uint32_t i = c0 + k;
            const double wt = cwt ? (double)cwt[i] : 1.0;
            const double wi = (double)cw[i];
            const double hi_site =
                r_xmin + floor((r_xmax - r_xmin - wi) / sw) * sw;
            double xc =
                r_xmin + floor(((double)x_init[i] - r_xmin) / sw + 0.5) * sw;
            if (xc < r_xmin) xc = r_xmin;
            if (xc > hi_site) xc = hi_site;
            cl[sp].first = k;
            cl[sp].last = k;
            cl[sp].e = wt;
            cl[sp].q = wt * (double)x_init[i];
            cl[sp].w = wi;
            cl[sp].x = xc;
            if (!isfinite(cl[sp].q) || !isfinite(xc)) return BM_ERR_NONFINITE;
            sp++;
            while (sp >= 2u && cl[sp - 2u].x + cl[sp - 2u].w > cl[sp - 1u].x) {
                const double w_prev = cl[sp - 2u].w;
                cl[sp - 2u].last = cl[sp - 1u].last;
                cl[sp - 2u].e += cl[sp - 1u].e;
                cl[sp - 2u].q += cl[sp - 1u].q - cl[sp - 1u].e * w_prev;
                cl[sp - 2u].w += cl[sp - 1u].w;
                const double opt = cl[sp - 2u].q / cl[sp - 2u].e;
                if (!isfinite(opt)) return BM_ERR_NONFINITE;
                const double hi_c =
                    r_xmin +
                    floor((r_xmax - r_xmin - cl[sp - 2u].w) / sw) * sw;
                double xs = r_xmin + floor((opt - r_xmin) / sw + 0.5) * sw;
                if (xs < r_xmin) xs = r_xmin;
                if (xs > hi_c) xs = hi_c;
                cl[sp - 2u].x = xs;
                sp--;
            }
        }
        for (uint32_t c = 0u; c < sp; c++) {
            double off = 0.0;
            for (uint32_t k = cl[c].first; k <= cl[c].last; k++) {
                const uint32_t i = c0 + k;
                float xf = (float)(cl[c].x + off);
                if (xf < (float)r_xmin) xf = (float)r_xmin;
                const float hi_f = (float)(r_xmax - (double)cw[i]);
                if (xf > hi_f) xf = hi_f;
                x_out[i] = xf;
                off += (double)cw[i];
            }
        }
    }

    // Enforce exact float32 zero-overlap & boundary invariants (guards 1-ULP
    // float32 tie rounding without drifting from optimal coordinates).
    const float xmin_f = (float)r_xmin;
    const float xmax_f = (float)r_xmax;
    for (uint32_t k = 1u; k < m; k++) {
        const float prev_end = x_out[c0 + k - 1u] + cw[c0 + k - 1u];
        if (x_out[c0 + k] < prev_end) x_out[c0 + k] = prev_end;
    }
    if (x_out[c0 + m - 1u] + cw[c0 + m - 1u] > xmax_f) {
        float lim = xmax_f - cw[c0 + m - 1u];
        while (lim + cw[c0 + m - 1u] > xmax_f && lim > xmin_f) {
            lim = nextafterf(lim, -FLT_MAX);
        }
        x_out[c0 + m - 1u] = lim;
        for (uint32_t k = m - 1u; k > 0u; k--) {
            const uint32_t idx = c0 + k - 1u;
            if (x_out[idx] + cw[idx] > x_out[idx + 1u]) {
                float p = x_out[idx + 1u] - cw[idx];
                while (p + cw[idx] > x_out[idx + 1u] && p > xmin_f) {
                    p = nextafterf(p, -FLT_MAX);
                }
                x_out[idx] = p < xmin_f ? xmin_f : p;
            }
        }
    }

    double l1 = 0.0, quad = 0.0, md = 0.0;
    for (uint32_t k = 0u; k < m; k++) {
        const uint32_t i = c0 + k;
        const double d = fabs((double)x_out[i] - (double)x_init[i]);
        const double wt = cwt ? (double)cwt[i] : 1.0;
        l1 += d;
        quad += wt * d * d;
        if (d > md) md = d;
    }
    *l1_acc += l1;
    *quad_acc += quad;
    if (md > *max_d_acc) *max_d_acc = md;

    return BM_OK;
}

typedef struct eda_leg_job {
    const bm_eda_legalize_desc *desc;
    const uint32_t *row_ptr;
    const float *row_bounds;
    const float *x_init;
    const float *cw;
    const float *cwt;
    float *x_out;
    uint32_t row_lo;
    uint32_t row_hi;
    int validate_range;
    double part_l1[BM_POOL_MAX_CHUNKS];
    double part_quad[BM_POOL_MAX_CHUNKS];
    double part_max[BM_POOL_MAX_CHUNKS];
    _Atomic int err;
} eda_leg_job;

static void eda_leg_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_leg_job *j = (eda_leg_job *)ctx;
    const uint32_t span = j->row_hi - j->row_lo;
    const uint32_t lo = j->row_lo + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t hi =
        j->row_lo + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    double l1 = 0.0, quad = 0.0, md = 0.0;
    for (uint32_t r = lo; r < hi; r++) {
        const uint32_t c0 = j->row_ptr[r], c1 = j->row_ptr[r + 1u];
        if (j->validate_range) {
            bm_status vst = BM_OK;
            if (j->row_bounds != NULL) {
                const float bx0 = j->row_bounds[2u * r];
                const float bx1 = j->row_bounds[2u * r + 1u];
                if (!isfinite(bx0) || !isfinite(bx1)) {
                    atomic_record_err(&j->err, BM_ERR_NONFINITE);
                    continue;
                }
                if (bx1 <= bx0) vst = merge_err(vst, BM_ERR_RANGE);
            }
            for (uint32_t i = c0; i < c1; i++) {
                const float x = j->x_init[i], w = j->cw[i];
                if (!isfinite(x) || !isfinite(w)) {
                    vst = BM_ERR_NONFINITE;
                    break;
                }
                if (w <= 0.0f) vst = merge_err(vst, BM_ERR_RANGE);
                if (j->cwt != NULL) {
                    const float wt = j->cwt[i];
                    if (!isfinite(wt)) {
                        vst = BM_ERR_NONFINITE;
                        break;
                    }
                    if (wt <= 0.0f) vst = merge_err(vst, BM_ERR_RANGE);
                }
            }
            if (vst != BM_OK) {
                atomic_record_err(&j->err, vst);
                continue;
            }
        }
        const double r_xmin =
            j->row_bounds ? (double)j->row_bounds[2u * r] : (double)j->desc->x_min;
        const double r_xmax = j->row_bounds ? (double)j->row_bounds[2u * r + 1u]
                                            : (double)j->desc->x_max;
        bm_status st = eda_legalize_one_row(
            c0, c1, r_xmin, r_xmax, (double)j->desc->site_width, j->x_init,
            j->cw, j->cwt, j->x_out, &l1, &quad, &md);
        if (st != BM_OK) atomic_record_err(&j->err, st);
    }
    j->part_l1[idx] = l1;
    j->part_quad[idx] = quad;
    j->part_max[idx] = md;
}

HIDDEN bm_status bm_eda_cpu_legalize_range(
    const bm_eda_legalize_desc *desc, const uint32_t *row_ptr,
    const float *row_bounds, const float *cell_x_init, const float *cell_w,
    const float *cell_weight, uint32_t row_lo, uint32_t row_hi,
    int validate_range, float *cell_x_out, double *l1_out, double *quad_out,
    double *max_out, uint32_t threads)
{
    if (row_lo >= row_hi) {
        *l1_out = 0.0;
        *quad_out = 0.0;
        *max_out = 0.0;
        return BM_OK;
    }
    eda_leg_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.row_ptr = row_ptr;
    job.row_bounds = row_bounds;
    job.x_init = cell_x_init;
    job.cw = cell_w;
    job.cwt = cell_weight;
    job.x_out = cell_x_out;
    job.row_lo = row_lo;
    job.row_hi = row_hi;
    job.validate_range = validate_range;
    atomic_init(&job.err, BM_OK);

    const uint32_t span = row_hi - row_lo;
    uint32_t nt = threads < 1u ? 1u : threads;
    if (nt > span) nt = span;
    if (nt > BM_EDA_MAX_THREADS) nt = BM_EDA_MAX_THREADS;
    uint32_t chunks = nt;
    if (span >= nt * 2u && nt > 1u) {
        chunks = nt * 2u;
        if (chunks > BM_POOL_MAX_CHUNKS) chunks = BM_POOL_MAX_CHUNKS;
        if (chunks > span) chunks = span;
    }
    bm_pool_run(eda_leg_worker, &job, nt, chunks);

    bm_status st =
        (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
    if (st != BM_OK) return st;
    double l1 = 0.0, quad = 0.0, md = 0.0;
    for (uint32_t c = 0u; c < chunks; c++) {
        l1 += job.part_l1[c];
        quad += job.part_quad[c];
        if (job.part_max[c] > md) md = job.part_max[c];
    }
    *l1_out = l1;
    *quad_out = quad;
    *max_out = md;
    return BM_OK;
}

bm_status bm_cpu_eda_legalize_rows_f32(
    const bm_eda_legalize_desc *desc, const uint32_t *row_ptr,
    const float *row_bounds, const float *cell_x_init, const float *cell_w,
    const float *cell_weight, float *cell_x_out, float *totals_out,
    const bm_eda_params *params, bm_eda_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || row_ptr == NULL || cell_x_init == NULL ||
        cell_w == NULL || cell_x_out == NULL || totals_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_params_check(params);
    if (st != BM_OK) return st;
    st = bm_eda_legalize_desc_check(desc);
    if (st != BM_OK) return st;

    const size_t nc_b = (size_t)desc->n_cells * sizeof(float);
    const eda_ptr_range outs[2] = {{cell_x_out, nc_b},
                                   {totals_out, 3u * sizeof(float)}};
    const eda_ptr_range ins[5] = {
        {row_ptr, ((size_t)desc->n_rows + 1u) * sizeof(uint32_t)},
        {row_bounds,
         row_bounds ? (size_t)desc->n_rows * 2u * sizeof(float) : 0u},
        {cell_x_init, nc_b},
        {cell_w, nc_b},
        {cell_weight, cell_weight ? nc_b : 0u}};
    if (check_ptr_overlaps(outs, 2u, ins, 5u)) return BM_ERR_ARG;

    st = bm_eda_validate_legalize(desc, row_ptr, row_bounds, cell_x_init,
                                  cell_w, cell_weight);
    if (st != BM_OK) return st;

    const uint32_t nt =
        resolve_threads(params, (uint64_t)desc->n_cells * 32ull);
    double l1 = 0.0, quad = 0.0, md = 0.0;
    st = bm_eda_cpu_legalize_range(desc, row_ptr, row_bounds, cell_x_init,
                                   cell_w, cell_weight, 0u, desc->n_rows, 0,
                                   cell_x_out, &l1, &quad, &md, nt);
    if (st != BM_OK) return st;
    totals_out[0] = (float)l1;
    totals_out[1] = (float)quad;
    totals_out[2] = (float)md;
    if (!isfinite(totals_out[0]) || !isfinite(totals_out[1]) ||
        !isfinite(totals_out[2])) {
        return BM_ERR_NONFINITE;
    }
    if (info != NULL) {
        info->cpu_items = desc->n_rows;
        info->total_disp = l1;
        info->max_disp = md;
        vec_stats_f32(cell_x_out, desc->n_cells, &info->output_rms,
                      &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 5: Levelized Multi-Corner Static Timing Analysis (STA)
// ---------------------------------------------------------------------------

typedef struct eda_val_sta_job {
    const bm_eda_sta_desc *desc;
    const uint32_t *level_ptr;
    const uint32_t *level_pins;
    const uint32_t *in_ptr;
    const uint32_t *in_src;
    const uint32_t *out_ptr;
    const uint32_t *out_dst;
    const uint32_t *out_eid;
    const bm_eda_sta_arc *arcs;
    const bm_eda_sta_corner *corners;
    const float *pin_slew;
    const float *pi_arr_late;
    const float *pi_arr_early;
    const float *po_req_offset;
    const float *po_hold_offset;
    _Atomic uint32_t *pin_lvl;
    _Atomic int err;
} eda_val_sta_job;

static void eda_val_sta_p1_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_val_sta_job *j = (eda_val_sta_job *)ctx;
    const bm_eda_sta_desc *d = j->desc;
    bm_status st = BM_OK;
    const uint32_t e0 = (uint32_t)(((uint64_t)d->n_edges * idx) / chunks);
    const uint32_t e1 =
        (uint32_t)(((uint64_t)d->n_edges * (idx + 1u)) / chunks);
    for (uint32_t e = e0; e < e1; e++) {
        const bm_eda_sta_arc *a = &j->arcs[e];
        if (!isfinite(a->d0) || !isfinite(a->k_slew) || !isfinite(a->k_cap) ||
            !isfinite(a->c_load) || !isfinite(a->r_drv) ||
            !isfinite(a->c_wire) || !isfinite(a->rc_pi) ||
            !isfinite(a->early_ratio)) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
        if (a->d0 < 0.0f || a->k_slew < 0.0f || a->k_cap < 0.0f ||
            a->c_load < 0.0f || a->r_drv < 0.0f || a->c_wire < 0.0f ||
            a->rc_pi < 0.0f || a->early_ratio <= 0.0f ||
            a->early_ratio > 1.0f) {
            st = merge_err(st, BM_ERR_RANGE);
        }
    }
    if (idx == 0u) {
        for (uint32_t s = 0u; s < d->n_corners; s++) {
            const bm_eda_sta_corner *c = &j->corners[s];
            if (!isfinite(c->delay_scale_late) ||
                !isfinite(c->delay_scale_early) ||
                !isfinite(c->rc_scale_late) || !isfinite(c->rc_scale_early) ||
                !isfinite(c->slew_scale) || !isfinite(c->clock_period) ||
                !isfinite(c->setup_margin) || !isfinite(c->hold_margin)) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
            if (c->delay_scale_late <= 0.0f || c->delay_scale_early <= 0.0f ||
                c->delay_scale_early > c->delay_scale_late ||
                c->rc_scale_late <= 0.0f || c->rc_scale_early <= 0.0f ||
                c->rc_scale_early > c->rc_scale_late || c->slew_scale <= 0.0f ||
                c->clock_period <= 0.0f || c->setup_margin < 0.0f ||
                c->hold_margin < 0.0f) {
                st = merge_err(st, BM_ERR_RANGE);
            }
        }
        if (j->level_ptr[0] != 0u || j->level_ptr[d->n_levels] != d->n_pins ||
            j->in_ptr[0] != 0u || j->in_ptr[d->n_pins] != d->n_edges ||
            j->out_ptr[0] != 0u || j->out_ptr[d->n_pins] != d->n_edges) {
            st = merge_err(st, BM_ERR_RANGE);
        }
        for (uint32_t l = 0u; l < d->n_levels; l++) {
            if (j->level_ptr[l] > j->level_ptr[l + 1u]) {
                st = merge_err(st, BM_ERR_RANGE);
            }
        }
    }
    const uint32_t v0 = (uint32_t)(((uint64_t)d->n_pins * idx) / chunks);
    const uint32_t v1 =
        (uint32_t)(((uint64_t)d->n_pins * (idx + 1u)) / chunks);
    for (uint32_t v = v0; v < v1; v++) {
        atomic_store_explicit(&j->pin_lvl[v], 0xFFFFFFFFu,
                              memory_order_relaxed);
        if (j->in_ptr[v] > j->in_ptr[v + 1u] ||
            j->out_ptr[v] > j->out_ptr[v + 1u]) {
            st = merge_err(st, BM_ERR_RANGE);
        }
    }
    if (j->pin_slew != NULL) {
        for (uint32_t v = v0; v < v1; v++) {
            if (!isfinite(j->pin_slew[v])) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
            if (j->pin_slew[v] < 0.0f) st = merge_err(st, BM_ERR_RANGE);
        }
    }
    if (j->pi_arr_late != NULL) {
        for (uint32_t v = v0; v < v1; v++) {
            if (!isfinite(j->pi_arr_late[v])) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
        }
    }
    if (j->pi_arr_early != NULL) {
        for (uint32_t v = v0; v < v1; v++) {
            if (!isfinite(j->pi_arr_early[v])) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
        }
    }
    if (j->po_req_offset != NULL) {
        for (uint32_t v = v0; v < v1; v++) {
            if (!isfinite(j->po_req_offset[v])) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
        }
    }
    if (j->po_hold_offset != NULL) {
        for (uint32_t v = v0; v < v1; v++) {
            if (!isfinite(j->po_hold_offset[v])) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
        }
    }
    if (st != BM_OK) atomic_record_err(&j->err, st);
}

static void eda_val_sta_p2_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_val_sta_job *j = (eda_val_sta_job *)ctx;
    const bm_eda_sta_desc *d = j->desc;
    const uint32_t k0 = (uint32_t)(((uint64_t)d->n_pins * idx) / chunks);
    const uint32_t k1 =
        (uint32_t)(((uint64_t)d->n_pins * (idx + 1u)) / chunks);
    uint32_t cur_l = 0u;
    if (k0 < k1) {
        uint32_t lo = 0u, hi = d->n_levels - 1u;
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1u;
            if (j->level_ptr[mid + 1u] <= k0) lo = mid + 1u;
            else hi = mid;
        }
        cur_l = lo;
    }
    for (uint32_t k = k0; k < k1; k++) {
        while (cur_l + 1u < d->n_levels && j->level_ptr[cur_l + 1u] <= k) {
            cur_l++;
        }
        const uint32_t v = j->level_pins[k];
        if (v >= d->n_pins ||
            atomic_exchange_explicit(&j->pin_lvl[v], cur_l,
                                     memory_order_relaxed) != 0xFFFFFFFFu) {
            atomic_record_err(&j->err, BM_ERR_RANGE);
            return;
        }
    }
}

static void eda_val_sta_p3_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_val_sta_job *j = (eda_val_sta_job *)ctx;
    const bm_eda_sta_desc *d = j->desc;
    const uint32_t v0 = (uint32_t)(((uint64_t)d->n_pins * idx) / chunks);
    const uint32_t v1 =
        (uint32_t)(((uint64_t)d->n_pins * (idx + 1u)) / chunks);
    for (uint32_t v = v0; v < v1; v++) {
        const uint32_t lv =
            atomic_load_explicit(&j->pin_lvl[v], memory_order_relaxed);
        if (lv == 0xFFFFFFFFu) {
            atomic_record_err(&j->err, BM_ERR_RANGE);
            return;
        }
        for (uint32_t e = j->in_ptr[v]; e < j->in_ptr[v + 1u]; e++) {
            const uint32_t u = j->in_src[e];
            if (u >= d->n_pins ||
                atomic_load_explicit(&j->pin_lvl[u], memory_order_relaxed) >=
                    lv) {
                atomic_record_err(&j->err, BM_ERR_RANGE);
                return;
            }
        }
        for (uint32_t idx_o = j->out_ptr[v]; idx_o < j->out_ptr[v + 1u];
             idx_o++) {
            const uint32_t dst = j->out_dst[idx_o];
            const uint32_t e = j->out_eid[idx_o];
            if (dst >= d->n_pins || e >= d->n_edges || j->in_src[e] != v ||
                lv >= atomic_load_explicit(&j->pin_lvl[dst],
                                           memory_order_relaxed)) {
                atomic_record_err(&j->err, BM_ERR_RANGE);
                return;
            }
        }
    }
}

HIDDEN bm_status bm_eda_validate_sta(
    const bm_eda_sta_desc *desc, const uint32_t *level_ptr,
    const uint32_t *level_pins, const uint32_t *in_ptr, const uint32_t *in_src,
    const uint32_t *out_ptr, const uint32_t *out_dst, const uint32_t *out_eid,
    const bm_eda_sta_arc *arcs, const bm_eda_sta_corner *corners,
    const float *pin_slew, const float *pi_arr_late, const float *pi_arr_early,
    const float *po_req_offset, const float *po_hold_offset)
{
    _Atomic uint32_t *pin_lvl = (_Atomic uint32_t *)eda_tls_get(
        (size_t)desc->n_pins * sizeof(_Atomic uint32_t));
    if (pin_lvl == NULL) return BM_ERR_MEMORY;

    eda_val_sta_job job = {desc,       level_ptr,     level_pins,
                           in_ptr,     in_src,        out_ptr,
                           out_dst,    out_eid,       arcs,
                           corners,    pin_slew,      pi_arr_late,
                           pi_arr_early, po_req_offset, po_hold_offset,
                           pin_lvl,    0};
    atomic_init(&job.err, BM_OK);
    uint32_t nt = 1u;
    if (desc->n_pins >= 16384u || desc->n_edges >= 32768u) {
        nt = resolve_threads(NULL, ((uint64_t)desc->n_pins + desc->n_edges) *
                                       16ull);
    }
    if (nt <= 1u) {
        eda_val_sta_p1_worker(&job, 0u, 1u);
    } else {
        bm_pool_run(eda_val_sta_p1_worker, &job, nt, nt);
    }
    bm_status st =
        (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
    if (st != BM_OK) return st;

    if (nt <= 1u) {
        eda_val_sta_p2_worker(&job, 0u, 1u);
    } else {
        bm_pool_run(eda_val_sta_p2_worker, &job, nt, nt);
    }
    st = (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
    if (st != BM_OK) return st;

    if (nt <= 1u) {
        eda_val_sta_p3_worker(&job, 0u, 1u);
    } else {
        bm_pool_run(eda_val_sta_p3_worker, &job, nt, nt);
    }
    return (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
}

typedef struct eda_sta_lvl_job {
    const bm_eda_sta_desc *desc;
    const uint32_t *level_ptr;
    const uint32_t *level_pins;
    const uint32_t *in_ptr;
    const uint32_t *in_src;
    const uint32_t *out_ptr;
    const uint32_t *out_dst;
    const uint32_t *out_eid;
    const bm_eda_sta_arc *arcs;
    const float *pin_slew;
    const float *pi_arr_late;
    const float *pi_arr_early;
    const float *po_req_offset;
    const float *po_hold_offset;
    float *al4;
    float *ae4;
    float *rl4;
    float *re4;
    float *al_out[4];
    float *ae_out[4];
    float *rl_out[4];
    float *re_out[4];
    float *ss_out[4];
    float *sh_out[4];
    float32x4_t v_dsl, v_dse, v_rcl, v_rce, v_sl, v_rbase, v_hbase;
    uint32_t nc;
    uint32_t k0;
    uint32_t k1;
    double part_min_ss[BM_POOL_MAX_CHUNKS][4];
    double part_tns_s[BM_POOL_MAX_CHUNKS][4];
    double part_min_sh[BM_POOL_MAX_CHUNKS][4];
    double part_tns_h[BM_POOL_MAX_CHUNKS][4];
    _Atomic int err;
} eda_sta_lvl_job;

static void eda_sta_fwd_lvl_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_sta_lvl_job *j = (eda_sta_lvl_job *)ctx;
    const uint32_t span = j->k1 - j->k0;
    const uint32_t lo = j->k0 + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t hi =
        j->k0 + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    const uint32_t nc = j->nc;
    const float32x4_t v_dsl = j->v_dsl, v_dse = j->v_dse;
    const float32x4_t v_rcl = j->v_rcl, v_rce = j->v_rce, v_sl = j->v_sl;
    float *al4 = j->al4, *ae4 = j->ae4;
    const int has_al = j->al_out[0] != NULL;
    const int has_ae = j->ae_out[0] != NULL;

    for (uint32_t k = lo; k < hi; k++) {
        const uint32_t v = j->level_pins[k];
        const uint32_t e0 = j->in_ptr[v], e1 = j->in_ptr[v + 1u];
        float32x4_t vmax, vmin;
        if (e0 == e1) {
            vmax = vdupq_n_f32(j->pi_arr_late ? j->pi_arr_late[v] : 0.0f);
            vmin = vdupq_n_f32(j->pi_arr_early ? j->pi_arr_early[v] : 0.0f);
        } else {
            vmax = vdupq_n_f32(-FLT_MAX);
            vmin = vdupq_n_f32(FLT_MAX);
            for (uint32_t e = e0; e < e1; e++) {
                const uint32_t u = j->in_src[e];
                const bm_eda_sta_arc *a = &j->arcs[e];
                const float su = j->pin_slew ? j->pin_slew[u] : 0.0f;
                const float dw = fmaf(a->r_drv, a->c_wire, a->rc_pi);
                const float dg0 = fmaf(a->k_cap, a->c_load, a->d0);
                const float32x4_t v_dg = vfmaq_f32(
                    vdupq_n_f32(dg0), vdupq_n_f32(a->k_slew * su), v_sl);
                const float32x4_t v_dw = vdupq_n_f32(dw);
                const float32x4_t v_dmax =
                    vfmaq_f32(vmulq_f32(v_dsl, v_dg), v_rcl, v_dw);
                const float32x4_t v_dmin =
                    vmulq_f32(vdupq_n_f32(a->early_ratio),
                              vfmaq_f32(vmulq_f32(v_dse, v_dg), v_rce, v_dw));
                const float32x4_t vu_l = vld1q_f32(al4 + (size_t)u * 4u);
                const float32x4_t vu_e = vld1q_f32(ae4 + (size_t)u * 4u);
                vmax = vmaxq_f32(vmax, vaddq_f32(vu_l, v_dmax));
                vmin = vminq_f32(vmin, vaddq_f32(vu_e, v_dmin));
            }
        }
        vst1q_f32(al4 + (size_t)v * 4u, vmax);
        vst1q_f32(ae4 + (size_t)v * 4u, vmin);
        if (has_al || has_ae) {
            float oa[4], oe[4];
            vst1q_f32(oa, vmax);
            vst1q_f32(oe, vmin);
            for (uint32_t c = 0u; c < nc; c++) {
                if (has_al) j->al_out[c][v] = oa[c];
                if (has_ae) j->ae_out[c][v] = oe[c];
            }
        }
    }
}

static void eda_sta_bwd_lvl_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_sta_lvl_job *j = (eda_sta_lvl_job *)ctx;
    const uint32_t span = j->k1 - j->k0;
    const uint32_t lo = j->k0 + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t hi =
        j->k0 + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    const uint32_t nc = j->nc;
    const float32x4_t v_dsl = j->v_dsl, v_dse = j->v_dse;
    const float32x4_t v_rcl = j->v_rcl, v_rce = j->v_rce, v_sl = j->v_sl;
    const float32x4_t v_rbase = j->v_rbase, v_hbase = j->v_hbase;
    const float *al4 = j->al4, *ae4 = j->ae4;
    float *rl4 = j->rl4, *re4 = j->re4;
    const int has_rl = j->rl_out[0] != NULL;
    const int has_re = j->re_out[0] != NULL;
    double *mss = j->part_min_ss[idx], *ts = j->part_tns_s[idx];
    double *msh = j->part_min_sh[idx], *th = j->part_tns_h[idx];

    for (uint32_t k = lo; k < hi; k++) {
        const uint32_t u = j->level_pins[k];
        const uint32_t o0 = j->out_ptr[u], o1 = j->out_ptr[u + 1u];
        float32x4_t vrl, vre;
        if (o0 == o1) {
            const float ro = j->po_req_offset ? j->po_req_offset[u] : 0.0f;
            const float ho = j->po_hold_offset ? j->po_hold_offset[u] : 0.0f;
            vrl = vsubq_f32(v_rbase, vdupq_n_f32(ro));
            vre = vaddq_f32(v_hbase, vdupq_n_f32(ho));
        } else {
            const float su = j->pin_slew ? j->pin_slew[u] : 0.0f;
            vrl = vdupq_n_f32(FLT_MAX);
            vre = vdupq_n_f32(-FLT_MAX);
            for (uint32_t i = o0; i < o1; i++) {
                const uint32_t v = j->out_dst[i];
                const bm_eda_sta_arc *a = &j->arcs[j->out_eid[i]];
                const float dw = fmaf(a->r_drv, a->c_wire, a->rc_pi);
                const float dg0 = fmaf(a->k_cap, a->c_load, a->d0);
                const float32x4_t v_dg = vfmaq_f32(
                    vdupq_n_f32(dg0), vdupq_n_f32(a->k_slew * su), v_sl);
                const float32x4_t v_dw = vdupq_n_f32(dw);
                const float32x4_t v_dmax =
                    vfmaq_f32(vmulq_f32(v_dsl, v_dg), v_rcl, v_dw);
                const float32x4_t v_dmin =
                    vmulq_f32(vdupq_n_f32(a->early_ratio),
                              vfmaq_f32(vmulq_f32(v_dse, v_dg), v_rce, v_dw));
                const float32x4_t vv_l = vld1q_f32(rl4 + (size_t)v * 4u);
                const float32x4_t vv_e = vld1q_f32(re4 + (size_t)v * 4u);
                vrl = vminq_f32(vrl, vsubq_f32(vv_l, v_dmax));
                vre = vmaxq_f32(vre, vsubq_f32(vv_e, v_dmin));
            }
        }
        vst1q_f32(rl4 + (size_t)u * 4u, vrl);
        vst1q_f32(re4 + (size_t)u * 4u, vre);
        const float32x4_t vss = vsubq_f32(vrl, vld1q_f32(al4 + (size_t)u * 4u));
        const float32x4_t vsh = vsubq_f32(vld1q_f32(ae4 + (size_t)u * 4u), vre);
        float oss[4], osh[4];
        vst1q_f32(oss, vss);
        vst1q_f32(osh, vsh);
        if (has_rl || has_re) {
            float orl[4], ore[4];
            vst1q_f32(orl, vrl);
            vst1q_f32(ore, vre);
            for (uint32_t c = 0u; c < nc; c++) {
                if (has_rl) j->rl_out[c][u] = orl[c];
                if (has_re) j->re_out[c][u] = ore[c];
            }
        }
        for (uint32_t c = 0u; c < nc; c++) {
            const float s_set = oss[c], s_hld = osh[c];
            if (!isfinite(s_set) || !isfinite(s_hld)) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
            }
            j->ss_out[c][u] = s_set;
            j->sh_out[c][u] = s_hld;
            if ((double)s_set < mss[c]) mss[c] = (double)s_set;
            if (s_set < 0.0f) ts[c] += (double)s_set;
            if ((double)s_hld < msh[c]) msh[c] = (double)s_hld;
            if (s_hld < 0.0f) th[c] += (double)s_hld;
        }
    }
}

typedef struct eda_sta_job {
    const bm_eda_sta_desc *desc;
    const uint32_t *level_ptr;
    const uint32_t *level_pins;
    const uint32_t *in_ptr;
    const uint32_t *in_src;
    const uint32_t *out_ptr;
    const uint32_t *out_dst;
    const uint32_t *out_eid;
    const bm_eda_sta_arc *arcs;
    const bm_eda_sta_corner *corners;
    const float *pin_slew;
    const float *pi_arr_late;
    const float *pi_arr_early;
    const float *po_req_offset;
    const float *po_hold_offset;
    float *arr_late;
    float *arr_early;
    float *req_late;
    float *req_early;
    float *slack_setup;
    float *slack_hold;
    float *corner_metrics;
    uint32_t c_lo;
    uint32_t c_hi;
    _Atomic int err;
} eda_sta_job;

static void eda_sta_init_batch(eda_sta_lvl_job *lj, const eda_sta_job *j,
                               uint32_t s0, uint32_t nc, float *slab)
{
    const uint32_t np = j->desc->n_pins;
    lj->desc = j->desc;
    lj->level_ptr = j->level_ptr;
    lj->level_pins = j->level_pins;
    lj->in_ptr = j->in_ptr;
    lj->in_src = j->in_src;
    lj->out_ptr = j->out_ptr;
    lj->out_dst = j->out_dst;
    lj->out_eid = j->out_eid;
    lj->arcs = j->arcs;
    lj->pin_slew = j->pin_slew;
    lj->pi_arr_late = j->pi_arr_late;
    lj->pi_arr_early = j->pi_arr_early;
    lj->po_req_offset = j->po_req_offset;
    lj->po_hold_offset = j->po_hold_offset;
    lj->al4 = slab;
    lj->ae4 = slab + (size_t)np * 4u;
    lj->rl4 = slab + (size_t)np * 8u;
    lj->re4 = slab + (size_t)np * 12u;
    lj->nc = nc;
    atomic_init(&lj->err, BM_OK);

    float ds_l_a[4], ds_e_a[4], rc_l_a[4], rc_e_a[4], sl_a[4];
    float rb_a[4], hb_a[4];
    for (uint32_t k = 0u; k < 4u; k++) {
        const uint32_t cs = s0 + (k < nc ? k : (nc - 1u));
        const bm_eda_sta_corner *c = &j->corners[cs];
        ds_l_a[k] = c->delay_scale_late;
        ds_e_a[k] = c->delay_scale_early;
        rc_l_a[k] = c->rc_scale_late;
        rc_e_a[k] = c->rc_scale_early;
        sl_a[k] = c->slew_scale;
        rb_a[k] = c->clock_period - c->setup_margin;
        hb_a[k] = c->hold_margin;
        const size_t off = (size_t)cs * np;
        lj->al_out[k] = j->arr_late ? (j->arr_late + off) : NULL;
        lj->ae_out[k] = j->arr_early ? (j->arr_early + off) : NULL;
        lj->rl_out[k] = j->req_late ? (j->req_late + off) : NULL;
        lj->re_out[k] = j->req_early ? (j->req_early + off) : NULL;
        lj->ss_out[k] = j->slack_setup + off;
        lj->sh_out[k] = j->slack_hold + off;
    }
    lj->v_dsl = vld1q_f32(ds_l_a);
    lj->v_dse = vld1q_f32(ds_e_a);
    lj->v_rcl = vld1q_f32(rc_l_a);
    lj->v_rce = vld1q_f32(rc_e_a);
    lj->v_sl = vld1q_f32(sl_a);
    lj->v_rbase = vld1q_f32(rb_a);
    lj->v_hbase = vld1q_f32(hb_a);
}

static void eda_sta_run_single_corner(eda_sta_job *j, uint32_t s, float *slab)
{
    const uint32_t np = j->desc->n_pins, nl = j->desc->n_levels;
    const bm_eda_sta_corner *c = &j->corners[s];
    const size_t off = (size_t)s * np;
    float *al = j->arr_late ? (j->arr_late + off) : slab;
    float *ae = j->arr_early ? (j->arr_early + off) : (slab + np);
    float *rl = j->req_late ? (j->req_late + off) : (slab + (size_t)np * 2u);
    float *re = j->req_early ? (j->req_early + off) : (slab + (size_t)np * 3u);
    float *ss = j->slack_setup + off, *sh = j->slack_hold + off;
    const float rbase = c->clock_period - c->setup_margin;
    const float hbase = c->hold_margin;
    const float dsl = c->delay_scale_late, dse = c->delay_scale_early;
    const float rcl = c->rc_scale_late, rce = c->rc_scale_early;
    const float sls = c->slew_scale;

    for (uint32_t l = 0u; l < nl; l++) {
        for (uint32_t k = j->level_ptr[l]; k < j->level_ptr[l + 1u]; k++) {
            const uint32_t v = j->level_pins[k];
            const uint32_t e0 = j->in_ptr[v], e1 = j->in_ptr[v + 1u];
            if (e0 == e1) {
                al[v] = j->pi_arr_late ? j->pi_arr_late[v] : 0.0f;
                ae[v] = j->pi_arr_early ? j->pi_arr_early[v] : 0.0f;
            } else {
                float amx = -FLT_MAX, amn = FLT_MAX;
                for (uint32_t e = e0; e < e1; e++) {
                    const uint32_t u = j->in_src[e];
                    const bm_eda_sta_arc *a = &j->arcs[e];
                    const float su = j->pin_slew ? j->pin_slew[u] : 0.0f;
                    const float dw = fmaf(a->r_drv, a->c_wire, a->rc_pi);
                    const float dg0 = fmaf(a->k_cap, a->c_load, a->d0);
                    const float dg = fmaf(a->k_slew * su, sls, dg0);
                    const float dmax = fmaf(rcl, dw, dsl * dg);
                    const float dmin =
                        a->early_ratio * fmaf(rce, dw, dse * dg);
                    const float cl = al[u] + dmax, ce = ae[u] + dmin;
                    if (cl > amx) amx = cl;
                    if (ce < amn) amn = ce;
                }
                al[v] = amx;
                ae[v] = amn;
            }
        }
    }
    double mss = DBL_MAX, ts = 0.0, msh = DBL_MAX, th = 0.0;
    for (uint32_t l = nl; l > 0u; l--) {
        for (uint32_t k = j->level_ptr[l - 1u]; k < j->level_ptr[l]; k++) {
            const uint32_t u = j->level_pins[k];
            const uint32_t o0 = j->out_ptr[u], o1 = j->out_ptr[u + 1u];
            if (o0 == o1) {
                rl[u] = rbase - (j->po_req_offset ? j->po_req_offset[u] : 0.0f);
                re[u] =
                    hbase + (j->po_hold_offset ? j->po_hold_offset[u] : 0.0f);
            } else {
                const float su = j->pin_slew ? j->pin_slew[u] : 0.0f;
                float rmn = FLT_MAX, rmx = -FLT_MAX;
                for (uint32_t i = o0; i < o1; i++) {
                    const uint32_t v = j->out_dst[i];
                    const bm_eda_sta_arc *a = &j->arcs[j->out_eid[i]];
                    const float dw = fmaf(a->r_drv, a->c_wire, a->rc_pi);
                    const float dg0 = fmaf(a->k_cap, a->c_load, a->d0);
                    const float dg = fmaf(a->k_slew * su, sls, dg0);
                    const float dmax = fmaf(rcl, dw, dsl * dg);
                    const float dmin =
                        a->early_ratio * fmaf(rce, dw, dse * dg);
                    const float cl = rl[v] - dmax, ce = re[v] - dmin;
                    if (cl < rmn) rmn = cl;
                    if (ce > rmx) rmx = ce;
                }
                rl[u] = rmn;
                re[u] = rmx;
            }
            const float s_s = rl[u] - al[u], s_h = ae[u] - re[u];
            if (!isfinite(s_s) || !isfinite(s_h)) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
            }
            ss[u] = s_s;
            sh[u] = s_h;
            if ((double)s_s < mss) mss = (double)s_s;
            if (s_s < 0.0f) ts += (double)s_s;
            if ((double)s_h < msh) msh = (double)s_h;
            if (s_h < 0.0f) th += (double)s_h;
        }
    }
    float *cm = j->corner_metrics + (size_t)s * 4u;
    cm[0] = (float)mss;
    cm[1] = (float)ts;
    cm[2] = (float)msh;
    cm[3] = (float)th;
    if (!isfinite(cm[0]) || !isfinite(cm[1]) || !isfinite(cm[2]) ||
        !isfinite(cm[3])) {
        atomic_record_err(&j->err, BM_ERR_NONFINITE);
    }
}

static void eda_sta_run_pair_corners(eda_sta_job *j, uint32_t s0, float *slab)
{
    const uint32_t np = j->desc->n_pins, nl = j->desc->n_levels;
    float *al2 = slab, *ae2 = slab + (size_t)np * 2u;
    float *rl2 = slab + (size_t)np * 4u, *re2 = slab + (size_t)np * 6u;
    const bm_eda_sta_corner *c0 = &j->corners[s0], *c1 = &j->corners[s0 + 1u];
    const float dsl_a[2] = {c0->delay_scale_late, c1->delay_scale_late};
    const float dse_a[2] = {c0->delay_scale_early, c1->delay_scale_early};
    const float rcl_a[2] = {c0->rc_scale_late, c1->rc_scale_late};
    const float rce_a[2] = {c0->rc_scale_early, c1->rc_scale_early};
    const float sl_a[2] = {c0->slew_scale, c1->slew_scale};
    const float rb_a[2] = {c0->clock_period - c0->setup_margin,
                           c1->clock_period - c1->setup_margin};
    const float hb_a[2] = {c0->hold_margin, c1->hold_margin};
    const float32x2_t v_dsl = vld1_f32(dsl_a), v_dse = vld1_f32(dse_a);
    const float32x2_t v_rcl = vld1_f32(rcl_a), v_rce = vld1_f32(rce_a);
    const float32x2_t v_sl = vld1_f32(sl_a);
    const float32x2_t v_rbase = vld1_f32(rb_a), v_hbase = vld1_f32(hb_a);
    const size_t o0 = (size_t)s0 * np, o1 = (size_t)(s0 + 1u) * np;
    float *al_o0 = j->arr_late ? (j->arr_late + o0) : NULL;
    float *al_o1 = j->arr_late ? (j->arr_late + o1) : NULL;
    float *ae_o0 = j->arr_early ? (j->arr_early + o0) : NULL;
    float *ae_o1 = j->arr_early ? (j->arr_early + o1) : NULL;
    float *rl_o0 = j->req_late ? (j->req_late + o0) : NULL;
    float *rl_o1 = j->req_late ? (j->req_late + o1) : NULL;
    float *re_o0 = j->req_early ? (j->req_early + o0) : NULL;
    float *re_o1 = j->req_early ? (j->req_early + o1) : NULL;
    float *ss0 = j->slack_setup + o0, *ss1 = j->slack_setup + o1;
    float *sh0 = j->slack_hold + o0, *sh1 = j->slack_hold + o1;

    for (uint32_t l = 0u; l < nl; l++) {
        for (uint32_t k = j->level_ptr[l]; k < j->level_ptr[l + 1u]; k++) {
            const uint32_t v = j->level_pins[k];
            const uint32_t e0 = j->in_ptr[v], e1 = j->in_ptr[v + 1u];
            float32x2_t vmax, vmin;
            if (e0 == e1) {
                vmax = vdup_n_f32(j->pi_arr_late ? j->pi_arr_late[v] : 0.0f);
                vmin = vdup_n_f32(j->pi_arr_early ? j->pi_arr_early[v] : 0.0f);
            } else {
                vmax = vdup_n_f32(-FLT_MAX);
                vmin = vdup_n_f32(FLT_MAX);
                for (uint32_t e = e0; e < e1; e++) {
                    const uint32_t u = j->in_src[e];
                    const bm_eda_sta_arc *a = &j->arcs[e];
                    const float su = j->pin_slew ? j->pin_slew[u] : 0.0f;
                    const float dw = fmaf(a->r_drv, a->c_wire, a->rc_pi);
                    const float dg0 = fmaf(a->k_cap, a->c_load, a->d0);
                    const float32x2_t v_dg = vfma_f32(
                        vdup_n_f32(dg0), vdup_n_f32(a->k_slew * su), v_sl);
                    const float32x2_t v_dw = vdup_n_f32(dw);
                    const float32x2_t v_dmax =
                        vfma_f32(vmul_f32(v_dsl, v_dg), v_rcl, v_dw);
                    const float32x2_t v_dmin =
                        vmul_f32(vdup_n_f32(a->early_ratio),
                                 vfma_f32(vmul_f32(v_dse, v_dg), v_rce, v_dw));
                    vmax = vmax_f32(
                        vmax, vadd_f32(vld1_f32(al2 + (size_t)u * 2u), v_dmax));
                    vmin = vmin_f32(
                        vmin, vadd_f32(vld1_f32(ae2 + (size_t)u * 2u), v_dmin));
                }
            }
            vst1_f32(al2 + (size_t)v * 2u, vmax);
            vst1_f32(ae2 + (size_t)v * 2u, vmin);
            if (al_o0) {
                al_o0[v] = vget_lane_f32(vmax, 0);
                al_o1[v] = vget_lane_f32(vmax, 1);
            }
            if (ae_o0) {
                ae_o0[v] = vget_lane_f32(vmin, 0);
                ae_o1[v] = vget_lane_f32(vmin, 1);
            }
        }
    }
    double mss[2] = {DBL_MAX, DBL_MAX}, ts[2] = {0.0, 0.0};
    double msh[2] = {DBL_MAX, DBL_MAX}, th[2] = {0.0, 0.0};
    for (uint32_t l = nl; l > 0u; l--) {
        for (uint32_t k = j->level_ptr[l - 1u]; k < j->level_ptr[l]; k++) {
            const uint32_t u = j->level_pins[k];
            const uint32_t p0 = j->out_ptr[u], p1 = j->out_ptr[u + 1u];
            float32x2_t vrl, vre;
            if (p0 == p1) {
                const float ro = j->po_req_offset ? j->po_req_offset[u] : 0.0f;
                const float ho =
                    j->po_hold_offset ? j->po_hold_offset[u] : 0.0f;
                vrl = vsub_f32(v_rbase, vdup_n_f32(ro));
                vre = vadd_f32(v_hbase, vdup_n_f32(ho));
            } else {
                const float su = j->pin_slew ? j->pin_slew[u] : 0.0f;
                vrl = vdup_n_f32(FLT_MAX);
                vre = vdup_n_f32(-FLT_MAX);
                for (uint32_t i = p0; i < p1; i++) {
                    const uint32_t v = j->out_dst[i];
                    const bm_eda_sta_arc *a = &j->arcs[j->out_eid[i]];
                    const float dw = fmaf(a->r_drv, a->c_wire, a->rc_pi);
                    const float dg0 = fmaf(a->k_cap, a->c_load, a->d0);
                    const float32x2_t v_dg = vfma_f32(
                        vdup_n_f32(dg0), vdup_n_f32(a->k_slew * su), v_sl);
                    const float32x2_t v_dw = vdup_n_f32(dw);
                    const float32x2_t v_dmax =
                        vfma_f32(vmul_f32(v_dsl, v_dg), v_rcl, v_dw);
                    const float32x2_t v_dmin =
                        vmul_f32(vdup_n_f32(a->early_ratio),
                                 vfma_f32(vmul_f32(v_dse, v_dg), v_rce, v_dw));
                    vrl = vmin_f32(
                        vrl, vsub_f32(vld1_f32(rl2 + (size_t)v * 2u), v_dmax));
                    vre = vmax_f32(
                        vre, vsub_f32(vld1_f32(re2 + (size_t)v * 2u), v_dmin));
                }
            }
            vst1_f32(rl2 + (size_t)u * 2u, vrl);
            vst1_f32(re2 + (size_t)u * 2u, vre);
            if (rl_o0) {
                rl_o0[u] = vget_lane_f32(vrl, 0);
                rl_o1[u] = vget_lane_f32(vrl, 1);
            }
            if (re_o0) {
                re_o0[u] = vget_lane_f32(vre, 0);
                re_o1[u] = vget_lane_f32(vre, 1);
            }
            const float32x2_t vss =
                vsub_f32(vrl, vld1_f32(al2 + (size_t)u * 2u));
            const float32x2_t vsh =
                vsub_f32(vld1_f32(ae2 + (size_t)u * 2u), vre);
            const float s0s = vget_lane_f32(vss, 0), s1s = vget_lane_f32(vss, 1);
            const float s0h = vget_lane_f32(vsh, 0), s1h = vget_lane_f32(vsh, 1);
            if (!isfinite(s0s) || !isfinite(s1s) || !isfinite(s0h) ||
                !isfinite(s1h)) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
            }
            ss0[u] = s0s;
            ss1[u] = s1s;
            sh0[u] = s0h;
            sh1[u] = s1h;
            if ((double)s0s < mss[0]) mss[0] = (double)s0s;
            if (s0s < 0.0f) ts[0] += (double)s0s;
            if ((double)s0h < msh[0]) msh[0] = (double)s0h;
            if (s0h < 0.0f) th[0] += (double)s0h;
            if ((double)s1s < mss[1]) mss[1] = (double)s1s;
            if (s1s < 0.0f) ts[1] += (double)s1s;
            if ((double)s1h < msh[1]) msh[1] = (double)s1h;
            if (s1h < 0.0f) th[1] += (double)s1h;
        }
    }
    for (uint32_t c = 0u; c < 2u; c++) {
        float *cm = j->corner_metrics + (size_t)(s0 + c) * 4u;
        cm[0] = (float)mss[c];
        cm[1] = (float)ts[c];
        cm[2] = (float)msh[c];
        cm[3] = (float)th[c];
        if (!isfinite(cm[0]) || !isfinite(cm[1]) || !isfinite(cm[2]) ||
            !isfinite(cm[3])) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
        }
    }
}

static void eda_sta_corner_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    eda_sta_job *j = (eda_sta_job *)ctx;
    const uint32_t span = j->c_hi - j->c_lo;
    const uint32_t lo = j->c_lo + (uint32_t)(((uint64_t)span * idx) / chunks);
    const uint32_t hi =
        j->c_lo + (uint32_t)(((uint64_t)span * (idx + 1u)) / chunks);
    if (lo >= hi) return;
    const uint32_t np = j->desc->n_pins;
    const uint32_t nl = j->desc->n_levels;
    const uint32_t rem_span = hi - lo;
    const size_t need_f =
        rem_span >= 4u ? 16u : (rem_span >= 2u ? 8u : 4u);
    float *slab = (float *)eda_tls_get((size_t)np * need_f * sizeof(float));
    if (slab == NULL) {
        atomic_record_err(&j->err, BM_ERR_MEMORY);
        return;
    }
    uint32_t s0 = lo;
    for (; s0 + 4u <= hi; s0 += 4u) {
        eda_sta_lvl_job lj;
        eda_sta_init_batch(&lj, j, s0, 4u, slab);
        for (uint32_t c = 0u; c < 4u; c++) {
            lj.part_min_ss[0][c] = DBL_MAX;
            lj.part_tns_s[0][c] = 0.0;
            lj.part_min_sh[0][c] = DBL_MAX;
            lj.part_tns_h[0][c] = 0.0;
        }
        for (uint32_t l = 0u; l < nl; l++) {
            lj.k0 = j->level_ptr[l];
            lj.k1 = j->level_ptr[l + 1u];
            if (lj.k0 < lj.k1) eda_sta_fwd_lvl_worker(&lj, 0u, 1u);
        }
        for (uint32_t l = nl; l > 0u; l--) {
            lj.k0 = j->level_ptr[l - 1u];
            lj.k1 = j->level_ptr[l];
            if (lj.k0 < lj.k1) eda_sta_bwd_lvl_worker(&lj, 0u, 1u);
        }
        bm_status bst =
            (bm_status)atomic_load_explicit(&lj.err, memory_order_relaxed);
        if (bst != BM_OK) atomic_record_err(&j->err, bst);
        for (uint32_t c = 0u; c < 4u; c++) {
            float *cm = j->corner_metrics + (size_t)(s0 + c) * 4u;
            cm[0] = (float)lj.part_min_ss[0][c];
            cm[1] = (float)lj.part_tns_s[0][c];
            cm[2] = (float)lj.part_min_sh[0][c];
            cm[3] = (float)lj.part_tns_h[0][c];
            if (!isfinite(cm[0]) || !isfinite(cm[1]) || !isfinite(cm[2]) ||
                !isfinite(cm[3])) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
            }
        }
    }
    for (; s0 + 2u <= hi; s0 += 2u) {
        eda_sta_run_pair_corners(j, s0, slab);
    }
    for (; s0 < hi; s0++) {
        eda_sta_run_single_corner(j, s0, slab);
    }
}

HIDDEN bm_status bm_eda_cpu_sta_range(
    const bm_eda_sta_desc *desc, const uint32_t *level_ptr,
    const uint32_t *level_pins, const uint32_t *in_ptr, const uint32_t *in_src,
    const uint32_t *out_ptr, const uint32_t *out_dst, const uint32_t *out_eid,
    const bm_eda_sta_arc *arcs, const bm_eda_sta_corner *corners,
    const float *pin_slew, const float *pi_arr_late, const float *pi_arr_early,
    const float *po_req_offset, const float *po_hold_offset, uint32_t c_lo,
    uint32_t c_hi, float *arr_late_out, float *arr_early_out,
    float *req_late_out, float *req_early_out, float *slack_setup_out,
    float *slack_hold_out, float *corner_metrics_out, uint32_t threads)
{
    if (c_lo >= c_hi) return BM_OK;
    eda_sta_job job;
    memset(&job, 0, sizeof job);
    job.desc = desc;
    job.level_ptr = level_ptr;
    job.level_pins = level_pins;
    job.in_ptr = in_ptr;
    job.in_src = in_src;
    job.out_ptr = out_ptr;
    job.out_dst = out_dst;
    job.out_eid = out_eid;
    job.arcs = arcs;
    job.corners = corners;
    job.pin_slew = pin_slew;
    job.pi_arr_late = pi_arr_late;
    job.pi_arr_early = pi_arr_early;
    job.po_req_offset = po_req_offset;
    job.po_hold_offset = po_hold_offset;
    job.arr_late = arr_late_out;
    job.arr_early = arr_early_out;
    job.req_late = req_late_out;
    job.req_early = req_early_out;
    job.slack_setup = slack_setup_out;
    job.slack_hold = slack_hold_out;
    job.corner_metrics = corner_metrics_out;
    job.c_lo = c_lo;
    job.c_hi = c_hi;
    atomic_init(&job.err, BM_OK);

    const uint32_t span = c_hi - c_lo;
    uint32_t nt = threads < 1u ? 1u : threads;
    if (nt > BM_EDA_MAX_THREADS) nt = BM_EDA_MAX_THREADS;
    const uint32_t avg_w = desc->n_pins / desc->n_levels;

    // Level-parallel interleaved 4-corner NEON when levels are wide enough to
    // amortize per-level barriers and corners alone cannot saturate cores.
    if (nt > 1u && avg_w >= 8192u && span <= nt) {
        float *slab =
            (float *)eda_tls_get((size_t)desc->n_pins * 16u * sizeof(float));
        if (slab == NULL) return BM_ERR_MEMORY;
        const uint32_t nl = desc->n_levels;
        for (uint32_t s0 = c_lo; s0 < c_hi; s0 += 4u) {
            const uint32_t nc = (s0 + 4u <= c_hi) ? 4u : (c_hi - s0);
            eda_sta_lvl_job lj;
            eda_sta_init_batch(&lj, &job, s0, nc, slab);
            for (uint32_t t = 0u; t < nt; t++) {
                for (uint32_t c = 0u; c < 4u; c++) {
                    lj.part_min_ss[t][c] = DBL_MAX;
                    lj.part_tns_s[t][c] = 0.0;
                    lj.part_min_sh[t][c] = DBL_MAX;
                    lj.part_tns_h[t][c] = 0.0;
                }
            }
            for (uint32_t l = 0u; l < nl; l++) {
                lj.k0 = level_ptr[l];
                lj.k1 = level_ptr[l + 1u];
                const uint32_t w = lj.k1 - lj.k0;
                if (w == 0u) continue;
                if (w >= 2048u) {
                    bm_pool_run(eda_sta_fwd_lvl_worker, &lj, nt, nt);
                } else {
                    eda_sta_fwd_lvl_worker(&lj, 0u, 1u);
                }
            }
            for (uint32_t l = nl; l > 0u; l--) {
                lj.k0 = level_ptr[l - 1u];
                lj.k1 = level_ptr[l];
                const uint32_t w = lj.k1 - lj.k0;
                if (w == 0u) continue;
                if (w >= 2048u) {
                    bm_pool_run(eda_sta_bwd_lvl_worker, &lj, nt, nt);
                } else {
                    eda_sta_bwd_lvl_worker(&lj, 0u, 1u);
                }
            }
            bm_status bst =
                (bm_status)atomic_load_explicit(&lj.err, memory_order_relaxed);
            if (bst != BM_OK) atomic_record_err(&job.err, bst);
            for (uint32_t c = 0u; c < nc; c++) {
                double mss = DBL_MAX, ts = 0.0, msh = DBL_MAX, th = 0.0;
                for (uint32_t t = 0u; t < nt; t++) {
                    if (lj.part_min_ss[t][c] < mss) mss = lj.part_min_ss[t][c];
                    ts += lj.part_tns_s[t][c];
                    if (lj.part_min_sh[t][c] < msh) msh = lj.part_min_sh[t][c];
                    th += lj.part_tns_h[t][c];
                }
                float *cm = corner_metrics_out + (size_t)(s0 + c) * 4u;
                cm[0] = (float)mss;
                cm[1] = (float)ts;
                cm[2] = (float)msh;
                cm[3] = (float)th;
                if (!isfinite(cm[0]) || !isfinite(cm[1]) || !isfinite(cm[2]) ||
                    !isfinite(cm[3])) {
                    atomic_record_err(&job.err, BM_ERR_NONFINITE);
                }
            }
        }
        return (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
    }

    // For large DRAM-bound graphs with even corners >= 12 (e.g. 16 corners on
    // 10 cores), dispatch span/2 threads each running 2-corner NEON to halve
    // arc DRAM traffic while avoiding per-level barriers.
    uint32_t use_t = nt;
    if (desc->n_pins >= 65536u && (span & 1u) == 0u && span >= 12u &&
        span <= nt * 2u) {
        use_t = span >> 1u;
    }
    if (use_t > span) use_t = span;
    if (use_t <= 1u) {
        eda_sta_corner_worker(&job, 0u, 1u);
    } else {
        bm_pool_run(eda_sta_corner_worker, &job, use_t, use_t);
    }
    return (bm_status)atomic_load_explicit(&job.err, memory_order_relaxed);
}

bm_status bm_cpu_eda_sta_propagate_f32(
    const bm_eda_sta_desc *desc, const uint32_t *level_ptr,
    const uint32_t *level_pins, const uint32_t *in_ptr, const uint32_t *in_src,
    const uint32_t *out_ptr, const uint32_t *out_dst, const uint32_t *out_eid,
    const bm_eda_sta_arc *arcs, const bm_eda_sta_corner *corners,
    const float *pin_slew, const float *pi_arr_late, const float *pi_arr_early,
    const float *po_req_offset, const float *po_hold_offset,
    float *arr_late_out, float *arr_early_out, float *req_late_out,
    float *req_early_out, float *slack_setup_out, float *slack_hold_out,
    float *corner_metrics_out, const bm_eda_params *params, bm_eda_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || level_ptr == NULL || level_pins == NULL ||
        in_ptr == NULL || out_ptr == NULL || corners == NULL ||
        slack_setup_out == NULL || slack_hold_out == NULL ||
        corner_metrics_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_params_check(params);
    if (st != BM_OK) return st;
    st = bm_eda_sta_desc_check(desc);
    if (st != BM_OK) return st;
    if (desc->n_edges > 0u &&
        (in_src == NULL || out_dst == NULL || out_eid == NULL || arcs == NULL)) {
        return BM_ERR_ARG;
    }

    const size_t np_b = (size_t)desc->n_pins * sizeof(float);
    const size_t ncp_b = (size_t)desc->n_corners * desc->n_pins * sizeof(float);
    const size_t ne_u = (size_t)desc->n_edges * sizeof(uint32_t);
    const eda_ptr_range outs[7] = {
        {arr_late_out, arr_late_out ? ncp_b : 0u},
        {arr_early_out, arr_early_out ? ncp_b : 0u},
        {req_late_out, req_late_out ? ncp_b : 0u},
        {req_early_out, req_early_out ? ncp_b : 0u},
        {slack_setup_out, ncp_b},
        {slack_hold_out, ncp_b},
        {corner_metrics_out, (size_t)desc->n_corners * 4u * sizeof(float)}};
    const eda_ptr_range ins[14] = {
        {level_ptr, ((size_t)desc->n_levels + 1u) * sizeof(uint32_t)},
        {level_pins, (size_t)desc->n_pins * sizeof(uint32_t)},
        {in_ptr, ((size_t)desc->n_pins + 1u) * sizeof(uint32_t)},
        {in_src, ne_u},
        {out_ptr, ((size_t)desc->n_pins + 1u) * sizeof(uint32_t)},
        {out_dst, ne_u},
        {out_eid, ne_u},
        {arcs, (size_t)desc->n_edges * sizeof(bm_eda_sta_arc)},
        {corners, (size_t)desc->n_corners * sizeof(bm_eda_sta_corner)},
        {pin_slew, pin_slew ? np_b : 0u},
        {pi_arr_late, pi_arr_late ? np_b : 0u},
        {pi_arr_early, pi_arr_early ? np_b : 0u},
        {po_req_offset, po_req_offset ? np_b : 0u},
        {po_hold_offset, po_hold_offset ? np_b : 0u}};
    if (check_ptr_overlaps(outs, 7u, ins, 14u)) return BM_ERR_ARG;

    st = bm_eda_validate_sta(desc, level_ptr, level_pins, in_ptr, in_src,
                             out_ptr, out_dst, out_eid, arcs, corners, pin_slew,
                             pi_arr_late, pi_arr_early, po_req_offset,
                             po_hold_offset);
    if (st != BM_OK) return st;

    const uint32_t nt = resolve_threads(
        params,
        (uint64_t)desc->n_corners *
            ((uint64_t)desc->n_edges + (uint64_t)desc->n_pins) * 16ull);
    st = bm_eda_cpu_sta_range(
        desc, level_ptr, level_pins, in_ptr, in_src, out_ptr, out_dst, out_eid,
        arcs, corners, pin_slew, pi_arr_late, pi_arr_early, po_req_offset,
        po_hold_offset, 0u, desc->n_corners, arr_late_out, arr_early_out,
        req_late_out, req_early_out, slack_setup_out, slack_hold_out,
        corner_metrics_out, nt);
    if (st != BM_OK) return st;

    if (info != NULL) {
        double ws = DBL_MAX, tns_s = 0.0, wh = DBL_MAX, tns_h = 0.0;
        for (uint32_t s = 0u; s < desc->n_corners; s++) {
            const float *cm = corner_metrics_out + (size_t)s * 4u;
            if ((double)cm[0] < ws) ws = (double)cm[0];
            tns_s += (double)cm[1];
            if ((double)cm[2] < wh) wh = (double)cm[2];
            tns_h += (double)cm[3];
        }
        info->cpu_items = (uint64_t)desc->n_corners * desc->n_pins;
        info->worst_setup_slack = ws;
        info->total_setup_tns = tns_s;
        info->worst_hold_slack = wh;
        info->total_hold_tns = tns_h;
        pair_stats_f32(slack_setup_out, slack_hold_out,
                       (size_t)desc->n_corners * desc->n_pins,
                       &info->output_rms, &info->output_peak);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 6: Parallel 2D/3D Pattern-Route & Congestion-Aware Global Routing
// ---------------------------------------------------------------------------

HIDDEN bm_status bm_eda_validate_route(const bm_eda_route_desc *desc,
                                       const bm_eda_route_net *nets)
{
    for (uint32_t i = 0u; i < desc->n_nets; i++) {
        if (nets[i].x0 >= desc->gx || nets[i].x1 >= desc->gx ||
            nets[i].y0 >= desc->gy || nets[i].y1 >= desc->gy) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

static inline uint32_t eda_edge_cost_u32(uint32_t u, uint32_t cap,
                                         uint32_t hist, uint32_t pen,
                                         int use_soft)
{
    uint64_t c = (uint64_t)EDA_ROUTE_BASE_COST + (uint64_t)hist;
    const uint32_t denom = cap > 0u ? cap : 1u;
    if (u + 1u > cap) {
        const uint64_t ov = (uint64_t)(u + 1u - cap);
        c += ((uint64_t)pen * ov * 16ull) / denom + (uint64_t)pen;
    } else if (use_soft && u > 0u &&
               (uint64_t)(u + 1u) * 8ull >= (uint64_t)cap * 7ull) {
        c += (uint64_t)pen / 8u;
    }
    if (c > EDA_ROUTE_MAX_EDGE_COST) c = EDA_ROUTE_MAX_EDGE_COST;
    return (uint32_t)c;
}

static inline uint64_t seg_h_cost(const uint32_t *h_pref, uint32_t gx,
                                  uint32_t y, uint32_t xa, uint32_t xb)
{
    const uint32_t lo = xa < xb ? xa : xb;
    const uint32_t hi = xa < xb ? xb : xa;
    const uint32_t *row = h_pref + (size_t)y * gx;
    return (uint64_t)(row[hi] - row[lo]);
}

static inline uint64_t seg_v_cost(const uint32_t *v_pref, uint32_t gy,
                                  uint32_t x, uint32_t ya, uint32_t yb)
{
    const uint32_t lo = ya < yb ? ya : yb;
    const uint32_t hi = ya < yb ? yb : ya;
    const uint32_t *col = v_pref + (size_t)x * gy;
    return (uint64_t)(col[hi] - col[lo]);
}

static inline int path_has_overflow(bm_eda_route_net net,
                                    bm_eda_route_path p, uint32_t gx,
                                    const uint32_t *hu, const uint32_t *hc,
                                    const uint32_t *vu, const uint32_t *vc)
{
    if (p.kind == BM_EDA_ROUTE_TRIVIAL) return 0;
    const uint32_t x0 = net.x0, y0 = net.y0, x1 = net.x1, y1 = net.y1;
    uint32_t hx[2][3]; // {y, x_lo, x_hi}
    uint32_t vx[2][3]; // {x, y_lo, y_hi}
    int nh = 0, nv = 0;
    if (p.kind == BM_EDA_ROUTE_L_HV) {
        if (x0 != x1) {
            hx[nh][0] = y0;
            hx[nh][1] = x0 < x1 ? x0 : x1;
            hx[nh][2] = x0 < x1 ? x1 : x0;
            nh++;
        }
        if (y0 != y1) {
            vx[nv][0] = x1;
            vx[nv][1] = y0 < y1 ? y0 : y1;
            vx[nv][2] = y0 < y1 ? y1 : y0;
            nv++;
        }
    } else if (p.kind == BM_EDA_ROUTE_L_VH) {
        if (y0 != y1) {
            vx[nv][0] = x0;
            vx[nv][1] = y0 < y1 ? y0 : y1;
            vx[nv][2] = y0 < y1 ? y1 : y0;
            nv++;
        }
        if (x0 != x1) {
            hx[nh][0] = y1;
            hx[nh][1] = x0 < x1 ? x0 : x1;
            hx[nh][2] = x0 < x1 ? x1 : x0;
            nh++;
        }
    } else if (p.kind == BM_EDA_ROUTE_Z_HVH || p.kind == BM_EDA_ROUTE_C_HVH) {
        const uint32_t bx = p.bend_x;
        if (x0 != bx) {
            hx[nh][0] = y0;
            hx[nh][1] = x0 < bx ? x0 : bx;
            hx[nh][2] = x0 < bx ? bx : x0;
            nh++;
        }
        if (y0 != y1) {
            vx[nv][0] = bx;
            vx[nv][1] = y0 < y1 ? y0 : y1;
            vx[nv][2] = y0 < y1 ? y1 : y0;
            nv++;
        }
        if (bx != x1) {
            hx[nh][0] = y1;
            hx[nh][1] = bx < x1 ? bx : x1;
            hx[nh][2] = bx < x1 ? x1 : bx;
            nh++;
        }
    } else {
        const uint32_t by = p.bend_y;
        if (y0 != by) {
            vx[nv][0] = x0;
            vx[nv][1] = y0 < by ? y0 : by;
            vx[nv][2] = y0 < by ? by : y0;
            nv++;
        }
        if (x0 != x1) {
            hx[nh][0] = by;
            hx[nh][1] = x0 < x1 ? x0 : x1;
            hx[nh][2] = x0 < x1 ? x1 : x0;
            nh++;
        }
        if (by != y1) {
            vx[nv][0] = x1;
            vx[nv][1] = by < y1 ? by : y1;
            vx[nv][2] = by < y1 ? y1 : by;
            nv++;
        }
    }
    const uint32_t h_stride = gx - 1u;
    for (int s = 0; s < nh; s++) {
        const size_t base = (size_t)hx[s][0] * h_stride;
        for (uint32_t x = hx[s][1]; x < hx[s][2]; x++) {
            if (hu[base + x] > hc[base + x]) return 1;
        }
    }
    for (int s = 0; s < nv; s++) {
        const uint32_t x = vx[s][0];
        for (uint32_t y = vx[s][1]; y < vx[s][2]; y++) {
            const size_t idx = (size_t)y * gx + x;
            if (vu[idx] > vc[idx]) return 1;
        }
    }
    return 0;
}

static inline void path_apply_usage(bm_eda_route_net net, bm_eda_route_path p,
                                    uint32_t gx, int delta,
                                    _Atomic uint32_t *hu, _Atomic uint32_t *vu,
                                    int use_atomic)
{
    if (p.kind == BM_EDA_ROUTE_TRIVIAL) return;
    const uint32_t x0 = net.x0, y0 = net.y0, x1 = net.x1, y1 = net.y1;
    uint32_t hx[2][3], vx[2][3];
    int nh = 0, nv = 0;
    if (p.kind == BM_EDA_ROUTE_L_HV) {
        if (x0 != x1) {
            hx[nh][0] = y0;
            hx[nh][1] = x0 < x1 ? x0 : x1;
            hx[nh][2] = x0 < x1 ? x1 : x0;
            nh++;
        }
        if (y0 != y1) {
            vx[nv][0] = x1;
            vx[nv][1] = y0 < y1 ? y0 : y1;
            vx[nv][2] = y0 < y1 ? y1 : y0;
            nv++;
        }
    } else if (p.kind == BM_EDA_ROUTE_L_VH) {
        if (y0 != y1) {
            vx[nv][0] = x0;
            vx[nv][1] = y0 < y1 ? y0 : y1;
            vx[nv][2] = y0 < y1 ? y1 : y0;
            nv++;
        }
        if (x0 != x1) {
            hx[nh][0] = y1;
            hx[nh][1] = x0 < x1 ? x0 : x1;
            hx[nh][2] = x0 < x1 ? x1 : x0;
            nh++;
        }
    } else if (p.kind == BM_EDA_ROUTE_Z_HVH || p.kind == BM_EDA_ROUTE_C_HVH) {
        const uint32_t bx = p.bend_x;
        if (x0 != bx) {
            hx[nh][0] = y0;
            hx[nh][1] = x0 < bx ? x0 : bx;
            hx[nh][2] = x0 < bx ? bx : x0;
            nh++;
        }
        if (y0 != y1) {
            vx[nv][0] = bx;
            vx[nv][1] = y0 < y1 ? y0 : y1;
            vx[nv][2] = y0 < y1 ? y1 : y0;
            nv++;
        }
        if (bx != x1) {
            hx[nh][0] = y1;
            hx[nh][1] = bx < x1 ? bx : x1;
            hx[nh][2] = bx < x1 ? x1 : bx;
            nh++;
        }
    } else {
        const uint32_t by = p.bend_y;
        if (y0 != by) {
            vx[nv][0] = x0;
            vx[nv][1] = y0 < by ? y0 : by;
            vx[nv][2] = y0 < by ? by : y0;
            nv++;
        }
        if (x0 != x1) {
            hx[nh][0] = by;
            hx[nh][1] = x0 < x1 ? x0 : x1;
            hx[nh][2] = x0 < x1 ? x1 : x0;
            nh++;
        }
        if (by != y1) {
            vx[nv][0] = x1;
            vx[nv][1] = by < y1 ? by : y1;
            vx[nv][2] = by < y1 ? y1 : by;
            nv++;
        }
    }
    const uint32_t d_u = (uint32_t)delta;
    const uint32_t h_stride = gx - 1u;
    if (use_atomic) {
        for (int s = 0; s < nh; s++) {
            const size_t base = (size_t)hx[s][0] * h_stride;
            for (uint32_t x = hx[s][1]; x < hx[s][2]; x++) {
                atomic_fetch_add_explicit(&hu[base + x], d_u,
                                          memory_order_relaxed);
            }
        }
        for (int s = 0; s < nv; s++) {
            const uint32_t x = vx[s][0];
            for (uint32_t y = vx[s][1]; y < vx[s][2]; y++) {
                atomic_fetch_add_explicit(&vu[(size_t)y * gx + x], d_u,
                                          memory_order_relaxed);
            }
        }
    } else {
        uint32_t *hu_p = (uint32_t *)hu;
        uint32_t *vu_p = (uint32_t *)vu;
        for (int s = 0; s < nh; s++) {
            const size_t base = (size_t)hx[s][0] * h_stride;
            for (uint32_t x = hx[s][1]; x < hx[s][2]; x++) {
                hu_p[base + x] += d_u;
            }
        }
        for (int s = 0; s < nv; s++) {
            const uint32_t x = vx[s][0];
            for (uint32_t y = vx[s][1]; y < vx[s][2]; y++) {
                vu_p[(size_t)y * gx + x] += d_u;
            }
        }
    }
}

static bm_eda_route_path eda_choose_best_path(bm_eda_route_net net, uint32_t gx,
                                              uint32_t gy, uint32_t n_layers,
                                              uint32_t detour_r, uint32_t max_z,
                                              uint32_t via_cost,
                                              const uint32_t *h_pref,
                                              const uint32_t *v_pref)
{
    const uint32_t x0 = net.x0, y0 = net.y0, x1 = net.x1, y1 = net.y1;
    const uint32_t nh_l = (n_layers + 1u) >> 1u;
    const uint32_t nv_l = n_layers > 1u ? (n_layers >> 1u) : 1u;
    const uint32_t lh = (y0 % nh_l) * 2u;
    const uint32_t lv = n_layers > 1u ? (1u + (x0 % nv_l) * 2u) : 0u;

    bm_eda_route_path best;
    best.layer_h = lh;
    best.layer_v = lv;

    if (x0 == x1 && y0 == y1) {
        best.kind = BM_EDA_ROUTE_TRIVIAL;
        best.bend_x = x0;
        best.bend_y = y0;
        best.length = 0u;
        best.via_count = 0u;
        best.cost_lo = 0u;
        return best;
    }

    const uint32_t xmin = x0 < x1 ? x0 : x1, xmax = x0 < x1 ? x1 : x0;
    const uint32_t ymin = y0 < y1 ? y0 : y1, ymax = y0 < y1 ? y1 : y0;
    const uint32_t dx = xmax - xmin, dy = ymax - ymin;
    uint64_t best_cost = UINT64_MAX;
    best.kind = BM_EDA_ROUTE_L_HV;
    best.bend_x = x1;
    best.bend_y = y0;
    best.length = dx + dy;
    best.via_count = (dx > 0u && dy > 0u) ? 1u : 0u;

    if (dx == 0u) {
        best.kind = BM_EDA_ROUTE_L_VH;
        best.bend_x = x0;
        best.bend_y = y1;
        best.length = dy;
        best.via_count = 0u;
        best_cost = seg_v_cost(v_pref, gy, x0, y0, y1);
        for (uint32_t d = 1u; d <= detour_r; d++) {
            if (x0 >= d) {
                const uint32_t bx = x0 - d;
                const uint64_t c = seg_h_cost(h_pref, gx, y0, x0, bx) +
                                   seg_v_cost(v_pref, gy, bx, y0, y1) +
                                   seg_h_cost(h_pref, gx, y1, bx, x1) +
                                   2ull * via_cost;
                if (c < best_cost) {
                    best_cost = c;
                    best.kind = BM_EDA_ROUTE_C_HVH;
                    best.bend_x = bx;
                    best.bend_y = y0;
                    best.length = dy + 2u * d;
                    best.via_count = 2u;
                }
            }
            if (x0 + d < gx) {
                const uint32_t bx = x0 + d;
                const uint64_t c = seg_h_cost(h_pref, gx, y0, x0, bx) +
                                   seg_v_cost(v_pref, gy, bx, y0, y1) +
                                   seg_h_cost(h_pref, gx, y1, bx, x1) +
                                   2ull * via_cost;
                if (c < best_cost) {
                    best_cost = c;
                    best.kind = BM_EDA_ROUTE_C_HVH;
                    best.bend_x = bx;
                    best.bend_y = y0;
                    best.length = dy + 2u * d;
                    best.via_count = 2u;
                }
            }
        }
        best.cost_lo = (uint32_t)(best_cost > UINT32_MAX ? UINT32_MAX : best_cost);
        return best;
    }

    if (dy == 0u) {
        best.kind = BM_EDA_ROUTE_L_HV;
        best.bend_x = x1;
        best.bend_y = y0;
        best.length = dx;
        best.via_count = 0u;
        best_cost = seg_h_cost(h_pref, gx, y0, x0, x1);
        for (uint32_t d = 1u; d <= detour_r; d++) {
            if (y0 >= d) {
                const uint32_t by = y0 - d;
                const uint64_t c = seg_v_cost(v_pref, gy, x0, y0, by) +
                                   seg_h_cost(h_pref, gx, by, x0, x1) +
                                   seg_v_cost(v_pref, gy, x1, by, y1) +
                                   2ull * via_cost;
                if (c < best_cost) {
                    best_cost = c;
                    best.kind = BM_EDA_ROUTE_C_VHV;
                    best.bend_x = x0;
                    best.bend_y = by;
                    best.length = dx + 2u * d;
                    best.via_count = 2u;
                }
            }
            if (y0 + d < gy) {
                const uint32_t by = y0 + d;
                const uint64_t c = seg_v_cost(v_pref, gy, x0, y0, by) +
                                   seg_h_cost(h_pref, gx, by, x0, x1) +
                                   seg_v_cost(v_pref, gy, x1, by, y1) +
                                   2ull * via_cost;
                if (c < best_cost) {
                    best_cost = c;
                    best.kind = BM_EDA_ROUTE_C_VHV;
                    best.bend_x = x0;
                    best.bend_y = by;
                    best.length = dx + 2u * d;
                    best.via_count = 2u;
                }
            }
        }
        best.cost_lo = (uint32_t)(best_cost > UINT32_MAX ? UINT32_MAX : best_cost);
        return best;
    }

    // 1. L_HV
    {
        const uint64_t c = seg_h_cost(h_pref, gx, y0, x0, x1) +
                           seg_v_cost(v_pref, gy, x1, y0, y1) + via_cost;
        best_cost = c;
        best.kind = BM_EDA_ROUTE_L_HV;
        best.bend_x = x1;
        best.bend_y = y0;
        best.length = dx + dy;
        best.via_count = 1u;
    }
    // 2. L_VH
    {
        const uint64_t c = seg_v_cost(v_pref, gy, x0, y0, y1) +
                           seg_h_cost(h_pref, gx, y1, x0, x1) + via_cost;
        if (c < best_cost) {
            best_cost = c;
            best.kind = BM_EDA_ROUTE_L_VH;
            best.bend_x = x0;
            best.bend_y = y1;
            best.length = dx + dy;
            best.via_count = 1u;
        }
    }
    // 3. Z_HVH inside bbox
    if (dx >= 2u && max_z > 0u) {
        const uint32_t n_int = dx - 1u;
        const uint32_t ns = n_int < max_z ? n_int : max_z;
        for (uint32_t s = 0u; s < ns; s++) {
            const uint32_t bx =
                xmin + 1u + (uint32_t)(((uint64_t)s * n_int) / ns);
            const uint64_t c = seg_h_cost(h_pref, gx, y0, x0, bx) +
                               seg_v_cost(v_pref, gy, bx, y0, y1) +
                               seg_h_cost(h_pref, gx, y1, bx, x1) +
                               2ull * via_cost;
            if (c < best_cost) {
                best_cost = c;
                best.kind = BM_EDA_ROUTE_Z_HVH;
                best.bend_x = bx;
                best.bend_y = y0;
                best.length = dx + dy;
                best.via_count = 2u;
            }
        }
    }
    // 4. Z_VHV inside bbox
    if (dy >= 2u && max_z > 0u) {
        const uint32_t n_int = dy - 1u;
        const uint32_t ns = n_int < max_z ? n_int : max_z;
        for (uint32_t s = 0u; s < ns; s++) {
            const uint32_t by =
                ymin + 1u + (uint32_t)(((uint64_t)s * n_int) / ns);
            const uint64_t c = seg_v_cost(v_pref, gy, x0, y0, by) +
                               seg_h_cost(h_pref, gx, by, x0, x1) +
                               seg_v_cost(v_pref, gy, x1, by, y1) +
                               2ull * via_cost;
            if (c < best_cost) {
                best_cost = c;
                best.kind = BM_EDA_ROUTE_Z_VHV;
                best.bend_x = x0;
                best.bend_y = by;
                best.length = dx + dy;
                best.via_count = 2u;
            }
        }
    }
    // 5. Bounded-maze C_HVH detours
    for (uint32_t d = 1u; d <= detour_r; d++) {
        if (xmin >= d) {
            const uint32_t bx = xmin - d;
            const uint64_t c = seg_h_cost(h_pref, gx, y0, x0, bx) +
                               seg_v_cost(v_pref, gy, bx, y0, y1) +
                               seg_h_cost(h_pref, gx, y1, bx, x1) +
                               2ull * via_cost;
            if (c < best_cost) {
                best_cost = c;
                best.kind = BM_EDA_ROUTE_C_HVH;
                best.bend_x = bx;
                best.bend_y = y0;
                best.length = dx + dy + 2u * d;
                best.via_count = 2u;
            }
        }
        if (xmax + d < gx) {
            const uint32_t bx = xmax + d;
            const uint64_t c = seg_h_cost(h_pref, gx, y0, x0, bx) +
                               seg_v_cost(v_pref, gy, bx, y0, y1) +
                               seg_h_cost(h_pref, gx, y1, bx, x1) +
                               2ull * via_cost;
            if (c < best_cost) {
                best_cost = c;
                best.kind = BM_EDA_ROUTE_C_HVH;
                best.bend_x = bx;
                best.bend_y = y0;
                best.length = dx + dy + 2u * d;
                best.via_count = 2u;
            }
        }
    }
    // 6. Bounded-maze C_VHV detours
    for (uint32_t d = 1u; d <= detour_r; d++) {
        if (ymin >= d) {
            const uint32_t by = ymin - d;
            const uint64_t c = seg_v_cost(v_pref, gy, x0, y0, by) +
                               seg_h_cost(h_pref, gx, by, x0, x1) +
                               seg_v_cost(v_pref, gy, x1, by, y1) +
                               2ull * via_cost;
            if (c < best_cost) {
                best_cost = c;
                best.kind = BM_EDA_ROUTE_C_VHV;
                best.bend_x = x0;
                best.bend_y = by;
                best.length = dx + dy + 2u * d;
                best.via_count = 2u;
            }
        }
        if (ymax + d < gy) {
            const uint32_t by = ymax + d;
            const uint64_t c = seg_v_cost(v_pref, gy, x0, y0, by) +
                               seg_h_cost(h_pref, gx, by, x0, x1) +
                               seg_v_cost(v_pref, gy, x1, by, y1) +
                               2ull * via_cost;
            if (c < best_cost) {
                best_cost = c;
                best.kind = BM_EDA_ROUTE_C_VHV;
                best.bend_x = x0;
                best.bend_y = by;
                best.length = dx + dy + 2u * d;
                best.via_count = 2u;
            }
        }
    }
    best.cost_lo = (uint32_t)(best_cost > UINT32_MAX ? UINT32_MAX : best_cost);
    return best;
}

typedef struct eda_route_job {
    const bm_eda_route_desc *desc;
    const bm_eda_route_net *nets;
    const uint32_t *h_cap;
    const uint32_t *v_cap;
    uint32_t *h_usage;
    uint32_t *v_usage;
    uint32_t *h_hist;
    uint32_t *v_hist;
    uint32_t *h_pref;
    uint32_t *v_pref;
    bm_eda_route_path *paths;
    uint8_t *marked;
    uint32_t pen;
    uint32_t max_z;
    uint32_t phase;
    int use_soft;
    int use_atomic;
    int stage; // 0=pref, 1=init_route, 2=mark, 3=reroute_commit, 4=do_ripup
} eda_route_job;

static void eda_route_worker(void *ctx, uint32_t idx, uint32_t chunks)
{
    const eda_route_job *j = (const eda_route_job *)ctx;
    const uint32_t gx = j->desc->gx, gy = j->desc->gy;
    if (j->stage == 0) {
        const uint32_t ylo = (uint32_t)(((uint64_t)gy * idx) / chunks);
        const uint32_t yhi = (uint32_t)(((uint64_t)gy * (idx + 1u)) / chunks);
        const uint32_t hs = gx - 1u;
        for (uint32_t y = ylo; y < yhi; y++) {
            uint32_t *row = j->h_pref + (size_t)y * gx;
            const size_t base = (size_t)y * hs;
            uint32_t acc = 0u;
            row[0] = 0u;
            for (uint32_t x = 0u; x < hs; x++) {
                acc += eda_edge_cost_u32(j->h_usage[base + x],
                                         j->h_cap[base + x],
                                         j->h_hist[base + x], j->pen,
                                         j->use_soft);
                row[x + 1u] = acc;
            }
        }
        const uint32_t xlo = (uint32_t)(((uint64_t)gx * idx) / chunks);
        const uint32_t xhi = (uint32_t)(((uint64_t)gx * (idx + 1u)) / chunks);
        for (uint32_t x = xlo; x < xhi; x++) {
            uint32_t *col = j->v_pref + (size_t)x * gy;
            uint32_t acc = 0u;
            col[0] = 0u;
            for (uint32_t y = 0u; y < gy - 1u; y++) {
                const size_t e = (size_t)y * gx + x;
                acc += eda_edge_cost_u32(j->v_usage[e], j->v_cap[e],
                                         j->v_hist[e], j->pen, j->use_soft);
                col[y + 1u] = acc;
            }
        }
    } else if (j->stage == 1) {
        const uint32_t lo =
            (uint32_t)(((uint64_t)j->desc->n_nets * idx) / chunks);
        const uint32_t hi =
            (uint32_t)(((uint64_t)j->desc->n_nets * (idx + 1u)) / chunks);
        for (uint32_t i = lo; i < hi; i++) {
            const bm_eda_route_path p = eda_choose_best_path(
                j->nets[i], gx, gy, j->desc->n_layers, j->desc->detour_radius,
                j->max_z, j->desc->via_cost, j->h_pref, j->v_pref);
            j->paths[i] = p;
            path_apply_usage(j->nets[i], p, gx, +1,
                             (_Atomic uint32_t *)j->h_usage,
                             (_Atomic uint32_t *)j->v_usage, j->use_atomic);
        }
    } else if (j->stage == 2) {
        const uint32_t lo =
            (uint32_t)(((uint64_t)j->desc->n_nets * idx) / chunks);
        const uint32_t hi =
            (uint32_t)(((uint64_t)j->desc->n_nets * (idx + 1u)) / chunks);
        for (uint32_t i = lo; i < hi; i++) {
            if ((i & (EDA_ROUTE_PHASES - 1u)) != j->phase) {
                j->marked[i] = 0u;
                continue;
            }
            j->marked[i] = (uint8_t)path_has_overflow(
                j->nets[i], j->paths[i], gx, j->h_usage, j->h_cap, j->v_usage,
                j->v_cap);
        }
    } else if (j->stage == 4) {
        const uint32_t lo =
            (uint32_t)(((uint64_t)j->desc->n_nets * idx) / chunks);
        const uint32_t hi =
            (uint32_t)(((uint64_t)j->desc->n_nets * (idx + 1u)) / chunks);
        for (uint32_t i = lo; i < hi; i++) {
            if (j->marked[i]) {
                path_apply_usage(j->nets[i], j->paths[i], gx, -1,
                                 (_Atomic uint32_t *)j->h_usage,
                                 (_Atomic uint32_t *)j->v_usage, j->use_atomic);
            }
        }
    } else {
        const uint32_t lo =
            (uint32_t)(((uint64_t)j->desc->n_nets * idx) / chunks);
        const uint32_t hi =
            (uint32_t)(((uint64_t)j->desc->n_nets * (idx + 1u)) / chunks);
        for (uint32_t i = lo; i < hi; i++) {
            if (!j->marked[i]) continue;
            const bm_eda_route_path p = eda_choose_best_path(
                j->nets[i], gx, gy, j->desc->n_layers, j->desc->detour_radius,
                j->max_z, j->desc->via_cost, j->h_pref, j->v_pref);
            j->paths[i] = p;
            path_apply_usage(j->nets[i], p, gx, +1,
                             (_Atomic uint32_t *)j->h_usage,
                             (_Atomic uint32_t *)j->v_usage, j->use_atomic);
        }
    }
}

bm_status bm_cpu_eda_global_route_u32(
    const bm_eda_route_desc *desc, const bm_eda_route_net *nets,
    const uint32_t *h_cap, const uint32_t *v_cap, uint32_t *h_usage_out,
    uint32_t *v_usage_out, bm_eda_route_path *paths_out, uint32_t *totals_out,
    const bm_eda_params *params, bm_eda_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (desc == NULL || nets == NULL || h_cap == NULL || v_cap == NULL ||
        h_usage_out == NULL || v_usage_out == NULL || paths_out == NULL ||
        totals_out == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_eda_params_check(params);
    if (st != BM_OK) return st;
    st = bm_eda_route_desc_check(desc);
    if (st != BM_OK) return st;

    const size_t nh = (size_t)desc->gy * (desc->gx - 1u);
    const size_t nv = (size_t)(desc->gy - 1u) * desc->gx;
    const eda_ptr_range outs[4] = {
        {h_usage_out, nh * sizeof(uint32_t)},
        {v_usage_out, nv * sizeof(uint32_t)},
        {paths_out, (size_t)desc->n_nets * sizeof(bm_eda_route_path)},
        {totals_out, 4u * sizeof(uint32_t)}};
    const eda_ptr_range ins[3] = {
        {nets, (size_t)desc->n_nets * sizeof(bm_eda_route_net)},
        {h_cap, nh * sizeof(uint32_t)},
        {v_cap, nv * sizeof(uint32_t)}};
    if (check_ptr_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

    st = bm_eda_validate_route(desc, nets);
    if (st != BM_OK) return st;

    const size_t ng = (size_t)desc->gx * desc->gy;
    uint32_t *h_hist = (uint32_t *)calloc(nh, sizeof(uint32_t));
    uint32_t *v_hist = (uint32_t *)calloc(nv, sizeof(uint32_t));
    uint32_t *h_pref = (uint32_t *)malloc(ng * sizeof(uint32_t));
    uint32_t *v_pref = (uint32_t *)malloc(ng * sizeof(uint32_t));
    uint8_t *marked = (uint8_t *)malloc((size_t)desc->n_nets);
    if (!h_hist || !v_hist || !h_pref || !v_pref || !marked) {
        free(h_hist);
        free(v_hist);
        free(h_pref);
        free(v_pref);
        free(marked);
        return BM_ERR_MEMORY;
    }

    memset(h_usage_out, 0, nh * sizeof(uint32_t));
    memset(v_usage_out, 0, nv * sizeof(uint32_t));

    const uint32_t pen = desc->penalty > 0u ? desc->penalty : 64u;
    const uint32_t hstep = desc->hist_step > 0u ? desc->hist_step : 32u;
    const uint32_t max_z = desc->max_z_samples > 0u ? desc->max_z_samples : 16u;
    const uint32_t nt = resolve_threads(
        params, (uint64_t)desc->n_nets * 64ull + (uint64_t)ng * 16ull);

    eda_route_job job = {desc,     nets,        h_cap,       v_cap,
                         h_usage_out, v_usage_out, h_hist,   v_hist,
                         h_pref,   v_pref,      paths_out,   marked,
                         pen,      max_z,       0u,          0,
                         nt > 1u,  0};

    // Pass 0: initial zero-usage pattern route (exact Manhattan when cap >= 1)
    job.use_soft = 0;
    job.stage = 0;
    bm_pool_run(eda_route_worker, &job, nt, nt);
    job.stage = 1;
    bm_pool_run(eda_route_worker, &job, nt, nt);

    // Passes 1 .. n_iters - 1: deterministic 8-phase RRR with history penalties
    job.use_soft = 1;
    for (uint32_t it = 1u; it < desc->n_iters; it++) {
        uint64_t cur_ovf = 0ull;
        for (size_t e = 0u; e < nh; e++) {
            if (h_usage_out[e] > h_cap[e]) {
                const uint32_t ov = h_usage_out[e] - h_cap[e];
                cur_ovf += ov;
                const uint64_t nhv =
                    (uint64_t)h_hist[e] + (uint64_t)hstep * ov;
                h_hist[e] = nhv > EDA_ROUTE_MAX_EDGE_COST
                                ? EDA_ROUTE_MAX_EDGE_COST
                                : (uint32_t)nhv;
            }
        }
        for (size_t e = 0u; e < nv; e++) {
            if (v_usage_out[e] > v_cap[e]) {
                const uint32_t ov = v_usage_out[e] - v_cap[e];
                cur_ovf += ov;
                const uint64_t nvv =
                    (uint64_t)v_hist[e] + (uint64_t)hstep * ov;
                v_hist[e] = nvv > EDA_ROUTE_MAX_EDGE_COST
                                ? EDA_ROUTE_MAX_EDGE_COST
                                : (uint32_t)nvv;
            }
        }
        if (cur_ovf == 0ull) break;

        for (uint32_t ph = 0u; ph < EDA_ROUTE_PHASES; ph++) {
            job.phase = ph;
            job.stage = 2;
            bm_pool_run(eda_route_worker, &job, nt, nt);
            job.stage = 4;
            bm_pool_run(eda_route_worker, &job, nt, nt);
            job.stage = 0;
            bm_pool_run(eda_route_worker, &job, nt, nt);
            job.stage = 3;
            bm_pool_run(eda_route_worker, &job, nt, nt);
        }
    }

    uint64_t total_wl = 0ull, total_ovf = 0ull;
    for (size_t e = 0u; e < nh; e++) {
        total_wl += h_usage_out[e];
        if (h_usage_out[e] > h_cap[e]) total_ovf += h_usage_out[e] - h_cap[e];
    }
    for (size_t e = 0u; e < nv; e++) {
        total_wl += v_usage_out[e];
        if (v_usage_out[e] > v_cap[e]) total_ovf += v_usage_out[e] - v_cap[e];
    }
    totals_out[0] = (uint32_t)(total_wl & 0xFFFFFFFFull);
    totals_out[1] = (uint32_t)(total_wl >> 32);
    totals_out[2] = (uint32_t)(total_ovf & 0xFFFFFFFFull);
    totals_out[3] = (uint32_t)(total_ovf >> 32);

    if (info != NULL) {
        info->cpu_items = desc->n_nets;
        info->route_wirelength = total_wl;
        info->route_overflow = total_ovf;
        double pk = 0.0;
        for (size_t e = 0u; e < nh; e++) {
            if ((double)h_usage_out[e] > pk) pk = (double)h_usage_out[e];
        }
        for (size_t e = 0u; e < nv; e++) {
            if ((double)v_usage_out[e] > pk) pk = (double)v_usage_out[e];
        }
        double rms = 0.0;
        if (pk > 0.0 && (nh + nv) > 0u) {
            double ssq = 0.0;
            for (size_t e = 0u; e < nh; e++) {
                const double q = (double)h_usage_out[e] / pk;
                ssq += q * q;
            }
            for (size_t e = 0u; e < nv; e++) {
                const double q = (double)v_usage_out[e] / pk;
                ssq += q * q;
            }
            rms = pk * sqrt(ssq / (double)(nh + nv));
        }
        info->output_rms = rms;
        info->output_peak = pk;
    }

    free(h_hist);
    free(v_hist);
    free(h_pref);
    free(v_pref);
    free(marked);
    return BM_OK;
}
