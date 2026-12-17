// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/mesh.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode 10-core ARM64 NEON Discrete Differential Geometry and 3D
// Triangle Surface Mesh Processing Engine:
//   - Ring-ordered vertex-to-edge and vertex-to-face CSR topology builder
//   - Exact Meyer et al. mixed Voronoi areas, clamped symmetric cotangent
//     Laplacian (L == L^T, L * 1 == 0), area-weighted vertex normals, mean
//     curvature H_i = ||(L x)_i|| / (2 A_i), and angle-defect Gaussian
//     curvature K_i = (2*pi - sum theta_f) / A_i
//   - 1-channel and 3-channel CSR cotangent Laplacian SpMV
//   - Explicit Taubin fairing and 3-channel Jacobi PCG implicit mean-curvature
//     flow with optional Dirichlet boundary constraints
//   - 3-stage Crane Geodesics-in-Heat multi-source distance engine
//   - Sorkine-Alexa Local-Global ARAP with exact right-handed 3x3 polar SVD

#define MESH_PI 3.14159265358979323846264338327950288
#define MESH_TWO_PI 6.28318530717958647692528676655900576
#define MESH_AREA_EPS 1.0e-30f
#define MESH_MAX_VERTS ((uint32_t)1u << 28)
#define MESH_MAX_FACES ((uint32_t)1u << 28)
#define MESH_CPU_SCRATCH_SLOTS 4u
#define MESH_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)

static pthread_once_t g_mesh_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_mesh_pcores = 1u;

static void detect_mesh_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_MESH_MAX_THREADS) {
        cores = BM_MESH_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_mesh_pcores = cores;
}

static uint32_t mesh_pcores(void)
{
    pthread_once(&g_mesh_pcores_once, detect_mesh_pcores);
    return g_mesh_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? mesh_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) {
        n = BM_SME_MAX_THREADS;
    }
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) {
            cap = 1u;
        }
        if ((uint64_t)n > cap) {
            n = (uint32_t)cap;
        }
    }
    if ((uint64_t)n > work_items) {
        n = work_items > 0u ? (uint32_t)work_items : 1u;
    }
    return n < 1u ? 1u : n;
}

// ---------------------------------------------------------------------------
// Bounded CPU Scratch Cache (<= 32 MiB Total, __attribute__((destructor)))
// ---------------------------------------------------------------------------

typedef struct mesh_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} mesh_scratch_slot;

static pthread_mutex_t g_mesh_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static mesh_scratch_slot g_mesh_scratch[MESH_CPU_SCRATCH_SLOTS];
static size_t g_mesh_scratch_total_cap = 0u;

static void *mesh_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= MESH_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_mesh_scratch_lock);
        for (uint32_t i = 0u; i < MESH_CPU_SCRATCH_SLOTS; i++) {
            if (!g_mesh_scratch[i].in_use && g_mesh_scratch[i].cap >= bytes) {
                g_mesh_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_mesh_scratch[i].ptr;
                pthread_mutex_unlock(&g_mesh_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < MESH_CPU_SCRATCH_SLOTS; i++) {
            if (!g_mesh_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_mesh_scratch[i].cap;
                if (g_mesh_scratch_total_cap - cur_cap + new_cap <=
                    MESH_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_mesh_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_mesh_scratch_lock);
                        return NULL;
                    }
                    g_mesh_scratch_total_cap =
                        g_mesh_scratch_total_cap - cur_cap + new_cap;
                    g_mesh_scratch[i].ptr = np;
                    g_mesh_scratch[i].cap = new_cap;
                    g_mesh_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_mesh_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_mesh_scratch_lock);
    }
    return malloc(bytes);
}

static void mesh_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_mesh_scratch_lock);
        g_mesh_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_mesh_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_mesh_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_mesh_scratch_lock);
    for (uint32_t i = 0u; i < MESH_CPU_SCRATCH_SLOTS; i++) {
        free(g_mesh_scratch[i].ptr);
        g_mesh_scratch[i].ptr = NULL;
        g_mesh_scratch[i].cap = 0u;
        g_mesh_scratch[i].in_use = 0;
    }
    g_mesh_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_mesh_scratch_lock);
}

// ---------------------------------------------------------------------------
// Error Propagation, Overlap, & Parameter Validation Helpers
// ---------------------------------------------------------------------------

static inline int err_rank(bm_status s)
{
    switch (s) {
    case BM_OK:
        return 0;
    case BM_ERR_ARG:
        return 1;
    case BM_ERR_RANGE:
        return 2;
    case BM_ERR_NONFINITE:
        return 3;
    case BM_ERR_MEMORY:
        return 4;
    default:
        return 1;
    }
}

static inline void atomic_record_err(int *err_slot, bm_status st)
{
    if (st == BM_OK) {
        return;
    }
    int cur = __atomic_load_n(err_slot, __ATOMIC_RELAXED);
    int nxt = (int)st;
    while (err_rank((bm_status)nxt) > err_rank((bm_status)cur)) {
        if (__atomic_compare_exchange_n(err_slot, &cur, nxt, 0,
                                        __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            break;
        }
    }
}

static inline int ptrs_overlap(const void *a, size_t a_bytes, const void *b,
                               size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t pa = (uintptr_t)a;
    const uintptr_t pb = (uintptr_t)b;
    if (pa == pb) {
        return 1;
    }
    if (pa < pb) {
        return (pb - pa) < a_bytes;
    }
    return (pa - pb) < b_bytes;
}

static bm_status check_m_x_n_ptr_overlaps(void *const *outs,
                                          const size_t *o_lens, int n_outs,
                                          const void *const *ins,
                                          const size_t *i_lens, int n_ins)
{
    for (int i = 0; i < n_outs; i++) {
        if (outs[i] == NULL || o_lens[i] == 0u) {
            continue;
        }
        for (int j = i + 1; j < n_outs; j++) {
            if (outs[j] == NULL || o_lens[j] == 0u) {
                continue;
            }
            if (ptrs_overlap(outs[i], o_lens[i], outs[j], o_lens[j])) {
                return BM_ERR_ARG;
            }
        }
        for (int k = 0; k < n_ins; k++) {
            if (ins[k] == NULL || i_lens[k] == 0u) {
                continue;
            }
            if (ptrs_overlap(outs[i], o_lens[i], ins[k], i_lens[k])) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

static inline float clampf_val(float x, float lo, float hi)
{
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

static inline int finite3(float x, float y, float z)
{
    return isfinite(x) && isfinite(y) && isfinite(z);
}

static inline size_t align_up_64(size_t n)
{
    return (n + 63u) & ~(size_t)63u;
}

// ---------------------------------------------------------------------------
// Public Validators
// ---------------------------------------------------------------------------

bm_status bm_mesh_params_check(const bm_mesh_params *params,
                               uint32_t allowed_flags)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_MESH_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~allowed_flags) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->cot_clamp) || params->cot_clamp < 0.0f) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_mesh_spmv_params_check(const bm_mesh_spmv_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_MESH_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (params->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (params->channels != 0u && params->channels != 1u &&
        params->channels != 3u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->alpha) || !isfinite(params->beta)) {
        return BM_ERR_NONFINITE;
    }
    return BM_OK;
}

bm_status bm_mesh_smooth_params_check(const bm_mesh_smooth_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_MESH_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (params->method != BM_MESH_SMOOTH_TAUBIN &&
        params->method != BM_MESH_SMOOTH_IMPLICIT) {
        return BM_ERR_ARG;
    }
    const uint32_t allowed = params->method == BM_MESH_SMOOTH_IMPLICIT
                                 ? BM_MESH_FLAG_PCG_FIXED_ITERS
                                 : 0u;
    if ((params->flags & ~allowed) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->cot_clamp) || params->cot_clamp < 0.0f) {
        return BM_ERR_ARG;
    }
    if (params->n_iters > BM_MESH_MAX_SMOOTH_ITERS) {
        return BM_ERR_RANGE;
    }
    if (params->method == BM_MESH_SMOOTH_TAUBIN) {
        const float lam = params->lambda == 0.0f ? 0.5f : params->lambda;
        const float mu = params->mu == 0.0f ? -0.53f : params->mu;
        if (!isfinite(lam) || !isfinite(mu)) {
            return BM_ERR_NONFINITE;
        }
        if (lam <= 0.0f || lam >= 1.0f || mu >= 0.0f || mu <= -1.0f) {
            return BM_ERR_RANGE;
        }
    } else {
        const float dt = params->dt == 0.0f ? 1.0e-3f : params->dt;
        if (!isfinite(dt)) {
            return BM_ERR_NONFINITE;
        }
        if (dt <= 0.0f || params->max_pcg_iters > BM_MESH_MAX_PCG_ITERS) {
            return BM_ERR_RANGE;
        }
        if (params->pcg_rtol != 0.0) {
            if (!isfinite(params->pcg_rtol)) {
                return BM_ERR_NONFINITE;
            }
            if (params->pcg_rtol <= 0.0 || params->pcg_rtol >= 1.0) {
                return BM_ERR_RANGE;
            }
        }
    }
    return BM_OK;
}

bm_status bm_mesh_geodesic_params_check(const bm_mesh_geodesic_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_MESH_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~BM_MESH_FLAG_PCG_FIXED_ITERS) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->time_scale) || !isfinite(params->dt) ||
        !isfinite(params->poisson_reg) || !isfinite(params->cot_clamp)) {
        return BM_ERR_NONFINITE;
    }
    if (params->time_scale < 0.0f || params->dt < 0.0f ||
        params->poisson_reg < 0.0f || params->cot_clamp < 0.0f) {
        return BM_ERR_RANGE;
    }
    if (params->max_heat_iters > BM_MESH_MAX_PCG_ITERS ||
        params->max_poisson_iters > BM_MESH_MAX_PCG_ITERS) {
        return BM_ERR_RANGE;
    }
    if (params->rtol != 0.0) {
        if (!isfinite(params->rtol)) {
            return BM_ERR_NONFINITE;
        }
        if (params->rtol <= 0.0 || params->rtol >= 1.0) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_mesh_arap_params_check(const bm_mesh_arap_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_MESH_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if ((params->flags & ~BM_MESH_FLAG_PCG_FIXED_ITERS) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->cot_clamp) || !isfinite(params->energy_rtol)) {
        return BM_ERR_NONFINITE;
    }
    if (params->cot_clamp < 0.0f || params->energy_rtol < 0.0 ||
        params->n_iters > BM_MESH_MAX_ARAP_ITERS ||
        params->max_pcg_iters > BM_MESH_MAX_PCG_ITERS) {
        return BM_ERR_RANGE;
    }
    if (params->pcg_rtol != 0.0) {
        if (!isfinite(params->pcg_rtol)) {
            return BM_ERR_NONFINITE;
        }
        if (params->pcg_rtol <= 0.0 || params->pcg_rtol >= 1.0) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Ring-Ordered CSR Topology Construction & Validation
// ---------------------------------------------------------------------------

void bm_mesh_topo_free(bm_mesh_topo *topo)
{
    if (topo == NULL) {
        return;
    }
    free(topo->faces);
    free(topo->adj_ptr);
    free(topo->adj_col);
    free(topo->adj_opp0);
    free(topo->adj_opp1);
    free(topo->vf_ptr);
    free(topo->vf_fc);
    free(topo->ring_kind);
    free(topo->is_boundary);
    memset(topo, 0, sizeof *topo);
}

bm_status bm_mesh_topo_check(const bm_mesh_topo *t)
{
    if (t == NULL) {
        return BM_ERR_ARG;
    }
    if (t->n_verts < 3u || t->n_faces < 1u || t->n_verts > MESH_MAX_VERTS ||
        t->n_faces > MESH_MAX_FACES) {
        return BM_ERR_RANGE;
    }
    if (t->faces == NULL || t->adj_ptr == NULL || t->vf_ptr == NULL ||
        t->vf_fc == NULL || t->ring_kind == NULL || t->is_boundary == NULL) {
        return BM_ERR_ARG;
    }
    if (t->nnz_off > 0u &&
        (t->adj_col == NULL || t->adj_opp0 == NULL || t->adj_opp1 == NULL)) {
        return BM_ERR_ARG;
    }
    if ((t->nnz_off & 1u) != 0u || t->n_edges != t->nnz_off / 2u) {
        return BM_ERR_RANGE;
    }
    if (t->adj_ptr[0] != 0u || t->adj_ptr[t->n_verts] != t->nnz_off ||
        t->vf_ptr[0] != 0u || t->vf_ptr[t->n_verts] != 3u * t->n_faces) {
        return BM_ERR_RANGE;
    }
    for (uint32_t i = 0u; i < t->n_verts; i++) {
        if (t->adj_ptr[i] > t->adj_ptr[i + 1u] ||
            t->vf_ptr[i] > t->vf_ptr[i + 1u] ||
            t->ring_kind[i] > BM_MESH_RING_GENERAL) {
            return BM_ERR_RANGE;
        }
        const uint32_t deg = t->adj_ptr[i + 1u] - t->adj_ptr[i];
        const uint32_t nvf = t->vf_ptr[i + 1u] - t->vf_ptr[i];
        if (t->ring_kind[i] == BM_MESH_RING_CLOSED &&
            (deg < 3u || deg != nvf)) {
            return BM_ERR_RANGE;
        }
        if (t->ring_kind[i] == BM_MESH_RING_OPEN &&
            (deg < 2u || deg != nvf + 1u)) {
            return BM_ERR_RANGE;
        }
    }
    for (uint32_t e = 0u; e < t->nnz_off; e++) {
        if (t->adj_col[e] >= t->n_verts) {
            return BM_ERR_RANGE;
        }
        if (t->adj_opp0[e] != UINT32_MAX && t->adj_opp0[e] >= t->n_verts) {
            return BM_ERR_RANGE;
        }
        if (t->adj_opp1[e] != UINT32_MAX && t->adj_opp1[e] >= t->n_verts) {
            return BM_ERR_RANGE;
        }
    }
    const uint32_t n_fc = 3u * t->n_faces;
    for (uint32_t k = 0u; k < n_fc; k++) {
        const uint32_t fc = t->vf_fc[k];
        if ((fc >> 2) >= t->n_faces || (fc & 3u) > 2u) {
            return BM_ERR_RANGE;
        }
    }
    for (uint32_t f = 0u; f < t->n_faces; f++) {
        const uint32_t a = t->faces[3u * (size_t)f + 0u];
        const uint32_t b = t->faces[3u * (size_t)f + 1u];
        const uint32_t c = t->faces[3u * (size_t)f + 2u];
        if (a >= t->n_verts || b >= t->n_verts || c >= t->n_verts || a == b ||
            b == c || c == a) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

static bm_status topo_fast_check(const bm_mesh_topo *t)
{
    if (t == NULL) {
        return BM_ERR_ARG;
    }
    if (t->n_verts < 3u || t->n_faces < 1u || t->n_verts > MESH_MAX_VERTS ||
        t->n_faces > MESH_MAX_FACES) {
        return BM_ERR_RANGE;
    }
    if (t->faces == NULL || t->adj_ptr == NULL || t->vf_ptr == NULL ||
        t->vf_fc == NULL || t->ring_kind == NULL || t->is_boundary == NULL) {
        return BM_ERR_ARG;
    }
    if (t->nnz_off > 0u &&
        (t->adj_col == NULL || t->adj_opp0 == NULL || t->adj_opp1 == NULL)) {
        return BM_ERR_ARG;
    }
    if ((t->nnz_off & 1u) != 0u || t->n_edges != t->nnz_off / 2u) {
        return BM_ERR_RANGE;
    }
    if (t->adj_ptr[0] != 0u || t->adj_ptr[t->n_verts] != t->nnz_off ||
        t->vf_ptr[0] != 0u || t->vf_ptr[t->n_verts] != 3u * t->n_faces) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

typedef struct vnb_entry {
    uint32_t v;
    uint32_t out_opp;
    uint32_t in_opp;
    uint32_t out_cnt;
    uint32_t in_cnt;
} vnb_entry;

static int cmp_vnb_v(const void *a, const void *b)
{
    const uint32_t va = ((const vnb_entry *)a)->v;
    const uint32_t vb = ((const vnb_entry *)b)->v;
    return (va > vb) - (va < vb);
}

static int find_vnb(const vnb_entry *arr, uint32_t n, uint32_t v)
{
    for (uint32_t i = 0u; i < n; i++) {
        if (arr[i].v == v) {
            return (int)i;
        }
    }
    return -1;
}

static int build_vertex_ring(uint32_t v, const uint32_t *faces,
                             const uint32_t *vf_ptr, const uint32_t *vf_fc,
                             uint32_t *out_col, uint32_t *out_opp0,
                             uint32_t *out_opp1, uint8_t *ring_kind_out,
                             uint8_t *is_bnd_out, uint32_t *nm_flag_out,
                             uint32_t *deg_out)
{
    const uint32_t f0 = vf_ptr[v];
    const uint32_t f1 = vf_ptr[v + 1u];
    const uint32_t m = f1 - f0;
    if (m == 0u) {
        *ring_kind_out = BM_MESH_RING_GENERAL;
        *is_bnd_out = 0u;
        *deg_out = 0u;
        return 1;
    }

    vnb_entry stack_nb[64];
    vnb_entry *nb = stack_nb;
    uint32_t nb_cap = 64u;
    if (2u * m > nb_cap) {
        nb_cap = 2u * m;
        nb = (vnb_entry *)malloc((size_t)nb_cap * sizeof(vnb_entry));
        if (nb == NULL) {
            return 0;
        }
    }
    uint32_t d = 0u;
    for (uint32_t idx = f0; idx < f1; idx++) {
        const uint32_t fc = vf_fc[idx];
        const uint32_t f = fc >> 2;
        const uint32_t c = fc & 3u;
        const uint32_t *tri = faces + 3u * (size_t)f;
        const uint32_t j = tri[(c + 1u) % 3u];
        const uint32_t k = tri[(c + 2u) % 3u];

        int pj = find_vnb(nb, d, j);
        if (pj < 0) {
            pj = (int)d++;
            nb[pj].v = j;
            nb[pj].out_opp = UINT32_MAX;
            nb[pj].in_opp = UINT32_MAX;
            nb[pj].out_cnt = 0u;
            nb[pj].in_cnt = 0u;
        }
        if (nb[pj].out_cnt == 0u) {
            nb[pj].out_opp = k;
        }
        nb[pj].out_cnt++;

        int pk = find_vnb(nb, d, k);
        if (pk < 0) {
            pk = (int)d++;
            nb[pk].v = k;
            nb[pk].out_opp = UINT32_MAX;
            nb[pk].in_opp = UINT32_MAX;
            nb[pk].out_cnt = 0u;
            nb[pk].in_cnt = 0u;
        }
        if (nb[pk].in_cnt == 0u) {
            nb[pk].in_opp = j;
        }
        nb[pk].in_cnt++;
    }

    int non_manifold = 0;
    int any_bnd = 0;
    uint32_t bnd_starts = 0u;
    uint32_t bnd_ends = 0u;
    int start_idx = 0;
    for (uint32_t i = 0u; i < d; i++) {
        const uint32_t oc = nb[i].out_cnt;
        const uint32_t ic = nb[i].in_cnt;
        if (oc > 1u || ic > 1u || oc + ic > 2u) {
            non_manifold = 1;
        }
        if (oc + ic == 1u) {
            any_bnd = 1;
            if (oc == 1u) {
                bnd_starts++;
                start_idx = (int)i;
            } else {
                bnd_ends++;
            }
        }
    }
    if (non_manifold) {
        *nm_flag_out = 1u;
    }
    *deg_out = d;
    *is_bnd_out = (uint8_t)(any_bnd ? 1u : 0u);

    if (out_col == NULL) {
        if (nb != stack_nb) {
            free(nb);
        }
        return 1;
    }

    // Attempt exact CCW manifold 1-ring traversal.
    int ring_ok = 0;
    uint8_t kind = BM_MESH_RING_GENERAL;
    if (!non_manifold &&
        ((bnd_starts == 0u && bnd_ends == 0u && d == m && d >= 3u) ||
         (bnd_starts == 1u && bnd_ends == 1u && d == m + 1u && d >= 2u))) {
        uint32_t stack_ord[64];
        uint32_t *ord = stack_ord;
        if (d > 64u) {
            ord = (uint32_t *)malloc((size_t)d * sizeof(uint32_t));
            if (ord == NULL) {
                if (nb != stack_nb) {
                    free(nb);
                }
                return 0;
            }
        }
        int cur = start_idx;
        uint32_t cnt = 0u;
        while (cnt < d) {
            ord[cnt++] = (uint32_t)cur;
            if (cnt == d) {
                break;
            }
            const uint32_t nxt_v = nb[cur].out_opp;
            if (nxt_v == UINT32_MAX) {
                break;
            }
            int nxt = find_vnb(nb, d, nxt_v);
            if (nxt < 0) {
                break;
            }
            cur = nxt;
        }
        if (cnt == d) {
            if (bnd_starts == 0u) {
                // Verify cycle closes cleanly back to start_idx.
                if (nb[cur].out_opp == nb[start_idx].v) {
                    ring_ok = 1;
                    kind = BM_MESH_RING_CLOSED;
                }
            } else {
                if (nb[cur].out_cnt == 0u && nb[cur].in_cnt == 1u) {
                    ring_ok = 1;
                    kind = BM_MESH_RING_OPEN;
                }
            }
        }
        if (ring_ok) {
            for (uint32_t t = 0u; t < d; t++) {
                const uint32_t idx = ord[t];
                out_col[t] = nb[idx].v;
                if (kind == BM_MESH_RING_CLOSED) {
                    out_opp0[t] = nb[ord[(t + d - 1u) % d]].v;
                    out_opp1[t] = nb[ord[(t + 1u) % d]].v;
                } else {
                    if (t == 0u) {
                        out_opp0[t] = nb[ord[1u]].v;
                        out_opp1[t] = UINT32_MAX;
                    } else if (t + 1u == d) {
                        out_opp0[t] = nb[ord[d - 2u]].v;
                        out_opp1[t] = UINT32_MAX;
                    } else {
                        out_opp0[t] = nb[ord[t - 1u]].v;
                        out_opp1[t] = nb[ord[t + 1u]].v;
                    }
                }
            }
        }
        if (ord != stack_ord) {
            free(ord);
        }
    }

    if (!ring_ok) {
        kind = BM_MESH_RING_GENERAL;
        if (d > 1u) {
            qsort(nb, d, sizeof(vnb_entry), cmp_vnb_v);
        }
        for (uint32_t t = 0u; t < d; t++) {
            out_col[t] = nb[t].v;
            uint32_t o0 = nb[t].in_opp;
            uint32_t o1 = nb[t].out_opp;
            if (o0 == UINT32_MAX) {
                o0 = o1;
                o1 = UINT32_MAX;
            }
            out_opp0[t] = o0;
            out_opp1[t] = o1;
        }
    }

    *ring_kind_out = kind;
    if (nb != stack_nb) {
        free(nb);
    }
    return 1;
}

typedef struct topo_build_ctx {
    uint32_t n_verts;
    uint32_t n_parts;
    const uint32_t *faces;
    const uint32_t *vf_ptr;
    const uint32_t *vf_fc;
    uint32_t *adj_ptr;
    uint32_t *adj_col;
    uint32_t *adj_opp0;
    uint32_t *adj_opp1;
    uint8_t *ring_kind;
    uint8_t *is_boundary;
    uint32_t *deg;
    int err;
    uint32_t nm_found;
} topo_build_ctx;

static void topo_count_worker(void *raw, uint32_t tid)
{
    topo_build_ctx *ctx = (topo_build_ctx *)raw;
    const uint32_t v0 =
        (uint32_t)(((uint64_t)ctx->n_verts * tid) / ctx->n_parts);
    const uint32_t v1 =
        (uint32_t)(((uint64_t)ctx->n_verts * (tid + 1u)) / ctx->n_parts);
    uint32_t nm = 0u;
    for (uint32_t v = v0; v < v1; v++) {
        uint8_t rk = 0u, ib = 0u;
        uint32_t d = 0u;
        if (!build_vertex_ring(v, ctx->faces, ctx->vf_ptr, ctx->vf_fc, NULL,
                               NULL, NULL, &rk, &ib, &nm, &d)) {
            atomic_record_err(&ctx->err, BM_ERR_MEMORY);
            return;
        }
        ctx->deg[v] = d;
    }
    if (nm != 0u) {
        __atomic_store_n(&ctx->nm_found, 1u, __ATOMIC_RELAXED);
    }
}

static void topo_fill_worker(void *raw, uint32_t tid)
{
    topo_build_ctx *ctx = (topo_build_ctx *)raw;
    const uint32_t v0 =
        (uint32_t)(((uint64_t)ctx->n_verts * tid) / ctx->n_parts);
    const uint32_t v1 =
        (uint32_t)(((uint64_t)ctx->n_verts * (tid + 1u)) / ctx->n_parts);
    uint32_t nm = 0u;
    for (uint32_t v = v0; v < v1; v++) {
        const uint32_t off = ctx->adj_ptr[v];
        uint32_t d = 0u;
        if (!build_vertex_ring(v, ctx->faces, ctx->vf_ptr, ctx->vf_fc,
                               ctx->adj_col + off, ctx->adj_opp0 + off,
                               ctx->adj_opp1 + off, &ctx->ring_kind[v],
                               &ctx->is_boundary[v], &nm, &d)) {
            atomic_record_err(&ctx->err, BM_ERR_MEMORY);
            return;
        }
    }
    if (nm != 0u) {
        __atomic_store_n(&ctx->nm_found, 1u, __ATOMIC_RELAXED);
    }
}

bm_status bm_mesh_topo_build(uint32_t n_verts, uint32_t n_faces,
                             const uint32_t *faces, bm_mesh_topo *out)
{
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    memset(out, 0, sizeof *out);
    if (faces == NULL) {
        return BM_ERR_ARG;
    }
    if (n_verts < 3u || n_faces < 1u || n_verts > MESH_MAX_VERTS ||
        n_faces > MESH_MAX_FACES) {
        return BM_ERR_RANGE;
    }

    uint32_t *vf_ptr =
        (uint32_t *)calloc((size_t)n_verts + 1u, sizeof(uint32_t));
    uint32_t *vf_fc =
        (uint32_t *)malloc(3u * (size_t)n_faces * sizeof(uint32_t));
    uint32_t *faces_cp =
        (uint32_t *)malloc(3u * (size_t)n_faces * sizeof(uint32_t));
    uint32_t *deg = (uint32_t *)malloc((size_t)n_verts * sizeof(uint32_t));
    if (vf_ptr == NULL || vf_fc == NULL || faces_cp == NULL || deg == NULL) {
        free(vf_ptr);
        free(vf_fc);
        free(faces_cp);
        free(deg);
        return BM_ERR_MEMORY;
    }

    for (uint32_t f = 0u; f < n_faces; f++) {
        const uint32_t a = faces[3u * (size_t)f + 0u];
        const uint32_t b = faces[3u * (size_t)f + 1u];
        const uint32_t c = faces[3u * (size_t)f + 2u];
        if (a >= n_verts || b >= n_verts || c >= n_verts || a == b || b == c ||
            c == a) {
            free(vf_ptr);
            free(vf_fc);
            free(faces_cp);
            free(deg);
            return BM_ERR_RANGE;
        }
        faces_cp[3u * (size_t)f + 0u] = a;
        faces_cp[3u * (size_t)f + 1u] = b;
        faces_cp[3u * (size_t)f + 2u] = c;
        vf_ptr[a + 1u]++;
        vf_ptr[b + 1u]++;
        vf_ptr[c + 1u]++;
    }
    for (uint32_t i = 0u; i < n_verts; i++) {
        vf_ptr[i + 1u] += vf_ptr[i];
    }
    uint32_t *cursor = (uint32_t *)malloc((size_t)n_verts * sizeof(uint32_t));
    if (cursor == NULL) {
        free(vf_ptr);
        free(vf_fc);
        free(faces_cp);
        free(deg);
        return BM_ERR_MEMORY;
    }
    memcpy(cursor, vf_ptr, (size_t)n_verts * sizeof(uint32_t));
    for (uint32_t f = 0u; f < n_faces; f++) {
        const uint32_t a = faces_cp[3u * (size_t)f + 0u];
        const uint32_t b = faces_cp[3u * (size_t)f + 1u];
        const uint32_t c = faces_cp[3u * (size_t)f + 2u];
        vf_fc[cursor[a]++] = (f << 2) | 0u;
        vf_fc[cursor[b]++] = (f << 2) | 1u;
        vf_fc[cursor[c]++] = (f << 2) | 2u;
    }
    free(cursor);

    const uint32_t nt = resolve_threads(0u, n_verts, 2048u);
    topo_build_ctx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.n_verts = n_verts;
    ctx.n_parts = nt;
    ctx.faces = faces_cp;
    ctx.vf_ptr = vf_ptr;
    ctx.vf_fc = vf_fc;
    ctx.deg = deg;
    if (nt > 1u) {
        bm_sme_pool_run(topo_count_worker, &ctx, nt);
    } else {
        topo_count_worker(&ctx, 0u);
    }
    if (ctx.err != BM_OK) {
        free(vf_ptr);
        free(vf_fc);
        free(faces_cp);
        free(deg);
        return (bm_status)ctx.err;
    }

    uint32_t *adj_ptr =
        (uint32_t *)malloc(((size_t)n_verts + 1u) * sizeof(uint32_t));
    if (adj_ptr == NULL) {
        free(vf_ptr);
        free(vf_fc);
        free(faces_cp);
        free(deg);
        return BM_ERR_MEMORY;
    }
    uint64_t nnz64 = 0u;
    adj_ptr[0] = 0u;
    for (uint32_t i = 0u; i < n_verts; i++) {
        nnz64 += deg[i];
        if (nnz64 > (uint64_t)UINT32_MAX) {
            free(adj_ptr);
            free(vf_ptr);
            free(vf_fc);
            free(faces_cp);
            free(deg);
            return BM_ERR_RANGE;
        }
        adj_ptr[i + 1u] = (uint32_t)nnz64;
    }
    free(deg);

    const uint32_t nnz = (uint32_t)nnz64;
    const size_t alloc_nnz = nnz > 0u ? (size_t)nnz : 1u;
    uint32_t *adj_col = (uint32_t *)malloc(alloc_nnz * sizeof(uint32_t));
    uint32_t *adj_opp0 = (uint32_t *)malloc(alloc_nnz * sizeof(uint32_t));
    uint32_t *adj_opp1 = (uint32_t *)malloc(alloc_nnz * sizeof(uint32_t));
    uint8_t *ring_kind = (uint8_t *)malloc((size_t)n_verts);
    uint8_t *is_boundary = (uint8_t *)malloc((size_t)n_verts);
    if (adj_col == NULL || adj_opp0 == NULL || adj_opp1 == NULL ||
        ring_kind == NULL || is_boundary == NULL) {
        free(adj_ptr);
        free(adj_col);
        free(adj_opp0);
        free(adj_opp1);
        free(ring_kind);
        free(is_boundary);
        free(vf_ptr);
        free(vf_fc);
        free(faces_cp);
        return BM_ERR_MEMORY;
    }

    ctx.adj_ptr = adj_ptr;
    ctx.adj_col = adj_col;
    ctx.adj_opp0 = adj_opp0;
    ctx.adj_opp1 = adj_opp1;
    ctx.ring_kind = ring_kind;
    ctx.is_boundary = is_boundary;
    ctx.err = BM_OK;
    if (nt > 1u) {
        bm_sme_pool_run(topo_fill_worker, &ctx, nt);
    } else {
        topo_fill_worker(&ctx, 0u);
    }
    if (ctx.err != BM_OK) {
        free(adj_ptr);
        free(adj_col);
        free(adj_opp0);
        free(adj_opp1);
        free(ring_kind);
        free(is_boundary);
        free(vf_ptr);
        free(vf_fc);
        free(faces_cp);
        return (bm_status)ctx.err;
    }

    out->n_verts = n_verts;
    out->n_faces = n_faces;
    out->n_edges = nnz / 2u;
    out->nnz_off = nnz;
    out->has_non_manifold = ctx.nm_found;
    out->faces = faces_cp;
    out->adj_ptr = adj_ptr;
    out->adj_col = adj_col;
    out->adj_opp0 = adj_opp0;
    out->adj_opp1 = adj_opp1;
    out->vf_ptr = vf_ptr;
    out->vf_fc = vf_fc;
    out->ring_kind = ring_kind;
    out->is_boundary = is_boundary;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Core Geometry Math: Mixed Voronoi Area, Cotangents, & 3x3 Polar SVD
// ---------------------------------------------------------------------------

typedef struct v3f {
    float x, y, z;
} v3f;

static inline v3f load_v3(const float *p, uint32_t i)
{
    const float *q = p + 3u * (size_t)i;
    v3f r = {q[0], q[1], q[2]};
    return r;
}

static inline v3f v3_sub(v3f a, v3f b)
{
    v3f r = {a.x - b.x, a.y - b.y, a.z - b.z};
    return r;
}

static inline float v3_dot(v3f a, v3f b)
{
    return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z));
}

static inline v3f v3_cross(v3f a, v3f b)
{
    v3f r = {fmaf(a.y, b.z, -a.z * b.y), fmaf(a.z, b.x, -a.x * b.z),
             fmaf(a.x, b.y, -a.y * b.x)};
    return r;
}

// Evaluates triangle (pi, pj, pk) contribution at vertex i.
// Returns BM_OK, BM_ERR_NONFINITE, or BM_ERR_RANGE (degenerate triangle).
static inline bm_status tri_contrib_at_i(v3f pi, v3f pj, v3f pk, float *area_f,
                                         v3f *norm_f, double *theta_i,
                                         float *half_cot_j, float *half_cot_k)
{
    if (!finite3(pj.x, pj.y, pj.z) || !finite3(pk.x, pk.y, pk.z)) {
        return BM_ERR_NONFINITE;
    }
    const v3f e1 = v3_sub(pj, pi);
    const v3f e2 = v3_sub(pk, pi);
    const v3f e3 = v3_sub(pk, pj);
    const v3f nf = v3_cross(e1, e2);
    const float dbl_a2 = v3_dot(nf, nf);
    if (!isfinite(dbl_a2)) {
        return BM_ERR_NONFINITE;
    }
    const float dbl_a = sqrtf(dbl_a2);
    if (dbl_a <= MESH_AREA_EPS) {
        return BM_ERR_RANGE;
    }
    const float dot_i = v3_dot(e1, e2);
    const float dot_j = -v3_dot(e1, e3);
    const float dot_k = v3_dot(e2, e3);
    const float inv_da = 1.0f / dbl_a;
    const float cot_j = dot_j * inv_da;
    const float cot_k = dot_k * inv_da;
    if (!isfinite(cot_j) || !isfinite(cot_k)) {
        return BM_ERR_NONFINITE;
    }

    float af;
    if (dot_i >= 0.0f && dot_j >= 0.0f && dot_k >= 0.0f) {
        const float l1_sq = v3_dot(e1, e1);
        const float l2_sq = v3_dot(e2, e2);
        af = 0.125f * (l1_sq * cot_k + l2_sq * cot_j);
    } else if (dot_i < 0.0f) {
        af = 0.25f * dbl_a;
    } else {
        af = 0.125f * dbl_a;
    }
    *area_f = af;
    *norm_f = nf;
    if (theta_i != NULL) {
        const double de1x = (double)pj.x - (double)pi.x;
        const double de1y = (double)pj.y - (double)pi.y;
        const double de1z = (double)pj.z - (double)pi.z;
        const double de2x = (double)pk.x - (double)pi.x;
        const double de2y = (double)pk.y - (double)pi.y;
        const double de2z = (double)pk.z - (double)pi.z;
        const double dnx = de1y * de2z - de1z * de2y;
        const double dny = de1z * de2x - de1x * de2z;
        const double dnz = de1x * de2y - de1y * de2x;
        const double dda = sqrt(dnx * dnx + dny * dny + dnz * dnz);
        const double ddi = de1x * de2x + de1y * de2y + de1z * de2z;
        *theta_i = atan2(dda, ddi);
    }
    *half_cot_j = 0.5f * cot_j;
    *half_cot_k = 0.5f * cot_k;
    return BM_OK;
}

// Evaluates exact per-vertex cotangent weights (edge_w_v[0..deg-1]), diag,
// mixed Voronoi area, area-weighted normal, angle sum, and (L x)_i.
// Works identically for BM_MESH_RING_CLOSED, BM_MESH_RING_OPEN, and
// BM_MESH_RING_GENERAL (arbitrary non-manifold meshes).
static bm_status eval_vertex_ddg(const bm_mesh_topo *t, const float *verts,
                                 uint32_t i, float cot_clamp,
                                 float *edge_w_row, float *diag_out,
                                 float *area_out, v3f *norm_out,
                                 double *theta_sum_out, v3f *lx_out)
{
    const v3f pi = load_v3(verts, i);
    if (!finite3(pi.x, pi.y, pi.z)) {
        return BM_ERR_NONFINITE;
    }
    const uint32_t e0 = t->adj_ptr[i];
    const uint32_t e1 = t->adj_ptr[i + 1u];
    const uint32_t deg = e1 - e0;
    const uint8_t kind = t->ring_kind[i];
    const int want_theta = (theta_sum_out != NULL);

    float area_acc = 0.0f;
    v3f norm_acc = {0.0f, 0.0f, 0.0f};
    double theta_acc = 0.0;
    float diag_acc = 0.0f;
    v3f lx_acc = {0.0f, 0.0f, 0.0f};

    if (kind == BM_MESH_RING_CLOSED || kind == BM_MESH_RING_OPEN) {
        const uint32_t n_tri = (kind == BM_MESH_RING_CLOSED) ? deg : (deg - 1u);
        const uint32_t v0 = t->adj_col[e0];
        const v3f pv0 = load_v3(verts, v0);
        if (!finite3(pv0.x, pv0.y, pv0.z)) {
            return BM_ERR_NONFINITE;
        }
        v3f p_prev = pv0;
        float prev_right = 0.0f;
        float first_left = 0.0f;

        for (uint32_t k = 0u; k < n_tri; k++) {
            const int closing =
                (kind == BM_MESH_RING_CLOSED && k + 1u == n_tri);
            const v3f p_next =
                closing ? pv0 : load_v3(verts, t->adj_col[e0 + k + 1u]);
            float af = 0.0f, hc_j = 0.0f, hc_k = 0.0f;
            double ti = 0.0;
            v3f nf = {0.0f, 0.0f, 0.0f};
            bm_status st = tri_contrib_at_i(pi, p_prev, p_next, &af, &nf,
                                            want_theta ? &ti : NULL, &hc_j,
                                            &hc_k);
            if (st != BM_OK) {
                return st;
            }
            area_acc += af;
            norm_acc.x += nf.x;
            norm_acc.y += nf.y;
            norm_acc.z += nf.z;
            if (want_theta) {
                theta_acc += ti;
            }

            // hc_k is opposite (i, v_k); hc_j is opposite (i, v_{k+1}).
            if (k == 0u) {
                if (kind == BM_MESH_RING_OPEN) {
                    const float w0 = clampf_val(hc_k, 0.0f, cot_clamp);
                    if (edge_w_row != NULL) {
                        edge_w_row[0] = w0;
                    }
                    diag_acc += w0;
                    lx_acc.x = fmaf(w0, pi.x - pv0.x, lx_acc.x);
                    lx_acc.y = fmaf(w0, pi.y - pv0.y, lx_acc.y);
                    lx_acc.z = fmaf(w0, pi.z - pv0.z, lx_acc.z);
                } else {
                    first_left = hc_k;
                }
            } else {
                const float wt = clampf_val(prev_right + hc_k, 0.0f, cot_clamp);
                if (edge_w_row != NULL) {
                    edge_w_row[k] = wt;
                }
                diag_acc += wt;
                lx_acc.x = fmaf(wt, pi.x - p_prev.x, lx_acc.x);
                lx_acc.y = fmaf(wt, pi.y - p_prev.y, lx_acc.y);
                lx_acc.z = fmaf(wt, pi.z - p_prev.z, lx_acc.z);
            }
            prev_right = hc_j;
            p_prev = p_next;
        }

        if (kind == BM_MESH_RING_CLOSED) {
            const float w0 =
                clampf_val(prev_right + first_left, 0.0f, cot_clamp);
            if (edge_w_row != NULL) {
                edge_w_row[0] = w0;
            }
            diag_acc += w0;
            lx_acc.x = fmaf(w0, pi.x - pv0.x, lx_acc.x);
            lx_acc.y = fmaf(w0, pi.y - pv0.y, lx_acc.y);
            lx_acc.z = fmaf(w0, pi.z - pv0.z, lx_acc.z);
        } else {
            const float wl = clampf_val(prev_right, 0.0f, cot_clamp);
            if (edge_w_row != NULL) {
                edge_w_row[deg - 1u] = wl;
            }
            diag_acc += wl;
            lx_acc.x = fmaf(wl, pi.x - p_prev.x, lx_acc.x);
            lx_acc.y = fmaf(wl, pi.y - p_prev.y, lx_acc.y);
            lx_acc.z = fmaf(wl, pi.z - p_prev.z, lx_acc.z);
        }
    } else {
        // General / non-manifold / isolated fallback over vf_ptr..vf_fc.
        const uint32_t f0 = t->vf_ptr[i];
        const uint32_t f1 = t->vf_ptr[i + 1u];
        if (f0 == f1) {
            return BM_ERR_RANGE;
        }
        float stack_w[64];
        float *wtmp = stack_w;
        if (deg > 64u) {
            wtmp = (float *)calloc(deg, sizeof(float));
            if (wtmp == NULL) {
                return BM_ERR_MEMORY;
            }
        } else {
            memset(wtmp, 0, deg * sizeof(float));
        }

        for (uint32_t idx = f0; idx < f1; idx++) {
            const uint32_t fc = t->vf_fc[idx];
            const uint32_t f = fc >> 2;
            const uint32_t c = fc & 3u;
            const uint32_t *tri = t->faces + 3u * (size_t)f;
            const uint32_t j = tri[(c + 1u) % 3u];
            const uint32_t k = tri[(c + 2u) % 3u];
            const v3f pj = load_v3(verts, j);
            const v3f pk = load_v3(verts, k);
            float af = 0.0f, hc_j = 0.0f, hc_k = 0.0f;
            double ti = 0.0;
            v3f nf = {0.0f, 0.0f, 0.0f};
            bm_status st = tri_contrib_at_i(pi, pj, pk, &af, &nf,
                                            want_theta ? &ti : NULL, &hc_j,
                                            &hc_k);
            if (st != BM_OK) {
                if (wtmp != stack_w) {
                    free(wtmp);
                }
                return st;
            }
            area_acc += af;
            norm_acc.x += nf.x;
            norm_acc.y += nf.y;
            norm_acc.z += nf.z;
            if (want_theta) {
                theta_acc += ti;
            }
            for (uint32_t r = 0u; r < deg; r++) {
                if (t->adj_col[e0 + r] == j) {
                    wtmp[r] += hc_k;
                } else if (t->adj_col[e0 + r] == k) {
                    wtmp[r] += hc_j;
                }
            }
        }
        for (uint32_t r = 0u; r < deg; r++) {
            const float wr = clampf_val(wtmp[r], 0.0f, cot_clamp);
            if (edge_w_row != NULL) {
                edge_w_row[r] = wr;
            }
            diag_acc += wr;
            const v3f pj = load_v3(verts, t->adj_col[e0 + r]);
            lx_acc.x = fmaf(wr, pi.x - pj.x, lx_acc.x);
            lx_acc.y = fmaf(wr, pi.y - pj.y, lx_acc.y);
            lx_acc.z = fmaf(wr, pi.z - pj.z, lx_acc.z);
        }
        if (wtmp != stack_w) {
            free(wtmp);
        }
    }

    if (!isfinite(area_acc) || !isfinite(diag_acc) || !isfinite(theta_acc) ||
        !finite3(norm_acc.x, norm_acc.y, norm_acc.z) ||
        !finite3(lx_acc.x, lx_acc.y, lx_acc.z)) {
        return BM_ERR_NONFINITE;
    }
    if (area_acc <= MESH_AREA_EPS) {
        return BM_ERR_RANGE;
    }
    *diag_out = diag_acc;
    *area_out = area_acc;
    *norm_out = norm_acc;
    if (theta_sum_out != NULL) {
        *theta_sum_out = theta_acc;
    }
    *lx_out = lx_acc;
    return BM_OK;
}

// Exact right-handed 3x3 polar SVD rotation:
// Given S = U * Sigma * V^T (row-major 3x3), computes
// R = V * diag(1, 1, det(V * U^T)) * U^T with R^T * R == I and det(R) == +1.
static void polar_svd_3x3_f32(const float S_in[9], float R_out[9])
{
    double scale = 0.0;
    for (int i = 0; i < 9; i++) {
        double a = fabs((double)S_in[i]);
        if (a > scale) {
            scale = a;
        }
    }
    if (!(scale > 1.0e-30)) {
        R_out[0] = 1.0f; R_out[1] = 0.0f; R_out[2] = 0.0f;
        R_out[3] = 0.0f; R_out[4] = 1.0f; R_out[5] = 0.0f;
        R_out[6] = 0.0f; R_out[7] = 0.0f; R_out[8] = 1.0f;
        return;
    }
    const double inv_s = 1.0 / scale;
    double S[9];
    for (int i = 0; i < 9; i++) {
        S[i] = (double)S_in[i] * inv_s;
    }

    // Form symmetric A = S^T * S.
    double a00 = S[0] * S[0] + S[3] * S[3] + S[6] * S[6];
    double a01 = S[0] * S[1] + S[3] * S[4] + S[6] * S[7];
    double a02 = S[0] * S[2] + S[3] * S[5] + S[6] * S[8];
    double a11 = S[1] * S[1] + S[4] * S[4] + S[7] * S[7];
    double a12 = S[1] * S[2] + S[4] * S[5] + S[7] * S[8];
    double a22 = S[2] * S[2] + S[5] * S[5] + S[8] * S[8];

    // V stored as columns v[col][row], initialized to I_3 (det(V) = +1).
    double V[3][3] = {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

    // 8 sweeps of symmetric cyclic Jacobi on A.
    for (int sw = 0; sw < 8; sw++) {
        // Pair (0, 1)
        if (fabs(a01) > 1.0e-15) {
            double tau = (a11 - a00) / (2.0 * a01);
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t);
            double s = t * c;
            double na00 = c * c * a00 - 2.0 * s * c * a01 + s * s * a11;
            double na11 = s * s * a00 + 2.0 * s * c * a01 + c * c * a11;
            double na02 = c * a02 - s * a12;
            double na12 = s * a02 + c * a12;
            a00 = na00; a11 = na11; a01 = 0.0; a02 = na02; a12 = na12;
            for (int r = 0; r < 3; r++) {
                double v0 = V[0][r], v1 = V[1][r];
                V[0][r] = c * v0 - s * v1;
                V[1][r] = s * v0 + c * v1;
            }
        }
        // Pair (0, 2)
        if (fabs(a02) > 1.0e-15) {
            double tau = (a22 - a00) / (2.0 * a02);
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t);
            double s = t * c;
            double na00 = c * c * a00 - 2.0 * s * c * a02 + s * s * a22;
            double na22 = s * s * a00 + 2.0 * s * c * a02 + c * c * a22;
            double na01 = c * a01 - s * a12;
            double na12 = s * a01 + c * a12;
            a00 = na00; a22 = na22; a02 = 0.0; a01 = na01; a12 = na12;
            for (int r = 0; r < 3; r++) {
                double v0 = V[0][r], v2 = V[2][r];
                V[0][r] = c * v0 - s * v2;
                V[2][r] = s * v0 + c * v2;
            }
        }
        // Pair (1, 2)
        if (fabs(a12) > 1.0e-15) {
            double tau = (a22 - a11) / (2.0 * a12);
            double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                    : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
            double c = 1.0 / sqrt(1.0 + t * t);
            double s = t * c;
            double na11 = c * c * a11 - 2.0 * s * c * a12 + s * s * a22;
            double na22 = s * s * a11 + 2.0 * s * c * a12 + c * c * a22;
            double na01 = c * a01 - s * a02;
            double na02 = s * a01 + c * a02;
            a11 = na11; a22 = na22; a12 = 0.0; a01 = na01; a02 = na02;
            for (int r = 0; r < 3; r++) {
                double v1 = V[1][r], v2 = V[2][r];
                V[1][r] = c * v1 - s * v2;
                V[2][r] = s * v1 + c * v2;
            }
        }
    }

    // Sort eigenvalues descending while preserving det(V) == +1.
    double ev[3] = {a00, a11, a22};
    int swaps = 0;
    if (ev[0] < ev[1]) {
        double te = ev[0]; ev[0] = ev[1]; ev[1] = te;
        for (int r = 0; r < 3; r++) {
            double tv = V[0][r]; V[0][r] = V[1][r]; V[1][r] = tv;
        }
        swaps++;
    }
    if (ev[0] < ev[2]) {
        double te = ev[0]; ev[0] = ev[2]; ev[2] = te;
        for (int r = 0; r < 3; r++) {
            double tv = V[0][r]; V[0][r] = V[2][r]; V[2][r] = tv;
        }
        swaps++;
    }
    if (ev[1] < ev[2]) {
        double te = ev[1]; ev[1] = ev[2]; ev[2] = te;
        for (int r = 0; r < 3; r++) {
            double tv = V[1][r]; V[1][r] = V[2][r]; V[2][r] = tv;
        }
        swaps++;
    }
    if ((swaps & 1) != 0) {
        V[2][0] = -V[2][0];
        V[2][1] = -V[2][1];
        V[2][2] = -V[2][2];
    }

    // Form B = S * V (columns b0, b1).
    double b0[3], b1[3];
    for (int r = 0; r < 3; r++) {
        b0[r] = S[r * 3 + 0] * V[0][0] + S[r * 3 + 1] * V[0][1] +
                S[r * 3 + 2] * V[0][2];
        b1[r] = S[r * 3 + 0] * V[1][0] + S[r * 3 + 1] * V[1][1] +
                S[r * 3 + 2] * V[1][2];
    }

    // Orthonormalize U with det(U) == +1 so R = V * U^T has det(R) == +1
    // and flips only the smallest singular value when det(S) < 0.
    double n0 = sqrt(b0[0] * b0[0] + b0[1] * b0[1] + b0[2] * b0[2]);
    if (!(n0 > 1.0e-12)) {
        R_out[0] = 1.0f; R_out[1] = 0.0f; R_out[2] = 0.0f;
        R_out[3] = 0.0f; R_out[4] = 1.0f; R_out[5] = 0.0f;
        R_out[6] = 0.0f; R_out[7] = 0.0f; R_out[8] = 1.0f;
        return;
    }
    double u0[3] = {b0[0] / n0, b0[1] / n0, b0[2] / n0};
    double d01 = b1[0] * u0[0] + b1[1] * u0[1] + b1[2] * u0[2];
    b1[0] -= d01 * u0[0];
    b1[1] -= d01 * u0[1];
    b1[2] -= d01 * u0[2];
    double n1 = sqrt(b1[0] * b1[0] + b1[1] * b1[1] + b1[2] * b1[2]);
    double u1[3];
    if (n1 > 1.0e-12) {
        u1[0] = b1[0] / n1;
        u1[1] = b1[1] / n1;
        u1[2] = b1[2] / n1;
    } else {
        // Rank-1 S: pick axis least aligned with u0.
        double ax = fabs(u0[0]), ay = fabs(u0[1]), az = fabs(u0[2]);
        double e[3] = {0.0, 0.0, 0.0};
        if (ax <= ay && ax <= az) {
            e[0] = 1.0;
        } else if (ay <= az) {
            e[1] = 1.0;
        } else {
            e[2] = 1.0;
        }
        u1[0] = u0[1] * e[2] - u0[2] * e[1];
        u1[1] = u0[2] * e[0] - u0[0] * e[2];
        u1[2] = u0[0] * e[1] - u0[1] * e[0];
        double nl = sqrt(u1[0] * u1[0] + u1[1] * u1[1] + u1[2] * u1[2]);
        u1[0] /= nl;
        u1[1] /= nl;
        u1[2] /= nl;
    }
    double u2[3] = {u0[1] * u1[2] - u0[2] * u1[1],
                    u0[2] * u1[0] - u0[0] * u1[2],
                    u0[0] * u1[1] - u0[1] * u1[0]};

    // Re-orthonormalize V[2] = cross(V[0], V[1]) for full machine precision.
    V[2][0] = V[0][1] * V[1][2] - V[0][2] * V[1][1];
    V[2][1] = V[0][2] * V[1][0] - V[0][0] * V[1][2];
    V[2][2] = V[0][0] * V[1][1] - V[0][1] * V[1][0];

    // R = V * U^T => R[r, c] = V[0][r]*u0[c] + V[1][r]*u1[c] + V[2][r]*u2[c].
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) {
            double v = V[0][r] * u0[c] + V[1][r] * u1[c] + V[2][r] * u2[c];
            R_out[r * 3 + c] = (float)v;
        }
    }
}

// ---------------------------------------------------------------------------
// Pillar 1a: Cotangent Laplacian Range Worker & Public CPU API
// ---------------------------------------------------------------------------

typedef struct cotan_job {
    const bm_mesh_topo *topo;
    const float *verts;
    float *edge_w;
    float *diag;
    float *area;
    float cot_clamp;
    uint32_t v_start;
    uint32_t v_end;
    uint32_t n_parts;
    double part_area[BM_MESH_MAX_THREADS];
    int err;
} cotan_job;

static void cotan_worker(void *raw, uint32_t tid)
{
    cotan_job *j = (cotan_job *)raw;
    const uint32_t span = j->v_end - j->v_start;
    const uint32_t v0 =
        j->v_start + (uint32_t)(((uint64_t)span * tid) / j->n_parts);
    const uint32_t v1 =
        j->v_start + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->n_parts);
    double sum_a = 0.0;
    for (uint32_t i = v0; i < v1; i++) {
        float diag_i = 0.0f, area_i = 0.0f;
        v3f norm_i, lx_i;
        bm_status st = eval_vertex_ddg(
            j->topo, j->verts, i, j->cot_clamp,
            j->edge_w + j->topo->adj_ptr[i], &diag_i, &area_i, &norm_i, NULL,
            &lx_i);
        if (st != BM_OK) {
            atomic_record_err(&j->err, st);
            return;
        }
        j->diag[i] = diag_i;
        if (j->area != NULL) {
            j->area[i] = area_i;
        }
        sum_a += (double)area_i;
    }
    j->part_area[tid] = sum_a;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_cotan_range(
    const bm_mesh_topo *topo, const float *verts, float *edge_w_out,
    float *diag_out, float *area_out, float cot_clamp, uint32_t v_start,
    uint32_t v_end, uint32_t threads, double *total_area_out)
{
    if (v_start >= v_end) {
        if (total_area_out != NULL) {
            *total_area_out = 0.0;
        }
        return BM_OK;
    }
    const uint32_t nt = resolve_threads(threads, v_end - v_start, 512u);
    cotan_job job;
    memset(&job, 0, sizeof job);
    job.topo = topo;
    job.verts = verts;
    job.edge_w = edge_w_out;
    job.diag = diag_out;
    job.area = area_out;
    job.cot_clamp = cot_clamp;
    job.v_start = v_start;
    job.v_end = v_end;
    job.n_parts = nt;
    if (nt > 1u) {
        bm_sme_pool_run(cotan_worker, &job, nt);
    } else {
        cotan_worker(&job, 0u);
    }
    if (job.err != BM_OK) {
        return (bm_status)job.err;
    }
    if (total_area_out != NULL) {
        double s = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            s += job.part_area[t];
        }
        *total_area_out = s;
    }
    return BM_OK;
}

bm_status bm_cpu_mesh_cotan_laplacian_f32(const bm_mesh_topo *topo,
                                          const float *verts,
                                          float *edge_w_out, float *diag_out,
                                          float *area_out,
                                          const bm_mesh_params *params,
                                          bm_mesh_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    bm_status st = bm_mesh_params_check(params, 0u);
    if (st != BM_OK) {
        return st;
    }
    st = topo_fast_check(topo);
    if (st != BM_OK) {
        return st;
    }
    if (verts == NULL || edge_w_out == NULL || diag_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t v_b = (size_t)topo->n_verts * 3u * sizeof(float);
    const size_t w_b = (size_t)topo->nnz_off * sizeof(float);
    const size_t s_b = (size_t)topo->n_verts * sizeof(float);
    void *outs[3] = {edge_w_out, diag_out, area_out};
    size_t olens[3] = {w_b, s_b, area_out != NULL ? s_b : 0u};
    const void *ins[1] = {verts};
    size_t ilens[1] = {v_b};
    st = check_m_x_n_ptr_overlaps(outs, olens, 3, ins, ilens, 1);
    if (st != BM_OK) {
        return st;
    }

    const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                ? params->cot_clamp
                                : BM_MESH_DEFAULT_COT_CLAMP;
    const uint32_t req_t = params != NULL ? params->threads : 0u;
    double tot_a = 0.0;
    st = bm_cpu_mesh_cotan_range(topo, verts, edge_w_out, diag_out, area_out,
                                 cot_clamp, 0u, topo->n_verts, req_t, &tot_a);
    if (st == BM_OK && info != NULL) {
        info->cpu_verts = topo->n_verts;
        info->energy = tot_a;
        info->converged = 1;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 1b: Curvature, Areas, & Normals Range Worker & Public CPU API
// ---------------------------------------------------------------------------

typedef struct curv_job {
    const bm_mesh_topo *topo;
    const float *verts;
    float *area;
    float *normals;
    float *mean_h;
    float *gauss_k;
    float *lap;
    float cot_clamp;
    int bnd_pi;
    uint32_t v_start;
    uint32_t v_end;
    uint32_t n_parts;
    double part_area[BM_MESH_MAX_THREADS];
    double part_euler[BM_MESH_MAX_THREADS];
    int err;
} curv_job;

static void curv_worker(void *raw, uint32_t tid)
{
    curv_job *j = (curv_job *)raw;
    const uint32_t span = j->v_end - j->v_start;
    const uint32_t v0 =
        j->v_start + (uint32_t)(((uint64_t)span * tid) / j->n_parts);
    const uint32_t v1 =
        j->v_start + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->n_parts);
    double sum_a = 0.0;
    double sum_e = 0.0;
    for (uint32_t i = v0; i < v1; i++) {
        float diag_i = 0.0f, area_i = 0.0f;
        double theta_i = 0.0;
        v3f norm_i, lx_i;
        bm_status st =
            eval_vertex_ddg(j->topo, j->verts, i, j->cot_clamp, NULL, &diag_i,
                            &area_i, &norm_i, &theta_i, &lx_i);
        if (st != BM_OK) {
            atomic_record_err(&j->err, st);
            return;
        }
        const float nlen = sqrtf(v3_dot(norm_i, norm_i));
        float nx = 0.0f, ny = 0.0f, nz = 0.0f;
        if (nlen > MESH_AREA_EPS) {
            const float inv_n = 1.0f / nlen;
            nx = norm_i.x * inv_n;
            ny = norm_i.y * inv_n;
            nz = norm_i.z * inv_n;
        }
        const float lx_len = sqrtf(v3_dot(lx_i, lx_i));
        const float hi = lx_len / (2.0f * area_i);
        const double target_ang =
            (j->bnd_pi && j->topo->is_boundary[i] != 0u) ? MESH_PI
                                                         : MESH_TWO_PI;
        const double defect = target_ang - theta_i;
        const float ki = (float)(defect / (double)area_i);
        if (!isfinite(hi) || !isfinite(ki) || !finite3(nx, ny, nz)) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
        if (j->area != NULL) {
            j->area[i] = area_i;
        }
        if (j->normals != NULL) {
            j->normals[3u * (size_t)i + 0u] = nx;
            j->normals[3u * (size_t)i + 1u] = ny;
            j->normals[3u * (size_t)i + 2u] = nz;
        }
        if (j->mean_h != NULL) {
            j->mean_h[i] = hi;
        }
        if (j->gauss_k != NULL) {
            j->gauss_k[i] = ki;
        }
        if (j->lap != NULL) {
            j->lap[3u * (size_t)i + 0u] = lx_i.x;
            j->lap[3u * (size_t)i + 1u] = lx_i.y;
            j->lap[3u * (size_t)i + 2u] = lx_i.z;
        }
        sum_a += (double)area_i;
        sum_e += defect;
    }
    j->part_area[tid] = sum_a;
    j->part_euler[tid] = sum_e;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_curvature_range(
    const bm_mesh_topo *topo, const float *verts, float *area_out,
    float *normals_out, float *mean_curv_out, float *gauss_curv_out,
    float *laplacian_out, float cot_clamp, int bnd_pi, uint32_t v_start,
    uint32_t v_end, uint32_t threads, double *total_area_out,
    double *euler_out)
{
    if (v_start >= v_end) {
        if (total_area_out != NULL) {
            *total_area_out = 0.0;
        }
        if (euler_out != NULL) {
            *euler_out = 0.0;
        }
        return BM_OK;
    }
    const uint32_t nt = resolve_threads(threads, v_end - v_start, 512u);
    curv_job job;
    memset(&job, 0, sizeof job);
    job.topo = topo;
    job.verts = verts;
    job.area = area_out;
    job.normals = normals_out;
    job.mean_h = mean_curv_out;
    job.gauss_k = gauss_curv_out;
    job.lap = laplacian_out;
    job.cot_clamp = cot_clamp;
    job.bnd_pi = bnd_pi;
    job.v_start = v_start;
    job.v_end = v_end;
    job.n_parts = nt;
    if (nt > 1u) {
        bm_sme_pool_run(curv_worker, &job, nt);
    } else {
        curv_worker(&job, 0u);
    }
    if (job.err != BM_OK) {
        return (bm_status)job.err;
    }
    double sa = 0.0, se = 0.0;
    for (uint32_t t = 0u; t < nt; t++) {
        sa += job.part_area[t];
        se += job.part_euler[t];
    }
    if (total_area_out != NULL) {
        *total_area_out = sa;
    }
    if (euler_out != NULL) {
        *euler_out = se;
    }
    return BM_OK;
}

bm_status bm_cpu_mesh_curvature_f32(const bm_mesh_topo *topo,
                                    const float *verts, float *area_out,
                                    float *normals_out, float *mean_curv_out,
                                    float *gauss_curv_out, float *laplacian_out,
                                    const bm_mesh_params *params,
                                    bm_mesh_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    bm_status st = bm_mesh_params_check(params, BM_MESH_FLAG_BOUNDARY_GAUSS_PI);
    if (st != BM_OK) {
        return st;
    }
    st = topo_fast_check(topo);
    if (st != BM_OK) {
        return st;
    }
    if (verts == NULL ||
        (area_out == NULL && normals_out == NULL && mean_curv_out == NULL &&
         gauss_curv_out == NULL && laplacian_out == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t s_b = (size_t)topo->n_verts * sizeof(float);
    const size_t v_b = (size_t)topo->n_verts * 3u * sizeof(float);
    void *outs[5] = {area_out, normals_out, mean_curv_out, gauss_curv_out,
                     laplacian_out};
    size_t olens[5] = {area_out != NULL ? s_b : 0u,
                       normals_out != NULL ? v_b : 0u,
                       mean_curv_out != NULL ? s_b : 0u,
                       gauss_curv_out != NULL ? s_b : 0u,
                       laplacian_out != NULL ? v_b : 0u};
    const void *ins[1] = {verts};
    size_t ilens[1] = {v_b};
    st = check_m_x_n_ptr_overlaps(outs, olens, 5, ins, ilens, 1);
    if (st != BM_OK) {
        return st;
    }

    const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                ? params->cot_clamp
                                : BM_MESH_DEFAULT_COT_CLAMP;
    const int bnd_pi =
        (params != NULL && (params->flags & BM_MESH_FLAG_BOUNDARY_GAUSS_PI) != 0u);
    const uint32_t req_t = params != NULL ? params->threads : 0u;
    double tot_a = 0.0, euler = 0.0;
    st = bm_cpu_mesh_curvature_range(topo, verts, area_out, normals_out,
                                     mean_curv_out, gauss_curv_out,
                                     laplacian_out, cot_clamp, bnd_pi, 0u,
                                     topo->n_verts, req_t, &tot_a, &euler);
    if (st == BM_OK && info != NULL) {
        info->cpu_verts = topo->n_verts;
        info->energy = tot_a;
        info->euler_integral = euler;
        info->converged = 1;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 1c: Cotangent Laplacian SpMV (1-Channel & 3-Channel NEON)
// ---------------------------------------------------------------------------

typedef struct spmv_job {
    const bm_mesh_topo *topo;
    const float *edge_w;
    const float *diag;
    const float *area;
    const float *x;
    float *y;
    uint32_t channels;
    float alpha;
    float beta;
    uint32_t v_start;
    uint32_t v_end;
    uint32_t n_parts;
    int err;
} spmv_job;

static void spmv_worker(void *raw, uint32_t tid)
{
    spmv_job *job = (spmv_job *)raw;
    const bm_mesh_topo *t = job->topo;
    const uint32_t span = job->v_end - job->v_start;
    const uint32_t v0 =
        job->v_start + (uint32_t)(((uint64_t)span * tid) / job->n_parts);
    const uint32_t v1 =
        job->v_start + (uint32_t)(((uint64_t)span * (tid + 1u)) / job->n_parts);
    const uint32_t *ap = t->adj_ptr;
    const uint32_t *ac = t->adj_col;
    const float *ew = job->edge_w;
    const float *dg = job->diag;
    const float *ar = job->area;
    const float *x = job->x;
    float *y = job->y;
    const float alpha = job->alpha;
    const float beta = job->beta;
    const int use_m = (alpha != 0.0f && ar != NULL);

    if (job->channels == 1u) {
        for (uint32_t i = v0; i < v1; i++) {
            const float xi = x[i];
            const float di = dg[i];
            const float ai = use_m ? ar[i] : 0.0f;
            float sum = 0.0f;
            const uint32_t e0 = ap[i];
            const uint32_t e1 = ap[i + 1u];
            for (uint32_t e = e0; e < e1; e++) {
                sum = fmaf(ew[e], x[ac[e]], sum);
            }
            const float lx = fmaf(di, xi, -sum);
            const float yi = use_m ? fmaf(alpha * ai, xi, beta * lx)
                                   : (beta * lx);
            if (!isfinite(yi)) {
                atomic_record_err(&job->err, BM_ERR_NONFINITE);
                return;
            }
            y[i] = yi;
        }
    } else {
        if (!use_m && beta == 1.0f) {
            for (uint32_t i = v0; i < v1; i++) {
                const float *xi = x + 3u * (size_t)i;
                const float di = dg[i];
                const uint32_t e0 = ap[i];
                const uint32_t e1 = ap[i + 1u];
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                for (uint32_t e = e0; e < e1; e++) {
                    const float w = ew[e];
                    const float *xj = x + 3u * (size_t)ac[e];
                    s0 = fmaf(w, xj[0], s0);
                    s1 = fmaf(w, xj[1], s1);
                    s2 = fmaf(w, xj[2], s2);
                }
                const float y0 = fmaf(di, xi[0], -s0);
                const float y1 = fmaf(di, xi[1], -s1);
                const float y2 = fmaf(di, xi[2], -s2);
                if (!finite3(y0, y1, y2)) {
                    atomic_record_err(&job->err, BM_ERR_NONFINITE);
                    return;
                }
                float *yi = y + 3u * (size_t)i;
                yi[0] = y0;
                yi[1] = y1;
                yi[2] = y2;
            }
        } else {
            for (uint32_t i = v0; i < v1; i++) {
                const float *xi = x + 3u * (size_t)i;
                const float di = dg[i];
                const float ma = use_m ? alpha * ar[i] : 0.0f;
                const uint32_t e0 = ap[i];
                const uint32_t e1 = ap[i + 1u];
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                for (uint32_t e = e0; e < e1; e++) {
                    const float w = ew[e];
                    const float *xj = x + 3u * (size_t)ac[e];
                    s0 = fmaf(w, xj[0], s0);
                    s1 = fmaf(w, xj[1], s1);
                    s2 = fmaf(w, xj[2], s2);
                }
                const float l0 = fmaf(di, xi[0], -s0);
                const float l1 = fmaf(di, xi[1], -s1);
                const float l2 = fmaf(di, xi[2], -s2);
                const float y0 = use_m ? fmaf(ma, xi[0], beta * l0) : beta * l0;
                const float y1 = use_m ? fmaf(ma, xi[1], beta * l1) : beta * l1;
                const float y2 = use_m ? fmaf(ma, xi[2], beta * l2) : beta * l2;
                if (!finite3(y0, y1, y2)) {
                    atomic_record_err(&job->err, BM_ERR_NONFINITE);
                    return;
                }
                float *yi = y + 3u * (size_t)i;
                yi[0] = y0;
                yi[1] = y1;
                yi[2] = y2;
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_spmv_range(
    const bm_mesh_topo *topo, const float *edge_w, const float *diag,
    const float *area, const float *x, float *y_out, uint32_t channels,
    float alpha, float beta, uint32_t v_start, uint32_t v_end, uint32_t threads)
{
    if (v_start >= v_end) {
        return BM_OK;
    }
    const uint32_t nt = resolve_threads(threads, v_end - v_start, 1024u);
    spmv_job job;
    memset(&job, 0, sizeof job);
    job.topo = topo;
    job.edge_w = edge_w;
    job.diag = diag;
    job.area = area;
    job.x = x;
    job.y = y_out;
    job.channels = channels;
    job.alpha = alpha;
    job.beta = beta;
    job.v_start = v_start;
    job.v_end = v_end;
    job.n_parts = nt;
    if (nt > 1u) {
        bm_sme_pool_run(spmv_worker, &job, nt);
    } else {
        spmv_worker(&job, 0u);
    }
    return (bm_status)job.err;
}

bm_status bm_cpu_mesh_laplacian_spmv_f32(const bm_mesh_topo *topo,
                                         const float *edge_w, const float *diag,
                                         const float *area, const float *x,
                                         float *y_out,
                                         const bm_mesh_spmv_params *params,
                                         bm_mesh_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    bm_status st = bm_mesh_spmv_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = topo_fast_check(topo);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t ch =
        (params != NULL && params->channels != 0u) ? params->channels : 3u;
    const float alpha = params != NULL ? params->alpha : 0.0f;
    const float beta = params != NULL ? params->beta : 1.0f;
    if (edge_w == NULL || diag == NULL || x == NULL || y_out == NULL ||
        (alpha != 0.0f && area == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t x_b = (size_t)topo->n_verts * ch * sizeof(float);
    const size_t w_b = (size_t)topo->nnz_off * sizeof(float);
    const size_t s_b = (size_t)topo->n_verts * sizeof(float);
    void *outs[1] = {y_out};
    size_t olens[1] = {x_b};
    const void *ins[4] = {edge_w, diag, area, x};
    size_t ilens[4] = {w_b, s_b, area != NULL ? s_b : 0u, x_b};
    st = check_m_x_n_ptr_overlaps(outs, olens, 1, ins, ilens, 4);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t req_t = params != NULL ? params->threads : 0u;
    st = bm_cpu_mesh_spmv_range(topo, edge_w, diag, area, x, y_out, ch, alpha,
                                beta, 0u, topo->n_verts, req_t);
    if (st == BM_OK && info != NULL) {
        info->cpu_verts = topo->n_verts;
        info->converged = 1;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Shared Parallel NEON PCG Building Blocks (1-Channel & 3-Channel)
// ---------------------------------------------------------------------------

typedef struct pcg_spmv_job {
    const bm_mesh_topo *topo;
    const float *edge_w;
    const float *diag;
    const float *area;
    const uint8_t *fixed;
    const float *p;
    float *q;
    uint32_t channels;
    float alpha_m; // mass weight (0 or 1)
    float beta_l;  // Laplacian weight (dt or 1)
    uint32_t pin_vertex; // UINT32_MAX if none (uses fixed[] instead)
    uint32_t n_parts;
    double part_pq[BM_MESH_MAX_THREADS][3];
} pcg_spmv_job;

static void pcg_spmv_worker(void *raw, uint32_t tid)
{
    pcg_spmv_job *j = (pcg_spmv_job *)raw;
    const bm_mesh_topo *t = j->topo;
    const uint32_t nv = t->n_verts;
    const uint32_t v0 = (uint32_t)(((uint64_t)nv * tid) / j->n_parts);
    const uint32_t v1 = (uint32_t)(((uint64_t)nv * (tid + 1u)) / j->n_parts);
    const uint32_t *ap = t->adj_ptr;
    const uint32_t *ac = t->adj_col;
    const float *ew = j->edge_w;
    const float *dg = j->diag;
    const float *ar = j->area;
    const uint8_t *fx = j->fixed;
    const float *p = j->p;
    float *q = j->q;
    const float am = j->alpha_m;
    const float bl = j->beta_l;
    const int use_m = (am != 0.0f && ar != NULL);
    const uint32_t pin = j->pin_vertex;

    if (j->channels == 1u) {
        double pq = 0.0;
        for (uint32_t i = v0; i < v1; i++) {
            if (i == pin || (fx != NULL && fx[i] != 0u)) {
                q[i] = 0.0f;
                continue;
            }
            const float pi = p[i];
            float sum = 0.0f;
            const uint32_t e0 = ap[i];
            const uint32_t e1 = ap[i + 1u];
            for (uint32_t e = e0; e < e1; e++) {
                sum = fmaf(ew[e], p[ac[e]], sum);
            }
            const float lx = fmaf(dg[i], pi, -sum);
            const float qi = use_m ? fmaf(am * ar[i], pi, bl * lx) : bl * lx;
            q[i] = qi;
            pq += (double)pi * (double)qi;
        }
        j->part_pq[tid][0] = pq;
    } else {
        double pq0 = 0.0, pq1 = 0.0, pq2 = 0.0;
        const uint32_t v_safe = nv > 0u ? nv - 1u : 0u;
        for (uint32_t i = v0; i < v1; i++) {
            float *qi = q + 3u * (size_t)i;
            if (i == pin || (fx != NULL && fx[i] != 0u)) {
                qi[0] = 0.0f; qi[1] = 0.0f; qi[2] = 0.0f;
                continue;
            }
            const float *pi = p + 3u * (size_t)i;
            const uint32_t e0 = ap[i];
            const uint32_t e1 = ap[i + 1u];
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (uint32_t e = e0; e < e1; e++) {
                const uint32_t nb = ac[e];
                const float *pj = p + 3u * (size_t)nb;
                float32x4_t vj;
                if (nb < v_safe) {
                    vj = vld1q_f32(pj);
                } else {
                    float tmp[4] = {pj[0], pj[1], pj[2], 0.0f};
                    vj = vld1q_f32(tmp);
                }
                acc = vfmaq_n_f32(acc, vj, ew[e]);
            }
            const float di = dg[i];
            const float ma = use_m ? (am * ar[i]) : 0.0f;
            const float l0 = fmaf(di, pi[0], -vgetq_lane_f32(acc, 0));
            const float l1 = fmaf(di, pi[1], -vgetq_lane_f32(acc, 1));
            const float l2 = fmaf(di, pi[2], -vgetq_lane_f32(acc, 2));
            const float q0 = use_m ? fmaf(ma, pi[0], bl * l0) : bl * l0;
            const float q1 = use_m ? fmaf(ma, pi[1], bl * l1) : bl * l1;
            const float q2 = use_m ? fmaf(ma, pi[2], bl * l2) : bl * l2;
            qi[0] = q0; qi[1] = q1; qi[2] = q2;
            pq0 += (double)pi[0] * (double)q0;
            pq1 += (double)pi[1] * (double)q1;
            pq2 += (double)pi[2] * (double)q2;
        }
        j->part_pq[tid][0] = pq0;
        j->part_pq[tid][1] = pq1;
        j->part_pq[tid][2] = pq2;
    }
}

typedef struct pcg_axpy_job {
    uint32_t nv;
    uint32_t channels;
    uint32_t n_parts;
    const float *inv_d;
    const float *q;
    float *x;
    float *r;
    float *p;
    float alpha[3];
    float beta[3];
    int mode; // 0 = upd_xr + r2/rz, 1 = upd_p
    double part_r2[BM_MESH_MAX_THREADS][3];
    double part_rz[BM_MESH_MAX_THREADS][3];
} pcg_axpy_job;

static void pcg_axpy_worker(void *raw, uint32_t tid)
{
    pcg_axpy_job *j = (pcg_axpy_job *)raw;
    const uint32_t v0 = (uint32_t)(((uint64_t)j->nv * tid) / j->n_parts);
    const uint32_t v1 = (uint32_t)(((uint64_t)j->nv * (tid + 1u)) / j->n_parts);
    const float *id = j->inv_d;

    if (j->mode == 0) {
        if (j->channels == 1u) {
            const float a = j->alpha[0];
            float *x = j->x, *r = j->r;
            const float *p = j->p, *q = j->q;
            double r2 = 0.0, rz = 0.0;
            uint32_t i = v0;
            const float32x4_t va = vdupq_n_f32(a);
            const float32x4_t vna = vdupq_n_f32(-a);
            for (; i + 4u <= v1; i += 4u) {
                float32x4_t vx = vfmaq_f32(vld1q_f32(x + i), va, vld1q_f32(p + i));
                float32x4_t vr = vfmaq_f32(vld1q_f32(r + i), vna, vld1q_f32(q + i));
                float32x4_t vd = vld1q_f32(id + i);
                vst1q_f32(x + i, vx);
                vst1q_f32(r + i, vr);
                float32x4_t vr2 = vmulq_f32(vr, vr);
                float32x4_t vrz = vmulq_f32(vr2, vd);
                r2 += (double)vgetq_lane_f32(vr2, 0) +
                      (double)vgetq_lane_f32(vr2, 1) +
                      (double)vgetq_lane_f32(vr2, 2) +
                      (double)vgetq_lane_f32(vr2, 3);
                rz += (double)vgetq_lane_f32(vrz, 0) +
                      (double)vgetq_lane_f32(vrz, 1) +
                      (double)vgetq_lane_f32(vrz, 2) +
                      (double)vgetq_lane_f32(vrz, 3);
            }
            for (; i < v1; i++) {
                x[i] = fmaf(a, p[i], x[i]);
                const float ri = fmaf(-a, q[i], r[i]);
                r[i] = ri;
                const double ri2 = (double)ri * (double)ri;
                r2 += ri2;
                rz += ri2 * (double)id[i];
            }
            j->part_r2[tid][0] = r2;
            j->part_rz[tid][0] = rz;
        } else {
            const float a0 = j->alpha[0], a1 = j->alpha[1], a2 = j->alpha[2];
            double r20 = 0.0, r21 = 0.0, r22 = 0.0;
            double rz0 = 0.0, rz1 = 0.0, rz2 = 0.0;
            for (uint32_t i = v0; i < v1; i++) {
                const size_t o = 3u * (size_t)i;
                const float idi = id[i];
                j->x[o + 0u] = fmaf(a0, j->p[o + 0u], j->x[o + 0u]);
                j->x[o + 1u] = fmaf(a1, j->p[o + 1u], j->x[o + 1u]);
                j->x[o + 2u] = fmaf(a2, j->p[o + 2u], j->x[o + 2u]);
                const float ri0 = fmaf(-a0, j->q[o + 0u], j->r[o + 0u]);
                const float ri1 = fmaf(-a1, j->q[o + 1u], j->r[o + 1u]);
                const float ri2 = fmaf(-a2, j->q[o + 2u], j->r[o + 2u]);
                j->r[o + 0u] = ri0;
                j->r[o + 1u] = ri1;
                j->r[o + 2u] = ri2;
                const double d0 = (double)ri0 * (double)ri0;
                const double d1 = (double)ri1 * (double)ri1;
                const double d2 = (double)ri2 * (double)ri2;
                r20 += d0; r21 += d1; r22 += d2;
                rz0 += d0 * (double)idi;
                rz1 += d1 * (double)idi;
                rz2 += d2 * (double)idi;
            }
            j->part_r2[tid][0] = r20;
            j->part_r2[tid][1] = r21;
            j->part_r2[tid][2] = r22;
            j->part_rz[tid][0] = rz0;
            j->part_rz[tid][1] = rz1;
            j->part_rz[tid][2] = rz2;
        }
    } else {
        if (j->channels == 1u) {
            const float b = j->beta[0];
            const float32x4_t vb = vdupq_n_f32(b);
            uint32_t i = v0;
            for (; i + 4u <= v1; i += 4u) {
                float32x4_t vz = vmulq_f32(vld1q_f32(id + i), vld1q_f32(j->r + i));
                float32x4_t vp = vfmaq_f32(vz, vb, vld1q_f32(j->p + i));
                vst1q_f32(j->p + i, vp);
            }
            for (; i < v1; i++) {
                j->p[i] = fmaf(b, j->p[i], id[i] * j->r[i]);
            }
        } else {
            const float b0 = j->beta[0], b1 = j->beta[1], b2 = j->beta[2];
            for (uint32_t i = v0; i < v1; i++) {
                const size_t o = 3u * (size_t)i;
                const float idi = id[i];
                j->p[o + 0u] = fmaf(b0, j->p[o + 0u], idi * j->r[o + 0u]);
                j->p[o + 1u] = fmaf(b1, j->p[o + 1u], idi * j->r[o + 1u]);
                j->p[o + 2u] = fmaf(b2, j->p[o + 2u], idi * j->r[o + 2u]);
            }
        }
    }
}

// Generic 1-channel or 3-channel Jacobi PCG solver for
//   (alpha_m * M + beta_l * L) x = rhs  on free vertices.
// Caller supplies initialized x_io (with fixed vertices already set to target
// values), rhs (zeroed on fixed vertices, with boundary shifts already added),
// and scratch r, p, q, inv_d (each sized nv * channels floats, except inv_d[nv]).
static bm_status cpu_mesh_pcg_core(
    const bm_mesh_topo *t, const float *edge_w, const float *diag,
    const float *area, const uint8_t *fixed, uint32_t pin_vertex,
    uint32_t channels, float alpha_m, float beta_l, const float *rhs,
    float *x_io, float *r, float *p, float *q, float *inv_d,
    uint32_t max_iters, double rtol, int fixed_iters, uint32_t nt,
    uint32_t *iters_out, int *conv_out, double *rel_res_out)
{
    const uint32_t nv = t->n_verts;
    const int use_m = (alpha_m != 0.0f && area != NULL);

    // Build Jacobi inverse diagonal (0 on fixed/pinned vertices).
    for (uint32_t i = 0u; i < nv; i++) {
        if (i == pin_vertex || (fixed != NULL && fixed[i] != 0u)) {
            inv_d[i] = 0.0f;
        } else {
            const float d =
                use_m ? fmaf(alpha_m, area[i], beta_l * diag[i])
                      : (beta_l * diag[i]);
            inv_d[i] = (d > 1.0e-30f) ? (1.0f / d) : 0.0f;
        }
    }

    // Compute initial q = A * x_0 (temporarily using p = x_io with fixed masked
    // out because boundary shifts are already folded into rhs).
    const size_t total_el = (size_t)nv * channels;
    for (uint32_t i = 0u; i < nv; i++) {
        const int is_fx =
            (i == pin_vertex || (fixed != NULL && fixed[i] != 0u));
        for (uint32_t c = 0u; c < channels; c++) {
            p[(size_t)i * channels + c] =
                is_fx ? 0.0f : x_io[(size_t)i * channels + c];
        }
    }

    pcg_spmv_job sjob;
    memset(&sjob, 0, sizeof sjob);
    sjob.topo = t;
    sjob.edge_w = edge_w;
    sjob.diag = diag;
    sjob.area = area;
    sjob.fixed = fixed;
    sjob.p = p;
    sjob.q = q;
    sjob.channels = channels;
    sjob.alpha_m = alpha_m;
    sjob.beta_l = beta_l;
    sjob.pin_vertex = pin_vertex;
    sjob.n_parts = nt;
    if (nt > 1u) {
        bm_sme_pool_run(pcg_spmv_worker, &sjob, nt);
    } else {
        pcg_spmv_worker(&sjob, 0u);
    }

    double b2[3] = {0.0, 0.0, 0.0};
    double r2[3] = {0.0, 0.0, 0.0};
    double rz[3] = {0.0, 0.0, 0.0};
    for (uint32_t i = 0u; i < nv; i++) {
        const int is_fx =
            (i == pin_vertex || (fixed != NULL && fixed[i] != 0u));
        const float idi = inv_d[i];
        for (uint32_t c = 0u; c < channels; c++) {
            const size_t idx = (size_t)i * channels + c;
            if (is_fx) {
                r[idx] = 0.0f;
                p[idx] = 0.0f;
            } else {
                const float bi = rhs[idx];
                const float ri = bi - q[idx];
                if (!isfinite(bi) || !isfinite(ri)) {
                    return BM_ERR_NONFINITE;
                }
                r[idx] = ri;
                const float zi = idi * ri;
                p[idx] = zi;
                b2[c] += (double)bi * (double)bi;
                r2[c] += (double)ri * (double)ri;
                rz[c] += (double)ri * (double)zi;
            }
        }
    }

    const double rtol2 = rtol * rtol;
    double tol2[3] = {0.0, 0.0, 0.0};
    int done[3] = {1, 1, 1};
    double b2_all = 0.0, r2_all = 0.0;
    for (uint32_t c = 0u; c < channels; c++) {
        b2_all += b2[c];
        r2_all += r2[c];
        tol2[c] = rtol2 * (b2[c] > 0.0 ? b2[c] : 1.0);
        done[c] = (r2[c] <= tol2[c]) ? 1 : 0;
    }

    if (!fixed_iters && done[0] && done[1] && done[2]) {
        *iters_out = 0u;
        *conv_out = 1;
        *rel_res_out =
            b2_all > 0.0 ? sqrt(r2_all / b2_all) : sqrt(r2_all);
        return BM_OK;
    }

    pcg_axpy_job ajob;
    memset(&ajob, 0, sizeof ajob);
    ajob.nv = nv;
    ajob.channels = channels;
    ajob.n_parts = nt;
    ajob.inv_d = inv_d;
    ajob.q = q;
    ajob.x = x_io;
    ajob.r = r;
    ajob.p = p;

    uint32_t it = 0u;
    int converged = 0;
    for (it = 0u; it < max_iters; it++) {
        if (nt > 1u) {
            bm_sme_pool_run(pcg_spmv_worker, &sjob, nt);
        } else {
            pcg_spmv_worker(&sjob, 0u);
        }
        double pq[3] = {0.0, 0.0, 0.0};
        for (uint32_t t_idx = 0u; t_idx < nt; t_idx++) {
            for (uint32_t c = 0u; c < channels; c++) {
                pq[c] += sjob.part_pq[t_idx][c];
            }
        }
        int breakdown = 0;
        for (uint32_t c = 0u; c < channels; c++) {
            if (done[c]) {
                ajob.alpha[c] = 0.0f;
            } else {
                if (!isfinite(pq[c]) || pq[c] <= 0.0) {
                    if (r2[c] <= tol2[c]) {
                        done[c] = 1;
                        ajob.alpha[c] = 0.0f;
                    } else {
                        breakdown = 1;
                    }
                } else {
                    const double a = rz[c] / pq[c];
                    if (!isfinite(a)) {
                        breakdown = 1;
                    } else {
                        ajob.alpha[c] = (float)a;
                    }
                }
            }
        }
        if (breakdown) {
            it++;
            converged = 0;
            break;
        }

        ajob.mode = 0;
        if (nt > 1u) {
            bm_sme_pool_run(pcg_axpy_worker, &ajob, nt);
        } else {
            pcg_axpy_worker(&ajob, 0u);
        }

        double r2_new[3] = {0.0, 0.0, 0.0};
        double rz_new[3] = {0.0, 0.0, 0.0};
        for (uint32_t t_idx = 0u; t_idx < nt; t_idx++) {
            for (uint32_t c = 0u; c < channels; c++) {
                r2_new[c] += ajob.part_r2[t_idx][c];
                rz_new[c] += ajob.part_rz[t_idx][c];
            }
        }
        r2_all = 0.0;
        int all_done = 1;
        for (uint32_t c = 0u; c < channels; c++) {
            if (!isfinite(r2_new[c]) || !isfinite(rz_new[c])) {
                breakdown = 1;
            }
            r2[c] = r2_new[c];
            r2_all += r2_new[c];
            if (r2_new[c] <= tol2[c]) {
                done[c] = 1;
                ajob.beta[c] = 0.0f;
            } else {
                all_done = 0;
                if (rz_new[c] <= 0.0 || rz[c] <= 0.0) {
                    breakdown = 1;
                } else {
                    ajob.beta[c] = (float)(rz_new[c] / rz[c]);
                    rz[c] = rz_new[c];
                }
            }
        }
        if (breakdown) {
            it++;
            converged = 0;
            break;
        }
        if (!fixed_iters && all_done) {
            it++;
            converged = 1;
            break;
        }
        if (it + 1u < max_iters) {
            ajob.mode = 1;
            if (nt > 1u) {
                bm_sme_pool_run(pcg_axpy_worker, &ajob, nt);
            } else {
                pcg_axpy_worker(&ajob, 0u);
            }
        } else if (all_done) {
            converged = 1;
        }
    }

    (void)total_el;
    *iters_out = it;
    *conv_out = converged;
    *rel_res_out = b2_all > 0.0 ? sqrt(r2_all / b2_all) : sqrt(r2_all);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Surface Smoothing (Taubin Fairing & Implicit MCF PCG)
// ---------------------------------------------------------------------------

typedef struct taubin_job {
    const bm_mesh_topo *topo;
    const float *edge_w;
    const float *diag;
    const uint8_t *fixed;
    const float *x_in;
    float *x_out;
    float step;
    uint32_t v_start;
    uint32_t v_end;
    uint32_t n_parts;
    int err;
} taubin_job;

static void taubin_worker(void *raw, uint32_t tid)
{
    taubin_job *j = (taubin_job *)raw;
    const bm_mesh_topo *t = j->topo;
    const uint32_t span = j->v_end - j->v_start;
    const uint32_t v0 =
        j->v_start + (uint32_t)(((uint64_t)span * tid) / j->n_parts);
    const uint32_t v1 =
        j->v_start + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->n_parts);
    const uint32_t *ap = t->adj_ptr;
    const uint32_t *ac = t->adj_col;
    const float *ew = j->edge_w;
    const float *dg = j->diag;
    const uint8_t *fx = j->fixed;
    const float *xi_base = j->x_in;
    float *xo_base = j->x_out;
    const float step = j->step;
    const uint32_t v_safe = t->n_verts > 0u ? t->n_verts - 1u : 0u;

    for (uint32_t i = v0; i < v1; i++) {
        const float *xi = xi_base + 3u * (size_t)i;
        float *xo = xo_base + 3u * (size_t)i;
        if (!finite3(xi[0], xi[1], xi[2])) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
        const float di = dg[i];
        if ((fx != NULL && fx[i] != 0u) || di <= MESH_AREA_EPS) {
            xo[0] = xi[0]; xo[1] = xi[1]; xo[2] = xi[2];
            continue;
        }
        const uint32_t e0 = ap[i];
        const uint32_t e1 = ap[i + 1u];
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (uint32_t e = e0; e < e1; e++) {
            const uint32_t nb = ac[e];
            const float *xj = xi_base + 3u * (size_t)nb;
            float32x4_t vj;
            if (nb < v_safe) {
                vj = vld1q_f32(xj);
            } else {
                float tmp[4] = {xj[0], xj[1], xj[2], 0.0f};
                vj = vld1q_f32(tmp);
            }
            acc = vfmaq_n_f32(acc, vj, ew[e]);
        }
        const float inv_d = 1.0f / di;
        const float d0 = vgetq_lane_f32(acc, 0) * inv_d - xi[0];
        const float d1 = vgetq_lane_f32(acc, 1) * inv_d - xi[1];
        const float d2 = vgetq_lane_f32(acc, 2) * inv_d - xi[2];
        const float o0 = fmaf(step, d0, xi[0]);
        const float o1 = fmaf(step, d1, xi[1]);
        const float o2 = fmaf(step, d2, xi[2]);
        if (!finite3(o0, o1, o2)) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
        xo[0] = o0; xo[1] = o1; xo[2] = o2;
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_taubin_step_range(
    const bm_mesh_topo *topo, const float *edge_w, const float *diag,
    const uint8_t *fixed, const float *x_in, float *x_out, float step,
    uint32_t v_start, uint32_t v_end, uint32_t threads)
{
    if (v_start >= v_end) {
        return BM_OK;
    }
    const uint32_t nt = resolve_threads(threads, v_end - v_start, 1024u);
    taubin_job job;
    memset(&job, 0, sizeof job);
    job.topo = topo;
    job.edge_w = edge_w;
    job.diag = diag;
    job.fixed = fixed;
    job.x_in = x_in;
    job.x_out = x_out;
    job.step = step;
    job.v_start = v_start;
    job.v_end = v_end;
    job.n_parts = nt;
    if (nt > 1u) {
        bm_sme_pool_run(taubin_worker, &job, nt);
    } else {
        taubin_worker(&job, 0u);
    }
    return (bm_status)job.err;
}

typedef struct imp_rhs_job {
    const bm_mesh_topo *topo;
    const float *verts_in;
    const float *edge_w;
    const float *area;
    const uint8_t *fixed;
    const float *x_pin;
    float *rhs;
    float *x_out;
    float dt;
    uint32_t v_start;
    uint32_t v_end;
    uint32_t n_parts;
    int err;
} imp_rhs_job;

static void imp_rhs_worker(void *raw, uint32_t tid)
{
    imp_rhs_job *j = (imp_rhs_job *)raw;
    const bm_mesh_topo *t = j->topo;
    const uint32_t span = j->v_end - j->v_start;
    const uint32_t v0 =
        j->v_start + (uint32_t)(((uint64_t)span * tid) / j->n_parts);
    const uint32_t v1 =
        j->v_start + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->n_parts);
    const uint32_t *ap = t->adj_ptr;
    const uint32_t *ac = t->adj_col;
    const float *ew = j->edge_w;
    const float *ar = j->area;
    const uint8_t *fx = j->fixed;
    const float *vin = j->verts_in;
    const float *xp = j->x_pin != NULL ? j->x_pin : vin;
    const float dt = j->dt;

    for (uint32_t i = v0; i < v1; i++) {
        const size_t o = 3u * (size_t)i;
        const float vx = vin[o + 0u], vy = vin[o + 1u], vz = vin[o + 2u];
        const float ai = ar[i];
        if (!finite3(vx, vy, vz) || !isfinite(ai)) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
        if (ai <= MESH_AREA_EPS) {
            atomic_record_err(&j->err, BM_ERR_RANGE);
            return;
        }
        if (fx != NULL && fx[i] != 0u) {
            const float px = xp[o + 0u], py = xp[o + 1u], pz = xp[o + 2u];
            if (!finite3(px, py, pz)) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
            j->x_out[o + 0u] = px;
            j->x_out[o + 1u] = py;
            j->x_out[o + 2u] = pz;
            j->rhs[o + 0u] = 0.0f;
            j->rhs[o + 1u] = 0.0f;
            j->rhs[o + 2u] = 0.0f;
            continue;
        }
        j->x_out[o + 0u] = vx;
        j->x_out[o + 1u] = vy;
        j->x_out[o + 2u] = vz;
        float bx = ai * vx, by = ai * vy, bz = ai * vz;
        if (fx != NULL) {
            const uint32_t e0 = ap[i];
            const uint32_t e1 = ap[i + 1u];
            for (uint32_t e = e0; e < e1; e++) {
                const uint32_t nb = ac[e];
                if (fx[nb] != 0u) {
                    const float w = dt * ew[e];
                    const float *pn = xp + 3u * (size_t)nb;
                    bx = fmaf(w, pn[0], bx);
                    by = fmaf(w, pn[1], by);
                    bz = fmaf(w, pn[2], bz);
                }
            }
        }
        if (!finite3(bx, by, bz)) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
        j->rhs[o + 0u] = bx;
        j->rhs[o + 1u] = by;
        j->rhs[o + 2u] = bz;
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_implicit_rhs_range(
    const bm_mesh_topo *topo, const float *verts_in, const float *edge_w,
    const float *area, const uint8_t *fixed, const float *x_pin, float *rhs_out,
    float *x_out, float dt, uint32_t v_start, uint32_t v_end, uint32_t threads)
{
    if (v_start >= v_end) {
        return BM_OK;
    }
    const uint32_t nt = resolve_threads(threads, v_end - v_start, 1024u);
    imp_rhs_job job;
    memset(&job, 0, sizeof job);
    job.topo = topo;
    job.verts_in = verts_in;
    job.edge_w = edge_w;
    job.area = area;
    job.fixed = fixed;
    job.x_pin = x_pin;
    job.rhs = rhs_out;
    job.x_out = x_out;
    job.dt = dt;
    job.v_start = v_start;
    job.v_end = v_end;
    job.n_parts = nt;
    if (nt > 1u) {
        bm_sme_pool_run(imp_rhs_worker, &job, nt);
    } else {
        imp_rhs_worker(&job, 0u);
    }
    return (bm_status)job.err;
}

bm_status bm_cpu_mesh_smooth_f32(const bm_mesh_topo *topo,
                                 const float *verts_in, const float *edge_w,
                                 const float *diag, const float *area,
                                 const uint8_t *fixed, const float *x_pin,
                                 float *verts_out,
                                 const bm_mesh_smooth_params *params,
                                 bm_mesh_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    bm_status st = bm_mesh_smooth_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = topo_fast_check(topo);
    if (st != BM_OK) {
        return st;
    }
    if (verts_in == NULL || verts_out == NULL ||
        (x_pin != NULL && fixed == NULL)) {
        return BM_ERR_ARG;
    }
    const bm_mesh_smooth_method method =
        params != NULL ? params->method : BM_MESH_SMOOTH_TAUBIN;
    const int have_w = (edge_w != NULL || diag != NULL ||
                        (method == BM_MESH_SMOOTH_IMPLICIT && area != NULL));
    if (have_w) {
        if (edge_w == NULL || diag == NULL ||
            (method == BM_MESH_SMOOTH_IMPLICIT && area == NULL)) {
            return BM_ERR_ARG;
        }
    }

    const uint32_t nv = topo->n_verts;
    const size_t v_b = (size_t)nv * 3u * sizeof(float);
    const size_t w_b = (size_t)topo->nnz_off * sizeof(float);
    const size_t s_b = (size_t)nv * sizeof(float);
    void *outs[1] = {verts_out};
    size_t olens[1] = {v_b};
    const void *ins[6] = {verts_in, edge_w, diag, area, fixed, x_pin};
    size_t ilens[6] = {v_b, edge_w != NULL ? w_b : 0u,
                       diag != NULL ? s_b : 0u, area != NULL ? s_b : 0u,
                       fixed != NULL ? (size_t)nv : 0u,
                       x_pin != NULL ? v_b : 0u};
    st = check_m_x_n_ptr_overlaps(outs, olens, 1, ins, ilens, 6);
    if (st != BM_OK) {
        return st;
    }

    const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                ? params->cot_clamp
                                : BM_MESH_DEFAULT_COT_CLAMP;
    const uint32_t req_t = params != NULL ? params->threads : 0u;
    const uint32_t nt = resolve_threads(req_t, nv, 1024u);

    // Pre-allocate scratch once for weights (if needed) + solver workspace.
    size_t off_ew = 0u, off_dg = 0u, off_ar = 0u, off_work = 0u, total_b = 0u;
    if (!have_w) {
        off_ew = total_b;
        total_b += align_up_64(w_b);
        off_dg = total_b;
        total_b += align_up_64(s_b);
        if (method == BM_MESH_SMOOTH_IMPLICIT) {
            off_ar = total_b;
            total_b += align_up_64(s_b);
        }
    }
    off_work = total_b;
    if (method == BM_MESH_SMOOTH_TAUBIN) {
        total_b += align_up_64(v_b); // ping-pong buffer
    } else {
        // rhs, r, p, q (each v_b), inv_d (s_b), cur_in (v_b for multi-step)
        total_b += 5u * align_up_64(v_b) + align_up_64(s_b);
    }

    int slot = -1;
    uint8_t *sc = (uint8_t *)mesh_scratch_borrow(total_b, &slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    const float *use_ew = edge_w;
    const float *use_dg = diag;
    const float *use_ar = area;
    if (!have_w) {
        float *ew_tmp = (float *)(sc + off_ew);
        float *dg_tmp = (float *)(sc + off_dg);
        float *ar_tmp =
            method == BM_MESH_SMOOTH_IMPLICIT ? (float *)(sc + off_ar) : NULL;
        st = bm_cpu_mesh_cotan_range(topo, verts_in, ew_tmp, dg_tmp, ar_tmp,
                                     cot_clamp, 0u, nv, req_t, NULL);
        if (st != BM_OK) {
            mesh_scratch_release(slot, sc);
            return st;
        }
        use_ew = ew_tmp;
        use_dg = dg_tmp;
        use_ar = ar_tmp;
    }

    if (method == BM_MESH_SMOOTH_TAUBIN) {
        const uint32_t n_iters =
            (params != NULL && params->n_iters > 0u) ? params->n_iters : 10u;
        const float lam =
            (params != NULL && params->lambda != 0.0f) ? params->lambda : 0.5f;
        const float mu =
            (params != NULL && params->mu != 0.0f) ? params->mu : -0.53f;
        float *tmp = (float *)(sc + off_work);
        memcpy(verts_out, verts_in, v_b);
        if (fixed != NULL && x_pin != NULL) {
            for (uint32_t i = 0u; i < nv; i++) {
                if (fixed[i] != 0u) {
                    const size_t o = 3u * (size_t)i;
                    if (!finite3(x_pin[o], x_pin[o + 1u], x_pin[o + 2u])) {
                        mesh_scratch_release(slot, sc);
                        return BM_ERR_NONFINITE;
                    }
                    verts_out[o + 0u] = x_pin[o + 0u];
                    verts_out[o + 1u] = x_pin[o + 1u];
                    verts_out[o + 2u] = x_pin[o + 2u];
                }
            }
        }
        for (uint32_t k = 0u; k < n_iters; k++) {
            st = bm_cpu_mesh_taubin_step_range(topo, use_ew, use_dg, fixed,
                                               verts_out, tmp, lam, 0u, nv,
                                               req_t);
            if (st != BM_OK) {
                mesh_scratch_release(slot, sc);
                return st;
            }
            st = bm_cpu_mesh_taubin_step_range(topo, use_ew, use_dg, fixed, tmp,
                                               verts_out, mu, 0u, nv, req_t);
            if (st != BM_OK) {
                mesh_scratch_release(slot, sc);
                return st;
            }
        }
        if (info != NULL) {
            info->iters = n_iters;
            info->converged = 1;
            info->cpu_verts = nv;
        }
    } else {
        const uint32_t n_steps =
            (params != NULL && params->n_iters > 0u) ? params->n_iters : 1u;
        const float dt =
            (params != NULL && params->dt > 0.0f) ? params->dt : 1.0e-3f;
        const uint32_t max_pcg =
            (params != NULL && params->max_pcg_iters > 0u)
                ? params->max_pcg_iters
                : 100u;
        const double rtol = (params != NULL && params->pcg_rtol > 0.0)
                                ? params->pcg_rtol
                                : 1.0e-5;
        const int fixed_it =
            (params != NULL &&
             (params->flags & BM_MESH_FLAG_PCG_FIXED_ITERS) != 0u);

        const size_t vs = align_up_64(v_b);
        float *rhs = (float *)(sc + off_work + 0u * vs);
        float *r = (float *)(sc + off_work + 1u * vs);
        float *p = (float *)(sc + off_work + 2u * vs);
        float *q = (float *)(sc + off_work + 3u * vs);
        float *cur = (float *)(sc + off_work + 4u * vs);
        float *inv_d = (float *)(sc + off_work + 5u * vs);

        uint32_t tot_iters = 0u;
        int conv = 1;
        double rel_res = 0.0;
        const float *src_x = verts_in;
        for (uint32_t s = 0u; s < n_steps; s++) {
            st = bm_cpu_mesh_implicit_rhs_range(topo, src_x, use_ew, use_ar,
                                                fixed, x_pin, rhs, verts_out,
                                                dt, 0u, nv, req_t);
            if (st != BM_OK) {
                mesh_scratch_release(slot, sc);
                return st;
            }
            uint32_t step_it = 0u;
            int step_conv = 0;
            double step_res = 0.0;
            st = cpu_mesh_pcg_core(topo, use_ew, use_dg, use_ar, fixed,
                                   UINT32_MAX, 3u, 1.0f, dt, rhs, verts_out, r,
                                   p, q, inv_d, max_pcg, rtol, fixed_it, nt,
                                   &step_it, &step_conv, &step_res);
            if (st != BM_OK) {
                mesh_scratch_release(slot, sc);
                return st;
            }
            tot_iters += step_it;
            conv = conv && step_conv;
            rel_res = step_res;
            if (s + 1u < n_steps) {
                memcpy(cur, verts_out, v_b);
                src_x = cur;
            }
        }
        if (info != NULL) {
            info->iters = tot_iters;
            info->converged = conv;
            info->rel_residual = rel_res;
            info->cpu_verts = nv;
        }
    }

    mesh_scratch_release(slot, sc);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Crane's Geodesics-in-Heat Multi-Source Distance Engine
// ---------------------------------------------------------------------------

typedef struct hmean_job {
    const bm_mesh_topo *topo;
    const float *verts;
    uint32_t n_parts;
    double part_sum[BM_MESH_MAX_THREADS];
    int err;
} hmean_job;

static void hmean_worker(void *raw, uint32_t tid)
{
    hmean_job *j = (hmean_job *)raw;
    const bm_mesh_topo *t = j->topo;
    const uint32_t v0 = (uint32_t)(((uint64_t)t->n_verts * tid) / j->n_parts);
    const uint32_t v1 =
        (uint32_t)(((uint64_t)t->n_verts * (tid + 1u)) / j->n_parts);
    double s = 0.0;
    for (uint32_t i = v0; i < v1; i++) {
        const v3f pi = load_v3(j->verts, i);
        if (!finite3(pi.x, pi.y, pi.z)) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
        const uint32_t e0 = t->adj_ptr[i];
        const uint32_t e1 = t->adj_ptr[i + 1u];
        for (uint32_t e = e0; e < e1; e++) {
            const v3f pj = load_v3(j->verts, t->adj_col[e]);
            const v3f d = v3_sub(pj, pi);
            s += sqrt((double)v3_dot(d, d));
        }
    }
    j->part_sum[tid] = s;
}

typedef struct geo_grad_job {
    const bm_mesh_topo *topo;
    const float *verts;
    const float *u;
    float *face_grad;
    uint32_t n_parts;
    int err;
} geo_grad_job;

static void geo_grad_worker(void *raw, uint32_t tid)
{
    geo_grad_job *j = (geo_grad_job *)raw;
    const bm_mesh_topo *t = j->topo;
    const uint32_t f0 = (uint32_t)(((uint64_t)t->n_faces * tid) / j->n_parts);
    const uint32_t f1 =
        (uint32_t)(((uint64_t)t->n_faces * (tid + 1u)) / j->n_parts);
    const uint32_t *faces = t->faces;
    const float *verts = j->verts;
    const float *u = j->u;
    float *fg = j->face_grad;

    for (uint32_t f = f0; f < f1; f++) {
        const uint32_t i0 = faces[3u * (size_t)f + 0u];
        const uint32_t i1 = faces[3u * (size_t)f + 1u];
        const uint32_t i2 = faces[3u * (size_t)f + 2u];
        const v3f p0 = load_v3(verts, i0);
        const v3f p1 = load_v3(verts, i1);
        const v3f p2 = load_v3(verts, i2);
        const v3f e01 = v3_sub(p1, p0);
        const v3f e02 = v3_sub(p2, p0);
        const v3f nf = v3_cross(e01, e02);
        const float dbl_a = sqrtf(v3_dot(nf, nf));
        float *out = fg + 3u * (size_t)f;
        if (!isfinite(dbl_a)) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
        if (dbl_a <= MESH_AREA_EPS) {
            out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f;
            continue;
        }
        const float inv_da = 1.0f / dbl_a;
        const v3f n = {nf.x * inv_da, nf.y * inv_da, nf.z * inv_da};
        const float du1 = u[i1] - u[i0];
        const float du2 = u[i2] - u[i0];
        const v3f e_opp1 = v3_sub(p0, p2);
        const v3f r1 = v3_cross(n, e_opp1);
        const v3f r2 = v3_cross(n, e01);
        const v3f g = {fmaf(du1, r1.x, du2 * r2.x) * inv_da,
                       fmaf(du1, r1.y, du2 * r2.y) * inv_da,
                       fmaf(du1, r1.z, du2 * r2.z) * inv_da};
        const float gn = sqrtf(v3_dot(g, g));
        if (!isfinite(gn)) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
        if (gn > MESH_AREA_EPS) {
            const float inv_gn = -1.0f / gn;
            out[0] = g.x * inv_gn;
            out[1] = g.y * inv_gn;
            out[2] = g.z * inv_gn;
        } else {
            out[0] = 0.0f; out[1] = 0.0f; out[2] = 0.0f;
        }
    }
}

typedef struct geo_div_job {
    const bm_mesh_topo *topo;
    const float *verts;
    const float *face_grad;
    float *rhs_out;
    float cot_clamp;
    uint32_t pin_vertex;
    uint32_t v_start;
    uint32_t v_end;
    uint32_t n_parts;
    int err;
} geo_div_job;

static void geo_div_worker(void *raw, uint32_t tid)
{
    geo_div_job *j = (geo_div_job *)raw;
    const bm_mesh_topo *t = j->topo;
    const uint32_t span = j->v_end - j->v_start;
    const uint32_t v0 =
        j->v_start + (uint32_t)(((uint64_t)span * tid) / j->n_parts);
    const uint32_t v1 =
        j->v_start + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->n_parts);
    const uint32_t *faces = t->faces;
    const uint32_t *vp = t->vf_ptr;
    const uint32_t *vf = t->vf_fc;
    const float *verts = j->verts;
    const float *fg = j->face_grad;
    const float cc = j->cot_clamp;

    for (uint32_t i = v0; i < v1; i++) {
        if (i == j->pin_vertex) {
            j->rhs_out[i] = 0.0f;
            continue;
        }
        const v3f pi = load_v3(verts, i);
        const uint32_t f0 = vp[i];
        const uint32_t f1 = vp[i + 1u];
        float div_i = 0.0f;
        for (uint32_t idx = f0; idx < f1; idx++) {
            const uint32_t fc = vf[idx];
            const uint32_t f = fc >> 2;
            const uint32_t c = fc & 3u;
            const uint32_t *tri = faces + 3u * (size_t)f;
            const v3f pj = load_v3(verts, tri[(c + 1u) % 3u]);
            const v3f pk = load_v3(verts, tri[(c + 2u) % 3u]);
            const v3f e1 = v3_sub(pj, pi);
            const v3f e2 = v3_sub(pk, pi);
            const v3f e3 = v3_sub(pk, pj);
            const v3f nf = v3_cross(e1, e2);
            const float dbl_a = sqrtf(v3_dot(nf, nf));
            if (dbl_a <= MESH_AREA_EPS) {
                continue;
            }
            const float inv_da = 1.0f / dbl_a;
            const float cot_j = clampf_val(-v3_dot(e1, e3) * inv_da, -cc, cc);
            const float cot_k = clampf_val(v3_dot(e2, e3) * inv_da, -cc, cc);
            const v3f xf = load_v3(fg, f);
            const float term =
                fmaf(cot_k, v3_dot(e1, xf), cot_j * v3_dot(e2, xf));
            div_i = fmaf(0.5f, term, div_i);
        }
        if (!isfinite(div_i)) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
        // SPD L = -Delta => L * phi = -div(X).
        j->rhs_out[i] = -div_i;
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_geodesic_div_range(
    const bm_mesh_topo *topo, const float *verts, const float *face_grad,
    float *rhs_out, float cot_clamp, uint32_t pin_vertex, uint32_t v_start,
    uint32_t v_end, uint32_t threads)
{
    if (v_start >= v_end) {
        return BM_OK;
    }
    const uint32_t nt = resolve_threads(threads, v_end - v_start, 512u);
    geo_div_job job;
    memset(&job, 0, sizeof job);
    job.topo = topo;
    job.verts = verts;
    job.face_grad = face_grad;
    job.rhs_out = rhs_out;
    job.cot_clamp = cot_clamp;
    job.pin_vertex = pin_vertex;
    job.v_start = v_start;
    job.v_end = v_end;
    job.n_parts = nt;
    if (nt > 1u) {
        bm_sme_pool_run(geo_div_worker, &job, nt);
    } else {
        geo_div_worker(&job, 0u);
    }
    return (bm_status)job.err;
}

bm_status bm_cpu_mesh_geodesic_heat_f32(const bm_mesh_topo *topo,
                                        const float *verts, const float *edge_w,
                                        const float *diag, const float *area,
                                        uint32_t n_sources,
                                        const uint32_t *sources,
                                        float *dist_out,
                                        const bm_mesh_geodesic_params *params,
                                        bm_mesh_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    bm_status st = bm_mesh_geodesic_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = topo_fast_check(topo);
    if (st != BM_OK) {
        return st;
    }
    if (verts == NULL || sources == NULL || dist_out == NULL) {
        return BM_ERR_ARG;
    }
    if (n_sources < 1u || n_sources > topo->n_verts) {
        return BM_ERR_RANGE;
    }
    const int have_w = (edge_w != NULL || diag != NULL || area != NULL);
    if (have_w && (edge_w == NULL || diag == NULL || area == NULL)) {
        return BM_ERR_ARG;
    }
    for (uint32_t k = 0u; k < n_sources; k++) {
        if (sources[k] >= topo->n_verts) {
            return BM_ERR_RANGE;
        }
    }

    const uint32_t nv = topo->n_verts;
    const uint32_t nf = topo->n_faces;
    const size_t v_b = (size_t)nv * 3u * sizeof(float);
    const size_t w_b = (size_t)topo->nnz_off * sizeof(float);
    const size_t s_b = (size_t)nv * sizeof(float);
    const size_t src_b = (size_t)n_sources * sizeof(uint32_t);
    void *outs[1] = {dist_out};
    size_t olens[1] = {s_b};
    const void *ins[5] = {verts, edge_w, diag, area, sources};
    size_t ilens[5] = {v_b, edge_w != NULL ? w_b : 0u,
                       diag != NULL ? s_b : 0u, area != NULL ? s_b : 0u, src_b};
    st = check_m_x_n_ptr_overlaps(outs, olens, 1, ins, ilens, 5);
    if (st != BM_OK) {
        return st;
    }

    const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                ? params->cot_clamp
                                : BM_MESH_DEFAULT_COT_CLAMP;
    const float t_scale = (params != NULL && params->time_scale > 0.0f)
                              ? params->time_scale
                              : 1.0f;
    const float p_reg = params != NULL ? params->poisson_reg : 0.0f;
    const uint32_t max_heat =
        (params != NULL && params->max_heat_iters > 0u)
            ? params->max_heat_iters
            : 100u;
    const uint32_t max_pois =
        (params != NULL && params->max_poisson_iters > 0u)
            ? params->max_poisson_iters
            : 500u;
    const double rtol =
        (params != NULL && params->rtol > 0.0) ? params->rtol : 1.0e-5;
    const int fixed_it =
        (params != NULL && (params->flags & BM_MESH_FLAG_PCG_FIXED_ITERS) != 0u);
    const uint32_t req_t = params != NULL ? params->threads : 0u;
    const uint32_t nt = resolve_threads(req_t, nv, 1024u);

    // Scratch layout: optional (ew, dg, ar) + u, rhs, r, p, q, inv_d + face_grad.
    size_t off_ew = 0u, off_dg = 0u, off_ar = 0u, total_b = 0u;
    if (!have_w) {
        off_ew = total_b; total_b += align_up_64(w_b);
        off_dg = total_b; total_b += align_up_64(s_b);
        off_ar = total_b; total_b += align_up_64(s_b);
    }
    const size_t off_u = total_b; total_b += align_up_64(s_b);
    const size_t off_rhs = total_b; total_b += align_up_64(s_b);
    const size_t off_r = total_b; total_b += align_up_64(s_b);
    const size_t off_p = total_b; total_b += align_up_64(s_b);
    const size_t off_q = total_b; total_b += align_up_64(s_b);
    const size_t off_id = total_b; total_b += align_up_64(s_b);
    const size_t off_fg = total_b;
    total_b += align_up_64((size_t)nf * 3u * sizeof(float));

    int slot = -1;
    uint8_t *sc = (uint8_t *)mesh_scratch_borrow(total_b, &slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    const float *use_ew = edge_w;
    const float *use_dg = diag;
    const float *use_ar = area;
    if (!have_w) {
        float *ew_tmp = (float *)(sc + off_ew);
        float *dg_tmp = (float *)(sc + off_dg);
        float *ar_tmp = (float *)(sc + off_ar);
        st = bm_cpu_mesh_cotan_range(topo, verts, ew_tmp, dg_tmp, ar_tmp,
                                     cot_clamp, 0u, nv, req_t, NULL);
        if (st != BM_OK) {
            mesh_scratch_release(slot, sc);
            return st;
        }
        use_ew = ew_tmp;
        use_dg = dg_tmp;
        use_ar = ar_tmp;
    }

    // Resolve heat time step t = dt > 0 ? dt : time_scale * h_mean^2.
    float heat_t = (params != NULL && params->dt > 0.0f) ? params->dt : 0.0f;
    if (heat_t == 0.0f) {
        if (topo->nnz_off == 0u) {
            mesh_scratch_release(slot, sc);
            return BM_ERR_RANGE;
        }
        hmean_job hjob;
        memset(&hjob, 0, sizeof hjob);
        hjob.topo = topo;
        hjob.verts = verts;
        hjob.n_parts = nt;
        if (nt > 1u) {
            bm_sme_pool_run(hmean_worker, &hjob, nt);
        } else {
            hmean_worker(&hjob, 0u);
        }
        if (hjob.err != BM_OK) {
            mesh_scratch_release(slot, sc);
            return (bm_status)hjob.err;
        }
        double esum = 0.0;
        for (uint32_t t_idx = 0u; t_idx < nt; t_idx++) {
            esum += hjob.part_sum[t_idx];
        }
        const double h_mean = esum / (double)topo->nnz_off;
        const double td = (double)t_scale * h_mean * h_mean;
        const float tdf = (float)td;
        if (!isfinite(td) || !isfinite(tdf)) {
            mesh_scratch_release(slot, sc);
            return BM_ERR_NONFINITE;
        }
        if (tdf <= MESH_AREA_EPS) {
            mesh_scratch_release(slot, sc);
            return BM_ERR_RANGE;
        }
        heat_t = tdf;
    }

    // Validate finite areas > 0 when weights were supplied externally.
    if (have_w) {
        for (uint32_t i = 0u; i < nv; i++) {
            if (!isfinite(use_ar[i]) || !isfinite(use_dg[i])) {
                mesh_scratch_release(slot, sc);
                return BM_ERR_NONFINITE;
            }
            if (use_ar[i] <= MESH_AREA_EPS) {
                mesh_scratch_release(slot, sc);
                return BM_ERR_RANGE;
            }
        }
    }

    float *u = (float *)(sc + off_u);
    float *rhs = (float *)(sc + off_rhs);
    float *r = (float *)(sc + off_r);
    float *p = (float *)(sc + off_p);
    float *q = (float *)(sc + off_q);
    float *inv_d = (float *)(sc + off_id);
    float *fg = (float *)(sc + off_fg);

    // Stage 1: Backward-Euler heat diffusion (M + t * L) u = delta_S.
    memset(u, 0, s_b);
    memset(rhs, 0, s_b);
    for (uint32_t k = 0u; k < n_sources; k++) {
        rhs[sources[k]] = 1.0f;
    }
    uint32_t heat_iters = 0u;
    int heat_conv = 0;
    double heat_res = 0.0;
    st = cpu_mesh_pcg_core(topo, use_ew, use_dg, use_ar, NULL, UINT32_MAX, 1u,
                           1.0f, heat_t, rhs, u, r, p, q, inv_d, max_heat, rtol,
                           fixed_it, nt, &heat_iters, &heat_conv, &heat_res);
    if (st != BM_OK) {
        mesh_scratch_release(slot, sc);
        return st;
    }

    // Stage 2a: Per-triangle normalized negative gradient X_f.
    const uint32_t ntf = resolve_threads(req_t, nf, 1024u);
    geo_grad_job gjob;
    memset(&gjob, 0, sizeof gjob);
    gjob.topo = topo;
    gjob.verts = verts;
    gjob.u = u;
    gjob.face_grad = fg;
    gjob.n_parts = ntf;
    if (ntf > 1u) {
        bm_sme_pool_run(geo_grad_worker, &gjob, ntf);
    } else {
        geo_grad_worker(&gjob, 0u);
    }
    if (gjob.err != BM_OK) {
        mesh_scratch_release(slot, sc);
        return (bm_status)gjob.err;
    }

    // Stage 2b: Vertex divergence rhs = -div(X).
    const uint32_t pin_v = (p_reg == 0.0f) ? sources[0] : UINT32_MAX;
    st = bm_cpu_mesh_geodesic_div_range(topo, verts, fg, rhs, cot_clamp, pin_v,
                                        0u, nv, req_t);
    if (st != BM_OK) {
        mesh_scratch_release(slot, sc);
        return st;
    }

    // Stage 3: Poisson solve L * phi = -div(X) (or (L + reg * M) * phi = -div).
    memset(dist_out, 0, s_b);
    uint32_t pois_iters = 0u;
    int pois_conv = 0;
    double pois_res = 0.0;
    st = cpu_mesh_pcg_core(topo, use_ew, use_dg, use_ar, NULL, pin_v, 1u, p_reg,
                           1.0f, rhs, dist_out, r, p, q, inv_d, max_pois, rtol,
                           fixed_it, nt, &pois_iters, &pois_conv, &pois_res);
    if (st != BM_OK) {
        mesh_scratch_release(slot, sc);
        return st;
    }

    // Shift so min_{i in sources} phi_i == 0.
    float min_s = dist_out[sources[0]];
    for (uint32_t k = 1u; k < n_sources; k++) {
        const float v = dist_out[sources[k]];
        if (v < min_s) {
            min_s = v;
        }
    }
    if (!isfinite(min_s)) {
        mesh_scratch_release(slot, sc);
        return BM_ERR_NONFINITE;
    }
    for (uint32_t i = 0u; i < nv; i++) {
        dist_out[i] -= min_s;
        if (!isfinite(dist_out[i])) {
            mesh_scratch_release(slot, sc);
            return BM_ERR_NONFINITE;
        }
    }

    if (info != NULL) {
        info->iters = pois_iters;
        info->aux_iters = heat_iters;
        info->converged = (heat_conv && pois_conv) ? 1 : 0;
        info->rel_residual = pois_res;
        info->heat_dt = (double)heat_t;
        info->cpu_verts = nv;
    }

    mesh_scratch_release(slot, sc);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 4: Sorkine-Alexa Local-Global ARAP Surface Deformation
// ---------------------------------------------------------------------------

typedef struct arap_local_job {
    const bm_mesh_topo *topo;
    const float *verts_rest;
    const float *verts_cur;
    const float *edge_w;
    float *rotations;
    uint32_t v_start;
    uint32_t v_end;
    uint32_t n_parts;
    double part_energy[BM_MESH_MAX_THREADS];
    int want_energy;
    int err;
} arap_local_job;

static void arap_local_worker(void *raw, uint32_t tid)
{
    arap_local_job *j = (arap_local_job *)raw;
    const bm_mesh_topo *t = j->topo;
    const uint32_t span = j->v_end - j->v_start;
    const uint32_t v0 =
        j->v_start + (uint32_t)(((uint64_t)span * tid) / j->n_parts);
    const uint32_t v1 =
        j->v_start + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->n_parts);
    const uint32_t *ap = t->adj_ptr;
    const uint32_t *ac = t->adj_col;
    const float *ew = j->edge_w;
    const float *pr = j->verts_rest;
    const float *pc = j->verts_cur;
    float *rot = j->rotations;
    double en = 0.0;

    for (uint32_t i = v0; i < v1; i++) {
        const v3f pi = load_v3(pr, i);
        const v3f qi = load_v3(pc, i);
        if (!finite3(pi.x, pi.y, pi.z) || !finite3(qi.x, qi.y, qi.z)) {
            atomic_record_err(&j->err, BM_ERR_NONFINITE);
            return;
        }
        float S[9] = {0};
        const uint32_t e0 = ap[i];
        const uint32_t e1 = ap[i + 1u];
        for (uint32_t e = e0; e < e1; e++) {
            const uint32_t nb = ac[e];
            const float w = ew[e];
            if (!isfinite(w)) {
                atomic_record_err(&j->err, BM_ERR_NONFINITE);
                return;
            }
            const v3f pj = load_v3(pr, nb);
            const v3f qj = load_v3(pc, nb);
            const float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
            const float ex = qi.x - qj.x, ey = qi.y - qj.y, ez = qi.z - qj.z;
            const float wdx = w * dx, wdy = w * dy, wdz = w * dz;
            S[0] = fmaf(wdx, ex, S[0]); S[1] = fmaf(wdx, ey, S[1]);
            S[2] = fmaf(wdx, ez, S[2]);
            S[3] = fmaf(wdy, ex, S[3]); S[4] = fmaf(wdy, ey, S[4]);
            S[5] = fmaf(wdy, ez, S[5]);
            S[6] = fmaf(wdz, ex, S[6]); S[7] = fmaf(wdz, ey, S[7]);
            S[8] = fmaf(wdz, ez, S[8]);
        }
        float *Ri = rot + 9u * (size_t)i;
        polar_svd_3x3_f32(S, Ri);
        if (j->want_energy) {
            for (uint32_t e = e0; e < e1; e++) {
                const uint32_t nb = ac[e];
                const double w = (double)ew[e];
                const v3f pj = load_v3(pr, nb);
                const v3f qj = load_v3(pc, nb);
                const double dx = (double)pi.x - (double)pj.x;
                const double dy = (double)pi.y - (double)pj.y;
                const double dz = (double)pi.z - (double)pj.z;
                const double rx = (double)Ri[0] * dx + (double)Ri[1] * dy +
                                  (double)Ri[2] * dz;
                const double ry = (double)Ri[3] * dx + (double)Ri[4] * dy +
                                  (double)Ri[5] * dz;
                const double rz = (double)Ri[6] * dx + (double)Ri[7] * dy +
                                  (double)Ri[8] * dz;
                const double fx = ((double)qi.x - (double)qj.x) - rx;
                const double fy = ((double)qi.y - (double)qj.y) - ry;
                const double fz = ((double)qi.z - (double)qj.z) - rz;
                en += 0.5 * w * (fx * fx + fy * fy + fz * fz);
            }
        }
    }
    j->part_energy[tid] = en;
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_arap_local_range(
    const bm_mesh_topo *topo, const float *verts_rest, const float *verts_cur,
    const float *edge_w, float *rotations_out, uint32_t v_start, uint32_t v_end,
    uint32_t threads, int want_energy, double *energy_out)
{
    if (v_start >= v_end) {
        if (energy_out != NULL) {
            *energy_out = 0.0;
        }
        return BM_OK;
    }
    const uint32_t nt = resolve_threads(threads, v_end - v_start, 256u);
    arap_local_job job;
    memset(&job, 0, sizeof job);
    job.topo = topo;
    job.verts_rest = verts_rest;
    job.verts_cur = verts_cur;
    job.edge_w = edge_w;
    job.rotations = rotations_out;
    job.v_start = v_start;
    job.v_end = v_end;
    job.n_parts = nt;
    job.want_energy = want_energy;
    if (nt > 1u) {
        bm_sme_pool_run(arap_local_worker, &job, nt);
    } else {
        arap_local_worker(&job, 0u);
    }
    if (job.err != BM_OK) {
        return (bm_status)job.err;
    }
    if (energy_out != NULL) {
        double s = 0.0;
        for (uint32_t t = 0u; t < nt; t++) {
            s += job.part_energy[t];
        }
        *energy_out = s;
    }
    return BM_OK;
}

typedef struct arap_rhs_job {
    const bm_mesh_topo *topo;
    const float *verts_rest;
    const float *edge_w;
    const float *rotations;
    const uint8_t *fixed;
    const float *handle_pos;
    float *rhs_out;
    uint32_t v_start;
    uint32_t v_end;
    uint32_t n_parts;
} arap_rhs_job;

static void arap_rhs_worker(void *raw, uint32_t tid)
{
    arap_rhs_job *j = (arap_rhs_job *)raw;
    const bm_mesh_topo *t = j->topo;
    const uint32_t span = j->v_end - j->v_start;
    const uint32_t v0 =
        j->v_start + (uint32_t)(((uint64_t)span * tid) / j->n_parts);
    const uint32_t v1 =
        j->v_start + (uint32_t)(((uint64_t)span * (tid + 1u)) / j->n_parts);
    const uint32_t *ap = t->adj_ptr;
    const uint32_t *ac = t->adj_col;
    const float *ew = j->edge_w;
    const float *pr = j->verts_rest;
    const float *rot = j->rotations;
    const uint8_t *fx = j->fixed;
    const float *hp = j->handle_pos;
    float *rhs = j->rhs_out;

    for (uint32_t i = v0; i < v1; i++) {
        float *bi = rhs + 3u * (size_t)i;
        if (fx[i] != 0u) {
            bi[0] = 0.0f; bi[1] = 0.0f; bi[2] = 0.0f;
            continue;
        }
        const v3f pi = load_v3(pr, i);
        const float *Ri = rot + 9u * (size_t)i;
        float bx = 0.0f, by = 0.0f, bz = 0.0f;
        const uint32_t e0 = ap[i];
        const uint32_t e1 = ap[i + 1u];
        for (uint32_t e = e0; e < e1; e++) {
            const uint32_t nb = ac[e];
            const float w = ew[e];
            const float hw = 0.5f * w;
            const v3f pj = load_v3(pr, nb);
            const float dx = pi.x - pj.x, dy = pi.y - pj.y, dz = pi.z - pj.z;
            const float *Rj = rot + 9u * (size_t)nb;
            const float rx = (Ri[0] + Rj[0]) * dx + (Ri[1] + Rj[1]) * dy +
                             (Ri[2] + Rj[2]) * dz;
            const float ry = (Ri[3] + Rj[3]) * dx + (Ri[4] + Rj[4]) * dy +
                             (Ri[5] + Rj[5]) * dz;
            const float rz = (Ri[6] + Rj[6]) * dx + (Ri[7] + Rj[7]) * dy +
                             (Ri[8] + Rj[8]) * dz;
            bx = fmaf(hw, rx, bx);
            by = fmaf(hw, ry, by);
            bz = fmaf(hw, rz, bz);
            if (fx[nb] != 0u) {
                const float *hn = hp + 3u * (size_t)nb;
                bx = fmaf(w, hn[0], bx);
                by = fmaf(w, hn[1], by);
                bz = fmaf(w, hn[2], bz);
            }
        }
        bi[0] = bx; bi[1] = by; bi[2] = bz;
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_mesh_arap_rhs_range(
    const bm_mesh_topo *topo, const float *verts_rest, const float *edge_w,
    const float *rotations, const uint8_t *fixed, const float *handle_pos,
    float *rhs_out, uint32_t v_start, uint32_t v_end, uint32_t threads)
{
    if (v_start >= v_end) {
        return BM_OK;
    }
    const uint32_t nt = resolve_threads(threads, v_end - v_start, 512u);
    arap_rhs_job job;
    memset(&job, 0, sizeof job);
    job.topo = topo;
    job.verts_rest = verts_rest;
    job.edge_w = edge_w;
    job.rotations = rotations;
    job.fixed = fixed;
    job.handle_pos = handle_pos;
    job.rhs_out = rhs_out;
    job.v_start = v_start;
    job.v_end = v_end;
    job.n_parts = nt;
    if (nt > 1u) {
        bm_sme_pool_run(arap_rhs_worker, &job, nt);
    } else {
        arap_rhs_worker(&job, 0u);
    }
    return BM_OK;
}

typedef struct arap_energy_job {
    const bm_mesh_topo *topo;
    const float *verts_rest;
    const float *verts_cur;
    const float *edge_w;
    const float *rotations;
    uint32_t n_parts;
    double part_energy[BM_MESH_MAX_THREADS];
} arap_energy_job;

static void arap_energy_worker(void *raw, uint32_t tid)
{
    arap_energy_job *j = (arap_energy_job *)raw;
    const bm_mesh_topo *t = j->topo;
    const uint32_t v0 = (uint32_t)(((uint64_t)t->n_verts * tid) / j->n_parts);
    const uint32_t v1 =
        (uint32_t)(((uint64_t)t->n_verts * (tid + 1u)) / j->n_parts);
    const uint32_t *ap = t->adj_ptr;
    const uint32_t *ac = t->adj_col;
    const float *ew = j->edge_w;
    const float *pr = j->verts_rest;
    const float *pc = j->verts_cur;
    const float *rot = j->rotations;
    double en = 0.0;
    for (uint32_t i = v0; i < v1; i++) {
        const v3f pi = load_v3(pr, i);
        const v3f qi = load_v3(pc, i);
        const float *Ri = rot + 9u * (size_t)i;
        const uint32_t e0 = ap[i];
        const uint32_t e1 = ap[i + 1u];
        for (uint32_t e = e0; e < e1; e++) {
            const uint32_t nb = ac[e];
            const double w = (double)ew[e];
            const v3f pj = load_v3(pr, nb);
            const v3f qj = load_v3(pc, nb);
            const double dx = (double)pi.x - (double)pj.x;
            const double dy = (double)pi.y - (double)pj.y;
            const double dz = (double)pi.z - (double)pj.z;
            const double rx = (double)Ri[0] * dx + (double)Ri[1] * dy +
                              (double)Ri[2] * dz;
            const double ry = (double)Ri[3] * dx + (double)Ri[4] * dy +
                              (double)Ri[5] * dz;
            const double rz = (double)Ri[6] * dx + (double)Ri[7] * dy +
                              (double)Ri[8] * dz;
            const double fx = ((double)qi.x - (double)qj.x) - rx;
            const double fy = ((double)qi.y - (double)qj.y) - ry;
            const double fz = ((double)qi.z - (double)qj.z) - rz;
            en += 0.5 * w * (fx * fx + fy * fy + fz * fz);
        }
    }
    j->part_energy[tid] = en;
}

static double cpu_arap_energy(const bm_mesh_topo *t, const float *verts_rest,
                              const float *verts_cur, const float *edge_w,
                              const float *rotations, uint32_t nt)
{
    arap_energy_job job;
    memset(&job, 0, sizeof job);
    job.topo = t;
    job.verts_rest = verts_rest;
    job.verts_cur = verts_cur;
    job.edge_w = edge_w;
    job.rotations = rotations;
    job.n_parts = nt;
    if (nt > 1u) {
        bm_sme_pool_run(arap_energy_worker, &job, nt);
    } else {
        arap_energy_worker(&job, 0u);
    }
    double s = 0.0;
    for (uint32_t k = 0u; k < nt; k++) {
        s += job.part_energy[k];
    }
    return s;
}

bm_status bm_cpu_mesh_arap_f32(const bm_mesh_topo *topo,
                               const float *verts_rest, const float *verts_init,
                               const float *edge_w, const float *diag,
                               const uint8_t *fixed, const float *handle_pos,
                               float *verts_out, float *rotations_out,
                               const bm_mesh_arap_params *params,
                               bm_mesh_info *info)
{
    if (info != NULL) {
        memset(info, 0, sizeof *info);
    }
    bm_status st = bm_mesh_arap_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = topo_fast_check(topo);
    if (st != BM_OK) {
        return st;
    }
    if (verts_rest == NULL || fixed == NULL || handle_pos == NULL ||
        verts_out == NULL) {
        return BM_ERR_ARG;
    }
    const int have_w = (edge_w != NULL || diag != NULL);
    if (have_w && (edge_w == NULL || diag == NULL)) {
        return BM_ERR_ARG;
    }

    const uint32_t nv = topo->n_verts;
    const size_t v_b = (size_t)nv * 3u * sizeof(float);
    const size_t w_b = (size_t)topo->nnz_off * sizeof(float);
    const size_t s_b = (size_t)nv * sizeof(float);
    const size_t r_b = (size_t)nv * 9u * sizeof(float);
    void *outs[2] = {verts_out, rotations_out};
    size_t olens[2] = {v_b, rotations_out != NULL ? r_b : 0u};
    const void *ins[6] = {verts_rest, verts_init, edge_w,
                          diag,       fixed,      handle_pos};
    size_t ilens[6] = {v_b,
                       verts_init != NULL ? v_b : 0u,
                       edge_w != NULL ? w_b : 0u,
                       diag != NULL ? s_b : 0u,
                       (size_t)nv,
                       v_b};
    st = check_m_x_n_ptr_overlaps(outs, olens, 2, ins, ilens, 6);
    if (st != BM_OK) {
        return st;
    }

    // Require at least one pinned handle vertex and finite coordinates.
    uint32_t n_pinned = 0u;
    const float *init_src = verts_init != NULL ? verts_init : verts_rest;
    for (uint32_t i = 0u; i < nv; i++) {
        const size_t o = 3u * (size_t)i;
        if (!finite3(verts_rest[o], verts_rest[o + 1u], verts_rest[o + 2u])) {
            return BM_ERR_NONFINITE;
        }
        if (fixed[i] != 0u) {
            n_pinned++;
            if (!finite3(handle_pos[o], handle_pos[o + 1u],
                         handle_pos[o + 2u])) {
                return BM_ERR_NONFINITE;
            }
            verts_out[o + 0u] = handle_pos[o + 0u];
            verts_out[o + 1u] = handle_pos[o + 1u];
            verts_out[o + 2u] = handle_pos[o + 2u];
        } else {
            if (!finite3(init_src[o], init_src[o + 1u], init_src[o + 2u])) {
                return BM_ERR_NONFINITE;
            }
            verts_out[o + 0u] = init_src[o + 0u];
            verts_out[o + 1u] = init_src[o + 1u];
            verts_out[o + 2u] = init_src[o + 2u];
        }
    }
    if (n_pinned == 0u) {
        return BM_ERR_RANGE;
    }

    const uint32_t n_iters =
        (params != NULL && params->n_iters > 0u) ? params->n_iters : 10u;
    const uint32_t max_pcg = (params != NULL && params->max_pcg_iters > 0u)
                                 ? params->max_pcg_iters
                                 : 100u;
    const double pcg_rtol =
        (params != NULL && params->pcg_rtol > 0.0) ? params->pcg_rtol : 1.0e-5;
    const double en_rtol = params != NULL ? params->energy_rtol : 0.0;
    const float cot_clamp = (params != NULL && params->cot_clamp > 0.0f)
                                ? params->cot_clamp
                                : BM_MESH_DEFAULT_COT_CLAMP;
    const int fixed_it =
        (params != NULL && (params->flags & BM_MESH_FLAG_PCG_FIXED_ITERS) != 0u);
    const uint32_t req_t = params != NULL ? params->threads : 0u;
    const uint32_t nt = resolve_threads(req_t, nv, 1024u);

    size_t off_ew = 0u, off_dg = 0u, off_rot = 0u, total_b = 0u;
    if (!have_w) {
        off_ew = total_b; total_b += align_up_64(w_b);
        off_dg = total_b; total_b += align_up_64(s_b);
    }
    if (rotations_out == NULL) {
        off_rot = total_b; total_b += align_up_64(r_b);
    }
    const size_t vs = align_up_64(v_b);
    const size_t off_rhs = total_b; total_b += vs;
    const size_t off_r = total_b; total_b += vs;
    const size_t off_p = total_b; total_b += vs;
    const size_t off_q = total_b; total_b += vs;
    const size_t off_id = total_b; total_b += align_up_64(s_b);

    int slot = -1;
    uint8_t *sc = (uint8_t *)mesh_scratch_borrow(total_b, &slot);
    if (sc == NULL) {
        return BM_ERR_MEMORY;
    }

    const float *use_ew = edge_w;
    const float *use_dg = diag;
    if (!have_w) {
        float *ew_tmp = (float *)(sc + off_ew);
        float *dg_tmp = (float *)(sc + off_dg);
        st = bm_cpu_mesh_cotan_range(topo, verts_rest, ew_tmp, dg_tmp, NULL,
                                     cot_clamp, 0u, nv, req_t, NULL);
        if (st != BM_OK) {
            mesh_scratch_release(slot, sc);
            return st;
        }
        use_ew = ew_tmp;
        use_dg = dg_tmp;
    }

    float *rot = rotations_out != NULL ? rotations_out : (float *)(sc + off_rot);
    float *rhs = (float *)(sc + off_rhs);
    float *r = (float *)(sc + off_r);
    float *p = (float *)(sc + off_p);
    float *q = (float *)(sc + off_q);
    float *inv_d = (float *)(sc + off_id);

    uint32_t tot_pcg = 0u;
    uint32_t outer_done = 0u;
    int all_conv = 1;
    double last_res = 0.0;
    double prev_energy = DBL_MAX;
    double curr_energy = 0.0;

    for (uint32_t iter = 0u; iter < n_iters; iter++) {
        // Local step: fit optimal R_i in SO(3) per vertex.
        st = bm_cpu_mesh_arap_local_range(topo, verts_rest, verts_out, use_ew,
                                          rot, 0u, nv, req_t, 0, NULL);
        if (st != BM_OK) {
            mesh_scratch_release(slot, sc);
            return st;
        }
        // Global step: build pinned-handle RHS and solve L_free p' = b_free.
        bm_cpu_mesh_arap_rhs_range(topo, verts_rest, use_ew, rot, fixed,
                                   handle_pos, rhs, 0u, nv, req_t);
        uint32_t pcg_it = 0u;
        int pcg_conv = 0;
        double pcg_res = 0.0;
        st = cpu_mesh_pcg_core(topo, use_ew, use_dg, NULL, fixed, UINT32_MAX,
                               3u, 0.0f, 1.0f, rhs, verts_out, r, p, q, inv_d,
                               max_pcg, pcg_rtol, fixed_it, nt, &pcg_it,
                               &pcg_conv, &pcg_res);
        if (st != BM_OK) {
            mesh_scratch_release(slot, sc);
            return st;
        }
        tot_pcg += pcg_it;
        all_conv = all_conv && pcg_conv;
        last_res = pcg_res;
        outer_done = iter + 1u;

        if (en_rtol > 0.0 || (info != NULL && iter + 1u == n_iters)) {
            curr_energy = cpu_arap_energy(topo, verts_rest, verts_out, use_ew,
                                          rot, nt);
            if (en_rtol > 0.0) {
                if (curr_energy <= 1.0e-30 ||
                    (iter > 0u &&
                     (prev_energy - curr_energy) <=
                         en_rtol * fmax(prev_energy, 1.0e-30))) {
                    all_conv = 1;
                    break;
                }
                prev_energy = curr_energy;
            }
        }
    }

    // Ensure final rotations_out match the final verts_out when requested.
    if (rotations_out != NULL) {
        st = bm_cpu_mesh_arap_local_range(topo, verts_rest, verts_out, use_ew,
                                          rotations_out, 0u, nv, req_t,
                                          info != NULL, &curr_energy);
        if (st != BM_OK) {
            mesh_scratch_release(slot, sc);
            return st;
        }
    }

    if (info != NULL) {
        info->iters = outer_done;
        info->aux_iters = tot_pcg;
        info->converged = all_conv;
        info->rel_residual = last_res;
        info->energy = curr_energy;
        info->cpu_verts = nv;
    }

    mesh_scratch_release(slot, sc);
    return BM_OK;
}
