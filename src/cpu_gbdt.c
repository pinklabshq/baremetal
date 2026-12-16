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

#include <baremetal/gbdt.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON histogram GBDT training and inference engine:
//   - Parallel per-feature O(N) IEEE-754 radix-sort quantile binning
//   - 4-way unrolled branchless 8-step binary-search quantization + transpose
//   - 4-feature L1-resident double-precision 256-bin histogram construction
//   - Exact sibling histogram subtraction (H_large = H_parent - H_small)
//   - Exact L1/L2 regularized split-gain evaluation with missing-value routing
//   - 10-core order-preserving 2-way NEON/branchless sample partitioning
//   - Multi-tree L2 / binary logistic trainer with exact subtraction trick
//   - 8-row interleaved L1-tiled branchless forest inference

#define GBDT_MAX_BYTES ((size_t)4u << 30)
#define GBDT_CPU_SCRATCH_SLOTS 4u
#define GBDT_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)

#define GBDT_PACKED_MAGIC 0x47424454u
#define GBDT_PACKED_VERSION 1u
#define GBDT_PACKED_HEADER_BYTES 64u
#define GBDT_META_LEAF 0x80000000u
#define GBDT_META_DEF_LEFT 0x40000000u
#define GBDT_META_FEAT_MASK 0x3FFFFFFFu

typedef struct gbdt_packed_header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_trees;
    uint32_t n_features;
    uint32_t max_depth;
    uint32_t is_level_order;
    uint32_t nodes_per_tree;
    uint32_t total_nodes;
    uint32_t objective;
    uint32_t base_score_bits;
    uint32_t nodes_byte_off;
    uint32_t pad[5];
} gbdt_packed_header;

typedef struct gbdt_flat_node {
    float val;
    uint32_t meta;
} gbdt_flat_node;

typedef struct gbdt_gen_node {
    float val;
    uint32_t meta;
    int32_t left;
    int32_t right;
} gbdt_gen_node;

typedef struct gbdt_dhist_bin {
    double sum_g;
    double sum_h;
    uint32_t count;
    uint32_t pad;
} gbdt_dhist_bin;

_Static_assert(sizeof(gbdt_packed_header) == GBDT_PACKED_HEADER_BYTES,
               "gbdt_packed_header size mismatch");
_Static_assert(sizeof(gbdt_flat_node) == 8u, "gbdt_flat_node size mismatch");
_Static_assert(sizeof(gbdt_gen_node) == 16u, "gbdt_gen_node size mismatch");
_Static_assert(sizeof(bm_gbdt_hist_bin) == BM_GBDT_HIST_BIN_BYTES,
               "bm_gbdt_hist_bin size mismatch");
_Static_assert(sizeof(bm_gbdt_split_result) == BM_GBDT_SPLIT_RESULT_BYTES,
               "bm_gbdt_split_result size mismatch");

// ---------------------------------------------------------------------------
// Core Count & Bounded CPU Scratch Cache (<= 32 MiB, destructor-freed)
// ---------------------------------------------------------------------------

static pthread_once_t g_gbdt_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_gbdt_pcores = 1u;

static void detect_gbdt_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_GBDT_MAX_THREADS) {
        cores = BM_GBDT_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_gbdt_pcores = cores;
}

static uint32_t gbdt_pcores(void)
{
    pthread_once(&g_gbdt_pcores_once, detect_gbdt_pcores);
    return g_gbdt_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? gbdt_pcores() : requested;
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

typedef struct gbdt_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} gbdt_scratch_slot;

static pthread_mutex_t g_gbdt_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static gbdt_scratch_slot g_gbdt_scratch[GBDT_CPU_SCRATCH_SLOTS];
static size_t g_gbdt_scratch_total_cap = 0u;

static void *gbdt_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= GBDT_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_gbdt_scratch_lock);
        for (uint32_t i = 0u; i < GBDT_CPU_SCRATCH_SLOTS; i++) {
            if (!g_gbdt_scratch[i].in_use && g_gbdt_scratch[i].cap >= bytes) {
                g_gbdt_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_gbdt_scratch[i].ptr;
                pthread_mutex_unlock(&g_gbdt_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < GBDT_CPU_SCRATCH_SLOTS; i++) {
            if (!g_gbdt_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_gbdt_scratch[i].cap;
                if (g_gbdt_scratch_total_cap - cur_cap + new_cap <=
                    GBDT_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_gbdt_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_gbdt_scratch_lock);
                        return NULL;
                    }
                    g_gbdt_scratch_total_cap =
                        g_gbdt_scratch_total_cap - cur_cap + new_cap;
                    g_gbdt_scratch[i].ptr = np;
                    g_gbdt_scratch[i].cap = new_cap;
                    g_gbdt_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_gbdt_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_gbdt_scratch_lock);
    }
    return malloc(bytes);
}

static void gbdt_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_gbdt_scratch_lock);
        g_gbdt_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_gbdt_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_gbdt_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_gbdt_scratch_lock);
    for (uint32_t i = 0u; i < GBDT_CPU_SCRATCH_SLOTS; i++) {
        free(g_gbdt_scratch[i].ptr);
        g_gbdt_scratch[i].ptr = NULL;
        g_gbdt_scratch[i].cap = 0u;
        g_gbdt_scratch[i].in_use = 0;
    }
    g_gbdt_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_gbdt_scratch_lock);
}

// ---------------------------------------------------------------------------
// Utility, Overflow, Overlap, & Descriptor Validation
// ---------------------------------------------------------------------------

static inline int mul_size_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline size_t align16_sz(size_t n)
{
    return (n + 15u) & ~(size_t)15u;
}

static inline int ranges_overlap(const void *a, size_t a_bytes, const void *b,
                                 size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    if (ua < ub) {
        return (ub - ua) < a_bytes;
    }
    return (ua - ub) < b_bytes;
}

static inline int ranges_partial_overlap(const void *a, size_t a_bytes,
                                         const void *b, size_t b_bytes)
{
    if (a == b) {
        return 0;
    }
    return ranges_overlap(a, a_bytes, b, b_bytes);
}

static inline uint64_t splitmix64_next(uint64_t *state)
{
    uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static inline uint32_t f32_to_bits(float x)
{
    uint32_t u = 0u;
    memcpy(&u, &x, sizeof u);
    return u;
}

static inline float bits_to_f32(uint32_t u)
{
    float x = 0.0f;
    memcpy(&x, &u, sizeof x);
    return x;
}

static inline uint32_t f32_to_sortable_u32(float x)
{
    uint32_t u = f32_to_bits(x);
    uint32_t mask = (u >> 31) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static inline float sortable_u32_to_f32(uint32_t s)
{
    uint32_t mask = ((s >> 31) != 0u) ? 0x80000000u : 0xFFFFFFFFu;
    return bits_to_f32(s ^ mask);
}

static inline int valid_objective(bm_gbdt_objective obj)
{
    return obj == BM_GBDT_OBJ_L2 || obj == BM_GBDT_OBJ_LOGISTIC;
}

static inline float sigmoid_f32(float x)
{
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

static inline double sigmoid_f64(double x)
{
    if (x >= 0.0) {
        double e = exp(-x);
        return 1.0 / (1.0 + e);
    }
    double e = exp(x);
    return e / (1.0 + e);
}

static inline double logloss_f64(double pred, double y)
{
    double ax = fabs(pred);
    double mx = pred > 0.0 ? pred : 0.0;
    return mx + log1p(exp(-ax)) - y * pred;
}

bm_status bm_gbdt_params_check(const bm_gbdt_params *params)
{
    if (params == NULL) {
        return BM_OK;
    }
    if (params->threads > BM_GBDT_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_gbdt_fit_bins_desc_check(const bm_gbdt_fit_bins_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->n_samples == 0u || desc->n_features == 0u || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->max_bins == 0u || desc->max_bins > BM_GBDT_MAX_FINITE_BINS) {
        return BM_ERR_RANGE;
    }
    size_t nf = 0u, bytes = 0u, ebytes = 0u;
    if (mul_size_ovf(desc->n_samples, desc->n_features, &nf) ||
        mul_size_ovf(nf, sizeof(float), &bytes) || bytes > GBDT_MAX_BYTES ||
        mul_size_ovf(desc->n_features, BM_GBDT_EDGE_STRIDE * sizeof(float),
                     &ebytes) ||
        ebytes > GBDT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gbdt_quantize_desc_check(const bm_gbdt_quantize_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->n_samples == 0u || desc->n_features == 0u || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    size_t nf = 0u, xbytes = 0u, ebytes = 0u;
    if (mul_size_ovf(desc->n_samples, desc->n_features, &nf) ||
        mul_size_ovf(nf, sizeof(float), &xbytes) || xbytes > GBDT_MAX_BYTES ||
        mul_size_ovf(desc->n_features, BM_GBDT_EDGE_STRIDE * sizeof(float),
                     &ebytes) ||
        ebytes > GBDT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gbdt_hist_desc_check(const bm_gbdt_hist_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->n_samples == 0u || desc->n_features == 0u || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n_active > desc->n_samples) {
        return BM_ERR_RANGE;
    }
    size_t nf = 0u, hbytes = 0u;
    if (mul_size_ovf(desc->n_samples, desc->n_features, &nf) ||
        nf > GBDT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    hbytes = bm_gbdt_hist_bytes(1u, desc->n_features);
    if (hbytes == 0u || hbytes > GBDT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gbdt_split_desc_check(const bm_gbdt_split_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->n_nodes == 0u || desc->n_features == 0u || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->min_child_samples == 0u) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->reg_lambda) || desc->reg_lambda < 0.0f ||
        !isfinite(desc->reg_alpha) || desc->reg_alpha < 0.0f ||
        !isfinite(desc->min_child_weight) || desc->min_child_weight < 0.0f ||
        !isfinite(desc->min_split_gain) || desc->min_split_gain < 0.0f) {
        return BM_ERR_RANGE;
    }
    size_t hbytes = bm_gbdt_hist_bytes(desc->n_nodes, desc->n_features);
    if (hbytes == 0u || hbytes > GBDT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gbdt_part_desc_check(const bm_gbdt_part_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->n_samples == 0u || desc->n_features == 0u) {
        return BM_ERR_ARG;
    }
    if (desc->n_active > desc->n_samples || desc->feature >= desc->n_features ||
        desc->split_bin >= BM_GBDT_MAX_FINITE_BINS || desc->default_left > 1u) {
        return BM_ERR_RANGE;
    }
    size_t nf = 0u;
    if (mul_size_ovf(desc->n_samples, desc->n_features, &nf) ||
        nf > GBDT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gbdt_train_desc_check(const bm_gbdt_train_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->n_samples == 0u || desc->n_features == 0u ||
        desc->n_trees == 0u || !valid_objective(desc->objective) ||
        desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->max_depth == 0u || desc->max_depth > BM_GBDT_MAX_DEPTH ||
        desc->min_child_samples == 0u) {
        return BM_ERR_RANGE;
    }
    if (!isfinite(desc->learning_rate) || desc->learning_rate <= 0.0f ||
        !isfinite(desc->reg_lambda) || desc->reg_lambda < 0.0f ||
        !isfinite(desc->reg_alpha) || desc->reg_alpha < 0.0f ||
        !isfinite(desc->min_child_weight) || desc->min_child_weight < 0.0f ||
        !isfinite(desc->min_split_gain) || desc->min_split_gain < 0.0f ||
        !isfinite(desc->colsample_bytree) || desc->colsample_bytree < 0.0f ||
        desc->colsample_bytree > 1.0f) {
        return BM_ERR_RANGE;
    }
    size_t nf = 0u;
    if (mul_size_ovf(desc->n_samples, desc->n_features, &nf) ||
        nf > GBDT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    uint32_t npt = (1u << (desc->max_depth + 1u)) - 1u;
    size_t tot_nodes = 0u;
    if (mul_size_ovf(desc->n_trees, npt, &tot_nodes) ||
        tot_nodes > (size_t)UINT32_MAX / 16u) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_gbdt_predict_desc_check(const bm_gbdt_predict_desc *desc)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->n_samples == 0u || desc->n_features == 0u || desc->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->apply_sigmoid > 1u) {
        return BM_ERR_RANGE;
    }
    size_t nf = 0u, bytes = 0u;
    if (mul_size_ovf(desc->n_samples, desc->n_features, &nf) ||
        mul_size_ovf(nf, sizeof(float), &bytes) || bytes > GBDT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

size_t bm_gbdt_hist_bytes(uint32_t n_nodes, uint32_t n_features)
{
    if (n_nodes == 0u || n_features == 0u) {
        return 0u;
    }
    size_t nf = 0u, bins = 0u, bytes = 0u;
    if (mul_size_ovf(n_nodes, n_features, &nf) ||
        mul_size_ovf(nf, BM_GBDT_MAX_BINS, &bins) ||
        mul_size_ovf(bins, sizeof(bm_gbdt_hist_bin), &bytes)) {
        return 0u;
    }
    return bytes;
}

static bm_status check_general_tree_acyclic(const bm_gbdt_model *m,
                                            uint32_t off, uint32_t tlen)
{
    // Iterative DFS enforcing depth <= max_depth and verifying no cycles.
    // Max depth is 12, so stack height is at most 14.
    uint32_t st_node[BM_GBDT_MAX_DEPTH + 4u];
    uint32_t st_depth[BM_GBDT_MAX_DEPTH + 4u];
    uint32_t top = 0u;
    st_node[top] = 0u;
    st_depth[top] = 0u;
    top++;
    while (top > 0u) {
        top--;
        uint32_t u = st_node[top];
        uint32_t d = st_depth[top];
        if (u >= tlen) {
            return BM_ERR_FORMAT;
        }
        int32_t feat = m->split_feature[off + u];
        int32_t lc = m->left_child[off + u];
        int32_t rc = m->right_child[off + u];
        if (feat < 0) {
            if (feat != -1 || lc != -1 || rc != -1 ||
                !isfinite(m->leaf_value[off + u])) {
                return BM_ERR_FORMAT;
            }
            continue;
        }
        if ((uint32_t)feat >= m->n_features || d >= m->max_depth ||
            m->split_bin[off + u] >= BM_GBDT_MAX_FINITE_BINS ||
            m->default_left[off + u] > 1u ||
            isnan(m->split_threshold[off + u]) || lc < 0 || rc < 0 ||
            (uint32_t)lc >= tlen || (uint32_t)rc >= tlen ||
            (uint32_t)lc == u || (uint32_t)rc == u) {
            return BM_ERR_FORMAT;
        }
        st_node[top] = (uint32_t)rc;
        st_depth[top] = d + 1u;
        top++;
        st_node[top] = (uint32_t)lc;
        st_depth[top] = d + 1u;
        top++;
    }
    return BM_OK;
}

bm_status bm_gbdt_model_check(const bm_gbdt_model *model)
{
    if (model == NULL) {
        return BM_ERR_ARG;
    }
    if (model->n_trees == 0u || model->n_features == 0u ||
        model->n_features > GBDT_META_FEAT_MASK || model->max_depth == 0u ||
        model->max_depth > BM_GBDT_MAX_DEPTH || model->total_nodes == 0u ||
        !valid_objective(model->objective) || !isfinite(model->base_score) ||
        model->is_level_order > 1u) {
        return BM_ERR_FORMAT;
    }
    if (model->tree_offsets == NULL || model->split_feature == NULL ||
        model->split_bin == NULL || model->default_left == NULL ||
        model->split_threshold == NULL || model->left_child == NULL ||
        model->right_child == NULL || model->leaf_value == NULL) {
        return BM_ERR_FORMAT;
    }
    if (model->tree_offsets[0] != 0u ||
        model->tree_offsets[model->n_trees] != model->total_nodes) {
        return BM_ERR_FORMAT;
    }
    const uint32_t heap_npt = (1u << (model->max_depth + 1u)) - 1u;
    for (uint32_t t = 0u; t < model->n_trees; t++) {
        uint32_t s = model->tree_offsets[t];
        uint32_t e = model->tree_offsets[t + 1u];
        if (e <= s || e > model->total_nodes) {
            return BM_ERR_FORMAT;
        }
        uint32_t tlen = e - s;
        if (model->is_level_order != 0u) {
            if (tlen != heap_npt) {
                return BM_ERR_FORMAT;
            }
            for (uint32_t u = 0u; u < tlen; u++) {
                int32_t feat = model->split_feature[s + u];
                int32_t lc = model->left_child[s + u];
                int32_t rc = model->right_child[s + u];
                if (feat < 0) {
                    if (feat != -1 || lc != -1 || rc != -1 ||
                        !isfinite(model->leaf_value[s + u])) {
                        return BM_ERR_FORMAT;
                    }
                } else {
                    if ((uint32_t)feat >= model->n_features ||
                        2u * u + 2u >= tlen || lc != (int32_t)(2u * u + 1u) ||
                        rc != (int32_t)(2u * u + 2u) ||
                        model->split_bin[s + u] >= BM_GBDT_MAX_FINITE_BINS ||
                        model->default_left[s + u] > 1u ||
                        isnan(model->split_threshold[s + u])) {
                        return BM_ERR_FORMAT;
                    }
                }
            }
        } else {
            bm_status st = check_general_tree_acyclic(model, s, tlen);
            if (st != BM_OK) {
                return st;
            }
        }
    }
    return BM_OK;
}

void bm_gbdt_model_free(bm_gbdt_model *model)
{
    if (model == NULL) {
        return;
    }
    free(model->tree_offsets);
    free(model->split_feature);
    free(model->split_bin);
    free(model->default_left);
    free(model->split_threshold);
    free(model->left_child);
    free(model->right_child);
    free(model->leaf_value);
    memset(model, 0, sizeof *model);
}

size_t bm_gbdt_packed_model_bytes(const bm_gbdt_model *model)
{
    if (bm_gbdt_model_check(model) != BM_OK) {
        return 0u;
    }
    if (model->is_level_order != 0u) {
        size_t nb = 0u;
        if (mul_size_ovf(model->total_nodes, sizeof(gbdt_flat_node), &nb) ||
            nb > GBDT_MAX_BYTES - GBDT_PACKED_HEADER_BYTES) {
            return 0u;
        }
        return GBDT_PACKED_HEADER_BYTES + nb;
    }
    size_t off_bytes = 0u, nb = 0u;
    if (mul_size_ovf((size_t)model->n_trees + 1u, sizeof(uint32_t),
                     &off_bytes)) {
        return 0u;
    }
    off_bytes = align16_sz(off_bytes);
    if (mul_size_ovf(model->total_nodes, sizeof(gbdt_gen_node), &nb) ||
        off_bytes > GBDT_MAX_BYTES - GBDT_PACKED_HEADER_BYTES ||
        nb > GBDT_MAX_BYTES - GBDT_PACKED_HEADER_BYTES - off_bytes) {
        return 0u;
    }
    return GBDT_PACKED_HEADER_BYTES + off_bytes + nb;
}

bm_status bm_gbdt_pack_model(const bm_gbdt_model *model, void *dst,
                             size_t dst_bytes)
{
    bm_status st = bm_gbdt_model_check(model);
    if (st != BM_OK) {
        return st;
    }
    if (dst == NULL) {
        return BM_ERR_ARG;
    }
    size_t need = bm_gbdt_packed_model_bytes(model);
    if (need == 0u || dst_bytes < need) {
        return BM_ERR_RANGE;
    }
    uint8_t *out = (uint8_t *)dst;
    memset(out, 0, need);

    gbdt_packed_header hdr;
    memset(&hdr, 0, sizeof hdr);
    hdr.magic = GBDT_PACKED_MAGIC;
    hdr.version = GBDT_PACKED_VERSION;
    hdr.n_trees = model->n_trees;
    hdr.n_features = model->n_features;
    hdr.max_depth = model->max_depth;
    hdr.is_level_order = model->is_level_order;
    hdr.nodes_per_tree = model->is_level_order != 0u
                             ? ((1u << (model->max_depth + 1u)) - 1u)
                             : 0u;
    hdr.total_nodes = model->total_nodes;
    hdr.objective = (uint32_t)model->objective;
    hdr.base_score_bits = f32_to_bits(model->base_score);

    if (model->is_level_order != 0u) {
        hdr.nodes_byte_off = GBDT_PACKED_HEADER_BYTES;
        memcpy(out, &hdr, sizeof hdr);
        gbdt_flat_node *nodes =
            (gbdt_flat_node *)(out + GBDT_PACKED_HEADER_BYTES);
        for (uint32_t i = 0u; i < model->total_nodes; i++) {
            int32_t f = model->split_feature[i];
            if (f < 0) {
                nodes[i].val = model->leaf_value[i];
                nodes[i].meta = GBDT_META_LEAF;
            } else {
                nodes[i].val = model->split_threshold[i];
                nodes[i].meta =
                    ((uint32_t)f & GBDT_META_FEAT_MASK) |
                    (model->default_left[i] != 0u ? GBDT_META_DEF_LEFT : 0u);
            }
        }
    } else {
        size_t off_bytes =
            align16_sz(((size_t)model->n_trees + 1u) * sizeof(uint32_t));
        hdr.nodes_byte_off = (uint32_t)(GBDT_PACKED_HEADER_BYTES + off_bytes);
        memcpy(out, &hdr, sizeof hdr);
        memcpy(out + GBDT_PACKED_HEADER_BYTES, model->tree_offsets,
               ((size_t)model->n_trees + 1u) * sizeof(uint32_t));
        gbdt_gen_node *nodes = (gbdt_gen_node *)(out + hdr.nodes_byte_off);
        for (uint32_t i = 0u; i < model->total_nodes; i++) {
            int32_t f = model->split_feature[i];
            if (f < 0) {
                nodes[i].val = model->leaf_value[i];
                nodes[i].meta = GBDT_META_LEAF;
                nodes[i].left = -1;
                nodes[i].right = -1;
            } else {
                nodes[i].val = model->split_threshold[i];
                nodes[i].meta =
                    ((uint32_t)f & GBDT_META_FEAT_MASK) |
                    (model->default_left[i] != 0u ? GBDT_META_DEF_LEFT : 0u);
                nodes[i].left = model->left_child[i];
                nodes[i].right = model->right_child[i];
            }
        }
    }
    return BM_OK;
}

static bm_status validate_packed_model(const void *packed, size_t packed_bytes,
                                       uint32_t n_features,
                                       gbdt_packed_header *hdr_out)
{
    if (packed == NULL || packed_bytes < GBDT_PACKED_HEADER_BYTES) {
        return BM_ERR_FORMAT;
    }
    gbdt_packed_header hdr;
    memcpy(&hdr, packed, sizeof hdr);
    if (hdr.magic != GBDT_PACKED_MAGIC || hdr.version != GBDT_PACKED_VERSION ||
        hdr.n_trees == 0u || hdr.n_features == 0u ||
        hdr.n_features != n_features || hdr.max_depth == 0u ||
        hdr.max_depth > BM_GBDT_MAX_DEPTH || hdr.total_nodes == 0u ||
        hdr.is_level_order > 1u) {
        return BM_ERR_FORMAT;
    }
    size_t need = 0u;
    if (hdr.is_level_order != 0u) {
        uint32_t exp_npt = (1u << (hdr.max_depth + 1u)) - 1u;
        size_t tot = 0u, nb = 0u;
        if (hdr.nodes_per_tree != exp_npt ||
            hdr.nodes_byte_off != GBDT_PACKED_HEADER_BYTES ||
            mul_size_ovf(hdr.n_trees, exp_npt, &tot) ||
            tot != hdr.total_nodes ||
            mul_size_ovf(hdr.total_nodes, sizeof(gbdt_flat_node), &nb)) {
            return BM_ERR_FORMAT;
        }
        need = GBDT_PACKED_HEADER_BYTES + nb;
    } else {
        size_t off_bytes =
            align16_sz(((size_t)hdr.n_trees + 1u) * sizeof(uint32_t));
        size_t nb = 0u;
        if (hdr.nodes_byte_off != GBDT_PACKED_HEADER_BYTES + off_bytes ||
            mul_size_ovf(hdr.total_nodes, sizeof(gbdt_gen_node), &nb)) {
            return BM_ERR_FORMAT;
        }
        need = (size_t)hdr.nodes_byte_off + nb;
    }
    if (packed_bytes < need) {
        return BM_ERR_FORMAT;
    }
    if (hdr.is_level_order == 0u) {
        const uint8_t *toff_raw =
            (const uint8_t *)packed + GBDT_PACKED_HEADER_BYTES;
        uint32_t prev = 0u, last = 0u;
        memcpy(&prev, toff_raw, sizeof prev);
        memcpy(&last, toff_raw + (size_t)hdr.n_trees * sizeof(uint32_t),
               sizeof last);
        if (prev != 0u || last != hdr.total_nodes) {
            return BM_ERR_FORMAT;
        }
        for (uint32_t t = 0u; t < hdr.n_trees; t++) {
            uint32_t next = 0u;
            memcpy(&next, toff_raw + (size_t)(t + 1u) * sizeof(uint32_t),
                   sizeof next);
            if (prev >= next) {
                return BM_ERR_FORMAT;
            }
            prev = next;
        }
    }
    if (hdr_out != NULL) {
        *hdr_out = hdr;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Deterministic Feature Subsampling Mask (Shared by CPU & GPU Trainers)
// ---------------------------------------------------------------------------

__attribute__((visibility("hidden"))) void
bm_cpu_gbdt_colsample_mask(uint32_t n_features, float colsample_bytree,
                           uint64_t seed, uint32_t tree_idx,
                           const uint8_t *base_mask, uint8_t *out_mask)
{
    uint32_t n_elig = 0u;
    for (uint32_t f = 0u; f < n_features; f++) {
        uint8_t en = (base_mask == NULL || base_mask[f] != 0u) ? 1u : 0u;
        out_mask[f] = en;
        n_elig += en;
    }
    if (n_elig <= 1u || colsample_bytree <= 0.0f || colsample_bytree >= 1.0f) {
        return;
    }
    double kf = floor((double)colsample_bytree * (double)n_elig);
    if (kf < 1.0) {
        kf = 1.0;
    }
    if (kf > (double)n_elig) {
        kf = (double)n_elig;
    }
    uint32_t k_keep = (uint32_t)kf;
    if (k_keep >= n_elig) {
        return;
    }

    uint32_t stack_ids[256];
    uint32_t *ids = stack_ids;
    if (n_elig > 256u) {
        ids = (uint32_t *)malloc((size_t)n_elig * sizeof(uint32_t));
        if (ids == NULL) {
            return;
        }
    }
    uint32_t pos = 0u;
    for (uint32_t f = 0u; f < n_features; f++) {
        if (out_mask[f] != 0u) {
            ids[pos++] = f;
        }
        out_mask[f] = 0u;
    }
    uint64_t rng = seed ^ ((uint64_t)(tree_idx + 1u) * 0x9E3779B97F4A7C15ull);
    for (uint32_t i = 0u; i < k_keep; i++) {
        uint32_t rem = n_elig - i;
        uint32_t j = i + (uint32_t)(splitmix64_next(&rng) % (uint64_t)rem);
        uint32_t tmp = ids[i];
        ids[i] = ids[j];
        ids[j] = tmp;
        out_mask[ids[i]] = 1u;
    }
    if (ids != stack_ids) {
        free(ids);
    }
}

// ---------------------------------------------------------------------------
// 1. Exact Columnar Quantile Edge Fitting & 8-Bit Quantization
// ---------------------------------------------------------------------------

static int cmp_u32_asc(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a;
    uint32_t y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static void radix_sort_u32(uint32_t *a, uint32_t *tmp, uint32_t n)
{
    if (n < 256u) {
        qsort(a, n, sizeof(uint32_t), cmp_u32_asc);
        return;
    }
    uint32_t *src = a;
    uint32_t *dst = tmp;
    for (uint32_t pass = 0u; pass < 4u; pass++) {
        uint32_t shift = pass * 8u;
        uint32_t hist[256];
        memset(hist, 0, sizeof hist);
        for (uint32_t i = 0u; i < n; i++) {
            hist[(src[i] >> shift) & 0xFFu]++;
        }
        // Skip pass if all keys share the same byte value.
        int trivial = 0;
        for (uint32_t b = 0u; b < 256u; b++) {
            if (hist[b] == n) {
                trivial = 1;
                break;
            }
        }
        if (trivial) {
            continue;
        }
        uint32_t sum = 0u;
        for (uint32_t b = 0u; b < 256u; b++) {
            uint32_t c = hist[b];
            hist[b] = sum;
            sum += c;
        }
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t v = src[i];
            dst[hist[(v >> shift) & 0xFFu]++] = v;
        }
        uint32_t *sw = src;
        src = dst;
        dst = sw;
    }
    if (src != a) {
        memcpy(a, src, (size_t)n * sizeof(uint32_t));
    }
}

typedef struct fit_bins_job {
    const float *x;
    float *edges_out;
    uint32_t *n_bins_out;
    uint32_t n_samples;
    uint32_t n_features;
    uint32_t max_bins;
    uint32_t parts;
    _Atomic int oom;
} fit_bins_job;

static void fit_bins_worker(void *ctx, uint32_t tid)
{
    fit_bins_job *j = (fit_bins_job *)ctx;
    const uint32_t F = j->n_features;
    const uint32_t N = j->n_samples;
    const uint32_t f0 = (uint32_t)(((uint64_t)F * tid) / j->parts);
    const uint32_t f1 = (uint32_t)(((uint64_t)F * (tid + 1u)) / j->parts);
    if (f0 >= f1) {
        return;
    }
    uint32_t *keys = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *tmp = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    if (keys == NULL || tmp == NULL) {
        free(keys);
        free(tmp);
        atomic_store_explicit(&j->oom, 1, memory_order_relaxed);
        return;
    }

    for (uint32_t f = f0; f < f1; f++) {
        uint32_t m = 0u;
        const float *xp = j->x + f;
        for (uint32_t i = 0u; i < N; i++) {
            float v = xp[(size_t)i * F];
            if (!isnan(v)) {
                keys[m++] = f32_to_sortable_u32(v);
            }
        }
        float *ep = j->edges_out + (size_t)f * BM_GBDT_EDGE_STRIDE;
        uint32_t ne = 0u;
        if (m > 1u && j->max_bins > 1u) {
            radix_sort_u32(keys, tmp, m);
            float min_v = sortable_u32_to_f32(keys[0]);
            float max_v = sortable_u32_to_f32(keys[m - 1u]);
            if (min_v < max_v) {
                float prev = -INFINITY;
                for (uint32_t k = 1u; k < j->max_bins; k++) {
                    uint64_t q =
                        ((uint64_t)k * (uint64_t)m - 1ull) / j->max_bins;
                    float val = sortable_u32_to_f32(keys[(uint32_t)q]);
                    if (val < max_v && (ne == 0u || val > prev)) {
                        ep[ne++] = val;
                        prev = val;
                    }
                }
                if (ne == 0u) {
                    ep[ne++] = min_v;
                }
            }
        }
        for (uint32_t k = ne; k < BM_GBDT_EDGE_STRIDE; k++) {
            ep[k] = INFINITY;
        }
        j->n_bins_out[f] = ne + 1u;
    }
    free(keys);
    free(tmp);
}

bm_status bm_cpu_gbdt_fit_bins_f32(const bm_gbdt_fit_bins_desc *desc,
                                   const float *x, float *edges_out,
                                   uint32_t *n_bins_out,
                                   const bm_gbdt_params *params)
{
    bm_status st = bm_gbdt_fit_bins_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (x == NULL || edges_out == NULL || n_bins_out == NULL) {
        return BM_ERR_ARG;
    }
    size_t x_bytes = (size_t)desc->n_samples * desc->n_features * sizeof(float);
    size_t e_bytes =
        (size_t)desc->n_features * BM_GBDT_EDGE_STRIDE * sizeof(float);
    size_t nb_bytes = (size_t)desc->n_features * sizeof(uint32_t);
    if (ranges_overlap(x, x_bytes, edges_out, e_bytes) ||
        ranges_overlap(x, x_bytes, n_bins_out, nb_bytes) ||
        ranges_overlap(edges_out, e_bytes, n_bins_out, nb_bytes)) {
        return BM_ERR_ARG;
    }

    uint32_t req = params != NULL ? params->threads : 0u;
    uint32_t parts = resolve_threads(req, desc->n_features, 1u);
    fit_bins_job job;
    job.x = x;
    job.edges_out = edges_out;
    job.n_bins_out = n_bins_out;
    job.n_samples = desc->n_samples;
    job.n_features = desc->n_features;
    job.max_bins = desc->max_bins;
    job.parts = parts;
    atomic_init(&job.oom, 0);

    if (parts <= 1u) {
        fit_bins_worker(&job, 0u);
    } else {
        bm_sme_pool_run(fit_bins_worker, &job, parts);
    }
    return atomic_load(&job.oom) ? BM_ERR_MEMORY : BM_OK;
}

static inline uint8_t bsearch_bin_256(float x, const float *e)
{
    uint32_t b = 0u;
    b += (x > e[b + 127u]) ? 128u : 0u;
    b += (x > e[b + 63u]) ? 64u : 0u;
    b += (x > e[b + 31u]) ? 32u : 0u;
    b += (x > e[b + 15u]) ? 16u : 0u;
    b += (x > e[b + 7u]) ? 8u : 0u;
    b += (x > e[b + 3u]) ? 4u : 0u;
    b += (x > e[b + 1u]) ? 2u : 0u;
    b += (x > e[b + 0u]) ? 1u : 0u;
    return (x != x) ? (uint8_t)BM_GBDT_MISSING_BIN : (uint8_t)b;
}

static bm_status build_padded_edges(uint32_t n_features, const float *edges,
                                    const uint32_t *n_bins, float *e_pad)
{
    for (uint32_t f = 0u; f < n_features; f++) {
        uint32_t nb = n_bins[f];
        if (nb == 0u || nb > BM_GBDT_MAX_FINITE_BINS) {
            return BM_ERR_RANGE;
        }
        uint32_t ne = nb - 1u;
        const float *src = edges + (size_t)f * BM_GBDT_EDGE_STRIDE;
        float *dst = e_pad + (size_t)f * BM_GBDT_EDGE_STRIDE;
        for (uint32_t k = 0u; k < ne; k++) {
            if (isnan(src[k])) {
                return BM_ERR_NONFINITE;
            }
            dst[k] = src[k];
        }
        for (uint32_t k = ne; k < BM_GBDT_EDGE_STRIDE; k++) {
            dst[k] = INFINITY;
        }
    }
    return BM_OK;
}

typedef struct quant_rows_job {
    const float *x;
    const float *e_pad;
    uint8_t *x_bin_col;
    uint8_t *x_bin_row;
    uint32_t n_samples;
    uint32_t n_features;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t parts;
} quant_rows_job;

static void quant_rows_worker(void *ctx, uint32_t tid)
{
    quant_rows_job *j = (quant_rows_job *)ctx;
    const uint32_t total = j->row_end - j->row_start;
    const uint32_t r0 =
        j->row_start + (uint32_t)(((uint64_t)total * tid) / j->parts);
    const uint32_t r1 =
        j->row_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / j->parts);
    if (r0 >= r1) {
        return;
    }
    const uint32_t N = j->n_samples;
    const uint32_t F = j->n_features;
    const float *x = j->x;
    const float *ep = j->e_pad;
    uint8_t *col = j->x_bin_col;
    uint8_t *row = j->x_bin_row;

    // 64-row L1-resident strips keep X strip and e_pad[f] hot while writing
    // full cache-line bursts to x_bin_col[f * N + r].
    for (uint32_t rs = r0; rs < r1; rs += 64u) {
        uint32_t re = rs + 64u;
        if (re > r1) {
            re = r1;
        }
        for (uint32_t f = 0u; f < F; f++) {
            const float *ef = ep + (size_t)f * BM_GBDT_EDGE_STRIDE;
            uint8_t *cdst = col != NULL ? (col + (size_t)f * N) : NULL;
            uint32_t r = rs;
            for (; r + 4u <= re; r += 4u) {
                float x0 = x[(size_t)(r + 0u) * F + f];
                float x1 = x[(size_t)(r + 1u) * F + f];
                float x2 = x[(size_t)(r + 2u) * F + f];
                float x3 = x[(size_t)(r + 3u) * F + f];
                uint8_t b0 = bsearch_bin_256(x0, ef);
                uint8_t b1 = bsearch_bin_256(x1, ef);
                uint8_t b2 = bsearch_bin_256(x2, ef);
                uint8_t b3 = bsearch_bin_256(x3, ef);
                if (cdst != NULL) {
                    cdst[r + 0u] = b0;
                    cdst[r + 1u] = b1;
                    cdst[r + 2u] = b2;
                    cdst[r + 3u] = b3;
                }
                if (row != NULL) {
                    row[(size_t)(r + 0u) * F + f] = b0;
                    row[(size_t)(r + 1u) * F + f] = b1;
                    row[(size_t)(r + 2u) * F + f] = b2;
                    row[(size_t)(r + 3u) * F + f] = b3;
                }
            }
            for (; r < re; r++) {
                uint8_t b = bsearch_bin_256(x[(size_t)r * F + f], ef);
                if (cdst != NULL) {
                    cdst[r] = b;
                }
                if (row != NULL) {
                    row[(size_t)r * F + f] = b;
                }
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gbdt_quantize_rows_range(const bm_gbdt_quantize_desc *desc,
                                const float *x, const float *edges,
                                const uint32_t *n_bins, uint8_t *x_bin_col,
                                uint8_t *x_bin_row, uint32_t row_start,
                                uint32_t row_end, uint32_t threads)
{
    if (row_start >= row_end) {
        return BM_OK;
    }
    size_t e_bytes =
        (size_t)desc->n_features * BM_GBDT_EDGE_STRIDE * sizeof(float);
    int slot = -1;
    float *e_pad = (float *)gbdt_scratch_borrow(e_bytes, &slot);
    if (e_pad == NULL) {
        return BM_ERR_MEMORY;
    }
    bm_status st = build_padded_edges(desc->n_features, edges, n_bins, e_pad);
    if (st != BM_OK) {
        gbdt_scratch_release(slot, e_pad);
        return st;
    }
    uint64_t work = (uint64_t)(row_end - row_start) * desc->n_features;
    uint32_t parts = resolve_threads(threads, row_end - row_start, 1u);
    if (work < 4096ull) {
        parts = 1u;
    }
    quant_rows_job job;
    job.x = x;
    job.e_pad = e_pad;
    job.x_bin_col = x_bin_col;
    job.x_bin_row = x_bin_row;
    job.n_samples = desc->n_samples;
    job.n_features = desc->n_features;
    job.row_start = row_start;
    job.row_end = row_end;
    job.parts = parts;
    if (parts <= 1u) {
        quant_rows_worker(&job, 0u);
    } else {
        bm_sme_pool_run(quant_rows_worker, &job, parts);
    }
    gbdt_scratch_release(slot, e_pad);
    return BM_OK;
}

bm_status bm_cpu_gbdt_quantize_f32(const bm_gbdt_quantize_desc *desc,
                                   const float *x, const float *edges,
                                   const uint32_t *n_bins, uint8_t *x_bin_col,
                                   uint8_t *x_bin_row,
                                   const bm_gbdt_params *params)
{
    bm_status st = bm_gbdt_quantize_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (x == NULL || edges == NULL || n_bins == NULL ||
        (x_bin_col == NULL && x_bin_row == NULL)) {
        return BM_ERR_ARG;
    }
    size_t nf = (size_t)desc->n_samples * desc->n_features;
    size_t x_bytes = nf * sizeof(float);
    size_t e_bytes =
        (size_t)desc->n_features * BM_GBDT_EDGE_STRIDE * sizeof(float);
    size_t nb_bytes = (size_t)desc->n_features * sizeof(uint32_t);
    if (x_bin_col != NULL &&
        (ranges_overlap(x_bin_col, nf, x, x_bytes) ||
         ranges_overlap(x_bin_col, nf, edges, e_bytes) ||
         ranges_overlap(x_bin_col, nf, n_bins, nb_bytes))) {
        return BM_ERR_ARG;
    }
    if (x_bin_row != NULL &&
        (ranges_overlap(x_bin_row, nf, x, x_bytes) ||
         ranges_overlap(x_bin_row, nf, edges, e_bytes) ||
         ranges_overlap(x_bin_row, nf, n_bins, nb_bytes))) {
        return BM_ERR_ARG;
    }
    if (x_bin_col != NULL && x_bin_row != NULL &&
        ranges_overlap(x_bin_col, nf, x_bin_row, nf)) {
        return BM_ERR_ARG;
    }
    uint32_t req = params != NULL ? params->threads : 0u;
    return bm_cpu_gbdt_quantize_rows_range(desc, x, edges, n_bins, x_bin_col,
                                           x_bin_row, 0u, desc->n_samples, req);
}

// ---------------------------------------------------------------------------
// 2. 4-Feature L1-Resident Double-Precision Histogram Builder + Subtraction
// ---------------------------------------------------------------------------

static void hist_build_4feat_contig(const uint8_t *col0, const uint8_t *col1,
                                    const uint8_t *col2, const uint8_t *col3,
                                    const float *grad, const float *hess,
                                    uint32_t n_start, uint32_t n_end,
                                    gbdt_dhist_bin *h0, gbdt_dhist_bin *h1,
                                    gbdt_dhist_bin *h2, gbdt_dhist_bin *h3)
{
    uint32_t i = n_start;
    for (; i + 4u <= n_end; i += 4u) {
        uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
        memcpy(&w0, col0 + i, 4u);
        memcpy(&w1, col1 + i, 4u);
        memcpy(&w2, col2 + i, 4u);
        memcpy(&w3, col3 + i, 4u);
        double g0 = (double)grad[i + 0u], s0 = (double)hess[i + 0u];
        double g1 = (double)grad[i + 1u], s1 = (double)hess[i + 1u];
        double g2 = (double)grad[i + 2u], s2 = (double)hess[i + 2u];
        double g3 = (double)grad[i + 3u], s3 = (double)hess[i + 3u];

        uint32_t b;
        b = w0 & 0xFFu;
        h0[b].sum_g += g0;
        h0[b].sum_h += s0;
        h0[b].count++;
        b = (w0 >> 8) & 0xFFu;
        h0[b].sum_g += g1;
        h0[b].sum_h += s1;
        h0[b].count++;
        b = (w0 >> 16) & 0xFFu;
        h0[b].sum_g += g2;
        h0[b].sum_h += s2;
        h0[b].count++;
        b = (w0 >> 24) & 0xFFu;
        h0[b].sum_g += g3;
        h0[b].sum_h += s3;
        h0[b].count++;

        b = w1 & 0xFFu;
        h1[b].sum_g += g0;
        h1[b].sum_h += s0;
        h1[b].count++;
        b = (w1 >> 8) & 0xFFu;
        h1[b].sum_g += g1;
        h1[b].sum_h += s1;
        h1[b].count++;
        b = (w1 >> 16) & 0xFFu;
        h1[b].sum_g += g2;
        h1[b].sum_h += s2;
        h1[b].count++;
        b = (w1 >> 24) & 0xFFu;
        h1[b].sum_g += g3;
        h1[b].sum_h += s3;
        h1[b].count++;

        b = w2 & 0xFFu;
        h2[b].sum_g += g0;
        h2[b].sum_h += s0;
        h2[b].count++;
        b = (w2 >> 8) & 0xFFu;
        h2[b].sum_g += g1;
        h2[b].sum_h += s1;
        h2[b].count++;
        b = (w2 >> 16) & 0xFFu;
        h2[b].sum_g += g2;
        h2[b].sum_h += s2;
        h2[b].count++;
        b = (w2 >> 24) & 0xFFu;
        h2[b].sum_g += g3;
        h2[b].sum_h += s3;
        h2[b].count++;

        b = w3 & 0xFFu;
        h3[b].sum_g += g0;
        h3[b].sum_h += s0;
        h3[b].count++;
        b = (w3 >> 8) & 0xFFu;
        h3[b].sum_g += g1;
        h3[b].sum_h += s1;
        h3[b].count++;
        b = (w3 >> 16) & 0xFFu;
        h3[b].sum_g += g2;
        h3[b].sum_h += s2;
        h3[b].count++;
        b = (w3 >> 24) & 0xFFu;
        h3[b].sum_g += g3;
        h3[b].sum_h += s3;
        h3[b].count++;
    }
    for (; i < n_end; i++) {
        double g = (double)grad[i], s = (double)hess[i];
        uint32_t b0 = col0[i], b1 = col1[i], b2 = col2[i], b3 = col3[i];
        h0[b0].sum_g += g;
        h0[b0].sum_h += s;
        h0[b0].count++;
        h1[b1].sum_g += g;
        h1[b1].sum_h += s;
        h1[b1].count++;
        h2[b2].sum_g += g;
        h2[b2].sum_h += s;
        h2[b2].count++;
        h3[b3].sum_g += g;
        h3[b3].sum_h += s;
        h3[b3].count++;
    }
}

static void hist_build_1feat_contig(const uint8_t *col, const float *grad,
                                    const float *hess, uint32_t n_start,
                                    uint32_t n_end, gbdt_dhist_bin *h)
{
    uint32_t i = n_start;
    for (; i + 4u <= n_end; i += 4u) {
        uint32_t w = 0u;
        memcpy(&w, col + i, 4u);
        uint32_t b0 = w & 0xFFu;
        uint32_t b1 = (w >> 8) & 0xFFu;
        uint32_t b2 = (w >> 16) & 0xFFu;
        uint32_t b3 = (w >> 24) & 0xFFu;
        h[b0].sum_g += (double)grad[i + 0u];
        h[b0].sum_h += (double)hess[i + 0u];
        h[b0].count++;
        h[b1].sum_g += (double)grad[i + 1u];
        h[b1].sum_h += (double)hess[i + 1u];
        h[b1].count++;
        h[b2].sum_g += (double)grad[i + 2u];
        h[b2].sum_h += (double)hess[i + 2u];
        h[b2].count++;
        h[b3].sum_g += (double)grad[i + 3u];
        h[b3].sum_h += (double)hess[i + 3u];
        h[b3].count++;
    }
    for (; i < n_end; i++) {
        uint32_t b = col[i];
        h[b].sum_g += (double)grad[i];
        h[b].sum_h += (double)hess[i];
        h[b].count++;
    }
}

static int hist_build_4feat_idx(const uint8_t *col0, const uint8_t *col1,
                                const uint8_t *col2, const uint8_t *col3,
                                const float *grad, const float *hess,
                                const uint32_t *sample_idx, uint32_t n_samples,
                                uint32_t k_start, uint32_t k_end,
                                gbdt_dhist_bin *h0, gbdt_dhist_bin *h1,
                                gbdt_dhist_bin *h2, gbdt_dhist_bin *h3)
{
    for (uint32_t k = k_start; k < k_end; k++) {
        uint32_t row = sample_idx[k];
        if (row >= n_samples) {
            return 1;
        }
        double g = (double)grad[row];
        double s = (double)hess[row];
        uint32_t b0 = col0[row], b1 = col1[row], b2 = col2[row], b3 = col3[row];
        h0[b0].sum_g += g;
        h0[b0].sum_h += s;
        h0[b0].count++;
        h1[b1].sum_g += g;
        h1[b1].sum_h += s;
        h1[b1].count++;
        h2[b2].sum_g += g;
        h2[b2].sum_h += s;
        h2[b2].count++;
        h3[b3].sum_g += g;
        h3[b3].sum_h += s;
        h3[b3].count++;
    }
    return 0;
}

static int hist_build_1feat_idx(const uint8_t *col, const float *grad,
                                const float *hess, const uint32_t *sample_idx,
                                uint32_t n_samples, uint32_t k_start,
                                uint32_t k_end, gbdt_dhist_bin *h)
{
    for (uint32_t k = k_start; k < k_end; k++) {
        uint32_t row = sample_idx[k];
        if (row >= n_samples) {
            return 1;
        }
        uint32_t b = col[row];
        h[b].sum_g += (double)grad[row];
        h[b].sum_h += (double)hess[row];
        h[b].count++;
    }
    return 0;
}

static void store_dhist_to_f32(const gbdt_dhist_bin *src, bm_gbdt_hist_bin *dst)
{
    for (uint32_t b = 0u; b < BM_GBDT_MAX_BINS; b++) {
        dst[b].sum_g = (float)src[b].sum_g;
        dst[b].sum_h = (float)src[b].sum_h;
        dst[b].count = src[b].count;
        dst[b].reserved = 0u;
    }
}

typedef struct hist_feat_job {
    const uint8_t *x_bin_col;
    const float *grad;
    const float *hess;
    const uint32_t *sample_idx;
    bm_gbdt_hist_bin *hist_out_f32;
    gbdt_dhist_bin *hist_out_f64;
    const uint8_t *feature_mask;
    uint32_t n_samples;
    uint32_t n_active;
    uint32_t f_start;
    uint32_t f_end;
    uint32_t parts;
    _Atomic int bad_idx;
} hist_feat_job;

static void hist_feat_worker(void *ctx, uint32_t tid)
{
    hist_feat_job *j = (hist_feat_job *)ctx;
    const uint32_t total_f = j->f_end - j->f_start;
    const uint32_t f0 =
        j->f_start + (uint32_t)(((uint64_t)total_f * tid) / j->parts);
    const uint32_t f1 =
        j->f_start + (uint32_t)(((uint64_t)total_f * (tid + 1u)) / j->parts);
    if (f0 >= f1) {
        return;
    }
    const uint32_t N = j->n_samples;
    const uint32_t M = j->n_active;
    gbdt_dhist_bin local[4][BM_GBDT_MAX_BINS];

    uint32_t f = f0;
    while (f < f1) {
        if (j->feature_mask != NULL) {
            // Collect up to 4 active features for simultaneous 4-way L1 build.
            uint32_t batch[4];
            uint32_t bc = 0u;
            while (f < f1 && bc < 4u) {
                if (j->feature_mask[f] != 0u) {
                    batch[bc++] = f;
                } else {
                    if (j->hist_out_f32 != NULL) {
                        memset(j->hist_out_f32 + (size_t)f * BM_GBDT_MAX_BINS,
                               0, BM_GBDT_MAX_BINS * sizeof(bm_gbdt_hist_bin));
                    }
                    if (j->hist_out_f64 != NULL) {
                        memset(j->hist_out_f64 + (size_t)f * BM_GBDT_MAX_BINS,
                               0, BM_GBDT_MAX_BINS * sizeof(gbdt_dhist_bin));
                    }
                }
                f++;
            }
            if (bc == 0u) {
                break;
            }
            memset(local, 0, (size_t)bc * sizeof(local[0]));
            if (bc == 4u) {
                const uint8_t *c0 = j->x_bin_col + (size_t)batch[0] * N;
                const uint8_t *c1 = j->x_bin_col + (size_t)batch[1] * N;
                const uint8_t *c2 = j->x_bin_col + (size_t)batch[2] * N;
                const uint8_t *c3 = j->x_bin_col + (size_t)batch[3] * N;
                if (j->sample_idx == NULL) {
                    hist_build_4feat_contig(c0, c1, c2, c3, j->grad, j->hess,
                                            0u, M, local[0], local[1], local[2],
                                            local[3]);
                } else if (hist_build_4feat_idx(c0, c1, c2, c3, j->grad,
                                                j->hess, j->sample_idx, N, 0u,
                                                M, local[0], local[1], local[2],
                                                local[3])) {
                    atomic_store_explicit(&j->bad_idx, 1, memory_order_relaxed);
                    return;
                }
            } else {
                for (uint32_t q = 0u; q < bc; q++) {
                    const uint8_t *c = j->x_bin_col + (size_t)batch[q] * N;
                    if (j->sample_idx == NULL) {
                        hist_build_1feat_contig(c, j->grad, j->hess, 0u, M,
                                                local[q]);
                    } else if (hist_build_1feat_idx(c, j->grad, j->hess,
                                                    j->sample_idx, N, 0u, M,
                                                    local[q])) {
                        atomic_store_explicit(&j->bad_idx, 1,
                                              memory_order_relaxed);
                        return;
                    }
                }
            }
            for (uint32_t q = 0u; q < bc; q++) {
                uint32_t bf = batch[q];
                if (j->hist_out_f32 != NULL) {
                    store_dhist_to_f32(
                        local[q],
                        j->hist_out_f32 + (size_t)bf * BM_GBDT_MAX_BINS);
                }
                if (j->hist_out_f64 != NULL) {
                    memcpy(j->hist_out_f64 + (size_t)bf * BM_GBDT_MAX_BINS,
                           local[q], sizeof(local[q]));
                }
            }
            continue;
        }

        if (f + 4u <= f1) {
            memset(local, 0, sizeof local);
            const uint8_t *c0 = j->x_bin_col + (size_t)(f + 0u) * N;
            const uint8_t *c1 = j->x_bin_col + (size_t)(f + 1u) * N;
            const uint8_t *c2 = j->x_bin_col + (size_t)(f + 2u) * N;
            const uint8_t *c3 = j->x_bin_col + (size_t)(f + 3u) * N;
            if (j->sample_idx == NULL) {
                hist_build_4feat_contig(c0, c1, c2, c3, j->grad, j->hess, 0u, M,
                                        local[0], local[1], local[2], local[3]);
            } else if (hist_build_4feat_idx(c0, c1, c2, c3, j->grad, j->hess,
                                            j->sample_idx, N, 0u, M, local[0],
                                            local[1], local[2], local[3])) {
                atomic_store_explicit(&j->bad_idx, 1, memory_order_relaxed);
                return;
            }
            for (uint32_t q = 0u; q < 4u; q++) {
                if (j->hist_out_f32 != NULL) {
                    store_dhist_to_f32(
                        local[q],
                        j->hist_out_f32 + (size_t)(f + q) * BM_GBDT_MAX_BINS);
                }
                if (j->hist_out_f64 != NULL) {
                    memcpy(j->hist_out_f64 + (size_t)(f + q) * BM_GBDT_MAX_BINS,
                           local[q], sizeof(local[q]));
                }
            }
            f += 4u;
        } else {
            memset(local[0], 0, sizeof(local[0]));
            const uint8_t *c = j->x_bin_col + (size_t)f * N;
            if (j->sample_idx == NULL) {
                hist_build_1feat_contig(c, j->grad, j->hess, 0u, M, local[0]);
            } else if (hist_build_1feat_idx(c, j->grad, j->hess, j->sample_idx,
                                            N, 0u, M, local[0])) {
                atomic_store_explicit(&j->bad_idx, 1, memory_order_relaxed);
                return;
            }
            if (j->hist_out_f32 != NULL) {
                store_dhist_to_f32(
                    local[0], j->hist_out_f32 + (size_t)f * BM_GBDT_MAX_BINS);
            }
            if (j->hist_out_f64 != NULL) {
                memcpy(j->hist_out_f64 + (size_t)f * BM_GBDT_MAX_BINS, local[0],
                       sizeof(local[0]));
            }
            f++;
        }
    }
}

typedef struct hist_row_job {
    const uint8_t *x_bin_col;
    const float *grad;
    const float *hess;
    const uint32_t *sample_idx;
    const uint8_t *feature_mask;
    gbdt_dhist_bin *partials; // [parts * n_f * 256]
    uint32_t n_samples;
    uint32_t n_active;
    uint32_t f_start;
    uint32_t f_end;
    uint32_t parts;
    _Atomic int bad_idx;
} hist_row_job;

static void hist_row_worker(void *ctx, uint32_t tid)
{
    hist_row_job *j = (hist_row_job *)ctx;
    const uint32_t M = j->n_active;
    const uint32_t N = j->n_samples;
    const uint32_t k0 = (uint32_t)(((uint64_t)M * tid) / j->parts);
    const uint32_t k1 = (uint32_t)(((uint64_t)M * (tid + 1u)) / j->parts);
    const uint32_t nf = j->f_end - j->f_start;
    gbdt_dhist_bin *out = j->partials + (size_t)tid * nf * BM_GBDT_MAX_BINS;
    memset(out, 0, (size_t)nf * BM_GBDT_MAX_BINS * sizeof(gbdt_dhist_bin));
    if (k0 >= k1) {
        return;
    }
    for (uint32_t lf = 0u; lf < nf; lf++) {
        uint32_t f = j->f_start + lf;
        if (j->feature_mask != NULL && j->feature_mask[f] == 0u) {
            continue;
        }
        const uint8_t *c = j->x_bin_col + (size_t)f * N;
        gbdt_dhist_bin *dst = out + (size_t)lf * BM_GBDT_MAX_BINS;
        if (j->sample_idx == NULL) {
            hist_build_1feat_contig(c, j->grad, j->hess, k0, k1, dst);
        } else if (hist_build_1feat_idx(c, j->grad, j->hess, j->sample_idx, N,
                                        k0, k1, dst)) {
            atomic_store_explicit(&j->bad_idx, 1, memory_order_relaxed);
            return;
        }
    }
}

static bm_status cpu_gbdt_hist_internal(
    uint32_t n_samples, uint32_t n_active, const uint8_t *x_bin_col,
    const float *grad, const float *hess, const uint32_t *sample_idx,
    const uint8_t *feature_mask, uint32_t f_start, uint32_t f_end,
    bm_gbdt_hist_bin *hist_out_f32, gbdt_dhist_bin *hist_out_f64,
    uint32_t threads)
{
    if (f_start >= f_end) {
        return BM_OK;
    }
    const uint32_t nf = f_end - f_start;
    if (n_active == 0u) {
        if (hist_out_f32 != NULL) {
            memset(hist_out_f32 + (size_t)f_start * BM_GBDT_MAX_BINS, 0,
                   (size_t)nf * BM_GBDT_MAX_BINS * sizeof(bm_gbdt_hist_bin));
        }
        if (hist_out_f64 != NULL) {
            memset(hist_out_f64 + (size_t)f_start * BM_GBDT_MAX_BINS, 0,
                   (size_t)nf * BM_GBDT_MAX_BINS * sizeof(gbdt_dhist_bin));
        }
        return BM_OK;
    }
    uint32_t avail_t = threads == 0u ? gbdt_pcores() : threads;
    if (avail_t > BM_SME_MAX_THREADS) {
        avail_t = BM_SME_MAX_THREADS;
    }
    // When few features remain but n_active is large, split rows across cores.
    if (nf < avail_t && avail_t > 1u && n_active >= 16384u) {
        uint32_t parts = resolve_threads(avail_t, n_active, 4096u);
        size_t p_bytes =
            (size_t)parts * nf * BM_GBDT_MAX_BINS * sizeof(gbdt_dhist_bin);
        int slot = -1;
        gbdt_dhist_bin *partials =
            (gbdt_dhist_bin *)gbdt_scratch_borrow(p_bytes, &slot);
        if (partials == NULL) {
            return BM_ERR_MEMORY;
        }
        hist_row_job rj;
        rj.x_bin_col = x_bin_col;
        rj.grad = grad;
        rj.hess = hess;
        rj.sample_idx = sample_idx;
        rj.feature_mask = feature_mask;
        rj.partials = partials;
        rj.n_samples = n_samples;
        rj.n_active = n_active;
        rj.f_start = f_start;
        rj.f_end = f_end;
        rj.parts = parts;
        atomic_init(&rj.bad_idx, 0);
        bm_sme_pool_run(hist_row_worker, &rj, parts);
        if (atomic_load(&rj.bad_idx)) {
            gbdt_scratch_release(slot, partials);
            return BM_ERR_RANGE;
        }
        for (uint32_t lf = 0u; lf < nf; lf++) {
            uint32_t f = f_start + lf;
            for (uint32_t b = 0u; b < BM_GBDT_MAX_BINS; b++) {
                double sg = 0.0, sh = 0.0;
                uint32_t sc = 0u;
                for (uint32_t p = 0u; p < parts; p++) {
                    const gbdt_dhist_bin *pb =
                        &partials[((size_t)p * nf + lf) * BM_GBDT_MAX_BINS + b];
                    sg += pb->sum_g;
                    sh += pb->sum_h;
                    sc += pb->count;
                }
                if (hist_out_f32 != NULL) {
                    bm_gbdt_hist_bin *dst =
                        &hist_out_f32[(size_t)f * BM_GBDT_MAX_BINS + b];
                    dst->sum_g = (float)sg;
                    dst->sum_h = (float)sh;
                    dst->count = sc;
                    dst->reserved = 0u;
                }
                if (hist_out_f64 != NULL) {
                    gbdt_dhist_bin *dst =
                        &hist_out_f64[(size_t)f * BM_GBDT_MAX_BINS + b];
                    dst->sum_g = sg;
                    dst->sum_h = sh;
                    dst->count = sc;
                    dst->pad = 0u;
                }
            }
        }
        gbdt_scratch_release(slot, partials);
        return BM_OK;
    }

    uint32_t parts = resolve_threads(avail_t, nf, 1u);
    if ((uint64_t)nf * n_active < 8192ull) {
        parts = 1u;
    }
    hist_feat_job fj;
    fj.x_bin_col = x_bin_col;
    fj.grad = grad;
    fj.hess = hess;
    fj.sample_idx = sample_idx;
    fj.hist_out_f32 = hist_out_f32;
    fj.hist_out_f64 = hist_out_f64;
    fj.feature_mask = feature_mask;
    fj.n_samples = n_samples;
    fj.n_active = n_active;
    fj.f_start = f_start;
    fj.f_end = f_end;
    fj.parts = parts;
    atomic_init(&fj.bad_idx, 0);
    if (parts <= 1u) {
        hist_feat_worker(&fj, 0u);
    } else {
        bm_sme_pool_run(hist_feat_worker, &fj, parts);
    }
    return atomic_load(&fj.bad_idx) ? BM_ERR_RANGE : BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gbdt_hist_feats_range(const bm_gbdt_hist_desc *desc,
                             const uint8_t *x_bin_col, const float *grad,
                             const float *hess, const uint32_t *sample_idx,
                             bm_gbdt_hist_bin *hist_out, uint32_t f_start,
                             uint32_t f_end, uint32_t threads)
{
    return cpu_gbdt_hist_internal(desc->n_samples, desc->n_active, x_bin_col,
                                  grad, hess, sample_idx, NULL, f_start, f_end,
                                  hist_out, NULL, threads);
}

bm_status bm_cpu_gbdt_hist_f32(const bm_gbdt_hist_desc *desc,
                               const uint8_t *x_bin_col, const float *grad,
                               const float *hess, const uint32_t *sample_idx,
                               bm_gbdt_hist_bin *hist_out,
                               const bm_gbdt_params *params)
{
    bm_status st = bm_gbdt_hist_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (x_bin_col == NULL || grad == NULL || hess == NULL || hist_out == NULL) {
        return BM_ERR_ARG;
    }
    if (sample_idx == NULL && desc->n_active != desc->n_samples) {
        return BM_ERR_ARG;
    }
    size_t x_bytes = (size_t)desc->n_samples * desc->n_features;
    size_t gh_bytes = (size_t)desc->n_samples * sizeof(float);
    size_t idx_bytes = (size_t)desc->n_active * sizeof(uint32_t);
    size_t h_bytes = bm_gbdt_hist_bytes(1u, desc->n_features);
    if (ranges_overlap(hist_out, h_bytes, x_bin_col, x_bytes) ||
        ranges_overlap(hist_out, h_bytes, grad, gh_bytes) ||
        ranges_overlap(hist_out, h_bytes, hess, gh_bytes) ||
        (sample_idx != NULL &&
         ranges_overlap(hist_out, h_bytes, sample_idx, idx_bytes))) {
        return BM_ERR_ARG;
    }
    uint32_t req = params != NULL ? params->threads : 0u;
    return cpu_gbdt_hist_internal(desc->n_samples, desc->n_active, x_bin_col,
                                  grad, hess, sample_idx, NULL, 0u,
                                  desc->n_features, hist_out, NULL, req);
}

typedef struct hist_sub_job {
    const bm_gbdt_hist_bin *parent;
    const bm_gbdt_hist_bin *small;
    bm_gbdt_hist_bin *out;
    uint32_t n_bins_tot;
    uint32_t parts;
} hist_sub_job;

static void hist_sub_worker(void *ctx, uint32_t tid)
{
    hist_sub_job *j = (hist_sub_job *)ctx;
    uint32_t i0 = (uint32_t)(((uint64_t)j->n_bins_tot * tid) / j->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)j->n_bins_tot * (tid + 1u)) / j->parts);
    for (uint32_t i = i0; i < i1; i++) {
        bm_gbdt_hist_bin p = j->parent[i];
        bm_gbdt_hist_bin s = j->small[i];
        j->out[i].sum_g = p.sum_g - s.sum_g;
        j->out[i].sum_h = p.sum_h - s.sum_h;
        j->out[i].count = p.count >= s.count ? (p.count - s.count) : 0u;
        j->out[i].reserved = 0u;
    }
}

bm_status bm_cpu_gbdt_hist_sub_f32(uint32_t n_features,
                                   const bm_gbdt_hist_bin *hist_parent,
                                   const bm_gbdt_hist_bin *hist_small,
                                   bm_gbdt_hist_bin *hist_out,
                                   const bm_gbdt_params *params)
{
    bm_status st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (n_features == 0u || hist_parent == NULL || hist_small == NULL ||
        hist_out == NULL) {
        return BM_ERR_ARG;
    }
    size_t bytes = bm_gbdt_hist_bytes(1u, n_features);
    if (bytes == 0u || bytes > GBDT_MAX_BYTES) {
        return BM_ERR_RANGE;
    }
    if (ranges_partial_overlap(hist_out, bytes, hist_parent, bytes) ||
        ranges_partial_overlap(hist_out, bytes, hist_small, bytes)) {
        return BM_ERR_ARG;
    }
    uint32_t tot = n_features * BM_GBDT_MAX_BINS;
    uint32_t req = params != NULL ? params->threads : 0u;
    uint32_t parts = resolve_threads(req, tot, 2048u);
    hist_sub_job job = {hist_parent, hist_small, hist_out, tot, parts};
    if (parts <= 1u) {
        hist_sub_worker(&job, 0u);
    } else {
        bm_sme_pool_run(hist_sub_worker, &job, parts);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 3. Exact Regularized Best-Split Finder & Order-Preserving Sample Partition
// ---------------------------------------------------------------------------

static inline double soft_thresh_f64(double g, double alpha)
{
    if (g > alpha) {
        return g - alpha;
    }
    if (g < -alpha) {
        return g + alpha;
    }
    return 0.0;
}

static inline double leaf_score_f64(double g, double h, double lambda,
                                    double alpha)
{
    double denom = h + lambda;
    if (denom <= 0.0) {
        return 0.0;
    }
    double st = soft_thresh_f64(g, alpha);
    return 0.5 * (st * st) / denom;
}

static inline double leaf_weight_f64(double g, double h, double lambda,
                                     double alpha)
{
    double denom = h + lambda;
    if (denom <= 0.0) {
        return 0.0;
    }
    return -soft_thresh_f64(g, alpha) / denom;
}

static void find_split_one_node_dhist(
    const gbdt_dhist_bin *node_hist, const bm_gbdt_hist_bin *node_hist_f32,
    uint32_t n_features, const uint8_t *feature_mask, double lambda,
    double alpha, double min_cw, double gamma, uint32_t min_cs,
    bm_gbdt_split_result *out)
{
    int32_t best_f = -1;
    uint32_t best_b = 0u;
    uint32_t best_dl = 1u;
    double best_gain = 0.0;
    double best_lw = 0.0;
    double best_rw = 0.0;
    double parent_w = 0.0;
    int parent_set = 0;

    for (uint32_t f = 0u; f < n_features; f++) {
        if (feature_mask != NULL && feature_mask[f] == 0u) {
            continue;
        }
        double g_fin = 0.0, h_fin = 0.0;
        uint32_t c_fin = 0u;
        double g_miss = 0.0, h_miss = 0.0;
        uint32_t c_miss = 0u;

        if (node_hist != NULL) {
            const gbdt_dhist_bin *hb = node_hist + (size_t)f * BM_GBDT_MAX_BINS;
            for (uint32_t b = 0u; b < BM_GBDT_MAX_FINITE_BINS; b++) {
                g_fin += hb[b].sum_g;
                h_fin += hb[b].sum_h;
                c_fin += hb[b].count;
            }
            g_miss = hb[BM_GBDT_MISSING_BIN].sum_g;
            h_miss = hb[BM_GBDT_MISSING_BIN].sum_h;
            c_miss = hb[BM_GBDT_MISSING_BIN].count;
        } else {
            const bm_gbdt_hist_bin *hb =
                node_hist_f32 + (size_t)f * BM_GBDT_MAX_BINS;
            for (uint32_t b = 0u; b < BM_GBDT_MAX_FINITE_BINS; b++) {
                g_fin += (double)hb[b].sum_g;
                h_fin += (double)hb[b].sum_h;
                c_fin += hb[b].count;
            }
            g_miss = (double)hb[BM_GBDT_MISSING_BIN].sum_g;
            h_miss = (double)hb[BM_GBDT_MISSING_BIN].sum_h;
            c_miss = hb[BM_GBDT_MISSING_BIN].count;
        }

        double g_tot = g_fin + g_miss;
        double h_tot = h_fin + h_miss;
        if (!parent_set) {
            parent_w = leaf_weight_f64(g_tot, h_tot, lambda, alpha);
            parent_set = 1;
        }
        double p_score = leaf_score_f64(g_tot, h_tot, lambda, alpha);

        double g0 = 0.0, h0 = 0.0;
        uint32_t c0 = 0u;
        for (uint32_t b = 0u; b < BM_GBDT_MAX_FINITE_BINS; b++) {
            if (node_hist != NULL) {
                const gbdt_dhist_bin *bin =
                    &node_hist[(size_t)f * BM_GBDT_MAX_BINS + b];
                g0 += bin->sum_g;
                h0 += bin->sum_h;
                c0 += bin->count;
            } else {
                const bm_gbdt_hist_bin *bin =
                    &node_hist_f32[(size_t)f * BM_GBDT_MAX_BINS + b];
                g0 += (double)bin->sum_g;
                h0 += (double)bin->sum_h;
                c0 += bin->count;
            }
            double g1 = g_fin - g0;
            double h1 = h_fin - h0;
            uint32_t c1 = c_fin - c0;

            // Direction 1: default_left = 1 (missing -> left); valid for b < 254.
            if (b + 1u < BM_GBDT_MAX_FINITE_BINS) {
                uint32_t cl = c0 + c_miss;
                uint32_t cr = c1;
                double hl = h0 + h_miss;
                double hr = h1;
                if (cl >= min_cs && cr >= min_cs && hl >= min_cw &&
                    hr >= min_cw) {
                    double gl = g0 + g_miss;
                    double gr = g1;
                    double gain = leaf_score_f64(gl, hl, lambda, alpha) +
                                  leaf_score_f64(gr, hr, lambda, alpha) -
                                  p_score - gamma;
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_f = (int32_t)f;
                        best_b = b;
                        best_dl = 1u;
                        best_lw = leaf_weight_f64(gl, hl, lambda, alpha);
                        best_rw = leaf_weight_f64(gr, hr, lambda, alpha);
                    }
                }
            }
            // Direction 2: default_left = 0 (missing -> right); includes b == 254
            // (splitting all finite values left vs missing right).
            if (c_miss > 0u) {
                uint32_t cl = c0;
                uint32_t cr = c1 + c_miss;
                double hl = h0;
                double hr = h1 + h_miss;
                if (cl >= min_cs && cr >= min_cs && hl >= min_cw &&
                    hr >= min_cw) {
                    double gl = g0;
                    double gr = g1 + g_miss;
                    double gain = leaf_score_f64(gl, hl, lambda, alpha) +
                                  leaf_score_f64(gr, hr, lambda, alpha) -
                                  p_score - gamma;
                    if (gain > best_gain) {
                        best_gain = gain;
                        best_f = (int32_t)f;
                        best_b = b;
                        best_dl = 0u;
                        best_lw = leaf_weight_f64(gl, hl, lambda, alpha);
                        best_rw = leaf_weight_f64(gr, hr, lambda, alpha);
                    }
                }
            }
        }
    }

    if (best_f >= 0) {
        out->feature = best_f;
        out->bin = best_b;
        out->default_left = best_dl;
        out->valid = 1u;
        out->gain = (float)best_gain;
        out->left_weight = (float)best_lw;
        out->right_weight = (float)best_rw;
        out->parent_weight = (float)parent_w;
    } else {
        out->feature = -1;
        out->bin = 0u;
        out->default_left = 1u;
        out->valid = 0u;
        out->gain = 0.0f;
        out->left_weight = 0.0f;
        out->right_weight = 0.0f;
        out->parent_weight = (float)parent_w;
    }
}

typedef struct split_job {
    const bm_gbdt_split_desc *desc;
    const bm_gbdt_hist_bin *hist;
    const uint8_t *feature_mask;
    bm_gbdt_split_result *splits_out;
    uint32_t parts;
} split_job;

static void split_worker(void *ctx, uint32_t tid)
{
    split_job *j = (split_job *)ctx;
    const uint32_t nn = j->desc->n_nodes;
    const uint32_t nf = j->desc->n_features;
    const uint32_t n0 = (uint32_t)(((uint64_t)nn * tid) / j->parts);
    const uint32_t n1 = (uint32_t)(((uint64_t)nn * (tid + 1u)) / j->parts);
    for (uint32_t u = n0; u < n1; u++) {
        find_split_one_node_dhist(
            NULL, j->hist + (size_t)u * nf * BM_GBDT_MAX_BINS, nf,
            j->feature_mask, (double)j->desc->reg_lambda,
            (double)j->desc->reg_alpha, (double)j->desc->min_child_weight,
            (double)j->desc->min_split_gain, j->desc->min_child_samples,
            &j->splits_out[u]);
    }
}

bm_status bm_cpu_gbdt_find_splits_f32(const bm_gbdt_split_desc *desc,
                                      const bm_gbdt_hist_bin *hist,
                                      const uint8_t *feature_mask,
                                      bm_gbdt_split_result *splits_out,
                                      const bm_gbdt_params *params)
{
    bm_status st = bm_gbdt_split_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (hist == NULL || splits_out == NULL) {
        return BM_ERR_ARG;
    }
    size_t h_bytes = bm_gbdt_hist_bytes(desc->n_nodes, desc->n_features);
    size_t o_bytes = (size_t)desc->n_nodes * sizeof(bm_gbdt_split_result);
    if (ranges_overlap(splits_out, o_bytes, hist, h_bytes) ||
        (feature_mask != NULL &&
         ranges_overlap(splits_out, o_bytes, feature_mask, desc->n_features))) {
        return BM_ERR_ARG;
    }
    uint32_t req = params != NULL ? params->threads : 0u;
    uint32_t parts = resolve_threads(req, desc->n_nodes, 1u);
    if ((uint64_t)desc->n_nodes * desc->n_features < 64ull) {
        parts = 1u;
    }
    split_job job = {desc, hist, feature_mask, splits_out, parts};
    if (parts <= 1u) {
        split_worker(&job, 0u);
    } else {
        bm_sme_pool_run(split_worker, &job, parts);
    }
    return BM_OK;
}

typedef struct part_job {
    const uint8_t *col;
    const uint32_t *in_idx;
    uint32_t *out_idx;
    uint32_t n_samples;
    uint32_t n_active;
    uint8_t split_bin;
    uint8_t def_left;
    uint32_t parts;
    uint32_t local_left[BM_GBDT_MAX_THREADS];
    uint32_t left_off[BM_GBDT_MAX_THREADS];
    uint32_t right_off[BM_GBDT_MAX_THREADS];
    _Atomic int bad_idx;
} part_job;

static inline uint32_t bin_goes_left(uint8_t b, uint8_t sbin, uint8_t def_left)
{
    return (b == BM_GBDT_MISSING_BIN) ? (uint32_t)def_left
                                      : (uint32_t)(b <= sbin);
}

static void part_count_worker(void *ctx, uint32_t tid)
{
    part_job *j = (part_job *)ctx;
    const uint32_t k0 = (uint32_t)(((uint64_t)j->n_active * tid) / j->parts);
    const uint32_t k1 =
        (uint32_t)(((uint64_t)j->n_active * (tid + 1u)) / j->parts);
    const uint8_t *col = j->col;
    const uint8_t sb = j->split_bin;
    const uint8_t dl = j->def_left;
    uint32_t cnt = 0u;

    if (j->in_idx == NULL) {
        uint8x16_t vsb = vdupq_n_u8(sb);
        uint8x16_t vmiss = vdupq_n_u8(BM_GBDT_MISSING_BIN);
        uint8x16_t vdl = vdupq_n_u8(dl != 0u ? 0xFFu : 0x00u);
        uint8x16_t vone = vdupq_n_u8(1u);
        uint32_t k = k0;
        for (; k + 16u <= k1; k += 16u) {
            uint8x16_t vb = vld1q_u8(col + k);
            uint8x16_t le = vcleq_u8(vb, vsb);
            uint8x16_t is_m = vceqq_u8(vb, vmiss);
            uint8x16_t m = vbslq_u8(is_m, vdl, le);
            uint8x16_t bits = vandq_u8(m, vone);
            cnt += (uint32_t)vaddvq_u8(bits);
        }
        for (; k < k1; k++) {
            cnt += bin_goes_left(col[k], sb, dl);
        }
    } else {
        const uint32_t N = j->n_samples;
        const uint32_t *idx = j->in_idx;
        for (uint32_t k = k0; k < k1; k++) {
            uint32_t row = idx[k];
            if (row >= N) {
                atomic_store_explicit(&j->bad_idx, 1, memory_order_relaxed);
                return;
            }
            cnt += bin_goes_left(col[row], sb, dl);
        }
    }
    j->local_left[tid] = cnt;
}

static void part_scatter_worker(void *ctx, uint32_t tid)
{
    part_job *j = (part_job *)ctx;
    const uint32_t k0 = (uint32_t)(((uint64_t)j->n_active * tid) / j->parts);
    const uint32_t k1 =
        (uint32_t)(((uint64_t)j->n_active * (tid + 1u)) / j->parts);
    const uint8_t *col = j->col;
    const uint8_t sb = j->split_bin;
    const uint8_t dl = j->def_left;
    uint32_t lp = j->left_off[tid];
    uint32_t rp = j->right_off[tid];
    uint32_t *out = j->out_idx;

    if (j->in_idx == NULL) {
        for (uint32_t k = k0; k < k1; k++) {
            if (bin_goes_left(col[k], sb, dl)) {
                out[lp++] = k;
            } else {
                out[rp++] = k;
            }
        }
    } else {
        const uint32_t *idx = j->in_idx;
        for (uint32_t k = k0; k < k1; k++) {
            uint32_t row = idx[k];
            if (bin_goes_left(col[row], sb, dl)) {
                out[lp++] = row;
            } else {
                out[rp++] = row;
            }
        }
    }
}

static bm_status cpu_partition_core(const uint8_t *col, uint32_t n_samples,
                                    uint32_t n_active, uint8_t split_bin,
                                    uint8_t def_left, const uint32_t *in_idx,
                                    uint32_t *out_idx, uint32_t *n_left_out,
                                    uint32_t threads)
{
    if (n_active == 0u) {
        *n_left_out = 0u;
        return BM_OK;
    }
    uint32_t parts = resolve_threads(threads, n_active, 8192u);
    if (parts <= 1u) {
        uint32_t cnt = 0u;
        if (in_idx == NULL) {
            for (uint32_t k = 0u; k < n_active; k++) {
                cnt += bin_goes_left(col[k], split_bin, def_left);
            }
            uint32_t lp = 0u, rp = cnt;
            for (uint32_t k = 0u; k < n_active; k++) {
                if (bin_goes_left(col[k], split_bin, def_left)) {
                    out_idx[lp++] = k;
                } else {
                    out_idx[rp++] = k;
                }
            }
        } else {
            for (uint32_t k = 0u; k < n_active; k++) {
                uint32_t row = in_idx[k];
                if (row >= n_samples) {
                    return BM_ERR_RANGE;
                }
                cnt += bin_goes_left(col[row], split_bin, def_left);
            }
            uint32_t lp = 0u, rp = cnt;
            for (uint32_t k = 0u; k < n_active; k++) {
                uint32_t row = in_idx[k];
                if (bin_goes_left(col[row], split_bin, def_left)) {
                    out_idx[lp++] = row;
                } else {
                    out_idx[rp++] = row;
                }
            }
        }
        *n_left_out = cnt;
        return BM_OK;
    }

    part_job job;
    memset(&job, 0, sizeof job);
    job.col = col;
    job.in_idx = in_idx;
    job.out_idx = out_idx;
    job.n_samples = n_samples;
    job.n_active = n_active;
    job.split_bin = split_bin;
    job.def_left = def_left;
    job.parts = parts;
    atomic_init(&job.bad_idx, 0);

    bm_sme_pool_run(part_count_worker, &job, parts);
    if (atomic_load(&job.bad_idx)) {
        return BM_ERR_RANGE;
    }
    uint32_t tot_left = 0u;
    for (uint32_t t = 0u; t < parts; t++) {
        job.left_off[t] = tot_left;
        tot_left += job.local_left[t];
    }
    uint32_t r_cur = tot_left;
    for (uint32_t t = 0u; t < parts; t++) {
        uint32_t k0 = (uint32_t)(((uint64_t)n_active * t) / parts);
        uint32_t k1 = (uint32_t)(((uint64_t)n_active * (t + 1u)) / parts);
        job.right_off[t] = r_cur;
        r_cur += (k1 - k0) - job.local_left[t];
    }
    bm_sme_pool_run(part_scatter_worker, &job, parts);
    *n_left_out = tot_left;
    return BM_OK;
}

bm_status bm_cpu_gbdt_partition(const bm_gbdt_part_desc *desc,
                                const uint8_t *x_bin_col,
                                const uint32_t *in_idx, uint32_t *out_idx,
                                uint32_t *n_left_out,
                                const bm_gbdt_params *params)
{
    bm_status st = bm_gbdt_part_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (x_bin_col == NULL || out_idx == NULL || n_left_out == NULL) {
        return BM_ERR_ARG;
    }
    if (in_idx == NULL && desc->n_active != desc->n_samples) {
        return BM_ERR_ARG;
    }
    size_t x_bytes = (size_t)desc->n_samples * desc->n_features;
    size_t idx_bytes = (size_t)desc->n_active * sizeof(uint32_t);
    if (ranges_overlap(out_idx, idx_bytes, x_bin_col, x_bytes) ||
        (in_idx != NULL &&
         ranges_partial_overlap(out_idx, idx_bytes, in_idx, idx_bytes))) {
        return BM_ERR_ARG;
    }
    uint32_t req = params != NULL ? params->threads : 0u;
    const uint8_t *col = x_bin_col + (size_t)desc->feature * desc->n_samples;
    if (in_idx != NULL && in_idx == out_idx) {
        int slot = -1;
        uint32_t *tmp = (uint32_t *)gbdt_scratch_borrow(idx_bytes, &slot);
        if (tmp == NULL) {
            return BM_ERR_MEMORY;
        }
        st = cpu_partition_core(col, desc->n_samples, desc->n_active,
                                (uint8_t)desc->split_bin,
                                (uint8_t)desc->default_left, in_idx, tmp,
                                n_left_out, req);
        if (st == BM_OK && idx_bytes > 0u) {
            memcpy(out_idx, tmp, idx_bytes);
        }
        gbdt_scratch_release(slot, tmp);
        return st;
    }
    return cpu_partition_core(col, desc->n_samples, desc->n_active,
                              (uint8_t)desc->split_bin,
                              (uint8_t)desc->default_left, in_idx, out_idx,
                              n_left_out, req);
}

// ---------------------------------------------------------------------------
// 4. End-to-End Multi-Tree Histogram GBDT Trainer (Exact Double Histograms)
// ---------------------------------------------------------------------------

typedef struct train_gh_job {
    const float *pred;
    const float *y;
    float *grad;
    float *hess;
    bm_gbdt_objective obj;
    uint32_t n;
    uint32_t parts;
    double partial_loss[BM_GBDT_MAX_THREADS];
} train_gh_job;

static void train_gh_worker(void *ctx, uint32_t tid)
{
    train_gh_job *j = (train_gh_job *)ctx;
    uint32_t i0 = (uint32_t)(((uint64_t)j->n * tid) / j->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)j->n * (tid + 1u)) / j->parts);
    double loss = 0.0;
    if (j->obj == BM_GBDT_OBJ_L2) {
        for (uint32_t i = i0; i < i1; i++) {
            double d = (double)j->pred[i] - (double)j->y[i];
            j->grad[i] = (float)d;
            j->hess[i] = 1.0f;
            loss += 0.5 * d * d;
        }
    } else {
        for (uint32_t i = i0; i < i1; i++) {
            double pr = (double)j->pred[i];
            double yi = (double)j->y[i];
            double p = sigmoid_f64(pr);
            j->grad[i] = (float)(p - yi);
            j->hess[i] = (float)(p * (1.0 - p));
            loss += logloss_f64(pr, yi);
        }
    }
    j->partial_loss[tid] = loss;
}

typedef struct train_tree_pred_job {
    const uint8_t *x_bin_col;
    const int32_t *split_feature;
    const uint8_t *split_bin;
    const uint8_t *default_left;
    const float *leaf_value;
    float *pred;
    uint32_t n_samples;
    uint32_t max_depth;
    uint32_t parts;
} train_tree_pred_job;

static void train_tree_pred_worker(void *ctx, uint32_t tid)
{
    train_tree_pred_job *j = (train_tree_pred_job *)ctx;
    const uint32_t N = j->n_samples;
    const uint32_t i0 = (uint32_t)(((uint64_t)N * tid) / j->parts);
    const uint32_t i1 = (uint32_t)(((uint64_t)N * (tid + 1u)) / j->parts);
    const int32_t *sf = j->split_feature;
    const uint8_t *sb = j->split_bin;
    const uint8_t *dl = j->default_left;
    const float *lv = j->leaf_value;
    const uint8_t *xb = j->x_bin_col;
    float *pred = j->pred;
    const uint32_t md = j->max_depth;

    for (uint32_t i = i0; i < i1; i++) {
        uint32_t u = 0u;
        for (uint32_t d = 0u; d < md; d++) {
            int32_t f = sf[u];
            if (f < 0) {
                break;
            }
            uint8_t b = xb[(size_t)f * N + i];
            uint32_t go_l = bin_goes_left(b, sb[u], dl[u]);
            u = 2u * u + 1u + (go_l ^ 1u);
        }
        pred[i] += lv[u];
    }
}

typedef struct dhist_sub_job {
    const gbdt_dhist_bin *parent;
    const gbdt_dhist_bin *small;
    gbdt_dhist_bin *out;
    uint32_t n_bins_tot;
    uint32_t parts;
} dhist_sub_job;

static void dhist_sub_worker(void *ctx, uint32_t tid)
{
    dhist_sub_job *j = (dhist_sub_job *)ctx;
    uint32_t i0 = (uint32_t)(((uint64_t)j->n_bins_tot * tid) / j->parts);
    uint32_t i1 = (uint32_t)(((uint64_t)j->n_bins_tot * (tid + 1u)) / j->parts);
    for (uint32_t i = i0; i < i1; i++) {
        j->out[i].sum_g = j->parent[i].sum_g - j->small[i].sum_g;
        j->out[i].sum_h = j->parent[i].sum_h - j->small[i].sum_h;
        j->out[i].count = j->parent[i].count >= j->small[i].count
                              ? (j->parent[i].count - j->small[i].count)
                              : 0u;
        j->out[i].pad = 0u;
    }
}

static void dhist_sub_run(const gbdt_dhist_bin *parent,
                          const gbdt_dhist_bin *small, gbdt_dhist_bin *out,
                          uint32_t n_features, uint32_t threads)
{
    uint32_t tot = n_features * BM_GBDT_MAX_BINS;
    uint32_t parts = resolve_threads(threads, tot, 2048u);
    dhist_sub_job job = {parent, small, out, tot, parts};
    if (parts <= 1u) {
        dhist_sub_worker(&job, 0u);
    } else {
        bm_sme_pool_run(dhist_sub_worker, &job, parts);
    }
}

static bm_status alloc_model_arrays(bm_gbdt_model *m, uint32_t n_trees,
                                    uint32_t n_features, uint32_t max_depth,
                                    bm_gbdt_objective obj, float base_score,
                                    float lr)
{
    memset(m, 0, sizeof *m);
    uint32_t npt = (1u << (max_depth + 1u)) - 1u;
    uint32_t tot = n_trees * npt;
    m->n_trees = n_trees;
    m->n_features = n_features;
    m->max_depth = max_depth;
    m->total_nodes = tot;
    m->objective = obj;
    m->base_score = base_score;
    m->learning_rate = lr;
    m->is_level_order = 1u;

    m->tree_offsets = (uint32_t *)malloc(((size_t)n_trees + 1u) * 4u);
    m->split_feature = (int32_t *)malloc((size_t)tot * 4u);
    m->split_bin = (uint8_t *)calloc(tot, 1u);
    m->default_left = (uint8_t *)malloc(tot);
    m->split_threshold = (float *)calloc(tot, 4u);
    m->left_child = (int32_t *)malloc((size_t)tot * 4u);
    m->right_child = (int32_t *)malloc((size_t)tot * 4u);
    m->leaf_value = (float *)calloc(tot, 4u);
    if (m->tree_offsets == NULL || m->split_feature == NULL ||
        m->split_bin == NULL || m->default_left == NULL ||
        m->split_threshold == NULL || m->left_child == NULL ||
        m->right_child == NULL || m->leaf_value == NULL) {
        bm_gbdt_model_free(m);
        return BM_ERR_MEMORY;
    }
    for (uint32_t t = 0u; t <= n_trees; t++) {
        m->tree_offsets[t] = t * npt;
    }
    for (uint32_t i = 0u; i < tot; i++) {
        m->split_feature[i] = -1;
        m->default_left[i] = 1u;
        m->left_child[i] = -1;
        m->right_child[i] = -1;
    }
    return BM_OK;
}

typedef struct train_node_frame {
    uint32_t heap_idx;
    uint32_t start;
    uint32_t end;
    uint32_t depth;
    uint32_t hist_slot;
    bm_gbdt_split_result split;
} train_node_frame;

bm_status bm_cpu_gbdt_train_f32(const bm_gbdt_train_desc *desc,
                                const uint8_t *x_bin_col, const float *edges,
                                const float *y, const uint8_t *feature_mask,
                                bm_gbdt_model *model_out, float *pred_out,
                                const bm_gbdt_params *params)
{
    bm_status st = bm_gbdt_train_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    if (x_bin_col == NULL || y == NULL || model_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t N = desc->n_samples;
    const uint32_t F = desc->n_features;
    if (pred_out != NULL) {
        size_t p_bytes = (size_t)N * sizeof(float);
        size_t x_bytes = (size_t)N * F;
        size_t e_bytes = (size_t)F * BM_GBDT_EDGE_STRIDE * sizeof(float);
        if (ranges_overlap(pred_out, p_bytes, x_bin_col, x_bytes) ||
            ranges_overlap(pred_out, p_bytes, y, p_bytes) ||
            (edges != NULL && ranges_overlap(pred_out, p_bytes, edges, e_bytes)) ||
            (feature_mask != NULL &&
             ranges_overlap(pred_out, p_bytes, feature_mask, F))) {
            return BM_ERR_ARG;
        }
    }

    // Validate labels y and compute initial base_score in exact double.
    double sum_y = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        float yi = y[i];
        if (!isfinite(yi)) {
            return BM_ERR_NONFINITE;
        }
        if (desc->objective == BM_GBDT_OBJ_LOGISTIC &&
            (yi < 0.0f || yi > 1.0f)) {
            return BM_ERR_RANGE;
        }
        sum_y += (double)yi;
    }
    double mean_y = sum_y / (double)N;
    float base_score = 0.0f;
    if (desc->objective == BM_GBDT_OBJ_L2) {
        base_score = (float)mean_y;
    } else {
        double p0 = mean_y;
        if (p0 < 1e-6) {
            p0 = 1e-6;
        }
        if (p0 > 1.0 - 1e-6) {
            p0 = 1.0 - 1e-6;
        }
        base_score = (float)log(p0 / (1.0 - p0));
    }

    bm_gbdt_model mdl;
    st = alloc_model_arrays(&mdl, desc->n_trees, F, desc->max_depth,
                            desc->objective, base_score, desc->learning_rate);
    if (st != BM_OK) {
        return st;
    }

    // Workspace: pred, grad, hess, sample_idx[2], tree feature mask, and a
    // depth-stack of ONLY (max_depth + 2) double histograms! DFS with small-
    // child-first keeps peak histogram memory O(max_depth * F * 256) (~1 MiB
    // even at max_depth == 12, F == 128!) while preserving 100% exact sibling
    // histogram subtraction!
    float *pred = (float *)malloc((size_t)N * sizeof(float));
    float *grad = (float *)malloc((size_t)N * sizeof(float));
    float *hess = (float *)malloc((size_t)N * sizeof(float));
    uint32_t *idx_buf = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t *idx_tmp = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint8_t *tmask = (uint8_t *)malloc(F);
    const uint32_t hist_slots = desc->max_depth + 2u;
    const size_t one_hist_elems = (size_t)F * BM_GBDT_MAX_BINS;
    gbdt_dhist_bin *hist_pool = (gbdt_dhist_bin *)malloc(
        (size_t)hist_slots * one_hist_elems * sizeof(gbdt_dhist_bin));

    if (pred == NULL || grad == NULL || hess == NULL || idx_buf == NULL ||
        idx_tmp == NULL || tmask == NULL || hist_pool == NULL) {
        free(pred);
        free(grad);
        free(hess);
        free(idx_buf);
        free(idx_tmp);
        free(tmask);
        free(hist_pool);
        bm_gbdt_model_free(&mdl);
        return BM_ERR_MEMORY;
    }

    for (uint32_t i = 0u; i < N; i++) {
        pred[i] = base_score;
    }

    const uint32_t req = params != NULL ? params->threads : 0u;
    const uint32_t npt = (1u << (desc->max_depth + 1u)) - 1u;
    const double eta = (double)desc->learning_rate;
    const double lambda = (double)desc->reg_lambda;
    const double alpha = (double)desc->reg_alpha;
    const double min_cw = (double)desc->min_child_weight;
    const double gamma = (double)desc->min_split_gain;
    const uint32_t min_cs = desc->min_child_samples;

    // Initial gradient/hessian before tree 0.
    train_gh_job ghj;
    memset(&ghj, 0, sizeof ghj);
    ghj.pred = pred;
    ghj.y = y;
    ghj.grad = grad;
    ghj.hess = hess;
    ghj.obj = desc->objective;
    ghj.n = N;
    ghj.parts = resolve_threads(req, N, 8192u);
    if (ghj.parts <= 1u) {
        train_gh_worker(&ghj, 0u);
    } else {
        bm_sme_pool_run(train_gh_worker, &ghj, ghj.parts);
    }

    train_node_frame stack[BM_GBDT_MAX_DEPTH + 4u];
    double final_loss = 0.0;

    for (uint32_t t = 0u; t < desc->n_trees; t++) {
        bm_cpu_gbdt_colsample_mask(F, desc->colsample_bytree, desc->seed, t,
                                   feature_mask, tmask);
        const uint32_t toff = t * npt;
        int32_t *sf = mdl.split_feature + toff;
        uint8_t *sb = mdl.split_bin + toff;
        uint8_t *dl = mdl.default_left + toff;
        float *sthr = mdl.split_threshold + toff;
        int32_t *lc = mdl.left_child + toff;
        int32_t *rc = mdl.right_child + toff;
        float *lv = mdl.leaf_value + toff;

        // Build root histogram on contiguous [0..N) fast path.
        gbdt_dhist_bin *root_h = hist_pool;
        st = cpu_gbdt_hist_internal(N, N, x_bin_col, grad, hess, NULL, tmask,
                                    0u, F, NULL, root_h, req);
        if (st != BM_OK) {
            break;
        }
        bm_gbdt_split_result rsplit;
        find_split_one_node_dhist(root_h, NULL, F, tmask, lambda, alpha, min_cw,
                                  gamma, min_cs, &rsplit);
        if (rsplit.valid == 0u) {
            lv[0] = (float)(eta * (double)rsplit.parent_weight);
        } else {
            // DFS stack: always push larger child first (reusing parent's hist
            // slot via subtraction!) and smaller child second (processed next
            // using depth+1 slot!). Max live hist slots <= max_depth + 2.
            uint32_t top = 0u;
            stack[top].heap_idx = 0u;
            stack[top].start = 0u;
            stack[top].end = N;
            stack[top].depth = 0u;
            stack[top].hist_slot = 0u;
            stack[top].split = rsplit;
            top++;

            while (top > 0u) {
                train_node_frame fr = stack[--top];
                uint32_t u = fr.heap_idx;
                uint32_t l_idx = 2u * u + 1u;
                uint32_t r_idx = 2u * u + 2u;
                uint32_t f_best = (uint32_t)fr.split.feature;
                uint8_t b_best = (uint8_t)fr.split.bin;
                uint8_t dl_best = (uint8_t)fr.split.default_left;

                sf[u] = (int32_t)f_best;
                sb[u] = b_best;
                dl[u] = dl_best;
                if (edges != NULL && b_best + 1u < BM_GBDT_MAX_FINITE_BINS) {
                    sthr[u] = edges[(size_t)f_best * BM_GBDT_EDGE_STRIDE +
                                    b_best];
                } else {
                    sthr[u] = INFINITY;
                }
                lc[u] = (int32_t)l_idx;
                rc[u] = (int32_t)r_idx;

                uint32_t len = fr.end - fr.start;
                uint32_t n_left = 0u;
                const uint8_t *col = x_bin_col + (size_t)f_best * N;
                if (fr.depth == 0u) {
                    st = cpu_partition_core(col, N, N, b_best, dl_best, NULL,
                                            idx_buf, &n_left, req);
                } else {
                    st = cpu_partition_core(col, N, len, b_best, dl_best,
                                            idx_buf + fr.start,
                                            idx_tmp + fr.start, &n_left, req);
                    if (st == BM_OK && len > 0u) {
                        memcpy(idx_buf + fr.start, idx_tmp + fr.start,
                               (size_t)len * sizeof(uint32_t));
                    }
                }
                if (st != BM_OK) {
                    break;
                }
                uint32_t mid = fr.start + n_left;
                uint32_t n_right = len - n_left;
                uint32_t next_d = fr.depth + 1u;

                if (next_d >= desc->max_depth) {
                    lv[l_idx] = (float)(eta * (double)fr.split.left_weight);
                    lv[r_idx] = (float)(eta * (double)fr.split.right_weight);
                    continue;
                }

                // Build histogram for smaller child, subtract from parent slot
                // in-place to obtain larger child's exact double histogram!
                int left_is_small = (n_left <= n_right) ? 1 : 0;
                uint32_t s_start = left_is_small ? fr.start : mid;
                uint32_t s_len = left_is_small ? n_left : n_right;
                uint32_t l_start = left_is_small ? mid : fr.start;
                uint32_t l_len = left_is_small ? n_right : n_left;
                uint32_t s_node = left_is_small ? l_idx : r_idx;
                uint32_t lg_node = left_is_small ? r_idx : l_idx;

                uint32_t small_slot = fr.hist_slot + 1u;
                gbdt_dhist_bin *h_parent =
                    hist_pool + (size_t)fr.hist_slot * one_hist_elems;
                gbdt_dhist_bin *h_small =
                    hist_pool + (size_t)small_slot * one_hist_elems;

                st = cpu_gbdt_hist_internal(N, s_len, x_bin_col, grad, hess,
                                            idx_buf + s_start, tmask, 0u, F,
                                            NULL, h_small, req);
                if (st != BM_OK) {
                    break;
                }
                // H_large = H_parent - H_small (exact double, reuses parent slot!)
                dhist_sub_run(h_parent, h_small, h_parent, F, req);

                bm_gbdt_split_result sp_small, sp_large;
                find_split_one_node_dhist(h_small, NULL, F, tmask, lambda,
                                          alpha, min_cw, gamma, min_cs,
                                          &sp_small);
                find_split_one_node_dhist(h_parent, NULL, F, tmask, lambda,
                                          alpha, min_cw, gamma, min_cs,
                                          &sp_large);

                if (sp_large.valid != 0u) {
                    stack[top].heap_idx = lg_node;
                    stack[top].start = l_start;
                    stack[top].end = l_start + l_len;
                    stack[top].depth = next_d;
                    stack[top].hist_slot = fr.hist_slot;
                    stack[top].split = sp_large;
                    top++;
                } else {
                    lv[lg_node] =
                        (float)(eta * (double)sp_large.parent_weight);
                }

                if (sp_small.valid != 0u) {
                    stack[top].heap_idx = s_node;
                    stack[top].start = s_start;
                    stack[top].end = s_start + s_len;
                    stack[top].depth = next_d;
                    stack[top].hist_slot = small_slot;
                    stack[top].split = sp_small;
                    top++;
                } else {
                    lv[s_node] = (float)(eta * (double)sp_small.parent_weight);
                }
            }
            if (st != BM_OK) {
                break;
            }
        }

        // Apply tree t predictions across all N samples and recompute (g, h, loss).
        train_tree_pred_job pj;
        pj.x_bin_col = x_bin_col;
        pj.split_feature = sf;
        pj.split_bin = sb;
        pj.default_left = dl;
        pj.leaf_value = lv;
        pj.pred = pred;
        pj.n_samples = N;
        pj.max_depth = desc->max_depth;
        pj.parts = resolve_threads(req, N, 8192u);
        if (pj.parts <= 1u) {
            train_tree_pred_worker(&pj, 0u);
        } else {
            bm_sme_pool_run(train_tree_pred_worker, &pj, pj.parts);
        }

        if (ghj.parts <= 1u) {
            train_gh_worker(&ghj, 0u);
        } else {
            bm_sme_pool_run(train_gh_worker, &ghj, ghj.parts);
        }
        double tot_loss = 0.0;
        for (uint32_t p = 0u; p < ghj.parts; p++) {
            tot_loss += ghj.partial_loss[p];
        }
        final_loss = tot_loss / (double)N;
    }

    if (st == BM_OK) {
        mdl.train_loss = final_loss;
        if (pred_out != NULL) {
            memcpy(pred_out, pred, (size_t)N * sizeof(float));
        }
        *model_out = mdl;
    } else {
        bm_gbdt_model_free(&mdl);
    }

    free(pred);
    free(grad);
    free(hess);
    free(idx_buf);
    free(idx_tmp);
    free(tmask);
    free(hist_pool);
    return st;
}

// ---------------------------------------------------------------------------
// 5. High-Throughput Multi-Row Interleaved Branchless Forest Inference
// ---------------------------------------------------------------------------

static inline uint32_t flat_step_branchless(const gbdt_flat_node *tn,
                                            uint32_t u, const float *row)
{
    uint32_t meta = tn[u].meta;
    float thr = tn[u].val;
    float xv = row[meta & GBDT_META_FEAT_MASK];
    uint32_t go_r = (xv != xv) ? (((meta >> 30) & 1u) ^ 1u)
                               : (uint32_t)(xv > thr);
    uint32_t is_leaf = meta >> 31;
    return u + (is_leaf != 0u ? 0u : (u + 1u + go_r));
}

typedef struct predict_packed_job {
    const uint8_t *packed;
    gbdt_packed_header hdr;
    const float *x;
    float *pred_out;
    uint32_t row_start;
    uint32_t row_end;
    uint32_t apply_sigmoid;
    uint32_t parts;
} predict_packed_job;

static void predict_packed_worker(void *ctx, uint32_t tid)
{
    predict_packed_job *j = (predict_packed_job *)ctx;
    const uint32_t total = j->row_end - j->row_start;
    const uint32_t r0 =
        j->row_start + (uint32_t)(((uint64_t)total * tid) / j->parts);
    const uint32_t r1 =
        j->row_start + (uint32_t)(((uint64_t)total * (tid + 1u)) / j->parts);
    if (r0 >= r1) {
        return;
    }

    const uint32_t F = j->hdr.n_features;
    const uint32_t T = j->hdr.n_trees;
    const uint32_t D = j->hdr.max_depth;
    const float base_score = bits_to_f32(j->hdr.base_score_bits);
    const float *x = j->x;
    float *out = j->pred_out;

    if (j->hdr.is_level_order != 0u) {
        const gbdt_flat_node *all_nodes =
            (const gbdt_flat_node *)(j->packed + j->hdr.nodes_byte_off);
        const uint32_t npt = j->hdr.nodes_per_tree;
        // Block trees to keep ~64 KiB of tree nodes hot in L1D while
        // streaming 64-row tiles of X.
        uint32_t tree_bytes = npt * (uint32_t)sizeof(gbdt_flat_node);
        uint32_t t_blk = tree_bytes > 0u ? (65536u / tree_bytes) : 64u;
        if (t_blk < 4u) {
            t_blk = 4u;
        }
        if (t_blk > T) {
            t_blk = T;
        }

        for (uint32_t rs = r0; rs < r1; rs += 64u) {
            uint32_t re = rs + 64u;
            if (re > r1) {
                re = r1;
            }
            float acc[64];
            uint32_t rc = re - rs;
            for (uint32_t i = 0u; i < rc; i++) {
                acc[i] = base_score;
            }

            for (uint32_t t0 = 0u; t0 < T; t0 += t_blk) {
                uint32_t t1 = t0 + t_blk;
                if (t1 > T) {
                    t1 = T;
                }
                uint32_t i = 0u;
                for (; i + 8u <= rc; i += 8u) {
                    const float *x0 = x + (size_t)(rs + i + 0u) * F;
                    const float *x1 = x + (size_t)(rs + i + 1u) * F;
                    const float *x2 = x + (size_t)(rs + i + 2u) * F;
                    const float *x3 = x + (size_t)(rs + i + 3u) * F;
                    const float *x4 = x + (size_t)(rs + i + 4u) * F;
                    const float *x5 = x + (size_t)(rs + i + 5u) * F;
                    const float *x6 = x + (size_t)(rs + i + 6u) * F;
                    const float *x7 = x + (size_t)(rs + i + 7u) * F;
                    float a0 = acc[i + 0u], a1 = acc[i + 1u];
                    float a2 = acc[i + 2u], a3 = acc[i + 3u];
                    float a4 = acc[i + 4u], a5 = acc[i + 5u];
                    float a6 = acc[i + 6u], a7 = acc[i + 7u];

                    for (uint32_t t = t0; t < t1; t++) {
                        const gbdt_flat_node *tn = all_nodes + (size_t)t * npt;
                        uint32_t u0 = 0u, u1 = 0u, u2 = 0u, u3 = 0u;
                        uint32_t u4 = 0u, u5 = 0u, u6 = 0u, u7 = 0u;
                        for (uint32_t d = 0u; d < D; d++) {
                            u0 = flat_step_branchless(tn, u0, x0);
                            u1 = flat_step_branchless(tn, u1, x1);
                            u2 = flat_step_branchless(tn, u2, x2);
                            u3 = flat_step_branchless(tn, u3, x3);
                            u4 = flat_step_branchless(tn, u4, x4);
                            u5 = flat_step_branchless(tn, u5, x5);
                            u6 = flat_step_branchless(tn, u6, x6);
                            u7 = flat_step_branchless(tn, u7, x7);
                        }
                        a0 += tn[u0].val;
                        a1 += tn[u1].val;
                        a2 += tn[u2].val;
                        a3 += tn[u3].val;
                        a4 += tn[u4].val;
                        a5 += tn[u5].val;
                        a6 += tn[u6].val;
                        a7 += tn[u7].val;
                    }
                    acc[i + 0u] = a0;
                    acc[i + 1u] = a1;
                    acc[i + 2u] = a2;
                    acc[i + 3u] = a3;
                    acc[i + 4u] = a4;
                    acc[i + 5u] = a5;
                    acc[i + 6u] = a6;
                    acc[i + 7u] = a7;
                }
                for (; i < rc; i++) {
                    const float *xr = x + (size_t)(rs + i) * F;
                    float a = acc[i];
                    for (uint32_t t = t0; t < t1; t++) {
                        const gbdt_flat_node *tn = all_nodes + (size_t)t * npt;
                        uint32_t u = 0u;
                        for (uint32_t d = 0u; d < D; d++) {
                            u = flat_step_branchless(tn, u, xr);
                        }
                        a += tn[u].val;
                    }
                    acc[i] = a;
                }
            }

            if (j->apply_sigmoid != 0u) {
                for (uint32_t i = 0u; i < rc; i++) {
                    out[rs + i] = sigmoid_f32(acc[i]);
                }
            } else {
                memcpy(out + rs, acc, (size_t)rc * sizeof(float));
            }
        }
        return;
    }

    // General tree layout (arbitrary valid left_child / right_child indices).
    const uint32_t *toff =
        (const uint32_t *)(j->packed + GBDT_PACKED_HEADER_BYTES);
    const gbdt_gen_node *gnodes =
        (const gbdt_gen_node *)(j->packed + j->hdr.nodes_byte_off);

    for (uint32_t r = r0; r < r1; r++) {
        const float *xr = x + (size_t)r * F;
        float a = base_score;
        for (uint32_t t = 0u; t < T; t++) {
            const gbdt_gen_node *tn = gnodes + toff[t];
            uint32_t u = 0u;
            for (uint32_t d = 0u; d < D; d++) {
                uint32_t meta = tn[u].meta;
                if ((meta & GBDT_META_LEAF) != 0u) {
                    break;
                }
                float xv = xr[meta & GBDT_META_FEAT_MASK];
                uint32_t go_r = (xv != xv) ? (((meta >> 30) & 1u) ^ 1u)
                                           : (uint32_t)(xv > tn[u].val);
                u = (uint32_t)(go_r != 0u ? tn[u].right : tn[u].left);
            }
            a += tn[u].val;
        }
        out[r] = j->apply_sigmoid != 0u ? sigmoid_f32(a) : a;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_gbdt_predict_packed_rows_range(const bm_gbdt_predict_desc *desc,
                                      const void *packed_model,
                                      size_t packed_bytes, const float *x,
                                      float *pred_out, uint32_t row_start,
                                      uint32_t row_end, uint32_t threads)
{
    if (row_start >= row_end) {
        return BM_OK;
    }
    gbdt_packed_header hdr;
    bm_status st =
        validate_packed_model(packed_model, packed_bytes, desc->n_features, &hdr);
    if (st != BM_OK) {
        return st;
    }
    uint32_t rows = row_end - row_start;
    uint64_t work = (uint64_t)rows * hdr.n_trees * hdr.max_depth;
    uint32_t parts = resolve_threads(threads, rows, 32u);
    if (work < 32768ull) {
        parts = 1u;
    }
    predict_packed_job job;
    job.packed = (const uint8_t *)packed_model;
    job.hdr = hdr;
    job.x = x;
    job.pred_out = pred_out;
    job.row_start = row_start;
    job.row_end = row_end;
    job.apply_sigmoid = desc->apply_sigmoid;
    job.parts = parts;
    if (parts <= 1u) {
        predict_packed_worker(&job, 0u);
    } else {
        bm_sme_pool_run(predict_packed_worker, &job, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_gbdt_predict_f32(const bm_gbdt_predict_desc *desc,
                                  const bm_gbdt_model *model, const float *x,
                                  float *pred_out,
                                  const bm_gbdt_params *params)
{
    bm_status st = bm_gbdt_predict_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_params_check(params);
    if (st != BM_OK) {
        return st;
    }
    st = bm_gbdt_model_check(model);
    if (st != BM_OK) {
        return st;
    }
    if (x == NULL || pred_out == NULL) {
        return BM_ERR_ARG;
    }
    if (model->n_features != desc->n_features) {
        return BM_ERR_ARG;
    }
    size_t x_bytes = (size_t)desc->n_samples * desc->n_features * sizeof(float);
    size_t p_bytes = (size_t)desc->n_samples * sizeof(float);
    if (ranges_overlap(pred_out, p_bytes, x, x_bytes)) {
        return BM_ERR_ARG;
    }

    size_t p_sz = bm_gbdt_packed_model_bytes(model);
    if (p_sz == 0u) {
        return BM_ERR_FORMAT;
    }
    int slot = -1;
    void *packed = gbdt_scratch_borrow(p_sz, &slot);
    if (packed == NULL) {
        return BM_ERR_MEMORY;
    }
    st = bm_gbdt_pack_model(model, packed, p_sz);
    if (st == BM_OK) {
        uint32_t req = params != NULL ? params->threads : 0u;
        st = bm_cpu_gbdt_predict_packed_rows_range(
            desc, packed, p_sz, x, pred_out, 0u, desc->n_samples, req);
    }
    gbdt_scratch_release(slot, packed);
    return st;
}
