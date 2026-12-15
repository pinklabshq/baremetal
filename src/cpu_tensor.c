// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>
#include <baremetal/tensor.h>

#include "sme_pool.h"

#define TENSOR_SCRATCH_SLOTS 4
#define TENSOR_SCRATCH_CAP_BYTES ((size_t)32u << 20)

#define TENSOR_F32_TILE 16u
#define TENSOR_F32_MR 32u
#define TENSOR_F32_NR 32u
#define TENSOR_F32_KC 1024u
#define TENSOR_F32_NC 512u

#define TENSOR_F16_TILE 16u
#define TENSOR_F16_MR 32u
#define TENSOR_F16_NR 32u
#define TENSOR_F16_KC 512u
#define TENSOR_F16_NC 512u

#define TENSOR_F64_TILE 8u
#define TENSOR_F64_MR 16u
#define TENSOR_F64_NR 32u
#define TENSOR_F64_KC 512u
#define TENSOR_F64_NC 512u

// ---------------------------------------------------------------------------
// Core Detection, Overflow Helpers, & Bounded Scratch Pool (<= 32 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_tensor_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_tensor_pcores = 2u;

static void tensor_detect_pcores(void)
{
    int raw = 0;
    size_t sz = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &sz, NULL, 0) != 0 ||
        raw < 1) {
        g_tensor_pcores = 2u;
        return;
    }
    uint32_t c = (uint32_t)raw;
    if (c > BM_TENSOR_MAX_THREADS) {
        c = BM_TENSOR_MAX_THREADS;
    }
    g_tensor_pcores = c;
}

static uint32_t tensor_pcores(void)
{
    pthread_once(&g_tensor_pcores_once, tensor_detect_pcores);
    return g_tensor_pcores;
}

static uint32_t tensor_neon_threads(uint32_t req)
{
    const uint32_t pc = tensor_pcores();
    if (req == 0u) {
        return pc;
    }
    return req < pc ? req : pc;
}

// Use all performance cores across both P-clusters so NEON packing on one core
// overlaps with SME2 FMOPA execution on sibling cores in the same cluster.
static uint32_t tensor_sme_threads(uint32_t req, uint32_t tasks)
{
    const uint32_t pc = tensor_pcores();
    uint32_t t;
    if (req == 1u) {
        return 1u;
    }
    if (req > 0u) {
        t = req < pc ? req : pc;
    } else {
        t = pc;
    }
    if (tasks > 0u && t > tasks) {
        t = tasks;
    }
    return t < 1u ? 1u : t;
}

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int add_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (b > UINT64_MAX - a) {
        return 1;
    }
    *out = a + b;
    return 0;
}

static inline int mul_sz_ovf(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline size_t align_up_sz(size_t x, size_t a)
{
    return (x + a - 1u) & ~(a - 1u);
}

static int ranges_overlap(const void *a, size_t a_bytes, const void *b,
                          size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t a0 = (uintptr_t)a;
    const uintptr_t b0 = (uintptr_t)b;
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

typedef struct tensor_scratch_slot {
    void *ptr;
    size_t bytes;
} tensor_scratch_slot;

static pthread_mutex_t g_tensor_scratch_mu = PTHREAD_MUTEX_INITIALIZER;
static tensor_scratch_slot g_tensor_scratch[TENSOR_SCRATCH_SLOTS];

static void *tensor_scratch_acquire(size_t need, size_t *out_bytes)
{
    const size_t cap = align_up_sz(need > 0u ? need : 128u, 128u);
    if (cap <= TENSOR_SCRATCH_CAP_BYTES &&
        pthread_mutex_trylock(&g_tensor_scratch_mu) == 0) {
        int best = -1;
        for (int i = 0; i < TENSOR_SCRATCH_SLOTS; i++) {
            if (g_tensor_scratch[i].ptr != NULL &&
                g_tensor_scratch[i].bytes >= cap) {
                if (best < 0 ||
                    g_tensor_scratch[i].bytes < g_tensor_scratch[best].bytes) {
                    best = i;
                }
            }
        }
        if (best >= 0) {
            void *p = g_tensor_scratch[best].ptr;
            *out_bytes = g_tensor_scratch[best].bytes;
            g_tensor_scratch[best].ptr = NULL;
            g_tensor_scratch[best].bytes = 0u;
            pthread_mutex_unlock(&g_tensor_scratch_mu);
            return p;
        }
        pthread_mutex_unlock(&g_tensor_scratch_mu);
    }
    void *raw = NULL;
    if (posix_memalign(&raw, 128u, cap) != 0) {
        *out_bytes = 0u;
        return NULL;
    }
    *out_bytes = cap;
    return raw;
}

static void tensor_scratch_release(void *ptr, size_t bytes)
{
    if (ptr == NULL) {
        return;
    }
    void *evict = ptr;
    if (bytes <= TENSOR_SCRATCH_CAP_BYTES &&
        pthread_mutex_trylock(&g_tensor_scratch_mu) == 0) {
        size_t total = 0u;
        int empty = -1;
        int smallest = 0;
        for (int i = 0; i < TENSOR_SCRATCH_SLOTS; i++) {
            total += g_tensor_scratch[i].bytes;
            if (g_tensor_scratch[i].ptr == NULL && empty < 0) {
                empty = i;
            }
            if (g_tensor_scratch[i].bytes < g_tensor_scratch[smallest].bytes) {
                smallest = i;
            }
        }
        if (empty >= 0 && total + bytes <= TENSOR_SCRATCH_CAP_BYTES) {
            g_tensor_scratch[empty].ptr = ptr;
            g_tensor_scratch[empty].bytes = bytes;
            evict = NULL;
        } else if (g_tensor_scratch[smallest].ptr != NULL &&
                   bytes > g_tensor_scratch[smallest].bytes &&
                   total - g_tensor_scratch[smallest].bytes + bytes <=
                       TENSOR_SCRATCH_CAP_BYTES) {
            evict = g_tensor_scratch[smallest].ptr;
            g_tensor_scratch[smallest].ptr = ptr;
            g_tensor_scratch[smallest].bytes = bytes;
        }
        pthread_mutex_unlock(&g_tensor_scratch_mu);
    }
    free(evict);
}

__attribute__((destructor)) static void tensor_scratch_fini(void)
{
    pthread_mutex_lock(&g_tensor_scratch_mu);
    for (int i = 0; i < TENSOR_SCRATCH_SLOTS; i++) {
        free(g_tensor_scratch[i].ptr);
        g_tensor_scratch[i].ptr = NULL;
        g_tensor_scratch[i].bytes = 0u;
    }
    pthread_mutex_unlock(&g_tensor_scratch_mu);
}

// ---------------------------------------------------------------------------
// IEEE-754 Binary16 Scalar Conversion Helpers (Normal Mode)
// ---------------------------------------------------------------------------

static inline float f16_bits_to_f32(uint16_t h)
{
    float16x4_t hv = vreinterpret_f16_u16(vdup_n_u16(h));
    float32x4_t fv = vcvt_f32_f16(hv);
    return vgetq_lane_f32(fv, 0);
}

static inline uint16_t f32_to_f16_bits(float f)
{
    float32x4_t fv = vdupq_n_f32(f);
    float16x4_t hv = vcvt_f16_f32(fv);
    return vget_lane_u16(vreinterpret_u16_f16(hv), 0);
}

// ---------------------------------------------------------------------------
// 1. Descriptor Checks & Span Calculation
// ---------------------------------------------------------------------------

typedef struct permute_resolved {
    uint32_t ndim;
    uint32_t out_shape[BM_TENSOR_MAX_NDIM];
    uint64_t in_str[BM_TENSOR_MAX_NDIM];
    uint64_t out_str[BM_TENSOR_MAX_NDIM];
    uint64_t in_span;
    uint64_t out_span;
    uint64_t total_elems;
} permute_resolved;

static bm_status resolve_permute(const bm_tensor_permute_desc *desc,
                                 permute_resolved *r)
{
    if (desc == NULL || r == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->ndim < 1u || desc->ndim > BM_TENSOR_MAX_NDIM) {
        return BM_ERR_ARG;
    }
    const uint32_t nd = desc->ndim;
    uint8_t seen[BM_TENSOR_MAX_NDIM] = {0};
    uint64_t total = 1ull;
    int has_in = 0;
    int has_out = 0;
    for (uint32_t d = 0u; d < nd; d++) {
        if (desc->shape[d] == 0u || desc->perm[d] >= nd ||
            seen[desc->perm[d]] != 0u) {
            return BM_ERR_ARG;
        }
        seen[desc->perm[d]] = 1u;
        if (mul_u64_ovf(total, desc->shape[d], &total)) {
            return BM_ERR_RANGE;
        }
        if (desc->in_strides[d] != 0ull) {
            has_in = 1;
        }
        if (desc->out_strides[d] != 0ull) {
            has_out = 1;
        }
    }

    uint64_t raw_in_str[BM_TENSOR_MAX_NDIM] = {0};
    if (!has_in) {
        uint64_t s = 1ull;
        for (uint32_t i = nd; i > 0u; i--) {
            uint32_t d = i - 1u;
            raw_in_str[d] = s;
            if (mul_u64_ovf(s, desc->shape[d], &s)) {
                return BM_ERR_RANGE;
            }
        }
    } else {
        for (uint32_t d = 0u; d < nd; d++) {
            raw_in_str[d] = desc->in_strides[d];
        }
    }

    for (uint32_t d = 0u; d < nd; d++) {
        uint32_t src_d = desc->perm[d];
        r->out_shape[d] = desc->shape[src_d];
        r->in_str[d] = raw_in_str[src_d];
    }

    if (!has_out) {
        uint64_t s = 1ull;
        for (uint32_t i = nd; i > 0u; i--) {
            uint32_t d = i - 1u;
            r->out_str[d] = s;
            if (mul_u64_ovf(s, r->out_shape[d], &s)) {
                return BM_ERR_RANGE;
            }
        }
    } else {
        uint32_t nt_idx[BM_TENSOR_MAX_NDIM];
        uint32_t nt = 0u;
        for (uint32_t d = 0u; d < nd; d++) {
            r->out_str[d] = desc->out_strides[d];
            if (r->out_shape[d] > 1u) {
                if (r->out_str[d] == 0ull) {
                    return BM_ERR_ARG;
                }
                nt_idx[nt++] = d;
            }
        }
        // Sort non-trivial output axes by stride ascending to verify strict
        // injectivity (no two output indices alias the same element).
        for (uint32_t i = 1u; i < nt; i++) {
            uint32_t key = nt_idx[i];
            uint32_t j = i;
            while (j > 0u && r->out_str[nt_idx[j - 1u]] > r->out_str[key]) {
                nt_idx[j] = nt_idx[j - 1u];
                j--;
            }
            nt_idx[j] = key;
        }
        uint64_t max_off = 0ull;
        for (uint32_t i = 0u; i < nt; i++) {
            uint32_t d = nt_idx[i];
            if (i > 0u && r->out_str[d] <= max_off) {
                return BM_ERR_ARG;
            }
            uint64_t term = 0ull;
            if (mul_u64_ovf((uint64_t)(r->out_shape[d] - 1u), r->out_str[d],
                            &term) ||
                add_u64_ovf(max_off, term, &max_off)) {
                return BM_ERR_RANGE;
            }
        }
    }

    uint64_t in_max = 0ull;
    uint64_t out_max = 0ull;
    for (uint32_t d = 0u; d < nd; d++) {
        uint64_t term = 0ull;
        if (mul_u64_ovf((uint64_t)(r->out_shape[d] - 1u), r->in_str[d],
                        &term) ||
            add_u64_ovf(in_max, term, &in_max)) {
            return BM_ERR_RANGE;
        }
        if (mul_u64_ovf((uint64_t)(r->out_shape[d] - 1u), r->out_str[d],
                        &term) ||
            add_u64_ovf(out_max, term, &out_max)) {
            return BM_ERR_RANGE;
        }
    }
    if (add_u64_ovf(in_max, 1ull, &r->in_span) ||
        add_u64_ovf(out_max, 1ull, &r->out_span)) {
        return BM_ERR_RANGE;
    }
    r->ndim = nd;
    r->total_elems = total;
    return BM_OK;
}

bm_status bm_tensor_permute_desc_check(const bm_tensor_permute_desc *desc)
{
    permute_resolved r;
    return resolve_permute(desc, &r);
}

bm_status bm_tensor_permute_spans(const bm_tensor_permute_desc *desc,
                                  uint64_t *in_elems_out,
                                  uint64_t *out_elems_out)
{
    permute_resolved r;
    bm_status st = resolve_permute(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    if (in_elems_out != NULL) {
        *in_elems_out = r.in_span;
    }
    if (out_elems_out != NULL) {
        *out_elems_out = r.out_span;
    }
    return BM_OK;
}

typedef struct bmm_resolved {
    uint32_t batch;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t trans_a;
    uint32_t trans_b;
    uint32_t lda;
    uint32_t ldb;
    uint32_t ldc;
    uint64_t stride_a;
    uint64_t stride_b;
    uint64_t stride_c;
    uint64_t a_elems;
    uint64_t b_elems;
    uint64_t c_elems;
    double alpha;
    double beta;
} bmm_resolved;

static bm_status resolve_bmm(const bm_tensor_bmm_desc *desc, bmm_resolved *r)
{
    if (desc == NULL || r == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->batch == 0u || desc->m == 0u || desc->n == 0u || desc->k == 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->alpha) || !isfinite(desc->beta)) {
        return BM_ERR_ARG;
    }
    const uint32_t ta = desc->trans_a != 0u ? 1u : 0u;
    const uint32_t tb = desc->trans_b != 0u ? 1u : 0u;
    const uint32_t a_rows = ta ? desc->k : desc->m;
    const uint32_t a_cols = ta ? desc->m : desc->k;
    const uint32_t b_rows = tb ? desc->n : desc->k;
    const uint32_t b_cols = tb ? desc->k : desc->n;
    const uint32_t lda = desc->lda != 0u ? desc->lda : a_cols;
    const uint32_t ldb = desc->ldb != 0u ? desc->ldb : b_cols;
    const uint32_t ldc = desc->ldc != 0u ? desc->ldc : desc->n;
    if (lda < a_cols || ldb < b_cols || ldc < desc->n) {
        return BM_ERR_ARG;
    }

    uint64_t a_mat = 0ull, b_mat = 0ull, c_mat = 0ull, c_packed = 0ull;
    if (mul_u64_ovf((uint64_t)(a_rows - 1u), lda, &a_mat) ||
        add_u64_ovf(a_mat, a_cols, &a_mat) ||
        mul_u64_ovf((uint64_t)(b_rows - 1u), ldb, &b_mat) ||
        add_u64_ovf(b_mat, b_cols, &b_mat) ||
        mul_u64_ovf((uint64_t)(desc->m - 1u), ldc, &c_mat) ||
        add_u64_ovf(c_mat, desc->n, &c_mat) ||
        mul_u64_ovf((uint64_t)desc->m, ldc, &c_packed)) {
        return BM_ERR_RANGE;
    }

    uint64_t sc = desc->stride_c;
    if (desc->batch > 1u) {
        if (sc == 0ull) {
            sc = c_packed;
        } else if (sc < c_mat) {
            return BM_ERR_ARG;
        }
    }

    uint64_t a_off = 0ull, b_off = 0ull, c_off = 0ull;
    if (mul_u64_ovf((uint64_t)(desc->batch - 1u), desc->stride_a, &a_off) ||
        add_u64_ovf(a_off, a_mat, &r->a_elems) ||
        mul_u64_ovf((uint64_t)(desc->batch - 1u), desc->stride_b, &b_off) ||
        add_u64_ovf(b_off, b_mat, &r->b_elems) ||
        mul_u64_ovf((uint64_t)(desc->batch - 1u), sc, &c_off) ||
        add_u64_ovf(c_off, c_mat, &r->c_elems)) {
        return BM_ERR_RANGE;
    }

    r->batch = desc->batch;
    r->m = desc->m;
    r->n = desc->n;
    r->k = desc->k;
    r->trans_a = ta;
    r->trans_b = tb;
    r->lda = lda;
    r->ldb = ldb;
    r->ldc = ldc;
    r->stride_a = desc->stride_a;
    r->stride_b = desc->stride_b;
    r->stride_c = sc;
    r->alpha = desc->alpha;
    r->beta = desc->beta;
    return BM_OK;
}

bm_status bm_tensor_bmm_desc_check(const bm_tensor_bmm_desc *desc)
{
    bmm_resolved r;
    return resolve_bmm(desc, &r);
}

bm_status bm_tensor_bmm_spans(const bm_tensor_bmm_desc *desc,
                              uint64_t *a_elems_out, uint64_t *b_elems_out,
                              uint64_t *c_elems_out)
{
    bmm_resolved r;
    bm_status st = resolve_bmm(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    if (a_elems_out != NULL) {
        *a_elems_out = r.a_elems;
    }
    if (b_elems_out != NULL) {
        *b_elems_out = r.b_elems;
    }
    if (c_elems_out != NULL) {
        *c_elems_out = r.c_elems;
    }
    return BM_OK;
}

typedef struct contract_resolved {
    uint32_t ndim_a;
    uint32_t ndim_b;
    uint32_t ndim_c;
    uint32_t shape_c[BM_TENSOR_MAX_NDIM];
    uint32_t n_batch;
    uint32_t n_contract;
    uint32_t n_free_a;
    uint32_t n_free_b;
    uint32_t batch_labels[BM_TENSOR_MAX_NDIM];
    uint32_t contract_labels[BM_TENSOR_MAX_NDIM];
    uint32_t free_a_labels[BM_TENSOR_MAX_NDIM];
    uint32_t free_b_labels[BM_TENSOR_MAX_NDIM];
    uint32_t batch_ext[BM_TENSOR_MAX_NDIM];
    uint32_t contract_ext[BM_TENSOR_MAX_NDIM];
    uint32_t free_a_ext[BM_TENSOR_MAX_NDIM];
    uint32_t free_b_ext[BM_TENSOR_MAX_NDIM];
    uint64_t B_sz;
    uint64_t M_sz;
    uint64_t N_sz;
    uint64_t K_sz;
    uint64_t a_elems;
    uint64_t b_elems;
    uint64_t c_elems;
    // Canonical zero-copy BMM classification:
    //   0: general (requires permute of A, B, and/or C)
    //   1: direct C = A * B (op(A) [B,M,K], op(B) [B,K,N], C [B,M,N])
    //   2: swapped direct C = B * A (op(B) [B,N,K], op(A) [B,K,M], C [B,N,M])
    //   3: semi-batch swapped C[b, i, l, k] = B[b]^T * A[b, i] (e.g. bijk,bjl->bilk)
    int fast_kind;
    uint32_t fast_ta;
    uint32_t fast_tb;
    uint32_t semi_outer_b; // outer batch B
    uint32_t semi_inner_i; // extra free-A axis folded into batch
    // Exact perm descriptors for general canonicalization:
    int need_perm_a;
    int need_perm_b;
    int need_perm_c;
    uint32_t gen_ta;
    uint32_t gen_tb;
    bm_tensor_permute_desc perm_a;
    bm_tensor_permute_desc perm_b;
    bm_tensor_permute_desc perm_c_from_canon; // [B, M, N] -> C order
} contract_resolved;

static int find_label(const uint32_t *arr, uint32_t n, uint32_t lbl)
{
    for (uint32_t i = 0u; i < n; i++) {
        if (arr[i] == lbl) {
            return (int)i;
        }
    }
    return -1;
}

static int seq_matches(const uint32_t *arr, uint32_t start,
                       const uint32_t *want, uint32_t count)
{
    for (uint32_t i = 0u; i < count; i++) {
        if (arr[start + i] != want[i]) {
            return 0;
        }
    }
    return 1;
}

static bm_status resolve_contract(const bm_tensor_contract_desc *desc,
                                  contract_resolved *r)
{
    if (desc == NULL || r == NULL) {
        return BM_ERR_ARG;
    }
    memset(r, 0, sizeof *r);
    if (desc->ndim_a < 1u || desc->ndim_a > BM_TENSOR_MAX_NDIM ||
        desc->ndim_b < 1u || desc->ndim_b > BM_TENSOR_MAX_NDIM ||
        desc->ndim_c > BM_TENSOR_MAX_NDIM) {
        return BM_ERR_ARG;
    }
    if (!isfinite(desc->alpha) || !isfinite(desc->beta)) {
        return BM_ERR_ARG;
    }
    for (uint32_t i = 0u; i < desc->ndim_a; i++) {
        if (desc->shape_a[i] == 0u) {
            return BM_ERR_ARG;
        }
        for (uint32_t j = i + 1u; j < desc->ndim_a; j++) {
            if (desc->axes_a[i] == desc->axes_a[j]) {
                return BM_ERR_ARG;
            }
        }
    }
    for (uint32_t i = 0u; i < desc->ndim_b; i++) {
        if (desc->shape_b[i] == 0u) {
            return BM_ERR_ARG;
        }
        for (uint32_t j = i + 1u; j < desc->ndim_b; j++) {
            if (desc->axes_b[i] == desc->axes_b[j]) {
                return BM_ERR_ARG;
            }
        }
    }
    for (uint32_t i = 0u; i < desc->ndim_c; i++) {
        for (uint32_t j = i + 1u; j < desc->ndim_c; j++) {
            if (desc->axes_c[i] == desc->axes_c[j]) {
                return BM_ERR_ARG;
            }
        }
    }

    // Classify every axis in A, B, and C. Order batch, free-A, free-B in C's
    // output order where present so canonicalization maximizes zero-copy hits.
    for (uint32_t c = 0u; c < desc->ndim_c; c++) {
        uint32_t lbl = desc->axes_c[c];
        int ia = find_label(desc->axes_a, desc->ndim_a, lbl);
        int ib = find_label(desc->axes_b, desc->ndim_b, lbl);
        if (ia < 0 && ib < 0) {
            return BM_ERR_ARG;
        }
        if (ia >= 0 && ib >= 0) {
            if (desc->shape_a[ia] != desc->shape_b[ib]) {
                return BM_ERR_ARG;
            }
            r->batch_labels[r->n_batch] = lbl;
            r->batch_ext[r->n_batch] = desc->shape_a[ia];
            r->n_batch++;
            r->shape_c[c] = desc->shape_a[ia];
        } else if (ia >= 0) {
            r->free_a_labels[r->n_free_a] = lbl;
            r->free_a_ext[r->n_free_a] = desc->shape_a[ia];
            r->n_free_a++;
            r->shape_c[c] = desc->shape_a[ia];
        } else {
            r->free_b_labels[r->n_free_b] = lbl;
            r->free_b_ext[r->n_free_b] = desc->shape_b[ib];
            r->n_free_b++;
            r->shape_c[c] = desc->shape_b[ib];
        }
    }

    for (uint32_t i = 0u; i < desc->ndim_a; i++) {
        uint32_t lbl = desc->axes_a[i];
        int ic = find_label(desc->axes_c, desc->ndim_c, lbl);
        int ib = find_label(desc->axes_b, desc->ndim_b, lbl);
        if (ic < 0) {
            if (ib < 0) {
                return BM_ERR_ARG;
            }
            if (desc->shape_a[i] != desc->shape_b[ib]) {
                return BM_ERR_ARG;
            }
            r->contract_labels[r->n_contract] = lbl;
            r->contract_ext[r->n_contract] = desc->shape_a[i];
            r->n_contract++;
        }
    }
    for (uint32_t j = 0u; j < desc->ndim_b; j++) {
        uint32_t lbl = desc->axes_b[j];
        int ic = find_label(desc->axes_c, desc->ndim_c, lbl);
        int ia = find_label(desc->axes_a, desc->ndim_a, lbl);
        if (ic < 0 && ia < 0) {
            return BM_ERR_ARG;
        }
    }

    if (desc->batch_axes != 0u && desc->batch_axes != r->n_batch) {
        return BM_ERR_ARG;
    }
    if (desc->contract_axes != 0u && desc->contract_axes != r->n_contract) {
        return BM_ERR_ARG;
    }

    r->ndim_a = desc->ndim_a;
    r->ndim_b = desc->ndim_b;
    r->ndim_c = desc->ndim_c;
    r->B_sz = 1ull;
    r->M_sz = 1ull;
    r->N_sz = 1ull;
    r->K_sz = 1ull;
    for (uint32_t i = 0u; i < r->n_batch; i++) {
        if (mul_u64_ovf(r->B_sz, r->batch_ext[i], &r->B_sz)) {
            return BM_ERR_RANGE;
        }
    }
    for (uint32_t i = 0u; i < r->n_free_a; i++) {
        if (mul_u64_ovf(r->M_sz, r->free_a_ext[i], &r->M_sz)) {
            return BM_ERR_RANGE;
        }
    }
    for (uint32_t i = 0u; i < r->n_free_b; i++) {
        if (mul_u64_ovf(r->N_sz, r->free_b_ext[i], &r->N_sz)) {
            return BM_ERR_RANGE;
        }
    }
    for (uint32_t i = 0u; i < r->n_contract; i++) {
        if (mul_u64_ovf(r->K_sz, r->contract_ext[i], &r->K_sz)) {
            return BM_ERR_RANGE;
        }
    }

    uint64_t tmp = 0ull;
    if (mul_u64_ovf(r->B_sz, r->M_sz, &tmp) ||
        mul_u64_ovf(tmp, r->K_sz, &r->a_elems) ||
        mul_u64_ovf(r->B_sz, r->K_sz, &tmp) ||
        mul_u64_ovf(tmp, r->N_sz, &r->b_elems) ||
        mul_u64_ovf(r->B_sz, r->M_sz, &tmp) ||
        mul_u64_ovf(tmp, r->N_sz, &r->c_elems)) {
        return BM_ERR_RANGE;
    }
    if (r->B_sz > UINT32_MAX || r->M_sz > UINT32_MAX || r->N_sz > UINT32_MAX ||
        r->K_sz > UINT32_MAX) {
        return BM_ERR_RANGE;
    }

    // Check if A is already [B, M, K] (ta=0) or [B, K, M] (ta=1).
    int a_is_bmk =
        seq_matches(desc->axes_a, 0u, r->batch_labels, r->n_batch) &&
        seq_matches(desc->axes_a, r->n_batch, r->free_a_labels, r->n_free_a) &&
        seq_matches(desc->axes_a, r->n_batch + r->n_free_a, r->contract_labels,
                    r->n_contract);
    int a_is_bkm =
        seq_matches(desc->axes_a, 0u, r->batch_labels, r->n_batch) &&
        seq_matches(desc->axes_a, r->n_batch, r->contract_labels,
                    r->n_contract) &&
        seq_matches(desc->axes_a, r->n_batch + r->n_contract, r->free_a_labels,
                    r->n_free_a);

    // Check if B is already [B, K, N] (tb=0) or [B, N, K] (tb=1).
    int b_is_bkn =
        seq_matches(desc->axes_b, 0u, r->batch_labels, r->n_batch) &&
        seq_matches(desc->axes_b, r->n_batch, r->contract_labels,
                    r->n_contract) &&
        seq_matches(desc->axes_b, r->n_batch + r->n_contract, r->free_b_labels,
                    r->n_free_b);
    int b_is_bnk =
        seq_matches(desc->axes_b, 0u, r->batch_labels, r->n_batch) &&
        seq_matches(desc->axes_b, r->n_batch, r->free_b_labels, r->n_free_b) &&
        seq_matches(desc->axes_b, r->n_batch + r->n_free_b, r->contract_labels,
                    r->n_contract);

    // Check if C is [B, M, N] or [B, N, M].
    int c_is_bmn =
        seq_matches(desc->axes_c, 0u, r->batch_labels, r->n_batch) &&
        seq_matches(desc->axes_c, r->n_batch, r->free_a_labels, r->n_free_a) &&
        seq_matches(desc->axes_c, r->n_batch + r->n_free_a, r->free_b_labels,
                    r->n_free_b);
    int c_is_bnm =
        seq_matches(desc->axes_c, 0u, r->batch_labels, r->n_batch) &&
        seq_matches(desc->axes_c, r->n_batch, r->free_b_labels, r->n_free_b) &&
        seq_matches(desc->axes_c, r->n_batch + r->n_free_b, r->free_a_labels,
                    r->n_free_a);

    if ((a_is_bmk || a_is_bkm) && (b_is_bkn || b_is_bnk) && c_is_bmn) {
        r->fast_kind = 1;
        r->fast_ta = a_is_bmk ? 0u : 1u;
        r->fast_tb = b_is_bkn ? 0u : 1u;
        return BM_OK;
    }
    if ((a_is_bmk || a_is_bkm) && (b_is_bkn || b_is_bnk) && c_is_bnm) {
        // C[b] = op(B[b]) * op(A[b]) with swapped operands!
        r->fast_kind = 2;
        r->fast_ta = b_is_bnk ? 0u : 1u; // B as left operand [N, K]
        r->fast_tb = a_is_bkm ? 0u : 1u; // A as right operand [K, M]
        return BM_OK;
    }

    // Check semi-batch zero-copy pattern (e.g. bijk,bjl->bilk):
    // A = [B, FreeA_outer, Contract, FreeA_inner] (or [B, FreeA_outer, FreeA_inner, Contract])
    // B = [B, Contract, FreeB] (or [B, FreeB, Contract])
    // C = [B, FreeA_outer, FreeB, FreeA_inner]
    if ((b_is_bkn || b_is_bnk) && r->n_free_a >= 2u && r->n_free_b >= 1u) {
        for (uint32_t split = 1u; split < r->n_free_a; split++) {
            uint32_t outer_n = split;
            uint32_t inner_n = r->n_free_a - split;
            int c_ok =
                seq_matches(desc->axes_c, 0u, r->batch_labels, r->n_batch) &&
                seq_matches(desc->axes_c, r->n_batch, r->free_a_labels,
                            outer_n) &&
                seq_matches(desc->axes_c, r->n_batch + outer_n,
                            r->free_b_labels, r->n_free_b) &&
                seq_matches(desc->axes_c, r->n_batch + outer_n + r->n_free_b,
                            r->free_a_labels + outer_n, inner_n);
            if (!c_ok) {
                continue;
            }
            int a_km =
                seq_matches(desc->axes_a, 0u, r->batch_labels, r->n_batch) &&
                seq_matches(desc->axes_a, r->n_batch, r->free_a_labels,
                            outer_n) &&
                seq_matches(desc->axes_a, r->n_batch + outer_n,
                            r->contract_labels, r->n_contract) &&
                seq_matches(desc->axes_a, r->n_batch + outer_n + r->n_contract,
                            r->free_a_labels + outer_n, inner_n);
            int a_mk =
                seq_matches(desc->axes_a, 0u, r->batch_labels, r->n_batch) &&
                seq_matches(desc->axes_a, r->n_batch, r->free_a_labels,
                            outer_n) &&
                seq_matches(desc->axes_a, r->n_batch + outer_n,
                            r->free_a_labels + outer_n, inner_n) &&
                seq_matches(desc->axes_a, r->n_batch + r->n_free_a,
                            r->contract_labels, r->n_contract);
            if (a_km || a_mk) {
                uint64_t outer_sz = 1ull, inner_sz = 1ull;
                for (uint32_t i = 0u; i < outer_n; i++) {
                    outer_sz *= r->free_a_ext[i];
                }
                for (uint32_t i = outer_n; i < r->n_free_a; i++) {
                    inner_sz *= r->free_a_ext[i];
                }
                uint64_t total_b = 0ull;
                if (!mul_u64_ovf(r->B_sz, outer_sz, &total_b) &&
                    total_b <= UINT32_MAX && outer_sz <= UINT32_MAX &&
                    inner_sz <= UINT32_MAX) {
                    r->fast_kind = 3;
                    r->semi_outer_b = (uint32_t)r->B_sz;
                    r->semi_inner_i = (uint32_t)outer_sz;
                    r->M_sz = inner_sz; // inner free-A becomes right cols
                    r->fast_ta = b_is_bnk ? 0u : 1u; // B as left [N, K]
                    r->fast_tb = a_km ? 0u : 1u;     // A as right [K, inner]
                    return BM_OK;
                }
            }
        }
    }

    // General path: build exact canonical permute descriptors.
    r->fast_kind = 0;
    if (a_is_bmk || a_is_bkm) {
        r->need_perm_a = 0;
        r->gen_ta = a_is_bmk ? 0u : 1u;
    } else {
        r->need_perm_a = 1;
        r->gen_ta = 0u;
        r->perm_a.ndim = desc->ndim_a;
        for (uint32_t i = 0u; i < desc->ndim_a; i++) {
            r->perm_a.shape[i] = desc->shape_a[i];
        }
        uint32_t p = 0u;
        for (uint32_t i = 0u; i < r->n_batch; i++) {
            r->perm_a.perm[p++] =
                (uint32_t)find_label(desc->axes_a, desc->ndim_a,
                                     r->batch_labels[i]);
        }
        for (uint32_t i = 0u; i < r->n_free_a; i++) {
            r->perm_a.perm[p++] =
                (uint32_t)find_label(desc->axes_a, desc->ndim_a,
                                     r->free_a_labels[i]);
        }
        for (uint32_t i = 0u; i < r->n_contract; i++) {
            r->perm_a.perm[p++] =
                (uint32_t)find_label(desc->axes_a, desc->ndim_a,
                                     r->contract_labels[i]);
        }
    }

    if (b_is_bkn || b_is_bnk) {
        r->need_perm_b = 0;
        r->gen_tb = b_is_bkn ? 0u : 1u;
    } else {
        r->need_perm_b = 1;
        r->gen_tb = 0u;
        r->perm_b.ndim = desc->ndim_b;
        for (uint32_t i = 0u; i < desc->ndim_b; i++) {
            r->perm_b.shape[i] = desc->shape_b[i];
        }
        uint32_t p = 0u;
        for (uint32_t i = 0u; i < r->n_batch; i++) {
            r->perm_b.perm[p++] =
                (uint32_t)find_label(desc->axes_b, desc->ndim_b,
                                     r->batch_labels[i]);
        }
        for (uint32_t i = 0u; i < r->n_contract; i++) {
            r->perm_b.perm[p++] =
                (uint32_t)find_label(desc->axes_b, desc->ndim_b,
                                     r->contract_labels[i]);
        }
        for (uint32_t i = 0u; i < r->n_free_b; i++) {
            r->perm_b.perm[p++] =
                (uint32_t)find_label(desc->axes_b, desc->ndim_b,
                                     r->free_b_labels[i]);
        }
    }

    if (c_is_bmn || desc->ndim_c == 0u) {
        r->need_perm_c = 0;
    } else {
        r->need_perm_c = 1;
        uint32_t canon_lbl[BM_TENSOR_MAX_NDIM];
        uint32_t canon_shp[BM_TENSOR_MAX_NDIM];
        uint32_t p = 0u;
        for (uint32_t i = 0u; i < r->n_batch; i++) {
            canon_lbl[p] = r->batch_labels[i];
            canon_shp[p] = r->batch_ext[i];
            p++;
        }
        for (uint32_t i = 0u; i < r->n_free_a; i++) {
            canon_lbl[p] = r->free_a_labels[i];
            canon_shp[p] = r->free_a_ext[i];
            p++;
        }
        for (uint32_t i = 0u; i < r->n_free_b; i++) {
            canon_lbl[p] = r->free_b_labels[i];
            canon_shp[p] = r->free_b_ext[i];
            p++;
        }
        r->perm_c_from_canon.ndim = desc->ndim_c;
        for (uint32_t i = 0u; i < desc->ndim_c; i++) {
            r->perm_c_from_canon.shape[i] = canon_shp[i];
            r->perm_c_from_canon.perm[i] = (uint32_t)find_label(
                canon_lbl, desc->ndim_c, desc->axes_c[i]);
        }
    }
    return BM_OK;
}

bm_status bm_tensor_contract_desc_check(const bm_tensor_contract_desc *desc)
{
    contract_resolved r;
    return resolve_contract(desc, &r);
}

bm_status bm_tensor_contract_spans(const bm_tensor_contract_desc *desc,
                                   uint64_t *a_elems_out, uint64_t *b_elems_out,
                                   uint64_t *c_elems_out,
                                   uint32_t shape_c_out[BM_TENSOR_MAX_NDIM])
{
    contract_resolved r;
    bm_status st = resolve_contract(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    if (a_elems_out != NULL) {
        *a_elems_out = r.a_elems;
    }
    if (b_elems_out != NULL) {
        *b_elems_out = r.b_elems;
    }
    if (c_elems_out != NULL) {
        *c_elems_out = r.c_elems;
    }
    if (shape_c_out != NULL) {
        for (uint32_t i = 0u; i < BM_TENSOR_MAX_NDIM; i++) {
            shape_c_out[i] = i < r.ndim_c ? r.shape_c[i] : 0u;
        }
    }
    return BM_OK;
}

typedef struct ttm_resolved {
    uint64_t outer;
    uint32_t k_mode;
    uint64_t inner;
    uint32_t rank;
    uint64_t x_elems;
    uint64_t u_elems;
    uint64_t y_elems;
} ttm_resolved;

static bm_status resolve_ttm(const bm_tensor_ttm_desc *desc, ttm_resolved *r)
{
    if (desc == NULL || r == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->ndim < 1u || desc->ndim > BM_TENSOR_MAX_NDIM ||
        desc->mode >= desc->ndim || desc->rank == 0u) {
        return BM_ERR_ARG;
    }
    uint64_t outer = 1ull, inner = 1ull;
    for (uint32_t d = 0u; d < desc->ndim; d++) {
        if (desc->shape[d] == 0u) {
            return BM_ERR_ARG;
        }
        if (d < desc->mode) {
            if (mul_u64_ovf(outer, desc->shape[d], &outer)) {
                return BM_ERR_RANGE;
            }
        } else if (d > desc->mode) {
            if (mul_u64_ovf(inner, desc->shape[d], &inner)) {
                return BM_ERR_RANGE;
            }
        }
    }
    const uint32_t km = desc->shape[desc->mode];
    uint64_t t = 0ull;
    if (mul_u64_ovf(outer, km, &t) || mul_u64_ovf(t, inner, &r->x_elems) ||
        mul_u64_ovf((uint64_t)desc->rank, km, &r->u_elems) ||
        mul_u64_ovf(outer, desc->rank, &t) ||
        mul_u64_ovf(t, inner, &r->y_elems)) {
        return BM_ERR_RANGE;
    }
    if (outer > UINT32_MAX || inner > UINT32_MAX) {
        return BM_ERR_RANGE;
    }
    r->outer = outer;
    r->k_mode = km;
    r->inner = inner;
    r->rank = desc->rank;
    return BM_OK;
}

bm_status bm_tensor_ttm_desc_check(const bm_tensor_ttm_desc *desc)
{
    ttm_resolved r;
    return resolve_ttm(desc, &r);
}

bm_status bm_tensor_ttm_spans(const bm_tensor_ttm_desc *desc,
                              uint64_t *x_elems_out, uint64_t *u_elems_out,
                              uint64_t *y_elems_out)
{
    ttm_resolved r;
    bm_status st = resolve_ttm(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    if (x_elems_out != NULL) {
        *x_elems_out = r.x_elems;
    }
    if (u_elems_out != NULL) {
        *u_elems_out = r.u_elems;
    }
    if (y_elems_out != NULL) {
        *y_elems_out = r.y_elems;
    }
    return BM_OK;
}

typedef struct mttkrp_resolved {
    uint32_t d0;
    uint32_t d1;
    uint32_t d2;
    uint32_t rank;
    uint32_t mode;
    uint64_t x_elems;
    uint64_t f1_elems;
    uint64_t f2_elems;
    uint64_t out_elems;
} mttkrp_resolved;

static bm_status resolve_mttkrp(const bm_tensor_mttkrp_desc *desc,
                                mttkrp_resolved *r)
{
    if (desc == NULL || r == NULL) {
        return BM_ERR_ARG;
    }
    if (desc->dim0 == 0u || desc->dim1 == 0u || desc->dim2 == 0u ||
        desc->rank == 0u || desc->mode > 2u) {
        return BM_ERR_ARG;
    }
    uint64_t xy = 0ull;
    if (mul_u64_ovf((uint64_t)desc->dim0, desc->dim1, &xy) ||
        mul_u64_ovf(xy, desc->dim2, &r->x_elems)) {
        return BM_ERR_RANGE;
    }
    uint32_t f1_r = (desc->mode == 0u) ? desc->dim1 : desc->dim0;
    uint32_t f2_r = (desc->mode == 2u) ? desc->dim1 : desc->dim2;
    uint32_t out_r = (desc->mode == 0u)
                         ? desc->dim0
                         : ((desc->mode == 1u) ? desc->dim1 : desc->dim2);
    if (mul_u64_ovf((uint64_t)f1_r, desc->rank, &r->f1_elems) ||
        mul_u64_ovf((uint64_t)f2_r, desc->rank, &r->f2_elems) ||
        mul_u64_ovf((uint64_t)out_r, desc->rank, &r->out_elems)) {
        return BM_ERR_RANGE;
    }
    r->d0 = desc->dim0;
    r->d1 = desc->dim1;
    r->d2 = desc->dim2;
    r->rank = desc->rank;
    r->mode = desc->mode;
    return BM_OK;
}

bm_status bm_tensor_mttkrp_desc_check(const bm_tensor_mttkrp_desc *desc)
{
    mttkrp_resolved r;
    return resolve_mttkrp(desc, &r);
}

bm_status bm_tensor_mttkrp_spans(const bm_tensor_mttkrp_desc *desc,
                                 uint64_t *x_elems_out, uint64_t *f1_elems_out,
                                 uint64_t *f2_elems_out,
                                 uint64_t *out_elems_out)
{
    mttkrp_resolved r;
    bm_status st = resolve_mttkrp(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    if (x_elems_out != NULL) {
        *x_elems_out = r.x_elems;
    }
    if (f1_elems_out != NULL) {
        *f1_elems_out = r.f1_elems;
    }
    if (f2_elems_out != NULL) {
        *f2_elems_out = r.f2_elems;
    }
    if (out_elems_out != NULL) {
        *out_elems_out = r.out_elems;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 2. General 1D..8D CPU Tensor Permute (NEON Tile Transpose & Vector Copy)
// ---------------------------------------------------------------------------

typedef struct permute_collapsed {
    uint32_t ndim;
    uint64_t shape[BM_TENSOR_MAX_NDIM];
    uint64_t istr[BM_TENSOR_MAX_NDIM];
    uint64_t ostr[BM_TENSOR_MAX_NDIM];
    uint64_t total;
} permute_collapsed;

static void collapse_permute_axes(const permute_resolved *r,
                                  uint32_t out0_start, uint32_t out0_end,
                                  permute_collapsed *c, uint64_t *in_base_off,
                                  uint64_t *out_base_off)
{
    *in_base_off = (uint64_t)out0_start * r->in_str[0];
    *out_base_off = (uint64_t)out0_start * r->out_str[0];

    uint32_t n = 0u;
    uint64_t shp[BM_TENSOR_MAX_NDIM];
    uint64_t is[BM_TENSOR_MAX_NDIM];
    uint64_t os[BM_TENSOR_MAX_NDIM];
    for (uint32_t d = 0u; d < r->ndim; d++) {
        uint64_t ext = (d == 0u) ? (uint64_t)(out0_end - out0_start)
                                 : (uint64_t)r->out_shape[d];
        if (ext == 1ull) {
            continue;
        }
        shp[n] = ext;
        is[n] = r->in_str[d];
        os[n] = r->out_str[d];
        n++;
    }
    if (n == 0u) {
        c->ndim = 1u;
        c->shape[0] = 1ull;
        c->istr[0] = 1ull;
        c->ostr[0] = 1ull;
        c->total = 1ull;
        return;
    }
    uint32_t m = 0u;
    c->shape[0] = shp[0];
    c->istr[0] = is[0];
    c->ostr[0] = os[0];
    for (uint32_t d = 1u; d < n; d++) {
        if (c->ostr[m] == os[d] * shp[d] && c->istr[m] == is[d] * shp[d]) {
            c->shape[m] *= shp[d];
            c->istr[m] = is[d];
            c->ostr[m] = os[d];
        } else {
            m++;
            c->shape[m] = shp[d];
            c->istr[m] = is[d];
            c->ostr[m] = os[d];
        }
    }
    c->ndim = m + 1u;
    uint64_t tot = 1ull;
    for (uint32_t d = 0u; d < c->ndim; d++) {
        tot *= c->shape[d];
    }
    c->total = tot;
}

static inline void neon_trn4x4_f32(const float *src, uint64_t s_str,
                                   float *dst, uint64_t d_str)
{
    float32x4_t r0 = vld1q_f32(src + 0u * s_str);
    float32x4_t r1 = vld1q_f32(src + 1u * s_str);
    float32x4_t r2 = vld1q_f32(src + 2u * s_str);
    float32x4_t r3 = vld1q_f32(src + 3u * s_str);
    float32x4_t t0 = vtrn1q_f32(r0, r1);
    float32x4_t t1 = vtrn2q_f32(r0, r1);
    float32x4_t t2 = vtrn1q_f32(r2, r3);
    float32x4_t t3 = vtrn2q_f32(r2, r3);
    float32x4_t c0 = vreinterpretq_f32_f64(
        vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    float32x4_t c1 = vreinterpretq_f32_f64(
        vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    float32x4_t c2 = vreinterpretq_f32_f64(
        vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    float32x4_t c3 = vreinterpretq_f32_f64(
        vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    vst1q_f32(dst + 0u * d_str, c0);
    vst1q_f32(dst + 1u * d_str, c1);
    vst1q_f32(dst + 2u * d_str, c2);
    vst1q_f32(dst + 3u * d_str, c3);
}

static inline void neon_trn8x8_u16(const uint16_t *src, uint64_t s_str,
                                   uint16_t *dst, uint64_t d_str)
{
    uint16x8_t r0 = vld1q_u16(src + 0u * s_str);
    uint16x8_t r1 = vld1q_u16(src + 1u * s_str);
    uint16x8_t r2 = vld1q_u16(src + 2u * s_str);
    uint16x8_t r3 = vld1q_u16(src + 3u * s_str);
    uint16x8_t r4 = vld1q_u16(src + 4u * s_str);
    uint16x8_t r5 = vld1q_u16(src + 5u * s_str);
    uint16x8_t r6 = vld1q_u16(src + 6u * s_str);
    uint16x8_t r7 = vld1q_u16(src + 7u * s_str);

    uint32x4_t a0 = vreinterpretq_u32_u16(vtrn1q_u16(r0, r1));
    uint32x4_t a1 = vreinterpretq_u32_u16(vtrn2q_u16(r0, r1));
    uint32x4_t a2 = vreinterpretq_u32_u16(vtrn1q_u16(r2, r3));
    uint32x4_t a3 = vreinterpretq_u32_u16(vtrn2q_u16(r2, r3));
    uint32x4_t a4 = vreinterpretq_u32_u16(vtrn1q_u16(r4, r5));
    uint32x4_t a5 = vreinterpretq_u32_u16(vtrn2q_u16(r4, r5));
    uint32x4_t a6 = vreinterpretq_u32_u16(vtrn1q_u16(r6, r7));
    uint32x4_t a7 = vreinterpretq_u32_u16(vtrn2q_u16(r6, r7));

    uint64x2_t b0 = vreinterpretq_u64_u32(vtrn1q_u32(a0, a2));
    uint64x2_t b1 = vreinterpretq_u64_u32(vtrn2q_u32(a0, a2));
    uint64x2_t b2 = vreinterpretq_u64_u32(vtrn1q_u32(a1, a3));
    uint64x2_t b3 = vreinterpretq_u64_u32(vtrn2q_u32(a1, a3));
    uint64x2_t b4 = vreinterpretq_u64_u32(vtrn1q_u32(a4, a6));
    uint64x2_t b5 = vreinterpretq_u64_u32(vtrn2q_u32(a4, a6));
    uint64x2_t b6 = vreinterpretq_u64_u32(vtrn1q_u32(a5, a7));
    uint64x2_t b7 = vreinterpretq_u64_u32(vtrn2q_u32(a5, a7));

    vst1q_u16(dst + 0u * d_str, vreinterpretq_u16_u64(vtrn1q_u64(b0, b4)));
    vst1q_u16(dst + 1u * d_str, vreinterpretq_u16_u64(vtrn1q_u64(b2, b6)));
    vst1q_u16(dst + 2u * d_str, vreinterpretq_u16_u64(vtrn1q_u64(b1, b5)));
    vst1q_u16(dst + 3u * d_str, vreinterpretq_u16_u64(vtrn1q_u64(b3, b7)));
    vst1q_u16(dst + 4u * d_str, vreinterpretq_u16_u64(vtrn2q_u64(b0, b4)));
    vst1q_u16(dst + 5u * d_str, vreinterpretq_u16_u64(vtrn2q_u64(b2, b6)));
    vst1q_u16(dst + 6u * d_str, vreinterpretq_u16_u64(vtrn2q_u64(b1, b5)));
    vst1q_u16(dst + 7u * d_str, vreinterpretq_u16_u64(vtrn2q_u64(b3, b7)));
}

static inline void neon_trn2x2_u64(const uint64_t *src, uint64_t s_str,
                                   uint64_t *dst, uint64_t d_str)
{
    uint64x2_t r0 = vld1q_u64(src + 0u * s_str);
    uint64x2_t r1 = vld1q_u64(src + 1u * s_str);
    vst1q_u64(dst + 0u * d_str, vtrn1q_u64(r0, r1));
    vst1q_u64(dst + 1u * d_str, vtrn2q_u64(r0, r1));
}

static void copy_contig_bytes(const uint8_t *src, uint8_t *dst, size_t nbytes)
{
    memcpy(dst, src, nbytes);
}

typedef struct permute_job {
    const uint8_t *in;
    uint8_t *out;
    size_t eb;
    permute_collapsed c;
    int kind; // 0=contig1d, 1=vec_block2d, 2=vec_gen, 3=mat2d_trn, 4=general
    uint64_t outer_count;
    uint32_t parts;
} permute_job;

static void permute_mat2d_block(const uint8_t *in_b, uint8_t *out_b, size_t eb,
                                uint64_t o_rows, uint64_t o_cols,
                                uint64_t in_col_str, uint64_t out_row_str,
                                uint64_t r0, uint64_t r1, uint64_t c0,
                                uint64_t c1)
{
    if (eb == 4u) {
        const float *s = (const float *)in_b;
        float *d = (float *)out_b;
        uint64_t r = r0;
        for (; r + 4ull <= r1; r += 4ull) {
            uint64_t col = c0;
            for (; col + 4ull <= c1; col += 4ull) {
                // Input has contiguous axis along r (stride 1) and strided col
                // (stride in_col_str); output has contiguous axis along col
                // (stride 1) and strided r (stride out_row_str).
                neon_trn4x4_f32(s + col * in_col_str + r, in_col_str,
                                d + r * out_row_str + col, out_row_str);
            }
            for (; col < c1; col++) {
                for (uint64_t rr = r; rr < r + 4ull; rr++) {
                    d[rr * out_row_str + col] = s[col * in_col_str + rr];
                }
            }
        }
        for (; r < r1; r++) {
            for (uint64_t col = c0; col < c1; col++) {
                d[r * out_row_str + col] = s[col * in_col_str + r];
            }
        }
        (void)o_rows;
        (void)o_cols;
    } else if (eb == 2u) {
        const uint16_t *s = (const uint16_t *)in_b;
        uint16_t *d = (uint16_t *)out_b;
        uint64_t r = r0;
        for (; r + 8ull <= r1; r += 8ull) {
            uint64_t col = c0;
            for (; col + 8ull <= c1; col += 8ull) {
                neon_trn8x8_u16(s + col * in_col_str + r, in_col_str,
                                d + r * out_row_str + col, out_row_str);
            }
            for (; col < c1; col++) {
                for (uint64_t rr = r; rr < r + 8ull; rr++) {
                    d[rr * out_row_str + col] = s[col * in_col_str + rr];
                }
            }
        }
        for (; r < r1; r++) {
            for (uint64_t col = c0; col < c1; col++) {
                d[r * out_row_str + col] = s[col * in_col_str + r];
            }
        }
    } else {
        const uint64_t *s = (const uint64_t *)in_b;
        uint64_t *d = (uint64_t *)out_b;
        uint64_t r = r0;
        for (; r + 2ull <= r1; r += 2ull) {
            uint64_t col = c0;
            for (; col + 2ull <= c1; col += 2ull) {
                neon_trn2x2_u64(s + col * in_col_str + r, in_col_str,
                                d + r * out_row_str + col, out_row_str);
            }
            for (; col < c1; col++) {
                for (uint64_t rr = r; rr < r + 2ull; rr++) {
                    d[rr * out_row_str + col] = s[col * in_col_str + rr];
                }
            }
        }
        for (; r < r1; r++) {
            for (uint64_t col = c0; col < c1; col++) {
                d[r * out_row_str + col] = s[col * in_col_str + r];
            }
        }
    }
}

static void permute_worker(void *ctx, uint32_t idx)
{
    const permute_job *job = (const permute_job *)ctx;
    const permute_collapsed *c = &job->c;
    const size_t eb = job->eb;
    const uint32_t parts = job->parts;

    if (job->kind == 0) {
        const uint64_t n = c->shape[0];
        const uint64_t lo = (n * idx) / parts;
        const uint64_t hi = (n * (idx + 1u)) / parts;
        if (hi > lo) {
            copy_contig_bytes(job->in + (size_t)lo * eb,
                              job->out + (size_t)lo * eb,
                              (size_t)(hi - lo) * eb);
        }
        return;
    }

    if (job->kind == 1) {
        // Contiguous inner vector of length D with 2D (T, H) swap right above
        // it: [outer..., T, H, D]. Block (T, H) in 8x8 tiles to prevent L1/TLB
        // power-of-two set thrashing.
        const uint32_t nd = c->ndim;
        const uint64_t D = c->shape[nd - 1u];
        const uint64_t H = c->shape[nd - 2u];
        const uint64_t T = c->shape[nd - 3u];
        const uint64_t is_h = c->istr[nd - 2u];
        const uint64_t is_t = c->istr[nd - 3u];
        const uint64_t os_h = c->ostr[nd - 2u];
        const uint64_t os_t = c->ostr[nd - 3u];
        const size_t row_bytes = (size_t)D * eb;
        const uint64_t t_tiles = (T + 7ull) / 8ull;
        const uint64_t outer_b = job->outer_count;
        const uint64_t total_tasks = outer_b * t_tiles;
        const uint64_t lo = (total_tasks * idx) / parts;
        const uint64_t hi = (total_tasks * (idx + 1u)) / parts;
        for (uint64_t task = lo; task < hi; task++) {
            uint64_t b_flat = task / t_tiles;
            uint64_t tt = task % t_tiles;
            uint64_t in_b = 0ull, out_b = 0ull;
            uint64_t rem = b_flat;
            for (int d = (int)nd - 4; d >= 0; d--) {
                uint64_t coord = rem % c->shape[d];
                rem /= c->shape[d];
                in_b += coord * c->istr[d];
                out_b += coord * c->ostr[d];
            }
            const uint64_t t0 = tt * 8ull;
            const uint64_t t1 = (t0 + 8ull < T) ? (t0 + 8ull) : T;
            for (uint64_t h0 = 0ull; h0 < H; h0 += 8ull) {
                const uint64_t h1 = (h0 + 8ull < H) ? (h0 + 8ull) : H;
                for (uint64_t t = t0; t < t1; t++) {
                    const uint64_t in_t = in_b + t * is_t;
                    const uint64_t out_t = out_b + t * os_t;
                    for (uint64_t h = h0; h < h1; h++) {
                        copy_contig_bytes(job->in + (size_t)(in_t + h * is_h) * eb,
                                          job->out + (size_t)(out_t + h * os_h) * eb,
                                          row_bytes);
                    }
                }
            }
        }
        return;
    }

    if (job->kind == 2) {
        // Contiguous inner vector [outer..., D]
        const uint32_t nd = c->ndim;
        const uint64_t D = c->shape[nd - 1u];
        const size_t row_bytes = (size_t)D * eb;
        const uint64_t n_outer = job->outer_count;
        const uint64_t lo = (n_outer * idx) / parts;
        const uint64_t hi = (n_outer * (idx + 1u)) / parts;
        if (lo >= hi) {
            return;
        }
        uint64_t coords[BM_TENSOR_MAX_NDIM] = {0};
        uint64_t in_off = 0ull, out_off = 0ull;
        uint64_t rem = lo;
        for (int d = (int)nd - 2; d >= 0; d--) {
            coords[d] = rem % c->shape[d];
            rem /= c->shape[d];
            in_off += coords[d] * c->istr[d];
            out_off += coords[d] * c->ostr[d];
        }
        for (uint64_t it = lo; it < hi; it++) {
            copy_contig_bytes(job->in + (size_t)in_off * eb,
                              job->out + (size_t)out_off * eb, row_bytes);
            for (int d = (int)nd - 2; d >= 0; d--) {
                coords[d]++;
                in_off += c->istr[d];
                out_off += c->ostr[d];
                if (coords[d] < c->shape[d]) {
                    break;
                }
                in_off -= coords[d] * c->istr[d];
                out_off -= coords[d] * c->ostr[d];
                coords[d] = 0ull;
            }
        }
        return;
    }

    if (job->kind == 3) {
        // Batched 2D matrix transpose: [outer..., o_rows, o_cols] where
        // istr[nd-2] == 1 and ostr[nd-1] == 1.
        const uint32_t nd = c->ndim;
        const uint64_t o_rows = c->shape[nd - 2u];
        const uint64_t o_cols = c->shape[nd - 1u];
        const uint64_t in_col_str = c->istr[nd - 1u];
        const uint64_t out_row_str = c->ostr[nd - 2u];
        const uint64_t blk = 32ull;
        const uint64_t r_tiles = (o_rows + blk - 1ull) / blk;
        const uint64_t c_tiles = (o_cols + blk - 1ull) / blk;
        const uint64_t tiles_per_mat = r_tiles * c_tiles;
        const uint64_t total_tasks = job->outer_count * tiles_per_mat;
        const uint64_t lo = (total_tasks * idx) / parts;
        const uint64_t hi = (total_tasks * (idx + 1u)) / parts;
        for (uint64_t task = lo; task < hi; task++) {
            uint64_t b_flat = task / tiles_per_mat;
            uint64_t t_in = task % tiles_per_mat;
            uint64_t rt = t_in / c_tiles;
            uint64_t ct = t_in % c_tiles;
            uint64_t in_b = 0ull, out_b = 0ull;
            uint64_t rem = b_flat;
            for (int d = (int)nd - 3; d >= 0; d--) {
                uint64_t coord = rem % c->shape[d];
                rem /= c->shape[d];
                in_b += coord * c->istr[d];
                out_b += coord * c->ostr[d];
            }
            const uint64_t r0 = rt * blk;
            const uint64_t r1 = (r0 + blk < o_rows) ? (r0 + blk) : o_rows;
            const uint64_t c0 = ct * blk;
            const uint64_t c1 = (c0 + blk < o_cols) ? (c0 + blk) : o_cols;
            permute_mat2d_block(job->in + (size_t)in_b * eb,
                                job->out + (size_t)out_b * eb, eb, o_rows,
                                o_cols, in_col_str, out_row_str, r0, r1, c0,
                                c1);
        }
        return;
    }

    // General arbitrary-stride fallback.
    const uint32_t nd = c->ndim;
    const uint64_t inner = c->shape[nd - 1u];
    const uint64_t is_last = c->istr[nd - 1u];
    const uint64_t os_last = c->ostr[nd - 1u];
    const uint64_t n_outer = job->outer_count;
    const uint64_t lo = (n_outer * idx) / parts;
    const uint64_t hi = (n_outer * (idx + 1u)) / parts;
    if (lo >= hi) {
        return;
    }
    uint64_t coords[BM_TENSOR_MAX_NDIM] = {0};
    uint64_t in_off = 0ull, out_off = 0ull;
    uint64_t rem = lo;
    for (int d = (int)nd - 2; d >= 0; d--) {
        coords[d] = rem % c->shape[d];
        rem /= c->shape[d];
        in_off += coords[d] * c->istr[d];
        out_off += coords[d] * c->ostr[d];
    }
    for (uint64_t it = lo; it < hi; it++) {
        if (eb == 4u) {
            const float *sp = (const float *)job->in + in_off;
            float *dp = (float *)job->out + out_off;
            for (uint64_t k = 0ull; k < inner; k++) {
                dp[k * os_last] = sp[k * is_last];
            }
        } else if (eb == 2u) {
            const uint16_t *sp = (const uint16_t *)job->in + in_off;
            uint16_t *dp = (uint16_t *)job->out + out_off;
            for (uint64_t k = 0ull; k < inner; k++) {
                dp[k * os_last] = sp[k * is_last];
            }
        } else {
            const uint64_t *sp = (const uint64_t *)job->in + in_off;
            uint64_t *dp = (uint64_t *)job->out + out_off;
            for (uint64_t k = 0ull; k < inner; k++) {
                dp[k * os_last] = sp[k * is_last];
            }
        }
        for (int d = (int)nd - 2; d >= 0; d--) {
            coords[d]++;
            in_off += c->istr[d];
            out_off += c->ostr[d];
            if (coords[d] < c->shape[d]) {
                break;
            }
            in_off -= coords[d] * c->istr[d];
            out_off -= coords[d] * c->ostr[d];
            coords[d] = 0ull;
        }
    }
}

static bm_status cpu_permute_impl(const bm_tensor_permute_desc *desc,
                                  const void *in, void *out, size_t eb,
                                  uint32_t out0_start, uint32_t out0_end,
                                  uint32_t threads)
{
    if (desc == NULL || in == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TENSOR_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    permute_resolved r;
    bm_status st = resolve_permute(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    if (out0_start > out0_end || out0_end > r.out_shape[0]) {
        return BM_ERR_ARG;
    }
    if (r.in_span > SIZE_MAX / eb || r.out_span > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    if (ranges_overlap(in, (size_t)r.in_span * eb, out,
                       (size_t)r.out_span * eb)) {
        return BM_ERR_ARG;
    }
    if (out0_start == out0_end) {
        return BM_OK;
    }

    permute_job job;
    memset(&job, 0, sizeof job);
    uint64_t in_base = 0ull, out_base = 0ull;
    collapse_permute_axes(&r, out0_start, out0_end, &job.c, &in_base,
                          &out_base);
    job.in = (const uint8_t *)in + (size_t)in_base * eb;
    job.out = (uint8_t *)out + (size_t)out_base * eb;
    job.eb = eb;

    const uint32_t nd = job.c.ndim;
    if (nd == 1u && job.c.istr[0] == 1ull && job.c.ostr[0] == 1ull) {
        job.kind = 0;
        job.outer_count = job.c.shape[0];
    } else if (nd >= 3u && job.c.istr[nd - 1u] == 1ull &&
               job.c.ostr[nd - 1u] == 1ull && job.c.shape[nd - 2u] >= 4ull &&
               job.c.shape[nd - 3u] >= 4ull) {
        job.kind = 1;
        uint64_t ob = 1ull;
        for (uint32_t d = 0u; d + 3u < nd; d++) {
            ob *= job.c.shape[d];
        }
        job.outer_count = ob;
    } else if (nd >= 2u && job.c.istr[nd - 1u] == 1ull &&
               job.c.ostr[nd - 1u] == 1ull) {
        job.kind = 2;
        uint64_t ob = 1ull;
        for (uint32_t d = 0u; d + 1u < nd; d++) {
            ob *= job.c.shape[d];
        }
        job.outer_count = ob;
    } else if (nd >= 2u && job.c.istr[nd - 2u] == 1ull &&
               job.c.ostr[nd - 1u] == 1ull) {
        job.kind = 3;
        uint64_t ob = 1ull;
        for (uint32_t d = 0u; d + 2u < nd; d++) {
            ob *= job.c.shape[d];
        }
        job.outer_count = ob;
    } else {
        job.kind = 4;
        uint64_t ob = 1ull;
        for (uint32_t d = 0u; d + 1u < nd; d++) {
            ob *= job.c.shape[d];
        }
        job.outer_count = ob;
    }

    const size_t total_bytes = (size_t)job.c.total * eb;
    uint32_t nth = tensor_neon_threads(threads);
    if (total_bytes < 65536u || nth <= 1u) {
        job.parts = 1u;
        permute_worker(&job, 0u);
    } else {
        if (job.kind == 2 || job.kind == 4) {
            if (job.outer_count < nth) {
                nth = (uint32_t)(job.outer_count > 0ull ? job.outer_count
                                                        : 1ull);
            }
        }
        job.parts = nth;
        bm_sme_pool_run(permute_worker, &job, nth);
    }
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_permute_slice_f32(const bm_tensor_permute_desc *desc,
                                const float *in, float *out,
                                uint32_t out0_start, uint32_t out0_end,
                                uint32_t threads)
{
    return cpu_permute_impl(desc, in, out, sizeof(float), out0_start, out0_end,
                            threads);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_permute_slice_f16(const bm_tensor_permute_desc *desc,
                                const uint16_t *in, uint16_t *out,
                                uint32_t out0_start, uint32_t out0_end,
                                uint32_t threads)
{
    return cpu_permute_impl(desc, in, out, sizeof(uint16_t), out0_start,
                            out0_end, threads);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_permute_slice_f64(const bm_tensor_permute_desc *desc,
                                const double *in, double *out,
                                uint32_t out0_start, uint32_t out0_end,
                                uint32_t threads)
{
    return cpu_permute_impl(desc, in, out, sizeof(double), out0_start, out0_end,
                            threads);
}

bm_status bm_cpu_tensor_permute_f32(const bm_tensor_permute_desc *desc,
                                    const float *in, float *out,
                                    uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    permute_resolved r;
    bm_status st = resolve_permute(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    return cpu_permute_impl(desc, in, out, sizeof(float), 0u, r.out_shape[0],
                            threads);
}

bm_status bm_cpu_tensor_permute_f16(const bm_tensor_permute_desc *desc,
                                    const uint16_t *in, uint16_t *out,
                                    uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    permute_resolved r;
    bm_status st = resolve_permute(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    return cpu_permute_impl(desc, in, out, sizeof(uint16_t), 0u, r.out_shape[0],
                            threads);
}

bm_status bm_cpu_tensor_permute_f64(const bm_tensor_permute_desc *desc,
                                    const double *in, double *out,
                                    uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    permute_resolved r;
    bm_status st = resolve_permute(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    return cpu_permute_impl(desc, in, out, sizeof(double), 0u, r.out_shape[0],
                            threads);
}

// ---------------------------------------------------------------------------
// 3. Dual-SME2 Packing & Streaming Microkernels (FP32, FP16, FP64)
// ---------------------------------------------------------------------------

// Normal-mode NEON packing for FP32 A (rows <= 32, kc) -> [kc, 32].
static void pack_a_f32(const float *a, size_t lda, uint32_t trans_a,
                       uint32_t m0, uint32_t rows, uint32_t k0, uint32_t kc,
                       float *out)
{
    const uint32_t MR = TENSOR_F32_MR;
    if (trans_a != 0u) {
        for (uint32_t q = 0u; q < kc; q++) {
            const float *src = a + (size_t)(k0 + q) * lda + m0;
            float *dst = out + (size_t)q * MR;
            uint32_t r = 0u;
            for (; r + 4u <= rows; r += 4u) {
                vst1q_f32(dst + r, vld1q_f32(src + r));
            }
            for (; r < rows; r++) {
                dst[r] = src[r];
            }
            for (; r < MR; r++) {
                dst[r] = 0.0f;
            }
        }
        return;
    }
    uint32_t q = 0u;
    for (; q + 4u <= kc; q += 4u) {
        float *dst = out + (size_t)q * MR;
        uint32_t r = 0u;
        for (; r + 4u <= rows; r += 4u) {
            neon_trn4x4_f32(a + (size_t)(m0 + r) * lda + (k0 + q), lda, dst + r,
                            MR);
        }
        for (; r < rows; r++) {
            const float *sr = a + (size_t)(m0 + r) * lda + (k0 + q);
            dst[0u * MR + r] = sr[0];
            dst[1u * MR + r] = sr[1];
            dst[2u * MR + r] = sr[2];
            dst[3u * MR + r] = sr[3];
        }
        for (; r < MR; r++) {
            dst[0u * MR + r] = 0.0f;
            dst[1u * MR + r] = 0.0f;
            dst[2u * MR + r] = 0.0f;
            dst[3u * MR + r] = 0.0f;
        }
    }
    for (; q < kc; q++) {
        float *dst = out + (size_t)q * MR;
        uint32_t r = 0u;
        for (; r < rows; r++) {
            dst[r] = a[(size_t)(m0 + r) * lda + (k0 + q)];
        }
        for (; r < MR; r++) {
            dst[r] = 0.0f;
        }
    }
}

// Normal-mode NEON packing for FP32 B panel (kc, nc) -> strips of NR=32.
static void pack_b_f32(const float *b, size_t ldb, uint32_t trans_b,
                       uint32_t k0, uint32_t kc, uint32_t n0, uint32_t nc,
                       float *out)
{
    const uint32_t NR = TENSOR_F32_NR;
    const uint32_t n_strips = (nc + NR - 1u) / NR;
    for (uint32_t s = 0u; s < n_strips; s++) {
        const uint32_t c0 = n0 + s * NR;
        const uint32_t cols = (s * NR + NR <= nc) ? NR : (nc - s * NR);
        float *sp = out + (size_t)s * kc * NR;
        if (trans_b == 0u) {
            for (uint32_t q = 0u; q < kc; q++) {
                const float *src = b + (size_t)(k0 + q) * ldb + c0;
                float *dst = sp + (size_t)q * NR;
                uint32_t c = 0u;
                for (; c + 4u <= cols; c += 4u) {
                    vst1q_f32(dst + c, vld1q_f32(src + c));
                }
                for (; c < cols; c++) {
                    dst[c] = src[c];
                }
                for (; c < NR; c++) {
                    dst[c] = 0.0f;
                }
            }
        } else {
            uint32_t q = 0u;
            for (; q + 4u <= kc; q += 4u) {
                float *dst = sp + (size_t)q * NR;
                uint32_t c = 0u;
                for (; c + 4u <= cols; c += 4u) {
                    neon_trn4x4_f32(b + (size_t)(c0 + c) * ldb + (k0 + q), ldb,
                                    dst + c, NR);
                }
                for (; c < cols; c++) {
                    const float *sr = b + (size_t)(c0 + c) * ldb + (k0 + q);
                    dst[0u * NR + c] = sr[0];
                    dst[1u * NR + c] = sr[1];
                    dst[2u * NR + c] = sr[2];
                    dst[3u * NR + c] = sr[3];
                }
                for (; c < NR; c++) {
                    dst[0u * NR + c] = 0.0f;
                    dst[1u * NR + c] = 0.0f;
                    dst[2u * NR + c] = 0.0f;
                    dst[3u * NR + c] = 0.0f;
                }
            }
            for (; q < kc; q++) {
                float *dst = sp + (size_t)q * NR;
                uint32_t c = 0u;
                for (; c < cols; c++) {
                    dst[c] = b[(size_t)(c0 + c) * ldb + (k0 + q)];
                }
                for (; c < NR; c++) {
                    dst[c] = 0.0f;
                }
            }
        }
    }
}

// Streaming-mode SME2 FP32 32x32 FMOPA across m_blocks contiguous 32-row packed
// A strips and all column strips of B. Supports both packed B and zero-copy
// direct row-major B.
__arm_locally_streaming __arm_new("za") static void
sme_f32_row_strips(const float *ap_base, const float *bp_base,
                   size_t b_row_str, size_t b_strip_str, float *c_base,
                   size_t ldc, uint32_t m_total, uint32_t m_blocks, uint32_t nc,
                   uint32_t kc, float alpha, float beta, int raw_acc,
                   int k_pass)
{
    const svbool_t all = svptrue_b32();
    const uint32_t TILE = TENSOR_F32_TILE;
    const uint32_t MR = TENSOR_F32_MR;
    const uint32_t NR = TENSOR_F32_NR;
    const uint32_t n_strips = (nc + NR - 1u) / NR;
    const int allow_fast_store = (raw_acc || (alpha == 1.0f && beta == 0.0f));

    uint32_t mb = 0u;
    do {
        const uint32_t r0 = mb * MR;
        const uint32_t rows = (r0 + MR <= m_total) ? MR : (m_total - r0);
        const float *ap_blk = ap_base + (size_t)mb * kc * MR;
        float *c_row = c_base + (size_t)r0 * ldc;
        const int fast_store = (rows == MR && allow_fast_store);

        uint32_t s = 0u;
        do {
            const uint32_t c0 = s * NR;
            const uint32_t cols = (c0 + NR <= nc) ? NR : (nc - c0);
            const svbool_t p_lo = svwhilelt_b32_u32(0u, cols);
            const svbool_t p_hi =
                (cols > TILE) ? svwhilelt_b32_u32(TILE, cols) : svpfalse_b();
            float *cd = c_row + c0;

            if (raw_acc && k_pass > 0) {
                if (rows == MR && cols == NR) {
                    for (uint32_t r = 0u; r < TILE; r++) {
                        svld1_hor_za32(0, r, all, cd + (size_t)r * ldc);
                        svld1_hor_za32(1, r, all, cd + (size_t)r * ldc + TILE);
                        svld1_hor_za32(2, r, all,
                                       cd + (size_t)(r + TILE) * ldc);
                        svld1_hor_za32(3, r, all,
                                       cd + (size_t)(r + TILE) * ldc + TILE);
                    }
                } else {
                    for (uint32_t r = 0u; r < rows && r < TILE; r++) {
                        svld1_hor_za32(0, r, p_lo, cd + (size_t)r * ldc);
                        if (cols > TILE) {
                            svld1_hor_za32(1, r, p_hi,
                                           cd + (size_t)r * ldc + TILE);
                        }
                    }
                    for (uint32_t r = TILE; r < rows; r++) {
                        svld1_hor_za32(2, r - TILE, p_lo, cd + (size_t)r * ldc);
                        if (cols > TILE) {
                            svld1_hor_za32(3, r - TILE, p_hi,
                                           cd + (size_t)r * ldc + TILE);
                        }
                    }
                }
            } else {
                svzero_za();
            }

            const float *ap = ap_blk;
            const float *bp = bp_base + (size_t)s * b_strip_str;
            uint32_t q = 0u;
            if (cols == NR) {
                for (; q + 4u <= kc; q += 4u) {
                    for (uint32_t u = 0u; u < 4u; u++) {
                        svfloat32_t a0 = svld1_f32(all, ap + u * MR);
                        svfloat32_t a1 = svld1_f32(all, ap + u * MR + TILE);
                        svfloat32_t b0 =
                            svld1_f32(all, bp + (size_t)u * b_row_str);
                        svfloat32_t b1 =
                            svld1_f32(all, bp + (size_t)u * b_row_str + TILE);
                        svmopa_za32_f32_m(0, all, all, a0, b0);
                        svmopa_za32_f32_m(1, all, all, a0, b1);
                        svmopa_za32_f32_m(2, all, all, a1, b0);
                        svmopa_za32_f32_m(3, all, all, a1, b1);
                    }
                    ap += 4u * MR;
                    bp += 4u * b_row_str;
                }
                for (; q < kc; q++) {
                    svfloat32_t a0 = svld1_f32(all, ap);
                    svfloat32_t a1 = svld1_f32(all, ap + TILE);
                    svfloat32_t b0 = svld1_f32(all, bp);
                    svfloat32_t b1 = svld1_f32(all, bp + TILE);
                    svmopa_za32_f32_m(0, all, all, a0, b0);
                    svmopa_za32_f32_m(1, all, all, a0, b1);
                    svmopa_za32_f32_m(2, all, all, a1, b0);
                    svmopa_za32_f32_m(3, all, all, a1, b1);
                    ap += MR;
                    bp += b_row_str;
                }
            } else {
                for (; q < kc; q++) {
                    svfloat32_t a0 = svld1_f32(all, ap);
                    svfloat32_t a1 = svld1_f32(all, ap + TILE);
                    svfloat32_t b0 = svld1_f32(p_lo, bp);
                    svfloat32_t b1 = svld1_f32(p_hi, bp + TILE);
                    svmopa_za32_f32_m(0, all, p_lo, a0, b0);
                    svmopa_za32_f32_m(1, all, p_hi, a0, b1);
                    svmopa_za32_f32_m(2, all, p_lo, a1, b0);
                    svmopa_za32_f32_m(3, all, p_hi, a1, b1);
                    ap += MR;
                    bp += b_row_str;
                }
            }

            if (fast_store && cols == NR) {
                for (uint32_t r = 0u; r < TILE; r++) {
                    svst1_hor_za32(0, r, all, cd + (size_t)r * ldc);
                    svst1_hor_za32(1, r, all, cd + (size_t)r * ldc + TILE);
                    svst1_hor_za32(2, r, all, cd + (size_t)(r + TILE) * ldc);
                    svst1_hor_za32(3, r, all,
                                   cd + (size_t)(r + TILE) * ldc + TILE);
                }
            } else if (raw_acc || (alpha == 1.0f && beta == 0.0f)) {
                for (uint32_t r = 0u; r < rows && r < TILE; r++) {
                    svst1_hor_za32(0, r, p_lo, cd + (size_t)r * ldc);
                    if (cols > TILE) {
                        svst1_hor_za32(1, r, p_hi, cd + (size_t)r * ldc + TILE);
                    }
                }
                for (uint32_t r = TILE; r < rows; r++) {
                    svst1_hor_za32(2, r - TILE, p_lo, cd + (size_t)r * ldc);
                    if (cols > TILE) {
                        svst1_hor_za32(3, r - TILE, p_hi,
                                       cd + (size_t)r * ldc + TILE);
                    }
                }
            } else if (beta == 0.0f) {
                const svfloat32_t va = svdup_n_f32(alpha);
                for (uint32_t r = 0u; r < rows && r < TILE; r++) {
                    svfloat32_t v0 =
                        svread_hor_za32_f32_m(svundef_f32(), p_lo, 0, r);
                    svst1_f32(p_lo, cd + (size_t)r * ldc,
                              svmul_f32_x(p_lo, v0, va));
                    if (cols > TILE) {
                        svfloat32_t v1 =
                            svread_hor_za32_f32_m(svundef_f32(), p_hi, 1, r);
                        svst1_f32(p_hi, cd + (size_t)r * ldc + TILE,
                                  svmul_f32_x(p_hi, v1, va));
                    }
                }
                for (uint32_t r = TILE; r < rows; r++) {
                    svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), p_lo,
                                                           2, r - TILE);
                    svst1_f32(p_lo, cd + (size_t)r * ldc,
                              svmul_f32_x(p_lo, v0, va));
                    if (cols > TILE) {
                        svfloat32_t v1 = svread_hor_za32_f32_m(
                            svundef_f32(), p_hi, 3, r - TILE);
                        svst1_f32(p_hi, cd + (size_t)r * ldc + TILE,
                                  svmul_f32_x(p_hi, v1, va));
                    }
                }
            } else {
                const svfloat32_t va = svdup_n_f32(alpha);
                const svfloat32_t vb = svdup_n_f32(beta);
                for (uint32_t r = 0u; r < rows && r < TILE; r++) {
                    float *cr = cd + (size_t)r * ldc;
                    svfloat32_t v0 =
                        svread_hor_za32_f32_m(svundef_f32(), p_lo, 0, r);
                    svfloat32_t o0 = svld1_f32(p_lo, cr);
                    svst1_f32(
                        p_lo, cr,
                        svmla_f32_x(p_lo, svmul_f32_x(p_lo, o0, vb), v0, va));
                    if (cols > TILE) {
                        svfloat32_t v1 =
                            svread_hor_za32_f32_m(svundef_f32(), p_hi, 1, r);
                        svfloat32_t o1 = svld1_f32(p_hi, cr + TILE);
                        svst1_f32(p_hi, cr + TILE,
                                  svmla_f32_x(p_hi, svmul_f32_x(p_hi, o1, vb),
                                              v1, va));
                    }
                }
                for (uint32_t r = TILE; r < rows; r++) {
                    float *cr = cd + (size_t)r * ldc;
                    svfloat32_t v0 = svread_hor_za32_f32_m(svundef_f32(), p_lo,
                                                           2, r - TILE);
                    svfloat32_t o0 = svld1_f32(p_lo, cr);
                    svst1_f32(
                        p_lo, cr,
                        svmla_f32_x(p_lo, svmul_f32_x(p_lo, o0, vb), v0, va));
                    if (cols > TILE) {
                        svfloat32_t v1 = svread_hor_za32_f32_m(
                            svundef_f32(), p_hi, 3, r - TILE);
                        svfloat32_t o1 = svld1_f32(p_hi, cr + TILE);
                        svst1_f32(p_hi, cr + TILE,
                                  svmla_f32_x(p_hi, svmul_f32_x(p_hi, o1, vb),
                                              v1, va));
                    }
                }
            }
        } while (++s < n_strips);
    } while (++mb < m_blocks);
}

// Normal-mode NEON packing for FP16 A -> k-paired [k_pairs, 2*32].
static void pack_a_f16(const uint16_t *a, size_t lda, uint32_t trans_a,
                       uint32_t m0, uint32_t rows, uint32_t k0, uint32_t kc,
                       uint16_t *out)
{
    const uint32_t MR = TENSOR_F16_MR;
    const uint32_t k_pairs = (kc + 1u) / 2u;
    if (trans_a != 0u) {
        for (uint32_t qp = 0u; qp < k_pairs; qp++) {
            const uint32_t q0 = k0 + 2u * qp;
            const uint32_t has1 = (2u * qp + 1u < kc);
            const uint16_t *s0 = a + (size_t)q0 * lda + m0;
            const uint16_t *s1 = has1 ? (a + (size_t)(q0 + 1u) * lda + m0) : NULL;
            uint16_t *dst = out + (size_t)qp * (2u * MR);
            uint32_t r = 0u;
            if (has1) {
                for (; r + 8u <= rows; r += 8u) {
                    uint16x8_t v0 = vld1q_u16(s0 + r);
                    uint16x8_t v1 = vld1q_u16(s1 + r);
                    vst1q_u16(dst + 2u * r, vzip1q_u16(v0, v1));
                    vst1q_u16(dst + 2u * r + 8u, vzip2q_u16(v0, v1));
                }
            }
            for (; r < rows; r++) {
                dst[2u * r] = s0[r];
                dst[2u * r + 1u] = has1 ? s1[r] : 0u;
            }
            for (; r < MR; r++) {
                dst[2u * r] = 0u;
                dst[2u * r + 1u] = 0u;
            }
        }
        return;
    }
    const uint32_t even_p = kc / 2u;
    for (uint32_t qp = 0u; qp < even_p; qp++) {
        uint16_t *dst = out + (size_t)qp * (2u * MR);
        const uint32_t q0 = k0 + 2u * qp;
        uint32_t r = 0u;
        for (; r < rows; r++) {
            const uint16_t *sr = a + (size_t)(m0 + r) * lda + q0;
            dst[2u * r] = sr[0];
            dst[2u * r + 1u] = sr[1];
        }
        for (; r < MR; r++) {
            dst[2u * r] = 0u;
            dst[2u * r + 1u] = 0u;
        }
    }
    if ((kc & 1u) != 0u) {
        uint16_t *dst = out + (size_t)even_p * (2u * MR);
        const uint32_t ql = k0 + kc - 1u;
        uint32_t r = 0u;
        for (; r < rows; r++) {
            dst[2u * r] = a[(size_t)(m0 + r) * lda + ql];
            dst[2u * r + 1u] = 0u;
        }
        for (; r < MR; r++) {
            dst[2u * r] = 0u;
            dst[2u * r + 1u] = 0u;
        }
    }
}

// Normal-mode NEON packing for FP16 B -> strips of k-paired [k_pairs, 2*32].
static void pack_b_f16(const uint16_t *b, size_t ldb, uint32_t trans_b,
                       uint32_t k0, uint32_t kc, uint32_t n0, uint32_t nc,
                       uint16_t *out)
{
    const uint32_t NR = TENSOR_F16_NR;
    const uint32_t k_pairs = (kc + 1u) / 2u;
    const uint32_t n_strips = (nc + NR - 1u) / NR;
    for (uint32_t s = 0u; s < n_strips; s++) {
        const uint32_t c0 = n0 + s * NR;
        const uint32_t cols = (s * NR + NR <= nc) ? NR : (nc - s * NR);
        uint16_t *sp = out + (size_t)s * k_pairs * (2u * NR);
        if (trans_b == 0u) {
            for (uint32_t qp = 0u; qp < k_pairs; qp++) {
                const uint32_t q0 = k0 + 2u * qp;
                const uint32_t has1 = (2u * qp + 1u < kc);
                const uint16_t *s0 = b + (size_t)q0 * ldb + c0;
                const uint16_t *s1 =
                    has1 ? (b + (size_t)(q0 + 1u) * ldb + c0) : NULL;
                uint16_t *dst = sp + (size_t)qp * (2u * NR);
                uint32_t c = 0u;
                if (has1) {
                    for (; c + 8u <= cols; c += 8u) {
                        uint16x8_t v0 = vld1q_u16(s0 + c);
                        uint16x8_t v1 = vld1q_u16(s1 + c);
                        vst1q_u16(dst + 2u * c, vzip1q_u16(v0, v1));
                        vst1q_u16(dst + 2u * c + 8u, vzip2q_u16(v0, v1));
                    }
                }
                for (; c < cols; c++) {
                    dst[2u * c] = s0[c];
                    dst[2u * c + 1u] = has1 ? s1[c] : 0u;
                }
                for (; c < NR; c++) {
                    dst[2u * c] = 0u;
                    dst[2u * c + 1u] = 0u;
                }
            }
        } else {
            const uint32_t even_p = kc / 2u;
            for (uint32_t qp = 0u; qp < even_p; qp++) {
                uint16_t *dst = sp + (size_t)qp * (2u * NR);
                const uint32_t q0 = k0 + 2u * qp;
                uint32_t c = 0u;
                for (; c < cols; c++) {
                    const uint16_t *sr = b + (size_t)(c0 + c) * ldb + q0;
                    dst[2u * c] = sr[0];
                    dst[2u * c + 1u] = sr[1];
                }
                for (; c < NR; c++) {
                    dst[2u * c] = 0u;
                    dst[2u * c + 1u] = 0u;
                }
            }
            if ((kc & 1u) != 0u) {
                uint16_t *dst = sp + (size_t)even_p * (2u * NR);
                const uint32_t ql = k0 + kc - 1u;
                uint32_t c = 0u;
                for (; c < cols; c++) {
                    dst[2u * c] = b[(size_t)(c0 + c) * ldb + ql];
                    dst[2u * c + 1u] = 0u;
                }
                for (; c < NR; c++) {
                    dst[2u * c] = 0u;
                    dst[2u * c + 1u] = 0u;
                }
            }
        }
    }
}

// Streaming-mode SME2 widening FP16->FP32 FMOPA accumulating strictly in
// float32 into c_acc [rows, nc_ld].
__arm_locally_streaming __arm_new("za") static void
sme_f16_row_strips_acc(const uint16_t *ap_base, const uint16_t *bp_base,
                       float *c_acc, size_t acc_ld, uint32_t rows, uint32_t nc,
                       uint32_t k_pairs, int k_pass)
{
    const svbool_t all16 = svptrue_b16();
    const uint32_t TILE = TENSOR_F16_TILE;
    const uint32_t MR = TENSOR_F16_MR;
    const uint32_t NR = TENSOR_F16_NR;
    const uint32_t n_strips = (nc + NR - 1u) / NR;

    uint32_t s = 0u;
    do {
        const uint32_t c0 = s * NR;
        const uint32_t cols = (c0 + NR <= nc) ? NR : (nc - c0);
        const svbool_t p_lo = svwhilelt_b32_u32(0u, cols);
        const svbool_t p_hi =
            (cols > TILE) ? svwhilelt_b32_u32(TILE, cols) : svpfalse_b();
        float *cd = c_acc + c0;

        if (k_pass > 0) {
            for (uint32_t r = 0u; r < rows && r < TILE; r++) {
                svld1_hor_za32(0, r, p_lo, cd + (size_t)r * acc_ld);
                if (cols > TILE) {
                    svld1_hor_za32(1, r, p_hi, cd + (size_t)r * acc_ld + TILE);
                }
            }
            for (uint32_t r = TILE; r < rows; r++) {
                svld1_hor_za32(2, r - TILE, p_lo, cd + (size_t)r * acc_ld);
                if (cols > TILE) {
                    svld1_hor_za32(3, r - TILE, p_hi,
                                   cd + (size_t)r * acc_ld + TILE);
                }
            }
        } else {
            svzero_za();
        }

        const uint16_t *ap = ap_base;
        const uint16_t *bp = bp_base + (size_t)s * k_pairs * (2u * NR);
        uint32_t q = 0u;
        for (; q + 4u <= k_pairs; q += 4u) {
            for (uint32_t u = 0u; u < 4u; u++) {
                svfloat16_t a0 = svreinterpret_f16_u16(
                    svld1_u16(all16, ap + u * (2u * MR)));
                svfloat16_t a1 = svreinterpret_f16_u16(
                    svld1_u16(all16, ap + u * (2u * MR) + 2u * TILE));
                svfloat16_t b0 = svreinterpret_f16_u16(
                    svld1_u16(all16, bp + u * (2u * NR)));
                svfloat16_t b1 = svreinterpret_f16_u16(
                    svld1_u16(all16, bp + u * (2u * NR) + 2u * TILE));
                svmopa_za32_f16_m(0, all16, all16, a0, b0);
                svmopa_za32_f16_m(1, all16, all16, a0, b1);
                svmopa_za32_f16_m(2, all16, all16, a1, b0);
                svmopa_za32_f16_m(3, all16, all16, a1, b1);
            }
            ap += 4u * (2u * MR);
            bp += 4u * (2u * NR);
        }
        for (; q < k_pairs; q++) {
            svfloat16_t a0 = svreinterpret_f16_u16(svld1_u16(all16, ap));
            svfloat16_t a1 =
                svreinterpret_f16_u16(svld1_u16(all16, ap + 2u * TILE));
            svfloat16_t b0 = svreinterpret_f16_u16(svld1_u16(all16, bp));
            svfloat16_t b1 =
                svreinterpret_f16_u16(svld1_u16(all16, bp + 2u * TILE));
            svmopa_za32_f16_m(0, all16, all16, a0, b0);
            svmopa_za32_f16_m(1, all16, all16, a0, b1);
            svmopa_za32_f16_m(2, all16, all16, a1, b0);
            svmopa_za32_f16_m(3, all16, all16, a1, b1);
            ap += 2u * MR;
            bp += 2u * NR;
        }

        for (uint32_t r = 0u; r < rows && r < TILE; r++) {
            svst1_hor_za32(0, r, p_lo, cd + (size_t)r * acc_ld);
            if (cols > TILE) {
                svst1_hor_za32(1, r, p_hi, cd + (size_t)r * acc_ld + TILE);
            }
        }
        for (uint32_t r = TILE; r < rows; r++) {
            svst1_hor_za32(2, r - TILE, p_lo, cd + (size_t)r * acc_ld);
            if (cols > TILE) {
                svst1_hor_za32(3, r - TILE, p_hi,
                               cd + (size_t)r * acc_ld + TILE);
            }
        }
    } while (++s < n_strips);
}

// Normal-mode NEON packing for FP64 A (rows <= 16, kc) -> [kc, 16].
static void pack_a_f64(const double *a, size_t lda, uint32_t trans_a,
                       uint32_t m0, uint32_t rows, uint32_t k0, uint32_t kc,
                       double *out)
{
    const uint32_t MR = TENSOR_F64_MR;
    if (trans_a != 0u) {
        for (uint32_t q = 0u; q < kc; q++) {
            const double *src = a + (size_t)(k0 + q) * lda + m0;
            double *dst = out + (size_t)q * MR;
            uint32_t r = 0u;
            for (; r + 2u <= rows; r += 2u) {
                vst1q_f64(dst + r, vld1q_f64(src + r));
            }
            for (; r < rows; r++) {
                dst[r] = src[r];
            }
            for (; r < MR; r++) {
                dst[r] = 0.0;
            }
        }
        return;
    }
    uint32_t q = 0u;
    for (; q + 8u <= kc; q += 8u) {
        double *dst = out + (size_t)q * MR;
        uint32_t r = 0u;
        for (; r + 2u <= rows; r += 2u) {
            const double *s0 = a + (size_t)(m0 + r) * lda + (k0 + q);
            const double *s1 = a + (size_t)(m0 + r + 1u) * lda + (k0 + q);
            float64x2_t a0 = vld1q_f64(s0 + 0u), b0 = vld1q_f64(s1 + 0u);
            float64x2_t a1 = vld1q_f64(s0 + 2u), b1 = vld1q_f64(s1 + 2u);
            float64x2_t a2 = vld1q_f64(s0 + 4u), b2 = vld1q_f64(s1 + 4u);
            float64x2_t a3 = vld1q_f64(s0 + 6u), b3 = vld1q_f64(s1 + 6u);
            vst1q_f64(dst + 0u * MR + r, vtrn1q_f64(a0, b0));
            vst1q_f64(dst + 1u * MR + r, vtrn2q_f64(a0, b0));
            vst1q_f64(dst + 2u * MR + r, vtrn1q_f64(a1, b1));
            vst1q_f64(dst + 3u * MR + r, vtrn2q_f64(a1, b1));
            vst1q_f64(dst + 4u * MR + r, vtrn1q_f64(a2, b2));
            vst1q_f64(dst + 5u * MR + r, vtrn2q_f64(a2, b2));
            vst1q_f64(dst + 6u * MR + r, vtrn1q_f64(a3, b3));
            vst1q_f64(dst + 7u * MR + r, vtrn2q_f64(a3, b3));
        }
        for (; r < rows; r++) {
            const double *sr = a + (size_t)(m0 + r) * lda + (k0 + q);
            for (uint32_t u = 0u; u < 8u; u++) {
                dst[u * MR + r] = sr[u];
            }
        }
        for (; r < MR; r++) {
            for (uint32_t u = 0u; u < 8u; u++) {
                dst[u * MR + r] = 0.0;
            }
        }
    }
    for (; q + 2u <= kc; q += 2u) {
        double *dst = out + (size_t)q * MR;
        uint32_t r = 0u;
        for (; r + 2u <= rows; r += 2u) {
            float64x2_t v0 = vld1q_f64(a + (size_t)(m0 + r) * lda + (k0 + q));
            float64x2_t v1 =
                vld1q_f64(a + (size_t)(m0 + r + 1u) * lda + (k0 + q));
            vst1q_f64(dst + r, vtrn1q_f64(v0, v1));
            vst1q_f64(dst + MR + r, vtrn2q_f64(v0, v1));
        }
        for (; r < rows; r++) {
            const double *sr = a + (size_t)(m0 + r) * lda + (k0 + q);
            dst[r] = sr[0];
            dst[MR + r] = sr[1];
        }
        for (; r < MR; r++) {
            dst[r] = 0.0;
            dst[MR + r] = 0.0;
        }
    }
    for (; q < kc; q++) {
        double *dst = out + (size_t)q * MR;
        uint32_t r = 0u;
        for (; r < rows; r++) {
            dst[r] = a[(size_t)(m0 + r) * lda + (k0 + q)];
        }
        for (; r < MR; r++) {
            dst[r] = 0.0;
        }
    }
}

// Normal-mode NEON packing for FP64 B panel (kc, nc) -> strips of NR=32.
static void pack_b_f64(const double *b, size_t ldb, uint32_t trans_b,
                       uint32_t k0, uint32_t kc, uint32_t n0, uint32_t nc,
                       double *out)
{
    const uint32_t NR = TENSOR_F64_NR;
    const uint32_t n_strips = (nc + NR - 1u) / NR;
    for (uint32_t s = 0u; s < n_strips; s++) {
        const uint32_t c0 = n0 + s * NR;
        const uint32_t cols = (s * NR + NR <= nc) ? NR : (nc - s * NR);
        double *sp = out + (size_t)s * kc * NR;
        if (trans_b == 0u) {
            for (uint32_t q = 0u; q < kc; q++) {
                const double *src = b + (size_t)(k0 + q) * ldb + c0;
                double *dst = sp + (size_t)q * NR;
                uint32_t c = 0u;
                for (; c + 8u <= cols; c += 8u) {
                    vst1q_f64(dst + c + 0u, vld1q_f64(src + c + 0u));
                    vst1q_f64(dst + c + 2u, vld1q_f64(src + c + 2u));
                    vst1q_f64(dst + c + 4u, vld1q_f64(src + c + 4u));
                    vst1q_f64(dst + c + 6u, vld1q_f64(src + c + 6u));
                }
                for (; c + 2u <= cols; c += 2u) {
                    vst1q_f64(dst + c, vld1q_f64(src + c));
                }
                for (; c < cols; c++) {
                    dst[c] = src[c];
                }
                for (; c < NR; c++) {
                    dst[c] = 0.0;
                }
            }
        } else {
            uint32_t q = 0u;
            for (; q + 2u <= kc; q += 2u) {
                double *dst = sp + (size_t)q * NR;
                uint32_t c = 0u;
                for (; c + 2u <= cols; c += 2u) {
                    float64x2_t v0 =
                        vld1q_f64(b + (size_t)(c0 + c) * ldb + (k0 + q));
                    float64x2_t v1 =
                        vld1q_f64(b + (size_t)(c0 + c + 1u) * ldb + (k0 + q));
                    vst1q_f64(dst + c, vtrn1q_f64(v0, v1));
                    vst1q_f64(dst + NR + c, vtrn2q_f64(v0, v1));
                }
                for (; c < cols; c++) {
                    const double *sr = b + (size_t)(c0 + c) * ldb + (k0 + q);
                    dst[c] = sr[0];
                    dst[NR + c] = sr[1];
                }
                for (; c < NR; c++) {
                    dst[c] = 0.0;
                    dst[NR + c] = 0.0;
                }
            }
            for (; q < kc; q++) {
                double *dst = sp + (size_t)q * NR;
                uint32_t c = 0u;
                for (; c < cols; c++) {
                    dst[c] = b[(size_t)(c0 + c) * ldb + (k0 + q)];
                }
                for (; c < NR; c++) {
                    dst[c] = 0.0;
                }
            }
        }
    }
}

// Streaming-mode SME2 FP64 8-tile 2x4 (MR=16, NR=32) FMOPA.D microkernel across
// m_blocks contiguous 16-row packed A blocks and all column strips of B.
__arm_locally_streaming __arm_new("za") static void
sme_f64_row_strips(const double *ap_base, const double *bp_base,
                   size_t b_row_str, size_t b_strip_str, double *c_base,
                   size_t ldc, uint32_t m_total, uint32_t m_blocks, uint32_t nc,
                   uint32_t kc, double alpha, double beta, int raw_acc,
                   int k_pass)
{
    const svbool_t all = svptrue_b64();
    const uint32_t TILE = TENSOR_F64_TILE;
    const uint32_t MR = TENSOR_F64_MR;
    const uint32_t NR = TENSOR_F64_NR;
    const uint32_t n_strips = (nc + NR - 1u) / NR;
    const int allow_fast_store = (raw_acc || (alpha == 1.0 && beta == 0.0));

    uint32_t mb = 0u;
    do {
        const uint32_t r0 = mb * MR;
        const uint32_t rows = (r0 + MR <= m_total) ? MR : (m_total - r0);
        const double *ap_blk = ap_base + (size_t)mb * kc * MR;
        double *c_row = c_base + (size_t)r0 * ldc;
        const int fast_store = (rows == MR && allow_fast_store);

        uint32_t s = 0u;
        do {
            const uint32_t c0 = s * NR;
            const uint32_t cols = (c0 + NR <= nc) ? NR : (nc - c0);
            const svbool_t p0 = svwhilelt_b64_u32(0u, cols);
            const svbool_t p1 =
                (cols > 1u * TILE) ? svwhilelt_b64_u32(1u * TILE, cols)
                                   : svpfalse_b();
            const svbool_t p2 =
                (cols > 2u * TILE) ? svwhilelt_b64_u32(2u * TILE, cols)
                                   : svpfalse_b();
            const svbool_t p3 =
                (cols > 3u * TILE) ? svwhilelt_b64_u32(3u * TILE, cols)
                                   : svpfalse_b();
            double *cd = c_row + c0;

            if (raw_acc && k_pass > 0) {
                if (rows == MR && cols == NR) {
                    for (uint32_t r = 0u; r < TILE; r++) {
                        double *cr0 = cd + (size_t)r * ldc;
                        double *cr1 = cd + (size_t)(r + TILE) * ldc;
                        svld1_hor_za64(0, r, all, cr0);
                        svld1_hor_za64(1, r, all, cr0 + TILE);
                        svld1_hor_za64(2, r, all, cr0 + 2u * TILE);
                        svld1_hor_za64(3, r, all, cr0 + 3u * TILE);
                        svld1_hor_za64(4, r, all, cr1);
                        svld1_hor_za64(5, r, all, cr1 + TILE);
                        svld1_hor_za64(6, r, all, cr1 + 2u * TILE);
                        svld1_hor_za64(7, r, all, cr1 + 3u * TILE);
                    }
                } else {
                    for (uint32_t r = 0u; r < rows && r < TILE; r++) {
                        double *cr = cd + (size_t)r * ldc;
                        svld1_hor_za64(0, r, p0, cr);
                        if (cols > TILE) {
                            svld1_hor_za64(1, r, p1, cr + TILE);
                        }
                        if (cols > 2u * TILE) {
                            svld1_hor_za64(2, r, p2, cr + 2u * TILE);
                        }
                        if (cols > 3u * TILE) {
                            svld1_hor_za64(3, r, p3, cr + 3u * TILE);
                        }
                    }
                    for (uint32_t r = TILE; r < rows; r++) {
                        double *cr = cd + (size_t)r * ldc;
                        svld1_hor_za64(4, r - TILE, p0, cr);
                        if (cols > TILE) {
                            svld1_hor_za64(5, r - TILE, p1, cr + TILE);
                        }
                        if (cols > 2u * TILE) {
                            svld1_hor_za64(6, r - TILE, p2, cr + 2u * TILE);
                        }
                        if (cols > 3u * TILE) {
                            svld1_hor_za64(7, r - TILE, p3, cr + 3u * TILE);
                        }
                    }
                }
            } else {
                svzero_za();
            }

            const double *ap = ap_blk;
            const double *bp = bp_base + (size_t)s * b_strip_str;
            uint32_t q = 0u;
            if (cols == NR) {
                for (; q + 4u <= kc; q += 4u) {
                    for (uint32_t u = 0u; u < 4u; u++) {
                        svfloat64_t a0 = svld1_f64(all, ap + u * MR);
                        svfloat64_t a1 = svld1_f64(all, ap + u * MR + TILE);
                        const double *bpu = bp + (size_t)u * b_row_str;
                        svfloat64_t b0 = svld1_f64(all, bpu);
                        svfloat64_t b1 = svld1_f64(all, bpu + TILE);
                        svfloat64_t b2 = svld1_f64(all, bpu + 2u * TILE);
                        svfloat64_t b3 = svld1_f64(all, bpu + 3u * TILE);
                        svmopa_za64_f64_m(0, all, all, a0, b0);
                        svmopa_za64_f64_m(1, all, all, a0, b1);
                        svmopa_za64_f64_m(2, all, all, a0, b2);
                        svmopa_za64_f64_m(3, all, all, a0, b3);
                        svmopa_za64_f64_m(4, all, all, a1, b0);
                        svmopa_za64_f64_m(5, all, all, a1, b1);
                        svmopa_za64_f64_m(6, all, all, a1, b2);
                        svmopa_za64_f64_m(7, all, all, a1, b3);
                    }
                    ap += 4u * MR;
                    bp += 4u * b_row_str;
                }
                for (; q < kc; q++) {
                    svfloat64_t a0 = svld1_f64(all, ap);
                    svfloat64_t a1 = svld1_f64(all, ap + TILE);
                    svfloat64_t b0 = svld1_f64(all, bp);
                    svfloat64_t b1 = svld1_f64(all, bp + TILE);
                    svfloat64_t b2 = svld1_f64(all, bp + 2u * TILE);
                    svfloat64_t b3 = svld1_f64(all, bp + 3u * TILE);
                    svmopa_za64_f64_m(0, all, all, a0, b0);
                    svmopa_za64_f64_m(1, all, all, a0, b1);
                    svmopa_za64_f64_m(2, all, all, a0, b2);
                    svmopa_za64_f64_m(3, all, all, a0, b3);
                    svmopa_za64_f64_m(4, all, all, a1, b0);
                    svmopa_za64_f64_m(5, all, all, a1, b1);
                    svmopa_za64_f64_m(6, all, all, a1, b2);
                    svmopa_za64_f64_m(7, all, all, a1, b3);
                    ap += MR;
                    bp += b_row_str;
                }
            } else {
                for (; q < kc; q++) {
                    svfloat64_t a0 = svld1_f64(all, ap);
                    svfloat64_t a1 = svld1_f64(all, ap + TILE);
                    svfloat64_t b0 = svld1_f64(p0, bp);
                    svfloat64_t b1 = svld1_f64(p1, bp + TILE);
                    svfloat64_t b2 = svld1_f64(p2, bp + 2u * TILE);
                    svfloat64_t b3 = svld1_f64(p3, bp + 3u * TILE);
                    svmopa_za64_f64_m(0, all, p0, a0, b0);
                    svmopa_za64_f64_m(1, all, p1, a0, b1);
                    svmopa_za64_f64_m(2, all, p2, a0, b2);
                    svmopa_za64_f64_m(3, all, p3, a0, b3);
                    svmopa_za64_f64_m(4, all, p0, a1, b0);
                    svmopa_za64_f64_m(5, all, p1, a1, b1);
                    svmopa_za64_f64_m(6, all, p2, a1, b2);
                    svmopa_za64_f64_m(7, all, p3, a1, b3);
                    ap += MR;
                    bp += b_row_str;
                }
            }

            if (fast_store && cols == NR) {
                for (uint32_t r = 0u; r < TILE; r++) {
                    double *cr0 = cd + (size_t)r * ldc;
                    double *cr1 = cd + (size_t)(r + TILE) * ldc;
                    svst1_hor_za64(0, r, all, cr0);
                    svst1_hor_za64(1, r, all, cr0 + TILE);
                    svst1_hor_za64(2, r, all, cr0 + 2u * TILE);
                    svst1_hor_za64(3, r, all, cr0 + 3u * TILE);
                    svst1_hor_za64(4, r, all, cr1);
                    svst1_hor_za64(5, r, all, cr1 + TILE);
                    svst1_hor_za64(6, r, all, cr1 + 2u * TILE);
                    svst1_hor_za64(7, r, all, cr1 + 3u * TILE);
                }
            } else if (raw_acc || (alpha == 1.0 && beta == 0.0)) {
            for (uint32_t r = 0u; r < rows && r < TILE; r++) {
                double *cr = cd + (size_t)r * ldc;
                svst1_hor_za64(0, r, p0, cr);
                if (cols > TILE) {
                    svst1_hor_za64(1, r, p1, cr + TILE);
                }
                if (cols > 2u * TILE) {
                    svst1_hor_za64(2, r, p2, cr + 2u * TILE);
                }
                if (cols > 3u * TILE) {
                    svst1_hor_za64(3, r, p3, cr + 3u * TILE);
                }
            }
            for (uint32_t r = TILE; r < rows; r++) {
                double *cr = cd + (size_t)r * ldc;
                svst1_hor_za64(4, r - TILE, p0, cr);
                if (cols > TILE) {
                    svst1_hor_za64(5, r - TILE, p1, cr + TILE);
                }
                if (cols > 2u * TILE) {
                    svst1_hor_za64(6, r - TILE, p2, cr + 2u * TILE);
                }
                if (cols > 3u * TILE) {
                    svst1_hor_za64(7, r - TILE, p3, cr + 3u * TILE);
                }
            }
        } else if (beta == 0.0) {
            const svfloat64_t va = svdup_n_f64(alpha);
            for (uint32_t r = 0u; r < rows && r < TILE; r++) {
                double *cr = cd + (size_t)r * ldc;
                svst1_f64(
                    p0, cr,
                    svmul_f64_x(
                        p0, svread_hor_za64_f64_m(svundef_f64(), p0, 0, r), va));
                if (cols > TILE) {
                    svst1_f64(
                        p1, cr + TILE,
                        svmul_f64_x(
                            p1, svread_hor_za64_f64_m(svundef_f64(), p1, 1, r),
                            va));
                }
                if (cols > 2u * TILE) {
                    svst1_f64(
                        p2, cr + 2u * TILE,
                        svmul_f64_x(
                            p2, svread_hor_za64_f64_m(svundef_f64(), p2, 2, r),
                            va));
                }
                if (cols > 3u * TILE) {
                    svst1_f64(
                        p3, cr + 3u * TILE,
                        svmul_f64_x(
                            p3, svread_hor_za64_f64_m(svundef_f64(), p3, 3, r),
                            va));
                }
            }
            for (uint32_t r = TILE; r < rows; r++) {
                double *cr = cd + (size_t)r * ldc;
                uint32_t rr = r - TILE;
                svst1_f64(
                    p0, cr,
                    svmul_f64_x(
                        p0, svread_hor_za64_f64_m(svundef_f64(), p0, 4, rr),
                        va));
                if (cols > TILE) {
                    svst1_f64(
                        p1, cr + TILE,
                        svmul_f64_x(
                            p1, svread_hor_za64_f64_m(svundef_f64(), p1, 5, rr),
                            va));
                }
                if (cols > 2u * TILE) {
                    svst1_f64(
                        p2, cr + 2u * TILE,
                        svmul_f64_x(
                            p2, svread_hor_za64_f64_m(svundef_f64(), p2, 6, rr),
                            va));
                }
                if (cols > 3u * TILE) {
                    svst1_f64(
                        p3, cr + 3u * TILE,
                        svmul_f64_x(
                            p3, svread_hor_za64_f64_m(svundef_f64(), p3, 7, rr),
                            va));
                }
            }
        } else {
            const svfloat64_t va = svdup_n_f64(alpha);
            const svfloat64_t vb = svdup_n_f64(beta);
            for (uint32_t r = 0u; r < rows && r < TILE; r++) {
                double *cr = cd + (size_t)r * ldc;
                svfloat64_t v0 = svread_hor_za64_f64_m(svundef_f64(), p0, 0, r);
                svst1_f64(p0, cr,
                          svmla_f64_x(
                              p0, svmul_f64_x(p0, svld1_f64(p0, cr), vb), v0,
                              va));
                if (cols > TILE) {
                    svfloat64_t v1 =
                        svread_hor_za64_f64_m(svundef_f64(), p1, 1, r);
                    svst1_f64(
                        p1, cr + TILE,
                        svmla_f64_x(
                            p1, svmul_f64_x(p1, svld1_f64(p1, cr + TILE), vb),
                            v1, va));
                }
                if (cols > 2u * TILE) {
                    svfloat64_t v2 =
                        svread_hor_za64_f64_m(svundef_f64(), p2, 2, r);
                    svst1_f64(
                        p2, cr + 2u * TILE,
                        svmla_f64_x(
                            p2,
                            svmul_f64_x(p2, svld1_f64(p2, cr + 2u * TILE), vb),
                            v2, va));
                }
                if (cols > 3u * TILE) {
                    svfloat64_t v3 =
                        svread_hor_za64_f64_m(svundef_f64(), p3, 3, r);
                    svst1_f64(
                        p3, cr + 3u * TILE,
                        svmla_f64_x(
                            p3,
                            svmul_f64_x(p3, svld1_f64(p3, cr + 3u * TILE), vb),
                            v3, va));
                }
            }
            for (uint32_t r = TILE; r < rows; r++) {
                double *cr = cd + (size_t)r * ldc;
                uint32_t rr = r - TILE;
                svfloat64_t v0 =
                    svread_hor_za64_f64_m(svundef_f64(), p0, 4, rr);
                svst1_f64(p0, cr,
                          svmla_f64_x(
                              p0, svmul_f64_x(p0, svld1_f64(p0, cr), vb), v0,
                              va));
                if (cols > TILE) {
                    svfloat64_t v1 =
                        svread_hor_za64_f64_m(svundef_f64(), p1, 5, rr);
                    svst1_f64(
                        p1, cr + TILE,
                        svmla_f64_x(
                            p1, svmul_f64_x(p1, svld1_f64(p1, cr + TILE), vb),
                            v1, va));
                }
                if (cols > 2u * TILE) {
                    svfloat64_t v2 =
                        svread_hor_za64_f64_m(svundef_f64(), p2, 6, rr);
                    svst1_f64(
                        p2, cr + 2u * TILE,
                        svmla_f64_x(
                            p2,
                            svmul_f64_x(p2, svld1_f64(p2, cr + 2u * TILE), vb),
                            v2, va));
                }
                if (cols > 3u * TILE) {
                    svfloat64_t v3 =
                        svread_hor_za64_f64_m(svundef_f64(), p3, 7, rr);
                    svst1_f64(
                        p3, cr + 3u * TILE,
                        svmla_f64_x(
                            p3,
                            svmul_f64_x(p3, svld1_f64(p3, cr + 3u * TILE), vb),
                            v3, va));
                }
                }
            }
        } while (++s < n_strips);
    } while (++mb < m_blocks);
}

// ---------------------------------------------------------------------------
// Single-Matrix GEMM Drivers (SME2 + NEON Fallback) for Batched Workers
// ---------------------------------------------------------------------------

static void gemm_one_f32_neon(uint32_t m_start, uint32_t m_end, uint32_t n,
                              uint32_t k, uint32_t ta, uint32_t tb,
                              const float *a, size_t lda, const float *b,
                              size_t ldb, float *c, size_t ldc, float alpha,
                              float beta)
{
    for (uint32_t i = m_start; i < m_end; i++) {
        float *ci = c + (size_t)i * ldc;
        for (uint32_t j = 0u; j < n; j++) {
            float sum = 0.0f;
            for (uint32_t p = 0u; p < k; p++) {
                float av =
                    ta ? a[(size_t)p * lda + i] : a[(size_t)i * lda + p];
                float bv =
                    tb ? b[(size_t)j * ldb + p] : b[(size_t)p * ldb + j];
                sum = fmaf(av, bv, sum);
            }
            ci[j] = (beta == 0.0f) ? (alpha * sum) : fmaf(alpha, sum, beta * ci[j]);
        }
    }
}

static void gemm_one_f32_sme(uint32_t m_start, uint32_t m_end, uint32_t n,
                             uint32_t k, uint32_t ta, uint32_t tb,
                             const float *a, size_t lda, const float *b,
                             size_t ldb, float *c, size_t ldc, float alpha,
                             float beta, float *a_buf, uint32_t a_blks,
                             float *b_buf, float *acc_buf)
{
    const uint32_t MR = TENSOR_F32_MR;
    const uint32_t NR = TENSOR_F32_NR;
    const uint32_t KC = TENSOR_F32_KC;
    const uint32_t NC = TENSOR_F32_NC;
    const int multi_k = (k > KC);
    const int direct_b =
        (tb == 0u && (ldb < 512u || (m_end - m_start) <= 128u));
    const uint32_t m_step = (a_blks > 0u ? a_blks : 1u) * MR;

    if (!multi_k) {
        for (uint32_t n0 = 0u; n0 < n; n0 += NC) {
            const uint32_t nc = (n0 + NC <= n) ? NC : (n - n0);
            const float *bp_use;
            size_t b_rstr, b_sstr;
            if (direct_b) {
                bp_use = b + n0;
                b_rstr = ldb;
                b_sstr = NR;
            } else {
                pack_b_f32(b, ldb, tb, 0u, k, n0, nc, b_buf);
                bp_use = b_buf;
                b_rstr = NR;
                b_sstr = (size_t)k * NR;
            }
            for (uint32_t m0 = m_start; m0 < m_end; m0 += m_step) {
                const uint32_t m_chunk =
                    (m0 + m_step <= m_end) ? m_step : (m_end - m0);
                const uint32_t nblks = (m_chunk + MR - 1u) / MR;
                for (uint32_t mb = 0u; mb < nblks; mb++) {
                    const uint32_t mr0 = m0 + mb * MR;
                    const uint32_t rows =
                        (mr0 + MR <= m_end) ? MR : (m_end - mr0);
                    pack_a_f32(a, lda, ta, mr0, rows, 0u, k,
                               a_buf + (size_t)mb * k * MR);
                }
                sme_f32_row_strips(a_buf, bp_use, b_rstr, b_sstr,
                                   c + (size_t)m0 * ldc + n0, ldc, m_chunk,
                                   nblks, nc, k, alpha, beta, 0, 0);
            }
        }
        return;
    }

    // Multi-pass k: accumulate raw A*B into L1-resident MR x nc acc_buf per
    // (n0, m0) tile when alpha != 1 or beta != 0, or directly into C when
    // alpha == 1 && beta == 0.
    const int direct_c = (alpha == 1.0f && beta == 0.0f);
    if (direct_c) {
        for (uint32_t k0 = 0u; k0 < k; k0 += KC) {
            const uint32_t kc = (k0 + KC <= k) ? KC : (k - k0);
            const int kp = k0 > 0u ? 1 : 0;
            for (uint32_t n0 = 0u; n0 < n; n0 += NC) {
                const uint32_t nc = (n0 + NC <= n) ? NC : (n - n0);
                const float *bp_use;
                size_t b_rstr, b_sstr;
                if (direct_b) {
                    bp_use = b + (size_t)k0 * ldb + n0;
                    b_rstr = ldb;
                    b_sstr = NR;
                } else {
                    pack_b_f32(b, ldb, tb, k0, kc, n0, nc, b_buf);
                    bp_use = b_buf;
                    b_rstr = NR;
                    b_sstr = (size_t)kc * NR;
                }
                for (uint32_t m0 = m_start; m0 < m_end; m0 += m_step) {
                    const uint32_t m_chunk =
                        (m0 + m_step <= m_end) ? m_step : (m_end - m0);
                    const uint32_t nblks = (m_chunk + MR - 1u) / MR;
                    for (uint32_t mb = 0u; mb < nblks; mb++) {
                        const uint32_t mr0 = m0 + mb * MR;
                        const uint32_t rows =
                            (mr0 + MR <= m_end) ? MR : (m_end - mr0);
                        pack_a_f32(a, lda, ta, mr0, rows, k0, kc,
                                   a_buf + (size_t)mb * kc * MR);
                    }
                    sme_f32_row_strips(a_buf, bp_use, b_rstr, b_sstr,
                                       c + (size_t)m0 * ldc + n0, ldc, m_chunk,
                                       nblks, nc, kc, 1.0f, 0.0f, 1, kp);
                }
            }
        }
        return;
    }

    for (uint32_t n0 = 0u; n0 < n; n0 += NC) {
        const uint32_t nc = (n0 + NC <= n) ? NC : (n - n0);
        for (uint32_t m0 = m_start; m0 < m_end; m0 += MR) {
            const uint32_t rows = (m0 + MR <= m_end) ? MR : (m_end - m0);
            for (uint32_t k0 = 0u; k0 < k; k0 += KC) {
                const uint32_t kc = (k0 + KC <= k) ? KC : (k - k0);
                const float *bp_use;
                size_t b_rstr, b_sstr;
                if (direct_b) {
                    bp_use = b + (size_t)k0 * ldb + n0;
                    b_rstr = ldb;
                    b_sstr = NR;
                } else {
                    pack_b_f32(b, ldb, tb, k0, kc, n0, nc, b_buf);
                    bp_use = b_buf;
                    b_rstr = NR;
                    b_sstr = (size_t)kc * NR;
                }
                pack_a_f32(a, lda, ta, m0, rows, k0, kc, a_buf);
                sme_f32_row_strips(a_buf, bp_use, b_rstr, b_sstr, acc_buf, nc,
                                   rows, 1u, nc, kc, 1.0f, 0.0f, 1,
                                   k0 > 0u ? 1 : 0);
            }
            for (uint32_t r = 0u; r < rows; r++) {
                const float *ar = acc_buf + (size_t)r * nc;
                float *cr = c + (size_t)(m0 + r) * ldc + n0;
                if (beta == 0.0f) {
                    uint32_t j = 0u;
                    float32x4_t va = vdupq_n_f32(alpha);
                    for (; j + 4u <= nc; j += 4u) {
                        vst1q_f32(cr + j, vmulq_f32(vld1q_f32(ar + j), va));
                    }
                    for (; j < nc; j++) {
                        cr[j] = alpha * ar[j];
                    }
                } else {
                    uint32_t j = 0u;
                    float32x4_t va = vdupq_n_f32(alpha);
                    float32x4_t vb = vdupq_n_f32(beta);
                    for (; j + 4u <= nc; j += 4u) {
                        float32x4_t o = vld1q_f32(cr + j);
                        float32x4_t v = vld1q_f32(ar + j);
                        vst1q_f32(cr + j, vfmaq_f32(vmulq_f32(o, vb), v, va));
                    }
                    for (; j < nc; j++) {
                        cr[j] = fmaf(alpha, ar[j], beta * cr[j]);
                    }
                }
            }
        }
    }
}

static void gemm_one_f16_neon(uint32_t m_start, uint32_t m_end, uint32_t n,
                              uint32_t k, uint32_t ta, uint32_t tb,
                              const uint16_t *a, size_t lda, const uint16_t *b,
                              size_t ldb, uint16_t *c, size_t ldc, float alpha,
                              float beta)
{
    for (uint32_t i = m_start; i < m_end; i++) {
        uint16_t *ci = c + (size_t)i * ldc;
        for (uint32_t j = 0u; j < n; j++) {
            float sum = 0.0f;
            for (uint32_t p = 0u; p < k; p++) {
                float av = f16_bits_to_f32(ta ? a[(size_t)p * lda + i]
                                              : a[(size_t)i * lda + p]);
                float bv = f16_bits_to_f32(tb ? b[(size_t)j * ldb + p]
                                              : b[(size_t)p * ldb + j]);
                sum = fmaf(av, bv, sum);
            }
            float out_v = (beta == 0.0f)
                              ? (alpha * sum)
                              : fmaf(alpha, sum, beta * f16_bits_to_f32(ci[j]));
            ci[j] = f32_to_f16_bits(out_v);
        }
    }
}

static void store_f32_acc_to_f16(const float *acc, uint32_t rows, uint32_t nc,
                                 uint16_t *c_base, size_t ldc, float alpha,
                                 float beta)
{
    float32x4_t va = vdupq_n_f32(alpha);
    float32x4_t vb = vdupq_n_f32(beta);
    for (uint32_t r = 0u; r < rows; r++) {
        const float *ar = acc + (size_t)r * nc;
        uint16_t *cr = c_base + (size_t)r * ldc;
        uint32_t j = 0u;
        if (beta == 0.0f) {
            if (alpha == 1.0f) {
                for (; j + 8u <= nc; j += 8u) {
                    float16x4_t h0 = vcvt_f16_f32(vld1q_f32(ar + j));
                    float16x4_t h1 = vcvt_f16_f32(vld1q_f32(ar + j + 4u));
                    vst1q_u16(cr + j,
                              vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
                }
            } else {
                for (; j + 8u <= nc; j += 8u) {
                    float16x4_t h0 =
                        vcvt_f16_f32(vmulq_f32(vld1q_f32(ar + j), va));
                    float16x4_t h1 =
                        vcvt_f16_f32(vmulq_f32(vld1q_f32(ar + j + 4u), va));
                    vst1q_u16(cr + j,
                              vreinterpretq_u16_f16(vcombine_f16(h0, h1)));
                }
            }
            for (; j < nc; j++) {
                cr[j] = f32_to_f16_bits(alpha * ar[j]);
            }
        } else {
            for (; j + 8u <= nc; j += 8u) {
                uint16x8_t old_u = vld1q_u16(cr + j);
                float32x4_t o0 =
                    vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(old_u)));
                float32x4_t o1 =
                    vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(old_u)));
                float32x4_t v0 =
                    vfmaq_f32(vmulq_f32(o0, vb), vld1q_f32(ar + j), va);
                float32x4_t v1 =
                    vfmaq_f32(vmulq_f32(o1, vb), vld1q_f32(ar + j + 4u), va);
                vst1q_u16(cr + j,
                          vreinterpretq_u16_f16(
                              vcombine_f16(vcvt_f16_f32(v0), vcvt_f16_f32(v1))));
            }
            for (; j < nc; j++) {
                cr[j] = f32_to_f16_bits(
                    fmaf(alpha, ar[j], beta * f16_bits_to_f32(cr[j])));
            }
        }
    }
}

static void gemm_one_f16_sme(uint32_t m_start, uint32_t m_end, uint32_t n,
                             uint32_t k, uint32_t ta, uint32_t tb,
                             const uint16_t *a, size_t lda, const uint16_t *b,
                             size_t ldb, uint16_t *c, size_t ldc, float alpha,
                             float beta, uint16_t *a_buf, uint16_t *b_buf,
                             float *acc_buf)
{
    const uint32_t MR = TENSOR_F16_MR;
    const uint32_t KC = TENSOR_F16_KC;
    const uint32_t NC = TENSOR_F16_NC;
    if (k <= KC) {
        const uint32_t kp = (k + 1u) / 2u;
        for (uint32_t n0 = 0u; n0 < n; n0 += NC) {
            const uint32_t nc = (n0 + NC <= n) ? NC : (n - n0);
            pack_b_f16(b, ldb, tb, 0u, k, n0, nc, b_buf);
            for (uint32_t m0 = m_start; m0 < m_end; m0 += MR) {
                const uint32_t rows = (m0 + MR <= m_end) ? MR : (m_end - m0);
                pack_a_f16(a, lda, ta, m0, rows, 0u, k, a_buf);
                sme_f16_row_strips_acc(a_buf, b_buf, acc_buf, nc, rows, nc, kp,
                                       0);
                store_f32_acc_to_f16(acc_buf, rows, nc,
                                     c + (size_t)m0 * ldc + n0, ldc, alpha,
                                     beta);
            }
        }
        return;
    }
    for (uint32_t n0 = 0u; n0 < n; n0 += NC) {
        const uint32_t nc = (n0 + NC <= n) ? NC : (n - n0);
        for (uint32_t m0 = m_start; m0 < m_end; m0 += MR) {
            const uint32_t rows = (m0 + MR <= m_end) ? MR : (m_end - m0);
            for (uint32_t k0 = 0u; k0 < k; k0 += KC) {
                const uint32_t kc = (k0 + KC <= k) ? KC : (k - k0);
                const uint32_t kp = (kc + 1u) / 2u;
                pack_b_f16(b, ldb, tb, k0, kc, n0, nc, b_buf);
                pack_a_f16(a, lda, ta, m0, rows, k0, kc, a_buf);
                sme_f16_row_strips_acc(a_buf, b_buf, acc_buf, nc, rows, nc, kp,
                                       k0 > 0u ? 1 : 0);
            }
            store_f32_acc_to_f16(acc_buf, rows, nc, c + (size_t)m0 * ldc + n0,
                                 ldc, alpha, beta);
        }
    }
}

static void gemm_one_f64_neon(uint32_t m_start, uint32_t m_end, uint32_t n,
                              uint32_t k, uint32_t ta, uint32_t tb,
                              const double *a, size_t lda, const double *b,
                              size_t ldb, double *c, size_t ldc, double alpha,
                              double beta)
{
    for (uint32_t i = m_start; i < m_end; i++) {
        double *ci = c + (size_t)i * ldc;
        for (uint32_t j = 0u; j < n; j++) {
            double sum = 0.0;
            for (uint32_t p = 0u; p < k; p++) {
                double av =
                    ta ? a[(size_t)p * lda + i] : a[(size_t)i * lda + p];
                double bv =
                    tb ? b[(size_t)j * ldb + p] : b[(size_t)p * ldb + j];
                sum = fma(av, bv, sum);
            }
            ci[j] =
                (beta == 0.0) ? (alpha * sum) : fma(alpha, sum, beta * ci[j]);
        }
    }
}

static void gemm_one_f64_sme(uint32_t m_start, uint32_t m_end, uint32_t n,
                             uint32_t k, uint32_t ta, uint32_t tb,
                             const double *a, size_t lda, const double *b,
                             size_t ldb, double *c, size_t ldc, double alpha,
                             double beta, double *a_buf, uint32_t a_blks,
                             double *b_buf, double *acc_buf)
{
    const uint32_t MR = TENSOR_F64_MR;
    const uint32_t NR = TENSOR_F64_NR;
    const uint32_t KC = TENSOR_F64_KC;
    const uint32_t NC = TENSOR_F64_NC;
    const int multi_k = (k > KC);
    const int direct_b =
        (tb == 0u && (ldb < 512u || (m_end - m_start) <= 128u));
    const uint32_t m_step = (a_blks > 0u ? a_blks : 1u) * MR;

    if (!multi_k) {
        for (uint32_t n0 = 0u; n0 < n; n0 += NC) {
            const uint32_t nc = (n0 + NC <= n) ? NC : (n - n0);
            const double *bp_use;
            size_t b_rstr, b_sstr;
            if (direct_b) {
                bp_use = b + n0;
                b_rstr = ldb;
                b_sstr = NR;
            } else {
                pack_b_f64(b, ldb, tb, 0u, k, n0, nc, b_buf);
                bp_use = b_buf;
                b_rstr = NR;
                b_sstr = (size_t)k * NR;
            }
            for (uint32_t m0 = m_start; m0 < m_end; m0 += m_step) {
                const uint32_t m_chunk =
                    (m0 + m_step <= m_end) ? m_step : (m_end - m0);
                const uint32_t nblks = (m_chunk + MR - 1u) / MR;
                for (uint32_t mb = 0u; mb < nblks; mb++) {
                    const uint32_t mr0 = m0 + mb * MR;
                    const uint32_t rows =
                        (mr0 + MR <= m_end) ? MR : (m_end - mr0);
                    pack_a_f64(a, lda, ta, mr0, rows, 0u, k,
                               a_buf + (size_t)mb * k * MR);
                }
                sme_f64_row_strips(a_buf, bp_use, b_rstr, b_sstr,
                                   c + (size_t)m0 * ldc + n0, ldc, m_chunk,
                                   nblks, nc, k, alpha, beta, 0, 0);
            }
        }
        return;
    }

    if (alpha == 1.0 && beta == 0.0) {
        for (uint32_t k0 = 0u; k0 < k; k0 += KC) {
            const uint32_t kc = (k0 + KC <= k) ? KC : (k - k0);
            const int kp = k0 > 0u ? 1 : 0;
            for (uint32_t n0 = 0u; n0 < n; n0 += NC) {
                const uint32_t nc = (n0 + NC <= n) ? NC : (n - n0);
                const double *bp_use;
                size_t b_rstr, b_sstr;
                if (direct_b) {
                    bp_use = b + (size_t)k0 * ldb + n0;
                    b_rstr = ldb;
                    b_sstr = NR;
                } else {
                    pack_b_f64(b, ldb, tb, k0, kc, n0, nc, b_buf);
                    bp_use = b_buf;
                    b_rstr = NR;
                    b_sstr = (size_t)kc * NR;
                }
                for (uint32_t m0 = m_start; m0 < m_end; m0 += m_step) {
                    const uint32_t m_chunk =
                        (m0 + m_step <= m_end) ? m_step : (m_end - m0);
                    const uint32_t nblks = (m_chunk + MR - 1u) / MR;
                    for (uint32_t mb = 0u; mb < nblks; mb++) {
                        const uint32_t mr0 = m0 + mb * MR;
                        const uint32_t rows =
                            (mr0 + MR <= m_end) ? MR : (m_end - mr0);
                        pack_a_f64(a, lda, ta, mr0, rows, k0, kc,
                                   a_buf + (size_t)mb * kc * MR);
                    }
                    sme_f64_row_strips(a_buf, bp_use, b_rstr, b_sstr,
                                       c + (size_t)m0 * ldc + n0, ldc, m_chunk,
                                       nblks, nc, kc, 1.0, 0.0, 1, kp);
                }
            }
        }
        return;
    }

    for (uint32_t n0 = 0u; n0 < n; n0 += NC) {
        const uint32_t nc = (n0 + NC <= n) ? NC : (n - n0);
        for (uint32_t m0 = m_start; m0 < m_end; m0 += MR) {
            const uint32_t rows = (m0 + MR <= m_end) ? MR : (m_end - m0);
            for (uint32_t k0 = 0u; k0 < k; k0 += KC) {
                const uint32_t kc = (k0 + KC <= k) ? KC : (k - k0);
                const double *bp_use;
                size_t b_rstr, b_sstr;
                if (direct_b) {
                    bp_use = b + (size_t)k0 * ldb + n0;
                    b_rstr = ldb;
                    b_sstr = NR;
                } else {
                    pack_b_f64(b, ldb, tb, k0, kc, n0, nc, b_buf);
                    bp_use = b_buf;
                    b_rstr = NR;
                    b_sstr = (size_t)kc * NR;
                }
                pack_a_f64(a, lda, ta, m0, rows, k0, kc, a_buf);
                sme_f64_row_strips(a_buf, bp_use, b_rstr, b_sstr, acc_buf, nc,
                                   rows, 1u, nc, kc, 1.0, 0.0, 1,
                                   k0 > 0u ? 1 : 0);
            }
            for (uint32_t r = 0u; r < rows; r++) {
                const double *ar = acc_buf + (size_t)r * nc;
                double *cr = c + (size_t)(m0 + r) * ldc + n0;
                if (beta == 0.0) {
                    for (uint32_t j = 0u; j < nc; j++) {
                        cr[j] = alpha * ar[j];
                    }
                } else {
                    for (uint32_t j = 0u; j < nc; j++) {
                        cr[j] = fma(alpha, ar[j], beta * cr[j]);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Batched & Broadcast Strided GEMM (Dual-SME2 Dynamic Work-Stealing)
// ---------------------------------------------------------------------------

typedef struct bmm_job {
    bmm_resolved r;
    bm_tensor_dtype dtype;
    const void *a;
    const void *b;
    void *c;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t m_start;
    uint32_t m_end;
    uint32_t row_tile;    // > 0 when splitting (batch, m_tile) tasks
    uint32_t m_tiles;     // row tiles per batch
    uint32_t total_tasks; // (b_end - b_start) * m_tiles
    uint32_t a_blks;      // packed A strips per streaming call
    int use_sme;
    uint8_t *scratch_base;
    size_t per_thread_bytes;
    size_t a_off;
    size_t b_off;
    size_t acc_off;
    _Atomic uint32_t next_task;
} bmm_job;

static void bmm_worker(void *ctx, uint32_t tid)
{
    bmm_job *job = (bmm_job *)ctx;
    const bmm_resolved *r = &job->r;
    uint8_t *ts = job->use_sme
                      ? (job->scratch_base + (size_t)tid * job->per_thread_bytes)
                      : NULL;

    for (;;) {
        uint32_t t = atomic_fetch_add_explicit(&job->next_task, 1u,
                                               memory_order_relaxed);
        if (t >= job->total_tasks) {
            break;
        }
        uint32_t b_idx = job->b_start + t / job->m_tiles;
        uint32_t mt = t % job->m_tiles;
        uint32_t ms = job->m_start + mt * job->row_tile;
        uint32_t me = (ms + job->row_tile < job->m_end) ? (ms + job->row_tile)
                                                        : job->m_end;

        if (job->dtype == BM_TENSOR_F32) {
            const float *ab = (const float *)job->a + b_idx * r->stride_a;
            const float *bb = (const float *)job->b + b_idx * r->stride_b;
            float *cb = (float *)job->c + b_idx * r->stride_c;
            if (job->use_sme) {
                gemm_one_f32_sme(ms, me, r->n, r->k, r->trans_a, r->trans_b, ab,
                                 r->lda, bb, r->ldb, cb, r->ldc,
                                 (float)r->alpha, (float)r->beta,
                                 (float *)(ts + job->a_off), job->a_blks,
                                 (float *)(ts + job->b_off),
                                 (float *)(ts + job->acc_off));
            } else {
                gemm_one_f32_neon(ms, me, r->n, r->k, r->trans_a, r->trans_b,
                                  ab, r->lda, bb, r->ldb, cb, r->ldc,
                                  (float)r->alpha, (float)r->beta);
            }
        } else if (job->dtype == BM_TENSOR_F16) {
            const uint16_t *ab = (const uint16_t *)job->a + b_idx * r->stride_a;
            const uint16_t *bb = (const uint16_t *)job->b + b_idx * r->stride_b;
            uint16_t *cb = (uint16_t *)job->c + b_idx * r->stride_c;
            if (job->use_sme) {
                gemm_one_f16_sme(ms, me, r->n, r->k, r->trans_a, r->trans_b, ab,
                                 r->lda, bb, r->ldb, cb, r->ldc,
                                 (float)r->alpha, (float)r->beta,
                                 (uint16_t *)(ts + job->a_off),
                                 (uint16_t *)(ts + job->b_off),
                                 (float *)(ts + job->acc_off));
            } else {
                gemm_one_f16_neon(ms, me, r->n, r->k, r->trans_a, r->trans_b,
                                  ab, r->lda, bb, r->ldb, cb, r->ldc,
                                  (float)r->alpha, (float)r->beta);
            }
        } else {
            const double *ab = (const double *)job->a + b_idx * r->stride_a;
            const double *bb = (const double *)job->b + b_idx * r->stride_b;
            double *cb = (double *)job->c + b_idx * r->stride_c;
            if (job->use_sme) {
                gemm_one_f64_sme(ms, me, r->n, r->k, r->trans_a, r->trans_b, ab,
                                 r->lda, bb, r->ldb, cb, r->ldc, r->alpha,
                                 r->beta, (double *)(ts + job->a_off),
                                 job->a_blks, (double *)(ts + job->b_off),
                                 (double *)(ts + job->acc_off));
            } else {
                gemm_one_f64_neon(ms, me, r->n, r->k, r->trans_a, r->trans_b,
                                  ab, r->lda, bb, r->ldb, cb, r->ldc, r->alpha,
                                  r->beta);
            }
        }
    }
}

static bm_status cpu_bmm_impl(const bm_tensor_bmm_desc *desc, bm_tensor_dtype dt,
                              const void *a, const void *b, void *c,
                              uint32_t b_start, uint32_t b_end,
                              uint32_t m_start, uint32_t m_end,
                              uint32_t threads)
{
    if (desc == NULL || a == NULL || b == NULL || c == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TENSOR_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    bmm_resolved r;
    bm_status st = resolve_bmm(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    if (b_start > b_end || b_end > r.batch || m_start > m_end || m_end > r.m) {
        return BM_ERR_ARG;
    }
    const size_t eb = (dt == BM_TENSOR_F64)
                          ? sizeof(double)
                          : ((dt == BM_TENSOR_F16) ? sizeof(uint16_t)
                                                   : sizeof(float));
    if (r.a_elems > SIZE_MAX / eb || r.b_elems > SIZE_MAX / eb ||
        r.c_elems > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    if (ranges_overlap(a, (size_t)r.a_elems * eb, c, (size_t)r.c_elems * eb) ||
        ranges_overlap(b, (size_t)r.b_elems * eb, c, (size_t)r.c_elems * eb)) {
        return BM_ERR_ARG;
    }
    if (b_start == b_end || m_start == m_end) {
        return BM_OK;
    }

    const uint32_t nb = b_end - b_start;
    const uint32_t nm = m_end - m_start;

    // Fast path: single dense row-major matrix alpha=1, beta=0 -> delegate to
    // the full cooperative Dual-SME2 GEMM engine.
    if (nb == 1u && r.trans_a == 0u && r.trans_b == 0u && r.lda == r.k &&
        r.ldb == r.n && r.ldc == r.n && r.alpha == 1.0 && r.beta == 0.0 &&
        nm >= 32u && r.n >= 32u && r.k >= 32u) {
        if (dt == BM_TENSOR_F32 && bm_sme_present()) {
            const float *ap = (const float *)a + b_start * r.stride_a +
                              (size_t)m_start * r.lda;
            const float *bp = (const float *)b + b_start * r.stride_b;
            float *cp = (float *)c + b_start * r.stride_c +
                        (size_t)m_start * r.ldc;
            return bm_sme_sgemm(nm, r.n, r.k, ap, bp, cp, threads);
        }
        if (dt == BM_TENSOR_F16 && bm_sme_f16_present()) {
            const uint16_t *ap = (const uint16_t *)a + b_start * r.stride_a +
                                 (size_t)m_start * r.lda;
            const uint16_t *bp = (const uint16_t *)b + b_start * r.stride_b;
            uint16_t *cp = (uint16_t *)c + b_start * r.stride_c +
                           (size_t)m_start * r.ldc;
            return bm_sme_hgemm(nm, r.n, r.k, ap, bp, cp, threads);
        }
        if (dt == BM_TENSOR_F64 && bm_sme_f64_present()) {
            const double *ap = (const double *)a + b_start * r.stride_a +
                               (size_t)m_start * r.lda;
            const double *bp = (const double *)b + b_start * r.stride_b;
            double *cp = (double *)c + b_start * r.stride_c +
                         (size_t)m_start * r.ldc;
            return bm_sme_dgemm(nm, r.n, r.k, ap, bp, cp, threads);
        }
    }

    int use_sme = 0;
    if (dt == BM_TENSOR_F32) {
        use_sme = bm_sme_present();
    } else if (dt == BM_TENSOR_F16) {
        use_sme = bm_sme_f16_present();
    } else {
        use_sme = bm_sme_f64_present();
    }

    bmm_job job;
    memset(&job, 0, sizeof job);
    job.r = r;
    job.dtype = dt;
    job.a = a;
    job.b = b;
    job.c = c;
    job.b_start = b_start;
    job.b_end = b_end;
    job.m_start = m_start;
    job.m_end = m_end;
    job.use_sme = use_sme;

    // Choose task granularity: whole-batch claiming when batch >= 30 (ample
    // dynamic balance across 10 P-cores); cooperative row-slab claiming when
    // batch < 30 so both SME2 clusters stay 100% loaded with zero straggler tail.
    const uint32_t mr = (dt == BM_TENSOR_F64) ? TENSOR_F64_MR : TENSOR_F32_MR;
    const uint32_t target_tasks = tensor_pcores() * 2u;
    if (nb >= target_tasks || nm <= 2u * mr) {
        job.row_tile = nm;
        job.m_tiles = 1u;
    } else {
        uint32_t want_tiles = (target_tasks + nb - 1u) / nb;
        uint32_t rt = (nm + want_tiles - 1u) / want_tiles;
        rt = ((rt + mr - 1u) / mr) * mr;
        if (rt < mr) {
            rt = mr;
        }
        job.row_tile = rt;
        job.m_tiles = (nm + rt - 1u) / rt;
    }
    job.total_tasks = nb * job.m_tiles;

    const double flops = 2.0 * (double)nb * (double)nm * (double)r.n * (double)r.k;
    uint32_t nth = 1u;
    if (flops >= 2.0e6 && job.total_tasks > 1u) {
        nth = tensor_sme_threads(threads, job.total_tasks);
    }

    void *scratch = NULL;
    size_t scratch_cap = 0u;
    job.a_blks = 1u;
    if (use_sme) {
        uint32_t kc_eff, nc_eff, nr;
        size_t a_sz, b_sz, acc_sz;
        const int direct_b =
            (r.trans_b == 0u && (r.ldb < 512u || job.row_tile <= 128u));
        const uint32_t tile_blks = (job.row_tile + mr - 1u) / mr;
        if (dt == BM_TENSOR_F32) {
            kc_eff = r.k < TENSOR_F32_KC ? r.k : TENSOR_F32_KC;
            nc_eff = r.n < TENSOR_F32_NC ? r.n : TENSOR_F32_NC;
            nr = TENSOR_F32_NR;
            const size_t blk_bytes =
                (size_t)TENSOR_F32_MR * kc_eff * sizeof(float);
            uint32_t ab = (blk_bytes > 0u) ? (uint32_t)(262144u / blk_bytes) : 1u;
            if (ab < 1u) {
                ab = 1u;
            }
            if (ab > tile_blks) {
                ab = tile_blks;
            }
            if (ab > 16u) {
                ab = 16u;
            }
            job.a_blks = ab;
            uint32_t n_strips = (nc_eff + nr - 1u) / nr;
            a_sz = (size_t)job.a_blks * TENSOR_F32_MR * kc_eff * sizeof(float);
            b_sz = direct_b ? 0u : (size_t)n_strips * kc_eff * nr * sizeof(float);
            const int need_acc =
                (r.k > TENSOR_F32_KC && !(r.alpha == 1.0 && r.beta == 0.0));
            acc_sz =
                need_acc ? (size_t)TENSOR_F32_MR * nc_eff * sizeof(float) : 0u;
        } else if (dt == BM_TENSOR_F16) {
            kc_eff = r.k < TENSOR_F16_KC ? r.k : TENSOR_F16_KC;
            nc_eff = r.n < TENSOR_F16_NC ? r.n : TENSOR_F16_NC;
            nr = TENSOR_F16_NR;
            uint32_t kp = (kc_eff + 1u) / 2u;
            uint32_t n_strips = (nc_eff + nr - 1u) / nr;
            a_sz = (size_t)kp * (2u * TENSOR_F16_MR) * sizeof(uint16_t);
            b_sz = (size_t)n_strips * kp * (2u * nr) * sizeof(uint16_t);
            acc_sz = (size_t)TENSOR_F16_MR * nc_eff * sizeof(float);
        } else {
            kc_eff = r.k < TENSOR_F64_KC ? r.k : TENSOR_F64_KC;
            nc_eff = r.n < TENSOR_F64_NC ? r.n : TENSOR_F64_NC;
            nr = TENSOR_F64_NR;
            const size_t blk_bytes =
                (size_t)TENSOR_F64_MR * kc_eff * sizeof(double);
            uint32_t ab = (blk_bytes > 0u) ? (uint32_t)(262144u / blk_bytes) : 1u;
            if (ab < 1u) {
                ab = 1u;
            }
            if (ab > tile_blks) {
                ab = tile_blks;
            }
            if (ab > 16u) {
                ab = 16u;
            }
            job.a_blks = ab;
            uint32_t n_strips = (nc_eff + nr - 1u) / nr;
            a_sz = (size_t)job.a_blks * TENSOR_F64_MR * kc_eff * sizeof(double);
            b_sz = direct_b ? 0u : (size_t)n_strips * kc_eff * nr * sizeof(double);
            const int need_acc =
                (r.k > TENSOR_F64_KC && !(r.alpha == 1.0 && r.beta == 0.0));
            acc_sz =
                need_acc ? (size_t)TENSOR_F64_MR * nc_eff * sizeof(double) : 0u;
        }
        job.a_off = 0u;
        job.b_off = align_up_sz(a_sz, 128u);
        job.acc_off = align_up_sz(job.b_off + b_sz, 128u);
        job.per_thread_bytes = align_up_sz(job.acc_off + acc_sz, 128u);
        size_t total_sc = 0u;
        if (mul_sz_ovf(job.per_thread_bytes, nth, &total_sc)) {
            return BM_ERR_MEMORY;
        }
        scratch = tensor_scratch_acquire(total_sc, &scratch_cap);
        if (scratch == NULL) {
            return BM_ERR_MEMORY;
        }
        job.scratch_base = (uint8_t *)scratch;
    }

    atomic_init(&job.next_task, 0u);
    if (nth <= 1u) {
        bmm_worker(&job, 0u);
    } else {
        bm_sme_pool_run(bmm_worker, &job, nth);
    }

    if (scratch != NULL) {
        tensor_scratch_release(scratch, scratch_cap);
    }
    return BM_OK;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_bmm_range_f32(const bm_tensor_bmm_desc *desc, const float *a,
                            const float *b, float *c, uint32_t b_start,
                            uint32_t b_end, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return cpu_bmm_impl(desc, BM_TENSOR_F32, a, b, c, b_start, b_end, 0u,
                        desc->m, threads);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_bmm_range_f16(const bm_tensor_bmm_desc *desc, const uint16_t *a,
                            const uint16_t *b, uint16_t *c, uint32_t b_start,
                            uint32_t b_end, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return cpu_bmm_impl(desc, BM_TENSOR_F16, a, b, c, b_start, b_end, 0u,
                        desc->m, threads);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_bmm_range_f64(const bm_tensor_bmm_desc *desc, const double *a,
                            const double *b, double *c, uint32_t b_start,
                            uint32_t b_end, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return cpu_bmm_impl(desc, BM_TENSOR_F64, a, b, c, b_start, b_end, 0u,
                        desc->m, threads);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_bmm_rows_f32(const bm_tensor_bmm_desc *desc, const float *a,
                           const float *b, float *c, uint32_t m_start,
                           uint32_t m_end, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return cpu_bmm_impl(desc, BM_TENSOR_F32, a, b, c, 0u, desc->batch, m_start,
                        m_end, threads);
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_bmm_rows_f16(const bm_tensor_bmm_desc *desc, const uint16_t *a,
                           const uint16_t *b, uint16_t *c, uint32_t m_start,
                           uint32_t m_end, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return cpu_bmm_impl(desc, BM_TENSOR_F16, a, b, c, 0u, desc->batch, m_start,
                        m_end, threads);
}

bm_status bm_cpu_tensor_bmm_f32(const bm_tensor_bmm_desc *desc, const float *a,
                                const float *b, float *c, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return cpu_bmm_impl(desc, BM_TENSOR_F32, a, b, c, 0u, desc->batch, 0u,
                        desc->m, threads);
}

bm_status bm_cpu_tensor_bmm_f16(const bm_tensor_bmm_desc *desc,
                                const uint16_t *a, const uint16_t *b,
                                uint16_t *c, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return cpu_bmm_impl(desc, BM_TENSOR_F16, a, b, c, 0u, desc->batch, 0u,
                        desc->m, threads);
}

bm_status bm_cpu_tensor_bmm_f64(const bm_tensor_bmm_desc *desc, const double *a,
                                const double *b, double *c, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    return cpu_bmm_impl(desc, BM_TENSOR_F64, a, b, c, 0u, desc->batch, 0u,
                        desc->m, threads);
}

// ---------------------------------------------------------------------------
// 5. Fused Multi-Index Tensor Contraction / Einsum (CPU FP32 & FP64)
// ---------------------------------------------------------------------------

static bm_status cpu_contract_impl(const bm_tensor_contract_desc *desc,
                                   bm_tensor_dtype dt, const void *a,
                                   const void *b, void *c, uint32_t threads)
{
    if (desc == NULL || a == NULL || b == NULL || c == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TENSOR_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    contract_resolved r;
    bm_status st = resolve_contract(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    const size_t eb = (dt == BM_TENSOR_F64) ? sizeof(double) : sizeof(float);
    if (r.a_elems > SIZE_MAX / eb || r.b_elems > SIZE_MAX / eb ||
        r.c_elems > SIZE_MAX / eb) {
        return BM_ERR_RANGE;
    }
    if (ranges_overlap(a, (size_t)r.a_elems * eb, c, (size_t)r.c_elems * eb) ||
        ranges_overlap(b, (size_t)r.b_elems * eb, c, (size_t)r.c_elems * eb)) {
        return BM_ERR_ARG;
    }

    if (r.fast_kind == 1) {
        bm_tensor_bmm_desc bd = {0};
        bd.batch = (uint32_t)r.B_sz;
        bd.m = (uint32_t)r.M_sz;
        bd.n = (uint32_t)r.N_sz;
        bd.k = (uint32_t)r.K_sz;
        bd.trans_a = r.fast_ta;
        bd.trans_b = r.fast_tb;
        bd.stride_a = r.M_sz * r.K_sz;
        bd.stride_b = r.K_sz * r.N_sz;
        bd.stride_c = r.M_sz * r.N_sz;
        bd.alpha = desc->alpha;
        bd.beta = desc->beta;
        return cpu_bmm_impl(&bd, dt, a, b, c, 0u, bd.batch, 0u, bd.m, threads);
    }

    if (r.fast_kind == 2) {
        bm_tensor_bmm_desc bd = {0};
        bd.batch = (uint32_t)r.B_sz;
        bd.m = (uint32_t)r.N_sz;
        bd.n = (uint32_t)r.M_sz;
        bd.k = (uint32_t)r.K_sz;
        bd.trans_a = r.fast_ta;
        bd.trans_b = r.fast_tb;
        bd.stride_a = r.K_sz * r.N_sz;
        bd.stride_b = r.M_sz * r.K_sz;
        bd.stride_c = r.N_sz * r.M_sz;
        bd.alpha = desc->alpha;
        bd.beta = desc->beta;
        return cpu_bmm_impl(&bd, dt, b, a, c, 0u, bd.batch, 0u, bd.m, threads);
    }

    if (r.fast_kind == 3) {
        // Semi-batch zero-copy: for each outer b in [0, semi_outer_b),
        // broadcast B[b] across semi_inner_i slices of A[b, i] -> C[b, i].
        const uint64_t b_mat_elems = r.K_sz * r.N_sz;
        const uint64_t a_slice_elems = r.K_sz * r.M_sz;
        const uint64_t c_slice_elems = r.N_sz * r.M_sz;
        const uint64_t a_b_stride = (uint64_t)r.semi_inner_i * a_slice_elems;
        const uint64_t c_b_stride = (uint64_t)r.semi_inner_i * c_slice_elems;
        for (uint32_t ob = 0u; ob < r.semi_outer_b; ob++) {
            bm_tensor_bmm_desc bd = {0};
            bd.batch = r.semi_inner_i;
            bd.m = (uint32_t)r.N_sz;
            bd.n = (uint32_t)r.M_sz;
            bd.k = (uint32_t)r.K_sz;
            bd.trans_a = r.fast_ta;
            bd.trans_b = r.fast_tb;
            bd.stride_a = 0ull; // broadcast B[ob] across semi_inner_i
            bd.stride_b = a_slice_elems;
            bd.stride_c = c_slice_elems;
            bd.alpha = desc->alpha;
            bd.beta = desc->beta;
            const uint8_t *bp = (const uint8_t *)b + (size_t)(ob * b_mat_elems) * eb;
            const uint8_t *ap = (const uint8_t *)a + (size_t)(ob * a_b_stride) * eb;
            uint8_t *cp = (uint8_t *)c + (size_t)(ob * c_b_stride) * eb;
            st = cpu_bmm_impl(&bd, dt, bp, ap, cp, 0u, bd.batch, 0u, bd.m,
                              threads);
            if (st != BM_OK) {
                return st;
            }
        }
        return BM_OK;
    }

    // General path: permute only non-canonical operands into temporary scratch.
    size_t a_bytes = r.need_perm_a ? align_up_sz((size_t)r.a_elems * eb, 128u) : 0u;
    size_t b_bytes = r.need_perm_b ? align_up_sz((size_t)r.b_elems * eb, 128u) : 0u;
    size_t c_bytes = r.need_perm_c ? align_up_sz((size_t)r.c_elems * eb, 128u) : 0u;
    size_t c_perm_bytes =
        (r.need_perm_c && desc->beta != 0.0)
            ? align_up_sz((size_t)r.c_elems * eb, 128u)
            : 0u;
    size_t tot_sc = a_bytes + b_bytes + c_bytes + c_perm_bytes;
    void *sc = NULL;
    size_t sc_cap = 0u;
    if (tot_sc > 0u) {
        sc = tensor_scratch_acquire(tot_sc, &sc_cap);
        if (sc == NULL) {
            return BM_ERR_MEMORY;
        }
    }
    uint8_t *cur = (uint8_t *)sc;
    const void *a_use = a;
    const void *b_use = b;
    void *c_use = c;
    void *c_tmp_perm = NULL;

    if (r.need_perm_a) {
        void *ap = cur;
        cur += a_bytes;
        st = cpu_permute_impl(&r.perm_a, a, ap, eb, 0u,
                              r.perm_a.shape[r.perm_a.perm[0]], threads);
        if (st != BM_OK) {
            tensor_scratch_release(sc, sc_cap);
            return st;
        }
        a_use = ap;
    }
    if (r.need_perm_b) {
        void *bp = cur;
        cur += b_bytes;
        st = cpu_permute_impl(&r.perm_b, b, bp, eb, 0u,
                              r.perm_b.shape[r.perm_b.perm[0]], threads);
        if (st != BM_OK) {
            tensor_scratch_release(sc, sc_cap);
            return st;
        }
        b_use = bp;
    }
    if (r.need_perm_c) {
        c_use = cur;
        cur += c_bytes;
        if (desc->beta != 0.0) {
            c_tmp_perm = cur;
        }
    }

    bm_tensor_bmm_desc bd = {0};
    bd.batch = (uint32_t)r.B_sz;
    bd.m = (uint32_t)r.M_sz;
    bd.n = (uint32_t)r.N_sz;
    bd.k = (uint32_t)r.K_sz;
    bd.trans_a = r.gen_ta;
    bd.trans_b = r.gen_tb;
    bd.stride_a = r.M_sz * r.K_sz;
    bd.stride_b = r.K_sz * r.N_sz;
    bd.stride_c = r.M_sz * r.N_sz;
    bd.alpha = desc->alpha;
    bd.beta = r.need_perm_c ? 0.0 : desc->beta;

    st = cpu_bmm_impl(&bd, dt, a_use, b_use, c_use, 0u, bd.batch, 0u, bd.m,
                      threads);
    if (st == BM_OK && r.need_perm_c) {
        void *perm_dst = (desc->beta == 0.0) ? c : c_tmp_perm;
        st = cpu_permute_impl(
            &r.perm_c_from_canon, c_use, perm_dst, eb, 0u,
            r.perm_c_from_canon.shape[r.perm_c_from_canon.perm[0]], threads);
        if (st == BM_OK && desc->beta != 0.0) {
            if (dt == BM_TENSOR_F32) {
                const float *src = (const float *)c_tmp_perm;
                float *dst = (float *)c;
                const float bv = (float)desc->beta;
                for (uint64_t i = 0ull; i < r.c_elems; i++) {
                    dst[i] = fmaf(bv, dst[i], src[i]);
                }
            } else {
                const double *src = (const double *)c_tmp_perm;
                double *dst = (double *)c;
                const double bv = desc->beta;
                for (uint64_t i = 0ull; i < r.c_elems; i++) {
                    dst[i] = fma(bv, dst[i], src[i]);
                }
            }
        }
    }

    if (sc != NULL) {
        tensor_scratch_release(sc, sc_cap);
    }
    return st;
}

bm_status bm_cpu_tensor_contract_f32(const bm_tensor_contract_desc *desc,
                                     const float *a, const float *b, float *c,
                                     uint32_t threads)
{
    return cpu_contract_impl(desc, BM_TENSOR_F32, a, b, c, threads);
}

bm_status bm_cpu_tensor_contract_f64(const bm_tensor_contract_desc *desc,
                                     const double *a, const double *b,
                                     double *c, uint32_t threads)
{
    return cpu_contract_impl(desc, BM_TENSOR_F64, a, b, c, threads);
}

// ---------------------------------------------------------------------------
// 6. Fused Mode-n TTM (Pre-Packed U Across Outer Slices, Zero X Unfolding)
// ---------------------------------------------------------------------------

typedef struct ttm_job {
    const float *x;
    const float *u_packed; // pre-packed U panels [r_blocks, k_mode, MR]
    float *y;
    uint32_t o_start;
    uint32_t o_end;
    uint32_t rank;
    uint32_t k_mode;
    uint32_t inner;
    uint8_t *scratch_base;
    size_t per_thread_bytes;
    _Atomic uint32_t next_o;
} ttm_job;

static void ttm_worker_sme(void *ctx, uint32_t tid)
{
    ttm_job *job = (ttm_job *)ctx;
    const uint32_t MR = TENSOR_F32_MR;
    const uint32_t NR = TENSOR_F32_NR;
    const uint32_t NC = TENSOR_F32_NC;
    const uint32_t R = job->rank;
    const uint32_t K = job->k_mode;
    const uint32_t J = job->inner;
    const size_t x_slice = (size_t)K * J;
    const size_t y_slice = (size_t)R * J;
    const int direct_b = (J < 512u || R <= 128u);
    float *b_buf = direct_b ? NULL
                            : (float *)(job->scratch_base +
                                        (size_t)tid * job->per_thread_bytes);

    for (;;) {
        uint32_t o =
            atomic_fetch_add_explicit(&job->next_o, 1u, memory_order_relaxed);
        if (o >= job->o_end) {
            break;
        }
        const float *xo = job->x + (size_t)o * x_slice;
        float *yo = job->y + (size_t)o * y_slice;
        for (uint32_t n0 = 0u; n0 < J; n0 += NC) {
            const uint32_t nc = (n0 + NC <= J) ? NC : (J - n0);
            const float *bp_use;
            size_t b_rstr, b_sstr;
            if (direct_b) {
                bp_use = xo + n0;
                b_rstr = J;
                b_sstr = NR;
            } else {
                pack_b_f32(xo, J, 0u, 0u, K, n0, nc, b_buf);
                bp_use = b_buf;
                b_rstr = NR;
                b_sstr = (size_t)K * NR;
            }
            const uint32_t r_blocks = (R + MR - 1u) / MR;
            sme_f32_row_strips(job->u_packed, bp_use, b_rstr, b_sstr, yo + n0,
                               J, R, r_blocks, nc, K, 1.0f, 0.0f, 0, 0);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_ttm_range_f32(const bm_tensor_ttm_desc *desc, const float *x,
                            const float *u, float *y, uint32_t o_start,
                            uint32_t o_end, uint32_t threads)
{
    if (desc == NULL || x == NULL || u == NULL || y == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TENSOR_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    ttm_resolved r;
    bm_status st = resolve_ttm(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    if (o_start > o_end || o_end > (uint32_t)r.outer) {
        return BM_ERR_ARG;
    }
    if (r.x_elems > SIZE_MAX / sizeof(float) ||
        r.u_elems > SIZE_MAX / sizeof(float) ||
        r.y_elems > SIZE_MAX / sizeof(float)) {
        return BM_ERR_RANGE;
    }
    if (ranges_overlap(x, (size_t)r.x_elems * sizeof(float), y,
                       (size_t)r.y_elems * sizeof(float)) ||
        ranges_overlap(u, (size_t)r.u_elems * sizeof(float), y,
                       (size_t)r.y_elems * sizeof(float))) {
        return BM_ERR_ARG;
    }
    if (o_start == o_end) {
        return BM_OK;
    }

    // Mode == ndim - 1 (inner == 1): single dense GEMM Y[o_range, R] =
    // X[o_range, K] * U^T[K, R].
    if (r.inner == 1ull) {
        bm_tensor_bmm_desc bd = {0};
        bd.batch = 1u;
        bd.m = o_end - o_start;
        bd.n = r.rank;
        bd.k = r.k_mode;
        bd.trans_a = 0u;
        bd.trans_b = 1u;
        bd.alpha = 1.0;
        bd.beta = 0.0;
        return cpu_bmm_impl(&bd, BM_TENSOR_F32,
                            x + (size_t)o_start * r.k_mode, u,
                            y + (size_t)o_start * r.rank, 0u, 1u, 0u, bd.m,
                            threads);
    }

    // Mode == 0 (outer == 1): single dense GEMM Y[R, inner] = U[R, K] * X[K, inner].
    if (r.outer == 1ull) {
        bm_tensor_bmm_desc bd = {0};
        bd.batch = 1u;
        bd.m = r.rank;
        bd.n = (uint32_t)r.inner;
        bd.k = r.k_mode;
        bd.alpha = 1.0;
        bd.beta = 0.0;
        return cpu_bmm_impl(&bd, BM_TENSOR_F32, u, x, y, 0u, 1u, 0u, bd.m,
                            threads);
    }

    const uint32_t no = o_end - o_start;
    // Fast pre-packed U SME2 path when k_mode <= TENSOR_F32_KC and SME2 present.
    if (bm_sme_present() && r.k_mode <= TENSOR_F32_KC && no >= 4u) {
        const uint32_t MR = TENSOR_F32_MR;
        const uint32_t NR = TENSOR_F32_NR;
        const uint32_t r_blocks = (r.rank + MR - 1u) / MR;
        const uint32_t nc_eff =
            (uint32_t)r.inner < TENSOR_F32_NC ? (uint32_t)r.inner
                                              : TENSOR_F32_NC;
        const uint32_t n_strips = (nc_eff + NR - 1u) / NR;
        const size_t u_pack_bytes =
            align_up_sz((size_t)r_blocks * r.k_mode * MR * sizeof(float), 128u);
        const int direct_b = (r.inner < 512ull || r.rank <= 128u);
        const size_t b_per_t =
            direct_b ? 0u
                     : align_up_sz((size_t)n_strips * r.k_mode * NR *
                                       sizeof(float),
                                   128u);
        const double flops =
            2.0 * (double)no * (double)r.rank * (double)r.k_mode * (double)r.inner;
        uint32_t nth = (flops >= 1.5e6) ? tensor_sme_threads(threads, no) : 1u;
        size_t total_sc = u_pack_bytes + b_per_t * nth;
        size_t sc_cap = 0u;
        void *sc = tensor_scratch_acquire(total_sc, &sc_cap);
        if (sc == NULL) {
            return BM_ERR_MEMORY;
        }
        float *u_packed = (float *)sc;
        for (uint32_t r0 = 0u; r0 < r.rank; r0 += MR) {
            const uint32_t rows =
                (r0 + MR <= r.rank) ? MR : (r.rank - r0);
            pack_a_f32(u, r.k_mode, 0u, r0, rows, 0u, r.k_mode,
                       u_packed + (size_t)(r0 / MR) * r.k_mode * MR);
        }

        ttm_job job;
        job.x = x;
        job.u_packed = u_packed;
        job.y = y;
        job.o_start = o_start;
        job.o_end = o_end;
        job.rank = r.rank;
        job.k_mode = r.k_mode;
        job.inner = (uint32_t)r.inner;
        job.scratch_base = (uint8_t *)sc + u_pack_bytes;
        job.per_thread_bytes = b_per_t;
        atomic_init(&job.next_o, o_start);

        if (nth <= 1u) {
            ttm_worker_sme(&job, 0u);
        } else {
            bm_sme_pool_run(ttm_worker_sme, &job, nth);
        }
        tensor_scratch_release(sc, sc_cap);
        return BM_OK;
    }

    // General broadcast BMM path (handles arbitrary k_mode > KC or non-SME).
    bm_tensor_bmm_desc bd = {0};
    bd.batch = (uint32_t)r.outer;
    bd.m = r.rank;
    bd.n = (uint32_t)r.inner;
    bd.k = r.k_mode;
    bd.stride_a = 0ull; // broadcast U across outer
    bd.stride_b = (uint64_t)r.k_mode * r.inner;
    bd.stride_c = (uint64_t)r.rank * r.inner;
    bd.alpha = 1.0;
    bd.beta = 0.0;
    return cpu_bmm_impl(&bd, BM_TENSOR_F32, u, x, y, o_start, o_end, 0u, bd.m,
                        threads);
}

bm_status bm_cpu_tensor_ttm_f32(const bm_tensor_ttm_desc *desc, const float *x,
                                const float *u, float *y, uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    ttm_resolved r;
    bm_status st = resolve_ttm(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    return bm_cpu_tensor_ttm_range_f32(desc, x, u, y, 0u, (uint32_t)r.outer,
                                       threads);
}

// ---------------------------------------------------------------------------
// 7. Fused Single-Pass 3D MTTKRP (Modes 0, 1, 2; Zero Khatri-Rao Materialize)
// ---------------------------------------------------------------------------

typedef struct mttkrp_job {
    mttkrp_resolved r;
    const float *x;
    const float *f1;
    const float *f2;
    const float *f2_packed; // pre-packed f2 (C for modes 0/1, B for mode 2)
    float *out;
    uint32_t r_start;
    uint32_t r_end;
    uint32_t tile_rows;
    uint32_t n_tasks;
    int use_sme;
    uint8_t *scratch_base;
    size_t per_thread_bytes;
    size_t a_off;
    size_t t_off;
    _Atomic uint32_t next_task;
} mttkrp_job;

static void mttkrp_worker(void *ctx, uint32_t tid)
{
    mttkrp_job *job = (mttkrp_job *)ctx;
    const mttkrp_resolved *r = &job->r;
    const uint32_t I = r->d0;
    const uint32_t J = r->d1;
    const uint32_t K = r->d2;
    const uint32_t R = r->rank;
    const uint32_t MR = TENSOR_F32_MR;

    float *a_buf = job->use_sme
                       ? (float *)(job->scratch_base +
                                   (size_t)tid * job->per_thread_bytes +
                                   job->a_off)
                       : NULL;
    float *t_buf = job->use_sme
                       ? (float *)(job->scratch_base +
                                   (size_t)tid * job->per_thread_bytes +
                                   job->t_off)
                       : NULL;

    for (;;) {
        uint32_t tk = atomic_fetch_add_explicit(&job->next_task, 1u,
                                                memory_order_relaxed);
        if (tk >= job->n_tasks) {
            break;
        }
        const uint32_t row0 = job->r_start + tk * job->tile_rows;
        const uint32_t row1 =
            (row0 + job->tile_rows < job->r_end) ? (row0 + job->tile_rows)
                                                 : job->r_end;

        if (r->mode == 0u) {
            // M[i, r] = sum_j B[j, r] * (sum_k X[i, j, k] * C[k, r])
            for (uint32_t i = row0; i < row1; i++) {
                float *mi = job->out + (size_t)i * R;
                memset(mi, 0, (size_t)R * sizeof(float));
                const float *xi = job->x + (size_t)i * J * K;

                if (job->use_sme && job->f2_packed != NULL) {
                    for (uint32_t j0 = 0u; j0 < J; j0 += MR) {
                        const uint32_t jb = (j0 + MR <= J) ? MR : (J - j0);
                        pack_a_f32(xi, K, 0u, j0, jb, 0u, K, a_buf);
                        sme_f32_row_strips(a_buf, job->f2_packed, TENSOR_F32_NR,
                                           (size_t)K * TENSOR_F32_NR, t_buf, R,
                                           jb, 1u, R, K, 1.0f, 0.0f, 0, 0);
                        for (uint32_t jj = 0u; jj < jb; jj++) {
                            const float *tj = t_buf + (size_t)jj * R;
                            const float *bj = job->f1 + (size_t)(j0 + jj) * R;
                            uint32_t rr = 0u;
                            for (; rr + 4u <= R; rr += 4u) {
                                float32x4_t m = vld1q_f32(mi + rr);
                                float32x4_t tv = vld1q_f32(tj + rr);
                                float32x4_t bv = vld1q_f32(bj + rr);
                                vst1q_f32(mi + rr, vfmaq_f32(m, tv, bv));
                            }
                            for (; rr < R; rr++) {
                                mi[rr] = fmaf(tj[rr], bj[rr], mi[rr]);
                            }
                        }
                    }
                } else {
                    for (uint32_t j = 0u; j < J; j++) {
                        const float *xij = xi + (size_t)j * K;
                        const float *bj = job->f1 + (size_t)j * R;
                        uint32_t rr = 0u;
                        for (; rr + 4u <= R; rr += 4u) {
                            float32x4_t s = vdupq_n_f32(0.0f);
                            for (uint32_t k = 0u; k < K; k++) {
                                s = vfmaq_n_f32(
                                    s, vld1q_f32(job->f2 + (size_t)k * R + rr),
                                    xij[k]);
                            }
                            float32x4_t m = vld1q_f32(mi + rr);
                            vst1q_f32(mi + rr,
                                      vfmaq_f32(m, s, vld1q_f32(bj + rr)));
                        }
                        for (; rr < R; rr++) {
                            float s = 0.0f;
                            for (uint32_t k = 0u; k < K; k++) {
                                s = fmaf(xij[k], job->f2[(size_t)k * R + rr],
                                         s);
                            }
                            mi[rr] = fmaf(s, bj[rr], mi[rr]);
                        }
                    }
                }
            }
        } else if (r->mode == 1u) {
            // M[j, r] = sum_i A[i, r] * (sum_k X[i, j, k] * C[k, r])
            const uint32_t jb = row1 - row0;
            memset(job->out + (size_t)row0 * R, 0,
                   (size_t)jb * R * sizeof(float));
            if (job->use_sme && job->f2_packed != NULL) {
                for (uint32_t i = 0u; i < I; i++) {
                    const float *xi = job->x + (size_t)i * J * K;
                    const float *ai = job->f1 + (size_t)i * R;
                    pack_a_f32(xi, K, 0u, row0, jb, 0u, K, a_buf);
                    sme_f32_row_strips(a_buf, job->f2_packed, TENSOR_F32_NR,
                                       (size_t)K * TENSOR_F32_NR, t_buf, R, jb,
                                       1u, R, K, 1.0f, 0.0f, 0, 0);
                    for (uint32_t jj = 0u; jj < jb; jj++) {
                        const float *tj = t_buf + (size_t)jj * R;
                        float *mj = job->out + (size_t)(row0 + jj) * R;
                        uint32_t rr = 0u;
                        for (; rr + 4u <= R; rr += 4u) {
                            float32x4_t m = vld1q_f32(mj + rr);
                            float32x4_t tv = vld1q_f32(tj + rr);
                            float32x4_t av = vld1q_f32(ai + rr);
                            vst1q_f32(mj + rr, vfmaq_f32(m, tv, av));
                        }
                        for (; rr < R; rr++) {
                            mj[rr] = fmaf(tj[rr], ai[rr], mj[rr]);
                        }
                    }
                }
            } else {
                for (uint32_t i = 0u; i < I; i++) {
                    const float *xi = job->x + (size_t)i * J * K;
                    const float *ai = job->f1 + (size_t)i * R;
                    for (uint32_t j = row0; j < row1; j++) {
                        const float *xij = xi + (size_t)j * K;
                        float *mj = job->out + (size_t)j * R;
                        for (uint32_t rr = 0u; rr < R; rr++) {
                            float s = 0.0f;
                            for (uint32_t k = 0u; k < K; k++) {
                                s = fmaf(xij[k], job->f2[(size_t)k * R + rr],
                                         s);
                            }
                            mj[rr] = fmaf(s, ai[rr], mj[rr]);
                        }
                    }
                }
            }
        } else {
            // Mode 2: M[k, r] = sum_i A[i, r] * (sum_j X[i, j, k] * B[j, r])
            const uint32_t kb = row1 - row0;
            memset(job->out + (size_t)row0 * R, 0,
                   (size_t)kb * R * sizeof(float));
            if (job->use_sme && job->f2_packed != NULL) {
                for (uint32_t i = 0u; i < I; i++) {
                    const float *xi = job->x + (size_t)i * J * K;
                    const float *ai = job->f1 + (size_t)i * R;
                    // X[i]^T has shape [K, J] stored as [J, K] -> trans_a = 1!
                    pack_a_f32(xi, K, 1u, row0, kb, 0u, J, a_buf);
                    sme_f32_row_strips(a_buf, job->f2_packed, TENSOR_F32_NR,
                                       (size_t)J * TENSOR_F32_NR, t_buf, R, kb,
                                       1u, R, J, 1.0f, 0.0f, 0, 0);
                    for (uint32_t kk = 0u; kk < kb; kk++) {
                        const float *tk_row = t_buf + (size_t)kk * R;
                        float *mk = job->out + (size_t)(row0 + kk) * R;
                        uint32_t rr = 0u;
                        for (; rr + 4u <= R; rr += 4u) {
                            float32x4_t m = vld1q_f32(mk + rr);
                            float32x4_t tv = vld1q_f32(tk_row + rr);
                            float32x4_t av = vld1q_f32(ai + rr);
                            vst1q_f32(mk + rr, vfmaq_f32(m, tv, av));
                        }
                        for (; rr < R; rr++) {
                            mk[rr] = fmaf(tk_row[rr], ai[rr], mk[rr]);
                        }
                    }
                }
            } else {
                for (uint32_t i = 0u; i < I; i++) {
                    const float *xi = job->x + (size_t)i * J * K;
                    const float *ai = job->f1 + (size_t)i * R;
                    for (uint32_t k = row0; k < row1; k++) {
                        float *mk = job->out + (size_t)k * R;
                        for (uint32_t rr = 0u; rr < R; rr++) {
                            float s = 0.0f;
                            for (uint32_t j = 0u; j < J; j++) {
                                s = fmaf(xi[(size_t)j * K + k],
                                         job->f2[(size_t)j * R + rr], s);
                            }
                            mk[rr] = fmaf(s, ai[rr], mk[rr]);
                        }
                    }
                }
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_tensor_mttkrp_range_f32(const bm_tensor_mttkrp_desc *desc,
                               const float *x, const float *f1, const float *f2,
                               float *out, uint32_t r_start, uint32_t r_end,
                               uint32_t threads)
{
    if (desc == NULL || x == NULL || f1 == NULL || f2 == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (threads > BM_TENSOR_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    mttkrp_resolved r;
    bm_status st = resolve_mttkrp(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t out_rows = (r.mode == 0u)
                                  ? r.d0
                                  : ((r.mode == 1u) ? r.d1 : r.d2);
    if (r_start > r_end || r_end > out_rows) {
        return BM_ERR_ARG;
    }
    if (r.x_elems > SIZE_MAX / sizeof(float) ||
        r.f1_elems > SIZE_MAX / sizeof(float) ||
        r.f2_elems > SIZE_MAX / sizeof(float) ||
        r.out_elems > SIZE_MAX / sizeof(float)) {
        return BM_ERR_RANGE;
    }
    const size_t ob = (size_t)r.out_elems * sizeof(float);
    if (ranges_overlap(x, (size_t)r.x_elems * sizeof(float), out, ob) ||
        ranges_overlap(f1, (size_t)r.f1_elems * sizeof(float), out, ob) ||
        ranges_overlap(f2, (size_t)r.f2_elems * sizeof(float), out, ob)) {
        return BM_ERR_ARG;
    }
    if (r_start == r_end) {
        return BM_OK;
    }

    const uint32_t inner_k = (r.mode == 2u) ? r.d1 : r.d2;
    const uint32_t n_rows = r_end - r_start;
    const int can_sme =
        bm_sme_present() && inner_k <= TENSOR_F32_KC && r.rank <= TENSOR_F32_NC;

    mttkrp_job job;
    memset(&job, 0, sizeof job);
    job.r = r;
    job.x = x;
    job.f1 = f1;
    job.f2 = f2;
    job.out = out;
    job.r_start = r_start;
    job.r_end = r_end;
    job.tile_rows = (r.mode == 0u) ? 1u : TENSOR_F32_MR;
    job.n_tasks = (n_rows + job.tile_rows - 1u) / job.tile_rows;
    job.use_sme = can_sme;

    const double flops = 2.0 * (double)r.d0 * (double)r.d1 * (double)r.d2 *
                         (double)r.rank *
                         ((double)n_rows / (double)out_rows);
    uint32_t nth =
        (flops >= 1.0e6 && job.n_tasks > 1u)
            ? (can_sme ? tensor_sme_threads(threads, job.n_tasks)
                       : tensor_neon_threads(threads))
            : 1u;
    if (nth > job.n_tasks) {
        nth = job.n_tasks;
    }

    void *sc = NULL;
    size_t sc_cap = 0u;
    if (can_sme) {
        const uint32_t NR = TENSOR_F32_NR;
        const uint32_t MR = TENSOR_F32_MR;
        const uint32_t n_strips = (r.rank + NR - 1u) / NR;
        const size_t f2_bytes =
            align_up_sz((size_t)n_strips * inner_k * NR * sizeof(float), 128u);
        const size_t a_bytes =
            align_up_sz((size_t)MR * inner_k * sizeof(float), 128u);
        const size_t t_bytes =
            align_up_sz((size_t)MR * r.rank * sizeof(float), 128u);
        job.a_off = 0u;
        job.t_off = a_bytes;
        job.per_thread_bytes = align_up_sz(a_bytes + t_bytes, 128u);
        size_t total_sc = f2_bytes + job.per_thread_bytes * nth;
        sc = tensor_scratch_acquire(total_sc, &sc_cap);
        if (sc == NULL) {
            return BM_ERR_MEMORY;
        }
        float *f2p = (float *)sc;
        pack_b_f32(f2, r.rank, 0u, 0u, inner_k, 0u, r.rank, f2p);
        job.f2_packed = f2p;
        job.scratch_base = (uint8_t *)sc + f2_bytes;
    }

    atomic_init(&job.next_task, 0u);
    if (nth <= 1u) {
        mttkrp_worker(&job, 0u);
    } else {
        bm_sme_pool_run(mttkrp_worker, &job, nth);
    }

    if (sc != NULL) {
        tensor_scratch_release(sc, sc_cap);
    }
    return BM_OK;
}

bm_status bm_cpu_tensor_mttkrp_f32(const bm_tensor_mttkrp_desc *desc,
                                   const float *x, const float *f1,
                                   const float *f2, float *out,
                                   uint32_t threads)
{
    if (desc == NULL) {
        return BM_ERR_ARG;
    }
    mttkrp_resolved r;
    bm_status st = resolve_mttkrp(desc, &r);
    if (st != BM_OK) {
        return st;
    }
    const uint32_t out_rows =
        (r.mode == 0u) ? r.d0 : ((r.mode == 1u) ? r.d1 : r.d2);
    return bm_cpu_tensor_mttkrp_range_f32(desc, x, f1, f2, out, 0u, out_rows,
                                          threads);
}
