// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/bio.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

_Static_assert(sizeof(bm_bio_align_result) == BM_BIO_ALIGN_RESULT_BYTES,
               "bm_bio_align_result must be 16 bytes");
_Static_assert(sizeof(bm_bio_myers_result) == BM_BIO_MYERS_RESULT_BYTES,
               "bm_bio_myers_result must be 8 bytes");
_Static_assert(sizeof(bm_bio_minimizer) == BM_BIO_MINIMIZER_BYTES,
               "bm_bio_minimizer must be 16 bytes");
_Static_assert(sizeof(bm_bio_fm_header) == BM_BIO_FM_HEADER_BYTES,
               "bm_bio_fm_header must be 32 bytes");
_Static_assert(sizeof(bm_bio_fm_block) == BM_BIO_FM_BLOCK_BYTES,
               "bm_bio_fm_block must be 32 bytes");
_Static_assert(sizeof(bm_bio_fm_interval) == BM_BIO_FM_INTERVAL_BYTES,
               "bm_bio_fm_interval must be 8 bytes");

#define BIO_MAX_BYTES ((size_t)4u << 30)
#define BIO_SCRATCH_SLOTS 4u
#define BIO_SCRATCH_TOTAL_CAP (32u * 1024u * 1024u)
#define BIO_NEG_INF_I32 (-(1 << 29))
#define BIO_NEG_INF_I16 (-30000)
#define BIO_MAX_GAP_PEN 1000000
#define BIO_MAX_FM_REF (1u << 29)
#define BIO_KMER_EMPTY UINT64_MAX

// ---------------------------------------------------------------------------
// Core Count & Bounded <= 32 MiB CPU Scratch Pool with Destructor
// ---------------------------------------------------------------------------

static pthread_once_t g_bio_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_bio_pcores = 1u;

static void detect_p_cores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_BIO_MAX_THREADS) {
        cores = BM_BIO_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_bio_pcores = cores;
}

static uint32_t get_p_cores(void)
{
    pthread_once(&g_bio_pcores_once, detect_p_cores);
    return g_bio_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? get_p_cores() : requested;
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

static inline size_t align128(size_t v)
{
    return (v + 127u) & ~(size_t)127u;
}

static inline int mul_overflow_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static inline int check_bytes(size_t elems, size_t elem_sz, size_t *bytes_out)
{
    size_t b = 0u;
    if (mul_overflow_sz(elems, elem_sz, &b) || b > BIO_MAX_BYTES) {
        return 0;
    }
    if (bytes_out != NULL) {
        *bytes_out = b;
    }
    return 1;
}

static inline int ptrs_overlap(const void *a, size_t alen, const void *b,
                               size_t blen)
{
    if (a == NULL || b == NULL || alen == 0u || blen == 0u) {
        return 0;
    }
    uintptr_t ua = (uintptr_t)a;
    uintptr_t ub = (uintptr_t)b;
    return ua < ub + blen && ub < ua + alen;
}

static inline uint32_t next_pow2_u32(uint32_t v)
{
    if (v <= 1u) {
        return 1u;
    }
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static inline size_t next_pow2_sz(size_t v)
{
    if (v <= 1u) {
        return 1u;
    }
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v |= v >> 32;
    return v + 1u;
}

typedef struct bio_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} bio_scratch_slot;

static pthread_mutex_t g_bio_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static bio_scratch_slot g_bio_scratch[BIO_SCRATCH_SLOTS];
static size_t g_bio_scratch_total = 0u;

static void *bio_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 128u;
    }
    bytes = align128(bytes);
    *slot_out = -1;
    if (bytes <= BIO_SCRATCH_TOTAL_CAP) {
        pthread_mutex_lock(&g_bio_scratch_lock);
        int best = -1;
        for (uint32_t i = 0u; i < BIO_SCRATCH_SLOTS; i++) {
            if (!g_bio_scratch[i].in_use && g_bio_scratch[i].ptr != NULL &&
                g_bio_scratch[i].cap >= bytes) {
                if (best < 0 ||
                    g_bio_scratch[i].cap < g_bio_scratch[best].cap) {
                    best = (int)i;
                }
            }
        }
        if (best >= 0) {
            g_bio_scratch[best].in_use = 1;
            *slot_out = best;
            void *p = g_bio_scratch[best].ptr;
            pthread_mutex_unlock(&g_bio_scratch_lock);
            return p;
        }
        int target = -1;
        for (uint32_t i = 0u; i < BIO_SCRATCH_SLOTS; i++) {
            if (!g_bio_scratch[i].in_use) {
                target = (int)i;
                break;
            }
        }
        if (target >= 0) {
            size_t want = bytes < 262144u ? 262144u : bytes;
            if (want > BIO_SCRATCH_TOTAL_CAP) {
                want = bytes;
            }
            if (g_bio_scratch[target].ptr != NULL) {
                g_bio_scratch_total -= g_bio_scratch[target].cap;
                free(g_bio_scratch[target].ptr);
                g_bio_scratch[target].ptr = NULL;
                g_bio_scratch[target].cap = 0u;
            }
            for (uint32_t i = 0u;
                 i < BIO_SCRATCH_SLOTS &&
                 g_bio_scratch_total + want > BIO_SCRATCH_TOTAL_CAP;
                 i++) {
                if ((int)i != target && !g_bio_scratch[i].in_use &&
                    g_bio_scratch[i].ptr != NULL) {
                    g_bio_scratch_total -= g_bio_scratch[i].cap;
                    free(g_bio_scratch[i].ptr);
                    g_bio_scratch[i].ptr = NULL;
                    g_bio_scratch[i].cap = 0u;
                }
            }
            if (g_bio_scratch_total + want <= BIO_SCRATCH_TOTAL_CAP) {
                void *p = NULL;
                if (posix_memalign(&p, 128u, want) == 0 && p != NULL) {
                    g_bio_scratch[target].ptr = p;
                    g_bio_scratch[target].cap = want;
                    g_bio_scratch[target].in_use = 1;
                    g_bio_scratch_total += want;
                    *slot_out = target;
                    pthread_mutex_unlock(&g_bio_scratch_lock);
                    return p;
                }
            }
        }
        pthread_mutex_unlock(&g_bio_scratch_lock);
    }
    void *p = NULL;
    if (posix_memalign(&p, 128u, bytes) != 0) {
        return NULL;
    }
    return p;
}

static void bio_scratch_return(void *ptr, int slot)
{
    if (ptr == NULL) {
        return;
    }
    if (slot >= 0 && (uint32_t)slot < BIO_SCRATCH_SLOTS) {
        pthread_mutex_lock(&g_bio_scratch_lock);
        g_bio_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_bio_scratch_lock);
        return;
    }
    free(ptr);
}

__attribute__((destructor)) static void bio_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_bio_scratch_lock);
    for (uint32_t i = 0u; i < BIO_SCRATCH_SLOTS; i++) {
        if (g_bio_scratch[i].ptr != NULL) {
            free(g_bio_scratch[i].ptr);
            g_bio_scratch[i].ptr = NULL;
            g_bio_scratch[i].cap = 0u;
            g_bio_scratch[i].in_use = 0;
        }
    }
    g_bio_scratch_total = 0u;
    pthread_mutex_unlock(&g_bio_scratch_lock);
}

// ---------------------------------------------------------------------------
// ASCII DNA LUT, Canonical K-Mer Hash, & Substitution Matrices
// ---------------------------------------------------------------------------

static inline uint8_t decode_dna_ascii(uint8_t ch)
{
    switch (ch) {
    case 'A':
    case 'a':
        return 0u;
    case 'C':
    case 'c':
        return 1u;
    case 'G':
    case 'g':
        return 2u;
    case 'T':
    case 't':
        return 3u;
    default:
        return 0xFFu;
    }
}

static uint8_t g_dna_256[256];
static pthread_once_t g_dna_256_once = PTHREAD_ONCE_INIT;

static void init_dna_256(void)
{
    memset(g_dna_256, 0xFF, sizeof g_dna_256);
    g_dna_256['A'] = 0u;
    g_dna_256['a'] = 0u;
    g_dna_256['C'] = 1u;
    g_dna_256['c'] = 1u;
    g_dna_256['G'] = 2u;
    g_dna_256['g'] = 2u;
    g_dna_256['T'] = 3u;
    g_dna_256['t'] = 3u;
}

static inline const uint8_t *get_dna_lut(void)
{
    pthread_once(&g_dna_256_once, init_dna_256);
    return g_dna_256;
}

uint64_t bm_bio_kmer_hash(uint64_t canon_kmer)
{
    uint64_t z = canon_kmer + 0x9e3779b97f4a7c15ull;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z = z ^ (z >> 31);
    return z & 0x7FFFFFFFFFFFFFFFull;
}

bm_status bm_bio_dna_score_matrix(int32_t match, int32_t mismatch,
                                  int32_t *out_mat_4x4)
{
    if (out_mat_4x4 == NULL) {
        return BM_ERR_ARG;
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        for (uint32_t j = 0u; j < 4u; j++) {
            out_mat_4x4[i * 4u + j] = (i == j) ? match : mismatch;
        }
    }
    return BM_OK;
}

bm_status bm_bio_blosum62_matrix(int32_t *out_mat_24x24)
{
    if (out_mat_24x24 == NULL) {
        return BM_ERR_ARG;
    }
    // Official NCBI 24x24 BLOSUM62: A R N D C Q E G H I L K M F P S T W Y V B Z X *
    static const int8_t m[24 * 24] = {
         4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0,-2,-1, 0,-4,
        -1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3,-1, 0,-1,-4,
        -2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3, 3, 0,-1,-4,
        -2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3, 4, 1,-1,-4,
         0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-3,-3,-2,-4,
        -1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2, 0, 3,-1,-4,
        -1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-4,
         0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3,-1,-2,-1,-4,
        -2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3, 0, 0,-1,-4,
        -1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3,-3,-3,-1,-4,
        -1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1,-4,-3,-1,-4,
        -1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2, 0, 1,-1,-4,
        -1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1,-3,-1,-1,-4,
        -2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1,-3,-3,-1,-4,
        -1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2,-2,-1,-2,-4,
         1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2, 0, 0, 0,-4,
         0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0,-1,-1, 0,-4,
        -3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3,-4,-3,-2,-4,
        -2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1,-3,-2,-1,-4,
         0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4,-3,-2,-1,-4,
        -2,-1, 3, 4,-3, 0, 1,-1, 0,-3,-4, 0,-3,-3,-2, 0,-1,-4,-3,-3, 4, 1,-1,-4,
        -1, 0, 0, 1,-3, 3, 4,-2, 0,-3,-3, 1,-1,-3,-1, 0,-1,-3,-2,-2, 1, 4,-1,-4,
         0,-1,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-2, 0, 0,-2,-1,-1,-1,-1,-1,-4,
        -4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4, 1
    };
    for (uint32_t i = 0u; i < 24u * 24u; i++) {
        out_mat_24x24[i] = (int32_t)m[i];
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Descriptor Validation
// ---------------------------------------------------------------------------

bm_status bm_bio_align_desc_check(const bm_bio_align_desc *desc)
{
    if (desc == NULL || desc->batch == 0u || desc->query_len == 0u ||
        desc->ref_len == 0u || desc->alphabet_size == 0u ||
        desc->alphabet_size > BM_BIO_MAX_ALPHABET || desc->gap_open < 0 ||
        desc->gap_extend < 0 || desc->gap_open > BIO_MAX_GAP_PEN ||
        desc->gap_extend > BIO_MAX_GAP_PEN) {
        return BM_ERR_ARG;
    }
    uint32_t qs = desc->query_stride == 0u ? desc->query_len : desc->query_stride;
    uint32_t rs = desc->ref_stride == 0u ? desc->ref_len : desc->ref_stride;
    if (qs < desc->query_len || rs < desc->ref_len) {
        return BM_ERR_ARG;
    }
    if (!check_bytes(desc->batch, qs, NULL) ||
        !check_bytes(desc->batch, rs, NULL) ||
        !check_bytes(desc->batch, sizeof(bm_bio_align_result), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_bio_myers_desc_check(const bm_bio_myers_desc *desc)
{
    if (desc == NULL || desc->batch == 0u || desc->query_len == 0u ||
        desc->ref_len == 0u || desc->alphabet_size > 256u ||
        (desc->mode != BM_BIO_MYERS_GLOBAL &&
         desc->mode != BM_BIO_MYERS_SEMIGLOBAL)) {
        return BM_ERR_ARG;
    }
    uint32_t qs = desc->query_stride == 0u ? desc->query_len : desc->query_stride;
    uint32_t rs = desc->ref_stride == 0u ? desc->ref_len : desc->ref_stride;
    if (qs < desc->query_len || rs < desc->ref_len) {
        return BM_ERR_ARG;
    }
    if (!check_bytes(desc->batch, qs, NULL) ||
        !check_bytes(desc->batch, rs, NULL) ||
        !check_bytes(desc->batch, sizeof(bm_bio_myers_result), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_bio_minimizer_desc_check(const bm_bio_minimizer_desc *desc)
{
    if (desc == NULL || desc->n_bases == 0u || desc->w == 0u ||
        desc->k == 0u || desc->k > BM_BIO_MAX_KMER_K) {
        return BM_ERR_ARG;
    }
    if (!check_bytes(desc->n_bases, 1u, NULL) ||
        !check_bytes(desc->out_cap, sizeof(bm_bio_minimizer), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_bio_kmer_desc_check(const bm_bio_kmer_desc *desc)
{
    if (desc == NULL || desc->n_bases == 0u || desc->k == 0u ||
        desc->k > BM_BIO_MAX_KMER_K) {
        return BM_ERR_ARG;
    }
    if (!check_bytes(desc->n_bases, 1u, NULL) ||
        !check_bytes(desc->out_cap, sizeof(uint64_t), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

size_t bm_bio_fm_index_bytes(uint32_t ref_len)
{
    if (ref_len == 0u || ref_len > BIO_MAX_FM_REF) {
        return 0u;
    }
    size_t n_blocks = (((size_t)ref_len + 1u) >> 6) + 1u;
    size_t bytes = 0u;
    if (!check_bytes(n_blocks + 1u, sizeof(bm_bio_fm_block), &bytes)) {
        return 0u;
    }
    return sizeof(bm_bio_fm_header) + n_blocks * sizeof(bm_bio_fm_block);
}

bm_status bm_bio_fm_count_desc_check(const bm_bio_fm_count_desc *desc)
{
    if (desc == NULL || desc->n_reads == 0u || desc->read_len == 0u ||
        desc->ref_len == 0u || desc->ref_len > BIO_MAX_FM_REF) {
        return BM_ERR_ARG;
    }
    uint32_t rs =
        desc->read_stride == 0u ? desc->read_len : desc->read_stride;
    if (rs < desc->read_len) {
        return BM_ERR_ARG;
    }
    if (!check_bytes(desc->n_reads, rs, NULL) ||
        !check_bytes(desc->n_reads, sizeof(bm_bio_fm_interval), NULL)) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// 1. Exact Affine-Gap Smith-Waterman & Needleman-Wunsch (CPU NEON)
// ---------------------------------------------------------------------------

typedef struct align_mat_props {
    int32_t min_sub;
    int32_t max_sub;
    int32_t match;
    int32_t mismatch;
    int uniform_diag;
    int sw_u16_safe;
    int nw_s16_safe;
    uint16_t sw_bias;
    int32_t go_ge;
} align_mat_props;

static align_mat_props analyze_score_mat(const bm_bio_align_desc *desc,
                                         const int32_t *score_mat)
{
    align_mat_props p = {0};
    uint32_t a = desc->alphabet_size;
    int32_t mn = score_mat[0], mx = score_mat[0];
    int32_t dval = score_mat[0];
    int32_t oval = (a > 1u) ? score_mat[1] : score_mat[0];
    int unif = 1;
    for (uint32_t i = 0u; i < a; i++) {
        for (uint32_t j = 0u; j < a; j++) {
            int32_t v = score_mat[i * a + j];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
            if (i == j) {
                if (v != dval) unif = 0;
            } else {
                if (v != oval) unif = 0;
            }
        }
    }
    p.min_sub = mn;
    p.max_sub = mx;
    p.match = dval;
    p.mismatch = oval;
    p.uniform_diag = unif;
    p.go_ge = desc->gap_open + desc->gap_extend;

    int64_t lmin = desc->query_len < desc->ref_len ? (int64_t)desc->query_len
                                                   : (int64_t)desc->ref_len;
    int64_t lsum = (int64_t)desc->query_len + (int64_t)desc->ref_len;
    int64_t bias = mn < 0 ? -(int64_t)mn : 0;
    int64_t mx_pos = mx > 0 ? (int64_t)mx : 0;
    int64_t abs_mn = mn < 0 ? -(int64_t)mn : (int64_t)mn;
    int64_t abs_mx = mx < 0 ? -(int64_t)mx : (int64_t)mx;
    int64_t max_abs_sub = abs_mn > abs_mx ? abs_mn : abs_mx;
    int64_t sw_peak = lmin * mx_pos + bias + (int64_t)p.go_ge;

    if (bias <= 16000 && p.go_ge <= 32000 && sw_peak <= 64000) {
        p.sw_u16_safe = 1;
        p.sw_bias = (uint16_t)bias;
    }

    int64_t step_neg =
        (int64_t)desc->gap_extend > abs_mn ? (int64_t)desc->gap_extend : abs_mn;
    int64_t nw_min_abs = (int64_t)desc->gap_open + lsum * step_neg;
    int64_t nw_max_abs = lmin * mx_pos;
    int64_t nw_bound =
        (nw_min_abs > nw_max_abs ? nw_min_abs : nw_max_abs) +
        (int64_t)p.go_ge + max_abs_sub;
    if (nw_bound <= 14000 && desc->gap_extend <= 2000 && p.go_ge <= 8000) {
        p.nw_s16_safe = 1;
    }
    return p;
}

static inline uint32_t clamp_sym(uint8_t s, uint32_t alpha)
{
    return (uint32_t)s < alpha ? (uint32_t)s : (alpha - 1u);
}

static void sw_scalar_i32_one(const uint8_t *q, uint32_t lq, const uint8_t *r,
                              uint32_t lr, uint32_t alpha,
                              const int32_t *score_mat, int32_t go_ge,
                              int32_t ge, int32_t *h_buf, int32_t *e_buf,
                              bm_bio_align_result *res)
{
    res->score = 0;
    res->query_end = 0u;
    res->ref_end = 0u;
    res->pad = 0u;
    if (lq == 0u || lr == 0u) {
        return;
    }
    memset(h_buf, 0, (size_t)lq * sizeof(int32_t));
    memset(e_buf, 0, (size_t)lq * sizeof(int32_t));

    int32_t best_h = 0;
    uint32_t best_i = 0u, best_j = 0u;
    for (uint32_t j = 0u; j < lr; j++) {
        uint32_t rsym = clamp_sym(r[j], alpha);
        int32_t h_diag = 0;
        int32_t f_cur = 0;
        int32_t col_max = 0;
        for (uint32_t i = 0u; i < lq; i++) {
            int32_t h_left = h_buf[i];
            int32_t e_left = e_buf[i];
            uint32_t qsym = clamp_sym(q[i], alpha);
            int32_t sub = score_mat[qsym * alpha + rsym];
            int32_t diag = h_diag + sub;
            int32_t h = diag > 0 ? diag : 0;
            if (e_left > h) h = e_left;
            if (f_cur > h) h = f_cur;
            h_diag = h_left;
            h_buf[i] = h;
            if (h > col_max) col_max = h;
            int32_t h_open = h - go_ge;
            if (h_open < 0) h_open = 0;
            int32_t e_ext = e_left - ge;
            e_buf[i] = e_ext > h_open ? e_ext : h_open;
            int32_t f_ext = f_cur - ge;
            f_cur = f_ext > h_open ? f_ext : h_open;
        }
        if (col_max > best_h) {
            best_h = col_max;
            best_j = j + 1u;
            for (uint32_t i = 0u; i < lq; i++) {
                if (h_buf[i] == col_max) {
                    best_i = i + 1u;
                    break;
                }
            }
        }
    }
    res->score = best_h;
    res->query_end = best_i;
    res->ref_end = best_j;
}

static void nw_scalar_i32_one(const uint8_t *q, uint32_t lq, const uint8_t *r,
                              uint32_t lr, uint32_t alpha,
                              const int32_t *score_mat, int32_t go, int32_t ge,
                              int32_t *h_buf, int32_t *e_buf,
                              bm_bio_align_result *res)
{
    res->query_end = lq;
    res->ref_end = lr;
    res->pad = 0u;
    if (lq == 0u && lr == 0u) {
        res->score = 0;
        return;
    }
    if (lq == 0u) {
        res->score = -(go + (int32_t)lr * ge);
        return;
    }
    if (lr == 0u) {
        res->score = -(go + (int32_t)lq * ge);
        return;
    }
    const int32_t go_ge = go + ge;
    for (uint32_t i = 0u; i < lq; i++) {
        h_buf[i] = -(go + (int32_t)(i + 1u) * ge);
        e_buf[i] = BIO_NEG_INF_I32;
    }
    for (uint32_t j = 0u; j < lr; j++) {
        uint32_t rsym = clamp_sym(r[j], alpha);
        int32_t h_diag = (j == 0u) ? 0 : -(go + (int32_t)j * ge);
        int32_t h_up = -(go + (int32_t)(j + 1u) * ge);
        int32_t f_cur = h_up - go_ge;
        for (uint32_t i = 0u; i < lq; i++) {
            int32_t h_left = h_buf[i];
            int32_t e_open = h_left - go_ge;
            int32_t e_ext = e_buf[i] - ge;
            int32_t e_cur = e_open > e_ext ? e_open : e_ext;
            e_buf[i] = e_cur;

            uint32_t qsym = clamp_sym(q[i], alpha);
            int32_t diag = h_diag + score_mat[qsym * alpha + rsym];
            int32_t h = diag;
            if (e_cur > h) h = e_cur;
            if (f_cur > h) h = f_cur;

            h_diag = h_left;
            h_buf[i] = h;

            int32_t f_open = h - go_ge;
            int32_t f_ext = f_cur - ge;
            f_cur = f_open > f_ext ? f_open : f_ext;
        }
    }
    res->score = h_buf[lq - 1u];
}

// Farrar striped NEON uint16x8_t Smith-Waterman with exact lazy F-loop.
static void sw_farrar_u16_one(const uint8_t *q, uint32_t lq, const uint8_t *r,
                              uint32_t lr, uint32_t alpha,
                              const int32_t *score_mat, uint16_t bias,
                              uint16_t go_ge, uint16_t ge, uint16_t *scratch,
                              bm_bio_align_result *res)
{
    res->score = 0;
    res->query_end = 0u;
    res->ref_end = 0u;
    res->pad = 0u;
    if (lq == 0u || lr == 0u) {
        return;
    }
    const uint32_t seg = (lq + 7u) / 8u;
    uint16_t *h_prev = scratch;
    uint16_t *h_cur = h_prev + seg * 8u;
    uint16_t *e_buf = h_cur + seg * 8u;
    uint16_t *valid_m = e_buf + seg * 8u;
    uint16_t *prof = valid_m + seg * 8u; // [alpha][seg * 8]

    memset(h_prev, 0, (size_t)seg * 8u * sizeof(uint16_t));
    memset(e_buf, 0, (size_t)seg * 8u * sizeof(uint16_t));

    for (uint32_t s = 0u; s < seg; s++) {
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t qi = k * seg + s;
            valid_m[s * 8u + k] = (qi < lq) ? 0xFFFFu : 0u;
        }
    }
    for (uint32_t c = 0u; c < alpha; c++) {
        uint16_t *pc = prof + (size_t)c * seg * 8u;
        for (uint32_t s = 0u; s < seg; s++) {
            for (uint32_t k = 0u; k < 8u; k++) {
                uint32_t qi = k * seg + s;
                if (qi < lq) {
                    uint32_t qsym = clamp_sym(q[qi], alpha);
                    pc[s * 8u + k] =
                        (uint16_t)(score_mat[qsym * alpha + c] + (int32_t)bias);
                } else {
                    pc[s * 8u + k] = 0u;
                }
            }
        }
    }

    const uint16x8_t v_zero = vdupq_n_u16(0u);
    const uint16x8_t v_bias = vdupq_n_u16(bias);
    const uint16x8_t v_goge = vdupq_n_u16(go_ge);
    const uint16x8_t v_ge = vdupq_n_u16(ge);

    uint16_t best_h = 0u;
    uint32_t best_i = 0u, best_j = 0u;

    for (uint32_t j = 0u; j < lr; j++) {
        uint32_t rsym = clamp_sym(r[j], alpha);
        const uint16_t *pc = prof + (size_t)rsym * seg * 8u;

        uint16x8_t vF = v_zero;
        uint16x8_t vH = vextq_u16(v_zero, vld1q_u16(h_prev + (seg - 1u) * 8u), 7);
        uint16x8_t vMaxCol = v_zero;

        for (uint32_t s = 0u; s < seg; s++) {
            uint16x8_t vm = vld1q_u16(valid_m + s * 8u);
            uint16x8_t vp = vld1q_u16(pc + s * 8u);
            vH = vqsubq_u16(vaddq_u16(vH, vp), v_bias);
            uint16x8_t vE = vld1q_u16(e_buf + s * 8u);
            vH = vmaxq_u16(vmaxq_u16(vH, vE), vF);
            vH = vandq_u16(vH, vm);
            vMaxCol = vmaxq_u16(vMaxCol, vH);
            vst1q_u16(h_cur + s * 8u, vH);

            uint16x8_t vH_open = vqsubq_u16(vH, v_goge);
            vst1q_u16(e_buf + s * 8u,
                      vandq_u16(vmaxq_u16(vH_open, vqsubq_u16(vE, v_ge)), vm));
            vF = vmaxq_u16(vH_open, vqsubq_u16(vF, v_ge));
            vH = vld1q_u16(h_prev + s * 8u);
        }

        // Exact lazy F-loop across stripe wrap boundaries.
        vF = vextq_u16(v_zero, vF, 7);
        for (int wrap = 0; wrap < 8 && vmaxvq_u16(vF) > 0u; wrap++) {
            int any = 0;
            for (uint32_t s = 0u; s < seg; s++) {
                uint16x8_t cur = vld1q_u16(h_cur + s * 8u);
                uint16x8_t cur_open = vqsubq_u16(cur, v_goge);
                if (vmaxvq_u16(vcgtq_u16(vF, cur_open)) == 0u) {
                    vF = v_zero;
                    break;
                }
                any = 1;
                uint16x8_t vm = vld1q_u16(valid_m + s * 8u);
                uint16x8_t upd = vandq_u16(vmaxq_u16(cur, vF), vm);
                vMaxCol = vmaxq_u16(vMaxCol, upd);
                vst1q_u16(h_cur + s * 8u, upd);

                uint16x8_t vE = vld1q_u16(e_buf + s * 8u);
                uint16x8_t upd_open = vqsubq_u16(upd, v_goge);
                vst1q_u16(e_buf + s * 8u,
                          vandq_u16(vmaxq_u16(vE, upd_open), vm));
                vF = vqsubq_u16(vF, v_ge);
                if (vmaxvq_u16(vF) == 0u) {
                    break;
                }
            }
            if (!any) {
                break;
            }
            vF = vextq_u16(v_zero, vF, 7);
        }

        uint16_t col_max = vmaxvq_u16(vMaxCol);
        if (col_max > best_h) {
            best_h = col_max;
            best_j = j + 1u;
            for (uint32_t i = 0u; i < lq; i++) {
                uint32_t k = i / seg;
                uint32_t s = i - k * seg;
                if (h_cur[s * 8u + k] == col_max) {
                    best_i = i + 1u;
                    break;
                }
            }
        }
        uint16_t *tmp = h_prev;
        h_prev = h_cur;
        h_cur = tmp;
    }

    res->score = (int32_t)best_h;
    res->query_end = best_i;
    res->ref_end = best_j;
}

// 16-way inter-sequence NEON Smith-Waterman (2 x uint16x8_t) for uniform-length
// DNA match/mismatch batches (hides vertical F latency across 2 vector groups).
static void sw_inter16_dna_u16(const uint8_t *queries, uint32_t q_stride,
                               const uint8_t *refs, uint32_t r_stride,
                               uint32_t lq, uint32_t lr, uint32_t alpha,
                               uint16_t match, uint16_t pen, uint16_t go_ge,
                               uint16_t ge, uint16_t *h_buf, uint16_t *e_buf,
                               uint16_t *q_pack, bm_bio_align_result *out16)
{
    // Transpose 16 queries into [lq][16] (two contiguous uint16x8_t per row).
    for (uint32_t i = 0u; i < lq; i++) {
        uint16_t *dst = q_pack + (size_t)i * 16u;
        for (uint32_t k = 0u; k < 16u; k++) {
            dst[k] = (uint16_t)clamp_sym(queries[(size_t)k * q_stride + i],
                                         alpha);
        }
    }
    memset(h_buf, 0, (size_t)lq * 16u * sizeof(uint16_t));
    memset(e_buf, 0, (size_t)lq * 16u * sizeof(uint16_t));

    const uint16x8_t v_zero = vdupq_n_u16(0u);
    const uint16x8_t v_match = vdupq_n_u16(match);
    const uint16x8_t v_pen = vdupq_n_u16(pen);
    const uint16x8_t v_goge = vdupq_n_u16(go_ge);
    const uint16x8_t v_ge = vdupq_n_u16(ge);

    uint16_t best_h[16] = {0};
    uint32_t best_i[16] = {0};
    uint32_t best_j[16] = {0};
    uint16x8_t v_best0 = v_zero;
    uint16x8_t v_best1 = v_zero;

    for (uint32_t j = 0u; j < lr; j++) {
        uint16_t rtmp[16];
        for (uint32_t k = 0u; k < 16u; k++) {
            rtmp[k] = (uint16_t)clamp_sym(refs[(size_t)k * r_stride + j], alpha);
        }
        uint16x8_t r0 = vld1q_u16(rtmp);
        uint16x8_t r1 = vld1q_u16(rtmp + 8u);

        uint16x8_t hd0 = v_zero, hd1 = v_zero;
        uint16x8_t f0 = v_zero, f1 = v_zero;
        uint16x8_t cm0 = v_zero, cm1 = v_zero;

        for (uint32_t i = 0u; i < lq; i++) {
            size_t off = (size_t)i * 16u;
            uint16x8_t q0 = vld1q_u16(q_pack + off);
            uint16x8_t q1 = vld1q_u16(q_pack + off + 8u);

            uint16x8_t hl0 = vld1q_u16(h_buf + off);
            uint16x8_t hl1 = vld1q_u16(h_buf + off + 8u);
            uint16x8_t el0 = vld1q_u16(e_buf + off);
            uint16x8_t el1 = vld1q_u16(e_buf + off + 8u);

            uint16x8_t eq0 = vceqq_u16(q0, r0);
            uint16x8_t eq1 = vceqq_u16(q1, r1);
            uint16x8_t d0 =
                vbslq_u16(eq0, vaddq_u16(hd0, v_match), vqsubq_u16(hd0, v_pen));
            uint16x8_t d1 =
                vbslq_u16(eq1, vaddq_u16(hd1, v_match), vqsubq_u16(hd1, v_pen));

            uint16x8_t h0 = vmaxq_u16(vmaxq_u16(d0, el0), f0);
            uint16x8_t h1 = vmaxq_u16(vmaxq_u16(d1, el1), f1);

            hd0 = hl0;
            hd1 = hl1;
            vst1q_u16(h_buf + off, h0);
            vst1q_u16(h_buf + off + 8u, h1);
            cm0 = vmaxq_u16(cm0, h0);
            cm1 = vmaxq_u16(cm1, h1);

            uint16x8_t ho0 = vqsubq_u16(h0, v_goge);
            uint16x8_t ho1 = vqsubq_u16(h1, v_goge);
            vst1q_u16(e_buf + off, vmaxq_u16(ho0, vqsubq_u16(el0, v_ge)));
            vst1q_u16(e_buf + off + 8u, vmaxq_u16(ho1, vqsubq_u16(el1, v_ge)));
            f0 = vmaxq_u16(ho0, vqsubq_u16(f0, v_ge));
            f1 = vmaxq_u16(ho1, vqsubq_u16(f1, v_ge));
        }

        uint16x8_t gt0 = vcgtq_u16(cm0, v_best0);
        uint16x8_t gt1 = vcgtq_u16(cm1, v_best1);
        if (vmaxvq_u16(vorrq_u16(gt0, gt1)) != 0u) {
            uint16_t ctmp[16];
            vst1q_u16(ctmp, cm0);
            vst1q_u16(ctmp + 8u, cm1);
            for (uint32_t k = 0u; k < 16u; k++) {
                if (ctmp[k] > best_h[k]) {
                    best_h[k] = ctmp[k];
                    best_j[k] = j + 1u;
                    for (uint32_t i = 0u; i < lq; i++) {
                        if (h_buf[(size_t)i * 16u + k] == ctmp[k]) {
                            best_i[k] = i + 1u;
                            break;
                        }
                    }
                }
            }
            v_best0 = vld1q_u16(best_h);
            v_best1 = vld1q_u16(best_h + 8u);
        }
    }

    for (uint32_t k = 0u; k < 16u; k++) {
        out16[k].score = (int32_t)best_h[k];
        out16[k].query_end = best_i[k];
        out16[k].ref_end = best_j[k];
        out16[k].pad = 0u;
    }
}

// 8-way inter-sequence NEON Smith-Waterman (uint16x8_t) for general substitution
// matrices (including 24-letter BLOSUM62 protein) with uniform lengths.
static void sw_inter8_gen_u16(const uint8_t *queries, uint32_t q_stride,
                              const uint8_t *refs, uint32_t r_stride,
                              uint32_t lq, uint32_t lr, uint32_t alpha,
                              const int32_t *score_mat, uint16_t bias,
                              uint16_t go_ge, uint16_t ge, uint16_t *h_buf,
                              uint16_t *e_buf, uint8_t *q_pack,
                              bm_bio_align_result *out8)
{
    uint16_t mat_u16[BM_BIO_MAX_ALPHABET * BM_BIO_MAX_ALPHABET];
    for (uint32_t q_i = 0u; q_i < alpha; q_i++) {
        for (uint32_t r_j = 0u; r_j < alpha; r_j++) {
            mat_u16[r_j * alpha + q_i] =
                (uint16_t)(score_mat[q_i * alpha + r_j] + (int32_t)bias);
        }
    }
    for (uint32_t i = 0u; i < lq; i++) {
        uint8_t *dst = q_pack + (size_t)i * 8u;
        for (uint32_t k = 0u; k < 8u; k++) {
            dst[k] = (uint8_t)clamp_sym(queries[(size_t)k * q_stride + i], alpha);
        }
    }
    memset(h_buf, 0, (size_t)lq * 8u * sizeof(uint16_t));
    memset(e_buf, 0, (size_t)lq * 8u * sizeof(uint16_t));

    const uint16x8_t v_zero = vdupq_n_u16(0u);
    const uint16x8_t v_bias = vdupq_n_u16(bias);
    const uint16x8_t v_goge = vdupq_n_u16(go_ge);
    const uint16x8_t v_ge = vdupq_n_u16(ge);

    uint16_t best_h[8] = {0};
    uint32_t best_i[8] = {0};
    uint32_t best_j[8] = {0};
    uint16x8_t v_best = v_zero;

    for (uint32_t j = 0u; j < lr; j++) {
        const uint16_t *rc[8];
        for (uint32_t k = 0u; k < 8u; k++) {
            uint32_t rs = clamp_sym(refs[(size_t)k * r_stride + j], alpha);
            rc[k] = mat_u16 + rs * alpha;
        }
        uint16x8_t hd = v_zero;
        uint16x8_t f = v_zero;
        uint16x8_t cm = v_zero;

        for (uint32_t i = 0u; i < lq; i++) {
            size_t off = (size_t)i * 8u;
            const uint8_t *qp = q_pack + off;
            uint16_t sv[8];
            for (uint32_t k = 0u; k < 8u; k++) {
                sv[k] = rc[k][qp[k]];
            }
            uint16x8_t hl = vld1q_u16(h_buf + off);
            uint16x8_t el = vld1q_u16(e_buf + off);
            uint16x8_t d = vqsubq_u16(vaddq_u16(hd, vld1q_u16(sv)), v_bias);
            uint16x8_t h = vmaxq_u16(vmaxq_u16(d, el), f);
            hd = hl;
            vst1q_u16(h_buf + off, h);
            cm = vmaxq_u16(cm, h);

            uint16x8_t ho = vqsubq_u16(h, v_goge);
            vst1q_u16(e_buf + off, vmaxq_u16(ho, vqsubq_u16(el, v_ge)));
            f = vmaxq_u16(ho, vqsubq_u16(f, v_ge));
        }

        if (vmaxvq_u16(vcgtq_u16(cm, v_best)) != 0u) {
            uint16_t ctmp[8];
            vst1q_u16(ctmp, cm);
            for (uint32_t k = 0u; k < 8u; k++) {
                if (ctmp[k] > best_h[k]) {
                    best_h[k] = ctmp[k];
                    best_j[k] = j + 1u;
                    for (uint32_t i = 0u; i < lq; i++) {
                        if (h_buf[(size_t)i * 8u + k] == ctmp[k]) {
                            best_i[k] = i + 1u;
                            break;
                        }
                    }
                }
            }
            v_best = vld1q_u16(best_h);
        }
    }

    for (uint32_t k = 0u; k < 8u; k++) {
        out8[k].score = (int32_t)best_h[k];
        out8[k].query_end = best_i[k];
        out8[k].ref_end = best_j[k];
        out8[k].pad = 0u;
    }
}

// 4-way inter-sequence int32x4_t overflow-safe NEON Smith-Waterman.
static void sw_inter4_i32(const uint8_t *queries, uint32_t q_stride,
                          const uint8_t *refs, uint32_t r_stride, uint32_t lq,
                          uint32_t lr, uint32_t alpha,
                          const int32_t *score_mat, int32_t go_ge, int32_t ge,
                          int32_t *h_buf, int32_t *e_buf, uint8_t *q_pack,
                          bm_bio_align_result *out4)
{
    for (uint32_t i = 0u; i < lq; i++) {
        for (uint32_t k = 0u; k < 4u; k++) {
            q_pack[(size_t)i * 4u + k] =
                (uint8_t)clamp_sym(queries[(size_t)k * q_stride + i], alpha);
        }
    }
    memset(h_buf, 0, (size_t)lq * 4u * sizeof(int32_t));
    memset(e_buf, 0, (size_t)lq * 4u * sizeof(int32_t));

    const int32x4_t v_zero = vdupq_n_s32(0);
    const int32x4_t v_goge = vdupq_n_s32(go_ge);
    const int32x4_t v_ge = vdupq_n_s32(ge);

    int32_t best_h[4] = {0};
    uint32_t best_i[4] = {0};
    uint32_t best_j[4] = {0};
    int32x4_t v_best = v_zero;

    for (uint32_t j = 0u; j < lr; j++) {
        uint32_t rs[4];
        for (uint32_t k = 0u; k < 4u; k++) {
            rs[k] = clamp_sym(refs[(size_t)k * r_stride + j], alpha);
        }
        int32x4_t hd = v_zero, f = v_zero, cm = v_zero;
        for (uint32_t i = 0u; i < lq; i++) {
            size_t off = (size_t)i * 4u;
            const uint8_t *qp = q_pack + off;
            int32_t sv[4] = {
                score_mat[(uint32_t)qp[0] * alpha + rs[0]],
                score_mat[(uint32_t)qp[1] * alpha + rs[1]],
                score_mat[(uint32_t)qp[2] * alpha + rs[2]],
                score_mat[(uint32_t)qp[3] * alpha + rs[3]],
            };
            int32x4_t hl = vld1q_s32(h_buf + off);
            int32x4_t el = vld1q_s32(e_buf + off);
            int32x4_t d = vmaxq_s32(vaddq_s32(hd, vld1q_s32(sv)), v_zero);
            int32x4_t h = vmaxq_s32(vmaxq_s32(d, el), f);
            hd = hl;
            vst1q_s32(h_buf + off, h);
            cm = vmaxq_s32(cm, h);

            int32x4_t ho = vmaxq_s32(vsubq_s32(h, v_goge), v_zero);
            vst1q_s32(e_buf + off, vmaxq_s32(ho, vsubq_s32(el, v_ge)));
            f = vmaxq_s32(ho, vsubq_s32(f, v_ge));
        }
        if (vmaxvq_u32(vcgtq_s32(cm, v_best)) != 0u) {
            int32_t ctmp[4];
            vst1q_s32(ctmp, cm);
            for (uint32_t k = 0u; k < 4u; k++) {
                if (ctmp[k] > best_h[k]) {
                    best_h[k] = ctmp[k];
                    best_j[k] = j + 1u;
                    for (uint32_t i = 0u; i < lq; i++) {
                        if (h_buf[(size_t)i * 4u + k] == ctmp[k]) {
                            best_i[k] = i + 1u;
                            break;
                        }
                    }
                }
            }
            v_best = vld1q_s32(best_h);
        }
    }

    for (uint32_t k = 0u; k < 4u; k++) {
        out4[k].score = best_h[k];
        out4[k].query_end = best_i[k];
        out4[k].ref_end = best_j[k];
        out4[k].pad = 0u;
    }
}

// 8-way inter-sequence int16x8_t Needleman-Wunsch for uniform lengths.
static void nw_inter8_s16(const uint8_t *queries, uint32_t q_stride,
                          const uint8_t *refs, uint32_t r_stride, uint32_t lq,
                          uint32_t lr, uint32_t alpha,
                          const int32_t *score_mat, int16_t go, int16_t ge,
                          int uniform_diag, int16_t match, int16_t mismatch,
                          int16_t *h_buf, int16_t *e_buf, uint8_t *q_pack,
                          bm_bio_align_result *out8)
{
    int16_t mat_s16[BM_BIO_MAX_ALPHABET * BM_BIO_MAX_ALPHABET];
    if (!uniform_diag) {
        for (uint32_t q_i = 0u; q_i < alpha; q_i++) {
            for (uint32_t r_j = 0u; r_j < alpha; r_j++) {
                mat_s16[r_j * alpha + q_i] =
                    (int16_t)score_mat[q_i * alpha + r_j];
            }
        }
    }
    for (uint32_t i = 0u; i < lq; i++) {
        for (uint32_t k = 0u; k < 8u; k++) {
            q_pack[(size_t)i * 8u + k] =
                (uint8_t)clamp_sym(queries[(size_t)k * q_stride + i], alpha);
        }
    }
    const int16_t go_ge = (int16_t)(go + ge);
    const int16x8_t v_goge = vdupq_n_s16(go_ge);
    const int16x8_t v_ge = vdupq_n_s16(ge);
    const int16x8_t v_match = vdupq_n_s16(match);
    const int16x8_t v_mis = vdupq_n_s16(mismatch);

    for (uint32_t i = 0u; i < lq; i++) {
        int16_t init_h = (int16_t)(-(go + (int16_t)(i + 1u) * ge));
        vst1q_s16(h_buf + (size_t)i * 8u, vdupq_n_s16(init_h));
        vst1q_s16(e_buf + (size_t)i * 8u, vdupq_n_s16(BIO_NEG_INF_I16));
    }

    for (uint32_t j = 0u; j < lr; j++) {
        int16_t h_d0 = (j == 0u) ? 0 : (int16_t)(-(go + (int16_t)j * ge));
        int16_t h_u0 = (int16_t)(-(go + (int16_t)(j + 1u) * ge));
        int16x8_t hd = vdupq_n_s16(h_d0);
        int16x8_t f = vdupq_n_s16((int16_t)(h_u0 - go_ge));

        if (uniform_diag) {
            int16_t rtmp[8];
            for (uint32_t k = 0u; k < 8u; k++) {
                rtmp[k] = (int16_t)clamp_sym(refs[(size_t)k * r_stride + j],
                                             alpha);
            }
            int16x8_t vr = vld1q_s16(rtmp);
            for (uint32_t i = 0u; i < lq; i++) {
                size_t off = (size_t)i * 8u;
                int16x8_t vq = vreinterpretq_s16_u16(
                    vmovl_u8(vld1_u8(q_pack + off)));
                int16x8_t hl = vld1q_s16(h_buf + off);
                int16x8_t el = vld1q_s16(e_buf + off);
                int16x8_t ec =
                    vmaxq_s16(vqsubq_s16(hl, v_goge), vqsubq_s16(el, v_ge));
                vst1q_s16(e_buf + off, ec);

                uint16x8_t eq = vceqq_s16(vq, vr);
                int16x8_t sub = vbslq_s16(eq, v_match, v_mis);
                int16x8_t h = vmaxq_s16(vmaxq_s16(vaddq_s16(hd, sub), ec), f);
                hd = hl;
                vst1q_s16(h_buf + off, h);
                f = vmaxq_s16(vqsubq_s16(h, v_goge), vqsubq_s16(f, v_ge));
            }
        } else {
            const int16_t *rc[8];
            for (uint32_t k = 0u; k < 8u; k++) {
                uint32_t rs = clamp_sym(refs[(size_t)k * r_stride + j], alpha);
                rc[k] = mat_s16 + rs * alpha;
            }
            for (uint32_t i = 0u; i < lq; i++) {
                size_t off = (size_t)i * 8u;
                const uint8_t *qp = q_pack + off;
                int16_t sv[8];
                for (uint32_t k = 0u; k < 8u; k++) {
                    sv[k] = rc[k][qp[k]];
                }
                int16x8_t hl = vld1q_s16(h_buf + off);
                int16x8_t el = vld1q_s16(e_buf + off);
                int16x8_t ec =
                    vmaxq_s16(vqsubq_s16(hl, v_goge), vqsubq_s16(el, v_ge));
                vst1q_s16(e_buf + off, ec);

                int16x8_t h =
                    vmaxq_s16(vmaxq_s16(vaddq_s16(hd, vld1q_s16(sv)), ec), f);
                hd = hl;
                vst1q_s16(h_buf + off, h);
                f = vmaxq_s16(vqsubq_s16(h, v_goge), vqsubq_s16(f, v_ge));
            }
        }
    }

    int16_t last[8];
    vst1q_s16(last, vld1q_s16(h_buf + (size_t)(lq - 1u) * 8u));
    for (uint32_t k = 0u; k < 8u; k++) {
        out8[k].score = (int32_t)last[k];
        out8[k].query_end = lq;
        out8[k].ref_end = lr;
        out8[k].pad = 0u;
    }
}

// 4-way inter-sequence int32x4_t overflow-safe Needleman-Wunsch.
static void nw_inter4_i32(const uint8_t *queries, uint32_t q_stride,
                          const uint8_t *refs, uint32_t r_stride, uint32_t lq,
                          uint32_t lr, uint32_t alpha,
                          const int32_t *score_mat, int32_t go, int32_t ge,
                          int32_t *h_buf, int32_t *e_buf, uint8_t *q_pack,
                          bm_bio_align_result *out4)
{
    for (uint32_t i = 0u; i < lq; i++) {
        for (uint32_t k = 0u; k < 4u; k++) {
            q_pack[(size_t)i * 4u + k] =
                (uint8_t)clamp_sym(queries[(size_t)k * q_stride + i], alpha);
        }
    }
    const int32_t go_ge = go + ge;
    const int32x4_t v_goge = vdupq_n_s32(go_ge);
    const int32x4_t v_ge = vdupq_n_s32(ge);
    for (uint32_t i = 0u; i < lq; i++) {
        vst1q_s32(h_buf + (size_t)i * 4u,
                  vdupq_n_s32(-(go + (int32_t)(i + 1u) * ge)));
        vst1q_s32(e_buf + (size_t)i * 4u, vdupq_n_s32(BIO_NEG_INF_I32));
    }
    for (uint32_t j = 0u; j < lr; j++) {
        int32_t h_d0 = (j == 0u) ? 0 : -(go + (int32_t)j * ge);
        int32_t h_u0 = -(go + (int32_t)(j + 1u) * ge);
        int32x4_t hd = vdupq_n_s32(h_d0);
        int32x4_t f = vdupq_n_s32(h_u0 - go_ge);
        uint32_t rs[4];
        for (uint32_t k = 0u; k < 4u; k++) {
            rs[k] = clamp_sym(refs[(size_t)k * r_stride + j], alpha);
        }
        for (uint32_t i = 0u; i < lq; i++) {
            size_t off = (size_t)i * 4u;
            const uint8_t *qp = q_pack + off;
            int32_t sv[4] = {
                score_mat[(uint32_t)qp[0] * alpha + rs[0]],
                score_mat[(uint32_t)qp[1] * alpha + rs[1]],
                score_mat[(uint32_t)qp[2] * alpha + rs[2]],
                score_mat[(uint32_t)qp[3] * alpha + rs[3]],
            };
            int32x4_t hl = vld1q_s32(h_buf + off);
            int32x4_t el = vld1q_s32(e_buf + off);
            int32x4_t ec =
                vmaxq_s32(vsubq_s32(hl, v_goge), vsubq_s32(el, v_ge));
            vst1q_s32(e_buf + off, ec);
            int32x4_t h =
                vmaxq_s32(vmaxq_s32(vaddq_s32(hd, vld1q_s32(sv)), ec), f);
            hd = hl;
            vst1q_s32(h_buf + off, h);
            f = vmaxq_s32(vsubq_s32(h, v_goge), vsubq_s32(f, v_ge));
        }
    }
    int32_t last[4];
    vst1q_s32(last, vld1q_s32(h_buf + (size_t)(lq - 1u) * 4u));
    for (uint32_t k = 0u; k < 4u; k++) {
        out4[k].score = last[k];
        out4[k].query_end = lq;
        out4[k].ref_end = lr;
        out4[k].pad = 0u;
    }
}

typedef struct align_job {
    const bm_bio_align_desc *desc;
    const uint8_t *queries;
    const uint32_t *q_lens;
    const uint8_t *refs;
    const uint32_t *r_lens;
    const int32_t *score_mat;
    bm_bio_align_result *out;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t q_stride;
    uint32_t r_stride;
    int is_nw;
    align_mat_props props;
    uint32_t n_threads;
    uint8_t *scratch_base;
    size_t per_thread_bytes;
} align_job;

static void align_worker(void *vctx, uint32_t tid)
{
    align_job *job = (align_job *)vctx;
    uint32_t total = job->b_end - job->b_start;
    uint32_t p0 =
        job->b_start + (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    uint32_t p1 = job->b_start +
                  (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    if (p0 >= p1) {
        return;
    }

    const bm_bio_align_desc *d = job->desc;
    const uint32_t lq = d->query_len;
    const uint32_t lr = d->ref_len;
    const uint32_t qs = job->q_stride;
    const uint32_t rs = job->r_stride;
    const uint32_t alpha = d->alphabet_size;
    const align_mat_props *pr = &job->props;
    uint8_t *ws = job->scratch_base + (size_t)tid * job->per_thread_bytes;

    // Fast uniform-length inter-sequence SIMD path
    if (job->q_lens == NULL && job->r_lens == NULL) {
        uint32_t b = p0;
        if (!job->is_nw) {
            if (pr->max_sub <= 0) {
                memset(job->out + p0, 0,
                       (size_t)(p1 - p0) * sizeof(bm_bio_align_result));
                return;
            }
            if (pr->sw_u16_safe && pr->uniform_diag && pr->match >= 0 &&
                pr->mismatch <= 0 && alpha <= 4u) {
                uint16_t *hb = (uint16_t *)ws;
                uint16_t *eb = hb + (size_t)lq * 16u;
                uint16_t *qp = eb + (size_t)lq * 16u;
                uint16_t pen = (uint16_t)(-pr->mismatch);
                for (; b + 16u <= p1; b += 16u) {
                    sw_inter16_dna_u16(job->queries + (size_t)b * qs, qs,
                                       job->refs + (size_t)b * rs, rs, lq, lr,
                                       alpha, (uint16_t)pr->match, pen,
                                       (uint16_t)pr->go_ge,
                                       (uint16_t)d->gap_extend, hb, eb, qp,
                                       job->out + b);
                }
            }
            if (pr->sw_u16_safe) {
                uint16_t *hb = (uint16_t *)ws;
                uint16_t *eb = hb + (size_t)lq * 8u;
                uint8_t *qp = (uint8_t *)(eb + (size_t)lq * 8u);
                for (; b + 8u <= p1; b += 8u) {
                    sw_inter8_gen_u16(job->queries + (size_t)b * qs, qs,
                                      job->refs + (size_t)b * rs, rs, lq, lr,
                                      alpha, job->score_mat, pr->sw_bias,
                                      (uint16_t)pr->go_ge,
                                      (uint16_t)d->gap_extend, hb, eb, qp,
                                      job->out + b);
                }
                for (; b < p1; b++) {
                    if (lq >= 16u) {
                        sw_farrar_u16_one(
                            job->queries + (size_t)b * qs, lq,
                            job->refs + (size_t)b * rs, lr, alpha,
                            job->score_mat, pr->sw_bias, (uint16_t)pr->go_ge,
                            (uint16_t)d->gap_extend, (uint16_t *)ws,
                            job->out + b);
                    } else {
                        int32_t *h32 = (int32_t *)ws;
                        int32_t *e32 = h32 + lq;
                        sw_scalar_i32_one(job->queries + (size_t)b * qs, lq,
                                          job->refs + (size_t)b * rs, lr, alpha,
                                          job->score_mat, pr->go_ge,
                                          d->gap_extend, h32, e32,
                                          job->out + b);
                    }
                }
            } else {
                int32_t *hb = (int32_t *)ws;
                int32_t *eb = hb + (size_t)lq * 4u;
                uint8_t *qp = (uint8_t *)(eb + (size_t)lq * 4u);
                for (; b + 4u <= p1; b += 4u) {
                    sw_inter4_i32(job->queries + (size_t)b * qs, qs,
                                  job->refs + (size_t)b * rs, rs, lq, lr, alpha,
                                  job->score_mat, pr->go_ge, d->gap_extend, hb,
                                  eb, qp, job->out + b);
                }
                for (; b < p1; b++) {
                    sw_scalar_i32_one(job->queries + (size_t)b * qs, lq,
                                      job->refs + (size_t)b * rs, lr, alpha,
                                      job->score_mat, pr->go_ge, d->gap_extend,
                                      hb, eb, job->out + b);
                }
            }
        } else {
            if (pr->nw_s16_safe) {
                int16_t *hb = (int16_t *)ws;
                int16_t *eb = hb + (size_t)lq * 8u;
                uint8_t *qp = (uint8_t *)(eb + (size_t)lq * 8u);
                for (; b + 8u <= p1; b += 8u) {
                    nw_inter8_s16(job->queries + (size_t)b * qs, qs,
                                  job->refs + (size_t)b * rs, rs, lq, lr, alpha,
                                  job->score_mat, (int16_t)d->gap_open,
                                  (int16_t)d->gap_extend, pr->uniform_diag,
                                  (int16_t)pr->match, (int16_t)pr->mismatch, hb,
                                  eb, qp, job->out + b);
                }
            } else {
                int32_t *hb = (int32_t *)ws;
                int32_t *eb = hb + (size_t)lq * 4u;
                uint8_t *qp = (uint8_t *)(eb + (size_t)lq * 4u);
                for (; b + 4u <= p1; b += 4u) {
                    nw_inter4_i32(job->queries + (size_t)b * qs, qs,
                                  job->refs + (size_t)b * rs, rs, lq, lr, alpha,
                                  job->score_mat, d->gap_open, d->gap_extend,
                                  hb, eb, qp, job->out + b);
                }
            }
            int32_t *h32 = (int32_t *)ws;
            int32_t *e32 = h32 + lq;
            for (; b < p1; b++) {
                nw_scalar_i32_one(job->queries + (size_t)b * qs, lq,
                                  job->refs + (size_t)b * rs, lr, alpha,
                                  job->score_mat, d->gap_open, d->gap_extend,
                                  h32, e32, job->out + b);
            }
        }
        return;
    }

    // Variable-length per-pair path
    int32_t *h32 = (int32_t *)ws;
    int32_t *e32 = h32 + lq;
    for (uint32_t b = p0; b < p1; b++) {
        uint32_t ql = job->q_lens != NULL ? job->q_lens[b] : lq;
        uint32_t rl = job->r_lens != NULL ? job->r_lens[b] : lr;
        if (ql > lq) ql = lq;
        if (rl > lr) rl = lr;
        if (!job->is_nw) {
            if (pr->sw_u16_safe && ql >= 16u && rl > 0u) {
                sw_farrar_u16_one(job->queries + (size_t)b * qs, ql,
                                  job->refs + (size_t)b * rs, rl, alpha,
                                  job->score_mat, pr->sw_bias,
                                  (uint16_t)pr->go_ge, (uint16_t)d->gap_extend,
                                  (uint16_t *)ws, job->out + b);
            } else {
                sw_scalar_i32_one(job->queries + (size_t)b * qs, ql,
                                  job->refs + (size_t)b * rs, rl, alpha,
                                  job->score_mat, pr->go_ge, d->gap_extend, h32,
                                  e32, job->out + b);
            }
        } else {
            nw_scalar_i32_one(job->queries + (size_t)b * qs, ql,
                              job->refs + (size_t)b * rs, rl, alpha,
                              job->score_mat, d->gap_open, d->gap_extend, h32,
                              e32, job->out + b);
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_bio_align_range(
    const bm_bio_align_desc *desc, const uint8_t *queries,
    const uint32_t *q_lens, const uint8_t *refs, const uint32_t *r_lens,
    const int32_t *score_mat, bm_bio_align_result *out, uint32_t b_start,
    uint32_t b_end, int is_nw, uint32_t threads)
{
    if (b_start >= b_end) {
        return BM_OK;
    }
    const uint32_t qs =
        desc->query_stride == 0u ? desc->query_len : desc->query_stride;
    const uint32_t rs =
        desc->ref_stride == 0u ? desc->ref_len : desc->ref_stride;
    const align_mat_props props = analyze_score_mat(desc, score_mat);

    const uint32_t count = b_end - b_start;
    const uint64_t cells =
        (uint64_t)count * (uint64_t)desc->query_len * (uint64_t)desc->ref_len;
    const uint32_t nt = (cells < 262144ull)
                            ? 1u
                            : resolve_threads(threads, count, 1u);

    // Per-thread scratch: largest of inter16 (48*lq*2), Farrar ((4+alpha)*seg*16),
    // or inter4_i32 (36*lq).
    size_t lq = desc->query_len;
    size_t seg = (lq + 7u) / 8u;
    size_t need_inter16 = lq * 48u * sizeof(uint16_t);
    size_t need_farrar =
        (4u + (size_t)desc->alphabet_size) * seg * 8u * sizeof(uint16_t);
    size_t need_i32 = lq * 8u * sizeof(int32_t) + lq * 4u;
    size_t per_t = need_inter16;
    if (need_farrar > per_t) per_t = need_farrar;
    if (need_i32 > per_t) per_t = need_i32;
    per_t = align128(per_t < 256u ? 256u : per_t);

    size_t tot_ws = 0u;
    if (mul_overflow_sz(per_t, nt, &tot_ws)) {
        return BM_ERR_MEMORY;
    }
    int slot = -1;
    uint8_t *ws = (uint8_t *)bio_scratch_borrow(tot_ws, &slot);
    if (ws == NULL) {
        return BM_ERR_MEMORY;
    }

    align_job job = {
        .desc = desc,
        .queries = queries,
        .q_lens = q_lens,
        .refs = refs,
        .r_lens = r_lens,
        .score_mat = score_mat,
        .out = out,
        .b_start = b_start,
        .b_end = b_end,
        .q_stride = qs,
        .r_stride = rs,
        .is_nw = is_nw,
        .props = props,
        .n_threads = nt,
        .scratch_base = ws,
        .per_thread_bytes = per_t,
    };
    if (nt <= 1u) {
        align_worker(&job, 0u);
    } else {
        bm_sme_pool_run(align_worker, &job, nt);
    }
    bio_scratch_return(ws, slot);
    return BM_OK;
}

static bm_status cpu_bio_align_common(
    const bm_bio_align_desc *desc, const uint8_t *queries,
    const uint32_t *q_lens, const uint8_t *refs, const uint32_t *r_lens,
    const int32_t *score_mat, bm_bio_align_result *out, int is_nw,
    uint32_t threads)
{
    bm_status st = bm_bio_align_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_BIO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (queries == NULL || refs == NULL || score_mat == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    size_t qs = desc->query_stride == 0u ? desc->query_len : desc->query_stride;
    size_t rs = desc->ref_stride == 0u ? desc->ref_len : desc->ref_stride;
    size_t q_bytes = (size_t)desc->batch * qs;
    size_t r_bytes = (size_t)desc->batch * rs;
    size_t m_bytes =
        (size_t)desc->alphabet_size * desc->alphabet_size * sizeof(int32_t);
    size_t o_bytes = (size_t)desc->batch * sizeof(bm_bio_align_result);
    if (ptrs_overlap(out, o_bytes, queries, q_bytes) ||
        ptrs_overlap(out, o_bytes, refs, r_bytes) ||
        ptrs_overlap(out, o_bytes, score_mat, m_bytes) ||
        ptrs_overlap(out, o_bytes, q_lens,
                     (size_t)desc->batch * sizeof(uint32_t)) ||
        ptrs_overlap(out, o_bytes, r_lens,
                     (size_t)desc->batch * sizeof(uint32_t))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_bio_align_range(desc, queries, q_lens, refs, r_lens,
                                  score_mat, out, 0u, desc->batch, is_nw,
                                  threads);
}

bm_status bm_cpu_bio_sw_score(const bm_bio_align_desc *desc,
                              const uint8_t *queries, const uint32_t *q_lens,
                              const uint8_t *refs, const uint32_t *r_lens,
                              const int32_t *score_mat,
                              bm_bio_align_result *out, uint32_t threads)
{
    return cpu_bio_align_common(desc, queries, q_lens, refs, r_lens, score_mat,
                                out, 0, threads);
}

bm_status bm_cpu_bio_nw_score(const bm_bio_align_desc *desc,
                              const uint8_t *queries, const uint32_t *q_lens,
                              const uint8_t *refs, const uint32_t *r_lens,
                              const int32_t *score_mat,
                              bm_bio_align_result *out, uint32_t threads)
{
    return cpu_bio_align_common(desc, queries, q_lens, refs, r_lens, score_mat,
                                out, 1, threads);
}

// ---------------------------------------------------------------------------
// 2. Exact Multi-Word 64-Bit Bit-Parallel Myers Edit Distance (CPU NEON + GPR)
// ---------------------------------------------------------------------------

// Branchless 64-bit scalar & NEON Myers step macros (zero NEON->GPR stalls).
static inline uint64x2_t neon_not_u64(uint64x2_t x)
{
    return vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64(x)));
}

#define MYERS_STEP_U64_BL(pv, mv, eq, ph_in, mh_in, ph_out, mh_out, is_last,   \
                          top_bit, score_var)                                  \
    do {                                                                       \
        uint64_t Xv_ = (eq) | (mv);                                            \
        uint64_t Eqm_ = (eq) | (mh_in);                                        \
        uint64_t Xh_ = (((Eqm_ & (pv)) + (pv)) ^ (pv)) | Eqm_;                 \
        uint64_t Ph_ = (mv) | ~(Xh_ | (pv));                                   \
        uint64_t Mh_ = (pv) & Xh_;                                             \
        (ph_out) = Ph_ >> 63;                                                  \
        (mh_out) = Mh_ >> 63;                                                  \
        if (is_last) {                                                         \
            (score_var) += (uint32_t)((Ph_ >> (top_bit)) & 1ull);              \
            (score_var) -= (uint32_t)((Mh_ >> (top_bit)) & 1ull);              \
        }                                                                      \
        uint64_t Phs_ = (Ph_ << 1) | (ph_in);                                  \
        uint64_t Mhs_ = (Mh_ << 1) | (mh_in);                                  \
        (pv) = Mhs_ | ~(Xv_ | Phs_);                                           \
        (mv) = Phs_ & Xv_;                                                     \
    } while (0)

#define MYERS_STEP_U64(pv, mv, eq, ph_in, mh_in, ph_out, mh_out, is_last,      \
                       top_mask, score_var)                                    \
    do {                                                                       \
        uint64_t Xv_ = (eq) | (mv);                                            \
        uint64_t Eqm_ = (eq) | (mh_in);                                        \
        uint64_t Xh_ = (((Eqm_ & (pv)) + (pv)) ^ (pv)) | Eqm_;                 \
        uint64_t Ph_ = (mv) | ~(Xh_ | (pv));                                   \
        uint64_t Mh_ = (pv) & Xh_;                                             \
        (ph_out) = Ph_ >> 63;                                                  \
        (mh_out) = Mh_ >> 63;                                                  \
        if (is_last) {                                                         \
            if (Ph_ & (top_mask)) (score_var)++;                               \
            else if (Mh_ & (top_mask)) (score_var)--;                          \
        }                                                                      \
        uint64_t Phs_ = (Ph_ << 1) | (ph_in);                                  \
        uint64_t Mhs_ = (Mh_ << 1) | (mh_in);                                  \
        (pv) = Mhs_ | ~(Xv_ | Phs_);                                           \
        (mv) = Phs_ & Xv_;                                                     \
    } while (0)

#define MYERS_STEP_NEON_BL(pv, mv, qlv, qhv, inv0, inv1, ph_in, mh_in,         \
                           is_last, v_top, v_sc)                               \
    do {                                                                       \
        uint64x2_t eq_ =                                                       \
            vandq_u64(veorq_u64((qlv), (inv0)), veorq_u64((qhv), (inv1)));     \
        uint64x2_t Xv_ = vorrq_u64(eq_, (mv));                                 \
        uint64x2_t Eqm_ = vorrq_u64(eq_, (mh_in));                             \
        uint64x2_t Xh_ = vorrq_u64(                                            \
            veorq_u64(vaddq_u64(vandq_u64(Eqm_, (pv)), (pv)), (pv)), Eqm_);    \
        uint64x2_t Ph_ = vorrq_u64((mv), neon_not_u64(vorrq_u64(Xh_, (pv))));  \
        uint64x2_t Mh_ = vandq_u64((pv), Xh_);                                 \
        if (is_last) {                                                         \
            uint64x2_t pm_ = vceqq_u64(vandq_u64(Ph_, (v_top)), (v_top));      \
            uint64x2_t mm_ = vceqq_u64(vandq_u64(Mh_, (v_top)), (v_top));      \
            (v_sc) = vaddq_u64(vsubq_u64((v_sc), pm_), mm_);                   \
        }                                                                      \
        uint64x2_t pho_ = vshrq_n_u64(Ph_, 63);                                \
        uint64x2_t mho_ = vshrq_n_u64(Mh_, 63);                                \
        uint64x2_t Phs_ = vorrq_u64(vshlq_n_u64(Ph_, 1), (ph_in));             \
        uint64x2_t Mhs_ = vorrq_u64(vshlq_n_u64(Mh_, 1), (mh_in));             \
        (pv) = vorrq_u64(Mhs_, neon_not_u64(vorrq_u64(Xv_, Phs_)));            \
        (mv) = vandq_u64(Phs_, Xv_);                                           \
        (ph_in) = pho_;                                                        \
        (mh_in) = mho_;                                                        \
    } while (0)

static const uint64_t g_myers_inv0[4] = {~0ull, 0ull, ~0ull, 0ull};
static const uint64_t g_myers_inv1[4] = {~0ull, ~0ull, 0ull, 0ull};

// Zero-spill compile-time-unrolled 6-way (2x NEON uint64x2_t + 2x GPR) DNA
// Myers for NW in {1, 2, 3, 4} (Lq <= 256).
#define DEFINE_MYERS_DNA_6WAY(KNAME, NW)                                       \
    static void KNAME(const uint8_t *queries, uint32_t q_stride,               \
                      const uint8_t *refs, uint32_t r_stride, uint32_t lq,     \
                      uint32_t lr, int semiglobal, bm_bio_myers_result *out6)  \
    {                                                                          \
        const uint32_t top_bit = (lq - 1u) & 63u;                              \
        const uint64_t top_mask = 1ull << top_bit;                             \
        uint64_t ql[6][NW];                                                    \
        uint64_t qh[6][NW];                                                    \
        memset(ql, 0, sizeof ql);                                              \
        memset(qh, 0, sizeof qh);                                              \
        for (uint32_t p = 0u; p < 6u; p++) {                                   \
            const uint8_t *q = queries + (size_t)p * q_stride;                 \
            for (uint32_t i = 0u; i < lq; i++) {                               \
                uint8_t s = q[i] & 3u;                                         \
                uint32_t w = i >> 6;                                           \
                uint64_t bit = 1ull << (i & 63u);                              \
                if (s & 1u) ql[p][w] |= bit;                                   \
                if (s & 2u) qh[p][w] |= bit;                                   \
            }                                                                  \
        }                                                                      \
        uint64x2_t vqlA[NW], vqhA[NW], vqlB[NW], vqhB[NW];                     \
        uint64x2_t pvA[NW], mvA[NW], pvB[NW], mvB[NW];                         \
        uint64_t pvC[NW], mvC[NW], pvD[NW], mvD[NW];                           \
        const uint64x2_t v_ones = vdupq_n_u64(~0ull);                          \
        const uint64x2_t v_zero = vdupq_n_u64(0ull);                           \
        const uint64x2_t v_ph0 = vdupq_n_u64(semiglobal ? 0ull : 1ull);        \
        const uint64x2_t v_top = vdupq_n_u64(top_mask);                        \
        for (uint32_t w = 0u; w < (NW); w++) {                                 \
            uint64_t a0[2] = {ql[0][w], ql[1][w]};                             \
            uint64_t a1[2] = {qh[0][w], qh[1][w]};                             \
            uint64_t b0[2] = {ql[2][w], ql[3][w]};                             \
            uint64_t b1[2] = {qh[2][w], qh[3][w]};                             \
            vqlA[w] = vld1q_u64(a0);                                           \
            vqhA[w] = vld1q_u64(a1);                                           \
            vqlB[w] = vld1q_u64(b0);                                           \
            vqhB[w] = vld1q_u64(b1);                                           \
            pvA[w] = v_ones;                                                   \
            mvA[w] = v_zero;                                                   \
            pvB[w] = v_ones;                                                   \
            mvB[w] = v_zero;                                                   \
            pvC[w] = ~0ull;                                                    \
            mvC[w] = 0ull;                                                     \
            pvD[w] = ~0ull;                                                    \
            mvD[w] = 0ull;                                                     \
        }                                                                      \
        uint64x2_t scA = vdupq_n_u64(lq), bestA = scA, endA = v_zero;          \
        uint64x2_t scB = vdupq_n_u64(lq), bestB = scB, endB = v_zero;          \
        uint32_t scC = lq, bestC = lq, endC = 0u;                              \
        uint32_t scD = lq, bestD = lq, endD = 0u;                              \
        const uint64_t init_ph = semiglobal ? 0ull : 1ull;                     \
        const uint8_t *r0 = refs;                                              \
        const uint8_t *r1 = refs + r_stride;                                   \
        const uint8_t *r2 = refs + (size_t)2u * r_stride;                      \
        const uint8_t *r3 = refs + (size_t)3u * r_stride;                      \
        const uint8_t *r4 = refs + (size_t)4u * r_stride;                      \
        const uint8_t *r5 = refs + (size_t)5u * r_stride;                      \
        for (uint32_t j = 0u; j < lr; j++) {                                   \
            uint8_t c0 = r0[j] & 3u, c1 = r1[j] & 3u;                          \
            uint8_t c2 = r2[j] & 3u, c3 = r3[j] & 3u;                          \
            uint8_t c4 = r4[j] & 3u, c5 = r5[j] & 3u;                          \
            uint64_t ia0[2] = {g_myers_inv0[c0], g_myers_inv0[c1]};            \
            uint64_t ia1[2] = {g_myers_inv1[c0], g_myers_inv1[c1]};            \
            uint64_t ib0[2] = {g_myers_inv0[c2], g_myers_inv0[c3]};            \
            uint64_t ib1[2] = {g_myers_inv1[c2], g_myers_inv1[c3]};            \
            uint64x2_t invA0 = vld1q_u64(ia0), invA1 = vld1q_u64(ia1);         \
            uint64x2_t invB0 = vld1q_u64(ib0), invB1 = vld1q_u64(ib1);         \
            uint64_t invC0 = g_myers_inv0[c4], invC1 = g_myers_inv1[c4];       \
            uint64_t invD0 = g_myers_inv0[c5], invD1 = g_myers_inv1[c5];       \
            uint64x2_t phA = v_ph0, mhA = v_zero;                              \
            uint64x2_t phB = v_ph0, mhB = v_zero;                              \
            uint64_t phC = init_ph, mhC = 0ull, phD = init_ph, mhD = 0ull;     \
            for (uint32_t w = 0u; w < (NW); w++) {                             \
                int last = (w == (NW) - 1u);                                   \
                MYERS_STEP_NEON_BL(pvA[w], mvA[w], vqlA[w], vqhA[w], invA0,    \
                                   invA1, phA, mhA, last, v_top, scA);         \
                MYERS_STEP_NEON_BL(pvB[w], mvB[w], vqlB[w], vqhB[w], invB0,    \
                                   invB1, phB, mhB, last, v_top, scB);         \
                uint64_t eqC = (ql[4][w] ^ invC0) & (qh[4][w] ^ invC1);        \
                uint64_t phCo, mhCo;                                           \
                MYERS_STEP_U64_BL(pvC[w], mvC[w], eqC, phC, mhC, phCo, mhCo,   \
                                  last, top_bit, scC);                         \
                phC = phCo;                                                    \
                mhC = mhCo;                                                    \
                uint64_t eqD = (ql[5][w] ^ invD0) & (qh[5][w] ^ invD1);        \
                uint64_t phDo, mhDo;                                           \
                MYERS_STEP_U64_BL(pvD[w], mvD[w], eqD, phD, mhD, phDo, mhDo,   \
                                  last, top_bit, scD);                         \
                phD = phDo;                                                    \
                mhD = mhDo;                                                    \
            }                                                                  \
            if (semiglobal) {                                                  \
                uint64x2_t vj1 = vdupq_n_u64((uint64_t)(j + 1u));              \
                uint64x2_t ltA = vcltq_u64(scA, bestA);                        \
                bestA = vbslq_u64(ltA, scA, bestA);                            \
                endA = vbslq_u64(ltA, vj1, endA);                              \
                uint64x2_t ltB = vcltq_u64(scB, bestB);                        \
                bestB = vbslq_u64(ltB, scB, bestB);                            \
                endB = vbslq_u64(ltB, vj1, endB);                              \
                if (scC < bestC) { bestC = scC; endC = j + 1u; }               \
                if (scD < bestD) { bestD = scD; endD = j + 1u; }               \
            }                                                                  \
        }                                                                      \
        uint64_t dA[2], eA[2], dB[2], eB[2];                                   \
        vst1q_u64(dA, semiglobal ? bestA : scA);                               \
        vst1q_u64(eA, endA);                                                   \
        vst1q_u64(dB, semiglobal ? bestB : scB);                               \
        vst1q_u64(eB, endB);                                                   \
        out6[0].distance = (uint32_t)dA[0];                                    \
        out6[0].end_pos = semiglobal ? (uint32_t)eA[0] : lr;                   \
        out6[1].distance = (uint32_t)dA[1];                                    \
        out6[1].end_pos = semiglobal ? (uint32_t)eA[1] : lr;                   \
        out6[2].distance = (uint32_t)dB[0];                                    \
        out6[2].end_pos = semiglobal ? (uint32_t)eB[0] : lr;                   \
        out6[3].distance = (uint32_t)dB[1];                                    \
        out6[3].end_pos = semiglobal ? (uint32_t)eB[1] : lr;                   \
        out6[4].distance = semiglobal ? bestC : scC;                           \
        out6[4].end_pos = semiglobal ? endC : lr;                              \
        out6[5].distance = semiglobal ? bestD : scD;                           \
        out6[5].end_pos = semiglobal ? endD : lr;                              \
    }

DEFINE_MYERS_DNA_6WAY(myers_dna_6way_w1, 1u)
DEFINE_MYERS_DNA_6WAY(myers_dna_6way_w2, 2u)
DEFINE_MYERS_DNA_6WAY(myers_dna_6way_w3, 3u)
DEFINE_MYERS_DNA_6WAY(myers_dna_6way_w4, 4u)

// Zero-spill compile-time-unrolled 3-way (1x NEON uint64x2_t + 1x GPR) DNA
// Myers for NW in {5, 6, 7, 8} (257 <= Lq <= 512).
#define DEFINE_MYERS_DNA_3WAY(KNAME, NW)                                       \
    static void KNAME(const uint8_t *queries, uint32_t q_stride,               \
                      const uint8_t *refs, uint32_t r_stride, uint32_t lq,     \
                      uint32_t lr, int semiglobal, bm_bio_myers_result *out3)  \
    {                                                                          \
        const uint32_t top_bit = (lq - 1u) & 63u;                              \
        const uint64_t top_mask = 1ull << top_bit;                             \
        uint64_t ql[3][NW];                                                    \
        uint64_t qh[3][NW];                                                    \
        memset(ql, 0, sizeof ql);                                              \
        memset(qh, 0, sizeof qh);                                              \
        for (uint32_t p = 0u; p < 3u; p++) {                                   \
            const uint8_t *q = queries + (size_t)p * q_stride;                 \
            for (uint32_t i = 0u; i < lq; i++) {                               \
                uint8_t s = q[i] & 3u;                                         \
                uint32_t w = i >> 6;                                           \
                uint64_t bit = 1ull << (i & 63u);                              \
                if (s & 1u) ql[p][w] |= bit;                                   \
                if (s & 2u) qh[p][w] |= bit;                                   \
            }                                                                  \
        }                                                                      \
        uint64x2_t vqlA[NW], vqhA[NW], pvA[NW], mvA[NW];                       \
        uint64_t pvC[NW], mvC[NW];                                             \
        const uint64x2_t v_ones = vdupq_n_u64(~0ull);                          \
        const uint64x2_t v_zero = vdupq_n_u64(0ull);                           \
        const uint64x2_t v_ph0 = vdupq_n_u64(semiglobal ? 0ull : 1ull);        \
        const uint64x2_t v_top = vdupq_n_u64(top_mask);                        \
        for (uint32_t w = 0u; w < (NW); w++) {                                 \
            uint64_t a0[2] = {ql[0][w], ql[1][w]};                             \
            uint64_t a1[2] = {qh[0][w], qh[1][w]};                             \
            vqlA[w] = vld1q_u64(a0);                                           \
            vqhA[w] = vld1q_u64(a1);                                           \
            pvA[w] = v_ones;                                                   \
            mvA[w] = v_zero;                                                   \
            pvC[w] = ~0ull;                                                    \
            mvC[w] = 0ull;                                                     \
        }                                                                      \
        uint64x2_t scA = vdupq_n_u64(lq), bestA = scA, endA = v_zero;          \
        uint32_t scC = lq, bestC = lq, endC = 0u;                              \
        const uint64_t init_ph = semiglobal ? 0ull : 1ull;                     \
        const uint8_t *r0 = refs;                                              \
        const uint8_t *r1 = refs + r_stride;                                   \
        const uint8_t *r2 = refs + (size_t)2u * r_stride;                      \
        for (uint32_t j = 0u; j < lr; j++) {                                   \
            uint8_t c0 = r0[j] & 3u, c1 = r1[j] & 3u, c2 = r2[j] & 3u;         \
            uint64_t ia0[2] = {g_myers_inv0[c0], g_myers_inv0[c1]};            \
            uint64_t ia1[2] = {g_myers_inv1[c0], g_myers_inv1[c1]};            \
            uint64x2_t invA0 = vld1q_u64(ia0), invA1 = vld1q_u64(ia1);         \
            uint64_t invC0 = g_myers_inv0[c2], invC1 = g_myers_inv1[c2];       \
            uint64x2_t phA = v_ph0, mhA = v_zero;                              \
            uint64_t phC = init_ph, mhC = 0ull;                                \
            for (uint32_t w = 0u; w < (NW); w++) {                             \
                int last = (w == (NW) - 1u);                                   \
                MYERS_STEP_NEON_BL(pvA[w], mvA[w], vqlA[w], vqhA[w], invA0,    \
                                   invA1, phA, mhA, last, v_top, scA);         \
                uint64_t eqC = (ql[2][w] ^ invC0) & (qh[2][w] ^ invC1);        \
                uint64_t phCo, mhCo;                                           \
                MYERS_STEP_U64_BL(pvC[w], mvC[w], eqC, phC, mhC, phCo, mhCo,   \
                                  last, top_bit, scC);                         \
                phC = phCo;                                                    \
                mhC = mhCo;                                                    \
            }                                                                  \
            if (semiglobal) {                                                  \
                uint64x2_t vj1 = vdupq_n_u64((uint64_t)(j + 1u));              \
                uint64x2_t ltA = vcltq_u64(scA, bestA);                        \
                bestA = vbslq_u64(ltA, scA, bestA);                            \
                endA = vbslq_u64(ltA, vj1, endA);                              \
                if (scC < bestC) { bestC = scC; endC = j + 1u; }               \
            }                                                                  \
        }                                                                      \
        uint64_t dA[2], eA[2];                                                 \
        vst1q_u64(dA, semiglobal ? bestA : scA);                               \
        vst1q_u64(eA, endA);                                                   \
        out3[0].distance = (uint32_t)dA[0];                                    \
        out3[0].end_pos = semiglobal ? (uint32_t)eA[0] : lr;                   \
        out3[1].distance = (uint32_t)dA[1];                                    \
        out3[1].end_pos = semiglobal ? (uint32_t)eA[1] : lr;                   \
        out3[2].distance = semiglobal ? bestC : scC;                           \
        out3[2].end_pos = semiglobal ? endC : lr;                              \
    }

DEFINE_MYERS_DNA_3WAY(myers_dna_3way_w5, 5u)
DEFINE_MYERS_DNA_3WAY(myers_dna_3way_w6, 6u)
DEFINE_MYERS_DNA_3WAY(myers_dna_3way_w7, 7u)
DEFINE_MYERS_DNA_3WAY(myers_dna_3way_w8, 8u)

static void myers_scalar_one(const uint8_t *q, uint32_t lq, const uint8_t *r,
                             uint32_t lr, uint32_t alpha, int semiglobal,
                             uint64_t *ws_u64, bm_bio_myers_result *res)
{
    if (lq == 0u) {
        res->distance = semiglobal ? 0u : lr;
        res->end_pos = semiglobal ? 0u : lr;
        return;
    }
    if (lr == 0u) {
        res->distance = lq;
        res->end_pos = 0u;
        return;
    }
    const uint32_t W = (lq + 63u) / 64u;
    const uint64_t top_mask = 1ull << ((lq - 1u) & 63u);
    const uint64_t init_ph = semiglobal ? 0ull : 1ull;

    uint64_t *pv = ws_u64;
    uint64_t *mv = pv + W;

    for (uint32_t w = 0u; w < W; w++) {
        pv[w] = ~0ull;
        mv[w] = 0ull;
    }

    uint32_t score = lq;
    uint32_t best = lq;
    uint32_t best_end = 0u;

    if (alpha == 4u) {
        uint64_t *ql = mv + W;
        uint64_t *qh = ql + W;
        memset(ql, 0, (size_t)W * sizeof(uint64_t));
        memset(qh, 0, (size_t)W * sizeof(uint64_t));
        for (uint32_t i = 0u; i < lq; i++) {
            uint8_t s = q[i] & 3u;
            uint32_t w = i >> 6;
            uint64_t bit = 1ull << (i & 63u);
            if (s & 1u) ql[w] |= bit;
            if (s & 2u) qh[w] |= bit;
        }
        for (uint32_t j = 0u; j < lr; j++) {
            uint8_t c = r[j] & 3u;
            uint64_t inv0 = (c & 1u) ? 0ull : ~0ull;
            uint64_t inv1 = (c & 2u) ? 0ull : ~0ull;
            uint64_t ph_in = init_ph, mh_in = 0ull;
            for (uint32_t w = 0u; w < W; w++) {
                uint64_t eq = (ql[w] ^ inv0) & (qh[w] ^ inv1);
                uint64_t ph_out, mh_out;
                MYERS_STEP_U64(pv[w], mv[w], eq, ph_in, mh_in, ph_out, mh_out,
                               w == W - 1u, top_mask, score);
                ph_in = ph_out;
                mh_in = mh_out;
            }
            if (semiglobal && score < best) {
                best = score;
                best_end = j + 1u;
            }
        }
    } else {
        uint32_t eff_alpha = (alpha == 0u) ? 256u : alpha;
        uint64_t *peq = mv + W; // [eff_alpha * W]
        memset(peq, 0, (size_t)eff_alpha * W * sizeof(uint64_t));
        for (uint32_t i = 0u; i < lq; i++) {
            uint32_t c = q[i];
            if (c < eff_alpha) {
                peq[(size_t)c * W + (i >> 6)] |= (1ull << (i & 63u));
            }
        }
        for (uint32_t j = 0u; j < lr; j++) {
            uint32_t c = r[j];
            const uint64_t *eq_row =
                (c < eff_alpha) ? (peq + (size_t)c * W) : NULL;
            uint64_t ph_in = init_ph, mh_in = 0ull;
            for (uint32_t w = 0u; w < W; w++) {
                uint64_t eq = eq_row != NULL ? eq_row[w] : 0ull;
                uint64_t ph_out, mh_out;
                MYERS_STEP_U64(pv[w], mv[w], eq, ph_in, mh_in, ph_out, mh_out,
                               w == W - 1u, top_mask, score);
                ph_in = ph_out;
                mh_in = mh_out;
            }
            if (semiglobal && score < best) {
                best = score;
                best_end = j + 1u;
            }
        }
    }

    res->distance = semiglobal ? best : score;
    res->end_pos = semiglobal ? best_end : lr;
}

typedef struct myers_job {
    const bm_bio_myers_desc *desc;
    const uint8_t *queries;
    const uint32_t *q_lens;
    const uint8_t *refs;
    const uint32_t *r_lens;
    bm_bio_myers_result *out;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t q_stride;
    uint32_t r_stride;
    uint32_t n_threads;
    uint8_t *scratch_base;
    size_t per_thread_bytes;
} myers_job;

static void myers_worker(void *vctx, uint32_t tid)
{
    myers_job *job = (myers_job *)vctx;
    uint32_t total = job->b_end - job->b_start;
    uint32_t p0 =
        job->b_start + (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    uint32_t p1 = job->b_start +
                  (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    if (p0 >= p1) {
        return;
    }

    const bm_bio_myers_desc *d = job->desc;
    const uint32_t lq = d->query_len;
    const uint32_t lr = d->ref_len;
    const uint32_t qs = job->q_stride;
    const uint32_t rs = job->r_stride;
    const int semi = (d->mode == BM_BIO_MYERS_SEMIGLOBAL);
    uint64_t *ws =
        (uint64_t *)(job->scratch_base + (size_t)tid * job->per_thread_bytes);

    uint32_t b = p0;
    if (job->q_lens == NULL && job->r_lens == NULL && d->alphabet_size == 4u &&
        lq <= 512u) {
        uint32_t W = (lq + 63u) / 64u;
        if (W <= 4u) {
            for (; b + 6u <= p1; b += 6u) {
                const uint8_t *qp = job->queries + (size_t)b * qs;
                const uint8_t *rp = job->refs + (size_t)b * rs;
                bm_bio_myers_result *op = job->out + b;
                if (W == 1u) myers_dna_6way_w1(qp, qs, rp, rs, lq, lr, semi, op);
                else if (W == 2u) myers_dna_6way_w2(qp, qs, rp, rs, lq, lr, semi, op);
                else if (W == 3u) myers_dna_6way_w3(qp, qs, rp, rs, lq, lr, semi, op);
                else myers_dna_6way_w4(qp, qs, rp, rs, lq, lr, semi, op);
            }
        } else {
            for (; b + 3u <= p1; b += 3u) {
                const uint8_t *qp = job->queries + (size_t)b * qs;
                const uint8_t *rp = job->refs + (size_t)b * rs;
                bm_bio_myers_result *op = job->out + b;
                if (W == 5u) myers_dna_3way_w5(qp, qs, rp, rs, lq, lr, semi, op);
                else if (W == 6u) myers_dna_3way_w6(qp, qs, rp, rs, lq, lr, semi, op);
                else if (W == 7u) myers_dna_3way_w7(qp, qs, rp, rs, lq, lr, semi, op);
                else myers_dna_3way_w8(qp, qs, rp, rs, lq, lr, semi, op);
            }
        }
    }
    for (; b < p1; b++) {
        uint32_t ql = job->q_lens != NULL ? job->q_lens[b] : lq;
        uint32_t rl = job->r_lens != NULL ? job->r_lens[b] : lr;
        if (ql > lq) ql = lq;
        if (rl > lr) rl = lr;
        myers_scalar_one(job->queries + (size_t)b * qs, ql,
                         job->refs + (size_t)b * rs, rl, d->alphabet_size, semi,
                         ws, job->out + b);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_bio_myers_ed_range(
    const bm_bio_myers_desc *desc, const uint8_t *queries,
    const uint32_t *q_lens, const uint8_t *refs, const uint32_t *r_lens,
    bm_bio_myers_result *out, uint32_t b_start, uint32_t b_end,
    uint32_t threads)
{
    if (b_start >= b_end) {
        return BM_OK;
    }
    const uint32_t qs =
        desc->query_stride == 0u ? desc->query_len : desc->query_stride;
    const uint32_t rs =
        desc->ref_stride == 0u ? desc->ref_len : desc->ref_stride;
    const uint32_t count = b_end - b_start;
    const uint32_t W = (desc->query_len + 63u) / 64u;
    const uint64_t work = (uint64_t)count * (uint64_t)W * (uint64_t)desc->ref_len;
    const uint32_t nt =
        (work < 16384ull) ? 1u : resolve_threads(threads, count, 1u);

    uint32_t eff_alpha =
        (desc->alphabet_size == 4u)
            ? 2u
            : ((desc->alphabet_size == 0u) ? 256u : desc->alphabet_size);
    size_t per_t = align128((2u + (size_t)eff_alpha) * W * sizeof(uint64_t));
    if (per_t < 256u) per_t = 256u;

    size_t tot_ws = 0u;
    if (mul_overflow_sz(per_t, nt, &tot_ws)) {
        return BM_ERR_MEMORY;
    }
    int slot = -1;
    uint8_t *ws = (uint8_t *)bio_scratch_borrow(tot_ws, &slot);
    if (ws == NULL) {
        return BM_ERR_MEMORY;
    }

    myers_job job = {
        .desc = desc,
        .queries = queries,
        .q_lens = q_lens,
        .refs = refs,
        .r_lens = r_lens,
        .out = out,
        .b_start = b_start,
        .b_end = b_end,
        .q_stride = qs,
        .r_stride = rs,
        .n_threads = nt,
        .scratch_base = ws,
        .per_thread_bytes = per_t,
    };
    if (nt <= 1u) {
        myers_worker(&job, 0u);
    } else {
        bm_sme_pool_run(myers_worker, &job, nt);
    }
    bio_scratch_return(ws, slot);
    return BM_OK;
}

bm_status bm_cpu_bio_myers_ed(const bm_bio_myers_desc *desc,
                              const uint8_t *queries, const uint32_t *q_lens,
                              const uint8_t *refs, const uint32_t *r_lens,
                              bm_bio_myers_result *out, uint32_t threads)
{
    bm_status st = bm_bio_myers_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_BIO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (queries == NULL || refs == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    size_t qs = desc->query_stride == 0u ? desc->query_len : desc->query_stride;
    size_t rs = desc->ref_stride == 0u ? desc->ref_len : desc->ref_stride;
    size_t q_bytes = (size_t)desc->batch * qs;
    size_t r_bytes = (size_t)desc->batch * rs;
    size_t o_bytes = (size_t)desc->batch * sizeof(bm_bio_myers_result);
    if (ptrs_overlap(out, o_bytes, queries, q_bytes) ||
        ptrs_overlap(out, o_bytes, refs, r_bytes) ||
        ptrs_overlap(out, o_bytes, q_lens,
                     (size_t)desc->batch * sizeof(uint32_t)) ||
        ptrs_overlap(out, o_bytes, r_lens,
                     (size_t)desc->batch * sizeof(uint32_t))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_bio_myers_ed_range(desc, queries, q_lens, refs, r_lens, out,
                                     0u, desc->batch, threads);
}

// ---------------------------------------------------------------------------
// 3A. Exact (w, k)-Minimizer Extraction (10-Core Monotonic Deque)
// ---------------------------------------------------------------------------

typedef struct dq_item {
    uint64_t hash;
    uint32_t pos;
    uint32_t strand;
} dq_item;

// Emits exact deduplicated minimizers for window range [w_start, w_end) into
// out_buf (up to cap), returning true count of emitted minimizers in [w_start, w_end).
static uint32_t minimizers_deque_range(const uint8_t *seq, uint32_t n_bases,
                                       uint32_t w, uint32_t k, uint32_t w_start,
                                       uint32_t w_end,
                                       bm_bio_minimizer *out_buf, uint32_t cap,
                                       dq_item *dq_ext, uint32_t dq_mask)
{
    if (w_start >= w_end || n_bases < k) {
        return 0u;
    }
    const uint8_t *lut = get_dna_lut();
    const uint64_t mask = (1ull << (2u * k)) - 1ull;
    const uint32_t rc_shift = 2u * (k - 1u);

    // Need 1-window left halo when w_start > 0 to deduplicate m(w_start) vs m(w_start - 1).
    uint32_t first_win = (w_start > 0u) ? (w_start - 1u) : 0u;
    uint32_t last_kmer = (w_end - 1u) + (w - 1u); // inclusive k-mer start index

    dq_item stack_dq[128];
    dq_item *dq = (dq_ext != NULL) ? dq_ext : stack_dq;
    uint32_t head = 0u, tail = 0u;

    uint64_t fwd = 0ull, rev = 0ull;
    uint32_t valid = 0u;
    uint32_t prev_pos = UINT32_MAX;
    uint32_t emitted = 0u;

    // Seed rolling k-mer across bases [first_win .. first_win + k - 2].
    for (uint32_t p = first_win; p < first_win + k - 1u; p++) {
        uint8_t b = lut[seq[p]];
        if (b < 4u) {
            fwd = ((fwd << 2) | (uint64_t)b) & mask;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_shift);
            valid++;
        } else {
            fwd = 0ull;
            rev = 0ull;
            valid = 0u;
        }
    }

    for (uint32_t kp = first_win; kp <= last_kmer; kp++) {
        uint8_t b = lut[seq[kp + k - 1u]];
        uint64_t h = UINT64_MAX;
        uint32_t strand = 0u;
        if (b < 4u) {
            fwd = ((fwd << 2) | (uint64_t)b) & mask;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_shift);
            valid++;
            if (valid >= k) {
                uint64_t canon;
                if (fwd <= rev) {
                    canon = fwd;
                    strand = 0u;
                } else {
                    canon = rev;
                    strand = 1u;
                }
                h = bm_bio_kmer_hash(canon);
            }
        } else {
            fwd = 0ull;
            rev = 0ull;
            valid = 0u;
        }

        // Strict > pop preserves leftmost minimum on hash ties.
        if (h != UINT64_MAX) {
            while (tail != head && dq[(tail - 1u) & dq_mask].hash > h) {
                tail--;
            }
            dq[tail & dq_mask].hash = h;
            dq[tail & dq_mask].pos = kp;
            dq[tail & dq_mask].strand = strand;
            tail++;
        }

        if (kp >= first_win + w - 1u) {
            uint32_t win = kp - (w - 1u);
            while (head != tail && dq[head & dq_mask].pos < win) {
                head++;
            }
            uint32_t cur_pos =
                (head != tail) ? dq[head & dq_mask].pos : UINT32_MAX;
            if (win >= w_start) {
                if (cur_pos != UINT32_MAX && cur_pos != prev_pos) {
                    if (out_buf != NULL && emitted < cap) {
                        out_buf[emitted].hash = dq[head & dq_mask].hash;
                        out_buf[emitted].pos = cur_pos;
                        out_buf[emitted].strand = dq[head & dq_mask].strand;
                    }
                    emitted++;
                }
            }
            prev_pos = cur_pos;
        }
    }
    return emitted;
}

typedef struct min_wave_job {
    const uint8_t *seq;
    uint32_t n_bases;
    uint32_t w;
    uint32_t k;
    uint32_t wave_start;
    uint32_t wave_end;
    uint32_t n_threads;
    uint32_t per_thread_cap;
    bm_bio_minimizer *tmp_buf;
    dq_item *dq_base;
    uint32_t dq_stride;
    uint32_t dq_mask;
    uint32_t counts[BM_SME_MAX_THREADS];
} min_wave_job;

static void min_wave_worker(void *vctx, uint32_t tid)
{
    min_wave_job *job = (min_wave_job *)vctx;
    uint32_t total = job->wave_end - job->wave_start;
    uint32_t w0 = job->wave_start +
                  (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    uint32_t w1 = job->wave_start +
                  (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    if (w0 >= w1) {
        job->counts[tid] = 0u;
        return;
    }
    bm_bio_minimizer *dst = job->tmp_buf + (size_t)tid * job->per_thread_cap;
    dq_item *dq = (job->dq_base != NULL)
                      ? (job->dq_base + (size_t)tid * job->dq_stride)
                      : NULL;
    job->counts[tid] = minimizers_deque_range(job->seq, job->n_bases, job->w,
                                              job->k, w0, w1, dst,
                                              job->per_thread_cap, dq,
                                              job->dq_mask);
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_bio_minimizers_range(
    const bm_bio_minimizer_desc *desc, const uint8_t *seq, uint32_t w_start,
    uint32_t w_end, bm_bio_minimizer *out_minimizers, uint32_t out_cap,
    uint32_t *out_count, uint32_t threads)
{
    if (w_start >= w_end) {
        *out_count = 0u;
        return BM_OK;
    }
    uint32_t total_w = w_end - w_start;
    uint32_t dq_sz = next_pow2_u32(desc->w + 1u);
    if (dq_sz < 128u) dq_sz = 128u;
    uint32_t dq_mask = dq_sz - 1u;

    uint32_t nt =
        (total_w < 16384u) ? 1u : resolve_threads(threads, total_w, 4096u);
    if (nt <= 1u) {
        dq_item *dq_ext = NULL;
        int dq_slot = -1;
        if (dq_sz > 128u) {
            dq_ext = (dq_item *)bio_scratch_borrow(
                (size_t)dq_sz * sizeof(dq_item), &dq_slot);
            if (dq_ext == NULL) {
                return BM_ERR_MEMORY;
            }
        }
        uint32_t cnt = minimizers_deque_range(
            seq, desc->n_bases, desc->w, desc->k, w_start, w_end,
            out_minimizers, out_cap, dq_ext, dq_mask);
        if (dq_ext != NULL) {
            bio_scratch_return(dq_ext, dq_slot);
        }
        *out_count = cnt;
        return cnt > out_cap ? BM_ERR_RANGE : BM_OK;
    }

    // Wave-based single-pass parallel extraction keeping scratch <= 16 MiB
    // even in worst-case w == 1 (1 minimizer per window).
    const uint32_t wave_win = 1048576u; // <= 16 MiB output scratch per wave
    uint32_t per_t_cap = (wave_win + nt - 1u) / nt + 1u;
    size_t tmp_bytes = align128((size_t)nt * per_t_cap * sizeof(bm_bio_minimizer));
    size_t dq_bytes =
        (dq_sz > 128u) ? align128((size_t)nt * dq_sz * sizeof(dq_item)) : 0u;

    int slot = -1;
    uint8_t *ws = (uint8_t *)bio_scratch_borrow(tmp_bytes + dq_bytes, &slot);
    if (ws == NULL) {
        return BM_ERR_MEMORY;
    }
    bm_bio_minimizer *tmp_buf = (bm_bio_minimizer *)ws;
    dq_item *dq_base = (dq_bytes > 0u) ? (dq_item *)(ws + tmp_bytes) : NULL;

    uint32_t total_emitted = 0u;
    for (uint32_t ws_cur = w_start; ws_cur < w_end; ws_cur += wave_win) {
        uint32_t we_cur =
            (w_end - ws_cur < wave_win) ? w_end : (ws_cur + wave_win);
        min_wave_job job = {
            .seq = seq,
            .n_bases = desc->n_bases,
            .w = desc->w,
            .k = desc->k,
            .wave_start = ws_cur,
            .wave_end = we_cur,
            .n_threads = nt,
            .per_thread_cap = per_t_cap,
            .tmp_buf = tmp_buf,
            .dq_base = dq_base,
            .dq_stride = dq_sz,
            .dq_mask = dq_mask,
        };
        bm_sme_pool_run(min_wave_worker, &job, nt);

        for (uint32_t t = 0u; t < nt; t++) {
            uint32_t c = job.counts[t];
            if (c > 0u && out_minimizers != NULL && total_emitted < out_cap) {
                uint32_t room = out_cap - total_emitted;
                uint32_t copy_n = c < room ? c : room;
                memcpy(out_minimizers + total_emitted,
                       tmp_buf + (size_t)t * per_t_cap,
                       (size_t)copy_n * sizeof(bm_bio_minimizer));
            }
            total_emitted += c;
        }
    }

    bio_scratch_return(ws, slot);
    *out_count = total_emitted;
    return total_emitted > out_cap ? BM_ERR_RANGE : BM_OK;
}

bm_status bm_cpu_bio_minimizers(const bm_bio_minimizer_desc *desc,
                                const uint8_t *seq,
                                bm_bio_minimizer *out_minimizers,
                                uint32_t *out_count, uint32_t threads)
{
    bm_status st = bm_bio_minimizer_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_BIO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (seq == NULL || out_count == NULL ||
        (desc->out_cap > 0u && out_minimizers == NULL)) {
        return BM_ERR_ARG;
    }
    if (out_minimizers != NULL &&
        ptrs_overlap(out_minimizers,
                     (size_t)desc->out_cap * sizeof(bm_bio_minimizer), seq,
                     desc->n_bases)) {
        return BM_ERR_ARG;
    }
    uint64_t need = (uint64_t)desc->k + (uint64_t)desc->w - 1ull;
    if ((uint64_t)desc->n_bases < need) {
        *out_count = 0u;
        return BM_OK;
    }
    uint32_t n_windows = (uint32_t)((uint64_t)desc->n_bases - need + 1ull);
    return bm_cpu_bio_minimizers_range(desc, seq, 0u, n_windows, out_minimizers,
                                       desc->out_cap, out_count, threads);
}

// ---------------------------------------------------------------------------
// 3B. Exact Parallel Open-Addressing Canonical K-Mer Counting (Strong CAS)
// ---------------------------------------------------------------------------

typedef struct kmer_kv {
    uint64_t kmer;
    uint32_t count;
    uint32_t pad;
} kmer_kv;

static int cmp_kmer_kv(const void *a, const void *b)
{
    uint64_t ka = ((const kmer_kv *)a)->kmer;
    uint64_t kb = ((const kmer_kv *)b)->kmer;
    return (ka > kb) - (ka < kb);
}

typedef struct kmer_ht_job {
    const uint8_t *seq;
    uint32_t k;
    uint32_t k_start;
    uint32_t k_end;
    uint32_t n_threads;
    _Atomic uint64_t *ht_keys;
    _Atomic uint32_t *ht_cnts;
    size_t ht_mask;
} kmer_ht_job;

static void kmer_ht_insert_worker(void *vctx, uint32_t tid)
{
    kmer_ht_job *job = (kmer_ht_job *)vctx;
    uint32_t total = job->k_end - job->k_start;
    uint32_t p0 =
        job->k_start + (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    uint32_t p1 = job->k_start +
                  (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    if (p0 >= p1) {
        return;
    }

    const uint8_t *lut = get_dna_lut();
    const uint32_t k = job->k;
    const uint64_t mask = (1ull << (2u * k)) - 1ull;
    const uint32_t rc_shift = 2u * (k - 1u);
    const size_t hmask = job->ht_mask;
    _Atomic uint64_t *hk = job->ht_keys;
    _Atomic uint32_t *hc = job->ht_cnts;

    uint64_t fwd = 0ull, rev = 0ull;
    uint32_t valid = 0u;
    for (uint32_t i = p0; i < p0 + k - 1u; i++) {
        uint8_t b = lut[job->seq[i]];
        if (b < 4u) {
            fwd = ((fwd << 2) | (uint64_t)b) & mask;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_shift);
            valid++;
        } else {
            fwd = 0ull;
            rev = 0ull;
            valid = 0u;
        }
    }

    for (uint32_t kp = p0; kp < p1; kp++) {
        uint8_t b = lut[job->seq[kp + k - 1u]];
        if (b < 4u) {
            fwd = ((fwd << 2) | (uint64_t)b) & mask;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_shift);
            valid++;
            if (valid >= k) {
                uint64_t canon = fwd <= rev ? fwd : rev;
                size_t s = (size_t)bm_bio_kmer_hash(canon) & hmask;
                for (;;) {
                    uint64_t cur =
                        atomic_load_explicit(&hk[s], memory_order_relaxed);
                    if (cur == canon) {
                        atomic_fetch_add_explicit(&hc[s], 1u,
                                                  memory_order_relaxed);
                        break;
                    }
                    if (cur == BIO_KMER_EMPTY) {
                        uint64_t exp = BIO_KMER_EMPTY;
                        // Strictly strong CAS: never skip an empty slot on
                        // spurious LL/SC failure.
                        if (atomic_compare_exchange_strong_explicit(
                                &hk[s], &exp, canon, memory_order_relaxed,
                                memory_order_relaxed) ||
                            exp == canon) {
                            atomic_fetch_add_explicit(&hc[s], 1u,
                                                      memory_order_relaxed);
                            break;
                        }
                    }
                    s = (s + 1u) & hmask;
                }
            }
        } else {
            fwd = 0ull;
            rev = 0ull;
            valid = 0u;
        }
    }
}

typedef struct kmer_part_job {
    const uint8_t *seq;
    uint32_t k;
    uint32_t k_start;
    uint32_t k_end;
    uint32_t n_threads;
    uint32_t p_bits;
    uint32_t p_cnt;
    uint32_t *hist; // [n_threads][p_cnt]
    uint32_t *cur;  // [n_threads][p_cnt]
    uint64_t *part_kmers;
} kmer_part_job;

static void kmer_part_hist_worker(void *vctx, uint32_t tid)
{
    kmer_part_job *job = (kmer_part_job *)vctx;
    uint32_t total = job->k_end - job->k_start;
    uint32_t p0 =
        job->k_start + (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    uint32_t p1 = job->k_start +
                  (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    uint32_t *h = job->hist + (size_t)tid * job->p_cnt;
    memset(h, 0, (size_t)job->p_cnt * sizeof(uint32_t));
    if (p0 >= p1) return;

    const uint8_t *lut = get_dna_lut();
    const uint32_t k = job->k;
    const uint64_t mask = (1ull << (2u * k)) - 1ull;
    const uint32_t rc_shift = 2u * (k - 1u);
    const uint32_t shift = 63u - job->p_bits;

    uint64_t fwd = 0ull, rev = 0ull;
    uint32_t valid = 0u;
    for (uint32_t i = p0; i < p0 + k - 1u; i++) {
        uint8_t b = lut[job->seq[i]];
        if (b < 4u) {
            fwd = ((fwd << 2) | (uint64_t)b) & mask;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_shift);
            valid++;
        } else {
            fwd = rev = 0ull;
            valid = 0u;
        }
    }
    for (uint32_t kp = p0; kp < p1; kp++) {
        uint8_t b = lut[job->seq[kp + k - 1u]];
        if (b < 4u) {
            fwd = ((fwd << 2) | (uint64_t)b) & mask;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_shift);
            valid++;
            if (valid >= k) {
                uint64_t canon = fwd <= rev ? fwd : rev;
                uint32_t part = (uint32_t)(bm_bio_kmer_hash(canon) >> shift);
                h[part]++;
            }
        } else {
            fwd = rev = 0ull;
            valid = 0u;
        }
    }
}

static void kmer_part_scatter_worker(void *vctx, uint32_t tid)
{
    kmer_part_job *job = (kmer_part_job *)vctx;
    uint32_t total = job->k_end - job->k_start;
    uint32_t p0 =
        job->k_start + (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    uint32_t p1 = job->k_start +
                  (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    if (p0 >= p1) return;

    uint32_t *cur = job->cur + (size_t)tid * job->p_cnt;
    const uint8_t *lut = get_dna_lut();
    const uint32_t k = job->k;
    const uint64_t mask = (1ull << (2u * k)) - 1ull;
    const uint32_t rc_shift = 2u * (k - 1u);
    const uint32_t shift = 63u - job->p_bits;

    uint64_t fwd = 0ull, rev = 0ull;
    uint32_t valid = 0u;
    for (uint32_t i = p0; i < p0 + k - 1u; i++) {
        uint8_t b = lut[job->seq[i]];
        if (b < 4u) {
            fwd = ((fwd << 2) | (uint64_t)b) & mask;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_shift);
            valid++;
        } else {
            fwd = rev = 0ull;
            valid = 0u;
        }
    }
    for (uint32_t kp = p0; kp < p1; kp++) {
        uint8_t b = lut[job->seq[kp + k - 1u]];
        if (b < 4u) {
            fwd = ((fwd << 2) | (uint64_t)b) & mask;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << rc_shift);
            valid++;
            if (valid >= k) {
                uint64_t canon = fwd <= rev ? fwd : rev;
                uint32_t part = (uint32_t)(bm_bio_kmer_hash(canon) >> shift);
                job->part_kmers[cur[part]++] = canon;
            }
        } else {
            fwd = rev = 0ull;
            valid = 0u;
        }
    }
}

typedef struct kmer_part_count_job {
    uint32_t p_cnt;
    uint32_t n_threads;
    const uint32_t *p_off;
    const uint64_t *part_kmers;
    kmer_kv *out_kv;
    uint32_t *p_distinct;
    _Atomic int oom;
} kmer_part_count_job;

static void kmer_part_count_worker(void *vctx, uint32_t tid)
{
    kmer_part_count_job *job = (kmer_part_count_job *)vctx;
    uint32_t p0 = (uint32_t)(((uint64_t)job->p_cnt * tid) / job->n_threads);
    uint32_t p1 =
        (uint32_t)(((uint64_t)job->p_cnt * (tid + 1u)) / job->n_threads);
    uint64_t *hk = NULL;
    uint32_t *hc = NULL;
    size_t hcap = 0u;

    for (uint32_t p = p0; p < p1; p++) {
        uint32_t s0 = job->p_off[p];
        uint32_t s1 = job->p_off[p + 1u];
        uint32_t n = s1 - s0;
        if (n == 0u) {
            job->p_distinct[p] = 0u;
            continue;
        }
        size_t need = next_pow2_sz((size_t)n * 2u);
        if (need < 64u) need = 64u;
        if (need > hcap) {
            free(hk);
            free(hc);
            hk = (uint64_t *)malloc(need * sizeof(uint64_t));
            hc = (uint32_t *)malloc(need * sizeof(uint32_t));
            if (hk == NULL || hc == NULL) {
                free(hk);
                free(hc);
                atomic_store(&job->oom, 1);
                return;
            }
            hcap = need;
        }
        memset(hk, 0xFF, need * sizeof(uint64_t));
        memset(hc, 0, need * sizeof(uint32_t));
        size_t hmask = need - 1u;
        for (uint32_t i = s0; i < s1; i++) {
            uint64_t canon = job->part_kmers[i];
            size_t s = (size_t)bm_bio_kmer_hash(canon) & hmask;
            for (;;) {
                uint64_t cur = hk[s];
                if (cur == canon) {
                    hc[s]++;
                    break;
                }
                if (cur == BIO_KMER_EMPTY) {
                    hk[s] = canon;
                    hc[s] = 1u;
                    break;
                }
                s = (s + 1u) & hmask;
            }
        }
        uint32_t d = 0u;
        kmer_kv *dst = job->out_kv + s0;
        for (size_t s = 0u; s < need; s++) {
            if (hk[s] != BIO_KMER_EMPTY) {
                dst[d].kmer = hk[s];
                dst[d].count = hc[s];
                dst[d].pad = 0u;
                d++;
            }
        }
        job->p_distinct[p] = d;
    }
    free(hk);
    free(hc);
}

// Counts canonical k-mers across k-mer start positions [k_start, k_end).
// Outputs sorted (out_kmers[0..n_dist), out_counts[0..n_dist)) up to out_cap.
__attribute__((visibility("hidden"))) bm_status bm_cpu_bio_kmer_count_range(
    const bm_bio_kmer_desc *desc, const uint8_t *seq, uint32_t k_start,
    uint32_t k_end, uint64_t *out_kmers, uint32_t *out_counts, uint32_t out_cap,
    uint32_t *out_num_kmers, uint32_t threads)
{
    if (k_start >= k_end) {
        *out_num_kmers = 0u;
        return BM_OK;
    }
    const uint32_t n_kmers = k_end - k_start;
    const uint32_t nt =
        (n_kmers < 16384u) ? 1u : resolve_threads(threads, n_kmers, 4096u);

    // Direct concurrent open-addressing hash table (strong CAS) when <= 1M k-mers.
    if (n_kmers <= 1048576u) {
        size_t max_dom =
            (desc->k <= 15u) ? ((size_t)1u << (2u * desc->k)) : (size_t)n_kmers;
        size_t want_slots =
            (size_t)n_kmers < max_dom ? (size_t)n_kmers : max_dom;
        size_t cap = next_pow2_sz(want_slots * 2u);
        if (cap < 64u) cap = 64u;

        size_t k_bytes = align128(cap * sizeof(_Atomic uint64_t));
        size_t c_bytes = align128(cap * sizeof(_Atomic uint32_t));
        int slot = -1;
        uint8_t *ws = (uint8_t *)bio_scratch_borrow(k_bytes + c_bytes, &slot);
        if (ws == NULL) {
            return BM_ERR_MEMORY;
        }
        _Atomic uint64_t *hk = (_Atomic uint64_t *)ws;
        _Atomic uint32_t *hc = (_Atomic uint32_t *)(ws + k_bytes);
        for (size_t i = 0u; i < cap; i++) {
            atomic_init(&hk[i], BIO_KMER_EMPTY);
            atomic_init(&hc[i], 0u);
        }

        kmer_ht_job job = {
            .seq = seq,
            .k = desc->k,
            .k_start = k_start,
            .k_end = k_end,
            .n_threads = nt,
            .ht_keys = hk,
            .ht_cnts = hc,
            .ht_mask = cap - 1u,
        };
        if (nt <= 1u) {
            kmer_ht_insert_worker(&job, 0u);
        } else {
            bm_sme_pool_run(kmer_ht_insert_worker, &job, nt);
        }

        uint32_t dist = 0u;
        for (size_t i = 0u; i < cap; i++) {
            if (atomic_load_explicit(&hk[i], memory_order_relaxed) !=
                BIO_KMER_EMPTY) {
                dist++;
            }
        }
        if (dist == 0u) {
            bio_scratch_return(ws, slot);
            *out_num_kmers = 0u;
            return BM_OK;
        }

        kmer_kv *kv = (kmer_kv *)malloc((size_t)dist * sizeof(kmer_kv));
        if (kv == NULL) {
            bio_scratch_return(ws, slot);
            return BM_ERR_MEMORY;
        }
        uint32_t d = 0u;
        for (size_t i = 0u; i < cap; i++) {
            uint64_t key = atomic_load_explicit(&hk[i], memory_order_relaxed);
            if (key != BIO_KMER_EMPTY) {
                kv[d].kmer = key;
                kv[d].count =
                    atomic_load_explicit(&hc[i], memory_order_relaxed);
                kv[d].pad = 0u;
                d++;
            }
        }
        bio_scratch_return(ws, slot);

        qsort(kv, dist, sizeof(kmer_kv), cmp_kmer_kv);
        uint32_t copy_n = dist < out_cap ? dist : out_cap;
        for (uint32_t i = 0u; i < copy_n; i++) {
            out_kmers[i] = kv[i].kmer;
            out_counts[i] = kv[i].count;
        }
        free(kv);
        *out_num_kmers = dist;
        return dist > out_cap ? BM_ERR_RANGE : BM_OK;
    }

    // Large sequences (> 1M k-mers): 64-partition L2-hot open-addressing count.
    const uint32_t p_bits = 6u;
    const uint32_t p_cnt = 1u << p_bits;
    uint32_t *hist =
        (uint32_t *)malloc((size_t)nt * p_cnt * sizeof(uint32_t));
    uint32_t *cur =
        (uint32_t *)malloc((size_t)nt * p_cnt * sizeof(uint32_t));
    uint32_t *p_off = (uint32_t *)malloc(((size_t)p_cnt + 1u) * sizeof(uint32_t));
    uint32_t *p_dist = (uint32_t *)malloc((size_t)p_cnt * sizeof(uint32_t));
    if (hist == NULL || cur == NULL || p_off == NULL || p_dist == NULL) {
        free(hist);
        free(cur);
        free(p_off);
        free(p_dist);
        return BM_ERR_MEMORY;
    }

    kmer_part_job pjob = {
        .seq = seq,
        .k = desc->k,
        .k_start = k_start,
        .k_end = k_end,
        .n_threads = nt,
        .p_bits = p_bits,
        .p_cnt = p_cnt,
        .hist = hist,
        .cur = cur,
        .part_kmers = NULL,
    };
    bm_sme_pool_run(kmer_part_hist_worker, &pjob, nt);

    uint32_t total_valid = 0u;
    for (uint32_t p = 0u; p < p_cnt; p++) {
        p_off[p] = total_valid;
        uint32_t acc = total_valid;
        for (uint32_t t = 0u; t < nt; t++) {
            cur[(size_t)t * p_cnt + p] = acc;
            acc += hist[(size_t)t * p_cnt + p];
        }
        total_valid = acc;
    }
    p_off[p_cnt] = total_valid;

    if (total_valid == 0u) {
        free(hist);
        free(cur);
        free(p_off);
        free(p_dist);
        *out_num_kmers = 0u;
        return BM_OK;
    }

    uint64_t *part_kmers =
        (uint64_t *)malloc((size_t)total_valid * sizeof(uint64_t));
    kmer_kv *all_kv = (kmer_kv *)malloc((size_t)total_valid * sizeof(kmer_kv));
    if (part_kmers == NULL || all_kv == NULL) {
        free(part_kmers);
        free(all_kv);
        free(hist);
        free(cur);
        free(p_off);
        free(p_dist);
        return BM_ERR_MEMORY;
    }

    pjob.part_kmers = part_kmers;
    bm_sme_pool_run(kmer_part_scatter_worker, &pjob, nt);

    kmer_part_count_job cjob = {
        .p_cnt = p_cnt,
        .n_threads = nt,
        .p_off = p_off,
        .part_kmers = part_kmers,
        .out_kv = all_kv,
        .p_distinct = p_dist,
        .oom = 0,
    };
    bm_sme_pool_run(kmer_part_count_worker, &cjob, nt);
    free(part_kmers);
    free(hist);
    free(cur);

    if (atomic_load(&cjob.oom) != 0) {
        free(all_kv);
        free(p_off);
        free(p_dist);
        return BM_ERR_MEMORY;
    }

    // Compact partition results into all_kv[0..dist), then sort ascending.
    uint32_t dist = 0u;
    for (uint32_t p = 0u; p < p_cnt; p++) {
        uint32_t d = p_dist[p];
        if (d > 0u) {
            if (dist != p_off[p]) {
                memmove(all_kv + dist, all_kv + p_off[p],
                        (size_t)d * sizeof(kmer_kv));
            }
            dist += d;
        }
    }
    free(p_off);
    free(p_dist);

    qsort(all_kv, dist, sizeof(kmer_kv), cmp_kmer_kv);
    uint32_t copy_n = dist < out_cap ? dist : out_cap;
    for (uint32_t i = 0u; i < copy_n; i++) {
        out_kmers[i] = all_kv[i].kmer;
        out_counts[i] = all_kv[i].count;
    }
    free(all_kv);
    *out_num_kmers = dist;
    return dist > out_cap ? BM_ERR_RANGE : BM_OK;
}

bm_status bm_cpu_bio_kmer_count(const bm_bio_kmer_desc *desc,
                                const uint8_t *seq, uint64_t *out_kmers,
                                uint32_t *out_counts, uint32_t *out_num_kmers,
                                uint32_t threads)
{
    bm_status st = bm_bio_kmer_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_BIO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (seq == NULL || out_num_kmers == NULL ||
        (desc->out_cap > 0u && (out_kmers == NULL || out_counts == NULL))) {
        return BM_ERR_ARG;
    }
    if (desc->out_cap > 0u) {
        size_t kb = (size_t)desc->out_cap * sizeof(uint64_t);
        size_t cb = (size_t)desc->out_cap * sizeof(uint32_t);
        if (ptrs_overlap(out_kmers, kb, out_counts, cb) ||
            ptrs_overlap(out_kmers, kb, seq, desc->n_bases) ||
            ptrs_overlap(out_counts, cb, seq, desc->n_bases)) {
            return BM_ERR_ARG;
        }
    }
    if (desc->n_bases < desc->k) {
        *out_num_kmers = 0u;
        return BM_OK;
    }
    uint32_t n_kmers = desc->n_bases - desc->k + 1u;
    return bm_cpu_bio_kmer_count_range(desc, seq, 0u, n_kmers, out_kmers,
                                       out_counts, desc->out_cap, out_num_kmers,
                                       threads);
}

// ---------------------------------------------------------------------------
// 4. Exact Linear-Time SA-IS FM-Index Builder & 10-Core Backward Search
// ---------------------------------------------------------------------------

static inline int is_lms(const uint8_t *t, uint32_t i)
{
    return i > 0u && t[i] == 1u && t[i - 1u] == 0u;
}

static void sais_get_buckets(const uint32_t *s, uint32_t n, uint32_t K,
                             uint32_t *bkt, int end)
{
    memset(bkt, 0, (size_t)K * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        bkt[s[i]]++;
    }
    uint32_t sum = 0u;
    for (uint32_t c = 0u; c < K; c++) {
        sum += bkt[c];
        bkt[c] = end ? sum : (sum - bkt[c]);
    }
}

static void sais_induce_l(const uint32_t *s, int32_t *sa, const uint8_t *t,
                          uint32_t n, uint32_t K, uint32_t *bkt)
{
    sais_get_buckets(s, n, K, bkt, 0);
    for (uint32_t i = 0u; i < n; i++) {
        int32_t j = sa[i] - 1;
        if (j >= 0 && t[j] == 0u) {
            sa[bkt[s[j]]++] = j;
        }
    }
}

static void sais_induce_s(const uint32_t *s, int32_t *sa, const uint8_t *t,
                          uint32_t n, uint32_t K, uint32_t *bkt)
{
    sais_get_buckets(s, n, K, bkt, 1);
    for (uint32_t i = n; i > 0u; i--) {
        int32_t j = sa[i - 1u] - 1;
        if (j >= 0 && t[j] == 1u) {
            sa[--bkt[s[j]]] = j;
        }
    }
}

// Linear-time O(n) SA-IS suffix array construction.
// s[0..n-1] has alphabet [0, K) with unique sentinel s[n-1] == 0.
static int sais_u32(const uint32_t *s, int32_t *sa, uint32_t n, uint32_t K)
{
    if (n == 0u) return 0;
    if (n == 1u) {
        sa[0] = 0;
        return 0;
    }
    if (n == 2u) {
        sa[0] = 1;
        sa[1] = 0;
        return 0;
    }

    uint8_t *t = (uint8_t *)malloc((size_t)n);
    uint32_t *bkt = (uint32_t *)malloc((size_t)K * sizeof(uint32_t));
    if (t == NULL || bkt == NULL) {
        free(t);
        free(bkt);
        return -1;
    }

    // 1 = S-type, 0 = L-type.
    t[n - 1u] = 1u;
    t[n - 2u] = 0u;
    for (uint32_t i = n - 2u; i > 0u; i--) {
        uint32_t idx = i - 1u;
        if (s[idx] < s[idx + 1u]) {
            t[idx] = 1u;
        } else if (s[idx] > s[idx + 1u]) {
            t[idx] = 0u;
        } else {
            t[idx] = t[idx + 1u];
        }
    }

    for (uint32_t i = 0u; i < n; i++) {
        sa[i] = -1;
    }
    sais_get_buckets(s, n, K, bkt, 1);
    for (uint32_t i = 1u; i < n; i++) {
        if (is_lms(t, i)) {
            sa[--bkt[s[i]]] = (int32_t)i;
        }
    }
    sais_induce_l(s, sa, t, n, K, bkt);
    sais_induce_s(s, sa, t, n, K, bkt);

    // Compact sorted LMS indices into sa[0..n1-1].
    uint32_t n1 = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t pos = (uint32_t)sa[i];
        if (is_lms(t, pos)) {
            sa[n1++] = (int32_t)pos;
        }
    }

    // Name LMS substrings in sa[n1..n-1].
    for (uint32_t i = n1; i < n; i++) {
        sa[i] = -1;
    }
    uint32_t name = 0u;
    int32_t prev = -1;
    for (uint32_t i = 0u; i < n1; i++) {
        uint32_t pos = (uint32_t)sa[i];
        int diff = 0;
        if (prev < 0) {
            diff = 1;
        } else {
            for (uint32_t d = 0u; d < n; d++) {
                uint32_t p1 = pos + d;
                uint32_t p2 = (uint32_t)prev + d;
                if (p1 >= n || p2 >= n || s[p1] != s[p2] || t[p1] != t[p2]) {
                    diff = 1;
                    break;
                }
                if (d > 0u && (is_lms(t, p1) || is_lms(t, p2))) {
                    break;
                }
            }
        }
        if (diff) {
            if (prev >= 0) name++;
            prev = (int32_t)pos;
        }
        sa[n1 + (pos >> 1)] = (int32_t)name;
    }
    uint32_t K1 = name + 1u;

    uint32_t *s1 = (uint32_t *)malloc((size_t)n1 * sizeof(uint32_t));
    int32_t *sa1 = (int32_t *)malloc((size_t)n1 * sizeof(int32_t));
    uint32_t *lms_pos = (uint32_t *)malloc((size_t)n1 * sizeof(uint32_t));
    if (s1 == NULL || sa1 == NULL || lms_pos == NULL) {
        free(s1);
        free(sa1);
        free(lms_pos);
        free(t);
        free(bkt);
        return -1;
    }

    uint32_t j = 0u;
    for (uint32_t i = n1; i < n; i++) {
        if (sa[i] >= 0) {
            s1[j++] = (uint32_t)sa[i];
        }
    }
    if (K1 < n1) {
        if (sais_u32(s1, sa1, n1, K1) != 0) {
            free(s1);
            free(sa1);
            free(lms_pos);
            free(t);
            free(bkt);
            return -1;
        }
    } else {
        for (uint32_t i = 0u; i < n1; i++) {
            sa1[s1[i]] = (int32_t)i;
        }
    }
    free(s1);

    // Map sorted LMS order back to text positions and induce final SA.
    j = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        if (is_lms(t, i)) {
            lms_pos[j++] = i;
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        sa[i] = -1;
    }
    sais_get_buckets(s, n, K, bkt, 1);
    for (uint32_t i = n1; i > 0u; i--) {
        uint32_t pos = lms_pos[(uint32_t)sa1[i - 1u]];
        sa[--bkt[s[pos]]] = (int32_t)pos;
    }
    free(sa1);
    free(lms_pos);

    sais_induce_l(s, sa, t, n, K, bkt);
    sais_induce_s(s, sa, t, n, K, bkt);

    free(t);
    free(bkt);
    return 0;
}

bm_status bm_cpu_bio_fm_build(const uint8_t *ref, uint32_t ref_len,
                              void *index_out, size_t index_bytes)
{
    size_t need = bm_bio_fm_index_bytes(ref_len);
    if (need == 0u || ref == NULL || index_out == NULL || index_bytes < need) {
        return BM_ERR_ARG;
    }
    if (ptrs_overlap(index_out, need, ref, ref_len)) {
        return BM_ERR_ARG;
    }

    const uint32_t M = ref_len + 1u;
    uint32_t *text = (uint32_t *)malloc((size_t)M * sizeof(uint32_t));
    int32_t *sa = (int32_t *)malloc((size_t)M * sizeof(int32_t));
    if (text == NULL || sa == NULL) {
        free(text);
        free(sa);
        return BM_ERR_MEMORY;
    }

    uint32_t counts[4] = {0u, 0u, 0u, 0u};
    for (uint32_t i = 0u; i < ref_len; i++) {
        uint8_t b = decode_dna_ascii(ref[i]);
        if (b >= 4u) {
            free(text);
            free(sa);
            return BM_ERR_ARG;
        }
        text[i] = (uint32_t)b + 1u; // 1..4 so 0 is unique '$'
        counts[b]++;
    }
    text[ref_len] = 0u;

    if (sais_u32(text, sa, M, 5u) != 0) {
        free(text);
        free(sa);
        return BM_ERR_MEMORY;
    }

    uint32_t num_blocks = (M >> 6) + 1u;
    bm_bio_fm_header *hdr = (bm_bio_fm_header *)index_out;
    bm_bio_fm_block *blocks =
        (bm_bio_fm_block *)((uint8_t *)index_out + sizeof(bm_bio_fm_header));
    memset(blocks, 0, (size_t)num_blocks * sizeof(bm_bio_fm_block));

    hdr->ref_len = ref_len;
    hdr->primary_idx = 0u;
    hdr->num_blocks = num_blocks;
    hdr->pad = 0u;
    hdr->c_tab[0] = 1u;
    hdr->c_tab[1] = 1u + counts[0];
    hdr->c_tab[2] = hdr->c_tab[1] + counts[1];
    hdr->c_tab[3] = hdr->c_tab[2] + counts[2];

    uint32_t run_occ[4] = {0u, 0u, 0u, 0u};
    for (uint32_t blk = 0u; blk < num_blocks; blk++) {
        blocks[blk].occ[0] = run_occ[0];
        blocks[blk].occ[1] = run_occ[1];
        blocks[blk].occ[2] = run_occ[2];
        blocks[blk].occ[3] = run_occ[3];
        uint32_t base = blk << 6;
        uint32_t lim = (base + 64u <= M) ? 64u : (base < M ? M - base : 0u);
        uint64_t b0 = 0ull, b1 = 0ull;
        for (uint32_t r = 0u; r < lim; r++) {
            uint32_t pos = base + r;
            uint32_t s = (uint32_t)sa[pos];
            if (s == 0u) {
                hdr->primary_idx = pos;
                // Stored as 0 in bitplanes and excluded via primary_idx check.
            } else {
                uint32_t c = text[s - 1u] - 1u; // 0..3
                if (c & 1u) b0 |= (1ull << r);
                if (c & 2u) b1 |= (1ull << r);
                run_occ[c]++;
            }
        }
        blocks[blk].b0 = b0;
        blocks[blk].b1 = b1;
    }

    free(text);
    free(sa);
    return BM_OK;
}

static inline uint32_t fm_occ_cpu(const bm_bio_fm_block *blocks,
                                  uint32_t primary_blk, uint32_t primary_rem,
                                  uint32_t c, uint32_t pos)
{
    uint32_t blk = pos >> 6;
    uint32_t rem = pos & 63u;
    const bm_bio_fm_block *b = &blocks[blk];
    uint32_t cnt = b->occ[c];
    if (rem != 0u) {
        uint64_t m0 = (c & 1u) ? b->b0 : ~b->b0;
        uint64_t m1 = (c & 2u) ? b->b1 : ~b->b1;
        uint64_t mask = (1ull << rem) - 1ull;
        cnt += (uint32_t)__builtin_popcountll((m0 & m1) & mask);
        if (c == 0u && blk == primary_blk && primary_rem < rem) {
            cnt--;
        }
    }
    return cnt;
}

typedef struct fm_count_job {
    const bm_bio_fm_header *hdr;
    const bm_bio_fm_block *blocks;
    const uint8_t *reads;
    const uint32_t *read_lens;
    bm_bio_fm_interval *out;
    uint32_t read_len;
    uint32_t read_stride;
    uint32_t r_start;
    uint32_t r_end;
    uint32_t n_threads;
} fm_count_job;

static void fm_count_worker(void *vctx, uint32_t tid)
{
    fm_count_job *job = (fm_count_job *)vctx;
    uint32_t total = job->r_end - job->r_start;
    uint32_t r0 =
        job->r_start + (uint32_t)(((uint64_t)total * tid) / job->n_threads);
    uint32_t r1 = job->r_start +
                  (uint32_t)(((uint64_t)total * (tid + 1u)) / job->n_threads);
    if (r0 >= r1) {
        return;
    }

    const bm_bio_fm_block *blocks = job->blocks;
    const uint32_t M = job->hdr->ref_len + 1u;
    const uint32_t pblk = job->hdr->primary_idx >> 6;
    const uint32_t prem = job->hdr->primary_idx & 63u;
    const uint32_t c0 = job->hdr->c_tab[0];
    const uint32_t c1 = job->hdr->c_tab[1];
    const uint32_t c2 = job->hdr->c_tab[2];
    const uint32_t c3 = job->hdr->c_tab[3];
    const uint32_t c_tab[4] = {c0, c1, c2, c3};
    const uint8_t *lut = get_dna_lut();
    const uint32_t rs = job->read_stride;
    const uint32_t max_rl = job->read_len;

    // 8-read software-pipelined batching hides L2 latency across 8 reads
    // simultaneously and fuses same-block (sp >> 6 == ep >> 6) queries.
    uint32_t r = r0;
    if (job->read_lens == NULL) {
        for (; r + 8u <= r1; r += 8u) {
            uint32_t sp[8], ep[8];
            const uint8_t *rp[8];
            uint32_t active_mask = 0xFFu;
            for (uint32_t u = 0u; u < 8u; u++) {
                sp[u] = 0u;
                ep[u] = M;
                rp[u] = job->reads + (size_t)(r + u) * rs;
            }
            for (uint32_t step = max_rl; step > 0u && active_mask != 0u;
                 step--) {
                uint32_t idx = step - 1u;
                for (uint32_t u = 0u; u < 8u; u++) {
                    if (!(active_mask & (1u << u))) continue;
                    // Prefetch next active read's blocks ahead.
                    uint32_t nx = (u + 4u) & 7u;
                    if (active_mask & (1u << nx)) {
                        __builtin_prefetch(&blocks[sp[nx] >> 6], 0, 1);
                        __builtin_prefetch(&blocks[ep[nx] >> 6], 0, 1);
                    }
                    uint8_t c = lut[rp[u][idx]];
                    if (c >= 4u) {
                        sp[u] = 0u;
                        ep[u] = 0u;
                        active_mask &= ~(1u << u);
                        continue;
                    }
                    uint32_t sb = sp[u] >> 6;
                    uint32_t eb = ep[u] >> 6;
                    uint32_t cb = c_tab[c];
                    if (sb == eb) {
                        const bm_bio_fm_block *b = &blocks[sb];
                        uint32_t base_occ = b->occ[c];
                        uint64_t m0 = (c & 1u) ? b->b0 : ~b->b0;
                        uint64_t m1 = (c & 2u) ? b->b1 : ~b->b1;
                        uint64_t bits = m0 & m1;
                        uint32_t sr = sp[u] & 63u;
                        uint32_t er = ep[u] & 63u;
                        uint32_t os = base_occ;
                        if (sr != 0u) {
                            os += (uint32_t)__builtin_popcountll(
                                bits & ((1ull << sr) - 1ull));
                            if (c == 0u && sb == pblk && prem < sr) os--;
                        }
                        uint32_t oe = base_occ;
                        if (er != 0u) {
                            oe += (uint32_t)__builtin_popcountll(
                                bits & ((1ull << er) - 1ull));
                            if (c == 0u && sb == pblk && prem < er) oe--;
                        }
                        sp[u] = cb + os;
                        ep[u] = cb + oe;
                    } else {
                        sp[u] = cb + fm_occ_cpu(blocks, pblk, prem, c, sp[u]);
                        ep[u] = cb + fm_occ_cpu(blocks, pblk, prem, c, ep[u]);
                    }
                    if (sp[u] >= ep[u]) {
                        sp[u] = 0u;
                        ep[u] = 0u;
                        active_mask &= ~(1u << u);
                    }
                }
            }
            for (uint32_t u = 0u; u < 8u; u++) {
                job->out[r + u].sp = sp[u];
                job->out[r + u].ep = ep[u];
            }
        }
    }

    for (; r < r1; r++) {
        uint32_t rl = job->read_lens != NULL ? job->read_lens[r] : max_rl;
        if (rl > max_rl) rl = max_rl;
        const uint8_t *rp = job->reads + (size_t)r * rs;
        uint32_t sp = 0u, ep = M;
        for (uint32_t step = rl; step > 0u; step--) {
            uint8_t c = lut[rp[step - 1u]];
            if (c >= 4u) {
                sp = 0u;
                ep = 0u;
                break;
            }
            uint32_t cb = c_tab[c];
            sp = cb + fm_occ_cpu(blocks, pblk, prem, c, sp);
            ep = cb + fm_occ_cpu(blocks, pblk, prem, c, ep);
            if (sp >= ep) {
                sp = 0u;
                ep = 0u;
                break;
            }
        }
        job->out[r].sp = sp;
        job->out[r].ep = ep;
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_bio_fm_count_range(
    const bm_bio_fm_count_desc *desc, const void *index_data,
    size_t index_bytes, const uint8_t *reads, const uint32_t *read_lens,
    bm_bio_fm_interval *out_intervals, uint32_t r_start, uint32_t r_end,
    uint32_t threads)
{
    size_t need = bm_bio_fm_index_bytes(desc->ref_len);
    if (need == 0u || index_bytes < need) {
        return BM_ERR_ARG;
    }
    const bm_bio_fm_header *hdr = (const bm_bio_fm_header *)index_data;
    uint32_t exp_blocks = ((desc->ref_len + 1u) >> 6) + 1u;
    if (hdr->ref_len != desc->ref_len || hdr->num_blocks != exp_blocks ||
        hdr->primary_idx > desc->ref_len) {
        return BM_ERR_FORMAT;
    }
    if (r_start >= r_end) {
        return BM_OK;
    }
    const uint32_t rs =
        desc->read_stride == 0u ? desc->read_len : desc->read_stride;
    const uint32_t count = r_end - r_start;
    const uint32_t nt =
        (count < 2048u) ? 1u : resolve_threads(threads, count, 512u);

    fm_count_job job = {
        .hdr = hdr,
        .blocks = (const bm_bio_fm_block *)((const uint8_t *)index_data +
                                            sizeof(bm_bio_fm_header)),
        .reads = reads,
        .read_lens = read_lens,
        .out = out_intervals,
        .read_len = desc->read_len,
        .read_stride = rs,
        .r_start = r_start,
        .r_end = r_end,
        .n_threads = nt,
    };
    if (nt <= 1u) {
        fm_count_worker(&job, 0u);
    } else {
        bm_sme_pool_run(fm_count_worker, &job, nt);
    }
    return BM_OK;
}

bm_status bm_cpu_bio_fm_count(const bm_bio_fm_count_desc *desc,
                              const void *index_data, size_t index_bytes,
                              const uint8_t *reads, const uint32_t *read_lens,
                              bm_bio_fm_interval *out_intervals,
                              uint32_t threads)
{
    bm_status st = bm_bio_fm_count_desc_check(desc);
    if (st != BM_OK) {
        return st;
    }
    if (threads > BM_BIO_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (index_data == NULL || reads == NULL || out_intervals == NULL) {
        return BM_ERR_ARG;
    }
    size_t need = bm_bio_fm_index_bytes(desc->ref_len);
    size_t rs = desc->read_stride == 0u ? desc->read_len : desc->read_stride;
    size_t o_bytes = (size_t)desc->n_reads * sizeof(bm_bio_fm_interval);
    if (ptrs_overlap(out_intervals, o_bytes, index_data, need) ||
        ptrs_overlap(out_intervals, o_bytes, reads,
                     (size_t)desc->n_reads * rs) ||
        ptrs_overlap(out_intervals, o_bytes, read_lens,
                     (size_t)desc->n_reads * sizeof(uint32_t))) {
        return BM_ERR_ARG;
    }
    return bm_cpu_bio_fm_count_range(desc, index_data, index_bytes, reads,
                                     read_lens, out_intervals, 0u,
                                     desc->n_reads, threads);
}
