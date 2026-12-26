// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SAMPLE_SORT_H
#define BAREMETAL_SAMPLE_SORT_H

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Ordering of sampling candidates, shared by the host samplers
// (bm_llm_sample_f16) and the speculative-decode filter
// (build_filtered_probs_f32). The order is total and independent of the sort:
// value descending, then token index ascending.
typedef struct bm_sample_cand {
    float val;
    uint32_t idx;
} bm_sample_cand;

// True when a ranks after b, i.e. a is the one a top-k heap evicts.
static inline int bm_sample_cand_worse(bm_sample_cand a, bm_sample_cand b)
{
    return (a.val < b.val) || (a.val == b.val && a.idx > b.idx);
}

// qsort comparator for the same order. It is the fallback for every candidate
// set bm_sample_sort_full() does not take: fewer candidates than the
// vocabulary, so their values are a heap selection rather than a full row.
static inline int bm_sample_cmp_desc(const void *pa, const void *pb)
{
    const bm_sample_cand *a = pa;
    const bm_sample_cand *b = pb;
    if (a->val > b->val) {
        return -1;
    }
    if (a->val < b->val) {
        return 1;
    }
    return (a->idx > b->idx) - (a->idx < b->idx);
}

static inline void bm_sample_heap_sift_down(bm_sample_cand *heap, uint32_t n,
                                            uint32_t pos)
{
    bm_sample_cand item = heap[pos];
    for (;;) {
        uint32_t left = (pos << 1) + 1u;
        if (left >= n) {
            break;
        }
        uint32_t worst = left;
        uint32_t right = left + 1u;
        if (right < n && bm_sample_cand_worse(heap[right], heap[left])) {
            worst = right;
        }
        if (!bm_sample_cand_worse(heap[worst], item)) {
            break;
        }
        heap[pos] = heap[worst];
        pos = worst;
    }
    heap[pos] = item;
}

// Scratch for bm_sample_sort_full(): one monotone key per candidate, one
// staging array of candidates and 257 counters per radix pass.
typedef struct bm_sample_sort_scratch {
    uint16_t *keys;
    bm_sample_cand *aux;
    uint32_t *counts;
} bm_sample_sort_scratch;

static inline size_t bm_sample_round8(size_t bytes)
{
    return (bytes + 7u) & ~(size_t)7u;
}

// Bytes to allocate for one bm_sample_sort_scratch_init() over n candidates.
static inline size_t bm_sample_sort_scratch_bytes(uint32_t n)
{
    return bm_sample_round8((size_t)n * sizeof(uint16_t)) +
           (size_t)n * sizeof(bm_sample_cand) + 257u * sizeof(uint32_t);
}

// Carve the scratch out of a block of at least bm_sample_sort_scratch_bytes(n)
// bytes. The block is 8-byte aligned so every part of the scratch is.
static inline bm_sample_sort_scratch bm_sample_sort_scratch_init(void *block,
                                                                uint32_t n)
{
    bm_sample_sort_scratch s;
    unsigned char *p = block;
    s.keys = (uint16_t *)(void *)p;
    p += bm_sample_round8((size_t)n * sizeof(uint16_t));
    s.aux = (bm_sample_cand *)(void *)p;
    p += (size_t)n * sizeof(bm_sample_cand);
    s.counts = (uint32_t *)(void *)p;
    return s;
}

// Monotone descending key over the FP16 bit pattern a candidate value came
// from. Converting FP16 to FP32 is exact and order preserving, so ordering by
// this key orders by value, with -0.0 folded onto +0.0 exactly as the float
// comparison treats them. NaN never reaches a sort: both callers reject
// non-finite logits before ordering.
static inline uint16_t bm_sample_desc_key(uint16_t bits)
{
    if (bits == 0x8000u) {
        bits = 0x0000u;
    }
    const uint16_t sgn = (uint16_t)(bits >> 15);
    const uint16_t asc =
        (uint16_t)(bits ^ (uint16_t)(((uint16_t)(-(int16_t)sgn)) | 0x8000u));
    return (uint16_t)(0xFFFFu - asc);
}

// Stable two-pass LSD counting sort of n candidates, ordering them exactly as
// qsort(cands, n, sizeof *cands, bm_sample_cmp_desc) does: O(n) instead of
// O(n log n), which at n = 128,256 is 0.15 ms instead of 11.4 ms. Stability
// over the index-ascending input is what reproduces the tie-break.
//
// Requires keys_f16[cands[i].idx] to be the FP16 pattern cands[i].val came from
// and every idx below n, which holds when the candidates are a vocabulary row.
static inline void bm_sample_sort_full(bm_sample_cand *cands,
                                       const uint16_t *keys_f16,
                                       const bm_sample_sort_scratch *scratch,
                                       uint32_t n)
{
    uint16_t *keys = scratch->keys;
    bm_sample_cand *aux = scratch->aux;
    uint32_t *counts = scratch->counts;

    for (uint32_t i = 0u; i < n; i++) {
        keys[i] = bm_sample_desc_key(keys_f16[i]);
    }
    memset(counts, 0, 257u * sizeof *counts);
    for (uint32_t i = 0u; i < n; i++) {
        counts[(keys[i] & 0xFFu) + 1u]++;
    }
    for (uint32_t i = 0u; i < 256u; i++) {
        counts[i + 1u] += counts[i];
    }
    for (uint32_t i = 0u; i < n; i++) {
        aux[counts[keys[i] & 0xFFu]++] = cands[i];
    }

    memset(counts, 0, 257u * sizeof *counts);
    for (uint32_t i = 0u; i < n; i++) {
        counts[(keys[aux[i].idx] >> 8) + 1u]++;
    }
    for (uint32_t i = 0u; i < 256u; i++) {
        counts[i + 1u] += counts[i];
    }
    for (uint32_t i = 0u; i < n; i++) {
        cands[counts[keys[aux[i].idx] >> 8]++] = aux[i];
    }
}

#endif
