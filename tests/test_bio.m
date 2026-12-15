// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/bio.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static void fill_sym_pairs(uint64_t seed, uint32_t B, uint32_t lq, uint32_t lr,
                           uint32_t qs, uint32_t rs, uint32_t alpha,
                           uint8_t *queries, uint8_t *refs)
{
    uint64_t rng = seed;
    for (uint32_t b = 0u; b < B; b++) {
        uint8_t *r = refs + (size_t)b * rs;
        uint8_t *q = queries + (size_t)b * qs;
        for (uint32_t j = 0u; j < lr; j++) {
            r[j] = (uint8_t)(sm64(&rng) % alpha);
        }
        uint32_t rpos = (lr > 8u) ? (uint32_t)(sm64(&rng) % (lr / 4u + 1u)) : 0u;
        for (uint32_t i = 0u; i < lq; i++) {
            uint64_t rv = sm64(&rng);
            if (rpos < lr && (rv & 15u) < 12u) {
                q[i] = r[rpos++];
            } else if (rpos < lr && (rv & 15u) == 12u) {
                q[i] = (uint8_t)((r[rpos++] + 1u + (rv >> 8)) % alpha);
            } else if ((rv & 15u) == 13u && rpos + 1u < lr) {
                rpos += 2u; // deletion in query
                q[i] = (rpos < lr) ? r[rpos++] : (uint8_t)(rv % alpha);
            } else {
                q[i] = (uint8_t)((rv >> 16) % alpha); // insertion / random
            }
        }
    }
}

static void fill_ascii_dna(uint64_t seed, uint32_t n, uint32_t n_rate_pct,
                           uint8_t *seq)
{
    static const char bases[8] = {'A', 'C', 'G', 'T', 'a', 'c', 'g', 't'};
    uint64_t rng = seed;
    for (uint32_t i = 0u; i < n; i++) {
        uint64_t rv = sm64(&rng);
        if (n_rate_pct > 0u && (rv % 100u) < n_rate_pct) {
            seq[i] = (uint8_t)((rv & 0x100u) ? 'N' : 'X');
        } else {
            seq[i] = (uint8_t)bases[(rv >> 12) & 7u];
        }
    }
}

// ---------------------------------------------------------------------------
// Exact Independent Pure-int64 / Brute-Force References
// ---------------------------------------------------------------------------

static bm_bio_align_result ref_gotoh_i64(const uint8_t *q, uint32_t lq,
                                         const uint8_t *r, uint32_t lr,
                                         uint32_t alpha,
                                         const int32_t *score_mat, int32_t go,
                                         int32_t ge, int is_nw)
{
    bm_bio_align_result out = {0, 0u, 0u, 0u};
    if (!is_nw) {
        if (lq == 0u || lr == 0u) return out;
    } else {
        out.query_end = lq;
        out.ref_end = lr;
        if (lq == 0u && lr == 0u) return out;
        if (lq == 0u) {
            out.score = -(go + (int32_t)lr * ge);
            return out;
        }
        if (lr == 0u) {
            out.score = -(go + (int32_t)lq * ge);
            return out;
        }
    }
    const int64_t NINF = -(1ll << 50);
    const int64_t go64 = go, ge64 = ge, goge = go64 + ge64;
    size_t rows = (size_t)lq + 1u;
    size_t cols = (size_t)lr + 1u;
    int64_t *H = (int64_t *)calloc(rows * cols, sizeof(int64_t));
    int64_t *E = (int64_t *)malloc(rows * cols * sizeof(int64_t));
    int64_t *F = (int64_t *)malloc(rows * cols * sizeof(int64_t));
    for (size_t k = 0u; k < rows * cols; k++) {
        E[k] = NINF;
        F[k] = NINF;
    }
    if (is_nw) {
        for (uint32_t i = 1u; i <= lq; i++) H[(size_t)i * cols] = -(go64 + i * ge64);
        for (uint32_t j = 1u; j <= lr; j++) H[j] = -(go64 + j * ge64);
    }

    int64_t best = 0;
    uint32_t bi = 0u, bj = 0u;
    for (uint32_t j = 1u; j <= lr; j++) {
        uint32_t rs = r[j - 1u] < alpha ? r[j - 1u] : (alpha - 1u);
        for (uint32_t i = 1u; i <= lq; i++) {
            uint32_t qs = q[i - 1u] < alpha ? q[i - 1u] : (alpha - 1u);
            int64_t sub = score_mat[qs * alpha + rs];
            int64_t e1 = H[(size_t)i * cols + (j - 1u)] - goge;
            int64_t e2 = E[(size_t)i * cols + (j - 1u)] - ge64;
            int64_t ev = e1 > e2 ? e1 : e2;
            int64_t f1 = H[(size_t)(i - 1u) * cols + j] - goge;
            int64_t f2 = F[(size_t)(i - 1u) * cols + j] - ge64;
            int64_t fv = f1 > f2 ? f1 : f2;
            int64_t dg = H[(size_t)(i - 1u) * cols + (j - 1u)] + sub;
            int64_t hv = dg;
            if (ev > hv) hv = ev;
            if (fv > hv) hv = fv;
            if (!is_nw && hv < 0) hv = 0;
            E[(size_t)i * cols + j] = ev;
            F[(size_t)i * cols + j] = fv;
            H[(size_t)i * cols + j] = hv;
            if (!is_nw && hv > best) {
                best = hv;
                bi = i;
                bj = j;
            }
        }
    }
    if (!is_nw) {
        out.score = (int32_t)best;
        out.query_end = bi;
        out.ref_end = bj;
    } else {
        out.score = (int32_t)H[(size_t)lq * cols + lr];
        out.query_end = lq;
        out.ref_end = lr;
    }
    free(H);
    free(E);
    free(F);
    return out;
}

static bm_bio_myers_result ref_wagner_fischer(const uint8_t *q, uint32_t lq,
                                              const uint8_t *r, uint32_t lr,
                                              uint32_t alpha, int semi)
{
    bm_bio_myers_result out = {0u, 0u};
    if (lq == 0u) {
        out.distance = semi ? 0u : lr;
        out.end_pos = semi ? 0u : lr;
        return out;
    }
    if (lr == 0u) {
        out.distance = lq;
        out.end_pos = 0u;
        return out;
    }
    uint32_t eff_a = (alpha == 0u) ? 256u : alpha;
    uint32_t *prev = (uint32_t *)malloc(((size_t)lq + 1u) * sizeof(uint32_t));
    uint32_t *cur = (uint32_t *)malloc(((size_t)lq + 1u) * sizeof(uint32_t));
    for (uint32_t i = 0u; i <= lq; i++) prev[i] = i;
    uint32_t best = lq, best_end = 0u;
    for (uint32_t j = 1u; j <= lr; j++) {
        cur[0] = semi ? 0u : j;
        uint8_t rc = (alpha == 4u) ? (r[j - 1u] & 3u) : r[j - 1u];
        for (uint32_t i = 1u; i <= lq; i++) {
            uint8_t qc = (alpha == 4u) ? (q[i - 1u] & 3u) : q[i - 1u];
            uint32_t cost =
                (qc == rc && (alpha == 4u || (uint32_t)qc < eff_a)) ? 0u : 1u;
            uint32_t a = prev[i - 1u] + cost;
            uint32_t b = cur[i - 1u] + 1u;
            uint32_t c = prev[i] + 1u;
            uint32_t mn = a < b ? a : b;
            if (c < mn) mn = c;
            cur[i] = mn;
        }
        uint32_t *tmp = prev; prev = cur; cur = tmp;
        if (semi && prev[lq] < best) {
            best = prev[lq];
            best_end = j;
        }
    }
    out.distance = semi ? best : prev[lq];
    out.end_pos = semi ? best_end : lr;
    free(prev);
    free(cur);
    return out;
}

static uint8_t ref_dna(uint8_t c)
{
    if (c == 'A' || c == 'a') return 0u;
    if (c == 'C' || c == 'c') return 1u;
    if (c == 'G' || c == 'g') return 2u;
    if (c == 'T' || c == 't') return 3u;
    return 0xFFu;
}

static uint32_t ref_minimizers_naive(const uint8_t *seq, uint32_t n_bases,
                                     uint32_t w, uint32_t k,
                                     bm_bio_minimizer *out, uint32_t cap)
{
    uint64_t need = (uint64_t)k + (uint64_t)w - 1ull;
    if ((uint64_t)n_bases < need) return 0u;
    uint32_t n_kmers = n_bases - k + 1u;
    uint32_t n_win = n_kmers - w + 1u;
    uint64_t *kh = (uint64_t *)malloc((size_t)n_kmers * sizeof(uint64_t));
    uint32_t *ks = (uint32_t *)malloc((size_t)n_kmers * sizeof(uint32_t));
    for (uint32_t p = 0u; p < n_kmers; p++) {
        uint64_t fwd = 0ull, rev = 0ull;
        int ok = 1;
        for (uint32_t d = 0u; d < k; d++) {
            uint8_t b = ref_dna(seq[p + d]);
            if (b >= 4u) { ok = 0; break; }
            fwd = (fwd << 2) | b;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << (2u * (k - 1u)));
        }
        if (ok) {
            ks[p] = (fwd <= rev) ? 0u : 1u;
            kh[p] = bm_bio_kmer_hash(fwd <= rev ? fwd : rev);
        } else {
            ks[p] = 0u;
            kh[p] = UINT64_MAX;
        }
    }
    uint32_t prev = UINT32_MAX, cnt = 0u;
    for (uint32_t t = 0u; t < n_win; t++) {
        uint64_t mh = UINT64_MAX;
        uint32_t mp = UINT32_MAX;
        for (uint32_t d = 0u; d < w; d++) {
            if (kh[t + d] < mh) {
                mh = kh[t + d];
                mp = t + d;
            }
        }
        if (mp != UINT32_MAX && mp != prev) {
            if (out != NULL && cnt < cap) {
                out[cnt].hash = mh;
                out[cnt].pos = mp;
                out[cnt].strand = ks[mp];
            }
            cnt++;
        }
        prev = mp;
    }
    free(kh);
    free(ks);
    return cnt;
}

static int cmp_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static uint32_t ref_kmer_count_naive(const uint8_t *seq, uint32_t n_bases,
                                     uint32_t k, uint64_t *ok, uint32_t *oc,
                                     uint32_t cap)
{
    if (n_bases < k) return 0u;
    uint32_t n_kmers = n_bases - k + 1u;
    uint64_t *raw = (uint64_t *)malloc((size_t)n_kmers * sizeof(uint64_t));
    uint32_t nv = 0u;
    for (uint32_t p = 0u; p < n_kmers; p++) {
        uint64_t fwd = 0ull, rev = 0ull;
        int okk = 1;
        for (uint32_t d = 0u; d < k; d++) {
            uint8_t b = ref_dna(seq[p + d]);
            if (b >= 4u) { okk = 0; break; }
            fwd = (fwd << 2) | b;
            rev = (rev >> 2) | ((uint64_t)(b ^ 3u) << (2u * (k - 1u)));
        }
        if (okk) raw[nv++] = (fwd <= rev) ? fwd : rev;
    }
    if (nv == 0u) {
        free(raw);
        return 0u;
    }
    qsort(raw, nv, sizeof(uint64_t), cmp_u64);
    uint32_t dist = 0u;
    uint32_t i = 0u;
    while (i < nv) {
        uint32_t j = i + 1u;
        while (j < nv && raw[j] == raw[i]) j++;
        if (dist < cap && ok != NULL && oc != NULL) {
            ok[dist] = raw[i];
            oc[dist] = j - i;
        }
        dist++;
        i = j;
    }
    free(raw);
    return dist;
}

static uint32_t ref_substring_count(const uint8_t *ref, uint32_t ref_len,
                                    const uint8_t *read, uint32_t rlen)
{
    if (rlen == 0u) return ref_len + 1u;
    for (uint32_t k = 0u; k < rlen; k++) {
        if (ref_dna(read[k]) >= 4u) return 0u;
    }
    if (rlen > ref_len) return 0u;
    uint32_t cnt = 0u;
    for (uint32_t i = 0u; i <= ref_len - rlen; i++) {
        int m = 1;
        for (uint32_t k = 0u; k < rlen; k++) {
            if (ref_dna(ref[i + k]) != ref_dna(read[k])) {
                m = 0;
                break;
            }
        }
        if (m) cnt++;
    }
    return cnt;
}

// ---------------------------------------------------------------------------
// Non-HW CPU Test Suite
// ---------------------------------------------------------------------------

static void test_validation_and_matrices(void)
{
    int32_t dna[16], blosum[24 * 24];
    CHECK(bm_bio_dna_score_matrix(2, -4, NULL) == BM_ERR_ARG, "dna null");
    CHECK(bm_bio_dna_score_matrix(2, -4, dna) == BM_OK, "dna ok");
    CHECK(dna[0] == 2 && dna[1] == -4 && dna[5] == 2 && dna[15] == 2, "dna vals");

    CHECK(bm_bio_blosum62_matrix(NULL) == BM_ERR_ARG, "blosum null");
    CHECK(bm_bio_blosum62_matrix(blosum) == BM_OK, "blosum ok");
    for (uint32_t i = 0u; i < 24u; i++) {
        for (uint32_t j = 0u; j < 24u; j++) {
            CHECK(blosum[i * 24u + j] == blosum[j * 24u + i],
                  "blosum symmetry %u,%u", i, j);
        }
    }
    CHECK(blosum[0] == 4 && blosum[17 * 24 + 17] == 11 &&
              blosum[23 * 24 + 23] == 1,
          "blosum diag");

    bm_bio_align_desc ad = {4u, 8u, 8u, 0u, 0u, 4u, 6, 1};
    CHECK(bm_bio_align_desc_check(NULL) == BM_ERR_ARG, "ad null");
    CHECK(bm_bio_align_desc_check(&ad) == BM_OK, "ad ok");
    ad.alphabet_size = 33u;
    CHECK(bm_bio_align_desc_check(&ad) == BM_ERR_ARG, "ad alpha>32");
    ad.alphabet_size = 4u;
    ad.gap_open = -1;
    CHECK(bm_bio_align_desc_check(&ad) == BM_ERR_ARG, "ad neg go");
    ad.gap_open = 6;
    ad.query_stride = 4u;
    CHECK(bm_bio_align_desc_check(&ad) == BM_ERR_ARG, "ad bad stride");

    bm_bio_myers_desc md = {4u, 64u, 64u, 0u, 0u, 4u, BM_BIO_MYERS_GLOBAL};
    CHECK(bm_bio_myers_desc_check(NULL) == BM_ERR_ARG, "md null");
    CHECK(bm_bio_myers_desc_check(&md) == BM_OK, "md ok");
    md.alphabet_size = 257u;
    CHECK(bm_bio_myers_desc_check(&md) == BM_ERR_ARG, "md alpha>256");

    bm_bio_minimizer_desc mind = {100u, 5u, 21u, 100u};
    CHECK(bm_bio_minimizer_desc_check(&mind) == BM_OK, "mind ok");
    mind.k = 32u;
    CHECK(bm_bio_minimizer_desc_check(&mind) == BM_ERR_ARG, "mind k=32");
    mind.k = 0u;
    CHECK(bm_bio_minimizer_desc_check(&mind) == BM_ERR_ARG, "mind k=0");

    bm_bio_kmer_desc kd = {100u, 15u, 100u};
    CHECK(bm_bio_kmer_desc_check(&kd) == BM_OK, "kd ok");
    kd.k = 32u;
    CHECK(bm_bio_kmer_desc_check(&kd) == BM_ERR_ARG, "kd k=32");

    CHECK(bm_bio_fm_index_bytes(0u) == 0u, "fm_bytes 0");
    CHECK(bm_bio_fm_index_bytes(64u) == 32u + 32u * 2u, "fm_bytes 64");

    // Threads > max and overlap checks
    uint8_t buf[256] = {0};
    bm_bio_align_result ares[4];
    bm_bio_align_desc ad2 = {4u, 8u, 8u, 0u, 0u, 4u, 2, 1};
    CHECK(bm_cpu_bio_sw_score(&ad2, buf, NULL, buf, NULL, dna, ares,
                              BM_BIO_MAX_THREADS + 1u) == BM_ERR_RANGE,
          "sw bad threads");
    CHECK(bm_cpu_bio_sw_score(&ad2, buf, NULL, buf, NULL, dna,
                              (bm_bio_align_result *)buf, 1u) == BM_ERR_ARG,
          "sw overlap");

    // Canonical hash must not map 0 -> 0 and must fit in 63 bits.
    CHECK(bm_bio_kmer_hash(0ull) != 0ull && bm_bio_kmer_hash(0ull) < UINT64_MAX,
          "kmer_hash(0)");
}

static void test_cpu_sw_nw_exact(void)
{
    int32_t dna[16], blosum[24 * 24];
    bm_bio_dna_score_matrix(2, -4, dna);
    bm_bio_blosum62_matrix(blosum);

    // 1. DNA batches across Farrar (B=1,3,7), 8-way (B=9), 16-way (B=33),
    // zero-score all-mismatch, long-gap, and asymmetric score matrix.
    const uint32_t batches[] = {1u, 3u, 7u, 9u, 33u};
    for (size_t bi = 0u; bi < sizeof(batches) / sizeof(batches[0]); bi++) {
        uint32_t B = batches[bi];
        uint32_t lq = 37u + (uint32_t)bi * 19u;
        uint32_t lr = 41u + (uint32_t)bi * 17u;
        uint32_t qs = lq + 3u;
        uint32_t rs = lr + 5u;
        uint8_t *Q = (uint8_t *)calloc((size_t)B * qs, 1u);
        uint8_t *R = (uint8_t *)calloc((size_t)B * rs, 1u);
        bm_bio_align_result *out_sw =
            (bm_bio_align_result *)calloc(B, sizeof *out_sw);
        bm_bio_align_result *out_nw =
            (bm_bio_align_result *)calloc(B, sizeof *out_nw);
        fill_sym_pairs(0x1101ull + bi * 97ull, B, lq, lr, qs, rs, 4u, Q, R);

        bm_bio_align_desc d = {B, lq, lr, qs, rs, 4u, 6, 1};
        CHECK(bm_cpu_bio_sw_score(&d, Q, NULL, R, NULL, dna, out_sw, 0u) ==
                  BM_OK,
              "cpu sw B=%u", B);
        CHECK(bm_cpu_bio_nw_score(&d, Q, NULL, R, NULL, dna, out_nw, 0u) ==
                  BM_OK,
              "cpu nw B=%u", B);
        for (uint32_t b = 0u; b < B; b++) {
            bm_bio_align_result rsw = ref_gotoh_i64(
                Q + (size_t)b * qs, lq, R + (size_t)b * rs, lr, 4u, dna, 6, 1,
                0);
            bm_bio_align_result rnw = ref_gotoh_i64(
                Q + (size_t)b * qs, lq, R + (size_t)b * rs, lr, 4u, dna, 6, 1,
                1);
            CHECK(out_sw[b].score == rsw.score &&
                      out_sw[b].query_end == rsw.query_end &&
                      out_sw[b].ref_end == rsw.ref_end,
                  "sw mismatch B=%u b=%u got(%d,%u,%u) ref(%d,%u,%u)", B, b,
                  out_sw[b].score, out_sw[b].query_end, out_sw[b].ref_end,
                  rsw.score, rsw.query_end, rsw.ref_end);
            CHECK(out_nw[b].score == rnw.score &&
                      out_nw[b].query_end == rnw.query_end &&
                      out_nw[b].ref_end == rnw.ref_end,
                  "nw mismatch B=%u b=%u got(%d,%u,%u) ref(%d,%u,%u)", B, b,
                  out_nw[b].score, out_nw[b].query_end, out_nw[b].ref_end,
                  rnw.score, rnw.query_end, rnw.ref_end);
        }
        free(Q); free(R); free(out_sw); free(out_nw);
    }

    // 2. Zero-score / all-mismatch + variable lengths (including 0-length).
    {
        uint32_t B = 18u, lq = 32u, lr = 32u;
        uint8_t Q[18 * 32], R[18 * 32];
        uint32_t ql[18], rl[18];
        memset(Q, 0, sizeof Q); // all A
        memset(R, 3, sizeof R); // all T -> 100% mismatch -> SW score == 0
        for (uint32_t b = 0u; b < B; b++) {
            ql[b] = (b == 0u) ? 0u : ((b * 7u) % lq + 1u);
            rl[b] = (b == 1u) ? 0u : ((b * 11u) % lr + 1u);
        }
        bm_bio_align_desc d = {B, lq, lr, 0u, 0u, 4u, 5, 2};
        bm_bio_align_result sw[18], nw[18];
        CHECK(bm_cpu_bio_sw_score(&d, Q, ql, R, rl, dna, sw, 2u) == BM_OK,
              "sw all-mis");
        CHECK(bm_cpu_bio_nw_score(&d, Q, ql, R, rl, dna, nw, 2u) == BM_OK,
              "nw all-mis");
        for (uint32_t b = 0u; b < B; b++) {
            CHECK(sw[b].score == 0 && sw[b].query_end == 0u &&
                      sw[b].ref_end == 0u,
                  "sw zero b=%u", b);
            bm_bio_align_result rnw = ref_gotoh_i64(
                Q + (size_t)b * lq, ql[b], R + (size_t)b * lr, rl[b], 4u, dna,
                5, 2, 1);
            CHECK(nw[b].score == rnw.score && nw[b].query_end == ql[b] &&
                      nw[b].ref_end == rl[b],
                  "nw varlen b=%u got=%d ref=%d", b, nw[b].score, rnw.score);
        }
    }

    // 3. BLOSUM62 24-letter protein + asymmetric matrix + int16-overflow boundary.
    {
        uint32_t B = 19u, lq = 73u, lr = 89u;
        uint8_t *Q = (uint8_t *)malloc((size_t)B * lq);
        uint8_t *R = (uint8_t *)malloc((size_t)B * lr);
        bm_bio_align_result sw[19], nw[19];
        fill_sym_pairs(0xB10562ull, B, lq, lr, lq, lr, 24u, Q, R);
        bm_bio_align_desc d = {B, lq, lr, 0u, 0u, 24u, 11, 1};
        CHECK(bm_cpu_bio_sw_score(&d, Q, NULL, R, NULL, blosum, sw, 0u) ==
                  BM_OK,
              "cpu blosum sw");
        CHECK(bm_cpu_bio_nw_score(&d, Q, NULL, R, NULL, blosum, nw, 0u) ==
                  BM_OK,
              "cpu blosum nw");
        for (uint32_t b = 0u; b < B; b++) {
            bm_bio_align_result rsw = ref_gotoh_i64(
                Q + (size_t)b * lq, lq, R + (size_t)b * lr, lr, 24u, blosum, 11,
                1, 0);
            bm_bio_align_result rnw = ref_gotoh_i64(
                Q + (size_t)b * lq, lq, R + (size_t)b * lr, lr, 24u, blosum, 11,
                1, 1);
            CHECK(sw[b].score == rsw.score && sw[b].query_end == rsw.query_end &&
                      sw[b].ref_end == rsw.ref_end,
                  "blosum sw b=%u", b);
            CHECK(nw[b].score == rnw.score, "blosum nw b=%u", b);
        }

        // int16/uint16 saturation boundary: +2000 match, -1000 mismatch on 64bp ->
        // score up to 128,000 (> 65,535), forcing int32x4_t overflow-safe path!
        int32_t huge_mat[16];
        bm_bio_dna_score_matrix(2000, -1000, huge_mat);
        huge_mat[0 * 4 + 1] = -700; // deliberately asymmetric too!
        huge_mat[1 * 4 + 0] = -1300;
        fill_sym_pairs(0x0FF16ull, 10u, 64u, 64u, 64u, 64u, 4u, Q, R);
        // Make pair 0 identical so score == 128,000 (> UINT16_MAX)
        memcpy(Q, R, 64u);
        bm_bio_align_desc hd = {10u, 64u, 64u, 0u, 0u, 4u, 1500, 300};
        CHECK(bm_cpu_bio_sw_score(&hd, Q, NULL, R, NULL, huge_mat, sw, 0u) ==
                  BM_OK,
              "cpu sw i32 overflow");
        CHECK(bm_cpu_bio_nw_score(&hd, Q, NULL, R, NULL, huge_mat, nw, 0u) ==
                  BM_OK,
              "cpu nw i32 overflow");
        CHECK(sw[0].score == 128000 && nw[0].score == 128000,
              "exact 128000 score got %d/%d", sw[0].score, nw[0].score);
        for (uint32_t b = 0u; b < 10u; b++) {
            bm_bio_align_result rsw = ref_gotoh_i64(
                Q + (size_t)b * 64u, 64u, R + (size_t)b * 64u, 64u, 4u,
                huge_mat, 1500, 300, 0);
            bm_bio_align_result rnw = ref_gotoh_i64(
                Q + (size_t)b * 64u, 64u, R + (size_t)b * 64u, 64u, 4u,
                huge_mat, 1500, 300, 1);
            CHECK(sw[b].score == rsw.score && sw[b].query_end == rsw.query_end &&
                      sw[b].ref_end == rsw.ref_end,
                  "huge sw b=%u got=%d ref=%d", b, sw[b].score, rsw.score);
            CHECK(nw[b].score == rnw.score, "huge nw b=%u got=%d ref=%d", b,
                  nw[b].score, rnw.score);
        }

        // Short-length, large-gap_extend NW boundary (must not wrap int16 -INF).
        int32_t zero_mat[16] = {0};
        fill_sym_pairs(0x0FF17ull, 10u, 3u, 3u, 3u, 3u, 4u, Q, R);
        bm_bio_align_desc lg = {10u, 3u, 3u, 0u, 0u, 4u, 0, 4000};
        CHECK(bm_cpu_bio_nw_score(&lg, Q, NULL, R, NULL, zero_mat, nw, 0u) ==
                  BM_OK,
              "cpu nw large ge");
        for (uint32_t b = 0u; b < 10u; b++) {
            bm_bio_align_result rnw = ref_gotoh_i64(
                Q + (size_t)b * 3u, 3u, R + (size_t)b * 3u, 3u, 4u, zero_mat,
                0, 4000, 1);
            CHECK(nw[b].score == rnw.score,
                  "large-ge nw b=%u got=%d ref=%d", b, nw[b].score, rnw.score);
        }
        free(Q); free(R);
    }
}

static void test_cpu_myers_exact(void)
{
    const uint32_t lens[] = {1u,   2u,   31u,  32u,  33u,  63u,  64u,  65u,
                             127u, 128u, 129u, 255u, 256u, 257u, 511u, 512u,
                             577u};
    for (size_t li = 0u; li < sizeof(lens) / sizeof(lens[0]); li++) {
        uint32_t lq = lens[li];
        uint32_t lr = lq + 29u;
        uint32_t B = 9u;
        uint8_t *Q = (uint8_t *)malloc((size_t)B * lq);
        uint8_t *R = (uint8_t *)malloc((size_t)B * lr);
        bm_bio_myers_result out_g[9], out_s[9];
        fill_sym_pairs(0x2200ull + li * 31ull, B, lq, lr, lq, lr, 4u, Q, R);
        // Embed an exact infix match for pair 0 in the middle of R.
        memcpy(R + 11u, Q, lq);

        bm_bio_myers_desc dg = {B, lq, lr, 0u, 0u, 4u, BM_BIO_MYERS_GLOBAL};
        bm_bio_myers_desc ds = {B, lq, lr, 0u, 0u, 4u, BM_BIO_MYERS_SEMIGLOBAL};
        CHECK(bm_cpu_bio_myers_ed(&dg, Q, NULL, R, NULL, out_g, 0u) == BM_OK,
              "myers glob lq=%u", lq);
        CHECK(bm_cpu_bio_myers_ed(&ds, Q, NULL, R, NULL, out_s, 0u) == BM_OK,
              "myers semi lq=%u", lq);
        CHECK(out_s[0].distance == 0u && out_s[0].end_pos <= 11u + lq,
              "myers exact infix lq=%u got(%u,%u)", lq, out_s[0].distance,
              out_s[0].end_pos);
        for (uint32_t b = 0u; b < B; b++) {
            bm_bio_myers_result rg = ref_wagner_fischer(
                Q + (size_t)b * lq, lq, R + (size_t)b * lr, lr, 4u, 0);
            bm_bio_myers_result rs = ref_wagner_fischer(
                Q + (size_t)b * lq, lq, R + (size_t)b * lr, lr, 4u, 1);
            CHECK(out_g[b].distance == rg.distance &&
                      out_g[b].end_pos == rg.end_pos,
                  "myers glob lq=%u b=%u got(%u,%u) ref(%u,%u)", lq, b,
                  out_g[b].distance, out_g[b].end_pos, rg.distance, rg.end_pos);
            CHECK(out_s[b].distance == rs.distance &&
                      out_s[b].end_pos == rs.end_pos,
                  "myers semi lq=%u b=%u got(%u,%u) ref(%u,%u)", lq, b,
                  out_s[b].distance, out_s[b].end_pos, rs.distance, rs.end_pos);
        }
        free(Q); free(R);
    }

    // General ASCII alphabet (alphabet_size == 0) + variable lengths including 0.
    {
        uint32_t B = 6u, lq = 140u, lr = 160u;
        uint8_t *Q = (uint8_t *)malloc((size_t)B * lq);
        uint8_t *R = (uint8_t *)malloc((size_t)B * lr);
        uint32_t ql[6] = {0u, 140u, 65u, 128u, 1u, 140u};
        uint32_t rl[6] = {50u, 0u, 160u, 128u, 20u, 160u};
        fill_ascii_dna(0x2299ull, B * lq, 5u, Q);
        fill_ascii_dna(0x22AAull, B * lr, 5u, R);
        bm_bio_myers_desc ds = {B, lq, lr, 0u, 0u, 0u, BM_BIO_MYERS_SEMIGLOBAL};
        bm_bio_myers_result out[6];
        CHECK(bm_cpu_bio_myers_ed(&ds, Q, ql, R, rl, out, 2u) == BM_OK,
              "myers ascii");
        for (uint32_t b = 0u; b < B; b++) {
            bm_bio_myers_result rs = ref_wagner_fischer(
                Q + (size_t)b * lq, ql[b], R + (size_t)b * lr, rl[b], 0u, 1);
            CHECK(out[b].distance == rs.distance &&
                      out[b].end_pos == rs.end_pos,
                  "myers ascii b=%u got(%u,%u) ref(%u,%u)", b,
                  out[b].distance, out[b].end_pos, rs.distance, rs.end_pos);
        }
        free(Q); free(R);
    }
}

static void test_cpu_minimizers_and_kmers(void)
{
    const uint32_t ks[] = {1u, 3u, 7u, 15u, 16u, 21u, 31u};
    const uint32_t ws[] = {1u, 2u, 4u, 5u, 11u, 15u, 64u, 80u};
    uint32_t N = 25000u;
    uint8_t *seq = (uint8_t *)malloc(N);
    fill_ascii_dna(0x3301ull, N, 3u, seq);
    // Insert a long N-run in the middle to test all-invalid windows!
    memset(seq + 10000u, 'N', 150u);

    bm_bio_minimizer *got =
        (bm_bio_minimizer *)malloc((size_t)N * sizeof *got);
    bm_bio_minimizer *ref =
        (bm_bio_minimizer *)malloc((size_t)N * sizeof *ref);
    for (size_t ki = 0u; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
        uint32_t k = ks[ki];
        uint32_t w = ws[ki % (sizeof(ws) / sizeof(ws[0]))];
        bm_bio_minimizer_desc d = {N, w, k, N};
        uint32_t gcnt = 0u;
        CHECK(bm_cpu_bio_minimizers(&d, seq, got, &gcnt, 0u) == BM_OK,
              "min k=%u w=%u", k, w);
        uint32_t rcnt = ref_minimizers_naive(seq, N, w, k, ref, N);
        CHECK(gcnt == rcnt, "min cnt k=%u w=%u got=%u ref=%u", k, w, gcnt, rcnt);
        if (gcnt == rcnt) {
            CHECK(memcmp(got, ref, (size_t)rcnt * sizeof *got) == 0,
                  "min exact k=%u w=%u", k, w);
        }
        // Range truncation check
        if (rcnt > 10u) {
            bm_bio_minimizer_desc dt = {N, w, k, 10u};
            uint32_t tcnt = 0u;
            CHECK(bm_cpu_bio_minimizers(&dt, seq, got, &tcnt, 0u) ==
                      BM_ERR_RANGE,
                  "min trunc rc");
            CHECK(tcnt == rcnt, "min trunc total");
            CHECK(memcmp(got, ref, 10u * sizeof *got) == 0, "min trunc prefix");
        }
    }

    // All-N sequence -> 0 minimizers and 0 k-mers.
    uint8_t alln[256];
    memset(alln, 'N', sizeof alln);
    uint32_t zc = 99u;
    bm_bio_minimizer_desc dn = {256u, 5u, 11u, 256u};
    CHECK(bm_cpu_bio_minimizers(&dn, alln, got, &zc, 0u) == BM_OK && zc == 0u,
          "min all-N");

    // K-mer counting parity across k = 1, 7, 15, 21, 31
    uint64_t *gk = (uint64_t *)malloc((size_t)N * sizeof(uint64_t));
    uint32_t *gc = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint64_t *rk = (uint64_t *)malloc((size_t)N * sizeof(uint64_t));
    uint32_t *rc = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    for (size_t ki = 0u; ki < sizeof(ks) / sizeof(ks[0]); ki++) {
        uint32_t k = ks[ki];
        bm_bio_kmer_desc kd = {N, k, N};
        uint32_t gdist = 0u;
        CHECK(bm_cpu_bio_kmer_count(&kd, seq, gk, gc, &gdist, 0u) == BM_OK,
              "kmer k=%u", k);
        uint32_t rdist = ref_kmer_count_naive(seq, N, k, rk, rc, N);
        CHECK(gdist == rdist, "kmer dist k=%u got=%u ref=%u", k, gdist, rdist);
        if (gdist == rdist) {
            CHECK(memcmp(gk, rk, (size_t)rdist * sizeof(uint64_t)) == 0 &&
                      memcmp(gc, rc, (size_t)rdist * sizeof(uint32_t)) == 0,
                  "kmer exact k=%u", k);
        }
    }
    bm_bio_kmer_desc kn = {256u, 11u, 256u};
    zc = 77u;
    CHECK(bm_cpu_bio_kmer_count(&kn, alln, gk, gc, &zc, 0u) == BM_OK &&
              zc == 0u,
          "kmer all-N");

    free(seq); free(got); free(ref); free(gk); free(gc); free(rk); free(rc);
}

static void test_cpu_fm_index_exact(void)
{
    // Edge-case references: len=1, len=2, all-A, periodic, block boundaries 63/64/65/128.
    const char *edge_refs[] = {
        "A", "AA", "AT", "TA", "ACGTACGTACGTACGT",
        ("AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"
         "AAAAAAAAAAAAAAAAAAAA"),
    };
    for (size_t ei = 0u; ei < sizeof(edge_refs) / sizeof(edge_refs[0]); ei++) {
        const uint8_t *ref = (const uint8_t *)edge_refs[ei];
        uint32_t rlen = (uint32_t)strlen(edge_refs[ei]);
        size_t ibytes = bm_bio_fm_index_bytes(rlen);
        void *idx = malloc(ibytes);
        CHECK(bm_cpu_bio_fm_build(ref, rlen, idx, ibytes) == BM_OK,
              "fm build edge %zu", ei);
        const char *qlist[] = {"A", "T", "AA", "AT", "ACGT", "GT", "N", "GGG"};
        uint8_t reads[8 * 8];
        uint32_t rlens[8];
        memset(reads, 'A', sizeof reads);
        for (uint32_t r = 0u; r < 8u; r++) {
            rlens[r] = (uint32_t)strlen(qlist[r]);
            memcpy(reads + r * 8u, qlist[r], rlens[r]);
        }
        bm_bio_fm_count_desc fd = {8u, 8u, 8u, rlen};
        bm_bio_fm_interval out[8];
        CHECK(bm_cpu_bio_fm_count(&fd, idx, ibytes, reads, rlens, out, 0u) ==
                  BM_OK,
              "fm count edge %zu", ei);
        for (uint32_t r = 0u; r < 8u; r++) {
            uint32_t exp = ref_substring_count(ref, rlen, reads + r * 8u,
                                               rlens[r]);
            uint32_t got = out[r].ep - out[r].sp;
            CHECK(got == exp, "fm edge %zu r=%u got=%u exp=%u", ei, r, got, exp);
            if (exp == 0u) {
                CHECK(out[r].sp == 0u && out[r].ep == 0u, "fm empty norm");
            }
        }
        free(idx);
    }

    // Realistic 4096-bp reference with repeats + 2048 reads (uniform + 8-read pipelined path)
    {
        uint32_t ref_len = 4096u, n_reads = 2048u, read_len = 16u;
        uint8_t *ref = (uint8_t *)malloc(ref_len);
        fill_ascii_dna(0x4401ull, ref_len, 0u, ref);
        // Copy a 64-bp motif 5 times to create multi-hit repeats
        for (uint32_t k = 1u; k < 5u; k++) {
            memcpy(ref + k * 700u, ref + 100u, 64u);
        }
        size_t ibytes = bm_bio_fm_index_bytes(ref_len);
        void *idx = malloc(ibytes);
        CHECK(bm_cpu_bio_fm_build(ref, ref_len, idx, ibytes) == BM_OK,
              "fm build 4k");

        uint8_t *reads = (uint8_t *)malloc((size_t)n_reads * read_len);
        uint64_t rng = 0x4402ull;
        for (uint32_t r = 0u; r < n_reads; r++) {
            uint8_t *dst = reads + (size_t)r * read_len;
            uint64_t rv = sm64(&rng);
            if ((rv % 10u) < 7u) {
                uint32_t off = (uint32_t)(rv % (ref_len - read_len));
                memcpy(dst, ref + off, read_len);
            } else {
                fill_ascii_dna(rv, read_len, (r % 20u == 0u) ? 10u : 0u, dst);
            }
        }
        bm_bio_fm_count_desc fd = {n_reads, read_len, 0u, ref_len};
        bm_bio_fm_interval *out =
            (bm_bio_fm_interval *)calloc(n_reads, sizeof *out);
        CHECK(bm_cpu_bio_fm_count(&fd, idx, ibytes, reads, NULL, out, 0u) ==
                  BM_OK,
              "fm count 4k");
        for (uint32_t r = 0u; r < 128u; r++) {
            uint32_t exp = ref_substring_count(ref, ref_len,
                                               reads + (size_t)r * read_len,
                                               read_len);
            CHECK(out[r].ep - out[r].sp == exp, "fm 4k r=%u got=%u exp=%u", r,
                  out[r].ep - out[r].sp, exp);
        }
        // Reject non-ACGT in ref
        const uint8_t bad_ref[] = "ACGTNCGT";
        CHECK(bm_cpu_bio_fm_build(bad_ref, 8u, idx, ibytes) == BM_ERR_ARG,
              "fm bad ref N");
        // Reject corrupt header
        ((bm_bio_fm_header *)idx)->ref_len = ref_len + 1u;
        CHECK(bm_cpu_bio_fm_count(&fd, idx, ibytes, reads, NULL, out, 1u) ==
                  BM_ERR_FORMAT,
              "fm corrupt hdr");
        free(ref); free(idx); free(reads); free(out);
    }
}

typedef struct cpu_tsan_ctx {
    uint32_t tid;
    _Atomic int fails;
} cpu_tsan_ctx;

static void *cpu_tsan_thread(void *arg)
{
    cpu_tsan_ctx *c = (cpu_tsan_ctx *)arg;
    int32_t dna[16];
    bm_bio_dna_score_matrix(2, -4, dna);
    uint8_t Q[32 * 64], R[32 * 64];
    fill_sym_pairs(0x5500ull + c->tid * 13u, 32u, 64u, 64u, 64u, 64u, 4u, Q, R);
    bm_bio_align_result aout[32];
    bm_bio_myers_result mout[32];
    bm_bio_align_desc ad = {32u, 64u, 64u, 0u, 0u, 4u, 6, 1};
    bm_bio_myers_desc md = {32u, 64u, 64u, 0u, 0u, 4u, BM_BIO_MYERS_SEMIGLOBAL};

    uint8_t seq[4096];
    fill_ascii_dna(0x5510ull + c->tid, 4096u, 2u, seq);
    bm_bio_minimizer min_out[4096];
    uint64_t kk[4096];
    uint32_t kc[4096], cnt = 0u;
    bm_bio_minimizer_desc mind = {4096u, 11u, 15u, 4096u};
    bm_bio_kmer_desc kd = {4096u, 13u, 4096u};

    uint8_t fmref[512];
    fill_ascii_dna(0x5520ull + c->tid, 512u, 0u, fmref);
    size_t ib = bm_bio_fm_index_bytes(512u);
    void *idx = malloc(ib);
    if (bm_cpu_bio_fm_build(fmref, 512u, idx, ib) != BM_OK) {
        atomic_fetch_add(&c->fails, 1);
    }
    bm_bio_fm_interval fmout[64];
    bm_bio_fm_count_desc fd = {32u, 16u, 0u, 512u};
    for (int it = 0; it < 4; it++) {
        if (bm_cpu_bio_sw_score(&ad, Q, NULL, R, NULL, dna, aout, 2u) != BM_OK)
            atomic_fetch_add(&c->fails, 1);
        if (bm_cpu_bio_nw_score(&ad, Q, NULL, R, NULL, dna, aout, 2u) != BM_OK)
            atomic_fetch_add(&c->fails, 1);
        if (bm_cpu_bio_myers_ed(&md, Q, NULL, R, NULL, mout, 2u) != BM_OK)
            atomic_fetch_add(&c->fails, 1);
        if (bm_cpu_bio_minimizers(&mind, seq, min_out, &cnt, 2u) != BM_OK)
            atomic_fetch_add(&c->fails, 1);
        if (bm_cpu_bio_kmer_count(&kd, seq, kk, kc, &cnt, 2u) != BM_OK)
            atomic_fetch_add(&c->fails, 1);
        if (bm_cpu_bio_fm_count(&fd, idx, ib, fmref, NULL, fmout, 2u) != BM_OK)
            atomic_fetch_add(&c->fails, 1);
    }
    free(idx);
    return NULL;
}

static void test_cpu_tsan_4thread(void)
{
    pthread_t th[4];
    cpu_tsan_ctx ctx[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        ctx[i].tid = i;
        atomic_init(&ctx[i].fails, 0);
        pthread_create(&th[i], NULL, cpu_tsan_thread, &ctx[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(atomic_load(&ctx[i].fails) == 0, "cpu tsan thread %u", i);
    }
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU, HETERO, Canary, Private-Buffer, & TSan Suite (bio_hw)
// ---------------------------------------------------------------------------

static id<MTLBuffer> new_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0u ? bytes : 16u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> new_private_from(id<MTLDevice> dev,
                                      id<MTLCommandQueue> q, const void *src,
                                      size_t bytes)
{
    id<MTLBuffer> priv = [dev newBufferWithLength:bytes > 0u ? bytes : 16u
                                          options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> st = [dev newBufferWithBytes:src
                                            length:bytes
                                           options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:st sourceOffset:0u toBuffer:priv destinationOffset:0u size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return priv;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> priv, void *dst, size_t bytes)
{
    id<MTLBuffer> st = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:0u toBuffer:st destinationOffset:0u size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, st.contents, bytes);
}

static int check_canary(const uint8_t *buf, size_t off, size_t len)
{
    for (size_t i = 0u; i < off; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    for (size_t i = off + len; i < off + len + 64u; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_parity_and_hetero(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_bio *e_gpu = NULL, *e_cpu = NULL, *e_het = NULL, *e_auto = NULL;
    CHECK(bm_gpu_bio_create((__bridge void *)dev, (__bridge void *)q,
                            BM_BIO_GPU, &e_gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    CHECK(bm_gpu_bio_create((__bridge void *)dev, (__bridge void *)q,
                            BM_BIO_CPU, &e_cpu, msg, sizeof msg) == BM_OK,
          "create cpu: %s", msg);
    CHECK(bm_gpu_bio_create((__bridge void *)dev, (__bridge void *)q,
                            BM_BIO_HETERO, &e_het, msg, sizeof msg) == BM_OK,
          "create het: %s", msg);
    CHECK(bm_gpu_bio_create((__bridge void *)dev, (__bridge void *)q,
                            BM_BIO_AUTO, &e_auto, msg, sizeof msg) == BM_OK,
          "create auto: %s", msg);

    CHECK(bm_gpu_bio_set_split(e_het, -0.1f) == BM_ERR_ARG, "split <0");
    CHECK(bm_gpu_bio_set_split(e_het, 1.0f) == BM_ERR_ARG, "split ==1");
    CHECK(bm_gpu_bio_set_split(e_het, NAN) == BM_ERR_ARG, "split nan");

    int32_t dna[16], blosum[24 * 24], huge_mat[16];
    bm_bio_dna_score_matrix(2, -4, dna);
    bm_bio_blosum62_matrix(blosum);
    bm_bio_dna_score_matrix(2000, -1000, huge_mat);

    // 1. SW & NW parity across K=5 (150), K=8 (256), K=16 (512), multi-strip (300),
    // BLOSUM62, int16-overflow, and extreme 0.01/0.99 splits on odd B=137!
    const uint32_t sw_lqs[] = {150u, 256u, 512u, 300u};
    for (size_t si = 0u; si < 4u; si++) {
        uint32_t B = (si == 3u) ? 45u : 137u;
        uint32_t lq = sw_lqs[si];
        uint32_t lr = lq + 7u;
        uint32_t alpha = (si == 3u) ? 24u : 4u;
        const int32_t *mat = (si == 3u) ? blosum : dna;
        id<MTLBuffer> qb = new_shared(dev, (size_t)B * lq);
        id<MTLBuffer> rb = new_shared(dev, (size_t)B * lr);
        id<MTLBuffer> mb = new_shared(dev, (size_t)alpha * alpha * sizeof(int32_t));
        id<MTLBuffer> ob_c = new_shared(dev, (size_t)B * sizeof(bm_bio_align_result));
        id<MTLBuffer> ob_g = new_shared(dev, (size_t)B * sizeof(bm_bio_align_result));
        id<MTLBuffer> ob_h = new_shared(dev, (size_t)B * sizeof(bm_bio_align_result));
        fill_sym_pairs(0x6000ull + si * 71u, B, lq, lr, lq, lr, alpha,
                       (uint8_t *)qb.contents, (uint8_t *)rb.contents);
        memcpy(mb.contents, mat, (size_t)alpha * alpha * sizeof(int32_t));
        bm_bio_align_desc d = {B, lq, lr, 0u, 0u, alpha, 6, 1};

        CHECK(bm_gpu_bio_sw_score(e_cpu, &d, (__bridge void *)qb, NULL,
                                  (__bridge void *)rb, NULL,
                                  (__bridge void *)mb, (__bridge void *)ob_c,
                                  NULL) == BM_OK,
              "hw sw cpu si=%zu", si);
        double gns = 0.0;
        CHECK(bm_gpu_bio_sw_score(e_gpu, &d, (__bridge void *)qb, NULL,
                                  (__bridge void *)rb, NULL,
                                  (__bridge void *)mb, (__bridge void *)ob_g,
                                  &gns) == BM_OK &&
                  gns > 0.0,
              "hw sw gpu si=%zu", si);
        CHECK(memcmp(ob_c.contents, ob_g.contents,
                     (size_t)B * sizeof(bm_bio_align_result)) == 0,
              "hw sw cpu==gpu si=%zu", si);

        const float splits[] = {0.01f, 0.99f, 0.0f};
        for (size_t sp = 0u; sp < 3u; sp++) {
            CHECK(bm_gpu_bio_set_split(e_het, splits[sp]) == BM_OK, "set split");
            int reps = (sp == 2u) ? 6 : 1; // 6 calls tests cal_wait + steady spin
            for (int r = 0; r < reps; r++) {
                memset(ob_h.contents, 0xCC,
                       (size_t)B * sizeof(bm_bio_align_result));
                CHECK(bm_gpu_bio_sw_score(e_het, &d, (__bridge void *)qb, NULL,
                                          (__bridge void *)rb, NULL,
                                          (__bridge void *)mb,
                                          (__bridge void *)ob_h, NULL) == BM_OK,
                      "hw sw het si=%zu sp=%zu", si, sp);
                CHECK(memcmp(ob_c.contents, ob_h.contents,
                             (size_t)B * sizeof(bm_bio_align_result)) == 0,
                      "hw sw het==cpu si=%zu sp=%zu r=%d", si, sp, r);
            }
        }

        // NW parity on same buffers (including multi-strip Lq=300 and BLOSUM62)
        if (si == 0u || si == 3u) {
            CHECK(bm_gpu_bio_nw_score(e_cpu, &d, (__bridge void *)qb, NULL,
                                      (__bridge void *)rb, NULL,
                                      (__bridge void *)mb,
                                      (__bridge void *)ob_c, NULL) == BM_OK,
                  "hw nw cpu si=%zu", si);
            CHECK(bm_gpu_bio_nw_score(e_gpu, &d, (__bridge void *)qb, NULL,
                                      (__bridge void *)rb, NULL,
                                      (__bridge void *)mb,
                                      (__bridge void *)ob_g, NULL) == BM_OK,
                  "hw nw gpu si=%zu", si);
            CHECK(bm_gpu_bio_set_split(e_het, 0.01f) == BM_OK, "nw split 0.01");
            CHECK(bm_gpu_bio_nw_score(e_het, &d, (__bridge void *)qb, NULL,
                                      (__bridge void *)rb, NULL,
                                      (__bridge void *)mb,
                                      (__bridge void *)ob_h, NULL) == BM_OK,
                  "hw nw het si=%zu", si);
            CHECK(memcmp(ob_c.contents, ob_g.contents,
                         (size_t)B * sizeof(bm_bio_align_result)) == 0 &&
                      memcmp(ob_c.contents, ob_h.contents,
                             (size_t)B * sizeof(bm_bio_align_result)) == 0,
                  "hw nw exact si=%zu", si);
            CHECK(bm_gpu_bio_set_split(e_het, 0.0f) == BM_OK, "reset split");
        }
    }

    // int16-overflow GPU SW parity (+2000/-1000 -> 128,000)
    {
        uint32_t B = 33u, L = 64u;
        id<MTLBuffer> qb = new_shared(dev, B * L), rb = new_shared(dev, B * L);
        id<MTLBuffer> mb = new_shared(dev, 16 * sizeof(int32_t));
        id<MTLBuffer> oc = new_shared(dev, B * sizeof(bm_bio_align_result));
        id<MTLBuffer> og = new_shared(dev, B * sizeof(bm_bio_align_result));
        fill_sym_pairs(0x60FFull, B, L, L, L, L, 4u, (uint8_t *)qb.contents,
                       (uint8_t *)rb.contents);
        memcpy(qb.contents, rb.contents, L);
        memcpy(mb.contents, huge_mat, sizeof huge_mat);
        bm_bio_align_desc d = {B, L, L, 0u, 0u, 4u, 1500, 300};
        CHECK(bm_gpu_bio_sw_score(e_cpu, &d, (__bridge void *)qb, NULL,
                                  (__bridge void *)rb, NULL,
                                  (__bridge void *)mb, (__bridge void *)oc,
                                  NULL) == BM_OK,
              "hw sw ovf cpu");
        CHECK(bm_gpu_bio_sw_score(e_gpu, &d, (__bridge void *)qb, NULL,
                                  (__bridge void *)rb, NULL,
                                  (__bridge void *)mb, (__bridge void *)og,
                                  NULL) == BM_OK,
              "hw sw ovf gpu");
        CHECK(memcmp(oc.contents, og.contents,
                     B * sizeof(bm_bio_align_result)) == 0,
              "hw sw ovf exact");
    }

    // 2. Multi-word Myers GPU & HETERO parity (w4, w8, w16, gen >512, ASCII)
    const uint32_t my_lqs[] = {65u, 128u, 256u, 512u, 577u};
    for (size_t mi = 0u; mi < 5u; mi++) {
        uint32_t B = 139u; // odd batch
        uint32_t lq = my_lqs[mi], lr = lq + 19u;
        uint32_t alpha = (mi == 4u) ? 0u : 4u;
        id<MTLBuffer> qb = new_shared(dev, (size_t)B * lq);
        id<MTLBuffer> rb = new_shared(dev, (size_t)B * lr);
        id<MTLBuffer> oc = new_shared(dev, (size_t)B * sizeof(bm_bio_myers_result));
        id<MTLBuffer> og = new_shared(dev, (size_t)B * sizeof(bm_bio_myers_result));
        id<MTLBuffer> oh = new_shared(dev, (size_t)B * sizeof(bm_bio_myers_result));
        if (alpha == 4u) {
            fill_sym_pairs(0x6100ull + mi * 37u, B, lq, lr, lq, lr, 4u,
                           (uint8_t *)qb.contents, (uint8_t *)rb.contents);
        } else {
            fill_ascii_dna(0x6110ull + mi, B * lq, 5u, (uint8_t *)qb.contents);
            fill_ascii_dna(0x6120ull + mi, B * lr, 5u, (uint8_t *)rb.contents);
        }
        for (int mode = 0; mode <= 1; mode++) {
            bm_bio_myers_desc d = {B, lq, lr, 0u, 0u, alpha,
                                   (bm_bio_myers_mode)mode};
            CHECK(bm_gpu_bio_myers_ed(e_cpu, &d, (__bridge void *)qb, NULL,
                                      (__bridge void *)rb, NULL,
                                      (__bridge void *)oc, NULL) == BM_OK,
                  "hw myers cpu");
            CHECK(bm_gpu_bio_myers_ed(e_gpu, &d, (__bridge void *)qb, NULL,
                                      (__bridge void *)rb, NULL,
                                      (__bridge void *)og, NULL) == BM_OK,
                  "hw myers gpu");
            CHECK(memcmp(oc.contents, og.contents,
                         (size_t)B * sizeof(bm_bio_myers_result)) == 0,
                  "hw myers cpu==gpu lq=%u mode=%d", lq, mode);
            CHECK(bm_gpu_bio_set_split(e_het, mode == 0 ? 0.01f : 0.99f) ==
                      BM_OK,
                  "myers split");
            CHECK(bm_gpu_bio_myers_ed(e_het, &d, (__bridge void *)qb, NULL,
                                      (__bridge void *)rb, NULL,
                                      (__bridge void *)oh, NULL) == BM_OK,
                  "hw myers het");
            CHECK(memcmp(oc.contents, oh.contents,
                         (size_t)B * sizeof(bm_bio_myers_result)) == 0,
                  "hw myers het==cpu lq=%u mode=%d", lq, mode);
            CHECK(bm_gpu_bio_set_split(e_het, 0.0f) == BM_OK, "reset");
        }
    }

    // 3. Minimizers & K-mer counting GPU & HETERO parity (including w=80 gen,
    // k<=15 open-addressing HT, k>15 64-bit radix-RLE, odd counts, extreme splits)
    {
        uint32_t N = 50007u;
        id<MTLBuffer> sb = new_shared(dev, N);
        fill_ascii_dna(0x6201ull, N, 2u, (uint8_t *)sb.contents);
        memset((uint8_t *)sb.contents + 12345u, 'N', 120u);

        id<MTLBuffer> mc = new_shared(dev, (size_t)N * sizeof(bm_bio_minimizer));
        id<MTLBuffer> mg = new_shared(dev, (size_t)N * sizeof(bm_bio_minimizer));
        id<MTLBuffer> mh = new_shared(dev, (size_t)N * sizeof(bm_bio_minimizer));
        const uint32_t min_cfg[4][2] = {{15u, 21u}, {11u, 31u}, {4u, 7u}, {80u, 15u}};
        for (int ci = 0; ci < 4; ci++) {
            bm_bio_minimizer_desc d = {N, min_cfg[ci][0], min_cfg[ci][1], N};
            uint32_t cc = 0u, cg = 0u, ch = 0u;
            CHECK(bm_gpu_bio_minimizers(e_cpu, &d, (__bridge void *)sb,
                                        (__bridge void *)mc, &cc, NULL) ==
                      BM_OK,
                  "hw min cpu %d", ci);
            CHECK(bm_gpu_bio_minimizers(e_gpu, &d, (__bridge void *)sb,
                                        (__bridge void *)mg, &cg, NULL) ==
                      BM_OK,
                  "hw min gpu %d", ci);
            CHECK(cc == cg && memcmp(mc.contents, mg.contents,
                                     (size_t)cc * sizeof(bm_bio_minimizer)) ==
                                  0,
                  "hw min gpu==cpu %d (%u vs %u)", ci, cg, cc);
            const float sp[3] = {0.01f, 0.99f, 0.0f};
            for (int s = 0; s < 3; s++) {
                CHECK(bm_gpu_bio_set_split(e_het, sp[s]) == BM_OK, "min sp");
                CHECK(bm_gpu_bio_minimizers(e_het, &d, (__bridge void *)sb,
                                            (__bridge void *)mh, &ch, NULL) ==
                          BM_OK,
                      "hw min het %d", ci);
                CHECK(cc == ch &&
                          memcmp(mc.contents, mh.contents,
                                 (size_t)cc * sizeof(bm_bio_minimizer)) == 0,
                      "hw min het==cpu %d s=%d (%u vs %u)", ci, s, ch, cc);
            }
        }

        // K-mer count: k=7, k=15 (GPU open-addressing HT) & k=21, k=31 (64-bit sort+RLE)
        const uint32_t klist[] = {1u, 7u, 15u, 21u, 31u};
        id<MTLBuffer> kc_k = new_shared(dev, (size_t)N * sizeof(uint64_t));
        id<MTLBuffer> kc_c = new_shared(dev, (size_t)N * sizeof(uint32_t));
        id<MTLBuffer> kg_k = new_shared(dev, (size_t)N * sizeof(uint64_t));
        id<MTLBuffer> kg_c = new_shared(dev, (size_t)N * sizeof(uint32_t));
        id<MTLBuffer> kh_k = new_shared(dev, (size_t)N * sizeof(uint64_t));
        id<MTLBuffer> kh_c = new_shared(dev, (size_t)N * sizeof(uint32_t));
        for (size_t ki = 0u; ki < sizeof(klist) / sizeof(klist[0]); ki++) {
            bm_bio_kmer_desc d = {N, klist[ki], N};
            uint32_t dc = 0u, dg = 0u, dh = 0u;
            CHECK(bm_gpu_bio_kmer_count(e_cpu, &d, (__bridge void *)sb,
                                        (__bridge void *)kc_k,
                                        (__bridge void *)kc_c, &dc, NULL) ==
                      BM_OK,
                  "hw kmer cpu k=%u", klist[ki]);
            CHECK(bm_gpu_bio_kmer_count(e_gpu, &d, (__bridge void *)sb,
                                        (__bridge void *)kg_k,
                                        (__bridge void *)kg_c, &dg, NULL) ==
                      BM_OK,
                  "hw kmer gpu k=%u", klist[ki]);
            CHECK(dc == dg &&
                      memcmp(kc_k.contents, kg_k.contents,
                             (size_t)dc * sizeof(uint64_t)) == 0 &&
                      memcmp(kc_c.contents, kg_c.contents,
                             (size_t)dc * sizeof(uint32_t)) == 0,
                  "hw kmer gpu==cpu k=%u (%u vs %u)", klist[ki], dg, dc);
            CHECK(bm_gpu_bio_set_split(e_het, ki & 1 ? 0.99f : 0.01f) == BM_OK,
                  "kmer split");
            CHECK(bm_gpu_bio_kmer_count(e_het, &d, (__bridge void *)sb,
                                        (__bridge void *)kh_k,
                                        (__bridge void *)kh_c, &dh, NULL) ==
                      BM_OK,
                  "hw kmer het k=%u", klist[ki]);
            CHECK(dc == dh &&
                      memcmp(kc_k.contents, kh_k.contents,
                             (size_t)dc * sizeof(uint64_t)) == 0 &&
                      memcmp(kc_c.contents, kh_c.contents,
                             (size_t)dc * sizeof(uint32_t)) == 0,
                  "hw kmer het==cpu k=%u (%u vs %u)", klist[ki], dh, dc);
            CHECK(bm_gpu_bio_set_split(e_het, 0.0f) == BM_OK, "reset");
        }
    }

    // 4. FM-Index GPU & HETERO parity (odd n_reads=1009, extreme 0.01/0.99 splits)
    {
        uint32_t ref_len = 8192u, n_reads = 1009u, rlen = 24u;
        id<MTLBuffer> refb = new_shared(dev, ref_len);
        fill_ascii_dna(0x6301ull, ref_len, 0u, (uint8_t *)refb.contents);
        size_t ibytes = bm_bio_fm_index_bytes(ref_len);
        id<MTLBuffer> idxb = new_shared(dev, ibytes);
        CHECK(bm_gpu_bio_fm_build(e_gpu, (__bridge void *)refb, ref_len,
                                  (__bridge void *)idxb, NULL) == BM_OK,
              "hw fm build");
        id<MTLBuffer> rds = new_shared(dev, (size_t)n_reads * rlen);
        uint64_t rng = 0x6302ull;
        for (uint32_t r = 0u; r < n_reads; r++) {
            uint8_t *dst = (uint8_t *)rds.contents + (size_t)r * rlen;
            uint64_t rv = sm64(&rng);
            if ((rv % 10u) < 7u) {
                memcpy(dst,
                       (const uint8_t *)refb.contents + (rv % (ref_len - rlen)),
                       rlen);
            } else {
                fill_ascii_dna(rv, rlen, 5u, dst);
            }
        }
        id<MTLBuffer> oc = new_shared(dev, (size_t)n_reads * sizeof(bm_bio_fm_interval));
        id<MTLBuffer> og = new_shared(dev, (size_t)n_reads * sizeof(bm_bio_fm_interval));
        id<MTLBuffer> oh = new_shared(dev, (size_t)n_reads * sizeof(bm_bio_fm_interval));
        bm_bio_fm_count_desc fd = {n_reads, rlen, 0u, ref_len};
        CHECK(bm_gpu_bio_fm_count(e_cpu, &fd, (__bridge void *)idxb,
                                  (__bridge void *)rds, NULL,
                                  (__bridge void *)oc, NULL) == BM_OK,
              "hw fm cpu");
        CHECK(bm_gpu_bio_fm_count(e_gpu, &fd, (__bridge void *)idxb,
                                  (__bridge void *)rds, NULL,
                                  (__bridge void *)og, NULL) == BM_OK,
              "hw fm gpu");
        CHECK(memcmp(oc.contents, og.contents,
                     (size_t)n_reads * sizeof(bm_bio_fm_interval)) == 0,
              "hw fm gpu==cpu");
        const float sp[3] = {0.01f, 0.99f, 0.0f};
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_bio_set_split(e_het, sp[s]) == BM_OK, "fm split");
            for (int r = 0; r < (s == 2 ? 6 : 1); r++) {
                CHECK(bm_gpu_bio_fm_count(e_het, &fd, (__bridge void *)idxb,
                                          (__bridge void *)rds, NULL,
                                          (__bridge void *)oh, NULL) == BM_OK,
                      "hw fm het");
                CHECK(memcmp(oc.contents, oh.contents,
                             (size_t)n_reads * sizeof(bm_bio_fm_interval)) == 0,
                      "hw fm het==cpu s=%d r=%d", s, r);
            }
        }
        // AUTO mode sanity
        CHECK(bm_gpu_bio_fm_count(e_auto, &fd, (__bridge void *)idxb,
                                  (__bridge void *)rds, NULL,
                                  (__bridge void *)oh, NULL) == BM_OK,
              "hw fm auto");
        CHECK(memcmp(oc.contents, oh.contents,
                     (size_t)n_reads * sizeof(bm_bio_fm_interval)) == 0,
              "hw fm auto==cpu");
    }

    bm_gpu_bio_free(e_gpu);
    bm_gpu_bio_free(e_cpu);
    bm_gpu_bio_free(e_het);
    bm_gpu_bio_free(e_auto);
}

// Single-CB composable chaining + 0xA5 guard canaries at off + documented_bytes
// for EVERY public _encode API!
static void test_hw_encode_chain_and_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_bio *eng = NULL;
    CHECK(bm_gpu_bio_create((__bridge void *)dev, (__bridge void *)q,
                            BM_BIO_GPU, &eng, msg, sizeof msg) == BM_OK,
          "canary create");

    const size_t off_a = 64u, off_c = 64u;
    int32_t dna[16];
    bm_bio_dna_score_matrix(2, -4, dna);

    uint32_t B = 24u, L = 64u;
    id<MTLBuffer> qb = new_shared(dev, off_a + B * L + 64u);
    id<MTLBuffer> rb = new_shared(dev, off_a + B * L + 64u);
    id<MTLBuffer> mb = new_shared(dev, off_a + sizeof dna + 64u);
    fill_sym_pairs(0x7001ull, B, L, L, L, L, 4u,
                   (uint8_t *)qb.contents + off_a,
                   (uint8_t *)rb.contents + off_a);
    memcpy((uint8_t *)mb.contents + off_a, dna, sizeof dna);

    id<MTLBuffer> o_sw =
        new_shared(dev, off_a + B * BM_BIO_ALIGN_RESULT_BYTES + 64u);
    id<MTLBuffer> o_nw =
        new_shared(dev, off_a + B * BM_BIO_ALIGN_RESULT_BYTES + 64u);
    id<MTLBuffer> o_my =
        new_shared(dev, off_a + B * BM_BIO_MYERS_RESULT_BYTES + 64u);
    memset(o_sw.contents, 0xA5, o_sw.length);
    memset(o_nw.contents, 0xA5, o_nw.length);
    memset(o_my.contents, 0xA5, o_my.length);

    uint32_t Nseq = 2048u;
    id<MTLBuffer> seqb = new_shared(dev, off_a + Nseq + 64u);
    fill_ascii_dna(0x7002ull, Nseq, 2u, (uint8_t *)seqb.contents + off_a);
    id<MTLBuffer> o_min =
        new_shared(dev, off_a + Nseq * BM_BIO_MINIMIZER_BYTES + 64u);
    id<MTLBuffer> c_min = new_shared(dev, off_c + BM_BIO_COUNT_U32_BYTES + 64u);
    id<MTLBuffer> o_kk = new_shared(dev, off_a + Nseq * sizeof(uint64_t) + 64u);
    id<MTLBuffer> o_kc = new_shared(dev, off_a + Nseq * sizeof(uint32_t) + 64u);
    id<MTLBuffer> c_km = new_shared(dev, off_c + BM_BIO_COUNT_U32_BYTES + 64u);
    memset(o_min.contents, 0xA5, o_min.length);
    memset(c_min.contents, 0xA5, c_min.length);
    memset(o_kk.contents, 0xA5, o_kk.length);
    memset(o_kc.contents, 0xA5, o_kc.length);
    memset(c_km.contents, 0xA5, c_km.length);

    uint32_t fref_len = 1024u, fn_reads = 64u, frlen = 16u;
    uint8_t fref[1024];
    fill_ascii_dna(0x7003ull, fref_len, 0u, fref);
    size_t ibytes = bm_bio_fm_index_bytes(fref_len);
    id<MTLBuffer> fidx = new_shared(dev, off_a + ibytes + 64u);
    CHECK(bm_cpu_bio_fm_build(fref, fref_len, (uint8_t *)fidx.contents + off_a,
                              ibytes) == BM_OK,
          "canary fm build");
    id<MTLBuffer> frds = new_shared(dev, off_a + fn_reads * frlen + 64u);
    for (uint32_t r = 0u; r < fn_reads; r++) {
        memcpy((uint8_t *)frds.contents + off_a + r * frlen, fref + r * 10u,
               frlen);
    }
    id<MTLBuffer> o_fm =
        new_shared(dev, off_a + fn_reads * BM_BIO_FM_INTERVAL_BYTES + 64u);
    memset(o_fm.contents, 0xA5, o_fm.length);

    bm_bio_align_desc ad = {B, L, L, 0u, 0u, 4u, 6, 1};
    bm_bio_myers_desc md = {B, L, L, 0u, 0u, 4u, BM_BIO_MYERS_SEMIGLOBAL};
    bm_bio_minimizer_desc mind = {Nseq, 11u, 17u, Nseq};
    bm_bio_kmer_desc kd = {Nseq, 13u, Nseq};
    bm_bio_fm_count_desc fd = {fn_reads, frlen, 0u, fref_len};

    // Chain ALL 6 public _encode APIs into ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_bio_sw_score_encode(eng, (__bridge void *)cb, &ad,
                                     (__bridge void *)qb, off_a, NULL, 0u,
                                     (__bridge void *)rb, off_a, NULL, 0u,
                                     (__bridge void *)mb, off_a,
                                     (__bridge void *)o_sw, off_a) == BM_OK,
          "encode sw");
    CHECK(bm_gpu_bio_nw_score_encode(eng, (__bridge void *)cb, &ad,
                                     (__bridge void *)qb, off_a, NULL, 0u,
                                     (__bridge void *)rb, off_a, NULL, 0u,
                                     (__bridge void *)mb, off_a,
                                     (__bridge void *)o_nw, off_a) == BM_OK,
          "encode nw");
    CHECK(bm_gpu_bio_myers_ed_encode(eng, (__bridge void *)cb, &md,
                                     (__bridge void *)qb, off_a, NULL, 0u,
                                     (__bridge void *)rb, off_a, NULL, 0u,
                                     (__bridge void *)o_my, off_a) == BM_OK,
          "encode myers");
    CHECK(bm_gpu_bio_minimizers_encode(eng, (__bridge void *)cb, &mind,
                                       (__bridge void *)seqb, off_a,
                                       (__bridge void *)o_min, off_a,
                                       (__bridge void *)c_min, off_c) == BM_OK,
          "encode min");
    CHECK(bm_gpu_bio_kmer_count_encode(eng, (__bridge void *)cb, &kd,
                                       (__bridge void *)seqb, off_a,
                                       (__bridge void *)o_kk, off_a,
                                       (__bridge void *)o_kc, off_a,
                                       (__bridge void *)c_km, off_c) == BM_OK,
          "encode kmer");
    CHECK(bm_gpu_bio_fm_count_encode(eng, (__bridge void *)cb, &fd,
                                     (__bridge void *)fidx, off_a,
                                     (__bridge void *)frds, off_a, NULL, 0u,
                                     (__bridge void *)o_fm, off_a) == BM_OK,
          "encode fm");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chained cb completed");

    // Verify 0xA5 canaries immediately at off + documented_bytes!
    CHECK(check_canary((const uint8_t *)o_sw.contents, off_a,
                       B * BM_BIO_ALIGN_RESULT_BYTES),
          "canary sw");
    CHECK(check_canary((const uint8_t *)o_nw.contents, off_a,
                       B * BM_BIO_ALIGN_RESULT_BYTES),
          "canary nw");
    CHECK(check_canary((const uint8_t *)o_my.contents, off_a,
                       B * BM_BIO_MYERS_RESULT_BYTES),
          "canary myers");
    CHECK(check_canary((const uint8_t *)c_min.contents, off_c,
                       BM_BIO_COUNT_U32_BYTES),
          "canary min count_buf +4");
    uint32_t mcnt = *(const uint32_t *)((const uint8_t *)c_min.contents + off_c);
    CHECK(check_canary((const uint8_t *)o_min.contents, off_a,
                       (size_t)mcnt * BM_BIO_MINIMIZER_BYTES),
          "canary min out_buf");
    CHECK(check_canary((const uint8_t *)c_km.contents, off_c,
                       BM_BIO_COUNT_U32_BYTES),
          "canary kmer count_buf +4");
    uint32_t kcnt = *(const uint32_t *)((const uint8_t *)c_km.contents + off_c);
    CHECK(check_canary((const uint8_t *)o_kk.contents, off_a,
                       (size_t)kcnt * sizeof(uint64_t)),
          "canary kmer out_kmers");
    CHECK(check_canary((const uint8_t *)o_kc.contents, off_a,
                       (size_t)kcnt * sizeof(uint32_t)),
          "canary kmer out_counts");
    CHECK(check_canary((const uint8_t *)o_fm.contents, off_a,
                       fn_reads * BM_BIO_FM_INTERVAL_BYTES),
          "canary fm out_buf");

    // Verify exact values against CPU!
    bm_bio_align_result ref_sw[24], ref_nw[24];
    bm_bio_myers_result ref_my[24];
    bm_bio_minimizer *ref_min =
        (bm_bio_minimizer *)malloc((size_t)Nseq * sizeof *ref_min);
    uint64_t *ref_kk = (uint64_t *)malloc((size_t)Nseq * sizeof(uint64_t));
    uint32_t *ref_kc = (uint32_t *)malloc((size_t)Nseq * sizeof(uint32_t));
    bm_bio_fm_interval ref_fm[64];
    uint32_t rmc = 0u, rkc = 0u;
    bm_cpu_bio_sw_score(&ad, (const uint8_t *)qb.contents + off_a, NULL,
                        (const uint8_t *)rb.contents + off_a, NULL, dna, ref_sw,
                        0u);
    bm_cpu_bio_nw_score(&ad, (const uint8_t *)qb.contents + off_a, NULL,
                        (const uint8_t *)rb.contents + off_a, NULL, dna, ref_nw,
                        0u);
    bm_cpu_bio_myers_ed(&md, (const uint8_t *)qb.contents + off_a, NULL,
                        (const uint8_t *)rb.contents + off_a, NULL, ref_my, 0u);
    bm_cpu_bio_minimizers(&mind, (const uint8_t *)seqb.contents + off_a,
                          ref_min, &rmc, 0u);
    bm_cpu_bio_kmer_count(&kd, (const uint8_t *)seqb.contents + off_a, ref_kk,
                          ref_kc, &rkc, 0u);
    bm_cpu_bio_fm_count(&fd, (const uint8_t *)fidx.contents + off_a, ibytes,
                        (const uint8_t *)frds.contents + off_a, NULL, ref_fm,
                        0u);
    CHECK(memcmp((const uint8_t *)o_sw.contents + off_a, ref_sw, sizeof ref_sw) ==
              0,
          "chain sw exact");
    CHECK(memcmp((const uint8_t *)o_nw.contents + off_a, ref_nw, sizeof ref_nw) ==
              0,
          "chain nw exact");
    CHECK(memcmp((const uint8_t *)o_my.contents + off_a, ref_my, sizeof ref_my) ==
              0,
          "chain myers exact");
    CHECK(mcnt == rmc &&
              memcmp((const uint8_t *)o_min.contents + off_a, ref_min,
                     (size_t)rmc * sizeof *ref_min) == 0,
          "chain min exact");
    CHECK(kcnt == rkc &&
              memcmp((const uint8_t *)o_kk.contents + off_a, ref_kk,
                     (size_t)rkc * sizeof(uint64_t)) == 0 &&
              memcmp((const uint8_t *)o_kc.contents + off_a, ref_kc,
                     (size_t)rkc * sizeof(uint32_t)) == 0,
          "chain kmer exact");
    CHECK(memcmp((const uint8_t *)o_fm.contents + off_a, ref_fm, sizeof ref_fm) ==
              0,
          "chain fm exact");

    free(ref_min); free(ref_kk); free(ref_kc);
    bm_gpu_bio_free(eng);
}

// Exhaustive every-slot MTLStorageModePrivate matrix:
// CPU & HETERO -> strictly BM_ERR_ARG on EVERY active slot;
// GPU, AUTO, & _encode -> clean BM_OK + exact parity!
static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_bio *e_cpu = NULL, *e_het = NULL, *e_gpu = NULL, *e_auto = NULL;
    char msg[128];
    bm_gpu_bio_create((__bridge void *)dev, (__bridge void *)q, BM_BIO_CPU,
                      &e_cpu, msg, sizeof msg);
    bm_gpu_bio_create((__bridge void *)dev, (__bridge void *)q, BM_BIO_HETERO,
                      &e_het, msg, sizeof msg);
    bm_gpu_bio_create((__bridge void *)dev, (__bridge void *)q, BM_BIO_GPU,
                      &e_gpu, msg, sizeof msg);
    bm_gpu_bio_create((__bridge void *)dev, (__bridge void *)q, BM_BIO_AUTO,
                      &e_auto, msg, sizeof msg);

    int32_t dna[16];
    bm_bio_dna_score_matrix(2, -4, dna);

    // 1. SW/NW (6 active slots: queries, q_lens, refs, r_lens, score_mat, out)
    {
        uint32_t B = 16u, L = 48u;
        uint8_t Q[16 * 48], R[16 * 48];
        uint32_t ql[16], rl[16];
        fill_sym_pairs(0x8001ull, B, L, L, L, L, 4u, Q, R);
        for (uint32_t i = 0u; i < B; i++) { ql[i] = L - (i & 3u); rl[i] = L; }
        bm_bio_align_desc d = {B, L, L, 0u, 0u, 4u, 6, 1};
        bm_bio_align_result ref_sw[16], got_sw[16];
        bm_cpu_bio_sw_score(&d, Q, ql, R, rl, dna, ref_sw, 0u);

        id<MTLBuffer> sh[6] = {
            new_shared(dev, sizeof Q), new_shared(dev, sizeof ql),
            new_shared(dev, sizeof R), new_shared(dev, sizeof rl),
            new_shared(dev, sizeof dna), new_shared(dev, sizeof ref_sw),
        };
        memcpy(sh[0].contents, Q, sizeof Q);
        memcpy(sh[1].contents, ql, sizeof ql);
        memcpy(sh[2].contents, R, sizeof R);
        memcpy(sh[3].contents, rl, sizeof rl);
        memcpy(sh[4].contents, dna, sizeof dna);
        id<MTLBuffer> pr[6] = {
            new_private_from(dev, q, Q, sizeof Q),
            new_private_from(dev, q, ql, sizeof ql),
            new_private_from(dev, q, R, sizeof R),
            new_private_from(dev, q, rl, sizeof rl),
            new_private_from(dev, q, dna, sizeof dna),
            new_private_from(dev, q, NULL, sizeof ref_sw),
        };
        for (int s = 0; s < 6; s++) {
            id<MTLBuffer> a[6] = {sh[0], sh[1], sh[2], sh[3], sh[4], sh[5]};
            a[s] = pr[s];
            CHECK(bm_gpu_bio_sw_score(e_cpu, &d, (__bridge void *)a[0],
                                      (__bridge void *)a[1], (__bridge void *)a[2],
                                      (__bridge void *)a[3], (__bridge void *)a[4],
                                      (__bridge void *)a[5], NULL) == BM_ERR_ARG,
                  "priv sw cpu slot %d", s);
            CHECK(bm_gpu_bio_sw_score(e_het, &d, (__bridge void *)a[0],
                                      (__bridge void *)a[1], (__bridge void *)a[2],
                                      (__bridge void *)a[3], (__bridge void *)a[4],
                                      (__bridge void *)a[5], NULL) == BM_ERR_ARG,
                  "priv sw het slot %d", s);
            CHECK(bm_gpu_bio_nw_score(e_cpu, &d, (__bridge void *)a[0],
                                      (__bridge void *)a[1], (__bridge void *)a[2],
                                      (__bridge void *)a[3], (__bridge void *)a[4],
                                      (__bridge void *)a[5], NULL) == BM_ERR_ARG,
                  "priv nw cpu slot %d", s);
            CHECK(bm_gpu_bio_nw_score(e_het, &d, (__bridge void *)a[0],
                                      (__bridge void *)a[1], (__bridge void *)a[2],
                                      (__bridge void *)a[3], (__bridge void *)a[4],
                                      (__bridge void *)a[5], NULL) == BM_ERR_ARG,
                  "priv nw het slot %d", s);
        }
        // All-private GPU & AUTO succeed and match ref!
        CHECK(bm_gpu_bio_sw_score(e_gpu, &d, (__bridge void *)pr[0],
                                  (__bridge void *)pr[1], (__bridge void *)pr[2],
                                  (__bridge void *)pr[3], (__bridge void *)pr[4],
                                  (__bridge void *)pr[5], NULL) == BM_OK,
              "priv sw gpu all");
        read_private(dev, q, pr[5], got_sw, sizeof got_sw);
        CHECK(memcmp(got_sw, ref_sw, sizeof ref_sw) == 0, "priv sw gpu exact");
        CHECK(bm_gpu_bio_sw_score(e_auto, &d, (__bridge void *)pr[0],
                                  (__bridge void *)pr[1], (__bridge void *)pr[2],
                                  (__bridge void *)pr[3], (__bridge void *)pr[4],
                                  (__bridge void *)pr[5], NULL) == BM_OK,
              "priv sw auto all");
    }

    // 2. Myers (5 active slots: queries, q_lens, refs, r_lens, out)
    {
        uint32_t B = 16u, L = 80u;
        uint8_t Q[16 * 80], R[16 * 80];
        uint32_t ql[16], rl[16];
        fill_sym_pairs(0x8002ull, B, L, L, L, L, 4u, Q, R);
        for (uint32_t i = 0u; i < B; i++) { ql[i] = L; rl[i] = L; }
        bm_bio_myers_desc d = {B, L, L, 0u, 0u, 4u, BM_BIO_MYERS_GLOBAL};
        bm_bio_myers_result ref[16], got[16];
        bm_cpu_bio_myers_ed(&d, Q, ql, R, rl, ref, 0u);
        id<MTLBuffer> sh[5] = {
            new_shared(dev, sizeof Q), new_shared(dev, sizeof ql),
            new_shared(dev, sizeof R), new_shared(dev, sizeof rl),
            new_shared(dev, sizeof ref),
        };
        memcpy(sh[0].contents, Q, sizeof Q);
        memcpy(sh[1].contents, ql, sizeof ql);
        memcpy(sh[2].contents, R, sizeof R);
        memcpy(sh[3].contents, rl, sizeof rl);
        id<MTLBuffer> pr[5] = {
            new_private_from(dev, q, Q, sizeof Q),
            new_private_from(dev, q, ql, sizeof ql),
            new_private_from(dev, q, R, sizeof R),
            new_private_from(dev, q, rl, sizeof rl),
            new_private_from(dev, q, NULL, sizeof ref),
        };
        for (int s = 0; s < 5; s++) {
            id<MTLBuffer> a[5] = {sh[0], sh[1], sh[2], sh[3], sh[4]};
            a[s] = pr[s];
            CHECK(bm_gpu_bio_myers_ed(e_cpu, &d, (__bridge void *)a[0],
                                      (__bridge void *)a[1], (__bridge void *)a[2],
                                      (__bridge void *)a[3], (__bridge void *)a[4],
                                      NULL) == BM_ERR_ARG,
                  "priv myers cpu %d", s);
            CHECK(bm_gpu_bio_myers_ed(e_het, &d, (__bridge void *)a[0],
                                      (__bridge void *)a[1], (__bridge void *)a[2],
                                      (__bridge void *)a[3], (__bridge void *)a[4],
                                      NULL) == BM_ERR_ARG,
                  "priv myers het %d", s);
        }
        CHECK(bm_gpu_bio_myers_ed(e_auto, &d, (__bridge void *)pr[0],
                                  (__bridge void *)pr[1], (__bridge void *)pr[2],
                                  (__bridge void *)pr[3], (__bridge void *)pr[4],
                                  NULL) == BM_OK,
              "priv myers auto");
        read_private(dev, q, pr[4], got, sizeof got);
        CHECK(memcmp(got, ref, sizeof ref) == 0, "priv myers exact");
    }

    // 3. Minimizers (2 slots) & K-mer count (3 slots) & FM build/count (2 / 4 slots)
    {
        uint32_t N = 1024u;
        uint8_t seq[1024];
        fill_ascii_dna(0x8003ull, N, 0u, seq);
        id<MTLBuffer> s_sh = new_shared(dev, N), s_pr = new_private_from(dev, q, seq, N);
        memcpy(s_sh.contents, seq, N);
        id<MTLBuffer> mo_sh = new_shared(dev, N * sizeof(bm_bio_minimizer));
        id<MTLBuffer> mo_pr = new_private_from(dev, q, NULL, N * sizeof(bm_bio_minimizer));
        bm_bio_minimizer_desc md = {N, 7u, 11u, N};
        uint32_t cnt = 0u;
        CHECK(bm_gpu_bio_minimizers(e_cpu, &md, (__bridge void *)s_pr, (__bridge void *)mo_sh, &cnt, NULL) == BM_ERR_ARG, "priv min cpu 0");
        CHECK(bm_gpu_bio_minimizers(e_cpu, &md, (__bridge void *)s_sh, (__bridge void *)mo_pr, &cnt, NULL) == BM_ERR_ARG, "priv min cpu 1");
        CHECK(bm_gpu_bio_minimizers(e_het, &md, (__bridge void *)s_pr, (__bridge void *)mo_sh, &cnt, NULL) == BM_ERR_ARG, "priv min het 0");
        CHECK(bm_gpu_bio_minimizers(e_het, &md, (__bridge void *)s_sh, (__bridge void *)mo_pr, &cnt, NULL) == BM_ERR_ARG, "priv min het 1");
        CHECK(bm_gpu_bio_minimizers(e_auto, &md, (__bridge void *)s_pr, (__bridge void *)mo_pr, &cnt, NULL) == BM_OK && cnt > 0u, "priv min auto");

        id<MTLBuffer> kk_sh = new_shared(dev, N * 8u), kk_pr = new_private_from(dev, q, NULL, N * 8u);
        id<MTLBuffer> kc_sh = new_shared(dev, N * 4u), kc_pr = new_private_from(dev, q, NULL, N * 4u);
        bm_bio_kmer_desc kd = {N, 11u, N};
        CHECK(bm_gpu_bio_kmer_count(e_cpu, &kd, (__bridge void *)s_pr, (__bridge void *)kk_sh, (__bridge void *)kc_sh, &cnt, NULL) == BM_ERR_ARG, "priv km cpu 0");
        CHECK(bm_gpu_bio_kmer_count(e_cpu, &kd, (__bridge void *)s_sh, (__bridge void *)kk_pr, (__bridge void *)kc_sh, &cnt, NULL) == BM_ERR_ARG, "priv km cpu 1");
        CHECK(bm_gpu_bio_kmer_count(e_cpu, &kd, (__bridge void *)s_sh, (__bridge void *)kk_sh, (__bridge void *)kc_pr, &cnt, NULL) == BM_ERR_ARG, "priv km cpu 2");
        CHECK(bm_gpu_bio_kmer_count(e_het, &kd, (__bridge void *)s_pr, (__bridge void *)kk_sh, (__bridge void *)kc_sh, &cnt, NULL) == BM_ERR_ARG, "priv km het 0");
        CHECK(bm_gpu_bio_kmer_count(e_het, &kd, (__bridge void *)s_sh, (__bridge void *)kk_pr, (__bridge void *)kc_sh, &cnt, NULL) == BM_ERR_ARG, "priv km het 1");
        CHECK(bm_gpu_bio_kmer_count(e_het, &kd, (__bridge void *)s_sh, (__bridge void *)kk_sh, (__bridge void *)kc_pr, &cnt, NULL) == BM_ERR_ARG, "priv km het 2");
        CHECK(bm_gpu_bio_kmer_count(e_auto, &kd, (__bridge void *)s_pr, (__bridge void *)kk_pr, (__bridge void *)kc_pr, &cnt, NULL) == BM_OK && cnt > 0u, "priv km auto");

        // FM build & count
        size_t ib = bm_bio_fm_index_bytes(N);
        id<MTLBuffer> idx_sh = new_shared(dev, ib), idx_pr = new_private_from(dev, q, NULL, ib);
        CHECK(bm_gpu_bio_fm_build(e_cpu, (__bridge void *)s_pr, N, (__bridge void *)idx_sh, NULL) == BM_ERR_ARG, "priv fmb cpu 0");
        CHECK(bm_gpu_bio_fm_build(e_cpu, (__bridge void *)s_sh, N, (__bridge void *)idx_pr, NULL) == BM_ERR_ARG, "priv fmb cpu 1");
        CHECK(bm_gpu_bio_fm_build(e_het, (__bridge void *)s_pr, N, (__bridge void *)idx_sh, NULL) == BM_ERR_ARG, "priv fmb het 0");
        CHECK(bm_gpu_bio_fm_build(e_het, (__bridge void *)s_sh, N, (__bridge void *)idx_pr, NULL) == BM_ERR_ARG, "priv fmb het 1");
        CHECK(bm_gpu_bio_fm_build(e_gpu, (__bridge void *)s_pr, N, (__bridge void *)idx_pr, NULL) == BM_OK, "priv fmb gpu all");
        CHECK(bm_gpu_bio_fm_build(e_gpu, (__bridge void *)s_sh, N, (__bridge void *)idx_sh, NULL) == BM_OK, "sh fmb ok");

        uint32_t nr = 32u, rl = 16u;
        uint32_t rlens[32];
        for (uint32_t i = 0u; i < nr; i++) rlens[i] = rl;
        id<MTLBuffer> rd_sh = new_shared(dev, nr * rl), rd_pr = new_private_from(dev, q, seq, nr * rl);
        memcpy(rd_sh.contents, seq, nr * rl);
        id<MTLBuffer> rl_sh = new_shared(dev, sizeof rlens), rl_pr = new_private_from(dev, q, rlens, sizeof rlens);
        memcpy(rl_sh.contents, rlens, sizeof rlens);
        id<MTLBuffer> fo_sh = new_shared(dev, nr * 8u), fo_pr = new_private_from(dev, q, NULL, nr * 8u);
        bm_bio_fm_count_desc fd = {nr, rl, 0u, N};
        id<MTLBuffer> fsh[4] = {idx_sh, rd_sh, rl_sh, fo_sh};
        id<MTLBuffer> fpr[4] = {idx_pr, rd_pr, rl_pr, fo_pr};
        for (int s = 0; s < 4; s++) {
            id<MTLBuffer> a[4] = {fsh[0], fsh[1], fsh[2], fsh[3]};
            a[s] = fpr[s];
            CHECK(bm_gpu_bio_fm_count(e_cpu, &fd, (__bridge void *)a[0], (__bridge void *)a[1], (__bridge void *)a[2], (__bridge void *)a[3], NULL) == BM_ERR_ARG, "priv fm cpu %d", s);
            CHECK(bm_gpu_bio_fm_count(e_het, &fd, (__bridge void *)a[0], (__bridge void *)a[1], (__bridge void *)a[2], (__bridge void *)a[3], NULL) == BM_ERR_ARG, "priv fm het %d", s);
        }
        CHECK(bm_gpu_bio_fm_count(e_auto, &fd, (__bridge void *)fpr[0], (__bridge void *)fpr[1], (__bridge void *)fpr[2], (__bridge void *)fpr[3], NULL) == BM_OK, "priv fm auto all");
        bm_bio_fm_interval ref_fm[32], got_fm[32];
        bm_cpu_bio_fm_count(&fd, idx_sh.contents, ib, seq, rlens, ref_fm, 0u);
        read_private(dev, q, fo_pr, got_fm, sizeof got_fm);
        CHECK(memcmp(got_fm, ref_fm, sizeof ref_fm) == 0, "priv fm exact");

        // All-private composable _encode single-CB test (minimizers, kmer_count, fm_count)
        id<MTLBuffer> cnt_pr = new_private_from(dev, q, NULL, 16u);
        id<MTLCommandBuffer> pcb = [q commandBuffer];
        CHECK(bm_gpu_bio_minimizers_encode(e_gpu, (__bridge void *)pcb, &md, (__bridge void *)s_pr, 0u, (__bridge void *)mo_pr, 0u, (__bridge void *)cnt_pr, 0u) == BM_OK, "priv encode min");
        CHECK(bm_gpu_bio_kmer_count_encode(e_gpu, (__bridge void *)pcb, &kd, (__bridge void *)s_pr, 0u, (__bridge void *)kk_pr, 0u, (__bridge void *)kc_pr, 0u, (__bridge void *)cnt_pr, 8u) == BM_OK, "priv encode kmer");
        CHECK(bm_gpu_bio_fm_count_encode(e_gpu, (__bridge void *)pcb, &fd, (__bridge void *)fpr[0], 0u, (__bridge void *)fpr[1], 0u, (__bridge void *)fpr[2], 0u, (__bridge void *)fpr[3], 0u) == BM_OK, "priv encode fm");
        [pcb commit];
        [pcb waitUntilCompleted];
        CHECK(pcb.status == MTLCommandBufferStatusCompleted, "priv encode cb ok");
        read_private(dev, q, fo_pr, got_fm, sizeof got_fm);
        CHECK(memcmp(got_fm, ref_fm, sizeof ref_fm) == 0, "priv encode fm exact");
    }

    bm_gpu_bio_free(e_cpu);
    bm_gpu_bio_free(e_het);
    bm_gpu_bio_free(e_gpu);
    bm_gpu_bio_free(e_auto);
}

typedef struct hw_tsan_ctx {
    uint32_t tid;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_bio *e_gpu;
    bm_gpu_bio *e_het;
    _Atomic int fails;
} hw_tsan_ctx;

static void *hw_tsan_thread(void *arg)
{
    hw_tsan_ctx *c = (hw_tsan_ctx *)arg;
    @autoreleasepool {
        int32_t dna[16];
        bm_bio_dna_score_matrix(2, -4, dna);
        uint32_t B = 48u, L = 64u;
        id<MTLBuffer> qb = new_shared(c->dev, B * L);
        id<MTLBuffer> rb = new_shared(c->dev, B * L);
        id<MTLBuffer> mb = new_shared(c->dev, sizeof dna);
        id<MTLBuffer> ao = new_shared(c->dev, B * sizeof(bm_bio_align_result));
        id<MTLBuffer> mo = new_shared(c->dev, B * sizeof(bm_bio_myers_result));
        fill_sym_pairs(0x9000ull + c->tid * 17u, B, L, L, L, L, 4u,
                       (uint8_t *)qb.contents, (uint8_t *)rb.contents);
        memcpy(mb.contents, dna, sizeof dna);

        uint32_t N = 4096u;
        id<MTLBuffer> sb = new_shared(c->dev, N);
        fill_ascii_dna(0x9100ull + c->tid, N, 1u, (uint8_t *)sb.contents);
        id<MTLBuffer> min_o = new_shared(c->dev, N * sizeof(bm_bio_minimizer));
        id<MTLBuffer> min_c = new_shared(c->dev, 16u);
        id<MTLBuffer> km_k = new_shared(c->dev, N * sizeof(uint64_t));
        id<MTLBuffer> km_c = new_shared(c->dev, N * sizeof(uint32_t));
        id<MTLBuffer> fm_ref = new_shared(c->dev, 512u);
        fill_ascii_dna(0x9200ull + c->tid, 512u, 0u, (uint8_t *)fm_ref.contents);
        id<MTLBuffer> fm_idx = new_shared(c->dev, bm_bio_fm_index_bytes(512u));
        id<MTLBuffer> fm_o = new_shared(c->dev, 64u * sizeof(bm_bio_fm_interval));
        if (bm_gpu_bio_fm_build(c->e_gpu, (__bridge void *)fm_ref, 512u,
                                (__bridge void *)fm_idx, NULL) != BM_OK) {
            atomic_fetch_add(&c->fails, 1);
        }

        bm_bio_align_desc ad = {B, L, L, 0u, 0u, 4u, 6, 1};
        bm_bio_myers_desc md = {B, L, L, 0u, 0u, 4u, BM_BIO_MYERS_GLOBAL};
        bm_bio_minimizer_desc mind = {N, 9u, 15u, N};
        bm_bio_kmer_desc kd = {N, 13u, N};
        bm_bio_fm_count_desc fd = {32u, 16u, 0u, 512u};
        uint32_t cnt = 0u;

        for (int it = 0; it < 4; it++) {
            if (bm_gpu_bio_sw_score(c->e_het, &ad, (__bridge void *)qb, NULL,
                                    (__bridge void *)rb, NULL,
                                    (__bridge void *)mb, (__bridge void *)ao,
                                    NULL) != BM_OK)
                atomic_fetch_add(&c->fails, 1);
            if (bm_gpu_bio_myers_ed(c->e_het, &md, (__bridge void *)qb, NULL,
                                    (__bridge void *)rb, NULL,
                                    (__bridge void *)mo, NULL) != BM_OK)
                atomic_fetch_add(&c->fails, 1);
            if (bm_gpu_bio_minimizers(c->e_het, &mind, (__bridge void *)sb,
                                      (__bridge void *)min_o, &cnt,
                                      NULL) != BM_OK)
                atomic_fetch_add(&c->fails, 1);
            if (bm_gpu_bio_fm_count(c->e_het, &fd, (__bridge void *)fm_idx,
                                    (__bridge void *)fm_ref, NULL,
                                    (__bridge void *)fm_o, NULL) != BM_OK)
                atomic_fetch_add(&c->fails, 1);
            // Concurrent _encode using per-slot MTLSharedEvent scratch pool!
            id<MTLCommandBuffer> cb = [c->q commandBuffer];
            if (bm_gpu_bio_minimizers_encode(c->e_gpu, (__bridge void *)cb,
                                             &mind, (__bridge void *)sb, 0u,
                                             (__bridge void *)min_o, 0u,
                                             (__bridge void *)min_c, 0u) !=
                BM_OK) {
                atomic_fetch_add(&c->fails, 1);
            }
            if (bm_gpu_bio_kmer_count_encode(c->e_gpu, (__bridge void *)cb,
                                             &kd, (__bridge void *)sb, 0u,
                                             (__bridge void *)km_k, 0u,
                                             (__bridge void *)km_c, 0u,
                                             (__bridge void *)min_c, 8u) !=
                BM_OK) {
                atomic_fetch_add(&c->fails, 1);
            }
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    return NULL;
}

static void test_hw_tsan_4caller(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_bio *e_gpu = NULL, *e_het = NULL;
    char msg[128];
    bm_gpu_bio_create((__bridge void *)dev, (__bridge void *)q, BM_BIO_GPU,
                      &e_gpu, msg, sizeof msg);
    bm_gpu_bio_create((__bridge void *)dev, (__bridge void *)q, BM_BIO_HETERO,
                      &e_het, msg, sizeof msg);

    pthread_t th[4];
    hw_tsan_ctx ctx[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        ctx[i].tid = i;
        ctx[i].dev = dev;
        ctx[i].q = q;
        ctx[i].e_gpu = e_gpu;
        ctx[i].e_het = e_het;
        atomic_init(&ctx[i].fails, 0);
        pthread_create(&th[i], NULL, hw_tsan_thread, &ctx[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(atomic_load(&ctx[i].fails) == 0, "hw tsan thread %u", i);
    }

    bm_gpu_bio_free(e_gpu);
    bm_gpu_bio_free(e_het);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!run_hw) {
            test_validation_and_matrices();
            test_cpu_sw_nw_exact();
            test_cpu_myers_exact();
            test_cpu_minimizers_and_kmers();
            test_cpu_fm_index_exact();
            test_cpu_tsan_4thread();
            printf("test_bio (CPU): %s (failures=%d)\n",
                   g_failures == 0 ? "PASS" : "FAIL", g_failures);
            return g_failures == 0 ? 0 : 1;
        }

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "skipping bio_hw: no Metal device\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) {
            fprintf(stderr, "FAIL: no Metal command queue\n");
            return 1;
        }

        test_hw_parity_and_hetero(dev, q);
        test_hw_encode_chain_and_canaries(dev, q);
        test_hw_private_matrix(dev, q);
        test_hw_tsan_4caller(dev, q);

        printf("test_bio (HW): %s (failures=%d)\n",
               g_failures == 0 ? "PASS" : "FAIL", g_failures);
        return g_failures == 0 ? 0 : 1;
    }
}
