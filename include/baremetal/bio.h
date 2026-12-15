// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_BIO_H
#define BAREMETAL_BIO_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal computational genomics and sequence alignment engine
// across 10-core ARM64 NEON CPU, Metal GPU (MTLMathModeSafe), and zero-copy
// unified-memory concurrent GPU + CPU execution:
//   1. Exact Gotoh affine-gap Smith-Waterman (local) and Needleman-Wunsch
//      (global) batched alignment over arbitrary signed integer substitution
//      matrices (4-letter DNA and 24-letter BLOSUM62 protein), returning exact
//      (score, query_end, ref_end).
//   2. Exact multi-word bit-parallel Myers Levenshtein edit distance (global
//      and semi-global/infix query-in-reference) with exact carry propagation
//      across arbitrary query lengths (> 64 bp).
//   3. Exact 2-bit canonical DNA k-mer hashing (k in [1..31], cleanly skipping
//      ambiguous N/non-ACGT bases), exact deduplicated (w, k)-window minimizer
//      extraction (leftmost minimum hash per window), and parallel
//      open-addressing canonical k-mer counting.
//   4. Exact 64-base checkpointed DNA FM-Index / BWT construction (linear-time
//      SA-IS) and multi-million-read backward-search interval counting.

#define BM_BIO_MAX_THREADS 16u
#define BM_BIO_MAX_ALPHABET 32u
#define BM_BIO_MAX_KMER_K 31u
#define BM_BIO_BLOSUM62_ALPHA 24u

// Exact byte sizes written to output/summary buffers by composable _encode
// APIs:
//   - sw_score_encode / nw_score_encode out_buf:  batch * 16 bytes
//   - myers_ed_encode                   out_buf:  batch * 8 bytes
//   - minimizers_encode                 out_buf:  min(count, out_cap) * 16 bytes
//                                       count_buf: uint32_t[1] (4 bytes)
//   - kmer_count_encode                 out_kmers_buf:  min(cnt, out_cap) * 8 B
//                                       out_counts_buf: min(cnt, out_cap) * 4 B
//                                       count_buf:      uint32_t[1] (4 bytes)
//   - fm_count_encode                   out_buf:  n_reads * 8 bytes
#define BM_BIO_ALIGN_RESULT_BYTES 16u
#define BM_BIO_MYERS_RESULT_BYTES 8u
#define BM_BIO_MINIMIZER_BYTES 16u
#define BM_BIO_COUNT_U32_BYTES 4u
#define BM_BIO_FM_HEADER_BYTES 32u
#define BM_BIO_FM_BLOCK_BYTES 32u
#define BM_BIO_FM_INTERVAL_BYTES 8u

typedef enum bm_bio_mode {
    BM_BIO_AUTO = 0,
    BM_BIO_GPU = 1,
    BM_BIO_CPU = 2,
    BM_BIO_HETERO = 3
} bm_bio_mode;

typedef enum bm_bio_myers_mode {
    BM_BIO_MYERS_GLOBAL = 0,
    BM_BIO_MYERS_SEMIGLOBAL = 1
} bm_bio_myers_mode;

// ---------------------------------------------------------------------------
// 1. Exact Gotoh Affine-Gap Smith-Waterman & Needleman-Wunsch Alignment
// ---------------------------------------------------------------------------
// Gap of length k >= 1 incurs penalty -(gap_open + k * gap_extend), where
// gap_open >= 0 and gap_extend >= 0. Queries and refs hold symbol indices in
// [0, alphabet_size) stored with row strides query_stride (0 -> query_len) and
// ref_stride (0 -> ref_len). Optional q_lens[batch] and r_lens[batch] allow
// variable lengths <= query_len / ref_len (NULL -> uniform query_len / ref_len).
//
// Smith-Waterman (SW):
//   score = max_{1<=i<=Lq, 1<=j<=Lr} H[i, j] >= 0.
//   If score == 0: query_end = 0, ref_end = 0.
//   Otherwise (query_end, ref_end) is the 1-based (i, j) achieving score with
//   minimum ref_end, then minimum query_end.
//
// Needleman-Wunsch (NW):
//   score = H[Lq, Lr], query_end = Lq, ref_end = Lr.

typedef struct bm_bio_align_desc {
    uint32_t batch;
    uint32_t query_len;    // maximum query length (stride if query_stride == 0)
    uint32_t ref_len;      // maximum ref length (stride if ref_stride == 0)
    uint32_t query_stride; // 0 -> query_len, else >= query_len
    uint32_t ref_stride;   // 0 -> ref_len, else >= ref_len
    uint32_t alphabet_size; // 1 .. BM_BIO_MAX_ALPHABET (4 for DNA, 24 BLOSUM62)
    int32_t gap_open;      // >= 0
    int32_t gap_extend;    // >= 0
} bm_bio_align_desc;

typedef struct bm_bio_align_result {
    int32_t score;
    uint32_t query_end;
    uint32_t ref_end;
    uint32_t pad;
} bm_bio_align_result;

bm_status bm_bio_align_desc_check(const bm_bio_align_desc *desc);

// Fills a 4x4 DNA substitution matrix (16 int32_t) with match on the diagonal
// and mismatch off the diagonal.
bm_status bm_bio_dna_score_matrix(int32_t match, int32_t mismatch,
                                  int32_t *out_mat_4x4);

// Fills the standard NCBI 24x24 BLOSUM62 substitution matrix (576 int32_t)
// ordered as: A R N D C Q E G H I L K M F P S T W Y V B Z X *.
bm_status bm_bio_blosum62_matrix(int32_t *out_mat_24x24);

// ---------------------------------------------------------------------------
// 2. Exact Multi-Word Bit-Parallel Myers Edit Distance
// ---------------------------------------------------------------------------
// Computes exact Levenshtein edit distance (cost 1 per substitution, insertion,
// or deletion) across B independent sequence pairs.
//   - BM_BIO_MYERS_GLOBAL: distance = D[Lq, Lr], end_pos = Lr.
//   - BM_BIO_MYERS_SEMIGLOBAL: distance = min_{0<=j<=Lr} D[Lq, j] with free
//     leading/trailing gaps in ref; end_pos = smallest j in [0, Lr] achieving
//     distance.
// alphabet_size == 4 selects 2-bit DNA symbol indices [0..3] (fast bitplane
// path); alphabet_size == 0 or 5..256 compares arbitrary uint8_t bytes.

typedef struct bm_bio_myers_desc {
    uint32_t batch;
    uint32_t query_len;    // max query length (arbitrary, including > 64)
    uint32_t ref_len;      // max ref length
    uint32_t query_stride; // 0 -> query_len, else >= query_len
    uint32_t ref_stride;   // 0 -> ref_len, else >= ref_len
    uint32_t alphabet_size; // 4 for 0..3 DNA, 0 or 1..256 for byte equality
    bm_bio_myers_mode mode;
} bm_bio_myers_desc;

typedef struct bm_bio_myers_result {
    uint32_t distance;
    uint32_t end_pos;
} bm_bio_myers_result;

bm_status bm_bio_myers_desc_check(const bm_bio_myers_desc *desc);

// ---------------------------------------------------------------------------
// 3. Exact 2-Bit Canonical K-Mer Hashing, (w, k)-Minimizers, & K-Mer Counting
// ---------------------------------------------------------------------------
// Inputs are ASCII DNA bytes ('A'/'a'=0, 'C'/'c'=1, 'G'/'g'=2, 'T'/'t'=3; any
// other byte including 'N'/'n' is ambiguous and invalidates every k-mer
// spanning it). Canonical k-mer = min(fwd, revcomp) in [0, 4^k), k in [1..31].
//
// Minimizers: for every w-mer window [t, t + w - 1] of k-mer start positions
// (0 <= t <= n_bases - k - w + 1), selects the leftmost valid k-mer with
// minimum 63-bit hash bm_bio_kmer_hash(canon). Consecutive identical window
// minimizers are deduplicated so each selected k-mer position is emitted once
// in strictly increasing pos order. If total emitted minimizers exceed out_cap,
// writes at most out_cap entries, stores exact total in *out_count, and
// blocking calls return BM_ERR_RANGE.
//
// K-mer counting: emits every distinct valid canonical k-mer and its exact
// occurrence count in strictly ascending canonical k-mer order. If distinct
// k-mers exceed out_cap, writes at most out_cap entries, stores exact distinct
// total in *out_num_kmers, and blocking calls return BM_ERR_RANGE.

typedef struct bm_bio_minimizer_desc {
    uint32_t n_bases;
    uint32_t w;       // window size in k-mers (>= 1)
    uint32_t k;       // k-mer length in [1..31]
    uint32_t out_cap; // capacity of out_minimizers[]
} bm_bio_minimizer_desc;

typedef struct bm_bio_minimizer {
    uint64_t hash;   // exact 63-bit canonical k-mer hash (< UINT64_MAX)
    uint32_t pos;    // 0-based start offset in seq
    uint32_t strand; // 0 if fwd <= revcomp, 1 if revcomp < fwd
} bm_bio_minimizer;

typedef struct bm_bio_kmer_desc {
    uint32_t n_bases;
    uint32_t k;       // k-mer length in [1..31]
    uint32_t out_cap; // capacity of out_kmers[] and out_counts[]
} bm_bio_kmer_desc;

bm_status bm_bio_minimizer_desc_check(const bm_bio_minimizer_desc *desc);
bm_status bm_bio_kmer_desc_check(const bm_bio_kmer_desc *desc);

// Exact 63-bit bijective canonical k-mer hash used by (w, k)-minimizers.
uint64_t bm_bio_kmer_hash(uint64_t canon_kmer);

// ---------------------------------------------------------------------------
// 4. Exact Checkpointed DNA FM-Index / BWT Backward-Search Read Mapping
// ---------------------------------------------------------------------------
// Flat unified-memory FM-Index layout:
//   [bm_bio_fm_header (32 B)] [bm_bio_fm_block blocks[num_blocks] (32 B each)]
// where num_blocks = ((ref_len + 1) >> 6) + 1.
// Reference must contain strictly ASCII DNA bases ('A'/'a','C'/'c','G'/'g',
// 'T'/'t'). Backward search accepts ASCII DNA reads (any read containing a
// non-ACGT base returns empty interval sp=0, ep=0) and writes exact half-open
// suffix-array intervals [sp, ep) with exact match count ep - sp (empty
// matches canonicalized to sp=0, ep=0).

typedef struct bm_bio_fm_header {
    uint32_t ref_len;
    uint32_t primary_idx; // BWT index holding the unique '$' sentinel
    uint32_t num_blocks;
    uint32_t pad;
    uint32_t c_tab[4];    // C[0..3] cumulative counts including '$'
} bm_bio_fm_header;

typedef struct bm_bio_fm_block {
    uint32_t occ[4]; // occurrences of A, C, G, T in BWT[0 .. blk*64 - 1]
    uint64_t b0;     // bit 0 of 64 BWT bases in this block
    uint64_t b1;     // bit 1 of 64 BWT bases in this block
} bm_bio_fm_block;

typedef struct bm_bio_fm_interval {
    uint32_t sp; // inclusive start in suffix array [0, ref_len]
    uint32_t ep; // exclusive end in suffix array (count = ep - sp)
} bm_bio_fm_interval;

typedef struct bm_bio_fm_count_desc {
    uint32_t n_reads;
    uint32_t read_len;    // max read length (stride if read_stride == 0)
    uint32_t read_stride; // 0 -> read_len, else >= read_len
    uint32_t ref_len;     // must match header->ref_len
} bm_bio_fm_count_desc;

// Exact flat buffer byte size required by bm_{cpu,gpu}_bio_fm_build.
// Returns 0 if ref_len == 0 or ref_len exceeds supported bounds.
size_t bm_bio_fm_index_bytes(uint32_t ref_len);

bm_status bm_bio_fm_count_desc_check(const bm_bio_fm_count_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core ARM64 NEON)
// threads == 0 selects automatic sizing; threads > BM_BIO_MAX_THREADS returns
// BM_ERR_RANGE. Safe for concurrent callers.
// ---------------------------------------------------------------------------

bm_status bm_cpu_bio_sw_score(const bm_bio_align_desc *desc,
                              const uint8_t *queries, const uint32_t *q_lens,
                              const uint8_t *refs, const uint32_t *r_lens,
                              const int32_t *score_mat,
                              bm_bio_align_result *out, uint32_t threads);

bm_status bm_cpu_bio_nw_score(const bm_bio_align_desc *desc,
                              const uint8_t *queries, const uint32_t *q_lens,
                              const uint8_t *refs, const uint32_t *r_lens,
                              const int32_t *score_mat,
                              bm_bio_align_result *out, uint32_t threads);

bm_status bm_cpu_bio_myers_ed(const bm_bio_myers_desc *desc,
                              const uint8_t *queries, const uint32_t *q_lens,
                              const uint8_t *refs, const uint32_t *r_lens,
                              bm_bio_myers_result *out, uint32_t threads);

bm_status bm_cpu_bio_minimizers(const bm_bio_minimizer_desc *desc,
                                const uint8_t *seq,
                                bm_bio_minimizer *out_minimizers,
                                uint32_t *out_count, uint32_t threads);

bm_status bm_cpu_bio_kmer_count(const bm_bio_kmer_desc *desc,
                                const uint8_t *seq, uint64_t *out_kmers,
                                uint32_t *out_counts, uint32_t *out_num_kmers,
                                uint32_t threads);

bm_status bm_cpu_bio_fm_build(const uint8_t *ref, uint32_t ref_len,
                              void *index_out, size_t index_bytes);

bm_status bm_cpu_bio_fm_count(const bm_bio_fm_count_desc *desc,
                              const void *index_data, size_t index_bytes,
                              const uint8_t *reads, const uint32_t *read_lens,
                              bm_bio_fm_interval *out_intervals,
                              uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) Genomics Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_bio bm_gpu_bio;

// Creates a thread-safe Metal GPU and whole-machine genomics engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device (else BM_ERR_ARG). Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_bio_create(void *device, void *queue, bm_bio_mode mode,
                            bm_gpu_bio **out, char *message,
                            size_t message_size);

// Releases all Metal resources and scratch pools owned by eng. Accepts NULL.
void bm_gpu_bio_free(bm_gpu_bio *eng);

// Configures the GPU work fraction for BM_BIO_HETERO: gpu_frac in (0.0f, 1.0f)
// pins the split ratio, gpu_frac == 0.0f restores automatic adaptive balancing,
// and any non-finite or out-of-range value returns BM_ERR_ARG.
bm_status bm_gpu_bio_set_split(bm_gpu_bio *eng, float gpu_frac);

// Composable single-command-buffer GPU encoders (zero host waits). Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with aligned byte
// offsets (4-byte aligned for uint32/int32/result buffers, 8-byte aligned for
// 64-bit k-mer/minimizer/FM-index buffers). Recycle temporary scratch via a
// per-slot MTLSharedEvent pool.

bm_status bm_gpu_bio_sw_score_encode(
    bm_gpu_bio *eng, void *command_buffer, const bm_bio_align_desc *desc,
    void *queries_buf, size_t queries_off, void *q_lens_buf, size_t q_lens_off,
    void *refs_buf, size_t refs_off, void *r_lens_buf, size_t r_lens_off,
    void *score_mat_buf, size_t score_mat_off, void *out_buf, size_t out_off);

bm_status bm_gpu_bio_nw_score_encode(
    bm_gpu_bio *eng, void *command_buffer, const bm_bio_align_desc *desc,
    void *queries_buf, size_t queries_off, void *q_lens_buf, size_t q_lens_off,
    void *refs_buf, size_t refs_off, void *r_lens_buf, size_t r_lens_off,
    void *score_mat_buf, size_t score_mat_off, void *out_buf, size_t out_off);

bm_status bm_gpu_bio_myers_ed_encode(
    bm_gpu_bio *eng, void *command_buffer, const bm_bio_myers_desc *desc,
    void *queries_buf, size_t queries_off, void *q_lens_buf, size_t q_lens_off,
    void *refs_buf, size_t refs_off, void *r_lens_buf, size_t r_lens_off,
    void *out_buf, size_t out_off);

bm_status bm_gpu_bio_minimizers_encode(bm_gpu_bio *eng, void *command_buffer,
                                       const bm_bio_minimizer_desc *desc,
                                       void *seq_buf, size_t seq_off,
                                       void *out_buf, size_t out_off,
                                       void *count_buf, size_t count_off);

bm_status bm_gpu_bio_kmer_count_encode(
    bm_gpu_bio *eng, void *command_buffer, const bm_bio_kmer_desc *desc,
    void *seq_buf, size_t seq_off, void *out_kmers_buf, size_t out_kmers_off,
    void *out_counts_buf, size_t out_counts_off, void *count_buf,
    size_t count_off);

bm_status bm_gpu_bio_fm_count_encode(
    bm_gpu_bio *eng, void *command_buffer, const bm_bio_fm_count_desc *desc,
    void *index_buf, size_t index_off, void *reads_buf, size_t reads_off,
    void *read_lens_buf, size_t read_lens_off, void *out_buf, size_t out_off);

// Blocking execution APIs honoring the mode chosen at bm_gpu_bio_create.
// Strictly reject MTLStorageModePrivate buffers (BM_ERR_ARG) on every active
// buffer slot when mode is BM_BIO_CPU or BM_BIO_HETERO; BM_BIO_AUTO routes
// private buffers to GPU. Safe for concurrent callers sharing eng.
// When gpu_ns_out is non-NULL and GPU execution occurred, writes pure GPU
// timestamp duration in nanoseconds (0.0 on pure CPU runs).

bm_status bm_gpu_bio_sw_score(bm_gpu_bio *eng, const bm_bio_align_desc *desc,
                              void *queries_buf, void *q_lens_buf,
                              void *refs_buf, void *r_lens_buf,
                              void *score_mat_buf, void *out_buf,
                              double *gpu_ns_out);

bm_status bm_gpu_bio_nw_score(bm_gpu_bio *eng, const bm_bio_align_desc *desc,
                              void *queries_buf, void *q_lens_buf,
                              void *refs_buf, void *r_lens_buf,
                              void *score_mat_buf, void *out_buf,
                              double *gpu_ns_out);

bm_status bm_gpu_bio_myers_ed(bm_gpu_bio *eng, const bm_bio_myers_desc *desc,
                              void *queries_buf, void *q_lens_buf,
                              void *refs_buf, void *r_lens_buf, void *out_buf,
                              double *gpu_ns_out);

bm_status bm_gpu_bio_minimizers(bm_gpu_bio *eng,
                                const bm_bio_minimizer_desc *desc,
                                void *seq_buf, void *out_buf,
                                uint32_t *out_count, double *gpu_ns_out);

bm_status bm_gpu_bio_kmer_count(bm_gpu_bio *eng, const bm_bio_kmer_desc *desc,
                                void *seq_buf, void *out_kmers_buf,
                                void *out_counts_buf, uint32_t *out_num_kmers,
                                double *gpu_ns_out);

bm_status bm_gpu_bio_fm_build(bm_gpu_bio *eng, void *ref_buf, uint32_t ref_len,
                              void *index_buf, double *gpu_ns_out);

bm_status bm_gpu_bio_fm_count(bm_gpu_bio *eng, const bm_bio_fm_count_desc *desc,
                              void *index_buf, void *reads_buf,
                              void *read_lens_buf, void *out_buf,
                              double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
