// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/bio.h>
#include <baremetal/timing.h>

// Hidden CPU range helpers defined in src/cpu_bio.c for zero-copy
// whole-machine unified-memory execution.
__attribute__((visibility("hidden"))) bm_status bm_cpu_bio_align_range(
    const bm_bio_align_desc *desc, const uint8_t *queries,
    const uint32_t *q_lens, const uint8_t *refs, const uint32_t *r_lens,
    const int32_t *score_mat, bm_bio_align_result *out, uint32_t b_start,
    uint32_t b_end, int is_nw, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_bio_myers_ed_range(
    const bm_bio_myers_desc *desc, const uint8_t *queries,
    const uint32_t *q_lens, const uint8_t *refs, const uint32_t *r_lens,
    bm_bio_myers_result *out, uint32_t b_start, uint32_t b_end,
    uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_bio_minimizers_range(
    const bm_bio_minimizer_desc *desc, const uint8_t *seq, uint32_t w_start,
    uint32_t w_end, bm_bio_minimizer *out_minimizers, uint32_t out_cap,
    uint32_t *out_count, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_bio_kmer_count_range(
    const bm_bio_kmer_desc *desc, const uint8_t *seq, uint32_t k_start,
    uint32_t k_end, uint64_t *out_kmers, uint32_t *out_counts, uint32_t out_cap,
    uint32_t *out_num_kmers, uint32_t threads);

__attribute__((visibility("hidden"))) bm_status bm_cpu_bio_fm_count_range(
    const bm_bio_fm_count_desc *desc, const void *index_data,
    size_t index_bytes, const uint8_t *reads, const uint32_t *read_lens,
    bm_bio_fm_interval *out_intervals, uint32_t r_start, uint32_t r_end,
    uint32_t threads);

#define BIO_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define BIO_HETERO_RATE_WEIGHT 0.5
#define BIO_HETERO_SNAP_RATIO 1.35
#define BIO_HETERO_OH_CAP_NS 2000000ull
// Calls that run the split before the two whole-input routes are probed, so
// the split's own estimator converges exactly as it did before a route could
// move. Probe calls: 8, 9 CPU alone; 10, 11 GPU alone; 12, 13 the split again.
#define BIO_HETERO_PROBE_AT 8u
#define BIO_HETERO_PROBE_END 14u
// An arm must be this much cheaper than what the split costs now to take the
// whole input, because the split's overlap is worth more than a straight
// comparison of whole-input times suggests.
#define BIO_HETERO_ARM_MARGIN 2.0
// An arm's two whole-input samples must agree within this factor for the arm to
// be taken: under contention a pooled CPU arm's cost is bimodal, and a 6x gap
// between two samples of the same call is one lucky sample, not a measurement.
#define BIO_HETERO_ARM_REPEAT 2.0
// Split fraction band, used by the split route only. The band no longer
// decides the route; it places the split once the split route is chosen.
#define BIO_HETERO_MIN_FRAC 0.20
#define BIO_HETERO_MAX_FRAC 0.985
#define BIO_HETERO_HYSTERESIS 0.015
// Calls between re-checks of the split while an arm has the call.
#define BIO_HETERO_SPLIT_TICK 32u
// Which route a call runs: the CPU alone, the GPU alone, or a split.
#define BIO_ROUTE_SPLIT 0
#define BIO_ROUTE_CPU 1
#define BIO_ROUTE_GPU 2
#define BIO_MIN_TILE_MARK 1024u
#define BIO_MIN_TILE_SCAT 4096u
#define BIO_KMER_TILE 4096u
#define BIO_ALIGN_MAX_GEN_SG 2048u
#define BIO_MYERS_MAX_GEN_TH 8192u

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) {
        snprintf(msg, sz, "%s", text);
    }
}

static inline int valid_mode(bm_bio_mode m)
{
    return m >= BM_BIO_AUTO && m <= BM_BIO_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) {
        return 0;
    }
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need,
                              size_t align)
{
    if (buf == nil || (align > 1u && (off % align) != 0u)) {
        return 0;
    }
    if (off > buf.length || need > buf.length - off) {
        return 0;
    }
    return 1;
}

static inline int bufs_overlap(id<MTLBuffer> a, size_t a_off, size_t a_len,
                               id<MTLBuffer> b, size_t b_off, size_t b_len)
{
    if (a == nil || b == nil || a != b || a_len == 0u || b_len == 0u) {
        return 0;
    }
    return a_off < b_off + b_len && b_off < a_off + a_len;
}

static inline int pso_supports_tg(id<MTLComputePipelineState> pso, uint32_t want)
{
    return pso != nil && (uint32_t)pso.maxTotalThreadsPerThreadgroup >= want;
}

static inline size_t align256(size_t v)
{
    return (v + 255u) & ~(size_t)255u;
}

static inline uint32_t next_pow2_u32(uint32_t v)
{
    if (v <= 1u) return 1u;
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    return v + 1u;
}

static uint64_t host_sec_ns(CFTimeInterval s)
{
    return s > 0.0 ? (uint64_t)(s * 1e9 + 0.5) : 0ull;
}

// ---------------------------------------------------------------------------
// Shared Host / MSL Parameter Structs
// ---------------------------------------------------------------------------

typedef struct gpu_align_params {
    uint32_t b_start;
    uint32_t b_end;
    uint32_t query_len;
    uint32_t ref_len;
    uint32_t q_stride;
    uint32_t r_stride;
    uint32_t alpha;
    uint32_t is_nw;
    int32_t gap_open;
    int32_t gap_extend;
    uint32_t has_qlens;
    uint32_t has_rlens;
    uint32_t match_u16;
    uint32_t pen_u16;
    uint32_t n_sg_grid;
    uint32_t pad0;
} gpu_align_params;

typedef struct gpu_myers_params {
    uint32_t b_start;
    uint32_t b_end;
    uint32_t query_len;
    uint32_t ref_len;
    uint32_t q_stride;
    uint32_t r_stride;
    uint32_t alpha;
    uint32_t mode; // 0=GLOBAL, 1=SEMIGLOBAL
    uint32_t has_qlens;
    uint32_t has_rlens;
    uint32_t words32;
    uint32_t grid_threads;
} gpu_myers_params;

typedef struct gpu_min_params {
    uint32_t n_bases;
    uint32_t w;
    uint32_t k;
    uint32_t out_cap;
    uint32_t w_start;
    uint32_t w_end;
    uint32_t pos_start;
    uint32_t pos_end;
    uint32_t num_words;
    uint32_t num_tiles;
    uint32_t num_chunks;
    uint32_t pad0;
} gpu_min_params;

typedef struct gpu_kmer_params {
    uint32_t n_bases;
    uint32_t k;
    uint32_t out_cap;
    uint32_t k_start;
    uint32_t k_end;
    uint32_t ht_cap;
    uint32_t num_tiles;
    uint32_t num_chunks;
    uint32_t sort_n;
    uint32_t sort_shift;
    uint32_t sort_tiles;
    uint32_t sort_chunks;
    uint32_t sort_tpc;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
} gpu_kmer_params;

typedef struct gpu_fm_params {
    uint32_t r_start;
    uint32_t r_end;
    uint32_t read_len;
    uint32_t read_stride;
    uint32_t ref_len;
    uint32_t has_rlens;
    uint32_t pad0;
    uint32_t pad1;
} gpu_fm_params;

// ---------------------------------------------------------------------------
// Metal Library 1: Gotoh Affine-Gap SW/NW & Multi-Word Bit-Parallel Myers
// ---------------------------------------------------------------------------

static NSString *bio_align_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct AlignP {\n"
        "    uint b_start, b_end, query_len, ref_len;\n"
        "    uint q_stride, r_stride, alpha, is_nw;\n"
        "    int gap_open, gap_extend;\n"
        "    uint has_qlens, has_rlens, match_u16, pen_u16;\n"
        "    uint n_sg_grid, pad0;\n"
        "};\n"
        "\n"
        "struct AlignRes {\n"
        "    int score;\n"
        "    uint query_end;\n"
        "    uint ref_end;\n"
        "    uint pad;\n"
        "};\n"
        "\n"
        "struct MyersP {\n"
        "    uint b_start, b_end, query_len, ref_len;\n"
        "    uint q_stride, r_stride, alpha, mode;\n"
        "    uint has_qlens, has_rlens, words32, grid_threads;\n"
        "};\n"
        "\n"
        "struct MyersRes {\n"
        "    uint distance;\n"
        "    uint end_pos;\n"
        "};\n"
        "\n"
        "constant int NEG_INF = -(1 << 29);\n"
        "\n"
        "// Register-resident 2-pair-per-simdgroup ushort2 Smith-Waterman for\n"
        "// uniform DNA (alphabet <= 4, match >= 0, mismatch <= 0, uint16-safe).\n"
        "// Zero TG RAM, zero barriers, zero DRAM matrix traffic.\n"
        "#define SW_U16X2_STEP(hv, ev, qsh, rbit) \\\n"
        "    do { \\\n"
        "        ushort2 qs_ = ushort2((qA >> (qsh)) & 3u, (qB >> (qsh)) & 3u); \\\n"
        "        ushort2 dg_ = select(subsat(hd, v_pen), ushort2(hd + v_mat), qs_ == rs); \\\n"
        "        ushort2 hn_ = max(max(dg_, ev), f); \\\n"
        "        if (((valid_bits >> (rbit)) & 1u) == 0u) hn_ = ushort2(0u); \\\n"
        "        hd = hv; hv = hn_; \\\n"
        "        cm = max(cm, hn_); \\\n"
        "        ushort2 ho_ = subsat(hn_, v_goge); \\\n"
        "        ev = max(ho_, subsat(ev, v_ge)); \\\n"
        "        if (((valid_bits >> (rbit)) & 1u) == 0u) ev = ushort2(0u); \\\n"
        "        f = max(ho_, subsat(f, v_ge)); \\\n"
        "    } while (0)\n"
        "\n"
        "#define DEFINE_SW_DNA_X2(KNAME, KROWS) \\\n"
        "kernel void KNAME( \\\n"
        "    constant AlignP &p [[buffer(0)]], \\\n"
        "    device const uchar *queries [[buffer(1)]], \\\n"
        "    device const uchar *refs [[buffer(2)]], \\\n"
        "    device AlignRes *out [[buffer(3)]], \\\n"
        "    uint tgid [[threadgroup_position_in_grid]], \\\n"
        "    uint lid [[thread_position_in_threadgroup]]) \\\n"
        "{ \\\n"
        "    uint sg = lid >> 5; \\\n"
        "    uint ln = lid & 31u; \\\n"
        "    uint pair_idx = (tgid * 4u + sg) * 2u; \\\n"
        "    uint count = p.b_end - p.b_start; \\\n"
        "    if (pair_idx >= count) return; \\\n"
        "    uint bA = p.b_start + pair_idx; \\\n"
        "    bool hasB = (pair_idx + 1u < count); \\\n"
        "    uint bB = hasB ? (bA + 1u) : bA; \\\n"
        "    uint lq = p.query_len, lr = p.ref_len, alpha = p.alpha; \\\n"
        "    device const uchar *qptrA = queries + ulong(bA) * p.q_stride; \\\n"
        "    device const uchar *qptrB = queries + ulong(bB) * p.q_stride; \\\n"
        "    device const uchar *rptrA = refs + ulong(bA) * p.r_stride; \\\n"
        "    device const uchar *rptrB = refs + ulong(bB) * p.r_stride; \\\n"
        "    uint base_i = ln * KROWS; \\\n"
        "    uint qA = 0u, qB = 0u; \\\n"
        "    for (uint r = 0u; r < KROWS; r++) { \\\n"
        "        uint qi = base_i + r; \\\n"
        "        if (qi < lq) { \\\n"
        "            uint sA = min(uint(qptrA[qi]), alpha - 1u); \\\n"
        "            uint sB = min(uint(qptrB[qi]), alpha - 1u); \\\n"
        "            qA |= (sA << (2u * r)); \\\n"
        "            qB |= (sB << (2u * r)); \\\n"
        "        } \\\n"
        "    } \\\n"
        "    uint valid_bits = (base_i >= lq) ? 0u : ((base_i + KROWS <= lq) ? 0xFFFFu : ((1u << (lq - base_i)) - 1u)); \\\n"
        "    ushort2 v_mat = ushort2(ushort(p.match_u16)); \\\n"
        "    ushort2 v_pen = ushort2(ushort(p.pen_u16)); \\\n"
        "    ushort2 v_goge = ushort2(ushort(p.gap_open + p.gap_extend)); \\\n"
        "    ushort2 v_ge = ushort2(ushort(p.gap_extend)); \\\n"
        "    ushort2 h0=0,h1=0,h2=0,h3=0,h4=0,h5=0,h6=0,h7=0; \\\n"
        "    ushort2 e0=0,e1=0,e2=0,e3=0,e4=0,e5=0,e6=0,e7=0; \\\n"
        "    ushort2 h8=0,h9=0,h10=0,h11=0,h12=0,h13=0,h14=0,h15=0; \\\n"
        "    ushort2 e8=0,e9=0,e10=0,e11=0,e12=0,e13=0,e14=0,e15=0; \\\n"
        "    ushort2 prev_h_top = ushort2(0u); \\\n"
        "    ushort2 f_bot = ushort2(0u); \\\n"
        "    ushort2 r_pipe = ushort2(0u); \\\n"
        "    ushort2 best_h = ushort2(0u); \\\n"
        "    uint2 best_i = uint2(0u), best_j = uint2(0u); \\\n"
        "    uint steps = lr + 31u; \\\n"
        "    for (uint t = 0u; t < steps; t++) { \\\n"
        "        ushort2 h_bot = (KROWS == 5u) ? h4 : ((KROWS == 8u) ? h7 : h15); \\\n"
        "        ushort2 h_top = simd_shuffle_up(h_bot, 1); \\\n"
        "        ushort2 f_top = simd_shuffle_up(f_bot, 1); \\\n"
        "        ushort2 rs_up = simd_shuffle_up(r_pipe, 1); \\\n"
        "        ushort2 rs; \\\n"
        "        if (ln == 0u) { \\\n"
        "            h_top = ushort2(0u); \\\n"
        "            f_top = ushort2(0u); \\\n"
        "            rs = (t < lr) ? ushort2(ushort(min(uint(rptrA[t]), alpha-1u)), \\\n"
        "                                    ushort(min(uint(rptrB[t]), alpha-1u))) : ushort2(0u); \\\n"
        "        } else { \\\n"
        "            rs = rs_up; \\\n"
        "        } \\\n"
        "        r_pipe = rs; \\\n"
        "        if (t >= ln && t < ln + lr) { \\\n"
        "            uint j = t - ln; \\\n"
        "            ushort2 hd = prev_h_top; \\\n"
        "            prev_h_top = h_top; \\\n"
        "            ushort2 f = f_top; \\\n"
        "            ushort2 cm = ushort2(0u); \\\n"
        "            SW_U16X2_STEP(h0, e0, 0u, 0u); \\\n"
        "            SW_U16X2_STEP(h1, e1, 2u, 1u); \\\n"
        "            SW_U16X2_STEP(h2, e2, 4u, 2u); \\\n"
        "            SW_U16X2_STEP(h3, e3, 6u, 3u); \\\n"
        "            SW_U16X2_STEP(h4, e4, 8u, 4u); \\\n"
        "            if (KROWS >= 8u) { \\\n"
        "                SW_U16X2_STEP(h5, e5, 10u, 5u); \\\n"
        "                SW_U16X2_STEP(h6, e6, 12u, 6u); \\\n"
        "                SW_U16X2_STEP(h7, e7, 14u, 7u); \\\n"
        "            } \\\n"
        "            if (KROWS >= 16u) { \\\n"
        "                SW_U16X2_STEP(h8, e8, 16u, 8u); \\\n"
        "                SW_U16X2_STEP(h9, e9, 18u, 9u); \\\n"
        "                SW_U16X2_STEP(h10, e10, 20u, 10u); \\\n"
        "                SW_U16X2_STEP(h11, e11, 22u, 11u); \\\n"
        "                SW_U16X2_STEP(h12, e12, 24u, 12u); \\\n"
        "                SW_U16X2_STEP(h13, e13, 26u, 13u); \\\n"
        "                SW_U16X2_STEP(h14, e14, 28u, 14u); \\\n"
        "                SW_U16X2_STEP(h15, e15, 30u, 15u); \\\n"
        "            } \\\n"
        "            f_bot = f; \\\n"
        "            if (cm.x > best_h.x) { \\\n"
        "                best_h.x = cm.x; best_j.x = j + 1u; \\\n"
        "                uint rr = 0u; \\\n"
        "                if (h0.x==cm.x) rr=0u; else if (h1.x==cm.x) rr=1u; \\\n"
        "                else if (h2.x==cm.x) rr=2u; else if (h3.x==cm.x) rr=3u; \\\n"
        "                else if (h4.x==cm.x) rr=4u; \\\n"
        "                else if (KROWS>=8u && h5.x==cm.x) rr=5u; \\\n"
        "                else if (KROWS>=8u && h6.x==cm.x) rr=6u; \\\n"
        "                else if (KROWS>=8u && h7.x==cm.x) rr=7u; \\\n"
        "                else if (KROWS>=16u && h8.x==cm.x) rr=8u; \\\n"
        "                else if (KROWS>=16u && h9.x==cm.x) rr=9u; \\\n"
        "                else if (KROWS>=16u && h10.x==cm.x) rr=10u; \\\n"
        "                else if (KROWS>=16u && h11.x==cm.x) rr=11u; \\\n"
        "                else if (KROWS>=16u && h12.x==cm.x) rr=12u; \\\n"
        "                else if (KROWS>=16u && h13.x==cm.x) rr=13u; \\\n"
        "                else if (KROWS>=16u && h14.x==cm.x) rr=14u; \\\n"
        "                else rr=15u; \\\n"
        "                best_i.x = base_i + rr + 1u; \\\n"
        "            } \\\n"
        "            if (cm.y > best_h.y) { \\\n"
        "                best_h.y = cm.y; best_j.y = j + 1u; \\\n"
        "                uint rr = 0u; \\\n"
        "                if (h0.y==cm.y) rr=0u; else if (h1.y==cm.y) rr=1u; \\\n"
        "                else if (h2.y==cm.y) rr=2u; else if (h3.y==cm.y) rr=3u; \\\n"
        "                else if (h4.y==cm.y) rr=4u; \\\n"
        "                else if (KROWS>=8u && h5.y==cm.y) rr=5u; \\\n"
        "                else if (KROWS>=8u && h6.y==cm.y) rr=6u; \\\n"
        "                else if (KROWS>=8u && h7.y==cm.y) rr=7u; \\\n"
        "                else if (KROWS>=16u && h8.y==cm.y) rr=8u; \\\n"
        "                else if (KROWS>=16u && h9.y==cm.y) rr=9u; \\\n"
        "                else if (KROWS>=16u && h10.y==cm.y) rr=10u; \\\n"
        "                else if (KROWS>=16u && h11.y==cm.y) rr=11u; \\\n"
        "                else if (KROWS>=16u && h12.y==cm.y) rr=12u; \\\n"
        "                else if (KROWS>=16u && h13.y==cm.y) rr=13u; \\\n"
        "                else if (KROWS>=16u && h14.y==cm.y) rr=14u; \\\n"
        "                else rr=15u; \\\n"
        "                best_i.y = base_i + rr + 1u; \\\n"
        "            } \\\n"
        "        } \\\n"
        "    } \\\n"
        "    uint gmaxA = simd_max(uint(best_h.x)); \\\n"
        "    uint keyA = (uint(best_h.x) == gmaxA && gmaxA > 0u) ? ((best_j.x << 16) | best_i.x) : 0xFFFFFFFFu; \\\n"
        "    uint bkeyA = simd_min(keyA); \\\n"
        "    uint gmaxB = simd_max(uint(best_h.y)); \\\n"
        "    uint keyB = (uint(best_h.y) == gmaxB && gmaxB > 0u) ? ((best_j.y << 16) | best_i.y) : 0xFFFFFFFFu; \\\n"
        "    uint bkeyB = simd_min(keyB); \\\n"
        "    if (ln == 0u) { \\\n"
        "        out[bA].score = int(gmaxA); \\\n"
        "        out[bA].query_end = (gmaxA > 0u) ? (bkeyA & 0xFFFFu) : 0u; \\\n"
        "        out[bA].ref_end = (gmaxA > 0u) ? (bkeyA >> 16) : 0u; \\\n"
        "        out[bA].pad = 0u; \\\n"
        "        if (hasB) { \\\n"
        "            out[bB].score = int(gmaxB); \\\n"
        "            out[bB].query_end = (gmaxB > 0u) ? (bkeyB & 0xFFFFu) : 0u; \\\n"
        "            out[bB].ref_end = (gmaxB > 0u) ? (bkeyB >> 16) : 0u; \\\n"
        "            out[bB].pad = 0u; \\\n"
        "        } \\\n"
        "    } \\\n"
        "}\n"
        "\n"
        "DEFINE_SW_DNA_X2(bio_sw_dna_k5_x2, 5u)\n"
        "DEFINE_SW_DNA_X2(bio_sw_dna_k8_x2, 8u)\n"
        "DEFINE_SW_DNA_X2(bio_sw_dna_k16_x2, 16u)\n"
        "\n"
        "// General exact int32 Gotoh SW & NW supporting arbitrary alphabet <= 32\n"
        "// (including 24-letter BLOSUM62), arbitrary query_len via 256-row strips,\n"
        "// variable q_lens/r_lens, and overflow-safe int32 scores.\n"
        "#define GEN_ROW_STEP(hv, ev, qsym_var, qi_idx) \\\n"
        "    do { \\\n"
        "        if ((qi_idx) < lq) { \\\n"
        "            int sub_ = tg_mat[(qsym_var) * alpha + rsym]; \\\n"
        "            int ec_, hn_; \\\n"
        "            if (is_nw) { \\\n"
        "                ec_ = max(hv - go_ge, ev - ge); \\\n"
        "                ev = ec_; \\\n"
        "                hn_ = max(max(hd + sub_, ec_), f); \\\n"
        "                hd = hv; hv = hn_; \\\n"
        "                f = max(hn_ - go_ge, f - ge); \\\n"
        "            } else { \\\n"
        "                int dg_ = max(hd + sub_, 0); \\\n"
        "                hn_ = max(max(dg_, ev), f); \\\n"
        "                hd = hv; hv = hn_; \\\n"
        "                cm = max(cm, hn_); \\\n"
        "                int ho_ = max(hn_ - go_ge, 0); \\\n"
        "                ev = max(ho_, max(ev - ge, 0)); \\\n"
        "                f = max(ho_, max(f - ge, 0)); \\\n"
        "            } \\\n"
        "        } \\\n"
        "    } while (0)\n"
        "\n"
        "kernel void bio_align_gen_sg(\n"
        "    constant AlignP &p [[buffer(0)]],\n"
        "    device const uchar *queries [[buffer(1)]],\n"
        "    device const uint *q_lens [[buffer(2)]],\n"
        "    device const uchar *refs [[buffer(3)]],\n"
        "    device const uint *r_lens [[buffer(4)]],\n"
        "    device const int *score_mat [[buffer(5)]],\n"
        "    device int2 *strip_buf [[buffer(6)]],\n"
        "    device AlignRes *out [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    threadgroup int tg_mat[1024];\n"
        "    uint alpha = p.alpha;\n"
        "    uint mat_n = alpha * alpha;\n"
        "    for (uint i = lid; i < mat_n; i += 128u) {\n"
        "        tg_mat[i] = score_mat[i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint sg = lid >> 5;\n"
        "    uint ln = lid & 31u;\n"
        "    uint sg_id = tgid * 4u + sg;\n"
        "    uint count = p.b_end - p.b_start;\n"
        "    if (sg_id >= p.n_sg_grid) return;\n"
        "\n"
        "    int go = p.gap_open;\n"
        "    int ge = p.gap_extend;\n"
        "    int go_ge = go + ge;\n"
        "    bool is_nw = (p.is_nw != 0u);\n"
        "    device int2 *my_strip = strip_buf + ulong(sg_id) * ulong(p.ref_len);\n"
        "\n"
        "    for (uint rel = sg_id; rel < count; rel += p.n_sg_grid) {\n"
        "        uint b = p.b_start + rel;\n"
        "        uint lq = p.has_qlens ? min(q_lens[b], p.query_len) : p.query_len;\n"
        "        uint lr = p.has_rlens ? min(r_lens[b], p.ref_len) : p.ref_len;\n"
        "        if (lq == 0u || lr == 0u) {\n"
        "            if (ln == 0u) {\n"
        "                if (!is_nw) {\n"
        "                    out[b] = {0, 0u, 0u, 0u};\n"
        "                } else {\n"
        "                    int sc = (lq == 0u && lr == 0u) ? 0 : -(go + int(max(lq, lr)) * ge);\n"
        "                    out[b] = {sc, lq, lr, 0u};\n"
        "                }\n"
        "            }\n"
        "            continue;\n"
        "        }\n"
        "        device const uchar *qptr = queries + ulong(b) * p.q_stride;\n"
        "        device const uchar *rptr = refs + ulong(b) * p.r_stride;\n"
        "\n"
        "        int best_h = 0;\n"
        "        uint best_i = 0u, best_j = 0u;\n"
        "        int nw_final = 0;\n"
        "        uint n_strips = (lq + 255u) >> 8;\n"
        "        uint last_row_strip = (lq - 1u) >> 8;\n"
        "        uint last_row_in_strip = (lq - 1u) & 255u;\n"
        "        uint last_ln = last_row_in_strip >> 3;\n"
        "        uint last_r = last_row_in_strip & 7u;\n"
        "\n"
        "        for (uint st = 0u; st < n_strips; st++) {\n"
        "            uint base_i = st * 256u + ln * 8u;\n"
        "            uint q0 = (base_i+0u<lq) ? min(uint(qptr[base_i+0u]), alpha-1u) : 0u;\n"
        "            uint q1 = (base_i+1u<lq) ? min(uint(qptr[base_i+1u]), alpha-1u) : 0u;\n"
        "            uint q2 = (base_i+2u<lq) ? min(uint(qptr[base_i+2u]), alpha-1u) : 0u;\n"
        "            uint q3 = (base_i+3u<lq) ? min(uint(qptr[base_i+3u]), alpha-1u) : 0u;\n"
        "            uint q4 = (base_i+4u<lq) ? min(uint(qptr[base_i+4u]), alpha-1u) : 0u;\n"
        "            uint q5 = (base_i+5u<lq) ? min(uint(qptr[base_i+5u]), alpha-1u) : 0u;\n"
        "            uint q6 = (base_i+6u<lq) ? min(uint(qptr[base_i+6u]), alpha-1u) : 0u;\n"
        "            uint q7 = (base_i+7u<lq) ? min(uint(qptr[base_i+7u]), alpha-1u) : 0u;\n"
        "\n"
        "            int h0 = is_nw ? -(go + int(base_i+1u)*ge) : 0;\n"
        "            int h1 = is_nw ? -(go + int(base_i+2u)*ge) : 0;\n"
        "            int h2 = is_nw ? -(go + int(base_i+3u)*ge) : 0;\n"
        "            int h3 = is_nw ? -(go + int(base_i+4u)*ge) : 0;\n"
        "            int h4 = is_nw ? -(go + int(base_i+5u)*ge) : 0;\n"
        "            int h5 = is_nw ? -(go + int(base_i+6u)*ge) : 0;\n"
        "            int h6 = is_nw ? -(go + int(base_i+7u)*ge) : 0;\n"
        "            int h7 = is_nw ? -(go + int(base_i+8u)*ge) : 0;\n"
        "            int e0 = is_nw ? NEG_INF : 0, e1 = is_nw ? NEG_INF : 0;\n"
        "            int e2 = is_nw ? NEG_INF : 0, e3 = is_nw ? NEG_INF : 0;\n"
        "            int e4 = is_nw ? NEG_INF : 0, e5 = is_nw ? NEG_INF : 0;\n"
        "            int e6 = is_nw ? NEG_INF : 0, e7 = is_nw ? NEG_INF : 0;\n"
        "\n"
        "            int prev_h_top = is_nw ? ((base_i == 0u) ? 0 : -(go + int(base_i)*ge)) : 0;\n"
        "            int f_bot = is_nw ? NEG_INF : 0;\n"
        "            uint r_pipe = 0u;\n"
        "            uint steps = lr + 31u;\n"
        "\n"
        "            for (uint t = 0u; t < steps; t++) {\n"
        "                int h_top = simd_shuffle_up(h7, 1);\n"
        "                int f_top = simd_shuffle_up(f_bot, 1);\n"
        "                uint rs_up = simd_shuffle_up(r_pipe, 1);\n"
        "                uint rsym;\n"
        "                if (ln == 0u) {\n"
        "                    if (st == 0u) {\n"
        "                        h_top = is_nw ? -(go + int(t + 1u) * ge) : 0;\n"
        "                        f_top = is_nw ? (h_top - go_ge) : 0;\n"
        "                    } else if (t < lr) {\n"
        "                        int2 bv = my_strip[t];\n"
        "                        h_top = bv.x;\n"
        "                        f_top = bv.y;\n"
        "                    } else {\n"
        "                        h_top = 0; f_top = is_nw ? NEG_INF : 0;\n"
        "                    }\n"
        "                    rsym = (t < lr) ? min(uint(rptr[t]), alpha - 1u) : 0u;\n"
        "                } else {\n"
        "                    rsym = rs_up;\n"
        "                }\n"
        "                r_pipe = rsym;\n"
        "\n"
        "                if (t >= ln && t < ln + lr) {\n"
        "                    uint j = t - ln;\n"
        "                    int hd = prev_h_top;\n"
        "                    prev_h_top = h_top;\n"
        "                    int f = f_top;\n"
        "                    int cm = 0;\n"
        "                    GEN_ROW_STEP(h0, e0, q0, base_i + 0u);\n"
        "                    GEN_ROW_STEP(h1, e1, q1, base_i + 1u);\n"
        "                    GEN_ROW_STEP(h2, e2, q2, base_i + 2u);\n"
        "                    GEN_ROW_STEP(h3, e3, q3, base_i + 3u);\n"
        "                    GEN_ROW_STEP(h4, e4, q4, base_i + 4u);\n"
        "                    GEN_ROW_STEP(h5, e5, q5, base_i + 5u);\n"
        "                    GEN_ROW_STEP(h6, e6, q6, base_i + 6u);\n"
        "                    GEN_ROW_STEP(h7, e7, q7, base_i + 7u);\n"
        "                    f_bot = f;\n"
        "\n"
        "                    if (st + 1u < n_strips && ln == 31u) {\n"
        "                        my_strip[j] = int2(h7, f_bot);\n"
        "                    }\n"
        "                    if (!is_nw) {\n"
        "                        if (cm > best_h || (cm == best_h && cm > 0 && (j + 1u) < best_j)) {\n"
        "                            uint rr = 0u;\n"
        "                            if (h0==cm) rr=0u; else if (h1==cm) rr=1u;\n"
        "                            else if (h2==cm) rr=2u; else if (h3==cm) rr=3u;\n"
        "                            else if (h4==cm) rr=4u; else if (h5==cm) rr=5u;\n"
        "                            else if (h6==cm) rr=6u; else rr=7u;\n"
        "                            uint ci = base_i + rr + 1u;\n"
        "                            if (cm > best_h || (j + 1u) < best_j ||\n"
        "                                ((j + 1u) == best_j && ci < best_i)) {\n"
        "                                best_h = cm; best_j = j + 1u; best_i = ci;\n"
        "                            }\n"
        "                        }\n"
        "                    } else if (st == last_row_strip && ln == last_ln && j == lr - 1u) {\n"
        "                        if (last_r==0u) nw_final=h0; else if (last_r==1u) nw_final=h1;\n"
        "                        else if (last_r==2u) nw_final=h2; else if (last_r==3u) nw_final=h3;\n"
        "                        else if (last_r==4u) nw_final=h4; else if (last_r==5u) nw_final=h5;\n"
        "                        else if (last_r==6u) nw_final=h6; else nw_final=h7;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (st + 1u < n_strips) {\n"
        "                simdgroup_barrier(mem_flags::mem_device);\n"
        "            }\n"
        "        }\n"
        "\n"
        "        if (!is_nw) {\n"
        "            int gmax = simd_max(best_h);\n"
        "            uint jcand = (best_h == gmax && gmax > 0) ? best_j : 0xFFFFFFFFu;\n"
        "            uint jmin = simd_min(jcand);\n"
        "            uint icand = (best_h == gmax && gmax > 0 && best_j == jmin) ? best_i : 0xFFFFFFFFu;\n"
        "            uint imin = simd_min(icand);\n"
        "            if (ln == 0u) {\n"
        "                out[b].score = gmax;\n"
        "                out[b].query_end = (gmax > 0) ? imin : 0u;\n"
        "                out[b].ref_end = (gmax > 0) ? jmin : 0u;\n"
        "                out[b].pad = 0u;\n"
        "            }\n"
        "        } else {\n"
        "            int ans = simd_broadcast(nw_final, ushort(last_ln));\n"
        "            if (ln == 0u) {\n"
        "                out[b] = {ans, lq, lr, 0u};\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// Multi-Word 32-Bit Bit-Parallel Myers Edit Distance (Zero-Spill Regs)\n"
        "// -------------------------------------------------------------------\n"
        "\n"
        "#define MYERS_U32_STEP(pv, mv, qlv, qhv, w_idx) \\\n"
        "    do { \\\n"
        "        uint eq_ = ((qlv) ^ inv0) & ((qhv) ^ inv1); \\\n"
        "        uint Xv_ = eq_ | (mv); \\\n"
        "        uint Eqm_ = eq_ | mh_in; \\\n"
        "        uint Xh_ = (((Eqm_ & (pv)) + (pv)) ^ (pv)) | Eqm_; \\\n"
        "        uint Ph_ = (mv) | ~(Xh_ | (pv)); \\\n"
        "        uint Mh_ = (pv) & Xh_; \\\n"
        "        if ((w_idx) == last_w) { \\\n"
        "            score += ((Ph_ & top_mask) != 0u) ? 1u : 0u; \\\n"
        "            score -= ((Mh_ & top_mask) != 0u) ? 1u : 0u; \\\n"
        "        } \\\n"
        "        uint ph_o_ = Ph_ >> 31; \\\n"
        "        uint mh_o_ = Mh_ >> 31; \\\n"
        "        uint Phs_ = (Ph_ << 1) | ph_in; \\\n"
        "        uint Mhs_ = (Mh_ << 1) | mh_in; \\\n"
        "        (pv) = Mhs_ | ~(Xv_ | Phs_); \\\n"
        "        (mv) = Phs_ & Xv_; \\\n"
        "        ph_in = ph_o_; \\\n"
        "        mh_in = mh_o_; \\\n"
        "    } while (0)\n"
        "\n"
        "#define LOAD_MYERS_WORD(qlv, qhv, w_idx) \\\n"
        "    do { \\\n"
        "        uint b_i_ = (w_idx) * 32u; \\\n"
        "        if (b_i_ < lq) { \\\n"
        "            uint lim_ = min(32u, lq - b_i_); \\\n"
        "            uint lo_ = 0u, hi_ = 0u; \\\n"
        "            for (uint k_ = 0u; k_ < lim_; k_++) { \\\n"
        "                uint s_ = uint(q[b_i_ + k_]) & 3u; \\\n"
        "                lo_ |= (s_ & 1u) << k_; \\\n"
        "                hi_ |= ((s_ >> 1) & 1u) << k_; \\\n"
        "            } \\\n"
        "            (qlv) = lo_; (qhv) = hi_; \\\n"
        "        } \\\n"
        "    } while (0)\n"
        "\n"
        "#define DEFINE_MYERS_DNA(KNAME, NWORDS) \\\n"
        "kernel void KNAME( \\\n"
        "    constant MyersP &p [[buffer(0)]], \\\n"
        "    device const uchar *queries [[buffer(1)]], \\\n"
        "    device const uint *q_lens [[buffer(2)]], \\\n"
        "    device const uchar *refs [[buffer(3)]], \\\n"
        "    device const uint *r_lens [[buffer(4)]], \\\n"
        "    device MyersRes *out [[buffer(5)]], \\\n"
        "    uint gid [[thread_position_in_grid]]) \\\n"
        "{ \\\n"
        "    uint count = p.b_end - p.b_start; \\\n"
        "    if (gid >= count) return; \\\n"
        "    uint b = p.b_start + gid; \\\n"
        "    uint lq = p.has_qlens ? min(q_lens[b], p.query_len) : p.query_len; \\\n"
        "    uint lr = p.has_rlens ? min(r_lens[b], p.ref_len) : p.ref_len; \\\n"
        "    bool semi = (p.mode != 0u); \\\n"
        "    if (lq == 0u) { out[b] = {semi ? 0u : lr, semi ? 0u : lr}; return; } \\\n"
        "    if (lr == 0u) { out[b] = {lq, 0u}; return; } \\\n"
        "    device const uchar *q = queries + ulong(b) * p.q_stride; \\\n"
        "    device const uchar *r = refs + ulong(b) * p.r_stride; \\\n"
        "    uint ql0=0,ql1=0,ql2=0,ql3=0,ql4=0,ql5=0,ql6=0,ql7=0; \\\n"
        "    uint qh0=0,qh1=0,qh2=0,qh3=0,qh4=0,qh5=0,qh6=0,qh7=0; \\\n"
        "    uint ql8=0,ql9=0,ql10=0,ql11=0,ql12=0,ql13=0,ql14=0,ql15=0; \\\n"
        "    uint qh8=0,qh9=0,qh10=0,qh11=0,qh12=0,qh13=0,qh14=0,qh15=0; \\\n"
        "    LOAD_MYERS_WORD(ql0, qh0, 0u); \\\n"
        "    LOAD_MYERS_WORD(ql1, qh1, 1u); \\\n"
        "    LOAD_MYERS_WORD(ql2, qh2, 2u); \\\n"
        "    LOAD_MYERS_WORD(ql3, qh3, 3u); \\\n"
        "    if (NWORDS >= 8u) { \\\n"
        "        LOAD_MYERS_WORD(ql4, qh4, 4u); \\\n"
        "        LOAD_MYERS_WORD(ql5, qh5, 5u); \\\n"
        "        LOAD_MYERS_WORD(ql6, qh6, 6u); \\\n"
        "        LOAD_MYERS_WORD(ql7, qh7, 7u); \\\n"
        "    } \\\n"
        "    if (NWORDS >= 16u) { \\\n"
        "        LOAD_MYERS_WORD(ql8, qh8, 8u); \\\n"
        "        LOAD_MYERS_WORD(ql9, qh9, 9u); \\\n"
        "        LOAD_MYERS_WORD(ql10, qh10, 10u); \\\n"
        "        LOAD_MYERS_WORD(ql11, qh11, 11u); \\\n"
        "        LOAD_MYERS_WORD(ql12, qh12, 12u); \\\n"
        "        LOAD_MYERS_WORD(ql13, qh13, 13u); \\\n"
        "        LOAD_MYERS_WORD(ql14, qh14, 14u); \\\n"
        "        LOAD_MYERS_WORD(ql15, qh15, 15u); \\\n"
        "    } \\\n"
        "    uint pv0=~0u,pv1=~0u,pv2=~0u,pv3=~0u,pv4=~0u,pv5=~0u,pv6=~0u,pv7=~0u; \\\n"
        "    uint mv0=0u,mv1=0u,mv2=0u,mv3=0u,mv4=0u,mv5=0u,mv6=0u,mv7=0u; \\\n"
        "    uint pv8=~0u,pv9=~0u,pv10=~0u,pv11=~0u,pv12=~0u,pv13=~0u,pv14=~0u,pv15=~0u; \\\n"
        "    uint mv8=0u,mv9=0u,mv10=0u,mv11=0u,mv12=0u,mv13=0u,mv14=0u,mv15=0u; \\\n"
        "    uint last_w = (lq - 1u) >> 5; \\\n"
        "    uint top_mask = 1u << ((lq - 1u) & 31u); \\\n"
        "    uint init_ph = semi ? 0u : 1u; \\\n"
        "    uint score = lq, best = lq, best_end = 0u; \\\n"
        "    for (uint j = 0u; j < lr; j++) { \\\n"
        "        uint c = uint(r[j]) & 3u; \\\n"
        "        uint inv0 = (c & 1u) ? 0u : ~0u; \\\n"
        "        uint inv1 = (c & 2u) ? 0u : ~0u; \\\n"
        "        uint ph_in = init_ph, mh_in = 0u; \\\n"
        "        MYERS_U32_STEP(pv0, mv0, ql0, qh0, 0u); \\\n"
        "        if (last_w >= 1u) MYERS_U32_STEP(pv1, mv1, ql1, qh1, 1u); \\\n"
        "        if (last_w >= 2u) MYERS_U32_STEP(pv2, mv2, ql2, qh2, 2u); \\\n"
        "        if (last_w >= 3u) MYERS_U32_STEP(pv3, mv3, ql3, qh3, 3u); \\\n"
        "        if (NWORDS >= 8u) { \\\n"
        "            if (last_w >= 4u) MYERS_U32_STEP(pv4, mv4, ql4, qh4, 4u); \\\n"
        "            if (last_w >= 5u) MYERS_U32_STEP(pv5, mv5, ql5, qh5, 5u); \\\n"
        "            if (last_w >= 6u) MYERS_U32_STEP(pv6, mv6, ql6, qh6, 6u); \\\n"
        "            if (last_w >= 7u) MYERS_U32_STEP(pv7, mv7, ql7, qh7, 7u); \\\n"
        "        } \\\n"
        "        if (NWORDS >= 16u) { \\\n"
        "            if (last_w >= 8u) MYERS_U32_STEP(pv8, mv8, ql8, qh8, 8u); \\\n"
        "            if (last_w >= 9u) MYERS_U32_STEP(pv9, mv9, ql9, qh9, 9u); \\\n"
        "            if (last_w >= 10u) MYERS_U32_STEP(pv10, mv10, ql10, qh10, 10u); \\\n"
        "            if (last_w >= 11u) MYERS_U32_STEP(pv11, mv11, ql11, qh11, 11u); \\\n"
        "            if (last_w >= 12u) MYERS_U32_STEP(pv12, mv12, ql12, qh12, 12u); \\\n"
        "            if (last_w >= 13u) MYERS_U32_STEP(pv13, mv13, ql13, qh13, 13u); \\\n"
        "            if (last_w >= 14u) MYERS_U32_STEP(pv14, mv14, ql14, qh14, 14u); \\\n"
        "            if (last_w >= 15u) MYERS_U32_STEP(pv15, mv15, ql15, qh15, 15u); \\\n"
        "        } \\\n"
        "        if (semi && score < best) { best = score; best_end = j + 1u; } \\\n"
        "    } \\\n"
        "    out[b] = {semi ? best : score, semi ? best_end : lr}; \\\n"
        "}\n"
        "\n"
        "DEFINE_MYERS_DNA(bio_myers_dna_w4, 4u)\n"
        "DEFINE_MYERS_DNA(bio_myers_dna_w8, 8u)\n"
        "DEFINE_MYERS_DNA(bio_myers_dna_w16, 16u)\n"
        "\n"
        "// General arbitrary-length & arbitrary-alphabet (<= 256) multi-word\n"
        "// 8-bitplane Myers edit distance.\n"
        "kernel void bio_myers_gen(\n"
        "    constant MyersP &p [[buffer(0)]],\n"
        "    device const uchar *queries [[buffer(1)]],\n"
        "    device const uint *q_lens [[buffer(2)]],\n"
        "    device const uchar *refs [[buffer(3)]],\n"
        "    device const uint *r_lens [[buffer(4)]],\n"
        "    device uint *scratch [[buffer(5)]],\n"
        "    device MyersRes *out [[buffer(6)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    uint count = p.b_end - p.b_start;\n"
        "    if (gid >= p.grid_threads) return;\n"
        "    uint Wmax = p.words32;\n"
        "    uint stride_u = Wmax * 10u; // pv, mv, and 8 bitplanes\n"
        "    device uint *ws = scratch + ulong(gid) * ulong(stride_u);\n"
        "    device uint *pv = ws;\n"
        "    device uint *mv = ws + Wmax;\n"
        "    device uint *qb = ws + 2u * Wmax;\n"
        "    uint eff_alpha = (p.alpha == 0u) ? 256u : p.alpha;\n"
        "    bool semi = (p.mode != 0u);\n"
        "    uint init_ph = semi ? 0u : 1u;\n"
        "\n"
        "    for (uint rel = gid; rel < count; rel += p.grid_threads) {\n"
        "        uint b = p.b_start + rel;\n"
        "        uint lq = p.has_qlens ? min(q_lens[b], p.query_len) : p.query_len;\n"
        "        uint lr = p.has_rlens ? min(r_lens[b], p.ref_len) : p.ref_len;\n"
        "        if (lq == 0u) { out[b] = {semi ? 0u : lr, semi ? 0u : lr}; continue; }\n"
        "        if (lr == 0u) { out[b] = {lq, 0u}; continue; }\n"
        "        uint W = (lq + 31u) >> 5;\n"
        "        uint top_mask = 1u << ((lq - 1u) & 31u);\n"
        "        device const uchar *q = queries + ulong(b) * p.q_stride;\n"
        "        device const uchar *r = refs + ulong(b) * p.r_stride;\n"
        "        for (uint w = 0u; w < W; w++) {\n"
        "            pv[w] = ~0u; mv[w] = 0u;\n"
        "            for (uint bp = 0u; bp < 8u; bp++) qb[bp * Wmax + w] = 0u;\n"
        "        }\n"
        "        for (uint i = 0u; i < lq; i++) {\n"
        "            uint c = uint(q[i]);\n"
        "            uint w = i >> 5;\n"
        "            uint bit = 1u << (i & 31u);\n"
        "            for (uint bp = 0u; bp < 8u; bp++) {\n"
        "                if ((c >> bp) & 1u) qb[bp * Wmax + w] |= bit;\n"
        "            }\n"
        "        }\n"
        "        uint score = lq, best = lq, best_end = 0u;\n"
        "        for (uint j = 0u; j < lr; j++) {\n"
        "            uint c = uint(r[j]);\n"
        "            bool valid_r = (c < eff_alpha);\n"
        "            uint ph_in = init_ph, mh_in = 0u;\n"
        "            for (uint w = 0u; w < W; w++) {\n"
        "                uint eq = 0u;\n"
        "                if (valid_r) {\n"
        "                    eq = ~0u;\n"
        "                    for (uint bp = 0u; bp < 8u; bp++) {\n"
        "                        uint plane = qb[bp * Wmax + w];\n"
        "                        eq &= (((c >> bp) & 1u) ? plane : ~plane);\n"
        "                    }\n"
        "                    // Clear bits where q[i] >= eff_alpha if needed.\n"
        "                    if (eff_alpha < 256u) {\n"
        "                        uint base_q = w * 32u;\n"
        "                        uint lim = min(32u, lq - base_q);\n"
        "                        for (uint t = 0u; t < lim; t++) {\n"
        "                            if (uint(q[base_q + t]) >= eff_alpha) eq &= ~(1u << t);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                uint pvw = pv[w], mvw = mv[w];\n"
        "                uint Xv = eq | mvw;\n"
        "                uint Eqm = eq | mh_in;\n"
        "                uint Xh = (((Eqm & pvw) + pvw) ^ pvw) | Eqm;\n"
        "                uint Ph = mvw | ~(Xh | pvw);\n"
        "                uint Mh = pvw & Xh;\n"
        "                if (w == W - 1u) {\n"
        "                    if (Ph & top_mask) score++;\n"
        "                    else if (Mh & top_mask) score--;\n"
        "                }\n"
        "                uint ph_o = Ph >> 31, mh_o = Mh >> 31;\n"
        "                uint Phs = (Ph << 1) | ph_in;\n"
        "                uint Mhs = (Mh << 1) | mh_in;\n"
        "                pv[w] = Mhs | ~(Xv | Phs);\n"
        "                mv[w] = Phs & Xv;\n"
        "                ph_in = ph_o; mh_in = mh_o;\n"
        "            }\n"
        "            if (semi && score < best) { best = score; best_end = j + 1u; }\n"
        "        }\n"
        "        out[b] = {semi ? best : score, semi ? best_end : lr};\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Library 2: Minimizers, Parallel Open-Addressing K-Mers, & FM-Index
// ---------------------------------------------------------------------------

static NSString *bio_kmer_fm_metal_source(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "struct MinP {\n"
        "    uint n_bases, w, k, out_cap;\n"
        "    uint w_start, w_end, pos_start, pos_end;\n"
        "    uint num_words, num_tiles, num_chunks, pad0;\n"
        "};\n"
        "\n"
        "struct Minimizer {\n"
        "    ulong hash;\n"
        "    uint pos;\n"
        "    uint strand;\n"
        "};\n"
        "\n"
        "struct KmerP {\n"
        "    uint n_bases, k, out_cap, k_start;\n"
        "    uint k_end, ht_cap, num_tiles, num_chunks;\n"
        "    uint sort_n, sort_shift, sort_tiles, sort_chunks;\n"
        "    uint sort_tpc, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct FmP {\n"
        "    uint r_start, r_end, read_len, read_stride;\n"
        "    uint ref_len, has_rlens, pad0, pad1;\n"
        "};\n"
        "\n"
        "struct FmHeader {\n"
        "    uint ref_len, primary_idx, num_blocks, pad;\n"
        "    uint c0, c1, c2, c3;\n"
        "};\n"
        "\n"
        "struct FmBlock {\n"
        "    uint occ0, occ1, occ2, occ3;\n"
        "    uint b0_lo, b0_hi, b1_lo, b1_hi;\n"
        "};\n"
        "\n"
        "struct FmInterval {\n"
        "    uint sp, ep;\n"
        "};\n"
        "\n"
        "constant uint EMPTY_KEY32 = 0xFFFFFFFFu;\n"
        "constant ulong INVALID_HASH = 0xFFFFFFFFFFFFFFFFull;\n"
        "\n"
        "static inline uint decode_dna(uchar ch)\n"
        "{\n"
        "    uchar u = ch & 0xDFu; // uppercase ASCII\n"
        "    if (u == 'A') return 0u;\n"
        "    if (u == 'C') return 1u;\n"
        "    if (u == 'G') return 2u;\n"
        "    if (u == 'T') return 3u;\n"
        "    return 4u;\n"
        "}\n"
        "\n"
        "static inline ulong kmer_hash63(ulong canon)\n"
        "{\n"
        "    ulong z = canon + 0x9e3779b97f4a7c15ull;\n"
        "    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;\n"
        "    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;\n"
        "    z = z ^ (z >> 31);\n"
        "    return z & 0x7FFFFFFFFFFFFFFFull;\n"
        "}\n"
        "\n"
        "static inline uint hash_u32(uint x)\n"
        "{\n"
        "    x ^= x >> 16;\n"
        "    x *= 0x85ebca6bu;\n"
        "    x ^= x >> 13;\n"
        "    x *= 0xc2b2ae35u;\n"
        "    x ^= x >> 16;\n"
        "    return x;\n"
        "}\n"
        "\n"
        "// ---- Shared Utility Kernels ----\n"
        "\n"
        "kernel void bio_zero_u32(\n"
        "    constant uint &n_words [[buffer(0)]],\n"
        "    device uint *buf [[buffer(1)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid < n_words) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void bio_scan_chunks_u32(\n"
        "    constant uint2 &dims [[buffer(0)]], // (num_tiles, num_chunks)\n"
        "    device uint *tile_cnt [[buffer(1)]],\n"
        "    device uint *chunk_sum [[buffer(2)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint idx = tgid * 256u + lid;\n"
        "    uint v = (idx < dims.x) ? tile_cnt[idx] : 0u;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint pre = simd_prefix_exclusive_sum(v);\n"
        "    threadgroup uint s_sg[8];\n"
        "    if (ln == 31u) s_sg[sg] = pre + v;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "        uint xp = simd_prefix_exclusive_sum(x);\n"
        "        if (ln < 8u) s_sg[ln] = xp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint outv = s_sg[sg] + pre;\n"
        "    if (idx < dims.x) tile_cnt[idx] = outv;\n"
        "    if (lid == 255u && tgid < dims.y) chunk_sum[tgid] = outv + v;\n"
        "}\n"
        "\n"
        "kernel void bio_scan_global_u32(\n"
        "    constant uint &num_chunks [[buffer(0)]],\n"
        "    device uint *chunk_sum [[buffer(1)]],\n"
        "    device uint *total_out [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    threadgroup uint s_sg[8];\n"
        "    uint run = 0u;\n"
        "    for (uint base = 0u; base < num_chunks; base += 256u) {\n"
        "        uint idx = base + lid;\n"
        "        uint v = (idx < num_chunks) ? chunk_sum[idx] : 0u;\n"
        "        uint pre = simd_prefix_exclusive_sum(v);\n"
        "        if (ln == 31u) s_sg[sg] = pre + v;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) s_sg[ln] = xp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (idx < num_chunks) chunk_sum[idx] = run + s_sg[sg] + pre;\n"
        "        threadgroup uint g_tot;\n"
        "        if (lid == 255u) g_tot = s_sg[7] + pre + v;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        run += g_tot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (lid == 0u) total_out[0] = run;\n"
        "}\n"
        "\n"
        "// ---- (w, k)-Minimizer Extraction (1-bit exact mark -> popcount -> scatter) ----\n"
        "\n"
        "kernel void bio_min_mark_fast(\n"
        "    constant MinP &p [[buffer(0)]],\n"
        "    device const uchar *seq [[buffer(1)]],\n"
        "    device atomic_uint *is_min [[buffer(2)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint tile_w0 = p.w_start + tgid * 1024u;\n"
        "    if (tile_w0 >= p.w_end) return;\n"
        "    uint tile_w1 = min(tile_w0 + 1024u, p.w_end);\n"
        "    uint n_win = tile_w1 - tile_w0;\n"
        "    uint has_halo = (tile_w0 > 0u) ? 1u : 0u;\n"
        "    uint base_pos = tile_w0 - has_halo;\n"
        "    uint n_kmers = n_win + has_halo + p.w - 1u;\n"
        "    uint n_seq = n_kmers + p.k - 1u;\n"
        "\n"
        "    // Stage seq[base_pos .. base_pos + n_seq) into TG RAM (<= 1.2 KiB).\n"
        "    threadgroup uchar tg_seq[1152];\n"
        "    threadgroup ulong tg_h[1096]; // <= 8.8 KiB\n"
        "    threadgroup atomic_uint tg_bits[36];\n"
        "    for (uint i = lid; i < n_seq; i += 256u) {\n"
        "        tg_seq[i] = seq[base_pos + i];\n"
        "    }\n"
        "    if (lid < 36u) atomic_store_explicit(&tg_bits[lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Each thread computes up to 5 consecutive rolling k-mer hashes.\n"
        "    uint k = p.k;\n"
        "    ulong kmask = (1ull << (2u * k)) - 1ull;\n"
        "    uint rc_sh = 2u * (k - 1u);\n"
        "    uint per_t = (n_kmers + 255u) >> 8;\n"
        "    uint ks0 = lid * per_t;\n"
        "    uint ks1 = min(ks0 + per_t, n_kmers);\n"
        "    if (ks0 < ks1) {\n"
        "        ulong fwd = 0ull, rev = 0ull;\n"
        "        uint valid = 0u;\n"
        "        for (uint i = ks0; i < ks0 + k - 1u; i++) {\n"
        "            uint b = decode_dna(tg_seq[i]);\n"
        "            if (b < 4u) {\n"
        "                fwd = ((fwd << 2) | ulong(b)) & kmask;\n"
        "                rev = (rev >> 2) | (ulong(b ^ 3u) << rc_sh);\n"
        "                valid++;\n"
        "            } else { fwd = rev = 0ull; valid = 0u; }\n"
        "        }\n"
        "        for (uint kp = ks0; kp < ks1; kp++) {\n"
        "            uint b = decode_dna(tg_seq[kp + k - 1u]);\n"
        "            ulong h = INVALID_HASH;\n"
        "            if (b < 4u) {\n"
        "                fwd = ((fwd << 2) | ulong(b)) & kmask;\n"
        "                rev = (rev >> 2) | (ulong(b ^ 3u) << rc_sh);\n"
        "                valid++;\n"
        "                if (valid >= k) {\n"
        "                    ulong canon = (fwd <= rev) ? fwd : rev;\n"
        "                    h = kmer_hash63(canon);\n"
        "                }\n"
        "            } else { fwd = rev = 0ull; valid = 0u; }\n"
        "            tg_h[kp] = h;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Each thread evaluates 4 consecutive windows with shared interior min.\n"
        "    uint loc0 = lid * 4u;\n"
        "    if (loc0 < n_win) {\n"
        "        uint loc_end = min(loc0 + 4u, n_win);\n"
        "        uint w = p.w;\n"
        "        uint prev_pos = 0xFFFFFFFFu;\n"
        "        if (loc0 > 0u || has_halo != 0u) {\n"
        "            uint pw = (loc0 + has_halo) - 1u;\n"
        "            ulong mh = INVALID_HASH;\n"
        "            uint mp = 0xFFFFFFFFu;\n"
        "            for (uint d = 0u; d < w; d++) {\n"
        "                ulong ch = tg_h[pw + d];\n"
        "                if (ch < mh) { mh = ch; mp = pw + d; }\n"
        "            }\n"
        "            prev_pos = mp;\n"
        "        }\n"
        "        uint tg_w0 = (tile_w0 - p.pos_start) >> 5;\n"
        "        if (w >= 5u && loc_end == loc0 + 4u) {\n"
        "            uint b0 = loc0 + has_halo;\n"
        "            ulong mid_h = INVALID_HASH;\n"
        "            uint mid_p = 0xFFFFFFFFu;\n"
        "            for (uint i = b0 + 3u; i < b0 + w; i++) {\n"
        "                ulong ch = tg_h[i];\n"
        "                if (ch < mid_h) { mid_h = ch; mid_p = i; }\n"
        "            }\n"
        "            ulong ha = tg_h[b0], hb = tg_h[b0+1u], hc = tg_h[b0+2u];\n"
        "            ulong hd = tg_h[b0+w], he = tg_h[b0+w+1u], hf = tg_h[b0+w+2u];\n"
        "            for (uint s = 0u; s < 4u; s++) {\n"
        "                ulong mh = INVALID_HASH;\n"
        "                uint mp = 0xFFFFFFFFu;\n"
        "                if (s == 0u) {\n"
        "                    if (ha < mh) { mh = ha; mp = b0; }\n"
        "                    if (hb < mh) { mh = hb; mp = b0+1u; }\n"
        "                    if (hc < mh) { mh = hc; mp = b0+2u; }\n"
        "                    if (mid_h < mh) { mh = mid_h; mp = mid_p; }\n"
        "                } else if (s == 1u) {\n"
        "                    if (hb < mh) { mh = hb; mp = b0+1u; }\n"
        "                    if (hc < mh) { mh = hc; mp = b0+2u; }\n"
        "                    if (mid_h < mh) { mh = mid_h; mp = mid_p; }\n"
        "                    if (hd < mh) { mh = hd; mp = b0+w; }\n"
        "                } else if (s == 2u) {\n"
        "                    if (hc < mh) { mh = hc; mp = b0+2u; }\n"
        "                    if (mid_h < mh) { mh = mid_h; mp = mid_p; }\n"
        "                    if (hd < mh) { mh = hd; mp = b0+w; }\n"
        "                    if (he < mh) { mh = he; mp = b0+w+1u; }\n"
        "                } else {\n"
        "                    if (mid_h < mh) { mh = mid_h; mp = mid_p; }\n"
        "                    if (hd < mh) { mh = hd; mp = b0+w; }\n"
        "                    if (he < mh) { mh = he; mp = b0+w+1u; }\n"
        "                    if (hf < mh) { mh = hf; mp = b0+w+2u; }\n"
        "                }\n"
        "                if (mp != 0xFFFFFFFFu && mp != prev_pos) {\n"
        "                    uint rel_p = (base_pos + mp) - p.pos_start;\n"
        "                    uint gw = rel_p >> 5;\n"
        "                    atomic_fetch_or_explicit(&tg_bits[gw - tg_w0], 1u << (rel_p & 31u), memory_order_relaxed);\n"
        "                }\n"
        "                prev_pos = mp;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint loc = loc0; loc < loc_end; loc++) {\n"
        "                uint bw = loc + has_halo;\n"
        "                ulong mh = INVALID_HASH;\n"
        "                uint mp = 0xFFFFFFFFu;\n"
        "                for (uint d = 0u; d < w; d++) {\n"
        "                    ulong ch = tg_h[bw + d];\n"
        "                    if (ch < mh) { mh = ch; mp = bw + d; }\n"
        "                }\n"
        "                if (mp != 0xFFFFFFFFu && mp != prev_pos) {\n"
        "                    uint rel_p = (base_pos + mp) - p.pos_start;\n"
        "                    uint gw = rel_p >> 5;\n"
        "                    atomic_fetch_or_explicit(&tg_bits[gw - tg_w0], 1u << (rel_p & 31u), memory_order_relaxed);\n"
        "                }\n"
        "                prev_pos = mp;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint tg_w0 = (tile_w0 - p.pos_start) >> 5;\n"
        "    if (lid < 36u) {\n"
        "        uint bits = atomic_load_explicit(&tg_bits[lid], memory_order_relaxed);\n"
        "        if (bits != 0u && tg_w0 + lid < p.num_words) {\n"
        "            atomic_fetch_or_explicit(&is_min[tg_w0 + lid], bits, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// General w > 64 minimizer marker (1 thread per window).\n"
        "kernel void bio_min_mark_gen(\n"
        "    constant MinP &p [[buffer(0)]],\n"
        "    device const uchar *seq [[buffer(1)]],\n"
        "    device atomic_uint *is_min [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    uint win = p.w_start + gid;\n"
        "    if (win >= p.w_end) return;\n"
        "    uint k = p.k, w = p.w;\n"
        "    ulong kmask = (1ull << (2u * k)) - 1ull;\n"
        "    uint rc_sh = 2u * (k - 1u);\n"
        "    uint start_p = (win > 0u) ? (win - 1u) : 0u;\n"
        "    uint end_kp = win + w - 1u;\n"
        "    ulong fwd = 0ull, rev = 0ull;\n"
        "    uint valid = 0u;\n"
        "    for (uint i = start_p; i < start_p + k - 1u; i++) {\n"
        "        uint b = decode_dna(seq[i]);\n"
        "        if (b < 4u) {\n"
        "            fwd = ((fwd << 2) | ulong(b)) & kmask;\n"
        "            rev = (rev >> 2) | (ulong(b ^ 3u) << rc_sh);\n"
        "            valid++;\n"
        "        } else { fwd = rev = 0ull; valid = 0u; }\n"
        "    }\n"
        "    ulong prev_mh = INVALID_HASH, cur_mh = INVALID_HASH;\n"
        "    uint prev_mp = 0xFFFFFFFFu, cur_mp = 0xFFFFFFFFu;\n"
        "    for (uint kp = start_p; kp <= end_kp; kp++) {\n"
        "        uint b = decode_dna(seq[kp + k - 1u]);\n"
        "        ulong h = INVALID_HASH;\n"
        "        if (b < 4u) {\n"
        "            fwd = ((fwd << 2) | ulong(b)) & kmask;\n"
        "            rev = (rev >> 2) | (ulong(b ^ 3u) << rc_sh);\n"
        "            valid++;\n"
        "            if (valid >= k) h = kmer_hash63((fwd <= rev) ? fwd : rev);\n"
        "        } else { fwd = rev = 0ull; valid = 0u; }\n"
        "        if (win > 0u && kp < win + w - 1u) {\n"
        "            if (h < prev_mh) { prev_mh = h; prev_mp = kp; }\n"
        "        }\n"
        "        if (kp >= win) {\n"
        "            if (h < cur_mh) { cur_mh = h; cur_mp = kp; }\n"
        "        }\n"
        "    }\n"
        "    if (cur_mp != 0xFFFFFFFFu && cur_mp != prev_mp) {\n"
        "        uint rel = cur_mp - p.pos_start;\n"
        "        atomic_fetch_or_explicit(&is_min[rel >> 5], 1u << (rel & 31u), memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bio_min_tile_pop(\n"
        "    constant MinP &p [[buffer(0)]],\n"
        "    device const uint *is_min [[buffer(1)]],\n"
        "    device uint *tile_cnt [[buffer(2)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint w_base = tgid * 128u;\n"
        "    uint c = (lid < 128u && w_base + lid < p.num_words) ? popcount(is_min[w_base + lid]) : 0u;\n"
        "    uint s = simd_sum(c);\n"
        "    threadgroup uint sg_s[4];\n"
        "    if ((lid & 31u) == 0u && (lid >> 5) < 4u) sg_s[lid >> 5] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u && tgid < p.num_tiles) {\n"
        "        tile_cnt[tgid] = sg_s[0] + sg_s[1] + sg_s[2] + sg_s[3];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bio_min_scatter(\n"
        "    constant MinP &p [[buffer(0)]],\n"
        "    device const uchar *seq [[buffer(1)]],\n"
        "    device const uint *is_min [[buffer(2)]],\n"
        "    device const uint *tile_off [[buffer(3)]],\n"
        "    device const uint *chunk_off [[buffer(4)]],\n"
        "    device const uint *total_in [[buffer(5)]],\n"
        "    device Minimizer *out [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    if (tgid >= p.num_tiles) return;\n"
        "    uint base_out = chunk_off[tgid >> 8] + tile_off[tgid];\n"
        "    uint next_out = (tgid + 1u < p.num_tiles)\n"
        "                        ? (chunk_off[(tgid + 1u) >> 8] + tile_off[tgid + 1u])\n"
        "                        : total_in[0];\n"
        "    if (base_out == next_out || base_out >= p.out_cap) return;\n"
        "\n"
        "    uint rel_tile = tgid * 4096u;\n"
        "    uint total_pos = p.pos_end - p.pos_start;\n"
        "    uint lim_pos = min(4096u, total_pos - rel_tile);\n"
        "    uint k = p.k;\n"
        "    threadgroup uchar tg_seq[4128];\n"
        "    uint n_seq = lim_pos + k - 1u;\n"
        "    for (uint i = lid; i < n_seq; i += 256u) {\n"
        "        tg_seq[i] = seq[p.pos_start + rel_tile + i];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    threadgroup uint s_sg[9];\n"
        "    for (uint sub = 0u; sub < 16u && base_out < p.out_cap; sub++) {\n"
        "        uint loc = sub * 256u + lid;\n"
        "        uint rel = rel_tile + loc;\n"
        "        bool ok = false;\n"
        "        if (loc < lim_pos) {\n"
        "            uint w = is_min[rel >> 5];\n"
        "            ok = ((w >> (rel & 31u)) & 1u) != 0u;\n"
        "        }\n"
        "        uint vote = uint(simd_vote::vote_t(simd_ballot(ok)));\n"
        "        if (ln == 0u) s_sg[sg] = popcount(vote);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) s_sg[ln] = xp;\n"
        "            if (ln == 7u) s_sg[8] = xp + x;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint wtot = s_sg[8];\n"
        "        if (ok) {\n"
        "            uint before = (ln == 0u) ? 0u : ((1u << ln) - 1u);\n"
        "            uint dst = base_out + s_sg[sg] + popcount(vote & before);\n"
        "            if (dst < p.out_cap) {\n"
        "                ulong fwd = 0ull, rev = 0ull;\n"
        "                uint rc_sh = 2u * (k - 1u);\n"
        "                for (uint d = 0u; d < k; d++) {\n"
        "                    uint b = decode_dna(tg_seq[loc + d]);\n"
        "                    fwd = (fwd << 2) | ulong(b);\n"
        "                    rev = (rev >> 2) | (ulong(b ^ 3u) << rc_sh);\n"
        "                }\n"
        "                uint strand = (fwd <= rev) ? 0u : 1u;\n"
        "                ulong canon = (strand == 0u) ? fwd : rev;\n"
        "                out[dst] = {kmer_hash63(canon), p.pos_start + rel, strand};\n"
        "            }\n"
        "        }\n"
        "        base_out += wtot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Parallel Open-Addressing K-Mer Counting (k <= 15) ----\n"
        "\n"
        "kernel void bio_kmer_ht_init(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device uint *ht_k [[buffer(1)]],\n"
        "    device uint *ht_c [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    if (gid < p.ht_cap) {\n"
        "        ht_k[gid] = EMPTY_KEY32;\n"
        "        ht_c[gid] = 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bio_kmer_ht_insert_u32(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device const uchar *seq [[buffer(1)]],\n"
        "    device atomic_uint *ht_k [[buffer(2)]],\n"
        "    device atomic_uint *ht_c [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    uint kp = p.k_start + gid;\n"
        "    if (kp >= p.k_end) return;\n"
        "    uint k = p.k;\n"
        "    uint fwd = 0u, rev = 0u;\n"
        "    uint rc_sh = 2u * (k - 1u);\n"
        "    for (uint d = 0u; d < k; d++) {\n"
        "        uint b = decode_dna(seq[kp + d]);\n"
        "        if (b >= 4u) return;\n"
        "        fwd = (fwd << 2) | b;\n"
        "        rev = (rev >> 2) | ((b ^ 3u) << rc_sh);\n"
        "    }\n"
        "    uint canon = (fwd <= rev) ? fwd : rev;\n"
        "    uint mask = p.ht_cap - 1u;\n"
        "    uint s = hash_u32(canon) & mask;\n"
        "    for (uint step = 0u; step < p.ht_cap; step++) {\n"
        "        uint cur = atomic_load_explicit(&ht_k[s], memory_order_relaxed);\n"
        "        if (cur == canon) {\n"
        "            atomic_fetch_add_explicit(&ht_c[s], 1u, memory_order_relaxed);\n"
        "            return;\n"
        "        }\n"
        "        if (cur == EMPTY_KEY32) {\n"
        "            uint exp = EMPTY_KEY32;\n"
        "            bool won = false;\n"
        "            // Retry on spurious weak-CAS failure while slot stays EMPTY.\n"
        "            do {\n"
        "                if (atomic_compare_exchange_weak_explicit(\n"
        "                        &ht_k[s], &exp, canon, memory_order_relaxed,\n"
        "                        memory_order_relaxed)) {\n"
        "                    won = true;\n"
        "                    break;\n"
        "                }\n"
        "            } while (exp == EMPTY_KEY32);\n"
        "            if (won || exp == canon) {\n"
        "                atomic_fetch_add_explicit(&ht_c[s], 1u, memory_order_relaxed);\n"
        "                return;\n"
        "            }\n"
        "        }\n"
        "        s = (s + 1u) & mask;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bio_kmer_ht_count(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device const uint *ht_k [[buffer(1)]],\n"
        "    device uint *tile_cnt [[buffer(2)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint base = tgid * 4096u;\n"
        "    uint loc = 0u;\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint idx = base + w * 256u + lid;\n"
        "        if (idx < p.ht_cap && ht_k[idx] != EMPTY_KEY32) loc++;\n"
        "    }\n"
        "    uint s = simd_sum(loc);\n"
        "    threadgroup uint sg_s[8];\n"
        "    if ((lid & 31u) == 0u) sg_s[lid >> 5] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u && tgid < p.num_tiles) {\n"
        "        tile_cnt[tgid] = sg_s[0]+sg_s[1]+sg_s[2]+sg_s[3]+sg_s[4]+sg_s[5]+sg_s[6]+sg_s[7];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bio_kmer_ht_compact(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device const uint *ht_k [[buffer(1)]],\n"
        "    device const uint *ht_c [[buffer(2)]],\n"
        "    device const uint *tile_off [[buffer(3)]],\n"
        "    device const uint *chunk_off [[buffer(4)]],\n"
        "    device const uint *total_in [[buffer(5)]],\n"
        "    device ulong *dst_k [[buffer(6)]],\n"
        "    device uint *dst_c [[buffer(7)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    if (tgid >= p.num_tiles) return;\n"
        "    uint base_out = chunk_off[tgid >> 8] + tile_off[tgid];\n"
        "    uint next_out = (tgid + 1u < p.num_tiles)\n"
        "                        ? (chunk_off[(tgid + 1u) >> 8] + tile_off[tgid + 1u])\n"
        "                        : total_in[0];\n"
        "    if (base_out == next_out) return;\n"
        "    uint base = tgid * 4096u;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    threadgroup uint s_sg[9];\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint idx = base + w * 256u + lid;\n"
        "        bool ok = (idx < p.ht_cap && ht_k[idx] != EMPTY_KEY32);\n"
        "        uint vote = uint(simd_vote::vote_t(simd_ballot(ok)));\n"
        "        if (ln == 0u) s_sg[sg] = popcount(vote);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) s_sg[ln] = xp;\n"
        "            if (ln == 7u) s_sg[8] = xp + x;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint wtot = s_sg[8];\n"
        "        if (ok) {\n"
        "            uint before = (ln == 0u) ? 0u : ((1u << ln) - 1u);\n"
        "            uint dst = base_out + s_sg[sg] + popcount(vote & before);\n"
        "            dst_k[dst] = ulong(ht_k[idx]);\n"
        "            dst_c[dst] = ht_c[idx];\n"
        "        }\n"
        "        base_out += wtot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- General 64-bit K-Mer Extraction + 8-Bit LSD Radix Sort + RLE ----\n"
        "\n"
        "kernel void bio_kmer_valid_count(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device const uchar *seq [[buffer(1)]],\n"
        "    device uint *tile_cnt [[buffer(2)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint total_k = p.k_end - p.k_start;\n"
        "    uint base = tgid * 4096u;\n"
        "    uint k = p.k;\n"
        "    uint loc = 0u;\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint rel = base + w * 256u + lid;\n"
        "        if (rel < total_k) {\n"
        "            uint kp = p.k_start + rel;\n"
        "            bool ok = true;\n"
        "            for (uint d = 0u; d < k; d++) {\n"
        "                if (decode_dna(seq[kp + d]) >= 4u) { ok = false; break; }\n"
        "            }\n"
        "            if (ok) loc++;\n"
        "        }\n"
        "    }\n"
        "    uint s = simd_sum(loc);\n"
        "    threadgroup uint sg_s[8];\n"
        "    if ((lid & 31u) == 0u) sg_s[lid >> 5] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u && tgid < p.num_tiles) {\n"
        "        tile_cnt[tgid] = sg_s[0]+sg_s[1]+sg_s[2]+sg_s[3]+sg_s[4]+sg_s[5]+sg_s[6]+sg_s[7];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bio_kmer_valid_extract(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device const uchar *seq [[buffer(1)]],\n"
        "    device const uint *tile_off [[buffer(2)]],\n"
        "    device const uint *chunk_off [[buffer(3)]],\n"
        "    device const uint *total_in [[buffer(4)]],\n"
        "    device ulong *dst_k [[buffer(5)]],\n"
        "    device uint *dst_c [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    if (tgid >= p.num_tiles) return;\n"
        "    uint base_out = chunk_off[tgid >> 8] + tile_off[tgid];\n"
        "    uint next_out = (tgid + 1u < p.num_tiles)\n"
        "                        ? (chunk_off[(tgid + 1u) >> 8] + tile_off[tgid + 1u])\n"
        "                        : total_in[0];\n"
        "    if (base_out == next_out) return;\n"
        "    uint total_k = p.k_end - p.k_start;\n"
        "    uint base = tgid * 4096u;\n"
        "    uint k = p.k;\n"
        "    uint rc_sh = 2u * (k - 1u);\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    threadgroup uint s_sg[9];\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint rel = base + w * 256u + lid;\n"
        "        bool ok = false;\n"
        "        ulong canon = 0ull;\n"
        "        if (rel < total_k) {\n"
        "            uint kp = p.k_start + rel;\n"
        "            ulong fwd = 0ull, rev = 0ull;\n"
        "            ok = true;\n"
        "            for (uint d = 0u; d < k; d++) {\n"
        "                uint b = decode_dna(seq[kp + d]);\n"
        "                if (b >= 4u) { ok = false; break; }\n"
        "                fwd = (fwd << 2) | ulong(b);\n"
        "                rev = (rev >> 2) | (ulong(b ^ 3u) << rc_sh);\n"
        "            }\n"
        "            if (ok) canon = (fwd <= rev) ? fwd : rev;\n"
        "        }\n"
        "        uint vote = uint(simd_vote::vote_t(simd_ballot(ok)));\n"
        "        if (ln == 0u) s_sg[sg] = popcount(vote);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) s_sg[ln] = xp;\n"
        "            if (ln == 7u) s_sg[8] = xp + x;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint wtot = s_sg[8];\n"
        "        if (ok) {\n"
        "            uint before = (ln == 0u) ? 0u : ((1u << ln) - 1u);\n"
        "            uint dst = base_out + s_sg[sg] + popcount(vote & before);\n"
        "            dst_k[dst] = canon;\n"
        "            dst_c[dst] = 1u;\n"
        "        }\n"
        "        base_out += wtot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bio_rkv64_hist(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device const uint *n_in [[buffer(1)]],\n"
        "    device const ulong *src_k [[buffer(2)]],\n"
        "    device uint *th [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint n = n_in[0];\n"
        "    threadgroup atomic_uint h[256];\n"
        "    atomic_store_explicit(&h[lid], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint base = tgid * 4096u;\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint idx = base + w * 256u + lid;\n"
        "        if (idx < n) {\n"
        "            uint d = uint((src_k[idx] >> p.sort_shift) & 255ull);\n"
        "            atomic_fetch_add_explicit(&h[d], 1u, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    th[tgid * 256u + lid] = atomic_load_explicit(&h[lid], memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void bio_rkv64_scan_chunks(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device uint *th [[buffer(1)]],\n"
        "    device uint *cs [[buffer(2)]],\n"
        "    uint ch [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint t0 = ch * p.sort_tpc;\n"
        "    uint t1 = min(t0 + p.sort_tpc, p.sort_tiles);\n"
        "    uint run = 0u;\n"
        "    for (uint t = t0; t < t1; t++) {\n"
        "        uint idx = t * 256u + lid;\n"
        "        uint c = th[idx];\n"
        "        th[idx] = run;\n"
        "        run += c;\n"
        "    }\n"
        "    cs[ch * 256u + lid] = run;\n"
        "}\n"
        "\n"
        "kernel void bio_rkv64_scan_global(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device uint *cs [[buffer(1)]],\n"
        "    device uint *boff [[buffer(2)]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint sum = 0u;\n"
        "    for (uint ch = 0u; ch < p.sort_chunks; ch++) {\n"
        "        uint idx = ch * 256u + lid;\n"
        "        uint c = cs[idx];\n"
        "        cs[idx] = sum;\n"
        "        sum += c;\n"
        "    }\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint pre = simd_prefix_exclusive_sum(sum);\n"
        "    threadgroup uint st[8];\n"
        "    if (ln == 31u) st[sg] = pre + sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sg == 0u) {\n"
        "        uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "        uint xp = simd_prefix_exclusive_sum(x);\n"
        "        if (ln < 8u) st[ln] = xp;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    boff[lid] = st[sg] + pre;\n"
        "}\n"
        "\n"
        "kernel void bio_rkv64_scatter(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device const uint *n_in [[buffer(1)]],\n"
        "    device const ulong *src_k [[buffer(2)]],\n"
        "    device const uint *src_c [[buffer(3)]],\n"
        "    device const uint *th [[buffer(4)]],\n"
        "    device const uint *cs [[buffer(5)]],\n"
        "    device const uint *boff [[buffer(6)]],\n"
        "    device ulong *dst_k [[buffer(7)]],\n"
        "    device uint *dst_c [[buffer(8)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint n = n_in[0];\n"
        "    uint base = tgid * 4096u;\n"
        "    if (base >= n) return;\n"
        "    uint ch = tgid / p.sort_tpc;\n"
        "    threadgroup uint g_off[256];\n"
        "    threadgroup ushort tg_sg_cnt[2048]; // [8][256] = 4 KiB\n"
        "    threadgroup uint tg_off[256];\n"
        "    threadgroup uint st[8];\n"
        "    threadgroup ulong tg_k[256];\n"
        "    threadgroup uint tg_c[256];\n"
        "    threadgroup uchar tg_d[256];\n"
        "    g_off[lid] = boff[lid] + cs[ch * 256u + lid] + th[tgid * 256u + lid];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    uint before = (ln == 0u) ? 0u : ((1u << ln) - 1u);\n"
        "    for (uint sub = 0u; sub < 16u; sub++) {\n"
        "        uint sb = base + sub * 256u;\n"
        "        if (sb >= n) break;\n"
        "        uint sn = min(256u, n - sb);\n"
        "        for (uint s = 0u; s < 8u; s++) tg_sg_cnt[s * 256u + lid] = 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        bool valid = (lid < sn);\n"
        "        ulong rk = valid ? src_k[sb + lid] : 0ull;\n"
        "        uint rc = valid ? src_c[sb + lid] : 0u;\n"
        "        uint rd = valid ? uint((rk >> p.sort_shift) & 255ull) : 0u;\n"
        "        // Exact 8-bit simd_ballot stable intra-simdgroup rank.\n"
        "        uint mask = uint(simd_vote::vote_t(simd_ballot(valid)));\n"
        "        for (uint bit = 0u; bit < 8u; bit++) {\n"
        "            bool b = ((rd >> bit) & 1u) != 0u;\n"
        "            uint bm = uint(simd_vote::vote_t(simd_ballot(b)));\n"
        "            mask &= (b ? bm : ~bm);\n"
        "        }\n"
        "        uint r_in_sg = popcount(mask & before);\n"
        "        if (valid && r_in_sg == 0u) {\n"
        "            tg_sg_cnt[sg * 256u + rd] = ushort(popcount(mask));\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint c = 0u;\n"
        "        for (uint s = 0u; s < 8u; s++) {\n"
        "            uint sc_val = uint(tg_sg_cnt[s * 256u + lid]);\n"
        "            tg_sg_cnt[s * 256u + lid] = ushort(c);\n"
        "            c += sc_val;\n"
        "        }\n"
        "        uint pre = simd_prefix_exclusive_sum(c);\n"
        "        if (ln == 31u) st[sg] = pre + c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? st[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) st[ln] = xp;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        tg_off[lid] = st[sg] + pre;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (valid) {\n"
        "            uint pos = tg_off[rd] + uint(tg_sg_cnt[sg * 256u + rd]) + r_in_sg;\n"
        "            tg_k[pos] = rk; tg_c[pos] = rc; tg_d[pos] = uchar(rd);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (valid) {\n"
        "            uint d = uint(tg_d[lid]);\n"
        "            uint dst = g_off[d] + (lid - tg_off[d]);\n"
        "            dst_k[dst] = tg_k[lid]; dst_c[dst] = tg_c[lid];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        g_off[lid] += c;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Final segmented run-length reduction of sorted (kmer, count) pairs.\n"
        "kernel void bio_kmer_seg_count(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device const uint *n_in [[buffer(1)]],\n"
        "    device const ulong *sk [[buffer(2)]],\n"
        "    device uint *tile_cnt [[buffer(3)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    uint n = n_in[0];\n"
        "    uint base = tgid * 4096u;\n"
        "    uint loc = 0u;\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint idx = base + w * 256u + lid;\n"
        "        if (idx < n && (idx == 0u || sk[idx] != sk[idx - 1u])) loc++;\n"
        "    }\n"
        "    uint s = simd_sum(loc);\n"
        "    threadgroup uint sg_s[8];\n"
        "    if ((lid & 31u) == 0u) sg_s[lid >> 5] = s;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (lid == 0u && tgid < p.sort_tiles) {\n"
        "        tile_cnt[tgid] = sg_s[0]+sg_s[1]+sg_s[2]+sg_s[3]+sg_s[4]+sg_s[5]+sg_s[6]+sg_s[7];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bio_kmer_seg_starts(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device const uint *n_in [[buffer(1)]],\n"
        "    device const ulong *sk [[buffer(2)]],\n"
        "    device const uint *tile_off [[buffer(3)]],\n"
        "    device const uint *chunk_off [[buffer(4)]],\n"
        "    device const uint *dist_in [[buffer(5)]],\n"
        "    device uint *seg_pos [[buffer(6)]],\n"
        "    uint tgid [[threadgroup_position_in_grid]],\n"
        "    uint lid [[thread_position_in_threadgroup]])\n"
        "{\n"
        "    if (tgid >= p.sort_tiles) return;\n"
        "    uint n = n_in[0];\n"
        "    uint base_out = chunk_off[tgid >> 8] + tile_off[tgid];\n"
        "    uint next_out = (tgid + 1u < p.sort_tiles)\n"
        "                        ? (chunk_off[(tgid + 1u) >> 8] + tile_off[tgid + 1u])\n"
        "                        : dist_in[0];\n"
        "    if (base_out == next_out) return;\n"
        "    uint base = tgid * 4096u;\n"
        "    uint sg = lid >> 5, ln = lid & 31u;\n"
        "    threadgroup uint s_sg[9];\n"
        "    for (uint w = 0u; w < 16u; w++) {\n"
        "        uint idx = base + w * 256u + lid;\n"
        "        bool ok = (idx < n && (idx == 0u || sk[idx] != sk[idx - 1u]));\n"
        "        uint vote = uint(simd_vote::vote_t(simd_ballot(ok)));\n"
        "        if (ln == 0u) s_sg[sg] = popcount(vote);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sg == 0u) {\n"
        "            uint x = (ln < 8u) ? s_sg[ln] : 0u;\n"
        "            uint xp = simd_prefix_exclusive_sum(x);\n"
        "            if (ln < 8u) s_sg[ln] = xp;\n"
        "            if (ln == 7u) s_sg[8] = xp + x;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint wtot = s_sg[8];\n"
        "        if (ok) {\n"
        "            uint before = (ln == 0u) ? 0u : ((1u << ln) - 1u);\n"
        "            uint dst = base_out + s_sg[sg] + popcount(vote & before);\n"
        "            seg_pos[dst] = idx;\n"
        "        }\n"
        "        base_out += wtot;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void bio_kmer_seg_emit(\n"
        "    constant KmerP &p [[buffer(0)]],\n"
        "    device const uint *n_in [[buffer(1)]],\n"
        "    device const uint *dist_in [[buffer(2)]],\n"
        "    device const uint *seg_pos [[buffer(3)]],\n"
        "    device const ulong *sk [[buffer(4)]],\n"
        "    device const uint *sc [[buffer(5)]],\n"
        "    device ulong *out_k [[buffer(6)]],\n"
        "    device uint *out_c [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    uint dist = dist_in[0];\n"
        "    if (gid >= dist || gid >= p.out_cap) return;\n"
        "    uint s0 = seg_pos[gid];\n"
        "    uint s1 = (gid + 1u < dist) ? seg_pos[gid + 1u] : n_in[0];\n"
        "    uint sum = 0u;\n"
        "    for (uint i = s0; i < s1; i++) sum += sc[i];\n"
        "    out_k[gid] = sk[s0];\n"
        "    out_c[gid] = sum;\n"
        "}\n"
        "\n"
        "// ---- Exact Checkpointed DNA FM-Index Backward Search ----\n"
        "\n"
        "static inline uint fm_occ_block(FmBlock b, uint blk, uint pblk, uint prem, uint c, uint rem)\n"
        "{\n"
        "    uint cnt = (c == 0u) ? b.occ0 : ((c == 1u) ? b.occ1 : ((c == 2u) ? b.occ2 : b.occ3));\n"
        "    if (rem != 0u) {\n"
        "        uint m0_lo = (c & 1u) ? b.b0_lo : ~b.b0_lo;\n"
        "        uint m1_lo = (c & 2u) ? b.b1_lo : ~b.b1_lo;\n"
        "        uint mask_lo = (rem >= 32u) ? 0xFFFFFFFFu : ((1u << rem) - 1u);\n"
        "        cnt += popcount((m0_lo & m1_lo) & mask_lo);\n"
        "        if (rem > 32u) {\n"
        "            uint m0_hi = (c & 1u) ? b.b0_hi : ~b.b0_hi;\n"
        "            uint m1_hi = (c & 2u) ? b.b1_hi : ~b.b1_hi;\n"
        "            uint mask_hi = (1u << (rem - 32u)) - 1u;\n"
        "            cnt += popcount((m0_hi & m1_hi) & mask_hi);\n"
        "        }\n"
        "        if (c == 0u && blk == pblk && prem < rem) {\n"
        "            cnt--;\n"
        "        }\n"
        "    }\n"
        "    return cnt;\n"
        "}\n"
        "\n"
        "kernel void bio_fm_count(\n"
        "    constant FmP &p [[buffer(0)]],\n"
        "    device const FmHeader *hdr_ptr [[buffer(1)]],\n"
        "    device const uchar *reads [[buffer(2)]],\n"
        "    device const uint *read_lens [[buffer(3)]],\n"
        "    device FmInterval *out [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]])\n"
        "{\n"
        "    uint count = p.r_end - p.r_start;\n"
        "    if (gid >= count) return;\n"
        "    uint r = p.r_start + gid;\n"
        "    FmHeader hdr = hdr_ptr[0];\n"
        "    device const FmBlock *blocks = (device const FmBlock *)(hdr_ptr + 1);\n"
        "    uint pblk = hdr.primary_idx >> 6;\n"
        "    uint prem = hdr.primary_idx & 63u;\n"
        "    uint rl = p.has_rlens ? min(read_lens[r], p.read_len) : p.read_len;\n"
        "    device const uchar *rp = reads + ulong(r) * p.read_stride;\n"
        "    uint sp = 0u;\n"
        "    uint ep = hdr.ref_len + 1u;\n"
        "    for (uint step = rl; step > 0u; step--) {\n"
        "        uint c = decode_dna(rp[step - 1u]);\n"
        "        if (c >= 4u) { sp = 0u; ep = 0u; break; }\n"
        "        uint cb = (c == 0u) ? hdr.c0 : ((c == 1u) ? hdr.c1 : ((c == 2u) ? hdr.c2 : hdr.c3));\n"
        "        uint sb = sp >> 6;\n"
        "        uint eb = ep >> 6;\n"
        "        if (sb == eb) {\n"
        "            FmBlock blk = blocks[sb];\n"
        "            sp = cb + fm_occ_block(blk, sb, pblk, prem, c, sp & 63u);\n"
        "            ep = cb + fm_occ_block(blk, sb, pblk, prem, c, ep & 63u);\n"
        "        } else {\n"
        "            sp = cb + fm_occ_block(blocks[sb], sb, pblk, prem, c, sp & 63u);\n"
        "            ep = cb + fm_occ_block(blocks[eb], eb, pblk, prem, c, ep & 63u);\n"
        "        }\n"
        "        if (sp >= ep) { sp = 0u; ep = 0u; break; }\n"
        "    }\n"
        "    out[r] = {sp, ep};\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Per-Device Cached Metal Libraries & Compute Pipelines (ARC Cleanup on Fail)
// ---------------------------------------------------------------------------

typedef struct bio_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> align_lib;
    id<MTLLibrary> kf_lib;

    // Alignment & Myers
    id<MTLComputePipelineState> sw_dna_k5_x2;
    id<MTLComputePipelineState> sw_dna_k8_x2;
    id<MTLComputePipelineState> sw_dna_k16_x2;
    id<MTLComputePipelineState> align_gen_sg;
    id<MTLComputePipelineState> myers_dna_w4;
    id<MTLComputePipelineState> myers_dna_w8;
    id<MTLComputePipelineState> myers_dna_w16;
    id<MTLComputePipelineState> myers_gen;

    // Utility, Minimizers, K-Mer Counting, FM-Index
    id<MTLComputePipelineState> zero_u32;
    id<MTLComputePipelineState> scan_chunks_u32;
    id<MTLComputePipelineState> scan_global_u32;
    id<MTLComputePipelineState> min_mark_fast;
    id<MTLComputePipelineState> min_mark_gen;
    id<MTLComputePipelineState> min_tile_pop;
    id<MTLComputePipelineState> min_scatter;
    id<MTLComputePipelineState> kmer_ht_init;
    id<MTLComputePipelineState> kmer_ht_insert_u32;
    id<MTLComputePipelineState> kmer_ht_count;
    id<MTLComputePipelineState> kmer_ht_compact;
    id<MTLComputePipelineState> kmer_valid_count;
    id<MTLComputePipelineState> kmer_valid_extract;
    id<MTLComputePipelineState> rkv64_hist;
    id<MTLComputePipelineState> rkv64_scan_chunks;
    id<MTLComputePipelineState> rkv64_scan_global;
    id<MTLComputePipelineState> rkv64_scatter;
    id<MTLComputePipelineState> kmer_seg_count;
    id<MTLComputePipelineState> kmer_seg_starts;
    id<MTLComputePipelineState> kmer_seg_emit;
    id<MTLComputePipelineState> fm_count;

    struct bio_gpu_cache *next;
} bio_gpu_cache;

static pthread_mutex_t g_bio_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static bio_gpu_cache *g_bio_cache_head = NULL;

static void clear_bio_cache(bio_gpu_cache *c)
{
    if (c == NULL) return;
    c->dev = nil;
    c->align_lib = nil;
    c->kf_lib = nil;
    c->sw_dna_k5_x2 = nil;
    c->sw_dna_k8_x2 = nil;
    c->sw_dna_k16_x2 = nil;
    c->align_gen_sg = nil;
    c->myers_dna_w4 = nil;
    c->myers_dna_w8 = nil;
    c->myers_dna_w16 = nil;
    c->myers_gen = nil;
    c->zero_u32 = nil;
    c->scan_chunks_u32 = nil;
    c->scan_global_u32 = nil;
    c->min_mark_fast = nil;
    c->min_mark_gen = nil;
    c->min_tile_pop = nil;
    c->min_scatter = nil;
    c->kmer_ht_init = nil;
    c->kmer_ht_insert_u32 = nil;
    c->kmer_ht_count = nil;
    c->kmer_ht_compact = nil;
    c->kmer_valid_count = nil;
    c->kmer_valid_extract = nil;
    c->rkv64_hist = nil;
    c->rkv64_scan_chunks = nil;
    c->rkv64_scan_global = nil;
    c->rkv64_scatter = nil;
    c->kmer_seg_count = nil;
    c->kmer_seg_starts = nil;
    c->kmer_seg_emit = nil;
    c->fm_count = nil;
}

static id<MTLComputePipelineState> load_bio_pso(id<MTLDevice> dev,
                                                id<MTLLibrary> lib,
                                                const char *name, char *msg,
                                                size_t msg_sz)
{
    NSString *fn_name = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
    if (fn == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "missing Metal bio function %s", name);
        }
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:fn error:&err];
    if (pso == nil && msg != NULL && msg_sz > 0u) {
        snprintf(msg, msg_sz, "Metal bio PSO %s failed: %s", name,
                 err != nil ? err.localizedDescription.UTF8String : "?");
    }
    return pso;
}

static bio_gpu_cache *get_bio_cache(id<MTLDevice> dev, char *msg, size_t msg_sz)
{
    pthread_mutex_lock(&g_bio_cache_lock);
    for (bio_gpu_cache *it = g_bio_cache_head; it != NULL; it = it->next) {
        if (it->dev == dev) {
            pthread_mutex_unlock(&g_bio_cache_lock);
            return it;
        }
    }

    bio_gpu_cache *node = (bio_gpu_cache *)calloc(1u, sizeof *node);
    if (node == NULL) {
        set_msg(msg, msg_sz, "out of host memory for bio GPU cache");
        pthread_mutex_unlock(&g_bio_cache_lock);
        return NULL;
    }
    node->dev = dev;

    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    opts.languageVersion = MTLLanguageVersion3_2;

    NSError *err = nil;
    node->align_lib = [dev newLibraryWithSource:bio_align_metal_source()
                                        options:opts
                                          error:&err];
    if (node->align_lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal bio align compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String : "?");
        }
        clear_bio_cache(node);
        free(node);
        pthread_mutex_unlock(&g_bio_cache_lock);
        return NULL;
    }

    err = nil;
    node->kf_lib = [dev newLibraryWithSource:bio_kmer_fm_metal_source()
                                     options:opts
                                       error:&err];
    if (node->kf_lib == nil) {
        if (msg != NULL && msg_sz > 0u) {
            snprintf(msg, msg_sz, "Metal bio kmer/fm compile failed: %s",
                     err != nil ? err.localizedDescription.UTF8String : "?");
        }
        clear_bio_cache(node);
        free(node);
        pthread_mutex_unlock(&g_bio_cache_lock);
        return NULL;
    }

    int ok = 1;
#define LOAD_PSO(lib, field, fname)                                            \
    do {                                                                       \
        if (ok) {                                                              \
            node->field = load_bio_pso(dev, node->lib, fname, msg, msg_sz);    \
            if (node->field == nil) {                                          \
                ok = 0;                                                        \
            }                                                                  \
        }                                                                      \
    } while (0)

    LOAD_PSO(align_lib, sw_dna_k5_x2, "bio_sw_dna_k5_x2");
    LOAD_PSO(align_lib, sw_dna_k8_x2, "bio_sw_dna_k8_x2");
    LOAD_PSO(align_lib, sw_dna_k16_x2, "bio_sw_dna_k16_x2");
    LOAD_PSO(align_lib, align_gen_sg, "bio_align_gen_sg");
    LOAD_PSO(align_lib, myers_dna_w4, "bio_myers_dna_w4");
    LOAD_PSO(align_lib, myers_dna_w8, "bio_myers_dna_w8");
    LOAD_PSO(align_lib, myers_dna_w16, "bio_myers_dna_w16");
    LOAD_PSO(align_lib, myers_gen, "bio_myers_gen");

    LOAD_PSO(kf_lib, zero_u32, "bio_zero_u32");
    LOAD_PSO(kf_lib, scan_chunks_u32, "bio_scan_chunks_u32");
    LOAD_PSO(kf_lib, scan_global_u32, "bio_scan_global_u32");
    LOAD_PSO(kf_lib, min_mark_fast, "bio_min_mark_fast");
    LOAD_PSO(kf_lib, min_mark_gen, "bio_min_mark_gen");
    LOAD_PSO(kf_lib, min_tile_pop, "bio_min_tile_pop");
    LOAD_PSO(kf_lib, min_scatter, "bio_min_scatter");
    LOAD_PSO(kf_lib, kmer_ht_init, "bio_kmer_ht_init");
    LOAD_PSO(kf_lib, kmer_ht_insert_u32, "bio_kmer_ht_insert_u32");
    LOAD_PSO(kf_lib, kmer_ht_count, "bio_kmer_ht_count");
    LOAD_PSO(kf_lib, kmer_ht_compact, "bio_kmer_ht_compact");
    LOAD_PSO(kf_lib, kmer_valid_count, "bio_kmer_valid_count");
    LOAD_PSO(kf_lib, kmer_valid_extract, "bio_kmer_valid_extract");
    LOAD_PSO(kf_lib, rkv64_hist, "bio_rkv64_hist");
    LOAD_PSO(kf_lib, rkv64_scan_chunks, "bio_rkv64_scan_chunks");
    LOAD_PSO(kf_lib, rkv64_scan_global, "bio_rkv64_scan_global");
    LOAD_PSO(kf_lib, rkv64_scatter, "bio_rkv64_scatter");
    LOAD_PSO(kf_lib, kmer_seg_count, "bio_kmer_seg_count");
    LOAD_PSO(kf_lib, kmer_seg_starts, "bio_kmer_seg_starts");
    LOAD_PSO(kf_lib, kmer_seg_emit, "bio_kmer_seg_emit");
    LOAD_PSO(kf_lib, fm_count, "bio_fm_count");
#undef LOAD_PSO

    if (!ok) {
        clear_bio_cache(node);
        free(node);
        pthread_mutex_unlock(&g_bio_cache_lock);
        return NULL;
    }

    node->next = g_bio_cache_head;
    g_bio_cache_head = node;
    pthread_mutex_unlock(&g_bio_cache_lock);
    return node;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Callbacks, Zero Races)
// ---------------------------------------------------------------------------

@interface BmBioScratch : NSObject
@property(nonatomic, strong) id<MTLBuffer> privBuf;
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmBioScratch
@end

@interface BmBioScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmBioScratch *> *_slots;
}
- (instancetype)init;
- (BmBioScratch *)borrowForDevice:(id<MTLDevice>)dev bytes:(size_t)bytes;
- (void)recycle:(BmBioScratch *)sc;
@end

@implementation BmBioScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] init];
    }
    return self;
}

- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}

- (BmBioScratch *)borrowForDevice:(id<MTLDevice>)dev bytes:(size_t)bytes
{
    BmBioScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmBioScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);

    if (sc == nil) {
        sc = [[BmBioScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0u;
        if (sc.doneEvent == nil) {
            return nil;
        }
    }
    if (bytes > 0u && (sc.privBuf == nil || sc.privBuf.length < bytes)) {
        size_t alloc_b = bytes < 4096u ? 4096u : bytes;
        sc.privBuf = [dev newBufferWithLength:alloc_b
                                      options:MTLResourceStorageModePrivate];
        if (sc.privBuf == nil) {
            return nil;
        }
    }
    return sc;
}

- (void)recycle:(BmBioScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 8u) {
        [_slots addObject:sc];
    }
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Packed 256B-Aligned Scratch Layouts (Single Source of Truth, max(grid_a, b))
// ---------------------------------------------------------------------------

typedef struct bio_min_layout {
    uint32_t pos_start;
    uint32_t pos_end;
    uint32_t num_words;
    uint32_t num_tiles;
    uint32_t num_chunks;
    size_t off_is_min;
    size_t off_tile_cnt;
    size_t off_chunk_sum;
    size_t off_sink_cnt;
    size_t off_sink_out;
    size_t total;
} bio_min_layout;

static bio_min_layout make_min_layout(uint32_t w_start, uint32_t w_end,
                                      uint32_t w)
{
    bio_min_layout l = {0};
    uint32_t p0 = w_start;
    uint32_t p1 = (w_end > w_start) ? ((w_end - 1u) + w) : w_start;
    uint32_t npos = p1 - p0;
    uint32_t nw = (npos + 31u) / 32u;
    if (nw < 1u) nw = 1u;
    uint32_t nt = (npos + BIO_MIN_TILE_SCAT - 1u) / BIO_MIN_TILE_SCAT;
    if (nt < 1u) nt = 1u;
    uint32_t nc = (nt + 255u) / 256u;
    if (nc < 1u) nc = 1u;

    l.pos_start = p0;
    l.pos_end = p1;
    l.num_words = nw;
    l.num_tiles = nt;
    l.num_chunks = nc;

    size_t off = 0u;
    l.off_is_min = off;
    off += align256((size_t)nw * sizeof(uint32_t));
    l.off_tile_cnt = off;
    off += align256((size_t)nt * sizeof(uint32_t));
    l.off_chunk_sum = off;
    off += align256((size_t)nc * sizeof(uint32_t));
    l.off_sink_cnt = off;
    off += 256u;
    l.off_sink_out = off;
    off += 256u;
    l.total = off;
    return l;
}

typedef struct bio_kmer_layout {
    int use_ht;
    uint32_t ht_cap;
    uint32_t extract_tiles;
    uint32_t extract_chunks;
    uint32_t sort_n_max;
    uint32_t sort_tiles;
    uint32_t sort_chunks;
    uint32_t sort_tpc;
    uint32_t seg_chunks;
    size_t off_ht_k;
    size_t off_ht_c;
    size_t off_tile_cnt;
    size_t off_chunk_sum;
    size_t off_n_valid;
    size_t off_k_a;
    size_t off_c_a;
    size_t off_k_b;
    size_t off_c_b;
    size_t off_th;
    size_t off_cs;
    size_t off_boff;
    size_t off_seg_pos;
    size_t off_sink_cnt;
    size_t off_sink_k;
    size_t off_sink_c;
    size_t total;
} bio_kmer_layout;

static bio_kmer_layout make_kmer_layout(uint32_t n_kmers, uint32_t k)
{
    bio_kmer_layout l = {0};
    uint32_t nmax = n_kmers > 0u ? n_kmers : 1u;

    // Use lock-free open-addressing hash table when k <= 15 and cap <= 8M slots.
    uint32_t ht_cap = 0u;
    int use_ht = 0;
    if (k <= 15u) {
        size_t dom = (size_t)1u << (2u * k);
        size_t want = ((size_t)nmax < dom ? (size_t)nmax : dom) * 2u;
        if (want < 64u) want = 64u;
        if (want <= (size_t)8388608u) {
            ht_cap = next_pow2_u32((uint32_t)want);
            if (ht_cap < 64u) ht_cap = 64u;
            use_ht = 1;
        }
    }

    uint32_t ext_n = use_ht ? ht_cap : nmax;
    uint32_t ext_tiles = (ext_n + BIO_KMER_TILE - 1u) / BIO_KMER_TILE;
    if (ext_tiles < 1u) ext_tiles = 1u;
    uint32_t ext_chunks = (ext_tiles + 255u) / 256u;
    if (ext_chunks < 1u) ext_chunks = 1u;

    uint32_t sort_tiles = (nmax + BIO_KMER_TILE - 1u) / BIO_KMER_TILE;
    if (sort_tiles < 1u) sort_tiles = 1u;
    uint32_t sort_tpc = 64u;
    uint32_t sort_chunks = (sort_tiles + sort_tpc - 1u) / sort_tpc;
    if (sort_chunks < 1u) sort_chunks = 1u;
    uint32_t seg_chunks = (sort_tiles + 255u) / 256u;
    if (seg_chunks < 1u) seg_chunks = 1u;

    // Multi-grid sizing rule: size shared scan buffers to max(grid_a, grid_b).
    uint32_t max_tiles = ext_tiles > sort_tiles ? ext_tiles : sort_tiles;
    uint32_t max_chunks = ext_chunks > seg_chunks ? ext_chunks : seg_chunks;
    if (sort_chunks > max_chunks) max_chunks = sort_chunks;

    l.use_ht = use_ht;
    l.ht_cap = ht_cap;
    l.extract_tiles = ext_tiles;
    l.extract_chunks = ext_chunks;
    l.sort_n_max = nmax;
    l.sort_tiles = sort_tiles;
    l.sort_chunks = sort_chunks;
    l.sort_tpc = sort_tpc;
    l.seg_chunks = seg_chunks;

    size_t off = 0u;
    if (use_ht) {
        l.off_ht_k = off;
        off += align256((size_t)ht_cap * sizeof(uint32_t));
        l.off_ht_c = off;
        off += align256((size_t)ht_cap * sizeof(uint32_t));
    }
    l.off_tile_cnt = off;
    off += align256((size_t)max_tiles * sizeof(uint32_t));
    l.off_chunk_sum = off;
    off += align256((size_t)max_chunks * sizeof(uint32_t));
    l.off_n_valid = off;
    off += 256u;
    l.off_k_a = off;
    off += align256((size_t)nmax * sizeof(uint64_t));
    l.off_c_a = off;
    off += align256((size_t)nmax * sizeof(uint32_t));
    l.off_k_b = off;
    off += align256((size_t)nmax * sizeof(uint64_t));
    l.off_c_b = off;
    off += align256((size_t)nmax * sizeof(uint32_t));
    l.off_th = off;
    off += align256((size_t)sort_tiles * 256u * sizeof(uint32_t));
    l.off_cs = off;
    off += align256((size_t)sort_chunks * 256u * sizeof(uint32_t));
    l.off_boff = off;
    off += align256(256u * sizeof(uint32_t));
    l.off_seg_pos = off;
    off += align256((size_t)nmax * sizeof(uint32_t));
    l.off_sink_cnt = off;
    off += 256u;
    l.off_sink_k = off;
    off += 256u;
    l.off_sink_c = off;
    off += 256u;
    l.total = off;
    return l;
}

// ---------------------------------------------------------------------------
// bm_gpu_bio Handle, Spin-Wait, & Key-Aware 128B-Aligned Hetero Tracker
// ---------------------------------------------------------------------------

typedef struct bio_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_launch_ns;
    double gpu_wake_ns;
    // Whole-input wall of each route: best sample, and the worst of the two.
    double cpu_alone_ns;
    double cpu_alone_hi_ns;
    double gpu_alone_ns;
    double gpu_alone_hi_ns;
    // The split's whole-call wall, last three samples.
    double split_hist[3];
    uint32_t split_hist_i;
    uint32_t split_hist_n;
    // Set when the split's own estimate was pinned at the floor, i.e. when
    // the clamp is what is holding the GPU share up.
    int clamped;
    // BIO_ROUTE_* this call runs.
    int route;
} bio_hetero_track;

// Track slots: 0=sw, 1=nw, 2=myers, 3=minimizers, 4=kmer_count, 5=fm_count
#define BIO_TRACK_COUNT 6

struct bm_gpu_bio {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    bm_bio_mode mode;
    float pinned_split;

    bio_gpu_cache *cache;
    BmBioScratch *exec_scratch;
    BmBioScratchPool *encode_pool;

    // Read-only placeholder for NULL optional INPUT slots ONLY (never writable!)
    id<MTLBuffer> ro_dummy_buf;
    // Host-readable shared buffer for scalar readbacks (counts)
    id<MTLBuffer> shared_small;
    // Host-readable shared buffers for HETERO k-mer GPU partial output
    id<MTLBuffer> shared_k_gpu;
    // Reusable host-side scratch for HETERO CPU partial outputs
    void *cpu_tmp;
    size_t cpu_tmp_cap;

    bio_hetero_track track[BIO_TRACK_COUNT];
    pthread_mutex_t lock;
};

static bm_status wait_event_spin(bm_gpu_bio *eng, id<MTLCommandBuffer> cb,
                                 uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + BIO_GPU_SPIN_TIMEOUT_NS;
    while (eng->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) {
            return BM_ERR_GPU;
        }
        __asm__ volatile("yield");
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_bio *eng,
                                        id<MTLCommandBuffer> cb,
                                        double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            return BM_ERR_GPU;
        }
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        return BM_OK;
    }
    uint64_t sig = ++eng->signal;
    [cb encodeSignalEvent:eng->event value:sig];
    [cb commit];
    return wait_event_spin(eng, cb, sig);
}

static bm_status ensure_exec_scratch_locked(bm_gpu_bio *eng, size_t bytes)
{
    if (bytes == 0u) return BM_OK;
    if (eng->exec_scratch == nil) {
        eng->exec_scratch = [[BmBioScratch alloc] init];
    }
    if (eng->exec_scratch.privBuf == nil ||
        eng->exec_scratch.privBuf.length < bytes) {
        size_t alloc_b = bytes < 4096u ? 4096u : bytes;
        eng->exec_scratch.privBuf =
            [eng->dev newBufferWithLength:alloc_b
                                  options:MTLResourceStorageModePrivate];
        if (eng->exec_scratch.privBuf == nil) {
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static bm_status ensure_shared_buf_locked(bm_gpu_bio *eng,
                                          id<MTLBuffer> __strong *slot,
                                          size_t bytes)
{
    if (bytes == 0u) return BM_OK;
    if (*slot == nil || (*slot).length < bytes) {
        size_t alloc_b = bytes < 4096u ? 4096u : bytes;
        *slot = [eng->dev newBufferWithLength:alloc_b
                                      options:MTLResourceStorageModeShared];
        if (*slot == nil) {
            return BM_ERR_METAL;
        }
    }
    return BM_OK;
}

static bm_status ensure_cpu_tmp_locked(bm_gpu_bio *eng, size_t bytes)
{
    if (bytes == 0u) return BM_OK;
    if (eng->cpu_tmp == NULL || eng->cpu_tmp_cap < bytes) {
        size_t alloc_b = align256(bytes < 4096u ? 4096u : bytes);
        void *p = NULL;
        if (posix_memalign(&p, 128u, alloc_b) != 0 || p == NULL) {
            return BM_ERR_MEMORY;
        }
        free(eng->cpu_tmp);
        eng->cpu_tmp = p;
        eng->cpu_tmp_cap = alloc_b;
    }
    return BM_OK;
}

static uint32_t cacheline_step_u32(size_t item_bytes)
{
    size_t rem = item_bytes & 127u;
    if (rem == 0u) return 1u;
    size_t a = 128u, b = rem;
    while (b != 0u) {
        size_t t = a % b;
        a = b;
        b = t;
    }
    return (uint32_t)(128u / a);
}

static double default_hetero_frac(int kind)
{
    if (kind == 0) return 0.78; // SW
    if (kind == 1) return 0.72; // NW
    if (kind == 2) return 0.88; // Myers
    if (kind == 3) return 0.75; // Minimizers
    if (kind == 4) return 0.65; // K-mer count
    return 0.75;                // FM-Index search
}

// Strict 128-byte cache-line aligned split with aligned max_g clamp.
static uint32_t split_count(uint32_t total, uint32_t step, double frac)
{
    if (step == 0u) step = 1u;
    if (total <= step) return 0u;
    uint32_t min_g = step;
    uint32_t max_g = ((total - step) / step) * step;
    if (max_g < min_g) return 0u;

    if (frac < 0.0) frac = 0.0;
    if (frac > 1.0) frac = 1.0;
    uint32_t g = (uint32_t)(frac * (double)total + 0.5);
    if (step > 1u) {
        g = ((g + step / 2u) / step) * step;
    }
    if (g < min_g) g = min_g;
    if (g > max_g) g = max_g;
    return g;
}

static void update_rate(double *slot, double work, uint64_t dur_ns)
{
    if (dur_ns == 0ull || work <= 0.0) return;
    double cur = work / (double)dur_ns;
    if (*slot <= 0.0 || cur > (*slot) * BIO_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = BIO_HETERO_RATE_WEIGHT * cur +
                (1.0 - BIO_HETERO_RATE_WEIGHT) * (*slot);
    }
}

static void update_latency(double *slot, uint64_t ns)
{
    if (ns > BIO_HETERO_OH_CAP_NS) return;
    double cur = (double)ns;
    if (*slot <= 0.0 || cur < (*slot) / BIO_HETERO_SNAP_RATIO) {
        *slot = cur;
    } else {
        *slot = BIO_HETERO_RATE_WEIGHT * cur +
                (1.0 - BIO_HETERO_RATE_WEIGHT) * (*slot);
    }
}

// Shape-key-aware calibration wait for ALL BM_BIO_HETERO ops: base's first
// four calls, plus the probe calls when the floor gate is open.
static inline int want_hetero_cal_wait(const bm_gpu_bio *eng, int kind,
                                       uint64_t key, const double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) return 1;
    if (eng->pinned_split > 0.0f) return 0;
    const bio_hetero_track *tr = &eng->track[kind];
    if (tr->key != key) return 1;
    return tr->calls < 4u ||
           (tr->clamped && tr->calls >= BIO_HETERO_PROBE_AT &&
            tr->calls < BIO_HETERO_PROBE_END);
}

static void track_reset(bio_hetero_track *tr, int kind, uint64_t key)
{
    tr->key = key;
    tr->calls = 0u;
    tr->gpu_rate = 0.0;
    tr->cpu_rate = 0.0;
    tr->gpu_frac = default_hetero_frac(kind);
    tr->cpu_alone_ns = 0.0;
    tr->cpu_alone_hi_ns = 0.0;
    tr->gpu_alone_ns = 0.0;
    tr->gpu_alone_hi_ns = 0.0;
    tr->split_hist[0] = 0.0;
    tr->split_hist[1] = 0.0;
    tr->split_hist[2] = 0.0;
    tr->split_hist_i = 0u;
    tr->split_hist_n = 0u;
    tr->clamped = 0;
    tr->route = BIO_ROUTE_SPLIT;
}

static void track_begin(bio_hetero_track *tr, int kind, uint64_t key)
{
    if (tr->key != key) track_reset(tr, kind, key);
    tr->calls++;
}

// What the split costs now: the median of the last three whole-call samples,
// so one lucky sample cannot hold an arm out of the call.
static double split_now_ns(const bio_hetero_track *tr)
{
    uint32_t n = tr->split_hist_n;
    if (n == 0u) return 0.0;
    if (n == 1u) return tr->split_hist[0];
    if (n == 2u) {
        return tr->split_hist[0] < tr->split_hist[1] ? tr->split_hist[0]
                                                     : tr->split_hist[1];
    }
    double a = tr->split_hist[0], b = tr->split_hist[1], c = tr->split_hist[2];
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) b = c;
    if (a > b) b = a;
    return b;
}

// The fastest route is the split unless the winning arm is
// BIO_HETERO_ARM_MARGIN times cheaper than what the split costs now. The split
// keeps its own estimator for its fraction, so the two arms only take the
// whole input when they win by more than overlap is worth.
static void track_decide(bm_gpu_bio *eng, int kind)
{
    bio_hetero_track *tr = &eng->track[kind];
    if (eng->pinned_split > 0.0f) return;
    if (tr->cpu_alone_ns <= 0.0 || tr->gpu_alone_ns <= 0.0) return;

    double arm = tr->cpu_alone_ns;
    double arm_hi = tr->cpu_alone_hi_ns;
    int route = BIO_ROUTE_CPU;
    if (tr->gpu_alone_ns < arm) {
        arm = tr->gpu_alone_ns;
        arm_hi = tr->gpu_alone_hi_ns;
        route = BIO_ROUTE_GPU;
    }
    if (arm_hi > arm * BIO_HETERO_ARM_REPEAT) {
        // The two samples of this arm disagree by more than contention can
        // explain, so the arm was never measured; keep the split.
        route = BIO_ROUTE_SPLIT;
    }
    if (tr->split_hist_n == 0u ||
        arm * BIO_HETERO_ARM_MARGIN > split_now_ns(tr)) {
        route = BIO_ROUTE_SPLIT;
    }
    tr->route = route;
}

// Records a whole-input sample of one arm.
static void record_arm(bm_gpu_bio *eng, int kind, uint64_t key, int route,
                       uint64_t t0, uint64_t t1)
{
    bio_hetero_track *tr = &eng->track[kind];
    track_begin(tr, kind, key);
    if (t1 <= t0) return;
    double ns = (double)(t1 - t0);
    double *lo = (route == BIO_ROUTE_CPU) ? &tr->cpu_alone_ns : &tr->gpu_alone_ns;
    double *hi = (route == BIO_ROUTE_CPU) ? &tr->cpu_alone_hi_ns
                                          : &tr->gpu_alone_hi_ns;
    if (*lo <= 0.0 || ns < *lo) *lo = ns;
    if (*hi <= 0.0 || ns > *hi) *hi = ns;
    track_decide(eng, kind);
}

static void record_hetero_timing(bm_gpu_bio *eng, int kind, uint64_t key,
                                 uint32_t gpu_n, uint32_t cpu_n,
                                 int had_ts, id<MTLCommandBuffer> cb,
                                 uint64_t t_commit, uint64_t t_cpu0,
                                 uint64_t t_cpu1, uint64_t t_wake,
                                 uint64_t t_call0, double *gpu_ns_out)
{
    bio_hetero_track *tr = &eng->track[kind];
    track_begin(tr, kind, key);
    uint64_t cpu_ns = t_cpu1 > t_cpu0 ? (t_cpu1 - t_cpu0) : 1ull;
    if (cpu_n > 0u) {
        update_rate(&tr->cpu_rate, (double)cpu_n, cpu_ns);
    }
    if (had_ts) {
        CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
        double gpu_ns_d = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        if (gpu_ns_out != NULL) {
            *gpu_ns_out = gpu_ns_d;
        }
        uint64_t gpu_ns = gpu_ns_d > 0.0 ? (uint64_t)(gpu_ns_d + 0.5) : 0ull;
        if (gpu_ns > 0ull && gpu_n > 0u) {
            update_rate(&tr->gpu_rate, (double)gpu_n, gpu_ns);
            uint64_t gs_ns = host_sec_ns(gs);
            uint64_t ge_ns = host_sec_ns(ge);
            if (gs_ns > t_commit) {
                update_latency(&tr->gpu_launch_ns, gs_ns - t_commit);
            }
            if (t_wake > ge_ns) {
                update_latency(&tr->gpu_wake_ns, t_wake - ge_ns);
            }
        }
    }
    // The split's cost is the whole call, not either arm's share of it.
    if (t_wake > t_call0) {
        tr->split_hist[tr->split_hist_i] = (double)(t_wake - t_call0);
        tr->split_hist_i = (tr->split_hist_i + 1u) % 3u;
        if (tr->split_hist_n < 3u) tr->split_hist_n++;
    }
    // The split's own fraction keeps the estimator it had, so a split row
    // converges exactly as it did before the route could move.
    double total = (double)gpu_n + (double)cpu_n;
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0 && total > 0.0) {
        double oh = tr->gpu_launch_ns + tr->gpu_wake_ns;
        double num = total / tr->cpu_rate - oh;
        double den = (1.0 / tr->gpu_rate) + (1.0 / tr->cpu_rate);
        double f = (num / den) / total;
        if (f <= BIO_HETERO_MIN_FRAC) {
            tr->clamped = 1;
            f = BIO_HETERO_MIN_FRAC;
        }
        if (f > BIO_HETERO_MAX_FRAC) f = BIO_HETERO_MAX_FRAC;
        if (fabs(f - tr->gpu_frac) > BIO_HETERO_HYSTERESIS) {
            tr->gpu_frac = f;
        }
    }
    track_decide(eng, kind);
}

// Which route the call runs, and for a split the GPU item count. The caller
// runs the whole input on the CPU engine for BIO_ROUTE_CPU, the whole input
// on the GPU for BIO_ROUTE_GPU, and a split for BIO_ROUTE_SPLIT.
static int bio_hetero_plan(bm_gpu_bio *eng, int kind, uint64_t key,
                           uint32_t total, uint32_t step, uint32_t *g_out)
{
    bio_hetero_track *tr = &eng->track[kind];
    if (tr->key != key) track_reset(tr, kind, key);

    if (eng->pinned_split > 0.0f) {
        uint32_t g = split_count(total, step, (double)eng->pinned_split);
        if (g == 0u) return BIO_ROUTE_CPU;
        *g_out = g;
        return BIO_ROUTE_SPLIT;
    }

    uint32_t c = tr->calls;
    int want;
    if (c < BIO_HETERO_PROBE_AT) {
        // The split, exactly as before: this is what the caller's first calls
        // cost today and what places the fraction.
        want = BIO_ROUTE_SPLIT;
    } else if (!tr->clamped) {
        // The estimator is not pinned at the floor, so the split it settled on
        // is what the estimator asked for; that row keeps base's behaviour
        // exactly. The probes only pay for themselves where the clamp is what
        // is holding the GPU share up.
        want = BIO_ROUTE_SPLIT;
    } else if (c == 8u || c == 9u) {
        // The CPU alone. Two samples: the first spins the pool up.
        want = BIO_ROUTE_CPU;
    } else if (c == 10u || c == 11u) {
        // The GPU alone. Also two: the first pays the shape's pipeline
        // compile, and by now the GPU has been running for eight calls.
        want = BIO_ROUTE_GPU;
    } else if (c < BIO_HETERO_PROBE_END) {
        // The split again, at the fraction the estimator converged to, so the
        // three routes are compared on one machine state.
        want = BIO_ROUTE_SPLIT;
    } else if ((c % BIO_HETERO_SPLIT_TICK) == 0u) {
        // Keep sampling the split while an arm has the call.
        want = BIO_ROUTE_SPLIT;
    } else {
        want = tr->route;
    }

    double frac = tr->gpu_frac;
    if (want == BIO_ROUTE_CPU) frac = 0.0;
    if (want == BIO_ROUTE_GPU) frac = 1.0;

    if (want == BIO_ROUTE_SPLIT) {
        uint32_t g = split_count(total, step, frac);
        if (g == 0u) return BIO_ROUTE_CPU; // cannot split 128B-disjointly
        *g_out = g;
    }
    return want;
}

bm_status bm_gpu_bio_create(void *device, void *queue, bm_bio_mode mode,
                            bm_gpu_bio **out, char *message,
                            size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_gpu_bio_create arguments");
        return BM_ERR_ARG;
    }
    *out = NULL;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
    if (dev != nil && q != nil && q.device != dev) {
        set_msg(message, message_size, "queue device does not match device");
        return BM_ERR_ARG;
    }
    if (dev == nil && q != nil) {
        dev = q.device;
    }
    if (dev == nil) {
        dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
    }
    if (q == nil) {
        q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "failed to create Metal queue");
            return BM_ERR_METAL;
        }
    }

    bio_gpu_cache *cache = get_bio_cache(dev, message, message_size);
    if (cache == NULL) {
        return BM_ERR_METAL;
    }

    id<MTLSharedEvent> ev = [dev newSharedEvent];
    id<MTLBuffer> ro_dummy =
        [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
    id<MTLBuffer> ssmall =
        [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
    BmBioScratchPool *epool = [[BmBioScratchPool alloc] init];
    if (ev == nil || ro_dummy == nil || ssmall == nil || epool == nil) {
        set_msg(message, message_size, "failed to allocate Metal bio state");
        return BM_ERR_METAL;
    }
    memset(ro_dummy.contents, 0, 256u);

    bm_gpu_bio *eng = (bm_gpu_bio *)calloc(1u, sizeof *eng);
    if (eng == NULL) {
        set_msg(message, message_size, "out of host memory");
        return BM_ERR_MEMORY;
    }
    eng->dev = dev;
    eng->queue = q;
    eng->event = ev;
    eng->signal = 0ull;
    eng->mode = mode;
    eng->pinned_split = 0.0f;
    eng->cache = cache;
    eng->encode_pool = epool;
    eng->ro_dummy_buf = ro_dummy;
    eng->shared_small = ssmall;
    pthread_mutex_init(&eng->lock, NULL);

    *out = eng;
    return BM_OK;
}

void bm_gpu_bio_free(bm_gpu_bio *eng)
{
    if (eng == NULL) return;
    pthread_mutex_destroy(&eng->lock);
    free(eng->cpu_tmp);
    eng->cpu_tmp = NULL;
    eng->cpu_tmp_cap = 0u;
    eng->dev = nil;
    eng->queue = nil;
    eng->event = nil;
    eng->exec_scratch = nil;
    eng->encode_pool = nil;
    eng->ro_dummy_buf = nil;
    eng->shared_small = nil;
    eng->shared_k_gpu = nil;
    free(eng);
}

bm_status bm_gpu_bio_set_split(bm_gpu_bio *eng, float gpu_frac)
{
    if (eng == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&eng->lock);
    eng->pinned_split = gpu_frac;
    pthread_mutex_unlock(&eng->lock);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Internal GPU Range Encoders (Zero Host Waits, Pre-Encoder TG Checks)
// ---------------------------------------------------------------------------

static int host_sw_dna_fast_check(const bm_bio_align_desc *desc,
                                  id<MTLBuffer> score_mat_buf,
                                  size_t score_mat_off, uint32_t *match_out,
                                  uint32_t *pen_out)
{
    if (desc->alphabet_size > 4u || desc->query_len > 512u ||
        desc->ref_len > 65535u || is_private_buf(score_mat_buf)) {
        return 0;
    }
    const int32_t *mat =
        (const int32_t *)((const uint8_t *)score_mat_buf.contents +
                          score_mat_off);
    uint32_t a = desc->alphabet_size;
    int32_t dval = mat[0];
    int32_t oval = (a > 1u) ? mat[1] : mat[0];
    if (dval < 0 || oval > 0) return 0;
    for (uint32_t i = 0u; i < a; i++) {
        for (uint32_t j = 0u; j < a; j++) {
            int32_t v = mat[i * a + j];
            if (i == j) {
                if (v != dval) return 0;
            } else {
                if (v != oval) return 0;
            }
        }
    }
    int64_t lmin = desc->query_len < desc->ref_len ? (int64_t)desc->query_len
                                                   : (int64_t)desc->ref_len;
    int64_t pen = -(int64_t)oval;
    int64_t go_ge = (int64_t)desc->gap_open + (int64_t)desc->gap_extend;
    if (pen > 16000 || go_ge > 32000 || lmin * (int64_t)dval + go_ge > 64000) {
        return 0;
    }
    *match_out = (uint32_t)dval;
    *pen_out = (uint32_t)pen;
    return 1;
}

static size_t align_scratch_bytes_needed(const bm_bio_align_desc *desc,
                                         uint32_t count, int is_nw,
                                         id<MTLBuffer> q_lens_buf,
                                         id<MTLBuffer> r_lens_buf,
                                         id<MTLBuffer> score_mat_buf,
                                         size_t score_mat_off)
{
    uint32_t m_u = 0u, p_u = 0u;
    if (!is_nw && q_lens_buf == nil && r_lens_buf == nil &&
        host_sw_dna_fast_check(desc, score_mat_buf, score_mat_off, &m_u,
                               &p_u)) {
        return 0u;
    }
    if (desc->query_len <= 256u) {
        return 256u; // dummy 256B binding for strip_buf (never written)
    }
    uint32_t n_sg = count < BIO_ALIGN_MAX_GEN_SG ? count : BIO_ALIGN_MAX_GEN_SG;
    if (n_sg < 1u) n_sg = 1u;
    return align256((size_t)n_sg * (size_t)desc->ref_len * 2u * sizeof(int32_t));
}

static bm_status encode_align_range(
    bm_gpu_bio *eng, id<MTLCommandBuffer> cb, const bm_bio_align_desc *desc,
    id<MTLBuffer> queries_buf, size_t queries_off, id<MTLBuffer> q_lens_buf,
    size_t q_lens_off, id<MTLBuffer> refs_buf, size_t refs_off,
    id<MTLBuffer> r_lens_buf, size_t r_lens_off, id<MTLBuffer> score_mat_buf,
    size_t score_mat_off, id<MTLBuffer> out_buf, size_t out_off,
    id<MTLBuffer> scratch_buf, uint32_t b_start, uint32_t b_end, int is_nw)
{
    if (b_start >= b_end) return BM_OK;
    const uint32_t count = b_end - b_start;
    const uint32_t qs =
        desc->query_stride == 0u ? desc->query_len : desc->query_stride;
    const uint32_t rs =
        desc->ref_stride == 0u ? desc->ref_len : desc->ref_stride;

    uint32_t m_u = 0u, p_u = 0u;
    int fast_dna =
        (!is_nw && q_lens_buf == nil && r_lens_buf == nil &&
         host_sw_dna_fast_check(desc, score_mat_buf, score_mat_off, &m_u,
                                &p_u));

    if (fast_dna) {
        id<MTLComputePipelineState> pso =
            (desc->query_len <= 160u)
                ? eng->cache->sw_dna_k5_x2
                : ((desc->query_len <= 256u) ? eng->cache->sw_dna_k8_x2
                                             : eng->cache->sw_dna_k16_x2);
        if (!pso_supports_tg(pso, 128u)) {
            return BM_ERR_UNSUPPORTED;
        }
        gpu_align_params ap = {
            .b_start = b_start,
            .b_end = b_end,
            .query_len = desc->query_len,
            .ref_len = desc->ref_len,
            .q_stride = qs,
            .r_stride = rs,
            .alpha = desc->alphabet_size,
            .is_nw = 0u,
            .gap_open = desc->gap_open,
            .gap_extend = desc->gap_extend,
            .has_qlens = 0u,
            .has_rlens = 0u,
            .match_u16 = m_u,
            .pen_u16 = p_u,
            .n_sg_grid = 0u,
            .pad0 = 0u,
        };
        uint32_t n_pairs_x2 = (count + 1u) / 2u;
        uint32_t ntgs = (n_pairs_x2 + 3u) / 4u;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:pso];
        [enc setBytes:&ap length:sizeof ap atIndex:0];
        [enc setBuffer:queries_buf offset:queries_off atIndex:1];
        [enc setBuffer:refs_buf offset:refs_off atIndex:2];
        [enc setBuffer:out_buf offset:out_off atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

    if (!pso_supports_tg(eng->cache->align_gen_sg, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }
    uint32_t n_sg = (desc->query_len <= 256u)
                        ? count
                        : (count < BIO_ALIGN_MAX_GEN_SG ? count
                                                        : BIO_ALIGN_MAX_GEN_SG);
    if (n_sg < 1u) n_sg = 1u;
    uint32_t ntgs = (n_sg + 3u) / 4u;
    gpu_align_params ap = {
        .b_start = b_start,
        .b_end = b_end,
        .query_len = desc->query_len,
        .ref_len = desc->ref_len,
        .q_stride = qs,
        .r_stride = rs,
        .alpha = desc->alphabet_size,
        .is_nw = is_nw ? 1u : 0u,
        .gap_open = desc->gap_open,
        .gap_extend = desc->gap_extend,
        .has_qlens = q_lens_buf != nil ? 1u : 0u,
        .has_rlens = r_lens_buf != nil ? 1u : 0u,
        .match_u16 = 0u,
        .pen_u16 = 0u,
        .n_sg_grid = n_sg,
        .pad0 = 0u,
    };
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    [enc setComputePipelineState:eng->cache->align_gen_sg];
    [enc setBytes:&ap length:sizeof ap atIndex:0];
    [enc setBuffer:queries_buf offset:queries_off atIndex:1];
    [enc setBuffer:(q_lens_buf != nil ? q_lens_buf : eng->ro_dummy_buf)
            offset:(q_lens_buf != nil ? q_lens_off : 0u)
           atIndex:2];
    [enc setBuffer:refs_buf offset:refs_off atIndex:3];
    [enc setBuffer:(r_lens_buf != nil ? r_lens_buf : eng->ro_dummy_buf)
            offset:(r_lens_buf != nil ? r_lens_off : 0u)
           atIndex:4];
    [enc setBuffer:score_mat_buf offset:score_mat_off atIndex:5];
    [enc setBuffer:scratch_buf offset:0u atIndex:6];
    [enc setBuffer:out_buf offset:out_off atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static size_t myers_scratch_bytes_needed(const bm_bio_myers_desc *desc,
                                         uint32_t count)
{
    if (desc->alphabet_size == 4u && desc->query_len <= 512u) {
        return 0u;
    }
    uint32_t w32 = (desc->query_len + 31u) / 32u;
    uint32_t grid = count < BIO_MYERS_MAX_GEN_TH ? count : BIO_MYERS_MAX_GEN_TH;
    if (grid < 1u) grid = 1u;
    return align256((size_t)grid * (size_t)w32 * 10u * sizeof(uint32_t));
}

static bm_status encode_myers_range(
    bm_gpu_bio *eng, id<MTLCommandBuffer> cb, const bm_bio_myers_desc *desc,
    id<MTLBuffer> queries_buf, size_t queries_off, id<MTLBuffer> q_lens_buf,
    size_t q_lens_off, id<MTLBuffer> refs_buf, size_t refs_off,
    id<MTLBuffer> r_lens_buf, size_t r_lens_off, id<MTLBuffer> out_buf,
    size_t out_off, id<MTLBuffer> scratch_buf, uint32_t b_start, uint32_t b_end)
{
    if (b_start >= b_end) return BM_OK;
    const uint32_t count = b_end - b_start;
    const uint32_t qs =
        desc->query_stride == 0u ? desc->query_len : desc->query_stride;
    const uint32_t rs =
        desc->ref_stride == 0u ? desc->ref_len : desc->ref_stride;
    const uint32_t w32 = (desc->query_len + 31u) / 32u;

    if (desc->alphabet_size == 4u && desc->query_len <= 512u) {
        id<MTLComputePipelineState> pso =
            (desc->query_len <= 128u)
                ? eng->cache->myers_dna_w4
                : ((desc->query_len <= 256u) ? eng->cache->myers_dna_w8
                                             : eng->cache->myers_dna_w16);
        uint32_t tg = 128u;
        uint32_t max_tg = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
        if (max_tg == 0u) return BM_ERR_UNSUPPORTED;
        if (tg > max_tg) tg = max_tg;
        gpu_myers_params mp = {
            .b_start = b_start,
            .b_end = b_end,
            .query_len = desc->query_len,
            .ref_len = desc->ref_len,
            .q_stride = qs,
            .r_stride = rs,
            .alpha = desc->alphabet_size,
            .mode = (uint32_t)desc->mode,
            .has_qlens = q_lens_buf != nil ? 1u : 0u,
            .has_rlens = r_lens_buf != nil ? 1u : 0u,
            .words32 = w32,
            .grid_threads = count,
        };
        uint32_t ntgs = (count + tg - 1u) / tg;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:pso];
        [enc setBytes:&mp length:sizeof mp atIndex:0];
        [enc setBuffer:queries_buf offset:queries_off atIndex:1];
        [enc setBuffer:(q_lens_buf != nil ? q_lens_buf : eng->ro_dummy_buf)
                offset:(q_lens_buf != nil ? q_lens_off : 0u)
               atIndex:2];
        [enc setBuffer:refs_buf offset:refs_off atIndex:3];
        [enc setBuffer:(r_lens_buf != nil ? r_lens_buf : eng->ro_dummy_buf)
                offset:(r_lens_buf != nil ? r_lens_off : 0u)
               atIndex:4];
        [enc setBuffer:out_buf offset:out_off atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

    id<MTLComputePipelineState> pso = eng->cache->myers_gen;
    uint32_t tg = 128u;
    uint32_t max_tg = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    if (max_tg == 0u) return BM_ERR_UNSUPPORTED;
    if (tg > max_tg) tg = max_tg;
    uint32_t grid = count < BIO_MYERS_MAX_GEN_TH ? count : BIO_MYERS_MAX_GEN_TH;
    if (grid < 1u) grid = 1u;
    uint32_t ntgs = (grid + tg - 1u) / tg;
    gpu_myers_params mp = {
        .b_start = b_start,
        .b_end = b_end,
        .query_len = desc->query_len,
        .ref_len = desc->ref_len,
        .q_stride = qs,
        .r_stride = rs,
        .alpha = desc->alphabet_size,
        .mode = (uint32_t)desc->mode,
        .has_qlens = q_lens_buf != nil ? 1u : 0u,
        .has_rlens = r_lens_buf != nil ? 1u : 0u,
        .words32 = w32,
        .grid_threads = grid,
    };
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    [enc setComputePipelineState:pso];
    [enc setBytes:&mp length:sizeof mp atIndex:0];
    [enc setBuffer:queries_buf offset:queries_off atIndex:1];
    [enc setBuffer:(q_lens_buf != nil ? q_lens_buf : eng->ro_dummy_buf)
            offset:(q_lens_buf != nil ? q_lens_off : 0u)
           atIndex:2];
    [enc setBuffer:refs_buf offset:refs_off atIndex:3];
    [enc setBuffer:(r_lens_buf != nil ? r_lens_buf : eng->ro_dummy_buf)
            offset:(r_lens_buf != nil ? r_lens_off : 0u)
           atIndex:4];
    [enc setBuffer:scratch_buf offset:0u atIndex:5];
    [enc setBuffer:out_buf offset:out_off atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(ntgs, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_minimizers_range(
    bm_gpu_bio *eng, id<MTLCommandBuffer> cb, const bm_bio_minimizer_desc *desc,
    id<MTLBuffer> seq_buf, size_t seq_off, id<MTLBuffer> out_buf,
    size_t out_off, id<MTLBuffer> count_buf, size_t count_off,
    id<MTLBuffer> scratch_buf, const bio_min_layout *lay, uint32_t w_start,
    uint32_t w_end)
{
    id<MTLBuffer> cnt_b = (count_buf != nil) ? count_buf : scratch_buf;
    size_t cnt_o = (count_buf != nil) ? count_off : lay->off_sink_cnt;

    if (w_start >= w_end) {
        if (!pso_supports_tg(eng->cache->zero_u32, 1u)) {
            return BM_ERR_UNSUPPORTED;
        }
        uint32_t one = 1u;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:eng->cache->zero_u32];
        [enc setBytes:&one length:sizeof one atIndex:0];
        [enc setBuffer:cnt_b offset:cnt_o atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

    int use_fast = (desc->w <= 64u);
    if (!pso_supports_tg(eng->cache->zero_u32, 256u) ||
        !pso_supports_tg(use_fast ? eng->cache->min_mark_fast
                                  : eng->cache->min_mark_gen,
                         256u) ||
        !pso_supports_tg(eng->cache->min_tile_pop, 128u) ||
        !pso_supports_tg(eng->cache->scan_chunks_u32, 256u) ||
        !pso_supports_tg(eng->cache->scan_global_u32, 256u) ||
        !pso_supports_tg(eng->cache->min_scatter, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    gpu_min_params mp = {
        .n_bases = desc->n_bases,
        .w = desc->w,
        .k = desc->k,
        .out_cap = desc->out_cap,
        .w_start = w_start,
        .w_end = w_end,
        .pos_start = lay->pos_start,
        .pos_end = lay->pos_end,
        .num_words = lay->num_words,
        .num_tiles = lay->num_tiles,
        .num_chunks = lay->num_chunks,
        .pad0 = 0u,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    // 1. Zero 1-bit is_min bitmask.
    uint32_t nw = lay->num_words;
    [enc setComputePipelineState:eng->cache->zero_u32];
    [enc setBytes:&nw length:sizeof nw atIndex:0];
    [enc setBuffer:scratch_buf offset:lay->off_is_min atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake((nw + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 2. Mark exact deduplicated minimizer positions.
    uint32_t n_win = w_end - w_start;
    if (use_fast) {
        uint32_t mark_tgs =
            (n_win + BIO_MIN_TILE_MARK - 1u) / BIO_MIN_TILE_MARK;
        [enc setComputePipelineState:eng->cache->min_mark_fast];
        [enc setBytes:&mp length:sizeof mp atIndex:0];
        [enc setBuffer:seq_buf offset:seq_off atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_is_min atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(mark_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else {
        uint32_t mark_tgs = (n_win + 255u) / 256u;
        [enc setComputePipelineState:eng->cache->min_mark_gen];
        [enc setBytes:&mp length:sizeof mp atIndex:0];
        [enc setBuffer:seq_buf offset:seq_off atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_is_min atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(mark_tgs, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    // 3. Per-4096-pos tile popcounts + two-level prefix scan -> exact count_buf.
    [enc setComputePipelineState:eng->cache->min_tile_pop];
    [enc setBytes:&mp length:sizeof mp atIndex:0];
    [enc setBuffer:scratch_buf offset:lay->off_is_min atIndex:1];
    [enc setBuffer:scratch_buf offset:lay->off_tile_cnt atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(lay->num_tiles, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

    uint32_t dims[2] = {lay->num_tiles, lay->num_chunks};
    [enc setComputePipelineState:eng->cache->scan_chunks_u32];
    [enc setBytes:dims length:sizeof dims atIndex:0];
    [enc setBuffer:scratch_buf offset:lay->off_tile_cnt atIndex:1];
    [enc setBuffer:scratch_buf offset:lay->off_chunk_sum atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(lay->num_chunks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t nc = lay->num_chunks;
    [enc setComputePipelineState:eng->cache->scan_global_u32];
    [enc setBytes:&nc length:sizeof nc atIndex:0];
    [enc setBuffer:scratch_buf offset:lay->off_chunk_sum atIndex:1];
    [enc setBuffer:cnt_b offset:cnt_o atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    // 4. Coalesced scatter of (hash, pos, strand) for set bits only.
    if (desc->out_cap > 0u) {
        id<MTLBuffer> ob = (out_buf != nil) ? out_buf : scratch_buf;
        size_t oo = (out_buf != nil) ? out_off : lay->off_sink_out;
        [enc setComputePipelineState:eng->cache->min_scatter];
        [enc setBytes:&mp length:sizeof mp atIndex:0];
        [enc setBuffer:seq_buf offset:seq_off atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_is_min atIndex:2];
        [enc setBuffer:scratch_buf offset:lay->off_tile_cnt atIndex:3];
        [enc setBuffer:scratch_buf offset:lay->off_chunk_sum atIndex:4];
        [enc setBuffer:cnt_b offset:cnt_o atIndex:5];
        [enc setBuffer:ob offset:oo atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(lay->num_tiles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_kmer_count_range(
    bm_gpu_bio *eng, id<MTLCommandBuffer> cb, const bm_bio_kmer_desc *desc,
    id<MTLBuffer> seq_buf, size_t seq_off, id<MTLBuffer> out_kmers_buf,
    size_t out_kmers_off, id<MTLBuffer> out_counts_buf, size_t out_counts_off,
    id<MTLBuffer> count_buf, size_t count_off, id<MTLBuffer> scratch_buf,
    const bio_kmer_layout *lay, uint32_t k_start, uint32_t k_end)
{
    id<MTLBuffer> cnt_b = (count_buf != nil) ? count_buf : scratch_buf;
    size_t cnt_o = (count_buf != nil) ? count_off : lay->off_sink_cnt;

    if (k_start >= k_end) {
        if (!pso_supports_tg(eng->cache->zero_u32, 1u)) {
            return BM_ERR_UNSUPPORTED;
        }
        uint32_t one = 1u;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return BM_ERR_METAL;
        [enc setComputePipelineState:eng->cache->zero_u32];
        [enc setBytes:&one length:sizeof one atIndex:0];
        [enc setBuffer:cnt_b offset:cnt_o atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(1u, 1u, 1u)];
        [enc endEncoding];
        return BM_OK;
    }

    // Check all fixed-stride 256-thread PSOs BEFORE opening encoder.
    if (!pso_supports_tg(eng->cache->scan_chunks_u32, 256u) ||
        !pso_supports_tg(eng->cache->scan_global_u32, 256u) ||
        !pso_supports_tg(eng->cache->rkv64_hist, 256u) ||
        !pso_supports_tg(eng->cache->rkv64_scan_chunks, 256u) ||
        !pso_supports_tg(eng->cache->rkv64_scan_global, 256u) ||
        !pso_supports_tg(eng->cache->rkv64_scatter, 256u) ||
        !pso_supports_tg(eng->cache->kmer_seg_count, 256u) ||
        !pso_supports_tg(eng->cache->kmer_seg_starts, 256u) ||
        !pso_supports_tg(eng->cache->kmer_seg_emit, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    if (lay->use_ht) {
        if (!pso_supports_tg(eng->cache->kmer_ht_init, 256u) ||
            !pso_supports_tg(eng->cache->kmer_ht_insert_u32, 256u) ||
            !pso_supports_tg(eng->cache->kmer_ht_count, 256u) ||
            !pso_supports_tg(eng->cache->kmer_ht_compact, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
    } else {
        if (!pso_supports_tg(eng->cache->kmer_valid_count, 256u) ||
            !pso_supports_tg(eng->cache->kmer_valid_extract, 256u)) {
            return BM_ERR_UNSUPPORTED;
        }
    }

    gpu_kmer_params kp = {
        .n_bases = desc->n_bases,
        .k = desc->k,
        .out_cap = desc->out_cap,
        .k_start = k_start,
        .k_end = k_end,
        .ht_cap = lay->ht_cap,
        .num_tiles = lay->extract_tiles,
        .num_chunks = lay->extract_chunks,
        .sort_n = lay->sort_n_max,
        .sort_shift = 0u,
        .sort_tiles = lay->sort_tiles,
        .sort_chunks = lay->sort_chunks,
        .sort_tpc = lay->sort_tpc,
    };

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    // Stage 1: Populate unsorted (k_a, c_a) and n_valid count.
    if (lay->use_ht) {
        [enc setComputePipelineState:eng->cache->kmer_ht_init];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_ht_k atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_ht_c atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((lay->ht_cap + 255u) / 256u, 1u,
                                              1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        uint32_t nk = k_end - k_start;
        [enc setComputePipelineState:eng->cache->kmer_ht_insert_u32];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:seq_buf offset:seq_off atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_ht_k atIndex:2];
        [enc setBuffer:scratch_buf offset:lay->off_ht_c atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((nk + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:eng->cache->kmer_ht_count];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_ht_k atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_tile_cnt atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(lay->extract_tiles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        uint32_t dims[2] = {lay->extract_tiles, lay->extract_chunks};
        [enc setComputePipelineState:eng->cache->scan_chunks_u32];
        [enc setBytes:dims length:sizeof dims atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_tile_cnt atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_chunk_sum atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(lay->extract_chunks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        uint32_t nc = lay->extract_chunks;
        [enc setComputePipelineState:eng->cache->scan_global_u32];
        [enc setBytes:&nc length:sizeof nc atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_chunk_sum atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_n_valid atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:eng->cache->kmer_ht_compact];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_ht_k atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_ht_c atIndex:2];
        [enc setBuffer:scratch_buf offset:lay->off_tile_cnt atIndex:3];
        [enc setBuffer:scratch_buf offset:lay->off_chunk_sum atIndex:4];
        [enc setBuffer:scratch_buf offset:lay->off_n_valid atIndex:5];
        [enc setBuffer:scratch_buf offset:lay->off_k_a atIndex:6];
        [enc setBuffer:scratch_buf offset:lay->off_c_a atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(lay->extract_tiles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:eng->cache->kmer_valid_count];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:seq_buf offset:seq_off atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_tile_cnt atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(lay->extract_tiles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        uint32_t dims[2] = {lay->extract_tiles, lay->extract_chunks};
        [enc setComputePipelineState:eng->cache->scan_chunks_u32];
        [enc setBytes:dims length:sizeof dims atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_tile_cnt atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_chunk_sum atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(lay->extract_chunks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        uint32_t nc = lay->extract_chunks;
        [enc setComputePipelineState:eng->cache->scan_global_u32];
        [enc setBytes:&nc length:sizeof nc atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_chunk_sum atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_n_valid atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:eng->cache->kmer_valid_extract];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:seq_buf offset:seq_off atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_tile_cnt atIndex:2];
        [enc setBuffer:scratch_buf offset:lay->off_chunk_sum atIndex:3];
        [enc setBuffer:scratch_buf offset:lay->off_n_valid atIndex:4];
        [enc setBuffer:scratch_buf offset:lay->off_k_a atIndex:5];
        [enc setBuffer:scratch_buf offset:lay->off_c_a atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(lay->extract_tiles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    // Stage 2: Exact ceil(2*k / 8) passes of 8-bit LSD radix sort ascending.
    uint32_t n_passes = (2u * desc->k + 7u) / 8u;
    size_t cur_k = lay->off_k_a, cur_c = lay->off_c_a;
    size_t nxt_k = lay->off_k_b, nxt_c = lay->off_c_b;
    for (uint32_t pass = 0u; pass < n_passes; pass++) {
        kp.sort_shift = pass * 8u;
        [enc setComputePipelineState:eng->cache->rkv64_hist];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_n_valid atIndex:1];
        [enc setBuffer:scratch_buf offset:cur_k atIndex:2];
        [enc setBuffer:scratch_buf offset:lay->off_th atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_tiles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:eng->cache->rkv64_scan_chunks];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_th atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_cs atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_chunks, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:eng->cache->rkv64_scan_global];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_cs atIndex:1];
        [enc setBuffer:scratch_buf offset:lay->off_boff atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        [enc setComputePipelineState:eng->cache->rkv64_scatter];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_n_valid atIndex:1];
        [enc setBuffer:scratch_buf offset:cur_k atIndex:2];
        [enc setBuffer:scratch_buf offset:cur_c atIndex:3];
        [enc setBuffer:scratch_buf offset:lay->off_th atIndex:4];
        [enc setBuffer:scratch_buf offset:lay->off_cs atIndex:5];
        [enc setBuffer:scratch_buf offset:lay->off_boff atIndex:6];
        [enc setBuffer:scratch_buf offset:nxt_k atIndex:7];
        [enc setBuffer:scratch_buf offset:nxt_c atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_tiles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        size_t tk = cur_k; cur_k = nxt_k; nxt_k = tk;
        size_t tc = cur_c; cur_c = nxt_c; nxt_c = tc;
    }

    // Stage 3: Segmented RLE reduction -> exact ascending (out_k, out_c) & count.
    [enc setComputePipelineState:eng->cache->kmer_seg_count];
    [enc setBytes:&kp length:sizeof kp atIndex:0];
    [enc setBuffer:scratch_buf offset:lay->off_n_valid atIndex:1];
    [enc setBuffer:scratch_buf offset:cur_k atIndex:2];
    [enc setBuffer:scratch_buf offset:lay->off_tile_cnt atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(lay->sort_tiles, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t sdims[2] = {lay->sort_tiles, lay->seg_chunks};
    [enc setComputePipelineState:eng->cache->scan_chunks_u32];
    [enc setBytes:sdims length:sizeof sdims atIndex:0];
    [enc setBuffer:scratch_buf offset:lay->off_tile_cnt atIndex:1];
    [enc setBuffer:scratch_buf offset:lay->off_chunk_sum atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(lay->seg_chunks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    uint32_t snc = lay->seg_chunks;
    [enc setComputePipelineState:eng->cache->scan_global_u32];
    [enc setBytes:&snc length:sizeof snc atIndex:0];
    [enc setBuffer:scratch_buf offset:lay->off_chunk_sum atIndex:1];
    [enc setBuffer:cnt_b offset:cnt_o atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

    if (desc->out_cap > 0u) {
        [enc setComputePipelineState:eng->cache->kmer_seg_starts];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_n_valid atIndex:1];
        [enc setBuffer:scratch_buf offset:cur_k atIndex:2];
        [enc setBuffer:scratch_buf offset:lay->off_tile_cnt atIndex:3];
        [enc setBuffer:scratch_buf offset:lay->off_chunk_sum atIndex:4];
        [enc setBuffer:cnt_b offset:cnt_o atIndex:5];
        [enc setBuffer:scratch_buf offset:lay->off_seg_pos atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(lay->sort_tiles, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        id<MTLBuffer> okb =
            (out_kmers_buf != nil) ? out_kmers_buf : scratch_buf;
        size_t oko = (out_kmers_buf != nil) ? out_kmers_off : lay->off_sink_k;
        id<MTLBuffer> ocb =
            (out_counts_buf != nil) ? out_counts_buf : scratch_buf;
        size_t oco = (out_counts_buf != nil) ? out_counts_off : lay->off_sink_c;

        uint32_t emit_n =
            desc->out_cap < lay->sort_n_max ? desc->out_cap : lay->sort_n_max;
        [enc setComputePipelineState:eng->cache->kmer_seg_emit];
        [enc setBytes:&kp length:sizeof kp atIndex:0];
        [enc setBuffer:scratch_buf offset:lay->off_n_valid atIndex:1];
        [enc setBuffer:cnt_b offset:cnt_o atIndex:2];
        [enc setBuffer:scratch_buf offset:lay->off_seg_pos atIndex:3];
        [enc setBuffer:scratch_buf offset:cur_k atIndex:4];
        [enc setBuffer:scratch_buf offset:cur_c atIndex:5];
        [enc setBuffer:okb offset:oko atIndex:6];
        [enc setBuffer:ocb offset:oco atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((emit_n + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    [enc endEncoding];
    return BM_OK;
}

static bm_status encode_fm_count_range(
    bm_gpu_bio *eng, id<MTLCommandBuffer> cb, const bm_bio_fm_count_desc *desc,
    id<MTLBuffer> index_buf, size_t index_off, id<MTLBuffer> reads_buf,
    size_t reads_off, id<MTLBuffer> read_lens_buf, size_t read_lens_off,
    id<MTLBuffer> out_buf, size_t out_off, uint32_t r_start, uint32_t r_end)
{
    if (r_start >= r_end) return BM_OK;
    id<MTLComputePipelineState> pso = eng->cache->fm_count;
    uint32_t tg = 256u;
    uint32_t max_tg = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    if (max_tg == 0u) return BM_ERR_UNSUPPORTED;
    if (tg > max_tg) tg = max_tg;

    uint32_t count = r_end - r_start;
    uint32_t rs =
        desc->read_stride == 0u ? desc->read_len : desc->read_stride;
    gpu_fm_params fp = {
        .r_start = r_start,
        .r_end = r_end,
        .read_len = desc->read_len,
        .read_stride = rs,
        .ref_len = desc->ref_len,
        .has_rlens = read_lens_buf != nil ? 1u : 0u,
        .pad0 = 0u,
        .pad1 = 0u,
    };
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    [enc setComputePipelineState:pso];
    [enc setBytes:&fp length:sizeof fp atIndex:0];
    [enc setBuffer:index_buf offset:index_off atIndex:1];
    [enc setBuffer:reads_buf offset:reads_off atIndex:2];
    [enc setBuffer:(read_lens_buf != nil ? read_lens_buf : eng->ro_dummy_buf)
            offset:(read_lens_buf != nil ? read_lens_off : 0u)
           atIndex:3];
    [enc setBuffer:out_buf offset:out_off atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((count + tg - 1u) / tg, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
    [enc endEncoding];
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Public Composable Single-CB _encode APIs (Per-Slot MTLSharedEvent Pool)
// ---------------------------------------------------------------------------

static bm_status bio_align_encode_common(
    bm_gpu_bio *eng, void *command_buffer, const bm_bio_align_desc *desc,
    void *queries_buf, size_t queries_off, void *q_lens_buf, size_t q_lens_off,
    void *refs_buf, size_t refs_off, void *r_lens_buf, size_t r_lens_off,
    void *score_mat_buf, size_t score_mat_off, void *out_buf, size_t out_off,
    int is_nw)
{
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_bio_align_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)queries_buf;
    id<MTLBuffer> qlb = (__bridge id<MTLBuffer>)q_lens_buf;
    id<MTLBuffer> rb = (__bridge id<MTLBuffer>)refs_buf;
    id<MTLBuffer> rlb = (__bridge id<MTLBuffer>)r_lens_buf;
    id<MTLBuffer> smb = (__bridge id<MTLBuffer>)score_mat_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;

    size_t qs = desc->query_stride == 0u ? desc->query_len : desc->query_stride;
    size_t rs = desc->ref_stride == 0u ? desc->ref_len : desc->ref_stride;
    size_t q_bytes = (size_t)desc->batch * qs;
    size_t r_bytes = (size_t)desc->batch * rs;
    size_t m_bytes =
        (size_t)desc->alphabet_size * desc->alphabet_size * sizeof(int32_t);
    size_t o_bytes = (size_t)desc->batch * sizeof(bm_bio_align_result);
    size_t l_bytes = (size_t)desc->batch * sizeof(uint32_t);

    if (!check_range(qb, queries_off, q_bytes, 1u) ||
        !check_range(rb, refs_off, r_bytes, 1u) ||
        !check_range(smb, score_mat_off, m_bytes, 4u) ||
        !check_range(ob, out_off, o_bytes, 4u) ||
        (qlb != nil && !check_range(qlb, q_lens_off, l_bytes, 4u)) ||
        (rlb != nil && !check_range(rlb, r_lens_off, l_bytes, 4u))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(ob, out_off, o_bytes, qb, queries_off, q_bytes) ||
        bufs_overlap(ob, out_off, o_bytes, rb, refs_off, r_bytes) ||
        bufs_overlap(ob, out_off, o_bytes, smb, score_mat_off, m_bytes) ||
        bufs_overlap(ob, out_off, o_bytes, qlb, q_lens_off, l_bytes) ||
        bufs_overlap(ob, out_off, o_bytes, rlb, r_lens_off, l_bytes)) {
        return BM_ERR_ARG;
    }

    size_t sc_bytes = align_scratch_bytes_needed(
        desc, desc->batch, is_nw, qlb, rlb, smb, score_mat_off);
    BmBioScratch *sc = nil;
    if (sc_bytes > 0u) {
        sc = [eng->encode_pool borrowForDevice:eng->dev bytes:sc_bytes];
        if (sc == nil) return BM_ERR_METAL;
    }
    st = encode_align_range(eng, cb, desc, qb, queries_off, qlb, q_lens_off, rb,
                            refs_off, rlb, r_lens_off, smb, score_mat_off, ob,
                            out_off, sc != nil ? sc.privBuf : nil, 0u,
                            desc->batch, is_nw);
    if (sc != nil) {
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
    }
    return st;
}

bm_status bm_gpu_bio_sw_score_encode(
    bm_gpu_bio *eng, void *command_buffer, const bm_bio_align_desc *desc,
    void *queries_buf, size_t queries_off, void *q_lens_buf, size_t q_lens_off,
    void *refs_buf, size_t refs_off, void *r_lens_buf, size_t r_lens_off,
    void *score_mat_buf, size_t score_mat_off, void *out_buf, size_t out_off)
{
    return bio_align_encode_common(eng, command_buffer, desc, queries_buf,
                                   queries_off, q_lens_buf, q_lens_off,
                                   refs_buf, refs_off, r_lens_buf, r_lens_off,
                                   score_mat_buf, score_mat_off, out_buf,
                                   out_off, 0);
}

bm_status bm_gpu_bio_nw_score_encode(
    bm_gpu_bio *eng, void *command_buffer, const bm_bio_align_desc *desc,
    void *queries_buf, size_t queries_off, void *q_lens_buf, size_t q_lens_off,
    void *refs_buf, size_t refs_off, void *r_lens_buf, size_t r_lens_off,
    void *score_mat_buf, size_t score_mat_off, void *out_buf, size_t out_off)
{
    return bio_align_encode_common(eng, command_buffer, desc, queries_buf,
                                   queries_off, q_lens_buf, q_lens_off,
                                   refs_buf, refs_off, r_lens_buf, r_lens_off,
                                   score_mat_buf, score_mat_off, out_buf,
                                   out_off, 1);
}

bm_status bm_gpu_bio_myers_ed_encode(
    bm_gpu_bio *eng, void *command_buffer, const bm_bio_myers_desc *desc,
    void *queries_buf, size_t queries_off, void *q_lens_buf, size_t q_lens_off,
    void *refs_buf, size_t refs_off, void *r_lens_buf, size_t r_lens_off,
    void *out_buf, size_t out_off)
{
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_bio_myers_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)queries_buf;
    id<MTLBuffer> qlb = (__bridge id<MTLBuffer>)q_lens_buf;
    id<MTLBuffer> rb = (__bridge id<MTLBuffer>)refs_buf;
    id<MTLBuffer> rlb = (__bridge id<MTLBuffer>)r_lens_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;

    size_t qs = desc->query_stride == 0u ? desc->query_len : desc->query_stride;
    size_t rs = desc->ref_stride == 0u ? desc->ref_len : desc->ref_stride;
    size_t q_bytes = (size_t)desc->batch * qs;
    size_t r_bytes = (size_t)desc->batch * rs;
    size_t o_bytes = (size_t)desc->batch * sizeof(bm_bio_myers_result);
    size_t l_bytes = (size_t)desc->batch * sizeof(uint32_t);

    if (!check_range(qb, queries_off, q_bytes, 1u) ||
        !check_range(rb, refs_off, r_bytes, 1u) ||
        !check_range(ob, out_off, o_bytes, 4u) ||
        (qlb != nil && !check_range(qlb, q_lens_off, l_bytes, 4u)) ||
        (rlb != nil && !check_range(rlb, r_lens_off, l_bytes, 4u))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(ob, out_off, o_bytes, qb, queries_off, q_bytes) ||
        bufs_overlap(ob, out_off, o_bytes, rb, refs_off, r_bytes) ||
        bufs_overlap(ob, out_off, o_bytes, qlb, q_lens_off, l_bytes) ||
        bufs_overlap(ob, out_off, o_bytes, rlb, r_lens_off, l_bytes)) {
        return BM_ERR_ARG;
    }

    size_t sc_bytes = myers_scratch_bytes_needed(desc, desc->batch);
    BmBioScratch *sc = nil;
    if (sc_bytes > 0u) {
        sc = [eng->encode_pool borrowForDevice:eng->dev bytes:sc_bytes];
        if (sc == nil) return BM_ERR_METAL;
    }
    st = encode_myers_range(eng, cb, desc, qb, queries_off, qlb, q_lens_off, rb,
                            refs_off, rlb, r_lens_off, ob, out_off,
                            sc != nil ? sc.privBuf : nil, 0u, desc->batch);
    if (sc != nil) {
        if (st == BM_OK) {
            uint64_t next_sig = sc.doneSig + 1ull;
            sc.doneSig = next_sig;
            [cb encodeSignalEvent:sc.doneEvent value:next_sig];
        }
        [eng->encode_pool recycle:sc];
    }
    return st;
}

bm_status bm_gpu_bio_minimizers_encode(bm_gpu_bio *eng, void *command_buffer,
                                       const bm_bio_minimizer_desc *desc,
                                       void *seq_buf, size_t seq_off,
                                       void *out_buf, size_t out_off,
                                       void *count_buf, size_t count_off)
{
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_bio_minimizer_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)seq_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    id<MTLBuffer> cntb = (__bridge id<MTLBuffer>)count_buf;

    size_t o_bytes = (size_t)desc->out_cap * sizeof(bm_bio_minimizer);
    if (!check_range(sb, seq_off, desc->n_bases, 1u) ||
        (desc->out_cap > 0u && !check_range(ob, out_off, o_bytes, 8u)) ||
        (cntb != nil &&
         !check_range(cntb, count_off, BM_BIO_COUNT_U32_BYTES, 4u))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(ob, out_off, o_bytes, sb, seq_off, desc->n_bases) ||
        bufs_overlap(cntb, count_off, BM_BIO_COUNT_U32_BYTES, sb, seq_off,
                     desc->n_bases) ||
        bufs_overlap(ob, out_off, o_bytes, cntb, count_off,
                     BM_BIO_COUNT_U32_BYTES)) {
        return BM_ERR_ARG;
    }

    uint64_t need = (uint64_t)desc->k + (uint64_t)desc->w - 1ull;
    uint32_t n_win =
        ((uint64_t)desc->n_bases < need)
            ? 0u
            : (uint32_t)((uint64_t)desc->n_bases - need + 1ull);
    bio_min_layout lay = make_min_layout(0u, n_win, desc->w);

    BmBioScratch *sc =
        [eng->encode_pool borrowForDevice:eng->dev bytes:lay.total];
    if (sc == nil) return BM_ERR_METAL;

    st = encode_minimizers_range(eng, cb, desc, sb, seq_off, ob, out_off, cntb,
                                 count_off, sc.privBuf, &lay, 0u, n_win);
    if (st == BM_OK) {
        uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [eng->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_bio_kmer_count_encode(
    bm_gpu_bio *eng, void *command_buffer, const bm_bio_kmer_desc *desc,
    void *seq_buf, size_t seq_off, void *out_kmers_buf, size_t out_kmers_off,
    void *out_counts_buf, size_t out_counts_off, void *count_buf,
    size_t count_off)
{
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_bio_kmer_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)seq_buf;
    id<MTLBuffer> okb = (__bridge id<MTLBuffer>)out_kmers_buf;
    id<MTLBuffer> ocb = (__bridge id<MTLBuffer>)out_counts_buf;
    id<MTLBuffer> cntb = (__bridge id<MTLBuffer>)count_buf;

    size_t ok_bytes = (size_t)desc->out_cap * sizeof(uint64_t);
    size_t oc_bytes = (size_t)desc->out_cap * sizeof(uint32_t);
    if (!check_range(sb, seq_off, desc->n_bases, 1u) ||
        (desc->out_cap > 0u &&
         (!check_range(okb, out_kmers_off, ok_bytes, 8u) ||
          !check_range(ocb, out_counts_off, oc_bytes, 4u))) ||
        (cntb != nil &&
         !check_range(cntb, count_off, BM_BIO_COUNT_U32_BYTES, 4u))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(okb, out_kmers_off, ok_bytes, ocb, out_counts_off,
                     oc_bytes) ||
        bufs_overlap(okb, out_kmers_off, ok_bytes, sb, seq_off,
                     desc->n_bases) ||
        bufs_overlap(ocb, out_counts_off, oc_bytes, sb, seq_off,
                     desc->n_bases) ||
        bufs_overlap(cntb, count_off, BM_BIO_COUNT_U32_BYTES, sb, seq_off,
                     desc->n_bases) ||
        bufs_overlap(cntb, count_off, BM_BIO_COUNT_U32_BYTES, okb,
                     out_kmers_off, ok_bytes) ||
        bufs_overlap(cntb, count_off, BM_BIO_COUNT_U32_BYTES, ocb,
                     out_counts_off, oc_bytes)) {
        return BM_ERR_ARG;
    }

    uint32_t n_kmers =
        (desc->n_bases < desc->k) ? 0u : (desc->n_bases - desc->k + 1u);
    bio_kmer_layout lay = make_kmer_layout(n_kmers, desc->k);

    BmBioScratch *sc =
        [eng->encode_pool borrowForDevice:eng->dev bytes:lay.total];
    if (sc == nil) return BM_ERR_METAL;

    st = encode_kmer_count_range(eng, cb, desc, sb, seq_off, okb, out_kmers_off,
                                 ocb, out_counts_off, cntb, count_off,
                                 sc.privBuf, &lay, 0u, n_kmers);
    if (st == BM_OK) {
        uint64_t next_sig = sc.doneSig + 1ull;
        sc.doneSig = next_sig;
        [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    }
    [eng->encode_pool recycle:sc];
    return st;
}

bm_status bm_gpu_bio_fm_count_encode(
    bm_gpu_bio *eng, void *command_buffer, const bm_bio_fm_count_desc *desc,
    void *index_buf, size_t index_off, void *reads_buf, size_t reads_off,
    void *read_lens_buf, size_t read_lens_off, void *out_buf, size_t out_off)
{
    if (eng == NULL || command_buffer == NULL) return BM_ERR_ARG;
    bm_status st = bm_bio_fm_count_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)command_buffer;
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)index_buf;
    id<MTLBuffer> rb = (__bridge id<MTLBuffer>)reads_buf;
    id<MTLBuffer> rlb = (__bridge id<MTLBuffer>)read_lens_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;

    size_t idx_need = bm_bio_fm_index_bytes(desc->ref_len);
    size_t rs = desc->read_stride == 0u ? desc->read_len : desc->read_stride;
    size_t r_bytes = (size_t)desc->n_reads * rs;
    size_t o_bytes = (size_t)desc->n_reads * sizeof(bm_bio_fm_interval);
    size_t l_bytes = (size_t)desc->n_reads * sizeof(uint32_t);

    if (idx_need == 0u || !check_range(ib, index_off, idx_need, 8u) ||
        !check_range(rb, reads_off, r_bytes, 1u) ||
        !check_range(ob, out_off, o_bytes, 4u) ||
        (rlb != nil && !check_range(rlb, read_lens_off, l_bytes, 4u))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(ob, out_off, o_bytes, ib, index_off, idx_need) ||
        bufs_overlap(ob, out_off, o_bytes, rb, reads_off, r_bytes) ||
        bufs_overlap(ob, out_off, o_bytes, rlb, read_lens_off, l_bytes)) {
        return BM_ERR_ARG;
    }

    // Validate header on host when index_buf is shared; private index buffers
    // execute directly on GPU.
    if (!is_private_buf(ib)) {
        const bm_bio_fm_header *hdr =
            (const bm_bio_fm_header *)((const uint8_t *)ib.contents +
                                       index_off);
        uint32_t exp_b = ((desc->ref_len + 1u) >> 6) + 1u;
        if (hdr->ref_len != desc->ref_len || hdr->num_blocks != exp_b ||
            hdr->primary_idx > desc->ref_len) {
            return BM_ERR_FORMAT;
        }
    }

    return encode_fm_count_range(eng, cb, desc, ib, index_off, rb, reads_off,
                                 rlb, read_lens_off, ob, out_off, 0u,
                                 desc->n_reads);
}

// ---------------------------------------------------------------------------
// Public Blocking Execution APIs (CPU / GPU / HETERO / AUTO)
// ---------------------------------------------------------------------------

static bm_status bio_align_blocking(bm_gpu_bio *eng,
                                    const bm_bio_align_desc *desc,
                                    void *queries_buf, void *q_lens_buf,
                                    void *refs_buf, void *r_lens_buf,
                                    void *score_mat_buf, void *out_buf,
                                    int is_nw, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    if (eng == NULL) return BM_ERR_ARG;
    bm_status st = bm_bio_align_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)queries_buf;
    id<MTLBuffer> qlb = (__bridge id<MTLBuffer>)q_lens_buf;
    id<MTLBuffer> rb = (__bridge id<MTLBuffer>)refs_buf;
    id<MTLBuffer> rlb = (__bridge id<MTLBuffer>)r_lens_buf;
    id<MTLBuffer> smb = (__bridge id<MTLBuffer>)score_mat_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;

    size_t qs = desc->query_stride == 0u ? desc->query_len : desc->query_stride;
    size_t rs = desc->ref_stride == 0u ? desc->ref_len : desc->ref_stride;
    size_t q_bytes = (size_t)desc->batch * qs;
    size_t r_bytes = (size_t)desc->batch * rs;
    size_t m_bytes =
        (size_t)desc->alphabet_size * desc->alphabet_size * sizeof(int32_t);
    size_t o_bytes = (size_t)desc->batch * sizeof(bm_bio_align_result);
    size_t l_bytes = (size_t)desc->batch * sizeof(uint32_t);

    if (!check_range(qb, 0u, q_bytes, 1u) ||
        !check_range(rb, 0u, r_bytes, 1u) ||
        !check_range(smb, 0u, m_bytes, 4u) ||
        !check_range(ob, 0u, o_bytes, 4u) ||
        (qlb != nil && !check_range(qlb, 0u, l_bytes, 4u)) ||
        (rlb != nil && !check_range(rlb, 0u, l_bytes, 4u))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(ob, 0u, o_bytes, qb, 0u, q_bytes) ||
        bufs_overlap(ob, 0u, o_bytes, rb, 0u, r_bytes) ||
        bufs_overlap(ob, 0u, o_bytes, smb, 0u, m_bytes) ||
        bufs_overlap(ob, 0u, o_bytes, qlb, 0u, l_bytes) ||
        bufs_overlap(ob, 0u, o_bytes, rlb, 0u, l_bytes)) {
        return BM_ERR_ARG;
    }

    int any_priv = is_private_buf(qb) || is_private_buf(rb) ||
                   is_private_buf(smb) || is_private_buf(ob) ||
                   is_private_buf(qlb) || is_private_buf(rlb);
    if (any_priv &&
        (eng->mode == BM_BIO_CPU || eng->mode == BM_BIO_HETERO)) {
        return BM_ERR_ARG;
    }

    bm_bio_mode run_mode = eng->mode;
    uint64_t total_cells = (uint64_t)desc->batch * (uint64_t)desc->query_len *
                           (uint64_t)desc->ref_len;
    if (run_mode == BM_BIO_AUTO) {
        if (any_priv) {
            run_mode = BM_BIO_GPU;
        } else if (total_cells < 4000000ull) {
            run_mode = BM_BIO_CPU;
        } else if (desc->batch >= 512u && total_cells >= 200000000ull) {
            run_mode = BM_BIO_HETERO;
        } else {
            run_mode = BM_BIO_GPU;
        }
    }

    if (run_mode == BM_BIO_CPU) {
        return bm_cpu_bio_align_range(
            desc, (const uint8_t *)qb.contents,
            qlb != nil ? (const uint32_t *)qlb.contents : NULL,
            (const uint8_t *)rb.contents,
            rlb != nil ? (const uint32_t *)rlb.contents : NULL,
            (const int32_t *)smb.contents, (bm_bio_align_result *)ob.contents,
            0u, desc->batch, is_nw, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    int kind = is_nw ? 1 : 0;
    uint32_t step = cacheline_step_u32(sizeof(bm_bio_align_result)); // 8 pairs
    uint64_t key = ((uint64_t)desc->batch << 32) ^
                   ((uint64_t)desc->query_len << 16) ^ (uint64_t)desc->ref_len ^
                   ((uint64_t)desc->alphabet_size << 56);
    uint32_t g_n = desc->batch;
    int route = BIO_ROUTE_GPU;
    uint64_t t_call0 = bm_cpu_now_ns();
    if (run_mode == BM_BIO_HETERO) {
        route = bio_hetero_plan(eng, kind, key, desc->batch, step, &g_n);
    }

    if (route == BIO_ROUTE_CPU) {
        bm_status cst = bm_cpu_bio_align_range(
            desc, (const uint8_t *)qb.contents,
            qlb != nil ? (const uint32_t *)qlb.contents : NULL,
            (const uint8_t *)rb.contents,
            rlb != nil ? (const uint32_t *)rlb.contents : NULL,
            (const int32_t *)smb.contents, (bm_bio_align_result *)ob.contents,
            0u, desc->batch, is_nw, 0u);
        if (cst == BM_OK) {
            record_arm(eng, kind, key, BIO_ROUTE_CPU, t_call0, bm_cpu_now_ns());
        }
        pthread_mutex_unlock(&eng->lock);
        return cst;
    }

    size_t sc_bytes =
        align_scratch_bytes_needed(desc, g_n, is_nw, qlb, rlb, smb, 0u);
    st = ensure_exec_scratch_locked(eng, sc_bytes);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_align_range(
        eng, cb, desc, qb, 0u, qlb, 0u, rb, 0u, rlb, 0u, smb, 0u, ob, 0u,
        sc_bytes > 0u ? eng->exec_scratch.privBuf : nil, 0u, g_n, is_nw);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    if (g_n == desc->batch) {
        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        if (st == BM_OK && run_mode == BM_BIO_HETERO) {
            record_arm(eng, kind, key, BIO_ROUTE_GPU, t_call0, bm_cpu_now_ns());
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    // Concurrent BM_BIO_HETERO: GPU [0, g_n), 10-core CPU [g_n, batch).
    int cal_wait = want_hetero_cal_wait(eng, kind, key, gpu_ns_out);
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++eng->signal;
        [cb encodeSignalEvent:eng->event value:sig];
    }
    uint64_t t_commit = bm_cpu_now_ns();
    [cb commit];

    uint64_t t_cpu0 = bm_cpu_now_ns();
    bm_status cst = bm_cpu_bio_align_range(
        desc, (const uint8_t *)qb.contents,
        qlb != nil ? (const uint32_t *)qlb.contents : NULL,
        (const uint8_t *)rb.contents,
        rlb != nil ? (const uint32_t *)rlb.contents : NULL,
        (const int32_t *)smb.contents, (bm_bio_align_result *)ob.contents, g_n,
        desc->batch, is_nw, 0u);
    uint64_t t_cpu1 = bm_cpu_now_ns();

    bm_status gst = BM_OK;
    if (cal_wait) {
        [cb waitUntilCompleted];
        gst = (cb.status == MTLCommandBufferStatusCompleted) ? BM_OK
                                                             : BM_ERR_GPU;
    } else {
        gst = wait_event_spin(eng, cb, sig);
    }
    uint64_t t_wake = bm_cpu_now_ns();

    if (gst == BM_OK && cst == BM_OK) {
        record_hetero_timing(eng, kind, key, g_n,
                             desc->batch - g_n, cal_wait, cb, t_commit, t_cpu0,
                             t_cpu1, t_wake, t_call0, gpu_ns_out);
    }
    pthread_mutex_unlock(&eng->lock);
    return gst != BM_OK ? gst : cst;
}

bm_status bm_gpu_bio_sw_score(bm_gpu_bio *eng, const bm_bio_align_desc *desc,
                              void *queries_buf, void *q_lens_buf,
                              void *refs_buf, void *r_lens_buf,
                              void *score_mat_buf, void *out_buf,
                              double *gpu_ns_out)
{
    return bio_align_blocking(eng, desc, queries_buf, q_lens_buf, refs_buf,
                              r_lens_buf, score_mat_buf, out_buf, 0,
                              gpu_ns_out);
}

bm_status bm_gpu_bio_nw_score(bm_gpu_bio *eng, const bm_bio_align_desc *desc,
                              void *queries_buf, void *q_lens_buf,
                              void *refs_buf, void *r_lens_buf,
                              void *score_mat_buf, void *out_buf,
                              double *gpu_ns_out)
{
    return bio_align_blocking(eng, desc, queries_buf, q_lens_buf, refs_buf,
                              r_lens_buf, score_mat_buf, out_buf, 1,
                              gpu_ns_out);
}

bm_status bm_gpu_bio_myers_ed(bm_gpu_bio *eng, const bm_bio_myers_desc *desc,
                              void *queries_buf, void *q_lens_buf,
                              void *refs_buf, void *r_lens_buf, void *out_buf,
                              double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    if (eng == NULL) return BM_ERR_ARG;
    bm_status st = bm_bio_myers_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLBuffer> qb = (__bridge id<MTLBuffer>)queries_buf;
    id<MTLBuffer> qlb = (__bridge id<MTLBuffer>)q_lens_buf;
    id<MTLBuffer> rb = (__bridge id<MTLBuffer>)refs_buf;
    id<MTLBuffer> rlb = (__bridge id<MTLBuffer>)r_lens_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;

    size_t qs = desc->query_stride == 0u ? desc->query_len : desc->query_stride;
    size_t rs = desc->ref_stride == 0u ? desc->ref_len : desc->ref_stride;
    size_t q_bytes = (size_t)desc->batch * qs;
    size_t r_bytes = (size_t)desc->batch * rs;
    size_t o_bytes = (size_t)desc->batch * sizeof(bm_bio_myers_result);
    size_t l_bytes = (size_t)desc->batch * sizeof(uint32_t);

    if (!check_range(qb, 0u, q_bytes, 1u) ||
        !check_range(rb, 0u, r_bytes, 1u) ||
        !check_range(ob, 0u, o_bytes, 4u) ||
        (qlb != nil && !check_range(qlb, 0u, l_bytes, 4u)) ||
        (rlb != nil && !check_range(rlb, 0u, l_bytes, 4u))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(ob, 0u, o_bytes, qb, 0u, q_bytes) ||
        bufs_overlap(ob, 0u, o_bytes, rb, 0u, r_bytes) ||
        bufs_overlap(ob, 0u, o_bytes, qlb, 0u, l_bytes) ||
        bufs_overlap(ob, 0u, o_bytes, rlb, 0u, l_bytes)) {
        return BM_ERR_ARG;
    }

    int any_priv = is_private_buf(qb) || is_private_buf(rb) ||
                   is_private_buf(ob) || is_private_buf(qlb) ||
                   is_private_buf(rlb);
    if (any_priv &&
        (eng->mode == BM_BIO_CPU || eng->mode == BM_BIO_HETERO)) {
        return BM_ERR_ARG;
    }

    bm_bio_mode run_mode = eng->mode;
    uint64_t total_cells = (uint64_t)desc->batch * (uint64_t)desc->query_len *
                           (uint64_t)desc->ref_len;
    if (run_mode == BM_BIO_AUTO) {
        if (any_priv) {
            run_mode = BM_BIO_GPU;
        } else if (total_cells < 32000000ull) {
            run_mode = BM_BIO_CPU;
        } else if (desc->batch >= 4096u && total_cells >= 2000000000ull) {
            run_mode = BM_BIO_HETERO;
        } else {
            run_mode = BM_BIO_GPU;
        }
    }

    if (run_mode == BM_BIO_CPU) {
        return bm_cpu_bio_myers_ed_range(
            desc, (const uint8_t *)qb.contents,
            qlb != nil ? (const uint32_t *)qlb.contents : NULL,
            (const uint8_t *)rb.contents,
            rlb != nil ? (const uint32_t *)rlb.contents : NULL,
            (bm_bio_myers_result *)ob.contents, 0u, desc->batch, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    const int kind = 2;
    uint32_t step = cacheline_step_u32(sizeof(bm_bio_myers_result)); // 16 pairs
    uint64_t key = ((uint64_t)desc->batch << 32) ^
                   ((uint64_t)desc->query_len << 16) ^ (uint64_t)desc->ref_len ^
                   ((uint64_t)desc->mode << 56) ^
                   ((uint64_t)desc->alphabet_size << 48);
    uint32_t g_n = desc->batch;
    int route = BIO_ROUTE_GPU;
    uint64_t t_call0 = bm_cpu_now_ns();
    if (run_mode == BM_BIO_HETERO) {
        route = bio_hetero_plan(eng, kind, key, desc->batch, step, &g_n);
    }

    if (route == BIO_ROUTE_CPU) {
        bm_status cst = bm_cpu_bio_myers_ed_range(
            desc, (const uint8_t *)qb.contents,
            qlb != nil ? (const uint32_t *)qlb.contents : NULL,
            (const uint8_t *)rb.contents,
            rlb != nil ? (const uint32_t *)rlb.contents : NULL,
            (bm_bio_myers_result *)ob.contents, 0u, desc->batch, 0u);
        if (cst == BM_OK) {
            record_arm(eng, kind, key, BIO_ROUTE_CPU, t_call0, bm_cpu_now_ns());
        }
        pthread_mutex_unlock(&eng->lock);
        return cst;
    }

    size_t sc_bytes = myers_scratch_bytes_needed(desc, g_n);
    st = ensure_exec_scratch_locked(eng, sc_bytes);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_myers_range(
        eng, cb, desc, qb, 0u, qlb, 0u, rb, 0u, rlb, 0u, ob, 0u,
        sc_bytes > 0u ? eng->exec_scratch.privBuf : nil, 0u, g_n);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    if (g_n == desc->batch) {
        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        if (st == BM_OK && run_mode == BM_BIO_HETERO) {
            record_arm(eng, kind, key, BIO_ROUTE_GPU, t_call0, bm_cpu_now_ns());
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    int cal_wait = want_hetero_cal_wait(eng, kind, key, gpu_ns_out);
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++eng->signal;
        [cb encodeSignalEvent:eng->event value:sig];
    }
    uint64_t t_commit = bm_cpu_now_ns();
    [cb commit];

    uint64_t t_cpu0 = bm_cpu_now_ns();
    bm_status cst = bm_cpu_bio_myers_ed_range(
        desc, (const uint8_t *)qb.contents,
        qlb != nil ? (const uint32_t *)qlb.contents : NULL,
        (const uint8_t *)rb.contents,
        rlb != nil ? (const uint32_t *)rlb.contents : NULL,
        (bm_bio_myers_result *)ob.contents, g_n, desc->batch, 0u);
    uint64_t t_cpu1 = bm_cpu_now_ns();

    bm_status gst = BM_OK;
    if (cal_wait) {
        [cb waitUntilCompleted];
        gst = (cb.status == MTLCommandBufferStatusCompleted) ? BM_OK
                                                             : BM_ERR_GPU;
    } else {
        gst = wait_event_spin(eng, cb, sig);
    }
    uint64_t t_wake = bm_cpu_now_ns();

    if (gst == BM_OK && cst == BM_OK) {
        record_hetero_timing(eng, kind, key, g_n,
                             desc->batch - g_n, cal_wait, cb, t_commit, t_cpu0,
                             t_cpu1, t_wake, t_call0, gpu_ns_out);
    }
    pthread_mutex_unlock(&eng->lock);
    return gst != BM_OK ? gst : cst;
}

bm_status bm_gpu_bio_minimizers(bm_gpu_bio *eng,
                                const bm_bio_minimizer_desc *desc,
                                void *seq_buf, void *out_buf,
                                uint32_t *out_count, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    if (eng == NULL || out_count == NULL) return BM_ERR_ARG;
    bm_status st = bm_bio_minimizer_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)seq_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;
    size_t o_bytes = (size_t)desc->out_cap * sizeof(bm_bio_minimizer);

    if (!check_range(sb, 0u, desc->n_bases, 1u) ||
        (desc->out_cap > 0u && !check_range(ob, 0u, o_bytes, 8u))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(ob, 0u, o_bytes, sb, 0u, desc->n_bases)) {
        return BM_ERR_ARG;
    }

    int any_priv = is_private_buf(sb) || (desc->out_cap > 0u && is_private_buf(ob));
    if (any_priv &&
        (eng->mode == BM_BIO_CPU || eng->mode == BM_BIO_HETERO)) {
        return BM_ERR_ARG;
    }

    uint64_t need = (uint64_t)desc->k + (uint64_t)desc->w - 1ull;
    if ((uint64_t)desc->n_bases < need) {
        *out_count = 0u;
        return BM_OK;
    }
    uint32_t n_win = (uint32_t)((uint64_t)desc->n_bases - need + 1ull);

    bm_bio_mode run_mode = eng->mode;
    if (run_mode == BM_BIO_AUTO) {
        if (any_priv) {
            run_mode = BM_BIO_GPU;
        } else if (n_win < 262144u) {
            run_mode = BM_BIO_CPU;
        } else if (n_win >= 4194304u) {
            run_mode = BM_BIO_HETERO;
        } else {
            run_mode = BM_BIO_GPU;
        }
    }

    if (run_mode == BM_BIO_CPU) {
        return bm_cpu_bio_minimizers_range(
            desc, (const uint8_t *)sb.contents, 0u, n_win,
            ob != nil ? (bm_bio_minimizer *)ob.contents : NULL, desc->out_cap,
            out_count, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    const int kind = 3;
    // Align window split to 32 windows (1 exact bitmask word, >= 128B outputs).
    uint32_t step = 128u;
    uint64_t key = ((uint64_t)n_win << 24) ^ ((uint64_t)desc->w << 12) ^
                   (uint64_t)desc->k;
    uint32_t g_w = n_win;
    int route = BIO_ROUTE_GPU;
    uint64_t t_call0 = bm_cpu_now_ns();
    if (run_mode == BM_BIO_HETERO) {
        route = bio_hetero_plan(eng, kind, key, n_win, step, &g_w);
    }

    if (route == BIO_ROUTE_CPU) {
        bm_status cst = bm_cpu_bio_minimizers_range(
            desc, (const uint8_t *)sb.contents, 0u, n_win,
            ob != nil ? (bm_bio_minimizer *)ob.contents : NULL, desc->out_cap,
            out_count, 0u);
        if (cst == BM_OK) {
            record_arm(eng, kind, key, BIO_ROUTE_CPU, t_call0, bm_cpu_now_ns());
        }
        pthread_mutex_unlock(&eng->lock);
        return cst;
    }

    bio_min_layout lay = make_min_layout(0u, g_w, desc->w);
    st = ensure_exec_scratch_locked(eng, lay.total);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_minimizers_range(eng, cb, desc, sb, 0u, ob, 0u,
                                 eng->shared_small, 0u,
                                 eng->exec_scratch.privBuf, &lay, 0u, g_w);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    if (g_w == n_win) {
        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        if (st == BM_OK) {
            uint32_t cnt = *(const uint32_t *)eng->shared_small.contents;
            *out_count = cnt;
            if (cnt > desc->out_cap) st = BM_ERR_RANGE;
        }
        if (st == BM_OK && run_mode == BM_BIO_HETERO) {
            record_arm(eng, kind, key, BIO_ROUTE_GPU, t_call0, bm_cpu_now_ns());
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    // Concurrent BM_BIO_HETERO: GPU runs [0, g_w) directly into ob[0..gpu_cnt),
    // CPU runs [g_w, n_win) into disjoint eng->cpu_tmp, then appends after GPU.
    uint32_t cpu_w = n_win - g_w;
    uint32_t cpu_cap = cpu_w < desc->out_cap ? cpu_w : desc->out_cap;
    if (cpu_cap > 0u) {
        st = ensure_cpu_tmp_locked(eng,
                                   (size_t)cpu_cap * sizeof(bm_bio_minimizer));
        if (st != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return st;
        }
    }

    int cal_wait = want_hetero_cal_wait(eng, kind, key, gpu_ns_out);
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++eng->signal;
        [cb encodeSignalEvent:eng->event value:sig];
    }
    uint64_t t_commit = bm_cpu_now_ns();
    [cb commit];

    uint32_t cpu_cnt = 0u;
    uint64_t t_cpu0 = bm_cpu_now_ns();
    bm_status cst = bm_cpu_bio_minimizers_range(
        desc, (const uint8_t *)sb.contents, g_w, n_win,
        cpu_cap > 0u ? (bm_bio_minimizer *)eng->cpu_tmp : NULL, cpu_cap,
        &cpu_cnt, 0u);
    uint64_t t_cpu1 = bm_cpu_now_ns();
    if (cst == BM_ERR_RANGE) {
        // Expected if cpu_cnt > cpu_cap; overall range check happens below.
        cst = BM_OK;
    }

    bm_status gst = BM_OK;
    if (cal_wait) {
        [cb waitUntilCompleted];
        gst = (cb.status == MTLCommandBufferStatusCompleted) ? BM_OK
                                                             : BM_ERR_GPU;
    } else {
        gst = wait_event_spin(eng, cb, sig);
    }
    uint64_t t_wake = bm_cpu_now_ns();

    if (gst == BM_OK && cst == BM_OK) {
        uint32_t gpu_cnt = *(const uint32_t *)eng->shared_small.contents;
        uint32_t total = gpu_cnt + cpu_cnt;
        *out_count = total;
        if (ob != nil && gpu_cnt < desc->out_cap && cpu_cnt > 0u) {
            uint32_t room = desc->out_cap - gpu_cnt;
            uint32_t avail = cpu_cnt < cpu_cap ? cpu_cnt : cpu_cap;
            uint32_t copy_n = avail < room ? avail : room;
            memcpy((bm_bio_minimizer *)ob.contents + gpu_cnt, eng->cpu_tmp,
                   (size_t)copy_n * sizeof(bm_bio_minimizer));
        }
        record_hetero_timing(eng, kind, key, g_w, cpu_w, cal_wait, cb,
                             t_commit, t_cpu0, t_cpu1, t_wake, t_call0,
                             gpu_ns_out);
        if (total > desc->out_cap) {
            gst = BM_ERR_RANGE;
        }
    }
    pthread_mutex_unlock(&eng->lock);
    return gst != BM_OK ? gst : cst;
}

bm_status bm_gpu_bio_kmer_count(bm_gpu_bio *eng, const bm_bio_kmer_desc *desc,
                                void *seq_buf, void *out_kmers_buf,
                                void *out_counts_buf, uint32_t *out_num_kmers,
                                double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    if (eng == NULL || out_num_kmers == NULL) return BM_ERR_ARG;
    bm_status st = bm_bio_kmer_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLBuffer> sb = (__bridge id<MTLBuffer>)seq_buf;
    id<MTLBuffer> okb = (__bridge id<MTLBuffer>)out_kmers_buf;
    id<MTLBuffer> ocb = (__bridge id<MTLBuffer>)out_counts_buf;
    size_t ok_bytes = (size_t)desc->out_cap * sizeof(uint64_t);
    size_t oc_bytes = (size_t)desc->out_cap * sizeof(uint32_t);

    if (!check_range(sb, 0u, desc->n_bases, 1u) ||
        (desc->out_cap > 0u &&
         (!check_range(okb, 0u, ok_bytes, 8u) ||
          !check_range(ocb, 0u, oc_bytes, 4u)))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(okb, 0u, ok_bytes, ocb, 0u, oc_bytes) ||
        bufs_overlap(okb, 0u, ok_bytes, sb, 0u, desc->n_bases) ||
        bufs_overlap(ocb, 0u, oc_bytes, sb, 0u, desc->n_bases)) {
        return BM_ERR_ARG;
    }

    int any_priv = is_private_buf(sb) ||
                   (desc->out_cap > 0u &&
                    (is_private_buf(okb) || is_private_buf(ocb)));
    if (any_priv &&
        (eng->mode == BM_BIO_CPU || eng->mode == BM_BIO_HETERO)) {
        return BM_ERR_ARG;
    }

    if (desc->n_bases < desc->k) {
        *out_num_kmers = 0u;
        return BM_OK;
    }
    uint32_t n_kmers = desc->n_bases - desc->k + 1u;

    bm_bio_mode run_mode = eng->mode;
    if (run_mode == BM_BIO_AUTO) {
        if (any_priv) {
            run_mode = BM_BIO_GPU;
        } else if (n_kmers < 131072u) {
            run_mode = BM_BIO_CPU;
        } else {
            run_mode = BM_BIO_GPU;
        }
    }

    if (run_mode == BM_BIO_CPU) {
        return bm_cpu_bio_kmer_count_range(
            desc, (const uint8_t *)sb.contents, 0u, n_kmers,
            okb != nil ? (uint64_t *)okb.contents : NULL,
            ocb != nil ? (uint32_t *)ocb.contents : NULL, desc->out_cap,
            out_num_kmers, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    const int kind = 4;
    uint32_t step = 128u;
    uint64_t key = ((uint64_t)n_kmers << 16) ^ (uint64_t)desc->k;
    uint32_t g_k = n_kmers;
    int route = BIO_ROUTE_GPU;
    uint64_t t_call0 = bm_cpu_now_ns();
    if (run_mode == BM_BIO_HETERO) {
        route = bio_hetero_plan(eng, kind, key, n_kmers, step, &g_k);
    }

    if (route == BIO_ROUTE_CPU) {
        bm_status cst = bm_cpu_bio_kmer_count_range(
            desc, (const uint8_t *)sb.contents, 0u, n_kmers,
            okb != nil ? (uint64_t *)okb.contents : NULL,
            ocb != nil ? (uint32_t *)ocb.contents : NULL, desc->out_cap,
            out_num_kmers, 0u);
        if (cst == BM_OK) {
            record_arm(eng, kind, key, BIO_ROUTE_CPU, t_call0, bm_cpu_now_ns());
        }
        pthread_mutex_unlock(&eng->lock);
        return cst;
    }

    bio_kmer_layout lay = make_kmer_layout(g_k, desc->k);
    st = ensure_exec_scratch_locked(eng, lay.total);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    if (g_k == n_kmers) {
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        if (cb == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        st = encode_kmer_count_range(eng, cb, desc, sb, 0u, okb, 0u, ocb, 0u,
                                     eng->shared_small, 0u,
                                     eng->exec_scratch.privBuf, &lay, 0u, g_k);
        if (st == BM_OK) {
            st = commit_and_wait_locked(eng, cb, gpu_ns_out);
            if (st == BM_OK) {
                uint32_t dist = *(const uint32_t *)eng->shared_small.contents;
                *out_num_kmers = dist;
                if (dist > desc->out_cap) st = BM_ERR_RANGE;
            }
        }
        if (st == BM_OK && run_mode == BM_BIO_HETERO) {
            record_arm(eng, kind, key, BIO_ROUTE_GPU, t_call0, bm_cpu_now_ns());
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    // Concurrent BM_BIO_HETERO: GPU counts [0, g_k) into shared_k_gpu, CPU
    // counts [g_k, n_kmers) into cpu_tmp, then O(Dg + Dc) sorted merge.
    uint32_t cpu_k = n_kmers - g_k;
    size_t g_k_off = 0u;
    size_t g_c_off = align256((size_t)g_k * sizeof(uint64_t));
    size_t g_tot = g_c_off + align256((size_t)g_k * sizeof(uint32_t));
    st = ensure_shared_buf_locked(eng, &eng->shared_k_gpu, g_tot);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }
    size_t c_k_off = 0u;
    size_t c_c_off = align256((size_t)cpu_k * sizeof(uint64_t));
    size_t c_tot = c_c_off + align256((size_t)cpu_k * sizeof(uint32_t));
    st = ensure_cpu_tmp_locked(eng, c_tot);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    bm_bio_kmer_desc gdesc = *desc;
    gdesc.out_cap = g_k;
    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_kmer_count_range(eng, cb, &gdesc, sb, 0u, eng->shared_k_gpu,
                                 g_k_off, eng->shared_k_gpu, g_c_off,
                                 eng->shared_small, 0u,
                                 eng->exec_scratch.privBuf, &lay, 0u, g_k);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    int cal_wait = want_hetero_cal_wait(eng, kind, key, gpu_ns_out);
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++eng->signal;
        [cb encodeSignalEvent:eng->event value:sig];
    }
    uint64_t t_commit = bm_cpu_now_ns();
    [cb commit];

    uint64_t *ck = (uint64_t *)((uint8_t *)eng->cpu_tmp + c_k_off);
    uint32_t *cc = (uint32_t *)((uint8_t *)eng->cpu_tmp + c_c_off);
    uint32_t c_dist = 0u;
    uint64_t t_cpu0 = bm_cpu_now_ns();
    bm_status cst = bm_cpu_bio_kmer_count_range(
        desc, (const uint8_t *)sb.contents, g_k, n_kmers, ck, cc, cpu_k,
        &c_dist, 0u);
    uint64_t t_cpu1 = bm_cpu_now_ns();

    bm_status gst = BM_OK;
    if (cal_wait) {
        [cb waitUntilCompleted];
        gst = (cb.status == MTLCommandBufferStatusCompleted) ? BM_OK
                                                             : BM_ERR_GPU;
    } else {
        gst = wait_event_spin(eng, cb, sig);
    }
    uint64_t t_wake = bm_cpu_now_ns();

    if (gst == BM_OK && cst == BM_OK) {
        uint32_t g_dist = *(const uint32_t *)eng->shared_small.contents;
        const uint64_t *gk =
            (const uint64_t *)((const uint8_t *)eng->shared_k_gpu.contents +
                               g_k_off);
        const uint32_t *gc =
            (const uint32_t *)((const uint8_t *)eng->shared_k_gpu.contents +
                               g_c_off);
        uint64_t *ok = (okb != nil) ? (uint64_t *)okb.contents : NULL;
        uint32_t *oc = (ocb != nil) ? (uint32_t *)ocb.contents : NULL;
        uint32_t i = 0u, j = 0u, tot = 0u;
        while (i < g_dist && j < c_dist) {
            uint64_t kv;
            uint32_t cv;
            if (gk[i] < ck[j]) {
                kv = gk[i]; cv = gc[i]; i++;
            } else if (ck[j] < gk[i]) {
                kv = ck[j]; cv = cc[j]; j++;
            } else {
                kv = gk[i]; cv = gc[i] + cc[j]; i++; j++;
            }
            if (tot < desc->out_cap && ok != NULL && oc != NULL) {
                ok[tot] = kv;
                oc[tot] = cv;
            }
            tot++;
        }
        while (i < g_dist) {
            if (tot < desc->out_cap && ok != NULL && oc != NULL) {
                ok[tot] = gk[i]; oc[tot] = gc[i];
            }
            i++; tot++;
        }
        while (j < c_dist) {
            if (tot < desc->out_cap && ok != NULL && oc != NULL) {
                ok[tot] = ck[j]; oc[tot] = cc[j];
            }
            j++; tot++;
        }
        *out_num_kmers = tot;
        record_hetero_timing(eng, kind, key, g_k, cpu_k, cal_wait, cb,
                             t_commit, t_cpu0, t_cpu1, t_wake, t_call0,
                             gpu_ns_out);
        if (tot > desc->out_cap) {
            gst = BM_ERR_RANGE;
        }
    }
    pthread_mutex_unlock(&eng->lock);
    return gst != BM_OK ? gst : cst;
}

bm_status bm_gpu_bio_fm_build(bm_gpu_bio *eng, void *ref_buf, uint32_t ref_len,
                              void *index_buf, double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    if (eng == NULL) return BM_ERR_ARG;
    size_t idx_need = bm_bio_fm_index_bytes(ref_len);
    if (idx_need == 0u) return BM_ERR_ARG;

    id<MTLBuffer> rb = (__bridge id<MTLBuffer>)ref_buf;
    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)index_buf;
    if (!check_range(rb, 0u, ref_len, 1u) ||
        !check_range(ib, 0u, idx_need, 8u) ||
        bufs_overlap(ib, 0u, idx_need, rb, 0u, ref_len)) {
        return BM_ERR_ARG;
    }

    int ref_priv = is_private_buf(rb);
    int idx_priv = is_private_buf(ib);
    if ((ref_priv || idx_priv) &&
        (eng->mode == BM_BIO_CPU || eng->mode == BM_BIO_HETERO)) {
        return BM_ERR_ARG;
    }

    if (!ref_priv && !idx_priv) {
        return bm_cpu_bio_fm_build((const uint8_t *)rb.contents, ref_len,
                                   ib.contents, ib.length);
    }

    // Support MTLStorageModePrivate cleanly under GPU/AUTO via Metal blit.
    pthread_mutex_lock(&eng->lock);
    id<MTLBuffer> ref_stage = nil;
    if (ref_priv) {
        ref_stage = [eng->dev newBufferWithLength:ref_len
                                          options:MTLResourceStorageModeShared];
        if (ref_stage == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (cb == nil || blit == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        [blit copyFromBuffer:rb
                sourceOffset:0u
                    toBuffer:ref_stage
           destinationOffset:0u
                        size:ref_len];
        [blit endEncoding];
        bm_status bst = commit_and_wait_locked(eng, cb, NULL);
        if (bst != BM_OK) {
            pthread_mutex_unlock(&eng->lock);
            return bst;
        }
    }

    id<MTLBuffer> idx_stage = nil;
    void *dst_ptr = ib.contents;
    if (idx_priv) {
        idx_stage = [eng->dev newBufferWithLength:idx_need
                                          options:MTLResourceStorageModeShared];
        if (idx_stage == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        dst_ptr = idx_stage.contents;
    }

    bm_status st = bm_cpu_bio_fm_build(
        (const uint8_t *)(ref_priv ? ref_stage.contents : rb.contents), ref_len,
        dst_ptr, idx_need);
    if (st == BM_OK && idx_priv) {
        id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (cb == nil || blit == nil) {
            pthread_mutex_unlock(&eng->lock);
            return BM_ERR_METAL;
        }
        [blit copyFromBuffer:idx_stage
                sourceOffset:0u
                    toBuffer:ib
           destinationOffset:0u
                        size:idx_need];
        [blit endEncoding];
        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
    }
    pthread_mutex_unlock(&eng->lock);
    return st;
}

bm_status bm_gpu_bio_fm_count(bm_gpu_bio *eng, const bm_bio_fm_count_desc *desc,
                              void *index_buf, void *reads_buf,
                              void *read_lens_buf, void *out_buf,
                              double *gpu_ns_out)
{
    if (gpu_ns_out != NULL) *gpu_ns_out = 0.0;
    if (eng == NULL) return BM_ERR_ARG;
    bm_status st = bm_bio_fm_count_desc_check(desc);
    if (st != BM_OK) return st;

    id<MTLBuffer> ib = (__bridge id<MTLBuffer>)index_buf;
    id<MTLBuffer> rb = (__bridge id<MTLBuffer>)reads_buf;
    id<MTLBuffer> rlb = (__bridge id<MTLBuffer>)read_lens_buf;
    id<MTLBuffer> ob = (__bridge id<MTLBuffer>)out_buf;

    size_t idx_need = bm_bio_fm_index_bytes(desc->ref_len);
    size_t rs = desc->read_stride == 0u ? desc->read_len : desc->read_stride;
    size_t r_bytes = (size_t)desc->n_reads * rs;
    size_t o_bytes = (size_t)desc->n_reads * sizeof(bm_bio_fm_interval);
    size_t l_bytes = (size_t)desc->n_reads * sizeof(uint32_t);

    if (idx_need == 0u || !check_range(ib, 0u, idx_need, 8u) ||
        !check_range(rb, 0u, r_bytes, 1u) ||
        !check_range(ob, 0u, o_bytes, 4u) ||
        (rlb != nil && !check_range(rlb, 0u, l_bytes, 4u))) {
        return BM_ERR_ARG;
    }
    if (bufs_overlap(ob, 0u, o_bytes, ib, 0u, idx_need) ||
        bufs_overlap(ob, 0u, o_bytes, rb, 0u, r_bytes) ||
        bufs_overlap(ob, 0u, o_bytes, rlb, 0u, l_bytes)) {
        return BM_ERR_ARG;
    }

    int any_priv = is_private_buf(ib) || is_private_buf(rb) ||
                   is_private_buf(rlb) || is_private_buf(ob);
    if (any_priv &&
        (eng->mode == BM_BIO_CPU || eng->mode == BM_BIO_HETERO)) {
        return BM_ERR_ARG;
    }
    if (!is_private_buf(ib)) {
        const bm_bio_fm_header *hdr = (const bm_bio_fm_header *)ib.contents;
        uint32_t exp_b = ((desc->ref_len + 1u) >> 6) + 1u;
        if (hdr->ref_len != desc->ref_len || hdr->num_blocks != exp_b ||
            hdr->primary_idx > desc->ref_len) {
            return BM_ERR_FORMAT;
        }
    }

    bm_bio_mode run_mode = eng->mode;
    if (run_mode == BM_BIO_AUTO) {
        if (any_priv) {
            run_mode = BM_BIO_GPU;
        } else if (desc->n_reads < 16384u) {
            run_mode = BM_BIO_CPU;
        } else if (desc->n_reads >= 262144u) {
            run_mode = BM_BIO_HETERO;
        } else {
            run_mode = BM_BIO_GPU;
        }
    }

    if (run_mode == BM_BIO_CPU) {
        return bm_cpu_bio_fm_count_range(
            desc, ib.contents, ib.length, (const uint8_t *)rb.contents,
            rlb != nil ? (const uint32_t *)rlb.contents : NULL,
            (bm_bio_fm_interval *)ob.contents, 0u, desc->n_reads, 0u);
    }

    pthread_mutex_lock(&eng->lock);
    const int kind = 5;
    uint32_t step = cacheline_step_u32(sizeof(bm_bio_fm_interval)); // 16 reads
    uint64_t key = ((uint64_t)desc->n_reads << 24) ^
                   ((uint64_t)desc->read_len << 16) ^ (uint64_t)desc->ref_len;
    uint32_t g_n = desc->n_reads;
    int route = BIO_ROUTE_GPU;
    uint64_t t_call0 = bm_cpu_now_ns();
    if (run_mode == BM_BIO_HETERO) {
        route = bio_hetero_plan(eng, kind, key, desc->n_reads, step, &g_n);
    }

    if (route == BIO_ROUTE_CPU) {
        bm_status cst = bm_cpu_bio_fm_count_range(
            desc, ib.contents, ib.length, (const uint8_t *)rb.contents,
            rlb != nil ? (const uint32_t *)rlb.contents : NULL,
            (bm_bio_fm_interval *)ob.contents, 0u, desc->n_reads, 0u);
        if (cst == BM_OK) {
            record_arm(eng, kind, key, BIO_ROUTE_CPU, t_call0, bm_cpu_now_ns());
        }
        pthread_mutex_unlock(&eng->lock);
        return cst;
    }

    id<MTLCommandBuffer> cb = [eng->queue commandBuffer];
    if (cb == nil) {
        pthread_mutex_unlock(&eng->lock);
        return BM_ERR_METAL;
    }
    st = encode_fm_count_range(eng, cb, desc, ib, 0u, rb, 0u, rlb, 0u, ob, 0u,
                               0u, g_n);
    if (st != BM_OK) {
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    if (g_n == desc->n_reads) {
        st = commit_and_wait_locked(eng, cb, gpu_ns_out);
        if (st == BM_OK && run_mode == BM_BIO_HETERO) {
            record_arm(eng, kind, key, BIO_ROUTE_GPU, t_call0, bm_cpu_now_ns());
        }
        pthread_mutex_unlock(&eng->lock);
        return st;
    }

    // Concurrent BM_BIO_HETERO: shared read-only index_buf, disjoint output
    // slabs [0, g_n) GPU and [g_n, n_reads) 10-core CPU (zero shared writes!).
    int cal_wait = want_hetero_cal_wait(eng, kind, key, gpu_ns_out);
    uint64_t sig = 0ull;
    if (!cal_wait) {
        sig = ++eng->signal;
        [cb encodeSignalEvent:eng->event value:sig];
    }
    uint64_t t_commit = bm_cpu_now_ns();
    [cb commit];

    uint64_t t_cpu0 = bm_cpu_now_ns();
    bm_status cst = bm_cpu_bio_fm_count_range(
        desc, ib.contents, ib.length, (const uint8_t *)rb.contents,
        rlb != nil ? (const uint32_t *)rlb.contents : NULL,
        (bm_bio_fm_interval *)ob.contents, g_n, desc->n_reads, 0u);
    uint64_t t_cpu1 = bm_cpu_now_ns();

    bm_status gst = BM_OK;
    if (cal_wait) {
        [cb waitUntilCompleted];
        gst = (cb.status == MTLCommandBufferStatusCompleted) ? BM_OK
                                                             : BM_ERR_GPU;
    } else {
        gst = wait_event_spin(eng, cb, sig);
    }
    uint64_t t_wake = bm_cpu_now_ns();

    if (gst == BM_OK && cst == BM_OK) {
        record_hetero_timing(eng, kind, key, g_n, desc->n_reads - g_n,
                             cal_wait, cb, t_commit, t_cpu0, t_cpu1, t_wake,
                             t_call0, gpu_ns_out);
    }
    pthread_mutex_unlock(&eng->lock);
    return gst != BM_OK ? gst : cst;
}
