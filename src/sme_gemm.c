// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/linalg.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

#if defined(BM_SME_PHASES)
#include <stdio.h>

#include <baremetal/timing.h>
#endif

// What the parts of a call spend their time on, read from the counter between
// phases. A build with BM_SME_PHASES defined reads the counter at every phase
// boundary and prints, at exit, the mean of each phase over the calls it saw,
// per part; a shipped build compiles every read away, so the only cost of the
// instrumentation is the zeroed array in the job.
enum {
    PHASE_PACK_A,
    PHASE_PACK_B,
    PHASE_BARRIER,
    PHASE_C_LOAD,
    PHASE_MUL,
    PHASE_C_STORE,
    PHASE_COUNT
};

typedef struct {
    uint64_t ns[PHASE_COUNT];
} gemm_phases;

static inline uint64_t phase_now(void)
{
#if defined(BM_SME_PHASES)
    return bm_cpu_ticks();
#else
    return 0;
#endif
}

static inline void phase_since(gemm_phases *ph, int which, uint64_t since)
{
#if defined(BM_SME_PHASES)
    ph->ns[which] += bm_cpu_ticks() - since;
#else
    (void)ph;
    (void)which;
    (void)since;
#endif
}

#if defined(BM_SME_PHASES)
static _Atomic uint64_t phase_calls[BM_SME_MAX_THREADS];
static _Atomic uint64_t phase_wall[BM_SME_MAX_THREADS];
static _Atomic uint64_t phase_totals[BM_SME_MAX_THREADS][PHASE_COUNT];

// One part's share of one call, added to the totals the report prints.
static void phase_record(uint32_t part, const gemm_phases *ph, uint64_t wall)
{
    atomic_fetch_add_explicit(&phase_calls[part], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&phase_wall[part], wall, memory_order_relaxed);
    for (int i = 0; i < PHASE_COUNT; i++) {
        if (ph->ns[i] != 0) {
            atomic_fetch_add_explicit(&phase_totals[part][i], ph->ns[i],
                                      memory_order_relaxed);
        }
    }
}

static void phase_print(void) __attribute__((destructor));

static void phase_print(void)
{
    static const char *const names[PHASE_COUNT] = {
        "pack_a", "pack_b", "barrier", "c_load", "mul", "c_store"};
    for (uint32_t p = 0; p < BM_SME_MAX_THREADS; p++) {
        const uint64_t calls = phase_calls[p];
        uint64_t sum = 0;
        if (calls == 0) {
            continue;
        }
        for (int i = 0; i < PHASE_COUNT; i++) {
            sum += phase_totals[p][i];
        }
        fprintf(stderr, "phases: part %u calls %llu", p,
                (unsigned long long)calls);
        for (int i = 0; i < PHASE_COUNT; i++) {
            fprintf(stderr, " %s %llu", names[i],
                    (unsigned long long)(phase_totals[p][i] / calls));
        }
        fprintf(stderr, " sum %llu wall %llu other %lld\n",
                (unsigned long long)(sum / calls),
                (unsigned long long)(phase_wall[p] / calls),
                (long long)(phase_wall[p] / calls) - (long long)(sum / calls));
    }
}
#else
static inline void phase_record(uint32_t part, const gemm_phases *ph,
                                uint64_t wall)
{
    (void)part;
    (void)ph;
    (void)wall;
}
#endif

// One ZA tile holds 16 x 16 float32 sums at a 512-bit vector length. Two
// arrangements of the four tiles cover the shapes:
//   wide: one A vector against four B vectors, 16 rows x 64 columns of C per
//         pass, for m up to 16;
//   square: two A vectors against two B vectors, 32 x 32.
// A is packed so that one k step of a block's rows is contiguous. The wide
// arrangement reads B in place, one row segment per k step; the square one
// packs a panel of B the same way, since its blocks of rows all pass over it.
#define TILE 16u
#define WIDE_COLS 64u
#define SQUARE 32u
// A product whose three sides are at most TILE is one tile or less: at most
// 768 floats across A, B and C, so a packed call spends more on its packing,
// its job and its two streaming entries than the NEON loops spend on the
// arithmetic. One tile further out the packing amortises and the engine wins
// again, so the cutoff stays at TILE.
#define TINY_SIDE TILE
// The k steps one pass accumulates before C goes back to memory outside the
// merged square path: a block of A is 32 x KC floats (32 KiB), and a packed
// panel of B KC x NC floats (2 MiB).
#define KC 256u
#define NC 2048u
// The deepest pass the square arrangement packs for a wide B. A block of A is
// 32 x KCMAX floats (128 KiB) and a block of C is loaded and stored once per
// pass, so the deeper the pass the less C moves: at 1024^3 four passes of 256
// took 886 us and one of 1024 702 us.
#define KCMAX 1024u
// The packed panel of B a pass keeps, in floats. Every k step of C is loaded
// and stored once per pass, so the panel wants to be as deep in k as it can
// be; every column strip costs a fresh pack of A, so it wants to be as wide as
// it can be. One budget for the product of the two splits it between them.
#define PANEL_FLOATS (524288u)
// The largest B, in bytes, that keeps the tighter panel budget below. It is
// not a switch on the arrangement, only on how deep and wide a pass packs.
#define BM_SME_BIG_B (32u << 20)
// The size of C from which the short-k path writes C around the cache on the
// last pass. 3072x3072x24 (36 MiB of C) took 22% longer around the cache, and
// 4096x4096x17 (64 MiB) 40% longer through it.
#define STREAM_C (48u << 20)

// The packed panel of B a part keeps past that size, in floats. Four times the
// budget under it, because there a pass over C outweighs a panel that no
// longer fits a cluster's L2: on one thread at 4096^3 a panel of 1024 k steps
// by 2048 columns ran the pass in 100 ms against 139 for 256 by 2048.
#define BIG_PANEL_FLOATS (2097152u)

// The deepest pass that budget pays for past BM_SME_BIG_B. A part on this path
// is one engine's whole cut, so it has its cluster's L2 to itself and the
// depth goes to 2048 with the strips narrowed to match: 4096^3 ran 48.5 ms
// with 2048 by 1024 against 50.3 with 1024 by 2048, 8192^3 388 against 394,
// 4097^3 52.6 against 52.9, 3000^3 17.9 against 18.1.
#define KCMAX_BIG 2048u

// The deepest pass a block of C sits through, in k steps. A pass costs every
// block of C a load and a store, so the count is what the moves cost, not the
// breadth of one: at 4096^3 two passes of 2048 moved C in 3.6 ms and one pass
// of 4096 in 1.2, and 4096^3 ran 44.7 ms against 42.9. Past this the panel a
// pass keeps has to narrow until a row block re-reads more of A than the pass
// saves: 8192^3 held 327 ms over two passes of 4096 against 348 over four of
// 2048, and halving the panel again to reach one pass of 8192 lost that back.
#define KC_DEEP 4096u

// The largest packed rows of A a part keeps for one pass, in floats. A pass
// packs its rows once and every column strip reads them, so the strips stop
// paying a transposing copy of the same rows: 4096^3 packs 32 MiB four times
// without it. That is 32 MiB at 4096^3 and 64 MiB at 8192^3, which is what a
// pass 4096 deep asks for; keeping strips that pack their own blocks instead
// cost 8192^3 337 ms against 328 and 16384x2048x2048 45.8 against 41.3. A
// taller product (32k rows of A over 1024 k steps) would ask for 128 MiB a
// part, so past this the strip packs each block where it multiplies it.
#define A_PASS_FLOATS (16777216u)

// Chunks per thread: enough that a thread on a shared engine can hand work to
// one on an idle engine, few enough that a thread's own chunks stay contiguous
// in the split dimension. Only the paths that still claim chunks use it.
#define CHUNKS_PER_PART 4u

// The widest B whose product is bound by transposing A rather than by the
// outer products: at this width the transposed copy of A costs as many
// instructions as the arithmetic does.
#define NARROW_COLS 32u

// The k steps one pass packs for that narrow B. Every pass reads a segment of
// each of its 32 rows, so a wider segment is a cheaper read: at 4096x32x4096
// one thread took 5.05 ms with 256 k steps packed per pass, 3.70 ms with 1024
// and 3.43 ms with 2048, where a plain sequential read of the same 64 MiB
// takes 1.06 ms and the same read in 1024-float segments 2.32 ms. The 4 KiB a
// pass reads per row is one page; at 2048 the packed panel of A is 256 KiB per
// thread and stops fitting the cache the panel is read back from.
#define NARROW_KC 1024u

// How far ahead of the row segment it is about to read the transposing copy
// asks the hardware to fetch, in floats. Without it the copy stalls on the
// sixteen rows it is reading at once: 4096x32x4096 ran 1.12 ms on ten threads
// with no prefetch and 1.03 ms with four segments of lookahead.
#define PACK_AHEAD 64u

// The smallest panel of B, in floats, that the parts pack between them: 256
// KiB, what a 256^3 product asks for. Against packing it per part, 256^3 ran
// 5.8% faster shared, while 128^3 to 200^3 (64 to 175 KiB) ran 3 to 9% slower,
// the two meetings costing more than the half of the copy they save.
#define SHARE_FLOATS 65536u

// The arithmetic from which a cut by rows hands the pack of B to a thread of
// its own, when B already spans more than one 2 MiB panel. Below
// AHEAD_DOUBLE_STRIP_FLOPS (2 Gflop) strips keep their 2 MiB budget without
// doubling, so sub-2 Gflop shapes (768^3, 896^3, 960^3, 900x1100x700,
// 1100x900x700, 558x1417x556, 768x1536x768) gain 4 to 9% cleanly while smaller
// calls (512^3, 512x1024x512, 640x1024x512) and single-panel short-k calls
// (2048x2048x256, 2048x2048x128) stay on their existing path.
#define AHEAD_MIN_FLOPS 7.5e8
#define AHEAD_DOUBLE_STRIP_FLOPS 2.0e9

// The block rows a part walks before the panel ahead stops paying: a part
// reads the whole panel once a block, so a part with many blocks reads it
// many times, and then the second panel and the pack behind it compete with
// those reads for the cluster's L2 instead of filling an idle core. At 2048^3
// a part walks 32 blocks and the pack is hidden; at 16384x2048x2048 it walks
// 256 and the call ran 5% slower, and 32768x1024x1024, 512 blocks, 7% slower.
// Wide single-pass shapes (m < n) whose A fits in the two 16 MiB cluster L2s
// extend to AHEAD_WIDE_BLOCKS so A is packed once instead of per column group
// and B streams one L2-hot strip at a time.
#define AHEAD_BLOCKS 48u
#define AHEAD_WIDE_BLOCKS 128u

// The fewest columns of B for which the panel ahead pays. With a packer a strip
// takes half the columns it would: 2048x512x2048 (strips of 256) ran 9% slower,
// while with the lock-free ring buffer 2048x768x2048 (-9.0%), 1500x768x1500
// (-6.9%), 768x768x2048 (-7.6%), and 2048x768x1024 (-2.8%) all win cleanly.
#define AHEAD_MIN_COLS 768u

// The fewest rows for which a wide product (m < n) switches from a column cut
// to a row cut with pack-ahead. Below 256 rows a single B-packer thread cannot
// stay ahead of two matrix engines (128x4096x1024 +23%, 160x4096x1024 +7%);
// from 256 rows up row-cut pack-ahead wins across wide shapes (-5% to -21%).
#define WIDE_ROW_SPLIT_MIN_M 256u

// The size of A in bytes from which the four-tile full-line transpose pays
// even at kc <= KCMAX: 32 MiB, matching the two 16 MiB P-cluster L2 caches.
// Below 32 MiB at kc <= KCMAX, each cluster's half of A fits in L2 and a
// 32-row block fits in L1D, where the 32-row prefetching transpose adds cache
// pressure (2080x256x1024 ran 9.3% slower, 2080x512x1024 6.8%, 4096x512x1024
// 5.5%); from 32 MiB up A streams from DRAM and the four-tile transpose wins
// (8192x512x1024 -3.2%, 8192x1024x1024 -6.8%, 32768x1024x1024 -1.7%).
#define FAST_PACK_A_MIN_BYTES (32u << 20)

// Bounds on the single-pass two-engine dynamic row-block claiming path and its
// short-lived startup helpers. AHEAD_WIDE_BLOCKS per engine bounds blocks to
// 256.
#define MAX_DYN_STRIPS 64u
#define MAX_DYN_BLOCKS 256u
#define MAX_BURST_HELPERS 3u
// Width of the initial ramp-up strip when startup helpers split panel 0 of B:
// four 32-column blocks (one per helper) keep panel-0 packing under ~30 us
// while the remaining strips absorb at most one extra 32-column block each.
#define RAMP0_COLS 128u

// Bounds on the two-engine tall macro-block pipeline (blocks_a_part >
// AHEAD_BLOCKS). Each outer column group keeps packed B within 16 MiB and the
// two-slot A macro-block ring at 16 balanced row blocks (4 to 16 MiB total).
// Passes deeper than KCMAX_BIG widen each B strip to 4 MiB so nc stays at 256
// columns (4-block grouped reads in pack_b while strips stay L2-resident).
#define TALL_MAX_B_FLOATS 4194304u
#define TALL_STRIP_FLOATS 524288u
#define TALL_STRIP_DEEP_FLOATS 1048576u
#define TALL_MAX_STRIPS 16u
#define TALL_MB 16u

// Bounds on extending the macro-block pipeline to narrow-n multi-pass cuts
// (n in 128..767, k > kc): up to three persistent NEON helpers split each
// macro-block of A and subsequent passes of B so packing stays ahead of both
// engines despite narrow n; single-strip passes (<= 4 MiB) double-buffer B so
// pass t+1 packs while engines finish pass t.
#define NARROW_AHEAD_MIN_COLS 128u
#define NARROW_AHEAD_MIN_M 128u
#define NARROW_AHEAD_MIN_FLOPS 3.0e8
#define NARROW_TALL_MB 6u
#define NARROW_A_HELPERS 3u
// Wide narrow-n multi-pass cuts (m < n, n in 128..767) switch from column cut
// to row-cut pack-ahead when n <= 352 (where 64-column engine strips are narrow
// or uneven) or when m >= 384 (>= 12 row blocks, tall_mb >= 4, enough depth to
// hide B packing across macro-blocks against an even two-engine column cut).
#define NARROW_WIDE_SMALL_N 352u
#define NARROW_WIDE_MIN_M 384u

// Bounds on the two-engine column-cut B pack-ahead pipeline for shallow wide
// shapes (m in 17..255, B >= 4 MiB, n >= 1024): each engine keeps its own
// disjoint column range and two-slot 512 KiB B ring fed by two helper threads
// so parallel B packing stays ahead of both engines without cross-engine
// barriers.
#define COL_AHEAD_MIN_COLS 1024u
#define COL_AHEAD_MIN_B (4u << 20)
#define COL_AHEAD_STRIP_FLOATS 131072u

// Bounds on the unpacked-B streaming path for thin-m shapes (m in 17..64, or
// 65..80 when m < n): reading B directly in place eliminates B packing traffic,
// mixing 32x32 2x2 outer products with a 16x64 1x4 wide block for trailing
// 1..16 rows over an L1/L2-hot 512-step k panel. Scales to all performance
// cores once B meets the size floor (1 MiB for m <= 48, 4 MiB for m > 48) with
// at least three column blocks per core, and four threads from twelve blocks.
// For m in 65..80 when col_ahead already engages (n >= 1024, B >= 4 MiB), keep
// col_ahead below THIN_COL_AHEAD_MIN_N (20 wide blocks) where four unpacked-B
// threads contend on a single SME cluster against col_ahead's two engines.
#define THIN_UNPACKED_MAX_M 64u
#define THIN_UNPACKED_WIDE_M 80u
#define THIN_UNPACKED_KC 512u
#define THIN_A_MAX_FLOATS 4194304u
#define THIN_MULTI_MIN_B (1u << 20)
#define THIN_MULTI_WIDE_M 48u
#define THIN_MULTI_WIDE_B (4u << 20)
#define THIN_COL_AHEAD_MIN_N 1280u

typedef struct {
    _Alignas(128) _Atomic size_t v;
} padded_atomic_size;

typedef struct {
    _Alignas(128) _Atomic uint32_t v;
} padded_atomic_u32;

typedef struct {
    _Alignas(128) _Atomic uint32_t s[TALL_MAX_STRIPS];
} padded_strip_done;

typedef struct gemm_job {
    size_t m, n, k;
    const float *a, *b;
    float *c;
    uint32_t parts;
    int split_rows;
    int fast_pack_a;
    int tall_ahead;
    int col_ahead;
    int thin_unpacked;
    float *thin_ap_shared;
    size_t thin_m_pad;
    size_t thin_chunk_cols;
    size_t thin_nchunks;
    _Atomic uint32_t thin_next_chunk;
    size_t tall_mb;
    size_t tall_ng;
    size_t tall_slot_floats;
    size_t tall_b_stride;
    uint32_t tall_a_helpers;
    float *tall_a_ring;
    float *tall_b_pass;
    _Alignas(128) _Atomic uint32_t tall_b_ready[2][TALL_MAX_STRIPS];
    padded_strip_done tall_b_done[2];
    padded_atomic_u32 tall_a_cnt[2];
    padded_atomic_u32 tall_b_cnt[2][TALL_MAX_STRIPS];
    _Alignas(128) _Atomic uint64_t tall_claim[2][TALL_MAX_STRIPS];
    padded_atomic_size col_slot_ready[2][2];
    padded_atomic_u32 col_pack_cnt[2][2];
    // The split dimension goes in chunks_per_part chunks per part of
    // chunk_blocks blocks each. A part claims its own chunks first, so a
    // repeated call finds its data in the same cluster's cache, then takes
    // the others' unclaimed ones, so a thread sharing a matrix engine with
    // another, or running on an efficiency core, does less of the work.
    uint32_t chunks_per_part;
    size_t chunk_blocks;
    // The blocks of the split dimension the call covers.
    size_t blocks;
    _Atomic uint32_t claimed[BM_SME_MAX_THREADS];
    // The k steps one pass packs and the columns of one panel of B, split out
    // of PANEL_FLOATS. nc0 is non-zero when strip 0 uses a narrower ramp-up
    // panel ahead of the remaining nc-wide strips.
    size_t kc, nc, nc0;
    // One per-part buffer for engine parts, pack_floats apart: a block of A,
    // then in the square arrangement a fallback panel of B.
    float *packs;
    size_t pack_floats;
    // Contiguous packed-A pass buffer across all engine parts (a_pass_stride
    // floats per part), or null when each strip packs the block it multiplies.
    // Single-pass two-engine pack-ahead indexes it by global row block so
    // either engine can dynamically claim blocks from either end.
    float *a_pass_base;
    size_t a_pass_stride;
    // Whether each part takes an even cut of the blocks as one range, so that
    // a panel of B is packed once for the cut, instead of claiming chunks.
    int merge;
    // How many parts the pool ran alongside each other, set by the run before
    // the first part starts.
    uint32_t at_once;
    // The panel of B the parts pack between them and both multiply from, or
    // null when each part keeps its own. Only a cut whose parts all run at
    // once can share one, since they meet at a barrier over it.
    float *shared_panel;
    // Two of them, back to back, when a part packs the panel ahead: the
    // engines multiply one while the packer fills the other. zero when there
    // is none.
    size_t panel_floats;
    // Parts beyond `parts` that pack B (and, on single-pass two-engine calls,
    // assist with startup packing of panel 0 and A), 0 when every part
    // multiplies.
    uint32_t packers;
    bm_sme_barrier bar;
    // Lock-free two-slot ring buffer state for pack-ahead: panel_ready counts
    // published panels, part_done[p] counts panels finished by engine part p.
    _Atomic size_t panel_ready;
    padded_atomic_size part_done[BM_SME_MAX_THREADS];
    // Startup panel-0 completion count and per-block A readiness (0=unpacked,
    // 1=claimed, 2=ready) plus two-ended per-strip block ranges [lo, hi).
    _Atomic uint32_t b0_done_cnt;
    _Atomic uint8_t a_state[MAX_DYN_BLOCKS];
    _Atomic uint64_t strip_claim[MAX_DYN_STRIPS];
    // One slot per part for the phase counters, written by the part that owns
    // the slot and read once the run is over.
    gemm_phases phases[BM_SME_MAX_THREADS];
} gemm_job;

// Packs rows [0, rows) of A's columns [p0, p0 + kc) so that step p holds
// width floats, rows past the end zero. Each 16 x 16 block goes into a ZA tile
// by rows and comes out by columns, which transposes it.
__arm_locally_streaming __arm_new("za")
static void pack_a(const float *a, size_t lda, uint32_t rows, size_t p0,
                   size_t kc, uint32_t width, float *out)
{
    const svbool_t all = svptrue_b32();
    for (uint32_t g = 0; g < width; g += TILE) {
        for (size_t q = 0; q < kc; q += TILE) {
            const svbool_t cols = svwhilelt_b32_u64(q, kc);
            for (uint32_t r = 0; r < TILE; r++) {
                const uint32_t row = g + r;
                if (row < rows) {
                    svld1_hor_za32(0, r, cols, a + (size_t)row * lda + p0 + q);
                } else {
                    svld1_hor_za32(0, r, svpfalse_b(), a);
                }
            }
            const size_t steps = kc - q < TILE ? kc - q : TILE;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za32(0, c, all, out + (q + c) * width + g);
            }
        }
    }
}

// Transposes a full 32-row block of A across a multiple of 32 k-steps using
// all four ZA tiles at once, so every read from A and every write to out is a
// full 128-byte cache line instead of two separate 16-row passes over kc.
__arm_locally_streaming __arm_new("za")
static void pack_a_32(const float *a, size_t lda, size_t p0, size_t kc32,
                      float *out)
{
    const svbool_t all = svptrue_b32();
    const float *base = a + p0;
    for (size_t q = 0; q < kc32; q += SQUARE) {
        const int pf = q + PACK_AHEAD < kc32;
        for (uint32_t r = 0; r < TILE; r++) {
            const float *row = base + (size_t)r * lda + q;
            if (pf) {
                __builtin_prefetch(row + PACK_AHEAD);
            }
            svld1_hor_za32(0, r, all, row);
            svld1_hor_za32(1, r, all, row + TILE);
        }
        for (uint32_t r = 0; r < TILE; r++) {
            const float *row = base + (size_t)(r + TILE) * lda + q;
            if (pf) {
                __builtin_prefetch(row + PACK_AHEAD);
            }
            svld1_hor_za32(2, r, all, row);
            svld1_hor_za32(3, r, all, row + TILE);
        }
        float *dst0 = out + q * SQUARE;
        for (uint32_t c = 0; c < TILE; c++) {
            svst1_ver_za32(0, c, all, dst0 + c * SQUARE);
            svst1_ver_za32(2, c, all, dst0 + c * SQUARE + TILE);
        }
        float *dst1 = out + (q + TILE) * SQUARE;
        for (uint32_t c = 0; c < TILE; c++) {
            svst1_ver_za32(1, c, all, dst1 + c * SQUARE);
            svst1_ver_za32(3, c, all, dst1 + c * SQUARE + TILE);
        }
    }
}

static inline void pack_a_block(const float *a, size_t lda, uint32_t rows,
                                size_t p0, size_t kc, float *out)
{
    if (rows == SQUARE) {
        const size_t kc32 = kc & ~(size_t)(SQUARE - 1);
        if (kc32 > 0) {
            pack_a_32(a, lda, p0, kc32, out);
        }
        if (kc > kc32) {
            pack_a(a, lda, SQUARE, p0 + kc32, kc - kc32, SQUARE,
                   out + kc32 * SQUARE);
        }
    } else {
        pack_a(a, lda, rows, p0, kc, SQUARE, out);
    }
}

// The columns of B a step of the pack reads at once, as blocks of 32. A step
// reads this many columns of every row of the panel: at 32 it pulls one cache
// line of each row of B and returns to that row only after the whole panel has
// been walked, which is one line a row, a stride apart, and no stream for the
// prefetcher to follow. At four it reads 512 bytes of a row before moving to
// the next, and the four blocks it writes are four streams that each still
// advance a line at a time.
#define PACK_B_GROUP 4u

// Copies a block of 32 columns, a whole cache line, and leaves it out of the
// cache on the way: the multiply streams the panel once, so the write does not
// need the read for ownership that a cached store pays for first.
static inline void pack_b_block(float *dst, const float *src)
{
    __asm__ volatile("ldp q0, q1, [%1]\n\t"
                     "ldp q2, q3, [%1, #32]\n\t"
                     "ldp q4, q5, [%1, #64]\n\t"
                     "ldp q6, q7, [%1, #96]\n\t"
                     "stnp q0, q1, [%0]\n\t"
                     "stnp q2, q3, [%0, #32]\n\t"
                     "stnp q4, q5, [%0, #64]\n\t"
                     "stnp q6, q7, [%0, #96]"
                     :
                     : "r"(dst), "r"(src)
                     : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                       "memory");
}

static inline void pack_b_block_cached(float *dst, const float *src)
{
    __asm__ volatile("ldp q0, q1, [%1]\n\t"
                     "ldp q2, q3, [%1, #32]\n\t"
                     "ldp q4, q5, [%1, #64]\n\t"
                     "ldp q6, q7, [%1, #96]\n\t"
                     "stp q0, q1, [%0]\n\t"
                     "stp q2, q3, [%0, #32]\n\t"
                     "stp q4, q5, [%0, #64]\n\t"
                     "stp q6, q7, [%0, #96]"
                     :
                     : "r"(dst), "r"(src)
                     : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
                       "memory");
}

// Packs columns [0, cols) of rows [0, kc) of B, row stride ldb, into blocks
// of 32 columns, each holding its kc rows of 32 floats in turn, the columns
// past cols zero. panel_floats is the size of the whole panel the columns
// belong to, which is what decides the copy: a part that packs a slice of a
// panel another part packs the rest of passes the panel's size, so that a
// panel past BIG_PANEL_FLOATS keeps the grouped copy whichever slice it packs.
//
// A panel of BIG_PANEL_FLOATS or more whose strip is a whole number of groups,
// read from rows that start on a cache line, packs a group at a time, so a step
// reads 512 bytes of a row and writes past the cache. Every other panel keeps
// the block-at-a-time copy: a smaller panel is read back from L2 by the
// multiply, and writing it past the cache made 1536^3 3% slower at 2 MiB and,
// once a pass follows k, 1536^3 2.5% and 2560^3 5% slower at 3 to 5 MiB; rows
// that do not start on a line split every 128-byte read in two, and 3000^3 ran
// 4% slower and 2000^3 5% slower that way.
static void pack_b(const float *b, size_t ldb, size_t kc, size_t cols,
                   size_t panel_floats, float *out)
{
    const size_t groups = PACK_B_GROUP * SQUARE;
    if (panel_floats >= BIG_PANEL_FLOATS && cols % groups == 0 &&
        ldb % SQUARE == 0 &&
        ((uintptr_t)b & (SQUARE * sizeof(float) - 1)) == 0) {
        for (size_t j0 = 0; j0 < cols; j0 += groups) {
            for (size_t p = 0; p < kc; p++) {
                const float *src = b + p * ldb + j0;
                float *dst = out + j0 * kc + p * SQUARE;
                for (unsigned g = 0; g < PACK_B_GROUP; g++) {
                    pack_b_block(dst, src);
                    dst += kc * SQUARE;
                    src += SQUARE;
                }
            }
        }
        return;
    }
    if (kc > KCMAX_BIG && panel_floats >= TALL_STRIP_DEEP_FLOATS &&
        cols % groups == 0 && ldb % SQUARE == 0 &&
        ((uintptr_t)b & (SQUARE * sizeof(float) - 1)) == 0) {
        for (size_t j0 = 0; j0 < cols; j0 += groups) {
            for (size_t p = 0; p < kc; p++) {
                const float *src = b + p * ldb + j0;
                float *dst = out + j0 * kc + p * SQUARE;
                for (unsigned g = 0; g < PACK_B_GROUP; g++) {
                    pack_b_block_cached(dst, src);
                    dst += kc * SQUARE;
                    src += SQUARE;
                }
            }
        }
        return;
    }
    for (size_t j0 = 0; j0 < cols; j0 += SQUARE) {
        const size_t width = cols - j0 < SQUARE ? cols - j0 : SQUARE;
        for (size_t p = 0; p < kc; p++) {
            float *dst = out + j0 * kc + p * SQUARE;
            memcpy(dst, b + p * ldb + j0, width * sizeof(float));
            for (size_t j = width; j < SQUARE; j++) {
                dst[j] = 0.0f;
            }
        }
    }
}

// The row of C a tile slice maps to, or C itself with no element on for a row past
// the block, so a predicated load or store never touches memory it must not.
#define ROW_AT(r) ((r) < rows ? c + (size_t)(r) * ldc : c)
#define ON_AT(r, pred) ((r) < rows ? (pred) : svpfalse_b())

#define WIDE_STEP(zn, zm)                                                      \
    do {                                                                       \
        svmopa_za32_f32_m(0, all, all, zn, svget4(zm, 0));                     \
        svmopa_za32_f32_m(1, all, all, zn, svget4(zm, 1));                     \
        svmopa_za32_f32_m(2, all, all, zn, svget4(zm, 2));                     \
        svmopa_za32_f32_m(3, all, all, zn, svget4(zm, 3));                     \
    } while (0)

// C[0..rows) x [0..64) (+)= Ap * B for kc steps, four tiles side by side.
static inline __attribute__((always_inline)) void
wide_block(const float *ap, const float *b, size_t ldb, float *c, size_t ldc,
           uint32_t rows, size_t cols, size_t kc, int accumulate)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t live = svwhilelt_c32_u64(0, cols, 4);
    const svbool_t on0 = svwhilelt_b32_u64(0, cols);
    const svbool_t on1 = svwhilelt_b32_u64(TILE, cols);
    const svbool_t on2 = svwhilelt_b32_u64(2 * TILE, cols);
    const svbool_t on3 = svwhilelt_b32_u64(3 * TILE, cols);
    if (accumulate) {
        for (uint32_t r = 0; r < TILE; r++) {
            const float *row = ROW_AT(r);
            svld1_hor_za32(0, r, ON_AT(r, on0), row);
            svld1_hor_za32(1, r, ON_AT(r, on1), row + TILE);
            svld1_hor_za32(2, r, ON_AT(r, on2), row + 2 * TILE);
            svld1_hor_za32(3, r, ON_AT(r, on3), row + 3 * TILE);
        }
    } else {
        svzero_za();
    }
    size_t p = 0;
    for (; p + 4 <= kc; p += 4) {
        const svfloat32x4_t zn = svld1_f32_x4(svptrue_c32(), ap + p * TILE);
        const svfloat32x4_t zm0 = svld1_f32_x4(live, b + p * ldb);
        const svfloat32x4_t zm1 = svld1_f32_x4(live, b + (p + 1) * ldb);
        const svfloat32x4_t zm2 = svld1_f32_x4(live, b + (p + 2) * ldb);
        const svfloat32x4_t zm3 = svld1_f32_x4(live, b + (p + 3) * ldb);
        WIDE_STEP(svget4(zn, 0), zm0);
        WIDE_STEP(svget4(zn, 1), zm1);
        WIDE_STEP(svget4(zn, 2), zm2);
        WIDE_STEP(svget4(zn, 3), zm3);
    }
    for (; p < kc; p++) {
        const svfloat32_t zn = svld1_f32(all, ap + p * TILE);
        const svfloat32x4_t zm = svld1_f32_x4(live, b + p * ldb);
        WIDE_STEP(zn, zm);
    }
    for (uint32_t r = 0; r < rows; r++) {
        float *row = c + (size_t)r * ldc;
        svst1_hor_za32(0, r, on0, row);
        svst1_hor_za32(1, r, on1, row + TILE);
        svst1_hor_za32(2, r, on2, row + 2 * TILE);
        svst1_hor_za32(3, r, on3, row + 3 * TILE);
    }
}

#define SQUARE_STEP(zn0, zn1, zm0, zm1)                                        \
    do {                                                                       \
        svmopa_za32_f32_m(0, all, all, zn0, zm0);                              \
        svmopa_za32_f32_m(1, all, all, zn0, zm1);                              \
        svmopa_za32_f32_m(2, all, all, zn1, zm0);                              \
        svmopa_za32_f32_m(3, all, all, zn1, zm1);                              \
    } while (0)

// Two k steps from four-register loads of A and B, 2 x 32 floats each.
#define SQUARE_PAIR(zn, zm)                                                    \
    do {                                                                       \
        SQUARE_STEP(svget4(zn, 0), svget4(zn, 1), svget4(zm, 0),               \
                    svget4(zm, 1));                                            \
        SQUARE_STEP(svget4(zn, 2), svget4(zn, 3), svget4(zm, 2),               \
                    svget4(zm, 3));                                            \
    } while (0)

// C[0..rows) x [0..32) (+)= Ap * Bp for kc steps, both packed 32 floats a
// step, tiles in a 2 x 2 square: tiles 0 and 1 hold rows 0 to 15, tiles 2
// and 3 rows 16 to 31.
static inline __attribute__((always_inline)) void
square_block(const float *ap, const float *bp, float *c, size_t ldc,
             uint32_t rows, size_t cols, size_t kc, int accumulate, int last,
             gemm_phases *ph)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svbool_t left = svwhilelt_b32_u64(0, cols);
    const svbool_t right = svwhilelt_b32_u64(TILE, cols);
    uint64_t since = phase_now();
    if (accumulate) {
        if (rows < SQUARE) {
            svzero_za();
        }
        const uint32_t top_rows = rows < TILE ? rows : TILE;
        const float *row = c;
        for (uint32_t r = 0; r < top_rows; r++) {
            svld1_hor_za32(0, r, left, row);
            svld1_hor_za32(1, r, right, row + TILE);
            row += ldc;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svld1_hor_za32(2, r, left, row);
            svld1_hor_za32(3, r, right, row + TILE);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    phase_since(ph, PHASE_C_LOAD, since);
    since = phase_now();
    const svcount_t full = svptrue_c32();
    size_t p = 0;
    if (kc >= 4) {
        // Two sets of registers take turns: the loads for the next two steps
        // go out before this pair's outer products, so the matrix engine does
        // not wait on them, and nothing is copied between registers.
        svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
        svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
        for (; p + 6 <= kc; p += 4) {
            const svfloat32x4_t zn1 =
                svld1_f32_x4(full, ap + (p + 2) * SQUARE);
            const svfloat32x4_t zm1 =
                svld1_f32_x4(full, bp + (p + 2) * SQUARE);
            SQUARE_PAIR(zn0, zm0);
            zn0 = svld1_f32_x4(full, ap + (p + 4) * SQUARE);
            zm0 = svld1_f32_x4(full, bp + (p + 4) * SQUARE);
            SQUARE_PAIR(zn1, zm1);
        }
        SQUARE_PAIR(zn0, zm0);
        p += 2;
    }
    for (; p < kc; p++) {
        const svfloat32x2_t zn = svld1_f32_x2(full, ap + p * SQUARE);
        const svfloat32x2_t zm = svld1_f32_x2(full, bp + p * SQUARE);
        SQUARE_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
                    svget2(zm, 1));
    }
    phase_since(ph, PHASE_MUL, since);
    since = phase_now();
    if (last && cols >= SQUARE) {
        // A store that skips the cache reads each row out of ZA first, which
        // costs more than it saves wherever the engines bound the call: 768^3
        // took 9% and 4096x4096x64 37% longer this way than storing from the
        // tile. Only a product bound by writing C keeps it, and the caller
        // says when: the short-k path over a C past the caches, where
        // 4096x4096x17 took 40% and 8192x8192x17 81% longer without it.
        const svfloat32_t none = svundef_f32();
        for (uint32_t r = 0; r < TILE && r < rows; r++) {
            svstnt1_f32_x2(full, c + (size_t)r * ldc,
                           svcreate2(svread_hor_za32_f32_m(none, all, 0, r),
                                     svread_hor_za32_f32_m(none, all, 1, r)));
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svstnt1_f32_x2(full, c + (size_t)(r + TILE) * ldc,
                           svcreate2(svread_hor_za32_f32_m(none, all, 2, r),
                                     svread_hor_za32_f32_m(none, all, 3, r)));
        }
        phase_since(ph, PHASE_C_STORE, since);
        return;
    }
    const uint32_t top_rows = rows < TILE ? rows : TILE;
    float *row = c;
    for (uint32_t r = 0; r < top_rows; r++) {
        svst1_hor_za32(0, r, left, row);
        svst1_hor_za32(1, r, right, row + TILE);
        row += ldc;
    }
    for (uint32_t r = 0; r + TILE < rows; r++) {
        svst1_hor_za32(2, r, left, row);
        svst1_hor_za32(3, r, right, row + TILE);
        row += ldc;
    }
    phase_since(ph, PHASE_C_STORE, since);
}

// Rows of C for a k that fits one tile row: A's block of rows is transposed
// into ap once and B is read in place, so nothing packs B. The square
// arrangement packs a panel as deep as the whole of B for a k this short,
// which is a copy of B per chunk for one tile's worth of arithmetic; here B is
// read where it lies, once per 16-row block of A. Ours to ours, 256x256x16 went
// from 3.38 us on the packed panel to 2.21 here, 1024x1024x16 from 36.5 to 24.5
// and 2048x2048x16 from 141 to 68.
// The whole block of rows stays in one streaming region: entering it with ZA
// costs about 16 ns, as much as a short block's arithmetic.
__arm_locally_streaming __arm_new("za")
static void narrow_k_rows(const float *a, size_t lda, const float *b,
                          size_t ldb, float *c, size_t ldc, uint32_t rows,
                          size_t cols, size_t k, float *ap)
{
    const svbool_t all = svptrue_b32();
    for (uint32_t i0 = 0; i0 < rows; i0 += TILE) {
        const uint32_t block = rows - i0 < TILE ? rows - i0 : TILE;
        const svbool_t on = svwhilelt_b32_u64(0, k);
        for (uint32_t r = 0; r < TILE; r++) {
            if (r < block) {
                svld1_hor_za32(0, r, on, a + (size_t)(i0 + r) * lda);
            } else {
                svld1_hor_za32(0, r, svpfalse_b(), a);
            }
        }
        for (size_t t = 0; t < k; t++) {
            svst1_ver_za32(0, t, all, ap + (size_t)t * TILE);
        }
        for (size_t j = 0; j < cols; j += WIDE_COLS) {
            wide_block(ap, b + j, ldb, c + (size_t)i0 * ldc + j, ldc, block,
                       cols - j, k, 0);
        }
    }
}

// A row of blocks in one stay in streaming mode: entering it with ZA costs
// about 16 ns, as much as a short block's arithmetic.
__arm_locally_streaming __arm_new("za")
static void wide_panel(const float *ap, const float *b, size_t ldb, float *c,
                       size_t ldc, uint32_t rows, size_t cols, size_t kc,
                       int accumulate)
{
    for (size_t j = 0; j < cols; j += WIDE_COLS) {
        wide_block(ap, b + j, ldb, c + j, ldc, rows, cols - j, kc, accumulate);
    }
}

__arm_locally_streaming __arm_new("za")
static void square_panel(const float *ap, const float *bp, float *c,
                         size_t ldc, uint32_t rows, size_t cols, size_t kc,
                         int accumulate, int last, gemm_phases *ph)
{
    for (size_t j = 0; j < cols; j += SQUARE) {
        square_block(ap, bp + j * kc, c + j, ldc, rows, cols - j, kc,
                     accumulate, last, ph);
    }
}

// C[0..rows) x [0..32) (+)= Ap * B[0..kc, 0..32) reading B unpacked in place
// (32 floats = one 128-byte cache line per k step) with 2x2 outer products.
static inline __attribute__((always_inline)) void
square_unpacked_block(const float *ap, const float *b, size_t ldb, float *c,
                      size_t ldc, uint32_t rows, size_t cols, size_t kc,
                      int accumulate, int pf)
    __arm_streaming __arm_inout("za")
{
    const svbool_t all = svptrue_b32();
    const svcount_t full = svptrue_c32();
    const svcount_t live = svwhilelt_c32_u64(0, cols, 2);
    const svbool_t left = svwhilelt_b32_u64(0, cols);
    const svbool_t right = svwhilelt_b32_u64(TILE, cols);
    if (accumulate) {
        if (rows < SQUARE) {
            svzero_za();
        }
        const uint32_t top = rows < TILE ? rows : TILE;
        const float *row = c;
        for (uint32_t r = 0; r < top; r++) {
            svld1_hor_za32(0, r, left, row);
            svld1_hor_za32(1, r, right, row + TILE);
            row += ldc;
        }
        for (uint32_t r = 0; r + TILE < rows; r++) {
            svld1_hor_za32(2, r, left, row);
            svld1_hor_za32(3, r, right, row + TILE);
            row += ldc;
        }
    } else {
        svzero_za();
    }
    size_t p = 0;
    for (; p + 4 <= kc; p += 4) {
        if (pf && p + 12 <= kc) {
            __builtin_prefetch(b + (p + 8) * ldb);
            __builtin_prefetch(b + (p + 9) * ldb);
            __builtin_prefetch(b + (p + 10) * ldb);
            __builtin_prefetch(b + (p + 11) * ldb);
        }
        const svfloat32x4_t zn0 = svld1_f32_x4(full, ap + p * SQUARE);
        const svfloat32x4_t zn1 = svld1_f32_x4(full, ap + (p + 2) * SQUARE);
        const svfloat32x2_t zm0 = svld1_f32_x2(live, b + p * ldb);
        const svfloat32x2_t zm1 = svld1_f32_x2(live, b + (p + 1) * ldb);
        const svfloat32x2_t zm2 = svld1_f32_x2(live, b + (p + 2) * ldb);
        const svfloat32x2_t zm3 = svld1_f32_x2(live, b + (p + 3) * ldb);
        SQUARE_STEP(svget4(zn0, 0), svget4(zn0, 1), svget2(zm0, 0),
                    svget2(zm0, 1));
        SQUARE_STEP(svget4(zn0, 2), svget4(zn0, 3), svget2(zm1, 0),
                    svget2(zm1, 1));
        SQUARE_STEP(svget4(zn1, 0), svget4(zn1, 1), svget2(zm2, 0),
                    svget2(zm2, 1));
        SQUARE_STEP(svget4(zn1, 2), svget4(zn1, 3), svget2(zm3, 0),
                    svget2(zm3, 1));
    }
    for (; p < kc; p++) {
        const svfloat32x2_t zn = svld1_f32_x2(full, ap + p * SQUARE);
        const svfloat32x2_t zm = svld1_f32_x2(live, b + p * ldb);
        SQUARE_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0),
                    svget2(zm, 1));
    }
    const uint32_t top = rows < TILE ? rows : TILE;
    float *row = c;
    for (uint32_t r = 0; r < top; r++) {
        svst1_hor_za32(0, r, left, row);
        svst1_hor_za32(1, r, right, row + TILE);
        row += ldc;
    }
    for (uint32_t r = 0; r + TILE < rows; r++) {
        svst1_hor_za32(2, r, left, row);
        svst1_hor_za32(3, r, right, row + TILE);
        row += ldc;
    }
}

// Walks a column slice [0, cols) over unpacked B for one k pass: keeps each
// 32- or 64-column strip of B hot in L1/L2 across all row blocks of A, using
// 2x2 outer products for 32-row blocks and a 16x64 wide block for a trailing
// 1..16-row remainder so partial rows avoid wasted tile work.
__arm_locally_streaming __arm_new("za")
static void thin_unpacked_panel(const float *ap_all, size_t m, const float *b,
                                size_t ldb, float *c, size_t ldc, size_t cols,
                                size_t kc, int accumulate)
{
    const size_t full32 = (m / SQUARE) * SQUARE;
    const uint32_t tail = (uint32_t)(m - full32);
    if (tail == 0 || tail > TILE) {
        for (size_t j = 0; j < cols; j += SQUARE) {
            for (size_t i0 = 0; i0 < m; i0 += SQUARE) {
                const uint32_t rows =
                    (uint32_t)(m - i0 < SQUARE ? m - i0 : SQUARE);
                square_unpacked_block(ap_all + i0 * kc, b + j, ldb,
                                      c + i0 * ldc + j, ldc, rows, cols - j, kc,
                                      accumulate, i0 == 0);
            }
        }
        return;
    }
    for (size_t j = 0; j < cols; j += WIDE_COLS) {
        const size_t rem_cols = cols - j;
        for (size_t i0 = 0; i0 < full32; i0 += SQUARE) {
            square_unpacked_block(ap_all + i0 * kc, b + j, ldb,
                                  c + i0 * ldc + j, ldc, SQUARE, rem_cols, kc,
                                  accumulate, i0 == 0);
            if (rem_cols > SQUARE) {
                square_unpacked_block(ap_all + i0 * kc, b + j + SQUARE, ldb,
                                      c + i0 * ldc + j + SQUARE, ldc, SQUARE,
                                      rem_cols - SQUARE, kc, accumulate,
                                      i0 == 0);
            }
        }
        wide_block(ap_all + full32 * kc, b + j, ldb, c + full32 * ldc + j, ldc,
                   tail, rem_cols, kc, accumulate);
    }
}

static void thin_pack_a_pass(const float *a, size_t m, size_t k, size_t p0,
                             size_t pkc, float *dst)
{
    const size_t full32 = (m / SQUARE) * SQUARE;
    const uint32_t tail = (uint32_t)(m - full32);
    for (size_t i0 = 0; i0 < full32; i0 += SQUARE) {
        pack_a(a + i0 * k, k, SQUARE, p0, pkc, SQUARE, dst + i0 * pkc);
    }
    if (tail > TILE) {
        pack_a(a + full32 * k, k, tail, p0, pkc, SQUARE, dst + full32 * pkc);
    } else if (tail > 0) {
        pack_a(a + full32 * k, k, tail, p0, pkc, TILE, dst + full32 * pkc);
    }
}

static inline int thin_unpacked_shape(size_t m, size_t n, size_t k)
{
    if (!(m > TILE && k > 32 && n > NARROW_COLS)) {
        return 0;
    }
    if (m <= THIN_UNPACKED_MAX_M) {
        return 1;
    }
    if (m > THIN_UNPACKED_WIDE_M || m >= n) {
        return 0;
    }
    if (n >= COL_AHEAD_MIN_COLS && n < THIN_COL_AHEAD_MIN_N &&
        (double)n * (double)k * (double)sizeof(float) >=
            (double)COL_AHEAD_MIN_B) {
        return 0;
    }
    return 1;
}

static inline size_t thin_unpacked_align(size_t m)
{
    const size_t tail = m % SQUARE;
    return (tail > 0 && tail <= TILE) ? WIDE_COLS : SQUARE;
}

static void gemm_thin_unpacked(gemm_job *job, float *ap_local)
{
    const size_t n = job->n, k = job->k;
    const size_t m_pad = job->thin_m_pad;
    for (;;) {
        const uint32_t ch = atomic_fetch_add_explicit(&job->thin_next_chunk, 1,
                                                      memory_order_relaxed);
        if (ch >= job->thin_nchunks) {
            break;
        }
        const size_t c0 = (size_t)ch * job->thin_chunk_cols;
        const size_t c1 =
            c0 + job->thin_chunk_cols < n ? c0 + job->thin_chunk_cols : n;
        for (size_t p0 = 0; p0 < k; p0 += THIN_UNPACKED_KC) {
            const size_t pkc =
                k - p0 < THIN_UNPACKED_KC ? k - p0 : THIN_UNPACKED_KC;
            const float *ap;
            if (job->thin_ap_shared != NULL) {
                ap = job->thin_ap_shared + p0 * m_pad;
            } else {
                thin_pack_a_pass(job->a, job->m, k, p0, pkc, ap_local);
                ap = ap_local;
            }
            thin_unpacked_panel(ap, job->m, job->b + p0 * n + c0, n,
                                job->c + c0, n, c1 - c0, pkc, p0 > 0);
        }
    }
}

// The same copy with PACK_AHEAD floats of each row asked for in advance, for
// the one shape whose pass reads a page of each row: sixteen segments are in
// flight before the block needs them, which took the narrow product from 1.12
// to 1.03 ms on the pool. It is a second function rather than a parameter
// because the test of that parameter in the row loop cost 17% on every shape
// that does not use it, 8x4096x4096 among them.
__arm_locally_streaming __arm_new("za")
static void pack_a_ahead(const float *a, size_t lda, uint32_t rows, size_t p0,
                         size_t kc, uint32_t width, float *out)
{
    const svbool_t all = svptrue_b32();
    for (uint32_t g = 0; g < width; g += TILE) {
        for (size_t q = 0; q < kc; q += TILE) {
            const svbool_t cols = svwhilelt_b32_u64(q, kc);
            for (uint32_t r = 0; r < TILE; r++) {
                const uint32_t row = g + r;
                if (row < rows) {
                    if (q + PACK_AHEAD < kc) {
                        __builtin_prefetch(a + (size_t)row * lda + p0 + q +
                                           PACK_AHEAD);
                    }
                    svld1_hor_za32(0, r, cols, a + (size_t)row * lda + p0 + q);
                } else {
                    svld1_hor_za32(0, r, svpfalse_b(), a);
                }
            }
            const size_t steps = kc - q < TILE ? kc - q : TILE;
            for (uint32_t c = 0; c < steps; c++) {
                svst1_ver_za32(0, c, all, out + (q + c) * width + g);
            }
        }
    }
}

// A narrow B with the work to keep every performance core busy: the shapes
// that take every performance core and the wide transposing pass, and the only
// ones the two pay on. Below this much arithmetic the extra threads and the
// extra lookahead both cost more than they save (2048x32x2048 measured 0.86 on
// two threads and 0.73 with both, and the pass width alone was worth nothing
// there), and every other shape keeps the pass it had.
static int narrow_wide(size_t m, size_t n, size_t k)
{
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    return m > TILE && k > 32 && n <= NARROW_COLS && flops >= 5.0e8;
}

// The blocks of rows [r0, r1) of C one part multiplies over one panel of B:
// columns [jc, jc + nc) of it, kc steps deep from k step p0. apass holds the
// part's rows of A packed for this pass, or is null when each block packs the
// block it multiplies.
static void gemm_strip(gemm_job *job, float *ap, gemm_phases *ph, size_t r0,
                       size_t r1, size_t p0, size_t kc, size_t jc, size_t nc,
                       const float *panel, float *apass, int last,
                       int wide_ahead)
{
    const size_t n = job->n, k = job->k;
    for (size_t i0 = r0; i0 < r1; i0 += SQUARE) {
        const uint32_t rows =
            (uint32_t)(r1 - i0 < SQUARE ? r1 - i0 : SQUARE);
        const float *block = apass != NULL ? apass + (i0 - r0) * kc : ap;
        if (apass == NULL) {
            const uint64_t since = phase_now();
            if (wide_ahead) {
                pack_a_ahead(job->a + i0 * k, k, rows, p0, kc, SQUARE, ap);
            } else if (job->fast_pack_a) {
                pack_a_block(job->a + i0 * k, k, rows, p0, kc, ap);
            } else {
                pack_a(job->a + i0 * k, k, rows, p0, kc, SQUARE, ap);
            }
            phase_since(ph, PHASE_PACK_A, since);
        }
        square_panel(block, panel, job->c + i0 * n + jc, n, rows, nc, kc,
                     p0 > 0, last, ph);
    }
}

// C rows [r0, r1) and columns [c0, c1) of the product. part is the index of
// the part running it and share how many parts pack one panel of B between
// them, or 0 when this part packs the whole panel itself.
static void gemm_rect(gemm_job *job, float *ap, uint32_t part, uint32_t share,
                      size_t r0, size_t r1, size_t c0, size_t c1)
{
    const size_t n = job->n, k = job->k;
    gemm_phases *ph = &job->phases[part];
    uint64_t since = phase_now();
    if (r0 >= r1 || c0 >= c1) {
        return;
    }
    if (k == 0) {
        for (size_t r = r0; r < r1; r++) {
            memset(job->c + r * n + c0, 0, (c1 - c0) * sizeof(float));
        }
        return;
    }
    const int ahead = narrow_wide(job->m, n, k);
    const int stream_c =
        !job->merge &&
        (double)job->m * (double)n * (double)sizeof(float) >= (double)STREAM_C;
    if (k <= TILE && r1 - r0 > TILE) {
        narrow_k_rows(job->a + r0 * k, k, job->b + c0, n,
                      job->c + r0 * n + c0, n, (uint32_t)(r1 - r0), c1 - c0, k,
                      ap);
        return;
    }
    if (r1 - r0 <= TILE) {
        // The wide arrangement keeps the plain pass whatever the shape: with a
        // bound that is not a constant its loop costs 4% at 16x1024x1024, and
        // the pass width it buys is worth nothing to 16 rows.
        const uint32_t rows = (uint32_t)(r1 - r0);
        for (size_t p0 = 0; p0 < k; p0 += KC) {
            const size_t kc = k - p0 < KC ? k - p0 : KC;
            pack_a(job->a + r0 * k, k, rows, p0, kc, TILE, ap);
            wide_panel(ap, job->b + p0 * n + c0, n, job->c + r0 * n + c0, n,
                       rows, c1 - c0, kc, p0 > 0);
        }
        return;
    }
    const size_t kcmax = job->kc;
    const size_t ncmax = job->nc;
    // The columns of the panel each part packs, rounded up to whole blocks of
    // 32 so the slices meet on block boundaries, and never narrower than one
    // block: a panel of fewer columns than the parts have blocks is packed by
    // the first part alone. The last slice holds the remainder.
    const size_t share_cols =
        share != 0
            ? ((ncmax + share - 1) / share + SQUARE - 1) / SQUARE * SQUARE
            : 0;
    float *panel = share != 0 ? job->shared_panel : ap + kcmax * SQUARE;
    // A pass packs each block of its rows once into this buffer and every
    // strip multiplies from it.
    float *apass = job->a_pass_base != NULL
                       ? job->a_pass_base + job->a_pass_stride * part
                       : NULL;
    for (size_t p0 = 0; p0 < k; p0 += kcmax) {
        const size_t kc = k - p0 < kcmax ? k - p0 : kcmax;
        if (apass != NULL) {
            for (size_t i0 = r0; i0 < r1; i0 += SQUARE) {
                const uint32_t rows =
                    (uint32_t)(r1 - i0 < SQUARE ? r1 - i0 : SQUARE);
                since = phase_now();
                if (ahead) {
                    pack_a_ahead(job->a + i0 * k, k, rows, p0, kc, SQUARE,
                                 apass + (i0 - r0) * kc);
                } else if (job->fast_pack_a) {
                    pack_a_block(job->a + i0 * k, k, rows, p0, kc,
                                 apass + (i0 - r0) * kc);
                } else {
                    pack_a(job->a + i0 * k, k, rows, p0, kc, SQUARE,
                           apass + (i0 - r0) * kc);
                }
                phase_since(ph, PHASE_PACK_A, since);
            }
        }
        for (size_t jc = c0; jc < c1; jc += ncmax) {
            const size_t nc = c1 - jc < ncmax ? c1 - jc : ncmax;
            since = phase_now();
            if (share == 0) {
                pack_b(job->b + p0 * n + jc, n, kc, nc, kc * nc, panel);
            } else {
                const size_t lo = part * share_cols;
                const size_t hi = lo + share_cols < nc ? lo + share_cols : nc;
                if (lo < hi) {
                    pack_b(job->b + p0 * n + jc + lo, n, kc, hi - lo, kc * nc,
                           panel + lo * kc);
                }
            }
            phase_since(ph, PHASE_PACK_B, since);
            since = phase_now();
            if (share != 0) {
                bm_sme_barrier_wait(&job->bar);
            }
            phase_since(ph, PHASE_BARRIER, since);
            gemm_strip(job, ap, ph, r0, r1, p0, kc, jc, nc, panel, apass,
                       stream_c && p0 + kc == k, ahead);
            if (share != 0) {
                // Nothing packs the next panel until every part has read this
                // one to the end.
                since = phase_now();
                bm_sme_barrier_wait(&job->bar);
                phase_since(ph, PHASE_BARRIER, since);
            }
        }
    }
}

// The panel of B a cut by rows walks at step t: the pass it belongs to, then
// its strip. Every part of the cut walks all of them in this order, which is
// what lets one part pack the panel the others are about to need.
static size_t gemm_strips(const gemm_job *job)
{
    if (job->nc0 != 0) {
        return 1 + (job->n - job->nc0 + job->nc - 1) / job->nc;
    }
    return (job->n + job->nc - 1) / job->nc;
}

static void gemm_panel_at(const gemm_job *job, size_t t, size_t strips,
                          size_t *p0, size_t *kc, size_t *jc, size_t *nc)
{
    const size_t pass = t / strips;
    const size_t strip = t - pass * strips;
    *p0 = pass * job->kc;
    *kc = job->k - *p0 < job->kc ? job->k - *p0 : job->kc;
    if (job->nc0 != 0) {
        if (strip == 0) {
            *jc = 0;
            *nc = job->nc0;
        } else {
            *jc = job->nc0 + (strip - 1) * job->nc;
            *nc = job->n - *jc < job->nc ? job->n - *jc : job->nc;
        }
        return;
    }
    *jc = strip * job->nc;
    *nc = job->n - *jc < job->nc ? job->n - *jc : job->nc;
}

// NEON 4x4 transpose helper used by startup helpers so they can pack blocks of
// A on idle performance cores without entering streaming mode or contending
// for the matrix engines.
static inline void neon_trn4x4(float32x4_t r0, float32x4_t r1, float32x4_t r2,
                               float32x4_t r3, float *out, size_t g)
{
    const float32x4_t t0 = vtrn1q_f32(r0, r1);
    const float32x4_t t1 = vtrn2q_f32(r0, r1);
    const float32x4_t t2 = vtrn1q_f32(r2, r3);
    const float32x4_t t3 = vtrn2q_f32(r2, r3);
    const float32x4_t c0 = vreinterpretq_f32_f64(
        vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    const float32x4_t c1 = vreinterpretq_f32_f64(
        vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    const float32x4_t c2 = vreinterpretq_f32_f64(
        vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    const float32x4_t c3 = vreinterpretq_f32_f64(
        vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    vst1q_f32(out + 0 * SQUARE + g, c0);
    vst1q_f32(out + 1 * SQUARE + g, c1);
    vst1q_f32(out + 2 * SQUARE + g, c2);
    vst1q_f32(out + 3 * SQUARE + g, c3);
}

static void pack_a_neon_block(const float *a, size_t lda, uint32_t rows,
                              size_t p0, size_t kc, float *out)
{
    const float *base = a + p0;
    size_t q = 0;
    if (rows == SQUARE) {
        for (; q + 16 <= kc; q += 16) {
            const int pf = q + PACK_AHEAD < kc;
            float *dst = out + q * SQUARE;
            for (uint32_t g = 0; g < SQUARE; g += 4) {
                const float *s0 = base + (size_t)(g + 0) * lda + q;
                const float *s1 = base + (size_t)(g + 1) * lda + q;
                const float *s2 = base + (size_t)(g + 2) * lda + q;
                const float *s3 = base + (size_t)(g + 3) * lda + q;
                if (pf) {
                    __builtin_prefetch(s0 + PACK_AHEAD);
                    __builtin_prefetch(s1 + PACK_AHEAD);
                    __builtin_prefetch(s2 + PACK_AHEAD);
                    __builtin_prefetch(s3 + PACK_AHEAD);
                }
                neon_trn4x4(vld1q_f32(s0 + 0), vld1q_f32(s1 + 0),
                            vld1q_f32(s2 + 0), vld1q_f32(s3 + 0),
                            dst + 0 * SQUARE, g);
                neon_trn4x4(vld1q_f32(s0 + 4), vld1q_f32(s1 + 4),
                            vld1q_f32(s2 + 4), vld1q_f32(s3 + 4),
                            dst + 4 * SQUARE, g);
                neon_trn4x4(vld1q_f32(s0 + 8), vld1q_f32(s1 + 8),
                            vld1q_f32(s2 + 8), vld1q_f32(s3 + 8),
                            dst + 8 * SQUARE, g);
                neon_trn4x4(vld1q_f32(s0 + 12), vld1q_f32(s1 + 12),
                            vld1q_f32(s2 + 12), vld1q_f32(s3 + 12),
                            dst + 12 * SQUARE, g);
            }
        }
        for (; q < kc; q++) {
            float *dst = out + q * SQUARE;
            for (uint32_t r = 0; r < SQUARE; r++) {
                dst[r] = base[(size_t)r * lda + q];
            }
        }
        return;
    }
    for (; q + 4 <= kc; q += 4) {
        uint32_t g = 0;
        for (; g + 4 <= rows; g += 4) {
            const float *s0 = base + (size_t)(g + 0) * lda + q;
            const float *s1 = base + (size_t)(g + 1) * lda + q;
            const float *s2 = base + (size_t)(g + 2) * lda + q;
            const float *s3 = base + (size_t)(g + 3) * lda + q;
            neon_trn4x4(vld1q_f32(s0), vld1q_f32(s1), vld1q_f32(s2),
                        vld1q_f32(s3), out + q * SQUARE, g);
        }
        for (size_t c = 0; c < 4; c++) {
            float *dst = out + (q + c) * SQUARE;
            for (uint32_t r = g; r < rows; r++) {
                dst[r] = base[(size_t)r * lda + q + c];
            }
            for (uint32_t r = rows; r < SQUARE; r++) {
                dst[r] = 0.0f;
            }
        }
    }
    for (; q < kc; q++) {
        float *dst = out + q * SQUARE;
        for (uint32_t r = 0; r < rows; r++) {
            dst[r] = base[(size_t)r * lda + q];
        }
        for (uint32_t r = rows; r < SQUARE; r++) {
            dst[r] = 0.0f;
        }
    }
}

static inline int claim_lo(_Atomic uint64_t *range, size_t *blk)
{
    uint64_t cur = atomic_load_explicit(range, memory_order_relaxed);
    for (;;) {
        const uint32_t lo = (uint32_t)cur;
        const uint32_t hi = (uint32_t)(cur >> 32);
        if (lo >= hi) {
            return 0;
        }
        const uint64_t next = (uint64_t)(lo + 1) | ((uint64_t)hi << 32);
        if (atomic_compare_exchange_weak_explicit(
                range, &cur, next, memory_order_relaxed,
                memory_order_relaxed)) {
            *blk = lo;
            return 1;
        }
    }
}

static inline int claim_hi(_Atomic uint64_t *range, size_t *blk)
{
    uint64_t cur = atomic_load_explicit(range, memory_order_relaxed);
    for (;;) {
        const uint32_t lo = (uint32_t)cur;
        const uint32_t hi = (uint32_t)(cur >> 32);
        if (lo >= hi) {
            return 0;
        }
        const uint64_t next = (uint64_t)lo | ((uint64_t)(hi - 1) << 32);
        if (atomic_compare_exchange_weak_explicit(
                range, &cur, next, memory_order_relaxed,
                memory_order_relaxed)) {
            *blk = hi - 1;
            return 1;
        }
    }
}

static inline int try_claim_a(_Atomic uint8_t *a_state, size_t b)
{
    uint8_t zero = 0;
    return atomic_load_explicit(&a_state[b], memory_order_relaxed) == 0 &&
           atomic_compare_exchange_strong_explicit(
               &a_state[b], &zero, 1, memory_order_relaxed,
               memory_order_relaxed);
}

static inline int b0_done(const gemm_job *job)
{
    return atomic_load_explicit(&job->b0_done_cnt, memory_order_acquire) >=
           job->packers;
}

static inline void panel0_slice(size_t nc, uint32_t p, uint32_t total,
                                size_t *lo_out, size_t *hi_out)
{
    const size_t nblks = (nc + SQUARE - 1) / SQUARE;
    size_t lo = ((size_t)p * nblks / total) * SQUARE;
    size_t hi = ((size_t)(p + 1) * nblks / total) * SQUARE;
    if (lo > nc) {
        lo = nc;
    }
    if (hi > nc) {
        hi = nc;
    }
    *lo_out = lo;
    *hi_out = hi;
}

static void pack_a_rows(const gemm_job *job, size_t r0, size_t r1, size_t p0,
                        size_t kc, float *apass, int wide_ahead)
{
    const size_t k = job->k;
    for (size_t i0 = r0; i0 < r1; i0 += SQUARE) {
        const uint32_t rows =
            (uint32_t)(r1 - i0 < SQUARE ? r1 - i0 : SQUARE);
        if (wide_ahead) {
            pack_a_ahead(job->a + i0 * k, k, rows, p0, kc, SQUARE,
                         apass + (i0 - r0) * kc);
        } else if (job->fast_pack_a) {
            pack_a_block(job->a + i0 * k, k, rows, p0, kc,
                         apass + (i0 - r0) * kc);
        } else {
            pack_a(job->a + i0 * k, k, rows, p0, kc, SQUARE,
                   apass + (i0 - r0) * kc);
        }
    }
}

static inline void pack_a_neon_claim(gemm_job *job, size_t b, float *sapass)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * SQUARE;
    const uint32_t rows =
        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
    pack_a_neon_block(job->a + i0 * job->k, job->k, rows, 0, job->k,
                      sapass + b * SQUARE * job->k);
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

static inline void pack_a_sme_claim(gemm_job *job, size_t b, float *sapass)
{
    if (!try_claim_a(job->a_state, b)) {
        return;
    }
    const size_t i0 = b * SQUARE;
    const uint32_t rows =
        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
    if (job->fast_pack_a) {
        pack_a_block(job->a + i0 * job->k, job->k, rows, 0, job->k,
                     sapass + b * SQUARE * job->k);
    } else {
        pack_a(job->a + i0 * job->k, job->k, rows, 0, job->k, SQUARE,
               sapass + b * SQUARE * job->k);
    }
    atomic_store_explicit(&job->a_state[b], 2, memory_order_release);
}

// Waits until *addr >= want without hammering the cluster's load queue while a
// helper thread sits idle ahead of the engines. Outside ThreadSanitizer, ldaxr
// arms the local monitor and wfe halts the core until the release store clears
// the cache line.
static inline void wait_ge_size(_Atomic size_t *addr, size_t want)
{
    while (atomic_load_explicit(addr, memory_order_acquire) < want) {
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
        __asm__ volatile("yield");
        continue;
#endif
#endif
        uint64_t val;
        __asm__ volatile("ldaxr %0, [%1]\n\t"
                         "cmp %0, %2\n\t"
                         "b.hs 1f\n\t"
                         "wfe\n\t"
                         "1:\n\t"
                         "clrex"
                         : "=&r"(val)
                         : "r"(addr), "r"((uint64_t)want)
                         : "cc", "memory");
    }
}

static inline void wait_ge_u32(_Atomic uint32_t *addr, uint32_t want)
{
    while (atomic_load_explicit(addr, memory_order_acquire) < want) {
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
        __asm__ volatile("yield");
        continue;
#endif
#endif
        uint32_t val;
        __asm__ volatile("ldaxr %w0, [%1]\n\t"
                         "cmp %w0, %w2\n\t"
                         "b.hs 1f\n\t"
                         "wfe\n\t"
                         "1:\n\t"
                         "clrex"
                         : "=&r"(val)
                         : "r"(addr), "r"(want)
                         : "cc", "memory");
    }
}

// Single-pass two-engine pack-ahead: startup helpers split panel 0 of B with
// the main packer and finish transposing A on NEON while both engines begin
// strip 0 as soon as panel 0 is ready, claiming row blocks from opposite ends
// of each strip so odd block counts and cluster asymmetry stay balanced.
static void gemm_panels_ahead_dyn(gemm_job *job, uint32_t part, size_t strips)
{
    gemm_phases *ph = &job->phases[part];
    const size_t n = job->n, k = job->k;
    const size_t panel_floats = job->panel_floats;
    float *sapass = job->a_pass_base;
    if (part == 2) {
        for (size_t t = 0; t < strips; t++) {
            if (t >= 2) {
                const uint64_t b_since = phase_now();
                wait_ge_size(&job->part_done[0].v, t - 1);
                wait_ge_size(&job->part_done[1].v, t - 1);
                phase_since(ph, PHASE_BARRIER, b_since);
            }
            size_t p0, pkc, jc, nc;
            gemm_panel_at(job, t, strips, &p0, &pkc, &jc, &nc);
            const uint64_t since = phase_now();
            if (t == 0) {
                size_t lo, hi;
                panel0_slice(nc, 0, job->packers, &lo, &hi);
                if (lo < hi) {
                    pack_b(job->b + jc + lo, n, pkc, hi - lo, pkc * nc,
                           job->shared_panel + lo * pkc);
                }
                phase_since(ph, PHASE_PACK_B, since);
                atomic_fetch_add_explicit(&job->b0_done_cnt, 1,
                                          memory_order_release);
                atomic_store_explicit(&job->panel_ready, 1,
                                      memory_order_release);
            } else {
                pack_b(job->b + jc, n, pkc, nc, pkc * nc,
                       job->shared_panel + (t & 1) * panel_floats);
                phase_since(ph, PHASE_PACK_B, since);
                atomic_store_explicit(&job->panel_ready, t + 1,
                                      memory_order_release);
            }
        }
        return;
    }
    if (part >= 3) {
        size_t p0, pkc, jc, nc;
        gemm_panel_at(job, 0, strips, &p0, &pkc, &jc, &nc);
        size_t lo, hi;
        panel0_slice(nc, part - 2, job->packers, &lo, &hi);
        const uint64_t since = phase_now();
        if (lo < hi) {
            pack_b(job->b + jc + lo, n, pkc, hi - lo, pkc * nc,
                   job->shared_panel + lo * pkc);
        }
        phase_since(ph, PHASE_PACK_B, since);
        atomic_fetch_add_explicit(&job->b0_done_cnt, 1, memory_order_release);
        const uint64_t a_since = phase_now();
        if (part == 3 && job->packers >= 3) {
            for (size_t idx = job->blocks; idx > 0; idx--) {
                pack_a_neon_claim(job, idx - 1, sapass);
            }
        } else if (part == 4) {
            for (size_t b = 0; b < job->blocks; b++) {
                pack_a_neon_claim(job, b, sapass);
            }
        } else {
            size_t b_lo = 0, b_hi = job->blocks;
            while (b_lo < b_hi) {
                pack_a_neon_claim(job, b_lo++, sapass);
                if (b_lo < b_hi) {
                    pack_a_neon_claim(job, --b_hi, sapass);
                }
            }
        }
        phase_since(ph, PHASE_PACK_A, a_since);
        return;
    }
    const uint64_t a_since = phase_now();
    if (part == 0) {
        for (size_t b = 0; b < job->blocks && !b0_done(job); b++) {
            pack_a_sme_claim(job, b, sapass);
        }
    } else {
        for (size_t idx = job->blocks; idx > 0 && !b0_done(job); idx--) {
            pack_a_sme_claim(job, idx - 1, sapass);
        }
    }
    phase_since(ph, PHASE_PACK_A, a_since);
    const uint64_t w_since = phase_now();
    while (!b0_done(job)) {
        __asm__ volatile("yield");
    }
    phase_since(ph, PHASE_BARRIER, w_since);
    for (size_t t = 0; t < strips; t++) {
        if (t > 0) {
            const uint64_t b_since = phase_now();
            while (atomic_load_explicit(&job->panel_ready,
                                        memory_order_acquire) <= t) {
                __asm__ volatile("yield");
            }
            phase_since(ph, PHASE_BARRIER, b_since);
        }
        size_t p0, pkc, jc, nc;
        gemm_panel_at(job, t, strips, &p0, &pkc, &jc, &nc);
        const float *panel = job->shared_panel + (t & 1) * panel_floats;
        size_t b = 0;
        while (part == 0 ? claim_lo(&job->strip_claim[t], &b)
                         : claim_hi(&job->strip_claim[t], &b)) {
            const size_t i0 = b * SQUARE;
            const uint32_t rows =
                (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
            if (atomic_load_explicit(&job->a_state[b], memory_order_acquire) !=
                2) {
                if (try_claim_a(job->a_state, b)) {
                    const uint64_t pa = phase_now();
                    if (job->fast_pack_a) {
                        pack_a_block(job->a + i0 * k, k, rows, 0, pkc,
                                     sapass + b * SQUARE * pkc);
                    } else {
                        pack_a(job->a + i0 * k, k, rows, 0, pkc, SQUARE,
                               sapass + b * SQUARE * pkc);
                    }
                    atomic_store_explicit(&job->a_state[b], 2,
                                          memory_order_release);
                    phase_since(ph, PHASE_PACK_A, pa);
                } else {
                    const uint64_t pw = phase_now();
                    while (atomic_load_explicit(&job->a_state[b],
                                                memory_order_acquire) != 2) {
                        __asm__ volatile("yield");
                    }
                    phase_since(ph, PHASE_BARRIER, pw);
                }
            }
            square_panel(sapass + b * SQUARE * pkc, panel,
                         job->c + i0 * n + jc, n, rows, nc, pkc, 0, 0, ph);
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1,
                              memory_order_release);
    }
}

// The same walk of the cut, with the pack of B one panel ahead of the multiply
// over a lock-free two-slot ring buffer: the packer fills the next slot as
// soon as every engine has finished the slot from two panels earlier and exits
// once the last panel is published, while each engine overlaps packing pass 0
// of A with panel 0 of B.
static void gemm_panels_ahead(gemm_job *job, float *ap, uint32_t part,
                              int packer, size_t r0, size_t r1,
                              int wide_ahead)
{
    gemm_phases *ph = &job->phases[part];
    const size_t n = job->n, k = job->k;
    const size_t strips = gemm_strips(job);
    const size_t panels = ((k + job->kc - 1) / job->kc) * strips;
    const size_t panel_floats = job->panel_floats;
    if (job->parts == 2 && job->k <= job->kc && job->a_pass_base != NULL &&
        strips <= MAX_DYN_STRIPS && job->blocks <= MAX_DYN_BLOCKS) {
        gemm_panels_ahead_dyn(job, part, strips);
        return;
    }
    if (packer) {
        for (size_t t = 0; t < panels; t++) {
            if (t >= 2) {
                const uint64_t b_since = phase_now();
                for (uint32_t p = 0; p < job->parts; p++) {
                    wait_ge_size(&job->part_done[p].v, t - 1);
                }
                phase_since(ph, PHASE_BARRIER, b_since);
            }
            size_t p0, kc, jc, nc;
            gemm_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
            const uint64_t since = phase_now();
            pack_b(job->b + p0 * n + jc, n, kc, nc, kc * nc,
                   job->shared_panel + (t & 1) * panel_floats);
            phase_since(ph, PHASE_PACK_B, since);
            atomic_store_explicit(&job->panel_ready, t + 1,
                                  memory_order_release);
        }
        return;
    }
    float *apass = job->a_pass_base != NULL
                       ? job->a_pass_base + job->a_pass_stride * part
                       : NULL;
    const size_t q = job->blocks / job->parts;
    const size_t rem = job->blocks - q * job->parts;
    const int bal = (rem == 1 && strips >= 2);
    size_t rem_i0 = 0;
    uint32_t rem_rows = 0;
    if (bal) {
        r0 = (size_t)part * q * SQUARE;
        r1 = (size_t)(part + 1) * q * SQUARE;
        rem_i0 = (job->blocks - 1) * SQUARE;
        rem_rows = (uint32_t)(job->m - rem_i0);
    }
    // The pass whose rows of A apass holds, or none yet.
    size_t packed = SIZE_MAX;
    for (size_t t = 0; t < panels; t++) {
        size_t p0, kc, jc, nc;
        gemm_panel_at(job, t, strips, &p0, &kc, &jc, &nc);
        if (apass != NULL && packed != p0) {
            const uint64_t since = phase_now();
            pack_a_rows(job, r0, r1, p0, kc, apass, wide_ahead);
            if (bal && part < strips) {
                if (wide_ahead) {
                    pack_a_ahead(job->a + rem_i0 * k, k, rem_rows, p0, kc,
                                 SQUARE, apass + (r1 - r0) * kc);
                } else if (job->fast_pack_a) {
                    pack_a_block(job->a + rem_i0 * k, k, rem_rows, p0, kc,
                                 apass + (r1 - r0) * kc);
                } else {
                    pack_a(job->a + rem_i0 * k, k, rem_rows, p0, kc, SQUARE,
                           apass + (r1 - r0) * kc);
                }
            }
            phase_since(ph, PHASE_PACK_A, since);
            packed = p0;
        }
        const uint64_t b_since = phase_now();
        while (atomic_load_explicit(&job->panel_ready, memory_order_acquire) <=
               t) {
            __asm__ volatile("yield");
        }
        phase_since(ph, PHASE_BARRIER, b_since);
        const float *panel = job->shared_panel + (t & 1) * panel_floats;
        gemm_strip(job, ap, ph, r0, r1, p0, kc, jc, nc, panel, apass, 0,
                   wide_ahead);
        if (bal && (t % strips) % job->parts == part) {
            const float *rblk = apass != NULL ? apass + (r1 - r0) * kc : ap;
            if (apass == NULL) {
                const uint64_t ps = phase_now();
                if (wide_ahead) {
                    pack_a_ahead(job->a + rem_i0 * k, k, rem_rows, p0, kc,
                                 SQUARE, ap);
                } else if (job->fast_pack_a) {
                    pack_a_block(job->a + rem_i0 * k, k, rem_rows, p0, kc, ap);
                } else {
                    pack_a(job->a + rem_i0 * k, k, rem_rows, p0, kc, SQUARE,
                           ap);
                }
                phase_since(ph, PHASE_PACK_A, ps);
            }
            square_panel(rblk, panel, job->c + rem_i0 * n + jc, n, rem_rows, nc,
                         kc, p0 > 0, 0, ph);
        }
        atomic_store_explicit(&job->part_done[part].v, t + 1,
                              memory_order_release);
    }
}

static void pack_a_range_sme(const gemm_job *job, size_t b_start, size_t b_end,
                             size_t p0, size_t pkc, float *dst)
{
    const size_t k = job->k;
    for (size_t b = b_start; b < b_end; b++) {
        const size_t i0 = b * SQUARE;
        const uint32_t rows =
            (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
        float *out = dst + (b - b_start) * SQUARE * pkc;
        if (job->fast_pack_a) {
            pack_a_block(job->a + i0 * k, k, rows, p0, pkc, out);
        } else {
            pack_a(job->a + i0 * k, k, rows, p0, pkc, SQUARE, out);
        }
    }
}

static void pack_a_range_neon(const gemm_job *job, size_t b_start, size_t b_end,
                              size_t p0, size_t pkc, float *dst)
{
    const size_t k = job->k;
    for (size_t b = b_start; b < b_end; b++) {
        const size_t i0 = b * SQUARE;
        const uint32_t rows =
            (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
        pack_a_neon_block(job->a + i0 * k, k, rows, p0, pkc,
                          dst + (b - b_start) * SQUARE * pkc);
    }
}

static inline void tall_wait_b_strip(gemm_job *job, gemm_phases *ph,
                                     size_t bslot, size_t st, uint32_t gen)
{
    if (atomic_load_explicit(&job->tall_b_ready[bslot][st],
                             memory_order_acquire) < gen) {
        const uint64_t w = phase_now();
        while (atomic_load_explicit(&job->tall_b_ready[bslot][st],
                                    memory_order_acquire) < gen) {
            __asm__ volatile("yield");
        }
        phase_since(ph, PHASE_BARRIER, w);
    }
}

// Two-engine macro-block pipeline across outer column groups (keeping each
// group's packed B within 16 MiB) and k passes: burst helpers pack group 0's
// first pass of B in parallel, while persistent NEON helpers (1 for tall
// n >= 768 cuts, up to 3 for narrow-n multi-pass cuts) fill a two-slot A
// macro-block ring ahead of both engines and stream subsequent B passes/groups
// either in place behind the last macro-block or into a second B slot when
// each pass fits one strip (<= 4 MiB).
static void gemm_tall_ahead(gemm_job *job, uint32_t part)
{
    gemm_phases *ph = &job->phases[part];
    const size_t n = job->n, k = job->k;
    const size_t kc = job->kc;
    const size_t nc = job->nc;
    const size_t ng = job->tall_ng;
    const size_t npasses = (k + kc - 1) / kc;
    const size_t ngroups = (n + ng - 1) / ng;
    const size_t total_outer = npasses * ngroups;
    const size_t mb = job->tall_mb;
    const size_t total_mg = (job->blocks + mb - 1) / mb;
    const size_t slot_floats = job->tall_slot_floats;
    const size_t b_stride = job->tall_b_stride;
    const int dbl_b = b_stride != 0;

    if (part >= 2) {
        const uint32_t h = part - 2;
        const size_t gn0 = n < ng ? n : ng;
        const size_t pkc0 = k < kc ? k : kc;
        const size_t nstrips0 = (gn0 + nc - 1) / nc;
        const size_t snc0 = gn0 < nc ? gn0 : nc;
        size_t lo, hi;
        panel0_slice(snc0, h, job->packers, &lo, &hi);
        const uint64_t since = phase_now();
        if (lo < hi) {
            pack_b(job->b + lo, n, pkc0, hi - lo, pkc0 * snc0,
                   job->tall_b_pass + lo * pkc0);
        }
        phase_since(ph, PHASE_PACK_B, since);
        if (atomic_fetch_add_explicit(&job->b0_done_cnt, 1,
                                      memory_order_acq_rel) +
                1 ==
            job->packers) {
            atomic_store_explicit(&job->tall_b_ready[0][0], 1,
                                  memory_order_release);
        }
        for (size_t st = (h == 0 ? job->packers : h); st < nstrips0;
             st += job->packers) {
            const size_t l_jc = st * nc;
            const size_t snc = gn0 - l_jc < nc ? gn0 - l_jc : nc;
            const uint64_t s2 = phase_now();
            pack_b(job->b + l_jc, n, pkc0, snc, pkc0 * snc,
                   job->tall_b_pass + l_jc * kc);
            phase_since(ph, PHASE_PACK_B, s2);
            atomic_store_explicit(&job->tall_b_ready[0][st], 1,
                                  memory_order_release);
        }
        const uint32_t ah = job->tall_a_helpers;
        if (h >= ah) {
            return;
        }
        for (size_t outer = 0; outer < total_outer; outer++) {
            const size_t cg = outer / npasses;
            const size_t pass = outer - cg * npasses;
            const size_t jc_grp = cg * ng;
            const size_t gn = n - jc_grp < ng ? n - jc_grp : ng;
            const size_t p0 = pass * kc;
            const size_t pkc = k - p0 < kc ? k - p0 : kc;
            const size_t nstrips = (gn + nc - 1) / nc;
            const size_t g_start = outer == 0 ? 1 : 0;
            for (size_t g = g_start; g < total_mg; g++) {
                const size_t G = outer * total_mg + g;
                if (G >= 2) {
                    const uint64_t w = phase_now();
                    wait_ge_size(&job->part_done[0].v, G - 1);
                    wait_ge_size(&job->part_done[1].v, G - 1);
                    phase_since(ph, PHASE_BARRIER, w);
                }
                const size_t slot = G & 1;
                const size_t b0 = g * job->blocks / total_mg;
                const size_t b1 = (g + 1) * job->blocks / total_mg;
                const size_t cnt = b1 - b0;
                const size_t hb0 = b0 + (size_t)h * cnt / ah;
                const size_t hb1 = b0 + (size_t)(h + 1) * cnt / ah;
                const uint64_t pa = phase_now();
                if (hb0 < hb1) {
                    pack_a_range_neon(job, hb0, hb1, p0, pkc,
                                      job->tall_a_ring + slot * slot_floats +
                                          (hb0 - b0) * SQUARE * pkc);
                }
                phase_since(ph, PHASE_PACK_A, pa);
                if (ah == 1 ||
                    atomic_fetch_add_explicit(&job->tall_a_cnt[slot].v, 1,
                                              memory_order_acq_rel) +
                            1 ==
                        ah) {
                    if (ah > 1) {
                        atomic_store_explicit(&job->tall_a_cnt[slot].v, 0,
                                              memory_order_relaxed);
                    }
                    for (size_t st = 0; st < nstrips; st++) {
                        atomic_store_explicit(&job->tall_claim[slot][st],
                                              (uint64_t)cnt << 32,
                                              memory_order_relaxed);
                    }
                    atomic_store_explicit(&job->panel_ready, G + 1,
                                          memory_order_release);
                }
                if (dbl_b && outer + 1 < total_outer && g + 1 == total_mg) {
                    const size_t n_outer = outer + 1;
                    const size_t n_bslot = n_outer & 1;
                    const size_t n_cg = n_outer / npasses;
                    const size_t n_pass = n_outer - n_cg * npasses;
                    const size_t n_jc_grp = n_cg * ng;
                    const size_t n_gn =
                        n - n_jc_grp < ng ? n - n_jc_grp : ng;
                    const size_t n_p0 = n_pass * kc;
                    const size_t n_pkc = k - n_p0 < kc ? k - n_p0 : kc;
                    const size_t n_nstrips = (n_gn + nc - 1) / nc;
                    float *b_dst = job->tall_b_pass + n_bslot * b_stride;
                    for (size_t st = 0; st < n_nstrips; st++) {
                        if (n_outer >= 2) {
                            const uint64_t w = phase_now();
                            wait_ge_u32(&job->tall_b_done[0].s[st],
                                        (uint32_t)(n_outer - 1));
                            wait_ge_u32(&job->tall_b_done[1].s[st],
                                        (uint32_t)(n_outer - 1));
                            phase_since(ph, PHASE_BARRIER, w);
                        }
                        const size_t l_jc = st * nc;
                        const size_t snc =
                            n_gn - l_jc < nc ? n_gn - l_jc : nc;
                        size_t blo, bhi;
                        panel0_slice(snc, h, ah, &blo, &bhi);
                        const uint64_t s2 = phase_now();
                        if (blo < bhi) {
                            pack_b(job->b + n_p0 * n + n_jc_grp + l_jc + blo, n,
                                   n_pkc, bhi - blo, n_pkc * snc,
                                   b_dst + l_jc * kc + blo * n_pkc);
                        }
                        phase_since(ph, PHASE_PACK_B, s2);
                        if (ah == 1 ||
                            atomic_fetch_add_explicit(
                                &job->tall_b_cnt[n_bslot][st].v, 1,
                                memory_order_acq_rel) +
                                    1 ==
                                ah) {
                            if (ah > 1) {
                                atomic_store_explicit(
                                    &job->tall_b_cnt[n_bslot][st].v, 0,
                                    memory_order_relaxed);
                            }
                            atomic_store_explicit(
                                &job->tall_b_ready[n_bslot][st],
                                (uint32_t)(n_outer + 1), memory_order_release);
                        }
                    }
                }
                if (!dbl_b && outer > 0 && g == 0) {
                    for (size_t st = 0; st < nstrips; st++) {
                        const uint64_t w = phase_now();
                        wait_ge_u32(&job->tall_b_done[0].s[st],
                                    (uint32_t)outer);
                        wait_ge_u32(&job->tall_b_done[1].s[st],
                                    (uint32_t)outer);
                        phase_since(ph, PHASE_BARRIER, w);
                        const size_t l_jc = st * nc;
                        const size_t snc = gn - l_jc < nc ? gn - l_jc : nc;
                        size_t blo, bhi;
                        panel0_slice(snc, h, ah, &blo, &bhi);
                        const uint64_t s2 = phase_now();
                        if (blo < bhi) {
                            pack_b(job->b + p0 * n + jc_grp + l_jc + blo, n,
                                   pkc, bhi - blo, pkc * snc,
                                   job->tall_b_pass + l_jc * kc + blo * pkc);
                        }
                        phase_since(ph, PHASE_PACK_B, s2);
                        if (ah == 1 ||
                            atomic_fetch_add_explicit(&job->tall_b_cnt[0][st].v,
                                                      1,
                                                      memory_order_acq_rel) +
                                    1 ==
                                ah) {
                            if (ah > 1) {
                                atomic_store_explicit(&job->tall_b_cnt[0][st].v,
                                                      0, memory_order_relaxed);
                            }
                            atomic_store_explicit(&job->tall_b_ready[0][st],
                                                  (uint32_t)(outer + 1),
                                                  memory_order_release);
                        }
                    }
                }
            }
        }
        return;
    }

    for (size_t outer = 0; outer < total_outer; outer++) {
        const size_t cg = outer / npasses;
        const size_t pass = outer - cg * npasses;
        const size_t jc_grp = cg * ng;
        const size_t gn = n - jc_grp < ng ? n - jc_grp : ng;
        const size_t p0 = pass * kc;
        const size_t pkc = k - p0 < kc ? k - p0 : kc;
        const size_t nstrips = (gn + nc - 1) / nc;
        const int add = pass > 0;
        const uint32_t gen = (uint32_t)(outer + 1);
        const int last_outer = outer + 1 == total_outer;
        const size_t bslot = dbl_b ? (outer & 1) : 0;
        const float *b_base = job->tall_b_pass + bslot * b_stride;

        size_t g_start = 0;
        if (outer == 0) {
            const size_t cnt0 = job->blocks / total_mg;
            const size_t half = cnt0 / 2;
            const size_t my_lo = part == 0 ? 0 : half;
            const size_t my_hi = part == 0 ? half : cnt0;
            const uint64_t pa0 = phase_now();
            pack_a_range_sme(job, my_lo, my_hi, p0, pkc,
                             job->tall_a_ring + my_lo * SQUARE * pkc);
            phase_since(ph, PHASE_PACK_A, pa0);
            for (size_t st = 0; st < nstrips; st++) {
                tall_wait_b_strip(job, ph, bslot, st, gen);
                const size_t l_jc = st * nc;
                const size_t snc = gn - l_jc < nc ? gn - l_jc : nc;
                const float *panel = b_base + l_jc * kc;
                for (size_t b = my_lo; b < my_hi; b++) {
                    const size_t i0 = b * SQUARE;
                    const uint32_t rows =
                        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
                    square_panel(job->tall_a_ring + b * SQUARE * pkc, panel,
                                 job->c + i0 * n + jc_grp + l_jc, n, rows, snc,
                                 pkc, 0, 0, ph);
                }
            }
            atomic_store_explicit(&job->part_done[part].v, 1,
                                  memory_order_release);
            g_start = 1;
        }

        for (size_t g = g_start; g < total_mg; g++) {
            const size_t G = outer * total_mg + g;
            if (atomic_load_explicit(&job->panel_ready, memory_order_acquire) <=
                G) {
                const uint64_t w = phase_now();
                while (atomic_load_explicit(&job->panel_ready,
                                            memory_order_acquire) <= G) {
                    __asm__ volatile("yield");
                }
                phase_since(ph, PHASE_BARRIER, w);
            }
            const size_t slot = G & 1;
            const size_t b0 = g * job->blocks / total_mg;
            const float *a_slot = job->tall_a_ring + slot * slot_floats;
            const int mark_b_done = !last_outer && g + 1 == total_mg;
            for (size_t st = 0; st < nstrips; st++) {
                if (g == 0) {
                    tall_wait_b_strip(job, ph, bslot, st, gen);
                }
                const size_t l_jc = st * nc;
                const size_t snc = gn - l_jc < nc ? gn - l_jc : nc;
                const float *panel = b_base + l_jc * kc;
                size_t lb = 0;
                while (part == 0 ? claim_lo(&job->tall_claim[slot][st], &lb)
                                 : claim_hi(&job->tall_claim[slot][st], &lb)) {
                    const size_t i0 = (b0 + lb) * SQUARE;
                    const uint32_t rows =
                        (uint32_t)(job->m - i0 < SQUARE ? job->m - i0 : SQUARE);
                    square_panel(a_slot + lb * SQUARE * pkc, panel,
                                 job->c + i0 * n + jc_grp + l_jc, n, rows, snc,
                                 pkc, add, 0, ph);
                }
                if (mark_b_done) {
                    atomic_store_explicit(&job->tall_b_done[part].s[st], gen,
                                          memory_order_release);
                }
            }
            atomic_store_explicit(&job->part_done[part].v, G + 1,
                                  memory_order_release);
        }
    }
}

// Two-engine column-cut B pack-ahead for shallow wide shapes (m < 256): each
// engine owns half of n, packs A once per k pass into its own L2-resident pass
// buffer, and consumes 512 KiB strips of B from a private two-slot ring filled
// in parallel by dedicated helper threads.
static void gemm_col_ahead(gemm_job *job, float *ap, uint32_t part)
{
    gemm_phases *ph = &job->phases[part];
    const size_t n = job->n, k = job->k;
    const size_t kc = job->kc, nc = job->nc;
    const size_t npasses = (k + kc - 1) / kc;
    const size_t panel_floats = job->panel_floats;
    const uint32_t hpe = job->packers / 2;
    const uint32_t eng = part < 2 ? part : (part - 2) / hpe;
    const size_t first = (size_t)eng * job->blocks / 2;
    const size_t last = (size_t)(eng + 1) * job->blocks / 2;
    const size_t c0 = first * WIDE_COLS;
    const size_t c1 = last * WIDE_COLS < n ? last * WIDE_COLS : n;
    if (c0 >= c1) {
        return;
    }
    const size_t span_c = c1 - c0;
    const size_t estrips = (span_c + nc - 1) / nc;
    const size_t total_t = npasses * estrips;
    float *ring = job->shared_panel + (size_t)eng * 2 * panel_floats;

    if (part >= 2) {
        const uint32_t slice = (part - 2) % hpe;
        for (size_t t = 0; t < total_t; t++) {
            if (t >= 2) {
                const uint64_t w = phase_now();
                wait_ge_size(&job->part_done[eng].v, t - 1);
                phase_since(ph, PHASE_BARRIER, w);
            }
            const size_t pass = t / estrips;
            const size_t st = t - pass * estrips;
            const size_t p0 = pass * kc;
            const size_t pkc = k - p0 < kc ? k - p0 : kc;
            const size_t jc = c0 + st * nc;
            const size_t snc = c1 - jc < nc ? c1 - jc : nc;
            const size_t slot = t & 1;
            size_t lo, hi;
            panel0_slice(snc, slice, hpe, &lo, &hi);
            const uint64_t since = phase_now();
            if (lo < hi) {
                pack_b(job->b + p0 * n + jc + lo, n, pkc, hi - lo, pkc * snc,
                       ring + slot * panel_floats + lo * pkc);
            }
            phase_since(ph, PHASE_PACK_B, since);
            if (atomic_fetch_add_explicit(&job->col_pack_cnt[eng][slot].v, 1,
                                          memory_order_acq_rel) +
                    1 ==
                hpe) {
                atomic_store_explicit(&job->col_pack_cnt[eng][slot].v, 0,
                                      memory_order_relaxed);
                atomic_store_explicit(&job->col_slot_ready[eng][slot].v, t + 1,
                                      memory_order_release);
            }
        }
        return;
    }

    float *apass = job->a_pass_base != NULL
                       ? job->a_pass_base + job->a_pass_stride * eng
                       : NULL;
    size_t packed = SIZE_MAX;
    for (size_t t = 0; t < total_t; t++) {
        const size_t pass = t / estrips;
        const size_t st = t - pass * estrips;
        const size_t p0 = pass * kc;
        const size_t pkc = k - p0 < kc ? k - p0 : kc;
        const size_t jc = c0 + st * nc;
        const size_t snc = c1 - jc < nc ? c1 - jc : nc;
        if (apass != NULL && packed != p0) {
            const uint64_t pa = phase_now();
            pack_a_rows(job, 0, job->m, p0, pkc, apass, 0);
            phase_since(ph, PHASE_PACK_A, pa);
            packed = p0;
        }
        const size_t slot = t & 1;
        if (atomic_load_explicit(&job->col_slot_ready[eng][slot].v,
                                 memory_order_acquire) <= t) {
            const uint64_t w = phase_now();
            while (atomic_load_explicit(&job->col_slot_ready[eng][slot].v,
                                        memory_order_acquire) <= t) {
                __asm__ volatile("yield");
            }
            phase_since(ph, PHASE_BARRIER, w);
        }
        const float *panel = ring + slot * panel_floats;
        gemm_strip(job, ap, ph, 0, job->m, p0, pkc, jc, snc, panel, apass, 0,
                   0);
        atomic_store_explicit(&job->part_done[eng].v, t + 1,
                              memory_order_release);
    }
}

// The work of blocks [first, last) of the split dimension, as one range of C.
static void gemm_blocks(gemm_job *job, float *ap, uint32_t part, uint32_t share,
                        size_t first, size_t last)
{
    const size_t span = job->split_rows ? job->m : job->n;
    const size_t align = job->split_rows ? SQUARE : WIDE_COLS;
    if (first >= last) {
        return;
    }
    const size_t lo = first * align;
    const size_t hi = last * align < span ? last * align : span;
    if (job->split_rows) {
        gemm_rect(job, ap, part, share, lo, hi, 0, job->n);
    } else {
        gemm_rect(job, ap, part, share, 0, job->m, lo, hi);
    }
}

static void gemm_chunk(gemm_job *job, float *ap, uint32_t part, size_t chunk)
{
    const size_t span = job->split_rows ? job->m : job->n;
    const size_t align = job->split_rows ? SQUARE : WIDE_COLS;
    const size_t lo = chunk * job->chunk_blocks * align;
    if (lo >= span) {
        return;
    }
    const size_t room = span - lo;
    const size_t width = job->chunk_blocks * align;
    const size_t hi = lo + (room < width ? room : width);
    if (job->split_rows) {
        gemm_rect(job, ap, part, 0, lo, hi, 0, job->n);
    } else {
        gemm_rect(job, ap, part, 0, 0, job->m, lo, hi);
    }
}

static void gemm_part(void *ctx, uint32_t index)
{
    gemm_job *job = ctx;
    float *ap =
        index < job->parts ? job->packs + job->pack_floats * index : NULL;
    const uint64_t began = phase_now();
    if (job->thin_unpacked) {
        gemm_thin_unpacked(job, ap);
        phase_record(index, &job->phases[index], phase_now() - began);
        return;
    }
    // An even cut of the blocks rather than a run of whole chunks: chunks
    // rounded up leave the last parts with little or nothing, as ten parts of
    // four chunks did with 128 row blocks, rounded up to 160. One range per
    // part also packs each panel of B once for the part instead of per chunk.
    if (job->merge) {
        const size_t first = (size_t)index * job->blocks / job->parts;
        const size_t last = (size_t)(index + 1) * job->blocks / job->parts;
        // A part beyond the cut packs the panels ahead of the engines, and
        // only when every part of the run is running: it meets them at the
        // barrier over each panel. A part that arrives there alone would wait
        // for a meeting that never comes, so the run falls back to each part
        // packing its own panel.
        if (job->packers != 0 && job->at_once == job->parts + job->packers) {
            if (job->tall_ahead) {
                gemm_tall_ahead(job, index);
                phase_record(index, &job->phases[index], phase_now() - began);
                return;
            }
            if (job->col_ahead) {
                gemm_col_ahead(job, ap, index);
                phase_record(index, &job->phases[index], phase_now() - began);
                return;
            }
            const int packer = index >= job->parts;
            const size_t r0 = first * SQUARE;
            const size_t r1 = last * SQUARE < job->m ? last * SQUARE : job->m;
            gemm_panels_ahead(job, ap, index, packer, r0, r1,
                              narrow_wide(job->m, job->n, job->k));
            phase_record(index, &job->phases[index], phase_now() - began);
            return;
        }
        // Without its thread the packer has no rows, and the barrier counts it,
        // so the parts left must not meet over a shared panel either.
        if (index >= job->parts) {
            return;
        }
        // The parts pack one panel of B between them only when every one of
        // them is running: the parts that walk the same pass and strip then
        // meet at the barrier over that panel. A run the pool gave fewer
        // threads than parts on walks the rest one after another, and those
        // meet nobody, so each packs the whole panel as before.
        const uint32_t share =
            job->shared_panel != NULL && job->packers == 0 &&
                    job->at_once == job->parts
                ? job->parts
                : 0;
        gemm_blocks(job, ap, index, share, first, last);
        phase_record(index, &job->phases[index], phase_now() - began);
        return;
    }
    for (uint32_t i = 0; i < job->parts; i++) {
        const uint32_t owner = (index + i) % job->parts;
        for (;;) {
            const uint32_t taken = atomic_fetch_add_explicit(
                &job->claimed[owner], 1, memory_order_relaxed);
            if (taken >= job->chunks_per_part) {
                break;
            }
            gemm_chunk(job, ap, index, (size_t)owner * job->chunks_per_part +
                                           taken);
        }
    }
    phase_record(index, &job->phases[index], phase_now() - began);
}

static uint32_t perf_core_count(void)
{
    static _Atomic uint32_t cached;
    uint32_t cores = atomic_load_explicit(&cached, memory_order_relaxed);
    if (cores != 0) {
        return cores;
    }
    int raw = 0;
    size_t size = sizeof raw;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &raw, &size, NULL, 0) != 0 ||
        raw < 1) {
        cores = 2;
    } else {
        cores = raw < BM_SME_MAX_THREADS ? (uint32_t)raw : BM_SME_MAX_THREADS;
    }
    atomic_store_explicit(&cached, cores, memory_order_relaxed);
    return cores;
}

uint32_t bm_sme_sgemm_default_threads(size_t m, size_t n, size_t k)
{
    // From thread sweeps of 1 to 10 threads on the M4 Pro, which has one
    // matrix engine per performance cluster:
    // - below about 4 Mflop the wake-up and the join cost more than a second
    //   engine saves;
    // - a shape bound by memory (m up to 16, or k up to 32) ran fastest on
    //   every performance core, which keep more loads and stores in flight;
    // - a shape bound by arithmetic ran fastest on two threads, one per
    //   engine, at every size measured;
    // - a product with a narrow B and many rows is bound by transposing A, not
    //   by the outer products, so it kept gaining threads to the last one: 4096
    //   rows by 32 columns by 4096 deep ran 1.91 ms on two threads and 1.11 ms
    //   on ten, while the two engines it leaves idle cost nothing there. Half
    //   that size, 2048x32x2048, gains nothing from the extra threads and loses
    //   6% to their chunk overhead, so they start at half a gigaflop.
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    if (flops < 4.0e6) {
        return 1;
    }
    if (m > TILE && k > 32) {
        if (narrow_wide(m, n, k)) {
            return perf_core_count();
        }
        if (thin_unpacked_shape(m, n, k)) {
            const uint32_t pcores = perf_core_count();
            const size_t align = thin_unpacked_align(m);
            const size_t blks = (n + align - 1) / align;
            const double b_bytes =
                (double)n * (double)k * (double)sizeof(float);
            const double min_b = m <= THIN_MULTI_WIDE_M
                                     ? (double)THIN_MULTI_MIN_B
                                     : (double)THIN_MULTI_WIDE_B;
            if (b_bytes >= min_b) {
                if (blks >= 3u * pcores) {
                    return pcores;
                }
                if (blks >= 12u && pcores >= 4u) {
                    return 4;
                }
            }
            return 2;
        }
        // One thread per engine, at every size: a part's panel of B is what a
        // part pays for, and a second part on the same cluster shares its L2
        // with the first. At 4096^3 two threads ran the even cut in 48.5 ms
        // against 56.7 on five, and at 8192^3 388 against 430.
        return 2;
    }
    return perf_core_count();
}

bm_status bm_sme_sgemm(size_t m, size_t n, size_t k, const float *a,
                       const float *b, float *c, uint32_t threads)
{
    if (threads > BM_SME_MAX_THREADS) {
        return BM_ERR_RANGE;
    }
    if (m == 0 || n == 0) {
        return BM_OK;
    }
    if (c == NULL || (k > 0 && (a == NULL || b == NULL))) {
        return BM_ERR_ARG;
    }
    if (m > SIZE_MAX / sizeof(float) / n ||
        (k > 0 && (m > SIZE_MAX / sizeof(float) / k ||
                   k > SIZE_MAX / sizeof(float) / n))) {
        return BM_ERR_RANGE;
    }
    if (!bm_sme_present()) {
        return BM_ERR_UNSUPPORTED;
    }
    if (m <= TINY_SIDE && n <= TINY_SIDE && k <= TINY_SIDE) {
        // A leaf: no path from bm_neon_sgemm_skinny reaches this function.
        return bm_neon_sgemm_skinny(m, n, k, a, b, c);
    }
    if (threads == 0) {
        threads = bm_sme_sgemm_default_threads(m, n, k);
    }
    if (thin_unpacked_shape(m, n, k)) {
        const size_t align = thin_unpacked_align(m);
        const size_t blks = (n + align - 1) / align;
        const uint32_t parts = threads < blks ? threads : (uint32_t)blks;
        const size_t m_pad = (m + SQUARE - 1) / SQUARE * SQUARE;
        const int share_a = k > 0 && m_pad <= THIN_A_MAX_FLOATS / k;
        const size_t pass_kc = k < THIN_UNPACKED_KC ? k : THIN_UNPACKED_KC;
        const size_t local_floats = m_pad * pass_kc;
        const size_t alloc_floats =
            share_a ? m_pad * k : local_floats * parts;
        float *buf = malloc((alloc_floats + 1) * sizeof(float));
        if (buf == NULL) {
            return BM_ERR_MEMORY;
        }
        if (share_a) {
            for (size_t p0 = 0; p0 < k; p0 += THIN_UNPACKED_KC) {
                const size_t pkc =
                    k - p0 < THIN_UNPACKED_KC ? k - p0 : THIN_UNPACKED_KC;
                thin_pack_a_pass(a, m, k, p0, pkc, buf + p0 * m_pad);
            }
        }
        const size_t nch = parts == 1 ? 1 : (size_t)parts * CHUNKS_PER_PART;
        const size_t ch_blks = (blks + nch - 1) / nch;
        gemm_job job = {
            .m = m,
            .n = n,
            .k = k,
            .a = a,
            .b = b,
            .c = c,
            .parts = parts,
            .thin_unpacked = 1,
            .thin_ap_shared = share_a ? buf : NULL,
            .thin_m_pad = m_pad,
            .thin_chunk_cols = ch_blks * align,
            .thin_nchunks = (blks + ch_blks - 1) / ch_blks,
            .packs = buf,
            .pack_floats = share_a ? 0 : local_floats,
        };
        atomic_init(&job.thin_next_chunk, 0);
        bm_sme_pool_run_report(gemm_part, &job, parts, &job.at_once);
        free(buf);
        return BM_OK;
    }
    const int narrow = narrow_wide(m, n, k);
    // Only the square arrangement, where the panels of B are the cost: a
    // shape bound by memory or by transposing A keeps claiming chunks, and
    // 2048x2048x16 ran 136 us merged against 72 chunked. Packing a panel of B
    // once for a whole row range instead of once per chunk pays while B stays
    // in a cluster's L2: 1024^3 went from 1.12 to 0.83 ms that way. It pays
    // past L2 too: at 4096^3, where B is 64 MiB, five parts claiming four
    // chunks each packed the whole of B twenty times, and two merged parts
    // pack it twice.
    const int merge = m > TILE && k > 32 && !narrow;
    const double flops = 2.0 * (double)m * (double)n * (double)k;
    // A deeper pass cuts how often a block of C is loaded and stored -- four
    // passes of 256 move C seven times, one pass of 1024 once. Past that the
    // depth follows k up to KC_DEEP and no further: the passes are made as even
    // as k allows, since a last pass of one k step over the whole of C is the
    // worst of both.
    const double b_bytes = (double)n * (double)k * (double)sizeof(float);
    const size_t kcmax = narrow ? NARROW_KC
                         : b_bytes <= (double)BM_SME_BIG_B ? KCMAX
                                                          : KCMAX_BIG;
    const int multi_panel_b =
        (double)n * (double)(kcmax < k ? kcmax : k) > (double)PANEL_FLOATS;
    // Wide shapes (m < n) with at least WIDE_ROW_SPLIT_MIN_M rows switch to a
    // row cut only when pack-ahead (or a tall shared panel past AHEAD_BLOCKS)
    // will engage: a plain shared panel without pack-ahead adds two barriers
    // per strip and loses 2 to 44% across m = 64..900, while row-cut pack-ahead
    // cuts pack_a in half and hides pack_b behind the engines.
    int split_rows = m > TILE && m >= n;
    if (!split_rows && merge && m >= WIDE_ROW_SPLIT_MIN_M &&
        n >= AHEAD_MIN_COLS && flops >= AHEAD_MIN_FLOPS && multi_panel_b) {
        const size_t rblocks = (m + SQUARE - 1) / SQUARE;
        const uint32_t rparts = threads < rblocks ? threads : (uint32_t)rblocks;
        const size_t rtail =
            m - (size_t)(rparts - 1) * rblocks / rparts * SQUARE;
        const size_t rper = (rblocks + rparts - 1) / rparts;
        if (rparts > 1 && rtail > TILE &&
            ((rparts < BM_SME_MAX_THREADS && rper <= AHEAD_BLOCKS) ||
             rper > AHEAD_BLOCKS)) {
            split_rows = 1;
        }
    }
    if (!split_rows && merge && m >= NARROW_AHEAD_MIN_M &&
        n >= NARROW_AHEAD_MIN_COLS && n < AHEAD_MIN_COLS && k > KC_DEEP &&
        flops >= NARROW_AHEAD_MIN_FLOPS &&
        (n <= NARROW_WIDE_SMALL_N || m >= NARROW_WIDE_MIN_M)) {
        const size_t rblocks = (m + SQUARE - 1) / SQUARE;
        const uint32_t rparts = threads < rblocks ? threads : (uint32_t)rblocks;
        const size_t rtail =
            m - (size_t)(rparts - 1) * rblocks / rparts * SQUARE;
        if (rparts == 2 && rblocks >= 4 && rtail > TILE) {
            split_rows = 1;
        }
    }
    gemm_job job = {
        .m = m, .n = n, .k = k, .a = a, .b = b, .c = c,
        .split_rows = split_rows,
    };
    const size_t span = job.split_rows ? m : n;
    const size_t align = job.split_rows ? SQUARE : WIDE_COLS;
    const size_t blocks = (span + align - 1) / align;
    job.parts = threads < blocks ? threads : (uint32_t)blocks;
    job.blocks = blocks;
    job.chunks_per_part = job.parts == 1 ? 1 : CHUNKS_PER_PART;
    const size_t chunks = (size_t)job.parts * job.chunks_per_part;
    for (uint32_t i = 0; i < BM_SME_MAX_THREADS; i++) {
        atomic_init(&job.claimed[i], 0);
    }
    job.merge = merge;
    size_t kc = kcmax;
    if (!narrow && k > kc) {
        const size_t deep = k < KC_DEEP ? k : KC_DEEP;
        const size_t passes = (k + deep - 1) / deep;
        kc = (k + passes - 1) / passes;
    }
    job.kc = kc < k ? kc : k;
    job.nc = n < NC ? n : NC;
    job.fast_pack_a =
        job.kc > KCMAX ||
        (double)m * (double)k * (double)sizeof(float) >=
            (double)FAST_PACK_A_MIN_BYTES;
    // A cut by rows hands the pack of B to a thread of its own: every part of
    // it covers all the columns of a strip, so one panel serves the whole cut,
    // and a cluster has five cores and one engine, so the core that packs
    // costs the engine the memory it reads and nothing else. Every part has to
    // reach the meetings over the panels, so the last part's rows must be more
    // than the one short block that takes the wide path: 48x48x1000 on two
    // threads waited forever that way. The packer is one thread past the cut,
    // so a cut that already takes every thread the pool has gets none.
    //
    // A B past BM_SME_BIG_B pays the most for it: the pack of B there is 11% of
    // the call against 5.5% at 1100x900x700, and with a packer each strip
    // halves to a panel of about 3 to 4 MiB, so the two the packer keeps fit a
    // cluster's L2. The bound on the blocks a part walks still stands over it,
    // and 4096^3 with 64 blocks a part read 1% slower with the pack ahead than
    // without.
    const size_t tail_rows =
        m - (size_t)(job.parts - 1) * blocks / job.parts * SQUARE;
    const size_t blocks_a_part = (blocks + job.parts - 1) / job.parts;
    const int dyn_wide_l2 =
        job.parts == 2 && job.k <= job.kc && m < n &&
        blocks_a_part <= AHEAD_WIDE_BLOCKS &&
        (double)m * (double)job.kc * (double)sizeof(float) <=
            (double)FAST_PACK_A_MIN_BYTES;
    job.packers = job.merge && job.split_rows && job.parts > 1 &&
                          job.parts < BM_SME_MAX_THREADS && tail_rows > TILE &&
                          n >= AHEAD_MIN_COLS &&
                          (blocks_a_part <= AHEAD_BLOCKS || dyn_wide_l2) &&
                          flops >= AHEAD_MIN_FLOPS && multi_panel_b
                      ? 1
                      : 0;
    if (job.merge) {
        // As few column strips as the budget allows, cut evenly, so that no
        // strip is narrow enough to pay a pack of A for a few columns: at a
        // pass of 700, 1100x900x700 takes strips of 480 and 420 columns rather
        // than 736 and 164. A B past BM_SME_BIG_B gets the wider budget: its
        // panels are read from DRAM once each whichever budget decides them,
        // and the wider panel is what cuts the passes over C, which at that
        // size is the rest of the traffic.
        const double budget = b_bytes <= (double)BM_SME_BIG_B
                                  ? (double)PANEL_FLOATS
                                  : (double)BIG_PANEL_FLOATS;
        // A deeper pass narrows its strips to keep the panel the multiply reads
        // back inside a cluster's L2: at 4096^3 one pass of 4096 over strips of
        // 1024 asked for a panel of 16 MiB and ran 51.6 ms against 42.9 over
        // half as many columns to a strip. The strips are never fewer than the
        // budget asked for at the depth it picks for itself, so a shape whose k
        // the budget already covers keeps the panel it has.
        const double flat = (double)(kcmax < k ? kcmax : k);
        size_t strips = (size_t)(((double)n * flat + budget - 1.0) / budget);
        const size_t deep =
            (size_t)(((double)n * (double)job.kc +
                      (double)BIG_PANEL_FLOATS - 1.0) /
                     (double)BIG_PANEL_FLOATS);
        if (deep > strips) {
            strips = deep;
        }
        if (strips < 1) {
            strips = 1;
        }
        if (job.packers != 0) {
            // Both panels of B a packer keeps are live at once, so a strip
            // normally takes half the columns and two of them fit where one
            // did. Keep the 2 MiB strip budget below AHEAD_DOUBLE_STRIP_FLOPS
            // and on huge-C moderate-k single passes so sub-2 Gflop shapes
            // avoid narrow strips and huge-C shapes walk half as many vertical
            // passes over C.
            const int keep_strips =
                flops < AHEAD_DOUBLE_STRIP_FLOPS ||
                ((double)m * (double)n * (double)sizeof(float) >=
                     (double)STREAM_C &&
                 job.k <= KCMAX && strips >= 4);
            if (!keep_strips) {
                strips *= 2;
            }
        }
        job.nc = (n + strips - 1) / strips;
        if (job.nc < n) {
            job.nc = (job.nc + SQUARE - 1) / SQUARE * SQUARE;
            if (job.nc > n) {
                job.nc = n;
            }
        }
        if (job.nc < SQUARE) {
            job.nc = n < SQUARE ? n : SQUARE;
        }
        if (job.packers != 0 && job.parts == 2 && job.k <= job.kc &&
            b_bytes <= (double)BM_SME_BIG_B && strips >= 6 && job.nc >= 224 &&
            n > RAMP0_COLS) {
            const size_t rem_strips = strips - 1;
            const size_t rem_n = n - RAMP0_COLS;
            size_t nc_rest = (rem_n + rem_strips - 1) / rem_strips;
            nc_rest = (nc_rest + SQUARE - 1) / SQUARE * SQUARE;
            if (nc_rest > rem_n) {
                nc_rest = rem_n;
            }
            if (nc_rest < SQUARE) {
                nc_rest = rem_n < SQUARE ? rem_n : SQUARE;
            }
            job.nc0 = RAMP0_COLS;
            job.nc = nc_rest;
        }
    }
    size_t tall_b_floats = 0;
    size_t tall_ring_floats = 0;
    const size_t b_pad_cols = (n + SQUARE - 1) / SQUARE * SQUARE;
    const int narrow_deep =
        job.merge && job.split_rows && job.parts == 2 &&
        job.parts < BM_SME_MAX_THREADS && job.packers == 0 &&
        tail_rows > TILE && n >= NARROW_AHEAD_MIN_COLS &&
        n < AHEAD_MIN_COLS && job.k > job.kc && blocks >= 4 &&
        flops >= NARROW_AHEAD_MIN_FLOPS;
    if (narrow_deep ||
        (job.merge && job.split_rows && job.parts == 2 &&
         job.parts < BM_SME_MAX_THREADS && job.packers == 0 &&
         tail_rows > TILE && blocks_a_part > AHEAD_BLOCKS &&
         n >= AHEAD_MIN_COLS && multi_panel_b &&
         flops >= AHEAD_MIN_FLOPS)) {
        const size_t max_ng = (TALL_MAX_B_FLOATS / job.kc) / SQUARE * SQUARE;
        size_t tall_ng = n;
        if (max_ng >= SQUARE && b_pad_cols > max_ng) {
            const size_t ngroups = (n + max_ng - 1) / max_ng;
            tall_ng =
                ((n + ngroups - 1) / ngroups + SQUARE - 1) / SQUARE * SQUARE;
            if (tall_ng > max_ng) {
                tall_ng = max_ng;
            }
            if (tall_ng > n) {
                tall_ng = n;
            }
        }
        const size_t tall_ng_pad = (tall_ng + SQUARE - 1) / SQUARE * SQUARE;
        size_t tall_mb = TALL_MB;
        if (narrow_deep) {
            tall_mb = NARROW_TALL_MB;
            if (blocks / tall_mb < 3) {
                tall_mb = blocks / 3;
                if (tall_mb < 2) {
                    tall_mb = 2;
                }
            }
        }
        const int tall_multi_outer = job.k > job.kc || tall_ng < n;
        const size_t strip_budget =
            (tall_multi_outer && job.kc > KCMAX_BIG)
                ? (size_t)TALL_STRIP_DEEP_FLOATS
                : (size_t)TALL_STRIP_FLOATS;
        const size_t total_mg = (blocks + tall_mb - 1) / tall_mb;
        size_t tstrips =
            (size_t)(((double)tall_ng * (double)job.kc + (double)strip_budget -
                      1.0) /
                     (double)strip_budget);
        if (tstrips < 1) {
            tstrips = 1;
        }
        if (max_ng >= SQUARE && total_mg >= 2 &&
            (double)tall_ng_pad * (double)job.kc <= (double)TALL_MAX_B_FLOATS &&
            tstrips <= TALL_MAX_STRIPS) {
            job.tall_ahead = 1;
            job.tall_ng = tall_ng;
            job.nc = (tall_ng + tstrips - 1) / tstrips;
            if (job.nc < tall_ng) {
                job.nc = (job.nc + SQUARE - 1) / SQUARE * SQUARE;
                if (job.nc > tall_ng) {
                    job.nc = tall_ng;
                }
            }
            if (job.nc < SQUARE) {
                job.nc = tall_ng < SQUARE ? tall_ng : SQUARE;
            }
            job.tall_mb = tall_mb;
            job.tall_slot_floats = job.tall_mb * SQUARE * job.kc;
            const size_t one_b_floats = tall_ng_pad * job.kc;
            if (narrow_deep && tstrips == 1 &&
                one_b_floats <= TALL_STRIP_DEEP_FLOATS) {
                job.tall_b_stride = one_b_floats;
                tall_b_floats = 2 * one_b_floats;
            } else {
                job.tall_b_stride = 0;
                tall_b_floats = one_b_floats;
            }
            tall_ring_floats = 2 * job.tall_slot_floats;
            const uint32_t pcores = perf_core_count();
            const uint32_t room = BM_SME_MAX_THREADS > job.parts + 1
                                      ? BM_SME_MAX_THREADS - job.parts - 1
                                      : 0;
            uint32_t burst = pcores > 3 ? pcores - 3 : 0;
            if (burst > MAX_BURST_HELPERS) {
                burst = MAX_BURST_HELPERS;
            }
            if (burst > room) {
                burst = room;
            }
            job.packers = 1 + burst;
            job.tall_a_helpers = 1;
            if (narrow_deep) {
                uint32_t ah = NARROW_A_HELPERS;
                if (ah > job.packers) {
                    ah = job.packers;
                }
                job.tall_a_helpers = ah;
            }
        }
    }
    if (job.merge && !job.split_rows && job.parts == 2 && job.packers == 0 &&
        m < WIDE_ROW_SPLIT_MIN_M && blocks >= 4 && n >= COL_AHEAD_MIN_COLS &&
        b_bytes >= (double)COL_AHEAD_MIN_B) {
        const uint32_t pcores = perf_core_count();
        const uint32_t room = BM_SME_MAX_THREADS > job.parts
                                  ? BM_SME_MAX_THREADS - job.parts
                                  : 0;
        const uint32_t hpe = (pcores >= 6 && room >= 4) ? 2u : 0u;
        if (hpe > 0) {
            const size_t half_cols = ((blocks + 1) / 2) * WIDE_COLS;
            const size_t eng_cols = half_cols < n ? half_cols : n;
            size_t estrips =
                (size_t)(((double)eng_cols * (double)job.kc +
                          (double)COL_AHEAD_STRIP_FLOATS - 1.0) /
                         (double)COL_AHEAD_STRIP_FLOATS);
            if (estrips < 2) {
                estrips = 2;
            }
            size_t col_nc = (eng_cols + estrips - 1) / estrips;
            col_nc = (col_nc + SQUARE - 1) / SQUARE * SQUARE;
            if (col_nc < 2 * SQUARE && eng_cols >= 2 * SQUARE) {
                col_nc = 2 * SQUARE;
            }
            if (col_nc > eng_cols) {
                col_nc = eng_cols;
            }
            if (col_nc < SQUARE) {
                col_nc = eng_cols < SQUARE ? eng_cols : SQUARE;
            }
            job.col_ahead = 1;
            job.nc = col_nc;
            job.packers = 2u * hpe;
        }
    }
    job.chunk_blocks =
        job.merge ? (blocks + job.parts - 1) / job.parts
                  : (blocks + chunks - 1) / chunks;
    job.pack_floats = job.kc * SQUARE;
    size_t panel_floats = 0;
    if (m > TILE) {
        // A panel of B pads its last block of columns to SQUARE, so the buffer
        // holds a whole number of them.
        const size_t cols = job.split_rows ? n : job.chunk_blocks * align;
        const size_t max_nc = job.nc0 > job.nc ? job.nc0 : job.nc;
        const size_t widest = cols < max_nc ? cols : max_nc;
        const size_t panel = (widest + SQUARE - 1) / SQUARE * SQUARE;
        panel_floats = job.kc * panel;
        job.pack_floats += panel_floats;
    }
    job.panel_floats = panel_floats;
    // Only a pass that walks more than one strip gains: with one strip the
    // buffer adds a pass of reading the packed rows and saves the second pack
    // of them, which is not there (4096x256x1024 ran 17% slower with it).
    size_t pass_floats = 0;
    const size_t nstrips = gemm_strips(&job);
    if (job.merge && !job.tall_ahead && nstrips > 1) {
        const size_t row_blocks =
            job.split_rows ? (blocks + job.parts - 1) / job.parts
                           : (m + SQUARE - 1) / SQUARE;
        const size_t pf = row_blocks * SQUARE * job.kc;
        if (pf <= A_PASS_FLOATS) {
            pass_floats = pf;
        }
    }
    if (!job.tall_ahead && !job.col_ahead && job.packers == 1 &&
        job.parts == 2 && job.k <= job.kc && pass_floats != 0 &&
        nstrips <= MAX_DYN_STRIPS && blocks <= MAX_DYN_BLOCKS) {
        const uint32_t pcores = perf_core_count();
        const uint32_t room = BM_SME_MAX_THREADS > job.parts + 1
                                  ? BM_SME_MAX_THREADS - job.parts - 1
                                  : 0;
        uint32_t burst = pcores > 3 ? pcores - 3 : 0;
        if (burst > MAX_BURST_HELPERS) {
            burst = MAX_BURST_HELPERS;
        }
        if (burst > room) {
            burst = room;
        }
        job.packers = 1 + burst;
    }
    // Two parts of one cut pack the same panel of B, so one buffer for it,
    // packed half each, saves the second pack. That is the cut by rows alone:
    // parts cut by columns walk different strips and read the panel apart. Only
    // the square path, whose panels are the cost, and only for a panel big
    // enough that the two meetings over it cost less than the copy they save.
    // The parts only use it when the run reports every one of them running, so
    // each also keeps the panel in its own buffer for a run that does not.
    // Every part has to reach the meetings: the last part's rows can be one
    // short block, and 16 rows or fewer take the wide path, which never meets
    // the others (48x48x1000 on two threads waited forever).
    const size_t last_rows =
        m - (size_t)(job.parts - 1) * blocks / job.parts * SQUARE;
    const int share = job.merge && job.split_rows && job.parts > 1 &&
                      last_rows > TILE &&
                      panel_floats >= SHARE_FLOATS;
    // Two buffers when a part packs the panels ahead and the engines read the
    // one before it, one when the parts pack it between them, none when each
    // keeps its own. A part keeps its own panel either way, for a run that
    // cannot give the packer a thread. The tall pipeline overlays tall_b_pass
    // and tall_a_ring onto the same allocation since it never touches the
    // fallback per-part buffers when active.
    const size_t shared_floats =
        job.tall_ahead
            ? 0
            : (job.col_ahead ? panel_floats * 4
                             : (job.packers != 0 ? panel_floats * 2
                                                 : (share ? panel_floats : 0)));
    const size_t apass_total = pass_floats * job.parts;
    const uint32_t live = job.parts + job.packers;
    const size_t normal_floats =
        job.pack_floats * job.parts + apass_total + shared_floats;
    const size_t tall_floats = tall_b_floats + tall_ring_floats;
    const size_t alloc_floats =
        tall_floats > normal_floats ? tall_floats : normal_floats;
    job.packs = malloc((alloc_floats + 1) * sizeof(float));
    if (job.packs == NULL) {
        return BM_ERR_MEMORY;
    }
    job.tall_b_pass = job.tall_ahead ? job.packs : NULL;
    job.tall_a_ring = job.tall_ahead ? job.packs + tall_b_floats : NULL;
    job.a_pass_base =
        pass_floats != 0 ? job.packs + job.pack_floats * job.parts : NULL;
    job.a_pass_stride = pass_floats;
    job.shared_panel =
        shared_floats != 0
            ? job.packs + job.pack_floats * job.parts + apass_total
            : NULL;
    atomic_init(&job.panel_ready, 0);
    atomic_init(&job.b0_done_cnt, 0);
    atomic_init(&job.tall_a_cnt[0].v, 0);
    atomic_init(&job.tall_a_cnt[1].v, 0);
    for (uint32_t i = 0; i < TALL_MAX_STRIPS; i++) {
        atomic_init(&job.tall_b_ready[0][i], 0);
        atomic_init(&job.tall_b_ready[1][i], 0);
        atomic_init(&job.tall_b_cnt[0][i].v, 0);
        atomic_init(&job.tall_b_cnt[1][i].v, 0);
        atomic_init(&job.tall_b_done[0].s[i], 0);
        atomic_init(&job.tall_b_done[1].s[i], 0);
        atomic_init(&job.tall_claim[0][i], 0);
        atomic_init(&job.tall_claim[1][i], 0);
    }
    for (uint32_t e = 0; e < 2; e++) {
        for (uint32_t s = 0; s < 2; s++) {
            atomic_init(&job.col_slot_ready[e][s].v, 0);
            atomic_init(&job.col_pack_cnt[e][s].v, 0);
        }
    }
    for (uint32_t i = 0; i < job.parts; i++) {
        atomic_init(&job.part_done[i].v, 0);
    }
    for (size_t b = 0; b < blocks && b < MAX_DYN_BLOCKS; b++) {
        atomic_init(&job.a_state[b], 0);
    }
    for (size_t s = 0; s < nstrips && s < MAX_DYN_STRIPS; s++) {
        atomic_init(&job.strip_claim[s], (uint64_t)blocks << 32);
    }
    bm_sme_barrier_init(&job.bar, live);
    bm_sme_pool_run_report(gemm_part, &job, live, &job.at_once);
    free(job.packs);
    return BM_OK;
}
