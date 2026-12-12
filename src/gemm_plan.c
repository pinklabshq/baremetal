// SPDX-License-Identifier: Apache-2.0
#include "gemm_plan.h"

uint32_t bm_gemm_dtype_bytes(bm_gemm_dtype dtype)
{
    switch (dtype) {
    case BM_GEMM_F32:
        return 4u;
    case BM_GEMM_F16:
    case BM_GEMM_BF16:
        return 2u;
    case BM_GEMM_I8_I32:
    case BM_GEMM_I8_F32:
        return 1u;
    }
    return 0u;
}

uint32_t bm_gemm_dtype_out_bytes(bm_gemm_dtype dtype)
{
    switch (dtype) {
    case BM_GEMM_F32:
    case BM_GEMM_I8_I32:
    case BM_GEMM_I8_F32:
        return 4u;
    case BM_GEMM_F16:
    case BM_GEMM_BF16:
        return 2u;
    }
    return 0u;
}

uint32_t bm_gemm_tile_threads(const bm_gemm_tile *tile)
{
    return tile->sg_m * tile->sg_n * 32u;
}

uint32_t bm_gemm_tile_memory(const bm_gemm_tile *tile, uint32_t element_bytes)
{
    uint32_t stage_bytes = element_bytes == 1 ? 2u : element_bytes;
    uint32_t staged = (tile->bm * (tile->bk + tile->pad) +
                       tile->bk * (tile->bn + tile->pad)) *
                      stage_bytes * tile->stages;
    // A float16/bfloat16 or int8 threadgroup holds its block of C in float
    // after the k loop (or per 1024-step int8 chunk), one row of the block per
    // row of the buffer, half the block at a time when the k loop is long
    // enough for the threadgroups in flight to matter and each half is whole
    // rows of simdgroups; a float32 one keeps only one sum per simdgroup,
    // which it writes straight out.
    uint32_t band = tile->bm > 32 && tile->bk > 8 && tile->sg_m % 2 == 0
                        ? tile->bm / 2
                        : tile->bm;
    uint32_t out = stage_bytes == 2
                       ? band * (tile->bn + tile->pad) * 4u
                       : tile->sg_m * tile->sg_n * 64u * 4u;
    return staged > out ? staged : out;
}

bm_status bm_gemm_tile_check(const bm_gemm_tile *tile, uint32_t element_bytes)
{
    if (tile == NULL ||
        (element_bytes != 1 && element_bytes != 2 && element_bytes != 4)) {
        return BM_ERR_ARG;
    }
    const bm_gemm_tile *t = tile;
    if (t->bm == 0 || t->bn == 0 || t->bk == 0 || t->sg_m == 0 ||
        t->sg_n == 0 || t->swizzle == 0 || t->bm > 256 || t->bn > 256 ||
        t->bk > 256 || t->sg_m > 32 || t->sg_n > 32 || t->pad > 64 ||
        t->swizzle > 64 || t->stages == 0 || t->stages > 2) {
        return BM_ERR_ARG;
    }
    uint32_t threads = bm_gemm_tile_threads(t);
    if (t->bm % (8 * t->sg_m) != 0 || t->bn % (8 * t->sg_n) != 0 ||
        t->bk % 8 != 0 || t->pad % 4 != 0 || threads > 1024 ||
        bm_gemm_tile_memory(t, element_bytes) > BM_GEMM_THREADGROUP_BYTES) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

static uint32_t blocks(uint64_t size, uint32_t block)
{
    return (uint32_t)((size + block - 1) / block);
}

// The blocks of C a product at most BM_GEMM_TINY_FLOPS takes: the largest of 8,
// 16 and 32 that still fills the grid, each simdgroup owning 8 by 8 sums one
// wide at 8, four at 16 and eight of C at 32. Fine blocks cost A and B a read
// per block of C, which a product this small has room for and whose dispatch
// and block prologue it cannot pay: 95x95x31 in float16 reads 2.4 times faster
// on 8 by 8 blocks than on 64 by 64, and 513x513x17 in float32 1.2 times on 32
// by 32.
//
// A 32 by 32 block multiplies too little for its arithmetic to matter, so what
// it pays is the read of its slices, the barriers between them and the store.
// Two simdgroups then beat four: 64 threads stage 2688 bytes a step where 128
// staged 9728, so several times as many threadgroups sit on a core at once, and
// an 8-deep step has half the bytes of a 16-deep one to wait for. One buffer
// rather than two takes the threadgroup memory down again, which is worth more
// than the second barrier it adds. Interleaved readings of one shape and
// precision at a time, every reading at the top power state: 513x513x17 reads
// 10.75 us in float32 against 11.08 and 9.50 in float16 against 10.58,
// 550x550x20 11.58 against 11.88 and 10.62 against 11.17, 700x500x40 13.67
// against 15.00 and 13.17 against 14.17.
static bm_gemm_tile tiny_tile(uint64_t m, uint64_t n, uint64_t k,
                              uint32_t element_bytes)
{
    uint32_t block = 8;
    for (uint32_t b = 16; b <= 32; b *= 2) {
        if ((uint64_t)blocks(m, b) * blocks(n, b) >= BM_GEMM_TINY_BLOCKS) {
            block = b;
        }
    }
    if (block == 32) {
        return (bm_gemm_tile){32, 32, 8, 2, 1, 4, 1, 1};
    }
    if (block == 16 &&
        ((element_bytes == 4 && k <= 96) ||
         (element_bytes <= 2 && k <= 64 && k % 16 != 0 && k % 16 <= 8))) {
        return (bm_gemm_tile){16, 16, 8, 1, 1, 4, 1, 1};
    }
    return (bm_gemm_tile){block, block, 16, 1, 1, 4, 1, 2};
}

// 1 for a side of C the finer 32 by 32 block covers better than a 64 by 64 one:
// past a single 512 square, at most limit blocks of 64, and a last block of 64
// either whole or exactly half used, or a grid of at most 9 blocks a side whose
// last block is at least half used. A smaller last block, or a grid past the
// limit, keeps the coarse block.
static int fine_side(uint64_t side, uint32_t limit)
{
    if (side <= 512) {
        return 0;
    }
    const uint32_t count = blocks(side, 64);
    const uint32_t edge = (uint32_t)(side % 64);
    if (count > limit) {
        return 0;
    }
    return edge == 0 || edge == 32 || (count <= 9 && edge >= 32);
}

// 1 for a side of C whose last block of 64 is a sliver: past a single 512
// square, at most BM_GEMM_NARROW_BLOCKS blocks of 64 and a last one no wider
// than BM_GEMM_NARROW_EDGE. The part tile that covers such an edge narrows to
// those few columns, so its restream of A and B is a fraction of a wave, and the
// rest of the side is one more block row of 64.
static int narrow_side(uint64_t side)
{
    if (side <= 512) {
        return 0;
    }
    const uint32_t edge = (uint32_t)(side % 64);
    return edge != 0 && edge <= BM_GEMM_NARROW_EDGE &&
           blocks(side, 64) <= BM_GEMM_NARROW_BLOCKS;
}

// 1 for a float32 side of C a 32 by 32 block covers better than a 64 by 64 one
// even where fine_side leaves it alone: past 512, at most
// BM_GEMM_WIDE_BLOCKS_F32 blocks of 64 and a last block at least
// BM_GEMM_WIDE_EDGE_F32 wide. Above 512 the coarse block's grid leaves a wave
// part used at these sides, and the float32 finer block fills it.
static int wide_edge_side_f32(uint64_t side)
{
    if (side <= 512) {
        return 0;
    }
    return blocks(side, 64) <= BM_GEMM_WIDE_BLOCKS_F32 &&
           side % 64 >= BM_GEMM_WIDE_EDGE_F32;
}

// The block a product takes when its arithmetic is worth more than a dispatch.
static bm_gemm_tile coarse_tile(uint64_t m, uint64_t n, uint64_t k,
                                uint32_t element_bytes)
{
    if (m <= 8) {
        return (bm_gemm_tile){8, 32, 32, 1, 4, 4, 1, 2};
    }
    if (n <= 8) {
        return element_bytes <= 2 ? (bm_gemm_tile){8, 8, 64, 1, 1, 4, 1, 2}
                                  : (bm_gemm_tile){16, 8, 64, 2, 1, 4, 1, 2};
    }
    if (k <= 32 && element_bytes <= 2) {
        return (bm_gemm_tile){64, 64, 8, 2, 2, 4, 1, 2};
    }
    // A 64 by 64 block of C spreads a product of at most 512 cubed over too few
    // blocks to keep the GPU's 20 cores busy: 16 threadgroups at 256 cubed
    // against the 64 a 32 by 32 block gives, and 64 at 512 cubed against 256.
    // The smaller block reads A and B more often per element of C, which the
    // grid more than makes up for at these sizes.
    if (m <= 512 && n <= 512) {
        // A tiny float16 C block (at most 16 by 16) with a long k wastes three
        // quarters of a 32 by 32 tile while bypassing tiny_tile (bk == 32);
        // taking 16 by 16 by 32 trims 16x16x4096 from 11.8 us to 9.1 us and
        // 16x16x300 (unsplit) from 12.1 us to 6.8 us. Low-block float16 grids
        // up to 30 blocks of 32 also win 14 to 66 percent on 16 by 16 by 32
        // from k = 160 up while keeping all existing long-k split-K shapes
        // (k >= 512 below BM_GEMM_SPLITK_CORES blocks of 32, where 8-way
        // split-K on 32 by 32 by 32 beats ragged unsplit 16 by 16 by 32 by 13
        // to 18.5 percent at 110x110x1000 and 100x120x1000) on 32 by 32 by 32.
        const uint64_t g32 = (uint64_t)blocks(m, 32) * blocks(n, 32);
        if (element_bytes <= 2 &&
            ((k > 256 && m <= 16 && n <= 16) ||
             (k >= BM_GEMM_LOW16_MIN_K && g32 <= BM_GEMM_LOW16_MAX_BLOCKS &&
              (k <= BM_GEMM_LOW16_MAX_K_SMALL ||
               (g32 >= BM_GEMM_LOW16_MIN_MED_BLOCKS &&
                k <= BM_GEMM_LOW16_MAX_K_MED))))) {
            return (bm_gemm_tile){16, 16, 32, 2, 2, 4, 1, 2};
        }
        // Low-block products inside 512 by 512 (20 to 64 blocks of 32 in
        // float16, 20 to 49 in float32) double wave occupancy by halving the
        // 32 by 32 block along the larger side (re-reading only the smaller
        // L2-resident operand) without displacing any split-K shape or narrow
        // concurrent part-pass shape.
        const uint64_t half32_max = element_bytes <= 2 ? BM_GEMM_HALF32_MAX_F16
                                                       : BM_GEMM_HALF32_MAX_F32;
        const int no_narrow32 =
            (m % 32 == 0 || m % 32 > 16) && (n % 32 == 0 || n % 32 > 16);
        const uint64_t mid_split_k =
            no_narrow32 && g32 >= 31 ? BM_GEMM_SPLITK_MIN_K_BUSY
                                     : BM_GEMM_SPLITK_MIN_K_MID;
        const int half32_k_ok =
            k >= BM_GEMM_HALF32_MIN_K && k < BM_GEMM_SPLITK_MIN_K_BUSY &&
            (g32 <= BM_GEMM_HALF32_MAX_F32 || k <= BM_GEMM_LOW16_MAX_K_MED) &&
            (g32 >= BM_GEMM_FEW_BLOCKS || k < mid_split_k) &&
            (element_bytes <= 2 || g32 > BM_GEMM_SPLITK_LOW_BUSY_GROUPS ||
             k < BM_GEMM_SPLITK_MIN_K_LOW_BUSY_F32);
        if (m > 16 && n > 16 && g32 >= BM_GEMM_SPLITK_CORES &&
            g32 <= half32_max && half32_k_ok &&
            m * k * element_bytes <= BM_GEMM_L2_BYTES &&
            k * n * element_bytes <= BM_GEMM_L2_BYTES) {
            const uint32_t bk = element_bytes <= 2 && k >= 128 ? 32u : 16u;
            return m < n ? (bm_gemm_tile){32, 16, bk, 2, 2, 4, 1, 2}
                         : (bm_gemm_tile){16, 32, bk, 2, 2, 4, 1, 2};
        }
        // A float16 block with a long k takes twice the k step: half the
        // steps through the pipeline for the same loads, 6 percent at 512
        // cubed and 9 at 512x512x2048. With a short k the deeper step loses
        // (64 cubed 14 percent, 512x512x40 18), and in float32 it is 18
        // percent slower at 512 cubed, so those keep 16.
        return element_bytes <= 2 && k > 256
                   ? (bm_gemm_tile){32, 32, 32, 2, 2, 4, 1, 2}
                   : (bm_gemm_tile){32, 32, 16, 2, 2, 4, 1, 2};
    }
    // Past 512 the coarse block stays the right one until its grid is small
    // enough that the last wave it runs leaves most of the GPU idle and the
    // blocks of C sit close enough together that reading A and B twice as often
    // costs less than that wave: 560 cubed reads 4.67 TFLOPS on 64 by 64 blocks
    // and 5.20 on 32 by 32, 640 cubed 5.52 and 6.46, 800 cubed 6.15 and 6.61,
    // and 1000 cubed 6.49 and 6.23. A product spent in its dispatch keeps the
    // coarse block, as does one whose last block of 64 is less than half used:
    // 600 cubed, 10 blocks a side with a last one 24 wide, reads 76.98 us on
    // 64 by 64 blocks and 78.06 on 32 by 32, because narrowing a part tile to
    // the 24 columns restreams A and B cheaply where the doubled grid of the
    // finer block does not pay for itself.
    const uint32_t limit = element_bytes <= 2 ? BM_GEMM_FINE_BLOCKS_F16
                                              : BM_GEMM_FINE_BLOCKS_F32;
    // A side whose last block of 64 is a sliver leaves a part tile 8 wide, which
    // restreams A and B for less than a wave, and the coarse block's grid then
    // ends in a wave with most of the machine idle: halving the block along one
    // side costs the doubled grid's slices of A and B and buys that wave back.
    // The coarse block takes 1.109 times as long as a 32 by 64 block at 516
    // cubed in float16, 1.063 at 520, 1.081 at 580 and 1.047 at 584, the four
    // sides of 513 to 640 whose last block is 4 or 8 wide, and 1.048 to 1.060
    // times in float32 at the same four. Only past a k of 64: with a k of 64 the same block reads
    // 3.2 to 3.7 percent behind at three of the four in float16. A sliver 12 to
    // 16 wide keeps the coarse block, which the 32 by 64 block reads 4 to 8
    // percent behind in float32.
    if (2 * m * n * k > BM_GEMM_TINY_FLOPS && k > 64 && narrow_side(m) &&
        narrow_side(n)) {
        return (bm_gemm_tile){32, 64, 16, 2, 2, 4, 1, 2};
    }
    // In float16 the finer block steps through k 32 at a time, so a short k
    // that leaves its last step part used pays for the whole step: 832x832x40
    // reads 17 percent slower on it, 672x640x100 5 and 800x800x200 2, while
    // k of 64 reads 11 to 16 percent faster and k past 256 3 to 18.
    const int f32 = element_bytes == 4;
    const int fine_k = f32 || k % 32 == 0 || k > 256;
    // Float32's finer block also wins on sides fine_side leaves alone whose last
    // block is at least 20 wide: over sides 513 to 640, at most 10 blocks of 64,
    // the coarse block takes 1.02 to 1.26 times as long, while past 10 blocks
    // the coarse block is the faster one, by 4.3 percent at 664 cubed and 7.7
    // at 728.
    const int fine_m = fine_side(m, limit) || (f32 && wide_edge_side_f32(m));
    const int fine_n = fine_side(n, limit) || (f32 && wide_edge_side_f32(n));
    if (2 * m * n * k > BM_GEMM_TINY_FLOPS && fine_k && fine_m && fine_n) {
        return f32 ? (bm_gemm_tile){32, 32, 16, 2, 2, 4, 1, 2}
                   : (bm_gemm_tile){32, 32, 32, 2, 2, 4, 1, 2};
    }
    if (!f32 && k <= BM_GEMM_SHORT_K_F16 && k % 16 != 0 &&
        (uint64_t)blocks(m, 64) * blocks(n, 64) >= BM_GEMM_SHORT_K_BLOCKS) {
        return (bm_gemm_tile){64, 64, 8, 2, 2, 4, 1, 2};
    }
    return (bm_gemm_tile){64, 64, 16, 2, 2, 4, 1, 2};
}

// The encode mode in force, the edge-split mode in force, and the split-K
// override in force (0 = auto).
static int encode_mode = BM_GEMM_ENCODE_AUTO;
static int split_mode = BM_GEMM_SPLIT_AUTO;
static uint32_t splits_override;

static uint32_t choose_splits(uint64_t m, uint64_t n, uint64_t k,
                              const bm_gemm_tile *tile, uint32_t element_bytes,
                              int prefer_parts);

// The block a product takes when its grid of blocks is short of the machine,
// or when one side fits in a single 32-wide block (so halving the wide side
// doubles the grid without re-reading the large operand):
// the coarse block's threadgroups wait on their loads rather than multiply
// them, and halving the block gives four times as many of them for twice the
// reads of A and B. Below BM_GEMM_FEW_GRID blocks past BM_GEMM_TINY_FLOPS,
// k is always at least 1028 and C fits in 76 KiB, so split-K supplies the
// missing threadgroups while keeping the 32 by 32 (or 16 by 32 / 32 by 16)
// block's arithmetic intensity; only when k-splitting is explicitly disabled
// (splits_override == 1) does the block halve again to 16 by 16.
static bm_gemm_tile grid_tile(bm_gemm_tile tile, uint64_t m, uint64_t n,
                              uint64_t k, uint32_t element_bytes)
{
    if (tile.bm <= 16 || tile.bn <= 16) {
        return tile;
    }
    const uint32_t rows = blocks(m, tile.bm);
    const uint32_t cols = blocks(n, tile.bn);
    const uint64_t grid = (uint64_t)rows * cols;
    const int one_thin = (rows == 1 && m <= 32) || (cols == 1 && n <= 32);
    const int operands_l2 =
        k * m * element_bytes <= BM_GEMM_L2_BYTES &&
        k * n * element_bytes <= BM_GEMM_L2_BYTES;
    const int two_thin =
        tile.bm == 64 && tile.bn == 64 && grid < BM_GEMM_SPLITK_MAX_GROUPS &&
        (rows == 2 || cols == 2) && (element_bytes == 4 || k > 128) &&
        (grid < 60 || element_bytes <= 2 || operands_l2 ||
         (rows == 2 && m % 64 != 0) || (cols == 2 && n % 64 != 0));
    const int half_wave_64 =
        tile.bm == 64 && tile.bn == 64 && grid < BM_GEMM_SPLITK_MAX_GROUPS &&
        rows >= 3 && cols >= 3 && (element_bytes == 4 || k > 256) &&
        (m % 64 == 0 || m % 64 >= BM_GEMM_MID_EDGE) &&
        (n % 64 == 0 || n % 64 >= BM_GEMM_MID_EDGE) &&
        (grid < 60 || operands_l2);
    const uint32_t rem_m64 = (uint32_t)(m % 64);
    const uint32_t rem_n64 = (uint32_t)(n % 64);
    const int three_thin_f32 =
        element_bytes == 4 && tile.bm == 64 && tile.bn == 64 && operands_l2 &&
        k >= 128 &&
        ((rows == 3 &&
          ((rem_m64 >= 1 && rem_m64 <= 8) ||
           (rem_m64 >= BM_GEMM_MID_EDGE && rem_m64 <= 42))) ||
         (cols == 3 &&
          ((rem_n64 >= 1 && rem_n64 <= 8) ||
           (rem_n64 >= BM_GEMM_MID_EDGE && rem_n64 <= 42))));
    if (!one_thin && !two_thin && !half_wave_64 && !three_thin_f32 &&
        grid >= BM_GEMM_FEW_BLOCKS) {
        return tile;
    }
    // The finer grid reads A again per block column and B again per block row,
    // and an operand past BM_GEMM_FEW_BYTES is read from DRAM rather than from
    // the cache the whole GPU shares: in float32, 1801x72x2835 (A 19.5 MiB, 58
    // blocks) reads 194.2 us on the coarse block against 211.9 on the finer
    // one, and past 60 blocks 97x2343x3284 and 2343x97x3284 read 6 to 7
    // percent slower the same way.
    if (rows > 1 && cols > 1 &&
        (k * n * element_bytes > BM_GEMM_FEW_BYTES ||
         k * m * element_bytes > BM_GEMM_FEW_BYTES)) {
        return tile;
    }
    if (tile.bm > 32) {
        tile.bm = 32;
    }
    if (tile.bn > 32) {
        tile.bn = 32;
    }
    // A side of at most 16 fits one 16-wide half block; keeping 32 would pad
    // more than half of every block's rows or columns, whereas narrowing to 16
    // matches what bm_gemm_plan_make already builds for a 64-wide tile.
    if (m <= 16 && tile.bm > 16) {
        tile.bm = 16;
        tile.sg_m = 1;
    }
    if (n <= 16 && tile.bn > 16) {
        tile.bn = 16;
        tile.sg_n = 1;
    }
    // A float16 block of 32 by 32 (or 16 by 32 / 32 by 16) steps 32 deep
    // through a long k, as the one of a product inside 512 cubed does.
    if (element_bytes <= 2 && k > 256 && tile.bk == 16) {
        tile.bk = 32;
    }
    // A 32 by 32 block whose thin side sits in 33 to 48 pads up to 64 columns
    // or rows (33 to 94 percent wasted area). Under split-K, narrowing that
    // side to 24 keeps the same 2-block count and operand reuse while trimming
    // a quarter of the padded area; without split-K and with the wide operand
    // fitting in L2, narrowing to 16 trims the padding and fills out waves.
    // Likewise a 17 to 32 side with at most 48 blocks and an L2-resident wide
    // operand doubles its wave count on a 2 by 2 simdgroup 16-wide tile; above
    // 48 blocks doubling the grid spills past 5 waves of 20 cores and loses up
    // to 9 percent in float32 (1664x32x600 1.090, 1888x32x600 1.077).
    if (tile.bm == 32 && tile.bn == 32) {
        const uint64_t g32 = (uint64_t)blocks(m, 32) * blocks(n, 32);
        const int will_split =
            choose_splits(m, n, k, &tile, element_bytes, 0) > 1;
        if (will_split) {
            if (n > 32 && n <= 48 && m > 48) {
                tile.bn = 24;
                tile.sg_n = 1;
                return tile;
            }
            if (m > 32 && m <= 48 && n > 48) {
                tile.bm = 24;
                tile.sg_m = 1;
                return tile;
            }
        } else if (splits_override != 1) {
            if (n > 32 && n <= 48 && m > 512 &&
                m * k * element_bytes <= BM_GEMM_L2_BYTES) {
                // Only replace 32 by 32 when bm_gemm_plan_make would fold its
                // edge_n up to 64; if 32 by 32 already splits into a narrow
                // 32 by 8 / 32 by 16 part pass (e.g. 674x36x1844 float16),
                // keeping that narrower pass avoids a third read of A.
                const uint64_t pm = (uint64_t)blocks(m, 32) * 32u;
                const uint64_t pn = (uint64_t)blocks(n, 32) * 32u;
                const double waste_ns =
                    2.0 * (double)k * ((double)pm * (double)pn - (double)m * (double)n) /
                    (element_bytes <= 2 ? 7.2e12 : 4.5e12) * 1e9;
                const double part_ns =
                    (double)element_bytes * ((double)m * (double)k + (double)k * (double)n) /
                    247e9 * 1e9;
                if (waste_ns <= part_ns) {
                    tile.bn = 16;
                    tile.sg_n = 1;
                    return tile;
                }
            }
            if (g32 >= BM_GEMM_FEW_GRID && g32 <= 48 && n > 16 && n <= 32 &&
                m > 512 && m * k * element_bytes <= BM_GEMM_L2_BYTES) {
                tile.bn = 16;
                return tile;
            }
            if (g32 >= BM_GEMM_FEW_GRID && g32 <= 48 && m > 16 && m <= 32 &&
                n > 512 && k * n * element_bytes <= BM_GEMM_L2_BYTES) {
                tile.bm = 16;
                return tile;
            }
        }
    }
    if (splits_override != 1 ||
        (uint64_t)blocks(m, tile.bm) * blocks(n, tile.bn) >=
            BM_GEMM_FEW_GRID) {
        return tile;
    }
    tile.bm = 16;
    tile.bn = 16;
    tile.sg_m = 2;
    tile.sg_n = 2;
    return tile;
}

// The tile bm_gemm_tile_override_set was handed, if any.
static bm_gemm_tile override_tile;
static int override_set;

void bm_gemm_tile_override_set(const bm_gemm_tile *tile)
{
    override_set = tile != NULL;
    if (tile != NULL) {
        override_tile = *tile;
    }
}

int bm_gemm_tile_override_get(bm_gemm_tile *tile)
{
    if (tile != NULL && override_set) {
        *tile = override_tile;
    }
    return override_set;
}

static int mode_ok(int mode, int highest)
{
    return mode >= 0 && mode <= highest;
}

int bm_gemm_encode_mode_set(int mode)
{
    if (mode_ok(mode, BM_GEMM_ENCODE_CONCURRENT)) {
        encode_mode = mode;
    }
    return encode_mode;
}

int bm_gemm_encode_mode_get(void)
{
    return encode_mode;
}

int bm_gemm_split_set(int mode)
{
    if (mode_ok(mode, BM_GEMM_SPLIT_PARTS)) {
        split_mode = mode;
    }
    return split_mode;
}

int bm_gemm_split_get(void)
{
    return split_mode;
}

uint32_t bm_gemm_splits_set(uint32_t splits)
{
    if (splits <= BM_GEMM_SPLITS_MAX) {
        splits_override = splits;
    }
    return splits_override;
}

uint32_t bm_gemm_splits_get(void)
{
    return splits_override;
}

size_t bm_gemm_scratch_bytes(const bm_gemm_plan *plan)
{
    if (plan == NULL || plan->splits <= 1) {
        return 0;
    }
    return (size_t)plan->splits * (size_t)plan->m * (size_t)plan->n *
           sizeof(float);
}

// Settles plan->concurrent from the encode mode in force. Split-K plans always
// run serially so the reduction pass follows the partial-sum dispatches.
static void plan_encode(bm_gemm_plan *plan)
{
    plan->concurrent =
        plan->splits <= 1 &&
        (encode_mode == BM_GEMM_ENCODE_CONCURRENT ||
         (encode_mode == BM_GEMM_ENCODE_AUTO && plan->pass_count > 1));
}

// Chooses how many k-slices to split k into for a product covered by tile.
// Below BM_GEMM_SPLITK_CORES blocks, GPU cores sit idle and splitting pays
// from BM_GEMM_SPLITK_MIN_K_IDLE up; from 20 to 79 blocks all cores are active
// and splitting fills out the waves when k reaches BM_GEMM_SPLITK_MIN_K_BUSY
// and neither operand saturates DRAM past BM_GEMM_FEW_BYTES.
static uint32_t choose_splits(uint64_t m, uint64_t n, uint64_t k,
                              const bm_gemm_tile *tile, uint32_t element_bytes,
                              int prefer_parts)
{
    if (splits_override >= 1) {
        return splits_override;
    }
    const uint32_t rows = blocks(m, tile->bm);
    const uint32_t cols = blocks(n, tile->bn);
    const uint64_t groups = (uint64_t)rows * cols;
    if (groups >= BM_GEMM_SPLITK_MAX_GROUPS) {
        return 1;
    }
    const int tiny_sg1 = element_bytes == 4 && tile->bm == 8 && tile->bn == 8 &&
                         tile->bk == 16 && tile->sg_m == 1 && tile->sg_n == 1;
    uint64_t min_k = BM_GEMM_SPLITK_MIN_K_BUSY;
    if (groups < BM_GEMM_SPLITK_CORES) {
        min_k = element_bytes == 4 ? BM_GEMM_SPLITK_MIN_K_IDLE_F32
                                   : BM_GEMM_SPLITK_MIN_K_IDLE;
    } else if (tiny_sg1) {
        min_k = BM_GEMM_SPLITK_MIN_K_IDLE_F32;
    } else if (element_bytes == 4 && groups <= BM_GEMM_SPLITK_LOW_BUSY_GROUPS) {
        min_k = BM_GEMM_SPLITK_MIN_K_LOW_BUSY_F32;
    } else if (groups < BM_GEMM_FEW_BLOCKS && tile->bm >= 16 &&
               tile->bn >= 16 &&
               m * k * element_bytes <= BM_GEMM_L2_BYTES &&
               k * n * element_bytes <= BM_GEMM_L2_BYTES) {
        const int hi_mid =
            (rows > 1 && cols > 1 && groups >= 31) ||
            ((rows == 1 || cols == 1) && groups >= 25 && m > 16 && n > 16);
        min_k = hi_mid ? BM_GEMM_SPLITK_MIN_K_MID_HI
                       : BM_GEMM_SPLITK_MIN_K_MID;
    }
    if (k < min_k) {
        return 1;
    }
    if (groups >= BM_GEMM_SPLITK_CORES && !tiny_sg1) {
        const int big_operand =
            m * k * element_bytes > BM_GEMM_FEW_BYTES ||
            k * n * element_bytes > BM_GEMM_FEW_BYTES;
        if (prefer_parts && tile->bm >= 64 && tile->bn >= 64) {
            return 1;
        }
        if (prefer_parts && rows > 1 && cols > 1 && groups >= 30 && k < 1500) {
            return 1;
        }
        if (big_operand &&
            (groups >= BM_GEMM_FEW_BLOCKS || (rows > 1 && cols > 1))) {
            return 1;
        }
        if (groups >= BM_GEMM_FEW_BLOCKS &&
            (tile->bm <= 8 || tile->bn <= 8) && k < 3000) {
            return 1;
        }
        // In float32, skinny m <= 8 grids from 28 blocks up stream > 6.7 MiB
        // of B at k = 2000..2500 and already saturate memory bandwidth, so
        // splitting loses 6.4 to 16.4 percent there (8x1024x2000 1.111,
        // 8x1248x2048 1.164) while <= 24 blocks and k >= 3000 win 10 to 16
        // percent.
        if (element_bytes == 4 && tile->bm <= 8 && groups >= 28 && k < 3000) {
            return 1;
        }
    }
    const uint64_t c_bytes = m * n * sizeof(float);
    uint64_t min_slice = 3ull * tile->bk;
    const uint64_t floor_slice =
        (element_bytes == 4 && k < BM_GEMM_SPLITK_MIN_K_IDLE &&
         (groups <= 8 || tiny_sg1))
            ? BM_GEMM_SPLITK_MIN_SLICE_K_TINY
            : BM_GEMM_SPLITK_MIN_SLICE_K;
    if (min_slice < floor_slice) {
        min_slice = floor_slice;
    }
    uint32_t best = 1;
    for (uint32_t sp = 2; sp <= BM_GEMM_SPLITK_MAX_AUTO; sp *= 2) {
        if (groups * (sp / 2) >= BM_GEMM_SPLITK_TARGET_GROUPS) {
            break;
        }
        if (k / sp < min_slice) {
            break;
        }
        if ((uint64_t)sp * c_bytes > BM_GEMM_SPLITK_SCRATCH_MAX) {
            break;
        }
        best = sp;
    }
    return best;
}

// Settles plan->splits and plan->concurrent once the plan's passes are built.
static void plan_finish(bm_gemm_plan *plan, uint32_t splits)
{
    if (!plan->small) {
        plan->splits = splits;
    }
    plan_encode(plan);
}

// The block a product takes, before its staged rows are padded for the kernel.
static bm_gemm_tile chosen_tile(uint64_t m, uint64_t n, uint64_t k,
                                uint32_t element_bytes)
{
    bm_gemm_tile tile = coarse_tile(m, n, k, element_bytes);
    // A product past the arithmetic a dispatch and a block prologue can explain
    // takes the block its grid can fill rather than the coarse one.
    if (2 * m * n * k > BM_GEMM_TINY_FLOPS) {
        tile = grid_tile(tile, m, n, k, element_bytes);
    }
    // Light short-k float32 products that otherwise fall onto 64 by 64 by 16
    // run 11 to 43 percent faster on the single-stage 32 by 32 by 8 tile with
    // two simdgroups, cutting k-tail padding and avoiding two-stage prologue
    // overhead while filling the machine. Huge-output C matrices past
    // BM_GEMM_FEW_BYTES keep 64 by 64 so tiny-k write traffic does not pay four
    // times the threadgroup count.
    if (element_bytes == 4 && tile.bm == 64 && tile.bn == 64 &&
        k <= BM_GEMM_SHORT_K_F32 && (k <= 32 || k % 16 != 0) &&
        2 * m * n * k <= BM_GEMM_SHORT_K_F32_FLOPS &&
        m * n * element_bytes <= BM_GEMM_FEW_BYTES &&
        (uint64_t)blocks(m, 32) * blocks(n, 32) >= BM_GEMM_TINY_BLOCKS) {
        return (bm_gemm_tile){32, 32, 8, 2, 1, 4, 1, 1};
    }
    if (element_bytes <= 2 && tile.bm == 64 && tile.bn == 64 &&
        k <= BM_GEMM_SHORT_K_F16 && (k <= 32 || k % 16 != 0) &&
        (uint64_t)blocks(m, 32) * blocks(n, 32) >= BM_GEMM_TINY_BLOCKS) {
        const uint64_t g64 = (uint64_t)blocks(m, 64) * blocks(n, 64);
        const uint64_t flops = 2 * m * n * k;
        const uint32_t out_bytes = element_bytes == 1 ? 4u : element_bytes;
        if ((g64 < BM_GEMM_SHORT_K_BLOCKS &&
             (flops <= BM_GEMM_TINY_FLOPS ||
              (k <= 45 && flops <= BM_GEMM_SHORT_K_F16_TINY_FLOPS))) ||
            (k <= 32 && flops <= BM_GEMM_SHORT_K_F16_32_FLOPS &&
             m * n * out_bytes <= BM_GEMM_SHORT_K_F16_32_C_BYTES)) {
            return (bm_gemm_tile){32, 32, 8, 2, 1, 4, 1, 1};
        }
    }
    // A block that already steps deeper than 16 through a long k keeps it:
    // 200x200x400 in float16 read 15.7 us on its 32-deep 32 by 32 block and
    // 19.0 on 16 by 16 blocks stepping 16.
    if (2 * m * n * k > BM_GEMM_TINY_FLOPS || tile.bk > 16) {
        return tile;
    }
    if ((uint64_t)blocks(m, tile.bm) * blocks(n, tile.bn) >=
        BM_GEMM_TINY_BLOCKS) {
        return tile;
    }
    if (element_bytes == 4 && (tile.bm == 32 || tile.bn == 32) &&
        2 * m * n * k > BM_GEMM_F32_FINE_FLOPS) {
        return tile;
    }
    // A 32 by 32 (or 16 by 32 / 32 by 16) block gives way to 8 by 8 but not to
    // 16 by 16: 300x200x9 in float32 read 5.4 us on 32 by 32 and 6.0 on 16 by
    // 16, and 160x160x48 in float16 5.2 against 5.7.
    const bm_gemm_tile fine = tiny_tile(m, n, k, element_bytes);
    if ((tile.bm == 32 || tile.bn == 32) && fine.bm == 16) {
        return tile;
    }
    // A thin side opposite a side past 512 sits inside BM_GEMM_TINY_FLOPS only
    // because of its narrow side, not because k is short: a 4-simdgroup 32 by
    // 16 or 16 by 32 block keeps high wave occupancy and half the wide-side
    // loads instead of falling to 1-simdgroup 16 by 16 (or 32 by 32 by 8 once
    // k reaches 128). At k >= 256, thin 9 to 32 sides also escape 1-simdgroup
    // 8 by 8 (19x676x904 gains 29.5 percent in float16 on 16 by 16 by 32 and
    // 12.5 percent in float32 on 16 by 32 by 16).
    if (tile.bm == 64 && tile.bn == 64) {
        const uint32_t bk =
            element_bytes <= 2 && (k >= 128 || k % 32 == 0) ? 32u : 16u;
        const int thin32 =
            (fine.bm == 16 &&
             (k >= 64 ||
              (k >= 24 && (fine.bk == 16 || k % 16 == 0 || k % 16 > 8)))) ||
            (fine.bm == 32 && k >= 128);
        const int thin80 = fine.bm == 16 && fine.bk == 16 && k >= 32;
        if (fine.bm == 8 && k >= 256 &&
            ((m > 512 && n > 8 && n <= 32) || (n > 512 && m > 8 && m <= 32))) {
            if (element_bytes <= 2 &&
                (uint64_t)blocks(m, 16) * blocks(n, 16) >= BM_GEMM_FEW_BLOCKS) {
                return (bm_gemm_tile){16, 16, 32, 2, 2, 4, 1, 2};
            }
            const bm_gemm_tile cand =
                m > 512 ? (bm_gemm_tile){32, 16, bk, 2, 2, 4, 1, 2}
                        : (bm_gemm_tile){16, 32, bk, 2, 2, 4, 1, 2};
            const uint64_t g_thin =
                (uint64_t)blocks(m, cand.bm) * blocks(n, cand.bn);
            if (element_bytes <= 2 || g_thin >= BM_GEMM_FEW_BLOCKS ||
                choose_splits(m, n, k, &cand, element_bytes, 0) > 1) {
                return cand;
            }
        }
        if (m > 512 && n > 8 && ((thin32 && n <= 32) || (thin80 && n <= 80))) {
            return (bm_gemm_tile){32, 16, bk, 2, 2, 4, 1, 2};
        }
        if (n > 512 && m > 8 && ((thin32 && m <= 32) || (thin80 && m <= 80))) {
            return (bm_gemm_tile){16, 32, bk, 2, 2, 4, 1, 2};
        }
    }
    return fine;
}

bm_gemm_tile bm_gemm_choose(uint64_t m, uint64_t n, uint64_t k,
                            uint32_t element_bytes)
{
    if (override_set) {
        return override_tile;
    }
    bm_gemm_tile tile = chosen_tile(m, n, k, element_bytes);
    // A float16 tile keeps 8 halfs to a staged row where the product lets it:
    // its rows of A and B are then whole groups of 16 bytes, so staging a row
    // takes one 16-byte access instead of two of 8. Rows that do not start on
    // 16 bytes, which k and n decide, keep the 4-element load, and so does a
    // product small enough to be spent in its prologue: there the wider rows'
    // 16 percent more threadgroup memory costs more teams a core than the
    // access saves (64 cubed float16 5 percent, 128 cubed 8).
    if (element_bytes <= 2 && k % 8 == 0 && n % 8 == 0 &&
        2 * m * n * k > BM_GEMM_TINY_FLOPS) {
        tile.pad = 8;
    }
    return tile;
}

int bm_gemm_small_applies(uint64_t m, uint64_t n, uint64_t k,
                          uint32_t element_bytes)
{
    if (element_bytes != 4) {
        return 0;
    }
    if (m == 0 || n == 0 || k == 0 || m % 8 != 0 || n % 8 != 0 || k % 8 != 0) {
        return 0;
    }
    return m <= BM_GEMM_SMALL_SIDE && n <= BM_GEMM_SMALL_SIDE &&
           k <= BM_GEMM_SMALL_SIDE;
}

// The shape checks every plan starts with.
static bm_status plan_begin(uint64_t m, uint64_t n, uint64_t k,
                            const bm_gemm_tile *tile, uint32_t element_bytes,
                            bm_gemm_plan *plan)
{
    if (plan == NULL || bm_gemm_tile_check(tile, element_bytes) != BM_OK ||
        m == 0 || n == 0 || k == 0) {
        return BM_ERR_ARG;
    }
    const uint64_t limit = 1ull << 32;
    if (m >= limit || n >= limit || k >= limit || m * k >= limit ||
        k * n >= limit || m * n >= limit) {
        return BM_ERR_ARG;
    }
    *plan = (bm_gemm_plan){
        .m = (uint32_t)m,
        .n = (uint32_t)n,
        .k = (uint32_t)k,
        .edge_m = m % tile->bm != 0,
        .edge_n = n % tile->bn != 0,
        .edge_k = k % tile->bk != 0,
        .small = bm_gemm_small_applies(m, n, k, element_bytes),
        .splits = 1,
    };
    return BM_OK;
}

// The next 8 by 8 matrix boundary at or above size.
static uint32_t up_to_8(uint32_t size)
{
    return (size + 7u) & ~7u;
}

// Fills pass with tile over rows by cols of C from row0, col0 and the grid that
// covers them. Returns 0, leaving pass alone, when there is nothing to cover.
static int add_pass(bm_gemm_pass *pass, const bm_gemm_tile *tile, uint32_t row0,
                    uint32_t col0, uint64_t rows, uint64_t cols)
{
    if (rows == 0 || cols == 0) {
        return 0;
    }
    *pass = (bm_gemm_pass){
        .tile = *tile,
        .row0 = row0,
        .col0 = col0,
        .rows = (uint32_t)rows,
        .cols = (uint32_t)cols,
        .tiles_m = blocks(rows, tile->bm),
        .tiles_n = blocks(cols, tile->bn),
        .threads = bm_gemm_tile_threads(tile),
    };
    pass->groups = pass->tiles_m * pass->tiles_n;
    return 1;
}

// The tile a part block row or column takes: the chosen tile's depth, padding,
// band and stages, with the part rounded up to the next 8 by 8 matrix and one
// simdgroup across it. A block that runs one element past the edge then
// multiplies 8 elements wide rather than the tile's whole width.
static bm_gemm_tile part_tile(const bm_gemm_tile *tile, uint32_t size,
                              int across_n)
{
    bm_gemm_tile part = *tile;
    if (across_n) {
        part.bn = size;
        part.sg_n = 1;
    } else {
        part.bm = size;
        part.sg_m = 1;
    }
    return part;
}

static bm_gemm_tile edge_part_tile(const bm_gemm_tile *tile, uint32_t edge,
                                   int across_n)
{
    const uint32_t dim = across_n ? tile->bn : tile->bm;
    const uint32_t sg = across_n ? tile->sg_n : tile->sg_m;
    const uint32_t rounded = up_to_8(edge);
    if (edge != 0 && 2 * rounded <= dim) {
        return part_tile(tile, rounded, across_n);
    }
    if (edge > 32 && edge <= 48 && dim == 64 && sg == 2) {
        bm_gemm_tile part = *tile;
        if (across_n) {
            part.bn = 48;
        } else {
            part.bm = 48;
        }
        return part;
    }
    return *tile;
}

// 1 when every pass's grid and band span fit the 32-bit counts the kernel
// computes block positions in.
static int passes_fit(const bm_gemm_plan *plan)
{
    const uint64_t limit = 1ull << 32;
    for (uint32_t i = 0; i < plan->pass_count; i++) {
        const bm_gemm_pass *p = &plan->passes[i];
        if ((uint64_t)p->tiles_m * p->tiles_n >= limit ||
            (uint64_t)p->tile.swizzle * p->tiles_n >= limit) {
            return 0;
        }
    }
    return 1;
}

// Covers all of C in one dispatch of tile.
static bm_status fold_pass(bm_gemm_plan *plan, const bm_gemm_tile *tile)
{
    plan->pass_count =
        (uint32_t)add_pass(&plan->passes[0], tile, 0, 0, plan->m, plan->n);
    return plan->pass_count == 0 || !passes_fit(plan) ? BM_ERR_ARG : BM_OK;
}

bm_status bm_gemm_plan_cover(uint64_t m, uint64_t n, uint64_t k,
                             const bm_gemm_tile *tile, uint32_t element_bytes,
                             bm_gemm_plan *plan)
{
    bm_status status = plan_begin(m, n, k, tile, element_bytes, plan);
    if (status != BM_OK) {
        return status;
    }
    plan->small = 0;
    status = fold_pass(plan, tile);
    plan_encode(plan);
    return status;
}

bm_status bm_gemm_plan_make(uint64_t m, uint64_t n, uint64_t k,
                            const bm_gemm_tile *tile, uint32_t element_bytes,
                            bm_gemm_plan *plan)
{
    bm_status status = plan_begin(m, n, k, tile, element_bytes, plan);
    if (status != BM_OK) {
        return status;
    }
    if (splits_override > 1) {
        plan->small = 0;
    }
    if (plan->small) {
        uint32_t blocks_of_c = (uint32_t)((m / 8) * (n / 8));
        plan->pass_count = 1;
        plan->passes[0] = (bm_gemm_pass){
            .tile = *tile,
            .rows = (uint32_t)m,
            .cols = (uint32_t)n,
            .tiles_m = (uint32_t)(m / 8),
            .tiles_n = (uint32_t)(n / 8),
            .threads = BM_GEMM_SMALL_SIMDGROUPS * 32u,
            .groups = (blocks_of_c + BM_GEMM_SMALL_SIMDGROUPS - 1) /
                      BM_GEMM_SMALL_SIMDGROUPS,
        };
        plan_encode(plan);
        return BM_OK;
    }
    // The blocks tile divides evenly, then the part blocks of the last block
    // column and the part blocks of the last block row. A part no more than
    // half the tile takes a tile narrowed to it, which halves that block's
    // wasted work at least; a wider one keeps the tile, and a product whose
    // parts are both wide runs as one dispatch, because a dispatch of its own
    // would cost more than the waste it saves.
    const uint64_t main_rows = m / tile->bm * tile->bm;
    const uint64_t main_cols = n / tile->bn * tile->bn;
    const uint32_t edge_m = (uint32_t)(m - main_rows);
    const uint32_t edge_n = (uint32_t)(n - main_cols);
    const int narrow_m = edge_m != 0 && 2 * up_to_8(edge_m) <= tile->bm;
    const int narrow_n = edge_n != 0 && 2 * up_to_8(edge_n) <= tile->bn;
    const int parts = split_mode == BM_GEMM_SPLIT_PARTS;
    if (edge_m == 0 && edge_n == 0) {
        status = fold_pass(plan, tile);
        plan_finish(plan,
                    choose_splits(m, n, k, tile, element_bytes, 0));
        return status;
    }
    if (split_mode == BM_GEMM_SPLIT_FOLD) {
        status = fold_pass(plan, tile);
        plan_finish(plan,
                    choose_splits(m, n, k, tile, element_bytes, 0));
        return status;
    }
    // A product whose part blocks both keep the tile's width pays the restream
    // for whatever the padding costs, so which plan wins is the same question
    // as whether the fold multiplies enough padding to pay for the restream.
    // Not the flops the padding costs: the two plans read the same elements of
    // A and B a number of times that differs by less than the wave structure
    // does, and what separates them over the sweeps in docs/gpu-gemm.md is the
    // share of C's area the fold pads to. Every float16 cube of 552 to 824
    // reads 0.4 to 13.7 percent faster with the part passes, and every one from
    // 872 up, which is 14 block rows by 14 block columns, 5.2 to 13.4 percent
    // slower; the padded share of those sides runs from 1.9 percent at 824 to
    // 5.6 at 872. Across float16 products whose sides hold different numbers
    // of blocks the padded share sorts them at every depth tried, with the
    // crossover between 6.4 and 7 percent: 739x685x1663 pads 6.8 and reads 8
    // percent slower split, and of 33 products the share takes, 32 read level
    // or ahead and 547x755x67 1.2 percent behind. Float32 keeps the fold:
    // 1505x610x785 and 547x1260x78 pad 7.1 and 7.0 percent and read 12 percent
    // slower split. A product small enough to be spent in its
    // dispatch keeps the fold: 808x808x17 float16 reads 5.3 percent slower
    // split. Narrowing one part alone can also win, which the weigh below
    // decides: 776x808x776 float16 reads 157.4 us that way against 173.2
    // folded.
    const uint32_t block_rows = blocks(m, tile->bm);
    const uint32_t block_cols = blocks(n, tile->bn);
    const uint64_t fold_blocks = (uint64_t)block_rows * block_cols;
    const uint64_t padded_m = (uint64_t)block_rows * tile->bm;
    const uint64_t padded_n = (uint64_t)block_cols * tile->bn;
    const double pad_share =
        ((double)padded_m * (double)padded_n - (double)m * (double)n) /
        ((double)m * (double)n);
    const int part48_m =
        edge_m > 32 && edge_m <= 48 && tile->bm == 64 && tile->sg_m == 2;
    const int part48_n =
        edge_n > 32 && edge_n <= 48 && tile->bn == 64 && tile->sg_n == 2;
    const int rect_part48 =
        tile->bm == 64 && tile->bn == 64 &&
        2 * m * n * k > BM_GEMM_TINY_FLOPS &&
        ((block_rows == 2 && part48_m && (element_bytes <= 2 || k >= 200)) ||
         (block_cols == 2 && part48_n && (element_bytes <= 2 || k >= 256)) ||
         (element_bytes <= 2 && (part48_m || part48_n) && block_rows >= 2 &&
          block_cols >= 2 && fold_blocks >= 120 &&
          pad_share >= BM_GEMM_WIDE_PARTS_PAD));
    const int wide_parts =
        rect_part48 ||
        (!narrow_m && !narrow_n && tile->bm == 64 && tile->bn == 64 &&
         2 * m * n * k > BM_GEMM_TINY_FLOPS && element_bytes <= 2 &&
         ((block_rows == block_cols &&
           fold_blocks <= BM_GEMM_WIDE_PARTS_BLOCKS) ||
          (block_rows > 8 && block_cols > 8 &&
           pad_share >= BM_GEMM_WIDE_PARTS_PAD)));
    if (split_mode == BM_GEMM_SPLIT_AUTO && !narrow_m && !narrow_n &&
        !wide_parts) {
        status = fold_pass(plan, tile);
        plan_finish(plan,
                    choose_splits(m, n, k, tile, element_bytes, 0));
        return status;
    }
    // Covering C in one dispatch leaves the blocks on the last block row and
    // column multiplying rows and columns of C that fall outside it: the
    // padding the tile rounds m and n up to. Their part blocks instead read A
    // and B a second time. Take whichever the measurements below make cheaper.
    // A part pass that runs beside the main one pays no dispatch of its own and
    // its blocks fill the wave the main pass leaves partly empty, so its cost
    // is the restream alone wherever a dispatch is not most of the product's
    // time: 520 cubed takes 20 percent less time in float16 and 24 in float32
    // that way, 1100x900x700 8 and 11. A product whose time is mostly its
    // dispatch pays for the second one whatever runs beside it, and 513x513x17
    // loses 1 to 4 percent there.
    const double waste_flops =
        2.0 * (double)k * ((double)padded_m * (double)padded_n - (double)m * (double)n);
    // A one-block-tall or one-block-wide grid with a narrow edge along the
    // long side splits out a single edge threadgroup that reads disjoint rows
    // or columns of the large operand and only shares the small thin operand.
    const int thin_edge =
        tile->bm > 8 && tile->bn > 8 &&
        ((2 * m * n * k > BM_GEMM_TINY_FLOPS &&
          ((block_rows == 1 && block_cols >= 20 && narrow_n) ||
           (block_cols == 1 && block_rows >= 20 &&
            ((main_cols != 0 && narrow_m) || part48_n)))) ||
         (tile->stages == 2 && k >= 256 && 2 * m * n * k > 15000000ull &&
          ((block_rows == 2 && block_cols >= 20 && edge_m == 0 && narrow_n) ||
           (block_cols == 2 && block_rows >= 20 && edge_n == 0 && narrow_m))));
    const double restream_bytes =
        thin_edge ? 0.0
                  : (double)element_bytes *
                        ((double)m * (double)k + (double)k * (double)n);
    // The fold's padding is multiplied at the rate a block on the edge of C
    // reaches, which in float32 is lower than the rate the blocks inside C
    // reach: the edge blocks bound-check every staged vector and their last
    // block is a fraction of a wave. A sweep of edges 8 to 56 at sides of 512
    // to 4160 puts the crossover between the two plans where this rate does
    // (docs/gpu-gemm.md).
    const double effective_flops = element_bytes <= 2 ? 7.2e12 : 4.5e12;
    const double stream_bytes = 247e9;
    const double dispatch_ns = 2.0 * 8e3;
    const double waste_ns = waste_flops / effective_flops * 1e9;
    const double part_ns =
        restream_bytes / stream_bytes * 1e9 +
        (!thin_edge && 2 * m * n * k <= BM_GEMM_TINY_FLOPS ? dispatch_ns : 0.0);
    const int narrow32_parts =
        tile->bm == 32 && tile->bn == 32 && tile->stages == 2 &&
        (narrow_m || narrow_n) && 2 * m * n * k > BM_GEMM_TINY_FLOPS &&
        pad_share >= BM_GEMM_NARROW32_PAD &&
        (uint64_t)(m * k + k * n) * element_bytes <= BM_GEMM_FEW_BYTES;
    const int prefer_parts =
        parts || wide_parts || narrow32_parts || waste_ns > part_ns;
    const uint32_t splits =
        choose_splits(m, n, k, tile, element_bytes, prefer_parts);
    // Split-K plans run serially so the reduction dispatch follows the partial
    // sums; serial part passes lose 26 to 59 percent to one folded Pass-1
    // dispatch, so auto folds whenever k is split.
    if (!parts && (splits > 1 || !prefer_parts)) {
        status = fold_pass(plan, tile);
        plan_finish(plan, splits);
        return status;
    }
    const bm_gemm_tile part_m = edge_part_tile(tile, edge_m, 0);
    const bm_gemm_tile part_n = edge_part_tile(tile, edge_n, 1);
    uint32_t count = 0;
    count += (uint32_t)add_pass(&plan->passes[count], tile, 0, 0, main_rows,
                                main_cols);
    count += (uint32_t)add_pass(&plan->passes[count], &part_n, 0,
                                (uint32_t)main_cols, m, edge_n);
    if (main_cols != 0) {
        count += (uint32_t)add_pass(&plan->passes[count], &part_m,
                                    (uint32_t)main_rows, 0, edge_m, main_cols);
    }
    plan->pass_count = count;
    if (count == 0) {
        return BM_ERR_ARG;
    }
    plan_finish(plan, splits);
    return passes_fit(plan) ? BM_OK : BM_ERR_ARG;
}

void bm_gemm_block_of(const bm_gemm_plan *plan, uint32_t pass, uint32_t group,
                      uint32_t *row, uint32_t *col)
{
    const bm_gemm_pass *p = &plan->passes[pass];
    uint32_t swizzle = p->tile.swizzle;
    uint32_t span = swizzle * p->tiles_n;
    uint32_t band = group / span;
    uint32_t first = band * swizzle;
    uint32_t rows = p->tiles_m - first < swizzle ? p->tiles_m - first : swizzle;
    uint32_t within = group - band * span;
    *row = p->row0 + (first + within % rows) * p->tile.bm;
    *col = p->col0 + (within / rows) * p->tile.bn;
}
