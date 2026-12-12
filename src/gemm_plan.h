// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GEMM_PLAN_H
#define BAREMETAL_GEMM_PLAN_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Element precision for the GPU GEMM planner and kernels. BM_GEMM_F16 and
// BM_GEMM_BF16 share 2-byte storage and tile sizing while accumulating strictly
// in float32. BM_GEMM_I8_I32 and BM_GEMM_I8_F32 take 1-byte signed int8 inputs
// staged to half in threadgroup memory, accumulate exact 32-bit integer sums
// across 1024-step chunks, and write 4-byte int32 or float32 outputs.
typedef enum bm_gemm_dtype {
    BM_GEMM_F32 = 0,
    BM_GEMM_F16 = 1,
    BM_GEMM_BF16 = 2,
    BM_GEMM_I8_I32 = 3,
    BM_GEMM_I8_F32 = 4,
} bm_gemm_dtype;

// Input element size in bytes for dtype (4 for BM_GEMM_F32, 2 for BM_GEMM_F16
// and BM_GEMM_BF16, 1 for BM_GEMM_I8_I32 and BM_GEMM_I8_F32, 0 for an invalid
// value).
uint32_t bm_gemm_dtype_bytes(bm_gemm_dtype dtype);

// Output element size in bytes for dtype (4 for BM_GEMM_F32, BM_GEMM_I8_I32,
// and BM_GEMM_I8_F32, 2 for BM_GEMM_F16 and BM_GEMM_BF16, 0 for an invalid
// value).
uint32_t bm_gemm_dtype_out_bytes(bm_gemm_dtype dtype);

// The most threadgroup memory a kernel may declare on this GPU, in bytes.
#define BM_GEMM_THREADGROUP_BYTES 32768u

// The most dispatches one product takes: the blocks the chosen tile divides
// evenly, the part blocks of the last block column, then the part blocks of
// the last block row. A product with no part blocks takes one.
#define BM_GEMM_PASS_MAX 3

// Simdgroups one threadgroup of the direct kernel for a small product holds,
// each taking one 8 by 8 block of C. Four fills a threadgroup without leaving
// the block count of a small product short of the GPU's cores.
#define BM_GEMM_SMALL_SIMDGROUPS 4u

// The largest side of a product the direct kernel takes. Above this the staged
// tile wins: it reads A and B once per block row or column, where the direct
// kernel reads them once per block of C.
#define BM_GEMM_SMALL_SIDE 128u

// The arithmetic, in flops, below which a product is spent in its dispatch and
// the prologue of each block rather than in the multiply: 40 million is 5
// microseconds at the measured float16 peak and 6 in float32, several times
// what one dispatch costs, so such a product takes the finest block of C its
// grid can use.
#define BM_GEMM_TINY_FLOPS 40000000ull

// The arithmetic, in flops, above which a float32 product already taking a 32
// by 32 block keeps it: the finer block halves the block and so doubles the A
// and B it reads, and in float32 those slices are twice the bytes, which at
// 256 cubed costs more than the prologue the finer block saves (3 percent).
#define BM_GEMM_F32_FINE_FLOPS 8000000ull

// Blocks of C a product that fine wants before a larger block pays: five to
// each of the GPU's 20 cores, so the second wave still has work. It is also
// what a product's own block must fall short of for the finer one to be taken:
// a block whose grid already reaches this leaves the fine one nothing to win.
#define BM_GEMM_TINY_BLOCKS 100u

// The most blocks of the 64-wide tile a float16 product may fold and still take
// its part blocks beside the main pass when neither part is narrow enough to
// halve the block and both sides hold the same number of blocks: 13 by 13 is
// the largest grid the sweep in docs/gpu-gemm.md reads the parts ahead on, and
// 14 by 14 loses 5 to 13 percent, because the part blocks no longer fit the
// waves the fold leaves partly empty.
#define BM_GEMM_WIDE_PARTS_BLOCKS 169u

// The share of C's area the 64-wide tile may round up to and still fold in
// float16: at this share and above, a product whose part blocks keep the
// tile's width takes the part passes beside the main pass. The fold multiplies
// rows and columns C does not have, and the parts read A and B again instead.
// 552x680x300 pads 8.0 percent and reads 53.7 us folded against 46.9 split,
// 739x685x1663 6.8 percent and 298 against 322, 616x1000x300 6.4 percent and
// 71.3 against 74.0 (docs/gpu-gemm.md).
#define BM_GEMM_WIDE_PARTS_PAD 0.07

// The fewest blocks of C a product past BM_GEMM_TINY_FLOPS may give the coarse
// 64 by 64 block: two to each of the GPU's 20 cores. Below 40 blocks a
// threadgroup waits on its loads rather than multiplying them, and the 32 by 32
// block beside it (narrowed to 16 along a side of at most 16) buys four times
// the grid for twice the reads of A and B: 1086x21x2551 reads 188.9 us on the
// coarse block and 83.2 on the finer one in float32, 282x45x3926 111.4 against
// 95.7 at a quarter of the block, and 88x798x539 in float16 40.1 against 23.8
// (docs/gpu-gemm.md). From 40 blocks up the coarse block and its concurrent
// narrow-edge passes can already fill the machine: 272x600x200 (50 blocks)
// reads 10.6 percent slower on 32 by 32 in float16, 400x600x200 (70) 12.9
// percent, and 12x3976x662 (63) 31.2 percent.
#define BM_GEMM_FEW_BLOCKS 40u

// The most bytes either A or B may hold for the finer block to replace the
// coarse one when both sides span more than one block: past it the larger
// operand is read from DRAM rather than from the cache the whole GPU shares,
// and the finer grid's extra reads cost more than the threadgroups it buys.
#define BM_GEMM_FEW_BYTES 16777216ull

// The most bytes an operand may hold to fit in the ~6.7 MiB shared L2 when
// narrowing a thin 17 to 48 side to a 16-wide tile that reads that operand
// more than once without k-splitting.
#define BM_GEMM_L2_BYTES 6291456ull

// Deepest k and minimum 64 by 64 block grid for a float16 coarse product to
// step 8 deep instead of 16 past k = 32: 64 by 64 by 8 cuts k-step padding in
// half and writes C in one epilogue band, beating 64 by 64 by 16 up to k of 60
// on grids of at least 14 by 14 blocks whenever k is not a multiple of 16
// (excluding k = 48, where 64 by 64 by 16 has no k-tail and wins by 1 to 4
// percent). Smaller grids stay on 16. For float32 products up to
// BM_GEMM_SHORT_K_F32_FLOPS and k at most BM_GEMM_SHORT_K_F32, a single-stage
// 32 by 32 by 8 tile with 2 simdgroups beats 64 by 64 by 16 by 11 to 43
// percent by avoiding two-stage prologue overhead and cutting k-tail padding.
#define BM_GEMM_SHORT_K_F16 60u
#define BM_GEMM_SHORT_K_BLOCKS 196u
#define BM_GEMM_SHORT_K_F16_TINY_FLOPS 60000000ull
#define BM_GEMM_SHORT_K_F16_32_FLOPS 90000000ull
#define BM_GEMM_SHORT_K_F16_32_C_BYTES (4ull * 1024ull * 1024ull)
#define BM_GEMM_SHORT_K_F32 60u
#define BM_GEMM_SHORT_K_F32_FLOPS 80000000ull

// Narrowest non-zero 64-wide edge for a 40 to 79 block coarse grid (at least
// 3 by 3 blocks) to halve to 32 by 32 when both operands fit BM_GEMM_FEW_BYTES:
// edges of 1 to 24 already split out cheaply on 64 by 64 (272x600, 400x600),
// while whole multiples or edges from 25 up suffer wave underfill on 64 by 64.
#define BM_GEMM_MID_EDGE 25u

// Minimum padded-area share for a 32 by 32 tile past BM_GEMM_TINY_FLOPS with a
// narrow (at most 16-wide) edge and operands inside BM_GEMM_FEW_BYTES to split
// its edge passes concurrently rather than folding them into the main pass.
#define BM_GEMM_NARROW32_PAD 0.10

// Depth bounds and 32 by 32 block cap for low-block float16 products inside
// 512 by 512 to take 16 by 16 by 32 (2 by 2 simdgroups), trading fourfold
// grid occupancy against doubled A/B traffic inside L2 while leaving all
// existing long-k split-K shapes (k >= 512 below BM_GEMM_SPLITK_CORES blocks
// of 32) untouched.
#define BM_GEMM_LOW16_MIN_K 160u
#define BM_GEMM_LOW16_MAX_K_SMALL 511u
#define BM_GEMM_LOW16_MAX_K_MED 1024u
#define BM_GEMM_LOW16_MIN_MED_BLOCKS 20u
#define BM_GEMM_LOW16_MAX_BLOCKS 30u

// Block and depth bounds for low-block products inside 512 by 512 (20 to 64
// blocks of 32 in float16, 20 to 49 in float32 — 50 blocks doubles to 100
// threadgroups and spills a wave in float32, losing 7 to 12 percent on
// 320x160 and 160x320) to halve the 32 by 32 block along the larger side (16
// by 32 when m >= n, 32 by 16 when m < n, 2 by 2 simdgroups), doubling wave
// occupancy while re-reading only the smaller L2-resident operand and leaving
// all split-K shapes untouched.
#define BM_GEMM_HALF32_MAX_F16 64u
#define BM_GEMM_HALF32_MAX_F32 49u
#define BM_GEMM_HALF32_MIN_K 64u

// The fewest blocks of C the 32 by 32 block may itself give before the block
// halves again to 16 by 16 when k-splitting is disabled: a grid of a handful
// of blocks cannot cover the latency of a step without splitting k. With
// split-K active, keeping 32 by 32 (or 16 by 32 / 32 by 16 for a side of at
// most 16) preserves twice the arithmetic per staged load and runs 13 to 61
// percent faster in float32 (128x128x4096 37.2 vs 56.0 us, 282x45x3926 44.2
// vs 53.2 us).
#define BM_GEMM_FEW_GRID 20u

// Split-K planner thresholds for this 20-core GPU (~6.7 MiB shared L2).
// Below BM_GEMM_SPLITK_CORES (20) threadgroups, GPU cores sit idle, so
// splitting k pays from BM_GEMM_SPLITK_MIN_K_IDLE (512 in float16, or 300 in
// float32 where bk is 16 and single-simdgroup 8 by 8 tiles also underfill up
// to 79 blocks). From 20 to BM_GEMM_SPLITK_LOW_BUSY_GROUPS (25) in float32,
// splitting pays from 700; up to BM_GEMM_SPLITK_MAX_GROUPS - 1 (79), splitting
// fills out the waves past BM_GEMM_SPLITK_MIN_K_BUSY (2000). Slices keep at
// least BM_GEMM_SPLITK_MIN_SLICE_K (96, or 64 for tiny float32 grids) and at
// least three bk steps each, total threadgroups target
// BM_GEMM_SPLITK_TARGET_GROUPS (256), and float32 partial scratch stays within
// BM_GEMM_SPLITK_SCRATCH_MAX (2 MiB) inside L2.
#define BM_GEMM_SPLITK_CORES 20u
#define BM_GEMM_SPLITK_LOW_BUSY_GROUPS 25u
#define BM_GEMM_SPLITK_MAX_GROUPS 80u
#define BM_GEMM_SPLITK_TARGET_GROUPS 256u
#define BM_GEMM_SPLITK_MIN_K_IDLE 512u
#define BM_GEMM_SPLITK_MIN_K_IDLE_F32 300u
#define BM_GEMM_SPLITK_MIN_K_LOW_BUSY_F32 700u
#define BM_GEMM_SPLITK_MIN_K_MID 1000u
#define BM_GEMM_SPLITK_MIN_K_MID_HI 1500u
#define BM_GEMM_SPLITK_MIN_K_BUSY 2000u
#define BM_GEMM_SPLITK_MIN_SLICE_K 96u
#define BM_GEMM_SPLITK_MIN_SLICE_K_TINY 64u
#define BM_GEMM_SPLITK_SCRATCH_MAX (2ull * 1024ull * 1024ull)
#define BM_GEMM_SPLITK_MAX_AUTO 32u

// The most blocks of 64 a product's side may give and still take the 32 by 32
// block where the last one is whole or half used: 13 a side in float16, 169
// blocks of 64 being the largest grid the finer block still fills better than
// the coarse one, and 12 in float32, whose slices of A and B are twice the bytes
// for its doubled grid to read: 832 cubed reads 3.5 percent faster on the finer
// block in float16 and 2.7 slower in float32 (docs/gpu-gemm.md).
#define BM_GEMM_FINE_BLOCKS_F16 13u
#define BM_GEMM_FINE_BLOCKS_F32 12u

// The most blocks of 64 a product's side may give and still take the 32 by 64
// block, and the widest last block it may leave: past 512 at most 10 blocks of
// 64 with a last one no wider than 8. A sliver that narrow leaves a part tile
// 8 wide, whose restream of A and B is under a wave, and the block halved along
// one side is what the sweep in docs/gpu-gemm.md reads 5 to 11 percent ahead on
// in both precisions. A last block of 12 to 16 is not: the 32 by 64 block reads
// 4 to 8 percent behind it in float32, and one of 20 or more 5 to 12 behind in
// both.
#define BM_GEMM_NARROW_BLOCKS 10u
#define BM_GEMM_NARROW_EDGE 8u

// The most blocks of 64 a float32 product's side may give, and the narrowest
// last block, for the 32 by 32 block to win past the last-block rule above:
// float32's block covers a wider last block better than its coarse one does,
// 2 to 26 percent over sides 513 to 640 that fine_side leaves alone, and loses
// past 10 blocks a side (664 cubed 4.3 percent, 728 7.7).
#define BM_GEMM_WIDE_BLOCKS_F32 10u
#define BM_GEMM_WIDE_EDGE_F32 20u

// How one threadgroup of the GEMM kernel covers C = A B, all row-major.
// The threadgroup computes a bm by bn block of C, stepping through k bk at a
// time: it stages a bm by bk block of A and a bk by bn block of B in
// threadgroup memory, and its sg_m by sg_n simdgroups each multiply a
// (bm / sg_m) by (bn / sg_n) part of the block in 8 by 8 matrices. pad
// elements follow each staged row to spread rows over memory banks. With
// stages 2 the next blocks are staged while the current ones are multiplied,
// one barrier per k step; with 1 they share one buffer and two barriers.
// Threadgroups run in bands of swizzle block rows, column by column inside a
// band, so the blocks in flight at once share rows of A and columns of B.
typedef struct bm_gemm_tile {
    uint32_t bm;
    uint32_t bn;
    uint32_t bk;
    uint32_t sg_m;
    uint32_t sg_n;
    uint32_t pad;
    uint32_t swizzle;
    uint32_t stages;
} bm_gemm_tile;

// Returns BM_OK when the kernel can be built for tile with inputs of
// element_bytes (1, 2, or 4): every part divides into 8 by 8 matrices, staged
// rows stay 4-element aligned, at most 1024 threads, and the threadgroup
// memory fits BM_GEMM_THREADGROUP_BYTES.
// Returns BM_ERR_ARG otherwise, or for a null tile.
bm_status bm_gemm_tile_check(const bm_gemm_tile *tile, uint32_t element_bytes);

// Threads per threadgroup: 32 per simdgroup.
uint32_t bm_gemm_tile_threads(const bm_gemm_tile *tile);

// Threadgroup memory the kernel declares, in bytes: the staged blocks, or what
// the output is written through, whichever is larger. A float32 product writes
// each sum straight out from the simdgroup's registers and reads a part matrix
// of C back through one 8 by 8 float matrix per simdgroup; a float16 one keeps
// its whole block of C in float after the k loop and writes a row of it with
// all threads.
uint32_t bm_gemm_tile_memory(const bm_gemm_tile *tile, uint32_t element_bytes);

// The tile the kernel uses for an m by n by k product with inputs of
// element_bytes, chosen by measurement on this machine (docs/gpu-gemm.md).
bm_gemm_tile bm_gemm_choose(uint64_t m, uint64_t n, uint64_t k,
                            uint32_t element_bytes);

// Makes every product take tile instead of the one bm_gemm_choose would pick,
// or hands the choice back with tile NULL. A sweep of alternatives then runs in
// one process, which is what makes its readings comparable. The tile still has
// to pass bm_gemm_tile_check for the element size it is built for.
void bm_gemm_tile_override_set(const bm_gemm_tile *tile);

// Copies the tile an override names into tile and returns 1, or returns 0 and
// leaves tile alone when there is no override.
int bm_gemm_tile_override_get(bm_gemm_tile *tile);

// How a plan's passes are encoded. SERIAL runs them one after another, so a
// pass's blocks wait for the last wave of the pass before it; CONCURRENT
// encodes them as one concurrent set, whose dispatches' threadgroups share the
// machine, so a pass of part blocks fills the last wave of the main pass
// instead of following it. AUTO takes CONCURRENT for a plan of more than one
// pass and SERIAL for a plan of one, where the choice costs nothing either way.
// Concurrent passes must write disjoint parts of C, which every plan makes.
#define BM_GEMM_ENCODE_AUTO 0
#define BM_GEMM_ENCODE_SERIAL 1
#define BM_GEMM_ENCODE_CONCURRENT 2

// Makes every plan encoded after this take mode, or hands the choice back with
// BM_GEMM_ENCODE_AUTO. A mode other than the three above is refused.
// Returns the mode now in force.
int bm_gemm_encode_mode_set(int mode);
int bm_gemm_encode_mode_get(void);

// How a product whose last blocks run past the edge of C is planned. FOLD
// covers C in one dispatch of the tile, whose last blocks multiply the rows and
// columns C does not have; PARTS dispatches the blocks the tile divides evenly
// and then the last block column and row in passes of their own, whose blocks
// restream A and B; AUTO weighs the two by the rates docs/gpu-gemm.md records.
#define BM_GEMM_SPLIT_AUTO 0
#define BM_GEMM_SPLIT_FOLD 1
#define BM_GEMM_SPLIT_PARTS 2

// Makes every plan made after this take mode, or hands the choice back with
// BM_GEMM_SPLIT_AUTO. A mode other than the three above is refused.
// Returns the mode now in force.
int bm_gemm_split_set(int mode);
int bm_gemm_split_get(void);

// The most k-slices one plan may divide k into.
#define BM_GEMM_SPLITS_MAX 128u

// Overrides how many k-slices subsequent plans divide k into: 0 hands the
// choice back to the planner, 1 disables k-splitting, and 2..BM_GEMM_SPLITS_MAX
// forces that slice count. Counts past BM_GEMM_SPLITS_MAX are refused.
// Returns the override now in force.
uint32_t bm_gemm_splits_set(uint32_t splits);
uint32_t bm_gemm_splits_get(void);

// Whether a product runs on the direct kernel instead of a staged tile: every
// side at most BM_GEMM_SMALL_SIDE and a whole number of 8 by 8 matrices, in
// float32. Such a product is a few blocks of C, too few to fill the staged
// tile's grid, and small enough that reading A and B once per block of C costs
// less than leaving most of the GPU's cores idle.
int bm_gemm_small_applies(uint64_t m, uint64_t n, uint64_t k,
                          uint32_t element_bytes);

// One dispatch: the tile its threadgroups use, where their blocks sit in C,
// and the grid they run on.
typedef struct bm_gemm_pass {
    bm_gemm_tile tile;
    // First row and column of C the pass covers, and how many it covers.
    uint32_t row0;
    uint32_t col0;
    uint32_t rows;
    uint32_t cols;
    // Its block grid, tiles_m by tiles_n blocks of the tile's size.
    uint32_t tiles_m;
    uint32_t tiles_n;
    // Threadgroups in its 1-D grid, and threads in each.
    uint32_t groups;
    uint32_t threads;
} bm_gemm_pass;

// The dispatches that compute C = A B, in order, and the shape they read.
typedef struct bm_gemm_plan {
    bm_gemm_pass passes[BM_GEMM_PASS_MAX];
    uint32_t pass_count;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    // Nonzero when the last block row, block column or k step runs past the
    // matrix and takes the bounds-checked path.
    int edge_m;
    int edge_n;
    int edge_k;
    // Nonzero when bm_gemm_small_applies holds for this product: the direct
    // kernel runs it as one pass, one 8 by 8 block of C per simdgroup, and
    // passes[0]'s tile, tiles_m and tiles_n say nothing about the dispatch.
    int small;
    // Nonzero when the passes go into one concurrent set, as the encode mode
    // in force decides (bm_gemm_encode_mode_set). The passes write disjoint
    // parts of C, so none of them reads what another writes. Always 0 when
    // splits > 1, because the reduction dispatch must follow the partial sums.
    int concurrent;
    // Number of k-slices the plan divides k into (1 for no k-split; > 1 when
    // each pass writes float32 partial sums to a scratch buffer and a second
    // dispatch sums the slices into C).
    uint32_t splits;
} bm_gemm_plan;

// Bytes of float32 scratch memory plan needs for its split-K partial sums:
// 0 when plan is null or plan->splits <= 1, and
// splits * m * n * sizeof(float) otherwise.
size_t bm_gemm_scratch_bytes(const bm_gemm_plan *plan);

// Plans C (m by n) = A (m by k) B (k by n) with tile. The kernel indexes
// with 32-bit integers, so every matrix must hold fewer than 2^32 elements.
// A product the tile divides evenly takes one dispatch. One it does not either
// takes one dispatch over all of C, whose blocks past the edge work out rows
// and columns C does not have, or takes the blocks tile divides evenly and the
// last block column and row in dispatches of their own with tiles narrowed to
// what those cover: whichever the two costs less, by the rates docs/gpu-gemm.md
// records.
// Returns BM_OK, or BM_ERR_ARG for a null argument, a zero dimension, a
// matrix too large or a tile bm_gemm_tile_check refuses.
bm_status bm_gemm_plan_make(uint64_t m, uint64_t n, uint64_t k,
                            const bm_gemm_tile *tile, uint32_t element_bytes,
                            bm_gemm_plan *plan);

// Plans all of C in one dispatch of tile, bounds-checked, for a caller that
// covers C itself: a row range whose size changes every call cannot be cut
// into whole blocks. Returns what bm_gemm_plan_make returns.
bm_status bm_gemm_plan_cover(uint64_t m, uint64_t n, uint64_t k,
                             const bm_gemm_tile *tile, uint32_t element_bytes,
                             bm_gemm_plan *plan);

// The first row and column of C that threadgroup group of pass computes: the
// same arithmetic as the kernel. pass must be below plan->pass_count and group
// below plan->passes[pass].groups.
void bm_gemm_block_of(const bm_gemm_plan *plan, uint32_t pass, uint32_t group,
                      uint32_t *row, uint32_t *col);

#ifdef __cplusplus
}
#endif

#endif
