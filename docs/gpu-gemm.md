# GPU GEMM

Our own matrix multiply, C = A B for dense row-major float32 or float16
matrices, written in Metal Shading Language with the public `simdgroup_matrix`
8 by 8 operations and compiled at run time. `bm apple` times it beside
`MPSMatrixMultiplication` and MPSGraph at the same sizes, from the same inputs,
with the same checks:

```
bm apple gemm.ours.f32 gemm.mps.f32 gemm.graph0.f32
bm apple gemm.ours.f16 --size 4097x4097x4097 --reps 50
```

The code is `src/gemm_plan.c` (tiles, grid, which block each threadgroup
computes; tested without a GPU in `tests/test_gemm.c`), `src/gpu_gemm.m` (the
kernel and its dispatch) and `tools/bm/apple_ours.m` (the `bm apple` cases).

## Kernel structure

One to three dispatches per product, each a 1-D grid of threadgroups, one
threadgroup per bm by bn block of C.

- **Staging.** Each threadgroup steps through k bk at a time. Every thread
  loads its share of the bm by bk block of A and the bk by bn block of B as
  4-element vectors into registers, then stores them to threadgroup memory.
  A float16 tile pads its staged rows to 8 halfs, whose 16 bytes are one
  vector: a row of A and a row of B then stage as a single 16-byte access
  instead of two of 8. That needs every row it loads to start on 16 bytes,
  which the products' own k and n decide, and it needs the product to be
  worth more than a dispatch: the wider rows leave a threadgroup 16 percent
  larger, so `bm_gemm_choose` asks for them only where k and n are both
  multiples of 8 and the product is past `BM_GEMM_TINY_FLOPS`, and every
  other product keeps 4.
  With two stages the loads for the next step are issued before the current
  step is multiplied and land in the other buffer, so one barrier per step
  separates them; with one stage they share a buffer and take two barriers.
- **Multiply.** The block's simdgroups form an sg_m by sg_n grid; each owns a
  (bm / sg_m) by (bn / sg_n) part of C as 8 by 8 `simdgroup_float8x8` sums.
  Per 8 of k it loads its 8 by 8 slices of A from threadgroup memory with
  `simdgroup_load`, then each slice of B just before the
  `simdgroup_multiply_accumulate` calls that use it. float16 inputs load as
  `simdgroup_half8x8` and accumulate into the float32 sums. The host writes
  these statements for the tile, one named variable per sum, as `#define`
  lines ahead of the kernel's source (see the cliff below).
- **Edges.** A product the tile does not divide evenly has two ways to cover
  its last block row and column, and the plan takes the cheaper one:
  - **Folded**: one dispatch over all of C, whose blocks past the edge run the
    bounds-checked load that fills the missing elements with 0, decided per
    threadgroup per step, and store only the rows and columns inside C. A and
    B then stream once, and the blocks past the edge multiply up to a tile of
    rows and columns that C does not have.
  - **Part passes**: the blocks the tile divides evenly go in one dispatch,
    then the last block column and the last block row in two more, each with a
    tile narrowed to what it covers (the part rounded up to the next 8 by 8
    matrix, one simdgroup across it), so a column one element wide multiplies
    8 elements wide. Those two read A and B a second time, but do no
    arithmetic for rows and columns C does not have.

  `bm_gemm_plan_make` compares the two with measured rates: the padding costs
  `2 k (padded area - m n)` flops at 6.4 TFLOPS in float32 and 7.2 in float16,
  and a second read costs `element_bytes (m k + k n)` bytes at 247 GB/s plus a
  dispatch each. A part wider than half the tile keeps the tile in either
  case. Every staged row stays 4-element aligned, and a device
  load is a `packed_float4` or a `packed_half4` rather than a `float4` or a
  `half4`: a packed vector needs only its element's alignment, 4 bytes or 2, so
  a row that starts at an odd number of elements still loads as vectors and odd
  row lengths need no padded copy.
- **Store.** A whole 8 by 8 float32 sum inside C goes straight to device
  memory with `simdgroup_store`; one cut by an edge goes through 64 floats of
  threadgroup memory per simdgroup and is written element by element with a
  bounds check. A float16 threadgroup instead keeps its block of C in
  threadgroup memory, one row of a float buffer per row of the block, writes
  each sum there with `simdgroup_store` after the k loop, and then writes the
  block out with every thread: 8 halves a thread, so 8 threads fill a 128-byte
  line of the 64 by 64 block with one 16-byte store each. Half the block is
  kept and written at a time when the tile is 16 or more deep, which leaves
  room for as many threadgroups per core as the staged blocks alone do; a
  shallower tile writes it in one go. A row that runs past m or n, or a row
  of C that is not a whole number of 8-element groups, takes an element-by-
  element pass that checks both.
- **Order.** Threadgroups take blocks in bands of `swizzle` block rows,
  column by column inside a band (`bm_gemm_block_of` mirrors the kernel's
  arithmetic and the tests require every block of C covered once).

Hand-written machine code is not used. The places it could help are named
under "Gap to peak".

## How it is checked

Every `gemm.ours.*` result passes two checks or exits 1:

- **Bound.** The same 256 sampled entries as `gemm.mps.*`, against a double
  reference, inside the float32-accumulation bound
  `k * 2^-24 * sum|ab| + u_out * |ref|`, in both precisions. MPS float16 is
  allowed to fall back to the float16-accumulation bound; ours is not.
- **Exact.** Before timing, one run on inputs of -1, 0 and 1, with C first
  filled with NaN. Every product and partial sum is an integer the float type
  holds exactly, so every element of C must equal the CPU's integer product
  bit for bit, and an element no threadgroup writes fails. It runs when
  m * n * k is at most 2^26 and, in float16, k is at most 2048, which covers
  every element of the small and odd shapes `gemm_hw` runs (64³, 128³, 256³,
  33x65x17, 100x7x129 and 5x300x77) and skips 1000³, which the bound covers
  and the CPU could not recompute element by element in reasonable time.

`gemm_hw` also holds each of those results to what makes the comparison with
MPS fair: `bound=acc_f32` in both precisions, and `median_ns` equal to
`gpu_median_ns`, which only holds while our GEMM is timed from GPU timestamps
rather than from the caller's side. Its shapes include 1000³, whose grid is
large enough for a race between simdgroups to show, and 5x300x77, the only one
that takes the tile chosen for m at most 8.

## Tile choice and the measurements behind it

Tiles were chosen with a scratch harness that times one tile at a time: 5
command buffers of our kernel back to back, then 5 of
`MPSMatrixMultiplication`, waiting between the two batches, and per-product
time from the difference of the first and last GPUEndTime of each batch, so
both are measured with the GPU kept busy and at the same P-state. (Committing
both batches at once let the two libraries' buffers overlap on the GPU, since
they share no written buffer, and made every pair read the same time.) Three
pairs per tile; MPS read 6.90 to 6.91 TFLOPS at 4096³ float32 in every pair.

**The 32 by 32 cliff.** The first tile, 64x64x16 with 2x2 simdgroups each
owning 32 by 32 of C (16 float32 sums), ran 0.63 TFLOPS at 1024³, a tenth of
MPS. Removing the next-step loads left it at 3.3 ms; keeping only 2 of the 16
multiply-adds per step dropped it to 0.36 ms; giving each simdgroup 16 by 16
(4 sums) gave 5.3 TFLOPS. Forced unrolling changed nothing. The cause was the
array the sums were kept in: the same kernel with one named variable per sum,
everything else equal, ran 4096³ at 6.74 to 6.79 TFLOPS against 0.76 for the
array (the spill itself is inferred; no register count is visible without the
offline compiler). The host now writes the named sums for each tile.

float32, 4096³, TFLOPS, MPS 6.90 to 6.91 in every pair (bm x bn x bk,
simdgroups, each one's part of C):

| kernel | tile | simdgroups | part | TFLOPS |
|---|---|---|---|---|
| named sums, B just in time | 64x64x16, swizzle 4 or 8 | 2x2 | 32x32 | 6.79 |
| named sums, B just in time | 64x64x16 | 2x2 | 32x32 | 6.79 |
| named sums, all of A then B, or all of B first | 64x64x16 | 2x2 | 32x32 | 6.74 to 6.76 |
| named sums, B just in time | 64x64x16, pad 0 | 2x2 | 32x32 | 6.77 |
| named sums, B just in time | 64x64x8 | 2x2 | 32x32 | 6.68 |
| named sums, B just in time | 64x64x16, 1 stage | 2x2 | 32x32 | 6.67 |
| named sums, B just in time | 128x64x16 | 4x2 | 32x32 | 6.55 to 6.58 |
| named sums, B just in time | 64x64x16, pad 8 | 2x2 | 32x32 | 6.51 |
| named sums | 64x64x16 | 4x2 | 16x32 | 6.46 |
| named sums, B just in time | 64x64x32, 1 stage | 2x2 | 32x32 | 6.10 |
| named sums, B just in time | 128x128x16, 1 stage | 4x4 | 32x32 | 5.76 to 5.78 |
| B read from device memory, not staged | 64x64x16 | 4x2 | 16x32 | 4.99 |
| B read from device memory, not staged | 64x32x16 | 4x1 | 16x32 | 5.18 |
| array | 64x64x16 | 4x2 | 16x32 | 6.49 to 6.53 |
| array | 64x64x16 | 2x4 | 32x16 | 6.48 |
| array | 64x64x8 | 4x2 | 16x32 | 6.02 |
| array | 64x64x32, 1 stage | 4x2 | 16x32 | 6.00 |
| array | 32x64x16 | 2x4 | 16x16 | 5.63 |
| array | 128x128x16, 1 stage | 8x4 | 16x32 | 5.57 |
| array | 128x64x16 | 4x4 | 32x16 | 5.45 |
| array | 128x64x16 | 8x2 | 16x32 | 5.41 |
| array | 64x128x16 | 4x4 | 16x32 | 5.38 to 5.42 |
| array | 64x64x32, pad 0, 2 stages (32 KiB) | 4x2 | 16x32 | 5.14 |
| array | 64x64x16 | 4x4 | 16x16 | 4.61 |
| array | 64x64x16 | 2x2 | 32x32 | 0.76 |

On the array kernel's 64x64x16 4x2, swizzle 1, 4, 8 and 16 read 6.52, 6.50,
6.49 and 6.40; pad 0, 4 and 8 read 6.49, 6.49 and 6.51; one stage 6.43;
aligned `float4` loads in place of packed ones 6.53 (not kept). With named
sums, 4097³ ran 6.29 TFLOPS against 6.12 for the array kernel (MPS 6.45),
and float16 4096³ 7.37 against 7.02 (MPS 7.58).

**Later changes, measured the same way.** The staging path now forms each
thread's addresses once instead of once per k step, and a float16 sum that sits
whole inside C is written eight bytes at a time. Both were timed with the
scratch harness, three or five pairs each, MPS in the same loop:

| change | shape | ours | MPS | before |
|---|---|---|---|---|
| hoisted staging addresses | 4096³ f32 | 6.81 TFLOPS | 6.89 | 6.75 |
| hoisted staging addresses | 4096³ f16 | 7.51 TFLOPS | 7.57 | 7.40 |
| hoisted staging addresses | 4097³ f32 | 6.07 to 6.11 | 6.38 | 6.21 |

The tiles were swept again on the same harness and the chosen one still wins:
at 4096³ float32, pad 0 read 6.62 to 6.72, 64x64x32 with pad 0 (the 32 KiB
tile, half the barriers) 4.27, 64x128x16 with 2x4 simdgroups 6.09 to 6.19, and
64x64x8 with pad 0 6.62. The array table above and this one share no session,
so compare each against MPS in its own row.

Skinny products are bandwidth-bound: a 64 by 64 block of a 1-row A leaves 63
of 64 rows idle and only 64 threadgroups for 20 cores. Per-product
microseconds with the array kernel, ours against MPS in the same loop:

| shape | precision | tile | ours | MPS |
|---|---|---|---|---|
| 1x4096x4096 | f32 | 8x32x32, 1x4 | 281 | 291 |
| 8x4096x4096 | f32 | 8x32x32, 1x4 | 284 | 311 |
| 1x4096x4096 | f16 | 8x32x32, 1x4 | 137 | 142 |
| 8x4096x4096 | f16 | 8x32x32, 1x4 | 141 | 192 |
| 4096x3x4096 | f32 | 16x8x64, 2x1 | 309 | 265 |
| 4096x3x4096 | f32 | 8x8x64, 1x1 | 357 | 267 |
| 4096x3x4096 | f16 | 8x8x64, 1x1 | 153 | 137 |
| 4096x3x4096 | f16 | 16x8x64, 2x1 | 176 | 136 |
| 4096x4096x17 | f32 | 64x64x16, 4x2 | 290 | 287 |
| 4096x4096x17 | f32 | 32x32x8, 2x2 | 355 | 299 |
| 4096x4096x17 | f16 | 64x64x8, 2x2 | 247 | 171 |
| 4096x4096x17 | f16 | 64x64x16, 2x2 | 332 | 192 |

`bm_gemm_choose` takes, in order: m at most 8, 8x32x32 with 1x4; n at most 8,
16x8x64 2x1 in float32 and 8x8x64 1x1 in float16; at most 40 million flops,
the finest block below; float16 with k at most 32, 64x64x8 2x2; m and n at
most 512, 32x32x32 2x2 in float16 with k past 256 and 32x32x16 2x2 otherwise;
otherwise 64x64x16 with 2x2. All use pad 4, swizzle 1 and two stages.

**The finest block for a product worth less than a dispatch's overhead.** Below
`BM_GEMM_TINY_FLOPS` (40 million flops, 5 microseconds at the float16 peak and
6 at the float32 one) a product spends its time in the prologue of each block
and in the grid, not in the multiply, so it takes the largest of 8, 16 and 32
that still gives `BM_GEMM_TINY_BLOCKS` (100, five to a core) blocks of C: one
8 by 8 sum per simdgroup at 8 and four at 16, both stepping 16 deep in two
stages, and at 32 a 16 by 32 part of C per simdgroup, two simdgroups a
threadgroup, stepping 8 deep in one stage. Only where the block the product would
otherwise take falls short of those 100: 640x640x20 in float16 already gives
100 blocks of 64 and keeps them, because the fine block read 6.5 percent
slower. Two blocks never give way: a float16 32 by 32 block stepping 32 deep
through a k past 256 (200x200x400 read 15.7 µs on it and 19.0 on 16 by 16
blocks), and a 32 by 32 block to a 16 by 16 one in either precision (300x200x9
float32 5.4 against 6.0, 160x160x48 float16 5.2 against 5.7); 8 by 8 still
wins against it. GPU microseconds per block size, one
round-robin run of every variant in one process, 21 to 40 samples a variant, on
an otherwise idle GPU, so the absolute times sit well above what `bm apple`
reads at the top P-state and only the column-to-column comparison holds:

| shape | 64x64 | 32x32 | 16x16 | 8x8 |
|---|---|---|---|---|
| 95x95x31 f16 | 34.8 | 21.8 (8 deep) | 21.3 (16 deep) | **15.2 to 17.6** |
| 33x65x17 f32 | — | 18.7 | 13.9 | **13.8** |
| 300x200x9 f16 | 9.8 | 6.3 | **6.1** | 7.4 |
| 513x513x17 f32 | 52.8 | **43.3** | 52.9 | — |

**Two simdgroups, an 8-deep step, one buffer, for a tiny product's 32 by 32
block.** A product this small multiplies too little for its arithmetic to be
what it spends, so the 32 by 32 block it takes pays for the read of its slices,
the barriers between the steps and the store. Halving the threadgroup frees a
core to hold several times as many of them, and halving the k step halves the
bytes each step waits for, at the cost of a second barrier. Interleaved
readings against the tile the plan took before, one shape and precision at a
time, every reading at the top power state (µs):

| shape | float32, before | after | float16, before | after |
|---|---|---|---|---|
| 513x513x17 | 11.08 | **10.75** | 10.62 | **9.50** |
| 513x513x33 | 13.00 | **12.17** | 12.25 | **11.08** |
| 550x550x20 | 11.75 | **11.38** | 11.62 | **10.62** |
| 700x500x40 | 14.88 | **13.62** | 14.38 | **13.25** |

Against MPS in the same process, in the order of the table, those four read
0.80, 0.85, 0.82 and 0.87 of MPS in float32 and 0.90, 0.88, 0.87 and 0.83 in
float16, from 0.82, 0.82, 0.80 and 0.80 and 0.82, 0.82, 0.80 and 0.79 in an
earlier hold. MPS's own time moved between the two holds (513x513x17 in
float32 read 9.04 us, then 8.58), which is why that row's ratio fell while
ours got 3 percent faster; the table above is the measure of the change. A pad of 8 read level with the pad of
4 and two stages level with one in float32 but 6 percent behind in float16. A
product whose block already fills the grid keeps it, so 640x640 and 600x600 are
untouched, as are the 8 and 16 by 16 blocks, which are not the block this
reaches: the change moves only the 32 by 32 block of a tiny product, and a shape
can take the 32 by 32 block of a product worth more than a dispatch only through
the coarse rule, which is a different tile.


In `bm apple`'s terms, alternating our binary with one built from the tree
before the change, two alternations, 25 samples a case, every sample at the
top GPU P-state: 95x95x31 float16 4.58 µs against 8.62 and 300x200x9 float16
5.71 against 8.12, the first within 8 percent of MPS's 4.25 and the second
level with its 5.42, and
513x513x17 float32 10.92 against 13.75. 33x65x17 float32 reads 4.54 against
5.12. What is left against MPS is 0.96 of it at 95x95x31, 0.88 at 33x65x17 and
0.82 at 513x513x17: at these sizes both libraries are inside a couple of
microseconds of the GPU's floor for one command buffer, which is where the
rest of the gap is.

**The float16 k step of 32.** The 32 by 32 block a product of at most 512 cubed
takes ran 16 k steps at 512 cubed, each staging its slice of A and B and
multiplying it with two barriers, and a block that short spends most of its
time in those steps. Stepping 32 halves them for the same loads. Interleaved
A/B of two Release binaries, three alternations, 25 samples a case, every
sample at the top P-state: in float16, 512 cubed reads 47.0 µs against 50.1,
500 cubed 53.0 against 55.6, and 512x512x2048 169.4 against 184.9, ahead of
MPS's 173.8. With a short k the deeper step loses: 64 cubed 6.2 against 5.4,
256x256x33 7.0 against 5.8, 512x512x40 11.4 against 9.6, and 256 cubed 2
percent. So float16 takes it from k of 257 up. In float32 the same step is 18
percent slower at 512 cubed (64.0 against 53.9 to 54.2) and 11 percent at 256,
so float32 keeps 16.

**16-byte staged loads in float16.** A float16 threadgroup used to stage its
rows of A and B as two 4-element vectors, 8 bytes each. Padded to 8 halfs, a
row stages as one 16-byte vector: half the load instructions and half the
stores to threadgroup memory for the same bytes. It is only safe where every
row it loads starts on 16 bytes, which is the products' own k for A and n for
B, and it is only worth it where the product is past a dispatch: the wider rows
make a threadgroup 16 percent larger, which is a team fewer on a core at the
small cubes. Interleaved against main's Release binary per shape in one hold,
the first rule (no floor on size) and the second, every reading at the top power
state, µs and ours over main:

| shape | before | after | ratio | with the floor |
|---|---|---|---|---|
| 64 cubed f16 | 4.88 | 5.12 | 1.051 | 4.71 (0.987) |
| 128 cubed f16 | 6.21 | 6.70 | 1.079 | 6.33 (1.013) |
| 256 cubed f16 | 12.12 | 12.12 | 1.000 | 12.08 (0.991) |
| 512 cubed f16 | 47.12 | 45.42 | 0.964 | 45.50 (0.968) |
| 1000 cubed f16 | 324.33 | 313.56 | 0.967 | 313.67 (0.967) |
| 1024 cubed f16 | 313.25 | 304.92 | 0.973 | — |
| 512x512x2048 f16 | 169.62 | 165.29 | 0.975 | — |
| 2048 cubed f16 | 2359.19 | 2319.12 | 0.983 | — |
| 512 cubed f32 | 54.21 | 54.25 | 1.001 | 54.25 (1.001) |
| 1000 cubed f32 | 345.92 | 346.06 | 1.000 | 345.71 (1.000) |

float32 is level because it already staged 16 bytes a vector. The 64 and 128
cubes cost 5 and 8 percent without the floor on size and read level with it,
which is why the rule has one. The shapes whose k or n is not a multiple of 8
compile the source they had: 700x500x40 f16 13.12 against 13.25, 300x200x9 5.65
against 5.75, 95x95x31 4.75 against 4.75. That leaves 1000 cubed at 0.91 of MPS,
up from 0.88. At the 7.91 TFLOPS peak the 2 GFLOP of a 1000 cubed product
take 253 µs of the 313.7 it reads, so about a fifth of the kernel is still not
multiply.

**The 32 by 32 block for small products.** A product of at most 512 cubed left
the 64 by 64 tile with too few blocks to fill the GPU's 20 cores: 16
threadgroups at 256 cubed, 64 at 512, against the 64 and 256 a 32 by 32 block
gives, and the arithmetic of a block that short is mostly the prologue that
fills its pipeline. GPU microseconds per product, ours against MPS in the same
loop, each call timed from its own command buffer's timestamps, 15 samples; the
GPU ran below its top power state in these runs, so compare the rows with each
other rather than the doc's table:

| shape | 64x64x16 | 32x32x16 | 64x64x16 | 32x32x16 |
|---|---|---|---|---|
|    | float32, ours | float32, ours | float16, ours | float16, ours |
| 256 cubed | 76.0 | 53.7 | 87.2 | 51.8 |
| 512 cubed | 275.1 | 247.2 | 269.5 | 232.3 |
| 1024 cubed | 575.9 | 623.2 | 541.3 | 418.5 |
| 2048 cubed | 2575.5 | 2973.4 | 2380.4 | 2652.9 |

MPS read 52.4 and 231.3 microseconds at 256 and 512 cubed in float32 and 41.3
and 191.3 in float16, so the smaller block is worth 30 percent at 256 cubed and
10 percent at 512, and loses 8 to 15 percent from 1024 cubed up, which is where
the 64 by 64 block has blocks enough to fill the grid either way. The head of
this doc's table was measured before the change and reads 0.66 at 256 cubed;
with it, `bm apple` reads 0.995 (12.56 against 12.50 microseconds) in float32
and 0.810 (12.25 against 9.92) in float16, and 0.938 and 0.825 at 512 cubed.

## A small product: a block of C a simdgroup

A staged tile is chosen for the blocks of C it can spread over the grid, and a
64 by 64 product is one block: the whole product then runs on one of the GPU's
twenty cores. So a product whose every side is at most
`BM_GEMM_SMALL_SIDE` (128) and a whole number of 8 by 8 matrices runs a direct
kernel instead (`bm_gemm_small_applies`): no staged blocks, no barrier, one 8 by
8 block of C per simdgroup, `BM_GEMM_SMALL_SIMDGROUPS` (4) simdgroups a
threadgroup, and each block's rows of A and columns of B loaded straight from
device memory. At 64 cubed that is 64 simdgroups over 16 threadgroups; at 128
cubed, 256 over 64.

It costs more traffic, because every block of C reads its own rows of A and
columns of B where a staged tile reads a block row or column of them once, and
that is why the side is bounded: a 256 cubed product would move 16 MB that way
against about 2 MB staged. Float16 keeps the staged tile, whose kernels are
built per element type.

Times are GPU time, in microseconds, from one round-robin run: every variant
runs one call in each turn, so a clock that drifts moves all of them together.
64 cubed, 31 samples each, one process:

| kernel | groups | 64³ | 128³ |
|---|---|---|---|
| MPSMatrixMultiplication | — | 19.33 | 12.67 |
| direct, 1 simdgroup a threadgroup | 64 | 17.71 | 12.21 |
| direct, 2 | 32 | 17.50 | 12.00 |
| direct, 4 (the one chosen) | 16 | 17.25 | 11.92 |
| direct, 8 | 8 | 18.12 | 11.88 |
| direct, 16 | 4 | 18.50 | 12.83 |

Which threadgroup width is best barely matters, 17.25 to 18.50 µs at 64 cubed,
five percent across the whole range; 4 is the choice for having no case at the
widths either side of it far behind. A variant that computed two blocks of C a
simdgroup, halving the loads of B, was 10% slower at both sizes and is not in
the tree.

In `bm apple`'s own terms, 100 samples a case and both sides in the top power
state: 5.17 µs at 64 cubed against MPS's 5.38, and 7.38 against 7.46 at 128
cubed, where the staged tile took 10.6 and 13.1. 256 cubed and 512 cubed keep
the staged tile and stay at 0.66 and 0.84 of MPS.

## Against MPS and MPSGraph

**Read the tables below for their shape, not their ratios.** They were taken
before the 32 by 32 block for small products, before the ragged edge moved into
the main pass and before the float16 store path, and three of those changes are
worth 20 to 40 percent on the rows they touch. A fresh run of the same shapes,
one shape and precision at a time with ours and MPS in one process, 25 samples
a case, gives MPS's time over ours as: float32 0.99 at 4096 cubed, 0.98 at
4096x4096x17, 0.98 at 1024 cubed, 0.97 at 2048 cubed, 0.97 at 512x512x2048,
0.96 at 4097 cubed, 0.95 at 1000 cubed, 0.93 at 512 cubed and 0.91 at 2049
cubed; float16 1.06 at 2049 cubed, 1.02 at 512x512x2048, 1.02 at 4097 cubed,
0.99 at 4096 cubed, 0.96 at 2048 cubed, 0.95 at 1024 cubed, 0.91 at 512 cubed,
0.88 at 1000 cubed and 0.85 at 256 cubed. The three shapes of one row or column,
1x4096x4096, 8x4096x4096 and 4096x3x4096, are the one place a ratio from a
single hold cannot be read: they are bandwidth-bound and short enough that the
GPU drops out of its top power state between calls, so both libraries' times
move by a factor of two to three between readings, in both directions. In one
such hold ours read 120.0 µs at 8x4096x4096 in float16 against MPS's 469 and in
the next 119.5 against 226.7.

One `bm apple` run of five alternating rounds (ours, MPS, MPSGraph at Level0
in rounds 1, 3 and 5; MPS, MPSGraph, ours in 2 and 4), every GEMM size it
times, default run policy, 08:14 to 08:18 UTC, load average 1.7 to 5.8. All
405 results passed their checks. Times are the median over the five rounds
of each pass's median; "MPS/ours" and "L0/ours" are the other library's
time over ours, so above 1 ours is faster. MPS is timed from GPU
timestamps, MPSGraph from the caller's side, so the Level0 column carries
one launch, about 100 µs. The same run on the earlier array kernel
(64x64x16 with 4x2 simdgroups in float32) gave 6.53 TFLOPS at 4096³ in
float32 and 7.02 in float16.

float32:

| size | ours | MPS | MPSGraph L0 | MPS/ours | L0/ours | ours TFLOPS | MPS TFLOPS |
|---|---|---|---|---|---|---|---|
| 64³ | 11.7 µs | 5.12 µs | 120 µs | 0.44 | 10.3 | 0.045 | 0.102 |
| 128³ | 14.3 µs | 7.21 µs | 121 µs | 0.50 | 8.48 | 0.293 | 0.582 |
| 256³ | 19.6 µs | 12.7 µs | 130 µs | 0.65 | 6.64 | 1.710 | 2.649 |
| 512³ | 60.6 µs | 50.9 µs | 171 µs | 0.84 | 2.82 | 4.428 | 5.276 |
| 1024³ | 341 µs | 330 µs | 455 µs | 0.97 | 1.34 | 6.295 | 6.500 |
| 2048³ | 2.59 ms | 2.52 ms | 2.74 ms | 0.97 | 1.06 | 6.625 | 6.823 |
| 4096³ | 20.3 ms | 19.9 ms | 20.1 ms | 0.983 | 0.994 | 6.786 | 6.903 |
| 1x4096x4096 | 261 µs | 262 µs | 422 µs | 1.00 | 1.61 | 0.128 | 0.128 |
| 8x4096x4096 | 250 µs | 284 µs | 440 µs | 1.14 | 1.76 | 1.074 | 0.946 |
| 4096x3x4096 | 275 µs | 249 µs | 408 µs | 0.90 | 1.48 | 0.365 | 0.405 |
| 4096x4096x17 | 275 µs | 270 µs | 437 µs | 0.98 | 1.59 | 2.075 | 2.116 |
| 1000³ | 344 µs | 328 µs | 489 µs | 0.96 | 1.42 | 5.818 | 6.090 |
| 4097³ | 22.0 ms | 20.9 ms | 21.5 ms | 0.948 | 0.975 | 6.239 | 6.582 |

float16:

| size | ours | MPS | MPSGraph L0 | MPS/ours | L0/ours | ours TFLOPS | MPS TFLOPS |
|---|---|---|---|---|---|---|---|
| 64³ | 11.2 µs | 4.54 µs | 110 µs | 0.41 | 9.82 | 0.047 | 0.115 |
| 128³ | 13.8 µs | 5.88 µs | 109 µs | 0.43 | 7.92 | 0.304 | 0.714 |
| 256³ | 19.1 µs | 9.92 µs | 118 µs | 0.52 | 6.16 | 1.758 | 3.384 |
| 512³ | 59.8 µs | 42.2 µs | 160 µs | 0.71 | 2.68 | 4.493 | 6.354 |
| 1024³ | 320 µs | 296 µs | 418 µs | 0.93 | 1.31 | 6.713 | 7.250 |
| 2048³ | 2.40 ms | 2.27 ms | 2.49 ms | 0.94 | 1.04 | 7.149 | 7.573 |
| 4096³ | 18.7 ms | 18.1 ms | 18.3 ms | 0.971 | 0.982 | 7.367 | 7.590 |
| 1x4096x4096 | 129 µs | 135 µs | 290 µs | 1.05 | 2.25 | 0.261 | 0.248 |
| 8x4096x4096 | 129 µs | 165 µs | 318 µs | 1.28 | 2.47 | 2.081 | 1.625 |
| 4096x3x4096 | 132 µs | 131 µs | 278 µs | 0.99 | 2.10 | 0.761 | 0.767 |
| 4096x4096x17 | 242 µs | 158 µs | 326 µs | 0.66 | 1.35 | 2.361 | 3.606 |
| 1000³ | 326 µs | 286 µs | 441 µs | 0.88 | 1.36 | 6.144 | 6.996 |
| 4097³ | 19.4 ms | 19.1 ms | 23.6 ms | 0.986 | 1.22 | 7.086 | 7.188 |

Rows below 1024³, 1000³ and the skinny shapes ran with the GPU below its top
P-state in some passes — for 1000³, in three of the five (the JSON holds each
pass's residency) — so their ratios carry the governor's noise. Every row from
1024³ up ran at the top state in all five passes or in all but one. MPS is
Apple's best GPU GEMM here: ours is within 2% of it at 4096³ in float32, 3% in
float16 and 1.4% at 4097³ in float16, 5% behind at 4097³ in float32, ahead at
8 rows, level at 1 row, and well behind below 512³, where one dispatch of ours
costs about 11 µs against MPS's 5.

Against MPSGraph at Level0, which keeps the matmul on the GPU, ours is ahead
at float16 4097³ (1.22) and behind at 4096³ (0.994 in float32, 0.982 in
float16) and float32 4097³ (0.975). At 2048³ the two are level rather than
ahead: the Level0 column is timed from the caller's side and so carries one
launch of about 100 µs, which is more than the whole gap between them there,
0.15 ms in float32 and 0.08 ms in float16. That is a tie within the difference
between the two timing methods, not a win.

**After the part blocks, the smaller tile and the float16 block of C.** The
rows below are five `bm apple` sweeps of ours and MPS at 25 samples a case, the
case order alternating, ours and MPS in one process so that both sides are
timed in the same conditions, every row at its top P-state in the runs the
median comes from. **A ratio built from a run of MPS and a run of ours is not a
comparison**: MPS's own time moved by up to a factor of four between sessions at
the small sizes in this work. The comparison that holds across sessions is the
ours-against-ours one further down.

| size | precision | ours | MPS | MPS/ours | ours TFLOPS | MPS TFLOPS |
|---|---|---|---|---|---|---|
| 256³ | float32 | 12.29 µs | 12.54 µs | 1.020 | 2.731 | 2.675 |
| 512³ | float32 | 53.83 µs | 50.79 µs | 0.944 | 4.986 | 5.285 |
| 1024³ | float32 | 338.7 µs | 330.5 µs | 0.976 | 6.342 | 6.500 |
| 2048³ | float32 | 2.669 ms | 2.631 ms | 0.986 | 6.438 | 6.532 |
| 4096³ | float32 | 20.15 ms | 19.93 ms | 0.989 | 6.821 | 6.897 |
| 4097³ | float32 | 21.89 ms | 20.91 ms | 0.955 | 6.282 | 6.578 |
| 4096x4096x17 | float32 | 282.6 µs | 278.0 µs | 0.983 | 2.019 | 2.052 |
| 256³ | float16 | 11.77 µs | 9.88 µs | 0.839 | 2.851 | 3.395 |
| 512³ | float16 | 49.96 µs | 42.21 µs | 0.845 | 5.373 | 6.359 |
| 1024³ | float16 | 313.3 µs | 295.9 µs | 0.945 | 6.854 | 7.258 |
| 2048³ | float16 | 2.359 ms | 2.269 ms | 0.962 | 7.282 | 7.569 |
| 4096³ | float16 | 18.34 ms | 18.10 ms | 0.987 | 7.494 | 7.594 |
| 4097³ | float16 | 18.87 ms | 19.09 ms | 1.012 | 7.290 | 7.206 |
| 4096x4096x17 | float16 | 162.5 µs | 158.1 µs | 0.973 | 3.513 | 3.609 |

**Ours against ours, one process at a time, alternating binaries.** The
comparison that needs no second library: main's binary and this one, main, ours,
main, ours at each shape, 30 samples a case, every `median_ns` from GPU
timestamps, so a drifting clock moves both sides together. The kernel this doc
describes is the only difference between the binaries for these shapes, and a
product with no part blocks now compiles the very same Metal source main
compiles (the row and column a pass starts at are behind `GEMM_SHIFT`, which is
0 unless a pass starts off the origin).

| size | precision | main | this branch | ours/main |
|---|---|---|---|---|
| 64³ | float32 | 4.82 µs | 5.02 µs | 1.041 |
| 64³ | float16 | 14.19 µs | 6.54 µs | 0.461 |
| 128³ | float32 | 7.45 µs | 7.31 µs | 0.982 |
| 128³ | float16 | 17.06 µs | 8.38 µs | 0.491 |
| 256³ | float32 | 19.68 µs | 12.48 µs | 0.634 |
| 256³ | float16 | 22.02 µs | 12.43 µs | 0.564 |
| 512³ | float32 | 60.64 µs | 54.33 µs | 0.896 |
| 512³ | float16 | 59.31 µs | 51.42 µs | 0.867 |
| 1000³ | float32 | 345.8 µs | 346.4 µs | 1.002 |
| 1000³ | float16 | 326.3 µs | 326.6 µs | 1.001 |
| 1024³ | float32 | 338.5 µs | 338.3 µs | 0.999 |
| 1024³ | float16 | 317.3 µs | 317.2 µs | 1.000 |
| 2048³ | float32 | 2.578 ms | 2.578 ms | 1.000 |
| 2048³ | float16 | 2.376 ms | 2.377 ms | 1.000 |
| 4096³ | float32 | 20.14 ms | 20.14 ms | 1.000 |
| 4096³ | float16 | 18.45 ms | 18.45 ms | 1.000 |
| 4097³ | float32 | 21.91 ms | 21.86 ms | 0.998 |
| 4097³ | float16 | 19.24 ms | 18.95 ms | 0.985 |
| 4096x4096x17 | float32 | 267.1 µs | 269.5 µs | 1.009 |
| 4096x4096x17 | float16 | 235.8 µs | 235.7 µs | 0.999 |
| 8x4096x4096 | float32 | 247.5 µs | 241.3 µs | 0.975 |
| 8x4096x4096 | float16 | 122.6 µs | 126.8 µs | 1.034 |

Two alternations of 30 samples each, except the four rows re-timed with six
alternations of 60 samples: 64³ float32 read 1.025 there, 64³ float16 0.461,
8x4096x4096 float16 0.999. The bands on this machine are wide at these sizes —
64 cubed float16 read 1.089 with two alternations and 0.461 with six, both at
the top P-state — so a row inside 5 percent of 1.000 is level, and the only
rows that are not are the two small cubes the 32 by 32 block made faster and the
64 cubed float32 pair, where the direct kernel differs by 114 ns that nothing in
its source explains.

**Tried, measured, not kept.** Both candidates below were built, run and
reverted; the code is not in the tree. They were timed as an interleaved A/B of
two Release binaries in one hold, main and the candidate alternating per shape,
every sample at the top GPU P-state (load 2 to 4, 25 samples a case, three
alternations).

- **Cutting k across threadgroups** (float32 partial products and a reduction
  pass, one threadgroup per block per slice, so 256³ runs 128 threadgroups and
  512³ 512 instead of 64 and 256). It is 1.0 to 1.5 µs slower at 256³ and about
  5 µs slower at 512³, in both precisions: with two slices ours reads 14.1 µs
  against main's 12.6 at 256³ float32 and 13.0 against 11.9 in float16, and the
  main pass itself is no faster with half the k per threadgroup, which is what
  the extra dispatch and the partial products then cost. The grid is not the
  limit at these sizes.
- **A pad of 8 elements instead of 4 for float16 tiles**, so a staged row is a
  multiple of 16 bytes and a `simdgroup_half8x8` load starts on one. 11.75 to
  11.9 µs against main's 11.6 to 11.9 at 256 cubed, 49.9 against 50.0 to 50.1 at
  512, i.e. level. Whatever the float16 gap is, it is not the alignment of the
  staged rows.

### Where a float16 cube of 256 or 512 spends its time

Each phase was switched off in a scratch build, one reading per variant,
interleaved with the whole kernel and repeated, 15 samples a reading, at the
tile the plan chooses (32 by 32 by 16 with 2 by 2 simdgroups at 256³, 32 by 32
by 32 at 512³, both 2 by 2), in µs:

| what runs | 256³ | 512³ |
|---|---|---|
| barriers, prologue, dispatch only | 2.46 | 3.30 |
| the loads of A and B from device added | 4.17 | 8.0 |
| the store of C added (a zero block) | 8.29 | 16.2 |
| the multiply added (the whole kernel) | 11.7 | 46.6 |
| MPS at the same shape | 9.8 | 42.0 |

By difference, at 256³ the loads cost 1.7 µs, the store 4.1 and the multiply
3.4; at 512³ 4.7, 8.2 and 30.4. Redirecting both load addresses to
one cached element, which leaves every other instruction as it was, reads 10.0
µs at 256³ and 41.4 at 512³, so streaming A and B rather than re-reading a
cached element is worth about a seventh of the kernel at 256³ and a ninth at
512³. The store grows with C, not with k: four times the blocks at 512³ cost
twice the time. At 256³ it is 35 percent of the kernel, the largest single
part.

Where that store lands does not matter. Sending every threadgroup's block of C
to the same 2 KB instead of where it belongs, which keeps the detour through
threadgroup memory and the 16-byte stores and only changes where they land,
reads 11.83 against 11.79 µs at 256³ and 46.1 against 46.5 at 512³: level. So
the cost sits in the detour through threadgroup memory and the conversion, not
in scattering rows across device memory. A float32 sum cannot become a half
without passing through memory, because `simdgroup_matrix` exposes no element
to convert in place, so a float16 output pays for a block of threadgroup memory
and a barrier that a kernel accumulating in half would not. Our check holds our
kernel to float32 sums and allows MPS the float16-accumulation bound (see "How
it is checked"); whether MPS accumulates in half at these sizes is not known.

The multiply has no room at these sizes. At the 7.91 TFLOPS the FMA peak
measures, 33.5 MFLOP take 4.2 µs and 268 MFLOP 33.9; the multiply adds only
3.4 and 30.4, because it overlaps the loads of the next step.

**Tiles tried for it, none kept** (interleaved with the plan's own tile in the
same hold, three rounds, µs at 256³ and 512³ float16):

| tile | 256³ | 512³ |
|---|---|---|
| 32x32x16, 2 by 2 (the plan's) | 11.6 to 11.9 | — |
| 32x32x32, 2 by 2 | 11.6 to 11.8 | 46.7 to 46.9 |
| 32x32x16, 2 by 2, one stage | 11.7 to 11.9 | — |
| 32x16x16, 2 by 1 | 11.5 to 11.6 | — |
| 32x32x16, 2 by 1 | 13.5 | 52.9 |
| 32x32x16, 1 by 2 (8 sums a simdgroup) | 13.2 to 13.4 | — |
| 32x16x32, 2 by 1 | — | 48.8 |
| 64x64x16, 2 by 2 (16 sums a simdgroup) | 15.5 | — |

Fewer, larger threadgroups lose at 256³ however the sums are spread over them:
16 threadgroups at 64 by 64 against 20 cores is a wave that leaves four idle.
The plan's tile and 32 by 16 by 16 are level, and nothing read under 11.5 µs.
With the tile, the multiply and the store's destination ruled out, the lever
this left at 256³ and 512³ was the float32-to-half detour itself. Removing that
detour rather than reasoning about it finds it costs nothing (below), which
leaves the k loop.

A word on measuring these: one hold read every alternative tile at 42 to 133
µs where the same tile reads 11.6 on its own, with MPS unmoved in the same
process. The same tiles read correctly in the next hold, so a shape read four
times its own time in a sweep is most likely another process on the GPU, not
the tile.

### What the store of C costs, and the floor under a dispatch

The phase table above reads the store of C as the largest single part of 256³,
4.1 of 11.7 µs. Taking the epilogue out of the whole kernel instead, leaving the
addressing, the loads, the multiply and the barriers as they are, does not
reproduce that: the guard `if (group == 0xffffffu)` around the store macro keeps
the sums live, so the k loop cannot be dropped, and the difference between the
two builds is the epilogue alone. Interleaved, three rounds a build, medians,
every reading at the top power state, µs:

| shape | whole kernel | epilogue never runs | the epilogue |
|---|---|---|---|
| 256³ float16 | 11.98 | 12.21 | 0 to -0.2, inside the spread |
| 256³ float32 | 12.81 | 12.14 | 0.68 |
| 1000³ float16 | 324.50 | 324.35 | 0.15 |
| 4096x4096x17 float16 | 170.50 | 163.50 | 7.0, 4 percent |
| 2049³ float32 | 2889.44 | 2851.25 | 38.2, 1.3 percent |

The store is what it is worth only where C is the traffic, which is the one
short-k shape: 32 MiB of C against 0.3 MiB of A and B. At 256³ it is inside the
spread, and a float16 threadgroup's detour through threadgroup memory and its
conversion are not where the 0.84 of MPS sits. The earlier table's store row
stored a block of zeros, which leaves the multiply with nothing to feed, so the
4.1 µs it attributes to the store is a kernel without the multiply's overlap in
it.

An empty kernel of the same grid, same threads, same threadgroup memory, from
the same builds, measures what a dispatch costs before any arithmetic, µs:

| shape | threadgroups | empty | whole | floor |
|---|---|---|---|---|
| 256³ | 64 | 3.23 | 12.00 | 27 percent |
| 95x95x31 float16 | 144 | 3.44 | 4.63 | 74 percent |
| 513x513x17 float16 | 289 | 3.96 | 9.63 | 41 percent |
| 700x500x40 float16 | 352 | 4.04 | 13.33 | 30 percent |
| 1000³ | 256 | 3.71 | 324.31 | 1 percent |

Three microseconds of that is there at 64 threadgroups and 0.9 µs more at 352,
so the floor is a constant per dispatch with a small grid-ramp term, not the
threadgroup memory or the pipeline. It is 30 to 41 percent of the four worst
shapes' time. At 513x513x17 MPS reads 8.2 to 8.6 µs; if it pays the same
constant, its kernel does 4.4 µs of work against our 5.7.

**Three ways to that gap, all measured and rejected.** A float16 sum can be
rounded to half in the thread's own two registers, because
`simdgroup_matrix::thread_elements()` returns the slot the thread holds, and
stored straight to C with `simdgroup_store`: level at 256³, 512³ and 1000³
float16 (main 12.17, 47.04 and 324.37 µs against 12.25, 47.23 and 322.80), 2.7
percent faster at 700x500x40 float16 (13.25 against 12.90), and 22 percent slower at 4096x4096x17
float16 (162.4 against 198.3) and 7 percent at 300x200x9. Scattering a block's
rows across device memory costs more than the detour saves wherever the block's
rows are long. Halving the threadgroup block of C whenever holding the whole of
it is more memory than the staged slices, which is every float16 tile at 32 by
32 by 8 and every 64 by 64 one, loses 1.3 to 2.6 percent at three of the four worst
shapes and 5 at 4096x4096x17, so the block of C is not what limits the
threadgroups in flight. And every tile at 256³, 512³, 1000³, 513x513x17 and 700x500x40 was
level or worse than the plan's, in both precisions, with the deeper k step at
1000³ 10 percent behind: 64 by 64 by 32 reads 356 µs against 323. A 64-wide
block costs the grid more than its wider rows of C win: at 513x513x17 it reads
12.25 to 18.19 µs against the 32 by 32 block's 9.54, on nine threadgroups a
side against 17.

**2049³ in float32 is its ragged edge, not its plan flags.** One dispatch over
all of C with the last block row and column padded reads 2842.8 µs against the
three passes' 2881.6, and 21871.6 against 21773.0 at 4097³, so the two
alternatives are 1.4 percent apart in opposite directions and neither is worth
a rule. 2049³ is 11.8 percent slower than 2048³ for 0.15 percent more work,
which is the padding it multiplies: 63 of the last block row's 64 rows of C do
not exist, and the same padding is in any block that covers the edge.

What is left is float16 at the small cubes and the last few percent of the big
ones. A float16 threadgroup now keeps its block of C in threadgroup memory once
the k loop ends and writes rows of it with 16-byte stores from every thread, so
a row of the 64 by 64 block leaves as the 128 bytes of one cache line; that took
4096x4096x17 from 0.66 to 0.973 of MPS, and the shape now writes its 32 MiB of
C at 207 GB/s against MPS's 212. 256³ and 512³ remain the furthest behind, 0.84
of MPS: 64 threadgroups at 256³ and 256 at 512³ against 20 cores is one wave and
a quarter, and neither a 64 by 64 block nor a wider band helps them.

## Gap to peak

Against the FMA peaks measured by `peak.f32` (7.85 TFLOPS) and `peak.f16`
(7.91 TFLOPS), from the `bm apple` run:

| case | TFLOPS | of peak |
|---|---|---|
| ours f32 4096³ | 6.79 | 0.86 |
| MPS f32 4096³ | 6.90 | 0.88 |
| ours f32 4097³ | 6.24 | 0.79 |
| MPS f32 4097³ | 6.58 | 0.84 |
| ours f16 4096³ | 7.37 | 0.93 |
| MPS f16 4096³ | 7.59 | 0.96 |

**Where 4097³ loses.** The same kernel and tile timed at nearby cubes,
three pairs each, beside MPS (a second, busier session than the table's,
so MPS read 6.76 at 4096³ there):

| size | what changes | ours TFLOPS | MPS TFLOPS |
|---|---|---|---|
| 4096 | 64 blocks a side, rows 16-byte aligned | 6.68 | 6.76 |
| 4160 | 65 blocks, no part blocks, aligned | 6.73 | 6.80 |
| 4104 | 65 blocks, the last 8 wide, aligned | 6.53 | 6.72 |
| 4100 | 65 blocks, the last 4 wide, aligned | 6.46 | 6.61 |
| 4097 | 65 blocks, the last 1 wide, rows unaligned | 6.19 | 6.36 |

A whole extra block row costs nothing per flop (4160). A nearly empty last
block row and column cost ours about 3 to 4% (4104, 4100): those blocks
run full 64 by 64 work for 4 or 8 useful rows. Rows that are not 16-byte
aligned cost about 4% more (4100 to 4097); MPS loses about the same there.
Why unaligned rows cost that much was not measured.

Giving the part blocks a tile of their own recovers most of the first of those:
ours reads 6.29 TFLOPS at 4097³ against MPS's 6.58 (0.956, from 6.19 and
0.948), and 7.25 against 7.22 in float16. The unaligned rows still cost both
sides, and the part blocks still read a block row of A for one column of C.

Why 4097 cubed keeps the part passes: folding it in adds 4.3 GFLOP of padding
(the 4160 by 4160 blocks of C the tile rounds it up to) against the 134 MB of
A and B the part passes read again, 666 µs against 543. At that size the
padding wins by a quarter of a percent, 21.83 ms folded against 21.81 with the
part passes, and 19.19 against 18.87 in float16. Below it the trade goes the
other way and the two extra dispatches help it: 2049 cubed is level, and
1100x900x700 reads 0.911 of the part passes' time folded, 33x65x17 0.36 and
5x300x77 0.39.

A guarded kernel that skips the 8 by 8 bands of C starting past the edge was
built and measured as an alternative to the plain fold: same inputs, same
routing, the guards behind a compile-time flag so a product the tile divides
evenly compiled the source the fast path was measured as. It costs 4 to 6
percent on every block of a product that has an edge, interior blocks
included, and about 2.5 times on the blocks past it, so it is not in the tree:
4097 cubed read 22.73 ms against that branch's own 21.82, 1000 cubed 440 µs
against 345.

**float16 4096x4096x17** was the weakest shape, 0.66 of MPS, and the store path
was the whole of it: eight and then twelve tiles tried under the old path stayed
between 0.59 and 0.68, while float32 at the same shape reached 1.02. With the
block of C in threadgroup memory the shape reads 0.973, and 32 MiB of C leaves
at 207 GB/s against MPS's 212, so what is left is close to the write bandwidth
of the machine. The tile choice moved with it: 32x32x16 for a float16 k of 32 or
less reads 267 µs against 64x64x8's 162 and 64x64x16's 189.

Two places hand-written machine code could help, both inferred: placing
the 16 float32 sums and their slices in registers by hand rather than
trusting the compiler not to spill them (it did spill them in an array),
and ordering the `simdgroup_load`s against the multiply-adds so
threadgroup memory reads overlap the arithmetic.
