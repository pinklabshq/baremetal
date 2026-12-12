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
  Which of a thread's vectors run past the edge of A or B is the same at every
  step. A pass whose last blocks run past C, on a tile of at least 64 by 64 and
  a k of at least 256, works that out once before the k loop (the
  `BM_GEMM_RAGGED` kernel): a vector whose own row of A or column of B lies
  inside the matrix takes the single access and only the vectors that really
  run past it count their elements. Every other pass keeps one answer per
  block, so a block on the edge counts the elements of all its vectors.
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
a product past 512 whose last block of 64 is a sliver — at most 10 blocks a side
and a last one 4 or 8 wide — and a k past 64, 32x64x16 2x2; a product past 512
whose last block of 64 is whole or half used and whose grid a side is at most 13
blocks deep in float16 and 12 in float32, or in float32 at most 10 blocks deep
with a last block 20 or more wide, 32x32x32 2x2 in float16 and 32x32x16 2x2 in
float32; otherwise 64x64x16 with 2x2. All use pad
4, swizzle 1 and two stages, and 8 where `bm_gemm_choose` widens the staged
rows.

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

**The block past 512.** The 32 by 32 block was kept below 512 because a 64 by
64 one gave the grid too few blocks for the GPU's 20 cores, and it was dropped
above it because a product that large reads A and B once per block of C rather
than once per block row. The side where that trade turns over is what this
sweep looks for: every side from 512 to 1024, both precisions, the plan's block
against 32 by 32, 64 by 32 and 32 by 64 blocks at the same depth, one Release
binary through `--tile` so every reading comes from one process, two readings a
shape interleaved, every reading at the top GPU P-state. The float16 rows use
8-element staged rows where k and n are multiples of 8, which is what the plan
builds there. Side, the blocks of 64 a side holds, the width of its last block,
microseconds on the plan's 64 by 64 by 16 block against the 32 by 32 block, and
the ratio (>1 means the finer block is faster):

| side | blocks | last block | 64x64x16 | 32x32x32 | ratio |
|---|---|---|---|---|---|
| 512 | 8 | 0 | 45.44 | 45.25 | 1.004 |
| 520 | 9 | 8 | 56.60 | 57.46 | 0.985 |
| 528 | 9 | 16 | 56.26 | 57.67 | 0.976 |
| 544 | 9 | 32 | 60.13 | 54.02 | **1.113** |
| 552 | 9 | 40 | 75.29 | 67.31 | **1.119** |
| 560 | 9 | 48 | 75.20 | 67.54 | **1.113** |
| 576 | 9 | 0 | 73.20 | 63.44 | **1.154** |
| 600 | 10 | 24 | 76.98 | 78.06 | 0.986 |
| 608 | 10 | 32 | 76.56 | 73.63 | **1.040** |
| 616 | 10 | 40 | 84.67 | 88.60 | 0.956 |
| 624 | 10 | 48 | 84.23 | 88.94 | 0.947 |
| 632 | 10 | 56 | 86.63 | 90.31 | 0.959 |
| 640 | 10 | 0 | 94.90 | 81.19 | **1.169** |
| 648 | 11 | 8 | 97.50 | 99.56 | 0.979 |
| 672 | 11 | 32 | 99.67 | 96.38 | **1.034** |
| 688 | 11 | 48 | 118.27 | 114.02 | **1.037** |
| 696 | 11 | 56 | 122.00 | 115.33 | **1.058** |
| 700 | 11 | 60 | 127.46 | 121.27 | **1.051** |
| 712 | 12 | 8 | 123.94 | 127.29 | 0.974 |
| 720 | 12 | 16 | 122.90 | 127.54 | 0.964 |
| 736 | 12 | 32 | 125.94 | 122.38 | **1.029** |
| 744 | 12 | 40 | 145.52 | 141.46 | **1.029** |
| 752 | 12 | 48 | 144.93 | 141.94 | **1.021** |
| 760 | 12 | 56 | 149.00 | 143.49 | **1.038** |
| 768 | 12 | 0 | 147.12 | 136.40 | **1.079** |
| 800 | 13 | 32 | 166.44 | 155.02 | **1.074** |
| 808 | 13 | 40 | 175.57 | 177.40 | 0.990 |
| 816 | 13 | 48 | 174.90 | 177.99 | 0.983 |
| 824 | 13 | 56 | 179.65 | 180.31 | 0.996 |
| 832 | 13 | 0 | 177.03 | 171.13 | **1.035** |
| 848 | 14 | 16 | 184.77 | 198.05 | 0.933 |
| 896 | 14 | 0 | 209.46 | 214.13 | 0.978 |
| 900 | 15 | 4 | 232.15 | 249.78 | 0.929 |
| 960 | 15 | 0 | 265.25 | 261.52 | 1.014 |
| 1000 | 16 | 40 | 308.03 | 320.98 | 0.960 |
| 1024 | 16 | 0 | 304.92 | 313.73 | 0.972 |

The same sweep in float32 against the 32 by 32 by 16 block:

| side | blocks | last block | 64x64x16 | 32x32x16 | ratio |
|---|---|---|---|---|---|
| 512 | 8 | 0 | 54.19 | 54.17 | 1.000 |
| 520 | 9 | 8 | 62.45 | 65.56 | 0.952 |
| 528 | 9 | 16 | 63.25 | 65.29 | 0.969 |
| 544 | 9 | 32 | 83.75 | 64.46 | **1.299** |
| 552 | 9 | 40 | 86.61 | 77.01 | **1.125** |
| 560 | 9 | 48 | 85.95 | 76.54 | **1.123** |
| 576 | 9 | 0 | 83.08 | 75.63 | **1.099** |
| 600 | 10 | 24 | 90.75 | 91.00 | 0.997 |
| 608 | 10 | 32 | 105.13 | 87.79 | **1.197** |
| 616 | 10 | 40 | 108.36 | 99.45 | **1.090** |
| 624 | 10 | 48 | 107.60 | 101.22 | **1.063** |
| 632 | 10 | 56 | 110.78 | 105.48 | **1.050** |
| 640 | 10 | 0 | 106.60 | 96.90 | **1.100** |
| 648 | 11 | 8 | 109.40 | 114.31 | 0.957 |
| 672 | 11 | 32 | 128.03 | 114.56 | **1.118** |
| 688 | 11 | 48 | 130.77 | 130.27 | 1.004 |
| 696 | 11 | 56 | 134.38 | 134.79 | 0.997 |
| 700 | 11 | 60 | 135.58 | 135.96 | 0.997 |
| 712 | 12 | 8 | 136.73 | 146.35 | 0.934 |
| 720 | 12 | 16 | 135.75 | 145.73 | 0.932 |
| 736 | 12 | 32 | 161.46 | 144.98 | **1.114** |
| 744 | 12 | 40 | 165.44 | 162.81 | **1.016** |
| 752 | 12 | 48 | 164.55 | 162.66 | **1.012** |
| 760 | 12 | 56 | 168.53 | 168.05 | 1.003 |
| 768 | 12 | 0 | 163.41 | 161.48 | **1.010** |
| 800 | 13 | 32 | 194.16 | 183.69 | **1.057** |
| 824 | 13 | 56 | 202.25 | 210.06 | 0.963 |
| 832 | 13 | 0 | 196.88 | 202.42 | 0.973 |
| 848 | 14 | 16 | 209.22 | 226.82 | 0.922 |
| 896 | 14 | 0 | 232.69 | 252.92 | 0.920 |
| 900 | 15 | 4 | 246.43 | 279.50 | 0.882 |
| 960 | 15 | 0 | 294.63 | 308.96 | 0.954 |
| 1000 | 16 | 40 | 340.55 | 372.00 | 0.915 |
| 1024 | 16 | 0 | 338.81 | 370.50 | 0.914 |

Two columns of those tables carry the whole result. A last block of 64 that is
whole or exactly half used reads faster on the finer block at every side where
the grid is small enough, in both precisions, and one that is less than half
used reads slower at every such side: 520, 528, 600, 648, 712, 720 and 848
read 0.3 to 7.8 percent slower, because a part tile narrowed to 8, 16 or 24
wide restreams A and B cheaply where the finer block's doubled grid does not
pay for itself. The grid has to be small for the finer block to win at all: 848
and above read level to 12 percent slower, which is where the coarse block's
blocks of C reach the machine's short waves. Between those, the wide last
blocks go either way with no cost model behind it — 616 to 632 and 808 to 824
read 1 to 5 percent slower on the finer block while 688 to 700 and 744 to 760
read 2 to 6 faster, at the same last-block width and one block of grid apart,
so those stay on the coarse block.

The rule `bm_gemm_choose` takes from that: past 512, with both sides in
float16 at most 13 blocks of 64 deep and in float32 at most 12, and each side's
last block of 64 whole or exactly half used, a product takes the 32 by 32 block
at the depth its precision wants. A grid of at most 9 blocks a side also takes
a wider last block, which is 544 to 576 wide: those read 11 to 15 percent faster
with it in float16 and 10 to 30 in float32. Float32 stops a block earlier
because its slices of A and B are twice the bytes, which its doubled grid reads:
832 cubed reads 3.5 percent faster on the finer block in float16 and 2.7 slower
in float32.

**Checked against a binary of the branch before it, alternating per shape.**
Both precisions, main then this one then this one then main at each shape, 100
samples a reading, one hold, every reading listed with its power state. The
sweep of blocks above reads the plan's block against the finer one in one
binary; this reads two binaries against each other, which is the only reading
that says a product did not get slower. Ratio is this branch over the other
binary, so below 1 is faster here.

| shape | float16 | float32 |
|---|---|---|
| 544 cubed | **0.900** | **0.769** |
| 560 cubed | **0.900** | **0.895** |
| 576 cubed | **0.869** | **0.915** |
| 608 cubed | **0.965** | **0.836** |
| 640 cubed | **0.857** | **0.909** |
| 672 cubed | **0.969** | **0.895** |
| 736 cubed | **0.972** | **0.898** |
| 768 cubed | **0.926** | **0.990** |
| 800 cubed | **0.933** | 1.001 |
| 832 cubed | **0.967** | 1.000 |
| 520 cubed | 1.002 | 1.001 |
| 528 cubed | 1.000 | 1.000 |
| 600 cubed | 0.999 | 0.999 |
| 720 cubed | 1.000 | 1.000 |
| 760 cubed | 1.000 | 0.999 |
| 900 cubed | 0.999 | 0.999 |
| 1000 cubed | 0.999 | 1.000 |
| 1024 cubed | 1.000 | 1.000 |
| 554x544x1947 | **0.793** | **0.818** |
| 554x547x1004 | **0.884** | **0.882** |
| 559x549x599 | **0.885** | **0.891** |
| 572x552x1269 | **0.887** | **0.902** |
| 572x576x161 | **0.964** | **0.886** |
| 576x571x109 | **0.966** | **0.880** |
| 640x567x1416 | **0.950** | **0.965** |
| 736x571x1029 | **0.895** | **0.926** |
| 768x563x1810 | **0.918** | **0.970** |

The ten shapes from 554 to 768 are a random sample of the sides and depths the
rule reaches, drawn from a fixed seed over sides 513 to 1100 and k of 40 to
2000; every one of them reads faster here, the widest by 21 percent. Shapes the
rule does not reach read the same kernel from both binaries and land within 1
percent of each other in the same hold: 64, 128, 256, 512, 513, 620x620x1000,
824, 872, 1100x900x700, 2048, 2049, 4096 cubed, 512x512x2048, 4096x4096x17,
513x513x17, 700x500x40, 95x95x31, 33x65x17 and 300x200x9, in both precisions.

**What it does for the gap.** MPS timed beside this branch's kernel in one
process, 200 samples a reading, two rounds, every reading at the top GPU
P-state. The two columns of ours are the two binaries' times from the
alternating hold above, each over that same MPS reading, so a row whose two
columns match is a shape the rule does not reach; MPS over ours, so above 1 is
ours faster:

| shape | float16 before | float16 now | float32 before | float32 now |
|---|---|---|---|---|
| 520 cubed | 0.85 | 0.84 | 0.90 | 0.90 |
| 528 cubed | 0.88 | 0.88 | 0.89 | 0.89 |
| 600 cubed | 0.90 | 0.90 | 0.93 | 0.93 |
| 700 cubed | 0.81 | 0.81 | 0.92 | 0.92 |
| 800 cubed | 0.88 | **0.95** | 0.86 | 0.86 |
| 900 cubed | 0.91 | 0.91 | 1.01 | 1.01 |
| 1000 cubed | 0.93 | 0.93 | 0.97 | 0.97 |

A row whose two columns agree to a hundredth is a shape the rule does not
reach, and there the two binaries compile the same kernel; the hundredth is
what an MPS reading from another hold moves by. 800 cubed is the only one of
the seven the rule reaches, and it closes 7 of the 12 points it was behind. The
rest keep a last block of 64 that is less than half used (520, 528, 600) or a
grid past 12 blocks a side (900, 1000), which the rule leaves alone.

**A short float16 k keeps the coarse block.** The sweep above is of cubes,
whose k is the side. In float16 the finer block steps through k 32 elements at
a time against the coarse block's 16, so a k that leaves its last step part used
pays for the whole of it, and over a few steps that is more than the grid wins.
Against main's binary, alternating per shape, 832x832x40 read 20.83 µs on the
finer block against 17.75, 736x768x40 17.92 against 16.46, 672x640x100 24.67
against 23.62 and 800x800x200 1.9 percent slower, and staging the finer block
16 deep instead read 832x832x40 7.5 percent and 736x768x40 2.0 percent slower,
so depth is not the cure. A k that is a multiple of 32 or longer than 256 pays
nothing for it: 640x640x64 reads 13.71 µs against 15.35, 832x563x96 23.75
against 27.71, 573x608x192 27.17 against 31.83, 545x570x290 43.29 against
46.62. So in float16 the finer block is taken only for such a k; float32 steps
16 deep on either block and takes it at every k past the tiny-product line,
568x576x64 reading 14.98 µs against 17.64.

**Measured and not taken.** The 32 by 32 block is not the only alternative the
sides just past 512 want. A 32 by 64 or 64 by 32 block reads 6 percent faster
at 520 cubed in float16 (53.19 and 54.65 against 56.60) and 6 to 7 in float32
(58.13 and 58.81 against 62.45), and 528 cubed reads 1.7 percent faster with
them in float16; but 536 cubed reads 10 to 12 percent slower with them in
float16, while 32 by 32 reads 7.4 percent faster there in float32 (68.69
against 74.00) and slower in float16. A rule on the sides from
513 to 543 would turn on 520 and lose at 536, so those sides keep the coarse
block and 520 cubed pays the 6 percent. A depth of 32 is what the float16 finer
block wants at the k measured: 11.13 against 11.98 on the 16-deep block at
544x544x64, 18.64 against 20.13 at 544x544x2000, and level at 544x544x300
(36.69 against 36.52), so the band takes it without the coarse branch's test on
k.

### A sliver of a last block, and what the block beside it is worth

The tables above take a side every 8 or every 4 and read its last block of 64
only at the widths those steps give. A side that is 4 or 8 elements past a block
boundary is the narrow end of the same question, and there the coarse block
leaves a part pass 8 wide, whose restream of A and B is a fraction of a wave,
while the grid it doubles is one more block row. The sweep: every side from 516
to 640 in steps of 4 plus 664, 696 and 728, both precisions, one Release binary
through `--tile` so a whole sweep comes from one process, ten blocks a side of
C (64 by 64 by 16, 32 by 32 by 32 and 32 by 32 by 16, 32 by 64 by 16 and 64 by
32 by 16 at 16 and 32 deep, and the half-width blocks at two simdgroups as well
as four), two rounds in opposite order, every reading at the top GPU P-state
and its power state recorded. Microseconds, the plan's own block against the
halved one, both at the plan's own passes and split:

| side | blocks | last block | float16 plan | 32x64 | float32 plan | 32x64 |
|---|---|---|---|---|---|---|
| 516 | 9 | 4 | 61.3 | **55.2** | 62.4 | **59.6** |
| 520 | 9 | 8 | 56.9 | **53.5** | 62.4 | **58.8** |
| 524 | 9 | 12 | 61.4 | 60.0 | 65.9 | 64.9 |
| 528 | 9 | 16 | 56.6 | 56.5 | 63.0 | 68.2 |
| 532 | 9 | 20 | 63.8 | 66.8 | 79.6 | 71.3 |
| 536 | 9 | 24 | 58.6 | 66.5 | 74.1 | 70.9 |
| 580 | 10 | 4 | 79.9 | **73.9** | 85.3 | **81.4** |
| 584 | 10 | 8 | 75.2 | **71.8** | 85.2 | **81.2** |
| 588 | 10 | 12 | 80.0 | 78.8 | 85.7 | 88.3 |
| 592 | 10 | 16 | 74.8 | 72.2 | 84.5 | 91.6 |
| 596 | 10 | 20 | 82.0 | 88.5 | 97.9 | 95.5 |
| 600 | 10 | 24 | 77.1 | 87.8 | 92.6 | 95.0 |

Four sides in the band of 513 to 640 have a last block 4 or 8 wide, and the
halved block reads ahead of the coarse one at all four in both precisions: 516,
520, 580 and 584. A last block of 12 or 16 is not a sliver any more, and one of
20 or more belongs to the part pass the coarse block already takes. So
`narrow_side` takes the 32 by 64 block past 512 for at most
`BM_GEMM_NARROW_BLOCKS` (10) blocks of 64 with a last one no wider than
`BM_GEMM_NARROW_EDGE` (8), and only past a k of 64: with a k of 64 the same
block reads 3.2 to 3.7 percent behind at three of the four in float16
(520x520x64 13.38 against 12.90, 516x516x64 13.79 against 13.33, 528x528x64
13.33 against 12.92) and 11 percent ahead at 580x580x64 (14.46 against 16.04),
which is one side of four and not a rule. A k past 64 pays the halved block at
all four: 520x520x300 33.71 against 36.63, 516x516x300 35.00 against 39.60,
580x580x300 42.00 against 45.79, 528x528x300 35.71 against 36.69, and at
k of 2000 186.38 against 198.21, 190.50 against 205.88, 229.08 against 247.63
and 198.79 against 198.31.

**The float32 finer block past the last-block rule.** The same sweep reads the
32 by 32 by 16 block of float32 ahead at thirteen more sides the last-block rule
of the section above leaves on the coarse block, all of them at most 10 blocks
of 64 a side with a last block at least 20 wide:

| side | blocks | last block | coarse | 32x32x16 | ratio |
|---|---|---|---|---|---|
| 532 | 9 | 20 | 79.6 | **68.8** | 1.156 |
| 536 | 9 | 24 | 74.1 | **68.8** | 1.078 |
| 540 | 9 | 28 | 88.0 | **69.8** | 1.260 |
| 596 | 10 | 20 | 97.9 | **91.1** | 1.074 |
| 600 | 10 | 24 | 92.6 | 90.9 | 1.018 |
| 604 | 10 | 28 | 107.2 | **92.1** | 1.164 |
| 612 | 10 | 36 | 109.2 | **99.9** | 1.094 |
| 616 | 10 | 40 | 108.5 | **99.2** | 1.094 |
| 620 | 10 | 44 | 109.3 | **102.4** | 1.067 |
| 624 | 10 | 48 | 107.8 | **100.5** | 1.073 |
| 628 | 10 | 52 | 111.6 | **105.6** | 1.057 |
| 632 | 10 | 56 | 111.0 | **105.2** | 1.055 |
| 636 | 10 | 60 | 112.3 | **107.0** | 1.050 |

Past 10 blocks a side it loses again: 664 cubed reads 118.0 against 113.0 and
728 150.7 against 140.1, so `wide_edge_side_f32` stops at 10 blocks of 64 a
side, as `narrow_side` does, and starts at a last block `BM_GEMM_WIDE_EDGE_F32`
(20) wide. Float16
keeps the coarse block at all thirteen: its finer block steps 32 deep, and there
the doubled grid reads 5 to 9 percent behind (616 cubed 92.2 against 84.7).

**Checked against main's own binary, alternating per shape.** Both precisions,
main then this one then this one then main at each shape, 200 samples a reading
(or 60 past a side of 1100 and 25 past 2100), one hold, every reading at the top
GPU P-state. Ratio is this branch over main, so below 1 is faster here.

| shape | float16 | float32 |
|---|---|---|
| 513 cubed | **0.900** | **0.955** |
| 516 cubed | **0.902** | **0.957** |
| 520 cubed | **0.932** | **0.945** |
| 536 cubed | 0.999 | **0.931** |
| 580 cubed | **0.923** | **0.958** |
| 584 cubed | **0.951** | **0.951** |
| 600 cubed | 1.003 | 1.005 |
| 528 cubed | 1.001 | 1.000 |
| 560 cubed | 0.999 | 1.000 |
| 640 cubed | 1.000 | 0.999 |
| 700 cubed | 1.000 | 0.999 |
| 800 cubed | 1.000 | 0.999 |
| 832 cubed | 1.000 | 1.000 |
| 1000 cubed | 1.000 | 1.000 |
| 1024 cubed | 1.000 | 1.000 |
| 1100x900x700 | 1.000 | 1.002 |
| 2048 cubed | 1.000 | 1.000 |
| 4096 cubed | 1.000 | 1.000 |
| 512x512x2048 | 1.000 | 1.001 |
| 4096x4096x17 | 1.000 | 0.991 |
| 513x513x17 | 0.994 | 1.006 |
| 700x500x40 | 1.011 | 1.003 |
| 512 cubed | 0.998 | 0.997 |
| 256 cubed | 0.994 | 1.012 |
| 64 cubed | 1.024 | 0.984 |

Thirteen shapes the two rules change, drawn from a fixed seed over sides 513 to
832 and k of 40 to 2000, every one of them faster here, all in float32 because
the sliver band is only the sides 513 to 520 and 577 to 584: 736x597x356 0.964,
625x624x1601 0.938, 768x596x1986 0.922, 736x602x449 0.882, 534x561x95 0.860,
614x637x762 0.932, 576x537x183 0.856, 533x537x938 0.786, 598x571x258 0.926,
552x636x1648 0.990, and the float16 sliver band 519x581x300 0.952, 516x583x2000
0.995, 580x520x150 0.995, and two more in that band read level: 520x584x520
1.004 and 519x579x1000 0.986 in float16.

**The one loss.** 600 cubed in float32 reads 91.04 against main's 90.58, 0.5
percent behind, in both readings of the pair. It is the only side of the
thirteen in the sweep that `wide_edge_side_f32` reaches and that loses, and it is left on the finer block
because the other twelve read 5 to 26 percent ahead; a rule that also demanded
a last block 28 wide at 10 blocks a side would drop 596 cubed's 7.4 percent to
lose this one. The smallest difference these pairs resolve is about 0.5 percent.

**What it does for the gap.** MPS timed beside this branch's kernel in one
process, 200 samples a reading, every reading at the top GPU P-state; ours is
the alternating hold's time for each binary. MPS over ours, so above 1 is ours
faster:

| shape | float16 before | float16 now | float32 before | float32 now |
|---|---|---|---|---|
| 513 cubed | 0.78 | **0.86** | 0.89 | **0.94** |
| 520 cubed | 0.84 | **0.90** | 0.90 | **0.96** |
| 536 cubed | 0.86 | 0.86 | 0.79 | **0.85** |
| 580 cubed | 0.81 | **0.87** | 0.99 | **1.03** |
| 600 cubed | 0.89 | 0.89 | 0.93 | 0.92 |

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

In `bm apple`'s own terms and at 200 samples a case: 4.98 µs at 64 cubed
against MPS's 5.42, and 7.17 against 7.25 at 128 cubed, where the staged tile
took 10.6 and 13.1 when it ran them. 256 cubed and 512 cubed keep the staged
tile and read 1.01 and 0.94 of MPS (see the tables below).

## Against MPS and MPSGraph

The tables below record what each rule was tuned on. The ranking of our
kernel against MPS over a random spread of shapes is the survey further
down, which the rules of this section no longer match.

One `bm apple` run per shape and precision, three rounds, `--reps 200`, ours,
MPS and MPSGraph at Level0 in the same process, the 13 shapes the case table
names for every GEMM case and 9 more: 520³, 528³, 600³, 900³, 1040³,
1100x900x700, 2000³, 2049³ and 3088³, the shapes the part passes and the fine
blocks moved. Times are the median of the three rounds' medians and "MPS/ours"
and "L0/ours" are the other library's time over ours, so above 1 ours is
faster. A `*` marks a row where one of the three sides was below the top GPU
P-state in one of its three rounds — the JSON holds each pass's residency — so
read that row as a shape, not a ratio; every other row ran at P15 throughout.
MPS is timed from GPU timestamps and MPSGraph from the caller's side, so the
Level0 column carries one launch, about 100 µs.

float32:

| size | ours | MPS | MPSGraph L0 | MPS/ours | L0/ours | ours TFLOPS | MPS TFLOPS |
|---|---|---|---|---|---|---|---|
| 64³ | 5.00 µs | 5.12 µs | 126.85 µs | 1.025 | 25.4 | 0.105 | 0.102 |
| 128³ | 7.17 µs | 7.00 µs | 123.83 µs | 0.977 | 17.3 | 0.585 | 0.599 |
| 256³ | 12.75 µs | 12.62 µs | 130.42 µs | 0.990 | 10.2 | 2.632 | 2.658 |
| 512³ | 54.12 µs | 50.96 µs | 171.04 µs | 0.941 | 3.16 | 4.960 | 5.268 |
| 1024³ | 338.38 µs | 330.04 µs | 456.83 µs | 0.975 | 1.35 | 6.346 | 6.507 |
| 2048³ | 2.578 ms | 2.514 ms | 2.739 ms | 0.975 | 1.06 | 6.665 | 6.833 |
| 4096³ | 20.137 ms | 19.889 ms | 20.123 ms | 0.988 | 1.00 | 6.825 | 6.910 |
| 1x4096x4096* | 259.17 µs | 251.50 µs | 416.56 µs | 0.970 | 1.61 | 0.129 | 0.133 |
| 8x4096x4096 | 240.27 µs | 271.08 µs | 436.94 µs | 1.128 | 1.82 | 1.117 | 0.990 |
| 4096x3x4096* | 274.75 µs | 237.38 µs | 403.62 µs | 0.864 | 1.47 | 0.366 | 0.424 |
| 4096x4096x17* | 268.25 µs | 265.79 µs | 437.75 µs | 0.991 | 1.63 | 2.126 | 2.146 |
| 1000³* | 341.08 µs | 328.21 µs | 488.50 µs | 0.962 | 1.43 | 5.864 | 6.094 |
| 4097³ | 21.649 ms | 20.884 ms | 21.475 ms | 0.965 | 0.99 | 6.353 | 6.586 |
| 520³* | 62.62 µs | 55.92 µs | 213.42 µs | 0.893 | 3.41 | 4.490 | 5.029 |
| 528³* | 63.25 µs | 55.88 µs | 212.21 µs | 0.883 | 3.36 | 4.654 | 5.269 |
| 600³* | 91.04 µs | 84.10 µs | 241.65 µs | 0.924 | 2.65 | 4.745 | 5.136 |
| 900³ | 246.67 µs | 249.75 µs | 410.08 µs | 1.012 | 1.66 | 5.911 | 5.838 |
| 1040³ | 373.62 µs | 359.92 µs | 523.56 µs | 0.963 | 1.40 | 6.021 | 6.251 |
| 1100x900x700* | 230.62 µs | 245.88 µs | 406.65 µs | 1.066 | 1.76 | 6.010 | 5.637 |
| 2000³ | 2.443 ms | 2.431 ms | 2.651 ms | 0.995 | 1.09 | 6.550 | 6.583 |
| 2049³ | 2.725 ms | 2.628 ms | 2.899 ms | 0.965 | 1.06 | 6.315 | 6.546 |
| 3088³ | 8.858 ms | 8.811 ms | 9.031 ms | 0.995 | 1.02 | 6.649 | 6.684 |

float16:

| size | ours | MPS | MPSGraph L0 | MPS/ours | L0/ours | ours TFLOPS | MPS TFLOPS |
|---|---|---|---|---|---|---|---|
| 64³ | 4.67 µs | 4.62 µs | 123.33 µs | 0.991 | 26.4 | 0.112 | 0.113 |
| 128³ | 6.00 µs | 6.00 µs | 120.71 µs | 1.000 | 20.1 | 0.699 | 0.699 |
| 256³ | 11.88 µs | 10.08 µs | 127.98 µs | 0.849 | 10.8 | 2.826 | 3.328 |
| 512³ | 45.04 µs | 42.38 µs | 161.58 µs | 0.941 | 3.59 | 5.960 | 6.335 |
| 1024³ | 304.79 µs | 296.21 µs | 420.29 µs | 0.972 | 1.38 | 7.046 | 7.250 |
| 2048³ | 2.319 ms | 2.268 ms | 2.485 ms | 0.978 | 1.07 | 7.408 | 7.576 |
| 4096³ | 18.079 ms | 18.122 ms | 18.346 ms | 1.002 | 1.01 | 7.602 | 7.584 |
| 1x4096x4096 | 123.60 µs | 127.12 µs | 288.63 µs | 1.028 | 2.34 | 0.271 | 0.264 |
| 8x4096x4096 | 122.67 µs | 158.96 µs | 321.83 µs | 1.296 | 2.62 | 2.188 | 1.689 |
| 4096x3x4096 | 130.42 µs | 124.62 µs | 281.96 µs | 0.956 | 2.16 | 0.772 | 0.808 |
| 4096x4096x17 | 162.62 µs | 157.75 µs | 330.29 µs | 0.970 | 2.03 | 3.508 | 3.616 |
| 1000³ | 308.10 µs | 286.00 µs | 446.48 µs | 0.928 | 1.45 | 6.491 | 6.993 |
| 4097³ | 18.630 ms | 19.072 ms | 24.207 ms | 1.024 | 1.30 | 7.383 | 7.212 |
| 520³ | 57.08 µs | 47.75 µs | 203.96 µs | 0.837 | 3.57 | 4.926 | 5.889 |
| 528³ | 56.67 µs | 49.62 µs | 200.35 µs | 0.876 | 3.54 | 5.195 | 5.932 |
| 600³ | 77.25 µs | 68.83 µs | 222.79 µs | 0.891 | 2.88 | 5.592 | 6.276 |
| 900³ | 232.38 µs | 211.56 µs | 371.42 µs | 0.910 | 1.60 | 6.274 | 6.892 |
| 1040³ | 329.88 µs | 319.38 µs | 480.06 µs | 0.968 | 1.46 | 6.820 | 7.044 |
| 1100x900x700* | 222.81 µs | 215.38 µs | 374.67 µs | 0.967 | 1.68 | 6.220 | 6.435 |
| 2000³ | 2.164 ms | 2.298 ms | 2.502 ms | 1.062 | 1.16 | 7.394 | 6.962 |
| 2049³ | 2.414 ms | 2.702 ms | 3.248 ms | 1.119 | 1.35 | 7.128 | 6.367 |
| 3088³ | 7.821 ms | 8.272 ms | 8.483 ms | 1.058 | 1.08 | 7.530 | 7.120 |

MPS remains Apple's best GPU GEMM here, and the shape of the gap has not moved
with the part passes: ours is level or ahead at 64³ and 128³ in both
precisions, ahead at 4096³ in float16 and at 4097³ in float16, at the two
broadband shapes of one and eight rows, and at every shape the part passes
reduced to its restream alone (2049³ and 2000³ in float16, 1100x900x700 in
float32). It is 1 to 4 percent behind the big cubes in float32, 3 percent at
1024³ and 2048³ in both precisions, and furthest behind on the products whose
edge is too wide to narrow and small enough for the padding to show: 520³ and
528³ 0.84 to 0.89, 600³ 0.89 to 0.92, 900³ 0.91 in float16 and 1.01 in
float32. Above 1024³ the two libraries are inside 4 percent of each other
everywhere except 4096x3x4096.

**Furthest behind, MPS over ours, float16 unless marked.** Each line is the
row's ratio and what the sections below already know about it.

| rank | shape | MPS/ours | what the gap is |
|---|---|---|---|
| 1 | 520³ f16 | 0.837 | the mid-cube float16 k loop: ours reads 4.93 TFLOPS against MPS's 5.89, and the 512³ it rounds up to costs 45.0 µs of its 57.1 |
| 2 | 256³ f16 | 0.849 | dispatch and tail: 11.9 µs holds a 3.2 µs dispatch plus the last wave of a 64-threadgroup grid |
| 3 | 4096x3x4096 f32* | 0.864 | one round at P4; a 3-column product stores 3 rows of C per block and reads B 4096 times |
| 4 | 528³ f16 | 0.876 | the same mid-cube gap as 520³, one block further into the grid |
| 5 | 528³ f32* | 0.883 | MPS read its time at OFF in round 1, so the pair is a shape, not a ratio |
| 6 | 600³ f16 | 0.891 | mid cube again: 77.2 µs where MPS reads 6.28 TFLOPS against our 5.59 |
| 7 | 520³ f32* | 0.893 | one MPSGraph round at OFF; ours 4.49 TFLOPS is the float32 mid cube |
| 8 | 900³ f16 | 0.910 | 27 blocks a side, 6.27 TFLOPS against 6.89: still the k loop, not the grid |

**Furthest ahead, MPS over ours.** Ours is faster on all of these.

| rank | shape | MPS/ours | why |
|---|---|---|---|
| 1 | 8x4096x4096 f16 | 1.296 | MPS reads 1.69 TFLOPS where ours reads 2.19 on a product whose C is a single block row of eight |
| 2 | 8x4096x4096 f32 | 1.128 | the same shape in float32: 271.1 µs against our 240.3 |
| 3 | 2049³ f16 | 1.119 | 2049 is 32 blocks of 64 plus one: our part passes run beside the main pass and MPS reads 2.702 ms |
| 4 | 1100x900x700 f32* | 1.066 | the narrow-edge split in float32 (900 is 14 blocks plus 4); one MPSGraph round at OFF does not touch the MPS column |
| 5 | 2000³ f16 | 1.062 | 2000 is 31 blocks plus 16, and its parts narrow to 16: 2.164 ms against MPS's 2.298 |
| 6 | 3088³ f16 | 1.058 | 3088 is 48 blocks plus 16 in every dimension, so all three parts narrow |
| 7 | 1x4096x4096 f16 | 1.028 | one row of C: MPS spends 127.1 µs where ours spends 123.6 |
| 8 | 64³ f32 | 1.025 | both libraries are dispatch-bound: 5.00 µs against 5.12, and MPSGraph's Level0 is 25 times that |

**Ours against ours, one process at a time, alternating binaries.** The
comparison that needs no second library, and the one this branch's change was
accepted on: main's Release `bm` and this one, main then ours, at each shape and
precision, 200 samples a reading, four to six alternations in one hold, and a
reading kept only if it was at the top GPU P-state; ten of the 216 readings were
not and are dropped. Only a pass that takes the `BM_GEMM_RAGGED` kernel can
change: 520³ and the 1000-sized products here. The rest compile the same kernel
as main.

| shape | precision | main | this branch | ours/main | slower pairs |
|---|---|---|---|---|---|
| 1000³ | float16 | 313.15 µs | 308.08 µs | **0.984** | 0 of 4 |
| 1000x1001x999 | float16 | 327.27 µs | 321.28 µs | **0.982** | 0 of 4 |
| 520³ | float16 | 72.75 µs | 71.23 µs | **0.979** | 0 of 6 |
| 1000³ | float32 | 345.47 µs | 340.19 µs | **0.985** | 0 of 4 |
| 1000x1001x999 | float32 | 354.62 µs | 349.00 µs | **0.984** | 0 of 4 |
| 520³ | float32 | 82.26 µs | 81.55 µs | **0.991** | 0 of 6 |
| 1024³ | float16 | 304.70 µs | 304.73 µs | 1.000 | 2 of 4 |
| 2049³ | float16 | 2.546 ms | 2.550 ms | 1.002 | 4 of 4 |
| 2049³ | float32 | 2.888 ms | 2.898 ms | 1.003 | 4 of 4 |
| 4096x4096x17 | float16 | 162.10 µs | 162.29 µs | 1.001 | 3 of 4 |
| 4096x3x4096 | float16 | 129.88 µs | 129.91 µs | 1.000 | 1 of 4 |
| 2048x2048x16 | float16 | 37.88 µs | 37.92 µs | 1.001 | 1 of 2 |
| 700x500x40 | float16 | 12.98 µs | 12.96 µs | 0.998 | 0 of 5 |
| 513x513x17 | float32 | 10.50 µs | 10.50 µs | 1.000 | 0 of 5 |
| 128³ | float16 | 5.96 µs | 6.00 µs | 1.007 | 4 of 6 |
| 300x200x9 | float16 | 5.60 µs | 5.46 µs | 0.974 | 0 of 5 |
| 300x200x9 | float32 | 5.25 µs | 5.25 µs | 1.000 | 3 of 6 |
| 95x95x31 | float32 | 4.52 µs | 4.50 µs | 0.995 | 1 of 6 |
| 33x65x17 | float16 | 4.44 µs | 4.58 µs | 1.033 | 4 of 6 |

2049³ takes three passes, and none of them takes the new kernel: the 2048³ of
whole blocks divides evenly and the two part passes run tiles 8 wide. Its 0.2
and 0.3 percent, like 33x65x17's 3.3 and 300x200x9 float16's 2.6 in the other
direction, are what the same kernel reads from one binary to the next; at 4 to
6 µs that is the band earlier interleaved runs on these shapes record.

A first version took the per-vector check in every kernel. It read the same
1.5 to 2.2 percent faster on the ragged products, but 2 to 5 percent slower on
the small ones that run 32 by 32 and narrower blocks (33x65x17 float16 4.6
percent, 10 of 10 pairs), about 1 percent slower on whole-block products with a
short k (2048x2048x16 and 4096x4096x17 float16, every pair), and 1 to 1.5
percent slower at 513x513x17 float32. Working the check out inside the loop
instead of keeping it, with a division and a remainder for each load, was
slower still: 64³ float16 12.7 percent and 4096x3x4096 float16 13.2.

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
- **Three staging buffers instead of two**, so the store of the next step's
  block no longer shares a barrier with this step's multiply and its loads are
  issued two steps ahead. Built and measured with the step's store placed
  before the multiply into the buffer the multiply two steps back last read,
  which one barrier per step still guards. It is level at 1000 cubed float16
  (310.5 against 309.3 µs) and slower at 2048 cubed (2348.8 against 2319.7,
  1.3 percent), at 512 cubed on the 32 by 32 by 32 block (46.83 against 45.50,
  2.9 percent) and there on 64 by 64 by 16 (55.88 against 55.38, 0.9). The
  third buffer is half again the threadgroup memory of the first two, 16 KiB
  against 10.5 at 64 by 64 by 16 with pad 8, which costs a threadgroup per
  core exactly where the k loop's steps are already hidden behind the next
  step's loads.
- **A wider or flatter block for the float16 mid cubes**, swept in one binary
  through `--tile` against the block the plan chooses. At 1000 cubed float16
  that is 313.6 µs, and against it: 64 by 64 by 32 341.6, 32 by 32 by 32 320.9,
  4 by 2 simdgroups 331.1, 2 by 4 333.4, 128 by 64 346.5, 64 by 128 345.3,
  64 by 64 by 8 343.2, 64 by 32 and 32 by 64 320.5 to 326.3, 64 by 64 with pad 0
  317.4. At 1024 cubed, where the plan takes 64 by 64 by 16, that block reads
  305.1 against 329.1 for 64 by 64 by 32 and 314.0 for 32 by 32 by 32; at 512
  cubed, where it takes 32 by 32 by 32, 45.63 against 86.65 and 55.25 for those
  two. Swizzle 1, 2, 4 and 8 at 2048 cubed read 2.3196, 2.3202, 2.3204 and
  2.3205 ms, inside 0.1 percent of each other.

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

### How many threadgroups a core holds, and what the last wave costs

A grid does not divide the machine, so the question behind every wave argument
is how many threadgroups of a given tile run at once. Metal has no public
occupancy query, so it was measured with the kernel itself: a scratch build
whose grid is a fixed number of teams and whose kernel loops `at = group;
at < blocks; at += teams` around the whole block, one barrier at the end of
each so a team's next block can reuse the staging buffer. While the team count
is at most what the machine holds, a team runs its blocks back to back, so the
time is the blocks a team runs by what one of them costs. float16, `bm apple
gemm.ours.f16 --reps 200`, the plan's 64 by 64 by 16 block at two stages, 10.5
KiB of threadgroup memory and 128 threads, µs:

| teams | 1000³ | 1024³ | 2048³ | a block, 1000³ |
|---|---|---|---|---|
| 256 (the plan) | 308.5 | 304.9 | 2318 | — |
| 32 | 505.2 | 466.4 | 3656 | 63.2 |
| 40 | 503.8 | 491.8 | 3927 | 72.0 |
| 48 | 438.7 | 414.6 | 3277 | 73.1 |
| 60 | 425.8 | 425.3 | 3360 | 85.2 |
| 64 | 420.1 | 404.2 | 3164 | 105.0 |
| 80 | 338.3 | 326.9 | 2571 | 84.6 |
| 96 | 337.1 | 330.2 | 2570 | 112.4 |
| 128 | 354.1 | 343.6 | 2656 | 177.1 |

Every reading passed its check. The 1000³ and 1024³ grids are 256 blocks, so a
team runs 8 of them at 32 teams and 2 at 128, and the last column is the 1000³
time divided by the blocks the busiest team runs. That cost rises with the
teams (63 µs at 32, 112 at 96, 177 at 128), so the count the machine holds
cannot be read off it directly. What does read is where adding teams stops
paying: the time falls to 338 µs at 80 teams, stays at 337 at 96, and rises to
354 at 128, at all three sizes. So the machine runs about 80 to 96 of these
teams at once, four to five a core, and teams past that queue behind them. The
readings do not say whether the block's 10.5 KiB of threadgroup memory, its 128
threads' registers or the scheduler sets that limit.

**A persistent grid is not kept.** At its best (80 or 96 teams) it reads 337
against the plain grid's 308, and 505 at 32 teams: a tenth to two thirds slower
wherever it is set. With 80 or 96 teams it keeps about as many teams on the
machine as the plain grid does, so it does not lose by running fewer at once,
and these readings do not show what it does lose by. One candidate, unmeasured:
a persistent team starts each block's two-stage pipeline from empty behind a
barrier, where the plain grid starts a fresh team in a slot as soon as one
finishes. Either way, the wave that ends with part of the machine idle is
cheaper than any grid tried here that fills it.

The figures this leaves: 1000³, 1024³ and 512³ float16 all run 256 threadgroups,
between two and a half and three waves of 80 to 96, and the part of the machine
the last wave leaves idle is what a 256-block grid costs. Nor is it recovered by
one staging buffer or by spreading the sums differently over the simdgroups: in
one hold, at
1000³, 1024³ and 2048³, the plan's own block read 420.1, 425.4 and 3362 µs
(that hold ran 36 to 45 percent slower than the clean ones above, so only its
own rows compare), one staging buffer 426.8, 432.4 and 3758, and four
simdgroups across C in either direction 462.5, 463.2 and 3745 — 1.6 to 12
percent and 9 to 11 percent behind.

A block whose grid comes closer to whole waves does not pay for itself either.
Widening the block along n to 80, 96 or 112 columns for 64 rows cuts the grid:
at 1000³ and 1024³ a 64 by 80 block gives 208 blocks against 256 and reads 352.0
and 356.2 µs against the 64 by 64 block's 309.9 and 304.9 in the same hold. 64
by 96, 176 blocks, reads 358.4 and 361.4; 64 by 112, 144 blocks, 377.6 and
380.8. That is 14 to 25 percent slower, more than any wave the smaller grid
saves; each simdgroup of the wider blocks holds 20, 24 or 28 sums against 16,
which is the likely cost, though these readings do not separate it from the
staging. At 512x512x2048 the same three read 288.6, 277.6 and 335.3 against the
32 by 32 by 32 block's 202.7. A second hold re-read 64 by 80 at 1000³ against
the plan's block in three alternations: 348.9 µs against 308.4.

### Part passes beside the main pass, and what they win

The wave a grid does not fill can be filled with other work instead of with a
wider block. A product whose last blocks run past the edge of C is planned two
ways: one dispatch over all of C, whose blocks on the last block row and column
multiply rows and columns C does not have, or the blocks the tile divides evenly
and then the part blocks in passes of their own. The second way used to pay for
a dispatch of its own and for a tail of its own, which is why 520 cubed and
1100x900x700 folded their edge in.

Both costs go away if the passes go into one encoder made with
`MTLDispatchTypeConcurrent`: Metal may then run the threadgroups of one dispatch
beside another's, so the part blocks fill the wave the main pass leaves partly
empty and their dispatch overlaps the main pass's rather than following it. The
passes write disjoint rectangles of C and read A and B, so nothing needs an
order between them. `bm_gemm_encode_mode_set` and `bm_gemm_split_set` force
either decision, and `bm apple --encode` and `--split` force them per
invocation, so both are measured in one binary.

What is left to the part passes is the restream of A and B, so the plan weighs
the padding the fold multiplies against the restream alone wherever a dispatch
is not most of the product's time, and keeps the dispatch term below that point.
Main's Release binary and this one, alternating per shape in one hold, 200
samples a reading except where noted, every reading at the top power state:

| shape | precision | main | parts beside | main/this |
|---|---|---|---|---|
| 520³ | float16 | 71.33 µs | **56.75** | 1.257 |
| 520³ | float32 | 82.25 µs | **62.17** | 1.323 |
| 600³ | float16 | 95.38 µs | **77.00** | 1.239 |
| 600³ | float32 | 105.65 µs | 105.63 | 1.000 |
| 900³ | float16 | 268.38 µs | **232.00** | 1.157 |
| 900³ | float32 | 288.25 µs | **246.25** | 1.171 |
| 1100x900x700 | float16 | 242.15 µs | **222.35** | 1.089 |
| 1100x900x700 | float32 | 259.38 µs | **229.96** | 1.128 |
| 2000³ | float16 | 2279.17 µs | **2162.29** | 1.054 |
| 2000³ | float32 | 2537.38 µs | 2537.94 | 1.000 |
| 2049³ | float16 | 2545.13 µs | **2413.92** | 1.054 |
| 2049³ | float32 | 2882.56 µs | **2727.10** | 1.057 |
| 4097³ | float16 | 18867.88 µs | **18646.65** | 1.012 |
| 4097³ | float32 | 21787.50 µs | **21659.92** | 1.006 |

Every pair above that moved did so in the same direction in all five
alternations, and a second hold against a fresh main binary
reads the same ratios to within 1 percent: 520³ 56.88 µs against 71.42
in float16 and 62.25 against 81.75 in float32, 2049³ 2.413 ms against 2.544 and
2.724 against 2.878, 900³ 232.25 against 268.25 and 246.33 against 288.38. The products the rule does not move read within 1 percent of
main's in both precisions, and compile the kernel main compiles: 64³, 128³,
256³, 512³, 1000³, 1001x1000x1000, 1024³, 2048³, 4096³, 512x512x2048,
4096x4096x17, 2048x2048x16, 513x513x17, 700x500x40, 95x95x31, 33x65x17,
300x200x9 and 4096x3x4096. The shapes under 20 µs read 1 to 3 percent either
side of main's depending on which binary ran first in the pair, which is the
order they are timed in and not the code: their plan is one pass and their
encoder is the one main makes.

**Why 1000 cubed gains nothing.** Its part blocks are 40 wide, more than half
the 64-wide tile, so they keep the tile and restream A and B without saving the
padding: forced with `--split parts` it reads 0.96 to 0.98 of the fold in both
precisions. Only a part that takes a tile narrowed to it wins, which is why the
rule still folds a product whose parts are wider than half a block, and why
1001x1000x1000 folds too: its edges are 41 and 40, both wider than half of 64.

**Narrowing a wide part to the edge does not make it win either.** A part tile
that takes the edge rounded up to 8 was built and measured on the shapes above:
40-wide part blocks of a 64-wide tile, one simdgroup across them (`bn` 40), two
or five, and the unnarrowed tile for comparison, all forced with
`--split parts` against the fold in one binary, two readings each at the top
power state, µs:

| shape | precision | fold | one sg | five sg | unnarrowed |
|---|---|---|---|---|---|
| 1000³ | float16 | **307.9** | 321.0 | 314.5 | 324.4 |
| 1000x1016x1000 | float16 | **308.4** | 341.2 | 341.0 | 324.5 |
| 3000x1000x2000 | float16 | **1681.4** | 1753.1 | 1785.5 | 1712.2 |
| 1000³ | float32 | **340.7** | 374.4 | 346.6 | 359.0 |
| 1000x1016x1000 | float32 | **341.0** | 415.6 | 419.0 | 358.8 |
| 3000x1000x2000 | float32 | **1868.0** | 2152.5 | 2080.1 | 1906.6 |

The narrowest gap is 2 percent, at 1000³ in float32 with five simdgroups
across the 40 columns, and nothing beats the fold. Narrowing costs the part
blocks the width the multiply is wide, and a 40-wide block runs a whole wave
of them below the rate of a 64-wide one: the padding the fold multiplies is
cheaper than that. So the change was dropped and the rule still folds a wide
part. What survives it is the pass count: narrowing one part while the other
keeps the tile still wins at some shapes, because the narrowed pass is cheap
enough to fill the wave the main pass leaves empty. 776x808x776 float16 reads
157.4 µs that way against 173.2 folded, 2056x2088x2056 float16 2441.8 against
2488.1, and the second of those is why the rule weighs a product whose parts
differ instead of folding it on the wider part alone.

**The float32 rule comes from a sweep of edges 8 to 56.** Every edge the tile
can narrow to, at sides from 512 to 4160, fold against part passes in one
binary, two readings each at the top power state, µs. Each side is a whole
number of 64-blocks plus the edge:

| side | edge | float16 fold / parts | float32 fold / parts |
|---|---|---|---|
| 520 | 8 | 71.4 / **56.8** | 81.6 / **62.1** |
| 536 | 24 | 74.0 / **58.5** | 83.6 / **74.2** |
| 552 | 40 | 76.2 / 75.4 | 86.0 / 86.2 |
| 568 | 56 | 78.8 / 77.9 | 88.6 / 88.4 |
| 776 | 8 | 172.8 / **154.1** | 191.6 / **170.4** |
| 792 | 24 | 176.7 / **164.3** | 194.8 / **190.7** |
| 808 | 40 | 180.4 / **175.6** | 198.3 / 213.2 |
| 824 | 56 | 184.5 / **179.5** | 202.2 / 217.4 |
| 1032 | 8 | 361.7 / **319.0** | 401.8 / **356.6** |
| 1040 | 16 | 360.7 / **329.6** | 400.3 / **371.7** |
| 1048 | 24 | 367.8 / **351.1** | 407.4 / **399.9** |
| 1056 | 32 | 365.8 / **357.9** | 405.9 / 410.4 |
| 1064 | 40 | **373.2** / 412.7 | **413.7** / 457.5 |
| 1080 | 56 | **379.4** / 419.7 | **419.9** / 463.9 |
| 2056 | 8 | 2487.9 / **2361.4** | 2772.4 / **2643.6** |
| 2072 | 24 | 2507.3 / **2432.1** | 2795.8 / **2736.6** |
| 2088 | 40 | **2526.9** / 2559.1 | **2818.8** / 2857.3 |
| 2104 | 56 | **2546.3** / 2579.0 | **2847.2** / 2887.4 |
| 4104 | 8 | 18811.9 / **18319.3** | 21055 / **20856** |
| 4120 | 24 | 18886.4 / **18518.0** | 21201 / **21110** |
| 4136 | 40 | 18959.7 / **18945.2** | **21340** / 21360 |
| 4152 | 56 | 19034.3 / **19021.2** | **21396** / 21419 |

A part the tile cannot narrow to saves no padding — its blocks multiply what
the fold's do — so the plan used to fold it whatever the shape. The sweep above
says that is right in float32 and wrong in float16, where it is the size of the
fold's grid, not the edge, that decides: every float16 cube of 552 to 824 reads
0.4 to 13.7 percent faster with the part passes and every one from 872 up 5.2
to 13.4 percent slower, and the flops the padding costs say nothing about
either (they run at the same ratio, 0.83, at every one of those sides). What
changes is how much of the GPU the part blocks find idle: a square grid of at
most 13 by 13 blocks of the 64-wide tile leaves a wave partly free for them,
and one of 14 by 14 or more does not. Where only one part narrows, the split can still win,
and not because the padding is saved: 776x808x776 float16 reads 157.4 µs split
against 173.2 folded, and its wide part multiplies the padding anyway. So one
narrowable part is enough to weigh the split, which is what the plan does.

**The float16 wide-edge sweep, and the grid it turns on.** Sides are a whole
number of 64-blocks plus an edge of 40, 48 or 56, the edges too wide for the
tile to narrow to; fold against part passes, two readings each, interleaved in
one binary, every reading at P15. µs:

| side | edge 40 | edge 48 | edge 56 |
|---|---|---|---|
| 552 / 560 / 568 | 76.12 / **75.75** | 75.88 / **75.62** | 78.50 / **78.21** |
| 616 / 624 / 632 | 97.92 / **84.92** | 97.67 / **84.58** | 100.81 / **87.00** |
| 680 / 688 / 696 | 120.35 / **119.17** | 119.75 / **118.62** | 123.17 / **122.33** |
| 744 / 752 / 760 | 150.21 / **145.88** | 149.88 / **145.17** | 154.08 / **149.29** |
| 808 / 816 / 824 | 180.42 / **176.00** | 179.75 / **175.25** | 184.38 / **179.79** |
| 872 / 880 / 888 | **213.33** / 226.33 | **212.50** / 225.25 | **217.38** / 230.88 |
| 936 / 944 / 952 | **267.60** / 303.21 | **266.69** / 301.98 | **272.50** / 309.12 |
| 1000 / 1008 / 1016 | **308.67** / 324.33 | **307.10** / 322.92 | **313.31** / 329.79 |
| 1064 / 1080 | **373.25** / 412.50 | **379.35** / 419.65 | — |

The edge does not move the crossover and the side does: 13 block rows by 13
block columns is the last grid the parts win on, at 2.5 percent, and 14 by 14
is 6 percent behind. Products whose two sides hold different numbers of blocks
go either way: 744x808x744 reads 150.50 folded and 150.94 split, 808x744x808
162.96 and 163.25, while 680x744x680 (11 by 12) reads 125.75 folded and 123.62
split and 552x808x552 102.0 against 89.3 against main's binary. A random sample
of such grids against main's binary found 876x508x64 4.0 percent slower split
(18.90 µs against 19.65, five pairs of five) and 500x756x64 1.6 percent, with
no edge, depth or flop count that separates them from the ones that win. The
plan therefore takes the part passes only when both sides hold the same number
of blocks, at most 13 by 13; a random sample of 16 such shapes against main's
binary read 0.86 to 1.00 of its time, 636x612x700 98.62 µs against 114.50,
828x812x40 23.30 against 27.12, 820x820x64 25.50 against 28.21. Short-k products keep the fold: 808x808x17
reads 15.17 folded against 15.25 split, and against a fresh binary of its own
5.3 percent behind, because at 22 million flops the second dispatch is the
whole of what the split costs. What the rule does not take, and the sweep reads
faster split, is every grid whose two sides hold different numbers of blocks,
552x808x552 among them.

**The share of C the fold pads to, which is what decides a wide part.** The
grid rule above holds only for products whose sides hold the same number of
blocks, and the products whose sides do not went either way at every size
tried. A sweep of those settles it on one number: how much area of C the fold
rounds up to, which is what its edge blocks multiply and what the part blocks
do not. Sides are a whole number of 64-blocks plus an edge of 0, 8, 21, 32, 40
or 56, 9 to 18 blocks a side, deep enough that a dispatch is not most of the
product's time; fold against part passes, interleaved in one binary, 40 samples
a reading, two readings each, every reading at P15, µs. The share is the padded
area over C's area, less one:

| shape | blocks | edge | pads | float16 fold / parts | float32 fold / parts |
|---|---|---|---|---|---|
| 552x680x300 | 9 by 11 | 40, 40 | 8.0% | 53.7 / **47.0** | 56.7 / **51.4** |
| 552x808x300 | 9 by 13 | 40, 40 | 7.5% | 61.1 / **54.1** | 64.1 / **58.3** |
| 552x808x552 | 9 by 13 | 40, 40 | 7.5% | 102.0 / **89.0** | 111.5 / **99.6** |
| 616x1100x300 | 10 by 18 | 40, 12 | 8.8% | 85.0 / **77.3** | 87.7 / **86.1** |
| 616x808x300 | 10 by 13 | 40, 40 | 7.0% | 61.8 / **61.7** | — |
| 744x808x300 | 12 by 13 | 40, 40 | 6.3% | 69.4 / **68.6** | — |
| 680x744x300 | 11 by 12 | 40, 40 | 6.9% | 62.9 / **61.7** | — |
| 616x1000x300 | 10 by 16 | 40, 40 | 6.4% | **71.3** / 74.0 | **72.3** / 79.5 |
| 872x872x300 | 14 by 14 | 40, 40 | 5.6% | **84.9** / 87.5 | **87.4** / 94.2 |
| 808x872x300 | 13 by 14 | 40, 40 | 5.8% | 84.8 / **80.8** | **87.3** / 90.3 |
| 936x1000x300 | 15 by 16 | 40, 40 | 5.0% | **98.9** / 102.6 | **102.6** / 109.4 |
| 1000x1000x300 | 16 by 16 | 40, 40 | 4.9% | **105.7** / 109.7 | **110.0** / 116.3 |
| 776x808x776 | 13 by 13 | 8, 40 | 10.4% | 173.2 / **157.4** | 191.6 / **176.1** |
| 1100x1032x300 | 18 by 17 | 12, 8 | 10.4% | 124.7 / **114.0** | 132.1 / **124.7** |

In the sweep every shape that pads 6.5 percent or more reads level or faster
split, in both precisions, and the two that pad least (4.9 and 5.0) are 3.7
percent slower split. A random sample of products the rule changes moves the
crossover in both precisions. In float32, 1505x610x785 (7.1 percent) read 12
percent slower split and 547x1260x78 (7.0) 12 percent, so float32 keeps the
fold and only float16 takes the rule. In float16, 739x685x1663, which pads 6.8
percent, read 8 percent slower in all of eight alternations, so
`BM_GEMM_WIDE_PARTS_PAD` sits at 7 percent; that gives up 680x744x680 (6.9
percent, 1.2 percent faster split) and a few others of 1 to 3 percent. Depth
does not move it: at a k of 64 the part passes read 1.01 to 1.13 times the fold
at every side from 552 to 1100, and at a k of 1000 1.15 at 552x808, 0.95 at
1000 cubed, 1.10 at 776x808 and 1.02 at 808x872, which is the same order as a
k of 300. Nor does the rule need both sides past 8 blocks: below that a side's
edge is a large share of the side itself, the part that covers it is narrow,
and the weigh further down has measurements where this sweep has none.

**What a reading is timed from.** Every number above is a `gemm.ours.*` case of
`bm apple`, which times the command buffer's GPU timestamps. A case timed from
before the command buffer is made to the return of `waitUntilCompleted` —
MPSGraph's and the launch cases — reports its own wall time in `median_ns`, so
that reading equals its `wall_median_ns` and is several times the GPU time of
the same work. Every printed line now says `clock=gpu_timestamps` or
`clock=mach_absolute_time`, which is what a swept reading has to be checked
against before comparing it with another: a sweep reads the ours cases and
compares them with each other, never with a wall-timed one.

Against a fresh binary of main's, alternating per shape, four readings or
more of 200 samples each, every reading at P15, over 33 float16 products whose
plan the rule changes: the two the sweep started from, and 31 drawn at random
with sides of 500 to 1600 and k of 17 to 4096. Ratio is this plan's time over
main's, so below 1 is faster here:

| shape | main, us | this, us | ratio |
|---|---|---|---|
| 552x808x552 | 101.96 | **89.16** | 0.875 |
| 552x680x300 | 53.63 | **47.06** | 0.877 |
| 554x934x325 | 76.42 | **68.69** | 0.899 |
| 616x930x93 | 33.54 | **30.15** | 0.899 |
| 685x552x112 | 24.91 | **22.71** | 0.912 |
| 740x930x2013 | 489.83 | **447.58** | 0.914 |
| 817x545x1516 | 274.89 | **262.17** | 0.954 |
| 609x1254x2546 | 679.56 | **661.50** | 0.973 |
| 1510x546x32 | 23.24 | **22.78** | 0.980 |
| 806x740x3533 | 694.02 | 693.50 | 0.999 |
| 612x1185x430 | 115.38 | 115.67 | 1.003 |
| 547x755x67 | **21.24** | 21.49 | 1.012 |

The other 21 read 0.932 to 1.001. 547x755x67 is the one that pays, 1.2 percent
over eleven alternations on a call of 21 us; it pads 7.1 percent with a k of 67,
and no other product of the sample with a short k loses (1510x546x32 0.980,
1059x673x50 0.985, 875x612x74 0.932), so the rule takes it.

The second thing is where the crossover sits in float32. The plan's restream
term put it at an edge of 13, so every float32 edge of 24 and 32 folded
although the part passes win there: at sides of 1032 to 2080 the part passes
read 1.4 to 11 percent faster than the fold at edges of 8 and 16, and 1.9 to
2.2 percent at 24. They lose from an edge of 40. The restream the plan charges
is not what a part pass pays once it runs beside the main pass, and the padding
a float32 fold multiplies is dearer than the plan charges: the blocks on the
edge of C bound-check every staged vector and their last block is a fraction of
a wave, so they run below the rate of the blocks inside C. Charging the fold's
padding 4.5 TFLOPS in float32 instead of 6.4 moves the crossover to where the
sweep puts it. Every shape it then takes reads faster than main's binary,
which folds them: 1040³ 400.0 to 373.2 µs, 1048³ 407.1 to 400.0, 792³
194.8 to 191.0, 2072³ 2.796 to 2.737 ms, 600³ 105.6 to 90.7, 776x808x776 191.6
to 176.1, 2056x2088x2056 2.775 to 2.723. The edges it declines are the ones the
sweep reads level or worse on: 544³ and 2080³ read 3.2 and 1.4 percent faster
with part passes, 800³ and 1056³ 2.3 and 1.1 percent slower, and the plan folds
all four. A second hold against a fresh main binary, five
alternations, every pair faster: 528³ float32 62.99 µs against 81.33, 600x600x300
50.19 against 56.38, 2000³ 2.442 ms against 2.537, 3088³ 8.852 against 9.024,
4120³ 21.10 against 21.20; 800³, 544³ and every float16 shape level.

**The narrower tile is not the win on its own.** Encoded one after another
instead of concurrently, the same part passes lose to the fold. In one hold,
two readings each, fold against serial part passes against concurrent ones:
520³ float16 71.4, 99.6 to 100.3 and 56.8 µs; 520³ float32 81.5 to 81.8, 108.4
and 62.2; 1100x900x700 float16 242.4, 265.9 to 272.9 and 222.4 to 222.7;
1100x900x700 float32 259.4 to 259.5, 287.0 to 287.2 and 229.8 to 230.1. That is
why the plan did not take them where the tile narrows. Running them
concurrently is what turns them from a loss into a win.

### A transposed stage of B, and why it is not kept

The k loop reads each 8 by 8 slice of the staged B as eight rows of eight
elements. Staging B transposed — one row of threadgroup memory per column of B,
k fastest — makes that slice eight rows of eight as well, but read with the
transpose `simdgroup_load` takes, and it turns the stage's writes from whole
vectors into single elements: a vector of 8 halfs or 4 floats is loaded
along n from B, whose device rows are k, so it scatters one element per row of
the transposed stage. That was built as a kernel variant beside the plain one,
forced on or off from the environment so one binary ran both, and measured on
the plan's own tiles, interleaved within one hold, every reading at the top
power state, µs:

| shape | f16 on | f16 off | f32 on | f32 off |
|---|---|---|---|---|
| 512³ | 48.6 | 45.5 | 58.6 | 54.4 |
| 1000³ | 318.9 | 308.3 | 365.7 | 340.6 |
| 1024³ | 314.6 | 305.0 | 367.0 | 338.5 |
| 2048³ | 2378 | 2319 | 2758 | 2578 |
| 4096³ | 18497 | 18079 | 21460 | 20142 |
| 4096x4096x17 | 171.1 | 162.5 | 315.0 | 266.0 |
| 512x512x2048 | 175.9 | 165.4 | 213.4 | 197.1 |
| 2048x2048x16 | 39.8 | 38.3 | 52.9 | 51.7 |
| 700x500x40 | 13.5 | 13.3 | 14.3 | 13.8 |
| 513x513x17 | 10.3 | 9.5 | 11.2 | 10.6 |
| 95x95x31 | 4.83 | 4.75 | 4.88 | 4.92 |
| 33x65x17 | 4.88 | 4.50 | — | — |
| 300x200x9 | 6.3 | 5.8 | 5.9 | 5.4 |
| 4096x3x4096 | 144.5 | 146.1 | 297.1 | 272.6 |

Each cell is the first of two alternating readings, which agree to 0.1 percent
except on the smallest shapes and on 4096x3x4096, where the two pairs disagree
by as much as they differ from each other and so say nothing either way. The
transposed stage is 2.5 to 7.8 percent behind on every cube in both precisions,
18.6 behind at 4096x4096x17 in float32, and level on the small shapes: no shape
reads faster.

The pad was chosen by measurement rather than by argument. Threads of a
simdgroup that share a row of B sit 8 rows apart in the transposed stage in
float16 and 4 in float32, so their writes move by that many rows of bk + pad
elements. If threadgroup memory had 32 banks of 4 bytes, which Apple does not
document, pad 0 or 8 would put all of them on one bank in both precisions and
pad 4 or 12 would spread them over two. The sweep at 1000³ against the plain
stage on the same tile does not follow that model:

| pad | f16 on | f16 off | f32 on | f32 off |
|---|---|---|---|---|
| 0 | 324.7 | 311.8 | 366.8 | 345.8 |
| 4 | 332.0 | 319.9 | 366.9 | 341.9 |
| 8 | 320.3 | 309.6 | 390.8 | 352.3 |
| 12 | — | — | 466.2 | 353.6 |
| 16 | 321.6 | 310.4 | — | — |

Pad 4 is the worst in float16, not the best, and the best pad is the plain
stage's own, where the transposed stage stays 3.5 percent behind in float16 and
6 in float32. Two costs are left that could explain it: the stage's four or
eight single-element stores for what one store carried, and the transposed load,
which has nothing to gain because the k loop already reads its slice of B as
eight rows of eight contiguous elements. Neither side of the trade was separated from the other, so
how much of the 3.5 to 6 percent is the stage and how much is the load is not
known. The variant was dropped rather than kept behind a flag that no shape
takes; these are the numbers it was dropped on.

## Against MPS over a random spread of shapes

`MPSMatrixMultiplication` at its fastest public call is the measure, our own
kernel the subject: `bm apple gemm.mps.P gemm.ours.P` with both precisions and
four readings per shape in one process, alternating MPS and ours, and only the
readings whose window sat in the top GPU power state kept (`gpu_state=P15`,
the rest re-taken in a fresh process with a fixed sample count, because a
process can land in the slow streaming mode for its whole life). The sample is
120 shapes drawn once with a fixed seed, each side log-uniform in 16 to 4096
and k log-uniform in 16 to 4096, plus the nine fixed shapes, in both
precisions: 258 shape and precision pairs, 3.20 ms of lost time over the 227
pairs that read more than 3 percent behind MPS.

The fixed shapes first. They are what the rest of this document was tuned on,
and they hold: the float16 cube at 1000 reads 0.928 of MPS, 520 0.902, 512
0.941, 256 0.847, and the shapes whose fold or grid the rules were written for
lead MPS outright, 8x4096x4096 at 1.328 in float16.

| shape | prec | MPS | ours | MPS/ours | tile | passes | encode |
|---|---|---|---|---|---|---|---|
| 256x256x256 | f16 | 10.1 us | 12.0 us | 0.847 | 32x32x16 sg 2x2 pad 4 sw 1 st 2 | 1 | serial |
| 256x256x256 | f32 | 12.9 us | 12.6 us | 1.018 | 32x32x16 sg 2x2 pad 4 sw 1 st 2 | 1 | serial |
| 512x512x512 | f16 | 42.4 us | 45.1 us | 0.941 | 32x32x32 sg 2x2 pad 8 sw 1 st 2 | 1 | serial |
| 512x512x512 | f32 | 51.0 us | 54.1 us | 0.942 | 32x32x16 sg 2x2 pad 4 sw 1 st 2 | 1 | serial |
| 520x520x520 | f16 | 47.8 us | 53.0 us | 0.902 | 32x64x16 sg 2x2 pad 8 sw 1 st 2 | 3 | concurrent |
| 520x520x520 | f32 | 56.1 us | 59.2 us | 0.948 | 32x64x16 sg 2x2 pad 4 sw 1 st 2 | 3 | concurrent |
| 600x600x600 | f16 | 68.9 us | 77.2 us | 0.892 | 64x64x16 sg 2x2 pad 8 sw 1 st 2 | 3 | concurrent |
| 600x600x600 | f32 | 84.2 us | 91.0 us | 0.924 | 32x32x16 sg 2x2 pad 4 sw 1 st 2 | 1 | serial |
| 1000x1000x1000 | f16 | 285.8 us | 307.9 us | 0.928 | 64x64x16 sg 2x2 pad 8 sw 1 st 2 | 1 | serial |
| 1000x1000x1000 | f32 | 328.8 us | 340.8 us | 0.965 | 64x64x16 sg 2x2 pad 4 sw 1 st 2 | 1 | serial |
| 2048x2048x2048 | f16 | 2268.6 us | 2318.9 us | 0.978 | 64x64x16 sg 2x2 pad 8 sw 1 st 2 | 1 | serial |
| 2048x2048x2048 | f32 | 2520.1 us | 2578.7 us | 0.977 | 64x64x16 sg 2x2 pad 4 sw 1 st 2 | 1 | serial |
| 4096x4096x4096 | f16 | 18126.3 us | 18080.7 us | 1.003 | 64x64x16 sg 2x2 pad 8 sw 1 st 2 | 1 | serial |
| 4096x4096x4096 | f32 | 19970.3 us | 20331.4 us | 0.982 | 64x64x16 sg 2x2 pad 4 sw 1 st 2 | 1 | serial |
| 8x4096x4096 | f16 | 162.0 us | 122.0 us | 1.328 | 8x32x32 sg 1x4 pad 8 sw 1 st 2 | 1 | serial |
| 8x4096x4096 | f32 | 270.7 us | 240.6 us | 1.125 | 8x32x32 sg 1x4 pad 4 sw 1 st 2 | 1 | serial |
| 4096x4096x17 | f16 | 157.5 us | 162.5 us | 0.969 | 64x64x8 sg 2x2 pad 4 sw 1 st 2 | 1 | serial |
| 4096x4096x17 | f32 | 265.0 us | 268.9 us | 0.986 | 64x64x16 sg 2x2 pad 4 sw 1 st 2 | 1 | serial |

### The largest losses

| shape | prec | MPS | ours | MPS/ours | lost | threadgroups | plan |
|---|---|---|---|---|---|---|---|
| 23x32x3815 | f16 | 15.3 us | 77.2 us | 0.198 | 61.9 us | 1 | 32x32x32 sg=2x2, 1 pass(es) |
| 23x32x3815 | f32 | 16.2 us | 65.5 us | 0.248 | 49.3 us | 12 | 8x8x16 sg=1x1, 1 pass(es) |
| 1086x21x2551 | f16 | 50.0 us | 178.6 us | 0.280 | 128.6 us | 17 | 64x24x16 sg=2x1, 1 pass(es) |
| 142x35x2506 | f32 | 20.1 us | 69.2 us | 0.290 | 49.2 us | 10 | 32x32x16 sg=2x2, 1 pass(es) |
| 1086x21x2551 | f32 | 57.0 us | 187.5 us | 0.304 | 130.5 us | 17 | 64x24x16 sg=2x1, 1 pass(es) |
| 142x35x2506 | f16 | 18.8 us | 60.5 us | 0.310 | 41.8 us | 10 | 32x32x32 sg=2x2, 1 pass(es) |
| 1392x30x957 | f16 | 23.5 us | 71.5 us | 0.329 | 48.0 us | 22 | 64x32x16 sg=2x1, 1 pass(es) |
| 282x45x3926 | f32 | 40.7 us | 111.9 us | 0.364 | 71.2 us | 18 | 32x32x16 sg=2x2, 1 pass(es) |
| 282x45x3926 | f16 | 38.0 us | 100.6 us | 0.378 | 62.6 us | 18 | 32x32x32 sg=2x2, 1 pass(es) |
| 227x46x3540 | f32 | 37.4 us | 97.6 us | 0.383 | 60.2 us | 16 | 32x32x16 sg=2x2, 1 pass(es) |
| 318x22x2079 | f32 | 24.4 us | 63.0 us | 0.387 | 38.6 us | 10 | 32x32x16 sg=2x2, 1 pass(es) |
| 318x22x2079 | f16 | 23.0 us | 56.0 us | 0.412 | 32.9 us | 10 | 32x32x32 sg=2x2, 1 pass(es) |
| 479x40x3988 | f32 | 51.6 us | 123.1 us | 0.419 | 71.5 us | 30 | 32x32x16 sg=2x2, 1 pass(es) |
| 227x46x3540 | f16 | 35.9 us | 83.0 us | 0.432 | 47.1 us | 16 | 32x32x32 sg=2x2, 1 pass(es) |
| 479x40x3988 | f16 | 48.5 us | 109.0 us | 0.444 | 60.6 us | 30 | 32x32x32 sg=2x2, 1 pass(es) |
| 88x798x539 | f32 | 21.6 us | 47.4 us | 0.456 | 25.8 us | 26 | 64x64x16 sg=2x2, 3 pass(es) |
| 1392x30x957 | f32 | 35.2 us | 72.6 us | 0.484 | 37.4 us | 22 | 64x64x16 sg=2x2, 1 pass(es) |
| 1410x46x887 | f16 | 34.1 us | 68.1 us | 0.501 | 34.0 us | 23 | 64x64x16 sg=2x2, 1 pass(es) |
| 88x798x539 | f16 | 21.4 us | 40.3 us | 0.530 | 18.9 us | 26 | 64x64x16 sg=2x2, 3 pass(es) |
| 64x1462x37 | f32 | 5.6 us | 10.5 us | 0.534 | 4.9 us | 368 | 16x16x16 sg=1x1, 1 pass(es) |
| 28x2576x1193 | f32 | 51.4 us | 94.2 us | 0.545 | 42.9 us | 41 | 64x16x16 sg=2x1, 2 pass(es) |
| 834x18x394 | f16 | 11.0 us | 18.2 us | 0.600 | 7.3 us | 106 | 16x16x16 sg=1x1, 1 pass(es) |
| 28x2576x1193 | f16 | 48.2 us | 79.0 us | 0.610 | 30.8 us | 41 | 64x16x16 sg=2x1, 2 pass(es) |
| 254x45x533 | f32 | 12.5 us | 20.4 us | 0.613 | 7.9 us | 16 | 32x32x16 sg=2x2, 1 pass(es) |

### What the losses share

Grouping the 227 losing pairs by what they hold in common. `lost` is our time
minus MPS's, summed over the group; the share is of the sample's 3.20 ms.

| group | pairs | lost | share of lost time | median MPS/ours |
|---|---|---|---|---|
| fewer than 20 threadgroups | 31 | 0.87 ms | 27% | 0.66 |
| 20 to 39 threadgroups | 36 | 0.58 ms | 18% | 0.73 |
| 40 to 79 threadgroups | 39 | 0.47 ms | 15% | 0.84 |
| 80 threadgroups or more | 121 | 1.26 ms | 40% | 0.84 |
| inside 40 MFLOP | 133 | 0.61 ms | 19% | 0.80 |
| k of 32 or less | 25 | 0.11 ms | 3% | 0.80 |
| k of 64 or less | 57 | 0.26 ms | 8% | 0.80 |
| a side of 128 or less | 156 | 2.02 ms | 64% | 0.74 |
| a side of 128 or less, k past 256 | 76 | 1.87 ms | 59% | 0.68 |
| float16 | 118 | 1.72 ms | 54% | 0.78 |
| float32 | 109 | 1.45 ms | 46% | 0.82 |
| one dispatch | 196 | 2.51 ms | 79% | 0.81 |
| part passes | 29 | 0.59 ms | 19% | 0.79 |
| 64 by 64 block | 69 | 1.73 ms | 54% | 0.82 |
| 32 by 32 block | 70 | 0.86 ms | 27% | 0.76 |
| 8 by 8 or 16 by 16 block | 81 | 0.19 ms | 6% | 0.84 |

Two groups carry the losses, and they are different faults.

- **A grid too small to fill the machine.** Sixty percent of the lost time
  (1.91 ms) sits in the 106 losing pairs whose product runs fewer than 80
  threadgroups, where a block row reads the same slices of A and B as the block
  beside it and a handful of threadgroups cover none of the latency of a step.
  This is where the worst ratios live: 23x32x3815 at 0.198 on a single
  threadgroup in float16 (0.248 in float32), 1086x21x2551 at 0.280 and 0.304,
  142x35x2506 at 0.290 and 0.310, 88x798x539 at 0.456 and 0.530. Its shape
  signature is a side of 128 or less: 156 pairs, 64 percent of the lost time,
  median ratio 0.74, and with k past 256, 76 pairs at 59 percent and a median
  of 0.68. Fine blocks and part passes answer part of it (below); the rest
  needs the k dimension split across threadgroups, which no plan rule can do.
- **Everywhere else, ten to fifteen percent.** The 121 losing pairs whose grid
  fills the machine still read behind, median 0.84, and no single property
  sorts them: they are 40 percent of the lost time (1.26 ms) because there are
  so many, not because any one is expensive. Their cost is the k loop: a k that
  is not a multiple of the block's depth pads the last step, and sides that are
  not multiples of 64 leave a block row part empty. 110x3732x1928 at 0.751 folds
  a part block 46 rows wide into blocks 64 wide; 2638x417x1667 at 0.865 and
  3809x2012x34 at 0.652 pad the same way.

The next three levers, in the order the sample puts them: split k across
threadgroups for the single-block shapes (1086x21x2551 would go from 3.4 times
MPS to about 1.5 if the missing parallelism were recovered at MPS's rate);
narrow the k-step padding; and stop folding part blocks into the coarse block
when the padded share of C's area passes ten percent, which the sample reads on
13 shapes with a side past 1500.

### The finer block for a product whose grid is short

The first lever the plan can pull itself, and what `bm_gemm_choose` now does:
past `BM_GEMM_TINY_FLOPS`, a product whose chosen tile has both sides above 16
(leaving the dedicated 8-row and 8-column skinny blocks untouched) and whose
grid holds fewer than `BM_GEMM_FEW_BLOCKS` (40) threadgroups takes the 32 by 32
block, narrowed to 16 by 32 when `m <= 16` or 32 by 16 when `n <= 16`, and
halves again to 16 by 16 when that finer grid still falls below
`BM_GEMM_FEW_GRID` (20). A product spanning more than one block on both sides
whose A or B exceeds `BM_GEMM_FEW_BYTES` (16 MiB) keeps the coarse block so the
finer grid does not re-read a DRAM-resident operand more often.

Three measurements set those bounds:
- **40 blocks (two per GPU core).** Extending the bound to 60 or 80 blocks
  caught near-square and thin-edge shapes where `bm_gemm_plan_make` already
  ran narrow concurrent passes: 400x600x200 (70 blocks) lost 12.9 percent in
  float16, 272x600x200 (50) lost 10.6 percent, 336x600x200 (60) lost 6.7
  percent, and 12x3976x662 (63) lost 31.2 percent. Below 40 blocks the GPU is
  genuinely short of threadgroups.
- **Narrowing `m <= 16` or `n <= 16` to 16.** Without it, 32 by 32 padded 12
  to 16 rows up to 32 while the coarse plan narrowed them to 16 by 64; with
  16 by 32 and 32 by 16, all eight random shapes tested with a side of 9 to 16
  ran 15 to 40 percent faster (`1973x12x1688` f16 93.3 to 56.5 us,
  `9x682x3996` f32 223.5 to 141.9 us).
- **16 MiB operand cap on both A and B, and leaving `<= 16` tiles alone.**
  Without the `tile.bm <= 16 || tile.bn <= 16` guard, `8x512x10000` lost 42.9
  percent in float16 by replacing `8x32x32` with `16x16x32`. Without the
  symmetric A/B cap, float32 `97x2343x3284` (B 30.8 MiB), `2343x97x3284` (A
  30.8 MiB), and `1801x72x2835` (A 19.5 MiB) all ran 6 to 9 percent slower on
  the finer grid.

Alternating this change's Release binary and main's per shape (GPU timestamps,
`P15` only): of the 20 survey pairs the final rule reaches, 19 run faster and
1 is level (the nine fixed shapes do not change plan):

| shape | prec | main | this change | main/ours |
|---|---|---|---|---|
| 1086x21x2551 | f16 | 179.2 us | 73.3 us | 2.45 |
| 1392x30x957 | f16 | 71.4 us | 30.8 us | 2.32 |
| 1086x21x2551 | f32 | 188.9 us | 83.2 us | 2.27 |
| 1392x30x957 | f32 | 72.5 us | 33.8 us | 2.14 |
| 282x45x3926 | f16 | 100.6 us | 54.3 us | 1.85 |
| 88x798x539 | f32 | 47.2 us | 25.5 us | 1.85 |
| 227x46x3540 | f16 | 83.0 us | 47.1 us | 1.76 |
| 88x798x539 | f16 | 40.1 us | 23.8 us | 1.68 |
| 1410x46x887 | f16 | 69.0 us | 42.3 us | 1.63 |
| 1410x46x887 | f32 | 68.0 us | 45.4 us | 1.50 |
| 60x1753x1203 | f16 | 86.1 us | 63.4 us | 1.36 |
| 60x1753x1203 | f32 | 89.6 us | 69.8 us | 1.28 |
| 1031x112x329 | f16 | 29.8 us | 24.0 us | 1.24 |
| 247x548x171 | f16 | 19.6 us | 16.6 us | 1.18 |
| 282x45x3926 | f32 | 111.4 us | 95.7 us | 1.16 |
| 516x203x2846 | f16 | 173.7 us | 150.1 us | 1.16 |
| 227x46x3540 | f32 | 97.5 us | 85.2 us | 1.14 |
| 1031x112x329 | f32 | 29.2 us | 25.8 us | 1.13 |
| 247x548x171 | f32 | 18.9 us | 17.4 us | 1.09 |
| 516x203x2846 | f32 | 177.0 us | 176.2 us | 1.00 |

On a separate seeded random sample of 24 changed shapes under the final rule
(seed 5154, 12 float16 and 12 float32, including 16 shapes at 25 to 39 blocks
and 8 with a side of 9 to 16), all 24 ran faster than main (0.518 to 0.899 of
main's time; earlier random draws reached 4.36x on `25x607x2800` f16 and 2.64x
on `25x546x3874` f32). One adversarial short-k narrow-edge shape
(`208x528x200`, 36 blocks, 16-wide remainders on both sides) read 3.3 percent
slower in float16 (16.79 to 17.35 us) while running 9.9 percent faster in
float32 (18.96 to 17.08 us); `144x600x200` read level in both precisions.

The shapes it does not reach that the group table names are the ones inside
`BM_GEMM_TINY_FLOPS`, whose block the dispatch and the block prologue already
size (142x35x2506 keeps 32 by 32 at 69.5 us, where 16 by 16 reads 59.8), and
those whose C matrix is too small to fill the GPU even at fine blocks:
23x32x3815 holds one 32 by 32 block in float16 and twelve 8 by 8 blocks in
float32, and only splitting k recovers the missing parallelism.

### Splitting k for small-C, long-k shapes

When C holds fewer than `BM_GEMM_SPLITK_MAX_GROUPS` (80) blocks and k is long
enough to amortize a reduction pass, the planner divides k into `plan->splits`
contiguous slices aligned to `tile.bk` and runs two dispatches inside one
serial `MTLComputeCommandEncoder` (no extra command buffer; `plan->concurrent`
stays 0):

1. **Partial sums (`BM_GEMM_SPLIT_K`).** Dispatches `(groups, splits, 1)`
   threadgroups. Slice `s` walks `[k_start, k_end)` in balanced `tile.bk` steps
   (with the last slice handling any partial remainder and empty slices writing
   0) and writes its **float32** partial sums directly to
   `scratch + s * (m * n)` in row-major order for both float16 and float32
   inputs, keeping full float32 accumulation for float16. Because `k_start` is
   a multiple of `tile.bk` (which is a multiple of 8), 16-byte staged loads
   (`pad == 8`) remain aligned whenever `k % 8 == 0` and `n % 8 == 0`.
2. **Reduction (`gemm_reduce`).** Sums the `splits` float32 partial slices per
   element in deterministic slice order `0..splits-1` (compiled with
   `MTLMathModeSafe`) and writes the final `float` or `half` to C. The private
   scratch buffer (`bm_gemm_scratch_bytes`) is allocated once during
   preparation and reused across timed calls.

Measurements from sweeping `splits` in `{1, 2, 4, 8, 16, 32, 64}` and tiles set
the rule in `src/gemm_plan.c`:

- **Two occupancy regimes.** Below `BM_GEMM_SPLITK_CORES` (20) blocks, GPU
  cores sit idle and k-splitting pays from `k >= 512` up (`23x32x512` 1.54 to
  1.71x, `64x64x512` 1.30 to 1.38x, `142x35x512` 1.30 to 1.56x, while `k <= 256`
  ties or loses to the ~3 us reduction dispatch). From 20 to 79 blocks all 20
  cores are active and splitting only adds wave occupancy; exact-multiple tiles
  like `192x192` and `256x256` lose at `k <= 1024`, tie near `k = 1536`, and
  win cleanly from `k >= 2000` (`256x256x2048` +12 to 13 percent, `256x256x4096`
  +23 to 24 percent, `479x40x3988` 1.96 to 1.98x).
- **L2 scratch cap, slice depth, and DRAM guards.** Scratch is capped at
  `BM_GEMM_SPLITK_SCRATCH_MAX` (2 MiB, inside the ~6.7 MiB shared L2; 8 MiB
  spills L2 and jumps `256x256x256` from 30.7 to 60.7 us). Slices take power-of-
  two counts up to 32 targeting 256 total threadgroups with at least
  `max(96, 3 * bk)` elements of k per slice. From 20 blocks up, coarse 64 by 64
  narrow-edge multi-pass shapes and DRAM-bound shapes with an operand past
  `BM_GEMM_FEW_BYTES` (16 MiB) stay unsplit (`1152x72x3900` f32 lost 23 percent
  if folded and split, `8x2048x4096` f32 lost 5 percent). Skinny 8-row/8-column
  grids of 40 to 79 blocks require `k >= 3000`, as do float32 skinny `m <= 8`
  grids from 28 blocks up (`8x1024x2000` lost 11.1 percent and `8x1248x2048`
  16.4 percent once `B` exceeded the 6.7 MiB L2 at `k < 3000`, while
  `8x768x2000` at 24 blocks gained 11.1 percent, `8x1024x3000` gained 9.8
  percent, and float16 gained 11 to 42 percent across the same band).
- **Single folded pass and tile retention.** Because split-K runs serially,
  auto folds part passes into one Pass-1 dispatch (26 to 59 percent faster than
  serial part passes on `70x70x3988`, `100x40x3988`, `142x35x2506`, and
  `479x40x3988`). With split-K active, `< 20`-block shapes past 40 MFLOP
  (which always have `k >= 1028` and `C <= 76 KiB`) keep 32 by 32 (or 16 by 32
  / 32 by 16 for a side of at most 16) rather than halving to 16 by 16, gaining
  13 to 61 percent in float32 (`128x128x4096` 37.3 vs 56.0 us, `282x45x3926`
  44.3 vs 53.2 us). Tiny float16 products with `m <= 16 && n <= 16 && k > 256`
  take 16 by 16 by 32 instead of 32 by 32 by 32 (`16x16x4096` 9.1 vs 11.8 us).

Interleaved A/B against a fresh Release binary of main before split-K
(`clock=gpu_timestamps`, `P15` only, 5 to 6 readings per side, `1024x1024x1024`
control at 1.000x in both precisions): all 28 target pairs run 1.23x to 10.59x
faster than before, and 22 of 28 beat `MPSMatrixMultiplication` outright (up to
2.48x):

| shape | prec | before | now | MPS | before/now | MPS/before | MPS/now |
|---|---|---:|---:|---:|---:|---:|---:|
| 23x32x3815 | f16 | 77.38 us | **11.25 us** | 15.69 us | 6.88x | 0.203 | **1.394** |
| 23x32x3815 | f32 | 65.40 us | **11.83 us** | 16.79 us | 5.53x | 0.257 | **1.419** |
| 142x35x2506 | f16 | 60.98 us | **21.70 us** | 22.46 us | 2.81x | 0.368 | **1.035** |
| 142x35x2506 | f32 | 69.48 us | **22.65 us** | 23.71 us | 3.07x | 0.341 | **1.047** |
| 318x22x2079 | f16 | 55.38 us | **21.48 us** | 23.15 us | 2.58x | 0.418 | **1.078** |
| 318x22x2079 | f32 | 62.98 us | **22.29 us** | 24.40 us | 2.83x | 0.387 | **1.094** |
| 479x40x3988 | f16 | 110.25 us | **56.33 us** | 52.29 us | 1.96x | 0.474 | 0.928 |
| 479x40x3988 | f32 | 122.62 us | **62.00 us** | 55.48 us | 1.98x | 0.452 | 0.895 |
| 282x45x3926 | f16 | 54.35 us | **41.40 us** | 37.94 us | 1.31x | 0.698 | 0.916 |
| 282x45x3926 | f32 | 95.94 us | **44.25 us** | 40.62 us | 2.17x | 0.423 | 0.918 |
| 227x46x3540 | f16 | 47.38 us | **34.54 us** | 36.02 us | 1.37x | 0.760 | **1.043** |
| 227x46x3540 | f32 | 85.53 us | **37.29 us** | 37.50 us | 2.29x | 0.438 | **1.006** |
| 1086x21x2551 | f16 | 73.88 us | **47.85 us** | 50.23 us | 1.54x | 0.680 | **1.050** |
| 1086x21x2551 | f32 | 83.42 us | **51.71 us** | 57.12 us | 1.61x | 0.685 | **1.105** |
| 64x64x4096 | f16 | 60.31 us | **14.92 us** | 23.17 us | 4.04x | 0.384 | **1.553** |
| 64x64x4096 | f32 | 82.29 us | **21.42 us** | 24.38 us | 3.84x | 0.296 | **1.138** |
| 128x128x4096 | f16 | 44.17 us | **32.91 us** | 42.76 us | 1.34x | 0.968 | **1.299** |
| 128x128x4096 | f32 | 78.96 us | **37.33 us** | 44.88 us | 2.12x | 0.568 | **1.202** |
| 16x16x4096 | f16 | 96.21 us | **9.08 us** | 22.50 us | 10.59x | 0.234 | **2.477** |
| 16x16x4096 | f32 | 68.12 us | **10.38 us** | 23.62 us | 6.57x | 0.347 | **2.277** |
| 32x64x3000 | f16 | 45.88 us | **11.38 us** | 14.44 us | 4.03x | 0.315 | **1.269** |
| 32x64x3000 | f32 | 61.98 us | **11.81 us** | 14.79 us | 5.25x | 0.239 | **1.252** |
| 8x512x10000 | f16 | 93.98 us | **32.67 us** | 53.75 us | 2.88x | 0.572 | **1.645** |
| 8x512x10000 | f32 | 145.46 us | **84.81 us** | 72.88 us | 1.72x | 0.501 | 0.859 |
| 512x8x10000 | f16 | 54.60 us | **43.06 us** | 66.48 us | 1.27x | 1.217 | **1.544** |
| 512x8x10000 | f32 | 134.65 us | **84.76 us** | 143.62 us | 1.59x | 1.067 | **1.694** |
| 256x256x4096 | f16 | 113.75 us | **92.40 us** | 109.02 us | 1.23x | 0.958 | **1.180** |
| 256x256x4096 | f32 | 134.85 us | **109.23 us** | 114.50 us | 1.24x | 0.849 | **1.048** |

Across 60,000 random shapes (120,000 pairs) comparing the old and new planner
side by side, all 13 fixed shapes stay unchanged (`splits == 1`, level in A/B)
and every invariant holds (`pad=8` alignment, `concurrent == 0` when split,
scratch within 2 MiB, `bm_gemm_plan_cover` unsplit). On 16 seeded random shapes
reaching `splits > 1` (seed 5353), all 32 `(shape, precision)` pairs run 1.35x
to 8.28x faster than before. On a second seeded random sample of 28 changed
pairs spanning all planner categories (seed 5354), 27 run 1.13x to 8.85x faster
and one triple-boundary 72-block 64 by 64 shape near the 2 MiB scratch cap
(`356x729x2092`, scratch 2.08 MB, `splits = 2`) reads level (+1.1 percent in
float32, +1.8 percent in float16). Adversarial boundary checks (`16x16x300` f16
1.79x, `65x65x512` f16 1.56x, `72x576x10000` f32 1.48x, `256x640x4096` 1.44 to
1.47x, `16x960x4500` 1.99x) all win.

### Short-k tails, vectorized edge I/O, thin-side grids, and 48-wide part tiles

With small-grid occupancy addressed by finer blocks and split-K, the next
largest gaps against `MPSMatrixMultiplication` fell into two buckets: short-k /
unaligned edge I/O overhead and rectangular / thin-side fold padding.

**Kernel changes (`src/gpu_gemm.h`, `src/gpu_gemm.m`).** Both changes are gated
behind pass-variant flags in `bm_gemm_pass_variant` so whole-multiple passes
(`rows % bm == 0`, `cols % bn == 0`, `k % bk == 0`, `n % 8 == 0`) compile the
same minimal shader as before:

- **Vectorized edge I/O (`BM_GEMM_EDGE_VEC`).** Previously, the float16
  threadgroup-staged epilogue (`store_band`) fell back to 2-byte scalar stores
  whenever `s.n % 8 != 0` (~87.5% of random widths), making `3809x2012x34`
  float16 slower than float32 (172.7 vs 148.0 us). Adding a `packed_half4`
  (`GEMM_P4`, 2-byte aligned) interior-column path (`c0 + GEMM_BN <= s.n`) cuts
  float16 `3809x2012x34` to 133 us by itself (+30%) and lifts ragged float16
  shapes (`513x513x17`, `700x500x40`, `550x550x20`) by 4 to 7%. On two-stage
  tiles with `bm >= 32` or `bn >= 32`, `load_vec` also issues `LOAD_FAST`
  whenever `col + GEMM_VEC <= cols` (keeping the scalar loop only for the
  straddling vector) and returns `TV(0)` early past `rows`/`cols`, adding 1 to
  8% across ragged shapes while keeping single-stage tiny tiles and
  whole-multiple passes (`2048x2048x16` at 0.998 to 0.999x) untouched.
- **Short-k tail trimming (`BM_GEMM_EDGE_K`).** When `tile->bm >= 32`,
  `tile->bn >= 32`, `tile->bk > 8`, `k <= 128`, and `1 <= k % bk <= bk - 8`,
  the kernel guards `GEMM_MULTIPLY_SUMS` with `if (kk == 0 || k0 + kk < s.k)`
  (or `< k_end` under split-K) so empty 8-element k slices on the final step
  are skipped without altering float32 accumulation order. Gating to `k <= 128`
  keeps long-k shapes from losing compiler load/FMA pipelining (an ungated
  guard lost 4 to 11% on `k ~ 900..4000`), while lifting short-k float32 shapes
  (`3809x2012x34`, `2048x2048x34/40/50`, `4096x4096x40`) by 5 to 10%.

**Planner changes (`src/gemm_plan.h`, `src/gemm_plan.c`):**

- **Large-grid float16 short-k (`BM_GEMM_SHORT_K_F16 = 60`,
  `BM_GEMM_SHORT_K_BLOCKS = 196`).** In float32, `64x64x16` with
  `BM_GEMM_EDGE_K` beats `64x64x8` at every `k` from 17 to 72. In float16,
  `64x64x8` wins past `k = 32` up to `k = 60` on grids of at least 196 coarse
  blocks whenever `k % 16 != 0` because `bk <= 8` halves k-padding and writes C
  in a single 64-row epilogue band (`3809x2012x34` 172.8 to 120.8 us,
  `1024x1024x37` 27.1 to 21.4 us, `2048x2048x34/40/50` +16 to +23%,
  `4096x4096x40` +19%, `2048x2048x49` +18%). At `k = 48` (`k % 16 == 0`),
  `64x64x16` has zero k-padding and zero ragged k-loads and beats `64x64x8` by
  1.0 to 3.9% (`896x896x48`, `2000x2000x48`, `2048x2048x48`, `4096x4096x48`),
  so `k % 16 == 0` stays on `bk = 16`, as do smaller grids (`< 196` blocks) and
  `m, n <= 512`.
- **Tiny-FLOP short-k and thin long-k.** Inside `BM_GEMM_TINY_FLOPS`, a
  16 by 16 grid takes single-stage `16x16x8` when `k <= 96` in float32 or
  `k <= 64` with `1 <= k % 16 <= 8` in float16 (`64x1462x37` +10.3% f16,
  +31.8% f32). When a thin side of 9 to 32 opposite a side past 512 falls
  inside `BM_GEMM_TINY_FLOPS` only because of its narrow side (with `k >= 64`
  for `fine.bm == 16` or `k >= 128` for `fine.bm == 32`, never displacing
  `8x8`), the planner selects a 4-simdgroup `32x16` or `16x32` block
  (`bk = 32` in float16 when `k >= 128` or `k % 32 == 0`, else `16`), cutting
  `834x18x394` by 1.59x in float16 and 1.46x in float32.
- **One-block-thin grids past 40 blocks and concurrent single-edge split.**
  When `rows == 1 && m <= 32` or `cols == 1 && n <= 32`, `grid_tile` narrows a
  coarse tile to `32x32` (or `16x32` / `32x16` when the thin side is at most
  16) even at 40 or more coarse blocks, doubling wave count without re-reading
  the wide operand. In `bm_gemm_plan_make`, a one-block-tall or one-block-wide
  grid of at least 20 blocks (`tile->bm > 8 && tile->bn > 8`, leaving 8-tall
  skinny tiles alone) splits out its single narrow edge threadgroup
  concurrently (`28x2576x1193` 1.63x f16 / 1.76x f32, reaching 1.002x MPS in
  f16; `12x3976x662` 1.30x / 1.25x, beating MPS in both; `16x3400x400` 1.26x /
  1.20x, 1.25x / 1.10x MPS).
- **48-wide part tiles for 33 to 48 edges on 64 by 64 grids.** Because 48 is a
  multiple of 16, `48x64` and `64x48` keep `sg = 2x2` (128 threads, 12 sums per
  simdgroup) while trimming 25% of the edge's compute. `bm_gemm_plan_make`
  enables concurrent part passes for 64 by 64 grids past `BM_GEMM_TINY_FLOPS`
  when a 2-block side carries a 33 to 48 edge (`f16`, or `k >= 200`/`256` in
  `f32`), or in float16 when `fold_blocks >= 120` and
  `pad_share >= BM_GEMM_WIDE_PARTS_PAD` (`110x3732x1928` drops from
  342.5/368.3 us to 267.0/294.3 us, avoiding the 116-to-118-block wave step and
  trimming row-1 compute; `2638x417x1667` f16 gains 6.0%; `1000^3` and
  `< 120`-block shapes like `939x302x2662` keep folding).
- **Thin 17 to 48 sides on 32 by 32 grids.** Under split-K, narrowing a 33 to
  48 side to `32x24` (`sg = 2x1`) or `24x32` (`sg = 1x2`) keeps the same
  2-block count and operand reuse while cutting a quarter of the padded area
  (`479x40x3988` 1.22x / 1.20x, beating MPS at 1.13x / 1.08x; `282x45x3926`
  1.15x / 1.11x, beating MPS at 1.06x / 1.02x). Without split-K and when the
  wide operand fits inside `BM_GEMM_L2_BYTES` (6 MiB), a folded `n` in 33 to 48
  (guarded so shapes whose `32x32` plan already splits into a narrow `32x8`
  pass like `674x36x1844` f16 stay on `32x32`) narrows to `32x16` (`sg = 2x1`,
  `1410x46x887` 1.16x / 1.14x), and a 20 to 48 block grid with a 17 to 32 side
  narrows to `32x16` or `16x32` (`sg = 2x2`, `1392x30x957` 1.10x / 1.05x,
  `1536x32x600` 1.10x / 1.06x). Above 48 blocks (`g32 = 49..59`), doubling the
  grid spills past 5 waves of 20 cores and loses up to 9.0% in float32
  (`1664x32x600` +9.0%, `32x1664x600` +8.2%, `1888x32x600` +7.7%,
  `32x1850x800` +4.4%), so grids past 48 blocks keep `32x32` (gaining 1.5 to
  4.6% from `BM_GEMM_EDGE_VEC` on ragged shapes like `1681x32x488` and
  `24x1664x600`).

Interleaved P15 A/B against a fresh Release binary of `main` prior to these
changes (`clock=gpu_timestamps`, `P15 >= 50%`, 5 alternating sweeps per side,
`1024x1024x1024` control at `1.000x` to `1.002x`):

| shape | prec | before | now | MPS | before/now | MPS/now |
|---|---|---:|---:|---:|---:|---:|
| 64x1462x37 | f16 | 8.00 us | **7.25 us** | 5.62 us | 1.103x | 0.776 |
| 64x1462x37 | f32 | 9.50 us | **7.21 us** | 5.88 us | 1.318x | 0.815 |
| 3809x2012x34 | f16 | 172.65 us | **121.48 us** | 109.12 us | 1.421x | 0.898 |
| 3809x2012x34 | f32 | 147.96 us | **136.38 us** | 125.65 us | 1.085x | 0.921 |
| 834x18x394 | f16 | 18.25 us | **11.50 us** | 10.33 us | 1.587x | 0.899 |
| 834x18x394 | f32 | 18.75 us | **12.88 us** | 11.25 us | 1.456x | 0.874 |
| 2048x2048x34 | f16 | 82.88 us | **67.38 us** | 62.46 us | 1.230x | 0.927 |
| 2048x2048x34 | f32 | 84.25 us | **78.33 us** | 67.96 us | 1.076x | 0.868 |
| 2048x2048x40 | f16 | 75.51 us | **65.00 us** | 62.62 us | 1.162x | 0.963 |
| 2048x2048x40 | f32 | 85.17 us | **77.50 us** | 68.27 us | 1.099x | 0.881 |
| 2048x2048x50 | f16 | 101.46 us | **85.92 us** | 80.08 us | 1.181x | 0.932 |
| 2048x2048x50 | f32 | 102.79 us | **97.50 us** | 87.50 us | 1.054x | 0.897 |
| 1024x1024x37 | f16 | 27.12 us | **21.38 us** | 20.62 us | 1.269x | 0.965 |
| 1024x1024x37 | f32 | 29.75 us | **28.33 us** | 26.25 us | 1.050x | 0.926 |
| 4096x4096x40 | f16 | 272.10 us | **229.25 us** | 216.29 us | 1.187x | 0.943 |
| 4096x4096x40 | f32 | 301.50 us | **282.35 us** | 285.50 us | 1.068x | **1.011** |
| 28x2576x1193 | f16 | 78.81 us | **48.38 us** | 48.46 us | 1.629x | **1.002** |
| 28x2576x1193 | f32 | 94.12 us | **53.50 us** | 51.65 us | 1.759x | 0.965 |
| 12x3976x662 | f16 | 31.58 us | **24.33 us** | 25.12 us | 1.298x | **1.033** |
| 12x3976x662 | f32 | 33.25 us | **26.71 us** | 29.12 us | 1.245x | **1.090** |
| 16x3400x400 | f16 | 17.12 us | **13.62 us** | 17.00 us | 1.257x | **1.248** |
| 16x3400x400 | f32 | 19.33 us | **16.08 us** | 17.71 us | 1.202x | **1.101** |
| 110x3732x1928 | f16 | 342.50 us | **267.00 us** | 253.50 us | 1.283x | 0.949 |
| 110x3732x1928 | f32 | 368.25 us | **294.33 us** | 275.12 us | 1.251x | 0.935 |
| 2638x417x1667 | f16 | 636.62 us | **600.65 us** | 550.83 us | 1.060x | 0.917 |
| 2638x417x1667 | f32 | 664.56 us | 664.04 us | 625.81 us | 1.001x | 0.942 |
| 1392x30x957 | f16 | 30.75 us | **28.25 us** | 23.00 us | 1.088x | 0.814 |
| 1392x30x957 | f32 | 33.88 us | **32.25 us** | 34.29 us | 1.050x | **1.063** |
| 1410x46x887 | f16 | 42.33 us | **36.75 us** | 33.81 us | 1.152x | 0.920 |
| 1410x46x887 | f32 | 45.42 us | **40.23 us** | 43.46 us | 1.129x | **1.080** |
| 479x40x3988 | f16 | 56.38 us | **46.29 us** | 52.40 us | 1.218x | **1.132** |
| 479x40x3988 | f32 | 61.96 us | **51.50 us** | 55.40 us | 1.203x | **1.076** |
| 282x45x3926 | f16 | 41.25 us | **35.79 us** | 38.06 us | 1.152x | **1.063** |
| 282x45x3926 | f32 | 44.25 us | **39.75 us** | 40.71 us | 1.113x | **1.024** |

Nearby short-k shapes (`4096x4096x17`, `4096x4096x24`, `513x513x17`,
`700x500x40`, `550x550x20`) run level in float32 (`1.003x` to `1.012x`) and
level to `+7.2%` faster in float16 (`0.997x` to `1.072x`). Across 60,000
log-uniform random shapes (120,000 pairs, seed 5456) comparing every pass of
the old and new planners side by side, 0 of 26 fixed-shape pairs change,
19,005 of 120,000 random pairs (15.84%) change across 11 plan categories, and 0
invariant violations occur. In interleaved P15 A/B, all fixed shapes plus
`2048x2048x16`, `8x1024x1024`, and `512x512x40` read level to `+1.6%`
(`1000^3` gaining 1.5 to 1.6%, `4097^3` f16 gaining 0.5% to 1.031x MPS). Across
64 pairs from 26 stratified seed-5455 random shapes plus 6 boundary checks
(`0.994x` to `1.553x`), 33 fresh seed-5456 random pairs spanning all 11 changed
categories, and 66 adversarial boundary checks (including `k = 48`, large-operand
`one_thin` up to `1.85x`, short-k `rect_part48`, and `g32 = 36..59` after
capping at `<= 48`), zero regressions remain (worst `1.008x` time ratio on
`32x1888x600` f32).

### Post-tuning 258-pair MPS survey, k-loop pipelining, and wide unaligned float16 staging

Re-running the exact 258-pair seed-51 survey (120 log-uniform shapes in
16..4096 generated with `awk` `srand(51)` plus the 9 fixed shapes, both
float16 and float32, `clock=gpu_timestamps`, `P15 >= 50%` only, strict float32
accumulation `bound=acc_f32`) after the split-K, short-k, and thin-side changes
showed that total lost time across `> 3%` losers had fallen 61.2% (3.173 ms to
1.230 ms), while `>= 80`-threadgroup shapes now carried 74.1% of remaining lost
time (0.911 ms across 120 pairs, with 64 by 64 blocks alone at 0.867 ms /
70.5%) and split-K (`splits > 1`) had 0 losing pairs.

**Kernel changes (`src/gpu_gemm.h`, `src/gpu_gemm.m`).** Both optimizations are
gated behind pass-variant flags in `bm_gemm_pass_variant` and keep strict
float32 accumulation (`bound=acc_f32`) for every float16 and float32 pass:

- **Branch-free interior k-loop and cross-slice `simdgroup_load` pipelining
  (`BM_GEMM_FAST_K`).** On 2-stage tiles with `bm >= 16`, `bn >= 16`, `k > 32`,
  and `BM_GEMM_EDGE_K == 0`, interior blocks (`inside_m && inside_n`, plus the
  per-vector interior loop when `BM_GEMM_RAGGED` is set) execute a branch-free
  `full_steps` loop before handing off to the generic tail step. On aligned
  whole-multiple 64 by 64 float16 tiles (`A_VECS == 1 && B_VECS == 1`,
  `pad == 8`, non-split, non-ragged, `BM_GEMM_EDGE_VEC == 0`), unrolling the
  two ping-pong stages 2x avoids stage toggle overhead (`1024^3` 296.7 us,
  `2048^3` 2275.2 us, `4096^3` 17776.5 us = `1.017x` MPS). Whenever
  `A_VECS > 1 || B_VECS > 1` (all float32 64 by 64 by 16 tiles and unaligned
  float16 tiles), 2x stage unrolling or pointer mutation pushed register
  pressure over a cliff (`4096^3` float32 lost 2.1% and unaligned float16 lost
  3.5%), so all other `BM_GEMM_FAST_K` passes keep a 1x `current ^= 1` loop
  with zero-extra-accumulator cross-slice `simdgroup_load` pipelining
  (`GEMM_MULTIPLY_ALL_KK`, double-buffering `b0`/`b1` and reloading `a_i` for
  `kk + 8` immediately after the last `j` FMA uses it). Gating `k > 32` avoids
  prologue overhead on short-k shapes (`2048x2048x16` float16 stays at
  `1.061x` MPS), and `bm >= 16 && bn >= 16` leaves 8-wide skinny tiles on the
  exact prior shader.
- **Wide unaligned float16 staging (`BM_GEMM_WIDE_STAGE`, `BM_GEMM_ALIGN_A8`,
  `BM_GEMM_ALIGN_B8`).** All six largest non-fixed float16 survey losses had
  `k % 8 != 0 || n % 8 != 0` and fell back to `pad = 4` (`A_VECS = 2`,
  `B_VECS = 2`). Above `BM_GEMM_TINY_FLOPS` on tiles with `pad == 4`,
  `bm >= 32`, `bn >= 32`, and `bk % 8 == 0 && bn % 8 == 0` (when
  `pad_smem = 8` fits `BM_GEMM_THREADGROUP_BYTES`), the kernel stages 8 halfs
  per thread into an 8-padded threadgroup buffer using 16-byte `half8` loads on
  whichever operand is 8-aligned (`k % 8 == 0` for A, `n % 8 == 0 && col0 % 8 == 0`
  for B) and two `packed_half4` loads on any unaligned operand, while keeping
  `tile->pad == 4` in `bm_gemm_plan`. Combined with `BM_GEMM_FAST_K`, this
  lifts the top six unaligned float16 survey shapes by 3.0 to 5.4%.

**Rejected kernel and tile levers (measured on P15, not kept).**

- **Transposed A stage** (`bk x (bm + pad)` with `simdgroup_load(..., true)`):
  2.6 to 7.6% slower across both precisions due to scatter store overhead.
- **Direct device `simdgroup_load` without threadgroup staging**: 3.5 to 46.1%
  slower across `256^3..2048^3` (`512^3` -46.1%, `256^3` -12.8%, `1024^3`
  -7.8%, `2048^3` -6.9%).
- **Epilogue barrier trim and `float4` reads in `store_band`**: 0.0 to 1.3%
  slower.
- **Standalone inner-loop schedules without `BM_GEMM_FAST_K`** (register
  double-buffered `b`, preload-all `a`/`b`, `b`-outer, interleaved `a`/`b`):
  -1.4% to +0.9%; only the zero-extra-accumulator cross-slice pipeline won
  consistently.
- **Swizzle `2, 4, 8`** on `1024^3..4096^3` (both precisions): flat within
  0.1%.
- **Wider or deeper tiles** (`128x64x16`, `64x128x16`, `64x64x32` 1/2-stage,
  `32x64x32`, `64x32x32`, `64x64x16` 1-stage or `pad = 0`): all slower than
  the planner's selection across `256^3..4096^3`.

**Planner changes (`src/gemm_plan.h`, `src/gemm_plan.c`):**

- **40 to 79 block coarse grids (`BM_GEMM_MID_EDGE = 25`) and concurrent
  32 by 32 narrow-edge splits (`BM_GEMM_NARROW32_PAD = 0.10`).** In
  `grid_tile`, coarse 64 by 64 grids below 80 blocks halve to 32 by 32 on
  2-block-thin shapes (`rows == 2 || cols == 2`, `f32` or `k > 128`, keeping
  exact-multiple `m == 128`/`n == 128` float32 grids from 60 blocks up with
  operands past `BM_GEMM_L2_BYTES` such as `128x2400x1600` on 64 by 64) and on
  at least 3 by 3 grids (`f32` or `k > 256`) whose edges are 0 or at least 25
  wide (keeping narrow edges like `272x600` and `400x600` on 64 by 64, and
  requiring both operands inside `BM_GEMM_L2_BYTES` from 60 blocks up so
  DRAM-streaming `939x302x2662` float32 stays on 64 by 64). In
  `bm_gemm_plan_make`, 2-stage 32 by 32 tiles past `BM_GEMM_TINY_FLOPS` with a
  narrow edge, at least 10% padded area, and operands inside
  `BM_GEMM_FEW_BYTES` split their edge passes concurrently (`346x666x1886`
  +21.1% / +16.9%, `106x1310x926` +20.5% / +24.7%, `73x1426x296` +29.8% /
  +32.3%, `516x203x2846` +9.8% / +15.7%, `208x528x200` +19.3% / +15.0% beating
  MPS in float16).
- **Low-block float16 `16x16x32` and float32 split-K thresholds.** Inside
  512 by 512, float16 grids up to 30 blocks of 32 take `16x16x32` (`sg = 2x2`)
  for `k` in `160..511` below 20 blocks and `160..1024` from 20 blocks up
  (leaving all existing `k >= 512` `< 20`-block split-K shapes untouched, where
  8-way split-K on `32x32x32` beats unsplit ragged `16x16x32` by 13 to 18.5% on
  `110x110x1000` and `100x120x1000`), cutting `26x47x356` by 39.4%,
  `19x133x333` by 37.3%, and `123x139x825` by 38.5% (all beating MPS by 1.13x
  to 1.14x). In float32, lowering split-K `min_k` to 300 for idle `< 20`-block
  grids and 1-simdgroup `8x8x16` grids below 80 blocks (with `min_slice = 64`
  for `k < 512` on tiny grids) and to 700 for 20 to 25 block grids lifts
  `26x47x356` by 23.6%, `19x133x333` by 17.9%, `123x139x825` by 23.6%, and
  `51x33x975` by 57.2%.
- **Tiny-FLOP thin sides and light short-k float32 (`BM_GEMM_SHORT_K_F32 = 60`,
  `BM_GEMM_SHORT_K_F32_FLOPS = 80000000`).** Inside `BM_GEMM_TINY_FLOPS`,
  4-simdgroup `16x32` / `32x16` widens from thin sides `<= 32` to `<= 80` when
  `fine.bm == 16 && fine.bk == 16 && k >= 32` (`59x652x106` +19.2% / +20.1%,
  `531x48x275` +19.2% / +21.7%), and from `k >= 24` on thin sides `<= 32` when
  `bk = 16` leaves no wasted 8-slice tail (`k % 16 == 0 || k % 16 > 8`,
  keeping `22x2279x50` float32 on `16x16x8`). Light short-k float32 shapes up
  to 80 MFLOP with `k <= 60` (`k != 48`, where `64x64x16` has zero k-tail and
  half the k-steps, keeping `900x900x48` on 64 by 64) and `C` inside
  `BM_GEMM_FEW_BYTES` (leaving huge output shapes like `1855x3750x2` on 64 by
  64) take single-stage `32x32x8` (`sg = 2x1`), cutting `2420x154x56` float32
  by 31.2% and `1024x1024x32/16` by 8.6 to 13.9%.

**258-pair seed-51 survey scoreboard (`clock=gpu_timestamps`, `P15 >= 50%`):**

| metric | initial baseline | post-split-K / short-k (`828a21f`) | current |
|---|---:|---:|---:|
| beating MPS (`> 1.00`) | 17 / 258 (6.6%) | 51 / 258 (19.8%) | **84 / 258 (32.6%)** |
| within 3% (`0.97..1.00`) | 14 / 258 (5.4%) | 20 / 258 (7.8%) | **37 / 258 (14.3%)** |
| beating or within 3% | 31 / 258 (12.0%) | 71 / 258 (27.5%) | **121 / 258 (46.9%)** |
| losing `> 3%` (`< 0.97`) | 227 / 258 (88.0%) | 187 / 258 (72.5%) | **137 / 258 (53.1%)** |
| lost time (`> 3%` losers) | 3.173 ms | 1.230 ms (-61.2%) | **0.385 ms (-87.9%)** |
| net time across all 258 pairs | +3.420 ms | +1.208 ms | **-0.155 ms (ahead of MPS)** |
| median `MPS/ours` (all 258) | 0.833 | 0.921 | **0.962** |
| geomean `MPS/ours` (all 258) | 0.776 | 0.912 | **0.966** |
| worst `MPS/ours` | 0.198 | 0.641 | **0.667** |
| `64x64` losing `> 3%` | — | 49 pairs / 0.867 ms | **19 pairs / 0.136 ms** |
| `< 80` tg losing `> 3%` | 106 pairs / 1.913 ms | 67 pairs / 0.319 ms | **45 pairs / 0.106 ms** |
| `>= 80` tg losing `> 3%` | 121 pairs / 1.260 ms | 120 pairs / 0.911 ms | **92 pairs / 0.279 ms** |
| split-K (`splits > 1`) losing `> 3%` | — | 0 pairs / 0.000 ms | **0 pairs / 0.000 ms** |

**Interleaved P15 A/B against `828a21f` and `MPSMatrixMultiplication`** (4
alternating pairs per side, `1024x1024x1024` control at start and end of every
batch at `+2.65%..+2.68%` f16 / `+1.60%` f32, all `check=pass`, `bound=acc_f32`):

Fixed and reference shapes (`8x4096x4096` verified with 6-pair 2-way A/B at
`121.47 -> 120.36 us` f16 / `236.45 -> 236.50 us` f32, identical shader):

| shape | prec | `828a21f` | current | MPS | delta | MPS/current |
|---|---|---:|---:|---:|---:|---:|
| 256^3 | f16 | 12.00 us | **11.21 us** | 10.35 us | +6.60% | 0.924 |
| 256^3 | f32 | 12.59 us | **12.23 us** | 13.02 us | +2.90% | **1.065** |
| 512^3 | f16 | 45.31 us | **42.92 us** | 42.52 us | +5.29% | 0.991 |
| 512^3 | f32 | 54.00 us | **51.17 us** | 50.83 us | +5.25% | 0.993 |
| 520^3 | f16 | 53.24 us | **51.19 us** | 47.73 us | +3.85% | 0.932 |
| 520^3 | f32 | 58.75 us | **57.50 us** | 55.81 us | +2.13% | 0.971 |
| 600^3 | f16 | 76.88 us | **74.83 us** | 68.88 us | +2.66% | 0.920 |
| 600^3 | f32 | 89.33 us | **86.75 us** | 84.00 us | +2.89% | 0.968 |
| 1000^3 | f16 | 303.40 us | **297.71 us** | 286.00 us | +1.87% | 0.961 |
| 1000^3 | f32 | 335.62 us | **332.49 us** | 329.28 us | +0.93% | 0.990 |
| 1024^3 | f16 | 304.83 us | **296.67 us** | 296.19 us | +2.68% | 0.998 |
| 1024^3 | f32 | 338.45 us | **333.04 us** | 330.42 us | +1.60% | 0.992 |
| 2048^3 | f16 | 2319.33 us | **2275.19 us** | 2268.49 us | +1.90% | 0.997 |
| 2048^3 | f32 | 2577.50 us | **2549.78 us** | 2516.45 us | +1.08% | 0.987 |
| 2049^3 | f16 | 2397.75 us | **2330.68 us** | 2700.42 us | +2.80% | **1.159** |
| 2049^3 | f32 | 2716.92 us | **2628.18 us** | 2634.46 us | +3.27% | **1.002** |
| 4096^3 | f16 | 18079.75 us | **17776.50 us** | 18078.81 us | +1.68% | **1.017** |
| 4096^3 | f32 | 20134.71 us | **20032.75 us** | 19907.54 us | +0.51% | 0.994 |
| 4097^3 | f16 | 18547.77 us | **18107.10 us** | 19094.06 us | +2.38% | **1.055** |
| 4097^3 | f32 | 21607.44 us | **20700.83 us** | 20889.42 us | +4.20% | **1.009** |
| 4096x4096x17 | f16 | 162.73 us | **160.28 us** | 158.36 us | +1.50% | 0.988 |
| 2048x2048x34 | f16 | 67.29 us | **65.38 us** | 62.50 us | +2.85% | 0.956 |
| 2048x2048x40 | f16 | 65.02 us | **63.30 us** | 62.31 us | +2.64% | 0.984 |
| 110x3732x1928 | f16 | 266.65 us | **253.00 us** | 253.84 us | +5.12% | **1.003** |
| 110x3732x1928 | f32 | 294.27 us | **285.09 us** | 275.60 us | +3.12% | 0.967 |
| 28x2576x1193 | f16 | 48.38 us | **44.77 us** | 48.75 us | +7.45% | **1.089** |

Top targeted survey shapes (all 34 pairs won 4/4 alternations):

| shape | prec | `828a21f` | current | MPS | delta | MPS/current |
|---|---|---:|---:|---:|---:|---:|
| 2234x1248x2148 | f16 | 1737.84 us | **1678.09 us** | 1648.09 us | +3.44% | 0.982 |
| 2234x1248x2148 | f32 | 1899.37 us | **1873.08 us** | 1836.22 us | +1.38% | 0.980 |
| 2358x868x2780 | f16 | 1697.19 us | **1647.03 us** | 1632.92 us | +2.96% | 0.991 |
| 2358x868x2780 | f32 | 1854.66 us | **1821.60 us** | 1845.73 us | +1.78% | **1.013** |
| 809x2940x1192 | f16 | 848.15 us | **817.27 us** | 799.31 us | +3.64% | 0.978 |
| 809x2940x1192 | f32 | 922.42 us | **905.68 us** | 886.20 us | +1.81% | 0.978 |
| 2638x417x1667 | f16 | 599.85 us | **573.84 us** | 552.84 us | +4.34% | 0.963 |
| 2638x417x1667 | f32 | 664.00 us | **640.08 us** | 624.92 us | +3.60% | 0.976 |
| 1583x3302x265 | f16 | 429.57 us | **406.42 us** | 398.50 us | +5.39% | 0.981 |
| 1583x3302x265 | f32 | 465.92 us | **450.41 us** | 462.14 us | +3.33% | **1.026** |
| 1971x1068x308 | f16 | 212.52 us | **201.62 us** | 192.36 us | +5.13% | 0.954 |
| 1971x1068x308 | f32 | 225.11 us | **221.62 us** | 217.99 us | +1.55% | 0.984 |
| 516x203x2846 | f16 | 149.42 us | **134.71 us** | 111.15 us | +9.84% | 0.825 |
| 516x203x2846 | f32 | 173.45 us | **146.17 us** | 124.33 us | +15.73% | 0.851 |
| 346x666x1886 | f16 | 192.40 us | **151.80 us** | 148.97 us | +21.10% | 0.981 |
| 346x666x1886 | f32 | 211.65 us | **175.81 us** | 163.53 us | +16.93% | 0.930 |
| 106x1310x926 | f16 | 69.05 us | **54.90 us** | 54.69 us | +20.50% | 0.996 |
| 106x1310x926 | f32 | 82.29 us | **61.95 us** | 58.79 us | +24.72% | 0.949 |
| 73x1426x296 | f16 | 25.45 us | **17.85 us** | 18.23 us | +29.84% | **1.021** |
| 73x1426x296 | f32 | 28.62 us | **19.38 us** | 19.88 us | +32.31% | **1.026** |
| 2420x154x56 | f32 | 23.79 us | **16.38 us** | 14.96 us | +31.17% | 0.913 |
| 123x139x825 | f16 | 25.10 us | **15.44 us** | 17.58 us | +38.51% | **1.139** |
| 123x139x825 | f32 | 27.42 us | **20.96 us** | 18.92 us | +23.56% | 0.903 |
| 26x47x356 | f16 | 13.10 us | **7.94 us** | 8.94 us | +39.43% | **1.126** |
| 26x47x356 | f32 | 10.69 us | **8.17 us** | 9.27 us | +23.59% | **1.135** |
| 19x133x333 | f16 | 12.33 us | **7.73 us** | 8.77 us | +37.33% | **1.135** |
| 19x133x333 | f32 | 10.15 us | **8.33 us** | 9.94 us | +17.86% | **1.192** |
| 59x652x106 | f16 | 9.12 us | **7.38 us** | 6.33 us | +19.18% | 0.859 |
| 59x652x106 | f32 | 9.66 us | **7.72 us** | 7.10 us | +20.06% | 0.920 |
| 531x48x275 | f16 | 12.25 us | **9.90 us** | 8.65 us | +19.22% | 0.874 |
| 531x48x275 | f32 | 12.51 us | **9.79 us** | 9.39 us | +21.73% | 0.959 |
| 208x528x200 | f16 | 15.79 us | **12.75 us** | 13.17 us | +19.26% | **1.033** |
| 208x528x200 | f32 | 16.92 us | **14.38 us** | 14.04 us | +15.02% | 0.977 |

Across 60,000 log-uniform random shapes (120,000 pairs, seeds 5656 and 5657)
comparing every pass of the old and new planners side by side, 0 of 28
fixed-shape pairs change, 10,403 of 120,000 random pairs (8.67%, seed 5657)
change across 74 transition buckets, and 0 invariant violations occur. In
interleaved P15 A/B across 67 seed-5656 random/boundary pairs, 32 fresh
seed-5657 random changed-bucket pairs, and 57 adversarial boundary probes
(after tightening the `C <= 16 MiB`, `>= 60`-block L2, `k % 16`, `k != 48`
short-k f32, and `>= 20`-block low-block f16 guards on `1855x3750x2`,
`939x302x2662`, `22x2279x50`, `110x110x1000`, `100x120x1000`, `128x2400x1600`,
and `900x900x48`), all changed and boundary pairs run level to +237% faster
(`107x13x1951` f32 `3.37x`, `59x43x940` f32 `2.02x`, `42x604x532` f16 `1.83x`,
`15x78x1997` f32 +73.5%, `26x44x1205` f32 +63.0%, `51x33x975` f32 +57.2%,
`25x41x755` f32 +44.6%, `368x38x1845` f32 +43.3%, `41x348x1412` f32 +41.0%,
`89x1273x1066` f16 +35.6%) with zero regressions.

### Staged float32 stores, widened ragged fast-k, and low-block / short-k tuning

A follow-up pass against `e8edff5` keeps strict float32 accumulation
(`bound=acc_f32`) everywhere and targets the three remaining gaps identified in
the 258-pair seed-51 survey (`0.394 ms` re-measured lost time on `e8edff5`):
large-`C` short-`k` float32 write traffic, ragged `32x32` and narrowed part-tile
k-loops, and low-block / light short-`k` / single-stage paths.

**Kernel changes (`src/gpu_gemm.{h,m}`):**

- **Coalesced threadgroup-staged float32 output stores (`BM_GEMM_STAGED_STORE =
  512u`, `GEMM_OUT_F32`).** Direct `simdgroup_store` (`GEMM_DIRECT == 1`) wrote
  32-byte row segments per simdgroup, leaving `2048x2048x16` float32 at `0.799x`
  MPS (`52.2 us` vs `41.0 us`). For non-split float32 passes with `bm >= 32`,
  `bn >= 32`, `bn % 4 == 0`, and `m * n >= 65536` (`C >= 256 KiB`), `store_band`
  now stages the float32 sums into the existing threadgroup buffer and writes
  coalesced `float4` (when `s.n % 4 == 0`) or `packed_float4` row vectors with
  `C_BAND = BM` whenever `BM * C_STRIDE <= STAGED_ELEMS` (zero extra
  threadgroup memory on `64x64x16` two-stage float32: `17,408 B <= 18,944 B`)
  and skips the trailing barrier on the last band. This lifts `2048x2048x16` f32
  by +18.2% (`52.21 -> 42.69 us`, `0.960x` MPS), `2024x1872x32` f32 by +14.5%
  (`1.108x`), `1855x3750x2` f32 by +11.4% (`0.986x`), `2929x1681x17` f32 by
  +11.2%, `2048x2048x{34,40}` f32 by +9.8–9.9% (`0.960x–0.988x`), `3809x2012x34`
  f32 by +7.8% (`0.993x`), `2048x2048x48` f32 by +6.5% (`1.058x`),
  `4096x4096x{17,40}` f32 by +2.8–3.5% (`1.042x–1.060x`), `256^3` f32 by +2.8%
  (`1.101x`), `512^3` f32 by +1.5% (`1.008x`), and `1000^3` f32 by +1.0%
  (`1.001x`). Keeping `bm >= 32 && bn >= 32 && m * n >= 65536` avoids staging
  overhead on tiny `C` and skinny tiles (`8x4096x4096` f32, `16x1964x28` f32,
  `17x918x17` f32).
- **Widened `BM_GEMM_RAGGED`, shifted 8-wide `BM_GEMM_FAST_K`, and widened
  `BM_GEMM_WIDE_STAGE`.** Previously `BM_GEMM_RAGGED` required `bm >= 64 &&
  bn >= 64`, forcing all `32x32` ragged passes and every narrowed part pass
  (`32x16`, `16x32`, `64x48`, `48x64`, `8x32`, `32x8`) off the unpredicated
  fast-k loop. Enabling `BM_GEMM_RAGGED` on non-split two-stage passes with
  `k >= 128 && (bm >= 32 || bn >= 32)`, enabling `BM_GEMM_FAST_K` on shifted
  8-wide part passes (`(variant & BM_GEMM_SHIFTED) && (bm >= 32 || bn >= 32)`),
  and widening `BM_GEMM_WIDE_STAGE` to `((bm >= 16 && bn >= 16) || shifted_wide)`
  when `bm >= 32 && bn >= 32` or `a_total4 > threads || b_total4 > threads` (and
  `flops > 40M || k >= 128`) gains +11.4% / +9.6% on `516x203x2846`, +14.6% /
  +13.7% on `458x138x1246`, +12.4% on `1392x30x957` f16, +11.3% on
  `1410x46x887` f16 (`1.058x` MPS), +4.1% on `60x1753x1203` f32, +2.5% on
  `110x3732x1928` f32 (`0.994x` MPS), and +2.2% on `346x666x1886` f32.
- **Single-stage `BM_GEMM_FAST_K` and `< 32` / single-stage `BM_GEMM_EDGE_VEC`.**
  `load_vec` now applies the `BM_GEMM_EDGE_VEC` early-zero and fast-vector path
  whenever `bm >= 16 || bn >= 16` across both `stages == 1` and `stages == 2`
  (keeping `8x8` tiles on the plain path, where early-zero lost 6.0% on
  `33x65x17` f16), and `stages == 1` gains an unpredicated interior `full_steps`
  k-loop for `k > 32 && bm >= 16 && bn >= 16` (omitted on `16x16` float32 where
  the extra loop spilled registers by 2.9% on `64x1462x37` f32). This gains
  +4.2% / +8.6% on `700x500x40` (`0.995x` MPS in f32), +5.7% on `64x1462x37`
  f16, and +3.7% on `24x1181x49` f16.

**Planner changes (`src/gemm_plan.{h,c}`):**

- **Low-block `HALF32` halving (`BM_GEMM_HALF32_MAX_F16 = 64`,
  `BM_GEMM_HALF32_MAX_F32 = 49`, `BM_GEMM_HALF32_MIN_K = 64`).** Inside
  `512x512`, non-split L2-resident products with `m > 16 && n > 16` and `20..64`
  blocks of 32 in float16 (`k <= 1024` above 49 blocks) or `20..49` blocks in
  float32 halve `32x32` along the larger side (`16x32` when `m >= n`, `32x16`
  when `m < n`, `sg = 2x2`, `bk = 32` in float16 from `k >= 128`), doubling wave
  occupancy while re-reading only the smaller operand. At 50 blocks in float32
  (`320x160`, `160x320`), doubling to 100 threadgroups spills a wave and loses
  7 to 12% while 49 blocks (`224x224`, 98 threadgroups) gains 5.5%. `256^3`
  float16 improves +8.9% (`11.25 -> 10.25 us`, `1.006x` MPS), `200x200x400` f16
  +19.4%, `304x114x181` f16 +20.0%, `298x147x264` f16 +16.8%, `91x287x200` f32
  +20.1%, and `173x125x206` f32 +16.8%.
- **Tiny-FLOP thin long-`k` escape from `8x8`.** Inside `BM_GEMM_TINY_FLOPS`,
  when `fine.bm == 8 && k >= 256` and a `9..32` side faces a side past 512,
  float16 takes `16x16x32` (`>= 40` blocks of 16) or `32x16x32` / `16x32x32`,
  and float32 takes `32x16x16` / `16x32x16` when the grid reaches at least 40
  blocks or triggers split-K (leaving unsplit `20..39`-block grids such as
  `800x11x580`, `991x11x580`, and `16x991x580` on `8x8x16`, where escaping
  without splitting lost 6 to 21%). `19x676x904` gains +28.9% f16 (`1.161x`
  MPS) and +11.6% f32 (`1.005x` MPS); random `542x9x1163` gains +48.1% / +45.8%.
- **Mid-grid split-K (`BM_GEMM_SPLITK_MIN_K_MID = 1000`,
  `BM_GEMM_SPLITK_MIN_K_MID_HI = 1500`).** L2-resident `20..39`-block grids
  (`bm >= 16 && bn >= 16`) split K from `k >= 1000`, raising the threshold to
  `k >= 1500` where unsplit `16x32` / `32x16` or concurrent narrow-edge part
  passes beat split-K overhead (`>= 31`-block grids, `>= 25`-block 1D grids
  with `m,n > 16`, and `>= 30`-block 2D narrow-edge part passes such as
  `353x72x1076`), while `31..39`-block `<= 512x512` grids without `<= 16`
  slivers keep unsplit `HALF32` up to `k < 2000`. On `192x192`, `224x160`, and
  `256x128`, unsplit `HALF32` wins +2.3 to +5.8% over main (vs -1.9 to -19.6%
  with split-K), and `30x1116x1201` keeps unsplit `16x32` (switching to split-K
  from `k >= 1500` where `30x1116x1600` gains +3.8%). `421x42x1276` gains
  +35.0% f16 (`1.288x` MPS) and +32.4% f32 (`1.090x` MPS); random `78x203x1358`
  f16 gains +40.3% and `42x547x1618` +29.4% / +29.0%.
- **Light short-`k` float16 (`BM_GEMM_SHORT_K_F16_TINY_FLOPS = 60000000`,
  `BM_GEMM_SHORT_K_F16_32_FLOPS = 90000000`, `BM_GEMM_SHORT_K_F16_32_C_BYTES =
  4 MiB`).** Float16 `64x64` short-`k` products (`k <= 60`, `k <= 32 ||
  k % 16 != 0`) take single-stage `32x32x8` (`sg = 2x1`) when `g64 < 196` and
  `flops <= 40M || (k <= 45 && flops <= 60M)`, or when `k <= 32 && flops <= 90M
  && C <= 4 MiB`. `104x4083x39` f16 gains +16.7%, `640x640x20` f16 +9.6%
  (`1.094x` MPS), `832x832x40` f16 +10.0% (`1.098x` MPS), `3609x428x27` f16
  +6.6%, and `289x1836x33` f16 +26.7%.
- **Two-block-thin edge splits and three-block-thin float32 halving.**
  `thin_edge` extends to exact two-block-thin grids (`block_rows == 2 &&
  edge_m == 0 && narrow_n`, and symmetric) for `stages == 2 && k >= 256 &&
  flops > 15M` (`32x869x565` +24.7% f16 `1.084x` MPS / +15.5% f32;
  `32x1346x1179` f16 +20.5%). `grid_tile` halves `64x64` to `32x32` for
  L2-resident float32 grids with `k >= 128` and `rows == 3` (`m % 64` in `1..8`
  or `25..42`, leaving `9..24` on `64x64`'s concurrent `16x64`/`24x64` edge
  pass where halving lost 2.4 to 8.1% on `140..152x2048x700` and symmetric) or
  `cols == 3` (`156x2791x534` f32 +11.7%, `1.035x` MPS; random `1395x130x197`
  and `155x973x437` f32 +29.6–29.7%).

**Tried, measured on P15, and rejected:**

- **Single-stage (`stages = 1`) on `64x64x16` / `64x64x8` float32 at
  `k <= bk`**: 14 to 21% slower even when only one k-step executes
  (`2048x2048x16` f32 `51.9 -> 59.4 us`) due to barrier codegen around `if
  (more)`.
- **`64x64x8` two-stage on large-`C` short-`k` float32**: `2048x2048x16` f32
  read `51.0 us` vs `42.7 us` with `BM_GEMM_STAGED_STORE` on `64x64x16`.
- **Manual `mis`/`lead` 16-byte alignment splitting in `store_band`**: 30 to
  115% slower on unaligned widths (`2929x1681x17`, `1855x3750x2`,
  `3809x2012x34`, `4096x4096x17`) than direct hardware `packed_float4` /
  `packed_half4` stores.
- **`simdgroup_barrier(mem_flags::mem_threadgroup)` for `THREADS == 32`**: 2 to
  9.6% slower across 22 single-simdgroup (`8x8x16` / `16x16x8`) survey shapes
  than `threadgroup_barrier(mem_flags::mem_threadgroup)`.
- **`BM_GEMM_RAGGED` inside `BM_GEMM_SPLIT_K`**: duplicating the k-loop inside
  short split-K slices cost 8.9 to 14.6% on `142x35x2506` f16 (`18.5 -> 21.2 us`)
  and `318x22x2079` f32 (`20.6 -> 22.4 us`).
- **`BM_GEMM_WIDE_STAGE` on `16x16x32`** (`a_total4 == b_total4 == threads ==
  128`): idled half the threads during staging and lost 1.6% on `123x139x825`
  f16 (re-enabling the vector-count guard lifted it to +4.6%, `1.194x` MPS).
- **`BM_GEMM_STAGED_STORE` on `< 32`-wide or small-`C` float32 tiles**: lost
  1.7% on `8x4096x4096` f32 (`8x32x32`) and 10.7% on `16x1964x28` f32
  (`16x32x16`).
- **Direct no-staging float16 `gemm_small`**: unnecessary once `64^3` and
  `128^3` float16 already reach `0.99x–1.02x` MPS on `8x8x16`.

**258-pair seed-51 survey scoreboard (`clock=gpu_timestamps`, `P15 >= 50%`):**

| metric | initial baseline | `828a21f` | `e8edff5` | current |
|---|---:|---:|---:|---:|
| beating MPS (`> 1.00`) | 17 / 258 (6.6%) | 51 / 258 (19.8%) | 86 / 258 (33.3%) | **104 / 258 (40.3%)** |
| within 3% (`0.97..1.00`) | 14 / 258 (5.4%) | 20 / 258 (7.8%) | 31 / 258 (12.0%) | **41 / 258 (15.9%)** |
| beating or within 3% | 31 / 258 (12.0%) | 71 / 258 (27.5%) | 117 / 258 (45.3%) | **145 / 258 (56.2%)** |
| losing `> 3%` (`< 0.97`) | 227 / 258 (88.0%) | 187 / 258 (72.5%) | 141 / 258 (54.7%) | **113 / 258 (43.8%)** |
| lost time (`> 3%` losers) | 3.173 ms | 1.230 ms (-61.2%) | 0.394 ms (-87.6%) | **0.208 ms (-93.4%)** |
| net time across all 258 pairs | +3.420 ms | +1.208 ms | -0.139 ms | **-0.546 ms (ahead of MPS)** |
| median `MPS/ours` (all 258) | 0.833 | 0.921 | 0.954 | **0.983** |
| geomean `MPS/ours` (all 258) | 0.776 | 0.912 | 0.964 | **0.999** |
| worst `MPS/ours` | 0.198 | 0.641 | 0.675 | **0.729** |
| `64x64` losing `> 3%` | — | 49 pairs / 0.867 ms | 20 pairs / 0.142 ms | **13 pairs / 0.084 ms** |
| `32x32` losing `> 3%` | — | — | 44 pairs / 0.164 ms | **27 pairs / 0.062 ms** |
| `<= 40M` flop losing `> 3%` | — | — | 97 pairs / 0.124 ms | **83 pairs / 0.074 ms** |

**Interleaved P15 A/B against `e8edff5` and `MPSMatrixMultiplication`** (3 to 4
alternating pairs per side, `1024^3` controls at `+0.01%..+0.08%` f16 and
`+0.48%..+0.58%` f32, all `check=pass`, `bound=acc_f32`):

| shape | prec | `e8edff5` | current | MPS | delta | MPS/current |
|---|---|---:|---:|---:|---:|---:|
| 256^3 | f16 | 11.25 us | **10.25 us** | 10.31 us | +8.89% | **1.006** |
| 256^3 | f32 | 12.17 us | **11.83 us** | 13.03 us | +2.75% | **1.101** |
| 512^3 | f32 | 51.40 us | **50.62 us** | 51.01 us | +1.50% | **1.008** |
| 528^3 | f32 | 61.21 us | **59.27 us** | 56.02 us | +3.16% | 0.945 |
| 1000^3 | f32 | 332.48 us | **329.10 us** | 329.49 us | +1.02% | **1.001** |
| 1024^3 | f32 | 332.96 us | **331.29 us** | 330.31 us | +0.50% | 0.997 |
| 4096x4096x17 | f32 | 254.04 us | **245.04 us** | 255.36 us | +3.54% | **1.042** |
| 4096x4096x40 | f32 | 273.31 us | **265.62 us** | 281.60 us | +2.81% | **1.060** |
| 2048x2048x16 | f32 | 52.21 us | **42.69 us** | 41.00 us | +18.24% | 0.960 |
| 2048x2048x34 | f32 | 78.59 us | **70.88 us** | 68.01 us | +9.82% | 0.960 |
| 2048x2048x40 | f32 | 78.00 us | **70.30 us** | 69.45 us | +9.87% | 0.988 |
| 2048x2048x48 | f32 | 79.89 us | **74.67 us** | 79.02 us | +6.53% | **1.058** |
| 3809x2012x34 | f32 | 136.47 us | **125.77 us** | 124.84 us | +7.84% | 0.993 |
| 2929x1681x17 | f32 | 72.94 us | **64.78 us** | 55.17 us | +11.18% | 0.852 |
| 2024x1872x32 | f32 | 63.23 us | **54.09 us** | 59.94 us | +14.45% | **1.108** |
| 1855x3750x2 | f32 | 74.94 us | **66.42 us** | 65.50 us | +11.37% | 0.986 |
| 516x203x2846 | f16 | 134.98 us | **119.54 us** | 110.89 us | +11.44% | 0.928 |
| 516x203x2846 | f32 | 146.38 us | **132.31 us** | 124.60 us | +9.61% | 0.942 |
| 458x138x1246 | f16 | 48.12 us | **41.10 us** | 36.27 us | +14.59% | 0.882 |
| 458x138x1246 | f32 | 51.93 us | **44.81 us** | 41.51 us | +13.70% | 0.926 |
| 156x2791x534 | f32 | 108.02 us | **95.34 us** | 98.71 us | +11.74% | **1.035** |
| 421x42x1276 | f16 | 37.88 us | **24.62 us** | 31.71 us | +34.98% | **1.288** |
| 421x42x1276 | f32 | 42.50 us | **28.73 us** | 31.31 us | +32.40% | **1.090** |
| 1392x30x957 | f16 | 28.38 us | **24.85 us** | 23.42 us | +12.41% | 0.942 |
| 1410x46x887 | f16 | 36.32 us | **32.22 us** | 34.07 us | +11.30% | **1.058** |
| 19x676x904 | f16 | 23.06 us | **16.40 us** | 19.03 us | +28.91% | **1.161** |
| 19x676x904 | f32 | 23.21 us | **20.51 us** | 20.60 us | +11.63% | **1.005** |
| 32x869x565 | f16 | 16.90 us | **12.72 us** | 13.79 us | +24.72% | **1.084** |
| 32x869x565 | f32 | 18.79 us | **15.88 us** | 14.46 us | +15.52% | 0.911 |
| 104x4083x39 | f16 | 17.31 us | **14.42 us** | 13.81 us | +16.73% | 0.958 |
| 3609x428x27 | f16 | 30.50 us | **28.50 us** | 26.86 us | +6.56% | 0.943 |
| 91x287x200 | f32 | 10.62 us | **8.49 us** | 7.12 us | +20.10% | 0.839 |
| 173x125x206 | f32 | 10.52 us | **8.75 us** | 7.40 us | +16.83% | 0.845 |
| 304x114x181 | f16 | 10.12 us | **8.10 us** | 6.97 us | +19.96% | 0.860 |
| 298x147x264 | f16 | 12.50 us | **10.40 us** | 9.61 us | +16.83% | 0.925 |
| 700x500x40 | f16 | 12.35 us | **11.83 us** | 10.90 us | +4.21% | 0.921 |
| 700x500x40 | f32 | 13.27 us | **12.12 us** | 12.06 us | +8.63% | 0.995 |

Across 60,000 log-uniform random shapes (120,000 pairs, seed 5858) comparing
every pass of the old and new planners side by side, 1 of 28 fixed-shape pairs
changes (`256^3` float16, +8.9% to `1.006x` MPS), 4,395 of 120,000 random pairs
(3.66%) change across 90 transition buckets, and 0 invariant violations occur.
Interleaved P15 A/B across 59 stratified seed-5858 random changed-bucket pairs
and 38 adversarial boundary probes (after tightening the `k <= 45` short-`k`
f16 cap on `196x2454x60`, the `k <= 1024` cap above 50 blocks on `273x194x1812`,
the 2D `prefer_parts` split-K guard on `353x72x1076`, and the `k >= 512 ||
g_thin < 20` float32 `8x8`-escape guard on `10x677x472`) confirms all changed
and boundary pairs run level to +48.1% faster with zero regressions.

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
5x300x77 0.39. Those two dispatches ran one after the other; a part pass that
runs beside the main one costs less than that, which is why 1100x900x700 takes
the part passes now and 1000 cubed still does not. The section on part passes
beside the main pass has the readings.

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
