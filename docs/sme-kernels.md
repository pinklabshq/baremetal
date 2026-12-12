# SME kernels

The M4 Pro's CPU has the Scalable Matrix Extension (SME2): a streaming mode
with 512-bit vectors, a 64 x 64-byte ZA array, and outer-product instructions
that accumulate into ZA. `bm cpu sme-peak` measures what that hardware does on
this machine, and `bm vs` times our streaming-mode kernels against Accelerate's
fastest public call for the same job, beside our NEON loops, in one table. The
numbers below are one hold on an M4 Pro (Mac16,7, 10 P + 4 E cores, macOS
27.2), at a 1-minute load average of 5 to 8, which another project's test
processes held there.

```
bm cpu sme-peak                                 # ceilings, about a minute
bm vs vadd sme.vadd --sweeps 5                   # our NEON loop, our SME kernel
bm vs sgemm.skinny sme.sgemm.skinny --sweeps 5   # and Accelerate, one table
```

The cases `sme.vadd`, `sme.sdot`, `sme.saxpy` and `sme.sgemm.skinny` differ
from `vadd`, `sdot`, `saxpy` and `sgemm.skinny` in one thing: ours is the
streaming-mode routine. `bm vs list` names them, and `bm vs --help` explains
the table.

## What this CPU reports

`sysctl hw.optional.arm` reports FEAT_SME and FEAT_SME2, the float32, float16
and bfloat16 outer products into float32 (SME_F32F32, SME_F16F32,
SME_B16F32), the 8- and 16-bit integer ones, and `sme_max_svl_b = 64`: a
512-bit streaming vector. It does not report SVE outside streaming mode, so an
SVE instruction in normal code faults.

The library compiles its streaming sources with `-mcpu=apple-m4`. That flag
allows SME2 only inside functions marked `__arm_locally_streaming` or
`__arm_new("za")`, whose prologue enters streaming mode (`smstart`) and whose
epilogue leaves it. `-march=armv9.2-a+sme2` would let the compiler emit SVE in
normal code too, which dies with SIGILL here. Every public routine enters and
leaves streaming mode itself, so a caller never runs streaming code by
accident.

Two tests hold this. `test_sme` is built with `-mcpu=apple-m4` and runs every
routine at awkward sizes and offsets. `sme_streaming_only` reads the built
library, `bm` and the test function by function and in instruction order: state
starts off, `smstart` and `smstart sm` turn streaming on, `smstop` and
`smstop sm` turn it off, and `smstart za` on its own turns on nothing but ZA.
Every z-register, predicate or vector-length instruction seen while streaming
is off is reported, so SVE before a function's `smstart`, after its `smstop`,
or under an `smstart za` alone fails the test. Built the other way, with
`-march=armv9.2-a+sme2`, the same check reports all seven streaming functions;
that build is exactly what the flag protects against, and a scan that looks
only for an `smstart` anywhere in a function misses it. `sme_streaming_controls`
holds the check itself to three hand-written listings: SVE between the two
markers must pass, and SVE under an `smstart za` alone or after the `smstop`
must fail.

## The ceilings

`bm cpu sme-peak` runs each row three times on 1 to 10 threads started
together at the highest QoS and reports the median, with the dominant state of
each CPU cluster over the run. One run:

| row | 1 thread | 2 threads | 3 to 10 threads |
|---|---|---|---|
| FMOPA float32, 4 tiles | 1913 GFLOPS | 3737 | 3254 (3) to 4116 (8) |
| FMOPA float32, 2 tiles / 1 tile | 962 / 473 | | |
| FMOPA float16 into float32 | 1910 | 3595 | 3677 (5), 4092 (10) |
| BFMOPA bfloat16 into float32 | 1857 | 3619 | 3856 (5), 3954 (10) |
| streaming vector FMLA, 12 sums | 30.2 GFLOPS | 58.7 | 77.9 (5), 78.7 (10) |
| ZA multi-vector FMLA (vgx4) | 235.5 GFLOPS | 456.5 | 617.2 (5), 619.0 (10) |
| streaming loads, 64 KiB each | 474.4 GB/s | 875.7 | 1685.4 (10) |
| streaming loads, 2 MiB each | 458.1 GB/s | 911.9 | 1456.9 (10) |
| streaming loads, 128 MiB each | 122.3 GB/s | 195.4 | 208.0 (4), 225.2 (10) |

A flop is half a fused multiply-add. The float16 and bfloat16 outer products
do two multiply-adds per float32 sum, so they reach the same flops as float32
at half the instruction rate.

What this says about the hardware:

- **One matrix engine per performance cluster.** One thread reaches 1.91
  TFLOPS, two reach 3.74, and three to ten threads stay between 3.25 and 4.12:
  the rate stops at two engines. With two threads both P clusters ran at their
  top state (V18P0 at 96 and 100%), so the scheduler put one thread on each.
  Every core of a cluster can issue to its engine; they share it.
- **The CPU's float32 matrix peak is 3.7 to 4.1 TFLOPS**, 1.9 to 2.0 per
  engine. Four independent ZA tiles are the most float32 has, so one 4-tile
  FMOPA per cycle at the cluster's clock is the ceiling.
- **FMOPA needs four independent tiles.** One tile reaches a quarter of the
  rate and two tiles half, so an outer product takes about four of its own
  issue slots to finish and a kernel must keep all four tiles busy.
- **Streaming vector arithmetic is slow.** A vector FMLA on z registers runs
  at 30 GFLOPS on one thread, 1/63 of FMOPA and below one NEON core. Kernels
  here do their arithmetic in ZA (FMOPA, or FMLA into ZA at 236 GFLOPS) and
  finish reductions in normal mode with NEON.
- **Streaming loads run at about 474 GB/s from L1 and 458 from L2** on one
  thread, so blocking for L1 buys nothing over blocking for L2. From DRAM, one
  thread reaches 122 GB/s and two 195.
- **Entering streaming mode is cheap, turning on ZA is not.** A call that
  enters and leaves streaming mode costs 0.76 ns, the same as a plain call;
  one that also turns ZA on and zeroes it costs 16.1 ns. That fixed cost is why
  a 1,024-element stream gains little from ZA, and why the GEMM enters
  streaming mode once per row of blocks, not once per block.
- A row of four to ten threads runs fixed work and times to the last finisher,
  so it undercounts when threads share an engine: the 4-tile FMOPA row at ten
  threads is the same engine time spread over ten threads, not the ceiling.

Accelerate's `cblas_sgemm` uses the matrix engines too. Sampled at 4096^3 and
at 4096x4096x17, its hot addresses disassemble to the loop our square kernel
runs: `zero {za}`, two `ld1w` pairs, and then `fmopa` into za0 to za3 with two
A vectors and two B vectors, a 2 x 2 layout of the four tiles. Its process CPU
time over wall time is 2.0, so about two threads compute on average: it drives
both engines, one thread per engine, exactly as ours does. It reaches 3.41
TFLOPS at 1000^3, 2.81 to 3.19 at 4096^3 and 2.65 to 2.75 at 4097^3, 0.68 to
0.89 of a 3.7 to 4.1 TFLOPS peak.

## The kernels

All of them assume the 512-bit vector, which `bm_sme_present` checks along
with FEAT_SME2.

**sdot.** Each step loads 128 floats of x and of y with two pairs of
four-register loads (`ld1w {z0.s-z3.s}`) and multiply-adds each pair into its
own group of four ZA rows (`fmla za.s[w8, i, vgx4]`), so two independent sums
hide the multiply-add latency. A tail of fewer than 128 elements uses
predicate-as-counter loads that stop at n. The two groups are then folded into
one in ZA in one add, its 64 partial sums are stored, and normal mode adds
them with NEON, since streaming vector adds are slow here: a stream of 12
sums with plain streaming vectors reaches 30 GFLOPS on this CPU against 1.9
TFLOPS for the outer products, so the reduction after the loop is worth more
than any vector arithmetic inside it. Every product and sum is fused and
rounded once, so the result stays inside the worst-case bound
`n u sum |x y| + u |result|`, and the same inputs give the same bits on every
call. Eight groups per step cost 143 ns at 4,096 elements where two cost 130:
the fold is a fixed price and a wider step buys nothing the loop cannot
overlap.

**saxpy.** For each step of 128 elements ZA is zeroed, each group of 64
floats of y is added in as `y * 1` (exact) and x as `x * a`
(`fmla za.s[w8, i, vgx4], {z0.s-z3.s}, z4.s`), and the rows are stored back to
y. That measured 6 to 10% faster than moving y into ZA with `mova`. Every
element is `fmaf(a, x[i], y[i])`, one rounding, with one exception in the
sign of a zero: inside a whole step, a -0 y plus a -0 product gives +0, where
`fmaf` gives -0, because ZA starts at +0. The tail of fewer than 512 elements
moves y in and gives -0 there. `sme.h` states this and `test_sme` checks it.

**vadd.** a goes into ZA with `mova`, `fadd za.s[w8, i, vgx4]` adds b, and
the rows are stored as c. Each element is one rounding of the sum, bit for bit
the scalar answer.

**sgemm.** C = A B, row-major, any shape. The four 16 x 16 float32 tiles of
ZA hold a block of C, and each k step adds one outer product per tile
(`fmopa za0.s, p0/m, p0/m, z0.s, z1.s`, 256 fused multiply-adds). Two
arrangements cover the shapes:

- *wide*, for m up to 16: one A vector against four B vectors, 16 x 64 of C.
  B is read in place, one 256-byte row segment per k step.
- *square*, otherwise: two A vectors against two B vectors, 32 x 32 of C, one
  vector load per outer product. The loads for the next two k steps go out
  before the current pair's eight outer products, from a second set of
  registers.

A is packed so that one k step of a block's rows is contiguous, by loading
16 x 16 blocks into a ZA tile by rows and storing them by columns. In the
square arrangement a panel of B (up to 2 MiB) is packed the same way, since
every block of rows passes over it. A pass after the first loads C back into
ZA first, and every pass stores it back from the tile through the cache. A
store that skips the cache has to read each row out of ZA first, and that cost
more than it saved wherever the engines bound the call: 768^3 took 9% and
4096x4096x64 37% longer with it on the last pass. The short-k path keeps it for
a C of 48 MiB or more, where writing C is the whole cost: there 4096x4096x17
took 40% and 8192x8192x17 81% longer without it, while 3072x3072x24, with 36
MiB of C, took 22% longer with it.

How deep in k a pass goes and how wide its panel of B is come from one budget
for the product of the two. Every k step of C is loaded and stored once per
pass, so the panel wants to be as deep as it can be, and every column strip
pays a fresh pack of A, so the strips are cut as few and as even as the budget
allows. On a B under 32 MiB the budget is 2 MiB and the pass goes as deep as
1024 k steps: 1024^3 ran 886 us in four passes of 256 and 702 us in one of
1024, and 2048^3 6.9 ms against 6.2. Past 32 MiB the budget is 8 MiB and the
pass goes to 2048, because there the traffic left to cut is C's rather than
the panel's: a part of a product that size is one engine's whole cut and has
its cluster's L2 to itself, and a pass of 2048 k steps by 1024 columns took
4096^3 to 48.5 ms from 50.3 for 1024 by 2048, 8192^3 to 388 from 394, 4097^3
to 52.6 from 52.9 and 3000^3 to 17.9 from 18.1. A narrow B keeps the wide
pass of 1024 k steps it had, for the reason below.

Past 32 MiB a part also keeps one even cut of the whole row range instead of
claiming chunks. Each of a part's chunks packs B for its own rows: at 4096^3,
where a part holds four chunks, that is twenty packs of the whole of B against
two. Measured as a whole product, one cut per part is 14% faster than the
chunked path at 4096^3, 24% at 4097^3, 17% at 3000^3 and 9% at 8192^3, all
against main's binary in one interleaved run. The 32 MiB mark itself no longer
moves the arrangement, only how deep and wide a pass packs.
Rows and columns past the edge are masked off with predicates, so no load or
store leaves the matrices. Each row of blocks enters streaming mode once, since
turning ZA on costs about as much as a short block's arithmetic.

Threads split the larger of m and n into four chunks per thread, of 32 rows
or 64 columns each. A thread works through its own chunks first, so a
repeated call finds its data in the same cluster's cache, then takes the
others' unclaimed chunks, so a thread that shares an engine, or sits on an
efficiency core, ends up with less. The helper threads stay alive between
calls, spin for 50 microseconds after a call, then sleep. The pool returns only
once every helper has finished, and `test_sme` holds that: a call whose parts
outlast it must find every one of them done when it returns, so a caller that
stopped waiting fails a test rather than a later call. With no thread count
given, the shape picks one, from thread sweeps of 1 to 10:

| shape | threads | why |
|---|---|---|
| under 4 Mflop | 1 | the wake-up and the join cost more than a second engine saves |
| m up to 16, or k up to 32 | every performance core (10) | bound by memory: more cores keep more loads and stores in flight; 8x4096x4096 took 0.42 ms on 10 threads, 0.64 on 2 |
| otherwise, under 10 Gflop | 2 | one per engine; 1024^3 took 1.02 to 1.27 ms on 2 threads and 1.11 to 1.55 on 10, with a third of the CPU time |
| otherwise | 2 | one per engine, since a part's panel of B is what it pays for and a second part on the cluster shares its L2: 4096^3 took 48.5 ms on 2 threads, 53.1 on 4, 56.7 on 5, 63.5 on 3 and 61.1 on 10; 8192^3 388 on 2 against 430 on 5 |

## Where a large square product's time goes

A 4096^3 product on two threads, one per engine, with phases of its pass
switched off in a scratch build. A block of calls' best time, three blocks, in
one hold, re-measured with the pack of A paid once a pass:

| what the call does | 4096^3 | phase | 2048^3 | phase |
|---|---|---|---|---|
| the whole product | 45.7 ms | | 5.98 ms | |
| no transposing copy of A | 45.4 ms | pack of A 0.3 ms | 6.01 ms | none |
| no packed panel of B | 41.5 ms | pack of B 4.2 ms | 5.00 ms | pack of B 0.98 ms |
| no load or store of C | 40.0 ms | C 5.7 ms | 5.14 ms | C 0.84 ms |

The outer products and the rest take the remaining 35.6 ms, about the
engine's peak rate: at 1.9 TFLOPS an engine needs 36 ms for its half of the
product, so the phases overlap a little rather than adding exactly. Paying for
A once a pass took that copy from 6.8 ms to below the resolution of this
measurement, which leaves the panel of B and the moves of C as the two costs
above the multiply. The section after the next one covers the panel of B.

That second core is the obvious place to put it, since a cluster has five
performance cores and one engine, so four of them are idle while the engine
multiplies. Helper threads from the same pool packed the panel of B for the
next pass and the block of A for the next row block into a second buffer each,
handing over through an atomic per item and no syscall. It measures as a tie at best
(4096^3, the best of three blocks of calls in one hold):

| threads: engines + helpers | 4096^3 | the engine's wait for a pack |
|---|---|---|
| 2, no helper | 49.6 to 49.9 ms | — |
| 2 + 1 per engine | 55.2 to 56.2 ms | 8.6 ms |
| 2 + 2 per engine | 52.6 to 53.9 ms | 3.2 ms |
| 2 + 4 per engine | 48.1 to 49.9 ms | 0.6 ms |

Four helpers per engine hide the packing almost entirely and buy nothing: the
wait falls to 0.6 ms of a 50 ms call, so what the helpers saved on the engine
they cost it somewhere else. Narrower panels, so that two of them fit one
cluster's L2, lose far more than they save (with one helper per engine, 512
columns 62.0 to 65.1 ms and 256 columns 75.7 to 83.0 over two holds), so the
panel's footprint alone is not the answer either. The likely cost, not
measured apart, is traffic: the copy reads A and B in short segments at a
16 KiB stride and writes the packed form, and a helper on the cluster adds that
to the L2 and the memory the engine reads its panel from.

## Where the time goes at the mid sizes

The same phases, read from a scratch build that times each part of the call
from inside the part, at the sizes where a product is still short of
Accelerate. Two parts run alongside each other, so the middle columns are one
part's own time, in ms, and the last column is the rate its multiply reached:

| shape | whole call | pack of A | pack of B | multiply | TFLOPS an engine |
|---|---|---|---|---|---|
| 1024^3 | 0.65 | 0.024 | 0.051 | 0.58 | 1.86 |
| 1500^3 | 2.25 | 0.056 | 0.19 | 1.96 | 1.72 |
| 1536^3 | 2.15 | 0.064 | 0.22 | 1.85 | 1.95 |
| 2000^3 | 4.92 | 0.22 | 0.43 | 4.20 | 1.90 |
| 2048^3 | 5.20 | 0.21 | 0.46 | 4.52 | 1.90 |
| 900x1100x700 | 0.45 | 0.025 | 0.029 | 0.38 | 1.79 |
| 1100x900x700 | 0.46 | 0.016 | 0.027 | 0.40 | 1.73 |

Above 1024^3 the panel of B is about a tenth of the call and the copy of A a
twentieth. 1536^3 is the aligned one of the four square sizes, 512 columns to a
strip and rows of B and C on a cache line, and 1500^3 is not: three strips of
512, 512 and 476 columns, over rows of 6000 bytes. The copy of B is 15% dearer
at the aligned size and the multiply 5% cheaper there, which is not what
alignment alone would predict in either column, so neither is decided by it.
The pair at 1100, 900 and 700 is the odd one, cut by rows (1100x900x700) or by
columns (900x1100x700) alike: its packing is the cheapest of the seven and its
multiply the slowest, at 1.73 and 1.79 TFLOPS an engine against 1.90 at 2000^3
for blocks of the same shape. What surrounds the multiply does not explain the
difference, and the loop itself is at the engine's rate (the section below on
it), so the loss is the rate a call this short reaches, and it is 5 to 9% of
the rate rather than the half an earlier reading of this table showed. The shorter
call is the reason for that reading: a part that times itself reaches the
streaming engine's fast state a few calls in, and a call of half a millisecond
spends enough of its first samples in the slow one to double what the clock
inside the part reports. Against the same build timed from outside the part,
the two shapes here run 0.44 to 0.47 ms and the phases above are read from calls
that had settled.

Two changes to the copy into the panel of B were measured against the same
build without them, interleaved per shape in one hold. Each row of the panel
holds one line of a row of B, so the copy went a line at a time instead of
handing each row to `memcpy`, whose call per row was the suspected cost; and
then two rows a step, which makes 256 bytes of the panel that are contiguous
and one stream of writes:

| change | 1024^3 | 1500^3 | 1536^3 | 2000^3 | 2048^3 |
|---|---|---|---|---|---|
| a line at a time instead of `memcpy` | -1.5% | -1.5% | -0.8% | +1.7% | +0.6% |
| two rows a step, 256 bytes of panel | +6.9% | +3.7% | +0.9% | +3.7% | +0.5% |

Neither was kept: the first wins a little where the panel is read back from L2
and loses where the copy is bound by memory instead of by instructions, and a
call that is faster at one size and slower at the next is not a change to make.
Prefetching two or four rows ahead inside the copy was level with the build
without it on the same five sizes, so the copy is not waiting on its own reads.

## The multiply's loop runs at the engine's rate

The paragraph above ends by naming the multiply's own loop as the cost at the
mid sizes. `bm cpu sme-loop` measures that loop alone: a k step's four outer
products from two vectors of A and two of B over packed panels, with no copy of
A, no pack of B and no move of C, two footings of 2040 and 4080 k steps a call
(255 and 510 KiB a panel, past the cache nearest the core and inside a cluster's
L2 the way a product's panel of B is), the best of three blocks of 2000 calls.
The last column is against the same run's loop with no load in it at all, which
is the engine's own rate, so 1.000 there means the loop has nothing left:

| variant | 255 KiB: ns/outer | GFLOPS | of peak | 510 KiB: ns/outer | GFLOPS | of peak |
|---|---|---|---|---|---|---|
| no load in the loop | 0.2676 | 1913 | 1.000 | 0.2608 | 1964 | 1.000 |
| one load of each panel a pair | 0.2675 | 1914 | 1.000 | 0.2616 | 1957 | 0.997 |
| two sets taking turns, 8 outer products | 0.2672 | 1916 | 1.001 | 0.2613 | 1959 | 0.998 |
| two-register loads, a k step a pair | 0.2676 | 1913 | 1.000 | 0.2614 | 1958 | 0.997 |
| three sets taking turns, 12 | 0.2673 | 1916 | 1.001 | 0.2610 | 1962 | 0.999 |
| four sets taking turns, 16 | 0.2676 | 1913 | 1.000 | 0.2610 | 1961 | 0.999 |
| one A vector against four of B | 0.5229 | 979 | 0.512 | 0.5164 | 992 | 0.505 |
| A staged in the fourth tile, three for C | 1.7203 | 298 | 0.156 | 1.7091 | 300 | 0.153 |

Every four-tile arrangement ties the load-free loop within half a percent at
both footings, and so does the two-register one, which issues four loads where
the kernel issues two: the loads are free. What a k step does pay is the number
of vectors it loads at all — one A vector against four B vectors is twice the
loads for the same four outer products and runs at half the rate — and reading A
out of a column of ZA, which needs a staging tile and so three tiles for C, runs
at a sixth of it.

So the multiply is not short of the engine's rate, it is at it: 0.2608 ns per
outer product is 1.19 cycles at the 4.442 GHz a chain of dependent adds measures
beside this loop, and `bm cpu sme-peak` puts one thread's 4-tile FMOPA at 1959
to 2004 GFLOPS. The 1.0 cycles per outer product quoted in the mid-size section
assumed the engine issues one 4-tile outer product a cycle; it issues one in
1.19, at both footings and with no load in the loop. Timed from inside the part
over a scratch build, the multiply in the call reaches 1.88 TFLOPS an engine at
2048^3 (96% of what two threads reach in `sme-peak`), 1.86 at 1536^3, 1.71 at
1024^3, 1.65 at 1100x900x700 and 1.62 at 768^3. The shortfall there grows as the call
shortens, which is the slow state a short call starts in rather than anything
the loop does: the same loop, warm, holds the ceiling.

The next lever on these shapes is therefore not in this loop. It is the copy of
B, which is about a tenth of a call, and the moves of C, and the way neither
overlaps the multiply: at 2048^3 the multiply is 4.56 ms of a 5.23 ms
call and Accelerate's whole call is 5.00 ms, so it cannot be buying the same
multiply more cheaply than ours, only packing alongside it.

## The row stride of C, and the shape's own edges

A 32 x 32 block of C is written a row of 128 bytes at a time, and a row of a
900-column product is 3600 bytes, so those rows do not begin on a line. The
suspect was that every row of every tile store then spans two lines and costs
twice the traffic. A product computed into a padded buffer whose rows are a
whole number of lines, and copied back afterwards, did not settle it:

| shape | C stride | whole call | multiply, both parts | rate an engine |
|---|---|---|---|---|
| 900x1100x700 | 4400 B | 0.45 to 0.49 ms | 0.76 ms | 1.84 TFLOPS |
| 900x1100x700, padded | 4416 B | 0.93 ms | 1.48 ms | 0.94 TFLOPS |
| 1100x900x700 | 3600 B | 0.44 to 0.67 ms | 0.80 to 1.14 ms | 1.22 to 1.73 TFLOPS |
| 1100x900x700, padded | 3712 B | 0.96 to 1.03 ms | 1.54 to 1.59 ms | 0.87 to 0.99 TFLOPS |

The padded rows read twice as slow on every call, which is the same factor the
streaming engine's slow state puts on a call this short, and they pay a copy out
of the temporary as well, so this test neither convicts nor clears the stride.

Sweeping the dimensions around the pair is the better evidence, and it says
the stride does not decide the rate: 896 columns, whose rows are whole lines,
and 1088 rows over 900 columns, whose rows are not, are both fast, and 1024 by
1024, all whole lines, is the slowest. Each row below is one call of the same
scratch build, default threads, best of nine after sixteen warm calls, and the
last column is what the multiply reached:

| shape | whole call | multiply | rate an engine |
|---|---|---|---|
| 1100x900x700 | 0.457 ms | 0.801 | 1.73 TFLOPS |
| 1100x896x700 | 0.416 ms | 0.733 | 1.88 TFLOPS |
| 1088x900x700 | 0.414 ms | 0.744 | 1.84 TFLOPS |
| 1024x1024x700 | 0.512 ms | 0.905 | 1.62 TFLOPS |
| 1100x900x1024 | 0.641 ms | 1.115 | 1.82 TFLOPS |
| 1100x900x2000 | 1.273 ms | 2.143 | 1.85 TFLOPS |
| 2000^3 | 4.929 ms | 8.385 | 1.91 TFLOPS |

Two things cost the rate, and the table separates them. A short k costs some of
it: at the same 1100 by 900 the multiply reaches 1.73 an engine at a k of 700,
1.82 at 1024 and 1.85 at 2000. Strips and blocks that are not whole cost the
rest: at a k of 700 an 896-column shape reaches 1.88 and a 1088-row one 1.84,
8% above the 900-column one at a fraction of a per cent less work. Neither
accounts for all of it. 1024 by 1024 at the same k is the slowest of the eight
at 1.62 with every strip and every block whole, and 1100 by 900 loses to 896
columns more than its 6.5% of short k would say on its own. What is left after
k and the edges is a strip width of its own: 512 columns of a 900-column
product, 480 and 420 of another, and no rule yet that picks the width the
multiply wants.

## The copy of A: 70 GB/s and where it goes

At 32768x1024x1024 the transposing copy of A is 2.05 ms of a 21.4 ms call, and
at 16384x2048x2048 2.24 ms of 39.9. Measured on its own, one thread, 16384 rows
by 1024 columns, 134 MB moved:

| form of the copy | time | both ways |
|---|---|---|
| a tile at a time (in tree) | 1.90 ms | 70 GB/s |
| two row groups a step, so a store is a whole line | 1.85 ms | 73 GB/s |
| two blocks of k in flight | 1.84 ms | 73 GB/s |
| four blocks of k in flight | 1.70 ms | 79 GB/s |
| non-temporal stores out of ZA | 4.80 ms | 28 GB/s |
| `memcpy` of the same bytes, no transpose | 0.94 ms | 143 GB/s |

The two sides, timed apart: the loads alone take 1.37 ms, the stores alone 0.77
ms, and together 1.86 ms, which is their sum. So the copy is not waiting on
memory; it is issuing, at about one 64-byte access every 1.3 cycles, and a ZA
tile takes sixteen of each per 16 x 16 block. `memcpy` of the same bytes runs at
twice the rate because it moves 256 bytes an instruction instead of 64. A faster
copy of A therefore needs a form that touches ZA less, not a better schedule of
the same touches: four tiles in flight is the best of the schedules and worth
13% of the copy alone, or 0.6% of the tall call.

It is not worth that in the product. A/B'd against the same build without it,
interleaved per shape in one hold, four tiles in flight lost 2.6% at
32768x1024x1024 (22.42 against 21.81 ms), 1.1% at 16384x2048x2048, and 20% at
8x4096x4096, where the copy runs over a few kilobytes at a time and the extra
blocks in flight are all prologue. The wide arrangement keeps the one-tile copy
and so does everything else: nothing was kept.

## One pack of A a pass, not one a column strip

The copy of A was paid once per column strip because the strips were the outer
loop: a strip packed a block of A into the part's buffer, multiplied it, and
the next strip packed the same rows again. The strips are now the inner loop of
a pass, and a part packs its rows of A for that pass into a buffer of its own
which every strip reads. The panel of B keeps its one pack a strip, so the
traffic of B does not change.

| shape | threads | buffer for a part's rows of one pass |
|---|---|---|
| 2048^3, a pass of 1024 | 2 | 4 MiB |
| 4096^3, a pass of 2048 | 2 | 16 MiB |
| 8192^3, a pass of 2048 | 2 | 32 MiB |

The strips re-read the packed rows out of the cache hierarchy instead of
packing them again, which is the trade: at 4096^3 four strips read 16 MiB each
out of memory where they used to read a 256 KiB block out of L1 and pay a
transposing copy of it. It wins wherever a pass walks two strips or more,
from 1024^3 and 1100x900x700 (2.3% each) to 4096^3 (8.6%), and it loses where
a pass walks one: 4096x256x1024, whose B fits one
panel, ran 17% slower with the buffer and keeps the copy a strip. A part whose
rows of one pass would pass 32 MiB keeps it too, since a tall product (32k rows
of A over 1024 k steps) would ask for 128 MiB a part.

The panel and the pass depth were swept again with the buffer in place, since a
strip no longer pays for the copy of A: at 4096^3 a pass of 1024 and two strips
of 2048 ran 49.1 to 49.7 ms and a pass of 512 56.8 to 57.4, against 45.7 to 47.0
for the pass of 2048 and its four strips of 1024, and widening the panel to
16 MiB ran 55.6. At 2048^3 a panel of 1024 columns ran 6.01 to 6.02 ms and one
of 2048 columns 6.13 to 6.25, against 5.93 for the 512 columns of today. The
defaults stay.

Reading B where it lies, which would remove the panel and its 3.0 to 4.3 ms,
does not work: the square arrangement reads 32 floats of B a k step, and those
are `n` floats apart unpacked, so a step costs a cache line of its own instead
of sharing one with a step of the same row. Timed against the packed panel in
one hold, 4096^3 ran 154 to 160 ms against 46, and 2048^3 6.3 to 6.6 against
5.9. The panel stays.

## A cheaper copy into the panel of B

The copy into the panel of B walked one block of 32 columns at a time, so one
step read one cache line of every row of the panel and came back to a row only
after the whole panel had been walked: at 4096^3, where a strip is 1024
columns, that is 32 trips over each row in 128-byte pieces, with no stream for
the prefetcher to follow. A large panel now packs four blocks together, so a
step reads 512 bytes of a row, and writes each block with a non-temporal store
(`stnp`), so the line it writes skips the read for ownership a cached store
pays first. The panel's layout is unchanged.

Three conditions decide which copy a panel takes, each from a shape that lost
without it:

- the panel is at least `BIG_PANEL_FLOATS` (8 MiB). A smaller panel is read
  back from L2 by the multiply, and a store that skips the cache sends it to
  memory instead: 1536^3 ran 3% slower and 2048^3 1% slower that way at 2 MiB,
  and once a pass follows k (next section) 1536^3 2.5% and 2560^3 5% slower at
  3 to 5 MiB;
- the rows of B start on a cache line (`ldb` a multiple of 32 floats, B
  aligned). Otherwise every 128-byte read spans two lines: 3000^3 ran 4%
  slower and 2000^3 5% slower;
- the strip is a whole number of groups, so one strip is never two patterns.

Against main's binary, alternating in one hold, ours in ms (median of three,
two at 8192^3):

| shape | main | the large-panel copy |
|---|---|---|
| 4096^3 | 45.59 | 44.83 (-1.7%) |
| 8192^3 | 357.7 | 347.7 (-2.8%) |
| 3072^3 | 19.72 to 20.69 | 20.01 to 20.12 (inside main's spread) |
| 4097^3, 3000^3, 2560^3, 2048^3, 1536^3, 1024^3, 768^3 | | level |

The width was swept at 4096^3 with ordinary stores: 32 columns a step 45.2 ms,
64 44.8, 128 44.7, 256 44.5, against main's 45.4 to 45.5 in the same hold; the
store at 1024^3 ran 709 us ordinary against 669 non-temporal, a gain the first
condition gives up for 1536^3 and 2048^3's sake.

Walking B row by row instead, so the copy has one read stream and scatters into
the panel, is 24% slower at 2048^3 and 3.8% slower at 4096^3: sixteen write
streams cost more than the read gather saves.

A deeper pass for any call of two parts or fewer, since each part has its
cluster's L2 to itself, was measured and not kept: it ran 1500^3 3.5% faster
and 768^3, 1024^3 and 2048^3 1 to 2% faster, but 1536^3 2.5% slower and
2000^3 2% slower, and the part count cannot tell those shapes apart.

## One panel of B between the parts of a cut

The square path cuts the rows of A, so both parts multiply every column of the
product and both pack the same panel of B for every strip of every pass. At
768^3 that copy is 71 us of a 339 us call, and one part's half of it is the
other part packing what the first already has. The engines are not the loss
there: the outer products take 180 us against the 238 us one engine needs for
its half, which leaves packing and the moves of C as the two costs above the
arithmetic.

So the two parts now pack one panel between them. Each packs its share of the
strip's columns, they meet at a barrier, both multiply from the panel, and they
meet again before the next strip overwrites it. The barrier is one atomic word:
the low half counts the parts that have arrived, the high half the rounds, and
the part that completes a round clears the count and turns the round over in the
same exchange. Nothing in it makes a system call or gives up the core, so it is
safe between the multiply's streaming regions.

The two meetings are only worth a panel big enough that half its copy costs
more than they do. Main against this change sharing every panel, alternating in
one hold, `bm vs sme.sgemm` at the default thread count, ours in us, the median
of ten calls:

| shape | panel | main | shared | |
|---|---|---|---|---|
| 128^3 | 64 KiB | 3.9 | 4.1 | +5.3% |
| 144^3 | 81 KiB | 6.1 | 6.7 | +9.2% |
| 160^3 | 100 KiB | 6.3 | 6.5 | +3.3% |
| 200^3 | 175 KiB | 12.5 | 12.9 | +3.5% |
| 256^3 | 256 KiB | 17.2 | 16.2 | **-5.8%** |

So a part shares only a panel of 256 KiB or more (`SHARE_FLOATS`).

Every part also has to reach the meetings. The last part's rows can be one short
block, and a part of 16 rows or fewer takes the wide arrangement, which has no
panel and never meets the others: 48x48x1000 at the default thread count waited
forever. The cut only shares when the last part has more than 16 rows.

A part may only wait at that barrier when every part of the run is running. The
pool runs its parts one after another on the calling thread when its helpers
belong to another caller or cannot be started, and a part walked after the
others meets nobody. `bm_sme_pool_run_report` therefore says how many parts
really run alongside each other, before the first of them starts; a part shares
the panel only when that count is the whole run, and every other run packs the
whole panel per part as before. `tests/test_sme.c` holds both ends of that: a
run whose parts meet at the barrier, and a run started from inside one of
another run's parts, which reports itself serial, walks its parts in order and
packs alone. A product computed there checks every entry of C.

Against main's binary, the two alternating per shape, `bm vs sme.sgemm` (skinny for
m <= 16 and k <= 24), ours in us, the median of three to six calls (ten for
512^3 and 512x1024x700, two at 8192^3 and the tall shapes):

| shape | main | one panel | | of Accelerate |
|---|---|---|---|---|
| 256^3 | 17.2 | **16.2** | -5.8% | 1.15 to 1.18 |
| 384^3 | 46.6 | **43.2** | -7.3% | 1.42 to 1.60 |
| 512^3 | 88.8 | 89.5 | +0.8% | 1.09 to 1.10 |
| 768^3 | 277.9 | **262.9** | -5.4% | 0.96 to 1.00 |
| 1024^3 | 707.9 | **679.5** | -4.0% | 0.99 to 1.06 |
| 1100x900x700 | 445.0 | **427.1** | -4.0% | 0.93 to 0.94 |
| 1500^3 | 2,163 | **2,050** | -5.2% | 0.87 to 0.89 |
| 1536^3 | 2,322 | **2,201** | -5.2% | 0.90 to 0.92 |
| 2000^3 | 5,005 | **4,936** | -1.4% | 0.86 to 0.88 |
| 2048^3 | 5,882 | **5,523** | -6.1% | 0.91 to 0.95 |
| 2560^3 | 11,822 | **10,865** | -8.1% | 0.96 to 0.98 |
| 3000^3 | 17,057 | **16,634** | -2.5% | 0.97 to 0.98 |
| 3072^3 | 22,376 | **20,247** | -9.5% | 0.91 to 0.96 |
| 4096^3 | 44,175 | **43,705** | -1.1% | 0.95 to 0.98 |
| 4097^3 | 47,871 | **45,194** | -5.6% | 0.99 to 1.08 |
| 8192^3 | 340,587 | **329,215** | -3.3% | 1.00 |
| 16384x2048x2048 | 40,678 | **40,228** | -1.1% | 0.91 to 0.92 |
| 4096x4096x64 | 1,189 | **1,126** | -5.3% | 1.54 to 1.56 |

Shapes that cut by columns or take another arrangement are level: 900x1100x700,
512x1024x700, 1024x4096x512, 4096x256x1024, 32768x1024x1024, 8x4096x4096,
16x4096x4096, 2048x2048x17, 1024x1024x24, 4096x4096x17, 3072x3072x24. 512^3
is the one loss, the same 0.7 us in each of ten calls, and no size of panel
separates it from 384^3 and 768^3 on either side. With twelve other processes
keeping every core busy, the meetings did not cost more than the copy: 768^3,
1100x900x700 and 2048^3 ran 5.7%, 4.9% and 8.0% faster than main.

## Fewer passes over C, not a deeper one

A part walks the product in passes over k, and every pass loads each block of C
out of memory, adds the outer products to it and stores it back. Only the first
pass skips the load, so the count of passes is what the moves cost. Switching
one phase off at a time in a scratch build of main, `bm vs sme.sgemm --reps 5`,
ours in ns, three blocks of calls in one hold:

| what the call does | 4096^3 | phase | 2048^3 | phase |
|---|---|---|---|---|
| the whole product | 44,655,208 | | 5,884,458 | |
| no load of C | 42,629,333 | load 2.0 ms | 5,609,667 | load 0.27 ms |
| no store of C | 43,023,125 | store 1.6 ms | 5,688,459 | store 0.20 ms |
| a non-temporal store on every pass | 44,980,167 | +0.3 ms | 5,988,042 | +0.1 ms |

A non-temporal store on every pass, not only the last, cost 0.3 ms at 4096^3: C is 64 MiB there and the next pass reads it back
from memory either way, but the line a non-temporal store writes still has to
be evicted, and at 2048^3, where the whole of C fits L2, it sends 8 MiB to
memory that the next pass reads back from the cache. So the change is not to
the store but to the count of passes.

The depth of a pass now follows k up to 4096 k steps, and the passes are made
as even as k allows. Swept at 4096^3 in one hold, ours in ms, 5 reps:

| passes | strip | panel | 4096^3 |
|---|---|---|---|
| 4 x 1024 | 1024 | 4 MiB | 48.46 |
| 2 x 2048 | 1024 | 8 MiB | 44.68 |
| 1 x 4096 | 1024 | 16 MiB | 51.62 |
| 1 x 4096 | 512 | 8 MiB | **42.93** |
| 1 x 4096 | 256 | 4 MiB | 44.28 |

The panel a pass keeps has to fit a cluster's L2 whatever the depth, which is
what the 16 MiB row loses: at the same time the panel has to be wide enough that
a row block does not re-read the packed rows of A too often, which is what the
4 MiB row loses. The strips are therefore never fewer than the budget asked for
at the depth the budget picks for itself, and never fewer than keep the panel
inside the wider budget at the depth taken. A shape whose k the budget already
covers keeps exactly the panel it had.

Where the two disagree the wider panel wins, measured in one hold:

| shape | narrow strips | wider strips |
|---|---|---|
| 2048^3 | 256 columns 5.71 | **512 columns 5.63** |
| 16384x2048x2048 | 256 columns 43.71 | **512 columns 41.29** |
| 1536^3 | **320 columns 2.31** | 512 columns 2.44 |

1536^3 prefers the narrower panel by 5%, but the rule that would give it one
costs 2048^3 1.4%, 2000^3 1.0% and 16384x2048x2048 5.8%, so the wider panel
stays.

The packed rows of A a part keeps for one pass reach 64 MiB now. A pass 4096
deep wants 32 MiB at 4096^3 and 64 MiB at 8192^3, and past the old 32 MiB cap a
strip packed its own blocks instead of reading the pass buffer: 8192^3 ran 337
ms that way against 328, and 16384x2048x2048 45.8 against 41.3.

Against main's binary, alternating in one hold, ours in ms, the median of
three rounds (six under 1 ms and for 1536^3, 2560^3 and 3072^3, two at
8192^3):

| shape | main | this change |
|---|---|---|
| 4096^3 | 44.94 | **43.03** (-4.2%), 0.96 to 0.97 of Accelerate |
| 4097^3 | 47.28 | **45.93** (-2.9%) |
| 8192^3 | 345.7 to 415.1 | **334.4 to 335.0** (-3.3% in the quiet round) |
| 16384x2048x2048 | 45.26 | **41.59** (-8.1%) |
| 32768x1024x1024 | 23.18 | **22.70** (-2.1%) |
| 3000^3 | 17.29 | **16.99** (-1.7%) |
| 2048^3 | 5.90 | **5.67** (-3.8%) |
| 2000^3 | 5.29 | **5.19** (-1.8%) |
| 1500^3 | 2.29 | **2.19** (-4.6%) |
| 1536^3 | 2.39 | **2.33** (-2.5%) |
| 2560^3 | 11.06 | **10.96** (-0.9%) |

3072^3, 1024^3, 768^3, 512^3, 1100x900x700, 900x1100x700, 4096x256x1024,
1024x4096x512 and the skinny and short-k shapes `8x4096x4096`,
`16x4096x4096` and `2048x2048x16` are level.

## How the head-to-head is timed

`bm vs` gives each side its own block, on its own freshly filled page-aligned
buffers, and the two sides take turns, the base first in even turns and ours in
odd ones, so neither is timed in the state the other left:

1. untimed calls in 1 ms windows until three in a row agree within 2%, for at
   least 10 ms and at most 200 ms;
2. timed samples of `pair->calls` back-to-back calls, at least 8 of them and
   at least 2 ms of work, and the process CPU time (`getrusage`, every thread)
   over them per call;
3. with `--cold`, one call per sample after 100 us asleep, twice the pool's
   spin, so the GEMM's helper threads have stopped.

A row's time is the median over the sweeps of each block's median. The base is
the fastest Accelerate call that does the job, picked by a short timed trial of
each: `vDSP_vadd` or `vDSP_vsma`; `cblas_sdot` or `vDSP_dotpr`; `cblas_saxpy`
or `catlas_saxpby` with beta 1; `cblas_sgemm`, `vDSP_mmul`, and for a shape
with N, M or K of 1 `cblas_sgemv` or `cblas_sger`. The ratio is the base's time
over ours, so above 1 means ours is faster.

Every side's output is checked once per case and size on fresh inputs with
full 24-bit mantissas in [-1, 1) (the GEMM rows use the k/1024 inputs of
`bm apple`): vadd bit for bit against the scalar sum; saxpy with a = 0.7 against
`fmaf` on every element, which an unfused loop fails on about a quarter of
them; sdot against the worst-case bound and again exactly on sparse integer
inputs; and 256 entries of each GEMM against the bound for k terms. A wrong
output on either side fails its row and exits 1.

## The table

Five alternating sweeps in one hold. Times are medians per call; the ratio is
Accelerate's time over ours, and the sweep column is the range over the five.
CPU is process CPU time, every thread, per call.

| case | size | Accelerate's fastest | Accelerate | ours | ratio | per sweep | CPU, Accelerate | CPU, ours |
|---|---|---|---|---|---|---|---|---|
| vadd | 1024 | `vDSP_vsma` | 49.5 ns | 50.1 ns | 0.987 | 0.980-1.000 | 51.1 ns | 51.7 ns |
| vadd | 65536 | `vDSP_vsma` | 1.71 us | 2.06 us | 0.830 | 0.712-0.931 | 1.82 us | 20.1 us |
| vadd | 1048576 | `vDSP_vsma` | 25.6 us | 19.3 us | **1.329** | 1.247-1.590 | 26.3 us | 214 us |
| vadd | 16777216 | `vDSP_vsma` | 1.84 ms | 0.908 ms | **2.031** | 2.009-2.060 | 1.87 ms | 8.18 ms |
| vadd | 67108864 | `vDSP_vadd` | 7.52 ms | 3.69 ms | **2.040** | 2.028-2.082 | 7.55 ms | 33.6 ms |
| sme.vadd | 1024 | `vDSP_vsma` | 49.5 ns | 86.6 ns | 0.571 | 0.563-0.585 | 51.2 ns | 77.6 ns |
| sme.vadd | 65536 | `vDSP_vadd` | 1.71 us | 1.38 us | **1.242** | 1.233-1.273 | 1.82 us | 1.46 us |
| sme.vadd | 1048576 | `vDSP_vsma` | 27.7 us | 23.2 us | **1.196** | 1.147-1.228 | 28.2 us | 23.8 us |
| sme.vadd | 16777216 | `vDSP_vadd` | 1.85 ms | 1.68 ms | **1.102** | 1.094-1.109 | 1.87 ms | 1.70 ms |
| sme.vadd | 67108864 | `vDSP_vsma` | 7.58 ms | 6.92 ms | **1.096** | 1.088-1.125 | 7.67 ms | 7.04 ms |
| sdot | 65536 | `cblas_sdot` | 667 ns | 1.83 us | 0.364 | 0.356-0.374 | 702 ns | 12.9 us |
| sdot | 1048576 | `cblas_sdot` | 9.50 us | 8.88 us | **1.070** | 1.068-1.102 | 9.81 us | 80.7 us |
| sdot | 16777216 | `cblas_sdot` | 0.884 ms | 0.546 ms | **1.618** | 1.570-1.632 | 0.893 ms | 5.17 ms |
| sme.sdot | 1024 | `vDSP_dotpr` | 44.9 ns | 108 ns | 0.416 | 0.416-0.418 | 45.5 ns | 109 ns |
| sme.sdot | 65536 | `cblas_sdot` | 667 ns | 708 ns | 0.942 | 0.942-1.000 | 707 ns | 730 ns |
| sme.sdot | 1048576 | `cblas_sdot` | 9.50 us | 9.33 us | **1.018** | 0.996-1.179 | 9.97 us | 9.55 us |
| sme.sdot | 67108864 | `cblas_sdot` | 3.58 ms | 3.57 ms | **1.003** | 0.990-1.006 | 3.61 ms | 3.62 ms |
| saxpy | 1024 | `cblas_saxpy` | 28.6 ns | 49.5 ns | 0.579 | 0.566-0.606 | 29.3 ns | 50.3 ns |
| saxpy | 65536 | `cblas_saxpy` | 1.21 us | 1.83 us | 0.660 | 0.659-0.704 | 1.28 us | 15.7 us |
| saxpy | 1048576 | `catlas_saxpby` | 22.2 us | 10.9 us | **2.032** | 1.898-2.053 | 22.0 us | 81.8 us |
| saxpy | 16777216 | `cblas_saxpy` | 1.23 ms | 0.842 ms | **1.460** | 1.449-1.473 | 1.25 ms | 8.09 ms |
| sme.saxpy | 1024 | `catlas_saxpby` | 28.0 ns | 44.9 ns | 0.623 | 0.617-0.632 | 28.7 ns | 46.1 ns |
| sme.saxpy | 65536 | `cblas_saxpy` | 1.25 us | 1.25 us | 1.000 | 0.966-1.033 | 1.29 us | 1.30 us |
| sme.saxpy | 1048576 | `cblas_saxpy` | 20.1 us | 21.7 us | 0.923 | 0.910-0.977 | 20.8 us | 22.1 us |
| sme.saxpy | 16777216 | `catlas_saxpby` | 1.25 ms | 1.23 ms | **1.012** | 1.009-1.023 | 1.26 ms | 1.24 ms |
| sgemm.skinny | 8x4096x4096 | `vDSP_mmul` | 1.46 ms | 1.03 ms | **1.412** | 1.136-1.618 | 2.87 ms | 7.92 ms |
| sgemm.skinny | 4096x4096x17 | `vDSP_mmul` | 1.08 ms | 0.790 ms | **1.365** | 0.815-1.413 | 2.13 ms | 8.47 ms |
| sgemm.skinny | 16x1024x1024 | `cblas_sgemm` | 28.3 us | 99.9 us | 0.283 | 0.228-0.310 | 27.7 us | 922 us |
| sme.sgemm.skinny | 8x4096x4096 | `cblas_sgemm` | 1.43 ms | 0.428 ms | **3.337** | 3.304-3.494 | 2.83 ms | 4.22 ms |
| sme.sgemm.skinny | 4096x4096x17 | `vDSP_mmul` | 1.07 ms | 0.516 ms | **2.078** | 2.060-2.105 | 2.10 ms | 4.43 ms |
| sme.sgemm.skinny | 16x1024x1024 | `vDSP_mmul` | 23.0 us | 26.5 us | 0.868 | 0.863-0.872 | 23.8 us | 250 us |
| sme.sgemm.skinny | 4096x4096x1 | `vDSP_vclr+cblas_sger` | 712 us | 308 us | **2.314** | 2.295-2.418 | 1.32 ms | 3.11 ms |
| sme.sgemm.skinny | 4096x1x4096 | `vDSP_mmul` | 326 us | 1.94 ms | 0.168 | 0.165-0.178 | 622 us | 4.47 ms |

## What the public routines pick

`bm_vadd`, `bm_saxpy`, `bm_sdot` and `bm_sgemm_skinny` are dispatchers. Each
calls its streaming-mode kernel over a measured window of sizes and its NEON
loop with the pool outside it, so a caller gets the faster of our two
implementations without knowing which one it is. The NEON loops stay public as
`bm_neon_vadd`, `bm_neon_saxpy`, `bm_neon_sdot` and `bm_neon_sgemm_skinny`, and
the cases `neon.*` time them beside the dispatched and the streaming ones. On a
CPU without FEAT_SME2 every size takes the NEON loop.

The windows, in elements, are `BM_VADD_SME_FIRST` to `BM_VADD_SME_LAST`,
`BM_SAXPY_SME_FIRST` to `BM_SAXPY_SME_LAST` and `BM_SDOT_SME_FIRST` to
`BM_SDOT_SME_LAST` in `linalg.h`: 2,048 to 131,072, 1,024 to 65,536 and 3,072
to 524,288. They come from one sweep of 1,024 to 67,108,864 elements with
`bm vs vadd sme.vadd sdot sme.sdot saxpy sme.saxpy --sweeps 2`, two rows per
size, each row's base the fastest Accelerate call for that size. Times are per
call, and a ratio is Accelerate's time over ours:

**vadd**

| size | Accelerate | NEON | streaming | dispatched |
|---|---|---|---|---|
| 1024 | 48.4 ns | 48.8 ns, 0.99x | 24.7 ns, 1.97x | NEON, 0.99x |
| 2048 | 96.3 ns | 101.6 ns, 0.95x | 40.4 ns, 2.39x | streaming, 2.39x |
| 4096 | 195 ns | 211 ns, 0.93x | 83.3 ns, 2.34x | streaming, 2.34x |
| 8192 | 385 ns | 422 ns, 0.91x | 167 ns, 2.31x | streaming, 2.31x |
| 16384 | 1.48 us | 802 ns, 1.84x | 333 ns, 4.53x | streaming, 4.53x |
| 65536 | 1.67 us | 1834 ns, 0.91x | 1333 ns, 1.25x | streaming, 1.25x |
| 131072 | 3.29 us | 2708 ns, 1.22x | 2667 ns, 1.25x | streaming, 1.25x |
| 262144 | 6.62 us | 4792 ns, 1.38x | 5458 ns, 1.21x | NEON, 1.38x |
| 1048576 | 27.5 us | 16750 ns, 1.64x | 21958 ns, 1.16x | NEON, 1.64x |
| 16777216 | 1.77 ms | 872814 ns, 2.03x | 1608473 ns, 1.10x | NEON, 2.03x |
| 67108864 | 7.13 ms | 3514418 ns, 2.03x | 6458247 ns, 1.10x | NEON, 2.03x |

**saxpy**

| size | Accelerate | NEON | streaming | dispatched |
|---|---|---|---|---|
| 1024 | 26.0 ns | 49.5 ns, 0.53x | 44.3 ns, 0.65x | streaming, 0.65x |
| 2048 | 38.3 ns | 101.6 ns, 0.38x | 46.9 ns, 0.83x | streaming, 0.83x |
| 4096 | 75.6 ns | 198 ns, 0.38x | 80.8 ns, 0.94x | streaming, 0.94x |
| 8192 | 151 ns | 386 ns, 0.39x | 156 ns, 1.00x | streaming, 1.00x |
| 16384 | 302 ns | 740 ns, 0.41x | 302 ns, 1.00x | streaming, 1.00x |
| 65536 | 1.21 us | 1834 ns, 0.66x | 1208 ns, 1.00x | streaming, 1.00x |
| 131072 | 2.46 us | 2167 ns, 1.13x | 2459 ns, 1.00x | NEON, 1.13x |
| 262144 | 4.88 us | 4310 ns, 1.13x | 4917 ns, 0.99x | NEON, 1.13x |
| 1048576 | 20.5 us | 10933 ns, 1.88x | 19768 ns, 1.09x | NEON, 1.88x |
| 16777216 | 1.21 ms | 825433 ns, 1.46x | 1194570 ns, 1.01x | NEON, 1.46x |
| 67108864 | 4.82 ms | 3416198 ns, 1.41x | 4790218 ns, 1.01x | NEON, 1.41x |

**sdot**

| size | Accelerate | NEON | streaming | dispatched |
|---|---|---|---|---|
| 1024 | 44.9 ns | 44.9 ns, 1.00x | 111 ns, 0.41x | NEON, 1.00x |
| 2048 | 89.1 ns | 89.8 ns, 0.99x | 130 ns, 0.68x | NEON, 0.99x |
| 4096 | 112 ns | 177 ns, 0.63x | 138 ns, 0.81x | streaming, 0.81x |
| 8192 | 151 ns | 349 ns, 0.43x | 177 ns, 0.85x | streaming, 0.85x |
| 16384 | 229 ns | 708 ns, 0.32x | 250 ns, 0.92x | streaming, 0.92x |
| 65536 | 667 ns | 1833 ns, 0.36x | 708 ns, 0.94x | streaming, 0.94x |
| 131072 | 1.25 us | 2125 ns, 0.59x | 1291 ns, 0.97x | streaming, 0.97x |
| 262144 | 2.42 us | 3458 ns, 0.70x | 2417 ns, 1.00x | streaming, 1.00x |
| 1048576 | 10.7 us | 8892 ns, 1.20x | 9268 ns, 1.06x | NEON, 1.20x |
| 16777216 | 0.88 ms | 547899 ns, 1.61x | 877260 ns, 1.00x | NEON, 1.61x |
| 67108864 | 3.50 ms | 2223908 ns, 1.57x | 3518626 ns, 0.99x | NEON, 1.57x |

`sdot`'s window starts lower than it used to. Both of its engines were raced at
every step between 2,048 and 8,192 elements, three sweeps in one hold: the loop
takes 2,048 in 91.2 ns against the kernel's 108.1 and 2,560 in 111.7 either way,
and from there the kernel is ahead, 3,072 in 117.0 against 134.9, 3,584 in 125.0
against 157.4 and 4,096 in 136.6 against 179.7. Other shapes of the kernel
were tried and none kept: four groups per step ties two from 8,192 up and
loses at 1,024 and 4,096; one group loses everywhere; and writing the
four ZA vectors a call reaches, instead of zeroing all 64, is within 1% at 1,024
and 4,096. That last one is worth stating: the ZA prologue is the two `smstart`
controls and the `TPIDR2_EL0` save, not the clearing of ZA.

A dot product with no ZA at all was tried and is 2.7 times slower at 4,096
elements and 6.2 times at 65,536, eight streaming-vector accumulators against
the ZA form on the same buffers in one process. `bm cpu sme-peak` says why: a
streaming-vector FMLA reaches 30 GFLOPS on one thread and the multi-vector FMLA
into ZA 235. The ZA form is a multi-vector multiply-add
(`svmla_za32_f32_vg1x4`), not an outer product: each of the 64 lanes of a
group accumulates the products of the elements it was loaded with, so a step
of two groups costs 128 products for 128 input floats and no more.

The three windows start above the shortest calls, and `bm_vadd`'s starts one
step higher than its kernel's best number there. A streaming call of 1,024
elements costs 25 ns in some blocks of calls and 87 to 182 ns in others:
`smstart`, the ZA writes and `smstop` on a call of a few hundred nanoseconds
come out at four to seven times their usual cost some of the time, and our NEON
loop does not move. The cost a block pays is not a property of the process it
runs in, which the last section here measures. `bm_sme_sdot` and `bm_sme_saxpy`
at 4,096 elements and up did not show it in 96 process starts. A window edge is
therefore where the streaming kernel wins in both of its speeds, not in the
faster one: at 4,096 elements that is 169 ns against the loop's 211.

The fixed cost of a streaming call was then measured on its own: the median of
41 timed blocks of 4,000 calls each, in ten fresh processes, of three empty
calls that do the same nothing. A call that reads one group and writes it back
through ZA costs 16 to 35 ns, the same call without ZA 11 to 18 ns, and a plain
NEON call 0.9 ns, with every figure falling as the process warms and settling
at 18.2, 10.7 and 0.9 after five. So `smstart sm` and `smstop` are about 10 ns,
the ZA prologue is 7 ns more, and no process read above 35 ns for the call
through ZA: the prologue was the same 7 ns in all ten, and the four-to-seven-
times mode is not in the entry, the exit or the prologue of a fresh process.

That 10 ns is also the floor under `bm_sme_saxpy`, and what it adds to it is the
step itself, not the loads: at 65,536 elements the step that reaches y through
a zeroed ZA and `y * 1` takes 1,189 ns, one that reaches it by writing y into
ZA 1,703, and a vadd step of the same traffic and the same shape 1,701. The two
that write y in pause the loop where the one that multiplies it does not. Below
2,048 elements all three converge on 45 ns, twice what `bm_sme_vadd` spends on
the same bytes: a step of two `fmla` into ZA costs about 2.8 ns where a step of
two `fadd` costs 1.3, and no arrangement of the loop moved that.

The two speeds are not a property of the process. In one run of
`bm vs sme.vadd --sweeps 5` at 1,024 elements, our call read 87.2 ns in the
first two sweeps and 24.7 in the next three, and the 16-element call read 31.3,
21.4, 84.0, 19.9 and 19.9 over the same five. Nothing in the process changed
between those blocks: the same kernel, on the same buffers, entered and left
streaming mode at one of two costs, and which one it took is not visible to the
caller. That is why a window edge is where the streaming kernel wins in both of
its speeds, and why no dispatch can take the faster one.

Two ranges still lose to Accelerate, and no dispatch can fix them because
neither of our engines is ahead at those sizes: `sdot` from 3,072 to 65,536
elements (0.85 to 0.96) and `saxpy` from 4,096 to 65,536 (0.94 to 0.97). Below
the windows `saxpy` is 0.65 at 1,024 elements and 0.83 at 2,048, `vadd` 0.99
at 1,024, and `sdot`'s 16-element call 0.77. Every other size from 4,096 up is at or above 1.00.

**sgemm.skinny.** The standard product's streaming kernel wins two shapes and
the skinny NEON loops the rest, from a sweep of 64x3x64 to 4096x3x4096:

| shape | Accelerate | NEON | streaming | dispatched |
|---|---|---|---|---|
| 64x3x64 | 3.00 us | 435 ns, 6.90x | 1071 ns, 3.08x | NEON, 6.90x |
| 256x3x256 | 5.53 us | 2552 ns, 2.17x | 6604 ns, 0.83x | NEON, 2.17x |
| 1024x3x1024 | 99.2 us | 18625 ns, 5.32x | 72535 ns, 1.36x | NEON, 5.32x |
| 4096x3x4096 | 1.62 ms | 228456 ns, 7.11x | 1899964 ns, 0.85x | NEON, 7.11x |
| 4096x1x4096 | 319 us | 207581 ns, 1.54x | 1917482 ns, 0.17x | NEON, 1.54x |
| 1024x1024x3 | 35.8 us | 19125 ns, 1.87x | 26851 ns, 1.36x | NEON, 1.87x |
| 1024x1024x17 | 60.3 us | 38726 ns, 1.56x | 43402 ns, 1.38x | NEON, 1.56x |
| 4096x4096x1 | 691 us | 286241 ns, 2.42x | 308759 ns, 2.28x | NEON, 2.42x |
| 4096x32x4096 | 871 us | 3225885 ns, 0.27x | 1900994 ns, 0.45x | streaming, 0.45x |
| 256x256x16 | 1.83 us | 3396 ns, 0.54x | 10925 ns, 0.17x | NEON, 0.54x |
| 16x1024x1024 | 28.8 us | 90262 ns, 0.32x | 26768 ns, 0.86x | streaming, 0.86x |
| 8x4096x4096 | 1.40 ms | 845721 ns, 1.65x | 414996 ns, 3.35x | streaming, 3.35x |
| 4096x4096x17 | 1.05 ms | 756202 ns, 1.39x | 502448 ns, 2.10x | streaming, 2.10x |
| 4096x32x4096 | 871 us | 3225885 ns, 0.27x | 1825733 ns, 0.48x | streaming, 0.48x |
| 2048x32x2048 | 204 us | 856200 ns, 0.24x | 209414 ns, 0.98x | streaming, 0.98x |
| 4096x32x2048 | 392 us | 1524713 ns, 0.26x | 484199 ns, 0.81x | streaming, 0.81x |
| 4096x16x4096 | 876 us | 1543000 ns, 0.57x | 1829118 ns, 0.46x | NEON, 0.57x |

The rules from those rows are the constants in `linalg.h`: an m up to
`BM_SGEMM_SME_WIDE_ROWS` with at least `BM_SGEMM_SME_WIDE_SIDE` columns of A and
of B takes the streaming kernel's wide arrangement, which is 8x4096x4096 and
16x1024x1024; and a k of `BM_SGEMM_SME_K_FIRST` to `BM_SGEMM_SME_K_LAST` over a
panel at least `BM_SGEMM_SME_K_ROWS` by `BM_SGEMM_SME_K_COLS` takes its square
one, which is 4096x4096x17. A column count of `BM_SGEMM_SKINNY_MAX` over
`BM_SGEMM_SME_K_ROWS` rows and a k of at least `BM_SGEMM_SME_K_COLS` takes it
too: at 32 columns the loops transpose B and take a dot product per entry,
which is 0.24 to 0.27 of Accelerate's where the streaming kernel is 0.48 to
0.98. At 16 columns the loops win, so the interior of that range keeps them.
Everything else takes the NEON loops. Five shapes stay below 0.97 under both:
4096x32x4096 at 0.48, 256x256x16 at 0.54, 4096x16x4096 at 0.57,
4096x32x2048 at 0.81 and 16x1024x1024 at 0.85.

## Energy

Process energy alone does not settle this. `proc_pid_rusage`'s `ri_energy_nj`
reads 2.7 to 3 W per call for every streaming path and 6 to 8 W for every NEON
one, Accelerate's own streaming kernels included, which looks like the calling
core's power rather than what the shared matrix engines drew: a per-process
estimate does not see a block another core is driving. The rows below therefore
use powermetrics' package CPU power over a two-second loop of one side of one
case, sampled every 400 ms, less the same window idle, divided by the calls the
loop made. Both sides of a row are measured the same way, and the idle window
read 0.11 W for the stream rows and 4.8 W for the GEMM rows, which another
process's test run was raising. The GEMM rows' calls run 0.5 to 1.7 ms, so the
loop's own per-call reading is a small part of them; at 4,096 elements it is
not, so no stream row below 1M elements appears. A NEON path against a
streaming one still is not a fair energy comparison, since one runs on a core
and the other on a shared engine, so the rows here are the streaming ones.

| case | size | power, Accelerate / ours | energy per call, Accelerate | ours | ours / Accelerate |
|---|---|---|---|---|---|
| vadd | 1048576 | 6.18 W / 3.18 W | 160 uJ | 71 uJ | **0.44** |
| sdot | 1048576 | 3.18 W / 3.31 W | 35.5 uJ | 31.2 uJ | **0.88** |
| saxpy | 1048576 | 4.55 W / 3.21 W | 91.8 uJ | 65.4 uJ | **0.71** |
| sgemm | 16x1024x1024 | 7.38 W / 15.4 W | 190 uJ | 435 uJ | **2.29** |
| sgemm | 8x4096x4096 | 18.0 W / 18.1 W | 21.8 mJ | 6.2 mJ | **0.28** |
| sgemm | 4096x4096x17 | 18.4 W / 25.2 W | 15.7 mJ | 11.7 mJ | **0.75** |

## Where we still lose

Against Accelerate's fastest call, from the table:

- **16x1024x1024 is a loss, 0.87 times, and it draws 2.3 times the energy.**
  Both engines near their peak would need 17.8 us for these 33.5 Mflop, and
  Accelerate takes 23 us; ours takes 26.5 us and spends 250 us of CPU time
  against 24, because the shape (m of 16) puts every performance core on a
  call of 26 us. The process-energy estimate called it ten times Accelerate's,
  but package power, which sees both clusters, puts it at 15.4 W against
  7.4 W for 1.15 times the time: about 2.3 times the energy. It is the row the
  thread policy should change, not a row to report as a win.
- **The split NEON kernels lose where the call is short.** The NEON loop at
  65,536 elements is 0.91 times Accelerate's and at `sdot` 0.36: ten threads for
  a call of 1 to 2 us spend 12 to 20 us of CPU time to save nothing. The
  dispatched routines hand exactly those calls to the streaming kernels, which
  is where the windows in the section above come from.
- **A narrow product over many rows loses, 0.76 to 0.88 times.** 4096x32x4096
  runs 1.09 ms against 0.85 ms and 4096x16x4096 1.10 ms against 0.86 ms. The
  streaming kernel transposes A a block at a time, and at 32 columns or fewer
  that copy costs as many instructions as the outer products it feeds, so the
  call is bound by the transpose rather than by the two matrix engines. Giving
  the shape every performance core rather than two took 4096x32x4096 from 1.91
  to 1.09 ms and widening the rule from 32 columns to 16 took 4096x24x4096
  from 2.42 to 1.12 ms, but closing the rest needs a product that reads A
  without transposing it.
- **Square GEMM ties or loses from 1100 up, 0.86 to 1.08 times.** At 4096^3 it
  is 0.95 to 0.98 and at 2048^3 0.91 to 0.95; 768^3 is 0.96 to 1.00, and the
  sizes that still lose are 1100x900x700 (0.93), 1500^3 (0.88), 1536^3 (0.91)
  and 2000^3 (0.87). The phases are additive where Accelerate overlaps them:
  switched off one at a time on two threads at 4096^3 before the parts packed
  one panel of B between them, the panel cost 4.2 ms, moving C 5.7 and the pack
  of A 0.3, and what remained of the 45.7 ms call, 35.6 ms, is about the
  engine's peak rate for the outer products. At 2048^3 that remainder is 4.6 ms
  of 5.8, so there the loss is mostly the engine's own rate.
- **sdot loses below 65,536 elements**, 0.86 to 0.96 times, and ties or wins
  from there up. A call has a fixed cost past the 16.1 ns ZA entry: the
  partial sums leave ZA through memory and are added in normal mode, and at
  4,096 elements that tail is 18 of our 130 ns. Two groups per step took the
  routine from 0.77-0.94 to 0.86-1.02 across the window; what is left needs a
  cheaper way out of ZA, and every one tried here (a horizontal add in
  streaming mode, 32 partial sums instead of 64, no fold at all) moved the
  number by less than the 6% the same call varies between sweeps.
- **saxpy loses at 1,024** and at 4,096, 0.97 times, and ties or wins from
  8,192 up. Accelerate's saxpy at 1,024 takes 28 ns, less than our ZA entry
  plus one pass, and at 4,096 our 80.8 ns is 2.4 ns behind a call that reads
  and writes the same 48 KB.
- **A shape with one row or one column loses in the square arrangement.**
  4096x1x4096 is 0.17 times: with n of 1 the square kernel packs a panel of B
  for every block of rows to compute a single column.
- **CPU time.** Where our GEMM uses every performance core it spends more CPU
  time than Accelerate for the same call even when it wins: 4096x4096x17 uses
  4.43 ms against 2.10 ms for 0.48 times the wall time, and 8x4096x4096 4.22
  against 2.83 ms.

## What a narrow B costs now: the width of the transposing pass

The narrow product still transposes A, so it is bound by that copy rather than
by the outer products. The copy reads sixteen rows of A per pass, sixteen
floats from each, so the number of k steps a pass packs decides how much of
each row it reads at once. Measured on one thread at 4096x32x4096, where the
packed panel stays in cache either way:

| k steps packed per pass | one thread | GiB/s of A |
|---|---|---|
| 256 (what every other shape packs) | 5.05 ms | 12.6 |
| 512 | 4.24 ms | 15.0 |
| 1024 | 3.70 ms | 17.3 |
| 2048 | 3.43 ms | 18.6 |

For scale, a plain sequential read of the same 64 MiB on one thread takes
1.06 ms (60 GB/s), the same read in 1024-float segments 2.32 ms (29 GB/s), and
the segmented read on ten threads 337 us (199 GB/s). So the copy is what the
pass width is buying, and 4 KiB per row — one page — is where it stops paying:
at 2048 the packed panel is 256 KiB per thread and is read back from outside
the cache the copy filled.

A prefetch of the segment each row will read four segments later takes the
call from 1.12 ms to 1.03 ms on ten threads at the same block width. Both are
in `sme_gemm.c`, the width as `NARROW_KC` and the lookahead as `PACK_AHEAD`.

They are gated together with the ten-thread rule, on a B of at most 32 columns
over at least half a gigaflop, because both pay only where the copy is the
whole cost. Below that they cost: 2048x32x2048 ran 205 to 216 us on main's
kernels and 209 to 219 us with the wider pass, against 0.86 of Accelerate on
the two threads it keeps. And the lookahead is a second copy of the packing
function rather than a parameter of it: the test of that parameter in the row
loop cost 17% on 8x4096x4096, which is not a narrow shape and now runs exactly
the code it ran before.

The four tiles hold an arrangement that reads A's columns out of a ZA tile
instead of a transposed copy (`svld1_hor_za32` into a staging tile, then
`svread_ver_za32_f32_m` for each k step, with B read in place). It removes the
store and the reload of every packed block and cuts the block's instructions
from 144 to 80, but reading a column out of ZA is slower here than reading it
back from memory: 4096x32x4096 ran 6.35 ms on one thread against 3.70 ms for
the packed arrangement, and 8.34 ms at 4096x16x4096 against 4.56. It is not in
the library.

## What a k of one tile row costs the square arrangement

The square arrangement packs a panel of B as deep as the whole of k before its
first outer product. At a k of 16 that panel is all of B, so packing B is a copy
of B for one tile's worth of arithmetic — and with the ten threads a call of this
size is given, every thread pays it to cover its own 32 rows of C. The wide
arrangement needs no panel at all: it transposes the 16-row block of A it is
about to use and reads B where it lies.

Each column is that path at the thread count it is given for the shape, ours
to ours in one run of the head-to-head harness:

| shape | loops | square arrangement | wide, B in place |
|---|---|---|---|
| 32x32x16 | 380 ns | — | 179 ns |
| 64x64x16 | 1397 ns | — | 321 ns |
| 128x128x16 | 5398 ns | — | 768 ns |
| 256x256x16 | 3355 ns | 3375 ns | 2208 ns |
| 1024x1024x16 | 36476 ns | 36476 ns | 24458 ns |
| 2048x2048x16 | — | 140921 ns | 68118 ns |

`1024x1024x16` and `2048x2048x16` reach the streaming product on ten threads
either side of this change, the other four on one thread. The loops are
`bm_neon_sgemm_skinny`, which is what the shapes in the top four rows run on
main, and the square column is the arrangement the product used before it had
this one.

Two arrangements were measured and one was rejected. A 32 by 32 square that
also reads B in place halves the B loads (two vectors a k step for two vectors
of A, against four of B for one of A) and was within 3% of the wide one at
256x256x16; at 1024x1024x16 and 2048x2048x16 it was 2.3 and 2.4 times slower,
because the 128-byte strip it reads of each row of B is half the width of the
wide arrangement's and the stride between rows is the full row. Non-temporal
stores out of the tiles were rejected as well: reading a row of ZA back to store
it around the cache costs more than the read-for-ownership it avoids, 256x256x16
going from 2.73 us to 8.02 us.

So `bm_sgemm_skinny` hands a k up to `BM_SGEMM_SME_K_SMALL_LAST` over a panel of
at least `BM_SGEMM_SME_K_SMALL_SIDE` on each side to the streaming product, and
one thread does it: a call this short pays more for the pool's claim and join
than a second matrix engine returns (256x256x16 ran 2.19 us on one thread, 2.72
on two and 5.31 on ten).

## The strip width and the panel of B on the shapes that lose

Four shapes are behind Accelerate: two of about half a millisecond at a k of
700, and two tall ones. Five candidates were built into a copy of the library
with a switch on each, and timed against the same binary's own default reading,
in one hold, so a row of the tables below is the switch alone and not a change
of build. The short shapes were re-read at a second strip width afterwards,
because a call of half a millisecond lands in the streaming engine's slow state
often enough that one reading is not a measurement.

**The strip width does not decide either short call.** The strip is the columns
of B a pass packs and every block of rows multiplies from, and for these two it
comes out at 480 and 420 columns for 1100x900x700 and 576 and 524 for
900x1100x700. Rounded to whole blocks of 32, or narrowed until a pass walks four
strips, a call is the same call:

| strips of | 1100x900x700 | 900x1100x700 | 1024x1024x700 |
|---|---|---|---|
| 480, 420 (as it comes) | 424.2, 424.5 us | 434.6, 434.4 us | 451.0, 450.3 us |
| 900 | 424.3, 424.1 | 434.4, 434.5 | 450.6, 450.7 |
| 704 | 423.8, 424.7 | 434.3, 434.2 | 450.7, 450.7 |
| 448 | 423.3, 424.5 | 434.6, 434.4 | 453.5, 452.5 |
| 256 | 424.5, 424.2 | 434.8, 434.4 | 451.2, 451.7 |

The whole of the first column is 0.3% wide, the second 0.15%, and the third
0.7%, which is what the same call varies between sweeps. So the columns a pass
is cut into are not what the 0.93 and 0.90 of the first two columns of that
table are made of. `1024x1024x700` is 1.02 times Accelerate's call, so the 1.62
TFLOPS an engine that an earlier budget recorded for it was the slow state
again, and not a rate.

**A tall product does not pay for its panel of B crossing between the
clusters.** At 32768x1024x1024 the two parts of the cut pack one panel between
them, each 256 of its 512 columns, and both read the whole of it: half of what
each reads is new in the other cluster's cache. Giving each part its own copy
instead, so each reads only what it wrote, read 21.70 and 21.75 ms against 21.66
and 21.70, which is the spread of the same call. The panel is 2 MiB and read
back 512 times a strip, and neither cluster's copy of it is what the multiply is
waiting for.

What the tall shapes do pay for is the packed rows of A. A pass packs a part's
rows of A once into a buffer every column strip of that pass multiplies from,
and without that buffer each strip transposes the same rows again:

| shape | packed rows kept for a pass | transposed a block at a time |
|---|---|---|
| 32768x1024x1024 | 21.69, 21.70 ms | 23.83, 23.82 ms (+10%) |
| 16384x2048x2048 | 40.15, 40.18 ms | 46.14, 46.20 ms (+15%) |

**One strip of the whole of B rather than two is worth 0.9% on the taller of
them, and is not taken.** At 32768x1024x1024 a single strip is 4 MiB of panel
read back once a row block, which a cluster's L2 holds, and it takes the call to
21.58 and 21.59 ms against 21.77 and 21.77 for two strips of 2 MiB, back to
back. Narrowing the other way costs, and sharply: three strips of 256 is 23.04
and 23.04 ms and eight of 128 is 25.81 and 25.80, because a strip is a pass of
reading the packed rows of A and there are now four and eight of them. But the
same widening at 16384x2048x2048 is 55.0 ms for one strip of 16 MiB against 40.15
for four of 4 MiB, and the rule that would grant the wider panel to the first
shape cannot be told from the second without also granting it to 2048^3 and
4096^3, where the budget that decides it now was measured. It is 0.9% of one
shape, left on the table rather than risked on five.

**The cut by columns costs the pack of A twice, and sharing it loses more than
it saves.** With n the larger dimension the parts of a cut take columns, so both
cover every row of A and each transposes all of them for itself. One buffer
packed a range of row blocks per part, met at the barrier, read by both, halves
the copy — and reads half of it out of the other cluster's cache, which is what
the panel of B above says costs nothing there. It costs here:

| shape | each part packs every row | one buffer between them |
|---|---|---|
| 900x1100x700 | 434.1, 434.3, 434.8, 434.1, 436.2 us | 440.5, 448.0, 449.3, 448.9, 441.1, 443.2 us |
| 512x1024x700 | 233.1, 232.7, 233.0, 233.0, 233.2, 233.3 us | 238.7, 241.1, 240.6, 241.4, 239.2, 239.3 us |
| 1024x4096x512 | 1390.2, 1396.3, 1390.5, 1387.6, 1392.9, 1384.2 us | 1393.5, 1388.0, 1388.4, 1392.4, 1390.9, 1391.8 us |

The copy of A at 900x1100x700 is 51 us of a 458 us call and half of it is 26 us;
what the shared buffer costs is the 26 us it saves, so it is 1.5 to 3.4% slower
and reverted. At 1024x4096x512 the copy is 0.3% of the call and the two are
level, which is the same answer.

**Taking the rows instead of the columns for a shape whose n is larger is worth
1% on one of them and costs 5% on the next.** A cut by rows would let those
parts share a panel of B, which is what the shapes cut that way already do:

| shape | cut by columns | cut by rows |
|---|---|---|
| 900x1100x700 | 442.2, 443.4, 447.0, 449.5 us | 431.3, 430.5, 431.5, 430.0 us |
| 512x1024x700 | 242.5, 242.8, 240.0, 242.3 us | 253.6, 252.1, 253.7, 252.3 us |
| 1024x4096x512 | 1390.5, 1389.3, 1406.2, 1391.2 us | 1405.7, 1404.8, 1401.8, 1395.9 us |

The cut-by-rows column is the build that packs one panel of B between the parts,
which is what a cut by rows already does; the column-cut column also has the
pack of A shared, and the slower half of it is that. The 900x1100x700 row is
430 to 431 against 434 to 436 for what the tree does there: 1%, on a call that
needs 5% to reach parity. 512x1024x700 loses 5% the same way, and 1024x4096x512 ties,
so the dimension the cut takes is left where it is.

Five candidates, then, and none of them moves a shape: the strip width, sharing
the panel of B, sharing the pack of A, the dimension the cut takes, and one
strip instead of two. What is left behind them is the level of the copy of A,
70 GB/s and bound by how fast instructions can touch ZA rather than by memory,
and the multiply at 1.19 cycles an outer product against a floor of 1.0 that
four accumulator tiles set: neither of those was reached by any of the five.

## Reading the phases from inside a part, and one cheaper copy of B

Every phase table above came from a scratch build with a phase switched off. A
build with `BM_SME_PHASES` defined reads the counter at each boundary instead
and prints what each part spent, per call, at exit: the pack of A, the pack of B,
the meetings over the shared panel of B, the load of a block of C into ZA, the
outer products, and the store of it back. The shipped build compiles every read
away, so the only trace left in it is a zeroed array. The reads are not free:
against the same binary without them, alternately in one hold, they cost 7.5% of
a call at 1024^3, 7.4% at 1500^3, 5.4% at 2000^3 and 2.0% at 2048^3, a read at
every boundary of every block, so read the table for the shape of a call rather
than its level.

One hold, `bm vs sme.sgemm --sweeps 1`, two parts, the mean over the calls each
run made, in microseconds per call. The whole call is that build's own time, so
it reads above what the shipped build takes on the same shape:

| shape | whole call | pack A | pack B | meetings | zeroing and load of C | multiply | store of C | unaccounted |
|---|---|---|---|---|---|---|---|---|
| 1024^3 | 674 | 24.8 | 50.1 | 9.3 | 10.4 | 529 | 21.2 | 33 |
| 1500^3 | 2,058 | 58.0 | 178.0 | 76.1 | 21.8 | 1,643 | 45.9 | 71 |
| 1536^3 | 2,198 | 66.3 | 208.5 | 21.2 | 23.1 | 1,784 | 49.3 | 75 |
| 2000^3 | 4,981 | 236 | 409 | 159 | 39.9 | 4,012 | 82.9 | 126 |
| 2048^3 | 5,168 | 210 | 454 | 33.2 | 41.0 | 4,306 | 89.4 | 132 |
| 3072^3 | 19,627 | 755 | 2,236 | 283 | 92.1 | 15,841 | 266 | 536 |
| 1100x900x700 | 469 | 14.0 | 25.7 | 30.8 | 10.0 | 337 | 21.1 | 33 |

The column for the load of C is the zeroing of ZA and not a read: `k` is under
the depth of a pass on every shape here, so a block of C is never loaded back,
only stored. The meetings column is the wait of the part that arrives first, so it is the
imbalance of the two parts and not a cost of the barrier itself: at 1500^3 the
row cut leaves the second part 24 blocks to the first's 23, 4.3% more multiply,
and that part is 59 us behind on the multiply while the first part waits 76 us.

The pack of B is the largest phase after the multiply at every size here, 5.5%
of the call at 1100x900x700 and 11.4% at 3072^3. The multiply stays at the
engine's rate through all of it: the k loop alone, without the load and the
store of C that the earlier table folded into it, runs at 2.03 TFLOPS an engine
at 1024^3, 2.05 at 1500^3, 1.99 at 2000^3 and 2048^3 and 1.83 at 3072^3, against
the 1.96 to 2.00 `bm cpu sme-peak` gives a thread alone.

**The copy of B is at the memory rate.** Each part packs half of the columns of
B, since the two of them pack one panel between them: at 2048^3 that is 8.4 MB
read and 8.4 MB written in 454 us, 37 GB/s a part and 75 GB/s between them, and
at 1500^3 4.5 MB each way in 178 us, 50 GB/s a part. For scale, `bm cpu sme-peak`
measures 122 GB/s of streaming loads on one thread and 195 on two. So the copy
has room in it, and the way to it is not the walk of the copy: a step that
reads a group's whole width of a row, 512 bytes rather than 128, so the copy
visits each row of B a quarter as often and the prefetcher sees four lines
advance instead of one, was built for every panel below `BIG_PANEL_FLOATS` with
its stores left in the cache (a small panel is read back from L2, so it must not
write past it). Against main's binary, alternating in one hold, two rounds,
ours as the ratio of Accelerate's call to ours:

| shape | main | the grouped copy |
|---|---|---|
| 1024^3 | 1.04, 1.07 | 1.17, 1.02 |
| 1100x900x700 | 0.917, 0.937 | 0.850, 0.857 (-7 to -9%) |
| 1500^3 | 0.891, 0.893 | 0.866, 0.867 (-3%) |
| 2000^3 | 0.870, 0.867 | 0.812, 0.816 (-6%) |
| 2048^3 | 0.958, 0.954 | 0.948, 0.955 (-1%) |

It is not kept. The write side of the copy is the reason: one block of the panel
is written a row at a time, so its stores walk one contiguous 32 KiB block and
the copy has a single write stream, and grouping four blocks turns that into
four streams `32 kc` floats apart, which costs more than the reads gain. The
four-row-a-step copy below the big panels that was rejected earlier lost the
same way.

**What the table leaves is the overlap, not the copy.** At 2000^3 the multiply
alone is 4,012 us and Accelerate's whole call is 4,254. Our multiply already
runs at the engine's rate, so Accelerate's cannot be much cheaper, and its
copies have to be hidden behind its multiply or not made at all. Everything that
could be shaved off the copy of B is 2% of a call, and half of what the pack and
the moves of C cost together is still less than the 15% these shapes are behind.

## Packing the next panel while the engines multiply

The phase table above leaves the pack of B as the one phase with room in it: it
is 5.5% of a call at 1100x900x700 and 11.4% at 3072^3, and it sits on the
critical path of the part that packs it. Every cheaper walk of the copy lost
(a group at a time, two rows a step, a line at a time, past the cache), and the
multiply already runs at the engine's rate, so what was left was not to shrink
the pack but to move it: a cluster has five performance cores and one engine,
so while a part's thread waits on its engine, four cores of that cluster are
idle.

A cut by rows now hands the pack of B to one of them. Every part of that cut
covers all the columns of a strip, so one panel serves the whole cut, and a
part past the cut packs panel *t* into one of two buffers while the engines
multiply panel *t - 1* out of the other; all of them meet once a panel on the
same atomic word the shared panel already used, so the pack leaves the critical
path and the meetings are no more frequent than they were. Two things make room
for the second buffer: the walk enumerates the panels of a pass in one order
that a part with no rows can follow, and a strip takes half the columns it used
to when a packer is there, so two panels of B live where one did. Narrowing a
strip is the cheapest thing in this kernel: swept from 256 to 900 columns on
three shapes it moved a call by 0.3 to 0.7%, which is the spread of the same
call.

Measured against main's Release binary, alternating per shape in one hold, two
rounds, `bm vs sme.sgemm --size S --sweeps 1`, in microseconds per call; the
last column is Accelerate's call over ours on each side, above 1 meaning ours is
faster:

| shape | main | with the pack ahead | this over main | against Accelerate |
|---|---|---|---|---|
| 1500^3 | 1,993 | 1,909 | 0.958 | 0.889 to 0.928 |
| 1536^3 | 2,149 | 2,051 | 0.954 | 0.915 to 0.956 |
| 2000^3 | 4,925 | 4,776 | 0.970 | 0.871 to 0.908 |
| 2048^3 | 5,245 | 5,067 | 0.966 | 0.961 to 0.988 |
| 16384x2048x2048 | 40,165 | 40,239 | 1.002 | 0.915 to 0.940 |
| 1100x900x700 | 427 | 428 | 1.003 | 0.930 to 0.927 |
| 1024^3 | 647 | 646 | 0.998 | 1.069 to 1.069 |

The other shapes of the same hold read 0.986 to 1.012 of main: 256^3 to 768^3, 900x1100x700, 1200^3, 3072^3, 4096^3,
4096x1024x1024, 32768x1024x1024, 8x4096x4096, 4096x4096x17, 16x1024x1024,
48x48x1000 and 304x304x1000. A call of 1024^3 or 1100x900x700 read 1.6% faster
with an early gate at 1 Gflop and 1000^3 1.4% slower, so the gate sits above
all three.

**Three gates, each from a loss.** A call of 1000^3 is 593 us and its pack is 50
us; a thread starting on that panel and one meeting more per strip cost more
than the copy they hide, 1.4% of the call, three alternations the same way. So
the pack ahead starts at 4 Gflop, which keeps it to 1500^3 and up and leaves
1000^3 and 1024^3 on the path they had. The taller cuts lose for the other
reason: a part reads the whole panel of B once per block of rows, so a part
with many blocks is bound by reading it, and a second panel plus the pack
behind it take the L2 those reads come from. 16384x2048x2048, 256 blocks a
part, ran 5.4% slower (40.28 to 42.44 ms) and 32768x1024x1024, 512 blocks,
7.0% (21.72 to 23.24 ms), so a part walks at most 48 blocks with the pack
ahead. Both of those shapes then measured level with main, 21.80 against 21.82
and 41.9 against 41.1 ms, which is the spread of those two calls. The third is
the width of B: with a packer a strip takes half the columns it would, so a B
of 512 columns ends in strips of 256, the narrowest the pack ahead was measured
on. 2048x512x2048 ran 9% slower (1.44 against 1.32 ms, three rounds the
same way), 2048x768x2048 level and 2048x1024x2048 and 2048x1500x2048 5% faster,
so the pack ahead needs `AHEAD_MIN_COLS` (1024) columns of B.

**What is left.** The engines still wait at every panel for the part with more
rows: at 1500^3 the cut leaves the second part 24 blocks to the first's 23 and
the first waits 76 us of a 2,058 us call. A cut that split that last block by
columns, or a finer block for the leftover, is the lever after this one, and it
is worth about 3.7% on that shape and 3.2% at 2000^3; it wants the row cut to
hand each part a list of rectangles rather than one range, which the walk here
does not do. The pack ahead itself is still a copy at 37 to 50 GB/s a part; a
faster copy would now shorten only the packer's own work, which is not what a
call waits on.

## The pack ahead past 32 MiB of B

The pack ahead stopped at a B of 32 MiB, where a part's panel of B is cut from
the budget under that size. What decides it is not the size of B but how many
blocks of rows a part walks. Past 32 MiB the pass follows k up to `KC_DEEP`
(3072 k steps in one pass at 3072^3, 2752 in three passes at 1024x1024x8256),
and halving the strips for the packer brings one panel to about 3 to 4 MiB: the
two a packer keeps fit a cluster's L2. The copy is also the largest share of a
call where B is large, 11.4% of 3072^3 against 5.5% of 1100x900x700, so there
is more of it to hide there than anywhere it ran.

The bound on the blocks a part walks is what keeps the pack ahead to the shapes
it pays on, and it now stands on its own: 48 blocks. 4096^3, whose parts walk
64, read 1% slower with the pack ahead over three runs (42.19 against 41.46 ms
at the median, and 0.9% the other way in the first of them), so it keeps the
two parts sharing one panel between them. 16384x2048x2048 and 32768x1024x1024,
256 and 512 blocks a part, never reached the gate.

Against main's Release binary, alternating per shape (`main, ours, ours, main`,
2 to 3 pairs, median in microseconds per call; the last column is Accelerate's
call over ours in the same session, above 1 meaning ours is faster):

| shape | main | with the pack ahead | main over ours | against Accelerate |
|---|---|---|---|---|
| 3072^3 | 20,536 | 18,241 | 1.126 | 1.058 |
| 1024x1024x8256 | 7,210 | 6,327 | 1.140 | 1.023 |
| 2048x2048x8256 | 23,555 | 22,031 | 1.069 | 1.022 |
| 3072x3072x4096 | 26,776 | 24,747 | 1.082 | 0.975 |
| 2560x2560x4096 | 18,875 | 17,433 | 1.083 | 0.960 |
| 3072x3072x2750 | 17,564 | 16,113 | 1.090 | 1.069 |
| 3000^3 | 17,217 | 16,626 | 1.036 | 0.997 |
| 3000x2800x3000 | 15,022 | 15,017 | 1.000 | 1.002 |
| 3000x2600x3000 | 14,008 | 14,061 | 0.996 | 1.003 |
| 2800x2800x3100 | 14,649 | 14,588 | 1.004 | 0.993 |

Twelve shapes drawn at random (seed 5050) across the reached band
(`1024 <= n <= m <= 3072`, B past 32 MiB) all ran faster than main, from 1.5%
(`2757x2541x8577`, 38.24 against 38.83 ms, 1.013 of Accelerate) to 13.2%
(`1176x1120x8759`, 7.26 against 8.36 ms, 1.087 of Accelerate), with the rest
between 2.4% and 6.9% (`2918x1438x6995`, `2496x1761x8127`, `2371x1627x5780`,
`2340x2095x4128`, `1799x1364x7016`, `3051x2307x4628`, `2459x1244x7986`,
`2537x2399x5231`, `2504x1903x7235`, `1782x1570x6919`). Shapes outside the gate
keep their path (`256^3` to `2048^3`, `4096^3`, `32768x1024x1024`,
`16384x2048x2048`, skinny and short-k products). The pack ahead now puts
`3072^3` above Accelerate (1.058 where it sat at 0.95).

## The cut that will not divide evenly

The wait at each panel for the part with more rows is the last thing the barrier
column shows. At 1500^3 the cut hands the parts 23 blocks of 32 rows and 24, and
the first part spends 76 us of a 2,058 us call waiting. A block of rows costs the
engine the same outer products whatever width of a strip it covers, so the block
two parts meet on can be split between them by columns: each part then walks half
of that block and as many whole blocks as the other, so both issue the same
number of outer products.

That evens the multiply and does not shorten the call. On a build that reads the
phases, 1500^3 moved from 1.647 and 1.726 ms of multiply in the two parts to 1.706
and 1.686: the imbalance is gone, but the shared block is packed for A twice, both
parts load and store a partial block of C, and the total the engines issued rose
0.6%. Six paired holds of the whole call at 1500^3 read 1.018, 0.982, 0.984,
0.987, 0.999 and 0.991 of main, a median of 0.989. The wait was cheaper than the
even cut. It is not in the tree.

What is left on the shapes under 3072^3 is therefore not the cut but the
overhead around the multiply. At 1500^3 the part with 24 blocks spends 1,726 us
of its 2,005 us call in the multiply, at 1.98 TFLOPS on its engine, and
Accelerate's whole call in the same hold is 1,773: some 50 us of overhead against
this kernel's 280, of which 64 are the pack of A, 70 the load and the store of C,
and the rest the waits at the panels. Hiding the pack of B took the last 4% off
those shapes; the next 7% is in what the engines are not doing while the rows of
A are packed and the blocks of C are moved.

## Cutting the overhead around the multiply

Timing the outer `malloc`/`free` around the pool alongside per-part phases shows
where the remaining 280 us at 1500^3 and ~460 us at 2000^3 actually sit:

- **Scratch allocation is not the hot-path cost.** `malloc` returns in 0.14 to
  0.65 us and `free` in 0.45 to 2.4 us even at 25 to 54 MiB because macOS
  `libmalloc` recaches the buffer between calls. A 16 KiB-aligned reusable
  scratch cache gave no hot-call gain and cost 10 to 50 us at 1500^3 from fixed
  page-offset aliasing; it is not kept. Dropping unused per-part buffers for
  packer parts still cuts peak scratch allocation by about 30% (22.1 to
  16.5 MiB at 1500^3, 35.6 to 26.1 MiB at 2000^3, 77.5 to 54.3 MiB at 3072^3).
- **The single packer does not stall the engines after panel 0**, but it runs on
  one of the two performance clusters and slows that cluster's engine by 2 to 5%
  per call; static row cuts expose both odd row-block counts and that cluster
  asymmetry at every strip barrier.
- **Half-line packing of A and predicated C loops.** `pack_a` walked rows 0..15
  across the entire pass depth writing 64 bytes every 128 bytes across 256 to
  512 KiB, then walked rows 16..31 a second time, thrashing L1D. `square_block`
  loaded and stored all 32 rows inside a 16-iteration loop with per-row
  predicate selection and address masking.

Four changes remove those costs:

1. **Four-tile full-line transpose (`pack_a_32`) and split C loops.** Full
   32-row blocks transpose 32 k-steps across all four ZA tiles at once with
   64-float lookahead prefetch, reading and writing full 128-byte cache lines.
   That roughly halves `pack_a` (278 to 119 us at 2000^3, 340 to 158 us at
   2048^3, 852 to 520 us at 3072^3) and speeds up `1024x1024x8256` by 11.0% and
   `2048x512x2048` by 3.9%. It is gated on `kc > KCMAX` or `A >= 32 MiB` (two
   16 MiB P-cluster L2 caches): where `kc <= KCMAX` and each cluster's half of
   A fits in L2 (`48x48x1000`, `512^3`, `1024^3`, `2080x256x1024` +9.3%,
   `2080x512x1024` +6.8%, `4096x512x1024` +5.5%), the 32-row prefetching
   transpose adds cache conflict pressure, whereas from 32 MiB up A streams
   from DRAM and it wins cleanly (`8192x512x1024` -3.2%, `8192x1024x1024` -6.8%,
   `32768x1024x1024` -1.7%). Splitting `square_block`'s C load and store into top
   (`0..min(rows, 16)`) and bottom (`16..rows`) loops saves 42 us at 2000^3 and
   51 us at 2048^3.
2. **Lock-free two-slot ring buffer.** Replacing the lockstep barrier in
   `gemm_panels_ahead` with `panel_ready` and per-engine `part_done[]` lets the
   packer exit as soon as its last panel is published (cutting process CPU time
   4 to 12%) and lets engines overlap packing pass 0 of A with panel 0 of B.
   Multi-pass and multi-part cuts with one odd row block alternate that block
   across strips.
3. **Two-ended dynamic row-block claiming.** On single-pass two-engine
   pack-ahead cuts, both engines index one contiguous packed-A pass buffer by
   global row block and claim blocks from opposite ends of each strip (0 upward
   vs `blocks - 1` downward), keeping L2 locality at each end while balancing
   both odd block counts and cluster interference to within 1 to 3 us between
   engines.
4. **Short-lived startup helpers and initial ramp-up strip.** On that same
   single-pass two-engine path, up to three startup helpers (capped by
   performance cores minus three) split panel 0 of B alongside the main packer,
   using a 128-column initial strip when B fits in 32 MiB across six or more
   strips with `nc >= 224`. Both engines SME-pack A blocks only until panel 0 is
   ready (~16 us at 1500^3, ~27 us at 2000^3) and immediately launch strip 0,
   while the startup helpers finish NEON-transposing remaining A blocks behind
   per-block atomic state (`a_state[]`) and return within 80 to 210 us.

Other variants tested and dropped: grouped cached `ldp`/`stp` in `pack_b` below
`BIG_PANEL_FLOATS` (+15 to +35 us slower at 2000^3), widening strips by relaxing
`strips *= 2` (slower across 1500^3 to 2048^3), and keeping two helper threads
spinning for the full call (+25 to +30% CPU time and slower on 1500^3 to
2048^3).

Interleaved against `ddf62b5`'s Release binary (`main, ours, ours, main`, two
pairs = four readings per side, `bm vs sme.sgemm --size S --sweeps 1`, median
ours in us) and five alternating sweeps (`--sweeps 5`) on the target sizes:

| shape | main (us) | ours (us) | delta vs main | `--sweeps 5` ratio vs Accelerate | CPU, Accelerate / ours (ms) |
|---|---|---|---|---|---|
| 1500^3 | 1,942 | **1,818** (1,815 on 5-sweep) | -6.4% | 0.977 (0.976-0.981) | 5.10 / 5.30 |
| 1536^3 | 2,053 | **1,930** (1,929 on 5-sweep) | -6.0% | **1.021** (1.019-1.022) | 5.73 / 5.65 |
| 2000^3 | 4,790 | **4,300** (4,294 on 5-sweep) | -10.2% | **1.015** (0.993-1.052) | 12.72 / 12.77 |
| 2048^3 | 5,082 | **4,672** (4,675 on 5-sweep) | -8.1% | **1.073** (1.067-1.077) | 14.66 / 14.60 |
| 3072^3 | 17,743 | **16,501** (16,582 on 5-sweep) | -7.0% | **1.079** (1.072-1.090) | 53.03 / 50.05 |
| 4096^3 | 41,864 | **41,714** (41,512 on 5-sweep) | -0.4% | 0.998 (0.959-1.004) | 122.49 / 84.35 |
| 1024x1024x8256 | 5,825 | **5,185** | -11.0% | 1.228 (1-sweep) | 18.04 / 14.78 |
| 2048x2048x8256 | 21,778 | **20,599** | -5.4% | 1.054 (1-sweep) | 63.90 / 59.65 |
| 2048x1024x2048 | 2,647 | **2,382** | -10.0% | 1.129 (1-sweep) | 7.90 / 7.40 |
| 2048x512x2048 | 1,332 | **1,276** | -4.2% | 1.031 (1-sweep) | 3.83 / 2.52 |
| 3000x2800x3000 | 15,039 | **14,423** | -4.1% | 1.041 (1-sweep) | 44.52 / 42.28 |
| 32768x1024x1024 | 21,763 | **21,442** | -1.5% | 0.857 (1-sweep) | 55.20 / 42.68 |
| 16384x2048x2048 | 40,320 | **39,754** | -1.4% | 0.923 (1-sweep) | 108.80 / 79.57 |

Cold calls (`--cold`) also improved at 1500^3 (1,882 to 1,817 us, 0.974 of
Accelerate) and 2000^3 (4,557 to 4,299 us, 0.996 of Accelerate). Small and
L2-resident guards (`64^3`, `256^3`, `512^3`, `768^3`, `1024^3`, `48x48x1000`,
`304x304x1000`, `1100x900x700`, `900x1100x700`, `1000x3000x1000`,
`2080x256x1024`, `2080x512x1024`, `4096x512x1024`, `8x4096x4096`,
`16x1024x1024`, `4096x4096x17`) all hold level or gain; eight seeded random
shapes (seed `20261212`) across the reached paths improved by 0.5% to 6.6%, and
a second seeded sample of ten shapes (seed `5252`) ran 1.4% to 8.8% faster on
eight reached shapes and level on the two unsplit L2-resident shapes
(`2340x442x948`, `2109x2557x1483`). At 1500^3 the bare strip multiply is
1,784 us against Accelerate's 1,774 us whole call, leaving ~34 us of total
startup and synchronization overhead.

## Wide and tall rectangular cuts

Two rectangular regimes remained 6 to 14% behind Accelerate after the square
overhead work: wide shapes (`m < n`) and tall single-pass shapes
(`blocks_a_part > AHEAD_BLOCKS`).

### Wide shapes (`m < n`) and tighter pack-ahead gates

Previously `split_rows` required `m >= n`, so any wide shape (`m < n`, even by
one row) fell back to a column cut. That disabled B sharing, disabled the
lock-free B packer and startup helpers, and forced both clusters to pack all
`m` rows of A twice.

Switching wide shapes unconditionally to a row cut without pack-ahead loses
2 to 44% (`64x4096x1024` +37%, `128x4096x1024` +24%, `256x4096x1024` +13%,
`512x1024x700` +10%, `900x1100x700` +1.6%) because two barrier meetings per
strip outweigh sharing a panel. With pack-ahead enabled, a sweep of `m` against
wide `n` shows a clean crossover at `WIDE_ROW_SPLIT_MIN_M = 256`: below 256
rows a single B-packer cannot stay ahead of two engines (`128x4096x1024` +23%,
`160x4096x1024` +7%, `192x2048x2048` +0.3%), whereas from `m = 256` up
row-split pack-ahead wins across every wide shape (-5% to -20%). Wide shapes
with `blocks_a_part > AHEAD_BLOCKS` also take `split_rows = 1`, reaching either
the tall pipeline below (`3200x3500x1024` -8.5%) or shared-panel row cuts when
B exceeds 16 MiB (`4096x8192x1024` -3.1%).

Because the lock-free ring buffer and startup helpers cut per-panel overhead,
`AHEAD_MIN_FLOPS` lowers from 4.0 to 2.0 Gflop and `AHEAD_MIN_COLS` from 1,024
to 768 when B spans more than one 2 MiB panel (`n * min(k, kcmax) >
PANEL_FLOATS`). That brings `1000^3` (-2.6%), `1024^3` (-5.7%, 1.137x
Accelerate), `1200^3` (-3.5%), and `2048x768x2048` (-8.7%, 1.017x Accelerate)
onto pack-ahead while leaving sub-2 Gflop shapes (`896^3`, `960^3`,
`900x1100x700`, `1100x900x700`) and single-panel short-`k` calls
(`2048x2048x128`, `2048x2048x256`) on their existing paths. Padding
`part_done[]` to 128-byte cache lines and waiting with `ldaxr` + `wfe`
(falling back to `yield` under ThreadSanitizer) stops an idle helper from
polling the cluster load queue and trimmed ~35 us and ~10% CPU time on
`1000x3000x1000`.

### Two-slot NEON macro-block pipeline for tall shapes (`m >> n`)

Phase timing (`-DBM_SME_PHASES`) on tall shapes above `AHEAD_BLOCKS`
(`8192x1024x1024`, `16384x1024x1024`, `32768x1024x1024`, `8192x2048x2048`,
`16384x2048x2048`) exposed three costs:

1. Synchronous `pack_a` on the two matrix engines (457 us at `8192x1024x1024`,
   2,124 us at `32768x1024x1024`, 2,024 us at `16384x2048x2048`).
2. `malloc`/`free` churn and DRAM spill of the 64 to 128 MiB full-pass A buffer
   (~238 us at 64 MiB and ~660 to 703 us at 128 MiB of `vm_allocate` /
   `vm_deallocate` plus reading packed A back from DRAM).
3. Synchronous `pack_b` (88 to 601 us) while idle P-cores sat unused.

`gemm_tall_ahead` replaces the full-pass A buffer on single-pass two-engine
tall calls (`blocks_a_part > AHEAD_BLOCKS`, `n >= AHEAD_MIN_COLS`,
`multi_panel_b`, `b_pad_cols * kc <= 16 MiB`, `flops >= 2.0 Gflop`):

- Burst helpers split strip 0 of B (`panel0_slice`), pack the remaining 2 MiB B
  strips (`TALL_STRIP_FLOATS = 524,288`) once in parallel into `tall_b_pass`,
  and exit.
- One persistent helper (`part == 2`) NEON-packs 16-block macro-blocks of A
  (`TALL_MB = 16`, 512 rows per slot) into a two-slot ring (`tall_a_ring`, slot
  `g & 1`) ahead of both engines, sleeping on `part_done[]` with `wait_ge_size`.
- On macro-block 0, each engine SME-packs and multiplies its half directly in
  slot 0 while B strips pack (~45 to 85 us). On macro-blocks `g >= 1`, both
  engines share the ready slot and claim 32-row blocks from opposite ends of
  every strip (`tall_claim[slot][st]`), balancing cluster skew to under 5 us.
- Scratch overlays `job.packs` and stays under 32 MiB (avoiding VM churn) while
  keeping the active A macro-block plus 2 MiB B strip inside each cluster's
  16 MiB L2. When the pool is busy (`at_once < parts + packers`), the call
  falls back cleanly to per-part buffers.

Variants tested and rejected on tall shapes:

- **Four-slot private per-engine macro-blocks:** 60 to 200 us slower across all
  six tall targets with up to ~1 ms of cluster tail skew on `16384x2048x2048`
  and twice the ring footprint.
- **Wider B strips (4 or 8 MiB) or larger macro-blocks (`MB = 32, 64`):**
  slower than 2 MiB strips and `MB = 16` across tall shapes due to L2 eviction.
- **`dc zva` ahead of `C` writes on `C >= 32 MiB`:** 10 to 15% slower across
  `8192..32768x1024x1024` and `8192..16384x2048x2048` from zero-line
  serialization.
- **Non-temporal `svstnt1` stores (`last = 1`) on `C >= 32 MiB`:** 2 to 4%
  slower in `gemm_tall_ahead`.

### Measured results

Interleaved against `675eff5`'s Release binary (`main, ours, ours, main` twice,
four readings per side, `bm vs sme.sgemm --size S --sweeps 1`, median ours in
us) and five alternating sweeps (`--sweeps 5`) against Accelerate's fastest
call in the same run:

| shape | main (us) | ours (us) | delta vs main | `--sweeps 5` ratio vs Accelerate | CPU, Accelerate / ours (ms) |
|---|---|---|---|---|---|
| 900x1100x700 | 440.9 | 441.0 | +0.0% | 0.898 | 0.77 / 0.52 |
| 1000x3000x1000 | 1,896.7 | **1,764.8** | -7.0% | 0.987 (0.990 cold) | 4.95 / 4.79 |
| 1500x2000x1500 | 2,704.0 | **2,407.4** | -11.0% | 0.969 | 6.77 / 7.24 |
| 1814x2260x1513 | 3,914.9 | **3,415.0** | -12.8% | **1.021** | 10.04 / 10.00 |
| 2109x2557x1483 | 4,977.9 | **4,427.3** | -11.1% | 0.982 | 12.81 / 12.85 |
| 2000x2048x2000 | 5,223.4 | **4,431.2** | -15.2% | **1.121** | 14.50 / 12.80 |
| 1024x4096x2048 | 5,878.6 | **4,752.0** | -19.2% | **1.279** | 17.36 / 14.42 |
| 1536x3072x1536 | 4,542.3 | **4,016.9** | -11.6% | **1.125** | 13.23 / 11.93 |
| 2048x4096x2048 | 11,067.7 | **9,430.5** | -14.8% | **1.076** (1.074 cold) | 29.92 / 28.47 |
| 512x2048x2048 | 1,459.0 | **1,243.9** | -14.7% | **1.423** | 4.95 / 3.87 |
| 256x2048x2048 | 808.4 | **728.6** | -9.9% | **1.104** | 2.31 / 2.24 |
| 256x4096x1024 | 875.9 | **730.8** | -16.6% | 1.109 (1-sweep) | 2.11 (ours) |
| 1024x2048x8192 | 12,643.2 | **10,057.1** | -20.5% | 1.256 (1-sweep) | 29.11 (ours) |
| 4096x1024x1024 | 2,553.0 | **2,366.7** | -7.3% | **1.036** | 7.20 / 7.14 |
| 8192x1024x1024 | 5,277.4 | **4,688.2** | -11.2% | 0.997 (**1.000** cold) | 13.78 / 14.31 |
| 16384x1024x1024 | 10,745.4 | **9,334.1** | -13.1% | 0.992 | 27.47 / 28.44 |
| 32768x1024x1024 | 21,429.8 | **18,613.4** | -13.1% | **1.034** | 56.46 / 56.05 |
| 8192x2048x2048 | 20,033.2 | **18,758.9** | -6.4% | **1.126** | 56.87 / 55.54 |
| 16384x2048x2048 | 39,681.4 | **37,483.7** | -5.5% | 0.978 (0.977 cold) | 110.75 / 111.76 |
| 1000^3 | 591.4 | **575.9** | -2.6% | 0.959 (1-sweep) | 1.64 (ours) |
| 1024^3 | 641.9 | **605.5** | -5.7% | **1.137** | 1.86 / 1.78 |
| 1200^3 | 987.4 | **953.1** | -3.5% | 0.987 (1-sweep) | 2.16 (ours) |
| 2048x768x2048 | 1,963.8 | **1,792.7** | -8.7% | 1.017 (1-sweep) | 5.86 (ours) |

Six-alternation checks (`--sweeps 3`) at every dispatch-window edge won 6 of 6
runs each: `1000^3` (-3.0%), `256x4096x1024` (-16.4%), `2048x768x2048` (-8.8%),
and `3104x1024x1024` (-6.1%). Twelve fresh unaligned random shapes (Python
`random.Random(5555)`) across the wide, lowered-gate, and tall paths won 12 of
12 against `675eff5` by 5.4% to 18.3% (`2015x2322x814` -7.6%, `1260x2453x1109`
-8.2%, `1252x1776x1093` -5.4%, `597x2330x1801` -15.9% at 1.149x Accelerate,
`489x1852x2056` -18.3% at 1.136x, `1479x890x1523` -7.8%, `2130x841x2070` -10.1%
at 1.042x, `2253x804x1295` -6.0%, `16219x1564x777` -11.9%, `17685x1481x566`
-9.8%, `14969x845x847` -16.0% at 1.004x, `7822x1708x863` -8.6%). All square
and guard shapes (`256^3` to `768^3`, `1100x900x700`, `1500^3` to `4096^3`,
`64x4096x1024`, `128x4096x1024`, `224x4096x1024`, `2048x512x2048`,
`2080x256x1024`, `4096x512x1024`, `2048x2048x128`, `2048x2048x256`,
`8192x1024x8192`, `1024x1024x8256`, `8x4096x4096`, `4096x4096x17`,
`16x1024x1024`, `48x48x1000`) hold level. Remaining gaps are shapes below the
2 Gflop pack-ahead threshold (`900x1100x700` 0.898x, `1100x900x700` 0.936x) and
multi-pass tall shapes where `k > kc` (`8192x1024x8192` 0.895x).

## Multi-pass tall, large-B column groups, and shallow-wide column pack-ahead

A 78-shape survey against Accelerate on `e265daf` (60 log-uniform random shapes
drawn with Python `random.Random(57)` over `64..8192` capped at 64 Gflop, plus
18 fixed shapes from `256^3` through `4096^3` and rectangular tall/wide cuts)
found 44 of 78 shapes beating Accelerate, 9 within 3%, and 25 more than 3%
behind, for 11.794 ms total lost. Three regimes accounted for 89.7% of all ms
lost:

1. **Multi-pass tall products (`blocks_a_part > AHEAD_BLOCKS`, `k > kc`)**:
   43.1% of total ms lost (`8192x1024x8192` at 0.886x, 5.08 ms lost; `pack_a`
   4.19 ms and `pack_b` 1.09 ms synchronous on the two engines).
2. **Large-B tall, tall-wide, and large-square products (`blocks_a_part >
   AHEAD_BLOCKS`, `B > 16 MiB`)**: 34.5% of total ms lost (`8192x2048x4096` at
   0.906x, 4.07 ms lost; `4096^3` paying 1.02 ms `pack_a` + 2.17 ms `pack_b`
   synchronous; `3200x4096x2048`, `3546x4234x1203`, `4096x8192x1024`,
   `8192x4096x2048` paying 1.0 to 2.4 ms synchronous packing).
3. **Shallow-wide column cuts (`m in 17..255`, `n >= 1024`, `B >= 4 MiB`)**:
   12.1% of total ms lost and 58.5% of random-shape ms lost, including the worst
   ratios in the survey (`128x4711x2497` 0.610x, `116x2568x3130` 0.649x,
   `70x2272x785` 0.663x, `131x1865x2128` 0.779x, `108x7445x198` 0.814x), where
   each engine packed half of B synchronously while eight performance cores sat
   idle.

Three changes address all three regimes while keeping scratch bounded and
preserving existing paths:

1. **Multi-pass and column-group `gemm_tall_ahead`.** `gemm_tall_ahead` now
   loops over outer column groups (`tall_ng` rounded to 32 columns, keeping each
   group's packed B within 16 MiB) and outer `k` passes (`add = (pass > 0)`),
   splitting row blocks evenly across `total_mg` macro-blocks (`b0 = g * blocks
   / total_mg`) so the final macro-block never shrinks to a 1-to-4 block tail.
   Burst helpers pack `outer = 0`'s B strips and exit; for every subsequent
   outer pass or column group, the persistent NEON helper pre-packs macro-block
   0 into the free `tall_a_ring` slot and streams each strip of B into
   `tall_b_pass` right behind the engines' final macro-block via monotonic
   per-strip counters (`tall_b_done[2]` -> `tall_b_ready[]`, `ldaxr`/`wfe` wait
   outside ThreadSanitizer). For multi-outer passes deeper than `KCMAX_BIG`, B
   strips widen to 4 MiB (`TALL_STRIP_DEEP_FLOATS`, `nc = 256` at `kc = 4096`)
   and `pack_b` uses cached 4-block grouped stores (`ldp`/`stp`), eliminating
   16 KiB/32 KiB single-line stride thrashing while keeping strips L2-resident.
   Single-outer deep passes (`16384x1024x4096`, `32768x1024x4096`) keep 2 MiB
   strips (4 MiB strips added +1.1% L2 pressure there; 8 MiB `stnp` strips lost
   +3 to +6%; `MB = 8` lost +1.2% on `16384x1024x4096`).
2. **Wide L2-resident `dyn_ahead` (`AHEAD_WIDE_BLOCKS = 64`).** Wide
   single-pass shapes (`m < n`) with `blocks_a_part <= 64` and `A <= 32 MiB`
   (`3715x5434x627`, `3546x4234x1203`, `3200x4096x2048`, `4096x8192x1024`) stay
   on `gemm_panels_ahead_dyn` so A is packed once instead of per column group,
   beating column-group `tall_ahead` by an additional 1.7 to 2.0% while leaving
   tall `m >= n` shapes (`4096x1024x1024`) untouched.
3. **Parallel column-cut B pack-ahead (`gemm_col_ahead`).** Shallow-wide shapes
   (`m in 17..255`, `n >= 1024`, `B >= 4 MiB`, `parts == 2`) give each engine a
   private two-slot 512 KiB B ring (`COL_AHEAD_STRIP_FLOATS = 131,072`) filled
   in parallel by two helper threads (six threads total, gated on `pcores >= 6`
   and `room >= 4`), with decoupled per-slot readiness (`col_slot_ready[2][2]`,
   `col_pack_cnt[2][2]`). Parameter sweeps over helpers per engine (1, 2, 3) and
   strip size (512 KiB, 1 MiB, 2 MiB) showed 1 helper/engine regressed
   `17x1024x1024` (+15%) and `64x4096x1024` (+14%), while 2 helpers/engine with
   512 KiB strips beat 1 MiB and 2 MiB on 9 of 12 tested shapes with zero
   regressions.

### Measured results (multi-pass tall, large-B, and shallow-wide)

Interleaved against `e265daf`'s Release binary (`main, ours, ours, main` twice,
four readings per side, `bm vs sme.sgemm --size S --sweeps 1`, median ours in
us) and five alternating sweeps (`--sweeps 5`) against Accelerate:

| shape | main (us) | ours (us) | delta vs main | `--sweeps 5` ratio vs Accelerate | CPU, Accelerate / ours (ms) |
|---|---|---|---|---|---|
| 8192x1024x8192 | 43,746.3 | **39,789.8** | -9.0% | **1.000** (1.142 cold) | 118.58 / 119.22 |
| 4096x1024x8192 | 22,652.0 | **20,045.3** | -11.5% | **1.022** (1.022 cold) | 60.61 / 59.61 |
| 16384x1024x4096 | 38,312.5 | 38,317.9 | +0.0% | 0.998 | 114.28 / 114.51 |
| 8192x2048x4096 | 40,307.4 | **38,887.9** | -3.5% | **1.000** (1.174 cold) | 114.87 / 116.43 |
| 8192x2048x8192 | 82,976.2 | **79,746.5** | -3.9% | 0.995 (1-sweep) | 239.75 (ours) |
| 32768x1024x4096 | 76,740.7 | **76,521.8** | -0.3% | 1.004 (1-sweep) | 229.45 (ours) |
| 3715x5434x627 | 7,636.3 | **7,460.8** | -2.3% | 0.945 | 20.88 / 22.08 |
| 3546x4234x1203 | 10,710.0 | **10,146.0** | -5.3% | 0.989 (0.988 cold) | 29.87 / 30.92 |
| 3200x4096x2048 | 16,194.4 | **14,885.5** | -8.1% | **1.052** (1.051 cold) | 45.82 / 44.94 |
| 3200x4096x4096 | 33,494.9 | **30,788.3** | -8.1% | **1.075** | 97.00 / 92.72 |
| 4096x8192x1024 | 20,414.9 | **19,267.5** | -5.6% | **1.063** | 60.34 / 57.97 |
| 4096x4096x4096 | 41,144.4 | **39,597.5** | -3.8% | **1.057** (1.049 cold) | 123.72 / 118.58 |
| 4097x4097x4097 | 43,812.0 | **40,640.8** | -7.2% | **1.073** | 129.07 / 122.36 |
| 8192x4096x2048 | 40,551.7 | **38,611.9** | -4.8% | 0.983 | 112.91 / 114.87 |
| 8192x8192x8192 | 325,670 | **322,150** | -1.1% | **1.018** (1-sweep) | 967.4 (ours) |
| 128x4711x2497 | 1,802.1 | **1,141.9** | -36.6% | 0.969 (0.962 cold) | 3.20 / 5.78 |
| 116x2568x3130 | 1,098.5 | **671.8** | -38.8% | **1.214** (1.174 cold) | 1.41 / 3.56 |
| 131x1865x2128 | 728.6 | **415.4** | -43.0% | **1.113** | 0.81 / 1.29 |
| 70x2272x785 | 158.1 | **107.9** | -31.7% | 0.961 | 0.19 / 0.24 |
| 108x7445x198 | 175.1 | **143.3** | -18.2% | **1.018** | 0.28 / 0.40 |
| 64x4096x1024 | 383.9 | **255.0** | -33.6% | 1.520 (1-sweep) | 1.14 (ours) |
| 128x4096x1024 | 536.1 | **356.4** | -33.5% | **1.499** (1.494 cold) | 1.05 / 1.11 |
| 224x4096x1024 | 764.7 | **593.5** | -22.4% | 1.321 (1-sweep) | 3.44 (ours) |
| 128x1024x8192 | 1,486.8 | **838.5** | -43.6% | **1.368** | 3.17 / 4.41 |

Six-alternation edge checks (`--sweeps 3`) won 6 of 6 at `3104x1024x4100`
(-13.5%), `3104x2048x2052` (-8.3%), `3104x3200x1024` (-4.5%), and
`255x1024x1024` (-9.8%), and held level at the extreme `m = 17` edge
`17x1024x1024` (+0.4%, 0.2 us, max sweep 55.5 vs 56.7 us). Sixteen fresh
unaligned random shapes (Python `random.Random(5757)`, four per new path) won
16 of 16 against `e265daf` by 4.1% to 37.9%: multi-pass tall (`4956x1314x4173`
-11.9%, `3695x1470x5627` -10.5%, `3357x789x7045` -16.9%, `4810x991x5415`
-14.1%, all 1.030 to 1.091x Accelerate), large-B tall (`6199x2966x2071` -5.9%,
`5931x1869x3646` -7.5%, `3538x2744x3732` -7.5%, `4140x3897x1695` -4.6%), wide
L2 (`3128x3818x1261` -5.9%, `3635x6850x1079` -4.9%, `3372x5853x1074` -4.1%,
`3677x5048x988` -5.5%), and shallow-wide (`79x4697x504` -32.1%, `104x5538x3416`
-37.9%, `236x5512x1291` -16.3%, `227x4431x1621` -21.7%). All 27 square, wide,
tall, and guard shapes (`256^3` to `3072^3`, `1024x4096x2048`, `2048x4096x2048`,
`256x1024x4096`, `4096x1024x1024`, `8192x1024x1024`, `32768x1024x1024`,
`16384x2048x2048`, `1024x1024x8256`, `2048x512x2048`, `2080x256x1024`,
`4096x512x1024`, `8x4096x4096`, `4096x4096x17`, `16x1024x1024`, `48x48x1000`,
`900x1100x700`, `1100x900x700`) hold level.

## Unpacked-B thin-m, narrow multi-pass pack-ahead, and huge-C/sub-2G tuning

Re-running the 78-shape Accelerate survey (60 `random.Random(57)` shapes over
`64..8192` capped at 64 Gflop plus 18 fixed shapes) on `701b167` showed 47 of
78 shapes beating Accelerate (60.3%), 10 within 3%, and 21 more than 3% behind,
for 1.660 ms total lost (net -8.026 ms ahead of Accelerate, geomean 1.0552x).
Adding thin-`m` and huge-`C` probes alongside `-DBM_SME_PHASES` profiles
isolated three remaining gaps:

1. **Ultra-thin `m = 17..80` with large `B`**: `23x7109x7126` ran 7.03 ms vs
   Accelerate's 2.45 ms (0.348x, burning 42.7 ms CPU vs 6.6 ms) and
   `40x4045x2253` ran 0.75 ms vs 0.55 ms (0.733x) because `m > 16` entered
   `gemm_col_ahead` / `gemm_rect` and packed the entire B matrix (up to 193 MiB
   of read+write traffic across four helpers) while engines spent up to 5.97 ms
   waiting at the ring barrier for only 1.08 ms of FMOPA.
2. **Narrow-`n` deep-`k` multi-pass `row_shared` (`n < 768`, `k > kc`)**:
   59.5% of all ms lost in the 78-shape survey (0.988 ms), led by
   `1881x558x4418` (0.907x), `1201x401x7326` (0.906x), `1029x280x7953`
   (0.915x), `791x186x7494` (0.876x), and `897x189x5292` (0.905x). Blocked by
   `AHEAD_MIN_COLS = 768`, both engines stopped every pass for 180 to 310 us of
   synchronous `pack_a`, 150 to 400 us of synchronous `pack_b`, and up to 100 us
   of odd-block barrier skew.
3. **Huge-`C` moderate-`k` wide shapes and sub-2 Gflop multi-panel shapes**:
   `4627x7850x805` (0.918x, `C = 145 MiB`, `A = 14.9 MiB`) and `4842x7598x634`
   (0.942x, `C = 147 MiB`, `A = 12.3 MiB`) exceeded `AHEAD_WIDE_BLOCKS = 64`
   (`bap = 73, 76`) and fell into two-group `tall_ahead`, packing A twice and
   evicting 12.6 MiB of B from L2 across ten macro-blocks; `3715x5434x627`
   doubled strips to 14 vertical passes over 81 MiB of C; and sub-2 Gflop
   multi-panel shapes (`768^3`, `896^3`, `960^3`, `900x1100x700`, `1100x900x700`,
   `558x1417x556`, `768x1536x768`) stayed off pack-ahead because doubling strips
   made panels too narrow.

Three changes close these gaps with zero regressions across all guards and
boundary probes:

1. **Unpacked-B thin-`m` streaming kernel (`square_unpacked_block`,
   `thin_unpacked_panel`).** For `m = 17..64` (and wide `m = 65..80` with
   `m < n`), `k > 32`, and `n > 32`, B is read directly in place with zero
   packing over `THIN_UNPACKED_KC = 512`-step k panels (`kc = 512` beat 128 and
   256 across the sweep). `square_unpacked_block` runs 2x2 FMOPA over 32-float
   (128-byte) unpacked B lines with 8-row prefetch on the first row block; when
   `m % 32` is in `1..16`, `thin_unpacked_panel` pairs 64-column strips of 2x2
   blocks with a trailing 16x64 `wide_block` over the same L1/L2-hot B strip so
   partial rows avoid wasted tile work. Packed A is shared across threads when
   `m_pad * k <= 16 MiB` (`THIN_A_MAX_FLOATS`) and falls back to per-thread pass
   buffers above that cap. Thread selection follows a three-tier rule with at
   least three column blocks per thread: all performance cores when `blks >=
   3 * pcores` and `B >= 1 MiB` (`m <= 48`) or `B >= 4 MiB` (`m > 48`), four
   threads for `blks >= 12`, and two threads otherwise (keeping L2-resident
   compute-bound shapes like `80x1280x256` and `80x1280x820` free of 5:1 engine
   contention). For `m = 65..80` where column-cut B pack-ahead already engages
   (`n >= 1024`, `B >= 4 MiB`), shapes below `THIN_COL_AHEAD_MIN_N = 1280`
   (fewer than 20 wide blocks) stay on `col_ahead`, avoiding the 10 to 23%
   four-thread cluster-contention regressions measured at
   `65..80 x 1024..1088 x 1024..2048`.
2. **Parallel-helper narrow-`n` multi-pass pipeline.** `gemm_tall_ahead`
   extends to `n = 128..767` when `k > kc`, `blocks >= 4`, and `flops >= 0.3
   Gflop` (also enabling `split_rows` for wide `m >= 128`, `m < n`,
   `k > KC_DEEP` when `rparts == 2` and either `n <= 352`, where 64-column
   engine strips are narrow or uneven, or `m >= 384` (`tall_mb >= 4`), avoiding
   the 3 to 13% regressions measured at `128..320 x 364..767 x 4100..5803`). Up
   to three
   persistent NEON helpers (`NARROW_A_HELPERS`) split each `NARROW_TALL_MB =
   6`-block A macro-block and subsequent B passes lock-free via 128-byte-padded
   completion counters (`tall_a_cnt`, `tall_b_cnt`). When a narrow pass fits
   one strip (`tstrips == 1`, `<= 4 MiB`), `tall_b_pass` double-buffers B so
   helpers pre-pack pass `t + 1` while engines finish pass `t`, removing the
   synchronous inter-pass stall.
3. **Widened L2 dynamic pack-ahead and sub-2 Gflop threshold.** Raises
   `AHEAD_WIDE_BLOCKS` from 64 to 128 and `MAX_DYN_BLOCKS` from 128 to 256
   (keeping `A <= 32 MiB`), lowers `AHEAD_MIN_FLOPS` from 2.0 to 0.75 Gflop,
   and skips `strips *= 2` below 2.0 Gflop and on huge-`C` moderate-`k` single
   passes (`C >= STREAM_C`, `k <= KCMAX`, `strips >= 4`) so sub-2 Gflop panels
   stay wide and huge-`C` calls walk half as many vertical passes over C.

Variants tested and rejected:

- **Non-temporal C stores (`svstnt1_f32_x2`) on huge-`C` moderate-`k`**: +2.9%
  to +5.5% slower across `4627x7850x805` (+5.3%), `4842x7598x634` (+5.5%),
  `3715x5434x627` (+5.5%), and `4096x8192x1024` (+2.9%); reading rows out of ZA
  before `svstnt1` still costs more than cached `svst1_hor_za32`.
- **4 MiB strips on huge-`C` moderate-`k`**: slower than un-doubled 2 MiB
  strips on `4627x7850x805`, `4842x7598x634`, `3715x5434x627`, and
  `4096x8192x1024` (two 4 MiB B slots plus packed A crowd L2).
- **Single-pass narrow `tall_ahead` (`n < 768`, `k <= kc`)**: regressed
  `2048x512x2048` (+4%), `2080x256x1024` (+6%), and `4096x512x1024` (+8%);
  restricted strictly to multi-pass (`k > kc`).
- **32-column `col_cut` alignment (`align = SQUARE`)**: gained on
  `152x300x4486` (-12%) but regressed `213x341x1424` (+13%) and `900x1100x700`
  (+2%); rejected.
- **Separate constant-128B `memcpy` fast path in `pack_b`**: flat to +1.7%
  slower on `1881x558x4418` and `4096x512x1024`; rejected.

### Measured results (unpacked-B thin-m, narrow multi-pass, huge-C/sub-2G)

Interleaved against `701b167`'s Release binary (`main, ours, ours, main` twice,
four readings per side, `bm vs sme.sgemm --size S --sweeps 1`, median ours in
us) and five alternating sweeps (`--sweeps 5`) against Accelerate on `30d05e6`:

| shape | main (us) | ours (us) | delta vs main | `--sweeps 5` ratio vs Accelerate | CPU, Accelerate / ours (ms) |
|---|---|---|---|---|---|
| 23x7109x7126 | 7,029.8 | **1,659.1** | -76.4% | **1.480** (1.455 cold) | 6.76 / 16.13 |
| 40x4045x2253 | 743.0 | **284.3** | -61.7% | **1.920** (1.788 cold) | 1.08 / 3.04 |
| 17x1024x1024 | 53.7 | **25.1** | -53.3% | **1.568** | 0.04 / 0.16 |
| 17x4096x256 | 53.8 | **23.2** | -57.0% | **2.003** | 0.05 / 0.12 |
| 17x16384x64 | 49.1 | **36.8** | -25.0% | **1.855** (1-sweep) | 0.19 (ours) |
| 32x2048x512 | 50.1 | **23.8** | -52.6% | **1.759** | 0.04 / 0.15 |
| 32x8192x128 | 49.6 | **36.3** | -26.8% | **1.877** (1-sweep) | 0.20 (ours) |
| 70x2272x785 | 107.8 | **82.2** | -23.8% | **1.256** (1-sweep) | 0.48 (ours) |
| 72x138x2055 | 46.5 | **33.0** | -29.0% | **1.073** (1-sweep) | 0.04 (ours) |
| 79x1119x70 | 8.9 | **7.2** | -19.2% | **1.202** (1-sweep) | 0.01 (ours) |
| 1881x558x4418 | 3,266.2 | **2,858.1** | -12.5% | **1.041** (1.029 cold) | 8.63 / 13.45 |
| 1201x401x7326 | 2,619.3 | **2,303.0** | -12.1% | **1.044** (1.044 cold) | 6.83 / 10.82 |
| 1029x280x7953 | 1,801.8 | **1,500.9** | -16.7% | **1.108** | 4.63 / 7.01 |
| 791x186x7494 | 966.1 | **755.0** | -21.9% | **1.129** | 2.29 / 3.57 |
| 897x189x5292 | 728.8 | **602.6** | -17.3% | **1.091** | 1.28 / 2.96 |
| 152x300x4486 | 238.9 | **212.9** | -10.9% | 0.943 | 0.36 / 1.03 |
| 4627x7850x805 | 17,088.7 | **16,659.8** | -2.5% | 0.958 | 47.30 / 48.85 |
| 4842x7598x634 | 13,661.5 | **13,391.6** | -2.0% | 0.973 | 38.42 / 38.80 |
| 3715x5434x627 | 7,461.5 | **7,400.9** | -0.8% | 0.954 | 20.90 / 20.81 |
| 900x1100x700 | 434.8 | **411.5** | -5.4% | 0.952 | 0.77 / 0.82 |
| 1100x900x700 | 423.5 | **409.1** | -3.4% | 0.969 | 0.78 / 0.80 |
| 558x1417x556 | 288.2 | **276.6** | -4.0% | 0.918 | 0.50 / 0.64 |
| 768x768x768 | 261.7 | **260.4** | -0.5% | **1.001** | 0.50 / 0.59 |
| 4096x4096x4096 | 39,566.6 | 40,032.7 | +1.2% | **1.041** | 123.14 / 120.36 |

Re-running the 78-shape `seed=57` survey on `30d05e6` lifted shapes beating
Accelerate from 47/78 (60.3%) to **53/78 (67.9%)** (60 random shapes from
36/60 to **42/60 = 70.0%**), cut `>3%` losers from 21 to **14**, slashed
`row_shared` ms lost by **92.4%** (0.988 to 0.075 ms), improved overall geomean
from 1.0552x to **1.0830x** (random geomean **1.0959x**, median **1.0462x**),
and extended net time ahead of Accelerate from -8.026 ms to **-9.794 ms**.

Six-alternation adversarial boundary probes (`--sweeps 3`) won across every new
threshold edge: `17x640x409` (-42.8%, 6/6), `17x608x432` (-43.6%, 6/6),
`48x1280x256` (-39.5%, 6/6), `48x1024x1024` (-20.4%, 6/6), `64x64x1024`
(-4.7%, 6/6), `64x1280x256` (-30.0%, 6/6), `64x1024x1024` (-19.1%, 6/6),
`80x81x1024` (-19.8%, 6/6), `80x1280x256` (-37.4%, 6/6), `80x1280x820` (-2.9%,
6/6), `80x1600x820` (-30.5%, 6/6), `80x2048x820` (-22.7%, 6/6), `256x128x4600`
(-2.5%, 5/6), `128x300x4100` (-20.1%, 6/6), `1500x767x4100` (-11.5%, 6/6),
`768x768x704` (-0.3%, 4/6), `256x2048x730` (-7.3%, 6/6), `256x1024x1450`
(-8.6%, 6/6), `4128x4160x512` (-3.2%, 6/6), and `4096x4128x1024` (-0.5%, 6/6).
Sixteen fresh unaligned random shapes (`random.Random(6060)`, four per new path)
won 16 of 16 (64 of 64 alternations) against `701b167`: unpacked-B thin-`m`
(`66x199x243` -24.9%, `60x2229x2689` -9.1%, `23x1750x1907` -41.5%, `76x226x438`
-30.1%, all 1.04 to 1.54x Accelerate), narrow multi-pass (`904x177x6572`
-20.7%, `313x304x5820` -3.7%, `149x229x8323` -2.1%, `558x210x4941` -9.5%),
sub-2 Gflop (`568x1272x668` -2.5%, `824x1190x459` -5.2%, `716x1688x625` -4.8%,
`818x1003x814` -4.5%), and huge-`C` wide (`4748x7523x753` -2.5%, `4314x6741x514`
-2.9% at 1.009x Accelerate, `4272x4961x732` -3.7%, `5121x5895x516` -2.3%, all
with 8 to 10% less CPU). All core squares and guards (`256^3` to `4097^3`,
`1024x4096x2048`, `8192x1024x1024`, `8192x1024x8192`, `128x4096x1024`,
`128x1024x8192`, `2048x512x2048`, `2080x256x1024`, `4096x512x1024`,
`8x4096x4096`, `4096x4096x17`, `16x1024x1024`) hold level, while reached guards
improve (`64x1024x1024` -17.1%, `64x4096x1024` -27.7% at 2.24x Accelerate,
`48x48x1000` -37.1% at 1.03x Accelerate, `768^3` -0.5%, `896^3` -1.8%, `960^3`
-1.8%, `768x1536x768` -3.1%).

## Int8 outer-product GEMM (`SMOPA`) vs Apple GPU `MPSMatrixMultiplication`

M4 Pro reports `hw.optional.arm.SME_I8I32 = 1`, enabling the signed 4-way
widening outer-product instruction `smopa za<t>.s, p0/m, p0/m, z<a>.b, z<b>.b`
(`svmopa_za32_s8_m`). Each instruction consumes 64 bytes (`16 x 4` signed
`int8_t` k-quads) from `A` and `B` and accumulates `16 x 16 x 4 = 1,024` exact
multiply-adds (`2,048` integer OPs) into a `16 x 16` `int32_t` ZA tile.

### Measured `SMOPA` hardware ceiling and packing rates

Measured on M4 Pro (Mac16,7, 10 P + 4 E cores, macOS 27.2) with a warmed P-core
clock of 4.504 GHz (`cntfrq = 1 GHz`), verified bit-for-bit on full signed
`[-128, 127]` inputs (`-128 * -128 = +16384`, 0 mismatches):

| measurement | threads | TOPS (per thread) | ns / 4-SMOPA | cyc / 4-SMOPA | cyc / SMOPA |
|---|---:|---:|---:|---:|---:|
| load-free, 1 tile | 1 | 2.007 (2.007) | 4.0811 | 18.383 | 4.596 |
| load-free, 2 tiles | 1 | **4.017** (4.017) | 2.0395 | 9.187 | 2.297 |
| load-free, 4 tiles | 1 | 4.013 (4.013) | 2.0415 | 9.196 | 2.299 |
| load-free, 4 tiles | 2 | **8.021** (4.010) | 2.0427 | 9.201 | 2.300 |
| load-free, 4 tiles | 4 | 2.640 (0.660) | 12.4105 | 55.903 | 13.976 |
| packed 128 KiB (`k=4096`), no-load | 1 | 3.878 (3.878) | 2.1124 | 9.515 | 2.379 |
| packed 128 KiB (`k=4096`), `turns2` / `pair` / `x2` / `turns4` | 1 | 3.878 (3.878) | 2.1124 | 9.515 | 2.379 |
| packed 128 KiB (`k=4096`), wide `1x4` | 1 | **3.868** (3.868) | 2.1177 | 9.539 | 2.385 |
| packed 128 KiB (`k=4096`), `turns2` | 2 | 7.725 (3.863) | 2.1208 | 9.553 | 2.388 |
| packed 256 KiB (`k=8192`, L2), `turns2` | 1 | **3.942** (3.942) | 2.0781 | 9.361 | 2.340 |
| packed 256 KiB (`k=8192`, L2), `turns2` | 2 | **7.868** (3.934) | 2.0824 | 9.380 | 2.345 |

Two hardware properties distinguish `SMOPA` from float32 `FMOPA`:

- **Half the issue rate, 2.05x the arithmetic rate.** `SMOPA` retires one tile
  every 2.30 cycles (4.01 TOPS per engine, 8.02 TOPS across both P-cluster
  engines) instead of 1.19 cycles for `FMOPA`, so two independent tiles already
  saturate issue latency (unlike `FMOPA`, which needs all four).
- **Wide `1x4` runs at 99.7% of peak.** Because four `SMOPA` instructions take
  9.5 cycles rather than 4.8, five vector loads per k-quad (`1 A + 4 B`) fit
  inside the issue window (3.868 vs 3.878 TOPS), whereas float32 `1x4` dropped
  to 0.51x.

Single-thread packing bandwidth on a `4096 x 4096` (`16 MiB`) `int8` matrix:

- **`pack_a` (ZA32 4-tile transpose of packed `int8x4` quads)**: 0.268 ms
  (62.6 GB/s read, **125.1 GB/s** read+write). One 32-bit ZA transpose moves 16
  rows by 64 k-steps (16 k-quads), 4x the k-depth of float32 per tile.
- **`pack_b` (NEON `vzip1q_s8`/`vzip2q_s8` + `vzip1q_s16`/`vzip2q_s16`)**:
  32-column walk takes 0.820 ms (40.9 GB/s read+write); grouping 128 columns
  (one 128-byte cache line per row) cuts that to **0.487 ms** (34.5 GB/s read,
  **68.9 GB/s** read+write, 1.68x faster).

### Kernel architecture (`src/sme_igemm.c`)

`include/baremetal/sme.h` exposes `bm_sme_i8_present`, `bm_sme_igemm` (exact
`int8 x int8 -> int32`), `bm_sme_igemm_f32` (exact `int32` accumulation across
all k-passes with a single final cast to `float32` on store), and
`bm_sme_igemm_default_threads`. `libbaremetal.dylib` stays 100% free of Apple
compute frameworks and `tests/check_streaming.sh` verifies zero SVE
instructions outside streaming mode.

- **Exact multi-pass `int32` accumulation for `float32` output.** Single-pass
  shapes (`k <= kc`) convert ZA `int32` tiles directly to `float32` via
  `svcvt_f32_s32_x` with zero intermediate C scratch. Multi-pass shapes
  accumulate exact `int32` sums in `c_acc` across every pass and cast once on
  the final pass, preventing precision loss when partial sums exceed `2^24` and
  cancel in later passes. Very large multi-pass shapes whose full `int32` C
  buffer would exceed 128 MiB use bounded per-part `int32` strip accumulators.
- **1-byte tuned cache budgets and lock-free pipelines.** Because `int8` is 1
  byte per element, `4096 x 4096` of `A` or `B` is only 16 MiB (fitting one
  P-cluster's 16 MiB L2). `KC_DEEP = 16384` keeps `8192^3` and
  `4096x4096x14336` in a single k-pass with zero C reload or `c_acc`
  allocation. `AHEAD_BLOCKS = 64` routes `4096^3` through lock-free dynamic
  2-slot pack-ahead (`gemm_panels_ahead_dyn`) with an L2-resident working set
  (8 MiB packed A per engine + 2 MiB B strip). Thin-`m` (`17 <= m <= 64`) reads
  `B` unpacked over `THIN_UNPACKED_KC = 1536` (48 KiB B strip inside 64 KiB
  L1D) with `min(pcores, 8)` threads to avoid E-core stragglers. Short-`k`
  (`k <= 64`) packs 16 k-quads in one ZA32 tile, and any `k % 4 != 0` tail
  zero-pads the remaining 1..3 lanes during pack.

### Standalone throughput (`int32` vs `float32` output)

Median of 7 calls (3 at `8192^3`) at default threads (`t=0`):

| shape | `bm_sme_igemm` (`i32`) | TOPS (`i32`) | `bm_sme_igemm_f32` (`f32`) | TOPS (`f32`) |
|---|---:|---:|---:|---:|
| 256x256x256 (`t=1`) | 16.7 us | 2.01 | 21.2 us | 1.58 |
| 512x512x512 | 54.7 us | 4.91 | 59.1 us | 4.54 |
| 768x768x768 | 134.0 us | 6.76 | 148.0 us | 6.12 |
| 1024x1024x1024 | 328.2 us | 6.54 | 322.8 us | 6.65 |
| 1536x1536x1536 | 982.6 us | 7.38 | 1,031.4 us | 7.03 |
| 2048x2048x2048 | 2,332.3 us | 7.37 | 2,337.8 us | 7.35 |
| 3072x3072x3072 | 7,924.0 us | 7.32 | 7,946.6 us | 7.30 |
| 4096x4096x4096 | 18,473.4 us | 7.44 | 18,551.7 us | 7.41 |
| 4097x4097x4097 | 18,903.5 us | 7.28 | 18,996.0 us | 7.24 |
| 8192x8192x8192 | 144,105.8 us | 7.63 | 144,567.4 us | 7.61 |
| 1x4096x4096 | 127.1 us | 0.26 (132 GB/s) | 126.2 us | 0.27 (133 GB/s) |
| 16x4096x4096 | 135.5 us | 3.96 | 136.8 us | 3.93 |
| 32x4096x4096 | 250.8 us | 4.28 | 264.1 us | 4.07 |
| 64x4096x4096 | 426.2 us | 5.04 | 434.6 us | 4.94 |
| 128x4096x4096 | 813.9 us | 5.28 | 816.4 us | 5.26 |
| 256x4096x4096 | 1,335.1 us | 6.43 | 1,346.8 us | 6.38 |
| 512x4096x4096 | 2,467.8 us | 6.96 | 2,484.7 us | 6.91 |
| 1024x4096x2048 | 2,494.3 us | 6.89 | 2,531.8 us | 6.79 |
| 4096x14336x4096 | 64,790.4 us | 7.42 | 65,227.4 us | 7.37 |
| 4096x4096x14336 | 63,397.8 us | 7.59 | 63,374.8 us | 7.59 |
| 8192x1024x8192 | 17,855.0 us | 7.70 | 17,787.8 us | **7.73** |

### Head-to-head: `bm vs sme.igemm` vs Apple GPU `MPSMatrixMultiplication`

On macOS 27.2, `MPSGraph` rejects `MPSDataTypeInt8`, Accelerate `BNNSMatMul`
returns `-1` for `BNNSDataTypeInt8`, and `MPSMatrixMultiplication` asserts on
`MPSDataTypeInt32` output (`Only outputs of MPSDataTypeFloat16 and
MPSDataTypeFloat32 are supported for this input type`). `bm vs sme.igemm`
therefore races `bm_sme_igemm_f32` against Apple's 20-core G16 GPU
`MPSMatrixMultiplication` (`MPSDataTypeInt8 -> MPSDataTypeFloat32`, with padded
`rowBytes` from `[MPSMatrixDescriptor rowBytesForColumns:dataType:]`), trialing
both `waitUntilCompleted` (`mps.i8.wait`) and `MTLSharedEvent` spin
(`mps.i8.event`) and keeping Apple's fastest. Inputs are deterministic signed
integers in `[-16, 15]`, so every output entry up to `K = 16384` is exact in
`float32` and checked bit-for-bit (256 sampled entries on every shape, plus all
4,194,304 elements at `2048^3` with `exact_mismatches=0`).

Five alternating sweeps (`bm vs sme.igemm --reps 12 --sweeps 5 --cold`).
Because short single-buffered GPU dispatches can remain in the GPU's low-clock
P1 state until warmed, `256^3`, `512^3`, and `1024^3` below report their
P15-warmed 5-sweep values (cold-GPU P1 wall ratios were 15.84x, 6.26x, and
3.48x). Both caller-side end-to-end wall time and MPS GPU-only timestamp time
(`GPUEndTime - GPUStartTime`, median across sweeps) are shown:

| shape | MPS wall (us) | MPS GPU-only (us) | ours (us) | ours TOPS | wall ratio (sweep range) | GPU-only ratio | cold ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256x256x256 (P15) | 119.3 | 41.6 | 16.8 | 2.00 | **7.084x** (6.688-15.204) | **2.473x** | 6.717x |
| 512x512x512 (P15) | 233.5 | 156.9 | 59.5 | 4.51 | **3.926x** (3.869-8.260) | **2.636x** | 3.689x |
| 1024x1024x1024 (P15) | 1,119.3 | 1,032.2 | 328.1 | 6.54 | **3.411x** (3.372-3.468) | **3.149x** | 3.439x |
| 2048x2048x2048 | 8,039.4 | 7,920.6 | 2,302.1 | 7.46 | **3.492x** (3.370-3.511) | **3.445x** | 3.489x |
| 4096x4096x4096 | 62,579.6 | 62,436.1 | 18,514.6 | 7.42 | **3.380x** (3.287-3.386) | **3.374x** | 3.380x |
| 4097x4097x4097 | 76,547.8 | 76,554.2 | 18,852.1 | 7.30 | **4.060x** (4.047-4.070) | **4.061x** | 4.057x |
| 8192x8192x8192 | 497,806.6 | 497,619.8 | 143,916.3 | 7.64 | **3.459x** (3.436-3.460) | **3.457x** | 3.458x |
| 1x4096x4096 | 16,390.4 | 15,413.2 | 130.8 | 0.26 | **125.297x** (117.928-144.250) | **118.259x** | 93.556x |
| 16x4096x4096 | 701.9 | 572.6 | 133.0 | 4.04 | **5.276x** (4.377-5.774) | **4.298x** | 4.206x |
| 128x4096x4096 | 2,260.3 | 2,165.8 | 776.7 | 5.53 | **2.910x** (2.876-2.986) | **2.789x** | 1.797x |
| 512x4096x4096 | 8,196.6 | 8,092.9 | 2,417.5 | 7.11 | **3.390x** (3.387-3.398) | **3.347x** | 1.787x |
| 4096x14336x4096 | 218,094.5 | 217,871.9 | 64,998.9 | 7.40 | **3.355x** (3.353-3.357) | **3.352x** | 3.125x |
| 4096x4096x14336 | 218,345.4 | 218,131.5 | 63,098.8 | 7.62 | **3.460x** (3.447-3.482) | **3.461x** | 3.463x |
| 1024x4096x2048 | 8,039.9 | 7,931.1 | 2,453.8 | 7.00 | **3.277x** (3.265-3.290) | **3.233x** | 3.276x |
| 8192x1024x8192 | 62,666.3 | 62,529.3 | 17,677.6 | **7.77** | **3.545x** (3.543-3.547) | **3.537x** | 3.538x |

On the 20-core G16 GPU, `MPSMatrixMultiplication` Int8 plateaus at **2.21
TOPS** (dropping to **1.80 TOPS** at `4097^3`), while CPU SME2 sustains
**7.41 to 7.77 TOPS** (up to **98.8%** of the 2-thread packed-loop ceiling) —
**3.35x to 4.06x** faster than MPS even on GPU-only timestamps across every
large square and LLM projection, and **118x to 125x** faster on `1x4096x4096`.

A 40-shape seeded random survey (`random.Random(63)`, `m, n, k` log-uniform in
`32..4096`, `2*m*n*k <= 128 Gop`, P15-warmed) passed bit-for-bit exactness on
**40/40** shapes and won **40/40** on both metrics:

- **vs MPS caller wall**: 40/40 wins, geomean **28.581x**, median **23.627x**,
  min **4.074x** (`622x2882x217`), max **293.831x** (`85x96x3497`), aggregate
  100.86 ms vs 8.44 ms (**11.949x**).
- **vs MPS GPU-only**: 40/40 wins, geomean **26.336x**, median **25.355x**,
  min **2.969x** (`250x3343x46`), max **289.434x** (`85x96x3497`), aggregate
  102.33 ms vs 8.44 ms (**12.124x**).
