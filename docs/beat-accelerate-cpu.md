# Beating Accelerate on CPU streams

`docs/apple-gap-map.md` found Accelerate's `vDSP_vadd`, `cblas_sdot` and
`cblas_saxpy` streaming 105, 142 and 164 GB/s at 64M elements, on about one
core, while ten threads of `bm mem` reach 229 GB/s on this M4 Pro, and its
skinny `cblas_sgemm` shapes running bandwidth-bound on about one thread.
`include/baremetal/linalg.h` holds our versions, and `bm vs` times them
against Accelerate on the same inputs in the same run.

## How ours works

**Threads.** A call that moves at least the parallel threshold of bytes is
split across one thread per performance core (`hw.perflevel0.logicalcpu`,
10 here): the calling thread and nine pool threads started on first use at
`QOS_CLASS_USER_INTERACTIVE`. QoS is a scheduling hint that favours the P
cores, not pinning: under load a helper can still be descheduled or land on
an E core, and the 1M rows below show what that costs. No thread is made per
call. After a call the pool threads spin on the job word for
50 µs (`BM_LINALG_SPIN_NS`), so a call in a loop finds them awake, then sleep
on a condition variable, so an idle process burns nothing. The call after a
pause pays the wake-up.

**Split.** A call is cut into chunks on 128-byte boundaries, so no output
cache line has two writers. Each chunk has a flag that a thread raises to the
call's generation to claim it. Thread i first claims its own run of
consecutive chunks, so a call repeated on the same in-cache arrays keeps each
slice in the same core's L1, then claims any chunk nobody has started, from
the end back. A thread that wakes late therefore costs a chunk, not a share:
the caller and the threads already running take its work. Stream calls past
4 MiB per thread are cut into up to four chunks per thread. A call that finds
the pool busy with another caller runs the same chunks on its own thread in
order, so `bm_sdot`, which sums one partial per chunk in chunk order, returns
the same float either way.

**NEON loops.** `bm_vadd` loads 64 bytes of each input as two `ldp` of two
registers, adds and stores 64 bytes with two `stp`; `bm_saxpy` does the same with `fmla`,
so every element is `fmaf(a, x[i], y[i])`, one rounding; `bm_sdot` keeps
eight independent `fmla` accumulators, 32 elements an iteration, and adds
them at the end. Tails run four and then one element at a time with the same
rounding. `bm_vadd` and `bm_saxpy` are bit-exact against a scalar loop, and
`bm_sdot` stays inside the worst-case bound `n * u * sum |x y|` that
`bm apple` checks Accelerate against. The inputs `bm apple` and `bm vs` use
are multiples of 1/1024 and `a` is 0.5, so every product is exact and a
fused and a twice-rounded saxpy give the same bits; `tests/test_linalg.c`
therefore also runs saxpy with `a` = 0.7 and inputs that use every mantissa
bit, where about one element in five differs between the two roundings, and
requires `fmaf` on every element.

**Skinny sgemm.** `bm_sgemm_skinny` takes row-major `C = A * B` when one of
M, N, K is at most 32, and returns `BM_ERR_UNSUPPORTED` for anything else,
leaving larger products to a blocked GEMM. It picks the loop that reads the
large operand once:

| small | loop | threads split |
|---|---|---|
| K | a 4-row by 16-column tile of C in 16 registers across all of K; one load of four packed A values feeds 16 `fmla` by element | rows of C |
| N | each entry a dot product of a row of A with a row of B transposed (packed once, N×K floats), two accumulators per entry | rows of A |
| M | B streamed in blocks of eight rows; each 4-column vector of B feeds four rows of C through `fmla` by element from A transposed | columns of B and C |

Each entry of C is a float32 chain of K fused multiply-adds, inside the same
bound `bm apple` checks `cblas_sgemm` against.

## Running it

`bm vs <case>... | all [--size s]... [--reps n] [--sweeps r] [--cold]
[--json-out f]`. Each case fills one set of inputs and gives each side its
own copy of them and its own outputs. It runs ours once and checks it with
the checks `bm apple` uses (bit for bit for vadd, fused or twice-rounded
`a * x + y` for saxpy, the worst-case summation bound for sdot and for 256
sampled entries of a product). Then it checks and times, briefly, every
public Accelerate call that computes the case and keeps the fastest as the
base, and prints which one and every candidate's time (`trials=`):

| case | candidates |
|---|---|
| vadd | `vDSP_vadd`, `vDSP_vsma` with a scale of 1 |
| sdot | `cblas_sdot`, `vDSP_dotpr` |
| saxpy | `cblas_saxpy`, `catlas_saxpby` with beta 1 |
| sgemm.skinny | `cblas_sgemm`, `vDSP_mmul`; for N = 1 `cblas_sgemv`, for M = 1 `cblas_sgemv` on B transposed, for K = 1 `vDSP_vclr` then `cblas_sger` |

The legacy `cblas.h` and ILP64 entry points, the column-major formulation of
the same product and `BLASSetThreading` all measured within noise of these,
so they are not candidates. A failed check on either side fails the run.

The two sides alternate in blocks. A hot block first runs untimed calls of
one side in 1 ms windows until the median sample time of three windows in a
row agrees within 2%, for at least 10 ms and at most 200 ms, so its own
arrays are back in cache, its core's clock has settled and, for ours, the
pool is awake. Then it takes timed samples covering at least 2 ms, and the
other side's block takes as many. The base goes first in even turns and ours
in odd ones. Each result line prints the warm-up time per side (`warm_ms`)
and how many blocks hit the 200 ms cap before settling (`unsettled`).

Two earlier versions leaned toward ours at in-cache sizes. Alternating single
samples on shared inputs left the arrays spread over both P clusters' caches
after each of our ten-way calls, which slowed Accelerate's next call at
65,536 elements by 26 to 44% while ours slowed by 4 to 11%. Blocks with only
1 ms of warm-up still timed Accelerate 20 to 28% slower at 65,536 than the
same call timed alone in the same process (`trials=`) or in its own process;
at 1M and up they agreed within 5%. The cause was not isolated; Accelerate's
core coming back from our ten-thread block (clock or streaming state) is the
likely one (inferred).

With the settling warm-up, one run (2026-12-09 10:19:31 UTC, three sweeps
hot, load 2.2 to 4.2) put Accelerate's alternated median beside its trial in
the same process (the fastest candidate, per sweep) and beside the same call
in its own process with 150 ms of warm-up (`vh time`, 3001 samples):

| case | size | alternated, per sweep | trial, per sweep | alone |
|---|---|---|---|---|
| vadd | 65,536 | 1625, 1667, 1708 ns | 3584, 1750, 1708 ns | 3125 ns (`vDSP_vadd`), 2500 ns (`vDSP_vsma`) |
| sdot | 65,536 | 667, 667, 667 ns | 667, 834, 667 ns | 917 ns |
| saxpy | 65,536 | 1208, 1250, 1209 ns | 1209, 1250, 1208 ns | 1375 ns (`cblas_saxpy`), 1333 ns (`catlas_saxpby`) |
| vadd | 1M | 29.7, 28.8, 28.7 µs | 29.8, 29.9, 29.6 µs | 26.9 µs (`vDSP_vadd`), 27.6 µs (`vDSP_vsma`) |
| sdot | 1M | 9.46, 9.52, 9.54 µs | 9.50, 9.52, 9.54 µs | 9.50 µs |
| saxpy | 1M | 20.6, 20.6, 20.6 µs | 20.3, 20.0, 19.6 µs | 19.6 µs (`cblas_saxpy`), 20.2 µs (`catlas_saxpby`) |

Alternated now matches the trial within 5% in every sweep except two
trials that ran slow themselves (vadd 3584 ns and sdot 834 ns at 65,536). At
65,536 Accelerate inside `bm vs` is as fast as or faster than alone; at 1M
it matches alone within 5% except vadd, which reads 7 to 10% slower than
`vDSP_vadd` alone while matching its own trial.

A hot sample times back-to-back calls covering about 65,536 elements or 4M
flops. `--cold` adds a second run per size in which a sample is one call
after 100 µs asleep, twice the pool's spin, so our threads have gone back to
sleep and every call pays the wake-up; one call is a few counter steps at
small sizes, so cold times under 1 µs are coarse. Every run also reports each
side's process CPU time per timed call (`getrusage`, every thread), and in a
cold run that includes the 50 µs our nine threads spin after each call and
the caller's sleep and wake-up, a few µs on both sides.

A result keeps our samples as its own and Accelerate's in its `details`
object (`base_samples_ns`, `base_summary_ns`, the CPU times), with the call,
the ratio, both rates and both fractions of 229 GB/s as parameters, and the
clocks object of the run. The closing table has one row per case and size:
hot medians and ratio, the per-sweep range of the ratio, cold medians and
ratio, and the CPU time per call of each side hot and cold. A case for another
device adds one line to the table in `tools/bm/cmd_vs.c` with its own prepare
function.

## The threshold

The threshold is the size at which splitting starts to win, measured, not
guessed. The `split.*` cases of `bm vs` time each routine on the calling
thread alone against the same call split across ten threads at every size.
The table below (five sweeps, pooled) predates block alternation: it was
taken when `bm vs` alternated the two sides per sample, and was not
re-measured with blocks.

| elements | vadd bytes | 1 thread | split | ratio | sdot 1 thread | split | ratio | saxpy 1 thread | split | ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| 16,384 | 196 KB | 886 ns | 1552 ns | 0.571 | 771 ns | 1761 ns | 0.438 | 844 ns | 1510 ns | 0.559 |
| 32,768 | 393 KB | 2467 ns | 1667 ns | 1.480 | 2313 ns | 1759 ns | 1.315 | 2833 ns | 1655 ns | 1.712 |
| 65,536 | 786 KB | 4851 ns | 1792 ns | 2.707 | 4500 ns | 1875 ns | 2.400 | 5584 ns | 1917 ns | 2.913 |
| 1,048,576 | 12.6 MB | 79.9 µs | 28.6 µs | 2.791 | 75.0 µs | 23.4 µs | 3.209 | 90.3 µs | 26.9 µs | 3.351 |
| 4,194,304 | 50.3 MB | 369 µs | 145 µs | 2.540 | 298 µs | 116 µs | 2.568 | 355 µs | 145 µs | 2.454 |

All three cross between 16,384 and 32,768 elements: 131 to 196 KB still
favour one thread, 262 to 393 KB favour the split. `BM_LINALG_PARALLEL_BYTES`
is therefore 256 KiB, counting every byte a call reads and writes (12 per
element for vadd and saxpy, 8 for sdot). The split's floor is about 1.5 to
1.8 µs: the cost of releasing nine spinning threads, running a chunk and
seeing every chunk done, even when the arrays are in the cores' L1. The first
measurement run used a 2 MiB guess, which left 65,536-element calls on one
thread at a third of Accelerate's speed.

## The table

One run of `bm vs vadd sdot saxpy sgemm.skinny --sweeps 5 --cold`,
2026-12-09 10:19:54 to 10:24:25 UTC, with no other benchmark running and the
1-minute load average at 3.97 to 6.78. Each size ran five times over, hot and
cold, with the settling warm-up described above; every output was checked
before timing, and every check passed. Times are per call, the median of all
five sweeps' samples pooled; ratio is Accelerate's fastest call over ours, so
above 1 means ours is faster; "sweeps" is the lowest and highest per-sweep
hot ratio; the call column lists every call that was fastest in some sweep
(they tie within 1 to 3%); CPU is the process's CPU time per timed call,
every thread. Cold times under 1 µs are a few 41.7 ns counter steps, and cold
CPU includes the caller's sleep and wake-up, about 3 to 4 µs on both sides.
Of the 240 results, 236 settled every warm-up; 4 had one block each hit the
200 ms cap.

| case | size | Apple's call | Apple hot | ours hot | ratio | sweeps | Apple cold | ours cold | cold ratio | Apple CPU/call | ours CPU/call | Apple CPU cold | ours CPU cold | load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vadd | 16 | `vDSP_vsma` | 3.5 ns | 3.0 ns | 1.16 | 1.037–1.166 | 42.0 ns | 42.0 ns | 1.00 | 3.3 ns | 3.0 ns | 3.58 µs | 3.47 µs | 3.97–5.92 |
| vadd | 1024 | `vDSP_vadd,vDSP_vsma` | 48.8 ns | 49.5 ns | 0.99 | 0.975–0.987 | 167.0 ns | 166.0 ns | 1.01 | 49.4 ns | 50.0 ns | 4.30 µs | 4.24 µs | 3.97–5.92 |
| vadd | 65536 | `vDSP_vadd,vDSP_vsma` | 1.67 µs | 1.83 µs | 0.91 | 0.724–0.909 | 2.25 µs | 11.6 µs | 0.19 | 1.72 µs | 13.7 µs | 6.24 µs | 539.6 µs | 3.97–5.92 |
| vadd | 1048576 | `vDSP_vsma,vDSP_vadd` | 25.6 µs | 16.9 µs | **1.52** | 1.173–1.537 | 32.1 µs | 33.9 µs | 0.95 | 26.2 µs | 103.9 µs | 42.0 µs | 665.5 µs | 3.97–6.30 |
| vadd | 16777216 | `vDSP_vsma,vDSP_vadd` | 1.859 ms | 899.9 µs | **2.07** | 2.045–2.116 | 1.847 ms | 894.1 µs | 2.06 | 1.908 ms | 7.766 ms | 1.899 ms | 8.523 ms | 4.61–6.30 |
| vadd | 67108864 | `vDSP_vadd,vDSP_vsma` | 7.465 ms | 3.624 ms | **2.06** | 2.001–2.096 | 7.272 ms | 3.550 ms | 2.05 | 7.656 ms | 32.923 ms | 7.474 ms | 34.798 ms | 4.77–6.27 |
| sdot | 16 | `vDSP_dotpr` | 3.0 ns | 4.5 ns | 0.67 | 0.667–0.674 | 42.0 ns | 42.0 ns | 1.00 | 3.0 ns | 4.4 ns | 4.01 µs | 3.66 µs | 4.77–6.27 |
| sdot | 1024 | `vDSP_dotpr` | 44.9 ns | 44.9 ns | 1.00 | 0.986–1.000 | 125.0 ns | 125.0 ns | 1.00 | 45.6 ns | 45.7 ns | 4.41 µs | 4.16 µs | 4.79–5.97 |
| sdot | 65536 | `cblas_sdot` | 667.0 ns | 1.79 µs | 0.37 | 0.372–0.372 | 958.0 ns | 10.2 µs | 0.09 | 695.7 ns | 6.50 µs | 4.73 µs | 530.2 µs | 4.79–5.97 |
| sdot | 1048576 | `cblas_sdot` | 9.50 µs | 8.88 µs | 1.07 | 1.065–1.080 | 10.2 µs | 26.2 µs | 0.39 | 9.63 µs | 56.9 µs | 15.1 µs | 621.3 µs | 4.79–6.19 |
| sdot | 16777216 | `cblas_sdot` | 880.7 µs | 536.6 µs | **1.64** | 1.600–1.667 | 875.5 µs | 566.8 µs | 1.54 | 887.8 µs | 4.252 ms | 898.3 µs | 5.950 ms | 4.79–6.37 |
| sdot | 67108864 | `cblas_sdot` | 3.537 ms | 2.236 ms | **1.58** | 1.549–1.586 | 3.539 ms | 2.254 ms | 1.57 | 3.561 ms | 19.707 ms | 3.603 ms | 22.588 ms | 4.57–6.37 |
| saxpy | 16 | `catlas_saxpby,cblas_saxpy` | 3.8 ns | 3.2 ns | 1.17 | 1.151–1.171 | 83.0 ns | 42.0 ns | 1.98 | 3.9 ns | 3.3 ns | 4.29 µs | 4.63 µs | 4.36–6.50 |
| saxpy | 1024 | `cblas_saxpy,catlas_saxpby` | 28.0 ns | 49.5 ns | 0.57 | 0.553–0.568 | 83.0 ns | 125.0 ns | 0.66 | 28.4 ns | 50.0 ns | 3.78 µs | 3.53 µs | 4.36–6.50 |
| saxpy | 65536 | `cblas_saxpy` | 1.21 µs | 1.79 µs | 0.68 | 0.556–0.675 | 1.62 µs | 10.1 µs | 0.16 | 1.27 µs | 13.2 µs | 5.84 µs | 528.0 µs | 4.36–6.50 |
| saxpy | 1048576 | `cblas_saxpy,catlas_saxpby` | 20.6 µs | 11.0 µs | **1.87** | 1.038–2.110 | 23.4 µs | 30.6 µs | 0.77 | 21.2 µs | 95.9 µs | 28.1 µs | 637.4 µs | 4.36–6.78 |
| saxpy | 16777216 | `catlas_saxpby` | 1.221 ms | 827.1 µs | **1.48** | 1.465–1.498 | 1.215 ms | 840.7 µs | 1.45 | 1.249 ms | 7.219 ms | 1.246 ms | 8.335 ms | 4.36–6.78 |
| saxpy | 67108864 | `catlas_saxpby,cblas_saxpy` | 4.904 ms | 3.435 ms | **1.43** | 1.420–1.449 | 4.914 ms | 3.435 ms | 1.43 | 5.026 ms | 32.063 ms | 4.988 ms | 34.297 ms | 4.41–6.78 |
| sgemm.skinny | 4096x3x4096 | `cblas_sgemm,vDSP_mmul` | 1.662 ms | 236.7 µs | **7.02** | 3.971–7.273 | 1.661 ms | 281.4 µs | 5.90 | 1.695 ms | 1.933 ms | 1.697 ms | 3.023 ms | 4.58–6.39 |
| sgemm.skinny | 8x4096x4096 | `vDSP_mmul` | 1.411 ms | 888.8 µs | **1.59** | 1.155–1.633 | 1.412 ms | 811.7 µs | 1.74 | 2.839 ms | 7.821 ms | 2.832 ms | 7.778 ms | 4.37–6.34 |
| sgemm.skinny | 4096x4096x17 | `vDSP_mmul,cblas_sgemm` | 1.089 ms | 762.8 µs | **1.43** | 1.360–1.507 | 1.113 ms | 775.9 µs | 1.43 | 2.148 ms | 7.731 ms | 2.201 ms | 8.028 ms | 4.37–6.34 |
| sgemm.skinny | 4096x1x4096 | `cblas_sgemv,vDSP_mmul,cblas_sgemm` | 326.1 µs | 210.4 µs | **1.55** | 1.336–1.565 | 330.0 µs | 260.1 µs | 1.27 | 622.8 µs | 1.896 ms | 626.3 µs | 2.875 ms | 4.37–6.00 |
| sgemm.skinny | 4096x4096x1 | `vDSP_vclr+cblas_sger` | 691.0 µs | 286.4 µs | **2.41** | 1.247–2.421 | 738.2 µs | 321.6 µs | 2.29 | 1.232 ms | 2.545 ms | 1.288 ms | 3.408 ms | 4.82–6.00 |
| sgemm.skinny | 16x1024x1024 | `cblas_sgemm,vDSP_mmul` | 28.5 µs | 92.9 µs | 0.31 | 0.252–0.314 | 27.6 µs | 78.9 µs | 0.35 | 28.0 µs | 924.0 µs | 31.8 µs | 976.5 µs | 4.82–5.92 |

At 16M and 64M elements all three streams beat Accelerate's fastest call by
1.43 to 2.07 times hot and 1.43 to 2.07 cold, with ours at 0.97 to 1.09 of
229 GB/s. The skinny shapes win by 1.43 to 7.02 times except 16x1024x1024,
which loses at 0.31. `vDSP_vclr` followed by `cblas_sger` is Accelerate's
fastest way to 4096x4096x1 (0.69 ms against about 1.8 ms for `cblas_sgemm`),
which brings that ratio from about 6 to 2.41. At 1024 and 65,536 elements
ours ties or loses on every routine: vadd 0.99 and 0.91, sdot 1.00 and 0.37,
saxpy 0.57 and 0.68, and sdot loses at 16 to `vDSP_dotpr` (0.67). Cold, every
routine loses at 65,536 by 5 to 11 times, because each call pays the wake-up
of nine threads that the hot loop never sees.

## Load and the crossover

Below 4 MiB per thread a call is cut into one chunk per thread, so a helper
that is descheduled, or running on an E core, sets the call's time. The same
1M rows with the load average at 1.0 to 2.7, at the start of the hold:

| case | size | Apple's call | Apple hot | ours hot | ratio | sweeps | Apple cold | ours cold | cold ratio | Apple CPU/call | ours CPU/call | Apple CPU cold | ours CPU cold | load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vadd | 1048576 | `vDSP_vsma,vDSP_vadd` | 25.8 µs | 17.5 µs | **1.47** | 1.440–1.478 | 33.4 µs | 30.4 µs | 1.10 | 26.7 µs | 39.4 µs | 37.3 µs | 670.6 µs | 0.98–2.10 |
| sdot | 1048576 | `cblas_sdot` | 9.27 µs | 8.83 µs | 1.05 | 1.049–1.049 | 12.5 µs | 28.3 µs | 0.44 | 9.97 µs | 23.0 µs | 17.9 µs | 635.1 µs | 1.06–2.73 |
| saxpy | 1048576 | `cblas_saxpy,catlas_saxpby` | 23.2 µs | 11.0 µs | **2.11** | 2.076–2.124 | 23.5 µs | 30.4 µs | 0.78 | 24.1 µs | 33.5 µs | 27.7 µs | 653.7 µs | 1.06–2.73 |

The low-load rows above are from an earlier run, 2026-12-09 06:23 UTC,
whose blocks warmed for only 1 ms; at 1M that warm-up matched Accelerate
timed alone within 5%. Against the table's 1M rows at a load of 4.0 to 6.8:
vadd 1.52 (one sweep at 1.17), sdot 1.07, saxpy 1.87 (one sweep at 1.04). Idle P cores move sdot
at 1M from a loss to a tie, and the other two keep winning. One sweep each,
hot and cold, of the sizes between, at a load of 5.8 to 6.7:

| case | size | Apple's call | Apple hot | ours hot | ratio | sweeps | Apple cold | ours cold | cold ratio | Apple CPU/call | ours CPU/call | Apple CPU cold | ours CPU cold | load |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vadd | 262144 | `vDSP_vadd` | 6.62 µs | 5.08 µs | **1.30** | – | 8.50 µs | 15.5 µs | 0.55 | 7.17 µs | 5.72 µs | 12.0 µs | 560.6 µs | 5.81–5.96 |
| vadd | 2097152 | `vDSP_vadd` | 113.8 µs | 34.1 µs | **3.34** | – | 120.3 µs | 64.4 µs | 1.87 | 115.8 µs | 62.8 µs | 148.3 µs | 884.2 µs | 5.81–5.81 |
| vadd | 4194304 | `vDSP_vsma` | 368.1 µs | 101.2 µs | **3.64** | – | 370.0 µs | 138.9 µs | 2.67 | 370.9 µs | 141.2 µs | 381.4 µs | 1.664 ms | 5.81–6.22 |
| vadd | 8388608 | `vDSP_vsma` | 867.4 µs | 396.1 µs | **2.19** | – | 875.7 µs | 425.0 µs | 2.06 | 872.9 µs | 719.2 µs | 897.4 µs | 4.569 ms | 6.22–6.22 |
| sdot | 262144 | `cblas_sdot` | 2.46 µs | 3.46 µs | 0.71 | – | 3.00 µs | 14.3 µs | 0.21 | 2.98 µs | 5.38 µs | 6.40 µs | 566.7 µs | 6.22–6.22 |
| sdot | 2097152 | `cblas_sdot` | 73.3 µs | 16.2 µs | **4.53** | – | 66.8 µs | 38.7 µs | 1.72 | 72.9 µs | 24.9 µs | 73.6 µs | 742.3 µs | 6.22–6.52 |
| sdot | 4194304 | `cblas_sdot` | 216.8 µs | 65.0 µs | **3.33** | – | 220.5 µs | 105.2 µs | 2.10 | 220.0 µs | 250.6 µs | 230.7 µs | 1.389 ms | 6.32–6.52 |
| sdot | 8388608 | `cblas_sdot` | 437.2 µs | 237.6 µs | **1.84** | – | 439.7 µs | 268.3 µs | 1.64 | 439.7 µs | 387.5 µs | 449.4 µs | 2.934 ms | 6.32–6.32 |
| saxpy | 262144 | `cblas_saxpy` | 4.89 µs | 4.25 µs | 1.15 | – | 6.08 µs | 16.5 µs | 0.37 | 5.42 µs | 8.43 µs | 9.55 µs | 560.4 µs | 6.32–6.32 |
| saxpy | 2097152 | `catlas_saxpby` | 85.9 µs | 20.4 µs | **4.22** | – | 88.4 µs | 42.8 µs | 2.07 | 87.1 µs | 35.3 µs | 95.0 µs | 789.4 µs | 6.32–6.70 |
| saxpy | 4194304 | `catlas_saxpby` | 219.7 µs | 43.8 µs | **5.01** | – | 213.6 µs | 103.8 µs | 2.06 | 219.9 µs | 97.2 µs | 223.6 µs | 1.284 ms | 6.70–6.70 |
| saxpy | 8388608 | `cblas_saxpy` | 555.8 µs | 227.0 µs | **2.45** | – | 557.5 µs | 265.5 µs | 2.10 | 569.8 µs | 760.2 µs | 574.5 µs | 2.882 ms | 6.16–6.16 |

So hot, ours starts to win between 65,536 and 262,144 elements for vadd and
saxpy (1.30 and 1.15 at 262,144) and between 262,144 and 1M for sdot (0.71
at 262,144, 1.05 to 1.08 at 1M), and the margin grows to 3.3 to 5.0 times at
2M to 4M elements, likely because ten cores' caches together hold arrays
that one core streams from beyond its own (inferred). Cold, the crossover
moves up: between 262,144 and 1M for vadd (1.10 at 1M) and between 1M and 2M
for sdot and saxpy (0.44 and 0.78 at 1M, 1.72 and 2.07 at 2M). Under load the
1M sdot row falls to a loss in single sweeps. In this run every routine won
by at least 1.7 times from 2M elements, hot and cold.

## Energy

Ours wins on time by using ten cores where Accelerate uses one, and that
costs energy. CPU power from `powermetrics --samplers cpu_power` (ten 500 ms
samples per row, each side looping alone for 6 s; the reading is the whole
CPU, so other processes add noise). The 4096x4096x1 row, against the fastest
call, is from a run at 2026-12-09 10:24 UTC (load 4.7 to 5.3, idle reading
after it 0.72 W); the other rows are from a run at 06:28 UTC (idle reading
after it 0.40 W). Against `cblas_sgemm`, 4096x4096x1 cost 2.2 times
Accelerate's energy.

| case | Apple's call | ours W | ours per call | ours energy | Apple W | Apple per call | Apple energy | ours / Apple |
|---|---|---|---|---|---|---|---|---|
| vadd 64M | `vDSP_vadd` | 24.2 | 3.78 ms | 91.5 mJ | 4.50 | 7.54 ms | 33.9 mJ | 2.7 |
| sdot 64M | `cblas_sdot` | 26.4 | 2.34 ms | 62.0 mJ | 3.58 | 3.72 ms | 13.3 mJ | 4.7 |
| saxpy 16M | `cblas_saxpy` | 23.1 | 0.80 ms | 18.5 mJ | 5.26 | 1.29 ms | 6.8 mJ | 2.7 |
| vadd 65,536 | `vDSP_vadd` | 28.8 | 2.41 µs | 69.5 µJ | 7.41 | 1.80 µs | 13.3 µJ | 5.2 |
| sdot 65,536 | `cblas_sdot` | 26.4 | 2.26 µs | 59.7 µJ | 4.13 | 0.72 µs | 3.0 µJ | 20 |
| saxpy 1M | `catlas_saxpby` | 41.2 | 18.1 µs | 744 µJ | 4.43 | 20.9 µs | 92.6 µJ | 8.0 |
| sgemm 4096x3x4096 | `cblas_sgemm` | 46.1 | 0.26 ms | 12.1 mJ | 3.71 | 1.63 ms | 6.1 mJ | 2.0 |
| sgemm 4096x4096x1 | `vDSP_vclr` + `cblas_sger` | 43.6 | 0.36 ms | 15.9 mJ | 6.92 | 0.74 ms | 5.1 mJ | 3.1 |
| sgemm 4096x4096x17 | `cblas_sgemm` | 53.2 | 0.79 ms | 42.2 mJ | 4.95 | 1.06 ms | 5.2 mJ | 8.1 |

At the headline sizes ours spends 2.7 to 4.7 times Accelerate's CPU energy
per call on the streams and 2 to 8 times on the skinny shapes, to finish in
a fraction of the time; at sdot 65,536 it spends 20 times the energy and
also loses on time. The table's CPU columns say the same in CPU time:
vadd at 64M costs 32.9 ms of CPU per call against 7.7 ms. Cold, each call
also pays the spin: about 0.53 to 0.67 ms of CPU per call at 65,536 to 1M
elements, nine threads spinning 50 µs and waking. Between bursts nothing
spins: a second without calls after a burst costs the process about 5 µs of
CPU, which `tests/test_linalg.c` checks. A win on time is still a win on
time; where energy matters more than latency, Accelerate's one core is the
better choice at every size measured.

## Where we lose or tie, and why

The library does not hand sizes where it loses to Accelerate. A routine that
called Accelerate below a crossover would make `bm vs` compare Accelerate with
itself there and hide the gap the next kernel has to close.

**sdot and saxpy in cache: Accelerate runs on one core in SME2 streaming
mode.** `cblas_sdot` at 65,536, 1M and 16M elements runs on one thread
(process CPU time over wall time 1.00, one thread in the task), at 681 ns a
call (770 GB/s) at 65,536 and 9.55 µs (880 GB/s) at 1M. Sampling its hot
program counters and disassembling them from memory with
`llvm-mc -mattr=+sme2` shows `smstart za`, `zero {za}`, then
`ld1w { z4.s - z7.s }` and `fmla za.s[w8, 0, vgx4]` unrolled eight ways: the
products accumulate in the ZA array. `cblas_saxpy` at 65,536 spends its time
in a loop that moves ZA rows out with `mov { z4.d - z7.d }, za.d[...]` and
`st1w`; at 1024 most samples sit on the `smstart sm` and `smstop sm` of a
wrapper. One core streaming from L2 through 512-bit SME loads beats our ten
NEON cores, whose 1.5 to 1.8 µs split floor alone is two to three
`cblas_sdot` calls at 65,536. What would fix it: an SME2 kernel of our own for
the sizes too small to split, the next step for these routines.

That kernel now exists, and `bm_vadd`, `bm_saxpy` and `bm_sdot` dispatch to it
over a measured window of sizes instead of splitting a short call ten ways, as
`docs/sme-kernels.md` sets out with the sweep behind each edge. The crossover
in "The threshold" above therefore no longer describes the public routines; it
describes `bm_neon_vadd`, `bm_neon_saxpy` and `bm_neon_sdot`, which are the NEON
loops and the pool on their own, and the `bm vs` cases named `split.*`.
Dispatching narrows the gap to Accelerate without closing it: from 4,096 to
65,536 elements `bm_sdot` is 0.81 to 0.94 times Accelerate's and `bm_saxpy`
0.94 to 0.97, where the loops alone were 0.38 to 0.66.

**saxpy at 1024.** Accelerate's 28 ns is 439 GB/s from L1,
faster than its own `vDSP_vadd` at the same size (49 ns), through the
streaming-mode wrapper above. Ours is 16 elements an iteration of `ldp`,
`fmla`, `stp`, the same 49 ns our vadd and Accelerate's vadd take.

**sdot at 16 against `vDSP_dotpr`.** `vDSP_dotpr` takes 3.0 ns at 16
elements against ours at 4.5 ns, 0.67 in all five sweeps. It ties at 1024 and is slower than `cblas_sdot` from 65,536 up, which
is why `bm vs` picks per size.

**Calls after a pause.** Ours is fastest called back to back, while the pool
spins. Called once every 100 µs, sdot at 65,536 took 10.4 µs a call against
Accelerate's 1.05 µs, a wake-up of nine threads each time; once every 1 ms
it took 29.5 to 32.1 µs against 7.8 to 9.2 µs. The DRAM sizes do not depend on
the spin: vadd at 16M called once a millisecond is still 1.98 to 2.05 times
faster. The cold columns of the table measure this for every size.

**4096x4096x17 and 8x4096x4096.** Both are bound by our arithmetic, not by
memory: 4096x4096x17 does 570 MFLOP in 0.768 ms, 743 GFLOPS, and the same
tile with broadcast operands in place of the by-element `fmla`, or blocked so
B stays in L1, measured 0.825 and 0.758 ms, no better. Ten P cores at four
128-bit FMAs a cycle would reach about 1.4 TFLOPS at 4.5 GHz, so the loop gets
about half (the clock under ten busy cores is not measured, inferred).
8x4096x4096 reaches 320 GFLOPS; its loop reads and writes C once per eight
rows of B and walks B with a 16 KB stride per row, and which of those costs it
most is not measured. Accelerate runs these shapes on three threads. What
would fix both: SME outer products (`fmopa`) into the ZA tiles, the hardware
Accelerate's own square sgemm uses to reach 3352 GFLOPS in
`docs/apple-gap-map.md`.

**16x1024x1024 (0.31).** A small M with a B of only 4 MB: ours took 92.9 µs
against Accelerate's 28.5 µs. Which part of our small-m loop costs the
time is not measured; the likely cause (inferred) is that it splits the
columns of B ten ways and rereads each thread's slice of C for every block
of eight rows, which costs more than streaming B saves once B fits in the
caches. It is in `bm vs sgemm.skinny`'s sizes so the loss stays visible.

**4096x1x4096.** A matrix-vector product, and `cblas_sgemv` is Accelerate's
fastest call for it in most sweeps (326 µs pooled). Ours took 210 µs hot, a
ratio of 1.55 pooled (1.34 to 1.57 by sweep), and 1.27 cold. The call must
read A once, 67.2 MB, and twice Accelerate's speed means 159 to 165 µs, 407 to
423 GB/s. Repeated calls keep part of A in the system-level cache, so a
reading above the 273 GB/s DRAM peak is possible (ours reached 323 GB/s
effective timed alone). Nothing measured on this machine streams 410 GB/s
from a 67 MB working set, so 2 times is likely out of reach for any
implementation of this shape, not only ours (inferred from that bandwidth
argument; not proven).

**Small calls.** At 16 elements vadd and saxpy win (1.16 and 1.17) because
below 256 KiB a call never touches the pool and costs one relaxed load of the
threshold and the loop.
