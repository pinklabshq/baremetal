# Whole-machine GEMM

One matrix product, C = A B for dense row-major float32 matrices, split by rows
between the GPU and the CPU and run by both at the same time. Both halves read
and write the same `MTLStorageModeShared` buffers: Apple Silicon's unified
memory means the CPU reads A, B and the top of C at the addresses the GPU
already has, so nothing is copied and no half waits for a staging step.

```
bm vs gemm.hetero.f32
bm vs gemm.hetero.f32 --size 4096x4096x4096 --reps 30 --cold
bm hetero --size 4096x4096x4096
bm hetero --size 4096x4096x4096 --seconds 60
```

The code is `src/sgemm_hetero.{h,m}` (the engine: split, join, re-balance),
`tools/bm/vs_gpu.m` (the head-to-head case), `tools/bm/cmd_hetero.m` (`bm
hetero`: interference, memory headroom, a held run) and `tests/test_hetero.m`.

## How the split works

- **Shape of the cut.** C is cut by rows, on a block row of the GPU's tile:
  the GPU computes rows `[0, g)` with the simdgroup-matrix kernel of
  `src/gpu_gemm.m` and the CPU computes rows `[g, m)` with Accelerate's
  `cblas_sgemm` over the same A and B. The two write disjoint rows of C, so one
  buffer per matrix serves both.
- **Size of the cut.** Every call times its own two halves — the GPU's from the
  command buffer's timestamps, the CPU's from the system counter — turns them
  into flops per nanosecond, and moves `g` to where the slower half would catch
  the faster one. The rates are kept as an exponential average with weight
  0.5, so a call that lands in an unlucky window moves the split a little
  rather than all the way. Both rates are measured *while the other half runs*,
  which is the rate the split needs: the two do not run as fast together as
  apart.
- **Join.** The GPU's dispatch carries `encodeSignalEvent:value:`, the CPU half
  runs on the calling thread while the GPU works, and the call returns once a
  shared event reports the dispatch done. The GPU's timestamps are read after
  `waitUntilCompleted`, since Metal fills them in only then.
- **The CPU half is one function**, `cpu_gemm` in `tools/bm/vs_gpu.m` and in
  `tools/bm/cmd_hetero.m`: `bm_hetero_cpu_gemm`, a function pointer the engine
  calls with its rows. A GEMM of our own replaces it without touching the
  engine.

## What the checks cover

- 256 sampled entries of both the base's and our product against the
  first-order summation bound of `bm apple` (`k u sum|ab| + u |c|`, u of
  float32, computed in double from the side's own inputs), at every size.
- The check is shown able to fail: entry (0, 0), which the sample always
  visits, is moved past twice the loosest bound and checked again, and a check
  that accepts it fails the side.
- At 2048 cubed, every one of the 4,194,304 elements is compared bit for bit
  against Accelerate's product of inputs drawn from -1, 0 and 1, whose partial
  sums are integers a float32 holds exactly. It runs at three splits, one of
  them not a whole number of block rows, so the edge rows and the cut itself
  are covered as well as the interiors.
- `bm vs gemm.hetero.f32 --corrupt ours` (or `base`) puts a NaN in the first
  output before the check, which must then fail and exit 1.

## Interference

`bm hetero` reports each mode — every row on the GPU, every row on the CPU, and
the balanced split — with its median per call and TFLOPS, and the GPU's mean
clock and power with each CPU cluster's busy share over the same block. It then
runs four threads of a triad stream over three 32 MiB arrays alone and beside
each mode: the GB/s the stream reaches is the DRAM bandwidth the product leaves
a memory-bound workload.

## Where it stands

Measured on this M4 Pro with `bm vs gemm.hetero.f32 --reps 12 --sweeps 5
--cold`, each sweep alternating blocks of the two sides with its own warm-up,
so every ratio below is one side timed right beside the other. The machine
carried someone else's work through the run: the load average moved between
3.7 and 8.1, and the GPU's mean clock with it, from 1078 to 1567 MHz of the
1578 it reaches at the top state. The ratio column is the median of the five
per-sweep paired ratios, with the spread after it; the sweeps whose blocks sat
below 1450 MHz are the ones at the slow end.

| size | base (fastest Apple call) | base ns | ours ns | ratio | spread |
|---|---|---|---|---|---|
| 2048^3 | mpsgraph0 | 2 695 041 | 2 132 813 | 1.203 | 1.183-1.319 |
| 4096^3 | mpsgraph0 / mps.matrix | 20 184 917 | 15 862 480 | 1.313 | 1.272-1.476 |
| 4097^3 | mps.matrix | 21 599 542 | 16 712 000 | 1.376 | 1.292-1.472 |
| 8192^3 | mps.matrix / mpsgraph0 | 226 409 979 | 173 633 583 | 1.304 | 1.149-1.468 |

Cold, one call per sample after 100 us asleep, gives 1.160, 1.298, 1.369 and
1.313 at the same sizes. Pooled across sweeps the same runs read 1.203, 1.162,
1.326 and 1.294 hot: pooling hands one sweep's load spike the weight of all
five, which is why the paired medians above are the figure to read.

The base is the fastest of the four Apple calls at that size, and it moves
between MPSMatrixMultiplication and MPSGraph depending on the sweep — they sit
within 3% of each other. Against MPSMatrixMultiplication alone at 4096 cubed,
20.3 ms against 15.9, the whole machine is 1.28x.

`bm hetero` splits the same product three ways on a quieter machine, twelve
calls per block, and reads:

| size | GPU alone | CPU alone | both | both / GPU | both / sum |
|---|---|---|---|---|---|
| 4096^3 | 20.44 ms, 6.72 TFLOPS | 47.90 ms, 2.87 TFLOPS | 15.49 ms, 8.87 TFLOPS | 1.32 | 0.925 |
| 8192^3 | 162.06 ms, 6.79 TFLOPS | 391.6 ms, 2.81 TFLOPS | 121.56 ms, 9.05 TFLOPS | 1.33 | 0.943 |

The last column is what the halves cost each other: run apart they would add up
to 9.6 and 9.6 TFLOPS, and together they reach 8.9 and 9.1, so the pair loses 8%
and 6% of the sum. The split that produced those numbers was 2880 rows to the
GPU and 1216 to the CPU at 4096 cubed, 5696 and 2496 at 8192, and the engine
found both from its own measurements.

The cost is bandwidth. A four-thread triad stream reaches 299 GB/s alone, 200
GB/s beside the GPU half, 182 GB/s beside the CPU half and 155 GB/s beside both
at 4096 cubed. The GPU's tile kernel therefore leaves less than half of DRAM for
anyone else, which is why the two halves lose 8% of their sum and why the
engine walks a band of four block rows rather than one: the same measurement
with a band of one left the stream 117 GB/s instead of 199, and the product
1.17-1.22x against Apple instead of 1.31-1.44x.

Held for 60 seconds at the balanced split, 4096 cubed keeps 97% of its opening
rate (8.52 to 8.29 TFLOPS over 30 windows, lowest 7.78, highest 8.66), and 8192
cubed keeps 89% (8.99 to 7.99, lowest 7.01, highest 9.28), which is the GPU's
power limit rather than a memory effect: the GPU draws 34.4 W alone at 8192 and
holds 1569 MHz there, and the balanced split pulls it to 1530 MHz.

The CPU half is Accelerate's `cblas_sgemm`, and 2.8-2.9 TFLOPS is what it
reaches alone on this machine. Our own SME product replaces it behind
`bm_hetero_cpu_gemm` without touching the engine; the split is measured against
whatever that function costs, so a faster CPU half moves the cut by itself.

## Energy per flop

The whole machine also costs less energy per flop than MPS alone. One
`powermetrics` window per side, taken while that side ran alone at its steady
state, combined the package's CPU and GPU power into the figures below; the
engine's own GPU channel read about 30 W of the 36.9 W, and powermetrics put
the CPU clusters at 7 to 15 W.

| side | TFLOPS | package power | W per TFLOPS |
|---|---|---|---|
| ours, balanced split | ~8.5 | ~36.9 W | 4.34 |
| MPSMatrixMultiplication | ~6.9 | ~34.4 W | 4.99 |

About 13% less energy per flop, and 24% more flops, for 7% more power: the CPU
half's 7 to 15 W buys work the GPU would otherwise have done at 30 W for the
same rows, and the seconds saved are worth more than the watts added.

The figures come from one window each, so read them as a direction rather than
to two decimals: the machine's steady state moved by more than that between
runs, and `powermetrics` needs root (`sudo -n`, or `bm clocks --sudo-power`).
