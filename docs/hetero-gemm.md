# Whole-machine GEMM

One matrix product, C = A B for dense row-major float32 matrices, split by rows
between the GPU and the CPU and run by both at the same time — 100% on
baremetal code. Both halves read and write the same `MTLStorageModeShared`
buffers: Apple Silicon's unified memory means the CPU reads A, B and the bottom
of C at the addresses the GPU already has, so nothing is copied and no half
waits for a staging step.

```
bm vs gemm.hetero.f32
bm vs gemm.hetero.f32 --size 4096x4096x4096 --reps 12 --sweeps 5 --cold
bm hetero --size 4096x4096x4096
bm hetero --size 4096x4096x4096 --seconds 60
bm hetero --size 4096x4096x4096 --cpu accelerate --seconds 0
```

The code is `src/sgemm_hetero.{h,m}` (the engine: built-in SME CPU half, cached
GPU kernel variants, split, join, overhead-aware re-balance),
`tools/bm/vs_gpu.m` (the head-to-head case), `tools/bm/cmd_hetero.m` (`bm
hetero`: interference, memory headroom, a held run) and `tests/test_hetero.m`.

## How the split works

- **Shape of the cut.** C is cut by rows, on a block row of the GPU's tile:
  the GPU computes rows `[0, g)` with the simdgroup-matrix kernel of
  `src/gpu_gemm.m` and the CPU computes rows `[g, m)` with our own SME2 SGEMM
  (`bm_hetero_cpu_sme` -> `bm_sme_sgemm`) over the same A and B. The two write
  disjoint rows of C, so one buffer per matrix serves both. Private
  (`MTLResourceStorageModePrivate`) buffers are rejected with `BM_ERR_ARG` on
  every split, including CPU-only calls.
- **GPU planning and pipeline cache.** Each GPU dispatch is planned with
  `bm_gemm_plan_make` and built with `bm_gemm_pass_variant` (`BM_GEMM_FAST_K`,
  `BM_GEMM_EDGE_VEC`, `BM_GEMM_EDGE_K`, `BM_GEMM_RAGGED`, `BM_GEMM_SPLIT_K`),
  encoding multi-pass edge plans with `MTLDispatchTypeConcurrent` and split-K
  plans with private scratch reduction. Pipelines are cached per engine by
  `(tile, variant)` and pre-warmed in `bm_hetero_create` for both the seeded
  split and the full GPU-only split so timed calls never compile a shader.
- **Size of the cut and convergence.** Every call times its GPU execution
  (`GPUStartTime`/`GPUEndTime`), its CPU execution (system counter), and the
  GPU's host-visible dispatch overhead (commit-to-start launch latency plus
  completion-to-wake latency whenever the GPU finishes after the CPU). Both
  rates and latencies use an exponential average of weight 0.5, with direct
  upward snap on rate jumps above 1.35x and downward snap on latency drops
  below 1/1.35x so recovery from a cold GPU P-state takes one call rather than
  five. Re-balancing equates host completion times (`L_gpu + g * F / R_gpu =
  (m - g) * F / R_cpu`), shifting `g` down by one to two block rows on
  1024^3-2048^3 where the ~145-180 us GPU host overhead is significant, and
  falling back to `g = 0` once warmed whenever the whole product finishes on
  the CPU faster than GPU launch+wake overhead alone (`512^3`: 94 us vs 96 us
  for `cblas_sgemm`).
- **Join.** The GPU's dispatch carries `encodeSignalEvent:value:`, the CPU half
  runs on the calling thread while the GPU works, and the call waits on the
  shared event with a 60 s timeout (`BM_HETERO_JOIN_TIMEOUT_MS`) before calling
  `waitUntilCompleted` so Metal populates `GPUStartTime` and `GPUEndTime`.
- **Pluggable CPU half.** `bm_hetero_cpu_sme` is the built-in default; any
  `bm_hetero_cpu_gemm` callback can still be supplied (including `NULL` for a
  GPU-only engine, or `--cpu accelerate` in `bm hetero` to compare Accelerate
  directly beside our SME half).

## Tuning and rejected choices

Each lever was measured in isolation by interleaved A/B on this M4 Pro before
keeping or dropping it:

- **CPU thread policy under GPU load.** `bm_sme_sgemm(..., 0)` (default: two
  SME engines plus pack-ahead helpers on large shapes, adapting to all
  performance cores on narrow or short-k slices) matches explicit `threads = 2`
  on large shapes (0.999-1.000x), beats `threads = 1` (one SME engine, no
  helpers) by 10-25% across every core shape (`13.78` vs `17.37 ms` at 4096^3,
  `111.2` vs `134.6 ms` at 8192^3), and beats `threads = 3` (which shares an
  SME engine) by 10-30%. Keeping `threads = 0` as the default while allowing
  callers to pass an explicit `uint32_t *` via `ctx` won cleanly.
- **GPU half (`variant = 0` vs `plan_cover` + variants vs `plan_make` +
  concurrent).** Upgrading from `variant = 0` to `bm_gemm_pass_variant`
  (`BM_GEMM_FAST_K` / `BM_GEMM_EDGE_VEC` / `BM_GEMM_RAGGED`) trims balanced
  wall time by 0.2-2.7% across aligned and ragged shapes (`4097^3` +1.6%,
  `2049^3` +2.7%, `4096x4097x2048` +1.7%, `3200x4096x4096` +1.4%). Using
  `bm_gemm_plan_make` with `MTLDispatchTypeConcurrent` ties single-pass
  `plan_cover` whenever folding wins and adds further speed on ragged
  multi-pass dispatches (GPU-only `4097^3` +4.5% and `2049^3` +7.5% over
  `variant = 0`).
- **Swizzle band (`BM_HETERO_BAND`).** Sweeping `1, 2, 4, 8, 16` with SME +
  fast-k GPU keeps `4u`: at `4096^3`, bands 4 and 8 tie at `10.06-10.07 TFLOPS`
  and `140 GB/s` of triad memory headroom (against `9.51 TFLOPS / 89 GB/s` at
  band 1, `9.95 / 111` at band 2, and `9.67 / 112` at band 16), while at
  `8192^3` band 4 leads band 8 by +2.5% (`109.8` vs `112.6 ms`) and band 16 by
  +18.4% (`134.5 ms`).
- **Join path overhead.** Removing `MTLSharedEvent` in favor of bare
  `waitUntilCompleted` saved only 4-16 us (0.1-0.2% at `2048^3`-`8192^3`) while
  losing the 60 s join timeout; `MTLSharedEvent` stays.
- **Host-offset balancing.** Including measured GPU launch (~65-95 us) and wake
  (~80-125 us) latency in `rebalance` improved `1024^3` by +12.0%, `1536^3` by
  +6.8%, and `2048^3` by +3.0% (`1.850 -> 1.796 ms`, `9.56 TFLOPS`), with zero
  regression on `3072^3`-`8192^3` (0.999-1.004x).
- **Small-size crossover (P15).** At `512^3`, CPU-only SME (`92 us`) beats both
  GPU-only (`271 us`) and split execution; from `768^3` up, whole-machine beats
  both devices alone (`768^3`: `0.244 ms`, 1.23x GPU / 1.12x CPU; `1024^3`:
  `0.357 ms`, 1.35x GPU / 1.70x CPU at `6.02 TFLOPS`; `1536^3`: `0.847 ms`,
  1.50x GPU at `8.56 TFLOPS`).

## What the checks cover

- 256 sampled entries of both the base's and our product against the
  first-order summation bound of `bm apple` (`k u sum|ab| + u |c|`, u of
  float32, computed in double from the side's own inputs), at every size.
- The check is shown able to fail: entry (0, 0), which the sample always
  visits, is moved past twice the loosest bound and checked again, and a check
  that accepts it fails the side.
- At 2048 cubed, every one of the 4,194,304 elements is compared bit for bit
  against Accelerate's independent `cblas_sgemm` product of inputs drawn from
  -1, 0 and 1, whose partial sums are integers a float32 holds exactly. It runs
  at three splits (`1344`, `1000`, `1048`), one of them not a whole number of
  block rows, covering the edge rows, cut boundary, and interiors.
- `bm vs gemm.hetero.f32 --corrupt ours` (or `base`) puts a NaN in the first
  output before the check, which fails and exits 1.
- `tests/test_hetero.m` verifies exact bit-for-bit equality for
  `bm_hetero_cpu_sme` across aligned, ragged (`257^3`, `260x251x257`,
  `515x513x129`), multi-pass concurrent (`648x648x256`), split-K
  (`128x128x512`), explicit-tile, non-multiple `gpu_rows`, and private-buffer
  rejection cases.

## Interference

`bm hetero` reports each mode — every row on the GPU, every row on the CPU, and
the balanced split — with its median per call and TFLOPS, and the GPU's mean
clock and power with each CPU cluster's busy share over the same block. It then
runs four threads of a triad stream over three 32 MiB arrays alone and beside
each mode: the GB/s the stream reaches is the DRAM bandwidth the product leaves
a memory-bound workload.

## Where it stands

Measured on this M4 Pro (`Mac16,7`, 10 P + 4 E cores, 20-core G16 GPU, load
average 1.16-2.00) with `bm vs gemm.hetero.f32 --reps 12 --sweeps 5 --cold`
(`--reps 6 --sweeps 5 --cold` at `8192^3`), each sweep alternating blocks of
the two sides with its own warm-up:

| size | base (fastest Apple call) | base ms | ours ms | ours TFLOPS | hot ratio | 5-sweep spread | cold ratio |
|---|---|---|---|---|---|---|---|
| 2048^3 | mpsgraph0 / mps.matrix | 2.765 | 1.806 | 9.51 | 1.531x | 1.516-1.534 | 1.498x |
| 3072^3 | mpsgraph / mpsgraph0 | 8.698 | 5.903 | 9.82 | 1.473x | 1.470-1.484 | 1.472x |
| 4096^3 | mpsgraph0 / mps.matrix | 20.145 | 13.664 | 10.06 | 1.474x | 1.472-1.476 | 1.474x |
| 4097^3 | mpsgraph0 / mps.matrix | 21.558 | 13.953 | 9.86 | 1.545x | 1.542-1.552 | 1.544x |
| 8192^3 | mpsgraph / mpsgraph0 | 162.496 | 110.087 | 9.99 | 1.476x | 1.471-1.507 | 1.484x |
| 4096x8192x2048 | mpsgraph0 | 20.086 | 13.338 | 10.30 | 1.506x | 1.502-1.509 | 1.505x |
| 8192x4096x2048 | mpsgraph / mps.matrix | 20.025 | 13.358 | 10.29 | 1.499x | 1.491-1.501 | 1.494x |
| 3200x4096x4096 | mpsgraph0 / mps.matrix | 15.705 | 10.709 | 10.03 | 1.466x | 1.466-1.467 | 1.464x |
| 2048x4096x4096 | mpsgraph0 | 10.212 | 6.860 | 10.02 | 1.489x | 1.485-1.490 | 1.485x |

At `2048^3`, the exact probe passes with `mismatches=0` across all 4,194,304
elements on every sweep. Compared against the earlier Accelerate + `variant=0`
implementation in interleaved A/B (`4` readings per side), replacing Accelerate
with `bm_sme_sgemm` and enabling `bm_gemm_pass_variant` + host-offset balancing
gains +5.1% to +14.8% across `1536^3`-`8192^3` and the four rectangular shapes
(+32.1% at `1024^3`), lifting whole-machine throughput past 10 TFLOPS.

`bm hetero` splits the product three ways (twelve calls per block):

| size (CPU) | GPU alone | CPU alone | both | split | both / GPU | both / sum |
|---|---|---|---|---|---|---|
| 4096^3 (sme) | 20.15 ms, 6.82 TFLOPS | 39.31 ms, 3.50 TFLOPS | 13.92 ms, 9.88 TFLOPS (10.06 held) | 2752 / 1344 | 1.448 | 0.957 |
| 4096^3 (accelerate) | 20.15 ms, 6.82 TFLOPS | 41.78 ms, 3.29 TFLOPS | 15.66 ms, 8.78 TFLOPS | 3072 / 1024 | 1.287 | 0.868 |
| 8192^3 (sme) | 159.32 ms, 6.90 TFLOPS | 320.40 ms, 3.43 TFLOPS | 109.82 ms, 10.01 TFLOPS | 5632 / 2560 | 1.451 | 0.969 |

Run apart, our GPU and SME CPU halves add up to `10.32 TFLOPS` at `4096^3` and
`10.33 TFLOPS` at `8192^3`; together they reach `9.88-10.06` and
`10.01 TFLOPS`, losing only 3.1-4.3% of the sum.

Beside a four-thread 96 MiB triad stream (`308-313 GB/s` alone), the GPU alone
leaves `245 GB/s` at `4096^3` (`204 GB/s` at `8192^3`), the SME CPU half leaves
`183 GB/s` (`192 GB/s`), and both together leave `143 GB/s` (`136 GB/s`) while
still sustaining `8.15 TFLOPS` at `4096^3` (`7.95 TFLOPS` at `8192^3`) against
`5.57 TFLOPS` with `--cpu accelerate`.

Held for 60 seconds at the balanced split (`bm hetero --seconds 60`):

- **`4096^3`**: keeps **100.2%** of its opening rate over 30 two-second windows
  (`10.046` to `10.062 TFLOPS`, min `9.836`, max `10.066`), holding `1577 MHz`
  and `32.7-33.9 W` on the GPU with both P clusters at 98-99% busy.
- **`8192^3`**: keeps **95.5%** over 29 windows (`9.879` to `9.439 TFLOPS`,
  min `9.361`, max `10.006`), peaking at `1577 MHz / 34.4 W` through 18 s
  before settling on a `9.40-9.49 TFLOPS` thermal plateau at `1489-1505 MHz /
  28.6-30.0 W` while the engine tracks the split between `5632` and `5696` GPU
  rows.

## Energy per flop

Earlier `powermetrics` measurements on the Accelerate-backed split (`~8.5
TFLOPS` at `~36.9 W`, `4.34 W/TFLOPS` vs MPS `~6.9 TFLOPS` at `~34.4 W`,
`4.99 W/TFLOPS`) showed ~13% less energy per flop than GPU-alone MPS because
the CPU half buys rows at 7-15 W that the GPU would otherwise run at ~30 W.
With `bm_sme_sgemm` raising balanced throughput to `10.0-10.1 TFLOPS` while
GPU power stays at `32.7-33.9 W`, efficiency per flop improves further.
`powermetrics` requires root (`sudo -n`, or `bm clocks --sudo-power`).
