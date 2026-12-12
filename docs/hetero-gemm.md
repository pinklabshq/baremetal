# Whole-machine GEMM

One matrix product, C = A B for dense row-major float32, float16, or bfloat16
matrices (always with strict float32 accumulation), split by rows between the
GPU and the CPU and run by both at the same time — 100% on baremetal code. Both
halves read and write the same `MTLStorageModeShared` buffers: Apple Silicon's
unified memory means the CPU reads A, B and the bottom of C at the addresses
the GPU already has, so nothing is copied and no half waits for a staging step.

```
bm vs gemm.hetero.f32
bm vs gemm.hetero.f32 --size 4096x4096x4096 --reps 12 --sweeps 5 --cold
bm vs gemm.hetero.f16
bm vs gemm.hetero.f16 --size 4096x4096x4096 --reps 12 --sweeps 5 --cold
bm vs gemm.hetero.bf16
bm vs gemm.hetero.bf16 --size 4096x4096x4096 --reps 12 --sweeps 5 --cold
bm hetero --size 4096x4096x4096
bm hetero --size 4096x4096x4096 --seconds 60
bm hetero --f16 --size 4096x4096x4096 --seconds 60
bm hetero --bf16 --size 4096x4096x4096 --seconds 60
bm hetero --size 4096x4096x4096 --cpu accelerate --seconds 0
```

The code is `src/sgemm_hetero.{h,m}` (the engine: built-in SME CPU halves for
float32, float16, and bfloat16, cached GPU kernel variants, split, join,
overhead-aware re-balance), `src/sme_hgemm.c` (widening SME2
float16-into-float32 GEMM), `src/sme_bfgemm.c` (widening SME2
bfloat16-into-float32 GEMM), `src/gpu_gemm.{h,m}` (Metal simdgroup-matrix
kernels for float32, float16, and Metal 3.1 `bfloat`), `tools/bm/vs_gpu.m` (the
head-to-head cases), `tools/bm/cmd_hetero.m` (`bm hetero`: interference, memory
headroom, a held run), `tests/test_hetero.m`, `tests/test_hgemm.m`, and
`tests/test_bfgemm.m`.

## How the split works

- **Shape of the cut.** C is cut by rows, on a block row of the GPU's tile:
  the GPU computes rows `[0, g)` with the simdgroup-matrix kernel of
  `src/gpu_gemm.m` and the CPU computes rows `[g, m)` with our own SME2 kernel
  (`bm_hetero_cpu_sme` -> `bm_sme_sgemm` for float32, `bm_hetero_cpu_sme_f16`
  -> `bm_sme_hgemm` for float16, `bm_hetero_cpu_sme_bf16` -> `bm_sme_bfgemm`
  for bfloat16) over the same A and B. The two write disjoint rows of C, so one
  buffer per matrix serves both. Private (`MTLResourceStorageModePrivate`)
  buffers are rejected with `BM_ERR_ARG` on every split, including CPU-only
  calls.
- **Float16 and bfloat16 accumulation and guards.** Both halves of
  `bm_hgemm_hetero` and `bm_bfgemm_hetero` read 16-bit inputs and accumulate
  strictly in float32 before converting once to the output format on store
  (`bound=acc_f32`). On the CPU, `bm_sme_hgemm` uses widening `FMOPA`
  (`svmopa_za32_f16_m` gated by `bm_sme_f16_present()`, checking
  `hw.optional.arm.SME_F16F32`) and `bm_sme_bfgemm` uses widening `BFMOPA`
  (`svmopa_za32_bf16_m` gated by `bm_sme_bf16_present()`, checking
  `hw.optional.arm.SME_B16F32`). Both pack A and B into 2-element `k`-pairs,
  keep float32 intermediate sums across multi-pass `k` splits (`KC_DEEP = 8192`
  and `KC_WIDE = 2048`), and narrow tiles only on the final pass via 4x-unrolled
  `svcvt_f16_f32_x2` or `svcvt_bf16_f32_x2`. On the GPU, `BM_GEMM_BF16` compiles
  with `MTLLanguageVersion3_1`, loads `bfloat` tiles into
  `simdgroup_matrix<bfloat, 8, 8>`, accumulates in
  `simdgroup_matrix<float, 8, 8>`, and converts to `bfloat` once on store (or
  after float32 split-K reduction). `bm_hetero_create_f16` and
  `bm_hetero_create_bf16` reject `pad == 8` tiles when `k` or `n` is not a
  multiple of 8, and `bm_sgemm_hetero` / `bm_hgemm_hetero` / `bm_bfgemm_hetero`
  reject mismatched engine precisions with `BM_ERR_ARG`.
- **GPU planning and pipeline cache.** Each GPU dispatch is planned with
  `bm_gemm_plan_make` and built with `bm_gemm_pass_variant` (`BM_GEMM_FAST_K`,
  `BM_GEMM_EDGE_VEC`, `BM_GEMM_EDGE_K`, `BM_GEMM_RAGGED`, `BM_GEMM_SPLIT_K`),
  encoding multi-pass edge plans with `MTLDispatchTypeConcurrent` and split-K
  plans with private scratch reduction. Pipelines are cached per engine by
  `(tile, variant)` and pre-warmed in `bm_hetero_create` /
  `bm_hetero_create_f16` / `bm_hetero_create_bf16` for both the seeded split
  and the full GPU-only split so timed calls never compile a shader.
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
- **Pluggable CPU half.** `bm_hetero_cpu_sme` (float32),
  `bm_hetero_cpu_sme_f16` (float16), and `bm_hetero_cpu_sme_bf16` (bfloat16)
  are the built-in defaults; any `bm_hetero_cpu_gemm`, `bm_hetero_cpu_hgemm`,
  or `bm_hetero_cpu_bfgemm` callback can still be supplied (including `NULL`
  for a GPU-only engine, or `--cpu accelerate` in float32 `bm hetero` to
  compare Accelerate directly beside our SME half).

## Tuning and rejected choices

Each lever was measured in isolation by interleaved A/B on this M4 Pro before
keeping or dropping it:

- **CPU SME2 widening float16 and bfloat16 kernels (`src/sme_hgemm.c`,
  `src/sme_bfgemm.c`).** Widening `FMOPA` (`svmopa_za32_f16_m`) and `BFMOPA`
  (`svmopa_za32_bf16_m`) process two 16-bit `k`-steps per outer product while
  keeping full float32 ZA32 accumulators. Halving the input footprint and
  4x-unrolling the final `svcvt_f16_f32_x2` / `svcvt_bf16_f32_x2` narrowing
  store lifts standalone CPU SME2 throughput to `3.86-3.91 TFLOPS` in float16
  and `3.85-3.89 TFLOPS` in bfloat16 across `2048^3`-`8192^3` and
  `8192x1024x8192` (`99.4-99.8%` of the `3.916 TFLOPS` inner-loop ceiling,
  `1.05-1.16x` our float32 SME2 GEMM, `2.1-3.3x` Accelerate `BNNSMatMul` on
  bfloat16 at `4096^3`-`8192^3`, and `3.12 TFLOPS` / `1.32x` f32 on
  `4096x4096x128` bfloat16). Multi-pass shapes (`k > 8192` or
  `m <= 16, k > 2048`) keep float32 scratch sums between passes so intermediate
  results never lose precision to 16-bit truncation.
- **CPU thread policy under GPU load.** `bm_sme_sgemm(..., 0)`,
  `bm_sme_hgemm(..., 0)`, and `bm_sme_bfgemm(..., 0)` (default: two SME engines
  plus pack-ahead helpers on large shapes, adapting to all performance cores on
  narrow or short-k slices) match explicit `threads = 2` on large shapes
  (0.999-1.000x; float16 `4096^3`: `12.20` vs `12.18 ms`, `11.27-11.29 TFLOPS`),
  beat `threads = 1` (one SME engine, no helpers) by 10-25% in float32 (`13.78`
  vs `17.37 ms` at `4096^3`, `111.2` vs `134.6 ms` at `8192^3`) and 22-36% in
  float16 (`12.20` vs `15.03 ms` at `4096^3`, `97.8` vs `133.3 ms` at `8192^3`,
  `0.583` vs `0.713 ms` at `4096x4096x128`), and beat `threads = 3` (which
  shares an SME engine) by 10-30%. Keeping `threads = 0` as the default while
  allowing callers to pass an explicit `uint32_t *` via `ctx` won cleanly.
- **GPU half (`variant = 0` vs `plan_cover` + variants vs `plan_make` +
  concurrent).** Upgrading from `variant = 0` to `bm_gemm_pass_variant`
  (`BM_GEMM_FAST_K` / `BM_GEMM_EDGE_VEC` / `BM_GEMM_RAGGED`) trims balanced
  wall time by 0.2-2.7% across aligned and ragged shapes (`4097^3` +1.6%,
  `2049^3` +2.7%, `4096x4097x2048` +1.7%, `3200x4096x4096` +1.4%). Using
  `bm_gemm_plan_make` with `MTLDispatchTypeConcurrent` ties single-pass
  `plan_cover` whenever folding wins and adds further speed on ragged
  multi-pass dispatches (GPU-only `4097^3` +4.5% and `2049^3` +7.5% over
  `variant = 0`). In float16 and bfloat16, the `64x64x16` `pad = 8` fast-k tile
  reaches `7.66-7.74 TFLOPS` (float16) and `7.66-7.67 TFLOPS` (bfloat16) alone
  on `4096^3`-`8192^3`, while ragged shapes fall back to safe `pad = 4` / edge /
  ragged variants automatically (reaching `7.55 TFLOPS` GPU-alone on `4097^3`
  bfloat16, `1.335x` `MPSGraph` Level0).
- **Swizzle band (`BM_HETERO_BAND`).** Sweeping `1, 2, 4, 8, 16` with SME +
  fast-k GPU keeps `4u` in both precisions. In float32 at `4096^3`, bands 4 and
  8 tie at `10.06-10.07 TFLOPS` and `140 GB/s` of triad memory headroom
  (against `9.51 TFLOPS / 89 GB/s` at band 1, `9.95 / 111` at band 2, and
  `9.67 / 112` at band 16), while at `8192^3` band 4 leads band 8 by +2.5%
  (`109.8` vs `112.6 ms`) and band 16 by +18.4% (`134.5 ms`). In float16, band
  4 lifts `4096^3` triad headroom from `120.6 GB/s` (band 1) and `162.0 GB/s`
  (band 2) to `180.6 GB/s` while sustaining `10.31 TFLOPS` concurrently (`11.24`
  TFLOPS solo), and reaches `11.50 TFLOPS` (`both/sum = 0.996`, `182.2 GB/s`
  headroom, `10.02` vs `9.88 TFLOPS` concurrent at band 8) on `8192^3`.
- **Join path overhead.** Removing `MTLSharedEvent` in favor of bare
  `waitUntilCompleted` saved only 4-16 us (0.1-0.2% at `2048^3`-`8192^3`) while
  losing the 60 s join timeout; `MTLSharedEvent` stays.
- **Host-offset balancing.** Including measured GPU launch (~65-95 us) and wake
  (~80-125 us) latency in `rebalance` improved `1024^3` by +12.0%, `1536^3` by
  +6.8%, and `2048^3` by +3.0% (`1.850 -> 1.796 ms`, `9.56 TFLOPS`), with zero
  regression on `3072^3`-`8192^3` (0.999-1.004x).
- **Small-size crossover (P15).** At `512^3`, CPU-only SME beats both GPU-only
  and split execution (`92 us` in float32; `95 us` in float16, `2.08x` Apple;
  `94 us` in bfloat16, `1.014x` Accelerate `BNNSMatMul`); from `768^3` up,
  whole-machine beats both devices alone (`1024^3`: `0.357 ms` / `6.02 TFLOPS`
  in f32, `0.365 ms` / `5.89 TFLOPS` in f16, `0.356 ms` / `6.03 TFLOPS` in
  bf16; `1536^3`: `0.847 ms` / `8.56 TFLOPS` in f32, `0.785 ms` / `9.23 TFLOPS`
  in f16, `0.790 ms` / `9.18 TFLOPS` in bf16).

## What the checks cover

- 256 sampled entries of both the base's and our product against the
  first-order summation bound of `bm apple` (`k u_acc sum|ab| + u_out |c|`,
  computed in double from the side's own inputs), at every size. Float32,
  float16, and bfloat16 all enforce strict float32 accumulation
  (`u_acc = u_f32 = 2^-24`, `bound=acc_f32`), with `u_out = u_f32` for float32,
  `u_out = u_f16 = 2^-11` for float16, and `u_out = u_bf16 = 2^-8` for bfloat16.
- The check is shown able to fail: entry (0, 0), which the sample always
  visits, is moved past twice the loosest bound and checked again, and a check
  that accepts it fails the side.
- At 2048 cubed, every one of the 4,194,304 elements is compared bit for bit
  against Accelerate's independent `cblas_sgemm` product of inputs drawn from
  -1, 0 and 1 (widened to float32 copies for float16 and bfloat16, and narrowed
  back to the target format after the exact float32 sum). It runs at three
  splits (`1344`, `1000`, `1048`), one of them not a whole number of block rows,
  covering the edge rows, cut boundary, and interiors.
- `bm vs gemm.hetero.f32 --corrupt ours`, `bm vs gemm.hetero.f16 --corrupt
  ours`, and `bm vs gemm.hetero.bf16 --corrupt ours` (or `base`) put a NaN in
  the first output before the check, which fails and exits 1.
- `tests/test_hetero.m` (float32), `tests/test_hgemm.m` (float16), and
  `tests/test_bfgemm.m` (bfloat16) verify exact bit-for-bit equality across
  aligned, ragged (`257^3`, `260x251x257`, `515x513x129`), multi-pass
  (`k = 2049, 4097, 8193`, including canceling-sum tests up to `4097x4097x8193`
  that fail under intermediate 16-bit truncation), multi-pass concurrent
  (`648x648x256`), split-K (`128x128x512`), explicit-tile, non-multiple
  `gpu_rows`, 6-thread pool contention, `pad = 8` alignment,
  precision-mismatch, and private-buffer rejection cases.

## Interference

`bm hetero`, `bm hetero --f16`, and `bm hetero --bf16` report each mode — every
row on the GPU, every row on the CPU, and the balanced split — with its median
per call and TFLOPS, and the GPU's mean clock and power with each CPU cluster's
busy share over the same block. They then run four threads of a triad stream
over three 32 MiB arrays alone and beside each mode: the GB/s the stream
reaches is the DRAM bandwidth the product leaves a memory-bound workload.

## Where it stands

### Float32 (`gemm.hetero.f32`)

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

At `2048^3`, the exact probe passes with `exact_mismatches=0` across all
4,194,304 elements on every sweep.

### Float16 (`gemm.hetero.f16`)

Measured on the same M4 Pro with `bm vs gemm.hetero.f16 --reps 12 --sweeps 5
--cold` (`--reps 6 --sweeps 5 --cold` at `8192^3`), racing our whole-machine
engine against the fastest of Apple's `MPSMatrixMultiplication` (`mps.matrix`),
default `MPSGraph` (`mpsgraph`), and `MPSGraph` Level0 (`mpsgraph0`) at each
shape with strict `bound=acc_f32` verification on both sides:

| size | base (fastest Apple call) | base ms | ours ms | ours TFLOPS | hot ratio | 5-sweep spread | cold ratio |
|---|---|---|---|---|---|---|---|
| 512^3 | mpsgraph0 / mps.matrix | 0.198 | 0.095 | 2.82 | 2.076x | 1.903-3.617 | 1.939x |
| 1024^3 | mpsgraph / mps.matrix / mpsgraph0 | 0.461 | 0.365 | 5.89 | 1.265x | 1.223-2.320 | 1.286x |
| 1536^3 | mps.matrix / mpsgraph0 | 1.152 | 0.785 | 9.23 | 1.468x | 1.341-1.625 | 1.450x |
| 2048^3 | mps.matrix / mpsgraph0 | 2.490 | 1.661 | 10.34 | 1.499x | 1.424-1.508 | 1.414x |
| 2049^3 | mps.matrix | 2.903 | 1.752 | 9.82 | 1.657x | 1.617-1.677 | 1.635x |
| 3072^3 | mpsgraph0 / mps.matrix | 8.000 | 5.242 | 11.06 | 1.526x | 1.489-1.535 | 1.524x |
| 4096^3 | mpsgraph0 / mps.matrix | 18.366 | 12.200 | 11.27 | 1.505x | 1.506-1.509 | 1.506x |
| 4097^3 | mps.matrix | 19.309 | 12.506 | 11.00 | 1.544x | 1.541-1.553 | 1.544x |
| 8192^3 | mps.matrix / mpsgraph0 | 146.474 | 95.673 | 11.49 | 1.531x | 1.512-1.569 | 1.524x |
| 4096x8192x2048 | mpsgraph0 / mps.matrix | 18.087 | 12.249 | 11.22 | 1.477x | 1.459-1.489 | 1.478x |
| 8192x4096x2048 | mps.matrix | 18.113 | 12.204 | 11.26 | 1.484x | 1.481-1.504 | 1.483x |
| 3200x4096x4096 | mpsgraph0 / mps.matrix | 14.196 | 9.541 | 11.25 | 1.488x | 1.458-1.508 | 1.485x |
| 2048x4096x4096 | mps.matrix / mpsgraph0 | 9.229 | 6.228 | 11.03 | 1.482x | 1.464-1.505 | 1.481x |
| 4096x4096x128 | mps.matrix | 0.782 | 0.552 | 7.78 | 1.417x | 1.329-1.565 | 1.366x |

At `2048^3`, the exact integer probe passes with `exact_mismatches=0` across all
4,194,304 elements on every sweep (both hot and cold). Against default
`MPSGraph` (Level1), which measures `~49.5 ms` at `4096^3` and `~492 ms` at
`8192^3`, whole-machine float16 GEMM runs `4.06x` faster at `4096^3` and
`5.14x` faster at `8192^3`.

### BFloat16 (`gemm.hetero.bf16`)

`MPSMatrixMultiplication` does not support `MPSDataTypeBFloat16` on macOS, so
`bm vs gemm.hetero.bf16` races our whole-machine engine against the fastest of
Apple's `MPSGraph` Level1 (`mpsgraph`), `MPSGraph` Level0 (`mpsgraph0`), and
Accelerate `BNNSMatMul` (`bnns.bf16`, CPU) at each shape, checking every
candidate against strict `bound=acc_f32` (`u_acc = 2^-24`, `u_out = 2^-8`).
Measured on this M4 Pro with `bm vs gemm.hetero.bf16 --reps 12 --sweeps 5
--cold` (`--reps 6 --sweeps 5 --cold` at `8192^3`):

| size | base (fastest Apple call) | base ms | ours ms | ours TFLOPS | hot ratio | 5-sweep spread | cold ratio |
|---|---|---|---|---|---|---|---|
| 512^3 | bnns.bf16 | 0.095 | 0.094 | 2.86 | 1.014x | 0.641-1.067 | 1.008x |
| 1024^3 | mpsgraph0 | 0.460 | 0.356 | 6.03 | 1.293x | 1.198-1.443 | 1.365x |
| 1536^3 | mpsgraph0 | 1.220 | 0.790 | 9.18 | 1.544x | 1.424-1.977 | 1.538x |
| 2048^3 | mpsgraph0 | 2.488 | 1.722 | 9.98 | 1.445x | 1.345-1.499 | 1.661x |
| 2049^3 | mpsgraph0 | 3.244 | 1.737 | 9.90 | 1.868x | 1.782-1.876 | 1.835x |
| 3072^3 | mpsgraph0 | 8.017 | 5.326 | 10.89 | 1.505x | 1.497-1.528 | 1.501x |
| 4096^3 | mpsgraph0 | 18.348 | 12.148 | 11.31 | 1.510x | 1.507-1.511 | 1.507x |
| 4097^3 | mpsgraph0 | 24.831 | 12.630 | 10.89 | 1.966x | 1.820-2.114 | 1.923x |
| 8192^3 | mpsgraph / mpsgraph0 | 146.259 | 96.700 | 11.37 | 1.513x | 1.508-1.542 | 1.518x |
| 4096x8192x2048 | mpsgraph / mpsgraph0 | 18.094 | 12.289 | 11.18 | 1.472x | 1.446-1.473 | 1.472x |
| 8192x4096x2048 | mpsgraph0 | 18.102 | 12.194 | 11.27 | 1.484x | 1.483-1.486 | 1.488x |
| 3200x4096x4096 | mpsgraph / mpsgraph0 | 14.204 | 9.502 | 11.30 | 1.495x | 1.450-1.500 | 1.491x |
| 2048x4096x4096 | mpsgraph / mpsgraph0 | 9.222 | 6.164 | 11.15 | 1.496x | 1.463-1.503 | 1.494x |
| 4096x4096x128 | mpsgraph0 | 0.779 | 0.544 | 7.89 | 1.432x | 1.337-1.558 | 1.405x |

At `2048^3`, the exact integer probe passes with `exact_mismatches=0` across all
4,194,304 elements on every sweep (both hot and cold). On `1024^3`, Accelerate
`BNNSMatMul` fails `bound=acc_f32` (it narrows intermediate `k`-block sums to
bfloat16 once `k > 512`, drifting by up to 26 ULPs while both `MPSGraph` and
our engine match the float32 reference to 0 ULPs) and is disqualified from the
baseline trial (`bnns.bf16=inf`). On larger shapes where `BNNSMatMul` passes,
it measures `75.5 ms` at `4096^3` (`6.22x` slower than our engine) and `862 ms`
at `8192^3` (`8.91x` slower).

### Interference, memory headroom, and 60-second holds

`bm hetero` splits the product three ways (twelve calls per block):

| size (dtype, CPU) | GPU alone | CPU alone | both | split | both / GPU | both / sum |
|---|---|---|---|---|---|---|
| 4096^3 (f32, sme) | 20.15 ms, 6.82 TFLOPS | 39.31 ms, 3.50 TFLOPS | 13.92 ms, 9.88 TFLOPS (10.06 held) | 2752 / 1344 | 1.448 | 0.957 |
| 4096^3 (f32, accelerate) | 20.15 ms, 6.82 TFLOPS | 41.78 ms, 3.29 TFLOPS | 15.66 ms, 8.78 TFLOPS | 3072 / 1024 | 1.287 | 0.868 |
| 8192^3 (f32, sme) | 159.32 ms, 6.90 TFLOPS | 320.40 ms, 3.43 TFLOPS | 109.82 ms, 10.01 TFLOPS | 5632 / 2560 | 1.451 | 0.969 |
| 4096^3 (f16, sme) | 17.95 ms, 7.66 TFLOPS | 35.93 ms, 3.83 TFLOPS | 12.21 ms, 11.26 TFLOPS (11.31 peak) | 2752 / 1344 | 1.470 | 0.980 |
| 8192^3 (f16, sme) | 141.98 ms, 7.74 TFLOPS | 284.25 ms, 3.87 TFLOPS | 96.14 ms, 11.44 TFLOPS | 5504 / 2688 | 1.477 | 0.985 |
| 4096^3 (bf16, sme) | 18.17 ms, 7.57 TFLOPS | 35.20 ms, 3.90 TFLOPS | 12.13 ms, 11.33 TFLOPS (11.32 held) | 2688 / 1408 | 1.497 | 0.988 |
| 8192^3 (bf16, sme) | 143.30 ms, 7.67 TFLOPS | 283.92 ms, 3.87 TFLOPS | 96.16 ms, 11.43 TFLOPS (11.43 peak) | 5440 / 2752 | 1.490 | 0.990 |

Run apart, our GPU and SME CPU halves add up to `10.32` / `10.33 TFLOPS` in
float32, `11.48` / `11.61 TFLOPS` in float16, and `11.47` / `11.55 TFLOPS` in
bfloat16; together they reach `9.88-10.06` / `10.01 TFLOPS` in float32 (losing
3.1-4.3%), `11.26` / `11.44 TFLOPS` in float16 (losing 1.5-2.0%), and `11.33` /
`11.43 TFLOPS` in bfloat16 (losing only **1.0-1.2%** across the whole chip,
thanks to halved memory traffic).

Beside a four-thread 96 MiB triad stream (`296-323 GB/s` alone):

- **Float32:** GPU alone leaves `245 GB/s` at `4096^3` (`204 GB/s` at `8192^3`),
  the SME CPU half leaves `183 GB/s` (`192 GB/s`), and both together leave
  `143 GB/s` (`136 GB/s`) while sustaining `8.15 TFLOPS` at `4096^3`
  (`7.95 TFLOPS` at `8192^3`) against `5.57 TFLOPS` with `--cpu accelerate`.
- **Float16:** GPU alone leaves `245 GB/s` at `4096^3` (`265 GB/s` at `8192^3`),
  the SME CPU half leaves `209 GB/s` (`202 GB/s`), and both together leave
  `179.5 GB/s` (`182.6 GB/s`) while sustaining `10.20 TFLOPS` at `4096^3`
  (`9.09 TFLOPS` at `8192^3`).
- **BFloat16:** GPU alone leaves `280.0 GB/s` at `4096^3` (`275.1 GB/s` at
  `8192^3`), the SME CPU half leaves `211.7 GB/s` (`205.2 GB/s`), and both
  together leave `177.5 GB/s` (`186.1 GB/s`) while sustaining `10.23 TFLOPS` at
  `4096^3` (`9.83 TFLOPS` at `8192^3`).

Held for 60 seconds at the balanced split (`bm hetero --seconds 60`,
`bm hetero --f16 --seconds 60`, and `bm hetero --bf16 --seconds 60`):

- **Float32 `4096^3`**: keeps **100.2%** of its opening rate over 30 two-second
  windows (`10.046` to `10.062 TFLOPS`, min `9.836`, max `10.066`), holding
  `1577 MHz` and `32.7-33.9 W` on the GPU with both P clusters at 98-99% busy.
- **Float32 `8192^3`**: keeps **95.5%** over 29 windows (`9.879` to `9.439
  TFLOPS`, min `9.361`, max `10.006`), peaking at `1577 MHz / 34.4 W` through
  18 s before settling on a `9.40-9.49 TFLOPS` thermal plateau at
  `1489-1505 MHz / 28.6-30.0 W` while the engine tracks the split between
  `5632` and `5696` GPU rows.
- **Float16 `4096^3`**: keeps **97.5%** over 30 windows (`11.193` to `10.909
  TFLOPS`, min `10.909`, max `11.314`), holding `11.25-11.31 TFLOPS` at
  `1577 MHz` and `29.0-30.1 W` on the GPU through 56 s with both P clusters at
  99-100% busy before a small final step to `1530-1537 MHz / 27.2 W`.
- **Float16 `8192^3`**: keeps **106.6%** over 30 windows (`10.313` to `10.994
  TFLOPS`, min `9.879`, max `11.220`), sustaining `10.9-11.2 TFLOPS` across
  most of the minute at `1457-1525 MHz / 23.4-27.5 W` on the GPU while the
  rebalancer tracks the split smoothly between `5248` and `5888` GPU rows and
  closes at `10.994 TFLOPS` (`5440` GPU rows).
- **BFloat16 `4096^3`**: keeps **100.3%** over 30 windows (`11.284` to `11.319
  TFLOPS`, min `11.283`, max `11.322`), holding `1577 MHz`, `29.6-30.1 W`, and
  `2688` GPU rows for the full minute with both P clusters at 99.5-100% busy.
- **BFloat16 `8192^3`**: keeps **100.4%** over 30 windows (`11.366` to `11.409
  TFLOPS`, min `11.366`, max `11.429`), holding `1575-1577 MHz`,
  `30.4-30.7 W`, and `5440` GPU rows for the full minute with both P clusters
  at 98-100% busy.

## Energy per flop

Earlier `powermetrics` measurements on the Accelerate-backed split (`~8.5
TFLOPS` at `~36.9 W`, `4.34 W/TFLOPS` vs MPS `~6.9 TFLOPS` at `~34.4 W`,
`4.99 W/TFLOPS`) showed ~13% less energy per flop than GPU-alone MPS because
the CPU half buys rows at 7-15 W that the GPU would otherwise run at ~30 W.
With `bm_sme_sgemm` raising balanced float32 throughput to `10.0-10.1 TFLOPS`
at `32.7-33.9 W` GPU power, and `bm_sme_hgemm` / `bm_sme_bfgemm` lifting
balanced 16-bit throughput to `11.25-11.43 TFLOPS` at only `29.0-30.7 W` GPU
power (+12-14% higher throughput at ~10% lower GPU draw than float32),
efficiency per flop improves further. `powermetrics` requires root (`sudo -n`,
or `bm clocks --sudo-power`).
