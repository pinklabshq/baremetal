# Apple gap map

`bm apple` times Apple's own libraries on this machine, Metal Performance
Shaders, MPSGraph and Accelerate, with the same run policy, timers and clock
snapshots as every other `bm` benchmark, and states for each result how far it
falls from a ceiling this machine has been measured to reach. The table at the
end is one run of `bm apple all` on an M4 Pro (Mac16,7, 20-core GPU, macOS 27.2).
It ranks where a kernel of our own has the most time to win.

```
bm apple all --json-out apple.json      # every case at every default size
bm apple gemm.mps.f16 --size 4097x4097x4097 --reps 50
bm apple all --quick                    # one small size each, 10 samples
bm apple --help                         # cases and their sizes
```

## How each case is timed

Every result holds its raw samples, the run policy, the timer self-test, the
GPU and CPU clocks over the run (`clocks`), and the 1-minute load average read
just before it (`load_avg_1m`). The default policy is 5 untimed calls, then at
least 30 samples covering at least 200 ms, at most 10,000.

| kind | cases | one sample |
|---|---|---|
| GPU kernel | `gemv`, `gemm.mps.*`, `peak.*` | GPUEndTime minus GPUStartTime of one command buffer holding one call, as `bm gpu saxpy` times its kernel |
| MPSGraph | `add`, `fma`, `sum`, `fused`, `gemm.graph.*`, `gemm.graph0.*`, `launch.graph` | caller side: the mach clock from before the command buffer is made, through encoding, commit and `waitUntilCompleted`, what a caller of the library waits for |
| launch | `launch.own`, `launch.mps` | the same caller-side span, with n calls in the buffer |
| CPU | `cpu.saxpy`, `cpu.sdot`, `cpu.vadd`, `cpu.sgemm` | the system counter around `calls_per_sample` back-to-back calls on the calling thread, enough to cover about 65,536 elements or 4M flops, divided by `calls_per_sample` |

Every time in the table and every rate is per call. MPSGraph is timed from the
caller's side because its work can run where the command buffer's timestamps
do not see it: a float16 matrix product left its buffer with a GPU time of 0 to
167 ns while producing the right answer (the first finding below). Every GPU
result records both medians, `gpu_median_ns` and `wall_median_ns`, and names the
one its samples use (`clock`). A caller-side time includes the commit and the
wait, about 0.1 ms, so to compare a GPU-timestamped kernel of ours with an
MPSGraph row, compare it with the row's `gpu_median_ns` or time ours from the
caller's side too.

MPSGraph cases encode into an `MPSCommandBuffer` wrapped around a fresh command
buffer with preallocated result buffers (`encodeToCommandBuffer:feeds:
targetOperations:resultsDictionary:executionDescriptor:`), so no output is
allocated inside the timed call. `split_buffers` counts calls where MPSGraph
moved to a second command buffer; the GPU time then misses the first, which is
one more reason the caller-side time is the one used. The `gemm.graph` cases run
at MPSGraph's default optimization level and `gemm.graph0` at Level0 (see the
first finding).

## What each case is judged against

| ceiling | cases | ideal time | why |
|---|---|---|---|
| GPU roofline | `gemv`, `gemm.mps.*` | the larger of the ideal bytes at 247 GB/s and the flops at the measured peak | 247 GB/s is the best stream any kernel has reached here (`bm gpu saxpy`, hand-written and compiled alike, 16,777,216 elements); the peak is `peak.f32` or `peak.f16`, measured in the same invocation |
| GPU roofline plus a launch | MPSGraph: `add`, `fma`, `sum`, `fused`, `gemm.graph.*`, `gemm.graph0.*` | the GPU roofline plus `launch.own` at 1 call per buffer, measured in the same invocation | these rows are timed from the caller's side, so their ideal is what one dispatch of our own doing the ideal work would return in, timed the same way. The launch term is the `+ launch.own 1` in each row's `ceiling`, about 0.1 ms of every MPSGraph ideal |
| launch floor | `launch.mps`, `launch.graph` | `launch.own` at the same calls per command buffer, measured in the same invocation | the same work through the plainest path Metal offers: one compute encoder, one 1-thread dispatch per call |
| CPU stream | `cpu.saxpy`, `cpu.sdot`, `cpu.vadd` | the ideal bytes at 229 GB/s | the best CPU stream measured here (`bm mem`, triad over 512 MiB, 10 threads); one thread reaches about 118 GB/s |
| none | `cpu.sgemm` | none in the command; the table judges each size against the best `cpu.sgemm` rate of the same run, marked inferred | no CPU matrix peak has been measured |

Every result with bytes also gives `fraction_of_273`, the ideal bytes at the
273 GB/s Apple quotes, over the median. "Ideal bytes" counts one pass: each
input read once and each output written once (12 bytes per element for
`x + y` and `a * x + y`, 8 for `sum(a * x + y)`, 4 for `sum(x)`,
`4 (RC + R + C)` for GEMV, `e (MK + KN + MN)` for GEMM with e-byte elements).
A fraction above 1 means the median beat that ceiling, which a working set
inside the GPU's caches can do; the saving is then negative and reported as
measured.

`peak.f32` and `peak.f16` are our own kernel: every thread runs 16 independent
`fma` chains of 1,024 steps each, 16,384 multiply-adds (`v = fma(v, 0.5, 0.5)`
with the 0.5s read from a buffer, so nothing folds), over 1,048,576 threads. Each chain settles on exactly
1, so every output is checked to be exactly 16. It is a measured lower bound on
the ALU peak, not a vendor figure.

## How each output is checked

Inputs are k/1024 for integers k in [-1024, 1024), drawn from a fixed
xorshift32 seed. Each is exact in float16 and float32, and every product of two
and every sum of up to 2^20 such products is exact in double, so each reference
below is exact.

| cases | check |
|---|---|
| `launch.*`, `add`, `cpu.vadd`, `peak.*` | bit for bit |
| `fma`, `cpu.saxpy` | each element bit for bit equal to `fmaf(a, x, y)` or to `a * x` rounded and then `+ y` rounded; the result counts which |
| `sum`, `fused`, `cpu.sdot` | two checks, both of which must pass. The timed calls' k/1024 inputs: inside `k u Σ abs(t) + u abs(ref)` of the double reference, u = 2^-24, the first-order bound for any summation order. Then one more, untimed call on sparse integer inputs, checked bit for bit (below) |
| `gemv`, `gemm.*`, `cpu.sgemm` | 256 entries (the four corners and 252 drawn from a fixed seed), each inside `K u_acc Σ abs(a b) + u_out abs(ref)`. For float16 the check tries u_acc = 2^-24 (float32 accumulation) first and then 2^-11, and records which bound held. On the GPU the check then moves entry (0, 0) past twice the looser bound and must reject it, so a check that cannot fail fails the result |

The bounds are first order: `k u` in place of the rigorous
`γ_k = k u / (1 - k u)`, which is larger by about 1e-4 relative at K = 4097 in
float32.

A bound alone cannot catch a wrong reduction at large sizes, because it grows
with `k Σ abs(t)` while the sum of k/1024 inputs grows only as the square root
of k: at 1,048,576 elements the bound is 3.3e4 against a sum of 223, so 0, twice
the sum, minus the sum and the first half alone all pass it. The second input
closes that: x is 0 except about one element in 16, and the first and the last,
which are 1 (for `fused`, x is 0 or 2 and y is 0 or 1). Every term is an integer
and their sum stays under 2^24, so every partial sum in any order is an integer
float32 holds exactly, and the library's result must equal the reference bit
for bit. Each of the four wrong answers fails it (`tests/test_apple.c`).

A failed check exits 1 and the result says `check: fail`.

## The measured ceilings

All from the same hold as the table, with nothing else measuring on the
machine. Other jobs were compiling: the load average was 4.6 to 6.8.

| ceiling | value | from |
|---|---|---|
| GPU stream | 243.2 GB/s | `bm gpu saxpy --compiled --reps 100`: median 0.8277 ms for 16,777,216 elements at 12 bytes |
| GPU float32 FMA | 7.850 TFLOPS | `peak.f32`, median 4.377 ms, GPU mean clock 1381 MHz over the run |
| GPU float16 FMA | 7.912 TFLOPS | `peak.f16`, median 4.343 ms |
| dispatch roundtrip | 80.9 µs | `bm gpu dispatch`, commit to completion handler, 1000 samples |
| our launch floor | 87.5 µs (1), 103 µs (16), 488 µs (256) | `launch.own`: making the buffer, encoding, commit and wait |

The table judges bandwidth against 247 GB/s, the figure `bm gpu saxpy` has
reported since it landed; this hold read 243.2 and earlier ones 248.0. The
float32 peak is 0.97 of 20 cores × 128 lanes × 2 flops × 1578 MHz = 8.08
TFLOPS. The 1578 MHz is the top of the GPU's P-state table (`bm clocks`); the
128 float32 lanes per core is Apple's published figure, not measured here
(inferred). float16 runs at the float32 rate in this kernel.

## The table

One run of `bm apple all --json-out apple.json` took 56 s and produced 144
results. Every output check passed, the integer-input reductions bit for bit.
The load average was 6.26 before the first result and 4.59 before the last,
against 1.8 to 2.35 for the earlier runs below, so CPU rows here read up to
10% slower than in a quiet run; each row has its own. Times are per call: the
median, its 5th and 95th percentiles, and the rate at the median. "ideal" is
the ceiling's time for the same work, "fraction" is ideal over median, and
"saved per call" is median minus ideal. "GPU state" is the GPU P-state the run
spent most time in and its share; "GPU MHz" is the residency-weighted mean
clock (OFF counts as 0). The note column marks three kinds of row:

- **clock**: a GPU result whose GPU spent most of the run below P15 in at least
  one of five runs of `bm apple all` on this machine: this one, a second in the
  same hold, and three earlier the same day (the `gemm.graph0` rows exist only
  in the two runs of this hold). Its time is set by the power governor, not the
  library (see below), so these rows are not ranked. 67 of the 113 GPU rows are
  marked: nearly every result under 1 ms.
- **ANE**: an MPSGraph result whose GPU stayed off while it ran; its work ran
  on the Neural Engine (see the first finding).
- **split**: MPSGraph moved the work into a second command buffer
  (`split_buffers` on every call), so only the caller-side time is valid,
  which is the time these rows use.

`cpu.sgemm` has no measured peak. Its ideal is the larger of its bytes at
229 GB/s and its flops at 3610 GFLOPS, the best `cpu.sgemm` rate in this run
(1000³), so its fractions are against Accelerate's own best (inferred
ceiling). That best moved between 3352 and 3623 GFLOPS across the five runs.

| case | size | median | p5–p95 | rate | ideal | fraction | saved per call | of 273 | check | load | GPU state | GPU MHz | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| peak.f32 | 1048576 | 4.38 ms | 4.38 ms–4.55 ms | 7.85 TFLOPS | - | - | - | - | pass | 6.26 | P15:74% | 1381 |  |
| peak.f16 | 1048576 | 4.34 ms | 4.34 ms–4.34 ms | 7.912 TFLOPS | - | - | - | - | pass | 6.26 | P15:99% | 1568 |  |
| launch.own | 1 | 87.5 µs | 77.9 µs–128 µs | 0.01143 Mops/s | - | - | - | - | pass | 6.26 | P15:99% | 1567 |  |
| launch.own | 16 | 103 µs | 92.9 µs–132 µs | 0.1558 Mops/s | - | - | - | - | pass | 6.26 | P15:72% | 1521 |  |
| launch.own | 256 | 488 µs | 373 µs–593 µs | 0.5249 Mops/s | - | - | - | - | pass | 6.16 | P3:35% | 824 | clock |
| launch.mps | 1 | 96.2 µs | 78.7 µs–121 µs | 0.01039 Mops/s | 87.5 µs | 0.909 | 8.77 µs | - | pass | 6.16 | P1:76% | 390 | clock |
| launch.mps | 16 | 185 µs | 177 µs–212 µs | 0.08664 Mops/s | 103 µs | 0.556 | 82 µs | - | pass | 6.16 | P1:99% | 336 | clock |
| launch.mps | 256 | 1.09 ms | 986 µs–1.58 ms | 0.2344 Mops/s | 488 µs | 0.447 | 605 µs | - | pass | 6.16 | P1:57% | 455 | clock |
| launch.graph | 1 | 105 µs | 92.1 µs–142 µs | 0.009509 Mops/s | 87.5 µs | 0.832 | 17.7 µs | - | pass | 6.16 | P1:84% | 346 | clock |
| launch.graph | 16 | 330 µs | 310 µs–373 µs | 0.04844 Mops/s | 103 µs | 0.311 | 228 µs | - | pass | 6.16 | P1:97% | 327 | clock |
| launch.graph | 256 | 3.89 ms | 3.76 ms–4.16 ms | 0.06583 Mops/s | 488 µs | 0.125 | 3.4 ms | - | pass | 6.16 | P1:59% | 201 | clock |
| add | 1024 | 109 µs | 97.5 µs–145 µs | 0.1124 GB/s | 87.5 µs | 0.800 | 21.8 µs | 0.0004 | pass | 6.16 | P1:96% | 324 | clock |
| add | 65536 | 119 µs | 107 µs–158 µs | 6.62 GB/s | 90.6 µs | 0.763 | 28.1 µs | 0.0243 | pass | 6.16 | P1:97% | 329 | clock |
| add | 1048576 | 205 µs | 192 µs–252 µs | 61.44 GB/s | 138 µs | 0.676 | 66.4 µs | 0.2250 | pass | 6.16 | P1:97% | 329 | clock |
| add | 16777216 | 1.01 ms | 983 µs–1.09 ms | 198.8 GB/s | 903 µs | 0.891 | 110 µs | 0.7282 | pass | 6.16 | P2:18% | 821 | clock |
| add | 67108864 | 3.94 ms | 3.85 ms–4.44 ms | 204.2 GB/s | 3.35 ms | 0.849 | 595 µs | 0.7481 | pass | 6.16 | P15:76% | 1260 | split |
| fma | 1024 | 138 µs | 108 µs–311 µs | 0.08918 GB/s | 87.5 µs | 0.635 | 50.3 µs | 0.0003 | pass | 6.16 | P1:97% | 327 | clock |
| fma | 65536 | 178 µs | 136 µs–303 µs | 4.407 GB/s | 90.6 µs | 0.508 | 87.8 µs | 0.0161 | pass | 6.16 | P1:95% | 322 | clock |
| fma | 1048576 | 277 µs | 220 µs–443 µs | 45.48 GB/s | 138 µs | 0.500 | 138 µs | 0.1666 | pass | 6.16 | P1:97% | 326 | clock |
| fma | 16777216 | 1.21 ms | 1.08 ms–1.75 ms | 166.7 GB/s | 903 µs | 0.748 | 305 µs | 0.6108 | pass | 6.16 | P1:90% | 337 | clock |
| fma | 67108864 | 3.83 ms | 3.71 ms–3.98 ms | 210.3 GB/s | 3.35 ms | 0.874 | 481 µs | 0.7705 | pass | 6.16 | P15:83% | 1363 | split |
| sum | 1024 | 125 µs | 109 µs–209 µs | 0.03265 GB/s | 87.5 µs | 0.697 | 38 µs | 0.0001 | pass | 6.16 | P1:95% | 322 | clock |
| sum | 65536 | 141 µs | 129 µs–178 µs | 1.864 GB/s | 88.5 µs | 0.629 | 52.1 µs | 0.0068 | pass | 6.38 | P1:97% | 329 | clock |
| sum | 1048576 | 168 µs | 156 µs–215 µs | 24.97 GB/s | 104 µs | 0.622 | 63.5 µs | 0.0915 | pass | 6.38 | P1:97% | 328 | clock |
| sum | 16777216 | 463 µs | 435 µs–573 µs | 145.1 GB/s | 359 µs | 0.776 | 103 µs | 0.5315 | pass | 6.38 | P1:96% | 324 | clock |
| sum | 67108864 | 1.28 ms | 1.22 ms–1.55 ms | 209.4 GB/s | 1.17 ms | 0.916 | 108 µs | 0.7671 | pass | 6.38 | P15:42% | 1231 | clock |
| fused | 1024 | 135 µs | 111 µs–193 µs | 0.06089 GB/s | 87.5 µs | 0.650 | 47.1 µs | 0.0002 | pass | 6.38 | P1:96% | 326 | clock |
| fused | 65536 | 146 µs | 132 µs–204 µs | 3.592 GB/s | 89.6 µs | 0.614 | 56.4 µs | 0.0132 | pass | 6.38 | P1:97% | 328 | clock |
| fused | 1048576 | 197 µs | 182 µs–277 µs | 42.56 GB/s | 121 µs | 0.616 | 75.7 µs | 0.1559 | pass | 6.38 | P1:97% | 328 | clock |
| fused | 16777216 | 724 µs | 684 µs–868 µs | 185.5 GB/s | 631 µs | 0.872 | 92.7 µs | 0.6795 | pass | 6.38 | P1:71% | 394 | clock |
| fused | 67108864 | 2.22 ms | 2.21 ms–2.31 ms | 241.6 GB/s | 2.26 ms | 1.018 | -38.9 µs | 0.8850 | pass | 6.38 | P15:82% | 1339 |  |
| gemv | 256x256 | 14.8 µs | 7 µs–15.1 µs | 17.81 GB/s | 1.07 µs | 0.072 | 13.8 µs | 0.0652 | pass | 6.38 | P1:95% | 376 | clock |
| gemv | 1024x1024 | 41.4 µs | 39.8 µs–47.6 µs | 101.6 GB/s | 17 µs | 0.411 | 24.4 µs | 0.3721 | pass | 6.38 | P1:100% | 337 | clock |
| gemv | 4096x4096 | 270 µs | 266 µs–279 µs | 248.7 GB/s | 272 µs | 1.007 | -1.83 µs | 0.9109 | pass | 6.83 | P4:63% | 890 | clock |
| gemv | 8192x8192 | 1.05 ms | 1.04 ms–1.07 ms | 256.5 GB/s | 1.09 ms | 1.039 | -40.4 µs | 0.9397 | pass | 6.83 | P15:88% | 1454 |  |
| gemm.mps.f32 | 64x64x64 | 18.4 µs | 4.88 µs–18.9 µs | 0.02847 TFLOPS | 199 ns | 0.011 | 18.2 µs | 0.0098 | pass | 6.83 | P1:71% | 637 | clock |
| gemm.mps.f32 | 128x128x128 | 27.1 µs | 26.9 µs–27.4 µs | 0.1549 TFLOPS | 796 ns | 0.029 | 26.3 µs | 0.0266 | pass | 6.83 | P1:100% | 338 | clock |
| gemm.mps.f32 | 256x256x256 | 51.9 µs | 50.9 µs–53.2 µs | 0.6468 TFLOPS | 4.27 µs | 0.082 | 47.6 µs | 0.0555 | pass | 6.83 | P1:100% | 337 | clock |
| gemm.mps.f32 | 512x512x512 | 230 µs | 229 µs–232 µs | 1.166 TFLOPS | 34.2 µs | 0.148 | 196 µs | 0.0500 | pass | 6.83 | P1:100% | 336 | clock |
| gemm.mps.f32 | 1024x1024x1024 | 556 µs | 487 µs–559 µs | 3.861 TFLOPS | 274 µs | 0.492 | 283 µs | 0.0829 | pass | 6.83 | P4:65% | 920 | clock |
| gemm.mps.f32 | 2048x2048x2048 | 2.52 ms | 2.52 ms–2.74 ms | 6.825 TFLOPS | 2.19 ms | 0.869 | 329 µs | 0.0732 | pass | 6.83 | P15:82% | 1493 |  |
| gemm.mps.f32 | 4096x4096x4096 | 19.9 ms | 19.9 ms–19.9 ms | 6.9 TFLOPS | 17.5 ms | 0.879 | 2.41 ms | 0.0370 | pass | 6.83 | P15:97% | 1545 |  |
| gemm.mps.f32 | 1x4096x4096 | 295 µs | 293 µs–302 µs | 0.1137 TFLOPS | 272 µs | 0.921 | 23.3 µs | 0.8332 | pass | 6.45 | P1:99% | 335 | clock |
| gemm.mps.f32 | 8x4096x4096 | 648 µs | 365 µs–670 µs | 0.4143 TFLOPS | 273 µs | 0.421 | 375 µs | 0.3809 | pass | 6.45 | P1:68% | 418 | clock |
| gemm.mps.f32 | 4096x3x4096 | 539 µs | 535 µs–544 µs | 0.1869 TFLOPS | 272 µs | 0.505 | 267 µs | 0.4571 | pass | 6.45 | P1:99% | 336 | clock |
| gemm.mps.f32 | 4096x4096x17 | 642 µs | 377 µs–757 µs | 0.888 TFLOPS | 274 µs | 0.426 | 368 µs | 0.3859 | pass | 6.45 | P1:69% | 417 | clock |
| gemm.mps.f32 | 1000x1000x1000 | 484 µs | 373 µs–828 µs | 4.132 TFLOPS | 255 µs | 0.526 | 229 µs | 0.0908 | pass | 6.45 | P2:17% | 959 | clock |
| gemm.mps.f32 | 4097x4097x4097 | 20.9 ms | 20.9 ms–21 ms | 6.581 TFLOPS | 17.5 ms | 0.838 | 3.38 ms | 0.0353 | pass | 6.45 | P15:97% | 1550 |  |
| gemm.mps.f16 | 64x64x64 | 4.75 µs | 4.25 µs–15.8 µs | 0.1104 TFLOPS | 99.5 ns | 0.021 | 4.65 µs | 0.0190 | pass | 6.45 | P15:50% | 1140 | clock |
| gemm.mps.f16 | 128x128x128 | 5.83 µs | 5.5 µs–6.38 µs | 0.7191 TFLOPS | 530 ns | 0.091 | 5.3 µs | 0.0617 | pass | 6.45 | P15:100% | 1576 | clock |
| gemm.mps.f16 | 256x256x256 | 41.2 µs | 9.62 µs–42.1 µs | 0.8134 TFLOPS | 4.24 µs | 0.103 | 37 µs | 0.0349 | pass | 6.01 | P1:66% | 673 | clock |
| gemm.mps.f16 | 512x512x512 | 42.1 µs | 41.8 µs–55.4 µs | 6.372 TFLOPS | 33.9 µs | 0.805 | 8.2 µs | 0.1368 | pass | 6.01 | P15:87% | 1528 | clock |
| gemm.mps.f16 | 1024x1024x1024 | 296 µs | 296 µs–297 µs | 7.243 TFLOPS | 271 µs | 0.915 | 25.1 µs | 0.0777 | pass | 6.01 | P15:99% | 1570 | clock |
| gemm.mps.f16 | 2048x2048x2048 | 2.27 ms | 2.27 ms–2.27 ms | 7.574 TFLOPS | 2.17 ms | 0.957 | 96.7 µs | 0.0406 | pass | 6.01 | P15:99% | 1568 |  |
| gemm.mps.f16 | 4096x4096x4096 | 18.1 ms | 18.1 ms–18.1 ms | 7.594 TFLOPS | 17.4 ms | 0.960 | 727 µs | 0.0204 | pass | 6.01 | P15:97% | 1549 |  |
| gemm.mps.f16 | 1x4096x4096 | 134 µs | 131 µs–138 µs | 0.2499 TFLOPS | 136 µs | 1.012 | -1.66 µs | 0.9160 | pass | 6.01 | P15:96% | 1548 | clock |
| gemm.mps.f16 | 8x4096x4096 | 203 µs | 164 µs–475 µs | 1.322 TFLOPS | 136 µs | 0.672 | 66.6 µs | 0.6078 | pass | 6.01 | P1:35% | 842 | clock |
| gemm.mps.f16 | 4096x3x4096 | 131 µs | 129 µs–136 µs | 0.7706 TFLOPS | 136 µs | 1.042 | -5.42 µs | 0.9423 | pass | 6.01 | P15:96% | 1526 | clock |
| gemm.mps.f16 | 4096x4096x17 | 158 µs | 158 µs–159 µs | 3.61 TFLOPS | 137 µs | 0.867 | 21 µs | 0.7844 | pass | 6.01 | P15:99% | 1567 | clock |
| gemm.mps.f16 | 1000x1000x1000 | 286 µs | 284 µs–288 µs | 7.001 TFLOPS | 253 µs | 0.885 | 32.9 µs | 0.0769 | pass | 6.01 | P15:99% | 1569 | clock |
| gemm.mps.f16 | 4097x4097x4097 | 19.1 ms | 19 ms–19.2 ms | 7.219 TFLOPS | 17.4 ms | 0.912 | 1.67 ms | 0.0194 | pass | 5.77 | P15:97% | 1548 |  |
| gemm.graph.f32 | 64x64x64 | 116 µs | 95.7 µs–140 µs | 0.004534 TFLOPS | 87.7 µs | 0.758 | 28 µs | 0.0016 | pass | 5.77 | P15:96% | 1520 |  |
| gemm.graph.f32 | 128x128x128 | 115 µs | 99.6 µs–126 µs | 0.03647 TFLOPS | 88.3 µs | 0.767 | 26.7 µs | 0.0063 | pass | 5.77 | P15:97% | 1535 |  |
| gemm.graph.f32 | 256x256x256 | 119 µs | 104 µs–165 µs | 0.2826 TFLOPS | 91.7 µs | 0.772 | 27 µs | 0.0243 | pass | 5.77 | P15:17% | 1095 | clock |
| gemm.graph.f32 | 512x512x512 | 341 µs | 334 µs–364 µs | 0.7863 TFLOPS | 122 µs | 0.356 | 220 µs | 0.0338 | pass | 5.77 | P1:97% | 329 | clock |
| gemm.graph.f32 | 1024x1024x1024 | 606 µs | 578 µs–699 µs | 3.542 TFLOPS | 361 µs | 0.596 | 245 µs | 0.0760 | pass | 5.77 | P6:49% | 1034 | clock |
| gemm.graph.f32 | 2048x2048x2048 | 2.68 ms | 2.66 ms–2.78 ms | 6.421 TFLOPS | 2.28 ms | 0.851 | 400 µs | 0.0689 | pass | 5.77 | P15:84% | 1498 |  |
| gemm.graph.f32 | 4096x4096x4096 | 20.1 ms | 20.1 ms–20.2 ms | 6.825 TFLOPS | 17.6 ms | 0.874 | 2.54 ms | 0.0366 | pass | 5.77 | P15:91% | 1501 |  |
| gemm.graph.f32 | 1x4096x4096 | 425 µs | 408 µs–494 µs | 0.07896 TFLOPS | 359 µs | 0.846 | 65.7 µs | 0.5787 | pass | 5.77 | P15:86% | 1393 | clock |
| gemm.graph.f32 | 8x4096x4096 | 448 µs | 436 µs–526 µs | 0.5992 TFLOPS | 360 µs | 0.804 | 87.7 µs | 0.5509 | pass | 5.77 | P15:86% | 1439 | clock |
| gemm.graph.f32 | 4096x3x4096 | 402 µs | 388 µs–472 µs | 0.2505 TFLOPS | 360 µs | 0.895 | 42.2 µs | 0.6127 | pass | 5.77 | P15:89% | 1442 | clock |
| gemm.graph.f32 | 4096x4096x17 | 437 µs | 417 µs–456 µs | 1.305 TFLOPS | 361 µs | 0.827 | 75.8 µs | 0.5670 | pass | 5.77 | P15:94% | 1526 | clock |
| gemm.graph.f32 | 1000x1000x1000 | 487 µs | 468 µs–505 µs | 4.106 TFLOPS | 342 µs | 0.703 | 145 µs | 0.0902 | pass | 5.77 | P15:97% | 1534 | clock |
| gemm.graph.f32 | 4097x4097x4097 | 21.5 ms | 21.4 ms–21.6 ms | 6.403 TFLOPS | 17.6 ms | 0.820 | 3.87 ms | 0.0343 | pass | 5.77 | P15:97% | 1539 |  |
| gemm.graph.f16 | 64x64x64 | 119 µs | 106 µs–144 µs | 0.004417 TFLOPS | 87.6 µs | 0.738 | 31.2 µs | 0.0008 | pass | 5.47 | OFF:100% | 0 | ANE |
| gemm.graph.f16 | 128x128x128 | 116 µs | 101 µs–126 µs | 0.03617 TFLOPS | 88 µs | 0.759 | 28 µs | 0.0031 | pass | 5.47 | OFF:100% | 0 | ANE |
| gemm.graph.f16 | 256x256x256 | 119 µs | 108 µs–130 µs | 0.2812 TFLOPS | 91.7 µs | 0.768 | 27.6 µs | 0.0121 | pass | 5.47 | OFF:100% | 0 | ANE |
| gemm.graph.f16 | 512x512x512 | 213 µs | 190 µs–233 µs | 1.259 TFLOPS | 121 µs | 0.569 | 91.8 µs | 0.0270 | pass | 5.47 | OFF:100% | 0 | ANE |
| gemm.graph.f16 | 1024x1024x1024 | 804 µs | 774 µs–825 µs | 2.672 TFLOPS | 359 µs | 0.447 | 445 µs | 0.0287 | pass | 5.47 | OFF:100% | 0 | ANE |
| gemm.graph.f16 | 2048x2048x2048 | 5.58 ms | 5.56 ms–5.66 ms | 3.078 TFLOPS | 2.26 ms | 0.405 | 3.32 ms | 0.0165 | pass | 5.47 | OFF:100% | 0 | ANE |
| gemm.graph.f16 | 4096x4096x4096 | 49.5 ms | 49.1 ms–49.7 ms | 2.775 TFLOPS | 17.5 ms | 0.352 | 32.1 ms | 0.0074 | pass | 5.47 | OFF:100% | 0 | ANE |
| gemm.graph.f16 | 1x4096x4096 | 285 µs | 272 µs–337 µs | 0.1176 TFLOPS | 223 µs | 0.783 | 61.9 µs | 0.4311 | pass | 5.47 | P15:80% | 1340 | clock |
| gemm.graph.f16 | 8x4096x4096 | 313 µs | 293 µs–328 µs | 0.8573 TFLOPS | 224 µs | 0.715 | 89.3 µs | 0.3941 | pass | 5.47 | P15:89% | 1432 | clock |
| gemm.graph.f16 | 4096x3x4096 | 281 µs | 268 µs–368 µs | 0.3578 TFLOPS | 224 µs | 0.794 | 57.8 µs | 0.4375 | pass | 5.47 | P15:86% | 1396 | clock |
| gemm.graph.f16 | 4096x4096x17 | 323 µs | 301 µs–336 µs | 1.766 TFLOPS | 224 µs | 0.695 | 98.5 µs | 0.3837 | pass | 5.47 | P15:96% | 1520 | clock |
| gemm.graph.f16 | 1000x1000x1000 | 1.29 ms | 1.23 ms–1.37 ms | 1.548 TFLOPS | 340 µs | 0.263 | 952 µs | 0.0170 | pass | 5.47 | P15:94% | 1483 | clock |
| gemm.graph.f16 | 4097x4097x4097 | 59.9 ms | 59 ms–70.9 ms | 2.298 TFLOPS | 17.5 ms | 0.292 | 42.4 ms | 0.0062 | pass | 5.47 | OFF:91% | 115 | ANE |
| gemm.graph0.f32 | 64x64x64 | 120 µs | 105 µs–143 µs | 0.004381 TFLOPS | 87.7 µs | 0.733 | 32 µs | 0.0015 | pass | 5.03 | P15:93% | 1547 |  |
| gemm.graph0.f32 | 128x128x128 | 121 µs | 106 µs–126 µs | 0.03478 TFLOPS | 88.3 µs | 0.732 | 32.3 µs | 0.0060 | pass | 5.03 | P15:98% | 1554 |  |
| gemm.graph0.f32 | 256x256x256 | 130 µs | 105 µs–136 µs | 0.2591 TFLOPS | 91.7 µs | 0.708 | 37.8 µs | 0.0222 | pass | 5.03 | P15:97% | 1540 |  |
| gemm.graph0.f32 | 512x512x512 | 158 µs | 154 µs–163 µs | 1.695 TFLOPS | 122 µs | 0.768 | 36.7 µs | 0.0728 | pass | 5.03 | P15:98% | 1553 |  |
| gemm.graph0.f32 | 1024x1024x1024 | 454 µs | 441 µs–477 µs | 4.734 TFLOPS | 361 µs | 0.796 | 92.6 µs | 0.1016 | pass | 5.03 | P15:98% | 1553 | clock |
| gemm.graph0.f32 | 2048x2048x2048 | 2.73 ms | 2.7 ms–2.79 ms | 6.287 TFLOPS | 2.28 ms | 0.833 | 457 µs | 0.0675 | pass | 5.03 | P15:98% | 1554 |  |
| gemm.graph0.f32 | 4096x4096x4096 | 20.2 ms | 20.1 ms–20.3 ms | 6.8 TFLOPS | 17.6 ms | 0.871 | 2.62 ms | 0.0365 | pass | 5.03 | P15:96% | 1538 |  |
| gemm.graph0.f32 | 1x4096x4096 | 427 µs | 412 µs–521 µs | 0.07865 TFLOPS | 359 µs | 0.842 | 67.3 µs | 0.5765 | pass | 5.03 | P1:98% | 333 | clock |
| gemm.graph0.f32 | 8x4096x4096 | 501 µs | 482 µs–837 µs | 0.5359 TFLOPS | 360 µs | 0.719 | 141 µs | 0.4927 | pass | 5.03 | P2:55% | 485 | clock |
| gemm.graph0.f32 | 4096x3x4096 | 615 µs | 392 µs–847 µs | 0.1637 TFLOPS | 360 µs | 0.585 | 255 µs | 0.4005 | pass | 5.03 | P1:64% | 535 | clock |
| gemm.graph0.f32 | 4096x4096x17 | 425 µs | 410 µs–456 µs | 1.342 TFLOPS | 361 µs | 0.850 | 63.8 µs | 0.5830 | pass | 5.03 | P15:97% | 1545 |  |
| gemm.graph0.f32 | 1000x1000x1000 | 473 µs | 463 µs–510 µs | 4.226 TFLOPS | 342 µs | 0.723 | 131 µs | 0.0929 | pass | 5.03 | P15:98% | 1554 |  |
| gemm.graph0.f32 | 4097x4097x4097 | 21.5 ms | 21.4 ms–21.5 ms | 6.409 TFLOPS | 17.6 ms | 0.821 | 3.85 ms | 0.0344 | pass | 4.87 | P15:97% | 1542 |  |
| gemm.graph0.f16 | 64x64x64 | 121 µs | 94.1 µs–154 µs | 0.004317 TFLOPS | 87.6 µs | 0.721 | 33.9 µs | 0.0007 | pass | 4.87 | P15:98% | 1549 |  |
| gemm.graph0.f16 | 128x128x128 | 121 µs | 92.9 µs–126 µs | 0.0348 TFLOPS | 88 µs | 0.730 | 32.6 µs | 0.0030 | pass | 4.87 | P15:98% | 1553 |  |
| gemm.graph0.f16 | 256x256x256 | 127 µs | 111 µs–133 µs | 0.2636 TFLOPS | 91.7 µs | 0.720 | 35.6 µs | 0.0113 | pass | 4.87 | P15:98% | 1553 |  |
| gemm.graph0.f16 | 512x512x512 | 160 µs | 144 µs–166 µs | 1.675 TFLOPS | 121 µs | 0.757 | 38.9 µs | 0.0359 | pass | 4.87 | P15:98% | 1553 |  |
| gemm.graph0.f16 | 1024x1024x1024 | 418 µs | 392 µs–445 µs | 5.143 TFLOPS | 359 µs | 0.859 | 58.7 µs | 0.0552 | pass | 4.87 | P15:98% | 1552 |  |
| gemm.graph0.f16 | 2048x2048x2048 | 2.48 ms | 2.44 ms–2.53 ms | 6.934 TFLOPS | 2.26 ms | 0.912 | 219 µs | 0.0372 | pass | 4.87 | P15:98% | 1553 |  |
| gemm.graph0.f16 | 4096x4096x4096 | 18.3 ms | 18.3 ms–18.4 ms | 7.506 TFLOPS | 17.5 ms | 0.954 | 852 µs | 0.0201 | pass | 4.87 | P15:96% | 1537 |  |
| gemm.graph0.f16 | 1x4096x4096 | 292 µs | 263 µs–400 µs | 0.1149 TFLOPS | 223 µs | 0.765 | 68.6 µs | 0.4212 | pass | 4.87 | P1:52% | 510 | clock |
| gemm.graph0.f16 | 8x4096x4096 | 320 µs | 308 µs–427 µs | 0.8396 TFLOPS | 224 µs | 0.700 | 95.9 µs | 0.3859 | pass | 4.87 | P15:82% | 1407 |  |
| gemm.graph0.f16 | 4096x3x4096 | 278 µs | 252 µs–295 µs | 0.3615 TFLOPS | 224 µs | 0.803 | 55 µs | 0.4420 | pass | 4.87 | P15:69% | 1401 |  |
| gemm.graph0.f16 | 4096x4096x17 | 880 µs | 413 µs–953 µs | 0.6481 TFLOPS | 224 µs | 0.255 | 656 µs | 0.1408 | pass | 4.87 | P1:84% | 385 | clock |
| gemm.graph0.f16 | 1000x1000x1000 | 626 µs | 504 µs–918 µs | 3.196 TFLOPS | 340 µs | 0.544 | 286 µs | 0.0351 | pass | 4.87 | P2:21% | 837 | clock |
| gemm.graph0.f16 | 4097x4097x4097 | 22.6 ms | 21.7 ms–25.2 ms | 6.083 TFLOPS | 17.5 ms | 0.773 | 5.14 ms | 0.0163 | pass | 4.87 | P15:97% | 1545 |  |
| cpu.saxpy | 16 | 3.76 ns | 3.75 ns–3.97 ns | 51.09 GB/s | 0.8 ns | 0.223 | 2.9 ns | 0.1871 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.saxpy | 1024 | 30 ns | 29.3 ns–38.4 ns | 410.2 GB/s | 53.7 ns | 1.791 | -23.7 ns | 1.5027 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.saxpy | 65536 | 1.25 µs | 1.21 µs–1.5 µs | 629.1 GB/s | 3.43 µs | 2.747 | -2.18 µs | 2.3046 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.saxpy | 1048576 | 21.4 µs | 19.6 µs–26.6 µs | 589.4 GB/s | 54.9 µs | 2.574 | -33.6 µs | 2.1588 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.saxpy | 16777216 | 1.41 ms | 1.31 ms–1.57 ms | 143 GB/s | 879 µs | 0.625 | 528 µs | 0.5239 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.saxpy | 67108864 | 5.34 ms | 5.09 ms–6.26 ms | 150.9 GB/s | 3.52 ms | 0.659 | 1.82 ms | 0.5528 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sdot | 16 | 4.16 ns | 3.96 ns–5.06 ns | 30.73 GB/s | 0.6 ns | 0.134 | 3.6 ns | 0.1126 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sdot | 1024 | 50.8 ns | 48.8 ns–63.1 ns | 161.3 GB/s | 35.8 ns | 0.705 | 15 ns | 0.5909 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sdot | 65536 | 750 ns | 708 ns–916 ns | 699.1 GB/s | 2.29 µs | 3.053 | -1.54 µs | 2.5606 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sdot | 1048576 | 10.5 µs | 9.79 µs–12 µs | 800.8 GB/s | 36.6 µs | 3.497 | -26.2 µs | 2.9334 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sdot | 16777216 | 990 µs | 901 µs–1.19 ms | 135.6 GB/s | 586 µs | 0.592 | 404 µs | 0.4966 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sdot | 67108864 | 3.79 ms | 3.52 ms–3.99 ms | 141.6 GB/s | 2.34 ms | 0.618 | 1.45 ms | 0.5186 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.vadd | 16 | 3.57 ns | 3.22 ns–4.33 ns | 53.77 GB/s | 0.8 ns | 0.235 | 2.7 ns | 0.1970 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.vadd | 1024 | 50.1 ns | 48.5 ns–52.1 ns | 245.1 GB/s | 53.7 ns | 1.071 | -3.5 ns | 0.8980 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.vadd | 65536 | 1.75 µs | 1.68 µs–2.21 µs | 449.4 GB/s | 3.43 µs | 1.962 | -1.68 µs | 1.6461 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.vadd | 1048576 | 28.3 µs | 25.4 µs–33.2 µs | 445.1 GB/s | 54.9 µs | 1.944 | -26.7 µs | 1.6305 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.vadd | 16777216 | 1.95 ms | 1.88 ms–2.31 ms | 103.1 GB/s | 879 µs | 0.450 | 1.07 ms | 0.3776 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.vadd | 67108864 | 7.88 ms | 7.55 ms–9.04 ms | 102.2 GB/s | 3.52 ms | 0.446 | 4.36 ms | 0.3744 | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sgemm | 64x64x64 | 516 ns | 495 ns–641 ns | 1017 GFLOPS | 215 ns | 0.416 | 301 ns | - | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sgemm | 128x128x128 | 2.83 µs | 2.67 µs–3.25 µs | 1481 GFLOPS | 1.16 µs | 0.410 | 1.67 µs | - | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sgemm | 256x256x256 | 19.7 µs | 18.8 µs–20.8 µs | 1705 GFLOPS | 9.29 µs | 0.472 | 10.4 µs | - | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sgemm | 512x512x512 | 99.6 µs | 91.1 µs–140 µs | 2694 GFLOPS | 74.4 µs | 0.746 | 25.3 µs | - | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sgemm | 1024x1024x1024 | 698 µs | 672 µs–849 µs | 3075 GFLOPS | 595 µs | 0.852 | 103 µs | - | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sgemm | 2048x2048x2048 | 5.65 ms | 5.44 ms–6.69 ms | 3038 GFLOPS | 4.76 ms | 0.842 | 896 µs | - | pass | 4.56 | OFF:100% | 0 |  |
| cpu.sgemm | 4096x4096x4096 | 47.7 ms | 43.5 ms–57.4 ms | 2880 GFLOPS | 38.1 ms | 0.798 | 9.65 ms | - | pass | 4.59 | OFF:100% | 0 |  |
| cpu.sgemm | 1x4096x4096 | 327 µs | 320 µs–336 µs | 102.7 GFLOPS | 293 µs | 0.897 | 33.6 µs | - | pass | 4.59 | OFF:100% | 0 |  |
| cpu.sgemm | 8x4096x4096 | 1.44 ms | 1.41 ms–1.49 ms | 185.9 GFLOPS | 294 µs | 0.204 | 1.15 ms | - | pass | 4.59 | OFF:100% | 0 |  |
| cpu.sgemm | 4096x3x4096 | 1.64 ms | 1.62 ms–1.74 ms | 61.56 GFLOPS | 293 µs | 0.179 | 1.34 ms | - | pass | 4.59 | OFF:100% | 0 |  |
| cpu.sgemm | 4096x4096x17 | 1.04 ms | 977 µs–1.07 ms | 550.1 GFLOPS | 295 µs | 0.285 | 742 µs | - | pass | 4.59 | OFF:100% | 0 |  |
| cpu.sgemm | 1000x1000x1000 | 554 µs | 552 µs–602 µs | 3610 GFLOPS | 554 µs | 1.000 | 0 ns | - | pass | 4.59 | OFF:100% | 0 |  |
| cpu.sgemm | 4097x4097x4097 | 50.5 ms | 43.6 ms–51.2 ms | 2724 GFLOPS | 38.1 ms | 0.755 | 12.4 ms | - | pass | 4.59 | OFF:100% | 0 |  |

## The default MPSGraph placement: a setting, not a kernel gap

At its default optimization level MPSGraph runs square float16 matrix products
on the Neural Engine. At 4096³ the default graph takes 49.5 ms (2.78 TFLOPS);
the same graph compiled at `MPSGraphOptimizationLevel0` takes 18.3 ms
(7.51 TFLOPS), and `MPSMatrixMultiplication` 18.1 ms. For every square size
from 64³ to 4096³ the default graph's command buffer had a GPU time of 0 to
42 ns (up to 167 ns in earlier runs), the GPU sat in OFF for the whole run,
and the output still passed its check inside the float32-accumulation bound.
Under `powermetrics` (250 ms samples) the default 4096³ graph drew 4.12 to
4.17 W on the Neural Engine and 0 mW on the GPU; at Level0 the GPU drew 29.5 to
30.5 W and the Neural Engine 0 to 4 mW. A 20-call default run used 0.16 s user
and 0.15 s system CPU, 0.31 s in all, over 1.8 s.

This is documented behaviour. The SDK header
`MetalPerformanceShadersGraph.framework/Headers/MPSGraph.h` describes
`MPSGraphOptimizationLevel1` as using "the placement pass to dispatch across
different HW blocks like the NeuralEngine and CPU along with the GPU" and
Level0 as "core optimizations only" (lines 39 to 41), and gives Level1 as the
default of `MPSGraphCompilationDescriptor.optimizationLevel` (lines 125 and
126). A caller gets the GPU speed by setting that one property on the
execution descriptor's compilation descriptor, as the `gemm.graph0` cases do;
no kernel of ours is needed for it. Level0 changes nothing for float32
(21.5 ms either way at 4097³), and the skinny float16 shapes and 1000³ stay on
the GPU at either level.

The ranking below therefore takes the Level0 rows as MPSGraph's best and leaves
the default float16 rows out. What is left for a float16 kernel is small: MPS
reaches 0.96 of `peak.f16` at 4096³ (18.1 ms against 17.4 ms ideal, 0.73 ms),
and 0.91 at 4097³ (1.67 ms).

## The ten largest gaps

Each case's largest saving per call in the table run, MPSGraph at its faster
level, rows marked clock left out, ranked by time saved. "median over runs"
and "saved over runs" are the lowest and highest across the runs that have the
row (count in brackets): the two runs of this hold and, for every case but
`gemm.graph0`, the three earlier ones.

| rank | case | size | Apple | ideal | fraction | saved per call | GPU state | median over runs | saved over runs |
|---|---|---|---|---|---|---|---|---|---|
| 1 | cpu.sgemm | 4097x4097x4097 | 50.5 ms | 38.1 ms | 0.755 | 12.4 ms | OFF:100% | 43.6 ms–50.8 ms (5) | 5.68 ms–12.4 ms |
| 2 | gemm.graph0.f16 | 4097x4097x4097 | 22.6 ms | 17.5 ms | 0.773 | 5.14 ms | P15:97% | 22.1 ms–22.6 ms (2) | 4.66 ms–5.14 ms |
| 3 | cpu.vadd | 67108864 | 7.88 ms | 3.52 ms | 0.446 | 4.36 ms | OFF:100% | 7.14 ms–8.34 ms (5) | 3.63 ms–4.82 ms |
| 4 | gemm.graph0.f32 | 4097x4097x4097 | 21.5 ms | 17.6 ms | 0.821 | 3.85 ms | P15:97% | 21.5 ms–21.5 ms (2) | 3.85 ms–3.85 ms |
| 5 | gemm.mps.f32 | 4097x4097x4097 | 20.9 ms | 17.5 ms | 0.838 | 3.38 ms | P15:97% | 20.9 ms–20.9 ms (5) | 3.37 ms–3.4 ms |
| 6 | cpu.saxpy | 67108864 | 5.34 ms | 3.52 ms | 0.659 | 1.82 ms | OFF:100% | 4.85 ms–5.34 ms (5) | 1.34 ms–1.82 ms |
| 7 | gemm.mps.f16 | 4097x4097x4097 | 19.1 ms | 17.4 ms | 0.912 | 1.67 ms | P15:97% | 19 ms–19.2 ms (5) | 1.64 ms–1.85 ms |
| 8 | cpu.sdot | 67108864 | 3.79 ms | 2.34 ms | 0.618 | 1.45 ms | OFF:100% | 3.54 ms–4.08 ms (5) | 1.2 ms–1.74 ms |
| 9 | add | 67108864 | 3.94 ms | 3.35 ms | 0.849 | 595 µs | P15:76% | 3.62 ms–4.08 ms (5) | 251 µs–739 µs |
| 10 | fma | 67108864 | 3.83 ms | 3.35 ms | 0.874 | 481 µs | P15:83% | 3.61 ms–3.88 ms (5) | 243 µs–526 µs |

### 1. Accelerate's large square sgemm, against an inferred ceiling

`cblas_sgemm` peaks at 3610 GFLOPS at 1000³ in this run, then reaches 2880 at
4096³ and 2724 at 4097³. Against its own best that is 9.7 ms and 12.4 ms a call.
Both the ceiling and the time move: 4097³ took 43.6 to 50.8 ms across the five
runs, so its saving ranges from 5.7 to 12.4 ms, and the best rate it is judged
against moved from 3352 to 3623 GFLOPS. It ranks first in this run and would
rank first or second at the low end of its range, but it rests on an inferred
ceiling and moves by 2× between runs, so treat it as unconfirmed until a CPU
matrix peak is measured. An earlier probe read process CPU at 2.6 to 2.8 times
wall for these sizes, and 1553 GFLOPS at 4096³ with Accelerate's threading off.

### 2. MPSGraph float16 at Level0, one row and column past a power of two

At Level0 MPSGraph keeps float16 on the GPU, and at 4096³ it is within 1% of
MPS (18.3 against 18.1 ms). At 4097³ it takes 22.1 to 22.6 ms against MPS's
19.1 ms and an ideal of 17.5 ms, so the odd edge costs the graph 3 ms more than
it costs MPS. To win: the same float16 kernel as MPS at 4096³ with an edge path
that does not slow the whole product; against MPS itself the margin is 1.7 ms.

### 3. vDSP_vadd and the level-1 BLAS use one thread

At 67,108,864 elements `vDSP_vadd` streams 102 GB/s in this run (104.8 to
113 GB/s in quieter runs), `cblas_sdot` 142 GB/s and `cblas_saxpy` 151 GB/s,
against 229 GB/s for 10 threads. Each used one core (`vDSP_vadd`: 1.73 s user
for 1.86 s real in an earlier run). The calls themselves are fast: with the
arrays in cache (65,536 to 1,048,576 elements) they pass the DRAM ceiling by
1.9 to 3.5 times. Only DRAM-sized arrays lose, 3.6 to 4.8 ms per `vDSP_vadd` at 64M
elements across the five runs. To win: split the array across P cores once it
is larger than the caches. `cblas_saxpy` on one thread already beats the
118 GB/s that `bm mem`'s single-thread triad reaches, so a threaded version
should start from its inner loop, not from ours.

### 4. MPSGraph float32 matmul is MPS's kernel plus a call

MPSGraph's float32 product stays on the GPU at P15 at either level, 21.5 ms at
4097³ against MPS's 20.9 ms; its caller-side time adds the commit and wait.
At 4097³ it reaches 6.41 TFLOPS, 0.82 of `peak.f32`, so 3.9 ms a call is the
kernel, not the graph. To win: the same kernel as gap 5.

### 5. MPS float32 GEMM stops at 0.88 of the FMA peak

`MPSMatrixMultiplication` reaches 6.90 TFLOPS at 4096³ (0.88 of `peak.f32`)
and 6.58 TFLOPS at 4097³ (0.84), in all five runs within 0.2%. The same API in
float16 reaches 7.59 TFLOPS at 4096³ (0.96 of `peak.f16`), and the two peaks
are the same rate, so the float32 kernel's missing 12% is not the arithmetic
units. Twice-wide operands loading through the same caches is the likely cost
(inferred, not measured). To win: a float32 GEMM above 7.1 TFLOPS at 4096³ and
the same at 4097³. The margin is narrow: 12% at best.

### 6 to 10

`cblas_saxpy` and `cblas_sdot` at 64M are gap 3 again. `gemm.mps.f16` at 4097³
is the float16 edge in gap 2, judged against MPS itself. `add` and `fma` at 64M
are MPSGraph at 0.85 to 0.93 of the stream ceiling; their savings move from
0.24 to 0.74 ms between runs with the GPU state, so they are near the
governor's noise.

### The skinny sgemm shapes

They rank below the top ten by time but are the clean CPU target, because they
are bandwidth-bound and need no inferred peak. 4096×3×4096 takes 1.64 ms
(41 GB/s over the 64 MiB A) on one thread: `ps -M` lists one thread and the
process used 0.78 s user over 0.87 s real. 8×4096×4096 (1.44 ms) and
4096×4096×17 (1.04 ms) run on two worker threads: `ps -M` lists three, and
process CPU over wall reads 1.5 to 1.6 here and 1.97 in an earlier probe that
left out setup. All three are against about 0.29 ms at 229 GB/s. To win: split
M (or N) across the P cores, which the CPU stream shows reaches 229 GB/s with
10 threads.

## What a kernel of ours has to beat

In order of measured headroom, with the setting above applied first:

1. A threaded level-1 stream on the CPU (`vDSP_vadd`, `cblas_saxpy`,
   `cblas_sdot` at DRAM sizes): about 2× on one thread's rate.
2. Skinny sgemm on the CPU, N = 3 first: about 5.6× from one thread to 229 GB/s.
3. A float32 GPU GEMM above MPS's 0.88 of `peak.f32`: at most 12%.
4. A float16 GPU GEMM: MPS is at 0.96 of `peak.f16`, so the margin is about
   4% at 4096³ and 9% at 4097³.
5. Large square sgemm only once a CPU matrix peak is measured.

## What else the run shows

**Launch cost per call.** One MPS or MPSGraph call per command buffer costs
about what one dispatch of our own does. Batched, the difference is the CPU
encode: from 1 to 256 calls per buffer, `launch.graph` adds about 15 µs per
encode in this run (12.2 µs in a quieter one), so 256 graph encodes take
3.9 ms. In this run the GPU sat mostly at P1 to P3 for `launch.mps` and
`launch.graph` and for `launch.own` at 256, so those rows are marked clock and
not ranked.

**The power governor decides sub-millisecond GPU results.** A sample here is
one command buffer committed and waited on, so the GPU idles between samples
and its governor picks the clock. Across the five runs the same row moved by
up to 4.6× with the GPU state alone (`gemm.mps.f32` at 512³: 50.5 µs at P15 in
one run, 231 µs at P1 in another), and it hits different rows in each run. A
kernel of ours would see the same governor, so rows marked clock are not gaps.
Comparing two kernels at these sizes needs both runs at the same state, or
back-to-back buffers that keep the GPU busy.

**Reads go faster than 247 GB/s.** `MPSMatrixVectorMultiplication` reads an
8192×8192 matrix at 256.5 GB/s, 0.94 of 273, past the 247 GB/s that saxpy's two
reads and one write reach. A stream that only reads has a higher ceiling than
the one the table uses, so GEMV's negative savings mean "at or past the read
ceiling", and the read ceiling itself is unmeasured.

**MPSGraph fuses the multiply-add-sum.** `fused`, `sum(0.5 * x + y)`, reaches
241.6 GB/s caller-side at 64M elements, past the one-pass ideal: MPSGraph does
not write the intermediate. The fusion case has no gap at large sizes; under
1M elements its time is the launch.

**Caches beat the DRAM ceilings.** CPU rows from 1,024 to 1,048,576 elements
pass their bandwidth ceilings (fractions above 1, negative savings), because
the arrays stay in cache. The DRAM ceilings say nothing about those sizes; the
table reports them as measured.

## What is inferred, not measured

- The 128 float32 lanes per GPU core in the 8.08 TFLOPS figure.
- `cpu.sgemm`'s ceiling: Accelerate's own best rate in the sweep, which itself
  moved 8% between runs.
- That the 4097³ default graph's GPU time (56.4 ms, with the GPU OFF for 91% of
  the run) is the buffer waiting on the Neural Engine.
- Why `cblas_sgemm` slows past 2048³, and why MPS float32 GEMM stops at 0.88.
