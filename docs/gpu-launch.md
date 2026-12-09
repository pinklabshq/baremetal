# The GPU launch floor, chains of small ops, and what a call costs a caller

Measured on this Mac (M4 Pro, 20-core G16 GPU, macOS 27.2), with `bm vs` and
`bm apple`. Every number is a median of five alternating sweeps unless it says
otherwise, every result carries a clocks snapshot, and every output was
checked: ours bit for bit against a CPU reference, Apple's inside the bound its
own rounding order allows.

## What a call costs

A call to a GPU library is four things: an encode, a commit, the GPU's work,
and the wait for the result. `bm gpu dispatch` measured the whole round trip of
one empty dispatch at 96.6 µs and split it: the GPU's own part is a few
microseconds, so the rest is the CPU side of submitting and waiting.

`bm apple` measures a call by its GPU timestamps and, for the same call, from
the clock before the command buffer is made to the return of its wait. At a
load average of 2.5, 200 samples per case, one 1-element add:

| call | wall (the caller's wait) | GPU time |
|---|---|---|
| own kernel, `waitUntilCompleted` | 86.1 µs | 6.9 µs |
| own kernel, spin on a shared event | 56.0 µs | below one timestamp |
| MPSMatrixSum of two 1x1 matrices | 93.3 µs | 9.5 µs |
| MPSGraph add of 1 element | 95.5 µs | 7.1 µs |

So the wait on a semaphore costs about 30 µs of a round trip the GPU spends 7
µs of. Spinning on the shared event the command buffer signals gives that back,
35% off the call; it spends a core to do it, which is why every round trip below
is reported beside the process's CPU time per call.

The other half of the floor is everything a fresh path sets up: a command
queue is about 10 µs to make and a pipeline several hundred. `bm_submit` keeps
one device, one queue, one event, every pipeline it compiled and every buffer it
handed out, so a second call and a thousandth cost the encode and the submit.

## One tiny op

`bm vs gpu.tiny` at n = 1. Base is Apple's fastest public call of the two that
compute an add, each side timed end to end with its own buffers and its own
trial of both ways of waiting.

| mode | Apple's best | ours | ratio (Apple / ours) |
|---|---|---|---|
| hot | MPSGraph 78.7 µs | 72.2 µs | 1.090 |
| cold | 74.7 µs | 70.0 µs | 1.067 |

Ours is ahead by 9% hot and 7% cold, on a case where neither side is anywhere
near the GPU's work: at this size the call is the launch and nothing else. The
sweep spread was 0.935 to 1.110, so the win is thin. An earlier run at load
average 6.8 measured the same two pieces at 0.973 hot and 1.092 cold, the same
tie with the sign the other way, which is what a difference this small is worth
on a busy machine.

## A chain of sixteen elementwise ops

`bm vs gpu.chain.16` runs add, multiply, fma and max against the same y, four
times over, on 1K, 64K and 1M float32 values. Ours is one fused kernel: the
running value stays in a register, one pass over the two inputs and the output.
Apple's is MPSGraph's graph of the same sixteen operations, which its optimizer
fuses into one pass of its own.

| values | MPSGraph | ours fused | ratio | MPSGraph per op |
|---|---|---|---|---|
| 1024 | 70.4 µs | 80.2 µs | 0.878 | 4.4 µs |
| 65536 | 80.8 µs | 101.8 µs | 0.794 | 5.05 µs |
| 1048576 | 178.3 µs | 458.4 µs | 0.389 | 11.1 µs |

The 5x win this was expected to find is not there, and the reason is the
premise: an earlier unit measured 12.2 µs per MPSGraph *encode*, and a chain
built as sixteen encodes would indeed cost ~195 µs. MPSGraph does not pay that.
A chain handed to it as one graph is one encode of sixteen operations, and it
comes back in 70 to 180 µs, which is our fused kernel's neighbourhood at small
sizes and better than it at 1M values.

Where the fused kernel does win by a lot is against the other way to run the
same chain, one dispatch per op in one command buffer:

| values | one kernel per op | ours fused | ratio |
|---|---|---|---|
| 1024 | 132.8 µs | 80.4 µs | 1.65 |
| 65536 | 189.7 µs | 102.8 µs | 1.85 |
| 1048576 | 470.9 µs | 154.5 µs | 3.05 |

Both are our code and both are bit-exact, so this is the fusion's own worth:
1.65x to 3.05x, and it grows with the size because sixteen passes over the array
cost sixteen times the traffic and the launch is no longer what dominates.

## Small matrix products, end to end

`bm apple gemm.*` at float32, 200 samples per case, load average 5.7 and the
GPU in its top power state for every sample (the run's `gpu_state` column read
P15 at 93 to 96% residency). GPU time is what the command buffer's timestamps
say; the wall is what a caller waits for.

A second run of the same four sizes, at load average 2.4, measured 42.5, 54.1,
77.0 and 274.9 µs of GPU time for ours, four times the figures below. Nothing
about the code differs: that run started with the GPU's clock low and every case
was timed before it rose. A small matrix product's time is a power state as much
as a kernel, which is why the residency is reported beside it.

| size | MPS GPU | ours GPU | GPU ratio | MPS wall | ours wall | wall ratio |
|---|---|---|---|---|---|---|
| 64³ | 4.83 µs | 10.6 µs | 0.45 | 151.1 µs | 104.1 µs | 1.45 |
| 128³ | 6.88 µs | 13.1 µs | 0.52 | 137.8 µs | 98.1 µs | 1.40 |
| 256³ | 12.4 µs | 18.4 µs | 0.67 | 125.6 µs | 110.7 µs | 1.13 |
| 512³ | 50.5 µs | 60.2 µs | 0.84 | 172.2 µs | 157.1 µs | 1.10 |

Both columns are true and they disagree, which is the whole point of this unit.
A caller waits for the wall: at these sizes ours is ahead at every one of them,
1.45x at 64³ down to 1.10x at 512³, because MPS's own submission costs about
50 µs more per call than ours (146 µs of wall against 4.8 µs of GPU for MPS at
64³, 93 µs against 10.6 µs for ours). On the GPU's own clock we are still
behind by 0.45x to 0.84x, which is the kernel and the shape of the problem:
64³ fills one threadgroup of a 64x64 tile, so one GPU core does all of it while
MPS spreads smaller tiles over several. Making the wall win a GPU win needs a
tile chosen for the number of threadgroups a small product can fill, which this
unit did not do.

## What did not work

An `MTLIndirectCommandBuffer` holding the chain's sixteen dispatches was built
and run, and it never wrote its output: every element came back untouched in
`bm vs`, at every size, with the pipeline built for indirect use and with all
eight buffers made resident. It is not in the tree. The measurement that
catches it is worth keeping in mind: a test that checks each way of running a
chain must fill the output with NaN first, or a way that dispatches nothing
passes on the previous way's answer, which is the same bits.

## Reproduce

```
bm vs gpu.tiny gpu.chain.16 gpu.chain.16.encode --sweeps 5 --cold
bm apple launch.own launch.own.spin launch.mps launch.graph --size 1 --reps 100
bm apple gemm.mps.f32 gemm.ours.f32 --size 64x64x64 --size 128x128x128 \
  --size 256x256x256 --size 512x512x512 --reps 200
```

Every case above is registered, so `bm vs all` and `bm apple all` include them
and `test_vs hw` and `test_apple hw` run them at a small size on every ctest.
