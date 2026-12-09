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
| 1024 | 71.3 µs | 72.0 µs | 0.989 | 4.5 µs |
| 65536 | 82.9 µs | 83.6 µs | 0.992 | 5.2 µs |
| 1048576 | 165.5 µs | 147.1 µs | 1.125 | 10.3 µs |

Cold, one call per sample after the pool's threads stop spinning, the same
chain reads 1.010, 1.021 and 1.015 at the three sizes: a tie at 1K and 64K and
a narrow win at 1M.

Two things about the fused kernel are worth keeping. The first is that the ops
are now unrolled into the source, one statement each, with the element of y in a
register: the same chain written as a loop over an op table read at run time
took 458.4 µs at 1M values against 147.1 µs unrolled, 3.1x slower, because the
loop's sixteen dependent passes through a switch are a serialized chain the
compiler cannot schedule. The second is that at 1K and 64K values both sides are
spending the round trip and nothing else, so the ratio there is the launch
floor's, not the kernel's: the GPU's work at 64K is 3.2 µs of traffic inside an
83 µs call.

At 1M values the ideal is one read of each input and one write of the output,
12 MB at 247 GB/s, or 48.6 µs. Our 147.1 µs is 1.7x that ideal, and 1.125x
MPSGraph. Doubling MPSGraph at this size would need 82.8 µs, which is less than
our 72 µs round-trip floor plus the 48.6 µs the traffic costs: the launch, not
the kernel, is what the last factor of two would have to come out of.

The 5x win this was expected to find is not there, and the reason is the
premise: an earlier unit measured 12.2 µs per MPSGraph *encode*, and a chain
built as sixteen encodes would indeed cost ~195 µs. MPSGraph does not pay that.
A chain handed to it as one graph is one encode of sixteen operations, and it
comes back in 71 to 166 µs, which is our fused kernel's neighbourhood at small
sizes and behind it at 1M values.

Where the fused kernel does win by a lot is against the other way to run the
same chain, one dispatch per op in one command buffer:

| values | one kernel per op | ours fused | ratio |
|---|---|---|---|
| 1024 | 132.8 µs | 72.0 µs | 1.84 |
| 65536 | 190.2 µs | 83.6 µs | 2.27 |
| 1048576 | 469.6 µs | 147.1 µs | 3.19 |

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

A 64 or 128 cubed product is now a block of C per simdgroup over the whole grid,
which is the direct kernel described in `docs/gpu-gemm.md`. 100 samples per case
with both sides in the GPU's top power state for 90% and 71 to 77% of every
sample:

| size | MPS GPU | ours GPU | GPU ratio | MPS wall | ours wall | wall ratio |
|---|---|---|---|---|---|---|
| 64³ | 5.38 µs | 5.17 µs | 1.04 | 141.7 µs | 133.0 µs | 1.07 |
| 128³ | 7.46 µs | 7.38 µs | 1.01 | 149.5 µs | 132.7 µs | 1.13 |
| 256³ | 13.0 µs | 19.6 µs | 0.66 | 153.3 µs | 150.6 µs | 1.02 |
| 512³ | 51.2 µs | 60.7 µs | 0.84 | 199.9 µs | 193.1 µs | 1.04 |

A caller waits for the wall: ours is ahead at all four sizes, and on the GPU's
own clock it is ahead at the two sizes the direct kernel takes and behind at the
two the staged tile takes. MPS is still under 6 µs of GPU time at 64³ because
almost all of that is the command buffer, which neither side can skip.

The same comparison before the direct kernel, from the run above: ours 10.6 µs
of GPU time at 64³ and 13.1 at 128³, against 5.17 and 7.38 now. What changed is
only the shape: a 64 by 64 product is one tile of C, so the staged tile put it
on one of the GPU's twenty cores.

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
