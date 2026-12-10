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

## Many small jobs in one launch

A caller with sixty small problems has sixty round trips in front of it, and at
these sizes a round trip is the whole cost. `bm_chain_batch` runs the batch in
one dispatch: jobs chains of n values each, every job's values `stride` apart in
one packed buffer, the grid's x a group of four values within a job and its y the
job. `bm vs gpu.chain.batch` races that against the fastest way Apple has to run
the same jobs, chosen per size from four routes by its own trial: MPSGraph on one
batched tensor of [jobs, n] at the default optimization level and at Level0,
MPSGraph run once a job, and our own kernel with one dispatch an op in one
command buffer over the whole batch (the shape MPS would need, since it has no
elementwise chain kernel). All sixteen ops are add, multiply, fma and max four
times over; every route's output was checked, ours bit for bit.

| jobs x values | values | Apple's best route | Apple | one batched kernel | ratio |
|---|---|---|---|---|---|
| 2 x 4096 | 8192 | own per-op or graph0 | 132.7 µs pooled | 75.3 µs | 1.76 pooled, 0.99 to 1.86 a sweep |
| 8 x 4096 | 32768 | graph, graph0 | 79.6 µs | 81.3 µs | 0.979 |
| 64 x 4096 | 262144 | graph0 | 100.1 µs | 101.1 µs | 0.990 (0.986 to 0.993) |
| 1024 x 4096 | 4.2 M | graph0 | 301.3 µs | 267.7 µs | 1.125 (1.115 to 1.153) |
| 64 x 65536 | 4.2 M | graph0 | 322.5 µs | 276.3 µs | 1.167 (1.112 to 1.184) |

Cold, one call per sample after the pool's threads stop spinning: 1.02, 1.01,
1.22, 1.01 and 1.01 at the same five sizes, in that order. The batch wins where the traffic
is large enough to matter and ties where it is not, and the target of doubling
Apple at 64 jobs was not met: at 64 by 4096 values both sides spend about 73 µs
of the 101 µs call getting the work to the GPU and learning it finished, so the
route that fuses sixteen ops into one pass and the route that runs sixteen
kernels a job both end up measuring the launch.

What the batch does win by a lot is against the route a caller writes without
thinking, MPSGraph run once a job in the same process:

| jobs x values | MPSGraph once a job | one batched kernel | ratio |
|---|---|---|---|
| 2 x 4096 | 151 µs | 75.3 µs | 2.0 |
| 8 x 4096 | 199 µs | 81.3 µs | 2.5 |
| 64 x 4096 | 1.36 to 1.53 ms | 101.1 µs | 13.5 to 15.1 |
| 1024 x 4096 | 22.7 to 22.9 ms | 267.7 µs | 84 to 85 |
| 64 x 65536 | 1.34 to 1.46 ms | 276.3 µs | 4.8 to 5.3 |

That is the whole of the case for batching, and it is a real one: 1024 jobs of
4096 values through MPSGraph one at a time is 22.7 ms of waiting for 267 µs of
work. It is not a win over a caller who stacks the jobs into one tensor, because
that caller has already batched them and MPSGraph runs the stacked tensor as one
graph. One dispatch an op over the whole batch sits between the two: 78 µs at 8192
values, 154 at 32768, 382 at 262144 and 2.85 ms at 4.2 M, which is the traffic
sixteen passes cost. So fusing is worth 1.03x at the smallest size and 10.7x at
the largest, and the launcher pays once either way. The row for two jobs of 4096
values names two of Apple's routes because its own best flipped between graph0
and our per-op kernel from sweep to sweep, 0.99 to 1.86 apart; the pooled 1.76 is
the optimistic read of a row where both sides are spending the launch.

### Where the round trip goes

`bm gpu dispatch` splits an empty dispatch. The same four times on a batched
chain, 41 samples, the median of each part, with the GPU's own timestamps beside
the CPU clock:

| jobs x values | encode | commit to GPU start | kernel | GPU end to return | wall |
|---|---|---|---|---|---|
| 64 x 4096 | 2.9 µs | 61.0 µs | 24.9 µs | 59.8 µs | 149.2 µs |
| 1024 x 16 | 2.5 µs | 59.3 µs | 9.0 µs | 61.2 µs | 131.9 µs |
| 1024 x 4096 | 2.8 µs | 62.7 µs | 213.8 µs | 95.6 µs | 386.3 µs |

That is the `waitUntilCompleted` path, the one whose timestamps exist. Making and
encoding the command buffer is 2 to 3 µs, and everything else is the two halves
of the submission: 61 µs from `commit` to the GPU starting the kernel, and 60 µs
from the kernel ending to the caller having its answer. The spin on a shared
event does not fill in the GPU's timestamps — the event fires before the buffer
reaches its completed state — but it takes about 48 µs off the same call: at 64
by 4096 values the batched chain is 101 µs spinning against 149 µs waiting, and
at 1024 by 4096 it is 268 µs against 386 µs.

Two of the three things tried moved the floor and one did not. A command buffer
made with `commandBufferWithUnretainedReferences` takes the submit-to-start
half from 61.0 to 55.8 µs at 64 by 4096 values and leaves 1024 by 16 values where
it was, and `bm_submit_set_unretained` exposes it, off by default: it saves the
retain and release of every resource a buffer names, and a library cannot promise
its caller that nothing encoded is released before the buffer finishes. Neither
a resident heap nor a residency set was tried, because both address residency the
shared buffers of a unified-memory GPU already have. What is left is not the
encode and not the kernel: it is the driver's own commit and delivery, which
nothing in the library reaches, and it is why a 4096-value job costs 101 µs on
either side of this comparison.

### What the submission half is, and what does not move it

Read from `mach_absolute_time` around `commit` and the buffer's own timestamps,
201 calls a size after 21 untimed ones, at load average 2 to 4. One call of the
batched chain at 64 jobs by 4096 values: make and encode the command buffer 2 to
3 µs, `commit` itself 1 µs, `commit` to the GPU starting the kernel 52 to 56 µs,
the kernel 25 µs, and the GPU's end to the caller 12 to 16 µs on the spin or 55
to 75 µs on `waitUntilCompleted`.

The second of those is the whole floor, and it is a constant. A batch of one job
of one value, four buffers deep, waits 52 µs to start; so does 64 by 4096. It is
not the buffers, not the size, and not the encode.

Four things were measured against it and none of them moved it:

| tried | what it should have brought | what it measured |
|---|---|---|
| two command buffers in flight, the second committed while the first runs | overlap the submission | the second still starts 60 to 63 µs after its own commit |
| `commandBufferWithUnretainedReferences` | drop a retain and release a resource | 96 to 99 µs against 97 to 99 at 64 by 4096, 72 to 75 against 74 to 75 at 1024 by 16, three interleaved rounds a shape |
| a kernel writing its own completion flag, the caller polling memory | a cheaper wake than the shared event | 97 µs against 97 at 64 by 4096; adding `waitUntilCompleted` after the flag to collect timestamps and errors costs 40 µs more |
| a value a thread instead of four, 128, 256 or 512 threads a threadgroup | a kernel that finishes sooner | 97 to 102 at 64 by 4096, 250 to 276 at 1024 by 4096, 247 to 257 at 64 by 65536 |

The submission latency is therefore not a wake of an idle GPU that feeding the
queue removes: it is paid per commit, so a caller who waits for each call pays
it each time. That puts the floor of any call that submits one command buffer at
2 µs of encode, 52 µs of submission, the kernel and 13 µs of wake: about 75 µs
for one value and 92 µs at 64 by 4096 values, where this library measures 96 to
102. Apple's fastest route at 64 by 4096 is 100 µs, and a 1.3x win would need
77 µs, below that floor even with a kernel at the stream peak (12.7 µs for the
3.1 MB a call moves, so 80 µs). The headroom is not in the encode, the kernel,
the resources or the wait. It is only reachable by not submitting: a kernel kept
resident on the GPU that takes work from a doorbell in shared memory pays one
submission to start and none per call. The next section is why that structure is
not in this library.

### A resident kernel and its doorbell

A kernel polling a word in a shared buffer, and a CPU storing into that word
while the kernel runs. Measured on the Apple M4 Pro this was written on, under
macOS 27.2 (26B123), with shaders compiled at run time by Apple clang 21's
GPU compiler, and reproduced by `bm gpu doorbell`, which prints the table below
and re-runs on any later OS.

With these options, on that OS, the store is not seen. Every way of asking for
it that Metal Shading Language 3.2 offers was tried and none of them delivered
one: not an unqualified shared buffer with relaxed atomics at the default
language version, not the same buffer ordered with a sequentially consistent
device-scope `atomic_thread_fence` on both sides of the load at 3.2, and not a
buffer declared `coherent(device)` and read across those fences at 3.2. The
language's own limits came from the compiler, which refused everything stronger:
this SDK has no `memory_order_acquire`, no device-scope sequentially consistent
overload of `atomic_load_explicit`, and no `thread_scope_system`, so the fence is
the strongest ordering there is to ask with.

| variant | language | what it does | run | the store |
|---|---|---|---|---|
| relaxed | default | an unqualified shared buffer, `atomic_load_explicit(memory_order_relaxed)` in the loop | 2,000,000 polls, 217.6 ms | never seen |
| ordered | 3.2 | the same load between device-scope `memory_order_seq_cst` `atomic_thread_fence`s | 2,000,000 polls, 457.3 ms | never seen |
| coherent | 3.2 | `device coherent(device) uint *`, read across the same fences | 2,000,000 polls, 446.4 ms | never seen |
| first look | 3.2 | a line the kernel has not read, read once after the store | 142.2 ms | seen, 7 |

The first look row is the control and it is what makes the other three mean
something: the store does reach memory the GPU reads, so a polling kernel that
sees nothing is not looking at a store that never left the CPU. What it is
looking at a line whose value does not move once the kernel has read it, and
neither coherence nor a fence changes that in this OS. The other direction is
the same: a kernel's store into shared memory is invisible to a polling CPU
until the command buffer completes, so what an earlier reading took for a GPU to
CPU signal was the boundary sync.

Two more things were tried against the line before that control existed, and
both are worth knowing. Storing five ways, including a write-combined buffer and
a store followed by `sys_dcache_flush` and a `dsb`, changed nothing the kernel
saw; write-combined changes only the CPU's own cost of the buffer. And a polling
kernel that touched 16 to 16,384 lines of another buffer between polls, up to a
64 MiB span per poll, never exposed the store either, over 3.2 GB of intervening
traffic, so eviction of a stale line is not the whole story.

#### What a resident kernel costs the machine

A job on a second queue, alternating with a quiet machine, medians of 9:

| resident threads | the job's wall |
|---|---|
| none | 164.4 µs |
| 32, polling | 139.9 µs, 15% faster |
| 1024, polling one word | 822.9 µs, five times slower |

So the cost depends on how the kernel waits, and both directions are large. A
few threads polling leave the GPU clocked up, and the next job runs 15% faster
than on a machine that let the GPU idle. A full grid hammering one address
starves the memory system and costs that job five times its wall. Anyone reading
a comparison run beside a resident kernel has to know which of the two it was,
and report the power state beside the time as `bm clocks` does.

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

**Four values a thread in the chain's kernel.** The chain took one value a
thread, sixteen dependent operations between a thread and its next load. Taking
four, with `float4` loads and four chains in registers, was meant to give the
scheduler four times the work, and it costs threadgroups: at 1024 values it is
256 threads in one threadgroup, on one of the GPU's twenty cores, where a value a
thread is four threadgroups. Interleaved against a binary built with a value a
thread, three rounds a size, our own time per call:

| values | a value a thread | four values a thread | four over one |
|---|---|---|---|
| 1024 | 72.0, 70.9, 71.2 µs | 73.4, 72.5, 73.0 µs | +2.5% |
| 4096 | 70.8, 72.4, 72.4 | 72.5, 72.2, 71.0 | a tie |
| 16384 | 76.4, 74.9, 74.8 | 78.5, 78.0, 79.1 | +4.5% |
| 65536 | 83.0, 83.9, 83.4 | 85.3, 85.3, 84.3 | +2.0% |
| 262144 | 101.2, 102.8, 101.8 | 101.8, 102.6, 104.5 | a tie |
| 1048576 | 133.5, 134.3, 108.2 | 149.4, 149.2, 142.6 | +11% |

So four values a thread never wins and loses where the chain is timed most, and
the kernel was not latency-bound: one value a thread already gives the scheduler
all the occupancy the machine has. The chain keeps a value a thread at every
size. Four values a thread stays in the batch's kernel, where the grid's y is the
job, so the thread count is the jobs times the values and a job's grid is a job
wide whatever its length.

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
bm vs gpu.chain.batch --sweeps 5 --cold
bm vs gpu.chain.batch --size 64x4096 --size 1024x4096 --sweeps 5 --cold
bm apple launch.own launch.own.spin launch.mps launch.graph --size 1 --reps 100
bm apple gemm.mps.f32 gemm.ours.f32 --size 64x64x64 --size 128x128x128 \
  --size 256x256x256 --size 512x512x512 --reps 200
```

Every case above is registered, so `bm vs all` and `bm apple all` include them
and `test_vs hw` and `test_apple hw` run them at a small size on every ctest.
