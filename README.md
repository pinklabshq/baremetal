# baremetal

`baremetal` is a C11 and Objective-C library for Apple Silicon with a `bm`
command-line tool. Today it reads this machine's chip, core, cache, memory and
GPU facts from `sysctl`, the IORegistry and Metal, prints them as JSON, and
writes a versioned results document that carries a benchmark's raw samples. It
also compiles Metal source into a serialized binary archive, reads the GPU
slice of one back into its segments, sections and notes, replaces bytes inside
a section, proves that a constant edited that way runs on the GPU, writes a
section of any size into an archive, and runs an archive's pipeline against the
same kernel compiled from source. It also times work: it reads the system
counter and `mach_absolute_time`, times a Metal command buffer on the GPU,
repeats a workload until a run policy is met, and `bm timer` reports what each
clock resolves and what one read of it costs. Around every timed run it records
the GPU's P-state residency, frequency and energy and each CPU cluster's state
residency, and `bm clocks` prints them for an interval, idle or under a GPU
load. `bm gpu dispatch` uses the timers to measure what a GPU dispatch costs
four ways: a roundtrip from commit to completion handler, split into submit,
GPU and delivery; the GPU's own time; a batch of dispatches in one encoder,
with a fitted cost per dispatch; and one command buffer per dispatch.
`bm mem bandwidth` measures memory bandwidth on the CPU and the GPU with
STREAM's copy, scale, add and triad, across array sizes and thread counts, and
checks every run against STREAM's closed-form values.
`bm gpu cache` times one GPU thread's dependent loads at working sets from
1 KiB to 1 GiB and splits the curve into L1, L2, system cache and DRAM
latencies.
`bm cpu cache` times a pointer chase on P or E cores from 4 KiB to 1 GiB and
finds the cache levels and memory latency in the curve.

Two rules hold everywhere in this repository: every number ships with its raw
samples, and every decoded instruction is confirmed on hardware.

## Requirements

- Apple Silicon Mac running macOS 15.0 or later
- Command Line Tools (`xcode-select --install`); no full Xcode needed
- CMake 3.21 or later
- Python 3.13 or later, only to check a document against its schema; the
  `python3` that comes with the Command Line Tools is too old

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j "$(sysctl -n hw.ncpu)"
ctest --test-dir build
```

The tests labelled `hw` need the GPU: they read this machine and compile Metal.
`ctest --test-dir build -L hw` runs those, and `ctest --test-dir build -LE hw`
runs the ones that need no hardware, which check the sample statistics, the
results document, the CPU clocks and the run policy, parse a powermetrics
sample, decode a GPU frequency table, convert GPU energy units, compute a mean
GPU clock, write a snapshot, run `bm clocks --sudo-power` against a stand-in
sudo that refuses or hangs, build hand-made layouts, sweep the parser over
every truncation of one, write an image through a
temporary file, search synthetic buffers for the constant `bm gpu patch-test`
replaces, replace it only where it appears once, decide the verdict from
synthetic outputs, check the report it writes, check the dispatch fit, its
drift rule and the dispatch options it refuses, check the STREAM byte
counts, the GB/s conversion, the closed-form values, the cluster summary and
the bandwidth options it refuses, check that every chase chain is one cycle
through all its slots, that the chase's walk lengths never leave the long walk
lapping a chain the short one does not cover and never end a walk on its start,
the chase's two-point slope and its level rule on synthetic latencies, that
the chase kernel the library embeds is `tests/kernels/chase.metal`, and that
the CPU chase's level rule finds the steps of a synthetic curve and of
measured ones and keeps one or two outlying sizes inside a level, and check
the paging bounds, the memory limit, and the placement verdict from synthetic
residency. One of them reads the built
library with `otool` to check that every counter read sits behind an `isb`, and
skips when `otool` is missing.
`-DBM_SANITIZE=address` builds every target with AddressSanitizer, which is how
the tests that parse untrusted bytes prove they read nothing unchecked.
After an edit to the library alone, a rebuild relinks only the library, since
`bm` and the tests load it at run time. A symbol removed from it then fails
when a program starts instead of at link time; `-DCMAKE_LINK_DEPENDS_NO_SHARED=OFF`
brings back the relinks.

## Use

`bm info` prints this machine as JSON:

```sh
$ ./build/bm info
{
  "chip": "Apple M4 Pro",
  "model": "Mac16,7",
  "gpu_gen": 16,
  "gpu_variant": "S",
  "gpu_cores": 20,
  "p_cores": 10,
  "e_cores": 4,
  "cache_line_bytes": 128,
  "page_bytes": 16384,
  "memory_bytes": 25769803776,
  "gpu_working_set_bytes": 19069665280,
  "cache": {
    "p": { "l1i_bytes": 196608, "l1d_bytes": 131072, "l2_bytes": 16777216 },
    "e": { "l1i_bytes": 131072, "l1d_bytes": 65536, "l2_bytes": 4194304 }
  },
  "os": { "product_version": "27.2", "build": "26B123" }
}
```

`bm info --json-out <file>` writes a results document to `<file>` as well and
leaves standard output exactly as it was:

```json
{
  "schema_version": 1,
  "machine": {
    "chip": "Apple M4 Pro",
    ...
  },
  "results": []
}
```

A document carries the machine it was measured on and one entry per result.
Each entry holds the raw `samples_ns` its summary was computed from, in the
order the samples were taken, so a reader can recompute the summary and check
it. The samples and every summary statistic are nanoseconds, and the summary
is what Python's `statistics` module computes for the same samples: `p5` and
`p95` are `statistics.quantiles(samples, n=100, method="inclusive")` entries 4
and 94, and `mad` is the median of the absolute deviations from the median.
For samples below 2^53 ns each statistic matches Python's bit for bit. A
benchmark that reports a rate, such as GB/s, adds a `rate` block computed from
that summary; the samples stay times. Structured fields a benchmark records
beside its samples, such as core counts, go in a free-form `details` object.
A result filled by a timed run also carries a `timer` object: the counter
frequency from `cntfrq_el0`, each CPU clock's tick, smallest nonzero step and
read cost, and the smallest GPU duration over 1,000 empty dispatches, or `null`
for the GPU when it was not measured. It carries a `clocks` object as well,
read from IOReport before the warmup and after the last sample: the GPU's time
in each P-state, its frequency table, mean clock, energy and power, and each
CPU cluster's time in each of its states. CPU energy is `null` with the reason
`needs --sudo-power`, because the CPU energy counters a normal user can read
stay at 0 on the M4 Pro. Every results document a `bm` command writes carries
the object on every result: `bm timer --json-out`, `bm gpu patch-test
--json-out`, `bm gpu dispatch --json-out`, `bm gpu cache --json-out` and
`bm clocks --json-out`.
`bm info --json-out` writes no results.
Integers are written exactly, including values past 2^53 that a double cannot
count one by one.

`schema/results-v1.json` is the JSON Schema for version 1 of the format. From
the top of a built checkout, with Python 3.13 or later as `python3`:

```sh
./build/bm info --json-out results.json
python3 -m venv /tmp/bm-check
/tmp/bm-check/bin/pip install attrs==26.1.0 jsonschema==4.23.0 \
  jsonschema-specifications==2025.9.1 referencing==0.37.0 rpds-py==2026.9.1
/tmp/bm-check/bin/python -c 'import json, jsonschema; jsonschema.validate(json.load(open("results.json")), json.load(open("schema/results-v1.json")))'
```

The last command prints nothing and exits 0 for a valid document. For one that
does not validate it exits 1 with a `jsonschema.exceptions.ValidationError`
that names the rule and the field, such as
`Failed validating 'const' in schema['properties']['schema_version']`.

`bm timer` prints what the clocks resolve and what one read of each costs:

```sh
$ ./build/bm timer
{
  "cntfrq_hz": 1000000000,
  "clocks": {
    "cntvct_el0": {
      "tick_ns": 1,
      "min_delta_ns": 17,
      "read_cost_ns": 11.886886886886886,
      "reads": 100000
    },
    "mach_absolute_time": {
      "tick_ns": 41.666666666666664,
      "min_delta_ns": 41.666666666666664,
      "read_cost_ns": 5.7557557557557555,
      "reads": 100000
    }
  },
  "gpu": {
    "dispatches": 1000,
    "min_delta_ns": 5542
  }
}
```

On the M4 Pro `cntfrq_el0` reads 1 GHz, so one count is 1 ns, but
both clocks move on the 24 MHz grid of `mach_absolute_time`, one step every
41.667 ns. Every 1/32768 s the counter shortens or lengthens one step to keep
in phase with a 32.768 kHz reference, to 17 or 18 ns or to 58 or 59 ns, so its
`min_delta_ns` of 17 or 18 is that correction and not a resolution. One tick of
a timed region is the `mach_absolute_time` entry's `tick_ns`, whichever clock
read it. `read_cost_ns` is the median, over blocks of 1,000 back-to-back reads,
of each block's mean difference, so a preemption moves one block and not the
cost. The GPU's `min_delta_ns` is the smallest `GPUEndTime - GPUStartTime`
over 1,000 empty dispatches. It follows the GPU's power state and ranges from
about 1.4 to 7.5 µs between runs on the M4 Pro, so one run's value is not a
fixed floor.

`bm timer --json-out <file>` also writes a results document with one result
per clock, holding that clock's back-to-back read differences in nanoseconds
as raw samples, and the self-test and the clocks around it on each result.

`bm clocks` reads the clocks before and after an interval, 1000 ms unless
`--interval-ms` says otherwise, and prints one line:

```sh
$ ./build/bm clocks --interval-ms 2000
clocks interval_ms=2000 gpu_mhz_mean=0.0 gpu_energy_mj=0.000 gpu_w=0.000 cpu_busy=ECPU:0.175,PCPU:0.601,PCPU1:0.362 cpu_stalled=PCPU:0.037 cpu_energy=null cpu_energy_reason="needs --sudo-power"
$ ./build/bm clocks --interval-ms 2000 --load gpu
clocks interval_ms=2000 gpu_mhz_mean=1571.3 gpu_energy_mj=36283.336 gpu_w=18.075 cpu_busy=ECPU:0.325,PCPU:0.007,PCPU1:1.000 cpu_stalled=none cpu_energy=null cpu_energy_reason="needs --sudo-power"
```

`gpu_mhz_mean` is the GPU's frequency table weighted by its time in each
state, with OFF counting as 0 MHz. A P-state is the clock the GPU sits at, not
whether it is busy, so an idle reading depends on what ran before it. On the
M4 Pro, 2000 ms and 3000 ms idle runs started right after a load have read
both ways: once 1470 MHz at 1.3 W, and six times 18 to 58 MHz at 0.10 to
0.19 W. The first run above found the GPU off for the whole interval. Power
tells idle from busy; the residency tells which clock the work ran at.

`--load gpu` keeps the GPU busy with a kernel compiled at runtime, before the
first reading, for the whole interval. The frequency table is the first one in
the `perf-states` property of the `sgx` node in the IODeviceTree, 16 pairs of
a frequency in Hz and a voltage in mV on the M4 Pro, matched to IOReport's
states `OFF` and `P1` to `P15` by index; on a macOS without that property
`freq_table` and `gpu_mhz_mean` are `null` and the residency stays.
`--json-out <file>` writes a results document with one result whose sample is
the interval. `--sudo-power` adds CPU energy and each cluster's mean frequency
from `sudo -n powermetrics --samplers cpu_power`, which never prompts: when
sudo refuses, cannot be started, or has neither run powermetrics nor exited
after 3 s, `bm clocks` names sudo on standard error and exits 3 before the
interval begins, however long the interval is.

Each CPU cluster's residency covers its own `span_ns`, the time between the
driver's timestamps of the cluster's two readings, which IOReport stores in
each state element. It does not cover `interval_ns`, which runs between the GPU
readings: the CPU readings sit outside them, so on the M4 Pro a cluster's span
runs 3 to 6 ms longer, and dividing by `interval_ns` read 1.02 to 1.04 of the
interval at 150 ms. A cluster's states plus its `uncounted_ns` fill the span.

`uncounted_ns` is time the P clusters' counters never credit to any state. The
counters stall: a cluster's state times stop growing while its timestamps keep
advancing, and the time is never credited later. It is unattributed, not idle.
In 12 s of 100 ms readings with one thread spinning, the first P cluster's
counters froze for 23 readings in a row while the other P cluster read idle,
then resumed with the cluster fully busy. Stalls came around a thread moving
between the P clusters; the E cluster lost at most 6 µs of any reading. So
`cpu_busy`, each cluster's time outside `DOWN` and `IDLE` over its span, is a
lower bound on how busy it was, and `cpu_busy` plus the uncounted share an
upper bound.
`stalled` in the JSON is set, and `cpu_stalled` lists the cluster with its
uncounted share, when more than 2% of the span went uncounted.

powermetrics' active share matched `cpu_busy` on a cluster a thread kept busy
and read higher on the others, up to 0.68 above busy plus uncounted at 150 ms.
Its active share for the first P cluster matched the non-idle share of the
`PCPM` channel in the same IOReport group, not the cluster states read here.

The snapshot costs about 6 ms on the M4 Pro, almost all of it two reads of the
CPU cluster counters at about 2.8 ms of kernel time each; the GPU counters
cost about 75 µs a read. A timed run takes it before the warmup and after the
last sample, never inside a sample.

`include/baremetal/timing.h` is the library side. `bm_run` repeats a workload
under a run policy, by default 5 warmup iterations and then at least 30 samples
covering at least 200 ms, at most 10,000, and times each iteration with the
counter. `bm_run_samples` runs the same policy for a workload that returns its
own sample, such as a GPU dispatch read from its timestamps. Both record the
policy as parameters and attach the timer and clocks objects, and
`include/baremetal/clocks.h` takes the snapshot on its own. `bm_gpu_time`
commits a command buffer, waits for it, and returns its GPU duration and four
absolute times on the `mach_absolute_time` clock: just before commit,
`GPUStartTime`, `GPUEndTime`, and once the wait returns, always in that order.

`bm archive build` compiles a kernel at runtime and writes a serialized Metal
binary archive, `bm archive dump` prints the GPU slice of one as JSON,
`bm archive patch` replaces bytes at an offset inside a named section,
`bm archive replace` writes a body of any size in place of a section and lays
the slice out again, and `bm archive run` runs the archived pipeline next to a
reference kernel and counts the output words that differ:

```sh
$ ./build/bm archive build tests/kernels/scale.metal --function scale -o /tmp/scale.bin
$ ./build/bm archive dump /tmp/scale.bin
{
  "path": "/tmp/scale.bin",
  "size": 12848,
  "magic": "0xcbfebabe",
  "gpu_slice": 1,
  "slices": [
    { "cputype": "0x1000017", "cpusubtype": "0xd", "align": 4,
      "offset": "0x30", "size": "0x11a0", "gpu": false },
    { "cputype": "0x1000013", "cpusubtype": "0x1d3", "align": 4,
      "offset": "0x11d0", "size": "0x2060", "gpu": true }
  ],
  "sections": [
    { "segment": "__TEXT", "name": "__compute", "address": "0x6f0",
      "offset": "0x6f0", "file_offset": "0x18c0", "size": "0x670", ... }
  ],
  ...
}
$ ./build/bm archive patch /tmp/scale.bin -o /tmp/scale-patched.bin \
    --section __TEXT,__compute --offset 0x438 --bytes 0000803f
$ cmp -l /tmp/scale.bin /tmp/scale-patched.bin
  7417 320   0
  7418  17   0
  7419 111 200
  7420 100  77
```

The patch above writes `1.0f` over the `3.14159f` the kernel carries at
`__compute+0x438`, so `cmp -l` lists the four bytes it replaced and no others.

```sh
$ ./build/bm archive replace host.archive --section __TEXT,__compute --body long.bin -o out.archive
replaced __TEXT,__compute 1696 -> 4144 bytes, moved 6 offsets
  slice 1 size at 0x28: 0x2260 -> 0x2bf0
  ...
  air __TEXT,__compute length at 0x1908: 0x6a0 -> 0x1030
$ ./build/bm archive run out.archive --ref tests/kernels/grow_long.metal --n 16777216
run n=16777216 mismatches=0 rejected=no
```

`host.archive` and `long.bin` there are the archive of `grow_host.metal` and
the `__compute` section of the archive of `grow_long.metal`.

Section and note offsets in the dump count from the start of the slice, the way
`otool -l` prints them; `file_offset` counts from the start of the file. An
archive is a fat file whose magic `lipo` does not read, so cut the slice out
with `dd` before handing it to `otool`.

A patch may not run past the end of its section: a section's length decides
where every later offset sits, so changing it is a rewrite of the slice and not
a patch. `bm archive replace` does that rewrite; `docs/isa/archive.md` lists
every field it moves.

`bm gpu patch-test` proves that a constant edited inside an archive's GPU
binary runs on this Mac with SIP on. It compiles the kernel at
`tests/kernels/scale.metal`, finds the `3.14159f` constant the source multiplies
by, writes a new value over those bytes, and runs the edited archive and an
unedited control:

```sh
$ ./build/bm gpu patch-test
{
  "verdict": "edited_code_ran",
  "rejected": false,
  "sip": "enabled",
  "macos_build": "26B123",
  "source": "tests/kernels/scale.metal",
  "function": "scale",
  "elements": 1048576,
  "dispatched": true,
  "old_value": 3.1415901184082031,
  "new_value": 10,
  "literal_searched": true,
  "literal_section": "__GPU_METADATA,__compute",
  "literal_offset": "0x438",
  "literal_file_offset": "0x1cf8",
  "literal_matches": 1,
  "match_offsets": [
    "0x438"
  ],
  "mismatches": 0,
  "reference": "fma",
  "outputs": [
    2.7182800769805908,
    12.718279838562012,
    ...
  ],
  "first_mismatches": [],
  "control_mismatches": 0,
  "control_reference": "fma",
  "control_outputs": [
    2.7182800769805908,
    5.8598699569702148,
    ...
  ],
  "control_first_mismatches": [],
  "error": null
}
```

Each pipeline is built with `MTLPipelineOptionFailOnBinaryArchiveMiss` from a
library compiled for its archive and used once. That option proves only that
the archive holds a pipeline under the function's key. Metal keeps a pipeline
state with the `MTLFunction`, shared by the functions of one `MTLLibrary`, and
hands back the same `MTLFunction` for the same source and options while an
earlier one is alive, so a function that already has a state gets it back from
any archive holding the key. The control is therefore compiled from a copy of
the kernel whose entry point is renamed `scale_unedited`, which gives it a
function and an archive key of its own; the longer name moves `__compute` and
grows `__GPU_LD_MD`, so the control archive differs from the edited one in
layout as well as in the replaced bytes.

What proves the edited bytes ran is the output. Both dispatches run 1048576
floats where each element starts as its own index. Every edited output is
compared with `fmaf(i, value, 2.71828f)` and with `i * value + 2.71828f` rounded
after the product. The outputs are counted against both references, and the
report keeps the smaller count in `mismatches` and its reference in
`reference`; the control's outputs are counted the same way against
`3.14159f` into `control_mismatches`. For any value but `3.14159f`, every one
of the 1048576 outputs must equal a value only the edited constant produces.
`--value 3.14159` writes the same bytes back, so its edited and control outputs
are identical and it cannot tell the two apart.

The verdict comes from the two counts and the outputs. It is `edited_code_ran`
when both counts are 0, and `original_code_ran` when `control_mismatches` is 0
and every edited output equals the control output at the same index. Anything
else, including a control that did not produce the kernel's own output, reaches
no verdict: if both pipelines ran the edited bytes, the two outputs are
identical but are not the unedited ones, and the run cannot say which bytes
either archive carried.

The constant sits in the pooled constants the GPU program reads, in the nested
`__GPU_METADATA,__compute` section of `__TEXT,__compute`, and not in an
instruction: `literal_section` names the section it is in. A constant small
enough to be encoded as an immediate, such as `1.5` or `2.0`, would instead sit
inside the machine code.

`--value <float>` picks the value written over the constant, subnormals, `nan`
and `inf` included, and `--json-out <file>` also writes a results document whose
`samples_ns` are the GPU time of the two dispatches and whose `details` hold the
object above; a run that dispatched nothing has no sample to record, so its
document holds no result. The command exits 0 only for the verdict
`edited_code_ran` and 1 otherwise: `rejected` when macOS refused the archive or
the pipeline, with the error's domain, code and description in `error`;
`original_code_ran` when the archive loaded but the GPU still produced the
unedited output; `literal_not_unique` when the constant's bytes appear more
than once or not at all, which `match_offsets` lists, and nothing is written;
and a `null` verdict when the edited output matches neither the new value nor
the unedited output or the control did not produce the kernel's own output,
with both counts and the first differing elements in `first_mismatches` and
`control_first_mismatches`.
A field the run did not read or reach is `null`: the literal's offsets and
`old_value` unless the search found it once, and the counts, references and
outputs of a run that dispatched nothing. It reads the kernel from
`tests/kernels/scale.metal` relative to the current directory, and nothing needs
elevated privileges.

`bm gpu dispatch` times one dispatch of one threadgroup of 32 threads four
ways and prints one line per way:

```sh
$ ./build/bm gpu dispatch --json-out /tmp/dispatch.json
gpu.dispatch.roundtrip n=1000 median_ns=97875.0 p5_ns=82164.9 p95_ns=100458.1 mad_ns=1667.0 drift=false submit_ns=40875.0 gpu_ns=1875.0 delivery_ns=54958.0 min_region_ticks=1772.0 work_count=1100 errors=0
gpu.dispatch.gpu n=1000 median_ns=1917.0 p5_ns=1750.0 p95_ns=2000.0 mad_ns=42.0 drift=false min_region_ticks=39.0 work_count=1100 errors=0
gpu.dispatch.encoder_batch n=1000 median_ns=3264541.5 p5_ns=2693656.2 p95_ns=3343754.1 mad_ns=69354.5 drift=true slope_ns=796.99 intercept_ns=-102.2 r_squared=1.00000 r_squared_all=0.99176 per_dispatch_ns=797.0 min_region_ticks=62172.0 work_count=4805900 errors=0
gpu.dispatch.buffer_each n=1000 median_ns=1073041.5 p5_ns=959118.8 p95_ns=1194420.8 mad_ns=46104.0 drift=false per_dispatch_ns=16766.3 min_region_ticks=20225.0 work_count=70400 errors=0
```

- `gpu.dispatch.roundtrip` is one dispatch per command buffer, timed from just
  before `commit` to the first statement of the buffer's completion handler.
  Each sample is split into submit (`commit` to `GPUStartTime`), gpu
  (`GPUStartTime` to `GPUEndTime`) and delivery (`GPUEndTime` to the
  handler), which add up to the sample exactly; the line prints the median of
  each.
- `gpu.dispatch.gpu` is `GPUEndTime - GPUStartTime` of command buffers made
  the same way, in a run of its own.
- `gpu.dispatch.encoder_batch` commits one command buffer each of 1, 16, 256
  and 4096 dispatches in one compute encoder. A sample is the GPU time of the
  4096 buffer. `slope_ns` is the least-squares slope of GPU time over the count
  through the median at each count: the cost of one more dispatch. The 4096
  point decides that fit, so its `r_squared` stays near 1; `r_squared_all` is
  the R squared of a separate line fitted through every sample, which the GPU
  clock's spread does move.
- `gpu.dispatch.buffer_each` commits 64 command buffers of one dispatch each,
  back to back. A sample runs from the first commit to the completion handler
  of the last, and `per_dispatch_ns` is its median over 64.

Every time is read on the `mach_absolute_time` clock, the clock Metal's GPU
timestamps use, so the GPU's and the CPU's times subtract directly. Each mode
runs through the shared run policy with 100 warmup rounds (`--warmup`) and
1,000 samples (`--samples`, at least 5). Any warmup above 0 also runs the mode
for 500 ms first, so the GPU's clock has followed the mode's load before the
counted rounds; `--warmup 0` skips that settle too, so a cold start shows. The
settle runs before the `clocks` snapshot starts, so a result's clocks cover its
warmup and samples only.
`--kernel count`, the default, runs a kernel whose thread 0 adds 1 to a
counter read back as `work_count`; `--kernel empty` runs an empty body, and its
counter stays 0.

Each result's parameters are strings: `work_count`, and `expected_work_count`
(warmup plus samples, times `dispatches_per_sample`); `errors`, the command
buffers that ended in an error; `settle_rounds` and `settle_ns`;
`min_region_ticks`, the smallest sample over the 41.667 ns tick; and `drift`,
true when `first_fifth_median_ns` and `last_fifth_median_ns` differ by more
than 10 percent. The roundtrip adds the three split medians, the encoder batch
adds `batch_counts`, `slope_ns`, `intercept_ns`, `r_squared` and
`r_squared_all`, and both batch modes add `per_dispatch_median_ns`. The
roundtrip's `details` hold the `submit_ns`, `gpu_ns` and `delivery_ns` series,
one entry per sample. The encoder batch's hold a `gpu_ns` series per count and
the `min_region_ticks` of each count, because the result's own
`min_region_ticks` covers the 4096 count only. `include/baremetal/dispatch.h`
is the library side.

On the M4 Pro one run's roundtrip median is a reading, not a constant of the
machine. Over 19 runs of the default command, the delivery median sat at one of
three levels, about 30, 46 to 48 or 55 µs, and the GPU part at one of two,
about 1.8 or about 6 µs. The two usually pair, a 55 µs delivery with a 1.8 µs
GPU part and a 30 µs delivery with 6 µs, but not always: three runs paired
1.8 µs with a 29 to 36 µs delivery. The submit median ran from 39 to 49 µs and
the roundtrip median from 73 to 100 µs. A run can also step from one level to
the next partway through, and `drift` reports that in any mode,
`gpu.dispatch.gpu` included. Submit is the host's own cost, most of it the
IOKit trap that hands command buffers to the GPU driver; delivery, the wait for
the completion notification, is the largest part whenever it sits at 55 µs.

`bm mem bandwidth` runs STREAM's four operations over three arrays a, b and c
with the scalar 3: copy (`c = a`), scale (`b = 3c`), add (`c = a + b`) and
triad (`a = b + 3c`). It prints one line per operation, target, size and,
on the CPU, thread count:

```sh
$ ./build/bm mem bandwidth --json-out /tmp/bandwidth.json
mem.stream.copy.cpu size=1MiB threads=1 clusters=ECPU+PCPU1 median_gbs=160.8 fraction_of_273=0.589 validated=true drift=false
...
mem.stream.triad.cpu size=512MiB threads=1 clusters=PCPU1 median_gbs=117.9 fraction_of_273=0.432 validated=true drift=false
...
mem.stream.triad.cpu size=512MiB threads=10 clusters=ECPU+PCPU+PCPU1 median_gbs=222.9 fraction_of_273=0.816 validated=true drift=false
mem.stream.triad.cpu_background size=512MiB threads=4 clusters=ECPU median_gbs=15.4 fraction_of_273=0.056 validated=true drift=true
...
mem.stream.triad.gpu size=512MiB median_gbs=233.5 fraction_of_273=0.855 validated=true drift=false
```

The array size runs from 1 MiB to 512 MiB per array in powers of two; at
512 MiB the three arrays hold 1.5 GiB. `--max-size` stops the sweep earlier.
The GPU checks each array through a shared copy of the same size, so a size
whose four arrays, or three with `--target cpu`, do not fit in the GPU's
recommended working set exits 2 and names it. `--target cpu` or `--target gpu`
runs one side, and the last `--target` given wins. The default run takes about
two and a half minutes on the M4 Pro (147 s). Each run takes at least 30
samples and stops once they cover 200 ms, or at 10,000; `--reps <n>` takes
exactly n samples after the same 5 warmup iterations, whatever time they cover,
which checks the sweep in a fraction of the time but gives a noisier median.

On the CPU each size runs over `double` arrays at 1 thread up to one per
performance core under `QOS_CLASS_USER_INTERACTIVE`, then at 4 threads under
`QOS_CLASS_BACKGROUND` as `mem.stream.<op>.cpu_background`. A quality of
service steers threads towards a core type but does not pin them, so each
result records what the cores did: `cluster_active` is the share of each CPU
cluster's span it spent outside its `DOWN` and `IDLE` states, from the
`clocks` snapshot, marked `(stalled)` when the cluster's counters stalled and
the share may read low, and `clusters` lists those busy at least half of it.
That counts
every process on the cluster, so an efficiency cluster busy with the rest of
the system shows up beside the performance clusters. Each thread owns a slice
of every array that starts on a page boundary and writes it first, so page
faults land before the timed loop. A sample is one iteration across all
threads: the threads spin until the calling thread reads the system counter
and releases them, and the last thread to finish reads it again. On the GPU
each size runs over `float4` elements in private buffers, one thread per
element, and a sample is `GPUEndTime - GPUStartTime` of one command buffer
holding one dispatch. The kernels are `tests/kernels/stream.metal`.

Copy and scale count two arrays of traffic per element and add and triad three,
as STREAM does; the read a cache makes before it writes a line is not counted,
so the counted traffic is at or below the real traffic. The arrays start at
a = 2, b = 2 and c = 0 and the operations run in order, so each one's
destination takes a value it did not hold (c = 2, b = 6, c = 8, a = 30). After
each operation's timed loop every element of all three arrays is compared with
those values and summed. `validated` is true when no element differs and
`checksum` equals `expected_checksum`; both are integers a double holds exactly.
Each operation runs all its iterations before the next one starts, and a repeat
leaves its destination as it was, so `validated` proves that one iteration wrote
every element, not that every iteration did. A loop that skipped iterations
reports a rate above the real one; at 256 MiB and above, where the median must
stay under 273 GB/s, that exits 1 once the median passes the ceiling, and below
256 MiB nothing catches it. The samples stay in nanoseconds and the result's
`rate` is GB/s over `bytes_per_iter`. Each result also records `target`, `op`,
`qos`, `threads`, `array_bytes`, `elements`, `element_bytes`, `clock`,
`mismatches`, `min_region_ticks`, `drift` with the two fifth medians,
`median_gbs` and `fraction_of_ceiling`, the median over 273 GB/s, Apple's figure
for M4 Pro memory. A result's name repeats across sizes and thread counts, so a
reader keys it by name, `array_bytes` and `threads`.
`include/baremetal/bandwidth.h` is the library side.

On the M4 Pro one performance core moved 118 GB/s of triad at 512 MiB, two
threads 217 GB/s, and 4 to 10 threads 210 to 229 GB/s, with odd thread counts
below their even neighbours. Over five runs each, the 10-thread triad median
ran from 226.5 to 229.3 GB/s and the GPU's from 232.9 to 234.1 GB/s, 0.86 of
the 273 GB/s ceiling. The background run reached 15 to 20 GB/s when its threads
stayed on the efficiency cluster and about 40 GB/s in runs where `clusters`
also named a performance cluster, and within one run its samples ranged from a
third of the median to nearly twice it. Below the caches' size a triad runs
past the ceiling, 974 GB/s on the CPU and 507 GB/s on the GPU at 2 MiB, so
`bm mem bandwidth` holds only arrays of 256 MiB and above to it.

`bm gpu cache` maps the GPU's cache levels with one thread that follows a
chain of indices, `i = chain[i]`, so each load waits for the one before it. A
chain of a given size has one slot per 128 bytes, and each slot's first word
holds the index of the next, so every step touches a new cache line. The
default chain is one cycle through every slot in a random order, built with
Sattolo's algorithm from `--seed` (1); `--pattern sequential` links each slot
to the next instead, which a prefetcher can follow. Sizes run from 1 KiB to
1 GiB at four per octave (`--min-size`, `--max-size`, with a `KiB`, `MiB` or
`GiB` suffix), and a `--max-size` past the GPU's recommended working set is
refused with exit code `2` before anything runs.

Each sample walks 65,536 steps and then 262,139 (`--steps`), each in a command
buffer of its own, and records both GPU times on the `mach_absolute_time`
clock. The per-load latency is the difference of the two medians over the
difference of the steps, so the cost of a dispatch, the same in both, cancels;
the intercept is `fixed_ns`. Each command buffer starts with the GPU's caches
cold and pays a miss the first time it reaches each line, which cancels only
when both walks pay it for the same lines. So a size with more slots than the
short walk has steps doubles both until it has, while the long walk stays
within 2^20 steps. Past 32 MiB the cap stops that first, and the lengths are
those given, halved together until the long walk is shorter than the chain, so
neither walk reuses a line and both pay the cold cost at every step; a pair
that halving would leave with no short walk is refused with exit code `2`.
Every walk starts where the one before it ended, so on a chain with more slots
than a walk takes steps, each walk loads lines the walk before it did not.
The host keeps its own copy of the chain in the order a walk visits it and
reads from it the index each walk of a sample should end on before either runs,
then compares those with the GPU's once both have finished. So the two walks
run back to back, neither after a longer idle than the other, and the host
never loads the GPU's copy while it times. A walk whose end differs, or whose
command buffer fails, is counted in `errors` and run again, never kept as a
sample. On a chain of one cycle, two walks from one start end on the same index
only when their numbers of loads differ by a multiple of the cycle's length, so
the check catches a walk whose loads differ in number from its steps by less
than the chain's length. A walk that made no loads ends on its start, which the
host's walk also reaches when the cycle's length divides the walk's. 262,139 is
the largest prime below 2^18, so no chain divides the long walk, nor any length
it is doubled to, and at every size a long walk that made no loads ends off the
host's index. Walk lengths that are powers of two lose that: with
`--steps 131072,524288` the long walk ends on its start at every power-of-two
size from 1 KiB to 32 MiB, so there a walk that made no loads would pass. The chase runs
for 200 ms at the first size before the sweep (`--warmup-ms`), then each size
takes one untimed sample and 10 timed ones (`--samples`). The default sweep
takes about 90 s.

Each size is one result, named `gpu.chase.<pattern>.<bytes>`, whose samples are
the long walk's GPU times and whose `details` hold both walks' times and the
shortest of each in ticks. Its parameters include `steps`, `latency_ns`,
`fixed_ns`, `end_index` and `expected_end_index`, `errors`, `min_region_ticks`
(the shortest walk of either length over the 41.667 ns tick), `drift` as
`bm gpu dispatch` defines it, and `level`. The levels follow the rule
`bm cpu cache` uses, from the same function, `bm_cache_level_detect`. A level
opens at a size when each of the next three is within 1.2 times its latency, up
or down. A step is a size that, with the two after it, exceeds 1.5 times the
median of the level's sizes so far: the level ends at the size before it, its
`step_bytes`, and the sizes from the step until the next level opens are a
transition, `level` `transition`, that belongs to no level. A level's plateau
is the median of its sizes within 1.2 times of the median of all of them. Where
`bm cpu cache` reads each size's core clock, the GPU sweep takes the GPU's mean
clock over the size's samples, the `gpu_mhz_mean` of its `clocks` object, and a
step must hold in those cycles as well (`clocked`, `clock_refused`). That mean
counts the time the GPU was off as 0 MHz, so it sits below the clock the walks
ran at, and a size without it is judged in nanoseconds alone. The first level
is `l1`, then `l2`, `slc`, and `level4` on. When the curve ends inside its last
level (`tail=level`), that level is `dram` if the sweep reached 1 GiB and
`last` if `--max-size` cut it short; a curve that ends climbing
(`tail=climbing`) has neither. A sweep of fewer than four sizes opens no level,
so `--min-size 1GiB --max-size 1GiB` reports its one size as `transition` and
`levels=0`. The command prints a line per size with the GPU's mean power and
its busiest P-state over that size's samples, then the levels, `none` for a
name the sweep did not find, where `steps` lists each level's `step_bytes`,
`open` the largest ratio each level opened with, and `fixed_ns` is the smallest
size's intercept, the closest to the cost of the dispatch alone:

```sh
$ ./build/bm gpu cache --json-out /tmp/cache.json
gpu.chase.random.1024 size=1KiB latency_ns=42.78 fixed_ns=3067.7 level=l1 drift=false end_index=128 expected_end_index=128 errors=0 min_region_ticks=67348.0 gpu_w=1.604 gpu_state=P15:86%
...
gpu.chase.random.262144 size=256KiB latency_ns=68.76 fixed_ns=488281.2 level=transition drift=false end_index=30592 expected_end_index=30592 errors=0 min_region_ticks=116810.0 gpu_w=1.916 gpu_state=P15:99%
...
gpu.chase.random.1073741824 size=1GiB latency_ns=453.44 fixed_ns=-13526.4 level=dram drift=false end_index=147273792 expected_end_index=147273792 errors=0 min_region_ticks=704187.0 gpu_w=1.529 gpu_state=P15:99%
gpu.chase l1_ns=42.8 l2_ns=89.5 slc_ns=none dram_ns=326.7 last_ns=none steps=215KiB,6.73MiB levels=3 open=1.000,1.153,1.139 tail=level clocked=81/81 clock_refused=0 fixed_ns=3067.7
```

On the M4 Pro the GPU ran its loads at P15, 1578 MHz, drawing 0.8 to 2.0 W, and
the L1 plateau, 42.7 to 43.1 ns in each of 13 sweeps, is about 68 GPU cycles;
the chase saw it hold up to 215 KiB. 256 KiB, at about 69 ns, is the climb out
of it, and from 304 KiB the latency sits on an L2 plateau that holds to
6.73 MiB: 92.7 to 97.6 ns in eleven sweeps and 87.7 and 89.5 ns in the two
latest, which the previous form of the rule read as 87.7 and 89.3 ns, so that
spread is the machine's. 8 MiB, at 193 to 267 ns, is the transition out of it.
Past it a load costs 277 to 331 ns from 9.5 to 32 MiB and 315 to 510 ns from
64 MiB to 1 GiB, a rise too gradual for the step rule, so the sweeps report
three levels and no `slc`. The `dram` plateau, 325 to 341 ns, leaves out the
sizes more than 1.2 times off the level's median, which are the climb from 256
to 362 MiB up and, in one sweep, 9.5 MiB at 277 ns. One of the eleven split its
L2 at 1.68 MiB: three sizes in a row, 2 to 2.83 MiB, read 151 to 268 ns, and
three are what a step takes. The GPU's mean clock over a size, which counts its
idle time, read as low as 275 MHz, and the cycles refused no step. A sequential
chain at 1 GiB measured 295 ns against 447 ns for the random one, so a single
thread's loads 128 bytes apart get little from a prefetcher. `fixed_ns` at
1 KiB was 3.2 to 3.7 us in five sweeps, taken from medians of 2.8 ms. With
`--steps 131072,524288` the sizes from 38 MiB up halve to 65,536 and 262,144
steps, and the medians of three such sweeps at 38 to 54 MiB agreed with the
default's within 2%. `include/baremetal/gpu_cache.h` is the library side.

`bm apple` times Apple's own libraries on this machine: Metal Performance
Shaders and MPSGraph on the GPU (elementwise adds, reductions, GEMV and GEMM in
float32 and float16, and the cost of a call) and Accelerate on the CPU
(`cblas_saxpy`, `cblas_sdot`, `vDSP_vadd`, `cblas_sgemm`). Every output is
checked against a CPU reference, and every result names the ceiling it is
judged against, the fraction of it reached and the time a kernel at that
ceiling would save per call: 247 GB/s for the GPU, a float32 and a float16 FMA
peak measured by a kernel of its own, its own dispatch for call cost, and
229 GB/s for the CPU. `bm apple all` runs every case across its sizes in
under a minute, and `bm apple --help` lists them. It exits `1` when an output
check fails. `docs/apple-gap-map.md` holds one run on the M4 Pro and ranks the
gaps. Its first finding is a setting, not a kernel: at its default
optimization level MPSGraph's placement pass sends square float16 matrix
products to the Neural Engine, where they run about 2.7 times slower than on
the GPU, and `MPSGraphOptimizationLevel0` keeps them on the GPU at MPS's speed.
The ranked gaps are Accelerate's single-threaded `vDSP_vadd` and level-1 BLAS
at DRAM sizes, its skinny `cblas_sgemm` shapes, and MPS float32 GEMM at 0.88 of
the FMA peak; MPS float16 GEMM already reaches 0.96.

`bm cpu cache` maps the CPU caches and memory latency with a pointer chase. It
cuts a buffer into 128-byte slots, one cache line each, links them into one
cycle with Sattolo's algorithm, and times 2^20 loads of `p = *(void **)p`,
each waiting for the one before it, 21 samples per size, at four sizes per
doubling from 4 KiB to 1 GiB. It prints a line per size as it finishes, then
the levels:

```sh
$ ./build/bm cpu cache --core p --json-out /tmp/chase.json
cpu.chase.p.4096 latency_ns=0.688 ghz=4.512 warm_ghz=<n> cycle_len=32 slots=32 sink=0 drift=false min_region_ticks=16732.7 page_faults=1 page_reclaims=6 fault_share=0.00046 locked=true valid=true
...
cpu.chase.p.1073741824 latency_ns=127.150 ghz=4.512 warm_ghz=<n> cycle_len=8388608 slots=8388608 sink=3328826 drift=false min_region_ticks=3070095.5 page_faults=0 page_reclaims=43 fault_share=1.5e-05 locked=true valid=true
cpu.chase.p l1_ns=<n> l2_ns=<n> slc_ns=<n> dram_ns=<n> last_ns=none steps=128KiB,... levels=<n> open=<ratios> tail=level clocked=<n>/73 clock_refused=<n> busy=ECPU:<share>,PCPU:<share>,PCPU1:<share> placement=ok paged=<n> locked=1GiB wall_s=<s>
```

A level opens at a size when each of the next three sizes is within 1.2 times
of it, up or down, bounds included, so none of the last three sizes of a
curve opens one. A step is the first size that, with the two sizes after it,
reads more than 1.5 times the median of the level's sizes so far. So one or
two slow sizes, such as a size whose samples another process preempted, stay
inside the level or the climb they interrupt. `steps=` and `step_bytes` give
the level's last size, the one before its step. The sizes still climbing
between two levels belong to neither. A level's plateau is the median of its
sizes within 1.2 times, up or down, of the median of all its sizes. That
leaves out the end of the climb into the level, which an E core's L2 opens
on, the start of the climb out of it, which a P core's L2 holds before its
step, and sizes whose samples another process preempted, whichever end of
the level climbs. Each size's `ghz` is the mean clock of the busiest cluster
of the kind asked for over that size, from its `clocks` residency and each
state's frequency in the I/O registry. It is taken only when that cluster's
performance states hold at least half of the size's span, every other
cluster of the kind that does agrees with it within 5%, and none that falls
short would reach half with the time its residency does not account for;
otherwise the size's clock is `none`. Where every size from the level's first
through the step has a clock, the step must also hold in cycles. So the clock of a cluster that drops from
2592 to 1020 MHz partway through the L1, as one E sweep's did, is not a step,
and neither is a clock change at memory sizes, whose latency is set in
nanoseconds. `clocked=` counts the sizes with a clock and `clock_refused=` the
sizes where the nanoseconds stepped and the cycles did not; `open=` gives each level's largest ratio
among the three sizes that opened it, which across the 69 sweeps recorded
reached 1.1999 while the nearest four sizes that missed read 1.2029, so where
an L2 opens can move by a size between sweeps. A curve that ends inside its
last level says `tail=level`; one that ends climbing says `tail=climbing` and
has neither `dram` nor `last`. `include/baremetal/cpu_cache.h` states the
rule in full. The first level is `l1`, with `l2` and `slc` after it and
`level4` and on for any more. When the curve ends inside its last level, that
level is `dram` if the sweep reached 1 GiB, because the default sweep starts
inside the first cache and ends 64 times past the largest one, and `last`
(`last_ns=`) if `--max-size` cut it short, because it may end inside a cache:
on the M4 Pro a sweep to 4 MiB ends inside the L2 on both kinds of core, and
one to 16 MiB usually ends on the climb to memory. The names are positions,
not something the chase can see.

Before each size, not during it, the sweep reads its core's clock from the
time 2^20 dependent adds take, one cycle each, as `warm_ghz`. The adds run in
one loop of assembly so the chain stays in a register in every build; with
the chain split across blocks a Debug build read an E core 23% slow. A clock
change between the reading and the size's samples is not seen. A reading
below the lowest state of the core's cluster, 1020 MHz for E and 1260 MHz for
P on the M4 Pro, is not a clock: the thread lost its core during the chain,
as a background E thread did at one to twelve sizes a sweep, down to 0.35
GHz. Such a reading is taken again up to three times, and `warm_ghz` is
`none` when every one reads low. A P sweep then spins until
that reads within 3% of the fastest state in the I/O registry's tables, 4512
MHz on the M4 Pro, for at most 1 s before the first size and 0.1 s before each
later one. The 0.2 s spin before the first size alone left one P sweep in five
running its first twelve sizes at 3.2 to 3.9 GHz while both P clusters reported no
busy time, and its `l1` read 0.78 ns instead of 0.66. Every size's result carries `cycle_len`, which equals `slots`
when the chain visits every slot once, the slot the chase stopped at as
`sink`, `drift` from the first and last fifth of its samples,
`min_region_ticks`, the shortest sample in 41.667 ns ticks, and the level it
fell in; its `details` hold the sweep's levels with their `open_ratio` and
`plateau_last_bytes`, the `tail`, `clocked_sizes`, `clocked_steps` and
`clock_refused`, each cluster's busy share, the placement and `locked_bytes`.
Each size also carries `ghz` and `warm_ghz`.

The sweep wires its buffer with `mlock`, or the largest half, quarter and so on
of it that `mlock` accepts, so the system cannot take the pages being timed
away. On the M4 Pro, as an ordinary user, `mlock` wired the whole 1 GiB:
`RLIMIT_MEMLOCK` is unlimited and the kernel's cap, `vm.user_wire_limit`, is
19.6 GB. Each size also records the page faults and reclaims of the whole
process over its warmup and samples. When those, charged 1 µs each, add up to
more than 1% of its samples' time, or number more than one per 4096 loads, the
size is `valid=false` with level `paged`, it is left out of the levels, and
`paged=` on the last line counts it. Before the buffer was wired, an E sweep
under memory pressure took about 186 reclaims per page of its 1 GiB buffer and
read 0.9 to 2.8 µs per load at its largest sizes, the cost of the refaults
rather than of the memory. With it wired, P and E sweeps with 11.6 of 12 GB of
swap in use took 1 to 213 reclaims per size, all of them of other pages, and
no size was flagged.

On the M4 Pro, P-core sweeps read 0.66 to 0.78 ns to 128 KiB, the size
`hw.perflevel0.l1dcachesize` reports, the same three-cycle load at a lower
clock when other work shares the machine, and 5.7 to 7.7 ns from 210 KiB to
2.4 MiB. The latency creeps up inside the 16 MiB that
`hw.perflevel0.l2cachesize` reports, to 8 to 10 ns at 8 to 9.5 MiB in most
sweeps, then climbs without a flat stretch through 16 MiB (18 to 23 ns in most
sweeps) and 32 MiB (54 to 103 ns) to 113 to 119 ns at 64 MiB and 122 to 129 ns
at 1 GiB. The 42 P sweeps to 1 GiB recorded with a random chain all give three
levels: `l1`, `l2` with its step at 4.76 to 11.3 MiB, and `dram` at 119.5 to
123.2 ns. None gives an `slc`: the climb has no plateau for the rule to settle
on. So from a P core the chase sees the L2 stop holding the buffer well before
its reported size, and the system level cache does not show as a level of its
own.

The L2 plateau moves with the P cluster the thread ran on, and each P cluster
has its own L2. In a pair of sweeps with seeds 1 and 2, sizes from 512 KiB to
4 MiB read 6.0 to 6.7 ns on one cluster and 7.0 to 7.8 ns on the other; each
result's `clocks` says which cluster was busy. Over the fifteen P sweeps
recorded since the clock check the `l2` plateau read 5.93 to 6.10 ns. In an
earlier sweep whose `l1` read 0.78 ns it read 7.03 ns, both about 17% above
the others: the same loads at a lower clock, though its residency put the
cluster at 4512 MHz. A second busy P core does the same. In five P sweeps
taken while another process held one core at 100%, three read `l1` at 0.75
to 0.77 ns and `l2` at 6.3 to 6.8 ns, so each spans 12 to 13% over the five; in
one of them every L1 size read 0.751 ns, three cycles at 4.0 GHz, while the
residency still put the cluster at 4512 MHz. The cluster ran near 4.0 GHz
and no warm-up raises it, so the spread of the P plateaus is judged on quiet
sweeps: ones run with no other busy process, as `ps` and the load average
show, whose `l1` reads 0.665 ns. `warm_ghz` may miss a loaded sweep, because
it is read before each size and the other core lowers the clock during it.
Those three read below 97% of 4512 MHz at 7, 32 and 36 of 73 sizes, but a
later sweep beside an `rm` at 80% CPU read 4.38 to 4.51 GHz at all but 2 of
73 sizes while its L1 sizes read 0.74 to 0.88 ns and its `l2` 7.20 ns. The P
sweep's own `busy` shares do not tell quiet from loaded either, 0.22 to 0.49
per P cluster in both. `drift` is something else. In
one sweep started after `sleep 5`, 7 of the 73 sizes showed it, and at 4, 64,
76 and 128 KiB the thread stayed on one cluster for the whole size while the
last fifth of its samples read 0.74 ns against the first fifth's 0.67 ns,
slower at the end, which is the opposite of a clock ramping up. The 36 P
sweeps flagged 0 to 32 sizes each this way. The flag reports them and the median keeps
them; what slows the last fifth is not known. At 1 GiB the sequential chain
read 8.4 to 9.5 ns and the page-local chain 30.5 to 31.2 ns. The page-local
gap to a random chain includes what the translations cost, and also whatever
the memory gains from 128 loads landing in one 16 KiB page.

`--core p` runs the sweep on a `QOS_CLASS_USER_INTERACTIVE` thread. macOS
steers threads by quality of service and pins none, and on the M4 Pro a
`QOS_CLASS_BACKGROUND` thread alone ran on a P core every time, so `--core e`
also marks the process darwin background for the sweep, as `taskpolicy -b`
does. That moved it to the E cluster. Eighteen E sweeps with the buffer
wired, at load averages of 1.4 to 5.3, read an `l1` plateau of 1.23 to
2.95 ns, the same three-cycle load at the cluster's top and lowest clocks,
and its step lands on 64 KiB, `hw.perflevel1.l1dcachesize`, in all eighteen.
Past it the `l2` plateau read 7.8 to 13.8 ns, and the latency jumps between
2.83 and 4 MiB, the 4 MiB `hw.perflevel1.l2cachesize` reports, so the second
step reads 1.68 to 3.36 MiB. In 6 of the 18 the latency then held 120.6 to
123.8 ns from 4 or 4.76 MiB to 13.5 or 19 MiB, which the rule reports as
`slc`, before it climbed to memory. In the ten sweeps of the last two nights
it climbed through those sizes instead, to 168 to 190 ns at 9.51 MiB from 122
to 130 ns at 4.76 MiB, or 69 ns in one sweep at a higher clock; in one of them the first four sizes of that climb stayed
within 1.2 times of the first, at 1.196, and the rule reported an `slc` of
135 ns. The other two climbed straight through as well. In ten later sweeps
the `l2` plateau read 13.64 to 13.83 ns and the `dram` plateau 334.2 to
351.8 ns, 5.1% apart, with one set of five 4.1% apart and the other 2.6%; one of the ten
reported an `slc` of 153.7 ns from 19 to 64 MiB, a stretch none of the
others held, and the other nine climbed from L2 to memory without one. The E memory latency
depends on the E cluster's clock, which the darwin background mark keeps low
unless other work raises it: the eighteen read 260 to 359 ns at 1 GiB and a
`dram` plateau of 226 to 352 ns, while one sweep with more load and 11.6 of
12 GB of swap in use read 169 ns at 1 GiB and a plateau of 161 ns. Other work
also preempts the thread, so the E curve is noisier than the P one. The
placement comes from each cluster's residency over the sweep: `wrong` when the
cores asked for were busy less than half of it even counting the time their
residency does not account for, `ok` when the other kind were, and `unknown`
otherwise. The cluster running the chase has reported between none and half
of an interval longer than about a second, which is why the missing time
counts.

`--pattern sequential` walks the slots in order, which the prefetcher hides,
and `--pattern page-local` randomizes the lines inside each 16 KiB page and
walks the pages in order. `--seed <n>` changes the random order and with it
`sink`, except at the power-of-two sizes up to 256 MiB: there the warmup and
samples, 22 times 2^20 loads, make a whole number of trips around the chain,
so `sink` is 0 for every seed, as it would be after no loads at all, and
`cycle_len` and the latency are what show the chase ran. `--max-size <bytes>` takes a byte count or a number with `KiB`, `MiB`
or `GiB` and refuses a size past physical memory with exit code 2, naming the
24 GiB. A P sweep to 1 GiB takes about 70 to 85 s and an E sweep about 205 to
263 s.

`include/baremetal/linalg.h` holds float32 routines that beat Accelerate where
it runs on one core: `bm_vadd`, `bm_sdot` and `bm_saxpy`, with NEON loops
split across a persistent pool of threads on the performance cores from
256 KiB a call, and `bm_sgemm_skinny`, for products in which M, N or K is at
most 32. `bm vs` times ours against Accelerate's fastest public call for each
case and size, in alternating blocks on separate copies of the inputs, hot
and with `--cold` after the pool has gone idle, checks both outputs, and
prints each median, the ratio and each side's CPU time per call; `bm vs
--help` lists the cases. On the M4 Pro at 16M and 64M elements ours is 2.06
to 2.07 times faster than `vDSP_vadd`, 1.58 to 1.64 than `cblas_sdot` and 1.43
to 1.48 than `cblas_saxpy`, and 1.4 to 7.0 times faster on five skinny
`cblas_sgemm` shapes, using 2 to 8 times Accelerate's CPU energy per call.
It wins at 16 elements for vadd and saxpy but ties or loses from 1024 to
65,536 elements and on sdot at 16, where Accelerate's one core runs an SME2
kernel, loses far more when called after a pause, and loses at
16x1024x1024; `docs/beat-accelerate-cpu.md` has the run, the crossovers and
the reasons.

`bm vs gemm.hetero.f32` times one float32 matrix product cut by rows across the
GPU's tile kernel and a CPU product at the same time, on one set of buffers with
no copies, the split re-sized from each half's own measured rate: on the M4 Pro
it is 1.20 times Apple's fastest single-device call at 2048 cubed, 1.31 at 4096,
1.38 at 4097 and 1.30 at 8192, keeps 97% and 89% of that over a 60 second hold,
and uses about 13% less energy per flop than MPS alone; `bm hetero` reports what
the two halves cost each other, and `docs/hetero-gemm.md` has the runs.

`bm cpu sme-peak` measures the CPU's Scalable Matrix Extension: FMOPA outer
products in float32, float16 and bfloat16, streaming vector and ZA
multiply-adds, streaming loads, on 1 to 10 threads, and the cost of entering
streaming mode. On the M4 Pro there is one matrix engine per performance
cluster: float32 outer products reach 1.91 TFLOPS on one thread and 3.7 to 4.1
TFLOPS on two or more. `include/baremetal/sme.h` has streaming kernels built on
it (`bm_sme_vadd`, `bm_sme_saxpy`, `bm_sme_sdot` and `bm_sme_sgemm` for any
row-major shape), and the `sme.vadd`, `sme.sdot`, `sme.saxpy` and
`sme.sgemm.skinny` cases of `bm vs` time them against Accelerate's fastest
call at the sizes of the NEON cases they sit beside, so one table has our
threaded NEON loop, our streaming kernel and Accelerate; `bm vs` also checks
every output, prints each side's CPU time per call, and exits `1` when a check
fails. `docs/sme-kernels.md` holds one run: vadd wins from 65,536 elements up
(1.2 times at 65,536 and 1.10 at 67 million), GEMM wins 3.3 times at
8x4096x4096 and 2.1 times at 4096x4096x17, and sdot, saxpy at 1,024,
16x1024x1024 and the square GEMMs still lose to Accelerate, with the energy
each call costs beside it.

Run `bm` with no arguments for the command list. The exit code is `0` on
success and `2` for a bad or unknown command, option or argument, which covers a
`bm gpu asm` listing line that does not assemble, a
section or a function that is not there and a patch into a zero-fill section
that holds no bytes in the file to replace, and a `bm archive replace` body file
that cannot be read, is empty or is too short for its section, or `--inner` on
a section that holds no Mach-O image. It is `1` when the work itself fails: a
read or a write, `bm archive dump` on a file with no GPU slice to print, a
patch that would run past the end of its section, a `bm archive build` whose
source Metal refuses, a `bm archive replace` whose rebuilt archive the parser
refuses, a `bm archive run` that finds any differing word or whose archive
Metal rejects (`rejected=yes`), every `bm gpu patch-test` run that does not end
in `edited_code_ran`, a `bm timer` whose clock does not advance or whose GPU
dispatch fails, a `bm clocks` that cannot read IOReport or whose GPU load
fails, a `bm gpu dispatch` in which a command buffer failed or the count
kernel's counter differs from `expected_work_count`, a `bm mem bandwidth`
in which a run failed its check or a median at 256 MiB or more exceeds
273 GB/s, a `bm gpu cache` whose sizes counted any failed attempt, and a
`bm cpu cache` whose chain missed a slot or whose placement is `wrong`, and a
`bm vs` whose row failed its output check.
`bm gpu cache` exits `2` as well for a `--max-size` past the GPU's
recommended working set. `bm clocks --sudo-power`
exits `3` when sudo refuses to run powermetrics without a password or cannot be
started. `bm info --help`, `bm archive --help`, `bm timer --help` and
`bm clocks --help` describe the options each command takes, `bm gpu --help`
lists the `gpu` subcommands `corpus`, `run-corpus`, `patch-test`,
`dispatch`, `coverage`, `stop-walk`, `isa-table`, `disasm`, `diff`, `confirm`,
`asm`, `cache` and `saxpy`, `bm mem --help` lists `bandwidth`, `bm cpu --help`
lists `cache` and `sme-peak`, and `bm gpu <subcommand> --help`, `bm mem
<subcommand> --help`
and `bm cpu <subcommand> --help` describe the options of each one. Nothing needs
elevated privileges except `bm clocks --sudo-power`, which asks through
`sudo -n` and never prompts.

## Install

Install into a prefix you own, so no step needs `sudo`:

```sh
cmake --install build --prefix "$HOME/.local"
```

The install tree carries `lib/libbaremetal.dylib`, the public headers, and a
CMake package config. A consumer finds the package through `CMAKE_PREFIX_PATH`:

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/.local"
```

```cmake
find_package(baremetal 0.1 REQUIRED)
target_link_libraries(your_target PRIVATE baremetal::baremetal)
```

## Plan

The library is a step towards a measurement and machine-code toolkit:

- benchmarks that time CPU, GPU and memory work into a results document
- reading and writing the M4 GPU's own machine code, so compute and AI code
  can use what Metal hides
- the same facts and tools on Apple Silicon M1 to M5

The document format, the code that writes it, and the timers and run policy
that fill a result with timed runs exist, and every timed run records the GPU
and CPU clocks and power around it. GPU dispatch latency, memory bandwidth on
the CPU and the GPU, the GPU's load latency at each cache level, and the CPU's
load latency at each cache level from `bm cpu cache` are the benchmarks that
use them; no compute benchmark exists yet. Reading the M4 GPU's
machine code has started: `bm archive`
compiles a kernel into a serialized archive, edits bytes inside its
`__compute` section, writes a `__compute` body of any size into it, and runs
the result against the kernel compiled from source, and `bm gpu patch-test`
proves that an edited constant runs. `bm gpu disasm` lists a body's
instructions through a table of encodings whose named fields were each
proved by a patch run on the GPU, and `bm gpu asm` assembles such a listing,
edited as text, back into bytes (`docs/isa/g16.md`). `bm info`, `bm archive`,
`bm gpu`, `bm timer`, `bm clocks`, `bm mem` and `bm cpu` have been run only on
the M4 Pro this repository was developed against.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) first; its clean-room rules are
binding.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
