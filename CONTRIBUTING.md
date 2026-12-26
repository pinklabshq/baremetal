# Contributing

## Clean room

This repository describes how Apple Silicon actually works, so its facts have to
come from hardware, not from someone else's source tree.

- No code, tables, or text copied from GPL or non-commercial sources. That
  includes agx-re and the Mesa AGX driver. You may read them for hints, and
  nothing more: every fact you take from them has to be confirmed on your own
  Mac before it appears here.
- Permissive sources are welcome, and must be attributed. A fact or a table from
  dougallj/applegpu (BSD-3-Clause) carries a comment naming the source and its
  licence. Copy the notice the licence requires.
- Prefer your own measurement over any published table. If `sysctl`, the
  IORegistry, or a kernel you ran yourself disagrees with a document, the
  hardware wins and the comment says how you checked.
- Every number ships with the raw samples that produced it.

## Hardware-first rules

- One measuring process at a time on a machine. Benchmarks, timings, and GPU
  runs are exclusive, because two of them at once measure the scheduler.
- Shaders compile at runtime through Metal. Never add a build step that needs
  Xcode or the offline Metal toolchain; Command Line Tools are enough.
- Everything runs as a normal user. A path that needs `sudo` is opt-in behind a
  flag, and `--help` says so.
- Pin exact versions of external dependencies.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j "$(sysctl -n hw.ncpu)"
ctest --test-dir build -j 10
```

Give `-j` a number. With the Makefile generator a bare `-j` starts every
compile that is ready at once, which on a clean tree is hundreds of clang
processes. When several trees build on one Mac at the same time, split the
cores between them instead of giving each one all of them.

Warnings are errors: `-Wall -Wextra -Werror` is on for every target. The tests
land in `build/tests/`, and `ctest --test-dir build -L hw` runs the ones that
need the GPU. Every `hw` test is `RUN_SERIAL`, so `-j` runs the others side by
side and then each `hw` test alone: the parallel part is not a measurement,
and only the `hw` part needs the machine to itself.

Add `-DBM_SANITIZE=address` when you touch a parser. A test that reads bytes
from a file only proves it checks every offset when a sanitizer is watching, so
`cmake -S . -B build-asan -DBM_SANITIZE=address` is part of the job for that
code.

## Layout

- `include/baremetal/` holds the public headers. `baremetal.h` is the umbrella:
  it includes `status.h`, which holds `bm_status`, and one header per subject.
  Every other header includes `status.h` itself and gets one include line in
  `baremetal.h`, except `dispatch.h`, `gpu_cache.h` and `cpu_cache.h`, which a
  caller includes by name.
- `src/` holds the library sources, one file per subject. The device facts and
  their JSON go with `device.m` and `device_json.c`. Reading and rebuilding a
  binary archive is pure C in `archive.c`. Compiling Metal source into one is
  Objective-C in `archive_compile.m`, and running an archived pipeline against
  a reference kernel is Objective-C in `archive_run.m`; those two need a GPU.
  The sample statistics and the result a benchmark fills go with `samples.c`,
  the results document, with the objects a result may carry, with
  `results_json.c`, and the run that edits a binary archive and dispatches it
  with `patch_test.m`.
  The CPU clocks and the timer self-test go with `timer_cpu.c`, the GPU half
  with `timer_gpu.m`, and the run policy with `run_policy.c`. Timing a GPU
  dispatch four ways is Objective-C in `gpu_dispatch.m`, and timing one GPU
  thread's dependent loads at each working-set size is Objective-C in
  `gpu_chase.m`; those two and `timer_gpu.m` are the timing code that needs a
  GPU. Memory bandwidth is C in
  `mem_bandwidth.c` for the CPU, with the byte counts, the closed form and the
  result parameters both sides share, and Objective-C in `gpu_bandwidth.m` for
  the GPU. The clock and power snapshot goes with
  `clocks.m`, which reads IOReport through `dlopen` of
  `/usr/lib/libIOReport.dylib` and declares the entry points it calls itself,
  since the library has no public header, and the `--sudo-power` path, which
  runs and parses `powermetrics`, with `powermetrics.c`. The pointer chase
  that maps the CPU caches is pure C in `cpu_chase.c`: building the chains,
  finding the levels in a latency curve, and the timed sweep on a thread of
  the quality of service the caller asks for.
- `tools/bm/` holds the CLI. A new subcommand is one `tools/bm/cmd_<name>.c`, a
  prototype, its summary declaration and a line in the command table in
  `tools/bm/main.c`, and one line in the `bm` sources list. A command with
  subcommands of its own dispatches them from a table in its `cmd_<name>.c`, as
  `cmd_gpu.c` does. A subcommand there is a static function in that file, like
  `corpus` and `run-corpus`, or a file of its own that the table reaches through
  a prototype, like `patch-test` in `cmd_gpu_patch.c`, `dispatch` in
  `cmd_gpu_dispatch.c` and `cache` in `cmd_gpu_cache.c`. `cmd_mem.c` is a
  second such group, whose `bandwidth` is a static function in that file, and
  `cmd_cpu.c` a third for `bm cpu`, with `cache` as a static function in it.
  `info` lives in `main.c`.
- `tests/` holds one program per subject, or two when only part of a subject
  needs the GPU, so the other part runs without the `hw` label, added with
  `bm_add_test(<name> SOURCES <files...> [LABELS <labels...>])` in
  `tests/CMakeLists.txt`. Label a test `hw` when it needs the GPU. One program
  may instead run its GPU half only when given an `hw` argument and be
  registered twice, as `test_gpu_dispatch`, `test_gpu_chase` and
  `test_cpu_chase` are: once plain, and once with `add_test` as
  `gpu_dispatch_hw`, `gpu_chase_hw` or `cpu_chase_hw` with the argument and
  the `hw` label, which a timed run carries as well. A
  program that a runner times but that asserts nothing is a plain executable
  there, not a test. A check that reads the built library instead of running
  it, such as `check_isb.sh`, is a script registered with `add_test`.
- `tests/kernels/` holds the Metal sources the tests, the commands and the
  examples in the README compile at runtime. `dispatch.metal` is the same bytes
  as the source `gpu_dispatch.m` embeds, which `test_gpu_dispatch` checks, and
  `stream.metal` the same bytes as `gpu_bandwidth.m` embeds, which
  `test_bandwidth` checks, and `chase.metal` the same as the source
  `gpu_chase.m` embeds, which `test_gpu_chase` checks, so each pair changes
  together.
- `docs/isa/` holds what this machine showed about the GPU's binary formats,
  one page per format, with every offset and the evidence for it.
- `schema/` holds one JSON Schema per document version. A format and the code
  that writes it change in the same commit, and a document that does not
  validate against its schema is a bug.
- Both source lists in `CMakeLists.txt` take one line per file.

## Style

- C11 for C sources, ARC for Objective-C, both against a macOS 15.0 deployment
  target, which the build sets when you do not.
- Every file under `src`, `include`, `tools`, `tests`, and `cmake`, and every
  `CMakeLists.txt`, starts with an `SPDX-License-Identifier: Apache-2.0` line:
  `//` in C and Objective-C, `#` in CMake.
- Comments explain what the code does and why a hardware fact is what it is.
  They do not narrate the edit.

## Commits

Conventional Commits, small and ordered so the sequence reads as an argument.
Keep hooks on; do not pass `--no-verify`.

## Licence

Apache-2.0, and contributions are accepted under the same terms. See
[LICENSE](LICENSE).
