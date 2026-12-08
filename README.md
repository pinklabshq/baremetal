# baremetal

`baremetal` is a C11 and Objective-C library for Apple Silicon with a `bm`
command-line tool. Today it reads this machine's chip, core, cache, memory and
GPU facts from `sysctl`, the IORegistry and Metal, and it compiles Metal source
into a serialized binary archive, reads the GPU slice of one back into its
segments, sections and notes, and replaces bytes inside a section.

Two rules hold everywhere in this repository: every number ships with its raw
samples, and every decoded instruction is confirmed on hardware.

## Requirements

- Apple Silicon Mac running macOS 15.0 or later
- Command Line Tools (`xcode-select --install`); no full Xcode needed
- CMake 3.21 or later

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build
```

The tests labelled `hw` need the GPU: they read this machine and compile Metal.
`ctest --test-dir build -L hw` runs those, and `ctest --test-dir build -LE hw`
runs the ones that need no hardware, which build hand-made layouts, sweep the
parser over every truncation of one, and write an image through a temporary
file. `-DBM_SANITIZE=address` builds every target with AddressSanitizer, which
is how the tests that parse untrusted bytes prove they read nothing unchecked.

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

`bm archive build` compiles a kernel at runtime and writes a serialized Metal
binary archive, `bm archive dump` prints the GPU slice of one as JSON, and
`bm archive patch` replaces bytes at an offset inside a named section:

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

Section and note offsets in the dump count from the start of the slice, the way
`otool -l` prints them; `file_offset` counts from the start of the file. An
archive is a fat file whose magic `lipo` does not read, so cut the slice out
with `dd` before handing it to `otool`.

A patch may not run past the end of its section: a section's length decides
where every later offset sits, so changing it is a rewrite of the slice and not
a patch.

Run `bm` with no arguments for the command list. The exit code is `0` on
success and `2` for a bad or unknown command, option or argument, which covers a
section or a function that is not there and a patch into a zero-fill section
that holds no bytes in the file to replace. It is `1` when the work itself
fails: a read or a write, `bm archive dump` on a file with no GPU slice to
print, a patch that would run past the end of its section, and a
`bm archive build` whose source Metal refuses. `bm info --help` and
`bm archive --help` describe the options each command takes. Nothing needs
elevated privileges.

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

- benchmark results with their raw samples as JSON
- reading and writing the M4 GPU's own machine code, so compute and AI code
  can use what Metal hides
- the same facts and tools on Apple Silicon M1 to M5

Reading the M4 GPU's machine code has started: `bm archive` compiles a kernel
into a serialized archive and edits bytes inside its `__compute` section.
Decoding and rewriting that machine code does not exist yet. `bm info` and
`bm archive` have been run only on the M4 Pro this repository was developed
against.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) first; its clean-room rules are
binding.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
