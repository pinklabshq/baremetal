# baremetal

`baremetal` is a C11 and Objective-C library for Apple Silicon with a `bm`
command-line tool. Today it reads this machine's chip, core, cache, memory and
GPU facts from `sysctl`, the IORegistry and Metal, and prints them as JSON.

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

`ctest --test-dir build -L hw` runs only the tests that need the GPU.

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

Run `bm` with no arguments for the command list. The exit code is `0` on
success, `2` for a bad or unknown command or option, and `1` when a read or a
write fails. `bm info --help` describes the options `bm info` takes. Nothing
needs elevated privileges.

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

None of that exists yet. Only `bm info` runs today, and only on the M4 Pro
this repository was developed against.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) first; its clean-room rules are
binding.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
