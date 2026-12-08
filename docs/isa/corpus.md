# The kernel corpus

`bm gpu corpus --out tests/corpus` compiles a matrix of small Metal kernels at
runtime and writes, for each one, the source and the machine code the Apple GPU
compiler emitted for it. Later measurements of this machine's instruction set
read it: two rows that differ in one token differ in the instructions that token
controls.

Nothing here uses the offline `metal` compiler. Each row goes through
`newLibraryWithSource` with `MTLMathModeSafe`, its compute pipeline is added to
an `MTLBinaryArchive`, the archive is serialized, and the code is read back out
of the serialized file.

## Regenerating

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/bm gpu corpus --out tests/corpus
./build/bm gpu corpus --check
```

`--out` writes `<name>.metal`, `<name>.bin` and `index.json`, and prints the
number of distinct sources and bodies before the `corpus kernels=` line.
`--check` compiles the matrix again and compares every body, every source and
the whole index with the directory (default `tests/corpus`). It prints one line
per file that differs, naming the row and the first differing offset, or the
first differing line of `index.json`, and exits 1. It takes about 2 s; the
hardware test `corpus_check` runs it with a 60 s timeout.

## What a body is

A serialized archive is a fat file. Its GPU slice (`cputype 0x1000013`) carries
a `__TEXT,__compute` section, and that section is itself a Mach-O object file
with one segment of six sections and an `LC_SYMTAB`. Compiling one source
several times in one process and comparing the results gives:

| nested section | size in `base` | across compiles in one process |
| --- | --- | --- |
| `__TEXT,__text` | 0x78 | identical |
| `__GPU_METADATA,__compute` | 0x1c8 | identical; holds pooled literals |
| `__GPU_REMARKS_MD,__compute` | 0 | empty |
| `__GPU_LD_MD,__compute` | 0xf8 | differs: 15 bytes from `+0x3a` between the first and second compile, then a counter at `+0xc0` that grows with each compile |
| `__GPU_ARCH_LD_MD,__compute` | 0x28 | identical |
| `__GPU_STATS_MD,__compute` | 0x60 | differs on every compile, from `+0x18` |

What the metadata sections encode was not identified. Only the code is stable,
so the body of a row is the nested `__TEXT,__text` range and nothing else, and
`--check` compares code, not the section.

`__TEXT,__text` holds two programs. The nested symbol table places
`_agc.main.constant_program` at body offset 0 and `_agc.main` at 0x40 in every
row of this corpus.

Each `index.json` entry holds:

| field | meaning |
| --- | --- |
| `name`, `axis`, `value`, `type` | the row, the axis it varies, the value it takes, its storage type |
| `options` | the compiled function and the math mode |
| `body.size`, `body.offset`, `body.sha256` | the code's length, its offset inside `__TEXT,__compute`, its digest |
| `programs` | each symbol of the code section and its offset inside the body |
| `compute.offset`, `compute.size` | where `__TEXT,__compute` sits in the slice and its size |
| `arch`, `build` | `MTLDevice.architecture.name` and the macOS build |

A patch writes at `__TEXT,__compute` + `body.offset`.

## The kernel

Every row but two is one template with seven defines. In outline, without
the operation macros and the unroll pragmas:

```
#define TYPE float
#define OP fadd
#define K 1.0f
#define LIVE 1
#define BUF x
#define OFF 0
#define POS thread_position_in_grid

kernel void base(device TYPE *out [[buffer(0)]],
                 const device TYPE *x [[buffer(1)]],
                 const device TYPE *y [[buffer(2)]],
                 constant float &a [[buffer(3)]],
                 uint i [[POS]])
{
    TYPE v[LIVE];
    for (int j = 0; j < LIVE; ++j) v[j] = BUF[i + OFF + j];
    TYPE acc = OP(v[0], (TYPE)K * y[i]);
    for (int j = 1; j < LIVE; ++j) acc = OP(acc, v[j]);
    for (int j = LIVE - 1; j > 0; --j) acc = OP(acc, v[j]);
    out[i] = acc;
}
```

With the defaults it computes `x[i] + y[i]`. Each loop carries
`clang loop unroll(full)`. The CPU reference in `src/corpus.m` computes the same
thing in the row's type, with integer arithmetic wrapping through the unsigned
type of the same width.

The run path fills `x` with values of both signs above and below one that are
not powers of two, and `y` with signed powers of two, each picked by a hash of
the index so no offset the address axis reads lands on a repeat; `a` is 2. No
input is zero, every input is exact in `half`, and `K * y` is exact for every
literal, so the reference agrees with the machine whether the compiler fuses
the multiply into the add or not.

## The axes

`index.json` names six axes. The storage type is not one of them: every entry
carries it in `type`, and rows of one operation on different types are rows of
the operation axis.

| axis | rows | values | types |
| --- | --- | --- | --- |
| `operation` | 87 | `base`, and float add, subtract, multiply, FMA, min, max, negate, absolute value, integer add, multiply, shift | the eleven on `f32` and `f16`; add, subtract, multiply, integer add, integer multiply and shift on `i32`, `u32` and `i16` |
| `constant` | 24 | float literals 0, 1, 1.5, 2.5, -1, 3.14159, 1e30; integer literals 1, 255, 256, 65535, 65536 | float literals on `f32`, `f16` and `i32` (not 1e30 on `i32`); integer literals on `i32` |
| `register` | 21 | 2, 4, 8, 16, 32, 64, 128 live values | `f32`, `f16`, `i32` |
| `address` | 11 | buffer 2; element offsets 0, 1, 2, 64, 4096 | buffer on `f32`; offsets on `f32` and `i32` |
| `thread` | 6 | threadgroup position, SIMD lane | `f32`, `f16`, `i32` |
| `special` | 2 | `saxpy-f32`, `tid-tg` | `f32` |

The operation axis also holds `f32` rows that cross an operation other than add
with a second axis: with the literals 1.5, 2.5 and 3.14159 (`op-fmul-k1p5`) for
the eight two-operand operations; with 8 live values (`op-fmul-l8`) for
subtract, multiply, FMA, min, max, integer add and integer multiply; with 64
(`op-fmul-l64`) for subtract, multiply, FMA, min and max; and with offset 1
(`op-fmul-o1`) for all ten. Negate and absolute value read one operand, so they
cross only the offset, and the integer operations stay out of the long chains,
whose values would leave the range of `int`.

Float operations are not generated on integer storage, and 1e30 is not
generated on `i32`: converting an out-of-range float to an integer is undefined
in both languages.

Names are `<axis>-<value>`, with `p` for a decimal point: `const-f32-1p5`,
`op-fmul-f32`, `reg-64`, `addr-off-4096`, `tid-lane`.

A special row is written out in full. `saxpy-f32` is `out[i] = fma(a, x[i],
y[i])`. `tid-tg` reads two special registers, the grid position `i` and the
threadgroup position `lid`, and writes `out[i] = (float)lid`.

Every row records how many single-token changes of `base` it makes, and
`tests/test_corpus.c` counts the differing tokens between the committed
`base.metal` and each committed `.metal` and checks that the two agree.

## Rows that compute the same function

`bm gpu run-corpus --cross` runs every row once and compares it with the
reference of every row of its type. It fails when two rows that compute
different functions agree at every element, and when two that compute the same
function differ anywhere. These rows compute the same function, either because
their sources are identical or because their storage type makes two spellings
equal:

- `base`, `op-fadd-f32`, `const-f32-1` and `addr-off-0` have one source, as do
  `op-fadd-f16` and `const-f16-1`.
- `op-fsub-<t>` and `const-<t>-neg1` for `f32`, `f16` and `i32`: adding -1
  times `y` is subtracting `y`.
- On `i32`, `u32` and `i16`, `op-fadd` and `op-iadd` both add, and `op-fmul` and
  `op-imul` both multiply.
- `op-fadd-i32`, `op-iadd-i32`, `const-i32-1`, `const-i32-1p5` and
  `addr-i32-off-0`: 1.5 converts to the integer 1.

The run over 151 rows tries 8,274 ordered pairs of one type; 8,224 differ and
the 50 listed here agree.

## The register axis

A row of `LIVE` values loads `LIVE` distinct elements and needs every one after
the first pass ends, and `MTLMathModeSafe` does not reassociate the chain, so
the values stay live together. Body length in bytes:

| live | `f32` | `f16` | `i32` |
| --- | --- | --- | --- |
| 2 | 154 | 154 | 158 |
| 4 | 222 | 222 | 226 |
| 8 | 354 | 354 | 362 |
| 16 | 610 | 610 | 634 |
| 32 | 1122 | 1122 | 1178 |
| 64 | 2264 | 2146 | 2266 |
| 128 | 4876 | 4222 | 4442 |

`test_corpus` fails when a body in any of the three series is not longer than
the one before it.

## Where a literal lands

Observed on this machine, not decoded. A literal the encoding can carry sits in
the code as a short immediate field; one it cannot is pooled in
`__GPU_METADATA` and the code loads it.

- `const-f32-1p5` and `const-f32-2p5` differ in one byte, at body offset 0x63:
  `0xb9` and `0xc5`. Writing other codes there and running with the matching
  `--const` gives 0 mismatches over 16,777,216 elements for 0.25 (`0x91`),
  0.5 (`0xa1`), 2.0 (`0xc1`), 3.0 (`0xc9`), 4.0 (`0xd1`) and 16 (`0xf1`).
- An integer literal multiplies `y`, and the compiler turns the multiply into
  shifts: `const-i32-255` and `const-i32-65535` have one form and differ in
  three bytes, at 0x66, 0x67 and 0x69.
- `const-f32-3p14159` and `const-f32-1e30` have identical bodies; their values
  live in `__GPU_METADATA`, outside the body.

## Running a row

```
./build/bm gpu run-corpus saxpy-f32
./build/bm gpu run-corpus const-f32-1p5 --body patched.bin --const 2.0 --n 16777216
./build/bm gpu run-corpus --all
./build/bm gpu run-corpus --cross
```

The run compiles the row, serializes its archive, replaces the code range with
`--body` when one is given, reloads the pipeline from the archive with
`MTLPipelineOptionFailOnBinaryArchiveMiss`, runs one thread per element and
counts the outputs that differ from the CPU reference: the row's own, or the
one `--ref` names. Without that option a miss compiles the function from source
and runs it, which would hide a patch; the test `corpus_run` asks an archive
for a pipeline it does not hold and expects an error.

The archive is found only when the library, the compile options and the
pipeline descriptor agree with what it was built from, so the run compiles the
row's source again with `MTLMathModeSafe` before the reload.

A threadgroup is 256 threads, or the largest multiple of 32 the pipeline
allows. A row that reads the threadgroup or the lane position writes only the
indices below one group or one SIMD group, and every later thread rewrites them
with the same value.

`run-corpus` exits 2 for an argument it refuses, with the reason: an unknown
row or `--ref`, a `--ref` of another type, a `--body` of the wrong length
(naming both lengths), or `--const` where the reference does not read a
literal, which is negate, absolute value, both special rows and `--all`. It
exits 1 for a mismatch or a Metal failure.

## Limits

`tests/corpus` stays under 4096 KB, which `test_corpus` checks by summing the
blocks its files take, as `du -sk` does. `--check` stays under 60 s, the
timeout of `corpus_check`.
