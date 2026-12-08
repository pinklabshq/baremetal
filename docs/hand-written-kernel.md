# Running a hand-written kernel

This page takes a kernel from a text listing to a run on the GPU that is
checked bit for bit against the CPU, using `tests/kernels/saxpy.s`, which
computes `out[i] = fma(a, x[i], y[i])`. Every output below was measured on an
M4 Pro (applegpu_g16s) under macOS 27.2. The syntax is the one
[`isa/g16.md`](isa/g16.md) describes under "Assembly syntax", and the archive
rebuild is the one [`isa/archive.md`](isa/archive.md) describes.

## The listing

```
sr 160
ld.wait r0, u1, r1 unk0=0x1 unk1=0x1
ld.wait r2, u2, r1
ffma r0, u8, r2
st r0, u0
stop
```

`saxpy.s` is the code of `_agc.main` and nothing else, so it starts at `sr`:
the run keeps the constant program and its fill that come before `_agc.main`
in `__text`, and writes the listing over the rest. Line by line:

| line | what it does |
| --- | --- |
| `sr 160` | reads the grid position `i`; the loads read it as `r1` |
| `ld.wait r0, u1, r1 unk0=0x1 unk1=0x1` | `r0 = x[i]`; `u1` holds the base address of `x` |
| `ld.wait r2, u2, r1` | `r2 = y[i]` |
| `ffma r0, u8, r2` | `r0 = a * r0 + r2`, rounded once |
| `st r0, u0` | `out[i] = r0` |
| `stop` | ends the program |

The first load's `unk0=0x1 unk1=0x1` are copied from the compiler's listing.
What they mean is unconfirmed: clearing either changed no output.

There is no bounds check, because the listing has no branch. The run
dispatches exactly `n` threads with `dispatchThreads`, so no thread reads or
writes past `n`.

## The host kernel and its uniforms

The listing runs inside the archive of `tests/kernels/saxpy_host.metal`, which
has the corpus signature (`out` at buffer 0, `x` at 1, `y` at 2, the scalar `a`
at 3) and computes `fma(a, x[i], -y[i])`. The driver fills the uniforms by the
host pipeline's own layout, so the listing must read each value where the host
compile put it. Which number a scalar gets is the compiler's choice; list the
host to see it:

```
$ ./build/bm gpu disasm tests/kernels/saxpy_host.metal
...
0x0040  1c a0 10 06                                sr 160
0x0044  67 10 54 00 01 01 20 00 51 01 00 40 46 00  ld.wait r0, u1, r1 unk0=0x1 unk1=0x1
0x0052  67 00 44 04 02 01 20 00 51 01 00 40 46 00  ld.wait r2, u2, r1
0x0060  09 01 0e 11 91 04 02 c2                    unk_0900060001000000 unk0=0x1 unk1=0x221 unk2=0x30808124
0x0068  e7 00 54 00 00 01 21 00 11 00 00 90 11 00  st r0, u0
0x0076  0e 00 00 00                                stop
```

The host's FMA negates its addend, so no named row matches it, but bits 25 to
30, byte 3 `0x11`, hold 8: `a` is `u8`, the uniform `saxpy.s` reads. The test
`test_saxpy` reads that field from the committed archive
`tests/fixtures/saxpy_host.archive` and fails if either number moves. A
kernel that leaves `y` unused gives `a` another number: the multiply of
`out[i] = x[i] * a` holds 6 in the same bits.

The host computes something other than saxpy on purpose: its output differs
from `fmaf(a, x[i], y[i])` wherever `y[i]` is not zero, so a run that matches
the saxpy reference on every element ran the listing, not the host's code.

The spliced code keeps the host's `__GPU_METADATA`, so it must stay within the
host's register count. `saxpy.s` uses the registers the host uses.

## Run it

```
$ ./build/bm gpu saxpy --asm tests/kernels/saxpy.s --n 16777216 --a 2.5
saxpy source=asm n=16777216 a=2.5 mismatches=0 gpu_ms=0.9558
```

The run:

1. assembles the listing with `bm_isa_assemble`;
2. compiles the host into a serialized archive, as `bm archive build` does;
3. writes the listing over `_agc.main` in the nested `__TEXT,__text`, lays the
   nested object out again with `bm_archive_replace_image_section` and the GPU
   slice with `bm_archive_replace_section`, which rewrites every offset and
   length that [`isa/archive.md`](isa/archive.md) lists, so the listing may be
   longer or shorter than the code it replaces;
4. loads the library the archive carries in `__metallib` and builds the
   pipeline with `MTLPipelineOptionFailOnBinaryArchiveMiss`, so a miss fails
   rather than compiling the source;
5. fills `x` and `y` from a fixed xorshift seed with exponents from -4 to 3, so
   no product or sum is subnormal, fills `out` and 64 words after it with a
   sentinel, dispatches `n` threads, and compares every word of `out` with
   `fmaf(a, x[i], y[i])` bit for bit. A guard word that no longer holds the
   sentinel counts as a mismatch.

`--compiled` runs the compiled `saxpy-f32` corpus row through the same
archive path, so the two runs differ only in the code of `_agc.main`.
`--dump <file>` writes `out[0..n)`, and `--keep-archive <file>` keeps the
archive that ran. The command exits 0 only with no mismatch, and 2 with the
listing's line for a line that does not assemble.

`saxpy.s` assembles to the same 58 bytes the compiler writes for
`saxpy-f32`'s `_agc.main`, and both runs write identical output:

```
$ ./build/bm gpu saxpy --asm tests/kernels/saxpy.s --n 16777216 --a 2.5 --dump hand.bin
saxpy source=asm n=16777216 a=2.5 mismatches=0 gpu_ms=0.9936
$ ./build/bm gpu saxpy --compiled --n 16777216 --a 2.5 --dump compiled.bin
saxpy source=compiled n=16777216 a=2.5 mismatches=0 gpu_ms=0.9696
$ cmp hand.bin compiled.bin
```

## Read the code back

The code range of the archive that ran lists back as the listing, minus its
comments. `bm archive dump` gives `__TEXT,__compute`'s place in the file; that
section is a Mach-O object, so `otool -l` and `nm` find `__text` and
`_agc.main` inside it:

```
$ ./build/bm gpu saxpy --asm tests/kernels/saxpy.s --keep-archive injected.archive
$ ./build/bm archive dump injected.archive      # __compute: file_offset 0x1c60, size 0x6f0
$ dd if=injected.archive of=compute.o bs=1 skip=$((0x1c60)) count=$((0x6f0))
$ otool -l compute.o | grep -A4 'sectname __text'   # offset 688, size 0x7a
$ nm compute.o                                      # _agc.main at 0x40
$ dd if=compute.o of=main.bin bs=1 skip=$((688 + 0x40)) count=$((0x7a - 0x40))
$ ./build/bm gpu disasm --syntax asm main.bin > main.s
$ sed -e 's/;.*//' -e 's/[[:space:]]*$//' -e '/^$/d' tests/kernels/saxpy.s | diff - main.s
```

The diff prints nothing.

## Edit it: one rounding or two

`ffma` rounds once. To see that on the hardware, split it into a multiply and
an add, each rounded. The destinations of `fadd`, `fmul` and `ffma` are match
bits of their rows and always `r0` (see "What the assembler refuses"), so the
product goes to `r0` and the add reads it there. The named `fmul` row takes two
registers; the multiply by a uniform comes from the compiler. Compiling

```
float p = x[i] * a;
out[i] = p + y[i];
```

with the corpus signature lists the multiply as
`09 01 2d 11 00 c2  unk_090005000000 unk0=0x1 unk1=0x225 unk2=0x3080`, which
reads `r0` and `u8`, and the add after it as a catch-all line too. The copy
below uses that multiply line as compiled and the named `fadd r0, r2`:

```
sr 160
ld.wait r0, u1, r1 unk0=0x1 unk1=0x1
ld.wait r2, u2, r1
unk_090005000000 unk0=0x1 unk1=0x225 unk2=0x3080   ; r0 = r0 * u8, rounded
fadd r0, r2                                        ; r0 = r0 + r2, rounded
st r0, u0
stop
```

It is 62 bytes, 4 more than `saxpy.s`, and the run lays the archive out around
it. `--ref separate` compares with the product and the sum each rounded:

```
$ ./build/bm gpu saxpy --asm saxpy-split.s --n 16777216 --a 2.5 --ref separate
saxpy source=asm n=16777216 a=2.5 ref=separate mismatches=0 gpu_ms=0.9651
$ ./build/bm gpu saxpy --asm saxpy-split.s --n 16777216 --a 2.5
saxpy source=asm n=16777216 a=2.5 mismatches=4037679 gpu_ms=0.9894
$ ./build/bm gpu saxpy --asm tests/kernels/saxpy.s --n 16777216 --a 2.5 --ref separate
saxpy source=asm n=16777216 a=2.5 ref=separate mismatches=4037679 gpu_ms=0.9367
```

The split body matches two roundings on every element, and `saxpy.s` matches
one: the two disagree on the same 4,037,679 elements, where rounding the
product changes the sum. `ffma` computes the fused result.

What bit 21 of the multiply does is not known. The compiler sets it on the
multiply that feeds the add and leaves it clear in `out[i] = x[i] * a`, where
the product goes straight to the store.

## Sizes and values

Each of these exits 0 with `mismatches=0`, which covers the 64 guard words
after `out` too:

| run | what it covers |
| --- | --- |
| `--n 1`, `31`, `32`, `33`, `1023`, `16777215` | a partial SIMD group and a partial threadgroup at the end of the grid |
| `--a 0`, `1`, `-1`, `2.5`, `3.0e38` | a product of zero, an exact product, a negated one, a rounded one, and products that overflow to infinity |

A hundred timed dispatches in one process (`--reps 100`) and ten runs in fresh
processes all reported `mismatches=0` and no command-buffer error.

## Special inputs

`--special` cycles the elements through seven classes and counts, per class,
the words that differ from `fmaf` on the CPU. The exit status counts only the
normal class. The hand-written and the compiled kernel wrote identical dumps
(`cmp` printed nothing), so every difference below is the GPU's FMA, not the
listing:

```
$ ./build/bm gpu saxpy --asm tests/kernels/saxpy.s --n 16777216 --a 2.5 --special
saxpy source=asm n=16777216 a=2.5 inputs=special mismatches=4973598 gpu_ms=0.9578
  class=normal elements=2396746 differ=0
  class=zero elements=2396745 differ=0
  class=infinity elements=2396745 differ=0
  class=nan elements=2396745 differ=2396745
  class=subnormal-input elements=2396745 differ=660024
  class=subnormal-result elements=2396745 differ=1916829
  class=flt-max elements=2396745 differ=0
```

| class | inputs | the GPU against `fmaf` |
| --- | --- | --- |
| normal | exponents -4 to 3 | identical |
| zero | `x`, `y` or both a signed zero | identical, signs of zero included |
| infinity | `x` or `y` infinite, or both of opposite signs | identical, NaN from `inf - inf` included |
| nan | `x` or `y` a quiet or signaling NaN with a payload | every result is `0x7fc00000`: the GPU drops the sign and the payload, where the CPU keeps the payload and sets the quiet bit |
| subnormal-input | `x`, `y` or both subnormal | each of the 660,024 differing results equals `fmaf` with every subnormal input replaced by a zero of its sign: the FMA reads subnormal inputs as zero. A subnormal `y` beside a normal product still differs when the product is a tie that `y` would have broken |
| subnormal-result | `x` near 2^-120 and `y = -(a * x)` rounded, so the exact sum is subnormal | all 1,916,829 subnormal results come back as zero of the same sign; the 479,916 results that are exactly zero match |
| flt-max | `x` or `y` is FLT_MAX of either sign | identical, overflow to infinity included |

So the G16 FMA flushes subnormal inputs and results to zero and writes one
canonical NaN; zeros, infinities and overflow follow IEEE 754 bit for bit.

## Speed against the compiler

`--reps <r>` times `r` dispatches after 5 untimed ones, each from the command
buffer's `GPUStartTime` and `GPUEndTime`, checks the output once more, and
`--json-out <file>` writes the samples with the clock and power snapshot the
run policy takes around them. A dispatch moves 12 bytes per element, 201,326,592
bytes at `n = 16777216`. Five runs of 50 dispatches each, alternating the two
kernels, with the load average between 4.7 and 4.9:

| kernel | median of the five run medians | median of all 250 | fastest dispatch | GB/s at the median of medians |
| --- | --- | --- | --- | --- |
| `saxpy.s` | 0.8553 ms | 0.8598 ms | 0.8219 ms | 235.4 |
| compiled `saxpy-f32` | 0.8485 ms | 0.8572 ms | 0.8203 ms | 237.3 |

The hand-written kernel takes 1.008 times as long as the compiled one at the
median of medians, and 1.003 times over all samples: a tie, as it should be,
since the two run the same 58 bytes. Both move about 235 GB/s, the GPU triad
rate `bm mem bandwidth --target gpu` measures (234 GB/s), against the 273 GB/s ceiling. No
dispatch took under 0.737 ms, the time 273 GB/s would allow.

```
$ ./build/bm gpu saxpy --asm tests/kernels/saxpy.s --n 16777216 --a 2.5 --reps 50 --json-out hand.json
saxpy source=asm n=16777216 a=2.5 mismatches=0 gpu_ms=0.9963 reps=50 gpu_ms_median=0.8553 gpu_ms_min=0.8269 gpu_ms_max=1.3760 gbs=235.4
```
