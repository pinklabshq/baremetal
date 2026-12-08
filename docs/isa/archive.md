# Serialized archive layout and rebuild rules

This page describes what a serialized Metal binary archive holds on an M4 Pro
(applegpu_g16s) under macOS 27.2, and the rules `bm_archive_replace_section`
follows to write a section of a different size into one. Every offset below
was read from `tests/fixtures/grow_host.archive`, the archive of
`tests/kernels/grow_host.metal`, and from archives of the other three `grow_*`
kernels built with `bm archive build <kernel> --function grow -o <out>`.

## The file

The file is a fat file whose magic is `0xcbfebabe` where a standard one holds
`0xcafebabe`. The arch entries after it are the standard 20-byte big-endian
ones. A rebuild writes the magic back as it read it.

| slice | cputype      | cpusubtype | offset   | align |
|-------|--------------|------------|----------|-------|
| 0     | `0x01000017` | `0xd`      | `0x30`   | 2^4   |
| 1     | `0x01000013` | `0x1d3`    | `0x1360` | 2^4   |

Slice 1 is the GPU slice. `lipo -detailed_info` refuses the file with
"can't figure out architecture"; a copy with the first four bytes set to
`cafebabe` passes it and lists both slices with their offsets and alignments.

## The GPU slice

The GPU slice is a little-endian Mach-O image of file type 13 with 12 load
commands in `0x350` bytes:

| command            | what it holds                                              |
|--------------------|------------------------------------------------------------|
| `LC_SEGMENT_64`    | `__AIR_DATA`, file range `0x0`-`0x5c0`, no sections        |
| 8 x `LC_NOTE`      | owners `AIR_METALLIB`, `AIR_MODULE`, `AIR_DESCRIPTOR`, `AIR_OBJECT`, `AIR_OBJECT_INDEX`, `AIR_PIPELINE`, `AIR_HASHES`, `AIR_STRTABLE`; 16-byte payloads at `0x370`-`0x3f0` |
| `LC_SEGMENT_64`    | `__TEXT` with `__reflection`, `__compute`, `__descriptor`, `__metallib` |
| `LC_BUILD_VERSION` | the deployment target the archive was built for            |
| `LC_UUID`          | a value each compile writes anew                           |

Every `__TEXT` section has its address equal to its offset and an alignment of
2^4. Metal pads its size to that alignment; the content length the AIR tables
record can be shorter. A rebuilt section keeps the size of the body written into
it, padded or not, and Metal runs it either way: a `grow_long` body plus 2 bytes
runs with `mismatches=0`.

| item                    | offset  | size     |
|-------------------------|---------|----------|
| header and commands     | `0x0`   | `0x370`  |
| 8 note payloads         | `0x370` | `0x80`   |
| AIR tables              | `0x3f0` | `0x1d0`  |
| `__TEXT,__reflection`   | `0x5c0` | `0x170`  |
| `__TEXT,__compute`      | `0x730` | `0x6a0`  |
| `__TEXT,__descriptor`   | `0xdd0` | `0x190`  |
| `__TEXT,__metallib`     | `0xf60` | `0x1300` |

`__metallib` is the library the pipeline was compiled from. It starts with
`MTLB`, and the little-endian u64 at its offset `0x10` is the library's file
size, `0x12fc` in the host archive. `bm archive run` loads it with
`newLibraryWithData:`, so the function that keys the archived pipeline comes
from the file and needs no source, and builds that pipeline before it compiles
the reference kernel from source.

## The AIR tables

Each AIR note payload is two little-endian 64-bit values: the slice offset of a
table inside `__AIR_DATA`, and its entry count. The tables sit back to back
from `0x3f0` to the end of `__AIR_DATA`:

| note               | table   | entries | entry size | contents                                          |
|--------------------|---------|---------|------------|---------------------------------------------------|
| `AIR_METALLIB`     | `0x3f0` | 1       | `0x28`     | 16-byte identifier, u64 offset and u64 length of `__metallib` |
| `AIR_MODULE`       | `0x418` | 1       | `0x28`     | 32-byte hash that differs per kernel, u64 zero    |
| `AIR_DESCRIPTOR`   | `0x440` | 1       | `0x38`     | 32-byte hash equal across the four kernels, u64 offset and u64 length of `__descriptor`, u64 `0x10` |
| `AIR_OBJECT`       | `0x478` | 1       | `0x24`     | u32 zeros, then u32 (offset, length) of `__compute`, of `__reflection`, and of `__reflection` again, then a u32 zero |
| `AIR_OBJECT_INDEX` | `0x0`   | 0       |            | empty                                             |
| `AIR_PIPELINE`     | `0x49c` | 1       | `0x8`      | u32 1, u32 0                                      |
| `AIR_HASHES`       | `0x4a4` | 2       | `0x88`     | the second entry holds u32 `0x40000004` at `0x5a0`, then u32 (offset, length) of `__compute` and of `__reflection` |
| `AIR_STRTABLE`     | `0x5b4` | 4       |            | zero bytes up to `0x5c0`                          |

Seven (offset, length) pairs name a section. These are every offset or length
field outside `__compute` that a size change touches:

| slice offset | width | section        | length in the host archive          |
|--------------|-------|----------------|-------------------------------------|
| `0x400`      | 64    | `__metallib`   | `0x12fc` of a `0x1300` section      |
| `0x460`      | 64    | `__descriptor` | `0x190`                             |
| `0x480`      | 32    | `__compute`    | `0x6a0`                             |
| `0x488`      | 32    | `__reflection` | `0x164` of a `0x170` section        |
| `0x490`      | 32    | `__reflection` | `0x164`                             |
| `0x5a4`      | 32    | `__compute`    | `0x6a0`                             |
| `0x5ac`      | 32    | `__reflection` | `0x164`                             |

The `__compute` length is the extent of the Mach-O object it holds: the end of
its furthest section or symbol table. In the `grow_wide` archive the section is
`0x1360` bytes and both `__compute` lengths read `0x1358`, the object's extent.

## `__descriptor`, `__reflection` and register counts

`__descriptor` (`0x190` bytes) and `__reflection` (`0x170` bytes) are byte for
byte identical across the archives of `grow_short`, `grow_host`, `grow_long`
and `grow_wide`, so neither holds a length, an offset or a register count of
the compiled code. The fields outside `__compute` that do hold a length or an
offset are the seven AIR (offset, length) pairs above, and a rebuild updates
each of them. Everything that varies with the code lives inside `__compute`. `grow_wide` keeps 128 values live; its `__compute` written into
the host archive runs with `mismatches=0` after a rebuild that changes no
descriptor field.

The per-kernel state inside `__compute` is in its `__GPU_METADATA` section,
which differs between the four kernels from offset `0x18` on. A body taken whole
from another archive carries its own metadata. A hand-written body spliced into
an existing `__text` keeps the metadata of the kernel it replaces, so it must
stay within that kernel's register count.

## The object inside `__compute`

`__compute` holds a second little-endian Mach-O image, file type 1 (an object),
with the GPU cputype, three load commands in `0x290` bytes, and this layout in
the host archive:

| item                                  | offset  | size    | address | align |
|---------------------------------------|---------|---------|---------|-------|
| header and commands                   | `0x0`   | `0x2b0` |         |       |
| `__TEXT,__text`                       | `0x2b0` | `0xa4`  | `0x0`   | 2^6   |
| `__GPU_METADATA,__compute`            | `0x358` | `0x17c` | `0xa8`  | 2^3   |
| symbol table, 2 entries               | `0x4d8` | `0x20`  |         |       |
| string table                          | `0x4f8` | `0x28`  |         |       |
| `__GPU_REMARKS_MD,__compute`          | `0x520` | `0x0`   | `0x228` | 2^3   |
| `__GPU_LD_MD,__compute`               | `0x520` | `0xf8`  | `0x228` | 2^3   |
| `__GPU_ARCH_LD_MD,__compute`          | `0x618` | `0x28`  | `0x228` | 2^3   |
| `__GPU_STATS_MD,__compute`            | `0x640` | `0x60`  | `0x228` | 2^3   |

- The one `LC_SEGMENT_64` has an empty name, file offset `0x2b0`, and a file
  size and vmsize of `0x3a8`, the sum of the section sizes, each padded to 8.
  That range ends inside `__GPU_STATS_MD`, so sections lie past
  the file range of their command, and each section names a segment of its own.
  The archive parser refuses both in a slice, so the object is walked with
  those two rules off.
- `__text` declares 2^6 alignment but sits at `0x2b0`, a multiple of 16 only.
- `LC_SYMTAB` lists `_agc.main.constant_program` at `__text` offset `0x0` and
  `_agc.main` at `0x40`.
- `LC_DYSYMTAB` holds two external symbols and no tables.
- `__GPU_STATS_MD` holds per-compile timing counters, which is why two
  compiles of one kernel differ inside `__compute`.

Growing `__text` moves `__GPU_METADATA` and everything after it by the growth
of `__text`'s end rounded up to 8, raises the segment's file size and vmsize by
the same amount, and moves `symoff` and `stroff`. `__text` ends at `0x354`,
which rounds up to `0x358`: a +4 grow ends at `0x358` and moves nothing, and a
+4100 grow ends at `0x1358` and moves the later sections by `0x1000`, not
`0x1008`. The symbols are in `__text` and keep their values; a symbol in a
later section would move with it.

## Rebuild rules

`bm_archive_layout` splits the slice into an ordered list of items, and
`bm_archive_replace_section` copies each item into a new buffer at an offset
computed from the end of the item before it. Nothing is shifted in place.

| item                 | alignment                                   |
|----------------------|---------------------------------------------|
| header and commands  | fixed at offset 0                           |
| section              | 2^`align` of its header                     |
| note payload         | 8                                           |
| symbol table         | 8                                           |
| string table         | 1                                           |
| other bytes          | 1                                           |

Each alignment is capped at what the item's original offset already has, as
with `__text` above. A gap between two items is padding when it is exactly what
aligns the second item and holds only zeros; any other gap becomes an item of
its own, so a rebuild with the same size reproduces the slice byte for byte, and
a grow followed by a shrink back restores it.

After the copy the rebuild writes:

- the replaced section's `size`;
- the `offset` of every section that moved, and its `address` by the same
  amount;
- each segment's `fileoff` and `filesize` from where its first and last items
  landed, its `vmsize` by the change in `filesize`, and its `vmaddr` by the
  change in `fileoff`;
- every `LC_NOTE` offset, and `LC_SYMTAB` `symoff` and `stroff`;
- the `n_value` of each `N_SECT` symbol in a section that moved;
- each AIR (offset, length) pair whose offset is a section's and whose length
  is more than 0 and at most that section's size. The offset moves with the
  section. The replaced section's length keeps the rule its old length kept:
  - a length the old bytes record for themselves, the extent of the Mach-O
    object in `__compute` or the file size in the `__metallib` header, becomes
    what the new body records, or the body's size when it records none;
  - any other length, such as `__reflection`'s `0x164` of `0x170`, keeps its
    distance from the section's size, and a body no longer than that distance
    is refused.

  So replacing any section with its own bytes changes no byte, a grow then a
  shrink back restores the file, and a second replace finds every pair the
  first one wrote;
- the fat header: the GPU slice's `size`, and the `offset` of each later slice,
  moved by the GPU slice's growth rounded up to its own `align`. Every other
  slice keeps its bytes, as do any bytes between the arch entries and the
  first slice, and the magic stays `0xcbfebabe`, so `lipo` refuses a rebuilt
  file as it refuses Metal's.

An empty body is refused: a section of no bytes has no offset an AIR pair could
name.

A load command other than `LC_SEGMENT_64`, `LC_NOTE`, `LC_SYMTAB`,
`LC_DYSYMTAB` with empty tables, `LC_UUID` and `LC_BUILD_VERSION`, or a section
with relocation entries, is refused with `BM_ERR_UNSUPPORTED`, since its offsets
would go stale. The new image must pass `bm_archive_parse` before it replaces
the old one.

`bm_archive_replace_image_section` applies the same rules to the object inside
`__compute`, without the AIR tables and the fat header, and `bm archive replace
--inner __TEXT,__text` chains the two.

## Checking a rebuild

```
$ ./build/bm archive replace host.archive --section __TEXT,__compute --body long.bin -o out.archive
replaced __TEXT,__compute 1696 -> 4144 bytes, moved 6 offsets
  slice 1 size at 0x28: 0x2260 -> 0x2bf0
  segment __TEXT vmsize at 0x1528: 0x1ca0 -> 0x2630
  segment __TEXT filesize at 0x1538: 0x1ca0 -> 0x2630
  __TEXT,__compute size at 0x15c8: 0x6a0 -> 0x1030
  __TEXT,__descriptor address at 0x1610: 0xdd0 -> 0x1760
  __TEXT,__descriptor offset at 0x1620: 0xdd0 -> 0x1760
  __TEXT,__metallib address at 0x1660: 0xf60 -> 0x18f0
  __TEXT,__metallib offset at 0x1670: 0xf60 -> 0x18f0
  air __TEXT,__metallib offset at 0x1760: 0xf60 -> 0x18f0
  air __TEXT,__descriptor offset at 0x17c0: 0xdd0 -> 0x1760
  air __TEXT,__compute length at 0x17e4: 0x6a0 -> 0x1030
  air __TEXT,__compute length at 0x1908: 0x6a0 -> 0x1030
$ ./build/bm archive run out.archive --ref tests/kernels/grow_long.metal --n 16777216
run n=16777216 mismatches=0 rejected=no
```

Field offsets in that listing count from the start of the file. `long.bin` is
the `__compute` section of the `grow_long` archive. The same archive run with
`--ref tests/kernels/grow_host.metal` reports a mismatch in every element,
which shows the transplanted code ran rather than the host's. A host archive
whose `__metallib` comes from `grow_long` holds no pipeline for that library's
function, and `run` reports it as `mismatches=- rejected=yes` and exits 1
rather than compile it. The hardware test `archive_run_kernels` checks all
three.
