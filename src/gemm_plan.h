// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GEMM_PLAN_H
#define BAREMETAL_GEMM_PLAN_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// The most threadgroup memory a kernel may declare on this GPU, in bytes.
#define BM_GEMM_THREADGROUP_BYTES 32768u

// How one threadgroup of the GEMM kernel covers C = A B, all row-major.
// The threadgroup computes a bm by bn block of C, stepping through k bk at a
// time: it stages a bm by bk block of A and a bk by bn block of B in
// threadgroup memory, and its sg_m by sg_n simdgroups each multiply a
// (bm / sg_m) by (bn / sg_n) part of the block in 8 by 8 matrices. pad
// elements follow each staged row to spread rows over memory banks. With
// stages 2 the next blocks are staged while the current ones are multiplied,
// one barrier per k step; with 1 they share one buffer and two barriers.
// Threadgroups run in bands of swizzle block rows, column by column inside a
// band, so the blocks in flight at once share rows of A and columns of B.
typedef struct bm_gemm_tile {
    uint32_t bm;
    uint32_t bn;
    uint32_t bk;
    uint32_t sg_m;
    uint32_t sg_n;
    uint32_t pad;
    uint32_t swizzle;
    uint32_t stages;
} bm_gemm_tile;

// Returns BM_OK when the kernel can be built for tile with inputs of
// element_bytes (2 or 4): every part divides into 8 by 8 matrices, staged
// rows stay 4-element aligned, at most 1024 threads, and the threadgroup
// memory fits BM_GEMM_THREADGROUP_BYTES.
// Returns BM_ERR_ARG otherwise, or for a null tile.
bm_status bm_gemm_tile_check(const bm_gemm_tile *tile, uint32_t element_bytes);

// Threads per threadgroup: 32 per simdgroup.
uint32_t bm_gemm_tile_threads(const bm_gemm_tile *tile);

// Threadgroup memory the kernel declares, in bytes: the staged blocks, or
// the 8 by 8 float matrix per simdgroup that a part matrix of C and a float16
// C are written through, whichever is larger.
uint32_t bm_gemm_tile_memory(const bm_gemm_tile *tile, uint32_t element_bytes);

// The tile the kernel uses for an m by n by k product with inputs of
// element_bytes, chosen by measurement on this machine (docs/gpu-gemm.md).
bm_gemm_tile bm_gemm_choose(uint64_t m, uint64_t n, uint64_t k,
                            uint32_t element_bytes);

// One dispatch: the shape the kernel reads and its grid.
typedef struct bm_gemm_plan {
    bm_gemm_tile tile;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t tiles_m;
    uint32_t tiles_n;
    // Threadgroups in the 1-D grid, tiles_m * tiles_n.
    uint32_t groups;
    uint32_t threads;
    // Nonzero when the last block row, block column or k step runs past the
    // matrix and takes the bounds-checked path.
    int edge_m;
    int edge_n;
    int edge_k;
} bm_gemm_plan;

// Plans C (m by n) = A (m by k) B (k by n) with tile. The kernel indexes
// with 32-bit integers, so every matrix must hold fewer than 2^32 elements.
// Returns BM_OK, or BM_ERR_ARG for a null argument, a zero dimension, a
// matrix too large or a tile bm_gemm_tile_check refuses.
bm_status bm_gemm_plan_make(uint64_t m, uint64_t n, uint64_t k,
                            const bm_gemm_tile *tile, uint32_t element_bytes,
                            bm_gemm_plan *plan);

// The first row and column of C that threadgroup group computes: the same
// arithmetic as the kernel. group must be below plan->groups.
void bm_gemm_block_of(const bm_gemm_plan *plan, uint32_t group, uint32_t *row,
                      uint32_t *col);

#ifdef __cplusplus
}
#endif

#endif
