// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_LINALG_H
#define BAREMETAL_LINALG_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// float32 vector and skinny matrix routines for the CPU, with NEON inner loops
// and a pool of threads on the performance cores.
//
// A call that moves at least the parallel threshold of bytes is cut into
// contiguous chunks, one per thread or, past 4 MiB per thread, up to four per
// thread. The calling thread and the pool's threads claim chunks: each takes
// its own consecutive run first, then any chunk nobody has started, so a
// thread that wakes late does less. The pool's threads ask for the
// user-interactive QoS class, a scheduling hint that favours the performance
// cores but does not pin threads to them. The threads stay alive between
// calls: after a chunk they spin for about BM_LINALG_SPIN_NS waiting for the
// next call, then sleep on a condition variable until one comes, so a call
// after a pause pays a wake-up and a call in a loop does not. A smaller call
// runs on the calling thread alone and never touches the pool. When another
// thread is using the pool, a call runs its chunks one after another on its
// own thread, so the chunks and the result are the same as on the pool.

// How long a pool thread spins after a part before it sleeps.
#define BM_LINALG_SPIN_NS 50000u

// The most threads a call is split across, the calling thread included.
#define BM_LINALG_MAX_THREADS 16

// The bytes a call must move to be split across threads when no other
// threshold is configured: below it the wake-up and the join cost more than
// the other threads save. bm vs split.vadd, split.sdot and split.saxpy put
// the crossing between 131 KB, where one thread still won, and 262 KB, where
// the split won by 1.3 to 1.8 times; docs/beat-accelerate-cpu.md has the run.
#define BM_LINALG_PARALLEL_BYTES (256u << 10)

typedef struct bm_linalg_config {
    // Threads a split call uses, the calling thread included, from 1 to
    // BM_LINALG_MAX_THREADS. 0 means one per performance core
    // (hw.perflevel0.logicalcpu).
    uint32_t threads;
    // Calls moving fewer bytes than this run on the calling thread alone.
    size_t parallel_bytes;
} bm_linalg_config;

// The configuration in effect: threads holds the resolved count, never 0.
void bm_linalg_config_get(bm_linalg_config *out);

// Replaces the configuration for every later call, from any thread. A null
// config restores the default: one thread per performance core and
// BM_LINALG_PARALLEL_BYTES. Returns BM_OK, or BM_ERR_RANGE for a thread count
// past BM_LINALG_MAX_THREADS, which leaves the configuration as it was.
bm_status bm_linalg_configure(const bm_linalg_config *config);

// How many parts a call moving bytes is split into under threads and
// parallel_bytes: 1 below the threshold or when threads is 0 or 1, else
// threads.
uint32_t bm_linalg_parts(size_t bytes, uint32_t threads, size_t parallel_bytes);

// The half-open range [*lo, *hi) of n items that part index of parts covers.
// Bounds fall on multiples of align (a power of two; pass 1 for none) except
// the last, which is n, so the parts cover 0 to n once and in order, and a
// part may be empty when n is small.
void bm_linalg_range(size_t n, uint32_t parts, uint32_t index, size_t align,
                     size_t *lo, size_t *hi);

// The stream routines below dispatch on n. Each has a NEON loop over the
// calling thread and the pool (bm_neon_*, described where they appear) and a
// streaming-mode kernel (bm_sme_* in <baremetal/sme.h>); the public entry point
// calls whichever is faster at that many elements, and takes the NEON loop
// where the two are within noise. The window below is where the streaming
// kernel won at every size in a sweep of 1,024 to 67,108,864 elements, raced
// against Accelerate's fastest call for the same job with bm vs; docs/
// sme-kernels.md has the sweep and the table. Below the first element count the
// NEON loop is faster, and above the last one the pool wins. On a CPU without
// FEAT_SME2 the NEON loop does the work at every size.

// bm_vadd: the streaming kernel from here to BM_VADD_SME_LAST inclusive.
#define BM_VADD_SME_FIRST 2048u
#define BM_VADD_SME_LAST 131072u

// bm_saxpy: the streaming kernel over the same kind of window.
#define BM_SAXPY_SME_FIRST 1024u
#define BM_SAXPY_SME_LAST 65536u

// bm_sdot: the streaming kernel over the same kind of window. It has none of
// the loop's fixed cost at a short call, and the pool is far ahead of both past
// the last count. The two engines cross between 2,560 elements, where they tie
// at 112 ns, and 3,072, where the kernel takes 117 ns against the loop's 135;
// at 3,584 it takes 125 against 157. Past the last count the pool reads the
// same bytes at 239 GB/s at 16M and 236 at 64M, where one thread reaches 116.
#define BM_SDOT_SME_FIRST 3072u
#define BM_SDOT_SME_LAST 524288u

// c[i] = a[i] + b[i] for i below n. Every element is the one rounding of the
// sum, as the scalar addition gives. c may alias a or b exactly; no other
// overlap is allowed.
void bm_vadd(const float *a, const float *b, float *c, size_t n);

// y[i] = a * x[i] + y[i] for i below n, fused: each element is fmaf(a, x[i],
// y[i]), one rounding. x and y must not overlap. From BM_SAXPY_SME_FIRST to
// BM_SAXPY_SME_LAST elements on a CPU with FEAT_SME2 the streaming kernel does
// the work and carries its one exception: where y[i] is -0 and a * x[i] is -0,
// an element in a whole block of 128 comes out +0 where fmaf gives -0.
void bm_saxpy(size_t n, float a, const float *x, float *y);

// The sum of x[i] * y[i] for i below n, accumulated in float32 with fused
// multiply-adds over independent partial sums, so the error stays inside the
// worst-case bound for any summation order, n * u * sum |x y|. For a given n
// and configuration the result is the same on every call.
float bm_sdot(const float *x, const float *y, size_t n);

// The same three routines with no dispatch: the NEON loop and the pool alone,
// the code bm_vadd, bm_saxpy and bm_sdot ran before the streaming kernels
// landed. They keep the results and the contracts above, and the bm vs cases
// named neon.* time them beside the dispatched and the streaming ones.
void bm_neon_vadd(const float *a, const float *b, float *c, size_t n);
void bm_neon_saxpy(size_t n, float a, const float *x, float *y);
float bm_neon_sdot(const float *x, const float *y, size_t n);

// The largest dimension bm_sgemm_skinny treats as skinny.
#define BM_SGEMM_SKINNY_MAX 32

// The shapes bm_sgemm_skinny hands to the streaming-mode product instead of
// its own loops, from a sweep of 64x3x64 to 4096x3x4096 against Accelerate's
// fastest call; docs/sme-kernels.md has it. The streaming kernel wins with its
// wide arrangement, which puts one A vector against four of B: m small, with at
// least BM_SGEMM_SME_WIDE_SIDE columns of B and of A so the call carries at
// least a million products; a k of BM_SGEMM_SME_K_FIRST to
// BM_SGEMM_SME_K_LAST over a panel at least BM_SGEMM_SME_K_ROWS by
// BM_SGEMM_SME_K_COLS; a column count of BM_SGEMM_SKINNY_MAX over
// BM_SGEMM_SME_K_ROWS rows and a k of at least BM_SGEMM_SME_K_COLS; and a k no
// deeper than BM_SGEMM_SME_K_SMALL_LAST over a panel at least
// BM_SGEMM_SME_K_SMALL_SIDE on each side, where that arrangement reads B where
// it lies and packs nothing. Every other shape takes the NEON loops.
#define BM_SGEMM_SME_WIDE_ROWS 16u
#define BM_SGEMM_SME_WIDE_SIDE 256u
#define BM_SGEMM_SME_K_FIRST 8u
#define BM_SGEMM_SME_K_LAST 32u
#define BM_SGEMM_SME_K_ROWS 2048u
#define BM_SGEMM_SME_K_COLS 512u
// The narrowest B, over BM_SGEMM_SME_K_ROWS rows and a k of BM_SGEMM_SME_K_COLS,
// that the streaming product takes instead of the loops: from 16 to 32 columns
// the transposed copy of A costs as much as the arithmetic, and the loops do a
// dot product per entry there.
#define BM_SGEMM_SME_NARROW_FIRST 16u

// The deepest k, over BM_SGEMM_SME_K_SMALL_SIDE rows and columns, that the
// streaming product takes instead of the loops because the depth fits one tile
// row: nothing packs B, so the call is the transposed copy of A plus the outer
// products, and the loops' four-row tiles cannot come near it. Measured against
// the loops on the same Accelerate base, k of 4, 8 and 16: 32x32x16 178 ns
// against 381, 64x64x8 318 against 879, 128x128x4 652 against 2798,
// 256x256x16 2250 against 3355. A B of 8 columns keeps the loops, which read
// the whole of it and win there by 4% (256x8x16).
#define BM_SGEMM_SME_K_SMALL_LAST 16u
#define BM_SGEMM_SME_K_SMALL_SIDE 32u

// C = A * B for row-major float32 matrices, A m by k, B k by n and C m by n,
// each densely packed (leading dimension k, n and n). Supports the shapes in
// which k, n or m is at most BM_SGEMM_SKINNY_MAX, the matrix products a
// blocked GEMM handles badly because one operand or the output is far larger
// than the arithmetic:
//   k small: every row of C from k rows of B, the threads split the rows of C;
//   n small: every entry of C a dot product of a row of A with a column of B,
//            the threads split the rows of A;
//   m small: B streamed once row by row, the threads split its columns.
// The two shapes the streaming-mode product wins, listed above with its
// constants, go to bm_sme_sgemm instead of these loops.
// Each entry of C is a float32 sum of k products and stays inside the
// worst-case bound for any summation order. C must not overlap A or B. An m or
// n of 0 writes nothing, and a k of 0 sets C to zeros.
// Returns BM_OK; BM_ERR_ARG for a null matrix the shape reads or writes;
// BM_ERR_RANGE when the matrices' bytes overflow a size_t;
// BM_ERR_UNSUPPORTED when m, n and k all exceed BM_SGEMM_SKINNY_MAX; or
// BM_ERR_MEMORY when the transposed copy of the small operand cannot be
// allocated. Every error leaves C untouched.
bm_status bm_sgemm_skinny(size_t m, size_t n, size_t k, const float *a,
                          const float *b, float *c);

// The same product with no dispatch: the NEON loops and the pool alone. It
// keeps the result and the contract above, and bm vs case
// neon.sgemm.skinny times it beside the dispatched and the streaming ones.
bm_status bm_neon_sgemm_skinny(size_t m, size_t n, size_t k, const float *a,
                               const float *b, float *c);

#ifdef __cplusplus
}
#endif

#endif
