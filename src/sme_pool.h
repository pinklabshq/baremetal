// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SME_POOL_H
#define BAREMETAL_SME_POOL_H

#include <stdatomic.h>
#include <stdint.h>

#include <baremetal/sme.h>

// Threads that share bm_sme_sgemm calls. Helpers start on first use and stay:
// after a part they spin for BM_SME_SPIN_NS waiting for the next call, then
// sleep until one comes.
#define BM_SME_SPIN_NS 50000u

// Runs part(ctx, i) for i below parts, part 0 on the calling thread and the
// rest on helpers, and returns when all have finished. A call that finds the
// helpers busy with another caller's parts runs its own parts in order on the
// calling thread. Shared between source files but not part of the library's
// interface, so it is not exported.
__attribute__((visibility("hidden")))
void bm_sme_pool_run(void (*part)(void *ctx, uint32_t index), void *ctx,
                     uint32_t parts);

// The same run, reporting how many parts really run alongside each other.
// at_once, when not null, is set before the first part is called: `parts` when
// every part has a thread of its own, fewer when the pool could not start
// enough helpers (the parts past that count run on the calling thread after
// the others have finished), and 1 when the whole run is on the calling
// thread. A part reads it from its own context, so a part that has to meet
// another at a barrier can tell whether that other is running at all.
__attribute__((visibility("hidden")))
void bm_sme_pool_run_report(void (*part)(void *ctx, uint32_t index), void *ctx,
                            uint32_t parts, uint32_t *at_once);

// A meeting point between parts that run alongside each other, on one atomic
// word: the low half counts the parts that have arrived and the high half the
// round, so the part that completes a round clears the count and turns the
// round over in one exchange. It never makes a system call and never yields a
// core, so it is safe inside a streaming-mode part; a part that waits here is
// waiting for one that is already running. Parts that do not all run at once
// must not enter it.
typedef struct {
    _Atomic uint64_t state;
    uint32_t parts;
} bm_sme_barrier;

#define BM_SME_BARRIER_ROUND_SHIFT 32

__attribute__((visibility("hidden")))
void bm_sme_barrier_init(bm_sme_barrier *barrier, uint32_t parts);

__attribute__((visibility("hidden")))
void bm_sme_barrier_wait(bm_sme_barrier *barrier);

#endif
