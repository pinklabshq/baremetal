// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SME_POOL_H
#define BAREMETAL_SME_POOL_H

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

#endif
