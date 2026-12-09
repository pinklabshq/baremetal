// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_LINALG_POOL_H
#define BAREMETAL_LINALG_POOL_H

#include <stddef.h>
#include <stdint.h>

// The most chunks one call is cut into.
#define BM_POOL_MAX_CHUNKS 64

// One chunk of a split call: index from 0 to chunks - 1.
typedef void (*bm_pool_part)(void *ctx, uint32_t index, uint32_t chunks);

// Runs part(ctx, c, chunks) once for every c below chunks, on up to threads
// threads, and returns once all have finished. The calling thread is one of
// them; the others are the pool's, started on first use and alive until the
// process exits. Thread i first takes its own run of chunks / threads
// consecutive chunks, then any chunk no thread has claimed, so a thread that
// wakes late does less. When threads or chunks is 1, or the pool is busy with
// another caller, every chunk runs on the calling thread in order. chunks is
// at most BM_POOL_MAX_CHUNKS.
void bm_pool_run(bm_pool_part part, void *ctx, uint32_t threads,
                 uint32_t chunks);

// Chunks the pool ran on its own threads since the process started, so a test
// can tell a split call from one that stayed on its caller.
uint64_t bm_pool_parts_run(void);

// The threads a call moving bytes is split across under the configuration in
// effect.
uint32_t bm_linalg_parts_for(size_t bytes);

// The chunks a stream call moving bytes on threads threads is cut into: one
// per thread, up to four per thread once each would still move
// BM_LINALG_CHUNK_BYTES.
uint32_t bm_linalg_chunks_for(size_t bytes, uint32_t threads);

#endif
