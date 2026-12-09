// SPDX-License-Identifier: Apache-2.0
#include "linalg_pool.h"

#include <pthread.h>
#include <stdatomic.h>
#include <sys/qos.h>
#include <sys/sysctl.h>

#include <baremetal/linalg.h>
#include <baremetal/timing.h>

// The job word packs a generation count above the chunk and thread counts, so
// a thread reads the whole shape of a job from the one atomic it waits on.
#define THREAD_BITS 8
#define CHUNK_BITS 8
#define COUNT_MASK 0xffu

// A chunk is claimed by raising its flag to the job's generation. Generations
// only grow, so a thread that wakes after its job finished finds every chunk
// of that job at or past its generation and claims nothing, and never reads
// the fields the next job rewrites.
typedef struct chunk_flag {
    _Atomic uint64_t generation;
    char pad[128 - sizeof(uint64_t)];
} chunk_flag;

typedef struct pool {
    pthread_mutex_t mutex;
    pthread_cond_t wake;
    uint32_t sleepers;
    // Pool threads started; thread i takes the home chunks of index i.
    uint32_t helpers;
    uint64_t spin_ticks;

    // Written by the caller that holds busy, read by whoever runs a chunk.
    bm_pool_part part;
    void *ctx;

    _Alignas(128) _Atomic uint64_t word;
    _Alignas(128) _Atomic uint32_t done;
    _Alignas(128) _Atomic int busy;
    _Atomic uint64_t parts_run;
    chunk_flag flags[BM_POOL_MAX_CHUNKS];
} pool;

static pool shared = {
    .mutex = PTHREAD_MUTEX_INITIALIZER,
    .wake = PTHREAD_COND_INITIALIZER,
};
static pthread_once_t started = PTHREAD_ONCE_INIT;
static uint64_t next_generation;

static uint64_t wait_for_job(uint64_t seen)
{
    uint64_t begin = bm_cpu_ticks();
    for (uint32_t spin = 1;; spin++) {
        uint64_t word = atomic_load_explicit(&shared.word, memory_order_acquire);
        if (word != seen) {
            return word;
        }
        if (spin % 64 == 0 && bm_cpu_ticks() - begin > shared.spin_ticks) {
            break;
        }
        __asm__ volatile("yield");
    }
    pthread_mutex_lock(&shared.mutex);
    shared.sleepers++;
    uint64_t word;
    while ((word = atomic_load_explicit(&shared.word, memory_order_acquire)) ==
           seen) {
        pthread_cond_wait(&shared.wake, &shared.mutex);
    }
    shared.sleepers--;
    pthread_mutex_unlock(&shared.mutex);
    return word;
}

static int claim(uint32_t chunk, uint64_t generation)
{
    _Atomic uint64_t *flag = &shared.flags[chunk].generation;
    uint64_t seen = atomic_load_explicit(flag, memory_order_relaxed);
    while (seen < generation) {
        if (atomic_compare_exchange_weak_explicit(flag, &seen, generation,
                                                  memory_order_acquire,
                                                  memory_order_relaxed)) {
            return 1;
        }
    }
    return 0;
}

static void run_chunk(uint32_t chunk, uint32_t chunks, int helper)
{
    shared.part(shared.ctx, chunk, chunks);
    if (helper) {
        atomic_fetch_add_explicit(&shared.parts_run, 1, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&shared.done, 1, memory_order_release);
}

// Runs thread index's home chunks, a contiguous run of chunks / threads, then
// any chunk nobody has claimed yet, from the last back, so a thread that woke
// late leaves its work to the ones already running.
static void take_chunks(uint64_t word, uint32_t index, int helper)
{
    uint64_t generation = word >> (THREAD_BITS + CHUNK_BITS);
    uint32_t chunks = (uint32_t)(word >> THREAD_BITS) & COUNT_MASK;
    uint32_t threads = (uint32_t)word & COUNT_MASK;
    uint32_t per = chunks / threads;
    for (uint32_t c = index * per; c < (index + 1) * per; c++) {
        if (claim(c, generation)) {
            run_chunk(c, chunks, helper);
        }
    }
    for (uint32_t c = chunks; c-- > 0;) {
        if (claim(c, generation)) {
            run_chunk(c, chunks, helper);
        }
    }
}

static void *helper_main(void *arg)
{
    uint32_t index = (uint32_t)(uintptr_t)arg;
    uint64_t seen = 0;
    for (;;) {
        seen = wait_for_job(seen);
        if (index < (seen & COUNT_MASK)) {
            take_chunks(seen, index, 1);
        }
    }
    return NULL;
}

static void start_pool(void)
{
    uint32_t cores = 0;
    size_t size = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &size, NULL, 0) != 0 ||
        cores == 0) {
        cores = 1;
    }
    uint32_t wanted = cores < BM_LINALG_MAX_THREADS ? cores - 1
                                                    : BM_LINALG_MAX_THREADS - 1;
    uint64_t hz = bm_cpu_counter_hz();
    shared.spin_ticks = (hz != 0 ? hz : 1000000000u) / 1000000u *
                        (BM_LINALG_SPIN_NS / 1000u);

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    uint32_t helpers = 0;
    while (helpers < wanted) {
        pthread_t thread;
        if (pthread_create(&thread, &attr, helper_main,
                           (void *)(uintptr_t)(helpers + 1)) != 0) {
            break;
        }
        helpers++;
    }
    pthread_attr_destroy(&attr);
    shared.helpers = helpers;
}

void bm_pool_run(bm_pool_part part, void *ctx, uint32_t threads,
                 uint32_t chunks)
{
    if (threads > 1 && chunks > 1) {
        pthread_once(&started, start_pool);
        if (threads > shared.helpers + 1) {
            threads = shared.helpers + 1;
        }
        if (threads > chunks) {
            threads = chunks;
        }
    }
    if (threads <= 1 || chunks <= 1 ||
        atomic_exchange_explicit(&shared.busy, 1, memory_order_acquire) != 0) {
        for (uint32_t c = 0; c < chunks; c++) {
            part(ctx, c, chunks);
        }
        return;
    }
    shared.part = part;
    shared.ctx = ctx;
    atomic_store_explicit(&shared.done, 0, memory_order_relaxed);
    uint64_t word = ++next_generation << (THREAD_BITS + CHUNK_BITS) |
                    (uint64_t)chunks << THREAD_BITS | threads;
    atomic_store_explicit(&shared.word, word, memory_order_release);
    pthread_mutex_lock(&shared.mutex);
    if (shared.sleepers > 0) {
        pthread_cond_broadcast(&shared.wake);
    }
    pthread_mutex_unlock(&shared.mutex);

    take_chunks(word, 0, 0);
    while (atomic_load_explicit(&shared.done, memory_order_acquire) != chunks) {
        __asm__ volatile("yield");
    }
    atomic_store_explicit(&shared.busy, 0, memory_order_release);
}

uint64_t bm_pool_parts_run(void)
{
    return atomic_load_explicit(&shared.parts_run, memory_order_relaxed);
}
