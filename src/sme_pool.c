// SPDX-License-Identifier: Apache-2.0
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>

#include <baremetal/timing.h>

#include "sme_pool.h"

#define HELPERS (BM_SME_MAX_THREADS - 1)

static pthread_mutex_t pool_owner = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pool_wake = PTHREAD_COND_INITIALIZER;
static uint32_t pool_started;

static void (*_Atomic pool_part)(void *, uint32_t);
static void *_Atomic pool_ctx;
// The call count in the high bits and that call's part count in the low 16, in
// one word so a helper never pairs one call's count with another's parts.
static _Atomic uint64_t pool_call;
static _Atomic uint32_t pool_done;

static void *helper_main(void *arg)
{
    const uint32_t index = (uint32_t)(uintptr_t)arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    uint64_t seen = 0;
    for (;;) {
        uint64_t call = atomic_load_explicit(&pool_call, memory_order_acquire);
        if (call == seen) {
            const uint64_t until = bm_cpu_now_ns() + BM_SME_SPIN_NS;
            while (call == seen && bm_cpu_now_ns() < until) {
                call = atomic_load_explicit(&pool_call, memory_order_acquire);
            }
        }
        if (call == seen) {
            pthread_mutex_lock(&pool_lock);
            while ((call = atomic_load_explicit(&pool_call,
                                                memory_order_acquire)) == seen) {
                pthread_cond_wait(&pool_wake, &pool_lock);
            }
            pthread_mutex_unlock(&pool_lock);
        }
        seen = call;
        if (index < (call & 0xffffu)) {
            void (*part)(void *, uint32_t) =
                atomic_load_explicit(&pool_part, memory_order_relaxed);
            part(atomic_load_explicit(&pool_ctx, memory_order_relaxed), index);
            atomic_fetch_add_explicit(&pool_done, 1, memory_order_release);
        }
    }
    return NULL;
}

static uint32_t start_helpers(uint32_t want)
{
    while (pool_started < want) {
        pthread_attr_t attr;
        pthread_t thread;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        const int rc = pthread_create(&thread, &attr, helper_main,
                                      (void *)(uintptr_t)(pool_started + 1));
        pthread_attr_destroy(&attr);
        if (rc != 0) {
            break;
        }
        pool_started++;
    }
    return pool_started;
}

void bm_sme_pool_run(void (*part)(void *ctx, uint32_t index), void *ctx,
                     uint32_t parts)
{
    if (parts <= 1 || pthread_mutex_trylock(&pool_owner) != 0) {
        for (uint32_t i = 0; i < parts; i++) {
            part(ctx, i);
        }
        return;
    }
    const uint32_t helpers = start_helpers(parts - 1 < HELPERS ? parts - 1
                                                               : HELPERS);
    const uint32_t pooled = helpers + 1 < parts ? helpers + 1 : parts;
    atomic_store_explicit(&pool_part, part, memory_order_relaxed);
    atomic_store_explicit(&pool_ctx, ctx, memory_order_relaxed);
    atomic_store_explicit(&pool_done, 0, memory_order_relaxed);
    pthread_mutex_lock(&pool_lock);
    const uint64_t last = atomic_load_explicit(&pool_call,
                                               memory_order_relaxed);
    atomic_store_explicit(&pool_call, ((last >> 16) + 1) << 16 | pooled,
                          memory_order_release);
    pthread_cond_broadcast(&pool_wake);
    pthread_mutex_unlock(&pool_lock);

    part(ctx, 0);
    for (uint32_t i = pooled; i < parts; i++) {
        part(ctx, i);
    }
    while (atomic_load_explicit(&pool_done, memory_order_acquire) + 1 <
           pooled) {
    }
    pthread_mutex_unlock(&pool_owner);
}
