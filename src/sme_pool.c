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

void bm_sme_pool_run_report(void (*part)(void *ctx, uint32_t index), void *ctx,
                            uint32_t parts, uint32_t *at_once)
{
    if (parts <= 1 || pthread_mutex_trylock(&pool_owner) != 0) {
        if (at_once != NULL) {
            *at_once = 1;
        }
        for (uint32_t i = 0; i < parts; i++) {
            part(ctx, i);
        }
        return;
    }
    const uint32_t helpers = start_helpers(parts - 1 < HELPERS ? parts - 1
                                                               : HELPERS);
    const uint32_t pooled = helpers + 1 < parts ? helpers + 1 : parts;
    // Set before the call count that starts the parts, so a helper reads it
    // through the release that wakes it.
    if (at_once != NULL) {
        *at_once = pooled;
    }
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

void bm_sme_pool_run(void (*part)(void *ctx, uint32_t index), void *ctx,
                     uint32_t parts)
{
    bm_sme_pool_run_report(part, ctx, parts, NULL);
}

void bm_sme_barrier_init(bm_sme_barrier *barrier, uint32_t parts)
{
    atomic_store_explicit(&barrier->state, 0, memory_order_relaxed);
    barrier->parts = parts;
}

void bm_sme_barrier_wait(bm_sme_barrier *barrier)
{
    // The round this part is about to complete. It cannot have turned over
    // yet, since that needs this part's own arrival.
    const uint64_t round = atomic_load_explicit(&barrier->state,
                                                memory_order_acquire) >>
                           BM_SME_BARRIER_ROUND_SHIFT;
    const uint64_t arrived =
        (atomic_fetch_add_explicit(&barrier->state, 1, memory_order_acq_rel) +
         1) &
        0xffffffffu;
    if (arrived == barrier->parts) {
        // Clearing the count and turning the round over is one exchange, so a
        // part that arrives for the next round finds the word ready for it.
        atomic_fetch_add_explicit(
            &barrier->state,
            (UINT64_C(1) << BM_SME_BARRIER_ROUND_SHIFT) - barrier->parts,
            memory_order_release);
        return;
    }
    while ((atomic_load_explicit(&barrier->state, memory_order_acquire) >>
            BM_SME_BARRIER_ROUND_SHIFT) == round) {
        __asm__ volatile("yield");
    }
}
