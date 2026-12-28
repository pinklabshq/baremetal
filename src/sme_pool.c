// SPDX-License-Identifier: Apache-2.0
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>

#include <os/clock.h>
#include <os/os_sync_wait_on_address.h>

#include <baremetal/timing.h>

#include "sme_pool.h"

#define HELPERS (BM_SME_MAX_THREADS - 1)

static pthread_mutex_t pool_owner = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pool_wake = PTHREAD_COND_INITIALIZER;
static uint32_t pool_started;

static void (*_Atomic pool_part)(void *, uint32_t);
static void *_Atomic pool_ctx;
// Calls to run on the calling thread because the pooled ones just before them
// showed the machine is not running the helpers, and the run of consecutive
// crowded calls that arms it. Two in a row, so one scheduling hiccup on a healthy
// machine does not cost the pool.
#define POOL_CROWDED_CALLS 32u
#define POOL_CROWDED_STRIKES 2u
// What one helper that was not being scheduled costs to show up, in nanoseconds,
// as this pool last measured it on a call that used the helpers. A crowded call
// sends its parts out only if one part is long enough that the wait for the
// helpers is smaller than the work they take off the caller, which is
// part_ns * (pooled - 1) > this. Below that the helpers are a scheduling window
// with nothing behind it, and the call runs here instead. Measured rather than
// assumed, because the same machine charges ~100 us with the helpers parked and
// 1-4 ms with every core oversubscribed.
#define POOL_WAKE_FLOOR_NS 20000u
#define POOL_WAKE_CEIL_NS 8000000u
static _Atomic uint32_t pool_wake_ns;
static _Atomic uint32_t pool_crowded;
static _Atomic uint32_t pool_strikes;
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
    // A barrier call is left alone: its parts have to meet, so routing it to one
    // thread is a different shape of work, not a cheaper way to run the same one.
    const int crowded = at_once == NULL &&
                        atomic_load_explicit(&pool_crowded,
                                             memory_order_relaxed) != 0u;
    if (parts <= 1 || pthread_mutex_trylock(&pool_owner) != 0) {
        if (crowded) {
            atomic_fetch_sub_explicit(&pool_crowded, 1, memory_order_relaxed);
        }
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
    // A crowded call is sized by its first part before anything is sent out. When
    // one part is too short to pay for a helper showing up, the rest runs here;
    // when it is long, the call is large enough that the helpers are worth a late
    // start, and they take their parts one part-time behind. Either way part i
    // runs on the thread whose index is i, so what a part sees does not change.
    uint64_t t0 = 0;
    uint64_t first_ns = 0;
    int ran_first = 0;
    if (crowded) {
        t0 = bm_cpu_now_ns();
        part(ctx, 0);
        first_ns = bm_cpu_now_ns() - t0;
        ran_first = 1;
        if (first_ns * (uint64_t)(pooled - 1) <=
            atomic_load_explicit(&pool_wake_ns, memory_order_relaxed)) {
            atomic_fetch_sub_explicit(&pool_crowded, 1, memory_order_relaxed);
            for (uint32_t i = 1; i < parts; i++) {
                part(ctx, i);
            }
            pthread_mutex_unlock(&pool_owner);
            return;
        }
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

    if (!ran_first) {
        t0 = bm_cpu_now_ns();
        part(ctx, 0);
    }
    for (uint32_t i = pooled; i < parts; i++) {
        part(ctx, i);
    }
    const uint64_t own = bm_cpu_now_ns() - t0;
    while (atomic_load_explicit(&pool_done, memory_order_acquire) + 1 <
           pooled) {
    }
    const uint64_t wait = bm_cpu_now_ns() - t0 - own;
    if (ran_first) {
        // What the wait cost beyond the one part the caller ran first: the delay
        // this machine is adding to a helper showing up, which is the number the
        // next crowded call decides on. A decaying maximum, so one bad call keeps
        // the next decision honest and a machine that recovers is believed again
        // a few calls later.
        const uint64_t excess = wait > first_ns ? wait - first_ns : 0u;
        const uint64_t prev =
            atomic_load_explicit(&pool_wake_ns, memory_order_relaxed);
        uint64_t next = prev - prev / 4u;
        if (excess > next) {
            next = excess;
        }
        if (next < POOL_WAKE_FLOOR_NS) {
            next = POOL_WAKE_FLOOR_NS;
        }
        if (next > POOL_WAKE_CEIL_NS) {
            next = POOL_WAKE_CEIL_NS;
        }
        atomic_store_explicit(&pool_wake_ns, (uint32_t)next,
                              memory_order_relaxed);
    }
    // The part of the call spent waiting for parts that helpers had taken, against
    // what running every part here would have cost. This thread ran `ran` parts in
    // `own`, so all `parts` of them cost about own * parts / ran; when the call
    // took more than that, the helpers are not paying for themselves, and the pool
    // is charging a scheduling window per part for nothing. Run the next calls on
    // the calling thread, which costs the serial time, until one of them shows the
    // helpers running again. Counting `ran` matters when the machine only starts a
    // few helpers: the caller then runs most of the parts itself, and comparing the
    // wait against `parts * own` would never see that as crowded.
    const uint64_t ran = parts - pooled + 1u;
    if (wait > own * (uint64_t)(pooled - 1) / ran) {
        if (atomic_fetch_add_explicit(&pool_strikes, 1u, memory_order_relaxed) +
                1u >=
            POOL_CROWDED_STRIKES) {
            atomic_store_explicit(&pool_crowded, POOL_CROWDED_CALLS,
                                  memory_order_relaxed);
            atomic_store_explicit(&pool_strikes, 0u, memory_order_relaxed);
        }
    } else {
        atomic_store_explicit(&pool_strikes, 0u, memory_order_relaxed);
        if (crowded) {
            // A call sent to the helpers whose helpers kept up says the machine is
            // scheduling them again, so there is nothing left to guard against.
            atomic_store_explicit(&pool_crowded, 0u, memory_order_relaxed);
        }
    }
    pthread_mutex_unlock(&pool_owner);
}

void bm_sme_pool_run(void (*part)(void *ctx, uint32_t index), void *ctx,
                     uint32_t parts)
{
    bm_sme_pool_run_report(part, ctx, parts, NULL);
}

#ifdef BM_BARRIER_PROBE
// Counters for the bench harness only: never compiled into the library.
static _Atomic uint64_t probe_parks, probe_rounds, probe_waits, probe_spin_ns;
uint64_t bm_barrier_probe_parks(void)
{
    return atomic_load_explicit(&probe_parks, memory_order_relaxed);
}
void bm_barrier_probe_read(uint64_t *rounds, uint64_t *waits, uint64_t *spin_ns,
                           uint64_t *parks)
{
    *rounds = atomic_load(&probe_rounds);
    *waits = atomic_load(&probe_waits);
    *spin_ns = atomic_load(&probe_spin_ns);
    *parks = atomic_load(&probe_parks);
}
#endif

void bm_sme_barrier_init(bm_sme_barrier *barrier, uint32_t parts)
{
    atomic_store_explicit(&barrier->state, 0, memory_order_relaxed);
    atomic_store_explicit(&barrier->parked, 0, memory_order_relaxed);
    atomic_store_explicit(&barrier->round_ns, 0, memory_order_relaxed);
    barrier->parts = parts;
    // Only a barrier that may park keeps the clock. Below the park count the
    // word is never read, and the few-part path makes no clock read at all.
    barrier->last_turn_ns =
        parts >= BM_SME_BARRIER_PARK_MIN_PARTS ? bm_cpu_now_ns() : 0;
}

// Waits until the round this part is in has turned over. Few parts, what this
// part waits for is bounded by what the others are doing, so spin, which makes
// no system call. Many parts, spin past a round that is only sharing cores and
// then park, so a part waiting on one that has lost the core does not hold a
// core of its own - but only where the last round outlasted the spin, because a
// wake onto a round shorter than that costs more than spinning through it.
static void barrier_wait_round(bm_sme_barrier *barrier, uint64_t round)
{
#ifdef BM_BARRIER_PROBE
    const uint64_t probe_t0 = bm_cpu_now_ns();
    atomic_fetch_add_explicit(&probe_waits, 1, memory_order_relaxed);
#endif
    const int park =
        barrier->parts >= BM_SME_BARRIER_PARK_MIN_PARTS &&
        atomic_load_explicit(&barrier->round_ns, memory_order_relaxed) >=
            BM_SME_BARRIER_PARK_MIN_ROUND_NS;
    uint64_t spins = 0;
    const uint64_t spin_until =
        park ? bm_cpu_now_ns() + BM_SME_BARRIER_SPIN_NS : 0;
    for (;;) {
        if ((atomic_load_explicit(&barrier->state, memory_order_acquire) >>
             BM_SME_BARRIER_ROUND_SHIFT) != round) {
            return;
        }
        // Only a part that may park reads the clock: the few-part path is the
        // loop it always was, a load and a yield, with no clock read at all.
        if (park && ++spins >= 64) {
            spins = 0;
            if (bm_cpu_now_ns() >= spin_until) {
                break;
            }
        }
        __asm__ volatile("yield");
    }
    while ((atomic_load_explicit(&barrier->state, memory_order_acquire) >>
            BM_SME_BARRIER_ROUND_SHIFT) == round) {
        // Parked mask first, then the value to expect: a round that turns over
        // in between leaves the word different from that value, so the wait
        // returns at once instead of sleeping through a wake gone by.
        atomic_fetch_add_explicit(&barrier->parked, 1, memory_order_seq_cst);
        const uint64_t seen =
            atomic_load_explicit(&barrier->state, memory_order_seq_cst);
        if ((seen >> BM_SME_BARRIER_ROUND_SHIFT) == round) {
#ifdef BM_BARRIER_PROBE
            atomic_fetch_add_explicit(&probe_parks, 1, memory_order_relaxed);
#endif
            os_sync_wait_on_address_with_timeout(
                &barrier->state, seen, sizeof barrier->state,
                OS_SYNC_WAIT_ON_ADDRESS_NONE, OS_CLOCK_MACH_ABSOLUTE_TIME,
                BM_SME_BARRIER_PARK_NS);
        }
        atomic_fetch_sub_explicit(&barrier->parked, 1, memory_order_seq_cst);
    }
#ifdef BM_BARRIER_PROBE
    atomic_fetch_add_explicit(&probe_spin_ns, bm_cpu_now_ns() - probe_t0,
                              memory_order_relaxed);
#endif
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
        // How long this round took, for a part that may park: a round shorter
        // than the spin cannot pay for a wake, so parts park only while the
        // average round outlasts the spin. Zero at the start of a call, so the
        // first round always spins.
        if (barrier->parts >= BM_SME_BARRIER_PARK_MIN_PARTS) {
            const uint64_t now = bm_cpu_now_ns();
            const uint64_t took = now - barrier->last_turn_ns;
            barrier->last_turn_ns = now;
            // An average, so rounds have to be consistently long before this
            // barrier parks: in a call with thousands of sub-microsecond rounds,
            // one round that lost the core must not make the short rounds after
            // it pay a wake each. An eighth of this round and seven eighths of
            // the history means one late round in eight cannot carry it, while
            // a run of long rounds still gets there.
            const uint32_t clamp = BM_SME_BARRIER_PARK_MIN_ROUND_NS * 8u;
            const uint32_t measured = took > clamp ? clamp : (uint32_t)took;
            uint32_t avg = atomic_load_explicit(&barrier->round_ns,
                                                memory_order_relaxed);
            avg -= avg >> 3;
            avg += measured >> 3;
            atomic_store_explicit(&barrier->round_ns, avg,
                                  memory_order_relaxed);
        }
        // Clearing the count and turning the round over is one exchange, so a
        // part that arrives for the next round finds the word ready for it.
        // Seq_cst against the parker's increment of parked and its own read of
        // this word: either this store and this read of parked are seen by it,
        // or its increment and read are seen here, so a wake is never lost.
        atomic_fetch_add_explicit(
            &barrier->state,
            (UINT64_C(1) << BM_SME_BARRIER_ROUND_SHIFT) - barrier->parts,
            memory_order_seq_cst);
#ifdef BM_BARRIER_PROBE
        atomic_fetch_add_explicit(&probe_rounds, 1, memory_order_relaxed);
#endif
        if (atomic_load_explicit(&barrier->parked, memory_order_seq_cst) != 0) {
            os_sync_wake_by_address_all(&barrier->state, sizeof barrier->state,
                                        OS_SYNC_WAKE_BY_ADDRESS_NONE);
        }
        return;
    }
    barrier_wait_round(barrier, round);
}
