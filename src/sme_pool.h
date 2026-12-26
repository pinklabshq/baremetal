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
// round over in one exchange. A part that waits here is waiting for one that
// is already running, and that wait is short while every part has a core. On a
// loaded machine the OS can have one of them off core for a whole scheduler
// window, and then a part that waits by spinning holds a core the others need:
// so a part spins first, and where BM_SME_BARRIER_PARK_MIN_PARTS or more parts
// meet it sleeps after BM_SME_BARRIER_SPIN_NS instead, and wakes when the round
// turns over. The part that completes a round makes that wake only when
// someone is asleep.
// Sleeping costs a wake, and a wake costs more than spinning through a round
// that is shorter than it: on ten parts with twelve threads of other work, a
// wake onto a core that has to be scheduled again is around 100 us, while a
// round whose parts all hold a core is under a microsecond and a loaded one is
// tens. So parts park only where rounds have been consistently longer than that,
// which is what BM_SME_BARRIER_PARK_MIN_ROUND_NS carries: the average of recent
// rounds, so that one late round among thousands of short ones does not turn
// parking on.
// Both are plain non-streaming calls, so no call site may enter this from
// inside a streaming region: Clang rejects it, since a streaming function
// cannot call a plain one. Parts that do not all run at once must not enter
// it.
typedef struct {
    _Atomic uint64_t state;
    // Parts asleep on this barrier. A round that nobody parked on needs no
    // wake, so the part that turns it over makes no system call then.
    _Atomic uint32_t parked;
    // The average of recent rounds, an eighth of the newest, written by the
    // part that turned a round over and read by parts that may park. Zero until
    // the first round ends, so the first round of every call spins.
    _Atomic uint32_t round_ns;
    uint32_t parts;
    // When that round was turned over, to time the next one. Only a barrier
    // that may park keeps it.
    uint64_t last_turn_ns;
} bm_sme_barrier;

#define BM_SME_BARRIER_ROUND_SHIFT 32

// A round is a few microseconds when every part has a core and a whole
// scheduler window when the OS has one of them off core: measured on an M4 Pro,
// 2 to 15 us at two parts quiet, 40 to 230 us at two parts with twelve threads
// of other work running, and 2 to 15 ms at ten parts under that load. So spin
// past a round that is only sharing cores, and park past one that cannot
// finish: a part waiting on one that has lost the core must not hold a core of
// its own, but a part waiting on one that is merely slower must not pay a wake.
// Open, measured: `bm_cpu_nbody` verlet at ten parts carries 100-200 us of
// imbalance per round on its own, which is above a short spin, so it would park
// where spinning would be better and lose 11% quiet. Built and measured at
// 1 ms: a quiet round costs 0.9 to 36 us per part at every shape measured, so a
// quiet round never reaches the park at any part count, verlet at ten parts is
// 1.005 of main, and a round in which a part has lost the core still costs 2 to
// 15 ms, so it still parks.
#define BM_SME_BARRIER_SPIN_NS 1000000u
#define BM_SME_BARRIER_PARK_NS 4000000ULL
#define BM_SME_BARRIER_PARK_MIN_PARTS 4u
// A round shorter than this cannot pay for a wake, so parts park only where the
// average round has been at least this long.
#define BM_SME_BARRIER_PARK_MIN_ROUND_NS 1000000u

__attribute__((visibility("hidden")))
void bm_sme_barrier_init(bm_sme_barrier *barrier, uint32_t parts);

__attribute__((visibility("hidden")))
void bm_sme_barrier_wait(bm_sme_barrier *barrier);

#endif
