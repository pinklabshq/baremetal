// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>

#include "vs.h"

int vs_checks_pass(const vs_pair *pair)
{
    return pair->check_pass[VS_BASE] && pair->check_pass[VS_OURS];
}

double vs_ratio(double base_ns, double ours_ns)
{
    return base_ns / ours_ns;
}

int vs_first_side(uint64_t turn)
{
    return turn % 2 == 0 ? VS_BASE : VS_OURS;
}

// Accelerate's in-cache calls ran 20 to 28% slower right after our ten-thread
// block than alone, and 1 ms of its own calls did not bring them back, so a
// hot block warms in 1 ms windows until three in a row agree within 2%, for
// at least 10 ms and at most 200 ms. The timed part covers at least 2 ms, so
// the warm-up does not dominate a run at small sizes.
vs_block_policy vs_block_policy_hot(void)
{
    vs_block_policy policy = {.cold = 0,
                              .block_samples = 8,
                              .block_ns = 2000000,
                              .warm_ns = 1000000,
                              .stable = 0.02,
                              .min_warm_ns = 10000000,
                              .max_warm_ns = 200000000,
                              .idle_ns = 0};
    return policy;
}

// One call every 100 us or more: twice the pool's spin.
vs_block_policy vs_block_policy_cold(void)
{
    vs_block_policy policy = {.cold = 1,
                              .block_samples = 8,
                              .block_ns = 0,
                              .warm_ns = 0,
                              .stable = 0,
                              .min_warm_ns = 0,
                              .max_warm_ns = 0,
                              .idle_ns = 100000};
    return policy;
}

static uint64_t process_cpu_ns(void)
{
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        return 0;
    }
    uint64_t us = (uint64_t)usage.ru_utime.tv_sec * 1000000u +
                  (uint64_t)usage.ru_utime.tv_usec +
                  (uint64_t)usage.ru_stime.tv_sec * 1000000u +
                  (uint64_t)usage.ru_stime.tv_usec;
    return us * 1000u;
}

static void idle(uint64_t ns)
{
    if (ns == 0) {
        return;
    }
    struct timespec wait = {.tv_sec = (time_t)(ns / 1000000000u),
                            .tv_nsec = (long)(ns % 1000000000u)};
    while (nanosleep(&wait, &wait) != 0) {
    }
}

static bm_status one_sample(vs_runner *runner, int side, uint64_t *ns)
{
    vs_pair *pair = runner->pair;
    uint32_t calls = runner->policy.cold ? 1 : pair->calls;
    return pair->sample(pair->state, side, calls, ns);
}

static int compare_u64(const void *a, const void *b)
{
    uint64_t x = *(const uint64_t *)a;
    uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

// Untimed samples of side in windows until their medians settle.
static bm_status warm(vs_runner *runner, int side, uint64_t *scratch)
{
    const vs_block_policy *policy = &runner->policy;
    double medians[3] = {0, 0, 0};
    uint32_t windows = 0;
    uint64_t warmed = 0;
    for (;;) {
        uint64_t covered = 0;
        uint32_t count = 0;
        do {
            idle(policy->idle_ns);
            uint64_t ns = 0;
            bm_status status = one_sample(runner, side, &ns);
            if (status != BM_OK) {
                return status;
            }
            if (count < VS_MAX_BLOCK) {
                scratch[count++] = ns;
            }
            covered += ns > 0 ? ns : 1;
        } while (covered < policy->warm_ns);
        warmed += covered;
        qsort(scratch, count, sizeof *scratch, compare_u64);
        medians[windows % 3] = (double)scratch[count / 2];
        windows++;
        if (policy->stable <= 0.0) {
            break;
        }
        if (windows >= 3 && warmed >= policy->min_warm_ns) {
            double low = fmin(medians[0], fmin(medians[1], medians[2]));
            double high = fmax(medians[0], fmax(medians[1], medians[2]));
            if (high <= low * (1.0 + policy->stable)) {
                break;
            }
        }
        if (warmed >= policy->max_warm_ns) {
            runner->unsettled[side]++;
            break;
        }
    }
    runner->warm_ns[side] += warmed;
    return BM_OK;
}

// One side's block: the warm-up, then the timed samples into out. *count is
// 0 for a turn's first block, which takes samples until the policy's count
// and time are both met and sets it; the second block takes as many.
static bm_status block(vs_runner *runner, int side, uint64_t *out,
                       uint32_t *count)
{
    const vs_block_policy *policy = &runner->policy;
    bm_status status = warm(runner, side, out);
    if (status != BM_OK) {
        return status;
    }
    uint32_t fixed = *count;
    uint64_t covered = 0;
    uint64_t cpu = 0;
    uint32_t i = 0;
    while (fixed > 0 ? i < fixed
                     : i < VS_MAX_BLOCK && (i < policy->block_samples ||
                                            covered < policy->block_ns)) {
        idle(policy->idle_ns);
        if (i == 0) {
            cpu = process_cpu_ns();
        }
        status = one_sample(runner, side, &out[i]);
        if (status != BM_OK) {
            return status;
        }
        covered += out[i];
        i++;
    }
    idle(policy->idle_ns);
    runner->cpu_ns[side] += process_cpu_ns() - cpu;
    runner->calls[side] +=
        (uint64_t)i * (policy->cold ? 1u : (uint64_t)runner->pair->calls);
    *count = i;
    return BM_OK;
}

static bm_status turn_of_blocks(vs_runner *runner)
{
    uint64_t *base = runner->base_block;
    int first = vs_first_side(runner->turns);
    runner->turns++;
    uint32_t count = 0;
    bm_status status =
        block(runner, first, first == VS_BASE ? base : runner->queue, &count);
    if (status == BM_OK) {
        status = block(runner, 1 - first,
                       first == VS_BASE ? runner->queue : base, &count);
    }
    for (uint32_t i = 0; status == BM_OK && i < count; i++) {
        status = bm_samples_push(&runner->base, base[i]);
    }
    runner->queued = count;
    runner->next = 0;
    return status;
}

bm_status vs_runner_sample(void *ctx, uint64_t *ns)
{
    vs_runner *runner = ctx;
    if (runner->policy.block_samples == 0 ||
        runner->policy.block_samples > VS_MAX_BLOCK ||
        runner->policy.stable < 0.0) {
        return BM_ERR_ARG;
    }
    if (runner->next == runner->queued) {
        bm_status status = turn_of_blocks(runner);
        if (status != BM_OK) {
            return status;
        }
    }
    *ns = runner->queue[runner->next++];
    return BM_OK;
}

void vs_runner_trim(vs_runner *runner, uint32_t warmup, size_t count)
{
    bm_samples *base = &runner->base;
    if (base->count == 0) {
        return;
    }
    size_t drop = warmup < base->count ? warmup : base->count;
    memmove(base->values, base->values + drop,
            (base->count - drop) * sizeof *base->values);
    base->count -= drop;
    if (base->count > count) {
        base->count = count;
    }
}
