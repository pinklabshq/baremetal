// SPDX-License-Identifier: Apache-2.0
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <baremetal/clocks.h>
#include <baremetal/timing.h>

bm_run_policy bm_run_policy_default(void)
{
    bm_run_policy policy = {
        .warmup = 5,
        .min_samples = 30,
        .min_duration_ns = 200000000,
        .max_samples = 10000,
    };
    return policy;
}

// The policy as the parameters a document carries, so a reader knows how the
// run chose to stop without guessing at the library's defaults.
static bm_status record_policy(bm_result *result, const bm_run_policy *policy)
{
    char value[24];

    snprintf(value, sizeof value, "%" PRIu32, policy->warmup);
    bm_status status = bm_result_add_param(result, "warmup", value);
    if (status != BM_OK) {
        return status;
    }
    snprintf(value, sizeof value, "%" PRIu32, policy->min_samples);
    status = bm_result_add_param(result, "min_samples", value);
    if (status != BM_OK) {
        return status;
    }
    snprintf(value, sizeof value, "%" PRIu64, policy->min_duration_ns);
    status = bm_result_add_param(result, "min_duration_ns", value);
    if (status != BM_OK) {
        return status;
    }
    snprintf(value, sizeof value, "%" PRIu32, policy->max_samples);
    return bm_result_add_param(result, "max_samples", value);
}

// The loop both entry points share: the self-test, the warmup, and samples
// until the policy is met. clock, when not null, names the clock the samples
// were taken with as a parameter.
static bm_status run_loop(const char *name, const bm_run_policy *policy,
                          bm_sample_workload work, void *ctx,
                          const bm_timer_test *test, const char *clock,
                          bm_result *result)
{
    if (name == NULL || policy == NULL || work == NULL || result == NULL) {
        return BM_ERR_ARG;
    }
    if (policy->min_samples == 0 || policy->max_samples < policy->min_samples) {
        return BM_ERR_ARG;
    }

    bm_clocks_mark mark;
    int marked = 0;
    bm_result filled;
    bm_result_init(&filled);
    bm_status status = bm_result_set_name(&filled, name);
    if (status != BM_OK) {
        goto fail;
    }
    status = record_policy(&filled, policy);
    if (status != BM_OK) {
        goto fail;
    }
    if (clock != NULL) {
        status = bm_result_add_param(&filled, "clock", clock);
        if (status != BM_OK) {
            goto fail;
        }
    }

    // The self-test describes the timer the samples were taken with, not the
    // workload, so it is measured before the warmup rather than after the run.
    bm_timer_test measured;
    const bm_timer_test *attached = test;
    if (attached == NULL) {
        status = bm_timer_measure(&measured, NULL);
        if (status != BM_OK) {
            goto fail;
        }
        attached = &measured;
    }
    status = bm_timer_attach(&filled, attached);
    if (status != BM_OK) {
        goto fail;
    }

    // The snapshot brackets the warmup and the samples, never one sample, so
    // its readings land outside every timed region. A machine without the
    // counters still runs, and its result says so with "clocks": null.
    marked = bm_clocks_begin(&mark) == BM_OK;

    uint64_t ns;
    for (uint32_t i = 0; i < policy->warmup; i++) {
        status = work(ctx, &ns);
        if (status != BM_OK) {
            goto fail;
        }
    }

    uint64_t total_ns = 0;
    uint32_t count = 0;
    while (count < policy->max_samples &&
           (count < policy->min_samples ||
            total_ns < policy->min_duration_ns)) {
        status = work(ctx, &ns);
        if (status != BM_OK) {
            goto fail;
        }
        status = bm_samples_push(&filled.samples, ns);
        if (status != BM_OK) {
            goto fail;
        }
        total_ns = ns > UINT64_MAX - total_ns ? UINT64_MAX : total_ns + ns;
        count++;
    }

    if (marked) {
        marked = 0;
        bm_clock_snapshot snapshot;
        if (bm_clocks_end(&mark, &snapshot) == BM_OK) {
            status = bm_clocks_attach(&filled, &snapshot);
            if (status != BM_OK) {
                goto fail;
            }
        }
    }

    status = bm_summary_compute(&filled.samples, &filled.summary);
    if (status != BM_OK) {
        goto fail;
    }

    *result = filled;
    return BM_OK;

fail:
    if (marked) {
        bm_clocks_discard(&mark);
    }
    bm_result_free(&filled);
    return status;
}

struct timed_workload {
    bm_workload work;
    void *ctx;
    double tick_ns;
};

static bm_status time_with_counter(void *ctx, uint64_t *ns)
{
    const struct timed_workload *timed = ctx;
    uint64_t start = bm_cpu_ticks();
    timed->work(timed->ctx);
    uint64_t ticks = bm_cpu_ticks() - start;

    // A counter tick of 1 ns converts exactly; a slower counter rounds to the
    // nearest nanosecond, which is the resolution the samples record.
    *ns = (uint64_t)llround((double)ticks * timed->tick_ns);
    return BM_OK;
}

bm_status bm_run(const char *name, const bm_run_policy *policy,
                 bm_workload work, void *ctx, const bm_timer_test *test,
                 bm_result *result)
{
    if (work == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t hz = bm_cpu_counter_hz();
    if (hz == 0) {
        return BM_ERR_CLOCK;
    }
    struct timed_workload timed = {work, ctx, 1e9 / (double)hz};
    return run_loop(name, policy, time_with_counter, &timed, test,
                    "cntvct_el0", result);
}

bm_status bm_run_samples(const char *name, const bm_run_policy *policy,
                         bm_sample_workload work, void *ctx,
                         const bm_timer_test *test, bm_result *result)
{
    return run_loop(name, policy, work, ctx, test, NULL, result);
}
