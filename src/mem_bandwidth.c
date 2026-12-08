// SPDX-License-Identifier: Apache-2.0
#include <dispatch/dispatch.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/qos.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <xlocale.h>

#include <baremetal/bandwidth.h>
#include <baremetal/dispatch.h>

const char *bm_stream_op_name(bm_stream_op op)
{
    switch (op) {
    case BM_STREAM_COPY:
        return "copy";
    case BM_STREAM_SCALE:
        return "scale";
    case BM_STREAM_ADD:
        return "add";
    case BM_STREAM_TRIAD:
        return "triad";
    }
    return NULL;
}

unsigned bm_stream_op_arrays(bm_stream_op op)
{
    switch (op) {
    case BM_STREAM_COPY:
    case BM_STREAM_SCALE:
        return 2;
    case BM_STREAM_ADD:
    case BM_STREAM_TRIAD:
        return 3;
    }
    return 0;
}

uint64_t bm_stream_bytes_per_iter(bm_stream_op op, uint64_t array_bytes)
{
    return bm_stream_op_arrays(op) * array_bytes;
}

double bm_stream_gbs(uint64_t bytes, double ns)
{
    return ns > 0.0 ? (double)bytes / ns : 0.0;
}

bm_status bm_stream_expected(bm_stream_op op, double *a, double *b, double *c)
{
    if (a == NULL || b == NULL || c == NULL || bm_stream_op_name(op) == NULL) {
        return BM_ERR_ARG;
    }
    double x = 2.0;
    double y = 2.0;
    double z = 0.0;
    for (int k = 0; k <= (int)op; k++) {
        switch ((bm_stream_op)k) {
        case BM_STREAM_COPY:
            z = x;
            break;
        case BM_STREAM_SCALE:
            y = BM_STREAM_SCALAR * z;
            break;
        case BM_STREAM_ADD:
            z = x + y;
            break;
        case BM_STREAM_TRIAD:
            x = y + BM_STREAM_SCALAR * z;
            break;
        }
    }
    *a = x;
    *b = y;
    *c = z;
    return BM_OK;
}

const char *bm_stream_qos_name(bm_stream_qos qos)
{
    switch (qos) {
    case BM_STREAM_QOS_USER_INTERACTIVE:
        return "user_interactive";
    case BM_STREAM_QOS_BACKGROUND:
        return "background";
    }
    return NULL;
}

static uint32_t sysctl_u32(const char *name, uint32_t fallback)
{
    int32_t value = 0;
    size_t size = sizeof value;
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0 || value <= 0) {
        return fallback;
    }
    return (uint32_t)value;
}

bm_stream_options bm_stream_options_default(void)
{
    uint32_t e_cores = sysctl_u32("hw.perflevel1.logicalcpu", 0);
    bm_stream_options options = {
        .min_array_bytes = BM_STREAM_MIN_BYTES,
        .max_array_bytes = BM_STREAM_MAX_BYTES,
        .max_threads = sysctl_u32("hw.perflevel0.logicalcpu", 1),
        .background_threads = e_cores < 4 ? e_cores : 4,
        .policy = bm_run_policy_default(),
    };
    return options;
}

bm_status bm_stream_results_append(bm_stream_results *results,
                                   bm_result *result)
{
    if (results == NULL || result == NULL) {
        return BM_ERR_ARG;
    }
    if (results->count == results->capacity) {
        size_t capacity = results->capacity == 0 ? 64 : 2 * results->capacity;
        bm_result *items =
            realloc(results->items, capacity * sizeof *results->items);
        if (items == NULL) {
            return BM_ERR_MEMORY;
        }
        results->items = items;
        results->capacity = capacity;
    }
    results->items[results->count++] = *result;
    bm_result_init(result);
    return BM_OK;
}

void bm_stream_results_free(bm_stream_results *results)
{
    if (results == NULL) {
        return;
    }
    for (size_t i = 0; i < results->count; i++) {
        bm_result_free(&results->items[i]);
    }
    free(results->items);
    results->items = NULL;
    results->count = 0;
    results->capacity = 0;
}

static bm_status add_u64(bm_result *result, const char *key, uint64_t value)
{
    char text[24];
    snprintf(text, sizeof text, "%" PRIu64, value);
    return bm_result_add_param(result, key, text);
}

static bm_status add_double(bm_result *result, const char *key, double value)
{
    char text[32];
    snprintf_l(text, sizeof text, NULL, "%.17g", value);
    return bm_result_add_param(result, key, text);
}

bm_status bm_stream_describe(bm_result *result, const bm_stream_run *run)
{
    if (result == NULL || run == NULL || run->target == NULL ||
        run->clock == NULL || bm_stream_op_name(run->op) == NULL ||
        run->element_bytes == 0 || run->array_bytes % run->element_bytes != 0 ||
        !(run->tick_ns > 0.0)) {
        return BM_ERR_ARG;
    }
    if (result->samples.count == 0) {
        return BM_ERR_EMPTY;
    }

    uint64_t bytes = bm_stream_bytes_per_iter(run->op, run->array_bytes);
    double median_gbs = bm_stream_gbs(bytes, result->summary.median);
    int validated =
        run->mismatches == 0 && run->checksum == run->expected_checksum;
    bm_dispatch_drift drift;
    bm_status status = bm_dispatch_drift_compute(&result->samples, &drift);
    if (status == BM_ERR_EMPTY) {
        // Fewer than five samples have no fifths to compare.
        drift.first_fifth_median_ns = result->summary.median;
        drift.last_fifth_median_ns = result->summary.median;
        drift.drift = 0;
        status = BM_OK;
    }

    if (status == BM_OK) {
        status = bm_result_add_param(result, "target", run->target);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "op", bm_stream_op_name(run->op));
    }
    if (status == BM_OK && run->qos != NULL) {
        status = bm_result_add_param(result, "qos", run->qos);
    }
    if (status == BM_OK) {
        status = add_u64(result, "threads", run->threads);
    }
    if (status == BM_OK) {
        status = add_u64(result, "array_bytes", run->array_bytes);
    }
    if (status == BM_OK) {
        status = add_u64(result, "elements",
                         run->array_bytes / run->element_bytes);
    }
    if (status == BM_OK) {
        status = add_u64(result, "element_bytes", run->element_bytes);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "clock", run->clock);
    }
    if (status == BM_OK) {
        status = add_u64(result, "bytes_per_iter", bytes);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "validated",
                                     validated ? "true" : "false");
    }
    if (status == BM_OK) {
        status = add_double(result, "checksum", run->checksum);
    }
    if (status == BM_OK) {
        status = add_double(result, "expected_checksum",
                            run->expected_checksum);
    }
    if (status == BM_OK) {
        status = add_u64(result, "mismatches", run->mismatches);
    }
    if (status == BM_OK) {
        status = add_double(result, "min_region_ticks",
                            (double)result->summary.min / run->tick_ns);
    }
    if (status == BM_OK) {
        status = bm_result_add_param(result, "drift",
                                     drift.drift ? "true" : "false");
    }
    if (status == BM_OK) {
        status = add_double(result, "first_fifth_median_ns",
                            drift.first_fifth_median_ns);
    }
    if (status == BM_OK) {
        status = add_double(result, "last_fifth_median_ns",
                            drift.last_fifth_median_ns);
    }
    if (status == BM_OK) {
        status = add_double(result, "median_gbs", median_gbs);
    }
    if (status == BM_OK) {
        status = add_double(result, "fraction_of_ceiling",
                            median_gbs / BM_STREAM_CEILING_GBS);
    }
    if (status == BM_OK) {
        bm_rate rate = {"GB/s", (double)bytes, 1e9};
        status = bm_result_set_rate(result, &rate);
    }
    return status;
}

static int is_idle_state(const char *name)
{
    return strcmp(name, "DOWN") == 0 || strcmp(name, "IDLE") == 0;
}

// Appends text to buffer at *used, failing rather than truncating.
static int append(char *buffer, size_t size, size_t *used, const char *text)
{
    size_t length = strlen(text);
    if (*used + length >= size) {
        return 0;
    }
    memcpy(buffer + *used, text, length + 1);
    *used += length;
    return 1;
}

bm_status bm_stream_clusters(const bm_clock_snapshot *snapshot, char *active,
                             size_t active_size, char *used, size_t used_size)
{
    if (snapshot == NULL || active == NULL || used == NULL ||
        active_size == 0 || used_size == 0) {
        return BM_ERR_ARG;
    }
    active[0] = '\0';
    used[0] = '\0';
    if (!snapshot->has_cpu_residency || snapshot->cpu_cluster_count == 0 ||
        snapshot->interval_ns == 0) {
        return BM_ERR_EMPTY;
    }

    size_t active_used = 0;
    size_t used_used = 0;
    for (size_t i = 0; i < snapshot->cpu_cluster_count; i++) {
        const bm_cpu_cluster *cluster = &snapshot->cpu_clusters[i];
        uint64_t busy = 0;
        for (size_t s = 0; s < cluster->state_count; s++) {
            if (!is_idle_state(cluster->states[s].name)) {
                busy += cluster->states[s].residency_ns;
            }
        }
        double fraction = (double)busy / (double)snapshot->interval_ns;
        char entry[BM_CLOCKS_NAME_BYTES + 32];
        snprintf_l(entry, sizeof entry, NULL, "%s%s=%.2f", i == 0 ? "" : ",",
                   cluster->name, fraction);
        if (!append(active, active_size, &active_used, entry)) {
            return BM_ERR_RANGE;
        }
        if (fraction >= 0.5 &&
            (!append(used, used_size, &used_used, used_used == 0 ? "" : "+") ||
             !append(used, used_size, &used_used, cluster->name))) {
            return BM_ERR_RANGE;
        }
    }
    if (used_used == 0 && !append(used, used_size, &used_used, "none")) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

static bm_status options_valid(const bm_stream_options *options)
{
    uint64_t low = options->min_array_bytes;
    if (low < (16u << 10) || (low & (low - 1)) != 0 ||
        options->max_array_bytes < low || options->policy.min_samples == 0 ||
        options->policy.max_samples < options->policy.min_samples) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

enum job {
    JOB_INIT,
    JOB_OP,
    JOB_CHECK,
    JOB_EXIT,
};

// What one thread found in its slice after a run. Padded to a cache line of
// its own, so the threads' writes do not share one.
typedef struct slice_check {
    double sum;
    uint64_t mismatches;
    char pad[128 - sizeof(double) - sizeof(uint64_t)];
} slice_check;

typedef struct pool pool;

typedef struct worker {
    pool *owner;
    uint32_t index;
    pthread_t thread;
} worker;

// The threads of one CPU run and the arrays they share. The calling thread
// writes the job, then bumps generation; every thread spins on generation, runs
// the job over its slice, and the last to finish reads the counter and posts
// done.
struct pool {
    double *a;
    double *b;
    double *c;
    size_t elements;
    uint32_t threads;
    size_t bounds[BM_STREAM_MAX_THREADS + 1];
    worker workers[BM_STREAM_MAX_THREADS];
    slice_check checks[BM_STREAM_MAX_THREADS];
    dispatch_semaphore_t done;

    enum job job;
    bm_stream_op op;
    double expect[3];

    _Alignas(128) _Atomic uint64_t generation;
    _Alignas(128) _Atomic uint32_t remaining;
    uint64_t end_ticks;
};

static void run_op(bm_stream_op op, double *restrict a, double *restrict b,
                   double *restrict c, size_t lo, size_t hi)
{
    const double s = BM_STREAM_SCALAR;
    switch (op) {
    case BM_STREAM_COPY:
        for (size_t i = lo; i < hi; i++) {
            c[i] = a[i];
        }
        break;
    case BM_STREAM_SCALE:
        for (size_t i = lo; i < hi; i++) {
            b[i] = s * c[i];
        }
        break;
    case BM_STREAM_ADD:
        for (size_t i = lo; i < hi; i++) {
            c[i] = a[i] + b[i];
        }
        break;
    case BM_STREAM_TRIAD:
        for (size_t i = lo; i < hi; i++) {
            a[i] = b[i] + s * c[i];
        }
        break;
    }
}

static void check_slice(const double *array, double expect, size_t lo,
                        size_t hi, slice_check *out)
{
    for (size_t i = lo; i < hi; i++) {
        out->sum += array[i];
        out->mismatches += array[i] != expect;
    }
}

static void run_job(pool *p, uint32_t index)
{
    size_t lo = p->bounds[index];
    size_t hi = p->bounds[index + 1];
    slice_check *check = &p->checks[index];
    switch (p->job) {
    case JOB_INIT:
        for (size_t i = lo; i < hi; i++) {
            p->a[i] = p->expect[0];
            p->b[i] = p->expect[1];
            p->c[i] = p->expect[2];
        }
        break;
    case JOB_OP:
        run_op(p->op, p->a, p->b, p->c, lo, hi);
        break;
    case JOB_CHECK:
        check->sum = 0.0;
        check->mismatches = 0;
        check_slice(p->a, p->expect[0], lo, hi, check);
        check_slice(p->b, p->expect[1], lo, hi, check);
        check_slice(p->c, p->expect[2], lo, hi, check);
        break;
    case JOB_EXIT:
        break;
    }
}

static void *worker_main(void *arg)
{
    worker *w = arg;
    pool *p = w->owner;
    uint64_t seen = 0;
    for (;;) {
        uint64_t now;
        while ((now = atomic_load_explicit(&p->generation,
                                           memory_order_acquire)) == seen) {
            __asm__ volatile("yield");
        }
        seen = now;
        enum job job = p->job;
        run_job(p, w->index);
        if (atomic_fetch_sub_explicit(&p->remaining, 1,
                                      memory_order_acq_rel) == 1) {
            p->end_ticks = bm_cpu_ticks();
            dispatch_semaphore_signal(p->done);
        }
        if (job == JOB_EXIT) {
            return NULL;
        }
    }
}

// Runs job on every thread and returns the counter ticks from just before the
// release to the moment the last thread finished.
static uint64_t pool_run(pool *p, enum job job)
{
    p->job = job;
    atomic_store_explicit(&p->remaining, p->threads, memory_order_relaxed);
    uint64_t start = bm_cpu_ticks();
    atomic_fetch_add_explicit(&p->generation, 1, memory_order_release);
    dispatch_semaphore_wait(p->done, DISPATCH_TIME_FOREVER);
    return p->end_ticks - start;
}

static void unmap(double *array, size_t bytes)
{
    if (array != NULL) {
        munmap(array, bytes);
    }
}

static void pool_free(pool *p, uint32_t started)
{
    if (p == NULL) {
        return;
    }
    if (started == p->threads) {
        pool_run(p, JOB_EXIT);
    } else if (started > 0) {
        // Only some threads exist, so the release is counted for those.
        p->job = JOB_EXIT;
        atomic_store_explicit(&p->remaining, started, memory_order_relaxed);
        atomic_fetch_add_explicit(&p->generation, 1, memory_order_release);
        dispatch_semaphore_wait(p->done, DISPATCH_TIME_FOREVER);
    }
    for (uint32_t i = 0; i < started; i++) {
        pthread_join(p->workers[i].thread, NULL);
    }
    size_t bytes = p->elements * sizeof(double);
    unmap(p->a, bytes);
    unmap(p->b, bytes);
    unmap(p->c, bytes);
    if (p->done != NULL) {
        dispatch_release(p->done);
    }
    free(p);
}

static double *map_array(size_t bytes)
{
    void *memory = mmap(NULL, bytes, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANON, -1, 0);
    return memory == MAP_FAILED ? NULL : memory;
}

// Maps the arrays without touching them and starts the threads, then has each
// thread write the starting values into its own slice.
static bm_status pool_create(size_t array_bytes, uint32_t threads,
                             bm_stream_qos qos, pool **out)
{
    // The counters are aligned to a cache line each, past what calloc
    // promises.
    size_t size = (sizeof(pool) + _Alignof(pool) - 1) / _Alignof(pool) *
                  _Alignof(pool);
    pool *p = aligned_alloc(_Alignof(pool), size);
    if (p == NULL) {
        return BM_ERR_MEMORY;
    }
    memset(p, 0, size);
    p->elements = array_bytes / sizeof(double);
    p->threads = threads;
    p->done = dispatch_semaphore_create(0);
    p->a = map_array(array_bytes);
    p->b = map_array(array_bytes);
    p->c = map_array(array_bytes);
    if (p->done == NULL || p->a == NULL || p->b == NULL || p->c == NULL) {
        pool_free(p, 0);
        return BM_ERR_MEMORY;
    }

    // Slice bounds fall on pages, so no page is first touched by two threads.
    size_t page = (size_t)getpagesize() / sizeof(double);
    for (uint32_t t = 0; t <= threads; t++) {
        size_t bound = p->elements * t / threads;
        p->bounds[t] = t == threads ? p->elements : bound - bound % page;
    }

    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr,
                                  qos == BM_STREAM_QOS_BACKGROUND
                                      ? QOS_CLASS_BACKGROUND
                                      : QOS_CLASS_USER_INTERACTIVE,
                                  0);
    uint32_t started = 0;
    for (; started < threads; started++) {
        worker *w = &p->workers[started];
        w->owner = p;
        w->index = started;
        if (pthread_create(&w->thread, &attr, worker_main, w) != 0) {
            break;
        }
    }
    pthread_attr_destroy(&attr);
    if (started < threads) {
        pool_free(p, started);
        return BM_ERR_MEMORY;
    }

    p->expect[0] = 2.0;
    p->expect[1] = 2.0;
    p->expect[2] = 0.0;
    pool_run(p, JOB_INIT);
    *out = p;
    return BM_OK;
}

typedef struct cpu_sample_ctx {
    pool *p;
    double counter_tick_ns;
} cpu_sample_ctx;

static bm_status cpu_sample(void *ctx, uint64_t *ns)
{
    cpu_sample_ctx *sample = ctx;
    uint64_t ticks = pool_run(sample->p, JOB_OP);
    *ns = (uint64_t)llround((double)ticks * sample->counter_tick_ns);
    return BM_OK;
}

static const bm_clock_snapshot *attached_snapshot(const bm_result *result)
{
    for (size_t i = 0; i < result->attachment_count; i++) {
        if (strcmp(result->attachments[i].key, "clocks") == 0) {
            return result->attachments[i].ctx;
        }
    }
    return NULL;
}

static bm_status add_clusters(bm_result *result)
{
    char active[256];
    char used[128];
    const bm_clock_snapshot *snapshot = attached_snapshot(result);
    bm_status status = snapshot != NULL
                           ? bm_stream_clusters(snapshot, active, sizeof active,
                                                used, sizeof used)
                           : BM_ERR_EMPTY;
    if (status == BM_ERR_EMPTY) {
        active[0] = '\0';
        used[0] = '\0';
    } else if (status != BM_OK) {
        return status;
    }
    status = bm_result_add_param(result, "cluster_active", active);
    if (status == BM_OK) {
        status = bm_result_add_param(result, "clusters", used);
    }
    return status;
}

static bm_status run_cpu_op(pool *p, bm_stream_op op, const char *target,
                            bm_stream_qos qos, const bm_stream_options *options,
                            const bm_timer_test *test, double counter_tick_ns,
                            bm_result *result)
{
    char name[64];
    snprintf(name, sizeof name, "mem.stream.%s.%s", bm_stream_op_name(op),
             target);
    p->op = op;
    cpu_sample_ctx sample = {p, counter_tick_ns};
    bm_status status = bm_run_samples(name, &options->policy, cpu_sample,
                                      &sample, test, result);
    if (status != BM_OK) {
        return status;
    }

    bm_stream_expected(op, &p->expect[0], &p->expect[1], &p->expect[2]);
    pool_run(p, JOB_CHECK);
    bm_stream_run run = {
        .target = target,
        .op = op,
        .qos = bm_stream_qos_name(qos),
        .threads = p->threads,
        .array_bytes = p->elements * sizeof(double),
        .element_bytes = sizeof(double),
        .clock = "cntvct_el0",
        .expected_checksum =
            (double)p->elements * (p->expect[0] + p->expect[1] + p->expect[2]),
        .tick_ns = test->clocks[BM_CLOCK_ABSOLUTE].tick_ns,
    };
    for (uint32_t t = 0; t < p->threads; t++) {
        run.checksum += p->checks[t].sum;
        run.mismatches += p->checks[t].mismatches;
    }
    status = bm_stream_describe(result, &run);
    if (status == BM_OK) {
        status = add_clusters(result);
    }
    if (status != BM_OK) {
        bm_result_free(result);
    }
    return status;
}

static bm_status run_cpu_config(uint64_t array_bytes, uint32_t threads,
                                bm_stream_qos qos,
                                const bm_stream_options *options,
                                const bm_timer_test *test,
                                double counter_tick_ns, bm_stream_results *out)
{
    const char *target =
        qos == BM_STREAM_QOS_BACKGROUND ? "cpu_background" : "cpu";
    pool *p = NULL;
    bm_status status = pool_create(array_bytes, threads, qos, &p);
    if (status != BM_OK) {
        return status;
    }
    for (int op = 0; op < BM_STREAM_OP_COUNT && status == BM_OK; op++) {
        bm_result result;
        status = run_cpu_op(p, (bm_stream_op)op, target, qos, options, test,
                            counter_tick_ns, &result);
        if (status == BM_OK) {
            status = bm_stream_results_append(out, &result);
            if (status != BM_OK) {
                bm_result_free(&result);
            } else if (options->report != NULL) {
                options->report(&out->items[out->count - 1],
                                options->report_ctx);
            }
        }
    }
    pool_free(p, threads);
    return status;
}

bm_status bm_stream_cpu(const bm_stream_options *options,
                        bm_stream_results *out)
{
    if (options == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    if (options_valid(options) != BM_OK || options->max_threads == 0 ||
        options->max_threads > BM_STREAM_MAX_THREADS ||
        options->background_threads > BM_STREAM_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    uint64_t hz = bm_cpu_counter_hz();
    if (hz == 0) {
        return BM_ERR_CLOCK;
    }
    bm_timer_test test;
    bm_status status = bm_timer_measure(&test, NULL);
    if (status != BM_OK) {
        return status;
    }

    double counter_tick_ns = 1e9 / (double)hz;
    for (uint64_t bytes = options->min_array_bytes; status == BM_OK;
         bytes *= 2) {
        for (uint32_t t = 1; t <= options->max_threads && status == BM_OK;
             t++) {
            status = run_cpu_config(bytes, t, BM_STREAM_QOS_USER_INTERACTIVE,
                                    options, &test, counter_tick_ns, out);
        }
        if (status == BM_OK && options->background_threads > 0) {
            status = run_cpu_config(bytes, options->background_threads,
                                    BM_STREAM_QOS_BACKGROUND, options, &test,
                                    counter_tick_ns, out);
        }
        if (bytes > options->max_array_bytes / 2) {
            break;
        }
    }
    return status;
}
