// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include <baremetal/baremetal.h>

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static void check_param(const bm_result *result, const char *key,
                        const char *expected)
{
    for (size_t i = 0; i < result->param_count; i++) {
        if (strcmp(result->params[i].key, key) == 0) {
            CHECK(strcmp(result->params[i].value, expected) == 0);
            if (strcmp(result->params[i].value, expected) != 0) {
                fprintf(stderr, "parameter %s is '%s', not '%s'\n", key,
                        result->params[i].value, expected);
            }
            return;
        }
    }
    fprintf(stderr, "no parameter named %s\n", key);
    failures++;
}

// The counter is the clock every other benchmark times with, so a read that
// ever went backwards would make a negative duration somewhere downstream.
static void check_counter_moves_forward(void)
{
    uint64_t previous = bm_cpu_ticks();
    uint64_t first = previous;
    int backwards = 0;

    for (int i = 0; i < 1000000; i++) {
        uint64_t now = bm_cpu_ticks();
        if (now < previous) {
            backwards++;
        }
        previous = now;
    }

    CHECK(backwards == 0);
    CHECK(previous > first);
    CHECK(bm_cpu_counter_hz() > 0);
    CHECK(bm_clock_tick_ns(BM_CLOCK_COUNTER) > 0.0);
    CHECK(bm_clock_tick_ns(BM_CLOCK_ABSOLUTE) > 0.0);
    CHECK(bm_clock_name(BM_CLOCK_COUNTER) != NULL);
    CHECK(bm_clock_name(BM_CLOCK_ABSOLUTE) != NULL);
    CHECK(bm_clock_name((bm_clock)7) == NULL);
}

// A sleep of known length is the one duration both clocks can be checked
// against, and 10 ms is long enough that no loop overhead hides in it. This
// machine wakes a 10 ms sleep between 10.7 ms and 15.1 ms whatever the thread's
// quality of service or the timer call, so the window is wide enough to hold a
// late wakeup and the two clocks are checked against each other as well.
static void check_sleep(void)
{
    static const uint64_t low = 10000000;
    static const uint64_t high = 20000000;

    struct timespec request = {.tv_sec = 0, .tv_nsec = 10000000};
    struct timespec remaining;

    uint64_t ticks_before = bm_cpu_ticks();
    uint64_t ns_before = bm_cpu_now_ns();
    CHECK(nanosleep(&request, &remaining) == 0);
    uint64_t ns_after = bm_cpu_now_ns();
    uint64_t ticks_after = bm_cpu_ticks();

    double counter_ns = (double)(ticks_after - ticks_before) *
                        bm_clock_tick_ns(BM_CLOCK_COUNTER);
    uint64_t absolute_ns = ns_after - ns_before;

    CHECK(counter_ns >= (double)low);
    CHECK(counter_ns <= (double)high);
    CHECK(absolute_ns >= low);
    CHECK(absolute_ns <= high);
    // Both clocks saw the same sleep, which is the agreement that matters: a
    // wrong tick in either one would put them a tick apart per 41.667 ns.
    CHECK(counter_ns > (double)absolute_ns * 0.99);
    CHECK(counter_ns < (double)absolute_ns * 1.01);
    if (counter_ns < (double)low || counter_ns > (double)high ||
        absolute_ns < low || absolute_ns > high) {
        fprintf(stderr, "10 ms sleep: counter %.3f ms, absolute %.3f ms\n",
                counter_ns / 1e6, (double)absolute_ns / 1e6);
    }
}

static void check_clock_measure(void)
{
    bm_samples deltas;
    memset(&deltas, 0, sizeof deltas);
    bm_clock_test clock;

    CHECK(bm_clock_measure(BM_CLOCK_COUNTER, 2000, &deltas, &clock) == BM_OK);
    CHECK(clock.reads == 2000);
    CHECK(deltas.count == 1999);
    CHECK(clock.tick_ns > 0.0);
    CHECK(clock.min_delta_ns > 0.0);
    CHECK(clock.read_cost_ns > 0.0);
    CHECK(deltas.values != NULL);
    bm_samples_free(&deltas);

    memset(&deltas, 0, sizeof deltas);
    CHECK(bm_clock_measure(BM_CLOCK_ABSOLUTE, 2000, &deltas, &clock) == BM_OK);
    CHECK(clock.reads == 2000);
    CHECK(deltas.count == 1999);
    CHECK(clock.tick_ns > 0.0);
    bm_samples_free(&deltas);

    // Without a place to keep the costs the measurement still fills the clock,
    // and fewer reads than one block make one block.
    CHECK(bm_clock_measure(BM_CLOCK_COUNTER, 100, NULL, &clock) == BM_OK);
    CHECK(clock.reads == 100);
    CHECK(clock.read_cost_ns > 0.0);

    CHECK(bm_clock_measure(BM_CLOCK_COUNTER, 1, NULL, &clock) == BM_ERR_ARG);
    CHECK(bm_clock_measure(BM_CLOCK_COUNTER, 100, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_clock_measure((bm_clock)7, 100, NULL, &clock) == BM_ERR_ARG);
}

static int compare_doubles(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

// The read cost as timing.h defines it, rebuilt from the differences the
// measurement returned. Those are in nanoseconds rounded to the nearest one,
// and a tick of at least 1 ns turns each back into the whole number of ticks
// it came from.
static double recompute_read_cost(const bm_samples *deltas, double tick_ns)
{
    size_t reads = deltas->count + 1;
    size_t size = reads < BM_TIMER_BLOCK_READS ? reads : BM_TIMER_BLOCK_READS;
    size_t blocks = reads / size;
    double means[BM_TIMER_READS / BM_TIMER_BLOCK_READS];
    if (blocks > sizeof means / sizeof means[0]) {
        return -1.0;
    }

    for (size_t b = 0; b < blocks; b++) {
        uint64_t ticks = 0;
        for (size_t i = b * size; i < b * size + size - 1; i++) {
            ticks += (uint64_t)llround((double)deltas->values[i] / tick_ns);
        }
        means[b] = (double)ticks / (double)(size - 1);
    }
    qsort(means, blocks, sizeof means[0], compare_doubles);
    double median = blocks % 2 == 1
                        ? means[blocks / 2]
                        : (means[blocks / 2 - 1] + means[blocks / 2]) / 2.0;
    return median * tick_ns;
}

// The value a nonzero difference takes most often, in nanoseconds.
static uint64_t modal_step(const bm_samples *deltas)
{
    enum { LIMIT = 256 };
    size_t counts[LIMIT] = {0};
    for (size_t i = 0; i < deltas->count; i++) {
        if (deltas->values[i] != 0 && deltas->values[i] < LIMIT) {
            counts[deltas->values[i]]++;
        }
    }
    uint64_t mode = 0;
    for (uint64_t v = 1; v < LIMIT; v++) {
        if (counts[v] > counts[mode]) {
            mode = v;
        }
    }
    return mode;
}

static int close_to(double a, double b)
{
    return fabs(a - b) <= 1e-9 * fabs(b);
}

// What the self-test reports, checked against the raw differences it was
// computed from and against what the two clocks are known to do.
static void check_timer_measure(void)
{
    bm_timer_test test;
    CHECK(bm_timer_measure(&test, NULL) == BM_OK);
    CHECK(test.counter_hz > 0);
    CHECK(test.clocks[BM_CLOCK_COUNTER].reads == BM_TIMER_READS);
    CHECK(test.clocks[BM_CLOCK_ABSOLUTE].reads == BM_TIMER_READS);
    CHECK(test.gpu.measured == 0);
    CHECK(bm_timer_measure(NULL, NULL) == BM_ERR_ARG);

    bm_samples deltas[BM_CLOCK_COUNT];
    memset(deltas, 0, sizeof deltas);
    CHECK(bm_timer_measure(&test, deltas) == BM_OK);
    const bm_samples *counter = &deltas[BM_CLOCK_COUNTER];
    const bm_samples *absolute = &deltas[BM_CLOCK_ABSOLUTE];
    const bm_clock_test *counter_test = &test.clocks[BM_CLOCK_COUNTER];
    const bm_clock_test *absolute_test = &test.clocks[BM_CLOCK_ABSOLUTE];
    CHECK(counter->count == BM_TIMER_READS - 1);
    CHECK(absolute->count == BM_TIMER_READS - 1);
    if (counter->count != BM_TIMER_READS - 1 ||
        absolute->count != BM_TIMER_READS - 1) {
        goto done;
    }

    for (int i = 0; i < BM_CLOCK_COUNT; i++) {
        double expected =
            recompute_read_cost(&deltas[i], test.clocks[i].tick_ns);
        CHECK(close_to(test.clocks[i].read_cost_ns, expected));
        if (!close_to(test.clocks[i].read_cost_ns, expected)) {
            fprintf(stderr, "%s read cost %.17g, recomputed %.17g\n",
                    bm_clock_name((bm_clock)i), test.clocks[i].read_cost_ns,
                    expected);
        }
    }

    // Both clocks move on the mach clock's grid, so the counter's usual step
    // is one mach tick, rounded to 41 or 42 ns, whatever its 1 ns count says.
    uint64_t step = modal_step(counter);
    CHECK(fabs((double)step - absolute_test->tick_ns) < 1.0);
    if (!(fabs((double)step - absolute_test->tick_ns) < 1.0)) {
        fprintf(stderr, "counter step %llu ns, mach tick %.3f ns\n",
                (unsigned long long)step, absolute_test->tick_ns);
    }
    CHECK(counter_test->min_delta_ns > 0.0);

    // The mach clock steps by whole ticks, so its smallest difference is one
    // tick and no nonzero sample in nanoseconds can be below it.
    CHECK(absolute_test->min_delta_ns == absolute_test->tick_ns);
    uint64_t sum = 0;
    uint64_t ticks = 0;
    size_t below = 0;
    for (size_t i = 0; i < absolute->count; i++) {
        uint64_t ns = absolute->values[i];
        if (ns != 0 && (double)ns < floor(absolute_test->tick_ns)) {
            below++;
        }
        sum += ns;
        ticks += (uint64_t)llround((double)ns / absolute_test->tick_ns);
    }
    CHECK(below == 0);
    CHECK(fabs((double)sum - (double)ticks * absolute_test->tick_ns) <=
          0.5 * (double)absolute->count);
    if (below != 0) {
        fprintf(stderr, "%zu mach samples below one tick\n", below);
    }

done:
    for (int i = 0; i < BM_CLOCK_COUNT; i++) {
        bm_samples_free(&deltas[i]);
    }
}

static void count_call(void *ctx)
{
    (*(uint32_t *)ctx)++;
}

static void spin_200_microseconds(void *ctx)
{
    (void)ctx;
    uint64_t start = bm_cpu_now_ns();
    while (bm_cpu_now_ns() - start < 200000) {
    }
}

// The three ways a run can end: the sample floor, the duration floor and the
// cap. The warmup iterations run before the first sample and are counted in the
// workload's own tally rather than in the samples.
static void check_run_policy(void)
{
    bm_result result;
    uint32_t calls = 0;
    bm_run_policy policy = {
        .warmup = 7,
        .min_samples = 30,
        .min_duration_ns = 0,
        .max_samples = 1000,
    };

    bm_result_init(&result);
    CHECK(bm_run("test.timer.floor", &policy, count_call, &calls, NULL,
                 &result) == BM_OK);
    CHECK(result.samples.count == 30);
    CHECK(result.summary.n == 30);
    CHECK(calls == 37);
    check_param(&result, "warmup", "7");
    check_param(&result, "min_samples", "30");
    check_param(&result, "min_duration_ns", "0");
    check_param(&result, "max_samples", "1000");
    check_param(&result, "clock", "cntvct_el0");
    CHECK(result.attachment_count == 2);
    CHECK(result.attachments[0].key != NULL &&
          strcmp(result.attachments[0].key, "timer") == 0);
    CHECK(result.attachments[1].key != NULL &&
          strcmp(result.attachments[1].key, "clocks") == 0);
    bm_result_free(&result);

    // The default policy names the cap at 10,000 and 200 ms of work, so a
    // workload that costs almost nothing lands on the cap.
    calls = 0;
    bm_run_policy defaults = bm_run_policy_default();
    CHECK(defaults.warmup == 5);
    CHECK(defaults.min_samples == 30);
    CHECK(defaults.min_duration_ns == 200000000);
    CHECK(defaults.max_samples == 10000);
    CHECK(bm_run("test.timer.cap", &defaults, count_call, &calls, NULL,
                 &result) == BM_OK);
    CHECK(result.samples.count == 10000);
    CHECK(calls == 10005);
    bm_result_free(&result);

    // A workload slower than one sample needs stops on the duration instead.
    bm_run_policy timed = {
        .warmup = 0,
        .min_samples = 1,
        .min_duration_ns = 2000000,
        .max_samples = 1000,
    };
    bm_result_init(&result);
    uint64_t start = bm_cpu_now_ns();
    CHECK(bm_run("test.timer.duration", &timed, spin_200_microseconds, NULL,
                 NULL, &result) == BM_OK);
    uint64_t elapsed = bm_cpu_now_ns() - start;
    CHECK(result.samples.count >= 2);
    CHECK(result.samples.count < 1000);
    CHECK(elapsed >= 2000000);
    bm_result_free(&result);

    // Every way a policy can be wrong is refused before any work runs.
    bm_result_init(&result);
    CHECK(bm_run(NULL, &policy, count_call, &calls, NULL, &result) ==
          BM_ERR_ARG);
    CHECK(bm_run("test.timer.bad", NULL, count_call, &calls, NULL, &result) ==
          BM_ERR_ARG);
    CHECK(bm_run("test.timer.bad", &policy, NULL, &calls, NULL, &result) ==
          BM_ERR_ARG);
    CHECK(bm_run("test.timer.bad", &policy, count_call, &calls, NULL, NULL) ==
          BM_ERR_ARG);
    bm_run_policy empty = {.warmup = 0, .min_samples = 0, .min_duration_ns = 0,
                           .max_samples = 10};
    CHECK(bm_run("test.timer.bad", &empty, count_call, &calls, NULL, &result) ==
          BM_ERR_ARG);
    bm_run_policy inverted = {.warmup = 0, .min_samples = 10,
                              .min_duration_ns = 0, .max_samples = 5};
    CHECK(bm_run("test.timer.bad", &inverted, count_call, &calls, NULL,
                 &result) == BM_ERR_ARG);
    CHECK(result.name == NULL && result.samples.count == 0);
}

// A workload whose samples are known: call n returns base + step * n, and the
// call numbered fail_at returns failure instead.
struct fake_samples {
    uint64_t base;
    uint64_t step;
    uint32_t fail_at;
    bm_status failure;
    uint32_t calls;
};

static bm_status next_sample(void *ctx, uint64_t *ns)
{
    struct fake_samples *fake = ctx;
    fake->calls++;
    if (fake->calls == fake->fail_at) {
        return fake->failure;
    }
    *ns = fake->base + fake->step * fake->calls;
    return BM_OK;
}

static int has_param(const bm_result *result, const char *key)
{
    for (size_t i = 0; i < result->param_count; i++) {
        if (strcmp(result->params[i].key, key) == 0) {
            return 1;
        }
    }
    return 0;
}

// A workload that returns its own samples runs under the same rule: the floor,
// the duration over the samples it returned, the cap, and the warmup calls
// whose samples are dropped. An error from it ends the run.
static void check_run_samples(void)
{
    bm_result result;
    bm_run_policy floor = {
        .warmup = 3,
        .min_samples = 30,
        .min_duration_ns = 0,
        .max_samples = 1000,
    };
    struct fake_samples fake = {.base = 0, .step = 10};

    bm_result_init(&result);
    CHECK(bm_run_samples("test.timer.samples", &floor, next_sample, &fake, NULL,
                         &result) == BM_OK);
    CHECK(fake.calls == 33);
    CHECK(result.samples.count == 30);
    CHECK(result.summary.n == 30);
    int in_order = result.samples.count == 30;
    for (size_t i = 0; i < result.samples.count; i++) {
        in_order = in_order && result.samples.values[i] == (4 + i) * 10;
    }
    CHECK(in_order);
    CHECK(result.summary.min == 40);
    CHECK(result.summary.max == 330);
    check_param(&result, "warmup", "3");
    check_param(&result, "min_samples", "30");
    check_param(&result, "min_duration_ns", "0");
    check_param(&result, "max_samples", "1000");
    CHECK(!has_param(&result, "clock"));
    CHECK(result.attachment_count == 2);
    CHECK(result.attachments[0].key != NULL &&
          strcmp(result.attachments[0].key, "timer") == 0);
    CHECK(result.attachments[1].key != NULL &&
          strcmp(result.attachments[1].key, "clocks") == 0);
    bm_result_free(&result);

    // 1 ms a sample and 10 ms to cover: the tenth sample ends the run, unless
    // the floor asks for more.
    bm_run_policy timed = {
        .warmup = 0,
        .min_samples = 1,
        .min_duration_ns = 10000000,
        .max_samples = 1000,
    };
    fake = (struct fake_samples){.base = 1000000, .step = 0};
    CHECK(bm_run_samples("test.timer.samples", &timed, next_sample, &fake, NULL,
                         &result) == BM_OK);
    CHECK(result.samples.count == 10);
    CHECK(fake.calls == 10);
    bm_result_free(&result);

    timed.min_samples = 20;
    fake = (struct fake_samples){.base = 1000000, .step = 0};
    CHECK(bm_run_samples("test.timer.samples", &timed, next_sample, &fake, NULL,
                         &result) == BM_OK);
    CHECK(result.samples.count == 20);
    bm_result_free(&result);

    bm_run_policy capped = {
        .warmup = 2,
        .min_samples = 30,
        .min_duration_ns = 1000000000,
        .max_samples = 500,
    };
    fake = (struct fake_samples){.base = 1, .step = 0};
    CHECK(bm_run_samples("test.timer.samples", &capped, next_sample, &fake,
                         NULL, &result) == BM_OK);
    CHECK(result.samples.count == 500);
    CHECK(fake.calls == 502);
    bm_result_free(&result);

    // A failure in a sample or in the warmup stops at that call and fills
    // nothing.
    fake = (struct fake_samples){
        .base = 0, .step = 10, .fail_at = 5, .failure = BM_ERR_GPU};
    CHECK(bm_run_samples("test.timer.samples", &floor, next_sample, &fake, NULL,
                         &result) == BM_ERR_GPU);
    CHECK(fake.calls == 5);
    CHECK(result.name == NULL && result.samples.count == 0 &&
          result.attachment_count == 0);

    fake = (struct fake_samples){
        .base = 0, .step = 10, .fail_at = 1, .failure = BM_ERR_METAL};
    CHECK(bm_run_samples("test.timer.samples", &floor, next_sample, &fake, NULL,
                         &result) == BM_ERR_METAL);
    CHECK(fake.calls == 1);
    CHECK(result.name == NULL && result.samples.count == 0);

    CHECK(bm_run_samples("test.timer.samples", &floor, NULL, &fake, NULL,
                         &result) == BM_ERR_ARG);
}

static size_t read_file(const char *path, char *buffer, size_t capacity)
{
    FILE *file = fopen(path, "r");
    if (file == NULL) {
        return 0;
    }
    size_t used = fread(buffer, 1, capacity - 1, file);
    buffer[used] = '\0';
    fclose(file);
    return used;
}

static void fill_test(bm_timer_test *test, int measured)
{
    memset(test, 0, sizeof *test);
    test->counter_hz = 1000000000;
    test->clocks[BM_CLOCK_COUNTER].tick_ns = 1;
    test->clocks[BM_CLOCK_COUNTER].min_delta_ns = 2;
    test->clocks[BM_CLOCK_COUNTER].read_cost_ns = 3.5;
    test->clocks[BM_CLOCK_COUNTER].reads = 100000;
    test->clocks[BM_CLOCK_ABSOLUTE].tick_ns = 125.0 / 3.0;
    test->clocks[BM_CLOCK_ABSOLUTE].min_delta_ns = 125.0 / 3.0;
    test->clocks[BM_CLOCK_ABSOLUTE].read_cost_ns = 46.25;
    test->clocks[BM_CLOCK_ABSOLUTE].reads = 100000;
    if (measured) {
        test->gpu.measured = 1;
        test->gpu.dispatches = 1000;
        test->gpu.min_delta_ns = 2240;
    }
}

// The object stands alone as the output of a command and sits at any depth as
// the value of a result's timer key, so both placements are written out whole.
static void check_writer(void)
{
    static const char standalone[] =
        "{\n"
        "  \"cntfrq_hz\": 1000000000,\n"
        "  \"clocks\": {\n"
        "    \"cntvct_el0\": {\n"
        "      \"tick_ns\": 1,\n"
        "      \"min_delta_ns\": 2,\n"
        "      \"read_cost_ns\": 3.5,\n"
        "      \"reads\": 100000\n"
        "    },\n"
        "    \"mach_absolute_time\": {\n"
        "      \"tick_ns\": 41.666666666666664,\n"
        "      \"min_delta_ns\": 41.666666666666664,\n"
        "      \"read_cost_ns\": 46.25,\n"
        "      \"reads\": 100000\n"
        "    }\n"
        "  },\n"
        "  \"gpu\": {\n"
        "    \"dispatches\": 1000,\n"
        "    \"min_delta_ns\": 2240\n"
        "  }\n"
        "}";
    static const char nested[] =
        "{\n"
        "  \"timer\": {\n"
        "    \"cntfrq_hz\": 1000000000,\n"
        "    \"clocks\": {\n"
        "      \"cntvct_el0\": {\n"
        "        \"tick_ns\": 1,\n"
        "        \"min_delta_ns\": 2,\n"
        "        \"read_cost_ns\": 3.5,\n"
        "        \"reads\": 100000\n"
        "      },\n"
        "      \"mach_absolute_time\": {\n"
        "        \"tick_ns\": 41.666666666666664,\n"
        "        \"min_delta_ns\": 41.666666666666664,\n"
        "        \"read_cost_ns\": 46.25,\n"
        "        \"reads\": 100000\n"
        "      }\n"
        "    },\n"
        "    \"gpu\": null\n"
        "  }\n"
        "}";

    char path[] = "/tmp/bm-test-timer-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) {
        return;
    }
    close(fd);

    char written[4096];
    bm_timer_test test;
    fill_test(&test, 1);

    FILE *out = fopen(path, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(bm_timer_write_json(out, &test, 2, 0) == BM_OK);
        CHECK(fclose(out) == 0);
    }
    read_file(path, written, sizeof written);
    CHECK(strcmp(written, standalone) == 0);
    if (strcmp(written, standalone) != 0) {
        fprintf(stderr, "standalone object:\n%s\n", written);
    }

    // Twice the indent puts every line twice as far in.
    char doubled[4096];
    size_t used = 0;
    for (const char *c = standalone; *c != '\0' && used + 2 < sizeof doubled;
         c++) {
        doubled[used++] = *c;
        if (*c == ' ' && (c == standalone || c[-1] == ' ' || c[-1] == '\n')) {
            doubled[used++] = ' ';
        }
    }
    doubled[used] = '\0';
    out = fopen(path, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(bm_timer_write_json(out, &test, 4, 0) == BM_OK);
        CHECK(fclose(out) == 0);
    }
    read_file(path, written, sizeof written);
    CHECK(strcmp(written, doubled) == 0);
    if (strcmp(written, doubled) != 0) {
        fprintf(stderr, "object at indent 4:\n%s\n", written);
    }

    fill_test(&test, 0);
    out = fopen(path, "w");
    CHECK(out != NULL);
    if (out != NULL) {
        CHECK(fputs("{\n  \"timer\": ", out) >= 0);
        CHECK(bm_timer_write_json(out, &test, 2, 1) == BM_OK);
        CHECK(fputs("\n}", out) >= 0);
        CHECK(fclose(out) == 0);
    }
    read_file(path, written, sizeof written);
    CHECK(strcmp(written, nested) == 0);
    if (strcmp(written, nested) != 0) {
        fprintf(stderr, "nested object:\n%s\n", written);
    }
    unlink(path);

    CHECK(bm_timer_write_json(NULL, &test, 2, 0) == BM_ERR_ARG);
    CHECK(bm_timer_write_json(stdout, NULL, 2, 0) == BM_ERR_ARG);
    CHECK(bm_timer_write_json(stdout, &test, 2, -1) == BM_ERR_ARG);
}

static void fill_machine(bm_device_info *info)
{
    memset(info, 0, sizeof *info);
    snprintf(info->chip, sizeof info->chip, "Apple M4 Pro");
    snprintf(info->model, sizeof info->model, "Mac16,7");
    info->gpu_gen = 16;
    snprintf(info->gpu_variant, sizeof info->gpu_variant, "S");
    info->gpu_cores = 20;
    info->p_cores = 10;
    info->e_cores = 4;
    info->p_cache.l1i_bytes = 196608;
    info->p_cache.l1d_bytes = 131072;
    info->p_cache.l2_bytes = 16777216;
    info->e_cache.l1i_bytes = 131072;
    info->e_cache.l1d_bytes = 65536;
    info->e_cache.l2_bytes = 4194304;
    info->cache_line_bytes = 128;
    info->page_bytes = 16384;
    info->memory_bytes = 25769803776;
    info->gpu_working_set_bytes = 19069665280;
    snprintf(info->macos_product_version, sizeof info->macos_product_version,
             "27.2");
    snprintf(info->macos_build, sizeof info->macos_build, "26B123");
}

// A result a run fills carries the self-test, so a document written from it says
// which clock took the samples and what that clock resolves.
static void check_document(void)
{
    char path[] = "/tmp/bm-test-timer-doc-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) {
        return;
    }
    close(fd);

    uint32_t calls = 0;
    bm_run_policy policy = {
        .warmup = 1,
        .min_samples = 8,
        .min_duration_ns = 0,
        .max_samples = 8,
    };
    bm_result result;
    bm_result_init(&result);
    CHECK(bm_run("test.timer.document", &policy, count_call, &calls, NULL,
                 &result) == BM_OK);

    bm_device_info machine;
    fill_machine(&machine);
    CHECK(bm_results_write_json_file(path, &machine, &result, 1) == BM_OK);
    bm_result_free(&result);

    static char written[65536];
    CHECK(read_file(path, written, sizeof written) > 0);
    CHECK(strstr(written, "\"timer\": {\n") != NULL);
    CHECK(strstr(written, "\"cntfrq_hz\": ") != NULL);
    CHECK(strstr(written, "\"cntvct_el0\": {\n") != NULL);
    CHECK(strstr(written, "\"mach_absolute_time\": {\n") != NULL);
    CHECK(strstr(written, "\"gpu\": null\n") != NULL);

    char command[512];
    snprintf(command, sizeof command,
             "python3 -m json.tool <'%s' >/dev/null 2>&1", path);
    CHECK(system(command) == 0);

    unlink(path);
}

int main(void)
{
    check_counter_moves_forward();
    check_sleep();
    check_clock_measure();
    check_timer_measure();
    check_run_policy();
    check_run_samples();
    check_writer();
    check_document();

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
