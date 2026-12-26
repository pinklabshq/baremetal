// SPDX-License-Identifier: Apache-2.0
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>

#include "vs.h"

#include <baremetal/results.h>
#include <baremetal/timing.h>

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

// A pair whose sides take a fixed time per call and record the order they ran.
typedef struct fake {
    uint64_t per_call_ns[2];
    // A side's next samples run slow and speed up step by step, as
    // Accelerate's did after our threads ran: with slow = s left, a sample
    // takes (10 + s) / 10 of its time, and s drops by one.
    uint64_t slow[2];
    int order[4096];
    size_t count;
} fake;

static bm_status fake_sample(void *state, int side, uint32_t calls,
                             uint64_t *ns)
{
    fake *f = state;
    if (f->count < sizeof f->order / sizeof f->order[0]) {
        f->order[f->count++] = side;
    }
    *ns = f->per_call_ns[side] * calls * (10 + f->slow[side]) / 10;
    if (f->slow[side] > 0) {
        f->slow[side]--;
    }
    return BM_OK;
}

static void fake_release(void *state)
{
    (void)state;
}

static void test_ratio(void)
{
    CHECK(vs_ratio(2000.0, 1000.0) == 2.0);
    CHECK(vs_ratio(1000.0, 4000.0) == 0.25);
    CHECK(vs_first_side(0) == VS_BASE);
    CHECK(vs_first_side(1) == VS_OURS);
    CHECK(vs_first_side(2) == VS_BASE);
}

static void test_checks(void)
{
    vs_pair pair = {0};
    pair.check_pass[VS_BASE] = 1;
    pair.check_pass[VS_OURS] = 1;
    CHECK(vs_checks_pass(&pair));
    pair.check_pass[VS_OURS] = 0;
    CHECK(!vs_checks_pass(&pair));
    pair.check_pass[VS_OURS] = 1;
    pair.check_pass[VS_BASE] = 0;
    CHECK(!vs_checks_pass(&pair));
}

// Runs a fake pair through bm_run_samples and checks the blocks' order, the
// sample counts and the ratio's direction: base over ours.
static void run_fake(uint64_t base_ns, uint64_t ours_ns, double want_ratio)
{
    fake f = {.per_call_ns = {base_ns, ours_ns}};
    vs_pair pair = {.state = &f,
                    .sample = fake_sample,
                    .release = fake_release,
                    .calls = 2};
    vs_block_policy block = {
        .cold = 0, .block_samples = 4, .warm_ns = 3000, .idle_ns = 0};
    vs_runner runner = {.pair = &pair, .policy = block};
    bm_run_policy policy = {
        .warmup = 5, .min_samples = 20, .min_duration_ns = 0, .max_samples = 20};
    bm_result result;
    bm_result_init(&result);
    bm_status status = bm_run_samples("vs.fake", &policy, vs_runner_sample,
                                      &runner, NULL, &result);
    CHECK(status == BM_OK);
    if (status != BM_OK) {
        bm_samples_free(&runner.base);
        return;
    }
    vs_runner_trim(&runner, policy.warmup, result.samples.count);
    CHECK(result.samples.count == 20);
    CHECK(runner.base.count == result.samples.count);

    // Each block: untimed samples of its side until they cover 3000 ns, then
    // 4 timed ones; turns alternate which side goes first.
    int want[4096];
    size_t wanted = 0;
    for (uint64_t r = 0; r < runner.turns; r++) {
        int first = r % 2 == 0 ? VS_BASE : VS_OURS;
        for (int b = 0; b < 2; b++) {
            int side = b == 0 ? first : 1 - first;
            uint64_t sample_ns = f.per_call_ns[side] * pair.calls;
            uint64_t warm = (3000 + sample_ns - 1) / sample_ns;
            for (uint64_t i = 0; i < warm + 4 && wanted < 4096; i++) {
                want[wanted++] = side;
            }
        }
    }
    CHECK(runner.turns == 7);
    CHECK(f.count == wanted);
    CHECK(memcmp(f.order, want, wanted * sizeof want[0]) == 0);
    CHECK(f.order[0] == VS_BASE);

    bm_summary base;
    CHECK(bm_summary_compute(&runner.base, &base) == BM_OK);
    CHECK(vs_ratio(base.median, result.summary.median) == want_ratio);
    CHECK(runner.calls[VS_BASE] == runner.turns * 4 * pair.calls);
    CHECK(runner.calls[VS_OURS] == runner.turns * 4 * pair.calls);
    bm_samples_free(&runner.base);
    bm_result_free(&result);
}

static void test_runner(void)
{
    run_fake(2000, 1000, 2.0);
    run_fake(1000, 4000, 0.25);
}

// A side that starts each block slow and speeds up, as Accelerate did after
// our threads ran, must reach its timed samples only once its warm-up windows
// agree; a side still speeding up at max_warm_ns stops there and is counted.
static void test_settle(void)
{
    fake f = {.per_call_ns = {1000, 1000}};
    vs_pair pair = {.state = &f,
                    .sample = fake_sample,
                    .release = fake_release,
                    .calls = 1};
    vs_block_policy block = {.cold = 0,
                             .block_samples = 4,
                             .block_ns = 0,
                             .warm_ns = 3000,
                             .stable = 0.02,
                             .min_warm_ns = 0,
                             .max_warm_ns = 1000000,
                             .idle_ns = 0};
    vs_runner runner = {.pair = &pair, .policy = block};
    for (int t = 0; t < 4; t++) {
        f.slow[VS_BASE] = 10;
        f.slow[VS_OURS] = 10;
        uint64_t ns = 0;
        for (int i = 0; i < 4; i++) {
            CHECK(vs_runner_sample(&runner, &ns) == BM_OK);
            CHECK(ns == 1000);
        }
    }
    CHECK(runner.base.count == 16);
    for (size_t i = 0; i < runner.base.count; i++) {
        CHECK(runner.base.values[i] == 1000);
    }
    CHECK(runner.unsettled[VS_BASE] == 0 && runner.unsettled[VS_OURS] == 0);
    bm_samples_free(&runner.base);

    // Without the agreement rule, one window would end the warm-up while
    // the ramp still runs.
    fake once = {.per_call_ns = {1000, 1000}, .slow = {10, 10}};
    pair.state = &once;
    block.stable = 0.0;
    vs_runner early = {.pair = &pair, .policy = block};
    uint64_t ns = 0;
    CHECK(vs_runner_sample(&early, &ns) == BM_OK);
    CHECK(early.base.count == 4 && early.base.values[0] > 1000);
    bm_samples_free(&early.base);

    fake never = {.per_call_ns = {1000, 1000}, .slow = {1000, 0}};
    pair.state = &never;
    block.stable = 1e-6;
    vs_runner capped = {.pair = &pair, .policy = block};
    CHECK(vs_runner_sample(&capped, &ns) == BM_OK);
    CHECK(capped.unsettled[VS_BASE] == 1 && capped.unsettled[VS_OURS] == 0);
    CHECK(capped.warm_ns[VS_BASE] >= block.max_warm_ns);
    bm_samples_free(&capped.base);
}

// One printed result's fields.
static double field(const char *line, const char *key)
{
    const char *at = strstr(line, key);
    return at != NULL ? strtod(at + strlen(key), NULL) : -1.0;
}

// The base a line names must be the fastest of its trials, and the ratio it
// prints must be the base's time over ours from the same line. Returns 1 when
// the trials differ, so the check could tell the fastest from the slowest.
static int check_line(const char *line)
{
    double base = field(line, " base_ns=");
    double ours = field(line, " ours_ns=");
    double ratio = field(line, " ratio=");
    CHECK(base > 0 && ours > 0 && ratio > 0);
    // The times print to 0.1 ns and the ratio to 4 decimals, so each can be
    // off by half its last digit.
    if (base > 0.05 && ours > 0.05 && strstr(line, "mode=hot") != NULL) {
        CHECK(ratio >= (base - 0.05) / (ours + 0.05) - 0.00006 &&
              ratio <= (base + 0.05) / (ours - 0.05) + 0.00006);
    }
    const char *call = strstr(line, " base=\"");
    const char *trials = strstr(line, " trials=\"");
    if (call == NULL || trials == NULL) {
        return 0;
    }
    char name[64] = "";
    sscanf(call + 7, "%63[^\"]", name);
    char list[256] = "";
    sscanf(trials + 9, "%255[^\"]", list);
    double chosen = -1.0;
    double fastest = 1e300;
    double slowest = 0.0;
    char *save = NULL;
    for (char *item = strtok_r(list, " ", &save); item != NULL;
         item = strtok_r(NULL, " ", &save)) {
        char *eq = strrchr(item, '=');
        if (eq == NULL) {
            continue;
        }
        *eq = '\0';
        double ns = strtod(eq + 1, NULL);
        fastest = ns < fastest ? ns : fastest;
        slowest = ns > slowest ? ns : slowest;
        if (strcmp(item, name) == 0) {
            chosen = ns;
        }
    }
    CHECK(chosen >= 0.0 && chosen == fastest);
    return slowest > fastest;
}

// A mistyped bm vs exits 2 and prints the synopsis, not the full help, to
// stderr.
static void test_usage_error(void)
{
    static const char *const args[] = {"--bogus", "--reps", ""};
    for (size_t a = 0; a < sizeof args / sizeof args[0]; a++) {
        char command[256];
        snprintf(command, sizeof command, BM_BINARY " vs %s 2>&1 >/dev/null",
                 args[a]);
        FILE *pipe = popen(command, "r");
        if (pipe == NULL) {
            CHECK(!"popen failed");
            return;
        }
        char text[2048];
        size_t n = fread(text, 1, sizeof text - 1, pipe);
        text[n] = '\0';
        int status = pclose(pipe);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 2);
        CHECK(n < 1024);
        CHECK(strstr(text, "bm vs --help") != NULL);
    }
}

// bm vs at one small size per case, hot and cold: every case prints two lines,
// every line passed both checks, and the table closes the run.
static void test_cli(void)
{
    char line[4096];
    int cases = 0;
    FILE *pipe = popen(BM_BINARY " vs list", "r");
    if (pipe != NULL) {
        while (fgets(line, sizeof line, pipe) != NULL) {
            cases++;
        }
        CHECK(pclose(pipe) == 0);
    }
    pipe = popen(BM_BINARY " vs all --quick --reps 3 --cold --smoke", "r");
    if (pipe == NULL) {
        CHECK(!"popen failed");
        return;
    }
    int results = 0;
    int passed = 0;
    int cold = 0;
    int table = 0;
    int distinct = 0;
    while (fgets(line, sizeof line, pipe) != NULL) {
        if (strncmp(line, "vs.", 3) == 0) {
            results++;
            passed += strstr(line, " check=pass ") != NULL;
            cold += strstr(line, " mode=cold ") != NULL;
            distinct += check_line(line);
        }
        table += strncmp(line, "case ", 5) == 0;
    }
    CHECK(pclose(pipe) == 0);
    CHECK(cases >= 7 && results == 2 * cases && cold == cases);
    CHECK(passed == results);
    CHECK(table == 1);
    CHECK(distinct > 0);

    // A wrong output on either side fails its line and the run.
    const char *sides[] = {"ours", "base"};
    for (int s = 0; s < 2; s++) {
        char command[256];
        snprintf(command, sizeof command,
                 BM_BINARY " vs vadd sdot saxpy sgemm.skinny --quick --reps 3 "
                           "--smoke --corrupt %s 2>/dev/null",
                 sides[s]);
        pipe = popen(command, "r");
        if (pipe == NULL) {
            CHECK(!"popen failed");
            return;
        }
        int lines = 0;
        int failed = 0;
        while (fgets(line, sizeof line, pipe) != NULL) {
            if (strncmp(line, "vs.", 3) == 0) {
                lines++;
                failed += strstr(line, " check=FAIL ") != NULL;
            }
        }
        int status = pclose(pipe);
        CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 1);
        CHECK(lines == 4 && failed == 4);
    }

    // A streaming case is one more row of the same kind: Accelerate's fastest
    // call is still the base, ours is the streaming kernel, and the line's
    // ratio is still the base's time over ours.
    pipe = popen(BM_BINARY " vs sme.vadd sme.sdot sme.saxpy sme.sgemm.skinny "
                           "--quick --reps 3 --smoke 2>/dev/null",
                 "r");
    if (pipe == NULL) {
        CHECK(!("popen failed"));
        return;
    }
    int sme = 0;
    int sme_passed = 0;
    int sme_apple = 0;
    int sme_ratio = 0;
    while (fgets(line, sizeof line, pipe) != NULL) {
        if (strncmp(line, "vs.sme.", 7) == 0) {
            sme++;
            sme_passed += strstr(line, " check=pass ") != NULL;
            sme_apple += strstr(line, "base=\"cblas_") != NULL ||
                         strstr(line, "base=\"vDSP_") != NULL ||
                         strstr(line, "base=\"catlas_") != NULL;
            sme_ratio += check_line(line);
        }
    }
    CHECK(pclose(pipe) == 0);
    CHECK(sme == 4 && sme_passed == 4 && sme_apple == 4);
    CHECK(sme_ratio > 0);
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        test_cli();
    } else {
        test_ratio();
        test_checks();
        test_runner();
        test_settle();
        test_usage_error();
    }
    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
