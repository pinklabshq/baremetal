// SPDX-License-Identifier: Apache-2.0
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/baremetal.h>
#include <baremetal/clocks.h>
#include <baremetal/cpu_cache.h>
#include <baremetal/sme.h>
#include <baremetal/timing.h>

#include "sme_peak.h"

const char cmd_cpu_summary[] =
    "measure the CPU cores, their caches and the matrix engine";

static const char cache_summary[] =
    "map cache levels and memory latency with a pointer chase";

static const char peak_summary[] =
    "the matrix engine's ceilings: outer products, streaming vector and ZA "
    "arithmetic, streaming loads, on 1 to 10 threads";

static int cmd_cache(int argc, char **argv);
static int cmd_sme_peak(int argc, char **argv);
static int cmd_sme_loop(int argc, char **argv);

struct cpu_command {
    const char *name;
    const char *summary;
    int (*run)(int argc, char **argv);
};

static const char loop_summary[] =
    "the square product's inner loop over packed panels, a variant a row";

static const struct cpu_command cpu_commands[] = {
    {"cache", cache_summary, cmd_cache},
    {"sme-peak", peak_summary, cmd_sme_peak},
    {"sme-loop", loop_summary, cmd_sme_loop},
};

#define CPU_COMMAND_COUNT (sizeof cpu_commands / sizeof cpu_commands[0])

static void cpu_usage(FILE *out)
{
    fprintf(out, "usage: bm cpu <subcommand> [options]\n\n%s\n\nsubcommands:\n",
            cmd_cpu_summary);
    for (size_t i = 0; i < CPU_COMMAND_COUNT; i++) {
        fprintf(out, "  %-12s %s\n", cpu_commands[i].name,
                cpu_commands[i].summary);
    }
}

static void cache_usage(FILE *out)
{
    fprintf(out,
            "usage: bm cpu cache [--core p|e] "
            "[--pattern random|sequential|page-local]\n"
            "                    [--seed <n>] [--max-size <bytes>] "
            "[--json-out <file>]\n\n"
            "%s.\n\n"
            "Builds a chain of %u-byte slots at 4 sizes per doubling from\n"
            "4 KiB to --max-size, and times %u dependent loads per sample,\n"
            "%u samples per size, on one thread. Prints one line per size\n"
            "and then the levels the latency steps through:\n"
            "  cpu.chase.<core> l1_ns=<n> l2_ns=<n> slc_ns=<n> dram_ns=<n> "
            "last_ns=<n>\n"
            "  steps=<sizes> levels=<n> open=<ratios> tail=level|climbing\n"
            "  clocked=<n>/<n> clock_refused=<n> ...\n"
            "A level is a run of sizes at one latency; a step is the first\n"
            "size that, with the %u sizes after it, exceeds %g times the\n"
            "median of the level's sizes so far, so one or two slow sizes\n"
            "stay in their level. A level opens at a size when each of the\n"
            "next %u sizes is within %g times of it, up or down, bounds\n"
            "included, so none of the last %u sizes of a curve opens one.\n"
            "open= gives each level's largest such ratio. Where each size's\n"
            "clock is known (clocked=), a step must also hold in cycles, so a\n"
            "clock change alone is no step; clock_refused= counts sizes\n"
            "where the nanoseconds stepped and the cycles did not. A level's\n"
            "latency is the median of its sizes within %g times of the\n"
            "median of all its sizes, up or down.\n"
            "steps= lists the last size of each level, the one before its\n"
            "step. The first level is l1, l2 and slc follow it, and any more\n"
            "are level4 and on. When the curve ends inside its last level\n"
            "(tail=level), that level is dram if the sweep reached 1 GiB and\n"
            "last if --max-size cut it short, since it may be a cache. A\n"
            "curve that ends climbing has neither (tail=climbing).\n\n"
            "Before each size the line's warm_ghz= reads the core's clock\n"
            "from a chain of dependent adds; a P sweep spins until that is\n"
            "within 3%% of the fastest state, for at most 1 s before the\n"
            "first size and 0.1 s before each later one. It is read before\n"
            "the size, so a clock change during the size is not seen. A\n"
            "reading below the cluster's lowest state means the thread lost\n"
            "its core: it is taken again up to %u times, then reads none.\n\n"
            "The buffer is wired with mlock, or as much of it as mlock\n"
            "allows (locked=). A size whose page faults and reclaims, at %u ns\n"
            "each, add up to more than %g%% of its samples' time, or number\n"
            "more than one per %u loads, may have timed the system paging,\n"
            "not the memory: its line says valid=false, it is left out of\n"
            "the levels, and paged= counts such sizes.\n\n"
            "  --core <c>         p (the default), a USER_INTERACTIVE thread,\n"
            "                     or e, a BACKGROUND thread. macOS steers by\n"
            "                     quality of service and pins nothing, so the\n"
            "                     line also gives each cluster's busy share\n"
            "  --pattern <p>      random (the default), sequential, which the\n"
            "                     prefetcher hides, or page-local, random lines\n"
            "                     inside each 16 KiB page with the pages in\n"
            "                     order\n"
            "  --seed <n>         seed of the random order (1)\n"
            "  --max-size <bytes> largest buffer, a byte count or a number\n"
            "                     with KiB, MiB or GiB (1GiB); refused past\n"
            "                     physical memory\n"
            "  --json-out <file>  also write a results document to <file>\n\n"
            "An E sweep also marks the process darwin background, as\n"
            "taskpolicy -b does, because a background thread alone can still\n"
            "run on a P core; that keeps the E cluster near its lowest clock.\n"
            "placement= says ok when the other kind of core was busy for less\n"
            "than half the sweep, wrong when the kind asked for was, and\n"
            "unknown otherwise.\n\n"
            "A P sweep to 1 GiB takes about 70 to 85 s and an E sweep about\n"
            "205 to 263 s.\n"
            "Exits 0; 1 when a chain does not visit every slot, placement is\n"
            "wrong, or the measurement fails; or 2 for a usage error, a size\n"
            "past physical memory included.\n",
            cache_summary, BM_CHASE_SLOT_BYTES, BM_CHASE_LOADS,
            BM_CHASE_SAMPLES, BM_CACHE_PERSIST - 1, BM_CACHE_STEP_RATIO,
            BM_CACHE_SETTLE_SIZES - 1, BM_CACHE_SETTLE_RATIO,
            BM_CACHE_SETTLE_SIZES - 1, BM_CACHE_SETTLE_RATIO,
            BM_CHASE_WARM_RETAKES, BM_CHASE_FAULT_NS, BM_CHASE_FAULT_SHARE * 100,
            BM_CHASE_LOADS_PER_FAULT);
}

static void peak_usage(FILE *out)
{
    fprintf(out,
            "usage: bm cpu sme-peak [--quick]\n\n"
            "%s.\n\n"
            "Each row is the median of three runs: the threads start together "
            "at the\nhighest QoS, run for about 200 ms, and the rate counts "
            "from the first one's\nstart to the last one's end. The line ends "
            "with each CPU cluster's dominant\nstate over the three runs. A "
            "row of 4 to 10 threads runs fixed work and\ntimes to the last "
            "finisher, so it undercounts when threads share an engine.\n\n"
            "  --quick            a fiftieth of the work per row\n",
            peak_summary);
}

static void loop_usage(FILE *out)
{
    fprintf(out,
            "usage: bm cpu sme-loop [--steps <n>] [--quick]\n\n"
            "%s.\n\n"
            "Each row is one variant of the four-outer-product loop a k step of "
            "the square\nproduct runs, over two packed panels of 32 floats a "
            "step and nothing else: no\ncopy of A, no pack of B, no move of C. "
            "Every row is the best of three blocks\nof calls, against the same "
            "run's loop with no load in it, which is the engine's\nown rate, so "
            "a row at 1.000x leaves the loop no headroom. The panels are read "
            "as\none L1's worth of k steps and as one past it, since a product "
            "reads its panel of B\nfrom outside the cache its copy filled.\n\n"
            "  --steps <n>        k steps the wider pass runs, to 24 (4080)\n"
            "  --quick            a twentieth of the calls per block\n\n"
            "Exits 0; 1 when this CPU has no SME2 or the allocation fails, and "
            "2 for a\nusage error.\n",
            loop_summary);
}

static int is_help(const char *arg)
{
    return strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0;
}

// A byte count, plain or followed by KiB, MiB or GiB.
static int parse_bytes(const char *text, uint64_t *value)
{
    char *end = NULL;
    errno = 0;
    if (text[0] < '0' || text[0] > '9') {
        return 0;
    }
    unsigned long long count = strtoull(text, &end, 10);
    if (end == text || errno != 0) {
        return 0;
    }
    unsigned shift = 0;
    if (strcmp(end, "KiB") == 0) {
        shift = 10;
    } else if (strcmp(end, "MiB") == 0) {
        shift = 20;
    } else if (strcmp(end, "GiB") == 0) {
        shift = 30;
    } else if (*end != '\0') {
        return 0;
    }
    if (count > (UINT64_MAX >> shift)) {
        return 0;
    }
    *value = (uint64_t)count << shift;
    return 1;
}

static int parse_u64(const char *text, uint64_t *value)
{
    char *end = NULL;
    errno = 0;
    if (text[0] < '0' || text[0] > '9') {
        return 0;
    }
    unsigned long long parsed = strtoull(text, &end, 10);
    if (*end != '\0' || errno != 0) {
        return 0;
    }
    *value = parsed;
    return 1;
}

// bytes with the largest binary prefix it reaches, to four significant
// digits: 128KiB, 16MiB, 13.16MiB.
static void format_bytes(char *text, size_t size, uint64_t bytes)
{
    static const char *const prefixes[] = {"B", "KiB", "MiB", "GiB"};
    double value = (double)bytes;
    size_t prefix = 0;
    while (prefix + 1 < sizeof prefixes / sizeof prefixes[0] &&
           value >= 1024.0) {
        value /= 1024.0;
        prefix++;
    }
    snprintf(text, size, "%.4g%s", value, prefixes[prefix]);
}

static const char *param(const bm_result *result, const char *key)
{
    for (size_t i = 0; i < result->param_count; i++) {
        if (strcmp(result->params[i].key, key) == 0) {
            return result->params[i].value;
        }
    }
    return "";
}

static void print_size(const bm_result *result, void *ctx)
{
    (void)ctx;
    printf("%s latency_ns=%.3f ghz=%s warm_ghz=%s cycle_len=%s slots=%s "
           "sink=%s drift=%s "
           "min_region_ticks=%.1f page_faults=%s page_reclaims=%s "
           "fault_share=%.2g locked=%s valid=%s\n",
           result->name, strtod(param(result, "latency_ns"), NULL),
           param(result, "ghz"), param(result, "warm_ghz"),
           param(result, "cycle_len"),
           param(result, "slots"), param(result, "sink"),
           param(result, "drift"),
           strtod(param(result, "min_region_ticks"), NULL),
           param(result, "page_faults"), param(result, "page_reclaims"),
           strtod(param(result, "fault_share"), NULL), param(result, "locked"),
           param(result, "valid"));
    fflush(stdout);
}

// The line the command ends with. The five named levels always appear, as
// none when the sweep found no level of that name, and steps lists every step.
static void print_sweep(const bm_chase_sweep *sweep)
{
    static const char *const named[] = {"l1", "l2", "slc", "dram", "last"};
    printf("%s", sweep->name);
    for (size_t n = 0; n < sizeof named / sizeof named[0]; n++) {
        const bm_cache_level *found = NULL;
        for (size_t l = 0; l < sweep->level_count; l++) {
            if (strcmp(sweep->levels[l].name, named[n]) == 0) {
                found = &sweep->levels[l];
            }
        }
        if (found != NULL) {
            printf(" %s_ns=%.2f", named[n], found->plateau_ns);
        } else {
            printf(" %s_ns=none", named[n]);
        }
    }
    printf(" steps=");
    size_t steps = 0;
    for (size_t l = 0; l < sweep->level_count; l++) {
        if (sweep->levels[l].step_bytes == 0) {
            continue;
        }
        char text[32];
        format_bytes(text, sizeof text, sweep->levels[l].step_bytes);
        printf("%s%s", steps++ == 0 ? "" : ",", text);
    }
    if (steps == 0) {
        printf("none");
    }
    printf(" levels=%zu open=", sweep->level_count);
    for (size_t l = 0; l < sweep->level_count; l++) {
        printf("%s%.3f", l == 0 ? "" : ",", sweep->levels[l].open_ratio);
    }
    if (sweep->level_count == 0) {
        printf("none");
    }
    size_t valid = 0;
    size_t clocked = 0;
    for (size_t k = 0; k < sweep->count; k++) {
        valid += sweep->valid[k];
        clocked += sweep->valid[k] && sweep->ghz[k] > 0.0;
    }
    printf(" tail=%s clocked=%zu/%zu clock_refused=%zu busy=",
           bm_cache_tail_name(sweep->curve.tail), clocked, valid,
           sweep->curve.clock_refused);
    for (size_t c = 0; c < sweep->cluster_count; c++) {
        printf("%s%s:%.3f", c == 0 ? "" : ",", sweep->clusters[c].name,
               sweep->clusters[c].busy);
    }
    if (sweep->cluster_count == 0) {
        printf("none");
    }
    size_t paged = 0;
    for (size_t k = 0; k < sweep->count; k++) {
        paged += !sweep->valid[k];
    }
    char locked[32];
    format_bytes(locked, sizeof locked, sweep->locked_bytes);
    printf(" placement=%s paged=%zu locked=%s wall_s=%.1f\n",
           bm_chase_placement_name(sweep->placement), paged, locked,
           (double)sweep->wall_ns / 1e9);
}

static int write_document(const char *path, const bm_chase_sweep *sweep)
{
    bm_device_info machine;
    bm_status status = bm_device_info_read(&machine);
    if (status != BM_OK) {
        fprintf(stderr, "bm: cpu cache: cannot read device information: %s\n",
                bm_status_str(status));
        return EXIT_FAILURE;
    }
    status = bm_results_write_json_file(path, &machine, sweep->results,
                                        sweep->count);
    if (status == BM_ERR_WRITE) {
        int error = errno;
        fprintf(stderr, "bm: cpu cache: cannot write '%s': %s\n", path,
                strerror(error));
        return EXIT_FAILURE;
    }
    if (status != BM_OK) {
        fprintf(stderr, "bm: cpu cache: cannot write '%s': %s\n", path,
                bm_status_str(status));
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

static int cmd_cache(int argc, char **argv)
{
    bm_chase_options options = bm_chase_options_default();
    const char *json_path = NULL;
    const char *max_text = NULL;

    for (int i = 0; i < argc; i += 2) {
        if (is_help(argv[i])) {
            cache_usage(stdout);
            return EXIT_SUCCESS;
        }
        const char *option = argv[i];
        const char *value = i + 1 < argc ? argv[i + 1] : NULL;
        int ok = value != NULL;
        if (strcmp(option, "--core") == 0) {
            if (ok && strcmp(value, "p") == 0) {
                options.core = BM_CHASE_CORE_P;
            } else if (ok && strcmp(value, "e") == 0) {
                options.core = BM_CHASE_CORE_E;
            } else {
                ok = 0;
            }
        } else if (strcmp(option, "--pattern") == 0) {
            ok = 0;
            for (int p = 0; value != NULL && p < BM_CHASE_PATTERN_COUNT; p++) {
                if (strcmp(value, bm_chase_pattern_name(p)) == 0) {
                    options.pattern = (bm_chase_pattern)p;
                    ok = 1;
                }
            }
        } else if (strcmp(option, "--seed") == 0) {
            ok = ok && parse_u64(value, &options.seed);
        } else if (strcmp(option, "--max-size") == 0) {
            ok = ok && parse_bytes(value, &options.max_bytes) &&
                 options.max_bytes >= BM_CHASE_MIN_BYTES;
            max_text = value;
        } else if (strcmp(option, "--json-out") == 0) {
            json_path = value;
        } else {
            fprintf(stderr, "bm: cpu cache: unknown option '%s'\n", option);
            cache_usage(stderr);
            return 2;
        }
        if (!ok) {
            fprintf(stderr, "bm: cpu cache: bad value for %s\n", option);
            cache_usage(stderr);
            return 2;
        }
    }

    if (bm_chase_options_check(&options) == BM_ERR_RANGE) {
        uint64_t memory = 0;
        size_t length = sizeof memory;
        sysctlbyname("hw.memsize", &memory, &length, NULL, 0);
        fprintf(stderr,
                "bm: cpu cache: --max-size %s is past this machine's %.4g GiB "
                "of physical memory (%" PRIu64 " bytes)\n",
                max_text, (double)memory / (1u << 30), memory);
        return 2;
    }

    options.progress = print_size;
    bm_chase_sweep sweep;
    bm_status status = bm_cpu_chase_measure(&options, &sweep);
    if (status != BM_OK) {
        fprintf(stderr, "bm: cpu cache: cannot measure: %s\n",
                bm_status_str(status));
        return status == BM_ERR_ARG ? 2 : EXIT_FAILURE;
    }
    print_sweep(&sweep);

    int code = EXIT_SUCCESS;
    for (size_t k = 0; k < sweep.count; k++) {
        const bm_result *result = &sweep.results[k];
        if (strcmp(param(result, "cycle_len"), param(result, "slots")) != 0) {
            fprintf(stderr, "bm: cpu cache: %s: the chain visits %s of %s "
                            "slots\n",
                    result->name, param(result, "cycle_len"),
                    param(result, "slots"));
            code = EXIT_FAILURE;
        }
    }
    const char *asked = options.core == BM_CHASE_CORE_P ? "P" : "E";
    if (sweep.placement == BM_CHASE_PLACEMENT_WRONG) {
        fprintf(stderr,
                "bm: cpu cache: the %s cores were busy for at most %.3f of the "
                "sweep, so it ran mostly on the other kind\n",
                asked, sweep.requested_busy_max);
        code = EXIT_FAILURE;
    } else if (sweep.placement == BM_CHASE_PLACEMENT_UNKNOWN) {
        fprintf(stderr,
                "bm: cpu cache: placement unknown: the %s cores were busy for "
                "%.3f to %.3f of the sweep and the others for %.3f to %.3f\n",
                asked, sweep.requested_busy, sweep.requested_busy_max,
                sweep.other_busy, sweep.other_busy_max);
    }
    if (fflush(stdout) != 0 || ferror(stdout)) {
        int error = errno;
        fprintf(stderr, "bm: write error: %s\n", strerror(error));
        code = EXIT_FAILURE;
    }
    if (json_path != NULL && write_document(json_path, &sweep) != 0) {
        code = EXIT_FAILURE;
    }
    bm_chase_sweep_free(&sweep);
    return code;
}

// Each thread of a peak row runs for about this long, so the clock has ramped
// and a start skew between threads is small against the run.
#define PEAK_RUN_NS 200000000.0
#define PEAK_REPEATS 3
#define LOAD_DRAM_BYTES (128u << 20)

typedef struct peak_thread {
    pthread_t thread;
    bm_sme_peak_kind kind;
    uint32_t tiles;
    uint64_t iters;
    const float *buf;
    size_t bytes;
    uint32_t passes;
    volatile uint32_t *go;
    uint64_t start_ns;
    uint64_t end_ns;
    uint64_t work;
    float sink;
} peak_thread;

static void *peak_main(void *arg)
{
    peak_thread *t = arg;
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    while (*t->go == 0) {
    }
    t->start_ns = bm_cpu_now_ns();
    if (t->buf != NULL) {
        t->work = bm_sme_peak_load(t->buf, t->bytes, t->passes, &t->sink);
    } else {
        t->work = bm_sme_peak_run(t->kind, t->tiles, t->iters, &t->sink);
    }
    t->end_ns = bm_cpu_now_ns();
    return NULL;
}

// Runs one peak row on threads threads at once and returns the total work per
// second, from the first thread's start to the last one's end.
static double peak_once(uint32_t threads, peak_thread *proto)
{
    peak_thread t[BM_SME_MAX_THREADS];
    volatile uint32_t go = 0;
    for (uint32_t i = 0; i < threads; i++) {
        t[i] = *proto;
        t[i].go = &go;
        if (proto->buf != NULL) {
            t[i].buf = proto->buf + (size_t)i * (proto->bytes / sizeof(float));
        }
        pthread_create(&t[i].thread, NULL, peak_main, &t[i]);
    }
    bm_cpu_now_ns();
    go = 1;
    uint64_t first = UINT64_MAX, last = 0, work = 0;
    for (uint32_t i = 0; i < threads; i++) {
        pthread_join(t[i].thread, NULL);
        first = t[i].start_ns < first ? t[i].start_ns : first;
        last = t[i].end_ns > last ? t[i].end_ns : last;
        work += t[i].work;
    }
    return last > first ? (double)work / ((double)(last - first) * 1e-9) : 0.0;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

// The dominant state of each CPU cluster over a snapshot, as name:state:pct.
static void print_states(const bm_clock_snapshot *s)
{
    if (!s->has_cpu_residency) {
        printf(" -");
        return;
    }
    for (size_t c = 0; c < s->cpu_cluster_count; c++) {
        const bm_cpu_cluster *cl = &s->cpu_clusters[c];
        uint64_t total = 0, best = 0;
        size_t at = 0;
        for (size_t i = 0; i < cl->state_count; i++) {
            total += cl->states[i].residency_ns;
            if (cl->states[i].residency_ns > best) {
                best = cl->states[i].residency_ns;
                at = i;
            }
        }
        if (total > 0) {
            printf(" %s:%s:%.0f%%", cl->name, cl->states[at].name,
                   100.0 * (double)best / (double)total);
        }
    }
}

// Times one row PEAK_REPEATS times and prints the median rate, its range and
// the clusters' states over the repeats.
static void peak_row(const char *name, uint32_t threads, peak_thread *proto,
                     double ops_per_work, const char *rate_name)
{
    double rate[PEAK_REPEATS];
    bm_clocks_mark mark;
    const int have_mark = bm_clocks_begin(&mark) == BM_OK;
    for (int r = 0; r < PEAK_REPEATS; r++) {
        rate[r] = peak_once(threads, proto) * ops_per_work;
    }
    bm_clock_snapshot snap;
    memset(&snap, 0, sizeof snap);
    if (have_mark && bm_clocks_end(&mark, &snap) != BM_OK) {
        memset(&snap, 0, sizeof snap);
    }
    qsort(rate, PEAK_REPEATS, sizeof rate[0], cmp_double);
    printf("%-18s %7u %12.1f %12.1f %12.1f %-6s", name, threads,
           rate[PEAK_REPEATS / 2] * 1e-9, rate[0] * 1e-9,
           rate[PEAK_REPEATS - 1] * 1e-9, rate_name);
    print_states(&snap);
    printf("\n");
    fflush(stdout);
}

static uint64_t iters_for(bm_sme_peak_kind kind, uint32_t tiles, double scale)
{
    // About 1 ns per iteration of eight instructions is the order of a
    // first guess; a quick calibration run replaces it.
    float sink;
    const uint64_t trial = 200000;
    const uint64_t t0 = bm_cpu_now_ns();
    bm_sme_peak_run(kind, tiles, trial, &sink);
    const uint64_t t1 = bm_cpu_now_ns();
    const double per = (double)(t1 - t0) / (double)trial;
    const double want = PEAK_RUN_NS * scale / (per > 0.01 ? per : 0.01);
    return want < 1000.0 ? 1000 : (uint64_t)want;
}

static double enter_ns(void (*fn)(void), uint32_t calls)
{
    double best = 1e30;
    for (int r = 0; r < 5; r++) {
        const uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t i = 0; i < calls; i++) {
            fn();
        }
        const uint64_t t1 = bm_cpu_now_ns();
        const double ns = (double)(t1 - t0) / calls;
        best = ns < best ? ns : best;
    }
    return best;
}

__attribute__((noinline)) static void plain_call(void)
{
    __asm__ volatile("" ::: "memory");
}

// The k steps a call runs, two footings. 2040 k steps of 32 floats is 255 KiB
// a panel and 4080 510 KiB: both past the cache nearest the core and inside a
// cluster's L2, which is where a product's panel of B is read from once the
// copy has filled it. A shorter pass would measure the entry into streaming
// mode as much as the loop.
#define LOOP_STEPS 4080u
#define LOOP_STEPS_SMALL 2040u
#define LOOP_BLOCKS 2000u
#define LOOP_WARM_NS 50000000u

// One variant at one footing: the best of three blocks of calls, in ns per
// outer product, the count taken from what bm_sme_loop_run reports it did.
static double loop_row(bm_sme_loop_kind kind, const float *ap, const float *bp,
                       uint32_t steps, uint32_t blocks)
{
    float sink = 0.0f;
    const double outer =
        (double)bm_sme_loop_run(kind, ap, bp, steps, &sink) / 256.0;
    double low = 0.0;
    for (uint32_t r = 0; r < PEAK_REPEATS; r++) {
        const uint64_t start = bm_cpu_now_ns();
        for (uint32_t b = 0; b < blocks; b++) {
            bm_sme_loop_run(kind, ap, bp, steps, &sink);
        }
        const double took = (double)(bm_cpu_now_ns() - start);
        if (low == 0.0 || took < low) {
            low = took;
        }
    }
    return low / (double)blocks / outer;
}

static int cmd_sme_loop(int argc, char **argv)
{
    static const struct {
        const char *name;
        bm_sme_loop_kind kind;
    } rows[] = {
        {"peak", BM_SME_LOOP_PEAK},     {"pair", BM_SME_LOOP_PAIR},
        {"turns2", BM_SME_LOOP_TURNS2}, {"x2", BM_SME_LOOP_X2},
        {"turns3", BM_SME_LOOP_TURNS3}, {"turns4", BM_SME_LOOP_TURNS4},
        {"wide1x4", BM_SME_LOOP_WIDE},  {"stage3", BM_SME_LOOP_STAGE},
    };
    const size_t count = sizeof rows / sizeof rows[0];
    uint32_t steps = LOOP_STEPS;
    uint32_t blocks = LOOP_BLOCKS;
    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            loop_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(argv[i], "--quick") == 0) {
            blocks = LOOP_BLOCKS / 20u;
            continue;
        }
        if (strcmp(argv[i], "--steps") == 0 && i + 1 < argc) {
            const long n = strtol(argv[++i], NULL, 10);
            if (n <= 0 || n > 1 << 20) {
                fprintf(stderr, "bm: cpu sme-loop: bad step count '%s'\n",
                        argv[i]);
                return 2;
            }
            steps = (uint32_t)n;
            continue;
        }
        fprintf(stderr, "bm: cpu sme-loop: unknown option '%s'\n", argv[i]);
        loop_usage(stderr);
        return 2;
    }
    if (!bm_sme_present()) {
        fprintf(stderr, "bm: cpu sme-loop: this CPU has no SME2\n");
        return 1;
    }
    steps -= steps % 24u;
    if (steps < 24u) {
        steps = 24u;
    }
    const size_t floats = (size_t)steps * 96u;
    float *panels = NULL;
    if (posix_memalign((void **)&panels, 4096, 2u * floats * sizeof(float)) !=
        0) {
        fprintf(stderr, "bm: cpu sme-loop: cannot allocate %zu bytes\n",
                2u * floats * sizeof(float));
        return 1;
    }
    for (size_t i = 0; i < 2u * floats; i++) {
        panels[i] = (float)(i % 61) * 0.015625f;
    }
    double load[3];
    if (getloadavg(load, 3) != 3) {
        load[0] = load[1] = load[2] = -1.0;
    }
    printf("streaming vector length %u bytes, load %.2f %.2f %.2f\n",
           bm_sme_vector_bytes(), load[0], load[1], load[2]);
    double outer_ns[sizeof rows / sizeof rows[0]];
    for (unsigned footing = 0; footing < 2; footing++) {
        const uint32_t at = footing == 0 ? LOOP_STEPS_SMALL : steps;
        // The clock ramps over the first milliseconds of a run, so a row
        // measured there reads a rate the run never reaches: spin on this
        // footing for 50 ms first, and measure the load-free row last.
        float sink = 0.0f;
        const uint64_t warm = bm_cpu_now_ns();
        while (bm_cpu_now_ns() - warm < LOOP_WARM_NS) {
            bm_sme_loop_run(BM_SME_LOOP_PEAK, panels, panels + floats, at,
                            &sink);
        }
        for (size_t r = 0; r < count; r++) {
            outer_ns[r] = loop_row(rows[r].kind, panels, panels + floats, at,
                                   blocks);
        }
        outer_ns[0] = loop_row(BM_SME_LOOP_PEAK, panels, panels + floats, at,
                              blocks);
        printf("%u k steps a call, %zu KiB a panel, best of %u blocks\n", at,
               (size_t)at * 32u * sizeof(float) / 1024u, PEAK_REPEATS);
        printf("%-9s %10s %10s %10s\n", "variant", "ns/outer", "GFLOPS",
               "of peak");
        for (size_t r = 0; r < count; r++) {
            printf("%-9s %10.4f %10.1f %10.4f\n", rows[r].name, outer_ns[r],
                   512.0 / outer_ns[r], outer_ns[0] / outer_ns[r]);
        }
    }
    free(panels);
    return EXIT_SUCCESS;
}

static int cmd_sme_peak(int argc, char **argv)
{
    double scale = 1.0;
    for (int i = 0; i < argc; i++) {
        if (is_help(argv[i])) {
            peak_usage(stdout);
            return EXIT_SUCCESS;
        }
        if (strcmp(argv[i], "--quick") == 0) {
            scale = 0.02;
            continue;
        }
        fprintf(stderr, "bm: cpu sme-peak: unknown option '%s'\n", argv[i]);
        peak_usage(stderr);
        return 2;
    }
    if (!bm_sme_present()) {
        fprintf(stderr, "bm: cpu sme-peak: this CPU has no SME2\n");
        return 1;
    }
    double load[3];
    if (getloadavg(load, 3) != 3) {
        load[0] = load[1] = load[2] = -1.0;
    }
    printf("streaming vector length %u bytes, load %.2f %.2f %.2f\n",
           bm_sme_vector_bytes(), load[0], load[1], load[2]);
    printf("%-18s %7s %12s %12s %12s %-6s %s\n", "row", "threads", "median",
           "low", "high", "rate", "dominant CPU states");

    static const struct {
        const char *name;
        bm_sme_peak_kind kind;
        uint32_t tiles;
        uint32_t threads[11];
    } rows[] = {
        {"fmopa.f32.1tile", BM_SME_PEAK_FMOPA_F32, 1, {1}},
        {"fmopa.f32.2tile", BM_SME_PEAK_FMOPA_F32, 2, {1}},
        {"fmopa.f32", BM_SME_PEAK_FMOPA_F32, 4,
         {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}},
        {"fmopa.f16", BM_SME_PEAK_FMOPA_F16, 4, {1, 2, 5, 10}},
        {"fmopa.bf16", BM_SME_PEAK_FMOPA_BF16, 4, {1, 2, 5, 10}},
        {"vfma.f32", BM_SME_PEAK_VFMA, 1, {1, 2, 5, 10}},
        {"zafma.f32", BM_SME_PEAK_ZAFMA, 1, {1, 2, 5, 10}},
    };
    for (size_t r = 0; r < sizeof rows / sizeof rows[0]; r++) {
        peak_thread proto = {.kind = rows[r].kind, .tiles = rows[r].tiles};
        proto.iters = iters_for(rows[r].kind, rows[r].tiles, scale);
        for (size_t t = 0; t < 11 && rows[r].threads[t] != 0; t++) {
            peak_row(rows[r].name, rows[r].threads[t], &proto, 2.0, "GFLOPS");
        }
    }

    static const struct {
        const char *name;
        size_t bytes;
        uint32_t threads[5];
    } loads[] = {
        {"load.l1.64k", 64u << 10, {1, 2, 10}},
        {"load.l2.2m", 2u << 20, {1, 2, 10}},
        {"load.dram.128m", LOAD_DRAM_BYTES, {1, 2, 4, 10}},
    };
    float *buf = NULL;
    const size_t total = (size_t)LOAD_DRAM_BYTES * 10;
    if (posix_memalign((void **)&buf, 16384, total) != 0) {
        fprintf(stderr, "bm: cpu sme-peak: cannot allocate %zu bytes\n", total);
        return 1;
    }
    for (size_t i = 0; i < total / sizeof(float); i++) {
        buf[i] = (float)(i & 1023) * (1.0f / 1024.0f);
    }
    for (size_t r = 0; r < sizeof loads / sizeof loads[0]; r++) {
        const double target = 20.0e9 * scale;
        uint32_t passes = (uint32_t)(target / (double)loads[r].bytes);
        passes = passes < 2 ? 2 : passes;
        peak_thread proto = {.buf = buf, .bytes = loads[r].bytes,
                             .passes = passes};
        for (size_t t = 0; t < 5 && loads[r].threads[t] != 0; t++) {
            peak_row(loads[r].name, loads[r].threads[t], &proto, 1.0, "GB/s");
        }
    }
    free(buf);

    const uint32_t calls = scale < 1.0 ? 2000 : 200000;
    printf("call.plain         %.2f ns\n", enter_ns(plain_call, calls));
    printf("call.streaming     %.2f ns\n", enter_ns(bm_sme_enter_exit, calls));
    printf("call.streaming.za  %.2f ns\n", enter_ns(bm_sme_enter_exit_za, calls));
    return 0;
}

int cmd_cpu(int argc, char **argv)
{
    if (argc < 1) {
        cpu_usage(stderr);
        return 2;
    }
    if (is_help(argv[0])) {
        cpu_usage(stdout);
        return EXIT_SUCCESS;
    }
    for (size_t i = 0; i < CPU_COMMAND_COUNT; i++) {
        if (strcmp(argv[0], cpu_commands[i].name) == 0) {
            return cpu_commands[i].run(argc - 1, argv + 1);
        }
    }
    fprintf(stderr, "bm: cpu: unknown subcommand '%s'\n", argv[0]);
    cpu_usage(stderr);
    return 2;
}
