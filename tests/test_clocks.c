// SPDX-License-Identifier: Apache-2.0
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <signal.h>
#include <spawn.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <baremetal/baremetal.h>

extern char **environ;

static int failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            failures++;                                                        \
        }                                                                      \
    } while (0)

static size_t read_file(const char *path, char *buffer, size_t size)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL) {
        return 0;
    }
    size_t length = fread(buffer, 1, size - 1, file);
    fclose(file);
    buffer[length] = '\0';
    return length;
}

static char fixture[16384];

// The fixture holds what powermetrics' cpu_power sampler writes for one
// sample, so the numbers below are the ones in it.
static void check_parse(void)
{
    size_t length = read_file(BM_FIXTURE_PATH, fixture, sizeof fixture - 8);
    CHECK(length > 0);

    // powermetrics ends each sample with a NUL, and anything after it belongs
    // to the next sample.
    memcpy(fixture + length, "\0<junk", 6);

    bm_cpu_power power;
    CHECK(bm_powermetrics_parse(fixture, length + 6, &power) == BM_OK);
    CHECK(power.elapsed_ns == 1004208333);
    CHECK(power.cpu_energy_mj == 1239);
    CHECK(power.cluster_count == 3);
    CHECK(strcmp(power.clusters[0].name, "E-Cluster") == 0);
    CHECK(fabs(power.clusters[0].mhz - 1028.57) < 1e-9);
    CHECK(strcmp(power.clusters[1].name, "P0-Cluster") == 0);
    CHECK(fabs(power.clusters[1].mhz - 398.0) < 1e-9);
    CHECK(strcmp(power.clusters[2].name, "P1-Cluster") == 0);
    CHECK(fabs(power.clusters[2].mhz - 2156.4) < 1e-9);

    bm_clock_snapshot snapshot;
    memset(&snapshot, 0, sizeof snapshot);
    snprintf(snapshot.cpu_energy_reason, sizeof snapshot.cpu_energy_reason,
             "%s", BM_CLOCKS_CPU_ENERGY_REASON);
    bm_clocks_set_cpu_power(&snapshot, &power);
    CHECK(snapshot.has_cpu_energy);
    CHECK(snapshot.cpu_energy_nj == 1239000000u);
    CHECK(snapshot.cpu_energy_reason[0] == '\0');
    CHECK(snapshot.cpu_mhz_count == 3);
}

static void check_parse_rejects(void)
{
    bm_cpu_power power;
    CHECK(bm_powermetrics_parse(NULL, 4, &power) == BM_ERR_ARG);
    CHECK(bm_powermetrics_parse("x", 1, NULL) == BM_ERR_ARG);
    CHECK(bm_powermetrics_parse("", 0, &power) == BM_ERR_FORMAT);
    CHECK(bm_powermetrics_parse("not a plist", 11, &power) == BM_ERR_FORMAT);

    // A sample without cpu_energy has nothing to report, so it is refused
    // rather than read as 0.
    size_t length = read_file(BM_FIXTURE_PATH, fixture, sizeof fixture);
    char *key = strstr(fixture, "<key>cpu_energy</key>");
    CHECK(key != NULL);
    if (key != NULL) {
        memcpy(key, "<key>cpu_enerqy</key>", 21);
        CHECK(bm_powermetrics_parse(fixture, length, &power) == BM_ERR_FORMAT);
    }
}

// Starts argv with its output and errors on pipes, the way bm_power_start
// starts sudo, so bm_power_finish can be checked against a child whose ending
// is known.
static int start_fake(char *const argv[], bm_power_run *run)
{
    int out_pipe[2];
    int err_pipe[2];
    if (pipe(out_pipe) != 0 || pipe(err_pipe) != 0) {
        return 0;
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null",
                                     O_RDONLY, 0);
    posix_spawn_file_actions_adddup2(&actions, out_pipe[1], STDOUT_FILENO);
    posix_spawn_file_actions_adddup2(&actions, err_pipe[1], STDERR_FILENO);
    posix_spawn_file_actions_addclose(&actions, out_pipe[0]);
    posix_spawn_file_actions_addclose(&actions, err_pipe[0]);
    pid_t pid;
    int failed = posix_spawn(&pid, argv[0], &actions, NULL, argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    close(out_pipe[1]);
    close(err_pipe[1]);
    if (failed != 0) {
        close(out_pipe[0]);
        close(err_pipe[0]);
        return 0;
    }
    run->pid = pid;
    run->out_fd = out_pipe[0];
    run->err_fd = err_pipe[0];
    return 1;
}

// sudo -n refuses by writing a line that starts with "sudo:" and exiting 1,
// which is what bm clocks turns into exit code 3. Where a sudo rule lets this
// user run powermetrics without a password, the real refusal never happens,
// so a shell stands in for sudo here.
static void check_finish(void)
{
    bm_power_run run;
    bm_cpu_power power;
    char message[256];

    char *refused[] = {"/bin/sh", "-c",
                       "echo 'sudo: a password is required' >&2; exit 1",
                       NULL};
    CHECK(start_fake(refused, &run));
    CHECK(bm_power_finish(&run, &power, message, sizeof message) ==
          BM_ERR_PRIVILEGE);
    CHECK(strcmp(message, "sudo: a password is required") == 0);

    char *broken[] = {"/bin/sh", "-c",
                      "echo 'powermetrics: unable to sample' >&2; exit 2",
                      NULL};
    CHECK(start_fake(broken, &run));
    CHECK(bm_power_finish(&run, &power, message, sizeof message) ==
          BM_ERR_READ);
    CHECK(strcmp(message, "powermetrics: unable to sample") == 0);

    char *sampled[] = {"/bin/cat", BM_FIXTURE_PATH, NULL};
    CHECK(start_fake(sampled, &run));
    CHECK(bm_power_finish(&run, &power, message, sizeof message) == BM_OK);
    CHECK(power.cpu_energy_mj == 1239);
    CHECK(run.pid == -1);

    CHECK(bm_power_finish(&run, &power, NULL, 0) == BM_ERR_ARG);
    CHECK(bm_power_start(0, &run, message, sizeof message) == BM_ERR_ARG);
}

static void check_mean(void)
{
    // Half the time off, a quarter each at 400 and 1200 MHz: 400 MHz over the
    // interval.
    bm_clock_state states[3] = {{"OFF", 500}, {"P1", 250}, {"P2", 250}};
    double mhz[3] = {0, 400, 1200};
    double mean = -1;
    CHECK(bm_clocks_mean_mhz(states, mhz, 3, &mean) == BM_OK);
    CHECK(mean == 400.0);

    bm_clock_state idle[2] = {{"OFF", 0}, {"P1", 0}};
    mean = -1;
    CHECK(bm_clocks_mean_mhz(idle, mhz, 2, &mean) == BM_ERR_EMPTY);
    CHECK(mean == -1);
    CHECK(bm_clocks_mean_mhz(NULL, mhz, 2, &mean) == BM_ERR_ARG);
}

// The same 3 J over 2 s, counted in each scale an IOReport energy channel can
// carry, is 3e9 nJ and 1.5 W.
static void check_energy(void)
{
    static const struct {
        const char *label;
        int64_t count;
    } readings[] = {
        {"nJ", 3000000000}, {"uJ", 3000000}, {"µJ", 3000000},
        {"mJ", 3000},       {"J", 3},
    };
    for (size_t i = 0; i < sizeof readings / sizeof readings[0]; i++) {
        uint64_t nj = 0;
        double w = 0;
        CHECK(bm_clocks_energy(readings[i].label, readings[i].count, 2000000000u,
                               &nj, &w) == BM_OK);
        CHECK(nj == 3000000000u);
        CHECK(w == 1.5);
    }

    uint64_t nj = 7;
    double w = 7;
    CHECK(bm_clocks_energy("W", 3, 1000, &nj, &w) == BM_ERR_FORMAT);
    CHECK(bm_clocks_energy("nJ", -1, 1000, &nj, &w) == BM_ERR_FORMAT);
    CHECK(bm_clocks_energy("nJ", 1, 0, &nj, &w) == BM_ERR_FORMAT);
    CHECK(nj == 7 && w == 7);
    CHECK(bm_clocks_energy(NULL, 1, 1000, &nj, &w) == BM_ERR_ARG);
}

static void put_u32(unsigned char *at, uint32_t value)
{
    for (int i = 0; i < 4; i++) {
        at[i] = (unsigned char)(value >> (8 * i));
    }
}

// Two tables of three (Hz, mV) entries, laid out as the sgx node lays out its
// own, the second with other voltages and a frequency that must not be read.
static void check_freq_table(void)
{
    static const uint32_t entries[6][2] = {
        {0, 125},          {338000000, 615}, {1578000000, 1030},
        {0, 125},          {999000000, 605}, {999000000, 1030},
    };
    unsigned char bytes[48];
    for (int i = 0; i < 6; i++) {
        put_u32(bytes + 8 * i, entries[i][0]);
        put_u32(bytes + 8 * i + 4, entries[i][1]);
    }

    double mhz[BM_CLOCKS_MAX_STATES] = {-1, -1, -1, -1};
    CHECK(bm_clocks_decode_freq_table(bytes, sizeof bytes, 3, mhz) == BM_OK);
    CHECK(mhz[0] == 0.0);
    CHECK(mhz[1] == 338.0);
    CHECK(mhz[2] == 1578.0);
    CHECK(mhz[3] == -1);

    CHECK(bm_clocks_decode_freq_table(bytes, 23, 3, mhz) == BM_ERR_FORMAT);
    CHECK(bm_clocks_decode_freq_table(bytes, sizeof bytes, 0, mhz) ==
          BM_ERR_FORMAT);
    CHECK(bm_clocks_decode_freq_table(bytes, 8 * (BM_CLOCKS_MAX_STATES + 1),
                                      BM_CLOCKS_MAX_STATES + 1,
                                      mhz) == BM_ERR_FORMAT);
    CHECK(bm_clocks_decode_freq_table(NULL, 8, 1, mhz) == BM_ERR_ARG);
}

static uint64_t residency_sum(const bm_clock_state *states, size_t count)
{
    uint64_t sum = 0;
    for (size_t i = 0; i < count; i++) {
        sum += states[i].residency_ns;
    }
    return sum;
}

static void put_u64(unsigned char *bytes, uint64_t value)
{
    for (int i = 0; i < 8; i++) {
        bytes[i] = (unsigned char)(value >> (8 * i));
    }
}

// RawElements bytes of count elements, each stamped two ticks after the last
// from first_ticks, the way the driver stamps one reading's states.
static void make_raw(unsigned char *bytes, size_t count, uint64_t first_ticks)
{
    memset(bytes, 0, count * BM_CLOCKS_ELEMENT_BYTES);
    for (size_t i = 0; i < count; i++) {
        put_u64(bytes + i * BM_CLOCKS_ELEMENT_BYTES + 24, first_ticks + 2 * i);
    }
}

static void check_raw_timestamp(void)
{
    unsigned char raw[3 * BM_CLOCKS_ELEMENT_BYTES];
    make_raw(raw, 3, 11905811056399ull);
    put_u64(raw + 24, 217729839ull);
    uint64_t ticks = 0;
    CHECK(bm_clocks_raw_timestamp(raw, sizeof raw, &ticks) == BM_OK);
    CHECK(ticks == 11905811056403ull);
    CHECK(bm_clocks_raw_timestamp(raw, sizeof raw - 1, &ticks) ==
          BM_ERR_FORMAT);
    CHECK(bm_clocks_raw_timestamp(raw, 0, &ticks) == BM_ERR_FORMAT);
    CHECK(bm_clocks_raw_timestamp(NULL, sizeof raw, &ticks) == BM_ERR_ARG);
    CHECK(bm_clocks_raw_timestamp(raw, sizeof raw, NULL) == BM_ERR_ARG);
}

// One cluster as a recorded delta gave it: the ms credited to IDLE and to the
// busy states, and the driver's timestamps of the two readings in 24 MHz ticks.
struct recorded_cluster {
    const char *name;
    double idle_ms;
    double busy_ms;
    uint64_t first_ticks;
    uint64_t second_ticks;
};

static void load_recorded(bm_clock_snapshot *snapshot, uint64_t interval_ns,
                          const struct recorded_cluster *clusters,
                          size_t count)
{
    memset(snapshot, 0, sizeof *snapshot);
    snapshot->interval_ns = interval_ns;
    snapshot->has_cpu_residency = 1;
    snapshot->cpu_cluster_count = count;
    for (size_t c = 0; c < count; c++) {
        bm_cpu_cluster *cluster = &snapshot->cpu_clusters[c];
        snprintf(cluster->name, sizeof cluster->name, "%s", clusters[c].name);
        cluster->state_count = 3;
        snprintf(cluster->states[0].name, BM_CLOCKS_NAME_BYTES, "DOWN");
        snprintf(cluster->states[1].name, BM_CLOCKS_NAME_BYTES, "IDLE");
        snprintf(cluster->states[2].name, BM_CLOCKS_NAME_BYTES, "V6P0");
        cluster->states[1].residency_ns =
            (uint64_t)llround(clusters[c].idle_ms * 1e6);
        cluster->states[2].residency_ns =
            (uint64_t)llround(clusters[c].busy_ms * 1e6);

        unsigned char first[3 * BM_CLOCKS_ELEMENT_BYTES];
        unsigned char second[3 * BM_CLOCKS_ELEMENT_BYTES];
        make_raw(first, 3, clusters[c].first_ticks);
        make_raw(second, 3, clusters[c].second_ticks);
        uint64_t begin = 0;
        uint64_t end = 0;
        CHECK(bm_clocks_raw_timestamp(first, sizeof first, &begin) == BM_OK);
        CHECK(bm_clocks_raw_timestamp(second, sizeof second, &end) == BM_OK);
        uint64_t span_ns = (uint64_t)llround((double)(end - begin) * 1e9 / 24e6);
        CHECK(bm_clocks_set_span(cluster, span_ns) == BM_OK);
    }
}

static void check_shares(const bm_clock_snapshot *snapshot, size_t index,
                         double want_busy)
{
    double busy = -1;
    double counted = -1;
    CHECK(bm_clocks_cluster_shares(snapshot, index, &busy, &counted) == BM_OK);
    const bm_cpu_cluster *cluster = &snapshot->cpu_clusters[index];
    double uncounted =
        (double)cluster->uncounted_ns / (double)cluster->span_ns;
    CHECK(busy <= 1.0);
    CHECK(counted <= 1.0);
    CHECK(fabs(counted + uncounted - 1.0) <= 0.02);
    CHECK(fabs(busy - want_busy) <= 0.001);
}

// Two deltas recorded on the M4 Pro. A 150 ms snapshot with a busy thread on the
// first P cluster: every cluster's states summed to 1.037 of interval_ns,
// because the CPU counters were stamped 5.9 ms further apart than the GPU
// readings that set interval_ns. Then a 5.4 s stretch of readings in which the
// second P cluster's counters stalled and left 1579 ms uncredited.
static void check_recorded(void)
{
    const uint64_t t0 = 11905811056399ull;
    const struct recorded_cluster short_run[] = {
        {"ECPU", 136.122, 29.947, t0, t0 + 3985680},
        {"PCPU", 0.0, 166.070, t0 + 7, t0 + 7 + 3985680},
        {"PCPU1", 165.750, 0.320, t0 + 14, t0 + 14 + 3985680},
    };
    bm_clock_snapshot snapshot;
    load_recorded(&snapshot, 160145000, short_run, 3);
    check_shares(&snapshot, 0, 29.947 / 166.070);
    check_shares(&snapshot, 1, 1.0);
    check_shares(&snapshot, 2, 0.320 / 166.070);
    CHECK(snapshot.cpu_clusters[1].uncounted_ns == 0);
    for (size_t i = 0; i < 3; i++) {
        CHECK(!snapshot.cpu_clusters[i].stalled);
    }

    const struct recorded_cluster long_run[] = {
        {"ECPU", 2159.865, 3269.123, t0, t0 + 130295712},
        {"PCPU", 2055.879, 3275.269, t0 + 7, t0 + 7 + 130295688},
        {"PCPU1", 2226.295, 1623.696, t0 + 14, t0 + 14 + 130295712},
    };
    load_recorded(&snapshot, 5428628000ull, long_run, 3);
    check_shares(&snapshot, 0, 3269.123 / 5428.988);
    check_shares(&snapshot, 1, 3275.269 / 5428.987);
    check_shares(&snapshot, 2, 1623.696 / 5428.988);
    CHECK(llabs((long long)snapshot.cpu_clusters[2].uncounted_ns -
                1578997000ll) <= 1000);
    CHECK(!snapshot.cpu_clusters[0].stalled);
    CHECK(!snapshot.cpu_clusters[1].stalled);
    CHECK(snapshot.cpu_clusters[2].stalled);

    // States holding more than the span leave nothing uncounted, and a stall
    // is more than 2% of the span uncounted.
    bm_cpu_cluster *cluster = &snapshot.cpu_clusters[0];
    uint64_t in_states = residency_sum(cluster->states, cluster->state_count);
    CHECK(bm_clocks_set_span(cluster, in_states - 1000) == BM_OK);
    CHECK(cluster->uncounted_ns == 0 && !cluster->stalled);
    CHECK(bm_clocks_set_span(cluster, in_states * 50 / 49 - 1000) == BM_OK);
    CHECK(!cluster->stalled);
    CHECK(bm_clocks_set_span(cluster, in_states * 50 / 49 + 1000) == BM_OK);
    CHECK(cluster->stalled);
    CHECK(bm_clocks_set_span(NULL, 1) == BM_ERR_ARG);

    double busy = -1;
    double counted = -1;
    cluster->span_ns = 0;
    CHECK(bm_clocks_cluster_shares(&snapshot, 0, &busy, &counted) ==
          BM_ERR_EMPTY);
    CHECK(busy == -1 && counted == -1);
    CHECK(bm_clocks_cluster_shares(&snapshot, 3, &busy, &counted) ==
          BM_ERR_ARG);
    CHECK(bm_clocks_cluster_shares(NULL, 0, &busy, &counted) == BM_ERR_ARG);
}

static void line_of(const bm_clock_snapshot *snapshot, char *line, size_t size)
{
    FILE *out = fmemopen(line, size, "w");
    CHECK(out != NULL);
    if (out == NULL) {
        line[0] = '\0';
        return;
    }
    CHECK(bm_clocks_write_cpu_busy(out, snapshot) == BM_OK);
    fclose(out);
}

// bm clocks prints this line: each cluster's busy share of its span, which
// leaves out uncounted time, and the stalled clusters with their uncounted
// share. The 5.4 s stretch above, whose second P cluster stalled.
static void check_cpu_busy_line(void)
{
    const uint64_t t0 = 11905811056399ull;
    const struct recorded_cluster long_run[] = {
        {"ECPU", 2159.865, 3269.123, t0, t0 + 130295712},
        {"PCPU", 2055.879, 3275.269, t0 + 7, t0 + 7 + 130295688},
        {"PCPU1", 2226.295, 1623.696, t0 + 14, t0 + 14 + 130295712},
    };
    bm_clock_snapshot snapshot;
    load_recorded(&snapshot, 5428628000ull, long_run, 3);
    char line[256];
    line_of(&snapshot, line, sizeof line);
    CHECK(strcmp(line, "cpu_busy=ECPU:0.602,PCPU:0.603,PCPU1:0.299 "
                       "cpu_stalled=PCPU1:0.291") == 0);

    snapshot.cpu_clusters[2].stalled = 0;
    snapshot.cpu_clusters[0].span_ns = 0;
    line_of(&snapshot, line, sizeof line);
    CHECK(strcmp(line, "cpu_busy=ECPU:null,PCPU:0.603,PCPU1:0.299 "
                       "cpu_stalled=none") == 0);

    snapshot.has_cpu_residency = 0;
    line_of(&snapshot, line, sizeof line);
    CHECK(strcmp(line, "cpu_busy=null cpu_stalled=null") == 0);
    CHECK(bm_clocks_write_cpu_busy(NULL, &snapshot) == BM_ERR_ARG);
    CHECK(bm_clocks_write_cpu_busy(stdout, NULL) == BM_ERR_ARG);
}

static int parses_as_json(const char *path)
{
    char command[512];
    snprintf(command, sizeof command,
             "python3 -m json.tool <'%s' >/dev/null 2>&1", path);
    return system(command) == 0;
}

// A part that was not read is written as null, never as 0, and CPU energy
// names the flag that would fill it.
static void check_writer(void)
{
    bm_clock_snapshot snapshot;
    memset(&snapshot, 0, sizeof snapshot);
    snapshot.interval_ns = 1000;
    snapshot.has_gpu_residency = 1;
    snapshot.gpu_state_count = 2;
    snprintf(snapshot.gpu_states[0].name, BM_CLOCKS_NAME_BYTES, "OFF");
    snapshot.gpu_states[0].residency_ns = 400;
    snprintf(snapshot.gpu_states[1].name, BM_CLOCKS_NAME_BYTES, "P1");
    snapshot.gpu_states[1].residency_ns = 600;
    snprintf(snapshot.cpu_energy_reason, sizeof snapshot.cpu_energy_reason,
             "%s", BM_CLOCKS_CPU_ENERGY_REASON);

    char path[] = "/tmp/bm-test-clocks-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) {
        return;
    }
    FILE *out = fdopen(fd, "w");
    CHECK(bm_clocks_write_json(out, &snapshot, 2, 0) == BM_OK);
    fputs("\n", out);
    fclose(out);

    static char written[8192];
    CHECK(read_file(path, written, sizeof written) > 0);
    CHECK(parses_as_json(path));
    CHECK(strstr(written, "  \"interval_ns\": 1000,\n") != NULL);
    CHECK(strstr(written, "{\"state\": \"OFF\", \"ns\": 400},\n") != NULL);
    CHECK(strstr(written, "{\"state\": \"P1\", \"ns\": 600}\n") != NULL);
    CHECK(strstr(written, "\"freq_table\": null,\n") != NULL);
    CHECK(strstr(written, "\"gpu_mhz_mean\": null,\n") != NULL);
    CHECK(strstr(written, "\"gpu_energy_nj\": null,\n") != NULL);
    CHECK(strstr(written, "\"gpu_w\": null,\n") != NULL);
    CHECK(strstr(written, "\"cpu_residency_ns\": null,\n") != NULL);
    CHECK(strstr(written, "\"cpu_energy_nj\": null,\n") != NULL);
    CHECK(strstr(written, "\"cpu_energy_reason\": \"needs --sudo-power\"\n}") !=
          NULL);

    snapshot.has_cpu_residency = 1;
    snapshot.cpu_cluster_count = 1;
    bm_cpu_cluster *cluster = &snapshot.cpu_clusters[0];
    snprintf(cluster->name, sizeof cluster->name, "PCPU1");
    cluster->state_count = 1;
    snprintf(cluster->states[0].name, BM_CLOCKS_NAME_BYTES, "IDLE");
    cluster->states[0].residency_ns = 900;
    CHECK(bm_clocks_set_span(cluster, 1003) == BM_OK);
    bm_cpu_power power = {1000, 7, 1, {{"E-Cluster", 1500.5}}};
    bm_clocks_set_cpu_power(&snapshot, &power);
    out = fopen(path, "w");
    CHECK(bm_clocks_write_json(out, &snapshot, 2, 0) == BM_OK);
    fclose(out);
    CHECK(read_file(path, written, sizeof written) > 0);
    CHECK(parses_as_json(path));
    CHECK(strstr(written, "\"cpu_mhz\": [{\"cluster\": \"E-Cluster\", "
                          "\"mhz\": 1500.5}],\n") != NULL);
    CHECK(strstr(written, "\"cpu_energy_nj\": 7000000,\n") != NULL);
    CHECK(strstr(written, "\"cpu_energy_reason\": null\n") != NULL);
    CHECK(strstr(written, "\"cluster\": \"PCPU1\",\n") != NULL);
    CHECK(strstr(written, "\"span_ns\": 1003,\n") != NULL);
    CHECK(strstr(written, "\"uncounted_ns\": 103,\n") != NULL);
    CHECK(strstr(written, "\"stalled\": true,\n") != NULL);

    CHECK(bm_clocks_write_json(NULL, &snapshot, 2, 0) == BM_ERR_ARG);
    CHECK(bm_clocks_write_json(stdout, NULL, 2, 0) == BM_ERR_ARG);
    unlink(path);
}

// A 200 ms snapshot on this machine. The GPU's states cover every nanosecond
// of the interval, and the interval is on the same clock as bm_cpu_now_ns:
// it lies between the time from begin's return to end's call and the time
// around both calls.
static void check_snapshot(void)
{
    bm_clocks_mark mark;
    uint64_t outer_start = bm_cpu_now_ns();
    CHECK(bm_clocks_begin(&mark) == BM_OK);
    uint64_t inner_start = bm_cpu_now_ns();
    usleep(200000);
    uint64_t inner_end = bm_cpu_now_ns();
    bm_clock_snapshot snapshot;
    CHECK(bm_clocks_end(&mark, &snapshot) == BM_OK);
    uint64_t outer_end = bm_cpu_now_ns();

    uint64_t inner = inner_end - inner_start;
    uint64_t outer = outer_end - outer_start;
    double interval = (double)snapshot.interval_ns;
    CHECK(snapshot.interval_ns >= inner && snapshot.interval_ns <= outer);
    CHECK(fabs(interval - (double)inner) <= 0.01 * (double)inner);

    CHECK(snapshot.has_gpu_residency);
    uint64_t gpu = residency_sum(snapshot.gpu_states, snapshot.gpu_state_count);
    CHECK(fabs((double)gpu - interval) <= 0.02 * interval);

    // An M4 Pro's GPU draws about 20 W flat out, so 100 W is past any real
    // reading and well short of one read in the wrong scale.
    CHECK(snapshot.has_gpu_energy);
    CHECK(snapshot.gpu_w >= 0 && snapshot.gpu_w <= 100);

    // State 0 is OFF at 0 Hz, and every other state runs.
    if (snapshot.has_freq_table) {
        CHECK(snapshot.freq_table_mhz[0] == 0);
        for (size_t i = 1; i < snapshot.gpu_state_count; i++) {
            CHECK(snapshot.freq_table_mhz[i] > 0);
        }
    }
    CHECK(!snapshot.has_cpu_energy);
    CHECK(strcmp(snapshot.cpu_energy_reason, BM_CLOCKS_CPU_ENERGY_REASON) == 0);

    printf("interval_ns=%llu inner_ns=%llu outer_ns=%llu gpu_residency_ns=%llu "
           "gpu_energy_nj=%llu freq_table=%s\n",
           (unsigned long long)snapshot.interval_ns, (unsigned long long)inner,
           (unsigned long long)outer, (unsigned long long)gpu,
           (unsigned long long)snapshot.gpu_energy_nj,
           snapshot.has_freq_table ? "present" : "null");
    for (size_t i = 0; i < snapshot.cpu_cluster_count; i++) {
        const bm_cpu_cluster *cluster = &snapshot.cpu_clusters[i];
        printf("cluster %s residency_ns=%llu span_ns=%llu uncounted_ns=%llu\n",
               cluster->name,
               (unsigned long long)residency_sum(cluster->states,
                                                 cluster->state_count),
               (unsigned long long)cluster->span_ns,
               (unsigned long long)cluster->uncounted_ns);
        CHECK(cluster->span_ns > 0);
    }
}

// A short snapshot, where the 3 to 6 ms the CPU readings add on each side
// are 2 to 4% of the interval. The CPU readings bracket the GPU readings, so
// every cluster's span covers interval_ns, and the E cluster, whose counters
// do not stall, holds all of its span in its states.
static void check_span(void)
{
    bm_clocks_mark mark;
    bm_clock_snapshot snapshot;
    CHECK(bm_clocks_begin(&mark) == BM_OK);
    usleep(150000);
    CHECK(bm_clocks_end(&mark, &snapshot) == BM_OK);
    CHECK(snapshot.has_cpu_residency);
    int e_clusters = 0;
    for (size_t i = 0; i < snapshot.cpu_cluster_count; i++) {
        const bm_cpu_cluster *cluster = &snapshot.cpu_clusters[i];
        uint64_t in_states =
            residency_sum(cluster->states, cluster->state_count);
        printf("%s span_ms=%.3f interval_ms=%.3f states_ms=%.3f "
               "uncounted_ms=%.3f\n",
               cluster->name, cluster->span_ns / 1e6,
               snapshot.interval_ns / 1e6, in_states / 1e6,
               cluster->uncounted_ns / 1e6);
        CHECK(cluster->span_ns >= snapshot.interval_ns);
        if (cluster->name[0] == 'E') {
            e_clusters++;
            double covered =
                (double)(in_states + cluster->uncounted_ns) /
                (double)cluster->span_ns;
            CHECK(fabs(covered - 1.0) <= 0.005);
        }
    }
    CHECK(e_clusters > 0);
}

static atomic_int spinning;

static void *spin(void *unused)
{
    (void)unused;
    volatile uint64_t count = 0;
    while (atomic_load(&spinning)) {
        count++;
    }
    return NULL;
}

// Busy threads fill one kind of cluster for 1 s: ten at user-interactive QoS
// cover both five-core P clusters, four at background QoS, which macOS keeps on
// the E cores, cover the E cluster. Every cluster named for that kind reads
// busy plus uncounted for at least 0.95 of its span, since stalled counters
// can leave busy time uncounted; a stall is printed, not failed.
static void check_pinned_kind(char kind, qos_class_t qos, int threads)
{
    pthread_t spinners[16];
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, qos, 0);
    atomic_store(&spinning, 1);
    int started = 0;
    for (; started < threads; started++) {
        if (pthread_create(&spinners[started], &attr, spin, NULL) != 0) {
            break;
        }
    }
    CHECK(started == threads);
    usleep(300000);

    bm_clocks_mark mark;
    bm_clock_snapshot snapshot;
    CHECK(bm_clocks_begin(&mark) == BM_OK);
    usleep(1000000);
    CHECK(bm_clocks_end(&mark, &snapshot) == BM_OK);
    atomic_store(&spinning, 0);
    for (int i = 0; i < started; i++) {
        pthread_join(spinners[i], NULL);
    }
    pthread_attr_destroy(&attr);

    CHECK(snapshot.has_cpu_residency);
    int matched = 0;
    for (size_t i = 0; i < snapshot.cpu_cluster_count; i++) {
        const bm_cpu_cluster *cluster = &snapshot.cpu_clusters[i];
        double busy = 0;
        double counted = 0;
        CHECK(bm_clocks_cluster_shares(&snapshot, i, &busy, &counted) == BM_OK);
        double uncounted =
            cluster->span_ns == 0
                ? 1.0
                : (double)cluster->uncounted_ns / (double)cluster->span_ns;
        printf("%c load: %s span_ms=%.3f interval_ms=%.3f busy=%.3f "
               "counted=%.3f uncounted=%.3f%s\n",
               kind, cluster->name, cluster->span_ns / 1e6,
               snapshot.interval_ns / 1e6, busy, counted, uncounted,
               cluster->stalled ? " stalled" : "");
        CHECK(counted <= 1.02);
        CHECK(fabs(counted + uncounted - 1.0) <= 0.02);
        if (cluster->name[0] == kind) {
            matched++;
            CHECK(busy + uncounted >= 0.95);
        }
    }
    CHECK(matched > 0);
}

static void check_pinned(void)
{
    check_pinned_kind('P', QOS_CLASS_USER_INTERACTIVE, 10);
    check_pinned_kind('E', QOS_CLASS_BACKGROUND, 4);
}

static double seconds_now(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (double)now.tv_sec + (double)now.tv_nsec / 1e9;
}

// What one bm run did: its exit code, or -1 when it was killed for running
// past its limit, what it wrote on standard error, and how long it took.
struct bm_run {
    int code;
    char err[4096];
    double seconds;
};

// Runs bm with argv and the environment plus extra, stopping it after
// limit_s seconds.
static void run_bm(char *const argv[], char *const extra[], double limit_s,
                   struct bm_run *out)
{
    memset(out, 0, sizeof *out);
    out->code = -1;

    char *env[256];
    size_t count = 0;
    for (char **e = environ; *e != NULL && count < 240; e++) {
        env[count++] = *e;
    }
    for (size_t i = 0; extra[i] != NULL; i++) {
        env[count++] = extra[i];
    }
    env[count] = NULL;

    int err_pipe[2];
    if (pipe(err_pipe) != 0) {
        return;
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null",
                                     O_RDONLY, 0);
    posix_spawn_file_actions_addopen(&actions, STDOUT_FILENO, "/dev/null",
                                     O_WRONLY, 0);
    posix_spawn_file_actions_adddup2(&actions, err_pipe[1], STDERR_FILENO);
    // bm and anything it starts hold only the three standard descriptors, so
    // the pipe ends when bm does, not when a hanging stand-in does.
    posix_spawnattr_t attributes;
    posix_spawnattr_init(&attributes);
    posix_spawnattr_setflags(&attributes, POSIX_SPAWN_CLOEXEC_DEFAULT);
    double start = seconds_now();
    pid_t pid;
    int failed = posix_spawn(&pid, BM_BINARY, &actions, &attributes, argv, env);
    posix_spawnattr_destroy(&attributes);
    posix_spawn_file_actions_destroy(&actions);
    close(err_pipe[1]);
    if (failed != 0) {
        close(err_pipe[0]);
        return;
    }

    size_t length = 0;
    int killed = 0;
    for (;;) {
        double left = limit_s - (seconds_now() - start);
        if (left <= 0) {
            kill(pid, SIGKILL);
            killed = 1;
            break;
        }
        struct pollfd fd = {err_pipe[0], POLLIN, 0};
        if (poll(&fd, 1, (int)(left * 1000) + 1) <= 0) {
            continue;
        }
        ssize_t got = read(err_pipe[0], out->err + length,
                           sizeof out->err - 1 - length);
        if (got <= 0) {
            break;
        }
        length += (size_t)got;
    }
    close(err_pipe[0]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
    }
    out->seconds = seconds_now() - start;
    if (!killed && WIFEXITED(status)) {
        out->code = WEXITSTATUS(status);
    }
}

// Whether the sudo arguments the stand-in logged hold -n among sudo's own
// options, before the command it runs.
static int logged_never_prompt(const char *path)
{
    static char logged[4096];
    if (read_file(path, logged, sizeof logged) == 0) {
        return 0;
    }
    char *line = strtok(logged, "\n");
    if (line == NULL || strcmp(line, "/usr/bin/sudo") != 0) {
        return 0;
    }
    while ((line = strtok(NULL, "\n")) != NULL && line[0] == '-') {
        if (strcmp(line, "-n") == 0) {
            return 1;
        }
    }
    return 0;
}

// A refusal arrives before the interval, not after it: with an 8 s interval
// bm exits 3 within 5 s, naming sudo, having asked sudo never to prompt, and
// it gives up the same way on a sudo that neither refuses nor runs
// powermetrics. A stand-in replaces sudo, because a rule on this machine may
// let powermetrics run without a password. The stderr checks look for text
// bm's own "--sudo-power:" prefix does not hold.
static void check_sudo_refused(void)
{
    char log_path[] = "/tmp/bm-test-sudo-XXXXXX";
    int fd = mkstemp(log_path);
    CHECK(fd >= 0);
    if (fd < 0) {
        return;
    }
    close(fd);

    char insert[1024];
    char log_env[1024];
    snprintf(insert, sizeof insert, "DYLD_INSERT_LIBRARIES=%s",
             BM_FAKE_SUDO_PATH);
    snprintf(log_env, sizeof log_env, "BM_FAKE_SUDO_LOG=%s", log_path);
    char *argv[] = {"bm", "clocks", "--sudo-power", "--interval-ms", "8000",
                    NULL};

    struct bm_run run;
    char *refuse[] = {insert, log_env, "BM_FAKE_SUDO=refuse", NULL};
    run_bm(argv, refuse, 30, &run);
    printf("refused: code=%d seconds=%.3f stderr=%s", run.code, run.seconds,
           run.err);
    CHECK(run.code == 3);
    CHECK(strstr(run.err, "sudo -n") != NULL);
    CHECK(strstr(run.err, "a password is required") != NULL);
    CHECK(run.seconds < 5.0);
    CHECK(logged_never_prompt(log_path));

    char *hang[] = {insert, log_env, "BM_FAKE_SUDO=hang", NULL};
    run_bm(argv, hang, 30, &run);
    printf("hung: code=%d seconds=%.3f stderr=%s", run.code, run.seconds,
           run.err);
    CHECK(run.code == 3);
    CHECK(strstr(run.err, "sudo neither ran") != NULL);
    CHECK(run.seconds < 5.0);
    CHECK(logged_never_prompt(log_path));

    char *fail[] = {insert, log_env, "BM_FAKE_SUDO=fail", NULL};
    run_bm(argv, fail, 30, &run);
    printf("cannot start: code=%d seconds=%.3f stderr=%s", run.code,
           run.seconds, run.err);
    CHECK(run.code == 3);
    CHECK(strstr(run.err, "cannot start sudo") != NULL);
    CHECK(strstr(run.err, "machine layout") == NULL);
    CHECK(run.seconds < 5.0);
    unlink(log_path);
}

// bm timer builds its results outside the run loop, so it attaches its own
// snapshot; each result it writes carries a clocks object, not null.
static void check_timer_document(void)
{
    char path[] = "/tmp/bm-test-timer-XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) {
        return;
    }
    close(fd);
    char *argv[] = {"bm", "timer", "--json-out", path, NULL};
    char *none[] = {NULL};
    struct bm_run run;
    run_bm(argv, none, 120, &run);
    CHECK(run.code == 0);

    char command[1024];
    snprintf(command, sizeof command,
             "python3 -c 'import json, sys; r = json.load(open(sys.argv[1]))"
             "[\"results\"]; print(\"results=%%d with_clocks=%%d\" %% "
             "(len(r), sum(isinstance(x.get(\"clocks\"), dict) for x in r)));"
             " sys.exit(0 if r and all(isinstance(x.get(\"clocks\"), dict) "
             "for x in r) else 1)' '%s'",
             path);
    CHECK(system(command) == 0);
    unlink(path);
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        check_snapshot();
    } else if (argc > 1 && strcmp(argv[1], "sudo") == 0) {
        check_sudo_refused();
    } else if (argc > 1 && strcmp(argv[1], "timer") == 0) {
        check_timer_document();
    } else if (argc > 1 && strcmp(argv[1], "pinned") == 0) {
        check_pinned();
    } else if (argc > 1 && strcmp(argv[1], "span") == 0) {
        check_span();
    } else {
        check_parse();
        check_parse_rejects();
        check_finish();
        check_mean();
        check_energy();
        check_freq_table();
        check_raw_timestamp();
        check_recorded();
        check_cpu_busy_line();
        check_writer();
    }

    if (failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
