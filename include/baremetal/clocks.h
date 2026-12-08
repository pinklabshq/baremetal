// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CLOCKS_H
#define BAREMETAL_CLOCKS_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <baremetal/results.h>
#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// The clock and power state of the GPU and the CPU clusters over an interval,
// read from IOReport, the counters the kernel keeps for every driver, which a
// normal user can read. On the M4 Pro this was written on, the channels are:
//
// - "GPU Stats" / "GPU Performance States" / "GPUPH": time in each GPU
//   P-state, in 24 MHz ticks, with 16 states named OFF and P1 to P15.
// - "Energy Model" / "GPU Energy": energy the GPU used, in nJ.
// - "CPU Stats" / "CPU Complex Performance States" / "ECPU", "PCPU" and
//   "PCPU1": time each cluster spent in each of its states, in 24 MHz ticks.
//   The states are DOWN, IDLE, then one per voltage and frequency pair, named
//   V0P6 to V6P0 on the E cluster and V0P18 to V18P0 on the P clusters.
//
// Each cluster channel's counters carry the time the driver last updated them:
// RawElements holds one 64-byte element per state, and its fourth 64-bit word
// is a mach_absolute_time timestamp the driver writes during the read. A
// cluster's residency covers the span between the two readings' timestamps,
// not interval_ns: the CPU readings sit outside the GPU readings and each
// takes about 2.8 ms, so on the M4 Pro this was written on the span runs 3 to
// 6 ms longer than interval_ns. Dividing by interval_ns read 1.02 to 1.04 of
// the interval at 150 ms.
//
// The P clusters' counters also stall: for a stretch of readings a cluster's
// state times stop growing while its timestamps keep advancing, and the time
// in between is never credited later. That time is unattributed, not idle. In
// 12 s of 100 ms readings with one thread spinning, the first P cluster's
// counters froze for 23 readings in a row while the other P cluster read
// idle, then resumed with the cluster fully busy. Stalls came around a thread
// moving between the P clusters. The E cluster lost at most 6 us of any
// reading. So a cluster's span is split into its states and uncounted_ns: the
// time outside DOWN and IDLE is a lower bound on how busy the cluster was, and
// that time plus uncounted_ns an upper bound. stalled marks a cluster with
// more than BM_CLOCKS_STALL_SHARE of its span uncounted.
//
// powermetrics' active share for a cluster matched the busy share on a cluster
// that a thread kept busy, and read higher on the others, by up to 0.68 above
// busy plus uncounted at 150 ms, so it is not a reading of these states. Its
// active share for the first P cluster matched the non-idle share of the
// "PCPM" channel in the same group.
//
// "CPU Core Performance States" has the same states for each core, ECPU000 to
// PCPU140. Read with 0, 4, 8 and 14 busy threads, every core there tracked its
// load, the first P cluster's PCPU000 to PCPU040 included; one other reading
// had those five at 0 time outside DOWN and IDLE and summing to half the
// interval. The cluster channels are read because they give each cluster's
// residency in one channel.
//
// The CPU energy channels in the same "Energy Model" group, such as
// "CPU Energy", read 0 here even while the cores run, so CPU energy comes
// only from powermetrics, which needs root: see bm_power_start.

// Most states one residency table holds.
#define BM_CLOCKS_MAX_STATES 32

// Most CPU clusters a snapshot records.
#define BM_CLOCKS_MAX_CLUSTERS 8

// Bytes of a state or cluster name, its terminating zero included.
#define BM_CLOCKS_NAME_BYTES 32

// The share of a cluster's span left uncounted above which it is stalled.
#define BM_CLOCKS_STALL_SHARE 0.02

// Time spent in one state over the interval.
typedef struct bm_clock_state {
    char name[BM_CLOCKS_NAME_BYTES];
    uint64_t residency_ns;
} bm_clock_state;

// One CPU cluster's residency, under the name its IOReport channel has.
typedef struct bm_cpu_cluster {
    char name[BM_CLOCKS_NAME_BYTES];
    size_t state_count;
    bm_clock_state states[BM_CLOCKS_MAX_STATES];

    // Nanoseconds between the driver's timestamps of the two readings: the
    // time the states and uncounted_ns cover. 0 when the timestamps could not
    // be read.
    uint64_t span_ns;

    // The part of span_ns no state holds, 0 when the states hold all of it or
    // more: time the counters stalled through, busy or idle.
    uint64_t uncounted_ns;

    // Set when uncounted_ns is more than BM_CLOCKS_STALL_SHARE of span_ns, so
    // the cluster's busy share may read low by up to its uncounted share.
    int stalled;
} bm_cpu_cluster;

// One CPU cluster's mean frequency as powermetrics reports it, under the name
// powermetrics gives it, such as "E-Cluster" or "P0-Cluster".
typedef struct bm_cpu_cluster_mhz {
    char name[BM_CLOCKS_NAME_BYTES];
    double mhz;
} bm_cpu_cluster_mhz;

// The reason a snapshot carries no CPU energy unless powermetrics ran.
#define BM_CLOCKS_CPU_ENERGY_REASON "needs --sudo-power"

// What the clocks and the power meters did over one interval. Each has_ flag
// says whether its part was read; a part that was not is written as null, never
// as 0, so a reader can tell a missing reading from an idle one.
typedef struct bm_clock_snapshot {
    // Nanoseconds of the mach clock between the two GPU readings, taken at the
    // midpoint of each IOReport call. The CPU clusters' residency covers each
    // cluster's span_ns instead.
    uint64_t interval_ns;

    // GPU residency per P-state, in the order IOReport lists the states.
    int has_gpu_residency;
    size_t gpu_state_count;
    bm_clock_state gpu_states[BM_CLOCKS_MAX_STATES];

    // The GPU frequency of each state in MHz, by the state's index: the first
    // table of the "perf-states" property of the IODeviceTree "sgx" node, whose
    // entries are a frequency in Hz and a voltage in mV, both 32-bit. Absent
    // when the property is missing or its length does not match the states.
    int has_freq_table;
    double freq_table_mhz[BM_CLOCKS_MAX_STATES];

    // The residency-weighted mean of freq_table_mhz over the whole interval,
    // OFF counting as 0 MHz, so it is the GPU's mean clock across the run.
    // Present when both the residency and the table are.
    int has_gpu_mhz_mean;
    double gpu_mhz_mean;

    // GPU energy in nJ over the interval, and its mean power in W.
    int has_gpu_energy;
    uint64_t gpu_energy_nj;
    double gpu_w;

    // CPU residency per state of each cluster.
    int has_cpu_residency;
    size_t cpu_cluster_count;
    bm_cpu_cluster cpu_clusters[BM_CLOCKS_MAX_CLUSTERS];

    // CPU energy in nJ, from powermetrics. Absent without it, and then
    // cpu_energy_reason says why.
    int has_cpu_energy;
    uint64_t cpu_energy_nj;
    char cpu_energy_reason[64];

    // Each cluster's mean frequency, from powermetrics.
    size_t cpu_mhz_count;
    bm_cpu_cluster_mhz cpu_mhz[BM_CLOCKS_MAX_CLUSTERS];
} bm_clock_snapshot;

// The first reading of an interval, which bm_clocks_end compares against. It
// holds IOReport samples, so exactly one of bm_clocks_end and
// bm_clocks_discard releases it.
typedef struct bm_clocks_mark {
    const void *gpu_sample;
    const void *cpu_sample;
    uint64_t gpu_at_ns;
} bm_clocks_mark;

// Takes the first reading. The first call in a process loads
// /usr/lib/libIOReport.dylib with dlopen, reads the frequency table, and
// subscribes to the channels above once for the life of the process.
//
// The CPU channels are read first and the GPU channels last, so the GPU
// reading, which costs about 75 us, sits next to the interval it opens. On the
// M4 Pro this was written on, one CPU reading costs about 2.8 ms of kernel time,
// so a begin and end pair costs about 6 ms. A caller takes it outside any timed
// region.
//
// Returns BM_OK, also when some channels are missing, which leaves their parts
// of the snapshot absent; BM_ERR_ARG for a null mark; BM_ERR_UNSUPPORTED when
// IOReport cannot be loaded or none of the channels exists; or BM_ERR_IOKIT when
// a reading fails. On an error mark holds nothing to release.
bm_status bm_clocks_begin(bm_clocks_mark *mark);

// Takes the second reading, in the reverse order, fills out from the
// difference, and releases mark. CPU energy is left absent with the reason
// BM_CLOCKS_CPU_ENERGY_REASON. Returns BM_OK, BM_ERR_ARG for a null argument, or
// BM_ERR_IOKIT when a reading fails; mark is released either way.
bm_status bm_clocks_end(bm_clocks_mark *mark, bm_clock_snapshot *out);

// Releases mark without a snapshot. Accepts a null or released mark.
void bm_clocks_discard(bm_clocks_mark *mark);

// The residency-weighted mean of mhz over states, each state's frequency at
// the same index: the sum of residency times frequency over the sum of
// residency. Returns BM_OK, BM_ERR_ARG for a null argument, or BM_ERR_EMPTY
// when the states hold no time, which leaves *out alone.
bm_status bm_clocks_mean_mhz(const bm_clock_state *states, const double *mhz,
                             size_t count, double *out);

// Bytes of one element in an IOReport channel's RawElements: provider id,
// channel id, channel type, timestamp, then four values, each 64-bit
// little-endian.
#define BM_CLOCKS_ELEMENT_BYTES 64

// The latest timestamp, in mach_absolute_time ticks, among the elements of a
// channel's RawElements bytes. Returns BM_OK, BM_ERR_ARG for a null argument, or
// BM_ERR_FORMAT when length is 0 or not a whole number of elements.
bm_status bm_clocks_raw_timestamp(const void *bytes, size_t length,
                                  uint64_t *ticks);

// Sets cluster's span_ns to span_ns, its uncounted_ns to what of the span its
// states do not hold, and stalled from the two. Returns BM_OK or BM_ERR_ARG for
// a null cluster.
bm_status bm_clocks_set_span(bm_cpu_cluster *cluster, uint64_t span_ns);

// Cluster index of snapshot as shares of its span: busy, the time in states
// other than DOWN and IDLE, and counted, the time in any state, so 1 - counted
// is the uncounted share. busy is a lower bound on how busy the cluster was and
// busy + 1 - counted an upper bound, since stalled counters leave time
// unattributed. Returns BM_OK, BM_ERR_ARG for a null argument or an
// index past the clusters, or BM_ERR_EMPTY when the cluster has no span, which
// leaves the outputs alone.
bm_status bm_clocks_cluster_shares(const bm_clock_snapshot *snapshot,
                                   size_t index, double *busy,
                                   double *counted);

// Writes each CPU cluster's busy share of its span to out, as
// "cpu_busy=ECPU:0.251,PCPU:0.000,PCPU1:0.011", then " cpu_stalled=" and the
// stalled clusters with their uncounted shares, as "PCPU1:0.320", or "none".
// A cluster without a span reads "null", and both lists read "null" when the
// snapshot holds no CPU residency. Returns BM_OK, BM_ERR_ARG for a null
// argument, or BM_ERR_WRITE when out fails.
bm_status bm_clocks_write_cpu_busy(FILE *out, const bm_clock_snapshot *snapshot);

// Decodes the first table of an sgx node's "perf-states" property into mhz:
// count entries, each a frequency in Hz and then a voltage in mV, both 32-bit
// little-endian, so entry i starts at byte 8 * i. Returns BM_OK, BM_ERR_ARG for
// a null argument, or BM_ERR_FORMAT when count is 0 or above
// BM_CLOCKS_MAX_STATES or the bytes are shorter than count entries.
bm_status bm_clocks_decode_freq_table(const void *bytes, size_t length,
                                      uint32_t count, double *mhz);

// Converts an IOReport energy channel's count under its label (nJ, uJ or
// µJ, mJ, J) to nJ, and to the mean power in W over interval_ns. Returns
// BM_OK, BM_ERR_ARG for a null argument, or BM_ERR_FORMAT for an unknown label,
// a negative count or an interval of 0, which leaves the outputs alone.
bm_status bm_clocks_energy(const char *label, int64_t count,
                           uint64_t interval_ns, uint64_t *energy_nj,
                           double *watts);

// Writes snapshot as a JSON object, the way bm_timer_write_json writes the
// timer: keys at depth + 1, the closing brace at depth, no newline after it.
// Returns BM_OK, BM_ERR_ARG for a null argument or a negative indent or depth,
// or BM_ERR_WRITE.
bm_status bm_clocks_write_json(FILE *out, const bm_clock_snapshot *snapshot,
                               int indent, int depth);

// Attaches a copy of snapshot to result as its "clocks" object. Returns BM_OK,
// BM_ERR_ARG for a null argument or a result that cannot take it, or
// BM_ERR_MEMORY, which leaves the result unchanged.
bm_status bm_clocks_attach(bm_result *result,
                           const bm_clock_snapshot *snapshot);

// A kernel that keeps the whole GPU busy, compiled at runtime, so a snapshot
// can be compared idle and under load.
typedef struct bm_gpu_load bm_gpu_load;

// Compiles the kernel and builds its pipeline, which takes longer the first
// time a machine sees it, so a caller does this before the interval it
// measures. message, when not null, receives the reason a Metal call failed.
// Returns BM_OK, BM_ERR_ARG for a null out, BM_ERR_METAL when no device,
// kernel, pipeline or buffer can be made, or BM_ERR_MEMORY.
bm_status bm_gpu_load_create(bm_gpu_load **out, char *message,
                             size_t message_size);

// Keeps the GPU busy for duration_ns with two command buffers in flight. Each
// runs a few milliseconds, so the load ends at most one command buffer past
// duration_ns. Returns BM_OK, BM_ERR_ARG for a null load, or BM_ERR_GPU when a
// command buffer fails.
bm_status bm_gpu_load_run(bm_gpu_load *load, uint64_t duration_ns);

// Releases load. Accepts a null load.
void bm_gpu_load_free(bm_gpu_load *load);

// What powermetrics' cpu_power sampler reported for one sample.
typedef struct bm_cpu_power {
    uint64_t elapsed_ns;
    uint64_t cpu_energy_mj;
    size_t cluster_count;
    bm_cpu_cluster_mhz clusters[BM_CLOCKS_MAX_CLUSTERS];
} bm_cpu_power;

// Parses the first property list in bytes, as `powermetrics -f plist` writes
// it, with a NUL after each sample: elapsed_ns, processor.cpu_energy in mJ,
// and each processor.clusters entry's name and freq_hz. Returns BM_OK,
// BM_ERR_ARG for a null argument, or BM_ERR_FORMAT when the bytes are not a
// property list or lack one of those keys.
bm_status bm_powermetrics_parse(const void *bytes, size_t length,
                                bm_cpu_power *out);

// Copies power's CPU energy, in nJ, and cluster frequencies into snapshot and
// clears its reason.
void bm_clocks_set_cpu_power(bm_clock_snapshot *snapshot,
                             const bm_cpu_power *power);

// A running `sudo -n powermetrics` process.
typedef struct bm_power_run {
    int pid;
    int out_fd;
    int err_fd;
} bm_power_run;

// Starts `/usr/bin/sudo -n /usr/bin/powermetrics --samplers cpu_power -f plist
// -i <interval_ms> -n 1` with standard input on /dev/null, and waits until
// powermetrics runs. sudo -n never prompts: without a cached credential or a
// rule that lets this user run powermetrics without a password, it exits at
// once with an error, which this reports before returning, so a caller learns
// of a refusal before the interval rather than after it. message, when not
// null, receives the reason a start failed. Returns BM_OK; BM_ERR_ARG for a null
// run or an interval of 0; BM_ERR_UNSUPPORTED when sudo cannot be started;
// BM_ERR_PRIVILEGE when sudo refused, or neither ran powermetrics nor exited
// within 3 s; or what bm_power_finish returns for a run that failed at once.
// On an error run holds no process.
bm_status bm_power_start(uint32_t interval_ms, bm_power_run *run,
                         char *message, size_t message_size);

// Waits for run to end, parses what it wrote, and fills power. message, when
// not null, receives what sudo or powermetrics wrote on standard error when the
// run failed. Returns BM_OK; BM_ERR_ARG for a null argument;
// BM_ERR_PRIVILEGE when sudo refused, which its message names; BM_ERR_READ when
// powermetrics failed for another reason; or what bm_powermetrics_parse
// returns.
bm_status bm_power_finish(bm_power_run *run, bm_cpu_power *power,
                          char *message, size_t message_size);

#ifdef __cplusplus
}
#endif

#endif
