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
// "CPU Core Performance States" has the same states for each core, ECPU000 to
// PCPU140. Read with 0, 4, 8 and 14 busy threads, every core there tracked its
// load, the first P cluster's PCPU000 to PCPU040 included; one other reading
// had those five at 0 time outside DOWN and IDLE and summing to half the
// interval. The cluster channels are read because they give each cluster's
// residency in one channel.
//
// The CPU energy channels in the same "Energy Model" group, such as
// "CPU Energy", read 0 here even while the cores run, so CPU energy comes
// only from powermetrics, which needs root.

// Most states one residency table holds.
#define BM_CLOCKS_MAX_STATES 32

// Most CPU clusters a snapshot records.
#define BM_CLOCKS_MAX_CLUSTERS 8

// Bytes of a state or cluster name, its terminating zero included.
#define BM_CLOCKS_NAME_BYTES 32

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
    // midpoint of each IOReport call.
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

#ifdef __cplusplus
}
#endif

#endif
