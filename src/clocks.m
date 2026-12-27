// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>

#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <math.h>
#include <os/lock.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/clocks.h>
#include <baremetal/timing.h>

#include "json_write.h"

// libIOReport ships with macOS but has no public header, so its entry points
// are declared here from how they are called: channels are CFDictionary
// objects, a subscription is an opaque pointer, and every Create or Copy call
// returns an object the caller releases.
typedef CFDictionaryRef (*copy_channels_fn)(CFStringRef group,
                                            CFStringRef subgroup, uint64_t a,
                                            uint64_t b, uint64_t c);
typedef CFDictionaryRef (*copy_all_channels_fn)(uint64_t a, uint64_t b);
typedef void *(*create_subscription_fn)(void *a,
                                        CFMutableDictionaryRef channels,
                                        CFMutableDictionaryRef *subscribed,
                                        uint64_t b, CFTypeRef c);
typedef CFDictionaryRef (*create_samples_fn)(void *subscription,
                                             CFMutableDictionaryRef subscribed,
                                             CFTypeRef a);
typedef CFDictionaryRef (*create_delta_fn)(CFDictionaryRef first,
                                           CFDictionaryRef second, CFTypeRef a);
typedef CFStringRef (*channel_string_fn)(CFDictionaryRef channel);
typedef int32_t (*channel_int_fn)(CFDictionaryRef channel);
typedef int64_t (*simple_value_fn)(CFDictionaryRef channel, int32_t index);
typedef CFStringRef (*state_name_fn)(CFDictionaryRef channel, int32_t index);
typedef int64_t (*state_residency_fn)(CFDictionaryRef channel, int32_t index);

// The channel formats IOReportChannelGetFormat reports for the two kinds read
// here: a single counter, and a table of time per state.
enum { FORMAT_SIMPLE = 1, FORMAT_STATE = 2 };

static struct {
    copy_channels_fn copy_channels;
    copy_all_channels_fn copy_all_channels;
    channel_string_fn channel_group;
    channel_string_fn channel_subgroup;
    create_subscription_fn create_subscription;
    create_samples_fn create_samples;
    create_delta_fn create_delta;
    channel_string_fn channel_name;
    channel_string_fn channel_unit;
    channel_int_fn channel_format;
    simple_value_fn simple_value;
    channel_int_fn state_count;
    state_name_fn state_name;
    state_residency_fn state_residency;

    void *gpu_subscription;
    CFMutableDictionaryRef gpu_channels;
    void *cpu_subscription;
    CFMutableDictionaryRef cpu_channels;

    size_t freq_count;
    double freq_mhz[BM_CLOCKS_MAX_STATES];

    bm_status status;
} ioreport;

static os_unfair_lock sample_lock = OS_UNFAIR_LOCK_INIT;

static int load_symbols(void *library)
{
#define LOAD(field, symbol)                                                    \
    ioreport.field = (__typeof__(ioreport.field))dlsym(library, symbol);       \
    if (ioreport.field == NULL) {                                              \
        return 0;                                                              \
    }
    LOAD(copy_channels, "IOReportCopyChannelsInGroup");
    LOAD(create_subscription, "IOReportCreateSubscription");
    LOAD(create_samples, "IOReportCreateSamples");
    LOAD(create_delta, "IOReportCreateSamplesDelta");
    LOAD(channel_name, "IOReportChannelGetChannelName");
    LOAD(channel_unit, "IOReportChannelGetUnitLabel");
    LOAD(channel_format, "IOReportChannelGetFormat");
    LOAD(simple_value, "IOReportSimpleGetIntegerValue");
    LOAD(state_count, "IOReportStateGetCount");
    LOAD(state_name, "IOReportStateGetNameForIndex");
    LOAD(state_residency, "IOReportStateGetResidency");
#undef LOAD
    ioreport.copy_all_channels =
        (copy_all_channels_fn)dlsym(library, "IOReportCopyAllChannels");
    ioreport.channel_group =
        (channel_string_fn)dlsym(library, "IOReportChannelGetGroup");
    ioreport.channel_subgroup =
        (channel_string_fn)dlsym(library, "IOReportChannelGetSubGroup");
    return 1;
}

// Every channel on the machine, or nil when libIOReport cannot list them that
// way. One listing costs about what one group's copy does, and the GPU and CPU
// subscriptions need three groups.
static NSDictionary *copy_all_channels(void)
{
    if (ioreport.copy_all_channels == NULL || ioreport.channel_group == NULL ||
        ioreport.channel_subgroup == NULL) {
        return nil;
    }
    CFDictionaryRef all = ioreport.copy_all_channels(0, 0);
    return all == NULL ? nil : CFBridgingRelease(all);
}

// Whether channel sits in group and, unless subgroup is nil, in subgroup: the
// selection IOReportCopyChannelsInGroup makes.
static BOOL in_group(CFDictionaryRef channel, NSString *group,
                     NSString *subgroup)
{
    NSString *found = (__bridge NSString *)ioreport.channel_group(channel);
    if (![found isEqualToString:group]) {
        return NO;
    }
    return subgroup == nil ||
           [(__bridge NSString *)ioreport.channel_subgroup(channel)
               isEqualToString:subgroup];
}

// A CPU cluster's own channel is named for its cores, "CPU" with an optional
// cluster number, after a letter for the core type: ECPU, PCPU, PCPU1. The
// complex's other channels in the same subgroup (ECPM, PCPM_IDLE and so on)
// describe the cluster's shared logic or split its time differently.
static BOOL is_cluster_channel(NSString *name)
{
    NSRange cpu = [name rangeOfString:@"CPU"];
    if (cpu.location == NSNotFound) {
        return NO;
    }
    NSString *rest = [name substringFromIndex:NSMaxRange(cpu)];
    NSCharacterSet *other =
        [[NSCharacterSet decimalDigitCharacterSet] invertedSet];
    return [rest rangeOfCharacterFromSet:other].location == NSNotFound;
}

// Adds the channels of group and subgroup that keep accepts to channels, and
// remembers the first dictionary's other keys as the template a subscription
// is built from. The channels come from every, the listing copy_all_channels
// returned, or from the group's own copy when there is no listing.
static void add_channels(NSDictionary *every, NSString *group,
                         NSString *subgroup, BOOL (^keep)(NSString *name),
                         NSMutableArray *channels,
                         NSMutableDictionary **template)
{
    NSDictionary *source = every;
    if (source == nil) {
        CFDictionaryRef found =
            ioreport.copy_channels((__bridge CFStringRef)group,
                                   (__bridge CFStringRef)subgroup, 0, 0, 0);
        if (found == NULL) {
            return;
        }
        source = CFBridgingRelease(found);
    }
    for (id channel in source[@"IOReportChannels"]) {
        CFDictionaryRef ref = (__bridge CFDictionaryRef)channel;
        if (every != nil && !in_group(ref, group, subgroup)) {
            continue;
        }
        NSString *name = (__bridge NSString *)ioreport.channel_name(ref);
        if (name != nil && keep(name)) {
            [channels addObject:channel];
        }
    }
    if (*template == nil) {
        *template = [source mutableCopy];
    }
}

static void *subscribe(NSMutableDictionary *template, NSArray *channels,
                       CFMutableDictionaryRef *subscribed)
{
    if (template == nil || channels.count == 0) {
        return NULL;
    }
    template[@"IOReportChannels"] = channels;
    return ioreport.create_subscription(
        NULL, (__bridge CFMutableDictionaryRef)template, subscribed, 0, NULL);
}

static uint32_t read_u32(const UInt8 *bytes)
{
    return (uint32_t)bytes[0] | (uint32_t)bytes[1] << 8 |
           (uint32_t)bytes[2] << 16 | (uint32_t)bytes[3] << 24;
}

// The first table of the sgx node's "perf-states". On the M4 Pro this was
// written on the node holds two tables of 16 entries that differ only in
// voltage.
static void read_freq_table(void)
{
    io_service_t sgx = IOServiceGetMatchingService(
        kIOMainPortDefault, IOServiceNameMatching("sgx"));
    if (sgx == IO_OBJECT_NULL) {
        return;
    }
    CFTypeRef count = IORegistryEntryCreateCFProperty(
        sgx, CFSTR("perf-state-count"), kCFAllocatorDefault, 0);
    CFTypeRef states = IORegistryEntryCreateCFProperty(
        sgx, CFSTR("perf-states"), kCFAllocatorDefault, 0);
    IOObjectRelease(sgx);

    if (count != NULL && states != NULL &&
        CFGetTypeID(count) == CFDataGetTypeID() &&
        CFGetTypeID(states) == CFDataGetTypeID() &&
        CFDataGetLength(count) == 4) {
        uint32_t entries = read_u32(CFDataGetBytePtr(count));
        if (bm_clocks_decode_freq_table(CFDataGetBytePtr(states),
                                        (size_t)CFDataGetLength(states),
                                        entries, ioreport.freq_mhz) == BM_OK) {
            ioreport.freq_count = entries;
        }
    }
    if (count != NULL) {
        CFRelease(count);
    }
    if (states != NULL) {
        CFRelease(states);
    }
}

static void load_ioreport(void)
{
    ioreport.status = BM_ERR_UNSUPPORTED;
    void *library = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW | RTLD_LOCAL);
    if (library == NULL || !load_symbols(library)) {
        return;
    }

    @autoreleasepool {
        NSDictionary *every = copy_all_channels();

        NSMutableArray *gpu = [NSMutableArray array];
        NSMutableDictionary *gpu_template = nil;
        add_channels(every, @"GPU Stats", @"GPU Performance States",
                     ^BOOL(NSString *name) {
                       return [name isEqualToString:@"GPUPH"];
                     },
                     gpu, &gpu_template);
        add_channels(every, @"Energy Model", nil,
                     ^BOOL(NSString *name) {
                       return [name isEqualToString:@"GPU Energy"];
                     },
                     gpu, &gpu_template);

        NSMutableArray *cpu = [NSMutableArray array];
        NSMutableDictionary *cpu_template = nil;
        add_channels(every, @"CPU Stats", @"CPU Complex Performance States",
                     ^BOOL(NSString *name) {
                       return is_cluster_channel(name);
                     },
                     cpu, &cpu_template);

        ioreport.gpu_subscription =
            subscribe(gpu_template, gpu, &ioreport.gpu_channels);
        ioreport.cpu_subscription =
            subscribe(cpu_template, cpu, &ioreport.cpu_channels);
    }

    read_freq_table();
    if (ioreport.gpu_subscription != NULL || ioreport.cpu_subscription != NULL) {
        ioreport.status = BM_OK;
    }
}

static bm_status ensure_loaded(void)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{
      load_ioreport();
    });
    return ioreport.status;
}

// One reading of a subscription, or null when there is none to read.
static CFDictionaryRef sample(void *subscription, CFMutableDictionaryRef subbed)
{
    if (subscription == NULL) {
        return NULL;
    }
    os_unfair_lock_lock(&sample_lock);
    CFDictionaryRef taken = ioreport.create_samples(subscription, subbed, NULL);
    os_unfair_lock_unlock(&sample_lock);
    return taken;
}

static void release(const void *object)
{
    if (object != NULL) {
        CFRelease((CFTypeRef)object);
    }
}

void bm_clocks_discard(bm_clocks_mark *mark)
{
    if (mark == NULL) {
        return;
    }
    release(mark->gpu_sample);
    release(mark->cpu_sample);
    memset(mark, 0, sizeof *mark);
}

bm_status bm_clocks_begin(bm_clocks_mark *mark)
{
    if (mark == NULL) {
        return BM_ERR_ARG;
    }
    memset(mark, 0, sizeof *mark);
    bm_status status = ensure_loaded();
    if (status != BM_OK) {
        return status;
    }

    mark->cpu_sample =
        sample(ioreport.cpu_subscription, ioreport.cpu_channels);
    uint64_t before = bm_cpu_now_ns();
    mark->gpu_sample =
        sample(ioreport.gpu_subscription, ioreport.gpu_channels);
    uint64_t after = bm_cpu_now_ns();
    mark->gpu_at_ns = before + (after - before) / 2;

    if ((ioreport.cpu_subscription != NULL && mark->cpu_sample == NULL) ||
        (ioreport.gpu_subscription != NULL && mark->gpu_sample == NULL)) {
        bm_clocks_discard(mark);
        return BM_ERR_IOKIT;
    }
    return BM_OK;
}

// Nanoseconds per tick for a channel label such as "24Mticks", or 0 for a
// label that does not name a tick rate.
static double tick_ns(NSString *label)
{
    double scale = 0;
    NSString *number = nil;
    if ([label hasSuffix:@"Mticks"]) {
        scale = 1e6;
        number = [label substringToIndex:label.length - 6];
    } else if ([label hasSuffix:@"Kticks"]) {
        scale = 1e3;
        number = [label substringToIndex:label.length - 6];
    } else if ([label hasSuffix:@"ticks"]) {
        scale = 1;
        number = [label substringToIndex:label.length - 5];
    }
    double rate = number.length > 0 ? number.doubleValue * scale : 0;
    return rate > 0 ? 1e9 / rate : 0;
}

bm_status bm_clocks_decode_freq_table(const void *bytes, size_t length,
                                      uint32_t count, double *mhz)
{
    if (bytes == NULL || mhz == NULL) {
        return BM_ERR_ARG;
    }
    if (count == 0 || count > BM_CLOCKS_MAX_STATES || length / 8 < count) {
        return BM_ERR_FORMAT;
    }
    const UInt8 *table = bytes;
    for (uint32_t i = 0; i < count; i++) {
        mhz[i] = read_u32(table + 8 * i) / 1e6;
    }
    return BM_OK;
}

bm_status bm_clocks_energy(const char *label, int64_t count,
                           uint64_t interval_ns, uint64_t *energy_nj,
                           double *watts)
{
    if (label == NULL || energy_nj == NULL || watts == NULL) {
        return BM_ERR_ARG;
    }
    static const struct {
        const char *label;
        double nj;
    } scales[] = {
        {"nJ", 1.0}, {"uJ", 1e3}, {"µJ", 1e3}, {"mJ", 1e6}, {"J", 1e9},
    };
    double scale = 0;
    for (size_t i = 0; i < sizeof scales / sizeof scales[0]; i++) {
        if (strcmp(label, scales[i].label) == 0) {
            scale = scales[i].nj;
            break;
        }
    }
    if (scale == 0 || count < 0 || interval_ns == 0) {
        return BM_ERR_FORMAT;
    }
    *energy_nj = (uint64_t)llround((double)count * scale);
    *watts = (double)*energy_nj / (double)interval_ns;
    return BM_OK;
}

static int copy_name(CFStringRef name, char *out)
{
    return name != NULL &&
           CFStringGetCString(name, out, BM_CLOCKS_NAME_BYTES,
                              kCFStringEncodingUTF8);
}

// Fills a residency table from a state channel. Returns 0 when the channel
// does not fit or reports a label or a time this cannot convert.
static int read_states(CFDictionaryRef channel, bm_clock_state *states,
                       size_t *count)
{
    double ns_per_tick =
        tick_ns((__bridge NSString *)ioreport.channel_unit(channel));
    int32_t n = ioreport.state_count(channel);
    if (ns_per_tick <= 0 || n <= 0 || n > BM_CLOCKS_MAX_STATES) {
        return 0;
    }
    for (int32_t i = 0; i < n; i++) {
        int64_t ticks = ioreport.state_residency(channel, i);
        if (ticks < 0 || !copy_name(ioreport.state_name(channel, i),
                                    states[i].name)) {
            return 0;
        }
        states[i].residency_ns = (uint64_t)llround((double)ticks * ns_per_tick);
    }
    *count = (size_t)n;
    return 1;
}

static void fill_gpu(CFDictionaryRef delta, bm_clock_snapshot *out)
{
    NSArray *channels = ((__bridge NSDictionary *)delta)[@"IOReportChannels"];
    for (id item in channels) {
        CFDictionaryRef channel = (__bridge CFDictionaryRef)item;
        NSString *name = (__bridge NSString *)ioreport.channel_name(channel);
        int32_t format = ioreport.channel_format(channel);

        if ([name isEqualToString:@"GPUPH"] && format == FORMAT_STATE) {
            out->has_gpu_residency =
                read_states(channel, out->gpu_states, &out->gpu_state_count);
        } else if ([name isEqualToString:@"GPU Energy"] &&
                   format == FORMAT_SIMPLE) {
            NSString *label = (__bridge NSString *)ioreport.channel_unit(channel);
            out->has_gpu_energy =
                label != nil &&
                bm_clocks_energy(label.UTF8String,
                                 ioreport.simple_value(channel, 0),
                                 out->interval_ns, &out->gpu_energy_nj,
                                 &out->gpu_w) == BM_OK;
        }
    }

    if (out->has_gpu_residency && ioreport.freq_count == out->gpu_state_count) {
        out->has_freq_table = 1;
        memcpy(out->freq_table_mhz, ioreport.freq_mhz,
               ioreport.freq_count * sizeof ioreport.freq_mhz[0]);
        out->has_gpu_mhz_mean =
            bm_clocks_mean_mhz(out->gpu_states, out->freq_table_mhz,
                               out->gpu_state_count, &out->gpu_mhz_mean) == BM_OK;
    }
}

bm_status bm_clocks_raw_timestamp(const void *bytes, size_t length,
                                  uint64_t *ticks)
{
    if (bytes == NULL || ticks == NULL) {
        return BM_ERR_ARG;
    }
    if (length == 0 || length % BM_CLOCKS_ELEMENT_BYTES != 0) {
        return BM_ERR_FORMAT;
    }
    const UInt8 *element = bytes;
    uint64_t latest = 0;
    for (size_t at = 0; at < length; at += BM_CLOCKS_ELEMENT_BYTES) {
        uint64_t stamp = (uint64_t)read_u32(element + at + 28) << 32 |
                         read_u32(element + at + 24);
        latest = stamp > latest ? stamp : latest;
    }
    *ticks = latest;
    return BM_OK;
}

bm_status bm_clocks_set_span(bm_cpu_cluster *cluster, uint64_t span_ns)
{
    if (cluster == NULL) {
        return BM_ERR_ARG;
    }
    uint64_t counted = 0;
    for (size_t i = 0; i < cluster->state_count; i++) {
        counted += cluster->states[i].residency_ns;
    }
    cluster->span_ns = span_ns;
    cluster->uncounted_ns = span_ns > counted ? span_ns - counted : 0;
    cluster->stalled = (double)cluster->uncounted_ns >
                       BM_CLOCKS_STALL_SHARE * (double)span_ns;
    return BM_OK;
}

static int is_idle_state(const char *name)
{
    return strcmp(name, "DOWN") == 0 || strcmp(name, "IDLE") == 0;
}

bm_status bm_clocks_cluster_shares(const bm_clock_snapshot *snapshot,
                                   size_t index, double *busy,
                                   double *counted)
{
    if (snapshot == NULL || busy == NULL || counted == NULL ||
        index >= snapshot->cpu_cluster_count) {
        return BM_ERR_ARG;
    }
    const bm_cpu_cluster *cluster = &snapshot->cpu_clusters[index];
    if (cluster->span_ns == 0) {
        return BM_ERR_EMPTY;
    }
    uint64_t in_states = 0;
    uint64_t running = 0;
    for (size_t i = 0; i < cluster->state_count; i++) {
        in_states += cluster->states[i].residency_ns;
        if (!is_idle_state(cluster->states[i].name)) {
            running += cluster->states[i].residency_ns;
        }
    }
    *busy = (double)running / (double)cluster->span_ns;
    *counted = (double)in_states / (double)cluster->span_ns;
    return BM_OK;
}

bm_status bm_clocks_write_cpu_busy(FILE *out, const bm_clock_snapshot *snapshot)
{
    if (out == NULL || snapshot == NULL) {
        return BM_ERR_ARG;
    }
    if (!snapshot->has_cpu_residency) {
        BM_WRITE(fputs("cpu_busy=null cpu_stalled=null", out));
        return BM_OK;
    }
    BM_WRITE(fputs("cpu_busy=", out));
    for (size_t i = 0; i < snapshot->cpu_cluster_count; i++) {
        double busy = 0;
        double counted = 0;
        BM_WRITE(fprintf(out, "%s%s:", i == 0 ? "" : ",",
                         snapshot->cpu_clusters[i].name));
        if (bm_clocks_cluster_shares(snapshot, i, &busy, &counted) == BM_OK) {
            BM_WRITE(fprintf(out, "%.3f", busy));
        } else {
            BM_WRITE(fputs("null", out));
        }
    }
    BM_WRITE(fputs(" cpu_stalled=", out));
    int stalled = 0;
    for (size_t i = 0; i < snapshot->cpu_cluster_count; i++) {
        const bm_cpu_cluster *cluster = &snapshot->cpu_clusters[i];
        if (cluster->stalled && cluster->span_ns != 0) {
            BM_WRITE(fprintf(out, "%s%s:%.3f", stalled == 0 ? "" : ",",
                             cluster->name,
                             (double)cluster->uncounted_ns /
                                 (double)cluster->span_ns));
            stalled++;
        }
    }
    if (stalled == 0) {
        BM_WRITE(fputs("none", out));
    }
    return BM_OK;
}

// The latest element timestamp of channel's RawElements, or 0 when the
// channel carries none this can read.
static uint64_t channel_stamp(NSDictionary *channel)
{
    id raw = channel[@"RawElements"];
    uint64_t ticks = 0;
    if (![raw isKindOfClass:[NSData class]] ||
        bm_clocks_raw_timestamp([raw bytes], [raw length], &ticks) != BM_OK) {
        return 0;
    }
    return ticks;
}

static void fill_cpu(CFDictionaryRef first, CFDictionaryRef delta,
                     bm_clock_snapshot *out)
{
    NSMutableDictionary *started = [NSMutableDictionary dictionary];
    for (id item in ((__bridge NSDictionary *)first)[@"IOReportChannels"]) {
        NSString *name = (__bridge NSString *)ioreport.channel_name(
            (__bridge CFDictionaryRef)item);
        if (name != nil) {
            started[name] = @(channel_stamp(item));
        }
    }
    double tick_ns = bm_clock_tick_ns(BM_CLOCK_ABSOLUTE);

    NSArray *channels = ((__bridge NSDictionary *)delta)[@"IOReportChannels"];
    size_t count = 0;
    for (id item in channels) {
        CFDictionaryRef channel = (__bridge CFDictionaryRef)item;
        if (ioreport.channel_format(channel) != FORMAT_STATE) {
            continue;
        }
        if (count == BM_CLOCKS_MAX_CLUSTERS) {
            return;
        }
        bm_cpu_cluster *cluster = &out->cpu_clusters[count];
        if (!copy_name(ioreport.channel_name(channel), cluster->name) ||
            !read_states(channel, cluster->states, &cluster->state_count)) {
            return;
        }
        uint64_t begin = [started[@(cluster->name)] unsignedLongLongValue];
        uint64_t end = channel_stamp(item);
        uint64_t span_ns = begin != 0 && end > begin
                               ? (uint64_t)llround((double)(end - begin) * tick_ns)
                               : 0;
        bm_clocks_set_span(cluster, span_ns);
        count++;
    }
    out->cpu_cluster_count = count;
    out->has_cpu_residency = count > 0;
}

bm_status bm_clocks_end(bm_clocks_mark *mark, bm_clock_snapshot *out)
{
    if (mark == NULL || out == NULL) {
        bm_clocks_discard(mark);
        return BM_ERR_ARG;
    }

    uint64_t before = bm_cpu_now_ns();
    CFDictionaryRef gpu_sample =
        mark->gpu_sample != NULL
            ? sample(ioreport.gpu_subscription, ioreport.gpu_channels)
            : NULL;
    uint64_t after = bm_cpu_now_ns();
    CFDictionaryRef cpu_sample =
        mark->cpu_sample != NULL
            ? sample(ioreport.cpu_subscription, ioreport.cpu_channels)
            : NULL;

    bm_status status = BM_OK;
    if ((mark->gpu_sample != NULL && gpu_sample == NULL) ||
        (mark->cpu_sample != NULL && cpu_sample == NULL)) {
        status = BM_ERR_IOKIT;
    }

    memset(out, 0, sizeof *out);
    snprintf(out->cpu_energy_reason, sizeof out->cpu_energy_reason, "%s",
             BM_CLOCKS_CPU_ENERGY_REASON);
    out->interval_ns = before + (after - before) / 2 - mark->gpu_at_ns;

    if (status == BM_OK && gpu_sample != NULL) {
        CFDictionaryRef delta =
            ioreport.create_delta(mark->gpu_sample, gpu_sample, NULL);
        if (delta != NULL) {
            fill_gpu(delta, out);
            CFRelease(delta);
        }
    }
    if (status == BM_OK && cpu_sample != NULL) {
        CFDictionaryRef delta =
            ioreport.create_delta(mark->cpu_sample, cpu_sample, NULL);
        if (delta != NULL) {
            fill_cpu(mark->cpu_sample, delta, out);
            CFRelease(delta);
        }
    }

    release(gpu_sample);
    release(cpu_sample);
    bm_clocks_discard(mark);
    return status;
}

bm_status bm_clocks_mean_mhz(const bm_clock_state *states, const double *mhz,
                             size_t count, double *out)
{
    if (states == NULL || mhz == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    double weighted = 0;
    double total = 0;
    for (size_t i = 0; i < count; i++) {
        weighted += (double)states[i].residency_ns * mhz[i];
        total += (double)states[i].residency_ns;
    }
    if (total == 0) {
        return BM_ERR_EMPTY;
    }
    *out = weighted / total;
    return BM_OK;
}

static bm_status write_null(FILE *out)
{
    BM_WRITE(fputs("null", out));
    return BM_OK;
}

static bm_status write_states(FILE *out, const bm_clock_state *states,
                              size_t count, int indent, int level)
{
    BM_WRITE(fputs("[\n", out));
    for (size_t i = 0; i < count; i++) {
        bm_status status = bm_json_write_indent(out, indent, level + 1);
        if (status != BM_OK) {
            return status;
        }
        BM_WRITE(fputs("{\"state\": ", out));
        status = bm_json_write_string(out, states[i].name);
        if (status != BM_OK) {
            return status;
        }
        BM_WRITE(fprintf(out, ", \"ns\": %llu}",
                         (unsigned long long)states[i].residency_ns));
        status = bm_json_write_end(out, i + 1 == count);
        if (status != BM_OK) {
            return status;
        }
    }
    bm_status status = bm_json_write_indent(out, indent, level);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("]", out));
    return BM_OK;
}

static bm_status write_clusters(FILE *out, const bm_clock_snapshot *snapshot,
                                int indent, int level)
{
    BM_WRITE(fputs("[\n", out));
    for (size_t i = 0; i < snapshot->cpu_cluster_count; i++) {
        const bm_cpu_cluster *cluster = &snapshot->cpu_clusters[i];
        bm_status status = bm_json_write_indent(out, indent, level + 1);
        if (status == BM_OK) {
            BM_WRITE(fputs("{\n", out));
            status = bm_json_write_name(out, indent, level + 2, "cluster");
        }
        if (status == BM_OK) {
            status = bm_json_write_string(out, cluster->name);
        }
        if (status == BM_OK) {
            status = bm_json_write_end(out, 0);
        }
        if (status == BM_OK) {
            status = bm_json_write_name(out, indent, level + 2, "span_ns");
        }
        if (status == BM_OK) {
            BM_WRITE(fprintf(out, "%llu", (unsigned long long)cluster->span_ns));
            status = bm_json_write_end(out, 0);
        }
        if (status == BM_OK) {
            status =
                bm_json_write_name(out, indent, level + 2, "uncounted_ns");
        }
        if (status == BM_OK) {
            BM_WRITE(fprintf(out, "%llu",
                             (unsigned long long)cluster->uncounted_ns));
            status = bm_json_write_end(out, 0);
        }
        if (status == BM_OK) {
            status = bm_json_write_name(out, indent, level + 2, "stalled");
        }
        if (status == BM_OK) {
            BM_WRITE(fputs(cluster->stalled ? "true" : "false", out));
            status = bm_json_write_end(out, 0);
        }
        if (status == BM_OK) {
            status = bm_json_write_name(out, indent, level + 2, "states");
        }
        if (status == BM_OK) {
            status = write_states(out, cluster->states, cluster->state_count,
                                  indent, level + 2);
        }
        if (status == BM_OK) {
            status = bm_json_write_end(out, 1);
        }
        if (status == BM_OK) {
            status = bm_json_write_indent(out, indent, level + 1);
        }
        if (status != BM_OK) {
            return status;
        }
        BM_WRITE(fputs("}", out));
        status = bm_json_write_end(out, i + 1 == snapshot->cpu_cluster_count);
        if (status != BM_OK) {
            return status;
        }
    }
    bm_status status = bm_json_write_indent(out, indent, level);
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("]", out));
    return BM_OK;
}

static bm_status write_cpu_mhz(FILE *out, const bm_clock_snapshot *snapshot)
{
    BM_WRITE(fputs("[", out));
    for (size_t i = 0; i < snapshot->cpu_mhz_count; i++) {
        BM_WRITE(fputs(i == 0 ? "{\"cluster\": " : ", {\"cluster\": ", out));
        bm_status status = bm_json_write_string(out, snapshot->cpu_mhz[i].name);
        if (status == BM_OK) {
            BM_WRITE(fputs(", \"mhz\": ", out));
            status = bm_json_write_double(out, snapshot->cpu_mhz[i].mhz);
        }
        if (status != BM_OK) {
            return status;
        }
        BM_WRITE(fputs("}", out));
    }
    BM_WRITE(fputs("]", out));
    return BM_OK;
}

static bm_status write_freq_table(FILE *out, const bm_clock_snapshot *snapshot)
{
    BM_WRITE(fputs("[", out));
    for (size_t i = 0; i < snapshot->gpu_state_count; i++) {
        if (i > 0) {
            BM_WRITE(fputs(", ", out));
        }
        bm_status status =
            bm_json_write_double(out, snapshot->freq_table_mhz[i]);
        if (status != BM_OK) {
            return status;
        }
    }
    BM_WRITE(fputs("]", out));
    return BM_OK;
}

bm_status bm_clocks_write_json(FILE *out, const bm_clock_snapshot *snapshot,
                               int indent, int depth)
{
    if (out == NULL || snapshot == NULL || indent < 0 || depth < 0) {
        return BM_ERR_ARG;
    }
    const bm_clock_snapshot *s = snapshot;
    int level = depth + 1;
    BM_WRITE(fputs("{\n", out));

    bm_status status = bm_json_write_name(out, indent, level, "interval_ns");
    if (status == BM_OK) {
        BM_WRITE(fprintf(out, "%llu", (unsigned long long)s->interval_ns));
        status = bm_json_write_end(out, 0);
    }

    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, level, "gpu_residency_ns");
    }
    if (status == BM_OK) {
        status = s->has_gpu_residency
                     ? write_states(out, s->gpu_states, s->gpu_state_count,
                                    indent, level)
                     : write_null(out);
    }
    if (status == BM_OK) {
        status = bm_json_write_end(out, 0);
    }

    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, level, "freq_table");
    }
    if (status == BM_OK) {
        status = s->has_freq_table ? write_freq_table(out, s) : write_null(out);
    }
    if (status == BM_OK) {
        status = bm_json_write_end(out, 0);
    }

    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, level, "gpu_mhz_mean");
    }
    if (status == BM_OK) {
        status = s->has_gpu_mhz_mean ? bm_json_write_double(out, s->gpu_mhz_mean)
                                     : write_null(out);
    }
    if (status == BM_OK) {
        status = bm_json_write_end(out, 0);
    }

    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, level, "gpu_energy_nj");
    }
    if (status == BM_OK && s->has_gpu_energy) {
        BM_WRITE(fprintf(out, "%llu", (unsigned long long)s->gpu_energy_nj));
    } else if (status == BM_OK) {
        status = write_null(out);
    }
    if (status == BM_OK) {
        status = bm_json_write_end(out, 0);
    }

    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, level, "gpu_w");
    }
    if (status == BM_OK) {
        status = s->has_gpu_energy ? bm_json_write_double(out, s->gpu_w)
                                   : write_null(out);
    }
    if (status == BM_OK) {
        status = bm_json_write_end(out, 0);
    }

    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, level, "cpu_residency_ns");
    }
    if (status == BM_OK) {
        status = s->has_cpu_residency ? write_clusters(out, s, indent, level)
                                      : write_null(out);
    }
    if (status == BM_OK) {
        status = bm_json_write_end(out, 0);
    }

    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, level, "cpu_mhz");
    }
    if (status == BM_OK) {
        status = s->cpu_mhz_count > 0 ? write_cpu_mhz(out, s) : write_null(out);
    }
    if (status == BM_OK) {
        status = bm_json_write_end(out, 0);
    }

    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, level, "cpu_energy_nj");
    }
    if (status == BM_OK && s->has_cpu_energy) {
        BM_WRITE(fprintf(out, "%llu", (unsigned long long)s->cpu_energy_nj));
    } else if (status == BM_OK) {
        status = write_null(out);
    }
    if (status == BM_OK) {
        status = bm_json_write_end(out, 0);
    }

    if (status == BM_OK) {
        status = bm_json_write_name(out, indent, level, "cpu_energy_reason");
    }
    if (status == BM_OK) {
        status = s->has_cpu_energy
                     ? write_null(out)
                     : bm_json_write_string(out, s->cpu_energy_reason);
    }
    if (status == BM_OK) {
        status = bm_json_write_end(out, 1);
    }

    if (status == BM_OK) {
        status = bm_json_write_indent(out, indent, depth);
    }
    if (status != BM_OK) {
        return status;
    }
    BM_WRITE(fputs("}", out));
    return BM_OK;
}

static bm_status write_attached(FILE *out, const void *ctx, int indent,
                                int depth)
{
    return bm_clocks_write_json(out, ctx, indent, depth);
}

bm_status bm_clocks_attach(bm_result *result,
                           const bm_clock_snapshot *snapshot)
{
    if (result == NULL || snapshot == NULL) {
        return BM_ERR_ARG;
    }
    bm_clock_snapshot *copy = malloc(sizeof *copy);
    if (copy == NULL) {
        return BM_ERR_MEMORY;
    }
    *copy = *snapshot;

    bm_attachment attachment = {"clocks", write_attached, copy, free};
    bm_status status = bm_result_attach(result, &attachment);
    if (status != BM_OK) {
        free(copy);
    }
    return status;
}

// Each thread runs a dependent chain of fused multiply-adds, which no compiler
// can shorten, and stores the result so the work cannot be dropped. 2^20
// threads of 4096 steps keep the whole GPU busy for about 6 ms per command
// buffer at its top P-state.
static NSString *const load_source =
    @"#include <metal_stdlib>\n"
     "kernel void bm_clocks_load(device float *out [[buffer(0)]],\n"
     "                           uint id [[thread_position_in_grid]])\n"
     "{\n"
     "    float a = float(id) * 1e-6f;\n"
     "    float b = 1.0001f;\n"
     "    for (uint i = 0; i < 4096; i++) {\n"
     "        a = metal::fma(a, b, 1e-7f);\n"
     "        b = metal::fma(b, 0.9999f, 1e-7f);\n"
     "    }\n"
     "    out[id] = a + b;\n"
     "}\n";

static void set_message(char *message, size_t size, NSString *text)
{
    if (message != NULL && size > 0) {
        snprintf(message, size, "%s", text.UTF8String);
    }
}

#define LOAD_THREADS (1u << 20)

struct bm_gpu_load {
    void *queue;
    void *pipeline;
    void *buffer;
};

bm_status bm_gpu_load_create(bm_gpu_load **out, char *message,
                             size_t message_size)
{
    set_message(message, message_size, @"");
    if (out == NULL) {
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_message(message, message_size, @"no Metal device");
            return BM_ERR_METAL;
        }
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:load_source
                                                      options:nil
                                                        error:&error];
        id<MTLFunction> function =
            [library newFunctionWithName:@"bm_clocks_load"];
        id<MTLComputePipelineState> pipeline =
            function == nil
                ? nil
                : [device newComputePipelineStateWithFunction:function
                                                        error:&error];
        if (pipeline == nil) {
            set_message(message, message_size,
                        error.localizedDescription ?: @"no pipeline");
            return BM_ERR_METAL;
        }
        id<MTLBuffer> buffer =
            [device newBufferWithLength:LOAD_THREADS * sizeof(float)
                                options:MTLResourceStorageModePrivate];
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (buffer == nil || queue == nil) {
            set_message(message, message_size, @"no buffer or queue");
            return BM_ERR_METAL;
        }

        bm_gpu_load *load = malloc(sizeof *load);
        if (load == NULL) {
            return BM_ERR_MEMORY;
        }
        load->queue = (void *)CFBridgingRetain(queue);
        load->pipeline = (void *)CFBridgingRetain(pipeline);
        load->buffer = (void *)CFBridgingRetain(buffer);
        *out = load;
        return BM_OK;
    }
}

static bm_status wait_for(id<MTLCommandBuffer> commands)
{
    [commands waitUntilCompleted];
    return commands.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

bm_status bm_gpu_load_run(bm_gpu_load *load, uint64_t duration_ns)
{
    if (load == NULL) {
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLCommandQueue> queue = (__bridge id<MTLCommandQueue>)load->queue;
        id<MTLComputePipelineState> pipeline =
            (__bridge id<MTLComputePipelineState>)load->pipeline;
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)load->buffer;

        uint64_t end = bm_cpu_now_ns() + duration_ns;
        id<MTLCommandBuffer> previous = nil;
        bm_status status = BM_OK;
        while (status == BM_OK && bm_cpu_now_ns() < end) {
            id<MTLCommandBuffer> commands = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder =
                [commands computeCommandEncoder];
            [encoder setComputePipelineState:pipeline];
            [encoder setBuffer:buffer offset:0 atIndex:0];
            [encoder dispatchThreads:MTLSizeMake(LOAD_THREADS, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [encoder endEncoding];
            [commands commit];
            if (previous != nil) {
                status = wait_for(previous);
            }
            previous = commands;
        }
        if (previous != nil && wait_for(previous) != BM_OK) {
            status = BM_ERR_GPU;
        }
        return status;
    }
}

void bm_gpu_load_free(bm_gpu_load *load)
{
    if (load == NULL) {
        return;
    }
    CFRelease(load->queue);
    CFRelease(load->pipeline);
    CFRelease(load->buffer);
    free(load);
}
