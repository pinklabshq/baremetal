// SPDX-License-Identifier: Apache-2.0
#include <CoreFoundation/CoreFoundation.h>

#include <errno.h>
#include <fcntl.h>
#include <libproc.h>
#include <limits.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <baremetal/clocks.h>

extern char **environ;

static CFTypeRef lookup(CFTypeRef dictionary, const char *key)
{
    if (dictionary == NULL || CFGetTypeID(dictionary) != CFDictionaryGetTypeID()) {
        return NULL;
    }
    CFStringRef name =
        CFStringCreateWithCString(NULL, key, kCFStringEncodingUTF8);
    if (name == NULL) {
        return NULL;
    }
    CFTypeRef value = CFDictionaryGetValue(dictionary, name);
    CFRelease(name);
    return value;
}

static int number_value(CFTypeRef value, CFNumberType type, void *out)
{
    return value != NULL && CFGetTypeID(value) == CFNumberGetTypeID() &&
           CFNumberGetValue(value, type, out);
}

// Fills out from the plist's top-level dictionary. Returns 0 when a key is
// missing or holds the wrong type.
static int read_power(CFTypeRef top, bm_cpu_power *out)
{
    long long elapsed = 0;
    long long energy = 0;
    CFTypeRef processor = lookup(top, "processor");
    if (!number_value(lookup(top, "elapsed_ns"), kCFNumberLongLongType,
                      &elapsed) ||
        !number_value(lookup(processor, "cpu_energy"), kCFNumberLongLongType,
                      &energy) ||
        elapsed < 0 || energy < 0) {
        return 0;
    }
    out->elapsed_ns = (uint64_t)elapsed;
    out->cpu_energy_mj = (uint64_t)energy;

    CFTypeRef clusters = lookup(processor, "clusters");
    if (clusters == NULL || CFGetTypeID(clusters) != CFArrayGetTypeID()) {
        return 0;
    }
    CFIndex count = CFArrayGetCount(clusters);
    if (count > BM_CLOCKS_MAX_CLUSTERS) {
        return 0;
    }
    for (CFIndex i = 0; i < count; i++) {
        CFTypeRef cluster = CFArrayGetValueAtIndex(clusters, i);
        CFTypeRef name = lookup(cluster, "name");
        double hz = 0;
        if (name == NULL || CFGetTypeID(name) != CFStringGetTypeID() ||
            !CFStringGetCString(name, out->clusters[i].name,
                                sizeof out->clusters[i].name,
                                kCFStringEncodingUTF8) ||
            !number_value(lookup(cluster, "freq_hz"), kCFNumberDoubleType,
                          &hz)) {
            return 0;
        }
        out->clusters[i].mhz = hz / 1e6;
    }
    out->cluster_count = (size_t)count;
    return 1;
}

bm_status bm_powermetrics_parse(const void *bytes, size_t length,
                                bm_cpu_power *out)
{
    if (bytes == NULL || out == NULL) {
        return BM_ERR_ARG;
    }
    memset(out, 0, sizeof *out);

    // powermetrics ends each sample with a NUL, which no property list holds.
    const void *nul = memchr(bytes, '\0', length);
    if (nul != NULL) {
        length = (size_t)((const char *)nul - (const char *)bytes);
    }
    if (length == 0 || length > LONG_MAX) {
        return BM_ERR_FORMAT;
    }

    CFDataRef data = CFDataCreate(NULL, bytes, (CFIndex)length);
    if (data == NULL) {
        return BM_ERR_MEMORY;
    }
    CFPropertyListRef list = CFPropertyListCreateWithData(
        NULL, data, kCFPropertyListImmutable, NULL, NULL);
    CFRelease(data);
    if (list == NULL) {
        return BM_ERR_FORMAT;
    }
    int ok = read_power(list, out);
    CFRelease(list);
    if (!ok) {
        memset(out, 0, sizeof *out);
        return BM_ERR_FORMAT;
    }
    return BM_OK;
}

void bm_clocks_set_cpu_power(bm_clock_snapshot *snapshot,
                             const bm_cpu_power *power)
{
    if (snapshot == NULL || power == NULL) {
        return;
    }
    snapshot->has_cpu_energy = 1;
    snapshot->cpu_energy_nj = power->cpu_energy_mj * 1000000u;
    snapshot->cpu_energy_reason[0] = '\0';
    snapshot->cpu_mhz_count = power->cluster_count;
    memcpy(snapshot->cpu_mhz, power->clusters,
           power->cluster_count * sizeof power->clusters[0]);
}

#define SUDO_PATH "/usr/bin/sudo"
#define POWERMETRICS_PATH "/usr/bin/powermetrics"

// How long sudo may take to either refuse or start powermetrics. A refusal
// takes milliseconds; the limit keeps one reported within 5 s however long the
// interval is.
#define START_LIMIT_MS 3000

static void set_message(char *message, size_t size, const char *format,
                        const char *text)
{
    if (message != NULL && size > 0) {
        snprintf(message, size, format, text);
    }
}

static uint64_t now_ms(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (uint64_t)now.tv_sec * 1000u + (uint64_t)now.tv_nsec / 1000000u;
}

// Whether pid or a descendant of it, at most depth levels down, runs path.
// sudo either becomes the command or runs it as a child.
static int runs(pid_t pid, const char *path, int depth)
{
    char found[PROC_PIDPATHINFO_MAXSIZE];
    if (proc_pidpath(pid, found, sizeof found) > 0 && strcmp(found, path) == 0) {
        return 1;
    }
    if (depth == 0) {
        return 0;
    }
    pid_t children[16];
    int count = proc_listchildpids(pid, children, (int)sizeof children);
    if (count > (int)(sizeof children / sizeof children[0])) {
        count = (int)(sizeof children / sizeof children[0]);
    }
    for (int i = 0; i < count; i++) {
        if (runs(children[i], path, depth - 1)) {
            return 1;
        }
    }
    return 0;
}

// Whether pid has ended, without reaping it, so bm_power_finish can still read
// how it ended. *failed says whether it ended other than by exiting with 0.
static int has_ended(pid_t pid, int *failed)
{
    siginfo_t info;
    memset(&info, 0, sizeof info);
    if (waitid(P_PID, (id_t)pid, &info, WEXITED | WNOHANG | WNOWAIT) != 0) {
        *failed = 1;
        return errno != EINTR;
    }
    *failed = info.si_code != CLD_EXITED || info.si_status != 0;
    return info.si_pid == pid;
}

// Waits until sudo has started powermetrics or has ended. A sudo that ended
// with an error is finished here, so a refusal is reported before the interval
// rather than after it.
static bm_status await_start(bm_power_run *run, char *message,
                             size_t message_size)
{
    uint64_t deadline = now_ms() + START_LIMIT_MS;
    struct timespec pause = {0, 1000000L};
    for (;;) {
        int failed = 0;
        if (has_ended(run->pid, &failed)) {
            if (!failed) {
                return BM_OK;
            }
            bm_cpu_power ignored;
            bm_status status =
                bm_power_finish(run, &ignored, message, message_size);
            return status == BM_OK ? BM_ERR_READ : status;
        }
        if (runs(run->pid, POWERMETRICS_PATH, 2)) {
            return BM_OK;
        }
        if (now_ms() >= deadline) {
            // Closing the pipes first means a powermetrics that starts late
            // dies on its first write instead of holding this up.
            close(run->out_fd);
            close(run->err_fd);
            kill(run->pid, SIGKILL);
            while (waitpid(run->pid, NULL, 0) < 0 && errno == EINTR) {
            }
            run->pid = -1;
            run->out_fd = -1;
            run->err_fd = -1;
            if (message != NULL && message_size > 0) {
                snprintf(message, message_size,
                         "sudo neither ran powermetrics nor exited within "
                         "%d ms",
                         START_LIMIT_MS);
            }
            return BM_ERR_PRIVILEGE;
        }
        nanosleep(&pause, NULL);
    }
}

bm_status bm_power_start(uint32_t interval_ms, bm_power_run *run,
                         char *message, size_t message_size)
{
    set_message(message, message_size, "%s", "");
    if (run == NULL || interval_ms == 0) {
        return BM_ERR_ARG;
    }
    run->pid = -1;
    run->out_fd = -1;
    run->err_fd = -1;

    char interval[16];
    snprintf(interval, sizeof interval, "%u", interval_ms);
    char *argv[] = {SUDO_PATH,    "-n",        POWERMETRICS_PATH,
                    "--samplers", "cpu_power", "-f",
                    "plist",      "-i",        interval,
                    "-n",         "1",         NULL};

    int out_pipe[2];
    int err_pipe[2];
    if (pipe(out_pipe) != 0) {
        set_message(message, message_size, "cannot make a pipe: %s",
                    strerror(errno));
        return BM_ERR_UNSUPPORTED;
    }
    if (pipe(err_pipe) != 0) {
        set_message(message, message_size, "cannot make a pipe: %s",
                    strerror(errno));
        close(out_pipe[0]);
        close(out_pipe[1]);
        return BM_ERR_UNSUPPORTED;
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
        set_message(message, message_size, SUDO_PATH ": %s",
                    strerror(failed));
        close(out_pipe[0]);
        close(err_pipe[0]);
        return BM_ERR_UNSUPPORTED;
    }
    run->pid = pid;
    run->out_fd = out_pipe[0];
    run->err_fd = err_pipe[0];
    return await_start(run, message, message_size);
}

struct buffer {
    char *bytes;
    size_t length;
    size_t capacity;
};

// Reads what fd holds into buffer. Returns 1 at end of file, 0 when more may
// come, and -1 on an error.
static int drain(int fd, struct buffer *buffer)
{
    if (buffer->capacity - buffer->length < 4096) {
        size_t capacity = buffer->capacity == 0 ? 65536 : buffer->capacity * 2;
        char *grown = realloc(buffer->bytes, capacity);
        if (grown == NULL) {
            return -1;
        }
        buffer->bytes = grown;
        buffer->capacity = capacity;
    }
    ssize_t got = read(fd, buffer->bytes + buffer->length,
                       buffer->capacity - buffer->length - 1);
    if (got < 0) {
        return errno == EINTR || errno == EAGAIN ? 0 : -1;
    }
    buffer->length += (size_t)got;
    buffer->bytes[buffer->length] = '\0';
    return got == 0;
}

bm_status bm_power_finish(bm_power_run *run, bm_cpu_power *power,
                          char *message, size_t message_size)
{
    if (message != NULL && message_size > 0) {
        message[0] = '\0';
    }
    if (run == NULL || power == NULL || run->pid <= 0) {
        return BM_ERR_ARG;
    }

    // Both pipes are read together, so a child that fills one while this
    // waits on the other cannot stall.
    struct buffer out = {NULL, 0, 0};
    struct buffer err = {NULL, 0, 0};
    struct pollfd fds[2] = {{run->out_fd, POLLIN, 0}, {run->err_fd, POLLIN, 0}};
    struct buffer *buffers[2] = {&out, &err};
    int open_count = 2;
    int broken = 0;
    while (open_count > 0 && !broken) {
        if (poll(fds, 2, -1) < 0) {
            if (errno == EINTR) {
                continue;
            }
            broken = 1;
            break;
        }
        for (int i = 0; i < 2; i++) {
            if (fds[i].fd < 0 || fds[i].revents == 0) {
                continue;
            }
            int ended = drain(fds[i].fd, buffers[i]);
            if (ended < 0) {
                broken = 1;
            } else if (ended) {
                close(fds[i].fd);
                fds[i].fd = -1;
                open_count--;
            }
        }
    }
    for (int i = 0; i < 2; i++) {
        if (fds[i].fd >= 0) {
            close(fds[i].fd);
        }
    }

    int wait_status = 0;
    while (waitpid(run->pid, &wait_status, 0) < 0 && errno == EINTR) {
    }
    run->pid = -1;
    run->out_fd = -1;
    run->err_fd = -1;

    bm_status status = BM_OK;
    if (broken) {
        status = BM_ERR_READ;
    } else if (!WIFEXITED(wait_status) || WEXITSTATUS(wait_status) != 0) {
        const char *text = err.length > 0 ? err.bytes : "";
        status = strncmp(text, "sudo:", 5) == 0 ? BM_ERR_PRIVILEGE : BM_ERR_READ;
        if (message != NULL && message_size > 0) {
            snprintf(message, message_size, "%.*s",
                     (int)strcspn(text, "\n"), text);
        }
    } else {
        status = bm_powermetrics_parse(out.bytes != NULL ? out.bytes : "",
                                       out.length, power);
    }
    free(out.bytes);
    free(err.bytes);
    return status;
}
