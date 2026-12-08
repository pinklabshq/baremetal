// SPDX-License-Identifier: Apache-2.0
// Loaded into bm with DYLD_INSERT_LIBRARIES, this replaces every posix_spawn
// of /usr/bin/sudo, so the refusal path can run on a machine whose sudo rules
// would let the real command through. It writes sudo's arguments, one per
// line, to the file BM_FAKE_SUDO_LOG names. With BM_FAKE_SUDO=fail the spawn
// fails with EPERM. Otherwise a shell stands in for sudo: given -n among sudo's
// own options it refuses as sudo -n does, or with BM_FAKE_SUDO=hang neither
// runs the command nor exits for a minute, as a sudo stuck on a lookup would;
// without -n it prompts and waits as sudo would for a password.
#include <errno.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void log_arguments(char *const argv[])
{
    const char *path = getenv("BM_FAKE_SUDO_LOG");
    FILE *log = path != NULL ? fopen(path, "w") : NULL;
    if (log == NULL) {
        return;
    }
    for (int i = 0; argv[i] != NULL; i++) {
        fprintf(log, "%s\n", argv[i]);
    }
    fclose(log);
}

static int fake_spawn(pid_t *pid, const char *path,
                      const posix_spawn_file_actions_t *actions,
                      const posix_spawnattr_t *attributes, char *const argv[],
                      char *const envp[])
{
    if (path == NULL || strcmp(path, "/usr/bin/sudo") != 0) {
        return posix_spawn(pid, path, actions, attributes, argv, envp);
    }
    log_arguments(argv);
    const char *mode = getenv("BM_FAKE_SUDO");
    if (mode != NULL && strcmp(mode, "fail") == 0) {
        return EPERM;
    }

    int never_prompts = 0;
    for (int i = 1; argv[i] != NULL && argv[i][0] == '-'; i++) {
        if (strcmp(argv[i], "-n") == 0) {
            never_prompts = 1;
        }
    }
    char *refuse[] = {"/bin/sh", "-c",
                      "echo 'sudo: a password is required' >&2; exit 1", NULL};
    char *hang[] = {"/bin/sh", "-c", "exec sleep 60", NULL};
    char *prompt[] = {"/bin/sh", "-c",
                      "printf 'Password:' >&2; sleep 20; exit 1", NULL};
    char **script = prompt;
    if (never_prompts) {
        script = mode != NULL && strcmp(mode, "hang") == 0 ? hang : refuse;
    }
    return posix_spawn(pid, "/bin/sh", actions, attributes, script, envp);
}

__attribute__((used, section("__DATA,__interpose"))) static const struct {
    const void *replacement;
    const void *original;
} interposers[] = {{(const void *)fake_spawn, (const void *)posix_spawn}};
