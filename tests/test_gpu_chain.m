// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gpu_chain.h"
#include "gpu_submit.h"

// The reference is the chain every way of running one must reproduce, so it is
// checked against arithmetic done by hand before any GPU is asked for it.
static int check_reference(void)
{
    float x[4] = {1.0f, -2.0f, 0.5f, 3.0f};
    float y[4] = {0.25f, 0.5f, -1.5f, 1.0f};
    float out[4];
    bm_chain_reference(x, y, 4, 4, BM_CHAIN_A, out);
    for (int i = 0; i < 4; i++) {
        // add, multiply, fma, then the larger of the running value and y.
        float want = x[i] + y[i];
        want = want * y[i];
        want = fmaf(BM_CHAIN_A, want, y[i]);
        want = fmaxf(want, y[i]);
        if (memcmp(&out[i], &want, sizeof want) != 0) {
            fprintf(stderr, "reference: element %d is %.9g, want %.9g\n", i,
                    (double)out[i], (double)want);
            return 0;
        }
    }
    for (unsigned index = 0; index < 9; index++) {
        if (bm_chain_op_at(index) != index % 4) {
            fprintf(stderr, "reference: op %u is %u\n", index,
                    bm_chain_op_at(index));
            return 0;
        }
    }
    return 1;
}

// A call's own clock must run forwards, and its GPU stamps, when the machine
// gives them at all, must sit inside it in order. A kernel that finishes inside
// one timestamp leaves both zero, which says nothing about ordering.
static int check_times(const char *what, const bm_gpu_timing *timing)
{
    if (timing->completed_ns <= timing->commit_ns) {
        fprintf(stderr, "%s: the call took no time\n", what);
        return 0;
    }
    if (timing->gpu_start_ns != 0 && timing->gpu_end_ns != 0 &&
        (timing->commit_ns > timing->gpu_start_ns ||
         timing->gpu_start_ns > timing->gpu_end_ns ||
         timing->gpu_end_ns > timing->completed_ns)) {
        fprintf(stderr, "%s: the four times are out of order\n", what);
        return 0;
    }
    return 1;
}

// Every way of running the chain must produce the reference answer bit for bit,
// with both ways of waiting, and the pipeline cache must hand back the pipeline
// it built rather than compile another.
static int check_chain(unsigned ops, size_t n)
{
    char message[256] = "";
    bm_submit *submit = NULL;
    bm_status status = bm_submit_open(&submit, message, sizeof message);
    if (status != BM_OK) {
        fprintf(stderr, "chain %u: submit path: %s\n", ops, message);
        return 0;
    }
    id<MTLComputePipelineState> first =
        bm_submit_pipeline(submit, bm_chain_source, "chain_op", message,
                           sizeof message);
    id<MTLComputePipelineState> again =
        bm_submit_pipeline(submit, bm_chain_source, "chain_op", message,
                           sizeof message);
    if (first == nil || first != again) {
        fprintf(stderr, "chain %u: the pipeline cache compiled twice: %s\n",
                ops, message);
        bm_submit_close(submit);
        return 0;
    }

    bm_chain *chain = NULL;
    status = bm_chain_open(submit, ops, n, &chain, message, sizeof message);
    if (status != BM_OK) {
        fprintf(stderr, "chain %u: %s\n", ops, message);
        bm_submit_close(submit);
        return 0;
    }
    float *want = malloc(n * sizeof(float));
    if (want == NULL) {
        bm_chain_close(chain);
        bm_submit_close(submit);
        return 0;
    }
    bm_chain_reference(bm_chain_x(chain), bm_chain_y(chain), n, ops, BM_CHAIN_A,
                       want);

    int ok = 1;
    for (int mode = 0; ok && mode < BM_CHAIN_MODE_COUNT; mode++) {
        for (int how = 0; ok && how < BM_SUBMIT_COMPLETION_COUNT; how++) {
            // A mode that dispatches nothing would otherwise pass on the
            // previous mode's answer, which is the same bits.
            bm_chain_invalidate(chain);
            bm_gpu_timing timing;
            status = bm_chain_run(chain, (bm_chain_mode)mode,
                                  (bm_submit_completion)how, &timing);
            if (status != BM_OK) {
                fprintf(stderr, "chain %u %s/%s: %s\n", ops,
                        bm_chain_mode_name((bm_chain_mode)mode),
                        bm_submit_completion_name((bm_submit_completion)how),
                        bm_status_str(status));
                ok = 0;
                break;
            }
            if (!check_times(bm_chain_mode_name((bm_chain_mode)mode), &timing)) {
                ok = 0;
                break;
            }
            const float *got = bm_chain_output(chain, (bm_chain_mode)mode);
            uint64_t differ = 0;
            for (size_t i = 0; i < n; i++) {
                differ += memcmp(&got[i], &want[i], sizeof want[i]) != 0;
            }
            if (differ != 0) {
                fprintf(stderr, "chain %u %s/%s: %llu of %zu differ\n", ops,
                        bm_chain_mode_name((bm_chain_mode)mode),
                        bm_submit_completion_name((bm_submit_completion)how),
                        (unsigned long long)differ, n);
                ok = 0;
            }
        }
    }
    free(want);
    bm_chain_close(chain);
    bm_submit_close(submit);
    return ok;
}

// Every way of running a batch must produce the reference answer bit for bit,
// with both ways of waiting: jobs chains of n values, packed stride apart, run
// in one dispatch. The reference runs the same chain job by job on the CPU.
// unretained runs the batch from command buffers that hold no references to
// its buffers and pipeline, which the batch keeps alive itself.
static int check_batch(unsigned jobs, size_t n, size_t stride, unsigned ops,
                       int unretained)
{
    char message[256] = "";
    bm_submit *submit = NULL;
    bm_status status = bm_submit_open(&submit, message, sizeof message);
    if (status != BM_OK) {
        fprintf(stderr, "batch %ux%zu: submit path: %s\n", jobs, n, message);
        return 0;
    }
    bm_submit_set_unretained(submit, unretained);
    if (bm_submit_unretained(submit) != (unretained != 0)) {
        fprintf(stderr, "batch %ux%zu: unretained flag not kept\n", jobs, n);
        bm_submit_close(submit);
        return 0;
    }
    bm_chain_batch *batch = NULL;
    status = bm_chain_batch_open(submit, jobs, n, stride, ops, &batch, message,
                                 sizeof message);
    if (status != BM_OK) {
        fprintf(stderr, "batch %ux%zu ops %u: %s\n", jobs, n, ops, message);
        bm_submit_close(submit);
        return 0;
    }
    size_t values = (size_t)jobs * bm_chain_batch_stride(batch);
    float *want = malloc(values * sizeof(float));
    if (want == NULL) {
        bm_chain_batch_close(batch);
        bm_submit_close(submit);
        return 0;
    }
    bm_chain_batch_reference(bm_chain_batch_x(batch), bm_chain_batch_y(batch),
                             jobs, n, bm_chain_batch_stride(batch), ops,
                             BM_CHAIN_A, want);

    int ok = 1;
    for (int how = 0; ok && how < BM_SUBMIT_COMPLETION_COUNT; how++) {
        bm_chain_batch_invalidate(batch);
        bm_gpu_timing timing;
        status = bm_chain_batch_run(batch, (bm_submit_completion)how, &timing);
        if (status != BM_OK) {
            fprintf(stderr, "batch %ux%zu %s: %s\n", jobs, n,
                    bm_submit_completion_name((bm_submit_completion)how),
                    bm_status_str(status));
            ok = 0;
            break;
        }
        if (!check_times("batch", &timing)) {
            ok = 0;
            break;
        }
        const float *got = bm_chain_batch_output(batch);
        uint64_t differ = 0;
        // Only a job's own values: the padding between jobs is never written,
        // so it must still hold the NaN the invalidate put there.
        for (size_t job = 0; job < jobs; job++) {
            size_t at = job * bm_chain_batch_stride(batch);
            for (size_t i = 0; i < n; i++) {
                differ += memcmp(&got[at + i], &want[at + i], sizeof want[0]) !=
                          0;
            }
            for (size_t i = n; i < bm_chain_batch_stride(batch); i++) {
                differ += !isnan(got[at + i]);
            }
        }
        if (differ != 0) {
            fprintf(stderr, "batch %ux%zu %s: %llu of %zu differ\n", jobs, n,
                    bm_submit_completion_name((bm_submit_completion)how),
                    (unsigned long long)differ, values);
            ok = 0;
        }
    }
    free(want);
    bm_chain_batch_close(batch);
    bm_submit_close(submit);
    return ok;
}

static int check_batch_arguments(void)
{
    bm_submit *submit = NULL;
    char message[128] = "";
    bm_chain_batch *batch = NULL;
    if (bm_submit_open(&submit, message, sizeof message) != BM_OK) {
        return 1; // No device here: the GPU checks are the ones that matter.
    }
    int ok = bm_chain_batch_open(submit, 0, 16, 0, 16, &batch, message,
                                 sizeof message) == BM_ERR_ARG;
    ok = ok && bm_chain_batch_open(submit, 4, 0, 0, 16, &batch, message,
                                   sizeof message) == BM_ERR_ARG;
    ok = ok && bm_chain_batch_open(submit, 4, 16, 15, 16, &batch, message,
                                   sizeof message) == BM_ERR_ARG;
    ok = ok && bm_chain_batch_open(submit, 4, 16, 0, 0, &batch, message,
                                   sizeof message) == BM_ERR_ARG;
    ok = ok && bm_chain_batch_run(NULL, BM_SUBMIT_WAIT,
                                 &(bm_gpu_timing){0}) == BM_ERR_ARG;
    if (!ok) {
        fprintf(stderr, "batch: an out-of-range argument was accepted\n");
    }
    bm_submit_close(submit);
    return ok;
}

static int check_arguments(void)
{
    bm_submit *submit = NULL;
    char message[128] = "";
    bm_chain *chain = NULL;
    if (bm_submit_open(&submit, message, sizeof message) != BM_OK) {
        return 1; // No device here: the GPU checks are the ones that matter.
    }
    int ok = bm_chain_open(submit, 0, 16, &chain, message, sizeof message) ==
             BM_ERR_ARG;
    ok = ok && bm_chain_open(submit, 16, 0, &chain, message, sizeof message) ==
                   BM_ERR_ARG;
    ok = ok && bm_chain_run(NULL, BM_CHAIN_FUSED, BM_SUBMIT_WAIT, &(bm_gpu_timing){0}) ==
                   BM_ERR_ARG;
    if (!ok) {
        fprintf(stderr, "chain: an out-of-range count was accepted\n");
    }
    bm_submit_close(submit);
    return ok;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        int ok = check_chain(1, 1024) && check_chain(5, 1024) &&
                 check_chain(16, 1024) && check_chain(16, 65536) &&
                 check_chain(64, 1024) && check_arguments();
        // Both kernels the batch has: four values a thread when a job starts on
        // a multiple of four, one value a thread otherwise, and each of them
        // with a job whose values do not fill a whole group of four.
        ok = ok && check_batch(2, 1, 0, 1, 0) && check_batch(64, 4096, 0, 16, 0) &&
             check_batch(64, 4096, 0, 16, 1) &&
             check_batch(17, 4093, 0, 16, 0) && check_batch(8, 1000, 1024, 16, 0) &&
             check_batch(5, 999, 1001, 5, 0) && check_batch(1024, 4, 0, 64, 0) &&
             check_batch_arguments();
        return ok ? 0 : 1;
    }
    return check_reference() ? 0 : 1;
}
