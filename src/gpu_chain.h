// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GPU_CHAIN_H
#define BAREMETAL_GPU_CHAIN_H

#import <Metal/Metal.h>

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>
#include <baremetal/timing.h>

#include "gpu_submit.h"

// A chain of elementwise float32 ops over n values, each op one of four applied
// in this order, so op i is bm_chain_op_at(i): add y, multiply by y, fma of
// (a * c + y), max of (c, y). Every op is a single rounded float32 operation,
// so the sequence has one exact answer and every way of running it must
// reproduce the same bits.
enum { BM_CHAIN_OPS = 4 };

unsigned bm_chain_op_at(unsigned index);

// How a chain is run: one kernel that applies every op to each element in
// registers, or one dispatch per op in one command buffer.
typedef enum bm_chain_mode {
    BM_CHAIN_FUSED = 0,
    BM_CHAIN_ENCODED = 1,
} bm_chain_mode;

#define BM_CHAIN_MODE_COUNT 2

// "fused" or "encoded"; null for anything else.
const char *bm_chain_mode_name(bm_chain_mode mode);

// The Metal source the chain of dispatches compiles, and the ops per element it
// applies. The fused kernel's source is written for the chain's op count, one
// statement per op, so it is not this string.
extern const char bm_chain_source[];

// The exact answer for a chain: x[i] through every op against y[i], in float32,
// with the fma single-rounded as the kernel's fma is. n elements.
void bm_chain_reference(const float *x, const float *y, size_t n, unsigned ops,
                        float a, float *out);

// The scalar a chain multiplies by in its fma steps.
#define BM_CHAIN_A 0.75f

// One chain's buffers and pipelines, made once and run any number of times.
// Owns its values, so the caller reads them here.
typedef struct bm_chain bm_chain;

// Prepares a chain of ops ops over n values on submit's device: x filled with
// bm_apple_fill-like values, y likewise, every buffer shared so the caller can
// read the result straight after a run. ops must be at least 1 and at most 64,
// n at least 1. Returns BM_OK, BM_ERR_ARG for a null argument or a count out of
// range, BM_ERR_METAL with the reason in message when Metal refuses a pipeline
// or a pipeline, or BM_ERR_MEMORY.
bm_status bm_chain_open(bm_submit *submit, unsigned ops, size_t n,
                        bm_chain **out, char *message, size_t message_size);

// Releases chain and everything it holds. Accepts null.
void bm_chain_close(bm_chain *chain);

// Runs one call of mode through submit, waiting as completion says, and fills
// out with its four times. Returns what bm_submit_run returns, plus BM_ERR_ARG
// for a mode chain does not hold.
bm_status bm_chain_run(bm_chain *chain, bm_chain_mode mode,
                       bm_submit_completion completion, bm_gpu_timing *out);

// Fills the output buffer with NaN, so a call that runs nothing cannot pass a
// check on the previous call's answer. The test uses it between modes.
void bm_chain_invalidate(bm_chain *chain);

// The chain's inputs and the output of one call of mode, read after a run.
const float *bm_chain_x(const bm_chain *chain);
const float *bm_chain_y(const bm_chain *chain);
const float *bm_chain_output(const bm_chain *chain, bm_chain_mode mode);

// The ops of a mode's one call, and the bytes it must move at least: the fused
// kernel reads x and y once and writes the output once, where a chain of
// dispatches moves the running value in and out once per op.
unsigned bm_chain_ops(const bm_chain *chain);
double bm_chain_bytes(const bm_chain *chain, bm_chain_mode mode);

// A batch: jobs independent chains of n values each through the same ops, run in
// one dispatch and so in one round trip. A caller with many small problems pays
// one launch instead of one each, which is the whole of what it buys: the
// kernels are the same arithmetic as a chain's, so its answers are the same bits.
//
// Every job's values sit stride values after the last job's in one packed
// buffer, x and y alike, and the output is packed the same way, so jobs[j] is at
// values + (size_t)j * stride. A stride of n packs them with no padding; a
// larger one lets a caller keep a job on a page or an aligned slab.
typedef struct bm_chain_batch bm_chain_batch;

// Prepares jobs chains of ops ops over n values each, packed stride values
// apart, with stride 0 for no padding. x is filled with bm_apple_fill values and
// y likewise, every buffer shared. ops must be 1 to 64, jobs at least 1, n at
// least 1, stride 0 or at least n, and jobs times stride must fit in size_t.
// Returns BM_OK, BM_ERR_ARG for an argument out of range, BM_ERR_METAL with the
// reason in message when Metal refuses the pipeline, or BM_ERR_MEMORY.
bm_status bm_chain_batch_open(bm_submit *submit, unsigned jobs, size_t n,
                              size_t stride, unsigned ops,
                              bm_chain_batch **out, char *message,
                              size_t message_size);

// Releases batch and everything it holds. Accepts null.
void bm_chain_batch_close(bm_chain_batch *batch);

// Runs the batch through submit, waiting as completion says, and fills out with
// its four times. Returns what bm_submit_run returns, or BM_ERR_ARG for a null
// batch.
bm_status bm_chain_batch_run(bm_chain_batch *batch,
                             bm_submit_completion completion,
                             bm_gpu_timing *out);

// Fills the output with NaN, so a call that runs nothing cannot pass a check on
// the previous call's answer.
void bm_chain_batch_invalidate(bm_chain_batch *batch);

// The packed inputs and the output, jobs times stride values each: a caller
// reads job j of the output from values + j * stride.
const float *bm_chain_batch_x(const bm_chain_batch *batch);
const float *bm_chain_batch_y(const bm_chain_batch *batch);
const float *bm_chain_batch_output(const bm_chain_batch *batch);

unsigned bm_chain_batch_ops(const bm_chain_batch *batch);
unsigned bm_chain_batch_jobs(const bm_chain_batch *batch);
size_t bm_chain_batch_n(const bm_chain_batch *batch);
size_t bm_chain_batch_stride(const bm_chain_batch *batch);

// The bytes one call must move at least: every job's x and y read once and its
// output written once, without the padding.
double bm_chain_batch_bytes(const bm_chain_batch *batch);

// The exact answer for a packed batch, the same chain's arithmetic run job by
// job on the CPU. jobs times stride values of x, y and out.
void bm_chain_batch_reference(const float *x, const float *y, size_t jobs,
                              size_t n, size_t stride, unsigned ops, float a,
                              float *out);

#endif
