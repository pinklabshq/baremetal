// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SME_PEAK_H
#define BAREMETAL_SME_PEAK_H

#include <stddef.h>
#include <stdint.h>

// Streaming-mode loops that measure the matrix engine's ceilings. Each one runs
// a fixed instruction mix and returns the work it did, so the caller divides
// by the time it measured. None of them reads memory except bm_sme_peak_load.
// These measure the tool's ceilings, so they sit in the tool rather than in
// the library, which exports no measurement hooks.

typedef enum bm_sme_peak_kind {
    // FMOPA za.s with float32 inputs: 16 x 16 fused multiply-adds each.
    BM_SME_PEAK_FMOPA_F32 = 0,
    // FMOPA za.s with float16 inputs, widening: 16 x 16 x 2 each.
    BM_SME_PEAK_FMOPA_F16,
    // BFMOPA za.s with bfloat16 inputs, widening: 16 x 16 x 2 each.
    BM_SME_PEAK_FMOPA_BF16,
    // FMLA on streaming z registers: 16 each, twelve independent sums.
    BM_SME_PEAK_VFMA,
    // FMLA za.s[w, i, vgx4]: four ZA rows of 16, 64 each.
    BM_SME_PEAK_ZAFMA,
    BM_SME_PEAK_KIND_COUNT
} bm_sme_peak_kind;

// The fused multiply-adds one call of bm_sme_peak_run does per iteration.
uint64_t bm_sme_peak_fmas_per_iter(bm_sme_peak_kind kind);

// Runs iters iterations of kind's loop with tiles independent accumulators
// (1, 2 or 4 ZA tiles for the FMOPA kinds; ignored otherwise) and returns the
// fused multiply-adds done. A result that depends on every instruction goes
// to *sink so none can be dropped.
uint64_t bm_sme_peak_run(bm_sme_peak_kind kind, uint32_t tiles,
                         uint64_t iters, float *sink);

// Variants of the square product's inner loop over packed panels: four outer
// products a k step from two vectors of A and two of B, with no copy of A, no
// pack of B and no move of C, so the only thing measured is the loop's own
// issue rate. Every variant but the peak one reads 32 floats of each panel a
// step, and the panels are read again on every pass, so the loop sees them
// from the cache a product sees them from.
typedef enum bm_sme_loop_kind {
    // The four outer products from registers the call loaded once: what the
    // engine does with no load in the loop at all.
    BM_SME_LOOP_PEAK = 0,
    // One four-register load of each panel a pair, used straight away.
    BM_SME_LOOP_PAIR,
    // Two sets of registers take turns, so a pair's loads go out eight outer
    // products before they are read.
    BM_SME_LOOP_TURNS2,
    // Two-register loads, one k step a pair: four loads for four outer
    // products instead of two.
    BM_SME_LOOP_X2,
    // Three sets take turns: twelve outer products of lead.
    BM_SME_LOOP_TURNS3,
    // Four sets take turns: sixteen.
    BM_SME_LOOP_TURNS4,
    // One vector of A against four of B, A packed 16 floats a step and B 64.
    BM_SME_LOOP_WIDE,
    // A read out of a ZA staging tile instead of by load, which leaves three
    // tiles for C and three outer products a step.
    BM_SME_LOOP_STAGE,
    BM_SME_LOOP_KIND_COUNT
} bm_sme_loop_kind;

// The outer products one k step of kind does: four for every variant but the
// staged one, which has three tiles.
uint32_t bm_sme_loop_outer(bm_sme_loop_kind kind);

// Runs steps k steps of kind's loop over the packed panels ap and bp and
// returns the fused multiply-adds done. steps is clipped to a multiple of 24,
// which every variant's loop covers exactly; six and eight k steps are the
// coarsest turns here. A result that depends on every instruction goes to
// *sink, so none can be dropped.
uint64_t bm_sme_loop_run(bm_sme_loop_kind kind, const float *ap, const float *bp,
                         uint64_t steps, float *sink);

// Reads bytes (a multiple of 512) from buf passes times with four-register
// streaming loads, adding each group into ZA, and returns the bytes read.
uint64_t bm_sme_peak_load(const float *buf, size_t bytes, uint32_t passes,
                          float *sink);

// Enters and leaves streaming mode and does nothing else, without and with ZA
// turned on, for timing the mode switch.
void bm_sme_enter_exit(void);
void bm_sme_enter_exit_za(void);

#endif
