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

// Reads bytes (a multiple of 512) from buf passes times with four-register
// streaming loads, adding each group into ZA, and returns the bytes read.
uint64_t bm_sme_peak_load(const float *buf, size_t bytes, uint32_t passes,
                          float *sink);

// Enters and leaves streaming mode and does nothing else, without and with ZA
// turned on, for timing the mode switch.
void bm_sme_enter_exit(void);
void bm_sme_enter_exit_za(void);

#endif
