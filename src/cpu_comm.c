// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/comm.h>
#include <baremetal/sme.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON wireless baseband and channel coding engine.
// Emits zero SVE instructions outside streaming mode and uses zero Apple
// compute framework calls.

#define COMM_PI 3.14159265358979323846264338327950288
#define COMM_TWO_PI 6.28318530717958647692528676655900576
#define COMM_CPU_SCRATCH_SLOTS 4u
#define COMM_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define COMM_MAX_BUFFER_BYTES ((size_t)4u << 30)
#define COMM_DEFAULT_ALPHA 0.75f
#define COMM_DEFAULT_LLR_CLIP 64.0f
#define COMM_CHOL_EPS 1.0e-24f
#define COMM_CRC11_POLY 0x621u
#define COMM_CRC24C_POLY 0xB2B117u

// ---------------------------------------------------------------------------
// Performance-Core Detection & Bounded Global CPU Scratch Pool (<= 32 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_comm_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_comm_pcores = 1u;

static void detect_comm_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_COMM_MAX_THREADS) cores = BM_COMM_MAX_THREADS;
    if (cores > BM_SME_MAX_THREADS) cores = BM_SME_MAX_THREADS;
    g_comm_pcores = cores;
}

static uint32_t comm_pcores(void)
{
    pthread_once(&g_comm_pcores_once, detect_comm_pcores);
    return g_comm_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint32_t work_items,
                                uint32_t min_per_thread)
{
    uint32_t n = requested == 0u ? comm_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) n = BM_SME_MAX_THREADS;
    if (min_per_thread > 0u) {
        uint32_t cap = work_items / min_per_thread;
        if (cap < 1u) cap = 1u;
        if (n > cap) n = cap;
    }
    if (n > work_items) n = work_items > 0u ? work_items : 1u;
    return n < 1u ? 1u : n;
}

typedef struct comm_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} comm_scratch_slot;

static pthread_mutex_t g_comm_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static comm_scratch_slot g_comm_scratch[COMM_CPU_SCRATCH_SLOTS];
static size_t g_comm_scratch_total = 0u;

static void *comm_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) bytes = 64u;
    *slot_out = -1;
    if (bytes <= COMM_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_comm_scratch_lock);
        for (uint32_t i = 0u; i < COMM_CPU_SCRATCH_SLOTS; i++) {
            if (!g_comm_scratch[i].in_use && g_comm_scratch[i].cap >= bytes) {
                g_comm_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_comm_scratch[i].ptr;
                pthread_mutex_unlock(&g_comm_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < COMM_CPU_SCRATCH_SLOTS; i++) {
            if (!g_comm_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_comm_scratch[i].cap;
                if (g_comm_scratch_total - cur_cap + new_cap <=
                    COMM_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_comm_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_comm_scratch_lock);
                        return NULL;
                    }
                    g_comm_scratch_total =
                        g_comm_scratch_total - cur_cap + new_cap;
                    g_comm_scratch[i].ptr = np;
                    g_comm_scratch[i].cap = new_cap;
                    g_comm_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_comm_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_comm_scratch_lock);
    }
    return malloc(bytes);
}

static void comm_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_comm_scratch_lock);
        g_comm_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_comm_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_comm_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_comm_scratch_lock);
    for (uint32_t i = 0u; i < COMM_CPU_SCRATCH_SLOTS; i++) {
        free(g_comm_scratch[i].ptr);
        g_comm_scratch[i].ptr = NULL;
        g_comm_scratch[i].cap = 0u;
        g_comm_scratch[i].in_use = 0;
    }
    g_comm_scratch_total = 0u;
    pthread_mutex_unlock(&g_comm_scratch_lock);
}

// ---------------------------------------------------------------------------
// Overflow, Aliasing, Atomic Error Merge & Pure Helpers
// ---------------------------------------------------------------------------

static inline int is_pow2_u32(uint32_t x)
{
    return x != 0u && (x & (x - 1u)) == 0u;
}

static inline int mul_ov_sz(size_t a, size_t b, size_t *out)
{
    if (a != 0u && b > SIZE_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline int ptrs_overlap(const void *a, size_t a_bytes, const void *b,
                               size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) return 0;
    const uintptr_t ua = (uintptr_t)a;
    const uintptr_t ub = (uintptr_t)b;
    const uintptr_t ea =
        (ua <= UINTPTR_MAX - a_bytes) ? (ua + a_bytes) : UINTPTR_MAX;
    const uintptr_t eb =
        (ub <= UINTPTR_MAX - b_bytes) ? (ub + b_bytes) : UINTPTR_MAX;
    return ua < eb && ub < ea;
}

static int check_ptr_overlaps(const void *const *outs, const size_t *o_lens,
                              int n_outs, const void *const *ins,
                              const size_t *i_lens, int n_ins)
{
    for (int i = 0; i < n_outs; i++) {
        if (outs[i] == NULL || o_lens[i] == 0u) continue;
        for (int j = i + 1; j < n_outs; j++) {
            if (outs[j] == NULL || o_lens[j] == 0u) continue;
            if (ptrs_overlap(outs[i], o_lens[i], outs[j], o_lens[j])) return 1;
        }
        for (int k = 0; k < n_ins; k++) {
            if (ins[k] == NULL || i_lens[k] == 0u) continue;
            if (ptrs_overlap(outs[i], o_lens[i], ins[k], i_lens[k])) return 1;
        }
    }
    return 0;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline void atomic_record_err(int *err_slot, bm_status st)
{
    if (st == BM_OK) return;
    int cur = __atomic_load_n(err_slot, __ATOMIC_RELAXED);
    for (;;) {
        bm_status next = merge_err((bm_status)cur, st);
        if ((int)next == cur) return;
        if (__atomic_compare_exchange_n(err_slot, &cur, (int)next, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            return;
        }
    }
}

static inline int valid_qam_bits(uint32_t bps)
{
    return bps == 2u || bps == 4u || bps == 6u || bps == 8u || bps == 10u;
}

uint32_t bm_comm_ofdm_pilot_count(uint32_t n_fft, uint32_t pilot_spacing,
                                  uint32_t pilot_offset)
{
    if (n_fft == 0u || pilot_spacing == 0u || pilot_offset >= n_fft ||
        pilot_offset >= pilot_spacing) {
        return 0u;
    }
    return 1u + (n_fft - 1u - pilot_offset) / pilot_spacing;
}

float bm_comm_qam_norm_scale(uint32_t bits_per_sym)
{
    if (!valid_qam_bits(bits_per_sym)) return 0.0f;
    const uint32_t k = 1u << (bits_per_sym >> 1u);
    return (float)sqrt(3.0 / (2.0 * (double)(k * k - 1u)));
}

// ---------------------------------------------------------------------------
// Pure Parameter Validators
// ---------------------------------------------------------------------------

bm_status bm_comm_ofdm_params_check(const bm_comm_ofdm_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    const uint32_t allowed =
        BM_COMM_FLAG_PER_SYMBOL_PILOT | BM_COMM_FLAG_OFDM_RAW_FFT;
    if (params->n_symbols == 0u || params->n_antennas == 0u ||
        !is_pow2_u32(params->n_fft) || params->n_fft < BM_COMM_OFDM_MIN_FFT ||
        params->n_fft > BM_COMM_OFDM_MAX_FFT ||
        params->cp_len >= params->n_fft ||
        params->interp < BM_COMM_INTERP_LINEAR ||
        params->interp > BM_COMM_INTERP_WIENER ||
        params->threads > BM_COMM_MAX_THREADS ||
        (params->flags & ~allowed) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->noise_var) || params->noise_var < 0.0f ||
        !isfinite(params->corr_bw) || params->corr_bw < 0.0f) {
        return BM_ERR_ARG;
    }
    const int raw_fft = (params->flags & BM_COMM_FLAG_OFDM_RAW_FFT) != 0u;
    if (!raw_fft) {
        if (params->pilot_spacing == 0u ||
            params->pilot_spacing > params->n_fft ||
            params->pilot_offset >= params->pilot_spacing ||
            params->pilot_offset >= params->n_fft) {
            return BM_ERR_ARG;
        }
        if (bm_comm_ofdm_pilot_count(params->n_fft, params->pilot_spacing,
                                     params->pilot_offset) == 0u) {
            return BM_ERR_ARG;
        }
        const float bw = params->corr_bw > 0.0f
                             ? params->corr_bw
                             : 1.5f * (float)params->pilot_spacing;
        if (params->interp == BM_COMM_INTERP_WIENER &&
            (!isfinite(1.0f / bw) || !isfinite(1.0f / (bw * bw)))) {
            return BM_ERR_RANGE;
        }
    } else if ((params->flags & BM_COMM_FLAG_PER_SYMBOL_PILOT) != 0u) {
        return BM_ERR_ARG;
    }
    size_t ba = 0u, in_b = 0u, out_b = 0u;
    if (mul_ov_sz((size_t)params->n_symbols, (size_t)params->n_antennas, &ba) ||
        ba > (size_t)UINT32_MAX ||
        mul_ov_sz(ba, (size_t)(params->n_fft + params->cp_len), &in_b) ||
        mul_ov_sz(in_b, 8u, &in_b) ||
        mul_ov_sz(ba, (size_t)params->n_fft, &out_b) ||
        mul_ov_sz(out_b, 8u, &out_b) || in_b > COMM_MAX_BUFFER_BYTES ||
        out_b > COMM_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_comm_qam_params_check(const bm_comm_qam_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    if (params->n_syms == 0u || !valid_qam_bits(params->bits_per_sym) ||
        params->mode < BM_COMM_QAM_LOG_MAP ||
        params->mode > BM_COMM_QAM_MAX_LOG_MAP ||
        params->threads > BM_COMM_MAX_THREADS || params->flags != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->noise_var) || params->noise_var < 0.0f) {
        return BM_ERR_ARG;
    }
    if (params->noise_var > 0.0f && !isfinite(1.0f / params->noise_var)) {
        return BM_ERR_RANGE;
    }
    size_t out_b = 0u;
    if (mul_ov_sz((size_t)params->n_syms, (size_t)params->bits_per_sym,
                  &out_b) ||
        mul_ov_sz(out_b, sizeof(float), &out_b) ||
        out_b > COMM_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_comm_mimo_params_check(const bm_comm_mimo_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    if (params->n_sc == 0u || params->n_tx == 0u ||
        params->n_tx > BM_COMM_MIMO_MAX_DIM || params->n_rx < params->n_tx ||
        params->n_rx > BM_COMM_MIMO_MAX_DIM ||
        params->method < BM_COMM_MIMO_MMSE ||
        params->method > BM_COMM_MIMO_QR_SIC ||
        params->threads > BM_COMM_MAX_THREADS ||
        (params->flags & ~BM_COMM_FLAG_MIMO_UNBIASED) != 0u) {
        return BM_ERR_ARG;
    }
    if (params->method == BM_COMM_MIMO_MMSE && params->sic_qam_bits != 0u) {
        return BM_ERR_ARG;
    }
    if (params->method == BM_COMM_MIMO_QR_SIC) {
        if ((params->flags & BM_COMM_FLAG_MIMO_UNBIASED) != 0u) {
            return BM_ERR_ARG;
        }
        if (params->sic_qam_bits != 0u &&
            !valid_qam_bits(params->sic_qam_bits)) {
            return BM_ERR_ARG;
        }
    }
    if (!isfinite(params->noise_var) || params->noise_var < 0.0f) {
        return BM_ERR_ARG;
    }
    if (params->noise_var > 0.0f && !isfinite(1.0f / params->noise_var)) {
        return BM_ERR_RANGE;
    }
    const uint32_t n_sym = params->n_sym == 0u ? 1u : params->n_sym;
    size_t hb = 0u, yb = 0u, xb = 0u;
    if (mul_ov_sz((size_t)params->n_sc, (size_t)params->n_rx * params->n_tx,
                  &hb) ||
        mul_ov_sz(hb, 8u, &hb) ||
        mul_ov_sz((size_t)params->n_sc, (size_t)n_sym, &yb) ||
        mul_ov_sz(yb, (size_t)params->n_rx * 8u, &yb) ||
        mul_ov_sz((size_t)params->n_sc, (size_t)n_sym, &xb) ||
        mul_ov_sz(xb, (size_t)params->n_tx * 8u, &xb) ||
        hb > COMM_MAX_BUFFER_BYTES || yb > COMM_MAX_BUFFER_BYTES ||
        xb > COMM_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_comm_ldpc_graph_check(const bm_comm_ldpc_graph *graph)
{
    if (graph == NULL) return BM_ERR_ARG;
    if (graph->n_bg_rows == 0u ||
        graph->n_bg_rows > BM_COMM_LDPC_MAX_BG_ROWS ||
        graph->n_bg_cols < 2u ||
        graph->n_bg_cols > BM_COMM_LDPC_MAX_BG_COLS ||
        graph->n_bg_cols <= graph->n_bg_rows || graph->lifting_z == 0u ||
        graph->lifting_z > BM_COMM_LDPC_MAX_Z || graph->n_edges == 0u) {
        return BM_ERR_ARG;
    }
    if (graph->row_ptr == NULL || graph->row_col == NULL ||
        graph->row_shift == NULL || graph->edge_row == NULL ||
        graph->edge_rpos == NULL || graph->col_ptr == NULL ||
        graph->col_edge == NULL) {
        return BM_ERR_ARG;
    }
    if (graph->row_ptr[0] != 0u ||
        graph->row_ptr[graph->n_bg_rows] != graph->n_edges ||
        graph->col_ptr[0] != 0u ||
        graph->col_ptr[graph->n_bg_cols] != graph->n_edges) {
        return BM_ERR_FORMAT;
    }
    uint8_t seen[BM_COMM_LDPC_MAX_BG_COLS];
    uint32_t max_r = 0u;
    for (uint32_t r = 0u; r < graph->n_bg_rows; r++) {
        const uint32_t s = graph->row_ptr[r];
        const uint32_t e = graph->row_ptr[r + 1u];
        if (e <= s || e > graph->n_edges) return BM_ERR_FORMAT;
        if (e - s > max_r) max_r = e - s;
        memset(seen, 0, graph->n_bg_cols);
        for (uint32_t idx = s; idx < e; idx++) {
            const uint32_t c = graph->row_col[idx];
            if (c >= graph->n_bg_cols || seen[c] != 0u ||
                graph->row_shift[idx] >= graph->lifting_z ||
                graph->edge_row[idx] != r ||
                graph->edge_rpos[idx] != (idx - s)) {
                return BM_ERR_FORMAT;
            }
            seen[c] = 1u;
        }
    }
    uint32_t max_c = 0u;
    for (uint32_t c = 0u; c < graph->n_bg_cols; c++) {
        const uint32_t s = graph->col_ptr[c];
        const uint32_t e = graph->col_ptr[c + 1u];
        if (e < s || e > graph->n_edges) return BM_ERR_FORMAT;
        if (e - s > max_c) max_c = e - s;
        for (uint32_t k = s; k < e; k++) {
            const uint32_t eid = graph->col_edge[k];
            if (eid >= graph->n_edges || graph->row_col[eid] != c) {
                return BM_ERR_FORMAT;
            }
        }
    }
    if (graph->max_row_deg != max_r || graph->max_col_deg != max_c) {
        return BM_ERR_FORMAT;
    }
    return BM_OK;
}

bm_status bm_comm_ldpc_params_check(const bm_comm_ldpc_graph *graph,
                                    const bm_comm_ldpc_params *params)
{
    bm_status gst = bm_comm_ldpc_graph_check(graph);
    if (gst != BM_OK) return gst;
    if (params == NULL) return BM_ERR_ARG;
    if (params->batch == 0u || params->max_iters == 0u ||
        params->max_iters > BM_COMM_LDPC_MAX_ITERS ||
        params->method < BM_COMM_LDPC_NMS ||
        params->method > BM_COMM_LDPC_OMS ||
        params->threads > BM_COMM_MAX_THREADS ||
        (params->flags & ~BM_COMM_FLAG_LDPC_EARLY_EXIT) != 0u) {
        return BM_ERR_ARG;
    }
    if (!isfinite(params->alpha) || params->alpha < 0.0f ||
        params->alpha > 2.0f || !isfinite(params->beta) ||
        params->beta < 0.0f || !isfinite(params->llr_clip) ||
        params->llr_clip < 0.0f) {
        return BM_ERR_ARG;
    }
    const size_t n_code = (size_t)graph->n_bg_cols * (size_t)graph->lifting_z;
    size_t llr_b = 0u;
    if (mul_ov_sz((size_t)params->batch, n_code, &llr_b) ||
        mul_ov_sz(llr_b, sizeof(float), &llr_b) ||
        llr_b > COMM_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_comm_polar_params_check(const bm_comm_polar_params *params)
{
    if (params == NULL) return BM_ERR_ARG;
    if (params->batch == 0u || !is_pow2_u32(params->n_bits) ||
        params->n_bits < BM_COMM_POLAR_MIN_N ||
        params->n_bits > BM_COMM_POLAR_MAX_N ||
        !is_pow2_u32(params->list_size) ||
        params->list_size > BM_COMM_POLAR_MAX_L ||
        params->f_mode < BM_COMM_POLAR_MINSUM ||
        params->f_mode > BM_COMM_POLAR_EXACT_F ||
        params->crc_kind < BM_COMM_CRC_NONE ||
        params->crc_kind > BM_COMM_CRC_24C ||
        params->threads > BM_COMM_MAX_THREADS || params->flags != 0u) {
        return BM_ERR_ARG;
    }
    size_t llr_b = 0u;
    if (mul_ov_sz((size_t)params->batch, (size_t)params->n_bits, &llr_b) ||
        mul_ov_sz(llr_b, sizeof(float), &llr_b) ||
        llr_b > COMM_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// QC-LDPC Graph Builder, 5G NR Dual-Diagonal Generator, Encoder & Syndrome
// ---------------------------------------------------------------------------

void bm_comm_ldpc_graph_free(bm_comm_ldpc_graph *graph)
{
    if (graph == NULL) return;
    free(graph->row_ptr);
    free(graph->row_col);
    free(graph->row_shift);
    free(graph->edge_row);
    free(graph->edge_rpos);
    free(graph->col_ptr);
    free(graph->col_edge);
    memset(graph, 0, sizeof *graph);
}

bm_status bm_comm_ldpc_graph_build(uint32_t n_bg_rows, uint32_t n_bg_cols,
                                   uint32_t lifting_z, const uint32_t *row_ptr,
                                   const uint32_t *col_idx,
                                   const uint32_t *shift,
                                   bm_comm_ldpc_graph *out)
{
    if (out == NULL) return BM_ERR_ARG;
    memset(out, 0, sizeof *out);
    if (n_bg_rows == 0u || n_bg_rows > BM_COMM_LDPC_MAX_BG_ROWS ||
        n_bg_cols < 2u || n_bg_cols > BM_COMM_LDPC_MAX_BG_COLS ||
        n_bg_cols <= n_bg_rows || lifting_z == 0u ||
        lifting_z > BM_COMM_LDPC_MAX_Z || row_ptr == NULL || col_idx == NULL ||
        shift == NULL) {
        return BM_ERR_ARG;
    }
    if (row_ptr[0] != 0u) return BM_ERR_FORMAT;
    const uint32_t n_edges = row_ptr[n_bg_rows];
    if (n_edges == 0u || n_edges > n_bg_rows * n_bg_cols) return BM_ERR_FORMAT;

    uint32_t col_deg[BM_COMM_LDPC_MAX_BG_COLS];
    uint8_t seen[BM_COMM_LDPC_MAX_BG_COLS];
    memset(col_deg, 0, sizeof col_deg);
    uint32_t max_r = 0u;
    for (uint32_t r = 0u; r < n_bg_rows; r++) {
        const uint32_t s = row_ptr[r];
        const uint32_t e = row_ptr[r + 1u];
        if (e <= s || e > n_edges) return BM_ERR_FORMAT;
        if (e - s > max_r) max_r = e - s;
        memset(seen, 0, n_bg_cols);
        for (uint32_t idx = s; idx < e; idx++) {
            const uint32_t c = col_idx[idx];
            if (c >= n_bg_cols || seen[c] != 0u || shift[idx] >= lifting_z) {
                return BM_ERR_RANGE;
            }
            seen[c] = 1u;
            col_deg[c]++;
        }
    }

    out->row_ptr = (uint32_t *)malloc((size_t)(n_bg_rows + 1u) * sizeof(uint32_t));
    out->row_col = (uint32_t *)malloc((size_t)n_edges * sizeof(uint32_t));
    out->row_shift = (uint32_t *)malloc((size_t)n_edges * sizeof(uint32_t));
    out->edge_row = (uint32_t *)malloc((size_t)n_edges * sizeof(uint32_t));
    out->edge_rpos = (uint32_t *)malloc((size_t)n_edges * sizeof(uint32_t));
    out->col_ptr = (uint32_t *)malloc((size_t)(n_bg_cols + 1u) * sizeof(uint32_t));
    out->col_edge = (uint32_t *)malloc((size_t)n_edges * sizeof(uint32_t));
    if (out->row_ptr == NULL || out->row_col == NULL ||
        out->row_shift == NULL || out->edge_row == NULL ||
        out->edge_rpos == NULL || out->col_ptr == NULL ||
        out->col_edge == NULL) {
        bm_comm_ldpc_graph_free(out);
        return BM_ERR_MEMORY;
    }

    memcpy(out->row_ptr, row_ptr, (size_t)(n_bg_rows + 1u) * sizeof(uint32_t));
    memcpy(out->row_col, col_idx, (size_t)n_edges * sizeof(uint32_t));
    memcpy(out->row_shift, shift, (size_t)n_edges * sizeof(uint32_t));

    uint32_t max_c = 0u;
    out->col_ptr[0] = 0u;
    for (uint32_t c = 0u; c < n_bg_cols; c++) {
        if (col_deg[c] > max_c) max_c = col_deg[c];
        out->col_ptr[c + 1u] = out->col_ptr[c] + col_deg[c];
    }
    uint32_t col_cur[BM_COMM_LDPC_MAX_BG_COLS];
    memcpy(col_cur, out->col_ptr, (size_t)n_bg_cols * sizeof(uint32_t));

    for (uint32_t r = 0u; r < n_bg_rows; r++) {
        const uint32_t s = row_ptr[r];
        const uint32_t e = row_ptr[r + 1u];
        for (uint32_t idx = s; idx < e; idx++) {
            out->edge_row[idx] = r;
            out->edge_rpos[idx] = idx - s;
            const uint32_t c = col_idx[idx];
            out->col_edge[col_cur[c]++] = idx;
        }
    }

    out->n_bg_rows = n_bg_rows;
    out->n_bg_cols = n_bg_cols;
    out->lifting_z = lifting_z;
    out->n_edges = n_edges;
    out->max_row_deg = max_r;
    out->max_col_deg = max_c;
    return BM_OK;
}

bm_status bm_comm_ldpc_make_nr_bg(uint32_t n_bg_rows, uint32_t n_bg_cols,
                                  uint32_t lifting_z, bm_comm_ldpc_graph *out)
{
    if (out == NULL) return BM_ERR_ARG;
    memset(out, 0, sizeof *out);
    if (n_bg_rows < 4u || n_bg_rows > BM_COMM_LDPC_MAX_BG_ROWS ||
        n_bg_cols <= n_bg_rows + 1u ||
        n_bg_cols > BM_COMM_LDPC_MAX_BG_COLS || lifting_z == 0u ||
        lifting_z > BM_COMM_LDPC_MAX_Z) {
        return BM_ERR_ARG;
    }
    const uint32_t kb = n_bg_cols - n_bg_rows;
    const uint32_t mid = n_bg_rows / 2u;
    const uint32_t sa = lifting_z > 1u ? 1u : 0u;

    int32_t mat[BM_COMM_LDPC_MAX_BG_ROWS][BM_COMM_LDPC_MAX_BG_COLS];
    for (uint32_t r = 0u; r < n_bg_rows; r++) {
        for (uint32_t c = 0u; c < n_bg_cols; c++) mat[r][c] = -1;
    }

    // Structured dual-diagonal parity section [0..M_b-1, kb..N_b-1].
    mat[0][kb] = (int32_t)sa;
    mat[mid][kb] = 0;
    mat[n_bg_rows - 1u][kb] = (int32_t)sa;
    for (uint32_t r = 0u; r + 1u < n_bg_rows; r++) {
        mat[r][kb + 1u + r] = 0;
        mat[r + 1u][kb + 1u + r] = 0;
    }

    // Information section: irregular column weight 3..4 with coprime cyclic
    // shifts spreading edges evenly across rows and minimizing short cycles.
    for (uint32_t c = 0u; c < kb; c++) {
        const uint32_t deg = (c < (kb / 2u) && n_bg_rows >= 6u) ? 4u : 3u;
        for (uint32_t d = 0u; d < deg; d++) {
            uint32_t r = (c * 3u + d * (n_bg_rows / deg + 1u) +
                          ((c * d) % n_bg_rows)) %
                         n_bg_rows;
            while (mat[r][c] >= 0) r = (r + 1u) % n_bg_rows;
            uint32_t sh = (uint32_t)(((uint64_t)(r + 1u) * 37ull +
                                      (uint64_t)(c + 1u) * 53ull +
                                      (uint64_t)(r * c) * 19ull) %
                                     (uint64_t)lifting_z);
            mat[r][c] = (int32_t)sh;
        }
    }
    // Guarantee every check row has at least 2 info edges for strong BP.
    for (uint32_t r = 0u; r < n_bg_rows; r++) {
        uint32_t cnt = 0u;
        for (uint32_t c = 0u; c < kb; c++) {
            if (mat[r][c] >= 0) cnt++;
        }
        uint32_t c = (r * 5u) % kb;
        while (cnt < 2u) {
            if (mat[r][c] < 0) {
                mat[r][c] = (int32_t)(((r + 1u) * 29u + (c + 1u) * 41u) %
                                      lifting_z);
                cnt++;
            }
            c = (c + 1u) % kb;
        }
    }

    uint32_t row_ptr[BM_COMM_LDPC_MAX_BG_ROWS + 1u];
    uint32_t *col_idx = (uint32_t *)malloc(
        (size_t)n_bg_rows * (size_t)n_bg_cols * sizeof(uint32_t));
    uint32_t *shift = (uint32_t *)malloc(
        (size_t)n_bg_rows * (size_t)n_bg_cols * sizeof(uint32_t));
    if (col_idx == NULL || shift == NULL) {
        free(col_idx);
        free(shift);
        return BM_ERR_MEMORY;
    }
    uint32_t e = 0u;
    row_ptr[0] = 0u;
    for (uint32_t r = 0u; r < n_bg_rows; r++) {
        for (uint32_t c = 0u; c < n_bg_cols; c++) {
            if (mat[r][c] >= 0) {
                col_idx[e] = c;
                shift[e] = (uint32_t)mat[r][c];
                e++;
            }
        }
        row_ptr[r + 1u] = e;
    }
    bm_status st = bm_comm_ldpc_graph_build(n_bg_rows, n_bg_cols, lifting_z,
                                            row_ptr, col_idx, shift, out);
    free(col_idx);
    free(shift);
    return st;
}

static inline uint8_t get_bit(const uint8_t *buf, uint32_t idx)
{
    return (uint8_t)((buf[idx >> 3u] >> (idx & 7u)) & 1u);
}

static inline void set_bit(uint8_t *buf, uint32_t idx, uint8_t val)
{
    if (val != 0u) {
        buf[idx >> 3u] |= (uint8_t)(1u << (idx & 7u));
    } else {
        buf[idx >> 3u] &= (uint8_t)~(1u << (idx & 7u));
    }
}

bm_status bm_comm_ldpc_encode_bits(const bm_comm_ldpc_graph *graph,
                                   const uint8_t *info_bits,
                                   uint8_t *codeword_out)
{
    bm_status gst = bm_comm_ldpc_graph_check(graph);
    if (gst != BM_OK) return gst;
    if (info_bits == NULL || codeword_out == NULL) return BM_ERR_ARG;
    const uint32_t mb = graph->n_bg_rows;
    const uint32_t nb = graph->n_bg_cols;
    const uint32_t kb = nb - mb;
    const uint32_t z = graph->lifting_z;
    const uint32_t n_bits = nb * z;
    const uint32_t k_bits = kb * z;
    const size_t n_bytes = ((size_t)n_bits + 7u) >> 3u;
    const size_t k_bytes = ((size_t)k_bits + 7u) >> 3u;
    if (ptrs_overlap(codeword_out, n_bytes, info_bits, k_bytes)) {
        return BM_ERR_ARG;
    }

    // Verify dual-diagonal parity structure before encoding.
    const uint32_t mid = mb / 2u;
    const uint32_t sa = z > 1u ? 1u : 0u;
    int ok_dd = (mb >= 4u);
    if (ok_dd) {
        for (uint32_t r = 0u; r < mb && ok_dd; r++) {
            uint32_t hit_p0 = 0u, hit_diag = 0u, hit_sub = 0u;
            for (uint32_t e = graph->row_ptr[r]; e < graph->row_ptr[r + 1u];
                 e++) {
                const uint32_t c = graph->row_col[e];
                if (c < kb) continue;
                const uint32_t pc = c - kb;
                const uint32_t sh = graph->row_shift[e];
                if (pc == 0u) {
                    if ((r == 0u || r + 1u == mb) && sh == sa) hit_p0++;
                    else if (r == mid && sh == 0u) hit_p0++;
                    else ok_dd = 0;
                } else if (pc == r + 1u && r + 1u < mb && sh == 0u) {
                    hit_diag++;
                } else if (r > 0u && pc == r && sh == 0u) {
                    hit_sub++;
                } else {
                    ok_dd = 0;
                }
            }
            if ((r == 0u || r == mid || r + 1u == mb) && hit_p0 != 1u) ok_dd = 0;
            if (r + 1u < mb && hit_diag != 1u) ok_dd = 0;
            if (r > 0u && hit_sub != 1u) ok_dd = 0;
        }
    }
    if (!ok_dd) return BM_ERR_UNSUPPORTED;

    uint8_t *syn = (uint8_t *)calloc((size_t)mb * (size_t)z, 1u);
    uint8_t *par = (uint8_t *)calloc((size_t)mb * (size_t)z, 1u);
    if (syn == NULL || par == NULL) {
        free(syn);
        free(par);
        return BM_ERR_MEMORY;
    }

    memset(codeword_out, 0, n_bytes);
    for (uint32_t i = 0u; i < k_bits; i++) {
        set_bit(codeword_out, i, get_bit(info_bits, i));
    }

    for (uint32_t r = 0u; r < mb; r++) {
        uint8_t *sr = syn + (size_t)r * (size_t)z;
        for (uint32_t e = graph->row_ptr[r]; e < graph->row_ptr[r + 1u]; e++) {
            const uint32_t c = graph->row_col[e];
            if (c >= kb) continue;
            const uint32_t sh = graph->row_shift[e];
            const uint32_t base = c * z;
            for (uint32_t i = 0u; i < z; i++) {
                uint32_t v = i + sh;
                if (v >= z) v -= z;
                sr[i] ^= get_bit(info_bits, base + v);
            }
        }
    }

    // p_0 = XOR of all row syndromes.
    for (uint32_t i = 0u; i < z; i++) {
        uint8_t acc = 0u;
        for (uint32_t r = 0u; r < mb; r++) acc ^= syn[(size_t)r * z + i];
        par[i] = acc;
    }
    // p_1 = s_0 ^ P^{sa} p_0.
    for (uint32_t i = 0u; i < z; i++) {
        uint32_t v = i + sa;
        if (v >= z) v -= z;
        par[(size_t)z + i] = (uint8_t)(syn[i] ^ par[v]);
    }
    // p_{r+1} = s_r ^ p_r (^ p_0 if r == mid).
    for (uint32_t r = 1u; r + 1u < mb; r++) {
        const uint8_t *sr = syn + (size_t)r * z;
        const uint8_t *prev = par + (size_t)r * z;
        uint8_t *nxt = par + (size_t)(r + 1u) * z;
        if (r == mid) {
            for (uint32_t i = 0u; i < z; i++) {
                nxt[i] = (uint8_t)(sr[i] ^ prev[i] ^ par[i]);
            }
        } else {
            for (uint32_t i = 0u; i < z; i++) {
                nxt[i] = (uint8_t)(sr[i] ^ prev[i]);
            }
        }
    }

    for (uint32_t r = 0u; r < mb; r++) {
        for (uint32_t i = 0u; i < z; i++) {
            set_bit(codeword_out, (kb + r) * z + i, par[(size_t)r * z + i]);
        }
    }

    free(syn);
    free(par);
    return BM_OK;
}

bm_status bm_comm_ldpc_syndrome_weight(const bm_comm_ldpc_graph *graph,
                                       const uint8_t *codeword_bits,
                                       uint32_t *weight_out)
{
    bm_status gst = bm_comm_ldpc_graph_check(graph);
    if (gst != BM_OK) return gst;
    if (codeword_bits == NULL || weight_out == NULL) return BM_ERR_ARG;
    const uint32_t mb = graph->n_bg_rows;
    const uint32_t z = graph->lifting_z;
    uint32_t w = 0u;
    for (uint32_t r = 0u; r < mb; r++) {
        for (uint32_t i = 0u; i < z; i++) {
            uint8_t acc = 0u;
            for (uint32_t e = graph->row_ptr[r]; e < graph->row_ptr[r + 1u];
                 e++) {
                const uint32_t c = graph->row_col[e];
                uint32_t v = i + graph->row_shift[e];
                if (v >= z) v -= z;
                acc ^= get_bit(codeword_bits, c * z + v);
            }
            w += (uint32_t)acc;
        }
    }
    *weight_out = w;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Polar Encoder, 5G NR Frozen Mask, & 3GPP CRC-11 / CRC-24C
// ---------------------------------------------------------------------------

static inline uint32_t crc_bit_len(bm_comm_crc_kind kind)
{
    if (kind == BM_COMM_CRC_11) return 11u;
    if (kind == BM_COMM_CRC_24C) return 24u;
    return 0u;
}

static inline uint32_t crc_compute(const uint8_t *bits, uint32_t n_bits,
                                   bm_comm_crc_kind kind)
{
    if (kind == BM_COMM_CRC_NONE) return 0u;
    const uint32_t L = crc_bit_len(kind);
    const uint32_t poly =
        (kind == BM_COMM_CRC_11) ? COMM_CRC11_POLY : COMM_CRC24C_POLY;
    const uint32_t top = 1u << (L - 1u);
    const uint32_t mask = (1u << L) - 1u;
    uint32_t reg = 0u;
    for (uint32_t i = 0u; i < n_bits; i++) {
        const uint32_t in_b = (uint32_t)(bits[i] & 1u);
        const uint32_t fb = ((reg & top) != 0u ? 1u : 0u) ^ in_b;
        reg = (reg << 1u) & mask;
        if (fb != 0u) reg ^= poly;
    }
    return reg;
}

bm_status bm_comm_crc_append(uint8_t *bits, uint32_t k_msg,
                             bm_comm_crc_kind kind)
{
    if (bits == NULL || k_msg == 0u || kind < BM_COMM_CRC_11 ||
        kind > BM_COMM_CRC_24C) {
        return BM_ERR_ARG;
    }
    const uint32_t L = crc_bit_len(kind);
    const uint32_t rem = crc_compute(bits, k_msg, kind);
    for (uint32_t i = 0u; i < L; i++) {
        bits[k_msg + i] = (uint8_t)((rem >> (L - 1u - i)) & 1u);
    }
    return BM_OK;
}

int bm_comm_crc_check(const uint8_t *bits, uint32_t k_total,
                      bm_comm_crc_kind kind)
{
    if (kind == BM_COMM_CRC_NONE) return 1;
    if (bits == NULL || kind < BM_COMM_CRC_11 || kind > BM_COMM_CRC_24C) {
        return 0;
    }
    const uint32_t L = crc_bit_len(kind);
    if (k_total <= L) return 0;
    return crc_compute(bits, k_total, kind) == 0u ? 1 : 0;
}

bm_status bm_comm_polar_encode_bits(const uint8_t *u_packed, uint8_t *x_packed,
                                    uint32_t n_bits)
{
    if (u_packed == NULL || x_packed == NULL || !is_pow2_u32(n_bits) ||
        n_bits < BM_COMM_POLAR_MIN_N || n_bits > BM_COMM_POLAR_MAX_N) {
        return BM_ERR_ARG;
    }
    uint8_t tmp[BM_COMM_POLAR_MAX_N];
    for (uint32_t i = 0u; i < n_bits; i++) tmp[i] = get_bit(u_packed, i);
    for (uint32_t step = 1u; step < n_bits; step <<= 1u) {
        const uint32_t blk = step << 1u;
        for (uint32_t base = 0u; base < n_bits; base += blk) {
            for (uint32_t j = 0u; j < step; j++) {
                tmp[base + j] ^= tmp[base + j + step];
            }
        }
    }
    const size_t n_bytes = (size_t)n_bits >> 3u;
    memset(x_packed, 0, n_bytes);
    for (uint32_t i = 0u; i < n_bits; i++) {
        if (tmp[i] != 0u) set_bit(x_packed, i, 1u);
    }
    return BM_OK;
}

typedef struct polar_rel_pair {
    double pw;
    uint32_t idx;
} polar_rel_pair;

static int cmp_polar_rel(const void *a, const void *b)
{
    const polar_rel_pair *x = (const polar_rel_pair *)a;
    const polar_rel_pair *y = (const polar_rel_pair *)b;
    if (x->pw < y->pw) return -1;
    if (x->pw > y->pw) return 1;
    return (x->idx > y->idx) - (x->idx < y->idx);
}

bm_status bm_comm_polar_make_frozen_mask(uint32_t n_bits, uint32_t k_total,
                                         uint8_t *frozen_mask_out)
{
    if (frozen_mask_out == NULL || !is_pow2_u32(n_bits) ||
        n_bits < BM_COMM_POLAR_MIN_N || n_bits > BM_COMM_POLAR_MAX_N ||
        k_total == 0u || k_total > n_bits) {
        return BM_ERR_ARG;
    }
    uint32_t n_log = 0u;
    while ((1u << n_log) < n_bits) n_log++;
    double beta_pow[12];
    const double beta = pow(2.0, 0.25);
    beta_pow[0] = 1.0;
    for (uint32_t b = 1u; b < n_log; b++) beta_pow[b] = beta_pow[b - 1u] * beta;

    polar_rel_pair arr[BM_COMM_POLAR_MAX_N];
    for (uint32_t i = 0u; i < n_bits; i++) {
        double w = 0.0;
        for (uint32_t b = 0u; b < n_log; b++) {
            if (((i >> b) & 1u) != 0u) w += beta_pow[b];
        }
        arr[i].pw = w;
        arr[i].idx = i;
    }
    qsort(arr, n_bits, sizeof arr[0], cmp_polar_rel);
    const uint32_t n_frozen = n_bits - k_total;
    for (uint32_t i = 0u; i < n_bits; i++) {
        frozen_mask_out[arr[i].idx] = (i < n_frozen) ? 1u : 0u;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: 5G NR OFDM Stockham FFT (Pure Normal-Mode NEON) & Channel Est/EQ
// ---------------------------------------------------------------------------

static pthread_once_t g_comm_tw_once = PTHREAD_ONCE_INIT;
static float g_comm_tw[BM_COMM_OFDM_MAX_FFT * 2u];

static void init_comm_twiddles(void)
{
    const double step = -COMM_TWO_PI / (double)BM_COMM_OFDM_MAX_FFT;
    for (uint32_t k = 0u; k < BM_COMM_OFDM_MAX_FFT; k++) {
        const double ang = step * (double)k;
        g_comm_tw[2u * k] = (float)cos(ang);
        g_comm_tw[2u * k + 1u] = (float)sin(ang);
    }
}

static inline void cmul_f32(float ar, float ai, float br, float bi, float *or_,
                            float *oi)
{
    *or_ = fmaf(ar, br, -ai * bi);
    *oi = fmaf(ar, bi, ai * br);
}

static inline float32x4_t neon_cmul2_f32(float32x4_t x, float32x4_t w)
{
    const float32x4_t sign_ri = {-1.0f, 1.0f, -1.0f, 1.0f};
    float32x4_t xr = vtrn1q_f32(x, x);
    float32x4_t xi = vmulq_f32(vtrn2q_f32(x, x), sign_ri);
    return vfmaq_f32(vmulq_f32(xr, w), xi, vrev64q_f32(w));
}

static inline void stockham_fft_1d(float *buf, float *tmp, uint32_t n, int inv)
{
    pthread_once(&g_comm_tw_once, init_comm_twiddles);
    const uint32_t tw_base = BM_COMM_OFDM_MAX_FFT / n;
    const uint32_t tw_mask = BM_COMM_OFDM_MAX_FFT - 1u;
    const float32x4_t w_conj =
        inv ? (float32x4_t){1.0f, -1.0f, 1.0f, -1.0f}
            : (float32x4_t){1.0f, 1.0f, 1.0f, 1.0f};
    const float32x4_t flip =
        inv ? (float32x4_t){-1.0f, 1.0f, -1.0f, 1.0f}
            : (float32x4_t){1.0f, -1.0f, 1.0f, -1.0f};
    float *src = buf;
    float *dst = tmp;
    uint32_t m = 1u;
    const uint32_t q = n >> 2u;

    while ((m << 2u) <= n) {
        const uint32_t sc = (n / (m << 2u)) * tw_base;
        const uint32_t m4 = m << 2u;
        const uint32_t groups = q / m;
        if (m == 1u) {
            // Stage 1 (m=1): unity twiddles, process 2 butterflies per NEON step.
            for (uint32_t j = 0u; j < groups; j += 2u) {
                float32x4_t x0 = vld1q_f32(src + 2u * j);
                float32x4_t x1 = vld1q_f32(src + 2u * (j + q));
                float32x4_t x2 = vld1q_f32(src + 2u * (j + 2u * q));
                float32x4_t x3 = vld1q_f32(src + 2u * (j + 3u * q));
                float32x4_t a0 = vaddq_f32(x0, x2);
                float32x4_t a1 = vsubq_f32(x0, x2);
                float32x4_t a2 = vaddq_f32(x1, x3);
                float32x4_t a3 = vsubq_f32(x1, x3);
                float32x4_t y0 = vaddq_f32(a0, a2);
                float32x4_t y2 = vsubq_f32(a0, a2);
                float32x4_t j_a3 = vmulq_f32(vrev64q_f32(a3), flip);
                float32x4_t y1 = vaddq_f32(a1, j_a3);
                float32x4_t y3 = vsubq_f32(a1, j_a3);
                // Interleave butterfly j (low 64b) and j+1 (high 64b) into 8 complex outputs.
                float *d0 = dst + 8u * j;
                vst1q_f32(d0 + 0u, vcombine_f32(vget_low_f32(y0), vget_low_f32(y1)));
                vst1q_f32(d0 + 4u, vcombine_f32(vget_low_f32(y2), vget_low_f32(y3)));
                vst1q_f32(d0 + 8u, vcombine_f32(vget_high_f32(y0), vget_high_f32(y1)));
                vst1q_f32(d0 + 12u, vcombine_f32(vget_high_f32(y2), vget_high_f32(y3)));
            }
            float *sw = src;
            src = dst;
            dst = sw;
            m <<= 2u;
            continue;
        }
        for (uint32_t j = 0u; j < groups; j++) {
            const uint32_t ib = j * m;
            const uint32_t ob = j * m4;
            uint32_t k = 0u;
            if (m >= 2u) {
                for (; k + 1u < m; k += 2u) {
                    const uint32_t idx = ib + k;
                    float32x4_t x0 = vld1q_f32(src + 2u * idx);
                    float32x4_t x1 = vld1q_f32(src + 2u * (idx + q));
                    float32x4_t x2 = vld1q_f32(src + 2u * (idx + 2u * q));
                    float32x4_t x3 = vld1q_f32(src + 2u * (idx + 3u * q));

                    const uint32_t i1a = (k * sc) & tw_mask;
                    const uint32_t i1b = ((k + 1u) * sc) & tw_mask;
                    float32x4_t w1 = vcombine_f32(
                        vld1_f32(g_comm_tw + 2u * i1a),
                        vld1_f32(g_comm_tw + 2u * i1b));
                    float32x4_t w2 = vcombine_f32(
                        vld1_f32(g_comm_tw + 2u * ((2u * i1a) & tw_mask)),
                        vld1_f32(g_comm_tw + 2u * ((2u * i1b) & tw_mask)));
                    float32x4_t w3 = vcombine_f32(
                        vld1_f32(g_comm_tw + 2u * ((3u * i1a) & tw_mask)),
                        vld1_f32(g_comm_tw + 2u * ((3u * i1b) & tw_mask)));
                    if (inv) {
                        w1 = vmulq_f32(w1, w_conj);
                        w2 = vmulq_f32(w2, w_conj);
                        w3 = vmulq_f32(w3, w_conj);
                    }
                    x1 = neon_cmul2_f32(x1, w1);
                    x2 = neon_cmul2_f32(x2, w2);
                    x3 = neon_cmul2_f32(x3, w3);

                    float32x4_t a0 = vaddq_f32(x0, x2);
                    float32x4_t a1 = vsubq_f32(x0, x2);
                    float32x4_t a2 = vaddq_f32(x1, x3);
                    float32x4_t a3 = vsubq_f32(x1, x3);

                    float32x4_t y0 = vaddq_f32(a0, a2);
                    float32x4_t y2 = vsubq_f32(a0, a2);
                    float32x4_t j_a3 = vmulq_f32(vrev64q_f32(a3), flip);
                    float32x4_t y1 = vaddq_f32(a1, j_a3);
                    float32x4_t y3 = vsubq_f32(a1, j_a3);

                    vst1q_f32(dst + 2u * (ob + k), y0);
                    vst1q_f32(dst + 2u * (ob + m + k), y1);
                    vst1q_f32(dst + 2u * (ob + 2u * m + k), y2);
                    vst1q_f32(dst + 2u * (ob + 3u * m + k), y3);
                }
            }
            for (; k < m; k++) {
                const uint32_t idx = ib + k;
                float x0r = src[2u * idx], x0i = src[2u * idx + 1u];
                float x1r = src[2u * (idx + q)], x1i = src[2u * (idx + q) + 1u];
                float x2r = src[2u * (idx + 2u * q)],
                      x2i = src[2u * (idx + 2u * q) + 1u];
                float x3r = src[2u * (idx + 3u * q)],
                      x3i = src[2u * (idx + 3u * q) + 1u];
                if (m > 1u) {
                    const uint32_t i1 = (k * sc) & tw_mask;
                    const float sgn = inv ? -1.0f : 1.0f;
                    float tr, ti;
                    cmul_f32(x1r, x1i, g_comm_tw[2u * i1],
                             sgn * g_comm_tw[2u * i1 + 1u], &tr, &ti);
                    x1r = tr;
                    x1i = ti;
                    const uint32_t i2 = (2u * i1) & tw_mask;
                    cmul_f32(x2r, x2i, g_comm_tw[2u * i2],
                             sgn * g_comm_tw[2u * i2 + 1u], &tr, &ti);
                    x2r = tr;
                    x2i = ti;
                    const uint32_t i3 = (3u * i1) & tw_mask;
                    cmul_f32(x3r, x3i, g_comm_tw[2u * i3],
                             sgn * g_comm_tw[2u * i3 + 1u], &tr, &ti);
                    x3r = tr;
                    x3i = ti;
                }
                const float a0r = x0r + x2r, a0i = x0i + x2i;
                const float a1r = x0r - x2r, a1i = x0i - x2i;
                const float a2r = x1r + x3r, a2i = x1i + x3i;
                const float a3r = x1r - x3r, a3i = x1i - x3i;
                dst[2u * (ob + k)] = a0r + a2r;
                dst[2u * (ob + k) + 1u] = a0i + a2i;
                dst[2u * (ob + 2u * m + k)] = a0r - a2r;
                dst[2u * (ob + 2u * m + k) + 1u] = a0i - a2i;
                if (!inv) {
                    dst[2u * (ob + m + k)] = a1r + a3i;
                    dst[2u * (ob + m + k) + 1u] = a1i - a3r;
                    dst[2u * (ob + 3u * m + k)] = a1r - a3i;
                    dst[2u * (ob + 3u * m + k) + 1u] = a1i + a3r;
                } else {
                    dst[2u * (ob + m + k)] = a1r - a3i;
                    dst[2u * (ob + m + k) + 1u] = a1i + a3r;
                    dst[2u * (ob + 3u * m + k)] = a1r + a3i;
                    dst[2u * (ob + 3u * m + k) + 1u] = a1i - a3r;
                }
            }
        }
        float *sw = src;
        src = dst;
        dst = sw;
        m <<= 2u;
    }

    if (m < n) {
        const uint32_t half = n >> 1u;
        uint32_t k = 0u;
        for (; k + 1u < half; k += 2u) {
            float32x4_t x0 = vld1q_f32(src + 2u * k);
            float32x4_t x1 = vld1q_f32(src + 2u * (k + half));
            const uint32_t tia = (k * tw_base) & tw_mask;
            const uint32_t tib = ((k + 1u) * tw_base) & tw_mask;
            float32x4_t w = vcombine_f32(vld1_f32(g_comm_tw + 2u * tia),
                                         vld1_f32(g_comm_tw + 2u * tib));
            if (inv) w = vmulq_f32(w, w_conj);
            float32x4_t t1 = neon_cmul2_f32(x1, w);
            vst1q_f32(dst + 2u * k, vaddq_f32(x0, t1));
            vst1q_f32(dst + 2u * (k + half), vsubq_f32(x0, t1));
        }
        const float sgn = inv ? -1.0f : 1.0f;
        for (; k < half; k++) {
            const float x0r = src[2u * k], x0i = src[2u * k + 1u];
            const float x1r = src[2u * (k + half)],
                        x1i = src[2u * (k + half) + 1u];
            const uint32_t ti = (k * tw_base) & tw_mask;
            float t1r, t1i;
            cmul_f32(x1r, x1i, g_comm_tw[2u * ti],
                     sgn * g_comm_tw[2u * ti + 1u], &t1r, &t1i);
            dst[2u * k] = x0r + t1r;
            dst[2u * k + 1u] = x0i + t1i;
            dst[2u * (k + half)] = x0r - t1r;
            dst[2u * (k + half) + 1u] = x0i - t1i;
        }
        float *sw = src;
        src = dst;
        dst = sw;
    }

    if (src != buf) memcpy(buf, src, (size_t)n * 2u * sizeof(float));
}

// Precomputes windowed Wiener LMMSE interpolation weights [n_fft, kw] and
// starting pilot index p0[n_fft] using real SPD Cholesky in float32 (matching
// the Metal GPU Wiener precompute kernel bit-for-bit within float32 rounding).
static void build_ofdm_wiener_table(uint32_t n_fft, uint32_t spacing,
                                    uint32_t offset, uint32_t n_pilots,
                                    float noise_var, float corr_bw,
                                    uint32_t *p0_out, float *w_out,
                                    uint32_t *kw_out)
{
    const uint32_t kw = n_pilots < BM_COMM_OFDM_WIENER_TAPS
                            ? n_pilots
                            : BM_COMM_OFDM_WIENER_TAPS;
    *kw_out = kw;
    const float bw = corr_bw > 0.0f ? corr_bw : 1.5f * (float)spacing;
    const float inv_2bw2 = 0.5f / (bw * bw);
    const float reg = noise_var > 1.0e-7f ? noise_var : 1.0e-7f;

    // R_pp(i, j) depends only on |i - j| * spacing (shift-invariant Toeplitz):
    // factor the single kw x kw SPD matrix ONCE instead of n_fft times!
    float L[BM_COMM_OFDM_WIENER_TAPS][BM_COMM_OFDM_WIENER_TAPS];
    float k_diag[BM_COMM_OFDM_WIENER_TAPS];
    for (uint32_t d = 0u; d < kw; d++) {
        const float df = (float)(d * spacing);
        k_diag[d] = expf(-df * df * inv_2bw2);
    }
    for (uint32_t i = 0u; i < kw; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            float val = k_diag[i - j];
            if (i == j) val += reg;
            for (uint32_t t = 0u; t < j; t++) val -= L[i][t] * L[j][t];
            if (i == j) {
                L[i][i] = sqrtf(val > 1.0e-20f ? val : 1.0e-20f);
            } else {
                L[i][j] = val / L[j][j];
            }
        }
    }

    // Small direct-mapped cache keyed on dk0 = k - (offset + p0 * spacing):
    // hits 99%+ of interior subcarriers so total expf/solve work is O(spacing).
    int cache_dk0[64];
    float cache_w[64][BM_COMM_OFDM_WIENER_TAPS];
    for (uint32_t s = 0u; s < 64u; s++) cache_dk0[s] = -2147483647;

    for (uint32_t k = 0u; k < n_fft; k++) {
        uint32_t p_near = 0u;
        if (k > offset) {
            p_near = (k - offset) / spacing;
            if (p_near >= n_pilots) p_near = n_pilots - 1u;
        }
        int p0 = (int)p_near - (int)(kw / 2u - 1u);
        if (p0 < 0) p0 = 0;
        if ((uint32_t)p0 + kw > n_pilots) p0 = (int)(n_pilots - kw);
        p0_out[k] = (uint32_t)p0;

        const int dk0 = (int)k - (int)(offset + (uint32_t)p0 * spacing);
        const uint32_t slot = (uint32_t)dk0 & 63u;
        float *wk = w_out + (size_t)k * (size_t)kw;
        if (cache_dk0[slot] == dk0) {
            for (uint32_t i = 0u; i < kw; i++) wk[i] = cache_w[slot][i];
            continue;
        }

        float r[BM_COMM_OFDM_WIENER_TAPS];
        for (uint32_t i = 0u; i < kw; i++) {
            const float dk = (float)dk0 - (float)(i * spacing);
            r[i] = expf(-dk * dk * inv_2bw2);
        }
        for (uint32_t i = 0u; i < kw; i++) {
            float s = r[i];
            for (uint32_t t = 0u; t < i; t++) s -= L[i][t] * r[t];
            r[i] = s / L[i][i];
        }
        for (int i = (int)kw - 1; i >= 0; i--) {
            float s = r[i];
            for (uint32_t t = (uint32_t)i + 1u; t < kw; t++) s -= L[t][i] * r[t];
            r[i] = s / L[i][i];
        }
        cache_dk0[slot] = dk0;
        for (uint32_t i = 0u; i < kw; i++) {
            cache_w[slot][i] = r[i];
            wk[i] = r[i];
        }
    }
}

typedef struct ofdm_rx_job {
    const float *rx_time;
    const float *pilot_ref;
    float *eq_out;
    float *h_est_out;
    const bm_comm_ofdm_params *params;
    const uint32_t *w_p0;
    const float *w_tab;
    uint32_t kw;
    uint32_t n_pilots;
    uint32_t start;
    uint32_t end;
    uint32_t parts;
    int err;
} ofdm_rx_job;

static void ofdm_rx_worker(void *vctx, uint32_t part)
{
    ofdm_rx_job *job = (ofdm_rx_job *)vctx;
    const uint32_t total = job->end - job->start;
    const uint32_t b0 = job->start + (uint32_t)(((uint64_t)total * part) / job->parts);
    const uint32_t b1 =
        job->start + (uint32_t)(((uint64_t)total * (part + 1u)) / job->parts);
    if (b0 >= b1) return;

    const bm_comm_ofdm_params *p = job->params;
    const uint32_t n_fft = p->n_fft;
    const uint32_t cp_len = p->cp_len;
    const uint32_t sym_stride = n_fft + cp_len;
    const float inv_sqrt_n = 1.0f / sqrtf((float)n_fft);
    const int raw_fft = (p->flags & BM_COMM_FLAG_OFDM_RAW_FFT) != 0u;
    const int per_sym = (p->flags & BM_COMM_FLAG_PER_SYMBOL_PILOT) != 0u;
    const uint32_t spacing = p->pilot_spacing;
    const uint32_t offset = p->pilot_offset;
    const uint32_t np = job->n_pilots;
    const float nv = p->noise_var;

    float fft_buf[BM_COMM_OFDM_MAX_FFT * 2u];
    float fft_tmp[BM_COMM_OFDM_MAX_FFT * 2u];
    float h_pilots[BM_COMM_OFDM_MAX_FFT * 2u];

    for (uint32_t s = b0; s < b1; s++) {
        const float *xin =
            job->rx_time + (size_t)s * (size_t)sym_stride * 2u + (size_t)cp_len * 2u;
        int bad_nf = 0;
        {
            const uint32x4_t exp_mask = vdupq_n_u32(0x7f800000u);
            uint32x4_t nf_acc = vdupq_n_u32(0u);
            for (uint32_t i = 0u; i < 2u * n_fft; i += 4u) {
                float32x4_t v = vld1q_f32(xin + i);
                vst1q_f32(fft_buf + i, v);
                uint32x4_t u = vandq_u32(vreinterpretq_u32_f32(v), exp_mask);
                nf_acc = vorrq_u32(nf_acc, vceqq_u32(u, exp_mask));
            }
            if (vmaxvq_u32(nf_acc) != 0u) bad_nf = 1;
        }
        if (bad_nf) {
            atomic_record_err(&job->err, BM_ERR_NONFINITE);
            continue;
        }
        stockham_fft_1d(fft_buf, fft_tmp, n_fft, 0);

        float32x4_t vscale = vdupq_n_f32(inv_sqrt_n);
        for (uint32_t i = 0u; i < 2u * n_fft; i += 4u) {
            vst1q_f32(fft_buf + i, vmulq_f32(vld1q_f32(fft_buf + i), vscale));
        }

        float *eq = job->eq_out + (size_t)s * (size_t)n_fft * 2u;
        if (raw_fft) {
            for (uint32_t i = 0u; i < 2u * n_fft; i++) {
                if (!isfinite(fft_buf[i])) bad_nf = 1;
                eq[i] = fft_buf[i];
            }
            if (bad_nf) atomic_record_err(&job->err, BM_ERR_NONFINITE);
            continue;
        }

        const float *pref =
            job->pilot_ref + (per_sym ? (size_t)s * (size_t)np * 2u : 0u);
        int bad_rng = 0;
        for (uint32_t pi = 0u; pi < np; pi++) {
            const uint32_t k = offset + pi * spacing;
            const float yr = fft_buf[2u * k];
            const float yi = fft_buf[2u * k + 1u];
            const float xr = pref[2u * pi];
            const float xi = pref[2u * pi + 1u];
            if (!isfinite(xr) || !isfinite(xi) || !isfinite(yr) ||
                !isfinite(yi)) {
                bad_nf = 1;
                h_pilots[2u * pi] = 0.0f;
                h_pilots[2u * pi + 1u] = 0.0f;
                continue;
            }
            const float pwr = fmaf(xr, xr, xi * xi);
            if (!isfinite(pwr)) {
                bad_nf = 1;
                h_pilots[2u * pi] = 0.0f;
                h_pilots[2u * pi + 1u] = 0.0f;
                continue;
            }
            if (pwr <= 0.0f) {
                bad_rng = 1;
                h_pilots[2u * pi] = 0.0f;
                h_pilots[2u * pi + 1u] = 0.0f;
                continue;
            }
            const float inv_p = 1.0f / pwr;
            const float hr = fmaf(yr, xr, yi * xi) * inv_p;
            const float hi = fmaf(yi, xr, -yr * xi) * inv_p;
            if (!isfinite(hr) || !isfinite(hi)) bad_nf = 1;
            h_pilots[2u * pi] = hr;
            h_pilots[2u * pi + 1u] = hi;
        }
        if (bad_nf) {
            atomic_record_err(&job->err, BM_ERR_NONFINITE);
            continue;
        }
        if (bad_rng) {
            atomic_record_err(&job->err, BM_ERR_RANGE);
            continue;
        }

        float *hest = job->h_est_out != NULL
                          ? (job->h_est_out + (size_t)s * (size_t)n_fft * 2u)
                          : NULL;
        const float inv_sp = 1.0f / (float)spacing;
        const uint32_t k_last = offset + (np - 1u) * spacing;

        for (uint32_t k = 0u; k < n_fft; k++) {
            float hr = 0.0f, hi = 0.0f;
            if (p->interp == BM_COMM_INTERP_LINEAR) {
                if (k <= offset || np == 1u) {
                    hr = h_pilots[0];
                    hi = h_pilots[1];
                } else if (k >= k_last) {
                    hr = h_pilots[2u * (np - 1u)];
                    hi = h_pilots[2u * (np - 1u) + 1u];
                } else {
                    const uint32_t pi = (k - offset) / spacing;
                    const float t = (float)(k - (offset + pi * spacing)) * inv_sp;
                    const float h0r = h_pilots[2u * pi];
                    const float h0i = h_pilots[2u * pi + 1u];
                    const float h1r = h_pilots[2u * (pi + 1u)];
                    const float h1i = h_pilots[2u * (pi + 1u) + 1u];
                    hr = fmaf(t, h1r - h0r, h0r);
                    hi = fmaf(t, h1i - h0i, h0i);
                }
            } else {
                const uint32_t p0 = job->w_p0[k];
                const float *wk = job->w_tab + (size_t)k * (size_t)job->kw;
                if (job->kw == 8u) {
                    const float *hp = h_pilots + 2u * p0;
                    float32x4x2_t h0 = vld2q_f32(hp);
                    float32x4x2_t h1 = vld2q_f32(hp + 8u);
                    float32x4_t w0 = vld1q_f32(wk);
                    float32x4_t w1 = vld1q_f32(wk + 4u);
                    float32x4_t ar = vfmaq_f32(vmulq_f32(w0, h0.val[0]), w1, h1.val[0]);
                    float32x4_t ai = vfmaq_f32(vmulq_f32(w0, h0.val[1]), w1, h1.val[1]);
                    hr = vaddvq_f32(ar);
                    hi = vaddvq_f32(ai);
                } else {
                    for (uint32_t j = 0u; j < job->kw; j++) {
                        hr = fmaf(wk[j], h_pilots[2u * (p0 + j)], hr);
                        hi = fmaf(wk[j], h_pilots[2u * (p0 + j) + 1u], hi);
                    }
                }
            }
            if (hest != NULL) {
                hest[2u * k] = hr;
                hest[2u * k + 1u] = hi;
            }
            const float h2 = fmaf(hr, hr, hi * hi);
            const float den = h2 + nv;
            if (!isfinite(den)) {
                bad_nf = 1;
                eq[2u * k] = 0.0f;
                eq[2u * k + 1u] = 0.0f;
                continue;
            }
            if (den <= 0.0f) {
                bad_rng = 1;
                eq[2u * k] = 0.0f;
                eq[2u * k + 1u] = 0.0f;
                continue;
            }
            const float inv_d = 1.0f / den;
            const float yr = fft_buf[2u * k];
            const float yi = fft_buf[2u * k + 1u];
            const float er = fmaf(hr, yr, hi * yi) * inv_d;
            const float ei = fmaf(hr, yi, -hi * yr) * inv_d;
            if (!isfinite(er) || !isfinite(ei)) bad_nf = 1;
            eq[2u * k] = er;
            eq[2u * k + 1u] = ei;
        }
        if (bad_nf) atomic_record_err(&job->err, BM_ERR_NONFINITE);
        if (bad_rng) atomic_record_err(&job->err, BM_ERR_RANGE);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_comm_ofdm_rx_range(
    const float *rx_time, const float *pilot_ref, float *eq_out,
    float *h_est_out, const bm_comm_ofdm_params *params, uint32_t s_start,
    uint32_t s_end)
{
    if (s_start >= s_end) return BM_OK;
    const int raw_fft = (params->flags & BM_COMM_FLAG_OFDM_RAW_FFT) != 0u;
    const uint32_t np =
        raw_fft ? 0u
                : bm_comm_ofdm_pilot_count(params->n_fft, params->pilot_spacing,
                                           params->pilot_offset);

    uint32_t w_p0[BM_COMM_OFDM_MAX_FFT];
    float *w_tab = NULL;
    int w_slot = -1;
    uint32_t kw = 0u;
    if (!raw_fft && params->interp == BM_COMM_INTERP_WIENER) {
        const size_t w_bytes = (size_t)params->n_fft *
                               (size_t)BM_COMM_OFDM_WIENER_TAPS * sizeof(float);
        w_tab = (float *)comm_scratch_borrow(w_bytes, &w_slot);
        if (w_tab == NULL) return BM_ERR_MEMORY;
        build_ofdm_wiener_table(params->n_fft, params->pilot_spacing,
                                params->pilot_offset, np, params->noise_var,
                                params->corr_bw, w_p0, w_tab, &kw);
    }

    const uint32_t count = s_end - s_start;
    const uint32_t n_thr = resolve_threads(params->threads, count, 1u);
    ofdm_rx_job job = {rx_time, pilot_ref, eq_out,  h_est_out, params, w_p0,
                       w_tab,   kw,        np,      s_start,   s_end,  n_thr,
                       BM_OK};
    if (n_thr <= 1u) {
        ofdm_rx_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ofdm_rx_worker, &job, n_thr);
    }
    if (w_tab != NULL) comm_scratch_release(w_slot, w_tab);
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_RELAXED);
}

bm_status bm_cpu_comm_ofdm_rx_f32(const float *rx_time, const float *pilot_ref,
                                  float *eq_out, float *h_est_out,
                                  const bm_comm_ofdm_params *params,
                                  bm_comm_info *info)
{
    bm_status st = bm_comm_ofdm_params_check(params);
    if (st != BM_OK) return st;
    const int raw_fft = (params->flags & BM_COMM_FLAG_OFDM_RAW_FFT) != 0u;
    if (rx_time == NULL || eq_out == NULL) return BM_ERR_ARG;
    if (raw_fft && (pilot_ref != NULL || h_est_out != NULL)) return BM_ERR_ARG;
    if (!raw_fft && pilot_ref == NULL) return BM_ERR_ARG;

    const uint32_t total = params->n_symbols * params->n_antennas;
    const size_t in_b =
        (size_t)total * (size_t)(params->n_fft + params->cp_len) * 8u;
    const size_t out_b = (size_t)total * (size_t)params->n_fft * 8u;
    const uint32_t np =
        raw_fft ? 0u
                : bm_comm_ofdm_pilot_count(params->n_fft, params->pilot_spacing,
                                           params->pilot_offset);
    const size_t ref_b =
        raw_fft ? 0u
                : (size_t)np * 8u *
                      ((params->flags & BM_COMM_FLAG_PER_SYMBOL_PILOT) != 0u
                           ? (size_t)total
                           : 1u);
    const void *outs[2] = {eq_out, h_est_out};
    const size_t olens[2] = {out_b, h_est_out != NULL ? out_b : 0u};
    const void *ins[2] = {rx_time, pilot_ref};
    const size_t ilens[2] = {in_b, ref_b};
    if (check_ptr_overlaps(outs, olens, 2, ins, ilens, 2)) return BM_ERR_ARG;

    st = bm_cpu_comm_ofdm_rx_range(rx_time, pilot_ref, eq_out, h_est_out,
                                   params, 0u, total);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = total;
    }
    return st;
}

bm_status bm_cpu_comm_ofdm_tx_f32(const float *freq_syms, float *tx_time_out,
                                  const bm_comm_ofdm_params *params)
{
    bm_status st = bm_comm_ofdm_params_check(params);
    if (st != BM_OK) return st;
    if (freq_syms == NULL || tx_time_out == NULL) return BM_ERR_ARG;
    const uint32_t total = params->n_symbols * params->n_antennas;
    const uint32_t n_fft = params->n_fft;
    const uint32_t cp_len = params->cp_len;
    const size_t in_b = (size_t)total * (size_t)n_fft * 8u;
    const size_t out_b = (size_t)total * (size_t)(n_fft + cp_len) * 8u;
    if (ptrs_overlap(tx_time_out, out_b, freq_syms, in_b)) return BM_ERR_ARG;

    const float inv_sqrt_n = 1.0f / sqrtf((float)n_fft);
    float buf[BM_COMM_OFDM_MAX_FFT * 2u];
    float tmp[BM_COMM_OFDM_MAX_FFT * 2u];
    for (uint32_t s = 0u; s < total; s++) {
        const float *in = freq_syms + (size_t)s * (size_t)n_fft * 2u;
        for (uint32_t i = 0u; i < 2u * n_fft; i++) {
            if (!isfinite(in[i])) return BM_ERR_NONFINITE;
            buf[i] = in[i];
        }
        stockham_fft_1d(buf, tmp, n_fft, 1);
        for (uint32_t i = 0u; i < 2u * n_fft; i++) {
            buf[i] *= inv_sqrt_n;
            if (!isfinite(buf[i])) return BM_ERR_NONFINITE;
        }
        float *out = tx_time_out + (size_t)s * (size_t)(n_fft + cp_len) * 2u;
        if (cp_len > 0u) {
            memcpy(out, buf + (size_t)(n_fft - cp_len) * 2u,
                   (size_t)cp_len * 8u);
        }
        memcpy(out + (size_t)cp_len * 2u, buf, (size_t)n_fft * 8u);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 2: Gray-Coded QAM Mapper & Exact Log-MAP / Max-Log-MAP Demapper
// ---------------------------------------------------------------------------

static inline uint32_t gray_to_bin(uint32_t g)
{
    g ^= g >> 16u;
    g ^= g >> 8u;
    g ^= g >> 4u;
    g ^= g >> 2u;
    g ^= g >> 1u;
    return g;
}

bm_status bm_cpu_comm_qam_map_f32(const uint8_t *bits_in, float *syms_out,
                                  uint32_t n_syms, uint32_t bits_per_sym)
{
    if (bits_in == NULL || syms_out == NULL || n_syms == 0u ||
        !valid_qam_bits(bits_per_sym)) {
        return BM_ERR_ARG;
    }
    size_t in_b = 0u, out_b = 0u;
    if (mul_ov_sz((size_t)n_syms, (size_t)bits_per_sym, &in_b) ||
        mul_ov_sz((size_t)n_syms, 8u, &out_b) ||
        in_b > COMM_MAX_BUFFER_BYTES || out_b > COMM_MAX_BUFFER_BYTES) {
        return BM_ERR_RANGE;
    }
    if (ptrs_overlap(syms_out, out_b, bits_in, in_b)) return BM_ERR_ARG;

    const uint32_t m = bits_per_sym >> 1u;
    const uint32_t k = 1u << m;
    const float scale = bm_comm_qam_norm_scale(bits_per_sym);
    float lut[32];
    for (uint32_t g = 0u; g < k; g++) {
        const uint32_t idx = gray_to_bin(g);
        lut[g] = (float)((int)(k - 1u) - 2 * (int)idx) * scale;
    }
    for (uint32_t s = 0u; s < n_syms; s++) {
        const uint8_t *b = bits_in + (size_t)s * (size_t)bits_per_sym;
        uint32_t gi = 0u, gq = 0u;
        for (uint32_t j = 0u; j < m; j++) {
            gi = (gi << 1u) | (uint32_t)(b[2u * j] & 1u);
            gq = (gq << 1u) | (uint32_t)(b[2u * j + 1u] & 1u);
        }
        syms_out[2u * s] = lut[gi];
        syms_out[2u * s + 1u] = lut[gq];
    }
    return BM_OK;
}

// Pure normal-mode NEON exp(x) for x <= 0 (clamps x < -87.3 to 0, <= 2 ULP).
static inline float32x4_t neon_exp_neg_f32(float32x4_t x)
{
    const float32x4_t v_min = vdupq_n_f32(-87.33654475f);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    uint32x4_t under = vcltq_f32(x, v_min);
    x = vmaxq_f32(x, v_min);
    x = vminq_f32(x, v_zero);

    const float32x4_t inv_ln2 = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.4286067653301870e-6f);

    float32x4_t kf = vrndnq_f32(vmulq_f32(x, inv_ln2));
    int32x4_t ki = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_f32(x, kf, ln2_hi);
    r = vfmsq_f32(r, kf, ln2_lo);

    float32x4_t p = vdupq_n_f32(1.38888889e-3f);
    p = vfmaq_f32(vdupq_n_f32(8.33333333e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.16666667e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.66666667e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);

    int32x4_t exp_bits = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    float32x4_t res = vmulq_f32(p, vreinterpretq_f32_s32(exp_bits));
    return vbslq_f32(under, v_zero, res);
}

// Pure normal-mode NEON log(x) for finite positive x >= 1e-30 (<= 2 ULP).
static inline float32x4_t neon_log_pos_f32(float32x4_t x)
{
    int32x4_t xi = vreinterpretq_s32_f32(x);
    int32x4_t e = vsubq_s32(vshrq_n_s32(xi, 23), vdupq_n_s32(127));
    int32x4_t mant = vorrq_s32(vandq_s32(xi, vdupq_n_s32(0x007FFFFF)),
                               vdupq_n_s32(0x3F800000));
    float32x4_t m = vreinterpretq_f32_s32(mant);
    uint32x4_t gt = vcgtq_f32(m, vdupq_n_f32(1.4142135623730951f));
    m = vbslq_f32(gt, vmulq_f32(m, vdupq_n_f32(0.5f)), m);
    e = vsubq_s32(e, vreinterpretq_s32_u32(gt));

    float32x4_t f = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t s = vdivq_f32(f, vaddq_f32(m, vdupq_n_f32(1.0f)));
    float32x4_t s2 = vmulq_f32(s, s);
    float32x4_t p = vdupq_n_f32(2.0f / 9.0f);
    p = vfmaq_f32(vdupq_n_f32(2.0f / 7.0f), p, s2);
    p = vfmaq_f32(vdupq_n_f32(2.0f / 5.0f), p, s2);
    p = vfmaq_f32(vdupq_n_f32(2.0f / 3.0f), p, s2);
    p = vfmaq_f32(vdupq_n_f32(2.0f), p, s2);
    float32x4_t ef = vcvtq_f32_s32(e);
    return vfmaq_f32(vmulq_f32(p, s), ef, vdupq_n_f32(0.6931471805599453f));
}

static inline void qam_pam_demap_scalar(float y, float inv_n0, uint32_t m,
                                        const float *levels,
                                        const uint32_t *bit_masks, int maxlog,
                                        float *out_axis, int *bad_nf)
{
    const uint32_t k = 1u << m;
    if (m == 1u) {
        const float llr = 4.0f * levels[0] * y * inv_n0;
        if (!isfinite(llr)) *bad_nf = 1;
        out_axis[0] = llr;
        return;
    }
    float d[32];
    float m_all = -INFINITY;
    for (uint32_t i = 0u; i < k; i++) {
        const float df = y - levels[i];
        const float v = -(df * df) * inv_n0;
        d[i] = v;
        if (v > m_all) m_all = v;
    }
    if (!isfinite(m_all)) {
        *bad_nf = 1;
        for (uint32_t j = 0u; j < m; j++) out_axis[j] = 0.0f;
        return;
    }
    if (maxlog) {
        for (uint32_t j = 0u; j < m; j++) {
            const uint32_t bm = bit_masks[j];
            float m0 = -INFINITY, m1 = -INFINITY;
            for (uint32_t i = 0u; i < k; i++) {
                if (((bm >> i) & 1u) == 0u) {
                    if (d[i] > m0) m0 = d[i];
                } else {
                    if (d[i] > m1) m1 = d[i];
                }
            }
            const float llr = m0 - m1;
            if (!isfinite(llr)) *bad_nf = 1;
            out_axis[j] = llr;
        }
        return;
    }
    float e[32];
    for (uint32_t i = 0u; i < k; i++) {
        const float dv = d[i] - m_all;
        e[i] = dv > -87.3f ? expf(dv) : 0.0f;
    }
    for (uint32_t j = 0u; j < m; j++) {
        const uint32_t bm = bit_masks[j];
        float s0 = 0.0f, s1 = 0.0f;
        for (uint32_t i = 0u; i < k; i++) {
            if (((bm >> i) & 1u) == 0u) s0 += e[i];
            else s1 += e[i];
        }
        float llr;
        if (s0 >= 1.0e-20f && s1 >= 1.0e-20f) {
            llr = logf(s0) - logf(s1);
        } else {
            float m0 = -INFINITY, m1 = -INFINITY;
            for (uint32_t i = 0u; i < k; i++) {
                if (((bm >> i) & 1u) == 0u) {
                    if (d[i] > m0) m0 = d[i];
                } else {
                    if (d[i] > m1) m1 = d[i];
                }
            }
            float w0 = 0.0f, w1 = 0.0f;
            for (uint32_t i = 0u; i < k; i++) {
                if (((bm >> i) & 1u) == 0u) {
                    const float dv = d[i] - m0;
                    if (dv > -87.3f) w0 += expf(dv);
                } else {
                    const float dv = d[i] - m1;
                    if (dv > -87.3f) w1 += expf(dv);
                }
            }
            llr = (m0 + logf(w0)) - (m1 + logf(w1));
        }
        if (!isfinite(llr)) *bad_nf = 1;
        out_axis[j] = llr;
    }
}

typedef struct qam_demap_job {
    const float *rx_syms;
    const float *n0_vec;
    float *llr_out;
    const bm_comm_qam_params *params;
    float levels[32];
    uint32_t bit_masks[5];
    uint32_t start;
    uint32_t end;
    uint32_t parts;
    int err;
} qam_demap_job;

static void qam_demap_worker(void *vctx, uint32_t part)
{
    qam_demap_job *job = (qam_demap_job *)vctx;
    const uint32_t total = job->end - job->start;
    const uint32_t s0 =
        job->start + (uint32_t)(((uint64_t)total * part) / job->parts);
    const uint32_t s1 =
        job->start + (uint32_t)(((uint64_t)total * (part + 1u)) / job->parts);
    if (s0 >= s1) return;

    const bm_comm_qam_params *p = job->params;
    const uint32_t bps = p->bits_per_sym;
    const uint32_t m = bps >> 1u;
    const uint32_t k = 1u << m;
    const int maxlog = (p->mode == BM_COMM_QAM_MAX_LOG_MAP);
    const float scalar_inv_n0 =
        job->n0_vec == NULL ? (1.0f / p->noise_var) : 0.0f;
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_thr = vdupq_n_f32(1.0e-20f);

    uint32_t s = s0;
    // 4-symbol NEON fast path.
    for (; s + 4u <= s1; s += 4u) {
        float32x4x2_t yiq = vld2q_f32(job->rx_syms + (size_t)s * 2u);
        float32x4_t inv_n0;
        uint32x4_t bad_nf_v =
            vorrq_u32(vceqq_u32(vandq_u32(vreinterpretq_u32_f32(yiq.val[0]),
                                          exp_m),
                                exp_m),
                      vceqq_u32(vandq_u32(vreinterpretq_u32_f32(yiq.val[1]),
                                          exp_m),
                                exp_m));
        int fallback = (vmaxvq_u32(bad_nf_v) != 0u);
        if (job->n0_vec != NULL) {
            float32x4_t vn0 = vld1q_f32(job->n0_vec + s);
            uint32x4_t n0_nf =
                vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vn0), exp_m), exp_m);
            uint32x4_t n0_le0 = vcleq_f32(vn0, v_zero);
            if (vmaxvq_u32(vorrq_u32(n0_nf, n0_le0)) != 0u) {
                fallback = 1;
            } else {
                inv_n0 = vdivq_f32(vdupq_n_f32(1.0f), vn0);
                if (vmaxvq_u32(vceqq_u32(
                        vandq_u32(vreinterpretq_u32_f32(inv_n0), exp_m),
                        exp_m)) != 0u) {
                    fallback = 1;
                }
            }
        } else {
            inv_n0 = vdupq_n_f32(scalar_inv_n0);
        }

        if (!fallback) {
            float out_arr[4][10];
            for (int ax = 0; ax < 2 && !fallback; ax++) {
                float32x4_t yv = yiq.val[ax];
                if (m == 1u) {
                    float32x4_t llr =
                        vmulq_f32(vmulq_f32(vdupq_n_f32(4.0f * job->levels[0]),
                                            yv),
                                  inv_n0);
                    if (vmaxvq_u32(vceqq_u32(
                            vandq_u32(vreinterpretq_u32_f32(llr), exp_m),
                            exp_m)) != 0u) {
                        fallback = 1;
                        break;
                    }
                    float tmp[4];
                    vst1q_f32(tmp, llr);
                    for (int t = 0; t < 4; t++) out_arr[t][ax] = tmp[t];
                    continue;
                }

                float32x4_t d[32];
                float32x4_t m_all = vdupq_n_f32(-INFINITY);
                for (uint32_t i = 0u; i < k; i++) {
                    float32x4_t df = vsubq_f32(yv, vdupq_n_f32(job->levels[i]));
                    float32x4_t dv =
                        vnegq_f32(vmulq_f32(vmulq_f32(df, df), inv_n0));
                    d[i] = dv;
                    m_all = vmaxq_f32(m_all, dv);
                }
                if (vmaxvq_u32(vceqq_u32(
                        vandq_u32(vreinterpretq_u32_f32(m_all), exp_m),
                        exp_m)) != 0u) {
                    fallback = 1;
                    break;
                }

                if (maxlog) {
                    for (uint32_t j = 0u; j < m; j++) {
                        const uint32_t bm = job->bit_masks[j];
                        float32x4_t m0 = vdupq_n_f32(-INFINITY);
                        float32x4_t m1 = vdupq_n_f32(-INFINITY);
                        for (uint32_t i = 0u; i < k; i++) {
                            if (((bm >> i) & 1u) == 0u) m0 = vmaxq_f32(m0, d[i]);
                            else m1 = vmaxq_f32(m1, d[i]);
                        }
                        float32x4_t llr = vsubq_f32(m0, m1);
                        if (vmaxvq_u32(vceqq_u32(
                                vandq_u32(vreinterpretq_u32_f32(llr), exp_m),
                                exp_m)) != 0u) {
                            fallback = 1;
                            break;
                        }
                        float tmp[4];
                        vst1q_f32(tmp, llr);
                        for (int t = 0; t < 4; t++) {
                            out_arr[t][2u * j + (uint32_t)ax] = tmp[t];
                        }
                    }
                } else {
                    float32x4_t ev[32];
                    for (uint32_t i = 0u; i < k; i++) {
                        ev[i] = neon_exp_neg_f32(vsubq_f32(d[i], m_all));
                    }
                    for (uint32_t j = 0u; j < m; j++) {
                        const uint32_t bm = job->bit_masks[j];
                        float32x4_t s0v = v_zero;
                        float32x4_t s1v = v_zero;
                        for (uint32_t i = 0u; i < k; i++) {
                            if (((bm >> i) & 1u) == 0u) s0v = vaddq_f32(s0v, ev[i]);
                            else s1v = vaddq_f32(s1v, ev[i]);
                        }
                        uint32x4_t low = vorrq_u32(vcltq_f32(s0v, v_thr),
                                                   vcltq_f32(s1v, v_thr));
                        if (vmaxvq_u32(low) != 0u) {
                            fallback = 1;
                            break;
                        }
                        float32x4_t llr = vsubq_f32(neon_log_pos_f32(s0v),
                                                    neon_log_pos_f32(s1v));
                        if (vmaxvq_u32(vceqq_u32(
                                vandq_u32(vreinterpretq_u32_f32(llr), exp_m),
                                exp_m)) != 0u) {
                            fallback = 1;
                            break;
                        }
                        float tmp[4];
                        vst1q_f32(tmp, llr);
                        for (int t = 0; t < 4; t++) {
                            out_arr[t][2u * j + (uint32_t)ax] = tmp[t];
                        }
                    }
                }
            }
            if (!fallback) {
                for (int t = 0; t < 4; t++) {
                    memcpy(job->llr_out + (size_t)(s + (uint32_t)t) * bps,
                           out_arr[t], (size_t)bps * sizeof(float));
                }
                continue;
            }
        }

        // Exact scalar fallback for the 4 symbols (high-SNR underflow or error).
        for (uint32_t t = 0u; t < 4u; t++) {
            const uint32_t idx = s + t;
            const float yr = job->rx_syms[2u * idx];
            const float yi = job->rx_syms[2u * idx + 1u];
            float inv = scalar_inv_n0;
            if (job->n0_vec != NULL) {
                const float n0 = job->n0_vec[idx];
                if (!isfinite(n0)) {
                    atomic_record_err(&job->err, BM_ERR_NONFINITE);
                    continue;
                }
                if (n0 <= 0.0f) {
                    atomic_record_err(&job->err, BM_ERR_RANGE);
                    continue;
                }
                inv = 1.0f / n0;
                if (!isfinite(inv)) {
                    atomic_record_err(&job->err, BM_ERR_RANGE);
                    continue;
                }
            }
            if (!isfinite(yr) || !isfinite(yi)) {
                atomic_record_err(&job->err, BM_ERR_NONFINITE);
                continue;
            }
            float li[5], lq[5];
            int bad_nf = 0;
            qam_pam_demap_scalar(yr, inv, m, job->levels, job->bit_masks,
                                 maxlog, li, &bad_nf);
            qam_pam_demap_scalar(yi, inv, m, job->levels, job->bit_masks,
                                 maxlog, lq, &bad_nf);
            if (bad_nf) atomic_record_err(&job->err, BM_ERR_NONFINITE);
            float *dst = job->llr_out + (size_t)idx * bps;
            for (uint32_t j = 0u; j < m; j++) {
                dst[2u * j] = li[j];
                dst[2u * j + 1u] = lq[j];
            }
        }
    }

    for (; s < s1; s++) {
        const float yr = job->rx_syms[2u * s];
        const float yi = job->rx_syms[2u * s + 1u];
        float inv = scalar_inv_n0;
        if (job->n0_vec != NULL) {
            const float n0 = job->n0_vec[s];
            if (!isfinite(n0)) {
                atomic_record_err(&job->err, BM_ERR_NONFINITE);
                continue;
            }
            if (n0 <= 0.0f) {
                atomic_record_err(&job->err, BM_ERR_RANGE);
                continue;
            }
            inv = 1.0f / n0;
            if (!isfinite(inv)) {
                atomic_record_err(&job->err, BM_ERR_RANGE);
                continue;
            }
        }
        if (!isfinite(yr) || !isfinite(yi)) {
            atomic_record_err(&job->err, BM_ERR_NONFINITE);
            continue;
        }
        float li[5], lq[5];
        int bad_nf = 0;
        qam_pam_demap_scalar(yr, inv, m, job->levels, job->bit_masks, maxlog,
                             li, &bad_nf);
        qam_pam_demap_scalar(yi, inv, m, job->levels, job->bit_masks, maxlog,
                             lq, &bad_nf);
        if (bad_nf) atomic_record_err(&job->err, BM_ERR_NONFINITE);
        float *dst = job->llr_out + (size_t)s * bps;
        for (uint32_t j = 0u; j < m; j++) {
            dst[2u * j] = li[j];
            dst[2u * j + 1u] = lq[j];
        }
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_comm_qam_demap_range(
    const float *rx_syms, const float *n0_vec, float *llr_out,
    const bm_comm_qam_params *params, uint32_t s_start, uint32_t s_end)
{
    if (s_start >= s_end) return BM_OK;
    if (n0_vec == NULL && params->noise_var <= 0.0f) return BM_ERR_RANGE;

    const uint32_t m = params->bits_per_sym >> 1u;
    const uint32_t k = 1u << m;
    const float scale = bm_comm_qam_norm_scale(params->bits_per_sym);

    const uint32_t count = s_end - s_start;
    const uint32_t n_thr = resolve_threads(params->threads, count, 1024u);
    qam_demap_job job;
    memset(&job, 0, sizeof job);
    job.rx_syms = rx_syms;
    job.n0_vec = n0_vec;
    job.llr_out = llr_out;
    job.params = params;
    job.start = s_start;
    job.end = s_end;
    job.parts = n_thr;
    job.err = BM_OK;
    for (uint32_t idx = 0u; idx < k; idx++) {
        job.levels[idx] = (float)((int)(k - 1u) - 2 * (int)idx) * scale;
        const uint32_t g = idx ^ (idx >> 1u);
        for (uint32_t j = 0u; j < m; j++) {
            if (((g >> (m - 1u - j)) & 1u) != 0u) job.bit_masks[j] |= (1u << idx);
        }
    }

    if (n_thr <= 1u) {
        qam_demap_worker(&job, 0u);
    } else {
        bm_sme_pool_run(qam_demap_worker, &job, n_thr);
    }
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_RELAXED);
}

bm_status bm_cpu_comm_qam_demap_f32(const float *rx_syms, const float *n0_vec,
                                    float *llr_out,
                                    const bm_comm_qam_params *params,
                                    bm_comm_info *info)
{
    bm_status st = bm_comm_qam_params_check(params);
    if (st != BM_OK) return st;
    if (rx_syms == NULL || llr_out == NULL) return BM_ERR_ARG;
    if (n0_vec == NULL && params->noise_var <= 0.0f) return BM_ERR_RANGE;

    const size_t in_b = (size_t)params->n_syms * 8u;
    const size_t n0_b = n0_vec != NULL ? (size_t)params->n_syms * 4u : 0u;
    const size_t out_b =
        (size_t)params->n_syms * (size_t)params->bits_per_sym * 4u;
    const void *outs[1] = {llr_out};
    const size_t olens[1] = {out_b};
    const void *ins[2] = {rx_syms, n0_vec};
    const size_t ilens[2] = {in_b, n0_b};
    if (check_ptr_overlaps(outs, olens, 1, ins, ilens, 2)) return BM_ERR_ARG;

    st = bm_cpu_comm_qam_demap_range(rx_syms, n0_vec, llr_out, params, 0u,
                                     params->n_syms);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_syms;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 3: Batched Multi-User MIMO Complex MMSE & Householder QR-SIC
// ---------------------------------------------------------------------------

static inline float pam_hard_slice(float v, uint32_t m, float scale)
{
    const uint32_t k = 1u << m;
    const float inv_2s = 0.5f / scale;
    const float fidx = 0.5f * (float)(k - 1u) - v * inv_2s;
    const float cidx = fmaxf(0.0f, fminf((float)(k - 1u), floorf(fidx + 0.5f)));
    const uint32_t idx = (uint32_t)cidx;
    return (float)((int)(k - 1u) - 2 * (int)idx) * scale;
}

static bm_status mimo_mmse_scalar_one(const float *H, const float *y,
                                      float nv, float *x_out, float *sinr_out,
                                      uint32_t nr, uint32_t nt, uint32_t nsym,
                                      int unbiased)
{
    if (!isfinite(nv)) return BM_ERR_NONFINITE;
    if (nv < 0.0f) return BM_ERR_RANGE;
    if (nv > 0.0f && !isfinite(1.0f / nv)) return BM_ERR_RANGE;

    float Hr[16 * 16], Hi[16 * 16];
    for (uint32_t i = 0u; i < nr * nt; i++) {
        const float r = H[2u * i], im = H[2u * i + 1u];
        if (!isfinite(r) || !isfinite(im)) return BM_ERR_NONFINITE;
        Hr[i] = r;
        Hi[i] = im;
    }

    // Lower-triangular Hermitian Gram G = H^H H + nv * I, factored in-place
    // into L * L^H (L[i, i] real > 0).
    float Lr[16 * 16], Li[16 * 16];
    for (uint32_t i = 0u; i < nt; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            float sr = (i == j) ? nv : 0.0f;
            float si = 0.0f;
            for (uint32_t r = 0u; r < nr; r++) {
                const float air = Hr[r * nt + i], aii = Hi[r * nt + i];
                const float ajr = Hr[r * nt + j], aji = Hi[r * nt + j];
                sr = fmaf(air, ajr, fmaf(aii, aji, sr));
                si = fmaf(air, aji, fmaf(-aii, ajr, si));
            }
            for (uint32_t k = 0u; k < j; k++) {
                const float lik_r = Lr[i * nt + k], lik_i = Li[i * nt + k];
                const float ljk_r = Lr[j * nt + k], ljk_i = Li[j * nt + k];
                sr -= fmaf(lik_r, ljk_r, lik_i * ljk_i);
                si -= fmaf(lik_i, ljk_r, -lik_r * ljk_i);
            }
            if (i == j) {
                if (!isfinite(sr)) return BM_ERR_NONFINITE;
                if (sr <= COMM_CHOL_EPS) return BM_ERR_RANGE;
                Lr[i * nt + i] = sqrtf(sr);
                Li[i * nt + i] = 0.0f;
            } else {
                const float inv_d = 1.0f / Lr[j * nt + j];
                Lr[i * nt + j] = sr * inv_d;
                Li[i * nt + j] = si * inv_d;
                if (!isfinite(Lr[i * nt + j]) || !isfinite(Li[i * nt + j])) {
                    return BM_ERR_NONFINITE;
                }
            }
        }
    }

    float mu[16];
    if (sinr_out != NULL || unbiased) {
        for (uint32_t c = 0u; c < nt; c++) {
            float vr[16], vi[16];
            float wcc = 0.0f;
            for (uint32_t i = c; i < nt; i++) {
                float sr = (i == c) ? 1.0f : 0.0f;
                float si = 0.0f;
                for (uint32_t k = c; k < i; k++) {
                    const float lr = Lr[i * nt + k], li = Li[i * nt + k];
                    sr -= fmaf(lr, vr[k], -li * vi[k]);
                    si -= fmaf(lr, vi[k], li * vr[k]);
                }
                const float inv_d = 1.0f / Lr[i * nt + i];
                vr[i] = sr * inv_d;
                vi[i] = si * inv_d;
                wcc = fmaf(vr[i], vr[i], fmaf(vi[i], vi[i], wcc));
            }
            if (!isfinite(wcc) || wcc <= 0.0f) return BM_ERR_NONFINITE;
            if (nv > 0.0f) {
                const float s2w = nv * wcc;
                const float m_val = fmaxf(1.0f - s2w, 0.0f);
                mu[c] = m_val;
                if (sinr_out != NULL) {
                    const float snr = m_val / fmaxf(s2w, 1.0e-30f);
                    if (!isfinite(snr)) return BM_ERR_NONFINITE;
                    sinr_out[c] = snr;
                }
                if (unbiased && m_val <= 1.0e-12f) return BM_ERR_RANGE;
            } else {
                mu[c] = 1.0f;
                if (sinr_out != NULL) {
                    const float snr = 1.0f / fmaxf(wcc, 1.0e-30f);
                    if (!isfinite(snr)) return BM_ERR_NONFINITE;
                    sinr_out[c] = snr;
                }
            }
        }
    }

    for (uint32_t m = 0u; m < nsym; m++) {
        const float *ym = y + (size_t)m * (size_t)nr * 2u;
        float yr[16], yi[16];
        for (uint32_t r = 0u; r < nr; r++) {
            yr[r] = ym[2u * r];
            yi[r] = ym[2u * r + 1u];
            if (!isfinite(yr[r]) || !isfinite(yi[r])) return BM_ERR_NONFINITE;
        }
        float zr[16], zi[16];
        for (uint32_t i = 0u; i < nt; i++) {
            float sr = 0.0f, si = 0.0f;
            for (uint32_t r = 0u; r < nr; r++) {
                const float hr = Hr[r * nt + i], hi = Hi[r * nt + i];
                sr = fmaf(hr, yr[r], fmaf(hi, yi[r], sr));
                si = fmaf(hr, yi[r], fmaf(-hi, yr[r], si));
            }
            for (uint32_t k = 0u; k < i; k++) {
                const float lr = Lr[i * nt + k], li = Li[i * nt + k];
                sr -= fmaf(lr, zr[k], -li * zi[k]);
                si -= fmaf(lr, zi[k], li * zr[k]);
            }
            const float inv_d = 1.0f / Lr[i * nt + i];
            zr[i] = sr * inv_d;
            zi[i] = si * inv_d;
        }
        float *xm = x_out + (size_t)m * (size_t)nt * 2u;
        for (int i = (int)nt - 1; i >= 0; i--) {
            float sr = zr[i], si = zi[i];
            for (uint32_t k = (uint32_t)i + 1u; k < nt; k++) {
                const float lr = Lr[k * nt + (uint32_t)i];
                const float li = Li[k * nt + (uint32_t)i];
                sr -= fmaf(lr, zr[k], li * zi[k]);
                si -= fmaf(lr, zi[k], -li * zr[k]);
            }
            const float inv_d = 1.0f / Lr[(uint32_t)i * nt + (uint32_t)i];
            zr[i] = sr * inv_d;
            zi[i] = si * inv_d;
            const float sc = unbiased ? (1.0f / mu[i]) : 1.0f;
            const float xr = zr[i] * sc;
            const float xi = zi[i] * sc;
            if (!isfinite(xr) || !isfinite(xi)) return BM_ERR_NONFINITE;
            xm[2u * (uint32_t)i] = xr;
            xm[2u * (uint32_t)i + 1u] = xi;
        }
    }
    return BM_OK;
}

// 4-subcarrier NEON SIMD MMSE fast path (n_sym == 1, n_tx <= 16).
// Returns 1 on success, 0 if any of the 4 subcarriers requires scalar fallback.
static int mimo_mmse_neon4(const float *H4, const float *y4,
                           const float *nv_ptr, float nv_scalar, float *x4,
                           float *sinr4, uint32_t nr, uint32_t nt, int unbiased)
{
    const uint32x4_t exp_m = vdupq_n_u32(0x7F800000u);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_one = vdupq_n_f32(1.0f);
    const float32x4_t v_eps = vdupq_n_f32(COMM_CHOL_EPS);

    float32x4_t vnv;
    if (nv_ptr != NULL) {
        vnv = vld1q_f32(nv_ptr);
        if (vmaxvq_u32(vceqq_u32(vandq_u32(vreinterpretq_u32_f32(vnv), exp_m),
                                 exp_m)) != 0u ||
            vmaxvq_u32(vcltq_f32(vnv, v_zero)) != 0u) {
            return 0;
        }
        // Reject mixed zero/non-zero noise inside one 4-pack cleanly via scalar.
        uint32x4_t is_pos = vcgtq_f32(vnv, v_zero);
        uint32_t mn = vminvq_u32(is_pos), mx = vmaxvq_u32(is_pos);
        if (mn != mx) return 0;
        if (mn != 0u) {
            float32x4_t inv_nv = vdivq_f32(v_one, vnv);
            if (vmaxvq_u32(vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(inv_nv), exp_m), exp_m)) !=
                0u) {
                return 0;
            }
        }
    } else {
        vnv = vdupq_n_f32(nv_scalar);
    }
    const int nv_pos = (vgetq_lane_f32(vnv, 0) > 0.0f);

    float32x4_t Hr[16 * 16], Hi[16 * 16];
    const size_t h_stride = (size_t)nr * (size_t)nt * 2u;
    uint32x4_t nf_any = vdupq_n_u32(0u);
    for (uint32_t e = 0u; e < nr * nt; e++) {
        float tr[4] = {H4[2u * e], H4[h_stride + 2u * e],
                       H4[2u * h_stride + 2u * e], H4[3u * h_stride + 2u * e]};
        float ti[4] = {H4[2u * e + 1u], H4[h_stride + 2u * e + 1u],
                       H4[2u * h_stride + 2u * e + 1u],
                       H4[3u * h_stride + 2u * e + 1u]};
        Hr[e] = vld1q_f32(tr);
        Hi[e] = vld1q_f32(ti);
        nf_any = vorrq_u32(
            nf_any,
            vorrq_u32(vceqq_u32(vandq_u32(vreinterpretq_u32_f32(Hr[e]), exp_m),
                                exp_m),
                      vceqq_u32(vandq_u32(vreinterpretq_u32_f32(Hi[e]), exp_m),
                                exp_m)));
    }
    if (vmaxvq_u32(nf_any) != 0u) return 0;

    float32x4_t yr[16], yi[16];
    const size_t y_stride = (size_t)nr * 2u;
    for (uint32_t r = 0u; r < nr; r++) {
        float tr[4] = {y4[2u * r], y4[y_stride + 2u * r],
                       y4[2u * y_stride + 2u * r], y4[3u * y_stride + 2u * r]};
        float ti[4] = {y4[2u * r + 1u], y4[y_stride + 2u * r + 1u],
                       y4[2u * y_stride + 2u * r + 1u],
                       y4[3u * y_stride + 2u * r + 1u]};
        yr[r] = vld1q_f32(tr);
        yi[r] = vld1q_f32(ti);
        nf_any = vorrq_u32(
            nf_any,
            vorrq_u32(vceqq_u32(vandq_u32(vreinterpretq_u32_f32(yr[r]), exp_m),
                                exp_m),
                      vceqq_u32(vandq_u32(vreinterpretq_u32_f32(yi[r]), exp_m),
                                exp_m)));
    }
    if (vmaxvq_u32(nf_any) != 0u) return 0;

    float32x4_t Lr[16 * 16], Li[16 * 16], inv_diag[16];
    for (uint32_t i = 0u; i < nt; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            float32x4_t sr = (i == j) ? vnv : v_zero;
            float32x4_t si = v_zero;
            for (uint32_t r = 0u; r < nr; r++) {
                const float32x4_t air = Hr[r * nt + i], aii = Hi[r * nt + i];
                const float32x4_t ajr = Hr[r * nt + j], aji = Hi[r * nt + j];
                sr = vfmaq_f32(sr, air, ajr);
                sr = vfmaq_f32(sr, aii, aji);
                si = vfmaq_f32(si, air, aji);
                si = vfmsq_f32(si, aii, ajr);
            }
            for (uint32_t k = 0u; k < j; k++) {
                const float32x4_t lik_r = Lr[i * nt + k],
                                  lik_i = Li[i * nt + k];
                const float32x4_t ljk_r = Lr[j * nt + k],
                                  ljk_i = Li[j * nt + k];
                sr = vfmsq_f32(sr, lik_r, ljk_r);
                sr = vfmsq_f32(sr, lik_i, ljk_i);
                si = vfmsq_f32(si, lik_i, ljk_r);
                si = vfmaq_f32(si, lik_r, ljk_i);
            }
            if (i == j) {
                // Guard BOTH <= eps AND +Inf/NaN pivot!
                uint32x4_t piv_nf = vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(sr), exp_m), exp_m);
                if (vmaxvq_u32(piv_nf) != 0u ||
                    vminvq_u32(vcgtq_f32(sr, v_eps)) == 0u) {
                    return 0;
                }
                float32x4_t d = vsqrtq_f32(sr);
                Lr[i * nt + i] = d;
                Li[i * nt + i] = v_zero;
                inv_diag[i] = vdivq_f32(v_one, d);
            } else {
                Lr[i * nt + j] = vmulq_f32(sr, inv_diag[j]);
                Li[i * nt + j] = vmulq_f32(si, inv_diag[j]);
            }
        }
    }

    float32x4_t zr[16], zi[16];
    for (uint32_t i = 0u; i < nt; i++) {
        float32x4_t sr = v_zero, si = v_zero;
        for (uint32_t r = 0u; r < nr; r++) {
            const float32x4_t hr = Hr[r * nt + i], hi = Hi[r * nt + i];
            sr = vfmaq_f32(sr, hr, yr[r]);
            sr = vfmaq_f32(sr, hi, yi[r]);
            si = vfmaq_f32(si, hr, yi[r]);
            si = vfmsq_f32(si, hi, yr[r]);
        }
        for (uint32_t k = 0u; k < i; k++) {
            const float32x4_t lr = Lr[i * nt + k], li = Li[i * nt + k];
            sr = vfmsq_f32(sr, lr, zr[k]);
            sr = vfmaq_f32(sr, li, zi[k]);
            si = vfmsq_f32(si, lr, zi[k]);
            si = vfmsq_f32(si, li, zr[k]);
        }
        zr[i] = vmulq_f32(sr, inv_diag[i]);
        zi[i] = vmulq_f32(si, inv_diag[i]);
    }
    for (int i = (int)nt - 1; i >= 0; i--) {
        float32x4_t sr = zr[i], si = zi[i];
        for (uint32_t k = (uint32_t)i + 1u; k < nt; k++) {
            const float32x4_t lr = Lr[k * nt + (uint32_t)i];
            const float32x4_t li = Li[k * nt + (uint32_t)i];
            sr = vfmsq_f32(sr, lr, zr[k]);
            sr = vfmsq_f32(sr, li, zi[k]);
            si = vfmsq_f32(si, lr, zi[k]);
            si = vfmaq_f32(si, li, zr[k]);
        }
        zr[i] = vmulq_f32(sr, inv_diag[i]);
        zi[i] = vmulq_f32(si, inv_diag[i]);
    }

    float32x4_t sinr_v[16];
    float32x4_t mu_v[16];
    if (sinr4 != NULL || unbiased) {
        const float32x4_t v_floor = vdupq_n_f32(1.0e-30f);
        const float32x4_t v_mumin = vdupq_n_f32(1.0e-12f);
        for (uint32_t c = 0u; c < nt; c++) {
            float32x4_t vr[16], vi[16];
            float32x4_t wcc = v_zero;
            for (uint32_t i = c; i < nt; i++) {
                float32x4_t sr = (i == c) ? v_one : v_zero;
                float32x4_t si = v_zero;
                for (uint32_t k = c; k < i; k++) {
                    const float32x4_t lr = Lr[i * nt + k], li = Li[i * nt + k];
                    sr = vfmsq_f32(sr, lr, vr[k]);
                    sr = vfmaq_f32(sr, li, vi[k]);
                    si = vfmsq_f32(si, lr, vi[k]);
                    si = vfmsq_f32(si, li, vr[k]);
                }
                vr[i] = vmulq_f32(sr, inv_diag[i]);
                vi[i] = vmulq_f32(si, inv_diag[i]);
                wcc = vfmaq_f32(wcc, vr[i], vr[i]);
                wcc = vfmaq_f32(wcc, vi[i], vi[i]);
            }
            if (vmaxvq_u32(vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(wcc), exp_m), exp_m)) !=
                0u) {
                return 0;
            }
            if (nv_pos) {
                float32x4_t s2w = vmulq_f32(vnv, wcc);
                float32x4_t mv = vmaxq_f32(vsubq_f32(v_one, s2w), v_zero);
                mu_v[c] = mv;
                if (unbiased && vminvq_u32(vcgtq_f32(mv, v_mumin)) == 0u) {
                    return 0;
                }
                sinr_v[c] = vdivq_f32(mv, vmaxq_f32(s2w, v_floor));
            } else {
                mu_v[c] = v_one;
                sinr_v[c] = vdivq_f32(v_one, vmaxq_f32(wcc, v_floor));
            }
            if (sinr4 != NULL &&
                vmaxvq_u32(vceqq_u32(
                    vandq_u32(vreinterpretq_u32_f32(sinr_v[c]), exp_m),
                    exp_m)) != 0u) {
                return 0;
            }
        }
        if (unbiased && nv_pos) {
            for (uint32_t i = 0u; i < nt; i++) {
                zr[i] = vdivq_f32(zr[i], mu_v[i]);
                zi[i] = vdivq_f32(zi[i], mu_v[i]);
            }
        }
    }

    for (uint32_t i = 0u; i < nt; i++) {
        nf_any = vorrq_u32(
            nf_any,
            vorrq_u32(vceqq_u32(vandq_u32(vreinterpretq_u32_f32(zr[i]), exp_m),
                                exp_m),
                      vceqq_u32(vandq_u32(vreinterpretq_u32_f32(zi[i]), exp_m),
                                exp_m)));
    }
    if (vmaxvq_u32(nf_any) != 0u) return 0;

    const size_t x_stride = (size_t)nt * 2u;
    for (uint32_t i = 0u; i < nt; i++) {
        float tr[4], ti[4];
        vst1q_f32(tr, zr[i]);
        vst1q_f32(ti, zi[i]);
        for (uint32_t t = 0u; t < 4u; t++) {
            x4[(size_t)t * x_stride + 2u * i] = tr[t];
            x4[(size_t)t * x_stride + 2u * i + 1u] = ti[t];
        }
        if (sinr4 != NULL) {
            float ts[4];
            vst1q_f32(ts, sinr_v[i]);
            for (uint32_t t = 0u; t < 4u; t++) {
                sinr4[(size_t)t * (size_t)nt + i] = ts[t];
            }
        }
    }
    return 1;
}

static bm_status mimo_qrsic_scalar_one(const float *H, const float *y, float nv,
                                       float *x_out, float *sinr_out,
                                       uint32_t nr, uint32_t nt, uint32_t nsym,
                                       uint32_t sic_bits)
{
    if (!isfinite(nv)) return BM_ERR_NONFINITE;
    if (nv < 0.0f) return BM_ERR_RANGE;
    if (nv > 0.0f && !isfinite(1.0f / nv)) return BM_ERR_RANGE;

    const uint32_t m_aug = nv > 0.0f ? (nr + nt) : nr;
    const float sigma = nv > 0.0f ? sqrtf(nv) : 0.0f;
    float Ar[32 * 16], Ai[32 * 16];
    for (uint32_t r = 0u; r < nr; r++) {
        for (uint32_t c = 0u; c < nt; c++) {
            const float re = H[2u * (r * nt + c)];
            const float im = H[2u * (r * nt + c) + 1u];
            if (!isfinite(re) || !isfinite(im)) return BM_ERR_NONFINITE;
            Ar[r * nt + c] = re;
            Ai[r * nt + c] = im;
        }
    }
    if (nv > 0.0f) {
        for (uint32_t r = 0u; r < nt; r++) {
            for (uint32_t c = 0u; c < nt; c++) {
                Ar[(nr + r) * nt + c] = (r == c) ? sigma : 0.0f;
                Ai[(nr + r) * nt + c] = 0.0f;
            }
        }
    }

    // Store Householder reflectors and apply to every RHS vector.
    float vr[16][32], vi[16][32], beta_arr[16], phr[16], phi[16];
    for (uint32_t k = 0u; k < nt; k++) {
        float norm2 = 0.0f;
        for (uint32_t r = k; r < m_aug; r++) {
            const float re = Ar[r * nt + k], im = Ai[r * nt + k];
            norm2 = fmaf(re, re, fmaf(im, im, norm2));
        }
        if (!isfinite(norm2)) return BM_ERR_NONFINITE;
        if (norm2 <= COMM_CHOL_EPS) return BM_ERR_RANGE;
        const float alpha = sqrtf(norm2);
        const float x0r = Ar[k * nt + k], x0i = Ai[k * nt + k];
        const float abs0 = hypotf(x0r, x0i);
        const float pr = abs0 > 0.0f ? (x0r / abs0) : 1.0f;
        const float pi = abs0 > 0.0f ? (x0i / abs0) : 0.0f;
        // Phase rotation q_phase = -conj(p) makes R[k, k] == +alpha > 0.
        phr[k] = -pr;
        phi[k] = pi;

        float vnorm2 = 0.0f;
        for (uint32_t r = k; r < m_aug; r++) {
            float cr = Ar[r * nt + k], ci = Ai[r * nt + k];
            if (r == k) {
                cr += alpha * pr;
                ci += alpha * pi;
            }
            vr[k][r] = cr;
            vi[k][r] = ci;
            vnorm2 = fmaf(cr, cr, fmaf(ci, ci, vnorm2));
        }
        if (!isfinite(vnorm2) || vnorm2 <= 0.0f) return BM_ERR_RANGE;
        const float beta = 2.0f / vnorm2;
        beta_arr[k] = beta;

        Ar[k * nt + k] = alpha;
        Ai[k * nt + k] = 0.0f;
        for (uint32_t r = k + 1u; r < m_aug; r++) {
            Ar[r * nt + k] = 0.0f;
            Ai[r * nt + k] = 0.0f;
        }
        for (uint32_t j = k + 1u; j < nt; j++) {
            float dr = 0.0f, di = 0.0f;
            for (uint32_t r = k; r < m_aug; r++) {
                dr = fmaf(vr[k][r], Ar[r * nt + j],
                          fmaf(vi[k][r], Ai[r * nt + j], dr));
                di = fmaf(vr[k][r], Ai[r * nt + j],
                          fmaf(-vi[k][r], Ar[r * nt + j], di));
            }
            dr *= beta;
            di *= beta;
            for (uint32_t r = k; r < m_aug; r++) {
                Ar[r * nt + j] -= fmaf(vr[k][r], dr, -vi[k][r] * di);
                Ai[r * nt + j] -= fmaf(vr[k][r], di, vi[k][r] * dr);
            }
            float rr, ri;
            cmul_f32(phr[k], phi[k], Ar[k * nt + j], Ai[k * nt + j], &rr, &ri);
            Ar[k * nt + j] = rr;
            Ai[k * nt + j] = ri;
        }
    }

    if (sinr_out != NULL) {
        for (uint32_t k = 0u; k < nt; k++) {
            const float rkk2 = Ar[k * nt + k] * Ar[k * nt + k];
            const float snr = nv > 0.0f ? (fmaxf(rkk2 - nv, 0.0f) / nv) : rkk2;
            if (!isfinite(snr)) return BM_ERR_NONFINITE;
            sinr_out[k] = snr;
        }
    }

    const uint32_t qm = sic_bits >> 1u;
    const float qscale = sic_bits > 0u ? bm_comm_qam_norm_scale(sic_bits) : 0.0f;
    for (uint32_t m = 0u; m < nsym; m++) {
        const float *ym = y + (size_t)m * (size_t)nr * 2u;
        float br[32], bi[32];
        for (uint32_t r = 0u; r < nr; r++) {
            br[r] = ym[2u * r];
            bi[r] = ym[2u * r + 1u];
            if (!isfinite(br[r]) || !isfinite(bi[r])) return BM_ERR_NONFINITE;
        }
        for (uint32_t r = nr; r < m_aug; r++) {
            br[r] = 0.0f;
            bi[r] = 0.0f;
        }
        for (uint32_t k = 0u; k < nt; k++) {
            float dr = 0.0f, di = 0.0f;
            for (uint32_t r = k; r < m_aug; r++) {
                dr = fmaf(vr[k][r], br[r], fmaf(vi[k][r], bi[r], dr));
                di = fmaf(vr[k][r], bi[r], fmaf(-vi[k][r], br[r], di));
            }
            dr *= beta_arr[k];
            di *= beta_arr[k];
            for (uint32_t r = k; r < m_aug; r++) {
                br[r] -= fmaf(vr[k][r], dr, -vi[k][r] * di);
                bi[r] -= fmaf(vr[k][r], di, vi[k][r] * dr);
            }
            float rr, ri;
            cmul_f32(phr[k], phi[k], br[k], bi[k], &rr, &ri);
            br[k] = rr;
            bi[k] = ri;
        }

        float xcr[16], xci[16];
        float *xm = x_out + (size_t)m * (size_t)nt * 2u;
        for (int k = (int)nt - 1; k >= 0; k--) {
            float sr = br[k], si = bi[k];
            for (uint32_t j = (uint32_t)k + 1u; j < nt; j++) {
                const float rr = Ar[(uint32_t)k * nt + j];
                const float ri = Ai[(uint32_t)k * nt + j];
                sr -= fmaf(rr, xcr[j], -ri * xci[j]);
                si -= fmaf(rr, xci[j], ri * xcr[j]);
            }
            const float inv_d = 1.0f / Ar[(uint32_t)k * nt + (uint32_t)k];
            const float xh_r = sr * inv_d;
            const float xh_i = si * inv_d;
            if (!isfinite(xh_r) || !isfinite(xh_i)) return BM_ERR_NONFINITE;
            xm[2u * (uint32_t)k] = xh_r;
            xm[2u * (uint32_t)k + 1u] = xh_i;
            if (sic_bits > 0u) {
                xcr[k] = pam_hard_slice(xh_r, qm, qscale);
                xci[k] = pam_hard_slice(xh_i, qm, qscale);
            } else {
                xcr[k] = xh_r;
                xci[k] = xh_i;
            }
        }
    }
    return BM_OK;
}

typedef struct mimo_job {
    const float *H;
    const float *y;
    const float *noise_vec;
    float *x_out;
    float *sinr_out;
    const bm_comm_mimo_params *params;
    uint32_t start;
    uint32_t end;
    uint32_t parts;
    int err;
} mimo_job;

static void mimo_worker(void *vctx, uint32_t part)
{
    mimo_job *job = (mimo_job *)vctx;
    const uint32_t total = job->end - job->start;
    const uint32_t s0 =
        job->start + (uint32_t)(((uint64_t)total * part) / job->parts);
    const uint32_t s1 =
        job->start + (uint32_t)(((uint64_t)total * (part + 1u)) / job->parts);
    if (s0 >= s1) return;

    const bm_comm_mimo_params *p = job->params;
    const uint32_t nr = p->n_rx, nt = p->n_tx;
    const uint32_t nsym = p->n_sym == 0u ? 1u : p->n_sym;
    const int unbiased = (p->flags & BM_COMM_FLAG_MIMO_UNBIASED) != 0u;
    const size_t h_st = (size_t)nr * (size_t)nt * 2u;
    const size_t y_st = (size_t)nsym * (size_t)nr * 2u;
    const size_t x_st = (size_t)nsym * (size_t)nt * 2u;

    uint32_t s = s0;
    if (p->method == BM_COMM_MIMO_MMSE && nsym == 1u) {
        for (; s + 4u <= s1; s += 4u) {
            if (mimo_mmse_neon4(
                    job->H + (size_t)s * h_st, job->y + (size_t)s * y_st,
                    job->noise_vec != NULL ? job->noise_vec + s : NULL,
                    p->noise_var, job->x_out + (size_t)s * x_st,
                    job->sinr_out != NULL ? job->sinr_out + (size_t)s * nt
                                          : NULL,
                    nr, nt, unbiased)) {
                continue;
            }
            for (uint32_t t = 0u; t < 4u; t++) {
                const uint32_t idx = s + t;
                const float nv = job->noise_vec != NULL ? job->noise_vec[idx]
                                                        : p->noise_var;
                bm_status st = mimo_mmse_scalar_one(
                    job->H + (size_t)idx * h_st, job->y + (size_t)idx * y_st,
                    nv, job->x_out + (size_t)idx * x_st,
                    job->sinr_out != NULL ? job->sinr_out + (size_t)idx * nt
                                          : NULL,
                    nr, nt, nsym, unbiased);
                if (st != BM_OK) atomic_record_err(&job->err, st);
            }
        }
    }
    for (; s < s1; s++) {
        const float nv =
            job->noise_vec != NULL ? job->noise_vec[s] : p->noise_var;
        bm_status st;
        if (p->method == BM_COMM_MIMO_MMSE) {
            st = mimo_mmse_scalar_one(
                job->H + (size_t)s * h_st, job->y + (size_t)s * y_st, nv,
                job->x_out + (size_t)s * x_st,
                job->sinr_out != NULL ? job->sinr_out + (size_t)s * nt : NULL,
                nr, nt, nsym, unbiased);
        } else {
            st = mimo_qrsic_scalar_one(
                job->H + (size_t)s * h_st, job->y + (size_t)s * y_st, nv,
                job->x_out + (size_t)s * x_st,
                job->sinr_out != NULL ? job->sinr_out + (size_t)s * nt : NULL,
                nr, nt, nsym, p->sic_qam_bits);
        }
        if (st != BM_OK) atomic_record_err(&job->err, st);
    }
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_comm_mimo_detect_range(
    const float *H, const float *y, const float *noise_vec, float *x_out,
    float *sinr_out, const bm_comm_mimo_params *params, uint32_t s_start,
    uint32_t s_end)
{
    if (s_start >= s_end) return BM_OK;
    const uint32_t count = s_end - s_start;
    const uint32_t n_thr = resolve_threads(params->threads, count, 16u);
    mimo_job job = {H,      y,     noise_vec, x_out, sinr_out,
                    params, s_start, s_end,   n_thr, BM_OK};
    if (n_thr <= 1u) {
        mimo_worker(&job, 0u);
    } else {
        bm_sme_pool_run(mimo_worker, &job, n_thr);
    }
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_RELAXED);
}

bm_status bm_cpu_comm_mimo_detect_f32(const float *H, const float *y,
                                      const float *noise_vec, float *x_out,
                                      float *sinr_out,
                                      const bm_comm_mimo_params *params,
                                      bm_comm_info *info)
{
    bm_status st = bm_comm_mimo_params_check(params);
    if (st != BM_OK) return st;
    if (H == NULL || y == NULL || x_out == NULL) return BM_ERR_ARG;

    const uint32_t nsym = params->n_sym == 0u ? 1u : params->n_sym;
    const size_t hb = (size_t)params->n_sc * params->n_rx * params->n_tx * 8u;
    const size_t yb = (size_t)params->n_sc * nsym * params->n_rx * 8u;
    const size_t nb = noise_vec != NULL ? (size_t)params->n_sc * 4u : 0u;
    const size_t xb = (size_t)params->n_sc * nsym * params->n_tx * 8u;
    const size_t sb =
        sinr_out != NULL ? (size_t)params->n_sc * params->n_tx * 4u : 0u;
    const void *outs[2] = {x_out, sinr_out};
    const size_t olens[2] = {xb, sb};
    const void *ins[3] = {H, y, noise_vec};
    const size_t ilens[3] = {hb, yb, nb};
    if (check_ptr_overlaps(outs, olens, 2, ins, ilens, 3)) return BM_ERR_ARG;

    st = bm_cpu_comm_mimo_detect_range(H, y, noise_vec, x_out, sinr_out, params,
                                       0u, params->n_sc);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->n_sc;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4: Batched QC-LDPC Normalized / Offset Min-Sum BP Decoder (NEON)
// ---------------------------------------------------------------------------

static inline int ldpc_check_syndrome_post(const bm_comm_ldpc_graph *g,
                                           const float *post)
{
    const uint32_t mb = g->n_bg_rows;
    const uint32_t z = g->lifting_z;
    for (uint32_t r = 0u; r < mb; r++) {
        const uint32_t es = g->row_ptr[r];
        const uint32_t ee = g->row_ptr[r + 1u];
        uint32_t i = 0u;
        for (; i + 4u <= z; i += 4u) {
            uint32x4_t acc = vdupq_n_u32(0u);
            for (uint32_t e = es; e < ee; e++) {
                const float *col = post + (size_t)g->row_col[e] * z;
                const uint32_t sh = g->row_shift[e];
                uint32_t v0 = i + sh;
                if (v0 >= z) v0 -= z;
                float32x4_t lv;
                if (v0 + 4u <= z) {
                    lv = vld1q_f32(col + v0);
                } else {
                    float tmp[4];
                    for (uint32_t t = 0u; t < 4u; t++) {
                        uint32_t vi = v0 + t;
                        if (vi >= z) vi -= z;
                        tmp[t] = col[vi];
                    }
                    lv = vld1q_f32(tmp);
                }
                // Sign bit of float: 1 if < 0 (Wait: -0.0f is NOT < 0.0f!)
                acc = veorq_u32(acc, vcltq_f32(lv, vdupq_n_f32(0.0f)));
            }
            if (vmaxvq_u32(acc) != 0u) return 0;
        }
        for (; i < z; i++) {
            uint32_t acc = 0u;
            for (uint32_t e = es; e < ee; e++) {
                uint32_t vi = i + g->row_shift[e];
                if (vi >= z) vi -= z;
                acc ^= (post[(size_t)g->row_col[e] * z + vi] < 0.0f) ? 1u : 0u;
            }
            if (acc != 0u) return 0;
        }
    }
    return 1;
}

typedef struct ldpc_job {
    const bm_comm_ldpc_graph *graph;
    const float *llr_in;
    float *llr_out;
    uint8_t *bits_out;
    uint32_t *iters_out;
    uint8_t *converged_out;
    const bm_comm_ldpc_params *params;
    float *scratch;
    size_t per_thr_floats;
    uint32_t start;
    uint32_t end;
    uint32_t parts;
    int err;
    uint32_t total_iters;
    uint32_t converged_cnt;
} ldpc_job;

static void ldpc_worker(void *vctx, uint32_t part)
{
    ldpc_job *job = (ldpc_job *)vctx;
    const uint32_t total = job->end - job->start;
    const uint32_t b0 =
        job->start + (uint32_t)(((uint64_t)total * part) / job->parts);
    const uint32_t b1 =
        job->start + (uint32_t)(((uint64_t)total * (part + 1u)) / job->parts);
    if (b0 >= b1) return;

    const bm_comm_ldpc_graph *g = job->graph;
    const bm_comm_ldpc_params *p = job->params;
    const uint32_t mb = g->n_bg_rows;
    const uint32_t nb = g->n_bg_cols;
    const uint32_t z = g->lifting_z;
    const uint32_t n_code = nb * z;
    const size_t n_bytes = ((size_t)n_code + 7u) >> 3u;
    const uint32_t ne = g->n_edges;
    const float alpha = p->alpha > 0.0f ? p->alpha : COMM_DEFAULT_ALPHA;
    const float beta = p->beta;
    const float clip = p->llr_clip > 0.0f ? p->llr_clip : COMM_DEFAULT_LLR_CLIP;
    const int is_oms = (p->method == BM_COMM_LDPC_OMS);
    const int early = (p->flags & BM_COMM_FLAG_LDPC_EARLY_EXIT) != 0u;

    float *base = job->scratch + (size_t)part * job->per_thr_floats;
    float *post = base;
    float *c2v = post + n_code;
    float *qrow = c2v + (size_t)ne * (size_t)z;

    const float32x4_t v_clip = vdupq_n_f32(clip);
    const float32x4_t v_nclip = vdupq_n_f32(-clip);
    const float32x4_t v_zero = vdupq_n_f32(0.0f);
    const float32x4_t v_alpha = vdupq_n_f32(alpha);
    const float32x4_t v_beta = vdupq_n_f32(beta);
    const uint32x4_t v_sign_mask = vdupq_n_u32(0x80000000u);

    uint32_t loc_iters = 0u;
    uint32_t loc_conv = 0u;

    for (uint32_t b = b0; b < b1; b++) {
        const float *lin = job->llr_in + (size_t)b * (size_t)n_code;
        int bad_nf = 0;
        for (uint32_t i = 0u; i < n_code; i++) {
            const float v = lin[i];
            if (!isfinite(v)) bad_nf = 1;
            post[i] = v;
        }
        if (bad_nf) {
            atomic_record_err(&job->err, BM_ERR_NONFINITE);
            continue;
        }

        uint32_t it_done = 0u;
        int conv = 0;
        if (early && ldpc_check_syndrome_post(g, post)) {
            conv = 1;
            it_done = 0u;
        } else {
            memset(c2v, 0, (size_t)ne * (size_t)z * sizeof(float));
            for (uint32_t it = 1u; it <= p->max_iters; it++) {
                // Check-Node Update (CNU) with 4-wide NEON across lifting Z.
                for (uint32_t r = 0u; r < mb; r++) {
                    const uint32_t es = g->row_ptr[r];
                    const uint32_t ee = g->row_ptr[r + 1u];
                    const uint32_t deg = ee - es;
                    uint32_t i = 0u;
                    for (; i + 4u <= z; i += 4u) {
                        float32x4_t min1 = vdupq_n_f32(INFINITY);
                        float32x4_t min2 = vdupq_n_f32(INFINITY);
                        uint32x4_t arg1 = vdupq_n_u32(0u);
                        uint32x4_t tot_sgn = vdupq_n_u32(0u);
                        for (uint32_t d = 0u; d < deg; d++) {
                            const uint32_t e = es + d;
                            const float *col = post + (size_t)g->row_col[e] * z;
                            const uint32_t sh = g->row_shift[e];
                            uint32_t v0 = i + sh;
                            if (v0 >= z) v0 -= z;
                            float32x4_t pv;
                            if (v0 + 4u <= z) {
                                pv = vld1q_f32(col + v0);
                            } else {
                                float tmp[4];
                                for (uint32_t t = 0u; t < 4u; t++) {
                                    uint32_t vi = v0 + t;
                                    if (vi >= z) vi -= z;
                                    tmp[t] = col[vi];
                                }
                                pv = vld1q_f32(tmp);
                            }
                            float32x4_t old = vld1q_f32(c2v + (size_t)e * z + i);
                            float32x4_t qv =
                                vminq_f32(v_clip, vmaxq_f32(v_nclip,
                                                            vsubq_f32(pv, old)));
                            vst1q_f32(qrow + (size_t)d * z + i, qv);
                            uint32x4_t sgn =
                                vandq_u32(vcltq_f32(qv, v_zero), v_sign_mask);
                            tot_sgn = veorq_u32(tot_sgn, sgn);
                            float32x4_t mag = vabsq_f32(qv);
                            uint32x4_t lt1 = vcltq_f32(mag, min1);
                            min2 = vbslq_f32(lt1, min1, vminq_f32(min2, mag));
                            min1 = vbslq_f32(lt1, mag, min1);
                            arg1 = vbslq_u32(lt1, vdupq_n_u32(d), arg1);
                        }
                        float32x4_t s_m1 =
                            is_oms ? vmaxq_f32(vsubq_f32(min1, v_beta), v_zero)
                                   : vmulq_f32(min1, v_alpha);
                        float32x4_t s_m2 =
                            is_oms ? vmaxq_f32(vsubq_f32(min2, v_beta), v_zero)
                                   : vmulq_f32(min2, v_alpha);
                        for (uint32_t d = 0u; d < deg; d++) {
                            const uint32_t e = es + d;
                            float32x4_t qv = vld1q_f32(qrow + (size_t)d * z + i);
                            uint32x4_t sgn =
                                vandq_u32(vcltq_f32(qv, v_zero), v_sign_mask);
                            uint32x4_t out_s = veorq_u32(tot_sgn, sgn);
                            uint32x4_t is_a = vceqq_u32(arg1, vdupq_n_u32(d));
                            float32x4_t omag = vbslq_f32(is_a, s_m2, s_m1);
                            float32x4_t outv = vreinterpretq_f32_u32(
                                vorrq_u32(vreinterpretq_u32_f32(omag), out_s));
                            vst1q_f32(c2v + (size_t)e * z + i, outv);
                        }
                    }
                    for (; i < z; i++) {
                        float min1 = INFINITY, min2 = INFINITY;
                        uint32_t arg1 = 0u, tot_sgn = 0u;
                        for (uint32_t d = 0u; d < deg; d++) {
                            const uint32_t e = es + d;
                            uint32_t vi = i + g->row_shift[e];
                            if (vi >= z) vi -= z;
                            float qv = post[(size_t)g->row_col[e] * z + vi] -
                                       c2v[(size_t)e * z + i];
                            if (qv > clip) qv = clip;
                            if (qv < -clip) qv = -clip;
                            qrow[(size_t)d * z + i] = qv;
                            const uint32_t sgn = (qv < 0.0f) ? 1u : 0u;
                            tot_sgn ^= sgn;
                            const float mag = fabsf(qv);
                            if (mag < min1) {
                                min2 = min1;
                                min1 = mag;
                                arg1 = d;
                            } else if (mag < min2) {
                                min2 = mag;
                            }
                        }
                        const float s_m1 =
                            is_oms ? fmaxf(min1 - beta, 0.0f) : alpha * min1;
                        const float s_m2 =
                            is_oms ? fmaxf(min2 - beta, 0.0f) : alpha * min2;
                        for (uint32_t d = 0u; d < deg; d++) {
                            const uint32_t e = es + d;
                            const uint32_t sgn =
                                (qrow[(size_t)d * z + i] < 0.0f) ? 1u : 0u;
                            const float mag = (d == arg1) ? s_m2 : s_m1;
                            c2v[(size_t)e * z + i] =
                                ((tot_sgn ^ sgn) != 0u) ? -mag : mag;
                        }
                    }
                }

                // Variable-Node Update (VNU) with 4-wide NEON.
                for (uint32_t c = 0u; c < nb; c++) {
                    const uint32_t cs = g->col_ptr[c];
                    const uint32_t ce = g->col_ptr[c + 1u];
                    const float *lcol = lin + (size_t)c * z;
                    float *pcol = post + (size_t)c * z;
                    uint32_t v = 0u;
                    for (; v + 4u <= z; v += 4u) {
                        float32x4_t acc = vld1q_f32(lcol + v);
                        for (uint32_t k = cs; k < ce; k++) {
                            const uint32_t e = g->col_edge[k];
                            const float *erow = c2v + (size_t)e * z;
                            const uint32_t sh = g->row_shift[e];
                            uint32_t zi = v >= sh ? (v - sh) : (v + z - sh);
                            float32x4_t mv;
                            if (zi + 4u <= z) {
                                mv = vld1q_f32(erow + zi);
                            } else {
                                float tmp[4];
                                for (uint32_t t = 0u; t < 4u; t++) {
                                    uint32_t idx = zi + t;
                                    if (idx >= z) idx -= z;
                                    tmp[t] = erow[idx];
                                }
                                mv = vld1q_f32(tmp);
                            }
                            acc = vaddq_f32(acc, mv);
                        }
                        vst1q_f32(pcol + v, acc);
                    }
                    for (; v < z; v++) {
                        float acc = lcol[v];
                        for (uint32_t k = cs; k < ce; k++) {
                            const uint32_t e = g->col_edge[k];
                            const uint32_t sh = g->row_shift[e];
                            const uint32_t zi = v >= sh ? (v - sh) : (v + z - sh);
                            acc += c2v[(size_t)e * z + zi];
                        }
                        pcol[v] = acc;
                    }
                }

                it_done = it;
                if (early || it == p->max_iters) {
                    if (ldpc_check_syndrome_post(g, post)) {
                        conv = 1;
                        if (early) break;
                    }
                }
            }
        }

        for (uint32_t i = 0u; i < n_code; i++) {
            if (!isfinite(post[i])) bad_nf = 1;
        }
        if (bad_nf) atomic_record_err(&job->err, BM_ERR_NONFINITE);

        if (job->llr_out != NULL) {
            memcpy(job->llr_out + (size_t)b * (size_t)n_code, post,
                   (size_t)n_code * sizeof(float));
        }
        if (job->bits_out != NULL) {
            uint8_t *bo = job->bits_out + (size_t)b * n_bytes;
            memset(bo, 0, n_bytes);
            for (uint32_t i = 0u; i < n_code; i++) {
                if (post[i] < 0.0f) set_bit(bo, i, 1u);
            }
        }
        if (job->iters_out != NULL) job->iters_out[b] = it_done;
        if (job->converged_out != NULL) job->converged_out[b] = (uint8_t)conv;
        loc_iters += it_done;
        loc_conv += (uint32_t)conv;
    }

    __atomic_fetch_add(&job->total_iters, loc_iters, __ATOMIC_RELAXED);
    __atomic_fetch_add(&job->converged_cnt, loc_conv, __ATOMIC_RELAXED);
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_comm_ldpc_decode_range(
    const bm_comm_ldpc_graph *graph, const float *llr_in, float *llr_out,
    uint8_t *bits_out, uint32_t *iters_out, uint8_t *converged_out,
    const bm_comm_ldpc_params *params, uint32_t b_start, uint32_t b_end,
    uint32_t *total_iters_out, uint32_t *converged_cnt_out)
{
    if (b_start >= b_end) {
        if (total_iters_out != NULL) *total_iters_out = 0u;
        if (converged_cnt_out != NULL) *converged_cnt_out = 0u;
        return BM_OK;
    }
    const uint32_t count = b_end - b_start;
    const uint32_t n_thr = resolve_threads(params->threads, count, 1u);
    const size_t n_code = (size_t)graph->n_bg_cols * (size_t)graph->lifting_z;
    const size_t per_thr =
        ((n_code + (size_t)graph->n_edges * (size_t)graph->lifting_z +
          (size_t)graph->max_row_deg * (size_t)graph->lifting_z + 15u) &
         ~(size_t)15u);
    int sc_slot = -1;
    float *sc_buf = (float *)comm_scratch_borrow(
        (size_t)n_thr * per_thr * sizeof(float), &sc_slot);
    if (sc_buf == NULL) return BM_ERR_MEMORY;
    ldpc_job job = {graph,   llr_in,   llr_out, bits_out,  iters_out,
                    converged_out, params, sc_buf, per_thr, b_start, b_end,
                    n_thr,   BM_OK,    0u,      0u};
    if (n_thr <= 1u) {
        ldpc_worker(&job, 0u);
    } else {
        bm_sme_pool_run(ldpc_worker, &job, n_thr);
    }
    comm_scratch_release(sc_slot, sc_buf);
    if (total_iters_out != NULL) {
        *total_iters_out = __atomic_load_n(&job.total_iters, __ATOMIC_RELAXED);
    }
    if (converged_cnt_out != NULL) {
        *converged_cnt_out =
            __atomic_load_n(&job.converged_cnt, __ATOMIC_RELAXED);
    }
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_RELAXED);
}

bm_status bm_cpu_comm_ldpc_decode_f32(const bm_comm_ldpc_graph *graph,
                                      const float *llr_in, float *llr_out,
                                      uint8_t *bits_out, uint32_t *iters_out,
                                      uint8_t *converged_out,
                                      const bm_comm_ldpc_params *params,
                                      bm_comm_info *info)
{
    bm_status st = bm_comm_ldpc_params_check(graph, params);
    if (st != BM_OK) return st;
    if (llr_in == NULL || (llr_out == NULL && bits_out == NULL)) {
        return BM_ERR_ARG;
    }
    const size_t n_code = (size_t)graph->n_bg_cols * (size_t)graph->lifting_z;
    const size_t n_bytes = (n_code + 7u) >> 3u;
    const size_t llr_b = (size_t)params->batch * n_code * sizeof(float);
    const size_t bit_b = (size_t)params->batch * n_bytes;
    const size_t it_b = (size_t)params->batch * sizeof(uint32_t);
    const size_t cv_b = (size_t)params->batch;
    const void *outs[4] = {llr_out, bits_out, iters_out, converged_out};
    const size_t olens[4] = {llr_out != NULL ? llr_b : 0u,
                             bits_out != NULL ? bit_b : 0u,
                             iters_out != NULL ? it_b : 0u,
                             converged_out != NULL ? cv_b : 0u};
    const void *ins[1] = {llr_in};
    const size_t ilens[1] = {llr_b};
    if (check_ptr_overlaps(outs, olens, 4, ins, ilens, 1)) return BM_ERR_ARG;

    uint32_t tot_it = 0u, conv_cnt = 0u;
    st = bm_cpu_comm_ldpc_decode_range(graph, llr_in, llr_out, bits_out,
                                       iters_out, converged_out, params, 0u,
                                       params->batch, &tot_it, &conv_cnt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->total_iters = tot_it;
        info->converged_count = conv_cnt;
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 5: Batched 5G NR Polar SC / SCL Decoder (NEON + Exact Rate-0/Rep)
// ---------------------------------------------------------------------------

static inline float polar_f_exact(float a, float b)
{
    const float mag = fminf(fabsf(a), fabsf(b));
    const float sgn = ((a < 0.0f) ^ (b < 0.0f)) ? -1.0f : 1.0f;
    const float apb = fabsf(a + b);
    const float amb = fabsf(a - b);
    const float c1 = apb < 30.0f ? log1pf(expf(-apb)) : 0.0f;
    const float c2 = amb < 30.0f ? log1pf(expf(-amb)) : 0.0f;
    return sgn * mag + c1 - c2;
}

static inline float polar_pm_penalty(float llr, uint8_t bit, int exact_f)
{
    const float x = (bit == 0u) ? llr : -llr;
    if (!exact_f) return x < 0.0f ? -x : 0.0f;
    const float ax = fabsf(x);
    const float base = x < 0.0f ? -x : 0.0f;
    return base + (ax < 30.0f ? log1pf(expf(-ax)) : 0.0f);
}

static inline void polar_f_stage(const float *src, float *dst, uint32_t half,
                                 int exact_f)
{
    if (!exact_f) {
        uint32_t j = 0u;
        const uint32x4_t smask = vdupq_n_u32(0x80000000u);
        for (; j + 4u <= half; j += 4u) {
            float32x4_t a = vld1q_f32(src + j);
            float32x4_t b = vld1q_f32(src + j + half);
            float32x4_t m = vminq_f32(vabsq_f32(a), vabsq_f32(b));
            uint32x4_t s = vandq_u32(
                veorq_u32(vreinterpretq_u32_f32(a), vreinterpretq_u32_f32(b)),
                smask);
            vst1q_f32(dst + j, vreinterpretq_f32_u32(
                                   vorrq_u32(vreinterpretq_u32_f32(m), s)));
        }
        for (; j < half; j++) {
            const float a = src[j], b = src[j + half];
            const float m = fminf(fabsf(a), fabsf(b));
            dst[j] = ((a < 0.0f) ^ (b < 0.0f)) ? -m : m;
        }
    } else {
        for (uint32_t j = 0u; j < half; j++) {
            dst[j] = polar_f_exact(src[j], src[j + half]);
        }
    }
}

static inline void polar_g_stage(const float *src, const uint8_t *beta_l,
                                 float *dst, uint32_t half)
{
    uint32_t j = 0u;
    for (; j + 4u <= half; j += 4u) {
        float32x4_t a = vld1q_f32(src + j);
        float32x4_t b = vld1q_f32(src + j + half);
        float sf[4] = {beta_l[j] ? -1.0f : 1.0f,
                       beta_l[j + 1u] ? -1.0f : 1.0f,
                       beta_l[j + 2u] ? -1.0f : 1.0f,
                       beta_l[j + 3u] ? -1.0f : 1.0f};
        vst1q_f32(dst + j, vfmaq_f32(b, a, vld1q_f32(sf)));
    }
    for (; j < half; j++) {
        dst[j] = (beta_l[j] ? -src[j] : src[j]) + src[j + half];
    }
}

typedef struct polar_scl_ws {
    // alpha[l][offset] for stages 0..n: stage s (size 2^s) starts at offset 2^s.
    float alpha[BM_COMM_POLAR_MAX_L][2u * BM_COMM_POLAR_MAX_N];
    // beta[l][offset]: stage s (size 2^s) starts at offset 2^s.
    uint8_t beta[BM_COMM_POLAR_MAX_L][2u * BM_COMM_POLAR_MAX_N];
    uint8_t u_hat[BM_COMM_POLAR_MAX_L][BM_COMM_POLAR_MAX_N];
    uint8_t u_tmp[BM_COMM_POLAR_MAX_L][BM_COMM_POLAR_MAX_N];
    uint8_t b_tmp[BM_COMM_POLAR_MAX_L][2u * BM_COMM_POLAR_MAX_N];
    // Lazy-copy pointer: a_ptr[l][s] selects which physical alpha slot path l
    // owns at stage s.
    uint8_t a_ptr[BM_COMM_POLAR_MAX_L][11];
    uint8_t a_ptr_tmp[BM_COMM_POLAR_MAX_L][11];
    float pm[BM_COMM_POLAR_MAX_L];
    uint32_t active_l;
    uint32_t max_l;
    uint32_t n_log;
    int exact_f;
    const uint8_t *frozen;
    uint32_t f_prefix[BM_COMM_POLAR_MAX_N + 1u]; // count of unfrozen bits in [0, i)
} polar_scl_ws;

static inline uint32_t unfrozen_in(const polar_scl_ws *ws, uint32_t lo,
                                   uint32_t hi)
{
    return ws->f_prefix[hi] - ws->f_prefix[lo];
}

// Ensures physical alpha slot at stage s is owned uniquely by each active path
// (simple indexed write: path l writes into physical slot l at stage s and
// updates a_ptr[l][s] = l).
static void polar_scl_prune_bit(polar_scl_ws *ws, uint32_t bit_idx,
                                const float *leaf_llr, uint32_t stage_leaf,
                                int is_rep, uint32_t rep_size,
                                const float *rep_pm0, const float *rep_pm1)
{
    const uint32_t al = ws->active_l;
    const uint32_t L = ws->max_l;

    if (al < L) {
        // Exact doubling without pruning.
        for (uint32_t l = 0u; l < al; l++) {
            const uint32_t dl = l + al;
            const float p0 = is_rep
                                 ? rep_pm0[l]
                                 : (ws->pm[l] +
                                    polar_pm_penalty(leaf_llr[l], 0u,
                                                     ws->exact_f));
            const float p1 = is_rep
                                 ? rep_pm1[l]
                                 : (ws->pm[l] +
                                    polar_pm_penalty(leaf_llr[l], 1u,
                                                     ws->exact_f));
            memcpy(ws->a_ptr[dl], ws->a_ptr[l], ws->n_log + 1u);
            memcpy(ws->u_hat[dl], ws->u_hat[l], bit_idx);
            // Copy partial sums at stages > stage_leaf that belong to parent.
            for (uint32_t s = stage_leaf + 1u; s <= ws->n_log; s++) {
                memcpy(ws->beta[dl] + (1u << s), ws->beta[l] + (1u << s),
                       1u << s);
            }
            ws->pm[l] = p0;
            ws->pm[dl] = p1;
            ws->u_hat[l][bit_idx] = 0u;
            ws->u_hat[dl][bit_idx] = 1u;
            if (is_rep) {
                memset(ws->beta[l] + rep_size, 0u, rep_size);
                memset(ws->beta[dl] + rep_size, 1u, rep_size);
            } else {
                ws->beta[l][1u] = 0u;
                ws->beta[dl][1u] = 1u;
            }
        }
        ws->active_l = al * 2u;
        return;
    }

    // 2*L -> L deterministic pruning (ties broken by smaller (parent, bit)).
    float cand_pm[2u * BM_COMM_POLAR_MAX_L];
    uint32_t cand_par[2u * BM_COMM_POLAR_MAX_L];
    uint8_t cand_bit[2u * BM_COMM_POLAR_MAX_L];
    for (uint32_t l = 0u; l < L; l++) {
        cand_pm[2u * l] =
            is_rep ? rep_pm0[l]
                   : (ws->pm[l] +
                      polar_pm_penalty(leaf_llr[l], 0u, ws->exact_f));
        cand_par[2u * l] = l;
        cand_bit[2u * l] = 0u;
        cand_pm[2u * l + 1u] =
            is_rep ? rep_pm1[l]
                   : (ws->pm[l] +
                      polar_pm_penalty(leaf_llr[l], 1u, ws->exact_f));
        cand_par[2u * l + 1u] = l;
        cand_bit[2u * l + 1u] = 1u;
    }
    uint32_t order[2u * BM_COMM_POLAR_MAX_L];
    for (uint32_t i = 0u; i < 2u * L; i++) order[i] = i;
    for (uint32_t i = 0u; i < L; i++) {
        uint32_t best = i;
        for (uint32_t j = i + 1u; j < 2u * L; j++) {
            const uint32_t oi = order[best], oj = order[j];
            if (cand_pm[oj] < cand_pm[oi] ||
                (cand_pm[oj] == cand_pm[oi] && oj < oi)) {
                best = j;
            }
        }
        const uint32_t t = order[i];
        order[i] = order[best];
        order[best] = t;
    }

    for (uint32_t nl = 0u; nl < L; nl++) {
        const uint32_t ci = order[nl];
        const uint32_t par = cand_par[ci];
        const uint8_t bit = cand_bit[ci];
        ws->pm[nl] = cand_pm[ci];
        memcpy(ws->a_ptr_tmp[nl], ws->a_ptr[par], ws->n_log + 1u);
        memcpy(ws->u_tmp[nl], ws->u_hat[par], bit_idx);
        ws->u_tmp[nl][bit_idx] = bit;
        for (uint32_t s = stage_leaf + 1u; s <= ws->n_log; s++) {
            memcpy(ws->b_tmp[nl] + (1u << s), ws->beta[par] + (1u << s),
                   1u << s);
        }
    }
    for (uint32_t nl = 0u; nl < L; nl++) {
        memcpy(ws->a_ptr[nl], ws->a_ptr_tmp[nl], ws->n_log + 1u);
        memcpy(ws->u_hat[nl], ws->u_tmp[nl], bit_idx + 1u);
        for (uint32_t s = stage_leaf + 1u; s <= ws->n_log; s++) {
            memcpy(ws->beta[nl] + (1u << s), ws->b_tmp[nl] + (1u << s),
                   1u << s);
        }
        if (is_rep) {
            memset(ws->beta[nl] + rep_size, ws->u_hat[nl][bit_idx], rep_size);
        } else {
            ws->beta[nl][1u] = ws->u_hat[nl][bit_idx];
        }
    }
}

static void polar_scl_recurse(polar_scl_ws *ws, uint32_t stage, uint32_t base)
{
    const uint32_t size = 1u << stage;
    const uint32_t unf = unfrozen_in(ws, base, base + size);

    // Exact Rate-0 algebraic identity under min-sum LLR-SCL!
    if (!ws->exact_f && unf == 0u) {
        for (uint32_t l = 0u; l < ws->active_l; l++) {
            const float *src = ws->alpha[ws->a_ptr[l][stage]] + size;
            float pen = 0.0f;
            for (uint32_t j = 0u; j < size; j++) {
                if (src[j] < 0.0f) pen -= src[j];
            }
            ws->pm[l] += pen;
            memset(ws->u_hat[l] + base, 0u, size);
            memset(ws->beta[l] + size, 0u, size);
        }
        return;
    }

    // Exact Repetition (Rep) algebraic identity under min-sum LLR-SCL!
    if (!ws->exact_f && stage >= 1u && unf == 1u &&
        ws->frozen[base + size - 1u] == 0u) {
        float pm0[BM_COMM_POLAR_MAX_L], pm1[BM_COMM_POLAR_MAX_L];
        for (uint32_t l = 0u; l < ws->active_l; l++) {
            const float *src = ws->alpha[ws->a_ptr[l][stage]] + size;
            float p0 = 0.0f, p1 = 0.0f;
            for (uint32_t j = 0u; j < size; j++) {
                if (src[j] < 0.0f) p0 -= src[j];
                else p1 += src[j];
            }
            pm0[l] = ws->pm[l] + p0;
            pm1[l] = ws->pm[l] + p1;
            memset(ws->u_hat[l] + base, 0u, size - 1u);
        }
        polar_scl_prune_bit(ws, base + size - 1u, NULL, stage, 1, size, pm0,
                            pm1);
        return;
    }

    if (stage == 0u) {
        if (ws->frozen[base] != 0u) {
            for (uint32_t l = 0u; l < ws->active_l; l++) {
                const float llr = ws->alpha[ws->a_ptr[l][0]][1u];
                ws->pm[l] += polar_pm_penalty(llr, 0u, ws->exact_f);
                ws->u_hat[l][base] = 0u;
                ws->beta[l][1u] = 0u;
            }
        } else {
            float llrs[BM_COMM_POLAR_MAX_L];
            for (uint32_t l = 0u; l < ws->active_l; l++) {
                llrs[l] = ws->alpha[ws->a_ptr[l][0]][1u];
            }
            polar_scl_prune_bit(ws, base, llrs, 0u, 0, 1u, NULL, NULL);
        }
        return;
    }

    const uint32_t half = size >> 1u;
    // Left child: f-stage into physical slot l at stage - 1.
    for (uint32_t l = 0u; l < ws->active_l; l++) {
        const float *src = ws->alpha[ws->a_ptr[l][stage]] + size;
        float *dst = ws->alpha[l] + half;
        polar_f_stage(src, dst, half, ws->exact_f);
        ws->a_ptr[l][stage - 1u] = (uint8_t)l;
    }
    polar_scl_recurse(ws, stage - 1u, base);

    // Save left-child beta into parent's left-half slot [size .. size+half-1].
    for (uint32_t l = 0u; l < ws->active_l; l++) {
        memcpy(ws->beta[l] + size, ws->beta[l] + half, half);
    }

    // Right child: g-stage using saved beta_L.
    for (uint32_t l = 0u; l < ws->active_l; l++) {
        const float *src = ws->alpha[ws->a_ptr[l][stage]] + size;
        const uint8_t *bl = ws->beta[l] + size;
        float *dst = ws->alpha[l] + half;
        polar_g_stage(src, bl, dst, half);
        ws->a_ptr[l][stage - 1u] = (uint8_t)l;
    }
    polar_scl_recurse(ws, stage - 1u, base + half);

    // Combine beta_L (at beta[l] + size) and beta_R (at beta[l] + half).
    for (uint32_t l = 0u; l < ws->active_l; l++) {
        uint8_t *bl = ws->beta[l] + size;
        const uint8_t *br = ws->beta[l] + half;
        for (uint32_t j = 0u; j < half; j++) {
            bl[j] ^= br[j];
            bl[j + half] = br[j];
        }
    }
}

typedef struct polar_job {
    const float *llr_in;
    const uint8_t *frozen_mask;
    uint8_t *u_hat_out;
    float *pm_out;
    uint8_t *crc_pass_out;
    const bm_comm_polar_params *params;
    uint32_t info_pos[BM_COMM_POLAR_MAX_N];
    uint32_t k_total;
    uint32_t start;
    uint32_t end;
    uint32_t parts;
    int err;
    uint32_t crc_pass_cnt;
} polar_job;

static void polar_worker(void *vctx, uint32_t part)
{
    polar_job *job = (polar_job *)vctx;
    const uint32_t total = job->end - job->start;
    const uint32_t b0 =
        job->start + (uint32_t)(((uint64_t)total * part) / job->parts);
    const uint32_t b1 =
        job->start + (uint32_t)(((uint64_t)total * (part + 1u)) / job->parts);
    if (b0 >= b1) return;

    const bm_comm_polar_params *p = job->params;
    const uint32_t n = p->n_bits;
    const size_t n_bytes = (size_t)n >> 3u;
    uint32_t n_log = 0u;
    while ((1u << n_log) < n) n_log++;

    polar_scl_ws *ws = (polar_scl_ws *)malloc(sizeof(polar_scl_ws));
    if (ws == NULL) {
        atomic_record_err(&job->err, BM_ERR_MEMORY);
        return;
    }
    ws->max_l = p->list_size;
    ws->n_log = n_log;
    ws->exact_f = (p->f_mode == BM_COMM_POLAR_EXACT_F);
    ws->frozen = job->frozen_mask;
    ws->f_prefix[0] = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        ws->f_prefix[i + 1u] =
            ws->f_prefix[i] + (job->frozen_mask[i] == 0u ? 1u : 0u);
    }

    uint8_t msg_buf[BM_COMM_POLAR_MAX_N];
    uint32_t loc_crc = 0u;

    for (uint32_t b = b0; b < b1; b++) {
        const float *lin = job->llr_in + (size_t)b * (size_t)n;
        int bad_nf = 0;
        for (uint32_t i = 0u; i < n; i++) {
            if (!isfinite(lin[i])) bad_nf = 1;
            ws->alpha[0][n + i] = lin[i];
        }
        if (bad_nf) {
            atomic_record_err(&job->err, BM_ERR_NONFINITE);
            continue;
        }
        ws->active_l = 1u;
        ws->pm[0] = 0.0f;
        for (uint32_t s = 0u; s <= n_log; s++) ws->a_ptr[0][s] = 0u;

        polar_scl_recurse(ws, n_log, 0u);

        // Sort surviving paths by ascending PM (tie-break by path index).
        uint32_t ord[BM_COMM_POLAR_MAX_L];
        for (uint32_t l = 0u; l < ws->active_l; l++) ord[l] = l;
        for (uint32_t i = 0u; i < ws->active_l; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1u; j < ws->active_l; j++) {
                const uint32_t oi = ord[best], oj = ord[j];
                if (ws->pm[oj] < ws->pm[oi] ||
                    (ws->pm[oj] == ws->pm[oi] && oj < oi)) {
                    best = j;
                }
            }
            const uint32_t t = ord[i];
            ord[i] = ord[best];
            ord[best] = t;
        }

        uint32_t winner = ord[0];
        uint8_t crc_ok = (p->crc_kind == BM_COMM_CRC_NONE) ? 1u : 0u;
        if (p->crc_kind != BM_COMM_CRC_NONE) {
            for (uint32_t i = 0u; i < ws->active_l; i++) {
                const uint32_t l = ord[i];
                for (uint32_t k = 0u; k < job->k_total; k++) {
                    msg_buf[k] = ws->u_hat[l][job->info_pos[k]];
                }
                if (bm_comm_crc_check(msg_buf, job->k_total, p->crc_kind)) {
                    winner = l;
                    crc_ok = 1u;
                    break;
                }
            }
        }

        if (!isfinite(ws->pm[winner])) {
            atomic_record_err(&job->err, BM_ERR_NONFINITE);
        }
        uint8_t *uo = job->u_hat_out + (size_t)b * n_bytes;
        memset(uo, 0, n_bytes);
        for (uint32_t i = 0u; i < n; i++) {
            if (ws->u_hat[winner][i] != 0u) set_bit(uo, i, 1u);
        }
        if (job->pm_out != NULL) job->pm_out[b] = ws->pm[winner];
        if (job->crc_pass_out != NULL) job->crc_pass_out[b] = crc_ok;
        loc_crc += (uint32_t)crc_ok;
    }

    __atomic_fetch_add(&job->crc_pass_cnt, loc_crc, __ATOMIC_RELAXED);
    free(ws);
}

__attribute__((visibility("hidden"))) bm_status bm_cpu_comm_polar_decode_range(
    const float *llr_in, const uint8_t *frozen_mask, uint8_t *u_hat_out,
    float *pm_out, uint8_t *crc_pass_out, const bm_comm_polar_params *params,
    uint32_t b_start, uint32_t b_end, uint32_t *crc_pass_cnt_out)
{
    uint32_t k_total = 0u;
    uint32_t info_pos[BM_COMM_POLAR_MAX_N];
    for (uint32_t i = 0u; i < params->n_bits; i++) {
        if (frozen_mask[i] == 0u) info_pos[k_total++] = i;
    }
    const uint32_t cl = crc_bit_len(params->crc_kind);
    if (params->crc_kind != BM_COMM_CRC_NONE && k_total <= cl) {
        return BM_ERR_ARG;
    }
    if (b_start >= b_end) {
        if (crc_pass_cnt_out != NULL) *crc_pass_cnt_out = 0u;
        return BM_OK;
    }

    const uint32_t count = b_end - b_start;
    const uint32_t n_thr = resolve_threads(params->threads, count, 1u);
    polar_job job;
    memset(&job, 0, sizeof job);
    job.llr_in = llr_in;
    job.frozen_mask = frozen_mask;
    job.u_hat_out = u_hat_out;
    job.pm_out = pm_out;
    job.crc_pass_out = crc_pass_out;
    job.params = params;
    memcpy(job.info_pos, info_pos, (size_t)k_total * sizeof(uint32_t));
    job.k_total = k_total;
    job.start = b_start;
    job.end = b_end;
    job.parts = n_thr;
    job.err = BM_OK;
    if (n_thr <= 1u) {
        polar_worker(&job, 0u);
    } else {
        bm_sme_pool_run(polar_worker, &job, n_thr);
    }
    if (crc_pass_cnt_out != NULL) {
        *crc_pass_cnt_out =
            __atomic_load_n(&job.crc_pass_cnt, __ATOMIC_RELAXED);
    }
    return (bm_status)__atomic_load_n(&job.err, __ATOMIC_RELAXED);
}

bm_status bm_cpu_comm_polar_decode_f32(const float *llr_in,
                                       const uint8_t *frozen_mask,
                                       uint8_t *u_hat_out, float *pm_out,
                                       uint8_t *crc_pass_out,
                                       const bm_comm_polar_params *params,
                                       bm_comm_info *info)
{
    bm_status st = bm_comm_polar_params_check(params);
    if (st != BM_OK) return st;
    if (llr_in == NULL || frozen_mask == NULL || u_hat_out == NULL) {
        return BM_ERR_ARG;
    }
    const size_t llr_b =
        (size_t)params->batch * (size_t)params->n_bits * sizeof(float);
    const size_t fz_b = (size_t)params->n_bits;
    const size_t u_b = (size_t)params->batch * ((size_t)params->n_bits >> 3u);
    const size_t pm_b = pm_out != NULL ? (size_t)params->batch * 4u : 0u;
    const size_t cp_b = crc_pass_out != NULL ? (size_t)params->batch : 0u;
    const void *outs[3] = {u_hat_out, pm_out, crc_pass_out};
    const size_t olens[3] = {u_b, pm_b, cp_b};
    const void *ins[2] = {llr_in, frozen_mask};
    const size_t ilens[2] = {llr_b, fz_b};
    if (check_ptr_overlaps(outs, olens, 3, ins, ilens, 2)) return BM_ERR_ARG;

    uint32_t crc_cnt = 0u;
    st = bm_cpu_comm_polar_decode_range(llr_in, frozen_mask, u_hat_out, pm_out,
                                        crc_pass_out, params, 0u, params->batch,
                                        &crc_cnt);
    if (st == BM_OK && info != NULL) {
        memset(info, 0, sizeof *info);
        info->cpu_items = params->batch;
        info->crc_pass_count = crc_cnt;
    }
    return st;
}
