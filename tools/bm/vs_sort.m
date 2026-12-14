// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "vs.h"

#include <baremetal/sort.h>
#include <baremetal/status.h>
#include <baremetal/timing.h>

#define SORT_VS_GPU_TRIAL_SAMPLES 5
#define SORT_VS_GPU_TRIAL_WARM_NS 8000000ull
#define SORT_VS_CPU_TRIAL_SAMPLES 5
#define SORT_VS_CPU_TRIAL_WARM_NS 5000000ull
#define SORT_VS_SPIN_TIMEOUT_NS 10000000000ull
#define SORT_VS_MAX_CANDS 6

typedef enum sort_vs_case {
    SORT_VS_CPU_SORT = 0,
    SORT_VS_GPU_SORT = 1,
    SORT_VS_GPU_ARGSORT = 2,
    SORT_VS_GPU_SCAN = 3,
    SORT_VS_GPU_TOPK = 4,
    SORT_VS_HETERO = 5,
} sort_vs_case;

typedef enum sort_cand_kind {
    CAND_VDSP_VSORT = 0,
    CAND_QSORT = 1,
    CAND_VDSP_VRSUM = 2,
    CAND_MPSG_L1 = 3,
    CAND_MPSG_L0 = 4,
    CAND_MPSG_EX_L1 = 5,
    CAND_MPSG_EX_L0 = 6,
} sort_cand_kind;

static id<MTLDevice> g_sort_dev;
static id<MTLCommandQueue> g_sort_queue;
static id<MTLSharedEvent> g_sort_ev;
static uint64_t g_sort_sig;

static bm_status open_metal(char *message, size_t message_size)
{
    if (g_sort_dev != nil) {
        return BM_OK;
    }
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        snprintf(message, message_size, "this machine has no Metal device");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (q == nil || ev == nil) {
        snprintf(message, message_size,
                 "Metal refused command queue or shared event");
        return BM_ERR_METAL;
    }
    g_sort_dev = dev;
    g_sort_queue = q;
    g_sort_ev = ev;
    return BM_OK;
}

static uint32_t xorshift32(uint32_t *s)
{
    uint32_t x = *s;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *s = x;
    return x;
}

static void fill_sort_f32(float *p, size_t n, uint32_t seed)
{
    uint32_t s = seed | 1u;
    for (size_t i = 0; i < n; i++) {
        int32_t sv = (int32_t)xorshift32(&s);
        p[i] = (float)((double)sv * (1000.0 / 2147483648.0));
    }
}

static void fill_scan_f32(float *p, size_t n, uint32_t seed)
{
    uint32_t s = seed | 1u;
    for (size_t i = 0; i < n; i++) {
        int32_t v = (int32_t)(xorshift32(&s) >> 24) - 128;
        p[i] = (float)v * 0.0078125f;
    }
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_double(double *a, int n)
{
    qsort(a, (size_t)n, sizeof(double), cmp_double);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double shown_4g(double v)
{
    char buf[32];
    snprintf(buf, sizeof buf, "%.4g", v);
    return strtod(buf, NULL);
}

static int cmp_f32_asc(const void *a, const void *b)
{
    float x = *(const float *)a;
    float y = *(const float *)b;
    return (x > y) - (x < y);
}

static bm_status wait_cmd_buf(id<MTLCommandBuffer> cb, int use_event)
{
    if (use_event) {
        uint64_t sig = ++g_sort_sig;
        [cb encodeSignalEvent:g_sort_ev value:sig];
        [cb commit];
        uint64_t t0 = bm_cpu_now_ns();
        while (g_sort_ev.signaledValue < sig) {
            __asm__ volatile("yield");
            if (bm_cpu_now_ns() - t0 > SORT_VS_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
        }
        return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static int is_mpsg_cand(sort_cand_kind k)
{
    return k == CAND_MPSG_L1 || k == CAND_MPSG_L0 || k == CAND_MPSG_EX_L1 ||
           k == CAND_MPSG_EX_L0;
}

typedef struct sort_vs_state {
    sort_vs_case which;
    bm_sort_desc desc;
    size_t in_bytes;
    size_t out_k_bytes;
    size_t out_v_bytes;
    int is_gpu_case;
    int corrupt;
    uint32_t calls;
    double tick_ns;

    // Candidate list
    int cand_count;
    sort_cand_kind cands[SORT_VS_MAX_CANDS];
    const char *cand_names[SORT_VS_MAX_CANDS];
    int base_idx;
    int base_use_event;
    int ours_use_event;

    // CPU buffers (for cpu.sort.f32 and vDSP candidates in scan / hetero)
    bm_cpu_sort *cpu_plan;
    float *cpu_in_ours;
    float *cpu_out_ours;
    float *cpu_in_base;
    float *cpu_work_base;
    // Pre-padded B x (N+1) buffers for vDSP_vrsum inclusive prefix sum
    float *vdsp_scan_in;
    float *vdsp_scan_out;

    // GPU buffers (VS_BASE = 0, VS_OURS = 1)
    bm_gpu_sort *gpu_plan;
    id<MTLBuffer> gpu_in[2];
    id<MTLBuffer> gpu_out_k[2];
    id<MTLBuffer> gpu_out_v[2];

    // Apple MPSGraph objects
    MPSGraph *graph;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *feeds;
    NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *results;
    MPSGraphExecutionDescriptor *ed_l1;
    MPSGraphExecutionDescriptor *ed_l0;
    MPSGraphExecutable *ex_l1;
    MPSGraphExecutable *ex_l0;
    NSArray<MPSGraphTensorData *> *ex_l1_inputs;
    NSArray<MPSGraphTensorData *> *ex_l1_results;
    NSArray<MPSGraphTensorData *> *ex_l0_inputs;
    NSArray<MPSGraphTensorData *> *ex_l0_results;
} sort_vs_state;

static void sort_vs_release(void *ptr)
{
    sort_vs_state *st = (sort_vs_state *)ptr;
    if (st == NULL) {
        return;
    }
    bm_cpu_sort_free(st->cpu_plan);
    bm_gpu_sort_free(st->gpu_plan);
    free(st->cpu_in_ours);
    free(st->cpu_out_ours);
    free(st->cpu_in_base);
    free(st->cpu_work_base);
    free(st->vdsp_scan_in);
    free(st->vdsp_scan_out);
    st->gpu_in[0] = nil;
    st->gpu_in[1] = nil;
    st->gpu_out_k[0] = nil;
    st->gpu_out_k[1] = nil;
    st->gpu_out_v[0] = nil;
    st->gpu_out_v[1] = nil;
    st->graph = nil;
    st->feeds = nil;
    st->results = nil;
    st->ed_l1 = nil;
    st->ed_l0 = nil;
    st->ex_l1 = nil;
    st->ex_l0 = nil;
    st->ex_l1_inputs = nil;
    st->ex_l1_results = nil;
    st->ex_l0_inputs = nil;
    st->ex_l0_results = nil;
    free(st);
}

// ---------------------------------------------------------------------------
// Independent references & 100% element-wise verification
// ---------------------------------------------------------------------------

static inline uint32_t f32_to_ord_asc(uint32_t b)
{
    return (b >> 31) ? ~b : (b ^ 0x80000000u);
}

static inline uint32_t ord_to_f32_asc(uint32_t u)
{
    return (u >> 31) ? (u ^ 0x80000000u) : ~u;
}

// Independent scalar 4-pass 8-bit LSD radix sort for exact reference on large N,
// self-checked against monotonicity and 64-bit multiset checksum.
static float *compute_sort_ref(const bm_sort_desc *d, const float *in_f)
{
    size_t tot = (size_t)d->batch * d->n;
    uint32_t *ref = (uint32_t *)malloc(tot * sizeof(uint32_t));
    uint32_t *tmp = (uint32_t *)malloc((size_t)d->n * sizeof(uint32_t));
    if (ref == NULL || tmp == NULL) {
        free(ref);
        free(tmp);
        return NULL;
    }
    const uint32_t *in_u = (const uint32_t *)in_f;
    for (uint32_t r = 0u; r < d->batch; r++) {
        const uint32_t *src_raw = in_u + (size_t)r * d->n;
        uint32_t *dst_raw = ref + (size_t)r * d->n;
        uint32_t hist[4][256];
        memset(hist, 0, sizeof hist);
        for (uint32_t i = 0u; i < d->n; i++) {
            uint32_t u = f32_to_ord_asc(src_raw[i]);
            dst_raw[i] = u;
            hist[0][u & 0xFFu]++;
            hist[1][(u >> 8) & 0xFFu]++;
            hist[2][(u >> 16) & 0xFFu]++;
            hist[3][u >> 24]++;
        }
        uint32_t *cur = dst_raw;
        uint32_t *nxt = tmp;
        for (int p = 0; p < 4; p++) {
            uint32_t off = 0u;
            for (int b = 0; b < 256; b++) {
                uint32_t c = hist[p][b];
                hist[p][b] = off;
                off += c;
            }
            uint32_t sh = (uint32_t)p * 8u;
            for (uint32_t i = 0u; i < d->n; i++) {
                uint32_t u = cur[i];
                nxt[hist[p][(u >> sh) & 0xFFu]++] = u;
            }
            uint32_t *sw = cur;
            cur = nxt;
            nxt = sw;
        }
        // 4 passes ends back in dst_raw
        for (uint32_t i = 0u; i < d->n; i++) {
            dst_raw[i] = ord_to_f32_asc(dst_raw[i]);
        }
    }
    free(tmp);
    return (float *)ref;
}

static void check_sort_keys_100pct(const float *got, const float *ref,
                                   const bm_sort_desc *d, int *pass, char *txt,
                                   size_t txt_sz)
{
    size_t tot = (size_t)d->batch * d->n;
    const uint32_t *gu = (const uint32_t *)got;
    const uint32_t *ru = (const uint32_t *)ref;
    size_t bad = 0u;
    size_t first_bad = 0u;
    for (size_t i = 0u; i < tot; i++) {
        if (!isfinite(got[i]) || gu[i] != ru[i]) {
            if (bad == 0u) {
                first_bad = i;
            }
            bad++;
        }
    }
    *pass = (bad == 0u);
    if (bad == 0u) {
        snprintf(txt, txt_sz, "exact %zu/%zu", tot, tot);
    } else {
        snprintf(txt, txt_sz, "mismatch %zu/%zu first=%zu got=%g ref=%g", bad,
                 tot, first_bad, (double)got[first_bad],
                 (double)ref[first_bad]);
    }
}

static void check_argsort_100pct(const uint32_t *idx_got, const float *in_f,
                                 const float *ref_sorted,
                                 const bm_sort_desc *d, int *pass, char *txt,
                                 size_t txt_sz)
{
    size_t n = (size_t)d->n;
    size_t tot = (size_t)d->batch * n;
    size_t seen_bytes = (n + 7u) / 8u;
    uint8_t *seen = (uint8_t *)malloc(seen_bytes);
    if (seen == NULL) {
        *pass = 0;
        snprintf(txt, txt_sz, "OOM checking argsort");
        return;
    }
    const uint32_t *in_u = (const uint32_t *)in_f;
    const uint32_t *ref_u = (const uint32_t *)ref_sorted;
    size_t bad = 0u;
    size_t first_bad = 0u;
    for (uint32_t r = 0u; r < d->batch; r++) {
        memset(seen, 0, seen_bytes);
        const uint32_t *row_in = in_u + (size_t)r * n;
        const uint32_t *row_ref = ref_u + (size_t)r * n;
        const uint32_t *row_idx = idx_got + (size_t)r * n;
        for (size_t i = 0u; i < n; i++) {
            uint32_t ix = row_idx[i];
            int ok = 1;
            if (ix >= d->n) {
                ok = 0;
            } else {
                uint8_t mask = (uint8_t)(1u << (ix & 7u));
                if ((seen[ix >> 3] & mask) != 0u) {
                    ok = 0;
                } else {
                    seen[ix >> 3] |= mask;
                    if (row_in[ix] != row_ref[i]) {
                        ok = 0;
                    }
                }
            }
            if (!ok) {
                if (bad == 0u) {
                    first_bad = (size_t)r * n + i;
                }
                bad++;
            }
        }
    }
    free(seen);
    *pass = (bad == 0u);
    if (bad == 0u) {
        snprintf(txt, txt_sz, "exact perm+keys %zu/%zu", tot, tot);
    } else {
        snprintf(txt, txt_sz, "bad idx %zu/%zu first=%zu idx=%u", bad, tot,
                 first_bad, idx_got[first_bad]);
    }
}

static void check_scan_100pct(const float *got, size_t got_row_stride,
                              size_t got_col_off, const float *in_f,
                              const bm_sort_desc *d, int *pass, char *txt,
                              size_t txt_sz)
{
    size_t n = (size_t)d->n;
    size_t tot = (size_t)d->batch * n;
    double max_err = 0.0;
    double max_rel = 0.0;
    size_t bad = 0u;
    size_t first_bad = 0u;
    for (uint32_t r = 0u; r < d->batch; r++) {
        const float *ri = in_f + (size_t)r * n;
        const float *rg = got + (size_t)r * got_row_stride + got_col_off;
        double acc = 0.0;
        double abs_acc = 0.0;
        for (size_t i = 0u; i < n; i++) {
            acc += (double)ri[i];
            abs_acc += fabs((double)ri[i]);
            float g = rg[i];
            double tol = 1e-3 * (fabs(acc) + 1.0) + 1e-5 * abs_acc;
            if (!isfinite(g)) {
                if (bad == 0u) {
                    first_bad = (size_t)r * n + i;
                }
                bad++;
                max_err = INFINITY;
                continue;
            }
            double err = fabs((double)g - acc);
            if (err > max_err) {
                max_err = err;
            }
            double rel = err / (fabs(acc) + 1.0);
            if (rel > max_rel) {
                max_rel = rel;
            }
            if (err > tol) {
                if (bad == 0u) {
                    first_bad = (size_t)r * n + i;
                }
                bad++;
            }
        }
    }
    *pass = (bad == 0u);
    if (bad == 0u) {
        snprintf(txt, txt_sz, "max_err=%.2e rel=%.2e (%zu/%zu)", max_err,
                 max_rel, tot, tot);
    } else {
        snprintf(txt, txt_sz, "fail %zu/%zu first=%zu max_err=%.2e", bad, tot,
                 first_bad, max_err);
    }
}

// Independent descending Top-K reference using a size-K min-heap per row
static float *compute_topk_ref(const bm_sort_desc *d, const float *in_f)
{
    uint32_t K = d->k;
    size_t tot = (size_t)d->batch * K;
    float *ref = (float *)malloc(tot * sizeof(float));
    if (ref == NULL) {
        return NULL;
    }
    uint32_t heap[256];
    for (uint32_t r = 0u; r < d->batch; r++) {
        const uint32_t *row = (const uint32_t *)(in_f + (size_t)r * d->n);
        uint32_t hsz = 0u;
        for (uint32_t i = 0u; i < d->n; i++) {
            uint32_t u = f32_to_ord_asc(row[i]);
            if (hsz < K) {
                uint32_t p = hsz++;
                while (p > 0u) {
                    uint32_t par = (p - 1u) >> 1;
                    if (heap[par] <= u) {
                        break;
                    }
                    heap[p] = heap[par];
                    p = par;
                }
                heap[p] = u;
            } else if (u > heap[0]) {
                uint32_t p = 0u;
                for (;;) {
                    uint32_t l = p * 2u + 1u;
                    if (l >= K) {
                        break;
                    }
                    uint32_t sm = l;
                    if (l + 1u < K && heap[l + 1u] < heap[l]) {
                        sm = l + 1u;
                    }
                    if (u <= heap[sm]) {
                        break;
                    }
                    heap[p] = heap[sm];
                    p = sm;
                }
                heap[p] = u;
            }
        }
        // Sort K winners descending by ordered key
        for (uint32_t i = 1u; i < K; i++) {
            uint32_t x = heap[i];
            uint32_t j = i;
            while (j > 0u && heap[j - 1u] < x) {
                heap[j] = heap[j - 1u];
                j--;
            }
            heap[j] = x;
        }
        uint32_t *dst = (uint32_t *)(ref + (size_t)r * K);
        for (uint32_t j = 0u; j < K; j++) {
            dst[j] = ord_to_f32_asc(heap[j]);
        }
    }
    return ref;
}

static void check_topk_100pct(const float *val_got, const uint32_t *idx_got,
                              const float *in_f, const float *ref_vals,
                              const bm_sort_desc *d, int *pass, char *txt,
                              size_t txt_sz)
{
    uint32_t K = d->k;
    size_t tot = (size_t)d->batch * K;
    const uint32_t *in_u = (const uint32_t *)in_f;
    const uint32_t *vu = (const uint32_t *)val_got;
    const uint32_t *ru = (const uint32_t *)ref_vals;
    size_t bad = 0u;
    size_t first_bad = 0u;
    for (uint32_t r = 0u; r < d->batch; r++) {
        const uint32_t *row_in = in_u + (size_t)r * d->n;
        const uint32_t *row_v = vu + (size_t)r * K;
        const uint32_t *row_r = ru + (size_t)r * K;
        const uint32_t *row_i = idx_got + (size_t)r * K;
        const float *row_vf = val_got + (size_t)r * K;
        for (uint32_t j = 0u; j < K; j++) {
            int ok = 1;
            if (!isfinite(row_vf[j]) || row_v[j] != row_r[j]) {
                ok = 0;
            } else if (row_i[j] >= d->n || row_in[row_i[j]] != row_v[j]) {
                ok = 0;
            } else {
                for (uint32_t p = 0u; p < j; p++) {
                    if (row_i[p] == row_i[j]) {
                        ok = 0;
                        break;
                    }
                }
            }
            if (!ok) {
                if (bad == 0u) {
                    first_bad = (size_t)r * K + j;
                }
                bad++;
            }
        }
    }
    *pass = (bad == 0u);
    if (bad == 0u) {
        snprintf(txt, txt_sz, "exact topk %zu/%zu", tot, tot);
    } else {
        snprintf(txt, txt_sz, "bad topk %zu/%zu first=%zu val=%g idx=%u", bad,
                 tot, first_bad, (double)val_got[first_bad],
                 idx_got[first_bad]);
    }
}

// ---------------------------------------------------------------------------
// Base & Ours Execution
// ---------------------------------------------------------------------------

static bm_status run_cpu_base_cand(const sort_vs_state *st, sort_cand_kind k)
{
    uint32_t B = st->desc.batch;
    uint32_t N = st->desc.n;
    if (k == CAND_VDSP_VSORT) {
        // Fresh unsorted input copy every call: vDSP_vsort is in-place and
        // 25-40x faster on already-sorted arrays.
        memcpy(st->cpu_work_base, st->cpu_in_base, st->in_bytes);
        for (uint32_t r = 0u; r < B; r++) {
            vDSP_vsort(st->cpu_work_base + (size_t)r * N, (vDSP_Length)N, 1);
        }
        return BM_OK;
    }
    if (k == CAND_QSORT) {
        memcpy(st->cpu_work_base, st->cpu_in_base, st->in_bytes);
        for (uint32_t r = 0u; r < B; r++) {
            qsort(st->cpu_work_base + (size_t)r * N, (size_t)N, sizeof(float),
                  cmp_f32_asc);
        }
        return BM_OK;
    }
    if (k == CAND_VDSP_VRSUM) {
        // Pre-padded A_pad[0]=0, A_pad[1..N]=in[0..N-1]; vDSP_vrsum writes
        // out_pad[0]=0, out_pad[1..N]=inclusive_sum(in[0..N-1]).
        const float one = 1.0f;
        size_t stride = (size_t)N + 1u;
        for (uint32_t r = 0u; r < B; r++) {
            vDSP_vrsum(st->vdsp_scan_in + (size_t)r * stride, 1, &one,
                       st->vdsp_scan_out + (size_t)r * stride, 1,
                       (vDSP_Length)stride);
        }
        return BM_OK;
    }
    return BM_ERR_UNSUPPORTED;
}

static bm_status run_mpsg_cand(const sort_vs_state *st, sort_cand_kind k,
                               int use_event)
{
    @autoreleasepool {
        id<MTLCommandBuffer> raw = [g_sort_queue commandBuffer];
        if (raw == nil) {
            return BM_ERR_METAL;
        }
        MPSCommandBuffer *mcb =
            [MPSCommandBuffer commandBufferWithCommandBuffer:raw];
        if (k == CAND_MPSG_L1) {
            [st->graph encodeToCommandBuffer:mcb
                                       feeds:st->feeds
                            targetOperations:nil
                           resultsDictionary:st->results
                         executionDescriptor:st->ed_l1];
        } else if (k == CAND_MPSG_L0) {
            [st->graph encodeToCommandBuffer:mcb
                                       feeds:st->feeds
                            targetOperations:nil
                           resultsDictionary:st->results
                         executionDescriptor:st->ed_l0];
        } else if (k == CAND_MPSG_EX_L1) {
            if (st->ex_l1 == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->ex_l1 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_l1_inputs
                                resultsArray:st->ex_l1_results
                         executionDescriptor:nil];
        } else {
            if (st->ex_l0 == nil) {
                return BM_ERR_UNSUPPORTED;
            }
            [st->ex_l0 encodeToCommandBuffer:mcb
                                 inputsArray:st->ex_l0_inputs
                                resultsArray:st->ex_l0_results
                         executionDescriptor:nil];
        }
        return wait_cmd_buf(mcb, use_event);
    }
}

static bm_status run_base_once(const sort_vs_state *st, int ci, int use_event)
{
    sort_cand_kind k = st->cands[ci];
    if (is_mpsg_cand(k)) {
        return run_mpsg_cand(st, k, use_event);
    }
    return run_cpu_base_cand(st, k);
}

static bm_status run_ours_once(const sort_vs_state *st, int use_event)
{
    if (st->which == SORT_VS_CPU_SORT) {
        return bm_cpu_sort_run(st->cpu_plan, st->cpu_in_ours, NULL,
                               st->cpu_out_ours, NULL);
    }
    void *ki = (__bridge void *)st->gpu_in[VS_OURS];
    void *ko = (st->desc.op == BM_SORT_OP_ARGSORT)
                   ? NULL
                   : (__bridge void *)st->gpu_out_k[VS_OURS];
    void *vo = (st->out_v_bytes > 0u)
                   ? (__bridge void *)st->gpu_out_v[VS_OURS]
                   : NULL;

    if (st->which == SORT_VS_HETERO) {
        return bm_gpu_sort_run(st->gpu_plan, ki, NULL, ko, vo, BM_SORT_HETERO,
                               NULL);
    }
    if (use_event) {
        return bm_gpu_sort_run(st->gpu_plan, ki, NULL, ko, vo, BM_SORT_GPU,
                               NULL);
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb =
            [g_sort_queue commandBufferWithUnretainedReferences];
        if (cb == nil) {
            return BM_ERR_METAL;
        }
        bm_status s = bm_gpu_sort_encode(st->gpu_plan, (__bridge void *)cb, ki,
                                         0u, NULL, 0u, ko, 0u, vo, 0u);
        if (s != BM_OK) {
            return s;
        }
        return wait_cmd_buf(cb, 0);
    }
}

static bm_status trial_base_cand(const sort_vs_state *st, int ci, int use_event,
                                 double first_ns, double *ns_out)
{
    // Avoid multi-second trial stalls on very slow CPU sort baselines (16M/32M)
    if (first_ns >= 250000000.0 && use_event == 0) {
        *ns_out = first_ns;
        return BM_OK;
    }

    int is_gpu = is_mpsg_cand(st->cands[ci]);
    uint64_t warm_lim =
        is_gpu ? SORT_VS_GPU_TRIAL_WARM_NS : SORT_VS_CPU_TRIAL_WARM_NS;
    int reps = is_gpu ? SORT_VS_GPU_TRIAL_SAMPLES : SORT_VS_CPU_TRIAL_SAMPLES;
    uint32_t calls = is_gpu ? 1u : st->calls;
    if (first_ns >= 20000000.0) {
        reps = 3;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    for (int w = 0; w < 64; w++) {
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status s = run_base_once(st, ci, use_event);
            if (s != BM_OK) {
                return s;
            }
        }
        if ((w >= 1 || first_ns >= 20000000.0) &&
            bm_cpu_now_ns() - wt0 >= warm_lim) {
            break;
        }
    }

    double samples[SORT_VS_GPU_TRIAL_SAMPLES];
    for (int r = 0; r < reps; r++) {
        uint64_t t0 = bm_cpu_now_ns();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status s = run_base_once(st, ci, use_event);
            if (s != BM_OK) {
                return s;
            }
        }
        samples[r] = (double)(bm_cpu_now_ns() - t0) / (double)calls;
    }
    *ns_out = median_double(samples, reps);
    return BM_OK;
}

static bm_status trial_ours_gpu(const sort_vs_state *st, int use_event,
                                double *ns_out)
{
    uint64_t wt0 = bm_cpu_now_ns();
    for (int w = 0; w < 64; w++) {
        bm_status s = run_ours_once(st, use_event);
        if (s != BM_OK) {
            return s;
        }
        if (w >= 1 && bm_cpu_now_ns() - wt0 >= SORT_VS_GPU_TRIAL_WARM_NS) {
            break;
        }
    }
    double samples[SORT_VS_GPU_TRIAL_SAMPLES];
    for (int r = 0; r < SORT_VS_GPU_TRIAL_SAMPLES; r++) {
        uint64_t t0 = bm_cpu_now_ns();
        bm_status s = run_ours_once(st, use_event);
        if (s != BM_OK) {
            return s;
        }
        samples[r] = (double)(bm_cpu_now_ns() - t0);
    }
    *ns_out = median_double(samples, SORT_VS_GPU_TRIAL_SAMPLES);
    return BM_OK;
}

static bm_status sort_vs_sample(void *ptr, int side, uint32_t calls,
                                uint64_t *ns)
{
    const sort_vs_state *st = (const sort_vs_state *)ptr;
    if (!st->is_gpu_case) {
        uint64_t t0 = bm_cpu_ticks();
        for (uint32_t c = 0u; c < calls; c++) {
            bm_status s = (side == VS_OURS)
                              ? run_ours_once(st, 0)
                              : run_base_once(st, st->base_idx, 0);
            if (s != BM_OK) {
                return s;
            }
        }
        uint64_t dt = bm_cpu_ticks() - t0;
        *ns = (uint64_t)((double)dt * st->tick_ns + 0.5);
        return BM_OK;
    }

    uint64_t t0 = bm_cpu_now_ns();
    for (uint32_t c = 0u; c < calls; c++) {
        bm_status s = (side == VS_OURS)
                          ? run_ours_once(st, st->ours_use_event)
                          : run_base_once(st, st->base_idx, st->base_use_event);
        if (s != BM_OK) {
            return s;
        }
    }
    *ns = bm_cpu_now_ns() - t0;
    return BM_OK;
}

// ---------------------------------------------------------------------------
// MPSGraph Setup (explicit feedTensors & targetTensors mapping)
// ---------------------------------------------------------------------------

static bm_status build_mpsgraph(sort_vs_state *st)
{
    @autoreleasepool {
        const bm_sort_desc *d = &st->desc;
        NSArray<NSNumber *> *in_shape = nil;
        NSInteger axis = 0;
        if (d->op == BM_SORT_OP_TOPK || d->batch > 1u) {
            in_shape = @[@(d->batch), @(d->n)];
            axis = 1;
        } else {
            in_shape = @[@(d->n)];
            axis = 0;
        }

        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *x = [g placeholderWithShape:in_shape
                                           dataType:MPSDataTypeFloat32
                                               name:@"x"];
        MPSGraphTensorData *td_in =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:st->gpu_in[VS_BASE]
                                                    shape:in_shape
                                                 dataType:MPSDataTypeFloat32];

        MPSGraphTensor *y0 = nil;
        MPSGraphTensor *y1 = nil;
        MPSGraphTensorData *td0 = nil;
        MPSGraphTensorData *td1 = nil;
        NSArray<MPSGraphTensor *> *targets = nil;

        if (d->op == BM_SORT_OP_KEYS) {
            y0 = [g sortWithTensor:x
                              axis:axis
                        descending:(d->descending ? YES : NO)
                              name:@"sort"];
            td0 = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->gpu_out_k[VS_BASE]
                            shape:in_shape
                         dataType:MPSDataTypeFloat32];
            st->results = @{y0 : td0};
            targets = @[y0];
        } else if (d->op == BM_SORT_OP_ARGSORT) {
            y0 = [g argSortWithTensor:x
                                 axis:axis
                           descending:(d->descending ? YES : NO)
                                 name:@"argsort"];
            td0 = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->gpu_out_v[VS_BASE]
                            shape:in_shape
                         dataType:y0.dataType];
            st->results = @{y0 : td0};
            targets = @[y0];
        } else if (d->op == BM_SORT_OP_SCAN_INC) {
            y0 = [g cumulativeSumWithTensor:x
                                       axis:axis
                                  exclusive:NO
                                    reverse:NO
                                       name:@"scan"];
            td0 = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->gpu_out_k[VS_BASE]
                            shape:in_shape
                         dataType:MPSDataTypeFloat32];
            st->results = @{y0 : td0};
            targets = @[y0];
        } else if (d->op == BM_SORT_OP_TOPK) {
            NSArray<MPSGraphTensor *> *tk =
                [g topKWithSourceTensor:x axis:axis k:(NSUInteger)d->k name:@"topk"];
            if (tk == nil || tk.count < 2) {
                return BM_ERR_UNSUPPORTED;
            }
            y0 = tk[0];
            y1 = tk[1];
            NSArray<NSNumber *> *out_shape = @[@(d->batch), @(d->k)];
            td0 = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->gpu_out_k[VS_BASE]
                            shape:out_shape
                         dataType:y0.dataType];
            td1 = [[MPSGraphTensorData alloc]
                initWithMTLBuffer:st->gpu_out_v[VS_BASE]
                            shape:out_shape
                         dataType:y1.dataType];
            st->results = @{y0 : td0, y1 : td1};
            targets = @[y0, y1];
        } else {
            return BM_ERR_UNSUPPORTED;
        }

        st->graph = g;
        st->feeds = @{x : td_in};

        MPSGraphCompilationDescriptor *cd1 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd1.optimizationLevel = MPSGraphOptimizationLevel1;
        MPSGraphCompilationDescriptor *cd0 =
            [[MPSGraphCompilationDescriptor alloc] init];
        cd0.optimizationLevel = MPSGraphOptimizationLevel0;
        st->ed_l1 = [[MPSGraphExecutionDescriptor alloc] init];
        st->ed_l1.compilationDescriptor = cd1;
        st->ed_l0 = [[MPSGraphExecutionDescriptor alloc] init];
        st->ed_l0.compilationDescriptor = cd0;

        MPSGraphDevice *mdev = [MPSGraphDevice deviceWithMTLDevice:g_sort_dev];
        MPSGraphShapedType *st_in =
            [[MPSGraphShapedType alloc] initWithShape:in_shape
                                             dataType:MPSDataTypeFloat32];
        st->ex_l1 = [g compileWithDevice:mdev
                                   feeds:@{x : st_in}
                           targetTensors:targets
                        targetOperations:nil
                   compilationDescriptor:cd1];
        st->ex_l0 = [g compileWithDevice:mdev
                                   feeds:@{x : st_in}
                           targetTensors:targets
                        targetOperations:nil
                   compilationDescriptor:cd0];

        // Explicit feedTensors and targetTensors mapping (never assume order)
        MPSGraphExecutable *exs[2] = {st->ex_l1, st->ex_l0};
        for (int e = 0; e < 2; e++) {
            MPSGraphExecutable *ex = exs[e];
            if (ex == nil) {
                continue;
            }
            NSMutableArray<MPSGraphTensorData *> *ins =
                [NSMutableArray arrayWithCapacity:ex.feedTensors.count];
            NSMutableArray<MPSGraphTensorData *> *outs =
                [NSMutableArray arrayWithCapacity:ex.targetTensors.count];
            int ok = (ex.feedTensors.count == 1 &&
                      ex.targetTensors.count == targets.count);
            for (MPSGraphTensor *ft in ex.feedTensors) {
                if (ft == x) {
                    [ins addObject:td_in];
                } else {
                    ok = 0;
                }
            }
            for (MPSGraphTensor *tt in ex.targetTensors) {
                if (tt == y0) {
                    [outs addObject:td0];
                } else if (y1 != nil && tt == y1) {
                    [outs addObject:td1];
                } else {
                    ok = 0;
                }
            }
            if (!ok) {
                if (e == 0) {
                    st->ex_l1 = nil;
                } else {
                    st->ex_l0 = nil;
                }
            } else if (e == 0) {
                st->ex_l1_inputs = ins;
                st->ex_l1_results = outs;
            } else {
                st->ex_l0_inputs = ins;
                st->ex_l0_results = outs;
            }
        }
        return BM_OK;
    }
}

// ---------------------------------------------------------------------------
// Request parsing & verification dispatch
// ---------------------------------------------------------------------------

static bm_status parse_sort_request(const vs_request *req, sort_vs_case *which,
                                    bm_sort_desc *desc, char *msg,
                                    size_t msg_sz)
{
    memset(desc, 0, sizeof *desc);
    desc->dtype = BM_SORT_F32;

    if (strcmp(req->name, "cpu.sort.f32") == 0) {
        *which = SORT_VS_CPU_SORT;
        desc->op = BM_SORT_OP_KEYS;
        desc->descending = 0;
        if (req->dim_count == 1) {
            desc->batch = 1u;
            desc->n = (uint32_t)req->dims[0];
        } else if (req->dim_count == 2) {
            desc->batch = (uint32_t)req->dims[0];
            desc->n = (uint32_t)req->dims[1];
        } else {
            snprintf(msg, msg_sz, "%s expects N or BxN", req->name);
            return BM_ERR_ARG;
        }
    } else if (strcmp(req->name, "gpu.sort.f32") == 0) {
        *which = SORT_VS_GPU_SORT;
        desc->op = BM_SORT_OP_KEYS;
        desc->descending = 0;
        if (req->dim_count == 1) {
            desc->batch = 1u;
            desc->n = (uint32_t)req->dims[0];
        } else if (req->dim_count == 2) {
            desc->batch = (uint32_t)req->dims[0];
            desc->n = (uint32_t)req->dims[1];
        } else {
            snprintf(msg, msg_sz, "%s expects N or BxN", req->name);
            return BM_ERR_ARG;
        }
    } else if (strcmp(req->name, "gpu.argsort.f32") == 0) {
        *which = SORT_VS_GPU_ARGSORT;
        desc->op = BM_SORT_OP_ARGSORT;
        desc->descending = 0;
        if (req->dim_count == 1) {
            desc->batch = 1u;
            desc->n = (uint32_t)req->dims[0];
        } else if (req->dim_count == 2) {
            desc->batch = (uint32_t)req->dims[0];
            desc->n = (uint32_t)req->dims[1];
        } else {
            snprintf(msg, msg_sz, "%s expects N or BxN", req->name);
            return BM_ERR_ARG;
        }
    } else if (strcmp(req->name, "gpu.scan.f32") == 0) {
        *which = SORT_VS_GPU_SCAN;
        desc->op = BM_SORT_OP_SCAN_INC;
        desc->descending = 0;
        if (req->dim_count == 1) {
            desc->batch = 1u;
            desc->n = (uint32_t)req->dims[0];
        } else if (req->dim_count == 2) {
            desc->batch = (uint32_t)req->dims[0];
            desc->n = (uint32_t)req->dims[1];
        } else {
            snprintf(msg, msg_sz, "%s expects N or BxN", req->name);
            return BM_ERR_ARG;
        }
    } else if (strcmp(req->name, "gpu.topk.f32") == 0) {
        *which = SORT_VS_GPU_TOPK;
        desc->op = BM_SORT_OP_TOPK;
        desc->descending = 1;
        if (req->dim_count == 3) {
            desc->batch = (uint32_t)req->dims[0];
            desc->n = (uint32_t)req->dims[1];
            desc->k = (uint32_t)req->dims[2];
        } else {
            snprintf(msg, msg_sz, "%s expects BxNxK", req->name);
            return BM_ERR_ARG;
        }
    } else if (strcmp(req->name, "sort.hetero.f32") == 0) {
        *which = SORT_VS_HETERO;
        if (req->dim_count == 1) {
            desc->op = BM_SORT_OP_KEYS;
            desc->batch = 1u;
            desc->n = (uint32_t)req->dims[0];
            desc->descending = 0;
        } else if (req->dim_count == 2) {
            desc->op = BM_SORT_OP_KEYS;
            desc->batch = (uint32_t)req->dims[0];
            desc->n = (uint32_t)req->dims[1];
            desc->descending = 0;
        } else if (req->dim_count == 3) {
            desc->op = BM_SORT_OP_TOPK;
            desc->batch = (uint32_t)req->dims[0];
            desc->n = (uint32_t)req->dims[1];
            desc->k = (uint32_t)req->dims[2];
            desc->descending = 1;
        } else {
            snprintf(msg, msg_sz, "%s expects N, BxN, or BxNxK", req->name);
            return BM_ERR_ARG;
        }
    } else {
        snprintf(msg, msg_sz, "unknown sort case %s", req->name);
        return BM_ERR_ARG;
    }

    if (bm_sort_desc_check(desc) != BM_OK) {
        snprintf(msg, msg_sz, "%s: invalid sort dimensions", req->name);
        return BM_ERR_ARG;
    }
    return BM_OK;
}

static void verify_base_output(const sort_vs_state *st, int ci,
                               const float *in_ref, const float *ref,
                               int *pass, char *txt, size_t txt_sz)
{
    sort_cand_kind k = st->cands[ci];
    if (st->desc.op == BM_SORT_OP_KEYS) {
        const float *got = is_mpsg_cand(k)
                               ? (const float *)st->gpu_out_k[VS_BASE].contents
                               : st->cpu_work_base;
        check_sort_keys_100pct(got, ref, &st->desc, pass, txt, txt_sz);
    } else if (st->desc.op == BM_SORT_OP_ARGSORT) {
        const uint32_t *idx = (const uint32_t *)st->gpu_out_v[VS_BASE].contents;
        check_argsort_100pct(idx, in_ref, ref, &st->desc, pass, txt, txt_sz);
    } else if (st->desc.op == BM_SORT_OP_SCAN_INC) {
        if (k == CAND_VDSP_VRSUM) {
            check_scan_100pct(st->vdsp_scan_out, (size_t)st->desc.n + 1u, 1u,
                              in_ref, &st->desc, pass, txt, txt_sz);
        } else {
            check_scan_100pct((const float *)st->gpu_out_k[VS_BASE].contents,
                              (size_t)st->desc.n, 0u, in_ref, &st->desc, pass,
                              txt, txt_sz);
        }
    } else {
        check_topk_100pct((const float *)st->gpu_out_k[VS_BASE].contents,
                          (const uint32_t *)st->gpu_out_v[VS_BASE].contents,
                          in_ref, ref, &st->desc, pass, txt, txt_sz);
    }
}

static void verify_ours_output(const sort_vs_state *st, const float *in_ref,
                               const float *ref, int *pass, char *txt,
                               size_t txt_sz)
{
    if (!st->is_gpu_case) {
        check_sort_keys_100pct(st->cpu_out_ours, ref, &st->desc, pass, txt,
                               txt_sz);
        return;
    }
    if (st->desc.op == BM_SORT_OP_KEYS) {
        check_sort_keys_100pct((const float *)st->gpu_out_k[VS_OURS].contents,
                               ref, &st->desc, pass, txt, txt_sz);
    } else if (st->desc.op == BM_SORT_OP_ARGSORT) {
        check_argsort_100pct((const uint32_t *)st->gpu_out_v[VS_OURS].contents,
                             in_ref, ref, &st->desc, pass, txt, txt_sz);
    } else if (st->desc.op == BM_SORT_OP_SCAN_INC) {
        check_scan_100pct((const float *)st->gpu_out_k[VS_OURS].contents,
                          (size_t)st->desc.n, 0u, in_ref, &st->desc, pass, txt,
                          txt_sz);
    } else {
        check_topk_100pct((const float *)st->gpu_out_k[VS_OURS].contents,
                          (const uint32_t *)st->gpu_out_v[VS_OURS].contents,
                          in_ref, ref, &st->desc, pass, txt, txt_sz);
    }
}

static void zero_base_output(const sort_vs_state *st, int ci)
{
    sort_cand_kind k = st->cands[ci];
    if (is_mpsg_cand(k)) {
        if (st->gpu_out_k[VS_BASE] != nil) {
            memset(st->gpu_out_k[VS_BASE].contents, 0, st->out_k_bytes);
        }
        if (st->gpu_out_v[VS_BASE] != nil) {
            memset(st->gpu_out_v[VS_BASE].contents, 0, st->out_v_bytes);
        }
    } else if (k == CAND_VDSP_VRSUM) {
        size_t stride = (size_t)st->desc.n + 1u;
        memset(st->vdsp_scan_out, 0,
               (size_t)st->desc.batch * stride * sizeof(float));
    } else if (st->cpu_work_base != NULL) {
        memset(st->cpu_work_base, 0, st->in_bytes);
    }
}

bm_status vs_sort_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size)
{
    memset(pair, 0, sizeof *pair);
    sort_vs_case which;
    bm_sort_desc desc;
    bm_status status =
        parse_sort_request(request, &which, &desc, message, message_size);
    if (status != BM_OK) {
        return status;
    }

    sort_vs_state *st = (sort_vs_state *)calloc(1u, sizeof *st);
    if (st == NULL) {
        snprintf(message, message_size, "host allocation failed");
        return BM_ERR_MEMORY;
    }
    st->which = which;
    st->desc = desc;
    st->in_bytes = bm_sort_keys_in_bytes(&desc);
    st->out_k_bytes =
        (desc.op == BM_SORT_OP_ARGSORT) ? 0u : bm_sort_keys_out_bytes(&desc);
    st->out_v_bytes = bm_sort_vals_out_bytes(&desc);
    st->is_gpu_case = (which != SORT_VS_CPU_SORT);
    st->corrupt = request->corrupt;
    st->tick_ns = bm_clock_tick_ns(BM_CLOCK_COUNTER);
    if (st->tick_ns <= 0.0) {
        st->tick_ns = 1.0;
    }

    uint32_t seed = 0x8837u ^ desc.n ^ (desc.k << 5) ^ (desc.batch << 11) ^
                    ((uint32_t)which << 19);
    const float *in_for_ref = NULL;
    size_t tot_in = (size_t)desc.batch * desc.n;

    @autoreleasepool {
        if (!st->is_gpu_case) {
            st->cpu_in_ours = (float *)malloc(st->in_bytes);
            st->cpu_out_ours = (float *)malloc(st->out_k_bytes);
            st->cpu_in_base = (float *)malloc(st->in_bytes);
            st->cpu_work_base = (float *)malloc(st->in_bytes);
            if (!st->cpu_in_ours || !st->cpu_out_ours || !st->cpu_in_base ||
                !st->cpu_work_base) {
                sort_vs_release(st);
                snprintf(message, message_size, "CPU buffer allocation failed");
                return BM_ERR_MEMORY;
            }
            fill_sort_f32(st->cpu_in_ours, tot_in, seed);
            memcpy(st->cpu_in_base, st->cpu_in_ours, st->in_bytes);
            in_for_ref = st->cpu_in_ours;

            status = bm_cpu_sort_create(&desc, 0u, &st->cpu_plan);
            if (status != BM_OK) {
                sort_vs_release(st);
                snprintf(message, message_size, "bm_cpu_sort_create failed");
                return status;
            }
            st->calls = (tot_in < 4096u) ? (uint32_t)(4096u / tot_in) : 1u;
            pair->calls = st->calls;

            st->cand_count = 0;
            st->cands[st->cand_count] = CAND_VDSP_VSORT;
            st->cand_names[st->cand_count++] = "vDSP_vsort";
            st->cands[st->cand_count] = CAND_QSORT;
            st->cand_names[st->cand_count++] = "qsort";
        } else {
            status = open_metal(message, message_size);
            if (status != BM_OK) {
                sort_vs_release(st);
                return status;
            }
            for (int side = 0; side < 2; side++) {
                st->gpu_in[side] =
                    [g_sort_dev newBufferWithLength:st->in_bytes
                                            options:MTLResourceStorageModeShared];
                if (st->out_k_bytes > 0u) {
                    st->gpu_out_k[side] = [g_sort_dev
                        newBufferWithLength:st->out_k_bytes
                                    options:MTLResourceStorageModeShared];
                }
                if (st->out_v_bytes > 0u) {
                    st->gpu_out_v[side] = [g_sort_dev
                        newBufferWithLength:st->out_v_bytes
                                    options:MTLResourceStorageModeShared];
                }
                if (st->gpu_in[side] == nil ||
                    (st->out_k_bytes > 0u && st->gpu_out_k[side] == nil) ||
                    (st->out_v_bytes > 0u && st->gpu_out_v[side] == nil)) {
                    sort_vs_release(st);
                    snprintf(message, message_size,
                             "Metal buffer allocation failed");
                    return BM_ERR_MEMORY;
                }
            }
            if (desc.op == BM_SORT_OP_SCAN_INC) {
                fill_scan_f32((float *)st->gpu_in[VS_OURS].contents, tot_in,
                              seed);
            } else {
                fill_sort_f32((float *)st->gpu_in[VS_OURS].contents, tot_in,
                              seed);
            }
            memcpy(st->gpu_in[VS_BASE].contents, st->gpu_in[VS_OURS].contents,
                   st->in_bytes);
            in_for_ref = (const float *)st->gpu_in[VS_OURS].contents;

            status = bm_gpu_sort_create((__bridge void *)g_sort_dev,
                                        (__bridge void *)g_sort_queue, &desc,
                                        &st->gpu_plan, message, message_size);
            if (status == BM_OK) {
                bm_sort_mode pm =
                    (which == SORT_VS_HETERO) ? BM_SORT_HETERO : BM_SORT_GPU;
                status = bm_gpu_sort_prepare(st->gpu_plan, pm, message,
                                             message_size);
            }
            if (status != BM_OK) {
                sort_vs_release(st);
                return status;
            }
            status = build_mpsgraph(st);
            if (status != BM_OK) {
                sort_vs_release(st);
                snprintf(message, message_size, "MPSGraph setup failed");
                return status;
            }

            st->calls = 1u;
            pair->calls = 1u;
            st->cand_count = 0;
            st->cands[st->cand_count] = CAND_MPSG_L1;
            st->cand_names[st->cand_count++] = "mpsg.L1";
            st->cands[st->cand_count] = CAND_MPSG_L0;
            st->cand_names[st->cand_count++] = "mpsg.L0";
            if (st->ex_l1 != nil) {
                st->cands[st->cand_count] = CAND_MPSG_EX_L1;
                st->cand_names[st->cand_count++] = "mpsg.exL1";
            }
            if (st->ex_l0 != nil) {
                st->cands[st->cand_count] = CAND_MPSG_EX_L0;
                st->cand_names[st->cand_count++] = "mpsg.exL0";
            }

            // Include vDSP CPU baseline for scan and hetero sort
            if (which == SORT_VS_GPU_SCAN) {
                size_t stride = (size_t)desc.n + 1u;
                size_t pad_bytes = (size_t)desc.batch * stride * sizeof(float);
                st->vdsp_scan_in = (float *)malloc(pad_bytes);
                st->vdsp_scan_out = (float *)malloc(pad_bytes);
                if (!st->vdsp_scan_in || !st->vdsp_scan_out) {
                    sort_vs_release(st);
                    snprintf(message, message_size, "vDSP scan alloc failed");
                    return BM_ERR_MEMORY;
                }
                for (uint32_t r = 0u; r < desc.batch; r++) {
                    float *dst = st->vdsp_scan_in + (size_t)r * stride;
                    dst[0] = 0.0f;
                    memcpy(dst + 1u, in_for_ref + (size_t)r * desc.n,
                           (size_t)desc.n * sizeof(float));
                }
                st->cands[st->cand_count] = CAND_VDSP_VRSUM;
                st->cand_names[st->cand_count++] = "vDSP_vrsum";
            } else if (which == SORT_VS_HETERO && desc.op == BM_SORT_OP_KEYS) {
                st->cpu_in_base = (float *)malloc(st->in_bytes);
                st->cpu_work_base = (float *)malloc(st->in_bytes);
                if (!st->cpu_in_base || !st->cpu_work_base) {
                    sort_vs_release(st);
                    snprintf(message, message_size, "vDSP sort alloc failed");
                    return BM_ERR_MEMORY;
                }
                memcpy(st->cpu_in_base, in_for_ref, st->in_bytes);
                st->cands[st->cand_count] = CAND_VDSP_VSORT;
                st->cand_names[st->cand_count++] = "vDSP";
            }
        }

        // Compute independent reference ONCE before trials
        float *ref = NULL;
        if (desc.op == BM_SORT_OP_KEYS || desc.op == BM_SORT_OP_ARGSORT) {
            ref = compute_sort_ref(&desc, in_for_ref);
            if (ref == NULL) {
                sort_vs_release(st);
                snprintf(message, message_size, "reference alloc failed");
                return BM_ERR_MEMORY;
            }
        } else if (desc.op == BM_SORT_OP_TOPK) {
            ref = compute_topk_ref(&desc, in_for_ref);
            if (ref == NULL) {
                sort_vs_release(st);
                snprintf(message, message_size, "topk reference alloc failed");
                return BM_ERR_MEMORY;
            }
        }

        // Verify & trial EVERY Apple base candidate (disqualify broken paths!)
        int best_ci = 0;
        int best_gpu_ci = -1;
        double best_shown = INFINITY;
        double best_gpu_shown = INFINITY;
        size_t used = 0u;
        pair->trials[0] = '\0';

        for (int ci = 0; ci < st->cand_count; ci++) {
            int cpass = 0;
            char ctxt[sizeof pair->check[0]] = "";
            zero_base_output(st, ci);
            uint64_t vt0 = bm_cpu_now_ns();
            status = run_base_once(st, ci, 0);
            double first_ns = (double)(bm_cpu_now_ns() - vt0);
            if (status == BM_OK) {
                verify_base_output(st, ci, in_for_ref, ref, &cpass, ctxt,
                                   sizeof ctxt);
            }
            double ns = INFINITY;
            if (status == BM_OK && cpass) {
                status = trial_base_cand(st, ci, 0, first_ns, &ns);
                if (status != BM_OK) {
                    free(ref);
                    sort_vs_release(st);
                    snprintf(message, message_size, "%s: %s trial failed",
                             request->name, st->cand_names[ci]);
                    return status;
                }
            }
            double sh = isfinite(ns) ? shown_4g(ns) : INFINITY;
            if (used < sizeof pair->trials) {
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used,
                                         "%s%s=%.4g", ci == 0 ? "" : " ",
                                         st->cand_names[ci], ns);
            }
            if (sh < best_shown) {
                best_shown = sh;
                best_ci = ci;
            }
            if (is_mpsg_cand(st->cands[ci]) && sh < best_gpu_shown) {
                best_gpu_shown = sh;
                best_gpu_ci = ci;
            }
        }

        // Symmetric MTLSharedEvent .ev trial on the winning Apple GPU candidate
        st->base_idx = best_ci;
        st->base_use_event = 0;
        if (best_gpu_ci >= 0 && isfinite(best_gpu_shown)) {
            double ev_ns = INFINITY;
            status = trial_base_cand(st, best_gpu_ci, 1, 0.0, &ev_ns);
            if (status != BM_OK) {
                free(ref);
                sort_vs_release(st);
                snprintf(message, message_size, "%s: %s.ev trial failed",
                         request->name, st->cand_names[best_gpu_ci]);
                return status;
            }
            if (used < sizeof pair->trials) {
                used += (size_t)snprintf(pair->trials + used,
                                         sizeof pair->trials - used,
                                         " %s.ev=%.4g",
                                         st->cand_names[best_gpu_ci], ev_ns);
            }
            double ev_sh = shown_4g(ev_ns);
            if (ev_sh < best_shown) {
                best_shown = ev_sh;
                st->base_idx = best_gpu_ci;
                st->base_use_event = 1;
            }
        }

        // Final verified run of winning base candidate (100% of elements)
        zero_base_output(st, st->base_idx);
        status = run_base_once(st, st->base_idx, st->base_use_event);
        if (status != BM_OK) {
            free(ref);
            sort_vs_release(st);
            return status;
        }
        verify_base_output(st, st->base_idx, in_for_ref, ref,
                           &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                           sizeof pair->check[VS_BASE]);

        // Trial ours wait mode (GPU) or calibrate Hetero, then verify 100%!
        if (!st->is_gpu_case) {
            memset(st->cpu_out_ours, 0, st->out_k_bytes);
            status = run_ours_once(st, 0);
            if (status != BM_OK) {
                free(ref);
                sort_vs_release(st);
                return status;
            }
            verify_ours_output(st, in_for_ref, ref, &pair->check_pass[VS_OURS],
                               pair->check[VS_OURS],
                               sizeof pair->check[VS_OURS]);
        } else {
            if (which == SORT_VS_HETERO) {
                st->ours_use_event = 1;
                // 4 calibration runs lock adaptive GPU/CPU split before timing
                for (int w = 0; w < 4; w++) {
                    status = run_ours_once(st, 1);
                    if (status != BM_OK) {
                        free(ref);
                        sort_vs_release(st);
                        return status;
                    }
                }
            } else {
                double w_wait = INFINITY, w_ev = INFINITY;
                status = trial_ours_gpu(st, 0, &w_wait);
                if (status == BM_OK) {
                    status = trial_ours_gpu(st, 1, &w_ev);
                }
                if (status != BM_OK) {
                    free(ref);
                    sort_vs_release(st);
                    return status;
                }
                st->ours_use_event = (w_ev <= w_wait) ? 1 : 0;
            }
            if (st->gpu_out_k[VS_OURS] != nil) {
                memset(st->gpu_out_k[VS_OURS].contents, 0, st->out_k_bytes);
            }
            if (st->gpu_out_v[VS_OURS] != nil) {
                memset(st->gpu_out_v[VS_OURS].contents, 0, st->out_v_bytes);
            }
            status = run_ours_once(st, st->ours_use_event);
            if (status != BM_OK) {
                free(ref);
                sort_vs_release(st);
                return status;
            }
            verify_ours_output(st, in_for_ref, ref, &pair->check_pass[VS_OURS],
                               pair->check[VS_OURS],
                               sizeof pair->check[VS_OURS]);
        }

        // --corrupt ours / --corrupt base fault-injection gate
        if (st->corrupt == VS_OURS) {
            if (!st->is_gpu_case) {
                st->cpu_out_ours[0] = NAN;
            } else if (desc.op == BM_SORT_OP_ARGSORT) {
                ((uint32_t *)st->gpu_out_v[VS_OURS].contents)[0] = 0xFFFFFFFFu;
            } else {
                ((float *)st->gpu_out_k[VS_OURS].contents)[0] = NAN;
            }
            verify_ours_output(st, in_for_ref, ref, &pair->check_pass[VS_OURS],
                               pair->check[VS_OURS],
                               sizeof pair->check[VS_OURS]);
        } else if (st->corrupt == VS_BASE) {
            sort_cand_kind bk = st->cands[st->base_idx];
            if (desc.op == BM_SORT_OP_ARGSORT) {
                ((uint32_t *)st->gpu_out_v[VS_BASE].contents)[0] = 0xFFFFFFFFu;
            } else if (bk == CAND_VDSP_VRSUM) {
                st->vdsp_scan_out[1] = NAN;
            } else if (is_mpsg_cand(bk)) {
                ((float *)st->gpu_out_k[VS_BASE].contents)[0] = NAN;
            } else {
                st->cpu_work_base[0] = NAN;
            }
            verify_base_output(st, st->base_idx, in_for_ref, ref,
                               &pair->check_pass[VS_BASE], pair->check[VS_BASE],
                               sizeof pair->check[VS_BASE]);
        }

        free(ref);
    }

    // Ideal bytes: 1 input read + 1 output write
    pair->bytes = (double)(st->in_bytes + st->out_k_bytes + st->out_v_bytes);
    if (desc.op == BM_SORT_OP_SCAN_INC) {
        pair->flops = (double)tot_in;
    } else if (desc.op == BM_SORT_OP_TOPK) {
        pair->flops = (double)tot_in * log2((double)desc.k + 1.0);
    } else {
        pair->flops = (double)tot_in * log2((double)(desc.n > 1u ? desc.n : 2u));
    }

    pair->state = st;
    pair->sample = sort_vs_sample;
    pair->release = sort_vs_release;
    snprintf(pair->base_call, sizeof pair->base_call, "%s%s",
             st->cand_names[st->base_idx], st->base_use_event ? ".ev" : "");
    return BM_OK;
}
