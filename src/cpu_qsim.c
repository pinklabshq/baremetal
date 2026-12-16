// SPDX-License-Identifier: Apache-2.0
#pragma STDC FP_CONTRACT OFF

#include <arm_neon.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include <baremetal/qsim.h>

#include "sme_pool.h"

// Pure normal-mode ARM64 NEON quantum circuit statevector simulator, DAG-aware
// multi-qubit gate-block & diagonal-phase fusion planner, multi-term Pauli
// expectation evaluator, Philox4x32-10 Born-rule measurement sampler, and
// fused adjoint-state differentiation engine. Emits zero SVE/SME instructions.

#define QSIM_CPU_SCRATCH_SLOTS 4u
#define QSIM_CPU_SCRATCH_CAP_BYTES (32u * 1024u * 1024u)
#define QSIM_PI_D 3.14159265358979323846264338327950288
#define QSIM_INV_2PI_D 0.15915494309189533576888376337251436
#define QSIM_INV_SQRT2_D 0.70710678118654752440084436210484904
#define QSIM_ANGLE_LIMIT 1.0e6f
#define QSIM_COEFF_LIMIT 1.0e18f
#define QSIM_BORN_BLOCK_SIZE 256u
#define QSIM_ADJ_MAX_BLK_PARAMS 64u

// ---------------------------------------------------------------------------
// Thread Count Detection & Bounded CPU Scratch Pool (<= 32 MiB)
// ---------------------------------------------------------------------------

static pthread_once_t g_qsim_pcores_once = PTHREAD_ONCE_INIT;
static uint32_t g_qsim_pcores = 1u;

static void detect_qsim_pcores(void)
{
    uint32_t cores = 0u;
    size_t sz = sizeof cores;
    if (sysctlbyname("hw.perflevel0.logicalcpu", &cores, &sz, NULL, 0) != 0 ||
        cores == 0u) {
        cores = 1u;
    }
    if (cores > BM_QSIM_MAX_THREADS) {
        cores = BM_QSIM_MAX_THREADS;
    }
    if (cores > BM_SME_MAX_THREADS) {
        cores = BM_SME_MAX_THREADS;
    }
    g_qsim_pcores = cores;
}

static uint32_t qsim_pcores(void)
{
    pthread_once(&g_qsim_pcores_once, detect_qsim_pcores);
    return g_qsim_pcores;
}

static uint32_t resolve_threads(uint32_t requested, uint64_t work_items,
                                uint64_t min_per_thread)
{
    uint32_t n = requested == 0u ? qsim_pcores() : requested;
    if (n > BM_SME_MAX_THREADS) {
        n = BM_SME_MAX_THREADS;
    }
    if (min_per_thread > 0u) {
        uint64_t cap = work_items / min_per_thread;
        if (cap < 1u) {
            cap = 1u;
        }
        if ((uint64_t)n > cap) {
            n = (uint32_t)cap;
        }
    }
    if ((uint64_t)n > work_items) {
        n = work_items > 0u ? (uint32_t)work_items : 1u;
    }
    return n < 1u ? 1u : n;
}

typedef struct qsim_scratch_slot {
    void *ptr;
    size_t cap;
    int in_use;
} qsim_scratch_slot;

static pthread_mutex_t g_qsim_scratch_lock = PTHREAD_MUTEX_INITIALIZER;
static qsim_scratch_slot g_qsim_scratch[QSIM_CPU_SCRATCH_SLOTS];
static size_t g_qsim_scratch_total_cap = 0u;

static void *qsim_scratch_borrow(size_t bytes, int *slot_out)
{
    if (bytes == 0u) {
        bytes = 64u;
    }
    *slot_out = -1;
    if (bytes <= QSIM_CPU_SCRATCH_CAP_BYTES) {
        pthread_mutex_lock(&g_qsim_scratch_lock);
        for (uint32_t i = 0u; i < QSIM_CPU_SCRATCH_SLOTS; i++) {
            if (!g_qsim_scratch[i].in_use && g_qsim_scratch[i].cap >= bytes) {
                g_qsim_scratch[i].in_use = 1;
                *slot_out = (int)i;
                void *res = g_qsim_scratch[i].ptr;
                pthread_mutex_unlock(&g_qsim_scratch_lock);
                return res;
            }
        }
        for (uint32_t i = 0u; i < QSIM_CPU_SCRATCH_SLOTS; i++) {
            if (!g_qsim_scratch[i].in_use) {
                size_t new_cap = bytes < 262144u ? 262144u : bytes;
                size_t cur_cap = g_qsim_scratch[i].cap;
                if (g_qsim_scratch_total_cap - cur_cap + new_cap <=
                    QSIM_CPU_SCRATCH_CAP_BYTES) {
                    void *np = realloc(g_qsim_scratch[i].ptr, new_cap);
                    if (np == NULL) {
                        pthread_mutex_unlock(&g_qsim_scratch_lock);
                        return NULL;
                    }
                    g_qsim_scratch_total_cap =
                        g_qsim_scratch_total_cap - cur_cap + new_cap;
                    g_qsim_scratch[i].ptr = np;
                    g_qsim_scratch[i].cap = new_cap;
                    g_qsim_scratch[i].in_use = 1;
                    *slot_out = (int)i;
                    pthread_mutex_unlock(&g_qsim_scratch_lock);
                    return np;
                }
            }
        }
        pthread_mutex_unlock(&g_qsim_scratch_lock);
    }
    return malloc(bytes);
}

static void qsim_scratch_release(int slot, void *ptr)
{
    if (slot >= 0) {
        pthread_mutex_lock(&g_qsim_scratch_lock);
        g_qsim_scratch[slot].in_use = 0;
        pthread_mutex_unlock(&g_qsim_scratch_lock);
    } else {
        free(ptr);
    }
}

static __attribute__((destructor)) void cpu_qsim_scratch_cleanup(void)
{
    pthread_mutex_lock(&g_qsim_scratch_lock);
    for (uint32_t i = 0u; i < QSIM_CPU_SCRATCH_SLOTS; i++) {
        free(g_qsim_scratch[i].ptr);
        g_qsim_scratch[i].ptr = NULL;
        g_qsim_scratch[i].cap = 0u;
        g_qsim_scratch[i].in_use = 0;
    }
    g_qsim_scratch_total_cap = 0u;
    pthread_mutex_unlock(&g_qsim_scratch_lock);
}

// ---------------------------------------------------------------------------
// Exact Philox4x32-10 PRNG & Pointer Overlap Guards
// ---------------------------------------------------------------------------

static inline void qsim_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                      uint32_t c3, uint32_t k0, uint32_t k1,
                                      uint32_t out[4])
{
    for (uint32_t s = 0u; s < 10u; s++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline double qsim_u48_from_u32x2(uint32_t r0, uint32_t r1)
{
    const double hi = (double)(r0 >> 8) * 0x1.0p-24;
    const double lo = (double)(r1 >> 8) * 0x1.0p-48;
    return hi + lo;
}

static inline int ptrs_overlap_bytes(const void *a, size_t a_bytes,
                                     const void *b, size_t b_bytes)
{
    if (a == NULL || b == NULL || a_bytes == 0u || b_bytes == 0u) {
        return 0;
    }
    const uintptr_t pa = (uintptr_t)a;
    const uintptr_t pb = (uintptr_t)b;
    return pa < pb + b_bytes && pb < pa + a_bytes;
}

static inline int ptrs_partial_overlap(const void *a, const void *b,
                                       size_t bytes)
{
    if (a == NULL || b == NULL || a == b || bytes == 0u) {
        return 0;
    }
    return ptrs_overlap_bytes(a, bytes, b, bytes);
}

static inline uint32_t popcount_u32(uint32_t x)
{
    return (uint32_t)__builtin_popcount(x);
}

static inline uint32_t mask_all_qubits(uint32_t n_qubits)
{
    return (1u << n_qubits) - 1u;
}

// ---------------------------------------------------------------------------
// Gate Classification, Validation, & Matrix Builders
// ---------------------------------------------------------------------------

static inline int gate_is_1q(bm_qsim_gate_kind k)
{
    return k >= BM_QSIM_GATE_U2 && k <= BM_QSIM_GATE_U3;
}

static inline int gate_is_2q(bm_qsim_gate_kind k)
{
    return k >= BM_QSIM_GATE_U4 && k <= BM_QSIM_GATE_RZZ;
}

static inline int gate_is_param_capable(bm_qsim_gate_kind k)
{
    switch (k) {
    case BM_QSIM_GATE_RX:
    case BM_QSIM_GATE_RY:
    case BM_QSIM_GATE_RZ:
    case BM_QSIM_GATE_PHASE:
    case BM_QSIM_GATE_CPHASE:
    case BM_QSIM_GATE_CRX:
    case BM_QSIM_GATE_CRY:
    case BM_QSIM_GATE_CRZ:
    case BM_QSIM_GATE_RXX:
    case BM_QSIM_GATE_RYY:
    case BM_QSIM_GATE_RZZ:
    case BM_QSIM_GATE_MCPHASE:
        return 1;
    default:
        return 0;
    }
}

static inline int gate_is_diagonal(bm_qsim_gate_kind k)
{
    switch (k) {
    case BM_QSIM_GATE_Z:
    case BM_QSIM_GATE_S:
    case BM_QSIM_GATE_SDG:
    case BM_QSIM_GATE_T:
    case BM_QSIM_GATE_TDG:
    case BM_QSIM_GATE_RZ:
    case BM_QSIM_GATE_PHASE:
    case BM_QSIM_GATE_CZ:
    case BM_QSIM_GATE_CPHASE:
    case BM_QSIM_GATE_RZZ:
    case BM_QSIM_GATE_MCPHASE:
        return 1;
    default:
        return 0;
    }
}

static inline uint32_t gate_qubit_mask(const bm_qsim_gate *g)
{
    if (gate_is_1q(g->kind)) {
        return 1u << g->q0;
    }
    if (gate_is_2q(g->kind)) {
        return (1u << g->q0) | (1u << g->q1);
    }
    if (g->kind == BM_QSIM_GATE_TOFFOLI) {
        return (1u << g->q0) | (1u << g->q1) | (1u << g->q2);
    }
    if (g->kind == BM_QSIM_GATE_MCPHASE) {
        return g->ctrl_mask;
    }
    return 0u;
}

static bm_status check_c32_array(const bm_qsim_c32 *u, uint32_t n)
{
    if (u == NULL) {
        return BM_ERR_ARG;
    }
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(u[i].re) || !isfinite(u[i].im)) {
            return BM_ERR_NONFINITE;
        }
        if (fabsf(u[i].re) > QSIM_COEFF_LIMIT ||
            fabsf(u[i].im) > QSIM_COEFF_LIMIT) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

static bm_status check_angle(float a)
{
    if (!isfinite(a)) {
        return BM_ERR_NONFINITE;
    }
    if (fabsf(a) > QSIM_ANGLE_LIMIT) {
        return BM_ERR_RANGE;
    }
    return BM_OK;
}

bm_status bm_qsim_gate_check(const bm_qsim_gate *gate, uint32_t n_qubits,
                             int allow_param, uint32_t n_params)
{
    if (gate == NULL || n_qubits == 0u || n_qubits > BM_QSIM_MAX_QUBITS) {
        return BM_ERR_ARG;
    }
    if (gate->kind < BM_QSIM_GATE_U2 || gate->kind > BM_QSIM_GATE_MCPHASE) {
        return BM_ERR_ARG;
    }
    if (gate_is_1q(gate->kind)) {
        if (gate->q0 >= n_qubits) {
            return BM_ERR_ARG;
        }
        if (gate->kind == BM_QSIM_GATE_U2) {
            bm_status st = check_c32_array(gate->u, 4u);
            if (st != BM_OK) return st;
        } else if (gate->kind == BM_QSIM_GATE_RX ||
                   gate->kind == BM_QSIM_GATE_RY ||
                   gate->kind == BM_QSIM_GATE_RZ ||
                   gate->kind == BM_QSIM_GATE_PHASE) {
            bm_status st = check_angle(gate->theta);
            if (st != BM_OK) return st;
        } else if (gate->kind == BM_QSIM_GATE_U3) {
            bm_status st = check_angle(gate->theta);
            if (st != BM_OK) return st;
            st = check_angle(gate->phi);
            if (st != BM_OK) return st;
            st = check_angle(gate->lam);
            if (st != BM_OK) return st;
        }
    } else if (gate_is_2q(gate->kind)) {
        if (n_qubits < 2u || gate->q0 >= n_qubits || gate->q1 >= n_qubits ||
            gate->q0 == gate->q1) {
            return BM_ERR_ARG;
        }
        if (gate->kind == BM_QSIM_GATE_U4) {
            bm_status st = check_c32_array(gate->u, 16u);
            if (st != BM_OK) return st;
        } else if (gate->kind == BM_QSIM_GATE_CPHASE ||
                   gate->kind == BM_QSIM_GATE_CRX ||
                   gate->kind == BM_QSIM_GATE_CRY ||
                   gate->kind == BM_QSIM_GATE_CRZ ||
                   gate->kind == BM_QSIM_GATE_RXX ||
                   gate->kind == BM_QSIM_GATE_RYY ||
                   gate->kind == BM_QSIM_GATE_RZZ) {
            bm_status st = check_angle(gate->theta);
            if (st != BM_OK) return st;
        }
    } else if (gate->kind == BM_QSIM_GATE_TOFFOLI) {
        if (n_qubits < 3u || gate->q0 >= n_qubits || gate->q1 >= n_qubits ||
            gate->q2 >= n_qubits || gate->q0 == gate->q1 ||
            gate->q0 == gate->q2 || gate->q1 == gate->q2) {
            return BM_ERR_ARG;
        }
    } else if (gate->kind == BM_QSIM_GATE_MCPHASE) {
        if ((gate->ctrl_mask & ~mask_all_qubits(n_qubits)) != 0u) {
            return BM_ERR_ARG;
        }
        bm_status st = check_angle(gate->theta);
        if (st != BM_OK) return st;
    }

    if (allow_param) {
        if (gate->param_idx >= 0) {
            if (!gate_is_param_capable(gate->kind) ||
                (uint32_t)gate->param_idx >= n_params) {
                return BM_ERR_ARG;
            }
        }
    }
    return BM_OK;
}

bm_status bm_qsim_diag_desc_check(const bm_qsim_diag_desc *desc)
{
    if (desc == NULL || desc->n_qubits == 0u ||
        desc->n_qubits > BM_QSIM_MAX_QUBITS || desc->flags != 0u ||
        desc->threads > BM_QSIM_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    const uint32_t full = mask_all_qubits(desc->n_qubits);
    if ((desc->ctrl_mask & ~full) != 0u) {
        return BM_ERR_ARG;
    }
    if (desc->kind == BM_QSIM_DIAG_MCPHASE) {
        return check_angle(desc->phase);
    }
    if (desc->kind == BM_QSIM_DIAG_TABLE) {
        if (desc->n_targets == 0u ||
            desc->n_targets > BM_QSIM_MAX_DIAG_TABLE_QUBITS ||
            desc->n_targets > desc->n_qubits) {
            return BM_ERR_ARG;
        }
        uint32_t seen = 0u;
        for (uint32_t i = 0u; i < desc->n_targets; i++) {
            const uint32_t q = desc->targets[i];
            if (q >= desc->n_qubits) {
                return BM_ERR_ARG;
            }
            const uint32_t bit = 1u << q;
            if ((seen & bit) != 0u || (desc->ctrl_mask & bit) != 0u) {
                return BM_ERR_ARG;
            }
            seen |= bit;
        }
        return BM_OK;
    }
    if (desc->kind == BM_QSIM_DIAG_FULL) {
        return BM_OK;
    }
    return BM_ERR_ARG;
}

bm_status bm_qsim_circuit_check(const bm_qsim_gate *gates,
                                const bm_qsim_circuit_params *params)
{
    if (params == NULL || params->n_qubits == 0u ||
        params->n_qubits > BM_QSIM_MAX_QUBITS ||
        params->n_gates > BM_QSIM_MAX_CIRCUIT_GATES ||
        params->max_block_qubits > BM_QSIM_MAX_FUSED_K ||
        params->threads > BM_QSIM_MAX_THREADS ||
        (params->flags & ~BM_QSIM_CIRCUIT_NO_FUSE) != 0u) {
        return BM_ERR_ARG;
    }
    if (params->n_gates > 0u && gates == NULL) {
        return BM_ERR_ARG;
    }
    for (uint32_t i = 0u; i < params->n_gates; i++) {
        bm_status st = bm_qsim_gate_check(&gates[i], params->n_qubits, 0, 0u);
        if (st != BM_OK) return st;
    }
    return BM_OK;
}

bm_status bm_qsim_pauli_check(const bm_qsim_pauli_term *terms,
                              const bm_qsim_pauli_params *params)
{
    if (params == NULL || terms == NULL || params->n_qubits == 0u ||
        params->n_qubits > BM_QSIM_MAX_QUBITS || params->n_terms == 0u ||
        params->n_terms > BM_QSIM_MAX_PAULI_TERMS ||
        params->threads > BM_QSIM_MAX_THREADS || params->flags != 0u) {
        return BM_ERR_ARG;
    }
    const uint32_t full = mask_all_qubits(params->n_qubits);
    for (uint32_t i = 0u; i < params->n_terms; i++) {
        if ((terms[i].x_mask & ~full) != 0u ||
            (terms[i].z_mask & ~full) != 0u) {
            return BM_ERR_ARG;
        }
        if (!isfinite(terms[i].coeff)) {
            return BM_ERR_NONFINITE;
        }
        if (fabsf(terms[i].coeff) > QSIM_COEFF_LIMIT) {
            return BM_ERR_RANGE;
        }
    }
    return BM_OK;
}

bm_status bm_qsim_sample_params_check(const bm_qsim_sample_params *params)
{
    if (params == NULL || params->n_qubits == 0u ||
        params->n_qubits > BM_QSIM_MAX_QUBITS || params->n_shots == 0u ||
        params->threads > BM_QSIM_MAX_THREADS || params->flags != 0u) {
        return BM_ERR_ARG;
    }
    return BM_OK;
}

bm_status bm_qsim_adjoint_params_check(const bm_qsim_gate *gates,
                                       const bm_qsim_pauli_term *terms,
                                       const bm_qsim_adjoint_params *params)
{
    if (params == NULL || terms == NULL || params->n_qubits == 0u ||
        params->n_qubits > BM_QSIM_MAX_QUBITS ||
        params->n_gates > BM_QSIM_MAX_CIRCUIT_GATES || params->n_terms == 0u ||
        params->n_terms > BM_QSIM_MAX_PAULI_TERMS || params->n_params == 0u ||
        params->n_params > BM_QSIM_MAX_PARAMS ||
        params->max_block_qubits > BM_QSIM_MAX_FUSED_K ||
        params->threads > BM_QSIM_MAX_THREADS ||
        (params->flags & ~BM_QSIM_CIRCUIT_NO_FUSE) != 0u) {
        return BM_ERR_ARG;
    }
    if (params->n_gates > 0u && gates == NULL) {
        return BM_ERR_ARG;
    }
    for (uint32_t i = 0u; i < params->n_gates; i++) {
        bm_status st = bm_qsim_gate_check(&gates[i], params->n_qubits, 1,
                                          params->n_params);
        if (st != BM_OK) return st;
    }
    bm_qsim_pauli_params pp = {params->n_qubits, params->n_terms,
                               params->threads, 0u};
    return bm_qsim_pauli_check(terms, &pp);
}

// Double-precision complex helper for exact gate matrix assembly & fusion.
typedef struct c64_d {
    double re;
    double im;
} c64_d;

static inline c64_d c64_mul(c64_d a, c64_d b)
{
    c64_d r = {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
    return r;
}

static inline c64_d c64_add(c64_d a, c64_d b)
{
    c64_d r = {a.re + b.re, a.im + b.im};
    return r;
}

static void gate_to_mat1q_d(const bm_qsim_gate *g, c64_d u[4])
{
    memset(u, 0, 4u * sizeof(c64_d));
    const double t = (double)g->theta;
    const double c = cos(0.5 * t);
    const double s = sin(0.5 * t);
    switch (g->kind) {
    case BM_QSIM_GATE_U2:
        for (uint32_t i = 0u; i < 4u; i++) {
            u[i].re = (double)g->u[i].re;
            u[i].im = (double)g->u[i].im;
        }
        break;
    case BM_QSIM_GATE_H:
        u[0].re = QSIM_INV_SQRT2_D;
        u[1].re = QSIM_INV_SQRT2_D;
        u[2].re = QSIM_INV_SQRT2_D;
        u[3].re = -QSIM_INV_SQRT2_D;
        break;
    case BM_QSIM_GATE_X:
        u[1].re = 1.0;
        u[2].re = 1.0;
        break;
    case BM_QSIM_GATE_Y:
        u[1].im = -1.0;
        u[2].im = 1.0;
        break;
    case BM_QSIM_GATE_Z:
        u[0].re = 1.0;
        u[3].re = -1.0;
        break;
    case BM_QSIM_GATE_S:
        u[0].re = 1.0;
        u[3].im = 1.0;
        break;
    case BM_QSIM_GATE_SDG:
        u[0].re = 1.0;
        u[3].im = -1.0;
        break;
    case BM_QSIM_GATE_T:
        u[0].re = 1.0;
        u[3].re = QSIM_INV_SQRT2_D;
        u[3].im = QSIM_INV_SQRT2_D;
        break;
    case BM_QSIM_GATE_TDG:
        u[0].re = 1.0;
        u[3].re = QSIM_INV_SQRT2_D;
        u[3].im = -QSIM_INV_SQRT2_D;
        break;
    case BM_QSIM_GATE_RX:
        u[0].re = c;
        u[1].im = -s;
        u[2].im = -s;
        u[3].re = c;
        break;
    case BM_QSIM_GATE_RY:
        u[0].re = c;
        u[1].re = -s;
        u[2].re = s;
        u[3].re = c;
        break;
    case BM_QSIM_GATE_RZ:
        u[0].re = c;
        u[0].im = -s;
        u[3].re = c;
        u[3].im = s;
        break;
    case BM_QSIM_GATE_PHASE:
        u[0].re = 1.0;
        u[3].re = cos(t);
        u[3].im = sin(t);
        break;
    case BM_QSIM_GATE_U3: {
        const double ph = (double)g->phi;
        const double lm = (double)g->lam;
        u[0].re = c;
        u[1].re = -cos(lm) * s;
        u[1].im = -sin(lm) * s;
        u[2].re = cos(ph) * s;
        u[2].im = sin(ph) * s;
        u[3].re = cos(ph + lm) * c;
        u[3].im = sin(ph + lm) * c;
        break;
    }
    default:
        u[0].re = 1.0;
        u[3].re = 1.0;
        break;
    }
}

static void gate_to_mat2q_d(const bm_qsim_gate *g, c64_d u[16])
{
    memset(u, 0, 16u * sizeof(c64_d));
    const double t = (double)g->theta;
    const double c = cos(0.5 * t);
    const double s = sin(0.5 * t);
    switch (g->kind) {
    case BM_QSIM_GATE_U4:
        for (uint32_t i = 0u; i < 16u; i++) {
            u[i].re = (double)g->u[i].re;
            u[i].im = (double)g->u[i].im;
        }
        break;
    case BM_QSIM_GATE_CNOT:
        u[0].re = 1.0;
        u[5].re = 1.0;
        u[11].re = 1.0;
        u[14].re = 1.0;
        break;
    case BM_QSIM_GATE_CZ:
        u[0].re = 1.0;
        u[5].re = 1.0;
        u[10].re = 1.0;
        u[15].re = -1.0;
        break;
    case BM_QSIM_GATE_SWAP:
        u[0].re = 1.0;
        u[6].re = 1.0;
        u[9].re = 1.0;
        u[15].re = 1.0;
        break;
    case BM_QSIM_GATE_ISWAP:
        u[0].re = 1.0;
        u[6].im = 1.0;
        u[9].im = 1.0;
        u[15].re = 1.0;
        break;
    case BM_QSIM_GATE_CPHASE:
        u[0].re = 1.0;
        u[5].re = 1.0;
        u[10].re = 1.0;
        u[15].re = cos(t);
        u[15].im = sin(t);
        break;
    case BM_QSIM_GATE_CRX:
        u[0].re = 1.0;
        u[5].re = 1.0;
        u[10].re = c;
        u[11].im = -s;
        u[14].im = -s;
        u[15].re = c;
        break;
    case BM_QSIM_GATE_CRY:
        u[0].re = 1.0;
        u[5].re = 1.0;
        u[10].re = c;
        u[11].re = -s;
        u[14].re = s;
        u[15].re = c;
        break;
    case BM_QSIM_GATE_CRZ:
        u[0].re = 1.0;
        u[5].re = 1.0;
        u[10].re = c;
        u[10].im = -s;
        u[15].re = c;
        u[15].im = s;
        break;
    case BM_QSIM_GATE_RXX:
        u[0].re = c;
        u[3].im = -s;
        u[5].re = c;
        u[6].im = -s;
        u[9].im = -s;
        u[10].re = c;
        u[12].im = -s;
        u[15].re = c;
        break;
    case BM_QSIM_GATE_RYY:
        u[0].re = c;
        u[3].im = s;
        u[5].re = c;
        u[6].im = -s;
        u[9].im = -s;
        u[10].re = c;
        u[12].im = s;
        u[15].re = c;
        break;
    case BM_QSIM_GATE_RZZ:
        u[0].re = c;
        u[0].im = -s;
        u[5].re = c;
        u[5].im = s;
        u[10].re = c;
        u[10].im = s;
        u[15].re = c;
        u[15].im = -s;
        break;
    default:
        u[0].re = 1.0;
        u[5].re = 1.0;
        u[10].re = 1.0;
        u[15].re = 1.0;
        break;
    }
}

static void gate_to_dmat1q_d(const bm_qsim_gate *g, c64_d du[4])
{
    memset(du, 0, 4u * sizeof(c64_d));
    const double t = (double)g->theta;
    const double hc = 0.5 * cos(0.5 * t);
    const double hs = 0.5 * sin(0.5 * t);
    switch (g->kind) {
    case BM_QSIM_GATE_RX:
        du[0].re = -hs;
        du[1].im = -hc;
        du[2].im = -hc;
        du[3].re = -hs;
        break;
    case BM_QSIM_GATE_RY:
        du[0].re = -hs;
        du[1].re = -hc;
        du[2].re = hc;
        du[3].re = -hs;
        break;
    case BM_QSIM_GATE_RZ:
        du[0].re = -hs;
        du[0].im = -hc;
        du[3].re = -hs;
        du[3].im = hc;
        break;
    case BM_QSIM_GATE_PHASE:
        du[3].re = -sin(t);
        du[3].im = cos(t);
        break;
    default:
        break;
    }
}

static void gate_to_dmat2q_d(const bm_qsim_gate *g, c64_d du[16])
{
    memset(du, 0, 16u * sizeof(c64_d));
    const double t = (double)g->theta;
    const double hc = 0.5 * cos(0.5 * t);
    const double hs = 0.5 * sin(0.5 * t);
    switch (g->kind) {
    case BM_QSIM_GATE_CPHASE:
        du[15].re = -sin(t);
        du[15].im = cos(t);
        break;
    case BM_QSIM_GATE_CRX:
        du[10].re = -hs;
        du[11].im = -hc;
        du[14].im = -hc;
        du[15].re = -hs;
        break;
    case BM_QSIM_GATE_CRY:
        du[10].re = -hs;
        du[11].re = -hc;
        du[14].re = hc;
        du[15].re = -hs;
        break;
    case BM_QSIM_GATE_CRZ:
        du[10].re = -hs;
        du[10].im = -hc;
        du[15].re = -hs;
        du[15].im = hc;
        break;
    case BM_QSIM_GATE_RXX:
        du[0].re = -hs;
        du[3].im = -hc;
        du[5].re = -hs;
        du[6].im = -hc;
        du[9].im = -hc;
        du[10].re = -hs;
        du[12].im = -hc;
        du[15].re = -hs;
        break;
    case BM_QSIM_GATE_RYY:
        du[0].re = -hs;
        du[3].im = hc;
        du[5].re = -hs;
        du[6].im = -hc;
        du[9].im = -hc;
        du[10].re = -hs;
        du[12].im = hc;
        du[15].re = -hs;
        break;
    case BM_QSIM_GATE_RZZ:
        du[0].re = -hs;
        du[0].im = -hc;
        du[5].re = -hs;
        du[5].im = hc;
        du[10].re = -hs;
        du[10].im = hc;
        du[15].re = -hs;
        du[15].im = -hc;
        break;
    default:
        break;
    }
}

bm_status bm_qsim_gate_to_matrix_1q(const bm_qsim_gate *gate,
                                    bm_qsim_c32 u_out[4])
{
    if (gate == NULL || u_out == NULL || !gate_is_1q(gate->kind)) {
        return BM_ERR_ARG;
    }
    bm_qsim_gate tmp = *gate;
    tmp.q0 = 0u;
    bm_status st = bm_qsim_gate_check(&tmp, BM_QSIM_MAX_QUBITS, 0, 0u);
    if (st != BM_OK) return st;
    c64_d ud[4];
    gate_to_mat1q_d(gate, ud);
    for (uint32_t i = 0u; i < 4u; i++) {
        u_out[i].re = (float)ud[i].re;
        u_out[i].im = (float)ud[i].im;
    }
    return BM_OK;
}

bm_status bm_qsim_gate_to_matrix_2q(const bm_qsim_gate *gate,
                                    bm_qsim_c32 u_out[16])
{
    if (gate == NULL || u_out == NULL || !gate_is_2q(gate->kind)) {
        return BM_ERR_ARG;
    }
    bm_qsim_gate tmp = *gate;
    tmp.q0 = 0u;
    tmp.q1 = 1u;
    bm_status st = bm_qsim_gate_check(&tmp, BM_QSIM_MAX_QUBITS, 0, 0u);
    if (st != BM_OK) return st;
    c64_d ud[16];
    gate_to_mat2q_d(gate, ud);
    for (uint32_t i = 0u; i < 16u; i++) {
        u_out[i].re = (float)ud[i].re;
        u_out[i].im = (float)ud[i].im;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Shared Hidden Fused Gate-Block & Diagonal-Batch Planner (CPU + GPU)
// ---------------------------------------------------------------------------

typedef enum qsim_step_kind {
    QSIM_STEP_BLOCK = 0,
    QSIM_STEP_DIAG_BATCH = 1,
    QSIM_STEP_MCPHASE_ADJ = 2
} qsim_step_kind;

typedef enum qsim_blk_op {
    QSIM_BLK_OP_1Q = 0,
    QSIM_BLK_OP_2Q = 1,
    QSIM_BLK_OP_TOFFOLI = 2,
    QSIM_BLK_OP_MCPHASE = 3
} qsim_blk_op;

typedef struct qsim_blk_gate {
    uint32_t op;         // qsim_blk_op
    uint32_t lq0;        // local qubit 0 (or local ctrl_mask for MCPHASE)
    uint32_t lq1;        // local qubit 1
    uint32_t lq2;        // local qubit 2 (Toffoli)
    int32_t param_idx;   // >= 0 in adjoint mode, -1 otherwise
    uint32_t local_pidx; // 0..blk_n_params-1 in adjoint mode
    float phase;         // MCPHASE angle
    uint32_t pad;
    bm_qsim_c32 u[16];   // U (forward) or U^dagger (adjoint)
    bm_qsim_c32 du[16];  // dU/dtheta (adjoint parameterized gates only)
} qsim_blk_gate;

typedef struct qsim_diag_op {
    uint32_t mask0;      // bitmask of qubits that must be 1 for phase0 (all 0 => unconditional)
    uint32_t mask1;      // optional second bitmask for RZZ/RZ symmetric +/- phase
    double turns0;       // phase / (2*pi) added when (idx & mask0) == mask0
    double turns1;       // if mask1 != 0: +turns0 on even parity, -turns0 on odd parity
    uint32_t kind;       // 0 = single ctrl_mask phase (MCPHASE/PHASE/Z/S/T/CZ/CPHASE), 1 = RZ(q0), 2 = RZZ(q0,q1)
    uint32_t q0;
    uint32_t q1;
    uint32_t pad;
} qsim_diag_op;

typedef struct qsim_plan_step {
    qsim_step_kind kind;
    uint32_t k;                      // 1..6 for BLOCK
    uint32_t qubits[BM_QSIM_MAX_FUSED_K]; // sorted ascending qubit indices
    uint32_t n_gates;
    uint32_t blk_n_params;           // distinct parameterized gates in this adjoint block
    uint32_t blk_param_map[QSIM_ADJ_MAX_BLK_PARAMS]; // local_pidx -> global param_idx
    qsim_blk_gate *blk_gates;
    qsim_diag_op *diag_ops;
    // For QSIM_STEP_MCPHASE_ADJ:
    uint32_t mc_mask;
    int32_t mc_param_idx;
    float mc_theta;
} qsim_plan_step;

typedef struct qsim_plan {
    qsim_plan_step *steps;
    uint32_t n_steps;
    uint32_t cap_steps;
    uint32_t n_diag_batches;
    uint32_t total_gates_fused;
} qsim_plan;

__attribute__((visibility("hidden"))) void bm_qsim_plan_free(qsim_plan *plan)
{
    if (plan == NULL) return;
    for (uint32_t i = 0u; i < plan->n_steps; i++) {
        free(plan->steps[i].blk_gates);
        free(plan->steps[i].diag_ops);
    }
    free(plan->steps);
    memset(plan, 0, sizeof *plan);
}

static qsim_plan_step *plan_push_step(qsim_plan *plan)
{
    if (plan->n_steps == plan->cap_steps) {
        uint32_t nc = plan->cap_steps == 0u ? 16u : plan->cap_steps * 2u;
        qsim_plan_step *ns =
            (qsim_plan_step *)realloc(plan->steps, (size_t)nc * sizeof *ns);
        if (ns == NULL) return NULL;
        plan->steps = ns;
        plan->cap_steps = nc;
    }
    qsim_plan_step *s = &plan->steps[plan->n_steps++];
    memset(s, 0, sizeof *s);
    return s;
}

static int find_local_q(const uint32_t qubits[BM_QSIM_MAX_FUSED_K], uint32_t k,
                        uint32_t q)
{
    for (uint32_t i = 0u; i < k; i++) {
        if (qubits[i] == q) return (int)i;
    }
    return -1;
}

static void mat2x2_mul_d(const c64_d a[4], const c64_d b[4], c64_d out[4])
{
    c64_d r[4];
    for (uint32_t i = 0u; i < 2u; i++) {
        for (uint32_t j = 0u; j < 2u; j++) {
            c64_d s = {0.0, 0.0};
            for (uint32_t t = 0u; t < 2u; t++) {
                s = c64_add(s, c64_mul(a[i * 2u + t], b[t * 2u + j]));
            }
            r[i * 2u + j] = s;
        }
    }
    memcpy(out, r, sizeof r);
}

static void mat4x4_mul_d(const c64_d a[16], const c64_d b[16], c64_d out[16])
{
    c64_d r[16];
    for (uint32_t i = 0u; i < 4u; i++) {
        for (uint32_t j = 0u; j < 4u; j++) {
            c64_d s = {0.0, 0.0};
            for (uint32_t t = 0u; t < 4u; t++) {
                s = c64_add(s, c64_mul(a[i * 4u + t], b[t * 4u + j]));
            }
            r[i * 4u + j] = s;
        }
    }
    memcpy(out, r, sizeof r);
}

// Lift 1q matrix u2 acting on slot (0 => high bit q0, 1 => low bit q1) to 4x4.
static void lift_1q_to_4x4(const c64_d u2[4], int slot, c64_d u4[16])
{
    memset(u4, 0, 16u * sizeof(c64_d));
    for (uint32_t r = 0u; r < 4u; r++) {
        for (uint32_t c = 0u; c < 4u; c++) {
            if (slot == 0) {
                if ((r & 1u) == (c & 1u)) {
                    u4[r * 4u + c] = u2[(r >> 1) * 2u + (c >> 1)];
                }
            } else {
                if ((r >> 1) == (c >> 1)) {
                    u4[r * 4u + c] = u2[(r & 1u) * 2u + (c & 1u)];
                }
            }
        }
    }
}

static void swap_2q_axes_d(c64_d u[16])
{
    static const uint32_t p[4] = {0u, 2u, 1u, 3u};
    c64_d tmp[16];
    for (uint32_t r = 0u; r < 4u; r++) {
        for (uint32_t c = 0u; c < 4u; c++) {
            tmp[r * 4u + c] = u[p[r] * 4u + p[c]];
        }
    }
    memcpy(u, tmp, sizeof tmp);
}

// Peephole host-side double-precision gate absorption inside a forward block:
// merges consecutive 1q gates on the same qubit, absorbs 1q gates into adjacent
// 2q gates on the same qubit, and merges consecutive 2q gates on identical pairs.
typedef struct peep_gate {
    uint32_t op;
    uint32_t lq0;
    uint32_t lq1;
    uint32_t lq2;
    float phase;
    c64_d u[16];
} peep_gate;

static uint32_t peephole_fuse_block(peep_gate *arr, uint32_t n)
{
    if (n <= 1u) return n;
    uint32_t out_n = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        peep_gate g = arr[i];
        int merged = 0;
        // Scan backwards in out[0..out_n-1] while gates commute with g.
        uint32_t gmask = (g.op == QSIM_BLK_OP_1Q)
                             ? (1u << g.lq0)
                             : ((g.op == QSIM_BLK_OP_2Q)
                                    ? ((1u << g.lq0) | (1u << g.lq1))
                                    : ((g.op == QSIM_BLK_OP_TOFFOLI)
                                           ? ((1u << g.lq0) | (1u << g.lq1) |
                                              (1u << g.lq2))
                                           : g.lq0));
        if (g.op == QSIM_BLK_OP_1Q || g.op == QSIM_BLK_OP_2Q) {
            for (int j = (int)out_n - 1; j >= 0; j--) {
                peep_gate *prev = &arr[j];
                uint32_t pmask =
                    (prev->op == QSIM_BLK_OP_1Q)
                        ? (1u << prev->lq0)
                        : ((prev->op == QSIM_BLK_OP_2Q)
                               ? ((1u << prev->lq0) | (1u << prev->lq1))
                               : ((prev->op == QSIM_BLK_OP_TOFFOLI)
                                      ? ((1u << prev->lq0) | (1u << prev->lq1) |
                                         (1u << prev->lq2))
                                      : prev->lq0));
                if ((pmask & gmask) == 0u) {
                    continue;
                }
                if (g.op == QSIM_BLK_OP_1Q && prev->op == QSIM_BLK_OP_1Q &&
                    prev->lq0 == g.lq0) {
                    mat2x2_mul_d(g.u, prev->u, prev->u);
                    merged = 1;
                } else if (g.op == QSIM_BLK_OP_1Q &&
                           prev->op == QSIM_BLK_OP_2Q &&
                           (prev->lq0 == g.lq0 || prev->lq1 == g.lq0)) {
                    c64_d lift[16];
                    lift_1q_to_4x4(g.u, prev->lq0 == g.lq0 ? 0 : 1, lift);
                    mat4x4_mul_d(lift, prev->u, prev->u);
                    merged = 1;
                } else if (g.op == QSIM_BLK_OP_2Q &&
                           prev->op == QSIM_BLK_OP_2Q &&
                           ((prev->lq0 == g.lq0 && prev->lq1 == g.lq1) ||
                            (prev->lq0 == g.lq1 && prev->lq1 == g.lq0))) {
                    if (prev->lq0 != g.lq0) {
                        swap_2q_axes_d(g.u);
                    }
                    mat4x4_mul_d(g.u, prev->u, prev->u);
                    merged = 1;
                } else if (g.op == QSIM_BLK_OP_2Q &&
                           prev->op == QSIM_BLK_OP_1Q &&
                           (g.lq0 == prev->lq0 || g.lq1 == prev->lq0)) {
                    // Check that g's other qubit is not touched by anything
                    // after j (we already checked all > j didn't touch gmask!).
                    c64_d lift[16];
                    lift_1q_to_4x4(prev->u, g.lq0 == prev->lq0 ? 0 : 1, lift);
                    mat4x4_mul_d(g.u, lift, prev->u);
                    prev->op = QSIM_BLK_OP_2Q;
                    prev->lq0 = g.lq0;
                    prev->lq1 = g.lq1;
                    merged = 1;
                }
                break;
            }
        }
        if (!merged) {
            arr[out_n++] = g;
        }
    }
    return out_n;
}

static void fill_diag_op(const bm_qsim_gate *g, qsim_diag_op *op)
{
    memset(op, 0, sizeof *op);
    switch (g->kind) {
    case BM_QSIM_GATE_Z:
        op->kind = 0u;
        op->mask0 = 1u << g->q0;
        op->turns0 = 0.5;
        break;
    case BM_QSIM_GATE_S:
        op->kind = 0u;
        op->mask0 = 1u << g->q0;
        op->turns0 = 0.25;
        break;
    case BM_QSIM_GATE_SDG:
        op->kind = 0u;
        op->mask0 = 1u << g->q0;
        op->turns0 = -0.25;
        break;
    case BM_QSIM_GATE_T:
        op->kind = 0u;
        op->mask0 = 1u << g->q0;
        op->turns0 = 0.125;
        break;
    case BM_QSIM_GATE_TDG:
        op->kind = 0u;
        op->mask0 = 1u << g->q0;
        op->turns0 = -0.125;
        break;
    case BM_QSIM_GATE_PHASE:
        op->kind = 0u;
        op->mask0 = 1u << g->q0;
        op->turns0 = (double)g->theta * QSIM_INV_2PI_D;
        break;
    case BM_QSIM_GATE_CZ:
        op->kind = 0u;
        op->mask0 = (1u << g->q0) | (1u << g->q1);
        op->turns0 = 0.5;
        break;
    case BM_QSIM_GATE_CPHASE:
        op->kind = 0u;
        op->mask0 = (1u << g->q0) | (1u << g->q1);
        op->turns0 = (double)g->theta * QSIM_INV_2PI_D;
        break;
    case BM_QSIM_GATE_MCPHASE:
        op->kind = 0u;
        op->mask0 = g->ctrl_mask;
        op->turns0 = (double)g->theta * QSIM_INV_2PI_D;
        break;
    case BM_QSIM_GATE_RZ:
        op->kind = 1u;
        op->q0 = g->q0;
        op->turns0 = 0.5 * (double)g->theta * QSIM_INV_2PI_D;
        break;
    case BM_QSIM_GATE_RZZ:
        op->kind = 2u;
        op->q0 = g->q0;
        op->q1 = g->q1;
        op->turns0 = 0.5 * (double)g->theta * QSIM_INV_2PI_D;
        break;
    default:
        break;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_qsim_plan_build(const bm_qsim_gate *gates, uint32_t n_gates,
                   uint32_t n_qubits, uint32_t max_k_req, int no_fuse,
                   int adjoint_mode, qsim_plan *plan)
{
    memset(plan, 0, sizeof *plan);
    if (n_gates == 0u) {
        return BM_OK;
    }
    uint32_t max_k = max_k_req == 0u ? BM_QSIM_MAX_FUSED_K : max_k_req;
    if (max_k > BM_QSIM_MAX_FUSED_K) max_k = BM_QSIM_MAX_FUSED_K;
    if (max_k > n_qubits) max_k = n_qubits;

    uint8_t *done = (uint8_t *)calloc(n_gates, sizeof(uint8_t));
    uint32_t *picked = (uint32_t *)malloc((size_t)n_gates * sizeof(uint32_t));
    if (done == NULL || picked == NULL) {
        free(done);
        free(picked);
        return BM_ERR_MEMORY;
    }

    uint32_t remaining = n_gates;
    uint32_t scan_start = 0u;
    while (remaining > 0u) {
        while (scan_start < n_gates && done[scan_start]) {
            scan_start++;
        }
        const uint32_t first_idx = scan_start;
        const bm_qsim_gate *fg =
            &gates[adjoint_mode ? (n_gates - 1u - first_idx) : first_idx];
        const uint32_t fmask = gate_qubit_mask(fg);

        // Handle oversized MCPHASE in adjoint mode as dedicated single-gate step.
        if (adjoint_mode && fg->kind == BM_QSIM_GATE_MCPHASE &&
            (no_fuse || popcount_u32(fmask) > max_k || fg->param_idx >= 0)) {
            qsim_plan_step *st = plan_push_step(plan);
            if (st == NULL) {
                free(done);
                free(picked);
                bm_qsim_plan_free(plan);
                return BM_ERR_MEMORY;
            }
            st->kind = QSIM_STEP_MCPHASE_ADJ;
            st->mc_mask = fg->ctrl_mask;
            st->mc_param_idx = fg->param_idx;
            st->mc_theta = fg->theta;
            st->n_gates = 1u;
            done[first_idx] = 1u;
            remaining--;
            plan->total_gates_fused++;
            continue;
        }

        // Forward mode: check if diagonal-phase batching should run.
        if (!adjoint_mode && gate_is_diagonal(fg->kind)) {
            const int force_diag =
                (fg->kind == BM_QSIM_GATE_MCPHASE &&
                 (popcount_u32(fmask) > max_k || no_fuse));
            uint32_t d_cnt = 0u;
            uint32_t d_union = 0u;
            if (force_diag && no_fuse) {
                picked[d_cnt++] = first_idx;
                d_union = fmask;
            } else if (!no_fuse || force_diag) {
                uint32_t non_diag_blocked = 0u;
                for (uint32_t i = first_idx; i < n_gates; i++) {
                    if (done[i]) continue;
                    const bm_qsim_gate *g = &gates[i];
                    const uint32_t gm = gate_qubit_mask(g);
                    if (gate_is_diagonal(g->kind)) {
                        if ((gm & non_diag_blocked) == 0u) {
                            picked[d_cnt++] = i;
                            d_union |= gm;
                        }
                    } else {
                        non_diag_blocked |= gm;
                        if (non_diag_blocked == mask_all_qubits(n_qubits)) {
                            break;
                        }
                    }
                }
            }
            if (force_diag ||
                (!no_fuse && d_cnt >= 2u * max_k &&
                 popcount_u32(d_union) > max_k)) {
                qsim_plan_step *st = plan_push_step(plan);
                if (st == NULL) {
                    free(done);
                    free(picked);
                    bm_qsim_plan_free(plan);
                    return BM_ERR_MEMORY;
                }
                st->kind = QSIM_STEP_DIAG_BATCH;
                st->n_gates = d_cnt;
                st->diag_ops =
                    (qsim_diag_op *)malloc((size_t)d_cnt * sizeof(qsim_diag_op));
                if (st->diag_ops == NULL) {
                    free(done);
                    free(picked);
                    bm_qsim_plan_free(plan);
                    return BM_ERR_MEMORY;
                }
                for (uint32_t i = 0u; i < d_cnt; i++) {
                    const uint32_t gi = picked[i];
                    fill_diag_op(&gates[gi], &st->diag_ops[i]);
                    done[gi] = 1u;
                }
                remaining -= d_cnt;
                plan->n_diag_batches++;
                plan->total_gates_fused += d_cnt;
                continue;
            }
        }

        // Build a k <= max_k fused multi-qubit block via DAG topological scan.
        uint32_t s_mask = fmask;
        uint32_t blk_cnt = 0u;
        uint32_t blk_params = 0u;
        if (no_fuse) {
            picked[blk_cnt++] = first_idx;
            if (adjoint_mode && fg->param_idx >= 0) {
                blk_params = 1u;
            }
        } else {
            uint32_t blocked = 0u;
            for (uint32_t i = first_idx; i < n_gates; i++) {
                if (done[i]) continue;
                const bm_qsim_gate *g =
                    &gates[adjoint_mode ? (n_gates - 1u - i) : i];
                const uint32_t gm = gate_qubit_mask(g);
                if (adjoint_mode && g->kind == BM_QSIM_GATE_MCPHASE &&
                    (popcount_u32(gm) > max_k || g->param_idx >= 0)) {
                    blocked |= gm;
                    continue;
                }
                if (!adjoint_mode && g->kind == BM_QSIM_GATE_MCPHASE &&
                    popcount_u32(gm) > max_k) {
                    blocked |= gm;
                    continue;
                }
                if ((gm & blocked) != 0u) {
                    blocked |= gm;
                    if ((s_mask & ~blocked) == 0u &&
                        popcount_u32(s_mask) == max_k) {
                        break;
                    }
                    continue;
                }
                const uint32_t cand = s_mask | gm;
                if (popcount_u32(cand) <= max_k) {
                    if (adjoint_mode && g->param_idx >= 0 &&
                        blk_params >= QSIM_ADJ_MAX_BLK_PARAMS) {
                        blocked |= gm;
                        continue;
                    }
                    s_mask = cand;
                    picked[blk_cnt++] = i;
                    if (adjoint_mode && g->param_idx >= 0) {
                        blk_params++;
                    }
                } else {
                    blocked |= gm;
                    if ((s_mask & ~blocked) == 0u &&
                        popcount_u32(s_mask) == max_k) {
                        break;
                    }
                }
            }
        }

        // Pad target qubit set up to target_k = min(6, n_qubits) with lowest
        // unused qubits when n_qubits >= 6 (zero compute overhead, ensures
        // uniform k = 6 register-shuffle execution and coalesced low-bit reads).
        uint32_t target_k = max_k;
        if (!no_fuse && n_qubits >= BM_QSIM_MAX_FUSED_K &&
            max_k == BM_QSIM_MAX_FUSED_K) {
            target_k = BM_QSIM_MAX_FUSED_K;
        } else if (popcount_u32(s_mask) == 0u) {
            s_mask = 1u;
            target_k = 1u;
        } else {
            target_k = popcount_u32(s_mask);
        }
        for (uint32_t q = 0u;
             q < n_qubits && popcount_u32(s_mask) < target_k; q++) {
            s_mask |= (1u << q);
        }

        qsim_plan_step *st = plan_push_step(plan);
        if (st == NULL) {
            free(done);
            free(picked);
            bm_qsim_plan_free(plan);
            return BM_ERR_MEMORY;
        }
        st->kind = QSIM_STEP_BLOCK;
        st->k = 0u;
        for (uint32_t q = 0u; q < n_qubits; q++) {
            if ((s_mask & (1u << q)) != 0u) {
                st->qubits[st->k++] = q;
            }
        }

        if (!adjoint_mode && !no_fuse) {
            peep_gate *pg =
                (peep_gate *)calloc(blk_cnt, sizeof(peep_gate));
            if (pg == NULL) {
                free(done);
                free(picked);
                bm_qsim_plan_free(plan);
                return BM_ERR_MEMORY;
            }
            for (uint32_t i = 0u; i < blk_cnt; i++) {
                const uint32_t gi = picked[i];
                const bm_qsim_gate *g = &gates[gi];
                done[gi] = 1u;
                if (gate_is_1q(g->kind)) {
                    pg[i].op = QSIM_BLK_OP_1Q;
                    pg[i].lq0 = (uint32_t)find_local_q(st->qubits, st->k, g->q0);
                    gate_to_mat1q_d(g, pg[i].u);
                } else if (gate_is_2q(g->kind)) {
                    pg[i].op = QSIM_BLK_OP_2Q;
                    pg[i].lq0 = (uint32_t)find_local_q(st->qubits, st->k, g->q0);
                    pg[i].lq1 = (uint32_t)find_local_q(st->qubits, st->k, g->q1);
                    gate_to_mat2q_d(g, pg[i].u);
                } else if (g->kind == BM_QSIM_GATE_TOFFOLI) {
                    pg[i].op = QSIM_BLK_OP_TOFFOLI;
                    pg[i].lq0 = (uint32_t)find_local_q(st->qubits, st->k, g->q0);
                    pg[i].lq1 = (uint32_t)find_local_q(st->qubits, st->k, g->q1);
                    pg[i].lq2 = (uint32_t)find_local_q(st->qubits, st->k, g->q2);
                } else {
                    pg[i].op = QSIM_BLK_OP_MCPHASE;
                    uint32_t lmask = 0u;
                    for (uint32_t b = 0u; b < st->k; b++) {
                        if ((g->ctrl_mask & (1u << st->qubits[b])) != 0u) {
                            lmask |= (1u << b);
                        }
                    }
                    pg[i].lq0 = lmask;
                    pg[i].phase = g->theta;
                }
            }
            const uint32_t fused_n = peephole_fuse_block(pg, blk_cnt);
            st->blk_gates = (qsim_blk_gate *)calloc(
                fused_n, sizeof(qsim_blk_gate));
            if (st->blk_gates == NULL) {
                free(pg);
                free(done);
                free(picked);
                bm_qsim_plan_free(plan);
                return BM_ERR_MEMORY;
            }
            st->n_gates = fused_n;
            for (uint32_t i = 0u; i < fused_n; i++) {
                st->blk_gates[i].op = pg[i].op;
                st->blk_gates[i].lq0 = pg[i].lq0;
                st->blk_gates[i].lq1 = pg[i].lq1;
                st->blk_gates[i].lq2 = pg[i].lq2;
                st->blk_gates[i].param_idx = -1;
                st->blk_gates[i].phase = pg[i].phase;
                const uint32_t ne = pg[i].op == QSIM_BLK_OP_1Q ? 4u : 16u;
                for (uint32_t e = 0u; e < ne; e++) {
                    st->blk_gates[i].u[e].re = (float)pg[i].u[e].re;
                    st->blk_gates[i].u[e].im = (float)pg[i].u[e].im;
                }
            }
            free(pg);
        } else {
            st->blk_gates = (qsim_blk_gate *)calloc(
                blk_cnt, sizeof(qsim_blk_gate));
            if (st->blk_gates == NULL) {
                free(done);
                free(picked);
                bm_qsim_plan_free(plan);
                return BM_ERR_MEMORY;
            }
            st->n_gates = blk_cnt;
            st->blk_n_params = 0u;
            for (uint32_t i = 0u; i < blk_cnt; i++) {
                const uint32_t pi = picked[i];
                const bm_qsim_gate *g =
                    &gates[adjoint_mode ? (n_gates - 1u - pi) : pi];
                done[pi] = 1u;
                qsim_blk_gate *bg = &st->blk_gates[i];
                bg->param_idx = adjoint_mode ? g->param_idx : -1;
                if (adjoint_mode && g->param_idx >= 0) {
                    bg->local_pidx = st->blk_n_params;
                    st->blk_param_map[st->blk_n_params++] =
                        (uint32_t)g->param_idx;
                }
                if (gate_is_1q(g->kind)) {
                    c64_d u[4], du[4];
                    gate_to_mat1q_d(g, u);
                    bg->op = QSIM_BLK_OP_1Q;
                    bg->lq0 = (uint32_t)find_local_q(st->qubits, st->k, g->q0);
                    if (adjoint_mode) {
                        for (uint32_t r = 0u; r < 2u; r++) {
                            for (uint32_t c = 0u; c < 2u; c++) {
                                bg->u[r * 2u + c].re = (float)u[c * 2u + r].re;
                                bg->u[r * 2u + c].im =
                                    (float)(-u[c * 2u + r].im);
                            }
                        }
                        if (g->param_idx >= 0) {
                            gate_to_dmat1q_d(g, du);
                            for (uint32_t e = 0u; e < 4u; e++) {
                                bg->du[e].re = (float)du[e].re;
                                bg->du[e].im = (float)du[e].im;
                            }
                        }
                    } else {
                        for (uint32_t e = 0u; e < 4u; e++) {
                            bg->u[e].re = (float)u[e].re;
                            bg->u[e].im = (float)u[e].im;
                        }
                    }
                } else if (gate_is_2q(g->kind)) {
                    c64_d u[16], du[16];
                    gate_to_mat2q_d(g, u);
                    bg->op = QSIM_BLK_OP_2Q;
                    bg->lq0 = (uint32_t)find_local_q(st->qubits, st->k, g->q0);
                    bg->lq1 = (uint32_t)find_local_q(st->qubits, st->k, g->q1);
                    if (adjoint_mode) {
                        for (uint32_t r = 0u; r < 4u; r++) {
                            for (uint32_t c = 0u; c < 4u; c++) {
                                bg->u[r * 4u + c].re = (float)u[c * 4u + r].re;
                                bg->u[r * 4u + c].im =
                                    (float)(-u[c * 4u + r].im);
                            }
                        }
                        if (g->param_idx >= 0) {
                            gate_to_dmat2q_d(g, du);
                            for (uint32_t e = 0u; e < 16u; e++) {
                                bg->du[e].re = (float)du[e].re;
                                bg->du[e].im = (float)du[e].im;
                            }
                        }
                    } else {
                        for (uint32_t e = 0u; e < 16u; e++) {
                            bg->u[e].re = (float)u[e].re;
                            bg->u[e].im = (float)u[e].im;
                        }
                    }
                } else if (g->kind == BM_QSIM_GATE_TOFFOLI) {
                    bg->op = QSIM_BLK_OP_TOFFOLI;
                    bg->lq0 = (uint32_t)find_local_q(st->qubits, st->k, g->q0);
                    bg->lq1 = (uint32_t)find_local_q(st->qubits, st->k, g->q1);
                    bg->lq2 = (uint32_t)find_local_q(st->qubits, st->k, g->q2);
                } else {
                    bg->op = QSIM_BLK_OP_MCPHASE;
                    uint32_t lmask = 0u;
                    for (uint32_t b = 0u; b < st->k; b++) {
                        if ((g->ctrl_mask & (1u << st->qubits[b])) != 0u) {
                            lmask |= (1u << b);
                        }
                    }
                    bg->lq0 = lmask;
                    bg->phase = adjoint_mode ? -g->theta : g->theta;
                }
            }
        }
        remaining -= blk_cnt;
        plan->total_gates_fused += blk_cnt;
    }

    free(done);
    free(picked);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Fast Bit-Insertion Helper & Basis Initialization
// ---------------------------------------------------------------------------

static inline uint64_t insert_zero_bits(uint64_t b, const uint32_t *sorted_q,
                                        uint32_t k)
{
    uint64_t res = b;
    for (uint32_t j = 0u; j < k; j++) {
        const uint64_t low_mask = (1ull << sorted_q[j]) - 1ull;
        res = ((res & ~low_mask) << 1) | (res & low_mask);
    }
    return res;
}

typedef struct init_basis_job {
    bm_qsim_c32 *psi;
    uint64_t n_amps;
    uint32_t basis_state;
    uint32_t parts;
} init_basis_job;

static void init_basis_part(void *ctx, uint32_t idx)
{
    init_basis_job *j = (init_basis_job *)ctx;
    const uint64_t s = (j->n_amps * idx) / j->parts;
    const uint64_t e = (j->n_amps * (idx + 1u)) / j->parts;
    if (e > s) {
        memset(j->psi + s, 0, (size_t)(e - s) * sizeof(bm_qsim_c32));
        if ((uint64_t)j->basis_state >= s && (uint64_t)j->basis_state < e) {
            j->psi[j->basis_state].re = 1.0f;
            j->psi[j->basis_state].im = 0.0f;
        }
    }
}

bm_status bm_cpu_qsim_init_basis_f32(bm_qsim_c32 *psi, uint32_t n_qubits,
                                     uint32_t basis_state, uint32_t threads)
{
    if (psi == NULL || n_qubits == 0u || n_qubits > BM_QSIM_MAX_QUBITS ||
        threads > BM_QSIM_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    const uint64_t n_amps = 1ull << n_qubits;
    if ((uint64_t)basis_state >= n_amps) {
        return BM_ERR_ARG;
    }
    const uint32_t parts = resolve_threads(threads, n_amps, 65536u);
    init_basis_job job = {psi, n_amps, basis_state, parts};
    if (parts == 1u) {
        init_basis_part(&job, 0u);
    } else {
        bm_sme_pool_run(init_basis_part, &job, parts);
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 1: 1-Qubit, 2-Qubit & Diagonal/Controlled Gate Primitives (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct apply1q_job {
    const bm_qsim_c32 *in;
    bm_qsim_c32 *out;
    uint32_t q;
    bm_qsim_c32 u[4];
    uint64_t p_start;
    uint64_t p_end;
    uint32_t parts;
} apply1q_job;

static void apply1q_part(void *ctx, uint32_t idx)
{
    apply1q_job *j = (apply1q_job *)ctx;
    const uint64_t tot = j->p_end - j->p_start;
    const uint64_t ps = j->p_start + (tot * idx) / j->parts;
    const uint64_t pe = j->p_start + (tot * (idx + 1u)) / j->parts;
    const uint64_t stride = 1ull << j->q;
    const uint64_t low_mask = stride - 1ull;

    const float u00r = j->u[0].re, u00i = j->u[0].im;
    const float u01r = j->u[1].re, u01i = j->u[1].im;
    const float u10r = j->u[2].re, u10i = j->u[2].im;
    const float u11r = j->u[3].re, u11i = j->u[3].im;

    if (j->q >= 2u) {
        const float32x4_t v00r = vdupq_n_f32(u00r), v00i = vdupq_n_f32(u00i);
        const float32x4_t v01r = vdupq_n_f32(u01r), v01i = vdupq_n_f32(u01i);
        const float32x4_t v10r = vdupq_n_f32(u10r), v10i = vdupq_n_f32(u10i);
        const float32x4_t v11r = vdupq_n_f32(u11r), v11i = vdupq_n_f32(u11i);
        uint64_t p = ps;
        while (p < pe) {
            const uint64_t lo = p & low_mask;
            const uint64_t hi = (p & ~low_mask) << 1;
            const uint64_t rem_block = stride - lo;
            const uint64_t rem_part = pe - p;
            const uint64_t chunk =
                rem_block < rem_part ? rem_block : rem_part;
            const float *src0 = (const float *)(j->in + hi + lo);
            const float *src1 = (const float *)(j->in + hi + lo + stride);
            float *dst0 = (float *)(j->out + hi + lo);
            float *dst1 = (float *)(j->out + hi + lo + stride);
            uint64_t k = 0u;
            for (; k + 4u <= chunk; k += 4u) {
                float32x4x2_t a0 = vld2q_f32(src0 + 2u * k);
                float32x4x2_t a1 = vld2q_f32(src1 + 2u * k);
                float32x4x2_t b0, b1;
                b0.val[0] = vfmaq_f32(
                    vfmsq_f32(vfmaq_f32(vmulq_f32(v00r, a0.val[0]), v01r,
                                        a1.val[0]),
                              v00i, a0.val[1]),
                    vnegq_f32(v01i), a1.val[1]);
                b0.val[1] = vfmaq_f32(
                    vfmaq_f32(vfmaq_f32(vmulq_f32(v00r, a0.val[1]), v00i,
                                        a0.val[0]),
                              v01r, a1.val[1]),
                    v01i, a1.val[0]);
                b1.val[0] = vfmaq_f32(
                    vfmsq_f32(vfmaq_f32(vmulq_f32(v10r, a0.val[0]), v11r,
                                        a1.val[0]),
                              v10i, a0.val[1]),
                    vnegq_f32(v11i), a1.val[1]);
                b1.val[1] = vfmaq_f32(
                    vfmaq_f32(vfmaq_f32(vmulq_f32(v10r, a0.val[1]), v10i,
                                        a0.val[0]),
                              v11r, a1.val[1]),
                    v11i, a1.val[0]);
                vst2q_f32(dst0 + 2u * k, b0);
                vst2q_f32(dst1 + 2u * k, b1);
            }
            for (; k < chunk; k++) {
                const float a0r = src0[2u * k], a0i = src0[2u * k + 1u];
                const float a1r = src1[2u * k], a1i = src1[2u * k + 1u];
                dst0[2u * k] = u00r * a0r - u00i * a0i + u01r * a1r - u01i * a1i;
                dst0[2u * k + 1u] =
                    u00r * a0i + u00i * a0r + u01r * a1i + u01i * a1r;
                dst1[2u * k] = u10r * a0r - u10i * a0i + u11r * a1r - u11i * a1i;
                dst1[2u * k + 1u] =
                    u10r * a0i + u10i * a0r + u11r * a1i + u11i * a1r;
            }
            p += chunk;
        }
    } else {
        for (uint64_t p = ps; p < pe; p++) {
            const uint64_t i0 = ((p & ~low_mask) << 1) | (p & low_mask);
            const uint64_t i1 = i0 | stride;
            const float a0r = j->in[i0].re, a0i = j->in[i0].im;
            const float a1r = j->in[i1].re, a1i = j->in[i1].im;
            j->out[i0].re = u00r * a0r - u00i * a0i + u01r * a1r - u01i * a1i;
            j->out[i0].im = u00r * a0i + u00i * a0r + u01r * a1i + u01i * a1r;
            j->out[i1].re = u10r * a0r - u10i * a0i + u11r * a1r - u11i * a1i;
            j->out[i1].im = u10r * a0i + u10i * a0r + u11r * a1i + u11i * a1r;
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_apply_1q_range(const bm_qsim_c32 *psi_in, bm_qsim_c32 *psi_out,
                           uint32_t n_qubits, uint32_t q,
                           const bm_qsim_c32 u[4], uint64_t p_start,
                           uint64_t p_end, uint32_t threads)
{
    if (p_start >= p_end) return BM_OK;
    const uint64_t tot = p_end - p_start;
    const uint32_t parts = resolve_threads(threads, tot, 4096u);
    apply1q_job job;
    job.in = psi_in;
    job.out = psi_out;
    job.q = q;
    memcpy(job.u, u, 4u * sizeof(bm_qsim_c32));
    job.p_start = p_start;
    job.p_end = p_end;
    job.parts = parts;
    (void)n_qubits;
    if (parts == 1u) {
        apply1q_part(&job, 0u);
    } else {
        bm_sme_pool_run(apply1q_part, &job, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_qsim_apply_1q_f32(const bm_qsim_c32 *psi_in,
                                   bm_qsim_c32 *psi_out, uint32_t n_qubits,
                                   uint32_t q, const bm_qsim_c32 u[4],
                                   uint32_t threads)
{
    if (psi_in == NULL || psi_out == NULL || u == NULL || n_qubits == 0u ||
        n_qubits > BM_QSIM_MAX_QUBITS || q >= n_qubits ||
        threads > BM_QSIM_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    bm_status st = check_c32_array(u, 4u);
    if (st != BM_OK) return st;
    const size_t bytes = (size_t)(1ull << n_qubits) * sizeof(bm_qsim_c32);
    if (ptrs_partial_overlap(psi_in, psi_out, bytes)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_qsim_apply_1q_range(psi_in, psi_out, n_qubits, q, u, 0ull,
                                      1ull << (n_qubits - 1u), threads);
}

typedef struct apply2q_job {
    const bm_qsim_c32 *in;
    bm_qsim_c32 *out;
    uint32_t q_lo;
    uint32_t q_hi;
    uint32_t q0;
    uint32_t q1;
    bm_qsim_c32 u[16];
    uint64_t q_start;
    uint64_t q_end;
    uint32_t parts;
} apply2q_job;

static void apply2q_part(void *ctx, uint32_t idx)
{
    apply2q_job *j = (apply2q_job *)ctx;
    const uint64_t tot = j->q_end - j->q_start;
    const uint64_t qs = j->q_start + (tot * idx) / j->parts;
    const uint64_t qe = j->q_start + (tot * (idx + 1u)) / j->parts;
    const uint32_t sq[2] = {j->q_lo, j->q_hi};
    const uint64_t s0 = 1ull << j->q0;
    const uint64_t s1 = 1ull << j->q1;
    const uint64_t low_span = 1ull << j->q_lo;
    const uint64_t low_mask = low_span - 1ull;

    if (j->q_lo >= 2u) {
        float32x4_t ur[16], ui[16];
        for (uint32_t e = 0u; e < 16u; e++) {
            ur[e] = vdupq_n_f32(j->u[e].re);
            ui[e] = vdupq_n_f32(j->u[e].im);
        }
        uint64_t q = qs;
        while (q < qe) {
            const uint64_t lo = q & low_mask;
            const uint64_t base0 = insert_zero_bits(q & ~low_mask, sq, 2u) + lo;
            const uint64_t rem_block = low_span - lo;
            const uint64_t rem_part = qe - q;
            const uint64_t chunk =
                rem_block < rem_part ? rem_block : rem_part;
            const float *src[4] = {
                (const float *)(j->in + base0),
                (const float *)(j->in + base0 + s1),
                (const float *)(j->in + base0 + s0),
                (const float *)(j->in + base0 + s0 + s1),
            };
            float *dst[4] = {
                (float *)(j->out + base0),
                (float *)(j->out + base0 + s1),
                (float *)(j->out + base0 + s0),
                (float *)(j->out + base0 + s0 + s1),
            };
            uint64_t k = 0u;
            for (; k + 4u <= chunk; k += 4u) {
                float32x4x2_t a[4];
                for (uint32_t c = 0u; c < 4u; c++) {
                    a[c] = vld2q_f32(src[c] + 2u * k);
                }
                for (uint32_t r = 0u; r < 4u; r++) {
                    float32x4_t re = vmulq_f32(ur[r * 4u], a[0].val[0]);
                    re = vfmsq_f32(re, ui[r * 4u], a[0].val[1]);
                    float32x4_t im = vmulq_f32(ur[r * 4u], a[0].val[1]);
                    im = vfmaq_f32(im, ui[r * 4u], a[0].val[0]);
                    for (uint32_t c = 1u; c < 4u; c++) {
                        const uint32_t m = r * 4u + c;
                        re = vfmaq_f32(re, ur[m], a[c].val[0]);
                        re = vfmsq_f32(re, ui[m], a[c].val[1]);
                        im = vfmaq_f32(im, ur[m], a[c].val[1]);
                        im = vfmaq_f32(im, ui[m], a[c].val[0]);
                    }
                    float32x4x2_t outv;
                    outv.val[0] = re;
                    outv.val[1] = im;
                    vst2q_f32(dst[r] + 2u * k, outv);
                }
            }
            for (; k < chunk; k++) {
                float ar[4], ai[4];
                for (uint32_t c = 0u; c < 4u; c++) {
                    ar[c] = src[c][2u * k];
                    ai[c] = src[c][2u * k + 1u];
                }
                for (uint32_t r = 0u; r < 4u; r++) {
                    float sr = 0.0f, si = 0.0f;
                    for (uint32_t c = 0u; c < 4u; c++) {
                        const float mr = j->u[r * 4u + c].re;
                        const float mi = j->u[r * 4u + c].im;
                        sr += mr * ar[c] - mi * ai[c];
                        si += mr * ai[c] + mi * ar[c];
                    }
                    dst[r][2u * k] = sr;
                    dst[r][2u * k + 1u] = si;
                }
            }
            q += chunk;
        }
    } else {
        for (uint64_t q = qs; q < qe; q++) {
            const uint64_t b = insert_zero_bits(q, sq, 2u);
            const uint64_t ix[4] = {b, b | s1, b | s0, b | s0 | s1};
            float ar[4], ai[4];
            for (uint32_t c = 0u; c < 4u; c++) {
                ar[c] = j->in[ix[c]].re;
                ai[c] = j->in[ix[c]].im;
            }
            for (uint32_t r = 0u; r < 4u; r++) {
                float sr = 0.0f, si = 0.0f;
                for (uint32_t c = 0u; c < 4u; c++) {
                    const float mr = j->u[r * 4u + c].re;
                    const float mi = j->u[r * 4u + c].im;
                    sr += mr * ar[c] - mi * ai[c];
                    si += mr * ai[c] + mi * ar[c];
                }
                j->out[ix[r]].re = sr;
                j->out[ix[r]].im = si;
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_apply_2q_range(const bm_qsim_c32 *psi_in, bm_qsim_c32 *psi_out,
                           uint32_t n_qubits, uint32_t q0, uint32_t q1,
                           const bm_qsim_c32 u[16], uint64_t q_start,
                           uint64_t q_end, uint32_t threads)
{
    if (q_start >= q_end) return BM_OK;
    const uint64_t tot = q_end - q_start;
    const uint32_t parts = resolve_threads(threads, tot, 2048u);
    apply2q_job job;
    job.in = psi_in;
    job.out = psi_out;
    job.q_lo = q0 < q1 ? q0 : q1;
    job.q_hi = q0 < q1 ? q1 : q0;
    job.q0 = q0;
    job.q1 = q1;
    memcpy(job.u, u, 16u * sizeof(bm_qsim_c32));
    job.q_start = q_start;
    job.q_end = q_end;
    job.parts = parts;
    (void)n_qubits;
    if (parts == 1u) {
        apply2q_part(&job, 0u);
    } else {
        bm_sme_pool_run(apply2q_part, &job, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_qsim_apply_2q_f32(const bm_qsim_c32 *psi_in,
                                   bm_qsim_c32 *psi_out, uint32_t n_qubits,
                                   uint32_t q0, uint32_t q1,
                                   const bm_qsim_c32 u[16], uint32_t threads)
{
    if (psi_in == NULL || psi_out == NULL || u == NULL || n_qubits < 2u ||
        n_qubits > BM_QSIM_MAX_QUBITS || q0 >= n_qubits || q1 >= n_qubits ||
        q0 == q1 || threads > BM_QSIM_MAX_THREADS) {
        return BM_ERR_ARG;
    }
    bm_status st = check_c32_array(u, 16u);
    if (st != BM_OK) return st;
    const size_t bytes = (size_t)(1ull << n_qubits) * sizeof(bm_qsim_c32);
    if (ptrs_partial_overlap(psi_in, psi_out, bytes)) {
        return BM_ERR_ARG;
    }
    return bm_cpu_qsim_apply_2q_range(psi_in, psi_out, n_qubits, q0, q1, u,
                                      0ull, 1ull << (n_qubits - 2u), threads);
}

typedef struct apply_diag_job {
    const bm_qsim_c32 *in;
    bm_qsim_c32 *out;
    const bm_qsim_c32 *diag;
    bm_qsim_diag_desc desc;
    float cs;
    float sn;
    uint64_t i_start;
    uint64_t i_end;
    uint32_t parts;
} apply_diag_job;

static void apply_diag_part(void *ctx, uint32_t idx)
{
    apply_diag_job *j = (apply_diag_job *)ctx;
    const uint64_t tot = j->i_end - j->i_start;
    const uint64_t s = j->i_start + (tot * idx) / j->parts;
    const uint64_t e = j->i_start + (tot * (idx + 1u)) / j->parts;
    const uint32_t cmask = j->desc.ctrl_mask;
    const int inplace = (j->in == j->out);

    if (j->desc.kind == BM_QSIM_DIAG_MCPHASE) {
        const float cr = j->cs, ci = j->sn;
        for (uint64_t i = s; i < e; i++) {
            if ((((uint32_t)i) & cmask) == cmask) {
                const float ar = j->in[i].re, ai = j->in[i].im;
                j->out[i].re = ar * cr - ai * ci;
                j->out[i].im = ar * ci + ai * cr;
            } else if (!inplace) {
                j->out[i] = j->in[i];
            }
        }
    } else if (j->desc.kind == BM_QSIM_DIAG_TABLE) {
        const uint32_t nt = j->desc.n_targets;
        for (uint64_t i = s; i < e; i++) {
            if ((((uint32_t)i) & cmask) == cmask) {
                uint32_t sub = 0u;
                for (uint32_t t = 0u; t < nt; t++) {
                    sub = (sub << 1) |
                          (((uint32_t)(i >> j->desc.targets[t])) & 1u);
                }
                const float dr = j->diag[sub].re, di = j->diag[sub].im;
                const float ar = j->in[i].re, ai = j->in[i].im;
                j->out[i].re = ar * dr - ai * di;
                j->out[i].im = ar * di + ai * dr;
            } else if (!inplace) {
                j->out[i] = j->in[i];
            }
        }
    } else {
        if (cmask == 0u) {
            uint64_t i = s;
            for (; i + 4u <= e; i += 4u) {
                float32x4x2_t a = vld2q_f32((const float *)(j->in + i));
                float32x4x2_t d = vld2q_f32((const float *)(j->diag + i));
                float32x4x2_t o;
                o.val[0] = vfmsq_f32(vmulq_f32(a.val[0], d.val[0]), a.val[1],
                                     d.val[1]);
                o.val[1] = vfmaq_f32(vmulq_f32(a.val[0], d.val[1]), a.val[1],
                                     d.val[0]);
                vst2q_f32((float *)(j->out + i), o);
            }
            for (; i < e; i++) {
                const float ar = j->in[i].re, ai = j->in[i].im;
                const float dr = j->diag[i].re, di = j->diag[i].im;
                j->out[i].re = ar * dr - ai * di;
                j->out[i].im = ar * di + ai * dr;
            }
        } else {
            for (uint64_t i = s; i < e; i++) {
                if ((((uint32_t)i) & cmask) == cmask) {
                    const float ar = j->in[i].re, ai = j->in[i].im;
                    const float dr = j->diag[i].re, di = j->diag[i].im;
                    j->out[i].re = ar * dr - ai * di;
                    j->out[i].im = ar * di + ai * dr;
                } else if (!inplace) {
                    j->out[i] = j->in[i];
                }
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_apply_diag_range(const bm_qsim_c32 *psi_in, bm_qsim_c32 *psi_out,
                             const bm_qsim_c32 *diag_vals,
                             const bm_qsim_diag_desc *desc, uint64_t i_start,
                             uint64_t i_end)
{
    if (i_start >= i_end) return BM_OK;
    const uint64_t tot = i_end - i_start;
    const uint32_t parts = resolve_threads(desc->threads, tot, 8192u);
    apply_diag_job job;
    job.in = psi_in;
    job.out = psi_out;
    job.diag = diag_vals;
    job.desc = *desc;
    job.cs = (float)cos((double)desc->phase);
    job.sn = (float)sin((double)desc->phase);
    job.i_start = i_start;
    job.i_end = i_end;
    job.parts = parts;
    if (parts == 1u) {
        apply_diag_part(&job, 0u);
    } else {
        bm_sme_pool_run(apply_diag_part, &job, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_qsim_apply_diag_f32(const bm_qsim_c32 *psi_in,
                                     bm_qsim_c32 *psi_out,
                                     const bm_qsim_c32 *diag_vals,
                                     const bm_qsim_diag_desc *desc)
{
    bm_status st = bm_qsim_diag_desc_check(desc);
    if (st != BM_OK) return st;
    if (psi_in == NULL || psi_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint64_t n_amps = 1ull << desc->n_qubits;
    const size_t bytes = (size_t)n_amps * sizeof(bm_qsim_c32);
    if (ptrs_partial_overlap(psi_in, psi_out, bytes)) {
        return BM_ERR_ARG;
    }
    if (desc->kind == BM_QSIM_DIAG_TABLE) {
        const size_t dbytes =
            (size_t)(1ull << desc->n_targets) * sizeof(bm_qsim_c32);
        if (diag_vals == NULL ||
            ptrs_overlap_bytes(psi_out, bytes, diag_vals, dbytes)) {
            return BM_ERR_ARG;
        }
    } else if (desc->kind == BM_QSIM_DIAG_FULL) {
        if (diag_vals == NULL ||
            ptrs_overlap_bytes(psi_out, bytes, diag_vals, bytes)) {
            return BM_ERR_ARG;
        }
    }
    return bm_cpu_qsim_apply_diag_range(psi_in, psi_out, diag_vals, desc, 0ull,
                                        n_amps);
}

// ---------------------------------------------------------------------------
// Pillar 2: Fused Multi-Qubit Gate-Block & Diagonal-Batch Executor (10-Core NEON)
// ---------------------------------------------------------------------------

typedef struct blk_exec_job {
    const bm_qsim_c32 *in;
    bm_qsim_c32 *out;
    const qsim_plan_step *step;
    uint32_t n_qubits;
    uint64_t b_start;
    uint64_t b_end;
    uint32_t parts;
} blk_exec_job;

static void exec_block_gates_scalar(float *re, float *im, uint32_t m_cnt,
                                    const qsim_plan_step *step)
{
    for (uint32_t gi = 0u; gi < step->n_gates; gi++) {
        const qsim_blk_gate *g = &step->blk_gates[gi];
        if (g->op == QSIM_BLK_OP_1Q) {
            const uint32_t st = 1u << g->lq0;
            const uint32_t lm = st - 1u;
            const uint32_t half = m_cnt >> 1;
            const float u00r = g->u[0].re, u00i = g->u[0].im;
            const float u01r = g->u[1].re, u01i = g->u[1].im;
            const float u10r = g->u[2].re, u10i = g->u[2].im;
            const float u11r = g->u[3].re, u11i = g->u[3].im;
            for (uint32_t p = 0u; p < half; p++) {
                const uint32_t i0 = ((p & ~lm) << 1) | (p & lm);
                const uint32_t i1 = i0 | st;
                const float a0r = re[i0], a0i = im[i0];
                const float a1r = re[i1], a1i = im[i1];
                re[i0] = u00r * a0r - u00i * a0i + u01r * a1r - u01i * a1i;
                im[i0] = u00r * a0i + u00i * a0r + u01r * a1i + u01i * a1r;
                re[i1] = u10r * a0r - u10i * a0i + u11r * a1r - u11i * a1i;
                im[i1] = u10r * a0i + u10i * a0r + u11r * a1i + u11i * a1r;
            }
        } else if (g->op == QSIM_BLK_OP_2Q) {
            const uint32_t qlo = g->lq0 < g->lq1 ? g->lq0 : g->lq1;
            const uint32_t qhi = g->lq0 < g->lq1 ? g->lq1 : g->lq0;
            const uint32_t sq[2] = {qlo, qhi};
            const uint32_t s0 = 1u << g->lq0;
            const uint32_t s1 = 1u << g->lq1;
            const uint32_t nq = m_cnt >> 2;
            for (uint32_t q = 0u; q < nq; q++) {
                const uint32_t b = (uint32_t)insert_zero_bits(q, sq, 2u);
                const uint32_t ix[4] = {b, b | s1, b | s0, b | s0 | s1};
                float ar[4], ai[4];
                for (uint32_t c = 0u; c < 4u; c++) {
                    ar[c] = re[ix[c]];
                    ai[c] = im[ix[c]];
                }
                for (uint32_t r = 0u; r < 4u; r++) {
                    float sr = 0.0f, si = 0.0f;
                    for (uint32_t c = 0u; c < 4u; c++) {
                        const float mr = g->u[r * 4u + c].re;
                        const float mi = g->u[r * 4u + c].im;
                        sr += mr * ar[c] - mi * ai[c];
                        si += mr * ai[c] + mi * ar[c];
                    }
                    re[ix[r]] = sr;
                    im[ix[r]] = si;
                }
            }
        } else if (g->op == QSIM_BLK_OP_TOFFOLI) {
            const uint32_t cm = (1u << g->lq0) | (1u << g->lq1);
            const uint32_t tm = 1u << g->lq2;
            for (uint32_t m = 0u; m < m_cnt; m++) {
                if ((m & cm) == cm && (m & tm) == 0u) {
                    const uint32_t m1 = m | tm;
                    const float tr = re[m], ti = im[m];
                    re[m] = re[m1];
                    im[m] = im[m1];
                    re[m1] = tr;
                    im[m1] = ti;
                }
            }
        } else if (g->op == QSIM_BLK_OP_MCPHASE) {
            const uint32_t cm = g->lq0;
            const float cr = (float)cos((double)g->phase);
            const float ci = (float)sin((double)g->phase);
            for (uint32_t m = 0u; m < m_cnt; m++) {
                if ((m & cm) == cm) {
                    const float ar = re[m], ai = im[m];
                    re[m] = ar * cr - ai * ci;
                    im[m] = ar * ci + ai * cr;
                }
            }
        }
    }
}

static void exec_block_gates_neon4(float32x4_t *re, float32x4_t *im,
                                   uint32_t m_cnt, const qsim_plan_step *step)
{
    for (uint32_t gi = 0u; gi < step->n_gates; gi++) {
        const qsim_blk_gate *g = &step->blk_gates[gi];
        if (g->op == QSIM_BLK_OP_1Q) {
            const uint32_t st = 1u << g->lq0;
            const uint32_t lm = st - 1u;
            const uint32_t half = m_cnt >> 1;
            const float32x4_t u00r = vdupq_n_f32(g->u[0].re);
            const float32x4_t u00i = vdupq_n_f32(g->u[0].im);
            const float32x4_t u01r = vdupq_n_f32(g->u[1].re);
            const float32x4_t u01i = vdupq_n_f32(g->u[1].im);
            const float32x4_t u10r = vdupq_n_f32(g->u[2].re);
            const float32x4_t u10i = vdupq_n_f32(g->u[2].im);
            const float32x4_t u11r = vdupq_n_f32(g->u[3].re);
            const float32x4_t u11i = vdupq_n_f32(g->u[3].im);
            for (uint32_t p = 0u; p < half; p++) {
                const uint32_t i0 = ((p & ~lm) << 1) | (p & lm);
                const uint32_t i1 = i0 | st;
                const float32x4_t a0r = re[i0], a0i = im[i0];
                const float32x4_t a1r = re[i1], a1i = im[i1];
                re[i0] = vfmsq_f32(
                    vfmaq_f32(vfmsq_f32(vmulq_f32(u00r, a0r), u00i, a0i), u01r,
                              a1r),
                    u01i, a1i);
                im[i0] = vfmaq_f32(
                    vfmaq_f32(vfmaq_f32(vmulq_f32(u00r, a0i), u00i, a0r), u01r,
                              a1i),
                    u01i, a1r);
                re[i1] = vfmsq_f32(
                    vfmaq_f32(vfmsq_f32(vmulq_f32(u10r, a0r), u10i, a0i), u11r,
                              a1r),
                    u11i, a1i);
                im[i1] = vfmaq_f32(
                    vfmaq_f32(vfmaq_f32(vmulq_f32(u10r, a0i), u10i, a0r), u11r,
                              a1i),
                    u11i, a1r);
            }
        } else if (g->op == QSIM_BLK_OP_2Q) {
            const uint32_t qlo = g->lq0 < g->lq1 ? g->lq0 : g->lq1;
            const uint32_t qhi = g->lq0 < g->lq1 ? g->lq1 : g->lq0;
            const uint32_t sq[2] = {qlo, qhi};
            const uint32_t s0 = 1u << g->lq0;
            const uint32_t s1 = 1u << g->lq1;
            const uint32_t nq = m_cnt >> 2;
            float32x4_t ur[16], ui[16];
            for (uint32_t e = 0u; e < 16u; e++) {
                ur[e] = vdupq_n_f32(g->u[e].re);
                ui[e] = vdupq_n_f32(g->u[e].im);
            }
            for (uint32_t q = 0u; q < nq; q++) {
                const uint32_t b = (uint32_t)insert_zero_bits(q, sq, 2u);
                const uint32_t ix[4] = {b, b | s1, b | s0, b | s0 | s1};
                float32x4_t ar[4], ai[4];
                for (uint32_t c = 0u; c < 4u; c++) {
                    ar[c] = re[ix[c]];
                    ai[c] = im[ix[c]];
                }
                for (uint32_t r = 0u; r < 4u; r++) {
                    float32x4_t sr = vfmsq_f32(vmulq_f32(ur[r * 4u], ar[0]),
                                               ui[r * 4u], ai[0]);
                    float32x4_t si = vfmaq_f32(vmulq_f32(ur[r * 4u], ai[0]),
                                               ui[r * 4u], ar[0]);
                    for (uint32_t c = 1u; c < 4u; c++) {
                        const uint32_t idx_m = r * 4u + c;
                        sr = vfmsq_f32(vfmaq_f32(sr, ur[idx_m], ar[c]),
                                       ui[idx_m], ai[c]);
                        si = vfmaq_f32(vfmaq_f32(si, ur[idx_m], ai[c]),
                                       ui[idx_m], ar[c]);
                    }
                    re[ix[r]] = sr;
                    im[ix[r]] = si;
                }
            }
        } else if (g->op == QSIM_BLK_OP_TOFFOLI) {
            const uint32_t cm = (1u << g->lq0) | (1u << g->lq1);
            const uint32_t tm = 1u << g->lq2;
            for (uint32_t m = 0u; m < m_cnt; m++) {
                if ((m & cm) == cm && (m & tm) == 0u) {
                    const uint32_t m1 = m | tm;
                    float32x4_t tr = re[m], ti = im[m];
                    re[m] = re[m1];
                    im[m] = im[m1];
                    re[m1] = tr;
                    im[m1] = ti;
                }
            }
        } else if (g->op == QSIM_BLK_OP_MCPHASE) {
            const uint32_t cm = g->lq0;
            const float32x4_t cr = vdupq_n_f32((float)cos((double)g->phase));
            const float32x4_t ci = vdupq_n_f32((float)sin((double)g->phase));
            for (uint32_t m = 0u; m < m_cnt; m++) {
                if ((m & cm) == cm) {
                    const float32x4_t ar = re[m], ai = im[m];
                    re[m] = vfmsq_f32(vmulq_f32(ar, cr), ai, ci);
                    im[m] = vfmaq_f32(vmulq_f32(ar, ci), ai, cr);
                }
            }
        }
    }
}

static void blk_exec_part(void *ctx, uint32_t idx)
{
    blk_exec_job *j = (blk_exec_job *)ctx;
    const qsim_plan_step *step = j->step;
    const uint32_t k = step->k;
    const uint32_t m_cnt = 1u << k;
    const uint64_t tot = j->b_end - j->b_start;
    const uint64_t bs = j->b_start + (tot * idx) / j->parts;
    const uint64_t be = j->b_start + (tot * (idx + 1u)) / j->parts;

    uint64_t offs[64];
    for (uint32_t m = 0u; m < m_cnt; m++) {
        uint64_t o = 0ull;
        for (uint32_t b = 0u; b < k; b++) {
            if ((m & (1u << b)) != 0u) {
                o |= (1ull << step->qubits[b]);
            }
        }
        offs[m] = o;
    }

    // When lowest target qubit >= 2, 4 consecutive outer blocks are contiguous!
    if (step->qubits[0] >= 2u) {
        const uint64_t low_span = 1ull << step->qubits[0];
        const uint64_t low_mask = low_span - 1ull;
        float32x4_t re[64], im[64];
        uint64_t b = bs;
        while (b < be) {
            const uint64_t lo = b & low_mask;
            if ((lo & 3ull) == 0ull && b + 4ull <= be &&
                lo + 4ull <= low_span) {
                const uint64_t base = insert_zero_bits(b, step->qubits, k);
                for (uint32_t m = 0u; m < m_cnt; m++) {
                    float32x4x2_t v =
                        vld2q_f32((const float *)(j->in + base + offs[m]));
                    re[m] = v.val[0];
                    im[m] = v.val[1];
                }
                exec_block_gates_neon4(re, im, m_cnt, step);
                for (uint32_t m = 0u; m < m_cnt; m++) {
                    float32x4x2_t v;
                    v.val[0] = re[m];
                    v.val[1] = im[m];
                    vst2q_f32((float *)(j->out + base + offs[m]), v);
                }
                b += 4ull;
            } else {
                float sre[64], sim[64];
                const uint64_t base = insert_zero_bits(b, step->qubits, k);
                for (uint32_t m = 0u; m < m_cnt; m++) {
                    const bm_qsim_c32 v = j->in[base + offs[m]];
                    sre[m] = v.re;
                    sim[m] = v.im;
                }
                exec_block_gates_scalar(sre, sim, m_cnt, step);
                for (uint32_t m = 0u; m < m_cnt; m++) {
                    j->out[base + offs[m]].re = sre[m];
                    j->out[base + offs[m]].im = sim[m];
                }
                b++;
            }
        }
    } else {
        float32x4_t re[64], im[64];
        uint64_t b = bs;
        for (; b + 4ull <= be; b += 4ull) {
            const uint64_t base0 = insert_zero_bits(b, step->qubits, k);
            const uint64_t base1 = insert_zero_bits(b + 1ull, step->qubits, k);
            const uint64_t base2 = insert_zero_bits(b + 2ull, step->qubits, k);
            const uint64_t base3 = insert_zero_bits(b + 3ull, step->qubits, k);
            for (uint32_t m = 0u; m < m_cnt; m++) {
                const uint64_t o = offs[m];
                const bm_qsim_c32 v0 = j->in[base0 + o];
                const bm_qsim_c32 v1 = j->in[base1 + o];
                const bm_qsim_c32 v2 = j->in[base2 + o];
                const bm_qsim_c32 v3 = j->in[base3 + o];
                const float tr[4] = {v0.re, v1.re, v2.re, v3.re};
                const float ti[4] = {v0.im, v1.im, v2.im, v3.im};
                re[m] = vld1q_f32(tr);
                im[m] = vld1q_f32(ti);
            }
            exec_block_gates_neon4(re, im, m_cnt, step);
            for (uint32_t m = 0u; m < m_cnt; m++) {
                const uint64_t o = offs[m];
                float tr[4], ti[4];
                vst1q_f32(tr, re[m]);
                vst1q_f32(ti, im[m]);
                j->out[base0 + o] = (bm_qsim_c32){tr[0], ti[0]};
                j->out[base1 + o] = (bm_qsim_c32){tr[1], ti[1]};
                j->out[base2 + o] = (bm_qsim_c32){tr[2], ti[2]};
                j->out[base3 + o] = (bm_qsim_c32){tr[3], ti[3]};
            }
        }
        float sre[64], sim[64];
        for (; b < be; b++) {
            const uint64_t base = insert_zero_bits(b, step->qubits, k);
            for (uint32_t m = 0u; m < m_cnt; m++) {
                const bm_qsim_c32 v = j->in[base + offs[m]];
                sre[m] = v.re;
                sim[m] = v.im;
            }
            exec_block_gates_scalar(sre, sim, m_cnt, step);
            for (uint32_t m = 0u; m < m_cnt; m++) {
                j->out[base + offs[m]].re = sre[m];
                j->out[base + offs[m]].im = sim[m];
            }
        }
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_exec_block_range(const bm_qsim_c32 *psi_in, bm_qsim_c32 *psi_out,
                             uint32_t n_qubits, const qsim_plan_step *step,
                             uint64_t b_start, uint64_t b_end, uint32_t threads)
{
    if (b_start >= b_end) return BM_OK;
    const uint64_t tot = b_end - b_start;
    const uint32_t min_per = (step->k >= 5u) ? 64u : 512u;
    const uint32_t parts = resolve_threads(threads, tot, min_per);
    blk_exec_job job = {psi_in, psi_out, step, n_qubits, b_start, b_end, parts};
    if (parts == 1u) {
        blk_exec_part(&job, 0u);
    } else {
        bm_sme_pool_run(blk_exec_part, &job, parts);
    }
    return BM_OK;
}

typedef struct diag_batch_job {
    const bm_qsim_c32 *in;
    bm_qsim_c32 *out;
    const qsim_plan_step *step;
    uint64_t i_start;
    uint64_t i_end;
    uint32_t parts;
} diag_batch_job;

static inline uint32_t turns_to_u32(double turns)
{
    double frac = turns - floor(turns);
    return (uint32_t)(uint64_t)llround(frac * 4294967296.0);
}

static void diag_batch_part(void *ctx, uint32_t idx)
{
    diag_batch_job *j = (diag_batch_job *)ctx;
    const uint64_t tot = j->i_end - j->i_start;
    const uint64_t s = j->i_start + (tot * idx) / j->parts;
    const uint64_t e = j->i_start + (tot * (idx + 1u)) / j->parts;
    const qsim_diag_op *ops = j->step->diag_ops;
    const uint32_t n_ops = j->step->n_gates;

    uint32_t tu[256];
    const int use_u32 = (n_ops <= 256u);
    if (use_u32) {
        for (uint32_t g = 0u; g < n_ops; g++) {
            tu[g] = turns_to_u32(ops[g].turns0);
        }
    }
    const double u32_to_rad = (2.0 * QSIM_PI_D) / 4294967296.0;

    for (uint64_t i = s; i < e; i++) {
        const uint32_t u = (uint32_t)i;
        double ang;
        if (use_u32) {
            uint32_t ph = 0u;
            for (uint32_t g = 0u; g < n_ops; g++) {
                const qsim_diag_op *op = &ops[g];
                const uint32_t d = tu[g];
                if (op->kind == 0u) {
                    if ((u & op->mask0) == op->mask0) ph += d;
                } else if (op->kind == 1u) {
                    ph += ((u >> op->q0) & 1u) ? d : (0u - d);
                } else {
                    ph += (((u >> op->q0) ^ (u >> op->q1)) & 1u) ? d : (0u - d);
                }
            }
            ang = (double)ph * u32_to_rad;
        } else {
            double turns = 0.0;
            for (uint32_t g = 0u; g < n_ops; g++) {
                const qsim_diag_op *op = &ops[g];
                if (op->kind == 0u) {
                    if ((u & op->mask0) == op->mask0) turns += op->turns0;
                } else if (op->kind == 1u) {
                    turns += ((u >> op->q0) & 1u) ? op->turns0 : -op->turns0;
                } else {
                    turns += (((u >> op->q0) ^ (u >> op->q1)) & 1u) ? op->turns0
                                                                     : -op->turns0;
                }
            }
            turns -= floor(turns);
            ang = 2.0 * QSIM_PI_D * turns;
        }
        const float cr = (float)cos(ang);
        const float ci = (float)sin(ang);
        const float ar = j->in[i].re, ai = j->in[i].im;
        j->out[i].re = ar * cr - ai * ci;
        j->out[i].im = ar * ci + ai * cr;
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_exec_diag_batch_range(const bm_qsim_c32 *psi_in,
                                  bm_qsim_c32 *psi_out, uint32_t n_qubits,
                                  const qsim_plan_step *step, uint64_t i_start,
                                  uint64_t i_end, uint32_t threads)
{
    if (i_start >= i_end) return BM_OK;
    (void)n_qubits;
    const uint64_t tot = i_end - i_start;
    const uint32_t parts = resolve_threads(threads, tot, 2048u);
    diag_batch_job job = {psi_in, psi_out, step, i_start, i_end, parts};
    if (parts == 1u) {
        diag_batch_part(&job, 0u);
    } else {
        bm_sme_pool_run(diag_batch_part, &job, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_qsim_run_circuit_f32(const bm_qsim_c32 *psi_in,
                                      bm_qsim_c32 *psi_out,
                                      const bm_qsim_gate *gates,
                                      const bm_qsim_circuit_params *params,
                                      bm_qsim_circuit_info *info)
{
    bm_status st = bm_qsim_circuit_check(gates, params);
    if (st != BM_OK) return st;
    if (psi_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint64_t n_amps = 1ull << params->n_qubits;
    const size_t bytes = (size_t)n_amps * sizeof(bm_qsim_c32);
    if (psi_in != NULL && ptrs_partial_overlap(psi_in, psi_out, bytes)) {
        return BM_ERR_ARG;
    }
    if (params->n_gates == 0u) {
        if (psi_in == NULL) {
            st = bm_cpu_qsim_init_basis_f32(psi_out, params->n_qubits, 0u,
                                            params->threads);
        } else if (psi_in != psi_out) {
            memcpy(psi_out, psi_in, bytes);
        }
        if (st == BM_OK && info != NULL) {
            memset(info, 0, sizeof *info);
        }
        return st;
    }

    qsim_plan plan;
    st = bm_qsim_plan_build(gates, params->n_gates, params->n_qubits,
                            params->max_block_qubits,
                            (params->flags & BM_QSIM_CIRCUIT_NO_FUSE) != 0u, 0,
                            &plan);
    if (st != BM_OK) return st;

    const bm_qsim_c32 *cur_in = psi_in;
    if (cur_in == NULL) {
        st = bm_cpu_qsim_init_basis_f32(psi_out, params->n_qubits, 0u,
                                        params->threads);
        if (st != BM_OK) {
            bm_qsim_plan_free(&plan);
            return st;
        }
        cur_in = psi_out;
    }

    for (uint32_t s = 0u; s < plan.n_steps; s++) {
        const qsim_plan_step *step = &plan.steps[s];
        const bm_qsim_c32 *src = (s == 0u) ? cur_in : psi_out;
        if (step->kind == QSIM_STEP_BLOCK) {
            const uint64_t n_blocks = 1ull << (params->n_qubits - step->k);
            st = bm_cpu_qsim_exec_block_range(src, psi_out, params->n_qubits,
                                              step, 0ull, n_blocks,
                                              params->threads);
        } else {
            st = bm_cpu_qsim_exec_diag_batch_range(
                src, psi_out, params->n_qubits, step, 0ull, n_amps,
                params->threads);
        }
        if (st != BM_OK) {
            bm_qsim_plan_free(&plan);
            return st;
        }
    }

    if (info != NULL) {
        info->n_blocks = plan.n_steps;
        info->n_diag_batches = plan.n_diag_batches;
        info->gates_fused = plan.total_gates_fused;
        info->gpu_ns = 0.0;
    }
    bm_qsim_plan_free(&plan);
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Pillar 3: Multi-Term Pauli-String Hamiltonian Expectation <psi| H |psi>
// ---------------------------------------------------------------------------

typedef struct pauli_job {
    const bm_qsim_c32 *psi;
    const bm_qsim_pauli_term *terms;
    uint32_t n_terms;
    uint64_t i_start;
    uint64_t i_end;
    uint32_t parts;
    int want_terms;
    double part_exp[BM_SME_MAX_THREADS];
    double part_norm2[BM_SME_MAX_THREADS];
    double *part_terms; // [parts * n_terms] if want_terms
    int err;
} pauli_job;

static void pauli_part(void *ctx, uint32_t idx)
{
    pauli_job *j = (pauli_job *)ctx;
    const uint64_t tot = j->i_end - j->i_start;
    const uint64_t s = j->i_start + (tot * idx) / j->parts;
    const uint64_t e = j->i_start + (tot * (idx + 1u)) / j->parts;
    double *tacc = j->want_terms ? (j->part_terms + (size_t)idx * j->n_terms)
                                 : NULL;
    if (tacc != NULL) {
        memset(tacc, 0, (size_t)j->n_terms * sizeof(double));
    }

    double sum_e = 0.0;
    double sum_n2 = 0.0;

    // Loop over aligned 256-amplitude L1-resident tiles so psi is read once
    // from DRAM and every msb >= 256 bit is constant across the entire tile,
    // keeping GPU + CPU msb half-skip predicates 100% identical for any split!
    static const float sgn4_tbl[4][4] = {
        {1.0f, 1.0f, 1.0f, 1.0f},
        {1.0f, -1.0f, 1.0f, -1.0f},
        {1.0f, 1.0f, -1.0f, -1.0f},
        {1.0f, -1.0f, -1.0f, 1.0f},
    };
    const uint64_t tile = 256ull;
    for (uint64_t b0 = s; b0 < e;) {
        const uint64_t next_align = (b0 + tile) & ~(tile - 1ull);
        const uint64_t b1 = next_align < e ? next_align : e;
        const uint32_t cnt = (uint32_t)(b1 - b0);
        float p_buf[256];
        double tile_n2 = 0.0;
        {
            uint32_t k = 0u;
            float32x4_t vn2 = vdupq_n_f32(0.0f);
            for (; k + 4u <= cnt; k += 4u) {
                float32x4x2_t a = vld2q_f32((const float *)(j->psi + b0 + k));
                float32x4_t pv =
                    vfmaq_f32(vmulq_f32(a.val[0], a.val[0]), a.val[1], a.val[1]);
                vst1q_f32(p_buf + k, pv);
                vn2 = vaddq_f32(vn2, pv);
            }
            float tn[4];
            vst1q_f32(tn, vn2);
            tile_n2 = ((double)tn[0] + (double)tn[1]) +
                      ((double)tn[2] + (double)tn[3]);
            for (; k < cnt; k++) {
                const float r = j->psi[b0 + k].re, im = j->psi[b0 + k].im;
                const float pv = r * r + im * im;
                p_buf[k] = pv;
                tile_n2 += (double)pv;
            }
        }
        sum_n2 += tile_n2;
        const int aligned4 = ((b0 & 3ull) == 0ull);
        for (uint32_t m = 0u; m < j->n_terms; m++) {
            const uint32_t xm = j->terms[m].x_mask;
            const uint32_t zm = j->terms[m].z_mask;
            const double cm = (double)j->terms[m].coeff;
            double term_s = 0.0;
            if (xm == 0u) {
                if ((zm & 255u) == 0u) {
                    const double sgn =
                        (zm != 0u && (popcount_u32((uint32_t)b0 & zm) & 1u))
                            ? -1.0
                            : 1.0;
                    term_s = sgn * tile_n2;
                } else if (aligned4) {
                    const float32x4_t vs0 = vld1q_f32(sgn4_tbl[zm & 3u]);
                    const uint32_t zm_hi = zm & ~3u;
                    float32x4_t vac = vdupq_n_f32(0.0f);
                    uint32_t k = 0u;
                    for (; k + 4u <= cnt; k += 4u) {
                        const uint32_t u = (uint32_t)(b0 + k);
                        float32x4_t pv = vld1q_f32(p_buf + k);
                        float32x4_t sv =
                            (popcount_u32(u & zm_hi) & 1u) ? vnegq_f32(vs0) : vs0;
                        vac = vfmaq_f32(vac, pv, sv);
                    }
                    float tmp[4];
                    vst1q_f32(tmp, vac);
                    term_s = ((double)tmp[0] + (double)tmp[1]) +
                             ((double)tmp[2] + (double)tmp[3]);
                    for (; k < cnt; k++) {
                        const uint32_t u = (uint32_t)(b0 + k);
                        const double sgn =
                            (popcount_u32(u & zm) & 1u) ? -1.0 : 1.0;
                        term_s += sgn * (double)p_buf[k];
                    }
                } else {
                    for (uint32_t k = 0u; k < cnt; k++) {
                        const uint32_t u = (uint32_t)(b0 + k);
                        const double sgn =
                            (popcount_u32(u & zm) & 1u) ? -1.0 : 1.0;
                        term_s += sgn * (double)p_buf[k];
                    }
                }
            } else {
                const uint32_t ny = popcount_u32(xm & zm);
                const uint32_t ny4 = ny & 3u;
                const uint32_t msb = 1u << (31u - (uint32_t)__builtin_clz(xm));
                const int use_half = (msb >= tile);
                if (use_half) {
                    if (((uint32_t)b0 & msb) != 0u) {
                        continue;
                    }
                }
                const double mul = use_half ? 2.0 : 1.0;
                const int is_dot = (ny4 == 0u || ny4 == 2u);
                const double base_s =
                    is_dot ? ((ny4 == 0u) ? mul : -mul)
                           : ((ny4 == 1u) ? mul : -mul);
                if (aligned4 && (xm & 3u) == 0u) {
                    const float32x4_t vs0 = vld1q_f32(sgn4_tbl[zm & 3u]);
                    const uint32_t zm_hi = zm & ~3u;
                    const int const_z = ((zm & 255u) == 0u);
                    const double tile_zsgn =
                        (const_z && (popcount_u32((uint32_t)b0 & zm) & 1u))
                            ? -1.0
                            : 1.0;
                    float32x4_t vac = vdupq_n_f32(0.0f);
                    uint32_t k = 0u;
                    for (; k + 4u <= cnt; k += 4u) {
                        const uint32_t u = (uint32_t)(b0 + k);
                        float32x4x2_t a = vld2q_f32((const float *)(j->psi + u));
                        float32x4x2_t b =
                            vld2q_f32((const float *)(j->psi + (u ^ xm)));
                        float32x4_t val =
                            is_dot
                                ? vfmaq_f32(vmulq_f32(a.val[0], b.val[0]),
                                            a.val[1], b.val[1])
                                : vfmsq_f32(vmulq_f32(a.val[0], b.val[1]),
                                            a.val[1], b.val[0]);
                        if (const_z) {
                            vac = vaddq_f32(vac, val);
                        } else {
                            float32x4_t sv = (popcount_u32(u & zm_hi) & 1u)
                                                 ? vnegq_f32(vs0)
                                                 : vs0;
                            vac = vfmaq_f32(vac, val, sv);
                        }
                    }
                    float tmp[4];
                    vst1q_f32(tmp, vac);
                    double loc = ((double)tmp[0] + (double)tmp[1]) +
                                 ((double)tmp[2] + (double)tmp[3]);
                    if (const_z) loc *= tile_zsgn;
                    for (; k < cnt; k++) {
                        const uint32_t u = (uint32_t)(b0 + k);
                        const bm_qsim_c32 a = j->psi[u];
                        const bm_qsim_c32 b = j->psi[u ^ xm];
                        const double sgn =
                            (popcount_u32(u & zm) & 1u) ? -1.0 : 1.0;
                        const double v =
                            is_dot ? ((double)b.re * a.re + (double)b.im * a.im)
                                   : ((double)b.im * a.re - (double)b.re * a.im);
                        loc += sgn * v;
                    }
                    term_s = base_s * loc;
                } else {
                    for (uint32_t k = 0u; k < cnt; k++) {
                        const uint32_t u = (uint32_t)(b0 + k);
                        const bm_qsim_c32 a = j->psi[u];
                        const bm_qsim_c32 b = j->psi[u ^ xm];
                        const double sgn =
                            (popcount_u32(u & zm) & 1u) ? -base_s : base_s;
                        const double v =
                            is_dot ? ((double)b.re * a.re + (double)b.im * a.im)
                                   : ((double)b.im * a.re - (double)b.re * a.im);
                        term_s += sgn * v;
                    }
                }
            }
            sum_e += cm * term_s;
            if (tacc != NULL) {
                tacc[m] += term_s;
            }
        }
        b0 = b1;
    }
    j->part_exp[idx] = sum_e;
    j->part_norm2[idx] = sum_n2;
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_pauli_range(const bm_qsim_c32 *psi,
                        const bm_qsim_pauli_term *terms,
                        const bm_qsim_pauli_params *params, uint64_t i_start,
                        uint64_t i_end, double *expect_out, double *norm2_out,
                        double *term_out)
{
    if (i_start >= i_end) {
        if (expect_out) *expect_out = 0.0;
        if (norm2_out) *norm2_out = 0.0;
        if (term_out) {
            memset(term_out, 0, (size_t)params->n_terms * sizeof(double));
        }
        return BM_OK;
    }
    const uint64_t tot = i_end - i_start;
    const uint32_t parts = resolve_threads(params->threads, tot, 2048u);
    int sc_slot = -1;
    double *pterms = NULL;
    if (term_out != NULL) {
        pterms = (double *)qsim_scratch_borrow(
            (size_t)parts * params->n_terms * sizeof(double), &sc_slot);
        if (pterms == NULL) return BM_ERR_MEMORY;
    }

    pauli_job job;
    memset(&job, 0, sizeof job);
    job.psi = psi;
    job.terms = terms;
    job.n_terms = params->n_terms;
    job.i_start = i_start;
    job.i_end = i_end;
    job.parts = parts;
    job.want_terms = (term_out != NULL);
    job.part_terms = pterms;

    if (parts == 1u) {
        pauli_part(&job, 0u);
    } else {
        bm_sme_pool_run(pauli_part, &job, parts);
    }

    double tot_e = 0.0, tot_n2 = 0.0;
    for (uint32_t p = 0u; p < parts; p++) {
        tot_e += job.part_exp[p];
        tot_n2 += job.part_norm2[p];
    }
    if (term_out != NULL) {
        for (uint32_t m = 0u; m < params->n_terms; m++) {
            double s = 0.0;
            for (uint32_t p = 0u; p < parts; p++) {
                s += pterms[(size_t)p * params->n_terms + m];
            }
            term_out[m] = s;
        }
        qsim_scratch_release(sc_slot, pterms);
    }
    if (expect_out) *expect_out = tot_e;
    if (norm2_out) *norm2_out = tot_n2;
    return BM_OK;
}

bm_status bm_cpu_qsim_pauli_expect_f32(const bm_qsim_c32 *psi,
                                       const bm_qsim_pauli_term *terms,
                                       const bm_qsim_pauli_params *params,
                                       float *expect_out, float *term_out,
                                       bm_qsim_pauli_info *info)
{
    bm_status st = bm_qsim_pauli_check(terms, params);
    if (st != BM_OK) return st;
    if (psi == NULL || expect_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint64_t n_amps = 1ull << params->n_qubits;
    const size_t pbytes = (size_t)n_amps * sizeof(bm_qsim_c32);
    const size_t tbytes = (size_t)params->n_terms * sizeof(float);
    if (ptrs_overlap_bytes(expect_out, sizeof(float), psi, pbytes)) {
        return BM_ERR_ARG;
    }
    if (term_out != NULL &&
        (ptrs_overlap_bytes(term_out, tbytes, psi, pbytes) ||
         ptrs_overlap_bytes(term_out, tbytes, expect_out, sizeof(float)))) {
        return BM_ERR_ARG;
    }

    int slot = -1;
    double *term_d = NULL;
    if (term_out != NULL) {
        term_d = (double *)qsim_scratch_borrow(
            (size_t)params->n_terms * sizeof(double), &slot);
        if (term_d == NULL) return BM_ERR_MEMORY;
    }

    double exp_d = 0.0, norm2_d = 0.0;
    st = bm_cpu_qsim_pauli_range(psi, terms, params, 0ull, n_amps, &exp_d,
                                 &norm2_d, term_d);
    if (st == BM_OK) {
        if (!isfinite(exp_d) || !isfinite(norm2_d)) {
            st = BM_ERR_NONFINITE;
        } else {
            *expect_out = (float)exp_d;
            if (term_out != NULL) {
                for (uint32_t m = 0u; m < params->n_terms; m++) {
                    term_out[m] = (float)term_d[m];
                }
            }
            if (info != NULL) {
                info->expectation = exp_d;
                info->state_norm2 = norm2_d;
                info->gpu_ns = 0.0;
            }
        }
    }
    if (term_d != NULL) {
        qsim_scratch_release(slot, term_d);
    }
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 4: Exact Born-Rule Measurement Shot Sampler (Philox4x32-10)
// ---------------------------------------------------------------------------

typedef struct born_blocks_job {
    const bm_qsim_c32 *psi;
    uint64_t n_amps;
    uint64_t b_start;
    uint64_t b_end;
    double *block_sums;
    uint32_t parts;
    int nf;
} born_blocks_job;

static void born_blocks_part(void *ctx, uint32_t idx)
{
    born_blocks_job *j = (born_blocks_job *)ctx;
    const uint64_t tot = j->b_end - j->b_start;
    const uint64_t bs = j->b_start + (tot * idx) / j->parts;
    const uint64_t be = j->b_start + (tot * (idx + 1u)) / j->parts;
    int local_nf = 0;

    for (uint64_t b = bs; b < be; b++) {
        const uint64_t i0 = b * QSIM_BORN_BLOCK_SIZE;
        const uint64_t i1 = (i0 + QSIM_BORN_BLOCK_SIZE < j->n_amps)
                                ? (i0 + QSIM_BORN_BLOCK_SIZE)
                                : j->n_amps;
        double sum = 0.0;
        uint64_t i = i0;
        float32x4_t acc = vdupq_n_f32(0.0f);
        // Accumulate in exact double chunks of 16 to retain full 53-bit precision
        // while keeping NEON vector throughput for large statevectors.
        for (; i + 4u <= i1; i += 4u) {
            float32x4x2_t v = vld2q_f32((const float *)(j->psi + i));
            float32x4_t p4 =
                vfmaq_f32(vmulq_f32(v.val[0], v.val[0]), v.val[1], v.val[1]);
            float tmp[4];
            vst1q_f32(tmp, p4);
            sum += ((double)tmp[0] + (double)tmp[1]) +
                   ((double)tmp[2] + (double)tmp[3]);
            acc = vaddq_f32(acc, p4);
        }
        (void)acc;
        for (; i < i1; i++) {
            const double r = (double)j->psi[i].re;
            const double im = (double)j->psi[i].im;
            sum += r * r + im * im;
        }
        if (!isfinite(sum)) {
            local_nf = 1;
        }
        j->block_sums[b] = sum;
    }
    if (local_nf) {
        __atomic_store_n(&j->nf, 1, __ATOMIC_RELAXED);
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_born_blocks_range(const bm_qsim_c32 *psi, uint32_t n_qubits,
                              uint64_t b_start, uint64_t b_end,
                              double *block_sums_out, uint32_t threads)
{
    if (b_start >= b_end) return BM_OK;
    const uint64_t n_amps = 1ull << n_qubits;
    const uint64_t tot = b_end - b_start;
    const uint32_t parts = resolve_threads(threads, tot, 64u);
    born_blocks_job job = {psi, n_amps, b_start, b_end, block_sums_out,
                           parts, 0};
    if (parts == 1u) {
        born_blocks_part(&job, 0u);
    } else {
        bm_sme_pool_run(born_blocks_part, &job, parts);
    }
    return __atomic_load_n(&job.nf, __ATOMIC_RELAXED) ? BM_ERR_NONFINITE
                                                      : BM_OK;
}

typedef struct born_shots_job {
    const bm_qsim_c32 *psi;
    const double *block_cdf; // length n_blocks + 1 (exclusive prefix sum)
    uint64_t n_amps;
    uint64_t n_blocks;
    double total_prob;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t *shots_out;
    uint32_t parts;
} born_shots_job;

static void born_shots_part(void *ctx, uint32_t idx)
{
    born_shots_job *j = (born_shots_job *)ctx;
    const uint32_t tot = j->s_end - j->s_start;
    const uint32_t ss =
        j->s_start + (uint32_t)(((uint64_t)tot * idx) / j->parts);
    const uint32_t se =
        j->s_start + (uint32_t)(((uint64_t)tot * (idx + 1u)) / j->parts);

    for (uint32_t s = ss; s < se; s++) {
        uint32_t r[4];
        qsim_philox4x32_10(s, 0u, 0u, 0u, j->seed_lo, j->seed_hi, r);
        const double u = qsim_u48_from_u32x2(r[0], r[1]);
        const double target = u * j->total_prob;

        // Binary search block_cdf[0..n_blocks] for largest b with
        // block_cdf[b] <= target (stopping strictly below n_blocks).
        uint64_t lo = 0ull, hi = j->n_blocks;
        while (lo + 1ull < hi) {
            const uint64_t mid = lo + ((hi - lo) >> 1);
            if (j->block_cdf[mid] <= target) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        // Skip empty trailing zero-probability blocks if target fell on edge.
        while (lo > 0ull && j->block_cdf[lo] == j->block_cdf[lo + 1ull]) {
            lo--;
        }
        double rem = target - j->block_cdf[lo];
        const uint64_t i0 = lo * QSIM_BORN_BLOCK_SIZE;
        const uint64_t i1 = (i0 + QSIM_BORN_BLOCK_SIZE < j->n_amps)
                                ? (i0 + QSIM_BORN_BLOCK_SIZE)
                                : j->n_amps;
        double acc = 0.0;
        uint64_t chosen = i0;
        uint64_t last_nz = i0;
        int found = 0;
        for (uint64_t i = i0; i < i1; i++) {
            const double re = (double)j->psi[i].re;
            const double im = (double)j->psi[i].im;
            const double p = re * re + im * im;
            if (p > 0.0) {
                last_nz = i;
            }
            acc += p;
            if (acc > rem) {
                chosen = i;
                found = 1;
                break;
            }
        }
        j->shots_out[s] = (uint32_t)(found ? chosen : last_nz);
    }
}

__attribute__((visibility("hidden"))) bm_status
bm_cpu_qsim_born_shots_range(const bm_qsim_c32 *psi, uint32_t n_qubits,
                             const double *block_cdf, uint64_t n_blocks,
                             double total_prob, uint64_t seed,
                             uint32_t s_start, uint32_t s_end,
                             uint32_t *shots_out, uint32_t threads)
{
    if (s_start >= s_end) return BM_OK;
    const uint64_t n_amps = 1ull << n_qubits;
    const uint32_t tot = s_end - s_start;
    const uint32_t parts = resolve_threads(threads, tot, 1024u);
    born_shots_job job = {psi,
                          block_cdf,
                          n_amps,
                          n_blocks,
                          total_prob,
                          (uint32_t)(seed & 0xFFFFFFFFull),
                          (uint32_t)(seed >> 32),
                          s_start,
                          s_end,
                          shots_out,
                          parts};
    if (parts == 1u) {
        born_shots_part(&job, 0u);
    } else {
        bm_sme_pool_run(born_shots_part, &job, parts);
    }
    return BM_OK;
}

bm_status bm_cpu_qsim_sample_shots_f32(const bm_qsim_c32 *psi,
                                       uint32_t *shots_out,
                                       const bm_qsim_sample_params *params,
                                       bm_qsim_sample_info *info)
{
    bm_status st = bm_qsim_sample_params_check(params);
    if (st != BM_OK) return st;
    if (psi == NULL || shots_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint64_t n_amps = 1ull << params->n_qubits;
    const size_t pbytes = (size_t)n_amps * sizeof(bm_qsim_c32);
    const size_t sbytes = (size_t)params->n_shots * sizeof(uint32_t);
    if (ptrs_overlap_bytes(shots_out, sbytes, psi, pbytes)) {
        return BM_ERR_ARG;
    }

    const uint64_t n_blocks =
        (n_amps + QSIM_BORN_BLOCK_SIZE - 1ull) / QSIM_BORN_BLOCK_SIZE;
    int slot = -1;
    double *block_cdf = (double *)qsim_scratch_borrow(
        (size_t)(n_blocks + 1ull) * sizeof(double), &slot);
    if (block_cdf == NULL) return BM_ERR_MEMORY;

    st = bm_cpu_qsim_born_blocks_range(psi, params->n_qubits, 0ull, n_blocks,
                                       block_cdf, params->threads);
    if (st != BM_OK) {
        qsim_scratch_release(slot, block_cdf);
        return st;
    }

    double run = 0.0;
    for (uint64_t b = 0ull; b < n_blocks; b++) {
        const double v = block_cdf[b];
        block_cdf[b] = run;
        run += v;
    }
    block_cdf[n_blocks] = run;
    if (!isfinite(run)) {
        qsim_scratch_release(slot, block_cdf);
        return BM_ERR_NONFINITE;
    }
    if (run <= 0.0) {
        qsim_scratch_release(slot, block_cdf);
        return BM_ERR_RANGE;
    }

    st = bm_cpu_qsim_born_shots_range(psi, params->n_qubits, block_cdf,
                                      n_blocks, run, params->seed, 0u,
                                      params->n_shots, shots_out,
                                      params->threads);
    if (st == BM_OK && info != NULL) {
        info->total_prob = run;
        info->gpu_ns = 0.0;
    }
    qsim_scratch_release(slot, block_cdf);
    return st;
}

// ---------------------------------------------------------------------------
// Pillar 5: Exact Adjoint-State Differentiation (Fused 6-Qubit Backward Sweep)
// ---------------------------------------------------------------------------

typedef struct apply_ham_job {
    const bm_qsim_c32 *psi;
    bm_qsim_c32 *lam;
    const bm_qsim_pauli_term *terms;
    uint32_t n_terms;
    uint64_t n_amps;
    uint32_t parts;
    double part_exp[BM_SME_MAX_THREADS];
} apply_ham_job;

static void apply_ham_part(void *ctx, uint32_t idx)
{
    apply_ham_job *j = (apply_ham_job *)ctx;
    const uint64_t s = (j->n_amps * idx) / j->parts;
    const uint64_t e = (j->n_amps * (idx + 1u)) / j->parts;
    double sum_e = 0.0;

    for (uint64_t i = s; i < e; i++) {
        const uint32_t u = (uint32_t)i;
        double lr = 0.0, li = 0.0;
        for (uint32_t m = 0u; m < j->n_terms; m++) {
            const uint32_t xm = j->terms[m].x_mask;
            const uint32_t zm = j->terms[m].z_mask;
            const double cm = (double)j->terms[m].coeff;
            const uint32_t src_i = u ^ xm;
            const bm_qsim_c32 pv = j->psi[src_i];
            const double sgn =
                (popcount_u32(src_i & zm) & 1u) ? -cm : cm;
            const uint32_t ny4 = popcount_u32(xm & zm) & 3u;
            if (ny4 == 0u) {
                lr += sgn * (double)pv.re;
                li += sgn * (double)pv.im;
            } else if (ny4 == 2u) {
                lr -= sgn * (double)pv.re;
                li -= sgn * (double)pv.im;
            } else if (ny4 == 1u) {
                // i * (re + i im) = -im + i re
                lr -= sgn * (double)pv.im;
                li += sgn * (double)pv.re;
            } else {
                // -i * (re + i im) = im - i re
                lr += sgn * (double)pv.im;
                li -= sgn * (double)pv.re;
            }
        }
        j->lam[i].re = (float)lr;
        j->lam[i].im = (float)li;
        sum_e += (double)j->psi[i].re * lr + (double)j->psi[i].im * li;
    }
    j->part_exp[idx] = sum_e;
}

typedef struct adj_blk_job {
    bm_qsim_c32 *psi;
    bm_qsim_c32 *lam;
    const qsim_plan_step *step;
    uint64_t n_blocks;
    uint32_t parts;
    double part_grad[BM_SME_MAX_THREADS][QSIM_ADJ_MAX_BLK_PARAMS];
} adj_blk_job;

static void adj_blk_part(void *ctx, uint32_t idx)
{
    adj_blk_job *j = (adj_blk_job *)ctx;
    const qsim_plan_step *step = j->step;
    const uint32_t k = step->k;
    const uint32_t m_cnt = 1u << k;
    const uint64_t bs = (j->n_blocks * idx) / j->parts;
    const uint64_t be = (j->n_blocks * (idx + 1u)) / j->parts;

    double gacc[QSIM_ADJ_MAX_BLK_PARAMS];
    for (uint32_t p = 0u; p < step->blk_n_params; p++) {
        gacc[p] = 0.0;
    }

    uint64_t offs[64];
    for (uint32_t m = 0u; m < m_cnt; m++) {
        uint64_t o = 0ull;
        for (uint32_t b = 0u; b < k; b++) {
            if ((m & (1u << b)) != 0u) {
                o |= (1ull << step->qubits[b]);
            }
        }
        offs[m] = o;
    }

    float pr[64], pi[64], lr[64], li[64];
    for (uint64_t b = bs; b < be; b++) {
        const uint64_t base = insert_zero_bits(b, step->qubits, k);
        for (uint32_t m = 0u; m < m_cnt; m++) {
            const uint64_t gi = base + offs[m];
            pr[m] = j->psi[gi].re;
            pi[m] = j->psi[gi].im;
            lr[m] = j->lam[gi].re;
            li[m] = j->lam[gi].im;
        }

        for (uint32_t gi = 0u; gi < step->n_gates; gi++) {
            const qsim_blk_gate *g = &step->blk_gates[gi];
            if (g->op == QSIM_BLK_OP_1Q) {
                const uint32_t st = 1u << g->lq0;
                const uint32_t lm = st - 1u;
                const uint32_t half = m_cnt >> 1;
                const float u00r = g->u[0].re, u00i = g->u[0].im;
                const float u01r = g->u[1].re, u01i = g->u[1].im;
                const float u10r = g->u[2].re, u10i = g->u[2].im;
                const float u11r = g->u[3].re, u11i = g->u[3].im;
                double gs = 0.0;
                for (uint32_t p = 0u; p < half; p++) {
                    const uint32_t i0 = ((p & ~lm) << 1) | (p & lm);
                    const uint32_t i1 = i0 | st;
                    // 1. Uncompute psi <- U^dagger psi
                    const float a0r = pr[i0], a0i = pi[i0];
                    const float a1r = pr[i1], a1i = pi[i1];
                    const float b0r =
                        u00r * a0r - u00i * a0i + u01r * a1r - u01i * a1i;
                    const float b0i =
                        u00r * a0i + u00i * a0r + u01r * a1i + u01i * a1r;
                    const float b1r =
                        u10r * a0r - u10i * a0i + u11r * a1r - u11i * a1i;
                    const float b1i =
                        u10r * a0i + u10i * a0r + u11r * a1i + u11i * a1r;
                    pr[i0] = b0r;
                    pi[i0] = b0i;
                    pr[i1] = b1r;
                    pi[i1] = b1i;

                    const float l0r = lr[i0], l0i = li[i0];
                    const float l1r = lr[i1], l1i = li[i1];

                    // 2. Accumulate 2 Re(<lambda | dU/dtheta | psi_before>)
                    if (g->param_idx >= 0) {
                        const float d0r = g->du[0].re * b0r - g->du[0].im * b0i +
                                          g->du[1].re * b1r - g->du[1].im * b1i;
                        const float d0i = g->du[0].re * b0i + g->du[0].im * b0r +
                                          g->du[1].re * b1i + g->du[1].im * b1r;
                        const float d1r = g->du[2].re * b0r - g->du[2].im * b0i +
                                          g->du[3].re * b1r - g->du[3].im * b1i;
                        const float d1i = g->du[2].re * b0i + g->du[2].im * b0r +
                                          g->du[3].re * b1i + g->du[3].im * b1r;
                        gs += 2.0 * (((double)l0r * (double)d0r +
                                      (double)l0i * (double)d0i) +
                                     ((double)l1r * (double)d1r +
                                      (double)l1i * (double)d1i));
                    }

                    // 3. Uncompute lambda <- U^dagger lambda
                    lr[i0] = u00r * l0r - u00i * l0i + u01r * l1r - u01i * l1i;
                    li[i0] = u00r * l0i + u00i * l0r + u01r * l1i + u01i * l1r;
                    lr[i1] = u10r * l0r - u10i * l0i + u11r * l1r - u11i * l1i;
                    li[i1] = u10r * l0i + u10i * l0r + u11r * l1i + u11i * l1r;
                }
                if (g->param_idx >= 0) {
                    gacc[g->local_pidx] += gs;
                }
            } else if (g->op == QSIM_BLK_OP_2Q) {
                const uint32_t qlo = g->lq0 < g->lq1 ? g->lq0 : g->lq1;
                const uint32_t qhi = g->lq0 < g->lq1 ? g->lq1 : g->lq0;
                const uint32_t sq[2] = {qlo, qhi};
                const uint32_t s0 = 1u << g->lq0;
                const uint32_t s1 = 1u << g->lq1;
                const uint32_t nq = m_cnt >> 2;
                double gs = 0.0;
                for (uint32_t q = 0u; q < nq; q++) {
                    const uint32_t bb = (uint32_t)insert_zero_bits(q, sq, 2u);
                    const uint32_t ix[4] = {bb, bb | s1, bb | s0, bb | s0 | s1};
                    float ar[4], ai[4], alr[4], ali[4], br[4], bi[4];
                    for (uint32_t c = 0u; c < 4u; c++) {
                        ar[c] = pr[ix[c]];
                        ai[c] = pi[ix[c]];
                        alr[c] = lr[ix[c]];
                        ali[c] = li[ix[c]];
                    }
                    for (uint32_t r = 0u; r < 4u; r++) {
                        float sr = 0.0f, si = 0.0f;
                        for (uint32_t c = 0u; c < 4u; c++) {
                            const float mr = g->u[r * 4u + c].re;
                            const float mi = g->u[r * 4u + c].im;
                            sr += mr * ar[c] - mi * ai[c];
                            si += mr * ai[c] + mi * ar[c];
                        }
                        br[r] = sr;
                        bi[r] = si;
                        pr[ix[r]] = sr;
                        pi[ix[r]] = si;
                    }
                    if (g->param_idx >= 0) {
                        for (uint32_t r = 0u; r < 4u; r++) {
                            float dr = 0.0f, di = 0.0f;
                            for (uint32_t c = 0u; c < 4u; c++) {
                                const float mr = g->du[r * 4u + c].re;
                                const float mi = g->du[r * 4u + c].im;
                                dr += mr * br[c] - mi * bi[c];
                                di += mr * bi[c] + mi * br[c];
                            }
                            gs += 2.0 * ((double)alr[r] * (double)dr +
                                         (double)ali[r] * (double)di);
                        }
                    }
                    for (uint32_t r = 0u; r < 4u; r++) {
                        float sr = 0.0f, si = 0.0f;
                        for (uint32_t c = 0u; c < 4u; c++) {
                            const float mr = g->u[r * 4u + c].re;
                            const float mi = g->u[r * 4u + c].im;
                            sr += mr * alr[c] - mi * ali[c];
                            si += mr * ali[c] + mi * alr[c];
                        }
                        lr[ix[r]] = sr;
                        li[ix[r]] = si;
                    }
                }
                if (g->param_idx >= 0) {
                    gacc[g->local_pidx] += gs;
                }
            } else if (g->op == QSIM_BLK_OP_TOFFOLI) {
                const uint32_t cm = (1u << g->lq0) | (1u << g->lq1);
                const uint32_t tm = 1u << g->lq2;
                for (uint32_t m = 0u; m < m_cnt; m++) {
                    if ((m & cm) == cm && (m & tm) == 0u) {
                        const uint32_t m1 = m | tm;
                        float tr = pr[m], ti = pi[m];
                        pr[m] = pr[m1];
                        pi[m] = pi[m1];
                        pr[m1] = tr;
                        pi[m1] = ti;
                        tr = lr[m];
                        ti = li[m];
                        lr[m] = lr[m1];
                        li[m] = li[m1];
                        lr[m1] = tr;
                        li[m1] = ti;
                    }
                }
            } else if (g->op == QSIM_BLK_OP_MCPHASE) {
                const uint32_t cm = g->lq0;
                const float cr = (float)cos((double)g->phase);
                const float ci = (float)sin((double)g->phase);
                for (uint32_t m = 0u; m < m_cnt; m++) {
                    if ((m & cm) == cm) {
                        const float ar = pr[m], ai = pi[m];
                        pr[m] = ar * cr - ai * ci;
                        pi[m] = ar * ci + ai * cr;
                        const float alr = lr[m], ali = li[m];
                        lr[m] = alr * cr - ali * ci;
                        li[m] = alr * ci + ali * cr;
                    }
                }
            }
        }

        for (uint32_t m = 0u; m < m_cnt; m++) {
            const uint64_t gi = base + offs[m];
            j->psi[gi].re = pr[m];
            j->psi[gi].im = pi[m];
            j->lam[gi].re = lr[m];
            j->lam[gi].im = li[m];
        }
    }

    for (uint32_t p = 0u; p < step->blk_n_params; p++) {
        j->part_grad[idx][p] = gacc[p];
    }
}

typedef struct adj_mcphase_job {
    bm_qsim_c32 *psi;
    bm_qsim_c32 *lam;
    uint32_t mask;
    int param_idx;
    float cs; // cos(-theta)
    float sn; // sin(-theta)
    uint64_t n_amps;
    uint32_t parts;
    double part_g[BM_SME_MAX_THREADS];
} adj_mcphase_job;

static void adj_mcphase_part(void *ctx, uint32_t idx)
{
    adj_mcphase_job *j = (adj_mcphase_job *)ctx;
    const uint64_t s = (j->n_amps * idx) / j->parts;
    const uint64_t e = (j->n_amps * (idx + 1u)) / j->parts;
    const uint32_t cm = j->mask;
    const float cr = j->cs, ci = j->sn;
    double gs = 0.0;
    for (uint64_t i = s; i < e; i++) {
        if ((((uint32_t)i) & cm) == cm) {
            const float pr = j->psi[i].re, pi = j->psi[i].im;
            const float lr = j->lam[i].re, li = j->lam[i].im;
            if (j->param_idx >= 0) {
                gs += 2.0 * ((double)li * (double)pr - (double)lr * (double)pi);
            }
            j->psi[i].re = pr * cr - pi * ci;
            j->psi[i].im = pr * ci + pi * cr;
            j->lam[i].re = lr * cr - li * ci;
            j->lam[i].im = lr * ci + li * cr;
        }
    }
    j->part_g[idx] = gs;
}

bm_status bm_cpu_qsim_adjoint_grad_f32(const bm_qsim_c32 *psi_in,
                                       bm_qsim_c32 *psi_out,
                                       const bm_qsim_gate *gates,
                                       const bm_qsim_pauli_term *terms,
                                       float *expect_out, float *grad_out,
                                       const bm_qsim_adjoint_params *params,
                                       bm_qsim_adjoint_info *info)
{
    bm_status st = bm_qsim_adjoint_params_check(gates, terms, params);
    if (st != BM_OK) return st;
    if (grad_out == NULL) {
        return BM_ERR_ARG;
    }
    const uint64_t n_amps = 1ull << params->n_qubits;
    const size_t pbytes = (size_t)n_amps * sizeof(bm_qsim_c32);
    const size_t gbytes = (size_t)params->n_params * sizeof(float);

    if (psi_in != NULL && psi_out != NULL &&
        ptrs_partial_overlap(psi_in, psi_out, pbytes)) {
        return BM_ERR_ARG;
    }
    if (ptrs_overlap_bytes(grad_out, gbytes, psi_in, pbytes) ||
        ptrs_overlap_bytes(grad_out, gbytes, psi_out, pbytes) ||
        ptrs_overlap_bytes(grad_out, gbytes, expect_out, sizeof(float))) {
        return BM_ERR_ARG;
    }
    if (expect_out != NULL &&
        (ptrs_overlap_bytes(expect_out, sizeof(float), psi_in, pbytes) ||
         ptrs_overlap_bytes(expect_out, sizeof(float), psi_out, pbytes))) {
        return BM_ERR_ARG;
    }

    int psi_slot = -1, lam_slot = -1, gd_slot = -1;
    bm_qsim_c32 *psi_work = (bm_qsim_c32 *)qsim_scratch_borrow(pbytes, &psi_slot);
    bm_qsim_c32 *lam_work = (bm_qsim_c32 *)qsim_scratch_borrow(pbytes, &lam_slot);
    double *grad_d = (double *)qsim_scratch_borrow(
        (size_t)params->n_params * sizeof(double), &gd_slot);
    if (psi_work == NULL || lam_work == NULL || grad_d == NULL) {
        if (psi_work) qsim_scratch_release(psi_slot, psi_work);
        if (lam_work) qsim_scratch_release(lam_slot, lam_work);
        if (grad_d) qsim_scratch_release(gd_slot, grad_d);
        return BM_ERR_MEMORY;
    }
    memset(grad_d, 0, (size_t)params->n_params * sizeof(double));

    // 1. Forward pass: |psi_work> = U(theta) |psi_in>
    bm_qsim_circuit_params cp = {params->n_qubits, params->n_gates,
                                 params->max_block_qubits, params->threads,
                                 params->flags};
    bm_qsim_circuit_info cinfo;
    memset(&cinfo, 0, sizeof cinfo);
    st = bm_cpu_qsim_run_circuit_f32(psi_in, psi_work, gates, &cp, &cinfo);
    if (st != BM_OK) {
        qsim_scratch_release(psi_slot, psi_work);
        qsim_scratch_release(lam_slot, lam_work);
        qsim_scratch_release(gd_slot, grad_d);
        return st;
    }
    if (psi_out != NULL) {
        memcpy(psi_out, psi_work, pbytes);
    }

    // 2. Apply H: |lam_work> = H |psi_work>, E = Re(<psi | lam>)
    const uint32_t h_parts = resolve_threads(params->threads, n_amps, 2048u);
    apply_ham_job hjob;
    memset(&hjob, 0, sizeof hjob);
    hjob.psi = psi_work;
    hjob.lam = lam_work;
    hjob.terms = terms;
    hjob.n_terms = params->n_terms;
    hjob.n_amps = n_amps;
    hjob.parts = h_parts;
    if (h_parts == 1u) {
        apply_ham_part(&hjob, 0u);
    } else {
        bm_sme_pool_run(apply_ham_part, &hjob, h_parts);
    }
    double energy = 0.0;
    for (uint32_t p = 0u; p < h_parts; p++) {
        energy += hjob.part_exp[p];
    }

    // 3. Build & run fused backward adjoint plan
    qsim_plan bwd_plan;
    st = bm_qsim_plan_build(gates, params->n_gates, params->n_qubits,
                            params->max_block_qubits,
                            (params->flags & BM_QSIM_CIRCUIT_NO_FUSE) != 0u, 1,
                            &bwd_plan);
    if (st != BM_OK) {
        qsim_scratch_release(psi_slot, psi_work);
        qsim_scratch_release(lam_slot, lam_work);
        qsim_scratch_release(gd_slot, grad_d);
        return st;
    }

    for (uint32_t s = 0u; s < bwd_plan.n_steps; s++) {
        const qsim_plan_step *step = &bwd_plan.steps[s];
        if (step->kind == QSIM_STEP_BLOCK) {
            const uint64_t n_blocks = 1ull << (params->n_qubits - step->k);
            const uint32_t min_per = (step->k >= 5u) ? 64u : 512u;
            const uint32_t parts =
                resolve_threads(params->threads, n_blocks, min_per);
            adj_blk_job aj;
            memset(&aj, 0, sizeof aj);
            aj.psi = psi_work;
            aj.lam = lam_work;
            aj.step = step;
            aj.n_blocks = n_blocks;
            aj.parts = parts;
            if (parts == 1u) {
                adj_blk_part(&aj, 0u);
            } else {
                bm_sme_pool_run(adj_blk_part, &aj, parts);
            }
            for (uint32_t p = 0u; p < step->blk_n_params; p++) {
                double sum = 0.0;
                for (uint32_t t = 0u; t < parts; t++) {
                    sum += aj.part_grad[t][p];
                }
                grad_d[step->blk_param_map[p]] += sum;
            }
        } else if (step->kind == QSIM_STEP_MCPHASE_ADJ) {
            const uint32_t parts =
                resolve_threads(params->threads, n_amps, 4096u);
            adj_mcphase_job mj;
            memset(&mj, 0, sizeof mj);
            mj.psi = psi_work;
            mj.lam = lam_work;
            mj.mask = step->mc_mask;
            mj.param_idx = step->mc_param_idx;
            mj.cs = (float)cos(-(double)step->mc_theta);
            mj.sn = (float)sin(-(double)step->mc_theta);
            mj.n_amps = n_amps;
            mj.parts = parts;
            if (parts == 1u) {
                adj_mcphase_part(&mj, 0u);
            } else {
                bm_sme_pool_run(adj_mcphase_part, &mj, parts);
            }
            if (step->mc_param_idx >= 0) {
                double sum = 0.0;
                for (uint32_t t = 0u; t < parts; t++) {
                    sum += mj.part_g[t];
                }
                grad_d[step->mc_param_idx] += sum;
            }
        }
    }

    int nf = !isfinite(energy);
    for (uint32_t p = 0u; p < params->n_params; p++) {
        if (!isfinite(grad_d[p])) nf = 1;
        grad_out[p] = (float)grad_d[p];
    }
    if (expect_out != NULL) {
        *expect_out = (float)energy;
    }
    if (info != NULL) {
        info->expectation = energy;
        info->fwd_blocks = cinfo.n_blocks;
        info->bwd_blocks = bwd_plan.n_steps;
        info->gpu_ns = 0.0;
    }

    bm_qsim_plan_free(&bwd_plan);
    qsim_scratch_release(psi_slot, psi_work);
    qsim_scratch_release(lam_slot, lam_work);
    qsim_scratch_release(gd_slot, grad_d);
    return nf ? BM_ERR_NONFINITE : BM_OK;
}
