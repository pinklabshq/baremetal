// SPDX-License-Identifier: Apache-2.0
#include <arm_sme.h>

#include "sme_peak.h"

// Groups of four streaming vectors, 64 floats at a 512-bit vector length.
#define GROUP_FLOATS 64u

uint64_t bm_sme_peak_fmas_per_iter(bm_sme_peak_kind kind)
{
    switch (kind) {
    case BM_SME_PEAK_FMOPA_F32:
        return 8u * 16u * 16u;
    case BM_SME_PEAK_FMOPA_F16:
    case BM_SME_PEAK_FMOPA_BF16:
        return 8u * 16u * 16u * 2u;
    case BM_SME_PEAK_VFMA:
        return 12u * 16u;
    case BM_SME_PEAK_ZAFMA:
        return 8u * 64u;
    case BM_SME_PEAK_KIND_COUNT:
        break;
    }
    return 0;
}

// Eight outer products per iteration over the given tiles, so one, two or four
// accumulators carry the dependency chain.
#define MOPA8(op, t0, t1, t2, t3, zn, zm)                                       \
    do {                                                                       \
        op(t0, p, p, zn, zm);                                                  \
        op(t1, p, p, zn, zm);                                                  \
        op(t2, p, p, zn, zm);                                                  \
        op(t3, p, p, zn, zm);                                                  \
        op(t0, p, p, zm, zn);                                                  \
        op(t1, p, p, zm, zn);                                                  \
        op(t2, p, p, zm, zn);                                                  \
        op(t3, p, p, zm, zn);                                                  \
    } while (0)

#define MOPA_LOOP(op, zn, zm)                                                  \
    do {                                                                       \
        if (tiles >= 4) {                                                      \
            for (uint64_t i = 0; i < iters; i++) MOPA8(op, 0, 1, 2, 3, zn, zm); \
        } else if (tiles == 2) {                                               \
            for (uint64_t i = 0; i < iters; i++) MOPA8(op, 0, 1, 0, 1, zn, zm); \
        } else {                                                               \
            for (uint64_t i = 0; i < iters; i++) MOPA8(op, 0, 0, 0, 0, zn, zm); \
        }                                                                      \
    } while (0)

__arm_locally_streaming __arm_new("za")
static float peak_fmopa(bm_sme_peak_kind kind, uint32_t tiles, uint64_t iters)
{
    const svbool_t p = svptrue_b32();
    svzero_za();
    if (kind == BM_SME_PEAK_FMOPA_F32) {
        const svfloat32_t zn = svdup_f32(1.0e-6f);
        const svfloat32_t zm = svdup_f32(2.0e-6f);
        MOPA_LOOP(svmopa_za32_f32_m, zn, zm);
    } else if (kind == BM_SME_PEAK_FMOPA_F16) {
        const svfloat16_t zn = svdup_f16((float16_t)1.0e-3f);
        const svfloat16_t zm = svdup_f16((float16_t)2.0e-3f);
        MOPA_LOOP(svmopa_za32_f16_m, zn, zm);
    } else {
        const svbfloat16_t zn = svreinterpret_bf16_u16(svdup_u16(0x3a83));
        const svbfloat16_t zm = svreinterpret_bf16_u16(svdup_u16(0x3b03));
        MOPA_LOOP(svmopa_za32_bf16_m, zn, zm);
    }
    float row[16];
    svst1_hor_za32(0, 0, p, row);
    return row[0];
}

__arm_locally_streaming
static float peak_vfma(uint64_t iters)
{
    const svbool_t p = svptrue_b32();
    const svfloat32_t x = svdup_f32(1.0e-6f);
    const svfloat32_t y = svdup_f32(0.999999f);
    svfloat32_t a0 = svdup_f32(0.0f), a1 = a0, a2 = a0, a3 = a0, a4 = a0,
                a5 = a0, a6 = a0, a7 = a0, a8 = a0, a9 = a0, a10 = a0, a11 = a0;
    for (uint64_t i = 0; i < iters; i++) {
        a0 = svmla_f32_x(p, a0, x, y);
        a1 = svmla_f32_x(p, a1, x, y);
        a2 = svmla_f32_x(p, a2, x, y);
        a3 = svmla_f32_x(p, a3, x, y);
        a4 = svmla_f32_x(p, a4, x, y);
        a5 = svmla_f32_x(p, a5, x, y);
        a6 = svmla_f32_x(p, a6, x, y);
        a7 = svmla_f32_x(p, a7, x, y);
        a8 = svmla_f32_x(p, a8, x, y);
        a9 = svmla_f32_x(p, a9, x, y);
        a10 = svmla_f32_x(p, a10, x, y);
        a11 = svmla_f32_x(p, a11, x, y);
    }
    a0 = svadd_f32_x(p, svadd_f32_x(p, svadd_f32_x(p, a0, a1),
                                    svadd_f32_x(p, a2, a3)),
                     svadd_f32_x(p, svadd_f32_x(p, a4, a5),
                                 svadd_f32_x(p, a6, a7)));
    a8 = svadd_f32_x(p, svadd_f32_x(p, a8, a9), svadd_f32_x(p, a10, a11));
    return svaddv_f32(p, svadd_f32_x(p, a0, a8));
}

__arm_locally_streaming __arm_new("za")
static float peak_zafma(uint64_t iters)
{
    svzero_za();
    const svfloat32x4_t x = svcreate4(svdup_f32(1.0e-6f), svdup_f32(2.0e-6f),
                                      svdup_f32(3.0e-6f), svdup_f32(4.0e-6f));
    const svfloat32x4_t y = svcreate4(svdup_f32(0.5f), svdup_f32(0.25f),
                                      svdup_f32(0.125f), svdup_f32(0.0625f));
    for (uint64_t i = 0; i < iters; i++) {
        svmla_za32_f32_vg1x4(0, x, y);
        svmla_za32_f32_vg1x4(1, x, y);
        svmla_za32_f32_vg1x4(2, x, y);
        svmla_za32_f32_vg1x4(3, x, y);
        svmla_za32_f32_vg1x4(4, x, y);
        svmla_za32_f32_vg1x4(5, x, y);
        svmla_za32_f32_vg1x4(6, x, y);
        svmla_za32_f32_vg1x4(7, x, y);
    }
    return svaddv_f32(svptrue_b32(), svget4(svread_za32_f32_vg1x4(0), 0));
}

uint64_t bm_sme_peak_run(bm_sme_peak_kind kind, uint32_t tiles,
                         uint64_t iters, float *sink)
{
    float value;
    switch (kind) {
    case BM_SME_PEAK_FMOPA_F32:
    case BM_SME_PEAK_FMOPA_F16:
    case BM_SME_PEAK_FMOPA_BF16:
        value = peak_fmopa(kind, tiles, iters);
        break;
    case BM_SME_PEAK_VFMA:
        value = peak_vfma(iters);
        break;
    case BM_SME_PEAK_ZAFMA:
        value = peak_zafma(iters);
        break;
    default:
        return 0;
    }
    if (sink != NULL) {
        *sink = value;
    }
    return iters * bm_sme_peak_fmas_per_iter(kind);
}

__arm_locally_streaming __arm_new("za")
static float peak_load(const float *buf, size_t floats, uint32_t passes)
{
    svzero_za();
    const svcount_t all = svptrue_c32();
    for (uint32_t pass = 0; pass < passes; pass++) {
        for (size_t i = 0; i < floats; i += 2u * GROUP_FLOATS) {
            svadd_za32_f32_vg1x4(0, svld1_f32_x4(all, buf + i));
            svadd_za32_f32_vg1x4(1, svld1_f32_x4(all, buf + i + 64));
        }
    }
    return svaddv_f32(svptrue_b32(), svget4(svread_za32_f32_vg1x4(0), 0));
}

uint64_t bm_sme_peak_load(const float *buf, size_t bytes, uint32_t passes,
                          float *sink)
{
    const size_t floats = bytes / sizeof(float) / 128u * 128u;
    const float value = peak_load(buf, floats, passes);
    if (sink != NULL) {
        *sink = value;
    }
    return (uint64_t)floats * sizeof(float) * passes;
}

// Four outer products a k step: two vectors of A by two of B, a 2 x 2 square
// of tiles, one vector load per tile.
#define LOOP_STEP(zn0, zn1, zm0, zm1)                                          \
    do {                                                                       \
        svmopa_za32_f32_m(0, p, p, zn0, zm0);                                  \
        svmopa_za32_f32_m(1, p, p, zn0, zm1);                                  \
        svmopa_za32_f32_m(2, p, p, zn1, zm0);                                  \
        svmopa_za32_f32_m(3, p, p, zn1, zm1);                                  \
    } while (0)

// Two k steps from one four-register load of each panel, 32 floats a step
// between them.
#define LOOP_PAIR(zn, zm)                                                      \
    do {                                                                       \
        LOOP_STEP(svget4(zn, 0), svget4(zn, 1), svget4(zm, 0), svget4(zm, 1));  \
        LOOP_STEP(svget4(zn, 2), svget4(zn, 3), svget4(zm, 2), svget4(zm, 3));  \
    } while (0)

// The four outer products of a step with no load in the loop.
static inline __attribute__((always_inline)) void
loop_peak(const float *ap, const float *bp, uint64_t steps)
    __arm_streaming __arm_inout("za")
{
    const svbool_t p = svptrue_b32();
    const svfloat32x4_t zn = svld1_f32_x4(svptrue_c32(), ap);
    const svfloat32x4_t zm = svld1_f32_x4(svptrue_c32(), bp);
    for (uint64_t s = 0; s < steps; s += 2) {
        LOOP_PAIR(zn, zm);
    }
}

// One load of each panel a pair, used as soon as it lands.
static inline __attribute__((always_inline)) void
loop_pair(const float *ap, const float *bp, uint64_t steps)
    __arm_streaming __arm_inout("za")
{
    const svbool_t p = svptrue_b32();
    const svcount_t full = svptrue_c32();
    for (uint64_t s = 0; s < steps; s += 2) {
        const svfloat32x4_t zn = svld1_f32_x4(full, ap + s * 32);
        const svfloat32x4_t zm = svld1_f32_x4(full, bp + s * 32);
        LOOP_PAIR(zn, zm);
    }
}

// The steps past the last whole turn of a rolling loop, a pair at a time.
#define LOOP_TAIL(ap, bp)                                                      \
    do {                                                                       \
        for (; s + 2 <= steps; s += 2) {                                       \
            const svfloat32x4_t zn = svld1_f32_x4(full, ap + s * 32);          \
            const svfloat32x4_t zm = svld1_f32_x4(full, bp + s * 32);          \
            LOOP_PAIR(zn, zm);                                                 \
        }                                                                      \
    } while (0)

// Two sets take turns: the next pair's loads go out before this pair's outer
// products, eight outer products of lead.
static inline __attribute__((always_inline)) void
loop_turns2(const float *ap, const float *bp, uint64_t steps)
    __arm_streaming __arm_inout("za")
{
    const svbool_t p = svptrue_b32();
    const svcount_t full = svptrue_c32();
    uint64_t s = 0;
    svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
    svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
    for (; s + 6 <= steps; s += 4) {
        const svfloat32x4_t zn1 = svld1_f32_x4(full, ap + (s + 2) * 32);
        const svfloat32x4_t zm1 = svld1_f32_x4(full, bp + (s + 2) * 32);
        LOOP_PAIR(zn0, zm0);
        zn0 = svld1_f32_x4(full, ap + (s + 4) * 32);
        zm0 = svld1_f32_x4(full, bp + (s + 4) * 32);
        LOOP_PAIR(zn1, zm1);
    }
    if (s + 2 <= steps) {
        LOOP_PAIR(zn0, zm0);
        s += 2;
    }
    LOOP_TAIL(ap, bp);
}

// Two-register loads, one k step a pair: four loads for four outer products.
static inline __attribute__((always_inline)) void
loop_x2(const float *ap, const float *bp, uint64_t steps)
    __arm_streaming __arm_inout("za")
{
    const svbool_t p = svptrue_b32();
    const svcount_t full = svptrue_c32();
    for (uint64_t s = 0; s < steps; s++) {
        const svfloat32x2_t zn = svld1_f32_x2(full, ap + s * 32);
        const svfloat32x2_t zm = svld1_f32_x2(full, bp + s * 32);
        LOOP_STEP(svget2(zn, 0), svget2(zn, 1), svget2(zm, 0), svget2(zm, 1));
    }
}

// Three sets take turns, twelve outer products of lead.
static inline __attribute__((always_inline)) void
loop_turns3(const float *ap, const float *bp, uint64_t steps)
    __arm_streaming __arm_inout("za")
{
    const svbool_t p = svptrue_b32();
    const svcount_t full = svptrue_c32();
    uint64_t s = 0;
    svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
    svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
    svfloat32x4_t zn1 = svld1_f32_x4(full, ap + 2 * 32);
    svfloat32x4_t zm1 = svld1_f32_x4(full, bp + 2 * 32);
    svfloat32x4_t zn2 = svld1_f32_x4(full, ap + 4 * 32);
    svfloat32x4_t zm2 = svld1_f32_x4(full, bp + 4 * 32);
    for (; s + 12 <= steps; s += 6) {
        LOOP_PAIR(zn0, zm0);
        zn0 = svld1_f32_x4(full, ap + (s + 6) * 32);
        zm0 = svld1_f32_x4(full, bp + (s + 6) * 32);
        LOOP_PAIR(zn1, zm1);
        zn1 = svld1_f32_x4(full, ap + (s + 8) * 32);
        zm1 = svld1_f32_x4(full, bp + (s + 8) * 32);
        LOOP_PAIR(zn2, zm2);
        zn2 = svld1_f32_x4(full, ap + (s + 10) * 32);
        zm2 = svld1_f32_x4(full, bp + (s + 10) * 32);
    }
    LOOP_PAIR(zn0, zm0);
    LOOP_PAIR(zn1, zm1);
    LOOP_PAIR(zn2, zm2);
    s += 6;
    LOOP_TAIL(ap, bp);
}

// Four sets take turns, sixteen outer products of lead: the most this core can
// keep in flight without a spill.
static inline __attribute__((always_inline)) void
loop_turns4(const float *ap, const float *bp, uint64_t steps)
    __arm_streaming __arm_inout("za")
{
    const svbool_t p = svptrue_b32();
    const svcount_t full = svptrue_c32();
    uint64_t s = 0;
    svfloat32x4_t zn0 = svld1_f32_x4(full, ap);
    svfloat32x4_t zm0 = svld1_f32_x4(full, bp);
    svfloat32x4_t zn1 = svld1_f32_x4(full, ap + 2 * 32);
    svfloat32x4_t zm1 = svld1_f32_x4(full, bp + 2 * 32);
    svfloat32x4_t zn2 = svld1_f32_x4(full, ap + 4 * 32);
    svfloat32x4_t zm2 = svld1_f32_x4(full, bp + 4 * 32);
    svfloat32x4_t zn3 = svld1_f32_x4(full, ap + 6 * 32);
    svfloat32x4_t zm3 = svld1_f32_x4(full, bp + 6 * 32);
    for (; s + 16 <= steps; s += 8) {
        LOOP_PAIR(zn0, zm0);
        zn0 = svld1_f32_x4(full, ap + (s + 8) * 32);
        zm0 = svld1_f32_x4(full, bp + (s + 8) * 32);
        LOOP_PAIR(zn1, zm1);
        zn1 = svld1_f32_x4(full, ap + (s + 10) * 32);
        zm1 = svld1_f32_x4(full, bp + (s + 10) * 32);
        LOOP_PAIR(zn2, zm2);
        zn2 = svld1_f32_x4(full, ap + (s + 12) * 32);
        zm2 = svld1_f32_x4(full, bp + (s + 12) * 32);
        LOOP_PAIR(zn3, zm3);
        zn3 = svld1_f32_x4(full, ap + (s + 14) * 32);
        zm3 = svld1_f32_x4(full, bp + (s + 14) * 32);
    }
    LOOP_PAIR(zn0, zm0);
    LOOP_PAIR(zn1, zm1);
    LOOP_PAIR(zn2, zm2);
    LOOP_PAIR(zn3, zm3);
    s += 8;
    LOOP_TAIL(ap, bp);
}

// One vector of A against four of B: A packed 16 floats a step and B 64, five
// loads for four k steps and four outer products a step.
static inline __attribute__((always_inline)) void
loop_wide(const float *ap, const float *bp, uint64_t steps)
    __arm_streaming __arm_inout("za")
{
    const svbool_t p = svptrue_b32();
    const svcount_t full = svptrue_c32();
    for (uint64_t s = 0; s < steps; s += 4) {
        const svfloat32x4_t zn = svld1_f32_x4(full, ap + s * 16);
        const svfloat32x4_t z0 = svld1_f32_x4(full, bp + s * 64);
        const svfloat32x4_t z1 = svld1_f32_x4(full, bp + (s + 1) * 64);
        const svfloat32x4_t z2 = svld1_f32_x4(full, bp + (s + 2) * 64);
        const svfloat32x4_t z3 = svld1_f32_x4(full, bp + (s + 3) * 64);
        LOOP_STEP(svget4(zn, 0), svget4(zn, 0), svget4(z0, 0), svget4(z0, 1));
        LOOP_STEP(svget4(zn, 0), svget4(zn, 0), svget4(z0, 2), svget4(z0, 3));
        LOOP_STEP(svget4(zn, 1), svget4(zn, 1), svget4(z1, 0), svget4(z1, 1));
        LOOP_STEP(svget4(zn, 1), svget4(zn, 1), svget4(z1, 2), svget4(z1, 3));
        LOOP_STEP(svget4(zn, 2), svget4(zn, 2), svget4(z2, 0), svget4(z2, 1));
        LOOP_STEP(svget4(zn, 2), svget4(zn, 2), svget4(z2, 2), svget4(z2, 3));
        LOOP_STEP(svget4(zn, 3), svget4(zn, 3), svget4(z3, 0), svget4(z3, 1));
        LOOP_STEP(svget4(zn, 3), svget4(zn, 3), svget4(z3, 2), svget4(z3, 3));
    }
}

// Sixteen k steps of A staged in the fourth tile, then three tiles of C fed a
// step at a time from it.
static inline __attribute__((always_inline)) void
loop_stage(const float *ap, const float *bp, uint64_t steps)
    __arm_streaming __arm_inout("za")
{
    const svbool_t p = svptrue_b32();
    const svcount_t full = svptrue_c32();
    const svfloat32_t none = svundef_f32();
    for (uint64_t s = 0; s + 8 <= steps; s += 8) {
        for (uint32_t r = 0; r < 16; r++) {
            svld1_hor_za32(3, r, p, ap + (s + r / 2) * 32 + (r % 2) * 16);
        }
        for (uint64_t t = 0; t < 8; t++) {
            const svfloat32_t zn0 = svread_hor_za32_f32_m(none, p, 3, 2 * t);
            const svfloat32_t zn1 =
                svread_hor_za32_f32_m(none, p, 3, 2 * t + 1);
            const svfloat32x2_t zm = svld1_f32_x2(full, bp + (s + t) * 32);
            svmopa_za32_f32_m(0, p, p, zn0, svget2(zm, 0));
            svmopa_za32_f32_m(1, p, p, zn0, svget2(zm, 1));
            svmopa_za32_f32_m(2, p, p, zn1, svget2(zm, 0));
        }
    }
}

uint32_t bm_sme_loop_outer(bm_sme_loop_kind kind)
{
    return kind == BM_SME_LOOP_STAGE ? 3u : 4u;
}

__arm_locally_streaming __arm_new("za")
static float loop_run(bm_sme_loop_kind kind, const float *ap, const float *bp,
                      uint64_t steps)
{
    svzero_za();
    switch (kind) {
    case BM_SME_LOOP_PEAK:
        loop_peak(ap, bp, steps);
        break;
    case BM_SME_LOOP_PAIR:
        loop_pair(ap, bp, steps);
        break;
    case BM_SME_LOOP_TURNS2:
        loop_turns2(ap, bp, steps);
        break;
    case BM_SME_LOOP_X2:
        loop_x2(ap, bp, steps);
        break;
    case BM_SME_LOOP_TURNS3:
        loop_turns3(ap, bp, steps);
        break;
    case BM_SME_LOOP_TURNS4:
        loop_turns4(ap, bp, steps);
        break;
    case BM_SME_LOOP_WIDE:
        loop_wide(ap, bp, steps);
        break;
    default:
        loop_stage(ap, bp, steps);
        break;
    }
    float row[16];
    svst1_hor_za32(0, 0, svptrue_b32(), row);
    return row[0];
}

__arm_locally_streaming void bm_sme_enter_exit(void)
{
}

__arm_locally_streaming __arm_new("za") void bm_sme_enter_exit_za(void)
{
    svzero_za();
}

uint64_t bm_sme_loop_run(bm_sme_loop_kind kind, const float *ap, const float *bp,
                         uint64_t steps, float *sink)
{
    const uint64_t covered = steps - steps % 24u;
    const float value =
        loop_run(kind, ap, bp, covered < 24u ? 24u : covered);
    if (sink != NULL) {
        *sink = value;
    }
    return (covered < 24u ? 24u : covered) * bm_sme_loop_outer(kind) * 256u;
}
