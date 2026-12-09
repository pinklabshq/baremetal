// SPDX-License-Identifier: Apache-2.0
#include <arm_neon.h>
#include <arm_sme.h>
#include <stdatomic.h>
#include <sys/sysctl.h>

#include <baremetal/sme.h>

static int sysctl_int(const char *name)
{
    int value = 0;
    size_t size = sizeof value;
    if (sysctlbyname(name, &value, &size, NULL, 0) != 0) {
        return 0;
    }
    return value;
}

int bm_sme_present(void)
{
    // 0 until read, then 1 for absent or 2 for present; a sysctl costs about
    // a microsecond, as much as a small matrix product.
    static _Atomic int known;
    int value = atomic_load_explicit(&known, memory_order_relaxed);
    if (value == 0) {
        value = sysctl_int("hw.optional.arm.FEAT_SME2") == 1 &&
                        sysctl_int("hw.optional.arm.sme_max_svl_b") == 64
                    ? 2
                    : 1;
        atomic_store_explicit(&known, value, memory_order_relaxed);
    }
    return value == 2;
}

__arm_locally_streaming uint32_t bm_sme_vector_bytes(void)
{
    return (uint32_t)svcntb();
}

// Groups of four streaming vectors, 64 floats at a 512-bit vector length.
#define GROUP_FLOATS 64u

// Groups per step of bm_sme_vadd: eight keep sixteen loads in flight, and the
// routine is far enough ahead of the library it is raced against that the
// extra fold at the end does not show.
#define VADD_GROUPS 8u

__arm_locally_streaming __arm_new("za")
void bm_sme_vadd(const float *a, const float *b, float *c, size_t n)
{
    const svcount_t all = svptrue_c32();
    const size_t step = (size_t)VADD_GROUPS * GROUP_FLOATS;
    size_t i = 0;
    for (; i + step <= n; i += step) {
        for (uint32_t s = 0; s < VADD_GROUPS; s++) {
            const size_t o = i + (size_t)s * GROUP_FLOATS;
            svwrite_za32_f32_vg1x4(s, svld1_f32_x4(all, a + o));
            svadd_za32_f32_vg1x4(s, svld1_f32_x4(all, b + o));
        }
        for (uint32_t s = 0; s < VADD_GROUPS; s++) {
            svst1_f32_x4(all, c + i + (size_t)s * GROUP_FLOATS,
                         svread_za32_f32_vg1x4(s));
        }
    }
    for (; i < n; i += GROUP_FLOATS) {
        const svcount_t live = svwhilelt_c32_u64(i, n, 4);
        svwrite_za32_f32_vg1x4(0, svld1_f32_x4(live, a + i));
        svadd_za32_f32_vg1x4(0, svld1_f32_x4(live, b + i));
        svst1_f32_x4(live, c + i, svread_za32_f32_vg1x4(0));
    }
}

// Groups per step of bm_sme_saxpy, 128 floats. Eight groups per step measured
// 3% slower across the window and gave up nothing at its edges: a step wider
// than this adds instruction-level parallelism the loop cannot use, since the
// store waits for both groups of it anyway.
#define SAXPY_GROUPS 2u

__arm_locally_streaming __arm_new("za")
void bm_sme_saxpy(size_t n, float a, const float *x, float *y)
{
    const svcount_t all = svptrue_c32();
    const svfloat32_t scale = svdup_f32(a);
    const svfloat32_t one = svdup_f32(1.0f);
    const size_t step = (size_t)SAXPY_GROUPS * GROUP_FLOATS;
    size_t i = 0;
    for (; i + step <= n; i += step) {
        // y goes into ZA as 0 + y * 1, exact, which measured faster than
        // moving it in; then x * a is added with one rounding.
        svzero_za();
        for (uint32_t s = 0; s < SAXPY_GROUPS; s++) {
            const size_t o = i + (size_t)s * GROUP_FLOATS;
            svmla_single_za32_f32_vg1x4(s, svld1_f32_x4(all, y + o), one);
            svmla_single_za32_f32_vg1x4(s, svld1_f32_x4(all, x + o), scale);
        }
        for (uint32_t s = 0; s < SAXPY_GROUPS; s++) {
            svst1_f32_x4(all, y + i + (size_t)s * GROUP_FLOATS,
                         svread_za32_f32_vg1x4(s));
        }
    }
    for (; i < n; i += GROUP_FLOATS) {
        const svcount_t live = svwhilelt_c32_u64(i, n, 4);
        svwrite_za32_f32_vg1x4(0, svld1_f32_x4(live, y + i));
        svmla_single_za32_f32_vg1x4(0, svld1_f32_x4(live, x + i), scale);
        svst1_f32_x4(live, y + i, svread_za32_f32_vg1x4(0));
    }
}

// Groups per step of the dot product. Two is the shortest step that keeps two
// multiply-add chains independent, and it leaves one add to fold the groups
// together at the end rather than the seven an eight-group step needs. The
// fold is a fixed cost on a call of a few hundred nanoseconds, and it showed:
// at 4,096 elements the eight-group step read 143 ns against 130 here.
#define SDOT_GROUPS 2u

// Accumulates x . y into groups of four ZA rows, folds them into group 0 and
// stores its 64 partial sums. Streaming vector arithmetic is slow on this CPU,
// so the caller adds the 64 up in normal mode.
__arm_locally_streaming __arm_new("za")
static void sdot_partials(const float *x, const float *y, size_t n,
                          float partial[GROUP_FLOATS])
{
    svzero_za();
    const svcount_t all = svptrue_c32();
    const size_t step = (size_t)SDOT_GROUPS * GROUP_FLOATS;
    size_t i = 0;
    for (; i + step <= n; i += step) {
        for (uint32_t s = 0; s < SDOT_GROUPS; s++) {
            const size_t o = i + (size_t)s * GROUP_FLOATS;
            svmla_za32_f32_vg1x4(s, svld1_f32_x4(all, x + o),
                                 svld1_f32_x4(all, y + o));
        }
    }
    for (uint32_t s = 0; i < n; i += GROUP_FLOATS, s++) {
        const svcount_t live = svwhilelt_c32_u64(i, n, 4);
        svmla_za32_f32_vg1x4(s, svld1_f32_x4(live, x + i),
                             svld1_f32_x4(live, y + i));
    }
    for (uint32_t half = SDOT_GROUPS / 2; half > 0; half /= 2) {
        for (uint32_t s = 0; s < half; s++) {
            svadd_za32_f32_vg1x4(s, svread_za32_f32_vg1x4(s + half));
        }
    }
    svst1_f32_x4(all, partial, svread_za32_f32_vg1x4(0));
}

float bm_sme_sdot(const float *x, const float *y, size_t n)
{
    float partial[GROUP_FLOATS];
    sdot_partials(x, y, n, partial);
    float32x4_t v[GROUP_FLOATS / 4];
    for (uint32_t i = 0; i < GROUP_FLOATS / 4; i++) {
        v[i] = vld1q_f32(partial + 4 * i);
    }
    for (uint32_t width = GROUP_FLOATS / 8; width > 0; width /= 2) {
        for (uint32_t i = 0; i < width; i++) {
            v[i] = vaddq_f32(v[i], v[i + width]);
        }
    }
    return vaddvq_f32(v[0]);
}
