// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_APPLE_GAP_H
#define BAREMETAL_APPLE_GAP_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// The DRAM figure Apple quotes for the M4 Pro, in GB/s.
#define BM_APPLE_PEAK_GBS 273.0
// The GPU's best measured stream: bm gpu saxpy, hand-written and compiled
// alike, at 16,777,216 elements and 12 bytes each.
#define BM_APPLE_SAXPY_GBS 247.0
// The CPU's best measured stream: bm mem's triad over 512 MiB with 10 threads.
#define BM_APPLE_CPU_GBS 229.0

// The largest relative rounding error, u, of float32 and float16.
#define BM_APPLE_U_F32 (1.0 / 16777216.0)
#define BM_APPLE_U_F16 (1.0 / 2048.0)

// Loop trips of the peak kernels in bm_apple_kernel_source, and the
// multiply-adds each trip does per thread: 4 steps of 16 independent chains.
#define BM_APPLE_PEAK_TRIPS 256u
#define BM_APPLE_PEAK_FMAS_PER_TRIP 64u

// The Metal source of the kernels the floors are measured with: add_one, the
// smallest dispatch that does visible work, and peak_f32 and peak_f16, which
// keep every ALU busy with independent multiply-adds whose chains all settle on
// exactly 1, so every output is exactly 16 in either precision.
extern const char bm_apple_kernel_source[];

// The ideal work of one call of a case: what a single pass over its inputs and
// outputs must move, the arithmetic its result needs, and for the launch cases
// the calls per command buffer.
typedef struct bm_apple_work {
    double bytes;
    double flops;
    double ops;
} bm_apple_work;

// Fills out with the ideal work of one call of the bm apple case name at the
// size dims (count of them). Returns BM_OK, BM_ERR_ARG for a null argument, or
// BM_ERR_FORMAT for an unknown case or a size with the wrong number of dims,
// which leaves out alone.
bm_status bm_apple_case_work(const char *name, const uint64_t dims[3],
                             int count, bm_apple_work *out);

// The time of one call when a sample times calls back to back.
double bm_apple_per_call_ns(double sample_ns, uint32_t calls);

// Reads a size such as 4096, 64x64 or 1x4096x4096: one to three decimal
// numbers from 1 to 2^31 joined by 'x', with no sign and no leading zero.
// Fills dims in order and *count with how many. Returns BM_OK, BM_ERR_ARG for
// a null argument, or BM_ERR_FORMAT for anything else.
bm_status bm_apple_parse_size(const char *text, uint64_t dims[3], int *count);

// The fastest a piece of work can finish against two ceilings: bytes at gbs
// GB/s and flops at tflops TFLOPS, the larger of the two times in ns, the
// roofline bound. A zero amount or a zero ceiling drops that term. Returns 0
// when both terms drop.
double bm_apple_ideal_ns(double bytes, double gbs, double flops, double tflops);

// How far a median falls from its ideal: fraction is ideal over median, so 1
// means the ceiling was reached and above 1 means it was passed, and saved_ns
// is median minus ideal, what a kernel at the ceiling would save on each call.
typedef struct bm_apple_gap {
    double ideal_ns;
    double fraction;
    double saved_ns;
} bm_apple_gap;

// Returns BM_OK, BM_ERR_ARG for a null out, or BM_ERR_RANGE for a median or
// ideal that is not above 0 or not finite, which leaves out alone.
bm_status bm_apple_gap_compute(double median_ns, double ideal_ns,
                               bm_apple_gap *out);

// Fills x with zeros and the value one in about one element of 16, drawn from
// a xorshift32 state seeded with seed. The first and the last element are
// always one, and no more than max_ones (at least 2) elements are. Returns how
// many are one.
uint64_t bm_apple_fill_sparse(float *x, size_t n, float one,
                              uint64_t max_ones, uint32_t seed);

// Fills x with n values k / 1024 for integers k from -1024 to 1023, drawn
// from a xorshift32 state seeded with seed. Every value is exact in float16 as
// well as float32, so one draw feeds both precisions.
void bm_apple_fill(float *x, size_t n, uint32_t seed);

// Words of got that differ from want bit for bit.
uint64_t bm_apple_count_differ(const uint32_t *got, const uint32_t *want,
                               size_t n);

// Checks out[i] against a * x[i] + y[i] rounded once (fmaf) and rounded after
// each operation, bit for bit, since a library may do either. Counts elements
// matching each; an element matching neither is a mismatch.
typedef struct bm_apple_axpy_check {
    uint64_t fused;
    uint64_t separate;
    uint64_t mismatches;
} bm_apple_axpy_check;

void bm_apple_check_axpy(float a, const float *x, const float *y,
                         const float *out, size_t n,
                         bm_apple_axpy_check *check);

// A float result compared with its exact value: the reference in double, the
// error, and the bound it must stay inside.
typedef struct bm_apple_float_check {
    double reference;
    double error;
    double tolerance;
    int pass;
} bm_apple_float_check;

// Checks got against sum over i of a[i * a_stride] * b[i * b_stride], i from 0
// to k, with b null meaning every factor of b is 1, so the call checks a plain
// sum. The reference is computed in double, which holds every product of two
// float16 or float32 inputs drawn by bm_apple_fill exactly, and the tolerance
// is the first-order worst-case bound for any summation order,
//   k * u_acc * sum |a b| + u_out * |reference|,
// with u_acc the u of the precision the products are summed in and u_out the
// u of the precision the result is stored in. A NaN or infinite got fails.
void bm_apple_check_dot(const float *a, size_t a_stride, const float *b,
                        size_t b_stride, size_t k, float got, double u_acc,
                        double u_out, bm_apple_float_check *check);

// Checks got against the same sum for inputs whose terms are all integers
// with sum |a b| at most 2^24. Every partial sum of such terms, in any order,
// is an integer of at most 2^24, which float32 holds exactly, so got must equal
// the reference bit for bit. Inputs that break the condition fail the check.
// The tolerance is 0.
void bm_apple_check_dot_exact(const float *a, size_t a_stride, const float *b,
                              size_t b_stride, size_t k, float got,
                              bm_apple_float_check *check);

// The element indices a matrix check visits: the four corners of an m by n
// result, then the rest drawn from a xorshift32 state seeded with seed, count
// in all (indices repeat when count exceeds m * n). index[e] is row * n + col.
void bm_apple_sample_indices(uint64_t m, uint64_t n, uint32_t seed,
                             uint64_t *index, size_t count);

#ifdef __cplusplus
}
#endif

#endif
